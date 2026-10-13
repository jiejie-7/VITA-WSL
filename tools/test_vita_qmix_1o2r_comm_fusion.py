#!/usr/bin/env python3
"""Serial preflight, reload, then one authorized from-scratch 2M Clean test."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def run_entry(audit, name, destination, overrides):
    if destination.exists():
        raise FileExistsError(destination)
    command = [sys.executable, "-W", "ignore::UserWarning", str(ROOT / "tools/run_vita_qmix.py"),
               "--method", "vita_qmix", "--map", "1o_2r_vs_4r", "--output", str(destination),
               "--overrides", json.dumps(overrides)]
    write_json(audit / f"{name}.command.json", command)
    write_json(audit / "queue_state.json", dict(stage=name, status="running", destination=str(destination)))
    print(f"START {name}: {destination}", flush=True)
    with (audit / f"{name}.stdout").open("x") as stream:
        try:
            subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
        except BaseException:
            write_json(audit / "queue_state.json", dict(stage=name, status="failed", destination=str(destination)))
            (audit / "FAILED").write_text(f"See {name}.stdout\n")
            raise


def verify_sampling(destination, scenario, validator):
    report = validator(destination, scenario)
    config = json.loads((destination / "effective_config.json").read_text())
    info = config["environment_info"]
    if (info["n_agents"], info["n_actions"], info["episode_limit"]) != (3, 10, 50):
        raise AssertionError(f"Unexpected map dimensions: {info}")
    seeds = config["environment_worker_seeds"]
    expected = [(config["seed"] + 1000000000 + i) % (2**32 - 1) for i in range(8)]
    if seeds["training"] != [config["seed"]] * 8 or seeds["evaluation"] != expected:
        raise AssertionError(f"Unexpected seed domains: {seeds}")
    if config["comm_sight_range"] != 999 or config["max_neighbors"] != 2:
        raise AssertionError("Wrong communication geometry")
    rows = [json.loads(line) for line in (destination / "metrics.jsonl").read_text().splitlines()]
    evaluations = [row for row in rows if row["type"] == "evaluation"]
    for row in evaluations:
        if not row["isolated_evaluation_environment"] or row["worker_environment_seeds"] != expected:
            raise AssertionError("Evaluation did not use the separate seeded environments")
        if len(row["trajectory_hashes"]) != 32:
            raise AssertionError("Evaluation did not record 32 episode trajectories")
    report["unique_evaluation_trajectories"] = [row["unique_trajectories"] for row in evaluations]
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    audit, output = options.audit.resolve(), options.output.resolve()
    if output.exists() or (audit / "queue_state.json").exists():
        raise FileExistsError("This learning test has already been initialized")
    audit.mkdir(parents=True, exist_ok=True)
    base = json.loads(options.base_config.read_text())
    if base["env_args"]["map_name"] != "1o_2r_vs_4r" or base["attack_scenario"] != "clean":
        raise ValueError("Expected the audited radius999 1o2r Clean base configuration")
    overrides = dict(base, comm_schedule="immediate", comm_input="augmented", comm_fusion="concat",
                     attack_scenario="clean", eval_scenario="clean", evaluate=False, checkpoint_path="",
                     t_max=2000000, seed=1, batch_size_run=8, batch_size=128, buffer_size=5000,
                     test_nepisode=32, test_interval=10000, save_model_interval=100000,
                     comm_sight_range=999.0, max_neighbors=2)
    for key in ("environment_info", "environment_worker_seeds"):
        overrides.pop(key, None)
    write_json(audit / "learning_test_overrides.json", overrides)
    spec = importlib.util.spec_from_file_location("smoke_validator", ROOT / "tools/validate_vita_qmix_comm_fusion.py")
    validator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validator)
    preflight = audit / "preflight"
    preflight.mkdir(exist_ok=False)
    reports = []
    for scenario in ("clean", "mixed"):
        name = f"{scenario}_20k"
        current = dict(overrides, t_max=20000, save_model_interval=10000,
                       attack_scenario=scenario,
                       eval_scenario="clean" if scenario == "clean" else "seen_random_joint")
        destination = preflight / name
        run_entry(audit, name, destination, current)
        report = verify_sampling(destination, scenario, validator.validate_training)
        reports.append(report)
        write_json(audit / "smoke_summary.json", reports)
        print("SMOKE PASS " + json.dumps(report), flush=True)
        reload_config = json.loads((destination / "effective_config.json").read_text())
        reload_config.update(evaluate=True, seed=1101, checkpoint_path=report["checkpoint"])
        reload_destination = preflight / f"{name}_reload"
        run_entry(audit, f"{name}_reload", reload_destination, reload_config)
        if not (reload_destination / "COMPLETE").is_file():
            raise AssertionError("Checkpoint reload failed")
        evaluation = json.loads((reload_destination / "evaluation.json").read_text())
        if not evaluation["isolated_evaluation_environment"] or evaluation["episodes"] != 32:
            raise AssertionError("Frozen reload did not use the corrected evaluator")
        print(f"RELOAD PASS {name}", flush=True)
    (audit / "PREFLIGHT_PASSED").write_text("Clean/Mixed 20K, seed isolation and checkpoint reload passed\n")
    output.parent.mkdir(parents=True, exist_ok=True)
    run_entry(audit, "clean_2m", output, overrides)
    report = verify_sampling(output, "clean", validator.validate_training)
    if report["actual_steps"] < 2000000:
        raise AssertionError("The 2M learning test did not finish its budget")
    write_json(audit / "learning_test_summary.json", report)
    write_json(audit / "queue_state.json", dict(stage="clean_2m", status="complete", destination=str(output)))
    (audit / "COMPLETE").write_text("Single-seed diagnostic Clean learning test completed\n")
    print("TEST COMPLETE " + json.dumps(report), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
