#!/usr/bin/env python3
"""Serial 20K smoke, reload, and disposable full-module checks; never a formal run."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def validate_training(destination, scenario):
    if not (destination / "COMPLETE").is_file() or (destination / "FAILED").exists():
        raise AssertionError(f"Incomplete smoke: {destination}")
    config = json.loads((destination / "effective_config.json").read_text())
    checkpoint = Path((destination / "FINAL_CHECKPOINT").read_text().strip())
    state = json.loads((checkpoint / "training_state.json").read_text())
    for name in ("agent.th", "mixer.th", "target_agent.th", "target_mixer.th", "opt.th", "training_state.json"):
        if not (checkpoint / name).is_file() or not (checkpoint / name).stat().st_size:
            raise AssertionError(f"Missing checkpoint component: {name}")
    rows = [json.loads(line) for line in (destination / "metrics.jsonl").read_text().splitlines()]
    collection = [row for row in rows if row["type"] == "collection"]
    evaluations = [row for row in rows if row["type"] == "evaluation"]
    updates = [row for row in collection if "loss" in row]
    if state["t_env"] < 20000 or state["updates"] <= 0 or not updates:
        raise AssertionError("Smoke did not reach 20K or perform replay updates")
    for row in updates:
        for key in ("loss", "loss_td", "loss_auxiliary", "grad_norm"):
            if not math.isfinite(row[key]):
                raise AssertionError(f"Non-finite {key}")
        if row["comm"] != 1:
            raise AssertionError("Communication was not fully enabled")
    if (config["comm_input"], config["comm_fusion"], config["comm_schedule"]) != ("augmented", "concat", "immediate"):
        raise AssertionError("Wrong communication variant")
    if any(row["episodes"] != 32 for row in evaluations):
        raise AssertionError("Training evaluation is not 32 episodes")
    train_attacks = {key: sum(row[key] for row in collection) for key in ("node_edges", "drop_edges", "corrupt_edges")}
    eval_attacks = {key: sum(row[key] for row in evaluations) for key in train_attacks}
    if scenario == "clean":
        if any(train_attacks.values()) or any(eval_attacks.values()):
            raise AssertionError("Clean unexpectedly included attacks")
    elif not all(train_attacks.values()) or not all(eval_attacks.values()):
        raise AssertionError("A joint attack component was inactive")
    return dict(map=config["env_args"]["map_name"], scenario=scenario, actual_steps=state["t_env"],
                updates=state["updates"], final_fps=collection[-1]["fps"],
                architecture=state["communication_architecture"], train_attacks=train_attacks,
                eval_attacks=eval_attacks, peak_cuda_mb=max(row["peak_cuda_mb"] for row in collection),
                checkpoint=str(checkpoint), training=str(destination),
                purpose="Functional smoke, not convergence or performance evidence")


def run_entry(output, name, map_name, overrides):
    command = [sys.executable, "-W", "ignore::UserWarning", str(ROOT / "tools/run_vita_qmix.py"),
               "--method", "vita_qmix", "--map", map_name, "--output", str(output / name),
               "--overrides", json.dumps(overrides)]
    (output / f"{name}.command.json").write_text(json.dumps(command, indent=2))
    with (output / f"{name}.stdout").open("x") as stream:
        subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    output = options.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    jobs = (("1o_2r_vs_4r", "clean"), ("1o_2r_vs_4r", "mixed"), ("MMM2", "mixed"))
    summary, mixed = [], {}
    for map_name, scenario in jobs:
        name = f"{map_name}_{scenario}_20k"
        overrides = dict(t_max=20000, seed=1, batch_size_run=8, batch_size=128, buffer_size=5000,
                         test_nepisode=32, test_interval=10000, save_model_interval=10000,
                         activation_checkpoint_stride=2, cache_transport_directions=True,
                         attack_scenario=scenario, eval_scenario="clean" if scenario == "clean" else "seen_random_joint")
        # Only the already checked 1o2r geometry is used; no topology rule is changed.
        if map_name == "1o_2r_vs_4r":
            overrides["comm_sight_range"] = 999.0
        print(f"START {name}", flush=True)
        run_entry(output, name, map_name, overrides)
        report = validate_training(output / name, scenario)
        summary.append(report)
        (output / "smoke_summary.json").write_text(json.dumps(summary, indent=2))
        print("PASS " + json.dumps(report), flush=True)
        if scenario == "mixed":
            mixed[map_name] = output / name
        effective = json.loads((output / name / "effective_config.json").read_text())
        effective.update(evaluate=True, seed=1101, checkpoint_path=report["checkpoint"])
        reload_name = name + "_reload"
        run_entry(output, reload_name, map_name, effective)
        if not (output / reload_name / "COMPLETE").is_file():
            raise AssertionError("Final checkpoint did not reload")
        print(f"RELOAD PASS {name}", flush=True)

    for entry in (ROOT / "external/on-policy", ROOT, ROOT / "src", ROOT / "external/pymarl2/src"):
        sys.path.insert(0, str(entry))
    sys.path.insert(0, str(ROOT / "tools"))
    from vita_qmix.bootstrap import pin_namespaces
    pin_namespaces(ROOT)
    import torch
    from check_vita_qmix_active_replay import check_map
    torch.set_num_threads(1)
    active_output = output / "active_replay"
    active_output.mkdir()
    active = []
    for map_name, training in mixed.items():
        print(f"ACTIVE REPLAY {map_name}", flush=True)
        active.append(check_map(map_name, output, active_output, training_run=training))
        (active_output / "summary.json").write_text(json.dumps(active, indent=2))
        print("ACTIVE PASS " + json.dumps(active[-1]), flush=True)
    (output / "COMPLETE").write_text("Three 20K smoke/reload jobs and two disposable full-module updates passed\n")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    main()
