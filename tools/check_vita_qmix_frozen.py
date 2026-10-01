#!/usr/bin/env python3
"""Small checkpoint/attack-entry checks, not a robustness performance experiment."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true",
                        help="Validate completed entry checks, never resume or overwrite training")
    options = parser.parse_args()
    output = options.output.resolve()
    if output.exists() and not options.resume:
        raise FileExistsError(output)
    if options.resume and not output.is_dir():
        raise FileNotFoundError(output)
    if not (options.training_root / "COMPLETE").is_file():
        raise RuntimeError("Training smoke suite must be completed first")
    output.mkdir(parents=True, exist_ok=True)
    summary = []
    for map_name in ("MMM2", "1o_2r_vs_4r"):
        jobs = [("vita_qmix", scenario) for scenario in (
            "clean", "mixed", "seen_random_joint", "gaussian_joint", "pgd_joint")]
        jobs += [("qmix", "clean"), ("qmix_att", "clean")]
        for method, scenario in jobs:
            training_scenario, limit = ("mixed", 100000) if method == "vita_qmix" else ("clean", 20000)
            training = options.training_root / f"{map_name}_{method}_{training_scenario}_{limit}"
            checkpoint = Path((training / "FINAL_CHECKPOINT").read_text().strip())
            state = json.loads((checkpoint / "training_state.json").read_text())
            destination = output / f"{map_name}_{method}_{scenario}"
            overrides = dict(evaluate=True, checkpoint_path=str(checkpoint),
                             test_nepisode=8, eval_scenario=scenario, seed=901,
                             pgd_steps=5, eval_epsilon=0.8, eval_scale=1.0)
            command = [sys.executable, "-W", "ignore::UserWarning", str(ROOT / "tools/run_vita_qmix.py"),
                       "--method", method, "--map", map_name, "--output", str(destination),
                       "--overrides", json.dumps(overrides)]
            if destination.exists():
                if not options.resume or not (destination / "COMPLETE").is_file() or (destination / "FAILED").exists():
                    raise FileExistsError(f"Refusing to overwrite unfinished check: {destination}")
                print(f"VALIDATE EXISTING {destination.name}", flush=True)
            else:
                print(f"START {destination.name}", flush=True)
                with (output / f"{destination.name}.stdout").open("x") as stream:
                    subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
            report = json.loads((destination / "evaluation.json").read_text())
            if not (destination / "COMPLETE").is_file() or report["t_env"] != state["t_env"]:
                raise AssertionError("Frozen evaluation did not preserve the checkpoint step")
            attacks = sum(report[key] for key in ("node_edges", "drop_edges", "corrupt_edges"))
            if (scenario == "clean" and attacks != 0) or (scenario != "clean" and attacks == 0):
                raise AssertionError("Attack-entry statistics do not match the frozen scenario")
            if scenario == "pgd_joint" and (report["pgd_steps"] != 5 or report["agents"] <= 0):
                raise AssertionError("Q-based PGD did not execute on eligible live agents")
            summary.append(dict(method=method, map=map_name,
                                checkpoint=str(checkpoint), checkpoint_steps=state["t_env"],
                                purpose="Checkpoint and execution smoke only; not a performance result",
                                **report))
            (output / "summary.json").write_text(json.dumps(summary, indent=2))
            print(f"PASS {destination.name}: {report['episodes']} episodes", flush=True)
    (output / "COMPLETE").write_text("All checkpoint and attack entries passed\n")


if __name__ == "__main__":
    main()
