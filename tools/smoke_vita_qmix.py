#!/usr/bin/env python3
"""Bounded sequential verification only; this tool never launches a long experiment."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true",
                        help="Validate and skip completed jobs; never overwrite an incomplete run")
    options = parser.parse_args()
    output = options.output.resolve()
    if output.exists() and not options.resume:
        raise FileExistsError(output)
    if options.resume and not output.is_dir():
        raise FileNotFoundError(output)
    output.mkdir(parents=True, exist_ok=True)
    jobs = []
    for map_name in ("MMM2", "1o_2r_vs_4r"):
        jobs.append(("vita_qmix", map_name, "clean", 20000))
    for map_name in ("MMM2", "1o_2r_vs_4r"):
        jobs.append(("vita_qmix", map_name, "mixed", 100000))
    for method in ("qmix", "qmix_att"):
        for map_name in ("MMM2", "1o_2r_vs_4r"):
            jobs.append((method, map_name, "clean", 20000))
    summary = []
    for method, map_name, scenario, limit in jobs:
        name = f"{map_name}_{method}_{scenario}_{limit}"
        destination = output / name
        overrides = dict(t_max=limit, buffer_size=128, test_nepisode=8, test_interval=limit,
                         attack_scenario=scenario, eval_scenario="clean" if scenario == "clean" else "seen_random_joint")
        command = [sys.executable, "-W", "ignore::UserWarning", str(ROOT / "tools/run_vita_qmix.py"),
                   "--method", method, "--map", map_name, "--output", str(destination),
                   "--overrides", json.dumps(overrides)]
        if destination.exists():
            if not options.resume or not (destination / "COMPLETE").is_file() or (destination / "FAILED").exists():
                raise FileExistsError(f"Refusing to overwrite unfinished job: {destination}")
            print(f"VALIDATE EXISTING {name}", flush=True)
        else:
            print(f"START {name}", flush=True)
            with (output / f"{name}.stdout").open("x") as stream:
                subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
        checkpoint = Path((destination / "FINAL_CHECKPOINT").read_text().strip())
        required = ["agent.th", "mixer.th", "opt.th", "target_agent.th", "target_mixer.th", "training_state.json"]
        for file in required:
            if not (checkpoint / file).is_file():
                raise FileNotFoundError(checkpoint / file)
        rows = [json.loads(line) for line in (destination / "metrics.jsonl").read_text().splitlines()]
        collection = [row for row in rows if row["type"] == "collection"]
        state = json.loads((checkpoint / "training_state.json").read_text())
        evaluations = [row for row in rows if row["type"] == "evaluation"]
        if state["t_env"] < limit or state["updates"] == 0:
            raise AssertionError("Smoke did not reach the requested budget or perform learning")
        attacks = sum(row["node_edges"] + row["drop_edges"] + row["corrupt_edges"] for row in collection)
        if (scenario == "clean" and attacks != 0) or (scenario == "mixed" and attacks == 0):
            raise AssertionError("Training attack statistics do not match scenario")
        eval_attacks = sum(row["node_edges"] + row["drop_edges"] + row["corrupt_edges"] for row in evaluations)
        if (scenario == "clean" and eval_attacks != 0) or (scenario == "mixed" and eval_attacks == 0):
            raise AssertionError("Evaluation attack statistics do not match scenario")
        report = dict(name=name, actual_steps=state["t_env"], updates=state["updates"],
                      batch_size_run=8, batch_size=128, buffer_size=128,
                      final_fps=collection[-1]["fps"],
                      sample_seconds=sum(row["sample_seconds"] for row in collection),
                      learning_seconds=sum(row["learn_seconds"] for row in collection),
                      evaluation_seconds=sum(row["elapsed"] for row in evaluations),
                      peak_cuda_mb=max(row["peak_cuda_mb"] for row in collection),
                      max_rss_mb=max(row["max_rss_mb"] for row in collection),
                      valid_edges=sum(row["valid_edges"] for row in collection),
                      attacks=attacks, eval_attacks=eval_attacks, initial_metadata=collection[0]["initial_metadata"],
                      final_win_rate=evaluations[-1]["win_rate"], checkpoint=str(checkpoint))
        summary.append(report)
        (output / "smoke_summary.json").write_text(json.dumps(summary, indent=2))
        print("PASS " + json.dumps({key: report[key] for key in (
            "name", "actual_steps", "updates", "final_fps", "attacks", "eval_attacks", "checkpoint")}), flush=True)
    (output / "COMPLETE").write_text("All bounded smoke jobs passed\n")


if __name__ == "__main__":
    main()
