#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "runs/structural_attribution/stage6_message_value/formal_true_critic"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the complete three-seed R006 gate.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103])
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=200)
    return parser.parse_args()


def _run(command: list[str], log_path: Path, env: dict[str, str]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=True,
        )


def main() -> None:
    args = _parse_args()
    if len(args.seeds) < 3 or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("provide at least three distinct seeds")
    env = dict(os.environ)
    env.update(
        {
            "SC2PATH": "/home/jiejie/StarCraftII",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION": "python",
            "PYTHONPATH": f"{ROOT / 'external/on-policy'}:{ROOT}",
        }
    )
    result_paths = []
    for seed in args.seeds:
        dataset = OUTPUT_ROOT / f"seed{seed}.npz"
        result = OUTPUT_ROOT / f"seed{seed}_result.json"
        if dataset.exists() or result.exists():
            raise FileExistsError(
                f"refusing to overwrite an existing formal R006 artifact for seed {seed}"
            )
        _run(
            [
                sys.executable,
                "tools/collect_sampled_message_value_dataset.py",
                "--output",
                str(dataset),
                "--seed",
                str(seed),
                "--episodes",
                str(args.episodes),
                "--num-envs",
                str(args.num_envs),
            ],
            OUTPUT_ROOT / f"seed{seed}_collect.log",
            env,
        )
        _run(
            [
                sys.executable,
                "tools/train_sampled_message_value.py",
                "--dataset",
                str(dataset),
                "--output",
                str(result),
                "--seed",
                str(seed),
                "--epochs",
                str(args.epochs),
            ],
            OUTPUT_ROOT / f"seed{seed}_train.log",
            env,
        )
        result_paths.append(result)

    summary_path = OUTPUT_ROOT / "r006_three_seed_summary.json"
    command = [
        sys.executable,
        "tools/summarize_r006_message_value.py",
        "--results",
        *[str(path) for path in result_paths],
        "--output",
        str(summary_path),
    ]
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    with summary_path.open("r", encoding="utf-8") as handle:
        print(json.dumps(json.load(handle), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
