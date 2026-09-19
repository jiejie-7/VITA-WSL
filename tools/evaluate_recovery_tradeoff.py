#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

VALID_MODES = (
    "off",
    "reopen_only",
    "context",
    "consensus",
    "learned",
    "oracle",
    "oracle_drop",
    "oracle_perturb",
    "oracle_all",
    "learned_oracle_trigger",
    "oracle_quality_choice",
    "oracle_link_quality_choice",
)

DEFAULT_MODES = (
    "off",
    "context",
    "consensus",
    "learned",
    "oracle_drop",
    "oracle_perturb",
    "oracle_all",
)


def _csv_items(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _parse_seeds(value: str) -> list[int]:
    seeds = [int(item) for item in _csv_items(value)]
    if not seeds:
        raise ValueError("At least one evaluation seed is required.")
    return seeds


def _parse_modes(value: str) -> list[str]:
    modes = _csv_items(value)
    invalid = sorted(set(modes) - set(VALID_MODES))
    if invalid:
        raise ValueError(f"Unsupported recovery modes: {invalid}")
    if not modes:
        raise ValueError("At least one recovery mode is required.")
    return modes


def _latest_eval(log_path: Path) -> dict[str, Any] | None:
    if not log_path.exists():
        return None
    latest = None
    with log_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("phase") == "eval":
                latest = row
    return latest


def _find_log(run_root: Path) -> Path | None:
    candidates = sorted(run_root.glob("*/train.log"))
    return candidates[0] if len(candidates) == 1 else None


def _run_one(
    *,
    repo_root: Path,
    config: Path,
    model_dir: Path,
    output_dir: Path,
    mode: str,
    seed: int,
    episodes: int,
    force: bool,
    dry_run: bool,
) -> dict[str, Any] | None:
    run_root = output_dir / mode / f"seed{seed}"
    existing_log = _find_log(run_root)
    if existing_log is not None and not force:
        existing = _latest_eval(existing_log)
        if existing is not None:
            return {"mode": mode, "seed": seed, **existing}

    command = [
        sys.executable,
        str(repo_root / "src/main.py"),
        "--config",
        str(config),
        "--log-dir",
        str(run_root),
        "--seed",
        str(seed),
        "--eval-only",
        "--model-dir",
        str(model_dir),
        "--eval-episodes",
        str(episodes),
        "--recovery-mode",
        mode,
    ]
    print(" ".join(command), flush=True)
    if dry_run:
        return None

    run_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(repo_root), env.get("PYTHONPATH", "")) if part
    )
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
    console_path = run_root / "console.log"
    with console_path.open("w", encoding="utf-8") as console:
        subprocess.run(
            command,
            cwd=repo_root,
            env=env,
            stdout=console,
            stderr=subprocess.STDOUT,
            check=True,
        )

    log_path = _find_log(run_root)
    if log_path is None:
        raise RuntimeError(f"Expected one train.log below {run_root}")
    result = _latest_eval(log_path)
    if result is None:
        raise RuntimeError(f"No eval record found in {log_path}")
    return {"mode": mode, "seed": seed, **result}


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def _summarize(rows: list[dict[str, Any]], modes: list[str]) -> dict[str, Any]:
    by_mode: dict[str, list[dict[str, Any]]] = {
        mode: [row for row in rows if row["mode"] == mode] for mode in modes
    }
    summary: dict[str, Any] = {"modes": {}}
    for mode, mode_rows in by_mode.items():
        wins = [float(row["eval_win_rate"]) for row in mode_rows]
        rewards = [float(row.get("eval_episode_reward", 0.0)) for row in mode_rows]
        win_mean, win_std = _mean_std(wins)
        reward_mean, reward_std = _mean_std(rewards)
        metric_means = {}
        recovery_metric_keys = {
            key
            for row in mode_rows
            for key in row
            if key.startswith(
                (
                    "eval_recovery_",
                    "eval_drop_",
                    "eval_perturb_",
                    "eval_clean_",
                    "eval_attention_",
                )
            )
            or key
            in {"eval_corrupted_recovery_error", "eval_recoverable_edge_count"}
        }
        for key in sorted(recovery_metric_keys):
            values = [float(row[key]) for row in mode_rows if key in row]
            metric_means[key] = _mean_std(values)[0]
        summary["modes"][mode] = {
            "n_seeds": len(mode_rows),
            "eval_win_rate_mean": win_mean,
            "eval_win_rate_std": win_std,
            "eval_episode_reward_mean": reward_mean,
            "eval_episode_reward_std": reward_std,
            **metric_means,
        }

    if "off" in by_mode:
        off_by_seed = {int(row["seed"]): float(row["eval_win_rate"]) for row in by_mode["off"]}
        for mode, mode_rows in by_mode.items():
            paired = [
                float(row["eval_win_rate"]) - off_by_seed[int(row["seed"])]
                for row in mode_rows
                if int(row["seed"]) in off_by_seed
            ]
            delta_mean, delta_std = _mean_std(paired)
            summary["modes"][mode]["paired_win_rate_delta_vs_off_mean"] = delta_mean
            summary["modes"][mode]["paired_win_rate_delta_vs_off_std"] = delta_std

    mode_stats = summary["modes"]
    oracle_key = "oracle_all" if "oracle_all" in mode_stats else "oracle"
    if {"off", "learned", oracle_key}.issubset(mode_stats):
        off = mode_stats["off"]["eval_win_rate_mean"]
        learned = mode_stats["learned"]["eval_win_rate_mean"]
        oracle = mode_stats[oracle_key]["eval_win_rate_mean"]
        denominator = oracle - off
        numerator = learned - off
        summary["oracle_advantage_vs_off"] = denominator
        summary["learned_oracle_efficiency"] = (
            numerator / denominator if denominator > 1e-12 and numerator >= 0.0 else None
        )
    return summary


def _write_outputs(output_dir: Path, rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Seed-matched evaluation of VITA message recovery interventions."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--modes", default=",".join(DEFAULT_MODES))
    parser.add_argument("--seeds", default="1001,1002,1003,1004")
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config = args.config.expanduser().resolve()
    model_dir = args.model_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    modes = _parse_modes(args.modes)
    seeds = _parse_seeds(args.seeds)
    if args.episodes <= 0:
        raise ValueError("--episodes must be positive")
    if not config.is_file():
        raise FileNotFoundError(config)
    if not (model_dir / "actor.pt").is_file():
        raise FileNotFoundError(model_dir / "actor.pt")

    rows = []
    for seed in seeds:
        for mode in modes:
            result = _run_one(
                repo_root=repo_root,
                config=config,
                model_dir=model_dir,
                output_dir=output_dir,
                mode=mode,
                seed=seed,
                episodes=args.episodes,
                force=args.force,
                dry_run=args.dry_run,
            )
            if result is not None:
                rows.append(result)

    if args.dry_run:
        return
    summary = _summarize(rows, modes)
    _write_outputs(output_dir, rows, summary)
    for mode in modes:
        stats = summary["modes"][mode]
        print(
            f"{mode:12s} win={stats['eval_win_rate_mean']:.4f} "
            f"+/- {stats['eval_win_rate_std']:.4f} "
            f"delta_off={stats.get('paired_win_rate_delta_vs_off_mean', 0.0):+.4f}"
        )
    efficiency = summary.get("learned_oracle_efficiency")
    if efficiency is not None:
        print(f"learned_oracle_efficiency={efficiency:.4f}")


if __name__ == "__main__":
    main()
