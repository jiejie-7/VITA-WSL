#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


SUITE = "quality_competitive_attack_generalization_v1"
SCENARIOS: dict[str, dict[str, Any]] = {
    "clean": {
        "enable_node_attack": False,
        "node_attack_budget": 0.0,
        "enable_edge_attack": False,
        "edge_attack_drop_budget": 0.0,
        "edge_attack_stale_budget": 0.0,
        "edge_attack_perturb_budget": 0.0,
        "attack_training_mode": "fixed",
        "attack_clean_episode_prob": 1.0,
        "attack_scale_min": 0.0,
        "attack_scale_max": 0.0,
    },
    "seen_random_joint": {
        "attack_training_mode": "fixed",
        "attack_clean_episode_prob": 0.0,
        "attack_scale_min": 1.0,
        "attack_scale_max": 1.0,
        "joint_attack_protocol": "shared_relative_random_v1",
        "shared_attack_operator": "norm_bounded_random",
    },
    "pgd_joint": {
        "attack_training_mode": "fixed",
        "attack_clean_episode_prob": 0.0,
        "attack_scale_min": 1.0,
        "attack_scale_max": 1.0,
        "joint_attack_protocol": "shared_relative_random_v1",
        "shared_attack_operator": "decision_aware_l2_pgd",
        "attack_pgd_steps": 5,
        "attack_pgd_step_size": 0.5,
    },
}


def _csv_items(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _parse_seeds(value: str) -> list[int]:
    seeds = [int(item) for item in _csv_items(value)]
    if not seeds:
        raise ValueError("At least one evaluation seed is required.")
    return seeds


def _parse_scenarios(value: str) -> list[str]:
    scenarios = _csv_items(value)
    invalid = sorted(set(scenarios) - set(SCENARIOS))
    if invalid:
        raise ValueError(f"Unsupported scenarios: {invalid}")
    if not scenarios:
        raise ValueError("At least one scenario is required.")
    return scenarios


def _load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Expected mapping in {path}")
    return config


def _effective_config(
    base: dict[str, Any],
    *,
    algorithm: str,
    scenario: str,
    seed: int,
    episodes: int,
) -> dict[str, Any]:
    config = copy.deepcopy(base)
    config["seed"] = int(seed)
    map_name = str(config.get("env", {}).get("map_name", "unknown"))
    config["experiment_name"] = (
        f"{algorithm}_{map_name}_{SUITE}_{scenario}_eval"
    )
    config.setdefault("model", {}).update(SCENARIOS[scenario])
    config.setdefault("train", {})["eval_episodes"] = int(episodes)
    return config


def _find_log(run_root: Path) -> Path | None:
    logs = sorted(run_root.glob("*/train.log"))
    return logs[0] if len(logs) == 1 else None


def _latest_eval(log_path: Path) -> dict[str, Any] | None:
    if not log_path.is_file():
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


def _run_one(
    *,
    repo_root: Path,
    algorithm: str,
    base_config: dict[str, Any],
    model_dir: Path,
    output_dir: Path,
    scenario: str,
    seed: int,
    episodes: int,
    force: bool,
    dry_run: bool,
) -> dict[str, Any] | None:
    run_root = output_dir / algorithm / scenario / f"seed{seed}"
    existing_log = _find_log(run_root)
    if existing_log is not None and not force:
        existing = _latest_eval(existing_log)
        if existing is not None:
            return {"algorithm": algorithm, "scenario": scenario, "seed": seed, **existing}

    config = _effective_config(
        base_config,
        algorithm=algorithm,
        scenario=scenario,
        seed=seed,
        episodes=episodes,
    )
    config_path = run_root / "effective_config.yaml"
    command = [
        sys.executable,
        str(repo_root / "src/main.py"),
        "--config",
        str(config_path),
        "--log-dir",
        str(run_root),
        "--seed",
        str(seed),
        "--eval-only",
        "--model-dir",
        str(model_dir),
        "--eval-episodes",
        str(episodes),
    ]
    print(" ".join(command), flush=True)
    if dry_run:
        return None

    run_root.mkdir(parents=True, exist_ok=True)
    with config_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        part
        for part in (
            str(repo_root / "src"),
            str(repo_root),
            str(repo_root / "external/on-policy"),
            env.get("PYTHONPATH", ""),
        )
        if part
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
    return {"algorithm": algorithm, "scenario": scenario, "seed": seed, **result}


def _write_outputs(
    output_dir: Path,
    rows: list[dict[str, Any]],
    scenarios: list[str],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary: dict[str, Any] = {"suite": SUITE, "scenarios": {}}
    for scenario in scenarios:
        selected = [row for row in rows if row["scenario"] == scenario]
        wins = [float(row["eval_win_rate"]) for row in selected]
        summary["scenarios"][scenario] = {
            "n_seeds": len(wins),
            "eval_win_rate_mean": statistics.mean(wins) if wins else 0.0,
            "eval_win_rate_std": statistics.stdev(wins) if len(wins) > 1 else 0.0,
        }
    clean = summary["scenarios"].get("clean", {}).get("eval_win_rate_mean")
    if clean is not None:
        for values in summary["scenarios"].values():
            win = values["eval_win_rate_mean"]
            values["absolute_drop_from_clean"] = float(clean - win)
            values["retention_ratio"] = float(win / clean) if clean > 0.0 else 0.0
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Frozen-checkpoint Clean, seen-random, and relative-budget PGD evaluation."
    )
    parser.add_argument("--algorithm", default="vita")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scenarios", default=",".join(SCENARIOS))
    parser.add_argument("--seeds", default="1101,1102,1103")
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    scenarios = _parse_scenarios(args.scenarios)
    seeds = _parse_seeds(args.seeds)
    if args.episodes <= 0:
        raise ValueError("--episodes must be positive")
    config_path = args.config.expanduser().resolve()
    model_dir = args.model_dir.expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    if not (model_dir / "actor.pt").is_file():
        raise FileNotFoundError(model_dir / "actor.pt")

    base_config = _load_config(config_path)
    rows: list[dict[str, Any]] = []
    output_dir = args.output_dir.expanduser().resolve()
    for seed in seeds:
        for scenario in scenarios:
            result = _run_one(
                repo_root=repo_root,
                algorithm=str(args.algorithm),
                base_config=base_config,
                model_dir=model_dir,
                output_dir=output_dir,
                scenario=scenario,
                seed=seed,
                episodes=args.episodes,
                force=args.force,
                dry_run=args.dry_run,
            )
            if result is not None:
                rows.append(result)
                _write_outputs(output_dir, rows, scenarios)


if __name__ == "__main__":
    main()
