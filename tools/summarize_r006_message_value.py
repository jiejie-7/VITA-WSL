#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def summarize_results(payloads: list[dict[str, Any]]) -> dict[str, Any]:
    if len(payloads) < 3:
        raise ValueError("R006 gate requires at least three independent seeds")
    recurrent_spearman = np.asarray(
        [item["metrics"]["recurrent_value"]["spearman"] for item in payloads],
        dtype=np.float64,
    )
    recurrent_auroc = np.asarray(
        [
            item["metrics"]["recurrent_value"]["harmful_sign_auroc"]
            for item in payloads
        ],
        dtype=np.float64,
    )
    time_spearman = np.asarray(
        [item["metrics"]["time_only"]["spearman"] for item in payloads],
        dtype=np.float64,
    )
    finite = bool(
        np.isfinite(recurrent_spearman).all()
        and np.isfinite(recurrent_auroc).all()
        and np.isfinite(time_spearman).all()
    )
    mean_spearman = float(recurrent_spearman.mean())
    mean_auroc = float(recurrent_auroc.mean())
    mean_time = float(time_spearman.mean())
    passed = bool(
        finite
        and mean_spearman >= 0.25
        and mean_auroc >= 0.65
        and mean_spearman > mean_time
    )
    return {
        "format": "vita_r006_three_seed_gate_v1",
        "seeds": [int(item["seed"]) for item in payloads],
        "recurrent_spearman": recurrent_spearman.tolist(),
        "recurrent_harmful_sign_auroc": recurrent_auroc.tolist(),
        "time_only_spearman": time_spearman.tolist(),
        "mean_recurrent_spearman": mean_spearman,
        "mean_recurrent_harmful_sign_auroc": mean_auroc,
        "mean_time_only_spearman": mean_time,
        "all_metrics_finite": finite,
        "gate_passed": passed,
        "next_stage": "JNL-R007" if passed else "STOP_AND_RETURN_TO_CANONICAL_FULL",
        "thresholds": {
            "mean_spearman": 0.25,
            "mean_harmful_sign_auroc": 0.65,
            "must_beat_time_only_spearman": True,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize the three-seed R006 gate.")
    parser.add_argument("--results", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payloads = []
    for path in args.results:
        with path.expanduser().resolve().open("r", encoding="utf-8") as handle:
            payloads.append(json.load(handle))
    summary = summarize_results(payloads)
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
