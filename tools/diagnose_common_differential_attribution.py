#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.diagnose_structural_source_identifiability import _binary_auroc
from tools.stage4_anomaly_evidence_data import (
    CleanCommunicationDataset,
    DenseCleanBatch,
    SharedAttackConfig,
    generate_shared_attack_batch,
)


OUTPUT_ROOT = (
    ROOT / "runs/structural_attribution/stage7_common_differential"
).resolve()


def _condition() -> SharedAttackConfig:
    return SharedAttackConfig(
        protocol="shared_operator_v2",
        node_rate=0.2,
        link_rate=0.1,
        drop_rate=0.1,
        epsilon=0.2,
        operator="norm_bounded_random",
        norm_matched=False,
        direction_namespace="seen",
        node_onset_min_fraction=0.2,
        node_onset_max_fraction=0.6,
        force_node_onset_at_start=False,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "F0/F1 diagnostic for broadcast consistency and oracle "
            "common-differential source attribution."
        )
    )
    parser.add_argument(
        "--test-file",
        action="append",
        required=True,
        help="Seed and clean dataset as SEED=PATH; repeat for seeds 1/2/3.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-seed", type=int, default=13001)
    return parser.parse_args()


def _parse_test_files(values: list[str]) -> dict[int, Path]:
    result: dict[int, Path] = {}
    for value in values:
        seed_text, separator, path_text = value.partition("=")
        if not separator:
            raise ValueError("--test-file must use SEED=PATH")
        seed = int(seed_text)
        path = Path(path_text).expanduser().resolve()
        if seed in result:
            raise ValueError(f"duplicate test seed: {seed}")
        if not path.is_file():
            raise FileNotFoundError(path)
        result[seed] = path
    if set(result) != {1, 2, 3}:
        raise ValueError("formal F0/F1 requires test seeds 1, 2, and 3")
    return result


def _validate_output(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if OUTPUT_ROOT not in resolved.parents:
        raise ValueError(f"--output must be under {OUTPUT_ROOT}")
    if resolved.exists():
        raise FileExistsError(resolved)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def _masked_receiver_median(
    values: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    if values.shape[:-1] != mask.shape:
        raise ValueError("mask shape must match value leading dimensions")
    masked = np.where(mask[..., None], values, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        median = np.nanmedian(masked, axis=3)
    return np.nan_to_num(median, nan=0.0, posinf=0.0, neginf=0.0)


def common_differential_scores(
    residual: np.ndarray,
    evidence_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Split sender residuals into receiver-shared and edge-specific parts."""

    residual = np.asarray(residual, dtype=np.float32)
    evidence = np.asarray(evidence_mask, dtype=bool)
    common = _masked_receiver_median(residual, evidence)
    differential = residual - common[..., None, :]
    report_count = evidence.sum(axis=3)
    spatial_confidence = np.clip(
        (report_count.astype(np.float32) - 1.0) / 2.0,
        0.0,
        1.0,
    )
    raw_common_score = np.linalg.norm(common, axis=-1)
    raw_differential_score = np.linalg.norm(differential, axis=-1)
    residual_score = np.linalg.norm(residual, axis=-1)
    common_score = raw_common_score * spatial_confidence
    differential_score = (
        raw_differential_score * spatial_confidence[..., None]
        + residual_score * (1.0 - spatial_confidence[..., None])
    )
    return {
        "common_vector": common,
        "common_score": common_score,
        "differential_score": differential_score,
        "residual_score": residual_score,
        "raw_common_score": raw_common_score,
        "raw_differential_score": raw_differential_score,
        "report_count": report_count,
        "spatial_confidence": spatial_confidence,
    }


def _quantiles(values: np.ndarray) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {
            "count": 0,
            "median": float("nan"),
            "p95": float("nan"),
            "max": float("nan"),
        }
    return {
        "count": int(array.size),
        "median": float(np.median(array)),
        "p95": float(np.quantile(array, 0.95)),
        "max": float(array.max()),
    }


def broadcast_consistency(clean: DenseCleanBatch) -> dict[str, float | int]:
    message = np.asarray(clean.clean_message, dtype=np.float32)
    valid = np.asarray(clean.valid_edge_mask, dtype=bool)
    center = _masked_receiver_median(message, valid)
    deviation = np.linalg.norm(message - center[..., None, :], axis=-1)
    degree = valid.sum(axis=3)
    comparable = valid & (degree[..., None] >= 2)
    return _quantiles(deviation[comparable])


def _masked_metric(
    target: np.ndarray,
    score: np.ndarray,
    mask: np.ndarray,
) -> float:
    selected = np.asarray(mask, dtype=bool)
    return float(_binary_auroc(target[selected], score[selected]))


def oracle_metrics(
    clean: DenseCleanBatch,
    *,
    condition: SharedAttackConfig,
    protocol_seed: int,
) -> dict[str, float | int]:
    attacked = generate_shared_attack_batch(
        clean, condition, protocol_seed=protocol_seed
    )
    observed = attacked.observed_edge_mask
    residual = attacked.received_message - clean.clean_message
    scores = common_differential_scores(residual, observed)
    node_edge = attacked.node_attack_mask[..., None] & observed
    valid_sender = observed.any(axis=3)
    clean_node_edge = observed & (~node_edge)
    single_source = observed & np.logical_xor(
        node_edge, attacked.link_attack_mask
    )
    common_edge = np.broadcast_to(
        scores["common_score"][..., None], observed.shape
    )
    source_score = common_edge / (
        common_edge + scores["differential_score"] + 1e-8
    )
    return {
        "anomaly_auroc": _masked_metric(
            attacked.anomaly_label,
            scores["residual_score"],
            observed,
        ),
        "node_auroc": _masked_metric(
            attacked.node_attack_mask,
            scores["common_score"],
            valid_sender,
        ),
        "clean_node_link_auroc": _masked_metric(
            attacked.link_attack_mask,
            scores["differential_score"],
            clean_node_edge,
        ),
        "single_source_auroc": _masked_metric(
            node_edge,
            source_score,
            single_source,
        ),
        "observed_edges": int(observed.sum()),
        "single_source_edges": int(single_source.sum()),
    }


def _mean_seed_metric(
    per_seed: dict[int, dict[str, object]],
    section: str,
    metric: str,
) -> float:
    return float(
        np.mean(
            [
                float(per_seed[seed][section][metric])
                for seed in sorted(per_seed)
            ]
        )
    )


def main() -> None:
    args = _parse_args()
    tests = _parse_test_files(args.test_file)
    output = _validate_output(args.output)
    condition = _condition()
    per_seed: dict[int, dict[str, object]] = {}
    for seed, path in sorted(tests.items()):
        dataset = CleanCommunicationDataset([path])
        clean = dataset.batch(range(len(dataset)))
        result = {
            "clean_file": str(path),
            "episodes": len(dataset),
            "f0_broadcast_consistency": broadcast_consistency(clean),
            "f1_oracle": oracle_metrics(
                clean,
                condition=condition,
                protocol_seed=int(args.protocol_seed) + seed,
            ),
        }
        per_seed[seed] = result
        print(json.dumps({"seed": seed, **result}), flush=True)

    f0_max = max(
        float(per_seed[seed]["f0_broadcast_consistency"]["max"])
        for seed in per_seed
    )
    f1_metrics = {
        name: _mean_seed_metric(per_seed, "f1_oracle", name)
        for name in (
            "anomaly_auroc",
            "node_auroc",
            "clean_node_link_auroc",
            "single_source_auroc",
        )
    }
    decision = {
        "f0_pass": bool(f0_max <= 1e-5),
        "f1_pass": bool(
            min(
                f1_metrics["node_auroc"],
                f1_metrics["clean_node_link_auroc"],
                f1_metrics["single_source_auroc"],
            )
            >= 0.90
        ),
        "f0_max_broadcast_deviation": f0_max,
        "f1_three_seed_mean": f1_metrics,
    }
    payload = {
        "format": "vita_cdsta_f0_f1_v1",
        "condition": condition.__dict__,
        "protocol_seed": int(args.protocol_seed),
        "per_seed": per_seed,
        "decision": decision,
    }
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        json.dumps({"output": str(output), "decision": decision}),
        flush=True,
    )
    if not decision["f0_pass"] or not decision["f1_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
