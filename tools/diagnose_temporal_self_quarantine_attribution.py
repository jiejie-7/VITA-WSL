#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vita.components.persistent_transient_factor_graph import (
    PersistentTransientFactorGraph,
    PersistentTransientFactorGraphConfig,
)
from tools.diagnose_common_differential_attribution import _condition
from tools.diagnose_quarantined_predictor_attribution import (
    _MetricCollector,
    _load_predictor,
)
from tools.diagnose_self_quarantine_attribution import (
    _adaptive_scores,
    _detection_delays,
    _mean_metric,
    calibrate_local_threshold,
)
from tools.stage4_anomaly_evidence_data import (
    CleanCommunicationDataset,
    generate_shared_attack_batch,
)


OUTPUT_ROOT = (
    ROOT / "runs/structural_attribution/stage7_common_differential"
).resolve()
NODE_POSTERIOR_THRESHOLD = 0.5


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "F3b diagnostic for label-free self-quarantine evidence followed "
            "by the fixed persistent-transient factor graph."
        )
    )
    parser.add_argument("--validation-file", type=Path, required=True)
    parser.add_argument(
        "--test-file",
        action="append",
        required=True,
        help="Seed and clean dataset as SEED=PATH; repeat for seeds 1/2/3.",
    )
    parser.add_argument("--predictor-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--protocol-seed", type=int, default=17001)
    parser.add_argument("--local-clean-quantile", type=float, default=0.99)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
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
        raise ValueError("formal F3b requires test seeds 1, 2, and 3")
    return result


def _validate_args(args: argparse.Namespace) -> None:
    args.validation_file = args.validation_file.expanduser().resolve()
    args.predictor_checkpoint = args.predictor_checkpoint.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    for path in (args.validation_file, args.predictor_checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)
    if int(args.batch_size) <= 0:
        raise ValueError("--batch-size must be positive")
    if not 0.0 < float(args.local_clean_quantile) < 1.0:
        raise ValueError("--local-clean-quantile must be in (0, 1)")
    if OUTPUT_ROOT not in args.output.parents:
        raise ValueError(f"--output must be under {OUTPUT_ROOT}")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)


def temporal_factor_scores(
    residual_score: np.ndarray,
    evidence_mask: np.ndarray,
    drop_mask: np.ndarray,
    *,
    residual_threshold: float,
    false_positive_rate: float,
) -> dict[str, np.ndarray]:
    """Infer source posteriors from label-free binary anomaly evidence."""

    residual = np.asarray(residual_score, dtype=np.float32)
    observed = np.asarray(evidence_mask, dtype=bool)
    dropped = np.asarray(drop_mask, dtype=bool)
    if residual.shape != observed.shape or residual.shape != dropped.shape:
        raise ValueError("residual, evidence, and drop masks must have equal shape")
    anomaly_evidence = (residual > float(residual_threshold)).astype(np.float32)
    valid = observed | dropped
    teacher = PersistentTransientFactorGraph(
        PersistentTransientFactorGraphConfig(
            initial_node_prob=0.2,
            node_stay_prob=0.98,
            node_onset_prob=0.005,
            link_attack_prob=0.1,
            false_positive_rate=float(false_positive_rate),
            false_negative_rate=0.0,
            use_temporal=True,
        )
    )
    with torch.no_grad():
        output = teacher(
            torch.from_numpy(anomaly_evidence),
            torch.from_numpy(valid.astype(np.float32)),
            torch.from_numpy(dropped.astype(np.float32)),
        )
    return {
        "residual_score": residual,
        "common_score": output["node_posterior"].numpy(),
        "differential_score": output["edge_posterior"].numpy(),
        "anomaly_evidence": anomaly_evidence,
        "max_normalization_error": np.asarray(
            float(output["normalization_error"].max().item())
        ),
    }


def _rate(numerator: int, denominator: int) -> float:
    return float(numerator / max(denominator, 1))


def _accumulate_onset_trajectory(
    attacked,
    node_score: np.ndarray,
    sender_valid: np.ndarray,
    *,
    risk_sum: np.ndarray,
    sample_count: np.ndarray,
    risk_ge_03_count: np.ndarray,
    risk_ge_05_count: np.ndarray,
) -> None:
    """Accumulate attack-onset risk without changing inference decisions."""

    horizon = int(risk_sum.size)
    for batch_index in range(node_score.shape[0]):
        episode_length = int(attacked.episode_length[batch_index])
        for sender_index in range(node_score.shape[2]):
            onset = int(
                attacked.node_onset_index[batch_index, sender_index]
            )
            if onset < 0:
                continue
            for offset in range(horizon):
                time_index = onset + offset
                if time_index >= episode_length:
                    break
                if not sender_valid[batch_index, time_index, sender_index]:
                    continue
                risk = float(
                    node_score[batch_index, time_index, sender_index]
                )
                risk_sum[offset] += risk
                sample_count[offset] += 1
                risk_ge_03_count[offset] += int(risk >= 0.3)
                risk_ge_05_count[offset] += int(risk >= 0.5)


def _trajectory_result(
    risk_sum: np.ndarray,
    sample_count: np.ndarray,
    risk_ge_03_count: np.ndarray,
    risk_ge_05_count: np.ndarray,
) -> dict[str, list[float | int]]:
    denominator = np.maximum(sample_count, 1)
    mean_risk = risk_sum / denominator
    return {
        "offset": list(range(int(risk_sum.size))),
        "sample_count": sample_count.astype(int).tolist(),
        "mean_node_risk": mean_risk.tolist(),
        "malicious_message_availability_upper_bound": (1.0 - mean_risk).tolist(),
        "risk_ge_0p3_rate": (risk_ge_03_count / denominator).tolist(),
        "risk_ge_0p5_rate": (risk_ge_05_count / denominator).tolist(),
    }


def _observable_detection_statistics(
    attacked,
    node_score: np.ndarray,
    sender_valid: np.ndarray,
) -> dict[str, object]:
    """Measure delay only while attacked messages can actually be received."""

    delay_from_first_observed: list[int] = []
    exposures_before_detection: list[int] = []
    censored_exposures: list[int] = []
    attack_instances = 0
    observable_instances = 0
    detected_instances = 0
    for batch_index in range(node_score.shape[0]):
        episode_length = int(attacked.episode_length[batch_index])
        for sender_index in range(node_score.shape[2]):
            onset = int(
                attacked.node_onset_index[batch_index, sender_index]
            )
            if onset < 0:
                continue
            attack_instances += 1
            times = np.flatnonzero(
                (np.arange(node_score.shape[1]) >= onset)
                & (np.arange(node_score.shape[1]) < episode_length)
                & sender_valid[batch_index, :, sender_index]
            )
            if times.size == 0:
                continue
            observable_instances += 1
            detected = times[
                node_score[batch_index, times, sender_index]
                > NODE_POSTERIOR_THRESHOLD
            ]
            if detected.size == 0:
                censored_exposures.append(int(times.size))
                continue
            detected_instances += 1
            first_detected = int(detected[0])
            exposure_index = int(np.searchsorted(times, first_detected))
            delay_from_first_observed.append(
                first_detected - int(times[0])
            )
            exposures_before_detection.append(exposure_index)
            censored_exposures.append(exposure_index)
    return {
        "attack_instances": attack_instances,
        "observable_instances": observable_instances,
        "detected_instances": detected_instances,
        "delay_from_first_observed": delay_from_first_observed,
        "exposures_before_detection": exposures_before_detection,
        "censored_exposures": censored_exposures,
    }


def _dataset_metrics(
    dataset: CleanCommunicationDataset,
    predictor: torch.nn.Module,
    *,
    batch_size: int,
    protocol_seed: int,
    residual_threshold: float,
    false_positive_rate: float,
    device: torch.device,
) -> dict[str, object]:
    collector = _MetricCollector()
    clean_node_count = 0
    false_isolation_count = 0
    degree1_clean_count = 0
    degree1_false_count = 0
    degree2_clean_count = 0
    degree2_false_count = 0
    clean_edge_count = 0
    clean_edge_update_count = 0
    attack_edge_count = 0
    attack_edge_update_count = 0
    delays: list[int] = []
    max_normalization_error = 0.0
    risk_sum = np.zeros(6, dtype=np.float64)
    sample_count = np.zeros(6, dtype=np.int64)
    risk_ge_03_count = np.zeros(6, dtype=np.int64)
    risk_ge_05_count = np.zeros(6, dtype=np.int64)
    observable_attack_instances = 0
    observable_instances = 0
    observable_detected_instances = 0
    observable_delays: list[int] = []
    exposure_delays: list[int] = []
    censored_exposures: list[int] = []
    for start in range(0, len(dataset), batch_size):
        indices = range(start, min(start + batch_size, len(dataset)))
        clean = dataset.batch(indices)
        attacked = generate_shared_attack_batch(
            clean, _condition(), protocol_seed=protocol_seed
        )
        local_scores, available, update = _adaptive_scores(
            predictor,
            attacked,
            residual_threshold=residual_threshold,
            device=device,
        )
        scores = temporal_factor_scores(
            local_scores["residual_score"],
            available,
            attacked.drop_mask,
            residual_threshold=residual_threshold,
            false_positive_rate=false_positive_rate,
        )
        max_normalization_error = max(
            max_normalization_error,
            float(scores.pop("max_normalization_error")),
        )
        collector.add(attacked, scores=scores, evidence_mask=available)
        sender_valid = available.any(axis=3)
        isolated = scores["common_score"] > NODE_POSTERIOR_THRESHOLD
        clean_node = sender_valid & (~attacked.node_attack_mask)
        degree = available.sum(axis=3)
        degree1_clean = clean_node & (degree == 1)
        degree2_clean = clean_node & (degree >= 2)
        clean_node_count += int(clean_node.sum())
        false_isolation_count += int((clean_node & isolated).sum())
        degree1_clean_count += int(degree1_clean.sum())
        degree1_false_count += int((degree1_clean & isolated).sum())
        degree2_clean_count += int(degree2_clean.sum())
        degree2_false_count += int((degree2_clean & isolated).sum())
        clean_edge = available & (~attacked.anomaly_label)
        attacked_edge = available & attacked.anomaly_label
        clean_edge_count += int(clean_edge.sum())
        clean_edge_update_count += int((update & clean_edge).sum())
        attack_edge_count += int(attacked_edge.sum())
        attack_edge_update_count += int((update & attacked_edge).sum())
        delays.extend(
            _detection_delays(
                attacked,
                scores["common_score"],
                sender_valid,
                threshold=NODE_POSTERIOR_THRESHOLD,
            )
        )
        _accumulate_onset_trajectory(
            attacked,
            scores["common_score"],
            sender_valid,
            risk_sum=risk_sum,
            sample_count=sample_count,
            risk_ge_03_count=risk_ge_03_count,
            risk_ge_05_count=risk_ge_05_count,
        )
        observable = _observable_detection_statistics(
            attacked,
            scores["common_score"],
            sender_valid,
        )
        observable_attack_instances += int(
            observable["attack_instances"]
        )
        observable_instances += int(observable["observable_instances"])
        observable_detected_instances += int(
            observable["detected_instances"]
        )
        observable_delays.extend(observable["delay_from_first_observed"])
        exposure_delays.extend(observable["exposures_before_detection"])
        censored_exposures.extend(observable["censored_exposures"])
    result = collector.result()
    result.update(
        {
            "normal_node_false_isolation_rate": _rate(
                false_isolation_count, clean_node_count
            ),
            "degree1_false_isolation_rate": _rate(
                degree1_false_count, degree1_clean_count
            ),
            "degree2plus_false_isolation_rate": _rate(
                degree2_false_count, degree2_clean_count
            ),
            "clean_history_update_rate": _rate(
                clean_edge_update_count, clean_edge_count
            ),
            "attacked_history_update_rate": _rate(
                attack_edge_update_count, attack_edge_count
            ),
            "mean_node_detection_delay": float(
                np.mean(delays) if delays else float("nan")
            ),
            "node_attack_instances": int(len(delays)),
            "max_normalization_error": max_normalization_error,
            "attack_onset_trajectory": _trajectory_result(
                risk_sum,
                sample_count,
                risk_ge_03_count,
                risk_ge_05_count,
            ),
            "observable_detection": {
                "attack_instances": observable_attack_instances,
                "observable_instances": observable_instances,
                "detected_instances": observable_detected_instances,
                "no_exposure_rate": _rate(
                    observable_attack_instances - observable_instances,
                    observable_attack_instances,
                ),
                "detection_rate": _rate(
                    observable_detected_instances,
                    observable_instances,
                ),
                "mean_delay_from_first_observed": float(
                    np.mean(observable_delays)
                    if observable_delays
                    else float("nan")
                ),
                "mean_exposures_before_detection": float(
                    np.mean(exposure_delays)
                    if exposure_delays
                    else float("nan")
                ),
                "censored_mean_exposures_until_detection_or_end": float(
                    np.mean(censored_exposures)
                    if censored_exposures
                    else float("nan")
                ),
            },
        }
    )
    return result


def main() -> None:
    args = _parse_args()
    tests = _parse_test_files(args.test_file)
    _validate_args(args)
    device = torch.device(args.device)
    predictor, checkpoint = _load_predictor(args.predictor_checkpoint, device)
    validation = CleanCommunicationDataset([args.validation_file])
    residual_threshold = calibrate_local_threshold(
        predictor,
        validation,
        batch_size=int(args.batch_size),
        quantile=float(args.local_clean_quantile),
        device=device,
    )
    false_positive_rate = 1.0 - float(args.local_clean_quantile)
    per_seed: dict[int, dict[str, object]] = {}
    for seed, path in sorted(tests.items()):
        metrics = _dataset_metrics(
            CleanCommunicationDataset([path]),
            predictor,
            batch_size=int(args.batch_size),
            protocol_seed=int(args.protocol_seed) + seed,
            residual_threshold=residual_threshold,
            false_positive_rate=false_positive_rate,
            device=device,
        )
        per_seed[seed] = metrics
        print(json.dumps({"seed": seed, "metrics": metrics}), flush=True)
    metric_names = (
        "anomaly_auroc",
        "node_auroc",
        "clean_node_link_auroc",
        "single_source_auroc",
        "normal_node_false_isolation_rate",
        "degree1_false_isolation_rate",
        "degree2plus_false_isolation_rate",
        "clean_history_update_rate",
        "attacked_history_update_rate",
        "mean_node_detection_delay",
        "max_normalization_error",
    )
    mean = {name: _mean_metric(per_seed, name) for name in metric_names}
    trajectory_names = (
        "mean_node_risk",
        "malicious_message_availability_upper_bound",
        "risk_ge_0p3_rate",
        "risk_ge_0p5_rate",
    )
    mean_trajectory = {
        name: np.mean(
            [per_seed[seed]["attack_onset_trajectory"][name] for seed in sorted(per_seed)],
            axis=0,
        ).tolist()
        for name in trajectory_names
    }
    observable_names = (
        "no_exposure_rate",
        "detection_rate",
        "mean_delay_from_first_observed",
        "mean_exposures_before_detection",
        "censored_mean_exposures_until_detection_or_end",
    )
    mean_observable = {
        name: float(
            np.mean(
                [per_seed[seed]["observable_detection"][name] for seed in sorted(per_seed)]
            )
        )
        for name in observable_names
    }
    decision = {
        "f3b_pass": bool(
            min(
                mean["anomaly_auroc"],
                mean["node_auroc"],
                mean["clean_node_link_auroc"],
                mean["single_source_auroc"],
            )
            >= 0.75
            and mean["normal_node_false_isolation_rate"] <= 0.15
            and mean["mean_node_detection_delay"] <= 3.0
            and mean["max_normalization_error"] <= 1e-5
        ),
        "three_seed_mean": mean,
        "three_seed_mean_attack_onset_trajectory": mean_trajectory,
        "three_seed_mean_observable_detection": mean_observable,
    }
    payload = {
        "format": "vita_cdsta_f3b_temporal_v1",
        "condition": asdict(_condition()),
        "predictor_checkpoint": str(args.predictor_checkpoint),
        "predictor_checkpoint_kind": checkpoint.get("kind"),
        "source_supervision_used": False,
        "source_masks_used_for": ["attack_generation", "offline_evaluation_only"],
        "calibration": {
            "local_residual_threshold": residual_threshold,
            "local_clean_quantile": float(args.local_clean_quantile),
            "factor_graph_false_positive_rate": false_positive_rate,
            "factor_graph_false_negative_rate": 0.0,
            "node_posterior_threshold": NODE_POSTERIOR_THRESHOLD,
        },
        "protocol_seed": int(args.protocol_seed),
        "per_seed": per_seed,
        "decision": decision,
    }
    args.output.write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(json.dumps({"output": str(args.output), "decision": decision}), flush=True)
    if not decision["f3b_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
