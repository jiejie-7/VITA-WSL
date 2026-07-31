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
from tools.diagnose_quarantined_predictor_attribution import _load_predictor
from tools.diagnose_self_quarantine_attribution import (
    _adaptive_scores,
    calibrate_local_threshold,
)
from tools.diagnose_structural_source_identifiability import _binary_auroc
from tools.stage4_anomaly_evidence_data import (
    CleanCommunicationDataset,
    _stable_seed,
    _unit_directions,
    apply_shared_operator_v2,
    generate_shared_attack_batch,
)


OUTPUT_ROOT = (
    ROOT / "runs/structural_attribution/stage7_common_differential"
).resolve()
NODE_THRESHOLD = 0.5
SUMMARY_CONFIDENCE_REPORTS = 3.0
MESSAGE_BYTES = 128 * 4


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "F3c diagnostic for one-step delayed, uint8, attacked "
            "cross-receiver summaries."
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
    parser.add_argument("--protocol-seed", type=int, default=19001)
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
        raise ValueError("formal F3c requires test seeds 1, 2, and 3")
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


def quantize_summary_score(score: np.ndarray) -> np.ndarray:
    clean = np.nan_to_num(
        np.asarray(score, dtype=np.float32),
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )
    return np.rint(np.clip(clean, 0.0, 1.0) * 255.0).astype(np.uint8)


def dequantize_summary_score(score: np.ndarray) -> np.ndarray:
    if np.asarray(score).dtype != np.uint8:
        raise TypeError("quantized summary scores must use uint8")
    return np.asarray(score, dtype=np.float32) / 255.0


def delayed_local_reports(
    local_score: np.ndarray,
    local_available: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    score = np.asarray(local_score, dtype=np.float32)
    available = np.asarray(local_available, dtype=bool)
    if score.shape != available.shape or score.ndim != 4:
        raise ValueError("local score and availability must have shape [B,T,S,R]")
    delayed_score = np.zeros_like(score)
    delayed_available = np.zeros_like(available)
    delayed_score[:, 1:] = score[:, :-1]
    delayed_available[:, 1:] = available[:, :-1]
    return delayed_score, delayed_available


def _attack_summary_packets(
    delayed_score: np.ndarray,
    delayed_available: np.ndarray,
    transport_valid: np.ndarray,
    node_attack: np.ndarray,
    link_attack: np.ndarray,
    drop: np.ndarray,
    episode_tokens: tuple[str, ...],
    *,
    protocol_seed: int,
    epsilon: float,
) -> tuple[np.ndarray, np.ndarray]:
    batch, time, source_count, reporter_count = delayed_score.shape
    if source_count != reporter_count:
        raise ValueError("F3c requires shared agent IDs for sources and reporters")
    target_count = transport_valid.shape[-1]
    quantized = dequantize_summary_score(
        quantize_summary_score(delayed_score)
    )
    reporter_payload = quantized.transpose(0, 1, 3, 2)
    anchor = np.ones(
        (batch, time, reporter_count, 1), dtype=np.float32
    )
    reporter_payload = np.concatenate((reporter_payload, anchor), axis=-1)
    payload = np.broadcast_to(
        reporter_payload[:, :, :, None, :],
        (
            batch,
            time,
            reporter_count,
            target_count,
            source_count + 1,
        ),
    ).copy()
    node_direction = np.zeros(
        (batch, 1, reporter_count, 1, source_count + 1),
        dtype=np.float32,
    )
    link_direction = np.zeros_like(payload)
    for batch_index, token in enumerate(episode_tokens):
        node_rng = np.random.RandomState(
            _stable_seed(
                token,
                protocol_seed=protocol_seed,
                namespace="summary_node_directions",
            )
        )
        link_rng = np.random.RandomState(
            _stable_seed(
                token,
                protocol_seed=protocol_seed,
                namespace="summary_link_directions",
            )
        )
        node_direction[batch_index, 0, :, 0] = _unit_directions(
            node_rng,
            (reporter_count, source_count + 1),
            operator="norm_bounded_random",
        )
        link_direction[batch_index] = _unit_directions(
            link_rng,
            (
                time,
                reporter_count,
                target_count,
                source_count + 1,
            ),
            operator="norm_bounded_random",
        )
    node_edge = node_attack[..., None] & transport_valid
    after_node, _ = apply_shared_operator_v2(
        payload,
        node_edge,
        node_direction,
        epsilon,
    )
    after_link, _ = apply_shared_operator_v2(
        after_node,
        link_attack & transport_valid,
        link_direction,
        epsilon,
    )
    attacked_score = np.clip(after_link[..., :source_count], 0.0, 1.0)
    attacked_score = dequantize_summary_score(
        quantize_summary_score(attacked_score)
    )
    transport_observed = transport_valid & (~drop)
    report_presence = delayed_available.transpose(0, 1, 3, 2)
    return attacked_score, transport_observed & report_presence.any(axis=-1)[..., None]


def aggregate_delayed_summary(
    delayed_score: np.ndarray,
    delayed_available: np.ndarray,
    transport_valid: np.ndarray,
    node_attack: np.ndarray,
    link_attack: np.ndarray,
    drop: np.ndarray,
    episode_tokens: tuple[str, ...],
    *,
    protocol_seed: int,
    epsilon: float,
    shuffle_sender_ids: bool = False,
) -> dict[str, np.ndarray | float]:
    score = np.asarray(delayed_score, dtype=np.float32)
    available = np.asarray(delayed_available, dtype=bool)
    valid = np.asarray(transport_valid, dtype=bool)
    if score.shape != available.shape:
        raise ValueError("delayed score and availability must match")
    batch, time, source_count, reporter_count = score.shape
    if valid.shape != (batch, time, reporter_count, reporter_count):
        raise ValueError("transport graph must have shape [B,T,R,R]")
    packet_score, transport_observed = _attack_summary_packets(
        score,
        available,
        valid,
        np.asarray(node_attack, dtype=bool),
        np.asarray(link_attack, dtype=bool),
        np.asarray(drop, dtype=bool),
        episode_tokens,
        protocol_seed=protocol_seed,
        epsilon=epsilon,
    )
    summary = np.zeros(
        (batch, time, source_count, reporter_count), dtype=np.float32
    )
    report_count = np.zeros_like(summary, dtype=np.int16)
    for batch_index in range(batch):
        for time_index in range(time):
            for source_index in range(source_count):
                for target_index in range(reporter_count):
                    reporter_mask = (
                        available[batch_index, time_index, source_index]
                        & transport_observed[
                            batch_index, time_index, :, target_index
                        ]
                    )
                    reporter_mask[source_index] = False
                    reporter_mask[target_index] = False
                    reporters = np.flatnonzero(reporter_mask)
                    if reporters.size == 0:
                        continue
                    values = packet_score[
                        batch_index,
                        time_index,
                        reporters,
                        target_index,
                        source_index,
                    ]
                    summary[
                        batch_index, time_index, source_index, target_index
                    ] = float(np.median(values))
                    report_count[
                        batch_index, time_index, source_index, target_index
                    ] = int(reporters.size)
    confidence = np.clip(
        report_count.astype(np.float32) / SUMMARY_CONFIDENCE_REPORTS,
        0.0,
        1.0,
    )
    if shuffle_sender_ids:
        summary = np.roll(summary, shift=1, axis=2)
        confidence = np.roll(confidence, shift=1, axis=2)
        report_count = np.roll(report_count, shift=1, axis=2)
    report_entries = int(available.sum())
    active_agent_steps = int(batch * time * reporter_count)
    bytes_per_agent_step = (
        2.0 * report_entries / max(active_agent_steps, 1)
    )
    return {
        "summary_score": summary,
        "summary_confidence": confidence,
        "report_count": report_count,
        "bytes_per_agent_step": float(bytes_per_agent_step),
        "message_byte_ratio": float(bytes_per_agent_step / MESSAGE_BYTES),
    }


def distributed_factor_scores(
    local_evidence: np.ndarray,
    local_available: np.ndarray,
    summary_score: np.ndarray,
    summary_confidence: np.ndarray,
    *,
    false_positive_rate: float,
) -> dict[str, np.ndarray]:
    local = np.asarray(local_evidence, dtype=np.float32)
    available = np.asarray(local_available, dtype=np.float32)
    summary = np.asarray(summary_score, dtype=np.float32)
    confidence = np.asarray(summary_confidence, dtype=np.float32)
    if not (
        local.shape == available.shape == summary.shape == confidence.shape
    ):
        raise ValueError("all distributed evidence tensors must have equal shape")
    batch, time, sender, receiver = local.shape
    local_flat = local.transpose(0, 3, 1, 2).reshape(
        batch * receiver, time, sender
    )
    available_flat = available.transpose(0, 3, 1, 2).reshape(
        batch * receiver, time, sender
    )
    summary_flat = summary.transpose(0, 3, 1, 2).reshape(
        batch * receiver, time, sender
    )
    confidence_flat = confidence.transpose(0, 3, 1, 2).reshape(
        batch * receiver, time, sender
    )
    evidence = np.stack((local_flat, summary_flat), axis=-1)
    valid = np.stack((available_flat, confidence_flat), axis=-1)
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
            torch.from_numpy(evidence),
            torch.from_numpy(valid),
        )
    node = output["node_posterior"].numpy().reshape(
        batch, receiver, time, sender
    ).transpose(0, 2, 3, 1)
    edge = output["edge_posterior"].numpy()[..., 0].reshape(
        batch, receiver, time, sender
    ).transpose(0, 2, 3, 1)
    return {
        "node_score": node,
        "edge_score": edge,
        "max_normalization_error": np.asarray(
            float(output["normalization_error"].max().item())
        ),
    }


class _DistributedCollector:
    def __init__(self) -> None:
        self.values: dict[str, list[np.ndarray]] = {
            "anomaly_target": [],
            "anomaly_score": [],
            "node_target": [],
            "node_score": [],
            "link_target": [],
            "link_score": [],
            "source_target": [],
            "source_score": [],
        }
        self.normal_count = 0
        self.false_isolation_count = 0
        self.observable_instances = 0
        self.detected_instances = 0
        self.observable_delays: list[int] = []
        self.exposure_delays: list[int] = []
        self.max_normalization_error = 0.0

    def add(
        self,
        attacked,
        residual_score: np.ndarray,
        available: np.ndarray,
        scores: dict[str, np.ndarray],
    ) -> None:
        evidence = np.asarray(available, dtype=bool)
        node_edge = attacked.node_attack_mask[..., None] & evidence
        clean_node_edge = evidence & (~node_edge)
        single_source = evidence & np.logical_xor(
            node_edge, attacked.link_attack_mask
        )
        node_score = scores["node_score"]
        edge_score = scores["edge_score"]
        source_score = node_score / (node_score + edge_score + 1e-8)
        self.values["anomaly_target"].append(
            attacked.anomaly_label[evidence]
        )
        self.values["anomaly_score"].append(residual_score[evidence])
        self.values["node_target"].append(node_edge[evidence])
        self.values["node_score"].append(node_score[evidence])
        self.values["link_target"].append(
            attacked.link_attack_mask[clean_node_edge]
        )
        self.values["link_score"].append(edge_score[clean_node_edge])
        self.values["source_target"].append(node_edge[single_source])
        self.values["source_score"].append(source_score[single_source])
        normal = evidence & (~node_edge)
        self.normal_count += int(normal.sum())
        self.false_isolation_count += int(
            (normal & (node_score > NODE_THRESHOLD)).sum()
        )
        self.max_normalization_error = max(
            self.max_normalization_error,
            float(scores["max_normalization_error"]),
        )
        batch, _, sender, receiver = node_score.shape
        for batch_index in range(batch):
            episode_length = int(attacked.episode_length[batch_index])
            for sender_index in range(sender):
                onset = int(
                    attacked.node_onset_index[batch_index, sender_index]
                )
                if onset < 0:
                    continue
                for receiver_index in range(receiver):
                    times = np.flatnonzero(
                        (np.arange(node_score.shape[1]) >= onset)
                        & (np.arange(node_score.shape[1]) < episode_length)
                        & evidence[
                            batch_index, :, sender_index, receiver_index
                        ]
                    )
                    if times.size == 0:
                        continue
                    self.observable_instances += 1
                    detected = times[
                        node_score[
                            batch_index,
                            times,
                            sender_index,
                            receiver_index,
                        ]
                        > NODE_THRESHOLD
                    ]
                    if detected.size == 0:
                        continue
                    self.detected_instances += 1
                    first = int(detected[0])
                    self.observable_delays.append(first - int(times[0]))
                    self.exposure_delays.append(
                        int(np.searchsorted(times, first))
                    )

    def result(self) -> dict[str, float | int]:
        arrays = {
            name: np.concatenate(parts)
            for name, parts in self.values.items()
        }
        return {
            "anomaly_auroc": float(
                _binary_auroc(
                    arrays["anomaly_target"], arrays["anomaly_score"]
                )
            ),
            "node_auroc": float(
                _binary_auroc(arrays["node_target"], arrays["node_score"])
            ),
            "clean_node_link_auroc": float(
                _binary_auroc(arrays["link_target"], arrays["link_score"])
            ),
            "single_source_auroc": float(
                _binary_auroc(
                    arrays["source_target"], arrays["source_score"]
                )
            ),
            "normal_false_isolation_rate": float(
                self.false_isolation_count / max(self.normal_count, 1)
            ),
            "observable_detection_rate": float(
                self.detected_instances / max(self.observable_instances, 1)
            ),
            "mean_delay_from_first_observed": float(
                np.mean(self.observable_delays)
                if self.observable_delays
                else float("nan")
            ),
            "mean_exposures_before_detection": float(
                np.mean(self.exposure_delays)
                if self.exposure_delays
                else float("nan")
            ),
            "max_normalization_error": self.max_normalization_error,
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
    collectors = {
        "local_temporal": _DistributedCollector(),
        "attacked_summary": _DistributedCollector(),
        "shuffled_summary": _DistributedCollector(),
    }
    byte_values = []
    ratio_values = []
    for start in range(0, len(dataset), batch_size):
        indices = range(start, min(start + batch_size, len(dataset)))
        clean = dataset.batch(indices)
        attacked = generate_shared_attack_batch(
            clean, _condition(), protocol_seed=protocol_seed
        )
        local_scores, available, _ = _adaptive_scores(
            predictor,
            attacked,
            residual_threshold=residual_threshold,
            device=device,
        )
        local_evidence = (
            local_scores["residual_score"] > float(residual_threshold)
        ).astype(np.float32)
        delayed_score, delayed_available = delayed_local_reports(
            local_evidence, available
        )
        summary = aggregate_delayed_summary(
            delayed_score,
            delayed_available,
            attacked.valid_edge_mask,
            attacked.node_attack_mask,
            attacked.link_attack_mask,
            attacked.drop_mask,
            attacked.episode_token,
            protocol_seed=protocol_seed + 7919,
            epsilon=float(_condition().epsilon),
        )
        shuffled = aggregate_delayed_summary(
            delayed_score,
            delayed_available,
            attacked.valid_edge_mask,
            attacked.node_attack_mask,
            attacked.link_attack_mask,
            attacked.drop_mask,
            attacked.episode_token,
            protocol_seed=protocol_seed + 7919,
            epsilon=float(_condition().epsilon),
            shuffle_sender_ids=True,
        )
        zero = np.zeros_like(local_evidence)
        mode_inputs = {
            "local_temporal": (zero, zero),
            "attacked_summary": (
                summary["summary_score"],
                summary["summary_confidence"],
            ),
            "shuffled_summary": (
                shuffled["summary_score"],
                shuffled["summary_confidence"],
            ),
        }
        for mode, (summary_score, confidence) in mode_inputs.items():
            scores = distributed_factor_scores(
                local_evidence,
                available,
                summary_score,
                confidence,
                false_positive_rate=false_positive_rate,
            )
            collectors[mode].add(
                attacked,
                local_scores["residual_score"],
                available,
                scores,
            )
        byte_values.append(float(summary["bytes_per_agent_step"]))
        ratio_values.append(float(summary["message_byte_ratio"]))
    return {
        "modes": {
            mode: collector.result()
            for mode, collector in collectors.items()
        },
        "communication": {
            "bytes_per_agent_step": float(np.mean(byte_values)),
            "message_byte_ratio": float(np.mean(ratio_values)),
            "encoding": "1 byte sender_id + 1 byte uint8 score per report",
        },
    }


def _mean(
    per_seed: dict[int, dict[str, object]],
    mode: str,
    metric: str,
) -> float:
    return float(
        np.mean(
            [
                float(per_seed[seed]["modes"][mode][metric])
                for seed in sorted(per_seed)
            ]
        )
    )


def main() -> None:
    args = _parse_args()
    tests = _parse_test_files(args.test_file)
    _validate_args(args)
    device = torch.device(args.device)
    predictor, checkpoint = _load_predictor(args.predictor_checkpoint, device)
    residual_threshold = calibrate_local_threshold(
        predictor,
        CleanCommunicationDataset([args.validation_file]),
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
        "normal_false_isolation_rate",
        "observable_detection_rate",
        "mean_delay_from_first_observed",
        "mean_exposures_before_detection",
        "max_normalization_error",
    )
    mean_modes = {
        mode: {
            metric: _mean(per_seed, mode, metric)
            for metric in metric_names
        }
        for mode in (
            "local_temporal",
            "attacked_summary",
            "shuffled_summary",
        )
    }
    mean_bytes = float(
        np.mean(
            [
                per_seed[seed]["communication"]["bytes_per_agent_step"]
                for seed in sorted(per_seed)
            ]
        )
    )
    mean_ratio = float(
        np.mean(
            [
                per_seed[seed]["communication"]["message_byte_ratio"]
                for seed in sorted(per_seed)
            ]
        )
    )
    main = mean_modes["attacked_summary"]
    local = mean_modes["local_temporal"]
    shuffled = mean_modes["shuffled_summary"]
    decision = {
        "f3c_pass": bool(
            main["single_source_auroc"] >= 0.75
            and (
                main["single_source_auroc"]
                - local["single_source_auroc"]
            )
            >= 0.10
            and (
                main["single_source_auroc"]
                - shuffled["single_source_auroc"]
            )
            >= 0.05
            and main["normal_false_isolation_rate"] <= 0.15
            and main["observable_detection_rate"] >= 0.95
            and main["mean_delay_from_first_observed"] <= 2.0
            and mean_ratio <= 0.10
            and main["max_normalization_error"] <= 1e-5
        ),
        "attacked_summary_minus_local_source_auroc": float(
            main["single_source_auroc"]
            - local["single_source_auroc"]
        ),
        "attacked_summary_minus_shuffled_source_auroc": float(
            main["single_source_auroc"]
            - shuffled["single_source_auroc"]
        ),
        "three_seed_mean_modes": mean_modes,
        "three_seed_mean_communication": {
            "bytes_per_agent_step": mean_bytes,
            "message_byte_ratio": mean_ratio,
        },
    }
    payload = {
        "format": "vita_cdsta_f3c_delayed_quantized_summary_v1",
        "condition": asdict(_condition()),
        "predictor_checkpoint": str(args.predictor_checkpoint),
        "predictor_checkpoint_kind": checkpoint.get("kind"),
        "source_supervision_used": False,
        "source_masks_used_for": [
            "attack_generation",
            "summary_transport_corruption",
            "offline_evaluation_only",
        ],
        "summary_protocol": {
            "delay_steps": 1,
            "score_quantization_bits": 8,
            "sender_id_bytes": 1,
            "score_bytes": 1,
            "aggregation": "median",
            "confidence_reports": SUMMARY_CONFIDENCE_REPORTS,
            "exclude_sender_self_report": True,
            "exclude_target_self_report": True,
            "transport": "existing local graph with node/link/drop masks",
        },
        "calibration": {
            "local_residual_threshold": residual_threshold,
            "local_clean_quantile": float(args.local_clean_quantile),
            "factor_graph_false_positive_rate": false_positive_rate,
            "factor_graph_false_negative_rate": 0.0,
            "node_posterior_threshold": NODE_THRESHOLD,
        },
        "protocol_seed": int(args.protocol_seed),
        "per_seed": per_seed,
        "decision": decision,
    }
    args.output.write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(json.dumps({"output": str(args.output), "decision": decision}), flush=True)
    if not decision["f3c_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
