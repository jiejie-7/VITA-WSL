#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.vita.components.persistent_transient_factor_graph import (
    PersistentTransientFactorGraph,
    PersistentTransientFactorGraphConfig,
)


MODES = {
    "single_frame": (False, False),
    "temporal_only": (True, False),
    "multi_receiver_only": (False, True),
    "temporal_multi_receiver": (True, True),
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose persistent-node/transient-link structural identifiability."
    )
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--episode-length", type=int, default=64)
    parser.add_argument("--senders", type=int, default=10)
    parser.add_argument("--max-receivers", type=int, default=5)
    parser.add_argument("--node-rate", type=float, default=0.2)
    parser.add_argument("--link-rate", type=float, default=0.1)
    parser.add_argument("--drop-rate", type=float, default=0.1)
    parser.add_argument("--node-stay-prob", type=float, default=0.98)
    parser.add_argument("--node-onset-prob", type=float, default=0.005)
    parser.add_argument("--data-seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument(
        "--false-positive-rates", type=float, nargs="+", default=[0.0, 0.05, 0.1]
    )
    parser.add_argument(
        "--false-negative-rates", type=float, nargs="+", default=[0.0, 0.05, 0.1]
    )
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    for name in ("episodes", "episode_length", "senders", "max_receivers"):
        if int(getattr(args, name)) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    for name in ("node_rate", "link_rate", "drop_rate", "node_stay_prob", "node_onset_prob"):
        value = float(getattr(args, name))
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"--{name.replace('_', '-')} must be in [0, 1]")
    for name in ("false_positive_rates", "false_negative_rates"):
        for value in getattr(args, name):
            if not 0.0 <= float(value) < 0.5:
                raise ValueError(f"--{name.replace('_', '-')} must be in [0, 0.5)")
    if len(set(int(seed) for seed in args.data_seeds)) < 3:
        raise ValueError("--data-seeds must contain at least three distinct seeds")
    required_noise_rates = (0.0, 0.05, 0.1)
    for name in ("false_positive_rates", "false_negative_rates"):
        rates = np.asarray(getattr(args, name), dtype=np.float64)
        if not all(np.isclose(rates, required).any() for required in required_noise_rates):
            raise ValueError(
                f"--{name.replace('_', '-')} must include 0.0, 0.05, and 0.1"
            )


def _degree_probabilities(max_receivers: int) -> np.ndarray:
    if max_receivers == 5:
        return np.asarray([0.02, 0.10, 0.18, 0.25, 0.25, 0.20], dtype=np.float64)
    weights = np.ones(max_receivers + 1, dtype=np.float64)
    weights[0] = 0.05
    if max_receivers >= 1:
        weights[1] = 0.15
    if max_receivers >= 2:
        weights[2:] = np.linspace(1.0, 2.0, max_receivers - 1)
    return weights / weights.sum()


def generate_protocol_sequences(args: argparse.Namespace, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.RandomState(seed)
    e, t, s, r = args.episodes, args.episode_length, args.senders, args.max_receivers
    probabilities = _degree_probabilities(r)
    degree = rng.choice(np.arange(r + 1), size=(e, s), p=probabilities)
    valid_static = np.zeros((e, s, r), dtype=bool)
    for episode_index in range(e):
        for sender_index in range(s):
            count = int(degree[episode_index, sender_index])
            if count:
                selected = rng.choice(r, size=count, replace=False)
                valid_static[episode_index, sender_index, selected] = True
    valid = np.broadcast_to(valid_static[:, None], (e, t, s, r)).copy()

    node_episode = rng.rand(e, s) < float(args.node_rate)
    node = np.broadcast_to(node_episode[:, None], (e, t, s)).copy()
    drop = (rng.rand(e, t, s, r) < float(args.drop_rate)) & valid
    link = (
        (rng.rand(e, t, s, r) < float(args.link_rate))
        & valid
        & (~drop)
    )
    anomaly = (node[..., None] | link) & valid
    return {
        "episode_id": np.arange(e, dtype=np.int32),
        "time_index": np.arange(t, dtype=np.int32),
        "sender_index": np.arange(s, dtype=np.int32),
        "receiver_index": np.arange(r, dtype=np.int32),
        "valid_edge_mask": valid,
        "node_attack_mask": node,
        "edge_content_attack_mask": link,
        "edge_drop_mask": drop,
        "anomaly_label_c": anomaly,
        "out_degree": degree.astype(np.int16),
    }


def sample_noisy_anomaly_evidence(
    anomaly: np.ndarray,
    observed_mask: np.ndarray,
    *,
    false_positive_rate: float,
    false_negative_rate: float,
    seed: int,
) -> np.ndarray:
    rng = np.random.RandomState(seed)
    positive = np.asarray(anomaly, dtype=bool)
    false_negative = (rng.rand(*positive.shape) < false_negative_rate) & positive
    false_positive = (rng.rand(*positive.shape) < false_positive_rate) & (~positive)
    observed = (positive & (~false_negative)) | false_positive
    return (observed & np.asarray(observed_mask, dtype=bool)).astype(np.float32)


def _binary_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    positives = y_true == 1
    negatives = y_true == 0
    n_pos, n_neg = int(positives.sum()), int(negatives.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, scores.size + 1, dtype=np.float64)
    sorted_scores = scores[order]
    start = 0
    while start < sorted_scores.size:
        end = start + 1
        while end < sorted_scores.size and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + 1 + end)
        start = end
    rank_sum = float(ranks[positives].sum())
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def _average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    positives = int(y_true.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    sorted_y = y_true[order]
    sorted_scores = scores[order]
    true_positive = np.cumsum(sorted_y)
    false_positive = np.cumsum(1 - sorted_y)
    threshold_indices = np.r_[
        np.where(np.diff(sorted_scores))[0], sorted_scores.size - 1
    ]
    precision = true_positive[threshold_indices] / (
        true_positive[threshold_indices] + false_positive[threshold_indices]
    )
    recall = true_positive[threshold_indices] / positives
    recall_increment = recall - np.r_[0.0, recall[:-1]]
    return float(np.sum(recall_increment * precision))


def _ece(y_true: np.ndarray, scores: np.ndarray, bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    scores = np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)
    if y_true.size == 0:
        return float("nan")
    boundaries = np.linspace(0.0, 1.0, bins + 1)
    total = float(y_true.size)
    error = 0.0
    for index in range(bins):
        if index == bins - 1:
            selected = (scores >= boundaries[index]) & (scores <= boundaries[index + 1])
        else:
            selected = (scores >= boundaries[index]) & (scores < boundaries[index + 1])
        count = int(selected.sum())
        if count:
            error += count / total * abs(float(scores[selected].mean() - y_true[selected].mean()))
    return float(error)


def _binary_metrics(target: np.ndarray, score: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    selected = np.asarray(mask, dtype=bool)
    y = np.asarray(target, dtype=np.int64)[selected]
    p = np.clip(np.asarray(score, dtype=np.float64)[selected], 0.0, 1.0)
    if y.size == 0:
        return {name: float("nan") for name in (
            "auroc", "auprc", "accuracy", "f1", "brier", "ece",
            "positive_rate", "predicted_positive_rate", "score_mean", "count"
        )}
    prediction = p >= 0.5
    true_positive = int((prediction & (y == 1)).sum())
    false_positive = int((prediction & (y == 0)).sum())
    false_negative = int(((~prediction) & (y == 1)).sum())
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    return {
        "auroc": _binary_auroc(y, p),
        "auprc": _average_precision(y, p),
        "accuracy": float((prediction == (y == 1)).mean()),
        "f1": float(f1),
        "brier": float(np.mean((p - y) ** 2)),
        "ece": _ece(y, p),
        "positive_rate": float(y.mean()),
        "predicted_positive_rate": float(prediction.mean()),
        "score_mean": float(p.mean()),
        "count": float(y.size),
    }


def _select_first_receiver(node_edge_score: np.ndarray, valid_static: np.ndarray) -> np.ndarray:
    first = np.argmax(valid_static, axis=-1)
    e, t, s, _ = node_edge_score.shape
    episode_index = np.arange(e)[:, None, None]
    time_index = np.arange(t)[None, :, None]
    sender_index = np.arange(s)[None, None, :]
    return node_edge_score[episode_index, time_index, sender_index, first[:, None, :]]


def _run_teacher(
    evidence: np.ndarray,
    valid: np.ndarray,
    drop: np.ndarray,
    *,
    args: argparse.Namespace,
    temporal: bool,
    multi_receiver: bool,
    false_positive_rate: float,
    false_negative_rate: float,
) -> dict[str, np.ndarray | float]:
    teacher = PersistentTransientFactorGraph(
        PersistentTransientFactorGraphConfig(
            initial_node_prob=float(args.node_rate),
            node_stay_prob=float(args.node_stay_prob),
            node_onset_prob=float(args.node_onset_prob),
            link_attack_prob=float(args.link_rate),
            false_positive_rate=float(false_positive_rate),
            false_negative_rate=float(false_negative_rate),
            use_temporal=bool(temporal),
        )
    )
    start = time.perf_counter()
    with torch.no_grad():
        if multi_receiver:
            output = teacher(
                torch.from_numpy(evidence),
                torch.from_numpy(valid.astype(np.float32)),
                torch.from_numpy(drop.astype(np.float32)),
            )
            node_sender = output["node_posterior"].numpy()
            node_edge = np.broadcast_to(node_sender[..., None], evidence.shape).copy()
            edge = output["edge_posterior"].numpy()
        else:
            e, t, s, r = evidence.shape
            transpose_order = (0, 3, 1, 2)
            evidence_flat = evidence.transpose(transpose_order).reshape(e * r, t, s, 1)
            valid_flat = valid.transpose(transpose_order).reshape(e * r, t, s, 1)
            drop_flat = drop.transpose(transpose_order).reshape(e * r, t, s, 1)
            output = teacher(
                torch.from_numpy(evidence_flat),
                torch.from_numpy(valid_flat.astype(np.float32)),
                torch.from_numpy(drop_flat.astype(np.float32)),
            )
            node_edge = output["node_posterior"].numpy().reshape(e, r, t, s).transpose(0, 2, 3, 1)
            edge = output["edge_posterior"].numpy().reshape(e, r, t, s).transpose(0, 2, 3, 1)
            node_sender = _select_first_receiver(node_edge, valid[:, 0])
        runtime = time.perf_counter() - start
    output_bytes = sum(
        tensor.numel() * tensor.element_size()
        for tensor in output.values()
        if isinstance(tensor, torch.Tensor)
    )
    return {
        "node_sender": node_sender,
        "node_edge": node_edge,
        "edge": edge,
        "runtime_seconds": float(runtime),
        "output_megabytes": float(output_bytes / (1024.0 ** 2)),
        "max_normalization_error": float(output["normalization_error"].max().item()),
    }


def _evaluate(
    data: dict[str, np.ndarray],
    inference: dict[str, np.ndarray | float],
) -> dict[str, Any]:
    valid = data["valid_edge_mask"]
    drop = data["edge_drop_mask"]
    observed = valid & (~drop)
    node = data["node_attack_mask"]
    node_edge = np.broadcast_to(node[..., None], valid.shape)
    link = data["edge_content_attack_mask"]
    degree = data["out_degree"]
    degree_time = np.broadcast_to(degree[:, None], node.shape)
    sender_valid = degree_time > 0
    degree1_sender = degree_time == 1
    degree2_sender = degree_time >= 2
    degree_edge = np.broadcast_to(degree_time[..., None], valid.shape)

    node_score = np.asarray(inference["node_sender"])
    node_edge_score = np.asarray(inference["node_edge"])
    edge_score = np.asarray(inference["edge"])
    clean_node_edge = observed & (~node_edge)
    source_exclusive = observed & (node_edge ^ link)
    source_target = node_edge.astype(np.int64)

    double_mask = observed & node_edge & link
    node_only_edge = observed & node_edge & (~link)
    double_mean = float(edge_score[double_mask].mean()) if double_mask.any() else float("nan")
    node_only_mean = float(edge_score[node_only_edge].mean()) if node_only_edge.any() else float("nan")
    return {
        "node_all": _binary_metrics(node, node_score, sender_valid),
        "node_degree1": _binary_metrics(node, node_score, degree1_sender),
        "node_degree2plus": _binary_metrics(node, node_score, degree2_sender),
        "link_clean_node": _binary_metrics(link, edge_score, clean_node_edge),
        "link_degree1": _binary_metrics(link, edge_score, clean_node_edge & (degree_edge == 1)),
        "link_degree2plus": _binary_metrics(link, edge_score, clean_node_edge & (degree_edge >= 2)),
        "source_exclusive": _binary_metrics(source_target, node_edge_score, source_exclusive),
        "source_degree1": _binary_metrics(source_target, node_edge_score, source_exclusive & (degree_edge == 1)),
        "source_degree2plus": _binary_metrics(source_target, node_edge_score, source_exclusive & (degree_edge >= 2)),
        "double_attack": {
            "count": float(double_mask.sum()),
            "link_score_double_mean": double_mean,
            "link_score_node_only_mean": node_only_mean,
            "unidentifiable_gap": float(abs(double_mean - node_only_mean)),
        },
        "drop": {
            "count": float((drop & valid).sum()),
            "rate": float((drop & valid).sum() / max(valid.sum(), 1)),
            "explicit_unavailable_precision": 1.0,
            "explicit_unavailable_recall": 1.0,
        },
        "diagnostics": {
            "runtime_seconds": float(inference["runtime_seconds"]),
            "output_megabytes": float(inference["output_megabytes"]),
            "max_normalization_error": float(inference["max_normalization_error"]),
            "node_score_min": float(node_score.min()),
            "node_score_max": float(node_score.max()),
            "edge_score_min": float(edge_score.min()),
            "edge_score_max": float(edge_score.max()),
            "node_score_std": float(node_score.std()),
            "edge_score_std": float(edge_score.std()),
            "finite": bool(np.isfinite(node_score).all() and np.isfinite(edge_score).all()),
        },
    }


def _summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    noise_pairs = sorted({
        (float(run["false_positive_rate"]), float(run["false_negative_rate"]))
        for run in runs
    })
    for false_positive_rate, false_negative_rate in noise_pairs:
        noise_key = f"fp{false_positive_rate:.2f}_fn{false_negative_rate:.2f}"
        summary[noise_key] = {}
        for mode in MODES:
            selected = [
                run for run in runs
                if run["mode"] == mode
                and float(run["false_positive_rate"]) == false_positive_rate
                and float(run["false_negative_rate"]) == false_negative_rate
            ]
            group_names = selected[0]["metrics"].keys()
            mode_summary = {}
            for group_name in group_names:
                metric_names = selected[0]["metrics"][group_name].keys()
                group_summary = {}
                for metric_name in metric_names:
                    values = np.asarray(
                        [run["metrics"][group_name][metric_name] for run in selected],
                        dtype=np.float64,
                    )
                    finite = values[np.isfinite(values)]
                    group_summary[metric_name] = {
                        "mean": float(finite.mean()) if finite.size else float("nan"),
                        "std": float(finite.std()) if finite.size else float("nan"),
                    }
                mode_summary[group_name] = group_summary
            summary[noise_key][mode] = mode_summary
    return summary


def _dataset_summary(data: dict[str, np.ndarray]) -> dict[str, float]:
    degree = data["out_degree"]
    valid = data["valid_edge_mask"]
    total_sender_episode = max(degree.size, 1)
    return {
        "valid_edge_samples": float(valid.sum()),
        "average_valid_edges_per_sender_time": float(valid.sum() / np.prod(valid.shape[:3])),
        "out_degree_0_rate": float((degree == 0).sum() / total_sender_episode),
        "out_degree_1_rate": float((degree == 1).sum() / total_sender_episode),
        "out_degree_2plus_rate": float((degree >= 2).sum() / total_sender_episode),
        "dataset_megabytes": float(
            sum(value.nbytes for value in data.values() if isinstance(value, np.ndarray)) / (1024.0 ** 2)
        ),
    }


def _compact_seed_results(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metric_groups = (
        "source_exclusive",
        "node_all",
        "node_degree1",
        "node_degree2plus",
        "link_clean_node",
        "link_degree1",
        "link_degree2plus",
    )
    metric_names = ("auroc", "auprc", "accuracy", "f1", "brier", "ece")
    compact = []
    for run in runs:
        if not np.isclose(run["false_positive_rate"], run["false_negative_rate"]):
            continue
        compact.append(
            {
                "seed": int(run["seed"]),
                "evidence_noise_rate": float(run["false_positive_rate"]),
                "mode": run["mode"],
                "metrics": {
                    group: {
                        metric: float(run["metrics"][group][metric])
                        for metric in metric_names
                    }
                    for group in metric_groups
                },
            }
        )
    return compact


def _acceptance(summary: dict[str, Any]) -> dict[str, Any]:
    oracle = summary["fp0.00_fn0.00"]
    full_oracle = oracle["temporal_multi_receiver"]
    single_source = oracle["single_frame"]["source_exclusive"]["auroc"]["mean"]
    full_source = full_oracle["source_exclusive"]["auroc"]["mean"]
    full_node = full_oracle["node_all"]["auroc"]["mean"]
    full_node_degree2 = full_oracle["node_degree2plus"]["auroc"]["mean"]
    full_link = full_oracle["link_clean_node"]["auroc"]["mean"]
    ten_percent_keys = [
        key for key in summary if "0.10" in key
    ]
    noisy_node = min(
        summary[key]["temporal_multi_receiver"]["node_all"]["auroc"]["mean"]
        for key in ten_percent_keys
    )
    noisy_link = min(
        summary[key]["temporal_multi_receiver"]["link_clean_node"]["auroc"]["mean"]
        for key in ten_percent_keys
    )
    max_norm_error = max(
        summary[noise][mode]["diagnostics"]["max_normalization_error"]["mean"]
        for noise in summary
        for mode in MODES
    )
    all_finite = min(
        summary[noise][mode]["diagnostics"]["finite"]["mean"]
        for noise in summary
        for mode in MODES
    )
    source_prediction_rate = full_oracle["source_exclusive"][
        "predicted_positive_rate"
    ]["mean"]
    node_score_std = full_oracle["diagnostics"]["node_score_std"]["mean"]
    edge_score_std = full_oracle["diagnostics"]["edge_score_std"]["mean"]
    conditions = {
        "single_frame_source_auroc_in_0.45_0.55": 0.45 <= single_source <= 0.55,
        "oracle_full_node_auroc_at_least_0.85": full_node >= 0.85,
        "oracle_degree2_node_auroc_at_least_0.90": full_node_degree2 >= 0.90,
        "oracle_clean_node_link_auroc_at_least_0.85": full_link >= 0.85,
        "worst_10_percent_node_auroc_above_0.75": noisy_node > 0.75,
        "worst_10_percent_link_auroc_above_0.75": noisy_link > 0.75,
        "full_source_improves_single_by_0.25": full_source - single_source >= 0.25,
        "posterior_normalized": max_norm_error < 1e-5,
        "all_outputs_finite": all_finite == 1.0,
        "source_attribution_not_all_one_or_zero": 0.01 < source_prediction_rate < 0.99,
        "node_posterior_not_fixed": node_score_std > 1e-4,
        "edge_posterior_not_fixed": edge_score_std > 1e-4,
    }
    return {
        "passed": bool(all(conditions.values())),
        "conditions": conditions,
        "observed": {
            "single_source_auroc": float(single_source),
            "full_source_auroc": float(full_source),
            "full_node_auroc": float(full_node),
            "full_node_degree2plus_auroc": float(full_node_degree2),
            "full_link_auroc_clean_node": float(full_link),
            "worst_10_percent_node_auroc": float(noisy_node),
            "worst_10_percent_link_auroc": float(noisy_link),
            "source_predicted_node_rate": float(source_prediction_rate),
            "node_score_std": float(node_score_std),
            "edge_score_std": float(edge_score_std),
            "max_normalization_error": float(max_norm_error),
        },
    }


def main() -> None:
    args = _parse_args()
    _validate_args(args)
    torch.set_num_threads(1)
    overall_start = time.perf_counter()
    runs = []
    dataset_summaries = []
    for data_seed in args.data_seeds:
        data = generate_protocol_sequences(args, int(data_seed))
        dataset_summaries.append({"seed": int(data_seed), **_dataset_summary(data)})
        observed_mask = data["valid_edge_mask"] & (~data["edge_drop_mask"])
        for false_positive_rate in args.false_positive_rates:
            for false_negative_rate in args.false_negative_rates:
                false_positive_rate = float(false_positive_rate)
                false_negative_rate = float(false_negative_rate)
                evidence = sample_noisy_anomaly_evidence(
                    data["anomaly_label_c"],
                    observed_mask,
                    false_positive_rate=false_positive_rate,
                    false_negative_rate=false_negative_rate,
                    seed=(
                        int(data_seed) * 1000003
                        + int(round(false_positive_rate * 1000)) * 1009
                        + int(round(false_negative_rate * 1000))
                    ),
                )
                for mode, (temporal, multi_receiver) in MODES.items():
                    inference = _run_teacher(
                        evidence,
                        data["valid_edge_mask"],
                        data["edge_drop_mask"],
                        args=args,
                        temporal=temporal,
                        multi_receiver=multi_receiver,
                        false_positive_rate=false_positive_rate,
                        false_negative_rate=false_negative_rate,
                    )
                    runs.append(
                        {
                            "seed": int(data_seed),
                            "false_positive_rate": false_positive_rate,
                            "false_negative_rate": false_negative_rate,
                            "mode": mode,
                            "metrics": _evaluate(data, inference),
                        }
                    )
    summary = _summarize(runs)
    elapsed = time.perf_counter() - overall_start
    peak_rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
    result = {
        "protocol": "shared_operator_v1 structural event semantics",
        "teacher": "persistent_transient_factor_graph",
        "source_supervision_used": False,
        "source_masks_used_for": ["attack_generation", "offline_evaluation_only"],
        "beta_usage": "none; noisy evidence uses explicit false-positive/false-negative flips",
        "parameters": {
            "episodes": int(args.episodes),
            "episode_length": int(args.episode_length),
            "senders": int(args.senders),
            "max_receivers": int(args.max_receivers),
            "node_rate": float(args.node_rate),
            "link_rate": float(args.link_rate),
            "drop_rate": float(args.drop_rate),
            "node_stay_prob": float(args.node_stay_prob),
            "node_onset_prob": float(args.node_onset_prob),
            "data_seeds": [int(seed) for seed in args.data_seeds],
            "false_positive_rates": [float(rate) for rate in args.false_positive_rates],
            "false_negative_rates": [float(rate) for rate in args.false_negative_rates],
        },
        "dataset_summaries": dataset_summaries,
        "seed_results": _compact_seed_results(runs),
        "summary": summary,
        "acceptance": _acceptance(summary),
        "complexity": {
            "asymptotic": "O(batch * time * valid_edges)",
            "total_runtime_seconds": float(elapsed),
            "peak_process_rss_megabytes": peak_rss_mb,
        },
        "double_attack_identifiability": (
            "When N=1, C=N OR L is independent of L; link posterior is therefore prior-driven. "
            "Primary link metrics are restricted to N=0, valid, non-drop edges."
        ),
    }
    encoded = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    print(encoded)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    if not result["acceptance"]["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
