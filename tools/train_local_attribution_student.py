#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import random
import resource
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.vita.components.local_persistent_transient_student import (
    LocalPersistentTransientStudent,
    LocalPersistentTransientStudentConfig,
    joint_distillation_loss,
)
from src.vita.components.persistent_transient_factor_graph import (
    PersistentTransientFactorGraph,
    PersistentTransientFactorGraphConfig,
)
from tools.diagnose_structural_source_identifiability import (
    _evaluate,
    _run_teacher,
    _select_first_receiver,
    generate_protocol_sequences,
    sample_noisy_anomaly_evidence,
)


METHODS = (
    "centralized_teacher",
    "local_analytic_temporal",
    "frame_mlp_soft",
    "local_gru_hard",
    "local_gru_soft",
)
LEARNED_METHODS = (
    "frame_mlp_soft",
    "local_gru_hard",
    "local_gru_soft",
)


@dataclass
class DistillationCase:
    evidence: torch.Tensor
    valid: torch.Tensor
    drop: torch.Tensor
    teacher_joint: torch.Tensor


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Distill centralized structural attribution into a local student."
    )
    parser.add_argument("--train-episodes", type=int, default=128)
    parser.add_argument("--validation-episodes", type=int, default=128)
    parser.add_argument("--test-episodes", type=int, default=256)
    parser.add_argument("--episode-length", type=int, default=64)
    parser.add_argument("--senders", type=int, default=10)
    parser.add_argument("--max-receivers", type=int, default=5)
    parser.add_argument("--node-rate", type=float, default=0.2)
    parser.add_argument("--link-rate", type=float, default=0.1)
    parser.add_argument("--drop-rate", type=float, default=0.1)
    parser.add_argument("--node-stay-prob", type=float, default=0.98)
    parser.add_argument("--node-onset-prob", type=float, default=0.005)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[101, 102, 103, 104, 105])
    parser.add_argument("--validation-seed", type=int, default=201)
    parser.add_argument("--test-seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--noise-rates", type=float, nargs="+", default=[0.0, 0.05, 0.1])
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--gradient-clip", type=float, default=5.0)
    parser.add_argument("--model-seed", type=int, default=37)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    for name in (
        "train_episodes",
        "validation_episodes",
        "test_episodes",
        "episode_length",
        "senders",
        "max_receivers",
        "hidden_dim",
        "epochs",
        "batch_size",
    ):
        if int(getattr(args, name)) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if len(set(int(seed) for seed in args.test_seeds)) < 3:
        raise ValueError("--test-seeds must contain at least three distinct seeds")
    if set(int(seed) for seed in args.train_seeds) & {
        int(args.validation_seed), *map(int, args.test_seeds)
    }:
        raise ValueError("train, validation, and test seeds must be disjoint")
    if int(args.validation_seed) in set(map(int, args.test_seeds)):
        raise ValueError("validation and test seeds must be disjoint")
    required_noise = (0.0, 0.05, 0.1)
    rates = np.asarray(args.noise_rates, dtype=np.float64)
    if not all(np.isclose(rates, required).any() for required in required_noise):
        raise ValueError("--noise-rates must include 0.0, 0.05, and 0.1")
    for rate in rates:
        if not 0.0 <= float(rate) < 0.5:
            raise ValueError("--noise-rates values must be in [0, 0.5)")


def _protocol_args(args: argparse.Namespace, episodes: int) -> argparse.Namespace:
    return argparse.Namespace(
        episodes=int(episodes),
        episode_length=int(args.episode_length),
        senders=int(args.senders),
        max_receivers=int(args.max_receivers),
        node_rate=float(args.node_rate),
        link_rate=float(args.link_rate),
        drop_rate=float(args.drop_rate),
        node_stay_prob=float(args.node_stay_prob),
        node_onset_prob=float(args.node_onset_prob),
    )


def _noise_seed(data_seed: int, noise_rate: float) -> int:
    return int(data_seed) * 1000003 + int(round(float(noise_rate) * 1000)) * 1018


def _device(args: argparse.Namespace) -> torch.device:
    if args.device == "cpu":
        return torch.device("cpu")
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _teacher(
    args: argparse.Namespace,
    noise_rate: float,
    device: torch.device,
) -> PersistentTransientFactorGraph:
    teacher = PersistentTransientFactorGraph(
        PersistentTransientFactorGraphConfig(
            initial_node_prob=float(args.node_rate),
            node_stay_prob=float(args.node_stay_prob),
            node_onset_prob=float(args.node_onset_prob),
            link_attack_prob=float(args.link_rate),
            false_positive_rate=float(noise_rate),
            false_negative_rate=float(noise_rate),
            use_temporal=True,
        )
    ).to(device)
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    return teacher


def make_distillation_case(
    evidence: np.ndarray,
    valid: np.ndarray,
    drop: np.ndarray,
    *,
    args: argparse.Namespace,
    noise_rate: float,
    device: torch.device = torch.device("cpu"),
) -> DistillationCase:
    evidence_tensor = torch.from_numpy(evidence).float().to(device)
    valid_tensor = torch.from_numpy(valid.astype(np.float32)).to(device)
    drop_tensor = torch.from_numpy(drop.astype(np.float32)).to(device)
    with torch.no_grad():
        teacher_output = _teacher(args, noise_rate, device)(
            evidence_tensor,
            valid_tensor,
            drop_tensor,
        )
    return DistillationCase(
        evidence=evidence_tensor.cpu(),
        valid=valid_tensor.cpu(),
        drop=drop_tensor.cpu(),
        teacher_joint=teacher_output["joint_posterior"].detach().cpu(),
    )


def _build_cases(
    args: argparse.Namespace,
    seeds: list[int],
    episodes: int,
) -> list[DistillationCase]:
    protocol_args = _protocol_args(args, episodes)
    cases = []
    for seed in seeds:
        data = generate_protocol_sequences(protocol_args, int(seed))
        observed = data["valid_edge_mask"] & (~data["edge_drop_mask"])
        for noise_rate in args.noise_rates:
            evidence = sample_noisy_anomaly_evidence(
                data["anomaly_label_c"],
                observed,
                false_positive_rate=float(noise_rate),
                false_negative_rate=float(noise_rate),
                seed=_noise_seed(int(seed), float(noise_rate)),
            )
            cases.append(
                make_distillation_case(
                    evidence,
                    data["valid_edge_mask"],
                    data["edge_drop_mask"],
                    args=args,
                    noise_rate=float(noise_rate),
                )
            )
    return cases


def _student(
    args: argparse.Namespace,
    *,
    recurrent: bool,
    seed_offset: int,
    device: torch.device,
) -> LocalPersistentTransientStudent:
    torch.manual_seed(int(args.model_seed) + int(seed_offset))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(args.model_seed) + int(seed_offset))
    return LocalPersistentTransientStudent(
        LocalPersistentTransientStudentConfig(
            hidden_dim=int(args.hidden_dim),
            initial_node_prob=float(args.node_rate),
            link_attack_prob=float(args.link_rate),
            recurrent=bool(recurrent),
        )
    ).to(device)


def _case_loss(
    model: LocalPersistentTransientStudent,
    case: DistillationCase,
    indices: np.ndarray,
    *,
    device: torch.device,
    hard_targets: bool,
) -> torch.Tensor:
    evidence = case.evidence[indices].to(device)
    valid = case.valid[indices].to(device)
    drop = case.drop[indices].to(device)
    target = case.teacher_joint[indices].to(device)
    output = model(evidence, valid, drop)
    observed = valid * (1.0 - drop)
    return joint_distillation_loss(
        output["joint_posterior"],
        target,
        observed,
        hard_targets=hard_targets,
    )


def _validation_loss(
    model: LocalPersistentTransientStudent,
    cases: list[DistillationCase],
    *,
    args: argparse.Namespace,
    device: torch.device,
    hard_targets: bool,
) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for case in cases:
            for start in range(0, case.evidence.shape[0], int(args.batch_size)):
                stop = min(start + int(args.batch_size), case.evidence.shape[0])
                indices = np.arange(start, stop)
                losses.append(
                    float(
                        _case_loss(
                            model,
                            case,
                            indices,
                            device=device,
                            hard_targets=hard_targets,
                        ).item()
                    )
                )
    return float(np.mean(losses))


def _train_model(
    model: LocalPersistentTransientStudent,
    train_cases: list[DistillationCase],
    validation_cases: list[DistillationCase],
    *,
    args: argparse.Namespace,
    device: torch.device,
    hard_targets: bool,
) -> dict[str, Any]:
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )
    rng = np.random.RandomState(int(args.model_seed) + (1000 if hard_targets else 0))
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    history = []
    start_time = time.perf_counter()
    for epoch in range(int(args.epochs)):
        model.train()
        order = rng.permutation(len(train_cases))
        train_losses = []
        for case_index in order:
            case = train_cases[int(case_index)]
            episode_order = rng.permutation(case.evidence.shape[0])
            for start in range(0, episode_order.size, int(args.batch_size)):
                indices = episode_order[start : start + int(args.batch_size)]
                optimizer.zero_grad(set_to_none=True)
                loss = _case_loss(
                    model,
                    case,
                    indices,
                    device=device,
                    hard_targets=hard_targets,
                )
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite distillation loss")
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(args.gradient_clip)
                )
                if not torch.isfinite(gradient_norm):
                    raise RuntimeError("non-finite student gradient")
                optimizer.step()
                train_losses.append(float(loss.item()))
        validation_loss = _validation_loss(
            model,
            validation_cases,
            args=args,
            device=device,
            hard_targets=hard_targets,
        )
        history.append(
            {
                "epoch": int(epoch + 1),
                "train_loss": float(np.mean(train_losses)),
                "validation_loss": validation_loss,
            }
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return {
        "training_seconds": float(time.perf_counter() - start_time),
        "best_validation_loss": float(best_loss),
        "history": history,
    }


def _run_student(
    model: LocalPersistentTransientStudent,
    evidence: np.ndarray,
    valid: np.ndarray,
    drop: np.ndarray,
    *,
    device: torch.device,
) -> dict[str, np.ndarray | float]:
    model.eval()
    evidence_tensor = torch.from_numpy(evidence).float().to(device)
    valid_tensor = torch.from_numpy(valid.astype(np.float32)).to(device)
    drop_tensor = torch.from_numpy(drop.astype(np.float32)).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        output = model(evidence_tensor, valid_tensor, drop_tensor)
    if device.type == "cuda":
        torch.cuda.synchronize()
    runtime = time.perf_counter() - start
    node_edge = output["node_posterior"].cpu().numpy()
    edge = output["edge_posterior"].cpu().numpy()
    joint = output["joint_posterior"].cpu().numpy()
    node_sender = _select_first_receiver(node_edge, valid[:, 0])
    normalization_error = float(np.abs(joint.sum(axis=(-1, -2)) - 1.0).max())
    output_bytes = node_edge.nbytes + edge.nbytes + joint.nbytes
    observed_count = max(int((valid & (~drop)).sum()), 1)
    drop_hold = np.ones_like(drop, dtype=bool)
    if drop.shape[1] > 1:
        delta = np.abs(node_edge[:, 1:] - node_edge[:, :-1])
        drop_hold[:, 1:] = delta <= 1e-7
    drop_selected = drop & valid
    drop_hold_accuracy = (
        float(drop_hold[drop_selected].mean()) if drop_selected.any() else 1.0
    )
    return {
        "node_sender": node_sender,
        "node_edge": node_edge,
        "edge": edge,
        "runtime_seconds": float(runtime),
        "output_megabytes": float(output_bytes / (1024.0 ** 2)),
        "max_normalization_error": normalization_error,
        "microseconds_per_observed_edge": float(runtime * 1e6 / observed_count),
        "drop_hold_accuracy": drop_hold_accuracy,
    }


def _evaluate_method(
    method: str,
    *,
    args: argparse.Namespace,
    data: dict[str, np.ndarray],
    evidence: np.ndarray,
    noise_rate: float,
    models: dict[str, LocalPersistentTransientStudent],
    device: torch.device,
) -> dict[str, Any]:
    if method == "centralized_teacher":
        inference = _run_teacher(
            evidence,
            data["valid_edge_mask"],
            data["edge_drop_mask"],
            args=args,
            temporal=True,
            multi_receiver=True,
            false_positive_rate=float(noise_rate),
            false_negative_rate=float(noise_rate),
        )
        inference["microseconds_per_observed_edge"] = float(
            inference["runtime_seconds"]
            * 1e6
            / max(
                int(
                    (
                        data["valid_edge_mask"]
                        & (~data["edge_drop_mask"])
                    ).sum()
                ),
                1,
            )
        )
        inference["drop_hold_accuracy"] = 1.0
    elif method == "local_analytic_temporal":
        inference = _run_teacher(
            evidence,
            data["valid_edge_mask"],
            data["edge_drop_mask"],
            args=args,
            temporal=True,
            multi_receiver=False,
            false_positive_rate=float(noise_rate),
            false_negative_rate=float(noise_rate),
        )
        inference["microseconds_per_observed_edge"] = float(
            inference["runtime_seconds"]
            * 1e6
            / max(
                int(
                    (
                        data["valid_edge_mask"]
                        & (~data["edge_drop_mask"])
                    ).sum()
                ),
                1,
            )
        )
        inference["drop_hold_accuracy"] = 1.0
    else:
        inference = _run_student(
            models[method],
            evidence,
            data["valid_edge_mask"],
            data["edge_drop_mask"],
            device=device,
        )
    metrics = _evaluate(data, inference)
    metrics["drop"]["node_state_hold_accuracy"] = float(
        inference["drop_hold_accuracy"]
    )
    metrics["diagnostics"]["microseconds_per_observed_edge"] = float(
        inference["microseconds_per_observed_edge"]
    )
    return metrics


def _mean_std(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    return {
        "mean": float(finite.mean()) if finite.size else float("nan"),
        "std": float(finite.std()) if finite.size else float("nan"),
    }


def _summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for noise_rate in sorted({float(run["noise_rate"]) for run in runs}):
        noise_key = f"noise_{noise_rate:.2f}"
        summary[noise_key] = {}
        for method in METHODS:
            selected = [
                run["metrics"]
                for run in runs
                if run["method"] == method
                and np.isclose(float(run["noise_rate"]), noise_rate)
            ]
            method_summary: dict[str, Any] = {}
            for group in selected[0]:
                method_summary[group] = {}
                for metric in selected[0][group]:
                    values = [
                        float(item[group][metric])
                        for item in selected
                        if isinstance(item[group][metric], (bool, float, int))
                    ]
                    if values:
                        method_summary[group][metric] = _mean_std(values)
            summary[noise_key][method] = method_summary
    return summary


def _metric(
    summary: dict[str, Any],
    noise: float,
    method: str,
    group: str,
    metric: str,
) -> float:
    return float(
        summary[f"noise_{noise:.2f}"][method][group][metric]["mean"]
    )


def _acceptance(summary: dict[str, Any]) -> dict[str, Any]:
    teacher = "centralized_teacher"
    student = "local_gru_soft"
    hard = "local_gru_hard"
    zero_gaps = {
        "source": abs(
            _metric(summary, 0.0, teacher, "source_exclusive", "auroc")
            - _metric(summary, 0.0, student, "source_exclusive", "auroc")
        ),
        "node": abs(
            _metric(summary, 0.0, teacher, "node_all", "auroc")
            - _metric(summary, 0.0, student, "node_all", "auroc")
        ),
        "link": abs(
            _metric(summary, 0.0, teacher, "link_clean_node", "auroc")
            - _metric(summary, 0.0, student, "link_clean_node", "auroc")
        ),
        "degree1_source": abs(
            _metric(summary, 0.0, teacher, "source_degree1", "auroc")
            - _metric(summary, 0.0, student, "source_degree1", "auroc")
        ),
    }
    calibration_degradations = {}
    for noise in (0.0, 0.05, 0.1):
        for group in ("node_all", "link_clean_node"):
            for metric in ("brier", "ece"):
                key = f"{noise:.2f}_{group}_{metric}"
                calibration_degradations[key] = (
                    _metric(summary, noise, student, group, metric)
                    - _metric(summary, noise, teacher, group, metric)
                )
    soft_calibration = np.mean(
        [
            _metric(summary, noise, student, group, metric)
            for noise in (0.0, 0.05, 0.1)
            for group in ("node_all", "link_clean_node")
            for metric in ("brier", "ece")
        ]
    )
    hard_calibration = np.mean(
        [
            _metric(summary, noise, hard, group, metric)
            for noise in (0.0, 0.05, 0.1)
            for group in ("node_all", "link_clean_node")
            for metric in ("brier", "ece")
        ]
    )
    node_std = _metric(summary, 0.0, student, "diagnostics", "node_score_std")
    edge_std = _metric(summary, 0.0, student, "diagnostics", "edge_score_std")
    source_rate = _metric(
        summary, 0.0, student, "source_exclusive", "predicted_positive_rate"
    )
    max_norm_error = max(
        _metric(
            summary,
            noise,
            student,
            "diagnostics",
            "max_normalization_error",
        )
        for noise in (0.0, 0.05, 0.1)
    )
    drop_hold = min(
        _metric(
            summary,
            noise,
            student,
            "drop",
            "node_state_hold_accuracy",
        )
        for noise in (0.0, 0.05, 0.1)
    )
    conditions = {
        "zero_noise_source_gap_at_most_0.05": zero_gaps["source"] <= 0.05,
        "zero_noise_node_gap_at_most_0.05": zero_gaps["node"] <= 0.05,
        "zero_noise_link_gap_at_most_0.05": zero_gaps["link"] <= 0.05,
        "zero_noise_degree1_source_gap_at_most_0.05": zero_gaps[
            "degree1_source"
        ]
        <= 0.05,
        "five_percent_node_auroc_at_least_0.75": _metric(
            summary, 0.05, student, "node_all", "auroc"
        )
        >= 0.75,
        "five_percent_link_auroc_at_least_0.75": _metric(
            summary, 0.05, student, "link_clean_node", "auroc"
        )
        >= 0.75,
        "ten_percent_node_auroc_at_least_0.75": _metric(
            summary, 0.1, student, "node_all", "auroc"
        )
        >= 0.75,
        "ten_percent_link_auroc_at_least_0.75": _metric(
            summary, 0.1, student, "link_clean_node", "auroc"
        )
        >= 0.75,
        "node_prediction_not_fixed": node_std > 1e-4,
        "edge_prediction_not_fixed": edge_std > 1e-4,
        "source_prediction_not_all_zero_or_one": 0.01 < source_rate < 0.99,
        "calibration_degradation_at_most_0.05": max(
            calibration_degradations.values()
        )
        <= 0.05,
        "soft_calibration_no_worse_than_hard": soft_calibration
        <= hard_calibration + 1e-6,
        "posterior_normalized": max_norm_error < 1e-5,
        "drop_preserves_local_node_state": drop_hold >= 1.0 - 1e-6,
    }
    conditions = {name: bool(value) for name, value in conditions.items()}
    return {
        "passed": bool(all(conditions.values())),
        "conditions": conditions,
        "observed": {
            "zero_noise_teacher_student_gaps": zero_gaps,
            "ten_percent_node_auroc": _metric(
                summary, 0.1, student, "node_all", "auroc"
            ),
            "ten_percent_link_auroc": _metric(
                summary, 0.1, student, "link_clean_node", "auroc"
            ),
            "maximum_calibration_degradation": float(
                max(calibration_degradations.values())
            ),
            "soft_calibration_average": float(soft_calibration),
            "hard_calibration_average": float(hard_calibration),
            "node_score_std": float(node_std),
            "edge_score_std": float(edge_std),
            "source_predicted_node_rate": float(source_rate),
            "max_normalization_error": float(max_norm_error),
            "minimum_drop_hold_accuracy": float(drop_hold),
        },
    }


def _compact_seed_results(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups = (
        "source_exclusive",
        "source_degree1",
        "source_degree2plus",
        "node_all",
        "node_degree1",
        "node_degree2plus",
        "link_clean_node",
        "link_degree1",
        "link_degree2plus",
    )
    metrics = ("auroc", "auprc", "accuracy", "f1", "brier", "ece")
    return [
        {
            "seed": int(run["seed"]),
            "noise_rate": float(run["noise_rate"]),
            "method": run["method"],
            "metrics": {
                group: {
                    metric: float(run["metrics"][group][metric])
                    for metric in metrics
                }
                for group in groups
            },
            "drop": run["metrics"]["drop"],
            "double_attack": run["metrics"]["double_attack"],
            "diagnostics": run["metrics"]["diagnostics"],
        }
        for run in runs
    ]


def main() -> None:
    args = _parse_args()
    _validate_args(args)
    torch.set_num_threads(1)
    random.seed(int(args.model_seed))
    np.random.seed(int(args.model_seed))
    torch.manual_seed(int(args.model_seed))
    device = _device(args)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(args.model_seed))
    overall_start = time.perf_counter()

    train_cases = _build_cases(
        args,
        [int(seed) for seed in args.train_seeds],
        int(args.train_episodes),
    )
    validation_cases = _build_cases(
        args,
        [int(args.validation_seed)],
        int(args.validation_episodes),
    )
    models = {
        "frame_mlp_soft": _student(
            args, recurrent=False, seed_offset=1, device=device
        ),
        "local_gru_hard": _student(
            args, recurrent=True, seed_offset=2, device=device
        ),
        "local_gru_soft": _student(
            args, recurrent=True, seed_offset=3, device=device
        ),
    }
    training = {}
    for method in LEARNED_METHODS:
        training[method] = _train_model(
            models[method],
            train_cases,
            validation_cases,
            args=args,
            device=device,
            hard_targets=method == "local_gru_hard",
        )
        training[method]["parameter_count"] = int(
            sum(parameter.numel() for parameter in models[method].parameters())
        )
        if args.checkpoint_dir is not None:
            args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": models[method].state_dict(),
                    "student_config": models[method].cfg.__dict__,
                    "training_args": vars(args),
                },
                args.checkpoint_dir / f"{method}.pt",
            )

    runs = []
    protocol_args = _protocol_args(args, int(args.test_episodes))
    for test_seed in args.test_seeds:
        data = generate_protocol_sequences(protocol_args, int(test_seed))
        observed = data["valid_edge_mask"] & (~data["edge_drop_mask"])
        for noise_rate in args.noise_rates:
            evidence = sample_noisy_anomaly_evidence(
                data["anomaly_label_c"],
                observed,
                false_positive_rate=float(noise_rate),
                false_negative_rate=float(noise_rate),
                seed=_noise_seed(int(test_seed), float(noise_rate)),
            )
            for method in METHODS:
                runs.append(
                    {
                        "seed": int(test_seed),
                        "noise_rate": float(noise_rate),
                        "method": method,
                        "metrics": _evaluate_method(
                            method,
                            args=protocol_args,
                            data=data,
                            evidence=evidence,
                            noise_rate=float(noise_rate),
                            models=models,
                            device=device,
                        ),
                    }
                )

    summary = _summarize(runs)
    acceptance = _acceptance(summary)
    elapsed = time.perf_counter() - overall_start
    result = {
        "stage": "local attribution student distillation",
        "oracle_anomaly_evidence": True,
        "source_supervision_used": False,
        "source_masks_used_for": ["protocol_generation", "offline_evaluation_only"],
        "teacher_targets_detached": True,
        "decentralized_student_inputs": [
            "local anomaly evidence",
            "local valid-edge mask",
            "local drop mask",
            "local recurrent state",
        ],
        "parameters": {
            **{
                name: value
                for name, value in vars(args).items()
                if name not in ("output", "checkpoint_dir")
            },
            "output": str(args.output) if args.output is not None else None,
            "checkpoint_dir": (
                str(args.checkpoint_dir)
                if args.checkpoint_dir is not None
                else None
            ),
            "device_resolved": str(device),
        },
        "training": training,
        "summary": summary,
        "seed_results": _compact_seed_results(runs),
        "acceptance": acceptance,
        "complexity": {
            "student_asymptotic": "O(batch * time * local receiver-sender pairs * hidden_dim^2)",
            "total_runtime_seconds": float(elapsed),
            "peak_process_rss_megabytes": float(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
            ),
        },
    }
    encoded = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    print(encoded)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    if not acceptance["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
