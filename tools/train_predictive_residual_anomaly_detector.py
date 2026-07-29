#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import math
import resource
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vita.components.clean_message_predictor import (
    CleanMessagePredictor,
    CleanMessagePredictorConfig,
    masked_clean_prediction_loss,
)
from src.vita.components.local_anomaly_evidence_detector import (
    LocalAnomalyEvidenceDetector,
    LocalAnomalyEvidenceDetectorConfig,
    PredictiveResidualAnomalyDetector,
    PredictiveResidualAnomalyDetectorConfig,
    masked_anomaly_bce_loss,
)
from tools.stage4_anomaly_evidence_data import (
    AttackedMessageBatch,
    CleanCommunicationDataset,
    DenseCleanBatch,
    SharedAttackConfig,
    assert_disjoint_episode_splits,
    generate_shared_attack_batch,
)
from tools.stage4_anomaly_evidence_metrics import (
    DetectorMetricAccumulator,
    PipelineMetricAccumulator,
)
from tools.train_anomaly_evidence_detector import (
    NormOnlyProbe,
    _batch_indices,
    _best_f1_threshold,
    _device,
    _load_frozen_student,
    _module_state_sha256,
    _parse_test_files,
    _recursive_summary,
    _seed_everything,
    _sha256_file,
    _student_output,
    fit_validation_temperature,
)


DEFAULT_STUDENT = (
    ROOT
    / "runs/structural_attribution/stage3_local_distillation/"
    "formal_20260729/checkpoints/local_gru_soft.pt"
)
EXPECTED_STUDENT_SHA256 = (
    "ad6ce0a5c112e416599a27ecc93a7267c0765f12fb2896b3f5b4049b07961617"
)


def _v2_condition(**overrides: Any) -> SharedAttackConfig:
    values: dict[str, Any] = {
        "protocol": "shared_operator_v2",
        "node_rate": 0.2,
        "link_rate": 0.1,
        "drop_rate": 0.1,
        "epsilon": 0.2,
        "operator": "norm_bounded_random",
        "norm_matched": False,
        "direction_namespace": "seen",
        "node_onset_min_fraction": 0.2,
        "node_onset_max_fraction": 0.6,
        "force_node_onset_at_start": False,
    }
    values.update(overrides)
    return SharedAttackConfig(**values)


TRAIN_CONDITION = _v2_condition()
CONDITIONS = {
    "seen": _v2_condition(),
    "norm_matched": _v2_condition(norm_matched=True),
    "epsilon_0.1": _v2_condition(epsilon=0.1),
    "epsilon_0.3": _v2_condition(epsilon=0.3),
    "unseen_direction": _v2_condition(
        direction_namespace="unseen_direction"
    ),
    "unseen_operator": _v2_condition(
        operator="sparse_norm_bounded_random"
    ),
    "early_onset": _v2_condition(
        node_onset_min_fraction=0.05,
        node_onset_max_fraction=0.2,
    ),
    "first_frame_onset": _v2_condition(
        force_node_onset_at_start=True
    ),
}
LEARNED_METHODS = (
    "norm_probe",
    "frame_mlp",
    "raw_temporal",
    "residual_temporal",
    "residual_no_predictor",
)
METHODS = (
    "oracle_c",
    "constant_prior",
    "time_only",
    *LEARNED_METHODS,
)


@dataclass(frozen=True)
class SourceFreeBatch:
    received_message: np.ndarray
    receiver_context: np.ndarray
    valid_edge_mask: np.ndarray
    drop_mask: np.ndarray
    anomaly_label: np.ndarray


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 5 source-free predictive-residual anomaly evidence pilot."
        )
    )
    parser.add_argument("--train-files", type=Path, nargs="+", required=True)
    parser.add_argument("--validation-file", type=Path, required=True)
    parser.add_argument("--test-file", action="append", required=True)
    parser.add_argument(
        "--student-checkpoint", type=Path, default=DEFAULT_STUDENT
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--predictor-epochs", type=int, default=12)
    parser.add_argument("--detector-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--gradient-clip", type=float, default=5.0)
    parser.add_argument("--model-seed", type=int, default=53)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument("--pilot", action="store_true")
    return parser.parse_args()


def _validate_args(args: argparse.Namespace, tests: dict[int, Path]) -> None:
    for name in ("predictor_epochs", "detector_epochs", "batch_size"):
        if int(getattr(args, name)) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    for name in ("learning_rate", "gradient_clip"):
        if float(getattr(args, name)) <= 0.0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if float(args.weight_decay) < 0.0:
        raise ValueError("--weight-decay must be non-negative")
    args.train_files = [
        path.expanduser().resolve() for path in args.train_files
    ]
    args.validation_file = args.validation_file.expanduser().resolve()
    args.student_checkpoint = args.student_checkpoint.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    args.checkpoint_dir = args.checkpoint_dir.expanduser().resolve()
    for path in (
        *args.train_files,
        args.validation_file,
        args.student_checkpoint,
        *tests.values(),
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    output_root = (
        ROOT / "runs/structural_attribution/stage5_predictive_residual"
    ).resolve()
    if output_root not in args.output.parents:
        raise ValueError(f"--output must be under {output_root}")
    if output_root not in args.checkpoint_dir.parents:
        raise ValueError(f"--checkpoint-dir must be under {output_root}")
    if args.output.exists() or args.checkpoint_dir.exists():
        raise FileExistsError("refusing to overwrite Stage 5 artifacts")
    if not args.pilot and set(tests) != {1, 2, 3}:
        raise ValueError("formal mode requires test seeds 1, 2, and 3")


def _source_free(batch: AttackedMessageBatch) -> SourceFreeBatch:
    return SourceFreeBatch(
        received_message=batch.received_message,
        receiver_context=batch.receiver_context,
        valid_edge_mask=batch.valid_edge_mask,
        drop_mask=batch.drop_mask,
        anomaly_label=batch.anomaly_label,
    )


def _source_free_tensors(
    batch: SourceFreeBatch,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    return (
        torch.from_numpy(batch.received_message).to(device),
        torch.from_numpy(batch.receiver_context).to(device),
        torch.from_numpy(batch.valid_edge_mask.astype(np.float32)).to(device),
        torch.from_numpy(batch.drop_mask.astype(np.float32)).to(device),
        torch.from_numpy(batch.anomaly_label.astype(np.float32)).to(device),
    )


def _clean_tensors(
    batch: DenseCleanBatch,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    message = torch.from_numpy(batch.clean_message).to(device)
    context = torch.from_numpy(batch.receiver_context).to(device)
    valid = torch.from_numpy(batch.valid_edge_mask.astype(np.float32)).to(device)
    drop = torch.zeros_like(valid)
    return message, context, valid, drop


def _predictor_batch_loss(
    predictor: CleanMessagePredictor,
    clean: DenseCleanBatch,
    *,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    message, context, valid, drop = _clean_tensors(clean, device)
    output = predictor(message, context, valid, drop)
    return masked_clean_prediction_loss(
        output["predicted_message"],
        message,
        output["prediction_available_mask"],
        cosine_weight=float(predictor.cfg.cosine_loss_weight),
    )


def _predictor_validation(
    predictor: CleanMessagePredictor,
    dataset: CleanCommunicationDataset,
    *,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    predictor.eval()
    values: dict[str, list[float]] = {
        "loss": [], "mse": [], "cosine": []
    }
    with torch.no_grad():
        for indices in _batch_indices(
            len(dataset), batch_size, shuffle=False, seed=0
        ):
            result = _predictor_batch_loss(
                predictor, dataset.batch(indices), device=device
            )
            for name in values:
                values[name].append(float(result[name].item()))
    return {name: float(np.mean(items)) for name, items in values.items()}


def _train_predictor(
    predictor: CleanMessagePredictor,
    train: CleanCommunicationDataset,
    validation: CleanCommunicationDataset,
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    predictor.to(device)
    optimizer = torch.optim.AdamW(
        predictor.parameters(),
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )
    best_loss = float("inf")
    best_state = copy.deepcopy(predictor.state_dict())
    history = []
    start = time.perf_counter()
    for epoch in range(int(args.predictor_epochs)):
        predictor.train()
        losses = []
        for indices in _batch_indices(
            len(train),
            int(args.batch_size),
            shuffle=True,
            seed=int(args.model_seed) + epoch * 1009,
        ):
            optimizer.zero_grad(set_to_none=True)
            result = _predictor_batch_loss(
                predictor, train.batch(indices), device=device
            )
            loss = result["loss"]
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite clean predictor loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                predictor.parameters(), float(args.gradient_clip)
            )
            optimizer.step()
            losses.append(float(loss.item()))
        validation_metrics = _predictor_validation(
            predictor,
            validation,
            batch_size=int(args.batch_size),
            device=device,
        )
        record = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(losses)),
            "validation": validation_metrics,
        }
        history.append(record)
        print(json.dumps({"phase": "train_predictor", **record}), flush=True)
        if validation_metrics["loss"] < best_loss:
            best_loss = validation_metrics["loss"]
            best_state = copy.deepcopy(predictor.state_dict())
    predictor.load_state_dict(best_state)
    predictor.eval()
    predictor.requires_grad_(False)
    return {
        "best_validation_loss": float(best_loss),
        "history": history,
        "training_seconds": float(time.perf_counter() - start),
    }


def _previous_message_prediction(
    received: torch.Tensor,
    valid: torch.Tensor,
    drop: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    observed = valid * (1.0 - drop)
    last = torch.zeros_like(received[:, 0])
    history = torch.zeros_like(observed[:, 0])
    predictions = []
    available = []
    for time_index in range(received.size(1)):
        predictions.append(last)
        available.append(observed[:, time_index] * history)
        observed_t = observed[:, time_index] > 0.5
        last = torch.where(
            observed_t.unsqueeze(-1), received[:, time_index], last
        )
        history = torch.maximum(history, observed[:, time_index])
    return torch.stack(predictions, dim=1), torch.stack(available, dim=1)


def _model_logits(
    name: str,
    model: nn.Module,
    batch: SourceFreeBatch,
    *,
    predictor: CleanMessagePredictor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    received, context, valid, drop, _target = _source_free_tensors(
        batch, device
    )
    observed = valid * (1.0 - drop)
    if name == "norm_probe":
        return model(received), observed
    if name in {"frame_mlp", "raw_temporal"}:
        output = model(received, context, valid, drop)
        return output["anomaly_logits"], observed
    if name == "residual_temporal":
        with torch.no_grad():
            prediction = predictor(received, context, valid, drop)
        output = model(
            received,
            prediction["predicted_message"],
            context,
            valid,
            drop,
            prediction["prediction_available_mask"],
        )
        return output["anomaly_logits"], output["evidence_mask"]
    if name == "residual_no_predictor":
        predicted, available = _previous_message_prediction(
            received, valid, drop
        )
        output = model(
            received, predicted, context, valid, drop, available
        )
        return output["anomaly_logits"], output["evidence_mask"]
    raise ValueError(f"unknown detector model: {name}")


def _detector_loss(
    name: str,
    model: nn.Module,
    batch: SourceFreeBatch,
    *,
    predictor: CleanMessagePredictor,
    device: torch.device,
) -> torch.Tensor:
    logits, evidence_mask = _model_logits(
        name, model, batch, predictor=predictor, device=device
    )
    target = torch.from_numpy(batch.anomaly_label.astype(np.float32)).to(device)
    return masked_anomaly_bce_loss(logits, target, evidence_mask)


def _detector_validation_loss(
    name: str,
    model: nn.Module,
    validation: CleanCommunicationDataset,
    *,
    predictor: CleanMessagePredictor,
    args: argparse.Namespace,
    device: torch.device,
) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for indices in _batch_indices(
            len(validation), int(args.batch_size), shuffle=False, seed=0
        ):
            attacked = generate_shared_attack_batch(
                validation.batch(indices),
                TRAIN_CONDITION,
                protocol_seed=92001,
            )
            loss = _detector_loss(
                name,
                model,
                _source_free(attacked),
                predictor=predictor,
                device=device,
            )
            losses.append(float(loss.item()))
    return float(np.mean(losses))


def _train_detector(
    name: str,
    model: nn.Module,
    train: CleanCommunicationDataset,
    validation: CleanCommunicationDataset,
    *,
    predictor: CleanMessagePredictor,
    args: argparse.Namespace,
    device: torch.device,
    seed_offset: int,
) -> dict[str, Any]:
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    history = []
    start = time.perf_counter()
    for epoch in range(int(args.detector_epochs)):
        model.train()
        losses = []
        for indices in _batch_indices(
            len(train),
            int(args.batch_size),
            shuffle=True,
            seed=int(args.model_seed) + seed_offset + epoch * 1009,
        ):
            attacked = generate_shared_attack_batch(
                train.batch(indices),
                TRAIN_CONDITION,
                protocol_seed=62001 + epoch,
            )
            optimizer.zero_grad(set_to_none=True)
            loss = _detector_loss(
                name,
                model,
                _source_free(attacked),
                predictor=predictor,
                device=device,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite detector loss for {name}")
            loss.backward()
            for parameter in model.parameters():
                if parameter.grad is not None and not torch.isfinite(
                    parameter.grad
                ).all():
                    raise RuntimeError(f"non-finite gradient for {name}")
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(args.gradient_clip)
            )
            optimizer.step()
            losses.append(float(loss.item()))
        validation_loss = _detector_validation_loss(
            name,
            model,
            validation,
            predictor=predictor,
            args=args,
            device=device,
        )
        record = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(losses)),
            "validation_loss": validation_loss,
        }
        history.append(record)
        print(
            json.dumps({"phase": "train_detector", "model": name, **record}),
            flush=True,
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    return {
        "best_validation_loss": float(best_loss),
        "history": history,
        "training_seconds": float(time.perf_counter() - start),
    }


def _training_prior(
    train: CleanCommunicationDataset,
    *,
    batch_size: int,
) -> float:
    positive = 0
    observed_count = 0
    for indices in _batch_indices(
        len(train), batch_size, shuffle=False, seed=0
    ):
        attacked = generate_shared_attack_batch(
            train.batch(indices), TRAIN_CONDITION, protocol_seed=72001
        )
        observed = attacked.observed_edge_mask
        positive += int(attacked.anomaly_label[observed].sum())
        observed_count += int(observed.sum())
    return float(positive / max(observed_count, 1))


def _norm_reference(
    train: CleanCommunicationDataset,
    *,
    batch_size: int,
) -> tuple[float, float]:
    values = []
    for indices in _batch_indices(
        len(train), batch_size, shuffle=False, seed=0
    ):
        attacked = generate_shared_attack_batch(
            train.batch(indices), TRAIN_CONDITION, protocol_seed=72001
        )
        clean_observed = attacked.observed_edge_mask & (~attacked.anomaly_label)
        values.append(
            np.linalg.norm(
                attacked.received_message[clean_observed], axis=-1
            )
        )
    array = np.concatenate(values).astype(np.float64)
    center = float(np.median(array))
    scale = float(np.median(np.abs(array - center)) * 1.4826)
    return center, max(scale, float(array.std()), 1e-4)


def _time_only_probability(
    batch: AttackedMessageBatch,
) -> np.ndarray:
    shape = batch.anomaly_label.shape
    time = np.arange(shape[1], dtype=np.float32)[None, :, None, None]
    length = np.maximum(
        batch.episode_length.astype(np.float32)[:, None, None, None] - 1.0,
        1.0,
    )
    fraction = time / length
    onset_cdf = np.clip((fraction - 0.2) / 0.4, 0.0, 1.0)
    node_probability = float(TRAIN_CONDITION.node_rate) * onset_cdf
    link_probability = float(TRAIN_CONDITION.link_rate)
    probability = 1.0 - (
        1.0 - node_probability
    ) * (1.0 - link_probability)
    return np.broadcast_to(probability, shape).astype(np.float32)


def _collect_validation_outputs(
    name: str,
    model: nn.Module | None,
    validation: CleanCommunicationDataset,
    *,
    predictor: CleanMessagePredictor,
    anomaly_prior: float,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    all_score = []
    all_target = []
    for indices in _batch_indices(
        len(validation), int(args.batch_size), shuffle=False, seed=0
    ):
        attacked = generate_shared_attack_batch(
            validation.batch(indices),
            TRAIN_CONDITION,
            protocol_seed=92001,
        )
        source_free = _source_free(attacked)
        if name == "constant_prior":
            score = np.full(
                attacked.anomaly_label.shape,
                anomaly_prior,
                dtype=np.float32,
            )
            mask = attacked.observed_edge_mask
        elif name == "time_only":
            score = _time_only_probability(attacked)
            mask = attacked.observed_edge_mask
        else:
            if model is None:
                raise ValueError(f"missing model for {name}")
            with torch.no_grad():
                logits, mask_tensor = _model_logits(
                    name,
                    model,
                    source_free,
                    predictor=predictor,
                    device=device,
                )
            score = logits.detach().cpu().numpy()
            mask = mask_tensor.detach().cpu().numpy() > 0.5
        all_score.append(score[mask])
        all_target.append(attacked.anomaly_label[mask].astype(np.float32))
    return np.concatenate(all_score), np.concatenate(all_target)


def _fit_calibration(
    models: dict[str, nn.Module],
    validation: CleanCommunicationDataset,
    *,
    predictor: CleanMessagePredictor,
    anomaly_prior: float,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {
        "oracle_c": {"temperature": 1.0, "threshold": 0.5}
    }
    for name in ("constant_prior", "time_only", *LEARNED_METHODS):
        values, targets = _collect_validation_outputs(
            name,
            models.get(name),
            validation,
            predictor=predictor,
            anomaly_prior=anomaly_prior,
            args=args,
            device=device,
        )
        if name in {"constant_prior", "time_only"}:
            probability = np.clip(values, 1e-6, 1.0 - 1e-6)
            logits = np.log(probability / (1.0 - probability))
            temperature = 1.0
        else:
            logits = values
            temperature = fit_validation_temperature(
                logits, targets, split_name="validation"
            )
        threshold = _best_f1_threshold(
            logits, targets, temperature=temperature
        )
        result[name] = {
            "temperature": float(temperature),
            "threshold": float(threshold),
        }
    return result


def _learned_probability(
    name: str,
    model: nn.Module,
    batch: AttackedMessageBatch,
    *,
    predictor: CleanMessagePredictor,
    calibration: dict[str, float],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    with torch.no_grad():
        logits, mask = _model_logits(
            name,
            model,
            _source_free(batch),
            predictor=predictor,
            device=device,
        )
        probability = torch.sigmoid(
            logits / float(calibration["temperature"])
        )
    return (
        probability.detach().cpu().numpy(),
        mask.detach().cpu().numpy() > 0.5,
    )


class _DelayAccumulator:
    def __init__(self) -> None:
        self.detected_delays: list[int] = []
        self.censored_delays: list[int] = []
        self.total = 0
        self.detected = 0

    def append(
        self,
        batch: AttackedMessageBatch,
        probability: np.ndarray,
        evidence_mask: np.ndarray,
        *,
        threshold: float,
    ) -> None:
        prediction = probability >= float(threshold)
        batch_size, _time, sender_count, receiver_count = prediction.shape
        for batch_index in range(batch_size):
            length = int(batch.episode_length[batch_index])
            for sender_index in range(sender_count):
                onset = int(
                    batch.node_onset_index[batch_index, sender_index]
                )
                if onset < 0:
                    continue
                for receiver_index in range(receiver_count):
                    candidate = (
                        batch.observed_edge_mask[
                            batch_index, onset:length, sender_index, receiver_index
                        ]
                        & evidence_mask[
                            batch_index, onset:length, sender_index, receiver_index
                        ]
                    )
                    if not candidate.any():
                        continue
                    self.total += 1
                    detected = (
                        prediction[
                            batch_index,
                            onset:length,
                            sender_index,
                            receiver_index,
                        ]
                        & candidate
                    )
                    positions = np.flatnonzero(detected)
                    if positions.size:
                        delay = int(positions[0])
                        self.detected += 1
                        self.detected_delays.append(delay)
                        self.censored_delays.append(delay)
                    else:
                        self.censored_delays.append(max(length - onset, 0))

    def finalize(self) -> dict[str, float]:
        return {
            "eligible_pair_count": float(self.total),
            "detection_rate": float(self.detected / max(self.total, 1)),
            "mean_detected_delay": (
                float(np.mean(self.detected_delays))
                if self.detected_delays else float("nan")
            ),
            "median_detected_delay": (
                float(np.median(self.detected_delays))
                if self.detected_delays else float("nan")
            ),
            "mean_censored_delay": (
                float(np.mean(self.censored_delays))
                if self.censored_delays else float("nan")
            ),
        }


def _evaluate_condition(
    dataset: CleanCommunicationDataset,
    *,
    test_seed: int,
    condition_name: str,
    condition: SharedAttackConfig,
    models: dict[str, nn.Module],
    predictor: CleanMessagePredictor,
    student: nn.Module,
    anomaly_prior: float,
    calibration: dict[str, dict[str, float]],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    detector_accumulators = {
        method: DetectorMetricAccumulator() for method in METHODS
    }
    pipeline_accumulators = {
        method: PipelineMetricAccumulator() for method in METHODS
    }
    delay_accumulator = _DelayAccumulator()
    burn_in_count = 0
    burn_in_anomaly = 0
    protocol_seed = int(test_seed) * 100003 + 173
    for indices in _batch_indices(
        len(dataset), int(args.batch_size), shuffle=False, seed=0
    ):
        attacked = generate_shared_attack_batch(
            dataset.batch(indices), condition, protocol_seed=protocol_seed
        )
        probability: dict[str, np.ndarray] = {
            "oracle_c": attacked.anomaly_label.astype(np.float32),
            "constant_prior": np.full(
                attacked.anomaly_label.shape,
                anomaly_prior,
                dtype=np.float32,
            ),
            "time_only": _time_only_probability(attacked),
        }
        evidence_mask: dict[str, np.ndarray] = {
            "oracle_c": attacked.observed_edge_mask,
            "constant_prior": attacked.observed_edge_mask,
            "time_only": attacked.observed_edge_mask,
        }
        for name in LEARNED_METHODS:
            probability[name], evidence_mask[name] = _learned_probability(
                name,
                models[name],
                attacked,
                predictor=predictor,
                calibration=calibration[name],
                device=device,
            )

        canonical_available = evidence_mask["residual_temporal"]
        burn_in = attacked.observed_edge_mask & (~canonical_available)
        burn_in_count += int(burn_in.sum())
        burn_in_anomaly += int(attacked.anomaly_label[burn_in].sum())
        delay_accumulator.append(
            attacked,
            probability["residual_temporal"],
            canonical_available,
            threshold=calibration["residual_temporal"]["threshold"],
        )
        for method in METHODS:
            detector_accumulators[method].append(
                attacked,
                probability[method],
                evaluation_mask=evidence_mask[method],
            )
            student_result = _student_output(
                student,
                probability[method],
                attacked,
                device=device,
            )
            pipeline_accumulators[method].append(
                attacked, student_result
            )

    detector = {
        name: accumulator.finalize(
            threshold=calibration[name]["threshold"]
        )
        for name, accumulator in detector_accumulators.items()
    }
    for name, metrics in detector.items():
        clean_specificity = metrics["groups"]["clean"]["specificity"]
        metrics["clean_false_positive_rate"] = (
            float(1.0 - clean_specificity)
            if np.isfinite(clean_specificity)
            else float("nan")
        )
    return {
        "condition": condition_name,
        "attack_config": asdict(condition),
        "detector": detector,
        "pipeline": {
            name: accumulator.finalize()
            for name, accumulator in pipeline_accumulators.items()
        },
        "residual_temporal_onset_delay": delay_accumulator.finalize(),
        "burn_in": {
            "count": float(burn_in_count),
            "anomaly_rate": float(
                burn_in_anomaly / max(burn_in_count, 1)
            ),
            "policy": "fixed anomaly prior; excluded from detector AUROC",
        },
    }


def _mean(aggregate: dict[str, Any], *path: str) -> float:
    value: Any = aggregate
    for key in path:
        value = value[key]
    return float(value["mean"])


def _acceptance(
    aggregate: dict[str, Any],
    *,
    student_hash_unchanged: bool,
    predictor_frozen: bool,
) -> dict[str, Any]:
    seen_c = _mean(
        aggregate["seen"], "detector", "residual_temporal", "C", "auroc"
    )
    norm_probe = _mean(
        aggregate["seen"], "detector", "norm_probe", "C", "auroc"
    )
    norm_matched = _mean(
        aggregate["norm_matched"],
        "detector",
        "residual_temporal",
        "C",
        "auroc",
    )
    unseen_names = (
        "epsilon_0.1",
        "epsilon_0.3",
        "unseen_direction",
        "unseen_operator",
    )
    unseen = {
        name: _mean(
            aggregate[name],
            "detector",
            "residual_temporal",
            "C",
            "auroc",
        )
        for name in unseen_names
    }
    frame = _mean(
        aggregate["seen"], "detector", "frame_mlp", "C", "auroc"
    )
    raw = _mean(
        aggregate["seen"], "detector", "raw_temporal", "C", "auroc"
    )
    source = _mean(
        aggregate["seen"],
        "pipeline",
        "residual_temporal",
        "source_exclusive",
        "auroc",
    )
    node = _mean(
        aggregate["seen"],
        "pipeline",
        "residual_temporal",
        "node_sender_first_valid",
        "auroc",
    )
    link = _mean(
        aggregate["seen"],
        "pipeline",
        "residual_temporal",
        "link_clean_node",
        "auroc",
    )
    oracle = _mean(
        aggregate["seen"],
        "pipeline",
        "oracle_c",
        "source_exclusive",
        "auroc",
    )
    ece = _mean(
        aggregate["seen"], "detector", "residual_temporal", "C", "ece"
    )
    conditions = {
        "seen_C_auroc_at_least_0.80": seen_c >= 0.80,
        "norm_probe_auroc_at_most_0.60": norm_probe <= 0.60,
        "norm_matched_C_auroc_at_least_0.75": norm_matched >= 0.75,
        "worst_unseen_C_auroc_at_least_0.70": min(unseen.values()) >= 0.70,
        "residual_beats_frame_by_0.05": seen_c - frame >= 0.05,
        "residual_beats_raw_temporal_by_0.05": seen_c - raw >= 0.05,
        "source_auroc_at_least_0.80": source >= 0.80,
        "node_auroc_at_least_0.75": node >= 0.75,
        "clean_node_link_auroc_at_least_0.75": link >= 0.75,
        "oracle_source_gap_at_most_0.15": oracle - source <= 0.15,
        "ECE_at_most_0.10": ece <= 0.10,
        "stage3_student_hash_unchanged": student_hash_unchanged,
        "clean_predictor_frozen_during_detector_training": predictor_frozen,
    }
    observed = {
        "seen_C_auroc": seen_c,
        "norm_probe_C_auroc": norm_probe,
        "norm_matched_C_auroc": norm_matched,
        "unseen_C_auroc": unseen,
        "worst_unseen_C_auroc": min(unseen.values()),
        "frame_C_auroc": frame,
        "raw_temporal_C_auroc": raw,
        "residual_frame_advantage": seen_c - frame,
        "residual_raw_temporal_advantage": seen_c - raw,
        "source_auroc": source,
        "node_auroc": node,
        "clean_node_link_auroc": link,
        "oracle_source_auroc": oracle,
        "oracle_source_gap": oracle - source,
        "ECE": ece,
        "student_hash_unchanged": student_hash_unchanged,
        "predictor_frozen": predictor_frozen,
    }
    return {
        "conditions": conditions,
        "observed": observed,
        "metric_gates_passed": bool(all(conditions.values())),
        "ready_for_formal": bool(all(conditions.values())),
    }


def _save_checkpoint(
    model: nn.Module,
    path: Path,
    *,
    kind: str,
    config: dict[str, Any],
    training: dict[str, Any],
) -> None:
    torch.save(
        {
            "kind": kind,
            "config": config,
            "training": training,
            "state_dict": model.state_dict(),
        },
        path,
    )


def main() -> None:
    args = _parse_args()
    test_paths = _parse_test_files(args.test_file)
    _validate_args(args, test_paths)
    _seed_everything(int(args.model_seed))
    device = _device(args.device)
    start = time.perf_counter()

    train = CleanCommunicationDataset(args.train_files)
    validation = CleanCommunicationDataset([args.validation_file])
    tests = {
        seed: CleanCommunicationDataset([path])
        for seed, path in sorted(test_paths.items())
    }
    assert_disjoint_episode_splits(train, validation, list(tests.values()))
    if not args.pilot:
        for seed, dataset in tests.items():
            if len(dataset) < 256:
                raise ValueError(
                    f"formal test seed {seed} has fewer than 256 episodes"
                )

    student_file_before = _sha256_file(args.student_checkpoint)
    if student_file_before != EXPECTED_STUDENT_SHA256:
        raise RuntimeError("Stage 3 checkpoint hash does not match frozen input")

    predictor_config = CleanMessagePredictorConfig()
    _seed_everything(int(args.model_seed))
    predictor = CleanMessagePredictor(predictor_config)
    predictor_training = _train_predictor(
        predictor, train, validation, args=args, device=device
    )
    predictor_state_before_detectors = _module_state_sha256(predictor)

    raw_temporal_config = LocalAnomalyEvidenceDetectorConfig(recurrent=True)
    frame_config = LocalAnomalyEvidenceDetectorConfig(recurrent=False)
    residual_config = PredictiveResidualAnomalyDetectorConfig(recurrent=True)
    norm_center, norm_scale = _norm_reference(
        train, batch_size=int(args.batch_size)
    )
    models: dict[str, nn.Module] = {}
    detector_training: dict[str, Any] = {}
    for offset, name in enumerate(LEARNED_METHODS):
        _seed_everything(int(args.model_seed) + 100 + offset)
        if name == "norm_probe":
            model = NormOnlyProbe(center=norm_center, scale=norm_scale)
        elif name == "frame_mlp":
            model = LocalAnomalyEvidenceDetector(frame_config)
        elif name == "raw_temporal":
            model = LocalAnomalyEvidenceDetector(raw_temporal_config)
        elif name in {
            "residual_temporal",
            "residual_no_predictor",
        }:
            model = PredictiveResidualAnomalyDetector(residual_config)
        else:
            raise ValueError(f"unknown model constructor: {name}")
        detector_training[name] = _train_detector(
            name,
            model,
            train,
            validation,
            predictor=predictor,
            args=args,
            device=device,
            seed_offset=(offset + 1) * 100000,
        )
        models[name] = model
    predictor_state_after_detectors = _module_state_sha256(predictor)
    predictor_frozen = (
        predictor_state_before_detectors == predictor_state_after_detectors
        and not any(
            parameter.requires_grad for parameter in predictor.parameters()
        )
    )

    anomaly_prior = _training_prior(
        train, batch_size=int(args.batch_size)
    )
    calibration = _fit_calibration(
        models,
        validation,
        predictor=predictor,
        anomaly_prior=anomaly_prior,
        args=args,
        device=device,
    )
    student, student_payload = _load_frozen_student(
        args.student_checkpoint, device=device
    )
    student_state_before = _module_state_sha256(student)

    seed_results: dict[str, dict[str, Any]] = {}
    for test_seed, dataset in tests.items():
        seed_result = {}
        for condition_name, condition in CONDITIONS.items():
            seed_result[condition_name] = _evaluate_condition(
                dataset,
                test_seed=test_seed,
                condition_name=condition_name,
                condition=condition,
                models=models,
                predictor=predictor,
                student=student,
                anomaly_prior=anomaly_prior,
                calibration=calibration,
                args=args,
                device=device,
            )
            print(
                json.dumps(
                    {
                        "phase": "evaluate",
                        "test_seed": test_seed,
                        "condition": condition_name,
                    }
                ),
                flush=True,
            )
        seed_results[str(test_seed)] = seed_result

    student_state_after = _module_state_sha256(student)
    student_file_after = _sha256_file(args.student_checkpoint)
    student_hash_unchanged = (
        student_file_before == student_file_after
        and student_state_before == student_state_after
    )
    predictor_state_after_evaluation = _module_state_sha256(predictor)
    predictor_frozen = (
        predictor_frozen
        and predictor_state_after_detectors == predictor_state_after_evaluation
    )
    aggregate = {
        condition_name: _recursive_summary(
            [
                seed_results[str(seed)][condition_name]
                for seed in sorted(tests)
            ]
        )
        for condition_name in CONDITIONS
    }
    acceptance = _acceptance(
        aggregate,
        student_hash_unchanged=student_hash_unchanged,
        predictor_frozen=predictor_frozen,
    )

    args.checkpoint_dir.mkdir(parents=True, exist_ok=False)
    _save_checkpoint(
        predictor,
        args.checkpoint_dir / "clean_message_predictor.pt",
        kind="clean_message_predictor",
        config=asdict(predictor_config),
        training=predictor_training,
    )
    model_configs = {
        "norm_probe": {
            "center": norm_center,
            "scale": norm_scale,
            "input": "received_message_l2_norm_only",
        },
        "frame_mlp": asdict(frame_config),
        "raw_temporal": asdict(raw_temporal_config),
        "residual_temporal": asdict(residual_config),
        "residual_no_predictor": asdict(residual_config),
    }
    for name, model in models.items():
        _save_checkpoint(
            model,
            args.checkpoint_dir / f"{name}.pt",
            kind=name,
            config=model_configs[name],
            training=detector_training[name],
        )

    predictor_validation = _predictor_validation(
        predictor,
        validation,
        batch_size=int(args.batch_size),
        device=device,
    )
    result = {
        "stage": 5,
        "name": "predictive_residual_anomaly_evidence_v2",
        "formal": not bool(args.pilot),
        "data": {
            "train_files": [str(path) for path in args.train_files],
            "validation_file": str(args.validation_file),
            "test_files": {
                str(seed): str(path)
                for seed, path in sorted(test_paths.items())
            },
            "train_episode_count": len(train),
            "validation_episode_count": len(validation),
            "test_episode_count": {
                str(seed): len(dataset) for seed, dataset in tests.items()
            },
            "split_episode_tokens_disjoint": True,
        },
        "attack_protocol": {
            "name": "shared_operator_v2",
            "train": asdict(TRAIN_CONDITION),
            "conditions": {
                name: asdict(condition)
                for name, condition in CONDITIONS.items()
            },
            "node_link_use_same_operator": True,
            "norm_preserving": True,
            "node_random_onset_is_training_default": True,
            "first_frame_onset_is_evaluation_only": True,
        },
        "training": {
            "detector_target": "C = N OR L",
            "source_labels_used_for_detector_optimization": False,
            "detector_loss": "observed predictive-evidence BCE(C)",
            "predictor_loss": "clean MSE + cosine reconstruction",
            "absolute_sender_identity_used": False,
            "sender_role_used": False,
            "cross_receiver_execution_input_used": False,
            "clean_message_used_by_detector": False,
            "parameters": {
                "predictor_epochs": int(args.predictor_epochs),
                "detector_epochs": int(args.detector_epochs),
                "batch_size": int(args.batch_size),
                "learning_rate": float(args.learning_rate),
                "weight_decay": float(args.weight_decay),
                "gradient_clip": float(args.gradient_clip),
                "model_seed": int(args.model_seed),
                "device": str(device),
            },
            "predictor": predictor_training,
            "predictor_validation": predictor_validation,
            "detectors": detector_training,
            "anomaly_prior": anomaly_prior,
            "calibration": calibration,
        },
        "student": {
            "checkpoint": str(args.student_checkpoint),
            "checkpoint_sha256_before": student_file_before,
            "checkpoint_sha256_after": student_file_after,
            "state_sha256_before": student_state_before,
            "state_sha256_after": student_state_after,
            "hash_unchanged": student_hash_unchanged,
            "requires_grad": any(
                parameter.requires_grad for parameter in student.parameters()
            ),
            "config": student_payload["student_config"],
            "joint_finetuning": False,
        },
        "predictor_freeze": {
            "state_before_detector_training": predictor_state_before_detectors,
            "state_after_detector_training": predictor_state_after_detectors,
            "state_after_evaluation": predictor_state_after_evaluation,
            "frozen": predictor_frozen,
        },
        "controls": list(METHODS),
        "seed_results": seed_results,
        "aggregate": aggregate,
        "acceptance": acceptance,
        "complexity": {
            "parameter_count": {
                "clean_message_predictor": sum(
                    parameter.numel() for parameter in predictor.parameters()
                ),
                **{
                    name: sum(
                        parameter.numel() for parameter in model.parameters()
                    )
                    for name, model in models.items()
                },
            },
            "runtime_seconds": float(time.perf_counter() - start),
            "peak_process_rss_megabytes": float(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
            ),
        },
        "checkpoint_dir": str(args.checkpoint_dir),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(result["acceptance"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
