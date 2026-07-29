#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import resource
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vita.components.local_anomaly_evidence_detector import (
    LocalAnomalyEvidenceDetector,
    LocalAnomalyEvidenceDetectorConfig,
    masked_anomaly_bce_loss,
)
from src.vita.components.local_persistent_transient_student import (
    LocalPersistentTransientStudent,
    LocalPersistentTransientStudentConfig,
)
from tools.stage4_anomaly_evidence_data import (
    AttackedMessageBatch,
    CleanCommunicationDataset,
    SharedAttackConfig,
    assert_disjoint_episode_splits,
    generate_shared_attack_batch,
)
from tools.stage4_anomaly_evidence_metrics import (
    DetectorMetricAccumulator,
    PipelineMetricAccumulator,
)


DEFAULT_STUDENT = (
    ROOT
    / "runs/structural_attribution/stage3_local_distillation/"
    "formal_20260729/checkpoints/local_gru_soft.pt"
)
CONDITIONS = {
    "seen": SharedAttackConfig(epsilon=0.2),
    "norm_matched": SharedAttackConfig(epsilon=0.2, norm_matched=True),
    "epsilon_0.1": SharedAttackConfig(epsilon=0.1),
    "epsilon_0.3": SharedAttackConfig(epsilon=0.3),
    "unseen_direction": SharedAttackConfig(
        epsilon=0.2, direction_namespace="unseen_direction"
    ),
    "unseen_operator": SharedAttackConfig(
        epsilon=0.2, operator="sparse_norm_bounded_random"
    ),
}
METHODS = (
    "oracle_c",
    "constant_prior",
    "norm_probe",
    "frame_mlp",
    "temporal_hard",
    "temporal_soft",
)


@dataclass(frozen=True)
class DetectorTrainingBatch:
    received_message: np.ndarray
    receiver_context: np.ndarray
    valid_edge_mask: np.ndarray
    drop_mask: np.ndarray
    anomaly_label: np.ndarray


class NormOnlyProbe(nn.Module):
    """Strong scalar control for two-sided deviations from the normal norm."""

    def __init__(self, *, center: float, scale: float) -> None:
        super().__init__()
        self.register_buffer(
            "center", torch.tensor(float(center), dtype=torch.float32)
        )
        self.register_buffer(
            "scale",
            torch.tensor(max(float(scale), 1e-4), dtype=torch.float32),
        )
        self.head = nn.Linear(1, 1)
        with torch.no_grad():
            self.head.weight.fill_(1.0)
            self.head.bias.fill_(-3.0)

    def forward(self, received_message: torch.Tensor) -> torch.Tensor:
        norm = received_message.float().norm(
            p=2, dim=-1, keepdim=True
        )
        deviation = ((norm - self.center).abs() / self.scale).clamp_max(100.0)
        return self.head(deviation).squeeze(-1)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a source-free local anomaly detector and evaluate its "
            "interface to the frozen Stage 3 attribution student."
        )
    )
    parser.add_argument("--train-files", type=Path, nargs="+", required=True)
    parser.add_argument("--validation-file", type=Path, required=True)
    parser.add_argument(
        "--test-file",
        action="append",
        required=True,
        help="Repeated SEED=PATH entries; formal mode requires seeds 1,2,3.",
    )
    parser.add_argument(
        "--student-checkpoint", type=Path, default=DEFAULT_STUDENT
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--gradient-clip", type=float, default=5.0)
    parser.add_argument("--model-seed", type=int, default=43)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Allow fewer than 256 episodes per test seed; cannot pass Stage 4.",
    )
    return parser.parse_args()


def _parse_test_files(values: Sequence[str]) -> dict[int, Path]:
    result: dict[int, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError("--test-file must use SEED=PATH")
        seed_text, path_text = value.split("=", 1)
        seed = int(seed_text)
        if seed in result:
            raise ValueError(f"duplicate test seed {seed}")
        result[seed] = Path(path_text).expanduser().resolve()
    return result


def _device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _module_state_sha256(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def _validate_args(
    args: argparse.Namespace,
    tests: dict[int, Path],
) -> None:
    for name in ("epochs", "batch_size"):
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
    expected_root = (
        ROOT / "runs/structural_attribution/stage4_anomaly_evidence"
    ).resolve()
    if expected_root not in args.output.parents:
        raise ValueError(f"--output must be under {expected_root}")
    if expected_root not in args.checkpoint_dir.parents:
        raise ValueError(f"--checkpoint-dir must be under {expected_root}")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    if not args.pilot and set(tests) != {1, 2, 3}:
        raise ValueError("formal mode requires exactly test seeds 1, 2, and 3")


def _detector_view(batch: AttackedMessageBatch) -> DetectorTrainingBatch:
    """Discard source masks before any detector optimization code is called."""

    return DetectorTrainingBatch(
        received_message=batch.received_message,
        receiver_context=batch.receiver_context,
        valid_edge_mask=batch.valid_edge_mask,
        drop_mask=batch.drop_mask,
        anomaly_label=batch.anomaly_label,
    )


def _batch_indices(
    count: int,
    batch_size: int,
    *,
    shuffle: bool,
    seed: int,
) -> list[np.ndarray]:
    indices = np.arange(count, dtype=np.int64)
    if shuffle:
        np.random.RandomState(seed).shuffle(indices)
    return [
        indices[start : start + batch_size]
        for start in range(0, count, batch_size)
    ]


def _as_tensors(
    batch: DetectorTrainingBatch,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    return (
        torch.from_numpy(batch.received_message).to(device=device),
        torch.from_numpy(batch.receiver_context).to(device=device),
        torch.from_numpy(batch.valid_edge_mask.astype(np.float32)).to(
            device=device
        ),
        torch.from_numpy(batch.drop_mask.astype(np.float32)).to(device=device),
        torch.from_numpy(batch.anomaly_label.astype(np.float32)).to(
            device=device
        ),
    )


def _forward_detector_logits(
    model: nn.Module,
    received_message: torch.Tensor,
    receiver_context: torch.Tensor,
    valid_edge_mask: torch.Tensor,
    drop_mask: torch.Tensor,
) -> torch.Tensor:
    if isinstance(model, NormOnlyProbe):
        return model(received_message)
    if not isinstance(model, LocalAnomalyEvidenceDetector):
        raise TypeError(f"unsupported detector type: {type(model)!r}")
    return model(
        received_message,
        receiver_context,
        valid_edge_mask,
        drop_mask,
    )["anomaly_logits"]


def _detector_loss(
    model: nn.Module,
    batch: DetectorTrainingBatch,
    *,
    device: torch.device,
) -> torch.Tensor:
    received, context, valid, drop, anomaly = _as_tensors(batch, device)
    logits = _forward_detector_logits(
        model, received, context, valid, drop
    )
    observed = valid * (1.0 - drop)
    return masked_anomaly_bce_loss(logits, anomaly, observed)


def _validation_loss(
    model: nn.Module,
    dataset: CleanCommunicationDataset,
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for indices in _batch_indices(
            len(dataset), int(args.batch_size), shuffle=False, seed=0
        ):
            clean = dataset.batch(indices)
            attacked = generate_shared_attack_batch(
                clean,
                CONDITIONS["seen"],
                protocol_seed=91001,
            )
            loss = _detector_loss(
                model, _detector_view(attacked), device=device
            )
            losses.append(float(loss.item()))
    return float(np.mean(losses))


def _train_model(
    model: nn.Module,
    train: CleanCommunicationDataset,
    validation: CleanCommunicationDataset,
    *,
    args: argparse.Namespace,
    device: torch.device,
    seed_offset: int,
    model_name: str,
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
    start_time = time.perf_counter()
    for epoch in range(int(args.epochs)):
        model.train()
        epoch_losses = []
        for indices in _batch_indices(
            len(train),
            int(args.batch_size),
            shuffle=True,
            seed=int(args.model_seed) + seed_offset + epoch * 1009,
        ):
            clean = train.batch(indices)
            attacked = generate_shared_attack_batch(
                clean,
                CONDITIONS["seen"],
                protocol_seed=61001 + epoch,
            )
            source_free = _detector_view(attacked)
            optimizer.zero_grad(set_to_none=True)
            loss = _detector_loss(
                model, source_free, device=device
            )
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite detector loss")
            loss.backward()
            for parameter in model.parameters():
                if parameter.grad is not None and not torch.isfinite(
                    parameter.grad
                ).all():
                    raise RuntimeError("non-finite detector gradient")
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(args.gradient_clip)
            )
            optimizer.step()
            epoch_losses.append(float(loss.item()))
        validation_loss = _validation_loss(
            model, validation, args=args, device=device
        )
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": float(np.mean(epoch_losses)),
                "validation_loss": validation_loss,
            }
        )
        print(
            json.dumps(
                {
                    "phase": "train_detector",
                    "model": model_name,
                    "epoch": epoch + 1,
                    "epochs": int(args.epochs),
                    "train_loss": history[-1]["train_loss"],
                    "validation_loss": validation_loss,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return {
        "best_validation_loss": float(best_loss),
        "history": history,
        "training_seconds": float(time.perf_counter() - start_time),
    }


def _collect_logits_and_targets(
    model: nn.Module,
    dataset: CleanCommunicationDataset,
    *,
    args: argparse.Namespace,
    device: torch.device,
    split_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    if split_name != "validation":
        raise ValueError("calibration data must come from validation split")
    model.eval()
    all_logits = []
    all_targets = []
    with torch.no_grad():
        for indices in _batch_indices(
            len(dataset), int(args.batch_size), shuffle=False, seed=0
        ):
            clean = dataset.batch(indices)
            attacked = generate_shared_attack_batch(
                clean,
                CONDITIONS["seen"],
                protocol_seed=91001,
            )
            source_free = _detector_view(attacked)
            received, context, valid, drop, anomaly = _as_tensors(
                source_free, device
            )
            logits = _forward_detector_logits(
                model, received, context, valid, drop
            )
            observed = (valid > 0.5) & (drop < 0.5)
            all_logits.append(logits[observed].detach().cpu().numpy())
            all_targets.append(anomaly[observed].detach().cpu().numpy())
    return np.concatenate(all_logits), np.concatenate(all_targets)


def fit_validation_temperature(
    logits: np.ndarray,
    targets: np.ndarray,
    *,
    split_name: str,
) -> float:
    if split_name != "validation":
        raise ValueError("temperature may only be fitted on validation data")
    logits_tensor = torch.from_numpy(logits).float()
    targets_tensor = torch.from_numpy(targets).float()
    log_temperature = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.Adam([log_temperature], lr=0.03)
    for _ in range(300):
        optimizer.zero_grad(set_to_none=True)
        temperature = log_temperature.exp().clamp(0.05, 20.0)
        loss = F.binary_cross_entropy_with_logits(
            logits_tensor / temperature, targets_tensor
        )
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            log_temperature.clamp_(math.log(0.05), math.log(20.0))
    return float(log_temperature.detach().exp().clamp(0.05, 20.0))


def _best_f1_threshold(
    logits: np.ndarray,
    targets: np.ndarray,
    *,
    temperature: float,
) -> float:
    probability = 1.0 / (
        1.0 + np.exp(-np.asarray(logits) / float(temperature))
    )
    target = np.asarray(targets) > 0.5
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in np.linspace(0.05, 0.95, 181):
        prediction = probability >= threshold
        true_positive = int((prediction & target).sum())
        false_positive = int((prediction & (~target)).sum())
        false_negative = int(((~prediction) & target).sum())
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(threshold)
    return best_threshold


def _training_anomaly_prior(
    dataset: CleanCommunicationDataset,
    *,
    batch_size: int,
) -> float:
    positive = 0
    observed_count = 0
    for indices in _batch_indices(
        len(dataset), batch_size, shuffle=False, seed=0
    ):
        attacked = generate_shared_attack_batch(
            dataset.batch(indices),
            CONDITIONS["seen"],
            protocol_seed=71001,
        )
        observed = attacked.observed_edge_mask
        positive += int(attacked.anomaly_label[observed].sum())
        observed_count += int(observed.sum())
    return float(positive / max(observed_count, 1))


def _training_norm_reference(
    dataset: CleanCommunicationDataset,
    *,
    batch_size: int,
) -> tuple[float, float]:
    """Fit the norm-only control using received messages and C labels only."""

    clean_norms = []
    for indices in _batch_indices(
        len(dataset), batch_size, shuffle=False, seed=0
    ):
        attacked = generate_shared_attack_batch(
            dataset.batch(indices),
            CONDITIONS["seen"],
            protocol_seed=71001,
        )
        source_free = _detector_view(attacked)
        observed_clean = (
            source_free.valid_edge_mask
            & (~source_free.drop_mask)
            & (~source_free.anomaly_label)
        )
        if observed_clean.any():
            clean_norms.append(
                np.linalg.norm(
                    source_free.received_message[observed_clean], axis=-1
                )
            )
    if not clean_norms:
        raise RuntimeError("no observed C=0 messages for norm probe")
    values = np.concatenate(clean_norms).astype(np.float64)
    center = float(np.median(values))
    absolute_deviation = np.abs(values - center)
    robust_scale = float(np.median(absolute_deviation) * 1.4826)
    if robust_scale < 1e-4:
        robust_scale = max(float(values.std()), 1e-4)
    return center, robust_scale


def _load_frozen_student(
    checkpoint_path: Path,
    *,
    device: torch.device,
) -> tuple[LocalPersistentTransientStudent, dict[str, Any]]:
    payload = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    config = LocalPersistentTransientStudentConfig(
        **payload["student_config"]
    )
    student = LocalPersistentTransientStudent(config)
    student.load_state_dict(payload["state_dict"], strict=True)
    student.eval()
    student.requires_grad_(False)
    student.to(device)
    return student, payload


def _student_output(
    student: LocalPersistentTransientStudent,
    evidence: np.ndarray,
    batch: AttackedMessageBatch,
    *,
    device: torch.device,
) -> dict[str, np.ndarray]:
    with torch.no_grad():
        output = student(
            torch.from_numpy(evidence.astype(np.float32)).to(device),
            torch.from_numpy(
                batch.valid_edge_mask.astype(np.float32)
            ).to(device),
            torch.from_numpy(batch.drop_mask.astype(np.float32)).to(device),
        )
    return {
        key: value.detach().cpu().numpy()
        for key, value in output.items()
        if key
        in {
            "node_posterior",
            "edge_posterior",
            "joint_posterior",
        }
    }


def _probabilities(
    model: nn.Module,
    batch: AttackedMessageBatch,
    *,
    device: torch.device,
    temperature: float = 1.0,
) -> np.ndarray:
    source_free = _detector_view(batch)
    received, context, valid, drop, _anomaly = _as_tensors(
        source_free, device
    )
    model.eval()
    with torch.no_grad():
        logits = _forward_detector_logits(
            model, received, context, valid, drop
        )
        probability = torch.sigmoid(logits / float(temperature))
    return probability.detach().cpu().numpy()


def _evaluate_seed_condition(
    dataset: CleanCommunicationDataset,
    *,
    test_seed: int,
    condition_name: str,
    condition: SharedAttackConfig,
    models: dict[str, nn.Module],
    student: LocalPersistentTransientStudent,
    anomaly_prior: float,
    temperature: float,
    threshold: float,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    detector_accumulators = {
        "constant_prior": DetectorMetricAccumulator(),
        "norm_probe": DetectorMetricAccumulator(),
        "frame_mlp": DetectorMetricAccumulator(),
        "temporal_soft": DetectorMetricAccumulator(),
        "temporal_hard": DetectorMetricAccumulator(),
    }
    pipeline_accumulators = {
        method: PipelineMetricAccumulator() for method in METHODS
    }
    protocol_seed = int(test_seed) * 100003 + 73
    for indices in _batch_indices(
        len(dataset), int(args.batch_size), shuffle=False, seed=0
    ):
        clean = dataset.batch(indices)
        attacked = generate_shared_attack_batch(
            clean,
            condition,
            protocol_seed=protocol_seed,
        )
        norm_probability = _probabilities(
            models["norm_probe"], attacked, device=device
        )
        frame_probability = _probabilities(
            models["frame_mlp"], attacked, device=device
        )
        temporal_probability = _probabilities(
            models["temporal"], attacked,
            device=device,
            temperature=temperature,
        )
        temporal_hard = (
            temporal_probability >= float(threshold)
        ).astype(np.float32)
        constant_probability = np.full(
            attacked.anomaly_label.shape,
            anomaly_prior,
            dtype=np.float32,
        )
        detector_accumulators["constant_prior"].append(
            attacked, constant_probability
        )
        detector_accumulators["norm_probe"].append(
            attacked, norm_probability
        )
        detector_accumulators["frame_mlp"].append(
            attacked, frame_probability
        )
        detector_accumulators["temporal_soft"].append(
            attacked, temporal_probability
        )
        detector_accumulators["temporal_hard"].append(
            attacked, temporal_hard
        )

        evidence_by_method = {
            "oracle_c": attacked.anomaly_label.astype(np.float32),
            "constant_prior": constant_probability,
            "norm_probe": norm_probability,
            "frame_mlp": frame_probability,
            "temporal_hard": temporal_hard,
            "temporal_soft": temporal_probability,
        }
        for method, evidence in evidence_by_method.items():
            student_result = _student_output(
                student, evidence, attacked, device=device
            )
            pipeline_accumulators[method].append(
                attacked, student_result
            )

    detector = {
        name: accumulator.finalize(threshold=threshold)
        for name, accumulator in detector_accumulators.items()
    }
    pipeline = {
        name: accumulator.finalize()
        for name, accumulator in pipeline_accumulators.items()
    }
    return {
        "condition": condition_name,
        "attack_config": asdict(condition),
        "detector": detector,
        "pipeline": pipeline,
    }


def _recursive_summary(values: Sequence[Any]) -> Any:
    if not values:
        return {}
    if all(isinstance(value, dict) for value in values):
        common = set(values[0])
        for value in values[1:]:
            common.intersection_update(value)
        return {
            key: _recursive_summary([value[key] for value in values])
            for key in sorted(common)
        }
    if all(
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, bool)
        for value in values
    ):
        array = np.asarray(values, dtype=np.float64)
        finite = array[np.isfinite(array)]
        return {
            "mean": float(finite.mean()) if finite.size else float("nan"),
            "std": float(finite.std()) if finite.size else float("nan"),
            "values": [float(value) for value in array],
        }
    if all(value == values[0] for value in values):
        return values[0]
    return list(values)


def _mean(
    aggregate: dict[str, Any],
    *path: str,
) -> float:
    value: Any = aggregate
    for key in path:
        value = value[key]
    return float(value["mean"])


def _acceptance(
    aggregate: dict[str, Any],
    *,
    student_hash_unchanged: bool,
    pilot: bool,
) -> dict[str, Any]:
    seen_detector = _mean(
        aggregate["seen"],
        "detector", "temporal_soft", "C", "auroc",
    )
    norm_matched = _mean(
        aggregate["norm_matched"],
        "detector", "temporal_soft", "C", "auroc",
    )
    unseen_names = (
        "epsilon_0.1",
        "epsilon_0.3",
        "unseen_direction",
        "unseen_operator",
    )
    unseen_detector = {
        name: _mean(
            aggregate[name],
            "detector", "temporal_soft", "C", "auroc",
        )
        for name in unseen_names
    }
    seen_ece = _mean(
        aggregate["seen"],
        "detector", "temporal_soft", "C", "ece",
    )
    predicted_rate = _mean(
        aggregate["seen"],
        "detector", "temporal_soft", "C", "predicted_positive_rate",
    )
    soft_source = _mean(
        aggregate["seen"],
        "pipeline", "temporal_soft", "source_exclusive", "auroc",
    )
    node_auroc = _mean(
        aggregate["seen"],
        "pipeline", "temporal_soft", "node_sender_first_valid", "auroc",
    )
    link_auroc = _mean(
        aggregate["seen"],
        "pipeline", "temporal_soft", "link_clean_node", "auroc",
    )
    oracle_source = _mean(
        aggregate["seen"],
        "pipeline", "oracle_c", "source_exclusive", "auroc",
    )
    frame_source = _mean(
        aggregate["seen"],
        "pipeline", "frame_mlp", "source_exclusive", "auroc",
    )
    unseen_advantages = {
        name: (
            _mean(
                aggregate[name],
                "pipeline", "temporal_soft", "source_exclusive", "auroc",
            )
            - _mean(
                aggregate[name],
                "pipeline", "norm_probe", "source_exclusive", "auroc",
            )
        )
        for name in unseen_names
    }
    soft_brier = _mean(
        aggregate["seen"],
        "detector", "temporal_soft", "C", "brier",
    )
    hard_brier = _mean(
        aggregate["seen"],
        "detector", "temporal_hard", "C", "brier",
    )
    soft_ece = _mean(
        aggregate["seen"],
        "detector", "temporal_soft", "C", "ece",
    )
    hard_ece = _mean(
        aggregate["seen"],
        "detector", "temporal_hard", "C", "ece",
    )
    observed = {
        "seen_detector_C_auroc": seen_detector,
        "norm_matched_detector_C_auroc": norm_matched,
        "unseen_detector_C_auroc": unseen_detector,
        "worst_unseen_detector_C_auroc": min(unseen_detector.values()),
        "seen_detector_ECE": seen_ece,
        "seen_predicted_positive_rate": predicted_rate,
        "soft_source_auroc": soft_source,
        "soft_node_auroc": node_auroc,
        "soft_clean_node_link_auroc": link_auroc,
        "oracle_source_gap": oracle_source - soft_source,
        "temporal_frame_source_advantage": soft_source - frame_source,
        "unseen_temporal_norm_advantage": unseen_advantages,
        "worst_unseen_temporal_norm_advantage": min(
            unseen_advantages.values()
        ),
        "soft_detector_brier": soft_brier,
        "hard_detector_brier": hard_brier,
        "soft_detector_ece": soft_ece,
        "hard_detector_ece": hard_ece,
        "student_hash_unchanged": bool(student_hash_unchanged),
        "formal_protocol": not bool(pilot),
    }
    conditions = {
        "formal_protocol": not bool(pilot),
        "seen_detector_C_auroc_at_least_0.80": seen_detector >= 0.80,
        "norm_matched_C_auroc_at_least_0.75": norm_matched >= 0.75,
        "worst_unseen_C_auroc_at_least_0.70": min(
            unseen_detector.values()
        ) >= 0.70,
        "detector_ECE_at_most_0.10": seen_ece <= 0.10,
        "detector_not_collapsed": 0.01 < predicted_rate < 0.99,
        "soft_source_auroc_at_least_0.80": soft_source >= 0.80,
        "node_auroc_at_least_0.75": node_auroc >= 0.75,
        "clean_node_link_auroc_at_least_0.75": link_auroc >= 0.75,
        "oracle_source_gap_at_most_0.15": (
            oracle_source - soft_source
        ) <= 0.15,
        "temporal_beats_frame_by_0.05": (
            soft_source - frame_source
        ) >= 0.05,
        "unseen_temporal_beats_norm_by_0.05": min(
            unseen_advantages.values()
        ) >= 0.05,
        "soft_calibration_no_worse_than_hard": (
            soft_brier <= hard_brier + 1e-8
            and soft_ece <= hard_ece + 1e-8
        ),
        "degree1_is_receiver_local_by_construction": True,
        "frozen_student_hash_unchanged": bool(student_hash_unchanged),
    }
    return {
        "conditions": conditions,
        "observed": observed,
        "metric_gates_passed": bool(all(conditions.values())),
    }


def _save_model(
    model: nn.Module,
    path: Path,
    *,
    model_kind: str,
    training: dict[str, Any],
    config: dict[str, Any],
) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_kind": model_kind,
            "config": config,
            "training": training,
        },
        path,
    )


def main() -> None:
    args = _parse_args()
    test_paths = _parse_test_files(args.test_file)
    _validate_args(args, test_paths)
    _seed_everything(int(args.model_seed))
    device = _device(args.device)
    start_time = time.perf_counter()

    train = CleanCommunicationDataset(args.train_files)
    validation = CleanCommunicationDataset([args.validation_file])
    tests = {
        seed: CleanCommunicationDataset([path])
        for seed, path in sorted(test_paths.items())
    }
    assert_disjoint_episode_splits(
        train, validation, list(tests.values())
    )
    if not args.pilot:
        for seed, dataset in tests.items():
            if len(dataset) < 256:
                raise ValueError(
                    f"formal test seed {seed} has {len(dataset)} episodes; "
                    "at least 256 are required"
                )

    temporal_config = LocalAnomalyEvidenceDetectorConfig(
        message_dim=128,
        message_hidden_dim=64,
        receiver_context_dim=128,
        context_hidden_dim=32,
        hidden_dim=32,
        recurrent=True,
        use_receiver_context=True,
    )
    frame_config = LocalAnomalyEvidenceDetectorConfig(
        message_dim=128,
        message_hidden_dim=64,
        receiver_context_dim=128,
        context_hidden_dim=32,
        hidden_dim=32,
        recurrent=False,
        use_receiver_context=True,
    )
    norm_center, norm_scale = _training_norm_reference(
        train, batch_size=int(args.batch_size)
    )
    _seed_everything(int(args.model_seed))
    temporal = LocalAnomalyEvidenceDetector(temporal_config)
    _seed_everything(int(args.model_seed) + 1)
    frame = LocalAnomalyEvidenceDetector(frame_config)
    _seed_everything(int(args.model_seed) + 2)
    norm_probe = NormOnlyProbe(
        center=norm_center,
        scale=norm_scale,
    )

    temporal_training = _train_model(
        temporal,
        train,
        validation,
        args=args,
        device=device,
        seed_offset=0,
        model_name="temporal",
    )
    frame_training = _train_model(
        frame,
        train,
        validation,
        args=args,
        device=device,
        seed_offset=100000,
        model_name="frame_mlp",
    )
    norm_training = _train_model(
        norm_probe,
        train,
        validation,
        args=args,
        device=device,
        seed_offset=200000,
        model_name="norm_probe",
    )
    validation_logits, validation_targets = _collect_logits_and_targets(
        temporal,
        validation,
        args=args,
        device=device,
        split_name="validation",
    )
    temperature = fit_validation_temperature(
        validation_logits,
        validation_targets,
        split_name="validation",
    )
    threshold = _best_f1_threshold(
        validation_logits,
        validation_targets,
        temperature=temperature,
    )
    anomaly_prior = _training_anomaly_prior(
        train, batch_size=int(args.batch_size)
    )

    student_file_hash_before = _sha256_file(args.student_checkpoint)
    student, student_payload = _load_frozen_student(
        args.student_checkpoint, device=device
    )
    student_state_hash_before = _module_state_sha256(student)
    models: dict[str, nn.Module] = {
        "temporal": temporal,
        "frame_mlp": frame,
        "norm_probe": norm_probe,
    }

    seed_results: dict[str, dict[str, Any]] = {}
    for test_seed, dataset in tests.items():
        seed_result = {}
        for condition_name, condition in CONDITIONS.items():
            seed_result[condition_name] = _evaluate_seed_condition(
                dataset,
                test_seed=test_seed,
                condition_name=condition_name,
                condition=condition,
                models=models,
                student=student,
                anomaly_prior=anomaly_prior,
                temperature=temperature,
                threshold=threshold,
                args=args,
                device=device,
            )
            print(
                json.dumps(
                    {
                        "phase": "evaluate_pipeline",
                        "test_seed": int(test_seed),
                        "condition": condition_name,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        seed_results[str(test_seed)] = seed_result

    student_state_hash_after = _module_state_sha256(student)
    student_file_hash_after = _sha256_file(args.student_checkpoint)
    hash_unchanged = (
        student_state_hash_before == student_state_hash_after
        and student_file_hash_before == student_file_hash_after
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
        student_hash_unchanged=hash_unchanged,
        pilot=bool(args.pilot),
    )

    args.checkpoint_dir.mkdir(parents=True, exist_ok=False)
    _save_model(
        temporal,
        args.checkpoint_dir / "temporal_detector.pt",
        model_kind="temporal_detector",
        training=temporal_training,
        config=asdict(temporal_config),
    )
    _save_model(
        frame,
        args.checkpoint_dir / "frame_mlp_detector.pt",
        model_kind="frame_mlp_detector",
        training=frame_training,
        config=asdict(frame_config),
    )
    _save_model(
        norm_probe,
        args.checkpoint_dir / "norm_only_probe.pt",
        model_kind="norm_only_probe",
        training=norm_training,
        config={
            "input": "absolute_received_message_l2_norm_deviation_only",
            "center": norm_center,
            "scale": norm_scale,
        },
    )

    runtime_seconds = float(time.perf_counter() - start_time)
    result = {
        "stage": 4,
        "name": "learned_anomaly_evidence_to_frozen_student",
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
                str(seed): len(dataset)
                for seed, dataset in tests.items()
            },
            "split_episode_tokens_disjoint": True,
            "message_dim": 128,
            "receiver_context_dim": 128,
        },
        "training": {
            "detector_target": "C = N OR L",
            "source_labels_used_for_detector_optimization": False,
            "loss": "observed-edge BCE(C)",
            "parameters": {
                "epochs": int(args.epochs),
                "batch_size": int(args.batch_size),
                "learning_rate": float(args.learning_rate),
                "weight_decay": float(args.weight_decay),
                "gradient_clip": float(args.gradient_clip),
                "model_seed": int(args.model_seed),
                "device": str(device),
            },
            "temporal": temporal_training,
            "frame_mlp": frame_training,
            "norm_probe": norm_training,
            "anomaly_prior": anomaly_prior,
            "norm_probe_reference": {
                "center": norm_center,
                "scale": norm_scale,
                "fitted_from": "train observed C=0 received messages",
            },
            "validation_temperature": temperature,
            "validation_threshold": threshold,
        },
        "student": {
            "checkpoint": str(args.student_checkpoint),
            "checkpoint_sha256_before": student_file_hash_before,
            "checkpoint_sha256_after": student_file_hash_after,
            "state_sha256_before": student_state_hash_before,
            "state_sha256_after": student_state_hash_after,
            "hash_unchanged": hash_unchanged,
            "requires_grad": any(
                parameter.requires_grad for parameter in student.parameters()
            ),
            "config": student_payload["student_config"],
            "joint_finetuning": False,
        },
        "controls": list(METHODS),
        "conditions": {
            name: asdict(config) for name, config in CONDITIONS.items()
        },
        "seed_results": seed_results,
        "aggregate": aggregate,
        "acceptance": acceptance,
        "complexity": {
            "parameter_count": {
                "temporal_detector": sum(
                    parameter.numel() for parameter in temporal.parameters()
                ),
                "frame_mlp_detector": sum(
                    parameter.numel() for parameter in frame.parameters()
                ),
                "norm_only_probe": sum(
                    parameter.numel() for parameter in norm_probe.parameters()
                ),
            },
            "runtime_seconds": runtime_seconds,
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
