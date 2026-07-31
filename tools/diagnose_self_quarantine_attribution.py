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

from src.vita.components.clean_message_predictor import (
    CleanMessagePredictor,
    CleanMessagePredictorConfig,
)
from tools.diagnose_common_differential_attribution import (
    _condition,
    common_differential_scores,
)
from tools.diagnose_quarantined_predictor_attribution import (
    _MetricCollector,
    _load_predictor,
)
from tools.stage4_anomaly_evidence_data import (
    AttackedMessageBatch,
    CleanCommunicationDataset,
    DenseCleanBatch,
    generate_shared_attack_batch,
)


OUTPUT_ROOT = (
    ROOT / "runs/structural_attribution/stage7_common_differential"
).resolve()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "F3a diagnostic for label-free residual-threshold history "
            "quarantine and current common-differential attribution."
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
    parser.add_argument("--protocol-seed", type=int, default=16001)
    parser.add_argument(
        "--local-clean-quantile", type=float, default=0.99
    )
    parser.add_argument(
        "--node-clean-quantile", type=float, default=0.85
    )
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cpu"
    )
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
        raise ValueError("formal F3a requires test seeds 1, 2, and 3")
    return result


def _validate_args(args: argparse.Namespace) -> None:
    args.validation_file = args.validation_file.expanduser().resolve()
    args.predictor_checkpoint = (
        args.predictor_checkpoint.expanduser().resolve()
    )
    args.output = args.output.expanduser().resolve()
    for path in (args.validation_file, args.predictor_checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)
    if int(args.batch_size) <= 0:
        raise ValueError("--batch-size must be positive")
    for name in ("local_clean_quantile", "node_clean_quantile"):
        value = float(getattr(args, name))
        if not 0.0 < value < 1.0:
            raise ValueError(f"--{name.replace('_', '-')} must be in (0, 1)")
    if OUTPUT_ROOT not in args.output.parents:
        raise ValueError(f"--output must be under {OUTPUT_ROOT}")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)


def _expand_context(
    predictor: CleanMessagePredictor,
    context: torch.Tensor,
    message: torch.Tensor,
) -> torch.Tensor:
    expanded = predictor._expand_context(context, message)
    return predictor.context_encoder(expanded)


def adaptive_predict(
    predictor: CleanMessagePredictor,
    message: torch.Tensor,
    receiver_context: torch.Tensor,
    valid_edge_mask: torch.Tensor,
    drop_mask: torch.Tensor,
    *,
    residual_threshold: float,
) -> dict[str, torch.Tensor]:
    """Run the frozen predictor with label-free residual-gated state updates."""

    message = torch.nan_to_num(message.float())
    valid = torch.nan_to_num(valid_edge_mask.float()).clamp(0.0, 1.0)
    dropped = torch.nan_to_num(drop_mask.float()).clamp(0.0, 1.0) * valid
    observed = valid * (1.0 - dropped)
    context_feature = _expand_context(
        predictor, receiver_context, message
    )
    batch, time, sender, receiver, _ = message.shape
    hidden = message.new_zeros(
        batch, sender, receiver, predictor.cfg.hidden_dim
    )
    last_message = message.new_zeros(
        batch, sender, receiver, predictor.cfg.message_dim
    )
    history_available = message.new_zeros(
        batch, sender, receiver
    )
    pair_count = batch * sender * receiver
    predictions = []
    prediction_masks = []
    update_masks = []
    residual_scores = []
    hidden_states = []
    for time_index in range(time):
        context_t = context_feature[:, time_index]
        prediction_feature = torch.cat((hidden, context_t), dim=-1)
        delta = predictor.delta_head(prediction_feature)
        cold_start = predictor.cold_start_head(context_t)
        prediction = torch.where(
            (history_available > 0.5).unsqueeze(-1),
            last_message + delta,
            cold_start,
        )
        observed_t = observed[:, time_index]
        available_t = observed_t * history_available
        residual_norm = torch.linalg.vector_norm(
            message[:, time_index] - prediction, dim=-1
        )
        # Cold-start samples must initialize state; afterwards only residuals
        # calibrated as clean may update the trusted predictor history.
        update_t = observed_t * torch.where(
            history_available > 0.5,
            (residual_norm <= float(residual_threshold)).float(),
            torch.ones_like(history_available),
        )
        update_feature = torch.cat(
            (
                predictor.message_encoder(message[:, time_index]),
                context_t,
            ),
            dim=-1,
        )
        candidate = predictor.temporal_encoder(
            update_feature.reshape(pair_count, -1),
            hidden.reshape(pair_count, predictor.cfg.hidden_dim),
        ).reshape_as(hidden)
        hidden = torch.where(
            (update_t > 0.5).unsqueeze(-1), candidate, hidden
        )
        last_message = torch.where(
            (update_t > 0.5).unsqueeze(-1),
            message[:, time_index],
            last_message,
        )
        history_available = torch.maximum(history_available, update_t)
        predictions.append(prediction)
        prediction_masks.append(available_t)
        update_masks.append(update_t)
        residual_scores.append(residual_norm)
        hidden_states.append(hidden)
    return {
        "predicted_message": torch.stack(predictions, dim=1),
        "prediction_available_mask": torch.stack(
            prediction_masks, dim=1
        ),
        "history_update_mask": torch.stack(update_masks, dim=1),
        "residual_score": torch.stack(residual_scores, dim=1),
        "hidden_states": torch.stack(hidden_states, dim=1),
    }


def _clean_predictor_scores(
    predictor: CleanMessagePredictor,
    clean: DenseCleanBatch,
    *,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    message = torch.from_numpy(clean.clean_message).to(device)
    context = torch.from_numpy(clean.receiver_context).to(device)
    valid = torch.from_numpy(
        clean.valid_edge_mask.astype(np.float32)
    ).to(device)
    drop = torch.zeros_like(valid)
    with torch.no_grad():
        output = predictor(message, context, valid, drop)
    prediction = output["predicted_message"].cpu().numpy()
    available = output["prediction_available_mask"].cpu().numpy() > 0.5
    score = np.linalg.norm(clean.clean_message - prediction, axis=-1)
    return score, available


def calibrate_local_threshold(
    predictor: CleanMessagePredictor,
    validation: CleanCommunicationDataset,
    *,
    batch_size: int,
    quantile: float,
    device: torch.device,
) -> float:
    scores = []
    for start in range(0, len(validation), batch_size):
        indices = range(start, min(start + batch_size, len(validation)))
        clean = validation.batch(indices)
        score, available = _clean_predictor_scores(
            predictor, clean, device=device
        )
        scores.append(score[available])
    return float(np.quantile(np.concatenate(scores), quantile))


def _adaptive_scores(
    predictor: CleanMessagePredictor,
    attacked: AttackedMessageBatch,
    *,
    residual_threshold: float,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    message = torch.from_numpy(attacked.received_message).to(device)
    context = torch.from_numpy(attacked.receiver_context).to(device)
    valid = torch.from_numpy(
        attacked.valid_edge_mask.astype(np.float32)
    ).to(device)
    drop = torch.from_numpy(attacked.drop_mask.astype(np.float32)).to(device)
    with torch.no_grad():
        output = adaptive_predict(
            predictor,
            message,
            context,
            valid,
            drop,
            residual_threshold=residual_threshold,
        )
    prediction = output["predicted_message"].cpu().numpy()
    available = output["prediction_available_mask"].cpu().numpy() > 0.5
    update = output["history_update_mask"].cpu().numpy() > 0.5
    residual = attacked.received_message - prediction
    return (
        common_differential_scores(residual, available),
        available,
        update,
    )


def calibrate_node_threshold(
    predictor: CleanMessagePredictor,
    validation: CleanCommunicationDataset,
    *,
    batch_size: int,
    residual_threshold: float,
    quantile: float,
    device: torch.device,
) -> float:
    scores = []
    for start in range(0, len(validation), batch_size):
        indices = range(start, min(start + batch_size, len(validation)))
        clean = validation.batch(indices)
        clean_batch = AttackedMessageBatch(
            received_message=clean.clean_message,
            receiver_context=clean.receiver_context,
            valid_edge_mask=clean.valid_edge_mask,
            observed_edge_mask=clean.valid_edge_mask,
            drop_mask=np.zeros_like(clean.valid_edge_mask),
            anomaly_label=np.zeros_like(clean.valid_edge_mask),
            node_attack_mask=np.zeros(
                clean.valid_edge_mask.shape[:-1], dtype=bool
            ),
            link_attack_mask=np.zeros_like(clean.valid_edge_mask),
            out_degree=clean.valid_edge_mask.sum(axis=3).astype(np.int16),
            episode_length=clean.episode_length,
            episode_token=clean.episode_token,
            node_onset_index=np.full(
                clean.valid_edge_mask.shape[:1]
                + clean.valid_edge_mask.shape[2:3],
                -1,
                dtype=np.int32,
            ),
        )
        current, available, _update = _adaptive_scores(
            predictor,
            clean_batch,
            residual_threshold=residual_threshold,
            device=device,
        )
        sender_valid = available.any(axis=3)
        scores.append(current["common_score"][sender_valid])
    return float(np.quantile(np.concatenate(scores), quantile))


def _detection_delays(
    attacked: AttackedMessageBatch,
    node_score: np.ndarray,
    sender_valid: np.ndarray,
    *,
    threshold: float,
) -> list[int]:
    delays = []
    for batch_index in range(node_score.shape[0]):
        for sender_index in range(node_score.shape[2]):
            onset = int(
                attacked.node_onset_index[batch_index, sender_index]
            )
            if onset < 0:
                continue
            episode_length = int(attacked.episode_length[batch_index])
            candidates = np.flatnonzero(
                (np.arange(node_score.shape[1]) >= onset)
                & (np.arange(node_score.shape[1]) < episode_length)
                & sender_valid[batch_index, :, sender_index]
                & (
                    node_score[batch_index, :, sender_index]
                    > float(threshold)
                )
            )
            if candidates.size:
                delays.append(int(candidates[0] - onset))
            else:
                delays.append(max(episode_length - onset, 0))
    return delays


def _dataset_metrics(
    dataset: CleanCommunicationDataset,
    predictor: CleanMessagePredictor,
    *,
    batch_size: int,
    protocol_seed: int,
    residual_threshold: float,
    node_threshold: float,
    device: torch.device,
) -> dict[str, float | int]:
    collector = _MetricCollector()
    clean_node_count = 0
    false_isolation_count = 0
    clean_edge_count = 0
    clean_edge_update_count = 0
    attack_edge_count = 0
    attack_edge_update_count = 0
    delays: list[int] = []
    for start in range(0, len(dataset), batch_size):
        indices = range(start, min(start + batch_size, len(dataset)))
        clean = dataset.batch(indices)
        attacked = generate_shared_attack_batch(
            clean, _condition(), protocol_seed=protocol_seed
        )
        scores, available, update = _adaptive_scores(
            predictor,
            attacked,
            residual_threshold=residual_threshold,
            device=device,
        )
        collector.add(
            attacked, scores=scores, evidence_mask=available
        )
        sender_valid = available.any(axis=3)
        clean_node = sender_valid & (~attacked.node_attack_mask)
        clean_node_count += int(clean_node.sum())
        false_isolation_count += int(
            (
                clean_node
                & (scores["common_score"] > float(node_threshold))
            ).sum()
        )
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
                threshold=node_threshold,
            )
        )
    result = collector.result()
    result.update(
        {
            "normal_node_false_isolation_rate": float(
                false_isolation_count / max(clean_node_count, 1)
            ),
            "clean_history_update_rate": float(
                clean_edge_update_count / max(clean_edge_count, 1)
            ),
            "attacked_history_update_rate": float(
                attack_edge_update_count / max(attack_edge_count, 1)
            ),
            "mean_node_detection_delay": float(
                np.mean(delays) if delays else float("nan")
            ),
            "node_attack_instances": int(len(delays)),
        }
    )
    return result


def _mean_metric(
    per_seed: dict[int, dict[str, float | int]],
    metric: str,
) -> float:
    return float(
        np.mean([float(per_seed[seed][metric]) for seed in sorted(per_seed)])
    )


def main() -> None:
    args = _parse_args()
    tests = _parse_test_files(args.test_file)
    _validate_args(args)
    device = torch.device(args.device)
    predictor, checkpoint = _load_predictor(
        args.predictor_checkpoint, device
    )
    validation = CleanCommunicationDataset([args.validation_file])
    residual_threshold = calibrate_local_threshold(
        predictor,
        validation,
        batch_size=int(args.batch_size),
        quantile=float(args.local_clean_quantile),
        device=device,
    )
    node_threshold = calibrate_node_threshold(
        predictor,
        validation,
        batch_size=int(args.batch_size),
        residual_threshold=residual_threshold,
        quantile=float(args.node_clean_quantile),
        device=device,
    )
    calibration = {
        "local_residual_threshold": residual_threshold,
        "node_score_threshold": node_threshold,
        "local_clean_quantile": float(args.local_clean_quantile),
        "node_clean_quantile": float(args.node_clean_quantile),
    }
    print(json.dumps({"calibration": calibration}), flush=True)
    per_seed: dict[int, dict[str, float | int]] = {}
    for seed, path in sorted(tests.items()):
        metrics = _dataset_metrics(
            CleanCommunicationDataset([path]),
            predictor,
            batch_size=int(args.batch_size),
            protocol_seed=int(args.protocol_seed) + seed,
            residual_threshold=residual_threshold,
            node_threshold=node_threshold,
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
        "clean_history_update_rate",
        "attacked_history_update_rate",
        "mean_node_detection_delay",
    )
    three_seed_mean = {
        name: _mean_metric(per_seed, name) for name in metric_names
    }
    decision = {
        "f3a_pass": bool(
            min(
                three_seed_mean["anomaly_auroc"],
                three_seed_mean["node_auroc"],
                three_seed_mean["clean_node_link_auroc"],
                three_seed_mean["single_source_auroc"],
            )
            >= 0.75
            and three_seed_mean[
                "normal_node_false_isolation_rate"
            ]
            <= 0.15
            and three_seed_mean["mean_node_detection_delay"] <= 3.0
        ),
        "three_seed_mean": three_seed_mean,
    }
    payload = {
        "format": "vita_cdsta_f3a_v1",
        "condition": asdict(_condition()),
        "predictor_checkpoint": str(args.predictor_checkpoint),
        "predictor_checkpoint_kind": checkpoint.get("kind"),
        "calibration": calibration,
        "protocol_seed": int(args.protocol_seed),
        "per_seed": per_seed,
        "decision": decision,
    }
    args.output.write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(
        json.dumps({"output": str(args.output), "decision": decision}),
        flush=True,
    )
    if not decision["f3a_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
