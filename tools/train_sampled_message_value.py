#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import set_seed
from src.vita.components.stochastic_message_value import (
    StochasticMessageValueConfig,
    StochasticMessageValueHead,
    masked_message_value_loss,
)


OUTPUT_ROOT = ROOT / "runs/structural_attribution/stage6_message_value"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate the R006 value head.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=25)
    return parser.parse_args()


def _rankdata(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    return ranks


def spearman_correlation(target: np.ndarray, prediction: np.ndarray) -> float:
    target_rank = _rankdata(target)
    prediction_rank = _rankdata(prediction)
    if target_rank.size < 2:
        return float("nan")
    target_std = float(target_rank.std())
    prediction_std = float(prediction_rank.std())
    if target_std <= 1e-12 or prediction_std <= 1e-12:
        return 0.0
    return float(np.corrcoef(target_rank, prediction_rank)[0, 1])


def binary_auroc(label: np.ndarray, score: np.ndarray) -> float:
    label = np.asarray(label, dtype=bool).reshape(-1)
    score = np.asarray(score, dtype=np.float64).reshape(-1)
    positives = int(label.sum())
    negatives = int((~label).sum())
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = _rankdata(score)
    rank_sum = float(ranks[label].sum())
    return (rank_sum - positives * (positives + 1) / 2.0) / (
        positives * negatives
    )


def build_advantage_and_target(
    raw_advantage: np.ndarray,
    log_prob_delta: np.ndarray,
    valid: np.ndarray,
    train_episode_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    train_valid = valid[train_episode_indices] > 0.5
    advantage = raw_advantage.astype(np.float32).copy()
    train_advantage = advantage[train_episode_indices][train_valid]
    mean = float(train_advantage.mean()) if train_advantage.size else 0.0
    scale = float(train_advantage.std()) if train_advantage.size else 1.0
    scale = max(scale, 1e-6)
    advantage = (advantage - mean) / scale
    target = np.clip(advantage * log_prob_delta, -1.0, 1.0)
    target *= valid
    stats = {
        "train_advantage_mean": mean,
        "train_advantage_scale": scale,
    }
    return advantage, target.astype(np.float32), stats


class _FrameValueHead(nn.Module):
    def __init__(self, message_dim: int, receiver_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(message_dim + receiver_dim),
            nn.Linear(message_dim + receiver_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
            nn.Tanh(),
        )

    def forward(self, message: torch.Tensor, receiver: torch.Tensor) -> torch.Tensor:
        return self.network(torch.cat((message, receiver), dim=-1))


def _split_episodes(count: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if count < 5:
        raise ValueError("R006 training requires at least five complete episodes")
    indices = np.random.RandomState(seed).permutation(count)
    train_end = max(3, int(math.floor(0.6 * count)))
    validation_end = max(train_end + 1, int(math.floor(0.8 * count)))
    validation_end = min(validation_end, count - 1)
    return indices[:train_end], indices[train_end:validation_end], indices[validation_end:]


def _sequence_predictions(
    model: StochasticMessageValueHead,
    message: torch.Tensor,
    receiver: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    episode_count, time_count, receiver_count, _ = message.shape
    batch_size = episode_count * receiver_count
    state = model.initial_state(
        batch_size,
        1,
        device=message.device,
        dtype=message.dtype,
    )
    outputs = []
    for time_index in range(time_count):
        step_message = message[:, time_index].reshape(batch_size, 1, -1)
        step_receiver = receiver[:, time_index].reshape(batch_size, -1)
        step_valid = valid[:, time_index].reshape(batch_size, 1, 1)
        result = model(step_message, step_receiver, None, state, step_valid)
        state = result["next_state"]
        outputs.append(result["value"].reshape(episode_count, receiver_count, 1))
    return torch.stack(outputs, dim=1)


def _metric_bundle(
    target: np.ndarray,
    prediction: np.ndarray,
    valid: np.ndarray,
) -> dict[str, float]:
    mask = valid.reshape(-1) > 0.5
    y = target.reshape(-1)[mask]
    pred = prediction.reshape(-1)[mask]
    nonzero = np.abs(y) > 1e-6
    if int(nonzero.sum()) >= 2:
        sign_auroc = binary_auroc(y[nonzero] < 0.0, -pred[nonzero])
    else:
        sign_auroc = float("nan")
    return {
        "sample_count": int(mask.sum()),
        "nonzero_target_count": int(nonzero.sum()),
        "spearman": spearman_correlation(y, pred),
        "harmful_sign_auroc": sign_auroc,
        "target_mean": float(y.mean()) if y.size else float("nan"),
        "prediction_mean": float(pred.mean()) if pred.size else float("nan"),
    }


def _train_model(
    model: nn.Module,
    prediction_fn: Any,
    optimizer: torch.optim.Optimizer,
    train_data: tuple[torch.Tensor, ...],
    validation_data: tuple[torch.Tensor, ...],
    *,
    epochs: int,
    patience: int,
) -> tuple[nn.Module, dict[str, float]]:
    best_state = None
    best_validation = float("inf")
    stale = 0
    final_epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        prediction = prediction_fn(model, *train_data[:-1])
        loss = masked_message_value_loss(prediction, train_data[-1], train_data[-2])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            validation_prediction = prediction_fn(model, *validation_data[:-1])
            validation_loss = masked_message_value_loss(
                validation_prediction,
                validation_data[-1],
                validation_data[-2],
            )
        value = float(validation_loss)
        final_epoch = epoch
        if value < best_validation - 1e-7:
            best_validation = value
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError("value training did not produce a finite checkpoint")
    model.load_state_dict(best_state)
    return model, {"best_validation_loss": best_validation, "epochs": final_epoch}


def main() -> None:
    args = _parse_args()
    args.dataset = args.dataset.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if not args.dataset.is_file():
        raise FileNotFoundError(args.dataset)
    if OUTPUT_ROOT.resolve() not in args.output.parents:
        raise ValueError(f"--output must be under {OUTPUT_ROOT.resolve()}")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(args.dataset) as data:
        arrays = {name: np.asarray(data[name]) for name in data.files}
    train_idx, validation_idx, test_idx = _split_episodes(
        arrays["message"].shape[0], args.seed
    )
    _, target, target_stats = build_advantage_and_target(
        arrays["gae_advantage"],
        arrays["log_prob_delta"],
        arrays["sample_valid"],
        train_idx,
    )

    message = torch.as_tensor(arrays["message"], device=device, dtype=torch.float32)
    receiver = torch.as_tensor(
        arrays["receiver_feature"], device=device, dtype=torch.float32
    )
    valid = torch.as_tensor(arrays["sample_valid"], device=device, dtype=torch.float32)
    target_tensor = torch.as_tensor(target, device=device, dtype=torch.float32)

    def subset(indices: np.ndarray) -> tuple[torch.Tensor, ...]:
        index = torch.as_tensor(indices, device=device, dtype=torch.long)
        return message[index], receiver[index], valid[index], target_tensor[index]

    train_data = subset(train_idx)
    validation_data = subset(validation_idx)
    test_data = subset(test_idx)

    frame = _FrameValueHead(
        message.size(-1), receiver.size(-1), args.hidden_dim
    ).to(device)

    def frame_prediction(
        model: _FrameValueHead,
        current_message: torch.Tensor,
        current_receiver: torch.Tensor,
        _valid: torch.Tensor,
    ) -> torch.Tensor:
        return model(current_message, current_receiver) * _valid

    frame, frame_train = _train_model(
        frame,
        frame_prediction,
        torch.optim.Adam(frame.parameters(), lr=args.learning_rate),
        train_data,
        validation_data,
        epochs=args.epochs,
        patience=args.patience,
    )
    recurrent = StochasticMessageValueHead(
        StochasticMessageValueConfig(
            message_dim=message.size(-1),
            receiver_dim=receiver.size(-1),
            hidden_dim=args.hidden_dim,
            summary_dim=0,
        )
    ).to(device)
    recurrent, recurrent_train = _train_model(
        recurrent,
        _sequence_predictions,
        torch.optim.Adam(recurrent.parameters(), lr=args.learning_rate),
        train_data,
        validation_data,
        epochs=args.epochs,
        patience=args.patience,
    )

    frame.eval()
    recurrent.eval()
    with torch.no_grad():
        frame_test = frame_prediction(frame, *test_data[:-1]).cpu().numpy()
        recurrent_test = _sequence_predictions(
            recurrent, *test_data[:-1]
        ).cpu().numpy()
    test_target = target[test_idx]
    test_valid = arrays["sample_valid"][test_idx]
    old_utility = arrays["old_utility"][test_idx]
    time_index = np.broadcast_to(
        np.arange(test_target.shape[1], dtype=np.float32)[None, :, None, None],
        test_target.shape,
    )
    time_index = time_index / max(float(test_target.shape[1] - 1), 1.0)
    constant = np.zeros_like(test_target)

    metrics = {
        "pure_ppo": _metric_bundle(test_target, constant, test_valid),
        "canonical_old_utility": _metric_bundle(
            test_target, old_utility, test_valid
        ),
        "time_only": _metric_bundle(test_target, time_index, test_valid),
        "frame_value": _metric_bundle(test_target, frame_test, test_valid),
        "recurrent_value": _metric_bundle(
            test_target, recurrent_test, test_valid
        ),
    }
    learned = metrics["recurrent_value"]
    passed = bool(
        learned["spearman"] >= 0.25
        and learned["harmful_sign_auroc"] >= 0.65
        and learned["spearman"] > metrics["time_only"]["spearman"]
    )
    payload = {
        "format": "vita_r006_message_value_result_v1",
        "dataset": str(args.dataset),
        "seed": args.seed,
        "split": {
            "train": train_idx.tolist(),
            "validation": validation_idx.tolist(),
            "test": test_idx.tolist(),
        },
        "target_stats": target_stats,
        "frame_training": frame_train,
        "recurrent_training": recurrent_train,
        "metrics": metrics,
        "single_seed_gate_passed": passed,
        "gate_thresholds": {
            "spearman": 0.25,
            "harmful_sign_auroc": 0.65,
            "must_beat_time_only_spearman": True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    checkpoint_path = args.output.with_suffix(".pt")
    torch.save(
        {
            "config": recurrent.cfg,
            "state_dict": recurrent.state_dict(),
            "target_stats": target_stats,
        },
        checkpoint_path,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
