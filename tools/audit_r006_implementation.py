#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable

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
from tools.train_sampled_message_value import (
    _FrameValueHead,
    _metric_bundle,
    _sequence_predictions,
    build_advantage_and_target,
    spearman_correlation,
)


OUTPUT_ROOT = ROOT / "runs/structural_attribution/stage6_message_value/audit"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bounded R006 implementation audit.")
    parser.add_argument("--train-dataset", type=Path, required=True)
    parser.add_argument("--test-dataset", type=Path, required=True)
    parser.add_argument("--attention-dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=606)
    parser.add_argument("--overfit-steps", type=int, default=1500)
    parser.add_argument("--sequence-epochs", type=int, default=100)
    parser.add_argument("--hidden-dim", type=int, default=64)
    return parser.parse_args()


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {name: np.asarray(data[name]) for name in data.files}


def _target(data: dict[str, np.ndarray]) -> np.ndarray:
    episodes = np.arange(data["message"].shape[0])
    _, target, _ = build_advantage_and_target(
        data["gae_advantage"],
        data["log_prob_delta"],
        data["sample_valid"],
        episodes,
    )
    return target


class _OverfitHead(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, 512),
            nn.SiLU(),
            nn.Linear(512, 512),
            nn.SiLU(),
            nn.Linear(512, 1),
            nn.Tanh(),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.network(value)


def _overfit_control(
    data: dict[str, np.ndarray],
    target: np.ndarray,
    *,
    seed: int,
    steps: int,
    scale_target: bool,
    device: torch.device,
) -> dict[str, float]:
    valid_flat = np.flatnonzero(data["sample_valid"].reshape(-1) > 0.5)
    rng = np.random.RandomState(seed)
    selected = rng.choice(valid_flat, size=min(512, valid_flat.size), replace=False)
    message = data["message"].reshape(-1, data["message"].shape[-1])[selected]
    receiver = data["receiver_feature"].reshape(
        -1, data["receiver_feature"].shape[-1]
    )[selected]
    raw_target = target.reshape(-1)[selected].astype(np.float32)
    scale = 1.0
    if scale_target:
        scale = max(float(np.quantile(np.abs(raw_target), 0.99)), 1e-6)
    optimization_target = np.clip(raw_target / scale, -1.0, 1.0)
    features = torch.as_tensor(
        np.concatenate((message, receiver), axis=-1),
        device=device,
        dtype=torch.float32,
    )
    target_tensor = torch.as_tensor(
        optimization_target[:, None], device=device, dtype=torch.float32
    )
    model = _OverfitHead(features.size(-1)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(int(steps)):
        prediction = model(features)
        loss = torch.nn.functional.smooth_l1_loss(prediction, target_tensor)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        prediction = model(features).squeeze(-1).cpu().numpy()
    return {
        "sample_count": int(selected.size),
        "target_scale": scale,
        "target_abs_median": float(np.median(np.abs(raw_target))),
        "target_abs_p99": float(np.quantile(np.abs(raw_target), 0.99)),
        "spearman": spearman_correlation(raw_target, prediction),
        "final_loss": float(loss.detach()),
    }


def _sender_sequence_predictions(
    model: StochasticMessageValueHead,
    message: torch.Tensor,
    receiver: torch.Tensor,
    valid: torch.Tensor,
    sender_index: torch.Tensor,
    num_senders: int,
) -> torch.Tensor:
    episodes, time_count, receivers, _ = message.shape
    batch_size = episodes * receivers
    state_bank = torch.zeros(
        batch_size,
        num_senders,
        model.cfg.hidden_dim,
        device=message.device,
        dtype=message.dtype,
    )
    outputs = []
    for time_index in range(time_count):
        step_message = message[:, time_index].reshape(batch_size, 1, -1)
        step_receiver = receiver[:, time_index].reshape(batch_size, -1)
        step_valid = valid[:, time_index].reshape(batch_size, 1, 1)
        step_sender = sender_index[:, time_index].reshape(batch_size, 1)
        safe_sender = step_sender.clamp(0, num_senders - 1)
        gather_index = safe_sender.unsqueeze(-1).expand(-1, 1, model.cfg.hidden_dim)
        previous = state_bank.gather(1, gather_index)
        result = model(step_message, step_receiver, None, previous, step_valid)
        updated = result["next_state"] * step_valid + previous * (1.0 - step_valid)
        state_bank = state_bank.scatter(1, gather_index, updated)
        outputs.append(result["value"].reshape(episodes, receivers, 1))
    return torch.stack(outputs, dim=1)


def _fit_sequence_model(
    model: nn.Module,
    prediction_fn: Callable[..., torch.Tensor],
    train_inputs: tuple[torch.Tensor, ...],
    train_valid: torch.Tensor,
    train_target: torch.Tensor,
    validation_inputs: tuple[torch.Tensor, ...],
    validation_valid: torch.Tensor,
    validation_target: torch.Tensor,
    *,
    epochs: int,
) -> nn.Module:
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_state = None
    best_loss = float("inf")
    for _ in range(int(epochs)):
        model.train()
        prediction = prediction_fn(model, *train_inputs)
        loss = masked_message_value_loss(prediction, train_target, train_valid)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_prediction = prediction_fn(model, *validation_inputs)
            validation_loss = masked_message_value_loss(
                validation_prediction, validation_target, validation_valid
            )
        if float(validation_loss) < best_loss:
            best_loss = float(validation_loss)
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
    if best_state is None:
        raise RuntimeError("sequence audit did not produce a checkpoint")
    model.load_state_dict(best_state)
    return model


def _sequence_audit(
    train: dict[str, np.ndarray],
    test: dict[str, np.ndarray],
    train_target_raw: np.ndarray,
    test_target_raw: np.ndarray,
    *,
    hidden_dim: int,
    epochs: int,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    episode_count = train["message"].shape[0]
    train_count = max(1, int(0.8 * episode_count))
    train_ids = np.arange(train_count)
    validation_ids = np.arange(train_count, episode_count)
    valid_values = np.abs(train_target_raw[train_ids][train["sample_valid"][train_ids] > 0.5])
    target_scale = max(float(np.quantile(valid_values, 0.99)), 1e-6)

    def tensors(data: dict[str, np.ndarray], target: np.ndarray, ids: np.ndarray):
        message = torch.as_tensor(data["message"][ids], device=device, dtype=torch.float32)
        receiver = torch.as_tensor(
            data["receiver_feature"][ids], device=device, dtype=torch.float32
        )
        valid = torch.as_tensor(
            data["sample_valid"][ids], device=device, dtype=torch.float32
        )
        sender = torch.as_tensor(
            data["sender_index"][ids], device=device, dtype=torch.long
        )
        scaled = np.clip(target[ids] / target_scale, -1.0, 1.0)
        target_tensor = torch.as_tensor(scaled, device=device, dtype=torch.float32)
        return message, receiver, valid, sender, target_tensor

    train_tensors = tensors(train, train_target_raw, train_ids)
    validation_tensors = tensors(train, train_target_raw, validation_ids)
    test_ids = np.arange(test["message"].shape[0])
    test_tensors = tensors(test, test_target_raw, test_ids)
    message_dim = train["message"].shape[-1]
    receiver_dim = train["receiver_feature"].shape[-1]
    num_senders = int(
        max(train["sender_index"].max(), test["sender_index"].max()) + 1
    )

    def frame_fn(model: nn.Module, message: torch.Tensor, receiver: torch.Tensor, valid: torch.Tensor, _sender: torch.Tensor) -> torch.Tensor:
        return model(message, receiver) * valid

    def receiver_fn(model: StochasticMessageValueHead, message: torch.Tensor, receiver: torch.Tensor, valid: torch.Tensor, _sender: torch.Tensor) -> torch.Tensor:
        return _sequence_predictions(model, message, receiver, valid)

    def sender_fn(model: StochasticMessageValueHead, message: torch.Tensor, receiver: torch.Tensor, valid: torch.Tensor, sender: torch.Tensor) -> torch.Tensor:
        return _sender_sequence_predictions(
            model, message, receiver, valid, sender, num_senders
        )

    builders: list[tuple[str, nn.Module, Callable[..., torch.Tensor]]] = [
        (
            "frame",
            _FrameValueHead(message_dim, receiver_dim, hidden_dim).to(device),
            frame_fn,
        ),
        (
            "receiver_gru",
            StochasticMessageValueHead(
                StochasticMessageValueConfig(
                    message_dim=message_dim,
                    receiver_dim=receiver_dim,
                    hidden_dim=hidden_dim,
                    summary_dim=0,
                )
            ).to(device),
            receiver_fn,
        ),
        (
            "sender_aware_gru",
            StochasticMessageValueHead(
                StochasticMessageValueConfig(
                    message_dim=message_dim,
                    receiver_dim=receiver_dim,
                    hidden_dim=hidden_dim,
                    summary_dim=0,
                )
            ).to(device),
            sender_fn,
        ),
    ]
    results: dict[str, dict[str, float]] = {}
    for name, model, prediction_fn in builders:
        model = _fit_sequence_model(
            model,
            prediction_fn,
            train_tensors[:4],
            train_tensors[2],
            train_tensors[4],
            validation_tensors[:4],
            validation_tensors[2],
            validation_tensors[4],
            epochs=epochs,
        )
        model.eval()
        with torch.no_grad():
            prediction = prediction_fn(model, *test_tensors[:4]).cpu().numpy()
        results[name] = _metric_bundle(
            test_target_raw,
            prediction,
            test["sample_valid"],
        )
    results["target_scale"] = {"value": target_scale}
    return results


def attention_intervention_metrics(data: dict[str, np.ndarray]) -> dict[str, float]:
    if "selected_attention" not in data:
        raise ValueError("attention dataset does not contain selected_attention")
    valid = data["sample_valid"].reshape(-1) > 0.5
    attention = data["selected_attention"].reshape(-1)[valid]
    impact = np.abs(data["log_prob_delta"].reshape(-1)[valid])
    low = attention <= np.quantile(attention, 0.25)
    high = attention >= np.quantile(attention, 0.75)
    low_mean = float(impact[low].mean())
    high_mean = float(impact[high].mean())
    return {
        "sample_count": int(valid.sum()),
        "spearman_attention_vs_abs_delta": spearman_correlation(attention, impact),
        "low_attention_abs_delta_mean": low_mean,
        "high_attention_abs_delta_mean": high_mean,
        "high_to_low_ratio": high_mean / max(low_mean, 1e-12),
    }


def main() -> None:
    args = _parse_args()
    for name in ("train_dataset", "test_dataset"):
        value = getattr(args, name).expanduser().resolve()
        if not value.is_file():
            raise FileNotFoundError(value)
        setattr(args, name, value)
    output = args.output.expanduser().resolve()
    if OUTPUT_ROOT.resolve() not in output.parents:
        raise ValueError(f"--output must be under {OUTPUT_ROOT.resolve()}")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = _load(args.train_dataset)
    test = _load(args.test_dataset)
    train_target = _target(train)
    test_target = _target(test)
    payload = {
        "format": "vita_r006_bounded_implementation_audit_v1",
        "train_dataset": str(args.train_dataset),
        "test_dataset": str(args.test_dataset),
        "overfit_raw_target": _overfit_control(
            train,
            train_target,
            seed=args.seed,
            steps=args.overfit_steps,
            scale_target=False,
            device=device,
        ),
        "overfit_scaled_target": _overfit_control(
            train,
            train_target,
            seed=args.seed,
            steps=args.overfit_steps,
            scale_target=True,
            device=device,
        ),
        "cross_seed_sequence": _sequence_audit(
            train,
            test,
            train_target,
            test_target,
            hidden_dim=args.hidden_dim,
            epochs=args.sequence_epochs,
            device=device,
        ),
    }
    if args.attention_dataset is not None:
        attention_path = args.attention_dataset.expanduser().resolve()
        payload["attention_intervention"] = attention_intervention_metrics(
            _load(attention_path)
        )
        payload["attention_dataset"] = str(attention_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
