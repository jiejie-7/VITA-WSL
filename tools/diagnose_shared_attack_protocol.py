#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.vita.components.shared_message_attack import (
    apply_norm_bounded_attack,
    sample_unit_directions_numpy,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose single-frame source shortcuts in shared node-link attacks."
    )
    parser.add_argument("--samples", type=int, default=6000, help="Number of paired clean messages.")
    parser.add_argument("--message-dim", type=int, default=128)
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--probe-seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--data-seed", type=int, default=20260728)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def _paired_attacks(
    *, samples: int, message_dim: int, epsilon: float, seed: int
) -> dict[str, np.ndarray]:
    rng = np.random.RandomState(seed)
    clean = rng.normal(size=(samples, message_dim)).astype(np.float32)
    scale = rng.lognormal(mean=0.0, sigma=0.35, size=(samples, 1)).astype(np.float32)
    clean *= scale
    node_direction = sample_unit_directions_numpy(rng, clean.shape)
    link_direction = sample_unit_directions_numpy(rng, clean.shape)

    clean_t = torch.from_numpy(clean)
    mask_t = torch.ones(samples, 1)
    node_attacked, node_delta = apply_norm_bounded_attack(
        clean_t, mask_t, torch.from_numpy(node_direction), epsilon
    )
    link_attacked, link_delta = apply_norm_bounded_attack(
        clean_t, mask_t, torch.from_numpy(link_direction), epsilon
    )
    return {
        "clean": clean,
        "node_attacked": node_attacked.numpy(),
        "link_attacked": link_attacked.numpy(),
        "node_delta": node_delta.numpy(),
        "link_delta": link_delta.numpy(),
    }


def _split_paired(
    node_x: np.ndarray,
    link_x: np.ndarray,
    *,
    seed: int,
    train_fraction: float = 0.7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    base_indices = rng.permutation(node_x.shape[0])
    train_count = int(round(float(node_x.shape[0]) * train_fraction))
    train_idx = base_indices[:train_count]
    test_idx = base_indices[train_count:]

    def build(indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.concatenate([node_x[indices], link_x[indices]], axis=0)
        y = np.concatenate(
            [np.zeros(indices.size, dtype=np.float32), np.ones(indices.size, dtype=np.float32)]
        )
        order = rng.permutation(x.shape[0])
        return x[order], y[order]

    x_train, y_train = build(train_idx)
    x_test, y_test = build(test_idx)
    return x_train, y_train, x_test, y_test


def _binary_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    positives = y_true == 1
    negatives = y_true == 0
    n_pos = int(positives.sum())
    n_neg = int(negatives.sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC requires both classes")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, scores.size + 1, dtype=np.float64)
    sorted_scores = scores[order]
    start = 0
    while start < sorted_scores.size:
        end = start + 1
        while end < sorted_scores.size and sorted_scores[end] == sorted_scores[start]:
            end += 1
        if end - start > 1:
            ranks[order[start:end]] = 0.5 * (start + 1 + end)
        start = end
    rank_sum = float(ranks[positives].sum())
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def _fit_logistic_probe(
    node_x: np.ndarray,
    link_x: np.ndarray,
    *,
    seed: int,
    epochs: int,
    lr: float,
) -> dict[str, float]:
    x_train, y_train, x_test, y_test = _split_paired(node_x, link_x, seed=seed)
    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True)
    x_train = (x_train - mean) / np.maximum(std, 1e-6)
    x_test = (x_test - mean) / np.maximum(std, 1e-6)

    torch.manual_seed(seed)
    model = torch.nn.Linear(x_train.shape[1], 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_x = torch.from_numpy(x_train)
    train_y = torch.from_numpy(y_train).unsqueeze(-1)
    for _ in range(epochs):
        logits = model(train_x)
        loss = F.binary_cross_entropy_with_logits(logits, train_y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        scores = torch.sigmoid(model(torch.from_numpy(x_test))).squeeze(-1).numpy()
    predictions = (scores >= 0.5).astype(np.int64)
    return {
        "seed": int(seed),
        "auroc": float(_binary_auroc(y_test, scores)),
        "accuracy": float((predictions == y_test.astype(np.int64)).mean()),
    }


def _summary(rows: list[dict[str, float]]) -> dict[str, float]:
    return {
        "auroc_mean": float(np.mean([row["auroc"] for row in rows])),
        "auroc_std": float(np.std([row["auroc"] for row in rows])),
        "accuracy_mean": float(np.mean([row["accuracy"] for row in rows])),
        "accuracy_std": float(np.std([row["accuracy"] for row in rows])),
    }


def _norm_stats(delta: np.ndarray) -> dict[str, float]:
    norm = np.linalg.norm(delta, axis=-1)
    return {
        "mean": float(norm.mean()),
        "std": float(norm.std()),
        "p10": float(np.quantile(norm, 0.10)),
        "p50": float(np.quantile(norm, 0.50)),
        "p90": float(np.quantile(norm, 0.90)),
    }


def main() -> None:
    args = _parse_args()
    if args.samples < 100:
        raise ValueError("--samples must be at least 100")
    if args.message_dim <= 0:
        raise ValueError("--message-dim must be positive")
    torch.set_num_threads(1)
    paired = _paired_attacks(
        samples=args.samples,
        message_dim=args.message_dim,
        epsilon=args.epsilon,
        seed=args.data_seed,
    )

    probe_inputs = {
        "attacked_message": (paired["node_attacked"], paired["link_attacked"]),
        "attack_residual": (paired["node_delta"], paired["link_delta"]),
    }
    probes = {}
    for name, (node_x, link_x) in probe_inputs.items():
        rows = [
            _fit_logistic_probe(
                node_x,
                link_x,
                seed=seed,
                epochs=args.epochs,
                lr=args.lr,
            )
            for seed in args.probe_seeds
        ]
        probes[name] = {"seeds": rows, "summary": _summary(rows)}

    node_norm = _norm_stats(paired["node_delta"])
    link_norm = _norm_stats(paired["link_delta"])
    max_auroc_deviation = max(
        abs(probe["summary"]["auroc_mean"] - 0.5) for probe in probes.values()
    )
    norm_mean_relative_gap = abs(node_norm["mean"] - link_norm["mean"]) / max(
        node_norm["mean"], link_norm["mean"], 1e-8
    )
    accepted = bool(max_auroc_deviation <= 0.05 and norm_mean_relative_gap <= 0.01)
    result = {
        "protocol": "shared_operator_v1",
        "operator": "norm_bounded_random",
        "samples": int(args.samples),
        "message_dim": int(args.message_dim),
        "epsilon": float(args.epsilon),
        "probe_seeds": [int(seed) for seed in args.probe_seeds],
        "probes": probes,
        "perturbation_l2": {
            "node_only": node_norm,
            "link_only": link_norm,
            "mean_relative_gap": float(norm_mean_relative_gap),
        },
        "acceptance": {
            "auroc_interval": [0.45, 0.55],
            "max_mean_auroc_deviation": float(max_auroc_deviation),
            "passed": accepted,
        },
    }
    encoded = json.dumps(result, indent=2, sort_keys=True)
    print(encoded)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    if not accepted:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
