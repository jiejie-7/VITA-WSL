#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.vita.components.trust_conditioned_message_recovery import (
    TrustConditionedMessageRecovery,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _estimate_macs(batch: int, neighbors: int, dim: int) -> int:
    hidden = max(dim, 64)
    context = batch * dim * dim
    per_edge = (3 * dim + 3) * hidden + hidden * hidden + hidden * dim + hidden
    return context + batch * neighbors * per_edge


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark VITA message recovery inference cost.")
    parser.add_argument("--batch", type=int, default=80)
    parser.add_argument("--neighbors", type=int, default=5)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if min(args.batch, args.neighbors, args.dim, args.warmup, args.iterations) <= 0:
        raise ValueError("All numeric benchmark arguments must be positive.")

    device = torch.device(args.device)
    torch.manual_seed(0)
    module = TrustConditionedMessageRecovery(
        args.dim,
        args.dim,
        enable=True,
        mode="learned",
    ).to(device).eval()
    shape = (args.batch, args.neighbors, args.dim)
    edge_shape = (args.batch, args.neighbors, 1)
    clean = torch.randn(shape, device=device)
    received = clean + 0.2 * torch.randn(shape, device=device)
    sender_mask = torch.ones(edge_shape, device=device)
    received_mask = (torch.rand(edge_shape, device=device) > 0.1).float()
    node_prob = 0.05 * torch.rand(edge_shape, device=device)
    edge_prob = torch.rand(edge_shape, device=device)
    edge_targets = (torch.rand(edge_shape, device=device) < 0.2).float()
    node_targets = (torch.rand(edge_shape, device=device) < 0.2).float()
    drop_targets = (1.0 - received_mask) * sender_mask

    kwargs = {
        "trust_strength": 1.0,
        "clean_messages": clean,
        "node_attack_targets": node_targets,
        "edge_attack_targets": edge_targets,
        "drop_targets": drop_targets,
        "training": False,
    }
    modes = [
        "off",
        "context",
        "consensus",
        "learned",
        "oracle_drop",
        "oracle_perturb",
        "oracle_all",
    ]
    results = {}
    with torch.inference_mode():
        for mode in modes:
            module.set_mode(mode)
            for _ in range(args.warmup):
                module(
                    received,
                    torch.randn(args.batch, args.dim, device=device),
                    node_prob,
                    edge_prob,
                    sender_mask,
                    received_mask,
                    **kwargs,
                )
            _sync(device)
            samples = []
            receiver_context = torch.randn(args.batch, args.dim, device=device)
            for _ in range(args.iterations):
                start = time.perf_counter()
                module(
                    received,
                    receiver_context,
                    node_prob,
                    edge_prob,
                    sender_mask,
                    received_mask,
                    **kwargs,
                )
                _sync(device)
                samples.append((time.perf_counter() - start) * 1000.0)
            ordered = sorted(samples)
            results[mode] = {
                "mean_ms": statistics.mean(samples),
                "median_ms": statistics.median(samples),
                "p95_ms": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
            }

    payload = {
        "device": str(device),
        "batch": args.batch,
        "neighbors": args.neighbors,
        "message_dim": args.dim,
        "parameters": sum(parameter.numel() for parameter in module.parameters()),
        "estimated_learned_macs": _estimate_macs(args.batch, args.neighbors, args.dim),
        "results": results,
    }
    off_ms = results["off"]["median_ms"]
    learned_ms = results["learned"]["median_ms"]
    payload["learned_incremental_ms"] = learned_ms - off_ms
    payload["learned_overhead_ratio_vs_off"] = (
        (learned_ms - off_ms) / off_ms if off_ms > 0.0 else None
    )
    print(json.dumps(payload, indent=2))
    if args.output is not None:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
