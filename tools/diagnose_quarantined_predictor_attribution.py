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
from tools.diagnose_structural_source_identifiability import _binary_auroc
from tools.stage4_anomaly_evidence_data import (
    AttackedMessageBatch,
    CleanCommunicationDataset,
    generate_shared_attack_batch,
)


OUTPUT_ROOT = (
    ROOT / "runs/structural_attribution/stage7_common_differential"
).resolve()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "F2 diagnostic comparing contaminated and oracle-quarantined "
            "clean-message predictor histories."
        )
    )
    parser.add_argument(
        "--test-file",
        action="append",
        required=True,
        help="Seed and clean dataset as SEED=PATH; repeat for seeds 1/2/3.",
    )
    parser.add_argument("--predictor-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--protocol-seed", type=int, default=15001)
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
        raise ValueError("formal F2 requires test seeds 1, 2, and 3")
    return result


def _validate_args(args: argparse.Namespace) -> None:
    args.predictor_checkpoint = (
        args.predictor_checkpoint.expanduser().resolve()
    )
    args.output = args.output.expanduser().resolve()
    if not args.predictor_checkpoint.is_file():
        raise FileNotFoundError(args.predictor_checkpoint)
    if int(args.batch_size) <= 0:
        raise ValueError("--batch-size must be positive")
    if OUTPUT_ROOT not in args.output.parents:
        raise ValueError(f"--output must be under {OUTPUT_ROOT}")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)


def _load_predictor(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[CleanMessagePredictor, dict[str, object]]:
    payload = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    if not isinstance(payload, dict):
        raise ValueError("predictor checkpoint must contain a dictionary")
    config = CleanMessagePredictorConfig(**payload["config"])
    predictor = CleanMessagePredictor(config)
    predictor.load_state_dict(payload["state_dict"], strict=True)
    predictor.to(device)
    predictor.eval()
    predictor.requires_grad_(False)
    return predictor, payload


def _masked_auroc(
    target: np.ndarray,
    score: np.ndarray,
    mask: np.ndarray,
) -> float:
    selected = np.asarray(mask, dtype=bool)
    return float(_binary_auroc(target[selected], score[selected]))


class _MetricCollector:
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
        self.counts = {"observed_edges": 0, "single_source_edges": 0}

    def add(
        self,
        attacked: AttackedMessageBatch,
        *,
        scores: dict[str, np.ndarray],
        evidence_mask: np.ndarray,
    ) -> None:
        evidence = np.asarray(evidence_mask, dtype=bool)
        node_edge = attacked.node_attack_mask[..., None] & evidence
        valid_sender = evidence.any(axis=3)
        clean_node_edge = evidence & (~node_edge)
        single_source = evidence & np.logical_xor(
            node_edge, attacked.link_attack_mask
        )
        common_edge = np.broadcast_to(
            scores["common_score"][..., None], evidence.shape
        )
        source_score = common_edge / (
            common_edge + scores["differential_score"] + 1e-8
        )
        self.values["anomaly_target"].append(
            attacked.anomaly_label[evidence]
        )
        self.values["anomaly_score"].append(
            scores["residual_score"][evidence]
        )
        self.values["node_target"].append(
            attacked.node_attack_mask[valid_sender]
        )
        self.values["node_score"].append(
            scores["common_score"][valid_sender]
        )
        self.values["link_target"].append(
            attacked.link_attack_mask[clean_node_edge]
        )
        self.values["link_score"].append(
            scores["differential_score"][clean_node_edge]
        )
        self.values["source_target"].append(node_edge[single_source])
        self.values["source_score"].append(source_score[single_source])
        self.counts["observed_edges"] += int(evidence.sum())
        self.counts["single_source_edges"] += int(single_source.sum())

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
            **self.counts,
        }


def _predictor_scores(
    predictor: CleanMessagePredictor,
    attacked: AttackedMessageBatch,
    *,
    quarantine: bool,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    received = torch.from_numpy(attacked.received_message).to(device)
    context = torch.from_numpy(attacked.receiver_context).to(device)
    valid = torch.from_numpy(
        attacked.valid_edge_mask.astype(np.float32)
    ).to(device)
    drop = torch.from_numpy(attacked.drop_mask.astype(np.float32)).to(device)
    history_update = None
    if quarantine:
        update = attacked.observed_edge_mask & (~attacked.anomaly_label)
        history_update = torch.from_numpy(update.astype(np.float32)).to(device)
    with torch.no_grad():
        output = predictor(
            received,
            context,
            valid,
            drop,
            history_update_mask=history_update,
        )
    prediction = output["predicted_message"].cpu().numpy()
    available = output["prediction_available_mask"].cpu().numpy() > 0.5
    residual = attacked.received_message - prediction
    return common_differential_scores(residual, available), available


def _dataset_metrics(
    dataset: CleanCommunicationDataset,
    predictor: CleanMessagePredictor,
    *,
    batch_size: int,
    protocol_seed: int,
    device: torch.device,
) -> dict[str, dict[str, float | int]]:
    collectors = {
        "unquarantined": _MetricCollector(),
        "oracle_quarantine": _MetricCollector(),
    }
    for start in range(0, len(dataset), batch_size):
        indices = range(start, min(start + batch_size, len(dataset)))
        clean = dataset.batch(indices)
        attacked = generate_shared_attack_batch(
            clean,
            _condition(),
            protocol_seed=protocol_seed,
        )
        for name, quarantine in (
            ("unquarantined", False),
            ("oracle_quarantine", True),
        ):
            scores, evidence = _predictor_scores(
                predictor,
                attacked,
                quarantine=quarantine,
                device=device,
            )
            collectors[name].add(
                attacked,
                scores=scores,
                evidence_mask=evidence,
            )
    return {name: collector.result() for name, collector in collectors.items()}


def _mean_metric(
    per_seed: dict[int, dict[str, dict[str, float | int]]],
    mode: str,
    metric: str,
) -> float:
    return float(
        np.mean(
            [
                float(per_seed[seed][mode][metric])
                for seed in sorted(per_seed)
            ]
        )
    )


def main() -> None:
    args = _parse_args()
    tests = _parse_test_files(args.test_file)
    _validate_args(args)
    device = torch.device(args.device)
    predictor, checkpoint = _load_predictor(
        args.predictor_checkpoint, device
    )
    per_seed: dict[int, dict[str, dict[str, float | int]]] = {}
    for seed, path in sorted(tests.items()):
        metrics = _dataset_metrics(
            CleanCommunicationDataset([path]),
            predictor,
            batch_size=int(args.batch_size),
            protocol_seed=int(args.protocol_seed) + seed,
            device=device,
        )
        per_seed[seed] = metrics
        print(json.dumps({"seed": seed, "metrics": metrics}), flush=True)

    names = (
        "anomaly_auroc",
        "node_auroc",
        "clean_node_link_auroc",
        "single_source_auroc",
    )
    three_seed_mean = {
        mode: {
            name: _mean_metric(per_seed, mode, name) for name in names
        }
        for mode in ("unquarantined", "oracle_quarantine")
    }
    quarantined = three_seed_mean["oracle_quarantine"]
    decision = {
        "f2_pass": bool(
            min(
                quarantined["node_auroc"],
                quarantined["clean_node_link_auroc"],
                quarantined["single_source_auroc"],
            )
            >= 0.75
        ),
        "three_seed_mean": three_seed_mean,
        "source_gain_from_quarantine": float(
            quarantined["single_source_auroc"]
            - three_seed_mean["unquarantined"]["single_source_auroc"]
        ),
    }
    payload = {
        "format": "vita_cdsta_f2_v1",
        "condition": asdict(_condition()),
        "predictor_checkpoint": str(args.predictor_checkpoint),
        "predictor_checkpoint_kind": checkpoint.get("kind"),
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
    if not decision["f2_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
