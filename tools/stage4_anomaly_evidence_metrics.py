from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from tools.diagnose_structural_source_identifiability import _binary_metrics
from tools.stage4_anomaly_evidence_data import AttackedMessageBatch


class _BinaryStore:
    def __init__(self) -> None:
        self.target: list[np.ndarray] = []
        self.score: list[np.ndarray] = []

    def append(
        self,
        target: np.ndarray,
        score: np.ndarray,
        mask: np.ndarray,
    ) -> None:
        selected = np.asarray(mask, dtype=bool)
        if not selected.any():
            return
        self.target.append(
            np.asarray(target, dtype=np.int8)[selected].reshape(-1)
        )
        self.score.append(
            np.asarray(score, dtype=np.float32)[selected].reshape(-1)
        )

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.target:
            return (
                np.zeros(0, dtype=np.int8),
                np.zeros(0, dtype=np.float32),
            )
        return np.concatenate(self.target), np.concatenate(self.score)

    def metrics(self) -> dict[str, float]:
        target, score = self.arrays()
        return _binary_metrics(
            target,
            score,
            np.ones(target.shape, dtype=bool),
        )


class DetectorMetricAccumulator:
    def __init__(self) -> None:
        self.all = _BinaryStore()
        self.groups: dict[str, list[np.ndarray]] = defaultdict(list)
        self.group_scores: dict[str, list[np.ndarray]] = defaultdict(list)
        self.drop_count = 0

    def append(
        self,
        batch: AttackedMessageBatch,
        probability: np.ndarray,
        evaluation_mask: np.ndarray | None = None,
    ) -> None:
        probability = np.asarray(probability, dtype=np.float32)
        if probability.shape != batch.anomaly_label.shape:
            raise ValueError("detector probability shape does not match labels")
        observed = batch.observed_edge_mask
        if evaluation_mask is not None:
            evaluation_mask = np.asarray(evaluation_mask, dtype=bool)
            if evaluation_mask.shape != observed.shape:
                raise ValueError("evaluation_mask shape does not match labels")
            observed = observed & evaluation_mask
        node_edge = np.broadcast_to(
            batch.node_attack_mask[..., None], observed.shape
        )
        link = batch.link_attack_mask
        anomaly = batch.anomaly_label
        groups = {
            "clean": observed & (~node_edge) & (~link),
            "node_only": observed & node_edge & (~link),
            "link_only": observed & (~node_edge) & link,
            "double_attack": observed & node_edge & link,
        }
        self.all.append(anomaly, probability, observed)
        for name, mask in groups.items():
            if mask.any():
                self.groups[name].append(
                    anomaly[mask].astype(np.int8, copy=False)
                )
                self.group_scores[name].append(
                    probability[mask].astype(np.float32, copy=False)
                )
        self.drop_count += int((batch.drop_mask & batch.valid_edge_mask).sum())

    def finalize(self, *, threshold: float) -> dict[str, Any]:
        metrics = self.all.metrics()
        target, score = self.all.arrays()
        prediction = score >= float(threshold)
        positive = target == 1
        true_positive = int((prediction & positive).sum())
        false_positive = int((prediction & (~positive)).sum())
        false_negative = int(((~prediction) & positive).sum())
        precision = true_positive / max(
            true_positive + false_positive, 1
        )
        recall = true_positive / max(
            true_positive + false_negative, 1
        )
        metrics["accuracy"] = (
            float((prediction == positive).mean())
            if target.size
            else float("nan")
        )
        metrics["f1"] = (
            2.0 * precision * recall / max(precision + recall, 1e-12)
        )
        metrics["predicted_positive_rate"] = (
            float(prediction.mean()) if target.size else float("nan")
        )
        metrics["score_std"] = (
            float(score.std()) if score.size else float("nan")
        )
        group_metrics: dict[str, dict[str, float]] = {}
        for name in ("clean", "node_only", "link_only", "double_attack"):
            if not self.group_scores[name]:
                group_metrics[name] = {
                    "count": 0.0,
                    "mean_score": float("nan"),
                    "recall": float("nan"),
                    "specificity": float("nan"),
                }
                continue
            group_target = np.concatenate(self.groups[name])
            group_score = np.concatenate(self.group_scores[name])
            prediction = group_score >= float(threshold)
            group_metrics[name] = {
                "count": float(group_score.size),
                "mean_score": float(group_score.mean()),
                "recall": (
                    float(prediction[group_target == 1].mean())
                    if bool((group_target == 1).any())
                    else float("nan")
                ),
                "specificity": (
                    float((~prediction[group_target == 0]).mean())
                    if bool((group_target == 0).any())
                    else float("nan")
                ),
            }
        return {
            "C": metrics,
            "groups": group_metrics,
            "drop_count": float(self.drop_count),
            "threshold": float(threshold),
        }


class PipelineMetricAccumulator:
    def __init__(self) -> None:
        self.binary = {
            "node_local_pair": _BinaryStore(),
            "node_sender_first_valid": _BinaryStore(),
            "link_clean_node": _BinaryStore(),
            "source_exclusive": _BinaryStore(),
            "source_degree1": _BinaryStore(),
            "source_degree2plus": _BinaryStore(),
        }
        self.drop_holds: list[np.ndarray] = []
        self.double_link_score: list[np.ndarray] = []
        self.node_only_link_score: list[np.ndarray] = []
        self.normalization_errors: list[float] = []

    def append(
        self,
        batch: AttackedMessageBatch,
        student_output: dict[str, np.ndarray],
    ) -> None:
        node_score = np.asarray(
            student_output["node_posterior"], dtype=np.float32
        )
        link_score = np.asarray(
            student_output["edge_posterior"], dtype=np.float32
        )
        joint = np.asarray(
            student_output["joint_posterior"], dtype=np.float32
        )
        observed = batch.observed_edge_mask
        valid = batch.valid_edge_mask
        node = batch.node_attack_mask
        node_edge = np.broadcast_to(node[..., None], observed.shape)
        link = batch.link_attack_mask
        if node_score.shape != observed.shape or link_score.shape != observed.shape:
            raise ValueError("student output shape does not match attack batch")

        self.binary["node_local_pair"].append(
            node_edge, node_score, observed
        )
        has_receiver = observed.any(axis=-1)
        first_receiver = np.argmax(observed, axis=-1)
        first_score = np.take_along_axis(
            node_score, first_receiver[..., None], axis=-1
        ).squeeze(-1)
        self.binary["node_sender_first_valid"].append(
            node, first_score, has_receiver
        )

        clean_node = observed & (~node_edge)
        self.binary["link_clean_node"].append(
            link, link_score, clean_node
        )
        source_exclusive = observed & (node_edge ^ link)
        self.binary["source_exclusive"].append(
            node_edge, node_score, source_exclusive
        )
        degree_edge = np.broadcast_to(
            batch.out_degree[..., None], observed.shape
        )
        self.binary["source_degree1"].append(
            node_edge,
            node_score,
            source_exclusive & (degree_edge == 1),
        )
        self.binary["source_degree2plus"].append(
            node_edge,
            node_score,
            source_exclusive & (degree_edge >= 2),
        )

        if node_score.shape[1] > 1:
            drop_selected = (
                batch.drop_mask[:, 1:] & valid[:, 1:]
            )
            if drop_selected.any():
                held = (
                    np.abs(node_score[:, 1:] - node_score[:, :-1]) <= 1e-7
                )
                self.drop_holds.append(held[drop_selected])

        double = observed & node_edge & link
        node_only = observed & node_edge & (~link)
        if double.any():
            self.double_link_score.append(link_score[double])
        if node_only.any():
            self.node_only_link_score.append(link_score[node_only])
        self.normalization_errors.append(
            float(np.abs(joint.sum(axis=(-1, -2)) - 1.0).max())
        )

    def finalize(self) -> dict[str, Any]:
        result = {
            name: store.metrics() for name, store in self.binary.items()
        }
        if self.drop_holds:
            drop_hold = np.concatenate(self.drop_holds)
            drop_hold_accuracy = float(drop_hold.mean())
            drop_count = float(drop_hold.size)
        else:
            drop_hold_accuracy = 1.0
            drop_count = 0.0
        double_mean = (
            float(np.concatenate(self.double_link_score).mean())
            if self.double_link_score
            else float("nan")
        )
        node_only_mean = (
            float(np.concatenate(self.node_only_link_score).mean())
            if self.node_only_link_score
            else float("nan")
        )
        result["drop"] = {
            "count": drop_count,
            "node_state_hold_accuracy": drop_hold_accuracy,
        }
        result["double_attack"] = {
            "link_score_double_mean": double_mean,
            "link_score_node_only_mean": node_only_mean,
            "link_prior_gap": float(abs(double_mean - node_only_mean)),
        }
        result["diagnostics"] = {
            "max_normalization_error": (
                max(self.normalization_errors)
                if self.normalization_errors
                else float("nan")
            ),
            "node_score_std": self.binary[
                "node_local_pair"
            ].arrays()[1].std().item()
            if self.binary["node_local_pair"].arrays()[1].size
            else float("nan"),
            "link_score_std": self.binary[
                "link_clean_node"
            ].arrays()[1].std().item()
            if self.binary["link_clean_node"].arrays()[1].size
            else float("nan"),
        }
        return result
