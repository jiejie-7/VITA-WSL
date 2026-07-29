from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn


@dataclass(frozen=True)
class LocalPersistentTransientStudentConfig:
    hidden_dim: int = 32
    initial_node_prob: float = 0.2
    link_attack_prob: float = 0.1
    recurrent: bool = True
    eps: float = 1e-6


class LocalPersistentTransientStudent(nn.Module):
    """Receiver-local student for persistent-node/transient-link attribution.

    Every receiver-sender pair is processed independently. The interface
    intentionally has no source labels, teacher outputs, or cross-receiver input.
    """

    def __init__(
        self,
        cfg: LocalPersistentTransientStudentConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg or LocalPersistentTransientStudentConfig()
        self._validate_config()
        hidden_dim = int(self.cfg.hidden_dim)
        if self.cfg.recurrent:
            self.encoder = nn.GRUCell(3, hidden_dim)
        else:
            self.encoder = nn.Sequential(
                nn.Linear(3, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh(),
            )
        self.node_head = nn.Linear(hidden_dim, 1)
        self.link_head = nn.Linear(hidden_dim + 1, 1)
        self._initialize_prior_biases()

    def _validate_config(self) -> None:
        if int(self.cfg.hidden_dim) <= 0:
            raise ValueError("hidden_dim must be positive")
        for name in ("initial_node_prob", "link_attack_prob"):
            value = float(getattr(self.cfg, name))
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be in (0, 1)")
        if float(self.cfg.eps) <= 0.0:
            raise ValueError("eps must be positive")

    @staticmethod
    def _logit(probability: float) -> float:
        value = torch.tensor(float(probability))
        return float(torch.logit(value).item())

    def _initialize_prior_biases(self) -> None:
        nn.init.zeros_(self.node_head.weight)
        nn.init.constant_(
            self.node_head.bias,
            self._logit(float(self.cfg.initial_node_prob)),
        )
        nn.init.zeros_(self.link_head.weight)
        nn.init.constant_(
            self.link_head.bias,
            self._logit(float(self.cfg.link_attack_prob)),
        )

    @staticmethod
    def _check_shape(
        name: str,
        value: torch.Tensor,
        reference: torch.Tensor,
    ) -> None:
        if value.shape != reference.shape:
            raise ValueError(
                f"{name} shape {tuple(value.shape)} does not match anomaly evidence "
                f"{tuple(reference.shape)}"
            )

    def _joint_posterior(
        self,
        node_posterior: torch.Tensor,
        link_given_clean_node: torch.Tensor,
    ) -> torch.Tensor:
        link_prior = torch.as_tensor(
            float(self.cfg.link_attack_prob),
            device=node_posterior.device,
            dtype=node_posterior.dtype,
        )
        q00 = (1.0 - node_posterior) * (1.0 - link_given_clean_node)
        q01 = (1.0 - node_posterior) * link_given_clean_node
        q10 = node_posterior * (1.0 - link_prior)
        q11 = node_posterior * link_prior
        return torch.stack((q00, q01, q10, q11), dim=-1).reshape(
            *node_posterior.shape, 2, 2
        )

    def forward(
        self,
        anomaly_evidence: torch.Tensor,
        valid_edge_mask: torch.Tensor,
        drop_mask: torch.Tensor | None = None,
        initial_hidden_state: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        if anomaly_evidence.ndim != 4:
            raise ValueError(
                "anomaly_evidence must have shape [batch, time, sender, receiver]"
            )
        self._check_shape("valid_edge_mask", valid_edge_mask, anomaly_evidence)
        if drop_mask is None:
            drop_mask = torch.zeros_like(anomaly_evidence)
        self._check_shape("drop_mask", drop_mask, anomaly_evidence)

        evidence = torch.nan_to_num(
            anomaly_evidence.float(), nan=0.0, posinf=1.0, neginf=0.0
        ).clamp(0.0, 1.0)
        valid = torch.nan_to_num(valid_edge_mask.float(), nan=0.0).clamp(0.0, 1.0)
        dropped = (
            torch.nan_to_num(drop_mask.float(), nan=0.0).clamp(0.0, 1.0) * valid
        )
        observed = valid * (1.0 - dropped)
        batch_size, time_steps, sender_count, receiver_count = evidence.shape
        pair_count = batch_size * sender_count * receiver_count
        hidden_dim = int(self.cfg.hidden_dim)
        eps = float(self.cfg.eps)

        if initial_hidden_state is None:
            hidden = evidence.new_zeros(
                batch_size, sender_count, receiver_count, hidden_dim
            )
        else:
            hidden = torch.nan_to_num(initial_hidden_state.float(), nan=0.0)
            expected_shape = (
                batch_size,
                sender_count,
                receiver_count,
                hidden_dim,
            )
            if hidden.shape != expected_shape:
                raise ValueError(
                    "initial_hidden_state must have shape "
                    f"{expected_shape}, got {tuple(hidden.shape)}"
                )

        node_outputs = []
        conditional_link_outputs = []
        edge_outputs = []
        joint_outputs = []
        link_prior = evidence.new_tensor(float(self.cfg.link_attack_prob))

        for time_index in range(time_steps):
            evidence_t = evidence[:, time_index]
            valid_t = valid[:, time_index]
            dropped_t = dropped[:, time_index]
            observed_t = observed[:, time_index]
            features = torch.stack((evidence_t, observed_t, dropped_t), dim=-1)

            if self.cfg.recurrent:
                candidate = self.encoder(
                    features.reshape(pair_count, 3),
                    hidden.reshape(pair_count, hidden_dim),
                ).reshape_as(hidden)
                hidden = torch.where(
                    (observed_t > 0.5).unsqueeze(-1),
                    candidate,
                    hidden,
                )
                representation = hidden
            else:
                representation = self.encoder(
                    features.reshape(pair_count, 3)
                ).reshape_as(hidden)

            node_posterior = torch.sigmoid(
                self.node_head(representation).squeeze(-1)
            ).clamp(eps, 1.0 - eps)
            if not self.cfg.recurrent:
                node_posterior = torch.where(
                    valid_t > 0.5,
                    node_posterior,
                    node_posterior.new_full(
                        node_posterior.shape,
                        float(self.cfg.initial_node_prob),
                    ),
                )
            link_features = torch.cat(
                (representation, evidence_t.unsqueeze(-1)), dim=-1
            )
            link_given_clean_node = torch.sigmoid(
                self.link_head(link_features).squeeze(-1)
            ).clamp(eps, 1.0 - eps)
            link_given_clean_node = torch.where(
                observed_t > 0.5,
                link_given_clean_node,
                torch.full_like(link_given_clean_node, link_prior),
            )
            joint = self._joint_posterior(
                node_posterior,
                link_given_clean_node,
            )
            edge_posterior = joint[..., 0, 1] + joint[..., 1, 1]

            node_outputs.append(node_posterior)
            conditional_link_outputs.append(link_given_clean_node)
            edge_outputs.append(edge_posterior)
            joint_outputs.append(joint)

        return {
            "node_posterior": torch.stack(node_outputs, dim=1),
            "link_given_clean_node": torch.stack(
                conditional_link_outputs, dim=1
            ),
            "edge_posterior": torch.stack(edge_outputs, dim=1),
            "joint_posterior": torch.stack(joint_outputs, dim=1),
            "final_hidden_state": hidden,
            "observed_edge_mask": observed,
            "drop_unavailable_mask": dropped,
        }


def joint_distillation_loss(
    student_joint: torch.Tensor,
    teacher_joint: torch.Tensor,
    observed_edge_mask: torch.Tensor,
    *,
    hard_targets: bool = False,
    eps: float = 1e-6,
) -> torch.Tensor:
    """KL-style distillation over observable edges only."""

    if student_joint.shape != teacher_joint.shape:
        raise ValueError("student and teacher joint posterior shapes must match")
    if student_joint.shape[:-2] != observed_edge_mask.shape:
        raise ValueError("observed_edge_mask must match posterior leading dimensions")
    target = teacher_joint.detach().float()
    if hard_targets:
        index = target.reshape(*target.shape[:-2], 4).argmax(dim=-1)
        target = torch.nn.functional.one_hot(index, num_classes=4).float().reshape_as(
            target
        )
    target = target.clamp_min(float(eps))
    target = target / target.sum(dim=(-1, -2), keepdim=True)
    prediction = student_joint.float().clamp_min(float(eps))
    prediction = prediction / prediction.sum(dim=(-1, -2), keepdim=True)
    per_edge = (
        target * (target.log() - prediction.log())
    ).sum(dim=(-1, -2))
    mask = observed_edge_mask.float()
    return (per_edge * mask).sum() / mask.sum().clamp_min(1.0)
