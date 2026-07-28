from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn


@dataclass(frozen=True)
class PersistentTransientFactorGraphConfig:
    initial_node_prob: float = 0.2
    node_stay_prob: float = 0.98
    node_onset_prob: float = 0.005
    link_attack_prob: float = 0.1
    false_positive_rate: float = 0.0
    false_negative_rate: float = 0.0
    use_temporal: bool = True
    eps: float = 1e-6


class PersistentTransientFactorGraph(nn.Module):
    """Centralized Bayesian teacher for persistent-node/transient-link attribution.

    The teacher consumes anomaly evidence and graph availability only. Ground-truth
    node/link source masks are intentionally absent from this interface.
    """

    def __init__(self, cfg: PersistentTransientFactorGraphConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or PersistentTransientFactorGraphConfig()
        self._validate_config()

    def _validate_config(self) -> None:
        probability_fields = (
            "initial_node_prob",
            "node_stay_prob",
            "node_onset_prob",
            "link_attack_prob",
            "false_positive_rate",
            "false_negative_rate",
        )
        for name in probability_fields:
            value = float(getattr(self.cfg, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        if self.cfg.false_positive_rate + self.cfg.false_negative_rate >= 1.0:
            raise ValueError("false-positive and false-negative rates must sum to less than 1")
        if float(self.cfg.eps) <= 0.0:
            raise ValueError("eps must be positive")

    @staticmethod
    def _check_shape(name: str, value: torch.Tensor, reference: torch.Tensor) -> None:
        if value.shape != reference.shape:
            raise ValueError(
                f"{name} shape {tuple(value.shape)} does not match anomaly evidence "
                f"{tuple(reference.shape)}"
            )

    def _emission_likelihoods(self, evidence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        evidence = torch.nan_to_num(evidence.float(), nan=0.5, posinf=1.0, neginf=0.0)
        evidence = evidence.clamp(0.0, 1.0)
        fpr = float(self.cfg.false_positive_rate)
        fnr = float(self.cfg.false_negative_rate)
        likelihood_c1 = evidence * (1.0 - fnr) + (1.0 - evidence) * fnr
        likelihood_c0 = evidence * fpr + (1.0 - evidence) * (1.0 - fpr)
        eps = float(self.cfg.eps)
        return likelihood_c0.clamp(eps, 1.0), likelihood_c1.clamp(eps, 1.0)

    def forward(
        self,
        anomaly_evidence: torch.Tensor,
        valid_edge_mask: torch.Tensor,
        drop_mask: torch.Tensor | None = None,
        initial_node_posterior: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        if anomaly_evidence.ndim != 4:
            raise ValueError(
                "anomaly_evidence must have shape [batch, time, sender, receiver]"
            )
        self._check_shape("valid_edge_mask", valid_edge_mask, anomaly_evidence)
        if drop_mask is None:
            drop_mask = torch.zeros_like(anomaly_evidence)
        self._check_shape("drop_mask", drop_mask, anomaly_evidence)

        evidence = anomaly_evidence.float()
        valid = torch.nan_to_num(valid_edge_mask.float(), nan=0.0).clamp(0.0, 1.0)
        dropped = torch.nan_to_num(drop_mask.float(), nan=0.0).clamp(0.0, 1.0) * valid
        observed = valid * (1.0 - dropped)
        batch_size, time_steps, sender_count, _ = evidence.shape
        eps = float(self.cfg.eps)

        if initial_node_posterior is None:
            previous = torch.full(
                (batch_size, sender_count),
                float(self.cfg.initial_node_prob),
                device=evidence.device,
                dtype=evidence.dtype,
            )
        else:
            previous = torch.nan_to_num(
                initial_node_posterior.float(),
                nan=float(self.cfg.initial_node_prob),
            )
            if previous.shape == (batch_size, sender_count, 1):
                previous = previous[..., 0]
            if previous.shape != (batch_size, sender_count):
                raise ValueError(
                    "initial_node_posterior must have shape [batch, sender] or "
                    "[batch, sender, 1]"
                )
            previous = previous.clamp(eps, 1.0 - eps)

        node_priors = []
        node_posteriors = []
        edge_posteriors = []
        joint_posteriors = []
        normalization_errors = []
        p_link = torch.as_tensor(
            float(self.cfg.link_attack_prob), device=evidence.device, dtype=evidence.dtype
        ).clamp(eps, 1.0 - eps)

        for time_index in range(time_steps):
            if time_index == 0 or not bool(self.cfg.use_temporal):
                node_prior = previous if time_index == 0 else torch.full_like(
                    previous, float(self.cfg.initial_node_prob)
                )
            else:
                node_prior = (
                    float(self.cfg.node_stay_prob) * previous
                    + float(self.cfg.node_onset_prob) * (1.0 - previous)
                )
            node_prior = node_prior.clamp(eps, 1.0 - eps)

            likelihood_c0, likelihood_c1 = self._emission_likelihoods(
                evidence[:, time_index]
            )
            observed_t = observed[:, time_index]
            marginal_n0 = ((1.0 - p_link) * likelihood_c0 + p_link * likelihood_c1).clamp(
                eps, 1.0
            )
            marginal_n1 = likelihood_c1

            log_like_n0 = (torch.log(marginal_n0) * observed_t).sum(dim=-1)
            log_like_n1 = (torch.log(marginal_n1) * observed_t).sum(dim=-1)
            log_joint = torch.stack(
                (
                    torch.log1p(-node_prior) + log_like_n0,
                    torch.log(node_prior) + log_like_n1,
                ),
                dim=-1,
            )
            log_normalizer = torch.logsumexp(log_joint, dim=-1, keepdim=True)
            node_state = torch.exp(log_joint - log_normalizer)
            node_posterior = node_state[..., 1]

            conditional_link_given_n0 = (p_link * likelihood_c1 / marginal_n0).clamp(
                eps, 1.0 - eps
            )
            node_expanded = node_posterior.unsqueeze(-1)
            edge_posterior = (
                (1.0 - node_expanded) * conditional_link_given_n0
                + node_expanded * p_link
            )
            edge_posterior = torch.where(
                observed_t > 0.5,
                edge_posterior,
                torch.full_like(edge_posterior, float(self.cfg.link_attack_prob)),
            )

            q00 = (1.0 - node_expanded) * (1.0 - conditional_link_given_n0)
            q01 = (1.0 - node_expanded) * conditional_link_given_n0
            q10 = (node_expanded * (1.0 - p_link)).expand_as(edge_posterior)
            q11 = (node_expanded * p_link).expand_as(edge_posterior)
            joint = torch.stack((q00, q01, q10, q11), dim=-1).reshape(
                *edge_posterior.shape, 2, 2
            )
            factorized_joint = torch.stack(
                (
                    ((1.0 - node_expanded) * (1.0 - p_link)).expand_as(edge_posterior),
                    ((1.0 - node_expanded) * p_link).expand_as(
                        edge_posterior
                    ),
                    (node_expanded * (1.0 - p_link)).expand_as(edge_posterior),
                    (node_expanded * p_link).expand_as(edge_posterior),
                ),
                dim=-1,
            ).reshape(*edge_posterior.shape, 2, 2)
            joint = torch.where(
                (observed_t > 0.5)[..., None, None], joint, factorized_joint
            )
            normalization_error = (joint.sum(dim=(-1, -2)) - 1.0).abs()

            node_priors.append(node_prior)
            node_posteriors.append(node_posterior)
            edge_posteriors.append(edge_posterior)
            joint_posteriors.append(joint)
            normalization_errors.append(normalization_error)
            previous = node_posterior

        return {
            "node_prior": torch.stack(node_priors, dim=1),
            "node_posterior": torch.stack(node_posteriors, dim=1),
            "edge_posterior": torch.stack(edge_posteriors, dim=1),
            "joint_posterior": torch.stack(joint_posteriors, dim=1),
            "normalization_error": torch.stack(normalization_errors, dim=1),
            "observed_edge_mask": observed,
            "drop_unavailable_mask": dropped,
        }
