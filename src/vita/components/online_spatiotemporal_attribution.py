from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn


@dataclass(frozen=True)
class OnlineSpatiotemporalAttributionConfig:
    link_attack_prob: float = 0.1
    false_positive_rate: float = 0.01
    false_negative_rate: float = 0.0
    eps: float = 1e-6


class OnlineSpatiotemporalAttribution(nn.Module):
    """One-step distributed persistent/transient Bayesian attribution."""

    def __init__(
        self,
        cfg: OnlineSpatiotemporalAttributionConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg or OnlineSpatiotemporalAttributionConfig()
        for name in (
            "link_attack_prob",
            "false_positive_rate",
            "false_negative_rate",
        ):
            value = float(getattr(self.cfg, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if (
            float(self.cfg.false_positive_rate)
            + float(self.cfg.false_negative_rate)
            >= 1.0
        ):
            raise ValueError("false-positive and false-negative rates must sum below 1")
        if float(self.cfg.eps) <= 0.0:
            raise ValueError("eps must be positive")

    def _likelihoods(
        self, evidence: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        evidence = torch.nan_to_num(
            evidence.float(), nan=0.5, posinf=1.0, neginf=0.0
        ).clamp(0.0, 1.0)
        fpr = float(self.cfg.false_positive_rate)
        fnr = float(self.cfg.false_negative_rate)
        likelihood_c1 = evidence * (1.0 - fnr) + (1.0 - evidence) * fnr
        likelihood_c0 = evidence * fpr + (1.0 - evidence) * (1.0 - fpr)
        eps = float(self.cfg.eps)
        return (
            likelihood_c0.clamp(eps, 1.0),
            likelihood_c1.clamp(eps, 1.0),
        )

    def forward(
        self,
        node_prior: torch.Tensor,
        local_evidence: torch.Tensor,
        local_observed: torch.Tensor,
        summary_evidence: torch.Tensor,
        summary_confidence: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        shape = local_evidence.shape
        for name, value in (
            ("node_prior", node_prior),
            ("local_observed", local_observed),
            ("summary_evidence", summary_evidence),
            ("summary_confidence", summary_confidence),
        ):
            if value.shape != shape:
                raise ValueError(f"{name} must match local_evidence shape")
        eps = float(self.cfg.eps)
        prior = torch.nan_to_num(
            node_prior.float(), nan=0.2, posinf=1.0 - eps, neginf=eps
        ).clamp(eps, 1.0 - eps)
        observed = torch.nan_to_num(
            local_observed.float(), nan=0.0, posinf=1.0, neginf=0.0
        ).clamp(0.0, 1.0)
        confidence = torch.nan_to_num(
            summary_confidence.float(), nan=0.0, posinf=1.0, neginf=0.0
        ).clamp(0.0, 1.0)
        evidence = torch.stack((local_evidence, summary_evidence), dim=-1)
        evidence_weight = torch.stack((observed, confidence), dim=-1)
        likelihood_c0, likelihood_c1 = self._likelihoods(evidence)
        p_link = torch.as_tensor(
            float(self.cfg.link_attack_prob),
            device=prior.device,
            dtype=prior.dtype,
        ).clamp(eps, 1.0 - eps)
        marginal_n0 = (
            (1.0 - p_link) * likelihood_c0 + p_link * likelihood_c1
        ).clamp(eps, 1.0)
        marginal_n1 = likelihood_c1
        log_n0 = torch.log1p(-prior) + (
            torch.log(marginal_n0) * evidence_weight
        ).sum(dim=-1)
        log_n1 = torch.log(prior) + (
            torch.log(marginal_n1) * evidence_weight
        ).sum(dim=-1)
        node_state = torch.softmax(torch.stack((log_n0, log_n1), dim=-1), dim=-1)
        node_posterior = node_state[..., 1]
        local_likelihood_c1 = likelihood_c1[..., 0]
        local_marginal_n0 = marginal_n0[..., 0]
        link_given_n0 = (
            p_link * local_likelihood_c1 / local_marginal_n0
        ).clamp(eps, 1.0 - eps)
        edge_posterior = (
            (1.0 - node_posterior) * link_given_n0
            + node_posterior * p_link
        )
        edge_posterior = torch.where(
            observed > 0.0,
            edge_posterior,
            torch.full_like(edge_posterior, float(self.cfg.link_attack_prob)),
        )
        return {
            "node_posterior": node_posterior,
            "edge_posterior": edge_posterior,
            "node_state": node_state,
        }
