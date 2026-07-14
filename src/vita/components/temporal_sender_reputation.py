from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


class TemporalSenderReputation(nn.Module):
    """Fuse an identity-aligned sender prior with current message evidence."""

    def __init__(
        self,
        *,
        enable: bool = False,
        initial_attack_prob: float = 0.2,
        evidence_scale: float = 1.0,
        evidence_clip: float = 2.0,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.enable = bool(enable)
        self.initial_attack_prob = float(max(eps, min(1.0 - eps, initial_attack_prob)))
        self.evidence_scale = float(max(0.0, evidence_scale))
        self.evidence_clip = float(max(eps, evidence_clip))
        self.eps = float(max(1e-8, eps))

    def forward(
        self,
        attack_prior: torch.Tensor | None,
        evidence_logits: torch.Tensor,
        received_mask: torch.Tensor,
        edge_clean_prob: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        received_mask = torch.nan_to_num(
            received_mask.float(), nan=0.0, posinf=1.0, neginf=0.0
        ).clamp(0.0, 1.0)

        bounded_evidence = self.evidence_clip * torch.tanh(
            evidence_logits / self.evidence_clip
        )
        if edge_clean_prob is None:
            edge_clean_prob = torch.ones_like(received_mask)
        edge_clean_prob = torch.nan_to_num(
            edge_clean_prob.float(), nan=0.0, posinf=1.0, neginf=0.0
        ).clamp(0.0, 1.0)
        evidence_weight = received_mask * edge_clean_prob.detach()

        if (not self.enable) or attack_prior is None:
            posterior = torch.sigmoid(bounded_evidence)
            prior = torch.full_like(posterior, self.initial_attack_prob)
        else:
            prior = torch.nan_to_num(
                attack_prior.float(),
                nan=self.initial_attack_prob,
                posinf=1.0 - self.eps,
                neginf=self.eps,
            ).clamp(self.eps, 1.0 - self.eps)
            posterior = torch.sigmoid(
                torch.logit(prior, eps=self.eps)
                + self.evidence_scale * evidence_weight * bounded_evidence
            )

        # Missing messages carry no evidence; keep the Markov-predicted prior.
        posterior = posterior * received_mask + prior * (1.0 - received_mask)
        posterior = posterior.clamp(self.eps, 1.0 - self.eps)
        return {
            "attack_prior": prior,
            "attack_posterior": posterior,
            "posterior_logits": torch.logit(posterior, eps=self.eps),
            "evidence_logits": evidence_logits,
            "bounded_evidence": bounded_evidence,
            "evidence_weight": evidence_weight,
        }
