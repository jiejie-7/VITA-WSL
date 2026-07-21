from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


class TemporalSenderReputation(nn.Module):
    """Estimate sender risk in legacy, temporal, instant, or disabled mode."""

    VALID_MODES = {"legacy", "temporal", "instant", "off"}

    def __init__(
        self,
        *,
        enable: bool = False,
        mode: str = "legacy",
        initial_attack_prob: float = 0.2,
        evidence_scale: float = 1.0,
        evidence_clip: float = 2.0,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        requested_mode = str(mode).strip().lower() or "legacy"
        if requested_mode not in self.VALID_MODES:
            raise ValueError(
                f"Unsupported sender reputation mode {mode!r}; "
                f"expected one of {sorted(self.VALID_MODES)}"
            )
        self.mode = "temporal" if requested_mode == "legacy" and bool(enable) else requested_mode
        self.enable = self.mode == "temporal"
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

        prior = torch.full_like(bounded_evidence, self.initial_attack_prob)
        if self.mode == "off":
            prior = torch.zeros_like(bounded_evidence)
            posterior = torch.zeros_like(bounded_evidence)
        elif self.mode == "instant":
            instant_prob = torch.sigmoid(self.evidence_scale * bounded_evidence)
            # Preserve current evidence when the edge looks clean, otherwise
            # fall back to the fixed base rate instead of a historical state.
            posterior = prior + evidence_weight * (instant_prob - prior)
        elif self.mode == "temporal" and attack_prior is not None:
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
        else:
            # Preserve the pre-mode behavior for historical non-temporal configs.
            posterior = torch.sigmoid(bounded_evidence)

        # Missing messages carry no evidence; keep the predicted or fixed prior.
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
