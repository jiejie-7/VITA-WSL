from __future__ import annotations

from typing import Dict, Tuple

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TrustPredictor(nn.Module):
    """Trust estimator with node-trust, edge-trust, and optional utility heads."""

    def __init__(
        self,
        hidden_dim: int,
        action_dim: int,
        gamma: float,
        *,
        pair_product: bool = False,
    ):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden_dim + 1, hidden_dim), nn.ReLU())
        self.receiver_context_net = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.pair_fusion = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.ReLU())
        self.node_posterior_net = nn.Sequential(nn.Linear(1, hidden_dim), nn.Tanh())
        self.action_head = nn.Linear(hidden_dim, action_dim)
        self.node_head = nn.Linear(hidden_dim, 1)
        self.preliminary_edge_head = nn.Linear(hidden_dim, 1)
        self.malicious_head = nn.Linear(hidden_dim, 1)
        self.utility_head = nn.Linear(hidden_dim, 1)
        self.gamma = float(gamma)
        self.pair_product = bool(pair_product)

    def _sender_hidden(
        self,
        neighbor_feat: torch.Tensor,
        neighbor_uncertainty: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if neighbor_uncertainty is None:
            neighbor_uncertainty = torch.zeros(
                neighbor_feat.size(0),
                neighbor_feat.size(1),
                1,
                device=neighbor_feat.device,
                dtype=neighbor_feat.dtype,
            )
        return self.net(torch.cat([neighbor_feat, neighbor_uncertainty], dim=-1))

    def predict_node_evidence(
        self,
        neighbor_feat: torch.Tensor,
        neighbor_uncertainty: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return sender-only evidence logits for the temporal reputation filter."""
        return self.node_head(self._sender_hidden(neighbor_feat, neighbor_uncertainty))

    def extract_evidence(
        self,
        neighbor_feat: torch.Tensor,
        neighbor_uncertainty: torch.Tensor | None = None,
        receiver_context: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        """Extract sender evidence and receiver-specific pre-edge evidence once."""
        if neighbor_feat.dim() != 3:
            raise ValueError(
                f"Expected neighbor_feat to have shape [B, K, H], got {tuple(neighbor_feat.shape)}"
            )
        if receiver_context is None:
            receiver_context = torch.zeros(
                neighbor_feat.size(0),
                neighbor_feat.size(-1),
                device=neighbor_feat.device,
                dtype=neighbor_feat.dtype,
            )
        if receiver_context.dim() != 2:
            raise ValueError(
                f"Expected receiver_context to have shape [B, H], got {tuple(receiver_context.shape)}"
            )

        sender_hidden = self._sender_hidden(neighbor_feat, neighbor_uncertainty)
        receiver_hidden = self.receiver_context_net(receiver_context).unsqueeze(1).expand(
            -1, neighbor_feat.size(1), -1
        )
        if self.pair_product:
            pair_relation = sender_hidden * receiver_hidden
        else:
            pair_relation = torch.abs(sender_hidden - receiver_hidden)
        pair_input = torch.cat([sender_hidden, receiver_hidden, pair_relation], dim=-1)
        pair_hidden = sender_hidden + self.pair_fusion(pair_input)
        return {
            "sender_hidden": sender_hidden,
            "pair_hidden": pair_hidden,
            "node_evidence_logits": self.node_head(sender_hidden),
            "preliminary_edge_logits": self.preliminary_edge_head(pair_hidden),
        }

    def predict_from_evidence(
        self,
        evidence: Dict[str, torch.Tensor],
        node_attack_posterior: torch.Tensor,
        *,
        condition_on_node_posterior: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = evidence["pair_hidden"]
        if condition_on_node_posterior:
            hidden = hidden + self.node_posterior_net(
                node_attack_posterior.detach()
            )
        logits = self.action_head(hidden)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        entropy = -(probs * log_probs).sum(dim=-1, keepdim=True)
        denom = math.log(max(int(logits.size(-1)), 2))
        confidence_trust = torch.exp(-self.gamma * (entropy / denom))
        return (
            logits,
            confidence_trust.clamp(min=1e-6, max=1.0),
            self.malicious_head(hidden),
            self.utility_head(hidden),
        )

    def forward(
        self,
        neighbor_feat: torch.Tensor,
        neighbor_uncertainty: torch.Tensor | None = None,
        receiver_context: torch.Tensor | None = None,
        node_attack_posterior: torch.Tensor | None = None,
        node_evidence_logits: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict trust without requiring labels at rollout time.

        The action head preserves the original confidence-based signal, while the
        node and edge heads estimate sender credibility and pairwise edge
        reliability. The utility head is retained for compatibility and optional
        auxiliary supervision, but it is no longer required by the V2 trust path.
        """
        evidence = self.extract_evidence(
            neighbor_feat,
            neighbor_uncertainty,
            receiver_context,
        )
        if node_evidence_logits is None:
            node_evidence_logits = evidence["node_evidence_logits"]
        if node_attack_posterior is None:
            node_attack_posterior = torch.sigmoid(node_evidence_logits)
        logits, confidence_trust, malicious_logits, utility_logits = self.predict_from_evidence(
            evidence,
            node_attack_posterior,
        )
        return (
            logits,
            confidence_trust.clamp(min=1e-6, max=1.0),
            node_evidence_logits,
            malicious_logits,
            utility_logits,
        )
