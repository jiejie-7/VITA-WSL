from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class TrustConditionedMessageRecovery(nn.Module):
    """Repair transient link corruption while quarantining risky senders."""

    def __init__(
        self,
        message_dim: int,
        context_dim: int,
        *,
        enable: bool = False,
        loss_weight: float = 0.0,
        confidence_weight: float = 0.0,
        confidence_temperature: float = 0.5,
    ) -> None:
        super().__init__()
        self.enable = bool(enable)
        self.loss_weight = float(max(0.0, loss_weight))
        self.confidence_weight = float(max(0.0, confidence_weight))
        self.confidence_temperature = float(max(1e-4, confidence_temperature))

        hidden_dim = max(int(message_dim), 64)
        self.context_proj = nn.Linear(context_dim, message_dim)
        self.recovery_net = nn.Sequential(
            nn.Linear(message_dim * 3 + 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.message_head = nn.Linear(hidden_dim, message_dim)
        self.confidence_head = nn.Linear(hidden_dim, 1)

        # Start from context/consensus imputation with conservative confidence.
        nn.init.zeros_(self.message_head.weight)
        nn.init.zeros_(self.message_head.bias)
        nn.init.zeros_(self.confidence_head.weight)
        nn.init.constant_(self.confidence_head.bias, -1.5)

    @staticmethod
    def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return (values * mask).sum() / mask.sum().clamp_min(1.0)

    def forward(
        self,
        received_messages: torch.Tensor,
        receiver_context: torch.Tensor,
        node_attack_prob: torch.Tensor,
        edge_attack_prob: torch.Tensor,
        sender_mask: torch.Tensor,
        received_mask: torch.Tensor,
        *,
        trust_strength: float,
        clean_messages: torch.Tensor | None = None,
        node_attack_targets: torch.Tensor | None = None,
        edge_attack_targets: torch.Tensor | None = None,
        drop_targets: torch.Tensor | None = None,
        training: bool = False,
    ) -> Dict[str, torch.Tensor]:
        sender_mask = torch.nan_to_num(sender_mask.float(), nan=0.0).clamp(0.0, 1.0)
        received_mask = torch.nan_to_num(received_mask.float(), nan=0.0).clamp(0.0, 1.0) * sender_mask
        node_prob = torch.nan_to_num(node_attack_prob.float(), nan=1.0).clamp(0.0, 1.0)
        edge_prob = torch.nan_to_num(edge_attack_prob.float(), nan=1.0).clamp(0.0, 1.0)
        availability_issue = (1.0 - received_mask).clamp(0.0, 1.0)
        edge_issue = (availability_issue + received_mask * edge_prob).clamp(0.0, 1.0)

        zero = received_messages.new_zeros(())
        if (not self.enable) or received_messages.size(1) == 0:
            edge_usability = (1.0 - edge_issue).clamp(0.0, 1.0)
            gate_target = (
                (1.0 - node_prob) * edge_usability * sender_mask
            ).clamp(0.0, 1.0)
            routing_useful_target = gate_target.detach()
            routing_harmful_target = (
                (1.0 - routing_useful_target) * sender_mask
            ).detach()
            return {
                "candidate_messages": received_messages,
                "candidate_mask": received_mask,
                "repaired_messages": received_messages,
                "repair_confidence": torch.zeros_like(edge_issue),
                "repair_alpha": torch.zeros_like(edge_issue),
                "edge_usability": edge_usability,
                "gate_target": gate_target,
                "edge_issue": edge_issue,
                "routing_useful_target": routing_useful_target,
                "routing_harmful_target": routing_harmful_target,
                "recovery_quality_target": torch.zeros_like(edge_issue),
                "recovery_per_edge_error": torch.zeros_like(edge_issue),
                "recovery_diagnostic_mask": torch.zeros_like(edge_issue),
                "recovery_loss": zero,
                "recovery_raw": zero,
                "recovery_confidence_mean": zero,
                "recovery_active_ratio": zero,
                "recovered_drop_ratio": zero,
            }

        # Consensus excludes the target edge and only uses currently clean-looking messages.
        consensus_weight = (
            (1.0 - node_prob.detach())
            * (1.0 - edge_prob.detach())
            * received_mask
        )
        weighted_messages = consensus_weight * received_messages
        total_message = weighted_messages.sum(dim=1, keepdim=True)
        total_weight = consensus_weight.sum(dim=1, keepdim=True)
        other_message = total_message - weighted_messages
        other_weight = total_weight - consensus_weight
        consensus = other_message / other_weight.clamp_min(1e-6)

        context_message = self.context_proj(receiver_context).unsqueeze(1).expand_as(received_messages)
        has_consensus = (other_weight > 1e-6).to(received_messages.dtype)
        recovery_base = has_consensus * consensus + (1.0 - has_consensus) * context_message

        recovery_input = torch.cat(
            [
                received_messages,
                consensus,
                context_message,
                node_prob.detach(),
                edge_issue.detach(),
                received_mask,
            ],
            dim=-1,
        )
        recovery_hidden = self.recovery_net(recovery_input)
        repaired_messages = recovery_base + self.message_head(recovery_hidden)
        repair_confidence = torch.sigmoid(self.confidence_head(recovery_hidden)).clamp(1e-5, 1.0 - 1e-5)

        raw_repair_alpha = (1.0 - node_prob.detach()) * edge_issue.detach() * sender_mask
        strength = float(max(0.0, min(1.0, trust_strength)))
        repair_alpha = strength * raw_repair_alpha
        candidate_messages = (
            (1.0 - repair_alpha) * received_messages + repair_alpha * repaired_messages
        )
        candidate_mask = (
            received_mask + repair_alpha * (1.0 - received_mask)
        ).clamp(0.0, 1.0) * sender_mask

        # A corrupted edge remains usable only to the extent that repair is confident.
        edge_usability = (
            (1.0 - edge_issue) + edge_issue * repair_confidence
        ).clamp(0.0, 1.0)
        gate_target = ((1.0 - node_prob.detach()) * edge_usability.detach()).clamp(0.0, 1.0)

        recovery_loss = zero
        recovery_raw = zero
        recovery_quality_target = torch.zeros_like(edge_issue)
        recovery_per_edge_error = torch.zeros_like(edge_issue)
        recovery_diagnostic_mask = torch.zeros_like(edge_issue)
        if (
            clean_messages is not None
            and node_attack_targets is not None
            and edge_attack_targets is not None
        ):
            drop = torch.zeros_like(edge_attack_targets) if drop_targets is None else drop_targets
            link_target = torch.maximum(edge_attack_targets, drop).clamp(0.0, 1.0)
            recovery_diagnostic_mask = (
                (1.0 - node_attack_targets.clamp(0.0, 1.0))
                * link_target
                * sender_mask
            )
            smooth = F.smooth_l1_loss(
                repaired_messages,
                clean_messages.detach(),
                reduction="none",
            ).mean(dim=-1, keepdim=True)
            cosine = 1.0 - F.cosine_similarity(
                repaired_messages,
                clean_messages.detach(),
                dim=-1,
                eps=1e-6,
            ).unsqueeze(-1)
            per_edge_error = smooth + 0.25 * cosine
            recovery_per_edge_error = per_edge_error.detach()
            recovery_quality_target = torch.exp(
                -per_edge_error.detach() / self.confidence_temperature
            ).clamp(0.0, 1.0)
            recovery_raw = self._masked_mean(per_edge_error, recovery_diagnostic_mask)
            gate_target = (
                (1.0 - node_attack_targets.clamp(0.0, 1.0))
                * ((1.0 - link_target) + link_target * recovery_quality_target)
            ).clamp(0.0, 1.0)
            if training:
                confidence_loss = F.binary_cross_entropy(
                    repair_confidence,
                    recovery_quality_target,
                    reduction="none",
                )
                confidence_raw = self._masked_mean(
                    confidence_loss, recovery_diagnostic_mask
                )
                recovery_loss = (
                    self.loss_weight * recovery_raw
                    + self.confidence_weight * confidence_raw
                )

        routing_useful_target = (gate_target * sender_mask).clamp(0.0, 1.0).detach()
        routing_harmful_target = (
            (1.0 - routing_useful_target) * sender_mask
        ).detach()
        valid_count = sender_mask.sum().clamp_min(1.0)
        drop_mask = availability_issue * sender_mask
        return {
            "candidate_messages": candidate_messages,
            "candidate_mask": candidate_mask,
            "repaired_messages": repaired_messages,
            "repair_confidence": repair_confidence,
            "repair_alpha": repair_alpha,
            "edge_usability": edge_usability,
            "gate_target": gate_target,
            "edge_issue": edge_issue,
            "routing_useful_target": routing_useful_target,
            "routing_harmful_target": routing_harmful_target,
            "recovery_quality_target": recovery_quality_target.detach(),
            "recovery_per_edge_error": recovery_per_edge_error,
            "recovery_diagnostic_mask": recovery_diagnostic_mask.detach(),
            "recovery_loss": recovery_loss,
            "recovery_raw": recovery_raw.detach(),
            "recovery_confidence_mean": (repair_confidence * sender_mask).sum() / valid_count,
            "recovery_active_ratio": (repair_alpha * sender_mask).sum() / valid_count,
            "recovered_drop_ratio": (repair_alpha * drop_mask).sum() / drop_mask.sum().clamp_min(1.0),
        }
