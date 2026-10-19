from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class TrustConditionedMessageRecovery(nn.Module):
    """Repair transient link corruption while quarantining risky senders."""

    VALID_MODES = {
        "off",
        "reopen_only",
        "context",
        "consensus",
        "learned",
        "oracle",
        "oracle_drop",
        "oracle_perturb",
        "oracle_all",
        "learned_oracle_trigger",
        "oracle_quality_choice",
        "oracle_link_quality_choice",
    }

    def __init__(
        self,
        message_dim: int,
        context_dim: int,
        *,
        enable: bool = False,
        mode: str = "learned",
        loss_weight: float = 0.0,
        confidence_weight: float = 0.0,
        confidence_temperature: float = 0.5,
        damage_aware: bool = False,
        selection_margin: float = 0.05,
        selection_temperature: float = 0.1,
        sender_identity_dim: int = 0,
    ) -> None:
        super().__init__()
        self.enable = bool(enable)
        self.mode = self._validate_mode(mode)
        self.loss_weight = float(max(0.0, loss_weight))
        self.confidence_weight = float(max(0.0, confidence_weight))
        self.confidence_temperature = float(max(1e-4, confidence_temperature))
        self.damage_aware = bool(damage_aware)
        self.selection_margin = float(max(0.0, selection_margin))
        self.selection_temperature = float(max(1e-4, selection_temperature))
        if type(sender_identity_dim) is not int or sender_identity_dim < 0:
            raise ValueError("sender_identity_dim must be a non-negative integer")
        self.sender_identity_dim = sender_identity_dim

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
        self.raw_quality_head = (
            nn.Linear(hidden_dim, 1) if self.damage_aware else None
        )

        # Prefer an intact received message at initialization and introduce
        # reconstructed content only after its quality predictor is trained.
        nn.init.zeros_(self.message_head.weight)
        nn.init.zeros_(self.message_head.bias)
        nn.init.zeros_(self.confidence_head.weight)
        nn.init.constant_(self.confidence_head.bias, -1.5)
        if self.raw_quality_head is not None:
            nn.init.zeros_(self.raw_quality_head.weight)
            nn.init.constant_(self.raw_quality_head.bias, 1.5)
        if sender_identity_dim:
            original = self.recovery_net[0]
            # Preserve all existing weights and RNG; learn only the added conditioning columns.
            with torch.random.fork_rng(devices=[]):
                conditioned = nn.Linear(original.in_features + sender_identity_dim, hidden_dim)
            with torch.no_grad():
                conditioned.weight[:, :original.in_features].copy_(original.weight)
                conditioned.weight[:, original.in_features:].zero_()
                conditioned.bias.copy_(original.bias)
            self.recovery_net[0] = conditioned

    @classmethod
    def _validate_mode(cls, mode: str) -> str:
        normalized = str(mode).strip().lower()
        if normalized not in cls.VALID_MODES:
            raise ValueError(
                f"Unsupported message recovery mode {mode!r}; "
                f"expected one of {sorted(cls.VALID_MODES)}"
            )
        return normalized

    def set_mode(self, mode: str) -> None:
        self.mode = self._validate_mode(mode)

    @staticmethod
    def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return (values * mask).sum() / mask.sum().clamp_min(1.0)

    @staticmethod
    def _per_edge_error(
        messages: torch.Tensor,
        clean_messages: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        smooth = F.smooth_l1_loss(
            messages,
            clean_messages.detach(),
            reduction="none",
        ).mean(dim=-1, keepdim=True)
        cosine_similarity = F.cosine_similarity(
            messages,
            clean_messages.detach(),
            dim=-1,
            eps=1e-6,
        ).unsqueeze(-1)
        return smooth + 0.25 * (1.0 - cosine_similarity), cosine_similarity

    def _quality_from_error(self, error: torch.Tensor) -> torch.Tensor:
        return torch.exp(-error / self.confidence_temperature).clamp(0.0, 1.0)

    def _diagnostics(
        self,
        repaired_messages: torch.Tensor,
        received_messages: torch.Tensor,
        repair_alpha: torch.Tensor,
        sender_mask: torch.Tensor,
        clean_messages: torch.Tensor | None,
        node_attack_targets: torch.Tensor | None,
        edge_attack_targets: torch.Tensor | None,
        drop_targets: torch.Tensor | None,
    ) -> Dict[str, torch.Tensor]:
        zero = received_messages.new_zeros(())
        zeros = torch.zeros_like(sender_mask)
        if (
            clean_messages is None
            or node_attack_targets is None
            or edge_attack_targets is None
        ):
            return {
                "diagnostic_mask": zeros,
                "recovery_error": zeros,
                "corrupted_error": zeros,
                "cosine_similarity": zeros,
                "quality_target": zeros,
                "recovery_raw": zero,
                "corrupted_raw": zero,
                "normalized_gain": zero,
                "cosine_mean": zero,
                "activation_precision": zero,
                "false_activation_ratio": zero,
            }

        drop = torch.zeros_like(edge_attack_targets) if drop_targets is None else drop_targets
        link_target = torch.maximum(edge_attack_targets, drop).clamp(0.0, 1.0)
        diagnostic_mask = (
            (1.0 - node_attack_targets.clamp(0.0, 1.0))
            * link_target
            * sender_mask
        )
        recovery_error, cosine_similarity = self._per_edge_error(
            repaired_messages,
            clean_messages,
        )
        corrupted_error, _ = self._per_edge_error(
            received_messages,
            clean_messages,
        )
        recovery_raw = self._masked_mean(recovery_error, diagnostic_mask)
        corrupted_raw = self._masked_mean(corrupted_error, diagnostic_mask)
        has_diagnostic = (diagnostic_mask.sum() > 0).to(received_messages.dtype)
        normalized_gain = has_diagnostic * (
            1.0 - recovery_raw / corrupted_raw.clamp_min(1e-6)
        )
        cosine_mean = has_diagnostic * self._masked_mean(
            cosine_similarity,
            diagnostic_mask,
        )
        quality_target = torch.exp(
            -recovery_error.detach() / self.confidence_temperature
        ).clamp(0.0, 1.0)

        activation = repair_alpha * sender_mask
        activation_mass = activation.sum()
        has_activation = (activation_mass > 1e-6).to(received_messages.dtype)
        activation_precision = has_activation * (
            (activation * diagnostic_mask).sum() / activation_mass.clamp_min(1e-6)
        )
        false_activation_ratio = has_activation * (1.0 - activation_precision)
        return {
            "diagnostic_mask": diagnostic_mask.detach(),
            "recovery_error": recovery_error.detach(),
            "corrupted_error": corrupted_error.detach(),
            "cosine_similarity": cosine_similarity.detach(),
            "quality_target": quality_target.detach(),
            "recovery_raw": recovery_raw,
            "corrupted_raw": corrupted_raw.detach(),
            "normalized_gain": normalized_gain.detach(),
            "cosine_mean": cosine_mean.detach(),
            "activation_precision": activation_precision.detach(),
            "false_activation_ratio": false_activation_ratio.detach(),
        }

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
        collect_diagnostics: bool = True,
        prediction: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        repair_support: torch.Tensor | None = None,
        separated_routing: bool = False,
        sender_identity: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        if getattr(self, "sender_identity_dim", 0):
            expected = (*received_messages.shape[:-1], self.sender_identity_dim)
            if sender_identity is None or tuple(sender_identity.shape) != expected:
                raise ValueError(f"Sender-conditioned recovery requires identity shape {expected}")
            if prediction is not None:
                raise ValueError("Sender conditioning cannot be bypassed by an external prediction")
            sender_identity = sender_identity.detach().to(received_messages)
        sender_mask = torch.nan_to_num(sender_mask.float(), nan=0.0).clamp(0.0, 1.0)
        received_mask = torch.nan_to_num(received_mask.float(), nan=0.0).clamp(0.0, 1.0) * sender_mask
        node_prob = torch.nan_to_num(node_attack_prob.float(), nan=1.0).clamp(0.0, 1.0)
        edge_prob = torch.nan_to_num(edge_attack_prob.float(), nan=1.0).clamp(0.0, 1.0)
        availability_issue = (1.0 - received_mask).clamp(0.0, 1.0)
        edge_issue = (availability_issue + received_mask * edge_prob).clamp(0.0, 1.0)

        raw_quality_target = torch.zeros_like(edge_issue)
        if clean_messages is not None:
            raw_error, _ = self._per_edge_error(received_messages, clean_messages)
            raw_quality_target = received_mask * self._quality_from_error(
                raw_error.detach()
            )

        zero = received_messages.new_zeros(())
        if (not self.enable) or self.mode == "off" or received_messages.size(1) == 0:
            edge_usability = (1.0 - edge_issue).clamp(0.0, 1.0)
            raw_quality_pred = (
                received_mask * (1.0 - edge_prob.detach())
            ).clamp(0.0, 1.0)
            gate_target = (
                (1.0 - node_prob) * edge_usability * sender_mask
            ).clamp(0.0, 1.0)
            routing_useful_target = gate_target.detach()
            routing_harmful_target = (
                (1.0 - routing_useful_target) * sender_mask
            ).detach()
            diagnostics = (
                self._diagnostics(
                    received_messages,
                    received_messages,
                    torch.zeros_like(edge_issue),
                    sender_mask,
                    clean_messages,
                    node_attack_targets,
                    edge_attack_targets,
                    drop_targets,
                )
                if collect_diagnostics
                else self._diagnostics(
                    received_messages,
                    received_messages,
                    torch.zeros_like(edge_issue),
                    sender_mask,
                    None,
                    None,
                    None,
                    None,
                )
            )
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
                "recovery_quality_target": diagnostics["quality_target"],
                "raw_quality_target": raw_quality_target.detach(),
                "raw_quality_pred": raw_quality_pred.detach(),
                "recovery_per_edge_error": diagnostics["recovery_error"],
                "corrupted_recovery_per_edge_error": diagnostics["corrupted_error"],
                "recovery_cosine_similarity_per_edge": diagnostics["cosine_similarity"],
                "recovery_diagnostic_mask": diagnostics["diagnostic_mask"],
                "recovery_loss": zero,
                "recovery_raw": diagnostics["recovery_raw"].detach(),
                "corrupted_recovery_raw": diagnostics["corrupted_raw"],
                "recovery_normalized_gain": diagnostics["normalized_gain"],
                "recovery_cosine_similarity": diagnostics["cosine_mean"],
                "recovery_activation_precision": diagnostics["activation_precision"],
                "recovery_false_activation_ratio": diagnostics["false_activation_ratio"],
                "recovery_confidence_mean": zero,
                "recovery_active_ratio": zero,
                "recovered_drop_ratio": zero,
            }

        if prediction is None:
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
                [received_messages, consensus, context_message,
                 node_prob.detach(), edge_issue.detach(), received_mask], dim=-1)
            if self.sender_identity_dim:
                recovery_input = torch.cat((recovery_input, sender_identity), dim=-1)
            recovery_hidden = self.recovery_net(recovery_input)
            learned_repaired_messages = recovery_base + self.message_head(recovery_hidden)
            repair_confidence = torch.sigmoid(self.confidence_head(recovery_hidden)).clamp(1e-5, 1.0 - 1e-5)
            if self.raw_quality_head is None:
                raw_quality_score = (1.0 - edge_prob.detach()).clamp(1e-5, 1.0 - 1e-5)
            else:
                raw_quality_score = torch.sigmoid(
                    self.raw_quality_head(recovery_hidden)
                ).clamp(1e-5, 1.0 - 1e-5)
        else:
            learned_repaired_messages, repair_confidence, raw_quality_score = prediction
        raw_quality_pred = (received_mask * raw_quality_score).clamp(0.0, 1.0)
        effective_repair_quality = repair_confidence
        if separated_routing and repair_support is not None:
            # Support is a readiness feature, not a calibrated success probability.
            effective_repair_quality = repair_confidence * (repair_support > 1e-6).to(sender_mask.dtype)

        oracle_scope_mask = None
        oracle_quality_choice = False
        if self.mode == "reopen_only":
            repaired_messages = received_messages
        elif self.mode == "context":
            repaired_messages = context_message
        elif self.mode == "consensus":
            repaired_messages = recovery_base
        elif self.mode == "learned":
            repaired_messages = learned_repaired_messages
        elif self.mode == "oracle":
            if clean_messages is None:
                raise ValueError("Oracle recovery requires pre-link clean_messages.")
            repaired_messages = clean_messages.detach()
        elif self.mode in {
            "oracle_drop",
            "oracle_perturb",
            "oracle_all",
            "learned_oracle_trigger",
        }:
            if (
                clean_messages is None
                or node_attack_targets is None
                or edge_attack_targets is None
                or drop_targets is None
            ):
                raise ValueError(
                    f"{self.mode} requires clean messages and node/drop/perturb targets."
                )
            drop_target = drop_targets.clamp(0.0, 1.0)
            perturb_target = (
                edge_attack_targets.clamp(0.0, 1.0) * (1.0 - drop_target)
            )
            if self.mode == "oracle_drop":
                selected_link_target = drop_target
            elif self.mode == "oracle_perturb":
                selected_link_target = perturb_target
            else:  # Oracle-All and Learned+Oracle-Trigger cover all link attacks.
                selected_link_target = torch.maximum(drop_target, perturb_target)
            oracle_scope_mask = (
                (1.0 - node_attack_targets.clamp(0.0, 1.0))
                * selected_link_target
                * sender_mask
            ).detach()
            scoped_content = (
                learned_repaired_messages
                if self.mode == "learned_oracle_trigger"
                else clean_messages.detach()
            )
            repaired_messages = (
                oracle_scope_mask * scoped_content
                + (1.0 - oracle_scope_mask) * received_messages
            )
        elif self.mode in {"oracle_quality_choice", "oracle_link_quality_choice"}:
            if training:
                raise ValueError("Oracle quality choice is evaluation-only.")
            if (
                clean_messages is None
                or node_attack_targets is None
                or edge_attack_targets is None
                or drop_targets is None
            ):
                raise ValueError(
                    "Oracle quality choice requires clean messages and attack targets."
                )
            repaired_messages = learned_repaired_messages
            oracle_quality_choice = True
        else:  # pragma: no cover - guarded by mode validation.
            raise RuntimeError(f"Unhandled message recovery mode {self.mode!r}")

        strength = float(max(0.0, min(1.0, trust_strength)))
        if oracle_quality_choice:
            original_edge_issue = edge_issue
            original_repair_confidence = repair_confidence
            raw_error, _ = self._per_edge_error(received_messages, clean_messages)
            repaired_error, _ = self._per_edge_error(repaired_messages, clean_messages)
            closed_error, _ = self._per_edge_error(
                torch.zeros_like(received_messages), clean_messages
            )
            safe_sender = node_attack_targets.clamp(0.0, 1.0) < 0.5
            received = received_mask > 0.5
            choose_raw = received & (raw_error <= repaired_error) & (raw_error <= closed_error)
            choose_repaired = (
                ((~received) | (repaired_error < raw_error))
                & (repaired_error < closed_error)
            )
            choose_raw = choose_raw & safe_sender
            choose_repaired = choose_repaired & safe_sender
            repair_alpha = choose_repaired.to(received_messages.dtype) * sender_mask
            candidate_messages = (
                (1.0 - repair_alpha) * received_messages
                + repair_alpha * repaired_messages
            )
            candidate_mask = (
                choose_raw | choose_repaired
            ).to(received_messages.dtype) * sender_mask
            repair_confidence = repair_alpha
            edge_issue = 1.0 - candidate_mask
            edge_usability = candidate_mask
            if self.mode == "oracle_link_quality_choice":
                # Keep the ordinary routing weights; vary only link content or abstain.
                node_edge = ~safe_sender
                baseline_alpha = (
                    strength
                    * (1.0 - node_prob.detach())
                    * original_edge_issue.detach()
                    * sender_mask
                )
                baseline_message = (
                    (1.0 - baseline_alpha) * received_messages
                    + baseline_alpha * learned_repaired_messages
                )
                baseline_mask = (
                    received_mask + baseline_alpha * (1.0 - received_mask)
                ).clamp(0.0, 1.0) * sender_mask
                baseline_usability = (
                    (1.0 - original_edge_issue)
                    + original_edge_issue * original_repair_confidence
                ).clamp(0.0, 1.0)
                selected_available = (node_edge | choose_raw | choose_repaired).to(
                    received_messages.dtype
                )
                candidate_messages = torch.where(
                    node_edge.expand_as(candidate_messages), baseline_message, candidate_messages
                )
                candidate_mask = baseline_mask * selected_available
                repair_alpha = torch.where(node_edge, baseline_alpha, repair_alpha)
                repair_confidence = original_repair_confidence
                edge_issue = original_edge_issue
                edge_usability = baseline_usability * selected_available
        elif (
            oracle_scope_mask is None
            and self.damage_aware
            and self.mode == "learned"
        ):
            repair_preference = torch.sigmoid(
                (
                    repair_confidence
                    - raw_quality_pred
                    - self.selection_margin
                )
                / self.selection_temperature
            )
            repair_alpha = (
                strength
                * (1.0 - node_prob.detach())
                * edge_issue.detach()
                * repair_confidence
                * repair_preference
                * sender_mask
            )
        elif oracle_scope_mask is None:
            raw_repair_alpha = (
                (1.0 - node_prob.detach()) * edge_issue.detach() * sender_mask
            )
            repair_alpha = strength * raw_repair_alpha
        else:
            repair_alpha = strength * oracle_scope_mask
            # Scoped Oracle is a diagnostic upper bound with perfect trigger confidence.
            repair_confidence = oracle_scope_mask.clamp(0.0, 1.0)
        if repair_support is not None and not oracle_quality_choice:
            repair_alpha = repair_alpha * repair_support
        if separated_routing:
            if self.mode != "learned" or not self.damage_aware:
                raise ValueError('Separated routing supports damage-aware learned recovery only')
            available_support = torch.ones_like(sender_mask) if repair_support is None else repair_support
            can_repair = ((available_support > 1e-6) & (sender_mask > .5)).to(sender_mask.dtype)
            preference = torch.sigmoid((effective_repair_quality - raw_quality_pred - self.selection_margin)
                                      / self.selection_temperature)
            # Alpha changes observed content. Missing content is not a zero/repair mixture.
            repair_alpha = strength * (1 - node_prob.detach()) * edge_issue.detach() * preference * can_repair
            observed_candidate = (1 - repair_alpha) * received_messages + repair_alpha * repaired_messages
            candidate_messages = received_mask * observed_candidate + (1 - received_mask) * repaired_messages
            candidate_mask = sender_mask * torch.maximum(received_mask, can_repair * float(strength > 0))
            edge_usability = received_mask * ((1 - repair_alpha) * raw_quality_pred +
                                              repair_alpha * effective_repair_quality)
            edge_usability += (1 - received_mask) * effective_repair_quality
            gate_target = ((1 - node_prob.detach()) * edge_usability.detach()).clamp(0, 1)
        elif not oracle_quality_choice:
            candidate_messages = (
                (1.0 - repair_alpha) * received_messages + repair_alpha * repaired_messages
            )
            candidate_mask = (
                received_mask + repair_alpha * (1.0 - received_mask)
            ).clamp(0.0, 1.0) * sender_mask

            # A corrupted edge remains usable only to the extent that repair is confident.
            if self.damage_aware and self.mode == "learned":
                edge_usability = (
                    (1.0 - repair_alpha) * raw_quality_pred
                    + repair_alpha * repair_confidence
                ).clamp(0.0, 1.0)
            else:
                edge_usability = (
                    (1.0 - edge_issue) + edge_issue * repair_confidence
                ).clamp(0.0, 1.0)
        gate_target = ((1.0 - node_prob.detach()) * edge_usability.detach()).clamp(0.0, 1.0)

        diagnostics = self._diagnostics(
            repaired_messages,
            received_messages,
            repair_alpha,
            sender_mask,
            clean_messages if collect_diagnostics else None,
            node_attack_targets if collect_diagnostics else None,
            edge_attack_targets if collect_diagnostics else None,
            drop_targets if collect_diagnostics else None,
        )
        recovery_loss = zero
        recovery_raw = diagnostics["recovery_raw"]
        recovery_quality_target = diagnostics["quality_target"]
        recovery_diagnostic_mask = diagnostics["diagnostic_mask"]
        recovery_error_live = None
        if clean_messages is not None:
            recovery_error_live, _ = self._per_edge_error(
                repaired_messages, clean_messages
            )
            recovery_quality_target = self._quality_from_error(
                recovery_error_live.detach()
            )
        if clean_messages is not None and node_attack_targets is not None and edge_attack_targets is not None:
            drop = torch.zeros_like(edge_attack_targets) if drop_targets is None else drop_targets
            link_target = torch.maximum(edge_attack_targets, drop).clamp(0.0, 1.0)
            if self.damage_aware and self.mode == "learned":
                safe_sender_mask = (
                    (1.0 - node_attack_targets.clamp(0.0, 1.0))
                    * sender_mask
                )
                selected_quality_target = (
                    (1.0 - repair_alpha.detach()) * raw_quality_target
                    + repair_alpha.detach() * recovery_quality_target
                )
                if separated_routing:
                    selected_quality_target = (received_mask * selected_quality_target +
                                               (1 - received_mask) * recovery_quality_target)
                gate_target = (
                    safe_sender_mask * selected_quality_target
                ).clamp(0.0, 1.0)
            else:
                safe_sender_mask = recovery_diagnostic_mask
                gate_target = (
                    (1.0 - node_attack_targets.clamp(0.0, 1.0))
                    * ((1.0 - link_target) + link_target * recovery_quality_target)
                ).clamp(0.0, 1.0)
            if training:
                repair_quality_loss = F.binary_cross_entropy(
                    repair_confidence,
                    recovery_quality_target,
                    reduction="none",
                )
                raw_quality_loss = F.binary_cross_entropy(
                    raw_quality_score,
                    raw_quality_target,
                    reduction="none",
                )
                repair_quality_raw = self._masked_mean(
                    repair_quality_loss, safe_sender_mask
                )
                raw_quality_raw = self._masked_mean(
                    raw_quality_loss,
                    safe_sender_mask * received_mask,
                )
                confidence_raw = 0.5 * (repair_quality_raw + raw_quality_raw)
                reconstruction_raw = self._masked_mean(
                    recovery_error_live, safe_sender_mask
                )
                recovery_loss = (
                    self.loss_weight * reconstruction_raw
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
            "raw_quality_target": raw_quality_target.detach(),
            "raw_quality_pred": raw_quality_pred,
            "raw_quality_score": raw_quality_score,
            "effective_repair_quality": effective_repair_quality,
            "recovery_per_edge_error": diagnostics["recovery_error"],
            "corrupted_recovery_per_edge_error": diagnostics["corrupted_error"],
            "recovery_cosine_similarity_per_edge": diagnostics["cosine_similarity"],
            "recovery_diagnostic_mask": recovery_diagnostic_mask.detach(),
            "recovery_loss": recovery_loss,
            "recovery_raw": recovery_raw.detach(),
            "corrupted_recovery_raw": diagnostics["corrupted_raw"],
            "recovery_normalized_gain": diagnostics["normalized_gain"],
            "recovery_cosine_similarity": diagnostics["cosine_mean"],
            "recovery_activation_precision": diagnostics["activation_precision"],
            "recovery_false_activation_ratio": diagnostics["false_activation_ratio"],
            "recovery_confidence_mean": (repair_confidence * sender_mask).sum() / valid_count,
            "recovery_active_ratio": (repair_alpha * sender_mask).sum() / valid_count,
            "recovered_drop_ratio": (repair_alpha * drop_mask).sum() / drop_mask.sum().clamp_min(1.0),
        }
