from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.vita.agent import VITAAgent
from src.vita.components import (
    FeatureEncoder, GatedResidualBlock, ReceiverThresholdRouter, TemporalSenderReputation,
    TrustConditionedMessageRecovery, TrustPredictor, VIBGATLayer,
)


class VITACommunication(nn.Module):
    """Reuse the active VITA primitives; no actor, critic, or policy loss is constructed."""

    _compute_utility = VITAAgent._compute_utility
    _compute_consistency_score = VITAAgent._compute_consistency_score
    _trust_loss = VITAAgent._trust_loss
    _zero_scalar = VITAAgent._zero_scalar
    _masked_mean = staticmethod(VITAAgent._masked_mean)

    def __init__(self, cfg, message_input_dim=None):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden_dim
        input_dim = cfg.obs_dim if message_input_dim is None else message_input_dim
        self.comm_encoder = FeatureEncoder(input_dim, h, recurrent=True,
                                           feature_normalization=cfg.use_feature_normalization,
                                           orthogonal=cfg.use_orthogonal, use_relu=cfg.use_relu, layer_n=cfg.layer_n)
        self.neighbor_norm = nn.LayerNorm(h)
        self.trust_predictor = TrustPredictor(h, cfg.action_dim, cfg.trust_gamma, pair_product=cfg.trust_pair_product)
        self.temporal_sender_reputation = TemporalSenderReputation(
            enable=cfg.enable_temporal_sender_reputation, mode=cfg.sender_reputation_mode,
            initial_attack_prob=cfg.reputation_initial_attack_prob,
            evidence_scale=cfg.reputation_evidence_scale, evidence_clip=cfg.reputation_evidence_clip)
        self.message_recovery = TrustConditionedMessageRecovery(
            h, h, enable=cfg.enable_message_recovery, mode=cfg.message_recovery_mode,
            loss_weight=cfg.message_recovery_loss_weight, confidence_weight=cfg.message_recovery_confidence_weight,
            confidence_temperature=cfg.message_recovery_confidence_temperature,
            damage_aware=cfg.enable_damage_aware_recovery,
            selection_margin=cfg.message_recovery_selection_margin,
            selection_temperature=cfg.message_recovery_selection_temperature)
        self.receiver_threshold_router = ReceiverThresholdRouter(
            h, enable=cfg.enable_receiver_threshold, min_threshold=cfg.receiver_threshold_min,
            max_threshold=cfg.receiver_threshold_max, temperature=cfg.receiver_threshold_temperature,
            topk_k=cfg.receiver_threshold_topk_k, recovery_aware=False)
        self.vib_gat = VIBGATLayer(h, h, cfg.kl_beta, cfg.attn_bias_coef, cfg.kl_free_bits,
                                 attention_only=cfg.attention_only, trust_attention_mode=cfg.trust_attention_mode)
        # VIB is bypassed: do not optimise unused compression/decompression parameters.
        for name, parameter in self.vib_gat.named_parameters():
            if not name.startswith(("query_proj.", "key_proj.", "value_proj.", "out_proj.", "bias_mlp.")):
                parameter.requires_grad_(False)
        self.comm_feat_norm = nn.Identity()
        self.comm_dropout = nn.Dropout(cfg.comm_dropout)
        self.residual = GatedResidualBlock(h)

    def encode(self, sender_inputs):
        b, n, d = sender_inputs.shape
        feat, _ = self.comm_encoder(sender_inputs.reshape(b * n, 1, d), None, None)
        return self.neighbor_norm(feat).reshape(b, n, -1)

    def _edge_attack_probability(self, logits):
        # The ablated edge head must not leak back into recovery or routing.
        return logits.sigmoid() if self.cfg.enable_edge_trust else torch.zeros_like(logits)

    def forward(self, context, received, sender_mask, received_mask, prior, gate_strength, labels=None, loss_valid=None):
        """Labels change only supervision, never posterior/routing/recovered features."""
        self.trust_strength = float(gate_strength)
        uncertainty = torch.zeros_like(received[..., :1])
        if gate_strength == 0 and labels is None:
            # During the audited gate warmup, alpha=0 and all trust multipliers
            # are exactly one. Reputation still advances, but its graph cannot
            # affect Q or an inactive auxiliary loss.
            with torch.no_grad():
                utility = self._compute_utility(context, received, uncertainty, prior, received_mask)
            comm, attention = self.vib_gat.aggregate_messages(
                context, received, received_mask, received_mask,
                recv_features=received, valid_mask=received_mask, return_debug=True)
            comm = self.comm_dropout(comm * (received_mask.sum(1) > 1e-6).to(comm.dtype))
            return comm, dict(posterior=utility[11], edge_prob=self._edge_attack_probability(utility[3]),
                              soft_gate=received_mask, attention=attention["edge_attention_weight"],
                              contribution=attention["edge_attention_weight"] * received_mask,
                              recovery_alpha=torch.zeros_like(received_mask), received=received), None
        utility = self._compute_utility(context, received, uncertainty, prior, received_mask)
        (trust_logits, node_logits, pre_logits, edge_logits, utility_logits, _, node_keep, _, _,
         consistency, _, posterior, _, _, _) = utility
        edge_prob = self._edge_attack_probability(edge_logits)
        supervised = labels is not None
        if supervised:
            loss_valid = torch.ones_like(sender_mask[:, :1]) if loss_valid is None else loss_valid
            labels = dict(labels, node=torch.where(loss_valid.bool(), labels["node"], torch.ones_like(labels["node"])))
        recovery = self.message_recovery(
            received, context, posterior, edge_prob, sender_mask, received_mask,
            trust_strength=gate_strength,
            clean_messages=None if labels is None else labels["clean"],
            node_attack_targets=None if labels is None else labels["node"],
            edge_attack_targets=None if labels is None else labels["edge"],
            drop_targets=None if labels is None else labels["drop"],
            training=supervised, collect_diagnostics=supervised)
        candidate = recovery["candidate_messages"]
        candidate_mask = recovery["candidate_mask"]
        usability = recovery["edge_usability"]
        threshold = self.receiver_threshold_router(
            torch.ones_like(context[:, :1]), context, node_keep.detach(), usability.detach(), candidate_mask,
            edge_issue=recovery["edge_issue"].detach(), repair_confidence=recovery["repair_confidence"].detach())
        gate = ((1 - gate_strength) * candidate_mask + gate_strength * threshold["soft_gate"]).clamp(0, 1)
        reliability = (node_keep * usability).clamp(1e-6, 1)
        attn_trust = ((1 - gate_strength) + gate_strength * reliability) * candidate_mask
        comm, debug = self.vib_gat.aggregate_messages(
            context, candidate, attn_trust, gate, recv_features=candidate,
            valid_mask=candidate_mask, return_debug=True)
        comm = self.comm_feat_norm(comm) * (gate.sum(dim=1) > 1e-6).to(comm.dtype)
        comm = self.comm_dropout(comm)
        diagnostics = dict(posterior=posterior, edge_prob=edge_prob, soft_gate=gate,
                           attention=debug["edge_attention_weight"],
                           contribution=debug["edge_attention_weight"] * gate,
                           recovery_alpha=recovery["repair_alpha"],
                           received=received, repaired=recovery["repaired_messages"])
        auxiliary = None
        if supervised:
            loss_sender_mask = sender_mask * loss_valid
            safe_count = ((1 - labels["node"]) * loss_sender_mask).sum()
            gate_bce = F.binary_cross_entropy(threshold["soft_gate"].clamp(1e-5, 1 - 1e-5),
                                             recovery["gate_target"].detach().clamp(0, 1), reduction="none")
            auxiliary = dict(trust_logits=trust_logits, node_logits=node_logits, preliminary_edge_logits=pre_logits,
                             malicious_logits=edge_logits, utility_logits=utility_logits,
                             mask=received_mask * loss_valid, labels={key: labels[key] for key in ("node", "edge")}, posterior=posterior,
                             recovery_sum=recovery["recovery_loss"] * safe_count, safe_count=safe_count,
                             gate_sum=(gate_bce * loss_sender_mask).sum(), gate_count=loss_sender_mask.sum())
        return comm, diagnostics, auxiliary

    def auxiliary_loss(self, rows, gate_strength):
        if not rows:
            return next(self.parameters()).sum() * 0
        def cat(key):
            return torch.cat([row[key] for row in rows], dim=0)
        mask = cat("mask")
        labels = {key: torch.cat([row["labels"][key] for row in rows], 0) for key in ("node", "edge")}
        edge_active = self.cfg.enable_edge_trust
        trust = self._trust_loss(cat("trust_logits"), cat("node_logits"),
                                 cat("preliminary_edge_logits") if edge_active else None,
                                 cat("malicious_logits"), cat("utility_logits"), None, neighbor_mask=mask,
                                 node_targets=labels["node"], edge_targets=labels["edge"] if edge_active else None,
                                 node_supervision_mask=mask, edge_supervision_mask=mask)
        brier = (mask.new_zeros(()) if self.temporal_sender_reputation.mode == "off" else
                 ((cat("posterior") - labels["node"]).square() * mask).sum() / mask.sum().clamp_min(1))
        recovery = sum(row["recovery_sum"] for row in rows) / sum(row["safe_count"] for row in rows).clamp_min(1)
        gate = sum(row["gate_sum"] for row in rows) / sum(row["gate_count"] for row in rows).clamp_min(1)
        return (trust.squeeze() + self.cfg.reputation_brier_weight * brier + recovery
                + self.cfg.receiver_threshold_supervision_weight * gate_strength * gate)
