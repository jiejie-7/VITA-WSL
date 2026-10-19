"""Whole-module ablations; attack labels remain auxiliary supervision only."""
from __future__ import annotations

import torch
from torch import nn

from src.vita.components.trust_conditioned_message_recovery import TrustConditionedMessageRecovery


class NoMessageRecovery(TrustConditionedMessageRecovery):
    """The existing disabled wire path, without decoder or quality-head parameters."""

    def __init__(self, confidence_temperature):
        nn.Module.__init__(self)
        self.enable = False
        self.mode = 'off'
        self.confidence_temperature = confidence_temperature

    def forward(self, *args, **kwargs):
        if self.enable or self.mode != 'off':
            raise AssertionError('Ablated recovery cannot be re-enabled')
        output = super().forward(*args, **kwargs)
        output.update(raw_quality_score=output['raw_quality_pred'],
                      effective_repair_quality=output['repair_confidence'])
        return output


def apply_module_ablation(defense):
    # Construct the original modules first so retained modules keep identical RNG initialization.
    if defense.module_ablation == 'wo_recovery':
        defense.message_recovery = NoMessageRecovery(defense.cfg.message_recovery_confidence_temperature)
    elif defense.module_ablation == 'wo_trust':
        defense.risk_adapter = None
        defense.trust_predictor = None
        defense.temporal_sender_reputation = None
        defense.receiver_threshold_router = None


def recovery_only_forward(defense, context, received, sender_mask, received_mask,
                          gate_strength, labels, loss_valid, sender_identity=None):
    zeros = torch.zeros_like(sender_mask)
    if received.shape[1] == 0 or (gate_strength == 0 and labels is None):
        debug = dict(posterior=zeros, edge_prob=zeros, soft_gate=received_mask,
                     recovery_alpha=zeros, received=received, repaired=received,
                     candidate=received, candidate_mask=received_mask, attention_trust=received_mask,
                     raw_quality=received_mask, repair_quality=zeros, source_support=sender_mask)
        return received, received_mask, received_mask, received_mask, debug, None
    supervised = labels is not None
    if supervised:
        loss_valid = torch.ones_like(sender_mask[:, :1]) if loss_valid is None else loss_valid
        labels = dict(labels, node=torch.where(loss_valid.bool(), labels['node'], torch.ones_like(labels['node'])))
    # Without risk inference, recovery receives neutral node/link risks. In particular,
    # observed corruption loses its risk trigger; physical packet absence is still known.
    recovery = defense.message_recovery(
        received, context, zeros, zeros, sender_mask, received_mask,
        trust_strength=gate_strength, separated_routing=True,
        clean_messages=None if labels is None else labels['clean'],
        node_attack_targets=None if labels is None else labels['node'],
        edge_attack_targets=None if labels is None else labels['edge'],
        drop_targets=None if labels is None else labels['drop'],
        training=supervised, collect_diagnostics=supervised, sender_identity=sender_identity)
    candidate, mask = recovery['candidate_messages'], recovery['candidate_mask']
    usability = recovery['edge_usability']
    gate = ((1 - gate_strength) * received_mask + gate_strength * usability).clamp(0, 1)
    reliability = ((1 - gate_strength) + gate_strength * usability) * mask
    debug = dict(posterior=zeros, edge_prob=zeros, soft_gate=gate,
                 recovery_alpha=recovery['repair_alpha'], received=received,
                 repaired=recovery['repaired_messages'], candidate=candidate,
                 candidate_mask=mask, attention_trust=reliability,
                 raw_quality=recovery['raw_quality_score'], repair_quality=recovery['repair_confidence'],
                 source_support=sender_mask)
    auxiliary = None
    if supervised:
        safe_count = ((1 - labels['node']) * sender_mask * loss_valid).sum()
        auxiliary = dict(recovery_sum=recovery['recovery_loss'] * safe_count, safe_count=safe_count)
    return candidate, mask, reliability, gate, debug, auxiliary


def recovery_only_loss(defense, rows):
    if not rows:
        return next(defense.parameters()).sum() * 0
    return sum(row['recovery_sum'] for row in rows) / sum(row['safe_count'] for row in rows).clamp_min(1.)
