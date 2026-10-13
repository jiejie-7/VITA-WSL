from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from modules.agents.atten_rnn_agent import ATTRNNAgent

from src.vita.components import (
    ReceiverThresholdRouter, TemporalSenderReputation,
    TrustConditionedMessageRecovery, TrustPredictor,
)
from .communication import VITACommunication
from .events import transport


class NativeMessageDefense(nn.Module):
    """VITA scalar defenses, with a wire-space decoder and a risk-only adapter."""

    _compute_utility = VITACommunication._compute_utility
    _compute_consistency_score = VITACommunication._compute_consistency_score
    _trust_loss = VITACommunication._trust_loss
    _zero_scalar = VITACommunication._zero_scalar
    _masked_mean = staticmethod(VITACommunication._masked_mean)
    auxiliary_loss = VITACommunication.auxiliary_loss
    _edge_attack_probability = VITACommunication._edge_attack_probability

    def __init__(self, cfg, message_dim):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden_dim
        self.risk_adapter = nn.Sequential(nn.Linear(message_dim, h), nn.LayerNorm(h))
        self.trust_predictor = TrustPredictor(h, cfg.action_dim, cfg.trust_gamma,
                                              pair_product=cfg.trust_pair_product)
        self.temporal_sender_reputation = TemporalSenderReputation(
            enable=cfg.enable_temporal_sender_reputation, mode=cfg.sender_reputation_mode,
            initial_attack_prob=cfg.reputation_initial_attack_prob,
            evidence_scale=cfg.reputation_evidence_scale, evidence_clip=cfg.reputation_evidence_clip)
        self.message_recovery = TrustConditionedMessageRecovery(
            message_dim, h, enable=cfg.enable_message_recovery, mode=cfg.message_recovery_mode,
            loss_weight=cfg.message_recovery_loss_weight,
            confidence_weight=cfg.message_recovery_confidence_weight,
            confidence_temperature=cfg.message_recovery_confidence_temperature,
            damage_aware=cfg.enable_damage_aware_recovery,
            selection_margin=cfg.message_recovery_selection_margin,
            selection_temperature=cfg.message_recovery_selection_temperature)
        self.receiver_threshold_router = ReceiverThresholdRouter(
            h, enable=cfg.enable_receiver_threshold, min_threshold=cfg.receiver_threshold_min,
            max_threshold=cfg.receiver_threshold_max, temperature=cfg.receiver_threshold_temperature,
            topk_k=cfg.receiver_threshold_topk_k, recovery_aware=False)

    def forward(self, context, received, sender_mask, received_mask, prior, gate_strength,
                labels=None, loss_valid=None):
        self.trust_strength = float(gate_strength)
        if received.shape[1] == 0:
            debug = dict(posterior=prior, edge_prob=torch.zeros_like(prior),
                         soft_gate=received_mask, recovery_alpha=torch.zeros_like(received_mask),
                         received=received)
            return received, received_mask, received_mask, received_mask, debug, None
        uncertainty = torch.zeros_like(received[..., :1])
        if gate_strength == 0 and labels is None:
            with torch.no_grad():
                utility = self._compute_utility(context, self.risk_adapter(received),
                                                uncertainty, prior, received_mask)
            debug = dict(posterior=utility[11], edge_prob=self._edge_attack_probability(utility[3]),
                         soft_gate=received_mask, recovery_alpha=torch.zeros_like(received_mask),
                         received=received)
            return received, received_mask, received_mask, received_mask, debug, None

        utility = self._compute_utility(context, self.risk_adapter(received),
                                        uncertainty, prior, received_mask)
        (trust_logits, node_logits, pre_logits, edge_logits, utility_logits, _, node_keep, _, _,
         _, _, posterior, _, _, _) = utility
        edge_prob = self._edge_attack_probability(edge_logits)
        supervised = labels is not None
        if supervised:
            loss_valid = torch.ones_like(sender_mask[:, :1]) if loss_valid is None else loss_valid
            labels = dict(labels, node=torch.where(loss_valid.bool(), labels['node'],
                                                   torch.ones_like(labels['node'])))
        recovery = self.message_recovery(
            received, context, posterior, edge_prob, sender_mask, received_mask,
            trust_strength=gate_strength,
            clean_messages=None if labels is None else labels['clean'],
            node_attack_targets=None if labels is None else labels['node'],
            edge_attack_targets=None if labels is None else labels['edge'],
            drop_targets=None if labels is None else labels['drop'],
            training=supervised, collect_diagnostics=supervised)
        candidate, candidate_mask = recovery['candidate_messages'], recovery['candidate_mask']
        usability = recovery['edge_usability']
        threshold = self.receiver_threshold_router(
            torch.ones_like(context[:, :1]), context, node_keep.detach(), usability.detach(),
            candidate_mask, edge_issue=recovery['edge_issue'].detach(),
            repair_confidence=recovery['repair_confidence'].detach())
        gate = ((1 - gate_strength) * candidate_mask + gate_strength * threshold['soft_gate']).clamp(0, 1)
        reliability = (node_keep * usability).clamp(1e-6, 1)
        attn_trust = ((1 - gate_strength) + gate_strength * reliability) * candidate_mask
        debug = dict(posterior=posterior, edge_prob=edge_prob, soft_gate=gate,
                     recovery_alpha=recovery['repair_alpha'], received=received,
                     repaired=recovery['repaired_messages'])
        auxiliary = None
        if supervised:
            loss_sender_mask = sender_mask * loss_valid
            safe_count = ((1 - labels['node']) * loss_sender_mask).sum()
            gate_bce = F.binary_cross_entropy(threshold['soft_gate'].clamp(1e-5, 1 - 1e-5),
                                              recovery['gate_target'].detach().clamp(0, 1), reduction='none')
            auxiliary = dict(trust_logits=trust_logits, node_logits=node_logits,
                             preliminary_edge_logits=pre_logits, malicious_logits=edge_logits,
                             utility_logits=utility_logits, mask=received_mask * loss_valid,
                             labels={key: labels[key] for key in ('node', 'edge')}, posterior=posterior,
                             recovery_sum=recovery['recovery_loss'] * safe_count, safe_count=safe_count,
                             gate_sum=(gate_bce * loss_sender_mask).sum(), gate_count=loss_sender_mask.sum())
        return candidate, candidate_mask, attn_trust, gate, debug, auxiliary


class NativeAttentionVITAQAgent(nn.Module):
    """Native ATTRNNAgent Q path; only transmitted peer copies are defended."""

    def __init__(self, input_shape, args, cfg):
        super().__init__()
        self.args, self.cfg = args, cfg
        self.q_core = ATTRNNAgent(input_shape, args)
        self.message_input_dim = self.message_dim = input_shape
        # Extra defenses must not shift the native core/mixer initialization RNG.
        with torch.random.fork_rng(devices=[]):
            self.context_projection = nn.Linear(args.rnn_hidden_dim, cfg.hidden_dim)
            self.communication = NativeMessageDefense(cfg, self.message_dim)

    def init_hidden(self):
        return self.q_core.init_hidden()

    def communication_architecture(self):
        return dict(version=2, backbone='native_qmix_att', message_input='augmented',
                    message_input_dim=self.message_dim, wire_space='augmented_input_v1',
                    fusion='native_concat', attention_heads=self.args.att_heads,
                    attention_embed_dim=self.args.att_embed_dim, self_token='local_unattacked',
                    risk_dim=self.cfg.hidden_dim, dropout=0.0,
                    attention_mode=self.cfg.trust_attention_mode)

    def aggregate(self, local, candidate, valid, attn_trust, gate):
        r, k, _ = candidate.shape
        heads, dim = self.args.att_heads, self.args.att_embed_dim
        tokens = torch.cat((local[:, None], candidate), dim=1)
        queries = self.q_core.att.toqueries(local).reshape(r, heads, dim)
        keys = self.q_core.att.tokeys(tokens).reshape(r, k + 1, heads, dim)
        values = self.q_core.att.tovalues(tokens).reshape(r, k + 1, heads, dim)
        logits = ((queries[:, None] / dim ** .25) * (keys / dim ** .25)).sum(-1)
        one = local.new_ones((r, 1, 1))
        if self.cfg.trust_attention_mode == 'legacy_coupled':
            logits = logits + torch.cat((one, attn_trust), 1).clamp(1e-6, 1).log()
            peer_mask = gate
        else:
            peer_mask = valid
        # The local token is outside the communication budget and is never gated.
        token_mask = torch.cat((one, peer_mask), 1)
        logits = logits.masked_fill(token_mask < 1e-6, -1e9)
        attention = logits.softmax(dim=1) * token_mask
        attention = attention / attention.sum(1, keepdim=True).clamp_min(1e-6)
        value_gate = torch.cat((one, gate), 1)
        result = (attention[..., None] * values * value_gate[..., None]).sum(1)
        return result.reshape(r, heads * dim), attention[:, 1:], attention[:, :1]

    def forward(self, inputs, hidden, obs=None, data=None, prior=None, schedules=None,
                supervise=False, kind='seen_random_joint', override=None):
        b, n, d = inputs.shape
        core = self.q_core
        h = core.rnn(F.relu(core.fc1(inputs.reshape(-1, d)), inplace=True),
                     hidden.reshape(-1, self.args.rnn_hidden_dim)).reshape(b, n, -1)
        local = inputs.reshape(b * n, d)
        diagnostics, aux = None, None
        strength = schedules['comm'] if self.args.communication else 0.0
        if strength <= 0:
            att = core.att.tovalues(local)
        else:
            k = data['neighbor_ids'].shape[-1]
            received, received_mask, labels = transport(inputs, data, kind, override)
            valid = data['neighbor_mask'] * data['valid'].reshape(b, 1, 1, 1)
            received_mask = received_mask * data['valid'].reshape(b, 1, 1, 1)
            flatten = lambda value: value.reshape(b * n, k, value.shape[-1])
            context = self.context_projection(h).reshape(b * n, -1)
            supervision = {key: flatten(value) for key, value in labels.items()} if supervise else None
            loss_valid = data.get('loss_valid', data['valid']).reshape(b, 1, 1, 1)
            loss_valid = loss_valid.expand(b, n, 1, 1).reshape(b * n, 1, 1)
            candidate, mask, reliability, gate, debug, aux = self.communication(
                context, flatten(received), flatten(valid), flatten(received_mask), flatten(prior),
                schedules['gate'], supervision, loss_valid)
            att, weights, self_weights = self.aggregate(local, candidate, mask, reliability, gate)
            if strength < 1:
                att = (1 - strength) * core.att.tovalues(local) + strength * att
            debug.update(attention=weights.mean(-1, keepdim=True),
                         contribution=weights.mean(-1, keepdim=True) * gate,
                         attention_per_head=weights, contribution_per_head=weights * gate)
            diagnostics = {key: value.reshape(b, n, k, value.shape[-1]) for key, value in debug.items()}
            diagnostics['received_mask'] = received_mask
            diagnostics['self_attention_per_head'] = self_weights.reshape(b, n, 1, -1)
        att = F.relu(core.fc2(att), inplace=True).reshape(b, n, -1)
        q = core.fc3(torch.cat((h, att), -1))
        return q, h, diagnostics, aux
