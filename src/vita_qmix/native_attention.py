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
from .source_recovery import SourceConditionedRecovery
from .key_risk import risk_capped_logits
from .core_ablations import apply_module_ablation, recovery_only_forward, recovery_only_loss


class NativeMessageDefense(nn.Module):
    """VITA scalar defenses, with a wire-space decoder and a risk-only adapter."""

    _compute_utility = VITACommunication._compute_utility
    _compute_consistency_score = VITACommunication._compute_consistency_score
    _trust_loss = VITACommunication._trust_loss
    _zero_scalar = VITACommunication._zero_scalar
    _masked_mean = staticmethod(VITACommunication._masked_mean)
    auxiliary_loss = VITACommunication.auxiliary_loss
    _edge_attack_probability = VITACommunication._edge_attack_probability

    def __init__(self, cfg, message_dim, source_options=None, routing_options=None):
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
        self.source_options = source_options
        self.options = routing_options if routing_options is not None else source_options
        recovery_class = SourceConditionedRecovery if source_options is not None else TrustConditionedMessageRecovery
        self.message_recovery = recovery_class(
            message_dim, h, enable=cfg.enable_message_recovery, mode=cfg.message_recovery_mode,
            loss_weight=cfg.message_recovery_loss_weight,
            confidence_weight=(0. if self.options is not None and self.options.decision_quality
                               else cfg.message_recovery_confidence_weight),
            confidence_temperature=cfg.message_recovery_confidence_temperature,
            damage_aware=cfg.enable_damage_aware_recovery,
            selection_margin=cfg.message_recovery_selection_margin,
            selection_temperature=cfg.message_recovery_selection_temperature,
            sender_identity_dim=(self.options.n_agents if self.options is not None and
                                 getattr(self.options, 'recovery_sender_conditioning', False) else 0))
        self.receiver_threshold_router = ReceiverThresholdRouter(
            h, enable=cfg.enable_receiver_threshold, min_threshold=cfg.receiver_threshold_min,
            max_threshold=cfg.receiver_threshold_max, temperature=cfg.receiver_threshold_temperature,
            topk_k=cfg.receiver_threshold_topk_k, recovery_aware=False)
        if source_options is not None and source_options.residual_trust:
            size = 2 * source_options.att_heads * source_options.att_embed_dim + 2
            self.residual_adapter = nn.Sequential(nn.Linear(size, h), nn.LayerNorm(h))
            nn.init.zeros_(self.residual_adapter[0].weight)
            nn.init.zeros_(self.residual_adapter[0].bias)
        self.module_ablation = getattr(self.options, 'module_ablation', 'none')
        apply_module_ablation(self)

    def forward(self, context, received, sender_mask, received_mask, prior, gate_strength,
                labels=None, loss_valid=None, source=None, projections=None, decision_sample=False,
                sender_identity=None):
        self.trust_strength = float(gate_strength)
        if self.module_ablation == 'wo_trust':
            return recovery_only_forward(self, context, received, sender_mask, received_mask,
                                         gate_strength, labels, loss_valid, sender_identity=sender_identity)
        if received.shape[1] == 0:
            debug = dict(posterior=prior, edge_prob=torch.zeros_like(prior),
                         soft_gate=received_mask, recovery_alpha=torch.zeros_like(received_mask),
                         received=received)
            return received, received_mask, received_mask, received_mask, debug, None
        uncertainty = torch.zeros_like(received[..., :1])
        prediction, support = None, None
        risk_features = self.risk_adapter(received)
        reference_node, reference_edge = None, None
        if self.source_options is not None:
            if source is None:
                raise ValueError('Source-conditioned recovery requires receiver-local history')
            if self.source_options.source_reference_revision == 2:
                preliminary = self._compute_utility(context, risk_features, uncertainty, prior, received_mask)
                reference_node, reference_edge = preliminary[11], self._edge_attack_probability(preliminary[3])
            prediction, support = self.message_recovery.predict_source(
                context, received, sender_mask, received_mask, prior, source,
                self.source_options.history_max_age, self.source_options.source_reference_revision,
                reference_node, reference_edge)
            if self.source_options.residual_trust:
                if projections is None:
                    raise ValueError('Residual trust requires the current attention projections')
                repaired = prediction[0]
                residuals = []
                for projection in projections:
                    residuals.append(F.linear(received - repaired.detach(), projection.weight.detach(), None))
                features = torch.cat((*residuals, support.detach(),
                                      source['age'] / self.source_options.history_max_age), -1)
                risk_features = risk_features + self.residual_adapter(features.detach())
        if gate_strength == 0 and labels is None:
            with torch.no_grad():
                utility = self._compute_utility(context, risk_features,
                                                uncertainty, prior, received_mask)
            debug = dict(posterior=utility[11], edge_prob=self._edge_attack_probability(utility[3]),
                         soft_gate=received_mask, recovery_alpha=torch.zeros_like(received_mask),
                         received=received)
            if self.options is not None and self.options.recovery_interface == 'separated_v1':
                debug.update(candidate=received, candidate_mask=received_mask, attention_trust=received_mask)
            return received, received_mask, received_mask, received_mask, debug, None

        utility = self._compute_utility(context, risk_features,
                                        uncertainty, prior, received_mask)
        (trust_logits, node_logits, pre_logits, edge_logits, utility_logits, _, node_keep, _, _,
         _, _, posterior, _, _, _) = utility
        edge_prob = self._edge_attack_probability(edge_logits)
        supervised = labels is not None
        if supervised:
            loss_valid = torch.ones_like(sender_mask[:, :1]) if loss_valid is None else loss_valid
            labels = dict(labels, node=torch.where(loss_valid.bool(), labels['node'],
                                                   torch.ones_like(labels['node'])))
        separated = self.options is not None and self.options.recovery_interface == 'separated_v1'
        recovery = self.message_recovery(
            received, context, posterior, edge_prob, sender_mask, received_mask,
            trust_strength=gate_strength,
            clean_messages=None if labels is None else labels['clean'],
            node_attack_targets=None if labels is None else labels['node'],
            edge_attack_targets=None if labels is None else labels['edge'],
            drop_targets=None if labels is None else labels['drop'],
            training=supervised, collect_diagnostics=supervised,
            prediction=prediction, repair_support=support, separated_routing=separated,
            sender_identity=sender_identity)
        candidate, candidate_mask = recovery['candidate_messages'], recovery['candidate_mask']
        usability = recovery['edge_usability']
        threshold = self.receiver_threshold_router(
            torch.ones_like(context[:, :1]), context, node_keep.detach(), usability.detach(),
            candidate_mask, edge_issue=recovery['edge_issue'].detach(),
            repair_confidence=recovery['repair_confidence'].detach())
        reliability = (node_keep * usability).clamp(1e-6, 1)
        if separated:
            defended_gate = (node_keep * usability * threshold['soft_gate']).clamp(0, 1)
            gate = ((1 - gate_strength) * received_mask + gate_strength * defended_gate).clamp(0, 1)
        else:
            defended_gate = threshold['soft_gate']
            gate = ((1 - gate_strength) * candidate_mask + gate_strength * defended_gate).clamp(0, 1)
        attn_trust = ((1 - gate_strength) + gate_strength * reliability) * candidate_mask
        debug = dict(posterior=posterior, edge_prob=edge_prob, soft_gate=gate,
                     recovery_alpha=recovery['repair_alpha'], received=received,
                     repaired=recovery['repaired_messages'])
        if self.source_options is not None:
            debug.update(source_support=support, source_age=source['age'],
                         raw_quality=recovery['raw_quality_score'],
                         repair_quality=recovery['repair_confidence'],
                         candidate_mask=candidate_mask, attention_trust=attn_trust)
        if separated or (self.options is not None and self.options.decision_quality):
            debug.update(candidate=candidate, candidate_mask=candidate_mask, attention_trust=attn_trust,
                         raw_quality=recovery['raw_quality_score'],
                         repair_quality=recovery['repair_confidence'],
                         source_support=(torch.ones_like(sender_mask) if support is None else support))
        auxiliary = None
        if supervised:
            loss_sender_mask = sender_mask * loss_valid
            safe_count = ((1 - labels['node']) * loss_sender_mask).sum()
            gate_target = recovery['gate_target'].detach()
            decision = self.options is not None and self.options.decision_quality
            if decision:
                alpha = recovery['repair_alpha'].detach()
                gate_target = (1 - labels['node']) * (
                    (1 - alpha) * recovery['raw_quality_pred'].detach() +
                    alpha * recovery['repair_confidence'].detach())
                if separated:
                    gate_target = (received_mask * gate_target + (1 - received_mask) *
                                   (1 - labels['node']) * recovery['effective_repair_quality'].detach())
            gate_bce = F.binary_cross_entropy(defended_gate.clamp(1e-5, 1 - 1e-5),
                                              gate_target.clamp(0, 1), reduction='none')
            auxiliary = dict(trust_logits=trust_logits, node_logits=node_logits,
                             preliminary_edge_logits=pre_logits, malicious_logits=edge_logits,
                             utility_logits=utility_logits, mask=received_mask * loss_valid,
                             labels={key: labels[key] for key in ('node', 'edge')}, posterior=posterior,
                             recovery_sum=recovery['recovery_loss'] * safe_count, safe_count=safe_count,
                             gate_sum=(gate_bce * loss_sender_mask).sum(), gate_count=loss_sender_mask.sum())
            if decision:
                auxiliary.update(gate_prediction=defended_gate,
                                 repair_quality=recovery['repair_confidence'],
                                 raw_quality=recovery['raw_quality_score'],
                                 repair_alpha=recovery['repair_alpha'], loss_sender_mask=loss_sender_mask,
                                 node_target=labels['node'])
                if decision_sample:
                    # Preserve the reconstruction gradient to local context, but let
                    # the new teacher objective update the decoder, not its Q backbone.
                    detached_prediction = None
                    detached_support = support
                    if self.source_options is not None:
                        detached_prediction, detached_support = self.message_recovery.predict_source(
                            context.detach(), received, sender_mask, received_mask, prior, source,
                            self.source_options.history_max_age, self.source_options.source_reference_revision,
                            None if reference_node is None else reference_node.detach(),
                            None if reference_edge is None else reference_edge.detach())
                    detached = self.message_recovery(
                        received, context.detach(), posterior.detach(), edge_prob.detach(), sender_mask,
                        received_mask, trust_strength=gate_strength, collect_diagnostics=False,
                        prediction=detached_prediction, repair_support=detached_support,
                        separated_routing=separated)
                    auxiliary.update(decision_repaired=detached['repaired_messages'],
                                     decision_raw_quality=detached['raw_quality_score'],
                                     decision_repair_quality=detached['repair_confidence'])
        return candidate, candidate_mask, attn_trust, gate, debug, auxiliary

    def auxiliary_loss(self, rows, gate_strength):
        if self.module_ablation == 'wo_trust':
            return recovery_only_loss(self, rows)
        original = VITACommunication.auxiliary_loss(self, rows, gate_strength)
        selected = [row for row in rows if 'decision_sum' in row]
        if not selected:
            return original
        count = sum(row['decision_count'] for row in selected).clamp_min(1.)
        return original + sum(row['decision_sum'] for row in selected) / count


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
            self.communication = NativeMessageDefense(cfg, self.message_dim,
                                                      args if args.source_recovery else None, routing_options=args)

    def init_hidden(self):
        return self.q_core.init_hidden()

    def communication_architecture(self):
        result = dict(version=2, backbone='native_qmix_att', message_input='augmented',
                    message_input_dim=self.message_dim, wire_space='augmented_input_v1',
                    fusion='native_concat', attention_heads=self.args.att_heads,
                    attention_embed_dim=self.args.att_embed_dim, self_token='local_unattacked',
                    risk_dim=self.cfg.hidden_dim, dropout=0.0,
                    attention_mode=self.cfg.trust_attention_mode)
        if self.args.source_recovery:
            result.update(version=3, recovery='source_conditioned_v1',
                          decision_quality=self.args.decision_quality, residual_trust=self.args.residual_trust,
                          history_rate=self.args.history_rate, history_max_age=self.args.history_max_age)
        if self.args.recovery_interface != 'legacy' or self.args.source_reference_revision == 2:
            result.update(version=4, recovery_interface=self.args.recovery_interface,
                          source_recovery=self.args.source_recovery,
                          source_reference_revision=self.args.source_reference_revision,
                          decision_quality=self.args.decision_quality, residual_trust=self.args.residual_trust,
                          aggregation=('single_peer_gate_with_local_mass_fallback_v1'
                                       if self.args.recovery_interface == 'separated_v1'
                                       else 'legacy_gate_renormalization_v1'))
        if self.args.key_risk_policy != 'none':
            result.update(version=5, key_risk_policy=self.args.key_risk_policy,
                          key_risk_schedule='shared_gate_strength_v1',
                          key_risk_warmup='linear_logit_interpolation_v1')
        if self.args.module_ablation != 'none':
            result.update(version=6, module_ablation=self.args.module_ablation,
                          ablation_semantics='whole_module_removal_v1',
                          key_risk_policy=self.args.key_risk_policy,
                          active_modules=dict(trust=self.args.module_ablation != 'wo_trust',
                                              recovery=self.args.module_ablation != 'wo_recovery',
                                              key_cap=self.args.key_risk_policy != 'none'))
        if getattr(self.args, 'auxiliary_gradient_route', 'joint') != 'joint':
            result.update(auxiliary_gradient_route=self.args.auxiliary_gradient_route,
                          full_vita_defense=self.args.module_ablation == 'none')
        if getattr(self.args, 'recovery_sender_conditioning', False):
            result.update(version=7, recovery_sender_conditioning='receiver_known_sender_onehot_v1',
                          sender_identity_dim=self.args.n_agents)
        return result

    def decision_supervision(self, local, target_hidden, received, repaired, valid, observed,
                             source_support, auxiliary, labels, available, teacher, timestep, background):
        """Controlled target-use probe in the target teacher's actual defended background."""
        opts = self.args
        if timestep % opts.decision_sample_stride:
            auxiliary['decision_sum'] = repaired.sum() * 0.
            auxiliary['decision_count'] = repaired.new_zeros(())
            return
        r, k, _ = received.shape
        safe = auxiliary['loss_sender_mask'].squeeze(-1).bool() & (labels['node'].squeeze(-1) < .5)
        damaged = safe & ((labels['drop'] + labels['edge']).squeeze(-1) > .5)
        selected_set = torch.where(damaged.any(-1, keepdim=True), damaged, safe)
        eligible = selected_set.any(-1) & (available.sum(-1) >= 2)
        order = (torch.arange(k, device=received.device)[None] - timestep // opts.decision_sample_stride) % k
        index = order.expand(r, -1).masked_fill(~selected_set, k + 1).argmin(-1)
        rows = torch.arange(r, device=received.device)
        selected = torch.zeros_like(valid).scatter(1, index[:, None, None], 1.)
        clean = labels['clean'].detach()
        original_tokens = background['candidate'].detach()
        original_mask = background['candidate_mask'].detach()
        original_gate = background['soft_gate'].detach()
        original_trust = background['attention_trust'].detach()

        def q_for(target, target_mask):
            tokens = original_tokens * (1 - selected) + target * selected
            mask = original_mask * (1 - selected) + target_mask * selected
            # Standardize only the probed edge to unit use; never reopen other edges.
            gate = original_gate * (1 - selected) + target_mask * selected
            trust = original_trust * (1 - selected) + target_mask * selected
            att, _, _ = teacher.aggregate(local.detach(), tokens, mask, trust, gate)
            att = F.relu(teacher.q_core.fc2(att))
            return teacher.q_core.fc3(torch.cat((target_hidden.detach(), att), -1))

        with torch.no_grad():
            reference_q = q_for(clean, valid)
            greedy = reference_q.masked_fill(~available.bool(), -1e9).argmax(-1, keepdim=True)
            ref_relative = reference_q - reference_q.gather(-1, greedy)
            alternative = reference_q.masked_fill(~available.bool(), -1e9).scatter(-1, greedy, -1e9).max(-1).values
            margin = reference_q.gather(-1, greedy).squeeze(-1) - alternative
            scale = (ref_relative.abs() * available).sum(-1) / available.sum(-1).clamp_min(1.)
            scale = scale.clamp_min(1e-3)
            reliability = (margin / scale).clamp(0, 1.) * eligible
            raw_q = q_for(received.detach(), observed)
        repaired_q = q_for(repaired, (source_support > 1e-6).to(valid.dtype) * valid)

        def quality(q):
            relative = q - q.gather(-1, greedy)
            error = ((relative - ref_relative).abs() * available).max(-1).values / scale
            return torch.exp(-error).clamp(1e-5, 1 - 1e-5)

        raw_target = quality(raw_q).detach()
        repair_target = quality(repaired_q).detach()
        repair_target *= (source_support[rows, index, 0] > 1e-6).to(repair_target.dtype)
        repair_target = repair_target.clamp(1e-5, 1 - 1e-5)
        raw_prediction = auxiliary['decision_raw_quality'][rows, index, 0]
        repair_prediction = auxiliary['decision_repair_quality'][rows, index, 0]
        quality_loss = .5 * (F.binary_cross_entropy(raw_prediction, raw_target, reduction='none') +
                            F.binary_cross_entropy(repair_prediction, repair_target, reduction='none'))
        alternative = repaired_q.masked_fill(~available.bool(), -1e9).scatter(-1, greedy, -1e9).max(-1).values
        restored_margin = repaired_q.gather(-1, greedy).squeeze(-1) - alternative
        margin_loss = ((margin - restored_margin) / scale).clamp_min(0.)
        selected_repaired, selected_clean = repaired[rows, index], clean[rows, index]
        kv_loss = repaired.new_zeros(r)
        for projection in (teacher.q_core.att.tokeys, teacher.q_core.att.tovalues):
            predicted = projection(selected_repaired)
            target = projection(selected_clean).detach()
            kv_loss += F.smooth_l1_loss(predicted, target, reduction='none').mean(-1)
        per_row = (opts.decision_quality_weight * quality_loss +
                   opts.decision_margin_weight * margin_loss + opts.decision_kv_weight * kv_loss)
        auxiliary['decision_sum'] = (per_row * reliability).sum()
        auxiliary['decision_count'] = reliability.sum().detach()
        auxiliary['quality_gain_sum'] = ((repair_target - raw_target) * eligible).sum().detach()
        auxiliary['quality_sample_count'] = eligible.sum().detach()
        # Unselected edges retain node-label quarantine and predicted candidate quality;
        # selected safe edges get a teacher label. None of these labels change execution.
        raw_labels = auxiliary['raw_quality'].detach() * observed
        repair_labels = auxiliary['repair_quality'].detach()
        raw_labels = raw_labels.scatter(1, index[:, None, None], raw_target[:, None, None] * observed[rows, index, :])
        repair_labels = repair_labels.scatter(1, index[:, None, None], repair_target[:, None, None])
        alpha = auxiliary['repair_alpha'].detach()
        target_gate = (1 - auxiliary['node_target']) * ((1 - alpha) * raw_labels + alpha * repair_labels)
        if self.args.recovery_interface == 'separated_v1':
            target_gate = observed * target_gate + (1 - observed) * (
                1 - auxiliary['node_target']) * repair_labels * (source_support > 1e-6)
        gate_loss = F.binary_cross_entropy(auxiliary['gate_prediction'].clamp(1e-5, 1 - 1e-5),
                                           target_gate.clamp(0, 1), reduction='none')
        auxiliary['gate_sum'] = (gate_loss * auxiliary['loss_sender_mask']).sum()

    def aggregate(self, local, candidate, valid, attn_trust, gate, *,
                  node_risk=None, key_strength=None):
        r, k, _ = candidate.shape
        heads, dim = self.args.att_heads, self.args.att_embed_dim
        tokens = torch.cat((local[:, None], candidate), dim=1)
        queries = self.q_core.att.toqueries(local).reshape(r, heads, dim)
        keys = self.q_core.att.tokeys(tokens).reshape(r, k + 1, heads, dim)
        values = self.q_core.att.tovalues(tokens).reshape(r, k + 1, heads, dim)
        logits = ((queries[:, None] / dim ** .25) * (keys / dim ** .25)).sum(-1)
        if self.args.key_risk_policy != 'none':
            if key_strength is None:
                raise ValueError('The Key risk cap requires explicit scheduled strength')
            logits = risk_capped_logits(logits, node_risk, key_strength)
        one = local.new_ones((r, 1, 1))
        if self.args.recovery_interface == 'separated_v1':
            structural_mask = torch.cat((one, valid), 1)
            token_gate = torch.cat((one, gate), 1)
            attention = logits.masked_fill((structural_mask < .5) | (token_gate <= 0), -1e9).softmax(dim=1)
            peer = attention[:, 1:] * gate
            dropped_mass = (attention[:, 1:] - peer).sum(1, keepdim=True)
            own = attention[:, :1] + dropped_mass
            result = (peer[..., None] * values[:, 1:]).sum(1) + own[:, 0, :, None] * values[:, 0]
            all_closed = (gate.sum(1, keepdim=True) == 0).reshape(r, 1, 1)
            result = torch.where(all_closed, values[:, 0], result)
            return result.reshape(r, heads * dim), attention[:, 1:], attention[:, :1]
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
                supervise=False, kind='seen_random_joint', override=None, teacher=None):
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
            sender_identity = None
            if getattr(self.args, 'recovery_sender_conditioning', False):
                # Transport sender indices are local routing metadata, not attack labels.
                sender_identity = F.one_hot(data['neighbor_ids'], num_classes=n).to(inputs.dtype)
                sender_identity = sender_identity.reshape(b * n, k, n)
            candidate, mask, reliability, gate, debug, aux = self.communication(
                context, flatten(received), flatten(valid), flatten(received_mask), flatten(prior),
                schedules['gate'], supervision, loss_valid,
                source=({key: flatten(value) for key, value in data['source_history'].items()}
                        if self.args.source_recovery else None),
                projections=(core.att.tokeys, core.att.tovalues),
                sender_identity=sender_identity,
                decision_sample=(supervise and self.args.decision_quality and teacher is not None and
                                 teacher[3] % self.args.decision_sample_stride == 0))
            if supervise and self.args.decision_quality and aux is not None:
                if teacher is None:
                    raise ValueError('Decision supervision requires the frozen target Q teacher')
                target_agent, target_hidden, available, timestep, background = teacher
                self.decision_supervision(local, target_hidden.reshape(b * n, -1), flatten(received),
                                          aux.get('decision_repaired', debug['repaired']), flatten(valid), flatten(received_mask),
                                          debug['source_support'], aux, supervision,
                                          available.reshape(b * n, -1), target_agent, timestep,
                                          {key: flatten(value) for key, value in background.items()})
            key_options = {}
            if self.args.key_risk_policy != 'none':
                key_options = dict(node_risk=debug['posterior'], key_strength=schedules['gate'])
                debug['key_risk_strength'] = torch.full_like(debug['posterior'], schedules['gate'])
            att, weights, self_weights = self.aggregate(local, candidate, mask, reliability, gate,
                                                       **key_options)
            if strength < 1:
                att = (1 - strength) * core.att.tovalues(local) + strength * att
            debug.update(attention=weights.mean(-1, keepdim=True),
                         contribution=weights.mean(-1, keepdim=True) * gate,
                         attention_per_head=weights, contribution_per_head=weights * gate)
            diagnostics = {key: value.reshape(b, n, k, value.shape[-1]) for key, value in debug.items()}
            diagnostics['received_mask'] = received_mask
            diagnostics['self_attention_per_head'] = self_weights.reshape(b, n, 1, -1)
            if self.args.recovery_interface == 'separated_v1':
                effective_self = ((1 - strength) + strength *
                                  (self_weights + (weights * (1 - gate)).sum(1, keepdim=True)))
                diagnostics['contribution'] = diagnostics['contribution'] * strength
                diagnostics['contribution_per_head'] = diagnostics['contribution_per_head'] * strength
                diagnostics['self_contribution_per_head'] = effective_self.reshape(b, n, 1, -1)
        att = F.relu(core.fc2(att), inplace=True).reshape(b, n, -1)
        q = core.fc3(torch.cat((h, att), -1))
        return q, h, diagnostics, aux
