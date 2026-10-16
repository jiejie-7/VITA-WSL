"""Offline content/routing interventions for legacy and separated aggregation."""
from contextlib import contextmanager
import torch
from vita_qmix.events import gather_senders
from vita_qmix.native_attention import NativeMessageDefense, NativeAttentionVITAQAgent
from src.vita.components.trust_conditioned_message_recovery import TrustConditionedMessageRecovery
from frozen_causal_interventions import Metrics as ActionMetrics

MODES = ('base', 'no_recovery', 'raw_value_fixed_attention', 'raw_link_value_fixed_attention',
         'clean_link_value_fixed_attention', 'raw_kv_fixed_gate')
EPISODE_MODES = ('base', 'no_recovery')


class Frame:
    def __init__(self, inputs, data, baseline=None):
        b, n, k = data['neighbor_ids'].shape
        self.clean = gather_senders(inputs, data['neighbor_ids']).reshape(b*n, k, -1)
        truth = data['episode_node_mask'].squeeze(-1)[:, None].expand(-1, n, -1)
        self.node = truth.gather(2, data['neighbor_ids'])[..., None].reshape(b*n, k, 1)
        self.edge, self.drop = (data[key].reshape(b*n, k, 1).clone() for key in ('edge_corrupt', 'edge_drop'))
        self.valid = (data['neighbor_mask'] * data['valid'].reshape(b, 1, 1, 1)).reshape(b*n, k, 1)
        self.baseline, self.output, self.aggregation = baseline, None, None
        self.utility, self.recovery, self.arguments = None, None, None
        self.mode = 'base'


def fixed_value(agent, local, peer, gate, aggregation):
    """Use actual baseline coefficients, including separated local fallback mass."""
    _, weights, own = aggregation
    r, k, _ = peer.shape
    h, d = agent.args.att_heads, agent.args.att_embed_dim
    values = agent.q_core.att.tovalues(torch.cat((local[:, None], peer), 1)).reshape(r, k+1, h, d)
    peer_weight = weights * gate
    if agent.args.recovery_interface == 'separated_v1':
        own_weight = own + (weights - peer_weight).sum(1, keepdim=True)
    else:
        own_weight = own
    result = (peer_weight[..., None] * values[:, 1:]).sum(1) + own_weight[:, 0, :, None] * values[:, 0]
    return result.reshape(r, h*d), weights, own


class Hooks:
    def __init__(self):
        self.current, self.installed = None, False
        self.original = (NativeMessageDefense.forward, NativeMessageDefense._compute_utility,
                         TrustConditionedMessageRecovery.forward, NativeAttentionVITAQAgent.aggregate)

    @contextmanager
    def active(self, frame, mode):
        previous = self.current
        frame.mode, self.current = mode, frame
        try:
            yield frame
        finally:
            self.current = previous

    def install(self):
        if self.installed:
            raise RuntimeError('Hooks already installed')
        hooks = self
        original_forward, original_utility, original_recovery, original_aggregate = self.original

        def utility(module, *args, **kwargs):
            result = original_utility(module, *args, **kwargs)
            if hooks.current is not None:
                hooks.current.utility = result
            return result

        def recovery(module, *args, **kwargs):
            result = original_recovery(module, *args, **kwargs)
            if hooks.current is not None:
                hooks.current.recovery = result
            return result

        def defense(module, *args, **kwargs):
            frame = hooks.current
            if frame is None:
                return original_forward(module, *args, **kwargs)
            if kwargs.get('labels') is not None or (len(args) > 6 and args[6] is not None):
                raise AssertionError('Interventions are frozen execution only')
            if frame.mode == 'base':
                frame.arguments = args
                result = original_forward(module, *args, **kwargs)
            else:
                base = frame.baseline
                if base is None or base.output is None:
                    raise AssertionError('Missing same-state baseline')
                candidate, mask, trust, gate, debug, aux = base.output
                candidate, mask, trust, gate = [x.clone() for x in (candidate, mask, trust, gate)]
                debug = {key: value.clone() for key, value in debug.items()}
                if frame.mode == 'no_recovery':
                    context, received, sender_mask, observed, _, strength = base.arguments[:6]
                    if base.utility is None or base.recovery is None:
                        raise AssertionError('Full-strength decoder/risk diagnostics are required')
                    keep = base.utility[6]
                    mask = sender_mask * observed
                    usability = base.recovery['raw_quality_pred']
                    router = module.receiver_threshold_router(
                        torch.ones_like(context[:, :1]), context, keep.detach(), usability.detach(), mask,
                        edge_issue=base.recovery['edge_issue'].detach(),
                        repair_confidence=torch.zeros_like(mask))
                    if module.options.recovery_interface == 'separated_v1':
                        defended = (keep * usability * router['soft_gate']).clamp(0, 1)
                        gate = ((1-strength)*observed + strength*defended).clamp(0, 1)
                    else:
                        gate = ((1-strength)*mask + strength*router['soft_gate']).clamp(0, 1)
                    reliability = (keep * usability).clamp(1e-6, 1)
                    trust = ((1-strength) + strength*reliability) * mask
                    candidate = received
                    debug.update(recovery_alpha=torch.zeros_like(mask), soft_gate=gate,
                                 candidate=candidate, candidate_mask=mask, attention_trust=trust,
                                 repair_quality=torch.zeros_like(mask))
                elif frame.mode == 'raw_kv_fixed_gate':
                    candidate = debug['received']
                elif frame.mode not in ('raw_value_fixed_attention', 'raw_link_value_fixed_attention',
                                        'clean_link_value_fixed_attention'):
                    raise ValueError(frame.mode)
                result = candidate, mask, trust, gate, debug, aux
            frame.output = result
            return result

        def aggregate(agent, local, candidate, valid, trust, gate):
            frame = hooks.current
            if frame is not None and 'fixed_attention' in frame.mode:
                base = frame.baseline
                peer = base.output[4]['received'] if frame.mode.startswith('raw') else frame.clean
                if 'link_value' in frame.mode:
                    scope = (frame.valid > .5) & (frame.node < .5) & ((frame.drop > .5) | (frame.edge > .5))
                    peer = torch.where(scope, peer, base.output[0])
                result = fixed_value(agent, local, peer, gate, base.aggregation)
            else:
                result = original_aggregate(agent, local, candidate, valid, trust, gate)
            if frame is not None:
                frame.aggregation = result
            return result

        NativeMessageDefense.forward = defense
        NativeMessageDefense._compute_utility = utility
        TrustConditionedMessageRecovery.forward = recovery
        NativeAttentionVITAQAgent.aggregate = aggregate
        self.installed = True

    def restore(self):
        (NativeMessageDefense.forward, NativeMessageDefense._compute_utility,
         TrustConditionedMessageRecovery.forward, NativeAttentionVITAQAgent.aggregate) = self.original
        self.installed = False


class Metrics(ActionMetrics):
    def __init__(self):
        super().__init__()
        self.means = {}

    def mean(self, name, value, mask):
        selected = value.detach()[mask.bool().expand_as(value)]
        if selected.numel():
            if not torch.isfinite(selected).all():
                raise AssertionError(name)
            row = self.means.setdefault(name, dict(sum=0., count=0))
            row['sum'] += selected.double().sum().item()
            row['count'] += selected.numel()

    def observe(self, frame, results, reference, available, active):
        for mode, result in results.items():
            self.add(mode, result[0], reference, available, active, results['base'][0])
        eligible = active.reshape(-1, 1, 1).bool()
        valid = frame.valid.bool() & eligible
        safe_link = valid & (frame.node < .5) & ((frame.drop > .5) | (frame.edge > .5))
        groups = dict(normal=valid & (frame.node < .5) & (frame.drop < .5) & (frame.edge < .5),
                      node_attacked=valid & (frame.node > .5),
                      drop=valid & (frame.node < .5) & (frame.drop > .5),
                      content=valid & (frame.node < .5) & (frame.drop < .5) & (frame.edge > .5))
        error = TrustConditionedMessageRecovery._per_edge_error
        raw_error = error(frame.output[4]['received'], frame.clean)[0]
        mixed_error = error(frame.output[0], frame.clean)[0]
        for name, mask in groups.items():
            self.mean(name+'.raw_error', raw_error, mask)
            self.mean(name+'.candidate_error', mixed_error, mask)
            self.mean(name+'.candidate_gain', raw_error-mixed_error, mask)
            self.mean(name+'.alpha', frame.output[4]['recovery_alpha'], mask)
            gate = frame.output[3]
            contribution = frame.aggregation[1].mean(-1, keepdim=True) * gate
            self.mean(name+'.base.gate', gate, mask)
            self.mean(name+'.base.contribution', contribution, mask)
        if 'raw_link_value_fixed_attention' not in results:
            return
        count = safe_link.sum(1).squeeze(-1).reshape(active.shape)
        gain = ((raw_error-mixed_error)*safe_link).sum(1).squeeze(-1).reshape(active.shape)/count.clamp_min(1)
        selected = (count > 0) & active.bool()
        target = reference.masked_fill(available == 0, -1e9).argmax(-1)
        raw_ok = results['raw_link_value_fixed_attention'][0].masked_fill(available == 0, -1e9).argmax(-1) == target
        full_ok = results['base'][0].masked_fill(available == 0, -1e9).argmax(-1) == target
        for key, condition in dict(receiver_steps=selected, error_improved=selected & (gain > 0),
                                   improved_but_action_harmed=selected & (gain > 0) & raw_ok & ~full_ok,
                                   improved_and_action_helped=selected & (gain > 0) & ~raw_ok & full_ok,
                                   action_helped=selected & ~raw_ok & full_ok,
                                   action_harmed=selected & raw_ok & ~full_ok).items():
            self.recovery[key] = self.recovery.get(key, 0) + int(condition.sum())

    def report(self):
        result = super().report()
        result['means'] = {key: dict(value, mean=value['sum']/value['count']) for key, value in self.means.items()}
        result['definitions'].update(
            reference='Same-network no-current-wire-attack Q forward on the current attacked state and fixed history; neither an optimal action nor a Clean episode.',
            recovery_pair='Only normal-sender damaged-link Values are changed to received Values; actual baseline attention, Gate, availability, and separated local fallback mass are fixed.',
            no_recovery='Frozen intervention: no reconstructed content or missing-edge reopening; retain predicted node risk and learned raw-message quality, recompute the trained router. Decoder computation is retained to obtain raw quality, not for content use.',
            means='Active live decision receiver edges, excluding unavailable/single-legal-action receiver steps; edge-time weighted.',
            episode_pairing='Same evaluation seed and initial worker seed list; different policies can diverge in episode/reset and attack-event schedules. Exact event/history matching applies only to within-step probes.',
            limitations='One training seed; disabling content in trained weights is not a separately trained module ablation. Proxy Q/action agreement is not team return improvement.')
        return result
