"""Offline interventions only. Never import this module in training."""
from contextlib import contextmanager
import torch
import torch.nn.functional as F
from vita_qmix.events import gather_senders
from vita_qmix.native_attention import NativeMessageDefense, NativeAttentionVITAQAgent

MODES = ('base', 'oracle_risk', 'oracle_isolate', 'oracle_node_restore', 'raw_value_fixed_attention',
         'clean_value_fixed_attention', 'raw_kv_fixed_gate', 'clean_kv_fixed_gate',
         'clean_transport')
EPISODE_MODES = tuple(x for x in MODES if 'fixed_attention' not in x)


class Intervention:
    def __init__(self, inputs, data, baseline=None):
        b, n, k = data['neighbor_ids'].shape
        self.clean = gather_senders(inputs, data['neighbor_ids']).reshape(b*n, k, -1)
        truth = data['episode_node_mask'].squeeze(-1)[:, None].expand(-1, n, -1)
        self.node = truth.gather(2, data['neighbor_ids'])[..., None].reshape(b*n, k, 1)
        self.edge = data['edge_corrupt'].reshape(b*n, k, 1)
        self.drop = data['edge_drop'].reshape(b*n, k, 1)
        self.valid = (data['neighbor_mask'] * data['valid'].reshape(b, 1, 1, 1)).reshape(b*n, k, 1)
        self.baseline = baseline
        self.output, self.aggregation = None, None
        self.mode = 'base'


class Hooks:
    def __init__(self):
        self.current = None
        self.original = (NativeMessageDefense.forward, NativeMessageDefense._compute_utility,
                         NativeMessageDefense._edge_attack_probability, NativeAttentionVITAQAgent.aggregate)

    @contextmanager
    def active(self, frame, mode):
        previous = self.current
        frame.mode = mode
        self.current = frame
        try:
            yield frame
        finally:
            self.current = previous

    def install(self):
        hooks = self
        original_forward, original_utility, original_edge, original_aggregate = self.original

        def utility(module, *args, **kwargs):
            out = original_utility(module, *args, **kwargs)
            frame = hooks.current
            if frame is not None and frame.mode == 'oracle_risk':
                out = list(out)
                out[6], out[11] = 1-frame.node, frame.node
                out = tuple(out)
            return out

        def edge(module, logits):
            frame = hooks.current
            if frame is not None and frame.mode == 'oracle_risk':
                return frame.edge
            return original_edge(module, logits)

        def defense(module, *args, **kwargs):
            frame = hooks.current
            if frame is None:
                return original_forward(module, *args, **kwargs)
            assert kwargs.get('labels') is None and (len(args) < 7 or args[6] is None)
            mode = frame.mode
            if mode == 'oracle_risk' or mode == 'base' or mode == 'clean_transport':
                result = original_forward(module, *args, **kwargs)
            else:
                if frame.baseline is None:
                    raise AssertionError('Intervention needs same-state baseline')
                candidate, mask, trust, gate, debug, aux = frame.baseline.output
                candidate, mask, trust, gate = [x.clone() for x in (candidate, mask, trust, gate)]
                debug = {key: value.clone() for key, value in debug.items()}
                if mode == 'oracle_isolate':
                    keep = 1-frame.node
                    mask, trust, gate = mask*keep, trust*keep, gate*keep
                    debug['soft_gate'] = gate
                elif mode == 'oracle_node_restore':
                    restore = (frame.node > .5) & (frame.valid > .5)
                    candidate = torch.where(restore, frame.clean, candidate)
                    mask, trust, gate = [torch.where(restore, torch.ones_like(x), x)
                                         for x in (mask, trust, gate)]
                    debug['soft_gate'] = gate
                elif mode == 'raw_kv_fixed_gate':
                    candidate = debug['received']
                elif mode == 'clean_kv_fixed_gate':
                    candidate = frame.clean
                elif mode not in ('raw_value_fixed_attention', 'clean_value_fixed_attention'):
                    raise ValueError(mode)
                result = candidate, mask, trust, gate, debug, aux
            frame.output = result
            return result

        def aggregate(agent, local, candidate, valid, trust, gate):
            frame = hooks.current
            if frame is not None and frame.mode in ('raw_value_fixed_attention', 'clean_value_fixed_attention'):
                _, weights, own = frame.baseline.aggregation
                peer = (frame.baseline.output[4]['received'] if frame.mode.startswith('raw') else frame.clean)
                tokens = torch.cat((local[:, None], peer), 1)
                r, h, d = local.shape[0], agent.args.att_heads, agent.args.att_embed_dim
                values = agent.q_core.att.tovalues(tokens).reshape(r, tokens.shape[1], h, d)
                all_weights = torch.cat((own, weights), 1)
                gates = torch.cat((gate.new_ones(r, 1, 1), gate), 1)
                result = (all_weights[..., None]*values*gates[..., None]).sum(1).reshape(r, h*d)
                output = result, weights, own
            else:
                output = original_aggregate(agent, local, candidate, valid, trust, gate)
            if frame is not None:
                frame.aggregation = output
            return output

        NativeMessageDefense.forward = defense
        NativeMessageDefense._compute_utility = utility
        NativeMessageDefense._edge_attack_probability = edge
        NativeAttentionVITAQAgent.aggregate = aggregate

    def restore(self):
        (NativeMessageDefense.forward, NativeMessageDefense._compute_utility,
         NativeMessageDefense._edge_attack_probability, NativeAttentionVITAQAgent.aggregate) = self.original


class Metrics:
    def __init__(self):
        self.rows = {}
        self.recovery = {}
        self.neighbors = dict(edges=0, no_other_safe_observed=0, one_or_more_other_safe_observed=0)

    def add(self, name, q, reference, avail, valid, base=None):
        q = q.masked_fill(avail == 0, -1e9)
        reference = reference.masked_fill(avail == 0, -1e9)
        target = reference.argmax(-1, keepdim=True)
        chosen = q.argmax(-1, keepdim=True)
        wrong = (chosen != target).squeeze(-1)
        row = self.rows.setdefault(name, dict(count=0, flips=0, reference_q_gap_sum=0., kl_sum=0.,
                                             corrected_base=0, newly_wrong_vs_base=0))
        mask = valid.bool()
        row['count'] += int(mask.sum())
        row['flips'] += int((wrong & mask).sum())
        gap = (reference.gather(-1, target)-reference.gather(-1, chosen)).squeeze(-1)
        kl = F.kl_div(F.log_softmax(q, -1), F.softmax(reference, -1), reduction='none').sum(-1)
        row['reference_q_gap_sum'] += float(gap[mask].sum())
        row['kl_sum'] += float(kl[mask].sum())
        if base is not None:
            base_wrong = (base.masked_fill(avail == 0, -1e9).argmax(-1, keepdim=True) != target).squeeze(-1)
            row['corrected_base'] += int((base_wrong & ~wrong & mask).sum())
            row['newly_wrong_vs_base'] += int((~base_wrong & wrong & mask).sum())

    def recovery_pairs(self, base_frame, qs, reference, avail, valid):
        from src.vita.components.trust_conditioned_message_recovery import TrustConditionedMessageRecovery
        f = base_frame
        debug = f.output[4]
        mask = (f.valid > .5) & (f.node < .5) & ((f.drop > .5) | (f.edge > .5))
        mixed = f.output[0]
        raw = debug['received']
        raw_error = TrustConditionedMessageRecovery._per_edge_error(raw, f.clean)[0]
        mixed_error = TrustConditionedMessageRecovery._per_edge_error(mixed, f.clean)[0]
        count = mask.sum(1).squeeze(-1).reshape(valid.shape)
        gain = ((raw_error-mixed_error)*mask).sum(1).squeeze(-1).reshape(valid.shape)/count.clamp_min(1)
        selected = (count > 0) & valid.bool()
        target = reference.masked_fill(avail == 0, -1e9).argmax(-1)
        raw_ok = qs['raw_value_fixed_attention'].masked_fill(avail == 0, -1e9).argmax(-1) == target
        full_ok = qs['base'].masked_fill(avail == 0, -1e9).argmax(-1) == target
        row = self.recovery
        for key, condition in dict(receiver_steps=selected, error_improved=selected & (gain > 0),
                                   improved_but_action_harmed=selected & (gain > 0) & raw_ok & ~full_ok,
                                   improved_and_action_helped=selected & (gain > 0) & ~raw_ok & full_ok,
                                   action_helped=selected & ~raw_ok & full_ok,
                                   action_harmed=selected & raw_ok & ~full_ok).items():
            row[key] = row.get(key, 0) + int(condition.sum())
        safe = (f.valid > .5) & (f.node < .5) & (f.drop < .5) & (f.edge < .5)
        other_count = safe.sum(1, keepdim=True)-safe.long()
        self.neighbors['edges'] += int(mask.sum())
        self.neighbors['no_other_safe_observed'] += int((mask & (other_count == 0)).sum())
        self.neighbors['one_or_more_other_safe_observed'] += int((mask & (other_count > 0)).sum())

    def report(self):
        return dict(action_probes={k:dict(v, flip_rate=v['flips']/max(v['count'], 1),
                                        reference_q_gap=v['reference_q_gap_sum']/max(v['count'], 1))
                                  for k, v in self.rows.items()},
                    recovery_decision_pairs=self.recovery, recovery_information=self.neighbors,
                    definitions=dict(reference='Full no-current-attack forward on the same state and fixed history; not an optimal-action oracle.',
                                     recovery_pair='Full vs raw Value with identical Full attention weights, availability and gates.',
                                     error='Smooth-L1 + .25*(1-cosine), normal-sender damaged edges only.',
                                     information='Offline truth: other currently received, non-node/non-content-corrupted peers; excludes target edge.',
                                     q_gap='Reference-network Q gap, not actual return regret.'))
