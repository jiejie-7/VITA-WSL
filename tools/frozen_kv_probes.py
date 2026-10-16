"""Post-action Key/Value substitutions, never a deployed oracle policy."""
import torch
import torch.nn.functional as F
from frozen_causal_interventions import Metrics

MODES = ('clean_key', 'clean_value', 'clean_key_value')


def aggregate(agent, local, keys_peer, values_peer, valid, trust, gate, fixed=None):
    r, k, _ = keys_peer.shape
    heads, dim = agent.args.att_heads, agent.args.att_embed_dim
    values = agent.q_core.att.tovalues(torch.cat((local[:, None], values_peer), 1)).reshape(r, k+1, heads, dim)
    if fixed is None:
        queries = agent.q_core.att.toqueries(local).reshape(r, heads, dim)
        keys = agent.q_core.att.tokeys(torch.cat((local[:, None], keys_peer), 1)).reshape(r, k+1, heads, dim)
        logits = ((queries[:, None]/dim**.25)*(keys/dim**.25)).sum(-1)
        one = local.new_ones(r, 1, 1)
        if agent.args.recovery_interface == 'separated_v1':
            mask = torch.cat((one, valid), 1)
            token_gate = torch.cat((one, gate), 1)
            attention = logits.masked_fill((mask < .5) | (token_gate <= 0), -1e9).softmax(dim=1)
        else:
            if agent.cfg.trust_attention_mode == 'legacy_coupled':
                logits = logits + torch.cat((one, trust), 1).clamp(1e-6, 1).log()
                peer_mask = gate
            else:
                peer_mask = valid
            mask = torch.cat((one, peer_mask), 1)
            attention = logits.masked_fill(mask < 1e-6, -1e9).softmax(dim=1)*mask
            attention = attention/attention.sum(1, keepdim=True).clamp_min(1e-6)
        peer_attention, own_attention = attention[:, 1:], attention[:, :1]
    else:
        peer_attention, own_attention = fixed[1:]
    peer_weight = peer_attention*gate
    own_weight = own_attention
    if agent.args.recovery_interface == 'separated_v1':
        own_weight = own_weight + (peer_attention-peer_weight).sum(1, keepdim=True)
    if agent.args.recovery_interface == 'separated_v1':
        result = (peer_weight[..., None]*values[:, 1:]).sum(1) + own_weight[:, 0, :, None]*values[:, 0]
        result = torch.where((gate.sum(1, keepdim=True) == 0).reshape(r, 1, 1), values[:, 0], result)
    else:
        # Preserve legacy multiplication/reduction order, not just its algebra.
        attention = torch.cat((own_attention, peer_attention), 1)
        value_gate = torch.cat((local.new_ones(r, 1, 1), gate), 1)
        result = (attention[..., None]*values*value_gate[..., None]).sum(1)
    return result.reshape(r, heads*dim), peer_attention, own_attention


def intervention(agent, trace, clean, selected, mode):
    if mode not in MODES:
        raise ValueError(mode)
    candidate = trace['candidate']
    changed = torch.where(selected, clean, candidate)
    key = changed if mode in ('clean_key', 'clean_key_value') else candidate
    value = changed if mode in ('clean_value', 'clean_key_value') else candidate
    fixed = trace['aggregation'] if mode == 'clean_value' else None
    return aggregate(agent, trace['local'], key, value, trace['valid'], trace['trust'], trace['gate'], fixed)


def q_from(agent, pooled, hidden, shape):
    attention = F.relu(agent.q_core.fc2(pooled)).reshape(shape[0], shape[1], -1)
    return agent.q_core.fc3(torch.cat((hidden, attention), -1))


class ProbeMetrics(Metrics):
    def __init__(self):
        super().__init__()
        self.means = {}
        self.steps = 0

    def mean(self, name, value, mask):
        selected = value.detach()[mask.bool().expand_as(value)]
        if selected.numel():
            if not torch.isfinite(selected).all():
                raise AssertionError(name)
            row = self.means.setdefault(name, dict(sum=0., count=0))
            row['sum'] += selected.double().sum().item()
            row['count'] += selected.numel()

    def record(self, name, q, reference, available, active, base, trace, new_aggregation, selection):
        self.add(name, q, reference, available, active, base)
        target = reference.masked_fill(available == 0, -1e9).argmax(-1, keepdim=True)

        def margin(value):
            alternative = value.masked_fill(available == 0, -1e9).scatter(-1, target, -1e9).max(-1).values
            return value.gather(-1, target).squeeze(-1)-alternative

        self.mean(name+'.reference_margin_change', margin(q)-margin(base), active.bool())
        r, k, _ = trace['candidate'].shape
        receiver = active.reshape(r, 1, 1).bool()
        coefficient = new_aggregation[1]*trace['gate']
        original = trace['aggregation'][1]*trace['gate']
        self.mean(name+'.target_contribution_change', (coefficient-original).mean(-1, keepdim=True), selection & receiver)
        self.mean(name+'.other_peer_contribution_change', (coefficient-original).mean(-1, keepdim=True),
                  ~selection & receiver & trace['valid'].bool())

    def report(self):
        result = super().report()
        for row in result['action_probes'].values():
            row['net_correction_rate'] = (row['corrected_base']-row['newly_wrong_vs_base'])/max(row['count'], 1)
            row['q_softmax_kl'] = row['kl_sum']/max(row['count'], 1)
        result['means'] = {name:dict(row, mean=row['sum']/row['count']) for name,row in self.means.items()}
        result['environment_steps'] = self.steps
        result['definitions'] = dict(
            execution='Only unmodified PGD-attacked base actions are executed. All oracle substitutions run after action selection.',
            reference='Same-network no-current-wire-attack forward on the current attacked state and pre-action history/prior, not an optimal action or Clean episode.',
            single='Exactly one selected peer per receiver-step. Separate slots are counted as edge-time probes; node takes priority over drop/content.',
            cohorts='Active alive receivers with at least two legal actions and live valid target edges. node includes overlapping link events; drop/content exclude attacked senders.',
            joint='All node/drop/content damaged peer copies at that receiver are substituted simultaneously; one sample per eligible receiver-step.',
            key='Only projected target Key is substituted using uncorrupted augmented sender input; original Values, Gate, trust, availability, history and PGD directions are fixed. Attention is recomputed.',
            value='Only projected target Value is substituted. Original attention weights, Gate and separated local fallback coefficient are fixed.',
            key_value='Both projected target Key and Value are substituted; Gate, trust and candidate mask are fixed.',
            gain='Net reference-action corrections divided by eligible probes. Same-network proxy, not true decision quality or team-return improvement.',
            independence='Single-edge probes can repeat one receiver-state. Counts are not independent trajectories or additional evaluation episodes.',
            limitations='One training seed, one map, epsilon .8, five-step one-start PGD. Oracle improvements are not an implementable defense or evidence of trained-module effects.')
        return result
