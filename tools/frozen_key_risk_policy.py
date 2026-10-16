"""One frozen-only, predicted-risk Key-routing trial; no oracle inputs."""
import torch
from vita_qmix.native_attention import NativeAttentionVITAQAgent, NativeMessageDefense

POLICIES = ('none', 'node_odds_cap')


def cap_logits(logits, node_risk):
    if logits.ndim != 3 or node_risk.shape != (logits.shape[0], logits.shape[1]-1, 1):
        raise ValueError('Expected receiver-token-head logits and receiver-peer node risk')
    safe = (1-node_risk).clamp(1e-6, 1-1e-6)
    bound = logits[:, :1] + safe.log() - torch.log1p(-safe)
    peer = torch.minimum(logits[:, 1:], bound)
    return torch.cat((logits[:, :1], peer), 1), bound, safe


def aggregate(agent, local, candidate, valid, gate, node_risk):
    r, k, _ = candidate.shape
    heads, dim = agent.args.att_heads, agent.args.att_embed_dim
    tokens = torch.cat((local[:, None], candidate), 1)
    queries = agent.q_core.att.toqueries(local).reshape(r, heads, dim)
    keys = agent.q_core.att.tokeys(tokens).reshape(r, k+1, heads, dim)
    values = agent.q_core.att.tovalues(tokens).reshape(r, k+1, heads, dim)
    original_logits = ((queries[:, None]/dim**.25)*(keys/dim**.25)).sum(-1)
    logits, bound, safe = cap_logits(original_logits, node_risk)
    one = local.new_ones(r, 1, 1)
    structural_mask = torch.cat((one, valid), 1)
    token_gate = torch.cat((one, gate), 1)
    attention = logits.masked_fill((structural_mask < .5) | (token_gate <= 0), -1e9).softmax(dim=1)
    peer = attention[:, 1:]*gate
    own = attention[:, :1]+(attention[:, 1:]-peer).sum(1, keepdim=True)
    result = (peer[..., None]*values[:, 1:]).sum(1)+own[:, 0, :, None]*values[:, 0]
    result = torch.where((gate.sum(1, keepdim=True)==0).reshape(r, 1, 1), values[:, 0], result)
    diagnostics = dict(node_risk=node_risk, safe_bound=safe, clipped=(original_logits[:, 1:]>bound),
                       logits_change=(original_logits[:, 1:]-logits[:, 1:]),
                       head_attention=attention[:, 1:], effective_contribution=peer)
    return (result.reshape(r, heads*dim), attention[:, 1:], attention[:, :1]), diagnostics


class Adapter:
    def __init__(self, policy):
        if policy not in POLICIES:raise ValueError(policy)
        self.policy = policy
        self.original = NativeMessageDefense.forward, NativeAttentionVITAQAgent.aggregate
        self.installed = False

    def install(self):
        if self.installed:raise RuntimeError('Already installed')
        original_defense, original_aggregate = self.original
        adapter = self

        def defense(module, *args, **kwargs):
            if not module.options.evaluate:
                raise AssertionError('Key adapter is frozen evaluation only')
            if kwargs.get('labels') is not None or (len(args)>6 and args[6] is not None):
                raise AssertionError('Training labels are not execution inputs')
            result = original_defense(module, *args, **kwargs)
            # Keep this dependency differentiable for a complete-gradient attacker.
            module._key_predicted_node_risk = result[4]['posterior']
            return result

        def routed(agent, local, candidate, valid, trust, gate):
            if not agent.args.evaluate or agent.args.recovery_interface != 'separated_v1':
                raise AssertionError('Only frozen separated-interface weights are supported')
            if adapter.policy == 'none':
                return original_aggregate(agent, local, candidate, valid, trust, gate)
            result, diagnostics = aggregate(agent, local, candidate, valid, gate,
                                            agent.communication._key_predicted_node_risk)
            agent._key_routing_diagnostics = diagnostics
            return result

        NativeMessageDefense.forward = defense
        NativeAttentionVITAQAgent.aggregate = routed
        self.installed = True

    def restore(self):
        NativeMessageDefense.forward, NativeAttentionVITAQAgent.aggregate = self.original
        self.installed = False
