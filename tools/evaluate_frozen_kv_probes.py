"""Immutable frozen PGD execution plus post-action Key/Value diagnostics."""
import json
from pathlib import Path
import torch
import evaluate_frozen_interface_pgd as pgd
from vita_qmix.controller import VITAMAC
from vita_qmix.native_attention import NativeAttentionVITAQAgent
from vita_qmix.events import gather_senders
from frozen_kv_probes import MODES, ProbeMetrics, aggregate, intervention, q_from

runtime = pgd.runtime
ORIGINAL_FORWARD, ORIGINAL_PGD = VITAMAC.forward, VITAMAC._pgd
ORIGINAL_AGGREGATE = NativeAttentionVITAQAgent.aggregate
CURRENT, CAPTURE = None, True


def clone(value):
    return value.detach().clone() if torch.is_tensor(value) else value


def traced_aggregate(agent, local, candidate, valid, trust, gate):
    result = ORIGINAL_AGGREGATE(agent, local, candidate, valid, trust, gate)
    if CAPTURE and CURRENT is not None:
        CURRENT._kv_trace = dict(local=clone(local), candidate=clone(candidate), valid=clone(valid),
                                 trust=clone(trust), gate=clone(gate), aggregation=tuple(clone(x) for x in result))
    return result


def traced_pgd(self, inputs, hidden, obs, data, prior, coefficients):
    global CAPTURE
    previous, CAPTURE = CAPTURE, False
    try:
        pair = ORIGINAL_PGD(self, inputs, hidden, obs, data, prior, coefficients)
    finally:
        CAPTURE = previous
    self._kv_context = dict(inputs=clone(inputs), hidden=clone(hidden), obs=clone(obs),
                            data={key:clone(value) for key,value in data.items()}, prior=clone(prior),
                            coefficients=dict(coefficients), pair=tuple(clone(x) for x in pair))
    return pair


def traced_forward(self, batch, t, test_mode=False):
    global CURRENT
    if not self.args.evaluate or self.learning or self.supervise or self.agent.training or self.attack_kind != 'pgd_joint':
        raise AssertionError('Frozen PGD only')
    previous, CURRENT = CURRENT, self
    self._kv_trace = self._kv_context = None
    try:
        q = ORIGINAL_FORWARD(self, batch, t, test_mode)
    finally:
        CURRENT = previous
    if self._kv_trace is None or self._kv_context is None:
        raise AssertionError('Missing final execution frame')
    self._kv_q = clone(q)
    return q


def observe(mac, batch, t, bs, metrics):
    global CAPTURE
    trace, context = mac._kv_trace, mac._kv_context
    agent = mac.agent
    inputs, data = context['inputs'], context['data']
    b, n, _ = inputs.shape
    k = data['neighbor_ids'].shape[-1]
    available = batch['avail_actions'][:, t]
    active = data['alive'].squeeze(-1)*data['valid']*(available.sum(-1)>=2).float()*mac.action_active_mask
    weights = {key:value.clone() for key,value in agent.state_dict().items()}
    hidden, reputation = mac.hidden_states.clone(), mac.reputation.clone()
    rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state(inputs.device) if inputs.is_cuda else None
    previous, CAPTURE = CAPTURE, False
    try:
        clean_data = dict(data, profile_epsilon=torch.zeros_like(data['profile_epsilon']), edge_drop=torch.zeros_like(data['edge_drop']))
        reference, hh, _, _ = agent(inputs, context['hidden'], context['obs'], clean_data,
                                    context['prior'], context['coefficients'], kind='seen_random_joint')
        base = mac._kv_q
        # Rebuild the unmodified Q path before trusting any substitutions.
        reconstructed = q_from(agent, trace['aggregation'][0], hh, (b, n))
        torch.testing.assert_close(reconstructed, base, rtol=2e-5, atol=2e-6)
        pooled = aggregate(agent, trace['local'], trace['candidate'], trace['candidate'],
                           trace['valid'], trace['trust'], trace['gate'])
        for got, expected in zip(pooled, trace['aggregation']):
            torch.testing.assert_close(got, expected, rtol=0, atol=0)
        clean = gather_senders(inputs, data['neighbor_ids']).reshape(b*n, k, -1)
        node = data['episode_node_mask'].squeeze(-1)[:, None].expand(-1, n, -1).gather(2, data['neighbor_ids'])[..., None].bool().reshape(b*n, k, 1)
        dropped = data['edge_drop'].bool().reshape(b*n, k, 1)
        corrupted = data['edge_corrupt'].bool().reshape(b*n, k, 1)
        valid = (data['neighbor_mask']*data['valid'].reshape(b, 1, 1, 1)).bool().reshape(b*n, k, 1)
        cohorts = dict(node=valid & node, drop=valid & ~node & dropped,
                       content=valid & ~node & ~dropped & corrupted)
        metrics.steps += int(mac.action_active_mask.bool().sum())
        metrics.add('all.base', base, reference, available, active, base)
        for slot in range(k):
            selection = torch.zeros_like(valid)
            selection[:, slot] = valid[:, slot]
            outputs = {mode:intervention(agent, trace, clean, selection, mode) for mode in MODES}
            qs = {mode:q_from(agent, result[0], hh, (b, n)) for mode,result in outputs.items()}
            for cohort, mask in cohorts.items():
                eligible = mask[:, slot, 0].reshape(b, n)*active
                metrics.add('single.'+cohort+'.base', base, reference, available, eligible, base)
                for mode in MODES:
                    metrics.record('single.'+cohort+'.'+mode, qs[mode], reference, available,
                                   eligible, base, trace, outputs[mode], selection)
        damaged = cohorts['node'] | cohorts['drop'] | cohorts['content']
        eligible = damaged.any(1).squeeze(-1).reshape(b, n)*active
        metrics.add('joint.base', base, reference, available, eligible, base)
        for mode in MODES:
            result = intervention(agent, trace, clean, damaged, mode)
            q = q_from(agent, result[0], hh, (b, n))
            metrics.record('joint.'+mode, q, reference, available, eligible, base, trace, result, damaged)
    finally:
        CAPTURE = previous
    torch.testing.assert_close(mac.hidden_states, hidden, rtol=0, atol=0)
    torch.testing.assert_close(mac.reputation, reputation, rtol=0, atol=0)
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
    if cuda_rng is not None:
        torch.testing.assert_close(torch.cuda.get_rng_state(inputs.device), cuda_rng, rtol=0, atol=0)
    for key,value in weights.items():
        torch.testing.assert_close(agent.state_dict()[key], value, rtol=0, atol=0)


def evaluate(runner, episodes, scenario, logger):
    if scenario != 'pgd_joint' or not runner.args.evaluate:
        raise AssertionError('Post-action PGD diagnosis only')
    if any(getattr(runner.args, key) for key in ('source_recovery', 'decision_quality', 'residual_trust')):
        raise AssertionError('Wrong checkpoint variant')
    weights = {key:value.clone() for key,value in runner.mac.agent.state_dict().items()}
    for parameter in runner.mac.agent.parameters(): parameter.requires_grad_(False)
    runner.mac.agent.eval()
    metrics, collector = ProbeMetrics(), pgd.Collector(runner.mac)
    handle = runner.mac.agent.communication.message_recovery.register_forward_hook(collector.recovery_hook)
    original = runner.mac.select_actions

    def selected(batch, t_ep, t_env, bs=slice(None), test_mode=False):
        result = original(batch, t_ep, t_env, bs=bs, test_mode=test_mode)
        with torch.no_grad():
            collector.observe(batch, t_ep, bs)
            observe(runner.mac, batch, t_ep, bs, metrics)
        return result

    runner.mac.select_actions = selected
    try:
        result = pgd.STANDARD_EVALUATE(runner, episodes, scenario, logger)
    finally:
        runner.mac.select_actions = original
        handle.remove()
    for key,value in weights.items():
        torch.testing.assert_close(runner.mac.agent.state_dict()[key], value, rtol=0, atol=0)
    if any(p.grad is not None for p in runner.mac.agent.parameters()):
        raise AssertionError('Frozen parameter gradient')
    audit = runner.mac._diagnostic_audit
    pgd.validate_audit(audit)
    report = metrics.report()
    report.update(episodes=episodes, seed=runner.args.seed, scenario=scenario, weights_unchanged=True,
                  probes_did_not_mutate_history_or_rng=True, oracle_used_by_episode_policy=False)
    mechanisms = collector.report()
    mechanisms.update(weights_unchanged=True, labels_used_by_execution=False)
    for name,value in [('kv_probes.json', report), ('mechanisms.json', mechanisms),
                       ('pgd_audit.json', dict(audit=audit, gradient_mode='complete', steps=runner.args.pgd_steps,
                                              restarts=1, step_size=runner.args.pgd_step_size))]:
        (logger.output/name).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    return result


NativeAttentionVITAQAgent.aggregate = traced_aggregate
VITAMAC.forward, VITAMAC._pgd = traced_forward, traced_pgd
runtime.evaluate = evaluate
if __name__ == '__main__': runtime.main()
