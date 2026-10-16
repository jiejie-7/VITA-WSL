"""Frozen Full/interface evaluation with value-preserving white-box gradients."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT/'external/on-policy', ROOT, ROOT/'src', ROOT/'external/pymarl2/src'):
    sys.path.insert(0, str(path))
from vita_qmix.bootstrap import pin_namespaces
pin_namespaces(ROOT)
import torch
from vita_qmix import main as runtime
from vita_qmix.controller import VITAMAC
from vita_qmix.events import gather_senders, transport
from src.vita.components.trust_conditioned_message_recovery import TrustConditionedMessageRecovery
import evaluate_vita_qmix_mechanisms as mechanisms
import frozen_pgd_diagnostics as attack

ORIGINAL_PGD = VITAMAC._pgd


def budget_checks(inputs, data, pair):
    received, mask, labels = transport(inputs, data, 'seen_random_joint', pair)
    clean = gather_senders(inputs, data['neighbor_ids'])
    prelink = labels['clean']
    valid = data['neighbor_mask'].bool() & data['valid'].bool().reshape(-1, 1, 1, 1)
    node_truth = data['episode_node_mask'].squeeze(-1)
    b, n, _ = data['neighbor_ids'].shape
    node = node_truth[:, None].expand(-1, n, -1).gather(2, data['neighbor_ids'])[..., None].bool()
    raw_norm = clean.norm(dim=-1, keepdim=True)
    pre_norm = prelink.norm(dim=-1, keepdim=True)
    rec_norm = received.norm(dim=-1, keepdim=True)
    node_chord = (prelink-clean).norm(dim=-1, keepdim=True)/raw_norm.clamp_min(1e-6)
    edge_chord = (received-prelink).norm(dim=-1, keepdim=True)/pre_norm.clamp_min(1e-6)
    epsilon = data['profile_epsilon'].reshape(-1, 1, 1, 1).expand_as(node_chord)
    node_selected = valid & node & (raw_norm > 1e-6)
    edge_selected = valid & (mask > .5) & data['edge_corrupt'].bool() & (pre_norm > 1e-6)
    for values, selected in ((node_chord, node_selected), (edge_chord, edge_selected)):
        if selected.any():
            if not torch.isfinite(values[selected]).all() or (values[selected]-epsilon[selected]).abs().max() > 2e-4:
                raise AssertionError('PGD changed the per-stage relative chord budget')
    if (valid & ~node).any():
        torch.testing.assert_close(prelink[valid.expand_as(prelink) & ~node.expand_as(prelink)],
                                   clean[valid.expand_as(clean) & ~node.expand_as(clean)], rtol=0, atol=0)
    for ratio, selected in ((pre_norm/raw_norm.clamp_min(1e-6), node_selected),
                            (rec_norm/pre_norm.clamp_min(1e-6), edge_selected)):
        if selected.any() and (ratio[selected]-1).abs().max() > 2e-4:
            raise AssertionError('PGD failed norm preservation')
    return dict(node_chord=(node_chord.detach(), node_selected),
                link_chord=(edge_chord.detach(), edge_selected))


def frozen_pgd(self, inputs, hidden, obs, data, prior, coefficients):
    if not self.args.evaluate or self.learning or self.supervise or self.agent.training:
        raise AssertionError('Frozen PGD only')
    if os.environ.get('VITA_DIAG_GRADIENT') != 'complete' or os.environ.get('VITA_DIAG_RESTARTS') != '1':
        raise AssertionError('This preregistered comparison uses complete gradients and one restart')
    rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state(inputs.device) if inputs.is_cuda else None
    pair = attack.vita_pgd(self, inputs, hidden, obs, data, prior, coefficients)
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
    if cuda_rng is not None:
        torch.testing.assert_close(torch.cuda.get_rng_state(inputs.device), cuda_rng, rtol=0, atol=0)
    report = getattr(self, '_diagnostic_audit', None)
    if report is not None and not report['probes']:
        # A no-effective-attack first frame cannot certify white-box gradients.
        self._diagnostic_audited = False
    with torch.no_grad():
        self._last_pgd_budget = budget_checks(inputs, data, pair)
    return pair


class Collector(mechanisms.Collector):
    def mean(self, name, values, mask):
        # Discard the legacy alpha-blend error; missing separated candidates
        # are pure reconstructions and are measured from the actual output.
        if name in ('drop.mixed_error', 'drop.mixed_gain', 'content.mixed_error', 'content.mixed_gain'):
            return
        super().mean(name, values, mask)

    def recovery_hook(self, module, arguments, output):
        super().recovery_hook(module, arguments, output)
        self.last_recovery['candidate_messages'] = output['candidate_messages'].detach()

    def observe(self, batch, t, active):
        super().observe(batch, t, active)
        debug = self.mac.last_debug
        ids = batch['neighbor_ids'][:, t]
        b, n, k = ids.shape
        active_mask = torch.zeros((b, 1, 1, 1), dtype=torch.bool, device=ids.device)
        active_mask[active] = True
        valid = batch['neighbor_mask'][:, t].bool() & active_mask
        node_truth = batch['episode_node_mask'].squeeze(-1)
        node = node_truth[:, None].expand(-1, n, -1).gather(2, ids)[..., None].bool()
        dropped, corrupt = batch['edge_drop'][:, t].bool(), batch['edge_corrupt'][:, t].bool()
        candidate = self.last_recovery['candidate_messages'].reshape_as(debug['received'])
        if self.mac.args.recovery_interface == 'separated_v1':
            torch.testing.assert_close(candidate, debug['candidate'], rtol=0, atol=0)
        clean = gather_senders(self.mac._build_inputs(batch, t), ids).detach()
        error = TrustConditionedMessageRecovery._per_edge_error
        raw_error = error(debug['received'].detach(), clean)[0]
        candidate_error = error(candidate, clean)[0]
        for name, selected in (('drop', valid & ~node & dropped),
                               ('content', valid & ~node & ~dropped & corrupt)):
            super().mean(name+'.candidate_error', candidate_error, selected)
            super().mean(name+'.candidate_gain', raw_error-candidate_error, selected)
            super().mean(name+'.contribution', debug['contribution'], selected)
        super().mean('observed.recovery_alpha', debug['recovery_alpha'], valid & (debug['received_mask'] > .5))
        for name, (value, selected) in getattr(self.mac, '_last_pgd_budget', {}).items():
            super().mean('budget.'+name, value, selected & active_mask)

    def report(self):
        result = super().report()
        result['definitions'].update(
            mixed='Legacy mixed-error fields removed; candidate_error uses actual candidate_messages before attention projection.',
            recovery_alpha='Continuous alpha is a content mixture for observed edges; separated missing candidates use full repaired messages.',
            budget='Epsilon is the relative spherical chord for EACH node/link stage. Their overlap is not bounded by one epsilon relative to original.',
            action_flip='Comparison to same-network no-current-wire-attack Q on the same state/history; not an optimal-action label.',
            kl='KL of softmax(Q), not an on-policy action-distribution KL.')
        return result


def validate_audit(audit):
    if audit is None or not audit['exact_forward_parity']:
        raise AssertionError('Missing actual-checkpoint gradient audit')
    probes = [row for row in audit['probes'] if row['probe'] == 'complete']
    if not probes or audit['gradient_norms']['complete'] <= 1e-9:
        raise AssertionError('No effective complete-gradient probe')
    if any(not torch.isfinite(torch.tensor(row['finite_difference'])) for row in probes):
        raise AssertionError('Nonfinite finite-difference audit')
    if min(row['errors']['complete'] for row in probes) > .005:
        raise AssertionError('Complete gradient failed finite-difference tolerance')


STANDARD_EVALUATE = runtime.evaluate


def evaluate(runner, episodes, scenario, logger):
    if not runner.args.evaluate or scenario not in ('clean', 'pgd_joint'):
        raise AssertionError('Only frozen Clean and PGD are preregistered')
    if runner.args.source_recovery or runner.args.decision_quality or runner.args.residual_trust:
        raise AssertionError('Not a matched Full/interface-only checkpoint')
    weights = {key:value.detach().clone() for key,value in runner.mac.agent.state_dict().items()}
    for parameter in runner.mac.agent.parameters():
        parameter.requires_grad_(False)
    runner.mac.agent.eval()
    collector = Collector(runner.mac)
    handle = runner.mac.agent.communication.message_recovery.register_forward_hook(collector.recovery_hook)
    original = runner.mac.select_actions

    def select(batch, t_ep, t_env, bs=slice(None), test_mode=False):
        result = original(batch, t_ep, t_env, bs=bs, test_mode=test_mode)
        with torch.no_grad():
            collector.observe(batch, t_ep, bs)
        return result

    runner.mac.select_actions = select
    try:
        result = STANDARD_EVALUATE(runner, episodes, scenario, logger)
    finally:
        runner.mac.select_actions = original
        handle.remove()
    for key,value in weights.items():
        torch.testing.assert_close(value, runner.mac.agent.state_dict()[key], rtol=0, atol=0)
    if any(parameter.grad is not None for parameter in runner.mac.agent.parameters()):
        raise AssertionError('Frozen parameters accumulated gradients')
    audit = getattr(runner.mac, '_diagnostic_audit', None)
    if scenario == 'pgd_joint':
        validate_audit(audit)
    diagnostics = collector.report()
    diagnostics.update(scenario=scenario, seed=runner.args.seed, episodes=episodes,
                       weights_unchanged=True, labels_used_by_execution=False)
    (logger.output/'mechanisms.json').write_text(json.dumps(diagnostics, indent=2, allow_nan=False)+'\n')
    report = dict(gradient_mode='complete', restarts=1, steps=runner.args.pgd_steps,
                  step_size=runner.args.pgd_step_size, audit=audit,
                  search='Model-specific maximum legal-alternative margin; best visited candidate per environment, including seeded random candidate.',
                  history='Current recurrent state held fixed during each step attack; not a full-episode unrolled adversary.',
                  scope='Five-step one-start spherical-direction PGD; not a certified worst-case or arbitrary L2-ball attack.',
                  weights_unchanged=True)
    (logger.output/'pgd_audit.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return result


VITAMAC._pgd = frozen_pgd
runtime.evaluate = evaluate
if __name__ == '__main__':
    runtime.main()
