"""Frozen recovery diagnostics only; never imported by the training entry."""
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
from vita_qmix.config import schedule
from vita_qmix.controller import VITAMAC
from frozen_recovery_interventions_v2 import Frame, Hooks, Metrics, MODES, EPISODE_MODES

MODE = os.environ.get('VITA_RECOVERY_INTERVENTION', 'base')
PROBES = os.environ.get('VITA_RECOVERY_PROBES', '1') == '1'
if MODE not in EPISODE_MODES:
    raise ValueError(MODE)
hooks, metrics = Hooks(), Metrics()
hooks.install()
ORIGINAL_FORWARD = VITAMAC.forward


def forward(self, batch, t, test_mode=False):
    if self.learning or self.supervise or self.agent.training or not self.args.evaluate:
        raise AssertionError('Frozen execution only')
    if self.args.source_recovery or self.args.decision_quality or self.source_history is not None:
        raise AssertionError('Only the matched Full and interface-only checkpoints are supported')
    if self.attack_kind == 'pgd_joint':
        raise NotImplementedError('This paired random-attack diagnosis is not a PGD robustness evaluation')
    if t == 0 and not bool(batch['reset'][:, 0].all()):
        raise AssertionError('Missing episode reset')
    inputs, data, predicted, prior = self.prepare_step(batch, t)
    available = self._avail = batch['avail_actions'][:, t]
    hidden, obs = self.hidden_states, batch['obs'][:, t]
    coefficients = schedule(self.args, self.t_env)
    if coefficients['comm'] != 1 or coefficients['gate'] != 1:
        raise AssertionError('Recovery diagnosis requires full communication and defense strength')
    self.last_pgd = None
    clean_data = dict(data, profile_epsilon=torch.zeros_like(data['profile_epsilon']),
                      edge_drop=torch.zeros_like(data['edge_drop']))
    reference = self.agent(inputs, hidden, obs, clean_data, prior, coefficients, kind='seen_random_joint')[0]
    base = Frame(inputs, data)
    with hooks.active(base, 'base'):
        baseline = self.agent(inputs, hidden, obs, data, prior, coefficients, kind=self.attack_kind)
    results = {'base': baseline}
    frames = {'base': base}
    for mode in (MODES if PROBES else (MODE,)):
        if mode == 'base':
            continue
        frame = Frame(inputs, data, base)
        with hooks.active(frame, mode):
            results[mode] = self.agent(inputs, hidden, obs, data, prior, coefficients, kind=self.attack_kind)
        frames[mode] = frame
    active = data['alive'].squeeze(-1)*data['valid']*(available.sum(-1)>=2).float()*getattr(self, 'action_active_mask', 1)
    metrics.observe(base, results, reference, available, active)
    # Routing summaries are measured separately from the Q-result dictionary.
    if 'no_recovery' in frames:
        mask = base.valid.bool() & active.reshape(-1, 1, 1).bool()
        off = frames['no_recovery']
        for group, selection in [('normal', (base.node < .5) & (base.drop < .5) & (base.edge < .5)),
                                 ('node_attacked', base.node > .5),
                                 ('drop', (base.node < .5) & (base.drop > .5)),
                                 ('content', (base.node < .5) & (base.drop < .5) & (base.edge > .5))]:
            metrics.mean(group+'.no_recovery.gate', off.output[3], mask & selection)
            metrics.mean(group+'.no_recovery.contribution', off.aggregation[1].mean(-1, keepdim=True)*off.output[3], mask & selection)
    q, hh, debug, auxiliary = results[MODE]
    filled = batch['filled'][:, t].bool().reshape(-1, 1, 1)
    self.hidden_states = torch.where(filled, hh, hidden)
    previous = predicted.gather(2, data['neighbor_ids'][..., None])
    update = torch.where(debug['received_mask'] > .5, debug['posterior'].detach(), previous)
    predicted = predicted.scatter(2, data['neighbor_ids'][..., None], update)
    self.reputation = torch.where(filled[..., None], predicted, self.reputation).detach()
    self.last_debug = debug
    return q


VITAMAC.forward = forward
STANDARD_EVALUATE = runtime.evaluate


def evaluate(runner, episodes, scenario, logger):
    weights = {key:value.detach().clone() for key,value in runner.mac.agent.state_dict().items()}
    for parameter in runner.mac.agent.parameters():
        parameter.requires_grad_(False)
    report = STANDARD_EVALUATE(runner, episodes, scenario, logger)
    for key,value in weights.items():
        torch.testing.assert_close(value, runner.mac.agent.state_dict()[key], rtol=0, atol=0)
    if any(parameter.grad is not None for parameter in runner.mac.agent.parameters()):
        raise AssertionError('Frozen weights accumulated gradients')
    diagnostics = metrics.report()
    diagnostics.update(mode=MODE, probes=PROBES, scenario=scenario, seed=runner.args.seed,
                       episodes=episodes, weights_unchanged=True, single_training_seed=True,
                       oracle_information_used_by_episode_policy=False,
                       oracle_link_values_in_offline_probes_only=True)
    (logger.output/'recovery_interventions.json').write_text(json.dumps(diagnostics, indent=2, allow_nan=False)+'\n')
    return report


runtime.evaluate = evaluate
if __name__ == '__main__':
    runtime.main()
