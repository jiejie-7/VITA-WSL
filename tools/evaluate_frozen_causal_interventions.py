"""Frozen Full checkpoint: current-state probes and explicit offline oracle episodes."""
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT/'external/on-policy', ROOT, ROOT/'src', ROOT/'external/pymarl2/src'):
    sys.path.insert(0, str(p))
from vita_qmix.bootstrap import pin_namespaces
pin_namespaces(ROOT)
import torch
from vita_qmix import main as runtime
from vita_qmix.config import schedule
from vita_qmix.controller import VITAMAC
import frozen_pgd_diagnostics as attack
from frozen_causal_interventions import Hooks, Intervention, Metrics, MODES, EPISODE_MODES

MODE = os.environ.get('VITA_CAUSAL_MODE', 'base')
PROBES = os.environ.get('VITA_CAUSAL_PROBES', '0') == '1'
if MODE not in EPISODE_MODES:
    raise ValueError(MODE)
hooks, metrics = Hooks(), Metrics()
hooks.install()


def forward(self, batch, t, test_mode=False):
    if self.learning or self.supervise or not self.args.evaluate or self.agent.training:
        raise AssertionError('Frozen only, no labels/learning')
    if t == 0 and not bool(batch['reset'][:, 0].all()):
        raise AssertionError('Missing episode reset')
    inputs, data, predicted, prior = self.prepare_step(batch, t)
    avail = self._avail = batch['avail_actions'][:, t]
    hidden, obs = self.hidden_states, batch['obs'][:, t]
    schedules = schedule(self.args, self.t_env)
    self.last_pgd = None
    assert hooks.current is None
    pair = attack.vita_pgd(self, inputs, hidden, obs, data, prior, schedules) if self.attack_kind == 'pgd_joint' else None
    clean_data = dict(data, profile_epsilon=torch.zeros_like(data['profile_epsilon']),
                      edge_drop=torch.zeros_like(data['edge_drop']))
    reference = self.agent(inputs, hidden, obs, clean_data, prior, schedules, kind='seen_random_joint')[0]
    base_frame = Intervention(inputs, data)
    with hooks.active(base_frame, 'base'):
        base_result = self.agent(inputs, hidden, obs, data, prior, schedules, kind=self.attack_kind, override=pair)
    results = {'base':base_result}
    wanted = MODES if PROBES else (MODE,)
    for mode in wanted:
        if mode == 'base':
            continue
        frame = Intervention(inputs, data, baseline=base_frame)
        events = clean_data if mode == 'clean_transport' else data
        with hooks.active(frame, mode):
            results[mode] = self.agent(inputs, hidden, obs, events, prior, schedules,
                                      kind=self.attack_kind, override=None if mode == 'clean_transport' else pair)
    valid = data['alive'].squeeze(-1)*data['valid']*(avail.sum(-1)>=2).float()*getattr(self, 'action_active_mask', 1)
    for mode in wanted:
        metrics.add(mode, results[mode][0], reference, avail, valid, base_result[0])
    if PROBES:
        metrics.recovery_pairs(base_frame, {k:v[0] for k,v in results.items()}, reference, avail, valid)
    q, hh, debug, aux = results[MODE]
    if self.attack_kind == 'pgd_joint':
        masked = q.masked_fill(avail == 0, -1e9)
        clean = reference.masked_fill(avail == 0, -1e9)
        kl = torch.nn.functional.kl_div(torch.log_softmax(masked, -1), torch.softmax(clean, -1),
                                       reduction='none').sum(-1)
        self.last_pgd = dict(agents=float(valid.sum()),
            action_flips=float(((masked.argmax(-1)!=clean.argmax(-1)).float()*valid).sum()),
            q_softmax_kl_sum=float((kl*valid).sum()))
    filled = batch['filled'][:, t].bool().reshape(-1, 1, 1)
    self.hidden_states = torch.where(filled, hh, hidden)
    received = debug['received_mask'] > .5
    previous = predicted.gather(2, data['neighbor_ids'][..., None])
    update = torch.where(received, debug['posterior'].detach(), previous)
    predicted = predicted.scatter(2, data['neighbor_ids'][..., None], update)
    self.reputation = torch.where(filled[..., None], predicted, self.reputation).detach()
    self.last_debug = debug
    return q


VITAMAC.forward = forward
STANDARD = runtime.evaluate


def evaluate(runner, episodes, scenario, logger):
    report = STANDARD(runner, episodes, scenario, logger)
    data = metrics.report()
    data.update(mode=MODE, probes=PROBES, single_training_seed=True,
                oracle_information=MODE in ('oracle_risk','oracle_isolate','oracle_node_restore','clean_kv_fixed_gate','clean_transport'),
                attack='PGD20/3-start generated on unmodified Full at each current state/history; intervention is applied only afterwards. Not adaptive worst-case evaluation of modified policy.',
                risk_oracle='Replace node keep/posterior and final edge probability only; retain learned recovery quality and router.',
                isolation='Hard remove known attacked-sender tokens; retain Full handling of other edges.',
                node_restore='Restore only attacked-sender peer copies to clean inputs and full availability/trust/gate; leave other edges unchanged before attention renormalization.',
                kv_control='Replace peer Key/Value inputs, retain same-state Full candidate availability, trust and gates.',
                seeds='Evaluation seed bases separated by 1000; 8 worker seeds per base are disjoint.',
                gradient_audit=getattr(runner.mac, '_diagnostic_audit', None))
    (logger.output/'interventions.json').write_text(json.dumps(data, indent=2, allow_nan=False))
    return report


runtime.evaluate = evaluate
if __name__ == '__main__':
    runtime.main()
