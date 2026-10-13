"""Read-only post-action mechanism collection around the standard frozen entry."""
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT / 'external/on-policy', ROOT, ROOT / 'src', ROOT / 'external/pymarl2/src'):
    sys.path.insert(0, str(entry))
os.environ.setdefault('SC2PATH', '/home/jiejie/StarCraftII')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
from vita_qmix.bootstrap import pin_namespaces
pin_namespaces(ROOT)
import torch
from vita_qmix import main as runtime
from vita_qmix.events import gather_senders
from src.vita.components.trust_conditioned_message_recovery import TrustConditionedMessageRecovery


class Collector:
    def __init__(self, mac):
        self.mac = mac
        self.means, self.confusions = {}, {}
        self.last_recovery = None
        self.steps = 0
        self.threshold = .5

    def mean(self, name, values, mask):
        mask = mask.bool().expand_as(values)
        selected = values.detach()[mask]
        if not selected.numel():
            return
        if not torch.isfinite(selected).all():
            raise AssertionError(f'Nonfinite mechanism values: {name}')
        item = self.means.setdefault(name, {'sum': 0., 'count': 0})
        item['sum'] += selected.double().sum().item()
        item['count'] += selected.numel()

    def confusion(self, name, prob, truth, mask):
        prediction, truth = prob >= self.threshold, truth > .5
        mask = mask.bool()
        item = self.confusions.setdefault(name, dict(tp=0, fp=0, fn=0, tn=0))
        for key, match in dict(tp=prediction & truth, fp=prediction & ~truth,
                               fn=~prediction & truth, tn=~prediction & ~truth).items():
            item[key] += int((match & mask).sum())

    def recovery_hook(self, module, arguments, output):
        self.last_recovery = {key: output[key].detach() for key in
                              ('repair_confidence', 'edge_usability', 'repair_alpha')}

    def observe(self, batch, t, active):
        # This runs only after actual actions have been selected; labels never
        # enter the model or PGD optimization through this collector.
        debug = self.mac.last_debug
        if debug is None:
            raise AssertionError('Actual execution debug missing')
        ids = batch['neighbor_ids'][:, t]
        b, n, k = ids.shape
        active_mask = batch['filled'].new_zeros((b, 1, 1, 1), dtype=torch.bool)
        active_mask[active] = True
        valid = (batch['neighbor_mask'][:, t] > .5) & active_mask
        observed = valid & (debug['received_mask'] > .5)
        sender_truth = batch['episode_node_mask'].squeeze(-1)
        node_truth = sender_truth[:, None].expand(-1, n, -1).gather(2, ids)[..., None] > .5
        dropped = batch['edge_drop'][:, t] > .5
        corrupted = batch['edge_corrupt'][:, t] > .5
        clean_group = valid & ~node_truth & ~dropped & ~corrupted
        attacked_group = valid & node_truth
        safe_observed = observed & ~node_truth
        confidence = self.last_recovery
        if confidence is None:
            raise AssertionError('Recovery diagnostics missing')
        self.steps += int(active_mask.sum())
        for group, mask in (('normal', clean_group), ('node_attacked', attacked_group),
                            ('recoverable_link', valid & ~node_truth & (dropped | corrupted))):
            for key in ('contribution', 'soft_gate', 'attention', 'posterior', 'recovery_alpha'):
                self.mean(group + '.' + key, debug[key], mask)
            for key in ('repair_confidence', 'edge_usability'):
                self.mean(group + '.' + key, confidence[key].reshape(b, n, k, 1), mask)
        node_sum = debug['posterior'].new_zeros((b, n))
        node_count = node_sum.clone()
        node_sum.scatter_add_(1, ids.reshape(b, -1), (debug['posterior'] * observed).reshape(b, -1))
        node_count.scatter_add_(1, ids.reshape(b, -1), observed.float().reshape(b, -1))
        node_prob = node_sum / node_count.clamp_min(1)
        exposed = node_count > 0
        if self.mac.agent.communication.temporal_sender_reputation.mode != 'off':
            self.confusion('node_sender_time', node_prob, sender_truth, exposed)
        for name, mask in (('normal_sender', exposed & (sender_truth < .5)),
                            ('attacked_sender', exposed & (sender_truth > .5))):
            self.mean(name + '.node_probability', node_prob, mask)
        if self.mac.agent.cfg.enable_edge_trust:
            self.confusion('content_edge_safe_sender', debug['edge_prob'], corrupted, safe_observed)
        inputs = self.mac._build_inputs(batch, t)
        clean_messages = gather_senders(inputs, ids).detach()
        received, repaired = debug['received'].detach(), debug['repaired'].detach()
        relative_chord = ((received - clean_messages).norm(dim=-1, keepdim=True)
                          / clean_messages.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        self.mean('node_attacked.relative_chord', relative_chord, attacked_group & ~dropped)
        self.mean('normal.relative_chord', relative_chord, clean_group)
        alpha = debug['recovery_alpha'].detach()
        mixed = (1 - alpha) * received + alpha * repaired
        error = TrustConditionedMessageRecovery._per_edge_error
        raw_error = error(received, clean_messages)[0]
        mixed_error = error(mixed, clean_messages)[0]
        repaired_error = error(repaired, clean_messages)[0]
        for name, mask in (('drop', valid & ~node_truth & dropped),
                           ('content', valid & ~node_truth & ~dropped & corrupted)):
            for key, values in (('raw_error', raw_error), ('mixed_error', mixed_error),
                                ('reconstruction_error', repaired_error),
                                ('mixed_gain', raw_error - mixed_error)):
                self.mean(name + '.' + key, values, mask)

    def report(self):
        counts = {}
        for name, row in self.confusions.items():
            tp, fp, fn, tn = [row[key] for key in ('tp', 'fp', 'fn', 'tn')]
            counts[name] = dict(row, count=tp + fp + fn + tn,
                                f1=None if tp + fn == 0 else 2 * tp / max(2 * tp + fp + fn, 1),
                                precision=None if tp + fp == 0 else tp / (tp + fp),
                                recall=None if tp + fn == 0 else tp / (tp + fn),
                                false_positive_rate=None if fp + tn == 0 else fp / (fp + tn))
        return dict(threshold=self.threshold, sender_risk_ablated=self.mac.agent.communication.temporal_sender_reputation.mode == 'off',
                    environment_steps=self.steps, confusions=counts,
                    means={key: dict(row, mean=row['sum'] / row['count']) for key, row in self.means.items()},
                    definitions=dict(
                        node_f1='One sender per environment timestep, averaging posteriors across its valid received outgoing edges; absent exposure excluded.',
                        edge_f1='Valid received content-corruption edges from normal senders, excluding drop and attacked senders.',
                        contribution='Mean over attention heads of actual attention weight times continuous value gate.',
                        cohorts='Valid live edges; normal excludes node/drop/content; node_attacked includes all attacked-sender edges; recoverable_link has normal sender and drop/content.',
                        error='Feature-mean Smooth-L1 + 0.25*(1-cosine); not MSE. Reference is the uncorrupted augmented input on the current attacked trajectory.',
                        mixed='Actually blended wire message, not raw reconstruction alone.',
                        labels='Offline post-action accounting only; no attack labels passed into execution or PGD.',
                        averaging='Edge-time weighted means; no binary keep/recovery threshold. Risk threshold fixed at 0.5 before evaluation.'))


def instrumented_evaluate(runner, episodes, scenario, logger):
    if not runner.args.evaluate:
        raise AssertionError('Mechanism collector is frozen evaluation only')
    collector = Collector(runner.mac)
    original = runner.mac.select_actions
    handle = runner.mac.agent.communication.message_recovery.register_forward_hook(collector.recovery_hook)
    def selected(batch, t_ep, t_env, bs=slice(None), test_mode=False):
        result = original(batch, t_ep, t_env, bs=bs, test_mode=test_mode)
        with torch.no_grad():
            collector.observe(batch, t_ep, bs)
        return result
    runner.mac.select_actions = selected
    try:
        result = STANDARD_EVALUATE(runner, episodes, scenario, logger)
    finally:
        runner.mac.select_actions = original
        handle.remove()
    report = collector.report()
    report.update(scenario=scenario, seed=runner.args.seed, episodes=episodes)
    (logger.output / 'mechanisms.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return result


STANDARD_EVALUATE = runtime.evaluate
if __name__ == '__main__':
    runtime.evaluate = instrumented_evaluate
    runtime.main()
