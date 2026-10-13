"""CPU invariants for offline, same-state interventions."""
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('native_fixture', ROOT/'tools/test_vita_qmix_native_attention.py')
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)
import torch
from vita_qmix.config import schedule
from vita_qmix.controller import VITAMAC
original_forward = VITAMAC.forward
import evaluate_frozen_causal_interventions as entry
from frozen_causal_interventions import Intervention, MODES


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1431)
        self.args, self.batch, self.mac = fixture.fixture()
        self.args.evaluate = True
        self.mac.agent.eval()
        self.mac.t_env = 1300000
        self.mac.init_hidden(self.batch.batch_size)
        entry.MODE, entry.PROBES = 'base', False

    def test_base_matches_original_hidden_reputation_and_rng(self):
        expected = []
        with torch.no_grad():
            for t in range(self.batch.max_seq_length):
                expected.append((original_forward(self.mac, self.batch, t, True).clone(),
                                 self.mac.hidden_states.clone(), self.mac.reputation.clone()))
        self.mac.init_hidden(self.batch.batch_size)
        weights = {k:v.clone() for k,v in self.mac.agent.state_dict().items()}
        rng = torch.get_rng_state().clone()
        with torch.no_grad():
            for t, (q, h, reputation) in enumerate(expected):
                torch.testing.assert_close(self.mac.forward(self.batch, t, True), q, rtol=0, atol=0)
                torch.testing.assert_close(self.mac.hidden_states, h, rtol=0, atol=0)
                torch.testing.assert_close(self.mac.reputation, reputation, rtol=0, atol=0)
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        for k,v in weights.items():
            torch.testing.assert_close(v, self.mac.agent.state_dict()[k], rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in self.mac.agent.parameters()))

    def test_intervention_boundaries_and_metadata_not_used_in_base(self):
        inputs, data, _, prior = self.mac.prepare_step(self.batch, 0)
        data['episode_node_mask'].zero_()
        data['episode_node_mask'][:, 0] = 1
        data['edge_drop'].zero_()
        data['edge_corrupt'].zero_()
        data['edge_drop'][0, 1, 0] = 1
        data['edge_corrupt'][0, 2, 0] = 1
        hidden = self.mac.hidden_states.clone()
        kwargs = dict(kind='seen_random_joint')
        args = (inputs, hidden, self.batch['obs'][:, 0], data, prior, schedule(self.args, 1300000))
        with torch.no_grad():
            baseline = Intervention(inputs, data)
            with entry.hooks.active(baseline, 'base'):
                q0, h0, _, _ = self.mac.agent(*args, **kwargs)
            altered = Intervention(inputs, data)
            altered.node.fill_(1)
            altered.edge.fill_(1)
            with entry.hooks.active(altered, 'base'):
                q, _, _, _ = self.mac.agent(*args, **kwargs)
            torch.testing.assert_close(q0, q, rtol=0, atol=0)
            for mode in MODES:
                if mode in ('base', 'clean_transport'):
                    continue
                f = Intervention(inputs, data, baseline)
                with entry.hooks.active(f, mode):
                    q, h, debug, _ = self.mac.agent(*args, **kwargs)
                self.assertTrue(torch.isfinite(q).all())
                torch.testing.assert_close(h, h0, rtol=0, atol=0)
                if mode == 'oracle_risk':
                    torch.testing.assert_close(f.output[4]['posterior'], f.node, rtol=0, atol=0)
                    torch.testing.assert_close(f.output[4]['edge_prob'], f.edge, rtol=0, atol=0)
                elif mode == 'oracle_isolate':
                    self.assertEqual(f.output[3][f.node.bool()].count_nonzero().item(), 0)
                elif mode == 'oracle_node_restore':
                    restore = (f.node > .5) & (f.valid > .5)
                    torch.testing.assert_close(f.output[0][restore.expand_as(f.clean)],
                                               f.clean[restore.expand_as(f.clean)], rtol=0, atol=0)
                    for index in (1, 2, 3):
                        torch.testing.assert_close(f.output[index][restore], torch.ones_like(f.output[index][restore]), rtol=0, atol=0)
                        torch.testing.assert_close(f.output[index][~restore], baseline.output[index][~restore], rtol=0, atol=0)
                else:
                    for index in (1, 2, 3):
                        torch.testing.assert_close(f.output[index], baseline.output[index], rtol=0, atol=0)
                    if 'fixed_attention' in mode:
                        for index in (1, 2):
                            torch.testing.assert_close(f.aggregation[index], baseline.aggregation[index], rtol=0, atol=0)
                    else:
                        target = baseline.output[4]['received'] if mode.startswith('raw') else f.clean
                        torch.testing.assert_close(f.output[0], target, rtol=0, atol=0)
            self.assertIsNone(entry.hooks.current)

    def test_side_probes_do_not_change_selected_base_or_rng(self):
        rng = torch.get_rng_state().clone()
        with torch.no_grad():
            expected = self.mac.forward(self.batch, 0, True).clone()
            reputation = self.mac.reputation.clone()
            hidden = self.mac.hidden_states.clone()
            self.mac.init_hidden(self.batch.batch_size)
            entry.PROBES = True
            observed = self.mac.forward(self.batch, 0, True)
        torch.testing.assert_close(expected, observed, rtol=0, atol=0)
        torch.testing.assert_close(self.mac.reputation, reputation, rtol=0, atol=0)
        torch.testing.assert_close(self.mac.hidden_states, hidden, rtol=0, atol=0)
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in self.mac.agent.parameters()))
        self.assertEqual(set(entry.metrics.rows), set(MODES))

    def test_frozen_pgd_with_interventions_does_not_update_weights(self):
        self.args.pgd_steps = 1
        self.mac.attack_kind = 'pgd_joint'
        weights = {k:v.clone() for k,v in self.mac.agent.state_dict().items()}
        with torch.no_grad():
            q = self.mac.forward(self.batch, 0, True)
        self.assertTrue(torch.isfinite(q).all())
        self.assertGreater(self.mac.last_pgd['agents'], 0)
        for k,v in weights.items():
            torch.testing.assert_close(v, self.mac.agent.state_dict()[k], rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in self.mac.agent.parameters()))
        self.assertIsNone(entry.hooks.current)


if __name__ == '__main__':
    unittest.main(verbosity=2)
