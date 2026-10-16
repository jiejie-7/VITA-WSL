"""Semantic, execution-parity and private-label-boundary tests."""
import copy
import importlib.util
import os
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('fixture', HERE/'test_vita_qmix_native_attention.py')
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)
import torch
from vita_qmix.controller import VITAMAC
import evaluate_frozen_kv_probes as entry
from frozen_kv_probes import aggregate, intervention, ProbeMetrics


def make(interface):
    args, batch, _ = fixture.fixture()
    args.recovery_interface, args.evaluate = interface, True
    args.pgd_steps, args.pgd_step_size = 5, .5
    mac = VITAMAC(batch.scheme, {'agents':args.n_agents}, args)
    mac.agent.eval()
    mac.t_env = 1300000
    mac.init_hidden(batch.batch_size)
    mac.attack_kind = 'pgd_joint'
    for p in mac.agent.parameters(): p.requires_grad_(False)
    return batch, mac


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(14416)
        torch.set_num_threads(1)
        os.environ.update(VITA_DIAG_GRADIENT='complete', VITA_DIAG_RESTARTS='1')

    def test_empty_and_identity_substitution_reproduce_both_aggregators(self):
        for interface in ('legacy', 'separated_v1'):
            _, mac = make(interface)
            for k in (1, 2, 5, 9):
                local = torch.randn(4, mac.agent.message_dim)
                peer = torch.randn(4, k, mac.agent.message_dim)
                valid, gate, trust = torch.ones(4, k, 1), torch.rand(4, k, 1), torch.rand(4, k, 1)
                gate[0] = 0
                valid[1, 0] = 0
                original = entry.ORIGINAL_AGGREGATE(mac.agent, local, peer, valid, trust, gate)
                trace = dict(local=local, candidate=peer, valid=valid, trust=trust, gate=gate, aggregation=original)
                for mode in entry.MODES:
                    for clean, mask in ((torch.randn_like(peer), torch.zeros_like(valid).bool()),
                                        (peer.clone(), valid.bool())):
                        result = intervention(mac.agent, trace, clean, mask, mode)
                        for actual, expected in zip(result, original):
                            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_value_only_keeps_attention_and_key_only_changes_weights(self):
        for interface in ('legacy', 'separated_v1'):
            _, mac = make(interface)
            local, peer = torch.randn(3, mac.agent.message_dim), torch.randn(3, 2, mac.agent.message_dim)
            valid, trust, gate = torch.ones(3, 2, 1), torch.ones(3, 2, 1), torch.ones(3, 2, 1)*.3
            trace = dict(local=local, candidate=peer, valid=valid, trust=trust, gate=gate,
                         aggregation=entry.ORIGINAL_AGGREGATE(mac.agent, local, peer, valid, trust, gate))
            mask = torch.zeros_like(valid).bool();mask[:, 0] = True
            clean = peer+torch.randn_like(peer)*3
            value = intervention(mac.agent, trace, clean, mask, 'clean_value')
            key = intervention(mac.agent, trace, clean, mask, 'clean_key')
            torch.testing.assert_close(value[1], trace['aggregation'][1], rtol=0, atol=0)
            torch.testing.assert_close(value[2], trace['aggregation'][2], rtol=0, atol=0)
            self.assertGreater((key[1]-trace['aggregation'][1]).abs().max().item(), 1e-6)
            expected = aggregate(mac.agent, local, torch.where(mask, clean, peer), peer, valid, trust, gate)
            torch.testing.assert_close(key[0], expected[0], rtol=0, atol=0)

    def test_post_action_probes_preserve_original_pgd_actions_history_rng_and_weights(self):
        for interface in ('legacy', 'separated_v1'):
            batch, actual = make(interface)
            original = copy.deepcopy(actual)
            saved = {key:value.clone() for key,value in actual.agent.state_dict().items()}
            metrics = ProbeMetrics()
            for t in range(batch.max_seq_length):
                with torch.no_grad():
                    expected = entry.ORIGINAL_FORWARD(original, batch, t, True)
                    # The normal entry records the active environment mask in select_actions.
                    actual.action_active_mask = original.action_active_mask = torch.ones(batch.batch_size, 1)
                    result = actual.forward(batch, t, True)
                    torch.testing.assert_close(expected, result, rtol=0, atol=0)
                    torch.testing.assert_close(original.hidden_states, actual.hidden_states, rtol=0, atol=0)
                    torch.testing.assert_close(original.reputation, actual.reputation, rtol=0, atol=0)
                    before = actual._kv_q.clone()
                    entry.observe(actual, batch, t, slice(None), metrics)
                    torch.testing.assert_close(actual._kv_q, before, rtol=0, atol=0)
            self.assertGreater(metrics.report()['action_probes']['all.base']['count'], 0)
            for key,value in saved.items():torch.testing.assert_close(actual.agent.state_dict()[key], value, rtol=0, atol=0)
            self.assertTrue(all(p.grad is None for p in actual.agent.parameters()))

    def test_target_substitution_has_no_effect_on_other_receivers_or_closed_value(self):
        _, mac = make('separated_v1')
        local, peer = torch.randn(4, mac.agent.message_dim), torch.randn(4, 2, mac.agent.message_dim)
        ones, gate = torch.ones(4, 2, 1), torch.ones(4, 2, 1)*.5
        gate[0, 0] = 0
        trace = dict(local=local, candidate=peer, valid=ones, trust=ones, gate=gate,
                     aggregation=entry.ORIGINAL_AGGREGATE(mac.agent, local, peer, ones, ones, gate))
        mask = torch.zeros_like(ones).bool();mask[0, 0] = True
        for mode in entry.MODES:
            result = intervention(mac.agent, trace, peer+4, mask, mode)
            torch.testing.assert_close(result[0], trace['aggregation'][0], rtol=0, atol=0)


if __name__ == '__main__': unittest.main(verbosity=2)
