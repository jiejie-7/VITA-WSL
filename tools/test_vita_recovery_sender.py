"""Sender-conditioned recovery invariants; all checks run on CPU without SC2."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = Path('/home/jiejie/VITA/.worktrees/source-conditioned-recovery')
for path in (ROOT / 'external/on-policy', ROOT, ROOT / 'src', ROOT / 'external/pymarl2/src'):
    sys.path.insert(0, str(path))
from vita_qmix.bootstrap import pin_namespaces
pin_namespaces(ROOT)

import torch
from vita_qmix import gradient_routing
from vita_qmix.config import load_config
from vita_qmix.controller import VITAMAC
from vita_qmix.learner import VITALearner
from src.vita.components.trust_conditioned_message_recovery import TrustConditionedMessageRecovery


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


fixtures = import_file('sender_backbone_fixture', ROOT / 'tests/test_vita_qmix_backbone.py')
old_recovery = import_file('sender_original_recovery', ORIGINAL / 'src/vita/components/trust_conditioned_message_recovery.py')
old_native = import_file('vita_qmix.sender_original_native', ORIGINAL / 'src/vita_qmix/native_attention.py')
LOGGER = SimpleNamespace(log_stat=lambda *a: None,
                         console_logger=SimpleNamespace(info=lambda *a: None))
ROUTE = 'full_vita_auxiliary_q_gradient_isolation_v1'


def fixture(n=3, enabled=True, checkpoint=False, ablation='none'):
    _, batch, info = fixtures.fixture(n=n)
    args = load_config('vita_qmix', '1o_2r_vs_4r', dict(
        comm_backbone='native_qmix_att', comm_input='augmented', comm_fusion='native_concat',
        recovery_interface='separated_v1', key_risk_policy='none' if ablation == 'wo_trust' else 'node_odds_cap',
        module_ablation=ablation, recovery_sender_conditioning=enabled,
        auxiliary_gradient_route=ROUTE, use_cuda=False, activation_checkpoint=checkpoint,
        comm_sight_range=999., max_neighbors=min(5, n - 1),
        reference=dict(vita_trust_loss_delay_updates=8, vita_trust_loss_warmup_updates=8,
                       vita_trust_gate_delay_updates=40, vita_trust_gate_warmup_updates=80)))
    for key, value in info.items():
        setattr(args, key, value)
    return args, batch, {'agents': n}


def sequence(mac, batch, supervise=False):
    mac.init_hidden(batch.batch_size)
    mac.t_env, mac.supervise, mac.attack_kind = 600000, supervise, 'seen_random_joint'
    return torch.stack([mac.forward(batch, t) for t in range(batch.max_seq_length)])


class SenderRecoveryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(181018)

    def test_disabled_component_preserves_original_weights_rng_and_outputs(self):
        old = old_recovery.TrustConditionedMessageRecovery
        torch.manual_seed(81)
        original = old(8, 16, enable=True, damage_aware=True)
        rng = torch.get_rng_state()
        torch.manual_seed(81)
        current = TrustConditionedMessageRecovery(8, 16, enable=True, damage_aware=True)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for k, v in original.state_dict().items():
            torch.testing.assert_close(v, current.state_dict()[k], rtol=0, atol=0)
        received, context = torch.randn(2, 3, 8), torch.randn(2, 16)
        mask, risk = torch.ones(2, 3, 1), torch.full((2, 3, 1), .2)
        a = original(received, context, risk, risk, mask, mask, trust_strength=1., separated_routing=True)
        b = current(received, context, risk, risk, mask, mask, trust_strength=1., separated_routing=True)
        for key in a:
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0, msg=key)

    def test_added_identity_columns_start_at_zero_and_preserve_other_initialization(self):
        for n in (3, 6, 11):
            torch.manual_seed(101)
            original = TrustConditionedMessageRecovery(8, 16, enable=True, damage_aware=True)
            rng = torch.get_rng_state()
            torch.manual_seed(101)
            conditioned = TrustConditionedMessageRecovery(8, 16, enable=True, damage_aware=True,
                                                          sender_identity_dim=n)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            for k, value in original.state_dict().items():
                other = conditioned.state_dict()[k]
                if k == 'recovery_net.0.weight':
                    torch.testing.assert_close(value, other[:, :value.shape[1]], rtol=0, atol=0)
                    self.assertEqual(float(other[:, value.shape[1]:].abs().sum()), 0.)
                else:
                    torch.testing.assert_close(value, other, rtol=0, atol=0)

    def test_sender_indices_are_the_only_new_runtime_input_and_work_for_different_team_sizes(self):
        for n in (3, 6, 11):
            args, batch, groups = fixture(n=n)
            mac = VITAMAC(batch.scheme, groups, args)
            identities = []
            def capture(module, positional, keyword):
                identities.append(keyword['sender_identity'].detach().clone())
            handle = mac.agent.communication.message_recovery.register_forward_pre_hook(capture, with_kwargs=True)
            sequence(mac, batch)
            handle.remove()
            expected = torch.nn.functional.one_hot(batch['neighbor_ids'][:, 0], n).float()
            torch.testing.assert_close(identities[0], expected.reshape(batch.batch_size * n, -1, n), rtol=0, atol=0)
            self.assertFalse(identities[0].requires_grad)

    def test_missing_sender_identity_fails_instead_of_silent_fallback(self):
        module = TrustConditionedMessageRecovery(8, 16, enable=True, sender_identity_dim=3)
        received = torch.zeros(1, 2, 8)
        mask = torch.ones(1, 2, 1)
        with self.assertRaisesRegex(ValueError, 'identity shape'):
            module(received, torch.zeros(1, 16), mask, mask, mask, mask, trust_strength=1.)

    def test_neighbor_order_permutation_preserves_q_and_recovery(self):
        args, batch, groups = fixture()
        mac = VITAMAC(batch.scheme, groups, args)
        with torch.no_grad():
            mac.agent.communication.message_recovery.message_head.weight.normal_(0, .01)
            mac.agent.communication.message_recovery.recovery_net[0].weight[:, -args.n_agents:].normal_(0, .1)
        inputs, data, predicted, prior = (None,) * 4
        mac.init_hidden(batch.batch_size)
        inputs, data, _, prior = mac.prepare_step(batch, 0)
        schedules = dict(comm=1., gate=1., trust=.2)
        original = mac.agent(inputs, mac.hidden_states, data=data, prior=prior,
                             schedules=schedules, supervise=False)
        order = torch.arange(data['neighbor_ids'].shape[-1] - 1, -1, -1)
        changed = dict(data)
        for k in ('neighbor_ids', 'neighbor_mask', 'edge_drop', 'edge_corrupt'):
            changed[k] = data[k][:, :, order]
        # Clean transport avoids changing direction-to-edge assignment in this permutation check.
        original = mac.agent(inputs, mac.hidden_states, data=data, prior=prior,
                             schedules=schedules, supervise=False, kind='clean')
        permuted = mac.agent(inputs, mac.hidden_states, data=changed, prior=prior[:, :, order],
                             schedules=schedules, supervise=False, kind='clean')
        torch.testing.assert_close(original[0], permuted[0], rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(original[2]['repaired'][:, :, order], permuted[2]['repaired'], rtol=2e-5, atol=2e-6)

    def test_identity_can_learn_distinct_targets_on_symmetric_dropped_edges(self):
        torch.manual_seed(4)
        module = TrustConditionedMessageRecovery(8, 16, enable=True, damage_aware=True,
                                                 sender_identity_dim=3)
        received, context = torch.zeros(1, 2, 8), torch.zeros(1, 16)
        mask, absent = torch.ones(1, 2, 1), torch.zeros(1, 2, 1)
        identity = torch.eye(3)[None, :2]
        target = torch.zeros_like(received)
        target[0, 0, 0], target[0, 1, 1] = 1., 1.
        optimizer = torch.optim.Adam(module.parameters(), lr=.02)
        for _ in range(180):
            out = module(received, context, absent, absent, mask, absent, trust_strength=1.,
                         separated_routing=True, sender_identity=identity)
            loss = (out['repaired_messages'] - target).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        self.assertLess(float(loss), .002)
        self.assertGreater(float((out['repaired_messages'][0, 0] - out['repaired_messages'][0, 1]).abs().max()), .8)
        self.assertGreater(float(module.recovery_net[0].weight.grad[:, -3:].abs().sum()), 0.)

    def test_execution_does_not_use_supervision_labels(self):
        args, batch, groups = fixture()
        mac = VITAMAC(batch.scheme, groups, args)
        torch.testing.assert_close(sequence(mac, batch, False), sequence(mac, batch, True), rtol=0, atol=0)

    def test_online_and_target_replay_reproduce_saved_events(self):
        args, batch, groups = fixture(checkpoint=True)
        first = VITAMAC(batch.scheme, groups, args)
        second = copy.deepcopy(first)
        torch.testing.assert_close(sequence(first, batch), sequence(second, batch), rtol=0, atol=0)
        torch.testing.assert_close(sequence(first, batch), sequence(second, batch), rtol=0, atol=0)

    def test_actual_learner_keeps_td_through_defense_and_isolates_only_auxiliary_core_gradient(self):
        args, batch, groups = fixture(checkpoint=True)
        learner = VITALearner(VITAMAC(batch.scheme, groups, args), batch.scheme, LOGGER, args)
        with torch.no_grad():
            recovery = learner.mac.agent.communication.message_recovery
            for head in (recovery.message_head, recovery.confidence_head, recovery.raw_quality_head):
                head.weight.normal_(0., .01)
            learner.mac.agent.communication.receiver_threshold_router.threshold_mlp[-1].weight.normal_(0., .01)
        named = [('agent.' + n, p) for n, p in learner.mac.agent.named_parameters()]
        named += [('mixer.' + n, p) for n, p in learner.mixer.named_parameters()]
        params = [p for _, p in named]
        saved = {}
        def inspect(td, auxiliary, coefficient, agent):
            task = torch.autograd.grad(td, params, retain_graph=True, allow_unused=True)
            aux = torch.autograd.grad(coefficient * auxiliary, params, retain_graph=True, allow_unused=True)
            saved['gradients'] = [(torch.zeros_like(p) if a is None else a) +
                (torch.zeros_like(p) if n.startswith('agent.q_core.') or b is None else b)
                for (n, p), a, b in zip(named, task, aux)]
            saved['td_context'] = sum(float(g.abs().sum()) for (n, _), g in zip(named, task)
                                      if n.startswith('agent.context_projection.') and g is not None)
            gradient_routing.backward_separated(td, auxiliary, coefficient, agent)
        with patch('vita_qmix.learner.backward_separated', side_effect=inspect):
            stats = learner.train(batch, 600000, 0)
        self.assertGreater(saved['td_context'], 0.)
        norm = torch.cat([g.flatten() for g in saved['gradients']]).norm()
        factor = min(1., args.grad_norm_clip / (float(norm) + 1e-6))
        for (name, p), expected in zip(named, saved['gradients']):
            actual = torch.zeros_like(p) if p.grad is None else p.grad
            torch.testing.assert_close(actual, expected * factor, rtol=4e-5, atol=4e-7, msg=name)
        self.assertAlmostEqual(stats['loss'], stats['loss_td'] + .2 * stats['loss_auxiliary'], places=6)

    def test_checkpoint_reload_and_wrong_architecture_rejection(self):
        args, batch, groups = fixture()
        learner = VITALearner(VITAMAC(batch.scheme, groups, args), batch.scheme, LOGGER, args)
        learner.train(batch, 600000, 0)
        with tempfile.TemporaryDirectory() as folder:
            learner.save_models(folder)
            clone = VITALearner(VITAMAC(batch.scheme, groups, args), batch.scheme, LOGGER, args)
            clone.load_models(folder)
            torch.testing.assert_close(sequence(learner.mac, batch), sequence(clone.mac, batch), rtol=0, atol=0)
            other_args = copy.deepcopy(args)
            other_args.recovery_sender_conditioning = False
            other = VITALearner(VITAMAC(batch.scheme, groups, other_args), batch.scheme, LOGGER, other_args)
            with self.assertRaisesRegex(ValueError, 'architecture mismatch'):
                other.load_models(folder)

    def test_whole_module_ablations_still_run_with_sender_conditioning(self):
        for ablation in ('wo_trust', 'wo_recovery'):
            args, batch, groups = fixture(ablation=ablation)
            learner = VITALearner(VITAMAC(batch.scheme, groups, args), batch.scheme, LOGGER, args)
            stats = learner.train(batch, 600000, 0)
            self.assertTrue(torch.isfinite(torch.tensor(stats['loss'])))

    def test_disabled_agent_default_matches_original_forward(self):
        args, batch, groups = fixture(enabled=False)
        current = VITAMAC(batch.scheme, groups, args)
        old = old_native.NativeAttentionVITAQAgent(current.agent.message_dim, args, current.agent.cfg)
        old.load_state_dict(current.agent.state_dict())
        current.init_hidden(batch.batch_size)
        inputs, data, _, prior = current.prepare_step(batch, 0)
        schedules = dict(comm=1., gate=1., trust=.2)
        a = current.agent(inputs, current.hidden_states, data=data, prior=prior, schedules=schedules, kind='clean')
        b = old(inputs, current.hidden_states, data=data, prior=prior, schedules=schedules, kind='clean')
        torch.testing.assert_close(a[0], b[0], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
