"""Single-variable Key cap contracts; these are not performance tests."""
import copy
import importlib.util
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('interface_fixture', HERE / 'test_recovery_interface_revision.py')
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)
import torch
from vita_qmix.config import load_config, schedule
from vita_qmix.controller import VITAMAC
from vita_qmix.key_risk import risk_capped_logits
from vita_qmix.learner import VITALearner
from vita_qmix.events import directions
from frozen_key_risk_policy import aggregate as frozen_aggregate, cap_logits
import evaluate_frozen_interface_pgd as pgd


def make(enabled=True):
    args, batch, _ = fixture.fixture()
    args.key_risk_policy = 'node_odds_cap' if enabled else 'none'
    args.reference = dict(args.reference, vita_trust_loss_delay_updates=8,
                          vita_trust_loss_warmup_updates=8,
                          vita_trust_gate_delay_updates=40, vita_trust_gate_warmup_updates=80)
    mac = VITAMAC(batch.scheme, {'agents': args.n_agents}, args)
    return args, batch, mac


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(151015)
        torch.set_num_threads(1)

    def test_default_off_and_invalid_configurations(self):
        args, _, mac = make(False)
        self.assertEqual(load_config('vita_qmix', '1o_2r_vs_4r').key_risk_policy, 'none')
        self.assertEqual(mac.agent.communication_architecture()['version'], 4)
        self.assertNotIn('key_risk_policy', mac.agent.communication_architecture())
        valid = dict(vars(args), key_risk_policy='node_odds_cap')
        self.assertEqual(load_config('vita_qmix', '1o_2r_vs_4r', valid).key_risk_policy, 'node_odds_cap')
        for change in ({'key_risk_policy': 'bad'}, {'recovery_interface': 'legacy'},
                       {'source_recovery': True}, {'decision_quality': True}, {'residual_trust': True},
                       {'reference': dict(args.reference, vita_disable_trust=True)}):
            with self.assertRaises(ValueError):
                load_config('vita_qmix', '1o_2r_vs_4r', dict(valid, **change))

    def test_exact_zero_and_full_strength_and_continuous_warmup(self):
        logits = torch.randn(6, 3, 4)
        risk = torch.rand(6, 2, 1)
        self.assertIs(risk_capped_logits(logits, None, 0), logits)
        expected, _, _ = cap_logits(logits, risk)
        torch.testing.assert_close(risk_capped_logits(logits, risk, 1), expected, rtol=0, atol=0)
        partial = risk_capped_logits(logits, risk, .5)
        torch.testing.assert_close(partial[:, 1:], torch.lerp(logits[:, 1:], expected[:, 1:], .5), rtol=0, atol=0)
        torch.testing.assert_close(partial[:, :1], logits[:, :1], rtol=0, atol=0)
        for value in (-.1, 1.1, float('nan')):
            with self.assertRaises(ValueError): risk_capped_logits(logits, risk, value)

    def test_existing_schedule_and_initialization_rng_unchanged(self):
        args, batch, _ = make()
        for steps, expected in ((0, 0), (128000, 0), (256000, .5), (384000, 1), (1000000, 1)):
            self.assertEqual(schedule(args, steps)['gate'], expected)
        torch.manual_seed(913)
        left = VITAMAC(batch.scheme, {'agents': args.n_agents}, args)
        rng = torch.get_rng_state().clone()
        other = copy.deepcopy(args); other.key_risk_policy = 'none'
        torch.manual_seed(913)
        right = VITAMAC(batch.scheme, {'agents': args.n_agents}, other)
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        for name, value in left.agent.state_dict().items():
            torch.testing.assert_close(value, right.agent.state_dict()[name], rtol=0, atol=0)

    def test_zero_strength_preserves_q_state_and_backbone_gradients(self):
        for kind in ('clean', 'seen_random_joint'):
            args, batch, revised = make()
            original = copy.deepcopy(revised)
            original.args.key_risk_policy = 'none'
            for mac in (original, revised):
                mac.t_env = 128000; mac.attack_kind = kind
                mac.agent.eval(); mac.init_hidden(batch.batch_size)
            outputs = []
            for t in range(batch.max_seq_length):
                q1, q2 = original.forward(batch, t), revised.forward(batch, t)
                torch.testing.assert_close(q1, q2, rtol=0, atol=0)
                torch.testing.assert_close(original.hidden_states, revised.hidden_states, rtol=0, atol=0)
                torch.testing.assert_close(original.reputation, revised.reputation, rtol=0, atol=0)
                outputs.append((q1, q2))
            for index in (0, 1): torch.stack([row[index] for row in outputs]).square().sum().backward()
            for name, parameter in original.agent.q_core.named_parameters():
                torch.testing.assert_close(parameter.grad, dict(revised.agent.q_core.named_parameters())[name].grad,
                                           rtol=0, atol=0)

    def test_full_strength_matches_frozen_adapter_and_preserves_recovery_gate(self):
        args, batch, revised = make()
        original = copy.deepcopy(revised); original.args.key_risk_policy = 'none'
        for mac in (original, revised):
            mac.t_env = 1000000; mac.attack_kind = 'seen_random_joint'
            mac.agent.eval(); mac.init_hidden(batch.batch_size)
        inputs, data, _, prior = revised.prepare_step(batch, 0)
        coefficients = schedule(args, revised.t_env)
        q, _, debug, _ = revised.agent(inputs, revised.hidden_states, batch['obs'][:, 0], data, prior, coefficients)
        _, _, old_debug, _ = original.agent(inputs, original.hidden_states, batch['obs'][:, 0], data, prior, coefficients)
        for name in ('candidate', 'repaired', 'recovery_alpha', 'posterior', 'soft_gate', 'candidate_mask'):
            torch.testing.assert_close(debug[name], old_debug[name], rtol=0, atol=0)
        local = inputs.reshape(-1, revised.agent.message_dim)
        flat = lambda v: v.reshape(local.shape[0], 2, v.shape[-1])
        candidate, valid, gate, risk = [flat(debug[name]) for name in ('candidate', 'candidate_mask', 'soft_gate', 'posterior')]
        expected, _ = frozen_aggregate(revised.agent, local, candidate, valid, gate, risk)
        actual = revised.agent.aggregate(local, candidate, valid, valid, gate, node_risk=risk, key_strength=1)
        for left, right in zip(expected, actual): torch.testing.assert_close(left, right, rtol=0, atol=0)
        self.assertTrue(torch.isfinite(q).all())
        self.assertEqual(debug['key_risk_strength'].min().item(), 1)

    def test_multiagent_bound_mass_masks_and_local_fallback(self):
        _, _, mac = make(); agent = mac.agent
        for k in (0, 1, 2, 5, 9, 19):
            local = torch.randn(6, agent.message_dim)
            peer = torch.randn(6, k, agent.message_dim) * 100
            valid = torch.ones(6, k, 1); gate = torch.rand_like(valid)
            risk = torch.linspace(0, 1, 6)[:, None, None].expand(-1, k, 1)
            if k:
                valid[0, 0] = 0; gate[1, 0] = 0
            output, a, own = agent.aggregate(local, peer, valid, valid, gate, node_risk=risk, key_strength=1)
            safe = (1 - risk).clamp(1e-6, 1 - 1e-6)
            self.assertLessEqual(float((a - safe).max()) if k else 0, 2e-6)
            total = (a * gate).sum(1) + (own + (a * (1 - gate)).sum(1, keepdim=True)).squeeze(1)
            torch.testing.assert_close(total, torch.ones_like(total), rtol=1e-6, atol=1e-6)
            if k:
                self.assertEqual(a[0, 0].count_nonzero().item(), 0)
                self.assertEqual(a[1, 0].count_nonzero().item(), 0)
            closed = agent.aggregate(local, peer, valid, valid, torch.zeros_like(gate), node_risk=risk, key_strength=1)[0]
            torch.testing.assert_close(closed, agent.q_core.att.tovalues(local), rtol=0, atol=0)
            self.assertTrue(torch.isfinite(output).all())

    def test_predicted_risk_has_complete_nonzero_gradient(self):
        logits = torch.zeros(2, 3, 4, requires_grad=True)
        risk = torch.full((2, 2, 1), .8, requires_grad=True)
        score = risk_capped_logits(logits, risk, 1).softmax(1)[:, 1:].sum()
        grad = torch.autograd.grad(score, risk)[0]
        self.assertTrue(torch.isfinite(grad).all()); self.assertGreater(grad.abs().sum().item(), 0)
        offset = torch.randn_like(risk); offset /= offset.norm(); step = 1e-3
        plus = risk_capped_logits(logits, risk.detach() + step * offset, 1).softmax(1)[:, 1:].sum()
        minus = risk_capped_logits(logits, risk.detach() - step * offset, 1).softmax(1)[:, 1:].sum()
        torch.testing.assert_close((plus - minus) / (2 * step), (grad * offset).sum(), rtol=2e-3, atol=2e-3)

    def test_supervision_does_not_change_execution_at_full_strength(self):
        args, batch, mac = make(); mac.t_env = 1000000; mac.init_hidden(batch.batch_size)
        inputs, data, _, prior = mac.prepare_step(batch, 0)
        coefficients = schedule(args, mac.t_env)
        plain = mac.agent(inputs, mac.hidden_states, batch['obs'][:, 0], data, prior, coefficients)
        trained = mac.agent(inputs, mac.hidden_states, batch['obs'][:, 0], data, prior, coefficients, supervise=True)
        torch.testing.assert_close(plain[0], trained[0], rtol=0, atol=0)
        for key in ('candidate', 'posterior', 'soft_gate', 'attention_per_head', 'recovery_alpha'):
            torch.testing.assert_close(plain[2][key], trained[2][key], rtol=0, atol=0)
        self.assertIsNotNone(trained[3])

    def test_replay_update_checkpointing_and_target_path(self):
        args, batch, mac = make()
        learner = VITALearner(mac, batch.scheme, fixture.native.fixture_module.Logger(), args)
        checked = copy.deepcopy(learner)
        checked.args.activation_checkpoint = checked.mac.args.activation_checkpoint = True
        checked.args.activation_checkpoint_stride = checked.mac.args.activation_checkpoint_stride = 2
        stats = learner.train(batch, 1000000, 0)
        other = checked.train(batch, 1000000, 0)
        for result in (stats, other): self.assertTrue(all(math.isfinite(value) for value in result.values()))
        self.assertEqual(learner.target_mac.agent.args.key_risk_policy, 'node_odds_cap')
        self.assertTrue(all(not p.requires_grad for p in learner.target_mac.agent.parameters()))
        self.assertTrue(all(p.grad is None for p in learner.target_mac.agent.parameters()))
        for name, value in learner.mac.agent.state_dict().items():
            torch.testing.assert_close(value, checked.mac.agent.state_dict()[name], rtol=2e-5, atol=2e-6)

    def test_checkpoint_policy_mismatch_is_rejected(self):
        args, batch, mac = make()
        learner = VITALearner(mac, batch.scheme, fixture.native.fixture_module.Logger(), args)
        with tempfile.TemporaryDirectory() as directory:
            learner.save_models(directory)
            other = copy.deepcopy(learner); other.load_models(directory)
            self.assertEqual(other.mac.agent.communication_architecture()['version'], 5)
            other.args.key_risk_policy = other.mac.args.key_risk_policy = 'none'
            with self.assertRaisesRegex(ValueError, 'architecture mismatch'): other.load_models(directory)
        off_args, off_batch, off_mac = make(False)
        old = VITALearner(off_mac, off_batch.scheme, fixture.native.fixture_module.Logger(), off_args)
        with tempfile.TemporaryDirectory() as directory:
            old.save_models(directory); old.load_models(directory)
            with self.assertRaisesRegex(ValueError, 'architecture mismatch'): learner.load_models(directory)

    def test_pgd_uses_complete_gradients_and_keeps_frozen_state_budget(self):
        args, batch, mac = make(); args.evaluate = True
        mac.t_env = 1000000; mac.agent.eval(); mac.init_hidden(batch.batch_size)
        for parameter in mac.agent.parameters(): parameter.requires_grad_(False)
        inputs, data, _, prior = mac.prepare_step(batch, 0)
        data['profile_epsilon'].fill_(.8); data['episode_node_mask'].zero_(); data['episode_node_mask'][:, 0] = 1
        data['edge_drop'].zero_(); data['edge_corrupt'].fill_(1)
        mac._avail = batch['avail_actions'][:, 0]; mac.action_active_mask = torch.ones(batch.batch_size, 1)
        args.pgd_steps = 5; args.pgd_step_size = .5
        state = {key: value.clone() for key, value in mac.agent.state_dict().items()}
        hidden, reputation = mac.hidden_states.clone(), mac.reputation.clone()
        rng = torch.get_rng_state().clone()
        with patch.dict(os.environ, {'VITA_DIAG_GRADIENT': 'complete', 'VITA_DIAG_RESTARTS': '1'}):
            pgd.frozen_pgd(mac, inputs, mac.hidden_states, batch['obs'][:, 0], data, prior, schedule(args, mac.t_env))
        pgd.validate_audit(mac._diagnostic_audit)
        for key, value in state.items(): torch.testing.assert_close(value, mac.agent.state_dict()[key], rtol=0, atol=0)
        torch.testing.assert_close(mac.hidden_states, hidden, rtol=0, atol=0)
        torch.testing.assert_close(mac.reputation, reputation, rtol=0, atol=0)
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in mac.agent.parameters()))


if __name__ == '__main__': unittest.main(verbosity=2)
