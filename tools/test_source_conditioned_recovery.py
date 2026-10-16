"""CPU invariants for staged source prediction, decision teaching, and residual trust."""
import copy
import importlib.util
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('native_fixture', ROOT / 'tools/test_vita_qmix_native_attention.py')
fixture_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture_module)

import torch
from vita_qmix.config import load_config, schedule
from vita_qmix.controller import VITAMAC
from vita_qmix.learner import VITALearner
from vita_qmix.source_recovery import SourceHistory


def fixture(stage='information', n=3):
    _, batch, info = fixture_module.fixture_module.fixture(n=n)
    args = load_config('vita_qmix', '1o_2r_vs_4r', dict(
        comm_backbone='native_qmix_att', comm_fusion='native_concat', comm_sight_range=999.,
        use_cuda=False, activation_checkpoint=False, source_recovery=stage != 'baseline',
        decision_quality=stage in ('decision', 'trust'), residual_trust=stage == 'trust',
        recovery_interface='separated_v1' if stage in ('decision', 'trust') else 'legacy',
        decision_sample_stride=1))
    for key in ('n_agents', 'n_actions', 'obs_shape', 'state_shape'):
        setattr(args, key, info[key])
    mac = VITAMAC(batch.scheme, {'agents': n}, args)
    mac.t_env = 1300000
    return args, batch, mac


class SourceRecoveryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261013)
        torch.set_num_threads(1)

    def test_invalid_dependency_flags_are_rejected(self):
        for changes in ({'decision_quality': True}, {'residual_trust': True},
                        {'source_recovery': True}, {'decision_sample_stride': 0},
                        {'history_rate': float('nan')}, {'decision_kv_weight': -1}):
            with self.assertRaises(ValueError):
                load_config('vita_qmix', '1o_2r_vs_4r', changes)

    def test_disabled_new_path_exactly_matches_saved_baseline(self):
        baseline = Path(os.environ.get('VITA_SOURCE_BASELINE_ROOT',
                                       '/home/jiejie/VITA/.worktrees/vita-qmix-backbone'))
        saved = baseline / 'src/vita_qmix/native_attention.py'
        self.assertTrue(saved.exists(), 'Baseline comparison must not be silently skipped')
        spec = importlib.util.spec_from_file_location('vita_qmix.saved_native_attention', saved)
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        torch.manual_seed(7101)
        args, batch, current = fixture('baseline')
        with patch('vita_qmix.controller.NativeAttentionVITAQAgent', old.NativeAttentionVITAQAgent):
            previous = VITAMAC(batch.scheme, {'agents': args.n_agents}, args)
        previous.agent.load_state_dict(current.agent.state_dict())
        for gate_steps in (0, 1300000):
            for model in (previous, current):
                model.agent.eval()
                model.t_env = gate_steps
                model.init_hidden(batch.batch_size)
            for t in range(batch.max_seq_length):
                torch.testing.assert_close(previous.forward(batch, t), current.forward(batch, t), rtol=0, atol=0)
                torch.testing.assert_close(previous.reputation, current.reputation, rtol=0, atol=0)

    def test_history_is_sender_keyed_and_cold_start_has_low_support(self):
        prototype = torch.zeros(1)
        history = SourceHistory(prototype, 1, 3, 4, .1, 50.)
        ids = torch.tensor([[[1, 2], [0, 2], [0, 1]]])
        received = torch.arange(24).float().reshape(1, 3, 2, 4)
        ones = torch.ones(1, 3, 2, 1)
        history.update(ids, received, ones, ones * .2, ones * .3, torch.ones(1, 1))
        initial = history.gather(ids)
        torch.testing.assert_close(initial['value'], received, rtol=0, atol=0)
        self.assertTrue((initial['support'] <= .1).all())
        reversed_state = history.gather(ids.flip(2))
        torch.testing.assert_close(reversed_state['value'], received.flip(2), rtol=0, atol=0)
        before = history.value.clone()
        history.update(ids, received * 1000, ones, ones * .2, ones * .3, torch.ones(1, 1))
        delta = (history.value - before).norm(dim=-1)
        bound = .1 * before.norm(dim=-1).clamp_min(1.)
        self.assertTrue((delta <= bound + 1e-5).all())

    def test_reset_death_missing_and_inactive_rows(self):
        history = SourceHistory(torch.zeros(1), 2, 2, 3, .1, 50.)
        ids = torch.tensor([[[1], [0]], [[1], [0]]])
        ones = torch.ones(2, 2, 1, 1)
        history.update(ids, torch.ones(2, 2, 1, 3), ones, ones * 0, ones * 0, torch.ones(2, 1))
        before = history.value.clone()
        history.update(ids, torch.ones(2, 2, 1, 3) * 200, ones * 0, ones * 0, ones * 0, torch.ones(2, 1))
        torch.testing.assert_close(before, history.value, rtol=0, atol=0)
        alive = torch.ones(2, 2, 1)
        history.prepare(torch.tensor([[True], [False]]), alive, torch.ones(2, 1))
        self.assertEqual(history.value[0].count_nonzero().item(), 0)
        torch.testing.assert_close(history.value[1], before[1], rtol=0, atol=0)
        alive[1, 1] = 0
        history.prepare(torch.zeros(2, 1).bool(), alive, torch.ones(2, 1))
        self.assertEqual(history.value[1].count_nonzero().item(), 0)
        history.update(ids, torch.ones(2, 2, 1, 3), ones, ones * 0, ones * 0,
                       torch.ones(2, 1), torch.tensor([[1.], [0.]]))
        self.assertEqual(history.value[1].count_nonzero().item(), 0)

    def test_low_reliability_cannot_accumulate_high_history_support(self):
        history = SourceHistory(torch.zeros(1), 1, 2, 3, .1, 50.)
        ids = torch.tensor([[[1], [0]]])
        ones = torch.ones(1, 2, 1, 1)
        for _ in range(150):
            history.update(ids, torch.ones(1, 2, 1, 3), ones, ones * .9, ones * 0, torch.ones(1, 1))
        self.assertTrue((history.gather(ids)['support'] <= .100001).all())
        previous = history.gather(ids)['support'].clone()
        history.update(ids, torch.ones(1, 2, 1, 3), ones, ones, ones * 0, torch.ones(1, 1))
        self.assertTrue((history.gather(ids)['support'] < previous).all())

    def test_target_prediction_and_confidence_have_zero_current_target_gradient(self):
        _, batch, mac = fixture()
        mac.init_hidden(batch.batch_size)
        inputs, data, _, prior = mac.prepare_step(batch, 0)
        r, k, d = 6, 2, mac.agent.message_dim
        received = torch.randn(r, k, d, requires_grad=True)
        ones = torch.ones(r, k, 1)
        history = {name: value.reshape(r, k, -1) for name, value in data['source_history'].items()}
        context = torch.randn(r, mac.agent.cfg.hidden_dim)
        # Nonzero message-head weights make this a dependency test, not an initialization trick.
        recovery = mac.agent.communication.message_recovery
        torch.nn.init.normal_(recovery.message_head.weight, std=.01)
        torch.nn.init.normal_(recovery.confidence_head.weight, std=.01)
        (predicted, confidence, _), _ = recovery.predict_source(context, received, ones, ones,
                                                               prior.reshape(r, k, 1), history, 50.)
        gradient = torch.autograd.grad(predicted[:, 0].sum() + confidence[:, 0].sum(), received)[0]
        torch.testing.assert_close(gradient[:, 0], torch.zeros_like(gradient[:, 0]), rtol=0, atol=1e-7)
        self.assertGreater(gradient[:, 1].abs().sum().item(), 0.)
        changed = received.detach().clone()
        changed[:, 0] += 100
        other, _ = recovery.predict_source(context, changed, ones, ones, prior.reshape(r, k, 1), history, 50.)
        torch.testing.assert_close(predicted[:, 0], other[0][:, 0], rtol=1e-5, atol=1e-5)

    def test_no_reference_never_reopens_missing_edge(self):
        _, batch, mac = fixture()
        mac.init_hidden(batch.batch_size)
        received = torch.zeros(6, 2, mac.agent.message_dim)
        valid = torch.ones(6, 2, 1)
        context = torch.randn(6, mac.agent.cfg.hidden_dim)
        history = dict(value=torch.zeros_like(received), support=valid * 0, age=valid * 50)
        result = mac.agent.communication(context, received, valid, valid * 0, valid * .3, 1., source=history)
        self.assertEqual(result[1].count_nonzero().item(), 0)
        self.assertEqual(result[4]['recovery_alpha'].count_nonzero().item(), 0)

    def test_labels_never_change_execution(self):
        for stage in ('information', 'decision', 'trust'):
            _, batch, mac = fixture(stage)
            defense = mac.agent.communication.eval()
            mac.init_hidden(batch.batch_size)
            _, data, _, prior = mac.prepare_step(batch, 0)
            r, k = 6, 2
            received = torch.randn(r, k, mac.agent.message_dim)
            context = torch.randn(r, mac.agent.cfg.hidden_dim)
            ones = torch.ones(r, k, 1)
            history = {key: value.reshape(r, k, -1) for key, value in data['source_history'].items()}
            kwargs = dict(source=history, projections=(mac.agent.q_core.att.tokeys, mac.agent.q_core.att.tovalues))
            plain = defense(context, received, ones, ones, prior.reshape(r, k, 1), .8, **kwargs)
            labels = dict(clean=torch.randn_like(received) * 100, node=ones, edge=ones, drop=ones)
            supervised = defense(context, received, ones, ones, prior.reshape(r, k, 1), .8, labels, **kwargs)
            for index in range(4):
                torch.testing.assert_close(plain[index], supervised[index], rtol=0, atol=0)

    def test_agent_and_pgd_trials_never_mutate_history(self):
        _, batch, mac = fixture('trust')
        mac.agent.eval()
        mac.init_hidden(batch.batch_size)
        inputs, data, _, prior = mac.prepare_step(batch, 0)
        before = {key: value.clone() for key, value in data['source_history'].items()}
        for _ in range(3):
            mac.agent(inputs, mac.hidden_states, batch['obs'][:, 0], data, prior, schedule(mac.args, mac.t_env))
        for key, value in before.items():
            torch.testing.assert_close(value, data['source_history'][key], rtol=0, atol=0)
        self.assertEqual(mac.source_history.support.count_nonzero().item(), 0)

    def test_finite_staged_replay_and_frozen_teacher(self):
        for stage in ('information', 'decision', 'trust'):
            args, batch, mac = fixture(stage)
            learner = VITALearner(mac, batch.scheme, fixture_module.fixture_module.Logger(), args)
            before = {name: value.detach().clone() for name, value in mac.agent.named_parameters()}
            stats = learner.train(batch, 1300000, 0)
            self.assertTrue(all(math.isfinite(value) for value in stats.values()))
            self.assertTrue(all(p.grad is None for p in learner.target_mac.parameters()))
            self.assertIsNone(mac.teacher_agent)
            self.assertIsNone(mac.teacher_states)
            if stage in ('decision', 'trust'):
                self.assertGreater(stats['decision_samples'], 0)
                self.assertGreater(stats['loss_decision'], 0)
            for prefix in ('q_core.', 'communication.message_recovery.'):
                self.assertTrue(any(not torch.equal(before[name], p) for name, p in mac.agent.named_parameters()
                                    if name.startswith(prefix)), (stage, prefix))
            if stage == 'trust':
                self.assertTrue(any(not torch.equal(before[name], p) for name, p in mac.agent.named_parameters()
                                    if name.startswith('communication.residual_adapter.')))

    def test_teacher_is_not_required_at_execution_and_weights_stay_fixed(self):
        args, batch, mac = fixture('trust')
        learner = VITALearner(mac, batch.scheme, fixture_module.fixture_module.Logger(), args)
        learner.train(batch, 1300000, 0)
        saved = {key: value.clone() for key, value in mac.agent.state_dict().items()}
        mac.agent.eval()
        mac.attack_kind = 'pgd_joint'
        mac.args.pgd_steps = 1
        mac.init_hidden(batch.batch_size)
        with torch.no_grad():
            q = mac.forward(batch, 0)
        self.assertTrue(torch.isfinite(q).all())
        self.assertGreater(mac.last_pgd['agents'], 0)
        for key, value in saved.items():
            torch.testing.assert_close(value, mac.agent.state_dict()[key], rtol=0, atol=0)

    def test_checkpoint_stride_preserves_history_outputs_and_gradients(self):
        args, batch, mac = fixture('trust')
        learner = VITALearner(mac, batch.scheme, fixture_module.fixture_module.Logger(), args)
        other = copy.deepcopy(learner)
        other.args.activation_checkpoint = True
        other.mac.args.activation_checkpoint = True
        other.mac.args.activation_checkpoint_stride = 2
        stats = learner.train(copy.deepcopy(batch), 1300000, 0)
        check = other.train(copy.deepcopy(batch), 1300000, 0)
        for key in ('loss', 'loss_td', 'loss_auxiliary', 'loss_decision'):
            self.assertAlmostEqual(stats[key], check[key], places=5)
        for key, value in mac.agent.state_dict().items():
            torch.testing.assert_close(value, other.mac.agent.state_dict()[key], rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(mac.source_history.value, other.mac.source_history.value, rtol=0, atol=0)

    def test_new_checkpoint_loads_and_rejects_old_interface(self):
        args, batch, mac = fixture('decision')
        learner = VITALearner(mac, batch.scheme, fixture_module.fixture_module.Logger(), args)
        learner.train(batch, 1300000, 0)
        with tempfile.TemporaryDirectory() as directory:
            learner.save_models(directory)
            restored = VITALearner(VITAMAC(batch.scheme, {'agents': 3}, args), batch.scheme,
                                   fixture_module.fixture_module.Logger(), args)
            restored.load_models(directory)
            for key, value in mac.agent.state_dict().items():
                torch.testing.assert_close(value, restored.mac.agent.state_dict()[key], rtol=0, atol=0)
            _, _, old = fixture('baseline')
            incompatible = VITALearner(old, batch.scheme, fixture_module.fixture_module.Logger(), old.args)
            with self.assertRaisesRegex(ValueError, 'architecture mismatch'):
                incompatible.load_models(directory)

    def test_expired_history_does_not_supply_recovery_support(self):
        _, _, mac = fixture()
        r, k, d = 6, 2, mac.agent.message_dim
        valid = torch.ones(r, k, 1)
        history = dict(value=torch.randn(r, k, d), support=valid, age=valid * 50.)
        _, support = mac.agent.communication.message_recovery.predict_source(
            torch.randn(r, mac.agent.cfg.hidden_dim), torch.zeros(r, k, d),
            valid, valid * 0, valid * .2, history, 50.)
        self.assertEqual(support.count_nonzero().item(), 0)

    def test_decision_auxiliary_does_not_train_q_core_or_teacher(self):
        args, batch, mac = fixture('decision')
        teacher = copy.deepcopy(mac.agent).eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        mac.init_hidden(batch.batch_size)
        inputs, data, _, prior = mac.prepare_step(batch, 0)
        zero_hidden = mac.hidden_states.clone()
        with torch.no_grad():
            teacher_output = teacher(inputs, zero_hidden, batch['obs'][:, 0], data, prior,
                                     schedule(args, mac.t_env))
            target_hidden = teacher_output[1]
            background = {key: teacher_output[2][key] for key in
                          ('candidate', 'candidate_mask', 'soft_gate', 'attention_trust')}
        _, _, _, auxiliary = mac.agent(inputs, zero_hidden, batch['obs'][:, 0], data, prior,
                                       schedule(args, mac.t_env), supervise=True,
                                       teacher=(teacher, target_hidden, batch['avail_actions'][:, 0], 0, background))
        self.assertGreater(auxiliary['decision_count'], 0)
        auxiliary['decision_sum'].backward()
        self.assertTrue(all(parameter.grad is None for parameter in mac.agent.q_core.parameters()))
        self.assertTrue(all(parameter.grad is None for parameter in teacher.parameters()))
        self.assertTrue(any(parameter.grad is not None and parameter.grad.abs().sum() > 0
                            for parameter in mac.agent.communication.message_recovery.parameters()))

    def test_complete_current_step_attack_gradient_matches_finite_difference(self):
        from frozen_pgd_diagnostics import audit_gradient
        from vita_qmix.events import directions
        args, batch, mac = fixture('trust')
        mac.agent.eval()
        mac.init_hidden(batch.batch_size)
        inputs, data, _, prior = mac.prepare_step(batch, 0)
        data['episode_node_mask'].fill_(1.)
        data['edge_drop'].zero_()
        data['edge_corrupt'].fill_(1.)
        start = tuple(value / value.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                      for value in directions(data['direction_seed'], 3, 2, mac.agent.message_dim, inputs.device))
        available = batch['avail_actions'][:, 0]
        call = lambda pair: mac.agent(inputs, mac.hidden_states, batch['obs'][:, 0], data, prior,
                                      schedule(args, mac.t_env), override=pair)[0]
        with torch.no_grad():
            greedy = call(start).argmax(-1, keepdim=True)
        report = audit_gradient(call, start, greedy, available, torch.ones(batch.batch_size, 3))
        self.assertTrue(report['exact_forward_parity'])
        probes = [row for row in report['probes'] if row['probe'] == 'complete']
        self.assertTrue(probes, 'The complete attack gradient must be nonzero')
        self.assertLess(min(row['errors']['complete'] for row in probes), 1e-3)

    def test_multiple_agent_counts_and_sender_slot_permutation(self):
        for n in (2, 3, 5):
            _, batch, mac = fixture('trust', n=n)
            mac.agent.eval()
            # Slot-indexed transport directions are a different event; test model/history
            # equivariance with identical clean messages, not differently permuted attacks.
            mac.attack_kind = 'clean'
            mac.init_hidden(batch.batch_size)
            original = []
            with torch.no_grad():
                for t in range(batch.max_seq_length):
                    original.append(mac.forward(batch, t))
            permuted = copy.deepcopy(batch)
            for key in ('neighbor_ids', 'neighbor_mask', 'edge_drop', 'edge_corrupt'):
                permuted[key].copy_(batch[key].flip(3))
            mac.init_hidden(batch.batch_size)
            with torch.no_grad():
                for t in range(batch.max_seq_length):
                    torch.testing.assert_close(original[t], mac.forward(permuted, t), rtol=2e-5, atol=2e-6)


if __name__ == '__main__':
    unittest.main(verbosity=2)
