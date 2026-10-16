"""Semantic checks for the reviewed recovery interface, not performance tests."""
import copy
import importlib.util
import math
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('native_fixture', ROOT / 'tools/test_vita_qmix_native_attention.py')
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
import torch
from vita_qmix.config import load_config, schedule
from vita_qmix.controller import VITAMAC
from vita_qmix.learner import VITALearner


def fixture(decision=False, history=False):
    _, batch, info = native.fixture_module.fixture()
    options = dict(comm_backbone='native_qmix_att', comm_fusion='native_concat',
                   use_cuda=False, activation_checkpoint=False, comm_sight_range=999.,
                   recovery_interface='separated_v1', source_recovery=history,
                   source_reference_revision=2 if history else 1, decision_quality=decision,
                   decision_sample_stride=1)
    args = load_config('vita_qmix', '1o_2r_vs_4r', options)
    for key in ('n_agents', 'n_actions', 'obs_shape', 'state_shape'):
        setattr(args, key, info[key])
    mac = VITAMAC(batch.scheme, {'agents': args.n_agents}, args)
    return args, batch, mac


class InterfaceRevisionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(10313)
        torch.set_num_threads(1)

    def test_configuration_and_architecture_guard(self):
        args, batch, mac = fixture(decision=True)
        self.assertFalse(args.source_recovery)
        self.assertFalse(args.residual_trust)
        self.assertEqual(mac.agent.communication_architecture()['version'], 4)
        self.assertEqual(mac.agent.communication_architecture()['aggregation'],
                         'single_peer_gate_with_local_mass_fallback_v1')
        for changes in ({'recovery_interface': 'bad'}, {'source_reference_revision': 2},
                        {'decision_quality': True, 'source_recovery': True,
                         'comm_backbone': 'native_qmix_att', 'comm_fusion': 'native_concat'}):
            with self.assertRaises(ValueError):
                load_config('vita_qmix', '1o_2r_vs_4r', changes)
        with self.assertRaises(ValueError):
            fixture_args = vars(args).copy()
            fixture_args['reference'] = dict(args.reference, vita_enable_message_recovery=False)
            load_config('vita_qmix', '1o_2r_vs_4r', fixture_args)
        with self.assertRaisesRegex(ValueError, 'immediate communication'):
            load_config('vita_qmix', '1o_2r_vs_4r', dict(vars(args), comm_schedule='reference'))

    def test_checkpoint_roundtrip_and_rejection_of_old_interface(self):
        args, batch, mac = fixture()
        learner = VITALearner(mac, batch.scheme, native.fixture_module.Logger(), args)
        with tempfile.TemporaryDirectory() as directory:
            learner.save_models(directory)
            other = copy.deepcopy(learner)
            other.load_models(directory)
            for name, value in mac.agent.state_dict().items():
                torch.testing.assert_close(value, other.mac.agent.state_dict()[name], rtol=0, atol=0)
            other.args.recovery_interface = other.mac.agent.args.recovery_interface = 'legacy'
            with self.assertRaisesRegex(ValueError, 'architecture mismatch'):
                other.load_models(directory)

    def test_history_revision_does_not_mislabel_legacy_aggregation(self):
        _, _, mac = fixture(history=True)
        mac.args.recovery_interface = 'legacy'
        self.assertEqual(mac.agent.communication_architecture()['aggregation'],
                         'legacy_gate_renormalization_v1')

    def test_aggregation_invariants_cover_multiple_peer_counts(self):
        _, _, mac = fixture()
        agent = mac.agent
        for n in (2, 3, 5, 10):
            r, k = 2 * n, n - 1
            local, peer = torch.randn(r, agent.message_dim), torch.randn(r, k, agent.message_dim)
            valid = torch.ones(r, k, 1)
            gate = torch.rand(r, k, 1)
            result, attention, own = agent.aggregate(local, peer, valid, valid, gate)
            total = (attention * gate).sum(1) + (own + (attention * (1 - gate)).sum(1, keepdim=True)).squeeze(1)
            torch.testing.assert_close(total, torch.ones_like(total), rtol=1e-6, atol=1e-6)
            self.assertTrue(torch.isfinite(result).all())

    def test_partial_communication_reports_actual_not_nominal_contribution(self):
        args, batch, mac = fixture()
        args.comm_schedule = 'reference'
        mac.t_env = 100000
        mac.attack_kind = 'clean'
        mac.agent.eval()
        mac.init_hidden(batch.batch_size)
        mac.forward(batch, 0)
        debug = mac.last_debug
        coefficient = schedule(args, mac.t_env)['comm']
        self.assertGreater(coefficient, 0)
        self.assertLess(coefficient, 1)
        nominal = debug['attention_per_head'] * debug['soft_gate']
        torch.testing.assert_close(debug['contribution_per_head'], coefficient * nominal)
        total = debug['contribution_per_head'].sum(2) + debug['self_contribution_per_head'].squeeze(2)
        torch.testing.assert_close(total, torch.ones_like(total), rtol=1e-6, atol=1e-6)

    def test_immediate_communication_inactive_defense_has_old_q_and_gradients(self):
        args, batch, revised = fixture()
        original_args = copy.deepcopy(args)
        original_args.recovery_interface = 'legacy'
        original = VITAMAC(batch.scheme, {'agents': args.n_agents}, original_args)
        original.agent.load_state_dict(revised.agent.state_dict())
        for mac in (original, revised):
            mac.t_env = 0
            mac.attack_kind = 'clean'
            mac.agent.eval()
            mac.init_hidden(batch.batch_size)
        left, right = [], []
        for t in range(batch.max_seq_length):
            left.append(original.forward(batch, t))
            right.append(revised.forward(batch, t))
            torch.testing.assert_close(left[-1], right[-1], rtol=2e-5, atol=2e-6)
        torch.stack(left).square().sum().backward()
        torch.stack(right).square().sum().backward()
        for name, parameter in original.agent.q_core.named_parameters():
            torch.testing.assert_close(parameter.grad, dict(revised.agent.q_core.named_parameters())[name].grad,
                                       rtol=3e-5, atol=3e-6)

    def test_single_gate_mass_conservation_and_exact_local_fallback(self):
        _, _, mac = fixture()
        agent = mac.agent
        r, k, d = 4, 2, agent.message_dim
        local, peer = torch.randn(r, d), torch.randn(r, k, d)
        valid = torch.ones(r, k, 1)
        gate = torch.rand(r, k, 1) * .8 + .1
        _, attention, own = agent.aggregate(local, peer, valid, valid, gate)
        contribution = attention * gate
        local_contribution = own + (attention * (1 - gate)).sum(1, keepdim=True)
        torch.testing.assert_close(contribution.sum(1) + local_contribution.squeeze(1),
                                   torch.ones(r, 4), rtol=1e-6, atol=1e-6)
        self.assertTrue((contribution <= gate + 1e-6).all())
        output, _, _ = agent.aggregate(local, peer, valid, valid, valid * 0)
        torch.testing.assert_close(output, agent.q_core.att.tovalues(local), rtol=0, atol=0)

    def test_gate_scales_peer_once_not_through_logits_or_second_gate(self):
        _, _, mac = fixture()
        agent = mac.agent
        local, peer = torch.randn(4, agent.message_dim), torch.randn(4, 2, agent.message_dim)
        valid = torch.ones(4, 2, 1)
        first, a, _ = agent.aggregate(local, peer, valid, valid, valid * .2)
        second, b, _ = agent.aggregate(local, peer, valid, valid, valid * .4)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(b * .4, 2 * a * .2, rtol=0, atol=0)
        self.assertGreater((first - second).abs().sum().item(), 0)

    def test_completely_closed_edge_cannot_change_any_q_through_its_key(self):
        _, _, mac = fixture()
        agent = mac.agent
        local, peer = torch.randn(4, agent.message_dim), torch.randn(4, 2, agent.message_dim)
        valid = torch.ones(4, 2, 1)
        gate = valid.clone(); gate[:, 1] = 0
        changed = peer.clone(); changed[:, 1] += 100
        before = agent.aggregate(local, peer, valid, valid, gate)[0]
        after = agent.aggregate(local, changed, valid, valid, gate)[0]
        torch.testing.assert_close(before, after, rtol=0, atol=0)

    def test_missing_candidate_has_full_repaired_content_and_structural_availability(self):
        _, _, mac = fixture()
        rec = mac.agent.communication.message_recovery
        context = torch.randn(4, mac.agent.cfg.hidden_dim)
        raw = torch.zeros(4, 2, mac.agent.message_dim)
        repaired = torch.randn_like(raw)
        ones = torch.ones(4, 2, 1)
        outcomes = []
        for support in (1., .4):
            out = rec(raw, context, ones * .01, ones * 0, ones, ones * 0, trust_strength=1.,
                      prediction=(repaired, ones * .9, ones * .1), repair_support=ones * support,
                      separated_routing=True)
            torch.testing.assert_close(out['candidate_messages'], repaired, rtol=0, atol=0)
            torch.testing.assert_close(out['candidate_mask'], ones, rtol=0, atol=0)
            outcomes.append(out['edge_usability'])
        torch.testing.assert_close(outcomes[0], outcomes[1], rtol=0, atol=0)
        zero = rec(raw, context, ones * .01, ones * 0, ones, ones * 0, trust_strength=1.,
                   prediction=(repaired, ones * .9, ones * .1), repair_support=ones * 0,
                   separated_routing=True)
        self.assertEqual(zero['candidate_mask'].count_nonzero().item(), 0)
        cold = rec(raw, context, ones * .01, ones * 0, ones, ones * 0, trust_strength=0.,
                   prediction=(repaired, ones * .9, ones * .1), separated_routing=True)
        self.assertEqual(cold['candidate_mask'].count_nonzero().item(), 0)

    def test_reconstruction_keeps_original_local_context_gradient(self):
        _, _, mac = fixture()
        rec = mac.agent.communication.message_recovery
        context = torch.randn(4, mac.agent.cfg.hidden_dim, requires_grad=True)
        received = torch.randn(4, 2, mac.agent.message_dim)
        ones = torch.ones(4, 2, 1)
        torch.nn.init.normal_(rec.message_head.weight, std=.01)
        out = rec(received, context, ones * .2, ones * .3, ones, ones,
                  trust_strength=1., separated_routing=True)
        gradient = torch.autograd.grad(out['repaired_messages'].sum(), context)[0]
        self.assertGreater(gradient.abs().sum().item(), 0)

    def test_expired_or_unsupported_history_has_zero_effect_on_prediction(self):
        _, _, mac = fixture(history=True)
        rec = mac.agent.communication.message_recovery
        torch.nn.init.normal_(rec.message_head.weight, std=.01)
        torch.nn.init.normal_(rec.confidence_head.weight, std=.01)
        received = torch.randn(4, 2, mac.agent.message_dim)
        context = torch.randn(4, mac.agent.cfg.hidden_dim)
        ones = torch.ones(4, 2, 1)
        for history in (dict(value=torch.randn_like(received), support=ones, age=ones * 50),
                        dict(value=torch.randn_like(received), support=ones * 0, age=ones * 0)):
            changed = dict(history, value=history['value'] + 100)
            inputs = (context, received, ones, ones, ones * .2)
            a, support_a = rec.predict_source(*inputs, history, 50., 2, ones * .2, ones * .3)
            b, support_b = rec.predict_source(*inputs, changed, 50., 2, ones * .2, ones * .3)
            for index in (0, 1):
                torch.testing.assert_close(a[index], b[index], rtol=0, atol=0)
            torch.testing.assert_close(support_a, support_b, rtol=0, atol=0)

    def test_bad_link_reference_and_current_target_are_excluded(self):
        _, _, mac = fixture(history=True)
        rec = mac.agent.communication.message_recovery
        torch.nn.init.normal_(rec.message_head.weight, std=.01)
        context = torch.randn(4, mac.agent.cfg.hidden_dim)
        received = torch.randn(4, 2, mac.agent.message_dim, requires_grad=True)
        ones = torch.ones(4, 2, 1)
        history = dict(value=torch.randn_like(received), support=ones, age=ones * 0)
        edge = ones * 0; edge[:, 1] = 1
        out, _ = rec.predict_source(context, received, ones, ones, ones * .2, history, 50.,
                                    2, ones * .2, edge)
        gradient = torch.autograd.grad(out[0][:, 0].sum(), received)[0]
        torch.testing.assert_close(gradient, torch.zeros_like(gradient), rtol=0, atol=0)
        changed = received.detach().clone(); changed[:, 1] += 100
        other, _ = rec.predict_source(context, changed, ones, ones, ones * .2, history, 50.,
                                      2, ones * .2, edge)
        torch.testing.assert_close(out[0][:, 0], other[0][:, 0], rtol=0, atol=0)

    def test_teacher_keeps_other_actual_candidates_masks_and_gates(self):
        args, batch, mac = fixture(decision=True)
        teacher = copy.deepcopy(mac.agent).eval()
        for parameter in teacher.parameters(): parameter.requires_grad_(False)
        r, k, d = 6, 2, mac.agent.message_dim
        local = torch.randn(r, d); received = torch.randn(r, k, d)
        repaired = torch.randn_like(received, requires_grad=True)
        ones = torch.ones(r, k, 1)
        background = dict(candidate=torch.randn_like(received), candidate_mask=ones,
                          soft_gate=ones.clone(), attention_trust=ones * .7)
        background['soft_gate'][:, 1] = 0
        labels = dict(node=ones * 0, edge=ones * 0, drop=ones * 0, clean=torch.randn_like(received))
        labels['edge'][:, 0] = 1
        def auxiliary():
            return dict(loss_sender_mask=ones, node_target=labels['node'], repair_alpha=ones * .4,
                        raw_quality=ones * .7, repair_quality=ones * .6,
                        decision_raw_quality=(ones * .7).requires_grad_(),
                        decision_repair_quality=(ones * .6).requires_grad_(),
                        gate_prediction=(ones * .6).requires_grad_())
        recorded = []
        aggregate = teacher.aggregate
        def capture(local, candidate, valid, trust, gate):
            recorded.append((candidate.detach().clone(), valid.detach().clone(),
                             trust.detach().clone(), gate.detach().clone()))
            return aggregate(local, candidate, valid, trust, gate)
        teacher.aggregate = capture
        mac.agent.decision_supervision(local, torch.zeros(r, args.rnn_hidden_dim), received, repaired,
                                       ones, ones, ones, auxiliary(), labels, torch.ones(r, args.n_actions),
                                       teacher, 0, background)
        self.assertEqual(len(recorded), 3)
        for candidate, valid, trust, gate in recorded:
            for actual, expected in ((candidate[:, 1], background['candidate'][:, 1]),
                                     (valid[:, 1], background['candidate_mask'][:, 1]),
                                     (trust[:, 1], background['attention_trust'][:, 1]),
                                     (gate[:, 1], background['soft_gate'][:, 1])):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(gate[:, 0], ones[:, 0], rtol=0, atol=0)

    def test_finite_replay_and_label_independence_without_history(self):
        args, batch, mac = fixture(decision=True)
        learner = VITALearner(mac, batch.scheme, native.fixture_module.Logger(), args)
        stats = learner.train(batch, 1300000, 0)
        self.assertTrue(all(math.isfinite(value) for value in stats.values()))
        self.assertGreater(stats['decision_samples'], 0)
        self.assertIsNone(mac.source_history)
        self.assertIsNone(mac.teacher_backgrounds)
        self.assertTrue(all(p.grad is None for p in learner.target_mac.parameters()))
        defense = mac.agent.communication
        context = torch.randn(6, mac.agent.cfg.hidden_dim)
        raw = torch.randn(6, 2, mac.agent.message_dim)
        ones = torch.ones(6, 2, 1)
        a = defense(context, raw, ones, ones, ones * .2, .8)
        labels = dict(node=ones, edge=ones, drop=ones, clean=raw * 100)
        b = defense(context, raw, ones, ones, ones * .2, .8, labels)
        for index in range(4): torch.testing.assert_close(a[index], b[index], rtol=0, atol=0)

    def test_teacher_objective_does_not_add_a_context_gradient(self):
        for history in (False, True):
            _, _, mac = fixture(decision=True, history=history)
            defense = mac.agent.communication
            context = torch.randn(6, mac.agent.cfg.hidden_dim, requires_grad=True)
            raw = torch.randn(6, 2, mac.agent.message_dim)
            ones = torch.ones(6, 2, 1)
            labels = dict(node=ones * 0, edge=ones, drop=ones * 0, clean=raw * .9)
            source = (dict(value=raw.clone(), support=ones, age=ones * 0) if history else None)
            result = defense(context, raw, ones, ones, ones * .2, .8, labels,
                             source=source, decision_sample=True)
            auxiliary = result[-1]
            objective = (auxiliary['decision_repaired'].square().sum() +
                         auxiliary['decision_raw_quality'].sum() +
                         auxiliary['decision_repair_quality'].sum())
            gradient = torch.autograd.grad(objective, context, allow_unused=True)[0]
            self.assertIsNone(gradient)

    def test_reviewed_interfaces_preserve_auditable_white_box_gradients(self):
        from frozen_pgd_diagnostics import audit_gradient
        from vita_qmix.events import directions
        for history in (False, True):
            args, batch, mac = fixture(history=history)
            mac.t_env = 1300000
            mac.agent.eval()
            mac.init_hidden(batch.batch_size)
            inputs, data, _, prior = mac.prepare_step(batch, 0)
            data['episode_node_mask'].fill_(1.)
            data['edge_drop'].zero_()
            data['edge_corrupt'].fill_(1.)
            n, k = data['neighbor_ids'].shape[1:]
            start = tuple(value / value.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                          for value in directions(data['direction_seed'], n, k, mac.agent.message_dim,
                                                  inputs.device))
            call = lambda pair: mac.agent(inputs, mac.hidden_states, batch['obs'][:, 0], data, prior,
                                          schedule(args, mac.t_env), override=pair)[0]
            with torch.no_grad():
                greedy = call(start).argmax(-1, keepdim=True)
            report = audit_gradient(call, start, greedy, batch['avail_actions'][:, 0],
                                    torch.ones(batch.batch_size, n))
            probes = [row for row in report['probes'] if row['probe'] == 'complete']
            self.assertTrue(report['exact_forward_parity'])
            self.assertTrue(probes)
            self.assertLess(min(row['errors']['complete'] for row in probes), 1e-3)

    def test_precommunication_teacher_schedule_does_not_require_missing_diagnostics(self):
        args, batch, mac = fixture(decision=True)
        args.comm_schedule = 'reference'
        learner = VITALearner(mac, batch.scheme, native.fixture_module.Logger(), args)
        stats = learner.train(batch, 0, 0)
        self.assertTrue(all(math.isfinite(value) for value in stats.values()))
        self.assertIsNone(mac.teacher_backgrounds)

    def test_checkpoint_recompute_with_defended_teacher_background(self):
        args, batch, mac = fixture(decision=True, history=True)
        learner = VITALearner(mac, batch.scheme, native.fixture_module.Logger(), args)
        other = copy.deepcopy(learner)
        other.args.activation_checkpoint = other.mac.args.activation_checkpoint = True
        other.mac.args.activation_checkpoint_stride = 2
        a = learner.train(copy.deepcopy(batch), 1300000, 0)
        b = other.train(copy.deepcopy(batch), 1300000, 0)
        for key in ('loss', 'loss_td', 'loss_auxiliary', 'loss_decision'):
            self.assertAlmostEqual(a[key], b[key], places=5)
        for name, value in mac.agent.state_dict().items():
            torch.testing.assert_close(value, other.mac.agent.state_dict()[name], rtol=2e-5, atol=2e-6)


if __name__ == '__main__':
    unittest.main(verbosity=2)
