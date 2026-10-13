"""Deterministic invariants for native attention plus the existing VITA defenses."""
import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('backbone_fixture', ROOT / 'tests/test_vita_qmix_backbone.py')
fixture_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture_module)

import torch
from controllers.n_controller import NMAC
from modules.agents.atten_rnn_agent import ATTRNNAgent
from vita_qmix.config import load_config, schedule, verify_upstream
from vita_qmix.controller import VITAMAC
from vita_qmix.events import gather_senders, replay_transport_cache, transport
from vita_qmix.learner import VITALearner
from vita_qmix.native_attention import NativeAttentionVITAQAgent


def fixture():
    _, batch, info = fixture_module.fixture()
    args = load_config('vita_qmix', '1o_2r_vs_4r', dict(
        comm_backbone='native_qmix_att', comm_fusion='native_concat',
        use_cuda=False, activation_checkpoint=False, comm_sight_range=999.0))
    args.n_agents, args.n_actions = info['n_agents'], info['n_actions']
    args.obs_shape, args.state_shape = info['obs_shape'], info['state_shape']
    mac = VITAMAC(batch.scheme, {'agents': args.n_agents}, args)
    return args, batch, mac


class NativeAttentionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7101)

    def test_pinned_recipe_and_unchanged_schedules(self):
        verify_upstream()
        args, _, mac = fixture()
        self.assertIs(type(mac.agent), NativeAttentionVITAQAgent)
        self.assertIs(type(mac.agent.q_core), ATTRNNAgent)
        self.assertEqual((args.agent, args.att_heads, args.att_embed_dim), ('att_rnn', 4, 32))
        self.assertEqual((args.lr, args.td_lambda, args.grad_norm_clip), (.001, .3, 20))
        legacy = load_config('vita_qmix', '1o_2r_vs_4r')
        for steps in (0, 100000, 256000, 512000, 768000, 1000000, 1152000):
            self.assertEqual(schedule(args, steps), schedule(legacy, steps))
        with self.assertRaises(ValueError):
            load_config('vita_qmix', '1o_2r_vs_4r', {'comm_backbone': 'native_qmix_att'})

    def test_native_q_hidden_and_gradients_with_full_tokens_and_bypassed_defense(self):
        args, batch, mac = fixture()
        mac.agent.eval()
        mac.attack_kind = 'clean'
        mac.t_env = 0
        other = copy.deepcopy(args)
        other.communication = False
        native = NMAC(batch.scheme, {'agents': args.n_agents}, other)
        native.agent.load_state_dict(mac.agent.q_core.state_dict())
        native.agent.eval()
        mac.init_hidden(batch.batch_size)
        native.init_hidden(batch.batch_size)
        ours, reference = [], []
        for t in range(batch.max_seq_length):
            ours.append(mac.forward(batch, t))
            reference.append(native.forward(batch, t))
            torch.testing.assert_close(ours[-1], reference[-1], rtol=2e-5, atol=2e-6)
            torch.testing.assert_close(mac.hidden_states, native.hidden_states, rtol=0, atol=0)
        torch.stack(ours).square().sum().backward()
        torch.stack(reference).square().sum().backward()
        for name, value in mac.agent.q_core.named_parameters():
            torch.testing.assert_close(value.grad, dict(native.agent.named_parameters())[name].grad,
                                       rtol=3e-5, atol=3e-6)
        self.assertTrue(all(p.grad is None for p in mac.agent.communication.parameters()))

    def test_native_initialization_rng_is_preserved(self):
        args, batch, _ = fixture()
        torch.manual_seed(918)
        mac = VITAMAC(batch.scheme, {'agents': 3}, args)
        after = torch.get_rng_state().clone()
        torch.manual_seed(918)
        native = NMAC(batch.scheme, {'agents': 3}, args)
        torch.testing.assert_close(torch.get_rng_state(), after, rtol=0, atol=0)
        for key, value in native.agent.state_dict().items():
            torch.testing.assert_close(value, mac.agent.q_core.state_dict()[key], rtol=0, atol=0)

    def test_no_peer_and_continuous_multihead_gates(self):
        _, _, mac = fixture()
        agent = mac.agent.eval()
        local = torch.randn(6, agent.message_dim)
        peer = torch.randn(6, 2, agent.message_dim)
        ones = torch.ones(6, 2, 1)
        expected_self = agent.q_core.att.tovalues(local)
        output, weight, own = agent.aggregate(local, peer, ones, ones, ones * 0)
        torch.testing.assert_close(output, expected_self, rtol=0, atol=0)
        torch.testing.assert_close(weight, weight * 0, rtol=0, atol=0)
        torch.testing.assert_close(own, torch.ones_like(own), rtol=0, atol=0)
        output, _, own = agent.aggregate(local, peer[:, :0], ones[:, :0], ones[:, :0], ones[:, :0])
        torch.testing.assert_close(output, expected_self, rtol=0, atol=0)
        output, weight, own = agent.aggregate(local, peer, ones, ones * .8, ones * .35)
        self.assertEqual(tuple(weight.shape), (6, 2, 4))
        torch.testing.assert_close(weight.sum(1) + own.squeeze(1), torch.ones(6, 4), rtol=1e-6, atol=1e-6)
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(((weight * .35) <= weight).all())

    def test_selected_peer_scope_dead_padding_and_sender_reordering(self):
        args, batch, mac = fixture()
        mac.agent.eval()
        mac.attack_kind = 'clean'
        changed = copy.deepcopy(batch)
        changed['state'].add_(1000)
        batch['neighbor_mask'][:, :, 0] = 0
        changed['neighbor_mask'][:, :, 0] = 0
        changed['obs'][:, :, 1:] += 1000
        mac.init_hidden(batch.batch_size)
        original = mac.forward(batch, 0)[:, 0]
        mac.init_hidden(batch.batch_size)
        torch.testing.assert_close(original, mac.forward(changed, 0)[:, 0], rtol=0, atol=0)
        batch['neighbor_mask'][:, :, 0] = 1
        reversed_batch = copy.deepcopy(batch)
        for name in ('neighbor_ids', 'neighbor_mask', 'edge_drop', 'edge_corrupt'):
            reversed_batch[name].copy_(batch[name].flip(3))
        mac.init_hidden(batch.batch_size)
        q = mac.forward(batch, 0)
        mac.init_hidden(batch.batch_size)
        torch.testing.assert_close(q, mac.forward(reversed_batch, 0), rtol=2e-5, atol=2e-6)
        batch['neighbor_mask'][:, :, 1] = 0
        batch['alive'][:, :, 1] = 0
        batch['filled'][1, 2:] = 0
        mac.init_hidden(batch.batch_size)
        mac.t_env = 1300000
        previous = None
        for t in range(batch.max_seq_length):
            q = mac.forward(batch, t)
            self.assertTrue(torch.isfinite(q).all())
            if t >= 2:
                torch.testing.assert_close(mac.hidden_states[1], previous[1], rtol=0, atol=0)
            previous = mac.hidden_states.detach().clone()

    def test_node_edge_drop_transport_and_local_self_are_separate(self):
        args, batch, mac = fixture()
        mac.agent.eval()
        mac.init_hidden(batch.batch_size)
        inputs, data, _, prior = mac.prepare_step(batch, 0)
        data['episode_node_mask'] = torch.zeros_like(data['episode_node_mask'])
        data['episode_node_mask'][:, 0] = 1
        data['edge_drop'] = torch.zeros_like(data['edge_drop'])
        data['edge_corrupt'] = torch.zeros_like(data['edge_corrupt'])
        received, mask, _ = transport(inputs, data)
        clean = gather_senders(inputs, data['neighbor_ids'])
        attacked_edges = data['neighbor_ids'] == 0
        self.assertTrue(torch.equal(received[~attacked_edges], clean[~attacked_edges]))
        for row in range(batch.batch_size):
            torch.testing.assert_close(received[row][attacked_edges[row]][0],
                                       received[row][attacked_edges[row]][1], rtol=0, atol=0)
        # A node attack changes transmitted copies, not the receiver's local inputs.
        observed = {}
        handles = []
        for name, module in (('local', mac.agent.q_core.fc1), ('query', mac.agent.q_core.att.toqueries),
                             ('key', mac.agent.q_core.att.tokeys), ('value', mac.agent.q_core.att.tovalues)):
            def hook(module, arguments, label=name):
                observed[label] = arguments[0].detach().clone()
            handles.append(module.register_forward_pre_hook(hook))
        mac.agent(inputs, mac.hidden_states, batch['obs'][:, 0], data, prior, schedule(args, 0))
        for handle in handles:
            handle.remove()
        torch.testing.assert_close(observed['local'], inputs.reshape(-1, inputs.shape[-1]), rtol=0, atol=0)
        torch.testing.assert_close(observed['query'], observed['local'], rtol=0, atol=0)
        torch.testing.assert_close(observed['key'], observed['value'], rtol=0, atol=0)
        torch.testing.assert_close(observed['key'][:, 0], observed['local'], rtol=0, atol=0)
        data['episode_node_mask'].zero_()
        data['edge_corrupt'][0, 1, 0] = 1
        data['edge_drop'][0, 2, 0] = 1
        changed, mask, _ = transport(inputs, data)
        self.assertEqual(mask[0, 2, 0].item(), 0)
        self.assertEqual(changed[0, 2, 0].abs().sum().item(), 0)
        self.assertGreater((changed[0, 1, 0] - clean[0, 1, 0]).abs().sum().item(), 0)
        torch.testing.assert_close(changed[1], clean[1], rtol=0, atol=0)

    def test_supervision_does_not_change_execution_outputs(self):
        _, batch, mac = fixture()
        defense = mac.agent.communication.eval()
        r, k, d = 6, 2, mac.agent.message_dim
        received = torch.randn(r, k, d)
        context = torch.randn(r, mac.agent.cfg.hidden_dim)
        mask = torch.ones(r, k, 1)
        prior = torch.full_like(mask, .3)
        reference = defense(context, received, mask, mask, prior, .73)
        labels = dict(node=torch.zeros_like(mask), edge=torch.ones_like(mask),
                      drop=torch.zeros_like(mask), clean=torch.randn_like(received) * 100)
        supervised = defense(context, received, mask, mask, prior, .73, labels)
        for index in range(4):
            torch.testing.assert_close(reference[index], supervised[index], rtol=0, atol=0)
        for name in ('posterior', 'edge_prob', 'soft_gate', 'recovery_alpha', 'repaired'):
            torch.testing.assert_close(reference[4][name], supervised[4][name], rtol=0, atol=0)
        self.assertIsNotNone(supervised[-1])

    def test_missing_message_keeps_reputation_prior(self):
        _, _, mac = fixture()
        module = mac.agent.communication.temporal_sender_reputation
        prior = torch.rand(6, 2, 1) * .5 + .2
        result = module(prior, torch.randn_like(prior), torch.zeros_like(prior),
                        edge_clean_prob=torch.rand_like(prior))
        torch.testing.assert_close(result['attack_posterior'], prior, rtol=1e-6, atol=1e-6)

    def test_cache_wire_dim_and_finite_full_defense_update(self):
        args, batch, mac = fixture()
        args.cache_transport_directions = True
        cache = replay_transport_cache(batch, mac.agent.message_dim)
        self.assertEqual(cache[0][0].shape[-1], 20)
        self.assertNotEqual(mac.agent.message_dim, mac.agent.cfg.hidden_dim)
        mac.agent.eval()
        mac.init_hidden(batch.batch_size)
        inputs, data, _, prior = mac.prepare_step(batch, 0)
        kwargs = (inputs, mac.hidden_states, batch['obs'][:, 0], data, prior, schedule(args, 1300000))
        direct = mac.agent(*kwargs)
        data['transport_cache'] = cache[0]
        cached = mac.agent(*kwargs)
        torch.testing.assert_close(direct[0], cached[0], rtol=2e-5, atol=2e-6)
        learner = VITALearner(mac, batch.scheme, fixture_module.Logger(), args)
        before = {name: p.detach().clone() for name, p in mac.agent.named_parameters()}
        stats = learner.train(batch, 1300000, 0)
        self.assertTrue(all(math.isfinite(value) for value in stats.values()))
        for prefix in ('q_core.att.', 'communication.risk_adapter.', 'communication.trust_predictor.',
                       'communication.message_recovery.', 'communication.receiver_threshold_router.'):
            self.assertTrue(any(not torch.equal(before[name], p) for name, p in mac.agent.named_parameters()
                                if name.startswith(prefix)), prefix)
        self.assertTrue(all(not p.requires_grad for p in learner.target_mac.parameters()))

    def test_checkpointing_output_gradient_parity(self):
        args, batch, mac = fixture()
        learner = VITALearner(mac, batch.scheme, fixture_module.Logger(), args)
        other = copy.deepcopy(learner)
        other.args.activation_checkpoint = True
        other.mac.args.activation_checkpoint = True
        stats = learner.train(copy.deepcopy(batch), 1300000, 0)
        check = other.train(copy.deepcopy(batch), 1300000, 0)
        for key in ('loss', 'loss_td', 'loss_auxiliary'):
            self.assertAlmostEqual(stats[key], check[key], places=5)
        for name, value in learner.mac.agent.state_dict().items():
            torch.testing.assert_close(value, other.mac.agent.state_dict()[name], rtol=2e-5, atol=2e-6)

    def test_pgd_wire_dim_legal_actions_finite(self):
        args, batch, mac = fixture()
        args.pgd_steps = 1
        mac.agent.eval()
        mac.t_env = 1300000
        mac.attack_kind = 'pgd_joint'
        mac.init_hidden(batch.batch_size)
        q = mac.forward(batch, 0)
        self.assertTrue(torch.isfinite(q).all())
        self.assertTrue(math.isfinite(mac.last_pgd['q_softmax_kl_sum']))
        self.assertGreater(mac.last_pgd['agents'], 0)

    def test_new_checkpoint_load_and_rejection_of_old_architecture(self):
        args, batch, mac = fixture()
        learner = VITALearner(mac, batch.scheme, fixture_module.Logger(), args)
        learner.train(batch, 1300000, 0)
        with tempfile.TemporaryDirectory() as directory:
            learner.save_models(directory)
            restored = VITALearner(VITAMAC(batch.scheme, {'agents': 3}, args), batch.scheme,
                                   fixture_module.Logger(), args)
            restored.load_models(directory)
            for key, value in learner.mac.agent.state_dict().items():
                torch.testing.assert_close(value, restored.mac.agent.state_dict()[key], rtol=0, atol=0)
            legacy = load_config('vita_qmix', '1o_2r_vs_4r', {'use_cuda': False})
            for key in ('n_agents', 'n_actions', 'obs_shape', 'state_shape'):
                setattr(legacy, key, getattr(args, key))
            other = VITALearner(VITAMAC(batch.scheme, {'agents': 3}, legacy), batch.scheme,
                                fixture_module.Logger(), legacy)
            with self.assertRaisesRegex(ValueError, 'architecture mismatch'):
                other.load_models(directory)


if __name__ == '__main__':
    unittest.main(verbosity=2)
