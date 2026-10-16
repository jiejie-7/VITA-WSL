"""Whole-module removal and retained-path checks, not performance evidence."""
import copy
import importlib.util
import json
import math
from pathlib import Path
import tarfile
import tempfile
import types
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('core_fixture', HERE / 'test_trainable_key_risk.py')
fixture = importlib.util.module_from_spec(spec); spec.loader.exec_module(fixture)
import torch
from vita_qmix.config import load_config, schedule
from vita_qmix.controller import VITAMAC
from vita_qmix.learner import VITALearner
from vita_qmix.core_ablations import NoMessageRecovery

BACKUP = Path('/home/jiejie/VITA/paper-runs/ablations/1o_2r_vs_4r/VITA_QMIX_ATT/whole_module_key_1m_20261015.before_source.tar.gz')
FULL = Path('/home/jiejie/VITA/paper-runs/development/1o_2r_vs_4r/VITA_QMIX_ATT/key_node_odds_cap_1m_20261015/seed1')


def make(arm):
    args, batch, _ = fixture.make()
    args.module_ablation = arm
    if arm == 'wo_trust': args.key_risk_policy = 'none'
    torch.manual_seed(151017)
    return args, batch, VITAMAC(batch.scheme, {'agents': args.n_agents}, args)


def learner(mac, batch, args):
    return VITALearner(mac, batch.scheme, fixture.fixture.native.fixture_module.Logger(), args)


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(151017); torch.set_num_threads(1)

    def test_config_and_explicit_architecture_contract(self):
        for arm in ('wo_trust', 'wo_recovery'):
            args, _, mac = make(arm)
            checked = load_config('vita_qmix', '1o_2r_vs_4r', dict(vars(args)))
            self.assertEqual(checked.module_ablation, arm)
            arch = mac.agent.communication_architecture()
            self.assertEqual(arch['version'], 6)
            self.assertEqual(arch['active_modules']['trust'], arm != 'wo_trust')
            self.assertEqual(arch['active_modules']['recovery'], arm != 'wo_recovery')
        args, _, mac = make('none')
        self.assertEqual(mac.agent.communication_architecture()['version'], 5)
        self.assertNotIn('module_ablation', mac.agent.communication_architecture())
        for change in ({'module_ablation': 'bad'}, {'module_ablation': 'wo_trust'},
                       {'module_ablation': 'wo_recovery', 'source_recovery': True},
                       {'module_ablation': 'wo_recovery', 'recovery_interface': 'legacy'}):
            with self.assertRaises(ValueError): load_config('vita_qmix', '1o_2r_vs_4r', dict(vars(args), **change))

    def test_retained_initialization_mixer_and_rng_are_identical(self):
        args, batch, _ = make('none')
        torch.manual_seed(151018)
        full = VITAMAC(batch.scheme, {'agents': args.n_agents}, args)
        full_learner = learner(full, batch, args); rng = torch.get_rng_state().clone()
        for arm in ('wo_trust', 'wo_recovery'):
            opts = copy.deepcopy(args); opts.module_ablation = arm
            if arm == 'wo_trust': opts.key_risk_policy = 'none'
            torch.manual_seed(151018)
            ablated = VITAMAC(batch.scheme, {'agents': opts.n_agents}, opts)
            other = learner(ablated, batch, opts)
            torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
            for name, value in ablated.agent.state_dict().items():
                torch.testing.assert_close(value, full.agent.state_dict()[name], rtol=0, atol=0)
            for name, value in other.mixer.state_dict().items():
                torch.testing.assert_close(value, full_learner.mixer.state_dict()[name], rtol=0, atol=0)

    def test_no_recovery_has_no_parameters_and_never_reopens_dropped_edges(self):
        _, _, mac = make('wo_recovery'); defense = mac.agent.communication
        recovery = defense.message_recovery
        self.assertIsInstance(recovery, NoMessageRecovery)
        self.assertEqual(list(recovery.parameters()), [])
        self.assertFalse(any('message_recovery.' in name for name, _ in mac.agent.named_parameters()))
        r, k, d = 6, 2, mac.agent.message_dim
        received = torch.randn(r, k, d); context = torch.randn(r, defense.cfg.hidden_dim)
        ones = torch.ones(r, k, 1); mask = ones.clone(); mask[:, 0] = 0; received[:, 0] = 0
        out = recovery(received, context, ones * .2, ones * .4, ones, mask, trust_strength=1., separated_routing=True)
        torch.testing.assert_close(out['candidate_messages'], received, rtol=0, atol=0)
        torch.testing.assert_close(out['candidate_mask'], mask, rtol=0, atol=0)
        self.assertEqual(out['repair_alpha'].count_nonzero().item(), 0)
        self.assertEqual(out['repair_confidence'].count_nonzero().item(), 0)
        self.assertEqual(out['recovery_loss'].item(), 0)
        torch.testing.assert_close(out['edge_usability'], mask * .6, rtol=1e-6, atol=1e-6)

    def test_no_trust_has_no_risk_router_parameters_or_temporal_state(self):
        args, batch, mac = make('wo_trust'); defense = mac.agent.communication
        for name in ('risk_adapter', 'trust_predictor', 'temporal_sender_reputation', 'receiver_threshold_router'):
            self.assertIsNone(getattr(defense, name))
        names = list(dict(mac.agent.named_parameters()))
        for prefix in ('risk_adapter', 'trust_predictor', 'receiver_threshold_router'):
            self.assertFalse(any('communication.' + prefix in name for name in names))
        self.assertEqual(args.key_risk_policy, 'none')
        mac.t_env = 1000000; mac.agent.eval(); mac.init_hidden(batch.batch_size)
        for t in range(batch.max_seq_length):
            mac.forward(batch, t)
            for name in ('posterior', 'edge_prob'):
                self.assertEqual(mac.last_debug[name].count_nonzero().item(), 0)
            self.assertEqual(mac.reputation.count_nonzero().item(), 0)

    def test_no_trust_retains_recovery_and_exposes_loss_of_observed_risk_trigger(self):
        _, _, mac = make('wo_trust'); defense = mac.agent.communication
        context = torch.randn(4, defense.cfg.hidden_dim)
        received = torch.randn(4, 2, mac.agent.message_dim)
        ones = torch.ones(4, 2, 1); mask = ones.clone(); mask[:, 0] = 0; received[:, 0] = 0
        torch.nn.init.normal_(defense.message_recovery.message_head.weight, std=.1)
        candidate, available, _, _, debug, _ = defense(context, received, ones, mask, ones * .95, 1.)
        self.assertGreater((candidate[:, 0] - received[:, 0]).abs().sum().item(), 0)
        self.assertTrue((available[:, 0] == 1).all())
        self.assertEqual(debug['recovery_alpha'][:, 1].count_nonzero().item(), 0)
        torch.testing.assert_close(candidate[:, 1], received[:, 1], rtol=0, atol=0)
        self.assertGreater(sum(p.numel() for p in defense.message_recovery.parameters()), 0)

    def test_labels_and_prior_do_not_leak_into_ablated_execution(self):
        for arm in ('wo_trust', 'wo_recovery'):
            _, _, mac = make(arm); defense = mac.agent.communication
            context = torch.randn(4, defense.cfg.hidden_dim)
            received = torch.randn(4, 2, mac.agent.message_dim)
            ones = torch.ones(4, 2, 1); mask = ones.clone(); mask[:, 0] = 0; received[:, 0] = 0
            prior = ones * .3
            labels = dict(clean=torch.randn_like(received), node=ones * 0, edge=ones.clone(), drop=1 - mask)
            plain = defense(context, received, ones, mask, prior, 1.)
            supervised = defense(context, received, ones, mask, prior, 1., labels)
            for i in range(4): torch.testing.assert_close(plain[i], supervised[i], rtol=0, atol=0)
            changed = dict(labels, node=ones.clone(), edge=ones * 0, clean=labels['clean'] + 100)
            other = defense(context, received, ones, mask, prior, 1., changed)
            for i in range(4): torch.testing.assert_close(plain[i], other[i], rtol=0, atol=0)
            if arm == 'wo_trust':
                other = defense(context, received, ones, mask, ones * .99, 1.)
                for i in range(4): torch.testing.assert_close(plain[i], other[i], rtol=0, atol=0)
                self.assertEqual(set(supervised[-1]), {'recovery_sum', 'safe_count'})

    def test_zero_strength_preserves_q_hidden_and_backbone_gradients(self):
        for arm in ('wo_trust', 'wo_recovery'):
            _, batch, full = make('none'); _, _, ablated = make(arm)
            for mac in (full, ablated):
                mac.t_env = 0; mac.attack_kind = 'seen_random_joint'; mac.agent.eval(); mac.init_hidden(batch.batch_size)
            outputs = []
            for t in range(batch.max_seq_length):
                left, right = full.forward(batch, t), ablated.forward(batch, t)
                torch.testing.assert_close(left, right, rtol=0, atol=0)
                torch.testing.assert_close(full.hidden_states, ablated.hidden_states, rtol=0, atol=0)
                outputs.append((left, right))
            for index in (0, 1): torch.stack([x[index] for x in outputs]).square().sum().backward()
            for name, parameter in full.agent.q_core.named_parameters():
                torch.testing.assert_close(parameter.grad, dict(ablated.agent.q_core.named_parameters())[name].grad, rtol=0, atol=0)

    def test_full_strength_learning_keeps_only_retained_auxiliary_paths(self):
        for arm in ('wo_trust', 'wo_recovery'):
            args, batch, mac = make(arm); value = learner(mac, batch, args)
            stats = value.train(batch, 1000000, 0)
            self.assertTrue(all(math.isfinite(x) for x in stats.values()))
            prefix = 'communication.message_recovery.' if arm == 'wo_trust' else 'communication.trust_predictor.'
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum().item() > 0
                                for name, p in mac.agent.named_parameters() if name.startswith(prefix)))
            self.assertTrue(all(not p.requires_grad and p.grad is None for p in value.target_mac.agent.parameters()))

    def test_activation_checkpoint_replay_matches_without_checkpoint(self):
        for arm in ('wo_trust', 'wo_recovery'):
            args, batch, mac = make(arm); value = learner(mac, batch, args); other = copy.deepcopy(value)
            other.args.activation_checkpoint = other.mac.args.activation_checkpoint = True
            other.args.activation_checkpoint_stride = other.mac.args.activation_checkpoint_stride = 2
            value.train(batch, 1000000, 0); other.train(batch, 1000000, 0)
            for name, parameter in value.mac.agent.state_dict().items():
                torch.testing.assert_close(parameter, other.mac.agent.state_dict()[name], rtol=2e-5, atol=2e-6)

    def test_checkpoint_roundtrip_and_cross_ablation_rejection(self):
        for arm in ('wo_trust', 'wo_recovery'):
            args, batch, mac = make(arm); value = learner(mac, batch, args)
            with tempfile.TemporaryDirectory() as path:
                value.save_models(path); other = copy.deepcopy(value); other.load_models(path)
                for name, tensor in mac.agent.state_dict().items():
                    torch.testing.assert_close(tensor, other.mac.agent.state_dict()[name], rtol=0, atol=0)
                other.args.module_ablation = other.mac.args.module_ablation = 'none'
                with self.assertRaisesRegex(ValueError, 'architecture mismatch'): other.load_models(path)

    def test_actual_full_checkpoint_matches_before_ablation_source_and_gradients(self):
        from test_frozen_trained_key import checkpoint_fixture
        args, batch, current = checkpoint_fixture(FULL)
        with tarfile.open(BACKUP, 'r:gz') as archive:
            source = archive.extractfile('src/vita_qmix/native_attention.py').read()
        module = types.ModuleType('vita_qmix.pre_core_ablation'); module.__package__ = 'vita_qmix'
        exec(compile(source, str(BACKUP) + ':native_attention.py', 'exec'), module.__dict__)
        old = copy.deepcopy(current)
        old.agent = module.NativeAttentionVITAQAgent(current.agent.message_dim, old.args, old.agent.cfg)
        checkpoint = Path((FULL / 'FINAL_CHECKPOINT').read_text().strip())
        state = torch.load(checkpoint / 'agent.th', map_location='cpu', weights_only=True)
        for mac in (current, old):
            mac.agent.load_state_dict(state); mac.t_env = 1000000; mac.agent.eval(); mac.init_hidden(batch.batch_size)
        self.assertEqual(current.agent.communication_architecture(), old.agent.communication_architecture())
        for t in range(batch.max_seq_length):
            torch.testing.assert_close(current.forward(batch, t), old.forward(batch, t), rtol=0, atol=0)
        inputs, data, _, prior = current.prepare_step(batch, 0)
        received = current.agent.message_dim
        from vita_qmix.events import directions
        pair = directions(data['direction_seed'], args.n_agents, 2, received, inputs.device)
        outcomes = []
        for mac in (current, old):
            override = tuple(x.detach().requires_grad_(True) for x in pair)
            q = mac.agent(inputs, current.hidden_states.detach(), batch['obs'][:, 0], data, prior,
                          schedule(args, 1000000), override=override)[0]
            outcomes.append((q, torch.autograd.grad(q.square().sum(), override, allow_unused=True)))
        torch.testing.assert_close(outcomes[0][0], outcomes[1][0], rtol=0, atol=0)
        for a, b in zip(outcomes[0][1], outcomes[1][1]):
            if a is None or b is None: self.assertIs(a, b)
            else: torch.testing.assert_close(a, b, rtol=0, atol=0)


if __name__ == '__main__': unittest.main(verbosity=2)
