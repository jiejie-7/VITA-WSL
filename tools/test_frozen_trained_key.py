"""Current frozen evaluator and old-checkpoint forward/gradient parity checks."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import tarfile
import types
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('trained_key_fixture', HERE / 'test_trainable_key_risk.py')
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)
import torch
import numpy as np
from components.episode_buffer import EpisodeBatch
from vita_qmix.config import load_config, schedule
from vita_qmix.controller import VITAMAC
from vita_qmix.events import directions, EventSampler, graph
from vita_qmix.runner import scheme_for
import evaluate_frozen_trained_key as evaluation

ROOT = HERE.parent
RUNS = {
    'full': Path('/home/jiejie/VITA/paper-runs/main/1o_2r_vs_4r/VITA_QMIX_ATT/native_backbone_random_only_mixed_gate40_80_1m_20261009/seed1'),
    'interface': Path('/home/jiejie/VITA/paper-runs/development/1o_2r_vs_4r/VITA_QMIX_ATT/recovery_interface_v2_20261014/interface_only/seed1'),
}
BEFORE = Path('/home/jiejie/VITA/paper-runs/development/1o_2r_vs_4r/VITA_QMIX_ATT/key-risk-before-20261015.tar.gz')


def checkpoint_fixture(run):
    config = json.loads((run / 'effective_config.json').read_text())
    config.update(use_cuda=False, activation_checkpoint=False)
    args = load_config('vita_qmix', '1o_2r_vs_4r', config)
    info = config['environment_info']
    for key in ('n_agents', 'n_actions', 'obs_shape', 'state_shape'): setattr(args, key, info[key])
    scheme, groups, preprocess = scheme_for(info, args)
    b, n, steps = 2, args.n_agents, 3
    batch = EpisodeBatch(scheme, groups, b, steps, preprocess=preprocess, device='cpu')
    sampler = EventSampler(args, b, 71, 'seen_random_joint')
    batch.update(sampler.start(np.ones((b, n))), mark_filled=False)
    positions = np.tile(np.arange(n)[None, :, None], (b, 1, 2)).astype(np.float32)
    alive = np.ones((b, n), np.float32)
    ids, masks = graph(positions, alive, np.ones(b), args.max_neighbors, args.comm_sight_range)
    for t in range(steps):
        batch.update(dict(obs=torch.randn(b, n, args.obs_shape), state=torch.randn(b, args.state_shape),
                          avail_actions=torch.ones(b, n, args.n_actions, dtype=torch.int),
                          actions=torch.zeros(b, n, 1, dtype=torch.long), reward=torch.zeros(b, 1),
                          terminated=torch.zeros(b, 1, dtype=torch.uint8), positions=positions,
                          alive=alive[..., None], positions_ready=np.ones((b, 1)),
                          reset=np.full((b, 1), t == 0), neighbor_ids=ids, neighbor_mask=masks,
                          **sampler.step(ids, masks)), ts=t)
    return args, batch, VITAMAC(batch.scheme, {'agents': n}, args)


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(151023)
        torch.set_num_threads(1)

    def test_evaluation_variant_rejects_wrong_policy_and_training(self):
        args, _, _ = fixture.make()
        args.evaluate = True
        evaluation.check_variant(args, 'trained_key_cap')
        for variant in ('full', 'interface'):
            with self.assertRaises(AssertionError): evaluation.check_variant(args, variant)
        args.evaluate = False
        with self.assertRaises(AssertionError): evaluation.check_variant(args, 'trained_key_cap')

    def test_current_controls_preserve_pre_key_checkpoint_q_and_wire_gradients(self):
        with tarfile.open(BEFORE, 'r:gz') as archive:
            source = archive.extractfile('src/vita_qmix/native_attention.py').read()
        old_module = types.ModuleType('vita_qmix.pre_key_native_attention')
        old_module.__package__ = 'vita_qmix'
        exec(compile(source, str(BEFORE) + ':native_attention.py', 'exec'), old_module.__dict__)
        for variant, run in RUNS.items():
            args, batch, current = checkpoint_fixture(run)
            old = copy.deepcopy(current)
            old.agent = old_module.NativeAttentionVITAQAgent(current.agent.message_dim, old.args, old.agent.cfg)
            checkpoint = Path((run / 'FINAL_CHECKPOINT').read_text().strip())
            state = torch.load(checkpoint / 'agent.th', map_location='cpu', weights_only=True)
            for mac in (current, old):
                mac.agent.load_state_dict(state)
                mac.t_env = 1000000; mac.agent.eval(); mac.init_hidden(batch.batch_size)
                for parameter in mac.agent.parameters(): parameter.requires_grad_(False)
            self.assertEqual(current.agent.communication_architecture(), old.agent.communication_architecture())
            for scenario in ('clean', 'seen_random_joint'):
                for mac in (current, old):
                    mac.attack_kind = scenario; mac.init_hidden(batch.batch_size)
                for t in range(batch.max_seq_length):
                    torch.testing.assert_close(current.forward(batch, t), old.forward(batch, t), rtol=0, atol=0)
                    torch.testing.assert_close(current.hidden_states, old.hidden_states, rtol=0, atol=0)
                    torch.testing.assert_close(current.reputation, old.reputation, rtol=0, atol=0)
            current.init_hidden(batch.batch_size)
            inputs, data, _, prior = current.prepare_step(batch, 0)
            data['profile_epsilon'].fill_(.8); data['edge_drop'].zero_()
            data['episode_node_mask'].zero_(); data['episode_node_mask'][:, 0] = 1
            data['edge_corrupt'].fill_(1)
            pair = directions(data['direction_seed'], args.n_agents, 2, current.agent.message_dim, inputs.device)
            gradients = []
            for mac in (current, old):
                override = tuple(x.detach().clone().requires_grad_(True) for x in pair)
                q = mac.agent(inputs, current.hidden_states, batch['obs'][:, 0], data, prior,
                              schedule(args, 1000000), override=override)[0]
                gradients.append((q, torch.autograd.grad(q.square().sum(), override, allow_unused=True)))
            torch.testing.assert_close(gradients[0][0], gradients[1][0], rtol=0, atol=0)
            for a, b in zip(gradients[0][1], gradients[1][1]):
                if a is None or b is None: self.assertIs(a, b)
                else: torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_native_trained_policy_supports_complete_twenty_step_three_start_search(self):
        args, batch, mac = fixture.make()
        args.evaluate = True; args.pgd_steps = 20; args.pgd_step_size = .5
        mac.t_env = 1000000; mac.agent.eval(); mac.init_hidden(batch.batch_size)
        for parameter in mac.agent.parameters(): parameter.requires_grad_(False)
        inputs, data, _, prior = mac.prepare_step(batch, 0)
        data['profile_epsilon'].fill_(.8); data['edge_drop'].zero_(); data['edge_corrupt'].fill_(1)
        data['episode_node_mask'].zero_(); data['episode_node_mask'][:, 0] = 1
        mac._avail = batch['avail_actions'][:, 0]; mac.action_active_mask = torch.ones(batch.batch_size, 1)
        with patch.dict(os.environ, {'VITA_DIAG_GRADIENT': 'complete', 'VITA_DIAG_RESTARTS': '3'}):
            pair = evaluation.strong.strong_pgd(mac, inputs, mac.hidden_states, batch['obs'][:, 0],
                                              data, prior, schedule(args, mac.t_env))
        evaluation.pgd.validate_audit(mac._diagnostic_audit)
        self.assertGreater(mac._strong_search_proof['environment_states'], 0)
        self.assertGreaterEqual(mac._strong_search_proof['minimum_margin_gain'], -1e-6)
        self.assertTrue(all(torch.isfinite(x).all() for x in pair))
        self.assertTrue(all(parameter.grad is None for parameter in mac.agent.parameters()))


if __name__ == '__main__': unittest.main(verbosity=2)
