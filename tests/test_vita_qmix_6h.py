"""CPU-only adaptation checks: no SC2 reset, GPU allocation or training process."""
import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('backbone_fixture', ROOT / 'tests/test_vita_qmix_backbone.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

import numpy as np
import torch
from components.episode_buffer import EpisodeBatch
from controllers.n_controller import NMAC
from envs.starcraft import StarCraft2Env
from vita_qmix.config import load_config, schedule, verify_upstream
from vita_qmix.controller import VITAMAC
from vita_qmix.events import EventSampler, graph
from vita_qmix.learner import VITALearner
from vita_qmix.runner import MetadataParallelRunner, scheme_for

tools_spec = importlib.util.spec_from_file_location('sixh_launcher', ROOT / 'tools/run_vita_native_6h_wsl.py')
launcher = importlib.util.module_from_spec(tools_spec)
tools_spec.loader.exec_module(launcher)


def fixture():
    overrides, report = launcher.prepare()
    overrides.update(use_cuda=False, activation_checkpoint=False)
    args = load_config('vita_qmix', '6h_vs_8z', overrides)
    info = report['environment_info']
    args.n_agents, args.n_actions = info['n_agents'], info['n_actions']
    args.obs_shape, args.state_shape = info['obs_shape'], info['state_shape']
    scheme, groups, preprocess = scheme_for(info, args)
    b, n, length = 2, 6, 5
    batch = EpisodeBatch(scheme, groups, b, length, preprocess=preprocess, device='cpu')
    alive = np.ones((b, n), np.float32)
    positions = np.tile(np.arange(n)[None, :, None], (b, 1, 2)).astype(np.float32) * 10
    ids, masks = graph(positions, alive, np.ones(b), 5, 999.)
    sampler = EventSampler(args, b, 710, 'seen_random_joint')
    batch.update(sampler.start(alive), mark_filled=False)
    for t in range(length):
        batch.update(dict(obs=torch.randn(b, n, args.obs_shape),
                          state=torch.randn(b, args.state_shape),
                          avail_actions=torch.ones(b, n, args.n_actions, dtype=torch.int),
                          actions=torch.zeros(b, n, 1, dtype=torch.long),
                          reward=torch.randn(b, 1), terminated=torch.zeros(b, 1, dtype=torch.uint8),
                          alive=alive[..., None], positions=positions,
                          positions_ready=np.ones((b, 1)), reset=np.full((b, 1), t == 0),
                          neighbor_ids=ids, neighbor_mask=masks, **sampler.step(ids, masks)), ts=t)
    return args, batch, VITAMAC(batch.scheme, groups, args)


class SixHTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(610)

    def test_initial_sc2_startup_serial_then_resets_parallel(self):
        events = []

        class Connection:
            def __init__(self, index):
                self.index = index

            def send(self, command):
                self_command = ("reset", None)
                if command != self_command:
                    raise AssertionError(command)
                events.append(("send", self.index))

        runner = MetadataParallelRunner.__new__(MetadataParallelRunner)
        runner.batch_size = 2
        runner.connections = [Connection(0), Connection(1)]
        runner._environments_started = False

        def receive(index):
            events.append(("receive", index))
            return {"worker": index}

        runner.receive = receive
        self.assertEqual(runner._reset_workers(), {0: {"worker": 0}, 1: {"worker": 1}})
        self.assertEqual(events, [("send", 0), ("receive", 0), ("send", 1), ("receive", 1)])
        events.clear()
        runner._reset_workers()
        self.assertEqual(events, [("send", 0), ("send", 1), ("receive", 0), ("receive", 1)])

    def test_evaluation_interval_changes_no_training_parameters(self):
        original, _ = launcher.prepare('mixed')
        sparse, _ = launcher.prepare('mixed', test_interval=80000)
        self.assertEqual({key for key in original if original[key] != sparse[key]},
                         {'test_interval'})
        self.assertEqual(sparse['test_interval'], 80000)
        self.assertEqual(sparse['test_nepisode'], 32)
        with self.assertRaises(ValueError):
            launcher.prepare('mixed', test_interval=0)

    def test_upstream_map_specific_recipe_and_other_maps_unchanged(self):
        verify_upstream()
        for method in ('qmix', 'qmix_att', 'vita_qmix'):
            cfg = load_config(method, '6h_vs_8z', {'use_cuda': False})
            self.assertEqual((cfg.epsilon_anneal_time, cfg.td_lambda), (500000, .3))
            self.assertEqual((cfg.max_neighbors, cfg.comm_sight_range), (5, 999.))
        for map_name in ('MMM2', '1o_2r_vs_4r'):
            cfg = load_config('vita_qmix', map_name)
            self.assertEqual((cfg.epsilon_anneal_time, cfg.td_lambda, cfg.comm_sight_range),
                             (100000, .6, 9.))

    def test_launch_guard_refuses_concurrent_tmc(self):
        with patch.object(launcher.subprocess, 'check_output', return_value='42 python run_tmc_mixed_20261010.py --phase train'):
            with self.assertRaisesRegex(RuntimeError, 'Refusing GPU/SC2 overlap'):
                launcher.assert_idle()
        with patch.object(launcher.subprocess, 'check_output', return_value='42 python idle_service.py'):
            launcher.assert_idle()

    def test_clean_mixed_pair_and_absolute_warmup(self):
        mixed, report = launcher.prepare('mixed')
        clean, _ = launcher.prepare('clean')
        self.assertEqual({key for key in mixed if mixed[key] != clean[key]},
                         {'attack_scenario', 'eval_scenario'})
        args = load_config('vita_qmix', '6h_vs_8z', mixed)
        self.assertEqual(schedule(args, 0)['comm'], 1.)
        self.assertEqual(schedule(args, 768000)['gate'], 0.)
        self.assertEqual(schedule(args, 960000)['gate'], .5)
        self.assertEqual(schedule(args, 1152000)['gate'], 1.)
        self.assertEqual(schedule(args, 256000)['trust'], 0.)
        self.assertEqual(schedule(args, 384000)['trust'], .1)
        self.assertEqual(schedule(args, 512000)['trust'], .2)
        shorter, _ = launcher.prepare('mixed', budget=6000000)
        shorter_args = load_config('vita_qmix', '6h_vs_8z', shorter)
        for t in (0, 256000, 512000, 768000, 960000, 1152000):
            self.assertEqual(schedule(shorter_args, t), schedule(args, t))
        original = json.loads((launcher.SOURCE / 'effective_config.json').read_text())
        changed = {k for k in original['reference']
                   if original['reference'][k] != mixed['reference'][k]}
        self.assertEqual(changed, set(launcher.SIXH_DEFENSE_WARMUP))
        self.assertEqual(original['reference']['vita_trust_gate_delay_updates'], 40)
        self.assertEqual(report['environment_info']['episode_limit'], 150)

    def test_all_living_peers_included_but_dead_and_self_masked(self):
        pos = np.tile(np.arange(6)[None, :, None], (1, 1, 2)).astype(np.float32) * 10
        alive = np.ones((1, 6))
        ids, mask = graph(pos, alive, np.ones(1), 5, 999.)
        self.assertEqual(mask.sum(), 30)
        for i in range(6):
            self.assertEqual(set(ids[0, i]), set(range(6)) - {i})
        alive[:, 2] = 0
        ids, mask = graph(pos, alive, np.ones(1), 5, 999.)
        self.assertEqual(mask.sum(), 20)
        self.assertFalse(mask[0, 2].any())
        self.assertFalse(mask[ids == 2].any())

    def test_clean_zero_defense_matches_native_attention_on_six_agents(self):
        args, batch, mac = fixture()
        mac.agent.eval()
        mac.t_env, mac.attack_kind = 0, 'clean'
        native = NMAC(batch.scheme, {'agents': 6}, args)
        native.agent.load_state_dict(mac.agent.q_core.state_dict())
        native.agent.eval()
        mac.init_hidden(batch.batch_size)
        native.init_hidden(batch.batch_size)
        for t in range(batch.max_seq_length):
            torch.testing.assert_close(mac.forward(batch, t), native.forward(batch, t),
                                       rtol=2e-5, atol=2e-6)

    def test_six_agent_full_defense_update_checkpoint_stride2_parity(self):
        args, batch, mac = fixture()
        learner = VITALearner(mac, batch.scheme, base.Logger(), args)
        other = copy.deepcopy(learner)
        other.args.activation_checkpoint = True
        other.args.activation_checkpoint_stride = 2
        other.mac.args.activation_checkpoint = True
        other.mac.args.activation_checkpoint_stride = 2
        before = {k: p.detach().clone() for k, p in learner.mac.agent.named_parameters()}
        stats = learner.train(copy.deepcopy(batch), 1152000, 0)
        repeated = other.train(copy.deepcopy(batch), 1152000, 0)
        self.assertTrue(all(math.isfinite(v) for v in stats.values()))
        for key in ('loss', 'loss_td', 'loss_auxiliary'):
            self.assertAlmostEqual(stats[key], repeated[key], places=5)
        for name, value in learner.mac.agent.state_dict().items():
            torch.testing.assert_close(value, other.mac.agent.state_dict()[name],
                                       rtol=2e-5, atol=2e-6)
        for prefix in ('q_core.att.', 'communication.trust_predictor.', 'communication.message_recovery.'):
            self.assertTrue(any(not torch.equal(before[k], p) for k, p in learner.mac.agent.named_parameters()
                                if k.startswith(prefix)), prefix)
        self.assertTrue(all(not p.requires_grad for p in learner.target_mac.parameters()))


if __name__ == '__main__':
    unittest.main(verbosity=2)
