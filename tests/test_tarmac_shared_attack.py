from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch
from gym.spaces import Box, Discrete

from onpolicy.algorithms.r_tarmac.algorithm.rTarMACPolicy import R_TarMACPolicy
from onpolicy.config import get_config
from onpolicy.utils.vita_buffer import SharedVITAReplayBuffer
from src.algorithms.onpolicy_baseline import build_onpolicy_smac_args
from src.utils import load_config


class TarMACSharedAttackTest(unittest.TestCase):
    @staticmethod
    def _args(operator: str = "norm_bounded_random"):
        args = get_config().parse_args([])
        args.hidden_size = 8
        args.recurrent_N = 2
        args.num_agents = 3
        args.use_recurrent_policy = True
        args.use_naive_recurrent_policy = False
        args.use_policy_active_masks = True
        args.tarmac_comm_passes = 1
        args.tarmac_attn_dim = 4
        args.vita_enable_node_attack = True
        args.vita_node_attack_budget = 0.2
        args.vita_node_attack_perturb_scale = 0.2
        args.vita_enable_edge_attack = True
        args.vita_edge_attack_drop_budget = 0.1
        args.vita_edge_attack_stale_budget = 0.0
        args.vita_edge_attack_perturb_budget = 0.1
        args.vita_edge_attack_perturb_scale = 0.2
        args.vita_edge_attack_relative_perturb = True
        args.vita_joint_attack_protocol = "shared_operator_v2"
        args.vita_shared_attack_operator = operator
        args.vita_shared_attack_epsilon = 0.2
        args.vita_attack_pgd_steps = 3
        args.vita_attack_pgd_step_size = 0.5
        return args

    def test_config_maps_shared_attack_fields_for_tarmac(self) -> None:
        path = Path("configs/smac/MMM2/joint_node_link/tarmac_mmm2_joint_node_link_v2_comm9_n5.yaml")
        cfg = load_config(path)
        cfg["model"].update(
            joint_attack_protocol="shared_operator_v2",
            shared_attack_operator="decision_aware_l2_pgd",
            shared_attack_epsilon=0.2,
            attack_pgd_steps=3,
            attack_pgd_step_size=0.4,
        )
        argv = build_onpolicy_smac_args(cfg, config_path=path)
        self.assertEqual(argv[argv.index("--vita_joint_attack_protocol") + 1], "shared_operator_v2")
        self.assertEqual(argv[argv.index("--vita_shared_attack_operator") + 1], "decision_aware_l2_pgd")
        self.assertEqual(argv[argv.index("--vita_shared_attack_epsilon") + 1], "0.2")

    def test_tarmac_replay_preserves_node_attack_direction(self) -> None:
        args = self._args()
        args.algorithm_name = "rtarmac"
        args.episode_length = 2
        args.n_rollout_threads = 1
        args.vita_max_neighbors = 2
        args.vita_latent_dim = 8
        buffer = SharedVITAReplayBuffer(
            args,
            3,
            Box(-1.0, 1.0, shape=(6,), dtype=np.float32),
            Box(-1.0, 1.0, shape=(8,), dtype=np.float32),
            Discrete(4),
        )
        buffer.neighbor_node_attack_direction[:] = 0.75
        sample = next(
            buffer.recurrent_generator(
                np.zeros_like(buffer.rewards), num_mini_batch=1, data_chunk_length=1
            )
        )
        self.assertEqual(len(sample), 20)
        np.testing.assert_allclose(sample[7], 0.75)

    def test_tarmac_decision_aware_pgd_improves_its_objective(self) -> None:
        torch.manual_seed(7)
        rng = np.random.RandomState(7)
        policy = R_TarMACPolicy(
            self._args("decision_aware_l2_pgd"),
            Box(-1.0, 1.0, shape=(6,), dtype=np.float32),
            Box(-1.0, 1.0, shape=(8,), dtype=np.float32),
            Discrete(4),
        )
        batch, slots, hidden = 3, 2, 8
        sender_ids = np.array([[1, 2], [0, 2], [0, 1]], dtype=np.int64)
        malicious = np.zeros((batch, slots, 1), dtype=np.float32)
        malicious[0, 1] = 1.0
        malicious[1, 1] = 1.0
        node_direction = np.zeros((batch, slots, hidden), dtype=np.float32)
        shared = rng.normal(size=hidden).astype(np.float32)
        shared /= np.linalg.norm(shared)
        node_direction[0, 1] = shared
        node_direction[1, 1] = shared
        edge_direction = np.zeros_like(node_direction)
        edge_direction[2, 0] = rng.normal(size=hidden)
        edge_direction[2, 0] /= np.linalg.norm(edge_direction[2, 0])
        policy.set_step_context(
            rng.normal(size=(batch, slots, 6)).astype(np.float32),
            np.ones((batch, slots, 1), dtype=np.float32),
            neighbor_malicious=malicious,
            neighbor_channel_masks=np.ones((batch, slots, 1), dtype=np.float32),
            neighbor_channel_noise=edge_direction,
            neighbor_node_attack_direction=node_direction,
            neighbor_sender_ids=sender_ids,
            neighbor_rnn_states=rng.normal(size=(batch, slots, 2, hidden)).astype(np.float32),
        )
        with torch.no_grad():
            actions, next_state = policy.act(
                rng.normal(size=(batch, 6)).astype(np.float32),
                rng.normal(size=(batch, 2, hidden)).astype(np.float32),
                np.ones((batch, 1), dtype=np.float32),
                np.ones((batch, 4), dtype=np.float32),
                deterministic=True,
            )
        self.assertEqual(tuple(actions.shape), (batch, 1))
        self.assertEqual(tuple(next_state.shape), (batch, 2, hidden))
        self.assertGreaterEqual(policy.last_attack_debug["objective_gain"], -1e-8)
        self.assertTrue(np.isfinite(policy.last_attack_debug["action_kl"]))
        self.assertEqual(policy.last_attack_debug["node_edges"], 2.0)
        self.assertEqual(policy.last_attack_debug["link_edges"], 1.0)


if __name__ == "__main__":
    unittest.main()
