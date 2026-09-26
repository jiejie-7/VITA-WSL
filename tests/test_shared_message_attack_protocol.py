from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch
from gym.spaces import Box, Discrete

from onpolicy.config import get_config
from onpolicy.algorithms.r_vita.algorithm.rVITAPolicy import R_VITAPolicy
from onpolicy.scripts.train.train_smac import parse_args as parse_smac_args
from onpolicy.utils.vita_buffer import SharedVITAReplayBuffer

from onpolicy.runner.shared.smac_runner import SMACRunner
from src.algorithms.onpolicy_baseline import build_onpolicy_smac_args
from src.utils import load_config
from src.vita.agent import VITAAgent, VITAAgentConfig
from src.vita.components.edge_attack_model import EdgeAttackModel
from src.vita.components.node_attack_model import NodeAttackModel
from src.vita.components.shared_message_attack import (
    DECISION_AWARE_L2_PGD,
    SHARED_ATTACK_PROTOCOL,
    SHARED_ATTACK_PROTOCOL_V2,
    SHARED_RELATIVE_RANDOM_PROTOCOL_V1,
    apply_norm_bounded_attack,
    apply_norm_preserving_attack,
    apply_relative_norm_preserving_attack,
    sample_unit_directions_numpy,
    validate_shared_attack_config,
)


class SharedMessageAttackProtocolTest(unittest.TestCase):
    @staticmethod
    def _runner(seed: int = 11) -> SMACRunner:
        runner = object.__new__(SMACRunner)
        runner._vita_joint_train_rng = np.random.RandomState(seed)
        runner._vita_joint_eval_rng = np.random.RandomState(seed + 1)
        runner._vita_joint_attack_protocol = SHARED_ATTACK_PROTOCOL
        runner._vita_latent_dim = 8
        runner.num_agents = 4
        runner._vita_node_attack_enable = True
        runner._vita_node_attack_budget = 0.5
        runner._vita_edge_attack_enable = True
        runner._vita_edge_attack_drop_budget = 0.0
        runner._vita_edge_attack_stale_budget = 0.0
        runner._vita_edge_attack_perturb_budget = 1.0
        runner._vita_edge_attack_perturb_scale = 0.2
        return runner

    def test_sampling_is_reproducible_and_unit_norm(self) -> None:
        first = sample_unit_directions_numpy(np.random.RandomState(7), (32, 8))
        second = sample_unit_directions_numpy(np.random.RandomState(7), (32, 8))
        np.testing.assert_allclose(first, second)
        np.testing.assert_allclose(np.linalg.norm(first, axis=-1), 1.0, atol=1e-6)

    def test_cli_accepts_shared_operator_v2(self) -> None:
        args = get_config().parse_args(
            ["--vita_joint_attack_protocol", SHARED_ATTACK_PROTOCOL_V2]
        )
        self.assertEqual(args.vita_joint_attack_protocol, SHARED_ATTACK_PROTOCOL_V2)

    def test_cli_accepts_relative_random_protocol(self) -> None:
        args = get_config().parse_args(
            ["--vita_joint_attack_protocol", SHARED_RELATIVE_RANDOM_PROTOCOL_V1]
        )
        self.assertEqual(
            args.vita_joint_attack_protocol, SHARED_RELATIVE_RANDOM_PROTOCOL_V1
        )

    def test_relative_protocol_accepts_decision_aware_pgd(self) -> None:
        protocol, operator = validate_shared_attack_config(
            SHARED_RELATIVE_RANDOM_PROTOCOL_V1,
            DECISION_AWARE_L2_PGD,
        )
        self.assertEqual(protocol, SHARED_RELATIVE_RANDOM_PROTOCOL_V1)
        self.assertEqual(operator, DECISION_AWARE_L2_PGD)

        with self.assertRaisesRegex(ValueError, "requires shared_operator_v2"):
            validate_shared_attack_config(
                SHARED_ATTACK_PROTOCOL,
                DECISION_AWARE_L2_PGD,
            )

    def test_shared_operator_has_fixed_l2_radius(self) -> None:
        messages = torch.randn(12, 3, 8)
        mask = torch.ones(12, 3, 1)
        direction = torch.randn_like(messages)
        _, delta = apply_norm_bounded_attack(messages, mask, direction, 0.2)
        torch.testing.assert_close(
            delta.norm(dim=-1),
            torch.full((12, 3), 0.2),
            atol=1e-6,
            rtol=1e-5,
        )

    def test_v2_operator_preserves_norm_and_fixed_chord_distance(self) -> None:
        messages = torch.randn(12, 3, 8) + 2.0
        mask = torch.ones(12, 3, 1)
        direction = torch.randn_like(messages)
        attacked, delta = apply_norm_preserving_attack(
            messages, mask, direction, 0.2
        )
        torch.testing.assert_close(
            attacked.norm(dim=-1),
            messages.norm(dim=-1),
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            delta.norm(dim=-1),
            torch.full((12, 3), 0.2),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_v2_zero_message_attack_is_a_norm_preserving_noop(self) -> None:
        messages = torch.zeros(2, 3, 8)
        mask = torch.ones(2, 3, 1)
        attacked, delta = apply_norm_preserving_attack(
            messages, mask, torch.randn_like(messages), 0.2
        )
        torch.testing.assert_close(attacked, messages)
        torch.testing.assert_close(delta, torch.zeros_like(messages))

    def test_relative_operator_preserves_norm_and_relative_chord(self) -> None:
        messages = torch.randn(12, 3, 8) + 2.0
        mask = torch.ones(12, 3, 1)
        direction = torch.randn_like(messages)
        attacked, delta = apply_relative_norm_preserving_attack(
            messages, mask, direction, 0.3
        )
        torch.testing.assert_close(
            attacked.norm(dim=-1),
            messages.norm(dim=-1),
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            delta.norm(dim=-1),
            0.3 * messages.norm(dim=-1),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_relative_operator_is_direction_random_and_zero_safe(self) -> None:
        messages = torch.randn(4, 3, 8) + 1.0
        mask = torch.ones(4, 3, 1)
        first, _ = apply_relative_norm_preserving_attack(
            messages, mask, torch.randn_like(messages), 0.3
        )
        second, _ = apply_relative_norm_preserving_attack(
            messages, mask, torch.randn_like(messages), 0.3
        )
        self.assertFalse(torch.allclose(first, second))

        zeros = torch.zeros_like(messages)
        attacked, delta = apply_relative_norm_preserving_attack(
            zeros, mask, torch.randn_like(messages), 0.3
        )
        torch.testing.assert_close(attacked, zeros)
        torch.testing.assert_close(delta, zeros)

    def test_relative_node_and_edge_models_use_identical_operator(self) -> None:
        messages = torch.randn(4, 3, 8) + 2.0
        mask = torch.ones(4, 3, 1)
        direction = torch.randn_like(messages)
        node = NodeAttackModel(
            enable=True,
            joint_attack_protocol=SHARED_RELATIVE_RANDOM_PROTOCOL_V1,
            shared_attack_epsilon=0.3,
        )
        edge = EdgeAttackModel(
            enable=True,
            joint_attack_protocol=SHARED_RELATIVE_RANDOM_PROTOCOL_V1,
            shared_attack_epsilon=0.3,
        )
        node_out = node(messages, mask, mask, perturb_direction=direction)
        edge_out = edge(
            messages,
            messages,
            torch.zeros(4, 8),
            mask,
            perturb_mask=mask,
            perturb_delta=direction,
        )
        torch.testing.assert_close(node_out["delta_feat"], edge_out["delta_msg"])
        torch.testing.assert_close(
            node_out["attacked_feat"], edge_out["attacked_messages"]
        )

    def test_v2_node_and_edge_models_use_identical_operator(self) -> None:
        messages = torch.randn(4, 3, 8) + 2.0
        mask = torch.ones(4, 3, 1)
        direction = torch.randn_like(messages)
        node = NodeAttackModel(
            enable=True,
            joint_attack_protocol=SHARED_ATTACK_PROTOCOL_V2,
            shared_attack_epsilon=0.2,
        )
        edge = EdgeAttackModel(
            enable=True,
            joint_attack_protocol=SHARED_ATTACK_PROTOCOL_V2,
            shared_attack_epsilon=0.2,
        )
        node_out = node(messages, mask, mask, perturb_direction=direction)
        edge_out = edge(
            messages,
            messages,
            torch.zeros(4, 8),
            mask,
            perturb_mask=mask,
            perturb_delta=direction,
        )
        torch.testing.assert_close(node_out["delta_feat"], edge_out["delta_msg"])
        torch.testing.assert_close(
            node_out["attacked_feat"], edge_out["attacked_messages"]
        )

    def test_node_and_edge_models_call_same_operator(self) -> None:
        messages = torch.randn(4, 3, 8)
        mask = torch.ones(4, 3, 1)
        direction = torch.randn_like(messages)
        node = NodeAttackModel(
            enable=True,
            joint_attack_protocol=SHARED_ATTACK_PROTOCOL,
            shared_attack_epsilon=0.2,
        )
        edge = EdgeAttackModel(
            enable=True,
            joint_attack_protocol=SHARED_ATTACK_PROTOCOL,
            shared_attack_epsilon=0.2,
        )
        node_out = node(messages, mask, mask, perturb_direction=direction)
        edge_out = edge(
            messages,
            messages,
            torch.zeros(4, 8),
            mask,
            perturb_mask=mask,
            perturb_delta=direction,
        )
        torch.testing.assert_close(node_out["delta_feat"], edge_out["delta_msg"])
        torch.testing.assert_close(node_out["attacked_feat"], edge_out["attacked_messages"])

    def test_node_direction_is_shared_across_outgoing_edges(self) -> None:
        runner = self._runner()
        neighbor_idx = np.array([[[2, 1], [2, 0], [0, 1], [2, 1]]])
        neighbor_masks = np.ones((1, 4, 2, 1), dtype=np.float32)
        attacked_senders = np.array([[False, False, True, False]])
        direction = runner._vita_gather_node_attack_directions(
            neighbor_idx, neighbor_masks, attacked_senders
        )
        occurrences = direction[0][neighbor_idx[0] == 2]
        self.assertEqual(occurrences.shape[0], 3)
        np.testing.assert_allclose(occurrences, np.repeat(occurrences[:1], 3, axis=0))
        np.testing.assert_allclose(np.linalg.norm(occurrences, axis=-1), 1.0, atol=1e-6)

    def test_node_mask_persists_while_directions_refresh(self) -> None:
        runner = self._runner()
        neighbor_idx = np.array([[[1, 2], [0, 2], [0, 1], [1, 2]]])
        neighbor_masks = np.ones((1, 4, 2, 1), dtype=np.float32)
        attacked_senders = np.array([[False, False, True, False]])
        labels_t0 = runner._vita_gather_node_attack_labels(
            neighbor_idx, neighbor_masks, attacked_senders
        )
        direction_t0 = runner._vita_gather_node_attack_directions(
            neighbor_idx, neighbor_masks, attacked_senders
        )
        labels_t1 = runner._vita_gather_node_attack_labels(
            neighbor_idx, neighbor_masks, attacked_senders
        )
        direction_t1 = runner._vita_gather_node_attack_directions(
            neighbor_idx, neighbor_masks, attacked_senders
        )
        np.testing.assert_array_equal(labels_t0, labels_t1)
        self.assertFalse(np.allclose(direction_t0[labels_t0[..., 0] > 0], direction_t1[labels_t1[..., 0] > 0]))

    def test_link_directions_are_independent_per_edge(self) -> None:
        runner = self._runner()
        valid = np.ones((2, 3, 2, 1), dtype=np.float32)
        drop, stale, perturb, direction = runner._vita_sample_joint_link_effects(valid)
        self.assertEqual(drop.sum(), 0.0)
        self.assertEqual(stale.sum(), 0.0)
        self.assertEqual(perturb.sum(), float(perturb.size))
        active = direction[perturb[..., 0] > 0]
        np.testing.assert_allclose(np.linalg.norm(active, axis=-1), 1.0, atol=1e-6)
        self.assertFalse(np.allclose(active[0], active[1]))

    def test_drop_is_link_only_and_double_attack_masks_remain_separate(self) -> None:
        messages = torch.randn(2, 2, 8)
        valid = torch.ones(2, 2, 1)
        node_mask = torch.tensor([[[1.0], [0.0]], [[1.0], [0.0]]])
        direction = torch.randn_like(messages)
        node = NodeAttackModel(
            enable=True,
            joint_attack_protocol=SHARED_ATTACK_PROTOCOL,
            shared_attack_epsilon=0.2,
        )
        edge = EdgeAttackModel(
            enable=True,
            joint_attack_protocol=SHARED_ATTACK_PROTOCOL,
            shared_attack_epsilon=0.2,
        )
        node_out = node(messages, valid, node_mask, perturb_direction=direction)
        perturb_mask = torch.tensor([[[1.0], [0.0]], [[1.0], [0.0]]])
        edge_out = edge(
            node_out["attacked_feat"],
            messages,
            torch.zeros(2, 8),
            valid,
            node_attack_mask=node_out["attack_mask"],
            perturb_mask=perturb_mask,
            perturb_delta=direction,
        )
        torch.testing.assert_close(node_out["attack_mask"], node_mask)
        torch.testing.assert_close(edge_out["perturb_mask"], perturb_mask)

        drop_mask = 1.0 - node_mask
        dropped = edge(
            messages,
            messages,
            torch.zeros(2, 8),
            valid,
            node_attack_mask=node_mask,
            drop_mask=drop_mask,
            perturb_mask=torch.zeros_like(drop_mask),
            perturb_delta=torch.zeros_like(messages),
        )
        torch.testing.assert_close(dropped["drop_mask"], drop_mask)
        torch.testing.assert_close(node_mask, torch.tensor([[[1.0], [0.0]], [[1.0], [0.0]]]))

    def test_legacy_node_attack_is_unchanged_by_explicit_protocol(self) -> None:
        messages = torch.randn(3, 2, 8)
        valid = torch.ones(3, 2, 1)
        mask = torch.tensor([[[1.0], [0.0]]] * 3)
        default = NodeAttackModel(enable=True, perturb_scale=0.2)
        explicit = NodeAttackModel(
            enable=True, perturb_scale=0.2, joint_attack_protocol="legacy"
        )
        torch.testing.assert_close(
            default(messages, valid, mask)["attacked_feat"],
            explicit(messages, valid, mask)["attacked_feat"],
        )

    def test_legacy_edge_attack_is_unchanged_by_explicit_protocol(self) -> None:
        messages = torch.randn(3, 2, 8)
        valid = torch.ones(3, 2, 1)
        mask = torch.tensor([[[1.0], [0.0]]] * 3)
        delta = torch.randn_like(messages)
        default = EdgeAttackModel(enable=True, perturb_scale=0.2)
        explicit = EdgeAttackModel(
            enable=True, perturb_scale=0.2, joint_attack_protocol="legacy"
        )
        default_out = default(
            messages,
            messages,
            torch.zeros(3, 8),
            valid,
            perturb_mask=mask,
            perturb_delta=delta,
        )
        explicit_out = explicit(
            messages,
            messages,
            torch.zeros(3, 8),
            valid,
            perturb_mask=mask,
            perturb_delta=delta,
        )
        torch.testing.assert_close(
            default_out["attacked_messages"], explicit_out["attacked_messages"]
        )

    def test_replay_buffer_preserves_node_attack_direction(self) -> None:
        args = get_config().parse_args([])
        args.episode_length = 2
        args.n_rollout_threads = 1
        args.hidden_size = 8
        args.recurrent_N = 1
        args.algorithm_name = "rvita"
        args.vita_max_neighbors = 2
        args.vita_latent_dim = 8
        buffer = SharedVITAReplayBuffer(
            args,
            3,
            Box(-1.0, 1.0, shape=(6,), dtype=np.float32),
            Box(-1.0, 1.0, shape=(8,), dtype=np.float32),
            Discrete(4),
        )
        direction = np.ones(
            buffer.neighbor_node_attack_direction.shape,
            dtype=np.float32,
        )
        buffer.neighbor_node_attack_direction[:] = direction
        buffer.online_context[:] = 0.25
        advantages = np.zeros_like(buffer.rewards)
        sample = next(
            buffer.recurrent_generator(advantages, num_mini_batch=1, data_chunk_length=1)
        )
        self.assertEqual(len(sample), 22)
        direction_batch = sample[7]
        self.assertEqual(direction_batch.shape[-1], 8)
        np.testing.assert_allclose(direction_batch, 1.0)
        online_context_batch = sample[11]
        self.assertEqual(
            online_context_batch.shape[-1],
            buffer.online_context_dim,
        )
        np.testing.assert_allclose(online_context_batch, 0.25)

    def test_new_config_maps_protocol_and_constructs_policy(self) -> None:
        config_dir = Path("configs/smac/MMM2/joint_node_link")
        full_path = config_dir / "vita_mmm2_joint_node_link_recovery_v3_comm9_n5.yaml"
        new_cfg = load_config(full_path)
        new_cfg["model"]["joint_attack_protocol"] = SHARED_ATTACK_PROTOCOL
        new_cfg["model"]["shared_attack_operator"] = "norm_bounded_random"
        new_cfg["model"]["shared_attack_epsilon"] = 0.2
        full_cfg = load_config(full_path)
        argv = build_onpolicy_smac_args(new_cfg, config_path=full_path)
        protocol_index = argv.index("--vita_joint_attack_protocol")
        epsilon_index = argv.index("--vita_shared_attack_epsilon")
        self.assertEqual(argv[protocol_index + 1], SHARED_ATTACK_PROTOCOL)
        self.assertEqual(argv[epsilon_index + 1], "0.2")
        self.assertNotIn("joint_attack_protocol", full_cfg["model"])

        args = parse_smac_args(argv, get_config())
        policy = R_VITAPolicy(
            args,
            Box(-1.0, 1.0, shape=(6,), dtype=np.float32),
            Box(-1.0, 1.0, shape=(8,), dtype=np.float32),
            Discrete(4),
            device=torch.device("cpu"),
        )
        self.assertEqual(args.map_name, "MMM2")
        self.assertEqual(
            policy.agent.cfg.joint_attack_protocol, SHARED_ATTACK_PROTOCOL
        )
        self.assertEqual(policy.agent.cfg.shared_attack_epsilon, 0.2)

    def test_agent_shared_protocol_smoke(self) -> None:
        torch.manual_seed(3)
        cfg = VITAAgentConfig(
            obs_dim=6,
            state_dim=8,
            action_dim=4,
            hidden_dim=16,
            latent_dim=16,
            max_neighbors=3,
            bypass_vib=True,
            enable_kl=False,
            enable_node_attack=True,
            enable_edge_attack=True,
            joint_attack_protocol=SHARED_ATTACK_PROTOCOL,
            shared_attack_epsilon=0.2,
        )
        agent = VITAAgent(cfg)
        agent.set_comm_enabled(True)
        agent.set_comm_strength(1.0)
        batch_size = 4
        out = agent.act(
            torch.randn(batch_size, 1, cfg.obs_dim),
            torch.randn(batch_size, cfg.state_dim),
            torch.randn(batch_size, cfg.max_neighbors, 1, cfg.obs_dim),
            torch.ones(batch_size, cfg.max_neighbors, 1),
            torch.ones(batch_size, cfg.max_neighbors, 1),
            torch.randn(batch_size, cfg.max_neighbors, cfg.hidden_dim),
            None,
            torch.tensor([[[1.0], [0.0], [0.0]]] * batch_size),
            None,
            torch.zeros(batch_size, cfg.hidden_dim),
            torch.zeros(batch_size, cfg.hidden_dim),
            torch.ones(batch_size, 1),
            torch.ones(batch_size, cfg.action_dim),
            node_attack_direction=torch.randn(
                batch_size, cfg.max_neighbors, cfg.hidden_dim
            ),
        )
        self.assertEqual(tuple(out["actions"].shape), (batch_size, 1))
        self.assertTrue(torch.isfinite(out["log_probs"]).all())

    def test_agent_sampled_message_value_debug_masks_one_edge(self) -> None:
        torch.manual_seed(9)
        cfg = VITAAgentConfig(
            obs_dim=6,
            state_dim=8,
            action_dim=4,
            hidden_dim=16,
            latent_dim=16,
            max_neighbors=3,
            bypass_vib=True,
            enable_kl=False,
            enable_sampled_message_value_debug=True,
        )
        agent = VITAAgent(cfg)
        agent.set_comm_enabled(True)
        agent.set_comm_strength(1.0)
        batch_size = 4
        out = agent.act(
            torch.randn(batch_size, 1, cfg.obs_dim),
            torch.randn(batch_size, cfg.state_dim),
            torch.randn(batch_size, cfg.max_neighbors, 1, cfg.obs_dim),
            torch.tensor([[[1.0], [1.0], [0.0]]] * batch_size),
            None,
            None,
            None,
            None,
            None,
            torch.zeros(batch_size, cfg.hidden_dim),
            torch.zeros(batch_size, cfg.hidden_dim),
            torch.ones(batch_size, 1),
            torch.ones(batch_size, cfg.action_dim),
            deterministic=True,
            return_debug=True,
        )
        torch.testing.assert_close(
            out["sampled_value_edge_mask"].sum(dim=1),
            torch.ones(batch_size, 1),
        )
        self.assertTrue(bool(out["sampled_value_has_valid"].all()))
        self.assertTrue(torch.isfinite(out["sampled_value_log_prob_delta"]).all())
        self.assertEqual(
            tuple(out["sampled_value_received_messages"].shape),
            (batch_size, cfg.max_neighbors, cfg.hidden_dim),
        )


if __name__ == "__main__":
    unittest.main()
