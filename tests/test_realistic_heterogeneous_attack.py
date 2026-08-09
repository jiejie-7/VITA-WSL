from __future__ import annotations

import unittest

import numpy as np
import torch

from onpolicy.runner.shared.smac_runner import SMACRunner
from src.vita.components.edge_attack_model import EdgeAttackModel
from src.vita.components.node_attack_model import NodeAttackModel
from src.vita.components.shared_message_attack import (
    REALISTIC_HETEROGENEOUS_PROTOCOL_V1,
    validate_shared_attack_config,
)


class RealisticHeterogeneousAttackTest(unittest.TestCase):
    @staticmethod
    def _runner(seed: int = 17) -> SMACRunner:
        runner = object.__new__(SMACRunner)
        runner._vita_joint_train_rng = np.random.RandomState(seed)
        runner._vita_joint_eval_rng = np.random.RandomState(seed + 1)
        runner._vita_joint_attack_protocol = REALISTIC_HETEROGENEOUS_PROTOCOL_V1
        runner._vita_latent_dim = 8
        runner.num_agents = 4
        runner._vita_edge_attack_enable = True
        runner._vita_edge_attack_drop_budget = 0.0
        runner._vita_edge_attack_stale_budget = 0.0
        runner._vita_edge_attack_perturb_budget = 1.0
        runner._vita_edge_attack_perturb_scale = 0.2
        return runner

    def test_protocol_is_valid(self) -> None:
        protocol, operator = validate_shared_attack_config(
            REALISTIC_HETEROGENEOUS_PROTOCOL_V1,
            "norm_bounded_random",
        )
        self.assertEqual(protocol, REALISTIC_HETEROGENEOUS_PROTOCOL_V1)
        self.assertEqual(operator, "norm_bounded_random")

    def test_node_attack_randomizes_semantic_permutation(self) -> None:
        messages = torch.arange(16, dtype=torch.float32).reshape(1, 2, 8)
        valid = torch.ones(1, 2, 1)
        attack_mask = torch.tensor([[[1.0], [0.0]]])
        direction_a = torch.tensor(
            [[[0.8, -0.4, 0.1, 0.7, -0.9, 0.3, -0.2, 0.5]]]
        ).repeat(1, 2, 1)
        direction_b = torch.flip(direction_a, dims=[-1])
        model = NodeAttackModel(
            enable=True,
            perturb_scale=0.25,
            joint_attack_protocol=REALISTIC_HETEROGENEOUS_PROTOCOL_V1,
        )

        out_a = model(messages, valid, attack_mask, perturb_direction=direction_a)
        out_a_repeat = model(
            messages, valid, attack_mask, perturb_direction=direction_a
        )
        out_b = model(messages, valid, attack_mask, perturb_direction=direction_b)

        expected_delta_norm = 0.25 * messages[0, 0].norm()
        torch.testing.assert_close(
            out_a["delta_feat"][0, 0].norm(),
            expected_delta_norm,
        )
        torch.testing.assert_close(out_a["attacked_feat"], out_a_repeat["attacked_feat"])
        self.assertFalse(
            torch.allclose(out_a["attacked_feat"][0, 0], out_b["attacked_feat"][0, 0])
        )
        torch.testing.assert_close(out_a["attacked_feat"][0, 1], messages[0, 1])
        fixed_roll = (
            messages
            + 0.25 * (torch.roll(messages, 1, -1) - messages) * attack_mask
        )
        self.assertFalse(torch.allclose(out_a["attacked_feat"], fixed_roll))

    def test_node_randomness_is_shared_across_outgoing_edges(self) -> None:
        runner = self._runner()
        neighbor_idx = np.array([[[2, 1], [2, 0], [0, 1], [2, 1]]])
        neighbor_masks = np.ones((1, 4, 2, 1), dtype=np.float32)
        attacked_senders = np.array([[False, False, True, False]])

        direction = runner._vita_gather_node_attack_directions(
            neighbor_idx, neighbor_masks, attacked_senders
        )
        occurrences = direction[0][neighbor_idx[0] == 2]
        np.testing.assert_allclose(
            occurrences,
            np.repeat(occurrences[:1], occurrences.shape[0], axis=0),
        )
        np.testing.assert_allclose(
            np.linalg.norm(occurrences, axis=-1),
            1.0,
            atol=1e-6,
        )

    def test_link_randomness_is_independent_per_edge(self) -> None:
        runner = self._runner()
        valid = np.ones((2, 3, 2, 1), dtype=np.float32)
        drop, stale, perturb, direction = runner._vita_sample_joint_link_effects(
            valid
        )

        self.assertEqual(drop.sum(), 0.0)
        self.assertEqual(stale.sum(), 0.0)
        self.assertEqual(perturb.sum(), float(perturb.size))
        active = direction[perturb[..., 0] > 0]
        np.testing.assert_allclose(
            np.linalg.norm(active, axis=-1),
            1.0,
            atol=1e-6,
        )
        self.assertFalse(np.allclose(active[0], active[1]))

    def test_link_perturbation_is_relative_to_each_message_norm(self) -> None:
        messages = torch.randn(3, 2, 8) + 1.0
        valid = torch.ones(3, 2, 1)
        perturb_mask = torch.tensor([[[1.0], [0.0]]] * 3)
        model = EdgeAttackModel(
            enable=True,
            perturb_scale=0.2,
            relative_perturb=False,
            joint_attack_protocol=REALISTIC_HETEROGENEOUS_PROTOCOL_V1,
        )
        out = model(
            messages,
            messages,
            torch.zeros(3, 8),
            valid,
            perturb_mask=perturb_mask,
            perturb_delta=torch.randn_like(messages),
        )

        expected = 0.2 * messages[:, 0].norm(dim=-1)
        torch.testing.assert_close(
            out["delta_msg"][:, 0].norm(dim=-1),
            expected,
            atol=1e-6,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            out["delta_msg"][:, 1],
            torch.zeros_like(out["delta_msg"][:, 1]),
        )


if __name__ == "__main__":
    unittest.main()
