from __future__ import annotations

import unittest

import torch

from onpolicy.algorithms.r_vita.algorithm.rVITAPolicy import (
    _action_distribution_kl,
    _optimize_attack_directions,
    _synchronize_sender_tensor,
)


class DecisionAwareMessageAttackTest(unittest.TestCase):
    def test_action_distribution_kl_is_zero_only_for_equal_distributions(self) -> None:
        clean = torch.tensor([[2.0, 0.0, -1.0]])
        same = clean + 4.0
        changed = torch.tensor([[-1.0, 0.0, 2.0]])

        self.assertAlmostEqual(
            float(_action_distribution_kl(clean, same).item()),
            0.0,
            places=6,
        )
        self.assertGreater(
            float(_action_distribution_kl(clean, changed).item()),
            0.1,
        )

    def test_sender_synchronization_is_per_environment(self) -> None:
        values = torch.zeros(6, 2, 2)
        sender_ids = torch.tensor(
            [
                [2, 1],
                [2, 0],
                [1, 0],
                [2, 1],
                [2, 0],
                [1, 0],
            ]
        )
        active = torch.zeros(6, 2, 1)
        active[0, 0] = 1.0
        active[1, 0] = 1.0
        active[3, 0] = 1.0
        active[4, 0] = 1.0
        values[0, 0] = torch.tensor([1.0, 3.0])
        values[1, 0] = torch.tensor([3.0, 5.0])
        values[3, 0] = torch.tensor([10.0, 20.0])
        values[4, 0] = torch.tensor([14.0, 24.0])

        synchronized = _synchronize_sender_tensor(
            values,
            sender_ids,
            active,
            num_agents=3,
        )

        torch.testing.assert_close(
            synchronized[0, 0], torch.tensor([2.0, 4.0])
        )
        torch.testing.assert_close(synchronized[0, 0], synchronized[1, 0])
        torch.testing.assert_close(
            synchronized[3, 0], torch.tensor([12.0, 22.0])
        )
        torch.testing.assert_close(synchronized[3, 0], synchronized[4, 0])
        self.assertFalse(torch.equal(synchronized[0, 0], synchronized[3, 0]))
        self.assertEqual(float(synchronized[2, 1].abs().sum().item()), 0.0)

    def test_pgd_increases_objective_and_keeps_node_direction_shared(self) -> None:
        torch.manual_seed(7)
        initial_node = torch.randn(3, 2, 4)
        initial_edge = torch.randn(3, 2, 4)
        sender_ids = torch.tensor([[2, 1], [2, 0], [1, 0]])
        node_mask = torch.zeros(3, 2, 1)
        node_mask[0, 0] = 1.0
        node_mask[1, 0] = 1.0
        edge_mask = torch.zeros_like(node_mask)
        edge_mask[0, 1] = 1.0
        node_target = torch.zeros_like(initial_node)
        node_target[0, 0, 0] = 1.0
        node_target[1, 0, 0] = 1.0
        edge_target = torch.zeros_like(initial_edge)
        edge_target[0, 1, 1] = 1.0

        def objective_fn(node_direction, edge_direction):
            score = (
                node_direction * node_target * node_mask
            ).sum() + (
                edge_direction * edge_target * edge_mask
            ).sum()
            return score, score

        node_direction, edge_direction, debug = _optimize_attack_directions(
            initial_node_direction=initial_node,
            initial_edge_direction=initial_edge,
            node_mask=node_mask,
            edge_mask=edge_mask,
            sender_ids=sender_ids,
            num_agents=3,
            steps=5,
            step_size=0.5,
            objective_fn=objective_fn,
        )

        self.assertGreater(debug["objective_gain"], 0.0)
        torch.testing.assert_close(node_direction[0, 0], node_direction[1, 0])
        self.assertAlmostEqual(
            float(node_direction[0, 0].norm().item()), 1.0, places=5
        )
        self.assertAlmostEqual(
            float(edge_direction[0, 1].norm().item()), 1.0, places=5
        )
        self.assertEqual(float(node_direction[2, 1].abs().sum().item()), 0.0)
        self.assertEqual(float(edge_direction[2, 1].abs().sum().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
