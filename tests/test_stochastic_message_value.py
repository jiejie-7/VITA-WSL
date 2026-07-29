from __future__ import annotations

import unittest

import torch

from src.vita.components.stochastic_message_value import (
    StochasticMessageValueConfig,
    StochasticMessageValueHead,
    masked_message_value_loss,
    sample_one_valid_edge,
    signed_counterfactual_target,
)


class StochasticMessageValueTest(unittest.TestCase):
    def test_sampling_selects_one_valid_edge_or_abstains(self) -> None:
        valid = torch.tensor(
            [
                [[1.0], [0.0], [1.0]],
                [[0.0], [0.0], [0.0]],
                [[0.0], [1.0], [0.0]],
            ]
        )
        generator = torch.Generator().manual_seed(7)
        indices, selected, has_valid = sample_one_valid_edge(
            valid, generator=generator
        )
        self.assertEqual(indices.shape, (3, 1))
        torch.testing.assert_close(selected.sum(dim=1), has_valid.float())
        self.assertEqual(int(indices[1, 0]), -1)
        self.assertEqual(int(indices[2, 0]), 1)
        self.assertTrue(bool((selected <= valid).all()))

    def test_signed_target_uses_detached_advantage_and_log_prob_delta(self) -> None:
        advantage = torch.tensor([[2.0], [-2.0]], requires_grad=True)
        base = torch.tensor([[-0.2], [-0.4]], requires_grad=True)
        masked = torch.tensor([[-0.7], [-0.1]], requires_grad=True)
        target = signed_counterfactual_target(advantage, base, masked)
        torch.testing.assert_close(target, torch.tensor([[1.0], [0.6]]))
        self.assertFalse(target.requires_grad)

    def test_masked_loss_ignores_invalid_rows(self) -> None:
        prediction = torch.tensor([[0.5], [10.0]], requires_grad=True)
        target = torch.tensor([[0.0], [0.0]])
        loss = masked_message_value_loss(
            prediction, target, torch.tensor([[1.0], [0.0]])
        )
        self.assertAlmostEqual(float(loss.detach()), 0.125, places=6)
        loss.backward()
        self.assertEqual(float(prediction.grad[1]), 0.0)

    def test_head_is_finite_and_invalid_edges_are_zero(self) -> None:
        cfg = StochasticMessageValueConfig(
            message_dim=8, receiver_dim=6, hidden_dim=12, summary_dim=1
        )
        head = StochasticMessageValueHead(cfg)
        messages = torch.randn(4, 3, 8)
        receiver = torch.randn(4, 6)
        summary = torch.rand(4, 3, 1)
        valid = torch.tensor([[[1.0], [1.0], [0.0]]] * 4)
        state = head.initial_state(
            4, 3, device=messages.device, dtype=messages.dtype
        )
        out = head(messages, receiver, summary, state, valid)
        self.assertTrue(torch.isfinite(out["value"]).all())
        self.assertTrue(torch.isfinite(out["harmfulness"]).all())
        torch.testing.assert_close(out["value"][:, 2], torch.zeros(4, 1))
        torch.testing.assert_close(
            out["next_state"][:, 2], torch.zeros(4, cfg.hidden_dim)
        )


if __name__ == "__main__":
    unittest.main()
