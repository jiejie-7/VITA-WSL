import unittest

import torch

from src.vita.components.receiver_threshold_router import ReceiverThresholdRouter


class ReceiverThresholdRouterTest(unittest.TestCase):
    def _router(self, *, topk_k: int = 0) -> ReceiverThresholdRouter:
        return ReceiverThresholdRouter(
            hidden_dim=4,
            enable=True,
            min_threshold=0.5,
            max_threshold=0.5,
            temperature=0.1,
            topk_k=topk_k,
            diagnostic_topk_k=3,
        )

    def test_topk_diagnostics_identify_forced_low_trust_edges(self) -> None:
        router = self._router()
        node_keep = torch.ones(2, 4, 1)
        edge_keep = torch.tensor(
            [
                [[0.9], [0.8], [0.7], [0.6]],
                [[0.9], [0.4], [0.3], [0.2]],
            ]
        )
        recv_mask = torch.ones_like(edge_keep)

        out = router(
            torch.ones(2, 1),
            torch.zeros(2, 4),
            node_keep,
            edge_keep,
            recv_mask,
        )

        self.assertAlmostEqual(out["threshold_candidate_count"].item(), 2.5)
        self.assertAlmostEqual(out["threshold_under_topk_rate"].item(), 0.5)
        self.assertAlmostEqual(out["topk_mask_agreement"].item(), 0.5)

    def test_fewer_valid_neighbors_do_not_count_as_threshold_shortfall(self) -> None:
        router = self._router()
        node_keep = torch.ones(1, 4, 1)
        edge_keep = torch.tensor([[[0.9], [0.8], [0.1], [0.1]]])
        recv_mask = torch.tensor([[[1.0], [1.0], [0.0], [0.0]]])

        out = router(
            torch.ones(1, 1),
            torch.zeros(1, 4),
            node_keep,
            edge_keep,
            recv_mask,
        )

        self.assertAlmostEqual(out["threshold_candidate_count"].item(), 2.0)
        self.assertAlmostEqual(out["threshold_under_topk_rate"].item(), 0.0)
        self.assertAlmostEqual(out["topk_mask_agreement"].item(), 1.0)

    def test_diagnostics_do_not_change_soft_gate(self) -> None:
        router = self._router()
        node_keep = torch.ones(1, 2, 1)
        edge_keep = torch.tensor([[[0.6], [0.4]]])
        recv_mask = torch.ones_like(edge_keep)

        out = router(
            torch.ones(1, 1),
            torch.zeros(1, 4),
            node_keep,
            edge_keep,
            recv_mask,
        )

        expected = torch.sigmoid((edge_keep - 0.5) / 0.1)
        torch.testing.assert_close(out["soft_gate"], expected)

    def test_recovery_aware_gate_uses_stricter_threshold_for_repairs(self) -> None:
        router = ReceiverThresholdRouter(
            hidden_dim=4,
            enable=True,
            min_threshold=0.5,
            max_threshold=0.5,
            temperature=0.1,
            recovery_aware=True,
            recovery_min_threshold=0.8,
            recovery_max_threshold=0.8,
        )
        node_keep = torch.tensor([[[0.99], [0.99], [0.1], [0.99]]])
        edge_keep = torch.ones_like(node_keep)
        recv_mask = torch.ones_like(node_keep)
        edge_issue = torch.tensor([[[0.0], [1.0], [0.0], [1.0]]])
        repair_confidence = torch.tensor([[[1.0], [0.95], [1.0], [0.4]]])

        out = router(
            torch.ones(1, 1),
            torch.zeros(1, 4),
            node_keep,
            edge_keep,
            recv_mask,
            edge_issue=edge_issue,
            repair_confidence=repair_confidence,
        )

        clean_score = node_keep.squeeze(-1)
        recovered_score = clean_score * repair_confidence.squeeze(-1)
        clean_gate = torch.sigmoid((clean_score - 0.5) / 0.1)
        recovered_gate = torch.sigmoid((recovered_score - 0.8) / 0.1)
        expected = clean_score * (
            (1.0 - edge_issue.squeeze(-1)) * clean_gate
            + edge_issue.squeeze(-1)
            * repair_confidence.squeeze(-1)
            * recovered_gate
        )
        torch.testing.assert_close(out["soft_gate"].squeeze(-1), expected)
        self.assertGreater(out["soft_gate"][0, 0, 0].item(), 0.97)
        self.assertGreater(out["soft_gate"][0, 1, 0].item(), 0.70)
        self.assertLess(out["soft_gate"][0, 2, 0].item(), 0.01)
        self.assertLess(out["soft_gate"][0, 3, 0].item(), 0.01)
        self.assertTrue(
            bool((out["soft_gate"].squeeze(-1) <= clean_score + 1e-7).all())
        )
        self.assertAlmostEqual(out["clean_threshold"].item(), 0.5)
        self.assertAlmostEqual(out["recovery_threshold"].item(), 0.8)

    def test_recovery_aware_gate_requires_recovery_inputs(self) -> None:
        router = ReceiverThresholdRouter(
            hidden_dim=4,
            enable=True,
            recovery_aware=True,
        )
        values = torch.ones(1, 1, 1)
        with self.assertRaises(ValueError):
            router(
                torch.ones(1, 1),
                torch.zeros(1, 4),
                values,
                values,
                values,
            )

    def test_threshold_topk_keeps_at_most_three_above_threshold_edges(self) -> None:
        router = self._router(topk_k=3)
        node_keep = torch.ones(2, 4, 1)
        edge_keep = torch.tensor(
            [
                [[0.9], [0.8], [0.7], [0.6]],
                [[0.9], [0.4], [0.3], [0.2]],
            ],
            requires_grad=True,
        )
        recv_mask = torch.ones_like(edge_keep)

        out = router(
            torch.ones(2, 1),
            torch.zeros(2, 4),
            node_keep,
            edge_keep,
            recv_mask,
        )

        expected = torch.tensor(
            [
                [[1.0], [1.0], [1.0], [0.0]],
                [[1.0], [0.0], [0.0], [0.0]],
            ]
        )
        torch.testing.assert_close(out["topk_hard_gate"], expected)
        torch.testing.assert_close(out["topk_st_gate"], expected)
        self.assertAlmostEqual(out["topk_selected_count"].item(), 2.0)

        out["topk_st_gate"].sum().backward()
        self.assertGreater(edge_keep.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
