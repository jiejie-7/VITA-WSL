from __future__ import annotations

import unittest

import numpy as np

from src.vita.components.distributed_sender_summary import (
    DistributedSenderSummaryConfig,
    aggregate_distributed_sender_summary,
    dequantize_summary_score,
    quantize_summary_score,
)


class DistributedSenderSummaryTests(unittest.TestCase):
    @staticmethod
    def _graph():
        neighbor_idx = np.asarray(
            [
                [
                    [1, 2, 3],
                    [0, 2, 3],
                    [0, 1, 3],
                    [0, 1, 2],
                ]
            ],
            dtype=np.int64,
        )
        mask = np.ones((*neighbor_idx.shape, 1), dtype=np.float32)
        return neighbor_idx, mask

    def test_quantization_is_uint8_and_bounded(self) -> None:
        raw = np.asarray([-1.0, 0.0, 0.25, 1.0, 3.0, np.nan])
        encoded = quantize_summary_score(raw)
        self.assertEqual(encoded.dtype, np.uint8)
        decoded = dequantize_summary_score(encoded)
        self.assertTrue(np.isfinite(decoded).all())
        self.assertTrue(((decoded >= 0.0) & (decoded <= 1.0)).all())
        self.assertAlmostEqual(float(decoded[2]), 64.0 / 255.0)

    def test_excludes_sender_and_receiver_self_reports(self) -> None:
        neighbor_idx, mask = self._graph()
        score = np.zeros((1, 4, 4), dtype=np.float32)
        score[0, :, 0] = np.asarray([1.0, 0.2, 0.6, 0.8])
        available = np.ones_like(score, dtype=bool)
        result = aggregate_distributed_sender_summary(
            score,
            available,
            neighbor_idx,
            mask,
            mask,
        )
        expected = np.median(
            dequantize_summary_score(
                quantize_summary_score(np.asarray([0.6, 0.8]))
            )
        )
        self.assertAlmostEqual(
            float(result["summary_score"][0, 1, 0]),
            float(expected),
        )
        self.assertEqual(int(result["report_count"][0, 1, 0]), 2)
        self.assertAlmostEqual(
            float(result["summary_confidence"][0, 1, 0]),
            2.0 / 3.0,
        )

    def test_drop_removes_a_report(self) -> None:
        neighbor_idx, mask = self._graph()
        channel = mask.copy()
        channel[0, 1, 1, 0] = 0.0
        score = np.full((1, 4, 4), 0.5, dtype=np.float32)
        result = aggregate_distributed_sender_summary(
            score,
            np.ones_like(score, dtype=bool),
            neighbor_idx,
            mask,
            channel,
        )
        self.assertEqual(int(result["report_count"][0, 1, 0]), 1)
        self.assertAlmostEqual(
            float(result["summary_confidence"][0, 1, 0]),
            1.0 / 3.0,
        )

    def test_degree_one_has_no_spatial_evidence(self) -> None:
        neighbor_idx = np.asarray([[[1], [0]]], dtype=np.int64)
        mask = np.ones((*neighbor_idx.shape, 1), dtype=np.float32)
        score = np.full((1, 2, 2), 0.7, dtype=np.float32)
        result = aggregate_distributed_sender_summary(
            score,
            np.ones_like(score, dtype=bool),
            neighbor_idx,
            mask,
            mask,
        )
        self.assertEqual(int(result["report_count"][0, 0, 1]), 0)
        self.assertEqual(int(result["report_count"][0, 1, 0]), 0)
        self.assertEqual(float(result["summary_confidence"][0, 0, 1]), 0.0)
        self.assertEqual(float(result["summary_confidence"][0, 1, 0]), 0.0)

    def test_attacked_packets_remain_finite_and_change_summary(self) -> None:
        neighbor_idx, mask = self._graph()
        score = np.linspace(0.1, 0.9, 16, dtype=np.float32).reshape(1, 4, 4)
        available = np.ones_like(score, dtype=bool)
        clean = aggregate_distributed_sender_summary(
            score,
            available,
            neighbor_idx,
            mask,
            mask,
        )
        node_mask = np.zeros((1, 4), dtype=bool)
        node_mask[0, 2] = True
        node_direction = np.arange(20, dtype=np.float32).reshape(1, 4, 5) + 1.0
        link_mask = np.zeros((1, 4, 3, 1), dtype=bool)
        link_mask[0, 1, 2, 0] = True
        link_direction = np.arange(
            60, dtype=np.float32
        ).reshape(1, 4, 3, 5) + 1.0
        attacked = aggregate_distributed_sender_summary(
            score,
            available,
            neighbor_idx,
            mask,
            mask,
            node_attack_mask=node_mask,
            node_attack_direction=node_direction,
            link_perturb_mask=link_mask,
            link_attack_direction=link_direction,
            config=DistributedSenderSummaryConfig(attack_epsilon=0.2),
        )
        self.assertTrue(np.isfinite(attacked["summary_score"]).all())
        self.assertTrue(
            np.any(
                np.abs(
                    attacked["summary_score"] - clean["summary_score"]
                )
                > 1e-6
            )
        )
        self.assertLessEqual(float(attacked["summary_score"].max()), 1.0)
        self.assertGreaterEqual(float(attacked["summary_score"].min()), 0.0)

    def test_byte_count_uses_two_bytes_per_available_entry(self) -> None:
        neighbor_idx, mask = self._graph()
        available = np.zeros((1, 4, 4), dtype=bool)
        available[0, 0, :2] = True
        result = aggregate_distributed_sender_summary(
            np.zeros_like(available, dtype=np.float32),
            available,
            neighbor_idx,
            mask,
            mask,
        )
        self.assertAlmostEqual(float(result["bytes_per_agent_step"]), 1.0)


if __name__ == "__main__":
    unittest.main()
