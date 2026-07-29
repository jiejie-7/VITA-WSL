from __future__ import annotations

import unittest

import numpy as np

from tools.train_sampled_message_value import (
    binary_auroc,
    build_advantage_and_target,
    spearman_correlation,
)


class SampledMessageValueMetricsTest(unittest.TestCase):
    def test_rank_metrics_are_exact_for_perfect_ordering(self) -> None:
        values = np.asarray([-2.0, -1.0, 1.0, 3.0])
        self.assertAlmostEqual(spearman_correlation(values, values), 1.0)
        labels = np.asarray([False, False, True, True])
        scores = np.asarray([0.1, 0.2, 0.8, 0.9])
        self.assertAlmostEqual(binary_auroc(labels, scores), 1.0)

    def test_advantage_statistics_use_only_train_episodes(self) -> None:
        advantages = np.asarray(
            [
                [[[-1.0]]],
                [[[-3.0]]],
                [[[100.0]]],
            ],
            dtype=np.float32,
        )
        delta = np.ones_like(advantages)
        valid = np.ones_like(advantages)
        advantage, target, stats = build_advantage_and_target(
            advantages, delta, valid, np.asarray([0, 1])
        )
        self.assertAlmostEqual(stats["train_advantage_mean"], -2.0)
        self.assertGreater(float(advantage[0, 0, 0, 0]), 0.0)
        self.assertLess(float(advantage[1, 0, 0, 0]), 0.0)
        self.assertEqual(float(target[2, 0, 0, 0]), 1.0)


if __name__ == "__main__":
    unittest.main()
