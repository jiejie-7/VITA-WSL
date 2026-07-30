from __future__ import annotations

import unittest

import numpy as np

from tools.audit_r006_implementation import attention_intervention_metrics


class R006ImplementationAuditTest(unittest.TestCase):
    def test_attention_metric_detects_monotonic_intervention_impact(self) -> None:
        attention = np.asarray([0.1, 0.2, 0.8, 0.9], dtype=np.float32)
        delta = np.asarray([0.01, 0.02, 0.08, 0.09], dtype=np.float32)
        data = {
            "selected_attention": attention.reshape(1, 1, 4, 1),
            "log_prob_delta": delta.reshape(1, 1, 4, 1),
            "sample_valid": np.ones((1, 1, 4, 1), dtype=np.uint8),
        }
        metrics = attention_intervention_metrics(data)
        self.assertAlmostEqual(
            metrics["spearman_attention_vs_abs_delta"], 1.0
        )
        self.assertGreater(metrics["high_to_low_ratio"], 1.0)


if __name__ == "__main__":
    unittest.main()
