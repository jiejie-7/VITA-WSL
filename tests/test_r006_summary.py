from __future__ import annotations

import unittest

from tools.summarize_r006_message_value import summarize_results


def _payload(seed: int, spearman: float, auroc: float, time: float) -> dict:
    return {
        "seed": seed,
        "metrics": {
            "recurrent_value": {
                "spearman": spearman,
                "harmful_sign_auroc": auroc,
            },
            "time_only": {"spearman": time},
        },
    }


class R006SummaryTest(unittest.TestCase):
    def test_gate_passes_only_when_all_mean_thresholds_pass(self) -> None:
        summary = summarize_results(
            [
                _payload(1, 0.30, 0.70, 0.05),
                _payload(2, 0.25, 0.66, 0.04),
                _payload(3, 0.28, 0.68, 0.03),
            ]
        )
        self.assertTrue(summary["gate_passed"])
        self.assertEqual(summary["next_stage"], "JNL-R007")

    def test_gate_fails_closed(self) -> None:
        summary = summarize_results(
            [
                _payload(1, 0.10, 0.70, 0.05),
                _payload(2, 0.10, 0.70, 0.05),
                _payload(3, 0.10, 0.70, 0.05),
            ]
        )
        self.assertFalse(summary["gate_passed"])
        self.assertEqual(summary["next_stage"], "STOP_AND_RETURN_TO_CANONICAL_FULL")

    def test_gate_requires_three_seeds(self) -> None:
        with self.assertRaises(ValueError):
            summarize_results([_payload(1, 0.3, 0.7, 0.0)])


if __name__ == "__main__":
    unittest.main()
