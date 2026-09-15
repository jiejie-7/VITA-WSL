from __future__ import annotations

import unittest

import numpy as np

from onpolicy.runner.shared.smac_runner import SMACRunner


class VITAMechanismEvalTests(unittest.TestCase):
    @staticmethod
    def _edge(values):
        return np.asarray(values, dtype=np.float32).reshape(-1, 1, 1)

    def test_summary_uses_attention_times_effective_gate(self) -> None:
        runner = object.__new__(SMACRunner)
        totals = runner._vita_new_mechanism_eval_totals()
        debug = {
            "edge_sender_mask": self._edge([1.0, 1.0, 1.0, 1.0]),
            "node_attack_mask": self._edge([0.0, 1.0, 0.0, 0.0]),
            "node_attack_posterior": self._edge([0.1, 0.9, 0.2, 0.2]),
            "edge_drop_mask": self._edge([0.0, 0.0, 0.0, 1.0]),
            "edge_corrupt_mask": self._edge([0.0, 0.0, 1.0, 0.0]),
            # The dropped edge deliberately has a high score; it must not affect F1.
            "edge_malicious_prob": self._edge([0.2, 0.1, 0.8, 0.9]),
            "edge_attention_weight": self._edge([0.5, 0.2, 0.7, 0.4]),
            "edge_allocation": self._edge([0.8, 0.5, 0.6, 0.9]),
            "edge_final_contribution": self._edge([0.4, 0.1, 0.42, 0.36]),
        }

        runner._vita_accumulate_mechanism_eval(totals, debug)
        recovery_summary = {
            "eval_drop_corrupted_error": 2.0,
            "eval_drop_recovery_error": 1.0,
            "eval_drop_recoverable_edge_count": 1.0,
            "eval_perturb_corrupted_error": 4.0,
            "eval_perturb_recovery_error": 1.0,
            "eval_perturb_recoverable_edge_count": 1.0,
        }
        summary = runner._vita_mechanism_eval_summary(totals, recovery_summary)

        self.assertAlmostEqual(summary["eval_mechanism_node_f1"], 1.0)
        self.assertAlmostEqual(summary["eval_mechanism_edge_content_f1"], 1.0)
        self.assertAlmostEqual(
            summary["eval_mechanism_clean_final_contribution"], 0.4
        )
        self.assertAlmostEqual(
            summary["eval_mechanism_node_attack_final_contribution"], 0.1
        )
        self.assertAlmostEqual(
            summary["eval_mechanism_recoverable_link_final_contribution"],
            0.39,
        )
        self.assertAlmostEqual(summary["eval_mechanism_drop_recovery_gain"], 0.5)
        self.assertAlmostEqual(
            summary["eval_mechanism_perturb_recovery_gain"], 0.75
        )

    def test_missing_debug_fields_do_not_change_totals(self) -> None:
        runner = object.__new__(SMACRunner)
        totals = runner._vita_new_mechanism_eval_totals()
        runner._vita_accumulate_mechanism_eval(totals, {"edge_sender_mask": self._edge([1.0])})
        self.assertTrue(all(value == 0.0 for value in totals.values()))


if __name__ == "__main__":
    unittest.main()
