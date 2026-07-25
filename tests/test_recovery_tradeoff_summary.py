import unittest

from tools.evaluate_recovery_tradeoff import DEFAULT_MODES, _summarize


class RecoveryTradeoffSummaryTest(unittest.TestCase):
    def test_default_modes_exclude_null_token_diagnostic(self) -> None:
        self.assertNotIn("reopen_only", DEFAULT_MODES)
        self.assertIn("oracle_drop", DEFAULT_MODES)
        self.assertIn("oracle_perturb", DEFAULT_MODES)
        self.assertIn("oracle_all", DEFAULT_MODES)

    def test_efficiency_is_undefined_when_oracle_does_not_beat_off(self) -> None:
        rows = [
            {
                "mode": "off",
                "seed": 1001,
                "eval_win_rate": 0.8,
                "eval_episode_reward": 1.0,
            },
            {
                "mode": "learned",
                "seed": 1001,
                "eval_win_rate": 0.7,
                "eval_episode_reward": 1.0,
            },
            {
                "mode": "oracle_all",
                "seed": 1001,
                "eval_win_rate": 0.85,
                "eval_episode_reward": 1.0,
            },
        ]
        summary = _summarize(rows, ["off", "learned", "oracle_all"])
        self.assertAlmostEqual(summary["oracle_advantage_vs_off"], 0.05)
        self.assertIsNone(summary["learned_oracle_efficiency"])
