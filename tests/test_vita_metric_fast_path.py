import unittest

import torch

from src.vita.agent import VITAAgent, VITAAgentConfig


class VITAMetricFastPathTest(unittest.TestCase):
    def setUp(self):
        self.agent = VITAAgent(
            VITAAgentConfig(obs_dim=4, state_dim=4, action_dim=3, hidden_dim=8)
        )

    def test_binary_stats_match_indexed_reference(self):
        probs = torch.tensor([[[0.9], [0.2], [0.8], [0.1]]])
        targets = torch.tensor([[[1.0], [0.0], [0.0], [1.0]]])
        valid = torch.tensor([[True, True, True, False]])

        actual = self.agent._binary_classification_stats(probs, targets, valid)

        scores = probs.squeeze(-1)[valid]
        labels = targets.squeeze(-1)[valid] > 0.5
        predictions = scores > 0.5
        tp = (predictions & labels).float().sum()
        fp = (predictions & ~labels).float().sum()
        fn = (~predictions & labels).float().sum()
        precision = tp / (tp + fp).clamp_min(1.0)
        recall = tp / (tp + fn).clamp_min(1.0)
        expected = {
            "malicious_acc": (predictions == labels).float().mean(),
            "malicious_precision": precision,
            "malicious_recall": recall,
            "malicious_f1": 2 * precision * recall / (precision + recall).clamp_min(1e-6),
            "malicious_pred_pos_rate": predictions.float().mean(),
            "malicious_target_pos_rate": labels.float().mean(),
        }
        for key, value in expected.items():
            torch.testing.assert_close(actual[key], value)

    def test_empty_masks_return_finite_zero_metrics(self):
        probs = torch.rand(2, 3, 1)
        targets = torch.rand(2, 3, 1)
        valid = torch.zeros(2, 3, dtype=torch.bool)
        stats = self.agent._binary_classification_stats(probs, targets, valid)
        retention = self.agent._retention_diagnostics(
            probs,
            valid,
            malicious_targets=targets,
            utility_targets=targets,
        )
        for value in (*stats.values(), *retention.values()):
            self.assertTrue(torch.isfinite(value).all())
            self.assertEqual(float(value), 0.0)

if __name__ == "__main__":
    unittest.main()
