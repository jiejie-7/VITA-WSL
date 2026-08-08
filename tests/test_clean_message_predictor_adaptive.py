import unittest

import torch

from src.vita.components.clean_message_predictor import (
    CleanMessagePredictor,
    CleanMessagePredictorConfig,
)


class TestAdaptiveCleanMessagePredictor(unittest.TestCase):
    def test_soft_evidence_preserves_message_gradient(self):
        predictor = CleanMessagePredictor(
            CleanMessagePredictorConfig(
                message_dim=2,
                receiver_context_dim=2,
            )
        )
        predictor.requires_grad_(False)
        with torch.no_grad():
            for parameter in predictor.parameters():
                parameter.zero_()

        message = torch.tensor(
            [[[0.11, 0.0]]],
            dtype=torch.float32,
            requires_grad=True,
        )
        output = predictor.adaptive_step(
            message,
            torch.zeros(1, 2),
            torch.ones(1, 1, 1),
            torch.zeros(1, 1, predictor.cfg.hidden_dim),
            torch.zeros(1, 1, 2),
            torch.ones(1, 1, 1),
            residual_threshold=0.1,
            residual_temperature=0.05,
        )

        self.assertEqual(float(output["anomaly_evidence"].item()), 1.0)
        soft_evidence = output["soft_anomaly_evidence"]
        self.assertGreater(float(soft_evidence.item()), 0.5)
        soft_evidence.sum().backward()
        self.assertIsNotNone(message.grad)
        self.assertTrue(torch.isfinite(message.grad).all())
        self.assertGreater(float(message.grad.abs().sum().item()), 0.0)

    def test_non_positive_temperature_is_rejected(self):
        predictor = CleanMessagePredictor(
            CleanMessagePredictorConfig(
                message_dim=2,
                receiver_context_dim=2,
            )
        )
        with self.assertRaisesRegex(ValueError, "temperature"):
            predictor.adaptive_step(
                torch.zeros(1, 1, 2),
                torch.zeros(1, 2),
                torch.ones(1, 1, 1),
                torch.zeros(1, 1, predictor.cfg.hidden_dim),
                torch.zeros(1, 1, 2),
                torch.ones(1, 1, 1),
                residual_threshold=0.1,
                residual_temperature=0.0,
            )


if __name__ == "__main__":
    unittest.main()
