import unittest

import torch

from src.vita.components.trust_conditioned_message_recovery import (
    TrustConditionedMessageRecovery,
)


class TrustConditionedMessageRecoveryTest(unittest.TestCase):
    def test_quality_diagnostics_are_available_during_evaluation(self) -> None:
        module = TrustConditionedMessageRecovery(
            message_dim=4,
            context_dim=4,
            enable=True,
            confidence_temperature=0.5,
        )
        received = torch.tensor(
            [[[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]]
        )
        clean = torch.ones_like(received)
        sender_mask = torch.ones(1, 2, 1)
        edge_targets = torch.tensor([[[1.0], [0.0]]])

        out = module(
            received,
            torch.zeros(1, 4),
            torch.zeros(1, 2, 1),
            edge_targets,
            sender_mask,
            sender_mask,
            trust_strength=1.0,
            clean_messages=clean,
            node_attack_targets=torch.zeros(1, 2, 1),
            edge_attack_targets=edge_targets,
            training=False,
        )

        self.assertAlmostEqual(
            out["recovery_diagnostic_mask"][0, 0, 0].item(), 1.0
        )
        self.assertAlmostEqual(
            out["recovery_diagnostic_mask"][0, 1, 0].item(), 0.0
        )
        self.assertGreater(
            out["recovery_quality_target"][0, 0, 0].item(), 0.99
        )
        self.assertTrue(
            torch.allclose(
                out["routing_useful_target"] + out["routing_harmful_target"],
                sender_mask,
            )
        )
        self.assertLess(out["routing_harmful_target"][0, 0, 0].item(), 0.01)
        self.assertEqual(out["recovery_loss"].item(), 0.0)


if __name__ == "__main__":
    unittest.main()
