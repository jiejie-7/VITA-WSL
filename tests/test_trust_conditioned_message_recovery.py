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

    def test_content_modes_share_trigger_but_replace_different_content(self) -> None:
        module = TrustConditionedMessageRecovery(
            message_dim=4,
            context_dim=4,
            enable=True,
        )
        with torch.no_grad():
            module.context_proj.weight.copy_(torch.eye(4))
            module.context_proj.bias.zero_()

        received = torch.tensor(
            [[[0.0, 0.0, 0.0, 0.0], [2.0, 2.0, 2.0, 2.0]]]
        )
        clean = torch.tensor(
            [[[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0]]]
        )
        sender_mask = torch.ones(1, 2, 1)
        received_mask = torch.tensor([[[0.0], [1.0]]])
        edge_targets = torch.tensor([[[1.0], [0.0]]])
        context = torch.full((1, 4), 3.0)
        expected = {
            "reopen_only": torch.zeros(4),
            "context": torch.full((4,), 3.0),
            "consensus": torch.full((4,), 2.0),
            "learned": torch.full((4,), 2.0),
            "oracle": torch.ones(4),
        }

        for mode, expected_message in expected.items():
            module.set_mode(mode)
            out = module(
                received,
                context,
                torch.zeros(1, 2, 1),
                edge_targets,
                sender_mask,
                received_mask,
                trust_strength=1.0,
                clean_messages=clean,
                node_attack_targets=torch.zeros(1, 2, 1),
                edge_attack_targets=edge_targets,
                drop_targets=1.0 - received_mask,
                training=False,
            )
            self.assertTrue(
                torch.allclose(out["candidate_messages"][0, 0], expected_message),
                msg=mode,
            )
            self.assertAlmostEqual(out["candidate_mask"][0, 0, 0].item(), 1.0)

        self.assertAlmostEqual(out["recovery_raw"].item(), 0.0, places=6)
        self.assertGreater(out["corrupted_recovery_raw"].item(), 0.0)
        self.assertAlmostEqual(out["recovery_normalized_gain"].item(), 1.0, places=6)
        self.assertAlmostEqual(out["recovery_activation_precision"].item(), 1.0, places=6)

        module.set_mode("off")
        off = module(
            received,
            context,
            torch.zeros(1, 2, 1),
            edge_targets,
            sender_mask,
            received_mask,
            trust_strength=1.0,
            clean_messages=clean,
            node_attack_targets=torch.zeros(1, 2, 1),
            edge_attack_targets=edge_targets,
            drop_targets=1.0 - received_mask,
            training=False,
        )
        self.assertAlmostEqual(off["candidate_mask"][0, 0, 0].item(), 0.0)
        self.assertAlmostEqual(off["recovery_normalized_gain"].item(), 0.0, places=6)

    def test_scoped_oracles_only_restore_selected_link_attack_type(self) -> None:
        module = TrustConditionedMessageRecovery(
            message_dim=4,
            context_dim=4,
            enable=True,
        )
        received = torch.tensor(
            [[
                [0.0, 0.0, 0.0, 0.0],
                [-2.0, -2.0, -2.0, -2.0],
                [3.0, 3.0, 3.0, 3.0],
            ]]
        )
        clean = torch.tensor(
            [[
                [1.0, 1.0, 1.0, 1.0],
                [2.0, 2.0, 2.0, 2.0],
                [3.0, 3.0, 3.0, 3.0],
            ]]
        )
        sender_mask = torch.ones(1, 3, 1)
        received_mask = torch.tensor([[[0.0], [1.0], [1.0]]])
        drop_targets = torch.tensor([[[1.0], [0.0], [0.0]]])
        perturb_targets = torch.tensor([[[0.0], [1.0], [0.0]]])
        with torch.no_grad():
            module.context_proj.weight.zero_()
            module.context_proj.bias.fill_(4.0)

        expected_alpha = {
            "oracle_drop": torch.tensor([1.0, 0.0, 0.0]),
            "oracle_perturb": torch.tensor([0.0, 1.0, 0.0]),
            "oracle_all": torch.tensor([1.0, 1.0, 0.0]),
            "learned_oracle_trigger": torch.tensor([1.0, 1.0, 0.0]),
        }

        for mode, alpha in expected_alpha.items():
            module.set_mode(mode)
            out = module(
                received,
                torch.zeros(1, 4),
                torch.zeros(1, 3, 1),
                torch.ones(1, 3, 1),
                sender_mask,
                received_mask,
                trust_strength=1.0,
                clean_messages=clean,
                node_attack_targets=torch.zeros(1, 3, 1),
                edge_attack_targets=perturb_targets,
                drop_targets=drop_targets,
                training=False,
            )
            torch.testing.assert_close(out["repair_alpha"].view(-1), alpha)
            if mode == "learned_oracle_trigger":
                torch.testing.assert_close(
                    out["candidate_messages"][0, 0], torch.full((4,), 4.0)
                )
                self.assertEqual(out["candidate_mask"][0, 0, 0].item(), 1.0)
            elif mode in {"oracle_drop", "oracle_all"}:
                torch.testing.assert_close(out["candidate_messages"][0, 0], clean[0, 0])
                self.assertEqual(out["candidate_mask"][0, 0, 0].item(), 1.0)
            else:
                torch.testing.assert_close(out["candidate_messages"][0, 0], received[0, 0])
                self.assertEqual(out["candidate_mask"][0, 0, 0].item(), 0.0)
            if mode == "learned_oracle_trigger":
                torch.testing.assert_close(
                    out["candidate_messages"][0, 1], torch.full((4,), 4.0)
                )
            elif mode in {"oracle_perturb", "oracle_all"}:
                torch.testing.assert_close(out["candidate_messages"][0, 1], clean[0, 1])
            else:
                torch.testing.assert_close(out["candidate_messages"][0, 1], received[0, 1])

    def test_oracle_requires_pre_link_clean_messages(self) -> None:
        module = TrustConditionedMessageRecovery(
            message_dim=4,
            context_dim=4,
            enable=True,
            mode="oracle",
        )
        with self.assertRaisesRegex(ValueError, "clean_messages"):
            module(
                torch.zeros(1, 1, 4),
                torch.zeros(1, 4),
                torch.zeros(1, 1, 1),
                torch.ones(1, 1, 1),
                torch.ones(1, 1, 1),
                torch.ones(1, 1, 1),
                trust_strength=1.0,
            )

    def test_invalid_mode_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported message recovery mode"):
            TrustConditionedMessageRecovery(
                message_dim=4,
                context_dim=4,
                enable=True,
                mode="invalid",
            )


if __name__ == "__main__":
    unittest.main()
