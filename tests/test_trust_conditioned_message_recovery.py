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

    def test_oracle_quality_choice_selects_raw_repair_or_close(self) -> None:
        module = TrustConditionedMessageRecovery(
            message_dim=4,
            context_dim=4,
            enable=True,
            mode="oracle_quality_choice",
        )
        with torch.no_grad():
            module.context_proj.weight.zero_()
            module.context_proj.bias.fill_(1.0)

        received = torch.tensor([1.0, 0.0, 0.0, 5.0, 2.0, 0.0]).view(6, 1, 1).expand(6, 1, 4)
        clean = torch.tensor([1.0, 1.0, 1.0, 5.0, -1.0, -1.0]).view(6, 1, 1).expand(6, 1, 4)
        received_mask = torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0, 0.0]).view(6, 1, 1)
        node_attack = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]).view(6, 1, 1)
        node_prob = node_attack.clone()
        link_attack = torch.tensor([0.0, 1.0, 0.0, 0.0, 1.0, 0.0]).view(6, 1, 1)
        drop = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 1.0]).view(6, 1, 1)
        kwargs = dict(
            clean_messages=clean,
            node_attack_targets=node_attack,
            edge_attack_targets=link_attack,
            drop_targets=drop,
        )

        out = module(
            received,
            torch.zeros(6, 4),
            node_prob,
            torch.zeros(6, 1, 1),
            torch.ones(6, 1, 1),
            received_mask,
            trust_strength=1.0,
            training=False,
            **kwargs,
        )
        torch.testing.assert_close(
            out["candidate_mask"].view(-1),
            torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]),
        )
        torch.testing.assert_close(
            out["repair_alpha"].view(-1),
            torch.tensor([0.0, 1.0, 1.0, 0.0, 0.0, 0.0]),
        )
        torch.testing.assert_close(
            out["candidate_messages"][1, 0], torch.ones(4)
        )

        module.set_mode("oracle_link_quality_choice")
        link_only = module(
            received,
            torch.zeros(6, 4),
            node_prob,
            torch.zeros(6, 1, 1),
            torch.ones(6, 1, 1),
            received_mask,
            trust_strength=1.0,
            training=False,
            **kwargs,
        )
        torch.testing.assert_close(
            link_only["candidate_mask"].view(-1),
            torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0]),
        )
        torch.testing.assert_close(
            link_only["repair_alpha"].view(-1),
            out["repair_alpha"].view(-1),
        )
        module.set_mode("learned")
        same_gate_baseline = module(
            received,
            torch.zeros(6, 4),
            node_prob,
            torch.zeros(6, 1, 1),
            torch.ones(6, 1, 1),
            received_mask,
            trust_strength=1.0,
            training=False,
            **kwargs,
        )
        for key in ("candidate_mask", "repair_confidence", "edge_issue", "edge_usability"):
            torch.testing.assert_close(
                link_only[key][:4], same_gate_baseline[key][:4], msg=key
            )

        uncertain_node = torch.zeros_like(node_prob)
        node_edge_prob = node_attack.clone()
        module.set_mode("learned")
        baseline = module(
            received,
            torch.zeros(6, 4),
            uncertain_node,
            node_edge_prob,
            torch.ones(6, 1, 1),
            received_mask,
            trust_strength=1.0,
            training=False,
            **kwargs,
        )
        module.set_mode("oracle_link_quality_choice")
        link_only = module(
            received,
            torch.zeros(6, 4),
            uncertain_node,
            node_edge_prob,
            torch.ones(6, 1, 1),
            received_mask,
            trust_strength=1.0,
            training=False,
            **kwargs,
        )
        for key in (
            "candidate_messages",
            "candidate_mask",
            "repair_alpha",
            "repair_confidence",
            "edge_issue",
            "edge_usability",
        ):
            torch.testing.assert_close(link_only[key][3], baseline[key][3], msg=key)

        with self.assertRaisesRegex(ValueError, "evaluation-only"):
            module(
                received,
                torch.zeros(6, 4),
                node_prob,
                torch.zeros(6, 1, 1),
                torch.ones(6, 1, 1),
                received_mask,
                trust_strength=1.0,
                training=True,
                **kwargs,
            )

    def test_invalid_mode_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported message recovery mode"):
            TrustConditionedMessageRecovery(
                message_dim=4,
                context_dim=4,
                enable=True,
                mode="invalid",
            )

    def test_damage_aware_selector_keeps_good_raw_message_and_repairs_drop(self) -> None:
        module = TrustConditionedMessageRecovery(
            message_dim=4,
            context_dim=4,
            enable=True,
            mode="learned",
            damage_aware=True,
            selection_margin=0.05,
            selection_temperature=0.05,
        )
        with torch.no_grad():
            module.confidence_head.weight.zero_()
            module.confidence_head.bias.fill_(torch.logit(torch.tensor(0.9)))
            module.raw_quality_head.weight.zero_()
            module.raw_quality_head.bias.fill_(torch.logit(torch.tensor(0.99)))

        received = torch.tensor(
            [[[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]]]
        )
        clean = torch.ones_like(received)
        sender_mask = torch.ones(1, 2, 1)
        received_mask = torch.tensor([[[1.0], [0.0]]])
        edge_damage_prob = torch.tensor([[[0.05], [1.0]]])
        out = module(
            received,
            torch.zeros(1, 4),
            torch.zeros(1, 2, 1),
            edge_damage_prob,
            sender_mask,
            received_mask,
            trust_strength=1.0,
            clean_messages=clean,
            node_attack_targets=torch.zeros(1, 2, 1),
            edge_attack_targets=torch.tensor([[[0.0], [1.0]]]),
            drop_targets=1.0 - received_mask,
            training=False,
        )

        self.assertLess(out["repair_alpha"][0, 0, 0].item(), 0.02)
        self.assertGreater(out["repair_alpha"][0, 1, 0].item(), 0.85)
        self.assertGreater(out["raw_quality_target"][0, 0, 0].item(), 0.99)
        self.assertEqual(out["raw_quality_target"][0, 1, 0].item(), 0.0)

    def test_damage_aware_training_uses_clean_identity_and_excludes_node_faults(self) -> None:
        module = TrustConditionedMessageRecovery(
            message_dim=4,
            context_dim=4,
            enable=True,
            mode="learned",
            loss_weight=1.0,
            confidence_weight=1.0,
            damage_aware=True,
        )
        with torch.no_grad():
            module.context_proj.weight.zero_()
            module.context_proj.bias.zero_()

        received = torch.ones(1, 1, 4)
        common = dict(
            received_messages=received,
            receiver_context=torch.zeros(1, 4),
            node_attack_prob=torch.zeros(1, 1, 1),
            edge_attack_prob=torch.zeros(1, 1, 1),
            sender_mask=torch.ones(1, 1, 1),
            received_mask=torch.ones(1, 1, 1),
            trust_strength=1.0,
            clean_messages=received.clone(),
            edge_attack_targets=torch.zeros(1, 1, 1),
            drop_targets=torch.zeros(1, 1, 1),
            training=True,
        )
        clean_out = module(
            node_attack_targets=torch.zeros(1, 1, 1),
            **common,
        )
        node_fault_out = module(
            node_attack_targets=torch.ones(1, 1, 1),
            **common,
        )

        self.assertGreater(clean_out["recovery_loss"].item(), 0.0)
        self.assertEqual(node_fault_out["recovery_loss"].item(), 0.0)
        module.zero_grad(set_to_none=True)
        clean_out["recovery_loss"].backward()
        self.assertIsNotNone(module.message_head.bias.grad)
        self.assertGreater(module.message_head.bias.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(module.confidence_head.bias.grad)
        self.assertGreater(module.confidence_head.bias.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(module.raw_quality_head.bias.grad)
        self.assertGreater(module.raw_quality_head.bias.grad.abs().sum().item(), 0.0)

    def test_damage_aware_selector_separates_link_risk_from_raw_quality(self) -> None:
        module = TrustConditionedMessageRecovery(
            message_dim=4,
            context_dim=4,
            enable=True,
            mode="learned",
            damage_aware=True,
            selection_margin=0.05,
            selection_temperature=0.05,
        )
        with torch.no_grad():
            module.confidence_head.weight.zero_()
            module.confidence_head.bias.fill_(torch.logit(torch.tensor(0.8)))
            module.raw_quality_head.weight.zero_()

        common = dict(
            received_messages=torch.ones(1, 1, 4),
            receiver_context=torch.zeros(1, 4),
            node_attack_prob=torch.zeros(1, 1, 1),
            edge_attack_prob=torch.full((1, 1, 1), 0.8),
            sender_mask=torch.ones(1, 1, 1),
            received_mask=torch.ones(1, 1, 1),
            trust_strength=1.0,
            training=False,
        )
        with torch.no_grad():
            module.raw_quality_head.bias.fill_(torch.logit(torch.tensor(0.95)))
        good_raw = module(**common)
        with torch.no_grad():
            module.raw_quality_head.bias.fill_(torch.logit(torch.tensor(0.2)))
        bad_raw = module(**common)

        self.assertLess(
            good_raw["repair_alpha"].item(),
            bad_raw["repair_alpha"].item(),
        )
        self.assertGreater(good_raw["raw_quality_pred"].item(), 0.9)
        self.assertLess(bad_raw["raw_quality_pred"].item(), 0.3)

    def test_standard_recovery_keeps_legacy_state_dict_shape(self) -> None:
        module = TrustConditionedMessageRecovery(
            message_dim=4,
            context_dim=4,
            enable=True,
            mode="learned",
            damage_aware=False,
        )
        self.assertIsNone(module.raw_quality_head)
        self.assertFalse(
            any(key.startswith("raw_quality_head.") for key in module.state_dict())
        )


if __name__ == "__main__":
    unittest.main()
