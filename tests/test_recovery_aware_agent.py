from __future__ import annotations

import unittest

import torch

from src.vita.agent import VITAAgent, VITAAgentConfig


class RecoveryAwareAgentTests(unittest.TestCase):
    def test_recovery_aware_gate_rejects_invalid_dependencies(self) -> None:
        common = {
            "obs_dim": 6,
            "state_dim": 8,
            "action_dim": 4,
            "hidden_dim": 16,
            "latent_dim": 16,
            "enable_recovery_aware_gate": True,
        }
        with self.assertRaisesRegex(ValueError, "threshold routing"):
            VITAAgent(
                VITAAgentConfig(
                    **common,
                    enable_receiver_threshold=False,
                    enable_message_recovery=True,
                )
            )
        with self.assertRaisesRegex(ValueError, "message recovery"):
            VITAAgent(
                VITAAgentConfig(
                    **common,
                    enable_receiver_threshold=True,
                    enable_message_recovery=False,
                )
            )

    def test_dual_threshold_metrics_and_gradients_reach_router(self) -> None:
        torch.manual_seed(23)
        batch_size, neighbors, history = 4, 3, 1
        obs_dim, state_dim, action_dim, hidden_dim = 6, 8, 4, 16
        cfg = VITAAgentConfig(
            obs_dim=obs_dim,
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            latent_dim=hidden_dim,
            max_neighbors=neighbors,
            comm_dropout=0.0,
            bypass_vib=True,
            enable_kl=False,
            enable_trust=True,
            trust_action_loss_weight=0.0,
            trust_counterfactual_weight=0.0,
            trust_consistency_weight=0.0,
            trust_use_utility_for_gate=False,
            enable_receiver_threshold=True,
            receiver_threshold_min=0.15,
            receiver_threshold_max=0.25,
            receiver_threshold_keep_weight=0.0,
            receiver_threshold_supervision_weight=0.1,
            enable_recovery_aware_gate=True,
            receiver_recovery_threshold_min=0.75,
            receiver_recovery_threshold_max=0.85,
            sender_reputation_mode="instant",
            enable_node_attack=True,
            node_attack_budget=0.25,
            enable_edge_attack=True,
            edge_attack_drop_budget=0.25,
            edge_attack_perturb_budget=0.25,
            enable_message_recovery=True,
            message_recovery_loss_weight=0.5,
            message_recovery_confidence_weight=0.1,
        )
        agent = VITAAgent(cfg)
        agent.set_comm_enabled(True)
        agent.set_comm_strength(1.0)
        agent.set_trust_strength(1.0)

        out = agent.evaluate_actions(
            torch.randn(batch_size, history, obs_dim),
            torch.randn(batch_size, state_dim),
            torch.randn(batch_size, neighbors, history, obs_dim),
            torch.ones(batch_size, neighbors, 1),
            torch.ones(batch_size, neighbors, 1),
            None,
            None,
            None,
            torch.full((batch_size, neighbors, 1), 0.2),
            torch.randint(0, action_dim, (batch_size, 1)),
            torch.zeros(batch_size, hidden_dim),
            torch.zeros(batch_size, hidden_dim),
            torch.ones(batch_size, 1),
            torch.ones(batch_size, action_dim),
        )

        self.assertAlmostEqual(out["receiver_clean_threshold_mean"].item(), 0.2)
        self.assertAlmostEqual(out["receiver_recovery_threshold_mean"].item(), 0.8)
        for key in (
            "clean_message_keep_ratio",
            "attacked_node_message_leakage_ratio",
            "recoverable_link_keep_ratio",
            "good_recovery_keep_ratio",
            "bad_recovery_keep_ratio",
            "quality_weighted_harmful_keep_ratio",
            "receiver_clean_keep_rate",
            "receiver_recovery_keep_rate",
        ):
            self.assertTrue(torch.isfinite(out[key]).all(), key)

        out["trust_loss"].backward()
        recovery_head = agent.receiver_threshold_router.recovery_threshold_mlp
        self.assertIsNotNone(recovery_head)
        self.assertTrue(
            any(
                param.grad is not None and bool((param.grad.abs() > 0).any())
                for param in recovery_head.parameters()
            )
        )


if __name__ == "__main__":
    unittest.main()
