from __future__ import annotations

import unittest
from pathlib import Path

import torch

from src.algorithms.onpolicy_baseline import build_onpolicy_smac_args
from src.utils import load_config
from src.vita.agent import VITAAgent, VITAAgentConfig


class RiskConstrainedRoutingTest(unittest.TestCase):
    @staticmethod
    def _agent() -> VITAAgent:
        return VITAAgent(
            VITAAgentConfig(
                obs_dim=4,
                state_dim=5,
                action_dim=3,
                hidden_dim=8,
                latent_dim=8,
            )
        )

    def test_constraint_metrics_and_gradient_directions(self) -> None:
        agent = self._agent()
        gate = torch.tensor(
            [[[0.9], [0.8], [0.2], [0.1]]],
            requires_grad=True,
        )
        useful = torch.tensor([[[1.0], [1.0], [0.0], [0.0]]])
        harmful = 1.0 - useful
        valid = torch.ones_like(useful)

        stats = agent._risk_constrained_routing_stats(
            gate,
            useful,
            harmful,
            valid,
            useful_keep_target=0.95,
            harmful_leak_budget=0.05,
        )

        self.assertAlmostEqual(
            stats["useful_message_keep_ratio"].item(), 0.85, places=6
        )
        self.assertAlmostEqual(
            stats["harmful_message_leakage_ratio"].item(), 0.15, places=6
        )
        self.assertAlmostEqual(stats["useful_keep_violation"].item(), 0.10, places=6)
        self.assertAlmostEqual(stats["harmful_leak_violation"].item(), 0.10, places=6)

        loss = 0.1 * (
            stats["useful_keep_violation"].pow(2)
            + stats["harmful_leak_violation"].pow(2)
        )
        loss.backward()
        self.assertTrue(bool((gate.grad[0, :2] < 0.0).all()))
        self.assertTrue(bool((gate.grad[0, 2:] > 0.0).all()))

    def test_empty_target_groups_do_not_create_false_violations(self) -> None:
        agent = self._agent()
        gate = torch.full((1, 2, 1), 0.5)
        zeros = torch.zeros_like(gate)

        stats = agent._risk_constrained_routing_stats(
            gate,
            zeros,
            zeros,
            zeros,
            useful_keep_target=0.95,
            harmful_leak_budget=0.05,
        )

        for value in stats.values():
            self.assertTrue(torch.isfinite(value))
            self.assertEqual(value.item(), 0.0)

    def test_risk_constraints_reject_overlapping_gate_objectives(self) -> None:
        common = {
            "obs_dim": 4,
            "state_dim": 5,
            "action_dim": 3,
            "hidden_dim": 8,
            "latent_dim": 8,
            "enable_risk_constrained_routing": True,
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
        with self.assertRaisesRegex(ValueError, "replaces"):
            VITAAgent(
                VITAAgentConfig(
                    **common,
                    enable_receiver_threshold=True,
                    enable_message_recovery=True,
                    receiver_threshold_supervision_weight=0.1,
                )
            )

    def test_agent_constraint_loss_reaches_single_threshold_router(self) -> None:
        torch.manual_seed(29)
        batch_size, neighbors = 4, 3
        cfg = VITAAgentConfig(
            obs_dim=6,
            state_dim=8,
            action_dim=4,
            hidden_dim=16,
            latent_dim=16,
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
            receiver_threshold_min=0.2,
            receiver_threshold_max=0.4,
            receiver_threshold_supervision_weight=0.0,
            enable_risk_constrained_routing=True,
            routing_useful_keep_target=1.0,
            routing_harmful_leak_budget=0.0,
            routing_useful_constraint_weight=0.1,
            routing_harmful_constraint_weight=0.1,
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
            torch.randn(batch_size, 1, cfg.obs_dim),
            torch.randn(batch_size, cfg.state_dim),
            torch.randn(batch_size, neighbors, 1, cfg.obs_dim),
            torch.ones(batch_size, neighbors, 1),
            torch.ones(batch_size, neighbors, 1),
            None,
            None,
            None,
            torch.full((batch_size, neighbors, 1), 0.2),
            torch.randint(0, cfg.action_dim, (batch_size, 1)),
            torch.zeros(batch_size, cfg.hidden_dim),
            torch.zeros(batch_size, cfg.hidden_dim),
            torch.ones(batch_size, 1),
            torch.ones(batch_size, cfg.action_dim),
        )

        self.assertGreater(out["routing_constraint_loss"].item(), 0.0)
        self.assertEqual(out["receiver_gate_supervision_loss"].item(), 0.0)
        out["trust_loss"].backward()
        self.assertTrue(
            any(
                parameter.grad is not None
                and bool((parameter.grad.abs() > 0.0).any())
                for parameter in agent.receiver_threshold_router.threshold_mlp.parameters()
            )
        )

    def test_experiment_config_enables_only_single_threshold_constraints(self) -> None:
        path = Path(
            "configs/smac/MMM2/joint_node_link/"
            "vita_mmm2_joint_node_link_recovery_v3_risk_constrained_comm9_n5.yaml"
        )
        cfg = load_config(path)
        args = build_onpolicy_smac_args(cfg, config_path=path)

        self.assertIn("--vita_enable_risk_constrained_routing", args)
        self.assertNotIn("--vita_enable_recovery_aware_gate", args)
        supervision_index = args.index("--vita_receiver_threshold_supervision_weight")
        self.assertEqual(args[supervision_index + 1], "0.0")


if __name__ == "__main__":
    unittest.main()
