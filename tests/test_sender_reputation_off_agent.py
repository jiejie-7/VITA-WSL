from __future__ import annotations

import unittest

import torch

from src.vita.agent import VITAAgent, VITAAgentConfig


class SenderReputationOffAgentTests(unittest.TestCase):
    def test_off_removes_node_losses_and_node_conditioning(self) -> None:
        torch.manual_seed(11)
        batch_size, neighbors, history = 3, 2, 1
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
            trust_node_weight=1.0,
            trust_malicious_weight=0.0,
            trust_preliminary_edge_weight=0.0,
            trust_margin_weight=0.0,
            trust_counterfactual_weight=0.0,
            trust_consistency_weight=0.0,
            trust_use_utility_for_gate=False,
            enable_receiver_threshold=True,
            receiver_threshold_keep_weight=0.0,
            receiver_threshold_supervision_weight=0.0,
            sender_reputation_mode="off",
            reputation_brier_weight=1.0,
            enable_edge_attack=True,
            enable_message_recovery=True,
            message_recovery_loss_weight=0.0,
            message_recovery_confidence_weight=0.0,
        )
        agent = VITAAgent(cfg)
        agent.set_comm_enabled(True)
        agent.set_comm_strength(1.0)
        agent.set_trust_strength(1.0)

        obs_seq = torch.randn(batch_size, history, obs_dim)
        state = torch.randn(batch_size, state_dim)
        neighbor_seq = torch.randn(batch_size, neighbors, history, obs_dim)
        neighbor_mask = torch.ones(batch_size, neighbors, 1)
        channel_mask = torch.ones(batch_size, neighbors, 1)
        channel_mask[0, 0] = 0.0
        node_prior = torch.rand(batch_size, neighbors, 1)
        actions = torch.randint(0, action_dim, (batch_size, 1))
        rnn_actor = torch.zeros(batch_size, hidden_dim)
        rnn_critic = torch.zeros(batch_size, hidden_dim)
        masks = torch.ones(batch_size, 1)
        avail_actions = torch.ones(batch_size, action_dim)

        out = agent.evaluate_actions(
            obs_seq,
            state,
            neighbor_seq,
            neighbor_mask,
            channel_mask,
            None,
            None,
            None,
            node_prior,
            actions,
            rnn_actor,
            rnn_critic,
            masks,
            avail_actions,
        )

        self.assertEqual(out["trust_loss"].detach().item(), 0.0)
        self.assertGreater(float(out["node_keep_mean"]), 0.999)
        expected_posterior = torch.full_like(out["node_attack_posterior"], 1e-5)
        torch.testing.assert_close(out["node_attack_posterior"], expected_posterior)
        for key in (
            "log_probs",
            "values",
            "edge_reliability",
            "recovery_active_ratio",
            "receiver_keep_rate",
        ):
            self.assertTrue(torch.isfinite(out[key]).all(), key)

        loss = -out["log_probs"].mean() + out["values"].square().mean()
        loss.backward()

        self.assertTrue(
            all(param.grad is None for param in agent.trust_predictor.node_head.parameters())
        )
        self.assertTrue(
            all(
                param.grad is None
                for param in agent.trust_predictor.node_posterior_net.parameters()
            )
        )
        self.assertTrue(
            any(
                param.grad is not None and bool((param.grad.abs() > 0).any())
                for param in agent.trust_predictor.malicious_head.parameters()
            )
        )


if __name__ == "__main__":
    unittest.main()
