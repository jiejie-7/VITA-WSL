from __future__ import annotations

import unittest

import torch

from src.vita.agent import VITAAgent, VITAAgentConfig


class EdgeTrustOffAgentTests(unittest.TestCase):
    def test_recovery_requires_edge_trust(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires edge trust"):
            VITAAgent(
                VITAAgentConfig(
                    obs_dim=6,
                    state_dim=8,
                    action_dim=4,
                    hidden_dim=16,
                    latent_dim=16,
                    bypass_vib=True,
                    enable_edge_trust=False,
                    enable_message_recovery=True,
                )
            )

    def test_off_removes_edge_outputs_losses_and_gradients(self) -> None:
        torch.manual_seed(17)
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
            enable_edge_trust=False,
            trust_action_loss_weight=0.0,
            trust_node_weight=1.0,
            trust_malicious_weight=1.0,
            trust_preliminary_edge_weight=1.0,
            trust_margin_weight=1.0,
            trust_counterfactual_weight=0.0,
            trust_consistency_weight=1.0,
            trust_use_utility_for_gate=False,
            enable_receiver_threshold=True,
            receiver_threshold_keep_weight=0.0,
            receiver_threshold_supervision_weight=0.0,
            sender_reputation_mode="off",
            reputation_brier_weight=0.0,
            enable_edge_attack=True,
            enable_message_recovery=False,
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
        channel_noise = 0.2 * torch.randn(batch_size, neighbors, hidden_dim)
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
            channel_noise,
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
        torch.testing.assert_close(
            out["preliminary_edge_attack_prob"],
            torch.zeros_like(out["preliminary_edge_attack_prob"]),
        )
        torch.testing.assert_close(
            out["edge_malicious_prob"],
            torch.zeros_like(out["edge_malicious_prob"]),
        )
        self.assertGreater(float(out["edge_keep_mean"]), 0.999)
        for key in ("log_probs", "values", "edge_reliability", "receiver_keep_rate"):
            self.assertTrue(torch.isfinite(out[key]).all(), key)

        loss = -out["log_probs"].mean() + out["values"].square().mean()
        loss.backward()
        self.assertTrue(
            all(
                param.grad is None
                for param in agent.trust_predictor.preliminary_edge_head.parameters()
            )
        )
        self.assertTrue(
            all(
                param.grad is None
                for param in agent.trust_predictor.malicious_head.parameters()
            )
        )


if __name__ == "__main__":
    unittest.main()
