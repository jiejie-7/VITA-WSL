from __future__ import annotations

import inspect
import unittest

import torch

from src.vita.agent import VITAAgent, VITAAgentConfig


class OnlineAgentAttributionTests(unittest.TestCase):
    @staticmethod
    def _agent(*, enable: bool = True) -> VITAAgent:
        return VITAAgent(
            VITAAgentConfig(
                obs_dim=32,
                state_dim=64,
                action_dim=8,
                hidden_dim=128,
                latent_dim=128,
                bypass_vib=True,
                enable_online_spatiotemporal_attribution=enable,
            )
        )

    def test_online_step_is_finite_and_preserves_pair_state_shapes(self) -> None:
        torch.manual_seed(5)
        agent = self._agent()
        batch, sender = 3, 5
        messages = torch.randn(batch, sender, 128)
        context = torch.randn(batch, 128)
        received = torch.ones(batch, sender, 1)
        prior = torch.full((batch, sender, 1), 0.2)
        summary = torch.rand(batch, sender, 1)
        confidence = torch.rand(batch, sender, 1)
        hidden = torch.zeros(batch, sender, 64)
        last = torch.zeros_like(messages)
        history = torch.zeros(batch, sender, 1)
        first = agent.online_attribution_step(
            messages,
            context,
            received,
            prior,
            summary,
            confidence,
            hidden,
            last,
            history,
        )
        self.assertEqual(first["final_hidden_state"].shape, hidden.shape)
        self.assertEqual(first["final_last_message"].shape, last.shape)
        self.assertEqual(
            first["final_history_available"].shape,
            history.shape,
        )
        self.assertEqual(first["node_posterior"].shape, prior.shape)
        self.assertEqual(first["edge_posterior"].shape, prior.shape)
        for key in (
            "residual_score",
            "node_posterior",
            "edge_posterior",
            "final_hidden_state",
        ):
            self.assertTrue(torch.isfinite(first[key]).all())

    def test_source_conditioned_message_never_leaks_high_risk_node(self) -> None:
        received = torch.full((1, 2, 4), 7.0)
        repaired = torch.full_like(received, 2.0)
        node_prob = torch.tensor([[[1.0], [0.0]]])
        edge_prob = torch.tensor([[[0.0], [1.0]]])
        confidence = torch.ones(1, 2, 1)
        mask = torch.ones(1, 2, 1)
        result = VITAAgent.source_conditioned_online_messages(
            received,
            repaired,
            node_prob,
            edge_prob,
            confidence,
            mask,
            mask,
        )
        torch.testing.assert_close(
            result["message"][0, 0],
            torch.zeros(4),
        )
        torch.testing.assert_close(
            result["availability"][0, 0],
            torch.zeros(1),
        )
        torch.testing.assert_close(
            result["message"][0, 1],
            torch.full((4,), 2.0),
        )

    def test_drop_can_only_reopen_through_recovery_confidence(self) -> None:
        received = torch.zeros(1, 1, 3)
        repaired = torch.ones_like(received)
        scalar = torch.zeros(1, 1, 1)
        sender = torch.ones_like(scalar)
        dropped = torch.zeros_like(scalar)
        no_confidence = VITAAgent.source_conditioned_online_messages(
            received,
            repaired,
            scalar,
            scalar,
            scalar,
            sender,
            dropped,
        )
        full_confidence = VITAAgent.source_conditioned_online_messages(
            received,
            repaired,
            scalar,
            scalar,
            sender,
            sender,
            dropped,
        )
        self.assertEqual(float(no_confidence["availability"]), 0.0)
        self.assertEqual(float(full_confidence["availability"]), 1.0)
        torch.testing.assert_close(
            full_confidence["message"],
            repaired,
        )

    def test_old_checkpoint_loads_without_online_predictor_keys(self) -> None:
        old_agent = self._agent(enable=False)
        new_agent = self._agent(enable=True)
        new_agent.load_state_dict(old_agent.state_dict())

    def test_online_checkpoint_loads_when_predictor_is_disabled(self) -> None:
        online_agent = self._agent(enable=True)
        disabled_agent = self._agent(enable=False)
        disabled_agent.load_state_dict(online_agent.state_dict())

    def test_full_act_uses_online_state_without_supervised_source_inputs(self) -> None:
        torch.manual_seed(11)
        agent = self._agent()
        agent.set_comm_strength(1.0)
        agent.set_trust_strength(1.0)
        batch, sender = 2, 3
        obs = torch.randn(batch, 1, 32)
        state = torch.randn(batch, 64)
        neighbor = torch.randn(batch, sender, 1, 32)
        mask = torch.ones(batch, sender, 1)
        actor_state = torch.zeros(batch, 128)
        critic_state = torch.zeros(batch, 128)
        rnn_mask = torch.ones(batch, 1)
        available_actions = torch.ones(batch, 8)
        predictor_hidden = torch.zeros(batch, sender, 64)
        predictor_last = torch.zeros(batch, sender, 128)
        predictor_available = torch.zeros(batch, sender, 1)
        output = agent.act(
            obs,
            state,
            neighbor,
            mask,
            mask,
            torch.zeros(batch, sender, 128),
            None,
            None,
            torch.full((batch, sender, 1), 0.2),
            actor_state,
            critic_state,
            rnn_mask,
            available_actions,
            deterministic=True,
            online_summary_evidence=torch.zeros(batch, sender, 1),
            online_summary_confidence=torch.zeros(batch, sender, 1),
            online_predictor_hidden_state=predictor_hidden,
            online_predictor_last_message=predictor_last,
            online_predictor_history_available=predictor_available,
            return_debug=True,
        )
        self.assertEqual(output["actions"].shape, (batch, 1))
        self.assertEqual(
            output["online_predictor_hidden_state"].shape,
            predictor_hidden.shape,
        )
        self.assertEqual(
            output["online_local_evidence"].shape,
            (batch, sender, 1),
        )
        self.assertTrue(torch.isfinite(output["comm_feat"]).all())
        self.assertTrue(torch.isfinite(output["node_attack_posterior"]).all())
        for key in (
            "online_edge_attack_posterior",
            "online_summary_evidence",
            "online_summary_confidence",
            "online_safe_availability",
            "online_clean_weight",
            "online_recovery_weight",
        ):
            self.assertEqual(output[key].shape, (batch, sender, 1))
            self.assertTrue(torch.isfinite(output[key]).all())

        for key in (
            "online_availability_mean",
            "online_clean_message_availability",
            "online_attacked_node_availability",
            "online_recoverable_link_availability",
            "online_recoverable_link_recovery_weight",
            "online_edge_posterior_attacked_mean",
            "online_edge_posterior_clean_mean",
            "online_edge_posterior_gap",
        ):
            self.assertEqual(output[key].numel(), 1)
            self.assertTrue(torch.isfinite(output[key]))
            self.assertGreaterEqual(float(output[key].detach()), -1.0)
            self.assertLessEqual(float(output[key].detach()), 1.0)

    def test_online_step_has_no_attack_label_arguments(self) -> None:
        parameters = inspect.signature(
            VITAAgent.online_attribution_step
        ).parameters
        for forbidden in (
            "node_attack_mask",
            "edge_attack_mask",
            "neighbor_malicious",
        ):
            self.assertNotIn(forbidden, parameters)

    def test_rollout_and_training_replay_match_and_freeze_predictor(self) -> None:
        torch.manual_seed(23)
        agent = self._agent()
        agent.eval()
        agent.set_comm_strength(1.0)
        agent.set_trust_strength(1.0)
        batch, sender = 4, 3
        obs = torch.randn(batch, 1, 32)
        state = torch.randn(batch, 64)
        neighbor = torch.randn(batch, sender, 1, 32)
        edge_mask = torch.ones(batch, sender, 1)
        channel_noise = torch.zeros(batch, sender, 128)
        node_prior = torch.full((batch, sender, 1), 0.2)
        actor_state = torch.zeros(batch, 128)
        critic_state = torch.zeros(batch, 128)
        rnn_mask = torch.ones(batch, 1)
        available_actions = torch.ones(batch, 8)
        summary = torch.rand(batch, sender, 1)
        confidence = torch.rand(batch, sender, 1)
        predictor_hidden = torch.randn(batch, sender, 64)
        predictor_last = torch.randn(batch, sender, 128)
        predictor_available = torch.ones(batch, sender, 1)

        rollout = agent.act(
            obs,
            state,
            neighbor,
            edge_mask,
            edge_mask,
            channel_noise,
            None,
            None,
            node_prior,
            actor_state,
            critic_state,
            rnn_mask,
            available_actions,
            deterministic=True,
            online_summary_evidence=summary,
            online_summary_confidence=confidence,
            online_predictor_hidden_state=predictor_hidden,
            online_predictor_last_message=predictor_last,
            online_predictor_history_available=predictor_available,
        )
        agent._trust_loss = lambda *args, **kwargs: self.fail(
            "online training must not call supervised source losses"
        )
        replay = agent.evaluate_actions(
            obs,
            state,
            neighbor,
            edge_mask,
            edge_mask,
            channel_noise,
            None,
            None,
            node_prior,
            rollout["actions"],
            actor_state,
            critic_state,
            rnn_mask,
            available_actions,
            online_summary_evidence=summary,
            online_summary_confidence=confidence,
            online_predictor_hidden_state=predictor_hidden,
            online_predictor_last_message=predictor_last,
            online_predictor_history_available=predictor_available,
        )
        torch.testing.assert_close(
            replay["log_probs"],
            rollout["log_probs"],
            atol=1e-6,
            rtol=1e-6,
        )

        agent.zero_grad(set_to_none=True)
        (-replay["log_probs"].mean()).backward()
        self.assertTrue(
            any(
                parameter.grad is not None
                for parameter in agent.actor_encoder.parameters()
            )
        )
        self.assertTrue(
            all(
                parameter.grad is None
                for parameter in agent.clean_message_predictor.parameters()
            )
        )


if __name__ == "__main__":
    unittest.main()
