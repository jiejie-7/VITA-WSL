from __future__ import annotations

import unittest
from pathlib import Path

import torch

from src.algorithms.onpolicy_baseline import build_onpolicy_smac_args
from src.main import _apply_runtime_overrides
from src.utils import load_config
from src.vita.agent import VITAAgent, VITAAgentConfig


class OnlineRoutingModeTests(unittest.TestCase):
    @staticmethod
    def _agent(*, enable: bool, routing_mode: str = "joint") -> VITAAgent:
        return VITAAgent(
            VITAAgentConfig(
                obs_dim=32,
                state_dim=64,
                action_dim=8,
                hidden_dim=128,
                latent_dim=128,
                bypass_vib=True,
                enable_online_spatiotemporal_attribution=enable,
                online_routing_mode=routing_mode,
            )
        )

    def test_invalid_mode_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "online_routing_mode"):
            self._agent(enable=True, routing_mode="invalid")

    def test_runtime_mode_reaches_onpolicy_arguments(self) -> None:
        config_path = Path(
            "configs/smac/MMM2/joint_node_link/"
            "vita_mmm2_spatiotemporal_value_routing_abstention_smoke100k_comm9_n5.yaml"
        )
        cfg = _apply_runtime_overrides(
            load_config(config_path),
            seed=1,
            online_routing_mode="attention_only",
        )
        self.assertEqual(cfg["model"]["online_routing_mode"], "attention_only")
        args = build_onpolicy_smac_args(cfg, config_path=config_path)
        index = args.index("--vita_online_routing_mode")
        self.assertEqual(args[index + 1], "attention_only")

    def test_probe_only_preserves_canonical_action_path(self) -> None:
        torch.manual_seed(41)
        control = self._agent(enable=False)
        probe = self._agent(enable=True, routing_mode="probe_only")
        probe.load_state_dict(control.state_dict())
        control.eval()
        probe.eval()
        control.set_comm_strength(1.0)
        probe.set_comm_strength(1.0)
        control.set_trust_strength(1.0)
        probe.set_trust_strength(1.0)

        batch, sender = 2, 3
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

        control_out = control.act(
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
            return_debug=True,
        )
        probe_out = probe.act(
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
            online_summary_evidence=torch.zeros(batch, sender, 1),
            online_summary_confidence=torch.zeros(batch, sender, 1),
            online_predictor_hidden_state=torch.zeros(batch, sender, 64),
            online_predictor_last_message=torch.zeros(batch, sender, 128),
            online_predictor_history_available=torch.zeros(batch, sender, 1),
            return_debug=True,
        )

        torch.testing.assert_close(probe_out["comm_feat"], control_out["comm_feat"])
        torch.testing.assert_close(probe_out["actions"], control_out["actions"])


if __name__ == "__main__":
    unittest.main()
