from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch
from gym.spaces import Box, Discrete

from onpolicy.algorithms.r_vita.algorithm.rVITAPolicy import R_VITAPolicy
from onpolicy.config import get_config
from onpolicy.scripts.train.train_smac import parse_args as parse_smac_args
from src.algorithms.onpolicy_baseline import build_onpolicy_smac_args
from src.utils import load_config
from src.vita.agent import VITAAgent, VITAAgentConfig


class DamageAwareRecoveryConfigTest(unittest.TestCase):
    def test_yaml_maps_damage_aware_recovery_into_policy(self) -> None:
        config_path = Path(
            "configs/smac/6h_vs_8z/joint_node_link/"
            "vita_6h_vs_8z_damage_aware_recovery_10m.yaml"
        )
        cfg = load_config(config_path)
        argv = build_onpolicy_smac_args(cfg, config_path=config_path)

        self.assertIn("--vita_enable_damage_aware_recovery", argv)
        protocol_index = argv.index("--vita_joint_attack_protocol")
        epsilon_index = argv.index("--vita_shared_attack_epsilon")
        self.assertEqual(argv[protocol_index + 1], "shared_relative_random_v1")
        self.assertEqual(argv[epsilon_index + 1], "0.8")
        self.assertEqual(cfg["train"]["updates"], 3125)
        margin_index = argv.index("--vita_message_recovery_selection_margin")
        temperature_index = argv.index(
            "--vita_message_recovery_selection_temperature"
        )
        self.assertEqual(argv[margin_index + 1], "0.05")
        self.assertEqual(argv[temperature_index + 1], "0.1")

        args = parse_smac_args(argv, get_config())
        policy = R_VITAPolicy(
            args,
            Box(-1.0, 1.0, shape=(6,), dtype=np.float32),
            Box(-1.0, 1.0, shape=(8,), dtype=np.float32),
            Discrete(4),
            device=torch.device("cpu"),
        )
        self.assertTrue(policy.agent.cfg.enable_damage_aware_recovery)
        self.assertEqual(policy.agent.cfg.message_recovery_selection_margin, 0.05)
        self.assertEqual(
            policy.agent.cfg.message_recovery_selection_temperature, 0.1
        )
        self.assertTrue(policy.agent.message_recovery.damage_aware)

    def test_damage_aware_recovery_requires_recovery_module(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires message recovery"):
            VITAAgent(
                VITAAgentConfig(
                    obs_dim=6,
                    state_dim=8,
                    action_dim=4,
                    hidden_dim=16,
                    latent_dim=16,
                    enable_message_recovery=False,
                    enable_damage_aware_recovery=True,
                )
            )


if __name__ == "__main__":
    unittest.main()
