from pathlib import Path

import torch

from src.algorithms.onpolicy_baseline import build_onpolicy_smac_args
from src.vita import VITAAgent, VITAAgentConfig
from src.vita.components import FeatureEncoder


def test_feedforward_encoder_ignores_hidden_state() -> None:
    torch.manual_seed(0)
    encoder = FeatureEncoder(4, 8, recurrent=False)
    observations = torch.randn(3, 1, 4)
    hidden_a = torch.randn(1, 3, 8)
    hidden_b = torch.randn(1, 3, 8)

    output_a, next_a = encoder(observations, hidden_a)
    output_b, next_b = encoder(observations, hidden_b)

    torch.testing.assert_close(output_a, output_b)
    torch.testing.assert_close(next_a, torch.zeros_like(next_a))
    torch.testing.assert_close(next_b, torch.zeros_like(next_b))
    assert encoder.gru is None


def test_vita_agent_switches_all_feature_encoders() -> None:
    agent = VITAAgent(
        VITAAgentConfig(
            obs_dim=4,
            state_dim=6,
            action_dim=3,
            hidden_dim=8,
            recurrent_backbone=False,
        )
    )

    assert not agent.actor_encoder.recurrent
    assert not agent.critic_encoder.recurrent
    assert not agent.comm_encoder.recurrent


def test_yaml_model_flag_enables_feedforward_vita_argument() -> None:
    cfg = {
        "algorithm": "vita",
        "experiment_name": "vita_ff_test",
        "seed": 1,
        "cuda": False,
        "env": {
            "name": "smac",
            "map_name": "6h_vs_8z",
            "num_envs": 8,
        },
        "model": {
            "hidden_dim": 128,
            "recurrent_backbone": False,
        },
        "train": {
            "episode_length": 400,
            "updates": 1,
        },
        "onpolicy": {
            "algorithm_name": "rvita",
            "env_name": "StarCraft2",
        },
    }

    args = build_onpolicy_smac_args(cfg, config_path=Path("config.yaml"))

    assert "--vita_feed_forward_backbone" in args
    assert args[args.index("--algorithm_name") + 1] == "rvita"
