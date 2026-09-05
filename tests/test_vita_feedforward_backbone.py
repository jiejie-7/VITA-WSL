from pathlib import Path

import torch

from onpolicy.algorithms.r_mappo.algorithm.r_actor_critic import R_Critic
from onpolicy.algorithms.utils.act import ACTLayer
from onpolicy.algorithms.utils.mlp import MLPBase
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


def test_feedforward_encoder_uses_mappo_normalization_and_initialization() -> None:
    torch.manual_seed(0)
    encoder = FeatureEncoder(4, 8, recurrent=False)

    assert isinstance(encoder.mappo_base, MLPBase)
    assert isinstance(encoder.mappo_base.feature_norm, torch.nn.LayerNorm)
    linears = [encoder.mappo_base.mlp.fc1[0]]
    linears.extend(block[0] for block in encoder.mappo_base.mlp.fc2)
    assert len(linears) == 2
    for layer in linears:
        torch.testing.assert_close(layer.bias, torch.zeros_like(layer.bias))
    expected = torch.eye(4) * torch.nn.init.calculate_gain("relu") ** 2
    torch.testing.assert_close(
        linears[0].weight.T @ linears[0].weight, expected, atol=1e-5, rtol=1e-5
    )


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
    assert agent.critic_encoder is None
    assert not agent.comm_encoder.recurrent
    assert isinstance(agent.actor_encoder.mappo_base, MLPBase)
    assert isinstance(agent.action_layer, ACTLayer)
    assert isinstance(agent.mappo_critic, R_Critic)
    assert isinstance(agent.critic_mlp, torch.nn.Identity)
    assert isinstance(agent.comm_feat_norm, torch.nn.LayerNorm)
    expected = torch.eye(3) * 0.01**2
    torch.testing.assert_close(
        agent.policy_head.weight @ agent.policy_head.weight.T,
        expected,
        atol=1e-6,
        rtol=1e-5,
    )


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
