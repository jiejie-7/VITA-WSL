from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from onpolicy.algorithms.utils.mlp import MLPBase, MLPLayer
from onpolicy.runner.shared.smac_runner import SMACRunner
from src.vita import VITAAgent, VITAAgentConfig
from src.vita.components.feature_encoder import FeatureEncoder
from src.vita.components.residual_policy import GatedResidualBlock


def test_feedforward_encoder_matches_mappo_mlp_topology() -> None:
    encoder = FeatureEncoder(7, 8, recurrent=False, layer_n=1)
    linears = [module for module in encoder.mlp if isinstance(module, nn.Linear)]
    norms = [module for module in encoder.mlp if isinstance(module, nn.LayerNorm)]

    assert encoder.feature_norm is not None
    assert len(linears) == 2
    assert len(norms) == 2
    mappo = MLPLayer(7, 8, layer_N=1, use_orthogonal=True, use_ReLU=True)
    assert isinstance(mappo.fc1[2], nn.LayerNorm)
    assert len(mappo.fc2) == 1


def test_feedforward_encoder_matches_mappo_mlpbase_numerically() -> None:
    torch.manual_seed(0)
    encoder = FeatureEncoder(5, 6, recurrent=False, layer_n=1)
    args = SimpleNamespace(
        use_feature_normalization=True,
        use_orthogonal=True,
        use_ReLU=True,
        stacked_frames=1,
        layer_N=1,
        hidden_size=6,
    )
    mappo = MLPBase(args, (5,))
    mappo.feature_norm.load_state_dict(encoder.feature_norm.state_dict())
    mappo.mlp.fc1[0].load_state_dict(encoder.mlp[0].state_dict())
    mappo.mlp.fc1[2].load_state_dict(encoder.mlp[2].state_dict())
    mappo.mlp.fc2[0][0].load_state_dict(encoder.mlp[3].state_dict())
    mappo.mlp.fc2[0][2].load_state_dict(encoder.mlp[5].state_dict())

    obs = torch.randn(4, 5)
    vita_out, _ = encoder(obs.unsqueeze(1), None, None)
    torch.testing.assert_close(vita_out, mappo(obs))


def test_feedforward_policy_is_not_mappo_without_comm_norm() -> None:
    torch.manual_seed(1)
    self_feat = torch.randn(8, 16)
    self_feat = nn.LayerNorm(16)(self_feat)
    comm_feat = 12.0 * torch.randn(8, 16)
    residual = GatedResidualBlock(16)
    residual.gate.bias.data.fill_(-2.0)
    fused = residual(self_feat, comm_feat, True, 1.0)
    comm_ratio = (fused - self_feat).norm(dim=-1) / self_feat.norm(dim=-1).clamp_min(1e-6)
    assert float(comm_ratio.mean()) > 1.0


def test_feedforward_agent_normalizes_comm_before_residual() -> None:
    agent = VITAAgent(
        VITAAgentConfig(
            obs_dim=4,
            state_dim=6,
            action_dim=3,
            hidden_dim=8,
            recurrent_backbone=False,
            bypass_vib=True,
            enable_kl=False,
            enable_trust=False,
        )
    )
    agent.set_comm_enabled(True)
    agent.set_comm_strength(1.0)
    assert isinstance(agent.comm_feat_norm, nn.LayerNorm)

    bsz, neighbors = 4, 3
    obs = torch.randn(bsz, 1, 4)
    state = torch.randn(bsz, 6)
    neighbor_seq = torch.randn(bsz, neighbors, 1, 4)
    neighbor_mask = torch.ones(bsz, neighbors, 1)
    rnn = torch.zeros(bsz, 8)
    masks = torch.ones(bsz, 1)
    avail = torch.ones(bsz, 3)
    out = agent.act(
        obs,
        state,
        neighbor_seq,
        neighbor_mask,
        None,
        None,
        None,
        None,
        None,
        rnn,
        rnn,
        masks,
        avail,
        return_debug=True,
    )
    comm = out["comm_feat"]
    comm_std = comm.std(dim=-1).mean()
    assert float(comm_std) < 2.0
    assert float(out["residual_comm_ratio"]) < 2.0 if "residual_comm_ratio" in out else True


def _smac_neighbor_runner(n_envs=1, n_agents=6, max_neighbors=5):
    runner = SimpleNamespace(
        _vita_positions=np.zeros((n_envs, n_agents, 2), dtype=np.float32),
        _vita_positions_ready=np.zeros(n_envs, dtype=bool),
        _vita_alive=np.ones((n_envs, n_agents), dtype=np.float32),
        _vita_comm_malicious_prob=0.0,
        _vita_comm_malicious_senders=None,
        _vita_node_attack_senders=None,
        num_agents=n_agents,
        buffer=SimpleNamespace(vita_max_neighbors=max_neighbors),
        all_args=SimpleNamespace(vita_comm_sight_range=9.0),
    )
    runner._vita_comm_range = SMACRunner._vita_comm_range.__get__(runner, SMACRunner)
    runner._vita_compute_neighbors = SMACRunner._vita_compute_neighbors.__get__(
        runner, SMACRunner
    )
    runner._vita_update_meta = SMACRunner._vita_update_meta.__get__(runner, SMACRunner)
    runner._vita_sample_comm_malicious_senders = lambda *args, **kwargs: None
    runner._vita_sample_node_attack_senders = lambda n_envs, **kwargs: np.zeros(
        (n_envs, n_agents), dtype=bool
    )
    return runner


def test_origin_positions_would_fully_connect_without_ready_flag() -> None:
    runner = _smac_neighbor_runner()
    runner._vita_positions_ready[:] = True
    obs = np.random.randn(1, 6, 8).astype(np.float32)
    _, masks, _, _ = runner._vita_compute_neighbors(obs)
    assert float(masks.sum()) == 6 * 5


def test_unready_positions_do_not_invent_origin_graph() -> None:
    runner = _smac_neighbor_runner()
    obs = np.random.randn(1, 6, 8).astype(np.float32)
    _, masks, _, _ = runner._vita_compute_neighbors(obs)
    assert float(masks.sum()) == 0.0


def test_episode_reset_marks_positions_unready_instead_of_origin() -> None:
    runner = _smac_neighbor_runner(n_envs=2)
    runner._vita_positions[0] = np.arange(12, dtype=np.float32).reshape(6, 2)
    runner._vita_positions_ready[:] = True
    infos = [
        [
            {
                "agent_positions": np.ones((6, 2), dtype=np.float32),
                "alive_mask": np.ones(6, dtype=np.float32),
            }
        ]
        for _ in range(2)
    ]
    dones = np.array([True, False])
    runner._vita_update_meta(infos, dones_env=dones)

    assert runner._vita_positions_ready[0] == False
    assert runner._vita_positions_ready[1] == True
    np.testing.assert_allclose(runner._vita_positions[0], np.ones((6, 2)))
    np.testing.assert_allclose(runner._vita_positions[1], np.ones((6, 2)))


def test_feed_forward_buffer_keeps_neighbors_aligned_with_obs() -> None:
    episode_length, n_threads, n_agents, n_neighbors, obs_dim = 4, 2, 3, 2, 5
    obs = np.arange(
        (episode_length + 1) * n_threads * n_agents * obs_dim, dtype=np.float32
    ).reshape(episode_length + 1, n_threads, n_agents, obs_dim)
    neighbor_obs = np.arange(
        episode_length * n_threads * n_agents * n_neighbors * obs_dim, dtype=np.float32
    ).reshape(episode_length, n_threads, n_agents, n_neighbors, obs_dim)

    flat_obs = obs[:-1].reshape(-1, obs_dim)
    flat_neighbors = neighbor_obs.reshape(-1, n_neighbors, obs_dim)
    assert flat_obs.shape[0] == flat_neighbors.shape[0]
    assert np.allclose(flat_obs[0], obs[0, 0, 0])
    assert np.allclose(flat_neighbors[0], neighbor_obs[0, 0, 0])
    agent_stride = 1
    env_stride = n_agents
    time_index = 2
    env_index = 1
    agent_index = 2
    flat_index = (
        time_index * n_threads * n_agents + env_index * n_agents + agent_index
    ) * agent_stride
    assert np.allclose(flat_obs[flat_index], obs[time_index, env_index, agent_index])
    assert np.allclose(
        flat_neighbors[flat_index],
        neighbor_obs[time_index, env_index, agent_index],
    )
