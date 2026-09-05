from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from gym.spaces import Discrete

from onpolicy.algorithms.r_mappo.algorithm.r_actor_critic import R_Actor, R_Critic
from onpolicy.algorithms.utils.mlp import MLPBase, MLPLayer
from onpolicy.runner.shared.smac_runner import SMACRunner
from onpolicy.utils.vita_buffer import SharedVITAReplayBuffer
from src.vita import VITAAgent, VITAAgentConfig
from src.vita.components.feature_encoder import FeatureEncoder
from src.vita.components.residual_policy import GatedResidualBlock


def _mappo_args(hidden_size: int) -> SimpleNamespace:
    return SimpleNamespace(
        hidden_size=hidden_size,
        gain=0.01,
        use_orthogonal=True,
        use_policy_active_masks=True,
        use_naive_recurrent_policy=False,
        use_recurrent_policy=False,
        recurrent_N=1,
        use_feature_normalization=True,
        use_ReLU=True,
        stacked_frames=1,
        layer_N=1,
        use_popart=False,
        algorithm_name="mappo",
    )


def _copy_encoder_to_mappo(encoder: FeatureEncoder, base: MLPBase) -> None:
    base.load_state_dict(encoder.mappo_base.state_dict())


def test_feedforward_encoder_matches_mappo_mlp_topology() -> None:
    encoder = FeatureEncoder(7, 8, recurrent=False, layer_n=1)
    assert isinstance(encoder.mappo_base, MLPBase)
    linears = [encoder.mappo_base.mlp.fc1[0], encoder.mappo_base.mlp.fc2[0][0]]
    norms = [encoder.mappo_base.mlp.fc1[2], encoder.mappo_base.mlp.fc2[0][2]]

    assert isinstance(encoder.mappo_base.feature_norm, nn.LayerNorm)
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
    mappo.load_state_dict(encoder.mappo_base.state_dict())

    obs = torch.randn(4, 5)
    vita_out, _ = encoder(obs.unsqueeze(1), None, None)
    torch.testing.assert_close(vita_out, mappo(obs))


def test_no_comm_vita_matches_mappo_actor_and_critic_numerically() -> None:
    torch.manual_seed(7)
    obs_dim, state_dim, hidden_dim, action_dim = 11, 17, 16, 6
    agent = VITAAgent(
        VITAAgentConfig(
            obs_dim=obs_dim,
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            recurrent_backbone=False,
            bypass_vib=True,
            enable_kl=False,
            enable_trust=False,
            enable_message_recovery=False,
            policy_gain=0.01,
        )
    )
    agent.set_comm_enabled(False)

    torch.manual_seed(7)
    args = _mappo_args(hidden_dim)
    actor = R_Actor(args, [obs_dim], Discrete(action_dim), torch.device("cpu"))
    critic = R_Critic(args, [state_dim], torch.device("cpu"))

    batch, neighbors = 13, 4
    obs = torch.randn(batch, obs_dim)
    state = torch.randn(batch, state_dim)
    rnn = torch.zeros(batch, 1, hidden_dim)
    masks = torch.ones(batch, 1)
    available_actions = torch.ones(batch, action_dim)
    available_actions[::3, -1] = 0.0
    neighbor_obs = torch.randn(batch, neighbors, 1, obs_dim)
    neighbor_masks = torch.ones(batch, neighbors, 1)

    with torch.no_grad():
        vita_out = agent.act(
            obs.unsqueeze(1),
            state,
            neighbor_obs,
            neighbor_masks,
            None,
            None,
            None,
            None,
            None,
            rnn[:, 0],
            rnn[:, 0],
            masks,
            available_actions,
            deterministic=True,
        )
        mappo_actions, mappo_log_probs, _ = actor(
            obs, rnn, masks, available_actions, deterministic=True
        )
        mappo_values, _ = critic(state, rnn, masks)

    torch.testing.assert_close(vita_out["actions"], mappo_actions)
    torch.testing.assert_close(vita_out["log_probs"], mappo_log_probs)
    torch.testing.assert_close(vita_out["values"], mappo_values)


def test_feedforward_agent_preserves_mappo_post_init_rng_state() -> None:
    seed = 19
    obs_dim, state_dim, hidden_dim, action_dim = 11, 17, 16, 6

    torch.manual_seed(seed)
    args = _mappo_args(hidden_dim)
    R_Actor(args, [obs_dim], Discrete(action_dim), torch.device("cpu"))
    R_Critic(args, [state_dim], torch.device("cpu"))
    expected_rng_state = torch.get_rng_state().clone()

    torch.manual_seed(seed)
    VITAAgent(
        VITAAgentConfig(
            obs_dim=obs_dim,
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            recurrent_backbone=False,
            bypass_vib=True,
            enable_kl=False,
            enable_trust=False,
            enable_message_recovery=False,
            policy_gain=0.01,
        ),
        action_space=Discrete(action_dim),
    )

    torch.testing.assert_close(torch.get_rng_state(), expected_rng_state)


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
    if "residual_comm_ratio" in out:
        assert float(out["residual_comm_ratio"]) < 2.0

    # A trained affine LayerNorm may have non-zero bias. Empty neighborhoods
    # must remain exactly zero after that normalization.
    with torch.no_grad():
        agent.comm_feat_norm.bias.fill_(0.25)
    empty_out = agent.act(
        obs,
        state,
        neighbor_seq,
        torch.zeros_like(neighbor_mask),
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
    torch.testing.assert_close(
        empty_out["comm_feat"],
        torch.zeros_like(empty_out["comm_feat"]),
    )


def test_no_comm_evaluate_actions_preserves_debug_contract() -> None:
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
            enable_message_recovery=False,
        )
    )
    agent.set_comm_enabled(False)

    bsz, neighbors = 4, 3
    out = agent.evaluate_actions(
        torch.randn(bsz, 1, 4),
        torch.randn(bsz, 6),
        torch.randn(bsz, neighbors, 1, 4),
        torch.ones(bsz, neighbors, 1),
        None,
        None,
        None,
        None,
        None,
        torch.zeros(bsz, 1, dtype=torch.long),
        torch.zeros(bsz, 8),
        torch.zeros(bsz, 8),
        torch.ones(bsz, 1),
        torch.ones(bsz, 3),
    )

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
        assert key in out
        assert float(out[key]) == 0.0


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


def test_feed_forward_buffer_generator_keeps_neighbors_aligned_with_obs() -> None:
    episode_length, n_threads, n_agents, n_neighbors, obs_dim = 4, 2, 3, 2, 5
    batch = episode_length * n_threads * n_agents
    buffer = SharedVITAReplayBuffer.__new__(SharedVITAReplayBuffer)
    buffer.rewards = np.zeros((episode_length, n_threads, n_agents, 1), dtype=np.float32)
    buffer.share_obs = np.zeros((episode_length + 1, n_threads, n_agents, 7), dtype=np.float32)
    buffer.obs = np.zeros((episode_length + 1, n_threads, n_agents, obs_dim), dtype=np.float32)
    tokens = np.arange(batch, dtype=np.float32).reshape(episode_length, n_threads, n_agents)
    buffer.obs[:-1, ..., 0] = tokens
    buffer.neighbor_obs = np.zeros((episode_length, n_threads, n_agents, n_neighbors, obs_dim), dtype=np.float32)
    buffer.neighbor_obs[..., 0, 0] = tokens + 1000.0
    buffer.neighbor_rnn_states = np.zeros((episode_length, n_threads, n_agents, n_neighbors, 1, 8), dtype=np.float32)
    buffer.neighbor_actions = np.zeros((episode_length, n_threads, n_agents, n_neighbors, 4), dtype=np.float32)
    edge_shape = (episode_length, n_threads, n_agents, n_neighbors, 1)
    buffer.neighbor_masks = np.ones(edge_shape, dtype=np.float32)
    buffer.neighbor_malicious = np.zeros(edge_shape, dtype=np.float32)
    buffer.neighbor_node_prior = np.zeros(edge_shape, dtype=np.float32)
    buffer.neighbor_channel_masks = np.ones(edge_shape, dtype=np.float32)
    buffer.neighbor_channel_noise = np.zeros((*edge_shape[:-1], 8), dtype=np.float32)
    buffer.neighbor_node_attack_direction = np.zeros((*edge_shape[:-1], 8), dtype=np.float32)
    buffer.online_context = np.zeros((*edge_shape[:-1], 11), dtype=np.float32)
    buffer.rnn_states = np.zeros((episode_length + 1, n_threads, n_agents, 1, 8), dtype=np.float32)
    buffer.rnn_states_critic = np.zeros_like(buffer.rnn_states)
    buffer.actions = np.zeros((episode_length, n_threads, n_agents, 1), dtype=np.float32)
    buffer.available_actions = np.ones((episode_length + 1, n_threads, n_agents, 4), dtype=np.float32)
    scalar_shape = (episode_length + 1, n_threads, n_agents, 1)
    buffer.value_preds = np.zeros(scalar_shape, dtype=np.float32)
    buffer.returns = np.zeros(scalar_shape, dtype=np.float32)
    buffer.masks = np.ones(scalar_shape, dtype=np.float32)
    buffer.active_masks = np.ones(scalar_shape, dtype=np.float32)
    buffer.action_log_probs = np.zeros((episode_length, n_threads, n_agents, 1), dtype=np.float32)
    buffer._include_neighbor_rnn_states = False

    advantages = np.zeros((episode_length, n_threads, n_agents, 1), dtype=np.float32)
    sample = next(buffer.feed_forward_generator(advantages, num_mini_batch=1))
    obs_batch, neighbor_obs_batch = sample[1], sample[2]
    assert obs_batch.shape[0] == batch
    np.testing.assert_allclose(neighbor_obs_batch[:, 0, 0], obs_batch[:, 0] + 1000.0)
