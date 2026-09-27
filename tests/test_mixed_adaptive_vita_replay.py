from pathlib import Path

import numpy as np
import torch
from gym.spaces import Box, Discrete

from onpolicy.algorithms.r_vita.algorithm.rVITAPolicy import R_VITAPolicy
from onpolicy.config import get_config
from onpolicy.scripts.train.train_smac import parse_args as parse_smac_args
from onpolicy.utils.vita_buffer import SharedVITAReplayBuffer
from src.algorithms.onpolicy_baseline import build_onpolicy_smac_args
from src.utils import load_config


def _policy_and_args():
    path = Path("configs/smac/MMM2/joint_node_link/vita_mmm2_damage_aware_recovery_10m.yaml")
    cfg = load_config(path)
    cfg["model"].update(
        hidden_dim=16, latent_dim=16, max_neighbors=2,
        attack_training_mode="mixed_adaptive", attack_adaptive_fraction=0.5,
        attack_epsilon_min=0.4, attack_epsilon_max=0.8,
        attack_pgd_steps=1, comm_dropout=0.0,
    )
    args = parse_smac_args(build_onpolicy_smac_args(cfg, config_path=path), get_config())
    args.num_agents = 3
    args.episode_length = 2
    args.n_rollout_threads = 1
    obs_space = Box(-1.0, 1.0, shape=(6,), dtype=np.float32)
    state_space = Box(-1.0, 1.0, shape=(8,), dtype=np.float32)
    act_space = Discrete(4)
    policy = R_VITAPolicy(args, obs_space, state_space, act_space, device=torch.device("cpu"))
    policy.agent.set_comm_enabled(True)
    policy.agent.set_comm_strength(1.0)
    return policy, args, obs_space, state_space, act_space


def test_mixed_adaptive_rollout_logprob_matches_replayed_directions():
    torch.manual_seed(47)
    rng = np.random.RandomState(47)
    policy, _, _, _, _ = _policy_and_args()
    batch, slots, hidden = 3, 2, 16
    obs = rng.randn(batch, 6).astype(np.float32)
    state = rng.randn(batch, 8).astype(np.float32)
    neighbor_obs = rng.randn(batch, slots, 6).astype(np.float32)
    masks = np.ones((batch, 1), dtype=np.float32)
    neighbor_masks = np.ones((batch, slots, 1), dtype=np.float32)
    malicious = np.zeros((batch, slots, 1), dtype=np.float32)
    malicious[0, 0] = 1.0
    malicious[2, 0] = 1.0
    node_direction = rng.randn(batch, slots, hidden).astype(np.float32)
    node_direction[2, 0] = node_direction[0, 0]
    edge_direction = np.zeros_like(node_direction)
    edge_direction[1, 0] = rng.randn(hidden).astype(np.float32)
    sender_ids = np.array([[1, 2], [0, 2], [1, 0]], dtype=np.int64)
    channel_masks = np.ones_like(neighbor_masks)
    epsilon = np.full((batch, 1), 0.6, dtype=np.float32)
    neighbor_actions = np.zeros((batch, slots, 4), dtype=np.float32)
    node_prior = np.zeros_like(neighbor_masks)
    rnn = np.zeros((batch, 1, hidden), dtype=np.float32)
    available_actions = np.ones((batch, 4), dtype=np.float32)
    policy.set_step_context(
        neighbor_obs, neighbor_masks,
        neighbor_actions=neighbor_actions,
        neighbor_malicious=malicious,
        neighbor_node_prior=node_prior,
        neighbor_channel_masks=channel_masks,
        neighbor_channel_noise=edge_direction,
        neighbor_node_attack_direction=node_direction,
        neighbor_sender_ids=sender_ids,
        attack_relative_epsilon=epsilon,
        attack_adaptive_mask=np.ones((batch, 1), dtype=np.float32),
    )
    with torch.no_grad():
        _, actions, rollout_log_probs, _, _ = policy.get_actions(
            state, obs, rnn, rnn, masks, available_actions,
        )
    optimized_node = policy._neighbor_node_attack_direction.copy()
    optimized_edge = policy._neighbor_channel_noise.copy()
    assert np.isfinite(optimized_node).all()
    assert np.isfinite(optimized_edge).all()
    assert not np.allclose(optimized_node, node_direction)
    replayed = policy.evaluate_actions_vita(
        state, obs, rnn, rnn, neighbor_obs, neighbor_actions,
        neighbor_masks, node_prior, channel_masks,
        optimized_node, optimized_edge, epsilon, malicious,
        None, actions, masks, available_actions, masks,
    )
    torch.testing.assert_close(replayed[1], rollout_log_probs, atol=1e-5, rtol=1e-5)


def test_vita_buffer_replays_episode_radius():
    _, args, obs_space, state_space, act_space = _policy_and_args()
    buffer = SharedVITAReplayBuffer(args, 3, obs_space, state_space, act_space)
    buffer.attack_relative_epsilon[0, :, :, 0] = 0.4
    buffer.attack_relative_epsilon[1, :, :, 0] = 0.8
    sample = next(buffer.recurrent_generator(
        np.zeros_like(buffer.rewards), num_mini_batch=1, data_chunk_length=1,
    ))
    assert len(sample) == 22
    assert set(np.unique(sample[9]).tolist()) == {0.4, 0.8} or np.all(
        (sample[9] >= 0.4 - 1e-6) & (sample[9] <= 0.8 + 1e-6)
    )


def test_skip_attack_diagnostics_preserves_rollout_actions():
    torch.manual_seed(61)
    rng = np.random.RandomState(61)
    policy, _, _, _, _ = _policy_and_args()
    policy.agent.eval()
    batch, slots, hidden = 3, 2, 16
    obs = rng.randn(batch, 6).astype(np.float32)
    state = rng.randn(batch, 8).astype(np.float32)
    neighbor_obs = rng.randn(batch, slots, 6).astype(np.float32)
    masks = np.ones((batch, 1), dtype=np.float32)
    neighbor_masks = np.ones((batch, slots, 1), dtype=np.float32)
    malicious = np.zeros((batch, slots, 1), dtype=np.float32)
    malicious[0, 0] = 1.0
    malicious[2, 0] = 1.0
    node_direction = rng.randn(batch, slots, hidden).astype(np.float32)
    edge_direction = np.zeros_like(node_direction)
    edge_direction[1, 0] = rng.randn(hidden).astype(np.float32)
    sender_ids = np.array([[1, 2], [0, 2], [1, 0]], dtype=np.int64)
    rnn = np.zeros((batch, 1, hidden), dtype=np.float32)
    actions_context = np.zeros((batch, slots, 4), dtype=np.float32)
    available_actions = np.ones((batch, 4), dtype=np.float32)
    original_attack = policy._decision_aware_attack_directions

    def rollout(collect_diagnostics):
        policy.set_step_context(
            neighbor_obs, neighbor_masks,
            neighbor_actions=actions_context,
            neighbor_malicious=malicious,
            neighbor_node_prior=np.zeros_like(neighbor_masks),
            neighbor_channel_masks=np.ones_like(neighbor_masks),
            neighbor_channel_noise=edge_direction,
            neighbor_node_attack_direction=node_direction,
            neighbor_sender_ids=sender_ids,
            attack_relative_epsilon=np.full((batch, 1), 0.6, dtype=np.float32),
            attack_adaptive_mask=np.ones((batch, 1), dtype=np.float32),
        )

        def attack_with_diagnostics(**kwargs):
            kwargs["collect_diagnostics"] = collect_diagnostics
            return original_attack(**kwargs)

        policy._decision_aware_attack_directions = attack_with_diagnostics
        torch.manual_seed(97)
        with torch.no_grad():
            _, actions, log_probs, _, _ = policy.get_actions(
                state, obs, rnn, rnn, masks, available_actions,
            )
        return (
            policy._neighbor_node_attack_direction.copy(),
            policy._neighbor_channel_noise.copy(),
            actions.clone(),
            log_probs.clone(),
        )

    with_diagnostics = rollout(True)
    without_diagnostics = rollout(False)
    for actual, expected in zip(without_diagnostics, with_diagnostics):
        if isinstance(actual, np.ndarray):
            np.testing.assert_array_equal(actual, expected)
        else:
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert policy.last_attack_debug == {}
