from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml

from robust_comm_attack import (
    EpisodeAttackMixConfig,
    JointAttackConfig,
    JointMessageAttackSampler,
    sample_budgeted_mask,
    sample_disjoint_budgeted_masks,
    sample_episode_attack_scales,
    sample_episode_attack_profiles,
    apply_relative_norm_preserving_attack,
)
from src.algorithms.onpolicy_baseline import build_onpolicy_smac_args


ROOT = Path(__file__).resolve().parents[1]
MIXED_6H_CONFIG = (
    ROOT
    / "configs/smac/6h_vs_8z/joint_node_link"
    / "vita_6h_vs_8z_joint_node_link_recovery_v3_mixed_ff_comm9_n5.yaml"
)


def _full_adjacency(batch_size: int, n_agents: int) -> np.ndarray:
    adjacency = np.ones((batch_size, n_agents, n_agents), dtype=bool)
    diagonal = np.arange(n_agents)
    adjacency[:, diagonal, diagonal] = False
    return adjacency


def _arg_value(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def test_episode_mix_has_expected_clean_fraction_and_scale_range():
    rng = np.random.RandomState(73)
    config = EpisodeAttackMixConfig(
        mode="mixed",
        clean_episode_prob=0.2,
        scale_min=0.5,
        scale_max=1.5,
    )

    scales = sample_episode_attack_scales(rng, 100_000, config)
    attacked = scales > 0.0

    assert abs(float(np.mean(~attacked)) - 0.2) < 0.01
    assert float(scales[attacked].min()) >= 0.5
    assert float(scales[attacked].max()) <= 1.5


def test_fixed_mode_remains_exactly_one():
    config = EpisodeAttackMixConfig(
        mode="fixed",
        clean_episode_prob=1.0,
        scale_min=0.0,
        scale_max=0.0,
    )
    scales = sample_episode_attack_scales(np.random.RandomState(5), 8, config)
    assert np.array_equal(scales, np.ones(8, dtype=np.float32))


def test_adaptive_mix_has_clean_random_and_adaptive_episodes():
    config = EpisodeAttackMixConfig(
        mode="mixed_adaptive", clean_episode_prob=0.2,
        scale_min=0.5, scale_max=1.5,
        adaptive_fraction=0.5, relative_epsilon_min=0.4,
        relative_epsilon_max=0.8,
    )
    profiles = sample_episode_attack_profiles(
        np.random.RandomState(19), 100_000, config, default_epsilon=0.8,
    )
    clean = profiles["scale"] == 0
    adaptive = profiles["adaptive"].astype(bool)
    random_attacked = ~clean & ~adaptive
    assert abs(float(clean.mean()) - 0.2) < 0.01
    assert abs(float(adaptive.mean()) - 0.4) < 0.01
    assert abs(float(random_attacked.mean()) - 0.4) < 0.01
    assert np.all(profiles["relative_epsilon"][clean] == 0)
    assert np.all(profiles["relative_epsilon"][~clean] >= 0.4)
    assert np.all(profiles["relative_epsilon"][~clean] <= 0.8)


def test_relative_attack_accepts_per_environment_radius():
    torch.manual_seed(13)
    messages = torch.randn(3, 4, 8)
    radii = torch.tensor([[0.0], [0.4], [0.8]])
    attacked, delta = apply_relative_norm_preserving_attack(
        messages, torch.ones(3, 4, 1), torch.randn_like(messages), radii,
    )
    relative_distance = delta.norm(dim=-1) / messages.norm(dim=-1)
    assert torch.allclose(relative_distance, radii, atol=1e-5)
    assert torch.allclose(attacked.norm(dim=-1), messages.norm(dim=-1), atol=1e-5)


def test_vector_budget_supports_clean_and_per_environment_loads():
    valid = np.ones((3, 10), dtype=bool)
    mask = sample_budgeted_mask(
        np.random.RandomState(11),
        valid,
        np.asarray([0.0, 0.2, 0.5], dtype=np.float32),
    )
    assert np.array_equal(mask.sum(axis=1), np.asarray([0, 2, 5]))


def test_disjoint_link_budgets_are_marginal_to_original_valid_edges():
    batch_size = 50_000
    valid = np.ones((batch_size, 10), dtype=bool)
    scales = sample_episode_attack_scales(
        np.random.RandomState(29),
        batch_size,
        EpisodeAttackMixConfig(
            mode="mixed",
            clean_episode_prob=0.2,
            scale_min=0.5,
            scale_max=1.5,
        ),
    )
    drop, perturb = sample_disjoint_budgeted_masks(
        np.random.RandomState(31),
        valid,
        (0.15 * scales, 0.15 * scales),
    )

    expected = 0.15 * float(scales.mean())
    assert abs(float(drop.mean()) - expected) < 0.002
    assert abs(float(perturb.mean()) - expected) < 0.002
    assert not np.any(drop & perturb)


def test_disjoint_link_budgets_reject_overallocation():
    try:
        sample_disjoint_budgeted_masks(
            np.random.RandomState(37),
            np.ones((2, 5), dtype=bool),
            (0.7, 0.4),
        )
    except ValueError:
        return
    raise AssertionError("overallocated disjoint budgets must be rejected")


def test_joint_sampler_applies_episode_scale_to_node_and_link_budgets():
    sampler = JointMessageAttackSampler(
        n_agents=10,
        seed=17,
        config=JointAttackConfig(
            node_budget=0.2,
            edge_drop_budget=0.1,
            edge_perturb_budget=0.1,
        ),
    )
    scales = np.asarray([0.0, 0.5, 1.5], dtype=np.float32)

    node = sampler.sample_node_mask(3, attack_scale=scales)[..., 0]
    edge = sampler.sample_edge_context(
        _full_adjacency(3, 10),
        attack_scale=scales,
    )
    drop = edge["edge_drop_mask"][..., 0]
    perturb = edge["edge_perturb_mask"][..., 0]

    assert np.array_equal(node.sum(axis=1), np.asarray([0, 1, 3]))
    assert drop[0].sum() == 0
    assert perturb[0].sum() == 0
    assert drop[1].sum() in {4, 5}
    assert drop[2].sum() in {13, 14}
    assert not np.any(drop.astype(bool) & perturb.astype(bool))


def test_mixed_6h_config_maps_to_runner_arguments():
    with MIXED_6H_CONFIG.open() as handle:
        config = yaml.safe_load(handle)
    argv = build_onpolicy_smac_args(config, config_path=MIXED_6H_CONFIG)

    assert _arg_value(argv, "--vita_attack_training_mode") == "mixed"
    assert float(_arg_value(argv, "--vita_attack_clean_episode_prob")) == 0.2
    assert float(_arg_value(argv, "--vita_attack_scale_min")) == 0.5
    assert float(_arg_value(argv, "--vita_attack_scale_max")) == 1.5
    assert float(_arg_value(argv, "--vita_node_attack_budget")) == 0.3
    assert float(_arg_value(argv, "--vita_edge_attack_drop_budget")) == 0.15
    assert float(_arg_value(argv, "--vita_edge_attack_perturb_budget")) == 0.15
