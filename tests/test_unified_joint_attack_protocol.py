from __future__ import annotations

import numpy as np
import torch

from robust_comm_attack import (
    JointAttackConfig,
    JointMessageAttackSampler,
    apply_legacy_joint_effects,
    build_direction_bank,
)


def _full_adjacency(batch_size: int, n_agents: int) -> np.ndarray:
    adjacency = np.ones((batch_size, n_agents, n_agents), dtype=bool)
    diagonal = np.arange(n_agents)
    adjacency[:, diagonal, diagonal] = False
    return adjacency


def test_sampler_uses_expected_budget_and_disjoint_edge_attacks():
    batch_size, n_agents = 6, 10
    config = JointAttackConfig(
        node_budget=0.2,
        edge_drop_budget=0.1,
        edge_perturb_budget=0.1,
    )
    sampler = JointMessageAttackSampler(
        n_agents=n_agents,
        seed=17,
        config=config,
    )

    node = sampler.sample_node_mask(batch_size)[..., 0]
    edge = sampler.sample_edge_context(_full_adjacency(batch_size, n_agents))
    drop = edge["edge_drop_mask"][..., 0].astype(bool)
    perturb = edge["edge_perturb_mask"][..., 0].astype(bool)

    assert np.all(node.sum(axis=1) == 2)
    assert np.all(drop.sum(axis=(1, 2)) == 9)
    assert np.all(np.isin(perturb.sum(axis=(1, 2)), [8, 9]))
    assert not np.any(drop & perturb)
    assert not np.any(np.diagonal(drop, axis1=1, axis2=2))
    assert not np.any(np.diagonal(perturb, axis1=1, axis2=2))


def test_sampler_exposes_read_only_budget_compatibility_properties():
    config = JointAttackConfig(
        node_budget=0.2,
        edge_drop_budget=0.1,
        edge_perturb_budget=0.15,
    )
    sampler = JointMessageAttackSampler(
        n_agents=5,
        seed=17,
        config=config,
    )

    assert sampler.node_budget == config.node_budget
    assert sampler.edge_drop_budget == config.edge_drop_budget
    assert sampler.edge_perturb_budget == config.edge_perturb_budget


def test_sampler_is_reproducible_for_train_and_eval_streams():
    config = JointAttackConfig()
    first = JointMessageAttackSampler(n_agents=10, seed=91, config=config)
    second = JointMessageAttackSampler(n_agents=10, seed=91, config=config)
    adjacency = _full_adjacency(4, 10)

    for test_mode in (False, True):
        assert np.array_equal(
            first.sample_node_mask(4, test_mode=test_mode),
            second.sample_node_mask(4, test_mode=test_mode),
        )
        first_edge = first.sample_edge_context(
            adjacency,
            test_mode=test_mode,
        )
        second_edge = second.sample_edge_context(
            adjacency,
            test_mode=test_mode,
        )
        for key in first_edge:
            assert np.array_equal(first_edge[key], second_edge[key])


def test_zero_attack_is_exactly_equivalent_to_clean_packet():
    torch.manual_seed(7)
    batch_size, n_agents, payload_dim = 3, 5, 13
    packet = torch.randn(batch_size, n_agents, payload_dim, requires_grad=True)
    adjacency = torch.as_tensor(_full_adjacency(batch_size, n_agents))
    node = torch.zeros(batch_size, n_agents, 1)
    edge = torch.zeros(batch_size, n_agents, n_agents, 1)
    seed = torch.arange(batch_size, dtype=torch.long)[:, None]
    bank = build_direction_bank(payload_dim, bank_size=128)

    effects = apply_legacy_joint_effects(
        packet,
        adjacency,
        node_attack_mask=node,
        edge_drop_mask=edge,
        edge_perturb_mask=edge,
        edge_perturb_seed=seed,
        direction_bank=bank,
        node_perturb_scale=0.2,
        edge_perturb_scale=0.2,
    )
    materialized = effects.materialize(packet, adjacency)

    expected = packet[:, None].expand(-1, n_agents, -1, -1)
    assert torch.equal(materialized, expected)
    assert torch.count_nonzero(effects.node_delta) == 0
    assert torch.count_nonzero(effects.edge_delta) == 0
    assert torch.equal(
        effects.available_mask[..., 0].bool(),
        adjacency.bool(),
    )

    materialized.sum().backward()
    assert packet.grad is not None
    assert torch.isfinite(packet.grad).all()


def test_node_and_edge_perturbations_have_relative_l2_strength():
    torch.manual_seed(13)
    batch_size, n_agents, payload_dim = 2, 4, 9
    packet = torch.randn(batch_size, n_agents, payload_dim, requires_grad=True)
    adjacency = torch.as_tensor(_full_adjacency(batch_size, n_agents))
    node = torch.zeros(batch_size, n_agents, 1)
    node[:, 2] = 1.0
    drop = torch.zeros(batch_size, n_agents, n_agents, 1)
    drop[:, 0, 1] = 1.0
    perturb = torch.zeros_like(drop)
    perturb[:, 1, 2] = 1.0
    seed = torch.tensor([[11], [29]], dtype=torch.long)
    bank = build_direction_bank(payload_dim, bank_size=128)

    effects = apply_legacy_joint_effects(
        packet,
        adjacency,
        node_attack_mask=node,
        edge_drop_mask=drop,
        edge_perturb_mask=perturb,
        edge_perturb_seed=seed,
        direction_bank=bank,
        node_perturb_scale=0.2,
        edge_perturb_scale=0.3,
    )

    node_ratio = (
        effects.node_delta[:, 2].norm(dim=-1)
        / packet[:, 2].detach().norm(dim=-1)
    )
    assert torch.allclose(node_ratio, torch.full_like(node_ratio, 0.2))

    attacked_base = packet[:, 2] + effects.node_delta[:, 2]
    edge_ratio = (
        effects.edge_delta[:, 1, 2].norm(dim=-1)
        / attacked_base.detach().norm(dim=-1)
    )
    assert torch.allclose(edge_ratio, torch.full_like(edge_ratio, 0.3))
    assert not effects.available_mask[:, 0, 1].any()

    materialized = effects.materialize(packet, adjacency)
    assert torch.equal(materialized[:, 2, 2], packet[:, 2])
    assert torch.allclose(
        materialized[:, 3, 2],
        packet[:, 2] + effects.node_delta[:, 2],
    )

    materialized.square().mean().backward()
    assert packet.grad is not None
    assert torch.isfinite(packet.grad).all()


def test_invalid_edges_never_receive_attack_effects():
    torch.manual_seed(23)
    packet = torch.randn(1, 4, 7)
    adjacency = torch.zeros(1, 4, 4)
    adjacency[:, 0, 1] = 1.0
    node = torch.ones(1, 4, 1)
    edge = torch.ones(1, 4, 4, 1)
    bank = build_direction_bank(7, bank_size=32)

    effects = apply_legacy_joint_effects(
        packet,
        adjacency,
        node_attack_mask=node,
        edge_drop_mask=edge,
        edge_perturb_mask=edge,
        edge_perturb_seed=torch.tensor([[3]]),
        direction_bank=bank,
        node_perturb_scale=0.2,
        edge_perturb_scale=0.2,
    )

    assert effects.edge_drop_mask.sum().item() == 1
    assert effects.edge_perturb_mask.sum().item() == 0
    assert effects.edge_delta.count_nonzero().item() == 0
    assert not effects.available_mask.any()
