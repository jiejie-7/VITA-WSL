from __future__ import annotations

import torch

from vita.components.edge_attack_model import EdgeAttackModel
from vita.components.node_attack_model import NodeAttackModel
from vita.components.unified_legacy_attack_adapter import (
    UnifiedLegacyAttackAdapter,
)


def test_unified_vita_adapter_matches_canonical_legacy_models():
    torch.manual_seed(53)
    batch_size, slots, payload_dim = 4, 5, 128
    clean = torch.randn(batch_size, slots, payload_dim, requires_grad=True)
    sender_mask = torch.ones(batch_size, slots, 1)
    sender_mask[0, -2:] = 0.0
    sender_mask[1, -1:] = 0.0

    node_mask = torch.zeros(batch_size, slots, 1)
    node_mask[:, 1] = 1.0
    node_mask[0, -1] = 1.0
    drop = torch.zeros(batch_size, slots, 1)
    drop[:, 0] = 1.0
    perturb = torch.zeros(batch_size, slots, 1)
    perturb[:, 2] = 1.0
    perturb[0, -1] = 1.0
    direction = torch.randn(batch_size, slots, payload_dim)

    node_model = NodeAttackModel(
        enable=True,
        attack_budget=0.2,
        perturb_scale=0.2,
        joint_attack_protocol="legacy",
    )
    edge_model = EdgeAttackModel(
        enable=True,
        drop_budget=0.1,
        perturb_budget=0.1,
        perturb_scale=0.2,
        relative_perturb=True,
        joint_attack_protocol="legacy",
    )
    node_out = node_model(
        clean,
        sender_mask,
        attack_mask=node_mask,
    )
    edge_out = edge_model(
        node_out["attacked_feat"],
        torch.zeros_like(clean),
        torch.zeros(batch_size, payload_dim),
        sender_mask,
        drop_mask=drop,
        perturb_mask=perturb,
        perturb_delta=direction,
    )

    unified = UnifiedLegacyAttackAdapter(
        payload_dim,
        node_perturb_scale=0.2,
        edge_perturb_scale=0.2,
    )
    unified_out = unified(
        clean,
        sender_mask,
        node_attack_mask=node_mask,
        edge_drop_mask=drop,
        edge_perturb_mask=perturb,
        edge_perturb_direction=direction,
    )

    assert torch.equal(
        unified_out["attacked_messages"],
        edge_out["attacked_messages"],
    )
    assert torch.equal(unified_out["attacked_mask"], edge_out["attacked_mask"])
    assert torch.equal(unified_out["node_delta"], node_out["delta_feat"])
    assert torch.equal(unified_out["edge_delta"], edge_out["delta_msg"])
    assert torch.equal(unified_out["edge_drop_mask"], edge_out["drop_mask"])
    assert torch.equal(
        unified_out["edge_perturb_mask"],
        edge_out["perturb_mask"],
    )

    unified_out["attacked_messages"].square().mean().backward()
    assert clean.grad is not None
    assert torch.isfinite(clean.grad).all()


def test_unified_vita_adapter_supports_empty_neighbor_slots():
    adapter = UnifiedLegacyAttackAdapter(
        16,
        node_perturb_scale=0.2,
        edge_perturb_scale=0.2,
    )
    clean = torch.randn(2, 3, 16)
    mask = torch.zeros(2, 3, 1)
    output = adapter(
        clean,
        mask,
        node_attack_mask=mask,
        edge_drop_mask=mask,
        edge_perturb_mask=mask,
        edge_perturb_direction=torch.zeros_like(clean),
    )
    assert not output["attacked_mask"].any()
    assert output["attacked_messages"].count_nonzero().item() == 0
