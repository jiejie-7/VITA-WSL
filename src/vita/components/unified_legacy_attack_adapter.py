from __future__ import annotations

import torch
import torch.nn as nn

from robust_comm_attack import apply_legacy_joint_effects, build_direction_bank


class UnifiedLegacyAttackAdapter(nn.Module):
    """Map VITA neighbor slots to the shared packet-level attack protocol."""

    def __init__(
        self,
        payload_dim: int,
        *,
        node_perturb_scale: float,
        edge_perturb_scale: float,
    ) -> None:
        super().__init__()
        self.node_perturb_scale = float(node_perturb_scale)
        self.edge_perturb_scale = float(edge_perturb_scale)
        self.register_buffer(
            "direction_bank",
            build_direction_bank(int(payload_dim)),
            persistent=False,
        )

    def forward(
        self,
        clean_messages: torch.Tensor,
        sender_mask: torch.Tensor,
        *,
        node_attack_mask: torch.Tensor,
        edge_drop_mask: torch.Tensor,
        edge_perturb_mask: torch.Tensor,
        edge_perturb_direction: torch.Tensor,
    ):
        if clean_messages.ndim != 3:
            raise ValueError("clean_messages must have shape [B, slots, D]")
        batch_size = clean_messages.size(0)
        valid = torch.nan_to_num(
            sender_mask.float(),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)
        node_mask = torch.nan_to_num(
            node_attack_mask.float(),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0) * valid
        adjacency = valid.squeeze(-1)[:, None, :]

        effects = apply_legacy_joint_effects(
            clean_messages,
            adjacency,
            node_attack_mask=node_mask,
            edge_drop_mask=edge_drop_mask[:, None],
            edge_perturb_mask=edge_perturb_mask[:, None],
            edge_perturb_seed=torch.zeros(
                batch_size,
                1,
                device=clean_messages.device,
                dtype=torch.long,
            ),
            direction_bank=self.direction_bank,
            node_perturb_scale=self.node_perturb_scale,
            edge_perturb_scale=self.edge_perturb_scale,
            edge_perturb_direction=edge_perturb_direction[:, None],
        )
        attacked = effects.materialize(clean_messages, adjacency).squeeze(1)
        available = effects.available_mask.squeeze(1)
        attacked = attacked * available

        return {
            "attacked_messages": attacked,
            "attacked_mask": available,
            "node_attack_mask": effects.node_attack_mask,
            "edge_drop_mask": effects.edge_drop_mask.squeeze(1),
            "edge_perturb_mask": effects.edge_perturb_mask.squeeze(1),
            "node_delta": effects.node_delta,
            "edge_delta": effects.edge_delta.squeeze(1),
        }
