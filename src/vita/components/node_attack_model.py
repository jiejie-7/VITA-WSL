from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from robust_comm_attack import legacy_cyclic_relative_delta

from .shared_message_attack import (
    REALISTIC_HETEROGENEOUS_PROTOCOL_V1,
    SHARED_ATTACK_PROTOCOL_V1,
    SHARED_ATTACK_PROTOCOL_V2,
    SHARED_RELATIVE_RANDOM_PROTOCOL_V1,
    apply_norm_bounded_attack,
    apply_norm_preserving_attack,
    apply_relative_norm_preserving_attack,
    validate_shared_attack_config,
)


class NodeAttackModel(nn.Module):
    """Apply a bounded corruption to externally selected sender nodes.

    Node selection is intentionally owned by the runner so the same sender is
    compromised on every outgoing edge and the sampled mask can be replayed by
    PPO. This module only applies the corruption operator.
    """

    def __init__(
        self,
        *,
        enable: bool = False,
        attack_budget: float = 0.0,
        perturb_scale: float = 0.25,
        joint_attack_protocol: str = "legacy",
        shared_attack_operator: str = "norm_bounded_random",
        shared_attack_epsilon: float = 0.25,
    ) -> None:
        super().__init__()
        self.enable = bool(enable)
        self.attack_budget = float(max(0.0, min(1.0, attack_budget)))
        self.perturb_scale = float(max(0.0, perturb_scale))

        self.joint_attack_protocol, self.shared_attack_operator = validate_shared_attack_config(
            joint_attack_protocol, shared_attack_operator
        )
        self.shared_attack_epsilon = float(max(0.0, shared_attack_epsilon))
    @staticmethod

    def _bounded_direction(feat: torch.Tensor) -> torch.Tensor:
        """Return a deterministic direction that changes feature semantics.

        Purely scaling ``feat`` is mostly cancelled by downstream LayerNorm.
        Moving toward a cyclic permutation changes direction while keeping the
        perturbation norm explicitly bounded.
        """
        raw = torch.roll(feat, shifts=1, dims=-1) - feat
        raw_norm = raw.norm(p=2, dim=-1, keepdim=True)

        basis = torch.ones_like(feat)
        basis[..., 1::2] = -1.0
        basis = basis - (basis * feat).sum(dim=-1, keepdim=True) * feat / feat.pow(2).sum(
            dim=-1, keepdim=True
        ).clamp_min(1e-6)
        fallback = basis / basis.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-6)
        return torch.where(raw_norm > 1e-6, raw / raw_norm.clamp_min(1e-6), fallback)

    def forward(
        self,
        sender_feat: torch.Tensor,
        sender_mask: torch.Tensor,
        attack_mask: torch.Tensor | None = None,
        *,
        training: bool = False,
        perturb_direction: torch.Tensor | None = None,
        relative_epsilon: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        zero_score = torch.zeros(
            sender_feat.size(0),
            sender_feat.size(1),
            1,
            device=sender_feat.device,
            dtype=sender_feat.dtype,
        )
        if (not self.enable) or attack_mask is None or sender_feat.size(1) == 0:
            return {
                "attack_score": zero_score,
                "attack_mask": zero_score,
                "delta_feat": torch.zeros_like(sender_feat),
                "attacked_feat": sender_feat,
            }

        del training
        attack_mask = torch.nan_to_num(attack_mask.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        attack_mask = attack_mask * sender_mask
        if self.joint_attack_protocol == REALISTIC_HETEROGENEOUS_PROTOCOL_V1:
            if perturb_direction is None:
                raise ValueError(
                    "realistic heterogeneous node attacks require an external random direction"
                )
            if perturb_direction.shape != sender_feat.shape:
                raise ValueError(
                    f"Attack direction shape {tuple(perturb_direction.shape)} does not match "
                    f"sender features {tuple(sender_feat.shape)}"
                )
            clean_direction = torch.nan_to_num(
                perturb_direction, nan=0.0, posinf=0.0, neginf=0.0
            )
            permutation = clean_direction.argsort(dim=-1)
            permuted_feat = torch.gather(sender_feat, dim=-1, index=permutation)
            raw_delta = permuted_feat - sender_feat
            raw_norm = raw_delta.norm(p=2, dim=-1, keepdim=True)
            fallback = self._bounded_direction(sender_feat)
            direction = torch.where(
                raw_norm > 1e-6,
                raw_delta / raw_norm.clamp_min(1e-6),
                fallback,
            )
            feat_norm = sender_feat.detach().norm(
                p=2, dim=-1, keepdim=True
            ).clamp_min(1e-3)
            delta_feat = (
                self.perturb_scale * feat_norm * direction * attack_mask
            )
            attacked_feat = sender_feat + delta_feat
        elif self.joint_attack_protocol in {
            SHARED_ATTACK_PROTOCOL_V1,
            SHARED_ATTACK_PROTOCOL_V2,
            SHARED_RELATIVE_RANDOM_PROTOCOL_V1,
        }:
            if perturb_direction is None:
                raise ValueError(
                    "shared node attacks require an external perturb_direction"
                )
            if self.joint_attack_protocol == SHARED_ATTACK_PROTOCOL_V2:
                attack_fn = apply_norm_preserving_attack
            elif self.joint_attack_protocol == SHARED_RELATIVE_RANDOM_PROTOCOL_V1:
                attack_fn = apply_relative_norm_preserving_attack
            else:
                attack_fn = apply_norm_bounded_attack
            attacked_feat, delta_feat = attack_fn(
                sender_feat,
                attack_mask,
                perturb_direction,
                self.shared_attack_epsilon if relative_epsilon is None else relative_epsilon,
            )
        else:
            delta_feat = legacy_cyclic_relative_delta(
                sender_feat,
                attack_mask,
                self.perturb_scale,
            )
            attacked_feat = sender_feat + delta_feat
        attacked_feat = attacked_feat * sender_mask + sender_feat * (1.0 - sender_mask)
        return {
            "attack_score": attack_mask,
            "attack_mask": attack_mask,
            "delta_feat": delta_feat,
            "attacked_feat": attacked_feat,
        }
