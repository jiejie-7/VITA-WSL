from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from robust_comm_attack import relative_direction_delta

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


class EdgeAttackModel(nn.Module):
    """Apply externally sampled drop/stale/content attacks to communication edges."""

    def __init__(
        self,
        *,
        enable: bool = False,
        drop_budget: float = 0.0,
        stale_budget: float = 0.0,
        perturb_budget: float = 0.0,
        perturb_scale: float = 0.25,
        relative_perturb: bool = False,
        joint_attack_protocol: str = "legacy",
        shared_attack_operator: str = "norm_bounded_random",
        shared_attack_epsilon: float = 0.25,
    ) -> None:
        super().__init__()
        self.enable = bool(enable)
        self.drop_budget = float(max(0.0, min(1.0, drop_budget)))
        self.stale_budget = float(max(0.0, min(1.0, stale_budget)))
        self.perturb_budget = float(max(0.0, min(1.0, perturb_budget)))
        self.perturb_scale = float(max(0.0, perturb_scale))
        self.relative_perturb = bool(relative_perturb)

        self.joint_attack_protocol, self.shared_attack_operator = validate_shared_attack_config(
            joint_attack_protocol, shared_attack_operator
        )
        self.shared_attack_epsilon = float(max(0.0, shared_attack_epsilon))
    @staticmethod
    def _bounded_delta(messages: torch.Tensor, scale: float) -> torch.Tensor:
        raw = torch.roll(messages, shifts=1, dims=-1) - messages
        direction = raw / raw.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-6)
        msg_norm = messages.detach().norm(p=2, dim=-1, keepdim=True).clamp_min(1e-3)
        return float(scale) * msg_norm * direction

    @staticmethod
    def _clean_mask(mask: torch.Tensor | None, ref: torch.Tensor) -> torch.Tensor:
        if mask is None:
            return torch.zeros_like(ref)
        return torch.nan_to_num(mask.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)

    def forward(
        self,
        sender_messages: torch.Tensor,
        stale_messages: torch.Tensor,
        receiver_context: torch.Tensor,
        recv_mask: torch.Tensor,
        *,
        node_attack_mask: torch.Tensor | None = None,
        drop_mask: torch.Tensor | None = None,
        stale_mask: torch.Tensor | None = None,
        perturb_mask: torch.Tensor | None = None,
        perturb_delta: torch.Tensor | None = None,
        relative_epsilon: torch.Tensor | None = None,
        training: bool = False,
    ) -> Dict[str, torch.Tensor]:
        del receiver_context, node_attack_mask, training
        zero_edge = torch.zeros(
            sender_messages.size(0),
            sender_messages.size(1),
            1,
            device=sender_messages.device,
            dtype=sender_messages.dtype,
        )
        if sender_messages.size(1) == 0:
            return {
                "attack_score": zero_edge,
                "drop_mask": zero_edge,
                "stale_mask": zero_edge,
                "perturb_mask": zero_edge,
                "attack_mask": zero_edge,
                "delta_msg": torch.zeros_like(sender_messages),
                "attacked_messages": sender_messages,
                "attacked_mask": recv_mask,
            }

        valid = torch.nan_to_num(recv_mask.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        drop_mask = self._clean_mask(drop_mask, zero_edge) * valid
        stale_mask = self._clean_mask(stale_mask, zero_edge) * valid * (1.0 - drop_mask)
        perturb_mask = self._clean_mask(perturb_mask, zero_edge) * valid * (1.0 - drop_mask) * (1.0 - stale_mask)

        if self.joint_attack_protocol in {
            SHARED_ATTACK_PROTOCOL_V1,
            SHARED_ATTACK_PROTOCOL_V2,
            SHARED_RELATIVE_RANDOM_PROTOCOL_V1,
        }:
            if perturb_delta is None:
                if bool((perturb_mask > 0.0).any()):
                    raise ValueError(
                        "shared edge attacks require an external perturb_direction"
                    )
                perturb_delta = torch.zeros_like(sender_messages)
            if self.joint_attack_protocol == SHARED_ATTACK_PROTOCOL_V2:
                attack_fn = apply_norm_preserving_attack
            elif self.joint_attack_protocol == SHARED_RELATIVE_RANDOM_PROTOCOL_V1:
                attack_fn = apply_relative_norm_preserving_attack
            else:
                attack_fn = apply_norm_bounded_attack
            attacked_content, delta_msg = attack_fn(
                sender_messages,
                perturb_mask,
                perturb_delta,
                self.shared_attack_epsilon if relative_epsilon is None else relative_epsilon,
            )
        elif self.joint_attack_protocol == REALISTIC_HETEROGENEOUS_PROTOCOL_V1:
            if perturb_delta is None:
                if bool((perturb_mask > 0.0).any()):
                    raise ValueError(
                        "realistic heterogeneous edge attacks require an external random direction"
                    )
                perturb_delta = torch.zeros_like(sender_messages)
            if perturb_delta.shape != sender_messages.shape:
                raise ValueError(
                    f"perturb_delta shape {tuple(perturb_delta.shape)} does not match messages "
                    f"{tuple(sender_messages.shape)}"
                )
            direction = torch.nan_to_num(
                perturb_delta, nan=0.0, posinf=0.0, neginf=0.0
            )
            direction = direction / direction.norm(
                p=2, dim=-1, keepdim=True
            ).clamp_min(1e-6)
            message_norm = sender_messages.detach().norm(
                p=2, dim=-1, keepdim=True
            ).clamp_min(1e-3)
            delta_msg = self.perturb_scale * message_norm * direction
            delta_msg = delta_msg * perturb_mask
            attacked_content = sender_messages + delta_msg
        else:
            if perturb_delta is None:
                delta_msg = self._bounded_delta(sender_messages, self.perturb_scale)
            else:
                if perturb_delta.shape != sender_messages.shape:
                    raise ValueError(
                        f"perturb_delta shape {tuple(perturb_delta.shape)} does not match messages "
                        f"{tuple(sender_messages.shape)}"
                    )
                delta_msg = torch.nan_to_num(perturb_delta, nan=0.0, posinf=0.0, neginf=0.0)
                if self.relative_perturb:
                    delta_msg = relative_direction_delta(
                        sender_messages,
                        torch.ones_like(perturb_mask),
                        delta_msg,
                        self.perturb_scale,
                    )
            delta_msg = delta_msg * perturb_mask
            attacked_content = sender_messages + delta_msg
        attacked_messages = attacked_content
        attacked_messages = attacked_messages * (1.0 - stale_mask) + stale_messages * stale_mask
        attacked_messages = attacked_messages * (1.0 - drop_mask)
        attacked_mask = recv_mask * (1.0 - drop_mask)
        any_attack = torch.maximum(drop_mask, torch.maximum(stale_mask, perturb_mask))
        return {
            "attack_score": any_attack,
            "drop_mask": drop_mask,
            "stale_mask": stale_mask,
            "perturb_mask": perturb_mask,
            "attack_mask": any_attack,
            "delta_msg": delta_msg,
            "attacked_messages": attacked_messages * attacked_mask,
            "attacked_mask": attacked_mask,
        }
