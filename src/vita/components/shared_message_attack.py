from __future__ import annotations

import numpy as np
import torch


LEGACY_ATTACK_PROTOCOL = "legacy"
SHARED_ATTACK_PROTOCOL_V1 = "shared_operator_v1"
SHARED_ATTACK_PROTOCOL_V2 = "shared_operator_v2"
SHARED_RELATIVE_RANDOM_PROTOCOL_V1 = "shared_relative_random_v1"
REALISTIC_HETEROGENEOUS_PROTOCOL_V1 = "realistic_heterogeneous_v1"
DECISION_AWARE_L2_PGD = "decision_aware_l2_pgd"
# Keep the historical name as an alias for checkpoint/config compatibility.
SHARED_ATTACK_PROTOCOL = SHARED_ATTACK_PROTOCOL_V1
SUPPORTED_ATTACK_PROTOCOLS = {
    LEGACY_ATTACK_PROTOCOL,
    SHARED_ATTACK_PROTOCOL_V1,
    SHARED_ATTACK_PROTOCOL_V2,
    SHARED_RELATIVE_RANDOM_PROTOCOL_V1,
    REALISTIC_HETEROGENEOUS_PROTOCOL_V1,
}
SUPPORTED_SHARED_ATTACK_OPERATORS = {
    "norm_bounded_random",
    DECISION_AWARE_L2_PGD,
}


def validate_shared_attack_config(protocol: str, operator: str) -> tuple[str, str]:
    protocol = str(protocol).strip().lower()
    operator = str(operator).strip().lower()
    if protocol not in SUPPORTED_ATTACK_PROTOCOLS:
        raise ValueError(f"Unsupported joint attack protocol {protocol!r}")
    if operator not in SUPPORTED_SHARED_ATTACK_OPERATORS:
        raise ValueError(f"Unsupported shared attack operator {operator!r}")
    if operator == DECISION_AWARE_L2_PGD and protocol not in {
        SHARED_ATTACK_PROTOCOL_V2,
        SHARED_RELATIVE_RANDOM_PROTOCOL_V1,
    }:
        raise ValueError(
            "decision-aware L2 PGD requires shared_operator_v2 or "
            "shared_relative_random_v1"
        )
    return protocol, operator


def sample_unit_directions_numpy(
    rng: np.random.RandomState,
    shape: tuple[int, ...],
) -> np.ndarray:
    """Sample isotropic unit-L2 directions with the requested leading shape."""
    if not shape or int(shape[-1]) <= 0:
        raise ValueError(
            f"Attack direction shape must end in a positive feature dimension, got {shape}"
        )
    raw = rng.normal(size=shape).astype(np.float32)
    norm = np.linalg.norm(raw, axis=-1, keepdims=True)
    return raw / np.maximum(norm, 1e-6)


def apply_norm_bounded_attack(
    messages: torch.Tensor,
    attack_mask: torch.Tensor,
    direction: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply a fixed-L2-radius perturbation along a normalized direction."""
    if direction.shape != messages.shape:
        raise ValueError(
            f"Attack direction shape {tuple(direction.shape)} does not match messages "
            f"{tuple(messages.shape)}"
        )
    if attack_mask.shape != (*messages.shape[:-1], 1):
        raise ValueError(
            f"Attack mask shape {tuple(attack_mask.shape)} does not match messages "
            f"{tuple(messages.shape)}"
        )
    clean_direction = torch.nan_to_num(direction, nan=0.0, posinf=0.0, neginf=0.0)
    unit_direction = clean_direction / clean_direction.norm(
        p=2, dim=-1, keepdim=True
    ).clamp_min(1e-6)
    clean_mask = torch.nan_to_num(
        attack_mask.float(), nan=0.0, posinf=1.0, neginf=0.0
    ).clamp(0.0, 1.0)
    delta = float(max(0.0, epsilon)) * unit_direction * clean_mask
    return messages + delta, delta


def apply_norm_preserving_attack(
    messages: torch.Tensor,
    attack_mask: torch.Tensor,
    direction: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate messages on their L2 sphere at an exact chord distance."""
    if direction.shape != messages.shape:
        raise ValueError(
            f"Attack direction shape {tuple(direction.shape)} does not match messages "
            f"{tuple(messages.shape)}"
        )
    if attack_mask.shape != (*messages.shape[:-1], 1):
        raise ValueError(
            f"Attack mask shape {tuple(attack_mask.shape)} does not match messages "
            f"{tuple(messages.shape)}"
        )
    distance = float(max(0.0, epsilon))
    clean_mask = torch.nan_to_num(
        attack_mask.float(), nan=0.0, posinf=1.0, neginf=0.0
    ).clamp(0.0, 1.0)
    if distance == 0.0 or not bool((clean_mask > 0.0).any()):
        return messages, torch.zeros_like(messages)

    norm = messages.norm(p=2, dim=-1, keepdim=True)
    # The only norm-preserving transform of a zero vector is itself. This occurs
    # for recurrent communication states on the first environment step.
    effective_mask = clean_mask * (norm > 1e-6).to(clean_mask.dtype)
    attacked_norm = norm[effective_mask > 0.5]
    if bool((distance > 2.0 * attacked_norm + 1e-6).any()):
        raise ValueError("epsilon exceeds the message sphere chord diameter")

    unit_message = messages / norm.clamp_min(1e-6)
    clean_direction = torch.nan_to_num(
        direction, nan=0.0, posinf=0.0, neginf=0.0
    )
    projected = clean_direction - (
        clean_direction * unit_message
    ).sum(dim=-1, keepdim=True) * unit_message
    projected_norm = projected.norm(p=2, dim=-1, keepdim=True)

    axis = unit_message.abs().argmin(dim=-1, keepdim=True)
    fallback = torch.zeros_like(messages).scatter_(-1, axis, 1.0)
    fallback = fallback - (
        fallback * unit_message
    ).sum(dim=-1, keepdim=True) * unit_message
    tangent = torch.where(
        projected_norm > 1e-6,
        projected / projected_norm.clamp_min(1e-6),
        fallback / fallback.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-6),
    )

    ratio = (distance / (2.0 * norm).clamp_min(1e-6)).clamp(0.0, 1.0)
    angle = 2.0 * torch.asin(ratio)
    rotated = norm * (
        torch.cos(angle) * unit_message + torch.sin(angle) * tangent
    )
    attacked = rotated * effective_mask + messages * (1.0 - effective_mask)
    return attacked, attacked - messages


def apply_relative_norm_preserving_attack(
    messages: torch.Tensor,
    attack_mask: torch.Tensor,
    direction: torch.Tensor,
    relative_epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate messages by a random direction at a norm-relative chord distance."""
    if direction.shape != messages.shape:
        raise ValueError(
            f"Attack direction shape {tuple(direction.shape)} does not match messages "
            f"{tuple(messages.shape)}"
        )
    if attack_mask.shape != (*messages.shape[:-1], 1):
        raise ValueError(
            f"Attack mask shape {tuple(attack_mask.shape)} does not match messages "
            f"{tuple(messages.shape)}"
        )

    ratio = float(relative_epsilon)
    if not 0.0 <= ratio <= 2.0:
        raise ValueError("relative_epsilon must be in [0, 2]")
    clean_mask = torch.nan_to_num(
        attack_mask.float(), nan=0.0, posinf=1.0, neginf=0.0
    ).clamp(0.0, 1.0)
    if ratio == 0.0 or not bool((clean_mask > 0.0).any()):
        return messages, torch.zeros_like(messages)

    norm = messages.norm(p=2, dim=-1, keepdim=True)
    effective_mask = clean_mask * (norm > 1e-6).to(clean_mask.dtype)
    unit_message = messages / norm.clamp_min(1e-6)
    clean_direction = torch.nan_to_num(
        direction, nan=0.0, posinf=0.0, neginf=0.0
    )
    projected = clean_direction - (
        clean_direction * unit_message
    ).sum(dim=-1, keepdim=True) * unit_message
    projected_norm = projected.norm(p=2, dim=-1, keepdim=True)

    axis = unit_message.abs().argmin(dim=-1, keepdim=True)
    fallback = torch.zeros_like(messages).scatter_(-1, axis, 1.0)
    fallback = fallback - (
        fallback * unit_message
    ).sum(dim=-1, keepdim=True) * unit_message
    tangent = torch.where(
        projected_norm > 1e-6,
        projected / projected_norm.clamp_min(1e-6),
        fallback / fallback.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-6),
    )

    half_ratio = messages.new_tensor(ratio / 2.0)
    angle = 2.0 * torch.asin(half_ratio)
    rotated = norm * (
        torch.cos(angle) * unit_message + torch.sin(angle) * tangent
    )
    attacked = rotated * effective_mask + messages * (1.0 - effective_mask)
    return attacked, attacked - messages
