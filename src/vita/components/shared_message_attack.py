from __future__ import annotations

import numpy as np
import torch


LEGACY_ATTACK_PROTOCOL = "legacy"
SHARED_ATTACK_PROTOCOL = "shared_operator_v1"
SUPPORTED_ATTACK_PROTOCOLS = {LEGACY_ATTACK_PROTOCOL, SHARED_ATTACK_PROTOCOL}
SUPPORTED_SHARED_ATTACK_OPERATORS = {"norm_bounded_random"}


def validate_shared_attack_config(protocol: str, operator: str) -> tuple[str, str]:
    protocol = str(protocol).strip().lower()
    operator = str(operator).strip().lower()
    if protocol not in SUPPORTED_ATTACK_PROTOCOLS:
        raise ValueError(f"Unsupported joint attack protocol {protocol!r}")
    if operator not in SUPPORTED_SHARED_ATTACK_OPERATORS:
        raise ValueError(f"Unsupported shared attack operator {operator!r}")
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
