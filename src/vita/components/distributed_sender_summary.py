from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass(frozen=True)
class DistributedSenderSummaryConfig:
    confidence_reports: int = 3
    attack_epsilon: float = 0.2

    def __post_init__(self) -> None:
        if int(self.confidence_reports) <= 0:
            raise ValueError("confidence_reports must be positive")
        if float(self.attack_epsilon) < 0.0:
            raise ValueError("attack_epsilon must be non-negative")


def quantize_summary_score(score: np.ndarray) -> np.ndarray:
    clean = np.nan_to_num(
        np.asarray(score, dtype=np.float32),
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )
    return np.rint(np.clip(clean, 0.0, 1.0) * 255.0).astype(np.uint8)


def dequantize_summary_score(score: np.ndarray) -> np.ndarray:
    value = np.asarray(score)
    if value.dtype != np.uint8:
        raise TypeError("quantized summary scores must use uint8")
    return value.astype(np.float32) / 255.0


def _validate_shapes(
    report_score: np.ndarray,
    report_available: np.ndarray,
    neighbor_idx: np.ndarray,
    neighbor_mask: np.ndarray,
    channel_mask: np.ndarray,
) -> tuple[int, int, int]:
    if report_score.ndim != 3:
        raise ValueError("report_score must have shape [env, reporter, sender]")
    envs, reporters, senders = report_score.shape
    if reporters != senders:
        raise ValueError("reporters and senders must share the same agent ID space")
    if report_available.shape != report_score.shape:
        raise ValueError("report_available must match report_score")
    if neighbor_idx.ndim != 3 or neighbor_idx.shape[:2] != (envs, reporters):
        raise ValueError("neighbor_idx must have shape [env, receiver, slot]")
    expected_mask = (*neighbor_idx.shape, 1)
    if neighbor_mask.shape != expected_mask:
        raise ValueError("neighbor_mask must have shape [env, receiver, slot, 1]")
    if channel_mask.shape != expected_mask:
        raise ValueError("channel_mask must have shape [env, receiver, slot, 1]")
    if np.any(neighbor_idx < 0) or np.any(neighbor_idx >= reporters):
        raise ValueError("neighbor_idx contains an invalid agent ID")
    return envs, reporters, neighbor_idx.shape[-1]


def _prepare_direction(
    direction: np.ndarray | None,
    expected_shape: tuple[int, ...],
    payload_dim: int,
    name: str,
) -> np.ndarray:
    if direction is None:
        return np.zeros((*expected_shape, payload_dim), dtype=np.float32)
    value = np.asarray(direction, dtype=np.float32)
    if value.shape[:-1] != expected_shape or value.shape[-1] < payload_dim:
        raise ValueError(
            f"{name} must have shape {expected_shape} + [D] with D >= {payload_dim}"
        )
    return value[..., :payload_dim]


def _apply_shared_operator_v2(
    messages: np.ndarray,
    attack_mask: np.ndarray,
    direction: np.ndarray,
    epsilon: float,
) -> np.ndarray:
    value = np.asarray(messages, dtype=np.float32)
    attacked = np.asarray(attack_mask, dtype=bool)
    if attacked.shape != value.shape[:-1]:
        raise ValueError("attack_mask must match message leading dimensions")
    if not attacked.any() or float(epsilon) == 0.0:
        return value.copy()

    norm = np.linalg.norm(value, axis=-1, keepdims=True)
    if np.any(norm[attacked] <= 1e-6):
        raise ValueError("cannot norm-preserve a nonzero attack on zero payload")
    if np.any(float(epsilon) > 2.0 * norm[attacked] + 1e-6):
        raise ValueError("attack_epsilon exceeds the payload sphere diameter")

    unit_message = value / np.maximum(norm, 1e-6)
    projected = direction - (
        direction * unit_message
    ).sum(axis=-1, keepdims=True) * unit_message
    projected_norm = np.linalg.norm(projected, axis=-1, keepdims=True)
    fallback_axis = np.argmin(np.abs(unit_message), axis=-1)
    fallback = np.zeros_like(value)
    np.put_along_axis(fallback, fallback_axis[..., None], 1.0, axis=-1)
    fallback = fallback - (
        fallback * unit_message
    ).sum(axis=-1, keepdims=True) * unit_message
    tangent = np.where(
        projected_norm > 1e-6,
        projected / np.maximum(projected_norm, 1e-6),
        fallback / np.maximum(
            np.linalg.norm(fallback, axis=-1, keepdims=True), 1e-6
        ),
    )
    ratio = np.clip(
        float(epsilon) / np.maximum(2.0 * norm, 1e-6),
        0.0,
        1.0,
    )
    angle = 2.0 * np.arcsin(ratio)
    rotated = norm * (
        np.cos(angle) * unit_message + np.sin(angle) * tangent
    )
    return np.where(attacked[..., None], rotated, value).astype(np.float32)


def aggregate_distributed_sender_summary(
    report_score: np.ndarray,
    report_available: np.ndarray,
    neighbor_idx: np.ndarray,
    neighbor_mask: np.ndarray,
    channel_mask: np.ndarray,
    *,
    node_attack_mask: np.ndarray | None = None,
    node_attack_direction: np.ndarray | None = None,
    link_perturb_mask: np.ndarray | None = None,
    link_attack_direction: np.ndarray | None = None,
    config: DistributedSenderSummaryConfig | None = None,
) -> Dict[str, np.ndarray | float]:
    """Transport previous-step local reports and aggregate them per sender.

    Reports use the current local graph and channel state. The source sender
    and target receiver are excluded from the reporter set, matching F3c.
    """

    cfg = config or DistributedSenderSummaryConfig()
    score = np.asarray(report_score, dtype=np.float32)
    available = np.asarray(report_available, dtype=bool)
    indices = np.asarray(neighbor_idx, dtype=np.int64)
    valid = np.asarray(neighbor_mask, dtype=np.float32) > 0.5
    received = np.asarray(channel_mask, dtype=np.float32) > 0.5
    envs, agents, slots = _validate_shapes(
        score,
        available,
        indices,
        np.asarray(neighbor_mask),
        np.asarray(channel_mask),
    )
    payload_dim = agents + 1
    node_mask = (
        np.zeros((envs, agents), dtype=bool)
        if node_attack_mask is None
        else np.asarray(node_attack_mask, dtype=bool)
    )
    if node_mask.shape != (envs, agents):
        raise ValueError("node_attack_mask must have shape [env, reporter]")
    if node_attack_direction is None:
        packet_node_direction = np.zeros(
            (envs, agents, slots, payload_dim), dtype=np.float32
        )
    else:
        raw_node_direction = np.asarray(
            node_attack_direction, dtype=np.float32
        )
        if raw_node_direction.shape[:-1] == (envs, agents):
            node_direction = _prepare_direction(
                raw_node_direction,
                (envs, agents),
                payload_dim,
                "node_attack_direction",
            )
            packet_node_direction = node_direction[
                np.arange(envs)[:, None, None],
                indices,
            ]
        else:
            packet_node_direction = _prepare_direction(
                raw_node_direction,
                (envs, agents, slots),
                payload_dim,
                "node_attack_direction",
            )
    link_mask = np.zeros((envs, agents, slots), dtype=bool) if link_perturb_mask is None else np.asarray(link_perturb_mask, dtype=bool).reshape(envs, agents, slots)
    link_direction = _prepare_direction(
        link_attack_direction,
        (envs, agents, slots),
        payload_dim,
        "link_attack_direction",
    )

    quantized = dequantize_summary_score(quantize_summary_score(score))
    reporter_payload = np.concatenate(
        (
            quantized,
            np.ones((envs, agents, 1), dtype=np.float32),
        ),
        axis=-1,
    )
    packet_payload = np.zeros(
        (envs, agents, slots, payload_dim),
        dtype=np.float32,
    )
    packet_node_mask = np.zeros((envs, agents, slots), dtype=bool)
    for env_index in range(envs):
        for receiver_index in range(agents):
            for slot_index in range(slots):
                reporter_index = int(
                    indices[env_index, receiver_index, slot_index]
                )
                packet_payload[env_index, receiver_index, slot_index] = (
                    reporter_payload[env_index, reporter_index]
                )
                packet_node_mask[env_index, receiver_index, slot_index] = (
                    node_mask[env_index, reporter_index]
                )
    packet_payload = _apply_shared_operator_v2(
        packet_payload,
        packet_node_mask & valid[..., 0],
        packet_node_direction,
        float(cfg.attack_epsilon),
    )
    packet_payload = _apply_shared_operator_v2(
        packet_payload,
        link_mask & valid[..., 0],
        link_direction,
        float(cfg.attack_epsilon),
    )
    packet_score = dequantize_summary_score(
        quantize_summary_score(np.clip(packet_payload[..., :agents], 0.0, 1.0))
    )

    summary = np.zeros((envs, agents, agents), dtype=np.float32)
    report_count = np.zeros((envs, agents, agents), dtype=np.int16)
    transport = valid[..., 0] & received[..., 0]
    for env_index in range(envs):
        for receiver_index in range(agents):
            for sender_index in range(agents):
                values = []
                for slot_index in range(slots):
                    reporter_index = int(
                        indices[env_index, receiver_index, slot_index]
                    )
                    if reporter_index in (sender_index, receiver_index):
                        continue
                    if not transport[env_index, receiver_index, slot_index]:
                        continue
                    if not available[env_index, reporter_index, sender_index]:
                        continue
                    values.append(
                        packet_score[
                            env_index,
                            receiver_index,
                            slot_index,
                            sender_index,
                        ]
                    )
                if values:
                    summary[env_index, receiver_index, sender_index] = float(
                        np.median(np.asarray(values, dtype=np.float32))
                    )
                    report_count[
                        env_index, receiver_index, sender_index
                    ] = len(values)
    confidence = np.clip(
        report_count.astype(np.float32) / float(cfg.confidence_reports),
        0.0,
        1.0,
    )
    report_entries = int(available.sum())
    bytes_per_agent_step = 2.0 * report_entries / max(envs * agents, 1)
    return {
        "summary_score": summary,
        "summary_confidence": confidence,
        "report_count": report_count,
        "bytes_per_agent_step": float(bytes_per_agent_step),
    }
