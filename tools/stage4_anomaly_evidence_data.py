from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


SUPPORTED_OPERATORS = (
    "norm_bounded_random",
    "sparse_norm_bounded_random",
)


@dataclass(frozen=True)
class DenseCleanBatch:
    clean_message: np.ndarray
    receiver_context: np.ndarray
    valid_edge_mask: np.ndarray
    episode_length: np.ndarray
    episode_token: tuple[str, ...]


@dataclass(frozen=True)
class SharedAttackConfig:
    protocol: str = "shared_operator_v1"
    node_rate: float = 0.2
    link_rate: float = 0.1
    drop_rate: float = 0.1
    epsilon: float = 0.2
    operator: str = "norm_bounded_random"
    norm_matched: bool = False
    direction_namespace: str = "seen"
    node_onset_min_fraction: float = 0.0
    node_onset_max_fraction: float = 0.0
    force_node_onset_at_start: bool = False


@dataclass(frozen=True)
class AttackedMessageBatch:
    received_message: np.ndarray
    receiver_context: np.ndarray
    valid_edge_mask: np.ndarray
    observed_edge_mask: np.ndarray
    drop_mask: np.ndarray
    anomaly_label: np.ndarray
    node_attack_mask: np.ndarray
    link_attack_mask: np.ndarray
    out_degree: np.ndarray
    episode_length: np.ndarray
    episode_token: tuple[str, ...]
    node_onset_index: np.ndarray


@dataclass(frozen=True)
class _EpisodeRef:
    part_index: int
    episode_index: int
    token: str


class CleanCommunicationDataset:
    """Load complete clean-rollout episodes without crossing split boundaries."""

    def __init__(self, paths: Sequence[Path | str]) -> None:
        if not paths:
            raise ValueError("at least one clean dataset path is required")
        self.paths = tuple(Path(path).expanduser().resolve() for path in paths)
        self.parts: list[dict[str, np.ndarray]] = []
        self.metadata: list[dict] = []
        self.episodes: list[_EpisodeRef] = []
        seen_tokens = set()
        for part_index, path in enumerate(self.paths):
            if not path.is_file():
                raise FileNotFoundError(path)
            with np.load(path, allow_pickle=False) as payload:
                part = {name: np.array(payload[name], copy=True) for name in payload.files}
            metadata_path = path.with_suffix(".json")
            if not metadata_path.is_file():
                raise FileNotFoundError(metadata_path)
            with metadata_path.open("r", encoding="utf-8") as handle:
                metadata = json.load(handle)
            self._validate_part(path, part, metadata)
            self.parts.append(part)
            self.metadata.append(metadata)
            collection_seed = int(metadata["collection_seed"])
            for episode_index, episode_id in enumerate(part["episode_id"]):
                token = f"{collection_seed}:{int(episode_id)}"
                if token in seen_tokens:
                    raise ValueError(f"duplicate episode token across files: {token}")
                seen_tokens.add(token)
                self.episodes.append(
                    _EpisodeRef(part_index, episode_index, token)
                )

    @staticmethod
    def _validate_part(
        path: Path,
        part: dict[str, np.ndarray],
        metadata: dict,
    ) -> None:
        required = {
            "clean_message",
            "receiver_context",
            "sender_index",
            "valid_edge",
            "episode_length",
            "episode_id",
        }
        missing = required.difference(part)
        if missing:
            raise ValueError(f"{path} is missing arrays: {sorted(missing)}")
        if metadata.get("format") != "vita_stage4_clean_communication_v1":
            raise ValueError(f"{path} has an unsupported format")
        message = part["clean_message"]
        context = part["receiver_context"]
        sender = part["sender_index"]
        valid = part["valid_edge"]
        if message.ndim != 5 or message.shape[-1] != 128:
            raise ValueError(f"{path} must contain [E,T,R,K,128] messages")
        if context.shape[:3] != message.shape[:3] or context.shape[-1] != 128:
            raise ValueError(f"{path} receiver context shape does not match")
        if sender.shape != message.shape[:-1] or valid.shape != sender.shape:
            raise ValueError(f"{path} sender/valid shape does not match messages")
        if len(part["episode_length"]) != message.shape[0]:
            raise ValueError(f"{path} episode_length count does not match")
        if not np.isfinite(message).all() or not np.isfinite(context).all():
            raise ValueError(f"{path} contains NaN or Inf")
        if not bool(metadata.get("attacks_disabled", False)):
            raise ValueError(f"{path} was not collected with attacks disabled")
        if metadata.get("agent_state_sha256_before") != metadata.get(
            "agent_state_sha256_after"
        ):
            raise ValueError(f"{path} policy state changed during collection")

    def __len__(self) -> int:
        return len(self.episodes)

    @property
    def episode_tokens(self) -> tuple[str, ...]:
        return tuple(ref.token for ref in self.episodes)

    def batch(self, indices: Iterable[int]) -> DenseCleanBatch:
        refs = [self.episodes[int(index)] for index in indices]
        if not refs:
            raise ValueError("empty episode batch")
        lengths = np.asarray(
            [
                self.parts[ref.part_index]["episode_length"][ref.episode_index]
                for ref in refs
            ],
            dtype=np.int32,
        )
        max_time = int(lengths.max())
        first = self.parts[refs[0].part_index]
        num_agents = int(first["receiver_context"].shape[2])
        message_dim = int(first["clean_message"].shape[-1])
        context_dim = int(first["receiver_context"].shape[-1])
        batch_size = len(refs)
        clean = np.zeros(
            (batch_size, max_time, num_agents, num_agents, message_dim),
            dtype=np.float32,
        )
        context = np.zeros(
            (batch_size, max_time, num_agents, context_dim),
            dtype=np.float32,
        )
        valid_dense = np.zeros(
            (batch_size, max_time, num_agents, num_agents),
            dtype=bool,
        )

        for batch_index, ref in enumerate(refs):
            part = self.parts[ref.part_index]
            length = int(lengths[batch_index])
            compact_message = part["clean_message"][ref.episode_index, :length]
            compact_context = part["receiver_context"][ref.episode_index, :length]
            compact_sender = part["sender_index"][ref.episode_index, :length]
            compact_valid = part["valid_edge"][ref.episode_index, :length].astype(
                bool
            )
            if compact_context.shape[1] != num_agents:
                raise ValueError("all clean files must use the same number of agents")
            context[batch_index, :length] = compact_context.astype(np.float32)
            time_index, receiver_index, slot_index = np.nonzero(compact_valid)
            sender_index = compact_sender[
                time_index, receiver_index, slot_index
            ].astype(np.int64)
            if sender_index.size:
                if sender_index.min() < 0 or sender_index.max() >= num_agents:
                    raise ValueError("valid compact edge has invalid sender index")
                clean[
                    batch_index,
                    time_index,
                    sender_index,
                    receiver_index,
                ] = compact_message[
                    time_index, receiver_index, slot_index
                ].astype(np.float32)
                valid_dense[
                    batch_index,
                    time_index,
                    sender_index,
                    receiver_index,
                ] = True

        return DenseCleanBatch(
            clean_message=clean,
            receiver_context=context,
            valid_edge_mask=valid_dense,
            episode_length=lengths,
            episode_token=tuple(ref.token for ref in refs),
        )


def assert_disjoint_episode_splits(
    train: CleanCommunicationDataset,
    validation: CleanCommunicationDataset,
    tests: Sequence[CleanCommunicationDataset],
) -> None:
    split_tokens = [
        set(train.episode_tokens),
        set(validation.episode_tokens),
        *(set(dataset.episode_tokens) for dataset in tests),
    ]
    for first_index, first in enumerate(split_tokens):
        for second_index in range(first_index + 1, len(split_tokens)):
            overlap = first.intersection(split_tokens[second_index])
            if overlap:
                raise ValueError(
                    "episode leakage across splits: "
                    f"{sorted(overlap)[:3]}"
                )


def _stable_seed(
    token: str,
    *,
    protocol_seed: int,
    namespace: str,
) -> int:
    value = f"{token}|{int(protocol_seed)}|{namespace}".encode("utf-8")
    digest = hashlib.sha256(value).digest()
    return int.from_bytes(digest[:4], "little", signed=False)


def _unit_directions(
    rng: np.random.RandomState,
    shape: tuple[int, ...],
    *,
    operator: str,
) -> np.ndarray:
    if operator not in SUPPORTED_OPERATORS:
        raise ValueError(f"unsupported shared operator: {operator}")
    raw = rng.normal(size=shape).astype(np.float32)
    if operator == "sparse_norm_bounded_random":
        feature_dim = int(shape[-1])
        active_dim = max(1, feature_dim // 8)
        flattened = raw.reshape(-1, feature_dim)
        selected = np.argpartition(
            np.abs(flattened), -active_dim, axis=1
        )[:, -active_dim:]
        sparse = np.zeros_like(flattened)
        rows = np.arange(flattened.shape[0])[:, None]
        sparse[rows, selected] = flattened[rows, selected]
        raw = sparse.reshape(shape)
    norm = np.linalg.norm(raw, axis=-1, keepdims=True)
    return raw / np.maximum(norm, 1e-6)


def apply_shared_operator(
    messages: np.ndarray,
    attack_mask: np.ndarray,
    direction: np.ndarray,
    epsilon: float,
) -> tuple[np.ndarray, np.ndarray]:
    """The single offline corruption function used by both node and link attacks."""

    messages = np.asarray(messages, dtype=np.float32)
    mask = np.asarray(attack_mask, dtype=np.float32)
    if mask.shape != messages.shape[:-1]:
        raise ValueError("attack_mask must match message leading dimensions")
    direction = np.asarray(direction, dtype=np.float32)
    try:
        direction = np.broadcast_to(direction, messages.shape)
    except ValueError as exc:
        raise ValueError("direction is not broadcastable to messages") from exc
    unit = direction / np.maximum(
        np.linalg.norm(direction, axis=-1, keepdims=True), 1e-6
    )
    delta = float(max(0.0, epsilon)) * unit * mask[..., None]
    return messages + delta, delta


def apply_shared_operator_v2(
    messages: np.ndarray,
    attack_mask: np.ndarray,
    direction: np.ndarray,
    epsilon: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate messages on their L2 sphere with an exact chord distance.

    Node and link corruptions both call this function. The direction is
    projected onto the tangent space of each message before applying the
    rotation, so neither the message norm nor the requested perturbation
    distance leaks the attack source.
    """

    messages = np.asarray(messages, dtype=np.float32)
    mask = np.asarray(attack_mask, dtype=bool)
    if mask.shape != messages.shape[:-1]:
        raise ValueError("attack_mask must match message leading dimensions")
    direction = np.asarray(direction, dtype=np.float32)
    try:
        direction = np.broadcast_to(direction, messages.shape)
    except ValueError as exc:
        raise ValueError("direction is not broadcastable to messages") from exc
    distance = float(epsilon)
    if distance < 0.0:
        raise ValueError("epsilon must be non-negative")
    if not mask.any() or distance == 0.0:
        return messages.copy(), np.zeros_like(messages)

    norm = np.linalg.norm(messages, axis=-1, keepdims=True)
    attacked_norm = norm[mask]
    if (attacked_norm <= 1e-6).any():
        raise ValueError("cannot norm-preserve a nonzero attack on zero message")
    if (distance > 2.0 * attacked_norm + 1e-6).any():
        raise ValueError("epsilon exceeds the sphere chord diameter")

    unit_message = messages / np.maximum(norm, 1e-6)
    projected = direction - (
        direction * unit_message
    ).sum(axis=-1, keepdims=True) * unit_message
    projected_norm = np.linalg.norm(projected, axis=-1, keepdims=True)

    # Deterministic fallback for an exactly radial direction.
    fallback_axis = np.argmin(np.abs(unit_message), axis=-1)
    fallback = np.zeros_like(messages)
    np.put_along_axis(
        fallback,
        fallback_axis[..., None],
        1.0,
        axis=-1,
    )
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

    ratio = np.clip(distance / np.maximum(2.0 * norm, 1e-6), 0.0, 1.0)
    angle = 2.0 * np.arcsin(ratio)
    rotated = norm * (
        np.cos(angle) * unit_message + np.sin(angle) * tangent
    )
    attacked = np.where(mask[..., None], rotated, messages)
    delta = attacked - messages
    return attacked.astype(np.float32), delta.astype(np.float32)


def _validate_attack_config(cfg: SharedAttackConfig) -> None:
    for name in ("node_rate", "link_rate", "drop_rate"):
        value = float(getattr(cfg, name))
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
    if float(cfg.epsilon) < 0.0:
        raise ValueError("epsilon must be non-negative")
    if cfg.operator not in SUPPORTED_OPERATORS:
        raise ValueError(f"unsupported shared operator: {cfg.operator}")
    if cfg.protocol not in {"shared_operator_v1", "shared_operator_v2"}:
        raise ValueError(f"unsupported attack protocol: {cfg.protocol}")
    onset_min = float(cfg.node_onset_min_fraction)
    onset_max = float(cfg.node_onset_max_fraction)
    if not 0.0 <= onset_min <= 1.0:
        raise ValueError("node_onset_min_fraction must be in [0, 1]")
    if not 0.0 <= onset_max <= 1.0:
        raise ValueError("node_onset_max_fraction must be in [0, 1]")
    if onset_min > onset_max:
        raise ValueError("node onset minimum cannot exceed maximum")


def generate_shared_attack_batch(
    clean: DenseCleanBatch,
    cfg: SharedAttackConfig,
    *,
    protocol_seed: int,
) -> AttackedMessageBatch:
    _validate_attack_config(cfg)
    messages = np.asarray(clean.clean_message, dtype=np.float32)
    valid = np.asarray(clean.valid_edge_mask, dtype=bool)
    batch_size, time_steps, sender_count, receiver_count, message_dim = (
        messages.shape
    )
    node = np.zeros(
        (batch_size, time_steps, sender_count), dtype=bool
    )
    link = np.zeros(
        (batch_size, time_steps, sender_count, receiver_count), dtype=bool
    )
    drop = np.zeros_like(link)
    node_onset = np.full(
        (batch_size, sender_count), -1, dtype=np.int32
    )
    node_direction = np.zeros(
        (batch_size, 1, sender_count, 1, message_dim), dtype=np.float32
    )
    link_direction = np.zeros_like(messages, dtype=np.float32)

    for batch_index, token in enumerate(clean.episode_token):
        event_rng = np.random.RandomState(
            _stable_seed(
                token,
                protocol_seed=protocol_seed,
                namespace="shared_attack_events",
            )
        )
        direction_rng = np.random.RandomState(
            _stable_seed(
                token,
                protocol_seed=protocol_seed,
                namespace=f"directions:{cfg.direction_namespace}",
            )
        )
        sender_active = valid[batch_index].any(axis=(0, 2))
        attacked_sender = (
            event_rng.rand(sender_count) < float(cfg.node_rate)
        ) & sender_active
        episode_length = int(clean.episode_length[batch_index])
        if cfg.protocol == "shared_operator_v1":
            onset = np.zeros(sender_count, dtype=np.int32)
        elif cfg.force_node_onset_at_start:
            onset = np.zeros(sender_count, dtype=np.int32)
        else:
            onset_fraction = event_rng.uniform(
                float(cfg.node_onset_min_fraction),
                float(cfg.node_onset_max_fraction),
                size=sender_count,
            )
            onset = np.floor(
                onset_fraction * max(episode_length - 1, 0)
            ).astype(np.int32)
        node_onset[batch_index, attacked_sender] = onset[attacked_sender]
        time_index = np.arange(time_steps, dtype=np.int32)[:, None]
        node[batch_index] = (
            attacked_sender[None]
            & (time_index >= onset[None])
            & (time_index < episode_length)
        )
        node_direction[batch_index, 0, :, 0] = _unit_directions(
            direction_rng,
            (sender_count, message_dim),
            operator=cfg.operator,
        )
        drop[batch_index] = (
            event_rng.rand(time_steps, sender_count, receiver_count)
            < float(cfg.drop_rate)
        ) & valid[batch_index]
        link[batch_index] = (
            event_rng.rand(time_steps, sender_count, receiver_count)
            < float(cfg.link_rate)
        ) & valid[batch_index] & (~drop[batch_index])
        link_direction[batch_index] = _unit_directions(
            direction_rng,
            (time_steps, sender_count, receiver_count, message_dim),
            operator=cfg.operator,
        )

    node_edge = node[..., None] & valid
    operator_fn = (
        apply_shared_operator_v2
        if cfg.protocol == "shared_operator_v2"
        else apply_shared_operator
    )
    after_node, _ = operator_fn(
        messages,
        node_edge,
        node_direction,
        float(cfg.epsilon),
    )
    received, _ = operator_fn(
        after_node,
        link,
        link_direction,
        float(cfg.epsilon),
    )
    if cfg.norm_matched and cfg.protocol == "shared_operator_v1":
        clean_norm = np.linalg.norm(messages, axis=-1, keepdims=True)
        received_norm = np.linalg.norm(received, axis=-1, keepdims=True)
        rescaled = received * clean_norm / np.maximum(received_norm, 1e-6)
        received = np.where(valid[..., None], rescaled, received)
    received = received * (valid & (~drop))[..., None]
    anomaly = (node_edge | link) & valid
    observed = valid & (~drop)
    return AttackedMessageBatch(
        received_message=received.astype(np.float32),
        receiver_context=np.asarray(clean.receiver_context, dtype=np.float32),
        valid_edge_mask=valid,
        observed_edge_mask=observed,
        drop_mask=drop,
        anomaly_label=anomaly,
        node_attack_mask=node,
        link_attack_mask=link,
        out_degree=valid.sum(axis=3).astype(np.int16),
        episode_length=np.asarray(clean.episode_length, dtype=np.int32),
        episode_token=clean.episode_token,
        node_onset_index=node_onset,
    )
