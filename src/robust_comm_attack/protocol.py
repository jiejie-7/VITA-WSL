from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


DEFAULT_DIRECTION_BANK_SIZE = 4096
DEFAULT_DIRECTION_BANK_SEED = 71337
LEGACY_PROTOCOL_ID = "jnl_legacy_v1"
FIXED_ATTACK_TRAINING_MODE = "fixed"
MIXED_ATTACK_TRAINING_MODE = "mixed"
MIXED_ADAPTIVE_ATTACK_TRAINING_MODE = "mixed_adaptive"


@dataclass(frozen=True)
class JointAttackConfig:
    """Frozen semantics for a joint node-link communication attack."""

    protocol_id: str = LEGACY_PROTOCOL_ID
    node_budget: float = 0.2
    node_perturb_scale: float = 0.2
    edge_drop_budget: float = 0.1
    edge_perturb_budget: float = 0.1
    edge_perturb_scale: float = 0.2
    direction_bank_size: int = DEFAULT_DIRECTION_BANK_SIZE

    def __post_init__(self) -> None:
        if self.protocol_id != LEGACY_PROTOCOL_ID:
            raise ValueError(f"Unsupported attack protocol {self.protocol_id!r}")
        for name in ("node_budget", "edge_drop_budget", "edge_perturb_budget"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        for name in ("node_perturb_scale", "edge_perturb_scale"):
            value = float(getattr(self, name))
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative, got {value}")
        if int(self.direction_bank_size) <= 0:
            raise ValueError("direction_bank_size must be positive")


@dataclass(frozen=True)
class EpisodeAttackMixConfig:
    """Episode-level domain randomization for joint communication attacks."""

    mode: str = FIXED_ATTACK_TRAINING_MODE
    clean_episode_prob: float = 0.0
    scale_min: float = 1.0
    scale_max: float = 1.0
    adaptive_fraction: float = 0.5
    relative_epsilon_min: float = 0.4
    relative_epsilon_max: float = 0.8

    def __post_init__(self) -> None:
        mode = str(self.mode).strip().lower()
        if mode not in {
            FIXED_ATTACK_TRAINING_MODE,
            MIXED_ATTACK_TRAINING_MODE,
            MIXED_ADAPTIVE_ATTACK_TRAINING_MODE,
        }:
            raise ValueError(f"Unsupported attack training mode {self.mode!r}")
        if not 0.0 <= float(self.clean_episode_prob) <= 1.0:
            raise ValueError("clean_episode_prob must be in [0, 1]")
        if float(self.scale_min) < 0.0:
            raise ValueError("scale_min must be non-negative")
        if float(self.scale_max) < float(self.scale_min):
            raise ValueError("scale_max must be greater than or equal to scale_min")
        if mode == MIXED_ADAPTIVE_ATTACK_TRAINING_MODE:
            if not 0.0 <= float(self.adaptive_fraction) <= 1.0:
                raise ValueError("adaptive_fraction must be in [0, 1]")
            if not 0.0 <= float(self.relative_epsilon_min) <= float(self.relative_epsilon_max) <= 2.0:
                raise ValueError("relative epsilon range must be within [0, 2]")


def sample_episode_attack_scales(rng, batch_size, config: EpisodeAttackMixConfig):
    """Sample one attack-load multiplier per environment episode.

    A zero multiplier denotes a clean episode. The multiplier changes attack
    prevalence while each selected corruption keeps a fixed L2 radius, avoiding
    a quadratic increase in expected perturbation energy.
    """

    batch_size = int(batch_size)
    if batch_size < 0:
        raise ValueError("batch_size must be non-negative")
    if batch_size == 0:
        return np.zeros(0, dtype=np.float32)

    mode = str(config.mode).strip().lower()
    if mode == FIXED_ATTACK_TRAINING_MODE:
        return np.ones(batch_size, dtype=np.float32)

    clean = rng.rand(batch_size) < float(config.clean_episode_prob)
    if float(config.scale_min) == float(config.scale_max):
        scales = np.full(batch_size, float(config.scale_min), dtype=np.float32)
    else:
        scales = rng.uniform(
            float(config.scale_min),
            float(config.scale_max),
            size=batch_size,
        ).astype(np.float32)
    scales[clean] = 0.0
    return scales


def sample_episode_attack_profiles(rng, batch_size, config: EpisodeAttackMixConfig, *, default_epsilon):
    """Sample replayable per-episode load, radius, and adaptive-attack flag."""
    scales = sample_episode_attack_scales(rng, batch_size, config)
    epsilon = np.full(int(batch_size), float(default_epsilon), dtype=np.float32)
    adaptive = np.zeros(int(batch_size), dtype=np.uint8)
    if str(config.mode).strip().lower() == MIXED_ADAPTIVE_ATTACK_TRAINING_MODE:
        epsilon = rng.uniform(
            float(config.relative_epsilon_min),
            float(config.relative_epsilon_max),
            size=int(batch_size),
        ).astype(np.float32)
        adaptive = (
            (rng.rand(int(batch_size)) < float(config.adaptive_fraction))
            & (scales > 0.0)
        ).astype(np.uint8)
        epsilon[scales <= 0.0] = 0.0
    return {"scale": scales, "relative_epsilon": epsilon, "adaptive": adaptive}


def sample_budgeted_mask(rng, valid_mask, budget):
    """Sample an exact expected-budget mask independently per environment."""
    valid = np.asarray(valid_mask, dtype=bool)
    if valid.ndim < 2:
        raise ValueError("valid_mask must include batch and item dimensions")

    output = np.zeros_like(valid, dtype=bool)
    budget_array = np.asarray(budget, dtype=np.float64)
    if budget_array.ndim == 0:
        budgets = np.full(valid.shape[0], float(budget_array), dtype=np.float64)
    else:
        budgets = budget_array.reshape(-1)
        if budgets.size != valid.shape[0]:
            raise ValueError("budget must be scalar or contain one value per batch item")
    budgets = np.clip(budgets, 0.0, 1.0)
    if not np.any(budgets > 0.0) or valid.size == 0:
        return output

    for batch_index in range(valid.shape[0]):
        budget_value = float(budgets[batch_index])
        if budget_value <= 0.0:
            continue
        flat_valid = np.flatnonzero(valid[batch_index].reshape(-1))
        if flat_valid.size == 0:
            continue
        expected = float(flat_valid.size) * budget_value
        count = int(np.floor(expected))
        if rng.rand() < expected - count:
            count += 1
        count = min(count, int(flat_valid.size))
        if count == 0:
            continue
        selected = rng.choice(flat_valid, size=count, replace=False)
        output[batch_index].reshape(-1)[selected] = True
    return output


def sample_disjoint_budgeted_masks(rng, valid_mask, budgets):
    """Sample disjoint masks whose budgets refer to the original valid set."""
    valid = np.asarray(valid_mask, dtype=bool)
    if valid.ndim < 2:
        raise ValueError("valid_mask must include batch and item dimensions")

    batch_size = valid.shape[0]
    budget_columns = []
    for budget in budgets:
        values = np.asarray(budget, dtype=np.float64)
        if values.ndim == 0:
            values = np.full(batch_size, float(values), dtype=np.float64)
        else:
            values = values.reshape(-1)
            if values.size != batch_size:
                raise ValueError(
                    "each budget must be scalar or contain one value per batch item"
                )
        budget_columns.append(np.clip(values, 0.0, 1.0))

    if not budget_columns:
        return tuple()
    budget_matrix = np.stack(budget_columns, axis=1)
    if np.any(budget_matrix.sum(axis=1) > 1.0 + 1e-8):
        raise ValueError("disjoint attack budgets must sum to at most 1 per batch item")

    original_counts = valid.reshape(batch_size, -1).sum(axis=1).astype(np.float64)
    remaining = valid.copy()
    outputs = []
    for target_budget in budget_columns:
        remaining_counts = (
            remaining.reshape(batch_size, -1).sum(axis=1).astype(np.float64)
        )
        conditional_budget = np.divide(
            original_counts * target_budget,
            remaining_counts,
            out=np.zeros(batch_size, dtype=np.float64),
            where=remaining_counts > 0.0,
        )
        sampled = sample_budgeted_mask(rng, remaining, conditional_budget)
        outputs.append(sampled)
        remaining &= ~sampled
    return tuple(outputs)


class JointMessageAttackSampler:
    """Generate replayable attack masks without depending on an RL framework."""

    def __init__(self, *, n_agents, seed, config: JointAttackConfig):
        self.n_agents = int(n_agents)
        if self.n_agents <= 0:
            raise ValueError("n_agents must be positive")
        self.config = config
        self.train_rng = np.random.RandomState(int(seed) + 17011)
        self.eval_rng = np.random.RandomState(int(seed) + 29021)

    @property
    def node_budget(self):
        return self.config.node_budget

    @property
    def edge_drop_budget(self):
        return self.config.edge_drop_budget

    @property
    def edge_perturb_budget(self):
        return self.config.edge_perturb_budget

    def _rng(self, test_mode):
        return self.eval_rng if test_mode else self.train_rng

    def sample_node_mask(self, batch_size, *, attack_scale=1.0, test_mode=False):
        valid = np.ones((int(batch_size), self.n_agents), dtype=bool)
        mask = sample_budgeted_mask(
            self._rng(test_mode),
            valid,
            np.asarray(attack_scale) * self.config.node_budget,
        )
        return mask[..., None].astype(np.uint8)

    def sample_edge_context(
        self,
        adjacency,
        *,
        active_envs=None,
        attack_scale=1.0,
        test_mode=False,
    ):
        valid = np.asarray(adjacency, dtype=bool)
        if valid.ndim != 3:
            raise ValueError("adjacency must have shape [B, receiver, sender]")
        if valid.shape[1:] != (self.n_agents, self.n_agents):
            raise ValueError("adjacency agent dimensions do not match n_agents")

        batch_size = valid.shape[0]
        off_diagonal = ~np.eye(self.n_agents, dtype=bool)
        valid = valid & off_diagonal[None, :, :]
        if active_envs is not None:
            active = np.asarray(active_envs, dtype=bool).reshape(batch_size)
            valid = valid & active[:, None, None]
        rng = self._rng(test_mode)

        drop, perturb = sample_disjoint_budgeted_masks(
            rng,
            valid,
            (
                np.asarray(attack_scale) * self.config.edge_drop_budget,
                np.asarray(attack_scale) * self.config.edge_perturb_budget,
            ),
        )
        direction_seed = rng.randint(
            0,
            np.iinfo(np.int32).max,
            size=(batch_size, 1),
        ).astype(np.int64)
        return {
            "edge_drop_mask": drop[..., None].astype(np.uint8),
            "edge_perturb_mask": perturb[..., None].astype(np.uint8),
            "edge_perturb_seed": direction_seed,
        }


def build_direction_bank(
    payload_dim,
    bank_size=DEFAULT_DIRECTION_BANK_SIZE,
    seed=DEFAULT_DIRECTION_BANK_SEED,
):
    """Build a fixed isotropic direction bank shared by all algorithms."""
    payload_dim = int(payload_dim)
    bank_size = int(bank_size)
    if payload_dim <= 0 or bank_size <= 0:
        raise ValueError("payload_dim and bank_size must be positive")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    bank = torch.randn(bank_size, payload_dim, generator=generator)
    return bank / bank.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-6)


def seeded_edge_directions(edge_perturb_seed, direction_bank, n_receivers, n_senders):
    """Reconstruct dense per-edge directions for diagnostics and compatibility."""
    if direction_bank.ndim != 2:
        raise ValueError("direction_bank must have shape [bank_size, payload_dim]")

    seeds = edge_perturb_seed.to(device=direction_bank.device, dtype=torch.long)
    if seeds.ndim == 1:
        seeds = seeds[:, None]
    if seeds.ndim != 2 or seeds.size(1) != 1:
        raise ValueError("edge_perturb_seed must have shape [B] or [B, 1]")

    offsets = torch.arange(
        int(n_receivers) * int(n_senders),
        device=direction_bank.device,
        dtype=torch.long,
    )[None, :]
    indices = torch.remainder(seeds + offsets, direction_bank.size(0))
    directions = direction_bank.index_select(0, indices.reshape(-1))
    return directions.view(
        seeds.size(0),
        int(n_receivers),
        int(n_senders),
        direction_bank.size(1),
    )


def apply_relative_norm_preserving_attack(
    messages,
    attack_mask,
    direction,
    relative_epsilon,
):
    """Rotate messages at a norm-relative chord distance."""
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

    ratio = torch.as_tensor(relative_epsilon, device=messages.device, dtype=messages.dtype)
    if ratio.ndim == 1:
        ratio = ratio.reshape(-1, *([1] * (messages.ndim - 1)))
    while ratio.ndim < messages.ndim:
        ratio = ratio.unsqueeze(-1)
    if not bool(torch.isfinite(ratio).all()) or bool(((ratio < 0.0) | (ratio > 2.0)).any()):
        raise ValueError("relative_epsilon must be in [0, 2]")
    try:
        torch.broadcast_shapes(ratio.shape, (*messages.shape[:-1], 1))
    except RuntimeError as exc:
        raise ValueError("relative_epsilon cannot broadcast to messages") from exc
    clean_mask = torch.nan_to_num(
        attack_mask.float(), nan=0.0, posinf=1.0, neginf=0.0
    ).clamp(0.0, 1.0)
    if not bool((ratio > 0.0).any()) or not bool((clean_mask > 0.0).any()):
        return messages, torch.zeros_like(messages)

    return _relative_norm_preserving_rotation(messages, clean_mask, direction, ratio)


def _relative_norm_preserving_rotation(messages, clean_mask, direction, ratio):
    """Tensor-only core; callers must validate epsilon and handle empty attacks."""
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

    angle = 2.0 * torch.asin(ratio / 2.0)
    rotated = norm * (
        torch.cos(angle) * unit_message + torch.sin(angle) * tangent
    )
    attacked = rotated * effective_mask + messages * (1.0 - effective_mask)
    return attacked, attacked - messages


def _cyclic_direction(packet):
    raw = torch.roll(packet, shifts=1, dims=-1) - packet
    raw_norm = raw.norm(p=2, dim=-1, keepdim=True)

    basis = torch.ones_like(packet)
    basis[..., 1::2] = -1.0
    projection = (basis * packet).sum(dim=-1, keepdim=True)
    projection = projection * packet / packet.pow(2).sum(
        dim=-1,
        keepdim=True,
    ).clamp_min(1e-6)
    fallback = basis - projection
    fallback = fallback / fallback.norm(
        p=2,
        dim=-1,
        keepdim=True,
    ).clamp_min(1e-6)
    return torch.where(
        raw_norm > 1e-6,
        raw / raw_norm.clamp_min(1e-6),
        fallback,
    )


def legacy_cyclic_relative_delta(messages, attack_mask, scale):
    clean_mask = torch.nan_to_num(
        attack_mask.to(device=messages.device, dtype=messages.dtype),
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    ).clamp(0.0, 1.0)
    message_norm = messages.detach().norm(
        p=2,
        dim=-1,
        keepdim=True,
    ).clamp_min(1e-3)
    return float(scale) * message_norm * _cyclic_direction(messages) * clean_mask


def relative_direction_delta(
    messages,
    attack_mask,
    direction,
    scale,
    *,
    direction_is_unit=False,
):
    if direction_is_unit:
        clean_direction = direction.to(
            device=messages.device,
            dtype=messages.dtype,
        )
        clean_mask = attack_mask.to(
            device=messages.device,
            dtype=messages.dtype,
        )
    else:
        clean_direction = torch.nan_to_num(
            direction.to(device=messages.device, dtype=messages.dtype),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        clean_direction = clean_direction / clean_direction.norm(
            p=2,
            dim=-1,
            keepdim=True,
        ).clamp_min(1e-6)
        clean_mask = torch.nan_to_num(
            attack_mask.to(device=messages.device, dtype=messages.dtype),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)
    message_norm = messages.detach().norm(
        p=2,
        dim=-1,
        keepdim=True,
    ).clamp_min(1e-3)
    return float(scale) * message_norm * clean_direction * clean_mask


@dataclass
class AttackEffects:
    """Factorized channel effects before a baseline-specific aggregator."""

    node_attack_mask: torch.Tensor
    edge_drop_mask: torch.Tensor
    edge_perturb_mask: torch.Tensor
    available_mask: torch.Tensor
    node_delta: torch.Tensor
    edge_delta: torch.Tensor
    materialized_packet: torch.Tensor | None = None

    def materialize(self, clean_packet: torch.Tensor, adjacency: torch.Tensor):
        if self.materialized_packet is not None:
            return self.materialized_packet
        valid = _clean_adjacency(adjacency, clean_packet)
        return (
            clean_packet[:, None, :, :]
            + self.node_delta[:, None, :, :] * valid[..., None]
            + self.edge_delta
        )


def _clean_adjacency(adjacency, packet):
    valid = torch.as_tensor(adjacency, device=packet.device)
    if valid.ndim == 4 and valid.size(-1) == 1:
        valid = valid.squeeze(-1)
    if valid.ndim != 3:
        raise ValueError("adjacency must have shape [B, receiver, sender]")
    if valid.size(0) != packet.size(0) or valid.size(2) != packet.size(1):
        raise ValueError(
            f"adjacency shape {tuple(valid.shape)} is incompatible with "
            f"packet shape {tuple(packet.shape)}"
        )
    return torch.nan_to_num(valid.float(), nan=0.0).clamp(0.0, 1.0)


def apply_legacy_joint_effects(
    packet,
    adjacency,
    *,
    node_attack_mask,
    edge_drop_mask,
    edge_perturb_mask,
    edge_perturb_seed,
    direction_bank,
    node_perturb_scale,
    edge_perturb_scale,
    edge_perturb_direction=None,
):
    """Apply the frozen legacy protocol to any transmitted packet tensor."""
    if packet.ndim != 3:
        raise ValueError("packet must have shape [B, sender, payload_dim]")
    batch_size, n_senders, payload_dim = packet.shape
    valid = _clean_adjacency(adjacency, packet)
    n_receivers = valid.size(1)

    expected_node = (batch_size, n_senders, 1)
    expected_edge = (batch_size, n_receivers, n_senders, 1)
    if tuple(node_attack_mask.shape) != expected_node:
        raise ValueError("node_attack_mask has an invalid shape")
    if tuple(edge_drop_mask.shape) != expected_edge:
        raise ValueError("edge_drop_mask has an invalid shape")
    if tuple(edge_perturb_mask.shape) != expected_edge:
        raise ValueError("edge_perturb_mask has an invalid shape")
    if tuple(direction_bank.shape[1:]) != (payload_dim,):
        raise ValueError("direction bank payload dimension does not match packet")

    node_mask = torch.nan_to_num(
        node_attack_mask.to(device=packet.device, dtype=packet.dtype),
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    ).clamp(0.0, 1.0)
    node_delta = legacy_cyclic_relative_delta(
        packet,
        node_mask,
        node_perturb_scale,
    )

    drop = edge_drop_mask.to(device=packet.device).squeeze(-1).bool()
    perturb = edge_perturb_mask.to(device=packet.device).squeeze(-1).bool()
    drop = drop & (valid > 0.5)
    perturb = perturb & (valid > 0.5) & ~drop

    edge_packet = (
        packet[:, None, :, :]
        + node_delta[:, None, :, :] * valid[..., None]
    )
    if edge_perturb_direction is None:
        directions = seeded_edge_directions(
            edge_perturb_seed,
            direction_bank,
            n_receivers,
            n_senders,
        ).to(device=packet.device, dtype=packet.dtype)
    else:
        directions = torch.as_tensor(
            edge_perturb_direction,
            device=packet.device,
            dtype=packet.dtype,
        )
        expected_direction = (batch_size, n_receivers, n_senders, payload_dim)
        if tuple(directions.shape) != expected_direction:
            raise ValueError("edge_perturb_direction has an invalid shape")
        directions = torch.nan_to_num(directions, nan=0.0)
        directions = directions / directions.norm(
            p=2,
            dim=-1,
            keepdim=True,
        ).clamp_min(1e-6)
    edge_delta = relative_direction_delta(
        edge_packet,
        perturb[..., None],
        directions,
        edge_perturb_scale,
        direction_is_unit=True,
    )
    edge_packet = edge_packet + edge_delta

    available = valid * (~drop).to(valid.dtype)
    return AttackEffects(
        node_attack_mask=node_mask,
        edge_drop_mask=drop[..., None],
        edge_perturb_mask=perturb[..., None],
        available_mask=available[..., None],
        node_delta=node_delta,
        edge_delta=edge_delta,
        materialized_packet=edge_packet,
    )
