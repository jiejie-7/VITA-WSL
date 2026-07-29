from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class StochasticMessageValueConfig:
    message_dim: int
    receiver_dim: int
    hidden_dim: int = 64
    summary_dim: int = 1
    temperature: float = 0.25


def sample_one_valid_edge(
    valid_mask: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Uniformly sample at most one valid edge for each receiver row."""
    if valid_mask.ndim == 3 and valid_mask.size(-1) == 1:
        valid = valid_mask.squeeze(-1)
    elif valid_mask.ndim == 2:
        valid = valid_mask
    else:
        raise ValueError("valid_mask must have shape [B, K] or [B, K, 1]")
    valid = torch.nan_to_num(valid.float(), nan=0.0, posinf=1.0, neginf=0.0)
    valid = valid > 0.5
    has_valid = valid.any(dim=-1, keepdim=True)
    weights = valid.float()
    if weights.size(1) == 0:
        indices = torch.full(
            (weights.size(0), 1), -1, device=weights.device, dtype=torch.long
        )
        selected = torch.zeros_like(valid_mask, dtype=torch.float32)
        return indices, selected, has_valid
    safe_weights = weights.clone()
    safe_weights[~has_valid.squeeze(-1), 0] = 1.0
    sampled = torch.multinomial(
        safe_weights, num_samples=1, replacement=False, generator=generator
    )
    indices = torch.where(has_valid, sampled, torch.full_like(sampled, -1))
    selected_2d = torch.zeros_like(weights).scatter_(1, sampled, 1.0)
    selected_2d = selected_2d * has_valid.float()
    return indices, selected_2d.unsqueeze(-1), has_valid


def signed_counterfactual_target(
    advantage: torch.Tensor,
    base_action_log_prob: torch.Tensor,
    masked_action_log_prob: torch.Tensor,
    *,
    clip: float = 1.0,
) -> torch.Tensor:
    """Return the detached signed contribution of the sampled message."""
    limit = float(max(0.0, clip))
    target = advantage.detach() * (
        base_action_log_prob.detach() - masked_action_log_prob.detach()
    )
    return target.clamp(-limit, limit)


def masked_message_value_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    valid = torch.nan_to_num(valid_mask.float(), nan=0.0, posinf=1.0, neginf=0.0)
    valid = valid.clamp(0.0, 1.0)
    per_item = F.smooth_l1_loss(prediction, target.detach(), reduction="none")
    return (per_item * valid).sum() / valid.sum().clamp_min(1.0)


class StochasticMessageValueHead(nn.Module):
    """A small recurrent head that predicts signed per-message decision value."""

    def __init__(self, cfg: StochasticMessageValueConfig) -> None:
        super().__init__()
        if cfg.message_dim <= 0 or cfg.receiver_dim <= 0 or cfg.hidden_dim <= 0:
            raise ValueError("message, receiver, and hidden dimensions must be positive")
        if cfg.summary_dim < 0:
            raise ValueError("summary_dim must be non-negative")
        if cfg.temperature <= 0.0:
            raise ValueError("temperature must be positive")
        self.cfg = cfg
        input_dim = cfg.message_dim + cfg.receiver_dim + cfg.summary_dim
        self.input_norm = nn.LayerNorm(input_dim)
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, cfg.hidden_dim),
            nn.SiLU(),
        )
        self.recurrent = nn.GRUCell(cfg.hidden_dim, cfg.hidden_dim)
        self.value_head = nn.Linear(cfg.hidden_dim, 1)

    def initial_state(
        self,
        batch_size: int,
        max_neighbors: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return torch.zeros(
            batch_size,
            max_neighbors,
            self.cfg.hidden_dim,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        messages: torch.Tensor,
        receiver_feature: torch.Tensor,
        previous_summary: torch.Tensor | None,
        previous_state: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if messages.ndim != 3:
            raise ValueError("messages must have shape [B, K, D]")
        batch_size, max_neighbors, _ = messages.shape
        if receiver_feature.shape != (batch_size, self.cfg.receiver_dim):
            raise ValueError("receiver_feature has an incompatible shape")
        if previous_state.shape != (
            batch_size,
            max_neighbors,
            self.cfg.hidden_dim,
        ):
            raise ValueError("previous_state has an incompatible shape")
        if valid_mask.shape != (batch_size, max_neighbors, 1):
            raise ValueError("valid_mask must have shape [B, K, 1]")
        if self.cfg.summary_dim == 0:
            summary = messages.new_zeros(batch_size, max_neighbors, 0)
        else:
            if previous_summary is None or previous_summary.shape != (
                batch_size,
                max_neighbors,
                self.cfg.summary_dim,
            ):
                raise ValueError("previous_summary has an incompatible shape")
            summary = previous_summary
        receiver = receiver_feature.unsqueeze(1).expand(-1, max_neighbors, -1)
        features = torch.cat((messages, receiver, summary), dim=-1)
        encoded = self.input_proj(self.input_norm(features))
        next_flat = self.recurrent(
            encoded.reshape(batch_size * max_neighbors, -1),
            previous_state.reshape(batch_size * max_neighbors, -1),
        )
        next_state = next_flat.reshape(batch_size, max_neighbors, -1)
        valid = valid_mask.float().clamp(0.0, 1.0)
        next_state = next_state * valid
        value = torch.tanh(self.value_head(next_state)) * valid
        harmfulness = torch.sigmoid(-value / float(self.cfg.temperature)) * valid
        return {
            "value": value,
            "harmfulness": harmfulness,
            "next_state": next_state,
        }
