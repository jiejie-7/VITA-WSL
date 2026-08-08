from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class CleanMessagePredictorConfig:
    message_dim: int = 128
    message_hidden_dim: int = 64
    receiver_context_dim: int = 128
    context_hidden_dim: int = 32
    hidden_dim: int = 64
    cosine_loss_weight: float = 0.25
    eps: float = 1e-6


class CleanMessagePredictor(nn.Module):
    """Shared local predictor trained only on clean message trajectories.

    The predictor processes each receiver-sender pair independently and has no
    sender identity input. At time t it predicts the current clean message
    using only messages observed before t and the receiver's current context.
    """

    def __init__(self, cfg: CleanMessagePredictorConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or CleanMessagePredictorConfig()
        self._validate_config()
        self.message_encoder = nn.Sequential(
            nn.Linear(self.cfg.message_dim, self.cfg.message_hidden_dim),
            nn.LayerNorm(self.cfg.message_hidden_dim),
            nn.SiLU(),
        )
        self.context_encoder = nn.Sequential(
            nn.Linear(
                self.cfg.receiver_context_dim,
                self.cfg.context_hidden_dim,
            ),
            nn.LayerNorm(self.cfg.context_hidden_dim),
            nn.SiLU(),
        )
        self.temporal_encoder = nn.GRUCell(
            self.cfg.message_hidden_dim + self.cfg.context_hidden_dim,
            self.cfg.hidden_dim,
        )
        self.delta_head = nn.Sequential(
            nn.Linear(
                self.cfg.hidden_dim + self.cfg.context_hidden_dim,
                self.cfg.hidden_dim,
            ),
            nn.SiLU(),
            nn.Linear(self.cfg.hidden_dim, self.cfg.message_dim),
        )
        self.cold_start_head = nn.Linear(
            self.cfg.context_hidden_dim,
            self.cfg.message_dim,
        )

    def _validate_config(self) -> None:
        for name in (
            "message_dim",
            "message_hidden_dim",
            "receiver_context_dim",
            "context_hidden_dim",
            "hidden_dim",
        ):
            if int(getattr(self.cfg, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        if float(self.cfg.cosine_loss_weight) < 0.0:
            raise ValueError("cosine_loss_weight must be non-negative")
        if float(self.cfg.eps) <= 0.0:
            raise ValueError("eps must be positive")

    def _expand_context(
        self,
        receiver_context: torch.Tensor,
        message: torch.Tensor,
    ) -> torch.Tensor:
        expected_local = (
            message.size(0),
            message.size(1),
            message.size(3),
            self.cfg.receiver_context_dim,
        )
        expected_expanded = (
            message.size(0),
            message.size(1),
            message.size(2),
            message.size(3),
            self.cfg.receiver_context_dim,
        )
        if receiver_context.shape == expected_local:
            receiver_context = receiver_context.unsqueeze(2).expand(
                -1, -1, message.size(2), -1, -1
            )
        elif receiver_context.shape != expected_expanded:
            raise ValueError(
                "receiver_context must have shape "
                f"{expected_local} or {expected_expanded}, got "
                f"{tuple(receiver_context.shape)}"
            )
        return torch.nan_to_num(
            receiver_context.float(), nan=0.0, posinf=0.0, neginf=0.0
        )

    def forward(
        self,
        message: torch.Tensor,
        receiver_context: torch.Tensor,
        valid_edge_mask: torch.Tensor,
        drop_mask: torch.Tensor | None = None,
        initial_hidden_state: torch.Tensor | None = None,
        initial_last_message: torch.Tensor | None = None,
        initial_history_available: torch.Tensor | None = None,
        history_update_mask: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        if message.ndim != 5 or message.size(-1) != self.cfg.message_dim:
            raise ValueError(
                "message must have shape [batch,time,sender,receiver,message_dim]"
            )
        if valid_edge_mask.shape != message.shape[:-1]:
            raise ValueError("valid_edge_mask shape does not match message")
        if drop_mask is None:
            drop_mask = torch.zeros_like(valid_edge_mask)
        if drop_mask.shape != message.shape[:-1]:
            raise ValueError("drop_mask shape does not match message")

        message = torch.nan_to_num(
            message.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        context = self._expand_context(receiver_context, message)
        valid = torch.nan_to_num(valid_edge_mask.float()).clamp(0.0, 1.0)
        dropped = torch.nan_to_num(drop_mask.float()).clamp(0.0, 1.0) * valid
        observed = valid * (1.0 - dropped)
        if history_update_mask is None:
            history_update = observed
        else:
            if history_update_mask.shape != message.shape[:-1]:
                raise ValueError(
                    "history_update_mask shape does not match message"
                )
            history_update = (
                torch.nan_to_num(history_update_mask.float())
                .clamp(0.0, 1.0)
                * observed
            )
        context_feature = self.context_encoder(context)

        batch, time, sender, receiver, _ = message.shape
        hidden_shape = (batch, sender, receiver, self.cfg.hidden_dim)
        pair_shape = (batch, sender, receiver)
        if initial_hidden_state is None:
            hidden = message.new_zeros(hidden_shape)
        else:
            hidden = initial_hidden_state.float()
            if hidden.shape != hidden_shape:
                raise ValueError("initial_hidden_state has invalid shape")
        if initial_last_message is None:
            last_message = message.new_zeros(
                batch, sender, receiver, self.cfg.message_dim
            )
        else:
            last_message = initial_last_message.float()
            if last_message.shape != message.shape[:1] + message.shape[2:]:
                raise ValueError("initial_last_message has invalid shape")
        if initial_history_available is None:
            history_available = message.new_zeros(pair_shape)
        else:
            history_available = initial_history_available.float()
            if history_available.shape != pair_shape:
                raise ValueError("initial_history_available has invalid shape")

        predictions = []
        prediction_masks = []
        hidden_states = []
        pair_count = batch * sender * receiver
        for time_index in range(time):
            context_t = context_feature[:, time_index]
            prediction_feature = torch.cat((hidden, context_t), dim=-1)
            delta = self.delta_head(prediction_feature)
            cold_start = self.cold_start_head(context_t)
            prediction = torch.where(
                (history_available > 0.5).unsqueeze(-1),
                last_message + delta,
                cold_start,
            )
            observed_t = observed[:, time_index]
            prediction_mask = observed_t * history_available
            predictions.append(prediction)
            prediction_masks.append(prediction_mask)

            update_t = history_update[:, time_index]
            update_feature = torch.cat(
                (
                    self.message_encoder(message[:, time_index]),
                    context_t,
                ),
                dim=-1,
            )
            candidate = self.temporal_encoder(
                update_feature.reshape(pair_count, -1),
                hidden.reshape(pair_count, self.cfg.hidden_dim),
            ).reshape(hidden_shape)
            hidden = torch.where(
                (update_t > 0.5).unsqueeze(-1), candidate, hidden
            )
            last_message = torch.where(
                (update_t > 0.5).unsqueeze(-1),
                message[:, time_index],
                last_message,
            )
            history_available = torch.maximum(
                history_available, update_t
            )
            hidden_states.append(hidden)

        return {
            "predicted_message": torch.stack(predictions, dim=1),
            "prediction_available_mask": torch.stack(
                prediction_masks, dim=1
            ),
            "observed_edge_mask": observed,
            "history_update_mask": history_update,
            "hidden_states": torch.stack(hidden_states, dim=1),
            "final_hidden_state": hidden,
            "final_last_message": last_message,
            "final_history_available": history_available,
        }

    def adaptive_step(
        self,
        message: torch.Tensor,
        receiver_context: torch.Tensor,
        observed_mask: torch.Tensor,
        hidden_state: torch.Tensor,
        last_message: torch.Tensor,
        history_available: torch.Tensor,
        *,
        residual_threshold: float,
        residual_temperature: float = 0.01,
    ) -> Dict[str, torch.Tensor]:
        """Predict one step and quarantine high-residual history updates."""

        if message.ndim != 3 or message.size(-1) != self.cfg.message_dim:
            raise ValueError("message must have shape [batch, sender, message_dim]")
        batch, sender, _ = message.shape
        if receiver_context.shape != (batch, self.cfg.receiver_context_dim):
            raise ValueError("receiver_context has invalid shape")
        if observed_mask.shape not in {
            (batch, sender),
            (batch, sender, 1),
        }:
            raise ValueError("observed_mask has invalid shape")
        if hidden_state.shape != (batch, sender, self.cfg.hidden_dim):
            raise ValueError("hidden_state has invalid shape")
        if last_message.shape != message.shape:
            raise ValueError("last_message has invalid shape")
        if history_available.shape not in {
            (batch, sender),
            (batch, sender, 1),
        }:
            raise ValueError("history_available has invalid shape")
        if float(residual_threshold) < 0.0:
            raise ValueError("residual_threshold must be non-negative")
        if float(residual_temperature) <= 0.0:
            raise ValueError("residual_temperature must be positive")

        message = torch.nan_to_num(message.float())
        context = torch.nan_to_num(receiver_context.float())
        observed = torch.nan_to_num(observed_mask.float()).reshape(
            batch, sender
        ).clamp(0.0, 1.0)
        available = torch.nan_to_num(history_available.float()).reshape(
            batch, sender
        ).clamp(0.0, 1.0)
        hidden = torch.nan_to_num(hidden_state.float())
        previous = torch.nan_to_num(last_message.float())
        context_feature = self.context_encoder(context).unsqueeze(1).expand(
            -1, sender, -1
        )
        prediction_feature = torch.cat((hidden, context_feature), dim=-1)
        delta = self.delta_head(prediction_feature)
        cold_start = self.cold_start_head(context_feature)
        prediction = torch.where(
            (available > 0.5).unsqueeze(-1),
            previous + delta,
            cold_start,
        )
        residual_score = torch.linalg.vector_norm(
            message - prediction, dim=-1
        )
        prediction_available = observed * available
        update_mask = observed * torch.where(
            available > 0.5,
            (residual_score <= float(residual_threshold)).to(observed.dtype),
            torch.ones_like(observed),
        )
        update_feature = torch.cat(
            (self.message_encoder(message), context_feature), dim=-1
        )
        candidate = self.temporal_encoder(
            update_feature.reshape(batch * sender, -1),
            hidden.reshape(batch * sender, self.cfg.hidden_dim),
        ).reshape_as(hidden)
        next_hidden = torch.where(
            (update_mask > 0.5).unsqueeze(-1), candidate, hidden
        )
        next_last = torch.where(
            (update_mask > 0.5).unsqueeze(-1), message, previous
        )
        next_available = torch.maximum(available, update_mask)
        hard_anomaly_evidence = (
            (residual_score > float(residual_threshold)).to(message.dtype)
            * prediction_available
        )
        soft_anomaly_evidence = torch.sigmoid(
            (residual_score - float(residual_threshold))
            / float(residual_temperature)
        ) * prediction_available
        return {
            "predicted_message": prediction,
            "prediction_available_mask": prediction_available.unsqueeze(-1),
            "residual_score": residual_score.unsqueeze(-1),
            "anomaly_evidence": hard_anomaly_evidence.unsqueeze(-1),
            "soft_anomaly_evidence": soft_anomaly_evidence.unsqueeze(-1),
            "history_update_mask": update_mask.unsqueeze(-1),
            "final_hidden_state": next_hidden,
            "final_last_message": next_last,
            "final_history_available": next_available.unsqueeze(-1),
        }


def masked_clean_prediction_loss(
    predicted_message: torch.Tensor,
    target_message: torch.Tensor,
    prediction_mask: torch.Tensor,
    *,
    cosine_weight: float,
) -> Dict[str, torch.Tensor]:
    if predicted_message.shape != target_message.shape:
        raise ValueError("target_message must match predicted_message")
    if prediction_mask.shape != predicted_message.shape[:-1]:
        raise ValueError("prediction_mask shape does not match predictions")
    mask = torch.nan_to_num(prediction_mask.float()).clamp(0.0, 1.0)
    denominator = mask.sum().clamp_min(1.0)
    squared_error = (predicted_message - target_message.float()).pow(2).mean(
        dim=-1
    )
    cosine_error = 1.0 - F.cosine_similarity(
        predicted_message,
        target_message.float(),
        dim=-1,
        eps=1e-6,
    )
    mse = (squared_error * mask).sum() / denominator
    cosine = (cosine_error * mask).sum() / denominator
    total = mse + float(cosine_weight) * cosine
    return {"loss": total, "mse": mse, "cosine": cosine}
