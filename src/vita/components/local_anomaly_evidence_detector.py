from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class LocalAnomalyEvidenceDetectorConfig:
    message_dim: int = 128
    message_hidden_dim: int = 64
    receiver_context_dim: int = 128
    context_hidden_dim: int = 32
    hidden_dim: int = 32
    recurrent: bool = True
    use_receiver_context: bool = True
    eps: float = 1e-6


class LocalAnomalyEvidenceDetector(nn.Module):
    """Predict local anomaly evidence without access to source labels.

    Every receiver-sender pair is processed independently. The detector only
    receives the delivered message, the local receiver context, availability
    masks, and its own recurrent state.
    """

    def __init__(
        self,
        cfg: LocalAnomalyEvidenceDetectorConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg or LocalAnomalyEvidenceDetectorConfig()
        self._validate_config()

        self.message_encoder = nn.Sequential(
            nn.Linear(int(self.cfg.message_dim), int(self.cfg.message_hidden_dim)),
            nn.SiLU(),
        )
        feature_dim = int(self.cfg.message_hidden_dim)
        if self.cfg.use_receiver_context:
            self.context_encoder = nn.Sequential(
                nn.Linear(
                    int(self.cfg.receiver_context_dim),
                    int(self.cfg.context_hidden_dim),
                ),
                nn.LayerNorm(int(self.cfg.context_hidden_dim)),
                nn.SiLU(),
            )
            feature_dim += int(self.cfg.context_hidden_dim)
        else:
            self.context_encoder = None

        hidden_dim = int(self.cfg.hidden_dim)
        if self.cfg.recurrent:
            self.temporal_encoder = nn.GRUCell(feature_dim, hidden_dim)
        else:
            self.temporal_encoder = nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
            )
        self.anomaly_head = nn.Linear(hidden_dim, 1)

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
        if float(self.cfg.eps) <= 0.0:
            raise ValueError("eps must be positive")

    @staticmethod
    def _check_mask_shape(
        name: str,
        value: torch.Tensor,
        reference: torch.Tensor,
    ) -> None:
        if value.shape != reference.shape[:-1]:
            raise ValueError(
                f"{name} must have shape {tuple(reference.shape[:-1])}, "
                f"got {tuple(value.shape)}"
            )

    def _receiver_features(
        self,
        receiver_context: torch.Tensor | None,
        received_message: torch.Tensor,
    ) -> torch.Tensor | None:
        if not self.cfg.use_receiver_context:
            return None
        if receiver_context is None:
            raise ValueError(
                "receiver_context is required when use_receiver_context=True"
            )
        expected_local = (
            received_message.size(0),
            received_message.size(1),
            received_message.size(3),
            int(self.cfg.receiver_context_dim),
        )
        expected_expanded = (
            received_message.size(0),
            received_message.size(1),
            received_message.size(2),
            received_message.size(3),
            int(self.cfg.receiver_context_dim),
        )
        if receiver_context.shape == expected_local:
            receiver_context = receiver_context.unsqueeze(2).expand(
                -1, -1, received_message.size(2), -1, -1
            )
        elif receiver_context.shape != expected_expanded:
            raise ValueError(
                "receiver_context must have shape "
                f"{expected_local} or {expected_expanded}, got "
                f"{tuple(receiver_context.shape)}"
            )
        context = torch.nan_to_num(
            receiver_context.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        return self.context_encoder(context)

    def forward(
        self,
        received_message: torch.Tensor,
        receiver_context: torch.Tensor | None,
        valid_edge_mask: torch.Tensor,
        drop_mask: torch.Tensor | None = None,
        initial_hidden_state: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        if received_message.ndim != 5:
            raise ValueError(
                "received_message must have shape "
                "[batch, time, sender, receiver, message_dim]"
            )
        if received_message.size(-1) != int(self.cfg.message_dim):
            raise ValueError(
                f"expected message_dim={self.cfg.message_dim}, "
                f"got {received_message.size(-1)}"
            )
        self._check_mask_shape(
            "valid_edge_mask", valid_edge_mask, received_message
        )
        if drop_mask is None:
            drop_mask = torch.zeros_like(valid_edge_mask)
        self._check_mask_shape("drop_mask", drop_mask, received_message)

        messages = torch.nan_to_num(
            received_message.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        valid = torch.nan_to_num(
            valid_edge_mask.float(), nan=0.0, posinf=1.0, neginf=0.0
        ).clamp(0.0, 1.0)
        dropped = (
            torch.nan_to_num(
                drop_mask.float(), nan=0.0, posinf=1.0, neginf=0.0
            ).clamp(0.0, 1.0)
            * valid
        )
        observed = valid * (1.0 - dropped)

        message_features = self.message_encoder(messages)
        context_features = self._receiver_features(
            receiver_context, received_message
        )
        if context_features is not None:
            features = torch.cat((message_features, context_features), dim=-1)
        else:
            features = message_features

        batch_size, time_steps, sender_count, receiver_count, _ = features.shape
        hidden_shape = (
            batch_size,
            sender_count,
            receiver_count,
            int(self.cfg.hidden_dim),
        )
        if initial_hidden_state is None:
            hidden = features.new_zeros(hidden_shape)
        else:
            hidden = torch.nan_to_num(
                initial_hidden_state.float(), nan=0.0, posinf=0.0, neginf=0.0
            )
            if hidden.shape != hidden_shape:
                raise ValueError(
                    f"initial_hidden_state must have shape {hidden_shape}, "
                    f"got {tuple(hidden.shape)}"
                )

        logits = []
        hidden_states = []
        pair_count = batch_size * sender_count * receiver_count
        for time_index in range(time_steps):
            feature_t = features[:, time_index]
            observed_t = observed[:, time_index]
            if self.cfg.recurrent:
                candidate = self.temporal_encoder(
                    feature_t.reshape(pair_count, -1),
                    hidden.reshape(pair_count, int(self.cfg.hidden_dim)),
                ).reshape(hidden_shape)
                hidden = torch.where(
                    (observed_t > 0.5).unsqueeze(-1),
                    candidate,
                    hidden,
                )
                representation = hidden
            else:
                representation = self.temporal_encoder(
                    feature_t.reshape(pair_count, -1)
                ).reshape(hidden_shape)
                representation = representation * observed_t.unsqueeze(-1)
            logit_t = self.anomaly_head(representation).squeeze(-1)
            logits.append(logit_t)
            hidden_states.append(hidden)

        anomaly_logits = torch.stack(logits, dim=1)
        anomaly_probability = torch.sigmoid(anomaly_logits).clamp(
            float(self.cfg.eps), 1.0 - float(self.cfg.eps)
        )
        return {
            "anomaly_logits": anomaly_logits,
            "anomaly_probability": anomaly_probability,
            "observed_edge_mask": observed,
            "drop_unavailable_mask": dropped,
            "hidden_states": torch.stack(hidden_states, dim=1),
            "final_hidden_state": hidden,
        }


@dataclass(frozen=True)
class PredictiveResidualAnomalyDetectorConfig:
    message_dim: int = 128
    residual_hidden_dim: int = 64
    receiver_context_dim: int = 128
    context_hidden_dim: int = 32
    hidden_dim: int = 32
    recurrent: bool = True
    initial_anomaly_probability: float = 0.2
    eps: float = 1e-6


class PredictiveResidualAnomalyDetector(nn.Module):
    """Detect anomalies from local prediction errors, not raw message norms."""

    def __init__(
        self,
        cfg: PredictiveResidualAnomalyDetectorConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg or PredictiveResidualAnomalyDetectorConfig()
        self._validate_config()
        self.residual_encoder = nn.Sequential(
            nn.Linear(self.cfg.message_dim, self.cfg.residual_hidden_dim),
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
        feature_dim = (
            self.cfg.residual_hidden_dim + self.cfg.context_hidden_dim + 1
        )
        if self.cfg.recurrent:
            self.temporal_encoder = nn.GRUCell(feature_dim, self.cfg.hidden_dim)
        else:
            self.temporal_encoder = nn.Sequential(
                nn.Linear(feature_dim, self.cfg.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.cfg.hidden_dim, self.cfg.hidden_dim),
                nn.SiLU(),
            )
        self.anomaly_head = nn.Linear(self.cfg.hidden_dim, 1)
        prior = float(self.cfg.initial_anomaly_probability)
        self.register_buffer(
            "burn_in_logit",
            torch.tensor(torch.logit(torch.tensor(prior)).item()),
        )

    def _validate_config(self) -> None:
        for name in (
            "message_dim",
            "residual_hidden_dim",
            "receiver_context_dim",
            "context_hidden_dim",
            "hidden_dim",
        ):
            if int(getattr(self.cfg, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0.0 < float(self.cfg.initial_anomaly_probability) < 1.0:
            raise ValueError("initial_anomaly_probability must be in (0, 1)")
        if float(self.cfg.eps) <= 0.0:
            raise ValueError("eps must be positive")

    def _context_features(
        self,
        receiver_context: torch.Tensor,
        received_message: torch.Tensor,
    ) -> torch.Tensor:
        expected_local = (
            received_message.size(0),
            received_message.size(1),
            received_message.size(3),
            self.cfg.receiver_context_dim,
        )
        expected_expanded = (
            received_message.size(0),
            received_message.size(1),
            received_message.size(2),
            received_message.size(3),
            self.cfg.receiver_context_dim,
        )
        if receiver_context.shape == expected_local:
            receiver_context = receiver_context.unsqueeze(2).expand(
                -1, -1, received_message.size(2), -1, -1
            )
        elif receiver_context.shape != expected_expanded:
            raise ValueError("receiver_context has invalid shape")
        context = torch.nan_to_num(
            receiver_context.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        return self.context_encoder(context)

    def forward(
        self,
        received_message: torch.Tensor,
        predicted_message: torch.Tensor,
        receiver_context: torch.Tensor,
        valid_edge_mask: torch.Tensor,
        drop_mask: torch.Tensor,
        prediction_available_mask: torch.Tensor,
        initial_hidden_state: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        if received_message.ndim != 5:
            raise ValueError("received_message must be rank five")
        if predicted_message.shape != received_message.shape:
            raise ValueError("predicted_message must match received_message")
        for name, mask in (
            ("valid_edge_mask", valid_edge_mask),
            ("drop_mask", drop_mask),
            ("prediction_available_mask", prediction_available_mask),
        ):
            if mask.shape != received_message.shape[:-1]:
                raise ValueError(f"{name} has invalid shape")

        received = torch.nan_to_num(received_message.float())
        predicted = torch.nan_to_num(predicted_message.float())
        valid = torch.nan_to_num(valid_edge_mask.float()).clamp(0.0, 1.0)
        dropped = torch.nan_to_num(drop_mask.float()).clamp(0.0, 1.0) * valid
        available = (
            torch.nan_to_num(prediction_available_mask.float()).clamp(0.0, 1.0)
            * valid
            * (1.0 - dropped)
        )
        residual = received - predicted
        cosine_deviation = (
            1.0
            - F.cosine_similarity(
                received,
                predicted,
                dim=-1,
                eps=float(self.cfg.eps),
            )
        ).unsqueeze(-1)
        features = torch.cat(
            (
                self.residual_encoder(residual),
                cosine_deviation,
                self._context_features(receiver_context, received_message),
            ),
            dim=-1,
        )

        batch, time, sender, receiver, _ = features.shape
        hidden_shape = (batch, sender, receiver, self.cfg.hidden_dim)
        if initial_hidden_state is None:
            hidden = features.new_zeros(hidden_shape)
        else:
            hidden = initial_hidden_state.float()
            if hidden.shape != hidden_shape:
                raise ValueError("initial_hidden_state has invalid shape")

        pair_count = batch * sender * receiver
        logits = []
        hidden_states = []
        for time_index in range(time):
            feature_t = features[:, time_index]
            available_t = available[:, time_index]
            if self.cfg.recurrent:
                candidate = self.temporal_encoder(
                    feature_t.reshape(pair_count, -1),
                    hidden.reshape(pair_count, self.cfg.hidden_dim),
                ).reshape(hidden_shape)
                hidden = torch.where(
                    (available_t > 0.5).unsqueeze(-1), candidate, hidden
                )
                representation = hidden
            else:
                representation = self.temporal_encoder(
                    feature_t.reshape(pair_count, -1)
                ).reshape(hidden_shape)
            logit = self.anomaly_head(representation).squeeze(-1)
            logit = torch.where(
                available_t > 0.5,
                logit,
                self.burn_in_logit.expand_as(logit),
            )
            logits.append(logit)
            hidden_states.append(hidden)

        anomaly_logits = torch.stack(logits, dim=1)
        return {
            "anomaly_logits": anomaly_logits,
            "anomaly_probability": torch.sigmoid(anomaly_logits).clamp(
                float(self.cfg.eps), 1.0 - float(self.cfg.eps)
            ),
            "evidence_mask": available,
            "burn_in_mask": valid * (1.0 - dropped) * (1.0 - available),
            "residual": residual,
            "cosine_deviation": cosine_deviation.squeeze(-1),
            "hidden_states": torch.stack(hidden_states, dim=1),
            "final_hidden_state": hidden,
        }


def masked_anomaly_bce_loss(
    anomaly_logits: torch.Tensor,
    anomaly_label: torch.Tensor,
    observed_edge_mask: torch.Tensor,
) -> torch.Tensor:
    """Binary anomaly loss over locally observed edges only."""

    if anomaly_logits.shape != anomaly_label.shape:
        raise ValueError("anomaly_label must match anomaly_logits")
    if anomaly_logits.shape != observed_edge_mask.shape:
        raise ValueError("observed_edge_mask must match anomaly_logits")
    target = torch.nan_to_num(
        anomaly_label.float(), nan=0.0, posinf=1.0, neginf=0.0
    ).clamp(0.0, 1.0)
    mask = torch.nan_to_num(
        observed_edge_mask.float(), nan=0.0, posinf=1.0, neginf=0.0
    ).clamp(0.0, 1.0)
    per_edge = F.binary_cross_entropy_with_logits(
        anomaly_logits.float(), target, reduction="none"
    )
    return (per_edge * mask).sum() / mask.sum().clamp_min(1.0)
