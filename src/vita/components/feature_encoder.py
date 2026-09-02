from __future__ import annotations

from typing import Callable, Tuple

import torch
import torch.nn as nn


class FeatureEncoder(nn.Module):
    """MLP encoder with an optional GRU temporal backbone."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        *,
        recurrent: bool = True,
        feature_normalization: bool = True,
        orthogonal: bool = True,
        use_relu: bool = True,
        layer_n: int = 1,
    ):
        super().__init__()
        self.recurrent = bool(recurrent)
        self.feature_norm = None
        if self.recurrent:
            # Preserve the frozen canonical VITA encoder exactly.
            self.mlp = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )
        else:
            self.feature_norm = (
                nn.LayerNorm(input_dim) if feature_normalization else None
            )
            activation: Callable[[], nn.Module] = nn.ReLU if use_relu else nn.Tanh
            init_method = (
                nn.init.orthogonal_ if orthogonal else nn.init.xavier_uniform_
            )
            gain = nn.init.calculate_gain("relu" if use_relu else "tanh")

            def initialized_linear(in_features: int) -> nn.Linear:
                layer = nn.Linear(in_features, hidden_dim)
                init_method(layer.weight, gain=gain)
                nn.init.zeros_(layer.bias)
                return layer

            layers = [
                initialized_linear(input_dim),
                activation(),
                nn.LayerNorm(hidden_dim),
            ]
            for _ in range(max(0, int(layer_n))):
                layers.extend(
                    (
                        initialized_linear(hidden_dim),
                        activation(),
                        nn.LayerNorm(hidden_dim),
                    )
                )
            self.mlp = nn.Sequential(*layers)
        self.gru = (
            nn.GRU(hidden_dim, hidden_dim, batch_first=True)
            if self.recurrent
            else None
        )

    def forward(
        self,
        seq: torch.Tensor,
        hidden: torch.Tensor | None = None,
        masks: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            seq: [B, T, input_dim]
            hidden: optional initial hidden state [1, B, hidden_dim]
            masks: optional masks [B, 1] to reset hidden when episodes end
        """
        if seq.dim() == 2:
            seq = seq.unsqueeze(1)
        B, T, D = seq.shape
        x = seq.view(B * T, D)
        if self.feature_norm is not None:
            x = self.feature_norm(x)
        x = self.mlp(x).view(B, T, -1)
        if not self.recurrent:
            # Preserve the runner API without carrying temporal policy state.
            next_hidden = torch.zeros(
                1, B, x.size(-1), device=x.device, dtype=x.dtype
            )
            return x[:, -1], next_hidden
        if hidden is None:
            hidden = torch.zeros(1, B, self.gru.hidden_size, device=seq.device)
        if masks is not None:
            masks = masks.view(1, B, 1)
            hidden = hidden * masks
        out, next_hidden = self.gru(x, hidden)
        return out[:, -1], next_hidden
