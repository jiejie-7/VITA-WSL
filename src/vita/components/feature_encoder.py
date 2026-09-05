from __future__ import annotations

from types import SimpleNamespace
from typing import Tuple

import torch
import torch.nn as nn
from onpolicy.algorithms.utils.mlp import MLPBase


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
        self.mappo_base = None
        if self.recurrent:
            # Preserve the frozen canonical VITA encoder exactly.
            self.mlp = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )
        else:
            args = SimpleNamespace(
                use_feature_normalization=bool(feature_normalization),
                use_orthogonal=bool(orthogonal),
                use_ReLU=bool(use_relu),
                stacked_frames=1,
                layer_N=int(layer_n),
                hidden_size=int(hidden_dim),
            )
            # Use the exact MAPPO feed-forward base rather than maintaining a
            # numerically similar VITA copy.
            self.mappo_base = MLPBase(args, [int(input_dim)])
            self.mlp = None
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
        if self.recurrent:
            x = self.mlp(x)
        else:
            x = self.mappo_base(x)
        x = x.view(B, T, -1)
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
