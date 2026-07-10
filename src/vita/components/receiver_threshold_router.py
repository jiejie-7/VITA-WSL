from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


class ReceiverThresholdRouter(nn.Module):
    """Receiver-adaptive soft threshold over sender scores.

    The router predicts a receiver-specific threshold tau_i from the receiver
    context and uncertainty statistics, then applies a smooth gate
    sigmoid((score_ij - tau_i) / T) to each incoming sender j.
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        enable: bool = False,
        min_threshold: float = 0.2,
        max_threshold: float = 0.9,
        temperature: float = 0.1,
    ) -> None:
        super().__init__()
        self.enable = bool(enable)
        self.min_threshold = float(max(0.0, min(1.0, min_threshold)))
        self.max_threshold = float(max(self.min_threshold, min(1.0, max_threshold)))
        self.temperature = float(max(1e-4, temperature))
        self.threshold_mlp = nn.Sequential(
            nn.Linear(hidden_dim + 4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.threshold_mlp[-1].weight)
        nn.init.zeros_(self.threshold_mlp[-1].bias)

    def forward(
        self,
        self_conf: torch.Tensor,
        receiver_context: torch.Tensor,
        node_keep: torch.Tensor,
        edge_keep: torch.Tensor,
        recv_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        valid_mask = recv_mask.squeeze(-1) > 0.5
        score = (node_keep * edge_keep).squeeze(-1).clamp(0.0, 1.0)

        valid_f = valid_mask.float()
        valid_count = valid_f.sum(dim=-1, keepdim=True).clamp_min(1.0)

        if (not self.enable) or score.size(1) == 0:
            full = recv_mask.clone()
            zero = torch.zeros_like(valid_count)
            keep_rate = full.squeeze(-1).sum(dim=-1, keepdim=True) / valid_count
            return {
                "threshold": zero,
                "soft_gate": full,
                "hard_gate": full,
                "keep_rate_soft": keep_rate,
                "keep_rate_hard": keep_rate,
            }

        mean = (score * valid_f).sum(dim=-1, keepdim=True) / valid_count
        var = ((score - mean).pow(2) * valid_f).sum(dim=-1, keepdim=True) / valid_count
        density = valid_count / float(max(1, score.size(1)))
        uncertainty = (1.0 - self_conf).clamp(0.0, 1.0)
        router_in = torch.cat([receiver_context, uncertainty, mean, var, density], dim=-1)
        threshold_alpha = torch.sigmoid(self.threshold_mlp(router_in))
        threshold = self.min_threshold + threshold_alpha * (self.max_threshold - self.min_threshold)

        soft_gate = torch.sigmoid((score - threshold) / self.temperature).unsqueeze(-1) * recv_mask
        hard_gate = (score >= threshold).to(recv_mask.dtype).unsqueeze(-1) * recv_mask
        keep_rate_soft = soft_gate.squeeze(-1).sum(dim=-1, keepdim=True) / valid_count
        keep_rate_hard = hard_gate.squeeze(-1).sum(dim=-1, keepdim=True) / valid_count

        return {
            "threshold": threshold,
            "soft_gate": soft_gate,
            "hard_gate": hard_gate,
            "keep_rate_soft": keep_rate_soft,
            "keep_rate_hard": keep_rate_hard,
        }
