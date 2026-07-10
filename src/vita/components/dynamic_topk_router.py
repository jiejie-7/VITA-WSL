from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


class DynamicTopKRouter(nn.Module):
    """Receiver-adaptive dynamic top-k selector.

    Training uses a soft mask for aggregation and an auxiliary budget loss;
    evaluation uses a hard top-k mask.
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        enable: bool = False,
        min_k: int = 1,
        max_k: int = 3,
        tau: float = 0.25,
    ) -> None:
        super().__init__()
        self.enable = bool(enable)
        self.min_k = int(max(1, min_k))
        self.max_k = int(max(self.min_k, max_k))
        self.tau = float(max(1e-4, tau))
        self.budget_mlp = nn.Sequential(
            nn.Linear(hidden_dim + 4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.budget_mlp[-1].weight)
        nn.init.zeros_(self.budget_mlp[-1].bias)

    def _build_hard_topk_mask(self, scores: torch.Tensor, valid_mask: torch.Tensor, k_values: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(scores)
        if scores.numel() == 0:
            return out

        valid_count = valid_mask.sum(dim=1)
        clamped_k = k_values.view(-1).long().clamp_min(1)
        clamped_k = torch.minimum(clamped_k, valid_count.clamp_min(1))
        clamped_k = torch.where(valid_count > 0, clamped_k, torch.zeros_like(clamped_k))
        k_max = int(clamped_k.max().item()) if clamped_k.numel() > 0 else 0
        if k_max <= 0:
            return out

        masked_scores = scores.masked_fill(~valid_mask, float("-inf"))
        top_idx = torch.topk(masked_scores, k=k_max, dim=1).indices
        keep_rank = torch.arange(k_max, device=scores.device).view(1, k_max) < clamped_k.unsqueeze(1)
        out.scatter_(1, top_idx, keep_rank.to(out.dtype))
        return out * valid_mask.to(out.dtype)

    def _threshold_from_hard_mask(self, scores: torch.Tensor, hard_mask: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        masked = scores.masked_fill(~(hard_mask > 0.5), 1e9)
        threshold = masked.min(dim=1, keepdim=True).values
        fallback = scores.masked_fill(~valid_mask, 0.0).max(dim=1, keepdim=True).values
        threshold = torch.where(torch.isfinite(threshold), threshold, fallback)
        return threshold

    def forward(
        self,
        self_conf: torch.Tensor,
        receiver_context: torch.Tensor,
        node_keep: torch.Tensor,
        edge_keep: torch.Tensor,
        recv_mask: torch.Tensor,
        *,
        training: bool,
    ) -> Dict[str, torch.Tensor]:
        valid_mask = recv_mask.squeeze(-1) > 0.5
        score = (node_keep * edge_keep).squeeze(-1)
        if (not self.enable) or score.size(1) == 0:
            full = recv_mask.clone()
            count = recv_mask.squeeze(-1).sum(dim=-1, keepdim=True)
            return {
                "budget_soft": torch.ones_like(count),
                "desired_k": count,
                "soft_mask": full,
                "hard_mask": full,
                "selected_soft_k": count,
                "selected_hard_k": count,
            }

        valid_f = valid_mask.float()
        valid_count = valid_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mean = (score * valid_f).sum(dim=-1, keepdim=True) / valid_count
        var = ((score - mean).pow(2) * valid_f).sum(dim=-1, keepdim=True) / valid_count
        density = valid_count / float(max(1, score.size(1)))
        uncertainty = (1.0 - self_conf).clamp(0.0, 1.0)
        router_in = torch.cat([receiver_context, uncertainty, mean, var, density], dim=-1)
        budget_soft = torch.sigmoid(self.budget_mlp(router_in))

        max_valid = torch.minimum(valid_count, torch.full_like(valid_count, float(self.max_k)))
        min_valid = torch.minimum(max_valid, torch.full_like(valid_count, float(self.min_k)))
        desired_k = min_valid + budget_soft * (max_valid - min_valid)
        hard_k = desired_k.round().clamp_min(1.0)
        hard_mask = self._build_hard_topk_mask(score, valid_mask, hard_k).unsqueeze(-1) * recv_mask
        threshold = self._threshold_from_hard_mask(score, hard_mask.squeeze(-1), valid_mask).detach()
        soft_mask = torch.sigmoid((score - threshold) / self.tau).unsqueeze(-1) * recv_mask
        selected_soft_k = soft_mask.squeeze(-1).sum(dim=-1, keepdim=True)
        selected_hard_k = hard_mask.squeeze(-1).sum(dim=-1, keepdim=True)

        return {
            "budget_soft": budget_soft,
            "desired_k": desired_k,
            "soft_mask": soft_mask if training else hard_mask,
            "hard_mask": hard_mask,
            "selected_soft_k": selected_soft_k,
            "selected_hard_k": selected_hard_k,
        }
