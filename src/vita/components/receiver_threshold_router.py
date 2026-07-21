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
        topk_k: int = 0,
        diagnostic_topk_k: int = 3,
    ) -> None:
        super().__init__()
        self.enable = bool(enable)
        self.min_threshold = float(max(0.0, min(1.0, min_threshold)))
        self.max_threshold = float(max(self.min_threshold, min(1.0, max_threshold)))
        self.temperature = float(max(1e-4, temperature))
        self.topk_k = int(max(0, topk_k))
        self.diagnostic_topk_k = int(max(1, diagnostic_topk_k))
        self.threshold_mlp = nn.Sequential(
            nn.Linear(hidden_dim + 4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.threshold_mlp[-1].weight)
        nn.init.zeros_(self.threshold_mlp[-1].bias)

    @staticmethod
    def _build_topk_mask(
        scores: torch.Tensor,
        valid_mask: torch.Tensor,
        k: int,
    ) -> torch.Tensor:
        mask = torch.zeros_like(scores)
        if scores.numel() == 0 or k <= 0:
            return mask

        k_max = min(int(k), scores.size(1))
        if k_max <= 0:
            return mask

        valid_count = valid_mask.sum(dim=-1)
        masked_scores = scores.masked_fill(~valid_mask, float("-inf"))
        top_indices = torch.topk(masked_scores, k=k_max, dim=-1).indices
        keep_rank = (
            torch.arange(k_max, device=scores.device).view(1, k_max)
            < valid_count.clamp_max(k_max).unsqueeze(-1)
        )
        mask.scatter_(dim=-1, index=top_indices, src=keep_rank.to(mask.dtype))
        return mask * valid_mask.to(mask.dtype)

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
                "topk_hard_gate": full,
                "topk_st_gate": full,
                "topk_selected_count": zero.mean(),
                "topk_keep_rate": zero.mean(),
                "threshold_candidate_count": zero.mean(),
                "threshold_under_topk_rate": zero.mean(),
                "topk_mask_agreement": zero.mean(),
            }

        mean = (score * valid_f).sum(dim=-1, keepdim=True) / valid_count
        var = ((score - mean).pow(2) * valid_f).sum(dim=-1, keepdim=True) / valid_count
        density = valid_count / float(max(1, score.size(1)))
        uncertainty = (1.0 - self_conf).clamp(0.0, 1.0)
        router_in = torch.cat([receiver_context, uncertainty, mean, var, density], dim=-1)
        threshold_alpha = torch.sigmoid(self.threshold_mlp(router_in))
        threshold = self.min_threshold + threshold_alpha * (self.max_threshold - self.min_threshold)

        soft_gate = torch.sigmoid((score - threshold) / self.temperature).unsqueeze(-1) * recv_mask
        threshold_candidate_mask = valid_mask & (score >= threshold)
        hard_gate = threshold_candidate_mask.to(recv_mask.dtype).unsqueeze(-1) * recv_mask
        keep_rate_soft = soft_gate.squeeze(-1).sum(dim=-1, keepdim=True) / valid_count
        keep_rate_hard = hard_gate.squeeze(-1).sum(dim=-1, keepdim=True) / valid_count

        raw_valid_count = valid_f.sum(dim=-1, keepdim=True)
        active_receiver = (raw_valid_count > 0.0).to(score.dtype)
        active_count = active_receiver.sum().clamp_min(1.0)
        threshold_candidate_count = threshold_candidate_mask.sum(dim=-1, keepdim=True).to(score.dtype)
        target_topk_count = raw_valid_count.clamp_max(float(self.diagnostic_topk_k))
        threshold_under_topk = (
            threshold_candidate_count < target_topk_count
        ).to(score.dtype)

        all_topk_mask = self._build_topk_mask(
            score, valid_mask, self.diagnostic_topk_k
        )
        diagnostic_threshold_topk_mask = self._build_topk_mask(
            score, threshold_candidate_mask, self.diagnostic_topk_k
        )
        masks_equal = (
            (all_topk_mask - diagnostic_threshold_topk_mask).abs().sum(dim=-1, keepdim=True)
            < 0.5
        ).to(score.dtype)

        routing_k = self.topk_k if self.topk_k > 0 else score.size(1)
        routing_topk_mask = self._build_topk_mask(
            score, threshold_candidate_mask, routing_k
        )
        topk_hard_gate = routing_topk_mask.unsqueeze(-1) * recv_mask
        # Forward is hard and sparse; backward follows the smooth threshold gate.
        topk_st_gate = topk_hard_gate + soft_gate - soft_gate.detach()
        topk_selected_count = routing_topk_mask.sum(dim=-1, keepdim=True)
        topk_keep_rate = topk_selected_count / raw_valid_count.clamp_min(1.0)

        return {
            "threshold": threshold,
            "soft_gate": soft_gate,
            "hard_gate": hard_gate,
            "keep_rate_soft": keep_rate_soft,
            "keep_rate_hard": keep_rate_hard,
            "topk_hard_gate": topk_hard_gate,
            "topk_st_gate": topk_st_gate,
            "topk_selected_count": (
                topk_selected_count * active_receiver
            ).sum() / active_count,
            "topk_keep_rate": (
                topk_keep_rate * active_receiver
            ).sum() / active_count,
            "threshold_candidate_count": (
                threshold_candidate_count * active_receiver
            ).sum() / active_count,
            "threshold_under_topk_rate": (
                threshold_under_topk * active_receiver
            ).sum() / active_count,
            "topk_mask_agreement": (
                masks_equal * active_receiver
            ).sum() / active_count,
        }
