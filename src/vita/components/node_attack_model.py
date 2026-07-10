from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


class NodeAttackModel(nn.Module):
    """Budgeted sender-side latent attack used by the V1 joint node/link protocol.

    This first version is intentionally simple: it does not learn an adversary yet.
    Instead, it selects a budgeted subset of senders using a saliency-biased score
    and perturbs their latent features before message encoding.
    """

    def __init__(
        self,
        *,
        enable: bool = False,
        attack_budget: float = 0.0,
        perturb_scale: float = 0.25,
        jitter_std: float = 0.05,
    ) -> None:
        super().__init__()
        self.enable = bool(enable)
        self.attack_budget = float(max(0.0, min(1.0, attack_budget)))
        self.perturb_scale = float(max(0.0, perturb_scale))
        self.jitter_std = float(max(0.0, jitter_std))

    @staticmethod
    def _normalize_scores(scores: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        valid = valid_mask.float()
        masked = scores * valid
        min_v = masked.masked_fill(valid < 0.5, 1e9).min(dim=1, keepdim=True).values
        max_v = masked.max(dim=1, keepdim=True).values
        span = (max_v - min_v).clamp_min(1e-6)
        norm = (scores - min_v) / span
        return norm.clamp(0.0, 1.0) * valid

    @staticmethod
    def _build_topk_mask(scores: torch.Tensor, valid_mask: torch.Tensor, budget: float) -> torch.Tensor:
        B, K = scores.shape
        out = torch.zeros_like(scores)
        if K == 0 or budget <= 0.0:
            return out
        valid = valid_mask > 0.5
        valid_count = valid.sum(dim=1)
        k_values = torch.ceil(valid_count.float() * float(budget)).long()
        k_values = torch.minimum(k_values, valid_count)
        if B == 0:
            return out
        k_max = int(k_values.max().item())
        if k_max <= 0:
            return out

        masked_scores = scores.masked_fill(~valid, float("-inf"))
        top_idx = torch.topk(masked_scores, k=k_max, dim=1).indices
        keep_rank = torch.arange(k_max, device=scores.device).view(1, k_max) < k_values.unsqueeze(1)
        out.scatter_(1, top_idx, keep_rank.to(out.dtype))
        return out * valid.to(out.dtype)

    def forward(
        self,
        sender_feat: torch.Tensor,
        sender_mask: torch.Tensor,
        *,
        training: bool,
    ) -> Dict[str, torch.Tensor]:
        valid_mask = sender_mask.squeeze(-1) > 0.5
        zero_score = torch.zeros(
            sender_feat.size(0),
            sender_feat.size(1),
            1,
            device=sender_feat.device,
            dtype=sender_feat.dtype,
        )
        if (not self.enable) or self.attack_budget <= 0.0 or sender_feat.size(1) == 0:
            return {
                "attack_score": zero_score,
                "attack_mask": zero_score,
                "delta_feat": torch.zeros_like(sender_feat),
                "attacked_feat": sender_feat,
            }

        score = sender_feat.pow(2).mean(dim=-1)
        score = self._normalize_scores(score, valid_mask)
        if training and self.jitter_std > 0.0:
            score = (score + torch.randn_like(score) * self.jitter_std).clamp(0.0, 1.0)
            score = score * valid_mask.float()

        attack_mask = self._build_topk_mask(score, valid_mask, self.attack_budget).unsqueeze(-1)
        feat_scale = sender_feat.detach().std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-3)
        direction = torch.tanh(sender_feat)
        delta_feat = self.perturb_scale * feat_scale * direction * attack_mask
        attacked_feat = sender_feat + delta_feat
        attacked_feat = attacked_feat * sender_mask + sender_feat * (1.0 - sender_mask)
        return {
            "attack_score": score.unsqueeze(-1),
            "attack_mask": attack_mask,
            "delta_feat": delta_feat,
            "attacked_feat": attacked_feat,
        }
