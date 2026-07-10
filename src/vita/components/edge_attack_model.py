from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


class EdgeAttackModel(nn.Module):
    """Budgeted edge attacker over sender->receiver communication."""

    def __init__(
        self,
        *,
        enable: bool = False,
        drop_budget: float = 0.0,
        stale_budget: float = 0.0,
        perturb_budget: float = 0.0,
        perturb_scale: float = 0.25,
        node_boost: float = 0.5,
        jitter_std: float = 0.05,
    ) -> None:
        super().__init__()
        self.enable = bool(enable)
        self.drop_budget = float(max(0.0, min(1.0, drop_budget)))
        self.stale_budget = float(max(0.0, min(1.0, stale_budget)))
        self.perturb_budget = float(max(0.0, min(1.0, perturb_budget)))
        self.perturb_scale = float(max(0.0, perturb_scale))
        self.node_boost = float(max(0.0, node_boost))
        self.jitter_std = float(max(0.0, jitter_std))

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
        sender_messages: torch.Tensor,
        stale_messages: torch.Tensor,
        receiver_context: torch.Tensor,
        recv_mask: torch.Tensor,
        *,
        node_attack_mask: torch.Tensor | None = None,
        training: bool,
    ) -> Dict[str, torch.Tensor]:
        valid_mask = recv_mask.squeeze(-1) > 0.5
        zero_edge = torch.zeros(
            sender_messages.size(0),
            sender_messages.size(1),
            1,
            device=sender_messages.device,
            dtype=sender_messages.dtype,
        )
        if (not self.enable) or sender_messages.size(1) == 0:
            return {
                "attack_score": zero_edge,
                "drop_mask": zero_edge,
                "stale_mask": zero_edge,
                "perturb_mask": zero_edge,
                "attack_mask": zero_edge,
                "delta_msg": torch.zeros_like(sender_messages),
                "attacked_messages": sender_messages,
                "attacked_mask": recv_mask,
            }

        base_score = sender_messages.pow(2).mean(dim=-1)
        if node_attack_mask is not None:
            base_score = base_score + self.node_boost * node_attack_mask.squeeze(-1)
        ctx_scale = receiver_context.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        ctx_scale = ctx_scale / ctx_scale.mean().clamp_min(1e-6)
        base_score = base_score * ctx_scale
        if training and self.jitter_std > 0.0:
            base_score = base_score + torch.randn_like(base_score) * self.jitter_std
        base_score = base_score.masked_fill(~valid_mask, -1e9)

        remaining = valid_mask.clone()
        drop_mask = self._build_topk_mask(base_score, remaining, self.drop_budget).unsqueeze(-1)
        remaining = remaining & (drop_mask.squeeze(-1) < 0.5)
        stale_mask = self._build_topk_mask(base_score, remaining, self.stale_budget).unsqueeze(-1)
        remaining = remaining & (stale_mask.squeeze(-1) < 0.5)
        perturb_mask = self._build_topk_mask(base_score, remaining, self.perturb_budget).unsqueeze(-1)

        msg_scale = sender_messages.detach().std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-3)
        delta_msg = self.perturb_scale * msg_scale * torch.tanh(sender_messages) * perturb_mask

        attacked_messages = sender_messages + delta_msg
        attacked_messages = attacked_messages * (1.0 - stale_mask) + stale_messages * stale_mask
        attacked_messages = attacked_messages * (1.0 - drop_mask)
        attacked_mask = recv_mask * (1.0 - drop_mask)
        any_attack = torch.maximum(drop_mask, torch.maximum(stale_mask, perturb_mask))
        return {
            "attack_score": base_score.masked_fill(~valid_mask, 0.0).unsqueeze(-1),
            "drop_mask": drop_mask,
            "stale_mask": stale_mask,
            "perturb_mask": perturb_mask,
            "attack_mask": any_attack,
            "delta_msg": delta_msg,
            "attacked_messages": attacked_messages * attacked_mask,
            "attacked_mask": attacked_mask,
        }
