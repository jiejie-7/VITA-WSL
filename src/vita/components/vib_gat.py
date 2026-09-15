from __future__ import annotations

from typing import Tuple

import math
import torch
import torch.nn as nn


class VIBGATLayer(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        latent_dim: int,
        kl_beta: float,
        bias_coef: float,
        kl_free_bits: float = 0.0,
        attention_only: bool = False,
        trust_attention_mode: str = "legacy_coupled",
    ):
        super().__init__()
        self.pre_norm = nn.LayerNorm(hidden_dim)
        self.to_mu = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.to_logvar = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.direct_latent = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.post_norm = nn.LayerNorm(latent_dim)
        self.message_decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.message_norm = nn.LayerNorm(hidden_dim)
        self.query_proj = nn.Linear(hidden_dim, latent_dim)
        self.key_proj = nn.Linear(latent_dim, latent_dim)
        self.value_proj = nn.Linear(latent_dim, latent_dim)
        self.out_proj = nn.Linear(latent_dim, hidden_dim)
        self.bias_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.bias_coef = bias_coef
        self.kl_beta = kl_beta
        self.kl_free_bits = float(kl_free_bits)
        self.logvar_min = -8.0
        self.logvar_max = 4.0
        self.attention_only = bool(attention_only)
        self.trust_attention_mode = str(trust_attention_mode).strip().lower()
        valid_modes = {"legacy_coupled", "decoupled_value_gate"}
        if self.trust_attention_mode not in valid_modes:
            raise ValueError(
                "trust_attention_mode must be one of "
                f"{sorted(valid_modes)}, got {trust_attention_mode!r}"
            )

    def encode_messages(
        self,
        neighbor_feat: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        *,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        norm_neighbors = self.pre_norm(neighbor_feat)

        if self.attention_only:
            messages = self.direct_latent(norm_neighbors)
            kl_raw = torch.zeros(1, device=neighbor_feat.device, dtype=neighbor_feat.dtype)
            kl_scaled = torch.zeros(1, device=neighbor_feat.device, dtype=neighbor_feat.dtype)
            uncertainty = torch.zeros((*messages.shape[:2], 1), device=neighbor_feat.device, dtype=neighbor_feat.dtype)
            return self.post_norm(messages), kl_scaled, kl_raw, uncertainty

        mu = self.to_mu(norm_neighbors)
        logvar = self.to_logvar(norm_neighbors)
        logvar = logvar.clamp(min=self.logvar_min, max=self.logvar_max)
        if deterministic:
            messages = mu
        else:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            messages = mu + eps * std
        messages = self.post_norm(messages)

        kl_per_edge = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1)
        if valid_mask is None:
            edge_mask = torch.ones_like(kl_per_edge)
        else:
            edge_mask = torch.nan_to_num(valid_mask.squeeze(-1), nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)
        denom = edge_mask.sum().clamp_min(1.0)
        kl_raw = (kl_per_edge * edge_mask).sum() / denom
        kl_raw = kl_raw / math.log(2.0)
        if self.kl_free_bits > 0.0:
            kl_for_loss = torch.clamp(kl_raw - self.kl_free_bits, min=0.0)
        else:
            kl_for_loss = kl_raw
        kl_scaled = self.kl_beta * kl_for_loss
        uncertainty = torch.mean(torch.exp(logvar), dim=-1, keepdim=True)
        return messages, kl_scaled, kl_raw, uncertainty

    def encode_mean_latent(self, neighbor_feat: torch.Tensor) -> torch.Tensor:
        norm_neighbors = self.pre_norm(neighbor_feat)
        if self.attention_only:
            return self.post_norm(self.direct_latent(norm_neighbors))
        return self.post_norm(self.to_mu(norm_neighbors))

    def decode_messages(self, messages: torch.Tensor) -> torch.Tensor:
        feat = self.message_decoder(messages)
        feat = self.message_norm(feat)
        return feat

    def aggregate_messages(
        self,
        self_feat: torch.Tensor,
        recv_messages: torch.Tensor,
        trust_mask: torch.Tensor,
        comm_mask: torch.Tensor,
        recv_features: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        self_token_logit: torch.Tensor | None = None,
        return_debug: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if recv_features is None:
            recv_features = self.decode_messages(recv_messages)

        query = self.query_proj(self_feat).unsqueeze(1)
        keys = self.key_proj(recv_messages)
        values = self.value_proj(recv_messages)

        attn_logits = torch.matmul(query, keys.transpose(-2, -1)).squeeze(1) / (keys.size(-1) ** 0.5)
        self_context = self_feat.unsqueeze(1).expand(-1, recv_features.size(1), -1)
        bias_input = torch.cat([self_context, recv_features], dim=-1)
        bias = self.bias_mlp(bias_input).squeeze(-1)
        attn_logits = attn_logits + self.bias_coef * bias

        if self.trust_attention_mode == "legacy_coupled":
            trust_mask = torch.nan_to_num(
                trust_mask, nan=1e-6, posinf=1.0, neginf=1e-6
            ).clamp(min=1e-6, max=1.0)
            attn_logits = attn_logits + torch.log(trust_mask.squeeze(-1))
            neighbor_mask = torch.nan_to_num(
                comm_mask.squeeze(-1), nan=0.0, posinf=0.0, neginf=0.0
            ).clamp(0.0, 1.0)
        else:
            if valid_mask is None:
                raise ValueError(
                    "valid_mask is required when trust_attention_mode="
                    "'decoupled_value_gate'"
                )
            neighbor_mask = torch.nan_to_num(
                valid_mask.squeeze(-1), nan=0.0, posinf=0.0, neginf=0.0
            ).clamp(0.0, 1.0)

        attn_logits = attn_logits.masked_fill(neighbor_mask < 1e-6, -1e9)
        if self_token_logit is None:
            attn_weights = torch.softmax(attn_logits, dim=-1)
            attn_weights = attn_weights * neighbor_mask
            norm = attn_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            attn_weights = attn_weights / norm
            self_attention_weight = torch.zeros_like(norm)
        else:
            if self_token_logit.shape != (self_feat.size(0), 1):
                raise ValueError("self_token_logit must have shape [batch, 1]")
            joint_logits = torch.cat((self_token_logit, attn_logits), dim=-1)
            joint_weights = torch.softmax(joint_logits, dim=-1)
            self_attention_weight = joint_weights[:, :1]
            attn_weights = joint_weights[:, 1:] * neighbor_mask
        attn_weights = attn_weights.unsqueeze(-2)
        edge_attention_weight = attn_weights.squeeze(-2).unsqueeze(-1)
        value_gate = torch.nan_to_num(
            comm_mask, nan=0.0, posinf=1.0, neginf=0.0
        ).clamp(0.0, 1.0)
        weighted_values = values * value_gate
        context = torch.matmul(attn_weights, weighted_values).squeeze(-2)
        comm_feat = self.out_proj(context)
        # Softmax over a fully masked neighborhood is uniform, then renormalized
        # against a 1e-6 floor. Without this guard, isolated agents still receive
        # `out_proj.bias` as a fake communication feature.
        has_neighbor = neighbor_mask.sum(dim=-1, keepdim=True) > 0.5
        comm_feat = comm_feat * has_neighbor.to(comm_feat.dtype)
        if return_debug:
            edge_final_contribution = edge_attention_weight * value_gate
            edge_value_contribution = (
                edge_attention_weight * weighted_values
            ).norm(dim=-1, keepdim=True)
            attention_entropy = -(
                edge_attention_weight.squeeze(-1)
                * torch.log(edge_attention_weight.squeeze(-1).clamp_min(1e-8))
            ).sum(dim=-1, keepdim=True)
            if self_token_logit is not None:
                attention_entropy = attention_entropy - (
                    self_attention_weight
                    * torch.log(self_attention_weight.clamp_min(1e-8))
                )
            return comm_feat, {
                "edge_attention_weight": edge_attention_weight,
                "edge_final_contribution": edge_final_contribution,
                "edge_value_contribution": edge_value_contribution,
                "self_attention_weight": self_attention_weight,
                "attention_entropy_per_receiver": attention_entropy,
            }
        return comm_feat
