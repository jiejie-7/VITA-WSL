"""Predicted-risk peer logit cap with the existing defense warmup."""
from __future__ import annotations

import math

import torch


def risk_capped_logits(logits, node_risk, strength):
    strength = float(strength)
    if not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError('Key cap strength must be finite and in [0, 1]')
    # Exact bypass: an untrained risk predictor must not restrict initial communication.
    if strength == 0:
        return logits
    if logits.ndim != 3 or node_risk is None or node_risk.shape != (logits.shape[0], logits.shape[1] - 1, 1):
        raise ValueError('Expected receiver-token-head logits and receiver-peer node risk')
    safe = (1 - node_risk).clamp(1e-6, 1 - 1e-6)
    bound = logits[:, :1] + safe.log() - torch.log1p(-safe)
    capped = torch.minimum(logits[:, 1:], bound)
    peer = capped if strength == 1 else torch.lerp(logits[:, 1:], capped, strength)
    return torch.cat((logits[:, :1], peer), 1)
