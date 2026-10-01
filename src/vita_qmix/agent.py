from __future__ import annotations

import torch
from torch import nn
from modules.agents.n_rnn_agent import NRNNAgent

from .communication import VITACommunication
from .events import gather_senders, transport


class VITAQAgent(nn.Module):
    def __init__(self, input_shape, args, cfg):
        super().__init__()
        self.args, self.cfg = args, cfg
        self.q_core = NRNNAgent(input_shape, args)
        self.communication = VITACommunication(cfg)
        self.context_projection = nn.Linear(args.rnn_hidden_dim, cfg.hidden_dim)
        # Bias-free delta projection preserves the exact no-communication/empty-neighbor limit.
        self.comm_projection = nn.Linear(cfg.hidden_dim, args.rnn_hidden_dim, bias=False)

    def init_hidden(self):
        return self.q_core.init_hidden()

    def forward(self, inputs, hidden, obs=None, data=None, prior=None, schedules=None,
                supervise=False, kind="seen_random_joint", override=None):
        local_q, hh = self.q_core(inputs, hidden)
        if not self.args.communication or schedules["comm"] <= 0:
            return local_q, hh, None, None
        b, n, _ = inputs.shape
        k = data["neighbor_ids"].shape[-1]
        messages = self.communication.encode(obs)
        received, received_mask, labels = transport(messages, data, kind, override)
        context = self.context_projection(hh).reshape(b * n, -1)
        valid = data["neighbor_mask"] * data["valid"].reshape(b, 1, 1, 1)
        received_mask = received_mask * data["valid"].reshape(b, 1, 1, 1)
        flatten = lambda tensor: tensor.reshape(b * n, k, tensor.shape[-1])
        supervision = {key: flatten(value) for key, value in labels.items()} if supervise else None
        loss_valid = data.get("loss_valid", data["valid"]).reshape(b, 1, 1, 1).expand(b, n, 1, 1).reshape(b * n, 1, 1)
        comm, diagnostics, aux = self.communication(context, flatten(received), flatten(valid),
                                                     flatten(received_mask), flatten(prior),
                                                     schedules["gate"], supervision, loss_valid)
        fused = self.communication.residual(context, comm, strength=schedules["comm"])
        delta = self.comm_projection(fused - context).reshape(b, n, -1)
        fused_h = hh + delta
        head_input = self.q_core.layer_norm(fused_h) if getattr(self.args, "use_layer_norm", False) else fused_h
        q = self.q_core.fc2(head_input)
        diagnostics = {key: value.reshape(b, n, k, -1) for key, value in diagnostics.items()}
        diagnostics["received_mask"] = received_mask
        return q, hh, diagnostics, aux
