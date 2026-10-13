from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from modules.agents.n_rnn_agent import NRNNAgent

from .communication import VITACommunication
from .events import gather_senders, transport


class VITAQAgent(nn.Module):
    def __init__(self, input_shape, args, cfg):
        super().__init__()
        self.args, self.cfg = args, cfg
        self.q_core = NRNNAgent(input_shape, args)
        self.message_input_dim = input_shape if args.comm_input == "augmented" else cfg.obs_dim
        self.message_dim = cfg.hidden_dim
        self.communication = VITACommunication(cfg, self.message_input_dim)
        self.context_projection = nn.Linear(args.rnn_hidden_dim, cfg.hidden_dim)
        # Bias-free delta projection preserves the exact no-communication/empty-neighbor limit.
        self.comm_projection = nn.Linear(cfg.hidden_dim, args.rnn_hidden_dim, bias=False)
        if args.comm_fusion == "concat":
            self.comm_q_head = nn.Sequential(
                nn.Linear(2 * args.rnn_hidden_dim, args.rnn_hidden_dim),
                nn.ReLU(),
                nn.Linear(args.rnn_hidden_dim, args.n_actions, bias=False),
            )
            for parameter in self.communication.residual.parameters():
                parameter.requires_grad_(False)

    def init_hidden(self):
        return self.q_core.init_hidden()

    def communication_architecture(self):
        return dict(message_input=self.args.comm_input, message_input_dim=self.message_input_dim,
                    fusion=self.args.comm_fusion)

    def _fuse_q(self, local_q, hidden, context, comm, strength):
        if self.args.comm_fusion == "residual":
            fused = self.communication.residual(context, comm, strength=strength)
            delta = self.comm_projection(fused - context).reshape_as(hidden)
            fused_h = hidden + delta
            head_input = self.q_core.layer_norm(fused_h) if getattr(self.args, "use_layer_norm", False) else fused_h
            return self.q_core.fc2(head_input)
        comm_h = F.relu(self.comm_projection(comm)).reshape_as(hidden)
        joined = torch.cat((hidden, comm_h), dim=-1)
        no_message = torch.cat((hidden, torch.zeros_like(comm_h)), dim=-1)
        # Center the concatenation head: zero communication is exactly the native Q path.
        scores = self.comm_q_head(torch.cat((joined, no_message), dim=0))
        delta_q = scores[:hidden.shape[0]] - scores[hidden.shape[0]:]
        return local_q + strength * delta_q

    def forward(self, inputs, hidden, obs=None, data=None, prior=None, schedules=None,
                supervise=False, kind="seen_random_joint", override=None):
        local_q, hh = self.q_core(inputs, hidden)
        if not self.args.communication or schedules["comm"] <= 0:
            return local_q, hh, None, None
        b, n, _ = inputs.shape
        k = data["neighbor_ids"].shape[-1]
        sender_inputs = inputs if self.args.comm_input == "augmented" else obs
        messages = self.communication.encode(sender_inputs)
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
        q = self._fuse_q(local_q, hh, context, comm, schedules["comm"])
        diagnostics = {key: value.reshape(b, n, k, -1) for key, value in diagnostics.items()}
        diagnostics["received_mask"] = received_mask
        return q, hh, diagnostics, aux
