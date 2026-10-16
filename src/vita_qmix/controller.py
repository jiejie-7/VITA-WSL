from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from controllers.n_controller import NMAC

from .agent import VITAQAgent
from .native_attention import NativeAttentionVITAQAgent
from .config import schedule, vita_config
from .events import directions
from .source_recovery import SourceHistory


class VITAMAC(NMAC):
    def _build_agents(self, input_shape):
        agent_class = (NativeAttentionVITAQAgent if self.args.comm_backbone == "native_qmix_att" else VITAQAgent)
        self.agent = agent_class(input_shape, self.args, vita_config(
            self.args, self.args.obs_shape, self.args.state_shape, self.args.n_actions))

    def __init__(self, scheme, groups, args):
        super().__init__(scheme, groups, args)
        self.t_env = 0
        self.supervise = False
        self.learning = False
        self.attack_kind = "seen_random_joint"
        self.auxiliary = []
        self.last_debug = None
        self.last_pgd = None
        self.transport_cache = None
        self.source_history = None
        self.teacher_agent = None
        self.teacher_states = None
        self.teacher_backgrounds = None

    def init_hidden(self, batch_size):
        super().init_hidden(batch_size)
        self.reputation = self.agent.init_hidden().new_full(
            (batch_size, self.n_agents, self.n_agents, 1), self.agent.cfg.reputation_initial_attack_prob)
        if self.args.module_ablation == 'wo_trust':
            self.reputation.zero_()
        self.auxiliary = []
        if self.args.source_recovery:
            self.source_history = SourceHistory(self.hidden_states, batch_size, self.n_agents,
                                                self.agent.message_dim, self.args.history_rate,
                                                self.args.history_max_age)

    def select_actions(self, ep_batch, t_ep, t_env, bs=slice(None), test_mode=False):
        self.t_env = t_env
        self.action_active_mask = ep_batch["filled"].new_zeros((ep_batch.batch_size, 1), dtype=torch.float)
        self.action_active_mask[bs] = 1
        # Sampling and testing are deterministic at the module level; epsilon-greedy is separate.
        self.agent.eval()
        return super().select_actions(ep_batch, t_ep, t_env, bs, test_mode)

    def prepare_step(self, batch, t):
        inputs = self._build_inputs(batch, t)
        data = {key: batch[key][:, t] for key in (
            "neighbor_ids", "neighbor_mask", "edge_drop", "edge_corrupt", "direction_seed", "alive")}
        data.update(profile_epsilon=batch["profile_epsilon"], episode_node_mask=batch["episode_node_mask"],
                    valid=batch["filled"][:, t].float())
        if self.transport_cache is not None:
            data["transport_cache"] = self.transport_cache[t]
        reset = batch["reset"][:, t].bool().reshape(-1, 1, 1, 1)
        self.reputation = torch.where(reset, torch.full_like(self.reputation, self.agent.cfg.reputation_initial_attack_prob),
                                      self.reputation).detach()
        p = self.args.reference
        predicted = self.reputation * p["vita_reputation_stay_attacked_prob"] + (
            1 - self.reputation) * p["vita_reputation_attack_onset_prob"]
        if self.args.module_ablation == 'wo_trust':
            predicted = torch.zeros_like(self.reputation)
        prior = predicted.gather(2, data["neighbor_ids"][..., None])
        if self.source_history is not None:
            active = None if self.learning else getattr(self, 'action_active_mask', None)
            if active is not None and active.shape[0] != batch.batch_size:
                active = None
            self.source_history.prepare(reset, data['alive'], data['valid'], active)
            data['source_history'] = self.source_history.gather(data['neighbor_ids'])
            data['source_active'] = active
        return inputs, data, predicted, prior

    def _pgd(self, inputs, hidden, obs, data, prior, schedules):
        b, n, k = data["neighbor_ids"].shape
        original = directions(data["direction_seed"], n, k, self.agent.message_dim, inputs.device)
        clean_data = dict(data, profile_epsilon=torch.zeros_like(data["profile_epsilon"]),
                          edge_drop=torch.zeros_like(data["edge_drop"]))
        with torch.no_grad():
            clean_q = self.agent(inputs, hidden, obs, clean_data, prior, schedules)[0]
            clean_q = clean_q.masked_fill(self._avail == 0, -1e9)
            greedy = clean_q.argmax(-1, keepdim=True)
        nd, ed = [d.detach() / d.norm(dim=-1, keepdim=True).clamp_min(1e-6) for d in original]
        valid_agents = data["alive"].squeeze(-1) * data["valid"]
        valid_agents *= (self._avail.sum(-1) >= 2).to(valid_agents.dtype)
        valid_agents *= getattr(self, "action_active_mask", 1)
        with torch.enable_grad():
            for _ in range(self.args.pgd_steps):
                nd, ed = nd.detach().requires_grad_(True), ed.detach().requires_grad_(True)
                q = self.agent(inputs.detach(), hidden.detach(), obs, data, prior, schedules,
                               override=(nd, ed))[0]
                alternatives = q.masked_fill(self._avail == 0, -1e9).scatter(-1, greedy, -1e9).max(-1).values
                margin = alternatives - q.gather(-1, greedy).squeeze(-1)
                objective = (margin * valid_agents).sum() / valid_agents.sum().clamp_min(1)
                gradients = torch.autograd.grad(objective, (nd, ed), allow_unused=True)
                new = []
                for direction, grad in zip((nd, ed), gradients):
                    if grad is None:
                        grad = torch.zeros_like(direction)
                    direction = direction + self.args.pgd_step_size * grad / grad.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    new.append(direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6))
                nd, ed = new
        with torch.no_grad():
            attacked_q = self.agent(inputs, hidden, obs, data, prior, schedules, override=(nd.detach(), ed.detach()))[0]
            attacked_q = attacked_q.masked_fill(self._avail == 0, -1e9)
            flips = ((attacked_q.argmax(-1, keepdim=True) != greedy).squeeze(-1).float() * valid_agents).sum()
            kl = F.kl_div(F.log_softmax(attacked_q, -1), F.softmax(clean_q, -1), reduction="none").sum(-1)
            self.last_pgd = dict(action_flips=float(flips), agents=float(valid_agents.sum()),
                                 q_softmax_kl_sum=float((kl * valid_agents).sum()))
        return nd.detach(), ed.detach()

    def forward(self, ep_batch, t, test_mode=False):
        if t == 0 and not bool(ep_batch["reset"][:, 0].all()):
            raise ValueError("Replay must start at a genuine episode reset; truncated replay requires burn-in")
        inputs, data, predicted, prior = self.prepare_step(ep_batch, t)
        self._avail = ep_batch["avail_actions"][:, t]
        self.last_pgd = None
        schedules = schedule(self.args, self.t_env)
        obs = ep_batch["obs"][:, t]
        override = None
        if self.attack_kind == "pgd_joint":
            if self.supervise or self.agent.training:
                raise ValueError("PGD is frozen evaluation only in this random-training migration")
            override = self._pgd(inputs, self.hidden_states, obs, data, prior, schedules)
        # The final bootstrap state is executed but never used for auxiliary supervision.
        supervise = self.supervise and t < ep_batch.max_seq_length - 1
        if supervise:
            transition = ep_batch["filled"][:, t + 1].float()
            data = dict(data, loss_valid=data["valid"] * transition)
        checkpoint_step = (self.learning and self.args.activation_checkpoint and
                           torch.is_grad_enabled() and t % self.args.activation_checkpoint_stride == 0)
        call = checkpoint if checkpoint_step else lambda fn, *a, **kw: fn(
            *a, **{key: value for key, value in kw.items() if key not in ('use_reentrant', 'preserve_rng_state')})
        kwargs = {}
        if self.args.decision_quality and supervise:
            if self.teacher_states is None or self.teacher_agent is None:
                raise ValueError('Missing target teacher replay states')
            if self.teacher_backgrounds is None:
                raise ValueError('Missing actual defended target-teacher backgrounds')
            kwargs['teacher'] = (self.teacher_agent, self.teacher_states[t], self._avail, t,
                                 self.teacher_backgrounds[t])
        q, hh, debug, aux = call(self.agent, inputs, self.hidden_states, obs, data, prior, schedules,
                                supervise, self.attack_kind, override, use_reentrant=False,
                                preserve_rng_state=True, **kwargs)
        valid = ep_batch["filled"][:, t].bool().reshape(-1, 1, 1)
        self.hidden_states = torch.where(valid, hh, self.hidden_states)
        if self.args.module_ablation == 'wo_trust':
            self.reputation = torch.zeros_like(self.reputation)
        elif debug is not None:
            received = debug["received_mask"] > 0.5
            previous_neighbors = predicted.gather(2, data["neighbor_ids"][..., None])
            update = torch.where(received, debug["posterior"].detach(), previous_neighbors)
            predicted = predicted.scatter(2, data["neighbor_ids"][..., None], update)
            self.reputation = torch.where(valid[..., None], predicted, self.reputation).detach()
        elif self.args.communication:
            self.reputation = torch.where(valid[..., None], predicted, self.reputation).detach()
        self.last_debug = debug
        if self.source_history is not None and debug is not None:
            self.source_history.update(data['neighbor_ids'], debug['received'], debug['received_mask'],
                                       debug['posterior'], debug['edge_prob'], data['valid'], data['source_active'])
        if aux is not None:
            self.auxiliary.append(aux)
        return q

    def auxiliary_loss(self):
        return self.agent.communication.auxiliary_loss(self.auxiliary, schedule(self.args, self.t_env)["gate"])
