from __future__ import annotations

import json
from pathlib import Path

import torch
from learners.nq_learner import NQLearner

from .config import schedule
from .events import replay_transport_cache
from .gradient_routing import backward_separated


def full_episode_targets(rewards, terminated, mask, target_max, args, target_taken=None):
    """Batch the pinned upstream recursion, with each row's genuine bootstrap state."""
    lengths = mask.sum(1).long().squeeze(-1)
    active = torch.arange(rewards.shape[1], device=mask.device)[None, :, None] < lengths[:, None, None]
    indices = lengths[:, None, None].expand(-1, 1, target_max.shape[-1])
    bootstrap = target_max.gather(1, indices) * (1 - (terminated * active).sum(1, keepdim=True))
    returns = torch.zeros_like(target_max).scatter(1, indices, bootstrap)
    if args.q_lambda and target_taken is None:
        raise ValueError("Q(lambda) requires target_taken")
    for t in range(rewards.shape[1] - 1, -1, -1):
        reward = rewards[:, t]
        if args.q_lambda:
            reward = reward + target_max[:, t] - target_taken[:, t]
        updated = args.td_lambda * args.gamma * returns[:, t + 1] + mask[:, t] * (
            reward + (1 - args.td_lambda) * args.gamma * target_max[:, t + 1] * (1 - terminated[:, t]))
        # Keep the seeded bootstrap at t=length; padding must not overwrite it.
        returns[:, t] = torch.where(active[:, t], updated, returns[:, t])
    return returns[:, :-1] * active


class VITALearner(NQLearner):
    """Official NQ TD computation, plus the audited VITA auxiliary loss once."""

    def __init__(self, mac, scheme, logger, args):
        super().__init__(mac, scheme, logger, args)
        self.updates = 0
        self.t_env = 0
        self._freeze_targets()

    def _freeze_targets(self):
        self.target_mac.agent.eval()
        self.target_mac.supervise = False
        for parameter in list(self.target_mac.parameters()) + list(self.target_mixer.parameters()):
            parameter.requires_grad_(False)

    def _update_targets(self):
        super()._update_targets()
        self._freeze_targets()

    def train(self, batch, t_env, episode_num, per_weight=None):
        coefficients = schedule(self.args, t_env)
        if (self.args.cache_transport_directions and self.args.communication and coefficients["comm"] > 0 and
                not (self.args.attack_scenario == "clean" and self.args.clean_transport_shortcut)):
            cache = replay_transport_cache(batch, self.mac.agent.message_dim)
            self.mac.transport_cache = self.target_mac.transport_cache = cache
        try:
            return self._train(batch, t_env, episode_num, per_weight)
        finally:
            self.mac.transport_cache = self.target_mac.transport_cache = None
            self.mac.teacher_agent = self.mac.teacher_states = None
            self.mac.teacher_backgrounds = None
            self.target_mac.learning = False

    def _train(self, batch, t_env, episode_num, per_weight=None):
        self.t_env = int(t_env)
        rewards, actions = batch["reward"][:, :-1], batch["actions"][:, :-1]
        terminated = batch["terminated"][:, :-1].float()
        mask = batch["filled"][:, :-1].float() * batch["filled"][:, 1:].float()
        mask[:, 1:] *= 1 - terminated[:, :-1]
        avail = batch["avail_actions"]
        coefficients = schedule(self.args, t_env)
        self.mac.agent.train()
        self.mac.t_env, self.mac.supervise = t_env, coefficients["trust"] > 0
        self.mac.learning = True
        attack_kind = ("clean" if self.args.attack_scenario == "clean" and
                       self.args.clean_transport_shortcut else "seen_random_joint")
        self.mac.attack_kind = attack_kind
        target = None
        if self.args.decision_quality and coefficients["trust"] > 0 and coefficients["comm"] > 0:
            with torch.no_grad():
                self.target_mac.agent.eval()
                self.target_mac.t_env, self.target_mac.supervise = t_env, False
                self.target_mac.attack_kind, self.target_mac.learning = attack_kind, True
                self.target_mac.init_hidden(batch.batch_size)
                outputs, states, backgrounds = [], [], []
                for t in range(batch.max_seq_length):
                    outputs.append(self.target_mac.forward(batch, t))
                    states.append(self.target_mac.hidden_states.detach().clone())
                    backgrounds.append({key: self.target_mac.last_debug[key].detach().clone()
                                        for key in ('candidate', 'candidate_mask', 'soft_gate', 'attention_trust')})
                target = torch.stack(outputs, 1)
                self.mac.teacher_agent, self.mac.teacher_states = self.target_mac.agent, states
                self.mac.teacher_backgrounds = backgrounds
        self.mac.init_hidden(batch.batch_size)
        live = torch.stack([self.mac.forward(batch, t) for t in range(batch.max_seq_length)], 1)
        chosen = live[:, :-1].gather(3, actions).squeeze(3)
        with torch.no_grad():
            if target is None:
                self.target_mac.agent.eval()
                self.target_mac.t_env, self.target_mac.supervise = t_env, False
                self.target_mac.learning = self.args.source_recovery
                self.target_mac.attack_kind = attack_kind
                self.target_mac.init_hidden(batch.batch_size)
                target = torch.stack([self.target_mac.forward(batch, t) for t in range(batch.max_seq_length)], 1)
            maxima = live.detach().masked_fill(avail == 0, -9999999).argmax(3, keepdim=True)
            target_max = self.target_mixer(target.gather(3, maxima).squeeze(3), batch["state"])
            if self.args.q_lambda:
                target_taken = self.target_mixer(target.gather(3, batch["actions"]).squeeze(3), batch["state"])
                targets = full_episode_targets(rewards, terminated, mask, target_max, self.args, target_taken)
            else:
                targets = full_episode_targets(rewards, terminated, mask, target_max, self.args)
        chosen = self.mixer(chosen, batch["state"][:, :-1])
        td_loss = (0.5 * (chosen - targets.detach()).square() * mask).sum() / mask.sum().clamp_min(1)
        auxiliary = self.mac.auxiliary_loss()
        total = td_loss + coefficients["trust"] * auxiliary
        if not torch.isfinite(total):
            raise FloatingPointError("Non-finite TD/auxiliary loss")
        self.optimiser.zero_grad(set_to_none=True)
        if getattr(self.args, "auxiliary_gradient_route", "joint") == "joint":
            total.backward()
        else:
            backward_separated(td_loss, auxiliary, coefficients["trust"], self.mac.agent)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.params, self.args.grad_norm_clip, error_if_nonfinite=True)
        self.optimiser.step()
        quality_rows = [row for row in self.mac.auxiliary if 'decision_sum' in row]
        quality_stats = {}
        if quality_rows:
            count = sum(row['decision_count'] for row in quality_rows).clamp_min(1.)
            quality_stats['loss_decision'] = float((sum(row['decision_sum'] for row in quality_rows) / count).detach())
            samples = sum(row.get('quality_sample_count', count.new_zeros(())) for row in quality_rows)
            gain = sum(row.get('quality_gain_sum', count.new_zeros(())) for row in quality_rows)
            quality_stats.update(decision_samples=float(samples),
                                 teacher_quality_gain=float(gain / samples.clamp_min(1.)))
        self.updates += 1
        if (episode_num - self.last_target_update_episode) / self.args.target_update_interval >= 1:
            self._update_targets()
            self.last_target_update_episode = episode_num
        self.mac.supervise = False
        self.mac.learning = False
        self.mac.auxiliary.clear()
        self.mac.last_debug = None
        self.mac.hidden_states = self.mac.hidden_states.detach()
        return dict(loss=float(total.detach()), loss_td=float(td_loss.detach()),
                    loss_auxiliary=float(auxiliary.detach()), grad_norm=float(grad_norm),
                    **coefficients, **quality_stats)

    def save_models(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        super().save_models(str(path))
        torch.save(self.target_mac.agent.state_dict(), path / "target_agent.th")
        torch.save(self.target_mixer.state_dict(), path / "target_mixer.th")
        state = dict(t_env=self.t_env, updates=self.updates,
                     last_target_update_episode=self.last_target_update_episode,
                     communication_architecture=self.mac.agent.communication_architecture(),
                     schedules=schedule(self.args, self.t_env), strict_resume=False)
        (path / "training_state.json").write_text(json.dumps(state, indent=2))

    def load_models(self, path):
        path = Path(path)
        state = json.loads((path / "training_state.json").read_text())
        saved = state.get("communication_architecture")
        current = self.mac.agent.communication_architecture()
        if saved is None:
            if current["message_input"] != "observation" or current["fusion"] != "residual":
                raise ValueError("Legacy checkpoint requires explicit comm_input=observation and comm_fusion=residual")
        elif saved != current:
            raise ValueError(f"Checkpoint communication architecture mismatch: saved={saved}, current={current}")
        self.mac.agent.load_state_dict(torch.load(path / "agent.th", map_location=self.device, weights_only=True))
        self.mixer.load_state_dict(torch.load(path / "mixer.th", map_location=self.device, weights_only=True))
        self.target_mac.agent.load_state_dict(torch.load(path / "target_agent.th", map_location=self.device, weights_only=True))
        self.target_mixer.load_state_dict(torch.load(path / "target_mixer.th", map_location=self.device, weights_only=True))
        self.optimiser.load_state_dict(torch.load(path / "opt.th", map_location=self.device, weights_only=False))
        self.t_env, self.updates = state["t_env"], state["updates"]
        self.last_target_update_episode = state["last_target_update_episode"]
        self.mac.t_env = self.target_mac.t_env = self.t_env
        self._freeze_targets()
