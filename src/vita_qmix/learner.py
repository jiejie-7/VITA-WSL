from __future__ import annotations

import json
from pathlib import Path

import torch
from learners.nq_learner import NQLearner
from utils.rl_utils import build_q_lambda_targets, build_td_lambda_targets

from .config import schedule


def full_episode_targets(rewards, terminated, mask, target_max, args, target_taken=None):
    """Apply the unchanged upstream recursion to each genuine episode prefix."""
    targets = target_max.new_zeros(rewards.shape)
    lengths = mask.sum(1).long().squeeze(-1)
    for length in lengths.unique().tolist():
        if length <= 0:
            continue
        selected = lengths == length
        r, term, valid = rewards[selected, :length], terminated[selected, :length], mask[selected, :length]
        maximum = target_max[selected, :length + 1]
        if args.q_lambda:
            value = build_q_lambda_targets(r, term, valid, maximum, target_taken[selected, :length + 1],
                                           args.gamma, args.td_lambda)
        else:
            value = build_td_lambda_targets(r, term, valid, maximum, args.n_agents, args.gamma, args.td_lambda)
        targets[selected, :length] = value
    return targets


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
        self.mac.attack_kind = "seen_random_joint"
        self.mac.init_hidden(batch.batch_size)
        live = torch.stack([self.mac.forward(batch, t) for t in range(batch.max_seq_length)], 1)
        chosen = live[:, :-1].gather(3, actions).squeeze(3)
        with torch.no_grad():
            self.target_mac.agent.eval()
            self.target_mac.t_env, self.target_mac.supervise = t_env, False
            self.target_mac.attack_kind = "seen_random_joint"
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
        total.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.params, self.args.grad_norm_clip, error_if_nonfinite=True)
        self.optimiser.step()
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
                    loss_auxiliary=float(auxiliary.detach()), grad_norm=float(grad_norm), **coefficients)

    def save_models(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        super().save_models(str(path))
        torch.save(self.target_mac.agent.state_dict(), path / "target_agent.th")
        torch.save(self.target_mixer.state_dict(), path / "target_mixer.th")
        state = dict(t_env=self.t_env, updates=self.updates,
                     last_target_update_episode=self.last_target_update_episode,
                     schedules=schedule(self.args, self.t_env), strict_resume=False)
        (path / "training_state.json").write_text(json.dumps(state, indent=2))

    def load_models(self, path):
        path = Path(path)
        self.mac.agent.load_state_dict(torch.load(path / "agent.th", map_location=self.device, weights_only=True))
        self.mixer.load_state_dict(torch.load(path / "mixer.th", map_location=self.device, weights_only=True))
        self.target_mac.agent.load_state_dict(torch.load(path / "target_agent.th", map_location=self.device, weights_only=True))
        self.target_mixer.load_state_dict(torch.load(path / "target_mixer.th", map_location=self.device, weights_only=True))
        self.optimiser.load_state_dict(torch.load(path / "opt.th", map_location=self.device, weights_only=False))
        state = json.loads((path / "training_state.json").read_text())
        self.t_env, self.updates = state["t_env"], state["updates"]
        self.last_target_update_episode = state["last_target_update_episode"]
        self.mac.t_env = self.target_mac.t_env = self.t_env
        self._freeze_targets()
