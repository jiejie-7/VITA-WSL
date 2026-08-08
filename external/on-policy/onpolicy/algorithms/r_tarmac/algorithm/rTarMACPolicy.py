import torch

from onpolicy.algorithms.r_mappo.algorithm.r_actor_critic import R_Critic
from onpolicy.algorithms.r_tarmac.algorithm.tarmac_actor import TarMACActor
from onpolicy.algorithms.utils.decision_aware_message_attack import (
    action_distribution_kl,
    optimize_attack_directions,
)
from onpolicy.algorithms.utils.util import check
from onpolicy.utils.util import update_linear_schedule
from src.vita.components.shared_message_attack import DECISION_AWARE_L2_PGD


class R_TarMACPolicy:
    """MAPPO-compatible policy wrapper for TarMAC-style communication."""

    def __init__(self, args, obs_space, cent_obs_space, act_space, device=torch.device("cpu")):
        self.device = device
        self.lr = args.lr
        self.critic_lr = args.critic_lr
        self.opti_eps = args.opti_eps
        self.weight_decay = args.weight_decay

        self.obs_space = obs_space
        self.share_obs_space = cent_obs_space
        self.act_space = act_space

        if act_space.__class__.__name__ != "Discrete":
            raise NotImplementedError("R_TarMACPolicy currently supports Discrete action spaces only.")

        self.actor = TarMACActor(args, self.obs_space, self.act_space, self.device)
        self.critic = R_Critic(args, self.share_obs_space, self.device)

        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=self.lr, eps=self.opti_eps, weight_decay=self.weight_decay
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=self.critic_lr, eps=self.opti_eps, weight_decay=self.weight_decay
        )

        self._neighbor_obs = None
        self._neighbor_rnn_states = None
        self._neighbor_masks = None
        self._neighbor_malicious = None
        self._neighbor_channel_masks = None
        self._neighbor_channel_noise = None
        self._neighbor_node_attack_direction = None
        self._neighbor_sender_ids = None
        self._shared_attack_operator = str(
            getattr(args, "vita_shared_attack_operator", "norm_bounded_random")
        ).strip().lower()
        self._attack_pgd_steps = int(max(1, getattr(args, "vita_attack_pgd_steps", 5)))
        self._attack_pgd_step_size = float(
            max(1e-6, getattr(args, "vita_attack_pgd_step_size", 0.5))
        )
        self._num_agents = int(getattr(args, "num_agents", 1))
        self.last_attack_debug = {}

    def lr_decay(self, episode, episodes):
        update_linear_schedule(self.actor_optimizer, episode, episodes, self.lr)
        update_linear_schedule(self.critic_optimizer, episode, episodes, self.critic_lr)

    def set_step_context(
        self,
        neighbor_obs,
        neighbor_masks,
        neighbor_actions=None,
        neighbor_malicious=None,
        neighbor_channel_masks=None,
        neighbor_channel_noise=None,
        neighbor_node_attack_direction=None,
        neighbor_sender_ids=None,
        neighbor_rnn_states=None,
    ):
        self._neighbor_obs = neighbor_obs
        self._neighbor_rnn_states = neighbor_rnn_states
        self._neighbor_masks = neighbor_masks
        self._neighbor_malicious = neighbor_malicious
        self._neighbor_channel_masks = neighbor_channel_masks
        self._neighbor_channel_noise = neighbor_channel_noise
        self._neighbor_node_attack_direction = neighbor_node_attack_direction
        self._neighbor_sender_ids = neighbor_sender_ids

    def get_actions(
        self,
        cent_obs,
        obs,
        rnn_states_actor,
        rnn_states_critic,
        masks,
        available_actions=None,
        deterministic=False,
    ):
        if self._neighbor_obs is None or self._neighbor_masks is None:
            raise RuntimeError("TarMAC step context (neighbor_obs/masks) was not set before get_actions().")

        actions, action_log_probs, rnn_states_actor, _ = self.actor(
            obs,
            rnn_states_actor,
            masks,
            available_actions,
            deterministic,
            neighbor_obs=self._neighbor_obs,
            neighbor_rnn_states=self._neighbor_rnn_states,
            neighbor_masks=self._neighbor_masks,
            neighbor_malicious=self._neighbor_malicious,
            neighbor_node_attack_direction=self._neighbor_node_attack_direction,
            neighbor_channel_masks=self._neighbor_channel_masks,
            neighbor_channel_noise=self._neighbor_channel_noise,
        )
        values, rnn_states_critic = self.critic(cent_obs, rnn_states_critic, masks)
        return values, actions, action_log_probs, rnn_states_actor, rnn_states_critic

    def get_values(self, cent_obs, rnn_states_critic, masks):
        values, _ = self.critic(cent_obs, rnn_states_critic, masks)
        return values

    def evaluate_actions_tarmac(
        self,
        cent_obs,
        obs,
        rnn_states_actor,
        rnn_states_critic,
        neighbor_obs,
        neighbor_rnn_states,
        neighbor_masks,
        neighbor_malicious,
        neighbor_channel_masks,
        neighbor_node_attack_direction,
        neighbor_channel_noise,
        action,
        masks,
        available_actions=None,
        active_masks=None,
    ):
        action_log_probs, dist_entropy, debug_tensors = self.actor.evaluate_actions(
            obs,
            rnn_states_actor,
            action,
            masks,
            available_actions,
            active_masks,
            neighbor_obs=neighbor_obs,
            neighbor_rnn_states=neighbor_rnn_states,
            neighbor_masks=neighbor_masks,
            neighbor_malicious=neighbor_malicious,
            neighbor_node_attack_direction=neighbor_node_attack_direction,
            neighbor_channel_masks=neighbor_channel_masks,
            neighbor_channel_noise=neighbor_channel_noise,
        )
        values, _ = self.critic(cent_obs, rnn_states_critic, masks)
        debug = {
            key: float(value.detach().cpu().item()) if torch.is_tensor(value) else float(value)
            for key, value in debug_tensors.items()
        }
        return values, action_log_probs, dist_entropy, debug

    def evaluate_actions(
        self,
        cent_obs,
        obs,
        rnn_states_actor,
        rnn_states_critic,
        action,
        masks,
        available_actions=None,
        active_masks=None,
    ):
        if self._neighbor_obs is None or self._neighbor_masks is None:
            raise RuntimeError("TarMAC step context (neighbor_obs/masks) was not set before evaluate_actions().")
        neighbor_obs = check(self._neighbor_obs).to(device=self.device, dtype=torch.float32)
        neighbor_masks = check(self._neighbor_masks).to(device=self.device, dtype=torch.float32)
        neighbor_malicious = None
        if self._neighbor_malicious is not None:
            neighbor_malicious = check(self._neighbor_malicious).to(device=self.device, dtype=torch.float32)
        neighbor_channel_masks = None
        if self._neighbor_channel_masks is not None:
            neighbor_channel_masks = check(self._neighbor_channel_masks).to(device=self.device, dtype=torch.float32)
        neighbor_node_attack_direction = None
        if self._neighbor_node_attack_direction is not None:
            neighbor_node_attack_direction = check(self._neighbor_node_attack_direction).to(
                device=self.device, dtype=torch.float32
            )
        neighbor_channel_noise = None
        if self._neighbor_channel_noise is not None:
            neighbor_channel_noise = check(self._neighbor_channel_noise).to(device=self.device, dtype=torch.float32)
        neighbor_rnn_states = None
        if self._neighbor_rnn_states is not None:
            neighbor_rnn_states = check(self._neighbor_rnn_states).to(device=self.device, dtype=torch.float32)
        values, action_log_probs, dist_entropy, _ = self.evaluate_actions_tarmac(
            cent_obs,
            obs,
            rnn_states_actor,
            rnn_states_critic,
            neighbor_obs,
            neighbor_rnn_states,
            neighbor_masks,
            neighbor_malicious,
            neighbor_channel_masks,
            neighbor_node_attack_direction,
            neighbor_channel_noise,
            action,
            masks,
            available_actions,
            active_masks,
        )
        return values, action_log_probs, dist_entropy

    def _decision_aware_attack_directions(
        self,
        *,
        obs,
        rnn_states_actor,
        masks,
        available_actions,
        neighbor_obs,
        neighbor_rnn_states,
        neighbor_masks,
        neighbor_malicious,
        neighbor_node_attack_direction,
        neighbor_channel_masks,
        neighbor_channel_noise,
        neighbor_sender_ids,
    ):
        node_mask = neighbor_malicious.clamp(0.0, 1.0) * neighbor_masks
        edge_mask = (
            neighbor_channel_noise.abs().amax(dim=-1, keepdim=True) > 0.0
        ).to(neighbor_masks.dtype) * neighbor_masks * neighbor_channel_masks
        affected = ((node_mask + edge_mask).sum(dim=1) > 0.0).to(neighbor_masks.dtype)
        if not bool(affected.any()):
            self.last_attack_debug = {
                "action_kl": 0.0,
                "action_flip_rate": 0.0,
                "affected_receivers": 0.0,
                "node_edges": 0.0,
                "link_edges": 0.0,
                "objective_start": 0.0,
                "objective_end": 0.0,
                "objective_gain": 0.0,
            }
            return neighbor_node_attack_direction, neighbor_channel_noise

        with torch.enable_grad():
            clean_logits = self.actor.attack_action_logits(
                obs,
                rnn_states_actor,
                masks,
                available_actions,
                neighbor_obs=neighbor_obs,
                neighbor_rnn_states=neighbor_rnn_states,
                neighbor_masks=neighbor_masks,
                neighbor_malicious=torch.zeros_like(neighbor_malicious),
                neighbor_node_attack_direction=torch.zeros_like(neighbor_node_attack_direction),
                neighbor_channel_masks=neighbor_masks,
                neighbor_channel_noise=torch.zeros_like(neighbor_channel_noise),
            ).detach()

            def objective_fn(node_direction, edge_direction):
                attacked_logits = self.actor.attack_action_logits(
                    obs,
                    rnn_states_actor,
                    masks,
                    available_actions,
                    neighbor_obs=neighbor_obs,
                    neighbor_rnn_states=neighbor_rnn_states,
                    neighbor_masks=neighbor_masks,
                    neighbor_malicious=neighbor_malicious,
                    neighbor_node_attack_direction=node_direction,
                    neighbor_channel_masks=neighbor_channel_masks,
                    neighbor_channel_noise=edge_direction,
                )
                per_receiver_kl = action_distribution_kl(clean_logits, attacked_logits)
                objective = (per_receiver_kl * affected).sum() / affected.sum().clamp_min(1.0)
                return objective, attacked_logits

            node_direction, edge_direction, optimization_debug = optimize_attack_directions(
                initial_node_direction=neighbor_node_attack_direction,
                initial_edge_direction=neighbor_channel_noise,
                node_mask=node_mask,
                edge_mask=edge_mask,
                sender_ids=neighbor_sender_ids,
                num_agents=self._num_agents,
                steps=self._attack_pgd_steps,
                step_size=self._attack_pgd_step_size,
                objective_fn=objective_fn,
            )
            with torch.no_grad():
                _, final_logits = objective_fn(node_direction, edge_direction)
                final_kl = action_distribution_kl(clean_logits, final_logits)
                final_flip = (
                    clean_logits.argmax(dim=-1) != final_logits.argmax(dim=-1)
                ).to(final_kl.dtype).unsqueeze(-1)
                denom = affected.sum().clamp_min(1.0)
                self.last_attack_debug = {
                    "action_kl": float(((final_kl * affected).sum() / denom).item()),
                    "action_flip_rate": float(((final_flip * affected).sum() / denom).item()),
                    "affected_receivers": float(affected.sum().item()),
                    "node_edges": float(node_mask.sum().item()),
                    "link_edges": float(edge_mask.sum().item()),
                    **optimization_debug,
                }
        return node_direction.detach(), edge_direction.detach()

    def act(self, obs, rnn_states_actor, masks, available_actions=None, deterministic=False):
        if self._neighbor_obs is None or self._neighbor_masks is None:
            raise RuntimeError("TarMAC step context (neighbor_obs/masks) was not set before act().")

        node_direction = self._neighbor_node_attack_direction
        edge_direction = self._neighbor_channel_noise
        if self._shared_attack_operator == DECISION_AWARE_L2_PGD:
            required = {
                "neighbor_malicious": self._neighbor_malicious,
                "neighbor_channel_masks": self._neighbor_channel_masks,
                "neighbor_channel_noise": edge_direction,
                "neighbor_node_attack_direction": node_direction,
                "neighbor_sender_ids": self._neighbor_sender_ids,
            }
            missing = [name for name, value in required.items() if value is None]
            if missing:
                raise RuntimeError(
                    "decision-aware PGD context is incomplete: " + ", ".join(missing)
                )
            obs_tensor = check(obs).to(device=self.device, dtype=torch.float32)
            rnn_tensor = check(rnn_states_actor).to(device=self.device, dtype=torch.float32)
            masks_tensor = check(masks).to(device=self.device, dtype=torch.float32)
            available_tensor = None if available_actions is None else check(available_actions).to(
                device=self.device, dtype=torch.float32
            )
            neighbor_obs = check(self._neighbor_obs).to(device=self.device, dtype=torch.float32)
            neighbor_rnn_states = None if self._neighbor_rnn_states is None else check(
                self._neighbor_rnn_states
            ).to(device=self.device, dtype=torch.float32)
            neighbor_masks = check(self._neighbor_masks).to(device=self.device, dtype=torch.float32)
            neighbor_malicious = check(self._neighbor_malicious).to(device=self.device, dtype=torch.float32)
            neighbor_channel_masks = check(self._neighbor_channel_masks).to(
                device=self.device, dtype=torch.float32
            )
            node_direction = check(node_direction).to(device=self.device, dtype=torch.float32)
            edge_direction = check(edge_direction).to(device=self.device, dtype=torch.float32)
            sender_ids = check(self._neighbor_sender_ids).to(device=self.device).long()
            node_direction, edge_direction = self._decision_aware_attack_directions(
                obs=obs_tensor,
                rnn_states_actor=rnn_tensor,
                masks=masks_tensor,
                available_actions=available_tensor,
                neighbor_obs=neighbor_obs,
                neighbor_rnn_states=neighbor_rnn_states,
                neighbor_masks=neighbor_masks,
                neighbor_malicious=neighbor_malicious,
                neighbor_node_attack_direction=node_direction,
                neighbor_channel_masks=neighbor_channel_masks,
                neighbor_channel_noise=edge_direction,
                neighbor_sender_ids=sender_ids,
            )
        else:
            self.last_attack_debug = {}

        actions, _, rnn_states_actor, _ = self.actor(
            obs,
            rnn_states_actor,
            masks,
            available_actions,
            deterministic,
            neighbor_obs=self._neighbor_obs,
            neighbor_rnn_states=self._neighbor_rnn_states,
            neighbor_masks=self._neighbor_masks,
            neighbor_malicious=self._neighbor_malicious,
            neighbor_node_attack_direction=node_direction,
            neighbor_channel_masks=self._neighbor_channel_masks,
            neighbor_channel_noise=edge_direction,
        )
        return actions, rnn_states_actor
