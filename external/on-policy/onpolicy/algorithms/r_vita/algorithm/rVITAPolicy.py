from __future__ import annotations

from itertools import chain
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from onpolicy.algorithms.utils.util import check
from onpolicy.utils.util import update_linear_schedule

try:
    from src.vita import VITAAgent, VITAAgentConfig
    from src.vita.components.shared_message_attack import DECISION_AWARE_L2_PGD
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "VITA requires the local `src.vita` package to be importable. "
        "Run training from the repository root so `src/` is on PYTHONPATH."
    ) from exc


def _action_distribution_kl(
    clean_logits: torch.Tensor,
    attacked_logits: torch.Tensor,
) -> torch.Tensor:
    if clean_logits.shape != attacked_logits.shape:
        raise ValueError("clean and attacked logits must have identical shapes")
    clean_log_prob = torch.log_softmax(clean_logits, dim=-1)
    attacked_log_prob = torch.log_softmax(attacked_logits, dim=-1)
    clean_prob = clean_log_prob.exp()
    return (clean_prob * (clean_log_prob - attacked_log_prob)).sum(
        dim=-1, keepdim=True
    )


def _synchronize_sender_tensor(
    values: torch.Tensor,
    sender_ids: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    num_agents: int,
) -> torch.Tensor:
    """Average values over each environment-sender broadcast group."""
    if values.dim() != 3:
        raise ValueError("values must have shape [receiver_batch, slots, feature]")
    if sender_ids.shape != values.shape[:2]:
        raise ValueError("sender_ids must match values")
    if active_mask.shape != (*values.shape[:2], 1):
        raise ValueError("active_mask must match values")
    if num_agents <= 0 or values.size(0) % int(num_agents) != 0:
        raise ValueError("receiver batch must be divisible by num_agents")

    batch, slots, feature = values.shape
    env_ids = torch.arange(batch, device=values.device) // int(num_agents)
    env_ids = env_ids[:, None].expand(batch, slots)
    safe_sender = sender_ids.long().clamp(0, int(num_agents) - 1)
    group_ids = env_ids * int(num_agents) + safe_sender
    active = active_mask.squeeze(-1) > 0.5
    flat_values = values.reshape(-1, feature)
    flat_groups = group_ids.reshape(-1)
    flat_active = active.reshape(-1)
    group_count = (batch // int(num_agents)) * int(num_agents)
    sums = torch.zeros(
        group_count, feature, device=values.device, dtype=values.dtype
    )
    counts = torch.zeros(
        group_count, 1, device=values.device, dtype=values.dtype
    )
    if bool(flat_active.any()):
        sums.index_add_(0, flat_groups[flat_active], flat_values[flat_active])
        counts.index_add_(
            0,
            flat_groups[flat_active],
            torch.ones(
                int(flat_active.sum().item()),
                1,
                device=values.device,
                dtype=values.dtype,
            ),
        )
    grouped = sums / counts.clamp_min(1.0)
    expanded = grouped[flat_groups].reshape(batch, slots, feature)
    return torch.where(active.unsqueeze(-1), expanded, torch.zeros_like(expanded))


def _unit_or_previous(
    candidate: torch.Tensor,
    previous: torch.Tensor,
    active_mask: torch.Tensor,
) -> torch.Tensor:
    norm = candidate.norm(p=2, dim=-1, keepdim=True)
    normalized = candidate / norm.clamp_min(1e-8)
    fallback = previous / previous.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-8)
    normalized = torch.where(norm > 1e-8, normalized, fallback)
    return normalized * active_mask


def _normalize_active_gradient(
    gradient: torch.Tensor, active_mask: torch.Tensor
) -> torch.Tensor:
    norm = gradient.norm(p=2, dim=-1, keepdim=True)
    normalized = gradient / norm.clamp_min(1e-12)
    return torch.where(
        norm > 1e-12, normalized, torch.zeros_like(gradient)
    ) * active_mask


def _optimize_attack_directions(
    *,
    initial_node_direction: torch.Tensor,
    initial_edge_direction: torch.Tensor,
    node_mask: torch.Tensor,
    edge_mask: torch.Tensor,
    sender_ids: torch.Tensor,
    num_agents: int,
    steps: int,
    step_size: float,
    objective_fn,
):
    if initial_node_direction.shape != initial_edge_direction.shape:
        raise ValueError("node and edge directions must have identical shapes")
    if node_mask.shape != (*initial_node_direction.shape[:2], 1):
        raise ValueError("node mask must match attack directions")
    if edge_mask.shape != node_mask.shape:
        raise ValueError("edge mask must match node mask")
    if steps <= 0 or step_size <= 0.0:
        raise ValueError("PGD steps and step size must be positive")

    node_mask = node_mask.to(initial_node_direction.dtype).clamp(0.0, 1.0)
    edge_mask = edge_mask.to(initial_edge_direction.dtype).clamp(0.0, 1.0)
    node_direction = _synchronize_sender_tensor(
        initial_node_direction, sender_ids, node_mask, num_agents=num_agents
    )
    node_direction = _unit_or_previous(
        node_direction, initial_node_direction, node_mask
    ).detach()
    edge_direction = _unit_or_previous(
        initial_edge_direction, initial_edge_direction, edge_mask
    ).detach()

    objective_start = 0.0
    for step in range(int(steps)):
        node_variable = node_direction.detach().requires_grad_(True)
        edge_variable = edge_direction.detach().requires_grad_(True)
        objective, _ = objective_fn(node_variable, edge_variable)
        if objective.ndim != 0 or not bool(torch.isfinite(objective)):
            raise ValueError("PGD objective must be a finite scalar")
        if step == 0:
            objective_start = float(objective.detach().item())
        if objective.requires_grad:
            node_grad, edge_grad = torch.autograd.grad(
                objective, (node_variable, edge_variable), allow_unused=True
            )
            node_grad = (
                torch.zeros_like(node_variable)
                if node_grad is None
                else node_grad
            )
            edge_grad = (
                torch.zeros_like(edge_variable)
                if edge_grad is None
                else edge_grad
            )
        else:
            node_grad = torch.zeros_like(node_variable)
            edge_grad = torch.zeros_like(edge_variable)
        node_grad = _synchronize_sender_tensor(
            node_grad, sender_ids, node_mask, num_agents=num_agents
        )
        node_grad = _normalize_active_gradient(node_grad, node_mask)
        edge_grad = _normalize_active_gradient(edge_grad, edge_mask)
        node_direction = _unit_or_previous(
            node_direction + float(step_size) * node_grad,
            node_direction,
            node_mask,
        ).detach()
        node_direction = _synchronize_sender_tensor(
            node_direction, sender_ids, node_mask, num_agents=num_agents
        ).detach()
        edge_direction = _unit_or_previous(
            edge_direction + float(step_size) * edge_grad,
            edge_direction,
            edge_mask,
        ).detach()

    final_objective, _ = objective_fn(node_direction, edge_direction)
    objective_end = float(final_objective.detach().item())
    return node_direction, edge_direction, {
        "objective_start": objective_start,
        "objective_end": objective_end,
        "objective_gain": objective_end - objective_start,
    }


def _schedule_coeff(elapsed: int, warmup: int) -> float:
    if elapsed <= 0:
        return 0.0
    if warmup <= 0:
        return 1.0
    return min(1.0, elapsed / float(warmup))


def _resolve_schedule(primary: int, fallback: int) -> int:
    primary = int(primary)
    fallback = int(fallback)
    return fallback if primary < 0 else primary


def _comm_schedule_coeff(elapsed: int, stage_one: int, stage_two: int) -> float:
    if elapsed <= 0:
        return 0.0
    if stage_one > 0 and elapsed <= stage_one:
        return min(0.5, 0.5 * elapsed / float(stage_one))
    base = 0.0 if stage_one <= 0 else 0.5
    if stage_two <= 0:
        return 1.0 if elapsed > stage_one else base
    extra = max(0.0, min(elapsed - max(stage_one, 0), stage_two))
    return min(1.0, max(base, 0.5) + 0.5 * (extra / float(stage_two)))


def _scalar_metric(value: torch.Tensor | float | int, *, device: Optional[torch.device] = None) -> torch.Tensor:
    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value, device=device)
    if tensor.numel() == 0:
        return torch.zeros((), device=device or tensor.device, dtype=tensor.dtype if tensor.is_floating_point() else torch.float32)
    return tensor.reshape(-1).mean()


class R_VITAPolicy:
    """VITA policy wrapper compatible with the on-policy runner/buffer.

    Notes:
    - Uses the official RMAPPo rollout/update pipeline (masks, bad_masks, ValueNorm, etc).
    - Additional neighbor tensors are provided by the runner/buffer for VITA.
    """

    def __init__(self, args, obs_space, cent_obs_space, act_space, device: torch.device = torch.device("cpu")):
        self.device = device
        self.lr = args.lr
        self.critic_lr = args.critic_lr
        self.opti_eps = args.opti_eps
        self.weight_decay = args.weight_decay

        self._use_policy_active_masks = bool(getattr(args, "use_policy_active_masks", True))

        self.obs_space = obs_space
        self.share_obs_space = cent_obs_space
        self.act_space = act_space

        if act_space.__class__.__name__ != "Discrete":
            raise NotImplementedError("R_VITAPolicy currently supports Discrete action spaces only.")

        obs_total_dim = int(obs_space[0]) if isinstance(obs_space, list) else int(obs_space.shape[0])
        state_total_dim = int(cent_obs_space[0]) if isinstance(cent_obs_space, list) else int(cent_obs_space.shape[0])

        self.use_stacked_frames = bool(getattr(args, "use_stacked_frames", False))
        self.history_length = int(getattr(args, "stacked_frames", 1) if self.use_stacked_frames else 1)
        self.history_length = max(1, self.history_length)
        if obs_total_dim % self.history_length != 0:
            raise ValueError(f"obs_dim={obs_total_dim} must be divisible by history_length={self.history_length}")
        if state_total_dim % self.history_length != 0:
            raise ValueError(f"state_dim={state_total_dim} must be divisible by history_length={self.history_length}")

        self.obs_dim = obs_total_dim // self.history_length
        self.state_dim = state_total_dim // self.history_length
        self.action_dim = int(act_space.n)

        agent_cfg = VITAAgentConfig(
            obs_dim=self.obs_dim,
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hidden_dim=int(getattr(args, "hidden_size", 64)),
            latent_dim=int(getattr(args, "vita_latent_dim", 64)),
            trust_gamma=float(getattr(args, "vita_trust_gamma", 1.0)),
            kl_beta=float(getattr(args, "vita_kl_beta", 1e-3)),
            kl_free_bits=float(getattr(args, "vita_kl_free_bits", 0.0)),
            vib_consistency_weight=float(getattr(args, "vita_vib_consistency_weight", 0.0)),
            vib_consistency_noise_std=float(getattr(args, "vita_vib_consistency_noise_std", 0.0)),
            trust_lambda=float(getattr(args, "vita_trust_lambda", 0.1)),
            trust_node_weight=float(getattr(args, "vita_trust_node_weight", 1.0)),
            trust_malicious_weight=float(getattr(args, "vita_trust_malicious_weight", 1.0)),
            trust_preliminary_edge_weight=float(
                getattr(args, "vita_trust_preliminary_edge_weight", 0.5)
            ),
            trust_margin_weight=float(getattr(args, "vita_trust_margin_weight", 0.5)),
            trust_margin=float(getattr(args, "vita_trust_margin", 0.1)),
            trust_action_loss_weight=float(getattr(args, "vita_trust_action_loss_weight", 1.0)),
            trust_reliability_mix=float(getattr(args, "vita_trust_reliability_mix", 0.5)),
            trust_utility_mix=float(getattr(args, "vita_trust_utility_mix", 0.6)),
            trust_counterfactual_mix=float(getattr(args, "vita_trust_counterfactual_mix", 0.5)),
            trust_counterfactual_margin=float(getattr(args, "vita_trust_counterfactual_margin", 0.02)),
            trust_counterfactual_weight=float(getattr(args, "vita_trust_counterfactual_weight", 1.0)),
            trust_consistency_mix=float(getattr(args, "vita_trust_consistency_mix", 0.0)),
            trust_consistency_weight=float(getattr(args, "vita_trust_consistency_weight", 0.0)),
            trust_consistency_margin=float(getattr(args, "vita_trust_consistency_margin", 0.05)),
            trust_consistency_noise_std=float(getattr(args, "vita_trust_consistency_noise_std", 0.0)),
            max_neighbors=int(getattr(args, "vita_max_neighbors", 4)),
            comm_dropout=float(getattr(args, "vita_comm_dropout", 0.1)),
            enable_trust=not bool(getattr(args, "vita_disable_trust", False)),
            enable_kl=not bool(getattr(args, "vita_disable_kl", False)),
            bypass_vib=bool(getattr(args, "vita_bypass_vib", False)),
            vib_deterministic=bool(getattr(args, "vita_vib_deterministic", False)),
            attention_only=bool(getattr(args, "vita_attention_only", False)),
            trust_hard_topk=bool(getattr(args, "vita_trust_hard_topk", False)),
            trust_topk_k=int(getattr(args, "vita_trust_topk_k", 0)),
            trust_gate_floor=float(getattr(args, "vita_trust_gate_floor", 0.0)),
            trust_malicious_gate_coef=float(getattr(args, "vita_trust_malicious_gate_coef", 1.0)),
            allocation_sharpness=float(getattr(args, "vita_allocation_sharpness", 1.0)),
            allocation_floor=float(getattr(args, "vita_allocation_floor", 0.0)),
            trust_pair_product=bool(getattr(args, "vita_trust_pair_product", False)),
            trust_gate_product=bool(getattr(args, "vita_trust_gate_product", False)),
            trust_decouple_allocation=bool(getattr(args, "vita_trust_decouple_allocation", False)),
            trust_use_utility_for_gate=not bool(getattr(args, "vita_trust_disable_utility_gate", False)),
            trust_attention_mode=str(
                getattr(args, "vita_trust_attention_mode", "legacy_coupled")
            ),
            trust_gate_threshold=float(getattr(args, "vita_trust_gate_threshold", 0.0)),
            attn_bias_coef=float(getattr(args, "vita_attn_bias_coef", 1.0)),
            enable_belief_router=bool(getattr(args, "vita_enable_belief_router", False)),
            belief_router_tau=float(getattr(args, "vita_belief_router_tau", 3.0)),
            belief_router_strength=float(getattr(args, "vita_belief_router_strength", 1.0)),
            belief_router_self_floor=float(getattr(args, "vita_belief_router_self_floor", 0.1)),
            belief_router_prior_weight=float(getattr(args, "vita_belief_router_prior_weight", 0.5)),
            belief_router_social_weight=float(getattr(args, "vita_belief_router_social_weight", 1.0)),
            belief_router_comm_quantile=float(getattr(args, "vita_belief_router_comm_quantile", 0.1)),
            belief_router_social_cap=float(getattr(args, "vita_belief_router_social_cap", 0.6)),
            belief_prior_loss_weight=float(getattr(args, "vita_belief_prior_loss_weight", 0.0)),
            belief_prior_loss_min_conf=float(getattr(args, "vita_belief_prior_loss_min_conf", 0.05)),
            enable_node_attack=bool(getattr(args, "vita_enable_node_attack", False)),
            node_attack_budget=float(getattr(args, "vita_node_attack_budget", 0.0)),
            node_attack_perturb_scale=float(getattr(args, "vita_node_attack_perturb_scale", 0.25)),
            enable_edge_attack=bool(getattr(args, "vita_enable_edge_attack", False)),
            edge_attack_drop_budget=float(getattr(args, "vita_edge_attack_drop_budget", 0.0)),
            edge_attack_stale_budget=float(getattr(args, "vita_edge_attack_stale_budget", 0.0)),
            edge_attack_perturb_budget=float(getattr(args, "vita_edge_attack_perturb_budget", 0.0)),
            edge_attack_perturb_scale=float(getattr(args, "vita_edge_attack_perturb_scale", 0.25)),
            edge_attack_relative_perturb=bool(
                getattr(args, "vita_edge_attack_relative_perturb", False)
            ),
            joint_attack_protocol=str(getattr(args, "vita_joint_attack_protocol", "legacy")),
            shared_attack_operator=str(
                getattr(args, "vita_shared_attack_operator", "norm_bounded_random")
            ),
            shared_attack_epsilon=float(getattr(args, "vita_shared_attack_epsilon", 0.25)),
            enable_dynamic_topk=bool(getattr(args, "vita_enable_dynamic_topk", False)),
            dynamic_topk_min_k=int(getattr(args, "vita_dynamic_topk_min_k", 1)),
            dynamic_topk_max_k=int(getattr(args, "vita_dynamic_topk_max_k", 3)),
            dynamic_topk_tau=float(getattr(args, "vita_dynamic_topk_tau", 0.25)),
            dynamic_topk_budget_weight=float(getattr(args, "vita_dynamic_topk_budget_weight", 0.1)),
            enable_receiver_threshold=bool(getattr(args, "vita_enable_receiver_threshold", False)),
            receiver_threshold_min=float(getattr(args, "vita_receiver_threshold_min", 0.05)),
            receiver_threshold_max=float(getattr(args, "vita_receiver_threshold_max", 0.55)),
            receiver_threshold_temperature=float(getattr(args, "vita_receiver_threshold_temperature", 0.15)),
            receiver_threshold_topk_k=int(getattr(args, "vita_receiver_threshold_topk_k", 0)),
            receiver_threshold_target_keep_rate=float(getattr(args, "vita_receiver_threshold_target_keep_rate", 0.4)),
            receiver_threshold_keep_weight=float(getattr(args, "vita_receiver_threshold_keep_weight", 0.0)),
            receiver_threshold_supervision_weight=float(
                getattr(args, "vita_receiver_threshold_supervision_weight", 0.0)
            ),
            enable_risk_constrained_routing=bool(
                getattr(args, "vita_enable_risk_constrained_routing", False)
            ),
            routing_useful_keep_target=float(
                getattr(args, "vita_routing_useful_keep_target", 0.95)
            ),
            routing_harmful_leak_budget=float(
                getattr(args, "vita_routing_harmful_leak_budget", 0.05)
            ),
            routing_useful_constraint_weight=float(
                getattr(args, "vita_routing_useful_constraint_weight", 0.1)
            ),
            routing_harmful_constraint_weight=float(
                getattr(args, "vita_routing_harmful_constraint_weight", 0.1)
            ),
            enable_recovery_aware_gate=bool(
                getattr(args, "vita_enable_recovery_aware_gate", False)
            ),
            receiver_recovery_threshold_min=float(
                getattr(args, "vita_receiver_recovery_threshold_min", 0.45)
            ),
            receiver_recovery_threshold_max=float(
                getattr(args, "vita_receiver_recovery_threshold_max", 0.85)
            ),
            enable_temporal_sender_reputation=bool(
                getattr(args, "vita_enable_temporal_sender_reputation", False)
            ),
            sender_reputation_mode=str(
                getattr(args, "vita_sender_reputation_mode", "legacy")
            ),
            reputation_initial_attack_prob=float(
                getattr(args, "vita_reputation_initial_attack_prob", 0.2)
            ),
            reputation_evidence_scale=float(getattr(args, "vita_reputation_evidence_scale", 1.0)),
            reputation_evidence_clip=float(getattr(args, "vita_reputation_evidence_clip", 2.0)),
            reputation_brier_weight=float(getattr(args, "vita_reputation_brier_weight", 0.0)),
            enable_message_recovery=bool(getattr(args, "vita_enable_message_recovery", False)),
            message_recovery_mode=str(
                getattr(args, "vita_message_recovery_mode", "learned")
            ),
            message_recovery_loss_weight=float(
                getattr(args, "vita_message_recovery_loss_weight", 0.0)
            ),
            message_recovery_confidence_weight=float(
                getattr(args, "vita_message_recovery_confidence_weight", 0.0)
            ),
            message_recovery_confidence_temperature=float(
                getattr(args, "vita_message_recovery_confidence_temperature", 0.5)
            ),
            message_recovery_good_quality_threshold=float(
                getattr(args, "vita_message_recovery_good_quality_threshold", 0.8)
            ),
            enable_sampled_message_value_debug=bool(
                getattr(args, "vita_enable_sampled_message_value_debug", False)
            ),
            enable_online_spatiotemporal_attribution=bool(
                getattr(
                    args,
                    "vita_enable_online_spatiotemporal_attribution",
                    False,
                )
            ),
            online_routing_mode=str(
                getattr(args, "vita_online_routing_mode", "joint")
            ),
            online_residual_threshold=float(
                getattr(args, "vita_online_residual_threshold", 0.08221648901700976)
            ),
            online_residual_temperature=float(
                getattr(args, "vita_online_residual_temperature", 0.01)
            ),
            enable_online_abstention_attention=bool(
                getattr(args, "vita_enable_online_abstention_attention", False)
            ),
            online_self_logit_init=float(
                getattr(args, "vita_online_self_logit_init", -2.0)
            ),
            online_link_attack_prob=float(
                getattr(args, "vita_online_link_attack_prob", 0.1)
            ),
            online_false_positive_rate=float(
                getattr(args, "vita_online_false_positive_rate", 0.01)
            ),
            online_min_total_availability=float(
                getattr(args, "vita_online_min_total_availability", 1e-4)
            ),
        )

        self.agent = VITAAgent(agent_cfg).to(device)
        freeze_message_representation = bool(
            getattr(args, "vita_freeze_message_representation", False)
        ) or agent_cfg.enable_online_spatiotemporal_attribution
        if agent_cfg.enable_online_spatiotemporal_attribution:
            checkpoint_path = str(
                getattr(args, "vita_clean_predictor_checkpoint", "")
            ).strip()
            if not checkpoint_path:
                raise ValueError(
                    "vita_clean_predictor_checkpoint is required when online "
                    "spatiotemporal attribution is enabled"
                )
            payload = torch.load(checkpoint_path, map_location=device)
            state_dict = payload.get("state_dict") if isinstance(payload, dict) else None
            if not isinstance(state_dict, dict):
                raise ValueError("Clean predictor checkpoint has no state_dict")
            self.agent.clean_message_predictor.load_state_dict(state_dict, strict=True)
            self.agent.clean_message_predictor.requires_grad_(False)
            self.agent.clean_message_predictor.eval()
        if freeze_message_representation:
            # Online predictor calibration is tied to the Full-VITA feature
            # space. The paired control uses the same freeze for fairness.
            self.agent.actor_encoder.requires_grad_(False)
            self.agent.comm_encoder.requires_grad_(False)
        # Expose actor/critic attributes for compatibility with on-policy runners (save/restore, mode switches).
        # VITA uses a single module with disjoint actor/critic parameter subsets.
        self.actor = self.agent
        self.critic = self.agent

        comm_params = []
        if self.agent.vib_gat is not None:
            comm_params = list(self.agent.vib_gat.parameters())

        trust_params = list(self.agent.trust_predictor.parameters()) if self.agent.cfg.enable_trust else []

        actor_params = [
            parameter
            for parameter in chain(
                self.agent.actor_encoder.parameters(),
                self.agent.comm_encoder.parameters(),
                trust_params,
                comm_params,
                self.agent.residual.parameters(),
                self.agent.prior_norm.parameters(),
                self.agent.prior_predictor.parameters(),
                self.agent.dynamic_topk_router.parameters(),
                self.agent.receiver_threshold_router.parameters(),
                self.agent.message_recovery.parameters(),
                self.agent.neighbor_norm.parameters(),
                self.agent.policy_head.parameters(),
            )
            if parameter.requires_grad
        ]
        critic_params = list(
            chain(
                self.agent.critic_encoder.parameters(),
                self.agent.critic_mlp.parameters(),
                self.agent.value_head.parameters(),
            )
        )

        self.actor_optimizer = torch.optim.Adam(
            actor_params, lr=self.lr, eps=self.opti_eps, weight_decay=self.weight_decay
        )
        self.critic_optimizer = torch.optim.Adam(
            critic_params, lr=self.critic_lr, eps=self.opti_eps, weight_decay=self.weight_decay
        )

        self._actor_params = actor_params
        self._critic_params = critic_params

        self._neighbor_obs: Optional[np.ndarray] = None
        self._neighbor_masks: Optional[np.ndarray] = None
        self._neighbor_actions: Optional[np.ndarray] = None
        self._neighbor_malicious: Optional[np.ndarray] = None
        self._neighbor_node_prior: Optional[np.ndarray] = None
        self._neighbor_channel_masks: Optional[np.ndarray] = None
        self._neighbor_channel_noise: Optional[np.ndarray] = None
        self._neighbor_node_attack_direction: Optional[np.ndarray] = None
        self._neighbor_sender_ids: Optional[np.ndarray] = None
        self._online_summary_evidence: Optional[np.ndarray] = None
        self._online_summary_confidence: Optional[np.ndarray] = None
        self._online_predictor_hidden_state: Optional[np.ndarray] = None
        self._online_predictor_last_message: Optional[np.ndarray] = None
        self._online_predictor_history_available: Optional[np.ndarray] = None
        self.last_node_attack_posterior: Optional[np.ndarray] = None
        self.last_online_edge_attack_posterior: Optional[np.ndarray] = None
        self.last_online_local_evidence: Optional[np.ndarray] = None
        self.last_online_local_evidence_available: Optional[np.ndarray] = None
        self.last_online_predictor_hidden_state: Optional[np.ndarray] = None
        self.last_online_predictor_last_message: Optional[np.ndarray] = None
        self.last_online_predictor_history_available: Optional[np.ndarray] = None
        self.enable_act_debug = False
        self.last_act_debug: dict[str, np.ndarray] = {}
        self.last_eval_critic_value: np.ndarray | None = None
        self._attack_pgd_steps = int(
            max(1, getattr(args, "vita_attack_pgd_steps", 5))
        )
        self._attack_pgd_step_size = float(
            max(1e-6, getattr(args, "vita_attack_pgd_step_size", 0.5))
        )
        self._num_agents = int(getattr(args, "num_agents", 1))
        self.last_attack_debug: dict[str, float] = {}


        self._vita_comm_delay = int(getattr(args, "vita_comm_delay_updates", 0))
        self._vita_comm_warmup = int(getattr(args, "vita_comm_warmup_updates", 0))
        self._vita_comm_full_warmup = int(getattr(args, "vita_comm_full_warmup_updates", 0))
        legacy_trust_delay = int(getattr(args, "vita_trust_delay_updates", 0))
        legacy_trust_warmup = int(getattr(args, "vita_trust_warmup_updates", 0))
        self._vita_trust_gate_delay = _resolve_schedule(
            getattr(args, "vita_trust_gate_delay_updates", -1),
            legacy_trust_delay,
        )
        self._vita_trust_gate_warmup = _resolve_schedule(
            getattr(args, "vita_trust_gate_warmup_updates", -1),
            legacy_trust_warmup,
        )

        self.update_schedules(0)

    def actor_parameters(self):
        return self._actor_params

    def critic_parameters(self):
        return self._critic_params

    def lr_decay(self, episode: int, episodes: int) -> None:
        update_linear_schedule(self.actor_optimizer, episode, episodes, self.lr)
        update_linear_schedule(self.critic_optimizer, episode, episodes, self.critic_lr)

    def update_schedules(self, update: int) -> None:
        update = int(update)

        comm_elapsed = update - self._vita_comm_delay
        comm_coeff = _comm_schedule_coeff(comm_elapsed, self._vita_comm_warmup, self._vita_comm_full_warmup)
        self.agent.set_comm_strength(comm_coeff)
        self.agent.set_comm_enabled(comm_coeff > 0.0)

        trust_elapsed = update - self._vita_trust_gate_delay
        trust_gate = _schedule_coeff(trust_elapsed, self._vita_trust_gate_warmup)
        self.agent.set_trust_strength(trust_gate)

    def set_step_context(
        self,
        neighbor_obs: np.ndarray,
        neighbor_masks: np.ndarray,
        neighbor_actions: Optional[np.ndarray] = None,
        neighbor_malicious: Optional[np.ndarray] = None,
        neighbor_node_prior: Optional[np.ndarray] = None,
        neighbor_channel_masks: Optional[np.ndarray] = None,
        neighbor_channel_noise: Optional[np.ndarray] = None,
        neighbor_node_attack_direction: Optional[np.ndarray] = None,
        online_summary_evidence: Optional[np.ndarray] = None,
        neighbor_sender_ids: Optional[np.ndarray] = None,
        online_summary_confidence: Optional[np.ndarray] = None,
        online_predictor_hidden_state: Optional[np.ndarray] = None,
        online_predictor_last_message: Optional[np.ndarray] = None,
        online_predictor_history_available: Optional[np.ndarray] = None,
    ) -> None:
        self._neighbor_obs = neighbor_obs
        self._neighbor_masks = neighbor_masks
        self._neighbor_actions = neighbor_actions
        self._neighbor_malicious = neighbor_malicious
        self._neighbor_node_prior = neighbor_node_prior
        self._neighbor_channel_masks = neighbor_channel_masks
        self._neighbor_channel_noise = neighbor_channel_noise
        self._neighbor_node_attack_direction = neighbor_node_attack_direction
        self._online_summary_evidence = online_summary_evidence
        self._neighbor_sender_ids = neighbor_sender_ids
        self._online_summary_confidence = online_summary_confidence
        self._online_predictor_hidden_state = online_predictor_hidden_state
        self._online_predictor_last_message = online_predictor_last_message
        self._online_predictor_history_available = (
            online_predictor_history_available
        )

    def _online_step_kwargs(self) -> Dict[str, torch.Tensor]:
        if not self.agent.cfg.enable_online_spatiotemporal_attribution:
            return {}
        values = {
            "online_summary_evidence": self._online_summary_evidence,
            "online_summary_confidence": self._online_summary_confidence,
            "online_predictor_hidden_state": self._online_predictor_hidden_state,
            "online_predictor_last_message": self._online_predictor_last_message,
            "online_predictor_history_available": (
                self._online_predictor_history_available
            ),
        }
        missing = [name for name, value in values.items() if value is None]
        if missing:
            raise RuntimeError(
                "Online VITA step context is incomplete: " + ", ".join(missing)
            )
        return {
            name: check(value).to(device=self.device, dtype=torch.float32)
            for name, value in values.items()
        }

    def _capture_online_output(self, out: Dict[str, torch.Tensor]) -> None:
        if not self.agent.cfg.enable_online_spatiotemporal_attribution:
            return
        mapping = {
            "last_online_edge_attack_posterior": "online_edge_attack_posterior",
            "last_online_local_evidence": "online_local_evidence",
            "last_online_local_evidence_available": (
                "online_local_evidence_available"
            ),
            "last_online_predictor_hidden_state": (
                "online_predictor_hidden_state"
            ),
            "last_online_predictor_last_message": (
                "online_predictor_last_message"
            ),
            "last_online_predictor_history_available": (
                "online_predictor_history_available"
            ),
        }
        for attribute, key in mapping.items():
            value = out.get(key)
            setattr(
                self,
                attribute,
                None if value is None else value.detach().cpu().numpy(),
            )

    def _unpack_online_context(
        self,
        online_context: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        if not self.agent.cfg.enable_online_spatiotemporal_attribution:
            return {}
        if online_context is None:
            raise RuntimeError("Online VITA PPO context is missing")
        predictor = self.agent.clean_message_predictor
        if predictor is None:
            raise RuntimeError("Online VITA predictor is missing")
        hidden_dim = int(predictor.cfg.hidden_dim)
        message_dim = int(predictor.cfg.message_dim)
        expected = hidden_dim + message_dim + 3
        if online_context.size(-1) != expected:
            raise ValueError(
                f"Online VITA context dim {online_context.size(-1)} != {expected}"
            )
        summary_evidence, summary_confidence, history = torch.split(
            online_context[..., :3], 1, dim=-1
        )
        hidden = online_context[..., 3 : 3 + hidden_dim]
        last = online_context[..., 3 + hidden_dim :]
        return {
            "online_summary_evidence": summary_evidence,
            "online_summary_confidence": summary_confidence,
            "online_predictor_hidden_state": hidden,
            "online_predictor_last_message": last,
            "online_predictor_history_available": history,
        }

    def _reshape_obs_seq(self, obs_flat: torch.Tensor) -> torch.Tensor:
        if self.history_length == 1:
            return obs_flat.unsqueeze(1)
        frames = obs_flat.view(obs_flat.size(0), self.history_length, self.obs_dim)
        past = frames[:, :-1].flip(dims=[1])
        current = frames[:, -1:].contiguous()
        return torch.cat([past, current], dim=1)

    def _reshape_neighbor_seq(self, neighbor_obs_flat: torch.Tensor) -> torch.Tensor:
        if self.history_length == 1:
            return neighbor_obs_flat.unsqueeze(2)
        frames = neighbor_obs_flat.view(neighbor_obs_flat.size(0), neighbor_obs_flat.size(1), self.history_length, self.obs_dim)
        past = frames[:, :, :-1].flip(dims=[2])
        current = frames[:, :, -1:].contiguous()
        return torch.cat([past, current], dim=2)

    def _extract_current_state(self, cent_obs_flat: torch.Tensor) -> torch.Tensor:
        if self.history_length == 1:
            return cent_obs_flat
        frames = cent_obs_flat.view(cent_obs_flat.size(0), self.history_length, self.state_dim)
        return frames[:, -1].contiguous()

    def get_actions(
        self,
        cent_obs,
        obs,
        rnn_states_actor,
        rnn_states_critic,
        masks,
        available_actions=None,
        deterministic: bool = False,
    ):
        if self.agent.cfg.shared_attack_operator == DECISION_AWARE_L2_PGD:
            raise RuntimeError(
                "decision-aware PGD is evaluation-only and cannot run in "
                "the rollout/training get_actions path"
            )
        if self._neighbor_obs is None or self._neighbor_masks is None:
            raise RuntimeError("VITA step context (neighbor_obs/masks) was not set before get_actions().")

        cent_obs = check(cent_obs).to(device=self.device, dtype=torch.float32)
        obs = check(obs).to(device=self.device, dtype=torch.float32)
        rnn_states_actor = check(rnn_states_actor).to(device=self.device, dtype=torch.float32)
        rnn_states_critic = check(rnn_states_critic).to(device=self.device, dtype=torch.float32)
        masks = check(masks).to(device=self.device, dtype=torch.float32)
        if available_actions is not None:
            available_actions = check(available_actions).to(device=self.device, dtype=torch.float32)

        neighbor_obs = check(self._neighbor_obs).to(device=self.device, dtype=torch.float32)
        neighbor_masks = check(self._neighbor_masks).to(device=self.device, dtype=torch.float32)
        neighbor_actions = None
        if self._neighbor_actions is not None:
            neighbor_actions = check(self._neighbor_actions).to(device=self.device, dtype=torch.float32)
        neighbor_malicious = None
        if self._neighbor_malicious is not None:
            neighbor_malicious = check(self._neighbor_malicious).to(device=self.device, dtype=torch.float32)
        neighbor_node_prior = None
        if self._neighbor_node_prior is not None:
            neighbor_node_prior = check(self._neighbor_node_prior).to(device=self.device, dtype=torch.float32)
        neighbor_channel_masks = None
        if self._neighbor_channel_masks is not None:
            neighbor_channel_masks = check(self._neighbor_channel_masks).to(device=self.device, dtype=torch.float32)
        neighbor_channel_noise = None
        if self._neighbor_channel_noise is not None:
            neighbor_channel_noise = check(self._neighbor_channel_noise).to(device=self.device, dtype=torch.float32)
        neighbor_node_attack_direction = None
        if self._neighbor_node_attack_direction is not None:
            neighbor_node_attack_direction = check(self._neighbor_node_attack_direction).to(
                device=self.device, dtype=torch.float32
            )
        if rnn_states_actor.dim() != 3 or rnn_states_actor.size(1) != 1:
            raise ValueError("VITA expects rnn_states_actor to have shape [B, 1, H].")
        if rnn_states_critic.dim() != 3 or rnn_states_critic.size(1) != 1:
            raise ValueError("VITA expects rnn_states_critic to have shape [B, 1, H].")

        obs_seq = self._reshape_obs_seq(obs)
        state = self._extract_current_state(cent_obs)
        neighbor_seq = self._reshape_neighbor_seq(neighbor_obs)

        out = self.agent.act(
            obs_seq,
            state,
            neighbor_seq,
            neighbor_masks,
            neighbor_channel_masks,
            neighbor_channel_noise,
            neighbor_actions,
            neighbor_malicious,
            neighbor_node_prior,
            rnn_states_actor[:, 0],
            rnn_states_critic[:, 0],
            masks,
            available_actions,
            node_attack_direction=neighbor_node_attack_direction,
            deterministic=deterministic,
            **self._online_step_kwargs(),
        )

        values = out["values"]
        actions = out["actions"]
        action_log_probs = out["log_probs"]
        next_rnn_actor = out["next_actor_state"].unsqueeze(1)
        next_rnn_critic = out["next_critic_state"].unsqueeze(1)
        self.last_node_attack_posterior = out["node_attack_posterior"].detach().cpu().numpy()
        self._capture_online_output(out)
        return values, actions, action_log_probs, next_rnn_actor, next_rnn_critic

    def get_values(self, cent_obs, rnn_states_critic, masks):
        cent_obs = check(cent_obs).to(device=self.device, dtype=torch.float32)
        rnn_states_critic = check(rnn_states_critic).to(device=self.device, dtype=torch.float32)
        masks = check(masks).to(device=self.device, dtype=torch.float32)

        state = self._extract_current_state(cent_obs)
        values, _ = self.agent.get_values(state, rnn_states_critic[:, 0], masks)
        return values

    def get_values_with_state(self, cent_obs, rnn_states_critic, masks):
        cent_obs = check(cent_obs).to(device=self.device, dtype=torch.float32)
        rnn_states_critic = check(rnn_states_critic).to(
            device=self.device, dtype=torch.float32
        )
        masks = check(masks).to(device=self.device, dtype=torch.float32)
        state = self._extract_current_state(cent_obs)
        values, next_state = self.agent.get_values(
            state, rnn_states_critic[:, 0], masks
        )
        self.last_eval_critic_value = values.detach().cpu().numpy()
        return values, next_state.unsqueeze(1)

    def evaluate_actions_vita(
        self,
        cent_obs,
        obs,
        rnn_states_actor,
        rnn_states_critic,
        neighbor_obs,
        neighbor_actions,
        neighbor_masks,
        neighbor_node_prior,
        neighbor_channel_masks,
        neighbor_node_attack_direction,
        neighbor_channel_noise,
        neighbor_malicious,
        online_context,
        action,
        masks,
        available_actions=None,
        active_masks=None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Dict[str, float],
    ]:
        cent_obs = check(cent_obs).to(device=self.device, dtype=torch.float32)
        obs = check(obs).to(device=self.device, dtype=torch.float32)
        rnn_states_actor = check(rnn_states_actor).to(device=self.device, dtype=torch.float32)
        rnn_states_critic = check(rnn_states_critic).to(device=self.device, dtype=torch.float32)
        neighbor_obs = check(neighbor_obs).to(device=self.device, dtype=torch.float32)
        neighbor_actions = check(neighbor_actions).to(device=self.device, dtype=torch.float32)
        neighbor_masks = check(neighbor_masks).to(device=self.device, dtype=torch.float32)
        neighbor_node_prior = None if neighbor_node_prior is None else check(neighbor_node_prior).to(
            device=self.device, dtype=torch.float32
        )
        neighbor_channel_masks = None if neighbor_channel_masks is None else check(neighbor_channel_masks).to(device=self.device, dtype=torch.float32)
        neighbor_node_attack_direction = (
            None if neighbor_node_attack_direction is None else check(neighbor_node_attack_direction).to(device=self.device, dtype=torch.float32)
        )
        neighbor_channel_noise = None if neighbor_channel_noise is None else check(neighbor_channel_noise).to(device=self.device, dtype=torch.float32)
        neighbor_malicious = None if neighbor_malicious is None else check(neighbor_malicious).to(device=self.device, dtype=torch.float32)
        online_context = (
            None if online_context is None else check(online_context).to(device=self.device, dtype=torch.float32)
        )
        action = check(action).to(device=self.device)
        masks = check(masks).to(device=self.device, dtype=torch.float32)
        if available_actions is not None:
            available_actions = check(available_actions).to(device=self.device, dtype=torch.float32)
        if active_masks is not None:
            active_masks = check(active_masks).to(device=self.device, dtype=torch.float32)

        if rnn_states_actor.dim() != 3 or rnn_states_actor.size(1) != 1:
            raise ValueError("VITA expects rnn_states_actor to have shape [B, 1, H].")
        if rnn_states_critic.dim() != 3 or rnn_states_critic.size(1) != 1:
            raise ValueError("VITA expects rnn_states_critic to have shape [B, 1, H].")

        if obs.size(0) == rnn_states_actor.size(0):
            obs_seq = self._reshape_obs_seq(obs)
            state = self._extract_current_state(cent_obs)
            neighbor_seq = self._reshape_neighbor_seq(neighbor_obs)

            eval_out = self.agent.evaluate_actions(
                obs_seq,
                state,
                neighbor_seq,
                neighbor_masks,
                neighbor_channel_masks,
                neighbor_channel_noise,
                neighbor_actions,
                neighbor_malicious,
                neighbor_node_prior,
                action,
                rnn_states_actor[:, 0],
                rnn_states_critic[:, 0],
                masks,
                available_actions,
                node_attack_direction=neighbor_node_attack_direction,
                **self._unpack_online_context(online_context),
            )
            log_probs = eval_out["log_probs"]
            entropy = eval_out["entropy"]
            values = eval_out["values"]
            kl_loss = eval_out["kl_loss"]
            trust_loss = eval_out["trust_loss"]
            vib_consistency_loss = eval_out["vib_consistency_loss"]
            belief_prior_loss = eval_out["belief_prior_loss"]
            debug = {
                "kl_raw": float(eval_out["kl_raw"].item()),
                "vib_consistency_loss": float(eval_out["vib_consistency_loss"].item()),
                "vib_consistency_raw": float(eval_out["vib_consistency_raw"].item()),
                "belief_prior_loss": float(eval_out["belief_prior_loss"].item()),
                "belief_error": float(eval_out["belief_error"].item()),
                "belief_self_conf": float(eval_out["belief_self_conf"].item()),
                "belief_comm_conf": float(eval_out["belief_comm_conf"].item()),
                "reliable_evidence_mass": float(eval_out["reliable_evidence_mass"].item()),
                "route_w_self": float(eval_out["route_w_self"].item()),
                "route_w_social": float(eval_out["route_w_social"].item()),
                "route_w_prior": float(eval_out["route_w_prior"].item()),
                "trust_score_mean": float(eval_out["trust_score_mean"].item()),
                "trust_gate_ratio": float(eval_out["trust_gate_ratio"].item()),
                "comm_valid_neighbors": float(eval_out["comm_valid_neighbors"].item()),
                "comm_kept_neighbors": float(eval_out["comm_kept_neighbors"].item()),
                "comm_strength": float(eval_out["comm_strength"].item()),
                "trust_strength": float(eval_out["trust_strength"].item()),
                "comm_enabled": float(eval_out["comm_enabled"].item()),
                "node_attack_rate": float(eval_out["node_attack_rate"].item()),
                "edge_attack_rate": float(eval_out["edge_attack_rate"].item()),
                "comm_malicious_ratio": float(eval_out["comm_malicious_ratio"].item()),
                "trust_malicious_gap": float(eval_out["trust_malicious_gap"].item()),
                "malicious_acc": float(eval_out["malicious_acc"].item()),
                "malicious_precision": float(eval_out["malicious_precision"].item()),
                "malicious_recall": float(eval_out["malicious_recall"].item()),
                "malicious_f1": float(eval_out["malicious_f1"].item()),
                "malicious_pred_pos_rate": float(eval_out["malicious_pred_pos_rate"].item()),
                "malicious_target_pos_rate": float(eval_out["malicious_target_pos_rate"].item()),
                "node_attack_acc": float(eval_out["node_attack_acc"].item()),
                "node_attack_precision": float(eval_out["node_attack_precision"].item()),
                "node_attack_recall": float(eval_out["node_attack_recall"].item()),
                "node_attack_f1": float(eval_out["node_attack_f1"].item()),
                "node_reputation_prior_mean": float(eval_out["node_reputation_prior_mean"].item()),
                "node_reputation_posterior_mean": float(eval_out["node_reputation_posterior_mean"].item()),
                "node_reputation_attacked_mean": float(eval_out["node_reputation_attacked_mean"].item()),
                "node_reputation_clean_mean": float(eval_out["node_reputation_clean_mean"].item()),
                "node_reputation_gap": float(eval_out["node_reputation_gap"].item()),
                "node_evidence_abs_mean": float(eval_out["node_evidence_abs_mean"].item()),
                "node_evidence_weight_mean": float(eval_out["node_evidence_weight_mean"].item()),
                "preliminary_edge_attack_mean": float(eval_out["preliminary_edge_attack_mean"].item()),
                "kept_malicious_ratio": float(eval_out["kept_malicious_ratio"].item()),
                "dropped_malicious_ratio": float(eval_out["dropped_malicious_ratio"].item()),
                "malicious_keep_ratio": float(eval_out["malicious_keep_ratio"].item()),
                "clean_keep_ratio": float(eval_out["clean_keep_ratio"].item()),
                "clean_message_keep_ratio": float(eval_out["clean_message_keep_ratio"].item()),
                "attacked_node_message_leakage_ratio": float(eval_out["attacked_node_message_leakage_ratio"].item()),
                "online_availability_mean": float(eval_out["online_availability_mean"].item()),
                "online_self_attention_mean": float(eval_out["online_self_attention_mean"].item()),
                "online_clean_message_availability": float(eval_out["online_clean_message_availability"].item()),
                "online_attacked_node_availability": float(eval_out["online_attacked_node_availability"].item()),
                "online_recoverable_link_availability": float(eval_out["online_recoverable_link_availability"].item()),
                "online_recoverable_link_recovery_weight": float(eval_out["online_recoverable_link_recovery_weight"].item()),
                "online_edge_posterior_attacked_mean": float(eval_out["online_edge_posterior_attacked_mean"].item()),
                "online_edge_posterior_clean_mean": float(eval_out["online_edge_posterior_clean_mean"].item()),
                "online_edge_posterior_gap": float(eval_out["online_edge_posterior_gap"].item()),
                "recoverable_link_keep_ratio": float(eval_out["recoverable_link_keep_ratio"].item()),
                "good_recovery_keep_ratio": float(eval_out["good_recovery_keep_ratio"].item()),
                "bad_recovery_keep_ratio": float(eval_out["bad_recovery_keep_ratio"].item()),
                "quality_weighted_harmful_keep_ratio": float(eval_out["quality_weighted_harmful_keep_ratio"].item()),
                "routing_constraint_loss": float(eval_out["routing_constraint_loss"].item()),
                "useful_message_keep_ratio": float(eval_out["useful_message_keep_ratio"].item()),
                "harmful_message_leakage_ratio": float(eval_out["harmful_message_leakage_ratio"].item()),
                "useful_keep_violation": float(eval_out["useful_keep_violation"].item()),
                "harmful_leak_violation": float(eval_out["harmful_leak_violation"].item()),
                "attacked_node_keep_ratio": float(eval_out["attacked_node_keep_ratio"].item()),
                "attacked_edge_keep_ratio": float(eval_out["attacked_edge_keep_ratio"].item()),
                "receiver_threshold_mean": float(eval_out["receiver_threshold_mean"].item()),
                "receiver_clean_threshold_mean": float(eval_out["receiver_clean_threshold_mean"].item()),
                "receiver_recovery_threshold_mean": float(eval_out["receiver_recovery_threshold_mean"].item()),
                "receiver_keep_rate": float(eval_out["receiver_keep_rate"].item()),
                "receiver_clean_keep_rate": float(eval_out["receiver_clean_keep_rate"].item()),
                "receiver_recovery_keep_rate": float(eval_out["receiver_recovery_keep_rate"].item()),
                "receiver_threshold_candidate_count": float(eval_out["receiver_threshold_candidate_count"].item()),
                "receiver_threshold_under_topk_rate": float(eval_out["receiver_threshold_under_topk_rate"].item()),
                "receiver_topk_mask_agreement": float(eval_out["receiver_topk_mask_agreement"].item()),
                "receiver_topk_selected_count": float(eval_out["receiver_topk_selected_count"].item()),
                "receiver_topk_keep_rate": float(eval_out["receiver_topk_keep_rate"].item()),
                "receiver_threshold_loss": float(eval_out["receiver_threshold_loss"].item()),
                "receiver_gate_supervision_loss": float(eval_out["receiver_gate_supervision_loss"].item()),
                "message_recovery_loss": float(eval_out["message_recovery_loss"].item()),
                "message_recovery_raw": float(eval_out["message_recovery_raw"].item()),
                "recovery_confidence_mean": float(eval_out["recovery_confidence_mean"].item()),
                "recovery_active_ratio": float(eval_out["recovery_active_ratio"].item()),
                "recovered_drop_ratio": float(eval_out["recovered_drop_ratio"].item()),
            }

            if self._use_policy_active_masks and active_masks is not None:
                denom = active_masks.sum().clamp_min(1.0)
                dist_entropy = (entropy * active_masks).sum() / denom
            else:
                dist_entropy = entropy.mean()
            return values, log_probs, dist_entropy, kl_loss, trust_loss, vib_consistency_loss, belief_prior_loss, debug

        # Sequence mode (T*N, ...) with initial hidden states (N, ...)
        N = rnn_states_actor.size(0)
        if obs.size(0) % N != 0:
            raise ValueError(f"obs batch {obs.size(0)} not divisible by N={N} for recurrent evaluation.")
        T = int(obs.size(0) // N)

        obs = obs.view(T, N, -1)
        cent_obs = cent_obs.view(T, N, -1)
        action = action.view(T, N, -1)
        masks = masks.view(T, N, -1)
        if available_actions is not None:
            available_actions = available_actions.view(T, N, -1)
        if active_masks is not None:
            active_masks = active_masks.view(T, N, -1)
        neighbor_obs = neighbor_obs.view(T, N, neighbor_obs.size(1), -1)
        neighbor_actions = neighbor_actions.view(T, N, neighbor_actions.size(1), -1)
        neighbor_masks = neighbor_masks.view(T, N, neighbor_masks.size(1), -1)
        if neighbor_node_prior is not None:
            neighbor_node_prior = neighbor_node_prior.view(T, N, neighbor_node_prior.size(1), -1)
        if neighbor_channel_masks is not None:
            neighbor_channel_masks = neighbor_channel_masks.view(T, N, neighbor_channel_masks.size(1), -1)
        if neighbor_node_attack_direction is not None:
            neighbor_node_attack_direction = neighbor_node_attack_direction.view(
                T, N, neighbor_node_attack_direction.size(1), neighbor_node_attack_direction.size(2)
            )
        if neighbor_channel_noise is not None:
            neighbor_channel_noise = neighbor_channel_noise.view(T, N, neighbor_channel_noise.size(1), neighbor_channel_noise.size(2))
        if neighbor_malicious is not None:
            neighbor_malicious = neighbor_malicious.view(T, N, neighbor_malicious.size(1), -1)
        if online_context is not None:
            online_context = online_context.view(
                T, N, online_context.size(1), online_context.size(2)
            )

        log_probs_list = []
        entropy_list = []
        values_list = []
        kl_list = []
        trust_list = []
        vib_consistency_list = []
        belief_prior_list = []
        kl_raw_list = []
        vib_consistency_raw_list = []
        belief_error_list = []
        belief_self_conf_list = []
        belief_comm_conf_list = []
        reliable_evidence_mass_list = []
        route_w_self_list = []
        route_w_social_list = []
        route_w_prior_list = []
        trust_mean_list = []
        trust_gate_ratio_list = []
        comm_valid_neighbors_list = []
        comm_kept_neighbors_list = []
        node_attack_rate_list = []
        edge_attack_rate_list = []
        comm_malicious_ratio_list = []
        trust_malicious_gap_list = []
        malicious_acc_list = []
        malicious_precision_list = []
        malicious_recall_list = []
        malicious_f1_list = []
        malicious_pred_pos_rate_list = []
        malicious_target_pos_rate_list = []
        node_attack_acc_list = []
        node_attack_precision_list = []
        node_attack_recall_list = []
        node_attack_f1_list = []
        node_reputation_prior_mean_list = []
        node_reputation_posterior_mean_list = []
        node_reputation_attacked_mean_list = []
        node_reputation_clean_mean_list = []
        node_reputation_gap_list = []
        node_evidence_abs_mean_list = []
        node_evidence_weight_mean_list = []
        preliminary_edge_attack_mean_list = []
        kept_malicious_ratio_list = []
        dropped_malicious_ratio_list = []
        malicious_keep_ratio_list = []
        clean_keep_ratio_list = []
        clean_message_keep_ratio_list = []
        online_availability_mean_list = []
        online_self_attention_mean_list = []
        online_clean_message_availability_list = []
        online_attacked_node_availability_list = []
        online_recoverable_link_availability_list = []
        online_recoverable_link_recovery_weight_list = []
        online_edge_posterior_attacked_mean_list = []
        online_edge_posterior_clean_mean_list = []
        online_edge_posterior_gap_list = []
        attacked_node_message_leakage_ratio_list = []
        recoverable_link_keep_ratio_list = []
        good_recovery_keep_ratio_list = []
        bad_recovery_keep_ratio_list = []
        quality_weighted_harmful_keep_ratio_list = []
        routing_constraint_loss_list = []
        useful_message_keep_ratio_list = []
        harmful_message_leakage_ratio_list = []
        useful_keep_violation_list = []
        harmful_leak_violation_list = []
        attacked_node_keep_ratio_list = []
        attacked_edge_keep_ratio_list = []
        receiver_threshold_mean_list = []
        receiver_clean_threshold_mean_list = []
        receiver_recovery_threshold_mean_list = []
        receiver_keep_rate_list = []
        receiver_clean_keep_rate_list = []
        receiver_recovery_keep_rate_list = []
        receiver_threshold_candidate_count_list = []
        receiver_threshold_under_topk_rate_list = []
        receiver_topk_mask_agreement_list = []
        receiver_topk_selected_count_list = []
        receiver_topk_keep_rate_list = []
        receiver_threshold_loss_list = []
        receiver_gate_supervision_loss_list = []
        message_recovery_loss_list = []
        message_recovery_raw_list = []
        recovery_confidence_mean_list = []
        recovery_active_ratio_list = []
        recovered_drop_ratio_list = []
        node_keep_mean_list = []
        edge_keep_mean_list = []
        comm_strength = None
        comm_enabled = None
        trust_strength = None

        rnn_actor = rnn_states_actor[:, 0]
        rnn_critic = rnn_states_critic[:, 0]

        for t in range(T):
            obs_seq = self._reshape_obs_seq(obs[t])
            state = self._extract_current_state(cent_obs[t])
            neigh_seq = self._reshape_neighbor_seq(neighbor_obs[t])

            eval_out = self.agent.evaluate_actions(
                obs_seq,
                state,
                neigh_seq,
                neighbor_masks[t],
                None if neighbor_channel_masks is None else neighbor_channel_masks[t],
                None if neighbor_channel_noise is None else neighbor_channel_noise[t],
                neighbor_actions[t],
                None if neighbor_malicious is None else neighbor_malicious[t],
                None if neighbor_node_prior is None else neighbor_node_prior[t],
                action[t],
                rnn_actor,
                rnn_critic,
                masks[t],
                available_actions[t] if available_actions is not None else None,
                node_attack_direction=(
                    None if neighbor_node_attack_direction is None else neighbor_node_attack_direction[t]
                ),
                **self._unpack_online_context(
                    None if online_context is None else online_context[t]
                ),
            )
            log_probs_list.append(eval_out["log_probs"])
            entropy_list.append(eval_out["entropy"])
            values_list.append(eval_out["values"])
            kl_list.append(_scalar_metric(eval_out["kl_loss"], device=self.device))
            trust_list.append(_scalar_metric(eval_out["trust_loss"], device=self.device))
            vib_consistency_list.append(_scalar_metric(eval_out["vib_consistency_loss"], device=self.device))
            belief_prior_list.append(_scalar_metric(eval_out["belief_prior_loss"], device=self.device))
            kl_raw_list.append(_scalar_metric(eval_out["kl_raw"], device=self.device))
            vib_consistency_raw_list.append(_scalar_metric(eval_out["vib_consistency_raw"], device=self.device))
            belief_error_list.append(_scalar_metric(eval_out["belief_error"], device=self.device))
            belief_self_conf_list.append(_scalar_metric(eval_out["belief_self_conf"], device=self.device))
            belief_comm_conf_list.append(_scalar_metric(eval_out["belief_comm_conf"], device=self.device))
            reliable_evidence_mass_list.append(_scalar_metric(eval_out["reliable_evidence_mass"], device=self.device))
            route_w_self_list.append(_scalar_metric(eval_out["route_w_self"], device=self.device))
            route_w_social_list.append(_scalar_metric(eval_out["route_w_social"], device=self.device))
            route_w_prior_list.append(_scalar_metric(eval_out["route_w_prior"], device=self.device))
            trust_mean_list.append(_scalar_metric(eval_out["trust_score_mean"], device=self.device))
            trust_gate_ratio_list.append(_scalar_metric(eval_out["trust_gate_ratio"], device=self.device))
            comm_valid_neighbors_list.append(_scalar_metric(eval_out["comm_valid_neighbors"], device=self.device))
            comm_kept_neighbors_list.append(_scalar_metric(eval_out["comm_kept_neighbors"], device=self.device))
            node_attack_rate_list.append(_scalar_metric(eval_out["node_attack_rate"], device=self.device))
            edge_attack_rate_list.append(_scalar_metric(eval_out["edge_attack_rate"], device=self.device))
            comm_malicious_ratio_list.append(_scalar_metric(eval_out["comm_malicious_ratio"], device=self.device))
            trust_malicious_gap_list.append(_scalar_metric(eval_out["trust_malicious_gap"], device=self.device))
            malicious_acc_list.append(_scalar_metric(eval_out["malicious_acc"], device=self.device))
            malicious_precision_list.append(_scalar_metric(eval_out["malicious_precision"], device=self.device))
            malicious_recall_list.append(_scalar_metric(eval_out["malicious_recall"], device=self.device))
            malicious_f1_list.append(_scalar_metric(eval_out["malicious_f1"], device=self.device))
            malicious_pred_pos_rate_list.append(_scalar_metric(eval_out["malicious_pred_pos_rate"], device=self.device))
            malicious_target_pos_rate_list.append(_scalar_metric(eval_out["malicious_target_pos_rate"], device=self.device))
            node_attack_acc_list.append(_scalar_metric(eval_out["node_attack_acc"], device=self.device))
            node_attack_precision_list.append(_scalar_metric(eval_out["node_attack_precision"], device=self.device))
            node_attack_recall_list.append(_scalar_metric(eval_out["node_attack_recall"], device=self.device))
            node_attack_f1_list.append(_scalar_metric(eval_out["node_attack_f1"], device=self.device))
            node_reputation_prior_mean_list.append(_scalar_metric(eval_out["node_reputation_prior_mean"], device=self.device))
            node_reputation_posterior_mean_list.append(_scalar_metric(eval_out["node_reputation_posterior_mean"], device=self.device))
            node_reputation_attacked_mean_list.append(_scalar_metric(eval_out["node_reputation_attacked_mean"], device=self.device))
            node_reputation_clean_mean_list.append(_scalar_metric(eval_out["node_reputation_clean_mean"], device=self.device))
            node_reputation_gap_list.append(_scalar_metric(eval_out["node_reputation_gap"], device=self.device))
            node_evidence_abs_mean_list.append(_scalar_metric(eval_out["node_evidence_abs_mean"], device=self.device))
            node_evidence_weight_mean_list.append(_scalar_metric(eval_out["node_evidence_weight_mean"], device=self.device))
            preliminary_edge_attack_mean_list.append(_scalar_metric(eval_out["preliminary_edge_attack_mean"], device=self.device))
            kept_malicious_ratio_list.append(_scalar_metric(eval_out["kept_malicious_ratio"], device=self.device))
            dropped_malicious_ratio_list.append(_scalar_metric(eval_out["dropped_malicious_ratio"], device=self.device))
            malicious_keep_ratio_list.append(_scalar_metric(eval_out["malicious_keep_ratio"], device=self.device))
            clean_keep_ratio_list.append(_scalar_metric(eval_out["clean_keep_ratio"], device=self.device))
            clean_message_keep_ratio_list.append(_scalar_metric(eval_out["clean_message_keep_ratio"], device=self.device))
            online_availability_mean_list.append(_scalar_metric(eval_out["online_availability_mean"], device=self.device))
            online_self_attention_mean_list.append(_scalar_metric(eval_out["online_self_attention_mean"], device=self.device))
            online_clean_message_availability_list.append(_scalar_metric(eval_out["online_clean_message_availability"], device=self.device))
            online_attacked_node_availability_list.append(_scalar_metric(eval_out["online_attacked_node_availability"], device=self.device))
            online_recoverable_link_availability_list.append(_scalar_metric(eval_out["online_recoverable_link_availability"], device=self.device))
            online_recoverable_link_recovery_weight_list.append(_scalar_metric(eval_out["online_recoverable_link_recovery_weight"], device=self.device))
            online_edge_posterior_attacked_mean_list.append(_scalar_metric(eval_out["online_edge_posterior_attacked_mean"], device=self.device))
            online_edge_posterior_clean_mean_list.append(_scalar_metric(eval_out["online_edge_posterior_clean_mean"], device=self.device))
            online_edge_posterior_gap_list.append(_scalar_metric(eval_out["online_edge_posterior_gap"], device=self.device))
            attacked_node_message_leakage_ratio_list.append(_scalar_metric(eval_out["attacked_node_message_leakage_ratio"], device=self.device))
            recoverable_link_keep_ratio_list.append(_scalar_metric(eval_out["recoverable_link_keep_ratio"], device=self.device))
            good_recovery_keep_ratio_list.append(_scalar_metric(eval_out["good_recovery_keep_ratio"], device=self.device))
            bad_recovery_keep_ratio_list.append(_scalar_metric(eval_out["bad_recovery_keep_ratio"], device=self.device))
            quality_weighted_harmful_keep_ratio_list.append(_scalar_metric(eval_out["quality_weighted_harmful_keep_ratio"], device=self.device))
            routing_constraint_loss_list.append(_scalar_metric(eval_out["routing_constraint_loss"], device=self.device))
            useful_message_keep_ratio_list.append(_scalar_metric(eval_out["useful_message_keep_ratio"], device=self.device))
            harmful_message_leakage_ratio_list.append(_scalar_metric(eval_out["harmful_message_leakage_ratio"], device=self.device))
            useful_keep_violation_list.append(_scalar_metric(eval_out["useful_keep_violation"], device=self.device))
            harmful_leak_violation_list.append(_scalar_metric(eval_out["harmful_leak_violation"], device=self.device))
            attacked_node_keep_ratio_list.append(_scalar_metric(eval_out["attacked_node_keep_ratio"], device=self.device))
            attacked_edge_keep_ratio_list.append(_scalar_metric(eval_out["attacked_edge_keep_ratio"], device=self.device))
            receiver_threshold_mean_list.append(_scalar_metric(eval_out["receiver_threshold_mean"], device=self.device))
            receiver_clean_threshold_mean_list.append(_scalar_metric(eval_out["receiver_clean_threshold_mean"], device=self.device))
            receiver_recovery_threshold_mean_list.append(_scalar_metric(eval_out["receiver_recovery_threshold_mean"], device=self.device))
            receiver_keep_rate_list.append(_scalar_metric(eval_out["receiver_keep_rate"], device=self.device))
            receiver_clean_keep_rate_list.append(_scalar_metric(eval_out["receiver_clean_keep_rate"], device=self.device))
            receiver_recovery_keep_rate_list.append(_scalar_metric(eval_out["receiver_recovery_keep_rate"], device=self.device))
            receiver_threshold_candidate_count_list.append(_scalar_metric(eval_out["receiver_threshold_candidate_count"], device=self.device))
            receiver_threshold_under_topk_rate_list.append(_scalar_metric(eval_out["receiver_threshold_under_topk_rate"], device=self.device))
            receiver_topk_mask_agreement_list.append(_scalar_metric(eval_out["receiver_topk_mask_agreement"], device=self.device))
            receiver_topk_selected_count_list.append(_scalar_metric(eval_out["receiver_topk_selected_count"], device=self.device))
            receiver_topk_keep_rate_list.append(_scalar_metric(eval_out["receiver_topk_keep_rate"], device=self.device))
            receiver_threshold_loss_list.append(_scalar_metric(eval_out["receiver_threshold_loss"], device=self.device))
            receiver_gate_supervision_loss_list.append(_scalar_metric(eval_out["receiver_gate_supervision_loss"], device=self.device))
            message_recovery_loss_list.append(_scalar_metric(eval_out["message_recovery_loss"], device=self.device))
            message_recovery_raw_list.append(_scalar_metric(eval_out["message_recovery_raw"], device=self.device))
            recovery_confidence_mean_list.append(_scalar_metric(eval_out["recovery_confidence_mean"], device=self.device))
            recovery_active_ratio_list.append(_scalar_metric(eval_out["recovery_active_ratio"], device=self.device))
            recovered_drop_ratio_list.append(_scalar_metric(eval_out["recovered_drop_ratio"], device=self.device))
            node_keep_mean_list.append(_scalar_metric(eval_out["node_keep_mean"], device=self.device))
            edge_keep_mean_list.append(_scalar_metric(eval_out["edge_keep_mean"], device=self.device))
            if comm_strength is None:
                comm_strength = _scalar_metric(eval_out["comm_strength"], device=self.device)
                comm_enabled = _scalar_metric(eval_out["comm_enabled"], device=self.device)
                trust_strength = _scalar_metric(eval_out["trust_strength"], device=self.device)
            rnn_actor = eval_out["next_actor_state"]
            rnn_critic = eval_out["next_critic_state"]

        log_probs = torch.stack(log_probs_list, dim=0).reshape(T * N, -1)
        entropy = torch.stack(entropy_list, dim=0).reshape(T * N, -1)
        values = torch.stack(values_list, dim=0).reshape(T * N, -1)
        kl_loss = torch.stack(kl_list, dim=0).mean()
        trust_loss = torch.stack(trust_list, dim=0).mean()
        vib_consistency_loss = torch.stack(vib_consistency_list, dim=0).mean()
        belief_prior_loss = torch.stack(belief_prior_list, dim=0).mean()
        kl_raw = torch.stack(kl_raw_list, dim=0).mean()
        vib_consistency_raw = torch.stack(vib_consistency_raw_list, dim=0).mean()
        belief_error = torch.stack(belief_error_list, dim=0).mean()
        belief_self_conf = torch.stack(belief_self_conf_list, dim=0).mean()
        belief_comm_conf = torch.stack(belief_comm_conf_list, dim=0).mean()
        reliable_evidence_mass = torch.stack(reliable_evidence_mass_list, dim=0).mean()
        route_w_self = torch.stack(route_w_self_list, dim=0).mean()
        route_w_social = torch.stack(route_w_social_list, dim=0).mean()
        route_w_prior = torch.stack(route_w_prior_list, dim=0).mean()
        trust_score_mean = torch.stack(trust_mean_list, dim=0).mean()
        trust_score_p10 = torch.zeros((), device=self.device)
        trust_score_p50 = torch.zeros((), device=self.device)
        trust_score_p90 = torch.zeros((), device=self.device)
        trust_gate_ratio = torch.stack(trust_gate_ratio_list, dim=0).mean()
        comm_valid_neighbors = torch.stack(comm_valid_neighbors_list, dim=0).mean() if comm_valid_neighbors_list else torch.zeros((), device=self.device)
        comm_kept_neighbors = torch.stack(comm_kept_neighbors_list, dim=0).mean() if comm_kept_neighbors_list else torch.zeros((), device=self.device)
        comm_malicious_ratio = torch.stack(comm_malicious_ratio_list, dim=0).mean() if comm_malicious_ratio_list else torch.zeros((), device=self.device)
        trust_malicious_gap = torch.stack(trust_malicious_gap_list, dim=0).mean() if trust_malicious_gap_list else torch.zeros((), device=self.device)
        malicious_acc = torch.stack(malicious_acc_list, dim=0).mean() if malicious_acc_list else torch.zeros((), device=self.device)
        malicious_precision = torch.stack(malicious_precision_list, dim=0).mean() if malicious_precision_list else torch.zeros((), device=self.device)
        malicious_recall = torch.stack(malicious_recall_list, dim=0).mean() if malicious_recall_list else torch.zeros((), device=self.device)
        malicious_f1 = torch.stack(malicious_f1_list, dim=0).mean() if malicious_f1_list else torch.zeros((), device=self.device)
        malicious_pred_pos_rate = torch.stack(malicious_pred_pos_rate_list, dim=0).mean() if malicious_pred_pos_rate_list else torch.zeros((), device=self.device)
        malicious_target_pos_rate = torch.stack(malicious_target_pos_rate_list, dim=0).mean() if malicious_target_pos_rate_list else torch.zeros((), device=self.device)
        node_attack_acc = torch.stack(node_attack_acc_list, dim=0).mean() if node_attack_acc_list else torch.zeros((), device=self.device)
        node_attack_precision = torch.stack(node_attack_precision_list, dim=0).mean() if node_attack_precision_list else torch.zeros((), device=self.device)
        node_attack_recall = torch.stack(node_attack_recall_list, dim=0).mean() if node_attack_recall_list else torch.zeros((), device=self.device)
        node_attack_f1 = torch.stack(node_attack_f1_list, dim=0).mean() if node_attack_f1_list else torch.zeros((), device=self.device)
        node_reputation_prior_mean = torch.stack(node_reputation_prior_mean_list, dim=0).mean() if node_reputation_prior_mean_list else torch.zeros((), device=self.device)
        node_reputation_posterior_mean = torch.stack(node_reputation_posterior_mean_list, dim=0).mean() if node_reputation_posterior_mean_list else torch.zeros((), device=self.device)
        node_reputation_attacked_mean = torch.stack(node_reputation_attacked_mean_list, dim=0).mean() if node_reputation_attacked_mean_list else torch.zeros((), device=self.device)
        node_reputation_clean_mean = torch.stack(node_reputation_clean_mean_list, dim=0).mean() if node_reputation_clean_mean_list else torch.zeros((), device=self.device)
        node_reputation_gap = torch.stack(node_reputation_gap_list, dim=0).mean() if node_reputation_gap_list else torch.zeros((), device=self.device)
        node_evidence_abs_mean = torch.stack(node_evidence_abs_mean_list, dim=0).mean() if node_evidence_abs_mean_list else torch.zeros((), device=self.device)
        node_evidence_weight_mean = torch.stack(node_evidence_weight_mean_list, dim=0).mean() if node_evidence_weight_mean_list else torch.zeros((), device=self.device)
        preliminary_edge_attack_mean = torch.stack(preliminary_edge_attack_mean_list, dim=0).mean() if preliminary_edge_attack_mean_list else torch.zeros((), device=self.device)
        kept_malicious_ratio = torch.stack(kept_malicious_ratio_list, dim=0).mean() if kept_malicious_ratio_list else torch.zeros((), device=self.device)
        dropped_malicious_ratio = torch.stack(dropped_malicious_ratio_list, dim=0).mean() if dropped_malicious_ratio_list else torch.zeros((), device=self.device)
        malicious_keep_ratio = torch.stack(malicious_keep_ratio_list, dim=0).mean() if malicious_keep_ratio_list else torch.zeros((), device=self.device)
        clean_keep_ratio = torch.stack(clean_keep_ratio_list, dim=0).mean() if clean_keep_ratio_list else torch.zeros((), device=self.device)
        clean_message_keep_ratio = torch.stack(clean_message_keep_ratio_list, dim=0).mean() if clean_message_keep_ratio_list else torch.zeros((), device=self.device)
        online_availability_mean = torch.stack(online_availability_mean_list, dim=0).mean() if online_availability_mean_list else torch.zeros((), device=self.device)
        online_self_attention_mean = torch.stack(online_self_attention_mean_list, dim=0).mean() if online_self_attention_mean_list else torch.zeros((), device=self.device)
        online_clean_message_availability = torch.stack(online_clean_message_availability_list, dim=0).mean() if online_clean_message_availability_list else torch.zeros((), device=self.device)
        online_attacked_node_availability = torch.stack(online_attacked_node_availability_list, dim=0).mean() if online_attacked_node_availability_list else torch.zeros((), device=self.device)
        online_recoverable_link_availability = torch.stack(online_recoverable_link_availability_list, dim=0).mean() if online_recoverable_link_availability_list else torch.zeros((), device=self.device)
        online_recoverable_link_recovery_weight = torch.stack(online_recoverable_link_recovery_weight_list, dim=0).mean() if online_recoverable_link_recovery_weight_list else torch.zeros((), device=self.device)
        online_edge_posterior_attacked_mean = torch.stack(online_edge_posterior_attacked_mean_list, dim=0).mean() if online_edge_posterior_attacked_mean_list else torch.zeros((), device=self.device)
        online_edge_posterior_clean_mean = torch.stack(online_edge_posterior_clean_mean_list, dim=0).mean() if online_edge_posterior_clean_mean_list else torch.zeros((), device=self.device)
        online_edge_posterior_gap = torch.stack(online_edge_posterior_gap_list, dim=0).mean() if online_edge_posterior_gap_list else torch.zeros((), device=self.device)
        attacked_node_message_leakage_ratio = torch.stack(attacked_node_message_leakage_ratio_list, dim=0).mean() if attacked_node_message_leakage_ratio_list else torch.zeros((), device=self.device)
        recoverable_link_keep_ratio = torch.stack(recoverable_link_keep_ratio_list, dim=0).mean() if recoverable_link_keep_ratio_list else torch.zeros((), device=self.device)
        good_recovery_keep_ratio = torch.stack(good_recovery_keep_ratio_list, dim=0).mean() if good_recovery_keep_ratio_list else torch.zeros((), device=self.device)
        bad_recovery_keep_ratio = torch.stack(bad_recovery_keep_ratio_list, dim=0).mean() if bad_recovery_keep_ratio_list else torch.zeros((), device=self.device)
        quality_weighted_harmful_keep_ratio = torch.stack(quality_weighted_harmful_keep_ratio_list, dim=0).mean() if quality_weighted_harmful_keep_ratio_list else torch.zeros((), device=self.device)
        routing_constraint_loss = torch.stack(routing_constraint_loss_list, dim=0).mean() if routing_constraint_loss_list else torch.zeros((), device=self.device)
        useful_message_keep_ratio = torch.stack(useful_message_keep_ratio_list, dim=0).mean() if useful_message_keep_ratio_list else torch.zeros((), device=self.device)
        harmful_message_leakage_ratio = torch.stack(harmful_message_leakage_ratio_list, dim=0).mean() if harmful_message_leakage_ratio_list else torch.zeros((), device=self.device)
        useful_keep_violation = torch.stack(useful_keep_violation_list, dim=0).mean() if useful_keep_violation_list else torch.zeros((), device=self.device)
        harmful_leak_violation = torch.stack(harmful_leak_violation_list, dim=0).mean() if harmful_leak_violation_list else torch.zeros((), device=self.device)
        kept_utility_target_mean = torch.zeros((), device=self.device)
        dropped_utility_target_mean = torch.zeros((), device=self.device)
        useful_keep_ratio = torch.zeros((), device=self.device)
        useless_keep_ratio = torch.zeros((), device=self.device)
        consistency_score_mean = torch.zeros((), device=self.device)
        consistency_score_mal = torch.zeros((), device=self.device)
        consistency_score_clean = torch.zeros((), device=self.device)
        consistency_malicious_gap = torch.zeros((), device=self.device)
        node_attack_rate = torch.stack(node_attack_rate_list, dim=0).mean() if node_attack_rate_list else torch.zeros((), device=self.device)
        edge_attack_rate = torch.stack(edge_attack_rate_list, dim=0).mean() if edge_attack_rate_list else torch.zeros((), device=self.device)
        node_keep_mean = torch.stack(node_keep_mean_list, dim=0).mean() if node_keep_mean_list else torch.zeros((), device=self.device)
        edge_keep_mean = torch.stack(edge_keep_mean_list, dim=0).mean() if edge_keep_mean_list else torch.zeros((), device=self.device)
        attacked_node_keep_ratio = torch.stack(attacked_node_keep_ratio_list, dim=0).mean() if attacked_node_keep_ratio_list else torch.zeros((), device=self.device)
        attacked_edge_keep_ratio = torch.stack(attacked_edge_keep_ratio_list, dim=0).mean() if attacked_edge_keep_ratio_list else torch.zeros((), device=self.device)
        dynamic_k_mean = torch.zeros((), device=self.device)
        dynamic_budget_mean = torch.zeros((), device=self.device)
        topk_budget_loss = torch.zeros((), device=self.device)
        receiver_threshold_mean = torch.stack(receiver_threshold_mean_list, dim=0).mean() if receiver_threshold_mean_list else torch.zeros((), device=self.device)
        receiver_clean_threshold_mean = torch.stack(receiver_clean_threshold_mean_list, dim=0).mean() if receiver_clean_threshold_mean_list else torch.zeros((), device=self.device)
        receiver_recovery_threshold_mean = torch.stack(receiver_recovery_threshold_mean_list, dim=0).mean() if receiver_recovery_threshold_mean_list else torch.zeros((), device=self.device)
        receiver_keep_rate = torch.stack(receiver_keep_rate_list, dim=0).mean() if receiver_keep_rate_list else torch.zeros((), device=self.device)
        receiver_clean_keep_rate = torch.stack(receiver_clean_keep_rate_list, dim=0).mean() if receiver_clean_keep_rate_list else torch.zeros((), device=self.device)
        receiver_recovery_keep_rate = torch.stack(receiver_recovery_keep_rate_list, dim=0).mean() if receiver_recovery_keep_rate_list else torch.zeros((), device=self.device)
        receiver_threshold_candidate_count = torch.stack(receiver_threshold_candidate_count_list, dim=0).mean() if receiver_threshold_candidate_count_list else torch.zeros((), device=self.device)
        receiver_threshold_under_topk_rate = torch.stack(receiver_threshold_under_topk_rate_list, dim=0).mean() if receiver_threshold_under_topk_rate_list else torch.zeros((), device=self.device)
        receiver_topk_mask_agreement = torch.stack(receiver_topk_mask_agreement_list, dim=0).mean() if receiver_topk_mask_agreement_list else torch.zeros((), device=self.device)
        receiver_topk_selected_count = torch.stack(receiver_topk_selected_count_list, dim=0).mean() if receiver_topk_selected_count_list else torch.zeros((), device=self.device)
        receiver_topk_keep_rate = torch.stack(receiver_topk_keep_rate_list, dim=0).mean() if receiver_topk_keep_rate_list else torch.zeros((), device=self.device)
        receiver_threshold_loss = torch.stack(receiver_threshold_loss_list, dim=0).mean() if receiver_threshold_loss_list else torch.zeros((), device=self.device)
        receiver_gate_supervision_loss = torch.stack(receiver_gate_supervision_loss_list, dim=0).mean() if receiver_gate_supervision_loss_list else torch.zeros((), device=self.device)
        message_recovery_loss = torch.stack(message_recovery_loss_list, dim=0).mean() if message_recovery_loss_list else torch.zeros((), device=self.device)
        message_recovery_raw = torch.stack(message_recovery_raw_list, dim=0).mean() if message_recovery_raw_list else torch.zeros((), device=self.device)
        recovery_confidence_mean = torch.stack(recovery_confidence_mean_list, dim=0).mean() if recovery_confidence_mean_list else torch.zeros((), device=self.device)
        recovery_active_ratio = torch.stack(recovery_active_ratio_list, dim=0).mean() if recovery_active_ratio_list else torch.zeros((), device=self.device)
        recovered_drop_ratio = torch.stack(recovered_drop_ratio_list, dim=0).mean() if recovered_drop_ratio_list else torch.zeros((), device=self.device)
        residual_gate_mean = torch.zeros((), device=self.device)
        residual_gate_max = torch.zeros((), device=self.device)
        residual_comm_ratio = torch.zeros((), device=self.device)
        debug = {
            "kl_raw": float(kl_raw.item()),
            "vib_consistency_loss": float(vib_consistency_loss.item()),
            "vib_consistency_raw": float(vib_consistency_raw.item()),
            "belief_prior_loss": float(belief_prior_loss.item()),
            "belief_error": float(belief_error.item()),
            "belief_self_conf": float(belief_self_conf.item()),
            "belief_comm_conf": float(belief_comm_conf.item()),
            "reliable_evidence_mass": float(reliable_evidence_mass.item()),
            "route_w_self": float(route_w_self.item()),
            "route_w_social": float(route_w_social.item()),
            "route_w_prior": float(route_w_prior.item()),
            "trust_score_mean": float(trust_score_mean.item()),
            "trust_score_p10": float(trust_score_p10.item()),
            "trust_score_p50": float(trust_score_p50.item()),
            "trust_score_p90": float(trust_score_p90.item()),
            "trust_gate_ratio": float(trust_gate_ratio.item()),
            "comm_valid_neighbors": float(comm_valid_neighbors.item()),
            "comm_kept_neighbors": float(comm_kept_neighbors.item()),
            "comm_malicious_ratio": float(comm_malicious_ratio.item()),
            "trust_malicious_gap": float(trust_malicious_gap.item()),
            "consistency_score_mean": float(consistency_score_mean.item()),
            "consistency_score_mal": float(consistency_score_mal.item()),
            "consistency_score_clean": float(consistency_score_clean.item()),
            "consistency_malicious_gap": float(consistency_malicious_gap.item()),
            "node_attack_rate": float(node_attack_rate.item()),
            "edge_attack_rate": float(edge_attack_rate.item()),
            "node_keep_mean": float(node_keep_mean.item()),
            "edge_keep_mean": float(edge_keep_mean.item()),
            "attacked_node_keep_ratio": float(attacked_node_keep_ratio.item()),
            "attacked_edge_keep_ratio": float(attacked_edge_keep_ratio.item()),
            "dynamic_k_mean": float(dynamic_k_mean.item()),
            "dynamic_budget_mean": float(dynamic_budget_mean.item()),
            "online_availability_mean": float(online_availability_mean.item()),
            "online_self_attention_mean": float(online_self_attention_mean.item()),
            "online_clean_message_availability": float(online_clean_message_availability.item()),
            "online_attacked_node_availability": float(online_attacked_node_availability.item()),
            "online_recoverable_link_availability": float(online_recoverable_link_availability.item()),
            "online_recoverable_link_recovery_weight": float(online_recoverable_link_recovery_weight.item()),
            "online_edge_posterior_attacked_mean": float(online_edge_posterior_attacked_mean.item()),
            "online_edge_posterior_clean_mean": float(online_edge_posterior_clean_mean.item()),
            "online_edge_posterior_gap": float(online_edge_posterior_gap.item()),
            "topk_budget_loss": float(topk_budget_loss.item()),
            "receiver_threshold_mean": float(receiver_threshold_mean.item()),
            "receiver_clean_threshold_mean": float(receiver_clean_threshold_mean.item()),
            "receiver_recovery_threshold_mean": float(receiver_recovery_threshold_mean.item()),
            "receiver_keep_rate": float(receiver_keep_rate.item()),
            "receiver_clean_keep_rate": float(receiver_clean_keep_rate.item()),
            "receiver_recovery_keep_rate": float(receiver_recovery_keep_rate.item()),
            "receiver_threshold_candidate_count": float(receiver_threshold_candidate_count.item()),
            "receiver_threshold_under_topk_rate": float(receiver_threshold_under_topk_rate.item()),
            "receiver_topk_mask_agreement": float(receiver_topk_mask_agreement.item()),
            "receiver_topk_selected_count": float(receiver_topk_selected_count.item()),
            "receiver_topk_keep_rate": float(receiver_topk_keep_rate.item()),
            "receiver_threshold_loss": float(receiver_threshold_loss.item()),
            "receiver_gate_supervision_loss": float(receiver_gate_supervision_loss.item()),
            "message_recovery_loss": float(message_recovery_loss.item()),
            "message_recovery_raw": float(message_recovery_raw.item()),
            "recovery_confidence_mean": float(recovery_confidence_mean.item()),
            "recovery_active_ratio": float(recovery_active_ratio.item()),
            "recovered_drop_ratio": float(recovered_drop_ratio.item()),
            "comm_strength": float(comm_strength.item()) if comm_strength is not None else 0.0,
            "trust_strength": float(trust_strength.item()) if trust_strength is not None else 0.0,
            "comm_enabled": float(comm_enabled.item()) if comm_enabled is not None else 0.0,
            "residual_gate_mean": float(residual_gate_mean.item()),
            "residual_gate_max": float(residual_gate_max.item()),
            "residual_comm_ratio": float(residual_comm_ratio.item()),
            "malicious_acc": float(malicious_acc.item()),
            "malicious_precision": float(malicious_precision.item()),
            "malicious_recall": float(malicious_recall.item()),
            "malicious_f1": float(malicious_f1.item()),
            "malicious_pred_pos_rate": float(malicious_pred_pos_rate.item()),
            "malicious_target_pos_rate": float(malicious_target_pos_rate.item()),
            "node_attack_acc": float(node_attack_acc.item()),
            "node_attack_precision": float(node_attack_precision.item()),
            "node_attack_recall": float(node_attack_recall.item()),
            "node_attack_f1": float(node_attack_f1.item()),
            "node_reputation_prior_mean": float(node_reputation_prior_mean.item()),
            "node_reputation_posterior_mean": float(node_reputation_posterior_mean.item()),
            "node_reputation_attacked_mean": float(node_reputation_attacked_mean.item()),
            "node_reputation_clean_mean": float(node_reputation_clean_mean.item()),
            "node_reputation_gap": float(node_reputation_gap.item()),
            "node_evidence_abs_mean": float(node_evidence_abs_mean.item()),
            "node_evidence_weight_mean": float(node_evidence_weight_mean.item()),
            "preliminary_edge_attack_mean": float(preliminary_edge_attack_mean.item()),
            "kept_malicious_ratio": float(kept_malicious_ratio.item()),
            "dropped_malicious_ratio": float(dropped_malicious_ratio.item()),
            "malicious_keep_ratio": float(malicious_keep_ratio.item()),
            "clean_keep_ratio": float(clean_keep_ratio.item()),
            "clean_message_keep_ratio": float(clean_message_keep_ratio.item()),
            "attacked_node_message_leakage_ratio": float(attacked_node_message_leakage_ratio.item()),
            "recoverable_link_keep_ratio": float(recoverable_link_keep_ratio.item()),
            "good_recovery_keep_ratio": float(good_recovery_keep_ratio.item()),
            "bad_recovery_keep_ratio": float(bad_recovery_keep_ratio.item()),
            "quality_weighted_harmful_keep_ratio": float(quality_weighted_harmful_keep_ratio.item()),
            "routing_constraint_loss": float(routing_constraint_loss.item()),
            "useful_message_keep_ratio": float(useful_message_keep_ratio.item()),
            "harmful_message_leakage_ratio": float(harmful_message_leakage_ratio.item()),
            "useful_keep_violation": float(useful_keep_violation.item()),
            "harmful_leak_violation": float(harmful_leak_violation.item()),
            "kept_utility_target_mean": float(kept_utility_target_mean.item()),
            "dropped_utility_target_mean": float(dropped_utility_target_mean.item()),
            "useful_keep_ratio": float(useful_keep_ratio.item()),
            "useless_keep_ratio": float(useless_keep_ratio.item()),
        }

        if self._use_policy_active_masks and active_masks is not None:
            denom = active_masks.reshape(T * N, -1).sum().clamp_min(1.0)
            dist_entropy = (entropy * active_masks.reshape(T * N, -1)).sum() / denom
        else:
            dist_entropy = entropy.mean()
        return values, log_probs, dist_entropy, kl_loss, trust_loss, vib_consistency_loss, belief_prior_loss, debug

    def _decision_aware_attack_directions(
        self,
        *,
        obs_seq: torch.Tensor,
        neighbor_seq: torch.Tensor,
        neighbor_masks: torch.Tensor,
        neighbor_channel_masks: torch.Tensor,
        neighbor_channel_noise: torch.Tensor,
        neighbor_actions: torch.Tensor | None,
        neighbor_malicious: torch.Tensor,
        neighbor_node_prior: torch.Tensor | None,
        node_attack_direction: torch.Tensor,
        rnn_states_actor: torch.Tensor,
        masks: torch.Tensor,
        available_actions: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._neighbor_sender_ids is None:
            raise RuntimeError(
                "decision-aware PGD requires neighbor_sender_ids"
            )
        sender_ids = check(self._neighbor_sender_ids).to(
            device=self.device, dtype=torch.long
        )
        node_mask = neighbor_malicious * neighbor_masks
        edge_mask = (
            neighbor_channel_noise.abs().sum(dim=-1, keepdim=True) > 1e-8
        ).to(neighbor_masks.dtype)
        edge_mask = edge_mask * neighbor_masks * neighbor_channel_masks
        affected = (
            torch.maximum(node_mask, edge_mask).amax(dim=1) > 0.5
        ).to(neighbor_masks.dtype)
        if not bool((affected > 0.0).any()):
            self.last_attack_debug = {
                "action_kl": 0.0,
                "action_flip_rate": 0.0,
                "objective_start": 0.0,
                "objective_end": 0.0,
                "objective_gain": 0.0,
                "affected_receivers": 0.0,
                "node_edges": 0.0,
                "link_edges": 0.0,
            }
            return node_attack_direction, neighbor_channel_noise

        online_kwargs = self._online_step_kwargs()
        with torch.enable_grad():
            clean_logits = self.agent.attack_action_logits(
                obs_seq,
                neighbor_seq,
                neighbor_masks,
                neighbor_channel_masks,
                torch.zeros_like(neighbor_channel_noise),
                neighbor_actions,
                torch.zeros_like(neighbor_malicious),
                neighbor_node_prior,
                rnn_states_actor[:, 0],
                masks,
                available_actions,
                node_attack_direction=torch.zeros_like(node_attack_direction),
                **online_kwargs,
            ).detach()

            def objective_fn(
                node_direction: torch.Tensor,
                edge_direction: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                attacked_logits = self.agent.attack_action_logits(
                    obs_seq,
                    neighbor_seq,
                    neighbor_masks,
                    neighbor_channel_masks,
                    edge_direction,
                    neighbor_actions,
                    neighbor_malicious,
                    neighbor_node_prior,
                    rnn_states_actor[:, 0],
                    masks,
                    available_actions,
                    node_attack_direction=node_direction,
                    **online_kwargs,
                )
                per_receiver_kl = _action_distribution_kl(
                    clean_logits, attacked_logits
                )
                objective = (
                    per_receiver_kl * affected
                ).sum() / affected.sum().clamp_min(1.0)
                return objective, attacked_logits

            (
                optimized_node_direction,
                optimized_edge_direction,
                optimization_debug,
            ) = _optimize_attack_directions(
                initial_node_direction=node_attack_direction,
                initial_edge_direction=neighbor_channel_noise,
                node_mask=node_mask,
                edge_mask=edge_mask,
                sender_ids=sender_ids,
                num_agents=self._num_agents,
                steps=self._attack_pgd_steps,
                step_size=self._attack_pgd_step_size,
                objective_fn=objective_fn,
            )
            with torch.no_grad():
                _, final_logits = objective_fn(
                    optimized_node_direction,
                    optimized_edge_direction,
                )
                final_kl = _action_distribution_kl(
                    clean_logits, final_logits
                )
                final_flip = (
                    clean_logits.argmax(dim=-1)
                    != final_logits.argmax(dim=-1)
                ).to(final_kl.dtype).unsqueeze(-1)
                denom = affected.sum().clamp_min(1.0)
                self.last_attack_debug = {
                    "action_kl": float(
                        ((final_kl * affected).sum() / denom).item()
                    ),
                    "action_flip_rate": float(
                        ((final_flip * affected).sum() / denom).item()
                    ),
                    "affected_receivers": float(affected.sum().item()),
                    "node_edges": float(node_mask.sum().item()),
                    "link_edges": float(edge_mask.sum().item()),
                    **optimization_debug,
                }
        return (
            optimized_node_direction.detach(),
            optimized_edge_direction.detach(),
        )

    def act(self, obs, rnn_states_actor, masks, available_actions=None, deterministic: bool = False):
        if self._neighbor_obs is None or self._neighbor_masks is None:
            raise RuntimeError("VITA step context (neighbor_obs/masks) was not set before act().")

        obs = check(obs).to(device=self.device, dtype=torch.float32)
        rnn_states_actor = check(rnn_states_actor).to(device=self.device, dtype=torch.float32)
        masks = check(masks).to(device=self.device, dtype=torch.float32)
        if available_actions is not None:
            available_actions = check(available_actions).to(device=self.device, dtype=torch.float32)
        neighbor_obs = check(self._neighbor_obs).to(device=self.device, dtype=torch.float32)
        neighbor_masks = check(self._neighbor_masks).to(device=self.device, dtype=torch.float32)
        neighbor_actions = None
        if self._neighbor_actions is not None:
            neighbor_actions = check(self._neighbor_actions).to(device=self.device, dtype=torch.float32)
        neighbor_malicious = None
        if self._neighbor_malicious is not None:
            neighbor_malicious = check(self._neighbor_malicious).to(device=self.device, dtype=torch.float32)
        neighbor_node_prior = None
        if self._neighbor_node_prior is not None:
            neighbor_node_prior = check(self._neighbor_node_prior).to(device=self.device, dtype=torch.float32)
        neighbor_channel_masks = None
        if self._neighbor_channel_masks is not None:
            neighbor_channel_masks = check(self._neighbor_channel_masks).to(device=self.device, dtype=torch.float32)
        neighbor_channel_noise = None
        if self._neighbor_channel_noise is not None:
            neighbor_channel_noise = check(self._neighbor_channel_noise).to(device=self.device, dtype=torch.float32)
        neighbor_node_attack_direction = None
        if self._neighbor_node_attack_direction is not None:
            neighbor_node_attack_direction = check(self._neighbor_node_attack_direction).to(
                device=self.device, dtype=torch.float32
            )

        obs_seq = self._reshape_obs_seq(obs)
        neighbor_seq = self._reshape_neighbor_seq(neighbor_obs)
        dummy_state = torch.zeros(obs.size(0), self.state_dim, device=self.device, dtype=torch.float32)
        dummy_critic = torch.zeros_like(rnn_states_actor)

        if self.agent.cfg.shared_attack_operator == DECISION_AWARE_L2_PGD:
            required_attack_context = {
                "neighbor_channel_masks": neighbor_channel_masks,
                "neighbor_channel_noise": neighbor_channel_noise,
                "neighbor_malicious": neighbor_malicious,
                "node_attack_direction": neighbor_node_attack_direction,
            }
            missing = [
                name
                for name, value in required_attack_context.items()
                if value is None
            ]
            if missing:
                raise RuntimeError(
                    "decision-aware PGD context is incomplete: "
                    + ", ".join(missing)
                )
            (
                neighbor_node_attack_direction,
                neighbor_channel_noise,
            ) = self._decision_aware_attack_directions(
                obs_seq=obs_seq,
                neighbor_seq=neighbor_seq,
                neighbor_masks=neighbor_masks,
                neighbor_channel_masks=neighbor_channel_masks,
                neighbor_channel_noise=neighbor_channel_noise,
                neighbor_actions=neighbor_actions,
                neighbor_malicious=neighbor_malicious,
                neighbor_node_prior=neighbor_node_prior,
                node_attack_direction=neighbor_node_attack_direction,
                rnn_states_actor=rnn_states_actor,
                masks=masks,
                available_actions=available_actions,
            )
        else:
            self.last_attack_debug = {}

        collect_debug = bool(getattr(self, "enable_act_debug", False))
        out = self.agent.act(
            obs_seq,
            dummy_state,
            neighbor_seq,
            neighbor_masks,
            neighbor_channel_masks,
            neighbor_channel_noise,
            neighbor_actions,
            neighbor_malicious,
            neighbor_node_prior,
            rnn_states_actor[:, 0],
            dummy_critic[:, 0],
            masks,
            available_actions,
            node_attack_direction=neighbor_node_attack_direction,
            deterministic=deterministic,
            **self._online_step_kwargs(),
            return_debug=collect_debug,
        )
        if collect_debug:
            debug = {}
            for key in (
                "edge_reliability",
                "edge_allocation",
                "edge_valid_mask",
                "edge_utility",
                "edge_malicious_prob",
                "edge_attack_mask",
                "edge_drop_mask",
                "edge_corrupt_mask",
                "node_attack_mask",
                "node_attack_prior",
                "node_attack_posterior",
                "preliminary_edge_attack_prob",
                "online_edge_attack_posterior",
                "online_local_evidence",
                "online_local_evidence_available",
                "online_summary_evidence",
                "online_summary_confidence",
                "online_safe_availability",
                "online_clean_weight",
                "online_recovery_weight",
                "repair_confidence",
                "repair_alpha",
                "recovery_diagnostic_mask",
                "recovery_per_edge_error",
                "corrupted_recovery_per_edge_error",
                "recovery_cosine_similarity_per_edge",
                "edge_attention_weight",
                "edge_value_contribution",
                "recovery_content_attention_l1_per_receiver",
                "recovery_content_action_kl",
                "recovery_content_action_flip",
                "recovery_content_comm_delta_norm",
                "edge_sender_mask",
                "sampled_value_received_messages",
                "sampled_value_receiver_feature",
                "sampled_value_edge_index",
                "sampled_value_edge_mask",
                "sampled_value_has_valid",
                "sampled_value_base_log_prob",
                "sampled_value_masked_log_prob",
                "sampled_value_log_prob_delta",
            ):
                value = out.get(key)
                if value is not None:
                    debug[key] = value.detach().cpu().numpy()
            self.last_act_debug = debug
        else:
            self.last_act_debug = {}
        self.last_node_attack_posterior = out["node_attack_posterior"].detach().cpu().numpy()
        self._capture_online_output(out)
        return out["actions"], out["next_actor_state"].unsqueeze(1)
