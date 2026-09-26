from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch.distributions import Categorical
from onpolicy.algorithms.r_mappo.algorithm.r_actor_critic import R_Critic
from onpolicy.algorithms.utils.act import ACTLayer

from .components import (
    CleanMessagePredictor,
    CleanMessagePredictorConfig,
    DynamicTopKRouter,
    EdgeAttackModel,
    FeatureEncoder,
    GatedResidualBlock,
    NodeAttackModel,
    OnlineSpatiotemporalAttribution,
    OnlineSpatiotemporalAttributionConfig,
    ReceiverThresholdRouter,
    TemporalSenderReputation,
    TrustConditionedMessageRecovery,
    TrustPredictor,
    VIBGATLayer,
    sample_one_valid_edge,
)


class Discrete:
    """Minimal fallback action space for direct VITAAgent unit tests."""

    def __init__(self, n: int):
        self.n = int(n)


@dataclass
class VITAAgentConfig:
    obs_dim: int
    state_dim: int
    action_dim: int
    hidden_dim: int = 128
    recurrent_backbone: bool = True
    use_feature_normalization: bool = True
    use_orthogonal: bool = True
    use_relu: bool = True
    layer_n: int = 1
    policy_gain: float = 0.01
    latent_dim: int = 64
    trust_gamma: float = 1.0
    kl_beta: float = 1e-3
    kl_free_bits: float = 0.0
    vib_consistency_weight: float = 0.0
    vib_consistency_noise_std: float = 0.0
    trust_lambda: float = 0.1
    trust_node_weight: float = 1.0
    trust_malicious_weight: float = 1.0
    trust_preliminary_edge_weight: float = 0.5
    trust_margin_weight: float = 0.5
    trust_margin: float = 0.1
    trust_action_loss_weight: float = 1.0
    trust_reliability_mix: float = 0.5
    trust_utility_mix: float = 0.6
    trust_counterfactual_mix: float = 0.5
    trust_counterfactual_margin: float = 0.02
    trust_counterfactual_weight: float = 1.0
    trust_consistency_mix: float = 0.0
    trust_consistency_weight: float = 0.0
    trust_consistency_margin: float = 0.05
    trust_consistency_noise_std: float = 0.0
    max_neighbors: int = 5
    comm_dropout: float = 0.1
    enable_trust: bool = True
    enable_edge_trust: bool = True
    enable_kl: bool = True
    bypass_vib: bool = False
    vib_deterministic: bool = False
    attention_only: bool = False
    trust_hard_topk: bool = False
    trust_topk_k: int = 0
    trust_gate_floor: float = 0.0
    attn_bias_coef: float = 1.0
    trust_attention_mode: str = "legacy_coupled"
    trust_malicious_gate_coef: float = 1.0
    allocation_sharpness: float = 1.0
    allocation_floor: float = 0.0
    trust_pair_product: bool = False
    trust_gate_product: bool = False
    trust_decouple_allocation: bool = False
    trust_use_utility_for_gate: bool = True
    trust_gate_threshold: float = 0.0
    enable_belief_router: bool = False
    belief_router_tau: float = 3.0
    belief_router_strength: float = 1.0
    belief_router_self_floor: float = 0.1
    belief_router_prior_weight: float = 0.5
    belief_router_social_weight: float = 1.0
    belief_router_comm_quantile: float = 0.1
    belief_router_social_cap: float = 0.6
    belief_prior_loss_weight: float = 0.0
    belief_prior_loss_min_conf: float = 0.05
    enable_node_attack: bool = False
    node_attack_budget: float = 0.0
    node_attack_perturb_scale: float = 0.25
    enable_edge_attack: bool = False
    edge_attack_drop_budget: float = 0.0
    edge_attack_stale_budget: float = 0.0
    edge_attack_perturb_budget: float = 0.0
    edge_attack_perturb_scale: float = 0.25
    edge_attack_relative_perturb: bool = False
    joint_attack_protocol: str = "legacy"
    shared_attack_operator: str = "norm_bounded_random"
    shared_attack_epsilon: float = 0.25
    enable_dynamic_topk: bool = False
    dynamic_topk_min_k: int = 1
    dynamic_topk_max_k: int = 3
    dynamic_topk_tau: float = 0.25
    dynamic_topk_budget_weight: float = 0.1
    enable_receiver_threshold: bool = False
    receiver_threshold_min: float = 0.05
    receiver_threshold_max: float = 0.55
    receiver_threshold_temperature: float = 0.15
    receiver_threshold_topk_k: int = 0
    receiver_threshold_target_keep_rate: float = 0.4
    receiver_threshold_keep_weight: float = 0.0
    receiver_threshold_supervision_weight: float = 0.0
    enable_risk_constrained_routing: bool = False
    routing_useful_keep_target: float = 0.95
    routing_harmful_leak_budget: float = 0.05
    routing_useful_constraint_weight: float = 0.1
    routing_harmful_constraint_weight: float = 0.1
    enable_recovery_aware_gate: bool = False
    receiver_recovery_threshold_min: float = 0.45
    receiver_recovery_threshold_max: float = 0.85
    enable_temporal_sender_reputation: bool = False
    sender_reputation_mode: str = "legacy"
    reputation_initial_attack_prob: float = 0.2
    reputation_evidence_scale: float = 1.0
    reputation_evidence_clip: float = 2.0
    reputation_brier_weight: float = 0.0
    enable_message_recovery: bool = False
    message_recovery_mode: str = "learned"
    message_recovery_loss_weight: float = 0.0
    message_recovery_confidence_weight: float = 0.0
    message_recovery_confidence_temperature: float = 0.5
    message_recovery_good_quality_threshold: float = 0.8
    enable_damage_aware_recovery: bool = False
    message_recovery_selection_margin: float = 0.05
    message_recovery_selection_temperature: float = 0.1
    enable_sampled_message_value_debug: bool = False
    enable_online_spatiotemporal_attribution: bool = False
    online_routing_mode: str = "joint"
    online_residual_threshold: float = 0.08221648901700976
    online_residual_temperature: float = 0.01
    enable_online_abstention_attention: bool = False
    online_self_logit_init: float = -2.0
    online_link_attack_prob: float = 0.1
    online_false_positive_rate: float = 0.01
    online_min_total_availability: float = 1e-4


class VITAAgent(torch.nn.Module):
    def __init__(self, cfg: VITAAgentConfig, action_space=None):
        super().__init__()
        self.cfg = cfg
        if cfg.enable_message_recovery and not cfg.enable_edge_trust:
            raise ValueError(
                "Message recovery requires edge trust to identify damaged links."
            )
        if cfg.enable_damage_aware_recovery and not cfg.enable_message_recovery:
            raise ValueError(
                "Damage-aware recovery requires message recovery to be enabled."
            )
        if cfg.enable_recovery_aware_gate and not cfg.enable_receiver_threshold:
            raise ValueError(
                "Recovery-aware gating requires receiver-adaptive threshold routing."
            )
        if cfg.enable_recovery_aware_gate and not cfg.enable_message_recovery:
            raise ValueError(
                "Recovery-aware gating requires message recovery to be enabled."
            )
        if cfg.enable_risk_constrained_routing and not cfg.enable_receiver_threshold:
            raise ValueError(
                "Risk-constrained routing requires receiver-adaptive threshold routing."
            )
        if cfg.enable_risk_constrained_routing and not cfg.enable_message_recovery:
            raise ValueError(
                "Risk-constrained routing requires message recovery to be enabled."
            )
        if (
            cfg.enable_risk_constrained_routing
            and cfg.receiver_threshold_supervision_weight > 0.0
        ):
            raise ValueError(
                "Risk-constrained routing replaces receiver gate BCE supervision."
            )
        if cfg.enable_risk_constrained_routing and cfg.enable_recovery_aware_gate:
            raise ValueError(
                "Risk-constrained routing uses the canonical single-threshold gate."
            )
        if cfg.joint_attack_protocol in {
            "shared_operator_v1",
            "shared_operator_v2",
            "shared_relative_random_v1",
            "realistic_heterogeneous_v1",
        } and not cfg.bypass_vib:
            raise ValueError(
                "message-space attack protocols require bypass_vib so node and link attacks act "
                "in the same message space."
            )
        if cfg.enable_online_spatiotemporal_attribution and not cfg.bypass_vib:
            raise ValueError(
                "Online spatiotemporal attribution requires bypass_vib so the "
                "predictor sees the trained 128-dimensional message space."
            )
        if (
            cfg.enable_online_abstention_attention
            and not cfg.enable_online_spatiotemporal_attribution
        ):
            raise ValueError("Online abstention attention requires online attribution")
        self.online_routing_mode = str(cfg.online_routing_mode).strip().lower()
        if self.online_routing_mode not in {
            "probe_only",
            "attention_only",
            "recovery_only",
            "joint",
        }:
            raise ValueError(
                "online_routing_mode must be one of probe_only, attention_only, "
                "recovery_only, or joint"
            )
        if float(cfg.online_residual_threshold) < 0.0:
            raise ValueError("online_residual_threshold must be non-negative")
        if float(cfg.online_residual_temperature) <= 0.0:
            raise ValueError("online_residual_temperature must be positive")
        encoder_options = {
            "recurrent": cfg.recurrent_backbone,
            "feature_normalization": cfg.use_feature_normalization,
            "orthogonal": cfg.use_orthogonal,
            "use_relu": cfg.use_relu,
            "layer_n": cfg.layer_n,
        }
        self._mappo_args = SimpleNamespace(
            hidden_size=int(cfg.hidden_dim),
            gain=float(cfg.policy_gain),
            use_orthogonal=bool(cfg.use_orthogonal),
            use_policy_active_masks=True,
            use_naive_recurrent_policy=False,
            use_recurrent_policy=False,
            recurrent_N=1,
            use_popart=False,
            use_feature_normalization=bool(cfg.use_feature_normalization),
            use_ReLU=bool(cfg.use_relu),
            stacked_frames=1,
            layer_N=int(cfg.layer_n),
            algorithm_name="mappo",
        )
        self.actor_encoder = FeatureEncoder(
            cfg.obs_dim, cfg.hidden_dim, **encoder_options
        )
        if not cfg.recurrent_backbone:
            resolved_action_space = action_space or Discrete(cfg.action_dim)
            if resolved_action_space.__class__.__name__ != "Discrete":
                raise NotImplementedError(
                    "VITA currently supports Discrete actions only."
                )
            if int(resolved_action_space.n) != int(cfg.action_dim):
                raise ValueError("action_space.n must match cfg.action_dim")
            # Match MAPPO initialization order: actor base, action layer, critic.
            self.action_layer = ACTLayer(
                resolved_action_space,
                cfg.hidden_dim,
                cfg.use_orthogonal,
                cfg.policy_gain,
                self._mappo_args,
            )
            self.policy_head = self.action_layer.action_out.linear
        if cfg.recurrent_backbone:
            self.critic_encoder = FeatureEncoder(
                cfg.state_dim, cfg.hidden_dim, **encoder_options
            )
            self.mappo_critic = None
        else:
            # Keep the centralized critic on MAPPO's native implementation.
            self.critic_encoder = None
            self.mappo_critic = R_Critic(
                self._mappo_args, [int(cfg.state_dim)]
            )
        feedforward_backbone_rng_state = (
            torch.get_rng_state() if not cfg.recurrent_backbone else None
        )
        self.comm_encoder = FeatureEncoder(
            cfg.obs_dim, cfg.hidden_dim, **encoder_options
        )
        self.trust_predictor = TrustPredictor(
            cfg.hidden_dim,
            cfg.action_dim,
            cfg.trust_gamma,
            pair_product=cfg.trust_pair_product,
        )
        message_dim = cfg.hidden_dim if bool(cfg.bypass_vib) else cfg.latent_dim
        self.vib_gat = VIBGATLayer(
            cfg.hidden_dim,
            message_dim,
            cfg.kl_beta,
            cfg.attn_bias_coef,
            cfg.kl_free_bits,
            attention_only=cfg.attention_only,
            trust_attention_mode=cfg.trust_attention_mode,
        )
        self.node_attacker = NodeAttackModel(
            enable=cfg.enable_node_attack,
            attack_budget=cfg.node_attack_budget,
            perturb_scale=cfg.node_attack_perturb_scale,
            joint_attack_protocol=cfg.joint_attack_protocol,
            shared_attack_operator=cfg.shared_attack_operator,
            shared_attack_epsilon=cfg.shared_attack_epsilon,
        )
        self.edge_attacker = EdgeAttackModel(
            enable=cfg.enable_edge_attack,
            drop_budget=cfg.edge_attack_drop_budget,
            stale_budget=cfg.edge_attack_stale_budget,
            perturb_budget=cfg.edge_attack_perturb_budget,
            perturb_scale=cfg.edge_attack_perturb_scale,
            relative_perturb=cfg.edge_attack_relative_perturb,
            joint_attack_protocol=cfg.joint_attack_protocol,
            shared_attack_operator=cfg.shared_attack_operator,
            shared_attack_epsilon=cfg.shared_attack_epsilon,
        )
        self.dynamic_topk_router = DynamicTopKRouter(
            cfg.hidden_dim,
            enable=cfg.enable_dynamic_topk,
            min_k=cfg.dynamic_topk_min_k,
            max_k=cfg.dynamic_topk_max_k,
            tau=cfg.dynamic_topk_tau,
        )
        self.receiver_threshold_router = ReceiverThresholdRouter(
            cfg.hidden_dim,
            enable=cfg.enable_receiver_threshold,
            min_threshold=cfg.receiver_threshold_min,
            max_threshold=cfg.receiver_threshold_max,
            temperature=cfg.receiver_threshold_temperature,
            topk_k=cfg.receiver_threshold_topk_k,
            recovery_aware=cfg.enable_recovery_aware_gate,
            recovery_min_threshold=cfg.receiver_recovery_threshold_min,
            recovery_max_threshold=cfg.receiver_recovery_threshold_max,
        )
        self.temporal_sender_reputation = TemporalSenderReputation(
            enable=cfg.enable_temporal_sender_reputation,
            mode=cfg.sender_reputation_mode,
            initial_attack_prob=cfg.reputation_initial_attack_prob,
            evidence_scale=cfg.reputation_evidence_scale,
            evidence_clip=cfg.reputation_evidence_clip,
        )
        self.message_recovery = TrustConditionedMessageRecovery(
            message_dim,
            cfg.hidden_dim,
            enable=cfg.enable_message_recovery,
            mode=cfg.message_recovery_mode,
            loss_weight=cfg.message_recovery_loss_weight,
            confidence_weight=cfg.message_recovery_confidence_weight,
            confidence_temperature=cfg.message_recovery_confidence_temperature,
            damage_aware=cfg.enable_damage_aware_recovery,
            selection_margin=cfg.message_recovery_selection_margin,
            selection_temperature=cfg.message_recovery_selection_temperature,
        )
        if cfg.enable_online_spatiotemporal_attribution:
            self.clean_message_predictor = CleanMessagePredictor(
                CleanMessagePredictorConfig(
                    message_dim=message_dim,
                    receiver_context_dim=cfg.hidden_dim,
                )
            )
            self.online_spatiotemporal_attribution = (
                OnlineSpatiotemporalAttribution(
                    OnlineSpatiotemporalAttributionConfig(
                        link_attack_prob=cfg.online_link_attack_prob,
                        false_positive_rate=cfg.online_false_positive_rate,
                        false_negative_rate=0.0,
                    )
                )
            )
            self.clean_message_predictor.requires_grad_(False)
            self.clean_message_predictor.eval()
        else:
            self.clean_message_predictor = None
            self.online_spatiotemporal_attribution = None
        if cfg.enable_online_abstention_attention:
            self.online_self_logit_head = torch.nn.Linear(cfg.hidden_dim, 1)
            torch.nn.init.zeros_(self.online_self_logit_head.weight)
            torch.nn.init.constant_(
                self.online_self_logit_head.bias, float(cfg.online_self_logit_init)
            )
        else:
            self.online_self_logit_head = None
        self.residual = GatedResidualBlock(cfg.hidden_dim)
        self.neighbor_norm = torch.nn.LayerNorm(cfg.hidden_dim)
        self.comm_dropout = torch.nn.Dropout(cfg.comm_dropout)
        # MAPPO's policy head sees LayerNorm'd encoder features. Feed-forward VITA
        # still fuses communication after that LayerNorm, so the residual must
        # consume a similarly scaled communication vector or comm dominates self.
        self.comm_feat_norm = (
            torch.nn.Identity()
            if cfg.recurrent_backbone
            else torch.nn.LayerNorm(cfg.hidden_dim)
        )
        if cfg.recurrent_backbone:
            critic_hidden = max(cfg.hidden_dim, 256)
            self.critic_mlp = torch.nn.Sequential(
                torch.nn.Linear(cfg.hidden_dim, critic_hidden),
                torch.nn.ReLU(),
                torch.nn.Linear(critic_hidden, critic_hidden),
                torch.nn.ReLU(),
                torch.nn.Linear(critic_hidden, cfg.hidden_dim),
            )
            self.policy_head = torch.nn.Linear(cfg.hidden_dim, cfg.action_dim)
            self.value_head = torch.nn.Linear(cfg.hidden_dim, 1)
            self.action_layer = None
        else:
            # MAPPO applies its value head directly to the feed-forward base.
            self.critic_mlp = torch.nn.Identity()
            self.value_head = self.mappo_critic.v_out
        self.prior_norm = torch.nn.LayerNorm(cfg.hidden_dim)
        self.prior_predictor = torch.nn.Sequential(
            torch.nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
        )
        torch.nn.init.zeros_(self.prior_predictor[-1].weight)
        torch.nn.init.zeros_(self.prior_predictor[-1].bias)
        if feedforward_backbone_rng_state is not None:
            # Auxiliary communication modules must not change the MAPPO
            # rollout/minibatch random stream for paired feed-forward runs.
            torch.set_rng_state(feedforward_backbone_rng_state)
        self.comm_enabled = True
        self.comm_strength = 0.0
        self.trust_strength = 0.0

    def to(self, *args, **kwargs):
        module = super().to(*args, **kwargs)
        if self.mappo_critic is not None:
            parameter = next(self.mappo_critic.parameters())
            self.mappo_critic.tpdv = {
                "dtype": torch.float32,
                "device": parameter.device,
            }
        return module

    def load_state_dict(self, state_dict, strict: bool = True):
        if not self.cfg.recurrent_backbone:
            state_dict = state_dict.copy()

            def migrate_encoder(source_prefix, target_prefix):
                suffix_map = {
                    "feature_norm.": "feature_norm.",
                    "mlp.0.": "mlp.fc1.0.",
                    "mlp.2.": "mlp.fc1.2.",
                }
                for index in range(max(0, int(self.cfg.layer_n))):
                    suffix_map[f"mlp.{3 + 3 * index}."] = f"mlp.fc2.{index}.0."
                    suffix_map[f"mlp.{5 + 3 * index}."] = f"mlp.fc2.{index}.2."
                for source_suffix, target_suffix in suffix_map.items():
                    for ending in ("weight", "bias"):
                        old_key = source_prefix + source_suffix + ending
                        if old_key in state_dict:
                            new_key = target_prefix + target_suffix + ending
                            state_dict[new_key] = state_dict.pop(old_key)

            migrate_encoder("actor_encoder.", "actor_encoder.mappo_base.")
            migrate_encoder("comm_encoder.", "comm_encoder.mappo_base.")
            migrate_encoder("critic_encoder.", "mappo_critic.base.")
            for suffix in ("weight", "bias"):
                policy_key = "policy_head." + suffix
                action_key = "action_layer.action_out.linear." + suffix
                if policy_key in state_dict and action_key not in state_dict:
                    state_dict[action_key] = state_dict[policy_key]
                value_key = "value_head." + suffix
                critic_value_key = "mappo_critic.v_out." + suffix
                if value_key in state_dict and critic_value_key not in state_dict:
                    state_dict[critic_value_key] = state_dict[value_key]

        has_trust = any(key.startswith("trust_predictor.") for key in state_dict)
        has_utility_head = any(key.startswith("trust_predictor.utility_head.") for key in state_dict)
        has_node_head = any(key.startswith("trust_predictor.node_head.") for key in state_dict)
        has_receiver_ctx = any(key.startswith("trust_predictor.receiver_context_net.") for key in state_dict)
        has_pair_fusion = any(key.startswith("trust_predictor.pair_fusion.") for key in state_dict)
        has_node_posterior = any(key.startswith("trust_predictor.node_posterior_net.") for key in state_dict)
        has_preliminary_edge = any(key.startswith("trust_predictor.preliminary_edge_head.") for key in state_dict)
        has_recovery = any(key.startswith("message_recovery.") for key in state_dict)
        has_dynamic_router = any(key.startswith("dynamic_topk_router.") for key in state_dict)
        has_threshold_router = any(key.startswith("receiver_threshold_router.") for key in state_dict)
        has_recovery_threshold_head = any(
            key.startswith("receiver_threshold_router.recovery_threshold_mlp.")
            for key in state_dict
        )
        has_clean_predictor = any(
            key.startswith("clean_message_predictor.") for key in state_dict
        )
        has_online_self_head = any(
            key.startswith("online_self_logit_head.") for key in state_dict
        )
        if (
            not self.cfg.enable_online_spatiotemporal_attribution
            and has_clean_predictor
        ):
            state_dict = state_dict.copy()
            for key in tuple(state_dict):
                if key.startswith("clean_message_predictor."):
                    del state_dict[key]
            has_clean_predictor = False
        if (
            not self.cfg.enable_online_abstention_attention
            and has_online_self_head
        ):
            state_dict = state_dict.copy()
            for key in tuple(state_dict):
                if key.startswith("online_self_logit_head."):
                    del state_dict[key]
            has_online_self_head = False
        if (
            (not has_trust)
            or (not has_utility_head)
            or (not has_node_head)
            or (not has_receiver_ctx)
            or (not has_pair_fusion)
            or (not has_node_posterior)
            or (not has_preliminary_edge)
            or (self.cfg.enable_message_recovery and not has_recovery)
            or (not has_dynamic_router)
            or (not has_threshold_router)
            or (
                self.cfg.enable_recovery_aware_gate
                and not has_recovery_threshold_head
            )
            or (
                self.cfg.enable_online_spatiotemporal_attribution
                and not has_clean_predictor
            )
            or (
                self.cfg.enable_online_abstention_attention
                and not has_online_self_head
            )
        ):
            return super().load_state_dict(state_dict, strict=False)
        return super().load_state_dict(state_dict, strict=strict)

    def set_comm_enabled(self, enabled: bool) -> None:
        self.comm_enabled = enabled
        if not enabled:
            self.comm_strength = 0.0

    def set_comm_strength(self, strength: float) -> None:
        self.comm_strength = float(max(0.0, min(1.0, strength)))

    def set_trust_strength(self, strength: float) -> None:
        if not self.cfg.enable_trust:
            self.trust_strength = 0.0
            return
        self.trust_strength = float(max(0.0, min(1.0, strength)))

    def set_trust_active(self, active: bool) -> None:
        self.set_trust_strength(1.0 if active else 0.0)

    @property
    def rnn_hidden_dim(self) -> int:
        return self.cfg.hidden_dim

    def _zero_scalar(self, ref: torch.Tensor) -> torch.Tensor:
        return torch.zeros(1, device=ref.device, dtype=ref.dtype)

    @staticmethod
    def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.to(dtype=values.dtype)
        return (values * weights).sum() / weights.sum().clamp_min(1.0)

    def _zero_belief_debug(self, ref: torch.Tensor) -> Dict[str, torch.Tensor]:
        zero = self._zero_scalar(ref)
        return {
            "belief_prior_loss": zero,
            "belief_error": zero,
            "belief_self_conf": zero,
            "belief_comm_conf": zero,
            "reliable_evidence_mass": zero,
            "route_w_self": zero,
            "route_w_social": zero,
            "route_w_prior": zero,
        }

    def _binary_classification_stats(
        self,
        probs: torch.Tensor,
        targets: torch.Tensor | None,
        valid_mask: torch.Tensor,
        *,
        threshold: float = 0.5,
    ) -> Dict[str, torch.Tensor]:
        zero = self._zero_scalar(probs)
        metrics = {
            "malicious_acc": zero,
            "malicious_precision": zero,
            "malicious_recall": zero,
            "malicious_f1": zero,
            "malicious_pred_pos_rate": zero,
            "malicious_target_pos_rate": zero,
        }
        if targets is None:
            return metrics

        flat_valid = valid_mask.bool()
        scores = probs.squeeze(-1).clamp(0.0, 1.0)
        target = targets.squeeze(-1).clamp(0.0, 1.0)
        target_pos = target > threshold
        pred_pos = scores > threshold
        valid_float = flat_valid.float()

        tp = ((pred_pos & target_pos).float() * valid_float).sum()
        fp = ((pred_pos & (~target_pos)).float() * valid_float).sum()
        fn = (((~pred_pos) & target_pos).float() * valid_float).sum()

        metrics["malicious_acc"] = self._masked_mean(
            (pred_pos == target_pos).float(), flat_valid
        )
        metrics["malicious_precision"] = tp / (tp + fp).clamp_min(1.0)
        metrics["malicious_recall"] = tp / (tp + fn).clamp_min(1.0)
        metrics["malicious_f1"] = (
            2.0
            * metrics["malicious_precision"]
            * metrics["malicious_recall"]
            / (metrics["malicious_precision"] + metrics["malicious_recall"]).clamp_min(1e-6)
        )
        metrics["malicious_pred_pos_rate"] = self._masked_mean(
            pred_pos.float(), flat_valid
        )
        metrics["malicious_target_pos_rate"] = self._masked_mean(
            target_pos.float(), flat_valid
        )
        return metrics

    def _retention_diagnostics(
        self,
        keep_weights: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        malicious_targets: torch.Tensor | None = None,
        utility_targets: torch.Tensor | None = None,
        useful_threshold: float = 0.5,
    ) -> Dict[str, torch.Tensor]:
        zero = self._zero_scalar(keep_weights)
        metrics = {
            "kept_malicious_ratio": zero,
            "dropped_malicious_ratio": zero,
            "malicious_keep_ratio": zero,
            "clean_keep_ratio": zero,
            "kept_utility_target_mean": zero,
            "dropped_utility_target_mean": zero,
            "useful_keep_ratio": zero,
            "useless_keep_ratio": zero,
        }

        flat_valid = valid_mask.bool()
        keep = keep_weights.squeeze(-1).clamp(0.0, 1.0)
        valid_float = flat_valid.float()
        keep = keep * valid_float
        drop = (valid_float - keep).clamp(0.0, 1.0)

        if malicious_targets is not None:
            mal = malicious_targets.squeeze(-1).clamp(0.0, 1.0)
            metrics["kept_malicious_ratio"] = (keep * mal).sum() / keep.sum().clamp_min(1.0)
            metrics["dropped_malicious_ratio"] = (drop * mal).sum() / drop.sum().clamp_min(1.0)

            mal_mask = (mal > 0.5) & flat_valid
            clean_mask = (~(mal > 0.5)) & flat_valid
            metrics["malicious_keep_ratio"] = self._masked_mean(keep, mal_mask)
            metrics["clean_keep_ratio"] = self._masked_mean(keep, clean_mask)

        if utility_targets is not None:
            util = utility_targets.squeeze(-1).clamp(0.0, 1.0)
            metrics["kept_utility_target_mean"] = (keep * util).sum() / keep.sum().clamp_min(1.0)
            metrics["dropped_utility_target_mean"] = (drop * util).sum() / drop.sum().clamp_min(1.0)

            useful_mask = (util > useful_threshold) & flat_valid
            useless_mask = (~(util > useful_threshold)) & flat_valid
            metrics["useful_keep_ratio"] = self._masked_mean(keep, useful_mask)
            metrics["useless_keep_ratio"] = self._masked_mean(keep, useless_mask)

        return metrics

    def _risk_constrained_routing_stats(
        self,
        gate_weights: torch.Tensor,
        useful_targets: torch.Tensor,
        harmful_targets: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        useful_keep_target: float,
        harmful_leak_budget: float,
    ) -> Dict[str, torch.Tensor]:
        gate = gate_weights.squeeze(-1).clamp(0.0, 1.0)
        useful = useful_targets.squeeze(-1).detach().clamp(0.0, 1.0)
        harmful = harmful_targets.squeeze(-1).detach().clamp(0.0, 1.0)
        valid = valid_mask.squeeze(-1).to(gate.dtype)

        useful_weight = useful * valid
        harmful_weight = harmful * valid
        useful_mass = useful_weight.sum()
        harmful_mass = harmful_weight.sum()
        useful_active = (useful_mass > 1e-6).to(gate.dtype)
        harmful_active = (harmful_mass > 1e-6).to(gate.dtype)

        useful_keep = (
            (gate * useful_weight).sum() / useful_mass.clamp_min(1e-6)
        ) * useful_active
        harmful_leak = (
            (gate * harmful_weight).sum() / harmful_mass.clamp_min(1e-6)
        ) * harmful_active
        useful_target = gate.new_tensor(
            max(0.0, min(1.0, useful_keep_target))
        )
        harmful_budget = gate.new_tensor(
            max(0.0, min(1.0, harmful_leak_budget))
        )
        useful_violation = F.relu(useful_target - useful_keep) * useful_active
        harmful_violation = F.relu(harmful_leak - harmful_budget) * harmful_active
        return {
            "useful_message_keep_ratio": useful_keep,
            "harmful_message_leakage_ratio": harmful_leak,
            "useful_keep_violation": useful_violation,
            "harmful_leak_violation": harmful_violation,
        }

    def _encode_neighbors(self, neighbor_seq: torch.Tensor) -> torch.Tensor:
        bsz, k, t, dim = neighbor_seq.shape
        flat = neighbor_seq.view(bsz * k, t, dim)
        feat, _ = self.comm_encoder(flat, None, None)
        feat = self.neighbor_norm(feat)
        return feat.view(bsz, k, -1)

    def _encode_stale_neighbors(self, neighbor_seq: torch.Tensor) -> torch.Tensor:
        if neighbor_seq.size(2) <= 1:
            return self._encode_neighbors(neighbor_seq)
        stale_seq = neighbor_seq[:, :, :-1, :]
        return self._encode_neighbors(stale_seq)

    def _predict_prior(
        self,
        rnn_states_actor: torch.Tensor,
        masks: torch.Tensor | None,
    ) -> torch.Tensor:
        if masks is None:
            mask = torch.ones(
                rnn_states_actor.size(0),
                1,
                device=rnn_states_actor.device,
                dtype=rnn_states_actor.dtype,
            )
        else:
            mask = torch.nan_to_num(masks, nan=0.0, posinf=1.0, neginf=0.0).view(rnn_states_actor.size(0), -1)
            mask = mask[:, :1].clamp(0.0, 1.0)
        prior_input = rnn_states_actor * mask
        delta = self.prior_predictor(self.prior_norm(prior_input))
        return prior_input + delta

    def _compute_belief_prior(
        self,
        self_feat: torch.Tensor,
        rnn_states_actor: torch.Tensor,
        masks: torch.Tensor | None,
        *,
        training: bool,
    ) -> Dict[str, torch.Tensor]:
        if not bool(getattr(self.cfg, "enable_belief_router", False)):
            ones = torch.ones(
                self_feat.size(0), 1, device=self_feat.device, dtype=self_feat.dtype
            )
            zeros = torch.zeros_like(ones)
            return {
                "prior_feat": self_feat,
                "receiver_context": self_feat,
                "self_conf": ones,
                "belief_error": zeros,
                "belief_prior_loss": self._zero_scalar(self_feat),
            }

        if masks is None:
            mask = torch.ones(
                rnn_states_actor.size(0),
                1,
                device=rnn_states_actor.device,
                dtype=rnn_states_actor.dtype,
            )
        else:
            mask = torch.nan_to_num(masks, nan=0.0, posinf=1.0, neginf=0.0).view(rnn_states_actor.size(0), -1)
            mask = mask[:, :1].clamp(0.0, 1.0)
        prior_input = rnn_states_actor * mask
        prior_available = prior_input.norm(dim=-1, keepdim=True) > 1e-6

        prior_feat = self._predict_prior(rnn_states_actor, masks)
        self_norm = F.normalize(torch.nan_to_num(self_feat), p=2, dim=-1)
        prior_norm = F.normalize(torch.nan_to_num(prior_feat), p=2, dim=-1)
        cosine = (self_norm * prior_norm).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
        error = (0.5 * (1.0 - cosine)).clamp(0.0, 1.0)

        reset_mask = mask <= 0.5
        no_prior_mask = reset_mask | (~prior_available)
        error = torch.where(no_prior_mask, torch.zeros_like(error), error)

        tau = float(max(1e-6, getattr(self.cfg, "belief_router_tau", 3.0)))
        self_conf = torch.exp(-tau * error).clamp(0.0, 1.0)
        self_conf = torch.where(no_prior_mask, torch.ones_like(self_conf), self_conf)
        context_conf = self_conf.detach()
        receiver_context = context_conf * self_feat + (1.0 - context_conf) * prior_feat

        prior_loss = self._zero_scalar(self_feat)
        loss_weight = float(max(0.0, getattr(self.cfg, "belief_prior_loss_weight", 0.0)))
        if training and loss_weight > 0.0 and bool(getattr(self.cfg, "enable_belief_router", False)):
            min_conf = float(max(0.0, min(1.0, getattr(self.cfg, "belief_prior_loss_min_conf", 0.05))))
            available_weight = prior_available.float().detach()
            weight = self_conf.detach().clamp(min=min_conf, max=1.0) * available_weight
            mse = (prior_norm - self_norm.detach()).pow(2).mean(dim=-1, keepdim=True)
            denom = weight.sum().clamp_min(1.0)
            prior_loss = loss_weight * (weight * mse).sum() / denom

        return {
            "prior_feat": prior_feat,
            "receiver_context": receiver_context,
            "self_conf": self_conf,
            "belief_error": error,
            "belief_prior_loss": prior_loss,
        }

    def _belief_route(
        self,
        self_feat: torch.Tensor,
        comm_feat: torch.Tensor,
        comm_out: Dict[str, torch.Tensor],
        belief_out: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if not bool(getattr(self.cfg, "enable_belief_router", False)):
            fused = self.residual(self_feat, comm_feat, self.comm_enabled, self.comm_strength)
            debug = self._zero_belief_debug(self_feat)
            debug["belief_prior_loss"] = belief_out.get("belief_prior_loss", self._zero_scalar(self_feat))
            return fused, debug

        prior_feat = belief_out["prior_feat"]
        receiver_context = belief_out["receiver_context"]
        self_conf = belief_out["self_conf"]
        belief_error = belief_out["belief_error"]

        social_feat = self.residual(receiver_context, comm_feat, self.comm_enabled, self.comm_strength)
        edge_reliability = comm_out.get("edge_reliability")
        edge_malicious_prob = comm_out.get("edge_malicious_prob")
        edge_consistency = comm_out.get("edge_consistency")
        edge_valid = comm_out.get("edge_allocation")
        if edge_valid is None:
            edge_valid = comm_out.get("edge_valid_mask")
        reliable_evidence_mass = torch.zeros_like(self_conf)
        if edge_reliability is None or edge_valid is None:
            comm_conf = torch.zeros_like(self_conf)
        else:
            valid = torch.nan_to_num(edge_valid, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)
            reliability = torch.nan_to_num(edge_reliability, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
            denom = valid.sum(dim=1).clamp_min(1.0)
            mean_reliability = (reliability * valid).sum(dim=1) / denom
            reliable_evidence_mass = mean_reliability
            valid_bool = valid.squeeze(-1) > 0.5
            masked_reliability = reliability.squeeze(-1).masked_fill(~valid_bool, 2.0)
            q = float(max(0.0, min(1.0, getattr(self.cfg, "belief_router_comm_quantile", 0.1))))
            sorted_reliability, _ = torch.sort(masked_reliability, dim=1)
            valid_count = valid_bool.sum(dim=1, keepdim=True)
            q_index = torch.floor(q * (valid_count.float() - 1.0).clamp_min(0.0)).long()
            low_reliability = sorted_reliability.gather(1, q_index).clamp(0.0, 1.0)
            low_reliability = torch.where(valid_count > 0, low_reliability, torch.zeros_like(low_reliability))
            comm_conf = 0.5 * mean_reliability + 0.5 * low_reliability
            use_source_aware_reputation = self.temporal_sender_reputation.mode in (
                "temporal", "instant", "off"
            )
            if edge_malicious_prob is not None and not use_source_aware_reputation:
                malicious_prob = torch.nan_to_num(edge_malicious_prob, nan=1.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
                clean_prob = (1.0 - malicious_prob).clamp(0.0, 1.0)
                clean_conf = (clean_prob * valid).sum(dim=1) / denom
                comm_conf = comm_conf * clean_conf
            if edge_consistency is not None and not use_source_aware_reputation:
                consistency = torch.nan_to_num(edge_consistency, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
                consistency_conf = (consistency * valid).sum(dim=1) / denom
                comm_conf = comm_conf * consistency_conf
            has_valid = (valid.sum(dim=1) > 0.5).float()
            comm_conf = comm_conf * has_valid
        if (not self.comm_enabled) or float(self.comm_strength) <= 0.0:
            comm_conf = torch.zeros_like(self_conf)
        else:
            comm_conf = comm_conf * float(self.comm_strength)
        comm_conf = comm_conf.clamp(0.0, 1.0)

        strength = float(max(0.0, min(1.0, getattr(self.cfg, "belief_router_strength", 1.0))))
        self_floor = float(max(0.0, min(1.0, getattr(self.cfg, "belief_router_self_floor", 0.1))))
        prior_weight = float(max(0.0, getattr(self.cfg, "belief_router_prior_weight", 0.5)))
        social_weight = float(max(0.0, getattr(self.cfg, "belief_router_social_weight", 1.0)))
        social_cap = float(max(0.0, min(1.0, getattr(self.cfg, "belief_router_social_cap", 0.6))))

        route_self_conf = self_conf.detach()
        route_comm_conf = comm_conf.detach()
        uncertainty = (1.0 - route_self_conf).clamp(0.0, 1.0)
        self_score = self_floor + (1.0 - self_floor) * route_self_conf
        social_score = social_weight * uncertainty * route_comm_conf
        prior_score = prior_weight * uncertainty * (1.0 - route_comm_conf)
        scores = torch.cat([self_score, social_score, prior_score], dim=-1).clamp_min(1e-6)
        weights = scores / scores.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        w_self = weights[:, 0:1]
        w_social = weights[:, 1:2]
        w_prior = weights[:, 2:3]
        if social_cap < 1.0:
            capped_social = w_social.clamp(max=social_cap)
            overflow = w_social - capped_social
            non_social = (w_self + w_prior).clamp_min(1e-6)
            w_self = w_self + overflow * (w_self / non_social)
            w_prior = w_prior + overflow * (w_prior / non_social)
            w_social = capped_social
            route_norm = (w_self + w_social + w_prior).clamp_min(1e-6)
            w_self = w_self / route_norm
            w_social = w_social / route_norm
            w_prior = w_prior / route_norm

        routed = w_self * self_feat + w_social * social_feat + w_prior * prior_feat
        default_fused = self.residual(self_feat, comm_feat, self.comm_enabled, self.comm_strength)
        fused = (1.0 - strength) * default_fused + strength * routed
        debug = {
            "belief_prior_loss": belief_out.get("belief_prior_loss", self._zero_scalar(self_feat)),
            "belief_error": belief_error.mean(),
            "belief_self_conf": self_conf.mean(),
            "belief_comm_conf": comm_conf.mean(),
            "reliable_evidence_mass": reliable_evidence_mass.mean(),
            "route_w_self": w_self.mean(),
            "route_w_social": w_social.mean(),
            "route_w_prior": w_prior.mean(),
        }
        return fused, debug

    def _vib_consistency_loss(
        self,
        neighbor_seq: torch.Tensor,
        sender_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        zero = self._zero_scalar(neighbor_seq)
        weight = float(max(0.0, getattr(self.cfg, "vib_consistency_weight", 0.0)))
        noise_std = float(max(0.0, getattr(self.cfg, "vib_consistency_noise_std", 0.0)))
        if (
            weight <= 0.0
            or noise_std <= 0.0
            or (not self.cfg.enable_kl)
            or bool(self.cfg.bypass_vib)
            or bool(self.cfg.attention_only)
            or neighbor_seq.numel() == 0
        ):
            return zero, zero

        edge_mask = torch.nan_to_num(sender_mask.squeeze(-1), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        if not bool((edge_mask > 0.5).any()):
            return zero, zero

        noise_mask = edge_mask.view(edge_mask.size(0), edge_mask.size(1), 1, 1)
        view1 = neighbor_seq + torch.randn_like(neighbor_seq) * noise_std * noise_mask
        view2 = neighbor_seq + torch.randn_like(neighbor_seq) * noise_std * noise_mask
        mu1 = self.vib_gat.encode_mean_latent(self._encode_neighbors(view1))
        mu2 = self.vib_gat.encode_mean_latent(self._encode_neighbors(view2))
        mu1 = F.normalize(mu1, p=2, dim=-1)
        mu2 = F.normalize(mu2, p=2, dim=-1)
        per_edge = (mu1 - mu2).pow(2).mean(dim=-1)
        raw_loss = (per_edge * edge_mask).sum() / edge_mask.sum().clamp_min(1.0)
        scaled_loss = raw_loss * weight * float(self.comm_strength)
        return scaled_loss, raw_loss.detach()

    def _mask_logits(self, logits: torch.Tensor, avail_actions: torch.Tensor | None) -> torch.Tensor:
        logits = torch.nan_to_num(logits, nan=-1e9, posinf=1e9, neginf=-1e9)
        if avail_actions is None:
            return logits
        avail_actions = torch.nan_to_num(avail_actions, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)
        logits = logits + avail_actions * 1e-6
        mask = avail_actions < 0.5
        all_masked = mask.all(dim=-1, keepdim=True)
        if all_masked.any():
            idx = torch.argmax(avail_actions, dim=-1, keepdim=True)
            mask = mask.clone()
            mask.scatter_(dim=-1, index=idx, value=False)
        return logits.masked_fill(mask, -1e9)

    def _policy_distribution(
        self,
        features: torch.Tensor,
        avail_actions: torch.Tensor | None,
    ):
        if self.action_layer is not None:
            return self.action_layer.action_out(features, avail_actions)
        logits = self._mask_logits(self.policy_head(features), avail_actions)
        return Categorical(logits=logits)

    def _policy_logits(self, features, avail_actions):
        return self._policy_distribution(features, avail_actions).logits
    def _compute_consistency_score(
        self,
        self_feat: torch.Tensor,
        recv_feat: torch.Tensor,
        neighbor_uncertainty: torch.Tensor,
    ) -> torch.Tensor:
        noise_std = float(max(0.0, getattr(self.cfg, "trust_consistency_noise_std", 0.0)))
        if noise_std <= 0.0:
            return torch.ones(
                recv_feat.size(0),
                recv_feat.size(1),
                1,
                device=recv_feat.device,
                dtype=recv_feat.dtype,
            )

        direction = torch.tanh(recv_feat)
        direction_scale = direction.abs().mean(dim=-1, keepdim=True).clamp_min(1e-6)
        delta = noise_std * direction / direction_scale

        logits_pos, _, _, malicious_pos, _ = self.trust_predictor(
            recv_feat + delta,
            neighbor_uncertainty,
            receiver_context=self_feat,
        )
        logits_neg, _, _, malicious_neg, _ = self.trust_predictor(
            recv_feat - delta,
            neighbor_uncertainty,
            receiver_context=self_feat,
        )

        logp_pos = F.log_softmax(logits_pos, dim=-1)
        logp_neg = F.log_softmax(logits_neg, dim=-1)
        prob_pos = logp_pos.exp()
        prob_neg = logp_neg.exp()
        mean_prob = (0.5 * (prob_pos + prob_neg)).clamp_min(1e-6)
        log_mean = mean_prob.log()
        js = 0.5 * (
            (prob_pos * (logp_pos - log_mean)).sum(dim=-1, keepdim=True)
            + (prob_neg * (logp_neg - log_mean)).sum(dim=-1, keepdim=True)
        )
        denom = max(
            float(torch.log(torch.tensor(max(int(logits_pos.size(-1)), 2), device=recv_feat.device))),
            1.0,
        )
        js = js / denom

        malicious_gap = (torch.sigmoid(malicious_pos) - torch.sigmoid(malicious_neg)).abs()
        instability = 0.5 * js + 0.5 * malicious_gap
        return (1.0 - instability).clamp(1e-6, 1.0)

    def _compute_utility(
        self,
        self_feat: torch.Tensor,
        recv_feat: torch.Tensor,
        neighbor_uncertainty: torch.Tensor,
        node_attack_prior: torch.Tensor | None,
        received_mask: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        evidence = self.trust_predictor.extract_evidence(
            recv_feat,
            neighbor_uncertainty,
            self_feat,
        )
        node_evidence_logits = evidence["node_evidence_logits"]
        preliminary_edge_logits = evidence["preliminary_edge_logits"]
        edge_trust_active = bool(self.cfg.enable_edge_trust)
        preliminary_edge_prob = (
            torch.sigmoid(preliminary_edge_logits).clamp(0.0, 1.0)
            if edge_trust_active
            else torch.zeros_like(preliminary_edge_logits)
        )
        reputation_out = self.temporal_sender_reputation(
            node_attack_prior,
            node_evidence_logits,
            received_mask,
            edge_clean_prob=1.0 - preliminary_edge_prob,
        )
        node_attack_posterior = reputation_out["attack_posterior"]
        sender_reputation_active = self.temporal_sender_reputation.mode != "off"
        trust_logits, confidence_trust, malicious_logits, utility_logits = (
            self.trust_predictor.predict_from_evidence(
                evidence,
                node_attack_posterior,
                condition_on_node_posterior=sender_reputation_active,
            )
        )
        node_logits = reputation_out["posterior_logits"]
        node_malicious_prob = node_attack_posterior
        malicious_prob = (
            torch.sigmoid(malicious_logits).clamp(0.0, 1.0)
            if edge_trust_active
            else torch.zeros_like(malicious_logits)
        )
        confidence_trust = confidence_trust.clamp(1e-6, 1.0)
        mix = float(max(0.0, min(1.0, getattr(self.cfg, "trust_reliability_mix", 0.5))))
        malicious_gate_coef = float(max(0.0, getattr(self.cfg, "trust_malicious_gate_coef", 1.0)))
        node_keep = (1.0 - node_malicious_prob).clamp(0.0, 1.0)
        malicious_gate = (1.0 - malicious_gate_coef * malicious_prob).clamp(0.0, 1.0)
        utility_score = torch.sigmoid(utility_logits).clamp(0.0, 1.0)
        if not edge_trust_active:
            edge_keep = torch.ones_like(malicious_gate)
        elif self.temporal_sender_reputation.mode in {"temporal", "instant", "off"}:
            edge_keep = malicious_gate.clamp(1e-6, 1.0)
        else:
            edge_keep = ((1.0 - mix) * confidence_trust + mix * malicious_gate).clamp(1e-6, 1.0)

        consistency_mix = float(max(0.0, min(1.0, getattr(self.cfg, "trust_consistency_mix", 0.0))))
        consistency_score = (
            self._compute_consistency_score(self_feat, recv_feat, neighbor_uncertainty)
            if edge_trust_active
            else torch.ones_like(edge_keep)
        )
        edge_reliability = ((1.0 - consistency_mix) * edge_keep + consistency_mix * consistency_score).clamp(
            1e-6, 1.0
        )
        gate_reliability = (node_keep * edge_reliability).clamp(1e-6, 1.0)

        if bool(getattr(self.cfg, "enable_receiver_threshold", False)):
            reliability = gate_reliability
        elif bool(getattr(self.cfg, "trust_use_utility_for_gate", True)):
            utility_mix = float(max(0.0, min(1.0, getattr(self.cfg, "trust_utility_mix", 0.6))))
            if bool(getattr(self.cfg, "trust_gate_product", False)):
                reliability = gate_reliability * ((1.0 - utility_mix) + utility_mix * utility_score)
            else:
                reliability = (1.0 - utility_mix) * gate_reliability + utility_mix * utility_score
        else:
            reliability = gate_reliability
        reliability = reliability.clamp(1e-6, 1.0)
        return (
            trust_logits,
            node_logits,
            preliminary_edge_logits,
            malicious_logits,
            utility_logits,
            reliability,
            node_keep,
            edge_reliability,
            utility_score,
            consistency_score,
            reputation_out["attack_prior"],
            node_attack_posterior,
            preliminary_edge_prob,
            reputation_out["bounded_evidence"],
            reputation_out["evidence_weight"],
        )

    def _compute_allocation(self, utility_scores: torch.Tensor) -> torch.Tensor:
        utility_scores = utility_scores.clamp(1e-6, 1.0)
        sharpness = float(max(1e-6, getattr(self.cfg, "allocation_sharpness", 1.0)))
        allocation = utility_scores.pow(sharpness)
        floor = float(getattr(self.cfg, "allocation_floor", 0.0))
        if floor <= 0.0:
            floor = float(getattr(self.cfg, "trust_gate_floor", 0.0))
        floor = float(max(0.0, min(1.0, floor)))
        if floor > 0.0:
            allocation = floor + (1.0 - floor) * allocation
        return allocation.clamp(1e-6, 1.0)

    def _apply_hard_topk(self, allocation_scores: torch.Tensor, recv_mask: torch.Tensor) -> torch.Tensor:
        if float(self.trust_strength) <= 0.0:
            return allocation_scores
        topk = int(getattr(self.cfg, "trust_topk_k", 0))
        if topk <= 0:
            return allocation_scores
        scores = allocation_scores.squeeze(-1)
        valid = recv_mask.squeeze(-1) > 1e-6
        if not bool(valid.any()):
            return allocation_scores
        masked = scores.masked_fill(~valid, -1e9)
        k = min(topk, masked.size(-1))
        if k <= 0:
            return allocation_scores
        _, indices = torch.topk(masked, k=k, dim=-1)
        hard_mask = torch.zeros_like(scores)
        hard_mask.scatter_(dim=-1, index=indices, value=1.0)
        hard_mask = hard_mask * valid.float()
        return hard_mask.unsqueeze(-1)

    def _apply_gate_threshold(self, gate_scores: torch.Tensor) -> torch.Tensor:
        threshold = float(max(0.0, min(0.999, getattr(self.cfg, "trust_gate_threshold", 0.0))))
        if threshold <= 0.0:
            return gate_scores.clamp(0.0, 1.0)
        denom = max(1e-6, 1.0 - threshold)
        return ((gate_scores - threshold) / denom).clamp(0.0, 1.0)

    def _blend_allocation(
        self,
        raw_allocation: torch.Tensor,
        recv_mask: torch.Tensor,
        gate_scores: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.cfg.enable_trust:
            allocation = torch.ones_like(recv_mask)
            return allocation, recv_mask

        if gate_scores is None:
            gate_scores = recv_mask
        gate_scores = self._apply_gate_threshold(gate_scores) * recv_mask

        if bool(getattr(self.cfg, "trust_hard_topk", False)):
            hard_mask = self._apply_hard_topk(raw_allocation * gate_scores, gate_scores)
            trust_branch = gate_scores * hard_mask
            allocation = (1.0 - float(self.trust_strength)) * recv_mask + float(self.trust_strength) * trust_branch
            aggregate_mask = recv_mask * allocation
            return allocation.clamp(0.0, 1.0), aggregate_mask.clamp(0.0, 1.0)

        trust_branch = gate_scores * raw_allocation
        allocation = (1.0 - float(self.trust_strength)) * recv_mask + float(self.trust_strength) * trust_branch
        allocation = allocation * recv_mask
        return allocation.clamp(0.0, 1.0), allocation.clamp(0.0, 1.0)

    def _trust_loss(
        self,
        trust_logits: torch.Tensor,
        node_logits: torch.Tensor | None,
        preliminary_edge_logits: torch.Tensor | None,
        malicious_logits: torch.Tensor,
        utility_logits: torch.Tensor | None,
        neighbor_next_actions: torch.Tensor | None,
        neighbor_mask: torch.Tensor | None = None,
        edge_targets: torch.Tensor | None = None,
        node_targets: torch.Tensor | None = None,
        utility_targets: torch.Tensor | None = None,
        consistency_scores: torch.Tensor | None = None,
        node_supervision_mask: torch.Tensor | None = None,
        edge_supervision_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        loss = self._zero_scalar(trust_logits)

        action_weight = float(max(0.0, getattr(self.cfg, "trust_action_loss_weight", 1.0)))
        if neighbor_next_actions is not None and action_weight > 0.0:
            has_label = neighbor_next_actions.sum(dim=-1, keepdim=True) > 1e-6
            valid = has_label
            if neighbor_mask is not None:
                valid = valid & (neighbor_mask > 0.5)
            if bool(valid.any()):
                log_probs = F.log_softmax(trust_logits, dim=-1)
                ce = -(neighbor_next_actions * log_probs).sum(dim=-1, keepdim=True)
                denom = max(float(torch.log(torch.tensor(max(int(trust_logits.size(-1)), 2), device=trust_logits.device))), 1.0)
                ce = ce / denom
                loss = loss + action_weight * (ce * valid.float()).sum() / valid.float().sum().clamp_min(1.0)

        sender_reputation_active = self.temporal_sender_reputation.mode != "off"
        if (
            sender_reputation_active
            and node_logits is not None
            and node_targets is not None
        ):
            node_mask = torch.ones_like(node_logits, dtype=torch.bool)
            supervision_mask = node_supervision_mask if node_supervision_mask is not None else neighbor_mask
            if supervision_mask is not None:
                node_mask = node_mask & (supervision_mask > 0.5)
            node_target = node_targets.clamp(0.0, 1.0)
            node_mask_float = node_mask.float()
            pos = (node_target * node_mask_float).sum().clamp_min(1.0)
            neg = ((1.0 - node_target) * node_mask_float).sum().clamp_min(1.0)
            pos_weight = (neg / pos).detach()
            node_bce = F.binary_cross_entropy_with_logits(
                node_logits,
                node_target,
                reduction="none",
                pos_weight=pos_weight,
            )
            node_weight = float(getattr(self.cfg, "trust_node_weight", 1.0))
            loss = loss + node_weight * (
                node_bce * node_mask_float
            ).sum() / node_mask_float.sum().clamp_min(1.0)

        if edge_targets is None:
            if utility_logits is not None and utility_targets is not None:
                w = float(max(0.0, getattr(self.cfg, "trust_counterfactual_weight", 1.0)))
                if w <= 0.0:
                    return loss
                util_mask = torch.ones_like(utility_logits, dtype=torch.bool)
                if neighbor_mask is not None:
                    util_mask = util_mask & (neighbor_mask > 0.5)
                if bool(util_mask.any()):
                    util_target = utility_targets.clamp(0.0, 1.0)
                    bce = F.binary_cross_entropy_with_logits(utility_logits, util_target, reduction="none")
                    loss = loss + w * (bce * util_mask.float()).sum() / util_mask.float().sum().clamp_min(1.0)
                    if bool((util_target[util_mask] > 0.5).any()) and bool((util_target[util_mask] <= 0.5).any()):
                        util_prob = torch.sigmoid(utility_logits)
                        pos_mean = util_prob[(util_target > 0.5) & util_mask].mean()
                        neg_mean = util_prob[(util_target <= 0.5) & util_mask].mean()
                        margin = float(max(0.0, getattr(self.cfg, "trust_counterfactual_margin", 0.02)))
                        loss = loss + w * F.relu(margin - (pos_mean - neg_mean))
            return loss

        mal_mask = torch.ones_like(malicious_logits, dtype=torch.bool)
        supervision_mask = edge_supervision_mask if edge_supervision_mask is not None else neighbor_mask
        if supervision_mask is not None:
            mal_mask = mal_mask & (supervision_mask > 0.5)

        target = edge_targets.clamp(0.0, 1.0)
        mal_mask_float = mal_mask.float()
        pos = (target * mal_mask_float).sum().clamp_min(1.0)
        neg = ((1.0 - target) * mal_mask_float).sum().clamp_min(1.0)
        pos_weight = (neg / pos).detach()
        bce = F.binary_cross_entropy_with_logits(
            malicious_logits,
            target,
            reduction="none",
            pos_weight=pos_weight,
        )
        weight = float(getattr(self.cfg, "trust_malicious_weight", 1.0))
        loss = loss + weight * (
            bce * mal_mask_float
        ).sum() / mal_mask_float.sum().clamp_min(1.0)

        preliminary_weight = float(
            max(0.0, getattr(self.cfg, "trust_preliminary_edge_weight", 0.0))
        )
        if preliminary_edge_logits is not None and preliminary_weight > 0.0:
            preliminary_bce = F.binary_cross_entropy_with_logits(
                preliminary_edge_logits,
                target,
                reduction="none",
                pos_weight=pos_weight,
            )
            loss = loss + preliminary_weight * (
                preliminary_bce * mal_mask_float
            ).sum() / mal_mask_float.sum().clamp_min(1.0)

        mal_bool = (target > 0.5) & mal_mask
        clean_bool = (~(target > 0.5)) & mal_mask
        malicious_prob = torch.sigmoid(malicious_logits)
        mal_mean = self._masked_mean(malicious_prob, mal_bool)
        clean_mean = self._masked_mean(malicious_prob, clean_bool)
        margin = float(max(0.0, getattr(self.cfg, "trust_margin", 0.1)))
        margin_weight = float(max(0.0, getattr(self.cfg, "trust_margin_weight", 0.5)))
        has_both_classes = (
            (mal_bool.float().sum() > 0) & (clean_bool.float().sum() > 0)
        ).to(malicious_prob.dtype)
        loss = loss + margin_weight * has_both_classes * F.relu(
            margin - (mal_mean - clean_mean)
        )

        consistency_weight = float(max(0.0, getattr(self.cfg, "trust_consistency_weight", 0.0)))
        if consistency_scores is not None and consistency_weight > 0.0:
            consistency_target = (1.0 - target).clamp(0.0, 1.0)
            mse = F.mse_loss(consistency_scores, consistency_target, reduction="none")
            loss = loss + consistency_weight * (
                mse * mal_mask_float
            ).sum() / mal_mask_float.sum().clamp_min(1.0)
            clean_consistency = self._masked_mean(consistency_scores, clean_bool)
            mal_consistency = self._masked_mean(consistency_scores, mal_bool)
            margin = float(max(0.0, getattr(self.cfg, "trust_consistency_margin", 0.05)))
            loss = loss + consistency_weight * has_both_classes * F.relu(
                margin - (clean_consistency - mal_consistency)
            )

        if utility_logits is not None and utility_targets is not None:
            w = float(max(0.0, getattr(self.cfg, "trust_counterfactual_weight", 1.0)))
            if w <= 0.0:
                return loss
            util_mask = mal_mask if neighbor_mask is None else (neighbor_mask > 0.5)
            util_target = utility_targets.clamp(0.0, 1.0)
            if bool(util_mask.any()):
                bce = F.binary_cross_entropy_with_logits(utility_logits, util_target, reduction="none")
                loss = loss + w * (bce * util_mask.float()).sum() / util_mask.float().sum().clamp_min(1.0)
                if bool((util_target[util_mask] > 0.5).any()) and bool((util_target[util_mask] <= 0.5).any()):
                    util_prob = torch.sigmoid(utility_logits)
                    pos_mean = util_prob[(util_target > 0.5) & util_mask].mean()
                    neg_mean = util_prob[(util_target <= 0.5) & util_mask].mean()
                    margin = float(max(0.0, getattr(self.cfg, "trust_counterfactual_margin", 0.02)))
                    loss = loss + w * F.relu(margin - (pos_mean - neg_mean))
        return loss

    def _compute_counterfactual_utility(
        self,
        self_feat: torch.Tensor,
        recv_messages: torch.Tensor,
        base_trust_mask: torch.Tensor,
        base_comm_mask: torch.Tensor,
        recv_mask: torch.Tensor,
        recv_feat: torch.Tensor,
        avail_actions: torch.Tensor | None,
    ) -> torch.Tensor:
        if recv_messages.size(1) == 0:
            return torch.zeros(self_feat.size(0), 0, 1, device=self_feat.device, dtype=self_feat.dtype)
        base_msg = recv_messages
        base_feat = recv_feat
        base_comm = self.vib_gat.aggregate_messages(
            self_feat,
            base_msg,
            base_trust_mask,
            base_comm_mask,
            recv_features=base_feat,
            valid_mask=base_trust_mask,
        )
        base_policy_input = self.residual(self_feat, base_comm, self.comm_enabled, self.comm_strength)
        base_logits = self._policy_logits(base_policy_input, avail_actions)
        base_logp = torch.log_softmax(base_logits, dim=-1)
        base_prob = torch.softmax(base_logits, dim=-1)

        B, K, D = base_msg.shape
        eye = torch.eye(K, device=base_msg.device, dtype=base_msg.dtype).view(1, K, K, 1)
        msg_batch = base_msg.unsqueeze(1).expand(B, K, K, D).clone()
        msg_batch = msg_batch * (1.0 - eye)
        trust_batch = base_trust_mask.unsqueeze(1).expand(B, K, K, 1).clone()
        trust_batch = trust_batch * (1.0 - eye)
        comm_batch = base_comm_mask.unsqueeze(1).expand(B, K, K, 1).clone()
        comm_batch = comm_batch * (1.0 - eye)
        if bool(self.cfg.bypass_vib):
            feat_batch = msg_batch.reshape(B * K, K, D)
        else:
            feat_batch = self.vib_gat.decode_messages(msg_batch.reshape(B * K, K, D))
        self_batch = self_feat.unsqueeze(1).expand(B, K, self_feat.size(-1)).reshape(B * K, self_feat.size(-1))
        comm_flat = self.vib_gat.aggregate_messages(
            self_batch,
            msg_batch.reshape(B * K, K, D),
            trust_batch.reshape(B * K, K, 1),
            comm_batch.reshape(B * K, K, 1),
            recv_features=feat_batch,
            valid_mask=trust_batch.reshape(B * K, K, 1),
        )
        policy_flat = self.residual(self_batch, comm_flat, self.comm_enabled, self.comm_strength)
        logits_flat = self._policy_logits(policy_flat, None if avail_actions is None else avail_actions.unsqueeze(1).expand(B, K, -1).reshape(B * K, -1))
        logp_flat = torch.log_softmax(logits_flat, dim=-1)
        utility_scores = (base_prob.unsqueeze(1) * (base_logp.unsqueeze(1) - logp_flat.view(B, K, -1))).sum(dim=-1).abs()
        utility_scores = utility_scores * base_comm_mask.squeeze(-1)
        utility_scores = utility_scores / utility_scores.max(dim=1, keepdim=True).values.clamp_min(1e-6)
        utility_scores = utility_scores.unsqueeze(-1) * recv_mask
        utility_scores = utility_scores.clamp(0.0, 1.0)
        return utility_scores

    def online_attribution_step(
        self,
        received_messages: torch.Tensor,
        receiver_context: torch.Tensor,
        received_mask: torch.Tensor,
        node_attack_prior: torch.Tensor,
        summary_evidence: torch.Tensor,
        summary_confidence: torch.Tensor,
        predictor_hidden_state: torch.Tensor,
        predictor_last_message: torch.Tensor,
        predictor_history_available: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if (
            self.clean_message_predictor is None
            or self.online_spatiotemporal_attribution is None
        ):
            raise RuntimeError("Online spatiotemporal attribution is disabled")
        # Predictor parameters and temporal context stay frozen, while the
        # continuous residual remains differentiable with respect to the message.
        predictor_out = self.clean_message_predictor.adaptive_step(
            received_messages,
            receiver_context.detach(),
            received_mask.detach(),
            predictor_hidden_state.detach(),
            predictor_last_message.detach(),
            predictor_history_available.detach(),
            residual_threshold=float(self.cfg.online_residual_threshold),
            residual_temperature=float(self.cfg.online_residual_temperature),
        )
        attribution_out = self.online_spatiotemporal_attribution(
            node_attack_prior.detach(),
            predictor_out["soft_anomaly_evidence"],
            predictor_out["prediction_available_mask"],
            summary_evidence.detach(),
            summary_confidence.detach(),
        )
        return {
            **predictor_out,
            **attribution_out,
            "summary_evidence": summary_evidence.detach(),
            "summary_confidence": summary_confidence.detach(),
        }

    @staticmethod
    def source_conditioned_online_messages(
        received_messages: torch.Tensor,
        repaired_messages: torch.Tensor,
        node_attack_prob: torch.Tensor,
        edge_attack_prob: torch.Tensor,
        repair_confidence: torch.Tensor,
        sender_mask: torch.Tensor,
        received_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        node_prob = torch.nan_to_num(
            node_attack_prob.float(), nan=1.0
        ).clamp(0.0, 1.0)
        edge_prob = torch.nan_to_num(
            edge_attack_prob.float(), nan=1.0
        ).clamp(0.0, 1.0)
        sender = torch.nan_to_num(
            sender_mask.float(), nan=0.0
        ).clamp(0.0, 1.0)
        observed = torch.nan_to_num(
            received_mask.float(), nan=0.0
        ).clamp(0.0, 1.0) * sender
        confidence = torch.nan_to_num(
            repair_confidence.float(), nan=0.0
        ).clamp(0.0, 1.0)
        effective_edge_prob = (
            (1.0 - observed) + observed * edge_prob
        ).clamp(0.0, 1.0)
        clean_weight = (
            (1.0 - node_prob) * (1.0 - effective_edge_prob) * observed
        )
        recovery_weight = (
            (1.0 - node_prob)
            * effective_edge_prob
            * confidence
            * sender
        )
        availability = (clean_weight + recovery_weight).clamp(0.0, 1.0)
        message = (
            clean_weight * received_messages
            + recovery_weight * repaired_messages
        ) / availability.clamp_min(1e-6)
        message = torch.where(
            (availability > 1e-6).expand_as(message),
            message,
            torch.zeros_like(message),
        )
        return {
            "message": message,
            "availability": availability,
            "clean_weight": clean_weight,
            "recovery_weight": recovery_weight,
            "effective_edge_attack_prob": effective_edge_prob,
        }

    def _comm_forward(
        self,
        self_feat: torch.Tensor,
        neighbor_seq: torch.Tensor,
        neighbor_mask: torch.Tensor | None,
        channel_mask: torch.Tensor | None,
        channel_noise: torch.Tensor | None,
        neighbor_next_actions: torch.Tensor | None,
        neighbor_malicious: torch.Tensor | None,
        node_attack_prior: torch.Tensor | None,
        avail_actions: torch.Tensor | None,
        receiver_context: torch.Tensor | None = None,
        receiver_self_conf: torch.Tensor | None = None,
        *,
        online_summary_evidence: torch.Tensor | None = None,
        online_summary_confidence: torch.Tensor | None = None,
        online_predictor_hidden_state: torch.Tensor | None = None,
        online_predictor_last_message: torch.Tensor | None = None,
        online_predictor_history_available: torch.Tensor | None = None,
        deterministic: bool,
        training: bool,
        node_attack_direction: torch.Tensor | None = None,
        attack_relative_epsilon: torch.Tensor | None = None,
        collect_debug: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if (not self.comm_enabled) or (self.comm_strength <= 0.0):
            zero = self._zero_scalar(self_feat)
            bsz = self_feat.size(0)
            num_neighbors = neighbor_seq.size(1) if neighbor_seq.dim() >= 2 else 0
            edge_zeros = torch.zeros(bsz, num_neighbors, 1, device=self_feat.device, dtype=self_feat.dtype)
            reputation_prior = (
                node_attack_prior.clamp(1e-5, 1.0 - 1e-5)
                if node_attack_prior is not None
                else torch.full_like(edge_zeros, float(self.cfg.reputation_initial_attack_prob))
            )
            return {
                "comm_feat": torch.zeros_like(self_feat),
                "fixed_route_received_comm_feat": torch.zeros_like(self_feat),
                "recovery_content_attention_l1_per_receiver": torch.zeros(
                    bsz, 1, device=self_feat.device, dtype=self_feat.dtype
                ),
                "kl_loss": zero,
                "kl_raw": zero,
                "vib_consistency_loss": zero,
                "vib_consistency_raw": zero,
                "trust_loss": zero,
                "trust_score_mean": zero,
                "trust_score_p10": zero,
                "trust_score_p50": zero,
                "trust_score_p90": zero,
                "trust_gate_ratio": zero,
                "comm_valid_neighbors": zero,
                "comm_kept_neighbors": zero,
                "comm_malicious_ratio": zero,
                "trust_malicious_gap": zero,
                "malicious_score_mean": zero,
                "malicious_score_mal": zero,
                "malicious_score_clean": zero,
                "malicious_acc": zero,
                "malicious_precision": zero,
                "malicious_recall": zero,
                "malicious_f1": zero,
                "malicious_pred_pos_rate": zero,
                "malicious_target_pos_rate": zero,
                "node_attack_acc": zero,
                "node_attack_precision": zero,
                "node_attack_recall": zero,
                "node_attack_f1": zero,
                "node_reputation_prior_mean": reputation_prior.mean(),
                "node_reputation_posterior_mean": reputation_prior.mean(),
                "node_reputation_attacked_mean": zero,
                "node_reputation_clean_mean": zero,
                "node_reputation_gap": zero,
                "node_evidence_abs_mean": zero,
                "node_evidence_weight_mean": zero,
                "preliminary_edge_attack_mean": zero,
                "allocation_score_mean": zero,
                "allocation_score_mal": zero,
                "allocation_score_clean": zero,
                "allocation_malicious_gap": zero,
                "utility_score_mean": zero,
                "utility_score_mal": zero,
                "utility_score_clean": zero,
                "utility_malicious_gap": zero,
                "kept_malicious_ratio": zero,
                "dropped_malicious_ratio": zero,
                "malicious_keep_ratio": zero,
                "clean_keep_ratio": zero,
                "kept_utility_target_mean": zero,
                "dropped_utility_target_mean": zero,
                "useful_keep_ratio": zero,
                "useless_keep_ratio": zero,
                "consistency_score_mean": zero,
                "consistency_score_mal": zero,
                "consistency_score_clean": zero,
                "consistency_malicious_gap": zero,
                "node_attack_rate": zero,
                "edge_attack_rate": zero,
                "node_keep_mean": zero,
                "edge_keep_mean": zero,
                "attacked_node_keep_ratio": zero,
                "attacked_edge_keep_ratio": zero,
                "clean_message_keep_ratio": zero,
                "attacked_node_message_leakage_ratio": zero,
                "recoverable_link_keep_ratio": zero,
                "good_recovery_keep_ratio": zero,
                "bad_recovery_keep_ratio": zero,
                "quality_weighted_harmful_keep_ratio": zero,
                "routing_constraint_loss": zero,
                "useful_message_keep_ratio": zero,
                "harmful_message_leakage_ratio": zero,
                "useful_keep_violation": zero,
                "harmful_leak_violation": zero,
                "dynamic_k_mean": zero,
                "dynamic_budget_mean": zero,
                "topk_budget_loss": zero,
                "receiver_threshold_mean": zero,
                "receiver_clean_threshold_mean": zero,
                "receiver_recovery_threshold_mean": zero,
                "receiver_keep_rate": zero,
                "receiver_clean_keep_rate": zero,
                "receiver_recovery_keep_rate": zero,
                "receiver_threshold_candidate_count": zero,
                "receiver_threshold_under_topk_rate": zero,
                "receiver_topk_mask_agreement": zero,
                "receiver_topk_selected_count": zero,
                "receiver_topk_keep_rate": zero,
                "receiver_threshold_loss": zero,
                "receiver_gate_supervision_loss": zero,
                "message_recovery_loss": zero,
                "message_recovery_raw": zero,
                "corrupted_recovery_raw": zero,
                "recovery_normalized_gain": zero,
                "recovery_cosine_similarity": zero,
                "recovery_activation_precision": zero,
                "recovery_false_activation_ratio": zero,
                "recovery_confidence_mean": zero,
                "recovery_active_ratio": zero,
                "recovered_drop_ratio": zero,
                "attention_entropy": zero,
                "online_self_attention_mean": zero,
                "online_availability_mean": zero,
                "online_clean_message_availability": zero,
                "online_attacked_node_availability": zero,
                "online_recoverable_link_availability": zero,
                "online_recoverable_link_recovery_weight": zero,
                "online_edge_posterior_attacked_mean": zero,
                "online_edge_posterior_clean_mean": zero,
                "online_edge_posterior_gap": zero,
                "edge_reliability": edge_zeros,
                "edge_allocation": edge_zeros,
                "edge_utility": edge_zeros,
                "edge_consistency": edge_zeros,
                "edge_malicious_prob": edge_zeros,
                "edge_attack_mask": edge_zeros,
                "edge_drop_mask": edge_zeros,
                "edge_corrupt_mask": edge_zeros,
                "node_attack_mask": edge_zeros,
                "node_attack_prior": reputation_prior,
                "node_attack_posterior": reputation_prior,
                "preliminary_edge_attack_prob": edge_zeros,
                "repair_confidence": edge_zeros,
                "raw_quality_pred": edge_zeros,
                "repair_alpha": edge_zeros,
                "recovery_diagnostic_mask": edge_zeros,
                "recovery_per_edge_error": edge_zeros,
                "corrupted_recovery_per_edge_error": edge_zeros,
                "recovery_cosine_similarity_per_edge": edge_zeros,
                "edge_attention_weight": edge_zeros,
                "edge_final_contribution": edge_zeros,
                "edge_value_contribution": edge_zeros,
                "edge_sender_mask": edge_zeros,
                "edge_valid_mask": edge_zeros,
                "sampled_value_received_messages": torch.zeros(
                    bsz,
                    num_neighbors,
                    self.cfg.hidden_dim if self.cfg.bypass_vib else self.cfg.latent_dim,
                    device=self_feat.device,
                    dtype=self_feat.dtype,
                ),
            }

        neighbor_feat_clean = self._encode_neighbors(neighbor_seq)
        if neighbor_mask is None:
            neighbor_mask = torch.ones(
                neighbor_feat_clean.size(0),
                neighbor_feat_clean.size(1),
                1,
                device=neighbor_feat_clean.device,
                dtype=neighbor_feat_clean.dtype,
            )
        sender_mask = torch.nan_to_num(neighbor_mask.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        if channel_mask is None:
            recv_mask = sender_mask
        else:
            recv_mask = torch.nan_to_num(channel_mask.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
            recv_mask = recv_mask * sender_mask

        external_node_attack_mask = None
        if bool(getattr(self.cfg, "enable_node_attack", False)) and neighbor_malicious is not None:
            external_node_attack_mask = neighbor_malicious
        node_attack_out = self.node_attacker(
            neighbor_feat_clean,
            sender_mask,
            attack_mask=external_node_attack_mask,
            perturb_direction=node_attack_direction,
            relative_epsilon=attack_relative_epsilon,
            training=training,
        )
        neighbor_feat = node_attack_out["attacked_feat"]
        node_attack_mask = node_attack_out["attack_mask"] * sender_mask

        stale_neighbor_feat = self._encode_stale_neighbors(neighbor_seq)

        if bool(self.cfg.bypass_vib):
            sender_messages = neighbor_feat
            stale_messages = stale_neighbor_feat
            kl_loss = self._zero_scalar(self_feat)
            kl_raw = self._zero_scalar(self_feat)
            sender_uncertainty = torch.zeros(
                (*sender_messages.shape[:2], 1),
                device=sender_messages.device,
                dtype=sender_messages.dtype,
            )
        else:
            sender_messages, kl_loss, kl_raw, sender_uncertainty = self.vib_gat.encode_messages(
                neighbor_feat,
                sender_mask,
                deterministic=deterministic,
            )
            stale_messages = self.vib_gat.encode_mean_latent(stale_neighbor_feat)
        if training and not bool(self.cfg.bypass_vib):
            vib_consistency_loss, vib_consistency_raw = self._vib_consistency_loss(neighbor_seq, sender_mask)
        else:
            vib_consistency_loss = self._zero_scalar(self_feat)
            vib_consistency_raw = self._zero_scalar(self_feat)

        trust_context = receiver_context if receiver_context is not None else self_feat
        external_drop_mask = (sender_mask - recv_mask).clamp(0.0, 1.0)
        external_perturb_mask = torch.zeros_like(sender_mask)
        if channel_noise is not None:
            if channel_noise.size(-1) != sender_messages.size(-1):
                raise ValueError(
                    f"channel_noise dim {channel_noise.size(-1)} does not match message dim {sender_messages.size(-1)}. "
                    "For bypass_vib, set model.latent_dim to model.hidden_dim."
                )
            external_perturb_mask = (channel_noise.abs().sum(dim=-1, keepdim=True) > 1e-8).to(sender_mask.dtype)
            external_perturb_mask = external_perturb_mask * recv_mask

        edge_attack_out = self.edge_attacker(
            sender_messages,
            stale_messages,
            trust_context,
            sender_mask,
            node_attack_mask=node_attack_mask,
            drop_mask=external_drop_mask,
            perturb_mask=external_perturb_mask,
            perturb_delta=channel_noise,
            relative_epsilon=attack_relative_epsilon,
            training=training,
        )
        recv_messages = edge_attack_out["attacked_messages"]
        attacked_recv_mask = edge_attack_out["attacked_mask"]
        edge_attack_mask = edge_attack_out["attack_mask"] * sender_mask
        edge_drop_mask = edge_attack_out["drop_mask"] * sender_mask
        edge_corrupt_mask = torch.maximum(edge_attack_out["stale_mask"], edge_attack_out["perturb_mask"])
        combined_edge_targets = edge_corrupt_mask
        if (not bool(getattr(self.cfg, "enable_node_attack", False))) and neighbor_malicious is not None:
            combined_edge_targets = torch.maximum(combined_edge_targets, neighbor_malicious.clamp(0.0, 1.0))
        recv_messages = recv_messages * attacked_recv_mask
        attacked_received_messages = recv_messages
        if bool(self.cfg.bypass_vib):
            recv_feat = recv_messages
        else:
            recv_feat = self.vib_gat.decode_messages(recv_messages)
        attacked_received_feat = recv_feat

        online_out = None
        if bool(self.cfg.enable_online_spatiotemporal_attribution):
            required_online = {
                "node_attack_prior": node_attack_prior,
                "online_summary_evidence": online_summary_evidence,
                "online_summary_confidence": online_summary_confidence,
                "online_predictor_hidden_state": online_predictor_hidden_state,
                "online_predictor_last_message": online_predictor_last_message,
                "online_predictor_history_available": (
                    online_predictor_history_available
                ),
            }
            missing = [
                name for name, value in required_online.items() if value is None
            ]
            if missing:
                raise ValueError(
                    "Online attribution context is incomplete: "
                    + ", ".join(missing)
                )
            online_out = self.online_attribution_step(
                attacked_received_messages,
                trust_context,
                attacked_recv_mask,
                node_attack_prior,
                online_summary_evidence,
                online_summary_confidence,
                online_predictor_hidden_state,
                online_predictor_last_message,
                online_predictor_history_available,
            )

        (
            trust_logits,
            node_logits,
            preliminary_edge_logits,
            malicious_logits,
            utility_logits,
            reliability,
            node_keep,
            edge_keep,
            utility_score,
            consistency_score,
            reputation_prior,
            node_attack_posterior,
            preliminary_edge_prob,
            bounded_node_evidence,
            node_evidence_weight,
        ) = self._compute_utility(
            trust_context,
            recv_feat,
            sender_uncertainty,
            node_attack_prior,
            attacked_recv_mask,
        )
        final_edge_attack_prob = (
            torch.sigmoid(malicious_logits).clamp(0.0, 1.0)
            if self.cfg.enable_edge_trust
            else torch.zeros_like(malicious_logits)
        )
        online_node_attack_prob = None
        online_edge_attack_prob = None
        if online_out is not None:
            online_node_attack_prob = online_out["node_posterior"]
            online_edge_attack_prob = online_out["edge_posterior"]
        use_online_recovery = (
            online_out is not None
            and self.online_routing_mode in {"recovery_only", "joint"}
        )
        use_online_attention = (
            online_out is not None
            and self.online_routing_mode in {"attention_only", "joint"}
        )
        if online_out is not None and self.online_routing_mode == "joint":
            node_attack_posterior = online_out["node_posterior"]
            final_edge_attack_prob = online_out["edge_posterior"]
            node_keep = (1.0 - node_attack_posterior).clamp(0.0, 1.0)
            edge_keep = (1.0 - final_edge_attack_prob).clamp(0.0, 1.0)
            reliability = (node_keep * edge_keep).clamp(0.0, 1.0)
            malicious_prob = final_edge_attack_prob
            reputation_prior = node_attack_prior
        recovery_node_attack_prob = (
            online_node_attack_prob
            if use_online_recovery
            else node_attack_posterior
        )
        recovery_edge_attack_prob = (
            online_edge_attack_prob
            if use_online_recovery
            else final_edge_attack_prob
        )
        recovery_out = self.message_recovery(
            recv_messages,
            trust_context,
            recovery_node_attack_prob,
            recovery_edge_attack_prob,
            sender_mask,
            attacked_recv_mask,
            trust_strength=float(self.trust_strength),
            clean_messages=sender_messages,
            node_attack_targets=node_attack_mask,
            edge_attack_targets=edge_corrupt_mask,
            drop_targets=edge_drop_mask,
            training=training,
            collect_diagnostics=bool(training) or bool(collect_debug),
        )
        communication_mask = recovery_out["candidate_mask"]
        online_source_out = None
        if online_out is not None:
            online_source_out = self.source_conditioned_online_messages(
                recv_messages,
                recovery_out["repaired_messages"],
                online_node_attack_prob,
                online_edge_attack_prob,
                recovery_out["repair_confidence"],
                sender_mask,
                attacked_recv_mask,
            )
        if online_source_out is not None and self.online_routing_mode == "joint":
            recv_messages = online_source_out["message"]
            communication_mask = sender_mask
            reliability = online_source_out["availability"]
            node_keep = (1.0 - node_attack_posterior).clamp(0.0, 1.0)
            edge_keep = (
                1.0
                - online_source_out["effective_edge_attack_prob"]
            ).clamp(0.0, 1.0)
        elif online_source_out is not None and self.online_routing_mode == "recovery_only":
            recv_messages = online_source_out["message"]
            communication_mask = recovery_out["candidate_mask"]
            edge_keep = recovery_out["edge_usability"]
            reliability = (node_keep * edge_keep).clamp(1e-6, 1.0)
        elif bool(getattr(self.cfg, "enable_message_recovery", False)):
            recv_messages = recovery_out["candidate_messages"]
            edge_keep = recovery_out["edge_usability"]
            reliability = (node_keep * edge_keep).clamp(1e-6, 1.0)
        else:
            communication_mask = attacked_recv_mask
        recv_feat = (
            recv_messages
            if bool(self.cfg.bypass_vib)
            else self.vib_gat.decode_messages(recv_messages)
        )
        edge_gate_scores = (node_keep * edge_keep).clamp(1e-6, 1.0) * communication_mask

        topk_budget_loss = self._zero_scalar(self_feat)
        dynamic_k_mean = communication_mask.squeeze(-1).sum(dim=-1).mean()
        dynamic_budget_mean = torch.ones_like(dynamic_k_mean)
        receiver_threshold_mean = self._zero_scalar(self_feat)
        receiver_clean_threshold_mean = self._zero_scalar(self_feat)
        receiver_recovery_threshold_mean = self._zero_scalar(self_feat)
        receiver_keep_rate = self._zero_scalar(self_feat)
        receiver_clean_keep_rate = self._zero_scalar(self_feat)
        receiver_recovery_keep_rate = self._zero_scalar(self_feat)
        receiver_threshold_candidate_count = self._zero_scalar(self_feat)
        receiver_threshold_under_topk_rate = self._zero_scalar(self_feat)
        receiver_topk_mask_agreement = self._zero_scalar(self_feat)
        receiver_topk_selected_count = self._zero_scalar(self_feat)
        receiver_topk_keep_rate = self._zero_scalar(self_feat)
        receiver_threshold_loss = self._zero_scalar(self_feat)
        receiver_gate_supervision_loss = self._zero_scalar(self_feat)
        routing_constraint_loss = self._zero_scalar(self_feat)
        useful_message_keep_ratio = self._zero_scalar(self_feat)
        harmful_message_leakage_ratio = self._zero_scalar(self_feat)
        useful_keep_violation = self._zero_scalar(self_feat)
        harmful_leak_violation = self._zero_scalar(self_feat)
        if receiver_self_conf is None:
            receiver_self_conf = torch.ones(
                self_feat.size(0),
                1,
                device=self_feat.device,
                dtype=self_feat.dtype,
            )

        use_online_routing = use_online_attention
        use_receiver_threshold = (
            (not use_online_routing)
            and bool(self.cfg.enable_trust)
            and bool(getattr(self.cfg, "enable_receiver_threshold", False))
        )
        if use_online_routing:
            allocation_scores = online_source_out["availability"] * sender_mask
            aggregate_mask = sender_mask
            attn_trust_mask = allocation_scores.clamp_min(1e-6)
        elif use_receiver_threshold:
            threshold_out = self.receiver_threshold_router(
                receiver_self_conf.detach(),
                trust_context,
                node_keep.detach(),
                edge_keep.detach(),
                communication_mask,
                edge_issue=recovery_out["edge_issue"].detach(),
                repair_confidence=recovery_out["repair_confidence"].detach(),
            )
            trust_strength = float(self.trust_strength)
            threshold_topk_k = int(max(0, getattr(self.cfg, "receiver_threshold_topk_k", 0)))
            if threshold_topk_k > 0:
                threshold_gate = (
                    threshold_out["topk_st_gate"] if training else threshold_out["topk_hard_gate"]
                )
            else:
                threshold_gate = threshold_out["soft_gate"]
            gate_scores = (
                (1.0 - trust_strength) * communication_mask
                + trust_strength * threshold_gate
            ).clamp(0.0, 1.0)
            if bool(getattr(self.cfg, "enable_risk_constrained_routing", False)):
                routing_stats = self._risk_constrained_routing_stats(
                    gate_scores,
                    recovery_out["routing_useful_target"],
                    recovery_out["routing_harmful_target"],
                    sender_mask,
                    useful_keep_target=float(
                        getattr(self.cfg, "routing_useful_keep_target", 0.95)
                    ),
                    harmful_leak_budget=float(
                        getattr(self.cfg, "routing_harmful_leak_budget", 0.05)
                    ),
                )
                useful_message_keep_ratio = routing_stats[
                    "useful_message_keep_ratio"
                ]
                harmful_message_leakage_ratio = routing_stats[
                    "harmful_message_leakage_ratio"
                ]
                useful_keep_violation = routing_stats["useful_keep_violation"]
                harmful_leak_violation = routing_stats["harmful_leak_violation"]
                if training:
                    useful_weight = float(
                        max(0.0, getattr(self.cfg, "routing_useful_constraint_weight", 0.1))
                    )
                    harmful_weight = float(
                        max(0.0, getattr(self.cfg, "routing_harmful_constraint_weight", 0.1))
                    )
                    routing_constraint_loss = trust_strength * (
                        useful_weight * useful_keep_violation.pow(2)
                        + harmful_weight * harmful_leak_violation.pow(2)
                    )
            dynamic_k_mean = self._zero_scalar(self_feat)
            dynamic_budget_mean = self._zero_scalar(self_feat)
            receiver_threshold_mean = threshold_out["threshold"].mean()
            receiver_clean_threshold_mean = threshold_out["clean_threshold"].mean()
            receiver_recovery_threshold_mean = threshold_out["recovery_threshold"].mean()
            receiver_keep_rate = threshold_out["keep_rate_soft"].mean()
            receiver_clean_keep_rate = threshold_out["clean_keep_rate_soft"].mean()
            receiver_recovery_keep_rate = threshold_out["recovery_keep_rate_soft"].mean()
            receiver_threshold_candidate_count = threshold_out["threshold_candidate_count"]
            receiver_threshold_under_topk_rate = threshold_out["threshold_under_topk_rate"]
            receiver_topk_mask_agreement = threshold_out["topk_mask_agreement"]
            if threshold_topk_k > 0:
                receiver_topk_selected_count = threshold_out["topk_selected_count"]
                receiver_topk_keep_rate = threshold_out["topk_keep_rate"]
            keep_weight = float(max(0.0, getattr(self.cfg, "receiver_threshold_keep_weight", 0.0)))
            if training and keep_weight > 0.0:
                target = float(max(0.0, min(1.0, getattr(self.cfg, "receiver_threshold_target_keep_rate", 0.35))))
                target_tensor = torch.full_like(threshold_out["keep_rate_soft"], target)
                receiver_threshold_loss = (
                    keep_weight
                    * trust_strength
                    * F.relu(threshold_out["keep_rate_soft"] - target_tensor).pow(2).mean()
                )
            supervision_weight = float(
                max(0.0, getattr(self.cfg, "receiver_threshold_supervision_weight", 0.0))
            )
            if (
                training
                and supervision_weight > 0.0
                and not bool(getattr(self.cfg, "enable_risk_constrained_routing", False))
            ):
                gate_prob = threshold_out["soft_gate"].clamp(1e-5, 1.0 - 1e-5)
                gate_target = recovery_out["gate_target"].detach().clamp(0.0, 1.0)
                gate_bce = F.binary_cross_entropy(
                    gate_prob,
                    gate_target,
                    reduction="none",
                )
                receiver_gate_supervision_loss = (
                    supervision_weight
                    * trust_strength
                    * (gate_bce * sender_mask).sum()
                    / sender_mask.sum().clamp_min(1.0)
                )
            aggregate_mask = gate_scores
            reliability_blend = (
                (1.0 - trust_strength) * torch.ones_like(reliability)
                + trust_strength * reliability
            )
            attn_trust_mask = (reliability_blend * communication_mask).clamp(0.0, 1.0)
        elif bool(getattr(self.cfg, "enable_dynamic_topk", False)):
            allocation_source = utility_score if bool(getattr(self.cfg, "trust_decouple_allocation", False)) else reliability
            raw_allocation = self._compute_allocation(allocation_source)
            raw_allocation = raw_allocation * communication_mask
            topk_out = self.dynamic_topk_router(
                receiver_self_conf.detach(),
                trust_context,
                node_keep.detach(),
                edge_keep.detach(),
                communication_mask,
                training=training,
            )
            dynamic_mask = topk_out["soft_mask"] if training else topk_out["hard_mask"]
            dynamic_k_mean = topk_out["selected_hard_k"].mean()
            dynamic_budget_mean = topk_out["desired_k"].mean()
            budget_weight = float(max(0.0, getattr(self.cfg, "dynamic_topk_budget_weight", 0.0)))
            if training and budget_weight > 0.0:
                topk_budget_loss = budget_weight * F.mse_loss(
                    topk_out["desired_k"],
                    topk_out["selected_soft_k"].detach(),
                )
            gate_scores = edge_gate_scores * dynamic_mask
            trust_branch = raw_allocation * gate_scores
            allocation_scores = (
                (1.0 - float(self.trust_strength)) * communication_mask
                + float(self.trust_strength) * trust_branch
            ).clamp(0.0, 1.0)
            aggregate_mask = allocation_scores
            attn_trust_mask = allocation_scores * communication_mask + (1e-6 * (1.0 - communication_mask))
        else:
            allocation_source = utility_score if bool(getattr(self.cfg, "trust_decouple_allocation", False)) else reliability
            raw_allocation = self._compute_allocation(allocation_source)
            raw_allocation = raw_allocation * communication_mask
            allocation_scores, aggregate_mask = self._blend_allocation(raw_allocation, communication_mask, gate_scores=edge_gate_scores)
            attn_trust_mask = allocation_scores * communication_mask + (1e-6 * (1.0 - communication_mask))

        utility_targets = None
        cf_weight = float(max(0.0, getattr(self.cfg, "trust_counterfactual_weight", 1.0)))
        if training and cf_weight > 0.0 and (not use_receiver_threshold):
            with torch.no_grad():
                utility_targets = self._compute_counterfactual_utility(
                    trust_context,
                    recv_messages,
                    attacked_recv_mask,
                    aggregate_mask,
                    attacked_recv_mask,
                    recv_feat,
                    avail_actions,
                )

        self_token_logit = None
        if use_online_routing and self.online_self_logit_head is not None:
            self_token_logit = self.online_self_logit_head(trust_context)
        comm_feat, attention_debug = self.vib_gat.aggregate_messages(
            trust_context,
            recv_messages,
            attn_trust_mask,
            aggregate_mask,
            recv_features=recv_feat,
            valid_mask=communication_mask,
            self_token_logit=self_token_logit,
            return_debug=True,
        )
        if use_online_routing and self_token_logit is None:
            has_usable_message = (
                allocation_scores.sum(dim=1)
                > float(self.cfg.online_min_total_availability)
            ).to(comm_feat.dtype)
            comm_feat = comm_feat * has_usable_message
        has_aggregate_neighbor = (
            aggregate_mask.sum(dim=1) > 1e-6
        ).to(comm_feat.dtype)
        comm_feat = self.comm_feat_norm(comm_feat)
        # LayerNorm has a learnable bias, so enforce the empty-neighborhood
        # invariant after normalization as well as inside the GAT.
        comm_feat = comm_feat * has_aggregate_neighbor
        comm_feat = self.comm_dropout(comm_feat)
        attention_entropy = attention_debug["attention_entropy_per_receiver"].mean()
        online_self_attention_mean = attention_debug[
            "self_attention_weight"
        ].mean()
        fixed_route_received_comm_feat = comm_feat
        recovery_content_attention_l1_per_receiver = torch.zeros(
            self_feat.size(0), 1, device=self_feat.device, dtype=self_feat.dtype
        )
        if collect_debug and bool(getattr(self.cfg, "enable_message_recovery", False)):
            fixed_route_received_comm_feat, received_attention_debug = (
                self.vib_gat.aggregate_messages(
                    trust_context,
                    attacked_received_messages,
                    attn_trust_mask,
                    aggregate_mask,
                    recv_features=attacked_received_feat,
                    valid_mask=communication_mask,
                    self_token_logit=self_token_logit,
                    return_debug=True,
                )
            )
            fixed_route_received_comm_feat = self.comm_feat_norm(
                fixed_route_received_comm_feat
            )
            fixed_route_received_comm_feat = fixed_route_received_comm_feat * has_aggregate_neighbor
            fixed_route_received_comm_feat = self.comm_dropout(fixed_route_received_comm_feat)
            recovery_content_attention_l1_per_receiver = (
                attention_debug["edge_attention_weight"]
                - received_attention_debug["edge_attention_weight"]
            ).abs().sum(dim=1)

        if not self.cfg.enable_kl:
            kl_loss = self._zero_scalar(self_feat)
        elif training:
            kl_loss = kl_loss * float(self.comm_strength)

        trust_loss = self._zero_scalar(self_feat)
        if training and self.cfg.enable_trust:
            if online_out is not None:
                trust_loss = recovery_out["recovery_loss"]
            else:
                trust_loss = self._trust_loss(
                    trust_logits,
                    node_logits,
                    preliminary_edge_logits,
                    malicious_logits,
                    utility_logits,
                    neighbor_next_actions,
                    neighbor_mask=attacked_recv_mask,
                    edge_targets=(
                        combined_edge_targets if self.cfg.enable_edge_trust else None
                    ),
                    node_targets=node_attack_mask,
                    utility_targets=utility_targets,
                    consistency_scores=consistency_score,
                    node_supervision_mask=attacked_recv_mask,
                    edge_supervision_mask=attacked_recv_mask,
                )
                brier_weight = (
                    float(max(0.0, getattr(self.cfg, "reputation_brier_weight", 0.0)))
                    if self.temporal_sender_reputation.mode != "off"
                    else 0.0
                )
                if brier_weight > 0.0:
                    valid = attacked_recv_mask
                    brier = (
                        (node_attack_posterior - node_attack_mask).pow(2) * valid
                    ).sum() / valid.sum().clamp_min(1.0)
                    trust_loss = trust_loss + brier_weight * brier
                trust_loss = (
                    trust_loss
                    + topk_budget_loss
                    + receiver_threshold_loss
                    + receiver_gate_supervision_loss
                    + routing_constraint_loss
                    + recovery_out["recovery_loss"]
                )

        zero = self._zero_scalar(self_feat)
        full_diagnostics = bool(collect_debug)
        core_diagnostics = bool(training) or full_diagnostics

        trust_score_mean = zero
        trust_score_p10 = zero
        trust_score_p50 = zero
        trust_score_p90 = zero
        comm_valid_neighbors = zero
        comm_kept_neighbors = zero
        trust_gate_ratio = zero
        comm_malicious_ratio = zero
        trust_malicious_gap = zero
        malicious_score_mean = zero
        malicious_score_mal = zero
        malicious_score_clean = zero
        malicious_acc = zero
        malicious_precision = zero
        malicious_recall = zero
        malicious_f1 = zero
        malicious_pred_pos_rate = zero
        malicious_target_pos_rate = zero
        node_attack_acc = zero
        node_attack_precision = zero
        node_attack_recall = zero
        node_attack_f1 = zero
        node_reputation_prior_mean = zero
        node_reputation_posterior_mean = zero
        node_reputation_attacked_mean = zero
        node_reputation_clean_mean = zero
        node_reputation_gap = zero
        node_evidence_abs_mean = zero
        node_evidence_weight_mean = zero
        preliminary_edge_attack_mean = zero
        allocation_score_mean = zero
        allocation_score_mal = zero
        allocation_score_clean = zero
        allocation_malicious_gap = zero
        utility_score_mean = zero
        utility_score_mal = zero
        utility_score_clean = zero
        utility_malicious_gap = zero
        kept_malicious_ratio = zero
        dropped_malicious_ratio = zero
        malicious_keep_ratio = zero
        clean_keep_ratio = zero
        kept_utility_target_mean = zero
        dropped_utility_target_mean = zero
        useful_keep_ratio = zero
        useless_keep_ratio = zero
        consistency_score_mean = zero
        consistency_score_mal = zero
        consistency_score_clean = zero
        consistency_malicious_gap = zero
        node_attack_rate = zero
        edge_attack_rate = zero
        node_keep_mean = zero
        edge_keep_mean = zero
        attacked_node_keep_ratio = zero
        attacked_edge_keep_ratio = zero
        clean_message_keep_ratio = zero
        attacked_node_message_leakage_ratio = zero
        recoverable_link_keep_ratio = zero
        good_recovery_keep_ratio = zero
        bad_recovery_keep_ratio = zero
        quality_weighted_harmful_keep_ratio = zero
        online_availability_mean = zero
        online_clean_message_availability = zero
        online_attacked_node_availability = zero
        online_recoverable_link_availability = zero
        online_recoverable_link_recovery_weight = zero
        online_edge_posterior_attacked_mean = zero
        online_edge_posterior_clean_mean = zero
        online_edge_posterior_gap = zero

        receiver_threshold_mean_metric = receiver_threshold_mean
        receiver_keep_rate_metric = receiver_keep_rate
        receiver_threshold_loss_metric = receiver_threshold_loss
        receiver_gate_supervision_loss_metric = receiver_gate_supervision_loss
        routing_constraint_loss_metric = routing_constraint_loss
        useful_message_keep_ratio_metric = useful_message_keep_ratio
        harmful_message_leakage_ratio_metric = harmful_message_leakage_ratio
        useful_keep_violation_metric = useful_keep_violation
        harmful_leak_violation_metric = harmful_leak_violation

        malicious_prob = (
            torch.sigmoid(malicious_logits).clamp(0.0, 1.0)
            if self.cfg.enable_edge_trust
            else torch.zeros_like(malicious_logits)
        )

        if core_diagnostics:
            candidate_valid_mask = (sender_mask > 0.5).squeeze(-1)
            attacked_valid_mask = (attacked_recv_mask > 0.5).squeeze(-1)
            aggregate_keep = aggregate_mask.squeeze(-1)
            sender_valid_mask = candidate_valid_mask
            node_attack_target = node_attack_mask.squeeze(-1).clamp(0.0, 1.0)
            link_attack_target = torch.maximum(
                edge_corrupt_mask, edge_drop_mask
            ).squeeze(-1).clamp(0.0, 1.0)

            trust_score_mean = self._masked_mean(
                reliability.squeeze(-1), attacked_valid_mask
            )
            comm_valid_neighbors = candidate_valid_mask.float().sum(dim=-1).mean()
            comm_kept_neighbors = aggregate_keep.sum(dim=-1).mean()
            trust_gate_ratio = (
                comm_kept_neighbors / comm_valid_neighbors.clamp_min(1.0)
            )
            node_attack_rate = node_attack_mask.mean()
            edge_attack_rate = edge_attack_mask.mean()
            comm_malicious_ratio = self._masked_mean(
                combined_edge_targets.squeeze(-1), attacked_valid_mask
            )
            node_keep_mean = self._masked_mean(
                node_keep.squeeze(-1), attacked_valid_mask
            )
            edge_keep_mean = self._masked_mean(
                edge_keep.squeeze(-1), attacked_valid_mask
            )

            node_cls_metrics = self._binary_classification_stats(
                1.0 - node_keep,
                node_attack_mask,
                attacked_valid_mask,
            )
            node_attack_f1 = node_cls_metrics["malicious_f1"]
            cls_metrics = self._binary_classification_stats(
                malicious_prob,
                combined_edge_targets,
                attacked_valid_mask,
            )
            malicious_f1 = cls_metrics["malicious_f1"]

            keep_metrics = self._retention_diagnostics(
                aggregate_mask,
                attacked_valid_mask,
                malicious_targets=torch.maximum(
                    node_attack_mask, combined_edge_targets
                ),
            )
            malicious_keep_ratio = keep_metrics["malicious_keep_ratio"]
            clean_keep_ratio = keep_metrics["clean_keep_ratio"]

            clean_message_mask = (
                (node_attack_target <= 0.5)
                & (link_attack_target <= 0.5)
                & sender_valid_mask
            )
            clean_message_keep_ratio = self._masked_mean(
                aggregate_keep, clean_message_mask
            )
            attacked_node_message_mask = (
                (node_attack_target > 0.5) & sender_valid_mask
            )
            attacked_node_message_leakage_ratio = self._masked_mean(
                aggregate_keep, attacked_node_message_mask
            )
            recoverable_link_mask = (
                (node_attack_target <= 0.5)
                & (link_attack_target > 0.5)
                & sender_valid_mask
            )
            recoverable_link_keep_ratio = self._masked_mean(
                aggregate_keep, recoverable_link_mask
            )

        if full_diagnostics:
            malicious_acc = cls_metrics["malicious_acc"]
            malicious_precision = cls_metrics["malicious_precision"]
            malicious_recall = cls_metrics["malicious_recall"]
            malicious_pred_pos_rate = cls_metrics["malicious_pred_pos_rate"]
            malicious_target_pos_rate = cls_metrics["malicious_target_pos_rate"]
            node_attack_acc = node_cls_metrics["malicious_acc"]
            node_attack_precision = node_cls_metrics["malicious_precision"]
            node_attack_recall = node_cls_metrics["malicious_recall"]

            received_denom = attacked_recv_mask.sum().clamp_min(1.0)
            node_evidence_abs_mean = (
                bounded_node_evidence.abs() * attacked_recv_mask
            ).sum() / received_denom
            node_evidence_weight_mean = (
                node_evidence_weight * attacked_recv_mask
            ).sum() / received_denom
            preliminary_edge_attack_mean = (
                preliminary_edge_prob * attacked_recv_mask
            ).sum() / received_denom
            node_reputation_prior_mean = self._masked_mean(
                reputation_prior.squeeze(-1), attacked_valid_mask
            )
            node_reputation_posterior_mean = self._masked_mean(
                node_attack_posterior.squeeze(-1), attacked_valid_mask
            )

            attacked_sender_mask = (
                (node_attack_target > 0.5) & attacked_valid_mask
            )
            clean_sender_mask = (
                (node_attack_target <= 0.5) & attacked_valid_mask
            )
            node_reputation_attacked_mean = self._masked_mean(
                node_attack_posterior.squeeze(-1), attacked_sender_mask
            )
            node_reputation_clean_mean = self._masked_mean(
                node_attack_posterior.squeeze(-1), clean_sender_mask
            )
            has_both_sender_classes = (
                (attacked_sender_mask.float().sum() > 0)
                & (clean_sender_mask.float().sum() > 0)
            ).to(node_reputation_attacked_mean.dtype)
            node_reputation_gap = (
                node_reputation_attacked_mean - node_reputation_clean_mean
            ) * has_both_sender_classes

            keep_metrics = self._retention_diagnostics(
                aggregate_mask,
                attacked_valid_mask,
                malicious_targets=torch.maximum(
                    node_attack_mask, combined_edge_targets
                ),
                utility_targets=utility_targets,
            )
            kept_malicious_ratio = keep_metrics["kept_malicious_ratio"]
            dropped_malicious_ratio = keep_metrics["dropped_malicious_ratio"]
            kept_utility_target_mean = keep_metrics[
                "kept_utility_target_mean"
            ]
            dropped_utility_target_mean = keep_metrics[
                "dropped_utility_target_mean"
            ]
            useful_keep_ratio = keep_metrics["useful_keep_ratio"]
            useless_keep_ratio = keep_metrics["useless_keep_ratio"]

            malicious_mask = (
                (combined_edge_targets.squeeze(-1) > 0.5)
                & attacked_valid_mask
            )
            clean_mask = (
                (combined_edge_targets.squeeze(-1) <= 0.5)
                & attacked_valid_mask
            )
            malicious_score_mal = self._masked_mean(
                malicious_prob.squeeze(-1), malicious_mask
            )
            malicious_score_clean = self._masked_mean(
                malicious_prob.squeeze(-1), clean_mask
            )
            malicious_score_mean = self._masked_mean(
                malicious_prob.squeeze(-1), attacked_valid_mask
            )
            has_both_edge_classes = (
                (malicious_mask.float().sum() > 0)
                & (clean_mask.float().sum() > 0)
            ).to(malicious_score_mal.dtype)
            trust_malicious_gap = (
                malicious_score_mal - malicious_score_clean
            ) * has_both_edge_classes

            attacked_node_keep_ratio = self._masked_mean(
                node_keep.squeeze(-1), attacked_sender_mask
            )
            attacked_edge_mask = (
                (edge_corrupt_mask.squeeze(-1) > 0.5)
                & attacked_valid_mask
            )
            attacked_edge_keep_ratio = self._masked_mean(
                aggregate_keep, attacked_edge_mask
            )

            recovery_quality = recovery_out[
                "recovery_quality_target"
            ].squeeze(-1)
            recovery_diagnostic_mask = (
                recovery_out["recovery_diagnostic_mask"].squeeze(-1) > 0.5
            )
            quality_threshold = float(
                max(
                    0.0,
                    min(
                        1.0,
                        getattr(
                            self.cfg,
                            "message_recovery_good_quality_threshold",
                            0.8,
                        ),
                    ),
                )
            )
            good_recovery_mask = (
                recovery_diagnostic_mask
                & (recovery_quality >= quality_threshold)
                & sender_valid_mask
            )
            bad_recovery_mask = (
                recovery_diagnostic_mask
                & (recovery_quality < quality_threshold)
                & sender_valid_mask
            )
            good_recovery_keep_ratio = self._masked_mean(
                aggregate_keep, good_recovery_mask
            )
            bad_recovery_keep_ratio = self._masked_mean(
                aggregate_keep, bad_recovery_mask
            )

            valid_float = sender_valid_mask.to(aggregate_keep.dtype)
            node_harm = node_attack_target * valid_float
            link_harm = (
                (1.0 - node_attack_target)
                * link_attack_target
                * (1.0 - recovery_quality)
                * valid_float
            )
            harmful_weight = (node_harm + link_harm).clamp(0.0, 1.0)
            quality_weighted_harmful_keep_ratio = (
                aggregate_keep * harmful_weight
            ).sum() / harmful_weight.sum().clamp_min(1e-6)

            if online_source_out is not None:
                online_availability = online_source_out[
                    "availability"
                ].squeeze(-1)
                online_recovery_weight = online_source_out[
                    "recovery_weight"
                ].squeeze(-1)
                online_edge_posterior = final_edge_attack_prob.squeeze(-1)
                online_availability_mean = self._masked_mean(
                    online_availability, sender_valid_mask
                )
                online_clean_message_availability = self._masked_mean(
                    online_availability, clean_message_mask
                )
                online_attacked_node_availability = self._masked_mean(
                    online_availability, attacked_node_message_mask
                )
                online_recoverable_link_availability = self._masked_mean(
                    online_availability, recoverable_link_mask
                )
                online_recoverable_link_recovery_weight = self._masked_mean(
                    online_recovery_weight, recoverable_link_mask
                )
                online_edge_posterior_attacked_mean = self._masked_mean(
                    online_edge_posterior, recoverable_link_mask
                )
                clean_link_mask = (
                    (node_attack_target <= 0.5)
                    & (link_attack_target <= 0.5)
                    & sender_valid_mask
                )
                online_edge_posterior_clean_mean = self._masked_mean(
                    online_edge_posterior, clean_link_mask
                )
                has_both_link_classes = (
                    (recoverable_link_mask.float().sum() > 0)
                    & (clean_link_mask.float().sum() > 0)
                ).to(online_edge_posterior_attacked_mean.dtype)
                online_edge_posterior_gap = (
                    online_edge_posterior_attacked_mean
                    - online_edge_posterior_clean_mean
                ) * has_both_link_classes


        effective_trust_strength = (
            float(self.trust_strength) if bool(self.cfg.enable_trust) else 0.0
        )
        effective_reliability = (
            (1.0 - effective_trust_strength) * torch.ones_like(reliability)
            + effective_trust_strength * reliability
        ) * communication_mask

        output = {
            "comm_feat": comm_feat,
            "fixed_route_received_comm_feat": fixed_route_received_comm_feat,
            "recovery_content_attention_l1_per_receiver": (
                recovery_content_attention_l1_per_receiver
            ),
            "kl_loss": kl_loss,
            "kl_raw": kl_raw,
            "vib_consistency_loss": vib_consistency_loss,
            "vib_consistency_raw": vib_consistency_raw,
            "trust_loss": trust_loss,
            "trust_score_mean": trust_score_mean,
            "trust_score_p10": trust_score_p10,
            "trust_score_p50": trust_score_p50,
            "trust_score_p90": trust_score_p90,
            "trust_gate_ratio": trust_gate_ratio,
            "comm_valid_neighbors": comm_valid_neighbors,
            "comm_kept_neighbors": comm_kept_neighbors,
            "comm_malicious_ratio": comm_malicious_ratio,
            "trust_malicious_gap": trust_malicious_gap,
            "malicious_score_mean": malicious_score_mean,
            "malicious_score_mal": malicious_score_mal,
            "malicious_score_clean": malicious_score_clean,
            "malicious_acc": malicious_acc,
            "malicious_precision": malicious_precision,
            "malicious_recall": malicious_recall,
            "malicious_f1": malicious_f1,
            "malicious_pred_pos_rate": malicious_pred_pos_rate,
            "malicious_target_pos_rate": malicious_target_pos_rate,
            "node_attack_acc": node_attack_acc,
            "node_attack_precision": node_attack_precision,
            "node_attack_recall": node_attack_recall,
            "node_attack_f1": node_attack_f1,
            "node_reputation_prior_mean": node_reputation_prior_mean,
            "node_reputation_posterior_mean": node_reputation_posterior_mean,
            "node_reputation_attacked_mean": node_reputation_attacked_mean,
            "node_reputation_clean_mean": node_reputation_clean_mean,
            "node_reputation_gap": node_reputation_gap,
            "node_evidence_abs_mean": node_evidence_abs_mean,
            "node_evidence_weight_mean": node_evidence_weight_mean,
            "preliminary_edge_attack_mean": preliminary_edge_attack_mean,
            "allocation_score_mean": allocation_score_mean,
            "allocation_score_mal": allocation_score_mal,
            "allocation_score_clean": allocation_score_clean,
            "allocation_malicious_gap": allocation_malicious_gap,
            "utility_score_mean": utility_score_mean,
            "utility_score_mal": utility_score_mal,
            "utility_score_clean": utility_score_clean,
            "utility_malicious_gap": utility_malicious_gap,
            "kept_malicious_ratio": kept_malicious_ratio,
            "dropped_malicious_ratio": dropped_malicious_ratio,
            "malicious_keep_ratio": malicious_keep_ratio,
            "clean_keep_ratio": clean_keep_ratio,
            "kept_utility_target_mean": kept_utility_target_mean,
            "dropped_utility_target_mean": dropped_utility_target_mean,
            "useful_keep_ratio": useful_keep_ratio,
            "useless_keep_ratio": useless_keep_ratio,
            "consistency_score_mean": consistency_score_mean,
            "consistency_score_mal": consistency_score_mal,
            "consistency_score_clean": consistency_score_clean,
            "consistency_malicious_gap": consistency_malicious_gap,
            "node_attack_rate": node_attack_rate,
            "edge_attack_rate": edge_attack_rate,
            "node_keep_mean": node_keep_mean,
            "edge_keep_mean": edge_keep_mean,
            "attacked_node_keep_ratio": attacked_node_keep_ratio,
            "attacked_edge_keep_ratio": attacked_edge_keep_ratio,
            "clean_message_keep_ratio": clean_message_keep_ratio,
            "attacked_node_message_leakage_ratio": attacked_node_message_leakage_ratio,
            "recoverable_link_keep_ratio": recoverable_link_keep_ratio,
            "good_recovery_keep_ratio": good_recovery_keep_ratio,
            "bad_recovery_keep_ratio": bad_recovery_keep_ratio,
            "quality_weighted_harmful_keep_ratio": quality_weighted_harmful_keep_ratio,
            "online_availability_mean": online_availability_mean,
            "online_clean_message_availability": online_clean_message_availability,
            "online_attacked_node_availability": online_attacked_node_availability,
            "online_recoverable_link_availability": online_recoverable_link_availability,
            "online_recoverable_link_recovery_weight": online_recoverable_link_recovery_weight,
            "online_edge_posterior_attacked_mean": online_edge_posterior_attacked_mean,
            "online_edge_posterior_clean_mean": online_edge_posterior_clean_mean,
            "online_edge_posterior_gap": online_edge_posterior_gap,
            "routing_constraint_loss": routing_constraint_loss_metric,
            "useful_message_keep_ratio": useful_message_keep_ratio_metric,
            "harmful_message_leakage_ratio": harmful_message_leakage_ratio_metric,
            "useful_keep_violation": useful_keep_violation_metric,
            "harmful_leak_violation": harmful_leak_violation_metric,
            "dynamic_k_mean": dynamic_k_mean,
            "dynamic_budget_mean": dynamic_budget_mean,
            "topk_budget_loss": topk_budget_loss,
            "receiver_threshold_mean": receiver_threshold_mean_metric,
            "receiver_clean_threshold_mean": receiver_clean_threshold_mean,
            "receiver_recovery_threshold_mean": receiver_recovery_threshold_mean,
            "receiver_keep_rate": receiver_keep_rate_metric,
            "receiver_clean_keep_rate": receiver_clean_keep_rate,
            "receiver_recovery_keep_rate": receiver_recovery_keep_rate,
            "receiver_threshold_candidate_count": receiver_threshold_candidate_count,
            "receiver_threshold_under_topk_rate": receiver_threshold_under_topk_rate,
            "receiver_topk_mask_agreement": receiver_topk_mask_agreement,
            "receiver_topk_selected_count": receiver_topk_selected_count,
            "receiver_topk_keep_rate": receiver_topk_keep_rate,
            "receiver_threshold_loss": receiver_threshold_loss_metric,
            "receiver_gate_supervision_loss": receiver_gate_supervision_loss_metric,
            "message_recovery_loss": recovery_out["recovery_loss"],
            "message_recovery_raw": recovery_out["recovery_raw"],
            "corrupted_recovery_raw": recovery_out["corrupted_recovery_raw"],
            "recovery_normalized_gain": recovery_out["recovery_normalized_gain"],
            "recovery_cosine_similarity": recovery_out["recovery_cosine_similarity"],
            "recovery_activation_precision": recovery_out["recovery_activation_precision"],
            "recovery_false_activation_ratio": recovery_out["recovery_false_activation_ratio"],
            "recovery_confidence_mean": recovery_out["recovery_confidence_mean"],
            "recovery_active_ratio": recovery_out["recovery_active_ratio"],
            "recovered_drop_ratio": recovery_out["recovered_drop_ratio"],
            "attention_entropy": attention_entropy,
            "online_self_attention_mean": online_self_attention_mean,
            "edge_reliability": effective_reliability,
            "edge_allocation": aggregate_mask,
            "edge_utility": utility_score,
            "edge_consistency": consistency_score,
            "edge_malicious_prob": malicious_prob,
            "edge_attack_mask": edge_attack_mask,
            "edge_drop_mask": edge_drop_mask,
            "edge_corrupt_mask": edge_corrupt_mask,
            "node_attack_mask": node_attack_mask,
            "node_attack_prior": reputation_prior,
            "node_attack_posterior": node_attack_posterior,
            "preliminary_edge_attack_prob": preliminary_edge_prob,
            "online_edge_attack_posterior": (
                final_edge_attack_prob
                if online_out is not None
                else torch.zeros_like(final_edge_attack_prob)
            ),
            "online_local_evidence": (
                online_out["anomaly_evidence"]
                if online_out is not None
                else torch.zeros_like(final_edge_attack_prob)
            ),
            "online_local_evidence_available": (
                online_out["prediction_available_mask"]
                if online_out is not None
                else torch.zeros_like(final_edge_attack_prob)
            ),
            "online_summary_evidence": (
                online_out["summary_evidence"]
                if online_out is not None
                else torch.zeros_like(final_edge_attack_prob)
            ),
            "online_summary_confidence": (
                online_out["summary_confidence"]
                if online_out is not None
                else torch.zeros_like(final_edge_attack_prob)
            ),
            "online_safe_availability": (
                online_source_out["availability"]
                if online_source_out is not None
                else torch.zeros_like(final_edge_attack_prob)
            ),
            "online_clean_weight": (
                online_source_out["clean_weight"]
                if online_source_out is not None
                else torch.zeros_like(final_edge_attack_prob)
            ),
            "online_recovery_weight": (
                online_source_out["recovery_weight"]
                if online_source_out is not None
                else torch.zeros_like(final_edge_attack_prob)
            ),
            "repair_confidence": recovery_out["repair_confidence"],
            "raw_quality_pred": recovery_out["raw_quality_pred"],
            "repair_alpha": recovery_out["repair_alpha"],
            "recovery_diagnostic_mask": recovery_out["recovery_diagnostic_mask"],
            "recovery_per_edge_error": recovery_out["recovery_per_edge_error"],
            "corrupted_recovery_per_edge_error": recovery_out["corrupted_recovery_per_edge_error"],
            "recovery_cosine_similarity_per_edge": recovery_out["recovery_cosine_similarity_per_edge"],
            "edge_attention_weight": attention_debug["edge_attention_weight"],
            "edge_final_contribution": attention_debug["edge_final_contribution"],
            "edge_value_contribution": attention_debug["edge_value_contribution"],
            "edge_sender_mask": sender_mask,
            "edge_valid_mask": communication_mask,
            "sampled_value_received_messages": attacked_received_messages,
        }
        if online_out is not None:
            output.update(
                {
                    "online_predictor_hidden_state": online_out[
                        "final_hidden_state"
                    ],
                    "online_predictor_last_message": online_out[
                        "final_last_message"
                    ],
                    "online_predictor_history_available": online_out[
                        "final_history_available"
                    ],
                }
            )
        return output

    def _critic_forward(
        self,
        state: torch.Tensor,
        rnn_states_critic: torch.Tensor,
        masks: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.mappo_critic is not None:
            values, next_critic = self.mappo_critic(
                state,
                rnn_states_critic.unsqueeze(1),
                masks,
            )
            return values, next_critic.squeeze(1)
        critic_feat, next_critic = self.critic_encoder(state.unsqueeze(1), rnn_states_critic.unsqueeze(0), masks)
        critic_feat = self.critic_mlp(critic_feat)
        values = self.value_head(critic_feat)
        return values, next_critic.squeeze(0)

    def attack_action_logits(
        self,
        obs_seq: torch.Tensor,
        neighbor_seq: torch.Tensor,
        neighbor_mask: torch.Tensor | None,
        channel_mask: torch.Tensor | None,
        channel_noise: torch.Tensor | None,
        neighbor_next_actions: torch.Tensor | None,
        neighbor_malicious: torch.Tensor | None,
        node_attack_prior: torch.Tensor | None,
        rnn_states_actor: torch.Tensor,
        masks: torch.Tensor,
        avail_actions: torch.Tensor | None,
        *,
        node_attack_direction: torch.Tensor | None = None,
        attack_relative_epsilon: torch.Tensor | None = None,
        online_summary_evidence: torch.Tensor | None = None,
        online_summary_confidence: torch.Tensor | None = None,
        online_predictor_hidden_state: torch.Tensor | None = None,
        online_predictor_last_message: torch.Tensor | None = None,
        online_predictor_history_available: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return differentiable actor logits for evaluation-time attacks."""
        self_feat, _ = self.actor_encoder(
            obs_seq, rnn_states_actor.unsqueeze(0), masks
        )
        belief_out = self._compute_belief_prior(
            self_feat, rnn_states_actor, masks, training=False
        )
        receiver_context = (
            belief_out["receiver_context"]
            if bool(getattr(self.cfg, "enable_belief_router", False))
            else None
        )
        comm_out = self._comm_forward(
            self_feat,
            neighbor_seq,
            neighbor_mask,
            channel_mask,
            channel_noise,
            neighbor_next_actions,
            neighbor_malicious=neighbor_malicious,
            node_attack_prior=node_attack_prior,
            avail_actions=avail_actions,
            receiver_context=receiver_context,
            receiver_self_conf=belief_out["self_conf"],
            deterministic=True,
            online_summary_evidence=online_summary_evidence,
            online_summary_confidence=online_summary_confidence,
            online_predictor_hidden_state=online_predictor_hidden_state,
            online_predictor_last_message=online_predictor_last_message,
            online_predictor_history_available=(
                online_predictor_history_available
            ),
            training=False,
            collect_debug=False,
            node_attack_direction=node_attack_direction,
            attack_relative_epsilon=attack_relative_epsilon,
        )
        fused, _ = self._belief_route(
            self_feat,
            comm_out["comm_feat"],
            comm_out,
            belief_out,
        )
        return self._policy_logits(fused, avail_actions)

    def act(
        self,
        obs_seq: torch.Tensor,
        state: torch.Tensor,
        neighbor_seq: torch.Tensor,
        neighbor_mask: torch.Tensor | None,
        channel_mask: torch.Tensor | None,
        channel_noise: torch.Tensor | None,
        neighbor_next_actions: torch.Tensor | None,
        neighbor_malicious: torch.Tensor | None,
        node_attack_prior: torch.Tensor | None,
        rnn_states_actor: torch.Tensor,
        rnn_states_critic: torch.Tensor,
        masks: torch.Tensor,
        avail_actions: torch.Tensor | None,
        node_attack_direction: torch.Tensor | None = None,
        attack_relative_epsilon: torch.Tensor | None = None,
        deterministic: bool = False,
        online_summary_evidence: torch.Tensor | None = None,
        online_summary_confidence: torch.Tensor | None = None,
        online_predictor_hidden_state: torch.Tensor | None = None,
        online_predictor_last_message: torch.Tensor | None = None,
        online_predictor_history_available: torch.Tensor | None = None,
        return_debug: bool = False,
    ) -> Dict[str, torch.Tensor]:
        self_feat, next_actor = self.actor_encoder(obs_seq, rnn_states_actor.unsqueeze(0), masks)
        belief_out = self._compute_belief_prior(
            self_feat,
            rnn_states_actor,
            masks,
            training=False,
        )
        receiver_context = belief_out["receiver_context"] if bool(getattr(self.cfg, "enable_belief_router", False)) else None
        comm_out = self._comm_forward(
            self_feat,
            neighbor_seq,
            neighbor_mask,
            channel_mask,
            channel_noise,
            neighbor_next_actions,
            neighbor_malicious=neighbor_malicious,
            node_attack_prior=node_attack_prior,
            avail_actions=avail_actions,
            receiver_context=receiver_context,
            receiver_self_conf=belief_out["self_conf"],
            deterministic=bool(deterministic) or bool(self.cfg.vib_deterministic),
            online_summary_evidence=online_summary_evidence,
            online_summary_confidence=online_summary_confidence,
            online_predictor_hidden_state=online_predictor_hidden_state,
            online_predictor_last_message=online_predictor_last_message,
            online_predictor_history_available=online_predictor_history_available,
            training=False,
            collect_debug=return_debug,
            node_attack_direction=node_attack_direction,
            attack_relative_epsilon=attack_relative_epsilon,
        )

        fused, belief_debug = self._belief_route(self_feat, comm_out["comm_feat"], comm_out, belief_out)
        dist = self._policy_distribution(fused, avail_actions)
        logits = dist.logits
        sampled_value_indices = torch.full(
            (self_feat.size(0), 1),
            -1,
            device=self_feat.device,
            dtype=torch.long,
        )
        sampled_value_mask = torch.zeros_like(comm_out["edge_valid_mask"])
        sampled_value_has_valid = torch.zeros(
            self_feat.size(0), 1, device=self_feat.device, dtype=torch.bool
        )
        sampled_value_masked_logits = None
        if return_debug and bool(self.cfg.enable_sampled_message_value_debug):
            (
                sampled_value_indices,
                sampled_value_mask,
                sampled_value_has_valid,
            ) = sample_one_valid_edge(comm_out["edge_valid_mask"])
            if neighbor_mask is None:
                base_neighbor_mask = torch.ones_like(sampled_value_mask)
            else:
                base_neighbor_mask = neighbor_mask
            masked_neighbor_mask = base_neighbor_mask * (1.0 - sampled_value_mask)
            masked_comm_out = self._comm_forward(
                self_feat,
                neighbor_seq,
                masked_neighbor_mask,
                channel_mask,
                channel_noise,
                neighbor_next_actions,
                neighbor_malicious=neighbor_malicious,
                node_attack_prior=node_attack_prior,
                avail_actions=avail_actions,
                receiver_context=receiver_context,
                receiver_self_conf=belief_out["self_conf"],
                deterministic=bool(deterministic) or bool(self.cfg.vib_deterministic),
                online_summary_evidence=online_summary_evidence,
                online_summary_confidence=online_summary_confidence,
                online_predictor_hidden_state=online_predictor_hidden_state,
                online_predictor_last_message=online_predictor_last_message,
                online_predictor_history_available=online_predictor_history_available,
                training=False,
                collect_debug=False,
                node_attack_direction=node_attack_direction,
            )
            masked_fused, _ = self._belief_route(
                self_feat,
                masked_comm_out["comm_feat"],
                masked_comm_out,
                belief_out,
            )
            sampled_value_masked_logits = self._policy_logits(
                masked_fused, avail_actions
            )
        recovery_content_action_kl = torch.zeros(
            self_feat.size(0), 1, device=self_feat.device, dtype=self_feat.dtype
        )
        recovery_content_action_flip = torch.zeros_like(recovery_content_action_kl)
        recovery_content_comm_delta_norm = torch.zeros_like(recovery_content_action_kl)
        if return_debug:
            fixed_route_comm_feat = comm_out["fixed_route_received_comm_feat"]
            fixed_route_fused, _ = self._belief_route(
                self_feat, fixed_route_comm_feat, comm_out, belief_out
            )
            fixed_route_logits = self._policy_logits(
                fixed_route_fused, avail_actions
            )
            current_log_prob = F.log_softmax(logits, dim=-1)
            fixed_route_log_prob = F.log_softmax(fixed_route_logits, dim=-1)
            current_prob = current_log_prob.exp()
            recovery_content_action_kl = (
                current_prob * (current_log_prob - fixed_route_log_prob)
            ).sum(dim=-1, keepdim=True)
            recovery_content_action_flip = (
                logits.argmax(dim=-1) != fixed_route_logits.argmax(dim=-1)
            ).to(self_feat.dtype).unsqueeze(-1)
            recovery_content_comm_delta_norm = (
                comm_out["comm_feat"] - fixed_route_comm_feat
            ).norm(dim=-1, keepdim=True)
        if self.action_layer is not None:
            actions = dist.mode() if deterministic else dist.sample()
            log_probs = dist.log_probs(actions)
        else:
            if deterministic:
                actions = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                actions = dist.sample().unsqueeze(-1)
            log_probs = dist.log_prob(actions.squeeze(-1)).unsqueeze(-1)
        sampled_value_masked_log_probs = torch.zeros_like(log_probs)
        sampled_value_log_prob_delta = torch.zeros_like(log_probs)
        if sampled_value_masked_logits is not None:
            masked_dist = Categorical(logits=sampled_value_masked_logits)
            sampled_value_masked_log_probs = masked_dist.log_prob(
                actions.squeeze(-1)
            ).unsqueeze(-1)
            sampled_value_log_prob_delta = (
                log_probs - sampled_value_masked_log_probs
            ) * sampled_value_has_valid.to(log_probs.dtype)
        entropy = dist.entropy().unsqueeze(-1)
        values, next_critic = self._critic_forward(state, rnn_states_critic, masks)

        out = {
            "actions": actions,
            "log_probs": log_probs,
            "values": values,
            "entropy": entropy,
            "next_actor_state": next_actor.squeeze(0),
            "next_critic_state": next_critic,
            "kl_loss": comm_out["kl_loss"],
            "kl_raw": comm_out["kl_raw"],
            "belief_prior_loss": belief_debug["belief_prior_loss"],
            "node_attack_posterior": comm_out["node_attack_posterior"],
        }
        for key in (
            "online_edge_attack_posterior",
            "online_local_evidence",
            "online_local_evidence_available",
            "online_predictor_hidden_state",
            "online_predictor_last_message",
            "online_predictor_history_available",
        ):
            value = comm_out.get(key)
            if value is not None:
                out[key] = value
        if return_debug:
            out.update(comm_out)
            out.update(belief_debug)
            out.update({
                "recovery_content_action_kl": recovery_content_action_kl,
                "recovery_content_action_flip": recovery_content_action_flip,
                "recovery_content_comm_delta_norm": recovery_content_comm_delta_norm,
                "sampled_value_receiver_feature": self_feat,
                "sampled_value_edge_index": sampled_value_indices,
                "sampled_value_edge_mask": sampled_value_mask,
                "sampled_value_has_valid": sampled_value_has_valid,
                "sampled_value_base_log_prob": log_probs,
                "sampled_value_masked_log_prob": sampled_value_masked_log_probs,
                "sampled_value_log_prob_delta": sampled_value_log_prob_delta,
            })
        return out

    def evaluate_actions(
        self,
        obs_seq: torch.Tensor,
        state: torch.Tensor,
        neighbor_seq: torch.Tensor,
        neighbor_mask: torch.Tensor | None,
        channel_mask: torch.Tensor | None,
        channel_noise: torch.Tensor | None,
        neighbor_next_actions: torch.Tensor | None,
        neighbor_malicious: torch.Tensor | None,
        node_attack_prior: torch.Tensor | None,
        actions: torch.Tensor,
        rnn_states_actor: torch.Tensor,
        rnn_states_critic: torch.Tensor,
        masks: torch.Tensor,
        avail_actions: torch.Tensor | None,
        node_attack_direction: torch.Tensor | None = None,
        attack_relative_epsilon: torch.Tensor | None = None,
        online_summary_evidence: torch.Tensor | None = None,
        online_summary_confidence: torch.Tensor | None = None,
        online_predictor_hidden_state: torch.Tensor | None = None,
        online_predictor_last_message: torch.Tensor | None = None,
        online_predictor_history_available: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        self_feat, next_actor = self.actor_encoder(obs_seq, rnn_states_actor.unsqueeze(0), masks)
        belief_out = self._compute_belief_prior(
            self_feat,
            rnn_states_actor,
            masks,
            training=True,
        )
        receiver_context = belief_out["receiver_context"] if bool(getattr(self.cfg, "enable_belief_router", False)) else None
        comm_out = self._comm_forward(
            self_feat,
            neighbor_seq,
            neighbor_mask,
            channel_mask,
            channel_noise,
            neighbor_next_actions,
            neighbor_malicious,
            node_attack_prior,
            avail_actions=avail_actions,
            receiver_context=receiver_context,
            receiver_self_conf=belief_out["self_conf"],
            node_attack_direction=node_attack_direction,
            attack_relative_epsilon=attack_relative_epsilon,
            online_summary_evidence=online_summary_evidence,
            online_summary_confidence=online_summary_confidence,
            online_predictor_hidden_state=online_predictor_hidden_state,
            online_predictor_last_message=online_predictor_last_message,
            online_predictor_history_available=online_predictor_history_available,
            deterministic=bool(self.cfg.vib_deterministic),
            training=True,
        )

        fused, belief_debug = self._belief_route(self_feat, comm_out["comm_feat"], comm_out, belief_out)
        dist = self._policy_distribution(fused, avail_actions)
        if self.action_layer is not None:
            log_probs = dist.log_probs(actions)
        else:
            log_probs = dist.log_prob(actions.squeeze(-1)).unsqueeze(-1)
        entropy = dist.entropy().unsqueeze(-1)

        values, next_critic = self._critic_forward(state, rnn_states_critic, masks)

        if (not self.comm_enabled) or (self.comm_strength <= 0.0):
            residual_gate_mean = self._zero_scalar(self_feat)
            residual_gate_max = self._zero_scalar(self_feat)
            residual_comm_ratio = self._zero_scalar(self_feat)
        else:
            with torch.no_grad():
                strength = torch.as_tensor(float(self.comm_strength), device=self_feat.device, dtype=self_feat.dtype).clamp(0.0, 1.0)
                gate_input = torch.cat([self_feat, comm_out["comm_feat"]], dim=-1)
                gate = torch.sigmoid(self.residual.gate(gate_input)) * strength
                residual_gate_mean = gate.mean()
                residual_gate_max = gate.max()
                comm_contrib = (gate * comm_out["comm_feat"]).norm(dim=-1)
                self_norm = self_feat.norm(dim=-1).clamp_min(1e-6)
                residual_comm_ratio = (comm_contrib / self_norm).mean()

        out = {
            "log_probs": log_probs,
            "entropy": entropy,
            "values": values,
            "next_actor_state": next_actor.squeeze(0),
            "next_critic_state": next_critic,
            "comm_strength": torch.tensor(float(self.comm_strength), device=obs_seq.device, dtype=obs_seq.dtype),
            "trust_strength": torch.tensor(float(self.trust_strength), device=obs_seq.device, dtype=obs_seq.dtype),
            "comm_enabled": torch.tensor(float(self.comm_enabled), device=obs_seq.device, dtype=obs_seq.dtype),
            "residual_gate_mean": residual_gate_mean,
            "residual_gate_max": residual_gate_max,
            "residual_comm_ratio": residual_comm_ratio,
        }
        out.update(comm_out)
        out.update(belief_debug)
        return out

    def get_values(
        self,
        state: torch.Tensor,
        rnn_states_critic: torch.Tensor,
        masks: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._critic_forward(state, rnn_states_critic, masks)
