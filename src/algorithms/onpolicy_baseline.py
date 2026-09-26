from __future__ import annotations

import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import yaml


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _external_onpolicy_root() -> Path:
    return _repo_root() / "external" / "on-policy"


def _as_int(value: Any, *, name: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected int for '{name}', got: {value!r}") from exc


def _as_float(value: Any, *, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected float for '{name}', got: {value!r}") from exc


def _sender_reputation_mode(model_cfg: Dict[str, Any]) -> str:
    mode = str(model_cfg.get("sender_reputation_mode", "legacy")).strip().lower()
    valid_modes = {"legacy", "temporal", "instant", "off"}
    if mode not in valid_modes:
        raise ValueError(f"Expected model.sender_reputation_mode in {sorted(valid_modes)}, got {mode!r}")
    return mode


def _serialize_int_list(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        items = []
        for item in value:
            try:
                items.append(str(int(item)))
            except (TypeError, ValueError):
                continue
        return ",".join(items)
    return str(value)


def _flag_store_false(args: List[str], flag: str, desired: bool) -> None:
    """on-policy uses many `action='store_false', default=True` flags.

    If desired is False, we need to pass `--<flag>` to flip it to False.
    """
    if not desired:
        args.append(f"--{flag}")


def _flag_store_true(args: List[str], flag: str, desired: bool) -> None:
    if desired:
        args.append(f"--{flag}")


def _append_vita_belief_router_args(args: List[str], model_cfg: Dict[str, Any]) -> None:
    belief_cfg = model_cfg.get("belief_router") or {}
    if not isinstance(belief_cfg, dict):
        belief_cfg = {}

    def _belief_value(long_key: str, short_key: str, default: Any) -> Any:
        return belief_cfg.get(short_key, belief_cfg.get(long_key, model_cfg.get(long_key, default)))

    enable = bool(_belief_value("enable_belief_router", "enable", False))
    _flag_store_true(args, "vita_enable_belief_router", enable)
    belief_args = [
        ("belief_router_tau", "tau", 3.0, "vita_belief_router_tau"),
        ("belief_router_strength", "strength", 1.0, "vita_belief_router_strength"),
        ("belief_router_self_floor", "self_floor", 0.1, "vita_belief_router_self_floor"),
        ("belief_router_prior_weight", "prior_weight", 0.5, "vita_belief_router_prior_weight"),
        ("belief_router_social_weight", "social_weight", 1.0, "vita_belief_router_social_weight"),
        ("belief_router_comm_quantile", "comm_quantile", 0.1, "vita_belief_router_comm_quantile"),
        ("belief_router_social_cap", "social_cap", 0.6, "vita_belief_router_social_cap"),
        ("belief_prior_loss_weight", "prior_loss_weight", 0.0, "vita_belief_prior_loss_weight"),
        ("belief_prior_loss_min_conf", "prior_loss_min_conf", 0.05, "vita_belief_prior_loss_min_conf"),
    ]
    for long_key, short_key, default, cli_name in belief_args:
        value = _belief_value(long_key, short_key, default)
        args += [f"--{cli_name}", str(_as_float(value, name=f"model.{long_key}"))]


def _append_attack_training_args(args: List[str], model_cfg: Dict[str, Any]) -> None:
    mode = str(model_cfg.get("attack_training_mode", "fixed")).strip().lower()
    if mode not in {"fixed", "mixed", "mixed_adaptive"}:
        raise ValueError(f"Unsupported model.attack_training_mode {mode!r}")
    args += ["--vita_attack_training_mode", mode]
    args += [
        "--vita_attack_clean_episode_prob",
        str(_as_float(model_cfg.get("attack_clean_episode_prob", 0.0), name="model.attack_clean_episode_prob")),
    ]
    args += [
        "--vita_attack_scale_min",
        str(_as_float(model_cfg.get("attack_scale_min", 1.0), name="model.attack_scale_min")),
    ]
    args += [
        "--vita_attack_scale_max",
        str(_as_float(model_cfg.get("attack_scale_max", 1.0), name="model.attack_scale_max")),
    ]
    args += [
        "--vita_attack_adaptive_fraction",
        str(_as_float(model_cfg.get("attack_adaptive_fraction", 0.5), name="model.attack_adaptive_fraction")),
        "--vita_attack_epsilon_min",
        str(_as_float(model_cfg.get("attack_epsilon_min", 0.4), name="model.attack_epsilon_min")),
        "--vita_attack_epsilon_max",
        str(_as_float(model_cfg.get("attack_epsilon_max", 0.8), name="model.attack_epsilon_max")),
    ]


def build_onpolicy_smac_args(cfg: Dict[str, Any], *, config_path: Path) -> List[str]:
    env_cfg = cfg.get("env") or {}
    train_cfg = cfg.get("train") or {}
    model_cfg = cfg.get("model") or {}
    onpolicy_cfg = cfg.get("onpolicy") or {}

    map_name = env_cfg.get("map_name")
    if not map_name:
        raise ValueError("Missing `env.map_name` in config.")

    seed = _as_int(cfg.get("seed", 42), name="seed")

    num_envs = _as_int(env_cfg.get("num_envs", 1), name="env.num_envs")
    episode_length = _as_int(train_cfg.get("episode_length"), name="train.episode_length")

    updates = _as_int(train_cfg.get("updates"), name="train.updates")
    num_env_steps = _as_int(
        train_cfg.get("num_env_steps", updates * episode_length * num_envs),
        name="train.num_env_steps",
    )

    experiment_name = str(cfg.get("experiment_name") or cfg.get("experiment") or config_path.stem)

    top_algo = str(cfg.get("algorithm") or "").lower()
    if top_algo in {"vita", "rvita"}:
        default_algorithm = "rvita"
    elif top_algo in {"tarmac", "rtarmac"}:
        default_algorithm = "rtarmac"
    else:
        default_algorithm = "rmappo"
    algorithm_name = str(onpolicy_cfg.get("algorithm_name") or default_algorithm)
    env_name = str(onpolicy_cfg.get("env_name") or "StarCraft2")

    args: List[str] = []
    args += ["--env_name", env_name]
    args += ["--map_name", str(map_name)]
    args += ["--algorithm_name", algorithm_name]
    args += ["--experiment_name", experiment_name]
    args += ["--seed", str(seed)]

    hidden_size = _as_int(model_cfg.get("hidden_dim", 64), name="model.hidden_dim")
    args += ["--hidden_size", str(hidden_size)]
    if "gain" in train_cfg or "gain" in model_cfg:
        gain = _as_float(train_cfg.get("gain", model_cfg.get("gain", 0.01)), name="train.gain")
        args += ["--gain", str(gain)]

    args += ["--n_training_threads", str(_as_int(train_cfg.get("n_training_threads", 1), name="train.n_training_threads"))]
    args += ["--n_rollout_threads", str(num_envs)]
    args += ["--n_eval_rollout_threads", str(_as_int(train_cfg.get("n_eval_rollout_threads", 1), name="train.n_eval_rollout_threads"))]

    args += ["--episode_length", str(episode_length)]
    args += ["--num_env_steps", str(num_env_steps)]

    lr = _as_float(train_cfg.get("lr", 5e-4), name="train.lr")
    critic_lr = _as_float(train_cfg.get("critic_lr", lr), name="train.critic_lr")
    args += ["--lr", str(lr)]
    args += ["--critic_lr", str(critic_lr)]
    args += ["--opti_eps", str(_as_float(train_cfg.get("opti_eps", 1e-5), name="train.opti_eps"))]
    args += ["--weight_decay", str(_as_float(train_cfg.get("weight_decay", 0.0), name="train.weight_decay"))]

    args += ["--gamma", str(_as_float(train_cfg.get("gamma", 0.99), name="train.gamma"))]
    args += ["--gae_lambda", str(_as_float(train_cfg.get("gae_lambda", 0.95), name="train.gae_lambda"))]
    args += ["--clip_param", str(_as_float(train_cfg.get("clip_param", 0.2), name="train.clip_param"))]

    ppo_epoch = _as_int(train_cfg.get("ppo_epoch", train_cfg.get("ppo_epochs", 15)), name="train.ppo_epochs")
    args += ["--ppo_epoch", str(ppo_epoch)]
    args += ["--num_mini_batch", str(_as_int(train_cfg.get("num_mini_batch", 1), name="train.num_mini_batch"))]
    args += ["--entropy_coef", str(_as_float(train_cfg.get("entropy_coef", 0.01), name="train.entropy_coef"))]
    args += ["--value_loss_coef", str(_as_float(train_cfg.get("value_loss_coef", 0.5), name="train.value_loss_coef"))]
    args += ["--max_grad_norm", str(_as_float(train_cfg.get("max_grad_norm", 10.0), name="train.max_grad_norm"))]
    args += ["--huber_delta", str(_as_float(train_cfg.get("huber_delta", 10.0), name="train.huber_delta"))]

    if "recurrent_N" in train_cfg:
        args += ["--recurrent_N", str(_as_int(train_cfg.get("recurrent_N"), name="train.recurrent_N"))]
    args += ["--data_chunk_length", str(_as_int(train_cfg.get("data_chunk_length", 10), name="train.data_chunk_length"))]

    if algorithm_name == "rvita":
        history_length = _as_int(model_cfg.get("history_length", 1), name="model.history_length")
        args += ["--stacked_frames", str(history_length)]
        _flag_store_true(args, "use_stacked_frames", history_length > 1)
        _flag_store_true(
            args,
            "vita_feed_forward_backbone",
            not bool(model_cfg.get("recurrent_backbone", True)),
        )

        bypass_vib = bool(model_cfg.get("bypass_vib", False))
        latent_dim = hidden_size if bypass_vib else _as_int(model_cfg.get("latent_dim", 64), name="model.latent_dim")
        args += ["--vita_latent_dim", str(latent_dim)]
        args += ["--vita_trust_gamma", str(_as_float(model_cfg.get("trust_gamma", 1.0), name="model.trust_gamma"))]
        args += ["--vita_kl_beta", str(_as_float(model_cfg.get("kl_beta", 1e-3), name="model.kl_beta"))]
        args += ["--vita_kl_free_bits", str(_as_float(model_cfg.get("kl_free_bits", 0.0), name="model.kl_free_bits"))]
        vib_consistency_weight = 0.0 if bypass_vib else _as_float(model_cfg.get("vib_consistency_weight", 0.0), name="model.vib_consistency_weight")
        vib_consistency_noise_std = 0.0 if bypass_vib else _as_float(model_cfg.get("vib_consistency_noise_std", 0.0), name="model.vib_consistency_noise_std")
        args += ["--vita_vib_consistency_weight", str(vib_consistency_weight)]
        args += ["--vita_vib_consistency_noise_std", str(vib_consistency_noise_std)]
        args += ["--vita_attn_bias_coef", str(_as_float(model_cfg.get("attn_bias_coef", 1.0), name="model.attn_bias_coef"))]
        args += [
            "--vita_trust_attention_mode",
            str(model_cfg.get("trust_attention_mode", "legacy_coupled")),
        ]
        args += ["--vita_trust_lambda", str(_as_float(model_cfg.get("trust_lambda", 0.1), name="model.trust_lambda"))]
        args += ["--vita_trust_node_weight", str(_as_float(model_cfg.get("trust_node_weight", 1.0), name="model.trust_node_weight"))]
        args += ["--vita_trust_malicious_weight", str(_as_float(model_cfg.get("trust_malicious_weight", 1.0), name="model.trust_malicious_weight"))]
        args += ["--vita_trust_margin_weight", str(_as_float(model_cfg.get("trust_margin_weight", 0.5), name="model.trust_margin_weight"))]
        args += ["--vita_trust_margin", str(_as_float(model_cfg.get("trust_margin", 0.1), name="model.trust_margin"))]
        args += ["--vita_trust_action_loss_weight", str(_as_float(model_cfg.get("trust_action_loss_weight", 1.0), name="model.trust_action_loss_weight"))]
        args += ["--vita_trust_reliability_mix", str(_as_float(model_cfg.get("trust_reliability_mix", 0.5), name="model.trust_reliability_mix"))]
        args += ["--vita_trust_utility_mix", str(_as_float(model_cfg.get("trust_utility_mix", 0.6), name="model.trust_utility_mix"))]
        args += ["--vita_trust_counterfactual_mix", str(_as_float(model_cfg.get("trust_counterfactual_mix", 0.5), name="model.trust_counterfactual_mix"))]
        args += ["--vita_trust_counterfactual_margin", str(_as_float(model_cfg.get("trust_counterfactual_margin", 0.02), name="model.trust_counterfactual_margin"))]
        args += ["--vita_trust_counterfactual_weight", str(_as_float(model_cfg.get("trust_counterfactual_weight", 1.0), name="model.trust_counterfactual_weight"))]
        if bool(model_cfg.get("enable_sampled_message_value_debug", False)):
            _flag_store_true(args, "vita_enable_sampled_message_value_debug", True)
        args += ["--vita_trust_consistency_mix", str(_as_float(model_cfg.get("trust_consistency_mix", 0.0), name="model.trust_consistency_mix"))]
        args += ["--vita_trust_consistency_weight", str(_as_float(model_cfg.get("trust_consistency_weight", 0.0), name="model.trust_consistency_weight"))]
        args += ["--vita_trust_consistency_margin", str(_as_float(model_cfg.get("trust_consistency_margin", 0.05), name="model.trust_consistency_margin"))]
        args += ["--vita_trust_consistency_noise_std", str(_as_float(model_cfg.get("trust_consistency_noise_std", 0.0), name="model.trust_consistency_noise_std"))]
        args += ["--vita_trust_gate_floor", str(_as_float(model_cfg.get("trust_gate_floor", 0.0), name="model.trust_gate_floor"))]
        args += ["--vita_trust_malicious_gate_coef", str(_as_float(model_cfg.get("trust_malicious_gate_coef", 1.0), name="model.trust_malicious_gate_coef"))]
        args += ["--vita_allocation_sharpness", str(_as_float(model_cfg.get("allocation_sharpness", 1.0), name="model.allocation_sharpness"))]
        args += ["--vita_allocation_floor", str(_as_float(model_cfg.get("allocation_floor", 0.0), name="model.allocation_floor"))]
        if bool(model_cfg.get("trust_pair_product", False)):
            _flag_store_true(args, "vita_trust_pair_product", True)
        if bool(model_cfg.get("trust_gate_product", False)):
            _flag_store_true(args, "vita_trust_gate_product", True)
        args += ["--vita_comm_dropout", str(_as_float(model_cfg.get("comm_dropout", 0.1), name="model.comm_dropout"))]
        args += ["--vita_comm_sight_range", str(_as_float(model_cfg.get("comm_sight_range", 0.0), name="model.comm_sight_range"))]
        args += ["--vita_max_neighbors", str(_as_int(model_cfg.get("max_neighbors", 4), name="model.max_neighbors"))]
        if not bool(model_cfg.get("enable_trust", True)):
            _flag_store_true(args, "vita_disable_trust", True)
        if not bool(model_cfg.get("enable_edge_trust", True)):
            _flag_store_true(args, "vita_disable_edge_trust", True)
        if not bool(model_cfg.get("enable_kl", True)) or bypass_vib:
            _flag_store_true(args, "vita_disable_kl", True)
        if bypass_vib:
            _flag_store_true(args, "vita_bypass_vib", True)
        if bool(model_cfg.get("attention_only", False)):
            _flag_store_true(args, "vita_attention_only", True)
        if bool(model_cfg.get("vib_deterministic", False)):
            _flag_store_true(args, "vita_vib_deterministic", True)
        if bool(model_cfg.get("trust_hard_topk", False)):
            _flag_store_true(args, "vita_trust_hard_topk", True)
        if bool(model_cfg.get("trust_decouple_allocation", False)):
            _flag_store_true(args, "vita_trust_decouple_allocation", True)
        if not bool(model_cfg.get("trust_use_utility_for_gate", True)):
            _flag_store_true(args, "vita_trust_disable_utility_gate", True)
        args += ["--vita_trust_topk_k", str(_as_int(model_cfg.get("trust_topk_k", 0), name="model.trust_topk_k"))]
        args += ["--vita_trust_gate_threshold", str(_as_float(model_cfg.get("trust_gate_threshold", 0.0), name="model.trust_gate_threshold"))]
        if bool(model_cfg.get("enable_node_attack", False)):
            _flag_store_true(args, "vita_enable_node_attack", True)
        args += ["--vita_node_attack_budget", str(_as_float(model_cfg.get("node_attack_budget", 0.0), name="model.node_attack_budget"))]
        args += ["--vita_node_attack_perturb_scale", str(_as_float(model_cfg.get("node_attack_perturb_scale", 0.25), name="model.node_attack_perturb_scale"))]
        if bool(model_cfg.get("enable_edge_attack", False)):
            _flag_store_true(args, "vita_enable_edge_attack", True)
        args += ["--vita_edge_attack_drop_budget", str(_as_float(model_cfg.get("edge_attack_drop_budget", 0.0), name="model.edge_attack_drop_budget"))]
        args += ["--vita_edge_attack_stale_budget", str(_as_float(model_cfg.get("edge_attack_stale_budget", 0.0), name="model.edge_attack_stale_budget"))]
        args += ["--vita_edge_attack_perturb_budget", str(_as_float(model_cfg.get("edge_attack_perturb_budget", 0.0), name="model.edge_attack_perturb_budget"))]
        args += ["--vita_edge_attack_perturb_scale", str(_as_float(model_cfg.get("edge_attack_perturb_scale", 0.25), name="model.edge_attack_perturb_scale"))]
        _append_attack_training_args(args, model_cfg)
        if bool(model_cfg.get("edge_attack_relative_perturb", False)):
            _flag_store_true(args, "vita_edge_attack_relative_perturb", True)
        args += ["--vita_joint_attack_protocol", str(model_cfg.get("joint_attack_protocol", "legacy"))]
        args += [
            "--vita_shared_attack_operator", str(model_cfg.get("shared_attack_operator", "norm_bounded_random"))
        ]
        args += [
            "--vita_shared_attack_epsilon", str(_as_float(model_cfg.get("shared_attack_epsilon", 0.25), name="model.shared_attack_epsilon"))
        ]
        args += [
            "--vita_attack_pgd_steps", str(_as_int(model_cfg.get("attack_pgd_steps", 5), name="model.attack_pgd_steps"))
        ]
        args += [
            "--vita_attack_pgd_step_size", str(_as_float(model_cfg.get("attack_pgd_step_size", 0.5), name="model.attack_pgd_step_size"))
        ]
        if bool(model_cfg.get("enable_dynamic_topk", False)):
            _flag_store_true(args, "vita_enable_dynamic_topk", True)
        args += ["--vita_dynamic_topk_min_k", str(_as_int(model_cfg.get("dynamic_topk_min_k", 1), name="model.dynamic_topk_min_k"))]
        args += ["--vita_dynamic_topk_max_k", str(_as_int(model_cfg.get("dynamic_topk_max_k", 3), name="model.dynamic_topk_max_k"))]
        args += ["--vita_dynamic_topk_tau", str(_as_float(model_cfg.get("dynamic_topk_tau", 0.25), name="model.dynamic_topk_tau"))]
        args += ["--vita_dynamic_topk_budget_weight", str(_as_float(model_cfg.get("dynamic_topk_budget_weight", 0.1), name="model.dynamic_topk_budget_weight"))]
        if bool(model_cfg.get("enable_receiver_threshold", False)):
            _flag_store_true(args, "vita_enable_receiver_threshold", True)
        args += ["--vita_receiver_threshold_min", str(_as_float(model_cfg.get("receiver_threshold_min", 0.05), name="model.receiver_threshold_min"))]
        args += ["--vita_receiver_threshold_max", str(_as_float(model_cfg.get("receiver_threshold_max", 0.55), name="model.receiver_threshold_max"))]
        args += ["--vita_receiver_threshold_temperature", str(_as_float(model_cfg.get("receiver_threshold_temperature", 0.15), name="model.receiver_threshold_temperature"))]
        args += ["--vita_receiver_threshold_topk_k", str(_as_int(model_cfg.get("receiver_threshold_topk_k", 0), name="model.receiver_threshold_topk_k"))]
        args += ["--vita_receiver_threshold_target_keep_rate", str(_as_float(model_cfg.get("receiver_threshold_target_keep_rate", 0.4), name="model.receiver_threshold_target_keep_rate"))]
        args += ["--vita_receiver_threshold_keep_weight", str(_as_float(model_cfg.get("receiver_threshold_keep_weight", 0.0), name="model.receiver_threshold_keep_weight"))]
        args += ["--vita_receiver_threshold_supervision_weight", str(_as_float(model_cfg.get("receiver_threshold_supervision_weight", 0.0), name="model.receiver_threshold_supervision_weight"))]
        if bool(model_cfg.get("enable_risk_constrained_routing", False)):
            _flag_store_true(args, "vita_enable_risk_constrained_routing", True)
        args += ["--vita_routing_useful_keep_target", str(_as_float(model_cfg.get("routing_useful_keep_target", 0.95), name="model.routing_useful_keep_target"))]
        args += ["--vita_routing_harmful_leak_budget", str(_as_float(model_cfg.get("routing_harmful_leak_budget", 0.05), name="model.routing_harmful_leak_budget"))]
        args += ["--vita_routing_useful_constraint_weight", str(_as_float(model_cfg.get("routing_useful_constraint_weight", 0.1), name="model.routing_useful_constraint_weight"))]
        args += ["--vita_routing_harmful_constraint_weight", str(_as_float(model_cfg.get("routing_harmful_constraint_weight", 0.1), name="model.routing_harmful_constraint_weight"))]
        if bool(model_cfg.get("enable_recovery_aware_gate", False)):
            _flag_store_true(args, "vita_enable_recovery_aware_gate", True)
        args += ["--vita_receiver_recovery_threshold_min", str(_as_float(model_cfg.get("receiver_recovery_threshold_min", 0.45), name="model.receiver_recovery_threshold_min"))]
        args += ["--vita_receiver_recovery_threshold_max", str(_as_float(model_cfg.get("receiver_recovery_threshold_max", 0.85), name="model.receiver_recovery_threshold_max"))]
        args += ["--vita_sender_reputation_mode", _sender_reputation_mode(model_cfg)]
        if bool(model_cfg.get("enable_temporal_sender_reputation", False)):
            _flag_store_true(args, "vita_enable_temporal_sender_reputation", True)
        args += ["--vita_reputation_initial_attack_prob", str(_as_float(model_cfg.get("reputation_initial_attack_prob", 0.2), name="model.reputation_initial_attack_prob"))]
        args += ["--vita_reputation_stay_attacked_prob", str(_as_float(model_cfg.get("reputation_stay_attacked_prob", 0.98), name="model.reputation_stay_attacked_prob"))]
        args += ["--vita_reputation_attack_onset_prob", str(_as_float(model_cfg.get("reputation_attack_onset_prob", 0.005), name="model.reputation_attack_onset_prob"))]
        args += ["--vita_reputation_evidence_scale", str(_as_float(model_cfg.get("reputation_evidence_scale", 1.0), name="model.reputation_evidence_scale"))]
        args += ["--vita_reputation_evidence_clip", str(_as_float(model_cfg.get("reputation_evidence_clip", 2.0), name="model.reputation_evidence_clip"))]
        args += ["--vita_reputation_brier_weight", str(_as_float(model_cfg.get("reputation_brier_weight", 0.0), name="model.reputation_brier_weight"))]
        args += ["--vita_trust_preliminary_edge_weight", str(_as_float(model_cfg.get("trust_preliminary_edge_weight", 0.5), name="model.trust_preliminary_edge_weight"))]
        if bool(model_cfg.get("enable_message_recovery", False)):
            _flag_store_true(args, "vita_enable_message_recovery", True)
        args += ["--vita_message_recovery_mode", str(model_cfg.get("message_recovery_mode", "learned"))]
        args += ["--vita_message_recovery_loss_weight", str(_as_float(model_cfg.get("message_recovery_loss_weight", 0.0), name="model.message_recovery_loss_weight"))]
        args += ["--vita_message_recovery_confidence_weight", str(_as_float(model_cfg.get("message_recovery_confidence_weight", 0.0), name="model.message_recovery_confidence_weight"))]
        args += ["--vita_message_recovery_confidence_temperature", str(_as_float(model_cfg.get("message_recovery_confidence_temperature", 0.5), name="model.message_recovery_confidence_temperature"))]
        args += ["--vita_message_recovery_good_quality_threshold", str(_as_float(model_cfg.get("message_recovery_good_quality_threshold", 0.8), name="model.message_recovery_good_quality_threshold"))]
        if bool(model_cfg.get("enable_damage_aware_recovery", False)):
            _flag_store_true(args, "vita_enable_damage_aware_recovery", True)
        args += ["--vita_message_recovery_selection_margin", str(_as_float(model_cfg.get("message_recovery_selection_margin", 0.05), name="model.message_recovery_selection_margin"))]
        args += ["--vita_message_recovery_selection_temperature", str(_as_float(model_cfg.get("message_recovery_selection_temperature", 0.1), name="model.message_recovery_selection_temperature"))]
        if bool(model_cfg.get("enable_online_spatiotemporal_attribution", False)):
            _flag_store_true(args, "vita_enable_online_spatiotemporal_attribution", True)
        args += ["--vita_online_routing_mode", str(model_cfg.get("online_routing_mode", "joint"))]
        if bool(model_cfg.get("enable_online_abstention_attention", False)):
            _flag_store_true(args, "vita_enable_online_abstention_attention", True)
        if bool(model_cfg.get("freeze_message_representation", False)):
            _flag_store_true(args, "vita_freeze_message_representation", True)
        args += ["--vita_clean_predictor_checkpoint", str(model_cfg.get("clean_predictor_checkpoint", ""))]
        args += ["--vita_online_residual_threshold", str(_as_float(model_cfg.get("online_residual_threshold", 0.08221648901700976), name="model.online_residual_threshold"))]
        args += ["--vita_online_residual_temperature", str(_as_float(model_cfg.get("online_residual_temperature", 0.01), name="model.online_residual_temperature"))]
        args += ["--vita_online_self_logit_init", str(_as_float(model_cfg.get("online_self_logit_init", -2.0), name="model.online_self_logit_init"))]
        args += ["--vita_online_link_attack_prob", str(_as_float(model_cfg.get("online_link_attack_prob", 0.1), name="model.online_link_attack_prob"))]
        args += ["--vita_online_false_positive_rate", str(_as_float(model_cfg.get("online_false_positive_rate", 0.01), name="model.online_false_positive_rate"))]
        args += ["--vita_online_min_total_availability", str(_as_float(model_cfg.get("online_min_total_availability", 1e-4), name="model.online_min_total_availability"))]
        args += [
            "--vita_online_summary_confidence_reports",
            str(_as_int(model_cfg.get("online_summary_confidence_reports", 3), name="model.online_summary_confidence_reports")),
        ]
        _append_vita_belief_router_args(args, model_cfg)

        trust_warmup = _as_int(train_cfg.get("trust_warmup_updates", 0), name="train.trust_warmup_updates")
        trust_delay = _as_int(train_cfg.get("trust_delay_updates", 0), name="train.trust_delay_updates")
        args += ["--vita_trust_warmup_updates", str(trust_warmup)]
        args += ["--vita_trust_delay_updates", str(trust_delay)]
        args += ["--vita_trust_loss_warmup_updates", str(_as_int(train_cfg.get("trust_loss_warmup_updates", trust_warmup), name="train.trust_loss_warmup_updates"))]
        args += ["--vita_trust_loss_delay_updates", str(_as_int(train_cfg.get("trust_loss_delay_updates", trust_delay), name="train.trust_loss_delay_updates"))]
        args += ["--vita_trust_gate_warmup_updates", str(_as_int(train_cfg.get("trust_gate_warmup_updates", trust_warmup), name="train.trust_gate_warmup_updates"))]
        args += ["--vita_trust_gate_delay_updates", str(_as_int(train_cfg.get("trust_gate_delay_updates", trust_delay), name="train.trust_gate_delay_updates"))]
        args += ["--vita_kl_warmup_updates", str(_as_int(train_cfg.get("kl_warmup_updates", 0), name="train.kl_warmup_updates"))]
        args += ["--vita_kl_delay_updates", str(_as_int(train_cfg.get("kl_delay_updates", 0), name="train.kl_delay_updates"))]
        args += ["--vita_comm_delay_updates", str(_as_int(train_cfg.get("comm_delay_updates", 0), name="train.comm_delay_updates"))]
        args += ["--vita_comm_warmup_updates", str(_as_int(train_cfg.get("comm_warmup_updates", 0), name="train.comm_warmup_updates"))]
        args += ["--vita_comm_full_warmup_updates", str(_as_int(train_cfg.get("comm_full_warmup_updates", 0), name="train.comm_full_warmup_updates"))]
    elif algorithm_name == "rtarmac":
        history_length = _as_int(model_cfg.get("history_length", 1), name="model.history_length")
        args += ["--stacked_frames", str(history_length)]
        _flag_store_true(args, "use_stacked_frames", history_length > 1)

        message_dim = _as_int(model_cfg.get("message_dim", hidden_size), name="model.message_dim")
        if message_dim != hidden_size:
            raise ValueError("rtarmac currently requires model.message_dim == model.hidden_dim.")
        args += ["--vita_latent_dim", str(message_dim)]
        args += ["--vita_comm_sight_range", str(_as_float(model_cfg.get("comm_sight_range", 0.0), name="model.comm_sight_range"))]
        args += ["--vita_max_neighbors", str(_as_int(model_cfg.get("max_neighbors", 4), name="model.max_neighbors"))]
        if bool(model_cfg.get("enable_node_attack", False)):
            _flag_store_true(args, "vita_enable_node_attack", True)
        args += ["--vita_node_attack_budget", str(_as_float(model_cfg.get("node_attack_budget", 0.0), name="model.node_attack_budget"))]
        args += ["--vita_node_attack_perturb_scale", str(_as_float(model_cfg.get("node_attack_perturb_scale", 0.25), name="model.node_attack_perturb_scale"))]
        if bool(model_cfg.get("enable_edge_attack", False)):
            _flag_store_true(args, "vita_enable_edge_attack", True)
        args += ["--vita_edge_attack_drop_budget", str(_as_float(model_cfg.get("edge_attack_drop_budget", 0.0), name="model.edge_attack_drop_budget"))]
        args += ["--vita_edge_attack_stale_budget", str(_as_float(model_cfg.get("edge_attack_stale_budget", 0.0), name="model.edge_attack_stale_budget"))]
        args += ["--vita_edge_attack_perturb_budget", str(_as_float(model_cfg.get("edge_attack_perturb_budget", 0.0), name="model.edge_attack_perturb_budget"))]
        args += ["--vita_edge_attack_perturb_scale", str(_as_float(model_cfg.get("edge_attack_perturb_scale", 0.25), name="model.edge_attack_perturb_scale"))]
        _append_attack_training_args(args, model_cfg)
        if bool(model_cfg.get("edge_attack_relative_perturb", False)):
            _flag_store_true(args, "vita_edge_attack_relative_perturb", True)
        args += ["--vita_joint_attack_protocol", str(model_cfg.get("joint_attack_protocol", "legacy"))]
        args += [
            "--vita_shared_attack_operator", str(model_cfg.get("shared_attack_operator", "norm_bounded_random"))
        ]
        args += [
            "--vita_shared_attack_epsilon", str(_as_float(model_cfg.get("shared_attack_epsilon", 0.25), name="model.shared_attack_epsilon"))
        ]
        args += [
            "--vita_attack_pgd_steps", str(_as_int(model_cfg.get("attack_pgd_steps", 5), name="model.attack_pgd_steps"))
        ]
        args += [
            "--vita_attack_pgd_step_size", str(_as_float(model_cfg.get("attack_pgd_step_size", 0.5), name="model.attack_pgd_step_size"))
        ]
        args += ["--tarmac_comm_passes", str(_as_int(model_cfg.get("comm_passes", 2), name="model.comm_passes"))]
        args += ["--tarmac_attn_dim", str(_as_int(model_cfg.get("attn_dim", 16), name="model.attn_dim"))]
        args += ["--tarmac_comm_dropout", str(_as_float(model_cfg.get("comm_dropout", 0.0), name="model.comm_dropout"))]

    args += ["--log_interval", str(_as_int(train_cfg.get("log_interval", 1), name="train.log_interval"))]
    args += ["--save_interval", str(_as_int(train_cfg.get("save_interval", 1), name="train.save_interval"))]

    _flag_store_false(args, "use_wandb", bool(onpolicy_cfg.get("use_wandb", False)))
    _flag_store_false(args, "cuda", bool(cfg.get("cuda", True)))

    _flag_store_true(args, "use_proper_time_limits", bool(train_cfg.get("use_proper_time_limits", False)))
    _flag_store_true(args, "use_linear_lr_decay", bool(train_cfg.get("use_linear_lr_decay", False)))
    _flag_store_false(args, "use_clipped_value_loss", bool(train_cfg.get("use_clipped_value_loss", True)))
    _flag_store_false(args, "use_huber_loss", bool(train_cfg.get("use_huber_loss", True)))
    _flag_store_false(args, "use_value_active_masks", bool(train_cfg.get("use_value_active_masks", True)))
    _flag_store_false(args, "use_policy_active_masks", bool(train_cfg.get("use_policy_active_masks", True)))
    _flag_store_false(args, "use_max_grad_norm", bool(train_cfg.get("use_max_grad_norm", True)))
    _flag_store_false(args, "use_gae", bool(train_cfg.get("use_gae", True)))
    _flag_store_false(args, "use_valuenorm", bool(train_cfg.get("use_valuenorm", True)))
    _flag_store_false(args, "use_centralized_V", bool(onpolicy_cfg.get("use_centralized_V", True)))
    _flag_store_false(args, "share_policy", bool(onpolicy_cfg.get("share_policy", True)))

    eval_interval = _as_int(train_cfg.get("eval_interval_updates", 0), name="train.eval_interval_updates")
    eval_episodes = _as_int(train_cfg.get("eval_episodes", 0), name="train.eval_episodes")
    eval_only = bool(onpolicy_cfg.get("eval_only", False))
    warm_start_model_dir = onpolicy_cfg.get("warm_start_model_dir")
    if eval_only:
        model_dir = onpolicy_cfg.get("model_dir")
        if not model_dir:
            raise ValueError("onpolicy.model_dir is required when onpolicy.eval_only=true")
        _flag_store_true(args, "use_eval", True)
        _flag_store_true(args, "eval_only", True)
        args += ["--model_dir", str(model_dir)]
        args += ["--eval_episodes", str(max(1, eval_episodes))]
    else:
        if warm_start_model_dir:
            args += ["--model_dir", str(warm_start_model_dir)]
        if eval_interval > 0 and eval_episodes > 0:
            _flag_store_true(args, "use_eval", True)
            args += ["--eval_interval", str(eval_interval)]
            args += ["--eval_episodes", str(eval_episodes)]

    return args


def build_onpolicy_football_args(cfg: Dict[str, Any], *, config_path: Path) -> List[str]:
    env_cfg = cfg.get("env") or {}
    train_cfg = cfg.get("train") or {}
    model_cfg = cfg.get("model") or {}
    onpolicy_cfg = cfg.get("onpolicy") or {}

    scenario_name = env_cfg.get("scenario_name")
    if not scenario_name:
        raise ValueError("Missing `env.scenario_name` in config.")

    seed = _as_int(cfg.get("seed", 42), name="seed")
    num_agents = _as_int(env_cfg.get("num_agents"), name="env.num_agents")
    num_envs = _as_int(env_cfg.get("num_envs", 1), name="env.num_envs")
    episode_length = _as_int(train_cfg.get("episode_length", 200), name="train.episode_length")
    updates = _as_int(train_cfg.get("updates"), name="train.updates")
    num_env_steps = _as_int(
        train_cfg.get("num_env_steps", updates * episode_length * num_envs),
        name="train.num_env_steps",
    )

    experiment_name = str(cfg.get("experiment_name") or cfg.get("experiment") or config_path.stem)

    top_algo = str(cfg.get("algorithm") or "").lower()
    if top_algo in {"vita", "rvita"}:
        default_algorithm = "rvita"
    elif top_algo in {"tarmac", "rtarmac"}:
        default_algorithm = "rtarmac"
    else:
        default_algorithm = "rmappo"
    algorithm_name = str(onpolicy_cfg.get("algorithm_name") or default_algorithm)
    env_name = str(onpolicy_cfg.get("env_name") or "Football")

    interval_base = episode_length * num_envs

    def _interval_in_steps(step_key: str, update_key: str, default_updates: int) -> int:
        if step_key in train_cfg:
            return _as_int(train_cfg.get(step_key), name=f"train.{step_key}")
        return _as_int(train_cfg.get(update_key, default_updates), name=f"train.{update_key}") * interval_base

    args: List[str] = []
    args += ["--env_name", env_name]
    args += ["--scenario_name", str(scenario_name)]
    args += ["--algorithm_name", algorithm_name]
    args += ["--experiment_name", experiment_name]
    args += ["--seed", str(seed)]
    args += ["--num_agents", str(num_agents)]

    args += ["--representation", str(env_cfg.get("representation", "simple115v2"))]
    args += ["--rewards", str(env_cfg.get("rewards", "scoring"))]
    args += ["--smm_width", str(_as_int(env_cfg.get("smm_width", 96), name="env.smm_width"))]
    args += ["--smm_height", str(_as_int(env_cfg.get("smm_height", 72), name="env.smm_height"))]
    _flag_store_true(args, "remove_redundancy", bool(env_cfg.get("remove_redundancy", False)))
    _flag_store_true(args, "zero_feature", bool(env_cfg.get("zero_feature", False)))
    _flag_store_false(args, "share_reward", bool(env_cfg.get("share_reward", True)))
    _flag_store_false(args, "eval_deterministic", bool(env_cfg.get("eval_deterministic", True)))

    hidden_size = _as_int(model_cfg.get("hidden_dim", 64), name="model.hidden_dim")
    args += ["--hidden_size", str(hidden_size)]

    args += ["--n_training_threads", str(_as_int(train_cfg.get("n_training_threads", 1), name="train.n_training_threads"))]
    args += ["--n_rollout_threads", str(num_envs)]
    args += ["--n_eval_rollout_threads", str(_as_int(train_cfg.get("n_eval_rollout_threads", 1), name="train.n_eval_rollout_threads"))]

    args += ["--episode_length", str(episode_length)]
    args += ["--num_env_steps", str(num_env_steps)]

    lr = _as_float(train_cfg.get("lr", 5e-4), name="train.lr")
    critic_lr = _as_float(train_cfg.get("critic_lr", lr), name="train.critic_lr")
    args += ["--lr", str(lr)]
    args += ["--critic_lr", str(critic_lr)]
    args += ["--opti_eps", str(_as_float(train_cfg.get("opti_eps", 1e-5), name="train.opti_eps"))]
    args += ["--weight_decay", str(_as_float(train_cfg.get("weight_decay", 0.0), name="train.weight_decay"))]
    args += ["--gamma", str(_as_float(train_cfg.get("gamma", 0.99), name="train.gamma"))]
    args += ["--gae_lambda", str(_as_float(train_cfg.get("gae_lambda", 0.95), name="train.gae_lambda"))]
    args += ["--clip_param", str(_as_float(train_cfg.get("clip_param", 0.2), name="train.clip_param"))]
    args += ["--ppo_epoch", str(_as_int(train_cfg.get("ppo_epoch", train_cfg.get("ppo_epochs", 15)), name="train.ppo_epochs"))]
    args += ["--num_mini_batch", str(_as_int(train_cfg.get("num_mini_batch", 1), name="train.num_mini_batch"))]
    args += ["--entropy_coef", str(_as_float(train_cfg.get("entropy_coef", 0.01), name="train.entropy_coef"))]
    args += ["--value_loss_coef", str(_as_float(train_cfg.get("value_loss_coef", 0.5), name="train.value_loss_coef"))]
    args += ["--max_grad_norm", str(_as_float(train_cfg.get("max_grad_norm", 10.0), name="train.max_grad_norm"))]
    args += ["--huber_delta", str(_as_float(train_cfg.get("huber_delta", 10.0), name="train.huber_delta"))]
    args += ["--data_chunk_length", str(_as_int(train_cfg.get("data_chunk_length", 10), name="train.data_chunk_length"))]

    if algorithm_name == "rvita":
        history_length = _as_int(model_cfg.get("history_length", 1), name="model.history_length")
        args += ["--stacked_frames", str(history_length)]
        _flag_store_true(args, "use_stacked_frames", history_length > 1)

        bypass_vib = bool(model_cfg.get("bypass_vib", False))
        latent_dim = hidden_size if bypass_vib else _as_int(model_cfg.get("latent_dim", 64), name="model.latent_dim")
        args += ["--vita_latent_dim", str(latent_dim)]
        args += ["--vita_trust_gamma", str(_as_float(model_cfg.get("trust_gamma", 1.0), name="model.trust_gamma"))]
        args += ["--vita_kl_beta", str(_as_float(model_cfg.get("kl_beta", 1e-3), name="model.kl_beta"))]
        args += ["--vita_kl_free_bits", str(_as_float(model_cfg.get("kl_free_bits", 0.0), name="model.kl_free_bits"))]
        vib_consistency_weight = 0.0 if bypass_vib else _as_float(model_cfg.get("vib_consistency_weight", 0.0), name="model.vib_consistency_weight")
        vib_consistency_noise_std = 0.0 if bypass_vib else _as_float(model_cfg.get("vib_consistency_noise_std", 0.0), name="model.vib_consistency_noise_std")
        args += ["--vita_vib_consistency_weight", str(vib_consistency_weight)]
        args += ["--vita_vib_consistency_noise_std", str(vib_consistency_noise_std)]
        args += ["--vita_attn_bias_coef", str(_as_float(model_cfg.get("attn_bias_coef", 1.0), name="model.attn_bias_coef"))]
        args += [
            "--vita_trust_attention_mode",
            str(model_cfg.get("trust_attention_mode", "legacy_coupled")),
        ]
        args += ["--vita_trust_lambda", str(_as_float(model_cfg.get("trust_lambda", 0.1), name="model.trust_lambda"))]
        args += ["--vita_trust_node_weight", str(_as_float(model_cfg.get("trust_node_weight", 1.0), name="model.trust_node_weight"))]
        args += ["--vita_trust_malicious_weight", str(_as_float(model_cfg.get("trust_malicious_weight", 1.0), name="model.trust_malicious_weight"))]
        args += ["--vita_trust_margin_weight", str(_as_float(model_cfg.get("trust_margin_weight", 0.5), name="model.trust_margin_weight"))]
        args += ["--vita_trust_margin", str(_as_float(model_cfg.get("trust_margin", 0.1), name="model.trust_margin"))]
        args += ["--vita_trust_action_loss_weight", str(_as_float(model_cfg.get("trust_action_loss_weight", 1.0), name="model.trust_action_loss_weight"))]
        args += ["--vita_trust_reliability_mix", str(_as_float(model_cfg.get("trust_reliability_mix", 0.5), name="model.trust_reliability_mix"))]
        args += ["--vita_trust_utility_mix", str(_as_float(model_cfg.get("trust_utility_mix", 0.6), name="model.trust_utility_mix"))]
        args += ["--vita_trust_counterfactual_mix", str(_as_float(model_cfg.get("trust_counterfactual_mix", 0.5), name="model.trust_counterfactual_mix"))]
        args += ["--vita_trust_counterfactual_margin", str(_as_float(model_cfg.get("trust_counterfactual_margin", 0.02), name="model.trust_counterfactual_margin"))]
        args += ["--vita_trust_counterfactual_weight", str(_as_float(model_cfg.get("trust_counterfactual_weight", 1.0), name="model.trust_counterfactual_weight"))]
        if bool(model_cfg.get("enable_sampled_message_value_debug", False)):
            _flag_store_true(args, "vita_enable_sampled_message_value_debug", True)
        args += ["--vita_trust_consistency_mix", str(_as_float(model_cfg.get("trust_consistency_mix", 0.0), name="model.trust_consistency_mix"))]
        args += ["--vita_trust_consistency_weight", str(_as_float(model_cfg.get("trust_consistency_weight", 0.0), name="model.trust_consistency_weight"))]
        args += ["--vita_trust_consistency_margin", str(_as_float(model_cfg.get("trust_consistency_margin", 0.05), name="model.trust_consistency_margin"))]
        args += ["--vita_trust_consistency_noise_std", str(_as_float(model_cfg.get("trust_consistency_noise_std", 0.0), name="model.trust_consistency_noise_std"))]
        args += ["--vita_trust_gate_floor", str(_as_float(model_cfg.get("trust_gate_floor", 0.0), name="model.trust_gate_floor"))]
        args += ["--vita_trust_malicious_gate_coef", str(_as_float(model_cfg.get("trust_malicious_gate_coef", 1.0), name="model.trust_malicious_gate_coef"))]
        args += ["--vita_allocation_sharpness", str(_as_float(model_cfg.get("allocation_sharpness", 1.0), name="model.allocation_sharpness"))]
        args += ["--vita_allocation_floor", str(_as_float(model_cfg.get("allocation_floor", 0.0), name="model.allocation_floor"))]
        if bool(model_cfg.get("trust_pair_product", False)):
            _flag_store_true(args, "vita_trust_pair_product", True)
        if bool(model_cfg.get("trust_gate_product", False)):
            _flag_store_true(args, "vita_trust_gate_product", True)
        args += ["--vita_comm_dropout", str(_as_float(model_cfg.get("comm_dropout", 0.1), name="model.comm_dropout"))]
        args += ["--vita_comm_sight_range", str(_as_float(model_cfg.get("comm_sight_range", 0.0), name="model.comm_sight_range"))]
        args += ["--vita_max_neighbors", str(_as_int(model_cfg.get("max_neighbors", max(1, num_agents - 1)), name="model.max_neighbors"))]
        if not bool(model_cfg.get("enable_trust", True)):
            _flag_store_true(args, "vita_disable_trust", True)
        if not bool(model_cfg.get("enable_edge_trust", True)):
            _flag_store_true(args, "vita_disable_edge_trust", True)
        if not bool(model_cfg.get("enable_kl", True)) or bypass_vib:
            _flag_store_true(args, "vita_disable_kl", True)
        if bypass_vib:
            _flag_store_true(args, "vita_bypass_vib", True)
        if bool(model_cfg.get("attention_only", False)):
            _flag_store_true(args, "vita_attention_only", True)
        if bool(model_cfg.get("vib_deterministic", False)):
            _flag_store_true(args, "vita_vib_deterministic", True)
        if bool(model_cfg.get("trust_hard_topk", False)):
            _flag_store_true(args, "vita_trust_hard_topk", True)
        if bool(model_cfg.get("trust_decouple_allocation", False)):
            _flag_store_true(args, "vita_trust_decouple_allocation", True)
        if not bool(model_cfg.get("trust_use_utility_for_gate", True)):
            _flag_store_true(args, "vita_trust_disable_utility_gate", True)
        args += ["--vita_trust_topk_k", str(_as_int(model_cfg.get("trust_topk_k", 0), name="model.trust_topk_k"))]
        args += ["--vita_trust_gate_threshold", str(_as_float(model_cfg.get("trust_gate_threshold", 0.0), name="model.trust_gate_threshold"))]
        if bool(model_cfg.get("enable_node_attack", False)):
            _flag_store_true(args, "vita_enable_node_attack", True)
        args += ["--vita_node_attack_budget", str(_as_float(model_cfg.get("node_attack_budget", 0.0), name="model.node_attack_budget"))]
        args += ["--vita_node_attack_perturb_scale", str(_as_float(model_cfg.get("node_attack_perturb_scale", 0.25), name="model.node_attack_perturb_scale"))]
        if bool(model_cfg.get("enable_edge_attack", False)):
            _flag_store_true(args, "vita_enable_edge_attack", True)
        args += ["--vita_edge_attack_drop_budget", str(_as_float(model_cfg.get("edge_attack_drop_budget", 0.0), name="model.edge_attack_drop_budget"))]
        args += ["--vita_edge_attack_stale_budget", str(_as_float(model_cfg.get("edge_attack_stale_budget", 0.0), name="model.edge_attack_stale_budget"))]
        args += ["--vita_edge_attack_perturb_budget", str(_as_float(model_cfg.get("edge_attack_perturb_budget", 0.0), name="model.edge_attack_perturb_budget"))]
        args += ["--vita_edge_attack_perturb_scale", str(_as_float(model_cfg.get("edge_attack_perturb_scale", 0.25), name="model.edge_attack_perturb_scale"))]
        _append_attack_training_args(args, model_cfg)
        if bool(model_cfg.get("enable_dynamic_topk", False)):
            _flag_store_true(args, "vita_enable_dynamic_topk", True)
        args += ["--vita_dynamic_topk_min_k", str(_as_int(model_cfg.get("dynamic_topk_min_k", 1), name="model.dynamic_topk_min_k"))]
        args += ["--vita_dynamic_topk_max_k", str(_as_int(model_cfg.get("dynamic_topk_max_k", 3), name="model.dynamic_topk_max_k"))]
        args += ["--vita_dynamic_topk_tau", str(_as_float(model_cfg.get("dynamic_topk_tau", 0.25), name="model.dynamic_topk_tau"))]
        args += ["--vita_dynamic_topk_budget_weight", str(_as_float(model_cfg.get("dynamic_topk_budget_weight", 0.1), name="model.dynamic_topk_budget_weight"))]
        if bool(model_cfg.get("enable_receiver_threshold", False)):
            _flag_store_true(args, "vita_enable_receiver_threshold", True)
        args += ["--vita_receiver_threshold_min", str(_as_float(model_cfg.get("receiver_threshold_min", 0.05), name="model.receiver_threshold_min"))]
        args += ["--vita_receiver_threshold_max", str(_as_float(model_cfg.get("receiver_threshold_max", 0.55), name="model.receiver_threshold_max"))]
        args += ["--vita_receiver_threshold_temperature", str(_as_float(model_cfg.get("receiver_threshold_temperature", 0.15), name="model.receiver_threshold_temperature"))]
        args += ["--vita_receiver_threshold_topk_k", str(_as_int(model_cfg.get("receiver_threshold_topk_k", 0), name="model.receiver_threshold_topk_k"))]
        args += ["--vita_receiver_threshold_target_keep_rate", str(_as_float(model_cfg.get("receiver_threshold_target_keep_rate", 0.4), name="model.receiver_threshold_target_keep_rate"))]
        args += ["--vita_receiver_threshold_keep_weight", str(_as_float(model_cfg.get("receiver_threshold_keep_weight", 0.0), name="model.receiver_threshold_keep_weight"))]
        args += ["--vita_receiver_threshold_supervision_weight", str(_as_float(model_cfg.get("receiver_threshold_supervision_weight", 0.0), name="model.receiver_threshold_supervision_weight"))]
        if bool(model_cfg.get("enable_risk_constrained_routing", False)):
            _flag_store_true(args, "vita_enable_risk_constrained_routing", True)
        args += ["--vita_routing_useful_keep_target", str(_as_float(model_cfg.get("routing_useful_keep_target", 0.95), name="model.routing_useful_keep_target"))]
        args += ["--vita_routing_harmful_leak_budget", str(_as_float(model_cfg.get("routing_harmful_leak_budget", 0.05), name="model.routing_harmful_leak_budget"))]
        args += ["--vita_routing_useful_constraint_weight", str(_as_float(model_cfg.get("routing_useful_constraint_weight", 0.1), name="model.routing_useful_constraint_weight"))]
        args += ["--vita_routing_harmful_constraint_weight", str(_as_float(model_cfg.get("routing_harmful_constraint_weight", 0.1), name="model.routing_harmful_constraint_weight"))]
        if bool(model_cfg.get("enable_recovery_aware_gate", False)):
            _flag_store_true(args, "vita_enable_recovery_aware_gate", True)
        args += ["--vita_receiver_recovery_threshold_min", str(_as_float(model_cfg.get("receiver_recovery_threshold_min", 0.45), name="model.receiver_recovery_threshold_min"))]
        args += ["--vita_receiver_recovery_threshold_max", str(_as_float(model_cfg.get("receiver_recovery_threshold_max", 0.85), name="model.receiver_recovery_threshold_max"))]
        args += ["--vita_sender_reputation_mode", _sender_reputation_mode(model_cfg)]
        if bool(model_cfg.get("enable_temporal_sender_reputation", False)):
            _flag_store_true(args, "vita_enable_temporal_sender_reputation", True)
        args += ["--vita_reputation_initial_attack_prob", str(_as_float(model_cfg.get("reputation_initial_attack_prob", 0.2), name="model.reputation_initial_attack_prob"))]
        args += ["--vita_reputation_stay_attacked_prob", str(_as_float(model_cfg.get("reputation_stay_attacked_prob", 0.98), name="model.reputation_stay_attacked_prob"))]
        args += ["--vita_reputation_attack_onset_prob", str(_as_float(model_cfg.get("reputation_attack_onset_prob", 0.005), name="model.reputation_attack_onset_prob"))]
        args += ["--vita_reputation_evidence_scale", str(_as_float(model_cfg.get("reputation_evidence_scale", 1.0), name="model.reputation_evidence_scale"))]
        args += ["--vita_reputation_evidence_clip", str(_as_float(model_cfg.get("reputation_evidence_clip", 2.0), name="model.reputation_evidence_clip"))]
        args += ["--vita_reputation_brier_weight", str(_as_float(model_cfg.get("reputation_brier_weight", 0.0), name="model.reputation_brier_weight"))]
        args += ["--vita_trust_preliminary_edge_weight", str(_as_float(model_cfg.get("trust_preliminary_edge_weight", 0.5), name="model.trust_preliminary_edge_weight"))]
        if bool(model_cfg.get("enable_message_recovery", False)):
            _flag_store_true(args, "vita_enable_message_recovery", True)
        args += ["--vita_message_recovery_mode", str(model_cfg.get("message_recovery_mode", "learned"))]
        args += ["--vita_message_recovery_loss_weight", str(_as_float(model_cfg.get("message_recovery_loss_weight", 0.0), name="model.message_recovery_loss_weight"))]
        args += ["--vita_message_recovery_confidence_weight", str(_as_float(model_cfg.get("message_recovery_confidence_weight", 0.0), name="model.message_recovery_confidence_weight"))]
        args += ["--vita_message_recovery_confidence_temperature", str(_as_float(model_cfg.get("message_recovery_confidence_temperature", 0.5), name="model.message_recovery_confidence_temperature"))]
        args += ["--vita_message_recovery_good_quality_threshold", str(_as_float(model_cfg.get("message_recovery_good_quality_threshold", 0.8), name="model.message_recovery_good_quality_threshold"))]
        if bool(model_cfg.get("enable_damage_aware_recovery", False)):
            _flag_store_true(args, "vita_enable_damage_aware_recovery", True)
        args += ["--vita_message_recovery_selection_margin", str(_as_float(model_cfg.get("message_recovery_selection_margin", 0.05), name="model.message_recovery_selection_margin"))]
        args += ["--vita_message_recovery_selection_temperature", str(_as_float(model_cfg.get("message_recovery_selection_temperature", 0.1), name="model.message_recovery_selection_temperature"))]
        if bool(model_cfg.get("enable_online_spatiotemporal_attribution", False)):
            _flag_store_true(args, "vita_enable_online_spatiotemporal_attribution", True)
        args += ["--vita_online_routing_mode", str(model_cfg.get("online_routing_mode", "joint"))]
        if bool(model_cfg.get("enable_online_abstention_attention", False)):
            _flag_store_true(args, "vita_enable_online_abstention_attention", True)
        if bool(model_cfg.get("freeze_message_representation", False)):
            _flag_store_true(args, "vita_freeze_message_representation", True)
        args += ["--vita_clean_predictor_checkpoint", str(model_cfg.get("clean_predictor_checkpoint", ""))]
        args += ["--vita_online_residual_threshold", str(_as_float(model_cfg.get("online_residual_threshold", 0.08221648901700976), name="model.online_residual_threshold"))]
        args += ["--vita_online_residual_temperature", str(_as_float(model_cfg.get("online_residual_temperature", 0.01), name="model.online_residual_temperature"))]
        args += ["--vita_online_self_logit_init", str(_as_float(model_cfg.get("online_self_logit_init", -2.0), name="model.online_self_logit_init"))]
        args += ["--vita_online_link_attack_prob", str(_as_float(model_cfg.get("online_link_attack_prob", 0.1), name="model.online_link_attack_prob"))]
        args += ["--vita_online_false_positive_rate", str(_as_float(model_cfg.get("online_false_positive_rate", 0.01), name="model.online_false_positive_rate"))]
        args += ["--vita_online_min_total_availability", str(_as_float(model_cfg.get("online_min_total_availability", 1e-4), name="model.online_min_total_availability"))]
        args += [
            "--vita_online_summary_confidence_reports",
            str(_as_int(model_cfg.get("online_summary_confidence_reports", 3), name="model.online_summary_confidence_reports")),
        ]
        _append_vita_belief_router_args(args, model_cfg)

        trust_warmup = _as_int(train_cfg.get("trust_warmup_updates", 0), name="train.trust_warmup_updates")
        trust_delay = _as_int(train_cfg.get("trust_delay_updates", 0), name="train.trust_delay_updates")
        args += ["--vita_trust_warmup_updates", str(trust_warmup)]
        args += ["--vita_trust_delay_updates", str(trust_delay)]
        args += ["--vita_trust_loss_warmup_updates", str(_as_int(train_cfg.get("trust_loss_warmup_updates", trust_warmup), name="train.trust_loss_warmup_updates"))]
        args += ["--vita_trust_loss_delay_updates", str(_as_int(train_cfg.get("trust_loss_delay_updates", trust_delay), name="train.trust_loss_delay_updates"))]
        args += ["--vita_trust_gate_warmup_updates", str(_as_int(train_cfg.get("trust_gate_warmup_updates", trust_warmup), name="train.trust_gate_warmup_updates"))]
        args += ["--vita_trust_gate_delay_updates", str(_as_int(train_cfg.get("trust_gate_delay_updates", trust_delay), name="train.trust_gate_delay_updates"))]
        args += ["--vita_kl_warmup_updates", str(_as_int(train_cfg.get("kl_warmup_updates", 0), name="train.kl_warmup_updates"))]
        args += ["--vita_kl_delay_updates", str(_as_int(train_cfg.get("kl_delay_updates", 0), name="train.kl_delay_updates"))]
        args += ["--vita_comm_delay_updates", str(_as_int(train_cfg.get("comm_delay_updates", 0), name="train.comm_delay_updates"))]
        args += ["--vita_comm_warmup_updates", str(_as_int(train_cfg.get("comm_warmup_updates", 0), name="train.comm_warmup_updates"))]
        args += ["--vita_comm_full_warmup_updates", str(_as_int(train_cfg.get("comm_full_warmup_updates", 0), name="train.comm_full_warmup_updates"))]

    args += ["--log_interval", str(_interval_in_steps("log_interval_steps", "log_interval_updates", 1))]
    args += ["--save_interval", str(_interval_in_steps("save_interval_steps", "save_interval_updates", max(1, updates // 10 or 1)))]

    _flag_store_false(args, "use_wandb", bool(onpolicy_cfg.get("use_wandb", False)))
    _flag_store_false(args, "cuda", bool(cfg.get("cuda", True)))

    _flag_store_true(args, "use_proper_time_limits", bool(train_cfg.get("use_proper_time_limits", False)))
    _flag_store_true(args, "use_linear_lr_decay", bool(train_cfg.get("use_linear_lr_decay", False)))
    _flag_store_false(args, "use_clipped_value_loss", bool(train_cfg.get("use_clipped_value_loss", True)))
    _flag_store_false(args, "use_huber_loss", bool(train_cfg.get("use_huber_loss", True)))
    _flag_store_false(args, "use_value_active_masks", bool(train_cfg.get("use_value_active_masks", True)))
    _flag_store_false(args, "use_policy_active_masks", bool(train_cfg.get("use_policy_active_masks", True)))
    _flag_store_false(args, "use_max_grad_norm", bool(train_cfg.get("use_max_grad_norm", True)))
    _flag_store_false(args, "use_gae", bool(train_cfg.get("use_gae", True)))
    _flag_store_false(args, "use_valuenorm", bool(train_cfg.get("use_valuenorm", True)))
    _flag_store_false(args, "use_centralized_V", bool(onpolicy_cfg.get("use_centralized_V", True)))
    _flag_store_false(args, "share_policy", bool(onpolicy_cfg.get("share_policy", True)))

    eval_interval_steps = 0
    if "eval_interval_steps" in train_cfg:
        eval_interval_steps = _as_int(train_cfg.get("eval_interval_steps"), name="train.eval_interval_steps")
    elif "eval_interval_updates" in train_cfg:
        eval_interval_steps = _as_int(train_cfg.get("eval_interval_updates"), name="train.eval_interval_updates") * interval_base
    eval_episodes = _as_int(train_cfg.get("eval_episodes", 0), name="train.eval_episodes")
    if eval_interval_steps > 0 and eval_episodes > 0:
        _flag_store_true(args, "use_eval", True)
        args += ["--eval_interval", str(eval_interval_steps)]
        args += ["--eval_episodes", str(eval_episodes)]

    return args


def _write_run_snapshot(
    run_dir: Path,
    config_path: Path,
    args: list[str],
    *,
    effective_config: Dict[str, Any] | None = None,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    config_dst = run_dir / "config.yaml"
    if config_dst.exists():
        config_dst = run_dir / f"config_{timestamp}.yaml"
    try:
        if effective_config is None:
            shutil.copy2(config_path, config_dst)
        else:
            with config_dst.open("w", encoding="utf-8") as f:
                yaml.safe_dump(effective_config, f, sort_keys=False)
    except FileNotFoundError:
        config_dst = None

    args_dst = run_dir / "args.json"
    if args_dst.exists():
        args_dst = run_dir / f"args_{timestamp}.json"

    args_payload = {"argv": args, "config_path": str(config_path)}
    try:
        from onpolicy.config import get_config
        parser = get_config()
        env_name = None
        if "--env_name" in args:
            idx = args.index("--env_name")
            if idx + 1 < len(args):
                env_name = args[idx + 1]
        if env_name == "Football":
            from onpolicy.scripts.train import train_football
            all_args = train_football.parse_args(args, parser)
        else:
            from onpolicy.scripts.train import train_smac
            all_args = train_smac.parse_args(args, parser)
        args_payload["parsed"] = vars(all_args)
    except Exception:
        pass

    with args_dst.open("w", encoding="utf-8") as f:
        json.dump(args_payload, f, ensure_ascii=False, indent=2)

    try:
        log_path = run_dir / "train.log"
        meta = {
            "time": time.time(),
            "phase": "meta",
            "config_path": str(config_path),
            "config_snapshot": str(config_dst) if config_dst is not None else None,
            "args_snapshot": str(args_dst),
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(meta, ensure_ascii=False) + "\n")
    except Exception:
        pass


def run_onpolicy_smac(cfg: Dict[str, Any], *, config_path: Path, run_dir: Path) -> None:
    """Run the upstream on-policy SMAC trainer (external/on-policy).

    This is intended for paper baselines: algorithm/runtime is the official implementation,
    while we only inject output directory + JSON-lines logging for compatibility.
    """
    external_root = _external_onpolicy_root()
    sys.path.insert(0, str(external_root))

    os.environ["ONPOLICY_RUN_DIR"] = str(run_dir)
    os.environ.setdefault("ONPOLICY_JSON_LOG", "1")
    env_cfg = cfg.get("env") or {}
    os.environ["ONPOLICY_OBS_NOISE_STD"] = str(float(env_cfg.get("obs_noise_std", 0.0)))
    os.environ["ONPOLICY_PACKET_DROP_PROB"] = str(float(env_cfg.get("packet_drop_prob", 0.0)))
    os.environ["ONPOLICY_MALICIOUS_AGENT_PROB"] = str(float(env_cfg.get("malicious_agent_prob", 0.0)))
    os.environ["ONPOLICY_MALICIOUS_OBS_NOISE_SCALE"] = str(float(env_cfg.get("malicious_obs_noise_scale", 3.0)))
    os.environ["ONPOLICY_MALICIOUS_OBS_MODE"] = str(env_cfg.get("malicious_obs_mode", "replace"))
    os.environ["ONPOLICY_NOISE_WARMUP_STEPS"] = str(int(env_cfg.get("noise_warmup_steps", 0)))
    os.environ["ONPOLICY_COMM_NOISE_STD"] = str(float(env_cfg.get("comm_noise_std", 0.0)))
    os.environ["ONPOLICY_COMM_PACKET_DROP_PROB"] = str(float(env_cfg.get("comm_packet_drop_prob", 0.0)))
    os.environ["ONPOLICY_COMM_MALICIOUS_AGENT_PROB"] = str(float(env_cfg.get("comm_malicious_agent_prob", 0.0)))
    os.environ["ONPOLICY_COMM_MALICIOUS_NOISE_SCALE"] = str(float(env_cfg.get("comm_malicious_noise_scale", 3.0)))
    os.environ["ONPOLICY_COMM_MALICIOUS_MODE"] = str(env_cfg.get("comm_malicious_mode", "bernoulli"))
    os.environ["ONPOLICY_COMM_MALICIOUS_FIXED_AGENT_ID"] = str(int(env_cfg.get("comm_malicious_fixed_agent_id", 0)))
    os.environ["ONPOLICY_COMM_ATTACK_ENABLE"] = str(bool(env_cfg.get("comm_attack_enable", False))).lower()
    os.environ["ONPOLICY_COMM_ATTACK_DROP_PROB"] = str(float(env_cfg.get("comm_attack_drop_prob", 0.0)))
    os.environ["ONPOLICY_COMM_ATTACK_STALE_PROB"] = str(float(env_cfg.get("comm_attack_stale_prob", 0.0)))
    os.environ["ONPOLICY_COMM_ATTACK_STALE_STEPS"] = str(int(env_cfg.get("comm_attack_stale_steps", 1)))
    os.environ["ONPOLICY_COMM_ATTACK_SCOPE"] = str(env_cfg.get("comm_attack_scope", "sender"))
    os.environ["ONPOLICY_CRITIC_INFO_ATTACK_ENABLE"] = str(bool(env_cfg.get("critic_info_attack_enable", False))).lower()
    os.environ["ONPOLICY_CRITIC_INFO_ATTACK_MODE"] = str(env_cfg.get("critic_info_attack_mode", "full"))
    os.environ["ONPOLICY_CRITIC_INFO_DROP_PROB"] = str(float(env_cfg.get("critic_info_drop_prob", 0.0)))
    os.environ["ONPOLICY_CRITIC_INFO_STALE_PROB"] = str(float(env_cfg.get("critic_info_stale_prob", 0.0)))
    os.environ["ONPOLICY_CRITIC_INFO_STALE_STEPS"] = str(int(env_cfg.get("critic_info_stale_steps", 1)))
    os.environ["ONPOLICY_CRITIC_INFO_STALE_STEPS_CHOICES"] = _serialize_int_list(env_cfg.get("critic_info_stale_steps_choices"))
    os.environ["ONPOLICY_REWARD_MULT"] = str(float(env_cfg.get("reward_scale", 1.0)))

    args = build_onpolicy_smac_args(cfg, config_path=config_path)

    _write_run_snapshot(run_dir, config_path, args, effective_config=cfg)

    from onpolicy.scripts.train import train_smac

    train_smac.main(args)


def run_onpolicy_football(cfg: Dict[str, Any], *, config_path: Path, run_dir: Path) -> None:
    external_root = _external_onpolicy_root()
    sys.path.insert(0, str(external_root))

    os.environ["ONPOLICY_RUN_DIR"] = str(run_dir)
    os.environ.setdefault("ONPOLICY_JSON_LOG", "1")
    env_cfg = cfg.get("env") or {}
    os.environ["ONPOLICY_OBS_NOISE_STD"] = str(float(env_cfg.get("obs_noise_std", 0.0)))
    os.environ["ONPOLICY_PACKET_DROP_PROB"] = str(float(env_cfg.get("packet_drop_prob", 0.0)))
    os.environ["ONPOLICY_MALICIOUS_AGENT_PROB"] = str(float(env_cfg.get("malicious_agent_prob", 0.0)))
    os.environ["ONPOLICY_MALICIOUS_OBS_NOISE_SCALE"] = str(float(env_cfg.get("malicious_obs_noise_scale", 3.0)))
    os.environ["ONPOLICY_MALICIOUS_OBS_MODE"] = str(env_cfg.get("malicious_obs_mode", "replace"))
    os.environ["ONPOLICY_NOISE_WARMUP_STEPS"] = str(int(env_cfg.get("noise_warmup_steps", 0)))
    os.environ["ONPOLICY_COMM_NOISE_STD"] = str(float(env_cfg.get("comm_noise_std", 0.0)))
    os.environ["ONPOLICY_COMM_PACKET_DROP_PROB"] = str(float(env_cfg.get("comm_packet_drop_prob", 0.0)))
    os.environ["ONPOLICY_COMM_MALICIOUS_AGENT_PROB"] = str(float(env_cfg.get("comm_malicious_agent_prob", 0.0)))
    os.environ["ONPOLICY_COMM_MALICIOUS_NOISE_SCALE"] = str(float(env_cfg.get("comm_malicious_noise_scale", 3.0)))
    os.environ["ONPOLICY_COMM_MALICIOUS_MODE"] = str(env_cfg.get("comm_malicious_mode", "bernoulli"))
    os.environ["ONPOLICY_COMM_MALICIOUS_FIXED_AGENT_ID"] = str(int(env_cfg.get("comm_malicious_fixed_agent_id", 0)))
    os.environ["ONPOLICY_COMM_ATTACK_ENABLE"] = str(bool(env_cfg.get("comm_attack_enable", False))).lower()
    os.environ["ONPOLICY_COMM_ATTACK_DROP_PROB"] = str(float(env_cfg.get("comm_attack_drop_prob", 0.0)))
    os.environ["ONPOLICY_COMM_ATTACK_STALE_PROB"] = str(float(env_cfg.get("comm_attack_stale_prob", 0.0)))
    os.environ["ONPOLICY_COMM_ATTACK_STALE_STEPS"] = str(int(env_cfg.get("comm_attack_stale_steps", 1)))
    os.environ["ONPOLICY_COMM_ATTACK_SCOPE"] = str(env_cfg.get("comm_attack_scope", "sender"))
    os.environ["ONPOLICY_CRITIC_INFO_ATTACK_ENABLE"] = str(bool(env_cfg.get("critic_info_attack_enable", False))).lower()
    os.environ["ONPOLICY_CRITIC_INFO_ATTACK_MODE"] = str(env_cfg.get("critic_info_attack_mode", "full"))
    os.environ["ONPOLICY_CRITIC_INFO_DROP_PROB"] = str(float(env_cfg.get("critic_info_drop_prob", 0.0)))
    os.environ["ONPOLICY_CRITIC_INFO_STALE_PROB"] = str(float(env_cfg.get("critic_info_stale_prob", 0.0)))
    os.environ["ONPOLICY_CRITIC_INFO_STALE_STEPS"] = str(int(env_cfg.get("critic_info_stale_steps", 1)))
    os.environ["ONPOLICY_CRITIC_INFO_STALE_STEPS_CHOICES"] = _serialize_int_list(env_cfg.get("critic_info_stale_steps_choices"))
    os.environ["ONPOLICY_REWARD_MULT"] = str(float(env_cfg.get("reward_scale", 1.0)))

    args = build_onpolicy_football_args(cfg, config_path=config_path)

    _write_run_snapshot(run_dir, config_path, args, effective_config=cfg)

    from onpolicy.scripts.train import train_football

    train_football.main(args)
