import time
import os
import json
from pathlib import Path
import numpy as np
from functools import reduce
import torch
from robust_comm_attack import (
    EpisodeAttackMixConfig,
    MIXED_ADAPTIVE_ATTACK_TRAINING_MODE,
    sample_budgeted_mask,
    sample_disjoint_budgeted_masks,
    sample_episode_attack_profiles,
    sample_episode_attack_scales,
)
try:
    import wandb  # type: ignore
except ImportError:  # pragma: no cover
    wandb = None
from src.vita.components.distributed_sender_summary import (
    DistributedSenderSummaryConfig,
    aggregate_distributed_sender_summary,
)
from src.vita.components.shared_message_attack import (
    REALISTIC_HETEROGENEOUS_PROTOCOL_V1,
    SHARED_ATTACK_PROTOCOL_V1,
    SHARED_ATTACK_PROTOCOL_V2,
    SHARED_RELATIVE_RANDOM_PROTOCOL_V1,
    sample_unit_directions_numpy,
    validate_shared_attack_config,
)
from onpolicy.runner.shared.base_runner import Runner

def _t2n(x):
    return x.detach().cpu().numpy()

def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None:
        return float(default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)

def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return int(default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)

def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return default if value is None else str(value)


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}

class SMACRunner(Runner):
    """Runner class to perform training, evaluation. and data collection for SMAC. See parent class for details."""
    def __init__(self, config):
        super(SMACRunner, self).__init__(config)
        self._vita_positions = None
        self._vita_positions_ready = None
        self._vita_alive = None
        self._vita_comm_rng = None
        self._vita_comm_noise_std = 0.0
        self._vita_comm_drop_prob = 0.0
        self._vita_comm_malicious_prob = 0.0
        self._vita_comm_malicious_noise_scale = 3.0
        self._vita_comm_malicious_mode = "bernoulli"
        self._vita_comm_malicious_fixed_agent_id = 0
        self._vita_comm_malicious_senders = None
        self._vita_latent_dim = 64
        self._vita_comm_attack_enable = False
        self._vita_comm_attack_drop_prob = 0.0
        self._vita_comm_attack_stale_prob = 0.0
        self._vita_comm_attack_stale_steps = 1
        self._vita_comm_attack_scope = "sender"
        self._vita_train_context_history = []
        self._vita_eval_context_history = []
        self._vita_best_eval_debug_score = -1.0
        self._vita_joint_train_rng = None
        self._vita_joint_eval_rng = None
        self._vita_node_attack_senders = None
        self._vita_attack_mix_config = EpisodeAttackMixConfig()
        self._vita_train_attack_scales = None
        self._vita_train_attack_epsilons = None
        self._vita_train_attack_adaptive = None
        self._vita_eval_attack_scales = None
        self._vita_node_attack_enable = False
        self._vita_node_attack_budget = 0.0
        self._vita_edge_attack_enable = False
        self._vita_edge_attack_drop_budget = 0.0
        self._vita_edge_attack_stale_budget = 0.0
        self._vita_edge_attack_perturb_budget = 0.0
        self._vita_edge_attack_perturb_scale = 0.0
        self._vita_joint_attack_protocol = "legacy"
        self._vita_shared_attack_operator = "norm_bounded_random"
        self._vita_shared_attack_epsilon = 0.25
        self._vita_temporal_reputation_enable = False
        self._vita_sender_reputation_mode = "legacy"
        self._vita_reputation_initial = 0.2
        self._vita_reputation_stay_attacked = 0.98
        self._vita_reputation_attack_onset = 0.005
        self._vita_train_sender_reputation = None
        self._vita_eval_sender_reputation = None
        self._vita_online_attribution_enable = False
        self._vita_online_summary_confidence_reports = 3
        self._vita_train_online_predictor_hidden = None
        self._vita_train_online_predictor_last = None
        self._vita_train_online_predictor_available = None
        self._vita_train_online_report_score = None
        self._vita_train_online_report_available = None
        self._vita_train_online_summary_bytes = 0.0
        self._vita_train_online_summary_steps = 0
        self._vita_eval_online_predictor_hidden = None
        self._vita_eval_online_predictor_last = None
        self._vita_eval_online_predictor_available = None
        self._vita_eval_online_report_score = None
        self._vita_eval_online_report_available = None
        self._vita_eval_online_summary_bytes = 0.0
        self._vita_eval_online_summary_steps = 0

        if self._uses_neighbor_comm():
            seed = int(getattr(self.all_args, "seed", 0))
            self._vita_comm_rng = np.random.RandomState(seed)
            self._vita_joint_train_rng = np.random.RandomState(seed + 3907)
            self._vita_joint_eval_rng = np.random.RandomState(seed + 104729)
            self._vita_comm_noise_std = _env_float("ONPOLICY_COMM_NOISE_STD", 0.0)
            self._vita_comm_drop_prob = _env_float("ONPOLICY_COMM_PACKET_DROP_PROB", 0.0)
            self._vita_comm_malicious_prob = _env_float("ONPOLICY_COMM_MALICIOUS_AGENT_PROB", 0.0)
            self._vita_comm_malicious_noise_scale = _env_float("ONPOLICY_COMM_MALICIOUS_NOISE_SCALE", 3.0)
            self._vita_comm_malicious_mode = _env_str("ONPOLICY_COMM_MALICIOUS_MODE", "bernoulli").strip().lower()
            self._vita_comm_malicious_fixed_agent_id = _env_int("ONPOLICY_COMM_MALICIOUS_FIXED_AGENT_ID", 0)
            self._vita_latent_dim = int(getattr(self.all_args, "vita_latent_dim", 64) or 64)
            self._vita_comm_attack_enable = _env_bool("ONPOLICY_COMM_ATTACK_ENABLE", False)
            self._vita_comm_attack_drop_prob = _env_float("ONPOLICY_COMM_ATTACK_DROP_PROB", 0.0)
            self._vita_comm_attack_stale_prob = _env_float("ONPOLICY_COMM_ATTACK_STALE_PROB", 0.0)
            self._vita_comm_attack_stale_steps = max(1, _env_int("ONPOLICY_COMM_ATTACK_STALE_STEPS", 1))
            self._vita_comm_attack_scope = _env_str("ONPOLICY_COMM_ATTACK_SCOPE", "sender").strip().lower() or "sender"
            self._vita_node_attack_enable = bool(getattr(self.all_args, "vita_enable_node_attack", False))
            self._vita_node_attack_budget = float(
                np.clip(getattr(self.all_args, "vita_node_attack_budget", 0.0), 0.0, 1.0)
            )
            self._vita_edge_attack_enable = bool(getattr(self.all_args, "vita_enable_edge_attack", False))
            self._vita_edge_attack_drop_budget = float(
                np.clip(getattr(self.all_args, "vita_edge_attack_drop_budget", 0.0), 0.0, 1.0)
            )
            self._vita_edge_attack_stale_budget = float(
                np.clip(getattr(self.all_args, "vita_edge_attack_stale_budget", 0.0), 0.0, 1.0)
            )
            self._vita_edge_attack_perturb_budget = float(
                np.clip(getattr(self.all_args, "vita_edge_attack_perturb_budget", 0.0), 0.0, 1.0)
            )
            self._vita_edge_attack_perturb_scale = float(
                max(0.0, getattr(self.all_args, "vita_edge_attack_perturb_scale", 0.0))
            )
            self._vita_attack_mix_config = EpisodeAttackMixConfig(
                mode=getattr(self.all_args, "vita_attack_training_mode", "fixed"),
                clean_episode_prob=getattr(self.all_args, "vita_attack_clean_episode_prob", 0.0),
                scale_min=getattr(self.all_args, "vita_attack_scale_min", 1.0),
                scale_max=getattr(self.all_args, "vita_attack_scale_max", 1.0),
                adaptive_fraction=getattr(self.all_args, "vita_attack_adaptive_fraction", 0.5),
                relative_epsilon_min=getattr(self.all_args, "vita_attack_epsilon_min", 0.4),
                relative_epsilon_max=getattr(self.all_args, "vita_attack_epsilon_max", 0.8),
            )
            self._vita_joint_attack_protocol, self._vita_shared_attack_operator = validate_shared_attack_config(
                getattr(self.all_args, "vita_joint_attack_protocol", "legacy"),
                getattr(self.all_args, "vita_shared_attack_operator", "norm_bounded_random"),
            )
            self._vita_shared_attack_epsilon = float(
                max(0.0, getattr(self.all_args, "vita_shared_attack_epsilon", 0.25))
            )
            if self._vita_attack_mix_config.mode == MIXED_ADAPTIVE_ATTACK_TRAINING_MODE:
                if self.algorithm_name != "rvita" or self._vita_joint_attack_protocol != SHARED_RELATIVE_RANDOM_PROTOCOL_V1 or self._vita_shared_attack_operator != "norm_bounded_random":
                    raise ValueError("mixed_adaptive requires rvita and shared_relative_random_v1 with norm_bounded_random")
                if bool(getattr(self.all_args, "vita_enable_online_spatiotemporal_attribution", False)):
                    raise ValueError("mixed_adaptive is not compatible with online attribution context")
            if self._vita_joint_attack_protocol in {
                SHARED_ATTACK_PROTOCOL_V1,
                SHARED_ATTACK_PROTOCOL_V2,
                SHARED_RELATIVE_RANDOM_PROTOCOL_V1,
                REALISTIC_HETEROGENEOUS_PROTOCOL_V1,
            } and self.algorithm_name not in {"rvita", "rtarmac"}:
                raise NotImplementedError(
                    "shared attack protocols require a neighbor-communication policy."
                )
            requested_reputation_mode = str(
                getattr(self.all_args, "vita_sender_reputation_mode", "legacy")
            ).strip().lower()
            valid_reputation_modes = {"legacy", "temporal", "instant", "off"}
            if requested_reputation_mode not in valid_reputation_modes:
                raise ValueError(
                    f"Unsupported VITA sender reputation mode {requested_reputation_mode!r}"
                )
            legacy_temporal_enable = bool(
                getattr(self.all_args, "vita_enable_temporal_sender_reputation", False)
            )
            self._vita_sender_reputation_mode = (
                "temporal" if requested_reputation_mode == "legacy" and legacy_temporal_enable
                else requested_reputation_mode
            )
            self._vita_temporal_reputation_enable = bool(
                self.algorithm_name == "rvita" and self._vita_sender_reputation_mode == "temporal"
            )
            self._vita_reputation_initial = float(
                np.clip(getattr(self.all_args, "vita_reputation_initial_attack_prob", 0.2), 1e-5, 1.0 - 1e-5)
            )
            self._vita_reputation_stay_attacked = float(
                np.clip(getattr(self.all_args, "vita_reputation_stay_attacked_prob", 0.98), 0.0, 1.0)
            )
            self._vita_reputation_attack_onset = float(
                np.clip(getattr(self.all_args, "vita_reputation_attack_onset_prob", 0.005), 0.0, 1.0)
            )
            self._vita_online_attribution_enable = bool(
                self.algorithm_name == "rvita"
                and getattr(
                    self.all_args,
                    "vita_enable_online_spatiotemporal_attribution",
                    False,
                )
            )
            self._vita_online_summary_confidence_reports = max(
                1,
                int(
                    getattr(
                        self.all_args,
                        "vita_online_summary_confidence_reports",
                        3,
                    )
                ),
            )
            if self._vita_online_attribution_enable and self._vita_joint_attack_protocol != SHARED_ATTACK_PROTOCOL_V2:
                raise ValueError("Online summary routing requires shared_operator_v2.")
            if self._vita_node_attack_enable and self._vita_edge_attack_stale_budget > 0.0:
                raise NotImplementedError(
                    "The joint node-link protocol currently supports node corruption plus independent edge drop/content "
                    "corruption. Set vita_edge_attack_stale_budget=0 until stale labels are stored separately."
                )

    def _uses_neighbor_comm(self) -> bool:
        return self.algorithm_name in {"rvita", "rtarmac"}

    def _uses_vita_eval_debug(self) -> bool:
        return self.algorithm_name == "rvita"

    def _vita_split_act_debug(self, debug_dict, n_envs: int):
        if not debug_dict:
            return None
        total = int(n_envs) * int(self.num_agents)
        out = {}
        for key, value in debug_dict.items():
            arr = np.asarray(value)
            if arr.ndim < 1 or arr.shape[0] != total:
                continue
            out[key] = arr.reshape(n_envs, self.num_agents, *arr.shape[1:])
        return out or None

    def _vita_masked_edge_mean(self, values, valid):
        values = np.asarray(values, dtype=np.float32)
        valid = np.asarray(valid, dtype=np.float32)
        if values.shape != valid.shape:
            return None
        denom = np.maximum(valid.sum(axis=0), 1e-6)
        return (values * valid).sum(axis=0) / denom

    @staticmethod
    def _vita_new_mechanism_eval_totals():
        return {
            "node_tp": 0.0,
            "node_fp": 0.0,
            "node_fn": 0.0,
            "node_count": 0.0,
            "edge_tp": 0.0,
            "edge_fp": 0.0,
            "edge_fn": 0.0,
            "edge_count": 0.0,
            "clean_count": 0.0,
            "clean_final_contribution_sum": 0.0,
            "node_attack_count": 0.0,
            "node_attack_final_contribution_sum": 0.0,
            "recoverable_link_count": 0.0,
            "recoverable_link_final_contribution_sum": 0.0,
        }

    @staticmethod
    def _vita_accumulate_binary_confusion(totals, prefix, scores, targets, valid) -> None:
        valid = np.asarray(valid, dtype=bool)
        predictions = np.asarray(scores, dtype=np.float64) > 0.5
        positives = np.asarray(targets, dtype=np.float64) > 0.5
        totals[f"{prefix}_tp"] += float(np.count_nonzero(valid & predictions & positives))
        totals[f"{prefix}_fp"] += float(np.count_nonzero(valid & predictions & ~positives))
        totals[f"{prefix}_fn"] += float(np.count_nonzero(valid & ~predictions & positives))
        totals[f"{prefix}_count"] += float(np.count_nonzero(valid))

    def _vita_accumulate_mechanism_eval(self, totals, debug_dict) -> None:
        required = {
            "node_attack_mask",
            "node_attack_posterior",
            "edge_malicious_prob",
            "edge_drop_mask",
            "edge_corrupt_mask",
            "edge_sender_mask",
            "edge_final_contribution",
        }
        if not required.issubset(debug_dict):
            return

        arrays = {
            key: np.asarray(debug_dict[key], dtype=np.float64)
            for key in required
        }
        reference_shape = arrays["edge_sender_mask"].shape
        if any(value.shape != reference_shape for value in arrays.values()):
            return

        sender = np.clip(arrays["edge_sender_mask"], 0.0, 1.0)
        node_attack = np.clip(arrays["node_attack_mask"], 0.0, 1.0)
        edge_drop = np.clip(arrays["edge_drop_mask"], 0.0, 1.0)
        edge_corrupt = np.clip(arrays["edge_corrupt_mask"], 0.0, 1.0)
        node_risk = np.nan_to_num(
            arrays["node_attack_posterior"], nan=0.0, posinf=1.0, neginf=0.0
        )
        edge_risk = np.nan_to_num(
            arrays["edge_malicious_prob"], nan=0.0, posinf=1.0, neginf=0.0
        )
        final_contribution = np.clip(
            np.nan_to_num(arrays["edge_final_contribution"], nan=0.0), 0.0, 1.0
        )

        received_valid = (sender > 0.5) & (edge_drop <= 0.5)
        self._vita_accumulate_binary_confusion(
            totals, "node", node_risk, node_attack, received_valid
        )
        self._vita_accumulate_binary_confusion(
            totals, "edge", edge_risk, edge_corrupt, received_valid
        )

        sender_valid = sender > 0.5
        clean = (
            sender_valid
            & (node_attack <= 0.5)
            & (edge_drop <= 0.5)
            & (edge_corrupt <= 0.5)
        )
        pure_node_attack = (
            sender_valid
            & (node_attack > 0.5)
            & (edge_drop <= 0.5)
            & (edge_corrupt <= 0.5)
        )
        recoverable_link = (
            sender_valid
            & (node_attack <= 0.5)
            & ((edge_drop > 0.5) | (edge_corrupt > 0.5))
        )
        for name, mask in (
            ("clean", clean),
            ("node_attack", pure_node_attack),
            ("recoverable_link", recoverable_link),
        ):
            totals[f"{name}_count"] += float(np.count_nonzero(mask))
            totals[f"{name}_final_contribution_sum"] += float(
                final_contribution[mask].sum()
            )

    @staticmethod
    def _vita_mechanism_eval_summary(totals, recovery_summary):
        def _f1(prefix):
            tp = float(totals[f"{prefix}_tp"])
            fp = float(totals[f"{prefix}_fp"])
            fn = float(totals[f"{prefix}_fn"])
            precision = tp / (tp + fp) if tp + fp > 0.0 else 0.0
            recall = tp / (tp + fn) if tp + fn > 0.0 else 0.0
            return (
                2.0 * precision * recall / (precision + recall)
                if precision + recall > 0.0
                else 0.0
            )

        def _mean(sum_key, count_key):
            count = float(totals[count_key])
            return float(totals[sum_key]) / count if count > 0.0 else 0.0

        def _gain(corrupted_key, recovered_key, count_key):
            if float(recovery_summary.get(count_key, 0.0)) <= 0.0:
                return 0.0
            corrupted = float(recovery_summary.get(corrupted_key, 0.0))
            recovered = float(recovery_summary.get(recovered_key, 0.0))
            return 1.0 - recovered / max(corrupted, 1e-12)

        return {
            "eval_mechanism_node_f1": _f1("node"),
            "eval_mechanism_edge_content_f1": _f1("edge"),
            "eval_mechanism_clean_final_contribution": _mean(
                "clean_final_contribution_sum", "clean_count"
            ),
            "eval_mechanism_node_attack_final_contribution": _mean(
                "node_attack_final_contribution_sum", "node_attack_count"
            ),
            "eval_mechanism_recoverable_link_final_contribution": _mean(
                "recoverable_link_final_contribution_sum", "recoverable_link_count"
            ),
            "eval_mechanism_drop_recovery_gain": _gain(
                "eval_drop_corrupted_error",
                "eval_drop_recovery_error",
                "eval_drop_recoverable_edge_count",
            ),
            "eval_mechanism_perturb_recovery_gain": _gain(
                "eval_perturb_corrupted_error",
                "eval_perturb_recovery_error",
                "eval_perturb_recoverable_edge_count",
            ),
            "eval_mechanism_node_edge_count": float(totals["node_count"]),
            "eval_mechanism_link_content_edge_count": float(totals["edge_count"]),
            "eval_mechanism_clean_edge_count": float(totals["clean_count"]),
            "eval_mechanism_node_attack_edge_count": float(totals["node_attack_count"]),
            "eval_mechanism_recoverable_link_edge_count": float(
                totals["recoverable_link_count"]
            ),
        }

    def _vita_accumulate_recovery_eval(self, totals, debug_dict) -> None:
        required = {
            "recovery_diagnostic_mask",
            "recovery_per_edge_error",
            "corrupted_recovery_per_edge_error",
            "recovery_cosine_similarity_per_edge",
            "repair_alpha",
            "edge_sender_mask",
        }
        if not required.issubset(debug_dict):
            return
        diagnostic = np.asarray(debug_dict["recovery_diagnostic_mask"], dtype=np.float64)
        recovery_error = np.asarray(debug_dict["recovery_per_edge_error"], dtype=np.float64)
        corrupted_error = np.asarray(
            debug_dict["corrupted_recovery_per_edge_error"], dtype=np.float64
        )
        cosine = np.asarray(
            debug_dict["recovery_cosine_similarity_per_edge"], dtype=np.float64
        )
        repair_alpha = np.asarray(debug_dict["repair_alpha"], dtype=np.float64)
        sender_mask = np.asarray(debug_dict["edge_sender_mask"], dtype=np.float64)
        edge_drop = np.asarray(
            debug_dict.get("edge_drop_mask", np.zeros_like(diagnostic)),
            dtype=np.float64,
        )
        edge_corrupt = np.asarray(
            debug_dict.get("edge_corrupt_mask", np.zeros_like(diagnostic)),
            dtype=np.float64,
        )
        node_attack = np.asarray(
            debug_dict.get("node_attack_mask", np.zeros_like(diagnostic)),
            dtype=np.float64,
        )
        attention = np.asarray(
            debug_dict.get("edge_attention_weight", np.zeros_like(diagnostic)),
            dtype=np.float64,
        )
        value_contribution = np.asarray(
            debug_dict.get("edge_value_contribution", np.zeros_like(diagnostic)),
            dtype=np.float64,
        )
        if not (
            diagnostic.shape
            == recovery_error.shape
            == corrupted_error.shape
            == cosine.shape
            == repair_alpha.shape
            == sender_mask.shape
        ):
            return

        extra_arrays = (edge_drop, edge_corrupt, node_attack, attention, value_contribution)
        if any(value.shape != diagnostic.shape for value in extra_arrays):
            return

        diagnostic = np.clip(diagnostic, 0.0, 1.0)
        sender_mask = np.clip(sender_mask, 0.0, 1.0)
        edge_drop = np.clip(edge_drop, 0.0, 1.0)
        edge_corrupt = np.clip(edge_corrupt, 0.0, 1.0)
        node_attack = np.clip(node_attack, 0.0, 1.0)
        attention = np.clip(attention, 0.0, 1.0)
        value_contribution = np.maximum(value_contribution, 0.0)
        activation = np.clip(repair_alpha, 0.0, 1.0) * sender_mask
        drop_diagnostic = diagnostic * edge_drop
        perturb_diagnostic = diagnostic * edge_corrupt * (1.0 - edge_drop)
        link_attack = np.maximum(edge_drop, edge_corrupt)
        clean_diagnostic = (1.0 - node_attack) * (1.0 - link_attack) * sender_mask
        totals["diagnostic_count"] += float(diagnostic.sum())
        totals["recovery_error_sum"] += float((recovery_error * diagnostic).sum())
        totals["corrupted_error_sum"] += float((corrupted_error * diagnostic).sum())
        totals["cosine_sum"] += float((cosine * diagnostic).sum())
        totals["sender_count"] += float(sender_mask.sum())
        totals["activation_mass"] += float(activation.sum())
        totals["recoverable_activation_mass"] += float((activation * diagnostic).sum())
        totals["drop_count"] += float(drop_diagnostic.sum())
        totals["drop_recovery_error_sum"] += float((recovery_error * drop_diagnostic).sum())
        totals["drop_corrupted_error_sum"] += float((corrupted_error * drop_diagnostic).sum())
        totals["perturb_count"] += float(perturb_diagnostic.sum())
        totals["perturb_recovery_error_sum"] += float((recovery_error * perturb_diagnostic).sum())
        totals["perturb_corrupted_error_sum"] += float((corrupted_error * perturb_diagnostic).sum())
        valid_receivers = (sender_mask.sum(axis=-2) > 0.0).astype(np.float64)
        totals["receiver_count"] += float(valid_receivers.sum())
        totals["recovery_attention_mass_sum"] += float((attention * diagnostic).sum())
        totals["drop_attention_mass_sum"] += float((attention * drop_diagnostic).sum())
        totals["perturb_attention_mass_sum"] += float((attention * perturb_diagnostic).sum())
        totals["clean_attention_mass_sum"] += float((attention * clean_diagnostic).sum())
        totals["attention_entropy_sum"] += float(
            (-(attention * np.log(np.maximum(attention, 1e-12))).sum(axis=-2) * valid_receivers).sum()
        )
        totals["recovery_value_contribution_sum"] += float(
            (value_contribution * diagnostic).sum()
        )
        totals["clean_count"] += float(clean_diagnostic.sum())
        totals["clean_value_contribution_sum"] += float(
            (value_contribution * clean_diagnostic).sum()
        )
        action_metrics = {
            "recovery_content_attention_l1_per_receiver": "content_attention_l1_sum",
            "recovery_content_action_kl": "content_action_kl_sum",
            "recovery_content_action_flip": "content_action_flip_sum",
            "recovery_content_comm_delta_norm": "content_comm_delta_norm_sum",
        }
        totals["action_diagnostic_count"] += float(valid_receivers.sum())
        for debug_key, total_key in action_metrics.items():
            if debug_key not in debug_dict:
                continue
            values = np.asarray(debug_dict[debug_key], dtype=np.float64)
            if values.shape != valid_receivers.shape:
                continue
            totals[total_key] += float((values * valid_receivers).sum())

    @staticmethod
    def _vita_recovery_eval_summary(totals):
        diagnostic_count = max(float(totals["diagnostic_count"]), 0.0)
        sender_count = max(float(totals["sender_count"]), 0.0)
        activation_mass = max(float(totals["activation_mass"]), 0.0)
        drop_count = max(float(totals["drop_count"]), 0.0)
        perturb_count = max(float(totals["perturb_count"]), 0.0)
        receiver_count = max(float(totals["receiver_count"]), 0.0)
        clean_count = max(float(totals["clean_count"]), 0.0)
        action_count = max(float(totals["action_diagnostic_count"]), 0.0)
        recovery_error = (
            float(totals["recovery_error_sum"]) / diagnostic_count
            if diagnostic_count > 0.0
            else 0.0
        )
        corrupted_error = (
            float(totals["corrupted_error_sum"]) / diagnostic_count
            if diagnostic_count > 0.0
            else 0.0
        )
        activation_precision = (
            float(totals["recoverable_activation_mass"]) / activation_mass
            if activation_mass > 0.0
            else 0.0
        )
        return {
            "eval_recovery_error": recovery_error,
            "eval_corrupted_recovery_error": corrupted_error,
            "eval_recovery_normalized_gain": (
                1.0 - recovery_error / max(corrupted_error, 1e-12)
                if diagnostic_count > 0.0
                else 0.0
            ),
            "eval_recovery_cosine_similarity": (
                float(totals["cosine_sum"]) / diagnostic_count
                if diagnostic_count > 0.0
                else 0.0
            ),
            "eval_recovery_active_ratio": (
                activation_mass / sender_count if sender_count > 0.0 else 0.0
            ),
            "eval_recovery_activation_precision": activation_precision,
            "eval_recovery_false_activation_ratio": (
                1.0 - activation_precision if activation_mass > 0.0 else 0.0
            ),
            "eval_recoverable_edge_count": diagnostic_count,
            "eval_drop_recovery_error": (
                float(totals["drop_recovery_error_sum"]) / drop_count
                if drop_count > 0.0 else 0.0
            ),
            "eval_drop_corrupted_error": (
                float(totals["drop_corrupted_error_sum"]) / drop_count
                if drop_count > 0.0 else 0.0
            ),
            "eval_drop_recoverable_edge_count": drop_count,
            "eval_perturb_recovery_error": (
                float(totals["perturb_recovery_error_sum"]) / perturb_count
                if perturb_count > 0.0 else 0.0
            ),
            "eval_perturb_corrupted_error": (
                float(totals["perturb_corrupted_error_sum"]) / perturb_count
                if perturb_count > 0.0 else 0.0
            ),
            "eval_perturb_recoverable_edge_count": perturb_count,
            "eval_recovery_attention_mass": (
                float(totals["recovery_attention_mass_sum"]) / receiver_count
                if receiver_count > 0.0 else 0.0
            ),
            "eval_drop_attention_mass": (
                float(totals["drop_attention_mass_sum"]) / receiver_count
                if receiver_count > 0.0 else 0.0
            ),
            "eval_perturb_attention_mass": (
                float(totals["perturb_attention_mass_sum"]) / receiver_count
                if receiver_count > 0.0 else 0.0
            ),
            "eval_clean_attention_mass": (
                float(totals["clean_attention_mass_sum"]) / receiver_count
                if receiver_count > 0.0 else 0.0
            ),
            "eval_attention_entropy": (
                float(totals["attention_entropy_sum"]) / receiver_count
                if receiver_count > 0.0 else 0.0
            ),
            "eval_recovery_value_contribution": (
                float(totals["recovery_value_contribution_sum"]) / diagnostic_count
                if diagnostic_count > 0.0 else 0.0
            ),
            "eval_clean_value_contribution": (
                float(totals["clean_value_contribution_sum"]) / clean_count
                if clean_count > 0.0 else 0.0
            ),
            "eval_recovery_content_attention_l1": (
                float(totals["content_attention_l1_sum"]) / action_count
                if action_count > 0.0 else 0.0
            ),
            "eval_recovery_content_action_kl": (
                float(totals["content_action_kl_sum"]) / action_count
                if action_count > 0.0 else 0.0
            ),
            "eval_recovery_content_action_flip_rate": (
                float(totals["content_action_flip_sum"]) / action_count
                if action_count > 0.0 else 0.0
            ),
            "eval_recovery_content_comm_delta_norm": (
                float(totals["content_comm_delta_norm_sum"]) / action_count
                if action_count > 0.0 else 0.0
            ),
        }

    def _vita_save_eval_debug_episode(
        self,
        debug_steps,
        total_num_steps: int,
        eval_episode_idx: int,
        won: bool,
        eval_win_rate: float,
        *,
        tag: str,
    ):
        if not debug_steps:
            return None

        arrays = {}
        keys = sorted({key for step in debug_steps for key in step.keys()})
        for key in keys:
            arrays[key] = np.stack([np.asarray(step[key]) for step in debug_steps], axis=0)

        debug_dir = Path(self.run_dir) / "eval_debug"
        debug_dir.mkdir(parents=True, exist_ok=True)

        npz_path = debug_dir / f"{tag}_eval_debug.npz"
        np.savez_compressed(npz_path, **arrays)

        valid = arrays.get("edge_valid_mask")
        summary = {
            "tag": str(tag),
            "update": int(total_num_steps // (self.episode_length * self.n_rollout_threads)),
            "total_env_steps": int(total_num_steps),
            "eval_episode_idx": int(eval_episode_idx),
            "won": bool(won),
            "eval_win_rate": float(eval_win_rate),
            "num_steps": int(len(debug_steps)),
            "keys": list(arrays.keys()),
            "npz_path": str(npz_path),
        }
        if valid is not None:
            valid_rate = np.asarray(valid, dtype=np.float32).mean(axis=0)
            summary["edge_valid_rate"] = valid_rate.squeeze(-1).tolist() if valid_rate.ndim >= 3 else valid_rate.tolist()
            for key in ("edge_reliability", "edge_allocation", "edge_utility", "edge_malicious_prob"):
                if key in arrays:
                    masked = self._vita_masked_edge_mean(arrays[key], valid)
                    if masked is not None:
                        summary[f"{key}_mean"] = masked.squeeze(-1).tolist() if masked.ndim >= 2 else masked.tolist()

        json_path = debug_dir / f"{tag}_eval_debug.json"
        json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return str(npz_path)

    def _vita_sample_comm_malicious_senders(self, n_envs: int, n_agents: int):
        if self._vita_comm_rng is None:
            return None
        prob = float(self._vita_comm_malicious_prob)
        if prob <= 0.0 or n_envs <= 0 or n_agents <= 0:
            return None
        prob = float(min(1.0, max(0.0, prob)))

        mode = str(getattr(self, "_vita_comm_malicious_mode", "bernoulli") or "bernoulli").strip().lower()
        if mode in {"fixed", "fixed_agent", "fixed_sender"}:
            agent_id = int(getattr(self, "_vita_comm_malicious_fixed_agent_id", 0))
            if agent_id < 0 or agent_id >= n_agents:
                agent_id = 0
            mask = np.zeros((n_envs, n_agents), dtype=bool)
            if prob >= 1.0:
                mask[:, agent_id] = True
            else:
                active = self._vita_comm_rng.rand(n_envs) < prob
                if active.any():
                    mask[active, agent_id] = True
            return mask

        if mode in {"one", "one_per_episode", "episode", "sample_one", "random_one"}:
            mask = np.zeros((n_envs, n_agents), dtype=bool)
            if prob >= 1.0:
                active = np.ones((n_envs,), dtype=bool)
            else:
                active = self._vita_comm_rng.rand(n_envs) < prob
            if active.any():
                env_sel = np.where(active)[0]
                agent_sel = self._vita_comm_rng.randint(0, n_agents, size=env_sel.size)
                mask[env_sel, agent_sel] = True
            return mask

        # Default: independent Bernoulli per sender.
        return (self._vita_comm_rng.rand(n_envs, n_agents) < prob)

    def _vita_get_env_malicious_mask(self, envs, *, allow_empty: bool = True):
        getter = getattr(envs, 'get_malicious_mask', None)
        if getter is None:
            return None
        try:
            mask = getter()
        except Exception:
            return None
        if mask is None:
            if not allow_empty:
                return None
            n_envs = int(getattr(envs, 'num_envs', 0) or 0)
            if n_envs <= 0:
                return None
            return np.zeros((n_envs, self.num_agents), dtype=bool)
        mask = np.asarray(mask)
        if mask.ndim == 1:
            mask = mask[None, :]
        return mask.astype(bool)

    def _vita_sync_comm_malicious_from_env(self, envs=None):
        envs = self.envs if envs is None else envs
        mask = self._vita_get_env_malicious_mask(envs, allow_empty=True)
        if mask is None:
            return False
        self._vita_comm_malicious_senders = self._vita_merge_comm_malicious_masks(
            self._vita_comm_malicious_senders, mask
        )
        return bool(np.asarray(mask, dtype=bool).any())

    def _vita_merge_comm_malicious_masks(self, sampled_mask, env_mask):
        if sampled_mask is None and env_mask is None:
            return None
        if sampled_mask is None:
            merged = np.asarray(env_mask, dtype=bool)
        elif env_mask is None:
            merged = np.asarray(sampled_mask, dtype=bool)
        else:
            merged = np.asarray(sampled_mask, dtype=bool) | np.asarray(env_mask, dtype=bool)
        if merged.ndim == 1:
            merged = merged[None, :]
        return merged.astype(bool, copy=False)

    def _vita_make_comm_malicious_senders(self, n_envs: int, *, env_mask=None):
        n_envs = int(max(0, n_envs))
        if n_envs <= 0:
            return None
        sampled = self._vita_sample_comm_malicious_senders(n_envs, self.num_agents)
        return self._vita_merge_comm_malicious_masks(sampled, env_mask)

    def _vita_joint_attack_rng(self, *, eval_mode: bool = False):
        return self._vita_joint_eval_rng if eval_mode else self._vita_joint_train_rng

    def _vita_sample_episode_attack_scales(self, n_envs: int):
        rng = self._vita_joint_attack_rng(eval_mode=False)
        if rng is None:
            return np.ones(int(n_envs), dtype=np.float32)
        return sample_episode_attack_scales(
            rng,
            int(n_envs),
            self._vita_attack_mix_config,
        )

    def _vita_sample_episode_attack_profiles(self, n_envs: int):
        rng = self._vita_joint_attack_rng(eval_mode=False)
        if rng is None:
            return {
                "scale": np.ones(int(n_envs), dtype=np.float32),
                "relative_epsilon": np.full(int(n_envs), self._vita_shared_attack_epsilon, dtype=np.float32),
                "adaptive": np.zeros(int(n_envs), dtype=np.uint8),
            }
        return sample_episode_attack_profiles(
            rng, int(n_envs), self._vita_attack_mix_config,
            default_epsilon=self._vita_shared_attack_epsilon,
        )

    def _vita_sample_budgeted_mask(self, valid_mask, budget, *, eval_mode: bool = False):
        """Sample an expected-budget mask over each environment batch item."""
        valid = np.asarray(valid_mask, dtype=bool)
        budget_array = np.asarray(budget, dtype=np.float64)
        rng = self._vita_joint_attack_rng(eval_mode=eval_mode)
        if rng is None or not np.any(budget_array > 0.0) or valid.size == 0:
            return np.zeros_like(valid, dtype=bool)
        return sample_budgeted_mask(rng, valid, budget_array)

    def _vita_sample_node_attack_senders(
        self,
        n_envs: int,
        *,
        alive=None,
        attack_scale=None,
        eval_mode: bool = False,
    ):
        if (not self._vita_node_attack_enable) or self._vita_node_attack_budget <= 0.0:
            return np.zeros((n_envs, self.num_agents), dtype=bool)
        if alive is None:
            valid = np.ones((n_envs, self.num_agents), dtype=bool)
        else:
            valid = np.asarray(alive, dtype=np.float32)
            if valid.ndim == 3 and valid.shape[-1] == 1:
                valid = valid[..., 0]
            valid = valid > 0.5
        if attack_scale is None:
            attack_scale = np.ones(n_envs, dtype=np.float32)
        budgets = self._vita_node_attack_budget * np.asarray(attack_scale, dtype=np.float32)
        return self._vita_sample_budgeted_mask(
            valid,
            budgets,
            eval_mode=eval_mode,
        )

    def _vita_gather_node_attack_labels(self, neighbor_idx, neighbor_masks, node_attack_senders):
        if node_attack_senders is None:
            return np.zeros_like(neighbor_masks, dtype=np.float32)
        neighbor_idx = np.asarray(neighbor_idx, dtype=np.int64)
        env_ids = np.arange(neighbor_idx.shape[0])[:, None, None]
        labels = np.asarray(node_attack_senders, dtype=bool)[env_ids, neighbor_idx][..., None]
        return labels.astype(np.float32) * np.asarray(neighbor_masks, dtype=np.float32)

    def _vita_sample_unit_attack_directions(self, shape, *, eval_mode: bool = False):
        rng = self._vita_joint_attack_rng(eval_mode=eval_mode)
        if rng is None:
            return np.zeros(shape, dtype=np.float32)
        return sample_unit_directions_numpy(rng, tuple(int(dim) for dim in shape))

    def _vita_gather_node_attack_directions(
        self,
        neighbor_idx,
        neighbor_masks,
        node_attack_senders,
        *,
        eval_mode: bool = False,
    ):
        output_shape = (*np.asarray(neighbor_idx).shape, self._vita_latent_dim)
        if (
            self._vita_joint_attack_protocol not in {
                SHARED_ATTACK_PROTOCOL_V1,
                SHARED_ATTACK_PROTOCOL_V2,
                SHARED_RELATIVE_RANDOM_PROTOCOL_V1,
                REALISTIC_HETEROGENEOUS_PROTOCOL_V1,
            }
            or node_attack_senders is None
        ):
            return np.zeros(output_shape, dtype=np.float32)
        sender_directions = self._vita_sample_unit_attack_directions(
            (np.asarray(neighbor_idx).shape[0], self.num_agents, self._vita_latent_dim),
            eval_mode=eval_mode,
        )
        neighbor_idx = np.asarray(neighbor_idx, dtype=np.int64)
        env_ids = np.arange(neighbor_idx.shape[0])[:, None, None]
        gathered = sender_directions[env_ids, neighbor_idx]
        node_labels = self._vita_gather_node_attack_labels(
            neighbor_idx, neighbor_masks, node_attack_senders
        )
        return gathered * node_labels

    def _vita_sample_joint_link_effects(
        self,
        neighbor_masks,
        *,
        attack_scale=None,
        eval_mode: bool = False,
    ):
        valid = np.asarray(neighbor_masks, dtype=np.float32) > 0.5
        drop = np.zeros_like(valid, dtype=bool)
        stale = np.zeros_like(valid, dtype=bool)
        perturb = np.zeros_like(valid, dtype=bool)
        noise = np.zeros((*valid.shape[:-1], self._vita_latent_dim), dtype=np.float32)
        if not self._vita_edge_attack_enable:
            return drop.astype(np.float32), stale.astype(np.float32), perturb.astype(np.float32), noise

        n_envs = valid.shape[0]
        if attack_scale is None:
            attack_scale = np.ones(n_envs, dtype=np.float32)
        attack_scale = np.asarray(attack_scale, dtype=np.float32)
        rng = self._vita_joint_attack_rng(eval_mode=eval_mode)
        drop, stale, perturb = sample_disjoint_budgeted_masks(
            rng,
            valid,
            (
                self._vita_edge_attack_drop_budget * attack_scale,
                self._vita_edge_attack_stale_budget * attack_scale,
                self._vita_edge_attack_perturb_budget * attack_scale,
            ),
        )

        if rng is not None and perturb.any():
            if self._vita_joint_attack_protocol in {
                SHARED_ATTACK_PROTOCOL_V1,
                SHARED_ATTACK_PROTOCOL_V2,
                REALISTIC_HETEROGENEOUS_PROTOCOL_V1,
            }:
                direction = self._vita_sample_unit_attack_directions(
                    noise.shape, eval_mode=eval_mode
                )
                noise = direction * perturb.astype(np.float32)
            elif self._vita_edge_attack_perturb_scale > 0.0:
                raw = rng.normal(size=noise.shape).astype(np.float32)
                raw_norm = np.linalg.norm(raw, axis=-1, keepdims=True)
                direction = raw / np.maximum(raw_norm, 1e-6)
                reference_norm = np.sqrt(float(max(1, self._vita_latent_dim)))
                noise = (
                    direction
                    * float(self._vita_edge_attack_perturb_scale)
                    * reference_norm
                    * perturb.astype(np.float32)
                )
        return drop.astype(np.float32), stale.astype(np.float32), perturb.astype(np.float32), noise

    def _vita_new_sender_reputation(self, n_envs: int):
        return np.full(
            (int(n_envs), self.num_agents, self.num_agents),
            self._vita_reputation_initial,
            dtype=np.float32,
        )

    def _vita_predict_sender_reputation(self, *, eval_mode: bool = False):
        table = self._vita_eval_sender_reputation if eval_mode else self._vita_train_sender_reputation
        if table is None:
            n_envs = self.n_eval_rollout_threads if eval_mode else self.n_rollout_threads
            table = self._vita_new_sender_reputation(n_envs)
        if self._vita_temporal_reputation_enable:
            table = (
                self._vita_reputation_stay_attacked * table
                + self._vita_reputation_attack_onset * (1.0 - table)
            ).astype(np.float32)
            np.clip(table, 1e-5, 1.0 - 1e-5, out=table)
        if eval_mode:
            self._vita_eval_sender_reputation = table
        else:
            self._vita_train_sender_reputation = table
        return table

    def _vita_gather_sender_reputation(self, neighbor_idx, *, eval_mode: bool = False):
        table = self._vita_eval_sender_reputation if eval_mode else self._vita_train_sender_reputation
        if table is None:
            table = self._vita_predict_sender_reputation(eval_mode=eval_mode)
        neighbor_idx = np.asarray(neighbor_idx, dtype=np.int64)
        env_ids = np.arange(neighbor_idx.shape[0])[:, None, None]
        receiver_ids = np.arange(neighbor_idx.shape[1])[None, :, None]
        return table[env_ids, receiver_ids, neighbor_idx][..., None].astype(np.float32)

    def _vita_update_sender_reputation(
        self,
        neighbor_idx,
        neighbor_channel_masks,
        posterior,
        *,
        eval_mode: bool = False,
    ) -> None:
        if not self._vita_temporal_reputation_enable or posterior is None:
            return
        table = self._vita_eval_sender_reputation if eval_mode else self._vita_train_sender_reputation
        if table is None:
            return
        neighbor_idx = np.asarray(neighbor_idx, dtype=np.int64)
        received = np.asarray(neighbor_channel_masks, dtype=np.float32)[..., 0] > 0.5
        posterior = np.asarray(posterior, dtype=np.float32)[..., 0]
        env_ids, receiver_ids, slot_ids = np.nonzero(received)
        if env_ids.size == 0:
            return
        sender_ids = neighbor_idx[env_ids, receiver_ids, slot_ids]
        updated = posterior[env_ids, receiver_ids, slot_ids]
        table[env_ids, receiver_ids, sender_ids] = np.clip(updated, 1e-5, 1.0 - 1e-5)

    def _vita_reset_sender_reputation_rows(self, dones_env, *, eval_mode: bool = False) -> None:
        table = self._vita_eval_sender_reputation if eval_mode else self._vita_train_sender_reputation
        if table is None:
            return
        rows = np.asarray(dones_env, dtype=bool)
        if rows.any():
            table[rows] = self._vita_reputation_initial

    def _vita_init_online_state(
        self,
        n_envs: int,
        *,
        eval_mode: bool,
    ) -> None:
        if not self._vita_online_attribution_enable:
            return
        predictor = self.trainer.policy.agent.clean_message_predictor
        if predictor is None:
            raise RuntimeError("Online attribution is enabled without a clean predictor")
        hidden_dim = int(predictor.cfg.hidden_dim)
        message_dim = int(predictor.cfg.message_dim)
        pair_shape = (int(n_envs), self.num_agents, self.num_agents)
        predictor_hidden = np.zeros(
            (*pair_shape, hidden_dim), dtype=np.float32
        )
        predictor_last = np.zeros(
            (*pair_shape, message_dim), dtype=np.float32
        )
        predictor_available = np.zeros(
            (*pair_shape, 1), dtype=np.float32
        )
        report_score = np.zeros(pair_shape, dtype=np.float32)
        report_available = np.zeros(pair_shape, dtype=bool)
        if eval_mode:
            self._vita_eval_online_predictor_hidden = predictor_hidden
            self._vita_eval_online_predictor_last = predictor_last
            self._vita_eval_online_predictor_available = predictor_available
            self._vita_eval_online_report_score = report_score
            self._vita_eval_online_report_available = report_available
            self._vita_eval_online_summary_bytes = 0.0
            self._vita_eval_online_summary_steps = 0
        else:
            self._vita_train_online_predictor_hidden = predictor_hidden
            self._vita_train_online_predictor_last = predictor_last
            self._vita_train_online_predictor_available = predictor_available
            self._vita_train_online_report_score = report_score
            self._vita_train_online_report_available = report_available
            self._vita_train_online_summary_bytes = 0.0
            self._vita_train_online_summary_steps = 0

    def _vita_prepare_online_context(
        self,
        neighbor_idx,
        neighbor_masks,
        neighbor_channel_masks,
        node_attack_senders,
        neighbor_node_attack_direction,
        joint_perturb,
        joint_noise,
        *,
        eval_mode: bool,
    ):
        if not self._vita_online_attribution_enable:
            return {}
        predictor_hidden = (
            self._vita_eval_online_predictor_hidden
            if eval_mode
            else self._vita_train_online_predictor_hidden
        )
        if predictor_hidden is None:
            self._vita_init_online_state(
                np.asarray(neighbor_idx).shape[0],
                eval_mode=eval_mode,
            )
        predictor_hidden = (
            self._vita_eval_online_predictor_hidden
            if eval_mode
            else self._vita_train_online_predictor_hidden
        )
        predictor_last = (
            self._vita_eval_online_predictor_last
            if eval_mode
            else self._vita_train_online_predictor_last
        )
        predictor_available = (
            self._vita_eval_online_predictor_available
            if eval_mode
            else self._vita_train_online_predictor_available
        )
        report_score = (
            self._vita_eval_online_report_score
            if eval_mode
            else self._vita_train_online_report_score
        )
        report_available = (
            self._vita_eval_online_report_available
            if eval_mode
            else self._vita_train_online_report_available
        )
        summary = aggregate_distributed_sender_summary(
            report_score,
            report_available,
            neighbor_idx,
            neighbor_masks,
            neighbor_channel_masks,
            node_attack_mask=node_attack_senders,
            node_attack_direction=neighbor_node_attack_direction,
            link_perturb_mask=joint_perturb,
            link_attack_direction=joint_noise,
            config=DistributedSenderSummaryConfig(
                confidence_reports=self._vita_online_summary_confidence_reports,
                attack_epsilon=self._vita_shared_attack_epsilon,
            ),
        )
        indices = np.asarray(neighbor_idx, dtype=np.int64)
        env_ids = np.arange(indices.shape[0])[:, None, None]
        receiver_ids = np.arange(indices.shape[1])[None, :, None]
        summary_score = summary["summary_score"][
            env_ids, receiver_ids, indices
        ][..., None].astype(np.float32)
        summary_confidence = summary["summary_confidence"][
            env_ids, receiver_ids, indices
        ][..., None].astype(np.float32)
        hidden = predictor_hidden[
            env_ids, receiver_ids, indices
        ]
        last = predictor_last[
            env_ids, receiver_ids, indices
        ]
        available = predictor_available[
            env_ids, receiver_ids, indices
        ]
        if eval_mode:
            self._vita_eval_online_summary_bytes += float(
                summary["bytes_per_agent_step"]
            )
            self._vita_eval_online_summary_steps += 1
        else:
            self._vita_train_online_summary_bytes += float(
                summary["bytes_per_agent_step"]
            )
            self._vita_train_online_summary_steps += 1
        return {
            "online_summary_evidence": summary_score,
            "online_summary_confidence": summary_confidence,
            "online_predictor_hidden_state": hidden.astype(np.float32),
            "online_predictor_last_message": last.astype(np.float32),
            "online_predictor_history_available": available.astype(np.float32),
        }

    def _vita_update_online_state(
        self,
        neighbor_idx,
        neighbor_masks,
        *,
        eval_mode: bool,
    ) -> None:
        if not self._vita_online_attribution_enable:
            return
        policy = self.trainer.policy
        required = (
            policy.last_online_predictor_hidden_state,
            policy.last_online_predictor_last_message,
            policy.last_online_predictor_history_available,
            policy.last_online_local_evidence,
            policy.last_online_local_evidence_available,
            policy.last_node_attack_posterior,
        )
        if any(value is None for value in required):
            raise RuntimeError("Online policy outputs are incomplete")
        indices = np.asarray(neighbor_idx, dtype=np.int64)
        valid = np.asarray(neighbor_masks, dtype=np.float32)[..., 0] > 0.5
        envs, receivers, slots = indices.shape
        predictor_hidden = (
            self._vita_eval_online_predictor_hidden
            if eval_mode
            else self._vita_train_online_predictor_hidden
        )
        predictor_last = (
            self._vita_eval_online_predictor_last
            if eval_mode
            else self._vita_train_online_predictor_last
        )
        predictor_available = (
            self._vita_eval_online_predictor_available
            if eval_mode
            else self._vita_train_online_predictor_available
        )
        report_score = (
            self._vita_eval_online_report_score
            if eval_mode
            else self._vita_train_online_report_score
        )
        report_available = (
            self._vita_eval_online_report_available
            if eval_mode
            else self._vita_train_online_report_available
        )
        sender_reputation = (
            self._vita_eval_sender_reputation
            if eval_mode
            else self._vita_train_sender_reputation
        )

        hidden = np.asarray(required[0], dtype=np.float32).reshape(
            envs, receivers, slots, -1
        )
        last = np.asarray(required[1], dtype=np.float32).reshape(
            envs, receivers, slots, -1
        )
        history = np.asarray(required[2], dtype=np.float32).reshape(
            envs, receivers, slots, 1
        )
        evidence = np.asarray(required[3], dtype=np.float32).reshape(
            envs, receivers, slots, 1
        )
        evidence_available = np.asarray(required[4], dtype=np.float32).reshape(
            envs, receivers, slots, 1
        )
        posterior = np.asarray(required[5], dtype=np.float32).reshape(
            envs, receivers, slots, 1
        )
        report_score.fill(0.0)
        report_available.fill(False)
        env_id, receiver_id, slot_id = np.nonzero(valid)
        sender_id = indices[env_id, receiver_id, slot_id]
        predictor_hidden[
            env_id, receiver_id, sender_id
        ] = hidden[env_id, receiver_id, slot_id]
        predictor_last[
            env_id, receiver_id, sender_id
        ] = last[env_id, receiver_id, slot_id]
        predictor_available[
            env_id, receiver_id, sender_id
        ] = history[env_id, receiver_id, slot_id]
        local_available = (
            evidence_available[env_id, receiver_id, slot_id, 0] > 0.5
        )
        report_score[
            env_id, receiver_id, sender_id
        ] = evidence[env_id, receiver_id, slot_id, 0]
        report_available[
            env_id, receiver_id, sender_id
        ] = local_available
        sender_reputation[
            env_id, receiver_id, sender_id
        ] = np.clip(
            posterior[env_id, receiver_id, slot_id, 0],
            1e-5,
            1.0 - 1e-5,
        )

    def _vita_reset_online_state(
        self,
        dones_env,
        *,
        eval_mode: bool,
    ) -> None:
        if not self._vita_online_attribution_enable:
            return
        rows = np.asarray(dones_env, dtype=bool)
        if not rows.any():
            return
        predictor_hidden = (
            self._vita_eval_online_predictor_hidden
            if eval_mode
            else self._vita_train_online_predictor_hidden
        )
        predictor_last = (
            self._vita_eval_online_predictor_last
            if eval_mode
            else self._vita_train_online_predictor_last
        )
        predictor_available = (
            self._vita_eval_online_predictor_available
            if eval_mode
            else self._vita_train_online_predictor_available
        )
        report_score = (
            self._vita_eval_online_report_score
            if eval_mode
            else self._vita_train_online_report_score
        )
        report_available = (
            self._vita_eval_online_report_available
            if eval_mode
            else self._vita_train_online_report_available
        )
        predictor_hidden[rows] = 0.0
        predictor_last[rows] = 0.0
        predictor_available[rows] = 0.0
        report_score[rows] = 0.0
        report_available[rows] = False

    def _vita_init_online_eval_state(self, n_envs: int) -> None:
        self._vita_init_online_state(n_envs, eval_mode=True)

    def _vita_prepare_online_eval_context(self, *args, **kwargs):
        return self._vita_prepare_online_context(
            *args,
            eval_mode=True,
            **kwargs,
        )

    def _vita_update_online_eval_state(self, *args, **kwargs) -> None:
        self._vita_update_online_state(
            *args,
            eval_mode=True,
            **kwargs,
        )

    def _vita_reset_online_eval_state(self, dones_env) -> None:
        self._vita_reset_online_state(dones_env, eval_mode=True)

    def _sanitize_actions(self, actions, available_actions):
        if actions is None or available_actions is None:
            return actions
        actions = np.array(actions, copy=True)
        squeeze = False
        if actions.ndim == 3 and actions.shape[-1] == 1:
            actions = actions[..., 0]
            squeeze = True
        avail = np.asarray(available_actions)
        if avail.ndim != 3:
            return actions[..., None] if squeeze else actions
        n_envs, n_agents, n_actions = avail.shape
        for env_i in range(n_envs):
            for agent_i in range(n_agents):
                act = actions[env_i, agent_i]
                if not np.isfinite(act):
                    act = 0
                act = int(act)
                if act < 0 or act >= n_actions or avail[env_i, agent_i, act] != 1:
                    if np.any(avail[env_i, agent_i] > 0.5):
                        act = int(np.argmax(avail[env_i, agent_i]))
                    else:
                        act = 0
                actions[env_i, agent_i] = act
        return actions[..., None] if squeeze else actions

    def _info_metric_mean(self, infos, key: str):
        values = []
        for info in infos:
            try:
                info0 = info[0]
            except Exception:
                info0 = info
            if isinstance(info0, dict) and key in info0:
                try:
                    values.append(float(info0[key]))
                except (TypeError, ValueError):
                    continue
        if not values:
            return None
        return float(np.mean(values))

    def _vita_action_dim(self) -> int:
        return int(self.envs.action_space[0].n)

    def _vita_get_context_history(self, *, eval_mode: bool = False):
        return self._vita_eval_context_history if eval_mode else self._vita_train_context_history

    def _vita_set_context_history(self, history, *, eval_mode: bool = False) -> None:
        if eval_mode:
            self._vita_eval_context_history = history
        else:
            self._vita_train_context_history = history

    def _vita_actions_to_one_hot(self, actions):
        actions = np.asarray(actions)
        if actions.ndim == 3 and actions.shape[-1] == 1:
            actions = actions[..., 0]
        actions = actions.astype(np.int64)
        act_dim = self._vita_action_dim()
        return np.eye(act_dim, dtype=np.float32)[actions]

    def _vita_reset_context_history(self, obs, rnn_states, *, eval_mode: bool = False) -> None:
        obs = np.asarray(obs, dtype=np.float32)
        rnn_states = np.asarray(rnn_states, dtype=np.float32)
        zeros_actions = np.zeros((obs.shape[0], obs.shape[1], self._vita_action_dim()), dtype=np.float32)
        history = [{
            "obs": obs.copy(),
            "rnn_states": rnn_states.copy(),
            "actions": zeros_actions,
        }]
        self._vita_set_context_history(history, eval_mode=eval_mode)

    def _vita_push_context_history(self, obs, rnn_states, actions, *, eval_mode: bool = False) -> None:
        history = list(self._vita_get_context_history(eval_mode=eval_mode))
        history.append({
            "obs": np.asarray(obs, dtype=np.float32).copy(),
            "rnn_states": np.asarray(rnn_states, dtype=np.float32).copy(),
            "actions": self._vita_actions_to_one_hot(actions).copy(),
        })
        keep = max(1, int(self._vita_comm_attack_stale_steps))
        if len(history) > keep:
            history = history[-keep:]
        self._vita_set_context_history(history, eval_mode=eval_mode)

    def _vita_patch_context_history_for_resets(self, dones_env, next_obs, next_rnn_states, *, eval_mode: bool = False) -> None:
        history = self._vita_get_context_history(eval_mode=eval_mode)
        if not history:
            return
        dones_env = np.asarray(dones_env, dtype=bool)
        if not dones_env.any():
            return
        latest = history[-1]
        latest["obs"][dones_env] = np.asarray(next_obs, dtype=np.float32)[dones_env]
        latest["rnn_states"][dones_env] = np.asarray(next_rnn_states, dtype=np.float32)[dones_env]
        latest["actions"][dones_env] = 0.0

    def _vita_get_stale_context(self, neighbor_idx, *, eval_mode: bool = False):
        history = self._vita_get_context_history(eval_mode=eval_mode)
        if not history:
            return None, None, None
        idx = min(len(history), int(self._vita_comm_attack_stale_steps)) - 1
        entry = history[-1 - idx]
        env_ids = np.arange(entry["obs"].shape[0])[:, None, None]
        stale_obs = entry["obs"][env_ids, neighbor_idx]
        stale_rnn_states = entry["rnn_states"][env_ids, neighbor_idx]
        stale_actions = entry["actions"][env_ids, neighbor_idx]
        return stale_obs, stale_rnn_states, stale_actions

    def run(self):
        self.warmup()   

        start = time.time()
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads

        last_battles_game = np.zeros(self.n_rollout_threads, dtype=np.float32)
        last_battles_won = np.zeros(self.n_rollout_threads, dtype=np.float32)

        for episode in range(episodes):
            if self._uses_neighbor_comm() and hasattr(self.trainer, "set_update"):
                self.trainer.set_update(episode + 1)
            if self.use_linear_lr_decay:
                self.trainer.policy.lr_decay(episode, episodes)

            comm_drop_ratios = []
            comm_stale_ratios = []
            attack_scale_means = []
            clean_episode_ratios = []
            attack_epsilon_means = []
            adaptive_episode_ratios = []
            critic_info_drop_ratios = []
            critic_info_stale_ratios = []
            critic_info_stale_steps = []

            for step in range(self.episode_length):
                # Sample actions
                if self._uses_neighbor_comm():
                    if self._vita_train_attack_scales is not None:
                        attack_scale_means.append(float(np.mean(self._vita_train_attack_scales)))
                        clean_episode_ratios.append(
                            float(np.mean(self._vita_train_attack_scales <= 0.0))
                        )
                        if self._vita_attack_mix_config.mode == MIXED_ADAPTIVE_ATTACK_TRAINING_MODE:
                            attack_epsilon_means.append(float(np.mean(self._vita_train_attack_epsilons)))
                            adaptive_episode_ratios.append(float(np.mean(self._vita_train_attack_adaptive)))
                    (
                        values,
                        actions,
                        action_log_probs,
                        rnn_states,
                        rnn_states_critic,
                        neighbor_obs,
                        neighbor_rnn_states,
                        neighbor_masks,
                        neighbor_node_prior,
                        neighbor_actions,
                        neighbor_malicious,
                        neighbor_channel_masks,
                        neighbor_node_attack_direction,
                        neighbor_channel_noise,
                        attack_relative_epsilon,
                        online_context,
                        comm_drop_ratio,
                        comm_stale_ratio,
                    ) = self.collect(step)
                    comm_drop_ratios.append(float(comm_drop_ratio))
                    comm_stale_ratios.append(float(comm_stale_ratio))
                else:
                    values, actions, action_log_probs, rnn_states, rnn_states_critic = self.collect(step)

                if hasattr(self.buffer, "available_actions"):
                    actions = self._sanitize_actions(actions, self.buffer.available_actions[step])

                if self._uses_neighbor_comm():
                    self._vita_push_context_history(self.buffer.obs[step], self.buffer.rnn_states[step], actions, eval_mode=False)

                # Obser reward and next obs
                obs, share_obs, rewards, dones, infos, available_actions = self.envs.step(actions)
                critic_drop = self._info_metric_mean(infos, "critic_info_drop_ratio")
                critic_stale = self._info_metric_mean(infos, "critic_info_stale_ratio")
                critic_stale_step = self._info_metric_mean(infos, "critic_info_stale_step")
                if critic_drop is not None:
                    critic_info_drop_ratios.append(critic_drop)
                if critic_stale is not None:
                    critic_info_stale_ratios.append(critic_stale)
                if critic_stale_step is not None:
                    critic_info_stale_steps.append(critic_stale_step)

                if self._uses_neighbor_comm():
                    data = obs, share_obs, rewards, dones, infos, available_actions, \
                        values, actions, action_log_probs, \
                        rnn_states, rnn_states_critic, neighbor_obs, neighbor_rnn_states, neighbor_masks, neighbor_node_prior, neighbor_actions, neighbor_malicious, neighbor_channel_masks, neighbor_node_attack_direction, neighbor_channel_noise, attack_relative_epsilon, online_context
                else:
                    data = obs, share_obs, rewards, dones, infos, available_actions, \
                           values, actions, action_log_probs, \
                           rnn_states, rnn_states_critic 
                
                # insert data into buffer
                self.insert(data)

            # compute return and update network
            self.compute()
            train_infos = self.train()
            
            # post process
            total_num_steps = (episode + 1) * self.episode_length * self.n_rollout_threads

            incre_win_rate = None
            if self.env_name in {"StarCraft2", "SMACv2", "SMAC", "StarCraft2v2"}:
                battles_won = np.zeros(self.n_rollout_threads, dtype=np.float32)
                battles_game = np.zeros(self.n_rollout_threads, dtype=np.float32)
                incre_battles_won = np.zeros(self.n_rollout_threads, dtype=np.float32)
                incre_battles_game = np.zeros(self.n_rollout_threads, dtype=np.float32)

                for i, info in enumerate(infos):
                    info0 = info[0] if info else {}
                    if "battles_won" in info0:
                        battles_won[i] = info0["battles_won"]
                        incre_battles_won[i] = battles_won[i] - last_battles_won[i]
                    if "battles_game" in info0:
                        battles_game[i] = info0["battles_game"]
                        incre_battles_game[i] = battles_game[i] - last_battles_game[i]

                denom = float(np.sum(incre_battles_game))
                incre_win_rate = float(np.sum(incre_battles_won) / denom) if denom > 0 else 0.0

                last_battles_game = battles_game
                last_battles_won = battles_won

            json_metrics = {
                "phase": "train",
                "update": episode + 1,
                "total_env_steps": int(total_num_steps),
                "episode_reward": float(np.mean(self.buffer.rewards)),
                **{
                    k: float(v) if np.isscalar(v) else v
                    for k, v in train_infos.items()
                    if k
                    in {
                        "policy_loss",
                        "value_loss",
                        "dist_entropy",
                        "ratio",
                        "actor_grad_norm",
                        "critic_grad_norm",
                        "kl",
                        "kl_raw",
                        "vib_consistency_loss",
                        "vib_consistency_raw",
                        "belief_prior_loss",
                        "belief_error",
                        "belief_self_conf",
                        "belief_comm_conf",
                        "reliable_evidence_mass",
                        "route_w_self",
                        "route_w_social",
                        "route_w_prior",
                        "trust_loss",
                        "trust_score_mean",
                        "trust_score_p10",
                        "trust_score_p50",
                        "trust_score_p90",
                        "trust_gate_ratio",
                        "comm_valid_neighbors",
                        "comm_kept_neighbors",
                        "comm_malicious_ratio",
                        "trust_malicious_gap",
                        "consistency_score_mean",
                        "consistency_score_mal",
                        "consistency_score_clean",
                        "consistency_malicious_gap",
                        "comm_strength",
                        "trust_strength",
                        "comm_enabled",
                        "residual_gate_mean",
                        "residual_gate_max",
                        "residual_comm_ratio",
                        "comm_env_neighbors",
                        "comm_effective_neighbors",
                        "comm_attention_entropy",
                        "node_attack_rate",
                        "edge_attack_rate",
                        "node_keep_mean",
                        "edge_keep_mean",
                        "attacked_node_keep_ratio",
                        "attacked_edge_keep_ratio",
                        "clean_message_keep_ratio",
                        "attacked_node_message_leakage_ratio",
                        "online_availability_mean",
                        "online_self_attention_mean",
                        "online_clean_message_availability",
                        "online_attacked_node_availability",
                        "online_recoverable_link_availability",
                        "online_recoverable_link_recovery_weight",
                        "online_edge_posterior_attacked_mean",
                        "online_edge_posterior_clean_mean",
                        "online_edge_posterior_gap",
                        "recoverable_link_keep_ratio",
                        "good_recovery_keep_ratio",
                        "bad_recovery_keep_ratio",
                        "quality_weighted_harmful_keep_ratio",
                        "routing_constraint_loss",
                        "useful_message_keep_ratio",
                        "harmful_message_leakage_ratio",
                        "useful_keep_violation",
                        "harmful_leak_violation",
                        "malicious_acc",
                        "malicious_precision",
                        "malicious_recall",
                        "malicious_f1",
                        "malicious_pred_pos_rate",
                        "malicious_target_pos_rate",
                        "node_attack_acc",
                        "node_attack_precision",
                        "node_attack_recall",
                        "node_attack_f1",
                        "node_reputation_prior_mean",
                        "node_reputation_posterior_mean",
                        "node_reputation_attacked_mean",
                        "node_reputation_clean_mean",
                        "node_reputation_gap",
                        "node_evidence_abs_mean",
                        "node_evidence_weight_mean",
                        "preliminary_edge_attack_mean",
                        "malicious_keep_ratio",
                        "clean_keep_ratio",
                        "receiver_threshold_mean",
                        "receiver_clean_threshold_mean",
                        "receiver_recovery_threshold_mean",
                        "receiver_keep_rate",
                        "receiver_clean_keep_rate",
                        "receiver_recovery_keep_rate",
                        "receiver_threshold_candidate_count",
                        "receiver_threshold_under_topk_rate",
                        "receiver_topk_mask_agreement",
                        "receiver_topk_selected_count",
                        "receiver_topk_keep_rate",
                        "receiver_threshold_loss",
                        "receiver_gate_supervision_loss",
                        "message_recovery_loss",
                        "message_recovery_raw",
                        "recovery_confidence_mean",
                        "recovery_active_ratio",
                        "recovered_drop_ratio",
                    }
                },
            }
            if incre_win_rate is not None:
                json_metrics["incre_win_rate"] = float(incre_win_rate)
            if comm_drop_ratios:
                json_metrics["comm_drop_ratio"] = float(np.mean(comm_drop_ratios))
            if attack_scale_means:
                json_metrics["attack_scale_mean"] = float(np.mean(attack_scale_means))
            if clean_episode_ratios:
                json_metrics["clean_episode_ratio"] = float(np.mean(clean_episode_ratios))
            if attack_epsilon_means:
                json_metrics["attack_relative_epsilon_mean"] = float(np.mean(attack_epsilon_means))
            if adaptive_episode_ratios:
                json_metrics["adaptive_episode_ratio"] = float(np.mean(adaptive_episode_ratios))
            if comm_stale_ratios:
                json_metrics["comm_stale_ratio"] = float(np.mean(comm_stale_ratios))
            if critic_info_drop_ratios:
                json_metrics["critic_info_drop_ratio"] = float(np.mean(critic_info_drop_ratios))
            if critic_info_stale_ratios:
                json_metrics["critic_info_stale_ratio"] = float(np.mean(critic_info_stale_ratios))
            if critic_info_stale_steps:
                json_metrics["critic_info_stale_step"] = float(np.mean(critic_info_stale_steps))

            self.log_json(json_metrics, step=episode + 1)
            # save model
            if (episode % self.save_interval == 0 or episode == episodes - 1):
                self.save()

            # log information
            if episode % self.log_interval == 0:
                end = time.time()
                print("\n Map {} Algo {} Exp {} updates {}/{} episodes, total num timesteps {}/{}, FPS {}.\n"
                        .format(self.all_args.map_name,
                                self.algorithm_name,
                                self.experiment_name,
                                episode,
                                episodes,
                                total_num_steps,
                                self.num_env_steps,
                                int(total_num_steps / (end - start))))

                if incre_win_rate is not None:
                    print("incre win rate is {}.".format(incre_win_rate))
                    if self.use_wandb:
                        if wandb is None:
                            raise ImportError("wandb is required when `--use_wandb` is enabled. Please `pip install wandb`.")
                        wandb.log({"incre_win_rate": incre_win_rate}, step=total_num_steps)
                    else:
                        self.writter.add_scalars("incre_win_rate", {"incre_win_rate": incre_win_rate}, total_num_steps)

                train_infos['dead_ratio'] = 1 - self.buffer.active_masks.sum() / reduce(lambda x, y: x*y, list(self.buffer.active_masks.shape)) 
                if comm_drop_ratios:
                    train_infos["comm_drop_ratio"] = float(np.mean(comm_drop_ratios))
                if comm_stale_ratios:
                    train_infos["comm_stale_ratio"] = float(np.mean(comm_stale_ratios))
                if critic_info_drop_ratios:
                    train_infos["critic_info_drop_ratio"] = float(np.mean(critic_info_drop_ratios))
                if critic_info_stale_ratios:
                    train_infos["critic_info_stale_ratio"] = float(np.mean(critic_info_stale_ratios))
                if critic_info_stale_steps:
                    train_infos["critic_info_stale_step"] = float(np.mean(critic_info_stale_steps))
                
                self.log_train(train_infos, total_num_steps)

            # eval
            if episode % self.eval_interval == 0 and self.use_eval:
                self.eval(total_num_steps)

    def warmup(self):
        # reset env
        obs, share_obs, available_actions = self.envs.reset()

        # replay buffer
        if not self.use_centralized_V:
            share_obs = obs

        self.buffer.share_obs[0] = share_obs.copy()
        self.buffer.obs[0] = obs.copy()
        self.buffer.available_actions[0] = available_actions.copy()

        if self._uses_neighbor_comm():
            self._vita_positions = np.zeros((self.n_rollout_threads, self.num_agents, 2), dtype=np.float32)
            self._vita_positions_ready = np.zeros(self.n_rollout_threads, dtype=bool)
            self._vita_alive = np.ones((self.n_rollout_threads, self.num_agents), dtype=np.float32)
            self._vita_comm_malicious_senders = self._vita_sample_comm_malicious_senders(
                self.n_rollout_threads, self.num_agents
            )
            attack_profiles = self._vita_sample_episode_attack_profiles(self.n_rollout_threads)
            self._vita_train_attack_scales = attack_profiles["scale"]
            self._vita_train_attack_epsilons = attack_profiles["relative_epsilon"]
            self._vita_train_attack_adaptive = attack_profiles["adaptive"]
            self._vita_node_attack_senders = self._vita_sample_node_attack_senders(
                self.n_rollout_threads,
                alive=self._vita_alive,
                attack_scale=self._vita_train_attack_scales,
                eval_mode=False,
            )
            self._vita_train_sender_reputation = self._vita_new_sender_reputation(
                self.n_rollout_threads
            )
            self._vita_init_online_state(
                self.n_rollout_threads,
                eval_mode=False,
            )
            self._vita_reset_context_history(
                obs,
                self.buffer.rnn_states[0],
                eval_mode=False,
            )

    @torch.no_grad()
    def collect(self, step):
        self.trainer.prep_rollout()
        if self._uses_neighbor_comm():
            obs_now = self.buffer.obs[step]
            raw_neighbor_obs, neighbor_masks, neighbor_idx, base_neighbor_malicious = self._vita_compute_neighbors(obs_now)
            self._vita_predict_sender_reputation(eval_mode=False)
            neighbor_node_prior = self._vita_gather_sender_reputation(
                neighbor_idx,
                eval_mode=False,
            )
            raw_neighbor_rnn_states = self._vita_gather_neighbor_rnn_states(self.buffer.rnn_states[step], neighbor_idx)
            act_dim = int(self.envs.action_space[0].n)
            neighbor_action_labels = np.zeros(
                (raw_neighbor_obs.shape[0], raw_neighbor_obs.shape[1], raw_neighbor_obs.shape[2], act_dim),
                dtype=np.float32,
            )
            neighbor_channel_masks, neighbor_channel_noise, neighbor_malicious, drop_edges, stale_edges = self._vita_sample_channel_effects(
                neighbor_masks,
                neighbor_idx,
                base_neighbor_malicious,
                eval_mode=False,
            )
            node_attack_labels = self._vita_gather_node_attack_labels(
                neighbor_idx,
                neighbor_masks,
                self._vita_node_attack_senders,
            )
            neighbor_node_attack_direction = self._vita_gather_node_attack_directions(
                neighbor_idx,
                neighbor_masks,
                self._vita_node_attack_senders,
                eval_mode=False,
            )
            joint_drop, joint_stale, joint_perturb, joint_noise = self._vita_sample_joint_link_effects(
                neighbor_masks,
                attack_scale=self._vita_train_attack_scales,
                eval_mode=False,
            )
            drop_edges = np.maximum(drop_edges, joint_drop)
            stale_edges = np.maximum(stale_edges, joint_stale) * (1.0 - drop_edges)
            neighbor_channel_masks = neighbor_channel_masks * (1.0 - joint_drop)
            neighbor_channel_noise = (neighbor_channel_noise + joint_noise) * neighbor_channel_masks
            if self._vita_node_attack_enable:
                neighbor_malicious = node_attack_labels
            neighbor_obs, neighbor_rnn_states, step_neighbor_actions = self._vita_apply_stale_context(
                raw_neighbor_obs,
                raw_neighbor_rnn_states,
                neighbor_action_labels,
                neighbor_idx,
                stale_edges,
                eval_mode=False,
            )
            step_context_kwargs = {
                "neighbor_actions": step_neighbor_actions.reshape(
                    -1, step_neighbor_actions.shape[2], step_neighbor_actions.shape[3]
                ),
                "neighbor_malicious": neighbor_malicious.reshape(-1, neighbor_malicious.shape[2], 1),
                "neighbor_channel_masks": neighbor_channel_masks.reshape(
                    -1, neighbor_channel_masks.shape[2], 1
                ),
                "neighbor_channel_noise": neighbor_channel_noise.reshape(
                    -1, neighbor_channel_noise.shape[2], neighbor_channel_noise.shape[3]
                ),
            }
            online_context = None
            if self._vita_online_attribution_enable:
                online_values = self._vita_prepare_online_context(
                    neighbor_idx,
                    neighbor_masks,
                    neighbor_channel_masks,
                    self._vita_node_attack_senders,
                    neighbor_node_attack_direction,
                    joint_perturb,
                    joint_noise,
                    eval_mode=False,
                )
                for key, value in online_values.items():
                    step_context_kwargs[key] = value.reshape(
                        -1, value.shape[2], value.shape[3]
                    )
                online_context = np.concatenate(
                    (
                        online_values["online_summary_evidence"],
                        online_values["online_summary_confidence"],
                        online_values["online_predictor_history_available"],
                        online_values["online_predictor_hidden_state"],
                        online_values["online_predictor_last_message"],
                    ),
                    axis=-1,
                ).astype(np.float32)
            if self.algorithm_name == "rtarmac":
                step_context_kwargs["neighbor_node_attack_direction"] = neighbor_node_attack_direction.reshape(
                    -1, neighbor_node_attack_direction.shape[2], neighbor_node_attack_direction.shape[3]
                )
                step_context_kwargs["neighbor_sender_ids"] = neighbor_idx.reshape(
                    -1, neighbor_idx.shape[2]
                )
                step_context_kwargs["neighbor_rnn_states"] = neighbor_rnn_states.reshape(
                    -1,
                    neighbor_rnn_states.shape[2],
                    neighbor_rnn_states.shape[3],
                    neighbor_rnn_states.shape[4],
                )
            else:
                step_context_kwargs["neighbor_node_prior"] = neighbor_node_prior.reshape(
                    -1, neighbor_node_prior.shape[2], 1
                )
                step_context_kwargs["neighbor_node_attack_direction"] = neighbor_node_attack_direction.reshape(
                    -1, neighbor_node_attack_direction.shape[2], neighbor_node_attack_direction.shape[3]
                )
                step_context_kwargs["neighbor_sender_ids"] = neighbor_idx.reshape(
                    -1, neighbor_idx.shape[2]
                )
                step_context_kwargs["attack_relative_epsilon"] = np.repeat(
                    self._vita_train_attack_epsilons, self.num_agents
                ).reshape(-1, 1)
                if self._vita_attack_mix_config.mode == MIXED_ADAPTIVE_ATTACK_TRAINING_MODE:
                    step_context_kwargs["attack_adaptive_mask"] = np.repeat(
                        self._vita_train_attack_adaptive, self.num_agents
                    ).reshape(-1, 1)
            self.trainer.policy.set_step_context(
                neighbor_obs.reshape(-1, neighbor_obs.shape[2], neighbor_obs.shape[3]),
                neighbor_masks.reshape(-1, neighbor_masks.shape[2], 1),
                **step_context_kwargs,
            )
        value, action, action_log_prob, rnn_state, rnn_state_critic \
            = self.trainer.policy.get_actions(np.concatenate(self.buffer.share_obs[step]),
                                            np.concatenate(self.buffer.obs[step]),
                                            np.concatenate(self.buffer.rnn_states[step]),
                                            np.concatenate(self.buffer.rnn_states_critic[step]),
                                            np.concatenate(self.buffer.masks[step]),
                                            np.concatenate(self.buffer.available_actions[step]))
        # [self.envs, agents, dim]
        values = np.array(np.split(_t2n(value), self.n_rollout_threads))
        actions = np.array(np.split(_t2n(action), self.n_rollout_threads))
        action_log_probs = np.array(np.split(_t2n(action_log_prob), self.n_rollout_threads))
        rnn_states = np.array(np.split(_t2n(rnn_state), self.n_rollout_threads))
        rnn_states_critic = np.array(np.split(_t2n(rnn_state_critic), self.n_rollout_threads))
        if hasattr(self.buffer, "available_actions"):
            actions = self._sanitize_actions(actions, self.buffer.available_actions[step])

        if self._uses_neighbor_comm():
            if self.algorithm_name == "rvita" and self._vita_attack_mix_config.mode == MIXED_ADAPTIVE_ATTACK_TRAINING_MODE:
                neighbor_node_attack_direction = np.asarray(
                    self.trainer.policy._neighbor_node_attack_direction, dtype=np.float32
                ).reshape(neighbor_node_attack_direction.shape)
                neighbor_channel_noise = np.asarray(
                    self.trainer.policy._neighbor_channel_noise, dtype=np.float32
                ).reshape(neighbor_channel_noise.shape)
            posterior = getattr(self.trainer.policy, "last_node_attack_posterior", None)
            if posterior is not None and self.algorithm_name == "rvita":
                posterior = np.asarray(posterior, dtype=np.float32).reshape(
                    neighbor_node_prior.shape
                )
                self._vita_update_sender_reputation(
                    neighbor_idx,
                    neighbor_channel_masks,
                    posterior,
                    eval_mode=False,
                )
            if self._vita_online_attribution_enable:
                self._vita_update_online_state(
                    neighbor_idx,
                    neighbor_masks,
                    eval_mode=False,
                )
            current_neighbor_actions = self._vita_gather_neighbor_actions(actions, neighbor_idx)
            _, _, current_neighbor_actions = self._vita_apply_stale_context(
                raw_neighbor_obs,
                raw_neighbor_rnn_states,
                current_neighbor_actions,
                neighbor_idx,
                stale_edges,
                eval_mode=False,
            )
            valid_edges = float(np.maximum(neighbor_masks.sum(), 1.0))
            comm_drop_ratio = float(drop_edges.sum() / valid_edges)
            comm_stale_ratio = float(stale_edges.sum() / valid_edges)
            return (
                values,
                actions,
                action_log_probs,
                rnn_states,
                rnn_states_critic,
                neighbor_obs,
                neighbor_rnn_states,
                neighbor_masks,
                neighbor_node_prior,
                current_neighbor_actions,
                neighbor_malicious,
                neighbor_channel_masks,
                neighbor_node_attack_direction,
                neighbor_channel_noise,
                np.repeat(self._vita_train_attack_epsilons[:, None], self.num_agents, axis=1)[..., None],
                online_context,
                comm_drop_ratio,
                comm_stale_ratio,
            )

        return values, actions, action_log_probs, rnn_states, rnn_states_critic

    def insert(self, data):
        if self._uses_neighbor_comm():
            obs, share_obs, rewards, dones, infos, available_actions, \
                values, actions, action_log_probs, rnn_states, rnn_states_critic, neighbor_obs, neighbor_rnn_states, neighbor_masks, neighbor_node_prior, neighbor_actions, neighbor_malicious, neighbor_channel_masks, neighbor_node_attack_direction, neighbor_channel_noise, attack_relative_epsilon, online_context = data
        else:
            obs, share_obs, rewards, dones, infos, available_actions, \
                values, actions, action_log_probs, rnn_states, rnn_states_critic = data

        dones_env = np.all(dones, axis=1)

        rnn_states[dones_env == True] = np.zeros(((dones_env == True).sum(), self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
        rnn_states_critic[dones_env == True] = np.zeros(((dones_env == True).sum(), self.num_agents, *self.buffer.rnn_states_critic.shape[3:]), dtype=np.float32)

        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        masks[dones_env == True] = np.zeros(((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32)

        active_masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        active_masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)
        active_masks[dones_env == True] = np.ones(((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32)

        bad_masks = np.array([[[0.0] if info[agent_id]['bad_transition'] else [1.0] for agent_id in range(self.num_agents)] for info in infos])
        
        if not self.use_centralized_V:
            share_obs = obs

        if self._uses_neighbor_comm():
            self.buffer.insert(
                share_obs,
                obs,
                rnn_states,
                rnn_states_critic,
                actions,
                action_log_probs,
                values,
                rewards,
                masks,
                bad_masks,
                active_masks,
                available_actions,
                neighbor_obs=neighbor_obs,
                neighbor_rnn_states=neighbor_rnn_states,
                neighbor_actions=neighbor_actions,
                neighbor_masks=neighbor_masks,
                neighbor_malicious=neighbor_malicious,
                neighbor_node_prior=neighbor_node_prior,
                neighbor_channel_masks=neighbor_channel_masks,
                neighbor_node_attack_direction=neighbor_node_attack_direction,
                neighbor_channel_noise=neighbor_channel_noise,
                attack_relative_epsilon=attack_relative_epsilon,
                online_context=online_context,
            )
            self._vita_patch_context_history_for_resets(
                dones_env,
                obs,
                rnn_states,
                eval_mode=False,
            )
            self._vita_update_meta(infos, dones_env=dones_env)
            self._vita_reset_sender_reputation_rows(dones_env, eval_mode=False)
            self._vita_reset_online_state(dones_env, eval_mode=False)
        else:
            self.buffer.insert(share_obs, obs, rnn_states, rnn_states_critic,
                               actions, action_log_probs, values, rewards, masks, bad_masks, active_masks, available_actions)

    def _vita_comm_range(self) -> float:
        comm_range = float(getattr(self.all_args, "vita_comm_sight_range", 0.0) or 0.0)
        return comm_range if comm_range > 0.0 else 9.0

    def _vita_compute_neighbors(
        self,
        obs,
        *,
        positions=None,
        alive=None,
        comm_malicious_senders=None,
        positions_ready=None,
    ):
        obs = np.asarray(obs, dtype=np.float32)
        positions = self._vita_positions if positions is None else positions
        if positions_ready is None:
            positions_ready = self._vita_positions_ready
        alive = self._vita_alive if alive is None else alive

        n_envs, n_agents, obs_dim = obs.shape
        max_neighbors = int(getattr(self.buffer, "vita_max_neighbors", max(1, n_agents - 1)))
        max_neighbors = max(1, min(max_neighbors, n_agents - 1)) if n_agents > 1 else 1

        neighbor_idx = np.zeros((n_envs, n_agents, max_neighbors), dtype=np.int64)
        neighbor_masks = np.zeros((n_envs, n_agents, max_neighbors, 1), dtype=np.float32)
        neighbor_obs = np.zeros((n_envs, n_agents, max_neighbors, obs_dim), dtype=np.float32)
        neighbor_malicious = np.zeros((n_envs, n_agents, max_neighbors, 1), dtype=np.float32)

        if n_agents <= 1:
            return neighbor_obs, neighbor_masks, neighbor_idx, neighbor_malicious

        if positions is None or alive is None:
            positions = np.zeros((n_envs, n_agents, 2), dtype=np.float32)
            alive = np.ones((n_envs, n_agents), dtype=np.float32)

        positions = np.asarray(positions, dtype=np.float32)
        alive = np.asarray(alive, dtype=np.float32)
        if alive.ndim == 3 and alive.shape[-1] == 1:
            alive = alive.squeeze(-1)
        if alive.ndim == 1:
            alive = np.broadcast_to(alive[None, :], (n_envs, n_agents))

        diff = positions[:, :, None, :] - positions[:, None, :, :]
        dist = np.linalg.norm(diff, axis=-1).astype(np.float32)  # [envs, agents, agents]
        for agent_id in range(n_agents):
            dist[:, agent_id, agent_id] = 1e9
        neighbor_idx = np.argsort(dist, axis=-1)[..., :max_neighbors].astype(np.int64)
        dist_k = np.take_along_axis(dist, neighbor_idx, axis=-1)

        comm_range = self._vita_comm_range()
        within = dist_k <= (comm_range + 1e-6)
        env_ids = np.arange(n_envs)[:, None, None]
        neighbor_alive = (alive[env_ids, neighbor_idx] > 0.5)
        self_alive = (alive > 0.5)
        combined = within & neighbor_alive & self_alive[..., None]
        neighbor_masks = combined.astype(np.float32)[..., None]
        if positions_ready is not None:
            ready = np.asarray(positions_ready, dtype=bool).reshape(n_envs)
            neighbor_masks[ready == False] = 0.0

        neighbor_obs = obs[env_ids, neighbor_idx]

        if comm_malicious_senders is None and self._vita_comm_malicious_prob > 0.0:
            comm_malicious_senders = self._vita_comm_malicious_senders
            if comm_malicious_senders is None or comm_malicious_senders.shape[:2] != (n_envs, n_agents):
                comm_malicious_senders = self._vita_sample_comm_malicious_senders(n_envs, n_agents)
        if comm_malicious_senders is not None:
            mal_mask = comm_malicious_senders[env_ids, neighbor_idx][..., None]
            mal_mask = mal_mask & (neighbor_masks > 0.5)
            neighbor_malicious = mal_mask.astype(np.float32)

        neighbor_malicious = neighbor_malicious * neighbor_masks

        return neighbor_obs, neighbor_masks, neighbor_idx, neighbor_malicious

    def _vita_sample_channel_effects(self, neighbor_masks, neighbor_idx, neighbor_malicious, *, eval_mode: bool = False):
        neighbor_masks = np.asarray(neighbor_masks, dtype=np.float32)
        neighbor_idx = np.asarray(neighbor_idx, dtype=np.int64)
        neighbor_malicious = np.asarray(neighbor_malicious, dtype=np.float32)
        n_envs, n_agents, max_neighbors, _ = neighbor_masks.shape
        channel_masks = neighbor_masks.copy()
        channel_noise = np.zeros((n_envs, n_agents, max_neighbors, self._vita_latent_dim), dtype=np.float32)
        attack_labels = np.zeros_like(neighbor_malicious, dtype=np.float32)
        stale_edges = np.zeros_like(neighbor_malicious, dtype=np.float32)
        drop_edges = np.zeros_like(neighbor_malicious, dtype=np.float32)

        if self._vita_comm_rng is None:
            return channel_masks, channel_noise, neighbor_malicious, drop_edges, stale_edges

        valid_edges = neighbor_masks > 0.5
        env_ids = np.arange(n_envs)[:, None, None]
        attack_drop_prob = self._vita_comm_attack_drop_prob if self._vita_comm_attack_enable else self._vita_comm_drop_prob
        attack_stale_prob = self._vita_comm_attack_stale_prob if self._vita_comm_attack_enable else 0.0
        attack_scope = self._vita_comm_attack_scope if self._vita_comm_attack_enable else "edge"

        if attack_drop_prob > 0.0:
            if attack_scope == "sender":
                sender_drop = self._vita_comm_rng.rand(n_envs, self.num_agents) < attack_drop_prob
                drop_mask = sender_drop[env_ids, neighbor_idx][..., None]
            else:
                drop_mask = (self._vita_comm_rng.rand(n_envs, n_agents, max_neighbors, 1) < attack_drop_prob)
            drop_mask = drop_mask & valid_edges
            if drop_mask.any():
                drop_edges = drop_mask.astype(np.float32)
                channel_masks = channel_masks * (1.0 - drop_edges)

        if attack_stale_prob > 0.0:
            if attack_scope == "sender":
                sender_stale = self._vita_comm_rng.rand(n_envs, self.num_agents) < attack_stale_prob
                stale_mask = sender_stale[env_ids, neighbor_idx][..., None]
            else:
                stale_mask = (self._vita_comm_rng.rand(n_envs, n_agents, max_neighbors, 1) < attack_stale_prob)
            stale_mask = stale_mask & valid_edges & (drop_edges < 0.5)
            if stale_mask.any():
                stale_edges = stale_mask.astype(np.float32)

        if drop_edges.any() or stale_edges.any():
            attack_labels = np.maximum(drop_edges, stale_edges)

        if self._vita_comm_noise_std > 0.0:
            noise = self._vita_comm_rng.normal(0.0, self._vita_comm_noise_std, size=channel_noise.shape).astype(np.float32)
            channel_noise += noise

        if np.any(neighbor_malicious > 0.5):
            base_std = self._vita_comm_noise_std if self._vita_comm_noise_std > 0.0 else 1.0
            std = float(max(1e-6, base_std) * max(0.0, self._vita_comm_malicious_noise_scale))
            mal_noise = self._vita_comm_rng.normal(0.0, std, size=channel_noise.shape).astype(np.float32)
            channel_noise += mal_noise * neighbor_malicious

        channel_noise = channel_noise * channel_masks
        combined_malicious = np.maximum(neighbor_malicious, attack_labels) * neighbor_masks
        return channel_masks, channel_noise, combined_malicious, drop_edges, stale_edges

    def _vita_apply_stale_context(
        self,
        neighbor_obs,
        neighbor_rnn_states,
        neighbor_actions,
        neighbor_idx,
        stale_edges,
        *,
        eval_mode: bool = False,
    ):
        stale_edges = np.asarray(stale_edges, dtype=np.float32)
        if not np.any(stale_edges > 0.5):
            return neighbor_obs, neighbor_rnn_states, neighbor_actions

        stale_obs, stale_rnn_states, stale_actions = self._vita_get_stale_context(neighbor_idx, eval_mode=eval_mode)
        if stale_obs is None:
            return neighbor_obs, neighbor_rnn_states, neighbor_actions

        stale_mask = stale_edges[..., 0] > 0.5
        out_obs = np.array(neighbor_obs, copy=True)
        out_rnn_states = np.array(neighbor_rnn_states, copy=True)
        out_obs[stale_mask] = stale_obs[stale_mask]
        out_rnn_states[stale_mask] = stale_rnn_states[stale_mask]

        out_actions = None if neighbor_actions is None else np.array(neighbor_actions, copy=True)
        if out_actions is not None and stale_actions is not None:
            out_actions[stale_mask] = stale_actions[stale_mask]

        return out_obs, out_rnn_states, out_actions

    def _vita_gather_neighbor_actions(self, actions, neighbor_idx):
        actions = np.asarray(actions)
        act_dim = int(self.envs.action_space[0].n)
        act_idx = actions.squeeze(-1).astype(np.int64)
        one_hot = np.eye(act_dim, dtype=np.float32)[act_idx]  # [envs, agents, act_dim]
        env_ids = np.arange(one_hot.shape[0])[:, None, None]
        return one_hot[env_ids, neighbor_idx]

    def _vita_gather_neighbor_rnn_states(self, rnn_states, neighbor_idx):
        rnn_states = np.asarray(rnn_states, dtype=np.float32)
        env_ids = np.arange(rnn_states.shape[0])[:, None, None]
        return rnn_states[env_ids, neighbor_idx]

    def _vita_update_meta(
        self,
        infos,
        *,
        dones_env=None,
        positions=None,
        alive=None,
        positions_ready=None,
    ) -> None:
        positions = self._vita_positions if positions is None else positions
        alive = self._vita_alive if alive is None else alive
        if positions_ready is None:
            positions_ready = self._vita_positions_ready
        is_training_meta = (positions is self._vita_positions) and (alive is self._vita_alive)
        if positions is None or alive is None:
            return

        for env_i, info in enumerate(infos):
            try:
                info0 = info[0]
            except Exception:
                info0 = info
            if not isinstance(info0, dict):
                continue
            pos = info0.get("agent_positions")
            am = info0.get("alive_mask")
            if pos is not None:
                positions[env_i] = np.asarray(pos, dtype=np.float32)
                if positions_ready is not None:
                    positions_ready[env_i] = True
            if am is not None:
                alive[env_i] = np.asarray(am, dtype=np.float32)

        if dones_env is not None:
            # VecEnv auto-reset replaces obs with the next episode, but infos still
            # belong to the terminal step. Zeroing positions here stacked every
            # unit at the origin and made the next collect fully connected.
            if positions_ready is not None:
                positions_ready[dones_env == True] = False
            alive[dones_env == True] = 1.0
            if is_training_meta:
                idx = np.asarray(dones_env, dtype=bool)
                if idx.any():
                    sampled = self._vita_sample_comm_malicious_senders(int(idx.sum()), self.num_agents)
                    if self._vita_comm_malicious_senders is None or self._vita_comm_malicious_senders.shape != alive.shape:
                        self._vita_comm_malicious_senders = np.zeros_like(alive, dtype=bool)
                    if sampled is None:
                        self._vita_comm_malicious_senders[idx] = False
                    else:
                        self._vita_comm_malicious_senders[idx] = sampled
                    profile_sampler = getattr(self, "_vita_sample_episode_attack_profiles", None)
                    if callable(profile_sampler):
                        sampled_profiles = profile_sampler(int(idx.sum()))
                    else:
                        sampled_profiles = {
                            "scale": np.ones(int(idx.sum()), dtype=np.float32),
                            "relative_epsilon": np.full(int(idx.sum()), self._vita_shared_attack_epsilon, dtype=np.float32),
                            "adaptive": np.zeros(int(idx.sum()), dtype=np.uint8),
                        }
                    sampled_scales = sampled_profiles["scale"]
                    current_scales = getattr(self, "_vita_train_attack_scales", None)
                    if current_scales is None or current_scales.shape != alive.shape[:1]:
                        self._vita_train_attack_scales = np.ones(alive.shape[0], dtype=np.float32)
                    self._vita_train_attack_scales[idx] = sampled_scales
                    if self._vita_train_attack_epsilons is None or self._vita_train_attack_epsilons.shape != alive.shape[:1]:
                        self._vita_train_attack_epsilons = np.full(alive.shape[0], self._vita_shared_attack_epsilon, dtype=np.float32)
                    self._vita_train_attack_epsilons[idx] = sampled_profiles["relative_epsilon"]
                    if self._vita_train_attack_adaptive is None or self._vita_train_attack_adaptive.shape != alive.shape[:1]:
                        self._vita_train_attack_adaptive = np.zeros(alive.shape[0], dtype=np.uint8)
                    self._vita_train_attack_adaptive[idx] = sampled_profiles["adaptive"]
                    node_sampled = self._vita_sample_node_attack_senders(
                        int(idx.sum()),
                        alive=alive[idx],
                        attack_scale=sampled_scales,
                        eval_mode=False,
                    )
                    if self._vita_node_attack_senders is None or self._vita_node_attack_senders.shape != alive.shape:
                        self._vita_node_attack_senders = np.zeros_like(alive, dtype=bool)
                    self._vita_node_attack_senders[idx] = node_sampled

    def log_train(self, train_infos, total_num_steps):
        train_infos["average_step_rewards"] = np.mean(self.buffer.rewards)
        for k, v in train_infos.items():
            if self.use_wandb:
                if wandb is None:
                    raise ImportError("wandb is required when `--use_wandb` is enabled. Please `pip install wandb`.")
                wandb.log({k: v}, step=total_num_steps)
            else:
                self.writter.add_scalars(k, {k: v}, total_num_steps)
    
    @torch.no_grad()
    def eval(self, total_num_steps):
        eval_battles_won = 0
        eval_episode = 0

        eval_episode_rewards = []
        one_episode_rewards = []

        eval_obs, eval_share_obs, eval_available_actions = self.eval_envs.reset()

        eval_rnn_states = np.zeros((self.n_eval_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
        eval_rnn_states_critic = np.zeros_like(eval_rnn_states)
        eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)
        sampled_value_debug = bool(
            self.algorithm_name == "rvita"
            and getattr(
                getattr(self.trainer.policy, "agent", None), "cfg", None
            ) is not None
            and getattr(
                self.trainer.policy.agent.cfg,
                "enable_sampled_message_value_debug",
                False,
            )
        )

        eval_positions = None
        eval_alive = None
        eval_prev_actions = None
        eval_comm_malicious_senders = None
        eval_node_attack_senders = None
        captured_eval_debug_steps = None
        captured_eval_debug_won = False
        captured_eval_debug_episode = -1
        prev_enable_act_debug = False
        eval_recovery_totals = {
            "diagnostic_count": 0.0,
            "recovery_error_sum": 0.0,
            "corrupted_error_sum": 0.0,
            "cosine_sum": 0.0,
            "sender_count": 0.0,
            "activation_mass": 0.0,
            "recoverable_activation_mass": 0.0,
            "drop_count": 0.0,
            "drop_recovery_error_sum": 0.0,
            "drop_corrupted_error_sum": 0.0,
            "perturb_count": 0.0,
            "perturb_recovery_error_sum": 0.0,
            "perturb_corrupted_error_sum": 0.0,
            "receiver_count": 0.0,
            "recovery_attention_mass_sum": 0.0,
            "drop_attention_mass_sum": 0.0,
            "perturb_attention_mass_sum": 0.0,
            "clean_attention_mass_sum": 0.0,
            "attention_entropy_sum": 0.0,
            "recovery_value_contribution_sum": 0.0,
            "clean_count": 0.0,
            "clean_value_contribution_sum": 0.0,
            "action_diagnostic_count": 0.0,
            "content_attention_l1_sum": 0.0,
            "content_action_kl_sum": 0.0,
            "content_action_flip_sum": 0.0,
            "content_comm_delta_norm_sum": 0.0,
        }
        eval_mechanism_totals = self._vita_new_mechanism_eval_totals()
        eval_attack_totals = {
            "affected_receivers": 0.0,
            "action_kl_sum": 0.0,
            "action_flip_rate_sum": 0.0,
            "objective_start_sum": 0.0,
            "objective_end_sum": 0.0,
            "objective_gain_sum": 0.0,
            "node_edges": 0.0,
            "link_edges": 0.0,
        }
        if self._uses_neighbor_comm():
            eval_positions = np.zeros((self.n_eval_rollout_threads, self.num_agents, 2), dtype=np.float32)
            eval_positions_ready = np.zeros(self.n_eval_rollout_threads, dtype=bool)
            eval_alive = np.ones((self.n_eval_rollout_threads, self.num_agents), dtype=np.float32)
            eval_comm_malicious_senders = self._vita_sample_comm_malicious_senders(
                self.n_eval_rollout_threads, self.num_agents
            )
            self._vita_eval_attack_scales = np.ones(
                self.n_eval_rollout_threads,
                dtype=np.float32,
            )
            eval_node_attack_senders = self._vita_sample_node_attack_senders(
                self.n_eval_rollout_threads,
                alive=eval_alive,
                attack_scale=self._vita_eval_attack_scales,
                eval_mode=True,
            )
            self._vita_eval_sender_reputation = self._vita_new_sender_reputation(
                self.n_eval_rollout_threads
            )
            self._vita_init_online_state(
                self.n_eval_rollout_threads,
                eval_mode=True,
            )
            self._vita_reset_context_history(eval_obs, eval_rnn_states, eval_mode=True)
        eval_debug_histories = None
        if self._uses_vita_eval_debug():
            prev_enable_act_debug = bool(getattr(self.trainer.policy, "enable_act_debug", False))
            self.trainer.policy.enable_act_debug = True
            self.trainer.policy.last_act_debug = {}
            eval_debug_histories = [[] for _ in range(self.n_eval_rollout_threads)]

        try:
            while True:
                self.trainer.prep_rollout()
                if self.algorithm_name == "mat" or self.algorithm_name == "mat_dec":
                    eval_actions, eval_rnn_states = \
                        self.trainer.policy.act(np.concatenate(eval_share_obs),
                                                np.concatenate(eval_obs),
                                                np.concatenate(eval_rnn_states),
                                                np.concatenate(eval_masks),
                                                np.concatenate(eval_available_actions),
                                                deterministic=True)
                else:
                    if self._uses_neighbor_comm():
                        raw_neighbor_obs, neighbor_masks, neighbor_idx, base_neighbor_malicious = self._vita_compute_neighbors(
                            eval_obs,
                            positions=eval_positions,
                            alive=eval_alive,
                            comm_malicious_senders=eval_comm_malicious_senders,
                            positions_ready=eval_positions_ready,
                        )
                        self._vita_predict_sender_reputation(eval_mode=True)
                        neighbor_node_prior = self._vita_gather_sender_reputation(
                            neighbor_idx,
                            eval_mode=True,
                        )
                        raw_neighbor_rnn_states = self._vita_gather_neighbor_rnn_states(eval_rnn_states, neighbor_idx)
                        neighbor_channel_masks, neighbor_channel_noise, neighbor_malicious, _drop_edges, stale_edges = self._vita_sample_channel_effects(
                            neighbor_masks,
                            neighbor_idx,
                            base_neighbor_malicious,
                            eval_mode=True,
                        )
                        node_attack_labels = self._vita_gather_node_attack_labels(
                            neighbor_idx,
                            neighbor_masks,
                            eval_node_attack_senders,
                        )
                        neighbor_node_attack_direction = self._vita_gather_node_attack_directions(
                            neighbor_idx,
                            neighbor_masks,
                            eval_node_attack_senders,
                            eval_mode=True,
                        )
                        joint_drop, joint_stale, joint_perturb, joint_noise = self._vita_sample_joint_link_effects(
                            neighbor_masks,
                            attack_scale=self._vita_eval_attack_scales,
                            eval_mode=True,
                        )
                        neighbor_channel_masks = neighbor_channel_masks * (1.0 - joint_drop)
                        stale_edges = np.maximum(stale_edges, joint_stale) * neighbor_channel_masks
                        neighbor_channel_noise = (neighbor_channel_noise + joint_noise) * neighbor_channel_masks
                        if self._vita_node_attack_enable:
                            neighbor_malicious = node_attack_labels
                        act_dim = int(self.eval_envs.action_space[0].n)
                        if eval_prev_actions is not None:
                            raw_neighbor_prev_actions = self._vita_gather_neighbor_actions(eval_prev_actions, neighbor_idx)
                        else:
                            raw_neighbor_prev_actions = np.zeros(
                                (raw_neighbor_obs.shape[0], raw_neighbor_obs.shape[1], raw_neighbor_obs.shape[2], act_dim),
                                dtype=np.float32,
                            )
                        neighbor_obs, neighbor_rnn_states, neighbor_prev_actions = self._vita_apply_stale_context(
                            raw_neighbor_obs,
                            raw_neighbor_rnn_states,
                            raw_neighbor_prev_actions,
                            neighbor_idx,
                            stale_edges,
                            eval_mode=True,
                        )
                        step_context_kwargs = {
                            "neighbor_actions": neighbor_prev_actions.reshape(
                                -1, neighbor_prev_actions.shape[2], neighbor_prev_actions.shape[3]
                            ),
                            "neighbor_malicious": neighbor_malicious.reshape(
                                -1, neighbor_malicious.shape[2], 1
                            ),
                            "neighbor_channel_masks": neighbor_channel_masks.reshape(
                                -1, neighbor_channel_masks.shape[2], 1
                            ),
                            "neighbor_channel_noise": neighbor_channel_noise.reshape(
                                -1, neighbor_channel_noise.shape[2], neighbor_channel_noise.shape[3]
                            ),
                        }
                        online_context = self._vita_prepare_online_context(
                            neighbor_idx,
                            neighbor_masks,
                            neighbor_channel_masks,
                            eval_node_attack_senders,
                            neighbor_node_attack_direction,
                            joint_perturb,
                            joint_noise,
                            eval_mode=True,
                        )
                        for key, value in online_context.items():
                            step_context_kwargs[key] = value.reshape(-1, value.shape[2], value.shape[3])
                        if self.algorithm_name == "rtarmac":
                            step_context_kwargs["neighbor_node_attack_direction"] = neighbor_node_attack_direction.reshape(
                                -1, neighbor_node_attack_direction.shape[2], neighbor_node_attack_direction.shape[3]
                            )
                            step_context_kwargs["neighbor_sender_ids"] = neighbor_idx.reshape(
                                -1, neighbor_idx.shape[2]
                            )
                            step_context_kwargs["neighbor_rnn_states"] = neighbor_rnn_states.reshape(
                                -1,
                                neighbor_rnn_states.shape[2],
                                neighbor_rnn_states.shape[3],
                                neighbor_rnn_states.shape[4],
                            )
                        else:
                            step_context_kwargs["neighbor_node_prior"] = neighbor_node_prior.reshape(
                                -1, neighbor_node_prior.shape[2], 1
                            )
                            step_context_kwargs["neighbor_node_attack_direction"] = neighbor_node_attack_direction.reshape(
                                -1, neighbor_node_attack_direction.shape[2], neighbor_node_attack_direction.shape[3]
                            )
                            step_context_kwargs["neighbor_sender_ids"] = neighbor_idx.reshape(
                                -1, neighbor_idx.shape[2]
                            )
                        self.trainer.policy.set_step_context(
                            neighbor_obs.reshape(-1, neighbor_obs.shape[2], neighbor_obs.shape[3]),
                            neighbor_masks.reshape(-1, neighbor_masks.shape[2], 1),
                            **step_context_kwargs,
                        )
                    if sampled_value_debug:
                        _, next_eval_critic = self.trainer.policy.get_values_with_state(
                            np.concatenate(eval_share_obs),
                            np.concatenate(eval_rnn_states_critic),
                            np.concatenate(eval_masks),
                        )
                        eval_rnn_states_critic = np.array(
                            np.split(
                                _t2n(next_eval_critic),
                                self.n_eval_rollout_threads,
                            )
                        )
                    eval_actions, eval_rnn_states = \
                        self.trainer.policy.act(np.concatenate(eval_obs),
                                                np.concatenate(eval_rnn_states),
                                                np.concatenate(eval_masks),
                                                np.concatenate(eval_available_actions),
                                                deterministic=True)
                if self._uses_neighbor_comm():
                    attack_debug = getattr(
                        self.trainer.policy, "last_attack_debug", {}
                    )
                    affected = float(
                        attack_debug.get("affected_receivers", 0.0)
                    )
                    if affected > 0.0:
                        eval_attack_totals["affected_receivers"] += affected
                        for key in (
                            "action_kl",
                            "action_flip_rate",
                            "objective_start",
                            "objective_end",
                            "objective_gain",
                        ):
                            eval_attack_totals[f"{key}_sum"] += (
                                float(attack_debug.get(key, 0.0)) * affected
                            )
                        eval_attack_totals["node_edges"] += float(
                            attack_debug.get("node_edges", 0.0)
                        )
                        eval_attack_totals["link_edges"] += float(
                            attack_debug.get("link_edges", 0.0)
                        )
                eval_actions = np.array(np.split(_t2n(eval_actions), self.n_eval_rollout_threads))
                eval_rnn_states = np.array(np.split(_t2n(eval_rnn_states), self.n_eval_rollout_threads))
                if self._uses_neighbor_comm() and self.algorithm_name == "rvita":
                    posterior = getattr(self.trainer.policy, "last_node_attack_posterior", None)
                    if posterior is not None:
                        posterior = np.asarray(posterior, dtype=np.float32).reshape(
                            neighbor_node_prior.shape
                        )
                        self._vita_update_sender_reputation(
                            neighbor_idx,
                            neighbor_channel_masks,
                            posterior,
                            eval_mode=True,
                        )
                    if self._vita_online_attribution_enable:
                        self._vita_update_online_state(
                            neighbor_idx,
                            neighbor_masks,
                            eval_mode=True,
                        )

                if eval_debug_histories is not None:
                    raw_step_debug = getattr(self.trainer.policy, "last_act_debug", {})
                    self._vita_accumulate_recovery_eval(
                        eval_recovery_totals,
                        raw_step_debug,
                    )
                    self._vita_accumulate_mechanism_eval(
                        eval_mechanism_totals,
                        raw_step_debug,
                    )
                    step_debug = self._vita_split_act_debug(
                        raw_step_debug,
                        self.n_eval_rollout_threads,
                    )
                    if step_debug is not None:
                        for env_i in range(self.n_eval_rollout_threads):
                            eval_debug_histories[env_i].append(
                                {key: np.array(value[env_i], copy=True) for key, value in step_debug.items()}
                            )

                eval_actions = self._sanitize_actions(eval_actions, eval_available_actions)
                eval_prev_actions = np.array(eval_actions, copy=True)
                if self._uses_neighbor_comm():
                    self._vita_push_context_history(eval_obs, eval_rnn_states, eval_actions, eval_mode=True)

                # Obser reward and next obs
                eval_obs, eval_share_obs, eval_rewards, eval_dones, eval_infos, eval_available_actions = self.eval_envs.step(eval_actions)
                one_episode_rewards.append(eval_rewards)

                eval_dones_env = np.all(eval_dones, axis=1)
                if self._uses_neighbor_comm():
                    next_eval_rnn_states = np.array(eval_rnn_states, copy=True)
                    next_eval_rnn_states[eval_dones_env == True] = 0.0
                    self._vita_patch_context_history_for_resets(
                        eval_dones_env,
                        eval_obs,
                        next_eval_rnn_states,
                        eval_mode=True,
                    )
                    self._vita_update_meta(
                        eval_infos,
                        dones_env=eval_dones_env,
                        positions=eval_positions,
                        alive=eval_alive,
                        positions_ready=eval_positions_ready,
                    )
                    self._vita_reset_sender_reputation_rows(eval_dones_env, eval_mode=True)
                    self._vita_reset_online_state(
                        eval_dones_env,
                        eval_mode=True,
                    )
                    idx = np.asarray(eval_dones_env, dtype=bool)
                    if idx.any():
                        sampled = self._vita_sample_comm_malicious_senders(int(idx.sum()), self.num_agents)
                        if eval_comm_malicious_senders is None or eval_comm_malicious_senders.shape != eval_alive.shape:
                            eval_comm_malicious_senders = np.zeros_like(eval_alive, dtype=bool)
                        if sampled is None:
                            eval_comm_malicious_senders[idx] = False
                        else:
                            eval_comm_malicious_senders[idx] = sampled
                        self._vita_eval_attack_scales[idx] = 1.0
                        node_sampled = self._vita_sample_node_attack_senders(
                            int(idx.sum()),
                            alive=eval_alive[idx],
                            attack_scale=self._vita_eval_attack_scales[idx],
                            eval_mode=True,
                        )
                        if eval_node_attack_senders is None or eval_node_attack_senders.shape != eval_alive.shape:
                            eval_node_attack_senders = np.zeros_like(eval_alive, dtype=bool)
                        eval_node_attack_senders[idx] = node_sampled

                eval_rnn_states[eval_dones_env == True] = np.zeros(((eval_dones_env == True).sum(), self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
                eval_rnn_states_critic[eval_dones_env == True] = np.zeros(
                    (
                        (eval_dones_env == True).sum(),
                        self.num_agents,
                        self.recurrent_N,
                        self.hidden_size,
                    ),
                    dtype=np.float32,
                )

                eval_masks = np.ones((self.all_args.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)
                eval_masks[eval_dones_env == True] = np.zeros(((eval_dones_env == True).sum(), self.num_agents, 1), dtype=np.float32)

                for eval_i in range(self.n_eval_rollout_threads):
                    if eval_dones_env[eval_i]:
                        eval_episode += 1
                        won = bool(eval_infos[eval_i][0]['won'])
                        eval_episode_rewards.append(np.sum(one_episode_rewards, axis=0))
                        one_episode_rewards = []
                        if won:
                            eval_battles_won += 1
                        if eval_debug_histories is not None:
                            if captured_eval_debug_steps is None and eval_debug_histories[eval_i]:
                                captured_eval_debug_steps = list(eval_debug_histories[eval_i])
                                captured_eval_debug_won = won
                                captured_eval_debug_episode = int(eval_episode)
                            eval_debug_histories[eval_i] = []

                if eval_episode >= self.all_args.eval_episodes:
                    eval_episode_rewards = np.array(eval_episode_rewards)
                    eval_env_infos = {'eval_average_episode_rewards': eval_episode_rewards}                
                    self.log_env(eval_env_infos, total_num_steps)
                    eval_win_rate = eval_battles_won/eval_episode
                    print("eval win rate is {}.".format(eval_win_rate))
                    if self.use_wandb:
                        if wandb is None:
                            raise ImportError("wandb is required when `--use_wandb` is enabled. Please `pip install wandb`.")
                        wandb.log({"eval_win_rate": eval_win_rate}, step=total_num_steps)
                    else:
                        self.writter.add_scalars("eval_win_rate", {"eval_win_rate": eval_win_rate}, total_num_steps)

                    eval_debug_path = None
                    best_eval_debug_path = None
                    if captured_eval_debug_steps is not None:
                        eval_debug_path = self._vita_save_eval_debug_episode(
                            captured_eval_debug_steps,
                            total_num_steps,
                            captured_eval_debug_episode,
                            captured_eval_debug_won,
                            float(eval_win_rate),
                            tag="latest",
                        )
                        if float(eval_win_rate) >= float(self._vita_best_eval_debug_score):
                            self._vita_best_eval_debug_score = float(eval_win_rate)
                            best_eval_debug_path = self._vita_save_eval_debug_episode(
                                captured_eval_debug_steps,
                                total_num_steps,
                                captured_eval_debug_episode,
                                captured_eval_debug_won,
                                float(eval_win_rate),
                                tag="best",
                            )

                    update = int(total_num_steps // (self.episode_length * self.n_rollout_threads))
                    payload = {
                        "phase": "eval",
                        "update": update,
                        "total_env_steps": int(total_num_steps),
                        "eval_win_rate": float(eval_win_rate),
                        "eval_episode_reward": float(eval_episode_rewards.mean()) if eval_episode_rewards.size else 0.0,
                    }
                    attack_count = eval_attack_totals["affected_receivers"]
                    if attack_count > 0.0:
                        payload.update(
                            {
                                "eval_attack_affected_receivers": float(
                                    attack_count
                                ),
                                "eval_attack_action_kl": float(
                                    eval_attack_totals["action_kl_sum"]
                                    / attack_count
                                ),
                                "eval_attack_action_flip_rate": float(
                                    eval_attack_totals["action_flip_rate_sum"]
                                    / attack_count
                                ),
                                "eval_attack_objective_start": float(
                                    eval_attack_totals["objective_start_sum"]
                                    / attack_count
                                ),
                                "eval_attack_objective_end": float(
                                    eval_attack_totals["objective_end_sum"]
                                    / attack_count
                                ),
                                "eval_attack_objective_gain": float(
                                    eval_attack_totals["objective_gain_sum"]
                                    / attack_count
                                ),
                                "eval_attack_node_edges": float(
                                    eval_attack_totals["node_edges"]
                                ),
                                "eval_attack_link_edges": float(
                                    eval_attack_totals["link_edges"]
                                ),
                            }
                        )
                    if self._vita_online_attribution_enable:
                        summary_bytes = (
                            self._vita_eval_online_summary_bytes
                            / max(self._vita_eval_online_summary_steps, 1)
                        )
                        payload["online_summary_bytes_per_agent_step"] = float(
                            summary_bytes
                        )
                        payload["online_summary_message_byte_ratio"] = float(
                            summary_bytes
                            / max(4 * int(self._vita_latent_dim), 1)
                        )
                    recovery_summary = self._vita_recovery_eval_summary(
                        eval_recovery_totals
                    )
                    payload.update(recovery_summary)
                    payload.update(
                        self._vita_mechanism_eval_summary(
                            eval_mechanism_totals,
                            recovery_summary,
                        )
                    )
                    if eval_debug_path is not None:
                        payload["eval_debug_path"] = str(eval_debug_path)
                    if best_eval_debug_path is not None:
                        payload["best_eval_debug_path"] = str(best_eval_debug_path)
                    self.log_json(payload, step=update)
                    break
        finally:
            if self._uses_vita_eval_debug():
                self.trainer.policy.enable_act_debug = prev_enable_act_debug
                self.trainer.policy.last_act_debug = {}
                self.trainer.policy.last_eval_critic_value = None
