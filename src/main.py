from __future__ import annotations

import argparse
import copy
from pathlib import Path

from src.algorithms.onpolicy_baseline import run_onpolicy_football, run_onpolicy_smac
from src.utils import load_config, set_seed


def _apply_runtime_overrides(
    cfg: dict,
    *,
    seed: int | None,
    eval_only: bool = False,
    model_dir: str | None = None,
    eval_episodes: int | None = None,
    recovery_mode: str | None = None,
    updates: int | None = None,
    disable_online_attribution: bool = False,
    freeze_message_representation: bool = False,
    attack_operator: str | None = None,
    attack_epsilon: float | None = None,
    attack_pgd_steps: int | None = None,
    attack_pgd_step_size: float | None = None,
    attack_training_mode: str | None = None,
    attack_adaptive_fraction: float | None = None,
    attack_epsilon_min: float | None = None,
    attack_epsilon_max: float | None = None,
    online_routing_mode: str | None = None,
) -> dict:
    effective_cfg = copy.deepcopy(cfg)
    if seed is not None:
        effective_cfg["seed"] = int(seed)
    if recovery_mode is not None:
        effective_cfg.setdefault("model", {})["message_recovery_mode"] = str(recovery_mode)
    if eval_episodes is not None:
        effective_cfg.setdefault("train", {})["eval_episodes"] = int(eval_episodes)
    if updates is not None:
        effective_cfg.setdefault("train", {})["updates"] = int(updates)
    if disable_online_attribution:
        model_cfg = effective_cfg.setdefault("model", {})
        model_cfg["enable_online_spatiotemporal_attribution"] = False
        model_cfg["enable_online_abstention_attention"] = False
    if freeze_message_representation:
        effective_cfg.setdefault("model", {})["freeze_message_representation"] = True
    model_cfg = effective_cfg.setdefault("model", {})
    if online_routing_mode is not None:
        model_cfg["online_routing_mode"] = str(online_routing_mode)
    if attack_operator is not None:
        model_cfg["shared_attack_operator"] = str(attack_operator)
    if attack_epsilon is not None:
        if float(attack_epsilon) < 0.0:
            raise ValueError("--attack-epsilon must be non-negative")
        model_cfg["shared_attack_epsilon"] = float(attack_epsilon)
    if attack_pgd_steps is not None:
        if int(attack_pgd_steps) <= 0:
            raise ValueError("--attack-pgd-steps must be positive")
        model_cfg["attack_pgd_steps"] = int(attack_pgd_steps)
    if attack_pgd_step_size is not None:
        if float(attack_pgd_step_size) <= 0.0:
            raise ValueError("--attack-pgd-step-size must be positive")
        model_cfg["attack_pgd_step_size"] = float(attack_pgd_step_size)
    if attack_training_mode is not None:
        model_cfg["attack_training_mode"] = str(attack_training_mode)
    if attack_adaptive_fraction is not None:
        model_cfg["attack_adaptive_fraction"] = float(attack_adaptive_fraction)
    if attack_epsilon_min is not None:
        model_cfg["attack_epsilon_min"] = float(attack_epsilon_min)
    if attack_epsilon_max is not None:
        model_cfg["attack_epsilon_max"] = float(attack_epsilon_max)
    if (
        model_cfg.get("shared_attack_operator") == "decision_aware_l2_pgd"
        and not eval_only
    ):
        raise ValueError("decision-aware L2 PGD requires --eval-only")
    if eval_only:
        if not model_dir:
            raise ValueError("--model-dir is required with --eval-only")
        onpolicy_cfg = effective_cfg.setdefault("onpolicy", {})
        onpolicy_cfg["eval_only"] = True
        onpolicy_cfg["model_dir"] = str(Path(model_dir).expanduser().resolve())
    return effective_cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MAPPO/VITA on supported on-policy environments.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--log-dir", type=str, default="logs", help="Directory for logs.")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override the seed in the YAML config for this run.",
    )
    parser.add_argument("--eval-only", action="store_true", help="Load a checkpoint and evaluate once.")
    parser.add_argument("--model-dir", type=str, default=None, help="Directory containing actor.pt and critic.pt.")
    parser.add_argument("--eval-episodes", type=int, default=None, help="Override evaluation episode count.")
    parser.add_argument("--updates", type=int, default=None, help="Override PPO update count.")
    parser.add_argument(
        "--disable-online-attribution",
        action="store_true",
        help="Disable online spatiotemporal routing for a paired control run.",
    )
    parser.add_argument(
        "--freeze-message-representation",
        action="store_true",
        help="Freeze actor/communication encoders for a fair warm-start control.",
    )
    parser.add_argument(
        "--attack-operator",
        choices=["norm_bounded_random", "decision_aware_l2_pgd"],
        default=None,
        help="Override the shared node-link content attack operator.",
    )
    parser.add_argument(
        "--attack-epsilon",
        type=float,
        default=None,
        help="Override the shared norm-preserving L2 chord budget.",
    )
    parser.add_argument("--attack-pgd-steps", type=int, default=None)
    parser.add_argument("--attack-pgd-step-size", type=float, default=None)
    parser.add_argument("--attack-training-mode", choices=["fixed", "mixed", "mixed_adaptive"], default=None)
    parser.add_argument("--attack-adaptive-fraction", type=float, default=None)
    parser.add_argument("--attack-epsilon-min", type=float, default=None)
    parser.add_argument("--attack-epsilon-max", type=float, default=None)
    parser.add_argument(
        "--online-routing-mode",
        choices=["probe_only", "attention_only", "recovery_only", "joint"],
        default=None,
        help="Restrict online attribution to a diagnostic communication path.",
    )
    parser.add_argument(
        "--recovery-mode",
        choices=[
            "off", "reopen_only", "context", "consensus", "learned", "oracle",
            "oracle_drop", "oracle_perturb", "oracle_all",
            "learned_oracle_trigger", "oracle_quality_choice",
            "oracle_link_quality_choice",
        ],
        default=None,
        help="Override the message recovery intervention for controlled evaluation.",
    )
    args = parser.parse_args()
    if args.recovery_mode in {"oracle_quality_choice", "oracle_link_quality_choice"} and not args.eval_only:
        parser.error("oracle quality choices are evaluation-only")

    cfg = _apply_runtime_overrides(
        load_config(args.config),
        seed=args.seed,
        eval_only=args.eval_only,
        model_dir=args.model_dir,
        eval_episodes=args.eval_episodes,
        recovery_mode=args.recovery_mode,
        updates=args.updates,
        disable_online_attribution=args.disable_online_attribution,
        freeze_message_representation=args.freeze_message_representation,
        attack_operator=args.attack_operator,
        attack_epsilon=args.attack_epsilon,
        attack_pgd_steps=args.attack_pgd_steps,
        attack_pgd_step_size=args.attack_pgd_step_size,
        attack_training_mode=args.attack_training_mode,
        attack_adaptive_fraction=args.attack_adaptive_fraction,
        attack_epsilon_min=args.attack_epsilon_min,
        attack_epsilon_max=args.attack_epsilon_max,
        online_routing_mode=args.online_routing_mode,
    )
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    algo_name = str(cfg.get("algorithm", "mappo")).lower()
    env_name = str(cfg.get("env", {}).get("name", "smac")).lower()

    run_dir = Path(args.log_dir) / str(algo_name)
    if env_name == "smac":
        run_onpolicy_smac(cfg, config_path=Path(args.config), run_dir=run_dir)
    elif env_name in {"football", "grf"}:
        run_onpolicy_football(cfg, config_path=Path(args.config), run_dir=run_dir)
    else:
        raise ValueError(f"Unsupported environment: {env_name!r}. Supported: smac, football/grf.")


if __name__ == "__main__":
    main()
