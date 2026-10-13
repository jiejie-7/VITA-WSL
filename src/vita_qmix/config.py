from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import yaml

PYMARL_SHA = "8ccac7c5aa134422a2e3009be735d23cdf8ce2f8"
VITA_SHA = "9c9aa27dc677328b2792bc957493fa13e0249ae0"
ARCHIVE_SHA256 = "66d1e376ec70d2f931f8f78179793e2ac9e105253ed1287df8baf8bdba8612c7"
REFERENCE_STEPS_PER_UPDATE = 3200
ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "external" / "pymarl2"


def merge(base, override):
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(method, map_name, overrides=None):
    if method not in {"vita_qmix", "qmix", "qmix_att"}:
        raise ValueError(method)
    if map_name not in {"MMM2", "1o_2r_vs_4r", "6h_vs_8z"}:
        raise ValueError(map_name)
    backbone = (overrides or {}).get("comm_backbone", "legacy")
    recipe = "qmix_att" if method == "qmix_att" or backbone == "native_qmix_att" else "qmix"
    config = {}
    for path in (UPSTREAM / "src/config/default.yaml",
                 UPSTREAM / "src/config/envs/sc2.yaml",
                 UPSTREAM / f"src/config/algs/{recipe}.yaml"):
        merge(config, yaml.safe_load(path.read_text()))
    reference = json.loads((ROOT / "configs/vita_qmix/reference_args.json").read_text())
    config.update(method=method, reference=reference["parsed"], seed=1,
                  communication=method == "vita_qmix", attack_scenario="mixed",
                  eval_scenario="seen_random_joint", eval_epsilon=0.8,
                  eval_scale=1.0, pgd_steps=5, pgd_step_size=0.5,
                  topology="local", comm_sight_range=9.0, max_neighbors=5,
                  comm_schedule="immediate", comm_input="augmented", comm_fusion="concat",
                  comm_backbone="legacy",
                  activation_checkpoint=True, clean_transport_shortcut=True,
                  cache_transport_directions=True, activation_checkpoint_stride=1,
                  save_model=True, evaluate=False, checkpoint_path="",
                  pymarl2_sha=PYMARL_SHA, vita_source_sha=VITA_SHA)
    # Map overlays also encode the pinned recipes' documented map-specific knobs.
    config["env_args"].update(map_name=map_name, game_version="4.10", difficulty="7")
    merge(config, yaml.safe_load((ROOT / f"configs/vita_qmix/{map_name}.yaml").read_text()))
    if method != "vita_qmix":
        config.update(attack_scenario="clean", eval_scenario="clean")
    merge(config, overrides or {})
    # NQLearner treats the absent upstream attention-recipe flag as False.
    config.setdefault("q_lambda", False)
    for key, choices in (("comm_schedule", {"immediate", "reference"}),
                         ("comm_input", {"augmented", "observation"}),
                         ("comm_fusion", {"concat", "residual", "native_concat"}),
                         ("comm_backbone", {"legacy", "native_qmix_att"})):
        if config[key] not in choices:
            raise ValueError(f"Unknown {key}: {config[key]}")
    if config["comm_backbone"] == "native_qmix_att":
        if method != "vita_qmix" or config["comm_input"] != "augmented" or config["comm_fusion"] != "native_concat":
            raise ValueError("native_qmix_att requires vita_qmix, augmented input and native_concat")
        if config["agent"] != "att_rnn" or config["att_heads"] < 1 or config["att_embed_dim"] < 1:
            raise ValueError("Native attention requires the pinned att_rnn recipe")
    elif config["comm_fusion"] == "native_concat":
        raise ValueError("native_concat is only valid with the native_qmix_att backbone")
    if (not isinstance(config["activation_checkpoint_stride"], int) or
            isinstance(config["activation_checkpoint_stride"], bool) or
            config["activation_checkpoint_stride"] < 1):
        raise ValueError("activation_checkpoint_stride must be a positive integer")
    scenarios = {"clean", "mixed", "seen_random_joint", "gaussian_joint", "pgd_joint"}
    if config["attack_scenario"] not in {"clean", "mixed"} or config["eval_scenario"] not in scenarios:
        raise ValueError("Unknown training/evaluation attack scenario")
    if config["reference"]["vita_attack_adaptive_fraction"] != 0:
        raise ValueError("This migration audits random-only mixed_adaptive, not online adversarial training")
    if config.get("use_per", False) or config.get("accumulated_episodes"):
        raise ValueError("This adapter implements the official uniform full-episode replay recipe")
    if config["topology"] != "local":
        raise ValueError("Only the audited VITA local graph is enabled")
    if method != "vita_qmix" and (config["attack_scenario"] != "clean" or config["eval_scenario"] != "clean"):
        raise ValueError("Native QMIX/QMIX-att entries are clean-only; no communication attack adapter")
    config["device"] = "cuda" if config["use_cuda"] else "cpu"
    return SimpleNamespace(**config)


def vita_config(args, obs_dim, state_dim, n_actions):
    from src.vita.agent import VITAAgentConfig
    p = args.reference
    values = {field.name: p["vita_" + field.name] for field in dataclasses.fields(VITAAgentConfig)
              if "vita_" + field.name in p}
    values.update(obs_dim=obs_dim, state_dim=state_dim, action_dim=n_actions,
                  hidden_dim=p["hidden_size"], recurrent_backbone=not p["vita_feed_forward_backbone"],
                  use_feature_normalization=p["use_feature_normalization"],
                  use_orthogonal=p["use_orthogonal"], use_relu=p["use_ReLU"],
                  layer_n=p["layer_N"], policy_gain=p["gain"],
                  enable_trust=not p["vita_disable_trust"],
                  enable_edge_trust=not p["vita_disable_edge_trust"],
                  enable_kl=not p["vita_disable_kl"],
                  trust_use_utility_for_gate=not p["vita_trust_disable_utility_gate"],
                  max_neighbors=min(args.max_neighbors, args.n_agents - 1))
    cfg = VITAAgentConfig(**values)
    inactive = (cfg.enable_kl, not cfg.bypass_vib, cfg.enable_belief_router,
                cfg.enable_dynamic_topk, cfg.enable_risk_constrained_routing,
                cfg.enable_recovery_aware_gate, cfg.enable_online_spatiotemporal_attribution,
                cfg.enable_online_abstention_attention, cfg.trust_action_loss_weight != 0,
                cfg.trust_counterfactual_weight != 0, cfg.trust_consistency_weight != 0)
    if any(inactive) or cfg.message_recovery_mode != "learned" or not cfg.recurrent_backbone:
        raise ValueError("Only the audited active recurrent VITA path is supported")
    return cfg


def schedule(args, t_env):
    if t_env < 0:
        raise ValueError("t_env must be non-negative")
    p = args.reference
    def steps(key):
        return p[key] * REFERENCE_STEPS_PER_UPDATE
    def coeff(elapsed, warmup):
        return 0.0 if elapsed <= 0 else (1.0 if warmup <= 0 else min(1.0, elapsed / warmup))
    if args.comm_schedule == "immediate":
        comm = 1.0
    else:
        elapsed = t_env - steps("vita_comm_delay_updates")
        one, two = steps("vita_comm_warmup_updates"), steps("vita_comm_full_warmup_updates")
        if elapsed <= 0:
            comm = 0.0
        elif one > 0 and elapsed <= one:
            comm = min(0.5, 0.5 * elapsed / one)
        elif two <= 0:
            comm = 1.0 if elapsed > one else 0.0
        else:
            comm = min(1.0, 0.5 + 0.5 * min(max(elapsed - max(one, 0), 0), two) / two)
    gate = coeff(t_env - steps("vita_trust_gate_delay_updates"), steps("vita_trust_gate_warmup_updates"))
    trust = p["vita_trust_lambda"] * coeff(t_env - steps("vita_trust_loss_delay_updates"),
                                         steps("vita_trust_loss_warmup_updates"))
    return dict(comm=comm, gate=gate, trust=trust, t_env=int(t_env))


def source_hashes():
    paths = ["src/vita/agent.py", "src/robust_comm_attack/protocol.py"]
    paths += [str(p.relative_to(ROOT)) for p in sorted((ROOT / "src/vita/components").glob("*.py"))]
    return {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in paths}


def verify_upstream():
    path = ROOT / "configs/vita_qmix/pymarl2.lock.json"
    lock = json.loads(path.read_text())
    if lock["sha"] != PYMARL_SHA or lock["archive_sha256"] != ARCHIVE_SHA256:
        raise RuntimeError("PyMARL2 dependency lock does not match the audited release")
    for name, expected in lock["files"].items():
        if hashlib.sha256((UPSTREAM / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Pinned PyMARL2 was modified: {name}")
