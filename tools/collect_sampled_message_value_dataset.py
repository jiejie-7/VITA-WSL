#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.algorithms.onpolicy_baseline import run_onpolicy_smac
from src.utils import load_config, set_seed
from tools.collect_clean_communication_dataset import (
    DEFAULT_CONFIG,
    DEFAULT_MODEL_DIR,
    _CleanRolloutCapture,
    _disable_all_attacks,
    _sha256_file,
)


OUTPUT_ROOT = ROOT / "runs/structural_attribution/stage6_message_value"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect one-edge stochastic counterfactual value samples."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    return parser.parse_args()


def discounted_return_to_go(reward: np.ndarray, gamma: float) -> np.ndarray:
    if reward.ndim != 3:
        raise ValueError("reward must have shape [T, receiver, 1]")
    output = np.zeros_like(reward, dtype=np.float32)
    running = np.zeros_like(reward[0], dtype=np.float32)
    for time_index in range(reward.shape[0] - 1, -1, -1):
        running = reward[time_index].astype(np.float32) + float(gamma) * running
        output[time_index] = running
    return output


def generalized_advantage_estimate(
    reward: np.ndarray,
    value: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> np.ndarray:
    if reward.shape != value.shape or reward.ndim != 3:
        raise ValueError("reward and value must share shape [T, receiver, 1]")
    output = np.zeros_like(reward, dtype=np.float32)
    running = np.zeros_like(reward[0], dtype=np.float32)
    next_value = np.zeros_like(value[0], dtype=np.float32)
    for time_index in range(reward.shape[0] - 1, -1, -1):
        delta = (
            reward[time_index].astype(np.float32)
            + float(gamma) * next_value
            - value[time_index].astype(np.float32)
        )
        running = delta + float(gamma) * float(gae_lambda) * running
        output[time_index] = running
        next_value = value[time_index].astype(np.float32)
    return output


class _ValueRolloutCapture(_CleanRolloutCapture):
    def __init__(
        self,
        *args: Any,
        gamma: float,
        gae_lambda: float,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)

    def install(self) -> None:
        previous_debug = bool(getattr(self.policy, "enable_act_debug", False))
        previous_value_debug = bool(
            self.agent.cfg.enable_sampled_message_value_debug
        )
        self.policy.enable_act_debug = True
        self.agent.cfg.enable_sampled_message_value_debug = True
        super().install()
        self._restorers.append(
            lambda: setattr(self.policy, "enable_act_debug", previous_debug)
        )
        self._restorers.append(
            lambda: setattr(
                self.agent.cfg,
                "enable_sampled_message_value_debug",
                previous_value_debug,
            )
        )

    def _install_step_tracking(self) -> None:
        original = self.runner.eval_envs.step

        def wrapped(_env_self: Any, actions: np.ndarray):
            result = original(actions)
            rewards = np.asarray(result[2], dtype=np.float32)
            dones = np.asarray(result[3], dtype=bool)
            if rewards.ndim == 2:
                rewards = rewards[..., None]
            for env_index in range(self.n_envs):
                key = (int(env_index), int(self._episode_counter[env_index]))
                if key not in self._records or not self._records[key]:
                    raise RuntimeError("environment step has no matching policy sample")
                self._records[key][-1]["reward"] = rewards[env_index].copy()
            done_env = np.all(dones, axis=1)
            for env_index in range(self.n_envs):
                key = (int(env_index), int(self._episode_counter[env_index]))
                if bool(done_env[env_index]):
                    self._completion_order.append(key)
                    self._episode_counter[env_index] += 1
                    self._time_index[env_index] = 0
                else:
                    self._time_index[env_index] += 1
            return result

        self.runner.eval_envs.step = types.MethodType(wrapped, self.runner.eval_envs)
        self._restorers.append(
            lambda: setattr(self.runner.eval_envs, "step", original)
        )

    def _record_step(self) -> None:
        if self._latest_neighbor_index is None:
            raise RuntimeError("neighbor graph was not captured before policy.act")
        debug = self.policy.last_act_debug
        required = {
            "sampled_value_received_messages",
            "sampled_value_receiver_feature",
            "sampled_value_edge_index",
            "sampled_value_has_valid",
            "sampled_value_log_prob_delta",
            "node_attack_mask",
            "edge_attack_mask",
            "edge_drop_mask",
            "edge_corrupt_mask",
            "edge_utility",
            "edge_attention_weight",
            "edge_value_contribution",
        }
        missing = sorted(required.difference(debug))
        if missing:
            raise RuntimeError(f"policy debug is missing R006 fields: {missing}")

        env_count = self.n_envs
        receiver_count = self.num_agents
        neighbor_index = np.asarray(self._latest_neighbor_index, dtype=np.int64)
        max_neighbors = neighbor_index.shape[-1]

        def shaped(name: str) -> np.ndarray:
            value = np.asarray(debug[name])
            expected = env_count * receiver_count
            if value.shape[0] != expected:
                raise ValueError(f"{name} has incompatible batch shape {value.shape}")
            return value.reshape(env_count, receiver_count, *value.shape[1:])

        messages = shaped("sampled_value_received_messages")
        receiver_feature = shaped("sampled_value_receiver_feature")
        selected_index = shaped("sampled_value_edge_index").astype(np.int64)
        selected_valid = shaped("sampled_value_has_valid").astype(bool)
        log_prob_delta = shaped("sampled_value_log_prob_delta")
        raw_state_value = getattr(self.policy, "last_eval_critic_value", None)
        if raw_state_value is None:
            raise RuntimeError("Runner did not provide the current centralized critic value")
        state_value = np.asarray(raw_state_value, dtype=np.float32)
        if state_value.shape != (env_count * receiver_count, 1):
            raise ValueError(
                f"centralized critic value has incompatible shape {state_value.shape}"
            )
        state_value = state_value.reshape(env_count, receiver_count, 1)
        node_attack = shaped("node_attack_mask")
        edge_attack = shaped("edge_attack_mask")
        edge_drop = shaped("edge_drop_mask")
        edge_corrupt = shaped("edge_corrupt_mask")
        old_utility = shaped("edge_utility")
        edge_attention = shaped("edge_attention_weight")
        edge_contribution = shaped("edge_value_contribution")

        safe_index = np.clip(selected_index[..., 0], 0, max_neighbors - 1)
        gather_message = safe_index[..., None, None]
        gather_message = np.broadcast_to(
            gather_message, (*safe_index.shape, 1, messages.shape[-1])
        )
        selected_message = np.take_along_axis(
            messages, gather_message, axis=2
        ).squeeze(2)

        def gather_edge(values: np.ndarray) -> np.ndarray:
            index = safe_index[..., None, None]
            return np.take_along_axis(values, index, axis=2).squeeze(2)

        selected_sender = np.take_along_axis(
            neighbor_index, safe_index[..., None], axis=2
        ).squeeze(2)
        valid_float = selected_valid.astype(np.float32)
        selected_message *= valid_float
        selected_sender = np.where(selected_valid[..., 0], selected_sender, -1)

        for env_index in range(env_count):
            key = (int(env_index), int(self._episode_counter[env_index]))
            self._records.setdefault(key, []).append(
                {
                    "time_index": np.asarray(
                        self._time_index[env_index], dtype=np.int32
                    ),
                    "message": selected_message[env_index].astype(
                        np.float16, copy=True
                    ),
                    "receiver_feature": receiver_feature[env_index].astype(
                        np.float16, copy=True
                    ),
                    "sender_index": selected_sender[env_index].astype(
                        np.int16, copy=True
                    ),
                    "sample_valid": selected_valid[env_index].astype(
                        np.uint8, copy=True
                    ),
                    "log_prob_delta": log_prob_delta[env_index].astype(
                        np.float32, copy=True
                    ),
                    "state_value": state_value[env_index].astype(
                        np.float32, copy=True
                    ),
                    "node_attack": gather_edge(node_attack)[env_index].astype(
                        np.uint8, copy=True
                    ),
                    "edge_attack": gather_edge(edge_attack)[env_index].astype(
                        np.uint8, copy=True
                    ),
                    "edge_drop": gather_edge(edge_drop)[env_index].astype(
                        np.uint8, copy=True
                    ),
                    "edge_corrupt": gather_edge(edge_corrupt)[env_index].astype(
                        np.uint8, copy=True
                    ),
                    "old_utility": gather_edge(old_utility)[env_index].astype(
                        np.float32, copy=True
                    ),
                    "selected_attention": gather_edge(edge_attention)[
                        env_index
                    ].astype(np.float32, copy=True),
                    "selected_value_contribution": gather_edge(edge_contribution)[
                        env_index
                    ].astype(np.float32, copy=True),
                }
            )

    def save(self) -> dict[str, Any]:
        if self._agent_sha256_before != self._agent_sha256_after:
            raise RuntimeError("frozen VITA agent parameters changed during collection")
        selected = self._selected_episodes()
        for key in selected:
            if any("reward" not in record for record in self._records[key]):
                raise RuntimeError(f"episode {key} contains a sample without reward")
        lengths = np.asarray(
            [len(self._records[key]) for key in selected], dtype=np.int32
        )
        episode_count = len(selected)
        max_time = int(lengths.max())
        sample = self._records[selected[0]][0]
        receiver_count, message_dim = sample["message"].shape
        receiver_dim = sample["receiver_feature"].shape[-1]

        message = np.zeros(
            (episode_count, max_time, receiver_count, message_dim),
            dtype=np.float16,
        )
        receiver_feature = np.zeros(
            (episode_count, max_time, receiver_count, receiver_dim),
            dtype=np.float16,
        )
        sender_index = np.full(
            (episode_count, max_time, receiver_count), -1, dtype=np.int16
        )
        sample_valid = np.zeros(
            (episode_count, max_time, receiver_count, 1), dtype=np.uint8
        )
        scalar_names = (
            "log_prob_delta",
            "state_value",
            "node_attack",
            "edge_attack",
            "edge_drop",
            "edge_corrupt",
            "old_utility",
            "selected_attention",
            "selected_value_contribution",
        )
        scalars = {
            name: np.zeros_like(
                sample_valid,
                dtype=(
                    np.float32
                    if name in {
                        "log_prob_delta",
                        "state_value",
                        "selected_attention",
                        "selected_value_contribution",
                    }
                    else np.uint8
                ),
            )
            for name in scalar_names
        }
        reward = np.zeros_like(sample_valid, dtype=np.float32)
        return_to_go = np.zeros_like(reward)
        gae_advantage = np.zeros_like(reward)

        for episode_index, key in enumerate(selected):
            episode_reward = []
            for time_index, record in enumerate(self._records[key]):
                if int(record["time_index"]) != time_index:
                    raise RuntimeError(f"non-contiguous time index in episode {key}")
                message[episode_index, time_index] = record["message"]
                receiver_feature[episode_index, time_index] = record[
                    "receiver_feature"
                ]
                sender_index[episode_index, time_index] = record["sender_index"]
                sample_valid[episode_index, time_index] = record["sample_valid"]
                for name in scalar_names:
                    scalars[name][episode_index, time_index] = record[name]
                reward[episode_index, time_index] = record["reward"]
                episode_reward.append(record["reward"])
            return_to_go[episode_index, : lengths[episode_index]] = (
                discounted_return_to_go(
                    np.asarray(episode_reward, dtype=np.float32), self.gamma
                )
            )
            gae_advantage[episode_index, : lengths[episode_index]] = (
                generalized_advantage_estimate(
                    reward[episode_index, : lengths[episode_index]],
                    scalars["state_value"][
                        episode_index, : lengths[episode_index]
                    ],
                    self.gamma,
                    self.gae_lambda,
                )
            )

        valid_count = int(sample_valid.sum())
        if valid_count <= 0:
            raise RuntimeError("R006 collection produced no valid sampled edges")
        actor_path = self.model_dir / "actor.pt"
        metadata = {
            "format": "vita_r006_sampled_message_value_v1",
            "collection_seed": self.collection_seed,
            "episodes": episode_count,
            "episode_lengths": lengths.tolist(),
            "num_agents": receiver_count,
            "message_dim": message_dim,
            "receiver_feature_dim": receiver_dim,
            "valid_sample_count": valid_count,
            "gamma": self.gamma,
            "gae_lambda": self.gae_lambda,
            "joint_attack_protocol": "shared_operator_v2",
            "node_attack_budget": 0.2,
            "edge_drop_budget": 0.1,
            "edge_content_budget": 0.1,
            "shared_attack_epsilon": 0.2,
            "attack_masks_used_for_training": False,
            "policy_parameters_frozen": True,
            "optimizer_step_guarded": True,
            "one_additional_batched_forward": True,
            "actor_checkpoint_sha256": _sha256_file(actor_path),
            "agent_state_sha256_before": self._agent_sha256_before,
            "agent_state_sha256_after": self._agent_sha256_after,
            "runtime_seconds": float(time.perf_counter() - self._start_time),
        }
        self.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.output,
            message=message,
            receiver_feature=receiver_feature,
            sender_index=sender_index,
            sample_valid=sample_valid,
            reward=reward,
            return_to_go=return_to_go,
            gae_advantage=gae_advantage,
            episode_length=lengths,
            **scalars,
        )
        with self.output.with_suffix(".json").open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        return metadata


def _validate_args(args: argparse.Namespace) -> None:
    args.config = args.config.expanduser().resolve()
    args.model_dir = args.model_dir.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if not args.config.is_file():
        raise FileNotFoundError(args.config)
    if not args.model_dir.is_dir():
        raise FileNotFoundError(args.model_dir)
    if args.output.suffix != ".npz":
        raise ValueError("--output must end in .npz")
    if OUTPUT_ROOT.resolve() not in args.output.parents:
        raise ValueError(f"--output must be under {OUTPUT_ROOT.resolve()}")
    if args.episodes <= 0 or args.num_envs <= 0:
        raise ValueError("--episodes and --num-envs must be positive")
    if not 0.0 <= args.gamma <= 1.0:
        raise ValueError("--gamma must be in [0, 1]")
    if not 0.0 <= args.gae_lambda <= 1.0:
        raise ValueError("--gae-lambda must be in [0, 1]")


def _r006_config(source: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    cfg = _disable_all_attacks(copy.deepcopy(source))
    cfg["seed"] = int(args.seed)
    cfg["cuda"] = bool(torch.cuda.is_available())
    cfg.setdefault("env", {})["num_envs"] = int(args.num_envs)
    cfg.setdefault("train", {})["eval_episodes"] = int(args.episodes)
    model = cfg.setdefault("model", {})
    model.update(
        {
            "enable_node_attack": True,
            "node_attack_budget": 0.2,
            "enable_edge_attack": True,
            "edge_attack_drop_budget": 0.1,
            "edge_attack_stale_budget": 0.0,
            "edge_attack_perturb_budget": 0.1,
            "joint_attack_protocol": "shared_operator_v2",
            "shared_attack_operator": "norm_bounded_random",
            "shared_attack_epsilon": 0.2,
            "enable_sampled_message_value_debug": True,
        }
    )
    onpolicy = cfg.setdefault("onpolicy", {})
    onpolicy["eval_only"] = True
    onpolicy["model_dir"] = str(args.model_dir)
    return cfg


def main() -> None:
    args = _parse_args()
    _validate_args(args)
    cfg = _r006_config(load_config(args.config), args)
    set_seed(int(args.seed))

    external_root = ROOT / "external/on-policy"
    sys.path.insert(0, str(external_root))
    from onpolicy.runner.shared.smac_runner import SMACRunner

    original_eval = SMACRunner.eval
    result: dict[str, Any] = {}

    def collecting_eval(runner: Any, total_num_steps: int) -> None:
        capture = _ValueRolloutCapture(
            runner,
            output=args.output,
            requested_episodes=int(args.episodes),
            collection_seed=int(args.seed),
            config_path=args.config,
            model_dir=args.model_dir,
            gamma=float(args.gamma),
            gae_lambda=float(args.gae_lambda),
        )
        capture.install()
        try:
            original_eval(runner, total_num_steps)
        finally:
            capture.close()
        result.update(capture.save())

    SMACRunner.eval = collecting_eval
    runtime_dir = args.output.parent / f"collector_runtime_seed{args.seed}_{int(time.time())}"
    try:
        run_onpolicy_smac(cfg, config_path=args.config, run_dir=runtime_dir)
    finally:
        SMACRunner.eval = original_eval
    if not args.output.is_file():
        raise RuntimeError("collector did not write the requested dataset")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
