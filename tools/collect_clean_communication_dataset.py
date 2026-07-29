#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
import types
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.algorithms.onpolicy_baseline import run_onpolicy_smac
from src.utils import load_config, set_seed


DEFAULT_CONFIG = (
    ROOT
    / "runs/MMM2/joint_node_link/VITA_recovery_v3/"
    "vita_mmm2_joint_node_link_recovery_v3_seed1/vita/config.yaml"
)
DEFAULT_MODEL_DIR = (
    ROOT
    / "runs/MMM2/joint_node_link/VITA_recovery_v3/"
    "vita_mmm2_joint_node_link_recovery_v3_seed1/vita/models"
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Collect real attack-free VITA communication embeddings from a "
            "frozen evaluation-only SMAC rollout."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--num-envs", type=int, default=8)
    return parser.parse_args()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _module_state_sha256(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _disable_all_attacks(cfg: dict[str, Any]) -> dict[str, Any]:
    effective = copy.deepcopy(cfg)
    env = effective.setdefault("env", {})
    for key in (
        "obs_noise_std",
        "packet_drop_prob",
        "malicious_agent_prob",
        "malicious_obs_noise_scale",
        "comm_noise_std",
        "comm_packet_drop_prob",
        "comm_malicious_agent_prob",
        "comm_malicious_noise_scale",
        "comm_attack_drop_prob",
        "comm_attack_stale_prob",
        "critic_info_drop_prob",
        "critic_info_stale_prob",
    ):
        env[key] = 0.0
    for key in ("comm_attack_enable", "critic_info_attack_enable"):
        env[key] = False

    model = effective.setdefault("model", {})
    model["enable_node_attack"] = False
    model["node_attack_budget"] = 0.0
    model["enable_edge_attack"] = False
    model["edge_attack_drop_budget"] = 0.0
    model["edge_attack_stale_budget"] = 0.0
    model["edge_attack_perturb_budget"] = 0.0
    return effective


class _CleanRolloutCapture:
    def __init__(
        self,
        runner: Any,
        *,
        output: Path,
        requested_episodes: int,
        collection_seed: int,
        config_path: Path,
        model_dir: Path,
    ) -> None:
        self.runner = runner
        self.output = output
        self.requested_episodes = int(requested_episodes)
        self.collection_seed = int(collection_seed)
        self.config_path = config_path
        self.model_dir = model_dir
        self.policy = runner.trainer.policy
        self.agent = self.policy.agent
        self.n_envs = int(runner.n_eval_rollout_threads)
        self.num_agents = int(runner.num_agents)
        self._episode_counter = np.zeros(self.n_envs, dtype=np.int64)
        self._time_index = np.zeros(self.n_envs, dtype=np.int32)
        self._records: dict[tuple[int, int], list[dict[str, np.ndarray]]] = {}
        self._completion_order: list[tuple[int, int]] = []
        self._latest_neighbor_index: np.ndarray | None = None
        self._latest_neighbor_mask: np.ndarray | None = None
        self._actor_feature: torch.Tensor | None = None
        self._neighbor_features: list[torch.Tensor] = []
        self._hook_handles: list[Any] = []
        self._restorers: list[Callable[[], None]] = []
        self._agent_sha256_before = ""
        self._agent_sha256_after = ""
        self._start_time = 0.0

    @staticmethod
    def _readonly_optimizer_step(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("optimizer.step() is forbidden during clean data collection")

    def _install_optimizer_guards(self) -> None:
        for name in ("actor_optimizer", "critic_optimizer"):
            optimizer = getattr(self.policy, name, None)
            if optimizer is None:
                continue
            original = optimizer.step
            optimizer.step = self._readonly_optimizer_step
            self._restorers.append(
                lambda optimizer=optimizer, original=original: setattr(
                    optimizer, "step", original
                )
            )

    def _install_forward_hooks(self) -> None:
        def actor_hook(
            _module: torch.nn.Module,
            _inputs: tuple[torch.Tensor, ...],
            output: Any,
        ) -> None:
            feature = output[0] if isinstance(output, tuple) else output
            self._actor_feature = feature.detach()

        def neighbor_hook(
            _module: torch.nn.Module,
            _inputs: tuple[torch.Tensor, ...],
            output: torch.Tensor,
        ) -> None:
            self._neighbor_features.append(output.detach())

        self._hook_handles.append(
            self.agent.actor_encoder.register_forward_hook(actor_hook)
        )
        self._hook_handles.append(
            self.agent.neighbor_norm.register_forward_hook(neighbor_hook)
        )

    def _install_neighbor_capture(self) -> None:
        original = self.runner._vita_compute_neighbors

        def wrapped(
            _runner_self: Any,
            obs: np.ndarray,
            *,
            positions: np.ndarray | None = None,
            alive: np.ndarray | None = None,
            comm_malicious_senders: np.ndarray | None = None,
        ):
            result = original(
                obs,
                positions=positions,
                alive=alive,
                comm_malicious_senders=comm_malicious_senders,
            )
            self._latest_neighbor_mask = np.asarray(result[1]).copy()
            self._latest_neighbor_index = np.asarray(result[2]).copy()
            return result

        self.runner._vita_compute_neighbors = types.MethodType(
            wrapped, self.runner
        )
        self._restorers.append(
            lambda: setattr(
                self.runner, "_vita_compute_neighbors", original
            )
        )

    def _install_policy_capture(self) -> None:
        original = self.policy.act

        def wrapped(
            _policy_self: Any,
            obs: np.ndarray,
            rnn_states_actor: np.ndarray,
            masks: np.ndarray,
            available_actions: np.ndarray | None = None,
            deterministic: bool = False,
        ):
            self._actor_feature = None
            self._neighbor_features = []
            result = original(
                obs,
                rnn_states_actor,
                masks,
                available_actions,
                deterministic=deterministic,
            )
            self._record_step()
            return result

        self.policy.act = types.MethodType(wrapped, self.policy)
        self._restorers.append(lambda: setattr(self.policy, "act", original))

    def _install_step_tracking(self) -> None:
        original = self.runner.eval_envs.step

        def wrapped(_env_self: Any, actions: np.ndarray):
            result = original(actions)
            dones = np.asarray(result[3], dtype=bool)
            done_env = np.all(dones, axis=1)
            for env_index in range(self.n_envs):
                key = (
                    int(env_index),
                    int(self._episode_counter[env_index]),
                )
                if bool(done_env[env_index]):
                    self._completion_order.append(key)
                    self._episode_counter[env_index] += 1
                    self._time_index[env_index] = 0
                else:
                    self._time_index[env_index] += 1
            return result

        self.runner.eval_envs.step = types.MethodType(
            wrapped, self.runner.eval_envs
        )
        self._restorers.append(
            lambda: setattr(self.runner.eval_envs, "step", original)
        )

    def install(self) -> None:
        if self.output.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing dataset: {self.output}"
            )
        actor_path = self.model_dir / "actor.pt"
        critic_path = self.model_dir / "critic.pt"
        if not actor_path.is_file() or not critic_path.is_file():
            raise FileNotFoundError(
                f"model-dir must contain actor.pt and critic.pt: {self.model_dir}"
            )
        for parameter in self.policy.actor_parameters():
            parameter.requires_grad_(False)
        for parameter in self.policy.critic_parameters():
            parameter.requires_grad_(False)
        self._agent_sha256_before = _module_state_sha256(self.agent)
        self._start_time = time.perf_counter()
        self._install_optimizer_guards()
        self._install_forward_hooks()
        self._install_neighbor_capture()
        self._install_policy_capture()
        self._install_step_tracking()

    def close(self) -> None:
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()
        for restore in reversed(self._restorers):
            restore()
        self._restorers.clear()
        self._agent_sha256_after = _module_state_sha256(self.agent)

    def _record_step(self) -> None:
        if self._latest_neighbor_index is None or self._latest_neighbor_mask is None:
            raise RuntimeError("neighbor graph was not captured before policy.act")
        if self._actor_feature is None:
            raise RuntimeError("actor encoder hook did not capture receiver context")
        if not self._neighbor_features:
            raise RuntimeError("neighbor encoder hook did not capture clean messages")

        clean_flat = self._neighbor_features[0]
        actor_flat = self._actor_feature
        neighbor_index = self._latest_neighbor_index
        neighbor_mask = self._latest_neighbor_mask
        if neighbor_index.ndim != 3:
            raise ValueError(
                f"neighbor_idx must be [env, receiver, slot], got {neighbor_index.shape}"
            )
        if neighbor_mask.ndim == 4:
            neighbor_mask = neighbor_mask[..., 0]
        if neighbor_mask.shape != neighbor_index.shape:
            raise ValueError("neighbor mask and index shapes do not match")

        env_count, receiver_count, max_neighbors = neighbor_index.shape
        if env_count != self.n_envs or receiver_count != self.num_agents:
            raise ValueError("captured graph shape does not match runner")
        expected_pairs = env_count * receiver_count * max_neighbors
        if clean_flat.ndim != 2 or clean_flat.size(0) != expected_pairs:
            raise ValueError(
                "clean message hook has incompatible shape "
                f"{tuple(clean_flat.shape)}, expected first dim {expected_pairs}"
            )
        if clean_flat.size(-1) != 128:
            raise ValueError(
                f"Stage 4 requires 128-D clean messages, got {clean_flat.size(-1)}"
            )
        if actor_flat.ndim != 2 or actor_flat.size(0) != env_count * receiver_count:
            raise ValueError(
                f"receiver context hook has incompatible shape {tuple(actor_flat.shape)}"
            )
        if actor_flat.size(-1) != 128:
            raise ValueError(
                f"Stage 4 requires 128-D receiver context, got {actor_flat.size(-1)}"
            )

        clean = (
            clean_flat.reshape(env_count, receiver_count, max_neighbors, 128)
            .cpu()
            .numpy()
        )
        context = (
            actor_flat.reshape(env_count, receiver_count, 128).cpu().numpy()
        )
        valid = neighbor_mask > 0.5
        if valid.any():
            selected_sender = neighbor_index[valid]
            if selected_sender.min() < 0 or selected_sender.max() >= self.num_agents:
                raise ValueError("valid neighbor slot contains an invalid sender index")

        for env_index in range(self.n_envs):
            key = (
                int(env_index),
                int(self._episode_counter[env_index]),
            )
            self._records.setdefault(key, []).append(
                {
                    "time_index": np.asarray(
                        self._time_index[env_index], dtype=np.int32
                    ),
                    "clean_message": clean[env_index].astype(
                        np.float16, copy=True
                    ),
                    "receiver_context": context[env_index].astype(
                        np.float16, copy=True
                    ),
                    "sender_index": neighbor_index[env_index].astype(
                        np.int16, copy=True
                    ),
                    "valid_edge": valid[env_index].astype(
                        np.uint8, copy=True
                    ),
                }
            )

    def _selected_episodes(self) -> list[tuple[int, int]]:
        selected = []
        seen = set()
        for key in self._completion_order:
            if key in seen:
                continue
            seen.add(key)
            if key not in self._records:
                raise RuntimeError(f"completed episode {key} has no records")
            selected.append(key)
            if len(selected) == self.requested_episodes:
                break
        if len(selected) != self.requested_episodes:
            raise RuntimeError(
                f"captured {len(selected)} complete episodes, expected "
                f"{self.requested_episodes}"
            )
        return selected

    def save(self) -> dict[str, Any]:
        if self._agent_sha256_before != self._agent_sha256_after:
            raise RuntimeError("frozen VITA agent parameters changed during collection")
        selected = self._selected_episodes()
        lengths = np.asarray(
            [len(self._records[key]) for key in selected], dtype=np.int32
        )
        if int(lengths.min()) <= 0:
            raise RuntimeError("captured an empty episode")
        max_time = int(lengths.max())
        sample = self._records[selected[0]][0]
        receiver_count, max_neighbors, message_dim = sample[
            "clean_message"
        ].shape
        context_dim = sample["receiver_context"].shape[-1]
        episode_count = len(selected)

        clean_message = np.zeros(
            (
                episode_count,
                max_time,
                receiver_count,
                max_neighbors,
                message_dim,
            ),
            dtype=np.float16,
        )
        receiver_context = np.zeros(
            (
                episode_count,
                max_time,
                receiver_count,
                context_dim,
            ),
            dtype=np.float16,
        )
        sender_index = np.full(
            (
                episode_count,
                max_time,
                receiver_count,
                max_neighbors,
            ),
            -1,
            dtype=np.int16,
        )
        valid_edge = np.zeros_like(sender_index, dtype=np.uint8)
        episode_env_index = np.zeros(episode_count, dtype=np.int16)
        episode_env_counter = np.zeros(episode_count, dtype=np.int32)

        for episode_index, key in enumerate(selected):
            episode_env_index[episode_index] = key[0]
            episode_env_counter[episode_index] = key[1]
            for time_index, record in enumerate(self._records[key]):
                if int(record["time_index"]) != time_index:
                    raise RuntimeError(
                        f"non-contiguous time index in episode {key}"
                    )
                clean_message[episode_index, time_index] = record[
                    "clean_message"
                ]
                receiver_context[episode_index, time_index] = record[
                    "receiver_context"
                ]
                sender_index[episode_index, time_index] = record[
                    "sender_index"
                ]
                valid_edge[episode_index, time_index] = record["valid_edge"]

        valid_count = 0
        norm_sum = 0.0
        norm_square_sum = 0.0
        broadcast_max_abs_diff = 0.0
        for episode_index, length in enumerate(lengths):
            for time_index in range(int(length)):
                first_by_sender: dict[int, np.ndarray] = {}
                for receiver_index in range(receiver_count):
                    selected_slots = np.flatnonzero(
                        valid_edge[
                            episode_index, time_index, receiver_index
                        ]
                    )
                    for slot_index in selected_slots:
                        message = clean_message[
                            episode_index,
                            time_index,
                            receiver_index,
                            slot_index,
                        ].astype(np.float32)
                        sender = int(
                            sender_index[
                                episode_index,
                                time_index,
                                receiver_index,
                                slot_index,
                            ]
                        )
                        norm = float(np.linalg.norm(message))
                        valid_count += 1
                        norm_sum += norm
                        norm_square_sum += norm * norm
                        if sender in first_by_sender:
                            broadcast_max_abs_diff = max(
                                broadcast_max_abs_diff,
                                float(
                                    np.max(
                                        np.abs(
                                            message
                                            - first_by_sender[sender]
                                        )
                                    )
                                ),
                            )
                        else:
                            first_by_sender[sender] = message
        if broadcast_max_abs_diff > 1e-3:
            raise RuntimeError(
                "captured messages are not sender-broadcast consistent: "
                f"max_abs_diff={broadcast_max_abs_diff}"
            )
        norm_mean = norm_sum / max(valid_count, 1)
        norm_variance = max(
            norm_square_sum / max(valid_count, 1)
            - norm_mean * norm_mean,
            0.0,
        )

        actor_path = self.model_dir / "actor.pt"
        critic_path = self.model_dir / "critic.pt"
        metadata = {
            "format": "vita_stage4_clean_communication_v1",
            "map_name": str(self.runner.all_args.map_name),
            "collection_seed": self.collection_seed,
            "episodes": episode_count,
            "episode_lengths": {
                "min": int(lengths.min()),
                "max": int(lengths.max()),
                "mean": float(lengths.mean()),
            },
            "num_agents": self.num_agents,
            "max_neighbors": int(max_neighbors),
            "message_dim": int(message_dim),
            "receiver_context_dim": int(context_dim),
            "config_path": str(self.config_path),
            "config_sha256": _sha256_file(self.config_path),
            "model_dir": str(self.model_dir),
            "actor_checkpoint_sha256_before": _sha256_file(actor_path),
            "actor_checkpoint_sha256_after": _sha256_file(actor_path),
            "critic_checkpoint_sha256": _sha256_file(critic_path),
            "agent_state_sha256_before": self._agent_sha256_before,
            "agent_state_sha256_after": self._agent_sha256_after,
            "policy_parameters_frozen": True,
            "optimizer_step_guarded": True,
            "attacks_disabled": True,
            "complete_episodes_only": True,
            "valid_edge_count": int(valid_count),
            "clean_message_norm_mean": float(norm_mean),
            "clean_message_norm_std": float(math.sqrt(norm_variance)),
            "same_sender_broadcast_max_abs_diff": float(
                broadcast_max_abs_diff
            ),
            "runtime_seconds": float(time.perf_counter() - self._start_time),
            "output": str(self.output),
        }
        self.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.output,
            clean_message=clean_message,
            receiver_context=receiver_context,
            sender_index=sender_index,
            valid_edge=valid_edge,
            episode_length=lengths,
            episode_id=np.arange(episode_count, dtype=np.int32),
            episode_env_index=episode_env_index,
            episode_env_counter=episode_env_counter,
            receiver_index=np.arange(receiver_count, dtype=np.int16),
            time_index=np.arange(max_time, dtype=np.int32),
        )
        metadata_path = self.output.with_suffix(".json")
        with metadata_path.open("w", encoding="utf-8") as handle:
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
    if int(args.episodes) <= 0:
        raise ValueError("--episodes must be positive")
    if int(args.num_envs) <= 0:
        raise ValueError("--num-envs must be positive")
    if args.output.suffix != ".npz":
        raise ValueError("--output must end in .npz")
    expected_root = (ROOT / "runs/structural_attribution/stage4_anomaly_evidence").resolve()
    if expected_root not in args.output.parents:
        raise ValueError(
            f"--output must be under the ignored Stage 4 run root {expected_root}"
        )


def main() -> None:
    args = _parse_args()
    _validate_args(args)
    cfg = _disable_all_attacks(load_config(args.config))
    cfg["seed"] = int(args.seed)
    cfg["cuda"] = bool(torch.cuda.is_available())
    cfg.setdefault("env", {})["num_envs"] = int(args.num_envs)
    cfg.setdefault("train", {})["eval_episodes"] = int(args.episodes)
    onpolicy = cfg.setdefault("onpolicy", {})
    onpolicy["eval_only"] = True
    onpolicy["model_dir"] = str(args.model_dir)
    set_seed(int(args.seed))

    external_root = ROOT / "external/on-policy"
    sys.path.insert(0, str(external_root))
    from onpolicy.runner.shared.smac_runner import SMACRunner

    original_eval = SMACRunner.eval
    result: dict[str, Any] = {}

    def collecting_eval(runner: Any, total_num_steps: int) -> None:
        capture = _CleanRolloutCapture(
            runner,
            output=args.output,
            requested_episodes=int(args.episodes),
            collection_seed=int(args.seed),
            config_path=args.config,
            model_dir=args.model_dir,
        )
        capture.install()
        try:
            original_eval(runner, total_num_steps)
        finally:
            capture.close()
        result.update(capture.save())

    SMACRunner.eval = collecting_eval
    runtime_dir = (
        args.output.parent
        / f"collector_runtime_seed{int(args.seed)}_{int(time.time())}"
    )
    try:
        run_onpolicy_smac(
            cfg,
            config_path=args.config,
            run_dir=runtime_dir,
        )
    finally:
        SMACRunner.eval = original_eval

    if not args.output.is_file():
        raise RuntimeError("collector finished without writing the requested dataset")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
