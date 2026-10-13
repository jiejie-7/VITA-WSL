#!/usr/bin/env python3
"""Paired disposable updates on one genuine MMM2 batch, not a training result."""
import argparse
import copy
import gc
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("SC2PATH", "/home/jiejie/StarCraftII")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
for entry in (ROOT / "external/on-policy", ROOT, ROOT / "src", ROOT / "external/pymarl2/src"):
    sys.path.insert(0, str(entry))
from vita_qmix.bootstrap import pin_namespaces
pin_namespaces(ROOT)

import numpy as np
import torch
from components.episode_buffer import ReplayBuffer
from utils.rl_utils import build_q_lambda_targets, build_td_lambda_targets
from vita_qmix.config import load_config, verify_upstream
from vita_qmix.controller import VITAMAC
from vita_qmix.learner import VITALearner, full_episode_targets
from vita_qmix.main import Logger, provenance
from vita_qmix.runner import MetadataParallelRunner, scheme_for


def grouped_targets(rewards, terminated, mask, maximum, args, taken=None):
    result = torch.zeros_like(rewards)
    lengths = mask.sum(1).long().squeeze(-1)
    for length in lengths.unique().tolist():
        if length <= 0:
            continue
        rows = lengths == length
        values = (rewards[rows, :length], terminated[rows, :length], mask[rows, :length], maximum[rows, :length + 1])
        if args.q_lambda:
            output = build_q_lambda_targets(*values, taken[rows, :length + 1], args.gamma, args.td_lambda)
        else:
            output = build_td_lambda_targets(*values, args.n_agents, args.gamma, args.td_lambda)
        result[rows, :length] = output
    return result


def cpu_state(module):
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def snapshot(learner):
    return dict(agent=cpu_state(learner.mac.agent), mixer=cpu_state(learner.mixer),
                target_agent=cpu_state(learner.target_mac.agent), target_mixer=cpu_state(learner.target_mixer),
                optimizer=copy.deepcopy(learner.optimiser.state_dict()))


def comparison_state(learner):
    modules = dict(agent=learner.mac.agent, mixer=learner.mixer)
    weights, gradients = {}, {}
    for prefix, module in modules.items():
        for name, parameter in module.named_parameters():
            key = prefix + "." + name
            weights[key] = parameter.detach().cpu().clone()
            gradients[key] = None if parameter.grad is None else parameter.grad.detach().cpu().clone()
    return weights, gradients, learner.mac.reputation.detach().cpu().clone()


def compare(reference, actual):
    errors = {"weight_max_abs_difference": 0., "gradient_max_abs_difference": 0.}
    for name in reference[0]:
        torch.testing.assert_close(reference[0][name], actual[0][name], rtol=2e-5, atol=2e-6, msg=name)
        errors["weight_max_abs_difference"] = max(errors["weight_max_abs_difference"],
                                                  float((reference[0][name] - actual[0][name]).abs().max()))
        old, new = reference[1][name], actual[1][name]
        if (old is None) != (new is None):
            raise AssertionError("Gradient presence changed: " + name)
        if old is not None:
            torch.testing.assert_close(old, new, rtol=2e-5, atol=2e-6, msg=name)
            errors["gradient_max_abs_difference"] = max(errors["gradient_max_abs_difference"],
                                                        float((old - new).abs().max()))
    torch.testing.assert_close(reference[2], actual[2], rtol=0, atol=0)
    return errors


def update(batch, groups, base_args, saved, name, clean_shortcut, batched_targets, checkpoint, t_env, trial, logger):
    args = copy.deepcopy(base_args)
    args.clean_transport_shortcut, args.activation_checkpoint = clean_shortcut, checkpoint
    args.cache_transport_directions = name.startswith("cached_")
    args.activation_checkpoint_stride = 2 if name == "cached_stride2" else 1
    learner = VITALearner(VITAMAC(batch.scheme, groups, args), batch.scheme, logger, args)
    learner.cuda()
    learner.mac.agent.load_state_dict(saved["agent"])
    learner.mixer.load_state_dict(saved["mixer"])
    learner.target_mac.agent.load_state_dict(saved["target_agent"])
    learner.target_mixer.load_state_dict(saved["target_mixer"])
    learner.optimiser.load_state_dict(copy.deepcopy(saved["optimizer"]))
    random.seed(7100 + trial)
    np.random.seed(7100 + trial)
    torch.manual_seed(7100 + trial)
    torch.cuda.manual_seed_all(7100 + trial)
    target_seconds = []
    target_function = full_episode_targets if batched_targets else grouped_targets
    def timed_targets(*values, **kwargs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = target_function(*values, **kwargs)
        torch.cuda.synchronize()
        target_seconds.append(time.perf_counter() - start)
        return output
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        with patch("vita_qmix.learner.full_episode_targets", timed_targets):
            stats = learner.train(batch, t_env, 0)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        row = dict(variant=name, diagnostic_schedule_steps=t_env, trial=trial,
                   update_seconds=elapsed, target_seconds=sum(target_seconds),
                   peak_cuda_mb=torch.cuda.max_memory_allocated() / 2**20, stats=stats)
        return row, comparison_state(learner)
    finally:
        del learner
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenario", choices=("clean", "mixed"), default="clean")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--variants", nargs="+", choices=("original", "clean_shortcut", "batched_targets", "no_checkpoint",
                                                         "cached_transport", "cached_stride2", "cached_no_checkpoint"))
    parser.add_argument("--schedules", type=int, nargs="+", default=[100000, 1300000])
    parser.add_argument("--collection-policy", choices=("checkpoint", "untrained"), default="checkpoint")
    parser.add_argument("--save-batch", type=Path)
    parser.add_argument("--load-batch", type=Path)
    parser.add_argument("--stress-sequence-length", type=int,
                        help="Synthetic repeat of a real active frame; memory stress only, not an actual trajectory")
    parser.add_argument("--memory-fraction", type=float, default=.8,
                        help="Bound CUDA allocation; avoid WSL oversubscription during no-checkpoint tests")
    options = parser.parse_args()
    verify_upstream()
    if options.output.exists():
        raise FileExistsError(options.output)
    options.output.mkdir(parents=True)
    logger = Logger(options.output)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(options.memory_fraction)
    args = load_config("vita_qmix", "MMM2", dict(seed=902, buffer_size=128,
                       attack_scenario=options.scenario, eval_scenario="clean", clean_transport_shortcut=False))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.env_args["seed"] = args.seed
    runner = None
    try:
        if options.load_batch:
            payload = torch.load(options.load_batch, map_location="cpu", weights_only=False)
            args, groups, batch, saved, metadata = (payload[key] for key in ("args", "groups", "batch", "saved", "metadata"))
            if metadata["scenario"] != options.scenario or metadata["checkpoint"] != str(options.checkpoint):
                raise ValueError("Saved batch does not match checkpoint/scenario")
            batch.device = "cpu"
        else:
            runner = MetadataParallelRunner(args)
            info = runner.info
            args.n_agents, args.n_actions = info["n_agents"], info["n_actions"]
            args.state_shape, args.obs_shape = info["state_shape"], info["obs_shape"]
            scheme, groups, preprocess = scheme_for(info, args)
            replay = ReplayBuffer(scheme, groups, 128, info["episode_limit"] + 1, preprocess=preprocess, device="cpu")
            initial = VITALearner(VITAMAC(replay.scheme, groups, args), replay.scheme, logger, args)
            initial.cuda()
            initial.load_models(options.checkpoint)
            saved = snapshot(initial)
            initial_steps = initial.t_env
            collector = initial
            if options.collection_policy == "untrained":
                collector = VITALearner(VITAMAC(replay.scheme, groups, args), replay.scheme, logger, args)
                collector.cuda()
            runner.setup(scheme, groups, preprocess, collector.mac)
            runner.t_env = collector.t_env
            collection_initial_steps = runner.t_env
            start = time.perf_counter()
            while replay.episodes_in_buffer < args.batch_size:
                with torch.no_grad():
                    episode, _ = runner.run()
                    replay.insert_episode_batch(episode)
            collection_seconds = time.perf_counter() - start
            sampled_steps = runner.t_env - collection_initial_steps
            batch = replay.sample(args.batch_size)
            batch = batch[:, :int(batch.max_t_filled())]
            metadata = dict(scenario=options.scenario, checkpoint=str(options.checkpoint),
                            checkpoint_steps=initial_steps, collection_policy=options.collection_policy,
                            collection_initial_steps=collection_initial_steps,
                            sampled_steps=sampled_steps, collection_seconds=collection_seconds)
            runner.close_env()
            runner = None
            del initial, collector, replay, episode
        if options.stress_sequence_length:
            length = options.stress_sequence_length
            if length < 2 or batch.max_seq_length < 3:
                raise ValueError("Stress unroll requires at least two steps and a genuine active source frame")
            from components.episode_buffer import EpisodeBatch
            data = batch._new_data_sn()
            for key, value in batch.data.transition_data.items():
                data.transition_data[key] = value[:, 1:2].expand(-1, length, *value.shape[2:]).clone()
            data.episode_data = {key: value.clone() for key, value in batch.data.episode_data.items()}
            metadata = dict(metadata, synthetic_time_stress=True, source_genuine_episodes=batch.batch_size,
                            source_max_sequence_length=batch.max_seq_length)
            batch = EpisodeBatch(batch.scheme, batch.groups, batch.batch_size, length, data=data, device="cpu")
            batch["reset"].zero_()
            batch["reset"][:, 0] = 1
            batch["filled"].fill_(1)
            batch["terminated"].zero_()
        if options.save_batch:
            if options.save_batch.exists():
                raise FileExistsError(options.save_batch)
            options.save_batch.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(args=args, groups=groups, batch=batch, saved=saved, metadata=metadata), options.save_batch)
        batch.to(args.device)
        gc.collect()
        torch.cuda.empty_cache()
        rows = []
        recipes = (("original", False, False, True), ("clean_shortcut", True, False, True),
                   ("batched_targets", True, True, True), ("no_checkpoint", True, True, False),
                   ("cached_transport", True, True, True), ("cached_stride2", True, True, True),
                   ("cached_no_checkpoint", True, True, False))
        selected = set(options.variants or [row[0] for row in recipes])
        selected.add("original")
        variants = [row for row in recipes if row[0] in selected]
        for t_env in options.schedules:
            for trial in range(options.repeats):
                reference = None
                for variant in variants:
                    state = None
                    try:
                        row, state = update(batch, groups, args, saved, *variant, t_env, trial, logger)
                        if reference is None:
                            reference = state
                        row.update(compare(reference, state))
                    except torch.cuda.OutOfMemoryError:
                        if variant[0] not in ("no_checkpoint", "cached_no_checkpoint"):
                            raise
                        gc.collect()
                        torch.cuda.empty_cache()
                        row = dict(variant=variant[0], diagnostic_schedule_steps=t_env, trial=trial, oom=True)
                    rows.append(row)
                    logger.write(dict(type="paired_speed", **row))
                    del state
                del reference
        aggregates = []
        for t_env in options.schedules:
            for variant in variants:
                selected = [row for row in rows if row["variant"] == variant[0] and
                            row["diagnostic_schedule_steps"] == t_env]
                valid = [row for row in selected if not row.get("oom")]
                aggregates.append(dict(variant=variant[0], diagnostic_schedule_steps=t_env,
                                       oom_trials=len(selected) - len(valid),
                                       median_update_seconds=statistics.median(row["update_seconds"] for row in valid) if valid else None,
                                       median_target_seconds=statistics.median(row["target_seconds"] for row in valid) if valid else None,
                                       max_peak_cuda_mb=max((row["peak_cuda_mb"] for row in valid), default=None)))
        report = dict(scenario=options.scenario, checkpoint=str(options.checkpoint),
                      cuda_memory_fraction=options.memory_fraction,
                      genuine_episodes=None if metadata.get("synthetic_time_stress") else args.batch_size,
                      max_sequence_length=batch.max_seq_length,
                      batch_lengths=(batch["filled"].sum(1).squeeze(-1) - 1).cpu().tolist(),
                      aggregates=aggregates, rows=rows,
                      purpose="Same weights/data/RNG; disposable updates, not trained performance or end-to-end FPS")
        report.update(metadata)
        (options.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        (options.output / "provenance.json").write_text(json.dumps(provenance(args), indent=2))
        (options.output / "effective_config.json").write_text(json.dumps(vars(args), indent=2))
        (options.output / "COMPLETE").write_text("Paired speed and numerical equivalence passed\n")
        print(json.dumps(aggregates, indent=2), flush=True)
    finally:
        if runner is not None:
            runner.close_env()


if __name__ == "__main__":
    main()
