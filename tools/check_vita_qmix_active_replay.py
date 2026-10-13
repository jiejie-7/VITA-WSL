#!/usr/bin/env python3
"""One full-module TD update on genuine episodes; not a continued training run."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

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
from vita_qmix.config import load_config, verify_upstream
from vita_qmix.controller import VITAMAC
from vita_qmix.learner import VITALearner
from vita_qmix.main import Logger, provenance
from vita_qmix.runner import MetadataParallelRunner, scheme_for


def check_map(map_name, training_root, output, training_run=None, config_overrides=None):
    training = training_run or training_root / f"{map_name}_vita_qmix_mixed_100000"
    checkpoint = Path((training / "FINAL_CHECKPOINT").read_text().strip())
    checkpoint_state = json.loads((checkpoint / "training_state.json").read_text())
    destination = output / map_name
    destination.mkdir()
    effective = json.loads((training / "effective_config.json").read_text())
    if "communication_architecture" not in checkpoint_state:
        effective.update(comm_input="observation", comm_fusion="residual", comm_schedule="reference")
    effective.update(buffer_size=128, seed=902)
    effective.update(config_overrides or {})
    args = load_config("vita_qmix", map_name, effective)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.env_args["seed"] = args.seed
    runner = None
    logger = Logger(destination)
    try:
        runner = MetadataParallelRunner(args)
        info = runner.info
        args.n_agents, args.n_actions = info["n_agents"], info["n_actions"]
        args.state_shape, args.obs_shape = info["state_shape"], info["obs_shape"]
        args.max_neighbors = min(args.max_neighbors, args.n_agents - 1)
        scheme, groups, preprocess = scheme_for(info, args)
        replay = ReplayBuffer(scheme, groups, 128, info["episode_limit"] + 1,
                              preprocess=preprocess, device="cpu")
        mac = VITAMAC(replay.scheme, groups, args)
        runner.setup(scheme, groups, preprocess, mac)
        learner = VITALearner(mac, replay.scheme, logger, args)
        if args.use_cuda:
            learner.cuda()
        learner.load_models(checkpoint)
        runner.t_env = checkpoint_state["t_env"]
        start = time.perf_counter()
        while replay.episodes_in_buffer < args.batch_size:
            with torch.no_grad():
                episode_batch, _ = runner.run()
                replay.insert_episode_batch(episode_batch)
        collection_seconds = time.perf_counter() - start
        batch = replay.sample(args.batch_size)
        batch = batch[:, :int(batch.max_t_filled())]
        batch.to(args.device)
        before = {name: parameter.detach().clone() for name, parameter in mac.agent.named_parameters()
                  if parameter.requires_grad}
        before_mixer = [parameter.detach().clone() for parameter in learner.mixer.parameters()]
        torch.cuda.reset_peak_memory_stats() if args.use_cuda else None
        start = time.perf_counter()
        stats = learner.train(batch, 1300000, checkpoint_state["episodes"] + 128)
        if args.use_cuda:
            torch.cuda.synchronize()
        learning_seconds = time.perf_counter() - start
        families = ("q_core", "context_projection", "comm_projection", "communication.comm_encoder",
                    "communication.trust_predictor", "communication.message_recovery",
                    "communication.receiver_threshold_router", "communication.vib_gat")
        families += ("comm_q_head" if args.comm_fusion == "concat" else "communication.residual",)
        changed = {family: any(not torch.equal(before[name], parameter.detach())
                              for name, parameter in mac.agent.named_parameters()
                              if name in before and name.startswith(family + ".")) for family in families}
        changed["mixer"] = any(not torch.equal(old, new.detach())
                               for old, new in zip(before_mixer, learner.mixer.parameters()))
        if not all(changed.values()) or stats["loss_auxiliary"] <= 0 or stats["gate"] != 1:
            raise AssertionError(f"An active module did not receive a learning update: {changed}, {stats}")
        targets = list(learner.target_mac.parameters()) + list(learner.target_mixer.parameters())
        if any(parameter.requires_grad or parameter.grad is not None for parameter in targets):
            raise AssertionError("Target networks have optimisation gradients")
        report = dict(map=map_name, checkpoint=str(checkpoint), checkpoint_steps=checkpoint_state["t_env"],
                      communication_architecture=mac.agent.communication_architecture(),
                      diagnostic_schedule_steps=1300000, genuine_episodes=args.batch_size,
                      sampled_environment_steps=runner.t_env - checkpoint_state["t_env"],
                      max_sequence_length=batch.max_seq_length,
                      collection_seconds=collection_seconds, learning_seconds=learning_seconds,
                      peak_cuda_mb=torch.cuda.max_memory_allocated() / 2**20 if args.use_cuda else 0,
                      changed_parameter_families=changed, statistics=stats,
                      purpose="One disposable update to validate full activation; no weights saved or performance claim")
        (destination / "provenance.json").write_text(json.dumps(provenance(args), indent=2))
        (destination / "effective_config.json").write_text(json.dumps(vars(args), indent=2))
        (destination / "summary.json").write_text(json.dumps(report, indent=2))
        (destination / "COMPLETE").write_text("Full-module replay update passed\n")
        return report
    except BaseException:
        logger.console_logger.exception("Active replay check failed")
        (destination / "FAILED").write_text("See train.log\n")
        raise
    finally:
        if runner is not None:
            runner.close_env()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    verify_upstream()
    if options.output.exists():
        raise FileExistsError(options.output)
    if not (options.training_root / "COMPLETE").is_file():
        raise RuntimeError("Training smoke suite must be completed first")
    options.output.mkdir(parents=True)
    torch.set_num_threads(1)
    reports = []
    for map_name in ("MMM2", "1o_2r_vs_4r"):
        print(f"START {map_name}", flush=True)
        reports.append(check_map(map_name, options.training_root, options.output))
        (options.output / "summary.json").write_text(json.dumps(reports, indent=2))
        print("PASS " + json.dumps(reports[-1]), flush=True)
    (options.output / "COMPLETE").write_text("Both full-module checks passed\n")


if __name__ == "__main__":
    main()
