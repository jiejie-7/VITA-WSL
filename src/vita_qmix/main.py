from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

import numpy as np
import torch
import yaml

from components.episode_buffer import EpisodeBatch, ReplayBuffer
from controllers.n_controller import NMAC
from learners.nq_learner import NQLearner

from .config import ROOT, UPSTREAM, load_config, schedule, source_hashes, verify_upstream
from .controller import VITAMAC
from .learner import VITALearner
from .runner import MetadataParallelRunner, scheme_for


class StopRequest:
    """Save only at a complete collection/update boundary, never in a signal handler."""

    def __init__(self):
        self.signal_name = None
        self.previous = {}

    def _request(self, signum, frame):
        self.signal_name = signal.Signals(signum).name

    def install(self):
        for signum in (signal.SIGINT, signal.SIGTERM):
            self.previous[signum] = signal.getsignal(signum)
            signal.signal(signum, self._request)

    def restore(self):
        for signum, handler in self.previous.items():
            signal.signal(signum, handler)
        self.previous.clear()


class Logger:
    def __init__(self, output):
        self.console_logger = logging.getLogger("vita_qmix." + str(output.resolve()))
        self.console_logger.setLevel(logging.INFO)
        self.console_logger.addHandler(logging.StreamHandler(sys.stdout))
        self.console_logger.addHandler(logging.FileHandler(output / "train.log"))
        self.output = output
    def log_stat(self, key, value, t_env):
        self.write(dict(type="stat", key=key, value=float(value), t_env=int(t_env)))
    def write(self, value):
        line = json.dumps(value, allow_nan=False)
        with (self.output / "metrics.jsonl").open("a") as stream:
            stream.write(line + "\n")
        self.console_logger.info(line)


def evaluate(runner, episodes, scenario, logger):
    if episodes < runner.batch_size or episodes % runner.batch_size:
        raise ValueError("Evaluation episodes must be a positive multiple of batch_size_run")
    runner.mac.agent.eval()
    rows = []
    for _ in range(episodes // runner.batch_size):
        _, result = runner.run(test_mode=True, scenario=scenario)
        rows.append(result)
    sums = {key: sum(row[key] for row in rows) for key in (
        "valid_edges", "node_edges", "drop_edges", "corrupt_edges", "action_flips", "agents", "q_softmax_kl_sum")}
    report = dict(type="evaluation", scenario=scenario, t_env=runner.t_env,
                  win_rate=float(np.mean([win for row in rows for win in row["wins"]])),
                  episodes=episodes, elapsed=sum(row["elapsed"] for row in rows),
                  epsilon=None if scenario == "mixed" else (0 if scenario == "clean" else runner.args.eval_epsilon),
                  scale=None if scenario == "mixed" else (0 if scenario == "clean" else runner.args.eval_scale),
                  pgd_steps=runner.args.pgd_steps if scenario == "pgd_joint" else 0,
                  pgd_objective="max legal alternative Q minus clean greedy Q" if scenario == "pgd_joint" else None,
                  pgd_geometry="norm-preserving spherical chord" if scenario == "pgd_joint" else None,
                  gaussian_geometry="normalized Gaussian additive L2-radius" if scenario == "gaussian_joint" else None,
                  action_flip_rate=sums["action_flips"] / max(sums["agents"], 1),
                  q_softmax_kl=sums["q_softmax_kl_sum"] / max(sums["agents"], 1), **sums)
    report["attack_profile"] = (dict(mode="mixed_adaptive", adaptive_fraction=0, clean_probability=.2,
                                      scale_range=[.5, 1.5], epsilon_range=[.4, .8]) if scenario == "mixed"
                                else dict(mode="fixed", epsilon=0 if scenario == "clean" else runner.args.eval_epsilon,
                                          scale=0 if scenario == "clean" else runner.args.eval_scale))
    trajectories = [value for row in rows for value in row.get("trajectory_hashes", [])]
    report["worker_environment_seeds"] = list(getattr(runner, "worker_seeds", []))
    report["isolated_evaluation_environment"] = bool(getattr(runner, "evaluation_environment", False))
    report["trajectory_hashes"] = trajectories
    report["unique_trajectories"] = len(set(trajectories)) if trajectories else None
    logger.write(report)
    return report


def evaluate_training(runner, evaluation_runner, episodes, scenario, logger):
    if runner is evaluation_runner or not evaluation_runner.evaluation_environment:
        raise ValueError("Training evaluation requires separate evaluation environments")
    if runner.mac is not evaluation_runner.mac:
        raise ValueError("Evaluation must use the current online controller")
    evaluation_runner.t_env = runner.t_env
    numpy_state, python_state = np.random.get_state(), random.getstate()
    devices = [torch.cuda.current_device()] if runner.args.use_cuda else []
    try:
        # Evaluation must not consume the learner/replay/exploration RNG streams.
        with torch.random.fork_rng(devices=devices):
            return evaluate(evaluation_runner, episodes, scenario, logger)
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)


def save_checkpoint(learner, runner, output, updates, episode):
    path = output / "checkpoints" / str(runner.t_env)
    path.mkdir(parents=True, exist_ok=True)
    learner.t_env = runner.t_env
    learner.save_models(path)
    if not isinstance(learner, VITALearner):
        torch.save(learner.target_mac.agent.state_dict(), path / "target_agent.th")
        torch.save(learner.target_mixer.state_dict(), path / "target_mixer.th")
    state = dict(t_env=runner.t_env, updates=updates, episodes=episode,
                 last_target_update_episode=learner.last_target_update_episode,
                 schedules=schedule(runner.args, runner.t_env), strict_resume=False,
                 reason="Replay/environment/process RNG states are not restored")
    if isinstance(learner, VITALearner):
        state["communication_architecture"] = learner.mac.agent.communication_architecture()
    (path / "training_state.json").write_text(json.dumps(state, indent=2))
    (output / "FINAL_CHECKPOINT").write_text(str(path) + "\n")
    return path


def provenance(args):
    import smac
    import envs.starcraft as environment
    if args.agent == "att_rnn":
        import modules.agents.atten_rnn_agent as q_agent
    else:
        import modules.agents.n_rnn_agent as q_agent
    import learners.nq_learner as learner
    import components.episode_buffer as replay
    paths = {"smac": smac.__file__, "sc2_environment": environment.__file__,
             "q_agent": q_agent.__file__, "learner": learner.__file__, "replay": replay.__file__}
    for key in ("sc2_environment", "q_agent", "learner", "replay"):
        if not Path(paths[key]).resolve().is_relative_to(UPSTREAM.resolve()):
            raise RuntimeError(f"Wrong upstream import for {key}: {paths[key]}")
    from importlib.metadata import version
    packages = {name: version(name) for name in ("torch", "numpy", "smac", "pysc2", "protobuf", "gym", "PyYAML")}
    implementation = {str(path.relative_to(ROOT)): __import__("hashlib").sha256(path.read_bytes()).hexdigest()
                      for path in sorted((ROOT / "src/vita_qmix").glob("*.py"))}
    return dict(python=sys.version, executable=sys.executable, torch=torch.__version__, numpy=np.__version__,
                cuda=torch.version.cuda, import_paths=paths, sc2_path=os.environ["SC2PATH"],
                package_versions=packages, implementation_hashes=implementation,
                actual_controller="vita_qmix.controller.VITAMAC" if args.method == "vita_qmix" else "controllers.n_controller.NMAC",
                actual_agent=(("vita_qmix.native_attention.NativeAttentionVITAQAgent"
                               if args.comm_backbone == "native_qmix_att" else "vita_qmix.agent.VITAQAgent")
                              if args.method == "vita_qmix" else args.agent),
                actual_learner="vita_qmix.learner.VITALearner" if args.method == "vita_qmix" else "learners.nq_learner.NQLearner",
                sc2_version=args.env_args["game_version"],
                source_sha=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
                vita_source_sha=args.vita_source_sha, pymarl2_sha=args.pymarl2_sha, source_hashes=source_hashes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("vita_qmix", "qmix", "qmix_att"), default="vita_qmix")
    parser.add_argument("--map", choices=("MMM2", "1o_2r_vs_4r", "1o_10b_vs_1r", "6h_vs_8z"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overrides", default="{}", help="JSON overrides, persisted verbatim in effective_config.json")
    options = parser.parse_args()
    verify_upstream()
    args = load_config(options.method, options.map, json.loads(options.overrides))
    if args.use_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; pass an explicit CPU override")
    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.env_args["seed"] = args.seed
    output = options.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite result directory {output}")
    output.mkdir(parents=True, exist_ok=True)
    logger = Logger(output)
    runner, evaluation_runner, stop = None, None, None
    try:
        runner = MetadataParallelRunner(args, evaluation=args.evaluate)
        if not args.evaluate:
            evaluation_runner = MetadataParallelRunner(args, evaluation=True)
            if evaluation_runner.info != runner.info:
                raise ValueError("Training and evaluation environment specifications differ")
        info = runner.info
        args.n_agents, args.n_actions = info["n_agents"], info["n_actions"]
        args.state_shape, args.obs_shape = info["state_shape"], info["obs_shape"]
        args.max_neighbors = min(args.max_neighbors, args.n_agents - 1)
        config = dict(vars(args))
        config["environment_info"] = info
        config["environment_worker_seeds"] = dict(
            training=[] if args.evaluate else runner.worker_seeds,
            evaluation=(evaluation_runner or runner).worker_seeds)
        (output / "effective_config.json").write_text(json.dumps(config, indent=2))
        (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=True))
        (output / "provenance.json").write_text(json.dumps(provenance(args), indent=2))
        scheme, groups, preprocess = scheme_for(info, args)
        if args.evaluate:
            buffer = EpisodeBatch(scheme, groups, 1, info["episode_limit"] + 1, preprocess=preprocess)
        else:
            buffer = ReplayBuffer(scheme, groups, args.buffer_size, info["episode_limit"] + 1,
                                  preprocess=preprocess, device="cpu" if args.buffer_cpu_only else args.device)
        mac = VITAMAC(buffer.scheme, groups, args) if args.method == "vita_qmix" else NMAC(buffer.scheme, groups, args)
        if args.method == "vita_qmix":
            config["communication_architecture"] = mac.agent.communication_architecture()
            (output / "effective_config.json").write_text(json.dumps(config, indent=2))
            (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=True))
        runner.setup(scheme, groups, preprocess, mac)
        if evaluation_runner is not None:
            evaluation_runner.setup(scheme, groups, preprocess, mac)
        learner = VITALearner(mac, buffer.scheme, logger, args) if args.method == "vita_qmix" else NQLearner(mac, buffer.scheme, logger, args)
        if args.use_cuda:
            learner.cuda()
        if args.evaluate:
            if not args.checkpoint_path:
                raise ValueError("Frozen evaluation requires checkpoint_path")
            learner.load_models(args.checkpoint_path)
            if not isinstance(learner, VITALearner):
                checkpoint = Path(args.checkpoint_path)
                learner.target_mac.agent.load_state_dict(torch.load(checkpoint / "target_agent.th", map_location=args.device, weights_only=True))
                learner.target_mixer.load_state_dict(torch.load(checkpoint / "target_mixer.th", map_location=args.device, weights_only=True))
            state = json.loads((Path(args.checkpoint_path) / "training_state.json").read_text())
            runner.t_env = state["t_env"]
            runner.mac.t_env = runner.t_env
            report = evaluate(runner, args.test_nepisode, args.eval_scenario, logger)
            (output / "evaluation.json").write_text(json.dumps(report, indent=2))
        else:
            if args.checkpoint_path:
                raise ValueError("Training resume is not implemented: model loading alone is not strict resume")
            episode, updates = 0, 0
            last_eval, last_save = -args.test_interval - 1, 0
            # Install after forking workers; their normal termination must remain intact.
            stop = StopRequest()
            stop.install()
            start = time.perf_counter()
            while runner.t_env < args.t_max and stop.signal_name is None:
                mac.agent.eval()
                with torch.no_grad():
                    batch, sample = runner.run()
                    buffer.insert_episode_batch(batch)
                learn_seconds, train_stats = 0.0, {}
                if buffer.can_sample(args.batch_size):
                    sample_batch = buffer.sample(args.batch_size)
                    max_t = int(sample_batch.max_t_filled())
                    sample_batch = sample_batch[:, :max_t]
                    if sample_batch.device != args.device:
                        sample_batch.to(args.device)
                    learn_start = time.perf_counter()
                    train_stats = learner.train(sample_batch, runner.t_env, episode) or {}
                    learn_seconds = time.perf_counter() - learn_start
                    updates += 1
                    del sample_batch
                elapsed = time.perf_counter() - start
                import resource
                logger.write(dict(type="collection", t_env=runner.t_env, update=updates, episodes=episode,
                                  initial_metadata=sample["initial_metadata"],
                                  sample_seconds=sample["elapsed"], action_seconds=sample["action_seconds"],
                                  env_seconds=sample["env_seconds"], learn_seconds=learn_seconds,
                                  fps=runner.t_env / max(elapsed, 1e-6),
                                  max_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                                  peak_cuda_mb=torch.cuda.max_memory_allocated() / 2**20 if args.use_cuda else 0,
                                  train_win_rate=sample["win_rate"], **{key: sample[key] for key in (
                                      "valid_edges", "node_edges", "drop_edges", "corrupt_edges", "clean_episodes",
                                      "epsilon_min", "epsilon_max")}, **{key: value for key, value in train_stats.items() if key != "t_env"}))
                if stop.signal_name is None and runner.t_env - last_eval >= args.test_interval:
                    evaluate_training(runner, evaluation_runner, args.test_nepisode, args.eval_scenario, logger)
                    last_eval = runner.t_env
                episode += args.batch_size_run
                if args.save_model and (runner.t_env - last_save >= args.save_model_interval):
                    save_checkpoint(learner, runner, output, updates, episode)
                    last_save = runner.t_env
            path = save_checkpoint(learner, runner, output, updates, episode)
            if stop.signal_name is not None:
                logger.write(dict(type="stopped", t_env=runner.t_env, updates=updates,
                                  checkpoint=str(path), signal=stop.signal_name))
                (output / "STOPPED").write_text(f"{stop.signal_name}: checkpoint saved; not strict resume\n")
                return
            evaluate_training(runner, evaluation_runner, args.test_nepisode, args.eval_scenario, logger)
            logger.write(dict(type="complete", t_env=runner.t_env, updates=updates, checkpoint=str(path)))
        (output / "COMPLETE").write_text("success\n")
    except BaseException:
        logger.console_logger.exception("Run failed")
        (output / "FAILED").write_text("See train.log\n")
        raise
    finally:
        if stop is not None:
            stop.restore()
        if evaluation_runner is not None:
            evaluation_runner.close_env()
        if runner is not None:
            runner.close_env()


if __name__ == "__main__":
    main()
