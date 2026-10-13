from __future__ import annotations

import hashlib
import multiprocessing as mp
import time
import traceback

import numpy as np
import torch
from components.episode_buffer import EpisodeBatch
from components.transforms import OneHot

from .events import EventSampler, graph


def _worker(connection, env_args):
    env = None
    try:
        from envs.starcraft import StarCraft2Env
        env = StarCraft2Env(**env_args)
        def state():
            alive = np.array([env.agents[i].health > 0 for i in range(env.n_agents)], np.float32)
            positions = np.array([[env.agents[i].pos.x, env.agents[i].pos.y] for i in range(env.n_agents)], np.float32)
            return dict(obs=np.asarray(env.get_obs(), np.float32), state=np.asarray(env.get_state(), np.float32),
                        avail_actions=np.asarray(env.get_avail_actions(), np.int32), positions=positions, alive=alive,
                        positions_ready=True, unit_types=[int(env.agents[i].unit_type) for i in range(env.n_agents)])
        while True:
            command, payload = connection.recv()
            if command == "info":
                connection.send(env.get_env_info())
            elif command == "reset":
                env.reset()
                connection.send(state())
            elif command == "step":
                reward, terminated, info = env.step(payload)
                connection.send(dict(state(), reward=reward, terminated=terminated, info=info))
            elif command == "close":
                break
            else:
                raise ValueError(command)
    except EOFError:
        pass
    except BaseException:
        connection.send(dict(worker_error=traceback.format_exc()))
    finally:
        if env is not None:
            env.close()
        connection.close()


def scheme_for(info, args):
    n, a = info["n_agents"], info["n_actions"]
    k = min(args.max_neighbors, n - 1)
    scheme = {"state": {"vshape": info["state_shape"]},
              "obs": {"vshape": info["obs_shape"], "group": "agents"},
              "actions": {"vshape": (1,), "group": "agents", "dtype": torch.long},
              "avail_actions": {"vshape": (a,), "group": "agents", "dtype": torch.int},
              "probs": {"vshape": (a,), "group": "agents"},
              "reward": {"vshape": (1,)}, "terminated": {"vshape": (1,), "dtype": torch.uint8},
              "positions": {"vshape": (2,), "group": "agents"},
              "alive": {"vshape": (1,), "group": "agents"},
              "positions_ready": {"vshape": (1,), "dtype": torch.uint8},
              "reset": {"vshape": (1,), "dtype": torch.uint8},
              "neighbor_ids": {"vshape": (k,), "group": "agents", "dtype": torch.long},
              "neighbor_mask": {"vshape": (k, 1), "group": "agents"},
              "edge_drop": {"vshape": (k, 1), "group": "agents"},
              "edge_corrupt": {"vshape": (k, 1), "group": "agents"},
              "direction_seed": {"vshape": (2,), "dtype": torch.long},
              "profile_scale": {"vshape": (1,), "episode_const": True},
              "profile_epsilon": {"vshape": (1,), "episode_const": True},
              "episode_node_mask": {"vshape": (1,), "group": "agents", "episode_const": True}}
    return scheme, {"agents": n}, {"actions": ("actions_onehot", [OneHot(out_dim=a)])}


def worker_env_args(args, index, evaluation=False):
    result = dict(args.env_args)
    if evaluation:
        result["seed"] = (int(result.get("seed", args.seed)) + 1000000000 + index) % (2**32 - 1)
    return result


class MetadataParallelRunner:
    """Full episodes, one official collection batch; only raw data and events enter replay."""

    def __init__(self, args, evaluation=False):
        self.args, self.batch_size, self.t_env = args, args.batch_size_run, 0
        self.evaluation_environment = evaluation
        self.worker_seeds = []
        context = mp.get_context("fork")
        self.connections, self.processes = [], []
        self.train_runs, self.eval_runs = 0, 0
        self._environments_started = False
        for index in range(self.batch_size):
            parent, child = context.Pipe()
            env_args = worker_env_args(args, index, evaluation)
            self.worker_seeds.append(env_args.get("seed", args.seed))
            process = context.Process(target=_worker, args=(child, env_args), daemon=True)
            process.start()
            child.close()
            self.connections.append(parent)
            self.processes.append(process)
        self.connections[0].send(("info", None))
        self.info = self.receive(0)

    def receive(self, index):
        if not self.connections[index].poll(180):
            raise TimeoutError(f"SC2 worker {index} did not reply within 180 seconds")
        data = self.connections[index].recv()
        if "worker_error" in data:
            raise RuntimeError(data["worker_error"])
        return data

    def setup(self, scheme, groups, preprocess, mac):
        self.scheme, self.groups, self.preprocess, self.mac = scheme, groups, preprocess, mac

    def _reset_workers(self):
        if not self._environments_started:
            # Bind each SC2 instance's ports before the next instance starts.
            states = {}
            for index, connection in enumerate(self.connections):
                connection.send(("reset", None))
                states[index] = self.receive(index)
            self._environments_started = True
            return states
        for connection in self.connections:
            connection.send(("reset", None))
        return {i: self.receive(i) for i in range(self.batch_size)}

    def attack_seed(self, test_mode):
        count = self.eval_runs if test_mode else self.train_runs
        domain = 1000000000 if test_mode else 0
        seed = (self.args.seed + domain + 104729 * count) % (2**32 - 1)
        if test_mode:
            self.eval_runs += 1
        else:
            self.train_runs += 1
        return seed

    def _metadata(self, states, sampler, indices=None, reset=False):
        b, n = self.batch_size, self.info["n_agents"]
        positions = np.zeros((b, n, 2), np.float32)
        alive = np.zeros((b, n), np.float32)
        ready = np.zeros(b, np.uint8)
        for i, row in states.items():
            positions[i], alive[i], ready[i] = row["positions"], row["alive"], row["positions_ready"]
        ids, mask = graph(positions, alive, ready, self.args.max_neighbors, self.args.comm_sight_range)
        events = sampler.step(ids, mask)
        rows = list(states) if indices is None else indices
        return {"obs": np.stack([states[i]["obs"] for i in rows]),
                "state": np.stack([states[i]["state"] for i in rows]),
                "avail_actions": np.stack([states[i]["avail_actions"] for i in rows]),
                "positions": positions[rows], "alive": alive[rows, :, None],
                "positions_ready": ready[rows, None], "reset": np.full((len(rows), 1), reset, np.uint8),
                "neighbor_ids": ids[rows], "neighbor_mask": mask[rows],
                **{key: value[rows] for key, value in events.items()}}

    def run(self, test_mode=False, scenario=None):
        if self.evaluation_environment and not test_mode:
            raise ValueError("Evaluation environments cannot collect training episodes")
        start = time.perf_counter()
        states = self._reset_workers()
        traces = {i: hashlib.sha256(row["obs"].tobytes()) for i, row in states.items()} if test_mode else {}
        scenario = scenario or (self.args.eval_scenario if test_mode else self.args.attack_scenario)
        sampler = EventSampler(self.args, self.batch_size, self.attack_seed(test_mode), scenario)
        batch = EpisodeBatch(self.scheme, self.groups, self.batch_size, self.info["episode_limit"] + 1,
                             preprocess=self.preprocess, device=self.args.device)
        profile = sampler.start(np.stack([states[i]["alive"] for i in range(self.batch_size)]))
        batch.update(profile, mark_filled=False)
        batch.update(self._metadata(states, sampler, reset=True), ts=0)
        initial_graph = batch["neighbor_mask"][0, 0].detach().cpu()
        initial_metadata = dict(positions=states[0]["positions"].tolist(), unit_types=states[0]["unit_types"],
                                neighbor_ids=batch["neighbor_ids"][0, 0].detach().cpu().tolist(),
                                neighbor_mask=initial_graph.tolist(),
                                valid_edges=float(initial_graph.sum()), positions_ready=states[0]["positions_ready"])
        self.mac.init_hidden(self.batch_size)
        if hasattr(self.mac, "attack_kind"):
            self.mac.attack_kind = ("seen_random_joint" if scenario == "mixed" or
                                    (scenario == "clean" and not self.args.clean_transport_shortcut) else scenario)
            self.mac.supervise = False
        active = list(range(self.batch_size))
        returns, lengths, wins = np.zeros(self.batch_size), np.zeros(self.batch_size), np.zeros(self.batch_size)
        counters = dict(valid_edges=0.0, node_edges=0.0, drop_edges=0.0, corrupt_edges=0.0,
                        action_flips=0.0, agents=0.0, q_softmax_kl_sum=0.0)
        t, steps, action_seconds, env_seconds = 0, 0, 0.0, 0.0
        while active:
            action_start = time.perf_counter()
            with torch.no_grad():
                actions = self.mac.select_actions(batch, t, self.t_env, bs=active, test_mode=test_mode)
            action_seconds += time.perf_counter() - action_start
            batch.update({"actions": actions.unsqueeze(-1)}, bs=active, ts=t, mark_filled=False)
            mask = batch["neighbor_mask"][active, t]
            counters["valid_edges"] += float(mask.sum())
            counters["drop_edges"] += float((mask * batch["edge_drop"][active, t]).sum())
            counters["corrupt_edges"] += float((mask * batch["edge_corrupt"][active, t]).sum())
            node_ids = batch["neighbor_ids"][active, t]
            nodes = batch["episode_node_mask"][active].squeeze(-1)[:, None].expand(-1, self.info["n_agents"], -1)
            counters["node_edges"] += float((nodes.gather(2, node_ids)[..., None] * mask).sum())
            if getattr(self.mac, "last_pgd", None):
                for key, value in self.mac.last_pgd.items():
                    counters[key] += value
            action_list = actions.detach().cpu().numpy()
            env_start = time.perf_counter()
            for row, index in enumerate(active):
                self.connections[index].send(("step", action_list[row].tolist()))
            next_states, rewards, terminated, remaining = {}, [], [], []
            for row_index, index in enumerate(active):
                row = self.receive(index)
                if test_mode:
                    traces[index].update(action_list[row_index].tobytes())
                    traces[index].update(row["obs"].tobytes())
                next_states[index] = row
                returns[index] += row["reward"]
                lengths[index] += 1
                steps += 1
                rewards.append((row["reward"],))
                terminated.append((row["terminated"] and not row["info"].get("episode_limit", False),))
                if not row["terminated"]:
                    remaining.append(index)
                else:
                    wins[index] = row["info"].get("battle_won", False)
            env_seconds += time.perf_counter() - env_start
            batch.update({"reward": rewards, "terminated": terminated}, bs=active, ts=t, mark_filled=False)
            t += 1
            # The next observation is recorded even for a terminal/time-limit transition.
            batch.update(self._metadata(next_states, sampler), bs=active, ts=t)
            active = remaining
        if not test_mode:
            self.t_env += steps
        elapsed = time.perf_counter() - start
        result = dict(win_rate=float(wins.mean()), returns=returns.tolist(), wins=wins.tolist(),
                      lengths=lengths.tolist(), steps=steps, elapsed=elapsed,
                      action_seconds=action_seconds, env_seconds=env_seconds,
                      clean_episodes=int((sampler.scale == 0).sum()), episodes=self.batch_size,
                      epsilon_min=float(sampler.epsilon.min()), epsilon_max=float(sampler.epsilon.max()), **counters)
        result["initial_metadata"] = initial_metadata
        if test_mode:
            result["trajectory_hashes"] = [traces[i].hexdigest() for i in range(self.batch_size)]
        return batch, result

    def close_env(self):
        for connection in self.connections:
            try:
                connection.send(("close", None))
            except (BrokenPipeError, EOFError):
                pass
        for process in self.processes:
            process.join(timeout=20)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        for connection in self.connections:
            connection.close()
