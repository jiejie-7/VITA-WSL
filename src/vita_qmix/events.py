from __future__ import annotations

import numpy as np
import torch

from src.robust_comm_attack.protocol import (
    EpisodeAttackMixConfig, apply_relative_norm_preserving_attack,
    _relative_norm_preserving_rotation,
    sample_budgeted_mask, sample_disjoint_budgeted_masks, sample_episode_attack_profiles,
)


def graph(positions, alive, ready, max_neighbors, sight_range):
    """Match distance sorting, then mask; stable sender IDs survive neighbor reordering."""
    b, n, _ = positions.shape
    k = min(max_neighbors, n - 1)
    distance = np.linalg.norm(positions[:, :, None] - positions[:, None, :], axis=-1)
    distance[:, np.arange(n), np.arange(n)] = 1e9
    ids = np.argsort(distance, axis=-1)[..., :k]
    selected = np.take_along_axis(distance, ids, axis=-1)
    sender_alive = np.take_along_axis(np.broadcast_to(alive[:, None, :], (b, n, n)), ids, axis=-1)
    mask = ((selected <= sight_range + 1e-6) & sender_alive.astype(bool)
            & alive[:, :, None].astype(bool) & ready[:, None, None].astype(bool))
    return ids.astype(np.int64), mask[..., None].astype(np.float32)


class EventSampler:
    def __init__(self, args, batch_size, seed, scenario):
        self.args, self.scenario = args, scenario
        self.rng = np.random.RandomState(seed)
        p = args.reference
        self.p = p
        if scenario == "mixed":
            cfg = EpisodeAttackMixConfig(
                mode=p["vita_attack_training_mode"], clean_episode_prob=p["vita_attack_clean_episode_prob"],
                scale_min=p["vita_attack_scale_min"], scale_max=p["vita_attack_scale_max"],
                adaptive_fraction=p["vita_attack_adaptive_fraction"],
                relative_epsilon_min=p["vita_attack_epsilon_min"], relative_epsilon_max=p["vita_attack_epsilon_max"])
            profiles = sample_episode_attack_profiles(self.rng, batch_size, cfg, default_epsilon=p["vita_shared_attack_epsilon"])
            self.scale, self.epsilon = profiles["scale"], profiles["relative_epsilon"]
        else:
            self.scale = np.full(batch_size, 0 if scenario == "clean" else args.eval_scale, np.float32)
            self.epsilon = np.full(batch_size, 0 if scenario == "clean" else args.eval_epsilon, np.float32)
        self.node = None

    def start(self, alive):
        self.node = sample_budgeted_mask(self.rng, alive, self.p["vita_node_attack_budget"] * self.scale)
        return {"profile_scale": self.scale[:, None], "profile_epsilon": self.epsilon[:, None],
                "episode_node_mask": self.node[..., None].astype(np.float32)}

    def step(self, ids, mask):
        valid = mask[..., 0]
        b, n, k = valid.shape
        drop, _, corrupt = sample_disjoint_budgeted_masks(
            self.rng, valid, (self.p["vita_edge_attack_drop_budget"] * self.scale,
                             0.0, self.p["vita_edge_attack_perturb_budget"] * self.scale))
        # Seeds regenerate the actual Gaussian directions, not stored behavior latents.
        return {"edge_drop": drop[..., None].astype(np.float32),
                "edge_corrupt": corrupt[..., None].astype(np.float32),
                "direction_seed": self.rng.randint(0, 2**31 - 1, size=(b, 2), dtype=np.int64)}


def directions(seeds, n, k, dim, device):
    node, edge = [], []
    for row in seeds.detach().cpu().tolist():
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(row[0]))
        node.append(torch.randn(n, dim, generator=generator))
        generator.manual_seed(int(row[1]))
        edge.append(torch.randn(n, k, dim, generator=generator))
    return torch.stack(node).to(device), torch.stack(edge).to(device)


def replay_transport_cache(batch, dim):
    """Cache only public event constants, shared by online/target and recomputation."""
    seeds = batch["direction_seed"].detach().cpu().tolist()
    epsilon = batch["profile_epsilon"].detach().cpu()
    if not bool(torch.isfinite(epsilon).all()) or bool(((epsilon < 0) | (epsilon > 2)).any()):
        raise ValueError("relative_epsilon must be in [0, 2]")
    node_mask = batch["episode_node_mask"].detach().cpu()
    alive = batch["alive"].detach().cpu()
    corrupt = batch["edge_corrupt"].detach().cpu()
    valid = batch["neighbor_mask"].detach().cpu()
    b, time, n, k = batch["neighbor_ids"].shape
    node = torch.empty(time, b, n, dim)
    edge = torch.empty(time, b, n, k, dim)
    generator = torch.Generator(device="cpu")
    has_epsilon = bool((epsilon > 0).any())
    controls = []
    for t in range(time):
        for row in range(b):
            generator.manual_seed(int(seeds[row][t][0]))
            torch.randn(n, dim, generator=generator, out=node[t, row])
            generator.manual_seed(int(seeds[row][t][1]))
            torch.randn(n, k, dim, generator=generator, out=edge[t, row])
        clean_node = torch.nan_to_num(node_mask * alive[:, t], nan=0., posinf=1., neginf=0.).clamp(0, 1)
        clean_edge = torch.nan_to_num(corrupt[:, t] * valid[:, t], nan=0., posinf=1., neginf=0.).clamp(0, 1)
        controls.append((has_epsilon and bool((clean_node > 0).any()),
                         has_epsilon and bool((clean_edge > 0).any())))
    node, edge = node.to(batch.device), edge.to(batch.device)
    return [(node[t], edge[t], *controls[t]) for t in range(time)]


def gather_senders(values, ids):
    b, n, k = ids.shape
    return values[:, None].expand(b, n, n, values.shape[-1]).gather(
        2, ids[..., None].expand(b, n, k, values.shape[-1]))


def transport(messages, data, kind="seen_random_joint", override=None):
    ids, valid = data["neighbor_ids"], data["neighbor_mask"]
    b, n, k = ids.shape
    if kind == "clean":
        # This public scenario has no injected events; do not generate unused directions.
        prelink = gather_senders(messages, ids)
        labels = {"node": torch.zeros_like(valid), "edge": torch.zeros_like(valid),
                  "drop": torch.zeros_like(valid), "clean": prelink}
        return prelink * valid, valid, labels
    epsilon = data["profile_epsilon"].reshape(b, 1, 1)
    cached = data.get("transport_cache") if override is None else None
    if override is not None:
        nd, ed = override
    elif cached is not None:
        nd, ed = cached[:2]
    else:
        nd, ed = directions(data["direction_seed"], n, k, messages.shape[-1], messages.device)
    node_mask = data["episode_node_mask"] * data["alive"]
    def perturb(message, mask, direction, ratio, has_attack=None):
        if kind == "gaussian_joint":
            unit = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            return message + ratio * message.norm(dim=-1, keepdim=True) * unit * mask
        if cached is not None:
            if not has_attack:
                return message
            clean_mask = torch.nan_to_num(mask.float(), nan=0., posinf=1., neginf=0.).clamp(0, 1)
            ratio = torch.as_tensor(ratio, device=message.device, dtype=message.dtype)
            return _relative_norm_preserving_rotation(message, clean_mask, direction, ratio)[0]
        return apply_relative_norm_preserving_attack(message, mask, direction, ratio)[0]
    attacked_sender = perturb(messages, node_mask, nd, epsilon, None if cached is None else cached[2])
    prelink = gather_senders(attacked_sender, ids)
    received = perturb(prelink, data["edge_corrupt"] * valid, ed, epsilon[:, :, None],
                       None if cached is None else cached[3])
    received_mask = valid * (1 - data["edge_drop"])
    received = received * received_mask
    labels = {"node": gather_senders(node_mask, ids) * valid,
              "edge": data["edge_corrupt"] * valid, "drop": data["edge_drop"] * valid,
              "clean": prelink}
    return received, received_mask, labels
