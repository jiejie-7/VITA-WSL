from __future__ import annotations

import torch


def action_distribution_kl(clean_logits: torch.Tensor, attacked_logits: torch.Tensor) -> torch.Tensor:
    if clean_logits.shape != attacked_logits.shape:
        raise ValueError("clean and attacked logits must have identical shapes")
    clean_log_prob = torch.log_softmax(clean_logits, dim=-1)
    attacked_log_prob = torch.log_softmax(attacked_logits, dim=-1)
    clean_prob = clean_log_prob.exp()
    return (clean_prob * (clean_log_prob - attacked_log_prob)).sum(dim=-1, keepdim=True)


def synchronize_sender_tensor(
    values: torch.Tensor,
    sender_ids: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    num_agents: int,
) -> torch.Tensor:
    """Average values over each environment-sender broadcast group."""
    if values.dim() != 3:
        raise ValueError("values must have shape [receiver_batch, slots, feature]")
    if sender_ids.shape != values.shape[:2]:
        raise ValueError("sender_ids must match values")
    if active_mask.shape != (*values.shape[:2], 1):
        raise ValueError("active_mask must match values")
    if num_agents <= 0 or values.size(0) % int(num_agents) != 0:
        raise ValueError("receiver batch must be divisible by num_agents")

    batch, slots, feature = values.shape
    env_ids = torch.arange(batch, device=values.device) // int(num_agents)
    env_ids = env_ids[:, None].expand(batch, slots)
    safe_sender = sender_ids.long().clamp(0, int(num_agents) - 1)
    group_ids = env_ids * int(num_agents) + safe_sender
    active = active_mask.squeeze(-1) > 0.5
    flat_values = values.reshape(-1, feature)
    flat_groups = group_ids.reshape(-1)
    flat_active = active.reshape(-1)
    group_count = (batch // int(num_agents)) * int(num_agents)
    sums = torch.zeros(group_count, feature, device=values.device, dtype=values.dtype)
    counts = torch.zeros(group_count, 1, device=values.device, dtype=values.dtype)
    if bool(flat_active.any()):
        sums.index_add_(0, flat_groups[flat_active], flat_values[flat_active])
        counts.index_add_(
            0,
            flat_groups[flat_active],
            torch.ones(
                int(flat_active.sum().item()), 1, device=values.device, dtype=values.dtype
            ),
        )
    grouped = sums / counts.clamp_min(1.0)
    expanded = grouped[flat_groups].reshape(batch, slots, feature)
    return torch.where(active.unsqueeze(-1), expanded, torch.zeros_like(expanded))


def _unit_or_previous(
    candidate: torch.Tensor,
    previous: torch.Tensor,
    active_mask: torch.Tensor,
) -> torch.Tensor:
    norm = candidate.norm(p=2, dim=-1, keepdim=True)
    normalized = candidate / norm.clamp_min(1e-8)
    fallback = previous / previous.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-8)
    normalized = torch.where(norm > 1e-8, normalized, fallback)
    return normalized * active_mask


def _normalize_active_gradient(
    gradient: torch.Tensor, active_mask: torch.Tensor
) -> torch.Tensor:
    norm = gradient.norm(p=2, dim=-1, keepdim=True)
    normalized = gradient / norm.clamp_min(1e-12)
    return torch.where(norm > 1e-12, normalized, torch.zeros_like(gradient)) * active_mask


def optimize_attack_directions(
    *,
    initial_node_direction: torch.Tensor,
    initial_edge_direction: torch.Tensor,
    node_mask: torch.Tensor,
    edge_mask: torch.Tensor,
    sender_ids: torch.Tensor,
    num_agents: int,
    steps: int,
    step_size: float,
    objective_fn,
    compute_final_objective: bool = True,
):
    if initial_node_direction.shape != initial_edge_direction.shape:
        raise ValueError("node and edge directions must have identical shapes")
    if node_mask.shape != (*initial_node_direction.shape[:2], 1):
        raise ValueError("node mask must match attack directions")
    if edge_mask.shape != node_mask.shape:
        raise ValueError("edge mask must match node mask")
    if steps <= 0 or step_size <= 0.0:
        raise ValueError("PGD steps and step size must be positive")

    node_mask = node_mask.to(initial_node_direction.dtype).clamp(0.0, 1.0)
    edge_mask = edge_mask.to(initial_edge_direction.dtype).clamp(0.0, 1.0)
    node_direction = synchronize_sender_tensor(
        initial_node_direction, sender_ids, node_mask, num_agents=num_agents
    )
    node_direction = _unit_or_previous(
        node_direction, initial_node_direction, node_mask
    ).detach()
    edge_direction = _unit_or_previous(
        initial_edge_direction, initial_edge_direction, edge_mask
    ).detach()

    objective_start = 0.0
    for step in range(int(steps)):
        node_variable = node_direction.detach().requires_grad_(True)
        edge_variable = edge_direction.detach().requires_grad_(True)
        objective, _ = objective_fn(node_variable, edge_variable)
        if objective.ndim != 0 or not bool(torch.isfinite(objective)):
            raise ValueError("PGD objective must be a finite scalar")
        if step == 0 and compute_final_objective:
            objective_start = float(objective.detach().item())
        if objective.requires_grad:
            node_grad, edge_grad = torch.autograd.grad(
                objective, (node_variable, edge_variable), allow_unused=True
            )
            node_grad = torch.zeros_like(node_variable) if node_grad is None else node_grad
            edge_grad = torch.zeros_like(edge_variable) if edge_grad is None else edge_grad
        else:
            node_grad = torch.zeros_like(node_variable)
            edge_grad = torch.zeros_like(edge_variable)
        node_grad = synchronize_sender_tensor(
            node_grad, sender_ids, node_mask, num_agents=num_agents
        )
        node_grad = _normalize_active_gradient(node_grad, node_mask)
        edge_grad = _normalize_active_gradient(edge_grad, edge_mask)
        node_direction = _unit_or_previous(
            node_direction + float(step_size) * node_grad, node_direction, node_mask
        ).detach()
        node_direction = synchronize_sender_tensor(
            node_direction, sender_ids, node_mask, num_agents=num_agents
        ).detach()
        edge_direction = _unit_or_previous(
            edge_direction + float(step_size) * edge_grad, edge_direction, edge_mask
        ).detach()

    if not compute_final_objective:
        return node_direction, edge_direction, {}
    final_objective, _ = objective_fn(node_direction, edge_direction)
    objective_end = float(final_objective.detach().item())
    return node_direction, edge_direction, {
        "objective_start": objective_start,
        "objective_end": objective_end,
        "objective_gain": objective_end - objective_start,
    }
