"""Receiver-local source references; neither history nor prediction uses labels."""
from __future__ import annotations

import torch

from src.vita.components.trust_conditioned_message_recovery import TrustConditionedMessageRecovery


class SourceHistory:
    """Detached sender-ID state reconstructed separately by online/target replay."""

    def __init__(self, prototype, batch, agents, dim, rate, max_age):
        self.value = prototype.new_zeros(batch, agents, agents, dim)
        self.support = prototype.new_zeros(batch, agents, agents, 1)
        self.age = prototype.new_full((batch, agents, agents, 1), max_age)
        self.rate, self.max_age = rate, max_age

    def prepare(self, reset, alive, valid, active=None):
        live = alive.squeeze(-1).bool()
        keep = live[:, :, None, None] & live[:, None, :, None] & ~reset.reshape(-1, 1, 1, 1)
        running = valid.bool().reshape(-1, 1, 1, 1)
        if active is not None:
            running = running & active.bool().reshape(-1, 1, 1, 1)
        keep = torch.where(running, keep, torch.ones_like(keep))
        self.value = torch.where(keep, self.value, 0).detach()
        self.support = torch.where(keep, self.support, 0).detach()
        self.age = torch.where(keep, (self.age + running).clamp_max(self.max_age), self.max_age).detach()

    def gather(self, ids):
        index = ids[..., None]
        return dict(value=self.value.gather(2, index.expand(*ids.shape, self.value.shape[-1])).clone(),
                    support=self.support.gather(2, index).clone(), age=self.age.gather(2, index).clone())

    def update(self, ids, received, received_mask, node_probability, edge_probability, valid, active=None):
        weight = received_mask * (1 - node_probability) * (1 - edge_probability)
        weight = weight * valid.reshape(-1, 1, 1, 1)
        if active is not None:
            weight = weight * active.reshape(-1, 1, 1, 1)
        weight = torch.nan_to_num(weight.detach(), nan=0.).clamp(0, 1)
        previous = self.gather(ids)
        old = previous['value']
        delta = received.detach() - old
        limit = old.norm(dim=-1, keepdim=True).clamp_min(1.)
        delta = delta * (limit / delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)).clamp_max(1.)
        updated = old + self.rate * weight * delta
        # The first reference is unverified: initialize its content, but keep low support.
        first = (previous['support'] == 0) & (weight > 0)
        updated = torch.where(first, received.detach(), updated)
        exposed = received_mask * valid.reshape(-1, 1, 1, 1)
        if active is not None:
            exposed = exposed * active.reshape(-1, 1, 1, 1)
        # Confidence tracks observed reliability, not just the number of packets.
        support = previous['support'] + self.rate * exposed * (weight - previous['support'])
        age = torch.where(weight > 0, torch.zeros_like(weight), previous['age'])
        index = ids[..., None]
        self.value = self.value.scatter(2, index.expand_as(updated), updated).detach()
        self.support = self.support.scatter(2, index, support).detach()
        self.age = self.age.scatter(2, index, age).detach()


class SourceConditionedRecovery(TrustConditionedMessageRecovery):
    def predict_source(self, context, received, valid, observed, prior, history, max_age,
                       revision=1, reference_node=None, reference_edge=None):
        # Weights use past node priors, not the current target's content-derived risk.
        if revision == 1:
            weight = observed * valid * (1 - prior.detach())
            total = (received * weight).sum(1, keepdim=True)
            count = weight.sum(1, keepdim=True) - weight
            consensus = (total - received * weight) / count.clamp_min(1e-6)
            context_message = self.context_proj(context.detach())[:, None].expand_as(received)
        else:
            if reference_node is None or reference_edge is None:
                raise ValueError('Reviewed references require current node and edge predictions')
            weight = observed * valid * (1 - reference_node.detach()) * (1 - reference_edge.detach())
            # Explicit leave-one-out avoids subtracting the target's own content.
            k = received.shape[1]
            off_diagonal = 1 - torch.eye(k, device=received.device, dtype=received.dtype)
            other_weights = weight.squeeze(-1)[:, None, :] * off_diagonal[None]
            count = other_weights.sum(-1, keepdim=True)
            consensus = torch.bmm(other_weights, received) / count.clamp_min(1e-6)
            context_message = self.context_proj(context)[:, None].expand_as(received)
        history_support = history['support'] * torch.exp(-history['age'] / max_age)
        history_support = history_support * (history['age'] < max_age).to(received.dtype)
        peer_support = count / (count + 1.)
        support = (history_support + peer_support).clamp(0, 1) * valid
        history_content = history['value'] if revision == 1 else history['value'] * history_support
        peer_content = consensus if revision == 1 else consensus * peer_support
        features = torch.cat((history_content, peer_content, context_message,
                              history_support, history['age'] / max_age, peer_support), -1)
        hidden = self.recovery_net(features)
        denominator = (history_support + peer_support).clamp_min(1e-6)
        reference = (history_support * history['value'] + peer_support * consensus) / denominator
        reference = torch.where(support > 1e-6, reference, context_message)
        if revision == 2:
            reference = support * reference + (1 - support) * context_message
        repaired = reference + self.message_head(hidden)
        confidence = self.confidence_head(hidden).sigmoid().clamp(1e-5, 1 - 1e-5)
        # Raw quality may inspect raw content, but does not feed the prediction/confidence branch.
        raw_features = torch.cat((received, repaired.detach(), context_message,
                                  observed, history_support, peer_support), -1)
        raw_hidden = self.recovery_net(raw_features)
        raw_quality = self.raw_quality_head(raw_hidden).sigmoid().clamp(1e-5, 1 - 1e-5)
        return (repaired, confidence, raw_quality), support
