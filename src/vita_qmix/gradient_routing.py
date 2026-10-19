"""Task gradients reach every module; auxiliary gradients stop at the Q encoder."""
from __future__ import annotations

import torch


def backward_separated(td_loss, auxiliary, coefficient, agent):
    if not hasattr(agent, 'q_core'):
        raise ValueError('Only the reviewed native Q backbone is supported')
    active = coefficient > 0 and auxiliary.requires_grad
    core = [p for p in agent.q_core.parameters() if p.requires_grad]
    unwanted = (torch.autograd.grad(coefficient * auxiliary, core, retain_graph=True, allow_unused=True)
                if active else [None] * len(core))
    # Keep every TD path and subtract only auxiliary-to-core gradient terms.
    (td_loss + coefficient * auxiliary).backward()
    with torch.no_grad():
        for parameter, gradient in zip(core, unwanted):
            if gradient is not None:
                if parameter.grad is None:
                    raise RuntimeError('Missing joint gradient for an auxiliary core parameter')
                parameter.grad.sub_(gradient)
