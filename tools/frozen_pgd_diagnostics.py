"""Frozen-only attacks with an unchanged forward map and explicit gradient audit."""
from contextlib import contextmanager
import os
import torch
import torch.nn.functional as F
from vita_qmix.events import directions


@contextmanager
def complete_forward_gradient(enabled):
    # Training stop-gradients do not change values, but can hide dependencies
    # from a white-box attacker. Scope this override to one frozen forward.
    original = torch.Tensor.detach
    if enabled:
        torch.Tensor.detach = lambda value: value
    try:
        yield
    finally:
        torch.Tensor.detach = original


def audit_gradient(q_call, start, greedy, avail, valid):
    def score(pair, full=False):
        with complete_forward_gradient(full):
            q = q_call(pair)
        alternative = q.masked_fill(avail == 0, -1e9).scatter(-1, greedy, -1e9).max(-1).values
        return ((alternative - q.gather(-1, greedy).squeeze(-1)) * valid).sum() / valid.sum().clamp_min(1)
    gradients = {}
    for mode in ('stock', 'complete'):
        pair = tuple(value.detach().requires_grad_(True) for value in start)
        with torch.enable_grad():
            value = score(pair, mode == 'complete')
            gradients[mode] = tuple(torch.zeros_like(x) if g is None else g.detach()
                                   for x, g in zip(pair, torch.autograd.grad(value, pair, allow_unused=True)))
    with torch.no_grad():
        stock_q = q_call(start)
        with complete_forward_gradient(True):
            full_q = q_call(start)
        torch.testing.assert_close(stock_q, full_q, rtol=0, atol=0)
    rows = []
    for mode in ('stock', 'complete'):
        magnitude = sum(g.square().sum() for g in gradients[mode]).sqrt()
        if magnitude <= 1e-9:
            continue
        direction = tuple(g / magnitude for g in gradients[mode])
        derivative = {name: sum((g * d).sum() for g, d in zip(gs, direction)).item()
                      for name, gs in gradients.items()}
        for step in (.01, .002, .0005):
            with torch.no_grad():
                plus = tuple(x + step * d for x, d in zip(start, direction))
                minus = tuple(x - step * d for x, d in zip(start, direction))
                fd = ((score(plus) - score(minus)) / (2 * step)).item()
            rows.append(dict(probe=mode,step=step,finite_difference=fd,derivatives=derivative,
                             errors={name: abs(pred-fd) for name,pred in derivative.items()}))
    return dict(exact_forward_parity=True,probes=rows,
                gradient_norms={name:sum(g.square().sum() for g in gs).sqrt().item()
                                for name,gs in gradients.items()})


def optimize(mac, inputs, data, avail, valid, q_call):
    n,k = data['neighbor_ids'].shape[1:]
    original = directions(data['direction_seed'],n,k,inputs.shape[-1],inputs.device)
    unit = lambda x: x / x.norm(dim=-1,keepdim=True).clamp_min(1e-6)
    start = tuple(unit(x.detach()) for x in original)
    clean_data = dict(data,profile_epsilon=torch.zeros_like(data['profile_epsilon']),
                      edge_drop=torch.zeros_like(data['edge_drop']))
    with torch.no_grad():
        clean_q = q_call(None,clean_data).masked_fill(avail==0,-1e9)
        greedy = clean_q.argmax(-1,keepdim=True)
    def margin(q):
        alternative=q.masked_fill(avail==0,-1e9).scatter(-1,greedy,-1e9).max(-1).values
        return alternative-q.gather(-1,greedy).squeeze(-1)
    per_env = lambda q: (margin(q)*valid).sum(-1)/valid.sum(-1).clamp_min(1)
    gradient_mode=os.environ.get('VITA_DIAG_GRADIENT','stock')
    restarts=int(os.environ.get('VITA_DIAG_RESTARTS','1'))
    best=list(start)
    with torch.no_grad():
        best_score=per_env(q_call(start,data))
    audit=None
    if not getattr(mac,'_diagnostic_audited',False):
        audit=audit_gradient(lambda pair:q_call(pair,data),start,greedy,avail,valid)
        mac._diagnostic_audited=True
    # Include the historical five-step attack as a candidate, so more search
    # cannot accidentally become weaker on this exact state under this proxy.
    searches=[(5,'stock',start)] if mac.args.pgd_steps>5 or restarts>1 else []
    for restart in range(restarts):
        seeds=data['direction_seed'].clone()
        seeds = (seeds + restart * 104729) % (2**31-1)
        pair=tuple(unit(x.detach()) for x in directions(seeds,n,k,inputs.shape[-1],inputs.device))
        searches.append((mac.args.pgd_steps,gradient_mode,pair))
    def consider(pair,q):
        nonlocal best,best_score
        scores=per_env(q).detach()
        choose=scores>best_score
        best=[torch.where(choose.reshape((-1,)+(1,)*(x.ndim-1)),x.detach(),old)
              for x,old in zip(pair,best)]
        best_score=torch.maximum(scores,best_score)
    for steps,mode,pair in searches:
        for _ in range(steps):
            pair=tuple(x.detach().requires_grad_(True) for x in pair)
            with torch.enable_grad():
                with complete_forward_gradient(mode=='complete'):
                    q=q_call(pair,data)
                objective=(margin(q)*valid).sum()/valid.sum().clamp_min(1)
                grads=torch.autograd.grad(objective,pair,allow_unused=True)
            consider(pair,q)
            pair=tuple(unit(x.detach()+mac.args.pgd_step_size*unit(torch.zeros_like(x) if g is None else g.detach()))
                       for x,g in zip(pair,grads))
        with torch.no_grad():
            consider(pair,q_call(pair,data))
    with torch.no_grad():
        q=q_call(tuple(best),data).masked_fill(avail==0,-1e9)
        flips=((q.argmax(-1,keepdim=True)!=greedy).squeeze(-1).float()*valid).sum()
        kl=F.kl_div(F.log_softmax(q,-1),F.softmax(clean_q,-1),reduction='none').sum(-1)
    mac.last_pgd=dict(action_flips=float(flips),agents=float(valid.sum()),
                      q_softmax_kl_sum=float((kl*valid).sum()))
    if audit is not None:
        mac._diagnostic_audit=audit
    return tuple(x.detach() for x in best)


def vita_pgd(self,inputs,hidden,obs,data,prior,schedules):
    valid=data['alive'].squeeze(-1)*data['valid']
    valid=valid*(self._avail.sum(-1)>=2).to(valid.dtype)*getattr(self,'action_active_mask',1)
    def call(pair,events):
        return self.agent(inputs.detach(),hidden.detach(),obs,events,prior,schedules,override=pair)[0]
    return optimize(self,inputs,data,self._avail,valid,call)
