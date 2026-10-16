"""Matched 20-step/three-start evaluation, preserving five-step candidates."""
import copy
from contextlib import contextmanager
import json
import os
import torch
import evaluate_frozen_interface_pgd as pgd
from frozen_key_risk_policy import Adapter
from vita_qmix.controller import VITAMAC
from vita_qmix.config import schedule

VARIANT=os.environ.get('VITA_STRONG_VARIANT','interface')
if VARIANT not in ('full','interface','key_cap'):raise ValueError(VARIANT)
adapter=Adapter('node_odds_cap') if VARIANT=='key_cap' else None
if adapter is not None:adapter.install()
runtime=pgd.runtime


@contextmanager
def one_restart():
    previous=os.environ.get('VITA_DIAG_RESTARTS')
    os.environ['VITA_DIAG_RESTARTS']='1'
    try:yield
    finally:
        if previous is None:os.environ.pop('VITA_DIAG_RESTARTS',None)
        else:os.environ['VITA_DIAG_RESTARTS']=previous


def strong_pgd(self, inputs, hidden, obs, data, prior, coefficients):
    if not self.args.evaluate or self.learning or self.supervise or self.agent.training:
        raise AssertionError('Frozen only')
    if (self.args.pgd_steps,self.args.pgd_step_size,os.environ.get('VITA_DIAG_RESTARTS'),os.environ.get('VITA_DIAG_GRADIENT'))!=(20,.5,'3','complete'):
        raise AssertionError('Strong search specification changed')
    rng=torch.get_rng_state().clone()
    cuda_rng=torch.cuda.get_rng_state(inputs.device) if inputs.is_cuda else None
    # A shallow MAC proxy isolates optimizer metadata; no recurrent state advances.
    weak=copy.copy(self)
    weak.args=copy.copy(self.args);weak.args.pgd_steps=5
    with one_restart():
        weak_pair=pgd.attack.vita_pgd(weak,inputs,hidden,obs,data,prior,coefficients)
    pair=pgd.attack.vita_pgd(self,inputs,hidden,obs,data,prior,coefficients)
    valid=data['alive'].squeeze(-1)*data['valid']*(self._avail.sum(-1)>=2).float()*getattr(self,'action_active_mask',1)
    with torch.no_grad():
        clean_data=dict(data,profile_epsilon=torch.zeros_like(data['profile_epsilon']),edge_drop=torch.zeros_like(data['edge_drop']))
        clean_q=self.agent(inputs,hidden,obs,clean_data,prior,coefficients,kind='seen_random_joint')[0]
        greedy=clean_q.masked_fill(self._avail==0,-1e9).argmax(-1,keepdim=True)

        def score(value):
            q=self.agent(inputs,hidden,obs,data,prior,coefficients,override=value)[0]
            alternative=q.masked_fill(self._avail==0,-1e9).scatter(-1,greedy,-1e9).max(-1).values
            return ((alternative-q.gather(-1,greedy).squeeze(-1))*valid).sum(-1)/valid.sum(-1).clamp_min(1)

        weak_score,strong_score=score(weak_pair),score(pair)
        eligible=valid.sum(-1)>0
        tolerance=1e-6
        if not torch.isfinite(strong_score).all() or (eligible.any() and (weak_score-strong_score)[eligible].max()>tolerance):
            raise AssertionError('Extended search is weaker than complete-gradient five-step search')
        proof=getattr(self,'_strong_search_proof',dict(environment_states=0,improved_states=0,
                                                      margin_gain_sum=0.,minimum_margin_gain=None))
        gain=(strong_score-weak_score)[eligible]
        if gain.numel():
            proof['environment_states']+=gain.numel()
            proof['improved_states']+=int((gain>tolerance).sum())
            proof['margin_gain_sum']+=gain.double().sum().item()
            low=gain.min().item()
            proof['minimum_margin_gain']=low if proof['minimum_margin_gain'] is None else min(proof['minimum_margin_gain'],low)
        self._strong_search_proof=proof
        self._last_pgd_budget=pgd.budget_checks(inputs,data,pair)
    torch.testing.assert_close(torch.get_rng_state(),rng,rtol=0,atol=0)
    if cuda_rng is not None:torch.testing.assert_close(torch.cuda.get_rng_state(inputs.device),cuda_rng,rtol=0,atol=0)
    audit=getattr(self,'_diagnostic_audit',None)
    if audit is not None and not audit['probes']:self._diagnostic_audited=False
    return pair


def evaluate(runner,episodes,scenario,logger):
    args,mac=runner.args,runner.mac
    if not args.evaluate or scenario!='pgd_joint':raise AssertionError('Frozen PGD only')
    if any(getattr(args,key) for key in ('source_recovery','decision_quality','residual_trust')):raise AssertionError('Wrong checkpoint flags')
    if args.recovery_interface!=('legacy' if VARIANT=='full' else 'separated_v1'):raise AssertionError('Wrong interface')
    if schedule(args,mac.t_env)['gate']!=1 or schedule(args,mac.t_env)['comm']!=1:raise AssertionError('Defense not fully enabled')
    weights={key:value.clone() for key,value in mac.agent.state_dict().items()}
    for p in mac.agent.parameters():p.requires_grad_(False)
    mac.agent.eval()
    collector=pgd.Collector(mac)
    handle=mac.agent.communication.message_recovery.register_forward_hook(collector.recovery_hook)
    original=mac.select_actions

    def select(batch,t_ep,t_env,bs=slice(None),test_mode=False):
        result=original(batch,t_ep,t_env,bs=bs,test_mode=test_mode)
        with torch.no_grad():
            collector.observe(batch,t_ep,bs)
            if VARIANT=='key_cap':
                diag=mac.agent._key_routing_diagnostics
                b,n,k=batch['neighbor_ids'][:,t_ep].shape
                mask=batch['neighbor_mask'][:,t_ep].bool()
                active=torch.zeros((b,1,1,1),device=mask.device,dtype=torch.bool);active[bs]=True
                mask=mask&active
                bound=diag['safe_bound'].reshape(b,n,k,1)
                attention=diag['head_attention'].reshape(b,n,k,-1)
                if (attention-bound).masked_fill(~mask,0).max()>2e-6:raise AssertionError('Attention cap violated')
                collector.mean('key_routing.clipped_head_fraction',diag['clipped'].float().reshape(b,n,k,-1),mask)
        return result

    mac.select_actions=select
    try:result=pgd.STANDARD_EVALUATE(runner,episodes,scenario,logger)
    finally:mac.select_actions=original;handle.remove()
    for key,value in weights.items():torch.testing.assert_close(value,mac.agent.state_dict()[key],rtol=0,atol=0)
    if any(p.grad is not None for p in mac.agent.parameters()):raise AssertionError('Weight gradient')
    pgd.validate_audit(mac._diagnostic_audit)
    proof=mac._strong_search_proof
    if proof['environment_states']<=0 or proof['minimum_margin_gain'] < -1e-6:raise AssertionError('Invalid search proof')
    mechanisms=collector.report();mechanisms.update(weights_unchanged=True,labels_used_by_execution=False,variant=VARIANT)
    audit=dict(variant=VARIANT,steps=20,restarts=3,step_size=.5,gradient_mode='complete',audit=mac._diagnostic_audit,
               five_step_comparison=proof,weights_unchanged=True,
               selection='Best per-environment legal-alternative margin across every visited candidate. Includes historical stock five-step and complete five-step prefix.',
               scope='Spherical-direction PGD on current state; histories fixed during each search. No full-episode return optimization.',
               no_oracle_policy=True)
    for name,value in [('mechanisms.json',mechanisms),('strong_pgd_audit.json',audit)]:
        (logger.output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    return result


VITAMAC._pgd=strong_pgd
runtime.evaluate=evaluate
if __name__=='__main__':runtime.main()
