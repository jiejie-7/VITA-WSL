"""Bound, no-oracle, parity and full-gradient checks before evaluation."""
import copy
import importlib.util
import os
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('native_fixture', HERE/'test_vita_qmix_native_attention.py')
fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
import torch
from vita_qmix.controller import VITAMAC
from vita_qmix.config import schedule
from vita_qmix.events import directions
import evaluate_frozen_interface_pgd as pgd
from frozen_key_risk_policy import Adapter, aggregate, cap_logits


def make():
    args,batch,_=fixture.fixture()
    args.evaluate=True;args.recovery_interface='separated_v1'
    args.pgd_steps=5;args.pgd_step_size=.5
    mac=VITAMAC(batch.scheme, {'agents':args.n_agents}, args)
    mac.t_env=1300000;mac.agent.eval();mac.init_hidden(batch.batch_size)
    for parameter in mac.agent.parameters():parameter.requires_grad_(False)
    return args,batch,mac


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(14517);torch.set_num_threads(1)
        os.environ.update(VITA_DIAG_GRADIENT='complete', VITA_DIAG_RESTARTS='1')

    def test_extreme_affinity_attention_bound_for_multiple_peer_counts(self):
        for k in (1,2,5,9,19):
            logits=torch.randn(7,k+1,4)*100
            risk=torch.linspace(0,1,7).reshape(7,1,1).expand(-1,k,1)
            capped,_,safe=cap_logits(logits,risk)
            attention=capped.softmax(1)
            self.assertTrue(torch.isfinite(attention).all())
            self.assertLessEqual(float((attention[:,1:]-safe).max()),2e-6)
            torch.testing.assert_close(capped[:,:1],logits[:,:1],rtol=0,atol=0)

    def test_low_risk_nonbinding_cap_has_original_forward_and_closed_edges_have_local_fallback(self):
        args,_,mac=make();agent=mac.agent
        local=torch.randn(6,agent.message_dim);peer=torch.randn(6,2,agent.message_dim)*.05
        ones=torch.ones(6,2,1);gate=ones*.4
        expected=agent.aggregate(local,peer,ones,ones,gate)
        result,diag=aggregate(agent,local,peer,ones,gate,ones*1e-6)
        self.assertFalse(diag['clipped'].any())
        for x,y in zip(result,expected):torch.testing.assert_close(x,y,rtol=0,atol=0)
        closed,_=aggregate(agent,local,peer,ones,torch.zeros_like(gate),ones*.999)
        torch.testing.assert_close(closed[0],agent.q_core.att.tovalues(local),rtol=0,atol=0)

    def test_disabled_adapter_preserves_clean_random_and_pgd_execution(self):
        for kind in ('clean','seen_random_joint','pgd_joint'):
            args,batch,mac=make();reference=copy.deepcopy(mac)
            mac.attack_kind=reference.attack_kind=kind
            expected=[]
            with torch.no_grad():
                for t in range(batch.max_seq_length):expected.append((reference.forward(batch,t,True).clone(),reference.hidden_states.clone(),reference.reputation.clone()))
            adapter=Adapter('none');adapter.install()
            try:
                with torch.no_grad():
                    for t,(q,h,reputation) in enumerate(expected):
                        torch.testing.assert_close(mac.forward(batch,t,True),q,rtol=0,atol=0)
                        torch.testing.assert_close(mac.hidden_states,h,rtol=0,atol=0)
                        torch.testing.assert_close(mac.reputation,reputation,rtol=0,atol=0)
            finally:adapter.restore()

    def test_routing_uses_predicted_risk_not_private_attack_labels(self):
        args,batch,mac=make();inputs,data,_,prior=mac.prepare_step(batch,0)
        coefficients=schedule(args,mac.t_env)
        adapter=Adapter('node_odds_cap');adapter.install()
        try:
            clean=dict(data, profile_epsilon=torch.zeros_like(data['profile_epsilon']),edge_drop=torch.zeros_like(data['edge_drop']))
            changed=dict(clean,episode_node_mask=1-clean['episode_node_mask'],edge_corrupt=1-clean['edge_corrupt'])
            with torch.no_grad():
                expected=mac.agent(inputs,mac.hidden_states,batch['obs'][:,0],clean,prior,coefficients,kind='seen_random_joint')
                observed=mac.agent(inputs,mac.hidden_states,batch['obs'][:,0],changed,prior,coefficients,kind='seen_random_joint')
            torch.testing.assert_close(expected[0],observed[0],rtol=0,atol=0)
            for key in ('posterior','edge_prob','candidate','repaired','recovery_alpha','soft_gate'):
                torch.testing.assert_close(expected[2][key],observed[2][key],rtol=0,atol=0)
        finally:adapter.restore()

    def test_adaptive_attack_has_complete_gradients_frozen_weights_and_same_candidate_gate(self):
        args,batch,mac=make();inputs,data,_,prior=mac.prepare_step(batch,0)
        data['profile_epsilon'].fill_(.8);data['episode_node_mask'].zero_();data['episode_node_mask'][:,0]=1
        data['edge_drop'].zero_();data['edge_corrupt'].fill_(1.)
        mac._avail=batch['avail_actions'][:,0];mac.action_active_mask=torch.ones(batch.batch_size,1)
        weights={k:v.clone() for k,v in mac.agent.state_dict().items()};rng=torch.get_rng_state().clone()
        with torch.no_grad():original=mac.agent(inputs,mac.hidden_states,batch['obs'][:,0],data,prior,schedule(args,mac.t_env))
        adapter=Adapter('node_odds_cap');adapter.install()
        try:
            with torch.no_grad():
                changed=mac.agent(inputs,mac.hidden_states,batch['obs'][:,0],data,prior,schedule(args,mac.t_env))
                pair=pgd.frozen_pgd(mac,inputs,mac.hidden_states,batch['obs'][:,0],data,prior,schedule(args,mac.t_env))
            for key in ('candidate','repaired','recovery_alpha','posterior','soft_gate','candidate_mask'):
                torch.testing.assert_close(original[2][key],changed[2][key],rtol=0,atol=0)
            pgd.validate_audit(mac._diagnostic_audit)
            self.assertTrue(all(torch.isfinite(x).all() for x in pair))
            torch.testing.assert_close(torch.get_rng_state(),rng,rtol=0,atol=0)
            for key,value in weights.items():torch.testing.assert_close(value,mac.agent.state_dict()[key],rtol=0,atol=0)
            self.assertTrue(all(p.grad is None for p in mac.agent.parameters()))
        finally:adapter.restore()


if __name__=='__main__':unittest.main(verbosity=2)
