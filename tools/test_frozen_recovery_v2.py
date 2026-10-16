"""CPU invariants before any frozen recovery diagnosis."""
import copy
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('recovery_fixture', ROOT/'tools/test_vita_qmix_native_attention.py')
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)
import torch
from vita_qmix.config import schedule
from vita_qmix.controller import VITAMAC
ORIGINAL_FORWARD = VITAMAC.forward
import evaluate_frozen_recovery_v2 as entry
from frozen_recovery_interventions_v2 import Frame, fixed_value, Metrics, MODES
from src.vita.components.trust_conditioned_message_recovery import TrustConditionedMessageRecovery


def make(interface):
    args, batch, _ = fixture.fixture()
    args.recovery_interface = interface
    args.evaluate = True
    mac = VITAMAC(batch.scheme, {'agents': args.n_agents}, args)
    mac.agent.eval()
    mac.t_env = 1300000
    mac.init_hidden(batch.batch_size)
    return args, batch, mac


def frame_call(mac, batch):
    inputs, data, _, prior = mac.prepare_step(batch, 0)
    data['episode_node_mask'].zero_()
    data['edge_drop'].zero_()
    data['edge_drop'][0, 0, 0] = 1
    data['edge_corrupt'].zero_()
    args = (inputs, mac.hidden_states.clone(), batch['obs'][:, 0], data, prior, schedule(mac.args, mac.t_env))
    base = Frame(inputs, data)
    with entry.hooks.active(base, 'base'):
        result = mac.agent(*args, kind='seen_random_joint')
    return inputs, data, args, base, result


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(14314)
        entry.MODE, entry.PROBES = 'base', False
        entry.metrics = Metrics()

    def test_base_and_side_probes_preserve_original_q_state_rng_and_weights(self):
        for interface in ('legacy', 'separated_v1'):
            args, batch, mac = make(interface)
            expected=[]
            with torch.no_grad():
                for t in range(batch.max_seq_length):
                    expected.append((ORIGINAL_FORWARD(mac, batch, t, True).clone(), mac.hidden_states.clone(), mac.reputation.clone()))
            weights={key:value.clone() for key,value in mac.agent.state_dict().items()}
            for probes in (False, True):
                mac.init_hidden(batch.batch_size)
                entry.PROBES=probes
                rng=torch.get_rng_state().clone()
                with torch.no_grad():
                    for t,(q,h,reputation) in enumerate(expected):
                        torch.testing.assert_close(mac.forward(batch,t,True),q,rtol=0,atol=0)
                        torch.testing.assert_close(mac.hidden_states,h,rtol=0,atol=0)
                        torch.testing.assert_close(mac.reputation,reputation,rtol=0,atol=0)
                torch.testing.assert_close(torch.get_rng_state(),rng,rtol=0,atol=0)
            for key,value in weights.items():
                torch.testing.assert_close(mac.agent.state_dict()[key],value,rtol=0,atol=0)
            self.assertTrue(all(parameter.grad is None for parameter in mac.agent.parameters()))

    def test_fixed_values_preserve_actual_local_fallback_mass(self):
        for interface in ('legacy', 'separated_v1'):
            _,_,mac=make(interface)
            local=torch.randn(6,mac.agent.message_dim);peer=torch.randn(6,2,mac.agent.message_dim)
            ones=torch.ones(6,2,1);gate=ones*.3
            aggregation=mac.agent.aggregate(local,peer,ones,ones*.7,gate)
            result=fixed_value(mac.agent,local,peer,gate,aggregation)
            torch.testing.assert_close(result[0],aggregation[0],rtol=2e-5,atol=2e-6)
            if interface=='separated_v1':
                weights,own=aggregation[1:]
                h,d=mac.args.att_heads,mac.args.att_embed_dim
                values=mac.agent.q_core.att.tovalues(torch.cat((local[:,None],peer),1)).reshape(6,3,h,d)
                wrong=((torch.cat((own,weights),1)*torch.cat((ones[:,:1],gate),1))[...,None]*values).sum(1).reshape(6,h*d)
                self.assertGreater((wrong-result[0]).abs().max().item(),1e-4)

    def test_no_recovery_closes_drop_and_uses_raw_content_without_changing_risk(self):
        for interface in ('legacy','separated_v1'):
            _,batch,mac=make(interface)
            with torch.no_grad():
                inputs,data,args,base,result=frame_call(mac,batch)
                off=Frame(inputs,data,base)
                with entry.hooks.active(off,'no_recovery'):
                    q,hidden,debug,_=mac.agent(*args,kind='seen_random_joint')
            torch.testing.assert_close(off.output[0],base.output[4]['received'],rtol=0,atol=0)
            self.assertEqual(off.output[4]['recovery_alpha'].count_nonzero().item(),0)
            dropped=(data['edge_drop']>.5).reshape_as(off.output[1])
            for index in (1,2,3): self.assertEqual(off.output[index][dropped].count_nonzero().item(),0)
            for name in ('posterior','edge_prob'):
                expected=base.output[4][name]
                torch.testing.assert_close(debug[name].reshape_as(expected),expected,rtol=0,atol=0)
            torch.testing.assert_close(hidden,result[1],rtol=0,atol=0)
            self.assertTrue(torch.isfinite(q).all())

    def test_attack_truth_never_changes_base_or_no_recovery_execution(self):
        for interface in ('legacy','separated_v1'):
            _,batch,mac=make(interface)
            with torch.no_grad():
                inputs,data,args,base,result=frame_call(mac,batch)
                transport_labels={name:data[name].clone() for name in ('episode_node_mask','edge_corrupt','edge_drop')}
                for mode in ('base','no_recovery'):
                    observed=[]
                    for changed in (False,True):
                        frame=Frame(inputs,data,base if mode!='base' else None)
                        if changed: frame.node.fill_(1);frame.edge.fill_(1);frame.drop.fill_(1);frame.clean.add_(100)
                        with entry.hooks.active(frame,mode): observed.append(mac.agent(*args,kind='seen_random_joint')[0])
                        for name,value in transport_labels.items():torch.testing.assert_close(data[name],value,rtol=0,atol=0)
                    torch.testing.assert_close(observed[0],observed[1],rtol=0,atol=0)

    def test_fixed_probe_masks_gates_and_weights_are_unchanged(self):
        for interface in ('legacy','separated_v1'):
            _,batch,mac=make(interface)
            with torch.no_grad():
                inputs,data,args,base,_=frame_call(mac,batch)
                for mode in MODES[2:]:
                    frame=Frame(inputs,data,base)
                    with entry.hooks.active(frame,mode): result=mac.agent(*args,kind='seen_random_joint')
                    self.assertTrue(torch.isfinite(result[0]).all())
                    for index in (1,2,3):torch.testing.assert_close(frame.output[index],base.output[index],rtol=0,atol=0)
                    if 'fixed_attention' in mode:
                        for index in (1,2):torch.testing.assert_close(frame.aggregation[index],base.aggregation[index],rtol=0,atol=0)

    def test_error_accounting_uses_actual_candidate_not_old_alpha_formula(self):
        _,batch,mac=make('separated_v1')
        inputs,data,_,_=mac.prepare_step(batch,0)
        data['episode_node_mask'].zero_();data['edge_drop'].fill_(1)
        frame=Frame(inputs,data)
        ones=torch.ones_like(frame.valid)
        candidate=frame.clean*.8+.1
        raw=torch.zeros_like(candidate)
        frame.output=(candidate,ones,ones,ones*.3,dict(received=raw,recovery_alpha=ones*.25),None)
        frame.aggregation=(None,ones.expand(-1,-1,4)*.2,ones[:,:1].expand(-1,-1,4)*.6)
        available=batch['avail_actions'][:,0]
        q=torch.zeros_like(available,dtype=torch.float32)
        collector=Metrics()
        collector.observe(frame,{'base':(q,None,None,None)},q,available,torch.ones(batch.batch_size,mac.n_agents))
        expected=TrustConditionedMessageRecovery._per_edge_error(candidate,frame.clean)[0]
        selected=frame.valid.bool().expand_as(expected)
        self.assertAlmostEqual(collector.report()['means']['drop.candidate_error']['mean'],expected[selected].double().mean().item(),places=7)

    def test_frozen_guards(self):
        _,batch,mac=make('legacy')
        for change in ('learning','training','source','pgd'):
            other=copy.deepcopy(mac)
            if change=='learning':other.learning=True
            elif change=='training':other.agent.train()
            elif change=='source':other.args.source_recovery=True
            else:other.attack_kind='pgd_joint'
            with self.assertRaises((AssertionError,NotImplementedError)):other.forward(batch,0,True)


if __name__=='__main__':
    unittest.main(verbosity=2)
