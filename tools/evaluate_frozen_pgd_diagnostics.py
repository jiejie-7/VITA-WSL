"""Independent frozen entry: no edits to training modules or saved weights."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(add_help=False)
parser.add_argument('--method')
parser.add_argument('--self-test',action='store_true')
options,_=parser.parse_known_args()
BASELINE=options.method=='qmix_att'
ROOT=Path(os.environ['VITA_DIAG_BASELINE_ROOT']) if BASELINE else HERE.parent
for path in (ROOT/'external/on-policy',ROOT,ROOT/'src',ROOT/'external/pymarl2/src'):
    sys.path.insert(0,str(path))
from vita_qmix.bootstrap import pin_namespaces
pin_namespaces(ROOT)
import torch
import torch.nn.functional as F
from vita_qmix import main as runtime
from vita_qmix.events import gather_senders,transport
import frozen_pgd_diagnostics as attack

if BASELINE:
    from vita_qmix.native_attention_attack import NativeAttentionAttackMAC,attacked_attention
    actual=hashlib.sha256((ROOT/'src/vita_qmix/native_attention_attack.py').read_bytes()).hexdigest()
    if actual!='d8047f0fe995348ac870ec38eb038bbbbbc1cf63c54b74e7d65982769028e32a':
        raise AssertionError('Native baseline does not match saved training source hash')
    class FrozenNativeMAC(NativeAttentionAttackMAC):
        def select_actions(self,batch,t_ep,t_env,bs=slice(None),test_mode=False):
            self.action_active_mask=batch['filled'].new_zeros((batch.batch_size,1)).float()
            self.action_active_mask[bs]=1
            self.agent.eval()
            return super().select_actions(batch,t_ep,t_env,bs,test_mode)
        def q_forward(self,inputs,hidden,data,override=None):
            b,n,d=inputs.shape
            core=self.agent
            h=core.rnn(F.relu(core.fc1(inputs.reshape(-1,d)),inplace=True),hidden.reshape(-1,self.args.rnn_hidden_dim))
            ids,valid=data['neighbor_ids'],data['neighbor_mask']
            received,mask,_=transport(inputs,data,'seen_random_joint',override)
            peer=received+gather_senders(inputs,ids)*(1-valid)
            peer_mask=mask+(1-valid)
            index=ids[...,None].expand(b,n,n-1,d)
            tokens=inputs[:,None].expand(b,n,n,d).clone().scatter(2,index,peer)
            masks=inputs.new_ones(b,n,n).scatter(2,ids,peer_mask.squeeze(-1))
            att=F.relu(core.fc2(attacked_attention(core,inputs,tokens,masks)),inplace=True).reshape(b*n,-1)
            return core.fc3(torch.cat((h,att),-1)).reshape(b,n,-1),h.reshape(b,n,-1)
        def forward(self,batch,t,test_mode=False):
            self.last_pgd=None
            if self.attack_kind!='pgd_joint':
                return super().forward(batch,t,test_mode)
            if not self.args.evaluate or self.agent.training:
                raise AssertionError('Frozen evaluation only')
            inputs=self._build_inputs(batch,t)
            data={key:batch[key][:,t] for key in ('neighbor_ids','neighbor_mask','edge_drop','edge_corrupt','direction_seed','alive')}
            data.update(profile_epsilon=batch['profile_epsilon'],episode_node_mask=batch['episode_node_mask'])
            avail=batch['avail_actions'][:,t]
            valid=data['alive'].squeeze(-1)*batch['filled'][:,t].float()
            valid=valid*(avail.sum(-1)>=2).to(valid.dtype)*getattr(self,'action_active_mask',1)
            call=lambda pair,events:self.q_forward(inputs,self.hidden_states,events,pair)[0]
            pair=attack.optimize(self,inputs,data,avail,valid,call)
            q,self.hidden_states=self.q_forward(inputs,self.hidden_states,data,pair)
            return q
    runtime.NativeAttentionAttackMAC=FrozenNativeMAC
    original_load=runtime.load_config
    def load(method,map_name,overrides=None):
        values=dict(overrides or {})
        if not values.get('evaluate') or method!='qmix_att':
            raise AssertionError('Frozen baseline only')
        scenario=values['eval_scenario']
        if scenario=='pgd_joint': values['eval_scenario']='seen_random_joint'
        args=original_load(method,map_name,values)
        args.eval_scenario=scenario
        return args
    runtime.load_config=load
else:
    from vita_qmix.controller import VITAMAC
    VITAMAC._pgd=attack.vita_pgd

STANDARD_EVALUATE=runtime.evaluate
def evaluate(runner,episodes,scenario,logger):
    if not runner.args.evaluate: raise AssertionError('Frozen only')
    if BASELINE:
        result=STANDARD_EVALUATE(runner,episodes,scenario,logger)
    else:
        spec=importlib.util.spec_from_file_location('offline_mechanisms',HERE/'evaluate_vita_qmix_mechanisms.py')
        mechanism=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mechanism)
        mechanism.STANDARD_EVALUATE=STANDARD_EVALUATE
        result=mechanism.instrumented_evaluate(runner,episodes,scenario,logger)
    report=dict(gradient_mode=os.environ.get('VITA_DIAG_GRADIENT','stock'),
                restarts=int(os.environ.get('VITA_DIAG_RESTARTS','1')),
                steps=runner.args.pgd_steps,step_size=runner.args.pgd_step_size,
                selection='Maximum action margin per environment over every visited candidate; historical five-step candidate included in extended search.',
                audit=getattr(runner.mac,'_diagnostic_audit',None),code_root=str(ROOT))
    (logger.output/'pgd_audit.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    return result
runtime.evaluate=evaluate
if __name__=='__main__':
    if options.self_test:
        if not BASELINE: raise AssertionError('Baseline self-test only')
        spec=importlib.util.spec_from_file_location('baseline_fixture',ROOT/'tools/test_qmix_att_random_adapter.py')
        fixture=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fixture)
        torch.set_num_threads(1)
        torch.manual_seed(803)
        args,batch,original=fixture.fixture()
        args.evaluate=True
        extended=FrozenNativeMAC(batch.scheme,{'agents':args.n_agents},args)
        extended.agent.load_state_dict(original.agent.state_dict())
        original.agent.eval(); extended.agent.eval()
        for kind in ('clean','seen_random_joint'):
            original.init_hidden(batch.batch_size); extended.init_hidden(batch.batch_size)
            original.attack_kind=extended.attack_kind=kind
            for t in range(batch.max_seq_length):
                with torch.no_grad():
                    expected=original.forward(batch,t,True); observed=extended.forward(batch,t,True)
                torch.testing.assert_close(expected,observed,rtol=0,atol=0)
                torch.testing.assert_close(original.hidden_states,extended.hidden_states,rtol=0,atol=0)
        extended.init_hidden(batch.batch_size)
        extended.attack_kind='pgd_joint'
        args.pgd_steps=5; args.pgd_step_size=.5
        weights={key:value.clone() for key,value in extended.agent.state_dict().items()}
        with torch.no_grad(): result=extended.forward(batch,0,True)
        assert torch.isfinite(result).all() and extended.last_pgd['agents']>0
        assert all(parameter.grad is None for parameter in extended.agent.parameters())
        for key,value in weights.items(): torch.testing.assert_close(value,extended.agent.state_dict()[key],rtol=0,atol=0)
        print('PASS: baseline source hash, exact Clean/random parity, finite frozen PGD')
    else:
        runtime.main()
