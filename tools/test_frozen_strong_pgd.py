"""Strong-search monotonicity, gradients, budgets and immutable states."""
import importlib.util
import os
from pathlib import Path
import unittest

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('native_fixture',HERE/'test_vita_qmix_native_attention.py')
fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
import torch
from vita_qmix.controller import VITAMAC
from vita_qmix.config import schedule
import evaluate_frozen_strong_pgd as entry
from frozen_key_risk_policy import Adapter


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(14518);torch.set_num_threads(1)
        os.environ.update(VITA_DIAG_GRADIENT='complete',VITA_DIAG_RESTARTS='3')

    def test_strong_search_keeps_five_step_margin_and_frozen_state_in_all_variants(self):
        for variant in ('full','interface','key_cap'):
            args,batch,_=fixture.fixture()
            args.evaluate=True;args.recovery_interface='legacy' if variant=='full' else 'separated_v1'
            args.pgd_steps,args.pgd_step_size=20,.5
            mac=VITAMAC(batch.scheme,{'agents':args.n_agents},args);mac.agent.eval();mac.init_hidden(batch.batch_size);mac.t_env=1300000
            for p in mac.agent.parameters():p.requires_grad_(False)
            inputs,data,_,prior=mac.prepare_step(batch,0)
            data['profile_epsilon'].fill_(.8);data['episode_node_mask'].zero_();data['episode_node_mask'][:,0]=1
            data['edge_drop'].zero_();data['edge_corrupt'].fill_(1.)
            mac._avail=batch['avail_actions'][:,0];mac.action_active_mask=torch.ones(batch.batch_size,1)
            adapter=Adapter('node_odds_cap') if variant=='key_cap' else None
            if adapter:adapter.install()
            weights={k:v.clone() for k,v in mac.agent.state_dict().items()}
            hidden,reputation=mac.hidden_states.clone(),mac.reputation.clone();rng=torch.get_rng_state().clone()
            try:
                with torch.no_grad():pair=entry.strong_pgd(mac,inputs,mac.hidden_states,batch['obs'][:,0],data,prior,schedule(args,mac.t_env))
                entry.pgd.validate_audit(mac._diagnostic_audit)
                proof=mac._strong_search_proof
                self.assertGreater(proof['environment_states'],0)
                self.assertGreaterEqual(proof['minimum_margin_gain'],-1e-6)
                for value,mask in mac._last_pgd_budget.values():
                    torch.testing.assert_close(value[mask],torch.full_like(value[mask],.8),rtol=0,atol=2e-4)
                self.assertTrue(all(torch.isfinite(x).all() for x in pair))
                for key,value in weights.items():torch.testing.assert_close(value,mac.agent.state_dict()[key],rtol=0,atol=0)
                torch.testing.assert_close(hidden,mac.hidden_states,rtol=0,atol=0)
                torch.testing.assert_close(reputation,mac.reputation,rtol=0,atol=0)
                torch.testing.assert_close(rng,torch.get_rng_state(),rtol=0,atol=0)
                self.assertTrue(all(p.grad is None for p in mac.agent.parameters()))
                self.assertEqual(args.pgd_steps,20);self.assertEqual(os.environ['VITA_DIAG_RESTARTS'],'3')
            finally:
                if adapter:adapter.restore()

    def test_search_metadata_scope_is_restored_on_failure(self):
        with self.assertRaises(RuntimeError):
            with entry.one_restart():
                self.assertEqual(os.environ['VITA_DIAG_RESTARTS'],'1')
                raise RuntimeError('test')
        self.assertEqual(os.environ['VITA_DIAG_RESTARTS'],'3')


if __name__=='__main__':unittest.main(verbosity=2)
