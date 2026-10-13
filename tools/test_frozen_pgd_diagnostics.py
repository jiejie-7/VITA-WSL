"""Value-preserving gradient audit and immutable attack regression checks."""
import copy
import importlib.util
from pathlib import Path
import unittest

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('native_fixture',HERE/'test_vita_qmix_native_attention.py')
fixture=importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)
import torch
from vita_qmix.config import schedule
import frozen_pgd_diagnostics as diagnostic


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1138)
    def test_scoped_detach_override_preserves_values_and_restores_on_exception(self):
        original=torch.Tensor.detach
        x=torch.tensor([.7],requires_grad=True)
        native=x.detach().square()+x
        with diagnostic.complete_forward_gradient(True):
            complete=x.detach().square()+x
        torch.testing.assert_close(native,complete,rtol=0,atol=0)
        self.assertEqual(torch.autograd.grad(native,x)[0].item(),1.)
        self.assertAlmostEqual(torch.autograd.grad(complete,x)[0].item(),2.4,places=5)
        try:
            with diagnostic.complete_forward_gradient(True): raise RuntimeError('test')
        except RuntimeError: pass
        self.assertIs(torch.Tensor.detach,original)
    def test_real_forward_finite_difference_and_frozen_weights(self):
        args,batch,mac=fixture.fixture()
        args.pgd_steps=20
        mac.agent.eval()
        mac.init_hidden(batch.batch_size)
        mac.t_env=1000208
        inputs,data,_,prior=mac.prepare_step(batch,0)
        data['profile_epsilon'].fill_(.8)
        data['episode_node_mask'].zero_()
        data['episode_node_mask'][:,0]=1
        data['edge_drop'].zero_()
        data['edge_corrupt'].zero_()
        avail=batch['avail_actions'][:,0]
        mac._avail=avail
        mac.action_active_mask=torch.ones(batch.batch_size,1)
        before={key:value.clone() for key,value in mac.agent.state_dict().items()}
        rng=torch.get_rng_state().clone()
        pair=diagnostic.vita_pgd(mac,inputs,mac.hidden_states,batch['obs'][:,0],data,prior,schedule(args,mac.t_env))
        self.assertTrue(all(torch.isfinite(value).all() for value in pair))
        self.assertTrue(mac._diagnostic_audit['exact_forward_parity'])
        self.assertTrue(mac._diagnostic_audit['probes'])
        for row in mac._diagnostic_audit['probes']:
            if row['step']==.002:
                self.assertLess(row['errors']['complete'],.005)
        torch.testing.assert_close(rng,torch.get_rng_state(),rtol=0,atol=0)
        for key,value in before.items(): torch.testing.assert_close(value,mac.agent.state_dict()[key],rtol=0,atol=0)
        self.assertTrue(all(parameter.grad is None for parameter in mac.agent.parameters()))
        self.assertEqual(mac.last_pgd['agents'],6.)
        print(mac._diagnostic_audit)

if __name__=='__main__': unittest.main(verbosity=2)
