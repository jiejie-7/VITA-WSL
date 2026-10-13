import copy
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
fixture = load('mechanism_fixture', 'test_vita_qmix_native_attention.py')
diagnostic = load('diagnostic_entry', 'evaluate_vita_qmix_mechanisms.py')
torch = fixture.torch


class CollectorTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(821)

    def test_collection_does_not_change_actions_debug_rng_or_parameters(self):
        for scenario in ('clean', 'seen_random_joint', 'pgd_joint'):
            args, batch, mac = fixture.fixture()
            args.pgd_steps = 5
            mac.attack_kind = scenario
            mac.init_hidden(batch.batch_size)
            other = copy.deepcopy(mac)
            before = {k: v.detach().clone() for k, v in other.agent.state_dict().items()}
            rng = torch.get_rng_state().clone()
            reference = mac.select_actions(batch, 0, 1300000, bs=[0, 1], test_mode=True)
            after = torch.get_rng_state().clone()
            torch.set_rng_state(rng)
            collector = diagnostic.Collector(other)
            handle = other.agent.communication.message_recovery.register_forward_hook(collector.recovery_hook)
            observed = other.select_actions(batch, 0, 1300000, bs=[0, 1], test_mode=True)
            with torch.no_grad():
                collector.observe(batch, 0, [0, 1])
            handle.remove()
            torch.testing.assert_close(reference, observed, rtol=0, atol=0)
            torch.testing.assert_close(after, torch.get_rng_state(), rtol=0, atol=0)
            for key, value in mac.last_debug.items():
                torch.testing.assert_close(value, other.last_debug[key], rtol=0, atol=0)
            for key, value in before.items():
                torch.testing.assert_close(value, other.agent.state_dict()[key], rtol=0, atol=0)
            self.assertTrue(all(p.grad is None for p in other.agent.parameters()))
            self.assertEqual(collector.report()['environment_steps'], 2)
            self.assertGreater(collector.report()['means']['normal.contribution']['count'], 0)

    def test_f1_threshold_and_missing_positive_denominators(self):
        _, _, mac = fixture.fixture()
        c = diagnostic.Collector(mac)
        c.confusion('known', torch.tensor([.8, .1, .6, .2]), torch.tensor([1., 1., 0., 0.]), torch.ones(4,dtype=torch.bool))
        row = c.report()['confusions']['known']
        self.assertEqual([row[k] for k in ('tp','fp','fn','tn')], [1,1,1,1])
        self.assertEqual(row['f1'], .5)
        c.confusion('clean', torch.tensor([.8,.1]), torch.zeros(2), torch.ones(2,dtype=torch.bool))
        self.assertIsNone(c.report()['confusions']['clean']['f1'])
        self.assertEqual(c.report()['confusions']['clean']['false_positive_rate'], .5)


if __name__ == '__main__':
    unittest.main(verbosity=2)
