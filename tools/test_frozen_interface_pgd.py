"""CPU invariants for the independent Full/interface PGD comparison."""
import importlib.util
import os
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('native_fixture', HERE/'test_vita_qmix_native_attention.py')
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)
import torch
from vita_qmix.config import schedule
from vita_qmix.controller import VITAMAC
import evaluate_frozen_interface_pgd as entry
from src.vita.components.trust_conditioned_message_recovery import TrustConditionedMessageRecovery


def make(interface):
    args, batch, _ = fixture.fixture()
    args.recovery_interface = interface
    args.evaluate = True
    args.pgd_steps, args.pgd_step_size = 5, .5
    mac = VITAMAC(batch.scheme, {'agents':args.n_agents}, args)
    mac.agent.eval()
    mac.init_hidden(batch.batch_size)
    mac.t_env = 1300000
    return args, batch, mac


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(14315)
        torch.set_num_threads(1)
        os.environ.update(VITA_DIAG_GRADIENT='complete', VITA_DIAG_RESTARTS='1')

    def test_effective_gradients_budget_and_state_are_checked_for_both_interfaces(self):
        for interface in ('legacy', 'separated_v1'):
            args, batch, mac = make(interface)
            inputs, data, _, prior = mac.prepare_step(batch, 0)
            data['profile_epsilon'].fill_(.8)
            data['episode_node_mask'].zero_()
            data['episode_node_mask'][:, 0] = 1
            data['edge_corrupt'].fill_(1.)
            data['edge_drop'].zero_()
            data['edge_drop'][:, 1, 0] = 1
            mac._avail = batch['avail_actions'][:, 0]
            mac.action_active_mask = torch.ones(batch.batch_size, 1)
            weights = {key:value.clone() for key,value in mac.agent.state_dict().items()}
            hidden, reputation = mac.hidden_states.clone(), mac.reputation.clone()
            for p in mac.agent.parameters(): p.requires_grad_(False)
            with torch.no_grad():
                pair = entry.frozen_pgd(mac, inputs, mac.hidden_states, batch['obs'][:, 0],
                                        data, prior, schedule(args, mac.t_env))
            entry.validate_audit(mac._diagnostic_audit)
            self.assertTrue(all(torch.isfinite(value).all() for value in pair))
            for key,value in weights.items():
                torch.testing.assert_close(value, mac.agent.state_dict()[key], rtol=0, atol=0)
            torch.testing.assert_close(hidden, mac.hidden_states, rtol=0, atol=0)
            torch.testing.assert_close(reputation, mac.reputation, rtol=0, atol=0)
            self.assertTrue(all(p.grad is None for p in mac.agent.parameters()))
            self.assertGreater(mac.last_pgd['agents'], 0)
            for values, mask in mac._last_pgd_budget.values():
                self.assertTrue(mask.any())
                torch.testing.assert_close(values[mask], torch.full_like(values[mask], .8), rtol=0, atol=2e-4)
            wrong = dict(data, profile_epsilon=data['profile_epsilon']*.5)
            # A fresh budget is explicitly applied, not borrowed from another model.
            checks = entry.budget_checks(inputs, wrong, pair)
            for values, mask in checks.values():
                torch.testing.assert_close(values[mask], torch.full_like(values[mask], .4), rtol=0, atol=2e-4)

    def test_actual_candidate_errors_replace_legacy_blends(self):
        for interface in ('legacy', 'separated_v1'):
            args, batch, mac = make(interface)
            batch['edge_drop'][:, 0, 0, 0] = 1
            batch['episode_node_mask'].zero_()
            collector = entry.Collector(mac)
            hook = mac.agent.communication.message_recovery.register_forward_hook(collector.recovery_hook)
            try:
                with torch.no_grad():
                    mac.forward(batch, 0, True)
                    collector.observe(batch, 0, slice(None))
            finally: hook.remove()
            report = collector.report()
            self.assertNotIn('drop.mixed_error', report['means'])
            ids = batch['neighbor_ids'][:, 0]
            clean = entry.gather_senders(mac._build_inputs(batch, 0), ids)
            candidate = collector.last_recovery['candidate_messages'].reshape_as(clean)
            errors = TrustConditionedMessageRecovery._per_edge_error(candidate, clean)[0]
            mask = batch['neighbor_mask'][:, 0].bool() & batch['edge_drop'][:, 0].bool()
            self.assertAlmostEqual(report['means']['drop.candidate_error']['mean'], errors[mask].mean().item(), places=6)
            if interface == 'separated_v1':
                repaired = mac.last_debug['repaired']
                torch.testing.assert_close(candidate[mask.expand_as(candidate)], repaired[mask.expand_as(repaired)], rtol=0, atol=0)

    def test_bad_or_missing_gradient_audit_is_rejected(self):
        for audit in (None, dict(exact_forward_parity=True, probes=[], gradient_norms={'complete':0})):
            with self.assertRaises(AssertionError): entry.validate_audit(audit)


if __name__ == '__main__': unittest.main(verbosity=2)
