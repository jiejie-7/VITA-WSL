"""Actual final-ablation checkpoint checks for the frozen strong-PGD entry."""
import copy
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import test_frozen_trained_key as fixture
import evaluate_frozen_core_ablations as evaluation
import run_frozen_core_ablations_wsl as queue
import torch
from vita_qmix.config import schedule

ROOT = Path('/home/jiejie/VITA/paper-runs/ablations/1o_2r_vs_4r/VITA_QMIX_ATT/whole_module_key_1m_20261015')


def final_model(variant):
    run = ROOT / variant / 'seed1'
    args, batch, mac = fixture.checkpoint_fixture(run)
    args.evaluate = True
    args.pgd_steps, args.pgd_step_size = 20, .5
    checkpoint = Path((run / 'FINAL_CHECKPOINT').read_text().strip())
    mac.agent.load_state_dict(torch.load(checkpoint / 'agent.th', map_location='cpu', weights_only=True))
    mac.t_env = 1000000
    mac.agent.eval()
    mac.init_hidden(batch.batch_size)
    for parameter in mac.agent.parameters():
        parameter.requires_grad_(False)
    return args, batch, mac


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(151053)
        torch.set_num_threads(1)

    def test_final_checkpoints_have_expected_removed_and_retained_modules(self):
        for variant in evaluation.VARIANTS:
            with self.subTest(variant=variant):
                args, _, mac = final_model(variant)
                evaluation.check_variant(args, mac, variant)
                for wrong in evaluation.VARIANTS:
                    if wrong != variant:
                        with self.assertRaises(AssertionError):
                            evaluation.check_variant(args, mac, wrong)

    def test_existing_full_and_interface_results_match_the_reference_protocol(self):
        _, _, _, previous = queue.configurations()
        selected = [row for row in previous['jobs'] if row['variant'] in ('trained_key_cap', 'interface')]
        self.assertEqual(len(selected), 18)
        for row in selected:
            job = {key: row[key] for key in ('variant', 'scenario', 'seed')}
            with self.subTest(**job):
                result = queue.validate(Path(row['output']), job)
                self.assertEqual(result['episodes'], 64)

    def test_wrong_mode_or_key_policy_is_rejected(self):
        args, _, mac = final_model('wo_trust')
        for key, value in (('evaluate', False), ('key_risk_policy', 'node_odds_cap'),
                           ('decision_quality', True), ('recovery_interface', 'legacy')):
            changed = copy.copy(args)
            setattr(changed, key, value)
            with self.subTest(key=key), self.assertRaises(AssertionError):
                evaluation.check_variant(changed, mac, 'wo_trust')

    def test_post_action_collector_handles_physically_removed_modules(self):
        for variant in evaluation.VARIANTS:
            with self.subTest(variant=variant):
                _, batch, mac = final_model(variant)
                mac.attack_kind = 'seen_random_joint'
                collector = evaluation.Collector(mac)
                handle = mac.agent.communication.message_recovery.register_forward_hook(collector.recovery_hook)
                try:
                    with torch.no_grad():
                        for t in range(batch.max_seq_length):
                            mac.select_actions(batch, t, mac.t_env, test_mode=True)
                            collector.observe(batch, t, slice(None))
                    report = collector.report()
                    self.assertGreater(report['environment_steps'], 0)
                    self.assertTrue(report['means'])
                    if variant == 'wo_trust':
                        self.assertEqual(report['confusions'], {})
                        self.assertIsNone(mac.agent.communication.temporal_sender_reputation)
                finally:
                    handle.remove()

    def test_both_actual_checkpoints_support_model_specific_complete_strong_pgd(self):
        for variant in evaluation.VARIANTS:
            with self.subTest(variant=variant):
                args, batch, mac = final_model(variant)
                evaluation.check_variant(args, mac, variant)
                before = {key: value.clone() for key, value in mac.agent.state_dict().items()}
                inputs, data, _, prior = mac.prepare_step(batch, 0)
                data['profile_epsilon'].fill_(.8)
                data['edge_drop'].zero_()
                data['edge_corrupt'].fill_(1)
                data['episode_node_mask'].zero_()
                data['episode_node_mask'][:, 0] = 1
                mac._avail = batch['avail_actions'][:, 0]
                mac.action_active_mask = torch.ones(batch.batch_size, 1)
                with patch.dict(os.environ, {'VITA_DIAG_GRADIENT': 'complete', 'VITA_DIAG_RESTARTS': '3'}):
                    pair = evaluation.strong.strong_pgd(mac, inputs, mac.hidden_states,
                                                       batch['obs'][:, 0], data, prior, schedule(args, mac.t_env))
                evaluation.pgd.validate_audit(mac._diagnostic_audit)
                self.assertGreater(mac._strong_search_proof['environment_states'], 0)
                self.assertGreaterEqual(mac._strong_search_proof['minimum_margin_gain'], -1e-6)
                self.assertTrue(all(torch.isfinite(value).all() for value in pair))
                self.assertTrue(all(parameter.grad is None for parameter in mac.agent.parameters()))
                for key, value in before.items():
                    torch.testing.assert_close(value, mac.agent.state_dict()[key], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
