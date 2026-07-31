from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np

from onpolicy.runner.shared.smac_runner import SMACRunner


class OnlineRunnerStateTests(unittest.TestCase):
    @staticmethod
    def _graph():
        neighbor_idx = np.asarray(
            [
                [
                    [1, 2, 3],
                    [0, 2, 3],
                    [0, 1, 3],
                    [0, 1, 2],
                ]
            ],
            dtype=np.int64,
        )
        mask = np.ones((*neighbor_idx.shape, 1), dtype=np.float32)
        return neighbor_idx, mask

    @staticmethod
    def _runner() -> SMACRunner:
        runner = object.__new__(SMACRunner)
        runner._vita_online_attribution_enable = True
        runner._vita_online_summary_confidence_reports = 3
        runner._vita_shared_attack_epsilon = 0.2
        runner.num_agents = 4
        predictor_cfg = SimpleNamespace(hidden_dim=64, message_dim=128)
        policy = SimpleNamespace(
            agent=SimpleNamespace(
                clean_message_predictor=SimpleNamespace(cfg=predictor_cfg)
            )
        )
        runner.trainer = SimpleNamespace(policy=policy)
        runner._vita_eval_sender_reputation = np.full(
            (1, 4, 4), 0.2, dtype=np.float32
        )
        runner._vita_eval_online_predictor_hidden = None
        runner._vita_eval_online_predictor_last = None
        runner._vita_eval_online_predictor_available = None
        runner._vita_eval_online_report_score = None
        runner._vita_eval_online_report_available = None
        runner._vita_eval_online_summary_bytes = 0.0
        runner._vita_eval_online_summary_steps = 0
        runner._vita_init_online_eval_state(1)
        return runner

    def test_update_scatter_uses_sender_ids_not_neighbor_slots(self) -> None:
        runner = self._runner()
        neighbor_idx, mask = self._graph()
        envs, receivers, slots = neighbor_idx.shape
        shape = (envs * receivers, slots)
        policy = runner.trainer.policy
        hidden = np.zeros((*shape, 64), dtype=np.float32)
        last = np.zeros((*shape, 128), dtype=np.float32)
        history = np.ones((*shape, 1), dtype=np.float32)
        evidence = np.zeros((*shape, 1), dtype=np.float32)
        evidence_available = np.ones((*shape, 1), dtype=np.float32)
        posterior = np.zeros((*shape, 1), dtype=np.float32)
        for receiver in range(receivers):
            for slot in range(slots):
                flat_receiver = receiver
                sender = int(neighbor_idx[0, receiver, slot])
                hidden[flat_receiver, slot, 0] = 10.0 * receiver + sender
                posterior[flat_receiver, slot, 0] = 0.1 * (sender + 1)
        policy.last_online_predictor_hidden_state = hidden
        policy.last_online_predictor_last_message = last
        policy.last_online_predictor_history_available = history
        policy.last_online_local_evidence = evidence
        policy.last_online_local_evidence_available = evidence_available
        policy.last_node_attack_posterior = posterior
        runner._vita_update_online_eval_state(neighbor_idx, mask)
        for receiver in range(receivers):
            for sender in range(receivers):
                if sender == receiver:
                    continue
                self.assertAlmostEqual(
                    float(
                        runner._vita_eval_online_predictor_hidden[
                            0, receiver, sender, 0
                        ]
                    ),
                    10.0 * receiver + sender,
                )
                self.assertAlmostEqual(
                    float(
                        runner._vita_eval_sender_reputation[
                            0, receiver, sender
                        ]
                    ),
                    0.1 * (sender + 1),
                )

    def test_previous_reports_create_one_step_summary(self) -> None:
        runner = self._runner()
        neighbor_idx, mask = self._graph()
        runner._vita_eval_online_report_available.fill(False)
        runner._vita_eval_online_report_score.fill(0.0)
        runner._vita_eval_online_report_available[0, 2, 0] = True
        runner._vita_eval_online_report_available[0, 3, 0] = True
        runner._vita_eval_online_report_score[0, 2, 0] = 0.2
        runner._vita_eval_online_report_score[0, 3, 0] = 0.8
        context = runner._vita_prepare_online_eval_context(
            neighbor_idx,
            mask,
            mask,
            np.zeros((1, 4), dtype=bool),
            np.zeros((1, 4, 3, 128), dtype=np.float32),
            np.zeros_like(mask),
            np.zeros((1, 4, 3, 128), dtype=np.float32),
        )
        source_zero_slot = int(np.flatnonzero(neighbor_idx[0, 1] == 0)[0])
        self.assertAlmostEqual(
            float(context["online_summary_evidence"][0, 1, source_zero_slot, 0]),
            0.5,
            places=2,
        )
        self.assertAlmostEqual(
            float(context["online_summary_confidence"][0, 1, source_zero_slot, 0]),
            2.0 / 3.0,
        )

    def test_episode_reset_clears_only_finished_rows(self) -> None:
        runner = self._runner()
        runner._vita_init_online_eval_state(2)
        runner._vita_eval_online_predictor_hidden.fill(1.0)
        runner._vita_eval_online_predictor_last.fill(1.0)
        runner._vita_eval_online_predictor_available.fill(1.0)
        runner._vita_eval_online_report_score.fill(1.0)
        runner._vita_eval_online_report_available.fill(True)
        runner._vita_reset_online_eval_state(np.asarray([True, False]))
        self.assertEqual(
            float(runner._vita_eval_online_predictor_hidden[0].sum()), 0.0
        )
        self.assertGreater(
            float(runner._vita_eval_online_predictor_hidden[1].sum()), 0.0
        )
        self.assertFalse(runner._vita_eval_online_report_available[0].any())
        self.assertTrue(runner._vita_eval_online_report_available[1].all())


if __name__ == "__main__":
    unittest.main()
