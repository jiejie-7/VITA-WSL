from __future__ import annotations

import unittest

import numpy as np
import torch

from src.vita.components.clean_message_predictor import (
    CleanMessagePredictor,
    CleanMessagePredictorConfig,
)
from tools.diagnose_delayed_quantized_summary_attribution import (
    aggregate_delayed_summary,
    delayed_local_reports,
    dequantize_summary_score,
    quantize_summary_score,
)
from tools.diagnose_common_differential_attribution import (
    broadcast_consistency,
    common_differential_scores,
    oracle_metrics,
)
from tools.diagnose_temporal_self_quarantine_attribution import (
    temporal_factor_scores,
)
from tools.diagnose_self_quarantine_attribution import adaptive_predict
from tools.stage4_anomaly_evidence_data import (
    DenseCleanBatch,
    SharedAttackConfig,
)


def _clean_batch(
    *,
    batch: int = 2,
    time: int = 10,
    agents: int = 4,
    dim: int = 8,
) -> DenseCleanBatch:
    rng = np.random.RandomState(701)
    sender_message = rng.normal(
        size=(batch, time, agents, 1, dim)
    ).astype(np.float32)
    message = np.broadcast_to(
        sender_message, (batch, time, agents, agents, dim)
    ).copy()
    context = rng.normal(
        size=(batch, time, agents, dim)
    ).astype(np.float32)
    valid = np.ones((batch, time, agents, agents), dtype=bool)
    diagonal = np.arange(agents)
    valid[:, :, diagonal, diagonal] = False
    message *= valid[..., None]
    return DenseCleanBatch(
        clean_message=message,
        receiver_context=context,
        valid_edge_mask=valid,
        episode_length=np.full(batch, time, dtype=np.int32),
        episode_token=tuple(f"701:{index}" for index in range(batch)),
    )


class CommonDifferentialAttributionTests(unittest.TestCase):
    def test_broadcast_consistency_is_exact_for_sender_messages(self) -> None:
        result = broadcast_consistency(_clean_batch())
        self.assertEqual(result["max"], 0.0)

    def test_common_and_differential_scores_have_expected_shapes(self) -> None:
        residual = np.zeros((2, 4, 3, 3, 8), dtype=np.float32)
        mask = np.ones(residual.shape[:-1], dtype=bool)
        residual[:, :, 0] = 0.2
        residual[:, :, 1, 0] = 0.4
        scores = common_differential_scores(residual, mask)
        self.assertEqual(scores["common_score"].shape, (2, 4, 3))
        self.assertEqual(scores["differential_score"].shape, mask.shape)
        self.assertGreater(
            float(scores["common_score"][:, :, 0].mean()), 0.0
        )
        self.assertGreater(
            float(scores["differential_score"][:, :, 1, 0].mean()), 0.0
        )

    def test_degree_one_does_not_create_spatial_node_evidence(self) -> None:
        residual = np.zeros((1, 2, 2, 2, 8), dtype=np.float32)
        mask = np.zeros(residual.shape[:-1], dtype=bool)
        residual[:, :, 0, 1] = 0.2
        mask[:, :, 0, 1] = True
        scores = common_differential_scores(residual, mask)
        self.assertTrue(
            np.equal(scores["common_score"][:, :, 0], 0.0).all()
        )
        self.assertTrue(
            np.equal(scores["spatial_confidence"][:, :, 0], 0.0).all()
        )
        self.assertTrue(
            np.allclose(
                scores["differential_score"][:, :, 0, 1],
                scores["residual_score"][:, :, 0, 1],
            )
        )

    def test_oracle_common_differential_separates_sources(self) -> None:
        metrics = oracle_metrics(
            _clean_batch(batch=24, time=20),
            condition=SharedAttackConfig(
                protocol="shared_operator_v2",
                node_rate=0.3,
                link_rate=0.1,
                drop_rate=0.1,
                epsilon=0.2,
                node_onset_min_fraction=0.2,
                node_onset_max_fraction=0.6,
            ),
            protocol_seed=14001,
        )
        self.assertGreater(metrics["node_auroc"], 0.95)
        self.assertGreater(metrics["clean_node_link_auroc"], 0.95)
        self.assertGreater(metrics["single_source_auroc"], 0.95)

    def test_history_update_mask_quarantines_predictor_state(self) -> None:
        torch.manual_seed(14003)
        predictor = CleanMessagePredictor(
            CleanMessagePredictorConfig(
                message_dim=8,
                message_hidden_dim=12,
                receiver_context_dim=8,
                context_hidden_dim=6,
                hidden_dim=10,
            )
        )
        message = torch.randn(1, 4, 3, 3, 8)
        context = torch.randn(1, 4, 3, 8)
        valid = torch.ones(1, 4, 3, 3)
        diagonal = torch.arange(3)
        valid[:, :, diagonal, diagonal] = 0.0
        message = message * valid.unsqueeze(-1)
        update = valid.clone()
        update[:, 2, 0, 1] = 0.0
        output = predictor(
            message,
            context,
            valid,
            torch.zeros_like(valid),
            history_update_mask=update,
        )
        self.assertTrue(
            torch.equal(
                output["hidden_states"][:, 2, 0, 1],
                output["hidden_states"][:, 1, 0, 1],
            )
        )
        self.assertTrue(
            torch.equal(
                output["prediction_available_mask"][:, 2, 0, 1],
                torch.ones_like(
                    output["prediction_available_mask"][:, 2, 0, 1]
                ),
            )
        )

    def test_adaptive_predict_freezes_large_residual_updates(self) -> None:
        torch.manual_seed(14005)
        predictor = CleanMessagePredictor(
            CleanMessagePredictorConfig(
                message_dim=8,
                message_hidden_dim=12,
                receiver_context_dim=8,
                context_hidden_dim=6,
                hidden_dim=10,
            )
        )
        message = torch.randn(1, 4, 3, 3, 8)
        context = torch.randn(1, 4, 3, 8)
        valid = torch.ones(1, 4, 3, 3)
        diagonal = torch.arange(3)
        valid[:, :, diagonal, diagonal] = 0.0
        message = message * valid.unsqueeze(-1)
        output = adaptive_predict(
            predictor,
            message,
            context,
            valid,
            torch.zeros_like(valid),
            residual_threshold=0.0,
        )
        self.assertTrue(
            torch.equal(
                output["hidden_states"][:, 2],
                output["hidden_states"][:, 1],
            )
        )
        self.assertTrue(
            torch.equal(
                output["history_update_mask"][:, 1:],
                torch.zeros_like(output["history_update_mask"][:, 1:]),
            )
        )

    def test_temporal_factor_scores_are_finite_and_label_free(self) -> None:
        residual = np.zeros((1, 4, 1, 3), dtype=np.float32)
        residual[:, 1:, :, :] = 1.0
        evidence = np.ones_like(residual, dtype=bool)
        drop = np.zeros_like(evidence)
        scores = temporal_factor_scores(
            residual,
            evidence,
            drop,
            residual_threshold=0.5,
            false_positive_rate=0.01,
        )
        self.assertEqual(scores["common_score"].shape, (1, 4, 1))
        self.assertEqual(scores["differential_score"].shape, residual.shape)
        self.assertTrue(np.isfinite(scores["common_score"]).all())
        self.assertTrue(np.isfinite(scores["differential_score"]).all())
        self.assertGreater(
            float(scores["common_score"][0, -1, 0]),
            float(scores["common_score"][0, 0, 0]),
        )

    def test_temporal_factor_scores_reject_shape_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            temporal_factor_scores(
                np.zeros((1, 2, 1, 1), dtype=np.float32),
                np.ones((1, 2, 1, 2), dtype=bool),
                np.zeros((1, 2, 1, 1), dtype=bool),
                residual_threshold=0.5,
                false_positive_rate=0.01,
            )

    def test_summary_quantization_is_uint8_and_bounded(self) -> None:
        score = np.asarray([-1.0, 0.0, 0.5, 1.0, 2.0], dtype=np.float32)
        quantized = quantize_summary_score(score)
        self.assertEqual(quantized.dtype, np.uint8)
        restored = dequantize_summary_score(quantized)
        self.assertTrue((restored >= 0.0).all())
        self.assertTrue((restored <= 1.0).all())
        self.assertAlmostEqual(float(restored[2]), 128.0 / 255.0)

    def test_local_reports_are_delayed_exactly_one_step(self) -> None:
        score = np.arange(12, dtype=np.float32).reshape(1, 3, 2, 2)
        available = np.ones_like(score, dtype=bool)
        delayed, delayed_available = delayed_local_reports(score, available)
        np.testing.assert_array_equal(delayed[:, 0], 0.0)
        np.testing.assert_array_equal(delayed[:, 1:], score[:, :-1])
        self.assertFalse(delayed_available[:, 0].any())
        self.assertTrue(delayed_available[:, 1:].all())

    def test_summary_drop_removes_report_and_self_reports_are_excluded(self) -> None:
        score = np.zeros((1, 2, 3, 3), dtype=np.float32)
        available = np.zeros_like(score, dtype=bool)
        score[0, 1, 0, 1] = 1.0
        available[0, 1, 0, 1] = True
        valid = np.ones((1, 2, 3, 3), dtype=bool)
        diagonal = np.arange(3)
        valid[:, :, diagonal, diagonal] = False
        node = np.zeros((1, 2, 3), dtype=bool)
        link = np.zeros_like(valid)
        drop = np.zeros_like(valid)
        drop[0, 1, 1, 2] = True
        result = aggregate_delayed_summary(
            score,
            available,
            valid,
            node,
            link,
            drop,
            ("episode",),
            protocol_seed=17,
            epsilon=0.2,
        )
        self.assertEqual(
            int(result["report_count"][0, 1, 0, 2]), 0
        )
        drop[0, 1, 1, 2] = False
        result = aggregate_delayed_summary(
            score,
            available,
            valid,
            node,
            link,
            drop,
            ("episode",),
            protocol_seed=17,
            epsilon=0.2,
        )
        self.assertEqual(
            int(result["report_count"][0, 1, 0, 2]), 1
        )
        self.assertEqual(
            int(result["report_count"][0, 1, 0, 1]), 0
        )

    def test_shuffled_summary_changes_sender_mapping_only(self) -> None:
        score = np.zeros((1, 2, 3, 3), dtype=np.float32)
        available = np.ones_like(score, dtype=bool)
        valid = np.ones((1, 2, 3, 3), dtype=bool)
        diagonal = np.arange(3)
        valid[:, :, diagonal, diagonal] = False
        node = np.zeros((1, 2, 3), dtype=bool)
        edge = np.zeros_like(valid)
        clean = aggregate_delayed_summary(
            score,
            available,
            valid,
            node,
            edge,
            edge,
            ("episode",),
            protocol_seed=19,
            epsilon=0.2,
        )
        shuffled = aggregate_delayed_summary(
            score,
            available,
            valid,
            node,
            edge,
            edge,
            ("episode",),
            protocol_seed=19,
            epsilon=0.2,
            shuffle_sender_ids=True,
        )
        np.testing.assert_array_equal(
            shuffled["report_count"],
            np.roll(clean["report_count"], 1, axis=2),
        )

    def test_adaptive_step_freezes_anomalous_history(self) -> None:
        torch.manual_seed(211)
        predictor = CleanMessagePredictor(
            CleanMessagePredictorConfig(
                message_dim=8,
                message_hidden_dim=12,
                receiver_context_dim=8,
                context_hidden_dim=6,
                hidden_dim=10,
            )
        )
        batch, sender = 2, 3
        hidden = torch.zeros(batch, sender, 10)
        last = torch.zeros(batch, sender, 8)
        available = torch.ones(batch, sender, 1)
        message = torch.full((batch, sender, 8), 10.0)
        result = predictor.adaptive_step(
            message,
            torch.zeros(batch, 8),
            torch.ones(batch, sender, 1),
            hidden,
            last,
            available,
            residual_threshold=0.01,
        )
        self.assertTrue(
            torch.equal(
                result["final_hidden_state"],
                hidden,
            )
        )
        self.assertTrue(
            torch.equal(
                result["final_last_message"],
                last,
            )
        )
        self.assertTrue(
            bool((result["anomaly_evidence"] == 1.0).all())
        )


if __name__ == "__main__":
    unittest.main()
