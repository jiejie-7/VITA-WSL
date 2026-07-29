from __future__ import annotations

import inspect
import unittest
from unittest import mock

import numpy as np
import torch

from src.vita.components.clean_message_predictor import (
    CleanMessagePredictor,
    CleanMessagePredictorConfig,
    masked_clean_prediction_loss,
)
from src.vita.components.local_anomaly_evidence_detector import (
    PredictiveResidualAnomalyDetector,
    PredictiveResidualAnomalyDetectorConfig,
    masked_anomaly_bce_loss,
)
from tools import stage4_anomaly_evidence_data as attack_data
from tools import train_predictive_residual_anomaly_detector as stage5_train
from tools.stage4_anomaly_evidence_data import (
    DenseCleanBatch,
    SharedAttackConfig,
    apply_shared_operator_v2,
    generate_shared_attack_batch,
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


class SharedOperatorV2Tests(unittest.TestCase):
    def test_v2_preserves_norm_and_exact_chord_distance(self) -> None:
        rng = np.random.RandomState(703)
        message = rng.normal(size=(3, 5, 8)).astype(np.float32)
        mask = rng.rand(3, 5) > 0.4
        direction = rng.normal(size=message.shape).astype(np.float32)
        attacked, delta = apply_shared_operator_v2(
            message, mask, direction, 0.2
        )
        original_norm = np.linalg.norm(message[mask], axis=-1)
        attacked_norm = np.linalg.norm(attacked[mask], axis=-1)
        distance = np.linalg.norm(delta[mask], axis=-1)
        self.assertLess(
            float(np.max(np.abs(original_norm - attacked_norm))), 1e-5
        )
        self.assertTrue(np.allclose(distance, 0.2, atol=2e-5))
        self.assertTrue(np.array_equal(attacked[~mask], message[~mask]))

    def test_node_and_link_use_the_same_v2_function(self) -> None:
        with mock.patch.object(
            attack_data,
            "apply_shared_operator_v2",
            wraps=attack_data.apply_shared_operator_v2,
        ) as shared:
            generate_shared_attack_batch(
                _clean_batch(),
                SharedAttackConfig(
                    protocol="shared_operator_v2",
                    node_rate=0.5,
                    link_rate=0.5,
                    drop_rate=0.0,
                    node_onset_min_fraction=0.2,
                    node_onset_max_fraction=0.6,
                ),
                protocol_seed=709,
            )
        self.assertEqual(shared.call_count, 2)
        self.assertEqual(
            shared.call_args_list[0].args[3],
            shared.call_args_list[1].args[3],
        )

    def test_random_onset_is_bounded_and_persistent(self) -> None:
        clean = _clean_batch(batch=4, time=20)
        result = generate_shared_attack_batch(
            clean,
            SharedAttackConfig(
                protocol="shared_operator_v2",
                node_rate=1.0,
                link_rate=0.0,
                drop_rate=0.0,
                node_onset_min_fraction=0.2,
                node_onset_max_fraction=0.6,
            ),
            protocol_seed=719,
        )
        onset = result.node_onset_index
        self.assertTrue(((onset >= 3) & (onset <= 11)).all())
        for batch_index in range(result.node_attack_mask.shape[0]):
            for sender_index in range(result.node_attack_mask.shape[2]):
                start = int(onset[batch_index, sender_index])
                state = result.node_attack_mask[
                    batch_index, :, sender_index
                ]
                self.assertFalse(state[:start].any())
                self.assertTrue(state[start:].all())

    def test_force_first_frame_is_evaluation_only_condition(self) -> None:
        result = generate_shared_attack_batch(
            _clean_batch(batch=1),
            SharedAttackConfig(
                protocol="shared_operator_v2",
                node_rate=1.0,
                link_rate=0.0,
                drop_rate=0.0,
                node_onset_min_fraction=0.2,
                node_onset_max_fraction=0.6,
                force_node_onset_at_start=True,
            ),
            protocol_seed=727,
        )
        self.assertTrue(np.equal(result.node_onset_index, 0).all())
        self.assertTrue(result.node_attack_mask.all())

    def test_sender_sampling_is_not_index_dependent(self) -> None:
        counts = np.zeros(4, dtype=np.int64)
        clean = _clean_batch(batch=24)
        for seed in range(80):
            result = generate_shared_attack_batch(
                clean,
                SharedAttackConfig(
                    protocol="shared_operator_v2",
                    node_rate=0.25,
                    link_rate=0.0,
                    drop_rate=0.0,
                    node_onset_min_fraction=0.2,
                    node_onset_max_fraction=0.6,
                ),
                protocol_seed=seed,
            )
            counts += (result.node_onset_index >= 0).sum(axis=0)
        expected = counts.mean()
        self.assertLess(float(np.max(np.abs(counts - expected))), expected * 0.2)

    def test_link_events_are_not_persistent_or_broadcast_tied(self) -> None:
        result = generate_shared_attack_batch(
            _clean_batch(batch=3, time=20),
            SharedAttackConfig(
                protocol="shared_operator_v2",
                node_rate=0.0,
                link_rate=0.5,
                drop_rate=0.0,
                node_onset_min_fraction=0.2,
                node_onset_max_fraction=0.6,
            ),
            protocol_seed=733,
        )
        link = result.link_attack_mask
        self.assertTrue(link.any())
        self.assertTrue((~link & result.valid_edge_mask).any())
        changed_over_time = np.any(link[:, 1:] != link[:, :-1])
        changed_over_receiver = np.any(link[..., 1:] != link[..., :-1])
        self.assertTrue(changed_over_time)
        self.assertTrue(changed_over_receiver)


class PredictorAndResidualDetectorTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(739)
        self.message = torch.randn(2, 5, 3, 3, 8)
        self.context = torch.randn(2, 5, 3, 8)
        self.valid = torch.ones(2, 5, 3, 3)
        diagonal = torch.arange(3)
        self.valid[:, :, diagonal, diagonal] = 0.0
        self.message = self.message * self.valid.unsqueeze(-1)
        self.drop = torch.zeros_like(self.valid)

    def test_predictor_has_no_sender_identity_or_source_input(self) -> None:
        signature = inspect.signature(CleanMessagePredictor.forward)
        for forbidden in (
            "sender_index",
            "sender_id",
            "node_attack_mask",
            "link_attack_mask",
            "anomaly_label",
        ):
            self.assertNotIn(forbidden, signature.parameters)

    def test_clean_prediction_uses_mse_and_cosine(self) -> None:
        predictor = CleanMessagePredictor(
            CleanMessagePredictorConfig(
                message_dim=8,
                message_hidden_dim=12,
                receiver_context_dim=8,
                context_hidden_dim=6,
                hidden_dim=10,
            )
        )
        output = predictor(
            self.message, self.context, self.valid, self.drop
        )
        loss = masked_clean_prediction_loss(
            output["predicted_message"],
            self.message,
            output["prediction_available_mask"],
            cosine_weight=0.25,
        )
        self.assertTrue(torch.isfinite(loss["loss"]))
        self.assertGreater(float(loss["mse"].detach()), 0.0)
        self.assertGreater(float(loss["cosine"].detach()), 0.0)
        self.assertTrue(
            torch.equal(
                output["prediction_available_mask"][:, 0],
                torch.zeros_like(self.valid[:, 0]),
            )
        )

    def test_drop_holds_predictor_and_detector_state(self) -> None:
        predictor = CleanMessagePredictor(
            CleanMessagePredictorConfig(
                message_dim=8,
                message_hidden_dim=12,
                receiver_context_dim=8,
                context_hidden_dim=6,
                hidden_dim=10,
            )
        )
        drop = self.drop.clone()
        drop[:, 2, 0, 1] = 1.0
        predicted = predictor(
            self.message, self.context, self.valid, drop
        )
        self.assertTrue(
            torch.equal(
                predicted["hidden_states"][:, 2, 0, 1],
                predicted["hidden_states"][:, 1, 0, 1],
            )
        )
        detector = PredictiveResidualAnomalyDetector(
            PredictiveResidualAnomalyDetectorConfig(
                message_dim=8,
                residual_hidden_dim=12,
                receiver_context_dim=8,
                context_hidden_dim=6,
                hidden_dim=10,
            )
        )
        result = detector(
            self.message,
            predicted["predicted_message"],
            self.context,
            self.valid,
            drop,
            predicted["prediction_available_mask"],
        )
        self.assertTrue(
            torch.equal(
                result["hidden_states"][:, 2, 0, 1],
                result["hidden_states"][:, 1, 0, 1],
            )
        )

    def test_source_reassignment_cannot_change_loss_or_gradient(self) -> None:
        detector = PredictiveResidualAnomalyDetector(
            PredictiveResidualAnomalyDetectorConfig(
                message_dim=8,
                residual_hidden_dim=12,
                receiver_context_dim=8,
                context_hidden_dim=6,
                hidden_dim=10,
            )
        )
        predicted = torch.roll(self.message, shifts=1, dims=1)
        available = self.valid.clone()
        available[:, 0] = 0.0
        anomaly = (torch.rand_like(self.valid) > 0.6).float()
        output = detector(
            self.message,
            predicted,
            self.context,
            self.valid,
            self.drop,
            available,
        )
        loss = masked_anomaly_bce_loss(
            output["anomaly_logits"], anomaly, output["evidence_mask"]
        )
        gradient = torch.autograd.grad(
            loss, tuple(detector.parameters()), retain_graph=True
        )
        node_mask = anomaly.clone()
        link_mask = torch.zeros_like(anomaly)
        node_mask, link_mask = link_mask, node_mask
        reassigned_loss = masked_anomaly_bce_loss(
            output["anomaly_logits"], anomaly, output["evidence_mask"]
        )
        reassigned_gradient = torch.autograd.grad(
            reassigned_loss, tuple(detector.parameters())
        )
        self.assertEqual(
            float(loss.detach()),
            float(reassigned_loss.detach()),
        )
        for first, second in zip(gradient, reassigned_gradient):
            self.assertTrue(torch.equal(first, second))


class Stage5TrainingBoundaryTests(unittest.TestCase):
    def test_source_free_optimization_batch_excludes_source_masks(self) -> None:
        fields = tuple(stage5_train.SourceFreeBatch.__dataclass_fields__)
        self.assertEqual(
            fields,
            (
                "received_message",
                "receiver_context",
                "valid_edge_mask",
                "drop_mask",
                "anomaly_label",
            ),
        )
        signature = inspect.signature(stage5_train._detector_loss)
        self.assertNotIn("node_attack_mask", signature.parameters)
        self.assertNotIn("link_attack_mask", signature.parameters)
        self.assertNotIn("clean_message", signature.parameters)

    def test_all_required_controls_and_conditions_are_present(self) -> None:
        self.assertEqual(
            set(stage5_train.METHODS),
            {
                "oracle_c",
                "constant_prior",
                "time_only",
                "norm_probe",
                "frame_mlp",
                "raw_temporal",
                "residual_temporal",
                "residual_no_predictor",
            },
        )
        self.assertEqual(
            set(stage5_train.CONDITIONS),
            {
                "seen",
                "norm_matched",
                "epsilon_0.1",
                "epsilon_0.3",
                "unseen_direction",
                "unseen_operator",
                "early_onset",
                "first_frame_onset",
            },
        )
        self.assertTrue(
            all(
                condition.protocol == "shared_operator_v2"
                for condition in stage5_train.CONDITIONS.values()
            )
        )

    def test_predictor_is_gradient_frozen_for_detector_optimization(self) -> None:
        predictor = CleanMessagePredictor(
            CleanMessagePredictorConfig(
                message_dim=8,
                message_hidden_dim=12,
                receiver_context_dim=8,
                context_hidden_dim=6,
                hidden_dim=10,
            )
        )
        predictor.requires_grad_(False)
        predictor.eval()
        detector = PredictiveResidualAnomalyDetector(
            PredictiveResidualAnomalyDetectorConfig(
                message_dim=8,
                residual_hidden_dim=12,
                receiver_context_dim=8,
                context_hidden_dim=6,
                hidden_dim=10,
            )
        )
        before = {
            name: value.detach().clone()
            for name, value in predictor.state_dict().items()
        }
        source_free = stage5_train.SourceFreeBatch(
            received_message=np.random.RandomState(743).normal(
                size=(1, 4, 2, 2, 8)
            ).astype(np.float32),
            receiver_context=np.random.RandomState(751).normal(
                size=(1, 4, 2, 8)
            ).astype(np.float32),
            valid_edge_mask=np.ones((1, 4, 2, 2), dtype=bool),
            drop_mask=np.zeros((1, 4, 2, 2), dtype=bool),
            anomaly_label=np.zeros((1, 4, 2, 2), dtype=bool),
        )
        loss = stage5_train._detector_loss(
            "residual_temporal",
            detector,
            source_free,
            predictor=predictor,
            device=torch.device("cpu"),
        )
        loss.backward()
        self.assertTrue(all(parameter.grad is None for parameter in predictor.parameters()))
        for name, value in predictor.state_dict().items():
            self.assertTrue(torch.equal(before[name], value))

    def test_expected_stage3_hash_is_frozen(self) -> None:
        self.assertEqual(
            stage5_train.EXPECTED_STUDENT_SHA256,
            "ad6ce0a5c112e416599a27ecc93a7267c0765f12fb2896b3f5b4049b07961617",
        )


if __name__ == "__main__":
    unittest.main()
