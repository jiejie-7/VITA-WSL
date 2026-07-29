from __future__ import annotations

import inspect
import unittest
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from tools.train_anomaly_evidence_detector import (
    CONDITIONS,
    DEFAULT_STUDENT,
    METHODS,
    DetectorTrainingBatch,
    _detector_loss,
    _forward_detector_logits,
    _load_frozen_student,
    _module_state_sha256,
    fit_validation_temperature,
)


class Stage4DetectorPipelineTests(unittest.TestCase):
    def test_optimization_batch_discards_all_source_and_clean_fields(self) -> None:
        names = {field.name for field in fields(DetectorTrainingBatch)}
        self.assertEqual(
            names,
            {
                "received_message",
                "receiver_context",
                "valid_edge_mask",
                "drop_mask",
                "anomaly_label",
            },
        )
        for forbidden in (
            "clean_message",
            "attack_residual",
            "node_attack_mask",
            "link_attack_mask",
            "teacher_posterior",
            "sender_index",
            "receiver_index",
        ):
            self.assertNotIn(forbidden, names)

    def test_detector_loss_and_forward_have_no_source_arguments(self) -> None:
        for function in (_detector_loss, _forward_detector_logits):
            parameters = set(inspect.signature(function).parameters)
            for forbidden in (
                "clean_message",
                "node_attack_mask",
                "link_attack_mask",
                "teacher_posterior",
            ):
                self.assertNotIn(forbidden, parameters)

    def test_temperature_rejects_non_validation_data(self) -> None:
        with self.assertRaisesRegex(ValueError, "validation"):
            fit_validation_temperature(
                np.asarray([0.0, 1.0], dtype=np.float32),
                np.asarray([0.0, 1.0], dtype=np.float32),
                split_name="test",
            )

    def test_temperature_fit_is_reproducible(self) -> None:
        logits = np.linspace(-2.0, 2.0, 32, dtype=np.float32)
        targets = (logits > 0.2).astype(np.float32)
        first = fit_validation_temperature(
            logits, targets, split_name="validation"
        )
        second = fit_validation_temperature(
            logits, targets, split_name="validation"
        )
        self.assertAlmostEqual(first, second, places=7)
        self.assertGreaterEqual(first, 0.05)
        self.assertLessEqual(first, 20.0)

    def test_exactly_six_required_pipeline_controls_are_declared(self) -> None:
        self.assertEqual(
            METHODS,
            (
                "oracle_c",
                "constant_prior",
                "norm_probe",
                "frame_mlp",
                "temporal_hard",
                "temporal_soft",
            ),
        )

    def test_all_content_conditions_keep_node_and_link_operator_shared(self) -> None:
        for name, condition in CONDITIONS.items():
            self.assertIn(
                condition.operator,
                {
                    "norm_bounded_random",
                    "sparse_norm_bounded_random",
                },
                name,
            )

    def test_stage3_student_is_loaded_frozen_and_state_is_unchanged(self) -> None:
        checkpoint = Path(DEFAULT_STUDENT)
        if not checkpoint.is_file():
            self.skipTest("Stage 3 formal checkpoint is unavailable")
        student, _payload = _load_frozen_student(
            checkpoint, device=torch.device("cpu")
        )
        before = _module_state_sha256(student)
        self.assertFalse(
            any(parameter.requires_grad for parameter in student.parameters())
        )
        evidence = torch.rand(2, 4, 3, 2)
        valid = torch.ones_like(evidence)
        drop = torch.zeros_like(evidence)
        with torch.no_grad():
            output = student(evidence, valid, drop)
        after = _module_state_sha256(student)
        self.assertEqual(before, after)
        self.assertTrue(
            torch.isfinite(output["joint_posterior"]).all()
        )


if __name__ == "__main__":
    unittest.main()
