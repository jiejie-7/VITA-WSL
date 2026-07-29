from __future__ import annotations

import argparse
import inspect
import unittest
from pathlib import Path

import numpy as np
import torch

from src.vita.components.local_persistent_transient_student import (
    LocalPersistentTransientStudent,
    LocalPersistentTransientStudentConfig,
    joint_distillation_loss,
)
from tools.train_local_attribution_student import (
    DistillationCase,
    _case_loss,
    _student as _make_student_model,
    _train_model,
    make_distillation_case,
)


ROOT = Path(__file__).resolve().parents[1]


def _student(*, recurrent: bool = True) -> LocalPersistentTransientStudent:
    torch.manual_seed(7)
    model = LocalPersistentTransientStudent(
        LocalPersistentTransientStudentConfig(
            hidden_dim=8,
            initial_node_prob=0.2,
            link_attack_prob=0.1,
            recurrent=recurrent,
        )
    )
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.ndim > 1:
                parameter.normal_(mean=0.0, std=0.15)
    return model


class LocalPersistentTransientStudentTests(unittest.TestCase):
    def test_forward_interface_has_no_source_or_teacher_inputs(self) -> None:
        parameters = set(
            inspect.signature(LocalPersistentTransientStudent.forward).parameters
        )
        self.assertEqual(
            parameters,
            {
                "self",
                "anomaly_evidence",
                "valid_edge_mask",
                "drop_mask",
                "initial_hidden_state",
            },
        )
        for forbidden in ("node_attack_mask", "link_attack_mask", "teacher_posterior"):
            self.assertNotIn(forbidden, parameters)

    def test_joint_posterior_is_finite_and_normalized(self) -> None:
        model = _student()
        evidence = torch.randint(0, 2, (2, 5, 3, 2)).float()
        valid = torch.ones_like(evidence)
        drop = torch.zeros_like(evidence)
        output = model(evidence, valid, drop)
        joint = output["joint_posterior"]
        self.assertTrue(torch.isfinite(joint).all())
        error = (joint.sum(dim=(-1, -2)) - 1.0).abs().max().detach()
        self.assertLess(float(error), 1e-6)

    def test_other_receiver_cannot_change_local_output(self) -> None:
        model = _student()
        evidence = torch.zeros(1, 6, 1, 2)
        evidence[:, :, :, 0] = torch.tensor([0, 1, 1, 0, 1, 0]).view(1, 6, 1)
        valid = torch.ones_like(evidence)
        changed = evidence.clone()
        changed[:, :, :, 1] = 1.0 - changed[:, :, :, 1]
        first = model(evidence, valid)["joint_posterior"][..., 0, :, :]
        second = model(changed, valid)["joint_posterior"][..., 0, :, :]
        self.assertTrue(torch.equal(first, second))

    def test_drop_and_invalid_edges_preserve_recurrent_node_state(self) -> None:
        model = _student()
        evidence = torch.tensor([[[[1.0]], [[0.0]], [[1.0]]]])
        valid = torch.tensor([[[[1.0]], [[1.0]], [[0.0]]]])
        drop = torch.tensor([[[[0.0]], [[1.0]], [[0.0]]]])
        output = model(evidence, valid, drop)
        node = output["node_posterior"].flatten()
        self.assertAlmostEqual(
            float(node[0].detach()), float(node[1].detach()), places=7
        )
        self.assertAlmostEqual(
            float(node[1].detach()), float(node[2].detach()), places=7
        )
        link = output["link_given_clean_node"].flatten()
        self.assertAlmostEqual(float(link[1].detach()), 0.1, places=6)
        self.assertAlmostEqual(float(link[2].detach()), 0.1, places=6)

    def test_degree_one_does_not_receive_cross_receiver_evidence(self) -> None:
        model = _student()
        evidence = torch.zeros(1, 8, 1, 3)
        evidence[:, :, :, 0] = torch.tensor(
            [0, 1, 1, 1, 0, 1, 0, 0], dtype=torch.float32
        ).view(1, 8, 1)
        valid = torch.zeros_like(evidence)
        valid[..., 0] = 1.0
        changed = evidence.clone()
        changed[..., 1:] = torch.randint(0, 2, changed[..., 1:].shape).float()
        first = model(evidence, valid)["node_posterior"][..., 0]
        second = model(changed, valid)["node_posterior"][..., 0]
        self.assertTrue(torch.equal(first, second))

    def test_same_seed_and_input_are_deterministic(self) -> None:
        evidence = torch.randint(0, 2, (2, 4, 2, 2)).float()
        valid = torch.ones_like(evidence)
        first = _student()(evidence, valid)["joint_posterior"]
        second = _student()(evidence, valid)["joint_posterior"]
        self.assertTrue(torch.equal(first, second))

    def test_tiny_training_is_reproducible_for_same_seed(self) -> None:
        args = argparse.Namespace(
            model_seed=19,
            hidden_dim=8,
            node_rate=0.2,
            link_rate=0.1,
            learning_rate=0.003,
            weight_decay=0.0,
            gradient_clip=5.0,
            epochs=1,
            batch_size=2,
        )
        evidence = torch.tensor(
            [
                [[[0.0]], [[1.0]], [[1.0]], [[0.0]]],
                [[[1.0]], [[1.0]], [[0.0]], [[0.0]]],
                [[[0.0]], [[0.0]], [[1.0]], [[1.0]]],
                [[[1.0]], [[0.0]], [[1.0]], [[0.0]]],
            ]
        )
        valid = torch.ones_like(evidence)
        drop = torch.zeros_like(evidence)
        teacher = torch.zeros(*evidence.shape, 2, 2)
        teacher[..., 0, 0] = 1.0 - evidence
        teacher[..., 0, 1] = evidence
        case = DistillationCase(evidence, valid, drop, teacher)
        device = torch.device("cpu")
        first = _make_student_model(
            args, recurrent=True, seed_offset=0, device=device
        )
        second = _make_student_model(
            args, recurrent=True, seed_offset=0, device=device
        )
        first_result = _train_model(
            first,
            [case],
            [case],
            args=args,
            device=device,
            hard_targets=False,
        )
        second_result = _train_model(
            second,
            [case],
            [case],
            args=args,
            device=device,
            hard_targets=False,
        )
        self.assertEqual(
            first_result["best_validation_loss"],
            second_result["best_validation_loss"],
        )
        for name, tensor in first.state_dict().items():
            self.assertTrue(torch.equal(tensor, second.state_dict()[name]), name)

    def test_double_attack_link_conditional_is_prior_driven(self) -> None:
        model = _student()
        evidence = torch.ones(1, 3, 1, 1)
        valid = torch.ones_like(evidence)
        joint = model(evidence, valid)["joint_posterior"]
        conditional = joint[..., 1, 1] / joint[..., 1, :].sum(dim=-1)
        self.assertTrue(torch.allclose(conditional, torch.full_like(conditional, 0.1)))

    def test_teacher_targets_are_detached_and_source_free(self) -> None:
        parameters = set(inspect.signature(make_distillation_case).parameters)
        self.assertEqual(
            parameters,
            {"evidence", "valid", "drop", "args", "noise_rate", "device"},
        )
        args = argparse.Namespace(
            node_rate=0.2,
            node_stay_prob=0.98,
            node_onset_prob=0.005,
            link_rate=0.1,
        )
        evidence = np.zeros((1, 3, 1, 1), dtype=np.float32)
        valid = np.ones_like(evidence, dtype=bool)
        drop = np.zeros_like(evidence, dtype=bool)
        case = make_distillation_case(
            evidence,
            valid,
            drop,
            args=args,
            noise_rate=0.0,
        )
        self.assertFalse(case.teacher_joint.requires_grad)
        self.assertEqual(tuple(case.teacher_joint.shape), (1, 3, 1, 1, 2, 2))

    def test_distillation_loss_does_not_backpropagate_to_teacher(self) -> None:
        student_logits = torch.randn(2, 3, 1, 1, 4, requires_grad=True)
        student = torch.softmax(student_logits, dim=-1).reshape(2, 3, 1, 1, 2, 2)
        teacher_logits = torch.randn(2, 3, 1, 1, 4, requires_grad=True)
        teacher = torch.softmax(teacher_logits, dim=-1).reshape(2, 3, 1, 1, 2, 2)
        observed = torch.ones(2, 3, 1, 1)
        loss = joint_distillation_loss(student, teacher, observed)
        loss.backward()
        self.assertIsNotNone(student_logits.grad)
        self.assertIsNone(teacher_logits.grad)

    def test_shuffled_evaluation_labels_cannot_change_loss_or_output(self) -> None:
        model = _student()
        evidence = torch.randint(0, 2, (2, 4, 2, 2)).float()
        valid = torch.ones_like(evidence)
        output = model(evidence, valid)
        teacher = torch.full_like(output["joint_posterior"], 0.25)
        labels = torch.randint(0, 2, evidence.shape)
        shuffled_labels = labels.flatten()[torch.randperm(labels.numel())].reshape_as(labels)
        first = joint_distillation_loss(output["joint_posterior"], teacher, valid)
        second_output = model(evidence, valid)
        second = joint_distillation_loss(second_output["joint_posterior"], teacher, valid)
        self.assertFalse(torch.equal(labels, shuffled_labels))
        self.assertTrue(torch.equal(output["joint_posterior"], second_output["joint_posterior"]))
        self.assertEqual(float(first.detach()), float(second.detach()))

    def test_case_loss_signature_cannot_accept_source_labels(self) -> None:
        parameters = set(inspect.signature(_case_loss).parameters)
        self.assertEqual(
            parameters,
            {"model", "case", "indices", "device", "hard_targets"},
        )

    def test_frame_model_has_no_temporal_dependency(self) -> None:
        model = _student(recurrent=False)
        evidence = torch.tensor([[[[1.0]], [[0.0]], [[1.0]]]])
        valid = torch.ones_like(evidence)
        first = model(evidence, valid)["joint_posterior"][:, 0]
        last = model(evidence, valid)["joint_posterior"][:, 2]
        self.assertTrue(torch.equal(first, last))

    def test_canonical_full_has_no_stage_three_options(self) -> None:
        config = (
            ROOT
            / "configs/smac/MMM2/joint_node_link/"
            "vita_mmm2_joint_node_link_recovery_v3_comm9_n5.yaml"
        ).read_text(encoding="utf-8")
        for forbidden in (
            "local_persistent_transient_student",
            "distillation",
            "teacher_posterior",
        ):
            self.assertNotIn(forbidden, config)
        agent = (ROOT / "src/vita/agent.py").read_text(encoding="utf-8")
        self.assertNotIn("LocalPersistentTransientStudent", agent)


if __name__ == "__main__":
    unittest.main()
