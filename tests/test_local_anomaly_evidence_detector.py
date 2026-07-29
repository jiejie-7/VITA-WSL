from __future__ import annotations

import inspect
import unittest

import torch

from src.vita.components.local_anomaly_evidence_detector import (
    LocalAnomalyEvidenceDetector,
    LocalAnomalyEvidenceDetectorConfig,
    masked_anomaly_bce_loss,
)


def _detector(
    *,
    recurrent: bool = True,
    use_receiver_context: bool = True,
) -> LocalAnomalyEvidenceDetector:
    torch.manual_seed(13)
    return LocalAnomalyEvidenceDetector(
        LocalAnomalyEvidenceDetectorConfig(
            message_dim=8,
            message_hidden_dim=6,
            receiver_context_dim=5,
            context_hidden_dim=4,
            hidden_dim=7,
            recurrent=recurrent,
            use_receiver_context=use_receiver_context,
        )
    )


class LocalAnomalyEvidenceDetectorTests(unittest.TestCase):
    def test_forward_interface_has_no_source_or_privileged_inputs(self) -> None:
        parameters = set(
            inspect.signature(LocalAnomalyEvidenceDetector.forward).parameters
        )
        self.assertEqual(
            parameters,
            {
                "self",
                "received_message",
                "receiver_context",
                "valid_edge_mask",
                "drop_mask",
                "initial_hidden_state",
            },
        )
        for forbidden in (
            "clean_message",
            "attack_residual",
            "node_attack_mask",
            "link_attack_mask",
            "teacher_posterior",
            "sender_id",
            "receiver_id",
        ):
            self.assertNotIn(forbidden, parameters)

    def test_forward_is_finite_and_has_expected_shapes(self) -> None:
        detector = _detector()
        messages = torch.randn(2, 4, 3, 2, 8)
        context = torch.randn(2, 4, 2, 5)
        valid = torch.ones(2, 4, 3, 2)
        output = detector(messages, context, valid)
        self.assertEqual(
            tuple(output["anomaly_probability"].shape), (2, 4, 3, 2)
        )
        self.assertEqual(
            tuple(output["final_hidden_state"].shape), (2, 3, 2, 7)
        )
        self.assertTrue(torch.isfinite(output["anomaly_probability"]).all())
        self.assertTrue(
            ((output["anomaly_probability"] > 0.0)
             & (output["anomaly_probability"] < 1.0)).all()
        )

    def test_drop_and_invalid_messages_do_not_update_history(self) -> None:
        detector = _detector()
        base = torch.randn(1, 4, 1, 1, 8)
        changed = base.clone()
        changed[:, 1] = 1000.0
        changed[:, 2] = -1000.0
        context = torch.randn(1, 4, 1, 5)
        valid = torch.tensor([[[[1.0]], [[1.0]], [[0.0]], [[1.0]]]])
        drop = torch.tensor([[[[0.0]], [[1.0]], [[0.0]], [[0.0]]]])
        first = detector(base, context, valid, drop)
        second = detector(changed, context, valid, drop)
        self.assertTrue(
            torch.equal(
                first["hidden_states"][:, 1:3],
                second["hidden_states"][:, 1:3],
            )
        )
        self.assertTrue(
            torch.equal(
                first["final_hidden_state"], second["final_hidden_state"]
            )
        )

    def test_other_receiver_cannot_change_local_output(self) -> None:
        detector = _detector()
        messages = torch.randn(1, 5, 2, 2, 8)
        context = torch.randn(1, 5, 2, 5)
        valid = torch.ones(1, 5, 2, 2)
        changed_messages = messages.clone()
        changed_context = context.clone()
        changed_messages[..., 1, :] += 50.0
        changed_context[..., 1, :] -= 50.0
        first = detector(messages, context, valid)["anomaly_probability"]
        second = detector(
            changed_messages, changed_context, valid
        )["anomaly_probability"]
        self.assertTrue(torch.equal(first[..., 0], second[..., 0]))

    def test_source_label_permutations_cannot_affect_loss_or_gradients(self) -> None:
        detector = _detector()
        messages = torch.randn(1, 4, 2, 2, 8)
        context = torch.randn(1, 4, 2, 5)
        valid = torch.ones(1, 4, 2, 2)
        anomaly = torch.randint(0, 2, valid.shape).float()
        node_source = anomaly * torch.randint(0, 2, valid.shape).float()
        link_source = anomaly - anomaly * node_source

        def loss_and_grad(node: torch.Tensor, link: torch.Tensor):
            detector.zero_grad(set_to_none=True)
            output = detector(messages, context, valid)
            combined = ((node + link) > 0).float()
            self.assertTrue(torch.equal(combined, anomaly))
            loss = masked_anomaly_bce_loss(
                output["anomaly_logits"], anomaly, valid
            )
            loss.backward()
            gradients = [
                parameter.grad.detach().clone()
                for parameter in detector.parameters()
                if parameter.grad is not None
            ]
            return loss.detach().clone(), gradients

        first_loss, first_gradients = loss_and_grad(node_source, link_source)
        reassigned_node = anomaly * (1.0 - node_source)
        shuffled_node, shuffled_link = reassigned_node, anomaly - reassigned_node
        second_loss, second_gradients = loss_and_grad(
            shuffled_node, shuffled_link
        )
        self.assertTrue(torch.equal(first_loss, second_loss))
        for first, second in zip(first_gradients, second_gradients):
            self.assertTrue(torch.equal(first, second))

    def test_masked_bce_ignores_drop_and_invalid_targets(self) -> None:
        logits = torch.tensor([[[[0.1]], [[-0.2]], [[0.3]]]], requires_grad=True)
        targets = torch.tensor([[[[1.0]], [[0.0]], [[1.0]]]])
        observed = torch.tensor([[[[1.0]], [[0.0]], [[0.0]]]])
        changed = targets.clone()
        changed[:, 1:] = 1.0 - changed[:, 1:]
        first = masked_anomaly_bce_loss(logits, targets, observed)
        second = masked_anomaly_bce_loss(logits, changed, observed)
        self.assertTrue(torch.equal(first, second))
        first.backward()
        self.assertEqual(float(logits.grad[:, 1:].abs().sum()), 0.0)

    def test_same_seed_and_inputs_are_deterministic(self) -> None:
        messages = torch.randn(2, 3, 2, 2, 8)
        context = torch.randn(2, 3, 2, 5)
        valid = torch.ones(2, 3, 2, 2)
        first = _detector()(messages, context, valid)
        second = _detector()(messages, context, valid)
        self.assertTrue(
            torch.equal(
                first["anomaly_probability"],
                second["anomaly_probability"],
            )
        )

    def test_frame_detector_uses_no_history(self) -> None:
        detector = _detector(recurrent=False)
        messages = torch.randn(1, 3, 1, 1, 8)
        context = torch.randn(1, 3, 1, 5)
        valid = torch.ones(1, 3, 1, 1)
        changed = messages.clone()
        changed[:, 0] += 100.0
        first = detector(messages, context, valid)["anomaly_probability"]
        second = detector(changed, context, valid)["anomaly_probability"]
        self.assertTrue(torch.equal(first[:, 1:], second[:, 1:]))


if __name__ == "__main__":
    unittest.main()
