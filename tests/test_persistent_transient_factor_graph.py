from __future__ import annotations

import inspect
from argparse import Namespace
import unittest
from pathlib import Path

import numpy as np
import torch

from src.utils import load_config
from tools.diagnose_structural_source_identifiability import (
    _average_precision,
    generate_protocol_sequences,
)
from src.vita.components.persistent_transient_factor_graph import (
    PersistentTransientFactorGraph,
    PersistentTransientFactorGraphConfig,
)
from src.vita.components.online_spatiotemporal_attribution import (
    OnlineSpatiotemporalAttribution,
    OnlineSpatiotemporalAttributionConfig,
)


class PersistentTransientFactorGraphTests(unittest.TestCase):
    @staticmethod
    def _teacher(**kwargs) -> PersistentTransientFactorGraph:
        return PersistentTransientFactorGraph(
            PersistentTransientFactorGraphConfig(
                initial_node_prob=0.2,
                node_stay_prob=0.98,
                node_onset_prob=0.005,
                link_attack_prob=0.1,
                **kwargs,
            )
        )

    def test_joint_posterior_is_normalized_and_finite(self) -> None:
        teacher = self._teacher()
        evidence = torch.rand(3, 5, 4, 3)
        valid = torch.ones_like(evidence)
        out = teacher(evidence, valid)
        self.assertTrue(torch.isfinite(out["joint_posterior"]).all())
        self.assertTrue(torch.isfinite(out["node_posterior"]).all())
        torch.testing.assert_close(
            out["joint_posterior"].sum(dim=(-1, -2)),
            torch.ones_like(evidence),
            atol=1e-6,
            rtol=1e-6,
        )
        self.assertLess(float(out["normalization_error"].max()), 1e-6)

    def test_persistent_sender_anomaly_accumulates_node_risk(self) -> None:
        teacher = self._teacher()
        evidence = torch.ones(1, 5, 1, 1)
        out = teacher(evidence, torch.ones_like(evidence))
        posterior = out["node_posterior"][0, :, 0]
        self.assertTrue(bool(torch.all(posterior[1:] >= posterior[:-1])))
        self.assertGreater(float(posterior[-1]), float(posterior[0]))

    def test_single_transient_edge_raises_edge_more_than_node(self) -> None:
        teacher = self._teacher(use_temporal=False)
        evidence = torch.zeros(1, 1, 1, 3)
        evidence[..., 0] = 1.0
        out = teacher(evidence, torch.ones_like(evidence))
        self.assertGreater(float(out["edge_posterior"][0, 0, 0, 0]), 0.9)
        self.assertLess(float(out["node_posterior"][0, 0, 0]), 0.1)

    def test_multi_receiver_anomaly_raises_shared_sender_risk(self) -> None:
        teacher = self._teacher(use_temporal=False)
        one_edge = teacher(torch.ones(1, 1, 1, 1), torch.ones(1, 1, 1, 1))
        many_edges = teacher(torch.ones(1, 1, 1, 4), torch.ones(1, 1, 1, 4))
        self.assertGreater(
            float(many_edges["node_posterior"][0, 0, 0]),
            float(one_edge["node_posterior"][0, 0, 0]),
        )

    def test_edge_state_has_no_temporal_persistence(self) -> None:
        teacher = self._teacher()
        evidence = torch.tensor([[[[1.0]], [[0.0]]]])
        out = teacher(evidence, torch.ones_like(evidence))
        self.assertGreater(float(out["edge_posterior"][0, 0, 0, 0]), 0.1)
        self.assertLess(float(out["edge_posterior"][0, 1, 0, 0]), 0.1)

    def test_node_state_retains_temporal_memory(self) -> None:
        temporal = self._teacher()
        instant = self._teacher(use_temporal=False)
        evidence = torch.tensor([[[[1.0]], [[0.5]]]])
        valid = torch.ones_like(evidence)
        temporal_out = temporal(evidence, valid)
        instant_out = instant(evidence, valid)
        self.assertGreater(
            float(temporal_out["node_posterior"][0, 1, 0]),
            float(instant_out["node_posterior"][0, 1, 0]),
        )

    def test_drop_does_not_update_node_and_marks_edge_unavailable(self) -> None:
        teacher = self._teacher()
        evidence = torch.ones(1, 1, 1, 1)
        drop = torch.ones_like(evidence)
        out = teacher(evidence, torch.ones_like(evidence), drop)
        self.assertAlmostEqual(float(out["node_posterior"][0, 0, 0]), 0.2, places=6)
        self.assertAlmostEqual(float(out["edge_posterior"][0, 0, 0, 0]), 0.1, places=6)
        self.assertEqual(float(out["observed_edge_mask"].sum()), 0.0)

    def test_zero_degree_returns_predicted_prior(self) -> None:
        teacher = self._teacher()
        evidence = torch.ones(1, 2, 1, 2)
        valid = torch.zeros_like(evidence)
        out = teacher(evidence, valid)
        self.assertAlmostEqual(float(out["node_posterior"][0, 0, 0]), 0.2, places=6)
        expected_next = 0.98 * 0.2 + 0.005 * 0.8
        self.assertAlmostEqual(float(out["node_posterior"][0, 1, 0]), expected_next, places=6)

    def test_degree_one_anomaly_does_not_create_illegal_certainty(self) -> None:
        teacher = self._teacher(use_temporal=False)
        out = teacher(torch.ones(1, 1, 1, 1), torch.ones(1, 1, 1, 1))
        posterior = float(out["node_posterior"][0, 0, 0])
        self.assertGreater(posterior, 0.5)
        self.assertLess(posterior, 0.9)

    def test_double_attack_link_state_remains_prior_driven_when_node_is_certain(self) -> None:
        teacher = self._teacher()
        evidence = torch.ones(1, 8, 1, 5)
        out = teacher(evidence, torch.ones_like(evidence))
        self.assertGreater(float(out["node_posterior"][0, -1, 0]), 0.999)
        torch.testing.assert_close(
            out["edge_posterior"][0, -1, 0],
            torch.full((5,), 0.1),
            atol=1e-4,
            rtol=1e-4,
        )

    def test_online_step_matches_two_channel_factor_graph(self) -> None:
        config = OnlineSpatiotemporalAttributionConfig(
            link_attack_prob=0.1,
            false_positive_rate=0.01,
            false_negative_rate=0.0,
        )
        online = OnlineSpatiotemporalAttribution(config)
        teacher = self._teacher(
            false_positive_rate=0.01,
            false_negative_rate=0.0,
        )
        prior = torch.rand(3, 4, 1).clamp(0.05, 0.95)
        local = torch.randint(0, 2, prior.shape).float()
        observed = torch.randint(0, 2, prior.shape).float()
        summary = torch.rand_like(prior)
        confidence = torch.rand_like(prior)
        result = online(
            prior,
            local,
            observed,
            summary,
            confidence,
        )
        evidence = torch.stack((local, summary), dim=-1).reshape(
            3, 1, 4, 2
        )
        valid = torch.stack((observed, confidence), dim=-1).reshape(
            3, 1, 4, 2
        )
        expected = teacher(
            evidence,
            valid,
            initial_node_posterior=prior.squeeze(-1),
        )
        torch.testing.assert_close(
            result["node_posterior"].squeeze(-1),
            expected["node_posterior"][:, 0],
        )
        torch.testing.assert_close(
            result["edge_posterior"].squeeze(-1),
            expected["edge_posterior"][:, 0, :, 0],
        )

    def test_online_step_missing_local_uses_summary_only(self) -> None:
        online = OnlineSpatiotemporalAttribution()
        prior = torch.full((1, 1, 1), 0.2)
        missing = torch.zeros_like(prior)
        high_summary = online(
            prior,
            missing,
            missing,
            torch.ones_like(prior),
            torch.ones_like(prior),
        )
        no_summary = online(
            prior,
            missing,
            missing,
            missing,
            missing,
        )
        self.assertGreater(
            float(high_summary["node_posterior"]),
            float(no_summary["node_posterior"]),
        )

    def test_teacher_interface_cannot_accept_source_masks(self) -> None:
        parameters = inspect.signature(PersistentTransientFactorGraph.forward).parameters
        self.assertNotIn("node_attack_mask", parameters)
        self.assertNotIn("edge_attack_mask", parameters)
        self.assertNotIn("source_mask", parameters)

    def test_deterministic_for_identical_inputs(self) -> None:
        teacher = self._teacher(false_positive_rate=0.05, false_negative_rate=0.05)
        evidence = torch.rand(2, 4, 3, 2)
        valid = torch.randint(0, 2, evidence.shape).float()
        first = teacher(evidence, valid)
        second = teacher(evidence, valid)
        for key in ("node_posterior", "edge_posterior", "joint_posterior"):
            torch.testing.assert_close(first[key], second[key])

    def test_protocol_sequence_generation_is_reproducible_and_structural(self) -> None:
        args = Namespace(
            episodes=4,
            episode_length=6,
            senders=3,
            max_receivers=5,
            node_rate=0.2,
            link_rate=0.1,
            drop_rate=0.1,
        )
        first = generate_protocol_sequences(args, seed=17)
        second = generate_protocol_sequences(args, seed=17)
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])
        node = first["node_attack_mask"]
        np.testing.assert_array_equal(
            node,
            np.broadcast_to(node[:, :1], node.shape),
        )
        link = first["edge_content_attack_mask"]
        drop = first["edge_drop_mask"]
        self.assertFalse(bool((link & drop).any()))
        expected_anomaly = (
            np.broadcast_to(node[..., None], link.shape) | link
        ) & first["valid_edge_mask"]
        np.testing.assert_array_equal(first["anomaly_label_c"], expected_anomaly)


    def test_average_precision_handles_tied_scores_without_order_leakage(self) -> None:
        target = np.asarray([1, 0, 1, 0], dtype=np.int64)
        score = np.full(4, 0.5, dtype=np.float64)
        self.assertAlmostEqual(_average_precision(target, score), 0.5, places=12)

    def test_old_full_config_has_no_stage_two_options(self) -> None:
        full = load_config(
            Path("configs/smac/MMM2/joint_node_link/vita_mmm2_joint_node_link_recovery_v3_comm9_n5.yaml")
        )
        self.assertNotIn("persistent_transient_factor_graph", full.get("model", {}))
        self.assertNotIn("factor_graph", full.get("model", {}))


if __name__ == "__main__":
    unittest.main()
