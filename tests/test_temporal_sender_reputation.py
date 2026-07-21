from __future__ import annotations

import unittest

import torch

from src.vita.components.temporal_sender_reputation import TemporalSenderReputation


class SenderReputationModeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.evidence = torch.tensor([[[2.0], [2.0], [2.0]]])
        self.received = torch.tensor([[[1.0], [1.0], [0.0]]])
        self.edge_clean = torch.tensor([[[1.0], [0.1], [1.0]]])

    def test_legacy_enabled_matches_explicit_temporal(self) -> None:
        prior = torch.tensor([[[0.1], [0.4], [0.8]]])
        legacy = TemporalSenderReputation(enable=True, mode="legacy")
        temporal = TemporalSenderReputation(enable=False, mode="temporal")

        self.assertEqual(legacy.mode, "temporal")
        legacy_out = legacy(prior, self.evidence, self.received, self.edge_clean)
        temporal_out = temporal(prior, self.evidence, self.received, self.edge_clean)

        torch.testing.assert_close(
            legacy_out["attack_posterior"],
            temporal_out["attack_posterior"],
        )

    def test_instant_ignores_history_and_attenuates_edge_evidence(self) -> None:
        instant = TemporalSenderReputation(
            mode="instant",
            initial_attack_prob=0.2,
            evidence_scale=1.0,
            evidence_clip=2.0,
        )
        low_prior = torch.full_like(self.evidence, 0.01)
        high_prior = torch.full_like(self.evidence, 0.99)

        low_out = instant(low_prior, self.evidence, self.received, self.edge_clean)
        high_out = instant(high_prior, self.evidence, self.received, self.edge_clean)

        bounded = 2.0 * torch.tanh(self.evidence / 2.0)
        current = torch.sigmoid(bounded)
        base = torch.full_like(current, 0.2)
        expected = base + self.received * self.edge_clean * (current - base)
        expected = expected * self.received + base * (1.0 - self.received)

        torch.testing.assert_close(
            low_out["attack_posterior"],
            high_out["attack_posterior"],
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(low_out["attack_posterior"], expected)

    def test_off_ignores_history_and_current_evidence(self) -> None:
        off = TemporalSenderReputation(mode="off")
        low_prior = torch.full_like(self.evidence, 0.01)
        high_prior = torch.full_like(self.evidence, 0.99)

        low_out = off(
            low_prior,
            self.evidence,
            self.received,
            self.edge_clean,
        )
        high_out = off(
            high_prior,
            -self.evidence,
            self.received,
            1.0 - self.edge_clean,
        )

        expected = torch.full_like(self.evidence, off.eps)
        torch.testing.assert_close(low_out["attack_posterior"], expected)
        torch.testing.assert_close(high_out["attack_posterior"], expected)
        torch.testing.assert_close(low_out["attack_prior"], torch.zeros_like(expected))

    def test_legacy_disabled_preserves_pre_mode_fallback(self) -> None:
        legacy = TemporalSenderReputation(enable=False, mode="legacy")
        prior = torch.full_like(self.evidence, 0.95)
        out = legacy(prior, self.evidence, self.received, self.edge_clean)

        bounded = 2.0 * torch.tanh(self.evidence / 2.0)
        current = torch.sigmoid(bounded)
        base = torch.full_like(current, 0.2)
        expected = current * self.received + base * (1.0 - self.received)

        torch.testing.assert_close(out["attack_posterior"], expected)


if __name__ == "__main__":
    unittest.main()
