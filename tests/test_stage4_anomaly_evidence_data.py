from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from tools import stage4_anomaly_evidence_data as stage4_data
from tools.stage4_anomaly_evidence_data import (
    DenseCleanBatch,
    SharedAttackConfig,
    apply_shared_operator,
    assert_disjoint_episode_splits,
    generate_shared_attack_batch,
)


def _clean_batch(
    *,
    batch_size: int = 2,
    time_steps: int = 5,
    agents: int = 3,
    message_dim: int = 8,
) -> DenseCleanBatch:
    rng = np.random.RandomState(17)
    message = rng.normal(
        size=(batch_size, time_steps, agents, agents, message_dim)
    ).astype(np.float32)
    context = rng.normal(
        size=(batch_size, time_steps, agents, message_dim)
    ).astype(np.float32)
    valid = np.ones(
        (batch_size, time_steps, agents, agents), dtype=bool
    )
    receiver_index = np.arange(agents)
    valid[:, :, receiver_index, receiver_index] = False
    message *= valid[..., None]
    return DenseCleanBatch(
        clean_message=message,
        receiver_context=context,
        valid_edge_mask=valid,
        episode_length=np.full(batch_size, time_steps, dtype=np.int32),
        episode_token=tuple(f"17:{index}" for index in range(batch_size)),
    )


class Stage4AnomalyEvidenceDataTests(unittest.TestCase):
    def test_node_and_link_call_the_exact_same_operator_function(self) -> None:
        clean = _clean_batch()
        with mock.patch.object(
            stage4_data,
            "apply_shared_operator",
            wraps=stage4_data.apply_shared_operator,
        ) as shared:
            generate_shared_attack_batch(
                clean,
                SharedAttackConfig(),
                protocol_seed=19,
            )
        self.assertEqual(shared.call_count, 2)
        first_messages = shared.call_args_list[0].args[0]
        second_messages = shared.call_args_list[1].args[0]
        self.assertEqual(first_messages.shape, second_messages.shape)
        self.assertEqual(
            shared.call_args_list[0].args[3],
            shared.call_args_list[1].args[3],
        )

    def test_node_attack_is_episode_persistent_and_broadcast_consistent(self) -> None:
        clean = _clean_batch(batch_size=1)
        result = generate_shared_attack_batch(
            clean,
            SharedAttackConfig(
                node_rate=1.0,
                link_rate=0.0,
                drop_rate=0.0,
                epsilon=0.2,
            ),
            protocol_seed=23,
        )
        self.assertTrue(
            np.array_equal(
                result.node_attack_mask,
                np.broadcast_to(
                    result.node_attack_mask[:, :1],
                    result.node_attack_mask.shape,
                ),
            )
        )
        delta = result.received_message - clean.clean_message
        for sender_index in range(delta.shape[2]):
            selected = delta[
                0, :, sender_index
            ][clean.valid_edge_mask[0, :, sender_index]]
            self.assertGreater(selected.shape[0], 1)
            self.assertLess(float(np.max(np.abs(selected - selected[0]))), 1e-6)
            self.assertAlmostEqual(
                float(np.linalg.norm(selected[0])), 0.2, places=5
            )

    def test_drop_is_independent_and_not_observed(self) -> None:
        clean = _clean_batch()
        result = generate_shared_attack_batch(
            clean,
            SharedAttackConfig(
                node_rate=1.0,
                link_rate=1.0,
                drop_rate=1.0,
            ),
            protocol_seed=29,
        )
        self.assertTrue(
            np.array_equal(
                result.drop_mask, clean.valid_edge_mask
            )
        )
        self.assertFalse(result.observed_edge_mask.any())
        self.assertFalse(result.link_attack_mask.any())
        self.assertTrue(
            np.equal(result.received_message, 0.0).all()
        )

    def test_norm_matching_uses_clean_only_offline(self) -> None:
        clean = _clean_batch()
        result = generate_shared_attack_batch(
            clean,
            SharedAttackConfig(
                node_rate=0.7,
                link_rate=0.7,
                drop_rate=0.0,
                norm_matched=True,
            ),
            protocol_seed=31,
        )
        selected = result.observed_edge_mask
        clean_norm = np.linalg.norm(
            clean.clean_message[selected], axis=-1
        )
        received_norm = np.linalg.norm(
            result.received_message[selected], axis=-1
        )
        self.assertLess(
            float(np.max(np.abs(clean_norm - received_norm))), 1e-5
        )

    def test_generation_is_reproducible_for_same_seed(self) -> None:
        clean = _clean_batch()
        cfg = SharedAttackConfig()
        first = generate_shared_attack_batch(clean, cfg, protocol_seed=37)
        second = generate_shared_attack_batch(clean, cfg, protocol_seed=37)
        for field in (
            "received_message",
            "drop_mask",
            "anomaly_label",
            "node_attack_mask",
            "link_attack_mask",
        ):
            self.assertTrue(
                np.array_equal(getattr(first, field), getattr(second, field)),
                field,
            )

    def test_shared_operator_has_fixed_l2_radius(self) -> None:
        messages = np.zeros((2, 3, 8), dtype=np.float32)
        mask = np.asarray([[1, 0, 1], [0, 1, 0]], dtype=np.float32)
        direction = np.random.RandomState(41).normal(size=messages.shape)
        attacked, delta = apply_shared_operator(
            messages, mask, direction, 0.2
        )
        self.assertTrue(np.array_equal(attacked, delta))
        norm = np.linalg.norm(delta, axis=-1)
        self.assertTrue(np.allclose(norm[mask > 0.5], 0.2, atol=1e-6))
        self.assertTrue(np.equal(norm[mask < 0.5], 0.0).all())

    def test_episode_split_overlap_is_rejected(self) -> None:
        train = SimpleNamespace(episode_tokens=("101:0", "101:1"))
        validation = SimpleNamespace(episode_tokens=("201:0",))
        test = SimpleNamespace(episode_tokens=("1:0", "101:1"))
        with self.assertRaisesRegex(ValueError, "episode leakage"):
            assert_disjoint_episode_splits(train, validation, [test])


if __name__ == "__main__":
    unittest.main()
