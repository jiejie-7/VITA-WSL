from __future__ import annotations

import unittest

import numpy as np

from tools.collect_sampled_message_value_dataset import (
    discounted_return_to_go,
    generalized_advantage_estimate,
)


class SampledMessageValueCollectionTest(unittest.TestCase):
    def test_discounted_return_to_go(self) -> None:
        reward = np.asarray([[[1.0]], [[2.0]], [[3.0]]], dtype=np.float32)
        actual = discounted_return_to_go(reward, 0.5)
        expected = np.asarray([[[2.75]], [[3.5]], [[3.0]]], dtype=np.float32)
        np.testing.assert_allclose(actual, expected)

    def test_discounted_return_rejects_wrong_shape(self) -> None:
        with self.assertRaises(ValueError):
            discounted_return_to_go(np.zeros((3, 1), dtype=np.float32), 0.9)

    def test_generalized_advantage_uses_bootstrapped_critic_values(self) -> None:
        reward = np.asarray([[[1.0]], [[2.0]]], dtype=np.float32)
        value = np.asarray([[[0.5]], [[1.0]]], dtype=np.float32)
        actual = generalized_advantage_estimate(reward, value, 0.9, 0.5)
        expected = np.asarray([[[1.85]], [[1.0]]], dtype=np.float32)
        np.testing.assert_allclose(actual, expected, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
