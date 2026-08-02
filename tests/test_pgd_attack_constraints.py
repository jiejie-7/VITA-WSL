from __future__ import annotations

import unittest

from src.main import _apply_runtime_overrides
from src.vita.components.shared_message_attack import (
    DECISION_AWARE_L2_PGD,
    SHARED_ATTACK_PROTOCOL_V1,
    SHARED_ATTACK_PROTOCOL_V2,
    validate_shared_attack_config,
)


class PgdAttackConstraintTest(unittest.TestCase):
    def test_pgd_requires_shared_operator_v2(self) -> None:
        protocol, operator = validate_shared_attack_config(
            SHARED_ATTACK_PROTOCOL_V2,
            DECISION_AWARE_L2_PGD,
        )
        self.assertEqual(protocol, SHARED_ATTACK_PROTOCOL_V2)
        self.assertEqual(operator, DECISION_AWARE_L2_PGD)

        with self.assertRaisesRegex(ValueError, "requires shared_operator_v2"):
            validate_shared_attack_config(
                SHARED_ATTACK_PROTOCOL_V1,
                DECISION_AWARE_L2_PGD,
            )

    def test_pgd_requires_eval_only(self) -> None:
        source = {
            "model": {
                "joint_attack_protocol": SHARED_ATTACK_PROTOCOL_V2,
                "shared_attack_operator": "norm_bounded_random",
            }
        }
        with self.assertRaisesRegex(ValueError, "requires --eval-only"):
            _apply_runtime_overrides(
                source,
                seed=None,
                attack_operator=DECISION_AWARE_L2_PGD,
            )


if __name__ == "__main__":
    unittest.main()
