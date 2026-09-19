from __future__ import annotations

import unittest
from pathlib import Path

from src.algorithms.onpolicy_baseline import build_onpolicy_smac_args
from src.main import _apply_runtime_overrides
from src.utils import load_config


class AttackRuntimeOverrideTest(unittest.TestCase):
    def test_attack_overrides_reach_onpolicy_arguments(self) -> None:
        config_path = Path(
            "configs/smac/MMM2/joint_node_link/"
            "vita_mmm2_joint_node_link_recovery_v3_comm9_n5.yaml"
        )
        source = load_config(config_path)
        source["model"]["joint_attack_protocol"] = "shared_operator_v2"
        source["model"]["shared_attack_operator"] = "norm_bounded_random"
        source["model"]["shared_attack_epsilon"] = 0.2
        effective = _apply_runtime_overrides(
            source,
            seed=1001,
            eval_only=True,
            model_dir="/tmp/vita-models",
            attack_operator="decision_aware_l2_pgd",
            attack_epsilon=0.2,
            attack_pgd_steps=3,
            attack_pgd_step_size=0.4,
        )

        args = build_onpolicy_smac_args(effective, config_path=config_path)
        self.assertEqual(
            args[args.index("--vita_shared_attack_operator") + 1],
            "decision_aware_l2_pgd",
        )
        self.assertEqual(
            args[args.index("--vita_shared_attack_epsilon") + 1], "0.2"
        )
        self.assertEqual(args[args.index("--vita_attack_pgd_steps") + 1], "3")
        self.assertEqual(
            args[args.index("--vita_attack_pgd_step_size") + 1], "0.4"
        )
        self.assertNotEqual(
            source["model"].get("shared_attack_operator"),
            "decision_aware_l2_pgd",
        )

    def test_invalid_attack_overrides_are_rejected(self) -> None:
        source = {"model": {}}
        with self.assertRaisesRegex(ValueError, "must be positive"):
            _apply_runtime_overrides(
                source, seed=None, attack_pgd_steps=0
            )
        with self.assertRaisesRegex(ValueError, "must be positive"):
            _apply_runtime_overrides(
                source, seed=None, attack_pgd_step_size=0.0
            )
        with self.assertRaisesRegex(ValueError, "must be non-negative"):
            _apply_runtime_overrides(
                source, seed=None, attack_epsilon=-0.1
            )


if __name__ == "__main__":
    unittest.main()
