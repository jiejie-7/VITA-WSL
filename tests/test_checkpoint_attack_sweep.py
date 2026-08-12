from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


MODULE_PATH = Path("tools/evaluate_checkpoint_attack_sweep.py")
SPEC = importlib.util.spec_from_file_location("checkpoint_attack_sweep", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
SWEEP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SWEEP)


class CheckpointAttackSweepTest(unittest.TestCase):
    def setUp(self) -> None:
        self.base = {
            "seed": 1,
            "experiment_name": "base",
            "model": {"joint_attack_protocol": "legacy"},
            "train": {"eval_episodes": 32},
        }

    def effective(self, scenario: str) -> dict:
        return SWEEP._effective_config(
            self.base,
            algorithm="vita",
            scenario=scenario,
            seed=1101,
            episodes=64,
        )

    def test_legacy_scenario_preserves_canonical_attack(self) -> None:
        model = self.effective("legacy_joint")["model"]
        self.assertEqual(model["joint_attack_protocol"], "legacy")
        self.assertTrue(model["edge_attack_relative_perturb"])

    def test_gaussian_scenario_uses_additive_fixed_l2_noise(self) -> None:
        model = self.effective("gaussian_joint")["model"]
        self.assertEqual(model["joint_attack_protocol"], "shared_operator_v1")
        self.assertEqual(model["shared_attack_operator"], "norm_bounded_random")
        self.assertEqual(model["shared_attack_epsilon"], 0.2)

    def test_pgd_scenario_uses_decision_aware_operator(self) -> None:
        config = self.effective("pgd_joint")
        model = config["model"]
        self.assertEqual(model["joint_attack_protocol"], "shared_operator_v2")
        self.assertEqual(model["shared_attack_operator"], "decision_aware_l2_pgd")
        self.assertEqual(model["attack_pgd_steps"], 5)
        self.assertEqual(config["train"]["eval_episodes"], 64)

    def test_all_attacks_keep_the_same_rates(self) -> None:
        keys = (
            "node_attack_budget",
            "edge_attack_drop_budget",
            "edge_attack_perturb_budget",
        )
        rates = [
            tuple(self.effective(scenario)["model"][key] for key in keys)
            for scenario in SWEEP.SCENARIOS
        ]
        self.assertEqual(rates, [(0.2, 0.1, 0.1)] * len(rates))


if __name__ == "__main__":
    unittest.main()
