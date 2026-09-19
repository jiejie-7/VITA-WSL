from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


MODULE_PATH = Path("tools/evaluate_frozen_attack_suite.py")
SPEC = importlib.util.spec_from_file_location("frozen_attack_suite", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
SUITE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SUITE)


class FrozenAttackSuiteTest(unittest.TestCase):
    def setUp(self) -> None:
        self.base = {
            "seed": 1,
            "experiment_name": "base",
            "env": {"map_name": "6h_vs_8z"},
            "model": {
                "enable_node_attack": True,
                "node_attack_budget": 0.3,
                "enable_edge_attack": True,
                "edge_attack_drop_budget": 0.15,
                "edge_attack_perturb_budget": 0.15,
                "joint_attack_protocol": "shared_relative_random_v1",
                "shared_attack_operator": "norm_bounded_random",
                "shared_attack_epsilon": 0.8,
                "attack_training_mode": "mixed",
            },
            "train": {"eval_episodes": 32},
        }

    def effective(self, scenario: str) -> dict:
        return SUITE._effective_config(
            self.base,
            algorithm="vita",
            scenario=scenario,
            seed=1101,
            episodes=64,
        )

    def test_clean_disables_all_attacks(self) -> None:
        model = self.effective("clean")["model"]
        self.assertFalse(model["enable_node_attack"])
        self.assertFalse(model["enable_edge_attack"])
        self.assertEqual(model["node_attack_budget"], 0.0)
        self.assertEqual(model["edge_attack_drop_budget"], 0.0)
        self.assertEqual(model["edge_attack_perturb_budget"], 0.0)

    def test_seen_random_uses_fixed_full_attack_load(self) -> None:
        model = self.effective("seen_random_joint")["model"]
        self.assertEqual(model["attack_training_mode"], "fixed")
        self.assertEqual(model["attack_clean_episode_prob"], 0.0)
        self.assertEqual(model["attack_scale_min"], 1.0)
        self.assertEqual(model["attack_scale_max"], 1.0)
        self.assertEqual(model["node_attack_budget"], 0.3)
        self.assertEqual(model["edge_attack_drop_budget"], 0.15)
        self.assertEqual(model["edge_attack_perturb_budget"], 0.15)
        self.assertEqual(model["shared_attack_epsilon"], 0.8)

    def test_pgd_changes_direction_search_not_relative_budget(self) -> None:
        model = self.effective("pgd_joint")["model"]
        self.assertEqual(model["joint_attack_protocol"], "shared_relative_random_v1")
        self.assertEqual(model["shared_attack_operator"], "decision_aware_l2_pgd")
        self.assertEqual(model["shared_attack_epsilon"], 0.8)
        self.assertEqual(model["attack_pgd_steps"], 5)
        self.assertEqual(model["attack_pgd_step_size"], 0.5)
        self.assertEqual(self.effective("pgd_joint")["train"]["eval_episodes"], 64)


if __name__ == "__main__":
    unittest.main()
