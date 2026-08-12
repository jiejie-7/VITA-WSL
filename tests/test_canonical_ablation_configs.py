from __future__ import annotations

import copy
import unittest
from pathlib import Path

from src.algorithms.onpolicy_baseline import build_onpolicy_smac_args
from src.utils import load_config


CONFIG_DIR = Path("configs/smac/MMM2/joint_node_link")
FULL = CONFIG_DIR / "vita_mmm2_joint_node_link_recovery_v3_comm9_n5.yaml"
WO_SENDER = (
    CONFIG_DIR
    / "vita_mmm2_joint_node_link_recovery_v3_wosenderreputation_comm9_n5.yaml"
)
WO_EDGE = (
    CONFIG_DIR
    / "vita_mmm2_joint_node_link_recovery_v3_woedgetrust_comm9_n5.yaml"
)


class CanonicalAblationConfigTests(unittest.TestCase):
    def _assert_shared_sections(self, full: dict, ablation: dict) -> None:
        for section in ("algorithm", "seed", "cuda", "env", "train", "onpolicy"):
            self.assertEqual(full[section], ablation[section], section)

    def test_without_sender_reputation_changes_only_sender_module(self) -> None:
        full = load_config(FULL)
        ablation = load_config(WO_SENDER)
        self._assert_shared_sections(full, ablation)

        full_model = copy.deepcopy(full["model"])
        ablation_model = copy.deepcopy(ablation["model"])
        expected = {
            "enable_temporal_sender_reputation": (True, False),
            "sender_reputation_mode": ("temporal", "off"),
            "reputation_brier_weight": (0.05, 0.0),
        }
        for key, values in expected.items():
            self.assertEqual((full_model.pop(key), ablation_model.pop(key)), values)
        self.assertEqual(full_model, ablation_model)

    def test_without_edge_trust_changes_only_edge_dependent_modules(self) -> None:
        full = load_config(FULL)
        ablation = load_config(WO_EDGE)
        self._assert_shared_sections(full, ablation)

        full_model = copy.deepcopy(full["model"])
        ablation_model = copy.deepcopy(ablation["model"])
        self.assertNotIn("enable_edge_trust", full_model)
        self.assertFalse(ablation_model.pop("enable_edge_trust"))
        expected = {
            "trust_malicious_weight": (1.0, 0.0),
            "trust_preliminary_edge_weight": (0.5, 0.0),
            "trust_margin_weight": (1.0, 0.0),
            "enable_message_recovery": (True, False),
            "message_recovery_mode": ("learned", "off"),
            "message_recovery_loss_weight": (0.5, 0.0),
            "message_recovery_confidence_weight": (0.1, 0.0),
        }
        for key, values in expected.items():
            self.assertEqual((full_model.pop(key), ablation_model.pop(key)), values)
        self.assertEqual(full_model, ablation_model)

        argv = build_onpolicy_smac_args(ablation, config_path=WO_EDGE)
        self.assertIn("--vita_disable_edge_trust", argv)


if __name__ == "__main__":
    unittest.main()
