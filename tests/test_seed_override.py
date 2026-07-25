import tempfile
import unittest
from pathlib import Path

import yaml

from src.algorithms.onpolicy_baseline import (
    _write_run_snapshot,
    build_onpolicy_smac_args,
)
from src.main import _apply_runtime_overrides
from src.utils import load_config


class SeedOverrideTest(unittest.TestCase):
    def test_override_does_not_mutate_source_config(self) -> None:
        source = {"seed": 1, "env": {"name": "smac"}}

        effective = _apply_runtime_overrides(source, seed=3)

        self.assertEqual(source["seed"], 1)
        self.assertEqual(effective["seed"], 3)
        self.assertIsNot(source, effective)

    def test_override_reaches_onpolicy_seed_argument(self) -> None:
        config_path = Path(
            "configs/smac/MMM2/joint_node_link/"
            "vita_mmm2_joint_node_link_recovery_v3_comm9_n5.yaml"
        )
        cfg = _apply_runtime_overrides(load_config(config_path), seed=3)

        args = build_onpolicy_smac_args(cfg, config_path=config_path)

        seed_index = args.index("--seed")
        self.assertEqual(args[seed_index + 1], "3")

    def test_snapshot_records_effective_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_path = root / "source.yaml"
            source_path.write_text("seed: 1\n", encoding="utf-8")
            run_dir = root / "run"

            _write_run_snapshot(
                run_dir,
                source_path,
                ["--seed", "3"],
                effective_config={"seed": 3, "env": {"name": "smac"}},
            )

            snapshot = yaml.safe_load(
                (run_dir / "config.yaml").read_text(encoding="utf-8")
            )
            self.assertEqual(snapshot["seed"], 3)

    def test_eval_overrides_are_deep_and_reach_onpolicy_args(self) -> None:
        config_path = Path(
            "configs/smac/MMM2/joint_node_link/"
            "vita_mmm2_joint_node_link_recovery_v3_comm9_n5.yaml"
        )
        source = load_config(config_path)
        effective = _apply_runtime_overrides(
            source,
            seed=1001,
            eval_only=True,
            model_dir="/tmp/vita-models",
            eval_episodes=64,
            recovery_mode="oracle",
        )

        self.assertNotIn("eval_only", source.get("onpolicy", {}))
        self.assertEqual(source["model"]["message_recovery_mode"], "learned")
        self.assertEqual(effective["model"]["message_recovery_mode"], "oracle")
        self.assertEqual(effective["train"]["eval_episodes"], 64)

        args = build_onpolicy_smac_args(effective, config_path=config_path)
        self.assertIn("--eval_only", args)
        self.assertIn("--use_eval", args)
        self.assertEqual(args[args.index("--eval_episodes") + 1], "64")
        self.assertEqual(args[args.index("--vita_message_recovery_mode") + 1], "oracle")
        self.assertTrue(args[args.index("--model_dir") + 1].endswith("/tmp/vita-models"))

    def test_none_preserves_yaml_seed(self) -> None:
        source = {"seed": 2}

        effective = _apply_runtime_overrides(source, seed=None)

        self.assertEqual(effective["seed"], 2)


if __name__ == "__main__":
    unittest.main()
