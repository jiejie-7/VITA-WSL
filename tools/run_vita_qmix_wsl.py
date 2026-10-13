#!/usr/bin/env python3
"""Use an imported experiment configuration with WSL-local paths.

Inspection is the default. Training or evaluation requires an explicit mode
and a new output directory; training always starts from scratch.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
RUNTIME_FIELDS = {
    "environment_info", "environment_worker_seeds", "communication_architecture",
    "n_agents", "n_actions", "state_shape", "obs_shape", "device"
}


def local_checkpoint(run):
    marker = run / "FINAL_CHECKPOINT"
    if not marker.is_file():
        raise FileNotFoundError("The source run has no final-checkpoint marker")
    name = Path(marker.read_text().strip()).name
    if not name.isdigit():
        raise ValueError("The checkpoint marker must end with an environment-step number")
    checkpoint = run / "checkpoints" / name
    if not (checkpoint / "training_state.json").is_file():
        raise FileNotFoundError(str(checkpoint))
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, type=Path)
    parser.add_argument("--mode", choices=("inspect", "train", "frozen"), default="inspect")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    run = options.source_run.resolve()
    original = json.loads((run / "effective_config.json").read_text())
    if original.get("method") != "vita_qmix" or original.get("comm_backbone") != "native_qmix_att":
        raise ValueError("This entry is only for the imported native-attention VITA experiments")
    overrides = {key: value for key, value in original.items() if key not in RUNTIME_FIELDS}
    overrides.update(evaluate=options.mode == "frozen", checkpoint_path="")
    if options.mode == "frozen":
        overrides["checkpoint_path"] = str(local_checkpoint(run))
    for entry in (ROOT, ROOT / "src", ROOT / "external/on-policy", ROOT / "external/pymarl2/src"):
        sys.path.insert(0, str(entry))
    from vita_qmix.bootstrap import pin_namespaces
    pin_namespaces(ROOT)
    from vita_qmix.config import load_config, schedule, verify_upstream
    verify_upstream()
    map_name = original["env_args"]["map_name"]
    config = load_config("vita_qmix", map_name, overrides)
    semantic_fields = {key: value for key, value in original.items() if key not in RUNTIME_FIELDS}
    allowed = {"evaluate", "checkpoint_path"}
    differences = {
        key: [value, vars(config).get(key)] for key, value in semantic_fields.items()
        if key not in allowed and value != vars(config).get(key)
    }
    if differences:
        raise ValueError("Imported configuration changed: " + json.dumps(differences))
    print(json.dumps({
        "mode": options.mode, "source_run": str(run), "map": map_name,
        "comm_backbone": config.comm_backbone,
        "attack_scenario": config.attack_scenario, "eval_scenario": config.eval_scenario,
        "td_lambda": config.td_lambda, "grad_norm_clip": config.grad_norm_clip,
        "t_max": config.t_max, "checkpoint_path": config.checkpoint_path,
        "schedule_at_1m": schedule(config, 1000000), "config_differences": differences,
        "training_starts_from_scratch": options.mode == "train",
    }, sort_keys=True), flush=True)
    if options.mode == "inspect":
        return
    if options.output is None:
        parser.error("--output is required for train and frozen modes")
    output = options.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Refusing to overwrite " + str(output))
    environment = os.environ.copy()
    environment.setdefault("SC2PATH", "/home/jiejie/StarCraftII")
    environment.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    command = [
        sys.executable, str(ROOT / "tools/run_vita_qmix.py"),
        "--method", "vita_qmix", "--map", map_name, "--output", str(output),
        "--overrides", json.dumps(overrides),
    ]
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


if __name__ == "__main__":
    main()
