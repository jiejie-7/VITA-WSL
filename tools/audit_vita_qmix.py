#!/usr/bin/env python3
"""Read-only evidence snapshot of the WSL source and isolated implementation."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("/home/jiejie/VITA/.worktrees/mixed-adaptive-safe-speed")
REFERENCE = Path("/home/jiejie/VITA/paper-runs/main/MMM2/VITA_RNN/matched_random_only_5p6032m/seed1/vita")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    def git(path, *command):
        return subprocess.check_output(["git", "-C", str(path), *command], text=True).strip()
    parsed = json.loads((REFERENCE / "args.json").read_text())["parsed"]
    baseline_files = ("src/vita/agent.py", "src/robust_comm_attack/protocol.py",
                      "external/on-policy/onpolicy/runner/shared/smac_runner.py",
                      "external/on-policy/onpolicy/algorithms/r_vita/algorithm/rVITAPolicy.py",
                      "external/on-policy/onpolicy/algorithms/r_vita/r_vita.py")
    hashes = {file: hashlib.sha256((SOURCE / file).read_bytes()).hexdigest() for file in baseline_files}
    process = subprocess.run(["pgrep", "-af", "/home/jiejie/VITA/external/NDQ/src/main.py"],
                             text=True, capture_output=True, check=False).stdout.splitlines()
    report = dict(source_path=str(SOURCE), source_branch=git(SOURCE, "branch", "--show-current"),
                  source_sha=git(SOURCE, "rev-parse", "HEAD"), source_status=git(SOURCE, "status", "--short"),
                  target_path=str(ROOT), target_branch=git(ROOT, "branch", "--show-current"),
                  target_sha=git(ROOT, "rev-parse", "HEAD"), target_status=git(ROOT, "status", "--short"),
                  protected_root_status=git("/home/jiejie/VITA", "status", "--short"),
                  ndq_process_commands=process, reference_args_path=str(REFERENCE / "args.json"),
                  reference_config_path=str(REFERENCE / "config.yaml"),
                  parsed_reference_args=parsed, source_hashes=hashes,
                  python=sys.version, executable=sys.executable,
                  package_versions={name: version(name) for name in ("torch", "numpy", "smac", "pysc2", "protobuf", "gym", "PyYAML")},
                  maps={name: str(Path("/home/jiejie/StarCraftII/Maps/SMAC_Maps") / f"{name}.SC2Map")
                        for name in ("MMM2", "1o_2r_vs_4r")})
    if report["source_sha"] != "9c9aa27dc677328b2792bc957493fa13e0249ae0" or report["source_status"]:
        raise RuntimeError("Authoritative source changed; inspect instead of silently refreshing the reference")
    if report["target_branch"] != "vita/qmix-backbone":
        raise RuntimeError("Wrong target worktree")
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("source_branch", "source_sha", "source_status", "target_branch", "package_versions")}, indent=2))


if __name__ == "__main__":
    main()
