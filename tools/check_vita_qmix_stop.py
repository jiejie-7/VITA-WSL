#!/usr/bin/env python3
"""Bounded integration check for stopping an explicitly identified Clean run."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import time


def read_rows(output):
    text = (output / "metrics.jsonl").read_text()
    # Ignore a concurrently written, incomplete final record.
    return [json.loads(line) for line in text.rsplit("\n", 1)[0].splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--minimum-steps", type=int, default=100000)
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    options = parser.parse_args()
    output = options.output.resolve()
    command = Path(f"/proc/{options.pid}/cmdline")
    config = json.loads((output / "effective_config.json").read_text())
    assert config["attack_scenario"] == config["eval_scenario"] == "clean"
    assert config["test_nepisode"] == 32 and config["test_interval"] == 10000
    assert options.minimum_steps > 0 and config["t_max"] > options.minimum_steps
    assert str(output).encode() in command.read_bytes(), "PID is not the requested run"
    deadline = time.monotonic() + options.timeout_seconds
    while time.monotonic() < deadline:
        assert not (output / "FAILED").exists(), "Training failed; do not restart automatically"
        assert command.exists(), "Training exited before the requested controlled stop"
        rows = read_rows(output)
        collections = [row for row in rows if row["type"] == "collection"]
        if collections and collections[-1]["t_env"] >= options.minimum_steps:
            assert str(output).encode() in command.read_bytes(), "PID identity changed"
            os.kill(options.pid, signal.SIGTERM)
            break
        time.sleep(5)
    else:
        raise TimeoutError("Step threshold not reached; run left untouched")
    deadline = time.monotonic() + 120
    while command.exists() and time.monotonic() < deadline:
        time.sleep(1)
    assert not command.exists(), "Stopped process did not exit within 120 seconds"
    assert (output / "STOPPED").exists()
    assert not (output / "FAILED").exists() and not (output / "COMPLETE").exists()
    rows = read_rows(output)
    collections = [row for row in rows if row["type"] == "collection"]
    evaluations = [row for row in rows if row["type"] == "evaluation"]
    stopped = [row for row in rows if row["type"] == "stopped"]
    assert len(stopped) == 1 and stopped[0]["signal"] == "SIGTERM"
    assert stopped[0]["t_env"] >= options.minimum_steps and stopped[0]["updates"] > 0
    for row in collections + evaluations:
        assert row["node_edges"] == row["drop_edges"] == row["corrupt_edges"] == 0
    for row in evaluations:
        assert row["episodes"] == 32
    for row in collections:
        assert row["clean_episodes"] == config["batch_size_run"]
        for key in ("loss", "loss_td", "loss_auxiliary", "grad_norm"):
            if key in row:
                assert math.isfinite(row[key]), f"Non-finite {key}"
    checkpoint = Path(stopped[0]["checkpoint"])
    for name in ("agent.th", "mixer.th", "opt.th", "target_agent.th", "target_mixer.th"):
        assert (checkpoint / name).stat().st_size > 0, f"Missing or empty {name}"
    state = json.loads((checkpoint / "training_state.json").read_text())
    assert state["strict_resume"] is False and state["t_env"] == stopped[0]["t_env"]
    assert state["updates"] == stopped[0]["updates"]
    report = dict(status="PASS", t_env=state["t_env"], updates=state["updates"],
                  checkpoint=str(checkpoint), strict_resume=False,
                  evaluations=len(evaluations), test_nepisode=32, test_interval=10000,
                  last_fps=collections[-1]["fps"], peak_cuda_mb=collections[-1]["peak_cuda_mb"],
                  train_attack_edges=0, eval_attack_edges=0)
    (output / "stop_validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
