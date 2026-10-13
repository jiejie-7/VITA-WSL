#!/usr/bin/env python3
"""One disposable full-module update under an external CUDA allocation budget."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_vita_qmix_active_replay import check_map


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-run", type=Path, required=True)
    parser.add_argument("--map", choices=("MMM2", "1o_2r_vs_4r"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-stride", type=int, default=1)
    options = parser.parse_args()
    if options.output.exists():
        raise FileExistsError(options.output)
    options.output.mkdir(parents=True)
    torch.set_num_threads(1)
    report = check_map(options.map, options.training_run.parent, options.output,
                       training_run=options.training_run,
                       config_overrides={"activation_checkpoint_stride": options.checkpoint_stride})
    report["activation_checkpoint_stride"] = options.checkpoint_stride
    (options.output / "summary.json").write_text(json.dumps(report, indent=2))
    (options.output / "COMPLETE").write_text("Disposable full-module update passed; no training weights changed\n")
    print("PASS " + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
