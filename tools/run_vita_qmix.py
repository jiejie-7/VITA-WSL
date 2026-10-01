#!/usr/bin/env python3
"""Isolate pinned PyMARL2 imports from NDQ and other external checkouts."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT / "external/on-policy", ROOT, ROOT / "src", ROOT / "external/pymarl2/src"):
    sys.path.insert(0, str(entry))
os.environ.setdefault("SC2PATH", "/home/jiejie/StarCraftII")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

if __name__ == "__main__":
    from vita_qmix.bootstrap import pin_namespaces
    pin_namespaces(ROOT)
    from vita_qmix.main import main
    main()
