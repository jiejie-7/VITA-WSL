"""Use the ordinary WSL VITA entry with an explicit, bounded CUDA allocation."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / 'external/on-policy', ROOT, ROOT / 'src', ROOT / 'external/pymarl2/src'):
    sys.path.insert(0, str(path))
os.environ.setdefault('SC2PATH', '/home/jiejie/StarCraftII')
from vita_qmix.bootstrap import pin_namespaces
pin_namespaces(ROOT)

if __name__ == '__main__':
    import json
    import torch
    from vita_qmix.main import main
    values = json.loads(sys.argv[sys.argv.index('--overrides') + 1])
    if values.get('use_cuda', True):
        torch.cuda.set_per_process_memory_fraction(.90)
    main()
