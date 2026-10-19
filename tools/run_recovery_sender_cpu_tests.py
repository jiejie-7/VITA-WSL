"""Run current and compatibility tests with the historical source as an explicit oracle."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / 'external/on-policy', ROOT, ROOT / 'src', ROOT / 'external/pymarl2/src'):
    sys.path.insert(0, str(path))
from vita_qmix.bootstrap import pin_namespaces
pin_namespaces(ROOT)

os.environ['VITA_ABLATION_BEFORE_SOURCE'] = '/home/jiejie/VITA/.worktrees/source-conditioned-recovery/src/vita_qmix'
suite = unittest.TestSuite()
for index, name in enumerate((
        'tests/test_trust_conditioned_message_recovery.py',
        'tools/test_vita_qmix_native_attention.py',
        'tools/test_vita_qmix_module_ablations.py',
        'tests/test_vita_qmix_backbone.py',
        'tools/test_vita_recovery_sender.py')):
    spec = importlib.util.spec_from_file_location('sender_regression_' + str(index), ROOT / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
result = unittest.TextTestRunner(verbosity=2).run(suite)
print(json.dumps(dict(tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                      status='PASS' if result.wasSuccessful() else 'FAIL')))
raise SystemExit(not result.wasSuccessful())
