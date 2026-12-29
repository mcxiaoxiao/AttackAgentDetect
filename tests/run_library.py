"""Run the distributable library suite, independently of research archives."""
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
if "--installed" in sys.argv:
    import attackagent
    if Path(attackagent.__file__).resolve().is_relative_to(ROOT):
        raise RuntimeError("installed-package tests imported the source checkout")
    print(f"Testing installed package at {attackagent.__file__}")
else:
    sys.path.insert(0, str(ROOT))
NAMES = ("auditd", "behavior_profiles", "bst_package", "fingerprint_v2",
         "jsonl_cli", "prototype", "public_api", "release_api", "reproducibility")
suite = unittest.TestSuite()
for name in NAMES:
    suite.addTests(unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern=f"test_{name}.py"))
raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
