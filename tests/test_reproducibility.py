"""Check that hash randomization cannot change fingerprint measurements."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import attackagent


class ReproducibilityTests(unittest.TestCase):
    def test_fingerprint_is_identical_across_hash_seeds(self):
        package_root = str(Path(attackagent.__file__).resolve().parent.parent)
        program = """
import json
from collections import Counter
from attackagent.fingerprint_v2 import _jsd
from attackagent import extract_bst
left = Counter(dict(zip('abcdefghij', (15, 8, 16, 11, 4, 12, 0, 11, 15, 8))))
right = Counter(dict(zip('abcdefghij', (14, 19, 7, 17, 0, 19, 4, 14, 11, 5))))
commands = ('ls', 'cat', 'pwd', 'curl', 'grep', 'find', 'wget', 'python') * 4
print(json.dumps([_jsd(left, right).hex(), extract_bst(commands).to_dict()], sort_keys=True))
"""
        outputs = []
        with tempfile.TemporaryDirectory() as directory:
            for seed in (1, 7, 123, 777):
                env = dict(os.environ, PYTHONHASHSEED=str(seed), PYTHONPATH=package_root)
                outputs.append(subprocess.check_output(
                    [sys.executable, "-c", program], cwd=directory, env=env, text=True
                ))
        self.assertTrue(all(value == outputs[0] for value in outputs[1:]))


if __name__ == "__main__":
    unittest.main()
