import os
from pathlib import Path
import subprocess
import sys
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BUILDER = PROJECT_ROOT / "scripts" / "build_train_table.py"


class BuildTrainTableConfigTests(unittest.TestCase):
    def test_missing_sroie_root_exits_with_helpful_stderr(self):
        env = os.environ.copy()
        env.pop("SROIE_ROOT", None)
        proc = subprocess.run(
            [sys.executable, str(BUILDER)],
            cwd=PROJECT_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("SROIE_ROOT no está definida", proc.stderr)


if __name__ == "__main__":
    unittest.main()
