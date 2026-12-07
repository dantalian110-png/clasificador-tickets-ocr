import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CURRENT_AUDIT_SCRIPT = PROJECT_ROOT / "scripts" / "audit_v1.py"


class AuditImportTests(unittest.TestCase):
    def test_import_is_safe_without_dataset_environment_variable(self):
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as temporary:
            sandbox = Path(temporary)
            module_dir = sandbox / "modules"
            module_dir.mkdir()
            shutil.copy2(CURRENT_AUDIT_SCRIPT, module_dir / "audit_v1.py")

            env = os.environ.copy()
            env.pop("SROIE_ROOT", None)
            env["PYTHONPATH"] = str(module_dir)
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            proc = subprocess.run(
                [sys.executable, "-c", "import audit_v1"],
                cwd=sandbox,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            generated = sorted(
                str(path.relative_to(sandbox))
                for path in (sandbox / "outputs").rglob("*")
                if path.is_file()
            ) if (sandbox / "outputs").exists() else []

            self.assertEqual(
                proc.returncode, 0,
                f"import stderr:\n{proc.stderr}\nimport stdout:\n{proc.stdout}",
            )
            self.assertEqual(
                generated, [],
                f"import created files: {generated}\nimport stdout:\n{proc.stdout}",
            )


if __name__ == "__main__":
    unittest.main()
