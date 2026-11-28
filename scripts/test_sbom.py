import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "sbom.py"


class TestSbom(unittest.TestCase):
    def test_generates_valid_cyclonedx(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sbom.json"
            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--output", str(out)],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(out.read_text())
            self.assertEqual(data["bomFormat"], "CycloneDX")
            self.assertEqual(data["specVersion"], "1.5")
            self.assertIsInstance(data["components"], list)
            self.assertGreater(len(data["components"]), 0)
            for component in data["components"]:
                self.assertEqual(component["type"], "library")
                self.assertIn("name", component)
                self.assertIn("version", component)
                self.assertTrue(component["purl"].startswith("pkg:cargo/"))

    def test_stdout_mode(self):
        result = subprocess.run(
            [sys.executable, str(SCRIPT)],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data["bomFormat"], "CycloneDX")


if __name__ == "__main__":
    unittest.main()
