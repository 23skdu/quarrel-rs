"""Unit tests for scripts/longbow_parity.py and scripts/longbow_integration.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import longbow_integration  # noqa: E402
import longbow_parity  # noqa: E402


class LongbowParityTests(unittest.TestCase):
    def test_committed_turboquant_fixture_matches_python_codec(self) -> None:
        fixture_path = (
            SCRIPTS_DIR.parent
            / "crates"
            / "quarrel-flight"
            / "tests"
            / "fixtures"
            / "turboquant_parity.json"
        )
        rows = longbow_parity.verify_turboquant_fixture(fixture_path)
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(row["digest_match"] for row in rows))

    def test_ranking_comparison_detects_pass_and_failure(self) -> None:
        baseline = [(i, 1.0 - i * 0.05) for i in range(10)]
        good = [(i, 1.0 - i * 0.05 + 1e-4) for i in range(10)]
        bad = [(i + 50, 0.1) for i in range(10)]

        ok = longbow_parity.compare_rankings(baseline, good, k=10)
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["recall_at_k"], 1.0)

        fail = longbow_parity.compare_rankings(baseline, bad, k=10)
        self.assertFalse(fail["passed"])
        self.assertEqual(fail["recall_at_k"], 0.0)

    def test_offline_self_check_cli_and_markdown_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "parity.md"
            rc = longbow_parity.main(
                ["--offline-self-check", "--markdown-out", str(out_path)]
            )
            self.assertEqual(rc, 0)
            content = out_path.read_text(encoding="utf-8")
            self.assertIn("TurboQuant Codec Parity", content)
            self.assertIn("dim768_bits8", content)

    def test_external_longbow_results_file_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            results_path = Path(tmpdir) / "results.json"
            sample = {
                "384": {
                    "baseline": [{"id": i, "score": 1.0 - i * 0.01} for i in range(10)],
                    "longbow": [{"id": i, "score": 1.0 - i * 0.01} for i in range(10)],
                }
            }
            results_path.write_text(json.dumps(sample), encoding="utf-8")
            rc = longbow_parity.main(["--longbow-results", str(results_path)])
            self.assertEqual(rc, 0)


class LongbowIntegrationTests(unittest.TestCase):
    def test_skips_cleanly_when_endpoint_absent(self) -> None:
        with patch.dict("os.environ", {"QUARREL_LONGBOW_ENDPOINT": ""}, clear=False):
            rc = longbow_integration.main([])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
