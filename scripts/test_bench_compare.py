import http.server
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "bench_compare.py"
sys.path.insert(0, str(ROOT / "scripts"))
import bench_compare  # noqa: E402


class _MockHandler(http.server.BaseHTTPRequestHandler):
    empty_mode = False

    def log_message(self, format, *args):  # noqa: A002
        return

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        if self.path == "/v1/chat/completions":
            content = "" if self.empty_mode else f"Answer to {body['messages'][0]['content']}"
            payload = {
                "choices": [{"message": {"content": content}}],
                "usage": {"completion_tokens": 5},
            }
        elif self.path == "/api/generate":
            text = "" if self.empty_mode else f"Ollama answer to {body['prompt']}"
            payload = {"response": text, "eval_count": 4}
        else:
            self.send_response(404)
            self.end_headers()
            return
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class TestBenchCompare(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        _MockHandler.empty_mode = False

    def test_help(self):
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("quarrel", result.stdout.lower())

    def test_py_compile(self):
        result = subprocess.run(
            [sys.executable, "-m", "py_compile", str(SCRIPT)],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_quarrel_and_ollama_generate_against_mock_server(self):
        q = bench_compare.quarrel_generate(self.base_url, "m", "hello", 16)
        self.assertEqual(q["backend"], "quarrel")
        self.assertTrue(q["coherent"])
        self.assertEqual(q["tokens"], 5)
        self.assertGreater(q["tokens_per_sec"], 0.0)

        o = bench_compare.ollama_generate(self.base_url, "m", "hello", 16)
        self.assertEqual(o["backend"], "ollama")
        self.assertTrue(o["coherent"])
        self.assertEqual(o["tokens"], 4)
        self.assertGreater(o["tokens_per_sec"], 0.0)

    def test_cli_end_to_end_and_coherence_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "compare.json"
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--quarrel-url",
                    self.base_url,
                    "--ollama-url",
                    self.base_url,
                    "--model",
                    "test-q",
                    "--ollama-model",
                    "test-o",
                    "--max-tokens",
                    "8",
                    "--out",
                    str(out_path),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            data = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(len(data), len(bench_compare.PROMPTS) * 2)
            self.assertTrue(all(item["coherent"] for item in data))

        # Empty output must trip the coherence gate (non-zero exit).
        _MockHandler.empty_mode = True
        fail = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--quarrel-url",
                self.base_url,
                "--ollama-url",
                self.base_url,
                "--model",
                "test-q",
                "--ollama-model",
                "test-o",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(fail.returncode, 1)
        self.assertIn("Coherence failures", fail.stdout)


if __name__ == "__main__":
    unittest.main()
