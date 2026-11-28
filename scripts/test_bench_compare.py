import http.server
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "bench_compare.py"
sys.path.insert(0, str(ROOT / "scripts"))
import bench_compare  # noqa: E402


class _MockHandler(http.server.BaseHTTPRequestHandler):
    empty_mode = False
    divergent_mode = False
    quarrel_delay_s = 0.0

    def log_message(self, format, *args):  # noqa: A002
        return

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        if self.path == "/v1/chat/completions":
            prompt = body["messages"][0]["content"]
            if self.quarrel_delay_s > 0:
                time.sleep(self.quarrel_delay_s)
            if self.empty_mode:
                content = ""
            elif self.divergent_mode:
                content = "completely unrelated zzz qqq"
            else:
                content = f"Answer to {prompt}"
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for token in content.split():
                    chunk = {"choices": [{"delta": {"content": token + " "}}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            payload = {
                "choices": [{"message": {"content": content}}],
                "usage": {"completion_tokens": 5},
            }
        elif self.path == "/api/generate":
            text = "" if self.empty_mode else f"Ollama answer to {body['prompt']}"
            payload = {"response": text, "eval_count": 4}
        elif self.path == "/api/chat":
            prompt = body["messages"][0]["content"]
            text = "" if self.empty_mode else f"Answer to {prompt}"
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                words = text.split()
                for word in words:
                    line = {"message": {"role": "assistant", "content": word + " "}, "done": False}
                    self.wfile.write((json.dumps(line) + "\n").encode("utf-8"))
                    self.wfile.flush()
                done = {
                    "message": {"role": "assistant", "content": ""},
                    "done": True,
                    "eval_count": len(words),
                    "eval_duration": 10_000_000,
                }
                self.wfile.write((json.dumps(done) + "\n").encode("utf-8"))
                self.wfile.flush()
                return
            payload = {"message": {"role": "assistant", "content": text}, "eval_count": 4}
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
        _MockHandler.divergent_mode = False
        _MockHandler.quarrel_delay_s = 0.0

    def test_help(self):
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("quarrel", result.stdout.lower())
        self.assertIn("--stream", result.stdout)
        self.assertIn("--max-slowdown-pct", result.stdout)
        self.assertIn("--min-parity", result.stdout)

    def test_py_compile(self):
        result = subprocess.run(
            [sys.executable, "-m", "py_compile", str(SCRIPT)],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_coherence_parity_scoring(self):
        exact = bench_compare.coherence_parity(
            "The capital of France is Paris.", "The capital of France is Paris.\n"
        )
        self.assertTrue(exact["exact_normalized"])
        self.assertEqual(exact["score"], 1.0)

        prefix = bench_compare.coherence_parity(
            "Quantum computing uses qubits.",
            "Quantum computing uses qubits for fast math.",
        )
        self.assertEqual(prefix["prefix_ratio"], 1.0)
        self.assertEqual(prefix["score"], 1.0)

        unrelated = bench_compare.coherence_parity("alpha beta", "gamma delta")
        self.assertEqual(unrelated["score"], 0.0)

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

        qs = bench_compare.quarrel_generate_stream(self.base_url, "m", "hello world", 16)
        self.assertTrue(qs["coherent"])
        self.assertIn("ttft_ms", qs)
        self.assertGreater(qs["decode_tokens_per_sec"], 0.0)

        os_res = bench_compare.ollama_chat_stream(self.base_url, "m", "hello world", 16)
        self.assertTrue(os_res["coherent"])
        self.assertIn("ttft_ms", os_res)
        self.assertIn("server_decode_tps", os_res)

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

    def test_stream_parity_and_slowdown_gates(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary_path = Path(tmp) / "summary.json"
            ok = subprocess.run(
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
                    "--stream",
                    "--warmup",
                    "1",
                    "--iterations",
                    "2",
                    "--min-parity",
                    "0.95",
                    "--summary-out",
                    str(summary_path),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["mean_coherence_parity"], 1.0)
            self.assertIsNotNone(summary["quarrel_mean_ttft_ms"])

        # Divergent outputs trip --min-parity.
        _MockHandler.divergent_mode = True
        parity_fail = subprocess.run(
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
                "--stream",
                "--min-parity",
                "0.8",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(parity_fail.returncode, 1)
        self.assertIn("Coherence parity gate failed", parity_fail.stdout)

        # Artificial latency trips --max-slowdown-pct.
        _MockHandler.divergent_mode = False
        _MockHandler.quarrel_delay_s = 0.05
        perf_fail = subprocess.run(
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
                "--stream",
                "--max-slowdown-pct",
                "20",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(perf_fail.returncode, 1)
        self.assertIn("Performance gate failed", perf_fail.stdout)


if __name__ == "__main__":
    unittest.main()
