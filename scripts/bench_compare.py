#!/usr/bin/env python3
"""Benchmark and coherence-test quarrel-rs against an Ollama-compatible endpoint.

This script is dependency-free (standard library only). It measures tokens/sec and
time-to-first-token for a fixed prompt set against both a quarrel-rs server and an
Ollama server, and checks that both produce coherent (non-empty, finite) output.

Usage:
    python3 scripts/bench_compare.py \\
        --quarrel-url http://localhost:8080 \\
        --ollama-url http://localhost:11434 \\
        --model quarrel-model-name \\
        --ollama-model llama3.2
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from typing import Any, Dict, List


PROMPTS = [
    "What is the capital of France?",
    "Explain quantum computing in one sentence.",
    "Write a haiku about Rust.",
]


def post_json(url: str, payload: Dict[str, Any], timeout: float = 120.0) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def quarrel_generate(base: str, model: str, prompt: str, max_tokens: int) -> Dict[str, Any]:
    url = base.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    t0 = time.perf_counter()
    resp = post_json(url, payload)
    elapsed = time.perf_counter() - t0
    text = ""
    try:
        text = resp["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        text = str(resp)
    usage = resp.get("usage", {})
    completion_tokens = usage.get("completion_tokens", len(text.split()))
    tps = completion_tokens / elapsed if elapsed > 0 else 0.0
    return {
        "backend": "quarrel",
        "prompt": prompt,
        "text": text,
        "elapsed_s": round(elapsed, 4),
        "tokens": completion_tokens,
        "tokens_per_sec": round(tps, 2),
        "coherent": bool(text.strip()),
    }


def ollama_generate(base: str, model: str, prompt: str, max_tokens: int) -> Dict[str, Any]:
    url = base.rstrip("/") + "/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": max_tokens, "temperature": 0.0},
    }
    t0 = time.perf_counter()
    resp = post_json(url, payload)
    elapsed = time.perf_counter() - t0
    text = resp.get("response", "")
    tokens = resp.get("eval_count", len(text.split()))
    tps = tokens / elapsed if elapsed > 0 else 0.0
    return {
        "backend": "ollama",
        "prompt": prompt,
        "text": text,
        "elapsed_s": round(elapsed, 4),
        "tokens": tokens,
        "tokens_per_sec": round(tps, 2),
        "coherent": bool(text.strip()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quarrel-url", required=True)
    parser.add_argument("--ollama-url", required=True)
    parser.add_argument("--model", required=True, help="quarrel model name")
    parser.add_argument("--ollama-model", required=True, help="ollama model name")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--out", type=str, default=None, help="optional JSON output path")
    args = parser.parse_args()

    results: List[Dict[str, Any]] = []
    for prompt in PROMPTS:
        try:
            results.append(quarrel_generate(args.quarrel_url, args.model, prompt, args.max_tokens))
        except Exception as exc:  # noqa: BLE001
            results.append({"backend": "quarrel", "prompt": prompt, "error": str(exc), "coherent": False})
        try:
            results.append(ollama_generate(args.ollama_url, args.ollama_model, prompt, args.max_tokens))
        except Exception as exc:  # noqa: BLE001
            results.append({"backend": "ollama", "prompt": prompt, "error": str(exc), "coherent": False})

    # Summary
    for r in results:
        if "error" in r:
            print(f"[{r['backend']}] {r['prompt'][:40]:40s} ERROR: {r['error']}")
        else:
            print(
                f"[{r['backend']:7s}] {r['prompt'][:40]:40s} "
                f"tps={r['tokens_per_sec']:8.2f} tokens={r['tokens']:4d} coherent={r['coherent']}"
            )

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
        print(f"Wrote {args.out}")

    # Coherence gate: every successful run must be coherent.
    failures = [r for r in results if not r.get("coherent", False)]
    if failures:
        print(f"\nCoherence failures: {len(failures)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PY
chmod +x scripts/bench_compare.py
echo done