#!/usr/bin/env python3
"""Benchmark and coherence-test quarrel-rs against an Ollama-compatible endpoint.

This script is dependency-free (standard library only). It measures decode
tokens/sec, wall tokens/sec, and (with ``--stream``) true time-to-first-token
(TTFT) for a fixed prompt set against both a quarrel-rs server and an Ollama
server, checks coherence, and optionally enforces P10-02 (performance parity
within 20 %) and P10-03 (greedy coherence parity) release gates.

Usage:
    python3 scripts/bench_compare.py \\
        --quarrel-url http://127.0.0.1:8080 \\
        --ollama-url http://127.0.0.1:11434 \\
        --model gemma-3-270m-it-q4_k_m \\
        --ollama-model gemma3-270m-q4km \\
        --stream --warmup 1 --iterations 3 \\
        --max-slowdown-pct 20 --min-parity 0.60
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
import urllib.request
from typing import Any, Dict, List, Optional


PROMPTS = [
    "What is the capital of France?",
    "Explain quantum computing in one sentence.",
    "Write a haiku about Rust.",
]

_WORD_RE = re.compile(r"[a-z0-9]+")


def post_json(url: str, payload: Dict[str, Any], timeout: float = 120.0) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _compute_rates(tokens: int, elapsed: float, ttft: Optional[float]) -> Dict[str, Any]:
    wall_tps = tokens / elapsed if elapsed > 0 else 0.0
    if ttft is not None and tokens > 1:
        decode_s = max(elapsed - ttft, 1e-6)
        decode_tps = (tokens - 1) / decode_s
    else:
        decode_tps = wall_tps
    out: Dict[str, Any] = {
        "elapsed_s": round(elapsed, 4),
        "tokens": tokens,
        "tokens_per_sec": round(wall_tps, 2),
        "decode_tokens_per_sec": round(decode_tps, 2),
    }
    if ttft is not None:
        out["ttft_ms"] = round(ttft * 1000.0, 2)
    return out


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
    try:
        text = resp["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        text = str(resp)
    usage = resp.get("usage", {})
    completion_tokens = usage.get("completion_tokens", len(text.split()))
    result = {
        "backend": "quarrel",
        "prompt": prompt,
        "text": text,
        "coherent": bool(text.strip()),
    }
    result.update(_compute_rates(completion_tokens, elapsed, None))
    return result


def quarrel_generate_stream(
    base: str, model: str, prompt: str, max_tokens: int, timeout: float = 120.0
) -> Dict[str, Any]:
    url = base.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft: Optional[float] = None
    chunks: List[str] = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            choices = obj.get("choices") or []
            if not choices:
                continue
            piece = choices[0].get("delta", {}).get("content")
            if piece:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                chunks.append(piece)
    elapsed = time.perf_counter() - t0
    if ttft is None:
        ttft = elapsed
    text = "".join(chunks)
    tokens = len(chunks)
    result = {
        "backend": "quarrel",
        "prompt": prompt,
        "text": text,
        "coherent": bool(text.strip()),
    }
    result.update(_compute_rates(tokens, elapsed, ttft))
    return result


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
    result = {
        "backend": "ollama",
        "prompt": prompt,
        "text": text,
        "coherent": bool(text.strip()),
    }
    result.update(_compute_rates(tokens, elapsed, None))
    return result


def ollama_chat_stream(
    base: str, model: str, prompt: str, max_tokens: int, timeout: float = 120.0
) -> Dict[str, Any]:
    url = base.rstrip("/") + "/api/chat"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "options": {"num_predict": max_tokens, "temperature": 0.0},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft: Optional[float] = None
    chunks: List[str] = []
    eval_count: Optional[int] = None
    eval_duration_ns: Optional[int] = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            obj = json.loads(line)
            piece = obj.get("message", {}).get("content", "")
            if piece:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                chunks.append(piece)
            if obj.get("done"):
                eval_count = obj.get("eval_count")
                eval_duration_ns = obj.get("eval_duration")
                break
    elapsed = time.perf_counter() - t0
    if ttft is None:
        ttft = elapsed
    text = "".join(chunks)
    tokens = eval_count if isinstance(eval_count, int) and eval_count > 0 else len(chunks)
    result = {
        "backend": "ollama",
        "prompt": prompt,
        "text": text,
        "coherent": bool(text.strip()),
    }
    result.update(_compute_rates(tokens, elapsed, ttft))
    if isinstance(eval_duration_ns, int) and eval_duration_ns > 0 and tokens > 0:
        result["server_decode_tps"] = round(tokens / (eval_duration_ns / 1e9), 2)
    return result


def _normalize_words(text: str) -> List[str]:
    return _WORD_RE.findall(text.lower())


def coherence_parity(quarrel_text: str, ollama_text: str) -> Dict[str, Any]:
    """Compare greedy outputs from quarrel-rs and Ollama on the same prompt."""
    q_words = _normalize_words(quarrel_text)
    o_words = _normalize_words(ollama_text)
    if not q_words or not o_words:
        return {
            "exact_normalized": False,
            "prefix_ratio": 0.0,
            "overlap_coeff": 0.0,
            "score": 0.0,
        }
    exact = q_words == o_words
    common_prefix = 0
    for qw, ow in zip(q_words, o_words):
        if qw == ow:
            common_prefix += 1
        else:
            break
    shortest = min(len(q_words), len(o_words))
    prefix_ratio = common_prefix / shortest
    q_set, o_set = set(q_words), set(o_words)
    overlap_coeff = len(q_set & o_set) / max(1, min(len(q_set), len(o_set)))
    score = max(prefix_ratio, overlap_coeff)
    return {
        "exact_normalized": exact,
        "prefix_ratio": round(prefix_ratio, 4),
        "overlap_coeff": round(overlap_coeff, 4),
        "score": round(score, 4),
    }


def _aggregate_runs(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    if len(runs) == 1:
        return runs[0]
    base = dict(runs[0])
    base["elapsed_s"] = round(statistics.median(r["elapsed_s"] for r in runs), 4)
    base["tokens_per_sec"] = round(statistics.median(r["tokens_per_sec"] for r in runs), 2)
    base["decode_tokens_per_sec"] = round(
        statistics.median(r["decode_tokens_per_sec"] for r in runs), 2
    )
    if all("ttft_ms" in r for r in runs):
        base["ttft_ms"] = round(statistics.median(r["ttft_ms"] for r in runs), 2)
    if all("server_decode_tps" in r for r in runs):
        base["server_decode_tps"] = round(
            statistics.median(r["server_decode_tps"] for r in runs), 2
        )
    base["iterations"] = len(runs)
    return base


def _run_prompt(
    fn: Any, base: str, model: str, prompt: str, max_tokens: int, iterations: int
) -> Dict[str, Any]:
    samples = [fn(base, model, prompt, max_tokens) for _ in range(iterations)]
    return _aggregate_runs(samples)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quarrel-url", required=True)
    parser.add_argument("--ollama-url", required=True)
    parser.add_argument("--model", required=True, help="quarrel model name")
    parser.add_argument("--ollama-model", required=True, help="ollama model name")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument(
        "--stream",
        action="store_true",
        help="use streaming endpoints (/v1/chat/completions SSE & /api/chat NDJSON) to measure TTFT and decode tok/s",
    )
    parser.add_argument("--warmup", type=int, default=0, help="warmup requests per backend before timing")
    parser.add_argument("--iterations", type=int, default=1, help="measured iterations per prompt (median reported)")
    parser.add_argument(
        "--max-slowdown-pct",
        type=float,
        default=None,
        help="P10-02 gate: fail if quarrel-rs decode tok/s or TTFT lags Ollama by more than this percentage",
    )
    parser.add_argument(
        "--min-parity",
        type=float,
        default=None,
        help="P10-03 gate: fail if mean greedy coherence parity score vs Ollama is below this threshold [0..1]",
    )
    parser.add_argument("--out", type=str, default=None, help="optional JSON results output path")
    parser.add_argument("--summary-out", type=str, default=None, help="optional JSON summary output path")
    args = parser.parse_args()

    iterations = max(1, args.iterations)
    q_fn = quarrel_generate_stream if args.stream else quarrel_generate
    o_fn = ollama_chat_stream if args.stream else ollama_generate

    for _ in range(max(0, args.warmup)):
        try:
            q_fn(args.quarrel_url, args.model, "Hello", 8)
        except Exception:  # noqa: BLE001
            pass
        try:
            o_fn(args.ollama_url, args.ollama_model, "Hello", 8)
        except Exception:  # noqa: BLE001
            pass

    results: List[Dict[str, Any]] = []
    q_by_prompt: Dict[str, Dict[str, Any]] = {}
    o_by_prompt: Dict[str, Dict[str, Any]] = {}
    for prompt in PROMPTS:
        try:
            q_res = _run_prompt(q_fn, args.quarrel_url, args.model, prompt, args.max_tokens, iterations)
            results.append(q_res)
            q_by_prompt[prompt] = q_res
        except Exception as exc:  # noqa: BLE001
            results.append({"backend": "quarrel", "prompt": prompt, "error": str(exc), "coherent": False})
        try:
            o_res = _run_prompt(o_fn, args.ollama_url, args.ollama_model, prompt, args.max_tokens, iterations)
            results.append(o_res)
            o_by_prompt[prompt] = o_res
        except Exception as exc:  # noqa: BLE001
            results.append({"backend": "ollama", "prompt": prompt, "error": str(exc), "coherent": False})

    for r in results:
        if "error" in r:
            print(f"[{r['backend']}] {r['prompt'][:40]:40s} ERROR: {r['error']}")
        else:
            ttft_part = f" ttft={r['ttft_ms']:6.2f}ms" if "ttft_ms" in r else ""
            print(
                f"[{r['backend']:7s}] {r['prompt'][:40]:40s} "
                f"decode_tps={r['decode_tokens_per_sec']:7.2f} "
                f"wall_tps={r['tokens_per_sec']:7.2f}{ttft_part} "
                f"tokens={r['tokens']:4d} coherent={r['coherent']}"
            )

    parity_rows: List[Dict[str, Any]] = []
    for prompt in PROMPTS:
        if prompt in q_by_prompt and prompt in o_by_prompt:
            p = coherence_parity(q_by_prompt[prompt]["text"], o_by_prompt[prompt]["text"])
            parity_rows.append({"prompt": prompt, **p})

    q_ok = [r for r in q_by_prompt.values() if r.get("coherent")]
    o_ok = [r for r in o_by_prompt.values() if r.get("coherent")]
    q_mean_decode = statistics.mean(r["decode_tokens_per_sec"] for r in q_ok) if q_ok else 0.0
    o_mean_decode = statistics.mean(r["decode_tokens_per_sec"] for r in o_ok) if o_ok else 0.0
    q_mean_ttft = (
        statistics.mean(r["ttft_ms"] for r in q_ok) if q_ok and all("ttft_ms" in r for r in q_ok) else None
    )
    o_mean_ttft = (
        statistics.mean(r["ttft_ms"] for r in o_ok) if o_ok and all("ttft_ms" in r for r in o_ok) else None
    )
    mean_parity = statistics.mean(p["score"] for p in parity_rows) if parity_rows else 0.0

    summary: Dict[str, Any] = {
        "quarrel_model": args.model,
        "ollama_model": args.ollama_model,
        "stream": args.stream,
        "iterations": iterations,
        "quarrel_mean_decode_tps": round(q_mean_decode, 2),
        "ollama_mean_decode_tps": round(o_mean_decode, 2),
        "decode_tps_ratio": round(q_mean_decode / o_mean_decode, 4) if o_mean_decode > 0 else 0.0,
        "quarrel_mean_ttft_ms": round(q_mean_ttft, 2) if q_mean_ttft is not None else None,
        "ollama_mean_ttft_ms": round(o_mean_ttft, 2) if o_mean_ttft is not None else None,
        "ttft_ratio": (
            round(q_mean_ttft / o_mean_ttft, 4)
            if q_mean_ttft is not None and o_mean_ttft is not None and o_mean_ttft > 0
            else None
        ),
        "mean_coherence_parity": round(mean_parity, 4),
        "parity": parity_rows,
    }

    if parity_rows:
        ttft_line = ""
        if q_mean_ttft is not None and o_mean_ttft is not None:
            ttft_line = f" | TTFT: quarrel={q_mean_ttft:.2f}ms vs ollama={o_mean_ttft:.2f}ms"
        print(
            f"\nSummary: decode_tps quarrel={q_mean_decode:.2f} vs ollama={o_mean_decode:.2f} "
            f"({summary['decode_tps_ratio']:.2f}x){ttft_line} | coherence_parity={mean_parity:.3f}"
        )

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
        print(f"Wrote {args.out}")
    if args.summary_out:
        with open(args.summary_out, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        print(f"Wrote {args.summary_out}")

    # Gate 1: every run must produce non-empty coherent output.
    failures = [r for r in results if not r.get("coherent", False)]
    if failures:
        print(f"\nCoherence failures: {len(failures)}")
        return 1

    # Gate 2 (P10-03): optional greedy coherence parity threshold.
    if args.min_parity is not None and mean_parity < args.min_parity:
        print(
            f"\nCoherence parity gate failed: mean_parity={mean_parity:.3f} < min_parity={args.min_parity:.3f}"
        )
        return 1

    # Gate 3 (P10-02): optional performance parity threshold (within max_slowdown_pct of Ollama).
    if args.max_slowdown_pct is not None:
        min_tps_ratio = 1.0 - (args.max_slowdown_pct / 100.0)
        max_ttft_ratio = 1.0 + (args.max_slowdown_pct / 100.0)
        if o_mean_decode > 0 and (q_mean_decode / o_mean_decode) < min_tps_ratio:
            print(
                f"\nPerformance gate failed (decode tok/s): quarrel={q_mean_decode:.2f} vs "
                f"ollama={o_mean_decode:.2f} (ratio {q_mean_decode / o_mean_decode:.3f} < {min_tps_ratio:.3f})"
            )
            return 1
        if (
            q_mean_ttft is not None
            and o_mean_ttft is not None
            and o_mean_ttft > 0
            and (q_mean_ttft / o_mean_ttft) > max_ttft_ratio
        ):
            print(
                f"\nPerformance gate failed (TTFT): quarrel={q_mean_ttft:.2f}ms vs "
                f"ollama={o_mean_ttft:.2f}ms (ratio {q_mean_ttft / o_mean_ttft:.3f} > {max_ttft_ratio:.3f})"
            )
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
