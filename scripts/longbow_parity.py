#!/usr/bin/env python3
"""Cross-repo Longbow parity harness (P12-04).

Compares exact brute-force vector search rankings and TurboQuant codec parity
fixtures (`crates/quarrel-flight/tests/fixtures/turboquant_parity.json`)
against either offline reference vectors (`--offline-self-check`) or an external
JSON results file produced by Longbow's Go SDK (`--longbow-results`).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x00000100000001B3
GOLDEN = 0x9E3779B97F4A7C15
MASK64 = 0xFFFFFFFFFFFFFFFF


def mix64(value: int) -> int:
    value &= MASK64
    value ^= value >> 30
    value = (value * 0xBF58476D1CE4E5B9) & MASK64
    value ^= value >> 27
    value = (value * 0x94D049BB133111EB) & MASK64
    return (value ^ (value >> 31)) & MASK64


def compute_pooled_embedding(tokens: Sequence[int], dim: int) -> list[float]:
    """Pure-Python twin of `quarrel_flight::compute_pooled_embedding`."""
    if dim <= 0 or not tokens:
        raise ValueError("dim must be positive and tokens non-empty")
    pooled = [0.0] * dim
    for pos, token in enumerate(tokens):
        pos_weight = 1.0 / (1.0 + 0.01 * pos)
        token_u64 = token & MASK64
        base_seed = mix64(
            FNV_OFFSET
            ^ ((token_u64 * GOLDEN) & MASK64)
            ^ ((pos * 0xD1B54A32D192ED03) & MASK64)
        )
        for coord in range(dim):
            h = mix64(base_seed ^ ((coord * GOLDEN) & MASK64))
            val = ((h >> 11) / float(1 << 53)) * 2.0 - 1.0
            pooled[coord] += val * pos_weight
    inv_count = 1.0 / float(len(tokens))
    pooled = [v * inv_count for v in pooled]
    norm = math.sqrt(sum(v * v for v in pooled))
    if not math.isfinite(norm) or norm <= 0.0:
        out = [0.0] * dim
        out[0] = 1.0
        return out
    return [v / norm for v in pooled]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    denom = na * nb
    return 0.0 if denom <= 0.0 else dot / denom


def brute_force_topk(
    corpus: Sequence[tuple[int, Sequence[float]]],
    query: Sequence[float],
    k: int,
) -> list[tuple[int, float]]:
    scored = [(doc_id, cosine_similarity(vec, query)) for doc_id, vec in corpus]
    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored[:k]


def recall_at_k(
    expected: Sequence[tuple[int, float]],
    actual: Sequence[tuple[int, float]],
    k: int,
) -> float:
    target = min(k, len(expected))
    if target == 0:
        return 1.0
    expected_ids = {doc_id for doc_id, _ in expected[:target]}
    hits = sum(1 for doc_id, _ in actual[:k] if doc_id in expected_ids)
    return hits / float(target)


def polar_quant_py(vec: Sequence[float], bits: int) -> tuple[list[int], float]:
    """Pure-Python PolarQuant encoder matching `quarrel_simd::turboquant::polar_quant`."""
    bits = max(bits, 2)
    max_abs = max((abs(v) for v in vec), default=0.0)
    max_quant = float((1 << (bits - 1)) - 1)
    scale = 1.0 if max_abs == 0.0 else max_abs / max_quant
    inv_scale = 1.0 / scale
    quantized: list[int] = []
    for v in vec:
        # Match Rust f32::round() (half away from zero).
        scaled = v * inv_scale
        q = math.floor(scaled + 0.5) if scaled >= 0.0 else math.ceil(scaled - 0.5)
        q = max(-int(max_quant), min(int(max_quant), int(q)))
        quantized.append(q)
    return quantized, scale


def fnv1a_i8_digest(values: Sequence[int]) -> str:
    h = FNV_OFFSET
    for v in values:
        h ^= v & 0xFF
        h = (h * FNV_PRIME) & MASK64
    return f"{h:016x}"


def verify_turboquant_fixture(fixture_path: Path, tol: float = 1e-4) -> list[dict[str, Any]]:
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    report: list[dict[str, Any]] = []
    for case in fixture["cases"]:
        dim = int(case["dimension"])
        bits = int(case["bits"])
        vec = compute_pooled_embedding(case["seed_tokens"], dim)
        quantized, scale = polar_quant_py(vec, bits)
        scale_err = abs(scale - float(case["scale"]))
        reconstructed = [q * scale for q in quantized]
        cos = cosine_similarity(vec, reconstructed)
        cos_err = abs(cos - float(case["cosine_similarity"]))
        digest = fnv1a_i8_digest(quantized)
        if scale_err > tol:
            raise AssertionError(
                f"scale mismatch in {case['name']}: {scale} vs {case['scale']}"
            )
        if cos_err > tol:
            raise AssertionError(
                f"cosine mismatch in {case['name']}: {cos} vs {case['cosine_similarity']}"
            )
        if digest != case["quantized_digest"]:
            raise AssertionError(
                f"quantized digest mismatch in {case['name']}: {digest} vs {case['quantized_digest']}"
            )
        report.append(
            {
                "case": case["name"],
                "dimension": dim,
                "bits": bits,
                "scale_err": scale_err,
                "cosine_similarity": cos,
                "digest_match": True,
            }
        )
    return report


def compare_rankings(
    baseline: Sequence[tuple[int, float]],
    candidate: Sequence[tuple[int, float]],
    *,
    k: int = 10,
    min_recall: float = 0.95,
    score_tol: float = 1e-3,
) -> dict[str, Any]:
    recall = recall_at_k(baseline, candidate, k)
    baseline_map = dict(baseline[:k])
    max_score_diff = 0.0
    for doc_id, score in candidate[:k]:
        if doc_id in baseline_map:
            max_score_diff = max(max_score_diff, abs(score - baseline_map[doc_id]))
    passed = recall >= min_recall and max_score_diff <= score_tol
    return {
        "recall_at_k": recall,
        "max_score_diff": max_score_diff,
        "passed": passed,
    }


def format_markdown(codec_rows: Sequence[dict[str, Any]], ranking_rows: Sequence[dict[str, Any]]) -> str:
    lines = [
        "# Longbow Cross-Repo Parity Report",
        "",
        "## TurboQuant Codec Parity",
        "",
        "| Case | Dim | Bits | Cosine Similarity | Scale Error | Digest Match |",
        "|------|-----|------|-------------------|-------------|--------------|",
    ]
    for row in codec_rows:
        lines.append(
            f"| `{row['case']}` | {row['dimension']} | {row['bits']} "
            f"| {row['cosine_similarity']:.6f} | {row['scale_err']:.2e} "
            f"| {'PASS' if row['digest_match'] else 'FAIL'} |"
        )
    if ranking_rows:
        lines.extend(
            [
                "",
                "## Vector Search Ranking Parity",
                "",
                "| Dimension | Recall@10 | Max Score Diff | Status |",
                "|-----------|-----------|----------------|--------|",
            ]
        )
        for row in ranking_rows:
            lines.append(
                f"| {row['dimension']} | {row['recall_at_k']:.4f} "
                f"| {row['max_score_diff']:.2e} | {'PASS' if row['passed'] else 'FAIL'} |"
            )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Longbow cross-repo parity harness (P12-04)")
    parser.add_argument(
        "--fixture",
        default="crates/quarrel-flight/tests/fixtures/turboquant_parity.json",
        help="Path to the shared TurboQuant parity JSON fixture",
    )
    parser.add_argument(
        "--longbow-results",
        default="",
        help="Optional JSON file with Longbow Go SDK search results per dimension",
    )
    parser.add_argument(
        "--offline-self-check",
        action="store_true",
        help="Verify the TurboQuant parity fixture and brute-force ranking self-consistency",
    )
    parser.add_argument(
        "--min-recall",
        type=float,
        default=0.95,
        help="Minimum required recall@10 (default: 0.95)",
    )
    parser.add_argument(
        "--score-tol",
        type=float,
        default=1e-3,
        help="Maximum allowed similarity score difference (default: 1e-3)",
    )
    parser.add_argument(
        "--markdown-out",
        default="",
        help="Optional output path for Markdown parity report",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    fixture_path = Path(args.fixture)
    if not fixture_path.is_absolute():
        fixture_path = repo_root / fixture_path

    codec_rows = verify_turboquant_fixture(fixture_path)
    ranking_rows: list[dict[str, Any]] = []

    if args.longbow_results:
        external = json.loads(Path(args.longbow_results).read_text(encoding="utf-8"))
        for dim_str, entry in sorted(external.items(), key=lambda kv: int(kv[0])):
            dim = int(dim_str)
            baseline = [(int(r["id"]), float(r["score"])) for r in entry["baseline"]]
            candidate = [(int(r["id"]), float(r["score"])) for r in entry["longbow"]]
            res = compare_rankings(
                baseline,
                candidate,
                k=10,
                min_recall=args.min_recall,
                score_tol=args.score_tol,
            )
            res["dimension"] = dim
            ranking_rows.append(res)
            if not res["passed"]:
                raise SystemExit(
                    f"Longbow parity failed for dim={dim}: recall@10={res['recall_at_k']:.4f}, "
                    f"max_score_diff={res['max_score_diff']:.2e}"
                )
    elif args.offline_self_check or not args.longbow_results:
        for dim in (128, 384, 768):
            corpus = [
                (doc_id, compute_pooled_embedding([1000 + doc_id, doc_id * 7], dim))
                for doc_id in range(32)
            ]
            query = compute_pooled_embedding([1005, 35], dim)
            baseline = brute_force_topk(corpus, query, 10)
            # Compare 8-bit TurboQuant reconstructed ranking against exact baseline.
            tq_corpus = []
            for doc_id, vec in corpus:
                q, scale = polar_quant_py(vec, 8)
                tq_corpus.append((doc_id, [val * scale for val in q]))
            candidate = brute_force_topk(tq_corpus, query, 10)
            res = compare_rankings(
                baseline,
                candidate,
                k=10,
                min_recall=args.min_recall,
                score_tol=max(args.score_tol, 5e-3),
            )
            res["dimension"] = dim
            ranking_rows.append(res)
            if not res["passed"]:
                raise SystemExit(f"offline parity check failed for dim={dim}: {res}")

    report = format_markdown(codec_rows, ranking_rows)
    if args.markdown_out:
        Path(args.markdown_out).write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
