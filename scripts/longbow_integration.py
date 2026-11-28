#!/usr/bin/env python3
"""Longbow zero-copy integration harness (P12-03).

Executes the end-to-end Longbow integration workflow:
  (a) optionally starts a local Longbow cluster via its start script when present;
  (b) boots `quarrel-server` with `QUARREL_LONGBOW_ENDPOINT`;
  (c) embeds the golden prompt corpus at 128, 384, and 768 dims via `/v1/embeddings`;
  (d) runs the Rust split-port Arrow Flight DoPut/search recall@10 test suite; and
  (e) verifies the allocation gate reports zero payload copies on the export path.

When neither `QUARREL_LONGBOW_ENDPOINT` nor `--in-process` is supplied, the
script skips cleanly with exit code 0 so local `make ci` stays hermetic.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Sequence

GOLDEN_PROMPTS: tuple[str, ...] = (
    "Arrow Flight zero-copy streaming between inference and vector search",
    "TurboQuant PolarQuant rotation and QJL residual compression",
    "Paged KV cache with radix prefix tree reuse",
    "Continuous batching scheduler with bounded queue depth",
    "Multimodal vision patch encoder projecting RGB frames",
    "Split-port architecture separating data plane from metadata plane",
    "SIMD AVX2 and NEON dot product kernels",
    "Deterministic greedy token sampling with grammar constraints",
    "GGUF memory mapped quantized weights without heap copies",
    "Kubernetes Helm chart with Prometheus metrics and Grafana panels",
    "OpenAI compatible chat completions server sent events",
    "Matryoshka ordered mean pooled L2 normalised embeddings",
)

CANONICAL_LONGBOW_DIMS: tuple[int, ...] = (128, 384, 768)


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_for_health(base_url: str, timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/healthz", timeout=1.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, OSError) as exc:
            last_error = exc
        time.sleep(0.1)
    raise RuntimeError(f"quarrel-server did not become healthy at {base_url}: {last_error}")


def post_embeddings(
    base_url: str, model_id: str, texts: Sequence[str], dim: int
) -> list[list[float]]:
    payload = json.dumps(
        {
            "model": model_id,
            "input": list(texts),
            "dimensions": dim,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/embeddings",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    vectors = [item["embedding"] for item in data["data"]]
    if len(vectors) != len(texts):
        raise AssertionError(f"expected {len(texts)} embeddings, got {len(vectors)}")
    for idx, vec in enumerate(vectors):
        if len(vec) != dim:
            raise AssertionError(f"embedding[{idx}] width {len(vec)} != {dim}")
    return vectors


def run_rust_gates(repo_root: Path) -> None:
    cmd = [
        "cargo",
        "test",
        "-p",
        "quarrel-flight",
        "--test",
        "longbow",
        "--test",
        "allocation_gate",
        "--locked",
    ]
    subprocess.run(cmd, cwd=repo_root, check=True)


def run_server_embed_check(repo_root: Path, longbow_endpoint: str) -> dict[int, int]:
    port = find_free_port()
    listen = f"127.0.0.1:{port}"
    base_url = f"http://{listen}"
    server_bin = repo_root / "target" / "debug" / "quarrel-server"
    if not server_bin.exists():
        subprocess.run(
            ["cargo", "build", "-p", "quarrel-server", "--locked"],
            cwd=repo_root,
            check=True,
        )
    with tempfile.TemporaryDirectory(prefix="quarrel-longbow-models-") as models_dir:
        model_id = "quarrel-embed-v1"
        (Path(models_dir) / f"{model_id}.gguf").write_bytes(b"GGUF\x03\x00\x00\x00")
        env = os.environ.copy()
        env["QUARREL_LISTEN"] = listen
        env["QUARREL_LONGBOW_ENDPOINT"] = longbow_endpoint
        env["QUARREL_MODELS_DIR"] = models_dir
        proc = subprocess.Popen(
            [str(server_bin)],
            cwd=repo_root,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        try:
            wait_for_health(base_url)
            counts: dict[int, int] = {}
            for dim in CANONICAL_LONGBOW_DIMS:
                vectors = post_embeddings(base_url, model_id, GOLDEN_PROMPTS, dim)
                counts[dim] = len(vectors)
            return counts
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Longbow integration harness (P12-03)")
    parser.add_argument(
        "--longbow-endpoint",
        default=os.environ.get("QUARREL_LONGBOW_ENDPOINT", ""),
        help="Longbow data-plane Arrow Flight endpoint (env: QUARREL_LONGBOW_ENDPOINT)",
    )
    parser.add_argument(
        "--longbow-dir",
        default=os.environ.get("LONGBOW_DIR", ""),
        help="Optional local Longbow checkout containing scripts/start_local_cluster.sh",
    )
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Run the hermetic in-process split-port Flight + allocation gate suite",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]

    endpoint = args.longbow_endpoint.strip()
    cluster_proc: subprocess.Popen[bytes] | None = None

    if not endpoint and args.longbow_dir:
        start_script = Path(args.longbow_dir) / "scripts" / "start_local_cluster.sh"
        if start_script.is_file():
            cluster_proc = subprocess.Popen(["bash", str(start_script)], cwd=args.longbow_dir)
            endpoint = "http://127.0.0.1:3000"

    if not endpoint and not args.in_process:
        print(
            "longbow-integration: skipping cleanly "
            "(QUARREL_LONGBOW_ENDPOINT not set and --in-process not requested)."
        )
        return 0

    try:
        effective_endpoint = endpoint or "http://127.0.0.1:3000"
        counts = run_server_embed_check(repo_root, effective_endpoint)
        print(f"longbow-integration: embedded golden corpus via HTTP: {counts}")
        run_rust_gates(repo_root)
        print("longbow-integration: split-port Flight recall@10 and zero-copy allocation gate PASSED")
        return 0
    finally:
        if cluster_proc is not None:
            cluster_proc.terminate()
            cluster_proc.wait(timeout=5.0)


if __name__ == "__main__":
    sys.exit(main())
