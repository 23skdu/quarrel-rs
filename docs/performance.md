# Performance testing and baselines

This document defines how quarrel-rs measures performance, stores baselines and detects regressions.
The implementation is the Go [`cmd/benchtool`](../cmd/benchtool/main.go) plus the Python driver
[`scripts/bench.py`](../scripts/bench.py). Gate policy lives in [gates](gates.md); the overall test
strategy lives in [the test plan](testplan.md).

## 1. Principles

1. **One runner, many commands.** benchtool never implements a benchmark itself; it invokes the
   repository's Makefile/cargo commands so CI and a laptop run the same thing.
2. **Wall clock is necessary but not sufficient.** Criterion provides statistically meaningful
   per-kernel numbers; benchtool records its own wall time to detect setup/teardown regressions.
3. **Baselines are committed artefacts.** A change in performance must be visible in a diff, not
   just in a developer's terminal.
4. **Quality and performance share a harness.** A faster build that fails clippy is not faster.
5. **No silent tolerance changes.** A regression threshold change requires an explanation in the PR.

## 2. Toolchain layout

```text
cmd/benchtool/main.go          Go runner: config → execute → compare → JSON/Markdown
config/benchtool/quality.json  blocking quality commands
config/benchtool/performance.json  timed cargo benchmarks
scripts/bench.py               Python profile selector and CI entry point
artifacts/bench/results.json   latest raw results (gitignored)
artifacts/bench/results.md     latest human-readable report (gitignored)
artifacts/bench/baseline.json  promoted baseline (committed when intentionally updated)
benches/iai/                   standalone iai-callgrind harness crate (pinned 0.16.1)
benches/baselines/             committed local reference baseline artifacts + refresh README
```

The tooling is tested like any other code: `make test-benchtool` runs `gofmt`, `go vet`, Go unit
tests (90 %+ statement coverage), Python bytecode compilation, Python unit tests and a profile
dry-run. That local target is authoritative here. The committed workflow's `tooling` job replays
the same commands only when remote CI is enabled; no remote run is required or claimed.

Build and run directly:

```bash
go build -o target/benchtool ./cmd/benchtool
./target/benchtool \
  -config config/benchtool/performance.json \
  -root . \
  -out artifacts/bench/results.json \
  -markdown artifacts/bench/results.md \
  -baseline artifacts/bench/baseline.json
```

Or use the Python driver, which is the preferred interface:

```bash
python3 scripts/bench.py --profile performance
python3 scripts/bench.py --profile quality
python3 scripts/bench.py --profile regression --baseline artifacts/bench/baseline.json
```

`make` wrappers are available as `make bench-quality`, `make bench-performance` and
`make bench-regression`.

## 3. Profiles

| Profile | Config | Purpose |
|---------|--------|---------|
| `quality` | `quality.json` | rustfmt, clippy, unit/integration tests, security, contract checks, shellcheck, Helm, compose |
| `performance` | `performance.json` | release build, GGUF quant kernels, engine sampler, OpenAPI generation |
| `regression` / `all` | merged quality + performance | full gate replay for release candidates |

Quality checks run once and must exit with the expected code (normally `0`). Performance checks
run a configured number of iterations after optional warm-up runs. The mean of those iterations is
the measured value used for baseline comparison.

### 3.1 Config schema

```json
{
  "name": "performance",
  "warmup": 0,
  "iterations": 3,
  "timeout_seconds": 900,
  "tolerance": 0.1,
  "commands": [
    {
      "name": "gguf-quant-kernels",
      "kind": "performance",
      "command": "cargo",
      "args": ["bench", "-p", "quarrel-gguf", "--bench", "quant", "--", "--warm-up-time", "1"],
      "iterations": 3
    }
  ]
}
```

- `kind`: `quality` (exit-code gate) or `performance` (timed gate).
- `expect_exit`: expected exit code; defaults to `0`.
- `workdir`: relative to `--root`; defaults to the repository root.
- `timeout_seconds`: per-command timeout; overrides the config default.
- `tolerance`: allowed positive delta versus baseline, e.g. `0.1` means 10 %.
- `iterations` / `warmup`: per-command overrides of the config defaults.

Flags on the Go tool (`-iterations`, `-warmup`, `-tolerance`, `-timeout`, `-filter`, `-fail-fast`)
override the config for quick experiments. The Python driver exposes the same overrides.

## 4. Baselines

Create or refresh a baseline only from a clean checkout with all other gates green:

```bash
python3 scripts/bench.py --profile performance --update-baseline
```

This copies `artifacts/bench/results.json` to `artifacts/bench/baseline.json`. The diff must be
included in the PR with a short explanation of why the new numbers are acceptable.

Comparison rules:

- A check without a baseline is reported but not treated as a regression.
- A performance check fails when `(mean - baseline_mean) / baseline_mean > tolerance`.
- A quality check fails when its exit code differs from `expect_exit`, even if it got faster.
- Missing baseline entries are informational; renamed checks are new baselines.

### 4.1 Kernel benchmarks and local reference baselines

Criterion cases keep stable `group/case` names (see `benches/baselines/README.md`). Two explicit
Makefile targets refresh the committed text artifacts under `benches/baselines/`:

```bash
make bench-criterion-baseline   # Criterion: target/criterion baseline + criterion-local.txt
make bench-criterion-compare    # Criterion: compare with the last local `committed` baseline
```

For deterministic hot-kernel counts, `benches/iai` is a standalone harness crate that pins
`iai-callgrind = 0.16.1` (MSRV 1.74.1, verified on Rust 1.100.0). It is intentionally outside the
main workspace so `make ci`, `make test` and plain `cargo bench --workspace` never need valgrind.
Install the matching runner once, then use the explicit targets:

```bash
cargo install iai-callgrind-runner --version 0.16.1 --locked
make bench-iai            # run hot_kernels::simd_kernels dot/softmax at 256 and 4096 elements
make bench-iai-baseline   # refresh iai-callgrind-local.txt and save target/iai baseline
make bench-iai-compare    # compare a fresh run against the saved `committed` baseline
```

`make bench-iai` is the only required iai validation; it is **not** a prerequisite of `make ci`
or any test target. The committed artifacts record commands, tool versions and normalized counts,
but they are local reference baselines rather than cross-machine gates: Callgrind depends on CPU,
microcode, kernel, compiler and valgrind versions. Do not turn the absolute numbers into CI
assertions; refresh them only on an idle, documented machine and review the diff.

## 5. What is measured today

| Area | Command | Unit | Notes |
|------|---------|------|-------|
| GGUF matvec | `cargo bench -p quarrel-gguf --bench matvec` | µs/matvec | F32/F16/BF16, Q8_0/Q4_0 and all five K-quants |
| GGUF quant kernels | `cargo bench -p quarrel-gguf --bench quant` | ns/dot | Q8_0 and Q4_0 scalar kernels |
| SIMD kernels | `cargo bench -p quarrel-simd --bench kernels` | ns/op | dispatched dot/softmax at 16/256/4096 |
| Sampler | `cargo bench -p quarrel-engine --bench sampler` | µs/sample | top-k/top-p/repetition paths |
| Arrow Flight round-trip | `cargo bench -p quarrel-flight --bench arrow_roundtrip` | ms/batch | 250k x 384 (P4-08) and 250k x 768 (P12-05) IPC encode/decode, borrowed slice read, and Longbow zero-copy wrap |
| Longbow parity & integration | `make longbow-parity` / `make longbow-integration` | recall@10 / pass | Cross-repo TurboQuant codec parity (`turboquant_parity.json`), split-port `:3000`/`:3001` DoPut/search recall@10 ≥ 0.95, and allocation gate |
| Live Ollama parity (P10-02/P10-03) | `make bench-compare` (`scripts/bench_compare.py --stream`) | tok/s, TTFT ms, parity | End-to-end streaming TTFT, decode tok/s, and greedy coherence parity vs Ollama on public Q4_K_M GGUFs |
| iai-callgrind hot kernels | `make bench-iai` | instructions/cycles | deterministic SIMD dot/softmax at 256/4096 |
| Release build | `make build-release` | seconds | Catches dependency and LTO regressions |
| OpenAPI generation | `quarrel-server --print-openapi` | milliseconds | Catches DTO/schema bloat |

### 5.1 Live Ollama throughput, TTFT and coherence parity (P10-02 / P10-03)

Measured on an idle workstation using identical public Q4_K_M GGUF files imported directly into both
`quarrel-server --features cuda` and Ollama (`temperature: 0.0`, `max_tokens: 64`, streaming SSE
`/v1/chat/completions` vs streaming NDJSON `/api/chat`):

- **Hardware:** `NVIDIA GeForce RTX 4060 Laptop GPU` (8188 MiB VRAM, driver `580.178.04`),
  `12th Gen Intel(R) Core(TM) i7-12650H`.
- **Software:** `rustc 1.100.0 (0ef1bc386 2026-11-09)`, Ollama `0.40.19`, Python `3.15.2`.
- **Reproducible command:**

```bash
# 1. Start quarrel-server (CUDA release build) against the Q4_K_M models directory
cargo run --release --locked -p quarrel-server --features cuda -- \
  --listen 127.0.0.1:18080 --models-dir "$QUARREL_MODEL_DIR" --cuda

# 2. Run the streaming parity harness with P10-02 (<=20% slowdown) and P10-03 coherence gates
python3 scripts/bench_compare.py \
  --quarrel-url http://127.0.0.1:18080 \
  --ollama-url http://127.0.0.1:11434 \
  --model gemma-3-270m-it-q4_k_m \
  --ollama-model gemma3-270m-q4km \
  --max-tokens 64 --stream --warmup 1 --iterations 3 \
  --max-slowdown-pct 20 --min-parity 0.70

python3 scripts/bench_compare.py \
  --quarrel-url http://127.0.0.1:18080 \
  --ollama-url http://127.0.0.1:11434 \
  --model smollm2-360m-q4_k_m \
  --ollama-model smollm2-360m-q4km \
  --max-tokens 64 --stream --warmup 1 --iterations 3 \
  --max-slowdown-pct 20 --min-parity 0.70
```

| Model (`Q4_K_M`) | Mode | `quarrel-rs` Decode | Ollama Decode | Speedup | `quarrel-rs` TTFT | Ollama TTFT | Greedy Parity | Gate (`<=20%` / `>=0.70`) |
|------------------|------|---------------------|---------------|---------|-------------------|-------------|---------------|---------------------------|
| `gemma-3-270m-it-q4_k_m` | 3-iter median | **213.11 tok/s** | 137.51 tok/s | **1.55x** | **5.48 ms** | 17.74 ms | **0.933** (`1.0 / 1.0 / 0.80`) | PASS |
| `smollm2-360m-q4_k_m` | 3-iter median | **140.80 tok/s** | 118.16 tok/s | **1.19x** | **6.90 ms** | 15.45 ms | **0.966** (`1.0 / 0.90 / 1.0`) | PASS |
| `smollm2-360m-q4_k_m` | 1-iter cold prompt | **136.71 tok/s** | 114.34 tok/s | **1.20x** | **27.64 ms** | 39.29 ms | **0.966** (`1.0 / 0.90 / 1.0`) | PASS |

Coherence notes (P10-03): on `"What is the capital of France?"`, both `gemma-3-270m-it-q4_k_m` and
`smollm2-360m-q4_k_m` match Ollama verbatim (`exact_normalized = true`, score `1.0`); on
`"Explain quantum computing in one sentence."` and `"Write a haiku about Rust."`, greedy outputs
agree closely across both models (mean coherence parity `0.933` on Gemma 3 and `0.966` on SmolLM2),
with `gemma_3_270m_gpu_forward_pass_matches_cpu_logits` and `smollm2_360m_chat_greedy_tokens`
additionally gating CPU vs CUDA token parity in `quarrel-runtime`.

Planned additions as the engine lands:

- paged KV append/rollback throughput and allocation counts;
- prefix-cache lookup latency at 1k/10k/100k tokens;
- first-token latency and steady-state RSS for a 4B Q8_0 model;
- allocation assertions around the Arrow Flight decode path.

## 6. Environment discipline

Measurements are only comparable when collected under similar conditions:

- run on an idle machine, with the same OS/kernel and CPU governor;
- use the pinned toolchain from `rust-toolchain.toml`;
- use `--locked` builds so the dependency graph cannot drift;
- record `rustc -V`, `go version`, `python3 --version`, CPU model and available memory in the PR;
- run the release profile (`lto = "thin"`, `codegen-units = 1`, `panic = "abort"`).

Benchtool performance checks use a 10 % tolerance and treat quality checks as exact. Local
baselines should be generated on a dedicated runner when precision matters; they are not remote
CI gates.

## 7. Artifacts and local gates

Every run writes:

- `artifacts/bench/results.json` — machine-readable timings, exit codes, output tails and deltas;
- `artifacts/bench/results.md` — Markdown table suitable for PR comments;
- command stdout/stderr tails retained in JSON for failed checks.

Locally, `make ci` runs the blocking checks directly; the committed workflow is a convenience for
environments where remote CI is enabled. benchtool is a reproducible replay mechanism, not a
replacement for the blocking local checks. No remote GitHub Actions run is required or claimed
here.

## 8. Interpreting a failure

| Symptom | Likely cause | Action |
|---------|--------------|--------|
| Quality check FAIL | Lint/test/contract drift | Read `output_tail` in `results.json`, fix code, re-run profile |
| Performance check FAIL, delta > tolerance | Real regression or noisy runner | Re-run twice; inspect Criterion output; update baseline only with justification |
| Timeout | Deadlock or excessive benchmark scope | Lower scope, add timeout override to config, investigate |
| Missing baseline entry | Check renamed or added | Run with `--update-baseline` and review the diff |

## 9. Relationship to zero-copy claims

Criterion timings alone do not prove zero-copy. The allocation gate (`make allocation-gate`, Phase
8) must run with a global allocation counter around the Flight payload path. A faster timings run
that allocates a per-token `Vec<f32>` is a regression even if benchtool reports PASS.
