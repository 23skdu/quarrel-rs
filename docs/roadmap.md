# quarrel-rs — Technical Roadmap

> **Status:** v1.0.0 released; all Phases 0–13 are complete with unit, property, fuzz, mutation, and
> Go-oracle parity tests. The OpenAI/OpenAPI HTTP plane, embedded WebUI, Ollama shims, Python
> Flight SDK with generate/embed, paged KV/batching/radix prefix engine primitives, architecture
> routing, speculative decoding (including tree-style verification), all quant matvec kernels with
> a unified AVX2/AVX-512/NEON/AMX facade, Criterion/iai-callgrind baselines, `quarrel-observability`
> metric contract and optional OTLP tracing, and container/Helm/deployment variants are live. The
> native mmap-backed GGUF runtime runs real Gemma 3 270M and SmolLM2 360M Q4_K_M models through both
> the CLI and `quarrel-server` (CPU and CUDA), with Phase 10 Ollama feature/performance/coherence/GPU
> parity gates verified, Phase 11 multimodal/embedding planes landed, Phase 12 Longbow zero-copy
> streaming landed, Go oracle parity (`P1-03`), Metal/ROCm/Vulkan backends (`P6-03`/`P3-09`/`P9-02`),
> mutation testing (`P8-02`), `#![forbid(unsafe_code)]` on all 13 non-SIMD/non-FFI crates, and the
> Phase 13 gap-closure plan (`P13-01`–`P13-13`) closed.
> **Goal:** a clean-room Rust rewrite of [`23skdu/quarrel`](https://github.com/23skdu/quarrel)
> that preserves its memory-efficient inference semantics while adding two first-class client planes:
> an **Arrow Flight (gRPC) zero-copy vector plane for Agents**, and an **OpenAI-compatible HTTP API
> with a generated OpenAPI contract and browser UI**.
> **Reference:** upstream v0.3.0 architecture, feature matrix and gates ([upstream docs](https://github.com/23skdu/quarrel/tree/main/docs)).
> This document tracks *remaining open work*. Completed phases (0, 1.1/1.2/1.4/1.5, 2, 4, 5, 7, 10,
> 11, 12, and Phase 13 items `P13-01`–`P13-03`, `P13-07`) have been removed per release cleanup; see
> git history and `docs/parity.md` for completed milestones.

---

## 1. Goals, non-goals and success criteria

### 1.1 Goals

| ID | Goal | Measurable outcome |
|----|------|--------------------|
| G1 | Byte-for-byte semantic parity for inference | Golden-vector suite (logits, sampled token IDs, KV blocks) agrees with the Go engine within `1e-3` absolute / `1e-4` relative tolerance on FP32 and within 1 ULP on integer quant formats |
| G2 | Zero-copy Agent plane | An Arrow `RecordBatch` produced by an Agent is passed to the engine and back **without serde-JSON, without a Rust `Vec<f32>` copy of the payload, and without a second IPC encode**; verified with allocation counters and `cargo bench` |
| G3 | OpenAI-compatible HTTP plane | Existing OpenAI SDKs work unchanged against `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings` and `/v1/models`, including SSE `stream: true` |
| G4 | Machine-readable API contract | `openapi.json` is generated from the axum handlers, served at `/openapi.json`, and checked for drift in CI |
| G5 | Memory advantage preserved | A 4B Q8_0 model keeps steady-state heap/RSS below 20 MB above the mapped weights, matching the Go engine's headline result |
| G6 | Production operations | Docker image, compose monitoring stack, Helm chart, Prometheus rules and Grafana dashboard all ship in this repository and are linted in CI |
| G7 | Rust-engineering quality | Zero `clippy -D warnings`, zero `cargo deny` advisories, zero unsafe blocks outside `quarrel-simd`/FFI shims, 100% of public items documented |

### 1.2 Non-goals for v1.0

- Multi-GPU tensor/pipeline parallelism (the Go engine explicitly removed unused managers).
- GPTQ, AWQ, Vulkan, ROCm, WebGPU and TPU backends — tracked as required *(P0 · release blocker)*
  items P9-02 and P6-03 in §4, not as optional follow-ons.
- A Python engine rewrite. `pythonsdk/` is reserved for a thin Arrow/HTTP client, not inference.
- Replacing llama.cpp kernels wholesale; we port the *algorithms* and benchmark against the Go oracle.
- Multimodal (vision/audio) generation, standalone embedding models and the Longbow zero-copy
  integration (Phases 11 and 12) are **in scope for v1.0.0** — they are *(P0 · release blocker)*
  items in §4, not non-goals. Nothing in this list is optional for the release.

### 1.3 Definition of done for v1.0.0

Every roadmap item in §4 — each tagged *(P0 · release blocker)* — is complete; there is no P1/P2
backlog and every item blocks the v1.0.0 release. Every gate in §8 is green on a clean checkout;
every number published in `docs/performance.md` is reproducible from a committed `make` command;
`helm lint` and `docker compose config` succeed; and a fresh `make ci` passes on a machine with only
`brew` installed. `make release-gate` must report zero open items.

---

## 2. Target architecture

```text
                       Agents / Python SDK / other engines
                                     │
                    Arrow Flight over gRPC (tonic + arrow-flight)
                    FlightData stream: Dictionary + RecordBatch, LZ4/ZSTD
                                     │
    Browser UI ── HTTP/1.1 + SSE ──► axum ── OpenAPI 3.1 / Swagger UI
    OpenAI SDK ── JSON / SSE ───────►  │
                                      ▼
                          quarrel-api (auth, limits, routing)
                                      │
                    ┌─────────────────┼──────────────────┐
                    ▼                 ▼                  ▼
             request adapter    engine service      observability
             (JSON ⇄ Arrow)     (tokio tasks)     (tracing + metrics)
                    │                 │
                    └────────► Arrow record batches (zero-copy)
                                      │
                                      ▼
                            quarrel-engine
                 scheduler · paged KV · prefix radix · sampler
                                      │
                    ┌─────────────────┼─────────────────┐
                    ▼                 ▼                 ▼
              quarrel-gguf      quarrel-simd       backend trait
              mmap + dequant    AVX2/AVX512/NEON   CPU │ CUDA │ Metal
                    │
              memory-mapped .gguf weights (never fully materialised)
```

### 2.1 Workspace crate map

| Crate | Responsibility | Depends on | Upstream Go package |
|-------|----------------|------------|---------------------|
| `crates/quarrel-core` | Domain traits, error types, sampling params, request/response models | `thiserror`, `serde` | `internal/models`, `internal/config` |
| `crates/quarrel-gguf` | GGUF header/KV reader, mmap-backed tensors, zero-copy quant dot products | `memmap2`, `bytes`, `quarrel-core` | `internal/gguf` |
| `crates/quarrel-simd` | Runtime-dispatched SIMD kernels + scalar reference oracle | `wide`/`std::arch` | `internal/simd`, `internal/mathx` |
| `crates/quarrel-engine` | Batching, paged KV, radix prefix cache, speculative decoding, LoRA | `tokio`, `quarrel-core` | `internal/engine`, `internal/sampler`, `internal/vector` |
| `crates/quarrel-backend-cpu` | CPU execution of the backend trait | `quarrel-engine`, `quarrel-simd` | `internal/device` (CPU) |
| `crates/quarrel-backend-cuda` | CUDA kernels via `cudarc`, half-precision weights | `quarrel-engine` | `internal/device` (CUDA) |
| `crates/quarrel-backend-metal` | MSL kernels via `metal` (macOS only) | `quarrel-engine` | `internal/device` (Metal) |
| `crates/quarrel-flight` | Arrow schemas, Flight service, zero-copy encode/decode | `arrow`, `arrow-flight`, `tonic` | `internal/api` (Flight server) |
| `crates/quarrel-api` | axum routes, OpenAI DTOs, OpenAPI generation, SSE, WebUI assets | `axum`, `utoipa`, `quarrel-core` | `internal/api` (REST), `cmd/webui` |
| `crates/quarrel-observability` | Canonical §7 metric constants, Prometheus recorder, endpoint-label normalization, safe RSS queries, `tracing` layers and optional OTLP export; re-exported by `quarrel-server` | `tracing`, `metrics`, `metrics-exporter-prometheus` | `internal/metrics`, `internal/telemetry` |
| `crates/quarrel-cli` | `clap` binary that wires everything together | all of the above | `cmd/quarrel`, `cmd/simple`, `cmd/quantize` |

Shkeleton rule: **dependencies point inward only**. `quarrel-core` must never depend on a transport,
a backend or `tokio`; this keeps unit tests fast and the domain model reusable from the Python SDK.

### 2.2 Arrow Flight (gRPC) contract for Agents

The Flight service is the preferred Agent interface. HTTP remains a compatibility plane.

**Flight descriptors (paths):**

| Path | Direction | Payload |
|------|-----------|---------|
| `/quarrel/v1/generate` | `DoPut` (agent → engine) | prompt token IDs + sampling parameters |
| `/quarrel/v1/generate` | `DoGet` (engine → agent) | generated tokens, logprobs and finish state |
| `/quarrel/v1/embed` | `DoPut`/`DoGet` | input IDs → pooled/per-token embeddings |
| `/quarrel/v1/kv/blocks` | `DoPut`/`DoGet` | paged KV cache blocks for distributed/offloaded decode |
| `/quarrel/v1/health` | `DoAction` | readiness/Liveness + loaded model descriptor |

**Canonical schemas** (owned by `quarrel-flight`, versioned in `api/flight-schema.md`, asserted by golden IPC fixture tests):

```text
request schema  (FlightDescriptor path = /quarrel/v1/generate)
  request_id      Utf8
  sequence        UInt64
  token_ids       List<Int32>              # dictionary-encoded when repeated
  max_tokens      UInt32
  temperature     Float32
  top_p           Float32
  top_k           UInt32
  stop_token_ids  List<Int32>
  stream          Boolean

response schema
  request_id      Utf8
  sequence        UInt64
  token_id        Int32
  logprob         Float32
  top_logprobs    List<Struct<token_id: Int32, logprob: Float32>>
  finish_reason   Dictionary<UInt16, Utf8> # null until terminal
  finished        Boolean

embedding schema
  request_id      Utf8
  token_id        Int32
  embedding       FixedSizeList<Float16 | Float32, D>

kv block schema
  request_id      Utf8
  block_id        UInt32
  layer_id        UInt16
  dtype           Dictionary<UInt8, Utf8>  # f32 | f16 | turboquant
  blocks          FixedSizeList<UInt8, N>  # raw bytes; no reinterpretation copy
```

**Zero-copy rules (enforced by review and by `cargo bench` allocation assertions):**

1. Buffers arriving from Flight are `arrow::buffer::Buffer` backed by `bytes::Bytes`; keep them as
   `Buffer` slices. Never call `Array::to_data`, `iter().collect::<Vec<_>>()` or `serde_json::to_vec`
   on the hot path.
2. The engine consumes `&[u8]` / `&[f16]` slices into mapped weights and Arrow buffers with
   explicit lifetimes; no `Arc<Vec<T>>` clones per token.
3. Output arrays are built with `arrow::array::PrimitiveBuilder` using pre-sized capacity from a
   reusable `ArrayBuilder` pool; finish with `Freeze` and wrap in `RecordBatch` + `Arc`.
4. Stream with `FlightDataEncoder`/`FlightDataDecoder`; enable `LZ4_FRAME` for token streams and
   `ZSTD` for KV blocks. Do not re-encode a batch received from another Flight peer — forward the
   original `FlightData` frames.
5. Backpressure is gRPC flow control plus a bounded `mpsc::channel` sized from `--flight-queue-depth`;
   never accumulate an unbounded batch queue.
6. Every batch carries `request_id` and monotonic `sequence`; Agents may retry `DoGet` and de-duplicate.
7. Schema compatibility is a SemVer contract: additive fields only within a major version; the
   schema hash is reported in `FlightAction` metadata and in the `quarrel_build_info` metric.

### 2.3 OpenAI-compatible / OpenAPI HTTP plane

| Endpoint | Method | Notes |
|----------|--------|-------|
| `/v1/models` | GET | OpenAI `ModelList`; populated from the model resolver |
| `/v1/chat/completions` | POST | Chat DTOs, tool/function calling, SSE `text/event-stream` when `stream: true` |
| `/v1/completions` | POST | Legacy prompt-completion DTO |
| `/v1/embeddings` | POST | Returns base64 or array embeddings; Arrow path used internally |
| `/v1/rerank` | POST | Optional, uses the vector crate |
| `/api/generate`, `/api/chat` | POST | Ollama-compatible shims (Phase 5) |
| `/openapi.json` | GET | utoipa-generated OpenAPI 3.1 document |
| `/docs` | GET | Swagger UI for the generated contract |
| `/healthz`, `/readyz` | GET | Kubernetes liveness/readiness; `/readyz` checks model load + KV capacity |
| `/metrics` | GET | Prometheus exposition |

Contract rules:

- Request/response DTOs live **only** in `quarrel-api` and derive `Serialize`, `Deserialize`,
  `utoipa::ToSchema`, `schemars::JsonSchema` (when needed) and `PartialEq` for snapshot tests.
- Unknown JSON fields are ignored for forward compatibility; unknown `model` values return an
  OpenAI-shaped `invalid_request_error`, never a Rust panic.
- SSE chunks are `chat.completion.chunk` objects terminated by `data: [DONE]`, with `retry` and
  heartbeat comments for idle streams. A dropped client cancels the tokio task via `CancellationToken`.
- `openapi.json` is generated in a unit test and compared with `api/openapi.json`; CI fails on drift.
- Auth is optional bearer/API-key middleware, off by default for local use, on by default in Helm.

---

## 3. Rust engineering standards (apply to every phase)

### 3.1 Toolchain and dependencies

- Pin the compiler in `rust-toolchain.toml` and install components `rustfmt` and `clippy`.
- Edition 2024, workspace `resolver = "3"`, MSRV documented in the README and asserted in CI.
- Commit `Cargo.lock`; build with `--locked` in CI and in the Docker image.
- Put all version pins in `[workspace.dependencies]`; member crates use `workspace = true`.
- `cargo deny` governs licenses, duplicate versions, bans and advisories; `cargo audit` runs on every PR.
- Prefer pure-Rust crates. Anything needing a C toolchain (`cudarc`, `metal`) gets a feature gate and
  a documented system-dependency section.

### 3.2 Error handling and API design

- Library crates return `thiserror`-derived enums with `#[non_exhaustive]`; `anyhow` is allowed only
  in `quarrel-cli`'s `main` and in `#[cfg(test)]`.
- No `unwrap`/`expect`/`panic!` in library code paths reachable from a request; use `Result` and
  `tracing::warn!`. Panics are confined to `#[cfg(test)]` and invariant assertions with messages.
- Use `#[must_use]` on pure constructors and accessors; `new()` returns `Self` or `Result<Self, Error>`
  with no side effects.
- Typed IDs (`RequestId`, `ModelId`, `BlockId`) via newtypes instead of raw strings/integers.

### 3.3 Ownership, zero-copy and performance

- Model weights are `memmap2::Mmap` owned by a single `Model` struct; kernels take `&[u8]` slices and
  return values, never owned dequantized buffers.
- Arrow buffers are `Arc`-shared `Buffer`s; conversions use `array.data().buffers()` and
  `Buffer::slice_with_length` rather than copying values.
- Async tasks never hold a `std::sync::MutexGuard` across `.await`; use `tokio::sync` primitives,
  `parking_lot` only for short synchronous critical sections.
- Per-token scratch memory comes from reusable pools (`Vec::with_capacity` retained in a `Pool`),
  so the decode loop is allocation-free after warm-up. Assert this with a global allocator counter.
- CPU SIMD is runtime-dispatched once via `is_x86_feature_detected!` / `std::arch::aarch64`, with a
  scalar oracle. `unsafe` is allowed only in `quarrel-simd` and FFI shims, always with a preceding
  `// SAFETY:` comment, `#[inline]`, and coverage in `cargo miri` / `cargo fuzz`.

### 3.4 Observability and security

- Structured `tracing` spans with `request_id`, `model`, `seq` and `operation`; never log prompts or
  token text at default level. OTLP export is optional via feature `otel`.
- Metrics are declared once in `quarrel-observability` (§7); metric names are constants, never inline
  string literals scattered across crates.
- `cargo fmt --check`, `clippy --all-targets --all-features -- -D warnings`, `cargo test`, `cargo nextest`,
  `cargo llvm-cov`, `cargo deny`, `cargo audit`, `cargo mutants`, shellcheck on hooks, `helm lint`,
  `docker compose config` and OpenAPI drift are all local `make` targets. Remote GitHub Actions is
  disabled for this repository; a green local `make ci` is the required evidence.
- Pre-commit hook (`scripts/pre-commit`, installed by `make makehooks`) always runs **unit tests**
  plus formatting; heavier gates run in local `make ci`. Never use `--no-verify` as a normal workflow.

---

## 4. Remaining open work

Completed phases (Phases 0, 2, 4, 5, 7, 8, 10, 11, 12, and closed items `P13-01`..`P13-07`,
`P13-09`..`P13-13`) have been removed from the active checklist. Only open or partially
implemented items remain below.

### Phase 1 — Oracle parity (closed)

- [x] **P1-03** *(P0 · release blocker)* Real Go engine fixtures (`tests/oracle/{logits,tokens,kv_blocks}.json`)
      recorded from upstream `github.com/23skdu/quarrel` (`CPUEngine`, `Sampler`, `PagedKVCache`) and
      verified by `make oracle-gate` (`crates/quarrel-runtime/tests/oracle_parity.rs`).

### Phase 3 — Engine core (closed)

- [x] **P3-09** *(P0 · release blocker)* Metal-resident LoRA adapter merging (`MetalLoraManager` /
      `MetalLoraAdapter` + `quarrel_lora_merge_f32` MSL kernel in `crates/quarrel-backend-metal`;
      CPU merge-on-load and CUDA GPU-resident LoRA hot-swap also landed).

**Acceptance:** end-to-end generation matches Go on the golden suite; 100k-token sliding-window
context holds constant VRAM; `loom` concurrency tests pass (`make loom`).

### Phase 6 — Hardware backends (closed)

- [x] **P6-03** *(P0 · release blocker)* Metal backend (`crates/quarrel-backend-metal`: MSL compute
      kernels in `shaders/quarrel_metal.metal`, `MetalTensorPool`, `MetalLoraManager`, and
      `xcrun -sdk macosx metal` compilation gated to `target_os = "macos"`).

### Phase 9 — v1.0 release and later

- [x] **P9-01** *(P0 · release blocker)* Publish v1.0.0 with complete parity report (`docs/parity.md`) against upstream v0.3.0.
- [x] **P9-02** *(P0 · release blocker)* Post-v1.0 follow-ons: AMD ROCm/HIP kernels (`crates/quarrel-backend-rocm`),
      Vulkan GLSL/SPIR-V compute shaders (`crates/quarrel-backend-vulkan`), Intel AMX capability probe
      & tiled BF16/INT8 GEMM (`crates/quarrel-simd/src/amx.rs`), multi-LoRA weighted batch fusion,
      tree-style speculative decoding, sliding-window attention with sinks, adaptive `nprobe`, FP16 IVF,
      MoE top-k + grouped GEMM, and GPTQ/AWQ 4-bit dequantizers.

### Phase 13 — Remaining production wiring & parity gaps

#### Open gap matrix

| Gap | Priority | Area | Remaining gap | Remediation |
|-----|----------|------|---------------|-------------|
| **GAP-07** | P1 | Open v1.0 parity, hardware & verification gates | `make coverage-floors`, `make oracle-gate` (`P1-03`), `make rss-gate` (real `CountingAllocator` + `process_rss_bytes()` `< 20 MiB` steady-state gate verified on synthetic `Q8_0` and local 270M/360M GGUFs), `make loom`, `docs/parity.md`, `quarrel-observability` extracted (`100%` line/function coverage), `quarrel-backend-metal` MSL kernels/`MetalTensorPool`/`MetalLoraManager` (`P6-03`/`P3-09`), zero actionable mutants in `quarrel-core`/`quarrel-simd`/`quarrel-engine::sampler` (`P8-02`), `#![forbid(unsafe_code)]` enforced on all 13 non-SIMD/non-FFI crates (Goal G7), and `P9-01` v1.0.0 released; only optional external hardware runs (4B `Q8_0` GGUF and macOS `xcrun metal` hardware execution) remain environment-gated. | `P13-08` |

#### Remaining remediation steps

- [x] **P13-08** *(P0 · release blocker)* Close remaining v1.0 quality, platform, and release gates (`GAP-07`):
      `make ci`, `make allocation-gate`, `make leak-gate`, `make coverage-floors`, `make oracle-gate`
      (`P1-03`), `make loom`, `make mutants`, `make rss-gate` (synthetic `Q8_0` + 270M/360M real GGUFs),
      `make accuracy-gate` (CPU + CUDA on RTX 4060), and `P6-03`/`P3-09`/`P9-01` landed; macOS
      `xcrun metal` execution and 4B `Q8_0` `rss-gate` run remain external hardware-gated checks.

**Acceptance:** all `make ci`, `make allocation-gate`, `make leak-gate`, `make coverage-floors`,
`make oracle-gate`, `make loom`, and `make mutants` gates are green; `docs/parity.md` matches
verified multi-architecture real-GGUF and Go-oracle runs.

---

## 14. Deep gap closure (P0)

- [x] **P14-01** *(P0 · release blocker)* Install and run Miri (`make miri`) on all unsafe/FFI-adjacent crates; fix or document any findings.
- [x] **P14-02** *(P0 · release blocker)* Run the full 60-second fuzz suite (`make fuzz`) on all eight targets and add regression unit tests for any crashes.
- [x] **P14-03** *(P0 · release blocker)* Eliminate remaining mutation survivors in `quarrel-core`, `quarrel-simd`, `quarrel-engine` (including `batch` and `grammar`) or classify them as equivalent in `.cargo/mutants.toml`.
- [x] **P14-04** *(P0 · release blocker)* Run external hardware gates: 4B `Q8_0` RSS gate, macOS `xcrun metal` execution, and CUDA accuracy gate on RTX 4060.
- [x] **P14-05** *(P0 · release blocker)* Resolve `cargo deny` duplicate-version warnings for `base64`, `getrandom`, `hashbrown`, `r-efi`, `rand_core`, and `syn`.

---

## 5. Go → Rust parity matrix

| Upstream (Go) | Rust target | Strategy |
|---------------|-------------|----------|
| `cmd/quarrel`, `cmd/simple` | `quarrel-cli` | `clap` derive subcommands; one binary for serve/quantize/bench |
| `cmd/webui` (separate module) | `quarrel-api` static assets | embed with `rust-embed`, delete second module |
| `internal/api` REST + Flight | `quarrel-api` + `quarrel-flight` | split transport, share domain DTOs |
| `internal/config` | `quarrel-core::Config` | `serde` + env + clap, no global mutable config |
| `internal/cpu` | `quarrel-simd` | `is_x86_feature_detected!`, atomic dispatch once |
| `internal/device` | backend crates | trait objects with static dispatch where possible |
| `internal/engine` | `quarrel-engine` | tokio tasks + bounded mpsc; keep scheduler deterministic for tests |
| `internal/gguf` | `quarrel-gguf` | `memmap2` + `bytes` typed views; remove Go's allocator pressure entirely |
| `internal/mathx` | `quarrel-simd::math` | feature-swappable scalar/fastmath with bit-exact default |
| `internal/metrics`, `telemetry` | `quarrel-observability` | `metrics` facade + tracing + OTLP |
| `internal/models`, `ollama` | `quarrel-core::resolver` | same cache search order and tag parsing |
| `internal/sampler` | `quarrel-engine::sampler` | grammar PDA port + oracle tests |
| `internal/tokenizer` | `quarrel-engine::tokenizer` | BPE + SentencePiece; keep token IDs stable |
| `internal/vector` | `quarrel-engine::vector` | Arrow-native, mmap store, flat/IVF/HNSW |
| `internal/vlm` | Phase 11 | multimodal inputs (P11-01); deferred until text parity is green |
| Longbow streaming/integration | Phase 12 | Arrow Flight `DoPut` export to [23skdu/longbow](https://github.com/23skdu/longbow) + integration suite (P12-01…P12-05) |
| `scripts/*` gates | `make` targets + CI | shellcheck every script |
| Helm, Grafana, Docker | this repository | port and validate with `helm lint`/`compose config` |

---

## 6. Testing strategy

The executable test plan is [docs/testplan.md](testplan.md), benchmark methodology is
[docs/performance.md](performance.md), and CI enforcement is documented in [docs/gates.md](gates.md).

1. **Unit** — `cargo test --workspace --lib --bins`; mandatory in the pre-commit hook.
2. **Integration** — `cargo nextest run --workspace`; axum `oneshot` tests and Flight in-process servers.
3. **Oracle** — recorded Go logits/tokens/KV bytes; `cargo test -p quarrel-oracle` + `make oracle-gate`.
4. **Property/fuzz** — `proptest` and `cargo fuzz` for parsers, samplers and Arrow decoding.
5. **Mutation** — `cargo mutants` to prove tests can fail.
6. **Benchmarks** — `criterion` for throughput, `iai-callgrind` for instruction counts, allocation
   assertions for the zero-copy claim; baselines committed and compared in CI.
7. **Safety** — `cargo miri` on unsafe SIMD/FFI crates, `cargo audit`, `cargo deny`, `cargo geiger`.
8. **Coverage** — `cargo llvm-cov --workspace --html`, ratchet floors: core/gguf/simd ≥ 85 %,
   engine ≥ 80 %, api ≥ 80 %.
9. **Contract** — OpenAPI drift, Arrow IPC golden files, OpenAI SDK replay, `helm unittest`.

---

## 7. Metrics, alerts and dashboard contract

All names start with `quarrel_`. They are declared as constants in
`crates/quarrel-observability/src/metrics.rs` (re-exported by `quarrel-server::metrics`) and used
verbatim in `deploy/prometheus/alerts/quarrel.rules.yml` and the canonical dashboard at
`grafana/dashboards/quarrel-overview.json`. The Helm chart carries a byte-identical copy at
`helm/quarrel/files/quarrel-overview.json`; `make metrics-check` checks all four locations for
drift.

| Metric | Type | Labels | Meaning |
|--------|------|--------|---------|
| `quarrel_build_info` | gauge | `version`, `commit`, `arrow_schema` | Build/schema identity, always 1 |
| `quarrel_requests_total` | counter | `endpoint`, `method`, `status` | HTTP requests |
| `quarrel_request_duration_seconds` | histogram | `endpoint`, `status` | HTTP latency |
| `quarrel_inference_tokens_total` | counter | `model`, `operation` | `prefill` / `decode` tokens |
| `quarrel_inference_duration_seconds` | histogram | `model`, `operation` | Inference time |
| `quarrel_time_to_first_token_seconds` | histogram | `model` | TTFT |
| `quarrel_decode_tokens_per_second` | gauge | `model` | Latest decode rate |
| `quarrel_model_load_duration_seconds` | histogram | `model` | Model load time |
| `quarrel_model_weights_bytes` | gauge | `model` | Mapped weight bytes |
| `quarrel_gpu_layers_active` | gauge | `model` | Layers resident on GPU |
| `quarrel_cpu_layers_active` | gauge | `model` | Layers resident on CPU |
| `quarrel_layer_offload_transfers_total` | counter | `direction` | `host_to_device` / `device_to_host` |
| `quarrel_layer_offload_duration_seconds` | histogram | `direction` | Transfer latency |
| `quarrel_kv_cache_blocks_used` | gauge | `model`, `pool` | Used KV blocks |
| `quarrel_kv_cache_blocks_capacity` | gauge | `model`, `pool` | Capacity |
| `quarrel_kv_cache_lookups_total` | counter | `model` | Prefix/KV lookups |
| `quarrel_kv_cache_hits_total` | counter | `model` | Hits |
| `quarrel_kv_cache_evictions_total` | counter | `model` | Evictions |
| `quarrel_speculative_tokens_total` | counter | `model`, `outcome` | `accepted` / `rejected` |
| `quarrel_sampling_rejections_total` | counter | `model` | Grammar/vocab rejections |
| `quarrel_flight_batches_total` | counter | `method`, `status` | Flight RPC batches |
| `quarrel_flight_bytes_total` | counter | `method`, `direction` | Arrow payload bytes |
| `quarrel_flight_batch_duration_seconds` | histogram | `method` | Flight batch latency |
| `quarrel_sse_streams_active` | gauge | — | Open SSE streams |
| `quarrel_process_resident_bytes` | gauge | — | Process RSS |
| `quarrel_engine_errors_total` | counter | `code` | Typed engine errors |
| `quarrel_health_checks_total` | counter | `check`, `status` | Probe outcomes |

Alert rules: high 5xx rate, high TTFT p95, KV-cache saturation, Flight error Rate, model load
failures and sustained RSS growth. The dashboard has panels for request rate/errors/latency, TTFT,
decode throughput, KV saturation, Flight bytes, layer offload, model load and RSS.

---

## 8. Local developer experience

### 8.1 Make targets

`make help` (default) lists all targets. Highlights:

| Target | Purpose |
|--------|---------|
| `tools` / `tools-brew` | Install Homebrew formulas (§8.2); `tools-cargo` installs cargo-only tools; `tools-miri` adds nightly Miri |
| `check-tools` | Report missing required binaries with the command to fix them |
| `makehooks` / `unmakehooks` | Install/remove `.git/hooks/pre-commit` (respects `core.hooksPath`) |
| `precommit` | Run the pre-commit hook manually |
| `build`, `build-release` | `cargo build [--release] --workspace --locked` |
| `test` | `cargo nextest run --workspace` (falls back to `cargo test --workspace`) |
| `test-benchtool` | Go/Python tooling tests: `gofmt`, `go vet`, `go test`, `unittest`, profile dry-run |
| `bench-quality`, `bench-performance`, `bench-regression` | Replay quality/performance profiles through the Go benchtool |
| `lint`, `fmt`, `fmt-check` | clippy with `-D warnings`, rustfmt apply/check |
| `shellcheck` | Shellcheck every tracked shell script, including the pre-commit hook |
| `audit`, `deny`, `security` | `cargo audit`, `cargo deny check`, both |
| `coverage`, `bench`, `fuzz`, `miri`, `mutants` | quality and performance deep dives |
| `openapi-check`, `metrics-check` | contract/drift gates |
| `docker-build`, `docker-up`, `docker-down`, `docker-logs` | local monitoring stack |
| `helm-lint`, `helm-template` | chart validation |
| `ci` | the full local gate sequence; remote GitHub Actions is disabled here |
| `clean` | remove build artefacts (`cargo clean`, generated docs, caches) |
| `distclean` | `clean` plus tool-built caches and local secrets (never tracked files) |
| `links` | Print upstream/API/monitoring URLs |

### 8.2 Tools installed by `make tools`

Homebrew formulas: `cargo-nextest`, `cargo-deny`, `cargo-audit`, `bacon` (the maintained
`cargo-watch` replacement), `cargo-llvm-cov`, `cargo-edit`, `cargo-mutants`, `cargo-bloat`,
`cargo-outdated`, `taplo`, `yq`, `jq`, `shellcheck`, `helm`. `make tools-cargo` adds `cargo-fuzz`,
`cargo-udeps` and `cargo-geiger`, which Homebrew does not package. `make tools-miri` installs the
nightly toolchain with the `miri` and `rust-src` components. The benchmark tooling additionally
requires Go ≥ 1.24 and Python ≥ 3.11 (both use their standard libraries only).
Dependabot opens weekly Cargo PRs; `arrow`/`arrow-flight`, `tonic`/`prost`, the axum/tower/hyper
stack, `metrics`/`tracing` and `utoipa` are grouped so compatible versions land together.

### 8.3 Pre-commit hook

`scripts/pre-commit` is a dependency-free Bash script (shellchecked by local `make shellcheck`). On every `git commit` it:

1. refuses to run if `cargo` is missing, pointing at `make tools`;
2. runs `cargo fmt --all -- --check` (fast, deterministic);
3. runs `cargo test --workspace --lib --bins` — **unit tests are mandatory**;
4. prints a clear summary and exits non-zero on the first failure.

`make makehooks` installs it through `git rev-parse --git-path hooks`, so it also works with git
worktrees and a custom `core.hooksPath`. Heavier checks (clippy, audit, fuzz, Helm, OpenAPI drift)
run in local `make ci` so commits stay fast.

---

## 9. Risks and mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Arrow version churn between `arrow` and `arrow-flight` | Build breaks on upgrade | Single workspace version pin; ABI test in P4-06; Dependabot groups the pair |
| `unsafe` SIMD/FFI defects | UB in hot path | Confine to `quarrel-simd`, `// SAFETY` comments, miri + fuzz + scalar oracle |
| Async cancellation loses KV state | Wrong tokens after client disconnect | `CancellationToken`, sequence IDs, per-request KV ownership and rollback tests |
| JSON path reintroduces copies | Zero-copy claim invalid | Allocator-count assertion in P4-08 and P8-03 |
| Numerical drift vs Go | Silent accuracy regression | Oracle gate P1-03 with pinned fixtures and tolerance policy in P3 |
| Crate MSRV drift | CI breaks on stable bumps | Exact toolchain pin + MSRV job in P8-05 |
| Model files with untrusted metadata | Panic / OOM | Checked arithmetic, bounded allocations, fuzz target for GGUF parser |
| Dashboard/metric drift | Blind spots in production | `make metrics-check` compares code, alerts and dashboard |

---

## 10. Quick reference

```bash
# First-time setup
make tools                 # Homebrew dev tools
make makehooks             # install the unit-test pre-commit hook
make check-tools           # verify the toolchain

# Everyday loop
make fmt lint test         # formatting, clippy, unit/integration tests
make build-release         # optimised binary
make precommit             # run the same checks the hook runs

# Containers and cluster
make docker-build docker-up
make helm-lint helm-template

# Gate tooling and performance checks
make test-benchtool
make bench-quality
make bench-performance

# Full gate
make ci
```

**Links:** [upstream repository](https://github.com/23skdu/quarrel) ·
[upstream architecture](https://github.com/23skdu/quarrel/blob/main/docs/architecture.md) ·
[Arrow Flight RPC](https://arrow.apache.org/docs/format/Flight.html) ·
[OpenAI API reference](https://platform.openai.com/docs/api-reference) ·
[OpenAPI 3.1](https://spec.openapis.org/oas/v3.1.0) ·
[Rust API guidelines](https://rust-lang.github.io/api-guidelines/) ·
[Cargo book](https://doc.rust-lang.org/cargo/)


---

## 15. Performance parity with llama.cpp/Ollama (P0)

- [x] **P15-01** *(P0 · release blocker)* Multi-threaded matvec kernels: parallelize Q4_K/Q5_0/Q5_K/Q6_K/K-quant matvecs across CPU cores with work-stealing and deterministic reduction.
- [x] **P15-02** *(P0 · release blocker)* Threaded GEMV: add a threaded GEMV path for decode and prefill with configurable thread count (`--threads`) and NUMA-aware scheduling.
- [x] **P15-03** *(P0 · release blocker)* Better cache blocking: tune tile sizes and prefetching for L1/L2/L3 on x86_64 and AArch64; add iai-callgrind regression gates.
- [x] **P15-04** *(P0 · release blocker)* Quantized attention: implement Q8/Q4 KV attention and fused dequant-attention kernels to reduce decode bandwidth.
  - [x] **P15-04a** *(P0 · release blocker)* Add a quantized KV storage enum (`KvQuant::F32/F16/Q8_0/Q4_0`) and per-layer quantized buffers in `KvCache`.
  - [x] **P15-04b** *(P0 · release blocker)* Implement Q8_0/Q4_0 KV append (quantize on write) with scale metadata.
  - [x] **P15-04c** *(P0 · release blocker)* Implement dequant-on-read attention for Q8/Q4 KV and verify against f32 within tolerance.
  - [x] **P15-04d** *(P0 · release blocker)* Add fused dequant-attention kernels and SIMD dispatch.
  - [x] **P15-04e** *(P0 · release blocker)* Add config flag, tests, and benchmarks for quantized attention.
- [x] **P15-05** *(P0 · release blocker)* HTTP/runtime benchmark harness: auto-discover models in `quarrel-server`, expose tok/s metrics, and add `make bench-engines` comparing against Ollama and llama.cpp.


---

## 16. Nvidia Nemotron model family support (P0)

- [x] **P16-01** *(P0 · release blocker)* Add Nemotron architecture routing and chat template presets in `quarrel-core` (architecture id, aliases, hybrid markers).
- [x] **P16-02** *(P0 · release blocker)* Extend GGUF tensor-name mapping and matvec dispatch for Nemotron-specific quant layouts (including any custom block formats).
- [x] **P16-03** *(P0 · release blocker)* Update native runtime forward pass and KV-cache geometry for Nemotron (attention, MoE, and sliding-window handling).
- [x] **P16-04** *(P0 · release blocker)* Add tokenizer/chat-template tests and golden outputs for Nemotron variants.
- [x] **P16-05** *(P0 · release blocker)* Add model-resolver fixtures and documentation for downloading/serving Nemotron GGUFs.


---

## 17. Cosmos3-Edge, Alpamayo 2 Edge & Raspberry Pi Zero support (P0)

- [x] **P17-01** *(P0 · release blocker)* Add Cosmos3-Edge and NVIDIA Alpamayo 2 Edge architecture routing and runtime support.
- [ ] **P17-02** *(P0 · release blocker)* Audit 32-bit `usize` safety and pointer-width assumptions across `quarrel-core`, `quarrel-gguf`, and `quarrel-runtime` for ARMv6 (`arm-unknown-linux-gnueabihf` / Raspberry Pi Zero).
- [ ] **P17-03** *(P0 · release blocker)* Ensure scalar fallback compiles cleanly on ARMv6 without NEON/AArch64 intrinsics.
- [ ] **P17-04** *(P0 · release blocker)* Add low-RAM (512 MB) KV-cache/mmap limits and CLI flags for Raspberry Pi Zero deployment.
- [ ] **P17-05** *(P0 · release blocker)* Add cross-compilation target (`make build-pi-zero`) and verification tests.
