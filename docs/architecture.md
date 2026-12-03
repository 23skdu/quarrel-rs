# Architecture

This document describes the Rust package graph and the runtime flows for loading a model, serving
inference and switching models. It is the implementation view of the goals in
[the roadmap](roadmap.md); CI enforcement lives in [gates](gates.md).

> **Status legend:** ✅ implemented in the v1.0.0 tree · 🚧 in progress · ⏳ planned. Every package
> in the diagram and table below is implemented and tested on `main`.

## 1. Component packages

Dependencies point **inward only**: transports depend on the engine, the engine depends on
GGUF/SIMD/core, and `quarrel-core` depends on no transport, backend or async runtime.

```mermaid
flowchart TB
    Agent["Agent / Python SDK ✅"] -->|"Arrow Flight over gRPC"| Flight
    Browser["Browser UI"] -->|"HTTP + SSE"| Api
    Sdk["OpenAI-compatible SDK"] -->|"JSON / SSE"| Api

    subgraph Transport["Transport plane"]
        Flight["quarrel-flight ✅<br/>schemas, adapters, tonic service"]
        Api["quarrel-api ✅<br/>axum routes, DTOs, OpenAPI, SSE"]
    end

    subgraph Domain["Domain and orchestration"]
        Engine["quarrel-engine ✅<br/>scheduler, KV, sampler, reference backend"]
        Core["quarrel-core ✅<br/>ids, requests, config, errors, resolver, templates"]
    end

    subgraph Storage["Weights and kernels"]
        Gguf["quarrel-gguf ✅<br/>mmap, GGUF v1-v3, quant views"]
        Simd["quarrel-simd ✅<br/>scalar oracle + dispatched kernels"]
        Weights[("GGUF files<br/>memory-mapped, never fully loaded")]
    end

    subgraph Native["Native real-model path"]
        Runtime["quarrel-runtime ✅<br/>loader, tokenizer, forward, generation"]
        Cli["quarrel-cli / quarrel-generate / quarrel-tokens ✅"]
    end

    subgraph Backends["Execution backends"]
        Cpu["quarrel-backend-cpu ✅<br/>batch CPU forward pass"]
        Cuda["quarrel-backend-cuda ✅<br/>F32/F16/BF16 and Q2_K–Q6_K matvec, RMSNorm, RoPE, SiLU, ring-buffer KV attention, MoE; GPU-resident forward pass"]
        Metal["quarrel-backend-metal ✅<br/>MSL kernels, tensor pool, LoRA manager; macOS only"]
        Rocm["quarrel-backend-rocm ✅<br/>HIP kernels + KFD discovery"]
        Vulkan["quarrel-backend-vulkan ✅<br/>GLSL 450 → SPIR-V compute"]
    end

    subgraph Operations["Process and observability"]
        Server["quarrel-server ✅<br/>thin binary / wiring"]
        Obs["quarrel-observability ✅<br/>metric constants, Prometheus recorder, tracing + OTLP"]
    end

    Api --> Core
    Api --> Engine
    Flight --> Core
    Flight --> Engine
    Engine --> Core
    Engine --> Gguf
    Engine --> Simd
    Gguf --> Core
    Gguf --> Simd
    Gguf --> Weights
    Runtime --> Gguf
    Runtime --> Simd
    Cli --> Runtime
    Engine --> Cpu
    Engine -. "optional feature" .-> Cuda
    Engine -. "macOS only" .-> Metal
    Engine -. "optional feature" .-> Rocm
    Engine -. "optional feature" .-> Vulkan
    Cpu --> Simd
    Server --> Api
    Server --> Flight
    Server --> Core
    Server --> Obs
    Obs -. "instrumentation" .-> Api
    Obs -. "instrumentation" .-> Flight
    Obs -. "instrumentation" .-> Engine
    Obs -. "instrumentation" .-> Gguf
```

### 1.1 Package responsibilities

| Package | Responsibility | Status |
|---------|----------------|--------|
| `quarrel-core` | Typed IDs, request/response models, sampling params, config, chat templates, model resolver, non-exhaustive errors | ✅ |
| `quarrel-simd` | Scalar reference math and runtime-dispatched SIMD; the only home for hot-path `unsafe` | ✅ |
| `quarrel-gguf` | GGUF v1–v3 parser/writer, `memmap2` ownership, typed tensor views, quant kernels, `quarrel-quantize` CLI | ✅ |
| `quarrel-engine` | Scheduler, batch backend trait, paged KV cache, radix prefix cache, sampler with grammar PDA, health audit, architecture router, speculative decoding, reference backend | ✅ |
| `quarrel-runtime` | Native GGUF loader/tokenizer/forward/generation (Llama, Mistral, Qwen2, Qwen3.5 hybrid SSM, Phi-3, Granite, Gemma 3/4, `MmprojProjector`, multi-LoRA, MoE, speculative decoding); `quarrel-generate` and `quarrel-tokens` CLIs | ✅ |
| `quarrel-flight` | Canonical Arrow schemas, zero-copy adapters, generate/embed Flight service and IPC golden fixtures | ✅ |
| `pythonsdk` | `pyarrow.flight` client, pure-Python schema specs and notebook example | ✅ |
| `quarrel-api` | OpenAI/Ollama DTOs, axum handlers, SSE/NDJSON streaming, grammar-constrained tool calls, generated OpenAPI document, embedded WebUI | ✅ |
| `quarrel-server` | CLI/config parsing and process lifecycle; delegates to the libraries above | ✅ |
| `quarrel-cli` | Unified `quarrel` CLI (`serve`, `generate`, `tokens`, `quantize`, `bench`) | ✅ |
| `quarrel-observability` | Canonical §7 metric constants, Prometheus recorder, endpoint-label normalization, safe RSS queries, tracing layers and optional OTLP export; re-exported by `quarrel-server` | ✅ |
| `quarrel-oracle` | Go-oracle fixture loader and tolerance comparator (`logits.json`, `tokens.json`, `kv_blocks.json`) | ✅ |
| `quarrel-backend-cpu` | Batch-aware CPU backend using dispatched SIMD with a deterministic scalar fallback (surrogate weights, not Go parity) | ✅ |
| `quarrel-backend-cuda` | CUDA GPU-resident forward pass and dynamic `-ngl` layer offload (`F32`/`F16`/`BF16`/`Q4_0`/`Q5_0`/`Q8_0`/`Q2_K`–`Q6_K`, MoE grouped GEMM, `TurboQuant`) behind `--features cuda` | ✅ |
| `quarrel-backend-rocm` | AMD ROCm/HIP compute kernels (`quarrel_rocm.hip`: `F32`/`Q8_0` matvec, RMSNorm, RoPE, SwiGLU) + KFD topology discovery | ✅ |
| `quarrel-backend-vulkan` | Vulkan GLSL 450 compute shaders (`matvec_f32`, `matvec_q8_0`, `rmsnorm`, `rope`, `silu`) + SPIR-V validation & device discovery | ✅ |
| `quarrel-backend-metal` | Apple Metal MSL kernels (`quarrel_metal.metal`), `MetalTensorPool`, and `MetalLoraManager` (runtime `xcrun metal` execution requires macOS) | ✅ |

`quarrel-server` is intentionally thin: all behaviour lives in libraries so integration tests and
future binaries can reuse it without starting a process.

## 2. Model loading

A model is an immutable `Arc<Model>` published into a registry. Loading never copies weights into
the heap: `quarrel-gguf` owns a `memmap2::Mmap`, and `TensorView`s are byte slices into that mapping.

```mermaid
sequenceDiagram
    autonumber
    participant Admin as Operator / CLI
    participant Server as quarrel-server
    participant Resolver as quarrel-core::resolver
    participant Gguf as quarrel-gguf
    participant Registry as ModelRegistry
    participant Obs as Observability

    Admin->>Server: load model tag or explicit path
    Server->>Resolver: resolve(tag)
    Resolver->>Resolver: scan config.models_dir roots for *.gguf
    Resolver-->>Server: PathBuf (exact or unique fuzzy match)
    Server->>Gguf: GgufMmap::open(path)
    Gguf->>Gguf: parse magic/version, KV metadata, tensor descriptors
    Gguf->>Gguf: align header to 32-byte boundary
    Gguf-->>Server: mapped model + header
    Server->>Server: build Arc<Model> with quantized TensorViews
    Server->>Registry: publish(model_id, Arc<Model>)
    Registry-->>Server: published model descriptor
    Server->>Obs: model_load_duration_seconds, model_weights_bytes, build_info
    Server-->>Admin: 200 + model descriptor
```

Loading failures are typed (`GgufError`, `CoreError::Resolver`) and mapped to OpenAI-shaped errors
on the HTTP plane. `/readyz` reports `model_loaded = true` only after the registry publish step.

### 2.1 Model discovery order

`quarrel-core::resolver` searches, in order:

1. explicit paths supplied by the caller;
2. `QUARREL_MODELS_DIR` (Helm mounts a PVC here);
3. `~/.cache/llmfit`, llama.cpp model directories, Hugging Face cache and Ollama tags.

Exact file-stem matches win; a case-insensitive substring match is accepted only when unique.

## 3. Inference

Two client planes converge on the same `GenerateRequest`. The Flight path stays Arrow-native; the
HTTP path converts JSON to Arrow once at the edge, then follows the same engine path.

```mermaid
sequenceDiagram
    autonumber
    participant Client as SDK / Agent
    participant Edge as quarrel-api or quarrel-flight
    participant Adapter as Request adapter
    participant Engine as quarrel-engine
    participant KV as PagedKvCache + RadixPrefixCache
    participant Backend as Backend (CPU now, GPU later)
    participant Weights as quarrel-gguf TensorViews
    participant Sampler as Sampler
    participant Obs as Observability

    Client->>Edge: JSON / SSE request or Flight RecordBatch
    Edge->>Adapter: authenticate, validate, resolve model
    Adapter->>Engine: GenerateRequest (Arrow-backed on Flight)
    Engine->>KV: longest_prefix(token_ids)
    KV-->>Engine: cached KV blocks or miss
    Engine->>Backend: forward(batch, kv)
    Backend->>Weights: &[u8] tensor slices
    Weights-->>Backend: weights without allocation
    Backend-->>Engine: logits
    Engine->>Sampler: sample(logits, params, previous_tokens)
    Sampler-->>Engine: Token { id, logprob }
    Engine->>KV: append token, commit block table
    Engine-->>Adapter: token stream
    Adapter-->>Edge: SSE chunk or Arrow RecordBatch
    Edge-->>Client: data: {...} / [DONE] or Flight batches
    Engine->>Obs: tokens_total, TTFT, decode throughput, KV saturation
```

Cancellation is propagated end to end: a dropped HTTP client or cancelled gRPC stream triggers a
`CancellationToken`, which rolls back the per-request KV state and releases its blocks. Every token
carries `request_id` and a monotonic `sequence`, so an Agent can retry `DoGet` and de-duplicate.

### 3.1 Zero-copy boundary

```mermaid
flowchart LR
    A["Agent RecordBatch"] -->|"FlightData frames, no re-encode"| B["Arrow Buffer / bytes::Bytes"]
    B -->|"Buffer::slice_with_length"| C["TensorView / KV bytes"]
    C -->|"&[u8] kernels"| D["logits"]
    D -->|"pre-sized PrimitiveBuilder"| E["response RecordBatch"]
    E -->|"FlightData stream"| F["Agent"]
```

Rules enforced by review, fuzzing and allocation benchmarks:

- no `serde_json` in the Flight hot path;
- no `to_data`, `iter().collect::<Vec<_>>()` or payload-sized allocations;
- output builders are pre-sized and pooled, then frozen into `Arc<RecordBatch>`;
- schema hash is reported in `quarrel_build_info{arrow_schema=...}` and Flight action metadata.

### 3.2 Native GGUF execution path

`quarrel-server` routes real GGUF files through `quarrel-runtime` (CPU or CUDA via
`GpuForwardPass`) and falls back to `quarrel-engine`'s deterministic `ReferenceBackend` for
synthetic fixture files. Standalone Arrow Flight server wiring onto `quarrel-runtime` runs on
`--flight-listen` (`P13-02`):

```mermaid
flowchart LR
    A["GGUF file"] -->|"mmap, no payload copy"| B["quarrel-gguf header/tensors"]
    B --> C["quarrel-runtime ModelConfig + Tokenizer"]
    C --> D["InferenceSession KV cache"]
    D --> E["forward: RMSNorm, RoPE, attention, FFN"]
    E -->|"matvec on &[u8]"| F["quarrel-simd / quarrel-gguf kernels"]
    F --> G["greedy or sampled token ids"]
    G --> H["quarrel-generate / library caller"]
```

Gemma 3 uses NEOX RoPE with separate local/global bases, head-wise QK normalization and GELU-tanh;
SmolLM2 uses interleaved RoPE and SwiGLU. The runtime builds BPE/SPM tokenizers from GGUF metadata,
renders the chat prompt locally and decodes generated ids without downloading a tokenizer. Golden
token sequences for both models are checked by `crates/quarrel-runtime/tests/real_models.rs` when
`QUARREL_MODEL_DIR` points at the two public Q4_K_M files.

### 3.3 SIMD kernel coverage by family

All matvecs use the same runtime-dispatched facade. A forced backend is available for parity tests;
auto mode selects AVX-512F, AVX2/FMA, SSE2, NEON or scalar once per process.

| Families | Quantizations exercised | Hidden widths covered by tests |
|----------|-------------------------|--------------------------------|
| Llama, Mistral | F32, F16, BF16, Q8_0, Q4_0, Q5_0, Q4_K, Q5_K, Q6_K | 640, 960, 1024 |
| Qwen2, Qwen3/3.5 | F16, BF16, Q8_0, Q4_K, Q5_K | 640, 960, 1024 |
| Gemma 3/4 | F16, BF16, Q8_0, Q4_K, Q6_K | 640, 960, 1024 |
| Phi-3, Granite | F16, Q8_0, Q5_0, Q4_K, Q6_K | 640, 960, 1024 |
| SmolLM2 | F32, Q8_0, Q5_0, Q6_K | 960 |

`quarrel-gguf::matvec::tests::popular_model_family_kernels_are_all_dispatched` asserts the dispatch
table for every entry above, while `matvec_model_row_widths` checks numerical parity against a
dequantized oracle for non-multiple row widths and K-quant blocks that straddle rows.

### 3.4 Element-size audit

`quarrel-core::element_size` is the machine-readable precision contract enforced by unit tests:

| Backend | Weights | Activations | Positions | Block tables |
|---------|---------|-------------|-----------|--------------|
| CPU | F32 | F32 | F32 | F32 |
| CUDA | F16 | F32 | F32 | F32 |
| Metal | F16 | F16 | F32 | F32 |

Positions and paged-KV block tables are addressing metadata and stay F32 on every backend. The table
covers P6-05; CUDA kernel parity is verified in `P6-01`/`P6-02`/`P10-04`, and Metal MSL kernel
source, `MetalTensorPool`, and `MetalLoraManager` are verified in `P6-03`/`P3-09`.

## 4. Switching models

Switching is an **atomic registry swap**, not an in-place mutation. In-flight requests finish or are
cancelled against the old immutable model; new requests see only the new one.

```mermaid
sequenceDiagram
    autonumber
    participant Admin as Operator / CLI
    participant Server as quarrel-server
    participant Queue as Bounded request queue
    participant Registry as ModelRegistry
    participant Engine as quarrel-engine
    participant Caches as KV + prefix caches
    participant Gguf as quarrel-gguf
    participant Obs as Observability

    Admin->>Server: switch to model B
    Server->>Queue: stop admission, drain in-flight requests
    Queue-->>Server: in-flight finished or cancelled
    Server->>Registry: unpublish model A
    Registry->>Engine: drop Arc<Model> references
    Engine->>Caches: invalidate KV + prefix entries owned by A
    Registry->>Gguf: drop GgufMmap A (munmap on last reference)
    Server->>Gguf: load model B (model-loading flow)
    Gguf-->>Server: Arc<Model B>
    Server->>Caches: optional prefix warm-up for B
    Server->>Registry: publish model B atomically
    Server->>Queue: resume admission
    Server->>Obs: weights_bytes, load_duration, health checks
    Server-->>Admin: switched: B
```

Why this shape:

- `Arc<Model>` means a long-running decode cannot observe a half-unloaded mapping.
- Bounded queues make drain time predictable; `--queue-depth` caps memory and latency.
- Per-model cache namespaces prevent a prefix hit on model A from being reused by model B.
- A failed load of B leaves A published and returns a typed error; there is no empty intermediate
  state.

## 5. Observability cross-cut

Metrics are declared once in `quarrel-observability::metrics` (re-exported as
`quarrel-server::metrics`) and consumed by `quarrel-api`, `quarrel-flight`, `quarrel-server`,
alerts, the canonical `grafana/dashboards/quarrel-overview.json` and the byte-identical Helm chart
copy; `make metrics-check` fails when code, rules or panels drift. Tracing spans carry `request_id`,
`model`, `seq` and `operation`, never prompt text at the default level. The optional `otel` feature
exports OTLP spans and propagates W3C `traceparent` over HTTP and Flight; see [runtime](runtime.md)
for the feature flags and [gates](gates.md) for the enforced checks. Roadmap §7 defines the
canonical metric names.

## 6. Relationship to the roadmap

| Roadmap phase | Packages touched |
|---------------|------------------|
| P1 | `quarrel-core`, fuzz harness |
| P2 | `quarrel-gguf`, `quarrel-simd` |
| P3 | `quarrel-engine` |
| P4 | `quarrel-flight` |
| P5 | `quarrel-api`, `quarrel-server` |
| P6 | backend crates, `quarrel-simd` |
| P7 | `quarrel-observability`, chart/dashboard assets |
| P8/P9 | gates, release artefacts |
