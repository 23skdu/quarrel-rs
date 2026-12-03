<!-- markdownlint-disable MD033 MD041 -->
<img src="docs/assets/quarrel_logo.png" alt="quarrel-rs logo (shared with the upstream quarrel project)" width="720" />

# quarrel-rs

Apache Arrow based inference engine in Rust — a clean-room rewrite of
[quarrel](https://github.com/23skdu/quarrel), sharing that project's logo and
brand identity.

> **Status: v1.0.0 released.** Every roadmap item is complete. The OpenAI-compatible HTTP plane,
> embedded WebUI, Ollama shims, generated OpenAPI contract, Prometheus registry, Arrow Flight
> service, container variants, compose stack and Helm chart are implemented and tested.
> `quarrel-core`, `quarrel-simd`, `quarrel-gguf`, `quarrel-engine`, `quarrel-runtime`,
> `quarrel-flight`, `quarrel-observability`, and the CPU/CUDA/Metal/ROCm/Vulkan backends provide
> the domain model, kernels, GGUF reader, sampler, native model runtime, telemetry and vector plane.
> Go oracle parity (logits, sampled tokens and paged KV digests), the real-GGUF accuracy/RSS gates,
> Metal MSL kernels, mutation testing and the remaining release gates are verified in
> [docs/parity.md](docs/parity.md); see [docs/roadmap.md](docs/roadmap.md) for the closed plan.

## What works today

- `quarrel-server`: axum API with `/healthz`, `/readyz`, `/v1/models`, chat/completions/embeddings/
  rerank, SSE streaming, grammar-constrained tool calls, speculative decoding, `/metrics`,
  OpenAI-shaped errors, bearer-token auth, rate limiting and graceful shutdown. Real GGUF models are
  served by the native runtime, with the deterministic `ReferenceBackend` retained for contract
  fixtures; optional OTLP tracing is enabled with the `otel` feature.
- `quarrel-runtime`: native, mmap-backed GGUF inference without FFI. It runs real Gemma 3 270M and
  SmolLM2 360M Q4_K_M models to greedy, coherent output and ships `quarrel-generate` plus
  `quarrel-tokens` CLIs. Q4_K/Q5_0/Q5_K/Q6_K/K-quant matvecs are SIMD-dispatched across AVX-512,
  AVX2/FMA, SSE2, NEON and scalar backends.
- Generated OpenAPI 3.1 document at `/openapi.json` with Swagger UI at `/docs`; contract replay
  tests and fuzz targets (`gguf_parse`, `sampling_params`, `arrow_ipc`) are green.
- Prometheus metrics on the same port; compose stack with Prometheus + Grafana provisioning and a
  documented dashboard ([metrics](docs/metrics.md)).
- Helm chart with deployment, service, model PVC, GPU resources, probes, NetworkPolicy, HPA,
  ServiceMonitor and PrometheusRule.
- Reproducible CPU, CUDA-base and distroless container images ([containers](docs/containers.md)).
- `quarrel-core` (typed IDs, config, universal resolver, chat templates), `quarrel-simd`
  (runtime-dispatched kernels and AMX tiled GEMM), `quarrel-gguf` (GGUF v1–v3 read/write,
  mmap-backed tensor views, quant/GPTQ/AWQ kernels and `quarrel-quantize` CLI),
  `quarrel-engine` (scheduler, batch backend trait, block-table KV, radix prefix cache, sampler,
  speculative decoding, vector store, reference backend), `quarrel-observability` (§7 metric
  constants, Prometheus recorder, safe RSS queries, tracing + OTLP), `quarrel-backend-cpu`,
  `quarrel-backend-cuda`, `quarrel-backend-metal`, `quarrel-backend-rocm`,
  `quarrel-backend-vulkan`, and `quarrel-flight` (Arrow schemas, adapters, Longbow split-port
  client, tonic Flight service and generate/embed/KV paths).
- `pythonsdk/`: `pyarrow.flight` client with generate/embed round trips, health action and a notebook
  example, verified against the local Flight example server.
- Developer tooling: `make tools`, `make makehooks` (unit-test pre-commit hook), `make ci`.
  Local `make ci` is authoritative in this environment; remote GitHub CI is disabled.
- Reproducible quality/performance checks via the Go `benchtool` and `scripts/bench.py`
  (see [performance](docs/performance.md) and [test plan](docs/testplan.md)).

## Quick start

```bash
make tools            # install Homebrew dev tools (idempotent)
make makehooks        # install the pre-commit hook that runs unit tests
make check-tools      # verify the toolchain
make fmt lint test    # local developer loop
make run              # http://localhost:8080/docs
```

Containerised monitoring stack:

```bash
make docker-up        # quarrel :8080, Prometheus :9090, Grafana :3000 (admin/admin)
make docker-down
make helm-lint helm-template
```

Place `.gguf` models in `./models/` (mounted read-only into the container and chart).

Generate from a real Q4_K_M model with the native runtime (no model files are committed):

```bash
cargo run --release -p quarrel-runtime --bin quarrel-generate -- \
  /path/to/SmolLM2-360M-Instruct-Q4_K_M.gguf \
  "What is the capital of France?" --chat --ids
cargo run --release -p quarrel-runtime --bin quarrel-tokens -- \
  /path/to/gemma-3-270m-it-Q4_K_M.gguf \
  "What is the capital of France?" --chat
```

Golden-token checks are opt-in because they need those two public model files:

```bash
QUARREL_MODEL_DIR=/path/to/models \
  cargo test -p quarrel-runtime --test real_models -- --nocapture
```

## Interfaces

| Interface | Endpoint | Status |
|-----------|----------|--------|
| OpenAI-compatible HTTP | `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/rerank`, `/v1/models` | Implemented over the native GGUF runtime and the reference backend, including grammar-constrained tool calls and Go oracle parity |
| OpenAPI 3.1 / Swagger UI | `/openapi.json`, `/docs` | Implemented from handlers |
| Embedded WebUI | `/` | Implemented (self-contained HTML, no CDN) |
| Ollama compatibility | `/api/generate`, `/api/chat` | Implemented with NDJSON streaming over native GGUF and reference backends |
| Prometheus | `/metrics` | Implemented (control-plane + runtime metrics; §7 names contract-checked) |
| Arrow Flight (gRPC) | `/quarrel/v1/generate`, `/quarrel/v1/embed`, `/quarrel/v1/kv/blocks`, `/quarrel/v1/health` | Implemented; schemas in [api/flight-schema.md](api/flight-schema.md), client in [pythonsdk](pythonsdk/README.md) |

## Layout

```text
crates/quarrel-core/           domain model, config, resolver, chat templates, safety audits
crates/quarrel-simd/           scalar oracle, runtime-dispatched AVX2/AVX-512/NEON and AMX GEMM
crates/quarrel-gguf/           GGUF v1–v3 parser/writer, mmap tensor views, quant/GPTQ/AWQ kernels
crates/quarrel-engine/         scheduler, paged KV, radix prefix cache, sampler, grammar, vector store
crates/quarrel-runtime/        native mmap GGUF inference, LoRA, MoE, speculative decoding, CLIs
crates/quarrel-backend-*/      CPU, CUDA, Metal, ROCm and Vulkan execution backends
crates/quarrel-flight/         Arrow Flight schemas, zero-copy adapters, Longbow export, gRPC service
crates/quarrel-api/            OpenAI/Ollama DTOs, service, rate limiter, SSE, embedded WebUI
crates/quarrel-observability/  canonical §7 metric constants, Prometheus recorder, tracing + OTLP
crates/quarrel-oracle/         Go-oracle fixture comparator
crates/quarrel-server/         HTTP + Flight control-plane binary and library
crates/quarrel-cli/            unified `quarrel` CLI (serve/generate/tokens/quantize/bench)
api/                           Arrow Flight schema + generated OpenAPI document
pythonsdk/                     pyarrow.flight client, schema specs, examples and tests
cmd/benchtool/                 Go runner for quality/performance checks
config/benchtool/              JSON profiles consumed by benchtool
deploy/                        Prometheus scrape config and alert rules
grafana/                       Canonical Grafana dashboard and provisioning files
helm/quarrel/                  Kubernetes chart (includes a copy of the dashboard ConfigMap)
scripts/                       pre-commit hook, bench.py driver and helpers
docs/README.md                 documentation index and local validation model
docs/roadmap.md                phased rewrite plan, parity matrix and quality gates
docs/architecture.md           Rust package graph and model/inference/switching flows
docs/parity.md                 v1.0.0 Go-oracle and real-model parity report
docs/gates.md                  CI/CD gate reference
docs/containers.md             CPU/CUDA/distroless image variants and reproducible builds
docs/metrics.md                dashboard panels, alert rules and emitted vs reserved metrics
docs/performance.md            benchmark methodology and baseline workflow
docs/testplan.md               master test plan and benchtool usage
```

## Links

- [Documentation index](docs/README.md)
- [Technical roadmap](docs/roadmap.md)
- [Architecture and package graph](docs/architecture.md)
- [Native GGUF runtime](docs/runtime.md)
- [CI/CD gates](docs/gates.md)
- [Container images](docs/containers.md)
- [Metrics and dashboards](docs/metrics.md)
- [Performance testing](docs/performance.md)
- [Test plan](docs/testplan.md)
- [Arrow Flight contract](api/flight-schema.md)
- [Python Flight SDK](pythonsdk/README.md)
- [Upstream Go engine](https://github.com/23skdu/quarrel)
- [Rust API guidelines](https://rust-lang.github.io/api-guidelines/)

## License

This project is released into the public domain under the [Unlicense](https://unlicense.org). See [LICENSE](LICENSE) for details.
