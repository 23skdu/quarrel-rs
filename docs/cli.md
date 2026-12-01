# Command-line interface

This document describes the binaries shipped by `quarrel-rs` and their common flags. All binaries are
built with `cargo build --release` (or the `make build-release` target) and live in `target/release/`.

## `quarrel-server`

The OpenAI-compatible HTTP + Arrow Flight control plane.

```sh
quarrel-server [--listen 0.0.0.0:8080] [--flight-listen 0.0.0.0:50051] [--models-dir ./models] [--log-json] [--api-key SECRET] [--cuda] [--gpu-layers N] [--draft-model PATH]
```

Environment variables (prefix `QUARREL_`): `QUARREL_LISTEN` (default `0.0.0.0:8080`),
`QUARREL_FLIGHT_LISTEN` (default `0.0.0.0:50051`), `QUARREL_MODELS_DIR` (default `./models`),
`QUARREL_LOG_JSON` (default `false`), `QUARREL_API_KEY` (optional bearer token),
`QUARREL_CUDA`, `QUARREL_GPU_LAYERS`, `QUARREL_DRAFT_MODEL`, `QUARREL_LONGBOW_ENDPOINT`,
`QUARREL_LONGBOW_META_ENDPOINT`, and `QUARREL_PRINT_OPENAPI`. See
`crates/quarrel-server/src/config.rs` and `crates/quarrel-core/src/config.rs` for the full surface.

Endpoints: `/`, `/healthz`, `/readyz`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`,
`/v1/embeddings`, `/v1/rerank`, `/openapi.json`, `/docs`, `/metrics`, `/api/generate`, `/api/chat`.

## `quarrel-generate`

Generate text from a real GGUF model using the native runtime.

```sh
quarrel-generate /path/to/model.gguf "prompt text" [--chat] [--ids] [--max-tokens N] [--temperature T] [--cuda] [--gpu-layers N] [--draft-model PATH]
```

Examples:

```sh
cargo run --release -p quarrel-runtime --bin quarrel-generate -- \
  /path/to/SmolLM2-360M-Instruct-Q4_K_M.gguf \
  "What is the capital of France?" --chat --ids

# With CUDA GPU-resident acceleration (full offload or partial -n/--gpu-layers split):
cargo run --release -p quarrel-runtime --bin quarrel-generate --features cuda -- \
  /path/to/model.gguf "prompt" --chat --cuda --gpu-layers 24
```

## `quarrel-tokens`

Tokenize and print token ids for a prompt.

```sh
quarrel-tokens /path/to/model.gguf "prompt text" [--chat]
```

## `quarrel-quantize`

Quantize an F32/F16 GGUF to a lower precision.

```sh
quarrel-quantize input.gguf output.gguf --target q4_k   # q4_k | q6_k | q8_0 | f16 | f32
```

## GPU acceleration

Build with `--features cuda` (requires the CUDA toolkit and `cudarc`):

```sh
cargo build --release -p quarrel-runtime --features cuda
cargo test -p quarrel-runtime --features cuda
cargo test -p quarrel-backend-cuda
```

At runtime, `InferenceSession::enable_cuda()` activates device projections, while `GpuForwardPass`
provides a device-resident forward pass with dynamic `-ngl` layer offload (`with_gpu_layers`), VRAM
budget enforcement (`with_config`), and hot-swappable GPU LoRA adapters. Pass `--cuda` (and
optionally `--gpu-layers N`) to `quarrel-generate`.

## Common make targets

- `make build` / `make build-release` — build the workspace.
- `make test` — run all tests.
- `make run` — start `quarrel-server` on `:8080`.
- `make ci` — full local gate (fmt, clippy, tests, security, OpenAPI, metrics, Helm, containers).
- `make fuzz-smoke` — 5-second libFuzzer smoke run across every fuzz target.
- `make sbom` — generate a CycloneDX SBOM at `artifacts/sbom.json`.
- `make bench-compare` — run `scripts/bench_compare.py` (requires running servers).

See `make help` for the complete list.
