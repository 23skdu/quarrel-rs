# Command-line interface

This document describes the binaries shipped by `quarrel-rs` and their common flags. All binaries are
built with `cargo build --release` (or the `make build-release` target) and live in `target/release/`.

## `quarrel-server`

The OpenAI-compatible HTTP + Arrow Flight control plane.

```sh
quarrel-server [--config config.toml] [--model-dir ./models]
```

Environment variables (prefix `QUARREL_`): `QUARREL_MODEL_DIR`, `QUARREL_PORT` (default 8080),
`QUARREL_AUTH_TOKEN`, `QUARREL_RATE_LIMIT`. See `crates/quarrel-core/src/config.rs` for the full
surface.

Endpoints: `/healthz`, `/readyz`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`,
`/v1/embeddings`, `/openapi.json`, `/docs`, `/metrics`, `/api/generate`, `/api/chat`.

## `quarrel-generate`

Generate text from a real GGUF model using the native runtime.

```sh
quarrel-generate /path/to/model.gguf "prompt text" [--chat] [--ids] [--max-new-tokens N] [--temperature T]
```

Examples:

```sh
cargo run --release -p quarrel-runtime --bin quarrel-generate -- \
  /path/to/SmolLM2-360M-Instruct-Q4_K_M.gguf \
  "What is the capital of France?" --chat --ids

# With CUDA acceleration:
cargo run --release -p quarrel-runtime --bin quarrel-generate --features cuda -- \
  /path/to/model.gguf "prompt" --chat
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
cargo test -p quarrel-runtime --features cuda --test real_models
```

At runtime, `InferenceSession::enable_cuda()` activates the device; `GpuForwardPass` provides a
fully device-resident forward pass for the native runtime. When no device is available the runtime
falls back to the CPU path transparently.

## Common make targets

- `make build` / `make build-release` — build the workspace.
- `make test` — run all tests.
- `make run` — start `quarrel-server` on :8080.
- `make ci` — full local gate (fmt, clippy, tests, fuzz smoke, contracts).
- `make sbom` — generate a CycloneDX SBOM at `artifacts/sbom.json`.
- `make bench-compare` — run `scripts/bench_compare.py` (requires running servers).

See `make help` for the complete list.
EOF
echo done