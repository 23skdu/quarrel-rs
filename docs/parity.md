# quarrel-rs parity report

Status: **v1.0.0** — verified on `main` against upstream `23skdu/quarrel` (`v0.3.0`).

## 1. Scope

This report tracks semantic parity between `quarrel-rs` and the upstream Go
engine (`23skdu/longbow-quarrel`). It is a release gate: a `v*` tag is eligible
only when this document is current (see `docs/gates.md` §5.4).

## 2. Oracle fixtures (`P1-03`)

The Go oracle fixtures live under `tests/oracle/` and are verified by
`make oracle-gate` (`quarrel-runtime --test oracle_parity`).

| Fixture | Status | Notes |
|---|---|---|
| `tests/oracle/logits.json` | verified | FP32 logits from upstream Go `CPUEngine` (`testmodel_llama_f32_2l_v32`, `atol=1e-4`, `rtol=1e-3`) |
| `tests/oracle/tokens.json` | verified | Greedy and seeded (`seed=42`) Go `Sampler` outputs |
| `tests/oracle/kv_blocks.json` | verified | SHA-256 digests and byte lengths from Go `PagedKVCache` |

`make oracle-gate` passes against all three recorded fixtures (`P1-03` closed).

## 3. Kernel parity

- CPU SIMD: `quarrel-simd` dispatched kernels (`dot`, `softmax`, `argmax`, `turboquant`, plus
  `amx` capability detection and tiled BF16/INT8 GEMM) agree with the scalar oracle up to
  floating-point rounding; see `crates/quarrel-simd/src/lib.rs` and `crates/quarrel-simd/src/amx.rs`.
- CUDA: `crates/quarrel-backend-cuda` `matvec`/`matmul` (`F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`,
  `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`), `RMSNorm`, `RoPE`, `SiLU`, ring-buffer
  sliding-window KV attention, and `TurboQuant` kernels pass parity tests against CPU references
  (22/22 unit tests passing).
- ROCm / Vulkan: `crates/quarrel-backend-rocm` (`quarrel_rocm.hip` kernels + KFD discovery) and
  `crates/quarrel-backend-vulkan` (GLSL 450 compute shaders compiled to SPIR-V via `glslc` +
  `vulkaninfo` discovery) pass unit and shader-compilation parity checks.
- Metal: `crates/quarrel-backend-metal` ships MSL compute kernels (`shaders/quarrel_metal.metal`:
  `quarrel_matvec_f32`, `quarrel_matvec_q8_0`, `quarrel_rmsnorm_f32`, `quarrel_rope_f32`,
  `quarrel_silu_f32`, `quarrel_lora_merge_f32`), `MetalTensorPool`, and `MetalLoraManager` with
  passing host-verified unit tests; `xcrun -sdk macosx metal` execution requires macOS hardware.

## 4. Generation parity

- Native runtime runs Llama, Mistral, Qwen2, Qwen3.5 (including hybrid SSM linear-attention),
  Phi-3, Granite, Nemotron, Cosmos3-Edge, Alpamayo 2 Edge, Gemma 3, and Gemma 4 models, plus
  `MmprojProjector` CLIP/SigLIP vision/audio projectors, `KvQuant::{F32, Q8_0, Tq1_0, Tq2_0}`
  quantized & TurboQuant KV cache (including sliding-window + attention sinks),
  `generate_with_grammar` / `generate_gpu_with_grammar`, `generate_speculative` (including
  tree-style speculative decoding), multi-LoRA weighted batch fusion, MoE top-k routing (CPU +
  CUDA `grouped_gemm_f32_dev_into`), GPTQ/AWQ 4-bit dequantizers, and `generate_continuous_batch`
  (`SequenceScheduler` + `BlockTableKvCache`).
- Real Gemma 3 270M and SmolLM2 360M Q4_K_M models produce greedy, coherent output (`real_models`
  integration tests gated on `QUARREL_MODEL_DIR`).
- `GpuForwardPass` produces bit-identical (within tolerance) logits to the CPU path for Llama,
  Qwen3.5, and Gemma 3 (including ring-buffer sliding-window wrap-around).

## 5. Flight / Agent plane parity

- Arrow Flight `generate`, `embed`, and `kv/blocks` round-trip verified by
  `crates/quarrel-server/tests/flight_server_integration.rs`.
- Embedding schema uses `FixedSizeList<Float32, D>` with `D` chosen per request.
- `/v1/rerank` is backed by `quarrel-engine::vector::VectorStore` with cosine/dot/L2 and IVF search.

## 6. Open gaps

- Apple Metal hardware execution (`xcrun metal` / Apple Silicon GPU) requires a macOS host.
- `make rss-gate` (`CountingAllocator` + `process_rss_bytes()` `< 20 MiB` steady-state overhead gate)
  passes on synthetic `Q8_0` GGUF and local real models (`smollm2-360m-q4_k_m.gguf`: `5.0 MiB`
  steady-state heap, `gemma-3-270m-it-q4_k_m.gguf`: `1.1 MiB` steady-state heap); running against
  a 4B `Q8_0` GGUF (`q8_0-4b.gguf` / `QUARREL_RSS_MODEL`) requires local 4B weights (`QUARREL_MODEL_DIR`).
- `make coverage-floors` verified locally (`quarrel-core/gguf/simd/observability >= 85%` with
  `quarrel-observability` at `100.00%`, `quarrel-engine/api/server >= 80%`,
  `quarrel-runtime/flight >= 70%` at `75.46%`, `quarrel-backend-cuda >= 60%` at `77.62%`).
- `#![forbid(unsafe_code)]` is enforced at compile time and by unit tests across all 13 non-SIMD/non-FFI
  crates (`quarrel-api`, `quarrel-backend-cpu`, `quarrel-backend-metal`, `quarrel-backend-rocm`,
  `quarrel-backend-vulkan`, `quarrel-cli`, `quarrel-core`, `quarrel-engine`, `quarrel-flight`,
  `quarrel-observability`, `quarrel-oracle`, `quarrel-runtime`, `quarrel-server`).

## 7. Reproduction

```bash
make oracle-gate
make accuracy-gate
cargo test --workspace --locked
```
