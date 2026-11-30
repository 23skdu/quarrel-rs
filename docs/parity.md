# quarrel-rs parity report

Status: **draft** — generated from the current `main` tip. Updated as Go oracle
fixtures and integration runs land.

## 1. Scope

This report tracks semantic parity between `quarrel-rs` and the upstream Go
engine (`23skdu/longbow-quarrel`). It is a release gate: a `v*` tag is eligible
only when this document is current (see `docs/gates.md` §5.4).

## 2. Oracle fixtures (`P1-03`)

The Go oracle fixtures live under `tests/oracle/` and are consumed by
`make oracle-gate` (a fail-fast presence check).

| Fixture | Status | Notes |
|---|---|---|
| `tests/oracle/logits.json` | pending | requires a Go-oracle capture run |
| `tests/oracle/tokens.json` | pending | requires a Go-oracle capture run |
| `tests/oracle/kv_blocks.json` | pending | requires a Go-oracle capture run |

`make oracle-gate` currently reports these as missing; recording them is tracked
under `P13-08` / `P1-03`.

## 3. Kernel parity

- CPU SIMD: `quarrel-simd` dispatched kernels (dot, softmax, argmax) agree with
  the scalar oracle up to floating-point rounding; see
  `crates/quarrel-simd/src/tests.rs` (`all_available_kernels_match_scalar_oracle`,
  `dispatch_forces_each_mode_and_is_stable`).
- CUDA: `crates/quarrel-backend-cuda` matvec/RMSNorm/RoPE/SiLU/attention parity
  tests pass against the CPU reference (see `tests/real_models.rs` and backend
  unit tests).
- Metal: not yet implemented (`P6-03`).

## 4. Generation parity

- Native runtime runs real Gemma 3 270M and SmolLM2 360M Q4_K_M models to
  greedy, coherent output (`quarrel-runtime`, `real_models` integration tests
  gated on `QUARREL_MODEL_DIR`).
- `GpuForwardPass` produces bit-identical (within tolerance) logits to the CPU
  path for Gemma 3 / SmolLM2 on real weights (`gpu_forward_pass_matches_cpu_logits`).

## 5. Flight / Agent plane parity

- Arrow Flight `generate`, `embed`, and `kv/blocks` round-trip verified by
  `crates/quarrel-server/tests/flight_server_integration.rs`.
- Embedding schema uses `FixedSizeList<Float32, D>` with `D` chosen per request.

## 6. Open gaps

- Go oracle fixtures unrecorded (`P1-03`).
- Metal backend absent (`P6-03`).
- Mutation testing not yet at zero surviving mutants (`P8-02`).
- Coverage floors do not yet include `quarrel-runtime`, `quarrel-flight`, and
  `quarrel-backend-cuda` runs in CI (targets added in `make coverage-floors`).

## 7. Reproduction

```bash
make oracle-gate
make accuracy-gate
cargo test --workspace --locked
```