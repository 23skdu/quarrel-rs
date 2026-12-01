# Go oracle fixtures (`P1-03`)

This directory holds the recorded Go-engine vectors for roadmap `P1-03` and `P2-06`, captured
from upstream `github.com/23skdu/quarrel` (`CPUEngine`, `Sampler`, and `PagedKVCache`) and
verified by `make oracle-gate` (`cargo test --locked -p quarrel-runtime --test oracle_parity`).

Expected files:

- `logits.json` — FP32 logits per recorded case, with model identifier, prompt token IDs and
  absolute/relative tolerances from the roadmap.
- `tokens.json` — deterministic sampled token IDs for the same cases and seeds.
- `kv_blocks.json` — KV block bytes or their SHA-256 digests where the codec is deterministic.

Each file must be small, checked in and generated once from the Go engine; tests must never download
fixtures. Point the gate at an alternative directory with `QUARREL_ORACLE_DIR=/path/to/fixtures` when
recorded vectors are kept outside the repository.

The Rust-side accuracy gate is independent: `make accuracy-gate` replays the real Q4_K_M greedy
goldens and requires `QUARREL_MODEL_DIR` with `smollm2-360m-q4_k_m.gguf` and
`gemma-3-270m-it-q4_k_m.gguf`. Those model binaries are never committed.
