# Metrics, alerts and dashboard

This document is the operator's companion to the [section 7 metric contract](roadmap.md).
The canonical dashboard lives in `grafana/dashboards/quarrel-overview.json` and is copied
verbatim into `helm/quarrel/files/quarrel-overview.json` so the Helm chart can publish the
same panel set. Every panel is listed below with its query and the question it answers. All
metric names come from section 7; histograms are queried through their standard `_bucket`
series.

## Emitted contract

All 27 canonical section 7 metrics are registered and emitted across `quarrel-server`,
`quarrel-api`, and `quarrel-flight`:

| Metric | Type | Labels | Source | Status |
|--------|------|--------|--------|--------|
| `quarrel_build_info` | gauge | `version`, `commit`, `arrow_schema` | `quarrel-server` startup (real git commit + Flight schema hash) | emitted |
| `quarrel_requests_total` | counter | `endpoint`, `method`, `status` | HTTP middleware | emitted |
| `quarrel_request_duration_seconds` | histogram | `endpoint`, `status` | HTTP middleware | emitted |
| `quarrel_process_resident_bytes` | gauge | — | Linux `/proc/self/status` (`/proc/self/statm` fallback), macOS `ps -o rss=` (safe Rust) | emitted |
| `quarrel_engine_errors_total` | counter | `code` | HTTP 5xx + native runtime errors | emitted |
| `quarrel_inference_tokens_total` | counter | `model`, `operation` | Native GGUF + ReferenceBackend (`prefill` / `decode`) | emitted |
| `quarrel_inference_duration_seconds` | histogram | `model`, `operation` | Native GGUF + ReferenceBackend | emitted |
| `quarrel_time_to_first_token_seconds` | histogram | `model` | Native GGUF + ReferenceBackend | emitted |
| `quarrel_decode_tokens_per_second` | gauge | `model` | Native GGUF + ReferenceBackend | emitted |
| `quarrel_model_load_duration_seconds` | histogram | `model` | Native GGUF worker init | emitted |
| `quarrel_model_weights_bytes` | gauge | `model` | Native GGUF mapped weight size | emitted |
| `quarrel_gpu_layers_active` | gauge | `model` | Native GGUF CUDA/CPU offload plan | emitted |
| `quarrel_cpu_layers_active` | gauge | `model` | Native GGUF CUDA/CPU offload plan | emitted |
| `quarrel_layer_offload_transfers_total` | counter | `direction` | CUDA layer offload (`host_to_device` / `device_to_host`) | emitted |
| `quarrel_layer_offload_duration_seconds` | histogram | `direction` | CUDA layer offload latency | emitted |
| `quarrel_kv_cache_blocks_used` | gauge | `model`, `pool` | Native runtime & paged KV cache | emitted |
| `quarrel_kv_cache_blocks_capacity` | gauge | `model`, `pool` | Native runtime & paged KV cache | emitted |
| `quarrel_kv_cache_lookups_total` | counter | `model`, `pool` | Prefix/KV cache lookups | emitted |
| `quarrel_kv_cache_hits_total` | counter | `model`, `pool` | Prefix/KV cache hits | emitted |
| `quarrel_kv_cache_evictions_total` | counter | `model`, `pool` | Prefix/KV cache evictions | emitted |
| `quarrel_speculative_tokens_total` | counter | `model`, `outcome` | Speculative verification (`accepted` / `rejected`) | emitted |
| `quarrel_sampling_rejections_total` | counter | `model`, `reason` | Grammar/stop-sequence/vocab rejections | emitted |
| `quarrel_flight_batches_total` | counter | `method`, `status` | `QuarrelFlightService` (`do_put` / `do_get` / `do_action`) | emitted |
| `quarrel_flight_bytes_total` | counter | `method`, `direction` | `QuarrelFlightService` (`in` / `out`) | emitted |
| `quarrel_flight_batch_duration_seconds` | histogram | `method` | `QuarrelFlightService` RPC duration | emitted |
| `quarrel_sse_streams_active` | gauge | `model` | RAII guard across OpenAI SSE & Ollama NDJSON streams | emitted |
| `quarrel_health_checks_total` | counter | `endpoint`, `status` | `/healthz` and `/readyz` handlers | emitted |

The `status` label on `quarrel_requests_total` carries the numeric HTTP status
(e.g. `200`, `503`), which is why the dashboard and alerts use `status=~"5.."`.

## Dashboard panels

Panel titles match the Grafana JSON exactly. All 27 section 7 metrics are emitted and covered
by live exposition tests in `crates/quarrel-observability/src/metrics.rs` and
`crates/quarrel-server/src/metrics.rs`.

| Panel | Query (PromQL) | Status | Operational question |
|-------|----------------|--------|----------------------|
| Request rate | `sum(rate(quarrel_requests_total[5m]))` | emitted | How much HTTP traffic is the control plane serving? |
| Server error rate | `sum(rate(quarrel_requests_total{status=~"5.."}[5m])) / clamp_min(sum(rate(quarrel_requests_total[5m])), 1)` | emitted | What share of requests are failing with 5xx? |
| Resident memory | `quarrel_process_resident_bytes` | emitted | How large is the current process RSS? |
| Build identity | `quarrel_build_info` | emitted | Which binary version, git commit, and Arrow schema revision is running? |
| HTTP latency by endpoint | `histogram_quantile(0.50, sum by (le, endpoint) (rate(quarrel_request_duration_seconds_bucket[5m])))`; `histogram_quantile(0.95, sum by (le, endpoint) (rate(quarrel_request_duration_seconds_bucket[5m])))`; `histogram_quantile(0.99, sum by (le, endpoint) (rate(quarrel_request_duration_seconds_bucket[5m])))` | emitted | Are p50/p95/p99 latencies acceptable per endpoint? |
| Requests by endpoint and status | `sum by (endpoint, status) (rate(quarrel_requests_total[5m]))` | emitted | Which endpoint/status combination generates the traffic or errors? |
| Engine errors by code | `sum by (code) (rate(quarrel_engine_errors_total[5m]))` | emitted | Which typed engine error codes are occurring? |
| Time to first token (p95) | `histogram_quantile(0.95, sum by (le, model) (rate(quarrel_time_to_first_token_seconds_bucket[5m])))` | emitted | How long do users wait before the first token, per model? |
| Decode throughput (tokens/s) | `sum by (model) (quarrel_decode_tokens_per_second)`; `sum by (model) (rate(quarrel_inference_tokens_total{operation="decode"}[5m]))` | emitted | What decode rate is each model sustaining (latest gauge vs 5m average)? |
| KV-cache saturation | `sum by (model, pool) (quarrel_kv_cache_blocks_used) / clamp_min(sum by (model, pool) (quarrel_kv_cache_blocks_capacity), 1)` | emitted | Which KV pool is close to exhaustion and likely to evict? |
| Flight payload bytes | `sum by (method, direction) (rate(quarrel_flight_bytes_total[5m]))` | emitted | How much Arrow payload traffic crosses each Flight method? |
| Flight batches | `sum by (method, status) (rate(quarrel_flight_batches_total[5m]))` | emitted | What is the Flight batch rate and failure mix per method? |
| Layer offload transfers | `sum by (direction) (rate(quarrel_layer_offload_transfers_total[5m]))` | emitted | How often are layers moved host-to-device or device-to-host? |
| Active layers by device | `sum by (model) (quarrel_gpu_layers_active)`; `sum by (model) (quarrel_cpu_layers_active)` | emitted | Is the intended number of layers resident on GPU vs CPU? |
| Layer offload latency (p95) | `histogram_quantile(0.95, sum by (le, direction) (rate(quarrel_layer_offload_duration_seconds_bucket[5m])))` | emitted | Are offload transfers adding tail latency? |
| Model load duration (p95) | `histogram_quantile(0.95, sum by (le, model) (rate(quarrel_model_load_duration_seconds_bucket[5m])))` | emitted | How long do cold/warm model loads take at the tail? |
| Resident memory trend | `max by (instance) (quarrel_process_resident_bytes)` | emitted | Is RSS trending upward over a longer window than the stat panel shows? |
| Inference duration (p95) | `histogram_quantile(0.95, sum by (le, model) (rate(quarrel_inference_duration_seconds_bucket[5m])))` | emitted | What is the end-to-end inference tail latency per model? |
| Mapped model weights | `sum by (model) (quarrel_model_weights_bytes)` | emitted | How many mapped GGUF weight bytes does each model hold? |
| KV-cache lookups | `sum by (model, pool) (rate(quarrel_kv_cache_lookups_total[5m]))` | emitted | How often is the prefix/KV cache consulted? |
| KV-cache hit ratio | `sum by (model, pool) (rate(quarrel_kv_cache_hits_total[5m])) / clamp_min(sum by (model, pool) (rate(quarrel_kv_cache_lookups_total[5m])), 1)` | emitted | What share of KV lookups are served from cache? |
| KV-cache evictions | `sum by (model, pool) (rate(quarrel_kv_cache_evictions_total[5m]))` | emitted | How often does prefix reuse lose blocks to LRU eviction? |
| Speculative tokens | `sum by (model, outcome) (rate(quarrel_speculative_tokens_total[5m]))` | emitted | How many draft tokens are accepted versus rejected? |
| Sampling rejections | `sum by (model, reason) (rate(quarrel_sampling_rejections_total[5m]))` | emitted | Which grammar/vocab constraints are rejecting samples? |
| Flight batch duration (p95) | `histogram_quantile(0.95, sum by (le, method) (rate(quarrel_flight_batch_duration_seconds_bucket[5m])))` | emitted | What is the Arrow Flight batch tail latency per method? |
| Active SSE streams | `sum by (model) (quarrel_sse_streams_active)` | emitted | How many streaming HTTP responses are currently open? |
| Health checks | `sum by (endpoint, status) (rate(quarrel_health_checks_total[5m]))` | emitted | Are liveness/readiness probes succeeding? |
| Roadmap status | n/a (markdown panel) | informational | Summary of active metric panels |

## Alert rules

`deploy/prometheus/alerts/quarrel.rules.yml` enforces both control-plane and engine-plane
section 7 alert rules:

| Alert | Condition | Status |
|-------|-----------|--------|
| `QuarrelHighErrorRate` | 5xx share of HTTP requests > 5% for 5m | active |
| `QuarrelHighChatLatency` | chat completion p95 latency > 2s for 10m | active |
| `QuarrelMemoryGrowth` | RSS derivative > 5 MB/s over 30m for 10m (acute growth) | active |
| `QuarrelUnavailable` | `up{job="quarrel"} == 0` for 2m | active |
| `QuarrelRecordersStale` | build-info timestamp older than 1h | active |
| `QuarrelHighTtftP95` | TTFT p95 > 0.5s for 10m | active |
| `QuarrelKvCacheSaturation` | KV blocks used / capacity > 90% for 10m | active |
| `QuarrelFlightErrorRate` | Flight batches with error/failure status > 5% for 5m | active |
| `QuarrelModelLoadFailures` | engine errors with a model/load/gguf code > 0 for 5m | active |
| `QuarrelSustainedRssGrowth` | RSS derivative > 100 kB/s over 1h for 30m (slow leak) | active |
| `QuarrelSpeculativeLowAcceptance` | speculative accepted token share < 25% over 10m | active |

The Helm chart's optional `PrometheusRule` (`monitoring.prometheusRule.enabled`) ships a
small baseline rule set; the full rules above come from `deploy/prometheus/alerts/`.
Keep both in sync when adding new section 7 metrics.

## Validation

```bash
python3 -m json.tool grafana/dashboards/quarrel-overview.json >/dev/null
yq deploy/prometheus/alerts/quarrel.rules.yml >/dev/null
make metrics-check
```

`make metrics-check` checks all 27 section 7 names across
`crates/quarrel-observability/src/metrics.rs`, the canonical dashboard, the alert rules, and the
byte-identical Helm chart copy, and runs both `quarrel-observability` and `quarrel-server` live
Prometheus exposition unit tests to verify every metric is emitted.
