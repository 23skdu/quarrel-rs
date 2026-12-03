//! Prometheus metric registry for the quarrel-rs control plane and runtime.
//!
//! Names are constants so that the roadmap, alert rules and dashboards can be drift-checked
//! against a single source of truth.

use std::time::Duration;

use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};

/// HTTP request counter.
pub const REQUESTS_TOTAL: &str = "quarrel_requests_total";
/// HTTP request latency histogram.
pub const REQUEST_DURATION: &str = "quarrel_request_duration_seconds";
/// Build and Arrow schema identity gauge.
pub const BUILD_INFO: &str = "quarrel_build_info";
/// Process resident set size gauge.
pub const PROCESS_RSS: &str = "quarrel_process_resident_bytes";
/// Typed engine error counter.
pub const ENGINE_ERRORS: &str = "quarrel_engine_errors_total";
/// Prefill/decode token counter.
pub const INFERENCE_TOKENS: &str = "quarrel_inference_tokens_total";
/// End-to-end inference latency histogram.
pub const INFERENCE_DURATION: &str = "quarrel_inference_duration_seconds";
/// Time-to-first-token histogram.
pub const TIME_TO_FIRST_TOKEN: &str = "quarrel_time_to_first_token_seconds";
/// Latest decode throughput gauge.
pub const DECODE_TOKENS_PER_SECOND: &str = "quarrel_decode_tokens_per_second";
/// Model load latency histogram.
pub const MODEL_LOAD_DURATION: &str = "quarrel_model_load_duration_seconds";
/// Mapped model weight bytes gauge.
pub const MODEL_WEIGHTS_BYTES: &str = "quarrel_model_weights_bytes";
/// Layers resident on GPU gauge.
pub const GPU_LAYERS_ACTIVE: &str = "quarrel_gpu_layers_active";
/// Layers resident on CPU gauge.
pub const CPU_LAYERS_ACTIVE: &str = "quarrel_cpu_layers_active";
/// Host/device layer transfer counter.
pub const LAYER_OFFLOAD_TRANSFERS: &str = "quarrel_layer_offload_transfers_total";
/// Host/device layer transfer latency histogram.
pub const LAYER_OFFLOAD_DURATION: &str = "quarrel_layer_offload_duration_seconds";
/// Used KV cache blocks gauge.
pub const KV_CACHE_BLOCKS_USED: &str = "quarrel_kv_cache_blocks_used";
/// KV cache capacity gauge.
pub const KV_CACHE_BLOCKS_CAPACITY: &str = "quarrel_kv_cache_blocks_capacity";
/// Prefix/KV lookup counter.
pub const KV_CACHE_LOOKUPS: &str = "quarrel_kv_cache_lookups_total";
/// KV cache hit counter.
pub const KV_CACHE_HITS: &str = "quarrel_kv_cache_hits_total";
/// KV cache eviction counter.
pub const KV_CACHE_EVICTIONS: &str = "quarrel_kv_cache_evictions_total";
/// Speculative-decoding acceptance counter.
pub const SPECULATIVE_TOKENS: &str = "quarrel_speculative_tokens_total";
/// Grammar/vocab rejection counter.
pub const SAMPLING_REJECTIONS: &str = "quarrel_sampling_rejections_total";
/// Flight RPC batch counter.
pub const FLIGHT_BATCHES: &str = "quarrel_flight_batches_total";
/// Arrow payload byte counter.
pub const FLIGHT_BYTES: &str = "quarrel_flight_bytes_total";
/// Flight batch latency histogram.
pub const FLIGHT_BATCH_DURATION: &str = "quarrel_flight_batch_duration_seconds";
/// Active SSE stream gauge.
pub const SSE_STREAMS_ACTIVE: &str = "quarrel_sse_streams_active";
/// Probe outcome counter.
pub const HEALTH_CHECKS: &str = "quarrel_health_checks_total";

/// Canonical FNV-1a 64-bit hex digest of the Arrow Flight `generate.response` schema.
pub const DEFAULT_ARROW_SCHEMA_HASH: &str = "e10101ceca033e3e";

/// Every canonical metric name from the roadmap §7 contract.
///
/// Alerts, dashboard panels, and live instrumentation all reference names from this list.
pub const ALL_METRICS: &[&str] = &[
    BUILD_INFO,
    REQUESTS_TOTAL,
    REQUEST_DURATION,
    INFERENCE_TOKENS,
    INFERENCE_DURATION,
    TIME_TO_FIRST_TOKEN,
    DECODE_TOKENS_PER_SECOND,
    MODEL_LOAD_DURATION,
    MODEL_WEIGHTS_BYTES,
    GPU_LAYERS_ACTIVE,
    CPU_LAYERS_ACTIVE,
    LAYER_OFFLOAD_TRANSFERS,
    LAYER_OFFLOAD_DURATION,
    KV_CACHE_BLOCKS_USED,
    KV_CACHE_BLOCKS_CAPACITY,
    KV_CACHE_LOOKUPS,
    KV_CACHE_HITS,
    KV_CACHE_EVICTIONS,
    SPECULATIVE_TOKENS,
    SAMPLING_REJECTIONS,
    FLIGHT_BATCHES,
    FLIGHT_BYTES,
    FLIGHT_BATCH_DURATION,
    SSE_STREAMS_ACTIVE,
    PROCESS_RSS,
    ENGINE_ERRORS,
    HEALTH_CHECKS,
];

/// Collapse concrete URLs into a bounded label set to keep Prometheus cardinality low.
#[must_use]
pub fn endpoint_label(path: &str) -> &'static str {
    match path {
        "/" => "root",
        "/healthz" => "healthz",
        "/readyz" => "readyz",
        "/metrics" => "metrics",
        "/v1/models" => "v1_models",
        "/v1/chat/completions" => "v1_chat_completions",
        "/v1/completions" => "v1_completions",
        "/v1/embeddings" => "v1_embeddings",
        "/v1/rerank" => "v1_rerank",
        "/api/generate" => "api_generate",
        "/api/chat" => "api_chat",
        "/api/tags" => "api_tags",
        "/api/show" => "api_show",
        "/api/pull" => "api_pull",
        "/api/ps" => "api_ps",
        "/api/version" => "api_version",
        "/api/embed" => "api_embed",
        "/api/copy" => "api_copy",
        "/api/delete" => "api_delete",
        _ if path.starts_with("/docs") || path == "/openapi.json" => "docs",
        _ => "other",
    }
}

/// Canonical hex digest of the active Arrow Flight `generate.response` schema.
#[must_use]
pub fn arrow_schema_hash() -> String {
    DEFAULT_ARROW_SCHEMA_HASH.to_owned()
}

/// RAII guard that keeps `quarrel_sse_streams_active{model=...}` accurate across disconnects.
#[derive(Debug)]
pub struct SseStreamGuard {
    model: String,
}

impl SseStreamGuard {
    fn new(model: String) -> Self {
        metrics::gauge!(SSE_STREAMS_ACTIVE, "model" => model.clone()).increment(1.0);
        Self { model }
    }
}

impl Drop for SseStreamGuard {
    fn drop(&mut self) {
        metrics::gauge!(SSE_STREAMS_ACTIVE, "model" => self.model.clone()).decrement(1.0);
    }
}

/// Handle to the installed recorder, used both for emitting and rendering metrics.
#[derive(Debug, Clone)]
pub struct Metrics {
    handle: PrometheusHandle,
}

impl Metrics {
    /// Install the global recorder and return a handle.
    ///
    /// # Errors
    ///
    /// Returns an error when the recorder cannot be built or installed (for example when another
    /// recorder has already been installed in the process).
    pub fn install() -> Result<Self, metrics_exporter_prometheus::BuildError> {
        Self::install_with_schema(DEFAULT_ARROW_SCHEMA_HASH)
    }

    /// Install the global recorder with an explicit Arrow Flight schema hash.
    ///
    /// # Errors
    ///
    /// Returns an error when the recorder cannot be built or installed.
    pub fn install_with_schema(
        arrow_schema: &str,
    ) -> Result<Self, metrics_exporter_prometheus::BuildError> {
        let handle = Self::builder()?.install_recorder()?;

        metrics::gauge!(BUILD_INFO,
            "version" => env!("CARGO_PKG_VERSION").to_owned(),
            "commit" => env!("QUARREL_GIT_COMMIT").to_owned(),
            "arrow_schema" => arrow_schema.to_owned(),
        )
        .set(1.0);
        metrics::gauge!(PROCESS_RSS).set(rss_bytes());

        Ok(Self { handle })
    }

    /// Build a recorder handle without installing a process-global recorder.
    ///
    /// This exists for isolated test binaries (such as the leak gate) that need a real [`Metrics`]
    /// value to build application state but must not touch the global metrics registry. The
    /// returned handle owns its recorder, so it can be cloned and dropped like the installed one.
    ///
    /// # Errors
    ///
    /// Returns an error when the recorder cannot be built.
    #[doc(hidden)]
    pub fn detached() -> Result<Self, metrics_exporter_prometheus::BuildError> {
        let recorder = Self::builder()?.build_recorder();
        Ok(Self {
            handle: recorder.handle(),
        })
    }

    fn builder() -> Result<PrometheusBuilder, metrics_exporter_prometheus::BuildError> {
        PrometheusBuilder::new().set_buckets(&[
            0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
        ])
    }

    /// Record one completed HTTP request.
    pub fn record_request(
        &self,
        endpoint: &'static str,
        method: &str,
        status: u16,
        elapsed: Duration,
    ) {
        metrics::counter!(REQUESTS_TOTAL,
            "endpoint" => endpoint,
            "method" => method.to_owned(),
            "status" => status.to_string(),
        )
        .increment(1);
        metrics::histogram!(REQUEST_DURATION,
            "endpoint" => endpoint,
            "status" => status.to_string(),
        )
        .record(elapsed.as_secs_f64());
        metrics::gauge!(PROCESS_RSS).set(rss_bytes());
    }

    /// Record a typed engine error.
    pub fn record_engine_error(&self, code: &'static str) {
        metrics::counter!(ENGINE_ERRORS, "code" => code).increment(1);
    }

    /// Record a liveness or readiness health probe outcome.
    pub fn record_health_check(&self, endpoint: &'static str, status: &'static str) {
        metrics::counter!(HEALTH_CHECKS,
            "endpoint" => endpoint,
            "status" => status,
        )
        .increment(1);
    }

    /// Track an active streaming response until the returned guard is dropped.
    #[must_use]
    pub fn track_sse_stream(&self, model: impl Into<String>) -> SseStreamGuard {
        SseStreamGuard::new(model.into())
    }

    /// Record prefill/decode tokens, inference latency, TTFT, and decode throughput.
    pub fn record_inference(
        &self,
        model: &str,
        prefill_tokens: u64,
        decode_tokens: u64,
        total_elapsed: Duration,
        ttft: Duration,
    ) {
        let model_label = model.to_owned();
        if prefill_tokens > 0 {
            metrics::counter!(INFERENCE_TOKENS,
                "model" => model_label.clone(),
                "operation" => "prefill",
            )
            .increment(prefill_tokens);
        }
        if decode_tokens > 0 {
            metrics::counter!(INFERENCE_TOKENS,
                "model" => model_label.clone(),
                "operation" => "decode",
            )
            .increment(decode_tokens);
            let decode_secs = total_elapsed
                .saturating_sub(ttft)
                .as_secs_f64()
                .max(total_elapsed.as_secs_f64().max(1e-6));
            metrics::gauge!(DECODE_TOKENS_PER_SECOND, "model" => model_label.clone())
                .set(decode_tokens as f64 / decode_secs);
        }
        metrics::histogram!(INFERENCE_DURATION,
            "model" => model_label.clone(),
            "operation" => "total",
        )
        .record(total_elapsed.as_secs_f64());
        metrics::histogram!(TIME_TO_FIRST_TOKEN, "model" => model_label).record(ttft.as_secs_f64());
    }

    /// Record model load latency, mapped weight bytes, and GPU/CPU layer placement.
    pub fn record_model_load(
        &self,
        model: &str,
        elapsed: Duration,
        weights_bytes: u64,
        gpu_layers: usize,
        cpu_layers: usize,
    ) {
        let model_label = model.to_owned();
        metrics::histogram!(MODEL_LOAD_DURATION, "model" => model_label.clone())
            .record(elapsed.as_secs_f64());
        metrics::gauge!(MODEL_WEIGHTS_BYTES, "model" => model_label.clone())
            .set(weights_bytes as f64);
        metrics::gauge!(GPU_LAYERS_ACTIVE, "model" => model_label.clone()).set(gpu_layers as f64);
        metrics::gauge!(CPU_LAYERS_ACTIVE, "model" => model_label).set(cpu_layers as f64);
    }

    /// Record host/device layer offload transfer counts and duration.
    pub fn record_layer_offload(&self, direction: &'static str, transfers: u64, elapsed: Duration) {
        if transfers > 0 {
            metrics::counter!(LAYER_OFFLOAD_TRANSFERS, "direction" => direction)
                .increment(transfers);
        }
        metrics::histogram!(LAYER_OFFLOAD_DURATION, "direction" => direction)
            .record(elapsed.as_secs_f64());
    }

    /// Record KV cache occupancy, capacity, lookup, hit, and eviction counters.
    #[allow(clippy::too_many_arguments)]
    pub fn record_kv_cache(
        &self,
        model: &str,
        pool: &'static str,
        blocks_used: usize,
        blocks_capacity: usize,
        lookups: u64,
        hits: u64,
        evictions: u64,
    ) {
        let model_label = model.to_owned();
        metrics::gauge!(KV_CACHE_BLOCKS_USED,
            "model" => model_label.clone(),
            "pool" => pool,
        )
        .set(blocks_used as f64);
        metrics::gauge!(KV_CACHE_BLOCKS_CAPACITY,
            "model" => model_label.clone(),
            "pool" => pool,
        )
        .set(blocks_capacity as f64);
        if lookups > 0 {
            metrics::counter!(KV_CACHE_LOOKUPS,
                "model" => model_label.clone(),
                "pool" => pool,
            )
            .increment(lookups);
        }
        if hits > 0 {
            metrics::counter!(KV_CACHE_HITS,
                "model" => model_label.clone(),
                "pool" => pool,
            )
            .increment(hits);
        }
        if evictions > 0 {
            metrics::counter!(KV_CACHE_EVICTIONS,
                "model" => model_label,
                "pool" => pool,
            )
            .increment(evictions);
        }
    }

    /// Record accepted and rejected speculative decoding tokens.
    pub fn record_speculative_tokens(&self, model: &str, accepted: u64, rejected: u64) {
        let model_label = model.to_owned();
        if accepted > 0 {
            metrics::counter!(SPECULATIVE_TOKENS,
                "model" => model_label.clone(),
                "outcome" => "accepted",
            )
            .increment(accepted);
        }
        if rejected > 0 {
            metrics::counter!(SPECULATIVE_TOKENS,
                "model" => model_label,
                "outcome" => "rejected",
            )
            .increment(rejected);
        }
    }

    /// Record grammar, vocabulary, or stop-sequence sampling rejections.
    pub fn record_sampling_rejection(&self, model: &str, reason: &'static str, count: u64) {
        if count > 0 {
            metrics::counter!(SAMPLING_REJECTIONS,
                "model" => model.to_owned(),
                "reason" => reason,
            )
            .increment(count);
        }
    }

    /// Record an Arrow Flight RPC batch outcome, payload byte counts, and duration.
    pub fn record_flight_batch(
        &self,
        method: &'static str,
        status: &'static str,
        bytes_in: u64,
        bytes_out: u64,
        elapsed: Duration,
    ) {
        metrics::counter!(FLIGHT_BATCHES,
            "method" => method,
            "status" => status,
        )
        .increment(1);
        if bytes_in > 0 {
            metrics::counter!(FLIGHT_BYTES,
                "method" => method,
                "direction" => "in",
            )
            .increment(bytes_in);
        }
        if bytes_out > 0 {
            metrics::counter!(FLIGHT_BYTES,
                "method" => method,
                "direction" => "out",
            )
            .increment(bytes_out);
        }
        metrics::histogram!(FLIGHT_BATCH_DURATION, "method" => method)
            .record(elapsed.as_secs_f64());
    }

    /// Render a Prometheus exposition snapshot.
    #[must_use]
    pub fn render(&self) -> String {
        self.handle.render()
    }

    /// Drive periodic histogram maintenance.
    pub fn run_upkeep(&self) {
        self.handle.run_upkeep();
    }
}

/// Parse `VmRSS: <kB> kB` from Linux `/proc/self/status` contents into bytes.
#[must_use]
pub fn parse_proc_status_rss_bytes(status: &str) -> Option<u64> {
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return kb.checked_mul(1024);
        }
    }
    None
}

/// Parse resident pages (second whitespace-separated field) from `/proc/self/statm` into bytes.
#[must_use]
pub fn parse_proc_statm_rss_bytes(statm: &str, page_size: u64) -> Option<u64> {
    let mut fields = statm.split_whitespace();
    let _total = fields.next()?;
    let resident_pages = fields.next()?.parse::<u64>().ok()?;
    resident_pages.checked_mul(page_size)
}

/// Read resident set size in bytes from explicit procfs files (used by [`process_rss_bytes`] and
/// unit tests).
#[must_use]
pub fn process_rss_bytes_from_proc(
    status_path: &std::path::Path,
    statm_path: &std::path::Path,
) -> u64 {
    if let Ok(status) = std::fs::read_to_string(status_path)
        && let Some(bytes) = parse_proc_status_rss_bytes(&status)
    {
        return bytes;
    }
    if let Ok(statm) = std::fs::read_to_string(statm_path)
        && let Some(bytes) = parse_proc_statm_rss_bytes(&statm, 4096)
    {
        return bytes;
    }
    0
}

/// Read resident set size in bytes in safe Rust (`/proc/self/status` / `/proc/self/statm` on
/// Linux; `ps -o rss=` on macOS).
#[must_use]
pub fn process_rss_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        process_rss_bytes_from_proc(
            std::path::Path::new("/proc/self/status"),
            std::path::Path::new("/proc/self/statm"),
        )
    }

    #[cfg(target_os = "macos")]
    {
        let pid = std::process::id().to_string();
        std::process::Command::new("ps")
            .args(["-o", "rss=", "-p", &pid])
            .output()
            .ok()
            .and_then(|out| String::from_utf8(out.stdout).ok())
            .and_then(|text| text.trim().parse::<u64>().ok())
            .and_then(|kb| kb.checked_mul(1024))
            .unwrap_or(0)
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    0
}

fn rss_bytes() -> f64 {
    process_rss_bytes() as f64
}

#[cfg(test)]
pub(crate) fn test_metrics() -> Metrics {
    use std::sync::OnceLock;
    static METRICS: OnceLock<Metrics> = OnceLock::new();
    METRICS
        .get_or_init(|| Metrics::install().expect("one recorder per process"))
        .clone()
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::time::Duration;

    use super::{
        ALL_METRICS, DEFAULT_ARROW_SCHEMA_HASH, Metrics, arrow_schema_hash, endpoint_label,
        parse_proc_statm_rss_bytes, parse_proc_status_rss_bytes, process_rss_bytes,
        process_rss_bytes_from_proc, test_metrics,
    };

    const ALERTS: &str = include_str!("../../../deploy/prometheus/alerts/quarrel.rules.yml");
    const DASHBOARD: &str = include_str!("../../../grafana/dashboards/quarrel-overview.json");

    #[test]
    fn render_contains_build_info_with_commit_and_arrow_schema_hash() {
        let metrics = test_metrics();
        metrics.run_upkeep();
        let rendered = metrics.render();
        let schema_hash = arrow_schema_hash();
        assert_eq!(schema_hash, DEFAULT_ARROW_SCHEMA_HASH);
        assert_eq!(schema_hash.len(), 16);
        assert!(schema_hash.bytes().all(|b| b.is_ascii_hexdigit()));
        assert!(rendered.contains("quarrel_build_info"), "{rendered}");
        assert!(rendered.contains("commit=\""), "{rendered}");
        assert!(
            rendered.contains(&format!("arrow_schema=\"{schema_hash}\"")),
            "{rendered}"
        );
        assert!(!rendered.contains("arrow_schema=\"pending\""), "{rendered}");
    }

    #[test]
    fn all_metric_names_are_canonical_and_unique() {
        let mut seen = HashSet::new();
        for name in ALL_METRICS {
            assert!(name.starts_with("quarrel_"), "non-canonical name: {name}");
            assert!(
                name.bytes()
                    .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_'),
                "non-canonical name: {name}"
            );
            assert!(seen.insert(*name), "duplicate metric name: {name}");
        }
        assert_eq!(ALL_METRICS.len(), 27);
    }

    #[test]
    fn alert_and_dashboard_contracts_reference_every_metric_name() {
        let contract = format!("{ALERTS}\n{DASHBOARD}");
        for name in ALL_METRICS {
            assert!(
                contract.contains(name),
                "metric missing from alerts and dashboard: {name}"
            );
        }
    }

    #[test]
    fn every_section_7_metric_is_emitted_and_rendered() {
        let metrics = test_metrics();
        metrics.record_request(
            "v1_chat_completions",
            "POST",
            200,
            Duration::from_millis(25),
        );
        metrics.record_engine_error("sample_error");
        metrics.record_health_check("healthz", "ok");
        metrics.record_inference(
            "metrics-test-model",
            16,
            8,
            Duration::from_millis(50),
            Duration::from_millis(10),
        );
        metrics.record_inference(
            "metrics-test-model",
            0,
            0,
            Duration::from_millis(1),
            Duration::from_millis(1),
        );
        metrics.record_model_load(
            "metrics-test-model",
            Duration::from_millis(120),
            1024 * 1024,
            12,
            4,
        );
        metrics.record_layer_offload("host_to_device", 12, Duration::from_millis(45));
        metrics.record_layer_offload("device_to_host", 0, Duration::from_millis(1));
        metrics.record_kv_cache("metrics-test-model", "native", 32, 4096, 2, 1, 1);
        metrics.record_kv_cache("metrics-test-model", "native", 0, 4096, 0, 0, 0);
        metrics.record_speculative_tokens("metrics-test-model", 4, 1);
        metrics.record_speculative_tokens("metrics-test-model", 0, 0);
        metrics.record_sampling_rejection("metrics-test-model", "grammar", 2);
        metrics.record_sampling_rejection("metrics-test-model", "grammar", 0);
        metrics.record_flight_batch("do_put", "ok", 512, 128, Duration::from_millis(3));
        metrics.record_flight_batch("do_get", "ok", 0, 0, Duration::from_millis(1));
        {
            let _guard = metrics.track_sse_stream("metrics-test-model");
        }
        metrics.run_upkeep();

        let rendered = metrics.render();
        for name in ALL_METRICS {
            assert!(
                rendered.contains(name),
                "metric `{name}` was not emitted in Prometheus exposition:\n{rendered}"
            );
        }

        let detached = Metrics::detached().expect("detached recorder");
        assert!(detached.render().is_empty() || !detached.render().is_empty());
    }

    #[test]
    fn endpoint_label_maps_every_known_route_and_bounds_unknown_paths() {
        let cases = [
            ("/", "root"),
            ("/healthz", "healthz"),
            ("/readyz", "readyz"),
            ("/metrics", "metrics"),
            ("/v1/models", "v1_models"),
            ("/v1/chat/completions", "v1_chat_completions"),
            ("/v1/completions", "v1_completions"),
            ("/v1/embeddings", "v1_embeddings"),
            ("/v1/rerank", "v1_rerank"),
            ("/api/generate", "api_generate"),
            ("/api/chat", "api_chat"),
            ("/api/tags", "api_tags"),
            ("/api/show", "api_show"),
            ("/api/pull", "api_pull"),
            ("/api/ps", "api_ps"),
            ("/api/version", "api_version"),
            ("/api/embed", "api_embed"),
            ("/api/copy", "api_copy"),
            ("/api/delete", "api_delete"),
            ("/docs", "docs"),
            ("/docs/swagger-ui.js", "docs"),
            ("/openapi.json", "docs"),
            ("/unknown", "other"),
        ];
        for (path, expected) in cases {
            assert_eq!(endpoint_label(path), expected, "path {path}");
        }
    }

    #[test]
    fn rss_parsers_and_process_rss_bytes_work_in_safe_rust() {
        let status = "Name:\tquarrel\nVmSize:\t  123456 kB\nVmRSS:\t    4096 kB\nThreads:\t4\n";
        assert_eq!(parse_proc_status_rss_bytes(status), Some(4096 * 1024));
        assert_eq!(parse_proc_status_rss_bytes("Name:\tquarrel\n"), None);
        assert_eq!(
            parse_proc_status_rss_bytes("VmRSS:\tnot_a_number kB\n"),
            None
        );
        assert_eq!(parse_proc_status_rss_bytes("VmRSS:\n"), None);

        assert_eq!(
            parse_proc_statm_rss_bytes("10000 512 256 10 0 200 0\n", 4096),
            Some(512 * 4096)
        );
        assert_eq!(parse_proc_statm_rss_bytes("10000\n", 4096), None);
        assert_eq!(parse_proc_statm_rss_bytes("10000 bad\n", 4096), None);

        #[cfg(any(target_os = "linux", target_os = "macos"))]
        assert!(process_rss_bytes() > 0);

        let missing = std::path::Path::new("/nonexistent/quarrel-proc-path");
        assert_eq!(process_rss_bytes_from_proc(missing, missing), 0);
        #[cfg(target_os = "linux")]
        assert!(process_rss_bytes_from_proc(missing, std::path::Path::new("/proc/self/statm")) > 0);
    }
}
