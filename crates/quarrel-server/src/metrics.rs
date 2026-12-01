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

/// Canonical SHA-256 hash of the active Arrow Flight generate-response schema.
#[must_use]
pub fn arrow_schema_hash() -> String {
    quarrel_flight::schema_hash(&quarrel_flight::generate_response_schema())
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
        let handle = Self::builder()?.install_recorder()?;

        metrics::gauge!(BUILD_INFO,
            "version" => env!("CARGO_PKG_VERSION").to_owned(),
            "commit" => env!("QUARREL_GIT_COMMIT").to_owned(),
            "arrow_schema" => arrow_schema_hash(),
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

/// Read resident set size in bytes on Linux (`/proc/self/statm`) and macOS (`mach_task_basic_info`).
#[must_use]
pub fn process_rss_bytes() -> u64 {
    rss_bytes() as u64
}

/// Read resident set size on Linux (`/proc/self/statm`) and macOS (`mach_task_basic_info`).
fn rss_bytes() -> f64 {
    #[cfg(target_os = "linux")]
    {
        let Ok(statm) = std::fs::read_to_string("/proc/self/statm") else {
            return 0.0;
        };
        let mut fields = statm.split_whitespace();
        let _total = fields.next();
        let Some(resident_pages) = fields.next() else {
            return 0.0;
        };
        let Ok(pages) = resident_pages.parse::<u64>() else {
            return 0.0;
        };
        let page_size = unsafe { libc_sysconf() };
        (pages * page_size) as f64
    }

    #[cfg(target_os = "macos")]
    {
        // SAFETY: `mach_rss_bytes` queries the current task's immutable `mach_task_basic_info`
        // struct via Mach `task_info` and returns 0 on error.
        unsafe { mach_rss_bytes() as f64 }
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    0.0
}

/// Page size from `sysconf`, isolated so the `unsafe` call is easy to audit.
///
/// # Safety
///
/// `sysconf(_SC_PAGESIZE)` has no preconditions and returns `-1` on failure, which is handled
/// below. No pointers are passed and no global state is mutated.
#[cfg(target_os = "linux")]
unsafe fn libc_sysconf() -> u64 {
    unsafe extern "C" {
        fn sysconf(name: i32) -> i64;
    }
    const SC_PAGESIZE: i32 = 30;
    let pagesize = unsafe { sysconf(SC_PAGESIZE) };
    if pagesize > 0 { pagesize as u64 } else { 4096 }
}

/// Resident set size from Mach `task_info(MACH_TASK_BASIC_INFO)` on macOS.
///
/// # Safety
///
/// Passes a valid stack-allocated `MachTaskBasicInfo` buffer and its exact 32-bit word count to
/// `task_info` for `mach_task_self_`.
#[cfg(target_os = "macos")]
unsafe fn mach_rss_bytes() -> u64 {
    #[repr(C)]
    #[derive(Default)]
    struct TimeValue {
        seconds: i32,
        microseconds: i32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct MachTaskBasicInfo {
        virtual_size: u64,
        resident_size: u64,
        resident_size_max: u64,
        user_time: TimeValue,
        system_time: TimeValue,
        policy: i32,
        suspend_count: i32,
    }

    unsafe extern "C" {
        static mach_task_self_: u32;
        fn task_info(
            target_task: u32,
            flavor: u32,
            task_info_out: *mut MachTaskBasicInfo,
            task_info_out_cnt: *mut u32,
        ) -> i32;
    }

    const MACH_TASK_BASIC_INFO: u32 = 20;
    let mut info = MachTaskBasicInfo::default();
    let mut count = (std::mem::size_of::<MachTaskBasicInfo>() / std::mem::size_of::<u32>()) as u32;
    let kr = unsafe { task_info(mach_task_self_, MACH_TASK_BASIC_INFO, &mut info, &mut count) };
    if kr == 0 { info.resident_size } else { 0 }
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

    use super::{ALL_METRICS, arrow_schema_hash, test_metrics};

    const ALERTS: &str = include_str!("../../../deploy/prometheus/alerts/quarrel.rules.yml");
    const DASHBOARD: &str = include_str!("../../../grafana/dashboards/quarrel-overview.json");

    #[test]
    fn render_contains_build_info_with_commit_and_arrow_schema_hash() {
        let metrics = test_metrics();
        metrics.run_upkeep();
        let rendered = metrics.render();
        let schema_hash = arrow_schema_hash();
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
        metrics.record_model_load(
            "metrics-test-model",
            Duration::from_millis(120),
            1024 * 1024,
            12,
            4,
        );
        metrics.record_layer_offload("host_to_device", 12, Duration::from_millis(45));
        metrics.record_kv_cache("metrics-test-model", "native", 32, 4096, 2, 1, 1);
        metrics.record_speculative_tokens("metrics-test-model", 4, 1);
        metrics.record_sampling_rejection("metrics-test-model", "grammar", 2);
        metrics.record_flight_batch("do_put", "ok", 512, 128, Duration::from_millis(3));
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
    }
}
