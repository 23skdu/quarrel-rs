//! Prometheus metric registry for the quarrel-rs control plane and runtime.
//!
//! Canonical metric constants and the Prometheus recorder live in
//! [`quarrel_observability::metrics`] and are re-exported here so callers of
//! `quarrel_server::metrics` remain source-compatible.

pub use quarrel_observability::metrics::*;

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

    use super::{ALL_METRICS, DEFAULT_ARROW_SCHEMA_HASH, arrow_schema_hash, test_metrics};

    const ALERTS: &str = include_str!("../../../deploy/prometheus/alerts/quarrel.rules.yml");
    const DASHBOARD: &str = include_str!("../../../grafana/dashboards/quarrel-overview.json");

    #[test]
    fn arrow_schema_hash_matches_flight_generate_response_schema() {
        let computed = quarrel_flight::schema_hash(&quarrel_flight::generate_response_schema());
        assert_eq!(computed, DEFAULT_ARROW_SCHEMA_HASH);
        assert_eq!(arrow_schema_hash(), computed);
    }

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
