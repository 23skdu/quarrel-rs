//! Canonical Prometheus metric registry, HTTP endpoint label normalization,
//! tracing initialization, and optional OTLP export for `quarrel-rs`.
//!
//! All 27 roadmap §7 metric names live in [`metrics`] as constants so that
//! `quarrel-api`, `quarrel-flight`, `quarrel-server`, Prometheus alert rules,
//! and the Grafana dashboard share a single source of truth without inline
//! metric string literals.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod metrics;
pub mod telemetry;
