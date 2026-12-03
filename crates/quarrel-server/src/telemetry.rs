//! Optional OTLP trace export and W3C trace-context propagation for the HTTP plane.
//!
//! Implemented in [`quarrel_observability::telemetry`] and re-exported here for callers
//! of `quarrel_server::telemetry`.

pub use quarrel_observability::telemetry::*;
