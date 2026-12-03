//! Library facade for the quarrel-rs control plane.
//!
//! Keeping the application logic in a library makes it reusable from integration tests and from a
//! future single multi-purpose `quarrel` binary; `main.rs` stays a thin process entry point.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod api;
pub mod config;
pub mod error;
pub mod flight;
pub mod metrics;
pub mod openapi;
pub mod telemetry;

use std::sync::Arc;

use clap::Parser;
use config::Config;
use tracing::info;
use utoipa::OpenApi;

/// Initialise logging, metrics, routing, HTTP server and Arrow Flight gRPC server, then run
/// until SIGINT or SIGTERM.
///
/// # Errors
///
/// Returns an error if tracing, the metrics recorder, either TCP listener, the HTTP server, or
/// the Arrow Flight server cannot be initialised. All are fatal for the process and are reported
/// by `main`.
pub async fn run() -> Result<(), Box<dyn std::error::Error>> {
    run_with_config(Config::parse()).await
}

/// Run the server with an explicitly provided configuration (used by the unified
/// `quarrel` CLI's `serve` subcommand).
///
/// # Errors
///
/// Same as [`run`].
pub async fn run_with_config(config: Config) -> Result<(), Box<dyn std::error::Error>> {
    if config.print_openapi {
        println!(
            "{}",
            serde_json::to_string_pretty(&openapi::ApiDoc::openapi())?
        );
        return Ok(());
    }

    let telemetry = telemetry::init(config.log_json)?;
    let metrics = metrics::Metrics::install()?;
    let upkeep = api::spawn_upkeep(metrics.clone());
    let state = api::AppState::new(config.clone(), metrics);
    let flight_service = flight::build_flight_service(Arc::clone(&state.service));

    let http_listener = tokio::net::TcpListener::bind(config.listen).await?;
    let flight_listener = tokio::net::TcpListener::bind(config.flight_listen).await?;
    let router = api::build_router(state);

    let (shutdown_tx, mut http_shutdown_rx) = tokio::sync::watch::channel(false);
    let mut flight_shutdown_rx = shutdown_tx.subscribe();
    let signal_task = tokio::spawn(async move {
        shutdown_signal().await;
        let _ = shutdown_tx.send(true);
    });

    info!(
        http_address = %config.listen,
        flight_address = %config.flight_listen,
        "quarrel control plane and Arrow Flight server listening"
    );

    let http_fut = async {
        axum::serve(http_listener, router)
            .with_graceful_shutdown(async move {
                let _ = http_shutdown_rx.changed().await;
            })
            .await
            .map_err(Box::<dyn std::error::Error>::from)
    };

    let flight_fut = async {
        flight::serve_flight(flight_listener, flight_service, async move {
            let _ = flight_shutdown_rx.changed().await;
        })
        .await
        .map_err(Box::<dyn std::error::Error>::from)
    };

    tokio::try_join!(http_fut, flight_fut)?;
    signal_task.abort();
    upkeep.abort();
    telemetry.shutdown()?;
    info!("shutdown complete");
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        match tokio::signal::ctrl_c().await {
            Ok(()) => info!("SIGINT received, draining connections"),
            Err(error) => tracing::error!(%error, "failed to install SIGINT handler"),
        }
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
                info!("SIGTERM received, draining connections");
            }
            Err(error) => tracing::error!(%error, "failed to install SIGTERM handler"),
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
}
