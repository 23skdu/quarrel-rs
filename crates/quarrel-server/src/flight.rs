//! Arrow Flight gRPC server mounting and Longbow live embedding export (`P13-02`).

use std::{future::Future, sync::Arc};

use quarrel_api::{ApiError, InferenceService};
use quarrel_core::{SamplingParams, Token};
use quarrel_flight::{
    FlightError, FlightGenerateExecutor, LongbowBatchMetadata, LongbowClient, LongbowConfig,
    QuarrelFlightService, encode_longbow_f32_batch, flight_server,
};
use tokio::net::TcpListener;
use tokio_stream::wrappers::TcpListenerStream;
use tracing::{debug, warn};

use crate::config::Config;

/// Adapts [`InferenceService`] so Arrow Flight `/quarrel/v1/generate` shares the exact same
/// warm `quarrel-runtime` CPU/CUDA worker pool as the HTTP plane.
#[derive(Debug, Clone)]
pub struct ServerFlightExecutor {
    service: Arc<InferenceService>,
}

impl ServerFlightExecutor {
    /// Wrap a shared [`InferenceService`].
    #[must_use]
    pub fn new(service: Arc<InferenceService>) -> Self {
        Self { service }
    }
}

impl FlightGenerateExecutor for ServerFlightExecutor {
    fn generate_for_model(
        &self,
        model_id: &str,
        token_ids: &[i32],
        params: &SamplingParams,
        seed: u64,
        max_tokens: usize,
    ) -> Result<Option<Vec<Token>>, FlightError> {
        self.service
            .generate_native_tokens(model_id, token_ids, params, seed, max_tokens)
            .map_err(|err| match err {
                ApiError::BadRequest(msg) | ApiError::InvalidModel(msg) => {
                    FlightError::InvalidArgument(msg)
                }
                other => FlightError::Engine(other.to_string()),
            })
    }

    fn backend_name(&self) -> &str {
        if cfg!(feature = "cuda") {
            "quarrel-runtime-cuda"
        } else {
            "quarrel-runtime-cpu"
        }
    }
}

/// Construct a [`QuarrelFlightService`] backed by the shared [`InferenceService`] pool.
#[must_use]
pub fn build_flight_service(service: Arc<InferenceService>) -> QuarrelFlightService {
    QuarrelFlightService::default().with_executor(Arc::new(ServerFlightExecutor::new(service)))
}

/// Serve the Arrow Flight gRPC plane over `listener` until `shutdown` resolves.
///
/// # Errors
///
/// Returns a [`tonic::transport::Error`] if the gRPC server fails to serve incoming connections.
pub async fn serve_flight<F>(
    listener: TcpListener,
    service: QuarrelFlightService,
    shutdown: F,
) -> Result<(), tonic::transport::Error>
where
    F: Future<Output = ()>,
{
    let incoming = TcpListenerStream::new(listener);
    #[allow(unused_mut)]
    let mut builder = tonic::transport::Server::builder();
    #[cfg(feature = "otel")]
    let mut builder = builder.trace_fn(|req: &axum::http::Request<()>| {
        let mut tonic_req = tonic::Request::new(());
        for (key, value) in req.headers() {
            if let (Ok(mk), Ok(mv)) = (
                tonic::metadata::MetadataKey::from_bytes(key.as_str().as_bytes()),
                tonic::metadata::MetadataValue::try_from(value.as_bytes()),
            ) {
                tonic_req.metadata_mut().insert(mk, mv);
            }
        }
        quarrel_flight::otel::flight_trace_fn(&tonic_req)
    });
    builder
        .add_service(flight_server(service))
        .serve_with_incoming_shutdown(incoming, shutdown)
        .await
}

/// Derive a [`LongbowConfig`] from server CLI/env flags when `--longbow-endpoint` is set.
#[must_use]
pub fn longbow_config_from_server(config: &Config) -> Option<LongbowConfig> {
    let data_uri = config
        .longbow_endpoint
        .as_deref()
        .map(str::trim)
        .filter(|uri| !uri.is_empty())?;
    let meta_uri = config
        .longbow_meta_endpoint
        .as_deref()
        .map(str::trim)
        .filter(|uri| !uri.is_empty())
        .map_or_else(
            || LongbowConfig::derive_meta_uri(data_uri),
            ToOwned::to_owned,
        );
    Some(LongbowConfig::new(data_uri, meta_uri, "quarrel-embeddings"))
}

/// Export a batch of computed HTTP embeddings directly to Longbow's data-plane Arrow Flight port.
///
/// # Errors
///
/// Returns [`FlightError`] when encoding fails or Longbow rejects/cannot receive the batch.
pub async fn export_embeddings_to_longbow(
    mut config: LongbowConfig,
    model_id: String,
    vectors: Vec<Vec<f32>>,
) -> Result<usize, FlightError> {
    if vectors.is_empty() {
        return Ok(0);
    }
    let dim = vectors[0].len();
    if dim == 0 || vectors.iter().any(|v| v.len() != dim) {
        return Err(FlightError::InvalidArgument(
            "Longbow export requires non-empty uniform embedding vectors".to_owned(),
        ));
    }
    config.model_id = model_id.clone();
    let dataset = config.dataset.clone();
    let ids: Vec<i64> = (0..vectors.len() as i64).collect();
    let mut flat = Vec::with_capacity(vectors.len() * dim);
    for vec in &vectors {
        flat.extend_from_slice(vec);
    }
    let meta = LongbowBatchMetadata::float32(model_id, dim, config.corpus_tag.clone());
    let batch = encode_longbow_f32_batch(&ids, &flat, dim, &meta)?;
    let client = LongbowClient::connect(config).await?;
    let _ = client.do_put_batch(&dataset, batch).await?;
    Ok(vectors.len())
}

/// Fire-and-observe background export to Longbow so HTTP embedding responses stay low-latency.
pub fn spawn_longbow_export(config: LongbowConfig, model_id: String, vectors: Vec<Vec<f32>>) {
    if vectors.is_empty() {
        return;
    }
    tokio::spawn(async move {
        let count = vectors.len();
        match export_embeddings_to_longbow(config, model_id.clone(), vectors).await {
            Ok(exported) => {
                debug!(model = %model_id, exported, "exported embeddings to Longbow");
            }
            Err(error) => {
                metrics::counter!(
                    crate::metrics::ENGINE_ERRORS,
                    "code" => "longbow_export_error"
                )
                .increment(1);
                warn!(
                    model = %model_id,
                    count,
                    %error,
                    "background Longbow embedding export failed"
                );
            }
        }
    });
}
