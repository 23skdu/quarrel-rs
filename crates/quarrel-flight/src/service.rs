//! In-memory Arrow Flight service for generation requests.

use std::{
    collections::HashMap,
    pin::Pin,
    sync::{Arc, Mutex},
};

use arrow::{datatypes::SchemaRef, record_batch::RecordBatch};
use arrow_flight::{
    Action, ActionType, Criteria, Empty, FlightData, FlightDescriptor, FlightEndpoint, FlightInfo,
    HandshakeResponse, PollInfo, PutResult, SchemaResult, Ticket, encode::FlightDataEncoderBuilder,
    flight_service_server::FlightService, utils,
};
use bytes::Bytes;
use futures::{Stream, StreamExt, stream};
use quarrel_core::Token;
use quarrel_engine::backend::{Backend, ReferenceBackend, generate};
use tonic::{Request, Response, Status};

use crate::{
    DEFAULT_EMBEDDING_DIM, FlightError, GenerateResponseBuilder, MAX_EMBEDDING_DIM,
    SUPPORTED_EMBEDDING_DIMS, compute_pooled_embedding, decode_embed_request_rows_with_dim,
    decode_generate_request_view, decode_kv_block, embedding_response_schema_for, encode_embedding,
    generate_response_schema, record_batch_stream, schema_hash,
};

/// Descriptor path used for generation requests.
pub const GENERATE_PATH: &str = "/quarrel/v1/generate";

/// Descriptor path used for embedding requests.
pub const EMBED_PATH: &str = "/quarrel/v1/embed";

/// Descriptor path used for zero-copy KV-cache block transfers.
pub const KV_BLOCKS_PATH: &str = "/quarrel/v1/kv/blocks";

/// Health action path.
pub const HEALTH_ACTION: &str = "/quarrel/v1/health";

/// Maximum number of response batches retained per request.
pub const DEFAULT_QUEUE_DEPTH: usize = 64;

/// Optional model-aware generator attached to [`QuarrelFlightService`] so `/quarrel/v1/generate`
/// can execute real GGUF models through `quarrel-runtime` while falling back to the configured
/// [`Backend`] for synthetic fixtures or unknown models.
pub trait FlightGenerateExecutor: Send + Sync {
    /// Attempt to generate tokens for `model_id` from borrowed prompt `token_ids`.
    ///
    /// Returning `Ok(None)` instructs [`QuarrelFlightService`] to fall back to its configured
    /// [`Backend`] (for example `ReferenceBackend`).
    ///
    /// # Errors
    ///
    /// Returns [`FlightError`] when input parameters are invalid or native execution fails.
    fn generate_for_model(
        &self,
        model_id: &str,
        token_ids: &[i32],
        params: &quarrel_core::SamplingParams,
        seed: u64,
        max_tokens: usize,
    ) -> Result<Option<Vec<Token>>, FlightError>;

    /// Backend identifier reported in `/quarrel/v1/health`.
    fn backend_name(&self) -> &str {
        "native-runtime"
    }
}

type FlightDataStream = Pin<Box<dyn Stream<Item = Result<FlightData, Status>> + Send>>;
type PutResultStream = Pin<Box<dyn Stream<Item = Result<PutResult, Status>> + Send>>;
type ActionResultStream = Pin<Box<dyn Stream<Item = Result<arrow_flight::Result, Status>> + Send>>;
type FlightInfoStream = Pin<Box<dyn Stream<Item = Result<FlightInfo, Status>> + Send>>;
type HandshakeStream = Pin<Box<dyn Stream<Item = Result<HandshakeResponse, Status>> + Send>>;

#[derive(Debug, Clone)]
struct RequestState {
    batches: Vec<RecordBatch>,
    /// Response schema stored alongside the batches so `DoGet` and
    /// `GetFlightInfo` describe generate and embed responses correctly.
    schema: SchemaRef,
    /// Descriptor path of the request that produced the batches.
    path: &'static str,
}

struct Inner {
    requests: Mutex<HashMap<String, RequestState>>,
    backend: Arc<dyn Backend + Send + Sync>,
    executor: Option<Arc<dyn FlightGenerateExecutor>>,
    queue_depth: usize,
    default_embedding_dim: usize,
}

/// An Arrow Flight service with in-memory, request-keyed response queues.
///
/// `DoPut` accepts generate-request batches at [`GENERATE_PATH`], embed-request
/// batches at [`EMBED_PATH`] (or `[EMBED_PATH, "<dim>"]` to select a per-request
/// width), and raw KV-cache block batches at [`KV_BLOCKS_PATH`]. When an optional
/// [`FlightGenerateExecutor`] is installed (such as `quarrel-server`'s shared
/// `quarrel-runtime` pool), real GGUF models execute natively while synthetic
/// fixtures fall back cleanly to the configured [`Backend`]. `DoGet` streams
/// queued batches back to the agent using the request id as the ticket.
#[derive(Clone)]
pub struct QuarrelFlightService {
    inner: Arc<Inner>,
}

impl Default for QuarrelFlightService {
    fn default() -> Self {
        Self::with_backend(Arc::new(ReferenceBackend::new()))
    }
}

impl QuarrelFlightService {
    /// Build a service using a specific backend and [`DEFAULT_EMBEDDING_DIM`] (`384`).
    #[must_use]
    pub fn with_backend(backend: Arc<dyn Backend + Send + Sync>) -> Self {
        Self {
            inner: Arc::new(Inner {
                requests: Mutex::new(HashMap::new()),
                backend,
                executor: None,
                queue_depth: DEFAULT_QUEUE_DEPTH,
                default_embedding_dim: usize::try_from(DEFAULT_EMBEDDING_DIM).unwrap_or(384),
            }),
        }
    }

    /// Build a service using a specific backend and default embedding width.
    ///
    /// # Errors
    ///
    /// Returns [`FlightError::InvalidArgument`] when `dim` is zero or exceeds
    /// [`MAX_EMBEDDING_DIM`].
    pub fn with_backend_and_embedding_dim(
        backend: Arc<dyn Backend + Send + Sync>,
        dim: usize,
    ) -> Result<Self, FlightError> {
        if dim == 0 || dim > MAX_EMBEDDING_DIM {
            return Err(FlightError::InvalidArgument(format!(
                "default embedding dimension must be between 1 and {MAX_EMBEDDING_DIM}, got {dim}"
            )));
        }
        Ok(Self {
            inner: Arc::new(Inner {
                requests: Mutex::new(HashMap::new()),
                backend,
                executor: None,
                queue_depth: DEFAULT_QUEUE_DEPTH,
                default_embedding_dim: dim,
            }),
        })
    }

    /// Attach a model-aware native executor (such as `quarrel-runtime`) for `/quarrel/v1/generate`.
    #[must_use]
    pub fn with_executor(self, executor: Arc<dyn FlightGenerateExecutor>) -> Self {
        Self {
            inner: Arc::new(Inner {
                requests: Mutex::new(HashMap::new()),
                backend: Arc::clone(&self.inner.backend),
                executor: Some(executor),
                queue_depth: self.inner.queue_depth,
                default_embedding_dim: self.inner.default_embedding_dim,
            }),
        }
    }

    /// Default embedding width used when an embed request does not specify one.
    #[must_use]
    pub fn default_embedding_dim(&self) -> usize {
        self.inner.default_embedding_dim
    }

    /// Ids of requests with at least one queued response batch.
    #[must_use]
    pub fn active_requests(&self) -> Vec<String> {
        self.lock_requests().keys().cloned().collect::<Vec<_>>()
    }

    /// Number of response batches currently queued for a request.
    #[must_use]
    pub fn queued_batches(&self, request_id: &str) -> usize {
        self.lock_requests()
            .get(request_id)
            .map_or(0, |state| state.batches.len())
    }

    /// Remove all queued responses for a request.
    pub fn remove_request(&self, request_id: &str) {
        self.lock_requests().remove(request_id);
    }

    fn lock_requests(&self) -> std::sync::MutexGuard<'_, HashMap<String, RequestState>> {
        self.inner
            .requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn health_json(&self) -> String {
        let mut schemas: Vec<(String, String)> = vec![
            (
                "generate_request".to_owned(),
                schema_hash(&crate::generate_request_schema()),
            ),
            (
                "generate_response".to_owned(),
                schema_hash(&generate_response_schema()),
            ),
            (
                "embed_request".to_owned(),
                schema_hash(&crate::embed_request_schema()),
            ),
            (
                "embed_request_with_dim".to_owned(),
                schema_hash(&crate::embed_request_schema_with_dim()),
            ),
            (
                "embed_response".to_owned(),
                schema_hash(&crate::embed_response_schema()),
            ),
            (
                "kv_blocks".to_owned(),
                schema_hash(&crate::kv_blocks_schema()),
            ),
        ];
        for &dim in SUPPORTED_EMBEDDING_DIMS {
            schemas.push((
                format!("embed_response_{dim}"),
                schema_hash(&embedding_response_schema_for(dim)),
            ));
        }
        let backend_name = self.inner.executor.as_deref().map_or_else(
            || self.inner.backend.name(),
            FlightGenerateExecutor::backend_name,
        );
        let mut out = String::from("{\"ready\":true,\"backend\":\"");
        push_json_string(&mut out, backend_name);
        out.push_str("\",\"model\":\"reference\",\"default_embedding_dim\":");
        out.push_str(&self.inner.default_embedding_dim.to_string());
        out.push_str(",\"schema_hash\":\"");
        push_json_string(&mut out, &schema_hash(&generate_response_schema()));
        out.push_str("\",\"schemas\":{");
        for (i, (name, hash)) in schemas.iter().enumerate() {
            if i != 0 {
                out.push(',');
            }
            out.push('"');
            push_json_string(&mut out, name);
            out.push_str("\":\"");
            push_json_string(&mut out, hash);
            out.push('"');
        }
        out.push_str("}}");
        out
    }

    fn describe(&self, request_id: &str) -> FlightInfo {
        let state = self
            .lock_requests()
            .get(request_id)
            .cloned()
            .unwrap_or_else(|| RequestState {
                batches: Vec::new(),
                schema: generate_response_schema(),
                path: GENERATE_PATH,
            });
        self.describe_state(request_id, &state)
    }

    fn describe_state(&self, request_id: &str, state: &RequestState) -> FlightInfo {
        let queued = state.batches.len();
        let mut info = FlightInfo::new()
            .try_with_schema(state.schema.as_ref())
            .expect("response schema is encodable")
            .with_descriptor(FlightDescriptor::new_path(vec![
                state.path.to_owned(),
                request_id.to_owned(),
            ]))
            .with_endpoint(FlightEndpoint::new().with_ticket(Ticket::new(request_id.to_owned())))
            .with_total_records(i64::try_from(queued).unwrap_or(-1));
        info.ordered = true;
        info
    }

    /// Derive a deterministic, L2-normalised embedding of width `dim` for one token.
    ///
    /// Runs `Backend::forward(&[token_id])` so backend health/errors surface
    /// consistently, then computes the Matryoshka-ordered pooled embedding
    /// matching `quarrel_api::embeddings::TextEmbedder`.
    fn embed_token(&self, token_id: i32, dim: usize) -> Result<Vec<f32>, FlightError> {
        let _logits = self
            .inner
            .backend
            .forward(&[token_id])
            .map_err(|err| FlightError::Engine(err.to_string()))?;
        compute_pooled_embedding(&[token_id], dim)
    }

    fn enqueue_generate(&self, batches: Vec<RecordBatch>) -> Result<Vec<String>, Status> {
        let mut enqueued = Vec::new();
        for batch in batches {
            let decoded = decode_generate_request_view(&batch).map_err(FlightError::to_status)?;
            let request_id = decoded.request_id.as_str().to_owned();
            let seed = deterministic_seed(&request_id);
            let native_tokens = match self.inner.executor.as_deref() {
                Some(executor) => executor
                    .generate_for_model(
                        decoded.model.as_str(),
                        decoded.token_ids,
                        &decoded.params,
                        seed,
                        self.inner.queue_depth,
                    )
                    .map_err(FlightError::to_status)?,
                None => None,
            };
            // The prompt is borrowed directly from the Arrow buffer; no token
            // vector is copied on the request path.
            let tokens: Vec<Token> = match native_tokens {
                Some(tokens) => tokens.into_iter().take(self.inner.queue_depth).collect(),
                None => generate(
                    self.inner.backend.as_ref(),
                    decoded.token_ids,
                    &decoded.params,
                    seed,
                    self.inner.queue_depth,
                )
                .map_err(|err| FlightError::Engine(err.to_string()))?
                .into_iter()
                .take(self.inner.queue_depth)
                .collect(),
            };

            if tokens.is_empty() {
                return Err(Status::invalid_argument(
                    "backend produced no tokens for request",
                ));
            }
            let total = tokens.len();
            let mut builder = GenerateResponseBuilder::new().map_err(FlightError::to_status)?;
            let responses = tokens
                .into_iter()
                .enumerate()
                .map(|(index, token)| {
                    builder
                        .encode(
                            &decoded.request_id,
                            u64::try_from(index + 1).unwrap_or(u64::MAX),
                            &token,
                            index + 1 == total,
                        )
                        .map_err(FlightError::to_status)
                })
                .collect::<Result<Vec<_>, Status>>()?;
            self.lock_requests().insert(
                request_id.clone(),
                RequestState {
                    batches: responses,
                    schema: generate_response_schema(),
                    path: GENERATE_PATH,
                },
            );
            enqueued.push(request_id);
        }
        Ok(enqueued)
    }

    fn enqueue_embed(
        &self,
        batches: Vec<RecordBatch>,
        descriptor_dim: Option<usize>,
    ) -> Result<Vec<String>, Status> {
        let mut enqueued = Vec::new();
        for batch in batches {
            let rows =
                decode_embed_request_rows_with_dim(&batch).map_err(FlightError::to_status)?;
            if rows.is_empty() {
                return Err(Status::invalid_argument("embed request has no rows"));
            }
            // Group by request id while preserving first-seen order and enforcing a
            // consistent embedding dimension across all rows of a given request.
            let mut grouped: Vec<(String, usize, Vec<RecordBatch>)> = Vec::new();
            for (request_id, token_id, row_dim) in rows {
                let dim = match (descriptor_dim, row_dim) {
                    (Some(d), Some(r)) if d != r => {
                        return Err(Status::invalid_argument(format!(
                            "descriptor dimension {d} disagrees with batch dimension {r}"
                        )));
                    }
                    (_, Some(r)) => r,
                    (Some(d), None) => d,
                    (None, None) => self.inner.default_embedding_dim,
                };
                let embedding = self
                    .embed_token(token_id, dim)
                    .map_err(FlightError::to_status)?;
                let response = encode_embedding(&request_id, token_id, &embedding)
                    .map_err(FlightError::to_status)?;
                let id = request_id.as_str().to_owned();
                match grouped.iter_mut().find(|(existing, _, _)| existing == &id) {
                    Some((_, existing_dim, responses)) => {
                        if *existing_dim != dim {
                            return Err(Status::invalid_argument(format!(
                                "conflicting embedding dimensions ({existing_dim} vs {dim}) for request {id}"
                            )));
                        }
                        responses.push(response);
                    }
                    None => grouped.push((id, dim, vec![response])),
                }
            }
            for (request_id, dim, responses) in grouped {
                let schema = embedding_response_schema_for(dim);
                self.lock_requests().insert(
                    request_id.clone(),
                    RequestState {
                        batches: responses,
                        schema,
                        path: EMBED_PATH,
                    },
                );
                enqueued.push(request_id);
            }
        }
        Ok(enqueued)
    }

    fn enqueue_kv_blocks(&self, batches: Vec<RecordBatch>) -> Result<Vec<String>, Status> {
        if batches.is_empty() {
            return Err(Status::invalid_argument("kv block stream has no batches"));
        }
        let mut grouped: Vec<(String, SchemaRef, Vec<RecordBatch>)> = Vec::new();
        for batch in batches {
            let decoded = decode_kv_block(&batch).map_err(FlightError::to_status)?;
            let request_id = decoded.request_id.as_str().to_owned();
            let schema = batch.schema();
            match grouped.iter_mut().find(|(id, _, _)| id == &request_id) {
                Some((_, existing_schema, stored)) => {
                    if existing_schema.as_ref() != schema.as_ref() {
                        return Err(Status::invalid_argument(format!(
                            "conflicting KV block schema for request {request_id}"
                        )));
                    }
                    stored.push(batch);
                }
                None => grouped.push((request_id, schema, vec![batch])),
            }
        }
        let mut enqueued = Vec::with_capacity(grouped.len());
        let mut total_blocks = 0usize;
        {
            let mut requests = self.lock_requests();
            for (request_id, schema, stored) in grouped {
                total_blocks += stored.len();
                requests.insert(
                    request_id.clone(),
                    RequestState {
                        batches: stored,
                        schema,
                        path: KV_BLOCKS_PATH,
                    },
                );
                enqueued.push(request_id);
            }
        }
        metrics::gauge!(
            quarrel_observability::metrics::KV_CACHE_BLOCKS_USED,
            "model" => "flight",
            "pool" => "flight"
        )
        .set(total_blocks as f64);
        metrics::counter!(
            quarrel_observability::metrics::KV_CACHE_LOOKUPS,
            "model" => "flight",
            "pool" => "flight"
        )
        .increment(total_blocks as u64);
        metrics::counter!(
            quarrel_observability::metrics::KV_CACHE_HITS,
            "model" => "flight",
            "pool" => "flight"
        )
        .increment(total_blocks as u64);
        Ok(enqueued)
    }
}

fn push_json_string(out: &mut String, value: &str) {
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
}

fn request_id_from_descriptor(descriptor: &FlightDescriptor) -> Option<String> {
    if !descriptor.path.is_empty() {
        let last = descriptor.path.last()?;
        if last == GENERATE_PATH || last == EMBED_PATH || last == KV_BLOCKS_PATH {
            return None;
        }
        return Some(last.clone());
    }
    let cmd = String::from_utf8(descriptor.cmd.to_vec()).ok()?;
    if cmd.is_empty() { None } else { Some(cmd) }
}

fn deterministic_seed(request_id: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in request_id.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn record_flight_metrics(
    method: &'static str,
    status: &'static str,
    bytes_in: u64,
    bytes_out: u64,
    elapsed: std::time::Duration,
) {
    metrics::counter!(
        quarrel_observability::metrics::FLIGHT_BATCHES,
        "method" => method,
        "status" => status,
    )
    .increment(1);
    if bytes_in > 0 {
        metrics::counter!(
            quarrel_observability::metrics::FLIGHT_BYTES,
            "method" => method,
            "direction" => "in",
        )
        .increment(bytes_in);
    }
    if bytes_out > 0 {
        metrics::counter!(
            quarrel_observability::metrics::FLIGHT_BYTES,
            "method" => method,
            "direction" => "out",
        )
        .increment(bytes_out);
    }
    metrics::histogram!(
        quarrel_observability::metrics::FLIGHT_BATCH_DURATION,
        "method" => method
    )
    .record(elapsed.as_secs_f64());
}

#[tonic::async_trait]
impl FlightService for QuarrelFlightService {
    type HandshakeStream = HandshakeStream;
    type ListFlightsStream = FlightInfoStream;
    type DoGetStream = FlightDataStream;
    type DoPutStream = PutResultStream;
    type DoExchangeStream = FlightDataStream;
    type DoActionStream = ActionResultStream;
    type ListActionsStream = Pin<Box<dyn Stream<Item = Result<ActionType, Status>> + Send>>;

    async fn handshake(
        &self,
        _request: Request<tonic::Streaming<arrow_flight::HandshakeRequest>>,
    ) -> Result<Response<Self::HandshakeStream>, Status> {
        Err(Status::unimplemented("handshake is not required"))
    }

    async fn list_flights(
        &self,
        request: Request<Criteria>,
    ) -> Result<Response<Self::ListFlightsStream>, Status> {
        let criteria = String::from_utf8_lossy(&request.into_inner().expression).into_owned();
        let ids = self.active_requests();
        let infos: Vec<Result<FlightInfo, Status>> = ids
            .into_iter()
            .filter(|id| criteria.is_empty() || id.contains(&criteria))
            .map(|id| Ok(self.describe(&id)))
            .collect();
        Ok(Response::new(Box::pin(stream::iter(infos))))
    }

    async fn get_flight_info(
        &self,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        let descriptor = request.into_inner();
        let id = request_id_from_descriptor(&descriptor)
            .ok_or_else(|| Status::invalid_argument("missing request id in descriptor"))?;
        if self.queued_batches(&id) == 0 && !self.active_requests().contains(&id) {
            return Err(Status::not_found(format!("unknown request: {id}")));
        }
        Ok(Response::new(self.describe(&id)))
    }

    async fn poll_flight_info(
        &self,
        _request: Request<FlightDescriptor>,
    ) -> Result<Response<PollInfo>, Status> {
        Err(Status::unimplemented("poll_flight_info is not required"))
    }

    async fn get_schema(
        &self,
        _request: Request<FlightDescriptor>,
    ) -> Result<Response<SchemaResult>, Status> {
        Err(Status::unimplemented("use GetFlightInfo instead"))
    }

    async fn do_get(
        &self,
        request: Request<Ticket>,
    ) -> Result<Response<Self::DoGetStream>, Status> {
        let started = std::time::Instant::now();
        let ticket_bytes = request.get_ref().ticket.len() as u64;
        let request_id = match String::from_utf8(request.into_inner().ticket.to_vec()) {
            Ok(id) => id,
            Err(_) => {
                record_flight_metrics("do_get", "error", ticket_bytes, 0, started.elapsed());
                return Err(Status::invalid_argument(
                    "ticket must be a UTF-8 request id",
                ));
            }
        };
        let Some(state) = self.lock_requests().get(&request_id).cloned() else {
            record_flight_metrics("do_get", "error", ticket_bytes, 0, started.elapsed());
            return Err(Status::not_found(format!("unknown request: {request_id}")));
        };

        let out_bytes: u64 = state
            .batches
            .iter()
            .map(|batch| batch.get_array_memory_size() as u64)
            .sum();
        record_flight_metrics("do_get", "ok", ticket_bytes, out_bytes, started.elapsed());

        // Move the batch vector into a RecordBatchStream; Arrow payload buffers
        // stay shared and are not copied before the Flight encoder sees them.
        let input = record_batch_stream(state.batches).map(Ok);
        let encoded = FlightDataEncoderBuilder::new()
            .with_schema(state.schema)
            .build(input)
            .map(|result| result.map_err(Status::from));
        Ok(Response::new(Box::pin(encoded)))
    }

    async fn do_put(
        &self,
        request: Request<tonic::Streaming<FlightData>>,
    ) -> Result<Response<Self::DoPutStream>, Status> {
        let started = std::time::Instant::now();
        let mut inbound = request.into_inner();
        let mut frames = Vec::new();
        let mut bytes_in: u64 = 0;
        while let Some(frame) = inbound.message().await? {
            bytes_in += (frame.data_header.len() + frame.data_body.len()) as u64;
            frames.push(frame);
        }
        let Some(descriptor) = frames
            .first()
            .and_then(|frame| frame.flight_descriptor.clone())
        else {
            record_flight_metrics("do_put", "error", bytes_in, 0, started.elapsed());
            return Err(Status::invalid_argument("DoPut stream has no descriptor"));
        };
        let path = descriptor.path.first().map(String::as_str);
        let enqueued = match path {
            None | Some(GENERATE_PATH) => {
                let batches = match utils::flight_data_to_batches(&frames) {
                    Ok(batches) => batches,
                    Err(err) => {
                        record_flight_metrics("do_put", "error", bytes_in, 0, started.elapsed());
                        return Err(FlightError::Transport(err.to_string()).into());
                    }
                };
                match self.enqueue_generate(batches) {
                    Ok(ids) => ids,
                    Err(status) => {
                        record_flight_metrics("do_put", "error", bytes_in, 0, started.elapsed());
                        return Err(status);
                    }
                }
            }
            Some(EMBED_PATH) => {
                let descriptor_dim = match descriptor.path.get(1) {
                    Some(raw) => {
                        let Ok(parsed) = raw.parse::<usize>() else {
                            record_flight_metrics(
                                "do_put",
                                "error",
                                bytes_in,
                                0,
                                started.elapsed(),
                            );
                            return Err(Status::invalid_argument(format!(
                                "invalid embedding dimension in descriptor: {raw}"
                            )));
                        };
                        if parsed == 0 || parsed > MAX_EMBEDDING_DIM {
                            record_flight_metrics(
                                "do_put",
                                "error",
                                bytes_in,
                                0,
                                started.elapsed(),
                            );
                            return Err(Status::invalid_argument(format!(
                                "embedding dimension must be between 1 and {MAX_EMBEDDING_DIM}, got {parsed}"
                            )));
                        }
                        Some(parsed)
                    }
                    None => None,
                };
                let batches = match utils::flight_data_to_batches(&frames) {
                    Ok(batches) => batches,
                    Err(err) => {
                        record_flight_metrics("do_put", "error", bytes_in, 0, started.elapsed());
                        return Err(FlightError::Transport(err.to_string()).into());
                    }
                };
                match self.enqueue_embed(batches, descriptor_dim) {
                    Ok(ids) => ids,
                    Err(status) => {
                        record_flight_metrics("do_put", "error", bytes_in, 0, started.elapsed());
                        return Err(status);
                    }
                }
            }
            Some(KV_BLOCKS_PATH) => {
                let batches = match utils::flight_data_to_batches(&frames) {
                    Ok(batches) => batches,
                    Err(err) => {
                        record_flight_metrics("do_put", "error", bytes_in, 0, started.elapsed());
                        return Err(FlightError::Transport(err.to_string()).into());
                    }
                };
                match self.enqueue_kv_blocks(batches) {
                    Ok(ids) => ids,
                    Err(status) => {
                        record_flight_metrics("do_put", "error", bytes_in, 0, started.elapsed());
                        return Err(status);
                    }
                }
            }
            Some(other) => {
                record_flight_metrics("do_put", "error", bytes_in, 0, started.elapsed());
                return Err(Status::unimplemented(format!(
                    "unsupported descriptor: {other}"
                )));
            }
        };

        let metadata = enqueued.join(",");
        record_flight_metrics(
            "do_put",
            "ok",
            bytes_in,
            metadata.len() as u64,
            started.elapsed(),
        );
        let results = async_stream::stream! {
            yield Ok::<PutResult, Status>(PutResult {
                app_metadata: Bytes::from(metadata),
            });
        };
        Ok(Response::new(Box::pin(results)))
    }

    async fn do_exchange(
        &self,
        _request: Request<tonic::Streaming<FlightData>>,
    ) -> Result<Response<Self::DoExchangeStream>, Status> {
        Err(Status::unimplemented("do_exchange is not required"))
    }

    async fn do_action(
        &self,
        request: Request<Action>,
    ) -> Result<Response<Self::DoActionStream>, Status> {
        let started = std::time::Instant::now();
        let action = request.into_inner();
        let bytes_in = action.body.len() as u64;
        if action.r#type != HEALTH_ACTION {
            record_flight_metrics("do_action", "error", bytes_in, 0, started.elapsed());
            return Err(Status::invalid_argument(format!(
                "unknown action: {}",
                action.r#type
            )));
        }
        let body = Bytes::from(self.health_json());
        record_flight_metrics(
            "do_action",
            "ok",
            bytes_in,
            body.len() as u64,
            started.elapsed(),
        );
        Ok(Response::new(Box::pin(stream::once(async move {
            Ok(arrow_flight::Result { body })
        }))))
    }

    async fn list_actions(
        &self,
        _request: Request<Empty>,
    ) -> Result<Response<Self::ListActionsStream>, Status> {
        let action = ActionType {
            r#type: HEALTH_ACTION.to_owned(),
            description: "Readiness and Arrow schema hashes".to_owned(),
        };
        Ok(Response::new(Box::pin(stream::iter(vec![Ok(action)]))))
    }
}

impl std::fmt::Debug for QuarrelFlightService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("QuarrelFlightService")
            .field("backend", &self.inner.backend.name())
            .field("requests", &self.lock_requests().len())
            .finish()
    }
}

impl std::fmt::Display for QuarrelFlightService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "QuarrelFlightService(backend={}, requests={})",
            self.inner.backend.name(),
            self.lock_requests().len()
        )
    }
}

/// Build a tonic server for the Flight service.
#[must_use]
pub fn flight_server(
    service: QuarrelFlightService,
) -> arrow_flight::flight_service_server::FlightServiceServer<QuarrelFlightService> {
    arrow_flight::flight_service_server::FlightServiceServer::new(service)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{encode_generate_request, encode_kv_block};
    use quarrel_core::{
        BlockId, GenerateRequest, KvBlock, KvDtype, ModelId, RequestId, SamplingParams,
    };

    struct MockExecutor {
        tokens: Option<Vec<Token>>,
    }

    impl FlightGenerateExecutor for MockExecutor {
        fn generate_for_model(
            &self,
            _model_id: &str,
            _token_ids: &[i32],
            _params: &SamplingParams,
            _seed: u64,
            _max_tokens: usize,
        ) -> Result<Option<Vec<Token>>, FlightError> {
            Ok(self.tokens.clone())
        }

        fn backend_name(&self) -> &str {
            "mock-native"
        }
    }

    #[test]
    fn executor_routes_native_and_falls_back_cleanly() {
        let svc = QuarrelFlightService::default().with_executor(Arc::new(MockExecutor {
            tokens: Some(vec![Token::new(42, -0.1), Token::new(43, -0.2)]),
        }));
        assert!(svc.health_json().contains("\"backend\":\"mock-native\""));

        let req = GenerateRequest::new(
            RequestId::new("exec-1").unwrap(),
            ModelId::new("m").unwrap(),
            vec![1, 2],
            SamplingParams {
                temperature: 0.0,
                max_tokens: 4,
                ..SamplingParams::new()
            },
            false,
        )
        .unwrap();
        let batch = encode_generate_request(&req).unwrap();
        let ids = svc.enqueue_generate(vec![batch]).unwrap();
        assert_eq!(ids, vec!["exec-1"]);
        assert_eq!(svc.queued_batches("exec-1"), 2);

        // Fallback when executor returns Ok(None).
        let fallback_svc =
            QuarrelFlightService::default().with_executor(Arc::new(MockExecutor { tokens: None }));
        let batch2 = encode_generate_request(&req).unwrap();
        let ids2 = fallback_svc.enqueue_generate(vec![batch2]).unwrap();
        assert_eq!(ids2, vec!["exec-1"]);
        assert!(fallback_svc.queued_batches("exec-1") >= 1);
    }

    #[test]
    fn kv_blocks_enqueue_validates_and_stores_zero_copy() {
        let svc = QuarrelFlightService::default();
        assert!(svc.enqueue_kv_blocks(Vec::new()).is_err());

        let req_id = RequestId::new("kv-unit-1").unwrap();
        let b1 = encode_kv_block(&KvBlock::new(
            req_id.clone(),
            BlockId::new(0),
            0,
            KvDtype::F16,
            vec![1, 2, 3, 4],
        ))
        .unwrap();
        let b2 = encode_kv_block(&KvBlock::new(
            req_id.clone(),
            BlockId::new(1),
            1,
            KvDtype::F16,
            vec![5, 6, 7, 8],
        ))
        .unwrap();
        let enqueued = svc.enqueue_kv_blocks(vec![b1.clone(), b2]).unwrap();
        assert_eq!(enqueued, vec!["kv-unit-1"]);
        assert_eq!(svc.queued_batches("kv-unit-1"), 2);

        let info = svc.describe("kv-unit-1");
        assert_eq!(info.total_records, 2);
        let descriptor = info.flight_descriptor.unwrap();
        assert_eq!(descriptor.path[0], KV_BLOCKS_PATH);
        assert_eq!(
            request_id_from_descriptor(&FlightDescriptor::new_path(vec![
                KV_BLOCKS_PATH.to_owned()
            ])),
            None
        );

        // Conflicting block payload width for the same request_id must fail cleanly.
        let b_wide = encode_kv_block(&KvBlock::new(
            req_id,
            BlockId::new(2),
            0,
            KvDtype::F16,
            vec![1, 2, 3, 4, 5, 6, 7, 8],
        ))
        .unwrap();
        assert!(svc.enqueue_kv_blocks(vec![b1, b_wide]).is_err());
    }
}
