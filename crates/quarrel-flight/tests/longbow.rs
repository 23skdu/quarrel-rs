//! Phase 12 integration tests for Longbow split-port Arrow Flight streaming.
//!
//! Spins up TWO independent in-process tonic Arrow Flight servers mirroring
//! Longbow's real split-port architecture:
//!
//! - **Data Server (port :3000 role)**: accepts `DoPut` ingestion (rejecting
//!   dimension or dtype mismatches with `InvalidArgument`) and serves `DoGet`
//!   vector search streams.
//! - **Meta Server (port :3001 role)**: serves `ListFlights`, `GetFlightInfo`,
//!   and `DoAction` while explicitly disabling `DoPut` (just like Longbow).

use std::{
    collections::HashMap,
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use arrow::{
    array::{Array, Float32Array, Int64Array},
    record_batch::RecordBatch,
};
use arrow_flight::{
    Action, ActionType, Criteria, Empty, FlightData, FlightDescriptor, FlightEndpoint, FlightInfo,
    HandshakeResponse, PollInfo, PutResult, SchemaResult, Ticket,
    encode::FlightDataEncoderBuilder,
    flight_service_server::{FlightService, FlightServiceServer},
    utils,
};
use bytes::Bytes;
use futures::{Stream, StreamExt, stream};
use quarrel_flight::{
    FlightError, LONGBOW_PRIMARY_DIMS, LongbowBatchMetadata, LongbowClient, LongbowConfig,
    LongbowDtype, LongbowSearchTicket, brute_force_topk, compute_pooled_embedding,
    decode_longbow_turboquant_batch, encode_longbow_f32_batch_zero_copy,
    encode_longbow_turboquant_batch, encode_search_hits, longbow_f32_vector_slice,
    longbow_search_result_schema, recall_at_k, validate_longbow_export_batch,
};
use tonic::{Request, Response, Status};

type FlightDataStream = Pin<Box<dyn Stream<Item = Result<FlightData, Status>> + Send>>;
type PutResultStream = Pin<Box<dyn Stream<Item = Result<PutResult, Status>> + Send>>;
type ActionResultStream = Pin<Box<dyn Stream<Item = Result<arrow_flight::Result, Status>> + Send>>;
type FlightInfoStream = Pin<Box<dyn Stream<Item = Result<FlightInfo, Status>> + Send>>;
type HandshakeStream = Pin<Box<dyn Stream<Item = Result<HandshakeResponse, Status>> + Send>>;

#[derive(Clone)]
struct DatasetEntry {
    dim: usize,
    dtype: LongbowDtype,
    schema: arrow::datatypes::SchemaRef,
    vectors: Vec<(i64, Vec<f32>)>,
}

#[derive(Default)]
struct SharedStore {
    datasets: Mutex<HashMap<String, DatasetEntry>>,
    data_do_put_calls: AtomicUsize,
    data_do_get_calls: AtomicUsize,
    meta_list_calls: AtomicUsize,
    meta_info_calls: AtomicUsize,
    meta_action_calls: AtomicUsize,
}

#[derive(Clone)]
struct MockLongbowServer {
    role: &'static str,
    store: Arc<SharedStore>,
}

#[tonic::async_trait]
impl FlightService for MockLongbowServer {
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
        Err(Status::unimplemented("handshake"))
    }

    async fn list_flights(
        &self,
        _request: Request<Criteria>,
    ) -> Result<Response<Self::ListFlightsStream>, Status> {
        if self.role != "meta" {
            return Err(Status::failed_precondition(
                "ListFlights must target the meta server (:3001)",
            ));
        }
        self.store.meta_list_calls.fetch_add(1, Ordering::SeqCst);
        let guard = self.store.datasets.lock().unwrap();
        let infos: Vec<Result<FlightInfo, Status>> = guard
            .iter()
            .map(|(name, entry)| {
                let info = FlightInfo::new()
                    .try_with_schema(entry.schema.as_ref())
                    .map_err(|e| Status::internal(e.to_string()))?
                    .with_descriptor(FlightDescriptor::new_path(vec![name.clone()]))
                    .with_total_records(entry.vectors.len() as i64);
                Ok(info)
            })
            .collect();
        Ok(Response::new(Box::pin(stream::iter(infos))))
    }

    async fn get_flight_info(
        &self,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        if self.role != "meta" {
            return Err(Status::failed_precondition(
                "GetFlightInfo must target the meta server (:3001)",
            ));
        }
        self.store.meta_info_calls.fetch_add(1, Ordering::SeqCst);
        let descriptor = request.into_inner();
        let name = descriptor
            .path
            .first()
            .ok_or_else(|| Status::invalid_argument("missing dataset name"))?;
        let guard = self.store.datasets.lock().unwrap();
        let entry = guard
            .get(name)
            .ok_or_else(|| Status::not_found(format!("unknown dataset: {name}")))?;
        let info = FlightInfo::new()
            .try_with_schema(entry.schema.as_ref())
            .map_err(|e| Status::internal(e.to_string()))?
            .with_descriptor(FlightDescriptor::new_path(vec![name.clone()]))
            .with_endpoint(FlightEndpoint::new().with_ticket(Ticket::new(name.clone())))
            .with_total_records(entry.vectors.len() as i64);
        Ok(Response::new(info))
    }

    async fn poll_flight_info(
        &self,
        _request: Request<FlightDescriptor>,
    ) -> Result<Response<PollInfo>, Status> {
        Err(Status::unimplemented("poll_flight_info"))
    }

    async fn get_schema(
        &self,
        _request: Request<FlightDescriptor>,
    ) -> Result<Response<SchemaResult>, Status> {
        Err(Status::unimplemented("get_schema"))
    }

    async fn do_get(
        &self,
        request: Request<Ticket>,
    ) -> Result<Response<Self::DoGetStream>, Status> {
        if self.role != "data" {
            return Err(Status::failed_precondition(
                "DoGet vector search must target the data server (:3000)",
            ));
        }
        self.store.data_do_get_calls.fetch_add(1, Ordering::SeqCst);
        let ticket: LongbowSearchTicket = serde_json::from_slice(&request.into_inner().ticket)
            .map_err(|e| Status::invalid_argument(format!("invalid search ticket JSON: {e}")))?;
        let corpus = {
            let guard = self.store.datasets.lock().unwrap();
            let entry = guard
                .get(&ticket.dataset)
                .ok_or_else(|| Status::not_found(format!("unknown dataset: {}", ticket.dataset)))?;
            if entry.dim != ticket.vector.len() {
                return Err(Status::invalid_argument(format!(
                    "query dimension {} != dataset dimension {}",
                    ticket.vector.len(),
                    entry.dim
                )));
            }
            entry.vectors.clone()
        };
        let hits = brute_force_topk(&corpus, &ticket.vector, ticket.k);
        let batch = encode_search_hits(&hits).map_err(FlightError::to_status)?;
        let encoded = FlightDataEncoderBuilder::new()
            .with_schema(longbow_search_result_schema())
            .build(stream::iter(vec![Ok::<
                RecordBatch,
                arrow_flight::error::FlightError,
            >(batch)]))
            .map(|r| r.map_err(Status::from));
        Ok(Response::new(Box::pin(encoded)))
    }

    async fn do_put(
        &self,
        request: Request<tonic::Streaming<FlightData>>,
    ) -> Result<Response<Self::DoPutStream>, Status> {
        if self.role != "data" {
            return Err(Status::failed_precondition(
                "DoPut is disabled on meta server (:3001); target data server (:3000)",
            ));
        }
        self.store.data_do_put_calls.fetch_add(1, Ordering::SeqCst);
        let mut inbound = request.into_inner();
        let mut frames = Vec::new();
        while let Some(frame) = inbound.message().await? {
            frames.push(frame);
        }
        let descriptor = frames
            .first()
            .and_then(|f| f.flight_descriptor.clone())
            .ok_or_else(|| Status::invalid_argument("missing FlightDescriptor"))?;
        let dataset = descriptor
            .path
            .first()
            .cloned()
            .ok_or_else(|| Status::invalid_argument("missing dataset path"))?;
        let batches = utils::flight_data_to_batches(&frames)
            .map_err(|e| Status::invalid_argument(format!("failed to decode FlightData: {e}")))?;

        let mut ingested = 0usize;
        for batch in batches {
            let meta = LongbowBatchMetadata::from_arrow_metadata(batch.schema().metadata())
                .map_err(FlightError::to_status)?;
            let mut guard = self.store.datasets.lock().unwrap();
            if let Some(existing) = guard.get(&dataset) {
                if existing.dim != meta.dimension {
                    return Err(Status::invalid_argument(format!(
                        "dataset {dataset} dimension mismatch: expected {}, got {}",
                        existing.dim, meta.dimension
                    )));
                }
                if existing.dtype != meta.dtype {
                    return Err(Status::invalid_argument(format!(
                        "dataset {dataset} dtype mismatch: expected {}, got {}",
                        existing.dtype.as_str(),
                        meta.dtype.as_str()
                    )));
                }
            }
            validate_longbow_export_batch(&batch, meta.dimension, meta.dtype)
                .map_err(FlightError::to_status)?;

            let decoded_rows: Vec<(i64, Vec<f32>)> = match meta.dtype {
                LongbowDtype::Float32 => {
                    let ids = batch
                        .column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .ok_or_else(|| Status::invalid_argument("id column must be Int64"))?;
                    let (flat, dim) =
                        longbow_f32_vector_slice(&batch).map_err(FlightError::to_status)?;
                    (0..batch.num_rows())
                        .map(|r| (ids.value(r), flat[r * dim..(r + 1) * dim].to_vec()))
                        .collect()
                }
                LongbowDtype::TurboQuant => {
                    let (ids, vecs) =
                        decode_longbow_turboquant_batch(&batch).map_err(FlightError::to_status)?;
                    ids.into_iter().zip(vecs).collect()
                }
            };
            ingested += decoded_rows.len();
            let entry = guard
                .entry(dataset.clone())
                .or_insert_with(|| DatasetEntry {
                    dim: meta.dimension,
                    dtype: meta.dtype,
                    schema: batch.schema(),
                    vectors: Vec::new(),
                });
            entry.vectors.extend(decoded_rows);
        }

        let summary = format!("{dataset}:{ingested}");
        Ok(Response::new(Box::pin(stream::once(async move {
            Ok(PutResult {
                app_metadata: Bytes::from(summary),
            })
        }))))
    }

    async fn do_exchange(
        &self,
        _request: Request<tonic::Streaming<FlightData>>,
    ) -> Result<Response<Self::DoExchangeStream>, Status> {
        Err(Status::unimplemented("do_exchange"))
    }

    async fn do_action(
        &self,
        request: Request<Action>,
    ) -> Result<Response<Self::DoActionStream>, Status> {
        if self.role != "meta" {
            return Err(Status::failed_precondition(
                "DoAction must target the meta server (:3001)",
            ));
        }
        self.store.meta_action_calls.fetch_add(1, Ordering::SeqCst);
        let action = request.into_inner();
        let body = format!("{{\"ok\":true,\"action\":\"{}\"}}", action.r#type);
        Ok(Response::new(Box::pin(stream::once(async move {
            Ok(arrow_flight::Result {
                body: Bytes::from(body),
            })
        }))))
    }

    async fn list_actions(
        &self,
        _request: Request<Empty>,
    ) -> Result<Response<Self::ListActionsStream>, Status> {
        Ok(Response::new(Box::pin(stream::iter(Vec::new()))))
    }
}

async fn spawn_split_port_cluster() -> (
    LongbowConfig,
    Arc<SharedStore>,
    tokio::task::JoinHandle<()>,
    tokio::task::JoinHandle<()>,
) {
    let store = Arc::new(SharedStore::default());

    let data_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let data_addr = data_listener.local_addr().unwrap();
    let data_server = MockLongbowServer {
        role: "data",
        store: Arc::clone(&store),
    };
    let data_handle = tokio::spawn(async move {
        let incoming = async_stream::stream! {
            while let Ok((socket, _)) = data_listener.accept().await {
                yield Ok::<_, std::io::Error>(socket);
            }
        };
        tonic::transport::Server::builder()
            .add_service(FlightServiceServer::new(data_server))
            .serve_with_incoming(incoming)
            .await
            .unwrap();
    });

    let meta_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let meta_addr = meta_listener.local_addr().unwrap();
    let meta_server = MockLongbowServer {
        role: "meta",
        store: Arc::clone(&store),
    };
    let meta_handle = tokio::spawn(async move {
        let incoming = async_stream::stream! {
            while let Ok((socket, _)) = meta_listener.accept().await {
                yield Ok::<_, std::io::Error>(socket);
            }
        };
        tonic::transport::Server::builder()
            .add_service(FlightServiceServer::new(meta_server))
            .serve_with_incoming(incoming)
            .await
            .unwrap();
    });

    let config = LongbowConfig::new(
        format!("http://{data_addr}"),
        format!("http://{meta_addr}"),
        "quarrel-golden",
    );
    (config, store, data_handle, meta_handle)
}

#[tokio::test]
async fn split_port_export_discovery_and_recall_at_10_across_128_384_768() {
    let (config, store, data_handle, meta_handle) = spawn_split_port_cluster().await;
    let client = LongbowClient::connect(config).await.unwrap();

    let corpus_size = 64usize;
    for &dim in LONGBOW_PRIMARY_DIMS {
        let dataset = format!("corpus_dim_{dim}");
        let mut corpus = Vec::with_capacity(corpus_size);
        let mut flat = Vec::with_capacity(corpus_size * dim);
        let mut ids = Vec::with_capacity(corpus_size);
        for doc_id in 0..corpus_size {
            let tokens = [
                1000 + doc_id as i32,
                (doc_id as i32 * 7) % 512,
                (doc_id as i32 % 5) + 1,
            ];
            let vec = compute_pooled_embedding(&tokens, dim).unwrap();
            ids.push(doc_id as i64);
            flat.extend_from_slice(&vec);
            corpus.push((doc_id as i64, vec));
        }

        // Zero-copy wrap: buffer pointer identity must be preserved.
        let id_array = Int64Array::from(ids);
        let vec_array = Float32Array::from(flat);
        let raw_ptr = vec_array.values().as_ptr();
        let meta = LongbowBatchMetadata::float32("quarrel-embed-v1", dim, "golden-prompts");
        let batch = encode_longbow_f32_batch_zero_copy(id_array, vec_array, dim, &meta).unwrap();
        let (borrowed, width) = longbow_f32_vector_slice(&batch).unwrap();
        assert_eq!(width, dim);
        assert_eq!(borrowed.as_ptr(), raw_ptr);

        // DoPut goes to Data Server (:3000 role).
        let put_meta = client.do_put_batch(&dataset, batch).await.unwrap();
        assert_eq!(
            String::from_utf8(put_meta[0].to_vec()).unwrap(),
            format!("{dataset}:{corpus_size}")
        );

        // Discovery goes to Meta Server (:3001 role).
        let info = client.get_flight_info(&dataset).await.unwrap();
        assert_eq!(info.total_records, corpus_size as i64);

        // Search via DoGet and verify recall@10 >= 0.95 against brute-force baseline.
        let query = compute_pooled_embedding(&[1007, 49, 3], dim).unwrap();
        let expected = brute_force_topk(&corpus, &query, 10);
        let actual = client.vector_search(&dataset, &query, 10).await.unwrap();
        let recall = recall_at_k(&expected, &actual, 10);
        assert!(
            recall >= 0.95,
            "dim={dim} recall@10={recall:.3} below 0.95 threshold"
        );
        assert_eq!(actual[0].id, 7);
    }

    let flights = client.list_flights(None).await.unwrap();
    assert_eq!(flights.len(), LONGBOW_PRIMARY_DIMS.len());
    let action_res = client.do_action("health", "").await.unwrap();
    assert!(
        String::from_utf8(action_res[0].to_vec())
            .unwrap()
            .contains("\"ok\":true")
    );

    // Confirm strict split-port separation.
    assert_eq!(store.data_do_put_calls.load(Ordering::SeqCst), 3);
    assert_eq!(store.data_do_get_calls.load(Ordering::SeqCst), 3);
    assert_eq!(store.meta_list_calls.load(Ordering::SeqCst), 1);
    assert_eq!(store.meta_info_calls.load(Ordering::SeqCst), 3);
    assert_eq!(store.meta_action_calls.load(Ordering::SeqCst), 1);

    data_handle.abort();
    meta_handle.abort();
}

#[tokio::test]
async fn dimension_and_dtype_mismatches_surface_as_typed_invalid_argument() {
    let (config, _store, data_handle, meta_handle) = spawn_split_port_cluster().await;
    let client = LongbowClient::connect(config).await.unwrap();

    // Seed dataset with 384-dim float32.
    let v384 = compute_pooled_embedding(&[1, 2, 3], 384).unwrap();
    let meta384 = LongbowBatchMetadata::float32("quarrel-embed-v1", 384, "mismatch-test");
    let batch384 = encode_longbow_f32_batch_zero_copy(
        Int64Array::from(vec![1i64]),
        Float32Array::from(v384.clone()),
        384,
        &meta384,
    )
    .unwrap();
    client.do_put_batch("strict_ds", batch384).await.unwrap();

    // Sending 128-dim into a 384-dim dataset -> typed FlightError::InvalidArgument (P12-02).
    let v128 = compute_pooled_embedding(&[1, 2, 3], 128).unwrap();
    let meta128 = LongbowBatchMetadata::float32("quarrel-embed-v1", 128, "mismatch-test");
    let batch128 = encode_longbow_f32_batch_zero_copy(
        Int64Array::from(vec![2i64]),
        Float32Array::from(v128),
        128,
        &meta128,
    )
    .unwrap();
    let err = client
        .do_put_batch("strict_ds", batch128)
        .await
        .unwrap_err();
    assert!(
        matches!(err, FlightError::InvalidArgument(_)),
        "expected InvalidArgument for dim mismatch, got {err:?}"
    );

    // Sending turboquant dtype into a float32 dataset -> typed FlightError::InvalidArgument.
    let meta_tq = LongbowBatchMetadata::turboquant("quarrel-embed-v1", 384, 8, "mismatch-test");
    let batch_tq = encode_longbow_turboquant_batch(&[3i64], &v384, 384, 8, &meta_tq).unwrap();
    let err = client
        .do_put_batch("strict_ds", batch_tq)
        .await
        .unwrap_err();
    assert!(
        matches!(err, FlightError::InvalidArgument(_)),
        "expected InvalidArgument for dtype mismatch, got {err:?}"
    );

    data_handle.abort();
    meta_handle.abort();
}

#[tokio::test]
async fn turboquant_vectors_round_trip_through_longbow_with_high_recall() {
    let (config, _store, data_handle, meta_handle) = spawn_split_port_cluster().await;
    let client = LongbowClient::connect(config).await.unwrap();

    let dim = 384usize;
    let corpus_size = 48usize;
    let mut corpus = Vec::with_capacity(corpus_size);
    let mut flat = Vec::with_capacity(corpus_size * dim);
    let mut ids = Vec::with_capacity(corpus_size);
    for doc_id in 0..corpus_size {
        let vec = compute_pooled_embedding(&[500 + doc_id as i32, doc_id as i32 * 3], dim).unwrap();
        ids.push(doc_id as i64);
        flat.extend_from_slice(&vec);
        corpus.push((doc_id as i64, vec));
    }

    let meta = LongbowBatchMetadata::turboquant("quarrel-embed-v1", dim, 8, "tq-corpus");
    let tq_batch = encode_longbow_turboquant_batch(&ids, &flat, dim, 8, &meta).unwrap();
    client.do_put_batch("tq_ds", tq_batch).await.unwrap();

    let query = compute_pooled_embedding(&[512, 36], dim).unwrap();
    let expected = brute_force_topk(&corpus, &query, 10);
    let actual = client.vector_search("tq_ds", &query, 10).await.unwrap();
    let recall = recall_at_k(&expected, &actual, 10);
    assert!(
        recall >= 0.95,
        "turboquant 8-bit recall@10={recall:.3} below 0.95"
    );
    assert_eq!(actual[0].id, 12);

    data_handle.abort();
    meta_handle.abort();
}

#[test]
fn config_derives_meta_port_from_data_port() {
    assert_eq!(
        LongbowConfig::derive_meta_uri("http://127.0.0.1:3000"),
        "http://127.0.0.1:3001"
    );
    assert_eq!(
        LongbowConfig::derive_meta_uri("http://longbow.internal:4000/"),
        "http://longbow.internal:4001"
    );
}
