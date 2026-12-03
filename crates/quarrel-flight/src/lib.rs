//! Arrow Flight Agent plane for `quarrel-rs`.
//!
//! This crate implements the schemas, zero-copy-friendly adapters, Longbow
//! split-port streaming client and gRPC service described by
//! `api/flight-schema.md`. All payloads stay as Arrow `RecordBatch`es until
//! they reach an adapter.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod adapters;
mod error;
mod ipc;
pub mod longbow;
#[cfg(feature = "otel")]
pub mod otel;
mod pool;
mod schema;
mod service;
mod stream;

pub use adapters::{
    DEFAULT_MODEL_ID, FINISH_REASON_LENGTH, GenerateRequestView, GenerateResponseBuilder,
    assert_kv_dtype_endianness, compute_pooled_embedding, decode_embed_request,
    decode_embed_request_rows, decode_embed_request_rows_with_dim, decode_embedding,
    decode_finished, decode_generate_request, decode_generate_request_view,
    decode_generate_response, decode_kv_block, decode_top_logprobs, embedding_matrix_values,
    embedding_response_schema_for, embedding_values, encode_embed_request,
    encode_embed_request_with_dim, encode_embedding, encode_embedding_batch_zero_copy,
    encode_generate_request, encode_generate_response, encode_generate_response_from_arrays,
    encode_generate_response_with_logprobs, encode_kv_block, generate_response_token_schema,
    kv_block_payload, kv_blocks_schema_for, parse_kv_dtype, request_stop_token_ids,
    request_token_ids, response_logprobs, response_token_ids,
};
pub use error::FlightError;
pub use ipc::{batch_to_ipc, ipc_to_batch};
pub use longbow::{
    DEFAULT_LONGBOW_DATA_URI, DEFAULT_LONGBOW_META_URI, LONGBOW_ENDPOINT_ENV,
    LONGBOW_META_ENDPOINT_ENV, LONGBOW_PRIMARY_DIMS, LongbowBatchMetadata, LongbowClient,
    LongbowConfig, LongbowDtype, LongbowSearchTicket, SearchHit, TurboQuantParityCase,
    TurboQuantParityFixture, brute_force_topk, build_turboquant_parity_fixture, cosine_similarity,
    decode_longbow_turboquant_batch, decode_search_hits, encode_longbow_f32_batch,
    encode_longbow_f32_batch_zero_copy, encode_longbow_turboquant_batch, encode_search_hits,
    l2_distance_squared, longbow_embedding_schema, longbow_f32_vector_slice,
    longbow_search_result_schema, longbow_turboquant_schema, recall_at_k,
    validate_longbow_export_batch,
};
pub use pool::{PooledResponseBuilder, ResponseBatchPool};
pub use schema::{
    DEFAULT_EMBEDDING_DIM, DEFAULT_KV_BLOCK_BYTES, MAX_EMBEDDING_DIM, SUPPORTED_EMBEDDING_DIMS,
    canonical_fields_json, embed_request_schema, embed_request_schema_with_dim,
    embed_response_schema, generate_request_schema, generate_response_schema, kv_blocks_schema,
    schema_hash,
};
pub use service::{
    DEFAULT_QUEUE_DEPTH, EMBED_PATH, FlightGenerateExecutor, GENERATE_PATH, HEALTH_ACTION,
    KV_BLOCKS_PATH, QuarrelFlightService, flight_server,
};
pub use stream::{RecordBatchStream, record_batch_stream, record_batch_stream_from_iter};

/// Arrow `RecordBatch`, re-exported for convenience of Flight clients.
pub use arrow::record_batch::RecordBatch;
