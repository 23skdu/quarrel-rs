//! OpenAI-compatible HTTP contract and deterministic reference inference for `quarrel-rs`.
//!
//! This crate owns the wire DTOs (also used to generate the OpenAPI document), a tiny reference
//! tokenizer, multi-width text embeddings (P11-02/P11-03), multimodal media handling and
//! vision/audio encoders (P11-01/P11-05), an inference service backed by `quarrel-engine`'s
//! `ReferenceBackend`, a bounded per-key rate limiter, the SSE event plumbing, the Ollama
//! compatibility DTOs (P10-01) and the embedded WebUI asset. The transport-specific axum handlers
//! live in `quarrel-server`.
//!
//! `ReferenceBackend` is a deterministic fixture, **not** a Go-parity model. All generated text and
//! embeddings are stable and finite but carry no semantic meaning.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod dto;
pub mod embeddings;
pub mod error;
pub mod multimodal;
pub mod native;
pub mod ratelimit;
pub mod service;
pub mod tokenizer;
pub mod webui;

pub use dto::{
    ChatChoice, ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatDelta,
    ChatMessage, ChatStreamChoice, CompletionChoice, CompletionRequest, CompletionResponse,
    ContentPart, EmbeddingList, EmbeddingObject, EmbeddingPayload, EmbeddingRequest,
    EmbeddingUsage, EncodingFormat, ErrorDetail, ErrorEnvelope, FunctionDefinition,
    FunctionReference, HealthResponse, ImageUrl, InputAudio, Model, ModelList, NamedToolChoice,
    OllamaChatMessage, OllamaChatRequest, OllamaChatResponse, OllamaCopyRequest,
    OllamaDeleteRequest, OllamaEmbedRequest, OllamaEmbedResponse, OllamaGenerateRequest,
    OllamaGenerateResponse, OllamaModelDetails, OllamaOptions, OllamaPsModel, OllamaPsResponse,
    OllamaPullRequest, OllamaPullStatus, OllamaShowRequest, OllamaShowResponse, OllamaTagModel,
    OllamaTagsResponse, OllamaVersionResponse, ReadyResponse, RerankRequest, RerankResponse,
    RerankResult, StringOrList, Tool, ToolCall, ToolCallDelta, ToolCallFunction,
    ToolCallFunctionDelta, ToolChoice, ToolChoiceMode, Usage,
};
pub use embeddings::{
    CANONICAL_EMBEDDING_DIMS, DEFAULT_RETRIEVAL_DIM, LEGACY_REFERENCE_DIM, MAX_EMBEDDING_DIM,
    TextEmbedder, mean_pool_and_normalise,
};
pub use error::ApiError;
pub use multimodal::{
    AudioEncoder, AudioFormat, DecodedMedia, ImageFormat, MAX_ENCODED_MEDIA_BYTES, MAX_MEDIA_BYTES,
    MediaKind, VisionTower, VisionTowerConfig, decode_base64_bounded, decode_input_audio,
    downscale_rgb, media_projection_summary, parse_data_url, parse_multipart_media, sniff_media,
};
pub use native::NativeRuntimeConfig;
pub use ratelimit::RateLimiter;
pub use service::{ChatEventSse, ChatEventStream, InferenceService, OllamaEventStream};
pub use webui::WEBUI_HTML;
