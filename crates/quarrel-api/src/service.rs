//! Reference inference service backing the OpenAI-compatible handlers.
//!
//! Generation goes through [`ReferenceBackend`], a deterministic fixture from `quarrel-engine`.
//! It is intentionally **not** a Go-parity model: responses are stable and finite but carry no
//! semantic meaning. Model ids, however, are real: they come from `quarrel-core`'s GGUF resolver.

use std::{
    collections::{BTreeMap, VecDeque},
    convert::Infallible,
    path::{Path, PathBuf},
    pin::Pin,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use axum::{
    body::Bytes,
    response::sse::{Event, Sse},
};
use futures::Stream;
use quarrel_core::{
    CoreError, GenerateRequest, ModelId, RequestId, SamplingParams, Token, chat_template,
    resolver::ModelResolver,
};
use quarrel_engine::{
    EngineError,
    backend::{Backend, ReferenceBackend, generate},
    grammar::{Grammar, TokenAlphabet, generate_with_grammar},
};
use tokio::{sync::mpsc, task::JoinHandle, time::Instant};

use crate::{
    dto::{
        ChatChoice, ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatDelta,
        ChatMessage, ChatStreamChoice, CompletionChoice, CompletionRequest, CompletionResponse,
        ContentPart, EmbeddingList, EmbeddingObject, EmbeddingPayload, EmbeddingRequest,
        EmbeddingUsage, EncodingFormat, FunctionDefinition, Model, ModelList, OllamaChatMessage,
        OllamaChatRequest, OllamaChatResponse, OllamaCopyRequest, OllamaDeleteRequest,
        OllamaEmbedRequest, OllamaEmbedResponse, OllamaGenerateRequest, OllamaGenerateResponse,
        OllamaModelDetails, OllamaOptions, OllamaPsModel, OllamaPsResponse, OllamaPullRequest,
        OllamaPullStatus, OllamaShowRequest, OllamaShowResponse, OllamaTagModel,
        OllamaTagsResponse, OllamaVersionResponse, RerankRequest, RerankResponse, RerankResult,
        StringOrList, ToolCall, ToolCallDelta, ToolCallFunction, ToolCallFunctionDelta, ToolChoice,
        ToolChoiceMode, Usage, ollama::format_timestamp,
    },
    embeddings::{DEFAULT_RETRIEVAL_DIM, LEGACY_REFERENCE_DIM, TextEmbedder},
    error::ApiError,
    multimodal::{
        AudioEncoder, MAX_MEDIA_BYTES, MediaKind, VisionTower, VisionTowerConfig,
        decode_base64_bounded, decode_input_audio, media_projection_summary, parse_data_url,
        sniff_media,
    },
    native::{NativeInput, NativeRuntimeConfig, NativeRuntimePool, NativeStreamItem},
    tokenizer,
};

/// Default delay between two SSE chunks.
pub const DEFAULT_CHUNK_DELAY: Duration = Duration::from_millis(20);
/// Default interval between SSE heartbeat comments.
pub const DEFAULT_HEARTBEAT: Duration = Duration::from_secs(15);
/// SSE channel capacity; the bounded channel applies backpressure to the producer.
const EVENT_CHANNEL_CAPACITY: usize = 32;
/// Prefix of chat request identifiers.
const CHAT_ID_PREFIX: &str = "chatcmpl";
/// Prefix of legacy completion request identifiers.
const COMPLETION_ID_PREFIX: &str = "cmpl";

/// Boxed SSE event stream used by both chat and completion streaming handlers.
pub type ChatEventStream = Pin<Box<dyn Stream<Item = Result<Event, Infallible>> + Send>>;
/// SSE response carrying `chat.completion.chunk` events.
pub type ChatEventSse = Sse<ChatEventStream>;
/// Newline-delimited JSON byte stream used by the Ollama compatibility shims.
pub type OllamaEventStream = Pin<Box<dyn Stream<Item = Result<Bytes, Infallible>> + Send>>;

/// Service that resolves models and runs native GGUF inference (with automatic fallback to
/// deterministic reference inference for contract-test stub files).
#[derive(Debug, Clone)]
pub struct InferenceService {
    models_dir: PathBuf,
    backend: ReferenceBackend,
    native: NativeRuntimePool,
    created_at: u64,
    heartbeat: Duration,
    chunk_delay: Duration,
}

impl InferenceService {
    /// Creates a service over a GGUF models directory using wall-clock timestamps.
    #[must_use]
    pub fn new(models_dir: impl Into<PathBuf>) -> Self {
        let created_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_secs());
        Self {
            models_dir: models_dir.into(),
            backend: ReferenceBackend::new(),
            native: NativeRuntimePool::new(NativeRuntimeConfig::default()),
            created_at,
            heartbeat: DEFAULT_HEARTBEAT,
            chunk_delay: DEFAULT_CHUNK_DELAY,
        }
    }

    /// Configures native GGUF runtime execution (CUDA offload and `-ngl` layer count).
    #[must_use]
    pub fn with_native_config(mut self, config: NativeRuntimeConfig) -> Self {
        self.native = NativeRuntimePool::new(config);
        self
    }

    /// Configures an optional draft GGUF model path for speculative decoding.
    #[must_use]
    pub fn with_draft_model(mut self, draft_path: PathBuf) -> Self {
        self.native = self.native.with_draft_model(draft_path);
        self
    }

    /// Attempts token-ID generation on a real GGUF model via the shared native runtime pool.
    ///
    /// Used by the Arrow Flight gRPC server mounted inside `quarrel-server` so Flight requests
    /// share the same warm CPU/CUDA model workers as HTTP requests. Returns `Ok(None)` when the
    /// requested model is not found in `models_dir` or is a contract-test stub GGUF so the caller
    /// can fall back cleanly to `ReferenceBackend`.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError::BadRequest`] when `token_ids` is empty or contains negative ids, or
    /// [`ApiError::Engine`] when native runtime execution fails.
    pub fn generate_native_tokens(
        &self,
        model: &str,
        token_ids: &[i32],
        params: &SamplingParams,
        seed: u64,
        max_tokens: usize,
    ) -> Result<Option<Vec<Token>>, ApiError> {
        if token_ids.is_empty() {
            return Err(ApiError::BadRequest(
                "prompt token_ids must not be empty".to_owned(),
            ));
        }
        let Ok(path) = self.resolve_model_path(model) else {
            return Ok(None);
        };
        let prompt_u32: Vec<u32> = token_ids
            .iter()
            .map(|&id| {
                u32::try_from(id).map_err(|_| {
                    ApiError::BadRequest(format!("token id must be non-negative, got {id}"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut options = native_options(params, Some(seed));
        options.max_new_tokens = options.max_new_tokens.min(max_tokens.max(1));
        let Some(output) = self.native.generate(
            &path,
            NativeInput::TokenIds(prompt_u32),
            options,
            Vec::new(),
        )?
        else {
            return Ok(None);
        };
        let tokens = output
            .token_ids
            .into_iter()
            .map(|id| Token::new(id as i32, 0.0))
            .collect();
        Ok(Some(tokens))
    }

    /// Attempts an embedding via the native GGUF runtime's hidden states.
    ///
    /// Returns `Ok(None)` when the model is not found or is a contract-test stub,
    /// so the caller can fall back to [`TextEmbedder`].
    ///
    /// # Errors
    ///
    /// Returns [`ApiError::BadRequest`] for empty input, or [`ApiError::Engine`]
    /// when native execution fails.
    pub fn native_embed_tokens(
        &self,
        model: &str,
        token_ids: &[i32],
        dim: usize,
    ) -> Result<Option<Vec<f32>>, ApiError> {
        if token_ids.is_empty() {
            return Err(ApiError::BadRequest(
                "prompt token_ids must not be empty".to_owned(),
            ));
        }
        let Ok(path) = self.resolve_model_path(model) else {
            return Ok(None);
        };
        // Open the model directly and pool hidden states over the token sequence.
        let model = match quarrel_runtime::Model::open(&path) {
            Ok(m) => m,
            Err(_) => return Ok(None),
        };
        let tokenizer = match quarrel_runtime::Tokenizer::from_header(model.header()) {
            Ok(t) => t,
            Err(_) => return Ok(None),
        };
        let _ = tokenizer;
        let mut session = quarrel_runtime::InferenceSession::new(&model);
        let mut pooled = vec![0.0_f64; model.config().hidden_size];
        for (pos, &tok) in token_ids.iter().enumerate() {
            let h = match session.hidden_state(tok as u32, pos) {
                Ok(v) => v,
                Err(_) => return Ok(None),
            };
            for (slot, &v) in pooled.iter_mut().zip(h.iter()) {
                *slot += f64::from(v);
            }
        }
        let inv = 1.0 / (token_ids.len() as f64);
        for slot in &mut pooled {
            *slot *= inv;
        }
        // L2 normalise.
        let norm = pooled.iter().map(|v| v * v).sum::<f64>().sqrt();
        let hidden: Vec<f32> = if !norm.is_finite() || norm <= 0.0 {
            vec![0.0_f32; pooled.len()]
        } else {
            pooled.iter().map(|v| (*v / norm) as f32).collect()
        };
        if hidden.len() < dim {
            return Ok(Some(TextEmbedder::embed_tokens(token_ids, dim)?));
        }
        let slice: Vec<f32> = hidden[..dim].to_vec();
        Ok(Some(
            TextEmbedder::truncate_and_normalise(&slice, dim).unwrap_or(slice),
        ))
    }

    /// Overrides the timestamp written to responses; useful for reproducible contract fixtures.
    #[must_use]
    pub const fn with_created_at(mut self, created_at: u64) -> Self {
        self.created_at = created_at;
        self
    }

    /// Overrides the SSE pacing. Short intervals make streaming behaviour testable.
    #[must_use]
    pub const fn with_timing(mut self, heartbeat: Duration, chunk_delay: Duration) -> Self {
        self.heartbeat = heartbeat;
        self.chunk_delay = chunk_delay;
        self
    }

    /// Directory searched for GGUF models.
    #[must_use]
    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    /// Discovers models with `quarrel_core::resolver` and returns the OpenAI model list.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError::Unavailable`] when an existing models directory cannot be read.
    pub fn models(&self) -> Result<ModelList, ApiError> {
        let data = self
            .discover()?
            .into_iter()
            .map(|id| Model::new(id.as_str()))
            .collect();
        Ok(ModelList::new(data))
    }

    /// Validates a model id against the models directory.
    ///
    /// Unknown names produce [`ApiError::InvalidModel`] (HTTP 400) rather than a panic. Substring
    /// matching is deliberately *not* used here: OpenAI clients expect exact model ids.
    ///
    /// # Errors
    ///
    /// Returns an error when the id is empty, cannot be discovered, or the directory is unreadable.
    pub fn validate_model(&self, model: &str) -> Result<ModelId, ApiError> {
        let id = ModelId::new(model).map_err(|_| ApiError::InvalidModel(model.to_owned()))?;
        if self
            .discover()?
            .iter()
            .any(|candidate| candidate.as_str() == id.as_str())
        {
            Ok(id)
        } else {
            Err(ApiError::InvalidModel(model.to_owned()))
        }
    }

    /// Generates one non-streaming chat completion.
    ///
    /// # Errors
    ///
    /// Returns a typed error for an empty conversation, an unknown model, invalid sampling fields
    /// or an engine failure.
    pub fn chat(
        &self,
        request: &ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, ApiError> {
        if request.messages.is_empty() {
            return Err(ApiError::BadRequest(
                "messages must not be empty".to_owned(),
            ));
        }
        let model = self.validate_model(&request.model)?;
        let mmproj = if request.messages.iter().any(ChatMessage::has_media) {
            self.resolve_model_path(model.as_str())
                .ok()
                .as_deref()
                .and_then(discover_mmproj_path)
                .and_then(|p| quarrel_runtime::MmprojProjector::open(&p).ok())
        } else {
            None
        };
        let messages = prepare_chat_messages_with_mmproj(&request.messages, mmproj.as_ref())?;
        let prompt = chat_template::fallback(&messages);
        if let Some(plan) = plan_tool_call(request, &prompt)? {
            return self.tool_call_response(request, &model, &prompt, &plan);
        }
        let params = sampling_params(
            request.temperature,
            request.top_p,
            request.top_k,
            request.repetition_penalty,
            request.max_tokens,
            request.stop.as_ref(),
        )?;
        let id = self.request_id(
            CHAT_ID_PREFIX,
            model.as_str(),
            &prompt,
            &request.temperature,
            &request.seed,
        );
        if let Ok(path) = self.resolve_model_path(model.as_str()) {
            let runtime_messages: Vec<quarrel_runtime::ChatMessage> = messages
                .iter()
                .map(|m| quarrel_runtime::ChatMessage::new(&m.role, &m.content))
                .collect();
            let stops = request
                .stop
                .as_ref()
                .map(|s| s.as_slice().to_vec())
                .unwrap_or_default();
            if let Some(output) = self.native.generate(
                &path,
                NativeInput::Chat(runtime_messages),
                native_options(&params, request.seed),
                stops,
            )? {
                return Ok(ChatCompletionResponse::new(
                    id,
                    self.created_at,
                    model.as_str().to_owned(),
                    vec![ChatChoice {
                        index: 0,
                        message: ChatMessage::new("assistant", output.text),
                        finish_reason: Some(output.finish_reason.to_owned()),
                        tool_calls: None,
                    }],
                    Usage::new(output.prompt_tokens, output.completion_tokens),
                ));
            }
        }
        let tokens = self.generate(&model, &prompt, request)?;

        let text = apply_stops(
            &tokenizer::decode(&token_ids_of(&tokens)),
            request.stop.as_ref(),
        );
        if text.stopped {
            metrics::counter!(
                "quarrel_sampling_rejections_total",
                "model" => model.as_str().to_owned(),
                "reason" => "stop_sequence"
            )
            .increment(1);
        }
        let finish_reason = finish_reason(tokens.len(), request.max_tokens, text.stopped);
        let usage = Usage::new(encode_prompt(&prompt)?.len() as u32, tokens.len() as u32);

        Ok(ChatCompletionResponse::new(
            id,
            self.created_at,
            model.as_str().to_owned(),
            vec![ChatChoice {
                index: 0,
                message: ChatMessage::new("assistant", text.value),
                finish_reason: Some(finish_reason.to_owned()),
                tool_calls: None,
            }],
            usage,
        ))
    }

    /// Generates a legacy text completion, one choice per prompt string.
    ///
    /// # Errors
    ///
    /// Returns a typed error for an empty prompt list, an unknown model, invalid sampling fields or
    /// an engine failure.
    pub fn completion(&self, request: &CompletionRequest) -> Result<CompletionResponse, ApiError> {
        let prompts = request.prompt.as_slice();
        if prompts.is_empty() {
            return Err(ApiError::BadRequest("prompt must not be empty".to_owned()));
        }
        let model = self.validate_model(&request.model)?;
        let params = sampling_params(
            request.temperature,
            request.top_p,
            request.top_k,
            request.repetition_penalty,
            request.max_tokens,
            None,
        )?;
        let seed = request.seed.unwrap_or(0);
        let model_path = self.resolve_model_path(model.as_str()).ok();
        let mut choices = Vec::with_capacity(prompts.len());
        let mut prompt_tokens = 0_u32;
        let mut completion_tokens = 0_u32;

        if prompts.len() > 1
            && let Some(path) = model_path.as_deref()
        {
            let batch_inputs: Vec<_> = prompts
                .iter()
                .enumerate()
                .map(|(index, prompt)| {
                    (
                        NativeInput::RawPrompt(prompt.clone()),
                        native_options(&params, Some(seed.wrapping_add(index as u64))),
                    )
                })
                .collect();
            let sched_cfg = quarrel_engine::scheduler::SchedulerConfig::new(
                prompts.len().max(8),
                prompts.len().clamp(1, 8),
                16,
                256,
            );
            if let Some(outputs) = self.native.generate_batch(path, batch_inputs, sched_cfg)? {
                for (index, output) in outputs.into_iter().enumerate() {
                    prompt_tokens += output.prompt_tokens;
                    completion_tokens += output.completion_tokens;
                    choices.push(CompletionChoice {
                        index: index as u32,
                        text: output.text,
                        finish_reason: Some(output.finish_reason.to_owned()),
                    });
                }
                return Ok(CompletionResponse::new(
                    self.request_id(
                        COMPLETION_ID_PREFIX,
                        model.as_str(),
                        prompts.first().map(String::as_str).unwrap_or_default(),
                        &request.temperature,
                        &request.seed,
                    ),
                    self.created_at,
                    model.as_str().to_owned(),
                    choices,
                    Usage::new(prompt_tokens, completion_tokens),
                ));
            }
        }

        for (index, prompt) in prompts.iter().enumerate() {
            if let Some(path) = model_path.as_deref() {
                let opts = native_options(&params, Some(seed.wrapping_add(index as u64)));
                let native_out = if let Some(draft_path) = self.native.draft_model() {
                    self.native.generate_speculative(
                        path,
                        draft_path,
                        NativeInput::RawPrompt(prompt.clone()),
                        opts,
                        4,
                    )?
                } else {
                    self.native.generate(
                        path,
                        NativeInput::RawPrompt(prompt.clone()),
                        opts,
                        Vec::new(),
                    )?
                };
                if let Some(output) = native_out {
                    prompt_tokens += output.prompt_tokens;
                    completion_tokens += output.completion_tokens;
                    choices.push(CompletionChoice {
                        index: index as u32,
                        text: output.text,
                        finish_reason: Some(output.finish_reason.to_owned()),
                    });
                    continue;
                }
            }
            let ids = encode_prompt(prompt)?;
            prompt_tokens += ids.len() as u32;
            let tokens = self.generate_tokens(&model, &ids, &params, seed + index as u64, false)?;
            completion_tokens += tokens.len() as u32;
            choices.push(CompletionChoice {
                index: index as u32,
                text: tokenizer::decode(&token_ids_of(&tokens)),
                finish_reason: Some(
                    finish_reason(tokens.len(), request.max_tokens, false).to_owned(),
                ),
            });
        }
        let id = self.request_id(
            COMPLETION_ID_PREFIX,
            model.as_str(),
            &prompts.join("\n"),
            &request.temperature,
            &request.seed,
        );

        Ok(CompletionResponse::new(
            id,
            self.created_at,
            model.as_str().to_owned(),
            choices,
            Usage::new(prompt_tokens, completion_tokens),
        ))
    }

    /// Computes deterministic embeddings from `ReferenceBackend` logits.
    ///
    /// Each input is tokenized, passed through the backend once, and L2-normalised. The resulting
    /// vector has 32 components (the reference vocabulary size) and is returned either as floats or
    /// as base64-encoded little-endian `f32` bytes.
    ///
    /// # Errors
    ///
    /// Returns a typed error for an empty input list, an unknown model or an engine failure.
    pub fn embedding(&self, request: &EmbeddingRequest) -> Result<EmbeddingList, ApiError> {
        let inputs = request.input.as_slice();
        if inputs.is_empty() {
            return Err(ApiError::BadRequest("input must not be empty".to_owned()));
        }
        let model = self.validate_model(&request.model)?;
        let requested_dim = match request.dimensions {
            Some(dim) => Some(TextEmbedder::validate_dim(dim as usize)?),
            None => None,
        };
        let mut data = Vec::with_capacity(inputs.len());
        let mut prompt_tokens = 0_u32;

        for (index, input) in inputs.iter().enumerate() {
            let ids = encode_prompt(input)?;
            prompt_tokens += ids.len() as u32;
            let values = match requested_dim {
                None | Some(LEGACY_REFERENCE_DIM) => {
                    let logits = self
                        .backend
                        .forward(&ids)
                        .map_err(|error| map_engine_error(&error))?;
                    normalise(logits)
                }
                Some(dim) => {
                    if let Ok(Some(v)) = self.native_embed_tokens(&request.model, &ids, dim) {
                        v
                    } else {
                        TextEmbedder::embed_tokens(&ids, dim)?
                    }
                }
            };
            let payload = match request.encoding_format.unwrap_or(EncodingFormat::Float) {
                EncodingFormat::Float => EmbeddingPayload::Float(values),
                EncodingFormat::Base64 => EmbeddingPayload::Base64(encode_f32_base64(&values)),
            };
            data.push(EmbeddingObject::new(index as u32, payload));
        }

        Ok(EmbeddingList::new(
            data,
            model.as_str().to_owned(),
            EmbeddingUsage::new(prompt_tokens),
        ))
    }

    /// Ranks documents against a query using pooled embedding cosine similarity.
    ///
    /// # Errors
    ///
    /// Returns a typed error for an empty document list or an unknown model.
    pub fn rerank(&self, request: &RerankRequest) -> Result<RerankResponse, ApiError> {
        let model = self.validate_model(&request.model)?;
        if request.documents.is_empty() {
            return Err(ApiError::BadRequest(
                "documents must not be empty".to_owned(),
            ));
        }
        let query_ids = encode_prompt(&request.query)?;
        let query_emb = TextEmbedder::embed_tokens(&query_ids, DEFAULT_RETRIEVAL_DIM)?;
        let mut store = quarrel_engine::vector::VectorStore::new(
            DEFAULT_RETRIEVAL_DIM,
            quarrel_engine::vector::DistanceMetric::Cosine,
        )
        .map_err(|error| ApiError::Engine(error.to_string()))?;
        for (idx, doc) in request.documents.iter().enumerate() {
            let ids = encode_prompt(doc).unwrap_or_default();
            let emb = TextEmbedder::embed_tokens(&ids, DEFAULT_RETRIEVAL_DIM)
                .unwrap_or_else(|_| vec![0.0; DEFAULT_RETRIEVAL_DIM]);
            store
                .insert(idx as u64, emb)
                .map_err(|error| ApiError::Engine(error.to_string()))?;
        }
        let top_n = request.top_n.unwrap_or(request.documents.len() as u32) as usize;
        let hits = if request.documents.len() >= 64 {
            let n_lists = (request.documents.len() / 8).clamp(4, 64);
            store
                .build_ivf(n_lists)
                .map_err(|error| ApiError::Engine(error.to_string()))?;
            store
                .search_ivf(&query_emb, top_n, (n_lists / 2).max(2))
                .map_err(|error| ApiError::Engine(error.to_string()))?
        } else {
            store
                .search(&query_emb, top_n)
                .map_err(|error| ApiError::Engine(error.to_string()))?
        };
        let results = hits
            .into_iter()
            .map(|hit| RerankResult {
                index: hit.id as u32,
                relevance_score: hit.score,
            })
            .collect();
        Ok(RerankResponse {
            model: model.as_str().to_owned(),
            results,
        })
    }

    /// Prepares a streamed chat response.
    ///
    /// For real GGUF models supported by `quarrel-runtime`, tokens stream immediately as they are
    /// decoded (zero artificial chunk pacing) so clients observe true time-to-first-token. For
    /// contract-test stub fixtures, chunks are precomputed and paced via `ReferenceBackend`.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::chat`].
    pub fn chat_stream(&self, request: &ChatCompletionRequest) -> Result<ChatEventSse, ApiError> {
        if let Some(sse) = self.try_native_chat_stream(request)? {
            return Ok(sse);
        }
        let events = self.chat_events(request)?;
        let (receiver, _producer) = spawn_events(events, self.chunk_delay, self.heartbeat);
        Ok(sse_from_receiver(receiver, request.model.clone()))
    }

    /// Returns the payloads of the SSE stream as strings, with `[DONE]` as the final entry.
    ///
    /// This is the contract-level view of [`Self::chat_stream`] and is used by replay tests to
    /// verify chunk sequence without consuming a live HTTP body.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::chat_stream`].
    pub fn chat_stream_events(
        &self,
        request: &ChatCompletionRequest,
    ) -> Result<Vec<String>, ApiError> {
        Ok(self
            .chat_events(request)?
            .into_iter()
            .map(|event| match event {
                StreamEvent::Data(data) => data,
                StreamEvent::Done => "[DONE]".to_owned(),
                StreamEvent::Heartbeat => ": heartbeat".to_owned(),
            })
            .collect())
    }

    /// Generates a non-streaming Ollama-shaped `/api/generate` response.
    ///
    /// The prompt (and optional system instruction) are rendered through the same chat template as
    /// OpenAI requests, then generated by the same `ReferenceBackend`.
    ///
    /// # Errors
    ///
    /// Returns the same typed errors as [`Self::chat`], including `InvalidModel` for unknown ids.
    pub fn ollama_generate(
        &self,
        request: &OllamaGenerateRequest,
    ) -> Result<OllamaGenerateResponse, ApiError> {
        let response = self.chat(&generate_chat_request(request))?;
        ollama_generate_response(&response)
    }

    /// Generates a non-streaming Ollama-shaped `/api/chat` response.
    ///
    /// # Errors
    ///
    /// Returns the same typed errors as [`Self::chat`], including `BadRequest` for an empty
    /// conversation and `InvalidModel` for unknown ids.
    pub fn ollama_chat(&self, request: &OllamaChatRequest) -> Result<OllamaChatResponse, ApiError> {
        let response = self.chat(&chat_request_from_ollama(request)?)?;
        ollama_chat_response(&response)
    }

    /// Prepares an Ollama `/api/generate` NDJSON stream.
    ///
    /// Chunk generation and pacing reuse the SSE event producer, but the wire framing is Ollama's
    /// newline-delimited JSON: each line is one response object and the last carries `done: true`.
    ///
    /// # Errors
    ///
    /// Returns the same typed errors as [`Self::chat_stream`]; validation happens before the stream
    /// is returned so unknown models remain ordinary JSON 400s.
    pub fn ollama_generate_stream(
        &self,
        request: &OllamaGenerateRequest,
    ) -> Result<OllamaEventStream, ApiError> {
        let chat_req = generate_chat_request(request);
        if let Some(stream) = self.try_native_ollama_stream(&chat_req, OllamaLineKind::Generate)? {
            return Ok(stream);
        }
        let events = self.chat_events(&chat_req)?;
        Ok(ndjson_stream(
            ollama_lines(events, OllamaLineKind::Generate)?,
            self.chunk_delay,
            self.heartbeat,
            request.model.clone(),
        ))
    }

    /// Prepares an Ollama `/api/chat` NDJSON stream.
    ///
    /// # Errors
    ///
    /// Returns the same typed errors as [`Self::chat_stream`].
    pub fn ollama_chat_stream(
        &self,
        request: &OllamaChatRequest,
    ) -> Result<OllamaEventStream, ApiError> {
        let chat_req = chat_request_from_ollama(request)?;
        if let Some(stream) = self.try_native_ollama_stream(&chat_req, OllamaLineKind::Chat)? {
            return Ok(stream);
        }
        let events = self.chat_events(&chat_req)?;
        Ok(ndjson_stream(
            ollama_lines(events, OllamaLineKind::Chat)?,
            self.chunk_delay,
            self.heartbeat,
            request.model.clone(),
        ))
    }

    /// Lists locally discovered models in Ollama's `GET /api/tags` shape (P10-01).
    ///
    /// # Errors
    ///
    /// Returns [`ApiError::Unavailable`] if the models directory cannot be scanned.
    pub fn ollama_tags(&self) -> Result<OllamaTagsResponse, ApiError> {
        let discovered = self.discover()?;
        let mut models = Vec::with_capacity(discovered.len());
        for id in discovered {
            let name = id.as_str().to_owned();
            let path = self.resolve_model_path(&name).ok();
            let size = path
                .as_deref()
                .and_then(|p| std::fs::metadata(p).ok())
                .map_or(0, |meta| meta.len());
            let details = infer_ollama_details(&name);
            let digest = ollama_digest(&name, size);
            models.push(OllamaTagModel {
                name: name.clone(),
                model: name,
                modified_at: format_timestamp(self.created_at),
                size,
                digest,
                details,
            });
        }
        Ok(OllamaTagsResponse { models })
    }

    /// Inspects one local model in Ollama's `POST /api/show` shape (P10-01).
    ///
    /// # Errors
    ///
    /// Returns [`ApiError::InvalidModel`] when the model is unknown.
    pub fn ollama_show(&self, request: &OllamaShowRequest) -> Result<OllamaShowResponse, ApiError> {
        let model = self.validate_model(&request.model)?;
        let name = model.as_str();
        let path = self.resolve_model_path(name).ok();
        let size = path
            .as_deref()
            .and_then(|p| std::fs::metadata(p).ok())
            .map_or(0, |meta| meta.len());
        let details = infer_ollama_details(name);
        let model_info = serde_json::json!({
            "general.architecture": details.family,
            "general.file_type": details.quantization_level,
            "general.name": name,
            "quarrel.size_bytes": size,
            "quarrel.embedding_dimensions": [128, 384, 768, 1024, 1536, 3072],
        });
        Ok(OllamaShowResponse {
            modelfile: format!("FROM {name}\n"),
            parameters: "temperature 0.0\ntop_p 1.0\n".to_owned(),
            template: "{{ .System }}\n{{ .Prompt }}".to_owned(),
            details,
            model_info,
            modified_at: format_timestamp(self.created_at),
        })
    }

    /// Handles Ollama `POST /api/pull` non-streaming checks (P10-01).
    ///
    /// When the requested model is already present in `models_dir`, completes
    /// immediately with `status: "success"`. Unknown remote models return a
    /// typed error rather than performing unsolicited network downloads.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError::BadRequest`] for an empty name or
    /// [`ApiError::InvalidModel`] when the requested model is not locally cached.
    pub fn ollama_pull(&self, request: &OllamaPullRequest) -> Result<OllamaPullStatus, ApiError> {
        let name = request.name.trim();
        if name.is_empty() {
            return Err(ApiError::BadRequest(
                "model name must not be empty".to_owned(),
            ));
        }
        let model = self.validate_model(name)?;
        let size = self
            .resolve_model_path(model.as_str())
            .ok()
            .and_then(|p| std::fs::metadata(p).ok())
            .map_or(0, |meta| meta.len());
        Ok(OllamaPullStatus {
            status: "success".to_owned(),
            digest: Some(ollama_digest(model.as_str(), size)),
            total: Some(size),
            completed: Some(size),
        })
    }

    /// Streams Ollama `POST /api/pull` NDJSON progress updates (P10-01).
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`Self::ollama_pull`].
    pub fn ollama_pull_stream(
        &self,
        request: &OllamaPullRequest,
    ) -> Result<OllamaEventStream, ApiError> {
        let final_status = self.ollama_pull(request)?;
        let stages = [
            OllamaPullStatus {
                status: "pulling manifest".to_owned(),
                digest: None,
                total: None,
                completed: None,
            },
            OllamaPullStatus {
                status: "verifying sha256 digest".to_owned(),
                digest: final_status.digest.clone(),
                total: final_status.total,
                completed: final_status.completed,
            },
            OllamaPullStatus {
                status: "writing manifest".to_owned(),
                digest: None,
                total: None,
                completed: None,
            },
            final_status,
        ];
        let mut lines = Vec::with_capacity(stages.len() + 1);
        for stage in &stages {
            let encoded = serde_json::to_string(stage)
                .map_err(|error| ApiError::Engine(error.to_string()))?;
            lines.push(StreamEvent::Data(encoded));
        }
        lines.push(StreamEvent::Done);
        Ok(ndjson_stream(
            lines,
            self.chunk_delay,
            self.heartbeat,
            request.name.clone(),
        ))
    }

    /// Lists loaded/ready models in Ollama's `GET /api/ps` shape (P10-01).
    ///
    /// # Errors
    ///
    /// Returns [`ApiError::Unavailable`] if the models directory cannot be scanned.
    pub fn ollama_ps(&self) -> Result<OllamaPsResponse, ApiError> {
        let tags = self.ollama_tags()?;
        let expires_at = format_timestamp(self.created_at.saturating_add(300));
        let models = tags
            .models
            .into_iter()
            .map(|entry| {
                let size_vram = self
                    .resolve_model_path(&entry.name)
                    .ok()
                    .map_or(0, |path| self.native.loaded_vram_bytes(&path));
                OllamaPsModel {
                    name: entry.name,
                    model: entry.model,
                    size: entry.size,
                    digest: entry.digest,
                    details: entry.details,
                    expires_at: expires_at.clone(),
                    size_vram,
                }
            })
            .collect();
        Ok(OllamaPsResponse { models })
    }

    /// Returns the server version in Ollama's `GET /api/version` shape (P10-01).
    #[must_use]
    pub fn ollama_version(&self) -> OllamaVersionResponse {
        OllamaVersionResponse {
            version: env!("CARGO_PKG_VERSION").to_owned(),
        }
    }

    /// Computes multi-width pooled embeddings in Ollama's `POST /api/embed` shape
    /// (P10-01 / P11-02 / P11-03).
    ///
    /// Defaults to [`DEFAULT_RETRIEVAL_DIM`] (`384`) when `dimensions` is omitted.
    ///
    /// # Errors
    ///
    /// Returns a typed error for empty inputs, unknown models, or out-of-range
    /// dimensions.
    pub fn ollama_embed(
        &self,
        request: &OllamaEmbedRequest,
    ) -> Result<OllamaEmbedResponse, ApiError> {
        let inputs = request.input.as_slice();
        if inputs.is_empty() {
            return Err(ApiError::BadRequest("input must not be empty".to_owned()));
        }
        let model = self.validate_model(&request.model)?;
        let dim = TextEmbedder::validate_dim(
            request
                .dimensions
                .map_or(DEFAULT_RETRIEVAL_DIM, |d| d as usize),
        )?;
        let mut embeddings = Vec::with_capacity(inputs.len());
        let mut prompt_eval_count = 0_u32;
        for input in inputs {
            let ids = encode_prompt(input)?;
            prompt_eval_count += ids.len() as u32;
            embeddings.push(TextEmbedder::embed_tokens(&ids, dim)?);
        }
        Ok(OllamaEmbedResponse {
            model: model.as_str().to_owned(),
            embeddings,
            prompt_eval_count,
        })
    }

    /// Copies a model file to a new alias inside `models_dir` (`POST /api/copy`, P10-01).
    ///
    /// # Errors
    ///
    /// Rejects unknown source models, path traversal attempts, or I/O failures.
    pub fn ollama_copy(&self, request: &OllamaCopyRequest) -> Result<(), ApiError> {
        let source_id = self.validate_model(&request.source)?;
        let dest_stem = sanitize_model_stem(&request.destination)?;
        let source_path = self.resolve_model_path(source_id.as_str())?;
        let dest_path = self.models_dir.join(format!("{dest_stem}.gguf"));
        std::fs::copy(&source_path, &dest_path)
            .map_err(|error| ApiError::Unavailable(format!("failed to copy model: {error}")))?;
        Ok(())
    }

    /// Deletes a model file strictly inside `models_dir` (`DELETE /api/delete`, P10-01).
    ///
    /// # Errors
    ///
    /// Rejects unknown models, path traversal attempts, or files outside `models_dir`.
    pub fn ollama_delete(&self, request: &OllamaDeleteRequest) -> Result<(), ApiError> {
        let stem = sanitize_model_stem(&request.model)?;
        let model_id = self.validate_model(&stem)?;
        let path = self.resolve_model_path(model_id.as_str())?;
        let canonical_root = std::fs::canonicalize(&self.models_dir).map_err(|error| {
            ApiError::Unavailable(format!("cannot canonicalize models_dir: {error}"))
        })?;
        let canonical_target = std::fs::canonicalize(&path).map_err(|error| {
            ApiError::Unavailable(format!("cannot canonicalize model path: {error}"))
        })?;
        if !canonical_target.starts_with(&canonical_root) {
            return Err(ApiError::BadRequest(
                "model path escapes configured models_dir".to_owned(),
            ));
        }
        std::fs::remove_file(&canonical_target)
            .map_err(|error| ApiError::Unavailable(format!("failed to delete model: {error}")))?;
        self.native.evict(&canonical_target);
        Ok(())
    }

    fn try_native_chat_stream(
        &self,
        request: &ChatCompletionRequest,
    ) -> Result<Option<ChatEventSse>, ApiError> {
        if request.messages.is_empty() {
            return Err(ApiError::BadRequest(
                "messages must not be empty".to_owned(),
            ));
        }
        let model = self.validate_model(&request.model)?;
        let mmproj = if request.messages.iter().any(ChatMessage::has_media) {
            self.resolve_model_path(model.as_str())
                .ok()
                .as_deref()
                .and_then(discover_mmproj_path)
                .and_then(|p| quarrel_runtime::MmprojProjector::open(&p).ok())
        } else {
            None
        };
        let messages = prepare_chat_messages_with_mmproj(&request.messages, mmproj.as_ref())?;
        let prompt = chat_template::fallback(&messages);
        if plan_tool_call(request, &prompt)?.is_some() {
            return Ok(None);
        }
        let params = sampling_params(
            request.temperature,
            request.top_p,
            request.top_k,
            request.repetition_penalty,
            request.max_tokens,
            request.stop.as_ref(),
        )?;
        let Ok(path) = self.resolve_model_path(model.as_str()) else {
            return Ok(None);
        };
        let runtime_messages: Vec<quarrel_runtime::ChatMessage> = messages
            .iter()
            .map(|m| quarrel_runtime::ChatMessage::new(&m.role, &m.content))
            .collect();
        let stops = request
            .stop
            .as_ref()
            .map(|s| s.as_slice().to_vec())
            .unwrap_or_default();
        let Some(mut native_rx) = self.native.generate_stream(
            &path,
            NativeInput::Chat(runtime_messages),
            native_options(&params, request.seed),
            stops,
        )?
        else {
            return Ok(None);
        };

        let id = self.request_id(
            CHAT_ID_PREFIX,
            model.as_str(),
            &prompt,
            &request.temperature,
            &request.seed,
        );
        let model_name = model.as_str().to_owned();
        let created_at = self.created_at;
        let heartbeat = self.heartbeat;
        let (tx, rx) = mpsc::channel(EVENT_CHANNEL_CAPACITY);

        tokio::spawn(async move {
            let role_chunk = chunk_event(&ChatCompletionChunk::new(
                id.clone(),
                created_at,
                model_name.clone(),
                vec![ChatStreamChoice {
                    index: 0,
                    delta: ChatDelta {
                        role: Some("assistant".to_owned()),
                        content: None,
                        tool_calls: None,
                    },
                    finish_reason: None,
                }],
            ));
            if tx.send(role_chunk).await.is_err() {
                return;
            }
            let mut timer = tokio::time::interval(heartbeat);
            timer.tick().await;
            loop {
                tokio::select! {
                    _ = tx.closed() => break,
                    _ = timer.tick() => {
                        if tx.send(StreamEvent::Heartbeat).await.is_err() {
                            break;
                        }
                    }
                    item = native_rx.recv() => {
                        match item {
                            Some(NativeStreamItem::Delta(piece)) => {
                                let event = chunk_event(&ChatCompletionChunk::new(
                                    id.clone(),
                                    created_at,
                                    model_name.clone(),
                                    vec![ChatStreamChoice {
                                        index: 0,
                                        delta: ChatDelta::content(piece),
                                        finish_reason: None,
                                    }],
                                ));
                                if tx.send(event).await.is_err() {
                                    break;
                                }
                            }
                            Some(NativeStreamItem::Done { finish_reason, .. }) => {
                                let final_event = chunk_event(&ChatCompletionChunk::new(
                                    id.clone(),
                                    created_at,
                                    model_name.clone(),
                                    vec![ChatStreamChoice {
                                        index: 0,
                                        delta: ChatDelta::default(),
                                        finish_reason: Some(finish_reason.to_owned()),
                                    }],
                                ));
                                let _ = tx.send(final_event).await;
                                let _ = tx.send(StreamEvent::Done).await;
                                break;
                            }
                            Some(NativeStreamItem::Error(message)) => {
                                tracing::warn!(%message, "native chat stream aborted");
                                let _ = tx.send(StreamEvent::Done).await;
                                break;
                            }
                            None => {
                                let _ = tx.send(StreamEvent::Done).await;
                                break;
                            }
                        }
                    }
                }
            }
        });

        let stream = sse_from_receiver(rx, model.as_str().to_owned());
        Ok(Some(stream))
    }

    fn try_native_ollama_stream(
        &self,
        request: &ChatCompletionRequest,
        kind: OllamaLineKind,
    ) -> Result<Option<OllamaEventStream>, ApiError> {
        if request.messages.is_empty() {
            return Err(ApiError::BadRequest(
                "messages must not be empty".to_owned(),
            ));
        }
        let model = self.validate_model(&request.model)?;
        let mmproj = if request.messages.iter().any(ChatMessage::has_media) {
            self.resolve_model_path(model.as_str())
                .ok()
                .as_deref()
                .and_then(discover_mmproj_path)
                .and_then(|p| quarrel_runtime::MmprojProjector::open(&p).ok())
        } else {
            None
        };
        let messages = prepare_chat_messages_with_mmproj(&request.messages, mmproj.as_ref())?;
        let params = sampling_params(
            request.temperature,
            request.top_p,
            request.top_k,
            request.repetition_penalty,
            request.max_tokens,
            request.stop.as_ref(),
        )?;
        let Ok(path) = self.resolve_model_path(model.as_str()) else {
            return Ok(None);
        };
        let runtime_messages: Vec<quarrel_runtime::ChatMessage> = messages
            .iter()
            .map(|m| quarrel_runtime::ChatMessage::new(&m.role, &m.content))
            .collect();
        let stops = request
            .stop
            .as_ref()
            .map(|s| s.as_slice().to_vec())
            .unwrap_or_default();
        let Some(native_rx) = self.native.generate_stream(
            &path,
            NativeInput::Chat(runtime_messages),
            native_options(&params, request.seed),
            stops,
        )?
        else {
            return Ok(None);
        };

        let model_name = model.as_str().to_owned();
        let stream_guard = ActiveStreamGuard::new(model_name.clone());
        let created_at = format_timestamp(self.created_at);
        let stream = futures::stream::unfold(
            (native_rx, model_name, created_at, kind, false, stream_guard),
            |(mut rx, model_name, created_at, kind, finished, stream_guard)| async move {
                if finished {
                    return None;
                }
                loop {
                    let item = rx.recv().await?;
                    match item {
                        NativeStreamItem::Delta(piece) => {
                            let line = match kind {
                                OllamaLineKind::Generate => {
                                    serde_json::to_string(&OllamaGenerateResponse {
                                        model: model_name.clone(),
                                        created_at: created_at.clone(),
                                        response: piece,
                                        done: false,
                                        done_reason: None,
                                        prompt_eval_count: None,
                                        eval_count: None,
                                    })
                                }
                                OllamaLineKind::Chat => {
                                    serde_json::to_string(&OllamaChatResponse {
                                        model: model_name.clone(),
                                        created_at: created_at.clone(),
                                        message: OllamaChatMessage::new("assistant", piece),
                                        done: false,
                                        done_reason: None,
                                        prompt_eval_count: None,
                                        eval_count: None,
                                    })
                                }
                            };
                            if let Ok(encoded) = line {
                                return Some((
                                    Ok(Bytes::from(format!("{encoded}\n"))),
                                    (rx, model_name, created_at, kind, false, stream_guard),
                                ));
                            }
                        }
                        NativeStreamItem::Done {
                            prompt_tokens,
                            completion_tokens,
                            finish_reason,
                        } => {
                            let line = match kind {
                                OllamaLineKind::Generate => {
                                    serde_json::to_string(&OllamaGenerateResponse {
                                        model: model_name.clone(),
                                        created_at: created_at.clone(),
                                        response: String::new(),
                                        done: true,
                                        done_reason: Some(finish_reason.to_owned()),
                                        prompt_eval_count: Some(prompt_tokens),
                                        eval_count: Some(completion_tokens),
                                    })
                                }
                                OllamaLineKind::Chat => {
                                    serde_json::to_string(&OllamaChatResponse {
                                        model: model_name.clone(),
                                        created_at: created_at.clone(),
                                        message: OllamaChatMessage::new("assistant", String::new()),
                                        done: true,
                                        done_reason: Some(finish_reason.to_owned()),
                                        prompt_eval_count: Some(prompt_tokens),
                                        eval_count: Some(completion_tokens),
                                    })
                                }
                            };
                            if let Ok(encoded) = line {
                                return Some((
                                    Ok(Bytes::from(format!("{encoded}\n"))),
                                    (rx, model_name, created_at, kind, true, stream_guard),
                                ));
                            }
                            return None;
                        }
                        NativeStreamItem::Error(message) => {
                            tracing::warn!(%message, "native Ollama stream aborted");
                            return None;
                        }
                    }
                }
            },
        );
        Ok(Some(Box::pin(stream)))
    }

    fn resolve_model_path(&self, model: &str) -> Result<PathBuf, ApiError> {
        ModelResolver::new(vec![self.models_dir.clone()])
            .resolve(model)
            .map_err(|_| ApiError::InvalidModel(model.to_owned()))
    }

    fn chat_events(&self, request: &ChatCompletionRequest) -> Result<Vec<StreamEvent>, ApiError> {
        if request.messages.is_empty() {
            return Err(ApiError::BadRequest(
                "messages must not be empty".to_owned(),
            ));
        }
        let model = self.validate_model(&request.model)?;
        let mmproj = if request.messages.iter().any(ChatMessage::has_media) {
            self.resolve_model_path(model.as_str())
                .ok()
                .as_deref()
                .and_then(discover_mmproj_path)
                .and_then(|p| quarrel_runtime::MmprojProjector::open(&p).ok())
        } else {
            None
        };
        let messages = prepare_chat_messages_with_mmproj(&request.messages, mmproj.as_ref())?;
        let prompt = chat_template::fallback(&messages);
        if let Some(plan) = plan_tool_call(request, &prompt)? {
            return self.tool_call_events(request, &model, &prompt, &plan);
        }
        let tokens = self.generate(&model, &prompt, request)?;
        let text = apply_stops(
            &tokenizer::decode(&token_ids_of(&tokens)),
            request.stop.as_ref(),
        );
        if text.stopped {
            metrics::counter!(
                "quarrel_sampling_rejections_total",
                "model" => model.as_str().to_owned(),
                "reason" => "stop_sequence"
            )
            .increment(1);
        }
        let finish_reason = finish_reason(tokens.len(), request.max_tokens, text.stopped);
        let id = self.request_id(
            CHAT_ID_PREFIX,
            model.as_str(),
            &prompt,
            &request.temperature,
            &request.seed,
        );

        let mut events = Vec::with_capacity(tokens.len() + 3);
        events.push(chunk_event(&ChatCompletionChunk::new(
            id.clone(),
            self.created_at,
            model.as_str().to_owned(),
            vec![ChatStreamChoice {
                index: 0,
                delta: ChatDelta {
                    role: Some("assistant".to_owned()),
                    content: None,
                    tool_calls: None,
                },
                finish_reason: None,
            }],
        )));
        for character in text.value.chars() {
            events.push(chunk_event(&ChatCompletionChunk::new(
                id.clone(),
                self.created_at,
                model.as_str().to_owned(),
                vec![ChatStreamChoice {
                    index: 0,
                    delta: ChatDelta::content(character.to_string()),
                    finish_reason: None,
                }],
            )));
        }
        events.push(chunk_event(&ChatCompletionChunk::new(
            id,
            self.created_at,
            model.as_str().to_owned(),
            vec![ChatStreamChoice {
                index: 0,
                delta: ChatDelta::default(),
                finish_reason: Some(finish_reason.to_owned()),
            }],
        )));
        events.push(StreamEvent::Done);
        Ok(events)
    }

    fn tool_call_response(
        &self,
        request: &ChatCompletionRequest,
        model: &ModelId,
        prompt: &str,
        plan: &ToolCallPlan,
    ) -> Result<ChatCompletionResponse, ApiError> {
        let generated = self.generate_tool_call(model, prompt, plan, request.seed.unwrap_or(0))?;
        let id = self.request_id(
            CHAT_ID_PREFIX,
            model.as_str(),
            prompt,
            &request.temperature,
            &request.seed,
        );
        let message = ChatMessage {
            role: "assistant".to_owned(),
            content: String::new(),
            content_parts: None,
            tool_calls: Some(vec![generated.call.clone()]),
            tool_call_id: None,
        };
        Ok(ChatCompletionResponse::new(
            id,
            self.created_at,
            model.as_str().to_owned(),
            vec![ChatChoice {
                index: 0,
                message,
                finish_reason: Some("tool_calls".to_owned()),
                tool_calls: Some(vec![generated.call]),
            }],
            Usage::new(
                encode_prompt(prompt)?.len() as u32,
                generated.completion_tokens,
            ),
        ))
    }

    fn tool_call_events(
        &self,
        request: &ChatCompletionRequest,
        model: &ModelId,
        prompt: &str,
        plan: &ToolCallPlan,
    ) -> Result<Vec<StreamEvent>, ApiError> {
        let generated = self.generate_tool_call(model, prompt, plan, request.seed.unwrap_or(0))?;
        let id = self.request_id(
            CHAT_ID_PREFIX,
            model.as_str(),
            prompt,
            &request.temperature,
            &request.seed,
        );
        let model_name = model.as_str().to_owned();
        let chunk = |delta: ChatDelta, finish_reason: Option<&str>| {
            chunk_event(&ChatCompletionChunk::new(
                id.clone(),
                self.created_at,
                model_name.clone(),
                vec![ChatStreamChoice {
                    index: 0,
                    delta,
                    finish_reason: finish_reason.map(ToOwned::to_owned),
                }],
            ))
        };
        let mut events = vec![chunk(
            ChatDelta {
                role: Some("assistant".to_owned()),
                content: None,
                tool_calls: None,
            },
            None,
        )];
        events.push(chunk(
            ChatDelta::tool_calls(vec![ToolCallDelta {
                index: 0,
                id: Some(generated.call.id.clone()),
                kind: Some(generated.call.kind.clone()),
                function: Some(ToolCallFunctionDelta {
                    name: Some(generated.call.function.name.clone()),
                    arguments: Some(String::new()),
                }),
            }]),
            None,
        ));
        let characters: Vec<char> = generated.call.function.arguments.chars().collect();
        for fragment in characters.chunks(8) {
            events.push(chunk(
                ChatDelta::tool_calls(vec![ToolCallDelta {
                    index: 0,
                    id: None,
                    kind: None,
                    function: Some(ToolCallFunctionDelta {
                        name: None,
                        arguments: Some(fragment.iter().collect()),
                    }),
                }]),
                None,
            ));
        }
        events.push(chunk(ChatDelta::default(), Some("tool_calls")));
        events.push(StreamEvent::Done);
        Ok(events)
    }

    fn generate_tool_call(
        &self,
        model: &ModelId,
        prompt: &str,
        plan: &ToolCallPlan,
        seed: u64,
    ) -> Result<GeneratedToolCall, ApiError> {
        let alphabet = tool_alphabet(plan)?;
        let name_token = json(&plan.function.name)?;
        let key_tokens = plan
            .arguments
            .keys()
            .map(json)
            .collect::<Result<Vec<_>, _>>()?;
        let mut value_tokens = Vec::new();
        for value in plan.arguments.values() {
            let token = json(value)?;
            if !value_tokens.contains(&token) {
                value_tokens.push(token);
            }
        }
        let grammar = Grammar::json_tool_call_with(&name_token, &key_tokens, &value_tokens);
        let mut params = SamplingParams::new();
        params.temperature = 0.0;
        params.top_p = 1.0;
        params.top_k = 0;
        params.repetition_penalty = 1.0;
        params.stop_token_ids.clear();
        params.max_tokens = 64;

        let native_output = if let Ok(path) = self.resolve_model_path(model.as_str()) {
            let options = native_options(&params, Some(seed));
            match self.native.generate_with_grammar(
                &path,
                NativeInput::RawPrompt(prompt.to_owned()),
                grammar.clone(),
                options,
            ) {
                Ok(Some(native_gen)) if native_gen.accepting => Some(native_gen),
                _ => None,
            }
        } else {
            None
        };

        let (text, completion_tokens) = if let Some(native_gen) = native_output {
            (native_gen.text, native_gen.completion_tokens)
        } else {
            let prompt_ids = encode_prompt(prompt)?;
            let output = generate_with_grammar(
                |context| {
                    let mut ids = prompt_ids.clone();
                    ids.extend_from_slice(context);
                    self.backend.forward(&ids)
                },
                &params,
                seed,
                64,
                &alphabet,
                &grammar,
            )
            .map_err(|error| ApiError::Engine(error.to_string()))?;
            if !output.accepting {
                return Err(ApiError::Engine(
                    "tool call grammar did not reach an accepting state".to_owned(),
                ));
            }
            (output.text, output.tokens.len() as u32)
        };
        let value: serde_json::Value =
            serde_json::from_str(&text).map_err(|error| ApiError::Engine(error.to_string()))?;
        let name = value
            .get("name")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| ApiError::Engine("generated tool call has no name".to_owned()))?;
        let arguments = value
            .get("arguments")
            .and_then(serde_json::Value::as_object)
            .ok_or_else(|| ApiError::Engine("generated tool call has no arguments".to_owned()))?;
        let arguments = serde_json::to_string(arguments)
            .map_err(|error| ApiError::Engine(error.to_string()))?;
        let id = format!(
            "call_{}",
            stable_id("tool", &[name, &arguments]).trim_start_matches("tool-")
        );
        Ok(GeneratedToolCall {
            call: ToolCall {
                id,
                kind: "function".to_owned(),
                function: ToolCallFunction {
                    name: name.to_owned(),
                    arguments,
                },
            },
            completion_tokens,
        })
    }

    fn generate(
        &self,
        model: &ModelId,
        prompt: &str,
        request: &ChatCompletionRequest,
    ) -> Result<Vec<Token>, ApiError> {
        let ids = encode_prompt(prompt)?;
        let params = sampling_params(
            request.temperature,
            request.top_p,
            request.top_k,
            request.repetition_penalty,
            request.max_tokens,
            request.stop.as_ref(),
        )?;
        self.generate_tokens(model, &ids, &params, request.seed.unwrap_or(0), true)
    }

    fn generate_tokens(
        &self,
        model: &ModelId,
        ids: &[i32],
        params: &SamplingParams,
        seed: u64,
        stream: bool,
    ) -> Result<Vec<Token>, ApiError> {
        let request_id = RequestId::new("http-reference")
            .map_err(|error| ApiError::BadRequest(error.to_string()))?;
        let engine_request = GenerateRequest::new(
            request_id,
            model.clone(),
            ids.to_vec(),
            params.clone(),
            stream,
        )
        .map_err(|error| match error {
            CoreError::InvalidParams(_) | CoreError::EmptyPrompt => {
                ApiError::BadRequest(error.to_string())
            }
            other => ApiError::Unavailable(other.to_string()),
        })?;
        let limit = engine_request.params.max_tokens as usize;
        let started = std::time::Instant::now();
        let tokens = generate(
            &self.backend,
            &engine_request.token_ids,
            &engine_request.params,
            seed,
            limit,
        )
        .map_err(|error| map_engine_error(&error))?;
        let elapsed = started.elapsed();
        let model_label = model.as_str().to_owned();
        if !ids.is_empty() {
            metrics::counter!(
                "quarrel_inference_tokens_total",
                "model" => model_label.clone(),
                "operation" => "prefill"
            )
            .increment(ids.len() as u64);
        }
        if !tokens.is_empty() {
            metrics::counter!(
                "quarrel_inference_tokens_total",
                "model" => model_label.clone(),
                "operation" => "decode"
            )
            .increment(tokens.len() as u64);
            let secs = elapsed.as_secs_f64().max(1e-6);
            metrics::gauge!("quarrel_decode_tokens_per_second", "model" => model_label.clone())
                .set(tokens.len() as f64 / secs);
        }
        metrics::histogram!(
            "quarrel_inference_duration_seconds",
            "model" => model_label.clone(),
            "operation" => "total"
        )
        .record(elapsed.as_secs_f64());
        metrics::histogram!("quarrel_time_to_first_token_seconds", "model" => model_label)
            .record(elapsed.as_secs_f64());
        Ok(tokens)
    }

    fn request_id(
        &self,
        prefix: &str,
        model: &str,
        prompt: &str,
        temperature: &Option<f32>,
        seed: &Option<u64>,
    ) -> String {
        stable_id(
            prefix,
            &[
                model,
                prompt,
                &format!("{temperature:?}"),
                &format!("{seed:?}"),
            ],
        )
    }

    fn discover(&self) -> Result<Vec<ModelId>, ApiError> {
        ModelResolver::new(vec![self.models_dir.clone()])
            .discover()
            .map_err(|error| match error {
                CoreError::Resolver(message) => ApiError::Unavailable(message),
                other => ApiError::BadRequest(other.to_string()),
            })
    }
}

#[derive(Debug, Clone)]
struct ToolCallPlan {
    function: FunctionDefinition,
    arguments: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone)]
struct GeneratedToolCall {
    call: ToolCall,
    completion_tokens: u32,
}

/// Resolves `tools`/`tool_choice` before any generation so failures are regular 400s.
fn plan_tool_call(
    request: &ChatCompletionRequest,
    prompt: &str,
) -> Result<Option<ToolCallPlan>, ApiError> {
    let invalid = |reason: &str| ApiError::InvalidToolChoice(reason.to_owned());
    let Some(tools) = request.tools.as_ref().filter(|tools| !tools.is_empty()) else {
        if request.tool_choice.is_some() {
            return Err(invalid("tool_choice requires at least one tool"));
        }
        return Ok(None);
    };
    let functions: Vec<&FunctionDefinition> = tools
        .iter()
        .filter(|tool| tool.kind == "function")
        .map(|tool| &tool.function)
        .collect();
    let selected = match request.tool_choice.as_ref() {
        None | Some(ToolChoice::Mode(ToolChoiceMode::Auto | ToolChoiceMode::None)) => {
            return Ok(None);
        }
        Some(ToolChoice::Mode(ToolChoiceMode::Required)) => functions.first().copied(),
        Some(ToolChoice::Function(named)) => {
            if named.kind != "function" {
                return Err(invalid("only type=function tool choices are supported"));
            }
            functions
                .iter()
                .copied()
                .find(|function| function.name == named.function.name)
        }
        Some(ToolChoice::Unsupported(mode)) => {
            return Err(invalid(&format!("unsupported tool_choice mode '{mode}'")));
        }
    };
    let function =
        selected.ok_or_else(|| invalid("requested function is not declared in tools"))?;
    if function.name.trim().is_empty() {
        return Err(invalid("function name must not be empty"));
    }
    if let Some(parameters) = &function.parameters
        && !parameters.is_object()
        && !parameters.is_null()
    {
        return Err(invalid("function parameters must be a JSON object"));
    }
    Ok(Some(ToolCallPlan {
        function: function.clone(),
        arguments: flat_arguments(function, prompt),
    }))
}

/// Selects up to three flat properties from the function's JSON-schema parameters.
fn flat_arguments(
    function: &FunctionDefinition,
    prompt: &str,
) -> BTreeMap<String, serde_json::Value> {
    let mut arguments = BTreeMap::new();
    let Some(parameters) = function.parameters.as_ref() else {
        return arguments;
    };
    let Some(properties) = parameters
        .get("properties")
        .and_then(serde_json::Value::as_object)
    else {
        return arguments;
    };
    let text: String = prompt.chars().take(48).collect();
    for (name, schema) in properties {
        if name.is_empty() || name.contains('"') {
            continue;
        }
        let value = match schema.get("type").and_then(serde_json::Value::as_str) {
            Some("string") => serde_json::Value::String(text.clone()),
            Some("number" | "integer") => serde_json::Value::from(1),
            Some("boolean") => serde_json::Value::Bool(true),
            Some("null") => serde_json::Value::Null,
            _ => continue,
        };
        arguments.insert(name.clone(), value);
        if arguments.len() == 3 {
            break;
        }
    }
    arguments
}

fn json<T: serde::Serialize>(value: &T) -> Result<String, ApiError> {
    serde_json::to_string(value).map_err(|error| ApiError::Engine(error.to_string()))
}

fn push_token(tokens: &mut Vec<(i32, String)>, text: String) {
    if !tokens.iter().any(|(_, existing)| existing == &text) {
        tokens.push((tokens.len() as i32, text));
    }
}

/// Small alphabet whose strings are exactly the fragments of this tool call.
fn tool_alphabet(plan: &ToolCallPlan) -> Result<TokenAlphabet, ApiError> {
    let mut tokens: Vec<(i32, String)> = Vec::new();
    for text in ["{", r#""name""#, ":", r#""arguments""#, ","] {
        push_token(&mut tokens, text.to_owned());
    }
    push_token(&mut tokens, json(&plan.function.name)?);
    for (name, value) in &plan.arguments {
        push_token(&mut tokens, json(name)?);
        push_token(&mut tokens, json(value)?);
    }
    push_token(&mut tokens, "}".to_owned());
    Ok(TokenAlphabet::from_strings(tokens))
}

fn token_ids_of(tokens: &[Token]) -> Vec<i32> {
    tokens.iter().map(|token| token.id).collect()
}

fn encode_prompt(prompt: &str) -> Result<Vec<i32>, ApiError> {
    let ids = tokenizer::encode(prompt);
    if ids.is_empty() {
        return Err(ApiError::BadRequest(
            "prompt must tokenize to at least one token".to_owned(),
        ));
    }
    Ok(ids)
}

fn native_options(
    params: &SamplingParams,
    seed: Option<u64>,
) -> quarrel_runtime::GenerationOptions {
    quarrel_runtime::GenerationOptions {
        max_new_tokens: params.max_tokens as usize,
        temperature: params.temperature,
        top_k: params.top_k as usize,
        top_p: params.top_p,
        stop_on_eos: true,
        seed: seed.unwrap_or(0x9E37_79B9_7F4A_7C15),
    }
}

fn sampling_params(
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    repetition_penalty: Option<f32>,
    max_tokens: Option<u32>,
    stop: Option<&StringOrList>,
) -> Result<SamplingParams, ApiError> {
    let mut params = SamplingParams::new();
    if let Some(temperature) = temperature {
        params.temperature = temperature;
    }
    if let Some(top_p) = top_p {
        params.top_p = top_p;
    }
    if let Some(top_k) = top_k {
        params.top_k = top_k;
    }
    if let Some(repetition_penalty) = repetition_penalty {
        params.repetition_penalty = repetition_penalty;
    }
    if let Some(max_tokens) = max_tokens {
        params.max_tokens = max_tokens;
    }
    if let Some(stop) = stop {
        params.stop_token_ids = stop
            .as_slice()
            .iter()
            .filter_map(|text| match tokenizer::encode(text).as_slice() {
                [id] => Some(*id),
                _ => None,
            })
            .collect();
    }
    params
        .validate()
        .map_err(|error| ApiError::BadRequest(error.to_string()))?;
    Ok(params)
}

#[derive(Debug, PartialEq, Eq)]
struct TextWithStop {
    value: String,
    stopped: bool,
}

fn apply_stops(text: &str, stop: Option<&StringOrList>) -> TextWithStop {
    let Some(stop) = stop else {
        return TextWithStop {
            value: text.to_owned(),
            stopped: false,
        };
    };
    let mut end = text.len();
    for needle in stop.as_slice() {
        if !needle.is_empty()
            && let Some(index) = text.find(needle)
        {
            end = end.min(index);
        }
    }
    TextWithStop {
        value: text[..end].to_owned(),
        stopped: end < text.len(),
    }
}

fn finish_reason(generated: usize, limit: Option<u32>, stopped: bool) -> &'static str {
    if stopped || limit.is_some_and(|limit| generated < limit as usize) {
        "stop"
    } else {
        "length"
    }
}

fn normalise(values: Vec<f32>) -> Vec<f32> {
    let norm = values.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm > 0.0 && norm.is_finite() {
        values.into_iter().map(|value| value / norm).collect()
    } else {
        values
    }
}

/// Encodes `f32` values as base64 of their little-endian IEEE-754 representation (no new crate).
fn encode_f32_base64(values: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    encode_base64(&bytes)
}

/// Standard padded base64 encoding for arbitrary bytes.
fn encode_base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut output = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let first = chunk[0];
        let second = *chunk.get(1).unwrap_or(&0);
        let third = *chunk.get(2).unwrap_or(&0);
        output.push(char::from(ALPHABET[usize::from(first >> 2)]));
        output.push(char::from(
            ALPHABET[usize::from((first & 0x03) << 4 | second >> 4)],
        ));
        output.push(if chunk.len() > 1 {
            char::from(ALPHABET[usize::from((second & 0x0f) << 2 | third >> 6)])
        } else {
            '='
        });
        output.push(if chunk.len() > 2 {
            char::from(ALPHABET[usize::from(third & 0x3f)])
        } else {
            '='
        });
    }
    output
}

fn stable_id(prefix: &str, parts: &[&str]) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for part in parts {
        for byte in part.as_bytes() {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        hash ^= 0xff;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    format!("{prefix}-{hash:016x}")
}

/// A protocol-level SSE event. Keeping this as data (rather than axum's opaque `Event`) makes the
/// emitted sequence straightforward to assert in unit tests.
#[derive(Debug, Clone, PartialEq, Eq)]
enum StreamEvent {
    /// A JSON-encoded `chat.completion.chunk`.
    Data(String),
    /// The terminal `[DONE]` marker.
    Done,
    /// An idle-stream heartbeat comment.
    Heartbeat,
}

fn chunk_event(chunk: &ChatCompletionChunk) -> StreamEvent {
    StreamEvent::Data(
        serde_json::to_string(chunk)
            .unwrap_or_else(|_| r#"{"object":"chat.completion.chunk"}"#.to_owned()),
    )
}

fn generate_chat_request(request: &OllamaGenerateRequest) -> ChatCompletionRequest {
    let mut messages = Vec::with_capacity(2);
    if let Some(system) = &request.system {
        messages.push(ChatMessage::new("system", system.clone()));
    }
    messages.push(ChatMessage::new("user", request.prompt.clone()));
    let OllamaOptions {
        temperature,
        top_p,
        top_k,
        num_predict,
        seed,
        stop,
        repeat_penalty,
    } = request.options.clone().unwrap_or_default();
    ChatCompletionRequest {
        model: request.model.clone(),
        messages,
        stream: None,
        temperature,
        top_p,
        top_k,
        repetition_penalty: repeat_penalty,
        max_tokens: num_predict,
        seed,
        stop,
        tools: None,
        tool_choice: None,
    }
}

fn chat_request_from_ollama(
    request: &OllamaChatRequest,
) -> Result<ChatCompletionRequest, ApiError> {
    let mut messages = Vec::with_capacity(request.messages.len());
    for message in &request.messages {
        let content_parts = if let Some(images) = &message.images {
            if images.is_empty() {
                None
            } else {
                let mut parts = Vec::with_capacity(images.len() + 1);
                if !message.content.is_empty() {
                    parts.push(ContentPart::Text {
                        text: message.content.clone(),
                    });
                }
                for img in images {
                    let url = if img.starts_with("data:") {
                        img.clone()
                    } else {
                        let raw = decode_base64_bounded(img, MAX_MEDIA_BYTES)?;
                        let kind = sniff_media(&raw).ok_or_else(|| {
                            ApiError::BadRequest(
                                "Ollama image attachment is not a supported image format"
                                    .to_owned(),
                            )
                        })?;
                        if !matches!(kind, MediaKind::Image(_)) {
                            return Err(ApiError::BadRequest(format!(
                                "Ollama image attachment sniffed as '{}'",
                                kind.mime()
                            )));
                        }
                        format!("data:{};base64,{img}", kind.mime())
                    };
                    parts.push(ContentPart::ImageUrl {
                        image_url: crate::dto::ImageUrl { url, detail: None },
                    });
                }
                Some(parts)
            }
        } else {
            None
        };
        messages.push(ChatMessage {
            role: message.role.clone(),
            content: message.content.clone(),
            content_parts,
            tool_calls: None,
            tool_call_id: None,
        });
    }
    let OllamaOptions {
        temperature,
        top_p,
        top_k,
        num_predict,
        seed,
        stop,
        repeat_penalty,
    } = request.options.clone().unwrap_or_default();
    Ok(ChatCompletionRequest {
        model: request.model.clone(),
        messages,
        stream: None,
        temperature,
        top_p,
        top_k,
        repetition_penalty: repeat_penalty,
        max_tokens: num_predict,
        seed,
        stop,
        tools: None,
        tool_choice: None,
    })
}

fn discover_mmproj_path(model_path: &Path) -> Option<PathBuf> {
    let dir = model_path.parent()?;
    let stem = model_path.file_stem()?.to_str()?;
    for candidate in [
        dir.join(format!("{stem}-mmproj.gguf")),
        dir.join(format!("{stem}.mmproj.gguf")),
        dir.join("mmproj.gguf"),
    ] {
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    let entries = std::fs::read_dir(dir).ok()?;
    let mut matches: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_file()
                && path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("mmproj") && n.ends_with(".gguf"))
        })
        .collect();
    matches.sort();
    matches.into_iter().next()
}

/// Convert OpenAI/Ollama messages into template messages, projecting any
/// multimodal `image_url` / `input_audio` parts into `hidden_size` embeddings
/// (through a companion `MmprojProjector` when present) while keeping
/// text-only messages 100% byte-identical (P11-01 / P11-05 / P13-09).
fn prepare_chat_messages_with_mmproj(
    messages: &[ChatMessage],
    mmproj: Option<&quarrel_runtime::MmprojProjector>,
) -> Result<Vec<chat_template::ChatMessage>, ApiError> {
    let mut vision_cfg = VisionTowerConfig::default();
    let mut audio_hidden = vision_cfg.hidden_size;
    if let Some(proj) = mmproj {
        if let Some(h) = proj.config().vision_hidden_size {
            vision_cfg.hidden_size = h;
        }
        if let Some(ps) = proj.config().vision_patch_size {
            vision_cfg.patch_size = ps;
        }
        if let Some(img) = proj.config().vision_image_size {
            vision_cfg.image_size = img;
        }
        if let Some(ah) = proj.config().audio_hidden_size {
            audio_hidden = ah;
        }
    }
    let vision = VisionTower::new(vision_cfg)?;
    let audio = AudioEncoder::new(audio_hidden, 8)?;
    let mut rendered = Vec::with_capacity(messages.len());
    for message in messages {
        if !message.has_media() {
            rendered.push(chat_template::ChatMessage {
                role: message.role.clone(),
                content: message.content.clone(),
            });
            continue;
        }
        let mut combined = message.content.clone();
        if let Some(parts) = &message.content_parts {
            for part in parts {
                match part {
                    ContentPart::Text { .. } => {}
                    ContentPart::ImageUrl { image_url } => {
                        let decoded = parse_data_url(&image_url.url)?;
                        let mut patches = vision.encode(&decoded)?;
                        if let Some(proj) = mmproj
                            && proj.has_vision()
                        {
                            patches = patches
                                .into_iter()
                                .map(|p| proj.project_vision_features(&p))
                                .collect::<Result<Vec<_>, _>>()
                                .map_err(|e| ApiError::Engine(e.to_string()))?;
                        }
                        let tag = media_projection_summary(decoded.kind, &patches);
                        if !combined.is_empty() {
                            combined.push(' ');
                        }
                        combined.push_str(&tag);
                    }
                    ContentPart::InputAudio { input_audio } => {
                        let decoded = decode_input_audio(&input_audio.data, &input_audio.format)?;
                        let mut frames = audio.encode(&decoded)?;
                        if let Some(proj) = mmproj
                            && proj.has_audio()
                        {
                            frames = frames
                                .into_iter()
                                .map(|f| proj.project_audio_features(&f))
                                .collect::<Result<Vec<_>, _>>()
                                .map_err(|e| ApiError::Engine(e.to_string()))?;
                        }
                        let tag = media_projection_summary(decoded.kind, &frames);
                        if !combined.is_empty() {
                            combined.push(' ');
                        }
                        combined.push_str(&tag);
                    }
                }
            }
        }
        rendered.push(chat_template::ChatMessage {
            role: message.role.clone(),
            content: combined,
        });
    }
    Ok(rendered)
}

fn sanitize_model_stem(name: &str) -> Result<String, ApiError> {
    let trimmed = name.trim();
    if trimmed.is_empty()
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains("..")
        || trimmed.contains('\0')
    {
        return Err(ApiError::BadRequest(format!("invalid model name '{name}'")));
    }
    Ok(trimmed.strip_suffix(".gguf").unwrap_or(trimmed).to_owned())
}

fn infer_ollama_details(name: &str) -> OllamaModelDetails {
    let lower = name.to_ascii_lowercase();
    let family = if lower.contains("gemma") {
        "gemma3"
    } else if lower.contains("qwen") {
        "qwen2"
    } else if lower.contains("mistral") {
        "mistral"
    } else if lower.contains("phi") {
        "phi3"
    } else {
        "llama"
    }
    .to_owned();
    let quantization_level = if lower.contains("q4_k_m") {
        "Q4_K_M"
    } else if lower.contains("q8_0") {
        "Q8_0"
    } else if lower.contains("q6_k") {
        "Q6_K"
    } else if lower.contains("q4_0") {
        "Q4_0"
    } else if lower.contains("f16") {
        "F16"
    } else {
        "F32"
    }
    .to_owned();
    let parameter_size = if lower.contains("270m") {
        "270M"
    } else if lower.contains("360m") {
        "360M"
    } else if lower.contains("4b") {
        "4B"
    } else if lower.contains("7b") {
        "7B"
    } else {
        "reference"
    }
    .to_owned();
    OllamaModelDetails {
        format: "gguf".to_owned(),
        families: vec![family.clone()],
        family,
        parameter_size,
        quantization_level,
    }
}

fn ollama_digest(name: &str, size: u64) -> String {
    let a = stable_id("sha", &[name, &size.to_string()]);
    let b = stable_id("sha", &[&size.to_string(), name]);
    let c = stable_id("sha", &[name, "gguf", &size.to_string()]);
    let d = stable_id("sha", &["quarrel", name]);
    format!(
        "{}{}{}{}",
        a.trim_start_matches("sha-"),
        b.trim_start_matches("sha-"),
        c.trim_start_matches("sha-"),
        d.trim_start_matches("sha-"),
    )
}

fn response_choice(response: &ChatCompletionResponse) -> Result<&ChatChoice, ApiError> {
    response
        .choices
        .first()
        .ok_or_else(|| ApiError::Engine("chat response has no choices".to_owned()))
}

fn chunk_choice(chunk: &ChatCompletionChunk) -> Result<&ChatStreamChoice, ApiError> {
    chunk
        .choices
        .first()
        .ok_or_else(|| ApiError::Engine("stream chunk has no choices".to_owned()))
}

fn ollama_generate_response(
    response: &ChatCompletionResponse,
) -> Result<OllamaGenerateResponse, ApiError> {
    let choice = response_choice(response)?;
    Ok(OllamaGenerateResponse {
        model: response.model.clone(),
        created_at: format_timestamp(response.created),
        response: choice.message.content.clone(),
        done: true,
        done_reason: choice.finish_reason.clone(),
        prompt_eval_count: Some(response.usage.prompt_tokens),
        eval_count: Some(response.usage.completion_tokens),
    })
}

fn ollama_chat_response(response: &ChatCompletionResponse) -> Result<OllamaChatResponse, ApiError> {
    let choice = response_choice(response)?;
    Ok(OllamaChatResponse {
        model: response.model.clone(),
        created_at: format_timestamp(response.created),
        message: OllamaChatMessage::new("assistant", choice.message.content.clone()),
        done: true,
        done_reason: choice.finish_reason.clone(),
        prompt_eval_count: Some(response.usage.prompt_tokens),
        eval_count: Some(response.usage.completion_tokens),
    })
}

/// Converts the precomputed OpenAI SSE chunks into Ollama JSON lines.
///
/// Heartbeat comments are dropped because Ollama clients expect only JSON lines. The `[DONE]`
/// sentinel is retained internally to terminate the producer, then filtered out by
/// [`ndjson_stream`].
fn ollama_lines(
    events: Vec<StreamEvent>,
    kind: OllamaLineKind,
) -> Result<Vec<StreamEvent>, ApiError> {
    let mut lines = Vec::with_capacity(events.len());
    for event in events {
        match event {
            StreamEvent::Data(data) => {
                let chunk: ChatCompletionChunk = serde_json::from_str(&data)
                    .map_err(|error| ApiError::Engine(error.to_string()))?;
                let line = match kind {
                    OllamaLineKind::Generate => {
                        serde_json::to_string(&ollama_generate_chunk(&chunk)?)
                    }
                    OllamaLineKind::Chat => serde_json::to_string(&ollama_chat_chunk(&chunk)?),
                }
                .map_err(|error| ApiError::Engine(error.to_string()))?;
                lines.push(StreamEvent::Data(line));
            }
            StreamEvent::Done => lines.push(StreamEvent::Done),
            StreamEvent::Heartbeat => {}
        }
    }
    Ok(lines)
}

fn ollama_generate_chunk(chunk: &ChatCompletionChunk) -> Result<OllamaGenerateResponse, ApiError> {
    let choice = chunk_choice(chunk)?;
    Ok(OllamaGenerateResponse {
        model: chunk.model.clone(),
        created_at: format_timestamp(chunk.created),
        response: choice.delta.content.clone().unwrap_or_default(),
        done: choice.finish_reason.is_some(),
        done_reason: choice.finish_reason.clone(),
        prompt_eval_count: None,
        eval_count: None,
    })
}

fn ollama_chat_chunk(chunk: &ChatCompletionChunk) -> Result<OllamaChatResponse, ApiError> {
    let choice = chunk_choice(chunk)?;
    Ok(OllamaChatResponse {
        model: chunk.model.clone(),
        created_at: format_timestamp(chunk.created),
        message: OllamaChatMessage::new(
            choice
                .delta
                .role
                .clone()
                .unwrap_or_else(|| "assistant".to_owned()),
            choice.delta.content.clone().unwrap_or_default(),
        ),
        done: choice.finish_reason.is_some(),
        done_reason: choice.finish_reason.clone(),
        prompt_eval_count: None,
        eval_count: None,
    })
}

struct ActiveStreamGuard {
    model: String,
}

impl ActiveStreamGuard {
    fn new(model: String) -> Self {
        metrics::gauge!("quarrel_sse_streams_active", "model" => model.clone()).increment(1.0);
        Self { model }
    }
}

impl Drop for ActiveStreamGuard {
    fn drop(&mut self) {
        metrics::gauge!("quarrel_sse_streams_active", "model" => self.model.clone()).decrement(1.0);
    }
}

/// Reuses the bounded SSE producer to pace Ollama lines, dropping internal markers and heartbeats.
fn ndjson_stream(
    lines: Vec<StreamEvent>,
    chunk_delay: Duration,
    heartbeat: Duration,
    model: String,
) -> OllamaEventStream {
    let (receiver, _producer) = spawn_events(lines, chunk_delay, heartbeat);
    let guard = ActiveStreamGuard::new(model);
    let stream = futures::stream::unfold((receiver, guard), |(mut receiver, guard)| async move {
        loop {
            let event = receiver.recv().await?;
            if let StreamEvent::Data(line) = event {
                let bytes = Bytes::from(format!("{line}\n"));
                return Some((Ok(bytes), (receiver, guard)));
            }
        }
    });
    Box::pin(stream)
}

#[derive(Debug, Clone, Copy)]
enum OllamaLineKind {
    Generate,
    Chat,
}

/// Starts the event producer and returns its receiver plus the producer task handle.
///
/// The producer races client disconnects against heartbeat and chunk timers with `tokio::select!`,
/// so no work continues once the receiver (owned by the SSE body) is dropped.
fn spawn_events(
    events: Vec<StreamEvent>,
    chunk_delay: Duration,
    heartbeat: Duration,
) -> (mpsc::Receiver<StreamEvent>, JoinHandle<()>) {
    let (tx, rx) = mpsc::channel(EVENT_CHANNEL_CAPACITY);
    let mut pending: VecDeque<(StreamEvent, bool)> =
        events.into_iter().map(|event| (event, false)).collect();
    if let Some(last) = pending.back_mut() {
        last.1 = true;
    }

    let task = tokio::spawn(async move {
        let mut timer = tokio::time::interval(heartbeat);
        timer.tick().await;
        let mut next_chunk = Instant::now();
        loop {
            tokio::select! {
                _ = tx.closed() => break,
                _ = timer.tick() => {
                    if tx.send(StreamEvent::Heartbeat).await.is_err() {
                        break;
                    }
                }
                _ = tokio::time::sleep_until(next_chunk), if !pending.is_empty() => {
                    let (event, last) = pending.pop_front().expect("pending is not empty");
                    if tx.send(event).await.is_err() {
                        break;
                    }
                    if last {
                        break;
                    }
                    next_chunk = Instant::now() + chunk_delay;
                }
            }
        }
    });
    (rx, task)
}

fn sse_from_receiver(rx: mpsc::Receiver<StreamEvent>, model: String) -> ChatEventSse {
    let guard = ActiveStreamGuard::new(model);
    let stream = Box::pin(futures::stream::unfold(
        (rx, guard),
        |(mut rx, guard)| async move {
            let event = rx.recv().await?;
            let event = match event {
                StreamEvent::Data(data) => Event::default().data(data),
                StreamEvent::Done => Event::default().data("[DONE]"),
                StreamEvent::Heartbeat => Event::DEFAULT_KEEP_ALIVE,
            };
            Some((Ok::<Event, Infallible>(event), (rx, guard)))
        },
    ));
    Sse::new(stream)
}

fn map_engine_error(error: &EngineError) -> ApiError {
    ApiError::Engine(error.to_string())
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::dto::{FunctionReference, NamedToolChoice, Tool};

    fn fixture_models_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/models")
    }

    fn service() -> InferenceService {
        InferenceService::new(fixture_models_dir()).with_created_at(0)
    }

    fn chat_request(model: &str, prompt: &str) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: model.to_owned(),
            messages: vec![ChatMessage::new("user", prompt)],
            stream: None,
            temperature: Some(0.7),
            top_p: Some(0.9),
            top_k: Some(8),
            repetition_penalty: Some(1.0),
            max_tokens: Some(5),
            seed: Some(42),
            stop: None,
            tools: None,
            tool_choice: None,
        }
    }

    #[test]
    fn discover_returns_deterministic_openai_models() {
        let models = service().models().unwrap();
        assert_eq!(models.object, "list");
        assert_eq!(models.data.len(), 1);
        assert_eq!(models.data[0].id, "reference-tiny");
        assert_eq!(models.data[0].object, "model");
        assert_eq!(models.data[0].owned_by, "quarrel-rs");
    }

    #[test]
    fn empty_and_missing_directories_yield_empty_lists() {
        for dir in [
            "tests/fixtures/empty_models",
            "tests/fixtures/does-not-exist",
        ] {
            let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(dir);
            assert!(
                InferenceService::new(path)
                    .models()
                    .unwrap()
                    .data
                    .is_empty()
            );
        }
    }

    #[test]
    fn unknown_model_is_a_typed_400() {
        let error = service().validate_model("not-a-model").unwrap_err();
        assert_eq!(error, ApiError::InvalidModel("not-a-model".to_owned()));
        assert_eq!(error.error_type(), "invalid_request_error");
        assert!(service().validate_model("").is_err());
    }

    #[test]
    fn chat_and_completion_are_deterministic_and_well_shaped() {
        let service = service();
        let request = chat_request("reference-tiny", "hello");
        let first = service.chat(&request).unwrap();
        assert_eq!(first, service.chat(&request).unwrap());
        assert_eq!(first.object, "chat.completion");
        assert_eq!(first.model, "reference-tiny");
        assert_eq!(first.created, 0);
        assert_eq!(first.choices.len(), 1);
        assert_eq!(first.choices[0].message.role, "assistant");
        assert_eq!(first.choices[0].finish_reason.as_deref(), Some("length"));
        assert_eq!(first.usage.prompt_tokens, 11);
        assert_eq!(first.usage.completion_tokens, 5);
        assert_eq!(first.usage.total_tokens, 16);

        let completion = service
            .completion(&CompletionRequest {
                model: "reference-tiny".to_owned(),
                prompt: StringOrList::List(vec!["hello".to_owned(), "world".to_owned()]),
                stream: None,
                temperature: Some(0.7),
                top_p: Some(0.9),
                top_k: Some(8),
                repetition_penalty: Some(1.0),
                max_tokens: Some(4),
                seed: Some(7),
            })
            .unwrap();
        assert_eq!(completion.object, "text_completion");
        assert_eq!(completion.choices.len(), 2);
        assert_eq!(completion.choices[0].index, 0);
        assert_eq!(completion.choices[1].index, 1);
        assert_eq!(completion.usage.prompt_tokens, 10);
    }

    fn tool_request(choice: Option<ToolChoice>) -> ChatCompletionRequest {
        let mut request = chat_request("reference-tiny", "calculate 2 and 3");
        request.tools = Some(vec![Tool::function(FunctionDefinition {
            name: "calculate".to_owned(),
            description: Some("Adds two numbers".to_owned()),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "a": { "type": "number" },
                    "b": { "type": "number" }
                }
            })),
        })]);
        request.tool_choice = choice;
        request
    }

    #[test]
    fn tool_calls_use_the_grammar_for_text_and_streaming_responses() {
        let service = service();
        let request = tool_request(Some(ToolChoice::Mode(ToolChoiceMode::Required)));
        let response = service.chat(&request).unwrap();
        assert_eq!(
            response.choices[0].finish_reason.as_deref(),
            Some("tool_calls")
        );
        let call = &response.choices[0].message.tool_calls.as_ref().unwrap()[0];
        assert_eq!(call.function.name, "calculate");
        let arguments: serde_json::Value = serde_json::from_str(&call.function.arguments).unwrap();
        assert!(arguments.is_object());
        assert_eq!(
            response.choices[0].tool_calls.as_ref(),
            response.choices[0].message.tool_calls.as_ref()
        );

        let streamed = service.chat_stream_events(&request).unwrap();
        assert!(
            streamed
                .first()
                .is_some_and(|event| event.contains("\"role\":\"assistant\""))
        );
        assert!(
            streamed
                .iter()
                .any(|event| event.contains("\"tool_calls\""))
        );
        assert!(
            streamed
                .iter()
                .any(|event| event.contains("\"finish_reason\":\"tool_calls\""))
        );
        assert_eq!(streamed.last().map(String::as_str), Some("[DONE]"));

        let mut auto = request;
        auto.tool_choice = Some(ToolChoice::Mode(ToolChoiceMode::Auto));
        let legacy = service.chat(&auto).unwrap();
        assert!(legacy.choices[0].message.tool_calls.is_none());
        assert!(legacy.choices[0].tool_calls.is_none());
        assert_ne!(
            legacy.choices[0].finish_reason.as_deref(),
            Some("tool_calls")
        );
    }

    #[test]
    fn invalid_tool_choices_are_typed_400_errors() {
        let service = service();
        let mut request = tool_request(Some(ToolChoice::Unsupported("sometimes".to_owned())));
        assert_eq!(
            service.chat(&request).unwrap_err(),
            ApiError::InvalidToolChoice("unsupported tool_choice mode 'sometimes'".to_owned())
        );

        request.tool_choice = Some(ToolChoice::Function(NamedToolChoice {
            kind: "function".to_owned(),
            function: FunctionReference {
                name: "missing".to_owned(),
            },
        }));
        assert_eq!(
            service.chat(&request).unwrap_err(),
            ApiError::InvalidToolChoice("requested function is not declared in tools".to_owned())
        );

        request.tool_choice = Some(ToolChoice::Mode(ToolChoiceMode::Required));
        request.tools = None;
        assert_eq!(
            service.chat(&request).unwrap_err(),
            ApiError::InvalidToolChoice("tool_choice requires at least one tool".to_owned())
        );
    }

    #[test]
    fn invalid_inputs_and_parameters_are_rejected() {
        let service = service();
        let mut request = chat_request("reference-tiny", "hello");
        request.messages.clear();
        assert!(matches!(
            service.chat(&request),
            Err(ApiError::BadRequest(_))
        ));

        let mut request = chat_request("reference-tiny", "hello");
        request.temperature = Some(5.0);
        assert!(matches!(
            service.chat(&request),
            Err(ApiError::BadRequest(_))
        ));

        let mut request = chat_request("reference-tiny", "hello");
        request.messages[0].content.clear();
        assert!(service.chat(&request).is_ok());

        let completion = CompletionRequest {
            model: "reference-tiny".to_owned(),
            prompt: StringOrList::Single(String::new()),
            stream: None,
            temperature: None,
            top_p: None,
            top_k: None,
            repetition_penalty: None,
            max_tokens: None,
            seed: None,
        };
        assert!(matches!(
            service.completion(&completion),
            Err(ApiError::BadRequest(_))
        ));

        let embedding = EmbeddingRequest::single("missing", "hello");
        assert_eq!(
            service.embedding(&embedding).unwrap_err(),
            ApiError::InvalidModel("missing".to_owned())
        );
    }

    #[test]
    fn stop_strings_truncate_and_mark_finish_reason() {
        let service = service();
        let mut request = chat_request("reference-tiny", "hello");
        request.max_tokens = Some(8);
        let baseline = service.chat(&request).unwrap();
        let text = baseline.choices[0].message.content.clone();
        assert!(!text.is_empty());
        assert_eq!(
            apply_stops(&text, None),
            TextWithStop {
                value: text.clone(),
                stopped: false,
            }
        );

        // A multi-token stop string does not become a stop token id, so generation is unchanged
        // and the whole prefix is trimmed after decoding.
        request.stop = Some(StringOrList::Single(text.clone()));
        let response = service.chat(&request).unwrap();
        assert_eq!(response.choices[0].message.content, "");
        assert_eq!(response.choices[0].finish_reason.as_deref(), Some("stop"));

        assert_eq!(
            apply_stops("abcdef", Some(&StringOrList::Single("cd".to_owned()))),
            TextWithStop {
                value: "ab".to_owned(),
                stopped: true,
            }
        );
    }

    #[test]
    fn embeddings_are_normalised_and_support_both_encodings() {
        let service = service();
        let request = EmbeddingRequest::single("reference-tiny", "hello");
        let list = service.embedding(&request).unwrap();
        assert_eq!(list.object, "list");
        assert_eq!(list.model, "reference-tiny");
        assert_eq!(list.usage.prompt_tokens, 5);
        assert_eq!(list.data.len(), 1);
        let EmbeddingPayload::Float(values) = &list.data[0].embedding else {
            panic!("default encoding must be float");
        };
        assert_eq!(values.len(), 32);
        assert!(values.iter().all(|value| value.is_finite()));
        let norm = values.iter().map(|value| value * value).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "norm was {norm}");

        let base64_request = EmbeddingRequest {
            model: "reference-tiny".to_owned(),
            input: StringOrList::List(vec!["hello".to_owned(), "world".to_owned()]),
            encoding_format: Some(EncodingFormat::Base64),
            dimensions: None,
        };
        let base64 = service.embedding(&base64_request).unwrap();
        assert_eq!(base64.data.len(), 2);
        for object in &base64.data {
            let EmbeddingPayload::Base64(encoded) = &object.embedding else {
                panic!("base64 encoding requested");
            };
            assert_eq!(encoded.len(), (32_usize * 4).div_ceil(3) * 4);
            assert!(encoded.bytes().all(|byte| byte.is_ascii_alphanumeric()
                || byte == b'+'
                || byte == b'/'
                || byte == b'='));
        }
    }

    #[test]
    fn base64_encoder_matches_reference_vectors() {
        assert_eq!(encode_base64(b""), "");
        assert_eq!(encode_base64(b"f"), "Zg==");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"foo"), "Zm9v");
        assert_eq!(encode_base64(b"foobar"), "Zm9vYmFy");
        assert_eq!(encode_f32_base64(&[1.0_f32]), "AACAPw==");
    }

    #[test]
    fn stable_ids_are_reproducible_and_distinct() {
        assert_eq!(
            stable_id("cmpl", &["a", "b"]),
            stable_id("cmpl", &["a", "b"])
        );
        assert_ne!(
            stable_id("cmpl", &["a", "b"]),
            stable_id("cmpl", &["b", "a"])
        );
        assert_ne!(stable_id("cmpl", &["a"]), stable_id("chatcmpl", &["a"]));
    }

    #[tokio::test]
    async fn stream_pacing_heartbeat_done_and_cancellation() {
        let events = vec![
            StreamEvent::Data("one".to_owned()),
            StreamEvent::Data("two".to_owned()),
            StreamEvent::Done,
        ];
        let (mut rx, task) =
            spawn_events(events, Duration::from_millis(5), Duration::from_millis(2));
        let mut received = Vec::new();
        for _ in 0..64 {
            let event = tokio::time::timeout(Duration::from_secs(1), rx.recv())
                .await
                .unwrap()
                .unwrap();
            received.push(event);
            if received.last() == Some(&StreamEvent::Done) {
                break;
            }
        }
        assert_eq!(received.last(), Some(&StreamEvent::Done));
        assert!(received.contains(&StreamEvent::Data("one".to_owned())));
        assert!(received.contains(&StreamEvent::Heartbeat));
        drop(rx);
        tokio::time::timeout(Duration::from_secs(1), task)
            .await
            .unwrap()
            .unwrap();
    }

    #[test]
    fn chat_events_have_role_content_finish_and_done_shapes() {
        let mut request = chat_request("reference-tiny", "hello");
        request.max_tokens = Some(2);
        let events = service().chat_events(&request).unwrap();
        assert!(events.len() >= 3);
        assert_eq!(events.last(), Some(&StreamEvent::Done));

        let first = match &events[0] {
            StreamEvent::Data(data) => serde_json::from_str::<ChatCompletionChunk>(data).unwrap(),
            other => panic!("unexpected first event: {other:?}"),
        };
        assert_eq!(first.object, "chat.completion.chunk");
        assert_eq!(first.choices[0].delta.role.as_deref(), Some("assistant"));
        assert!(first.choices[0].delta.content.is_none());

        let last = match &events[events.len() - 2] {
            StreamEvent::Data(data) => serde_json::from_str::<ChatCompletionChunk>(data).unwrap(),
            other => panic!("unexpected finish event: {other:?}"),
        };
        assert_eq!(last.choices[0].finish_reason.as_deref(), Some("length"));
        assert!(last.choices[0].delta.content.is_none());

        for event in &events[1..events.len() - 2] {
            let StreamEvent::Data(data) = event else {
                panic!("unexpected content event: {event:?}");
            };
            let chunk = serde_json::from_str::<ChatCompletionChunk>(data).unwrap();
            assert!(chunk.choices[0].delta.content.is_some());
        }
    }

    fn ollama_generate_request() -> OllamaGenerateRequest {
        serde_json::from_str(
            r#"{"model":"reference-tiny","prompt":"hello","system":"be brief","stream":false,"options":{"temperature":0.7,"top_p":0.9,"top_k":8,"seed":42,"num_predict":5,"repeat_penalty":1.0}}"#,
        )
        .unwrap()
    }

    fn ollama_chat_request() -> OllamaChatRequest {
        serde_json::from_str(
            r#"{"model":"reference-tiny","messages":[{"role":"system","content":"be brief"},{"role":"user","content":"hello"}],"stream":false,"options":{"temperature":0.7,"top_p":0.9,"top_k":8,"seed":42,"num_predict":5,"repeat_penalty":1.0}}"#,
        )
        .unwrap()
    }

    #[test]
    fn ollama_generate_and_chat_use_the_same_reference_backend() {
        let service = service();
        let generate = service.ollama_generate(&ollama_generate_request()).unwrap();
        assert_eq!(generate.model, "reference-tiny");
        assert_eq!(generate.created_at, "1970-01-01T00:00:00Z");
        assert!(generate.done);
        assert_eq!(generate.done_reason.as_deref(), Some("length"));
        assert!(generate.prompt_eval_count.unwrap() > 0);
        assert_eq!(generate.eval_count, Some(5));
        assert_eq!(
            generate,
            service.ollama_generate(&ollama_generate_request()).unwrap()
        );

        let chat = service.ollama_chat(&ollama_chat_request()).unwrap();
        assert_eq!(chat.message.role, "assistant");
        assert_eq!(chat.message.content, generate.response);
        assert!(chat.done);
        assert_eq!(chat.prompt_eval_count, generate.prompt_eval_count);
        assert_eq!(chat.eval_count, generate.eval_count);
    }

    #[test]
    fn ollama_unknown_models_and_empty_messages_are_typed_errors() {
        let mut request = ollama_generate_request();
        request.model = "missing".to_owned();
        assert_eq!(
            service().ollama_generate(&request).unwrap_err(),
            ApiError::InvalidModel("missing".to_owned())
        );
        assert_eq!(
            service().ollama_chat(&ollama_chat_request()).unwrap().model,
            "reference-tiny"
        );
        let mut request = ollama_chat_request();
        request.messages.clear();
        assert!(matches!(
            service().ollama_chat(&request),
            Err(ApiError::BadRequest(_))
        ));
    }

    #[tokio::test]
    async fn ollama_streams_are_newline_delimited_json_with_final_done() {
        use futures::StreamExt;

        let service = service().with_timing(Duration::from_millis(1), Duration::from_millis(0));
        let mut request = ollama_generate_request();
        request.stream = Some(true);
        let mut stream = service.ollama_generate_stream(&request).unwrap();
        let mut output = String::new();
        while let Some(bytes) = stream.next().await {
            output.push_str(std::str::from_utf8(&bytes.unwrap()).unwrap());
        }
        let chunks: Vec<OllamaGenerateResponse> = output
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert!(chunks.len() > 2);
        assert!(
            chunks[..chunks.len() - 1]
                .iter()
                .all(|chunk| !chunk.done && chunk.response.len() <= 1)
        );
        assert!(chunks.last().unwrap().done);
        assert_eq!(
            chunks.last().unwrap().done_reason.as_deref(),
            Some("length")
        );
        assert_eq!(chunks.last().unwrap().response, "");

        let mut request = ollama_chat_request();
        request.stream = Some(true);
        let mut stream = service.ollama_chat_stream(&request).unwrap();
        let mut output = String::new();
        while let Some(bytes) = stream.next().await {
            output.push_str(std::str::from_utf8(&bytes.unwrap()).unwrap());
        }
        let chunks: Vec<OllamaChatResponse> = output
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert!(chunks.len() > 2);
        assert_eq!(chunks[0].message.role, "assistant");
        assert!(chunks.last().unwrap().done);
        assert_eq!(chunks.last().unwrap().message.content, "");
        let streamed: String = chunks[1..chunks.len() - 1]
            .iter()
            .map(|chunk| chunk.message.content.as_str())
            .collect();
        assert!(!streamed.is_empty());
    }

    #[test]
    fn embeddings_support_canonical_retrieval_dimensions_and_reject_invalid() {
        let service = service();
        for dim in [128_u32, 384, 768, 1024, 1536, 3072] {
            let req = EmbeddingRequest {
                model: "reference-tiny".to_owned(),
                input: StringOrList::Single("retrieval query".to_owned()),
                encoding_format: Some(EncodingFormat::Float),
                dimensions: Some(dim),
            };
            let first = service.embedding(&req).unwrap();
            let second = service.embedding(&req).unwrap();
            assert_eq!(first, second, "dim={dim} must be hash-stable");
            let EmbeddingPayload::Float(values) = &first.data[0].embedding else {
                panic!("expected float embedding");
            };
            assert_eq!(values.len(), dim as usize);
            let norm = values
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt();
            assert!((norm - 1.0).abs() < 1e-5, "dim={dim} norm={norm}");
        }

        let zero_req = EmbeddingRequest {
            model: "reference-tiny".to_owned(),
            input: StringOrList::Single("x".to_owned()),
            encoding_format: None,
            dimensions: Some(0),
        };
        assert!(matches!(
            service.embedding(&zero_req),
            Err(ApiError::BadRequest(_))
        ));
    }

    #[test]
    fn multimodal_chat_keeps_text_only_byte_identical_and_projects_image_and_audio() {
        let service = service();
        let text_only = chat_request("reference-tiny", "describe this");
        let text_resp = service.chat(&text_only).unwrap();

        // Array-form text-only message must be 100% byte-identical to string-form.
        let array_text_only: ChatCompletionRequest = serde_json::from_str(
            r#"{
                "model": "reference-tiny",
                "messages": [{"role": "user", "content": [{"type": "text", "text": "describe this"}]}],
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 8,
                "repetition_penalty": 1.0,
                "max_tokens": 5,
                "seed": 42
            }"#,
        )
        .unwrap();
        assert_eq!(
            serde_json::to_string(&service.chat(&array_text_only).unwrap()).unwrap(),
            serde_json::to_string(&text_resp).unwrap(),
            "text-only array content must stay byte-identical"
        );

        // Multimodal image_url + input_audio.
        let png_b64 = encode_base64(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 1, 2, 3, 4]);
        let wav_b64 = encode_base64(b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00");
        let mm_req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "reference-tiny",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe this"},
                    {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{png_b64}")}},
                    {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}
                ]
            }],
            "temperature": 0.7,
            "max_tokens": 5,
            "seed": 42
        }))
        .unwrap();
        let mm_resp = service.chat(&mm_req).unwrap();
        assert_eq!(mm_resp.model, "reference-tiny");
        assert!(mm_resp.usage.prompt_tokens > text_resp.usage.prompt_tokens);

        // Ollama multimodal chat with base64 image.
        let ollama_mm: OllamaChatRequest = serde_json::from_value(serde_json::json!({
            "model": "reference-tiny",
            "messages": [{"role": "user", "content": "describe", "images": [png_b64]}],
            "stream": false
        }))
        .unwrap();
        let ollama_resp = service.ollama_chat(&ollama_mm).unwrap();
        assert!(ollama_resp.done);

        // Spoofed media rejected with 400.
        let bad_mm: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "reference-tiny",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,bm90IGEgcG5n"}}
                ]
            }]
        }))
        .unwrap();
        assert!(matches!(
            service.chat(&bad_mm),
            Err(ApiError::BadRequest(_))
        ));
    }

    #[tokio::test]
    async fn ollama_parity_tags_show_pull_ps_version_embed_copy_delete() {
        use futures::StreamExt;

        let service = service().with_timing(Duration::from_millis(1), Duration::from_millis(0));
        let tags = service.ollama_tags().unwrap();
        assert_eq!(tags.models.len(), 1);
        assert_eq!(tags.models[0].name, "reference-tiny");
        assert_eq!(tags.models[0].details.format, "gguf");

        let shown = service
            .ollama_show(&OllamaShowRequest {
                model: "reference-tiny".to_owned(),
                verbose: Some(true),
            })
            .unwrap();
        assert!(shown.modelfile.contains("reference-tiny"));
        assert_eq!(shown.details.format, "gguf");

        let pulled = service
            .ollama_pull(&OllamaPullRequest {
                name: "reference-tiny".to_owned(),
                insecure: None,
                stream: Some(false),
            })
            .unwrap();
        assert_eq!(pulled.status, "success");

        let mut pull_stream = service
            .ollama_pull_stream(&OllamaPullRequest {
                name: "reference-tiny".to_owned(),
                insecure: None,
                stream: Some(true),
            })
            .unwrap();
        let mut pull_lines = Vec::new();
        while let Some(chunk) = pull_stream.next().await {
            let text = String::from_utf8(chunk.unwrap().to_vec()).unwrap();
            let status: OllamaPullStatus = serde_json::from_str(text.trim()).unwrap();
            pull_lines.push(status);
        }
        assert_eq!(pull_lines.first().unwrap().status, "pulling manifest");
        assert_eq!(pull_lines.last().unwrap().status, "success");

        let ps = service.ollama_ps().unwrap();
        assert_eq!(ps.models.len(), 1);
        assert!(!service.ollama_version().version.is_empty());

        let emb = service
            .ollama_embed(&OllamaEmbedRequest {
                model: "reference-tiny".to_owned(),
                input: StringOrList::List(vec!["alpha".to_owned(), "beta".to_owned()]),
                dimensions: Some(768),
                truncate: Some(true),
            })
            .unwrap();
        assert_eq!(emb.embeddings.len(), 2);
        assert_eq!(emb.embeddings[0].len(), 768);

        // Copy & delete inside an isolated temp directory (never mutates shared fixtures).
        let tmp = std::env::temp_dir().join(format!("quarrel-ollama-mgmt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(tmp.join("src-model.gguf"), b"dummy-gguf-fixture").unwrap();
        let mgmt = InferenceService::new(&tmp).with_created_at(0);
        mgmt.ollama_copy(&OllamaCopyRequest {
            source: "src-model".to_owned(),
            destination: "copied-model".to_owned(),
        })
        .unwrap();
        assert!(tmp.join("copied-model.gguf").exists());
        assert!(
            mgmt.ollama_copy(&OllamaCopyRequest {
                source: "src-model".to_owned(),
                destination: "../escape".to_owned(),
            })
            .is_err()
        );
        mgmt.ollama_delete(&OllamaDeleteRequest {
            model: "copied-model".to_owned(),
        })
        .unwrap();
        assert!(!tmp.join("copied-model.gguf").exists());
        assert!(
            mgmt.ollama_delete(&OllamaDeleteRequest {
                model: "../escape".to_owned(),
            })
            .is_err()
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn multimodal_chat_discovers_and_applies_companion_mmproj_gguf() {
        use quarrel_gguf::{DType, GgufVersion, GgufWriter, MetadataValue};
        let tmp = std::env::temp_dir().join(format!("quarrel-mmproj-wire-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let model_path = tmp.join("vlm-stub.gguf");
        std::fs::write(&model_path, b"GGUF").unwrap();

        let mmproj_path = tmp.join("vlm-stub-mmproj.gguf");
        let mut writer = GgufWriter::new(GgufVersion::V3);
        writer
            .set_metadata("clip.vision.embedding_length", MetadataValue::Uint32(4))
            .unwrap();
        writer
            .set_metadata("clip.vision.patch_size", MetadataValue::Uint32(14))
            .unwrap();
        writer
            .set_metadata("clip.vision.image_size", MetadataValue::Uint32(28))
            .unwrap();
        writer
            .set_metadata("clip.vision.projection_dim", MetadataValue::Uint32(2))
            .unwrap();
        let w_bytes: Vec<u8> = [1.0f32, 0.5, -0.5, 0.25, 0.0, 1.0, 0.5, -0.25]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        writer
            .add_tensor("mm.0.weight", vec![4, 2], DType::F32, w_bytes)
            .unwrap();
        let mut f = std::fs::File::create(&mmproj_path).unwrap();
        writer.write_to(&mut f).unwrap();

        assert_eq!(discover_mmproj_path(&model_path), Some(mmproj_path));

        let service = InferenceService::new(&tmp);
        let tiny_png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
        let resp = service
            .chat(&ChatCompletionRequest {
                model: "vlm-stub".to_owned(),
                messages: vec![ChatMessage {
                    role: "user".to_owned(),
                    content: "describe".to_owned(),
                    content_parts: Some(vec![
                        ContentPart::Text {
                            text: "describe".to_owned(),
                        },
                        ContentPart::ImageUrl {
                            image_url: crate::dto::ImageUrl {
                                url: format!("data:image/png;base64,{tiny_png_b64}"),
                                detail: None,
                            },
                        },
                    ]),
                    tool_calls: None,
                    tool_call_id: None,
                }],
                stream: None,
                temperature: Some(0.0),
                top_p: None,
                top_k: None,
                repetition_penalty: None,
                stop: None,
                max_tokens: Some(4),
                seed: Some(1),
                tools: None,
                tool_choice: None,
            })
            .unwrap();
        assert_eq!(resp.choices.len(), 1);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn rerank_uses_ivf_for_large_document_batches() {
        let tmp = std::env::temp_dir().join(format!("quarrel-rerank-ivf-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(tmp.join("tiny-rerank.gguf"), b"GGUF").unwrap();

        let service = InferenceService::new(&tmp);
        let mut docs: Vec<String> = (0..79).map(|i| format!("unrelated item {i}")).collect();
        docs.insert(42, "exact rust tensor kernel match".to_owned());
        let resp = service
            .rerank(&RerankRequest {
                model: "tiny-rerank".to_owned(),
                query: "exact rust tensor kernel match".to_owned(),
                documents: docs,
                top_n: Some(5),
            })
            .unwrap();
        assert_eq!(resp.results.len(), 5);
        assert_eq!(resp.results[0].index, 42);
        assert!(resp.results[0].relevance_score > 0.99);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
