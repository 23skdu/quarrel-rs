//! Cached worker pool for native GGUF inference (`quarrel-runtime`) with optional CUDA offload.
//!
//! Each real GGUF file opened through [`NativeRuntimePool`] gets a dedicated background worker
//! thread that owns the mmap-backed [`quarrel_runtime::Model`], its [`quarrel_runtime::Tokenizer`],
//! and either a warm GPU-resident [`quarrel_runtime::GpuForwardPass`] (when compiled with
//! `--features cuda` and enabled in [`NativeRuntimeConfig`]) or a CPU
//! [`quarrel_runtime::InferenceSession`].
//!
//! Keeping weights resident on a dedicated worker thread avoids self-referential `unsafe`
//! lifetimes, serialises CUDA stream access without holding mutexes across `.await` points, and
//! ensures tiny dummy `.gguf` contract-test stubs fail [`Model::open`] cleanly and fall back to
//! `ReferenceBackend` without spawning threads or touching VRAM.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock, mpsc},
};

use quarrel_engine::grammar::{Grammar, TokenAlphabet};
use quarrel_engine::scheduler::SchedulerConfig;
use quarrel_runtime::{
    BatchGenerationRequest, ChatMessage as RuntimeChatMessage, GenerationOptions, InferenceSession,
    Model, Tokenizer, generate_continuous_batch, generate_speculative, generate_stream,
};
use tokio::sync::mpsc as tokio_mpsc;
use tracing::{info, warn};

use crate::error::ApiError;

/// Configuration controlling how [`NativeRuntimePool`] executes real GGUF models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeRuntimeConfig {
    /// Whether to offload transformer layers to CUDA when built with `--features cuda`.
    pub use_cuda: bool,
    /// Optional explicit `-ngl` layer count; `None` offloads every layer when `use_cuda` is true.
    pub gpu_layers: Option<usize>,
}

#[allow(clippy::derivable_impls)]
impl Default for NativeRuntimeConfig {
    fn default() -> Self {
        Self {
            use_cuda: cfg!(feature = "cuda"),
            gpu_layers: None,
        }
    }
}

/// Prompt representation passed into a native GGUF worker.
#[derive(Debug, Clone)]
pub(crate) enum NativeInput {
    /// Structured chat conversation formatted via the model's native chat template.
    Chat(Vec<RuntimeChatMessage>),
    /// Raw text prompt (used by `/v1/completions`).
    RawPrompt(String),
    /// Pre-tokenized prompt token IDs (used by Arrow Flight `/quarrel/v1/generate`).
    TokenIds(Vec<u32>),
}

/// Completed non-streaming generation from a native GGUF model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NativeGeneration {
    /// Decoded assistant output (already truncated at the first matching stop sequence).
    pub text: String,
    /// Generated token IDs before string stop truncation.
    pub token_ids: Vec<u32>,
    /// Number of encoded prompt tokens.
    pub prompt_tokens: u32,
    /// Number of generated tokens emitted by the model.
    pub completion_tokens: u32,
    /// OpenAI/Ollama finish reason (`"stop"` or `"length"`).
    pub finish_reason: &'static str,
}

/// Incremental event produced during live streaming generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum NativeStreamItem {
    /// Incremental UTF-8 text chunk emitted immediately upon token decode.
    Delta(String),
    /// Terminal event carrying exact token usage and finish reason.
    Done {
        /// Number of encoded prompt tokens.
        prompt_tokens: u32,
        /// Number of generated tokens emitted by the model.
        completion_tokens: u32,
        /// OpenAI/Ollama finish reason (`"stop"` or `"length"`).
        finish_reason: &'static str,
    },
    /// Runtime error encountered mid-generation.
    Error(String),
}

type WorkerCell = Arc<OnceLock<Option<ModelWorker>>>;

/// Pool of warm native GGUF workers keyed by resolved model path.
#[derive(Debug, Clone)]
pub(crate) struct NativeRuntimePool {
    config: NativeRuntimeConfig,
    draft_model: Option<PathBuf>,
    entries: Arc<Mutex<HashMap<PathBuf, WorkerCell>>>,
}

#[derive(Debug, Clone)]
struct ModelWorker {
    tx: mpsc::Sender<WorkerJob>,
    vram_bytes: u64,
}

/// Completed grammar-constrained generation from a native GGUF model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NativeGrammarGeneration {
    pub text: String,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub accepting: bool,
}

enum WorkerJob {
    Complete {
        input: NativeInput,
        options: GenerationOptions,
        stops: Vec<String>,
        reply: mpsc::SyncSender<Result<NativeGeneration, ApiError>>,
    },
    Stream {
        input: NativeInput,
        options: GenerationOptions,
        stops: Vec<String>,
        events: tokio_mpsc::Sender<NativeStreamItem>,
    },
    Grammar {
        input: NativeInput,
        grammar: Grammar,
        options: GenerationOptions,
        reply: mpsc::SyncSender<Result<NativeGrammarGeneration, ApiError>>,
    },
    Batch {
        inputs: Vec<(NativeInput, GenerationOptions)>,
        scheduler_config: SchedulerConfig,
        reply: mpsc::SyncSender<Result<Vec<NativeGeneration>, ApiError>>,
    },
    Speculative {
        draft_path: PathBuf,
        input: NativeInput,
        options: GenerationOptions,
        draft_len: usize,
        reply: mpsc::SyncSender<Result<NativeGeneration, ApiError>>,
    },
}

enum ActiveSession<'a> {
    #[cfg(feature = "cuda")]
    Gpu(Box<quarrel_runtime::GpuForwardPass<'a>>),
    Cpu(InferenceSession<'a>),
}

impl NativeRuntimePool {
    /// Creates an empty worker pool; no threads or GPU allocations occur until a real GGUF runs.
    #[must_use]
    pub fn new(config: NativeRuntimeConfig) -> Self {
        Self {
            config,
            draft_model: None,
            entries: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Configures an optional draft GGUF model path for speculative decoding.
    #[must_use]
    pub fn with_draft_model(mut self, draft_path: PathBuf) -> Self {
        self.draft_model = Some(draft_path);
        self
    }

    /// Returns the configured draft model path, if any.
    #[must_use]
    pub fn draft_model(&self) -> Option<&Path> {
        self.draft_model.as_deref()
    }

    /// Runs a non-streaming generation if `path` is a real GGUF supported by `quarrel-runtime`.
    ///
    /// Returns `Ok(None)` when `path` is a tiny contract-test stub or unsupported GGUF so the
    /// caller can fall back to `ReferenceBackend`.
    pub fn generate(
        &self,
        path: &Path,
        input: NativeInput,
        options: GenerationOptions,
        stops: Vec<String>,
    ) -> Result<Option<NativeGeneration>, ApiError> {
        let Some(worker) = self.worker_for(path) else {
            return Ok(None);
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        worker
            .tx
            .send(WorkerJob::Complete {
                input,
                options,
                stops,
                reply: reply_tx,
            })
            .map_err(|_| ApiError::Engine("native inference worker stopped".to_owned()))?;
        let generation = reply_rx
            .recv()
            .map_err(|_| ApiError::Engine("native inference worker disconnected".to_owned()))??;
        Ok(Some(generation))
    }

    /// Starts a live token-by-token streaming generation if `path` is a real supported GGUF.
    ///
    /// Returns `Ok(None)` when `path` falls back to `ReferenceBackend`.
    pub fn generate_stream(
        &self,
        path: &Path,
        input: NativeInput,
        options: GenerationOptions,
        stops: Vec<String>,
    ) -> Result<Option<tokio_mpsc::Receiver<NativeStreamItem>>, ApiError> {
        let Some(worker) = self.worker_for(path) else {
            return Ok(None);
        };
        let (events_tx, events_rx) = tokio_mpsc::channel(32);
        worker
            .tx
            .send(WorkerJob::Stream {
                input,
                options,
                stops,
                events: events_tx,
            })
            .map_err(|_| ApiError::Engine("native inference worker stopped".to_owned()))?;
        Ok(Some(events_rx))
    }

    /// Runs a grammar-constrained generation if `path` is a real GGUF supported by `quarrel-runtime`.
    ///
    /// Returns `Ok(None)` when `path` is a tiny contract-test stub or unsupported GGUF so the
    /// caller can fall back to `ReferenceBackend`.
    pub fn generate_with_grammar(
        &self,
        path: &Path,
        input: NativeInput,
        grammar: Grammar,
        options: GenerationOptions,
    ) -> Result<Option<NativeGrammarGeneration>, ApiError> {
        let Some(worker) = self.worker_for(path) else {
            return Ok(None);
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        worker
            .tx
            .send(WorkerJob::Grammar {
                input,
                grammar,
                options,
                reply: reply_tx,
            })
            .map_err(|_| ApiError::Engine("native inference worker stopped".to_owned()))?;
        let generation = reply_rx
            .recv()
            .map_err(|_| ApiError::Engine("native inference worker disconnected".to_owned()))??;
        Ok(Some(generation))
    }

    /// Runs a batch of generations concurrently using `quarrel-engine`'s continuous batching
    /// scheduler and paged KV cache when `path` is a real GGUF supported by `quarrel-runtime`.
    ///
    /// Returns `Ok(None)` when `path` falls back to `ReferenceBackend`.
    pub fn generate_batch(
        &self,
        path: &Path,
        inputs: Vec<(NativeInput, GenerationOptions)>,
        scheduler_config: SchedulerConfig,
    ) -> Result<Option<Vec<NativeGeneration>>, ApiError> {
        let Some(worker) = self.worker_for(path) else {
            return Ok(None);
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        worker
            .tx
            .send(WorkerJob::Batch {
                inputs,
                scheduler_config,
                reply: reply_tx,
            })
            .map_err(|_| ApiError::Engine("native inference worker stopped".to_owned()))?;
        let generations = reply_rx
            .recv()
            .map_err(|_| ApiError::Engine("native inference worker disconnected".to_owned()))??;
        Ok(Some(generations))
    }

    /// Runs speculative decoding against `draft_path` when `path` is a real GGUF supported by
    /// `quarrel-runtime`.
    ///
    /// Returns `Ok(None)` when `path` falls back to `ReferenceBackend`.
    pub fn generate_speculative(
        &self,
        path: &Path,
        draft_path: &Path,
        input: NativeInput,
        options: GenerationOptions,
        draft_len: usize,
    ) -> Result<Option<NativeGeneration>, ApiError> {
        let Some(worker) = self.worker_for(path) else {
            return Ok(None);
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        worker
            .tx
            .send(WorkerJob::Speculative {
                draft_path: draft_path.to_path_buf(),
                input,
                options,
                draft_len,
                reply: reply_tx,
            })
            .map_err(|_| ApiError::Engine("native inference worker stopped".to_owned()))?;
        let generation = reply_rx
            .recv()
            .map_err(|_| ApiError::Engine("native inference worker disconnected".to_owned()))??;
        Ok(Some(generation))
    }

    /// Reports approximate VRAM bytes held for a loaded model (`0` if unloaded or CPU-only).
    #[must_use]
    pub fn loaded_vram_bytes(&self, path: &Path) -> u64 {
        let Ok(guard) = self.entries.lock() else {
            return 0;
        };
        guard
            .get(path)
            .and_then(|cell| cell.get())
            .and_then(|worker| worker.as_ref())
            .map_or(0, |worker| worker.vram_bytes)
    }

    /// Evicts any cached worker for `path` (for example after `/api/delete`).
    pub fn evict(&self, path: &Path) {
        if let Ok(mut guard) = self.entries.lock() {
            guard.remove(path);
        }
    }

    fn worker_for(&self, path: &Path) -> Option<ModelWorker> {
        let cell = {
            let mut guard = self.entries.lock().ok()?;
            guard
                .entry(path.to_path_buf())
                .or_insert_with(|| Arc::new(OnceLock::new()))
                .clone()
        };
        cell.get_or_init(|| spawn_worker(path, self.config)).clone()
    }
}

fn spawn_worker(path: &Path, config: NativeRuntimeConfig) -> Option<ModelWorker> {
    let load_started = std::time::Instant::now();
    let weights_bytes = std::fs::metadata(path).map_or(0, |meta| meta.len());
    let model = match Model::open(path) {
        Ok(model) => model,
        Err(error) => {
            tracing::debug!(
                path = %path.display(),
                %error,
                "falling back to ReferenceBackend for non-runtime GGUF"
            );
            return None;
        }
    };
    let tokenizer = match Tokenizer::from_header(model.header()) {
        Ok(tokenizer) => tokenizer,
        Err(error) => {
            warn!(
                path = %path.display(),
                %error,
                "GGUF tokenizer unsupported by native runtime; falling back to ReferenceBackend"
            );
            return None;
        }
    };

    let (tx, rx) = mpsc::channel::<WorkerJob>();
    let (ready_tx, ready_rx) = mpsc::sync_channel::<u64>(1);
    let model_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_owned();
    let thread_name = format!("quarrel-native-{}", &model_name[..model_name.len().min(24)]);

    let spawn_result = std::thread::Builder::new()
        .name(thread_name)
        .spawn(move || {
            let (mut session, vram_bytes, gpu_layers, cpu_layers, kv_capacity) =
                init_session(&model, config, &model_name);
            let load_elapsed = load_started.elapsed();
            metrics::histogram!(
                quarrel_observability::metrics::MODEL_LOAD_DURATION,
                "model" => model_name.clone()
            )
            .record(load_elapsed.as_secs_f64());
            metrics::gauge!(
                quarrel_observability::metrics::MODEL_WEIGHTS_BYTES,
                "model" => model_name.clone()
            )
            .set(weights_bytes as f64);
            metrics::gauge!(
                quarrel_observability::metrics::GPU_LAYERS_ACTIVE,
                "model" => model_name.clone()
            )
            .set(gpu_layers as f64);
            metrics::gauge!(
                quarrel_observability::metrics::CPU_LAYERS_ACTIVE,
                "model" => model_name.clone()
            )
            .set(cpu_layers as f64);
            metrics::gauge!(
                quarrel_observability::metrics::KV_CACHE_BLOCKS_CAPACITY,
                "model" => model_name.clone(),
                "pool" => "native"
            )
            .set(kv_capacity as f64);
            let _ = ready_tx.send(vram_bytes);
            let mut grammar_alphabet: Option<TokenAlphabet> = None;
            while let Ok(job) = rx.recv() {
                match job {
                    WorkerJob::Complete {
                        input,
                        options,
                        stops,
                        reply,
                    } => {
                        let result = run_complete(
                            &mut session,
                            &tokenizer,
                            &model_name,
                            &input,
                            &options,
                            &stops,
                        );
                        let _ = reply.send(result);
                    }
                    WorkerJob::Stream {
                        input,
                        options,
                        stops,
                        events,
                    } => {
                        run_stream(
                            &mut session,
                            &tokenizer,
                            &model_name,
                            &input,
                            &options,
                            &stops,
                            &events,
                        );
                    }
                    WorkerJob::Grammar {
                        input,
                        grammar,
                        options,
                        reply,
                    } => {
                        let result = run_grammar(
                            &mut session,
                            &tokenizer,
                            &mut grammar_alphabet,
                            &model_name,
                            &input,
                            &grammar,
                            &options,
                        );
                        let _ = reply.send(result);
                    }
                    WorkerJob::Batch {
                        inputs,
                        scheduler_config,
                        reply,
                    } => {
                        let result =
                            run_batch(&model, &tokenizer, &model_name, &inputs, scheduler_config);
                        let _ = reply.send(result);
                    }
                    WorkerJob::Speculative {
                        draft_path,
                        input,
                        options,
                        draft_len,
                        reply,
                    } => {
                        let result = run_speculative(
                            &model,
                            &tokenizer,
                            &model_name,
                            &draft_path,
                            &input,
                            &options,
                            draft_len,
                        );
                        let _ = reply.send(result);
                    }
                }
            }
        });

    if let Err(error) = spawn_result {
        warn!(path = %path.display(), %error, "failed to spawn native inference worker");
        return None;
    }

    let vram_bytes = ready_rx.recv().unwrap_or(0);
    Some(ModelWorker { tx, vram_bytes })
}

#[cfg(feature = "cuda")]
fn init_session<'a>(
    model: &'a Model,
    config: NativeRuntimeConfig,
    model_name: &str,
) -> (ActiveSession<'a>, u64, usize, usize, usize) {
    let total_layers = model.config().block_count;
    if config.use_cuda {
        let ngl = config.gpu_layers.unwrap_or(total_layers);
        let offload_started = std::time::Instant::now();
        match quarrel_runtime::GpuForwardPass::with_gpu_layers(model, ngl) {
            Ok(gpu) => {
                let offload_elapsed = offload_started.elapsed();
                let vram = gpu.vram_allocated_bytes();
                let gpu_layers = gpu.offload_plan().gpu_layers();
                let cpu_layers = gpu.offload_plan().cpu_layers();
                let kv_capacity = model.config().context_length.min(4096);
                if gpu_layers > 0 {
                    metrics::counter!(
                        quarrel_observability::metrics::LAYER_OFFLOAD_TRANSFERS,
                        "direction" => "host_to_device"
                    )
                    .increment(gpu_layers as u64);
                    metrics::histogram!(
                        quarrel_observability::metrics::LAYER_OFFLOAD_DURATION,
                        "direction" => "host_to_device"
                    )
                    .record(offload_elapsed.as_secs_f64());
                }
                info!(
                    model = model_name,
                    gpu_layers,
                    cpu_layers,
                    vram_bytes = vram,
                    "loaded native GGUF model on CUDA"
                );
                return (
                    ActiveSession::Gpu(Box::new(gpu)),
                    vram,
                    gpu_layers,
                    cpu_layers,
                    kv_capacity,
                );
            }
            Err(error) => {
                warn!(
                    model = model_name,
                    %error,
                    "CUDA initialization failed; falling back to CPU native runtime"
                );
            }
        }
    }
    info!(model = model_name, "loaded native GGUF model on CPU");
    (
        ActiveSession::Cpu(InferenceSession::new(model)),
        0,
        0,
        total_layers,
        model.config().context_length,
    )
}

#[cfg(not(feature = "cuda"))]
fn init_session<'a>(
    model: &'a Model,
    _config: NativeRuntimeConfig,
    model_name: &str,
) -> (ActiveSession<'a>, u64, usize, usize, usize) {
    let total_layers = model.config().block_count;
    info!(model = model_name, "loaded native GGUF model on CPU");
    (
        ActiveSession::Cpu(InferenceSession::new(model)),
        0,
        0,
        total_layers,
        model.config().context_length,
    )
}

fn encode_input(tokenizer: &Tokenizer, input: &NativeInput) -> Result<Vec<u32>, ApiError> {
    let tokens = match input {
        NativeInput::Chat(messages) => tokenizer
            .encode_chat(messages)
            .map_err(|error| ApiError::Engine(error.to_string()))?,
        NativeInput::RawPrompt(prompt) => {
            let mut ids = Vec::new();
            if tokenizer.adds_bos() || tokenizer.bos_id() != 0 {
                ids.push(tokenizer.bos_id());
            }
            ids.extend_from_slice(
                &tokenizer
                    .encode(prompt, true)
                    .map_err(|error| ApiError::Engine(error.to_string()))?,
            );
            ids
        }
        NativeInput::TokenIds(ids) => ids.clone(),
    };
    if tokens.is_empty() {
        return Err(ApiError::BadRequest(
            "prompt must tokenize to at least one token".to_owned(),
        ));
    }
    Ok(tokens)
}

fn run_session_stream<F>(
    session: &mut ActiveSession<'_>,
    prompt: &[u32],
    options: &GenerationOptions,
    on_token: F,
) -> Result<Vec<u32>, ApiError>
where
    F: FnMut(u32) -> bool,
{
    let result = match session {
        #[cfg(feature = "cuda")]
        ActiveSession::Gpu(gpu) => {
            quarrel_runtime::generate_gpu_stream(gpu, prompt, options, on_token)
        }
        ActiveSession::Cpu(cpu) => generate_stream(cpu, prompt, options, on_token),
    };
    result.map_err(|error| ApiError::Engine(error.to_string()))
}

fn run_complete(
    session: &mut ActiveSession<'_>,
    tokenizer: &Tokenizer,
    model_name: &str,
    input: &NativeInput,
    options: &GenerationOptions,
    stops: &[String],
) -> Result<NativeGeneration, ApiError> {
    let started = std::time::Instant::now();
    let prompt_ids = encode_input(tokenizer, input)?;
    let prompt_tokens = prompt_ids.len() as u32;
    let active_stops: Vec<&str> = stops
        .iter()
        .map(String::as_str)
        .filter(|s| !s.is_empty())
        .collect();
    let mut generated_ids = Vec::with_capacity(options.max_new_tokens);
    let mut stopped_by_string = false;
    let mut first_token_at: Option<std::time::Instant> = None;

    let _ = run_session_stream(session, &prompt_ids, options, |token| {
        if first_token_at.is_none() {
            first_token_at = Some(std::time::Instant::now());
        }
        generated_ids.push(token);
        if active_stops.is_empty() {
            return true;
        }
        let decoded = tokenizer.decode(&generated_ids);
        if earliest_stop(&decoded, &active_stops).is_some() {
            stopped_by_string = true;
            return false;
        }
        true
    })?;

    let mut text = tokenizer.decode(&generated_ids);
    if let Some(stop_idx) = earliest_stop(&text, &active_stops) {
        text.truncate(stop_idx);
        stopped_by_string = true;
    }
    let finish_reason = if stopped_by_string || generated_ids.len() < options.max_new_tokens {
        "stop"
    } else {
        "length"
    };
    record_native_inference_metrics(
        model_name,
        prompt_tokens,
        generated_ids.len() as u32,
        started,
        first_token_at,
        stopped_by_string,
    );
    Ok(NativeGeneration {
        text,
        token_ids: generated_ids.clone(),
        prompt_tokens,
        completion_tokens: generated_ids.len() as u32,
        finish_reason,
    })
}

fn tokenizer_alphabet(tokenizer: &Tokenizer) -> TokenAlphabet {
    let entries = (0..tokenizer.len()).filter_map(|id| {
        let tid = i32::try_from(id).ok()?;
        let text = tokenizer.decode(&[id as u32]);
        if text.is_empty() || text.contains('\u{FFFD}') {
            None
        } else {
            Some((tid, Some(text)))
        }
    });
    TokenAlphabet::from_entries(entries)
}

fn run_grammar(
    session: &mut ActiveSession<'_>,
    tokenizer: &Tokenizer,
    alphabet: &mut Option<TokenAlphabet>,
    model_name: &str,
    input: &NativeInput,
    grammar: &Grammar,
    options: &GenerationOptions,
) -> Result<NativeGrammarGeneration, ApiError> {
    let started = std::time::Instant::now();
    let prompt_ids = encode_input(tokenizer, input)?;
    let prompt_tokens = prompt_ids.len() as u32;
    let alphabet_ref = alphabet.get_or_insert_with(|| tokenizer_alphabet(tokenizer));
    let output = match session {
        #[cfg(feature = "cuda")]
        ActiveSession::Gpu(gpu) => quarrel_runtime::generate_gpu_with_grammar(
            gpu,
            &prompt_ids,
            grammar,
            alphabet_ref,
            options,
        ),
        ActiveSession::Cpu(cpu) => {
            quarrel_runtime::generate_with_grammar(cpu, &prompt_ids, grammar, alphabet_ref, options)
        }
    }
    .map_err(|error| ApiError::Engine(error.to_string()))?;
    let token_ids: Vec<u32> = output.tokens.iter().map(|t| t.id as u32).collect();
    let text = tokenizer.decode(&token_ids);
    record_native_inference_metrics(
        model_name,
        prompt_tokens,
        token_ids.len() as u32,
        started,
        None,
        output.accepting,
    );
    Ok(NativeGrammarGeneration {
        text,
        prompt_tokens,
        completion_tokens: token_ids.len() as u32,
        accepting: output.accepting,
    })
}

fn run_batch(
    model: &Model,
    tokenizer: &Tokenizer,
    model_name: &str,
    inputs: &[(NativeInput, GenerationOptions)],
    scheduler_config: SchedulerConfig,
) -> Result<Vec<NativeGeneration>, ApiError> {
    let started = std::time::Instant::now();
    let mut batch_reqs = Vec::with_capacity(inputs.len());
    let mut prompt_counts = Vec::with_capacity(inputs.len());
    for (input, options) in inputs {
        let prompt_ids = encode_input(tokenizer, input)?;
        prompt_counts.push(prompt_ids.len() as u32);
        batch_reqs.push(BatchGenerationRequest {
            prompt: prompt_ids,
            options: options.clone(),
        });
    }
    let outputs = generate_continuous_batch(model, &batch_reqs, scheduler_config)
        .map_err(|error| ApiError::Engine(error.to_string()))?;
    let mut results = Vec::with_capacity(outputs.len());
    for ((token_ids, prompt_tokens), (_, options)) in
        outputs.into_iter().zip(prompt_counts).zip(inputs.iter())
    {
        let text = tokenizer.decode(&token_ids);
        let completion_tokens = token_ids.len() as u32;
        let finish_reason = if token_ids.len() < options.max_new_tokens {
            "stop"
        } else {
            "length"
        };
        record_native_inference_metrics(
            model_name,
            prompt_tokens,
            completion_tokens,
            started,
            None,
            false,
        );
        results.push(NativeGeneration {
            text,
            token_ids,
            prompt_tokens,
            completion_tokens,
            finish_reason,
        });
    }
    Ok(results)
}

fn run_speculative(
    model: &Model,
    tokenizer: &Tokenizer,
    model_name: &str,
    draft_path: &Path,
    input: &NativeInput,
    options: &GenerationOptions,
    draft_len: usize,
) -> Result<NativeGeneration, ApiError> {
    let started = std::time::Instant::now();
    let draft_model = Model::open(draft_path).map_err(|e| ApiError::Engine(e.to_string()))?;
    let prompt_ids = encode_input(tokenizer, input)?;
    let prompt_tokens = prompt_ids.len() as u32;
    let token_ids = generate_speculative(model, &draft_model, &prompt_ids, options, draft_len)
        .map_err(|e| ApiError::Engine(e.to_string()))?;
    let text = tokenizer.decode(&token_ids);
    let completion_tokens = token_ids.len() as u32;
    let finish_reason = if token_ids.len() < options.max_new_tokens {
        "stop"
    } else {
        "length"
    };
    record_native_inference_metrics(
        model_name,
        prompt_tokens,
        completion_tokens,
        started,
        None,
        false,
    );
    Ok(NativeGeneration {
        text,
        token_ids,
        prompt_tokens,
        completion_tokens,
        finish_reason,
    })
}

fn run_stream(
    session: &mut ActiveSession<'_>,
    tokenizer: &Tokenizer,
    model_name: &str,
    input: &NativeInput,
    options: &GenerationOptions,
    stops: &[String],
    events: &tokio_mpsc::Sender<NativeStreamItem>,
) {
    let started = std::time::Instant::now();
    let prompt_ids = match encode_input(tokenizer, input) {
        Ok(ids) => ids,
        Err(error) => {
            let _ = events.blocking_send(NativeStreamItem::Error(error.to_string()));
            return;
        }
    };
    let prompt_tokens = prompt_ids.len() as u32;
    let active_stops: Vec<&str> = stops
        .iter()
        .map(String::as_str)
        .filter(|s| !s.is_empty())
        .collect();
    let max_stop_bytes = active_stops.iter().map(|s| s.len()).max().unwrap_or(0);

    let mut generated_ids = Vec::with_capacity(options.max_new_tokens);
    let mut emitted_len = 0usize;
    let mut stopped_by_string = false;
    let mut client_closed = false;
    let mut first_token_at: Option<std::time::Instant> = None;

    let run_result = run_session_stream(session, &prompt_ids, options, |token| {
        if first_token_at.is_none() {
            first_token_at = Some(std::time::Instant::now());
        }
        generated_ids.push(token);
        let decoded = tokenizer.decode(&generated_ids);
        if let Some(stop_idx) = earliest_stop(&decoded, &active_stops) {
            if stop_idx > emitted_len {
                let piece = decoded[emitted_len..stop_idx].to_owned();
                if events
                    .blocking_send(NativeStreamItem::Delta(piece))
                    .is_err()
                {
                    client_closed = true;
                    return false;
                }
                emitted_len = stop_idx;
            }
            stopped_by_string = true;
            return false;
        }

        let safe_end = safe_emit_end(&decoded, max_stop_bytes);
        if safe_end > emitted_len {
            let piece = decoded[emitted_len..safe_end].to_owned();
            if events
                .blocking_send(NativeStreamItem::Delta(piece))
                .is_err()
            {
                client_closed = true;
                return false;
            }
            emitted_len = safe_end;
        }
        true
    });

    if client_closed {
        record_native_inference_metrics(
            model_name,
            prompt_tokens,
            generated_ids.len() as u32,
            started,
            first_token_at,
            stopped_by_string,
        );
        return;
    }

    if let Err(error) = run_result {
        metrics::counter!(
            quarrel_observability::metrics::ENGINE_ERRORS,
            "code" => "native_runtime_error"
        )
        .increment(1);
        let _ = events.blocking_send(NativeStreamItem::Error(error.to_string()));
        return;
    }

    let decoded = tokenizer.decode(&generated_ids);
    let final_end = earliest_stop(&decoded, &active_stops).unwrap_or(decoded.len());
    if final_end < decoded.len() {
        stopped_by_string = true;
    }
    if final_end > emitted_len {
        let tail = decoded[emitted_len..final_end].to_owned();
        if events.blocking_send(NativeStreamItem::Delta(tail)).is_err() {
            return;
        }
    }

    let finish_reason = if stopped_by_string || generated_ids.len() < options.max_new_tokens {
        "stop"
    } else {
        "length"
    };
    record_native_inference_metrics(
        model_name,
        prompt_tokens,
        generated_ids.len() as u32,
        started,
        first_token_at,
        stopped_by_string,
    );
    let _ = events.blocking_send(NativeStreamItem::Done {
        prompt_tokens,
        completion_tokens: generated_ids.len() as u32,
        finish_reason,
    });
}

fn record_native_inference_metrics(
    model_name: &str,
    prompt_tokens: u32,
    completion_tokens: u32,
    started: std::time::Instant,
    first_token_at: Option<std::time::Instant>,
    stopped_by_string: bool,
) {
    let total = started.elapsed();
    let ttft = first_token_at.map_or(total, |ts| ts.saturating_duration_since(started));
    let model = model_name.to_owned();
    if prompt_tokens > 0 {
        metrics::counter!(
            quarrel_observability::metrics::INFERENCE_TOKENS,
            "model" => model.clone(),
            "operation" => "prefill"
        )
        .increment(u64::from(prompt_tokens));
    }
    if completion_tokens > 0 {
        metrics::counter!(
            quarrel_observability::metrics::INFERENCE_TOKENS,
            "model" => model.clone(),
            "operation" => "decode"
        )
        .increment(u64::from(completion_tokens));
        let decode_secs = total
            .saturating_sub(ttft)
            .as_secs_f64()
            .max(total.as_secs_f64().max(1e-6));
        metrics::gauge!(
            quarrel_observability::metrics::DECODE_TOKENS_PER_SECOND,
            "model" => model.clone()
        )
        .set(f64::from(completion_tokens) / decode_secs);
    }
    metrics::histogram!(
        quarrel_observability::metrics::INFERENCE_DURATION,
        "model" => model.clone(),
        "operation" => "total"
    )
    .record(total.as_secs_f64());
    metrics::histogram!(
        quarrel_observability::metrics::TIME_TO_FIRST_TOKEN,
        "model" => model.clone()
    )
    .record(ttft.as_secs_f64());
    let kv_tokens = u64::from(prompt_tokens) + u64::from(completion_tokens);
    metrics::gauge!(
        quarrel_observability::metrics::KV_CACHE_BLOCKS_USED,
        "model" => model.clone(),
        "pool" => "native"
    )
    .set(kv_tokens as f64);
    metrics::counter!(
        quarrel_observability::metrics::KV_CACHE_LOOKUPS,
        "model" => model.clone(),
        "pool" => "native"
    )
    .increment(1);
    if stopped_by_string {
        metrics::counter!(
            quarrel_observability::metrics::SAMPLING_REJECTIONS,
            "model" => model,
            "reason" => "stop_sequence"
        )
        .increment(1);
    }
}

fn earliest_stop(text: &str, stops: &[&str]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for needle in stops {
        if let Some(idx) = text.find(needle) {
            best = Some(best.map_or(idx, |prev| prev.min(idx)));
        }
    }
    best
}

fn safe_emit_end(decoded: &str, max_stop_bytes: usize) -> usize {
    let mut end = decoded.len();
    // Do not flush trailing UTF-8 replacement characters that may complete on the next byte token.
    while decoded[..end].ends_with('\u{FFFD}') {
        end -= '\u{FFFD}'.len_utf8();
    }
    // Hold back a tail guard when stop strings are configured so a partial stop is never leaked.
    if max_stop_bytes > 1 {
        let mut guarded = end.saturating_sub(max_stop_bytes - 1);
        while guarded > 0 && !decoded.is_char_boundary(guarded) {
            guarded -= 1;
        }
        end = guarded;
    }
    end
}

#[cfg(test)]
mod tests {
    use super::*;
    use quarrel_gguf::{DType, GgufVersion, GgufWriter, MetadataValue};
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "quarrel-api-native-{tag}-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * 4);
        for &v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn det_weights(seed: usize, rows: usize, cols: usize) -> Vec<f32> {
        (0..rows * cols)
            .map(|i| (((i + seed * 17) % 19) as f32 - 9.0) * 0.04)
            .collect()
    }

    fn write_tiny_spm_gguf(path: &Path) {
        let vocab_strings = vec![
            "<unk>".to_owned(),
            "<bos>".to_owned(),
            "<eos>".to_owned(),
            "<start_of_turn>".to_owned(),
            "<end_of_turn>".to_owned(),
            "\n".to_owned(),
            "▁user".to_owned(),
            "▁model".to_owned(),
            "▁hi".to_owned(),
            "▁alpha".to_owned(),
            "▁beta".to_owned(),
            "▁STOP".to_owned(),
            "user".to_owned(),
            "model".to_owned(),
            "hi".to_owned(),
            "▁ok".to_owned(),
        ];
        write_tiny_spm_gguf_with_vocab(path, vocab_strings);
    }

    fn write_tiny_spm_gguf_with_vocab(path: &Path, mut vocab_strings: Vec<String>) {
        let vocab = vocab_strings.len();
        let hidden = 16usize;
        let intermediate = 32usize;
        let heads = 2usize;
        let kv_heads = 2usize;
        let head_dim = 8usize;
        let qdim = heads * head_dim;
        let kdim = kv_heads * head_dim;

        let mut writer = GgufWriter::new(GgufVersion::V3);
        writer
            .set_metadata(
                "general.architecture",
                MetadataValue::String("llama".to_owned()),
            )
            .unwrap();
        writer
            .set_metadata("llama.block_count", MetadataValue::Uint32(1))
            .unwrap();
        writer
            .set_metadata(
                "llama.embedding_length",
                MetadataValue::Uint32(hidden as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                "llama.feed_forward_length",
                MetadataValue::Uint32(intermediate as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                "llama.attention.head_count",
                MetadataValue::Uint32(heads as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                "llama.attention.head_count_kv",
                MetadataValue::Uint32(kv_heads as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                "llama.attention.key_length",
                MetadataValue::Uint32(head_dim as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                "llama.attention.value_length",
                MetadataValue::Uint32(head_dim as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                "llama.rope.dimension_count",
                MetadataValue::Uint32(head_dim as u32),
            )
            .unwrap();
        writer
            .set_metadata("llama.rope.freq_base", MetadataValue::Float32(10_000.0))
            .unwrap();
        writer
            .set_metadata(
                "llama.attention.layer_norm_rms_epsilon",
                MetadataValue::Float32(1e-5),
            )
            .unwrap();
        writer
            .set_metadata("llama.context_length", MetadataValue::Uint32(64))
            .unwrap();
        writer
            .set_metadata("llama.vocab_size", MetadataValue::Uint32(vocab as u32))
            .unwrap();
        writer
            .set_metadata(
                "tokenizer.ggml.model",
                MetadataValue::String("llama".to_owned()),
            )
            .unwrap();
        let tokens = vocab_strings.drain(..).map(MetadataValue::String).collect();
        writer
            .set_metadata("tokenizer.ggml.tokens", MetadataValue::Array(tokens))
            .unwrap();
        let token_types: Vec<MetadataValue> = (0..vocab)
            .map(|i| MetadataValue::Int32(if i < 5 { 3 } else { 1 }))
            .collect();
        writer
            .set_metadata(
                "tokenizer.ggml.token_type",
                MetadataValue::Array(token_types),
            )
            .unwrap();
        writer
            .set_metadata("tokenizer.ggml.bos_token_id", MetadataValue::Uint32(1))
            .unwrap();
        writer
            .set_metadata("tokenizer.ggml.eos_token_id", MetadataValue::Uint32(2))
            .unwrap();

        let mut emb = det_weights(1, vocab, hidden);
        // Keep special tokens (0..5) low-magnitude so synthetic greedy decoding emits content tokens.
        for special in 0..5 {
            for col in 0..hidden {
                emb[special * hidden + col] = -0.5;
            }
        }
        writer
            .add_tensor(
                "token_embd.weight",
                vec![hidden as u64, vocab as u64],
                DType::F32,
                f32_bytes(&emb),
            )
            .unwrap();
        writer
            .add_tensor(
                "output_norm.weight",
                vec![hidden as u64],
                DType::F32,
                f32_bytes(&vec![1.0f32; hidden]),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.attn_norm.weight",
                vec![hidden as u64],
                DType::F32,
                f32_bytes(&vec![1.0f32; hidden]),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.ffn_norm.weight",
                vec![hidden as u64],
                DType::F32,
                f32_bytes(&vec![1.0f32; hidden]),
            )
            .unwrap();

        for (idx, (name, rows, cols)) in [
            ("attn_q.weight", qdim, hidden),
            ("attn_k.weight", kdim, hidden),
            ("attn_v.weight", kdim, hidden),
            ("attn_output.weight", hidden, qdim),
            ("ffn_gate.weight", intermediate, hidden),
            ("ffn_up.weight", intermediate, hidden),
            ("ffn_down.weight", hidden, intermediate),
        ]
        .into_iter()
        .enumerate()
        {
            writer
                .add_tensor(
                    format!("blk.0.{name}"),
                    vec![cols as u64, rows as u64],
                    DType::F32,
                    f32_bytes(&det_weights(10 + idx, rows, cols)),
                )
                .unwrap();
        }
        std::fs::write(path, writer.to_bytes().unwrap()).unwrap();
    }

    #[test]
    fn dummy_fixture_falls_back_cleanly_without_spawning_worker() {
        let dir = temp_dir("dummy");
        let stub = dir.join("stub.gguf");
        std::fs::write(&stub, b"dummy gguf fixture").unwrap();
        let pool = NativeRuntimePool::new(NativeRuntimeConfig {
            use_cuda: false,
            gpu_layers: None,
        });
        let result = pool
            .generate(
                &stub,
                NativeInput::RawPrompt("hi".to_owned()),
                GenerationOptions::default(),
                vec![],
            )
            .unwrap();
        assert!(result.is_none());
        assert_eq!(pool.loaded_vram_bytes(&stub), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn real_synthetic_gguf_generates_and_streams_consistently() {
        let dir = temp_dir("real");
        let model_path = dir.join("tiny-llama.gguf");
        write_tiny_spm_gguf(&model_path);

        let pool = NativeRuntimePool::new(NativeRuntimeConfig {
            use_cuda: false,
            gpu_layers: None,
        });
        let opts = GenerationOptions {
            max_new_tokens: 4,
            temperature: 0.0,
            stop_on_eos: false,
            ..GenerationOptions::default()
        };
        let input = NativeInput::Chat(vec![RuntimeChatMessage::new("user", "hi")]);

        let complete = pool
            .generate(&model_path, input.clone(), opts.clone(), vec![])
            .unwrap()
            .expect("synthetic GGUF must load in native runtime");
        assert!(complete.prompt_tokens > 0);
        assert_eq!(complete.completion_tokens, 4);
        assert_eq!(complete.finish_reason, "length");

        let mut rx = pool
            .generate_stream(&model_path, input, opts, vec![])
            .unwrap()
            .expect("synthetic GGUF must stream in native runtime");
        let mut streamed = String::new();
        let mut saw_done = None;
        while let Some(item) = rx.recv().await {
            match item {
                NativeStreamItem::Delta(piece) => streamed.push_str(&piece),
                NativeStreamItem::Done {
                    prompt_tokens,
                    completion_tokens,
                    finish_reason,
                } => {
                    saw_done = Some((prompt_tokens, completion_tokens, finish_reason));
                }
                NativeStreamItem::Error(err) => panic!("unexpected stream error: {err}"),
            }
        }
        assert_eq!(streamed, complete.text);
        assert_eq!(
            saw_done,
            Some((complete.prompt_tokens, complete.completion_tokens, "length"))
        );

        // Stop sequence truncation matches between complete and streaming paths.
        if let Some(first_word) = complete.text.split_whitespace().nth(1) {
            let stopped = pool
                .generate(
                    &model_path,
                    NativeInput::Chat(vec![RuntimeChatMessage::new("user", "hi")]),
                    GenerationOptions {
                        max_new_tokens: 4,
                        temperature: 0.0,
                        stop_on_eos: false,
                        ..GenerationOptions::default()
                    },
                    vec![first_word.to_owned()],
                )
                .unwrap()
                .unwrap();
            assert!(!stopped.text.contains(first_word));
            assert_eq!(stopped.finish_reason, "stop");
        }

        pool.evict(&model_path);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn inference_service_routes_real_gguf_through_native_runtime() {
        use crate::{
            ChatCompletionRequest, ChatMessage, CompletionRequest, InferenceService,
            OllamaChatMessage, OllamaChatRequest, OllamaGenerateRequest, StringOrList,
        };
        use futures::StreamExt;

        let dir = temp_dir("service");
        let model_path = dir.join("tiny-native.gguf");
        write_tiny_spm_gguf(&model_path);

        let service = InferenceService::new(&dir).with_native_config(NativeRuntimeConfig {
            use_cuda: false,
            gpu_layers: None,
        });

        let chat = service
            .chat(&ChatCompletionRequest {
                model: "tiny-native".to_owned(),
                messages: vec![ChatMessage::new("user", "hi")],
                stream: None,
                temperature: Some(0.0),
                top_p: Some(1.0),
                top_k: Some(0),
                repetition_penalty: Some(1.0),
                max_tokens: Some(4),
                seed: Some(7),
                stop: None,
                tools: None,
                tool_choice: None,
            })
            .unwrap();
        assert_eq!(chat.choices.len(), 1);
        assert!(chat.usage.prompt_tokens > 0);
        assert!(chat.usage.completion_tokens > 0);

        let completion = service
            .completion(&CompletionRequest {
                model: "tiny-native".to_owned(),
                prompt: StringOrList::Single("hi".to_owned()),
                stream: None,
                temperature: Some(0.0),
                top_p: Some(1.0),
                top_k: Some(0),
                repetition_penalty: Some(1.0),
                max_tokens: Some(3),
                seed: Some(7),
            })
            .unwrap();
        assert_eq!(completion.choices.len(), 1);
        assert!(completion.usage.completion_tokens > 0);

        let mut ollama_stream = service
            .ollama_chat_stream(&OllamaChatRequest {
                model: "tiny-native".to_owned(),
                messages: vec![OllamaChatMessage::new("user", "hi")],
                stream: Some(true),
                options: Some(crate::OllamaOptions {
                    temperature: Some(0.0),
                    num_predict: Some(4),
                    ..Default::default()
                }),
            })
            .unwrap();
        let mut combined = String::new();
        let mut saw_done = false;
        while let Some(chunk) = ollama_stream.next().await {
            let line = String::from_utf8(chunk.unwrap().to_vec()).unwrap();
            let parsed: crate::OllamaChatResponse = serde_json::from_str(line.trim()).unwrap();
            combined.push_str(&parsed.message.content);
            if parsed.done {
                saw_done = true;
                assert!(parsed.eval_count.unwrap_or(0) > 0);
            }
        }
        assert!(saw_done);
        assert_eq!(combined, chat.choices[0].message.content);

        let ollama_gen = service
            .ollama_generate(&OllamaGenerateRequest {
                model: "tiny-native".to_owned(),
                prompt: "hi".to_owned(),
                suffix: None,
                system: None,
                stream: Some(false),
                options: Some(crate::OllamaOptions {
                    temperature: Some(0.0),
                    num_predict: Some(4),
                    ..Default::default()
                }),
            })
            .unwrap();
        assert_eq!(ollama_gen.response, chat.choices[0].message.content);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn real_synthetic_gguf_tool_call_uses_grammar_pda() {
        let dir = temp_dir("tool-grammar");
        let model_path = dir.join("tiny-tool.gguf");
        let vocab_strings = vec![
            "<unk>".to_owned(),
            "<bos>".to_owned(),
            "<eos>".to_owned(),
            "<start_of_turn>".to_owned(),
            "<end_of_turn>".to_owned(),
            "\n".to_owned(),
            "▁user".to_owned(),
            "▁model".to_owned(),
            "▁hi".to_owned(),
            "{".to_owned(),
            "}".to_owned(),
            ":".to_owned(),
            ",".to_owned(),
            "\"name\"".to_owned(),
            "\"arguments\"".to_owned(),
            "\"ping\"".to_owned(),
            "\"city\"".to_owned(),
            "\"Boston\"".to_owned(),
            " ".to_owned(),
            "\"\"".to_owned(),
        ];
        write_tiny_spm_gguf_with_vocab(&model_path, vocab_strings);

        let pool = NativeRuntimePool::new(NativeRuntimeConfig {
            use_cuda: false,
            gpu_layers: None,
        });
        let grammar = Grammar::json_tool_call_with(
            "\"ping\"",
            &["\"city\"".to_owned()],
            &["\"Boston\"".to_owned()],
        );
        let opts = GenerationOptions {
            max_new_tokens: 32,
            temperature: 0.0,
            stop_on_eos: false,
            ..GenerationOptions::default()
        };
        let out = pool
            .generate_with_grammar(
                &model_path,
                NativeInput::RawPrompt("hi".to_owned()),
                grammar,
                opts,
            )
            .unwrap()
            .expect("synthetic GGUF must load in native runtime");
        assert!(out.accepting, "grammar output was: {}", out.text);
        let parsed: serde_json::Value = serde_json::from_str(&out.text).unwrap();
        assert_eq!(parsed["name"], "ping");
        assert!(parsed["arguments"].is_object(), "parsed: {parsed}");

        // Also verify InferenceService::chat with tools routes through native GGUF grammar PDA.
        let service = crate::InferenceService::new(&dir).with_native_config(NativeRuntimeConfig {
            use_cuda: false,
            gpu_layers: None,
        });
        let chat = service
            .chat(&crate::ChatCompletionRequest {
                model: "tiny-tool".to_owned(),
                messages: vec![crate::ChatMessage::new("user", "hi")],
                stream: None,
                temperature: Some(0.0),
                top_p: Some(1.0),
                top_k: Some(0),
                repetition_penalty: Some(1.0),
                stop: None,
                max_tokens: Some(32),
                seed: Some(7),
                tools: Some(vec![crate::Tool::function(crate::FunctionDefinition {
                    name: "ping".to_owned(),
                    description: Some("Ping a city".to_owned()),
                    parameters: Some(serde_json::json!({
                        "type": "object",
                        "properties": { "city": { "type": "string" } },
                        "required": ["city"]
                    })),
                })]),
                tool_choice: Some(crate::ToolChoice::Mode(crate::ToolChoiceMode::Required)),
            })
            .unwrap();
        assert_eq!(chat.choices[0].finish_reason.as_deref(), Some("tool_calls"));
        let calls = chat.choices[0].message.tool_calls.as_ref().unwrap();
        assert_eq!(calls[0].function.name, "ping");
        let args_val: serde_json::Value =
            serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert!(args_val.is_object());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn real_synthetic_gguf_continuous_batch_matches_single_requests() {
        let dir = temp_dir("batch");
        let model_path = dir.join("tiny-batch.gguf");
        write_tiny_spm_gguf(&model_path);

        let pool = NativeRuntimePool::new(NativeRuntimeConfig {
            use_cuda: false,
            gpu_layers: None,
        });
        let opts = GenerationOptions {
            max_new_tokens: 3,
            temperature: 0.0,
            stop_on_eos: false,
            ..GenerationOptions::default()
        };
        let in1 = NativeInput::RawPrompt("hi".to_owned());
        let in2 = NativeInput::RawPrompt("alpha".to_owned());
        let single1 = pool
            .generate(&model_path, in1.clone(), opts.clone(), vec![])
            .unwrap()
            .unwrap();
        let single2 = pool
            .generate(&model_path, in2.clone(), opts.clone(), vec![])
            .unwrap()
            .unwrap();
        let batched = pool
            .generate_batch(
                &model_path,
                vec![(in1, opts.clone()), (in2, opts)],
                SchedulerConfig::new(4, 2, 4, 16),
            )
            .unwrap()
            .unwrap();
        assert_eq!(batched.len(), 2);
        assert_eq!(batched[0].token_ids, single1.token_ids);
        assert_eq!(batched[1].token_ids, single2.token_ids);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn real_synthetic_gguf_speculative_matches_greedy_generation() {
        let dir = temp_dir("spec");
        let model_path = dir.join("tiny-spec.gguf");
        write_tiny_spm_gguf(&model_path);

        let pool = NativeRuntimePool::new(NativeRuntimeConfig {
            use_cuda: false,
            gpu_layers: None,
        })
        .with_draft_model(model_path.clone());
        assert_eq!(pool.draft_model(), Some(model_path.as_path()));
        let opts = GenerationOptions {
            max_new_tokens: 3,
            temperature: 0.0,
            stop_on_eos: false,
            ..GenerationOptions::default()
        };
        let input = NativeInput::RawPrompt("hi".to_owned());
        let greedy = pool
            .generate(&model_path, input.clone(), opts.clone(), vec![])
            .unwrap()
            .unwrap();
        let spec = pool
            .generate_speculative(&model_path, &model_path, input, opts, 2)
            .unwrap()
            .unwrap();
        assert_eq!(spec.token_ids, greedy.token_ids);
        assert_eq!(spec.text, greedy.text);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn safe_emit_end_guards_utf8_and_stop_prefixes() {
        assert_eq!(safe_emit_end("hello\u{FFFD}", 0), 5);
        assert_eq!(safe_emit_end("hello", 0), 5);
        assert_eq!(safe_emit_end("hello", 3), 3);
        assert_eq!(safe_emit_end("aé", 2), 1);
    }
}
