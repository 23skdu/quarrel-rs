//! Model configuration and mmap-backed tensor access for supported GGUFs.

use crate::error::RuntimeError;
use crate::lora::{LoraAdapter, LoraRegistry, LoraSet};
use quarrel_gguf::matvec::matvec_f32_values;
use quarrel_gguf::quant::{
    dequantize, dequantize_bf16, dequantize_f16, dequantize_f32, embedding_lookup,
};
use quarrel_gguf::{DType, GgufMmap};
use quarrel_gguf::{GgufHeader, MetadataValue};
use std::path::Path;
use std::sync::{Arc, RwLock};

/// RoPE coordinate convention used by a model family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeType {
    /// Rotate adjacent coordinate pairs `(0,1), (2,3), …` (llama.cpp `NORM`).
    Interleaved,
    /// Rotate the first half against the second half (llama.cpp `NEOX`).
    NeoX,
}

/// Transformer family encoded by `general.architecture`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Architecture {
    /// Llama-family models, including SmolLM2.
    Llama,
    /// Mistral models (Llama-family transformer with optional sliding window).
    Mistral,
    /// Qwen2 models (Llama-family transformer with NeoX RoPE).
    Qwen2,
    /// Qwen3 / Qwen3.5 models (Llama-family transformer with NeoX RoPE).
    Qwen35,
    /// Phi-3 models (Llama-family transformer).
    Phi3,
    /// Granite models (Llama-family transformer).
    Granite,
    /// Nvidia Nemotron models (Llama-family transformer).
    Nemotron,
    /// NVIDIA Cosmos3-Edge models.
    Cosmos3Edge,
    /// NVIDIA Alpamayo 2 Edge models.
    Alpamayo2Edge,
    /// Gemma 4 text models (treated as Gemma 3-family for now).
    Gemma4,
    /// Gemma 3 text models with q/k normalization and per-layer attention windows.
    Gemma3,
}

impl Architecture {
    /// GGUF metadata prefix used for this architecture's hyperparameters.
    #[must_use]
    pub const fn metadata_prefix(self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Mistral => "mistral",
            Self::Qwen2 => "qwen2",
            Self::Qwen35 => "qwen35",
            Self::Phi3 => "phi3",
            Self::Granite => "granite",
            Self::Nemotron => "nemotron",
            Self::Cosmos3Edge => "cosmos3_edge",
            Self::Alpamayo2Edge => "alpamayo2_edge",
            Self::Gemma4 => "gemma4",
            Self::Gemma3 => "gemma3",
        }
    }

    /// RoPE convention used by this family's GGUF weights.
    #[must_use]
    pub const fn rope_type(self) -> RopeType {
        match self {
            Self::Llama => RopeType::Interleaved,
            Self::Mistral => RopeType::Interleaved,
            Self::Qwen2 => RopeType::NeoX,
            Self::Qwen35 => RopeType::NeoX,
            Self::Phi3 => RopeType::Interleaved,
            Self::Granite => RopeType::Interleaved,
            Self::Nemotron => RopeType::Interleaved,
            Self::Cosmos3Edge => RopeType::Interleaved,
            Self::Alpamayo2Edge => RopeType::Interleaved,
            Self::Gemma4 => RopeType::NeoX,
            Self::Gemma3 => RopeType::NeoX,
        }
    }
}

/// Hyperparameters required to execute a transformer forward pass.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    /// Model family.
    pub architecture: Architecture,
    /// Number of tokenizer entries and logits.
    pub vocab_size: usize,
    /// Number of transformer blocks.
    pub block_count: usize,
    /// Residual stream width.
    pub hidden_size: usize,
    /// SwiGLU intermediate width.
    pub intermediate_size: usize,
    /// Number of query heads.
    pub head_count: usize,
    /// Number of shared key/value heads.
    pub head_count_kv: usize,
    /// Width of one key head.
    pub key_length: usize,
    /// Width of one value head.
    pub value_length: usize,
    /// Number of dimensions rotated by RoPE.
    pub rope_dimension: usize,
    /// Rotary frequency base for full-attention layers.
    pub rope_theta: f32,
    /// Rotary frequency base for Gemma 3 sliding-window layers.
    pub sliding_rope_theta: f32,
    /// RMSNorm epsilon.
    pub rms_epsilon: f32,
    /// Maximum supported context length.
    pub context_length: usize,
    /// Local attention window, when the architecture uses one.
    pub sliding_window: Option<usize>,
    /// Period of full-attention layers in Gemma 3.
    pub sliding_window_pattern: usize,
    /// Number of initial KV sink tokens retained across sliding-window wraps.
    pub attention_sinks: usize,
    /// Beginning-of-sequence token id.
    pub bos_token: u32,
    /// End-of-sequence token id.
    pub eos_token: u32,
    /// End-of-turn token id (e.g. Gemma 3 `<end_of_turn>` = 106 or ChatML `<|im_end|>`).
    pub eot_token: Option<u32>,
    /// Whether plain text prompts receive a BOS token automatically.
    pub add_bos: bool,
}

impl ModelConfig {
    /// Whether `token` terminates generation (matches either [`Self::eos_token`]
    /// or [`Self::eot_token`]).
    #[must_use]
    pub const fn is_stop_token(&self, token: u32) -> bool {
        if token == self.eos_token {
            return true;
        }
        matches!(self.eot_token, Some(eot) if token == eot)
    }
    /// Width of the concatenated query projection.
    #[must_use]
    pub const fn query_dim(&self) -> usize {
        self.head_count * self.key_length
    }

    /// Width of the concatenated key projection.
    #[must_use]
    pub const fn key_dim(&self) -> usize {
        self.head_count_kv * self.key_length
    }

    /// Width of the concatenated value projection.
    #[must_use]
    pub const fn value_dim(&self) -> usize {
        self.head_count_kv * self.value_length
    }

    /// Whether layer `index` uses full attention rather than a sliding window.
    #[must_use]
    pub const fn is_global_layer(&self, index: usize) -> bool {
        match self.architecture {
            Architecture::Llama
            | Architecture::Mistral
            | Architecture::Qwen2
            | Architecture::Qwen35
            | Architecture::Phi3
            | Architecture::Granite
            | Architecture::Nemotron
            | Architecture::Cosmos3Edge
            | Architecture::Alpamayo2Edge => true,
            Architecture::Gemma3 | Architecture::Gemma4 => {
                self.sliding_window_pattern > 0
                    && (index + 1).is_multiple_of(self.sliding_window_pattern)
            }
        }
    }

    /// Number of previous tokens visible to layer `index`.
    #[must_use]
    pub fn attention_window(&self, index: usize) -> usize {
        if self.is_global_layer(index) {
            self.context_length
        } else {
            self.sliding_window.unwrap_or(self.context_length)
        }
    }

    /// RoPE convention used by this model.
    #[must_use]
    pub const fn rope_type(&self) -> RopeType {
        self.architecture.rope_type()
    }

    /// RoPE frequency base for `index`.
    ///
    /// Gemma 3 uses a smaller base for local sliding-window layers and the
    /// global base only on its periodic full-attention layers.
    #[must_use]
    pub fn rope_theta_for_layer(&self, index: usize) -> f32 {
        if (self.architecture == Architecture::Gemma3 || self.architecture == Architecture::Gemma4)
            && !self.is_global_layer(index)
        {
            self.sliding_rope_theta
        } else {
            self.rope_theta
        }
    }

    /// Score scale passed to softmax.
    ///
    /// Gemma 3 scales its query vectors before attention and uses a score scale
    /// of one; Llama-family models scale the scores directly.
    #[must_use]
    pub fn attention_scale(&self) -> f32 {
        match self.architecture {
            Architecture::Llama
            | Architecture::Mistral
            | Architecture::Qwen2
            | Architecture::Qwen35
            | Architecture::Phi3
            | Architecture::Granite
            | Architecture::Nemotron
            | Architecture::Cosmos3Edge
            | Architecture::Alpamayo2Edge => 1.0 / (self.key_length as f32).sqrt(),
            Architecture::Gemma3 | Architecture::Gemma4 => 1.0,
        }
    }

    fn from_header(header: &GgufHeader, vocab_size: usize) -> Result<Self, RuntimeError> {
        let name = metadata_string(header, "general.architecture")?;
        let architecture = match name.as_str() {
            "llama" => Architecture::Llama,
            "mistral" => Architecture::Mistral,
            "qwen2" => Architecture::Qwen2,
            "qwen35" | "qwen3.5" | "qwen3" => Architecture::Qwen35,
            "phi3" => Architecture::Phi3,
            "granite" => Architecture::Granite,
            "nemotron" | "nemotron-h" | "nemotron_h" => Architecture::Nemotron,
            "cosmos3_edge" | "cosmos3-edge" | "cosmos3" => Architecture::Cosmos3Edge,
            "alpamayo2_edge" | "alpamayo2-edge" | "alpamayo2" | "alpamayo" => {
                Architecture::Alpamayo2Edge
            }
            "gemma4" => Architecture::Gemma4,
            "gemma3" => Architecture::Gemma3,
            other => return Err(RuntimeError::UnsupportedArchitecture(other.to_owned())),
        };
        let prefix = architecture.metadata_prefix();
        let prefix = if header
            .metadata
            .contains_key(&format!("{prefix}.embedding_length"))
        {
            prefix
        } else if architecture == Architecture::Gemma4
            && header.metadata.contains_key("gemma3.embedding_length")
        {
            "gemma3"
        } else {
            "llama"
        };
        let hidden_size = metadata_usize(header, &format!("{prefix}.embedding_length"))?;
        let key_length = optional_usize(header, &format!("{prefix}.attention.key_length"))?
            .unwrap_or_else(|| {
                hidden_size
                    / metadata_usize(header, &format!("{prefix}.attention.head_count")).unwrap_or(1)
            });
        let value_length = optional_usize(header, &format!("{prefix}.attention.value_length"))?
            .unwrap_or(key_length);
        let head_count_kv = metadata_usize(header, &format!("{prefix}.attention.head_count_kv"))?;
        let rope_dimension = optional_usize(header, &format!("{prefix}.rope.dimension_count"))?
            .unwrap_or(key_length);
        let rope_theta = metadata_f32(header, &format!("{prefix}.rope.freq_base"))
            .or_else(|_| metadata_f32(header, "rope.freq_base"))?;
        let sliding_rope_theta = optional_f32(header, "gemma3.rope.freq_base_swa")
            .or_else(|_| optional_f32(header, "rope.freq_base_swa"))?
            .unwrap_or(10_000.0);
        let sliding_window = optional_usize(header, &format!("{prefix}.attention.sliding_window"))?;
        let config = Self {
            architecture,
            vocab_size,
            block_count: metadata_usize(header, &format!("{prefix}.block_count"))?,
            hidden_size,
            intermediate_size: metadata_usize(header, &format!("{prefix}.feed_forward_length"))?,
            head_count: metadata_usize(header, &format!("{prefix}.attention.head_count"))?,
            head_count_kv,
            key_length,
            value_length,
            rope_dimension,
            rope_theta,
            sliding_rope_theta,
            rms_epsilon: metadata_f32(
                header,
                &format!("{prefix}.attention.layer_norm_rms_epsilon"),
            )?,
            context_length: metadata_usize(header, &format!("{prefix}.context_length"))?,
            sliding_window,
            sliding_window_pattern: optional_usize(header, "gemma3.sliding_window_pattern")?
                .unwrap_or(6),
            attention_sinks: optional_usize(header, &format!("{prefix}.attention.sink_tokens"))?
                .unwrap_or(0),
            bos_token: optional_u32(header, "tokenizer.ggml.bos_token_id")?.unwrap_or(0),
            eos_token: optional_u32(header, "tokenizer.ggml.eos_token_id")?.unwrap_or(0),
            eot_token: optional_u32(header, "tokenizer.ggml.eot_token_id")?
                .or_else(|| find_token_id(header, "<end_of_turn>"))
                .or_else(|| find_token_id(header, "<|im_end|>")),
            add_bos: optional_bool(header, "tokenizer.ggml.add_bos_token")?.unwrap_or(false),
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), RuntimeError> {
        if self.vocab_size == 0
            || self.block_count == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.head_count == 0
            || self.head_count_kv == 0
            || self.key_length == 0
            || self.value_length == 0
            || self.rope_dimension == 0
            || self.context_length == 0
        {
            return Err(RuntimeError::Metadata {
                key: "model geometry".to_owned(),
                reason: "all model dimensions must be non-zero".to_owned(),
            });
        }
        if let Some(window) = self.sliding_window
            && self.attention_sinks >= window
        {
            return Err(RuntimeError::Metadata {
                key: "attention.sink_tokens".to_owned(),
                reason: "sink_tokens must be smaller than sliding_window".to_owned(),
            });
        }
        if !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
            || !self.sliding_rope_theta.is_finite()
            || self.sliding_rope_theta <= 0.0
        {
            return Err(RuntimeError::Metadata {
                key: "rope.freq_base".to_owned(),
                reason: "RoPE frequency bases must be finite and positive".to_owned(),
            });
        }
        if !self.head_count.is_multiple_of(self.head_count_kv) {
            return Err(RuntimeError::Metadata {
                key: "attention.head_count_kv".to_owned(),
                reason: "query head count must be divisible by KV head count".to_owned(),
            });
        }
        if self.rope_dimension > self.key_length || !self.rope_dimension.is_multiple_of(2) {
            return Err(RuntimeError::Metadata {
                key: "rope.dimension_count".to_owned(),
                reason: "RoPE dimension must be even and no larger than key width".to_owned(),
            });
        }
        if matches!(
            self.architecture,
            Architecture::Llama
                | Architecture::Mistral
                | Architecture::Qwen2
                | Architecture::Qwen35
                | Architecture::Phi3
                | Architecture::Granite
                | Architecture::Nemotron
                | Architecture::Cosmos3Edge
                | Architecture::Alpamayo2Edge
        ) && self.key_length != self.value_length
        {
            return Err(RuntimeError::Metadata {
                key: "attention.value_length".to_owned(),
                reason: "llama models require equal key and value widths".to_owned(),
            });
        }
        Ok(())
    }
}

/// Preloaded F32 normalization vectors for every layer.
#[derive(Debug, Clone)]
pub(crate) struct LayerNorms {
    pub attn: Vec<f32>,
    pub ffn: Vec<f32>,
    pub post_attn: Option<Vec<f32>>,
    pub post_ffw: Option<Vec<f32>>,
    pub q: Option<Vec<f32>>,
    pub k: Option<Vec<f32>>,
}

/// A memory-mapped GGUF model with preloaded normalization weights.
///
/// Quantized transformer weights stay in the read-only mapping; only small
/// F32/F16 normalization vectors and tokenizer metadata are copied to the heap.
pub struct Model {
    mmap: GgufMmap,
    config: ModelConfig,
    output_norm: Vec<f32>,
    layer_norms: Vec<LayerNorms>,
    lora: Arc<RwLock<LoraRegistry>>,
}

impl Model {
    /// Open and validate a GGUF model.
    ///
    /// # Errors
    ///
    /// Returns an error when the file is not a supported GGUF, when required
    /// metadata is missing, or when normalization tensors have wrong shapes.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, RuntimeError> {
        let mmap = GgufMmap::open(path)?;
        let header = mmap.header();
        let config = ModelConfig::from_header(header, metadata_vocab_size(&mmap, header)?)?;
        let output_norm = read_f32(&mmap, "output_norm.weight", config.hidden_size)?;
        let mut layer_norms = Vec::with_capacity(config.block_count);
        for layer in 0..config.block_count {
            let prefix = format!("blk.{layer}");
            let q = if config.architecture == Architecture::Gemma3 {
                Some(read_f32(
                    &mmap,
                    &format!("{prefix}.attn_q_norm.weight"),
                    config.key_length,
                )?)
            } else {
                None
            };
            let k = if config.architecture == Architecture::Gemma3 {
                Some(read_f32(
                    &mmap,
                    &format!("{prefix}.attn_k_norm.weight"),
                    config.key_length,
                )?)
            } else {
                None
            };
            let (post_attn, post_ffw) = if config.architecture == Architecture::Gemma3 {
                (
                    Some(read_f32(
                        &mmap,
                        &format!("{prefix}.post_attention_norm.weight"),
                        config.hidden_size,
                    )?),
                    Some(read_f32(
                        &mmap,
                        &format!("{prefix}.post_ffw_norm.weight"),
                        config.hidden_size,
                    )?),
                )
            } else {
                (None, None)
            };
            layer_norms.push(LayerNorms {
                attn: read_f32(
                    &mmap,
                    &format!("{prefix}.attn_norm.weight"),
                    config.hidden_size,
                )?,
                ffn: read_f32(
                    &mmap,
                    &format!("{prefix}.ffn_norm.weight"),
                    config.hidden_size,
                )?,
                post_attn,
                post_ffw,
                q,
                k,
            });
        }
        Ok(Self {
            mmap,
            config,
            output_norm,
            layer_norms,
            lora: Arc::new(RwLock::new(LoraRegistry::default())),
        })
    }

    /// Model hyperparameters.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Parsed GGUF header, including tokenizer metadata arrays.
    #[must_use]
    pub fn header(&self) -> &GgufHeader {
        self.mmap.header()
    }

    /// Install a named set of LoRA adapters, merging each into an owned F32 weight.
    ///
    /// The base tensor is dequantized once here; subsequent forward passes use
    /// the merged buffer directly. Installing a new set under the same name
    /// replaces it atomically, and installing the first set activates it.
    ///
    /// # Errors
    ///
    /// Returns an error when a target tensor is missing or has the wrong shape,
    /// when dequantization fails, or when the registry lock is poisoned.
    pub fn install_lora(
        &self,
        name: impl Into<String>,
        adapters: Vec<LoraAdapter>,
    ) -> Result<(), RuntimeError> {
        let name = name.into();
        let mut set = LoraSet::default();
        for adapter in adapters {
            let target = adapter.target().to_owned();
            let expected_len = adapter
                .in_features()
                .checked_mul(adapter.out_features())
                .ok_or_else(|| RuntimeError::Lora {
                    target: target.clone(),
                    reason: "adapter geometry overflows usize".to_owned(),
                })?;
            if expected_len == 0 {
                return Err(RuntimeError::Lora {
                    target,
                    reason: "adapter geometry must be non-empty".to_owned(),
                });
            }
            let tensor = self.tensor(&target)?;
            let expected = vec![adapter.in_features() as u64, adapter.out_features() as u64];
            if tensor.shape() != expected {
                return Err(RuntimeError::TensorShape {
                    name: target,
                    shape: tensor.shape().to_vec(),
                    expected,
                });
            }
            let mut base = vec![0.0f32; expected_len];
            dequantize(tensor.as_bytes(), tensor.dtype(), &mut base)?;
            let merged = adapter.merge(&base)?;
            set.insert(target, merged);
        }
        self.write_lora(|registry| registry.install(name, set))
    }

    /// Fuse multiple weighted LoRA adapters per target tensor in one pass and install them under
    /// `name` (`P9-02`).
    ///
    /// # Errors
    ///
    /// Propagates missing-tensor, shape-mismatch, dequantization, and LoRA fusion errors.
    pub fn install_fused_lora(
        &self,
        name: impl Into<String>,
        adapters: &[(&LoraAdapter, f32)],
    ) -> Result<(), RuntimeError> {
        use std::collections::BTreeMap;
        let name = name.into();
        let mut by_target: BTreeMap<&str, Vec<(&LoraAdapter, f32)>> = BTreeMap::new();
        for &(adapter, weight) in adapters {
            by_target
                .entry(adapter.target())
                .or_default()
                .push((adapter, weight));
        }
        let mut set = LoraSet::default();
        for (target, group) in by_target {
            let first = group[0].0;
            let expected_len = first
                .in_features()
                .checked_mul(first.out_features())
                .ok_or_else(|| RuntimeError::Lora {
                    target: target.to_owned(),
                    reason: "adapter geometry overflows usize".to_owned(),
                })?;
            let tensor = self.tensor(target)?;
            let expected = vec![first.in_features() as u64, first.out_features() as u64];
            if tensor.shape() != expected {
                return Err(RuntimeError::TensorShape {
                    name: target.to_owned(),
                    shape: tensor.shape().to_vec(),
                    expected,
                });
            }
            let mut base = vec![0.0f32; expected_len];
            dequantize(tensor.as_bytes(), tensor.dtype(), &mut base)?;
            let merged = LoraAdapter::merge_weighted(&base, &group)?;
            set.insert(target.to_owned(), merged);
        }
        self.write_lora(|registry| registry.install(name, set))
    }

    /// Activate a previously installed LoRA set.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::UnknownLora`] when `name` was never installed, or
    /// a lock error if the registry is poisoned.
    pub fn activate_lora(&self, name: &str) -> Result<(), RuntimeError> {
        self.write_lora(|registry| registry.activate(name))?
    }

    /// Deactivate the active LoRA set, restoring the unmerged base weights.
    ///
    /// # Errors
    ///
    /// Returns a lock error if the registry is poisoned.
    pub fn deactivate_lora(&self) -> Result<(), RuntimeError> {
        self.write_lora(|registry| registry.deactivate())
    }

    /// Names of all installed LoRA sets, in sorted order.
    ///
    /// # Errors
    ///
    /// Returns a lock error if the registry is poisoned.
    pub fn installed_lora_sets(&self) -> Result<Vec<String>, RuntimeError> {
        self.read_lora(LoraRegistry::installed)
    }

    /// Name of the active LoRA set, if any.
    ///
    /// # Errors
    ///
    /// Returns a lock error if the registry is poisoned.
    pub fn active_lora(&self) -> Result<Option<String>, RuntimeError> {
        self.read_lora(|registry| registry.active_name().map(str::to_owned))
    }

    fn read_lora<F, T>(&self, f: F) -> Result<T, RuntimeError>
    where
        F: FnOnce(&LoraRegistry) -> T,
    {
        let registry = self.lora.read().map_err(|_| RuntimeError::Lora {
            target: "<registry>".to_owned(),
            reason: "LoRA registry lock is poisoned".to_owned(),
        })?;
        Ok(f(&registry))
    }

    fn write_lora<F, T>(&self, f: F) -> Result<T, RuntimeError>
    where
        F: FnOnce(&mut LoraRegistry) -> T,
    {
        let mut registry = self.lora.write().map_err(|_| RuntimeError::Lora {
            target: "<registry>".to_owned(),
            reason: "LoRA registry lock is poisoned".to_owned(),
        })?;
        Ok(f(&mut registry))
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn lora_revision(&self) -> Result<u64, RuntimeError> {
        self.read_lora(LoraRegistry::revision)
    }

    pub(crate) fn merged_lora_weight(
        &self,
        name: &str,
    ) -> Result<Option<Arc<[f32]>>, RuntimeError> {
        self.read_lora(|registry| registry.merged_weight(name))
    }

    pub(crate) fn lm_head_tensor_name(&self) -> &'static str {
        if self.mmap.tensor("output.weight").is_ok() {
            "output.weight"
        } else if self.mmap.tensor("lm_head.weight").is_ok() {
            "lm_head.weight"
        } else {
            "token_embd.weight"
        }
    }

    pub(crate) fn project_with_lora(
        &self,
        name: &str,
        input: &[f32],
        out: &mut [f32],
    ) -> Result<bool, RuntimeError> {
        let Some(weights) = self.merged_lora_weight(name)? else {
            return Ok(false);
        };
        matvec_f32_values(&weights, input, out)?;
        Ok(true)
    }

    /// Dequantize one token embedding row into `out`.
    ///
    /// The row width must be the model's hidden size. Quantized weights remain
    /// mmap-backed; only the requested row is decoded.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid token, wrong output length, or a tensor
    /// shape that does not match the configuration.
    pub fn embedding(&self, token: u32, out: &mut [f32]) -> Result<(), RuntimeError> {
        let tensor = self.tensor("token_embd.weight")?;
        let expected = vec![
            self.config.hidden_size as u64,
            self.config.vocab_size as u64,
        ];
        if tensor.shape() != expected {
            return Err(RuntimeError::TensorShape {
                name: "token_embd.weight".to_owned(),
                shape: tensor.shape().to_vec(),
                expected,
            });
        }
        embedding_lookup(
            tensor.as_bytes(),
            tensor.dtype(),
            token as usize,
            self.config.hidden_size,
            out,
        )?;
        Ok(())
    }

    /// Borrow a tensor by name.
    pub(crate) fn tensor(&self, name: &str) -> Result<quarrel_gguf::TensorView<'_>, RuntimeError> {
        Ok(self.mmap.tensor(name)?)
    }

    pub(crate) fn output_norm(&self) -> &[f32] {
        &self.output_norm
    }

    pub(crate) fn layer_norms(&self, layer: usize) -> &LayerNorms {
        &self.layer_norms[layer]
    }
}

fn read_f32(mmap: &GgufMmap, name: &str, expected: usize) -> Result<Vec<f32>, RuntimeError> {
    let tensor = mmap.tensor(name)?;
    let expected_u64 = u64::try_from(expected).map_err(|_| RuntimeError::Metadata {
        key: name.to_owned(),
        reason: "expected length does not fit u64".to_owned(),
    })?;
    if tensor.shape() != [expected_u64] || tensor.element_count() != expected_u64 {
        return Err(RuntimeError::TensorShape {
            name: name.to_owned(),
            shape: tensor.shape().to_vec(),
            expected: vec![expected_u64],
        });
    }
    let mut out = vec![0.0; expected];
    match tensor.dtype() {
        DType::F32 => dequantize_f32(tensor.as_bytes(), &mut out)?,
        DType::F16 => dequantize_f16(tensor.as_bytes(), &mut out)?,
        DType::BF16 => dequantize_bf16(tensor.as_bytes(), &mut out)?,
        other => {
            return Err(RuntimeError::Metadata {
                key: name.to_owned(),
                reason: format!("expected a floating-point norm tensor, found {other:?}"),
            });
        }
    }
    Ok(out)
}

fn metadata_vocab_size(mmap: &GgufMmap, header: &GgufHeader) -> Result<usize, RuntimeError> {
    if let Some(size) = optional_usize(header, "llama.vocab_size")? {
        return Ok(size);
    }
    let architecture = metadata_string(header, "general.architecture")?;
    let from_metadata = optional_usize(header, &format!("{architecture}.vocab_size"))?;
    // Gemma 3 GGUFs commonly omit the vocabulary size. The token embedding
    // shape is authoritative in that case: `[hidden_size, vocab_size]`.
    let embedding = mmap.tensor("token_embd.weight")?;
    let shape = embedding.shape();
    let from_tensor = if shape.len() == 2 {
        usize::try_from(shape[1]).map_err(|_| RuntimeError::TensorShape {
            name: "token_embd.weight".to_owned(),
            shape: shape.to_vec(),
            expected: vec![shape[0], u64::MAX],
        })?
    } else {
        0
    };
    let from_tokens = match header.metadata.get("tokenizer.ggml.tokens") {
        Some(MetadataValue::Array(values)) => values.len(),
        _ => 0,
    };
    match (from_metadata, from_tensor, from_tokens) {
        (Some(metadata), tensor, tokens) => {
            if tensor != 0 && tensor != metadata {
                return Err(RuntimeError::Metadata {
                    key: "vocab_size".to_owned(),
                    reason: format!(
                        "metadata says {metadata} but token_embd.weight has {tensor} rows"
                    ),
                });
            }
            if tokens != 0 && tokens != metadata {
                return Err(RuntimeError::Metadata {
                    key: "vocab_size".to_owned(),
                    reason: format!("metadata says {metadata} but tokenizer has {tokens} tokens"),
                });
            }
            Ok(metadata)
        }
        (None, tensor, tokens) => {
            if tensor != 0 && tokens != 0 && tensor != tokens {
                return Err(RuntimeError::Metadata {
                    key: "vocab_size".to_owned(),
                    reason: format!(
                        "token_embd.weight has {tensor} rows but tokenizer has {tokens} tokens"
                    ),
                });
            }
            let size = tensor.max(tokens);
            if size == 0 {
                return Err(RuntimeError::Metadata {
                    key: "vocab_size".to_owned(),
                    reason: "no vocabulary size metadata found".to_owned(),
                });
            }
            Ok(size)
        }
    }
}

fn metadata_string(header: &GgufHeader, key: &str) -> Result<String, RuntimeError> {
    match header.metadata.get(key) {
        Some(MetadataValue::String(value)) => Ok(value.clone()),
        Some(value) => Err(RuntimeError::Metadata {
            key: key.to_owned(),
            reason: format!("expected string, found {value:?}"),
        }),
        None => Err(RuntimeError::Metadata {
            key: key.to_owned(),
            reason: "missing key".to_owned(),
        }),
    }
}

fn optional_string(header: &GgufHeader, key: &str) -> Result<Option<String>, RuntimeError> {
    if !header.metadata.contains_key(key) {
        return Ok(None);
    }
    metadata_string(header, key).map(Some)
}

fn metadata_u64(header: &GgufHeader, key: &str) -> Result<u64, RuntimeError> {
    match header.metadata.get(key) {
        Some(MetadataValue::Uint64(value)) => Ok(*value),
        Some(MetadataValue::Uint32(value)) => Ok(u64::from(*value)),
        Some(value) => Err(RuntimeError::Metadata {
            key: key.to_owned(),
            reason: format!("expected unsigned integer, found {value:?}"),
        }),
        None => Err(RuntimeError::Metadata {
            key: key.to_owned(),
            reason: "missing key".to_owned(),
        }),
    }
}

fn optional_u64(header: &GgufHeader, key: &str) -> Result<Option<u64>, RuntimeError> {
    if !header.metadata.contains_key(key) {
        return Ok(None);
    }
    metadata_u64(header, key).map(Some)
}

fn metadata_usize(header: &GgufHeader, key: &str) -> Result<usize, RuntimeError> {
    let value = metadata_u64(header, key)?;
    usize::try_from(value).map_err(|_| RuntimeError::Metadata {
        key: key.to_owned(),
        reason: format!("value {value} does not fit usize"),
    })
}

fn optional_usize(header: &GgufHeader, key: &str) -> Result<Option<usize>, RuntimeError> {
    optional_u64(header, key)?
        .map(|value| {
            usize::try_from(value).map_err(|_| RuntimeError::Metadata {
                key: key.to_owned(),
                reason: format!("value {value} does not fit usize"),
            })
        })
        .transpose()
}

fn find_token_id(header: &GgufHeader, needle: &str) -> Option<u32> {
    let MetadataValue::Array(items) = header.metadata.get("tokenizer.ggml.tokens")? else {
        return None;
    };
    items.iter().enumerate().find_map(|(idx, val)| match val {
        MetadataValue::String(s) if s == needle => u32::try_from(idx).ok(),
        _ => None,
    })
}

fn optional_u32(header: &GgufHeader, key: &str) -> Result<Option<u32>, RuntimeError> {
    match header.metadata.get(key) {
        None => Ok(None),
        Some(MetadataValue::Uint32(value)) => Ok(Some(*value)),
        Some(MetadataValue::Uint64(value)) => {
            Some(u32::try_from(*value).map_err(|_| RuntimeError::Metadata {
                key: key.to_owned(),
                reason: format!("value {value} does not fit u32"),
            }))
            .transpose()
        }
        Some(value) => Err(RuntimeError::Metadata {
            key: key.to_owned(),
            reason: format!("expected unsigned 32-bit integer, found {value:?}"),
        }),
    }
}

fn metadata_f32(header: &GgufHeader, key: &str) -> Result<f32, RuntimeError> {
    match header.metadata.get(key) {
        Some(MetadataValue::Float32(value)) => Ok(*value),
        Some(MetadataValue::Float64(value)) => Ok(*value as f32),
        Some(value) => Err(RuntimeError::Metadata {
            key: key.to_owned(),
            reason: format!("expected float, found {value:?}"),
        }),
        None => Err(RuntimeError::Metadata {
            key: key.to_owned(),
            reason: "missing key".to_owned(),
        }),
    }
}

fn optional_f32(header: &GgufHeader, key: &str) -> Result<Option<f32>, RuntimeError> {
    if !header.metadata.contains_key(key) {
        return Ok(None);
    }
    metadata_f32(header, key).map(Some)
}

fn optional_bool(header: &GgufHeader, key: &str) -> Result<Option<bool>, RuntimeError> {
    match header.metadata.get(key) {
        None => Ok(None),
        Some(MetadataValue::Bool(value)) => Ok(Some(*value)),
        Some(value) => Err(RuntimeError::Metadata {
            key: key.to_owned(),
            reason: format!("expected bool, found {value:?}"),
        }),
    }
}

pub(crate) fn optional_metadata_string(
    header: &GgufHeader,
    key: &str,
) -> Result<Option<String>, RuntimeError> {
    optional_string(header, key)
}

#[cfg(test)]
mod tests {
    use super::*;
    use quarrel_gguf::{DType, GgufVersion, GgufWriter};
    use std::path::PathBuf;

    fn write_minimal_model(tag: &str, general_arch: &str, metadata_prefix: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "quarrel-model-test-{tag}-{}.gguf",
            std::process::id()
        ));
        let vocab = 8usize;
        let hidden = 8usize;
        let intermediate = 16usize;
        let heads = 2usize;
        let kv_heads = 2usize;

        let mut writer = GgufWriter::new(GgufVersion::V3);
        writer
            .set_metadata(
                "general.architecture",
                MetadataValue::String(general_arch.to_owned()),
            )
            .unwrap();
        writer
            .set_metadata(
                format!("{metadata_prefix}.block_count"),
                MetadataValue::Uint32(1),
            )
            .unwrap();
        writer
            .set_metadata(
                format!("{metadata_prefix}.embedding_length"),
                MetadataValue::Uint32(hidden as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                format!("{metadata_prefix}.feed_forward_length"),
                MetadataValue::Uint32(intermediate as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                format!("{metadata_prefix}.attention.head_count"),
                MetadataValue::Uint32(heads as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                format!("{metadata_prefix}.attention.head_count_kv"),
                MetadataValue::Uint32(kv_heads as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                format!("{metadata_prefix}.context_length"),
                MetadataValue::Uint32(16),
            )
            .unwrap();
        writer
            .set_metadata(
                format!("{metadata_prefix}.rope.freq_base"),
                MetadataValue::Float32(10_000.0),
            )
            .unwrap();
        writer
            .set_metadata(
                format!("{metadata_prefix}.attention.layer_norm_rms_epsilon"),
                MetadataValue::Float32(1e-5),
            )
            .unwrap();
        writer
            .set_metadata(
                "tokenizer.ggml.model",
                MetadataValue::String("llama".to_owned()),
            )
            .unwrap();
        let tokens: Vec<MetadataValue> = (0..vocab)
            .map(|i| MetadataValue::String(format!("t{i}")))
            .collect();
        writer
            .set_metadata("tokenizer.ggml.tokens", MetadataValue::Array(tokens))
            .unwrap();

        let f32_bytes =
            |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let ones_h = f32_bytes(&vec![1.0f32; hidden]);
        writer
            .add_tensor(
                "token_embd.weight",
                vec![hidden as u64, vocab as u64],
                DType::F32,
                f32_bytes(&vec![0.1f32; vocab * hidden]),
            )
            .unwrap();
        writer
            .add_tensor(
                "output_norm.weight",
                vec![hidden as u64],
                DType::F32,
                ones_h.clone(),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.attn_norm.weight",
                vec![hidden as u64],
                DType::F32,
                ones_h.clone(),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.ffn_norm.weight",
                vec![hidden as u64],
                DType::F32,
                ones_h,
            )
            .unwrap();

        let bytes = writer.to_bytes().unwrap();
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn nemotron_cosmos3_and_alpamayo_metadata_and_aliases_load() {
        let cases = [
            ("nemotron", "nemotron", Architecture::Nemotron, "nemotron"),
            ("nemotron-h", "llama", Architecture::Nemotron, "nemotron"),
            ("nemotron_h", "nemotron", Architecture::Nemotron, "nemotron"),
            (
                "cosmos3_edge",
                "cosmos3_edge",
                Architecture::Cosmos3Edge,
                "cosmos3_edge",
            ),
            (
                "cosmos3-edge",
                "llama",
                Architecture::Cosmos3Edge,
                "cosmos3_edge",
            ),
            (
                "cosmos3",
                "cosmos3_edge",
                Architecture::Cosmos3Edge,
                "cosmos3_edge",
            ),
            (
                "alpamayo2_edge",
                "alpamayo2_edge",
                Architecture::Alpamayo2Edge,
                "alpamayo2_edge",
            ),
            (
                "alpamayo2-edge",
                "llama",
                Architecture::Alpamayo2Edge,
                "alpamayo2_edge",
            ),
            (
                "alpamayo2",
                "alpamayo2_edge",
                Architecture::Alpamayo2Edge,
                "alpamayo2_edge",
            ),
            (
                "alpamayo",
                "llama",
                Architecture::Alpamayo2Edge,
                "alpamayo2_edge",
            ),
        ];

        for (idx, (arch_str, meta_prefix, expected_arch, expected_prefix)) in
            cases.into_iter().enumerate()
        {
            assert_eq!(expected_arch.metadata_prefix(), expected_prefix);
            assert_eq!(expected_arch.rope_type(), RopeType::Interleaved);

            let path = write_minimal_model(&format!("{idx}-{arch_str}"), arch_str, meta_prefix);
            let model = Model::open(&path).expect("model should open");
            let cfg = model.config();
            assert_eq!(cfg.architecture, expected_arch);
            assert_eq!(cfg.rope_type(), RopeType::Interleaved);
            assert!(cfg.is_global_layer(0));
            assert_eq!(cfg.attention_window(0), cfg.context_length);
            assert!((cfg.rope_theta_for_layer(0) - 10_000.0).abs() < f32::EPSILON);
            let expected_scale = 1.0 / (cfg.key_length as f32).sqrt();
            assert!((cfg.attention_scale() - expected_scale).abs() < 1e-6);

            let _ = std::fs::remove_file(&path);
        }
    }
}
