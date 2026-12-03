//! Native, mmap-backed GGUF inference for real Gemma 3 and SmolLM2 models.
//!
//! This crate does not use a surrogate backend or an FFI runtime. It reads GGUF
//! tensors through [`quarrel_gguf`], executes transformer blocks with the
//! canonical quantized kernels, and builds tokenizers from the GGUF metadata
//! arrays embedded in the model file.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod error;
pub mod forward;
pub mod generate;
#[cfg(feature = "cuda")]
pub mod gpu_forward;
pub mod lora;
pub mod mmproj;
pub mod model;
pub mod moe;
pub mod tokenizer;

pub use error::RuntimeError;
pub use forward::{InferenceSession, KvCache, SessionBackend};
pub use generate::{
    BatchGenerationRequest, GenerationOptions, generate, generate_continuous_batch,
    generate_speculative, generate_stream, generate_with_grammar,
};
#[cfg(feature = "cuda")]
pub use generate::{generate_gpu, generate_gpu_stream, generate_gpu_with_grammar};
#[cfg(feature = "cuda")]
pub use gpu_forward::GpuForwardPass;
pub use lora::LoraAdapter;
pub use mmproj::{MmprojConfig, MmprojProjector};
pub use model::{Architecture, Model, ModelConfig, RopeType};
pub use moe::{ExpertWeights, MoeRouter, grouped_moe_ffn};
pub use tokenizer::{ChatMessage, Tokenizer, TokenizerKind};
