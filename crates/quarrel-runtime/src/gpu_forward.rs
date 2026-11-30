//! GPU-resident forward pass for the native runtime (P6-01 / P6-02 / P3-09).
//!
//! Keeps activations, quantized/FP16 projection weights, and the KV cache on
//! the CUDA device for the offloaded prefix of layers (`0..gpu_layers`), and
//! hands any remaining trailing layers (`gpu_layers..block_count`) to the CPU
//! session with a single activation boundary transfer per token. Supports both
//! Llama-family (SmolLM2) and Gemma 3 architectures (per-head Q/K RMSNorm,
//! NeoX RoPE, sliding-window attention, GeGLU-tanh, post-attention and
//! post-FFN norms), tied or untied output heads, VRAM budget enforcement, and
//! hot-swappable GPU-resident LoRA adapters.

#![cfg(feature = "cuda")]

use crate::error::RuntimeError;
use crate::forward::InferenceSession;
use crate::model::{Architecture, Model, RopeType};
use quarrel_backend_cuda::{
    CudaDeviceHandle, CudaError, CudaSlice, LayerOffloadPlan, MAX_PREFILL_BATCH,
};
use quarrel_gguf::DType;
use std::collections::HashMap;

enum GpuWeight {
    F32(CudaSlice<f32>),
    F16(CudaSlice<u16>),
    BF16(CudaSlice<u16>),
    Q2K(CudaSlice<u8>),
    Q3K(CudaSlice<u8>),
    Q4K(CudaSlice<u8>),
    Q5K(CudaSlice<u8>),
    Q5_0(CudaSlice<u8>),
    Q8_0(CudaSlice<u8>),
    Q4_0(CudaSlice<u8>),
    Q6K(CudaSlice<u8>),
}

impl GpuWeight {
    fn matvec_into(
        &self,
        cuda: &CudaDeviceHandle,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        match self {
            Self::F32(w) => cuda.matvec_f32_dev_into(w, x, out, rows, cols),
            Self::F16(w) => cuda.matvec_f16_dev_into(w, x, out, rows, cols),
            Self::BF16(w) => cuda.matvec_bf16_dev_into(w, x, out, rows, cols),
            Self::Q2K(w) => cuda.matvec_q2_k_dev_into(w, x, out, rows, cols),
            Self::Q3K(w) => cuda.matvec_q3_k_dev_into(w, x, out, rows, cols),
            Self::Q4K(w) => cuda.matvec_q4_k_dev_into(w, x, out, rows, cols),
            Self::Q5K(w) => cuda.matvec_q5_k_dev_into(w, x, out, rows, cols),
            Self::Q5_0(w) => cuda.matvec_q5_0_dev_into(w, x, out, rows, cols),
            Self::Q8_0(w) => cuda.matvec_q8_0_dev_into(w, x, out, rows, cols),
            Self::Q4_0(w) => cuda.matvec_q4_0_dev_into(w, x, out, rows, cols),
            Self::Q6K(w) => cuda.matvec_q6_k_dev_into(w, x, out, rows, cols),
        }
    }

    fn matmul_into(
        &self,
        cuda: &CudaDeviceHandle,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        match self {
            Self::F32(w) => cuda.matmul_f32_dev_into(w, x, out, batch, rows, cols),
            Self::F16(w) => cuda.matmul_f16_dev_into(w, x, out, batch, rows, cols),
            Self::BF16(w) => cuda.matmul_bf16_dev_into(w, x, out, batch, rows, cols),
            Self::Q2K(w) => cuda.matmul_q2_k_dev_into(w, x, out, batch, rows, cols),
            Self::Q3K(w) => cuda.matmul_q3_k_dev_into(w, x, out, batch, rows, cols),
            Self::Q4K(w) => cuda.matmul_q4_k_dev_into(w, x, out, batch, rows, cols),
            Self::Q5K(w) => cuda.matmul_q5_k_dev_into(w, x, out, batch, rows, cols),
            Self::Q5_0(w) => cuda.matmul_q5_0_dev_into(w, x, out, batch, rows, cols),
            Self::Q8_0(w) => cuda.matmul_q8_0_dev_into(w, x, out, batch, rows, cols),
            Self::Q4_0(w) => cuda.matmul_q4_0_dev_into(w, x, out, batch, rows, cols),
            Self::Q6K(w) => cuda.matmul_q6_k_dev_into(w, x, out, batch, rows, cols),
        }
    }
}

struct GpuProjection {
    name: String,
    weight: GpuWeight,
    rows: usize,
    cols: usize,
}

struct GpuLayer {
    attn_norm: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,
    attn_q_norm: Option<CudaSlice<f32>>,
    attn_k_norm: Option<CudaSlice<f32>>,
    post_attn_norm: Option<CudaSlice<f32>>,
    post_ffw_norm: Option<CudaSlice<f32>>,
    attn_q: GpuProjection,
    attn_k: GpuProjection,
    attn_v: GpuProjection,
    attn_output: GpuProjection,
    ffn_gate: GpuProjection,
    ffn_up: GpuProjection,
    ffn_down: GpuProjection,
    theta: f32,
    window: usize,
}

struct GpuScratch {
    x_host: Vec<f32>,
    x: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    q: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    attended: CudaSlice<f32>,
    attn_out: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    up: CudaSlice<f32>,
    activated: CudaSlice<f32>,
    ffn_out: CudaSlice<f32>,
    logits: Option<CudaSlice<f32>>,
    argmax_vals: CudaSlice<f32>,
    argmax_idxs: CudaSlice<u32>,
}

/// Reusable micro-batch scratch buffers allocated lazily for batched prompt prefill.
struct PrefillScratch {
    x_host: Vec<f32>,
    x: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    q: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    attended: CudaSlice<f32>,
    attn_out: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    up: CudaSlice<f32>,
    activated: CudaSlice<f32>,
    ffn_out: CudaSlice<f32>,
}

/// Default per-session KV cache sequence cap for GPU sessions (keeps VRAM modest
/// on 32k+ context models while remaining overridable via [`GpuForwardPass::with_config`]).
const DEFAULT_GPU_MAX_SEQ: usize = 4096;

/// GPU-resident forward pass with optional partial `-ngl` offload and LoRA hot-swap.
pub struct GpuForwardPass<'a> {
    model: &'a Model,
    cuda: CudaDeviceHandle,
    plan: LayerOffloadPlan,
    /// Pre-indexed per-layer GPU weights and norms (zero string formatting on hot path).
    layers: Vec<GpuLayer>,
    /// Final RMSNorm vector (present when `cpu_layers == 0`).
    output_norm: Option<CudaSlice<f32>>,
    /// Output projection / tied embedding head (present when `cpu_layers == 0`).
    lm_head: Option<GpuProjection>,
    /// Device-resident merged LoRA weights, invalidated when `lora_revision` changes.
    lora_weights: HashMap<String, (CudaSlice<f32>, usize, usize)>,
    lora_revision: u64,
    /// Per-GPU-layer KV cache on device.
    kv_keys: Vec<CudaSlice<f32>>,
    kv_values: Vec<CudaSlice<f32>>,
    /// Maximum sequence length allocated in the GPU KV cache.
    max_seq: usize,
    /// Reusable device scratch buffers (zero CUDA mallocs per token).
    scratch: Option<GpuScratch>,
    /// Lazily allocated micro-batch scratch buffers for fast batched prompt prefill.
    prefill_scratch: Option<PrefillScratch>,
    /// CPU fallback session for trailing layers (`gpu_layers..block_count`).
    cpu_tail: InferenceSession<'a>,
    /// Token IDs currently resident in the GPU KV cache `[0..kv_len)` for exact
    /// prefix reuse across turns and shared system prompts (P3-04 / P10-02).
    cached_tokens: Vec<u32>,
    kv_len: usize,
}

impl<'a> GpuForwardPass<'a> {
    /// Create a full-GPU forward pass offloading every transformer layer to CUDA.
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA initialization, weight upload, or KV cache
    /// allocation fails.
    pub fn new(model: &'a Model) -> Result<Self, RuntimeError> {
        Self::with_config(model, model.config().block_count, None)
    }

    /// Create a forward pass offloading the first `gpu_layers` (`-ngl`) layers
    /// to CUDA and executing remaining layers on CPU.
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA initialization, weight upload, or KV cache
    /// allocation fails.
    pub fn with_gpu_layers(model: &'a Model, gpu_layers: usize) -> Result<Self, RuntimeError> {
        Self::with_config(model, gpu_layers, None)
    }

    /// Create a forward pass with an explicit `-ngl` layer count and optional
    /// VRAM ceiling in bytes (P6-01 / P6-02).
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA initialization fails or if persistent GPU weight
    /// and KV allocations exceed `vram_budget_bytes`.
    pub fn with_config(
        model: &'a Model,
        gpu_layers: usize,
        vram_budget_bytes: Option<u64>,
    ) -> Result<Self, RuntimeError> {
        let cuda = match vram_budget_bytes {
            Some(budget) => CudaDeviceHandle::with_vram_budget(budget),
            None => CudaDeviceHandle::new(),
        }
        .map_err(map_cuda)?;

        let config = model.config();
        let plan = LayerOffloadPlan::new(config.block_count, gpu_layers);
        let hidden = config.hidden_size;
        let intermediate = config.intermediate_size;
        let qdim = config.query_dim();
        let kdim = config.key_dim();
        let vdim = config.value_dim();

        let mut layers = Vec::with_capacity(plan.gpu_layers());
        for layer in 0..plan.gpu_layers() {
            let prefix = format!("blk.{layer}");
            let layer_norms = model.layer_norms(layer);
            let attn_norm = cuda.upload_f32(&layer_norms.attn).map_err(map_cuda)?;
            let ffn_norm = cuda.upload_f32(&layer_norms.ffn).map_err(map_cuda)?;
            let attn_q_norm = match &layer_norms.q {
                Some(qn) => Some(cuda.upload_f32(qn).map_err(map_cuda)?),
                None => None,
            };
            let attn_k_norm = match &layer_norms.k {
                Some(kn) => Some(cuda.upload_f32(kn).map_err(map_cuda)?),
                None => None,
            };
            let post_attn_norm = match &layer_norms.post_attn {
                Some(pa) => Some(cuda.upload_f32(pa).map_err(map_cuda)?),
                None => None,
            };
            let post_ffw_norm = match &layer_norms.post_ffw {
                Some(pf) => Some(cuda.upload_f32(pf).map_err(map_cuda)?),
                None => None,
            };

            let load_proj =
                |suffix: &str, rows: usize, cols: usize| -> Result<GpuProjection, RuntimeError> {
                    let name = format!("{prefix}.{suffix}");
                    let weight = upload_projection(model, &cuda, &name, rows, cols)?;
                    Ok(GpuProjection {
                        name,
                        weight,
                        rows,
                        cols,
                    })
                };

            layers.push(GpuLayer {
                attn_norm,
                ffn_norm,
                attn_q_norm,
                attn_k_norm,
                post_attn_norm,
                post_ffw_norm,
                attn_q: load_proj("attn_q.weight", qdim, hidden)?,
                attn_k: load_proj("attn_k.weight", kdim, hidden)?,
                attn_v: load_proj("attn_v.weight", vdim, hidden)?,
                attn_output: load_proj("attn_output.weight", hidden, qdim)?,
                ffn_gate: load_proj("ffn_gate.weight", intermediate, hidden)?,
                ffn_up: load_proj("ffn_up.weight", intermediate, hidden)?,
                ffn_down: load_proj("ffn_down.weight", hidden, intermediate)?,
                theta: config.rope_theta_for_layer(layer),
                window: config.attention_window(layer),
            });
        }

        // Only upload final output norm & lm_head when all layers run on GPU.
        let (output_norm, lm_head) = if plan.cpu_layers() == 0 {
            let on = cuda.upload_f32(model.output_norm()).map_err(map_cuda)?;
            let lm_name = model.lm_head_tensor_name();
            let lm_w = upload_projection(model, &cuda, lm_name, config.vocab_size, hidden)?;
            (
                Some(on),
                Some(GpuProjection {
                    name: lm_name.to_owned(),
                    weight: lm_w,
                    rows: config.vocab_size,
                    cols: hidden,
                }),
            )
        } else {
            (None, None)
        };

        // Device-resident KV cache and reusable scratch buffers for offloaded layers.
        // Sliding-window layers allocate a ring buffer of `window` slots so VRAM
        // stays constant regardless of context length; global layers cap at `DEFAULT_GPU_MAX_SEQ`.
        let has_global = (0..plan.gpu_layers()).any(|l| config.attention_window(l) == usize::MAX);
        let max_seq = if has_global {
            config.context_length.min(DEFAULT_GPU_MAX_SEQ)
        } else {
            config.context_length
        };
        let mut kv_keys = Vec::with_capacity(plan.gpu_layers());
        let mut kv_values = Vec::with_capacity(plan.gpu_layers());
        for layer_idx in 0..plan.gpu_layers() {
            let win = config.attention_window(layer_idx);
            let cap = if win < usize::MAX {
                win.min(config.context_length)
            } else {
                max_seq
            };
            kv_keys.push(cuda.alloc_f32(cap * kdim).map_err(map_cuda)?);
            kv_values.push(cuda.alloc_f32(cap * vdim).map_err(map_cuda)?);
        }

        let scratch = if plan.gpu_layers() > 0 {
            let logits = if plan.cpu_layers() == 0 {
                Some(cuda.alloc_f32(config.vocab_size).map_err(map_cuda)?)
            } else {
                None
            };
            Some(GpuScratch {
                x_host: vec![0.0f32; hidden],
                x: cuda.alloc_f32(hidden).map_err(map_cuda)?,
                normed: cuda.alloc_f32(hidden).map_err(map_cuda)?,
                q: cuda.alloc_f32(qdim).map_err(map_cuda)?,
                k: cuda.alloc_f32(kdim).map_err(map_cuda)?,
                v: cuda.alloc_f32(vdim).map_err(map_cuda)?,
                attended: cuda.alloc_f32(qdim).map_err(map_cuda)?,
                attn_out: cuda.alloc_f32(hidden).map_err(map_cuda)?,
                gate: cuda.alloc_f32(intermediate).map_err(map_cuda)?,
                up: cuda.alloc_f32(intermediate).map_err(map_cuda)?,
                activated: cuda.alloc_f32(intermediate).map_err(map_cuda)?,
                ffn_out: cuda.alloc_f32(hidden).map_err(map_cuda)?,
                logits,
                argmax_vals: cuda.alloc_f32(256).map_err(map_cuda)?,
                argmax_idxs: cuda.alloc_u32(256).map_err(map_cuda)?,
            })
        } else {
            None
        };

        let lora_revision = model.lora_revision()?;
        let cpu_tail = InferenceSession::new(model);

        Ok(Self {
            model,
            cuda,
            plan,
            layers,
            output_norm,
            lm_head,
            lora_weights: HashMap::new(),
            lora_revision,
            kv_keys,
            kv_values,
            max_seq,
            scratch,
            prefill_scratch: None,
            cpu_tail,
            cached_tokens: Vec::new(),
            kv_len: 0,
        })
    }

    /// Borrow the underlying model.
    #[must_use]
    pub const fn model(&self) -> &'a Model {
        self.model
    }

    /// Borrow the underlying CUDA handle.
    #[must_use]
    pub const fn cuda(&self) -> &CudaDeviceHandle {
        &self.cuda
    }

    /// Layer offload split plan (`-ngl`).
    #[must_use]
    pub const fn offload_plan(&self) -> LayerOffloadPlan {
        self.plan
    }

    /// Number of tokens currently stored in the session KV cache.
    #[must_use]
    pub const fn kv_len(&self) -> usize {
        self.kv_len
    }

    /// Maximum sequence length allocated in this GPU session's KV cache.
    #[must_use]
    pub const fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Persistent VRAM currently accounted for weights, norms and KV buffers.
    #[must_use]
    pub fn vram_allocated_bytes(&self) -> u64 {
        self.cuda.vram_allocated_bytes()
    }

    /// Reset the KV cache so the next token starts at position zero.
    pub fn reset(&mut self) {
        self.kv_len = 0;
        self.cached_tokens.clear();
        self.cpu_tail.reset();
    }

    /// Reuse the longest matching prefix of `prefix_tokens` that is already
    /// populated in the GPU KV cache, returning how many leading tokens can be
    /// skipped before prefilling the remainder.
    ///
    /// Invalidates the cache automatically whenever the active LoRA revision
    /// changes or partial CPU offload is active.
    pub fn reuse_prefix(&mut self, prefix_tokens: &[u32]) -> Result<usize, RuntimeError> {
        self.sync_lora_cache()?;
        if self.plan.cpu_layers() > 0 || self.plan.gpu_layers() == 0 {
            self.reset();
            return Ok(0);
        }
        let usable = self.kv_len.min(self.cached_tokens.len());
        let common = self.cached_tokens[..usable]
            .iter()
            .zip(prefix_tokens.iter())
            .take_while(|(a, b)| a == b)
            .count();
        self.kv_len = common;
        self.cached_tokens.truncate(common);
        Ok(common)
    }

    fn sync_lora_cache(&mut self) -> Result<(), RuntimeError> {
        let rev = self.model.lora_revision()?;
        if rev != self.lora_revision {
            self.lora_weights.clear();
            self.cached_tokens.clear();
            self.kv_len = 0;
            self.lora_revision = rev;
        }
        Ok(())
    }

    fn run_gpu_layers(&mut self, token: u32, position: usize) -> Result<(), RuntimeError> {
        let config = self.model.config();
        let hidden = config.hidden_size;
        let intermediate = config.intermediate_size;
        let eps = config.rms_epsilon;
        let gemma = config.architecture == Architecture::Gemma3;
        let rotary = config.rope_dimension;
        let neox = config.rope_type() == RopeType::NeoX;
        let scale_attn = config.attention_scale();
        let q_scale = if gemma {
            1.0 / (config.key_length as f32).sqrt()
        } else {
            1.0
        };

        let scratch = self
            .scratch
            .as_mut()
            .ok_or_else(|| RuntimeError::Generation("GPU scratch not initialized".into()))?;

        // Token embedding on CPU (never materialises the vocabulary table).
        self.model.embedding(token, &mut scratch.x_host)?;
        if gemma {
            let scale = (hidden as f32).sqrt();
            for v in &mut scratch.x_host {
                *v *= scale;
            }
        }
        self.cuda
            .copy_htod_into(&scratch.x_host, &mut scratch.x)
            .map_err(map_cuda)?;

        let has_active_lora = self.model.active_lora()?.is_some();

        for layer_idx in 0..self.layers.len() {
            let layer = &self.layers[layer_idx];
            self.cuda
                .rmsnorm_dev_into(
                    &scratch.x,
                    &layer.attn_norm,
                    &mut scratch.normed,
                    eps,
                    hidden,
                )
                .map_err(map_cuda)?;

            project_into(
                self.model,
                &self.cuda,
                &mut self.lora_weights,
                has_active_lora,
                &layer.attn_q,
                &scratch.normed,
                &mut scratch.q,
            )?;
            project_into(
                self.model,
                &self.cuda,
                &mut self.lora_weights,
                has_active_lora,
                &layer.attn_k,
                &scratch.normed,
                &mut scratch.k,
            )?;
            project_into(
                self.model,
                &self.cuda,
                &mut self.lora_weights,
                has_active_lora,
                &layer.attn_v,
                &scratch.normed,
                &mut scratch.v,
            )?;

            if gemma {
                if let Some(wq_norm) = &layer.attn_q_norm {
                    self.cuda
                        .head_rmsnorm_dev(
                            &mut scratch.q,
                            wq_norm,
                            config.head_count,
                            config.key_length,
                            eps,
                        )
                        .map_err(map_cuda)?;
                }
                if let Some(wk_norm) = &layer.attn_k_norm {
                    self.cuda
                        .head_rmsnorm_dev(
                            &mut scratch.k,
                            wk_norm,
                            config.head_count_kv,
                            config.key_length,
                            eps,
                        )
                        .map_err(map_cuda)?;
                }
            }

            let kv_cap = if layer.window < usize::MAX {
                layer.window.min(config.context_length)
            } else {
                0
            };

            // Fused RoPE (Q & K) + optional Gemma 3 Q scaling + KV cache write (1 launch).
            self.cuda
                .rope_and_kv_write_ring_batch_dev(
                    &mut scratch.q,
                    &mut scratch.k,
                    &scratch.v,
                    &mut self.kv_keys[layer_idx],
                    &mut self.kv_values[layer_idx],
                    1,
                    config.head_count,
                    config.head_count_kv,
                    config.key_length,
                    rotary,
                    position,
                    kv_cap,
                    layer.theta,
                    neox,
                    q_scale,
                )
                .map_err(map_cuda)?;

            let start_pos = position.saturating_sub(layer.window.saturating_sub(1));
            let seq_len = position + 1;
            self.cuda
                .attention_window_ring_dev_into(
                    &scratch.q,
                    &self.kv_keys[layer_idx],
                    &self.kv_values[layer_idx],
                    &mut scratch.attended,
                    config.head_count,
                    config.head_count_kv,
                    config.key_length,
                    start_pos,
                    seq_len,
                    kv_cap,
                    scale_attn,
                )
                .map_err(map_cuda)?;

            project_into(
                self.model,
                &self.cuda,
                &mut self.lora_weights,
                has_active_lora,
                &layer.attn_output,
                &scratch.attended,
                &mut scratch.attn_out,
            )?;

            if gemma && let Some(wpa) = &layer.post_attn_norm {
                self.cuda
                    .rmsnorm_add_assign_batch_dev(
                        &mut scratch.x,
                        &scratch.attn_out,
                        wpa,
                        eps,
                        1,
                        hidden,
                    )
                    .map_err(map_cuda)?;
                self.cuda
                    .rmsnorm_dev_into(
                        &scratch.x,
                        &layer.ffn_norm,
                        &mut scratch.normed,
                        eps,
                        hidden,
                    )
                    .map_err(map_cuda)?;
            } else {
                // Fused residual add + FFN pre-norm (1 launch).
                self.cuda
                    .add_and_rmsnorm_batch_dev_into(
                        &mut scratch.x,
                        &scratch.attn_out,
                        &layer.ffn_norm,
                        &mut scratch.normed,
                        eps,
                        1,
                        hidden,
                    )
                    .map_err(map_cuda)?;
            }

            project_into(
                self.model,
                &self.cuda,
                &mut self.lora_weights,
                has_active_lora,
                &layer.ffn_gate,
                &scratch.normed,
                &mut scratch.gate,
            )?;
            project_into(
                self.model,
                &self.cuda,
                &mut self.lora_weights,
                has_active_lora,
                &layer.ffn_up,
                &scratch.normed,
                &mut scratch.up,
            )?;

            if gemma {
                self.cuda
                    .geglu_tanh_dev_into(
                        &scratch.gate,
                        &scratch.up,
                        &mut scratch.activated,
                        intermediate,
                    )
                    .map_err(map_cuda)?;
            } else {
                self.cuda
                    .swiglu_dev_into(
                        &scratch.gate,
                        &scratch.up,
                        &mut scratch.activated,
                        intermediate,
                    )
                    .map_err(map_cuda)?;
            }

            project_into(
                self.model,
                &self.cuda,
                &mut self.lora_weights,
                has_active_lora,
                &layer.ffn_down,
                &scratch.activated,
                &mut scratch.ffn_out,
            )?;

            if gemma && let Some(wpf) = &layer.post_ffw_norm {
                self.cuda
                    .rmsnorm_add_assign_batch_dev(
                        &mut scratch.x,
                        &scratch.ffn_out,
                        wpf,
                        eps,
                        1,
                        hidden,
                    )
                    .map_err(map_cuda)?;
            } else {
                self.cuda
                    .add_assign_dev(&mut scratch.x, &scratch.ffn_out, hidden)
                    .map_err(map_cuda)?;
            }
        }
        Ok(())
    }

    fn validate_step(&self, token: u32, position: usize) -> Result<(), RuntimeError> {
        let config = self.model.config();
        if token as usize >= config.vocab_size {
            return Err(RuntimeError::TokenId {
                id: token,
                vocab_size: config.vocab_size,
            });
        }
        let limit = if self.plan.gpu_layers() > 0 {
            self.max_seq.min(config.context_length)
        } else {
            config.context_length
        };
        if position >= limit {
            return Err(RuntimeError::ContextLength {
                actual: position + 1,
                limit,
            });
        }
        if position != self.kv_len {
            return Err(RuntimeError::Generation(format!(
                "session at {}, cannot run {position}",
                self.kv_len
            )));
        }
        Ok(())
    }

    /// Prefill one prompt token into the KV cache without running the final
    /// `lm_head` vocabulary projection (saves ~70% of prefill bandwidth on large
    /// vocabularies such as Gemma 3's 262k table).
    ///
    /// # Errors
    ///
    /// Returns an error for out-of-range tokens or positions, non-sequential
    /// positions, or CUDA execution failures.
    pub fn forward_prefill(&mut self, token: u32, position: usize) -> Result<(), RuntimeError> {
        self.sync_lora_cache()?;
        self.validate_step(token, position)?;
        let config = self.model.config();
        let hidden = config.hidden_size;
        let gemma = config.architecture == Architecture::Gemma3;

        if self.plan.gpu_layers() == 0 {
            let mut x_host = vec![0.0f32; hidden];
            self.model.embedding(token, &mut x_host)?;
            if gemma {
                let scale = (hidden as f32).sqrt();
                for v in &mut x_host {
                    *v *= scale;
                }
            }
            for layer in 0..config.block_count {
                self.cpu_tail.run_layer(layer, position, &mut x_host)?;
            }
            self.kv_len += 1;
            return Ok(());
        }

        self.run_gpu_layers(token, position)?;
        if self.plan.cpu_layers() > 0 {
            let scratch = self.scratch.as_ref().expect("gpu scratch");
            let mut x_tail = self.cuda.download_f32(&scratch.x).map_err(map_cuda)?;
            for layer in self.plan.gpu_layers()..config.block_count {
                self.cpu_tail.run_layer(layer, position, &mut x_tail)?;
            }
        }
        self.kv_len += 1;
        if self.plan.cpu_layers() == 0 && self.plan.gpu_layers() > 0 {
            self.cached_tokens.push(token);
        }
        Ok(())
    }

    /// Prefill a slice of consecutive prompt tokens starting at `start_pos` in
    /// register-tiled micro-batches of up to [`MAX_PREFILL_BATCH`] (`16`) tokens,
    /// reading each quantized layer weight matrix from VRAM once per micro-batch.
    ///
    /// Falls back transparently to token-by-token [`Self::forward_prefill`] when
    /// partial CPU offload is active (`cpu_layers > 0`) or `tokens.len() <= 1`.
    ///
    /// # Errors
    ///
    /// Propagates validation, context-length, or CUDA errors.
    pub fn forward_prefill_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<(), RuntimeError> {
        if tokens.is_empty() {
            return Ok(());
        }
        if tokens.len() == 1 || self.plan.gpu_layers() == 0 || self.plan.cpu_layers() > 0 {
            for (offset, &tok) in tokens.iter().enumerate() {
                self.forward_prefill(tok, start_pos + offset)?;
            }
            return Ok(());
        }

        self.sync_lora_cache()?;
        let config = self.model.config();
        let limit = self.max_seq.min(config.context_length);
        if start_pos != self.kv_len {
            return Err(RuntimeError::Generation(format!(
                "session at {}, cannot prefill at {start_pos}",
                self.kv_len
            )));
        }
        if start_pos + tokens.len() > limit {
            return Err(RuntimeError::ContextLength {
                actual: start_pos + tokens.len(),
                limit,
            });
        }
        for &tok in tokens {
            if tok as usize >= config.vocab_size {
                return Err(RuntimeError::TokenId {
                    id: tok,
                    vocab_size: config.vocab_size,
                });
            }
        }

        let hidden = config.hidden_size;
        let intermediate = config.intermediate_size;
        let qdim = config.query_dim();
        let kdim = config.key_dim();
        let vdim = config.value_dim();
        let eps = config.rms_epsilon;
        let gemma = config.architecture == Architecture::Gemma3;
        let rotary = config.rope_dimension;
        let neox = config.rope_type() == RopeType::NeoX;
        let scale_attn = config.attention_scale();
        let q_scale = if gemma {
            1.0 / (config.key_length as f32).sqrt()
        } else {
            1.0
        };
        let has_active_lora = self.model.active_lora()?.is_some();

        if self.prefill_scratch.is_none() {
            let cap = MAX_PREFILL_BATCH;
            self.prefill_scratch = Some(PrefillScratch {
                x_host: vec![0.0f32; cap * hidden],
                x: self.cuda.alloc_f32(cap * hidden).map_err(map_cuda)?,
                normed: self.cuda.alloc_f32(cap * hidden).map_err(map_cuda)?,
                q: self.cuda.alloc_f32(cap * qdim).map_err(map_cuda)?,
                k: self.cuda.alloc_f32(cap * kdim).map_err(map_cuda)?,
                v: self.cuda.alloc_f32(cap * vdim).map_err(map_cuda)?,
                attended: self.cuda.alloc_f32(cap * qdim).map_err(map_cuda)?,
                attn_out: self.cuda.alloc_f32(cap * hidden).map_err(map_cuda)?,
                gate: self.cuda.alloc_f32(cap * intermediate).map_err(map_cuda)?,
                up: self.cuda.alloc_f32(cap * intermediate).map_err(map_cuda)?,
                activated: self.cuda.alloc_f32(cap * intermediate).map_err(map_cuda)?,
                ffn_out: self.cuda.alloc_f32(cap * hidden).map_err(map_cuda)?,
            });
        }

        let mut cur_pos = start_pos;
        for chunk in tokens.chunks(MAX_PREFILL_BATCH) {
            let batch = chunk.len();
            let ps = self
                .prefill_scratch
                .as_mut()
                .ok_or_else(|| RuntimeError::Generation("prefill scratch missing".into()))?;
            let host_slice = &mut ps.x_host[..batch * hidden];
            for (t, &tok) in chunk.iter().enumerate() {
                let row = &mut host_slice[t * hidden..(t + 1) * hidden];
                self.model.embedding(tok, row)?;
                if gemma {
                    let scale = (hidden as f32).sqrt();
                    for v in row {
                        *v *= scale;
                    }
                }
            }
            self.cuda
                .copy_htod_prefix(host_slice, &mut ps.x)
                .map_err(map_cuda)?;

            for layer_idx in 0..self.layers.len() {
                let layer = &self.layers[layer_idx];
                self.cuda
                    .rmsnorm_batch_dev_into(
                        &ps.x,
                        &layer.attn_norm,
                        &mut ps.normed,
                        eps,
                        batch,
                        hidden,
                    )
                    .map_err(map_cuda)?;

                project_batch_into(
                    self.model,
                    &self.cuda,
                    &mut self.lora_weights,
                    has_active_lora,
                    &layer.attn_q,
                    &ps.normed,
                    &mut ps.q,
                    batch,
                )?;
                project_batch_into(
                    self.model,
                    &self.cuda,
                    &mut self.lora_weights,
                    has_active_lora,
                    &layer.attn_k,
                    &ps.normed,
                    &mut ps.k,
                    batch,
                )?;
                project_batch_into(
                    self.model,
                    &self.cuda,
                    &mut self.lora_weights,
                    has_active_lora,
                    &layer.attn_v,
                    &ps.normed,
                    &mut ps.v,
                    batch,
                )?;

                if gemma {
                    if let Some(wq_norm) = &layer.attn_q_norm {
                        self.cuda
                            .head_rmsnorm_batch_dev(
                                &mut ps.q,
                                wq_norm,
                                batch,
                                config.head_count,
                                config.key_length,
                                eps,
                            )
                            .map_err(map_cuda)?;
                    }
                    if let Some(wk_norm) = &layer.attn_k_norm {
                        self.cuda
                            .head_rmsnorm_batch_dev(
                                &mut ps.k,
                                wk_norm,
                                batch,
                                config.head_count_kv,
                                config.key_length,
                                eps,
                            )
                            .map_err(map_cuda)?;
                    }
                }

                let kv_cap = if layer.window < usize::MAX {
                    layer.window.min(config.context_length)
                } else {
                    0
                };

                self.cuda
                    .rope_and_kv_write_ring_batch_dev(
                        &mut ps.q,
                        &mut ps.k,
                        &ps.v,
                        &mut self.kv_keys[layer_idx],
                        &mut self.kv_values[layer_idx],
                        batch,
                        config.head_count,
                        config.head_count_kv,
                        config.key_length,
                        rotary,
                        cur_pos,
                        kv_cap,
                        layer.theta,
                        neox,
                        q_scale,
                    )
                    .map_err(map_cuda)?;

                self.cuda
                    .attention_causal_ring_batch_dev_into(
                        &ps.q,
                        &self.kv_keys[layer_idx],
                        &self.kv_values[layer_idx],
                        &mut ps.attended,
                        batch,
                        config.head_count,
                        config.head_count_kv,
                        config.key_length,
                        cur_pos,
                        layer.window,
                        kv_cap,
                        scale_attn,
                    )
                    .map_err(map_cuda)?;

                project_batch_into(
                    self.model,
                    &self.cuda,
                    &mut self.lora_weights,
                    has_active_lora,
                    &layer.attn_output,
                    &ps.attended,
                    &mut ps.attn_out,
                    batch,
                )?;

                if gemma && let Some(wpa) = &layer.post_attn_norm {
                    self.cuda
                        .rmsnorm_add_assign_batch_dev(
                            &mut ps.x,
                            &ps.attn_out,
                            wpa,
                            eps,
                            batch,
                            hidden,
                        )
                        .map_err(map_cuda)?;
                    self.cuda
                        .rmsnorm_batch_dev_into(
                            &ps.x,
                            &layer.ffn_norm,
                            &mut ps.normed,
                            eps,
                            batch,
                            hidden,
                        )
                        .map_err(map_cuda)?;
                } else {
                    self.cuda
                        .add_and_rmsnorm_batch_dev_into(
                            &mut ps.x,
                            &ps.attn_out,
                            &layer.ffn_norm,
                            &mut ps.normed,
                            eps,
                            batch,
                            hidden,
                        )
                        .map_err(map_cuda)?;
                }

                project_batch_into(
                    self.model,
                    &self.cuda,
                    &mut self.lora_weights,
                    has_active_lora,
                    &layer.ffn_gate,
                    &ps.normed,
                    &mut ps.gate,
                    batch,
                )?;
                project_batch_into(
                    self.model,
                    &self.cuda,
                    &mut self.lora_weights,
                    has_active_lora,
                    &layer.ffn_up,
                    &ps.normed,
                    &mut ps.up,
                    batch,
                )?;

                if gemma {
                    self.cuda
                        .geglu_tanh_prefix_dev_into(
                            &ps.gate,
                            &ps.up,
                            &mut ps.activated,
                            batch * intermediate,
                        )
                        .map_err(map_cuda)?;
                } else {
                    self.cuda
                        .swiglu_prefix_dev_into(
                            &ps.gate,
                            &ps.up,
                            &mut ps.activated,
                            batch * intermediate,
                        )
                        .map_err(map_cuda)?;
                }

                project_batch_into(
                    self.model,
                    &self.cuda,
                    &mut self.lora_weights,
                    has_active_lora,
                    &layer.ffn_down,
                    &ps.activated,
                    &mut ps.ffn_out,
                    batch,
                )?;

                if gemma && let Some(wpf) = &layer.post_ffw_norm {
                    self.cuda
                        .rmsnorm_add_assign_batch_dev(
                            &mut ps.x,
                            &ps.ffn_out,
                            wpf,
                            eps,
                            batch,
                            hidden,
                        )
                        .map_err(map_cuda)?;
                } else {
                    self.cuda
                        .add_assign_prefix_dev(&mut ps.x, &ps.ffn_out, batch * hidden)
                        .map_err(map_cuda)?;
                }
            }

            cur_pos += batch;
            self.kv_len += batch;
            self.cached_tokens.extend_from_slice(chunk);
        }
        Ok(())
    }

    /// Run one token through the model and return the greedy argmax token id
    /// directly from the GPU without downloading the full vocabulary logits.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid inputs, non-finite logits, or CUDA failures.
    pub fn forward_greedy(&mut self, token: u32, position: usize) -> Result<u32, RuntimeError> {
        if self.plan.cpu_layers() > 0 || self.plan.gpu_layers() == 0 {
            let logits = self.forward(token, position)?;
            return logits
                .iter()
                .enumerate()
                .max_by(|l, r| l.1.total_cmp(r.1).then_with(|| r.0.cmp(&l.0)))
                .map(|(idx, _)| idx as u32)
                .ok_or_else(|| RuntimeError::Generation("no logits to sample".into()));
        }

        self.sync_lora_cache()?;
        self.validate_step(token, position)?;
        self.run_gpu_layers(token, position)?;

        let config = self.model.config();
        let hidden = config.hidden_size;
        let eps = config.rms_epsilon;
        let has_active_lora = self.model.active_lora()?.is_some();

        let scratch = self
            .scratch
            .as_mut()
            .ok_or_else(|| RuntimeError::Generation("GPU scratch not initialized".into()))?;
        let won = self
            .output_norm
            .as_ref()
            .ok_or_else(|| RuntimeError::Generation("missing GPU output_norm".into()))?;
        let lm_head = self
            .lm_head
            .as_ref()
            .ok_or_else(|| RuntimeError::Generation("missing GPU lm_head".into()))?;
        let logits_dev = scratch
            .logits
            .as_mut()
            .ok_or_else(|| RuntimeError::Generation("missing GPU logits scratch".into()))?;

        self.cuda
            .rmsnorm_dev_into(&scratch.x, won, &mut scratch.normed, eps, hidden)
            .map_err(map_cuda)?;
        project_into(
            self.model,
            &self.cuda,
            &mut self.lora_weights,
            has_active_lora,
            lm_head,
            &scratch.normed,
            logits_dev,
        )?;
        let best = self
            .cuda
            .argmax_dev(
                logits_dev,
                &mut scratch.argmax_vals,
                &mut scratch.argmax_idxs,
                config.vocab_size,
            )
            .map_err(map_cuda)?;
        self.kv_len += 1;
        self.cached_tokens.push(token);
        Ok(best)
    }

    /// Run one token through the model and return unnormalized logits.
    ///
    /// # Errors
    ///
    /// Returns an error for out-of-range tokens or positions, non-sequential
    /// positions, or CUDA execution failures.
    pub fn forward(&mut self, token: u32, position: usize) -> Result<Vec<f32>, RuntimeError> {
        self.sync_lora_cache()?;
        self.validate_step(token, position)?;
        let config = self.model.config();
        let hidden = config.hidden_size;
        let eps = config.rms_epsilon;
        let gemma = config.architecture == Architecture::Gemma3;

        // Pure CPU split (`gpu_layers == 0`): execute every layer on CPU directly.
        if self.plan.gpu_layers() == 0 {
            let mut x_host = vec![0.0f32; hidden];
            self.model.embedding(token, &mut x_host)?;
            if gemma {
                let scale = (hidden as f32).sqrt();
                for v in &mut x_host {
                    *v *= scale;
                }
            }
            for layer in 0..config.block_count {
                self.cpu_tail.run_layer(layer, position, &mut x_host)?;
            }
            let logits = self.cpu_tail.run_final_logits(&x_host)?;
            self.kv_len += 1;
            return Ok(logits);
        }

        self.run_gpu_layers(token, position)?;

        // Hybrid split: download activation once at the GPU→CPU boundary and
        // finish trailing layers + logits on CPU.
        if self.plan.cpu_layers() > 0 {
            let scratch = self.scratch.as_ref().expect("gpu scratch");
            let mut x_tail = self.cuda.download_f32(&scratch.x).map_err(map_cuda)?;
            for layer in self.plan.gpu_layers()..config.block_count {
                self.cpu_tail.run_layer(layer, position, &mut x_tail)?;
            }
            let logits = self.cpu_tail.run_final_logits(&x_tail)?;
            self.kv_len += 1;
            return Ok(logits);
        }

        // Full GPU path: final RMSNorm + lm_head on device, download logits.
        let has_active_lora = self.model.active_lora()?.is_some();
        let scratch = self
            .scratch
            .as_mut()
            .ok_or_else(|| RuntimeError::Generation("GPU scratch not initialized".into()))?;
        let won = self
            .output_norm
            .as_ref()
            .ok_or_else(|| RuntimeError::Generation("missing GPU output_norm".into()))?;
        let lm_head = self
            .lm_head
            .as_ref()
            .ok_or_else(|| RuntimeError::Generation("missing GPU lm_head".into()))?;
        let logits_dev = scratch
            .logits
            .as_mut()
            .ok_or_else(|| RuntimeError::Generation("missing GPU logits scratch".into()))?;

        self.cuda
            .rmsnorm_dev_into(&scratch.x, won, &mut scratch.normed, eps, hidden)
            .map_err(map_cuda)?;
        project_into(
            self.model,
            &self.cuda,
            &mut self.lora_weights,
            has_active_lora,
            lm_head,
            &scratch.normed,
            logits_dev,
        )?;
        let logits = self.cuda.download_f32(logits_dev).map_err(map_cuda)?;
        self.kv_len += 1;
        self.cached_tokens.push(token);
        Ok(logits)
    }
}

fn project_into(
    model: &Model,
    cuda: &CudaDeviceHandle,
    lora_weights: &mut HashMap<String, (CudaSlice<f32>, usize, usize)>,
    has_active_lora: bool,
    proj: &GpuProjection,
    x: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
) -> Result<(), RuntimeError> {
    if has_active_lora && let Some(merged) = model.merged_lora_weight(&proj.name)? {
        if !lora_weights.contains_key(&proj.name) {
            let d_w = cuda.upload_f32(&merged).map_err(map_cuda)?;
            lora_weights.insert(proj.name.clone(), (d_w, proj.rows, proj.cols));
        }
        let (d_w, r, c) = &lora_weights[&proj.name];
        return cuda
            .matvec_f32_dev_into(d_w, x, out, *r, *c)
            .map_err(map_cuda);
    }
    proj.weight
        .matvec_into(cuda, x, out, proj.rows, proj.cols)
        .map_err(map_cuda)
}

#[allow(clippy::too_many_arguments)]
fn project_batch_into(
    model: &Model,
    cuda: &CudaDeviceHandle,
    lora_weights: &mut HashMap<String, (CudaSlice<f32>, usize, usize)>,
    has_active_lora: bool,
    proj: &GpuProjection,
    x: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    batch: usize,
) -> Result<(), RuntimeError> {
    if has_active_lora && let Some(merged) = model.merged_lora_weight(&proj.name)? {
        if !lora_weights.contains_key(&proj.name) {
            let d_w = cuda.upload_f32(&merged).map_err(map_cuda)?;
            lora_weights.insert(proj.name.clone(), (d_w, proj.rows, proj.cols));
        }
        let (d_w, r, c) = &lora_weights[&proj.name];
        return cuda
            .matmul_f32_dev_into(d_w, x, out, batch, *r, *c)
            .map_err(map_cuda);
    }
    proj.weight
        .matmul_into(cuda, x, out, batch, proj.rows, proj.cols)
        .map_err(map_cuda)
}

fn upload_projection(
    model: &Model,
    cuda: &CudaDeviceHandle,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<GpuWeight, RuntimeError> {
    let tensor = model.tensor(name)?;
    let expected = vec![cols as u64, rows as u64];
    if tensor.shape() != expected {
        return Err(RuntimeError::TensorShape {
            name: name.to_owned(),
            shape: tensor.shape().to_vec(),
            expected,
        });
    }
    match tensor.dtype() {
        DType::Q2_K => Ok(GpuWeight::Q2K(
            cuda.upload_u8(tensor.as_bytes()).map_err(map_cuda)?,
        )),
        DType::Q3_K => Ok(GpuWeight::Q3K(
            cuda.upload_u8(tensor.as_bytes()).map_err(map_cuda)?,
        )),
        DType::Q4_K => Ok(GpuWeight::Q4K(
            cuda.upload_u8(tensor.as_bytes()).map_err(map_cuda)?,
        )),
        DType::Q5_K => Ok(GpuWeight::Q5K(
            cuda.upload_u8(tensor.as_bytes()).map_err(map_cuda)?,
        )),
        DType::BF16 => {
            let halfs: Vec<u16> = tensor
                .as_bytes()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect();
            Ok(GpuWeight::BF16(cuda.upload_f16(&halfs).map_err(map_cuda)?))
        }
        DType::Q5_0 => Ok(GpuWeight::Q5_0(
            cuda.upload_u8(tensor.as_bytes()).map_err(map_cuda)?,
        )),
        DType::Q8_0 => Ok(GpuWeight::Q8_0(
            cuda.upload_u8(tensor.as_bytes()).map_err(map_cuda)?,
        )),
        DType::Q4_0 => Ok(GpuWeight::Q4_0(
            cuda.upload_u8(tensor.as_bytes()).map_err(map_cuda)?,
        )),
        DType::Q6_K => Ok(GpuWeight::Q6K(
            cuda.upload_u8(tensor.as_bytes()).map_err(map_cuda)?,
        )),
        DType::F16 => {
            let halfs: Vec<u16> = tensor
                .as_bytes()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect();
            Ok(GpuWeight::F16(cuda.upload_f16(&halfs).map_err(map_cuda)?))
        }
        DType::F32 => {
            let mut buf = vec![0.0f32; rows * cols];
            quarrel_gguf::quant::dequantize(tensor.as_bytes(), DType::F32, &mut buf)?;
            Ok(GpuWeight::F32(cuda.upload_f32(&buf).map_err(map_cuda)?))
        }
        other => {
            // Dequantize other quantized/BF16 dtypes to FP16 on device to honour
            // the CUDA element-size contract (FP16 weights, FP32 activations).
            let mut buf = vec![0.0f32; rows * cols];
            quarrel_gguf::quant::dequantize(tensor.as_bytes(), other, &mut buf)?;
            let halfs: Vec<u16> = buf
                .iter()
                .map(|&v| half::f16::from_f32(v).to_bits())
                .collect();
            Ok(GpuWeight::F16(cuda.upload_f16(&halfs).map_err(map_cuda)?))
        }
    }
}

fn map_cuda(err: CudaError) -> RuntimeError {
    RuntimeError::Generation(err.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate::{GenerationOptions, generate, generate_gpu};
    use crate::lora::LoraAdapter;
    use quarrel_gguf::{GgufVersion, GgufWriter, MetadataValue};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_gguf_path(tag: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "quarrel-gpu-test-{tag}-{}-{id}.gguf",
            std::process::id()
        ))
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
            .map(|i| {
                let x = ((i + seed * 31) % 29) as f32 - 14.0;
                x * 0.03
            })
            .collect()
    }

    fn write_synthetic_model(arch: Architecture, dtype: DType, untied_output: bool) -> PathBuf {
        let vocab = 16usize;
        let hidden = 32usize;
        let intermediate = 64usize;
        let layers = 2usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 8usize;
        let qdim = heads * head_dim;
        let kdim = kv_heads * head_dim;
        let prefix = arch.metadata_prefix();

        let mut writer = GgufWriter::new(GgufVersion::V3);
        writer
            .set_metadata(
                "general.architecture",
                MetadataValue::String(prefix.to_owned()),
            )
            .unwrap();
        writer
            .set_metadata(
                format!("{prefix}.block_count"),
                MetadataValue::Uint32(layers as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                format!("{prefix}.embedding_length"),
                MetadataValue::Uint32(hidden as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                format!("{prefix}.feed_forward_length"),
                MetadataValue::Uint32(intermediate as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                format!("{prefix}.attention.head_count"),
                MetadataValue::Uint32(heads as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                format!("{prefix}.attention.head_count_kv"),
                MetadataValue::Uint32(kv_heads as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                format!("{prefix}.attention.key_length"),
                MetadataValue::Uint32(head_dim as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                format!("{prefix}.attention.value_length"),
                MetadataValue::Uint32(head_dim as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                format!("{prefix}.rope.dimension_count"),
                MetadataValue::Uint32(head_dim as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                format!("{prefix}.rope.freq_base"),
                MetadataValue::Float32(10_000.0),
            )
            .unwrap();
        writer
            .set_metadata(
                format!("{prefix}.attention.layer_norm_rms_epsilon"),
                MetadataValue::Float32(1e-5),
            )
            .unwrap();
        writer
            .set_metadata(
                format!("{prefix}.context_length"),
                MetadataValue::Uint32(16),
            )
            .unwrap();
        if arch == Architecture::Gemma3 {
            writer
                .set_metadata("gemma3.attention.sliding_window", MetadataValue::Uint32(2))
                .unwrap();
            writer
                .set_metadata("gemma3.sliding_window_pattern", MetadataValue::Uint32(2))
                .unwrap();
            writer
                .set_metadata("gemma3.rope.freq_base_swa", MetadataValue::Float32(1_000.0))
                .unwrap();
        } else {
            writer
                .set_metadata("llama.vocab_size", MetadataValue::Uint32(vocab as u32))
                .unwrap();
        }
        let tokens: Vec<MetadataValue> = (0..vocab)
            .map(|i| MetadataValue::String(format!("tok{i}")))
            .collect();
        writer
            .set_metadata("tokenizer.ggml.tokens", MetadataValue::Array(tokens))
            .unwrap();
        writer
            .set_metadata("tokenizer.ggml.eos_token_id", MetadataValue::Uint32(15))
            .unwrap();

        let encode_mat = |vals: &[f32]| -> (DType, Vec<u8>) {
            match dtype {
                DType::F32 => (DType::F32, f32_bytes(vals)),
                DType::Q8_0 => (
                    DType::Q8_0,
                    quarrel_gguf::quant::quantize_f32_to_q8_0(vals).unwrap(),
                ),
                other => panic!("unsupported test dtype {other:?}"),
            }
        };

        let (emb_dt, emb_bytes) = encode_mat(&det_weights(1, vocab, hidden));
        writer
            .add_tensor(
                "token_embd.weight",
                vec![hidden as u64, vocab as u64],
                emb_dt,
                emb_bytes,
            )
            .unwrap();
        if untied_output {
            let (out_dt, out_bytes) = encode_mat(&det_weights(2, vocab, hidden));
            writer
                .add_tensor(
                    "output.weight",
                    vec![hidden as u64, vocab as u64],
                    out_dt,
                    out_bytes,
                )
                .unwrap();
        }
        writer
            .add_tensor(
                "output_norm.weight",
                vec![hidden as u64],
                DType::F32,
                f32_bytes(&vec![1.0f32; hidden]),
            )
            .unwrap();

        for layer in 0..layers {
            let p = format!("blk.{layer}");
            let ones_h = f32_bytes(&vec![1.0f32; hidden]);
            writer
                .add_tensor(
                    format!("{p}.attn_norm.weight"),
                    vec![hidden as u64],
                    DType::F32,
                    ones_h.clone(),
                )
                .unwrap();
            writer
                .add_tensor(
                    format!("{p}.ffn_norm.weight"),
                    vec![hidden as u64],
                    DType::F32,
                    ones_h.clone(),
                )
                .unwrap();
            if arch == Architecture::Gemma3 {
                let ones_hd = f32_bytes(&vec![1.05f32; head_dim]);
                writer
                    .add_tensor(
                        format!("{p}.attn_q_norm.weight"),
                        vec![head_dim as u64],
                        DType::F32,
                        ones_hd.clone(),
                    )
                    .unwrap();
                writer
                    .add_tensor(
                        format!("{p}.attn_k_norm.weight"),
                        vec![head_dim as u64],
                        DType::F32,
                        ones_hd,
                    )
                    .unwrap();
                writer
                    .add_tensor(
                        format!("{p}.post_attention_norm.weight"),
                        vec![hidden as u64],
                        DType::F32,
                        ones_h.clone(),
                    )
                    .unwrap();
                writer
                    .add_tensor(
                        format!("{p}.post_ffw_norm.weight"),
                        vec![hidden as u64],
                        DType::F32,
                        ones_h,
                    )
                    .unwrap();
            }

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
                let (dt, data) = encode_mat(&det_weights(10 + layer * 10 + idx, rows, cols));
                writer
                    .add_tensor(
                        format!("{p}.{name}"),
                        vec![cols as u64, rows as u64],
                        dt,
                        data,
                    )
                    .unwrap();
            }
        }

        let path = temp_gguf_path(&format!("{prefix}-{dtype:?}"));
        let bytes = writer.to_bytes().unwrap();
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn gpu_forward_matches_cpu_for_llama_and_gemma3_including_sliding_window() {
        if CudaDeviceHandle::new().is_err() {
            eprintln!("skipping GPU forward test: no CUDA device");
            return;
        }
        for (arch, dtype, untied) in [
            (Architecture::Llama, DType::F32, false),
            (Architecture::Llama, DType::Q8_0, true),
            (Architecture::Qwen35, DType::F32, true),
            (Architecture::Gemma3, DType::F32, false),
            (Architecture::Gemma3, DType::Q8_0, false),
        ] {
            let path = write_synthetic_model(arch, dtype, untied);
            let model = Model::open(&path).unwrap();
            let mut cpu = InferenceSession::new(&model);
            let mut gpu = GpuForwardPass::new(&model).unwrap();

            // Run 4 sequential tokens so Gemma 3 exercises sliding_window = 2!
            for (pos, tok) in [1u32, 3, 5, 2].into_iter().enumerate() {
                let cpu_logits = cpu.forward(tok, pos).unwrap();
                let gpu_logits = gpu.forward(tok, pos).unwrap();
                assert_eq!(cpu_logits.len(), gpu_logits.len());
                for (i, (c, g)) in cpu_logits.iter().zip(&gpu_logits).enumerate() {
                    assert!(
                        (c - g).abs() < 1e-3,
                        "{arch:?}/{dtype:?} pos={pos} logit[{i}] cpu={c} gpu={g}"
                    );
                }
            }
            assert_eq!(gpu.kv_len(), 4);
            assert!(gpu.vram_allocated_bytes() > 0);

            // Reset + generate_gpu parity with CPU generate (including batched prefill
            // and exact KV prefix reuse across repeated and shared-prefix prompts).
            let opts = GenerationOptions {
                max_new_tokens: 4,
                temperature: 0.0,
                stop_on_eos: false,
                ..GenerationOptions::default()
            };
            let prompt_a = [1u32, 3, 5, 2, 4];
            let prompt_b = [1u32, 3, 5, 7, 6];
            let cpu_ids_a = generate(&mut cpu, &prompt_a, &opts).unwrap();
            let gpu_ids_a = generate_gpu(&mut gpu, &prompt_a, &opts).unwrap();
            assert_eq!(
                cpu_ids_a, gpu_ids_a,
                "{arch:?}/{dtype:?} greedy generation mismatch (cold batched prefill)"
            );
            // Shared prefix `[1, 3, 5]` reused from GPU KV cache.
            let cpu_ids_b = generate(&mut cpu, &prompt_b, &opts).unwrap();
            let gpu_ids_b = generate_gpu(&mut gpu, &prompt_b, &opts).unwrap();
            assert_eq!(
                cpu_ids_b, gpu_ids_b,
                "{arch:?}/{dtype:?} greedy generation mismatch (shared KV prefix reuse)"
            );
            // Repeated prompt reuses entire prefix `[1, 3, 5, 7]`.
            let gpu_ids_b_again = generate_gpu(&mut gpu, &prompt_b, &opts).unwrap();
            assert_eq!(
                cpu_ids_b, gpu_ids_b_again,
                "{arch:?}/{dtype:?} greedy generation mismatch (full KV prefix reuse)"
            );

            let _ = std::fs::remove_file(&path);
        }
    }

    #[test]
    fn gpu_forward_partial_ngl_split_and_lora_hotswap_and_vram_budget() {
        if CudaDeviceHandle::new().is_err() {
            eprintln!("skipping GPU offload/LoRA test: no CUDA device");
            return;
        }
        let path = write_synthetic_model(Architecture::Llama, DType::F32, false);
        let model = Model::open(&path).unwrap();

        // Partial offload: 1 layer on GPU, 1 layer on CPU (and 0 layers on GPU).
        for gpu_layers in [0usize, 1, 2] {
            let mut cpu = InferenceSession::new(&model);
            let mut hybrid = GpuForwardPass::with_gpu_layers(&model, gpu_layers).unwrap();
            assert_eq!(hybrid.offload_plan().gpu_layers(), gpu_layers);
            for (pos, tok) in [2u32, 4, 6].into_iter().enumerate() {
                let c = cpu.forward(tok, pos).unwrap();
                let h = hybrid.forward(tok, pos).unwrap();
                for (a, b) in c.iter().zip(&h) {
                    assert!(
                        (a - b).abs() < 1e-3,
                        "ngl={gpu_layers} diff {}",
                        (a - b).abs()
                    );
                }
            }
        }

        // GPU-resident LoRA hot-swap parity against CPU LoRA across 2 tokens
        // (both attention Q and FFN down projections).
        let mut gpu = GpuForwardPass::new(&model).unwrap();
        let mut cpu = InferenceSession::new(&model);
        let _ = gpu.forward(1, 0).unwrap();
        let base_logits = gpu.forward(3, 1).unwrap();
        gpu.reset();

        let adapter = LoraAdapter::new(
            "blk.0.attn_q.weight",
            2,
            4.0,
            vec![0.25f32; 2 * 32],
            vec![0.5f32; 32 * 2],
        )
        .unwrap();
        model.install_lora("boost", vec![adapter]).unwrap();

        let _ = cpu.forward(1, 0).unwrap();
        let cpu_lora = cpu.forward(3, 1).unwrap();
        let _ = gpu.forward(1, 0).unwrap();
        let gpu_lora = gpu.forward(3, 1).unwrap();
        for (c, g) in cpu_lora.iter().zip(&gpu_lora) {
            assert!((c - g).abs() < 1e-3, "LoRA cpu={c} gpu={g}");
        }
        assert!(
            base_logits
                .iter()
                .zip(&gpu_lora)
                .any(|(a, b)| (a - b).abs() > 1e-4),
            "LoRA adapter should change GPU logits"
        );

        // Deactivate LoRA and verify GPU returns to exact base logits.
        model.deactivate_lora().unwrap();
        gpu.reset();
        let _ = gpu.forward(1, 0).unwrap();
        let restored = gpu.forward(3, 1).unwrap();
        for (a, b) in base_logits.iter().zip(&restored) {
            assert!(
                (a - b).abs() < 1e-5,
                "deactivated LoRA must restore base logits"
            );
        }

        // Tiny VRAM ceiling must fail cleanly.
        assert!(GpuForwardPass::with_config(&model, 2, Some(64)).is_err());

        // Error paths on invalid token/position.
        gpu.reset();
        assert!(matches!(
            gpu.forward(999, 0),
            Err(RuntimeError::TokenId { .. })
        ));
        assert!(matches!(
            gpu.forward(0, 99),
            Err(RuntimeError::ContextLength { .. })
        ));
        assert!(matches!(
            gpu.forward(0, 2),
            Err(RuntimeError::Generation(_))
        ));

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn sliding_window_ring_buffer_keeps_constant_vram_and_matches_cpu_across_wraps() {
        if CudaDeviceHandle::new().is_err() {
            return;
        }
        // Build a synthetic Gemma 3 model whose layers are all sliding-window (window=4,
        // sliding_window_pattern=1 so every layer is local) with 100k context_length.
        // Verify VRAM only allocates 4 KV slots per layer (not 100_000!) and CPU/GPU
        // logits match across 10 steps (multiple full ring-buffer wraps).
        let path = temp_gguf_path("ring_kv");
        let mut writer = GgufWriter::new(GgufVersion::V3);
        let hidden = 16usize;
        let intermediate = 32usize;
        let heads = 2usize;
        let kv_heads = 2usize;
        let head_dim = 8usize;
        let vocab = 16usize;
        let qdim = heads * head_dim;
        let kdim = kv_heads * head_dim;

        writer
            .set_metadata(
                "general.architecture",
                MetadataValue::String("gemma3".into()),
            )
            .unwrap();
        writer
            .set_metadata("gemma3.block_count", MetadataValue::Uint32(1))
            .unwrap();
        writer
            .set_metadata("gemma3.context_length", MetadataValue::Uint32(100_000))
            .unwrap();
        writer
            .set_metadata(
                "gemma3.embedding_length",
                MetadataValue::Uint32(hidden as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                "gemma3.feed_forward_length",
                MetadataValue::Uint32(intermediate as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                "gemma3.attention.head_count",
                MetadataValue::Uint32(heads as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                "gemma3.attention.head_count_kv",
                MetadataValue::Uint32(kv_heads as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                "gemma3.attention.key_length",
                MetadataValue::Uint32(head_dim as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                "gemma3.attention.value_length",
                MetadataValue::Uint32(head_dim as u32),
            )
            .unwrap();
        writer
            .set_metadata("gemma3.attention.sliding_window", MetadataValue::Uint32(4))
            .unwrap();
        writer
            .set_metadata(
                "gemma3.attention.sliding_window_pattern",
                MetadataValue::Uint32(1),
            )
            .unwrap();
        writer
            .set_metadata(
                "gemma3.attention.layer_norm_rms_epsilon",
                MetadataValue::Float32(1e-5),
            )
            .unwrap();
        writer
            .set_metadata("gemma3.rope.freq_base", MetadataValue::Float32(10_000.0))
            .unwrap();

        let ones = vec![1.0f32; hidden];
        let ones_hd = vec![1.0f32; head_dim];
        writer
            .add_tensor(
                "token_embd.weight",
                vec![hidden as u64, vocab as u64],
                DType::F32,
                f32_bytes(&det_weights(1, vocab, hidden)),
            )
            .unwrap();
        writer
            .add_tensor(
                "output_norm.weight",
                vec![hidden as u64],
                DType::F32,
                f32_bytes(&ones),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.attn_norm.weight",
                vec![hidden as u64],
                DType::F32,
                f32_bytes(&ones),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.attn_q_norm.weight",
                vec![head_dim as u64],
                DType::F32,
                f32_bytes(&ones_hd),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.attn_k_norm.weight",
                vec![head_dim as u64],
                DType::F32,
                f32_bytes(&ones_hd),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.post_attention_norm.weight",
                vec![hidden as u64],
                DType::F32,
                f32_bytes(&ones),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.ffn_norm.weight",
                vec![hidden as u64],
                DType::F32,
                f32_bytes(&ones),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.post_ffw_norm.weight",
                vec![hidden as u64],
                DType::F32,
                f32_bytes(&ones),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.attn_q.weight",
                vec![hidden as u64, qdim as u64],
                DType::F32,
                f32_bytes(&det_weights(2, qdim, hidden)),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.attn_k.weight",
                vec![hidden as u64, kdim as u64],
                DType::F32,
                f32_bytes(&det_weights(3, kdim, hidden)),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.attn_v.weight",
                vec![hidden as u64, kdim as u64],
                DType::F32,
                f32_bytes(&det_weights(4, kdim, hidden)),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.attn_output.weight",
                vec![qdim as u64, hidden as u64],
                DType::F32,
                f32_bytes(&det_weights(5, hidden, qdim)),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.ffn_gate.weight",
                vec![hidden as u64, intermediate as u64],
                DType::F32,
                f32_bytes(&det_weights(6, intermediate, hidden)),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.ffn_up.weight",
                vec![hidden as u64, intermediate as u64],
                DType::F32,
                f32_bytes(&det_weights(7, intermediate, hidden)),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.ffn_down.weight",
                vec![intermediate as u64, hidden as u64],
                DType::F32,
                f32_bytes(&det_weights(8, hidden, intermediate)),
            )
            .unwrap();
        let mut f = std::fs::File::create(&path).unwrap();
        writer.write_to(&mut f).unwrap();

        let model = Model::open(&path).unwrap();
        let mut cpu = InferenceSession::new(&model);
        let mut gpu = GpuForwardPass::new(&model).unwrap();
        // Constant VRAM: even with context_length = 100_000, VRAM stays < 1 MiB.
        assert!(
            gpu.vram_allocated_bytes() < 1024 * 1024,
            "unexpected VRAM {}",
            gpu.vram_allocated_bytes()
        );
        assert_eq!(gpu.max_seq(), 100_000);

        for pos in 0..10usize {
            let tok = (pos % vocab) as u32;
            let cpu_logits = cpu.forward(tok, pos).unwrap();
            let gpu_logits = gpu.forward(tok, pos).unwrap();
            for (c, g) in cpu_logits.iter().zip(&gpu_logits) {
                assert!(
                    (c - g).abs() < 1e-3,
                    "ring-buffer parity pos={pos} cpu={c} gpu={g}"
                );
            }
        }
        let _ = std::fs::remove_file(&path);
    }
}
