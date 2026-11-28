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
use quarrel_backend_cuda::{CudaDeviceHandle, CudaError, CudaSlice, LayerOffloadPlan};
use quarrel_gguf::DType;
use std::collections::HashMap;

enum GpuWeight {
    F32(CudaSlice<f32>),
    F16(CudaSlice<u16>),
    Q4K(CudaSlice<u8>),
    Q8_0(CudaSlice<u8>),
    Q4_0(CudaSlice<u8>),
    Q6K(CudaSlice<u8>),
}

impl GpuWeight {
    fn matvec(
        &self,
        cuda: &CudaDeviceHandle,
        x: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<CudaSlice<f32>, CudaError> {
        match self {
            Self::F32(w) => cuda.matvec_f32_dev(w, x, rows, cols),
            Self::F16(w) => cuda.matvec_f16_dev(w, x, rows, cols),
            Self::Q4K(w) => cuda.matvec_q4_k_dev(w, x, rows, cols),
            Self::Q8_0(w) => cuda.matvec_q8_0_dev(w, x, rows, cols),
            Self::Q4_0(w) => cuda.matvec_q4_0_dev(w, x, rows, cols),
            Self::Q6K(w) => cuda.matvec_q6_k_dev(w, x, rows, cols),
        }
    }
}

/// GPU-resident forward pass with optional partial `-ngl` offload and LoRA hot-swap.
pub struct GpuForwardPass<'a> {
    model: &'a Model,
    cuda: CudaDeviceHandle,
    plan: LayerOffloadPlan,
    /// Projection weights stored on device in their compact native/FP16 form.
    weights: HashMap<String, (GpuWeight, usize, usize)>,
    /// 1-D normalization vectors kept in FP32 on device.
    norms: HashMap<String, CudaSlice<f32>>,
    /// Device-resident merged LoRA weights, invalidated when `lora_revision` changes.
    lora_weights: HashMap<String, (CudaSlice<f32>, usize, usize)>,
    lora_revision: u64,
    /// Per-GPU-layer KV cache on device.
    kv_keys: Vec<CudaSlice<f32>>,
    kv_values: Vec<CudaSlice<f32>>,
    /// CPU fallback session for trailing layers (`gpu_layers..block_count`).
    cpu_tail: InferenceSession<'a>,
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

        let mut weights = HashMap::new();
        let mut norms = HashMap::new();

        for layer in 0..plan.gpu_layers() {
            let prefix = format!("blk.{layer}");
            let layer_norms = model.layer_norms(layer);
            norms.insert(
                format!("{prefix}.attn_norm"),
                cuda.upload_f32(&layer_norms.attn).map_err(map_cuda)?,
            );
            norms.insert(
                format!("{prefix}.ffn_norm"),
                cuda.upload_f32(&layer_norms.ffn).map_err(map_cuda)?,
            );
            if let Some(qn) = &layer_norms.q {
                norms.insert(
                    format!("{prefix}.attn_q_norm"),
                    cuda.upload_f32(qn).map_err(map_cuda)?,
                );
            }
            if let Some(kn) = &layer_norms.k {
                norms.insert(
                    format!("{prefix}.attn_k_norm"),
                    cuda.upload_f32(kn).map_err(map_cuda)?,
                );
            }
            if let Some(pa) = &layer_norms.post_attn {
                norms.insert(
                    format!("{prefix}.post_attn_norm"),
                    cuda.upload_f32(pa).map_err(map_cuda)?,
                );
            }
            if let Some(pf) = &layer_norms.post_ffw {
                norms.insert(
                    format!("{prefix}.post_ffw_norm"),
                    cuda.upload_f32(pf).map_err(map_cuda)?,
                );
            }

            for (suffix, rows, cols) in [
                ("attn_q.weight", qdim, hidden),
                ("attn_k.weight", kdim, hidden),
                ("attn_v.weight", vdim, hidden),
                ("attn_output.weight", hidden, qdim),
                ("ffn_gate.weight", intermediate, hidden),
                ("ffn_up.weight", intermediate, hidden),
                ("ffn_down.weight", hidden, intermediate),
            ] {
                let name = format!("{prefix}.{suffix}");
                let w = upload_projection(model, &cuda, &name, rows, cols)?;
                weights.insert(name, (w, rows, cols));
            }
        }

        // Only upload final output norm & lm_head when all layers run on GPU;
        // when trailing layers run on CPU, final norm + logits run on CPU without
        // an extra host->device round-trip.
        if plan.cpu_layers() == 0 {
            norms.insert(
                "output_norm".to_owned(),
                cuda.upload_f32(model.output_norm()).map_err(map_cuda)?,
            );
            let lm_name = model.lm_head_tensor_name();
            let lm_w = upload_projection(model, &cuda, lm_name, config.vocab_size, hidden)?;
            weights.insert(lm_name.to_owned(), (lm_w, config.vocab_size, hidden));
        }

        // Device-resident KV cache for offloaded layers only.
        let mut kv_keys = Vec::with_capacity(plan.gpu_layers());
        let mut kv_values = Vec::with_capacity(plan.gpu_layers());
        let max_seq = config.context_length;
        for _ in 0..plan.gpu_layers() {
            kv_keys.push(cuda.alloc_f32(max_seq * kdim).map_err(map_cuda)?);
            kv_values.push(cuda.alloc_f32(max_seq * vdim).map_err(map_cuda)?);
        }

        let lora_revision = model.lora_revision()?;
        let cpu_tail = InferenceSession::new(model);

        Ok(Self {
            model,
            cuda,
            plan,
            weights,
            norms,
            lora_weights: HashMap::new(),
            lora_revision,
            kv_keys,
            kv_values,
            cpu_tail,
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

    /// Persistent VRAM currently accounted for weights, norms and KV buffers.
    #[must_use]
    pub fn vram_allocated_bytes(&self) -> u64 {
        self.cuda.vram_allocated_bytes()
    }

    /// Reset the KV cache so the next token starts at position zero.
    pub fn reset(&mut self) {
        self.kv_len = 0;
        self.cpu_tail.reset();
    }

    fn sync_lora_cache(&mut self) -> Result<(), RuntimeError> {
        let rev = self.model.lora_revision()?;
        if rev != self.lora_revision {
            self.lora_weights.clear();
            self.lora_revision = rev;
        }
        Ok(())
    }

    fn project_dev(
        &mut self,
        name: &str,
        x: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<CudaSlice<f32>, RuntimeError> {
        if let Some(merged) = self.model.merged_lora_weight(name)? {
            if !self.lora_weights.contains_key(name) {
                let d_w = self.cuda.upload_f32(&merged).map_err(map_cuda)?;
                self.lora_weights.insert(name.to_owned(), (d_w, rows, cols));
            }
            let (d_w, r, c) = &self.lora_weights[name];
            return self.cuda.matvec_f32_dev(d_w, x, *r, *c).map_err(map_cuda);
        }
        let (w, r, c) = self.weights.get(name).ok_or_else(|| {
            RuntimeError::Generation(format!("missing GPU weight tensor {name:?}"))
        })?;
        w.matvec(&self.cuda, x, *r, *c).map_err(map_cuda)
    }

    /// Run one token through the model and return unnormalized logits.
    ///
    /// # Errors
    ///
    /// Returns an error for out-of-range tokens or positions, non-sequential
    /// positions, or CUDA execution failures.
    pub fn forward(&mut self, token: u32, position: usize) -> Result<Vec<f32>, RuntimeError> {
        self.sync_lora_cache()?;
        let config = self.model.config();
        let hidden = config.hidden_size;
        let intermediate = config.intermediate_size;
        let qdim = config.query_dim();
        let kdim = config.key_dim();
        let vdim = config.value_dim();
        let eps = config.rms_epsilon;
        let gemma = config.architecture == Architecture::Gemma3;

        if token as usize >= config.vocab_size {
            return Err(RuntimeError::TokenId {
                id: token,
                vocab_size: config.vocab_size,
            });
        }
        if position >= config.context_length {
            return Err(RuntimeError::ContextLength {
                actual: position + 1,
                limit: config.context_length,
            });
        }
        if position != self.kv_len {
            return Err(RuntimeError::Generation(format!(
                "session at {}, cannot run {position}",
                self.kv_len
            )));
        }

        // Token embedding on CPU (never materialises the vocabulary table).
        let mut x_host = vec![0.0f32; hidden];
        self.model.embedding(token, &mut x_host)?;
        if gemma {
            let scale = (hidden as f32).sqrt();
            for v in &mut x_host {
                *v *= scale;
            }
        }

        // Pure CPU split (`gpu_layers == 0`): execute every layer on CPU directly.
        if self.plan.gpu_layers() == 0 {
            for layer in 0..config.block_count {
                self.cpu_tail.run_layer(layer, position, &mut x_host)?;
            }
            let logits = self.cpu_tail.run_final_logits(&x_host)?;
            self.kv_len += 1;
            return Ok(logits);
        }

        let mut x = self.cuda.upload_f32(&x_host).map_err(map_cuda)?;

        let rotary = config.rope_dimension;
        let neox = config.rope_type() == RopeType::NeoX;
        let scale_attn = config.attention_scale();

        for layer in 0..self.plan.gpu_layers() {
            let prefix = format!("blk.{layer}");
            let theta = config.rope_theta_for_layer(layer);

            let w_attn = &self.norms[&format!("{prefix}.attn_norm")];
            let attn_norm_out = self
                .cuda
                .rmsnorm_dev(&x, w_attn, eps, hidden)
                .map_err(map_cuda)?;

            let mut q = self.project_dev(
                &format!("{prefix}.attn_q.weight"),
                &attn_norm_out,
                qdim,
                hidden,
            )?;
            let mut k = self.project_dev(
                &format!("{prefix}.attn_k.weight"),
                &attn_norm_out,
                kdim,
                hidden,
            )?;
            let v = self.project_dev(
                &format!("{prefix}.attn_v.weight"),
                &attn_norm_out,
                vdim,
                hidden,
            )?;

            if gemma {
                if let Some(wq_norm) = self.norms.get(&format!("{prefix}.attn_q_norm")) {
                    self.cuda
                        .head_rmsnorm_dev(
                            &mut q,
                            wq_norm,
                            config.head_count,
                            config.key_length,
                            eps,
                        )
                        .map_err(map_cuda)?;
                }
                if let Some(wk_norm) = self.norms.get(&format!("{prefix}.attn_k_norm")) {
                    self.cuda
                        .head_rmsnorm_dev(
                            &mut k,
                            wk_norm,
                            config.head_count_kv,
                            config.key_length,
                            eps,
                        )
                        .map_err(map_cuda)?;
                }
            }

            self.cuda
                .rope_dev(
                    &mut q,
                    config.head_count,
                    config.key_length,
                    rotary,
                    position,
                    theta,
                    neox,
                )
                .map_err(map_cuda)?;
            self.cuda
                .rope_dev(
                    &mut k,
                    config.head_count_kv,
                    config.key_length,
                    rotary,
                    position,
                    theta,
                    neox,
                )
                .map_err(map_cuda)?;

            if gemma {
                let q_scale = 1.0 / (config.key_length as f32).sqrt();
                self.cuda
                    .scale_in_place_dev(&mut q, q_scale)
                    .map_err(map_cuda)?;
            }

            // Append K/V directly into the device-resident KV cache slot.
            self.cuda
                .kv_write_dev(&mut self.kv_keys[layer], &k, position, kdim)
                .map_err(map_cuda)?;
            self.cuda
                .kv_write_dev(&mut self.kv_values[layer], &v, position, vdim)
                .map_err(map_cuda)?;

            let window = config.attention_window(layer);
            let start_pos = position.saturating_sub(window.saturating_sub(1));
            let seq_len = position + 1;
            let attended = self
                .cuda
                .attention_window_dev(
                    &q,
                    &self.kv_keys[layer],
                    &self.kv_values[layer],
                    config.head_count,
                    config.head_count_kv,
                    config.key_length,
                    start_pos,
                    seq_len,
                    scale_attn,
                )
                .map_err(map_cuda)?;

            let mut attn_out = self.project_dev(
                &format!("{prefix}.attn_output.weight"),
                &attended,
                hidden,
                qdim,
            )?;

            if gemma && let Some(wpa) = self.norms.get(&format!("{prefix}.post_attn_norm")) {
                attn_out = self
                    .cuda
                    .rmsnorm_dev(&attn_out, wpa, eps, hidden)
                    .map_err(map_cuda)?;
            }

            self.cuda
                .add_assign_dev(&mut x, &attn_out, hidden)
                .map_err(map_cuda)?;

            let w_ffn = &self.norms[&format!("{prefix}.ffn_norm")];
            let ffn_normed = self
                .cuda
                .rmsnorm_dev(&x, w_ffn, eps, hidden)
                .map_err(map_cuda)?;

            let gate = self.project_dev(
                &format!("{prefix}.ffn_gate.weight"),
                &ffn_normed,
                intermediate,
                hidden,
            )?;
            let up = self.project_dev(
                &format!("{prefix}.ffn_up.weight"),
                &ffn_normed,
                intermediate,
                hidden,
            )?;

            let activated = if gemma {
                self.cuda
                    .geglu_tanh_dev(&gate, &up, intermediate)
                    .map_err(map_cuda)?
            } else {
                self.cuda
                    .swiglu_dev(&gate, &up, intermediate)
                    .map_err(map_cuda)?
            };

            let mut ffn_out = self.project_dev(
                &format!("{prefix}.ffn_down.weight"),
                &activated,
                hidden,
                intermediate,
            )?;

            if gemma && let Some(wpf) = self.norms.get(&format!("{prefix}.post_ffw_norm")) {
                ffn_out = self
                    .cuda
                    .rmsnorm_dev(&ffn_out, wpf, eps, hidden)
                    .map_err(map_cuda)?;
            }

            self.cuda
                .add_assign_dev(&mut x, &ffn_out, hidden)
                .map_err(map_cuda)?;
        }

        // Hybrid split: download activation once at the GPU→CPU boundary and
        // finish trailing layers + logits on CPU.
        if self.plan.cpu_layers() > 0 {
            let mut x_tail = self.cuda.download_f32(&x).map_err(map_cuda)?;
            for layer in self.plan.gpu_layers()..config.block_count {
                self.cpu_tail.run_layer(layer, position, &mut x_tail)?;
            }
            let logits = self.cpu_tail.run_final_logits(&x_tail)?;
            self.kv_len += 1;
            return Ok(logits);
        }

        // Full GPU path: final RMSNorm + lm_head on device, download logits.
        let won = &self.norms["output_norm"];
        let normed = self
            .cuda
            .rmsnorm_dev(&x, won, eps, hidden)
            .map_err(map_cuda)?;
        let lm_name = self.model.lm_head_tensor_name();
        let logits_dev = self.project_dev(lm_name, &normed, config.vocab_size, hidden)?;
        let logits = self.cuda.download_f32(&logits_dev).map_err(map_cuda)?;
        self.kv_len += 1;
        Ok(logits)
    }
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
        DType::Q4_K => Ok(GpuWeight::Q4K(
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

            // Reset + generate_gpu parity with CPU generate.
            let opts = GenerationOptions {
                max_new_tokens: 4,
                temperature: 0.0,
                stop_on_eos: false,
                ..GenerationOptions::default()
            };
            let cpu_ids = generate(&mut cpu, &[1, 3], &opts).unwrap();
            let gpu_ids = generate_gpu(&mut gpu, &[1, 3], &opts).unwrap();
            assert_eq!(
                cpu_ids, gpu_ids,
                "{arch:?}/{dtype:?} greedy generation mismatch"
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
}
