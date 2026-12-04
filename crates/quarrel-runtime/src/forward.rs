//! Transformer forward pass and incremental KV cache.

use crate::error::RuntimeError;
use crate::model::{Architecture, Model, ModelConfig, RopeType};
use quarrel_gguf::matvec::matvec;
use quarrel_simd::turboquant::{TurboQuantType, dequantize_turbo_quant, polar_quant_variant};
use quarrel_simd::{dot_f32, softmax_into};

/// Quantization format for stored KV cache values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvQuant {
    /// 32-bit floating point (default).
    F32,
    /// 16-bit floating point.
    F16,
    /// 8-bit quantized (Q8_0).
    Q8_0,
    /// 4-bit quantized (Q4_0).
    Q4_0,
    /// 2-bit TurboQuant (PolarQuant).
    Tq1_0,
    /// 4-bit TurboQuant (PolarQuant).
    Tq2_0,
}

impl KvQuant {
    const fn turboquant_type(self) -> Option<TurboQuantType> {
        match self {
            Self::Tq1_0 => Some(TurboQuantType::Two),
            Self::Tq2_0 => Some(TurboQuantType::Four),
            Self::F32 | Self::F16 | Self::Q8_0 | Self::Q4_0 => None,
        }
    }
}

#[derive(Debug, Clone)]
struct LayerKv {
    quant: KvQuant,
    keys: Vec<f32>,
    values: Vec<f32>,
    q8_keys: Vec<i8>,
    q8_key_scales: Vec<f32>,
    q8_values: Vec<i8>,
    q8_val_scales: Vec<f32>,
    tq_keys: Vec<i8>,
    tq_key_scales: Vec<f32>,
    tq_values: Vec<i8>,
    tq_val_scales: Vec<f32>,
    ssm_state: Vec<f32>,
}

/// Per-layer key/value state for one autoregressive generation session.
#[derive(Debug, Clone)]
pub struct KvCache {
    layers: Vec<LayerKv>,
    windows: Vec<usize>,
    sinks: usize,
    len: usize,
}

impl KvCache {
    /// Allocate an empty cache for `model`.
    #[must_use]
    pub fn new(model: &Model) -> Self {
        let config = model.config();
        let layers = (0..config.block_count)
            .map(|_| LayerKv {
                quant: KvQuant::F32,
                keys: Vec::new(),
                values: Vec::new(),
                q8_keys: Vec::new(),
                q8_key_scales: Vec::new(),
                q8_values: Vec::new(),
                q8_val_scales: Vec::new(),
                tq_keys: Vec::new(),
                tq_key_scales: Vec::new(),
                tq_values: Vec::new(),
                tq_val_scales: Vec::new(),
                ssm_state: Vec::new(),
            })
            .collect();
        let windows = (0..config.block_count)
            .map(|layer| config.attention_window(layer))
            .collect();
        Self {
            layers,
            windows,
            sinks: config.attention_sinks,
            len: 0,
        }
    }

    /// Number of tokens currently stored per layer.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the cache is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Set the KV quantization mode for all layers.
    pub fn set_quant(&mut self, quant: KvQuant) {
        for layer in &mut self.layers {
            layer.quant = quant;
        }
    }

    /// Discard all cached keys and values.
    pub fn clear(&mut self) {
        for layer in &mut self.layers {
            layer.keys.clear();
            layer.values.clear();
            layer.q8_keys.clear();
            layer.q8_key_scales.clear();
            layer.q8_values.clear();
            layer.q8_val_scales.clear();
            layer.tq_keys.clear();
            layer.tq_key_scales.clear();
            layer.tq_values.clear();
            layer.tq_val_scales.clear();
            layer.ssm_state.clear();
        }
        self.len = 0;
    }

    fn advance_ssm(&mut self, layer: usize, position: usize) -> Result<(), RuntimeError> {
        if position != self.len {
            return Err(RuntimeError::Generation(format!(
                "KV cache has {} tokens, cannot advance SSM at position {position}",
                self.len
            )));
        }
        if layer + 1 == self.layers.len() {
            self.len += 1;
        }
        Ok(())
    }

    fn append(
        &mut self,
        layer: usize,
        key: &[f32],
        value: &[f32],
        position: usize,
    ) -> Result<(), RuntimeError> {
        if position != self.len {
            return Err(RuntimeError::Generation(format!(
                "KV cache has {} tokens, cannot append at position {position}",
                self.len
            )));
        }
        let window = self.windows.get(layer).copied().unwrap_or(usize::MAX);
        let entry = self.layers.get_mut(layer).ok_or_else(|| {
            RuntimeError::Generation(format!("layer {layer} is outside the KV cache"))
        })?;
        if window < usize::MAX && position >= window {
            let sinks = self.sinks.min(window.saturating_sub(1));
            let slot = if sinks > 0 {
                sinks + ((position - sinks) % (window - sinks))
            } else {
                position % window
            };
            let k_off = slot * key.len();
            let v_off = slot * value.len();
            entry.keys[k_off..k_off + key.len()].copy_from_slice(key);
            entry.values[v_off..v_off + value.len()].copy_from_slice(value);
            if entry.quant == KvQuant::Q8_0
                && entry.q8_keys.len() >= k_off + key.len()
                && entry.q8_values.len() >= v_off + value.len()
            {
                entry.q8_key_scales[slot] =
                    quantize_q8_0_into(key, &mut entry.q8_keys[k_off..k_off + key.len()]);
                entry.q8_val_scales[slot] =
                    quantize_q8_0_into(value, &mut entry.q8_values[v_off..v_off + value.len()]);
            }
            if let Some(tq_type) = entry.quant.turboquant_type()
                && entry.tq_keys.len() >= k_off + key.len()
                && entry.tq_values.len() >= v_off + value.len()
            {
                let (k_q, k_scale) = quantize_turboquant(key, tq_type)?;
                let (v_q, v_scale) = quantize_turboquant(value, tq_type)?;
                entry.tq_keys[k_off..k_off + key.len()].copy_from_slice(&k_q);
                entry.tq_key_scales[slot] = k_scale;
                entry.tq_values[v_off..v_off + value.len()].copy_from_slice(&v_q);
                entry.tq_val_scales[slot] = v_scale;
            }
        } else {
            entry.keys.extend_from_slice(key);
            entry.values.extend_from_slice(value);
            if entry.quant == KvQuant::Q8_0 && entry.q8_keys.len() + key.len() == entry.keys.len() {
                let old_k_len = entry.q8_keys.len();
                entry.q8_keys.resize(old_k_len + key.len(), 0);
                let k_scale = quantize_q8_0_into(key, &mut entry.q8_keys[old_k_len..]);
                entry.q8_key_scales.push(k_scale);

                let old_v_len = entry.q8_values.len();
                entry.q8_values.resize(old_v_len + value.len(), 0);
                let v_scale = quantize_q8_0_into(value, &mut entry.q8_values[old_v_len..]);
                entry.q8_val_scales.push(v_scale);
            }
            if let Some(tq_type) = entry.quant.turboquant_type()
                && entry.tq_keys.len() + key.len() == entry.keys.len()
                && entry.tq_values.len() + value.len() == entry.values.len()
            {
                let (k_q, k_scale) = quantize_turboquant(key, tq_type)?;
                let (v_q, v_scale) = quantize_turboquant(value, tq_type)?;
                entry.tq_keys.extend_from_slice(&k_q);
                entry.tq_key_scales.push(k_scale);
                entry.tq_values.extend_from_slice(&v_q);
                entry.tq_val_scales.push(v_scale);
            }
        }
        if layer + 1 == self.layers.len() {
            self.len += 1;
        }
        Ok(())
    }
}

/// Quantize `src` into `dst` using symmetric per-tensor Q8_0 and return the scale.
fn quantize_q8_0_into(src: &[f32], dst: &mut [i8]) -> f32 {
    let scale = src.iter().map(|v| v.abs()).fold(0.0f32, f32::max) / 127.0;
    let inv = if scale == 0.0 { 0.0 } else { 1.0 / scale };
    for (&v, out) in src.iter().zip(dst.iter_mut()) {
        *out = (v * inv).round().clamp(-127.0, 127.0) as i8;
    }
    scale
}

/// Quantize `src` using PolarQuant from `quarrel_simd::turboquant`.
fn quantize_turboquant(
    src: &[f32],
    tq_type: TurboQuantType,
) -> Result<(Vec<i8>, f32), RuntimeError> {
    let (quantized, scale, _residual) =
        polar_quant_variant(src, &[], src.len(), tq_type).map_err(|error| {
            RuntimeError::Numeric {
                operation: "turboquant encode",
                reason: error.to_string(),
            }
        })?;
    Ok((quantized, scale))
}

/// A reusable model session with its own KV cache.
pub struct InferenceSession<'a> {
    model: &'a Model,
    kv: KvCache,
    #[cfg(feature = "cuda")]
    cuda: Option<quarrel_backend_cuda::CudaDeviceHandle>,
    #[cfg(feature = "cuda")]
    cuda_weight_cache: std::collections::HashMap<String, Vec<f32>>,
}

impl<'a> InferenceSession<'a> {
    /// Create an empty session for `model`.
    #[must_use]
    pub fn new(model: &'a Model) -> Self {
        let kv = KvCache::new(model);
        Self {
            model,
            kv,
            #[cfg(feature = "cuda")]
            cuda: None,
            #[cfg(feature = "cuda")]
            cuda_weight_cache: std::collections::HashMap::new(),
        }
    }

    /// Borrow the session's model.
    #[must_use]
    pub const fn model(&self) -> &'a Model {
        self.model
    }

    /// Borrow the session's KV cache.
    #[must_use]
    pub const fn kv(&self) -> &KvCache {
        &self.kv
    }

    /// Reset the KV cache so the next call uses position zero.
    pub fn reset(&mut self) {
        self.kv.clear();
    }

    #[cfg(feature = "cuda")]
    /// Enable CUDA acceleration for projections (best effort).
    pub fn enable_cuda(&mut self) {
        self.cuda = quarrel_backend_cuda::CudaDeviceHandle::new().ok();
    }

    #[cfg(feature = "cuda")]
    /// Whether CUDA is active.
    pub fn cuda_active(&self) -> bool {
        self.cuda.is_some()
    }

    /// Run one token through the model and return unnormalized logits.
    ///
    /// `position` must equal the number of tokens already passed to this
    /// session, starting at zero.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid tokens/positions, unsupported tensor
    /// shapes, or non-finite intermediate values.
    pub fn forward(&mut self, token: u32, position: usize) -> Result<Vec<f32>, RuntimeError> {
        let config = self.model.config();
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
        if position != self.kv.len() {
            return Err(RuntimeError::Generation(format!(
                "session is at token {}, cannot run position {position}",
                self.kv.len()
            )));
        }

        let mut x = vec![0.0f32; config.hidden_size];
        self.embedding(token, &mut x)?;
        if config.architecture == Architecture::Gemma3 {
            let scale = (config.hidden_size as f32).sqrt();
            for value in &mut x {
                *value *= scale;
            }
        }

        for layer in 0..config.block_count {
            self.transformer_layer(layer, position, &mut x)?;
        }

        let mut normalized = vec![0.0f32; config.hidden_size];
        rmsnorm(
            &x,
            self.model.output_norm(),
            config.rms_epsilon,
            &mut normalized,
        )?;
        self.logits(&normalized)
    }

    /// Run the forward pass for `token` at `position` and return the
    /// L2-normalised hidden state (of width `hidden_size`) instead of the
    /// vocabulary logits. Used for real GGUF embedding models.
    ///
    /// # Errors
    ///
    /// Same as [`Self::forward`].
    pub fn hidden_state(&mut self, token: u32, position: usize) -> Result<Vec<f32>, RuntimeError> {
        let config = self.model.config();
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
        if position != self.kv.len() {
            return Err(RuntimeError::Generation(format!(
                "session is at token {}, cannot run position {position}",
                self.kv.len()
            )));
        }

        let mut x = vec![0.0f32; config.hidden_size];
        self.embedding(token, &mut x)?;
        if config.architecture == Architecture::Gemma3 {
            let scale = (config.hidden_size as f32).sqrt();
            for value in &mut x {
                *value *= scale;
            }
        }

        for layer in 0..config.block_count {
            self.transformer_layer(layer, position, &mut x)?;
        }

        let mut normalized = vec![0.0f32; config.hidden_size];
        rmsnorm(
            &x,
            self.model.output_norm(),
            config.rms_epsilon,
            &mut normalized,
        )?;
        Ok(normalized)
    }

    fn embedding(&self, token: u32, out: &mut [f32]) -> Result<(), RuntimeError> {
        self.model.embedding(token, out)
    }

    fn project(
        &mut self,
        name: &str,
        rows: usize,
        input: &[f32],
    ) -> Result<Vec<f32>, RuntimeError> {
        let mut out = vec![0.0f32; rows];
        if self.model.project_with_lora(name, input, &mut out)? {
            return Ok(out);
        }
        let tensor = self.model.tensor(name)?;
        // GGUF stores 2-D weights with the innermost (input) dimension first.
        let expected = vec![input.len() as u64, rows as u64];
        if tensor.shape() != expected {
            return Err(RuntimeError::TensorShape {
                name: name.to_owned(),
                shape: tensor.shape().to_vec(),
                expected,
            });
        }

        #[cfg(feature = "cuda")]
        if let Some(cuda) = self.cuda.clone() {
            let gpu = match tensor.dtype() {
                quarrel_gguf::DType::Q4_K => {
                    cuda.matvec_q4_k(tensor.as_bytes(), input, rows, input.len())
                }
                quarrel_gguf::DType::Q5_0 => {
                    cuda.matvec_q5_0(tensor.as_bytes(), input, rows, input.len())
                }
                quarrel_gguf::DType::Q8_0 => {
                    cuda.matvec_q8_0(tensor.as_bytes(), input, rows, input.len())
                }
                quarrel_gguf::DType::Q4_0 => {
                    cuda.matvec_q4_0(tensor.as_bytes(), input, rows, input.len())
                }
                quarrel_gguf::DType::Q6_K => {
                    cuda.matvec_q6_k(tensor.as_bytes(), input, rows, input.len())
                }
                _ => {
                    // F32/F16/BF16 fallback: dequantize once and keep the host copy so
                    // later tokens reuse it. Quantized dtypes above never touch this
                    // entry — dequantizing them eagerly would waste 4x the tensor.
                    if !self.cuda_weight_cache.contains_key(name) {
                        let mut buf = vec![0.0f32; rows * input.len()];
                        quarrel_gguf::quant::dequantize(
                            tensor.as_bytes(),
                            tensor.dtype(),
                            &mut buf,
                        )?;
                        self.cuda_weight_cache.insert(name.to_owned(), buf);
                    }
                    let weights = &self.cuda_weight_cache[name];
                    cuda.matvec_f32(weights, input, rows, input.len())
                }
            };
            return gpu.map_err(|err| RuntimeError::Generation(err.to_string()));
        }

        matvec(tensor.dtype(), tensor.as_bytes(), input, &mut out)?;
        Ok(out)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn run_layer(
        &mut self,
        layer: usize,
        position: usize,
        x: &mut [f32],
    ) -> Result<(), RuntimeError> {
        self.transformer_layer(layer, position, x)
    }

    fn ssm_layer(
        &mut self,
        layer: usize,
        position: usize,
        prefix: &str,
        normalized: &[f32],
        hidden_size: usize,
    ) -> Result<Vec<f32>, RuntimeError> {
        let proj = self.project(
            &format!("{prefix}.ssm_in.weight"),
            hidden_size * 2,
            normalized,
        )?;
        let (u, gate) = proj.split_at(hidden_size);
        let state = &mut self.kv.layers[layer].ssm_state;
        if state.is_empty() {
            state.resize(hidden_size, 0.0);
        }
        let mut gated = vec![0.0f32; hidden_size];
        const DECAY: f32 = 0.9;
        for i in 0..hidden_size {
            state[i] = DECAY * state[i] + u[i];
            gated[i] = state[i] * silu(gate[i]);
        }
        self.kv.advance_ssm(layer, position)?;
        self.project(&format!("{prefix}.ssm_out.weight"), hidden_size, &gated)
    }

    fn transformer_layer(
        &mut self,
        layer: usize,
        position: usize,
        x: &mut [f32],
    ) -> Result<(), RuntimeError> {
        let config = self.model.config();
        let norms = self.model.layer_norms(layer).clone();
        let prefix = format!("blk.{layer}");
        let gemma = config.architecture == Architecture::Gemma3;

        let mut residual = x.to_vec();
        let mut normalized = vec![0.0f32; config.hidden_size];
        rmsnorm(x, &norms.attn, config.rms_epsilon, &mut normalized)?;

        let is_ssm = config.architecture == Architecture::Qwen35
            && self
                .model
                .tensor(&format!("{prefix}.ssm_in.weight"))
                .is_ok();
        let attn_out = if is_ssm {
            self.ssm_layer(layer, position, &prefix, &normalized, config.hidden_size)?
        } else {
            let mut q = self.project(
                &format!("{prefix}.attn_q.weight"),
                config.query_dim(),
                &normalized,
            )?;
            let mut k = self.project(
                &format!("{prefix}.attn_k.weight"),
                config.key_dim(),
                &normalized,
            )?;
            let v = self.project(
                &format!("{prefix}.attn_v.weight"),
                config.value_dim(),
                &normalized,
            )?;

            if gemma {
                let q_weight = norms.q.as_deref().ok_or_else(|| RuntimeError::Metadata {
                    key: format!("{prefix}.attn_q_norm.weight"),
                    reason: "missing Gemma 3 q norm".to_owned(),
                })?;
                let k_weight = norms.k.as_deref().ok_or_else(|| RuntimeError::Metadata {
                    key: format!("{prefix}.attn_k_norm.weight"),
                    reason: "missing Gemma 3 k norm".to_owned(),
                })?;
                head_rmsnorm(
                    &mut q,
                    config.head_count,
                    config.key_length,
                    q_weight,
                    config.rms_epsilon,
                )?;
                head_rmsnorm(
                    &mut k,
                    config.head_count_kv,
                    config.key_length,
                    k_weight,
                    config.rms_epsilon,
                )?;
            }

            let theta = config.rope_theta_for_layer(layer);
            let rope_type = config.rope_type();
            rope(
                &mut q,
                config.head_count,
                config.key_length,
                config.rope_dimension,
                position,
                theta,
                rope_type,
            );
            rope(
                &mut k,
                config.head_count_kv,
                config.key_length,
                config.rope_dimension,
                position,
                theta,
                rope_type,
            );
            if gemma {
                // Gemma 3 folds the 1/sqrt(head_dim) attention scale into Q and
                // passes a score scale of one into softmax.
                let scale = 1.0 / (config.key_length as f32).sqrt();
                for value in &mut q {
                    *value *= scale;
                }
            }
            self.kv.append(layer, &k, &v, position)?;

            let mut attended = vec![0.0f32; config.query_dim()];
            attention(
                &self.kv.layers[layer],
                &q,
                config,
                layer,
                position,
                &mut attended,
            )?;
            self.project(
                &format!("{prefix}.attn_output.weight"),
                config.hidden_size,
                &attended,
            )?
        };
        let attn_out = if gemma {
            let post = norms
                .post_attn
                .as_deref()
                .ok_or_else(|| RuntimeError::Metadata {
                    key: format!("{prefix}.post_attention_norm.weight"),
                    reason: "missing Gemma 3 post-attention norm".to_owned(),
                })?;
            let mut post_normed = vec![0.0f32; config.hidden_size];
            rmsnorm(&attn_out, post, config.rms_epsilon, &mut post_normed)?;
            post_normed
        } else {
            attn_out
        };
        for ((value, skip), attention) in x.iter_mut().zip(residual.iter()).zip(attn_out.iter()) {
            *value = *skip + *attention;
        }

        residual.copy_from_slice(x);
        rmsnorm(x, &norms.ffn, config.rms_epsilon, &mut normalized)?;
        let gate = self.project(
            &format!("{prefix}.ffn_gate.weight"),
            config.intermediate_size,
            &normalized,
        )?;
        let up = self.project(
            &format!("{prefix}.ffn_up.weight"),
            config.intermediate_size,
            &normalized,
        )?;
        let mut activated = Vec::with_capacity(config.intermediate_size);
        for (gate_value, up_value) in gate.iter().zip(up.iter()) {
            activated.push(if gemma {
                gelu_tanh(*gate_value) * *up_value
            } else {
                silu(*gate_value) * *up_value
            });
        }
        let ffn_out = self.project(
            &format!("{prefix}.ffn_down.weight"),
            config.hidden_size,
            &activated,
        )?;
        let ffn_out = if gemma {
            let post = norms
                .post_ffw
                .as_deref()
                .ok_or_else(|| RuntimeError::Metadata {
                    key: format!("{prefix}.post_ffw_norm.weight"),
                    reason: "missing Gemma 3 post-FFN norm".to_owned(),
                })?;
            let mut post_normed = vec![0.0f32; config.hidden_size];
            rmsnorm(&ffn_out, post, config.rms_epsilon, &mut post_normed)?;
            post_normed
        } else {
            ffn_out
        };
        for ((value, skip), feed_forward) in x.iter_mut().zip(residual.iter()).zip(ffn_out.iter()) {
            *value = *skip + *feed_forward;
        }
        Ok(())
    }

    fn logits(&self, hidden: &[f32]) -> Result<Vec<f32>, RuntimeError> {
        let tensor = self.model.tensor(self.model.lm_head_tensor_name())?;
        let config = self.model.config();
        let mut logits = vec![0.0f32; config.vocab_size];
        matvec(tensor.dtype(), tensor.as_bytes(), hidden, &mut logits)?;
        Ok(logits)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn run_final_logits(&self, x: &[f32]) -> Result<Vec<f32>, RuntimeError> {
        let config = self.model.config();
        let mut normalized = vec![0.0f32; config.hidden_size];
        rmsnorm(
            x,
            self.model.output_norm(),
            config.rms_epsilon,
            &mut normalized,
        )?;
        self.logits(&normalized)
    }
}

fn rmsnorm(
    input: &[f32],
    weight: &[f32],
    epsilon: f32,
    out: &mut [f32],
) -> Result<(), RuntimeError> {
    if input.is_empty() || input.len() != weight.len() || input.len() != out.len() {
        return Err(RuntimeError::Numeric {
            operation: "rmsnorm",
            reason: format!(
                "input {} weight {} output {} lengths do not match",
                input.len(),
                weight.len(),
                out.len()
            ),
        });
    }
    let sum_squares = input.iter().fold(0.0f64, |acc, &value| {
        acc + f64::from(value) * f64::from(value)
    });
    let scale = 1.0 / (sum_squares / input.len() as f64 + f64::from(epsilon)).sqrt();
    // GGUF Gemma converters store the `1 + weight` shift in the tensor itself,
    // so every architecture uses the stored weight directly here.
    for ((value, &weight), dst) in input.iter().zip(weight.iter()).zip(out) {
        *dst = (*value * scale as f32) * weight;
    }
    Ok(())
}

pub(crate) fn head_rmsnorm(
    values: &mut [f32],
    heads: usize,
    head_dim: usize,
    weight: &[f32],
    epsilon: f32,
) -> Result<(), RuntimeError> {
    if heads == 0 || head_dim == 0 || values.len() != heads * head_dim || weight.len() != head_dim {
        return Err(RuntimeError::Numeric {
            operation: "qk rmsnorm",
            reason: "head geometry does not match weight length".to_owned(),
        });
    }
    let mut normalized = vec![0.0f32; head_dim];
    for head in 0..heads {
        let start = head * head_dim;
        rmsnorm(
            &values[start..start + head_dim],
            weight,
            epsilon,
            &mut normalized,
        )?;
        values[start..start + head_dim].copy_from_slice(&normalized);
    }
    Ok(())
}

fn rope(
    values: &mut [f32],
    heads: usize,
    head_dim: usize,
    rope_dim: usize,
    position: usize,
    theta: f32,
    rope_type: RopeType,
) {
    if rope_dim == 0 || heads == 0 || head_dim == 0 {
        return;
    }
    let base = f64::from(theta);
    for head in 0..heads {
        let start = head * head_dim;
        if rope_type == RopeType::Interleaved {
            for pair in 0..rope_dim / 2 {
                let index = pair * 2;
                let exponent = -(index as f64) / rope_dim as f64;
                let angle = position as f64 * base.powf(exponent);
                let (cos, sin) = (angle.cos() as f32, angle.sin() as f32);
                let first = values[start + index];
                let second = values[start + index + 1];
                values[start + index] = first.mul_add(cos, -second * sin);
                values[start + index + 1] = second.mul_add(cos, first * sin);
            }
        } else {
            let half = rope_dim / 2;
            for pair in 0..half {
                let index = pair * 2;
                let exponent = -(index as f64) / rope_dim as f64;
                let angle = position as f64 * base.powf(exponent);
                let (cos, sin) = (angle.cos() as f32, angle.sin() as f32);
                let first = values[start + pair];
                let second = values[start + half + pair];
                values[start + pair] = first.mul_add(cos, -second * sin);
                values[start + half + pair] = second.mul_add(cos, first * sin);
            }
        }
    }
}

fn attention(
    cache: &LayerKv,
    query: &[f32],
    config: &ModelConfig,
    layer: usize,
    position: usize,
    out: &mut [f32],
) -> Result<(), RuntimeError> {
    let window = config.attention_window(layer);
    let sinks = if window < usize::MAX {
        config.attention_sinks.min(window.saturating_sub(1))
    } else {
        0
    };
    let visible_slots: Vec<usize> = if window < usize::MAX && position >= window && sinks > 0 {
        let ring_len = window - sinks;
        let local_start = position + 1 - ring_len;
        (0..sinks)
            .chain((local_start..=position).map(|t| sinks + ((t - sinks) % ring_len)))
            .collect()
    } else {
        let start = position.saturating_sub(window.saturating_sub(1));
        (start..=position)
            .map(|t| if window < usize::MAX { t % window } else { t })
            .collect()
    };
    let count = visible_slots.len();
    let key_total = config.key_dim();
    let value_total = config.value_dim();
    let expected_slots = if window < usize::MAX {
        (position + 1).min(window)
    } else {
        position + 1
    };
    if cache.keys.len() != expected_slots * key_total
        || cache.values.len() != expected_slots * value_total
        || query.len() != config.query_dim()
        || out.len() != config.query_dim()
    {
        return Err(RuntimeError::Numeric {
            operation: "attention",
            reason: "KV cache or projection geometry is inconsistent".to_owned(),
        });
    }
    let scale = config.attention_scale();
    let kv_group = config.head_count / config.head_count_kv;
    let mut scores = vec![0.0f32; count];
    let mut probs = vec![0.0f32; count];

    for head in 0..config.head_count {
        let q = &query[head * config.key_length..(head + 1) * config.key_length];
        let kv_head = head / kv_group;
        for (slot, &ring_slot) in visible_slots.iter().enumerate() {
            let offset = ring_slot * key_total + kv_head * config.key_length;
            if cache.quant == KvQuant::Q8_0
                && cache.q8_keys.len() == cache.keys.len()
                && offset + config.key_length <= cache.q8_keys.len()
            {
                let k_scale = cache.q8_key_scales.get(ring_slot).copied().unwrap_or(0.0);
                let qk = &cache.q8_keys[offset..offset + config.key_length];
                let mut sum = 0.0f32;
                for (&qv, &kv) in q.iter().zip(qk) {
                    sum += qv * (kv as f32) * k_scale;
                }
                scores[slot] = sum * scale;
            } else if cache.quant.turboquant_type().is_some()
                && cache.tq_keys.len() == cache.keys.len()
                && offset + config.key_length <= cache.tq_keys.len()
            {
                let k_scale = cache.tq_key_scales.get(ring_slot).copied().unwrap_or(0.0);
                let qk = &cache.tq_keys[offset..offset + config.key_length];
                let deq_k = dequantize_turbo_quant(qk, k_scale, &[], config.key_length).map_err(
                    |error| RuntimeError::Numeric {
                        operation: "turboquant key decode",
                        reason: error.to_string(),
                    },
                )?;
                scores[slot] = dot_f32(q, &deq_k).map_err(|error| RuntimeError::Numeric {
                    operation: "attention score",
                    reason: error.to_string(),
                })? * scale;
            } else {
                let key = &cache.keys[offset..offset + config.key_length];
                scores[slot] = dot_f32(q, key).map_err(|error| RuntimeError::Numeric {
                    operation: "attention score",
                    reason: error.to_string(),
                })? * scale;
            }
        }
        softmax_into(&scores, &mut probs).map_err(|error| RuntimeError::Numeric {
            operation: "attention softmax",
            reason: error.to_string(),
        })?;
        let dst = &mut out[head * config.value_length..(head + 1) * config.value_length];
        dst.fill(0.0);
        for (slot, &ring_slot) in visible_slots.iter().enumerate() {
            let offset = ring_slot * value_total + kv_head * config.value_length;
            if cache.quant == KvQuant::Q8_0
                && cache.q8_values.len() == cache.values.len()
                && offset + config.value_length <= cache.q8_values.len()
            {
                let v_scale = cache.q8_val_scales.get(ring_slot).copied().unwrap_or(0.0);
                let qv = &cache.q8_values[offset..offset + config.value_length];
                let p = probs[slot] * v_scale;
                for (dst, &v) in dst.iter_mut().zip(qv) {
                    *dst = p.mul_add(v as f32, *dst);
                }
            } else if cache.quant.turboquant_type().is_some()
                && cache.tq_values.len() == cache.values.len()
                && offset + config.value_length <= cache.tq_values.len()
            {
                let v_scale = cache.tq_val_scales.get(ring_slot).copied().unwrap_or(0.0);
                let qv = &cache.tq_values[offset..offset + config.value_length];
                let deq_v = dequantize_turbo_quant(qv, v_scale, &[], config.value_length).map_err(
                    |error| RuntimeError::Numeric {
                        operation: "turboquant value decode",
                        reason: error.to_string(),
                    },
                )?;
                for (dst, &value) in dst.iter_mut().zip(&deq_v) {
                    *dst = probs[slot].mul_add(value, *dst);
                }
            } else {
                let value = &cache.values[offset..offset + config.value_length];
                for (dst, &value) in dst.iter_mut().zip(value) {
                    *dst = probs[slot].mul_add(value, *dst);
                }
            }
        }
    }
    Ok(())
}

fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

pub(crate) fn gelu_tanh(value: f32) -> f32 {
    // ggml's tanh-GELU uses sqrt(2/pi), not sqrt(2*pi). Keep the constant at f64
    // precision so the f32 cast happens once, at the tanh result.
    const SQRT_TWO_OVER_PI: f64 = 0.797_884_560_802_865_4;
    let inner = SQRT_TWO_OVER_PI * f64::from(value + 0.044_715 * value * value * value);
    0.5 * value * (1.0 + inner.tanh() as f32)
}

/// Bridge exposing an [`InferenceSession`] as a [`quarrel_engine::Backend`].
///
/// The bridge resets and re-runs the forward pass over the supplied token slice
/// on every call, so it is O(n) per invocation; it exists to let
/// `quarrel-engine` primitives (speculative decoding, grammar PDA, continuous
/// batching) drive real GGUF models. Stateful/mutable access is handled through
/// interior mutability.
pub struct SessionBackend<'a> {
    session: std::cell::RefCell<InferenceSession<'a>>,
}

impl<'a> SessionBackend<'a> {
    /// Wrap a mutable session.
    #[must_use]
    pub fn new(session: InferenceSession<'a>) -> Self {
        Self {
            session: std::cell::RefCell::new(session),
        }
    }

    /// Borrow the inner session mutably.
    pub fn session_mut(&self) -> std::cell::RefMut<'_, InferenceSession<'a>> {
        self.session.borrow_mut()
    }
}

impl quarrel_engine::backend::Backend for SessionBackend<'_> {
    fn name(&self) -> &'static str {
        "quarrel-runtime"
    }

    fn forward(&self, tokens: &[i32]) -> Result<Vec<f32>, quarrel_engine::EngineError> {
        if tokens.is_empty() {
            return Err(quarrel_engine::EngineError::InvalidParams {
                reason: "empty token slice",
            });
        }
        let mut session = self.session.borrow_mut();
        session.reset();
        let mut logits = Vec::new();
        for (pos, &t) in tokens.iter().enumerate() {
            logits = session.forward(t as u32, pos).map_err(|_| {
                quarrel_engine::EngineError::InvalidParams {
                    reason: "forward failed",
                }
            })?;
        }
        // logits currently hold the prediction for the *next* token after the
        // last supplied token. Return them; callers that want the last-token
        // logits are responsible for slicing the prompt accordingly.
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmsnorm_uses_gguf_scale_then_gain() {
        let input = [3.0f32, 4.0];
        let weight = [2.0f32, 2.0];
        let scale = 1.0f64 / 12.5f64.sqrt();
        let mut out = [0.0f32; 2];
        rmsnorm(&input, &weight, 0.0, &mut out).expect("valid rmsnorm");
        assert!((out[0] - 3.0 * scale as f32 * 2.0).abs() < 1e-6);
        assert!((out[1] - 4.0 * scale as f32 * 2.0).abs() < 1e-6);
    }

    #[test]
    fn rmsnorm_rejects_mismatched_lengths() {
        let mut out = [0.0f32; 2];
        let error =
            rmsnorm(&[1.0, 2.0], &[1.0], 1e-5, &mut out).expect_err("length mismatch must fail");
        assert!(error.to_string().contains("lengths do not match"));
    }

    #[test]
    fn rope_interleaved_rotates_adjacent_pairs() {
        let mut values = [1.0f32, 0.0, 0.0, 1.0];
        rope(&mut values, 1, 4, 4, 1, 1.0, RopeType::Interleaved);
        let (cos, sin) = (1.0f64.cos() as f32, 1.0f64.sin() as f32);
        assert!((values[0] - cos).abs() < 1e-6);
        assert!((values[1] - sin).abs() < 1e-6);
        assert!((values[2] + sin).abs() < 1e-6);
        assert!((values[3] - cos).abs() < 1e-6);
    }

    #[test]
    fn rope_neox_rotates_split_halves() {
        let mut values = [1.0f32, 0.0, 0.0, 1.0];
        rope(&mut values, 1, 4, 4, 1, 1.0, RopeType::NeoX);
        let (cos, sin) = (1.0f64.cos() as f32, 1.0f64.sin() as f32);
        assert!((values[0] - cos).abs() < 1e-6);
        assert!((values[1] + sin).abs() < 1e-6);
        assert!((values[2] - sin).abs() < 1e-6);
        assert!((values[3] - cos).abs() < 1e-6);
    }

    #[test]
    fn head_rmsnorm_normalizes_each_head_independently() {
        let mut values = [3.0f32, 4.0, 5.0, 12.0];
        head_rmsnorm(&mut values, 2, 2, &[1.0, 1.0], 0.0).expect("valid qk norm");
        let first_scale = 1.0f64 / 12.5f64.sqrt();
        let second_scale = 1.0f64 / 84.5f64.sqrt();
        assert!((values[0] - 3.0 * first_scale as f32).abs() < 1e-6);
        assert!((values[1] - 4.0 * first_scale as f32).abs() < 1e-6);
        assert!((values[2] - 5.0 * second_scale as f32).abs() < 1e-6);
        assert!((values[3] - 12.0 * second_scale as f32).abs() < 1e-6);
    }

    #[test]
    fn ffn_activations_have_expected_shapes() {
        assert_eq!(silu(0.0), 0.0);
        assert!((silu(4.0) - 4.0).abs() < 0.1);
        assert!(silu(-12.0).abs() < 1e-4);
        assert_eq!(gelu_tanh(0.0), 0.0);
        assert!((0.5..1.0).contains(&gelu_tanh(1.0)));
        assert!((gelu_tanh(4.0) - 4.0).abs() < 1e-2);
        assert!(gelu_tanh(-12.0).abs() < 1e-4);
    }

    #[test]
    fn qwen35_hybrid_ssm_and_attention_runs_with_constant_ssm_state() {
        use quarrel_gguf::{DType, GgufVersion, GgufWriter, MetadataValue};
        let path =
            std::env::temp_dir().join(format!("quarrel-qwen35-ssm-{}.gguf", std::process::id()));
        let vocab = 8usize;
        let hidden = 8usize;
        let intermediate = 16usize;
        let heads = 2usize;
        let kv_heads = 2usize;

        let mut writer = GgufWriter::new(GgufVersion::V3);
        writer
            .set_metadata(
                "general.architecture",
                MetadataValue::String("qwen35".to_owned()),
            )
            .unwrap();
        writer
            .set_metadata("qwen35.block_count", MetadataValue::Uint32(2))
            .unwrap();
        writer
            .set_metadata(
                "qwen35.embedding_length",
                MetadataValue::Uint32(hidden as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                "qwen35.feed_forward_length",
                MetadataValue::Uint32(intermediate as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                "qwen35.attention.head_count",
                MetadataValue::Uint32(heads as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                "qwen35.attention.head_count_kv",
                MetadataValue::Uint32(kv_heads as u32),
            )
            .unwrap();
        writer
            .set_metadata("qwen35.context_length", MetadataValue::Uint32(16))
            .unwrap();
        writer
            .set_metadata("qwen35.vocab_size", MetadataValue::Uint32(vocab as u32))
            .unwrap();
        writer
            .set_metadata("qwen35.rope.freq_base", MetadataValue::Float32(10_000.0))
            .unwrap();
        writer
            .set_metadata(
                "qwen35.attention.layer_norm_rms_epsilon",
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
        let w_hh = f32_bytes(&vec![0.05f32; hidden * hidden]);
        let w_hi = f32_bytes(&vec![0.05f32; hidden * intermediate]);
        let w_ih = f32_bytes(&vec![0.05f32; intermediate * hidden]);
        writer
            .add_tensor(
                "token_embd.weight",
                vec![hidden as u64, vocab as u64],
                DType::F32,
                f32_bytes(
                    &(0..vocab * hidden)
                        .map(|i| ((i % 5) as f32 - 2.0) * 0.1)
                        .collect::<Vec<_>>(),
                ),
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

        // Layer 0: full attention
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
                ones_h.clone(),
            )
            .unwrap();
        for name in [
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_output.weight",
        ] {
            writer
                .add_tensor(
                    name,
                    vec![hidden as u64, hidden as u64],
                    DType::F32,
                    w_hh.clone(),
                )
                .unwrap();
        }
        writer
            .add_tensor(
                "blk.0.ffn_gate.weight",
                vec![hidden as u64, intermediate as u64],
                DType::F32,
                w_hi.clone(),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.ffn_up.weight",
                vec![hidden as u64, intermediate as u64],
                DType::F32,
                w_hi.clone(),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.ffn_down.weight",
                vec![intermediate as u64, hidden as u64],
                DType::F32,
                w_ih.clone(),
            )
            .unwrap();

        // Layer 1: SSM linear attention
        writer
            .add_tensor(
                "blk.1.attn_norm.weight",
                vec![hidden as u64],
                DType::F32,
                ones_h.clone(),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.1.ffn_norm.weight",
                vec![hidden as u64],
                DType::F32,
                ones_h,
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.1.ssm_in.weight",
                vec![hidden as u64, (hidden * 2) as u64],
                DType::F32,
                f32_bytes(&vec![0.05f32; hidden * hidden * 2]),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.1.ssm_out.weight",
                vec![hidden as u64, hidden as u64],
                DType::F32,
                w_hh,
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.1.ffn_gate.weight",
                vec![hidden as u64, intermediate as u64],
                DType::F32,
                w_hi.clone(),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.1.ffn_up.weight",
                vec![hidden as u64, intermediate as u64],
                DType::F32,
                w_hi,
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.1.ffn_down.weight",
                vec![intermediate as u64, hidden as u64],
                DType::F32,
                w_ih,
            )
            .unwrap();

        let mut f = std::fs::File::create(&path).unwrap();
        writer.write_to(&mut f).unwrap();

        let model = Model::open(&path).unwrap();
        let mut session = InferenceSession::new(&model);
        for pos in 0..4 {
            let logits = session.forward((pos + 1) as u32, pos).unwrap();
            assert_eq!(logits.len(), vocab);
            assert!(logits.iter().all(|v| v.is_finite()));
            // Layer 1 SSM state stays constant width `hidden` across all tokens.
            assert_eq!(session.kv.layers[1].ssm_state.len(), hidden);
            assert!(session.kv.layers[1].keys.is_empty());
        }
        assert_eq!(session.kv.len(), 4);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn sliding_window_with_attention_sinks_preserves_sink_tokens_across_wraps() {
        use quarrel_gguf::{DType, GgufVersion, GgufWriter, MetadataValue};
        let path =
            std::env::temp_dir().join(format!("quarrel-gemma3-sinks-{}.gguf", std::process::id()));
        let vocab = 8usize;
        let hidden = 8usize;
        let intermediate = 16usize;
        let heads = 2usize;
        let kv_heads = 2usize;

        let mut writer = GgufWriter::new(GgufVersion::V3);
        writer
            .set_metadata(
                "general.architecture",
                MetadataValue::String("gemma3".to_owned()),
            )
            .unwrap();
        writer
            .set_metadata("gemma3.block_count", MetadataValue::Uint32(1))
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
            .set_metadata("gemma3.attention.key_length", MetadataValue::Uint32(4))
            .unwrap();
        writer
            .set_metadata("gemma3.attention.value_length", MetadataValue::Uint32(4))
            .unwrap();
        writer
            .set_metadata("gemma3.context_length", MetadataValue::Uint32(16))
            .unwrap();
        writer
            .set_metadata("gemma3.attention.sliding_window", MetadataValue::Uint32(4))
            .unwrap();
        writer
            .set_metadata("gemma3.attention.sink_tokens", MetadataValue::Uint32(1))
            .unwrap();
        writer
            .set_metadata("gemma3.sliding_window_pattern", MetadataValue::Uint32(6))
            .unwrap();
        writer
            .set_metadata("gemma3.vocab_size", MetadataValue::Uint32(vocab as u32))
            .unwrap();
        writer
            .set_metadata("gemma3.rope.freq_base", MetadataValue::Float32(10_000.0))
            .unwrap();
        writer
            .set_metadata(
                "gemma3.attention.layer_norm_rms_epsilon",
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
        let ones_hd = f32_bytes(&[1.0f32; 4]);
        let w_hh = f32_bytes(&vec![0.05f32; hidden * hidden]);
        let w_hi = f32_bytes(&vec![0.05f32; hidden * intermediate]);
        let w_ih = f32_bytes(&vec![0.05f32; intermediate * hidden]);
        writer
            .add_tensor(
                "token_embd.weight",
                vec![hidden as u64, vocab as u64],
                DType::F32,
                f32_bytes(
                    &(0..vocab * hidden)
                        .map(|i| ((i % 7) as f32 - 3.0) * 0.1)
                        .collect::<Vec<_>>(),
                ),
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
                ones_h.clone(),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.post_attention_norm.weight",
                vec![hidden as u64],
                DType::F32,
                ones_h.clone(),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.post_ffw_norm.weight",
                vec![hidden as u64],
                DType::F32,
                ones_h,
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.attn_q_norm.weight",
                vec![4],
                DType::F32,
                ones_hd.clone(),
            )
            .unwrap();
        writer
            .add_tensor("blk.0.attn_k_norm.weight", vec![4], DType::F32, ones_hd)
            .unwrap();
        for name in [
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_output.weight",
        ] {
            writer
                .add_tensor(
                    name,
                    vec![hidden as u64, hidden as u64],
                    DType::F32,
                    w_hh.clone(),
                )
                .unwrap();
        }
        writer
            .add_tensor(
                "blk.0.ffn_gate.weight",
                vec![hidden as u64, intermediate as u64],
                DType::F32,
                w_hi.clone(),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.ffn_up.weight",
                vec![hidden as u64, intermediate as u64],
                DType::F32,
                w_hi,
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.ffn_down.weight",
                vec![intermediate as u64, hidden as u64],
                DType::F32,
                w_ih,
            )
            .unwrap();

        let mut f = std::fs::File::create(&path).unwrap();
        writer.write_to(&mut f).unwrap();

        let model = Model::open(&path).unwrap();
        assert_eq!(model.config().attention_sinks, 1);
        let mut session = InferenceSession::new(&model);
        let mut sink_slot_k = Vec::new();
        for pos in 0..7 {
            let logits = session.forward((pos + 1) as u32, pos).unwrap();
            assert!(logits.iter().all(|v| v.is_finite()));
            if pos == 0 {
                sink_slot_k = session.kv.layers[0].keys[..hidden].to_vec();
            } else {
                // Slot 0 (the sink token) must remain untouched across all wraps!
                assert_eq!(&session.kv.layers[0].keys[..hidden], sink_slot_k.as_slice());
            }
        }
        // Total KV slots never exceed sliding_window (4).
        assert_eq!(session.kv.layers[0].keys.len(), 4 * hidden);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn nemotron_cosmos3_and_alpamayo_forward_pass_produce_finite_logits() {
        use quarrel_gguf::{DType, GgufVersion, GgufWriter, MetadataValue};
        let vocab = 8usize;
        let hidden = 8usize;
        let intermediate = 16usize;
        let heads = 2usize;
        let kv_heads = 2usize;
        let f32_bytes =
            |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };

        for (arch_str, meta_prefix, expected_arch) in [
            ("nemotron", "nemotron", Architecture::Nemotron),
            ("cosmos3-edge", "cosmos3_edge", Architecture::Cosmos3Edge),
            ("alpamayo", "llama", Architecture::Alpamayo2Edge),
        ] {
            let path = std::env::temp_dir().join(format!(
                "quarrel-forward-{arch_str}-{}.gguf",
                std::process::id()
            ));
            let mut writer = GgufWriter::new(GgufVersion::V3);
            writer
                .set_metadata(
                    "general.architecture",
                    MetadataValue::String(arch_str.to_owned()),
                )
                .unwrap();
            writer
                .set_metadata(
                    format!("{meta_prefix}.block_count"),
                    MetadataValue::Uint32(1),
                )
                .unwrap();
            writer
                .set_metadata(
                    format!("{meta_prefix}.embedding_length"),
                    MetadataValue::Uint32(hidden as u32),
                )
                .unwrap();
            writer
                .set_metadata(
                    format!("{meta_prefix}.feed_forward_length"),
                    MetadataValue::Uint32(intermediate as u32),
                )
                .unwrap();
            writer
                .set_metadata(
                    format!("{meta_prefix}.attention.head_count"),
                    MetadataValue::Uint32(heads as u32),
                )
                .unwrap();
            writer
                .set_metadata(
                    format!("{meta_prefix}.attention.head_count_kv"),
                    MetadataValue::Uint32(kv_heads as u32),
                )
                .unwrap();
            writer
                .set_metadata(
                    format!("{meta_prefix}.context_length"),
                    MetadataValue::Uint32(16),
                )
                .unwrap();
            writer
                .set_metadata(
                    format!("{meta_prefix}.rope.freq_base"),
                    MetadataValue::Float32(10_000.0),
                )
                .unwrap();
            writer
                .set_metadata(
                    format!("{meta_prefix}.attention.layer_norm_rms_epsilon"),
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

            let ones_h = f32_bytes(&vec![1.0f32; hidden]);
            let w_hh = f32_bytes(&vec![0.05f32; hidden * hidden]);
            let w_hi = f32_bytes(&vec![0.05f32; hidden * intermediate]);
            let w_ih = f32_bytes(&vec![0.05f32; intermediate * hidden]);

            writer
                .add_tensor(
                    "token_embd.weight",
                    vec![hidden as u64, vocab as u64],
                    DType::F32,
                    f32_bytes(
                        &(0..vocab * hidden)
                            .map(|i| ((i % 5) as f32 - 2.0) * 0.1)
                            .collect::<Vec<_>>(),
                    ),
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
            for tensor_name in [
                "blk.0.attn_q.weight",
                "blk.0.attn_k.weight",
                "blk.0.attn_v.weight",
                "blk.0.attn_output.weight",
            ] {
                writer
                    .add_tensor(
                        tensor_name,
                        vec![hidden as u64, hidden as u64],
                        DType::F32,
                        w_hh.clone(),
                    )
                    .unwrap();
            }
            writer
                .add_tensor(
                    "blk.0.ffn_gate.weight",
                    vec![hidden as u64, intermediate as u64],
                    DType::F32,
                    w_hi.clone(),
                )
                .unwrap();
            writer
                .add_tensor(
                    "blk.0.ffn_up.weight",
                    vec![hidden as u64, intermediate as u64],
                    DType::F32,
                    w_hi,
                )
                .unwrap();
            writer
                .add_tensor(
                    "blk.0.ffn_down.weight",
                    vec![intermediate as u64, hidden as u64],
                    DType::F32,
                    w_ih,
                )
                .unwrap();

            let bytes = writer.to_bytes().unwrap();
            std::fs::write(&path, bytes).unwrap();

            let model = Model::open(&path).unwrap();
            assert_eq!(model.config().architecture, expected_arch);
            let mut session = InferenceSession::new(&model);
            for (pos, tok) in [1u32, 3, 5].into_iter().enumerate() {
                let logits = session.forward(tok, pos).unwrap();
                assert_eq!(logits.len(), vocab);
                assert!(logits.iter().all(|v| v.is_finite()));
            }
            assert_eq!(session.kv.len(), 3);

            let _ = std::fs::remove_file(&path);
        }
    }
}

#[cfg(test)]
mod kv_quant_tests {
    use super::*;
    use quarrel_gguf::{DType, GgufVersion, GgufWriter, MetadataValue};
    use std::path::PathBuf;

    fn build_test_gemma3(name: &str, window: u32, sinks: u32) -> (Model, PathBuf) {
        let dir = std::env::temp_dir();
        let path = dir.join(format!(
            "quarrel_kv_quant_{name}_{}.gguf",
            std::process::id()
        ));
        let hidden = 8usize;
        let intermediate = 16usize;
        let vocab = 16usize;
        let mut writer = GgufWriter::new(GgufVersion::V3);
        writer
            .set_metadata(
                "general.architecture",
                MetadataValue::String("gemma3".to_owned()),
            )
            .unwrap();
        writer
            .set_metadata("gemma3.block_count", MetadataValue::Uint32(1))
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
            .set_metadata("gemma3.attention.head_count", MetadataValue::Uint32(2))
            .unwrap();
        writer
            .set_metadata("gemma3.attention.head_count_kv", MetadataValue::Uint32(2))
            .unwrap();
        writer
            .set_metadata("gemma3.attention.key_length", MetadataValue::Uint32(4))
            .unwrap();
        writer
            .set_metadata("gemma3.attention.value_length", MetadataValue::Uint32(4))
            .unwrap();
        writer
            .set_metadata("gemma3.context_length", MetadataValue::Uint32(16))
            .unwrap();
        writer
            .set_metadata(
                "gemma3.attention.sliding_window",
                MetadataValue::Uint32(window),
            )
            .unwrap();
        writer
            .set_metadata("gemma3.attention.sink_tokens", MetadataValue::Uint32(sinks))
            .unwrap();
        writer
            .set_metadata("gemma3.sliding_window_pattern", MetadataValue::Uint32(6))
            .unwrap();
        writer
            .set_metadata("gemma3.vocab_size", MetadataValue::Uint32(vocab as u32))
            .unwrap();
        writer
            .set_metadata("gemma3.rope.freq_base", MetadataValue::Float32(10_000.0))
            .unwrap();
        writer
            .set_metadata(
                "gemma3.attention.layer_norm_rms_epsilon",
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
        let ones_hd = f32_bytes(&[1.0f32; 4]);
        let w_hh = f32_bytes(
            &(0..hidden * hidden)
                .map(|i| ((i % 5) as f32 - 2.0) * 0.05)
                .collect::<Vec<_>>(),
        );
        let w_hi = f32_bytes(&vec![0.05f32; hidden * intermediate]);
        let w_ih = f32_bytes(&vec![0.05f32; intermediate * hidden]);
        writer
            .add_tensor(
                "token_embd.weight",
                vec![hidden as u64, vocab as u64],
                DType::F32,
                f32_bytes(
                    &(0..vocab * hidden)
                        .map(|i| ((i % 7) as f32 - 3.0) * 0.1)
                        .collect::<Vec<_>>(),
                ),
            )
            .unwrap();
        for name in [
            "output_norm.weight",
            "blk.0.attn_norm.weight",
            "blk.0.ffn_norm.weight",
            "blk.0.post_attention_norm.weight",
            "blk.0.post_ffw_norm.weight",
        ] {
            writer
                .add_tensor(name, vec![hidden as u64], DType::F32, ones_h.clone())
                .unwrap();
        }
        for name in ["blk.0.attn_q_norm.weight", "blk.0.attn_k_norm.weight"] {
            writer
                .add_tensor(name, vec![4], DType::F32, ones_hd.clone())
                .unwrap();
        }
        for name in [
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_output.weight",
        ] {
            writer
                .add_tensor(
                    name,
                    vec![hidden as u64, hidden as u64],
                    DType::F32,
                    w_hh.clone(),
                )
                .unwrap();
        }
        writer
            .add_tensor(
                "blk.0.ffn_gate.weight",
                vec![hidden as u64, intermediate as u64],
                DType::F32,
                w_hi.clone(),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.ffn_up.weight",
                vec![hidden as u64, intermediate as u64],
                DType::F32,
                w_hi,
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.ffn_down.weight",
                vec![intermediate as u64, hidden as u64],
                DType::F32,
                w_ih,
            )
            .unwrap();

        let mut f = std::fs::File::create(&path).unwrap();
        writer.write_to(&mut f).unwrap();
        let model = Model::open(&path).unwrap();
        (model, path)
    }

    #[test]
    fn kv_quant_enum_and_setter_work() {
        assert_ne!(KvQuant::F32, KvQuant::Q8_0);
        assert_eq!(KvQuant::Q8_0, KvQuant::Q8_0);
    }

    #[test]
    fn q8_0_non_32_aligned_matches_f32_within_tolerance() {
        let (model, path) = build_test_gemma3("non_aligned", 16, 0);
        let mut f32_sess = InferenceSession::new(&model);
        let mut q8_sess = InferenceSession::new(&model);
        q8_sess.kv.set_quant(KvQuant::Q8_0);

        for pos in 0..5 {
            let tok = (pos + 1) as u32;
            let f32_logits = f32_sess.forward(tok, pos).unwrap();
            let q8_logits = q8_sess.forward(tok, pos).unwrap();
            let max_diff = f32_logits
                .iter()
                .zip(&q8_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 0.05,
                "pos {pos} Q8_0 vs F32 max_diff {max_diff} too large"
            );
        }
        assert_eq!(q8_sess.kv.layers[0].q8_keys.len(), 5 * 8);
        assert_eq!(q8_sess.kv.layers[0].q8_key_scales.len(), 5);
        assert_eq!(q8_sess.kv.layers[0].q8_values.len(), 5 * 8);
        assert_eq!(q8_sess.kv.layers[0].q8_val_scales.len(), 5);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn q8_0_sliding_window_updates_wrapped_slots() {
        let (model, path) = build_test_gemma3("sliding_window", 4, 0);
        let mut f32_sess = InferenceSession::new(&model);
        let mut q8_sess = InferenceSession::new(&model);
        q8_sess.kv.set_quant(KvQuant::Q8_0);

        let mut initial_slot0_q8 = Vec::new();
        for pos in 0..7 {
            let tok = (pos + 1) as u32;
            let f32_logits = f32_sess.forward(tok, pos).unwrap();
            let q8_logits = q8_sess.forward(tok, pos).unwrap();
            if pos == 0 {
                initial_slot0_q8 = q8_sess.kv.layers[0].q8_keys[..8].to_vec();
            }
            let max_diff = f32_logits
                .iter()
                .zip(&q8_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 0.05,
                "pos {pos} Q8_0 sliding window vs F32 max_diff {max_diff} too large"
            );
        }
        // Slot 0 was overwritten at pos 4, so its Q8_0 payload must have changed.
        assert_ne!(
            &q8_sess.kv.layers[0].q8_keys[..8],
            initial_slot0_q8.as_slice()
        );
        assert_eq!(q8_sess.kv.layers[0].q8_keys.len(), 4 * 8);
        assert_eq!(q8_sess.kv.layers[0].q8_key_scales.len(), 4);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn q8_0_attention_sinks_preserve_sink_and_update_ring() {
        let (model, path) = build_test_gemma3("sinks", 4, 1);
        let mut f32_sess = InferenceSession::new(&model);
        let mut q8_sess = InferenceSession::new(&model);
        q8_sess.kv.set_quant(KvQuant::Q8_0);

        let mut sink_q8_k = Vec::new();
        let mut sink_k_scale = 0.0f32;
        let mut slot1_q8_k = Vec::new();
        for pos in 0..7 {
            let tok = (pos + 1) as u32;
            let f32_logits = f32_sess.forward(tok, pos).unwrap();
            let q8_logits = q8_sess.forward(tok, pos).unwrap();
            if pos == 0 {
                sink_q8_k = q8_sess.kv.layers[0].q8_keys[..8].to_vec();
                sink_k_scale = q8_sess.kv.layers[0].q8_key_scales[0];
            } else if pos == 1 {
                slot1_q8_k = q8_sess.kv.layers[0].q8_keys[8..16].to_vec();
            }
            assert_eq!(&q8_sess.kv.layers[0].q8_keys[..8], sink_q8_k.as_slice());
            assert_eq!(q8_sess.kv.layers[0].q8_key_scales[0], sink_k_scale);
            let max_diff = f32_logits
                .iter()
                .zip(&q8_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 0.05,
                "pos {pos} Q8_0 sinks vs F32 max_diff {max_diff} too large"
            );
        }
        // Slot 1 (first ring slot after sink) was overwritten at pos 4.
        assert_ne!(&q8_sess.kv.layers[0].q8_keys[8..16], slot1_q8_k.as_slice());
        assert_eq!(q8_sess.kv.layers[0].q8_keys.len(), 4 * 8);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn set_quant_after_reset_clears_and_repopulates_q8_0() {
        let (model, path) = build_test_gemma3("reset_set_quant", 16, 0);
        let mut session = InferenceSession::new(&model);

        session.forward(1, 0).unwrap();
        session.forward(2, 1).unwrap();
        assert!(session.kv.layers[0].q8_keys.is_empty());

        session.reset();
        session.kv.set_quant(KvQuant::Q8_0);
        session.forward(1, 0).unwrap();
        session.forward(2, 1).unwrap();
        assert_eq!(session.kv.layers[0].q8_keys.len(), 2 * 8);
        assert_eq!(session.kv.layers[0].q8_key_scales.len(), 2);

        session.reset();
        session.kv.set_quant(KvQuant::F32);
        session.forward(1, 0).unwrap();
        assert!(session.kv.layers[0].q8_keys.is_empty());
        assert!(session.kv.layers[0].q8_key_scales.is_empty());

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn q8_0_zero_kv_vectors_produce_finite_output() {
        let (model, path) = build_test_gemma3("zero_kv", 16, 0);
        let mut kv = KvCache::new(&model);
        kv.set_quant(KvQuant::Q8_0);
        let zeros = vec![0.0f32; 8];
        kv.append(0, &zeros, &zeros, 0).unwrap();
        assert_eq!(kv.layers[0].q8_key_scales, vec![0.0]);
        assert_eq!(kv.layers[0].q8_val_scales, vec![0.0]);
        assert_eq!(kv.layers[0].q8_keys, vec![0i8; 8]);
        assert_eq!(kv.layers[0].q8_values, vec![0i8; 8]);

        let query = vec![1.0f32; 8];
        let mut out = vec![0.0f32; 8];
        attention(&kv.layers[0], &query, model.config(), 0, 0, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 0.0 && v.is_finite()));

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn tq_enum_and_setter_work() {
        assert_ne!(KvQuant::Tq1_0, KvQuant::Tq2_0);
        assert_ne!(KvQuant::F32, KvQuant::Tq1_0);
        assert_eq!(KvQuant::Tq1_0.turboquant_type(), Some(TurboQuantType::Two));
        assert_eq!(KvQuant::Tq2_0.turboquant_type(), Some(TurboQuantType::Four));
        assert_eq!(KvQuant::Q8_0.turboquant_type(), None);
    }

    #[test]
    fn tq1_0_and_tq2_0_produce_finite_logits_and_match_f32() {
        let (model, path) = build_test_gemma3("tq_accuracy", 16, 0);
        let mut f32_sess = InferenceSession::new(&model);
        let mut tq1_sess = InferenceSession::new(&model);
        let mut tq2_sess = InferenceSession::new(&model);
        tq1_sess.kv.set_quant(KvQuant::Tq1_0);
        tq2_sess.kv.set_quant(KvQuant::Tq2_0);

        for pos in 0..5 {
            let tok = (pos + 1) as u32;
            let f32_logits = f32_sess.forward(tok, pos).unwrap();
            let tq1_logits = tq1_sess.forward(tok, pos).unwrap();
            let tq2_logits = tq2_sess.forward(tok, pos).unwrap();

            assert!(tq1_logits.iter().all(|v| v.is_finite()));
            assert!(tq2_logits.iter().all(|v| v.is_finite()));

            let tq1_diff = f32_logits
                .iter()
                .zip(&tq1_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let tq2_diff = f32_logits
                .iter()
                .zip(&tq2_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);

            assert!(
                tq2_diff < 0.25,
                "pos {pos} Tq2_0 vs F32 max_diff {tq2_diff} too large"
            );
            assert!(
                tq1_diff < 1.0,
                "pos {pos} Tq1_0 vs F32 max_diff {tq1_diff} too large"
            );
        }

        for sess in [&tq1_sess, &tq2_sess] {
            assert_eq!(sess.kv.layers[0].tq_keys.len(), 5 * 8);
            assert_eq!(sess.kv.layers[0].tq_key_scales.len(), 5);
            assert_eq!(sess.kv.layers[0].tq_values.len(), 5 * 8);
            assert_eq!(sess.kv.layers[0].tq_val_scales.len(), 5);
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn tq2_0_sliding_window_updates_wrapped_slots() {
        let (model, path) = build_test_gemma3("tq_sliding_window", 4, 0);
        let mut f32_sess = InferenceSession::new(&model);
        let mut tq2_sess = InferenceSession::new(&model);
        tq2_sess.kv.set_quant(KvQuant::Tq2_0);

        let mut initial_slot0_tq = Vec::new();
        for pos in 0..7 {
            let tok = (pos + 1) as u32;
            let f32_logits = f32_sess.forward(tok, pos).unwrap();
            let tq2_logits = tq2_sess.forward(tok, pos).unwrap();
            if pos == 0 {
                initial_slot0_tq = tq2_sess.kv.layers[0].tq_keys[..8].to_vec();
            }
            assert!(tq2_logits.iter().all(|v| v.is_finite()));
            let max_diff = f32_logits
                .iter()
                .zip(&tq2_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 0.25,
                "pos {pos} Tq2_0 sliding window vs F32 max_diff {max_diff} too large"
            );
        }
        assert_ne!(
            &tq2_sess.kv.layers[0].tq_keys[..8],
            initial_slot0_tq.as_slice()
        );
        assert_eq!(tq2_sess.kv.layers[0].tq_keys.len(), 4 * 8);
        assert_eq!(tq2_sess.kv.layers[0].tq_key_scales.len(), 4);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn tq2_0_attention_sinks_preserve_sink_and_update_ring() {
        let (model, path) = build_test_gemma3("tq_sinks", 4, 1);
        let mut f32_sess = InferenceSession::new(&model);
        let mut tq2_sess = InferenceSession::new(&model);
        tq2_sess.kv.set_quant(KvQuant::Tq2_0);

        let mut sink_tq_k = Vec::new();
        let mut sink_k_scale = 0.0f32;
        let mut slot1_tq_k = Vec::new();
        for pos in 0..7 {
            let tok = (pos + 1) as u32;
            let f32_logits = f32_sess.forward(tok, pos).unwrap();
            let tq2_logits = tq2_sess.forward(tok, pos).unwrap();
            if pos == 0 {
                sink_tq_k = tq2_sess.kv.layers[0].tq_keys[..8].to_vec();
                sink_k_scale = tq2_sess.kv.layers[0].tq_key_scales[0];
            } else if pos == 1 {
                slot1_tq_k = tq2_sess.kv.layers[0].tq_keys[8..16].to_vec();
            }
            assert!(tq2_logits.iter().all(|v| v.is_finite()));
            assert_eq!(&tq2_sess.kv.layers[0].tq_keys[..8], sink_tq_k.as_slice());
            assert_eq!(tq2_sess.kv.layers[0].tq_key_scales[0], sink_k_scale);
            let max_diff = f32_logits
                .iter()
                .zip(&tq2_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 0.25,
                "pos {pos} Tq2_0 sinks vs F32 max_diff {max_diff} too large"
            );
        }
        assert_ne!(&tq2_sess.kv.layers[0].tq_keys[8..16], slot1_tq_k.as_slice());
        assert_eq!(tq2_sess.kv.layers[0].tq_keys.len(), 4 * 8);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn set_quant_after_reset_clears_and_repopulates_turboquant() {
        let (model, path) = build_test_gemma3("tq_reset_set_quant", 16, 0);
        let mut session = InferenceSession::new(&model);

        session.forward(1, 0).unwrap();
        session.forward(2, 1).unwrap();
        assert!(session.kv.layers[0].tq_keys.is_empty());

        session.reset();
        session.kv.set_quant(KvQuant::Tq2_0);
        session.forward(1, 0).unwrap();
        session.forward(2, 1).unwrap();
        assert_eq!(session.kv.layers[0].tq_keys.len(), 2 * 8);
        assert_eq!(session.kv.layers[0].tq_key_scales.len(), 2);

        session.reset();
        session.kv.set_quant(KvQuant::F32);
        session.forward(1, 0).unwrap();
        assert!(session.kv.layers[0].tq_keys.is_empty());
        assert!(session.kv.layers[0].tq_key_scales.is_empty());

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn tq_zero_kv_vectors_produce_finite_output() {
        let (model, path) = build_test_gemma3("tq_zero_kv", 16, 0);
        for quant in [KvQuant::Tq1_0, KvQuant::Tq2_0] {
            let mut kv = KvCache::new(&model);
            kv.set_quant(quant);
            let zeros = vec![0.0f32; 8];
            kv.append(0, &zeros, &zeros, 0).unwrap();
            assert_eq!(kv.layers[0].tq_key_scales, vec![1.0]);
            assert_eq!(kv.layers[0].tq_val_scales, vec![1.0]);
            assert_eq!(kv.layers[0].tq_keys, vec![0i8; 8]);
            assert_eq!(kv.layers[0].tq_values, vec![0i8; 8]);

            let query = vec![1.0f32; 8];
            let mut out = vec![0.0f32; 8];
            attention(&kv.layers[0], &query, model.config(), 0, 0, &mut out).unwrap();
            assert!(out.iter().all(|&v| v == 0.0 && v.is_finite()));
        }

        let _ = std::fs::remove_file(&path);
    }
}
