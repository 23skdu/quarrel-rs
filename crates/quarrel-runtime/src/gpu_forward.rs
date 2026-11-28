//! GPU-resident forward pass for the native runtime (P6-01).
//!
//! Keeps activations and the KV cache on the device. Gated behind `cuda`.

#![cfg(feature = "cuda")]

use crate::error::RuntimeError;
use crate::model::{Architecture, Model, RopeType};
use quarrel_backend_cuda::CudaDeviceHandle;
use std::collections::HashMap;

/// GPU-resident forward pass.
pub struct GpuForwardPass<'a> {
    model: &'a Model,
    cuda: CudaDeviceHandle,
    // name -> (slice, rows, cols)
    weights: HashMap<String, (quarrel_backend_cuda::CudaSlice<f32>, usize, usize)>,
    // KV cache on device
    kv_keys: Vec<quarrel_backend_cuda::CudaSlice<f32>>,
    kv_values: Vec<quarrel_backend_cuda::CudaSlice<f32>>,
    kv_len: usize,
}

impl<'a> GpuForwardPass<'a> {
    /// Create a new GPU forward pass for `model`.
    pub fn new(model: &'a Model) -> Result<Self, RuntimeError> {
        let cuda = CudaDeviceHandle::new().map_err(|e| RuntimeError::Generation(e.to_string()))?;
        let config = model.config();

        let kdim = config.key_dim();
        let vdim = config.value_dim();

        // Upload all projection + norm weights.
        let mut weights = HashMap::new();

        // Embedding is not a projection; skip (handled on CPU).
        let hidden = config.hidden_size;
        let intermediate = config.intermediate_size;
        let qdim = config.query_dim();
        let vocab = config.vocab_size;

        // Output norm
        let _ = (hidden, intermediate, qdim, vocab);
        let out_norm = model.output_norm();
        let sl = out_norm.len();
        let slice = cuda
            .upload_f32(out_norm)
            .map_err(|e| RuntimeError::Generation(e.to_string()))?;
        weights.insert("output_norm".to_owned(), (slice, sl, 1));

        for layer in 0..config.block_count {
            let prefix = format!("blk.{layer}");
            // attention norms
            let norms = model.layer_norms(layer);
            // attn norm
            let sln = norms.attn.len();
            let s = cuda
                .upload_f32(&norms.attn)
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;
            weights.insert(format!("{prefix}.attn_norm"), (s, sln, 1));
            // ffn norm
            let sln = norms.ffn.len();
            let s = cuda
                .upload_f32(&norms.ffn)
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;
            weights.insert(format!("{prefix}.ffn_norm"), (s, sln, 1));
            // projections
            // upload helper macro
            macro_rules! upl {
                ($name:expr, $rows:expr, $cols:expr) => {{
                    let tensor = model.tensor($name)?;
                    let mut buf = vec![0.0f32; $rows * $cols];
                    quarrel_gguf::quant::dequantize(tensor.as_bytes(), tensor.dtype(), &mut buf)
                        .map_err(|e| RuntimeError::Generation(e.to_string()))?;
                    let slice = cuda
                        .upload_f32(&buf)
                        .map_err(|e| RuntimeError::Generation(e.to_string()))?;
                    weights.insert($name.to_owned(), (slice, $rows, $cols));
                    Ok::<(), RuntimeError>(())
                }};
            }
            upl!(&format!("{prefix}.attn_q.weight"), qdim, hidden)?;
            upl!(&format!("{prefix}.attn_k.weight"), kdim, hidden)?;
            upl!(&format!("{prefix}.attn_v.weight"), vdim, hidden)?;
            upl!(&format!("{prefix}.attn_output.weight"), hidden, qdim)?;
            upl!(&format!("{prefix}.ffn_gate.weight"), intermediate, hidden)?;
            upl!(&format!("{prefix}.ffn_up.weight"), intermediate, hidden)?;
            upl!(&format!("{prefix}.ffn_down.weight"), hidden, intermediate)?;
            // gemma post-attn / q/k norms
            if let Some(qn) = &norms.q {
                let s = cuda
                    .upload_f32(qn)
                    .map_err(|e| RuntimeError::Generation(e.to_string()))?;
                weights.insert(format!("{prefix}.attn_q_norm"), (s, qn.len(), 1));
            }
            if let Some(kn) = &norms.k {
                let s = cuda
                    .upload_f32(kn)
                    .map_err(|e| RuntimeError::Generation(e.to_string()))?;
                weights.insert(format!("{prefix}.attn_k_norm"), (s, kn.len(), 1));
            }
            if let Some(pn) = &norms.post_attn {
                let s = cuda
                    .upload_f32(pn)
                    .map_err(|e| RuntimeError::Generation(e.to_string()))?;
                weights.insert(format!("{prefix}.post_attn_norm"), (s, pn.len(), 1));
            }
        }

        // KV cache
        let mut kv_keys = Vec::with_capacity(config.block_count);
        let mut kv_values = Vec::with_capacity(config.block_count);
        for _ in 0..config.block_count {
            let max_seq = config.context_length;
            kv_keys.push(
                cuda.alloc_f32(max_seq * kdim)
                    .map_err(|e| RuntimeError::Generation(e.to_string()))?,
            );
            kv_values.push(
                cuda.alloc_f32(max_seq * vdim)
                    .map_err(|e| RuntimeError::Generation(e.to_string()))?,
            );
        }

        Ok(Self {
            model,
            cuda,
            weights,
            kv_keys,
            kv_values,
            kv_len: 0,
        })
    }

    /// Run one token through the model on the GPU.
    pub fn forward(&mut self, token: u32, position: usize) -> Result<Vec<f32>, RuntimeError> {
        let config = self.model.config();
        let hidden = config.hidden_size;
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

        // Embedding on CPU, upload.
        let mut x_host = vec![0.0f32; hidden];
        self.model.embedding(token, &mut x_host)?;
        if gemma {
            let scale = (hidden as f32).sqrt();
            for v in &mut x_host {
                *v *= scale;
            }
        }
        let mut x = self
            .cuda
            .upload_f32(&x_host)
            .map_err(|e| RuntimeError::Generation(e.to_string()))?;

        for layer in 0..config.block_count {
            let prefix = format!("blk.{layer}");
            let norms = self.model.layer_norms(layer).clone();
            let theta = config.rope_theta_for_layer(layer);

            // residual
            // attn norm
            let w_attn = &self.weights[&format!("{prefix}.attn_norm")].0;
            let attn_norm_out = self
                .cuda
                .rmsnorm_dev(&x, w_attn, eps, hidden)
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;
            // project Q, K, V on GPU
            let wq = &self.weights[&format!("{prefix}.attn_q.weight")];
            let wk = &self.weights[&format!("{prefix}.attn_k.weight")];
            let wv = &self.weights[&format!("{prefix}.attn_v.weight")];
            let mut q = self
                .cuda
                .matvec_f32_dev(&wq.0, &attn_norm_out, wq.1, wq.2)
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;
            let mut k = self
                .cuda
                .matvec_f32_dev(&wk.0, &attn_norm_out, wk.1, wk.2)
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;
            let v = self
                .cuda
                .matvec_f32_dev(&wv.0, &attn_norm_out, wv.1, wv.2)
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;

            // gemma q/k norm
            if gemma {
                if let Some(_) = &norms.q {
                    let mut qh = self
                        .cuda
                        .download_f32(&q)
                        .map_err(|e| RuntimeError::Generation(e.to_string()))?;
                    crate::forward::head_rmsnorm(
                        &mut qh,
                        config.head_count,
                        config.key_length,
                        self.model.layer_norms(layer).q.as_deref().unwrap(),
                        eps,
                    )?;
                    q = self
                        .cuda
                        .upload_f32(&qh)
                        .map_err(|e| RuntimeError::Generation(e.to_string()))?;
                }
                if let Some(_) = &norms.k {
                    let mut kh = self
                        .cuda
                        .download_f32(&k)
                        .map_err(|e| RuntimeError::Generation(e.to_string()))?;
                    crate::forward::head_rmsnorm(
                        &mut kh,
                        config.head_count_kv,
                        config.key_length,
                        self.model.layer_norms(layer).k.as_deref().unwrap(),
                        eps,
                    )?;
                    k = self
                        .cuda
                        .upload_f32(&kh)
                        .map_err(|e| RuntimeError::Generation(e.to_string()))?;
                }
            }

            // rope
            let rotary = config.rope_dimension;
            let neox = config.rope_type() == RopeType::NeoX;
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
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;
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
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;

            if gemma {
                let scale = 1.0 / (config.key_length as f32).sqrt();
                // scale q on device: download, scale, upload
                let mut qh = self
                    .cuda
                    .download_f32(&q)
                    .map_err(|e| RuntimeError::Generation(e.to_string()))?;
                for val in &mut qh {
                    *val *= scale;
                }
                q = self
                    .cuda
                    .upload_f32(&qh)
                    .map_err(|e| RuntimeError::Generation(e.to_string()))?;
            }

            // append k, v to KV cache (on device)
            let kdim = config.key_dim();
            let vdim = config.value_dim();
            let kh = self
                .cuda
                .download_f32(&k)
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;
            let vh = self
                .cuda
                .download_f32(&v)
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;
            // write into cache slices at position
            let off = position * kdim;
            // download cache, append, upload back (simple)
            let mut kc = self
                .cuda
                .download_f32(&self.kv_keys[layer])
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;
            let mut vc = self
                .cuda
                .download_f32(&self.kv_values[layer])
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;
            kc[off..off + kdim].copy_from_slice(&kh);
            vc[off..off + vdim].copy_from_slice(&vh);
            self.kv_keys[layer] = self
                .cuda
                .upload_f32(&kc)
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;
            self.kv_values[layer] = self
                .cuda
                .upload_f32(&vc)
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;

            // attention
            let seq_len = position + 1;
            let scale_attn = if gemma { 1.0 } else { config.attention_scale() };
            let attended = self
                .cuda
                .attention_dev(
                    &q,
                    &self.kv_keys[layer],
                    &self.kv_values[layer],
                    config.head_count,
                    config.head_count_kv,
                    config.key_length,
                    seq_len,
                    scale_attn,
                )
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;

            // output projection
            let wo = &self.weights[&format!("{prefix}.attn_output.weight")];
            let mut attn_out = self
                .cuda
                .matvec_f32_dev(&wo.0, &attended, wo.1, wo.2)
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;

            // post-attn norm (gemma)
            if gemma {
                if let Some(_) = &norms.post_attn {
                    let wpa = &self.weights[&format!("{prefix}.post_attn_norm")].0;
                    attn_out = self
                        .cuda
                        .rmsnorm_dev(&attn_out, wpa, eps, hidden)
                        .map_err(|e| RuntimeError::Generation(e.to_string()))?;
                }
            }

            // residual add: download, add, upload
            let mut xh = self
                .cuda
                .download_f32(&x)
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;
            let ah = self
                .cuda
                .download_f32(&attn_out)
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;
            for i in 0..hidden {
                xh[i] += ah[i];
            }
            x = self
                .cuda
                .upload_f32(&xh)
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;

            // ffn

            let wffn = &self.weights[&format!("{prefix}.ffn_norm")].0;
            let ffn_normed = self
                .cuda
                .rmsnorm_dev(&x, wffn, eps, hidden)
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;

            let wgate = &self.weights[&format!("{prefix}.ffn_gate.weight")];
            let wup = &self.weights[&format!("{prefix}.ffn_up.weight")];
            let gate = self
                .cuda
                .matvec_f32_dev(&wgate.0, &ffn_normed, wgate.1, wgate.2)
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;
            let up = self
                .cuda
                .matvec_f32_dev(&wup.0, &ffn_normed, wup.1, wup.2)
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;

            // silu(gate) * up
            let gate_raw = self
                .cuda
                .download_f32(&gate)
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;
            let gate_silu: Vec<f32> = gate_raw.iter().map(|v| v / (1.0 + (-v).exp())).collect();
            let uph = self
                .cuda
                .download_f32(&up)
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;
            let activated: Vec<f32> = gate_silu.iter().zip(&uph).map(|(g, u)| g * u).collect();
            let wdown = &self.weights[&format!("{prefix}.ffn_down.weight")];
            let activated_dev = self
                .cuda
                .upload_f32(&activated)
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;
            let ffn_out = self
                .cuda
                .matvec_f32_dev(&wdown.0, &activated_dev, wdown.1, wdown.2)
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;

            // post-ffn residual
            let ffnh = self
                .cuda
                .download_f32(&ffn_out)
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;
            let mut xf = self
                .cuda
                .download_f32(&x)
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;
            for i in 0..hidden {
                xf[i] += ffnh[i];
            }
            x = self
                .cuda
                .upload_f32(&xf)
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;
        }

        // final norm
        let won = &self.weights["output_norm"].0;
        let normed = self
            .cuda
            .rmsnorm_dev(&x, won, eps, hidden)
            .map_err(|e| RuntimeError::Generation(e.to_string()))?;
        // logits: need output projection (lm_head). Use model's output weight if present.
        // For simplicity, return the normed vector; full logits need lm_head matvec.
        // Most models have "output.weight" or "lm_head.weight".
        let lm_name = if self.model.tensor("output.weight").is_ok() {
            "output.weight"
        } else {
            "lm_head.weight"
        };
        // upload lm_head if not present
        if !self.weights.contains_key(lm_name) {
            let tensor = self.model.tensor(lm_name)?;
            let rows = tensor.shape()[1] as usize;
            let cols = tensor.shape()[0] as usize;
            let mut buf = vec![0.0f32; rows * cols];
            quarrel_gguf::quant::dequantize(tensor.as_bytes(), tensor.dtype(), &mut buf)
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;
            let slice = self
                .cuda
                .upload_f32(&buf)
                .map_err(|e| RuntimeError::Generation(e.to_string()))?;
            self.weights.insert(lm_name.to_owned(), (slice, rows, cols));
        }
        let wlm = &self.weights[lm_name];
        let logits_dev = self
            .cuda
            .matvec_f32_dev(&wlm.0, &normed, wlm.1, wlm.2)
            .map_err(|e| RuntimeError::Generation(e.to_string()))?;
        let logits = self
            .cuda
            .download_f32(&logits_dev)
            .map_err(|e| RuntimeError::Generation(e.to_string()))?;
        self.kv_len += 1;
        Ok(logits)
    }
}
