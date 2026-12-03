//! Apple Metal backend: MSL kernels, budgeted tensor pool, and Metal-resident LoRA (`P6-03`, `P3-09`).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use std::collections::HashMap;

use half::f16;
use thiserror::Error;

/// Embedded Metal Shading Language (MSL) compute kernel source.
pub const MSL_KERNEL_SOURCE: &str = include_str!("../shaders/quarrel_metal.metal");

/// Errors returned by the Metal backend.
#[derive(Debug, Error)]
pub enum MetalError {
    /// Metal runtime or `xcrun metal` compiler is unavailable on this host.
    #[error("metal unavailable: {0}")]
    Unavailable(String),
    /// Invalid kernel dimensions, LoRA rank/shape, or tensor lengths.
    #[error("invalid metal input: {0}")]
    InvalidInput(String),
    /// Tensor pool memory budget exceeded.
    #[error(
        "metal tensor pool budget exceeded: requested {requested} bytes, available {available} bytes"
    )]
    OutOfMemory {
        /// Requested allocation size in bytes.
        requested: usize,
        /// Remaining budget in bytes.
        available: usize,
    },
    /// MSL compilation failed on macOS.
    #[error("metal shader compilation failed: {0}")]
    ShaderCompile(String),
}

/// Metadata for a pooled Metal shared-memory buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetalBuffer {
    /// Unique buffer ID within the pool.
    pub id: u64,
    /// Allocation size in bytes.
    pub bytes: usize,
    /// Host/shared backing storage.
    pub data: Vec<u8>,
}

/// Budgeted Metal tensor pool with free-list reuse (`P6-03`).
#[derive(Debug)]
pub struct MetalTensorPool {
    budget_bytes: usize,
    used_bytes: usize,
    next_id: u64,
    free_list: Vec<MetalBuffer>,
}

impl MetalTensorPool {
    /// Creates a new tensor pool bounded by `budget_bytes`.
    #[must_use]
    pub const fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            next_id: 1,
            free_list: Vec::new(),
        }
    }

    /// Returns the total configured pool budget in bytes.
    #[must_use]
    pub const fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    /// Returns the currently allocated bytes across active buffers.
    #[must_use]
    pub const fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    /// Allocates (or reuses from the free list) a buffer of `bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::OutOfMemory`] if `bytes` exceeds the remaining budget.
    pub fn alloc(&mut self, bytes: usize) -> Result<MetalBuffer, MetalError> {
        let available = self.budget_bytes.saturating_sub(self.used_bytes);
        if bytes > available {
            return Err(MetalError::OutOfMemory {
                requested: bytes,
                available,
            });
        }
        if let Some(pos) = self.free_list.iter().position(|b| b.bytes >= bytes) {
            let mut buf = self.free_list.swap_remove(pos);
            buf.data.resize(bytes, 0);
            buf.data.fill(0);
            buf.bytes = bytes;
            self.used_bytes += bytes;
            return Ok(buf);
        }
        let id = self.next_id;
        self.next_id += 1;
        self.used_bytes += bytes;
        Ok(MetalBuffer {
            id,
            bytes,
            data: vec![0u8; bytes],
        })
    }

    /// Returns `buf` to the pool free list for reuse.
    pub fn release(&mut self, buf: MetalBuffer) {
        self.used_bytes = self.used_bytes.saturating_sub(buf.bytes);
        self.free_list.push(buf);
    }
}

/// A validated Metal-resident LoRA adapter (`P3-09`).
#[derive(Clone, Debug)]
pub struct MetalLoraAdapter {
    /// Target weight tensor name (e.g. `blk.0.attn_q.weight`).
    pub target: String,
    /// Low-rank bottleneck dimension `r`.
    pub rank: usize,
    /// Scaling factor `alpha`.
    pub alpha: f32,
    /// Row-major `[rank, in_features]` A matrix.
    pub a: Vec<f32>,
    /// Row-major `[out_features, rank]` B matrix.
    pub b: Vec<f32>,
    /// Input feature dimension.
    pub in_features: usize,
    /// Output feature dimension.
    pub out_features: usize,
}

impl MetalLoraAdapter {
    /// Constructs and validates a LoRA adapter for Metal-resident merging.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidInput`] on zero rank, non-finite values, or shape mismatch.
    pub fn new(
        target: impl Into<String>,
        rank: usize,
        alpha: f32,
        in_features: usize,
        out_features: usize,
        a: Vec<f32>,
        b: Vec<f32>,
    ) -> Result<Self, MetalError> {
        if rank == 0 || !alpha.is_finite() {
            return Err(MetalError::InvalidInput(
                "invalid LoRA rank or alpha".to_owned(),
            ));
        }
        if a.len() != rank * in_features || b.len() != out_features * rank {
            return Err(MetalError::InvalidInput(
                "LoRA A/B shape mismatch".to_owned(),
            ));
        }
        if !a.iter().all(|v| v.is_finite()) || !b.iter().all(|v| v.is_finite()) {
            return Err(MetalError::InvalidInput(
                "LoRA matrices must be finite".to_owned(),
            ));
        }
        Ok(Self {
            target: target.into(),
            rank,
            alpha,
            a,
            b,
            in_features,
            out_features,
        })
    }

    /// Returns `alpha / rank` scaling factor.
    #[must_use]
    pub fn scale(&self) -> f32 {
        self.alpha / (self.rank as f32)
    }
}

/// Manages named Metal-resident LoRA adapter sets with hot-swap support (`P3-09`).
#[derive(Debug, Default)]
pub struct MetalLoraManager {
    sets: HashMap<String, Vec<MetalLoraAdapter>>,
    active: Option<String>,
}

impl MetalLoraManager {
    /// Creates an empty LoRA manager.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Installs or replaces a named LoRA adapter set.
    pub fn install(&mut self, name: impl Into<String>, adapters: Vec<MetalLoraAdapter>) {
        self.sets.insert(name.into(), adapters);
    }

    /// Activates an installed adapter set by name.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidInput`] if `name` is not installed.
    pub fn activate(&mut self, name: &str) -> Result<(), MetalError> {
        if !self.sets.contains_key(name) {
            return Err(MetalError::InvalidInput(format!(
                "unknown LoRA adapter set: {name}"
            )));
        }
        self.active = Some(name.to_owned());
        Ok(())
    }

    /// Deactivates the current LoRA set, restoring base weights.
    pub fn deactivate(&mut self) {
        self.active = None;
    }

    /// Returns the active LoRA set name, if any.
    #[must_use]
    pub fn active(&self) -> Option<&str> {
        self.active.as_deref()
    }

    /// Applies the active LoRA delta for `target` onto `base_weights` (`[out_features, in_features]`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidInput`] if dimensions mismatch.
    pub fn apply_active(
        &self,
        target: &str,
        base_weights: &mut [f32],
        out_features: usize,
        in_features: usize,
    ) -> Result<bool, MetalError> {
        let Some(active_name) = &self.active else {
            return Ok(false);
        };
        let Some(adapters) = self.sets.get(active_name) else {
            return Ok(false);
        };
        let mut applied = false;
        for adapter in adapters.iter().filter(|a| a.target == target) {
            if adapter.out_features != out_features || adapter.in_features != in_features {
                return Err(MetalError::InvalidInput(
                    "LoRA target weight shape mismatch".to_owned(),
                ));
            }
            MetalBackend::lora_merge_f32(
                base_weights,
                &adapter.a,
                &adapter.b,
                out_features,
                in_features,
                adapter.rank,
                adapter.scale(),
            )?;
            applied = true;
        }
        Ok(applied)
    }
}

/// Compiles [`MSL_KERNEL_SOURCE`] via `xcrun -sdk macosx metal` on macOS.
///
/// # Errors
///
/// Always returns [`MetalError::Unavailable`] on non-macOS hosts.
pub fn compile_metallib() -> Result<Vec<u8>, MetalError> {
    #[cfg(target_os = "macos")]
    {
        use std::{fs, process::Command};
        let pid = std::process::id();
        let dir = std::env::temp_dir();
        let src = dir.join(format!("quarrel-metal-{pid}.metal"));
        let air = dir.join(format!("quarrel-metal-{pid}.air"));
        let lib = dir.join(format!("quarrel-metal-{pid}.metallib"));
        fs::write(&src, MSL_KERNEL_SOURCE).map_err(|e| MetalError::ShaderCompile(e.to_string()))?;
        let status = Command::new("xcrun")
            .args(["-sdk", "macosx", "metal", "-c"])
            .arg(&src)
            .arg("-o")
            .arg(&air)
            .status()
            .map_err(|e| MetalError::Unavailable(e.to_string()))?;
        let _ = fs::remove_file(&src);
        if !status.success() {
            let _ = fs::remove_file(&air);
            return Err(MetalError::ShaderCompile(
                "xcrun metal compilation failed".to_owned(),
            ));
        }
        let lib_status = Command::new("xcrun")
            .args(["-sdk", "macosx", "metallib"])
            .arg(&air)
            .arg("-o")
            .arg(&lib)
            .status()
            .map_err(|e| MetalError::Unavailable(e.to_string()))?;
        let _ = fs::remove_file(&air);
        if !lib_status.success() {
            let _ = fs::remove_file(&lib);
            return Err(MetalError::ShaderCompile(
                "xcrun metallib link failed".to_owned(),
            ));
        }
        let bytes = fs::read(&lib).map_err(|e| MetalError::ShaderCompile(e.to_string()))?;
        let _ = fs::remove_file(&lib);
        Ok(bytes)
    }
    #[cfg(not(target_os = "macos"))]
    {
        Err(MetalError::Unavailable(
            "Apple Metal compilation requires macOS".to_owned(),
        ))
    }
}

/// Apple Metal backend with MSL kernels, tensor pool, and Metal-resident LoRA (`P6-03`, `P3-09`).
#[derive(Debug, Default)]
pub struct MetalBackend;

impl MetalBackend {
    /// Creates a Metal backend handle.
    #[must_use]
    pub fn new() -> Self {
        Self
    }

    /// Returns `true` when running on macOS.
    #[must_use]
    pub const fn is_platform_supported() -> bool {
        cfg!(target_os = "macos")
    }

    /// Reference F32 matrix-vector product matching `quarrel_matvec_f32`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidInput`] on shape mismatch.
    pub fn matvec_f32(
        &self,
        weights: &[f32],
        input: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, MetalError> {
        if weights.len() != rows * cols || input.len() != cols {
            return Err(MetalError::InvalidInput(
                "matvec_f32 shape mismatch".to_owned(),
            ));
        }
        let mut out = vec![0.0f32; rows];
        for (row, dst) in out.iter_mut().enumerate() {
            let base = row * cols;
            let mut acc = 0.0f32;
            for col in 0..cols {
                acc = weights[base + col].mul_add(input[col], acc);
            }
            *dst = acc;
        }
        Ok(out)
    }

    /// Reference Q8_0 matrix-vector product matching `quarrel_matvec_q8_0`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidInput`] on alignment or length mismatch.
    pub fn matvec_q8_0(
        &self,
        weights: &[u8],
        input: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, MetalError> {
        if !cols.is_multiple_of(32) || input.len() != cols {
            return Err(MetalError::InvalidInput(
                "matvec_q8_0 requires cols multiple of 32".to_owned(),
            ));
        }
        let blocks_per_row = cols / 32;
        if weights.len() != rows * blocks_per_row * 34 {
            return Err(MetalError::InvalidInput(
                "matvec_q8_0 byte length mismatch".to_owned(),
            ));
        }
        let mut out = vec![0.0f32; rows];
        for (row, dst) in out.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for blk in 0..blocks_per_row {
                let off = (row * blocks_per_row + blk) * 34;
                let scale = f16::from_le_bytes([weights[off], weights[off + 1]]).to_f32();
                let mut sum = 0.0f32;
                let x_base = blk * 32;
                for i in 0..32 {
                    sum = f32::from(weights[off + 2 + i] as i8).mul_add(input[x_base + i], sum);
                }
                acc = scale.mul_add(sum, acc);
            }
            *dst = acc;
        }
        Ok(out)
    }

    /// Reference RMSNorm matching `quarrel_rmsnorm_f32`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidInput`] on empty or mismatched slices.
    pub fn rmsnorm_f32(
        &self,
        input: &[f32],
        weight: &[f32],
        eps: f32,
    ) -> Result<Vec<f32>, MetalError> {
        if input.is_empty() || input.len() != weight.len() {
            return Err(MetalError::InvalidInput(
                "rmsnorm length mismatch".to_owned(),
            ));
        }
        let sq: f32 = input.iter().map(|v| v * v).sum();
        let inv_rms = 1.0 / (sq / (input.len() as f32) + eps).sqrt();
        Ok(input
            .iter()
            .zip(weight)
            .map(|(&x, &w)| x * inv_rms * w)
            .collect())
    }

    /// Reference interleaved RoPE matching `quarrel_rope_f32`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidInput`] on invalid geometry.
    pub fn rope_interleaved(
        &self,
        data: &mut [f32],
        heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        theta: f32,
    ) -> Result<(), MetalError> {
        if data.len() != heads * head_dim || rope_dim > head_dim || !rope_dim.is_multiple_of(2) {
            return Err(MetalError::InvalidInput(
                "rope geometry mismatch".to_owned(),
            ));
        }
        let pairs = rope_dim / 2;
        for head in 0..heads {
            for pair in 0..pairs {
                let angle = (pos as f32) / theta.powf((2 * pair) as f32 / (rope_dim as f32));
                let (s, c) = angle.sin_cos();
                let base = head * head_dim + 2 * pair;
                let x0 = data[base];
                let x1 = data[base + 1];
                data[base] = x0 * c - x1 * s;
                data[base + 1] = x0 * s + x1 * c;
            }
        }
        Ok(())
    }

    /// Reference SwiGLU activation matching `quarrel_silu_f32`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidInput`] on mismatched slice lengths.
    pub fn silu_mul(&self, gate: &[f32], up: &[f32]) -> Result<Vec<f32>, MetalError> {
        if gate.len() != up.len() {
            return Err(MetalError::InvalidInput(
                "silu_mul length mismatch".to_owned(),
            ));
        }
        Ok(gate
            .iter()
            .zip(up)
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect())
    }

    /// Reference LoRA merge (`base_w += scale * (B @ A)`) matching `quarrel_lora_merge_f32`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidInput`] on shape mismatch.
    pub fn lora_merge_f32(
        base_w: &mut [f32],
        a: &[f32],
        b: &[f32],
        out_features: usize,
        in_features: usize,
        rank: usize,
        scale: f32,
    ) -> Result<(), MetalError> {
        if base_w.len() != out_features * in_features
            || a.len() != rank * in_features
            || b.len() != out_features * rank
        {
            return Err(MetalError::InvalidInput(
                "lora_merge_f32 shape mismatch".to_owned(),
            ));
        }
        for row in 0..out_features {
            for col in 0..in_features {
                let mut acc = 0.0f32;
                for r in 0..rank {
                    acc = b[row * rank + r].mul_add(a[r * in_features + col], acc);
                }
                base_w[row * in_features + col] += scale * acc;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msl_source_contains_all_kernels() {
        for sym in [
            "quarrel_matvec_f32",
            "quarrel_matvec_q8_0",
            "quarrel_rmsnorm_f32",
            "quarrel_rope_f32",
            "quarrel_silu_f32",
            "quarrel_lora_merge_f32",
        ] {
            assert!(MSL_KERNEL_SOURCE.contains(sym), "missing MSL kernel {sym}");
        }
    }

    #[test]
    fn tensor_pool_enforces_budget_and_reuses_buffers() {
        let mut pool = MetalTensorPool::new(1024);
        let b1 = pool.alloc(600).unwrap();
        assert_eq!(pool.used_bytes(), 600);
        assert!(matches!(
            pool.alloc(500),
            Err(MetalError::OutOfMemory { .. })
        ));
        pool.release(b1);
        assert_eq!(pool.used_bytes(), 0);
        let b2 = pool.alloc(500).unwrap();
        assert_eq!(b2.id, 1);
        assert_eq!(pool.used_bytes(), 500);
    }

    #[test]
    fn metal_lora_manager_installs_activates_and_merges() {
        let mut mgr = MetalLoraManager::new();
        let adapter = MetalLoraAdapter::new(
            "blk.0.attn_q.weight",
            2,
            4.0,
            2,
            2,
            vec![1.0, 0.0, 0.0, 1.0],
            vec![1.0, 2.0, 3.0, 4.0],
        )
        .unwrap();
        mgr.install("adapter-a", vec![adapter]);
        mgr.activate("adapter-a").unwrap();
        assert_eq!(mgr.active(), Some("adapter-a"));

        let mut base = vec![10.0, 10.0, 10.0, 10.0];
        let applied = mgr
            .apply_active("blk.0.attn_q.weight", &mut base, 2, 2)
            .unwrap();
        assert!(applied);
        // scale = 4.0 / 2 = 2.0; B @ A = [[1, 2], [3, 4]] -> delta = [[2, 4], [6, 8]]
        assert_eq!(base, vec![12.0, 14.0, 16.0, 18.0]);

        mgr.deactivate();
        assert_eq!(mgr.active(), None);
    }

    #[test]
    fn metal_reference_kernels_match_expected_outputs() {
        let metal = MetalBackend::new();
        let out = metal
            .matvec_f32(&[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0], 2, 2)
            .unwrap();
        assert_eq!(out, vec![17.0, 39.0]);

        let mut blk = Vec::with_capacity(34);
        blk.extend_from_slice(&f16::from_f32(0.5).to_le_bytes());
        blk.extend_from_slice(&[2i8 as u8; 32]);
        let q8 = metal.matvec_q8_0(&blk, &[1.0f32; 32], 1, 32).unwrap();
        assert!((q8[0] - 32.0).abs() < 1e-3);

        let norm = metal.rmsnorm_f32(&[3.0, 4.0], &[1.0, 1.0], 1e-5).unwrap();
        assert!((norm[0] - 3.0 / (12.5f32 + 1e-5).sqrt()).abs() < 1e-5);

        let mut qk = vec![1.0, 0.0, 0.0, 1.0];
        metal
            .rope_interleaved(&mut qk, 1, 4, 4, 1, 10000.0)
            .unwrap();
        assert!((qk[0] - 1.0f32.cos()).abs() < 1e-5);
        assert!((qk[1] - 1.0f32.sin()).abs() < 1e-5);

        let silu = metal.silu_mul(&[0.0, 2.0], &[3.0, 4.0]).unwrap();
        assert!((silu[0] - 0.0).abs() < 1e-6);
        assert!((silu[1] - (2.0 / (1.0 + (-2.0f32).exp())) * 4.0).abs() < 1e-5);
    }
}
