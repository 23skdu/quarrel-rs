//! AMD ROCm/HIP compute backend and kernels for `quarrel-rs` (`P9-02`).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use std::{
    fs,
    path::Path,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

use half::f16;
use thiserror::Error;

/// Embedded HIP C++ kernel source for AMD CDNA/RDNA GPUs.
pub const HIP_KERNEL_SOURCE: &str = include_str!("../kernels/quarrel_rocm.hip");

/// Metadata for a discovered AMD ROCm KFD GPU node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RocmDeviceInfo {
    /// KFD topology node ID.
    pub node_id: usize,
    /// Marketing or GPU target name.
    pub name: String,
}

/// Errors returned by the ROCm/HIP backend.
#[derive(Debug, Error)]
pub enum RocmError {
    /// ROCm runtime or `hipcc` compiler is not available on this host.
    #[error("rocm unavailable: {0}")]
    Unavailable(String),
    /// Invalid kernel dimensions or tensor lengths.
    #[error("invalid rocm input: {0}")]
    InvalidInput(String),
    /// HIP kernel compilation failed.
    #[error("hip kernel compilation failed: {0}")]
    KernelCompile(String),
}

static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

/// Compiles [`HIP_KERNEL_SOURCE`] to a `.hsaco` code object using `hipcc --genco`.
///
/// # Errors
///
/// Returns [`RocmError::Unavailable`] if `hipcc` is not installed, or
/// [`RocmError::KernelCompile`] if compilation fails.
pub fn compile_hsaco() -> Result<Vec<u8>, RocmError> {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir();
    let src_path = dir.join(format!("quarrel-rocm-{pid}-{seq}.hip"));
    let out_path = dir.join(format!("quarrel-rocm-{pid}-{seq}.hsaco"));

    fs::write(&src_path, HIP_KERNEL_SOURCE)
        .map_err(|e| RocmError::KernelCompile(format!("write hip source: {e}")))?;

    let output = Command::new("hipcc")
        .arg("--genco")
        .arg(&src_path)
        .arg("-o")
        .arg(&out_path)
        .output();

    let _ = fs::remove_file(&src_path);
    let output = match output {
        Ok(out) => out,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            let _ = fs::remove_file(&out_path);
            return Err(RocmError::Unavailable("hipcc not found on PATH".to_owned()));
        }
        Err(err) => {
            let _ = fs::remove_file(&out_path);
            return Err(RocmError::KernelCompile(err.to_string()));
        }
    };

    if !output.status.success() {
        let _ = fs::remove_file(&out_path);
        return Err(RocmError::KernelCompile(
            String::from_utf8_lossy(&output.stderr).trim().to_owned(),
        ));
    }

    let bytes =
        fs::read(&out_path).map_err(|e| RocmError::KernelCompile(format!("read hsaco: {e}")))?;
    let _ = fs::remove_file(&out_path);
    Ok(bytes)
}

/// Probes AMD KFD topology nodes (`/sys/class/kfd/kfd/topology/nodes`).
///
/// # Errors
///
/// Returns [`RocmError::Unavailable`] if KFD is not present on this host.
pub fn discover_devices() -> Result<Vec<RocmDeviceInfo>, RocmError> {
    let nodes_dir = Path::new("/sys/class/kfd/kfd/topology/nodes");
    if !nodes_dir.exists() {
        return Err(RocmError::Unavailable(
            "ROCm KFD topology not present".to_owned(),
        ));
    }
    let mut devices = Vec::new();
    let entries = fs::read_dir(nodes_dir)
        .map_err(|e| RocmError::Unavailable(format!("read kfd nodes: {e}")))?;
    for entry in entries.flatten() {
        let Ok(node_id) = entry.file_name().to_string_lossy().parse::<usize>() else {
            continue;
        };
        let gpu_id_path = entry.path().join("gpu_id");
        let Ok(gpu_id) = fs::read_to_string(gpu_id_path) else {
            continue;
        };
        if gpu_id.trim() == "0" {
            continue;
        }
        let name = fs::read_to_string(entry.path().join("name"))
            .map(|s| s.trim().to_owned())
            .unwrap_or_else(|_| format!("amd-gpu-{node_id}"));
        devices.push(RocmDeviceInfo { node_id, name });
    }
    Ok(devices)
}

/// AMD ROCm/HIP backend with embedded HIP kernels and host-verified reference math.
#[derive(Debug, Default)]
pub struct RocmBackend;

impl RocmBackend {
    /// Creates a new ROCm/HIP backend handle.
    #[must_use]
    pub fn new() -> Self {
        Self
    }

    /// Reference F32 matrix-vector product matching `quarrel_matvec_f32`.
    ///
    /// # Errors
    ///
    /// Returns [`RocmError::InvalidInput`] on shape mismatch.
    pub fn matvec_f32(
        &self,
        weights: &[f32],
        input: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, RocmError> {
        if weights.len() != rows * cols || input.len() != cols {
            return Err(RocmError::InvalidInput(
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
    /// Returns [`RocmError::InvalidInput`] on alignment or length mismatch.
    pub fn matvec_q8_0(
        &self,
        weights: &[u8],
        input: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, RocmError> {
        if !cols.is_multiple_of(32) || input.len() != cols {
            return Err(RocmError::InvalidInput(
                "matvec_q8_0 requires cols multiple of 32".to_owned(),
            ));
        }
        let blocks_per_row = cols / 32;
        if weights.len() != rows * blocks_per_row * 34 {
            return Err(RocmError::InvalidInput(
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
    /// Returns [`RocmError::InvalidInput`] on empty or mismatched slices.
    pub fn rmsnorm_f32(
        &self,
        input: &[f32],
        weight: &[f32],
        eps: f32,
    ) -> Result<Vec<f32>, RocmError> {
        if input.is_empty() || input.len() != weight.len() {
            return Err(RocmError::InvalidInput(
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
    /// Returns [`RocmError::InvalidInput`] on invalid geometry.
    pub fn rope_interleaved(
        &self,
        data: &mut [f32],
        heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        theta: f32,
    ) -> Result<(), RocmError> {
        if data.len() != heads * head_dim || rope_dim > head_dim || !rope_dim.is_multiple_of(2) {
            return Err(RocmError::InvalidInput("rope geometry mismatch".to_owned()));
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
    /// Returns [`RocmError::InvalidInput`] on mismatched slice lengths.
    pub fn silu_mul(&self, gate: &[f32], up: &[f32]) -> Result<Vec<f32>, RocmError> {
        if gate.len() != up.len() {
            return Err(RocmError::InvalidInput(
                "silu_mul length mismatch".to_owned(),
            ));
        }
        Ok(gate
            .iter()
            .zip(up)
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hip_kernel_source_contains_all_entry_points() {
        for sym in [
            "quarrel_matvec_f32",
            "quarrel_matvec_q8_0",
            "quarrel_rmsnorm_f32",
            "quarrel_rope_f32",
            "quarrel_silu_f32",
        ] {
            assert!(HIP_KERNEL_SOURCE.contains(sym), "missing {sym}");
        }
        if let Err(RocmError::KernelCompile(msg)) = compile_hsaco() {
            panic!("hipcc failed unexpectedly: {msg}");
        }
    }

    #[test]
    fn rocm_reference_kernels_match_expected_outputs() {
        let rocm = RocmBackend::new();
        let out = rocm
            .matvec_f32(&[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0], 2, 2)
            .unwrap();
        assert_eq!(out, vec![17.0, 39.0]);

        let mut blk = Vec::with_capacity(34);
        blk.extend_from_slice(&f16::from_f32(0.5).to_le_bytes());
        blk.extend_from_slice(&[2i8 as u8; 32]);
        let q8 = rocm.matvec_q8_0(&blk, &[1.0f32; 32], 1, 32).unwrap();
        assert!((q8[0] - 32.0).abs() < 1e-3);

        let norm = rocm.rmsnorm_f32(&[3.0, 4.0], &[1.0, 1.0], 1e-5).unwrap();
        assert!((norm[0] - 3.0 / (12.5f32 + 1e-5).sqrt()).abs() < 1e-5);

        let mut qk = vec![1.0, 0.0, 0.0, 1.0];
        rocm.rope_interleaved(&mut qk, 1, 4, 4, 1, 10000.0).unwrap();
        assert!((qk[0] - 1.0f32.cos()).abs() < 1e-5);
        assert!((qk[1] - 1.0f32.sin()).abs() < 1e-5);

        let silu = rocm.silu_mul(&[0.0, 2.0], &[3.0, 4.0]).unwrap();
        assert!((silu[0] - 0.0).abs() < 1e-6);
        assert!((silu[1] - (2.0 / (1.0 + (-2.0f32).exp())) * 4.0).abs() < 1e-5);
    }
}
