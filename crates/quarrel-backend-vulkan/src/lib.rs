//! Vulkan compute backend and GLSL/SPIR-V kernels for `quarrel-rs` (`P9-02`).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use std::{
    fs,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

use half::f16;
use thiserror::Error;

/// Embedded GLSL 450 compute shaders for Vulkan compute dispatch.
pub mod shaders {
    /// F32 matrix-vector multiplication (`y = W * x`).
    pub const MATVEC_F32: &str = include_str!("../shaders/matvec_f32.comp");
    /// Q8_0 quantized matrix-vector multiplication (`y = dequant(W_q8_0) * x`).
    pub const MATVEC_Q8_0: &str = include_str!("../shaders/matvec_q8_0.comp");
    /// RMS normalization (`y = x / rms(x) * w`).
    pub const RMSNORM: &str = include_str!("../shaders/rmsnorm.comp");
    /// Interleaved Rotary Position Embedding (RoPE).
    pub const ROPE: &str = include_str!("../shaders/rope.comp");
    /// SwiGLU `silu(gate) * up`.
    pub const SILU: &str = include_str!("../shaders/silu.comp");
}

/// Identifies one of the built-in Vulkan compute shaders.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VulkanShaderKind {
    /// `matvec_f32.comp`
    MatvecF32,
    /// `matvec_q8_0.comp`
    MatvecQ8_0,
    /// `rmsnorm.comp`
    RmsNorm,
    /// `rope.comp`
    Rope,
    /// `silu.comp`
    Silu,
}

impl VulkanShaderKind {
    /// All built-in shader variants.
    pub const ALL: [Self; 5] = [
        Self::MatvecF32,
        Self::MatvecQ8_0,
        Self::RmsNorm,
        Self::Rope,
        Self::Silu,
    ];

    /// Returns the GLSL 450 source code for this shader.
    #[must_use]
    pub const fn source(self) -> &'static str {
        match self {
            Self::MatvecF32 => shaders::MATVEC_F32,
            Self::MatvecQ8_0 => shaders::MATVEC_Q8_0,
            Self::RmsNorm => shaders::RMSNORM,
            Self::Rope => shaders::ROPE,
            Self::Silu => shaders::SILU,
        }
    }

    /// Returns the canonical shader filename.
    #[must_use]
    pub const fn filename(self) -> &'static str {
        match self {
            Self::MatvecF32 => "matvec_f32.comp",
            Self::MatvecQ8_0 => "matvec_q8_0.comp",
            Self::RmsNorm => "rmsnorm.comp",
            Self::Rope => "rope.comp",
            Self::Silu => "silu.comp",
        }
    }
}

/// Metadata for a discovered Vulkan physical device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanDeviceInfo {
    /// Device index reported by `vulkaninfo`.
    pub index: usize,
    /// Human-readable device name.
    pub name: String,
    /// Reported device type (e.g. `PHYSICAL_DEVICE_TYPE_DISCRETE_GPU`).
    pub device_type: String,
}

/// Errors returned by the Vulkan backend.
#[derive(Debug, Error)]
pub enum VulkanError {
    /// Vulkan runtime or `glslc` compiler is not available on this host.
    #[error("vulkan unavailable: {0}")]
    Unavailable(String),
    /// Invalid kernel dimensions or tensor lengths.
    #[error("invalid vulkan input: {0}")]
    InvalidInput(String),
    /// Shader compilation failed.
    #[error("vulkan shader compilation failed: {0}")]
    ShaderCompile(String),
}

static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

/// Compiles a built-in GLSL compute shader to SPIR-V words using `glslc`.
///
/// # Errors
///
/// Returns [`VulkanError::Unavailable`] if `glslc` is not installed, or
/// [`VulkanError::ShaderCompile`] if compilation fails.
pub fn compile_spirv(kind: VulkanShaderKind) -> Result<Vec<u32>, VulkanError> {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir();
    let src_path = dir.join(format!("quarrel-vk-{pid}-{seq}-{}", kind.filename()));
    let spv_path = dir.join(format!("quarrel-vk-{pid}-{seq}-{}.spv", kind.filename()));

    fs::write(&src_path, kind.source())
        .map_err(|e| VulkanError::ShaderCompile(format!("write shader source: {e}")))?;

    let output = Command::new("glslc")
        .arg("-fshader-stage=compute")
        .arg(&src_path)
        .arg("-o")
        .arg(&spv_path)
        .output();

    let _ = fs::remove_file(&src_path);
    let output = match output {
        Ok(out) => out,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            let _ = fs::remove_file(&spv_path);
            return Err(VulkanError::Unavailable(
                "glslc not found on PATH".to_owned(),
            ));
        }
        Err(err) => {
            let _ = fs::remove_file(&spv_path);
            return Err(VulkanError::ShaderCompile(err.to_string()));
        }
    };

    if !output.status.success() {
        let _ = fs::remove_file(&spv_path);
        return Err(VulkanError::ShaderCompile(
            String::from_utf8_lossy(&output.stderr).trim().to_owned(),
        ));
    }

    let bytes =
        fs::read(&spv_path).map_err(|e| VulkanError::ShaderCompile(format!("read spirv: {e}")))?;
    let _ = fs::remove_file(&spv_path);
    if bytes.len() % 4 != 0 || bytes.len() < 4 {
        return Err(VulkanError::ShaderCompile(
            "invalid SPIR-V byte length".to_owned(),
        ));
    }
    let words: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    if words.first().copied() != Some(0x0723_0203) {
        return Err(VulkanError::ShaderCompile(
            "missing SPIR-V magic header 0x07230203".to_owned(),
        ));
    }
    Ok(words)
}

/// Probes available Vulkan physical devices via `vulkaninfo --summary`.
///
/// # Errors
///
/// Returns [`VulkanError::Unavailable`] if `vulkaninfo` is not present or fails.
pub fn discover_devices() -> Result<Vec<VulkanDeviceInfo>, VulkanError> {
    let output = Command::new("vulkaninfo")
        .arg("--summary")
        .output()
        .map_err(|e| VulkanError::Unavailable(format!("vulkaninfo: {e}")))?;
    if !output.status.success() {
        return Err(VulkanError::Unavailable(
            String::from_utf8_lossy(&output.stderr).trim().to_owned(),
        ));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut devices = Vec::new();
    let mut current_name: Option<String> = None;
    let mut current_type: Option<String> = None;
    for line in stdout.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("deviceName") {
            if let Some((_, val)) = rest.split_once('=') {
                current_name = Some(val.trim().to_owned());
            }
        } else if let Some(rest) = trimmed.strip_prefix("deviceType")
            && let Some((_, val)) = rest.split_once('=')
        {
            current_type = Some(val.trim().to_owned());
        }
        if let (Some(name), Some(device_type)) = (current_name.take(), current_type.take()) {
            devices.push(VulkanDeviceInfo {
                index: devices.len(),
                name,
                device_type,
            });
        }
    }
    Ok(devices)
}

/// Vulkan compute backend with shader registry and host-verified kernel math.
#[derive(Debug, Default)]
pub struct VulkanBackend;

impl VulkanBackend {
    /// Creates a new Vulkan compute backend handle.
    #[must_use]
    pub fn new() -> Self {
        Self
    }

    /// Reference F32 matrix-vector product matching `shaders/matvec_f32.comp`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError::InvalidInput`] on shape mismatch.
    pub fn matvec_f32(
        &self,
        weights: &[f32],
        input: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, VulkanError> {
        if weights.len() != rows * cols || input.len() != cols {
            return Err(VulkanError::InvalidInput(
                "matvec_f32 shape mismatch".to_owned(),
            ));
        }
        let mut out = vec![0.0f32; rows];
        for (row, dst) in out.iter_mut().enumerate() {
            let base = row * cols;
            let mut acc = 0.0f32;
            for col in 0..cols {
                acc += weights[base + col] * input[col];
            }
            *dst = acc;
        }
        Ok(out)
    }

    /// Reference Q8_0 matrix-vector product matching `shaders/matvec_q8_0.comp`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError::InvalidInput`] on alignment or length mismatch.
    pub fn matvec_q8_0(
        &self,
        weights: &[u8],
        input: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, VulkanError> {
        if !cols.is_multiple_of(32) || input.len() != cols {
            return Err(VulkanError::InvalidInput(
                "matvec_q8_0 requires cols multiple of 32".to_owned(),
            ));
        }
        let blocks_per_row = cols / 32;
        let expected_bytes = rows * blocks_per_row * 34;
        if weights.len() != expected_bytes {
            return Err(VulkanError::InvalidInput(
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
                    sum += f32::from(weights[off + 2 + i] as i8) * input[x_base + i];
                }
                acc += scale * sum;
            }
            *dst = acc;
        }
        Ok(out)
    }

    /// Reference RMSNorm matching `shaders/rmsnorm.comp`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError::InvalidInput`] on empty or mismatched slices.
    pub fn rmsnorm_f32(
        &self,
        input: &[f32],
        weight: &[f32],
        eps: f32,
    ) -> Result<Vec<f32>, VulkanError> {
        if input.is_empty() || input.len() != weight.len() {
            return Err(VulkanError::InvalidInput(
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

    /// Reference interleaved RoPE matching `shaders/rope.comp`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError::InvalidInput`] on invalid geometry.
    pub fn rope_interleaved(
        &self,
        data: &mut [f32],
        heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        theta: f32,
    ) -> Result<(), VulkanError> {
        if data.len() != heads * head_dim || rope_dim > head_dim || !rope_dim.is_multiple_of(2) {
            return Err(VulkanError::InvalidInput(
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

    /// Reference SwiGLU activation matching `shaders/silu.comp`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError::InvalidInput`] on mismatched slice lengths.
    pub fn silu_mul(&self, gate: &[f32], up: &[f32]) -> Result<Vec<f32>, VulkanError> {
        if gate.len() != up.len() {
            return Err(VulkanError::InvalidInput(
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
    fn glsl_shaders_compile_to_valid_spirv_when_glslc_is_available() {
        for kind in VulkanShaderKind::ALL {
            match compile_spirv(kind) {
                Ok(words) => {
                    assert_eq!(words[0], 0x0723_0203, "invalid SPIR-V magic for {kind:?}");
                    assert!(words.len() > 8, "SPIR-V too short for {kind:?}");
                }
                Err(VulkanError::Unavailable(_)) => {
                    eprintln!("skipping SPIR-V compile test for {kind:?}: glslc absent");
                    return;
                }
                Err(err) => panic!("shader {kind:?} failed to compile: {err}"),
            }
        }
    }

    #[test]
    fn vulkan_reference_kernels_match_expected_outputs() {
        let vk = VulkanBackend::new();
        let out = vk
            .matvec_f32(&[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0], 2, 2)
            .unwrap();
        assert_eq!(out, vec![17.0, 39.0]);

        let mut blk = Vec::with_capacity(34);
        blk.extend_from_slice(&f16::from_f32(0.5).to_le_bytes());
        blk.extend_from_slice(&[2i8 as u8; 32]);
        let q8 = vk.matvec_q8_0(&blk, &[1.0f32; 32], 1, 32).unwrap();
        assert!((q8[0] - 32.0).abs() < 1e-3);

        let norm = vk.rmsnorm_f32(&[3.0, 4.0], &[1.0, 1.0], 1e-5).unwrap();
        assert!((norm[0] - 3.0 / (12.5f32 + 1e-5).sqrt()).abs() < 1e-5);

        let mut qk = vec![1.0, 0.0, 0.0, 1.0];
        vk.rope_interleaved(&mut qk, 1, 4, 4, 1, 10000.0).unwrap();
        assert!((qk[0] - 1.0f32.cos()).abs() < 1e-5);
        assert!((qk[1] - 1.0f32.sin()).abs() < 1e-5);

        let silu = vk.silu_mul(&[0.0, 2.0], &[3.0, 4.0]).unwrap();
        assert!((silu[0] - 0.0).abs() < 1e-6);
        assert!((silu[1] - (2.0 / (1.0 + (-2.0f32).exp())) * 4.0).abs() < 1e-5);
    }
}
