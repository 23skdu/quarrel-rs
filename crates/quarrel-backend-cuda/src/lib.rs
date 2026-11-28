//! CUDA backend for `quarrel-rs` (roadmap P6-01, in progress).
//!
//! This crate is the landing zone for the CUDA execution backend. Today it
//! provides device discovery and a smoke-tested vector-add kernel used to
//! validate that `cudarc` and the local toolchain agree. Full GGUF inference
//! on the device (layer split, paged KV in VRAM, FP16 weights) is tracked by
//! P6-01/P6-02.

#![deny(missing_docs)]

use cudarc::driver::{CudaContext, DriverError, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::compile_ptx;
use std::sync::Arc;
use thiserror::Error;

/// Errors reported by the CUDA backend.
#[derive(Clone, Debug, PartialEq, Error)]
#[non_exhaustive]
pub enum CudaError {
    /// No CUDA device was found.
    #[error("no CUDA device available")]
    NoDevice,
    /// A cudarc/driver operation failed.
    #[error("CUDA driver error: {0}")]
    Driver(String),
    /// NVRTC compilation failed.
    #[error("NVRTC compilation failed: {0}")]
    Compile(String),
}

impl From<DriverError> for CudaError {
    fn from(err: DriverError) -> Self {
        CudaError::Driver(err.to_string())
    }
}

/// A handle to a single CUDA device.
pub struct CudaDeviceHandle {
    ctx: Arc<CudaContext>,
}

impl CudaDeviceHandle {
    /// Initialise device 0.
    pub fn new() -> Result<Self, CudaError> {
        let ctx = CudaContext::new(0).map_err(CudaError::from)?;
        Ok(Self { ctx })
    }

    /// Number of devices reported by the driver (best effort).
    pub fn device_count() -> usize {
        CudaContext::new(0).map(|_| 1usize).unwrap_or(0)
    }

    /// Run a vector-add kernel: `out[i] = a[i] + b[i]`.
    pub fn vector_add(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>, CudaError> {
        if a.len() != b.len() {
            return Err(CudaError::Driver("length mismatch".to_owned()));
        }
        let n = a.len();
        let ptx = compile_ptx(
            r#"
extern "C" __global__ void vadd(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}
"#,
        )
        .map_err(|err| CudaError::Compile(err.to_string()))?;
        let module = self
            .ctx
            .load_module(ptx)
            .map_err(|err| CudaError::Driver(err.to_string()))?;
        let f = module
            .load_function("vadd")
            .map_err(|err| CudaError::Driver(err.to_string()))?;

        let stream = self.ctx.default_stream();
        let d_a = stream.clone_htod(a).map_err(CudaError::from)?;
        let d_b = stream.clone_htod(b).map_err(CudaError::from)?;
        let mut d_out = stream.alloc_zeros::<f32>(n).map_err(CudaError::from)?;

        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut launch = stream.launch_builder(&f);
        launch.arg(&d_a);
        launch.arg(&d_b);
        launch.arg(&mut d_out);
        let n_i32 = n as i32;
        launch.arg(&n_i32);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;

        let out = stream.clone_dtoh(&d_out).map_err(CudaError::from)?;
        Ok(out)
    }

    /// F32 matrix-vector product on the device: `out[i] = sum_j W[i*cols+j]*x[j]`.
    pub fn matvec_f32(
        &self,
        weights: &[f32],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        if weights.len() != rows * cols || x.len() != cols {
            return Err(CudaError::Driver("shape mismatch".to_owned()));
        }
        let ptx = compile_ptx(
            r#"
extern "C" __global__ void matvec_f32(const float* w, const float* x, float* out, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) {
        float acc = 0.0f;
        for (int j = 0; j < cols; j++) acc += w[i*cols + j] * x[j];
        out[i] = acc;
    }
}
"#,
        )
        .map_err(|e| CudaError::Compile(e.to_string()))?;
        let module = self
            .ctx
            .load_module(ptx)
            .map_err(|e| CudaError::Driver(e.to_string()))?;
        let f = module
            .load_function("matvec_f32")
            .map_err(|e| CudaError::Driver(e.to_string()))?;
        let stream = self.ctx.default_stream();
        let d_w = stream.clone_htod(weights).map_err(CudaError::from)?;
        let d_x = stream.clone_htod(x).map_err(CudaError::from)?;
        let mut d_out = stream.alloc_zeros::<f32>(rows).map_err(CudaError::from)?;
        let cfg = LaunchConfig::for_num_elems(rows as u32);
        let mut launch = stream.launch_builder(&f);
        launch.arg(&d_w);
        launch.arg(&d_x);
        launch.arg(&mut d_out);
        let r = rows as i32;
        let c = cols as i32;
        launch.arg(&r);
        launch.arg(&c);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        stream.clone_dtoh(&d_out).map_err(CudaError::from)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_discovery_does_not_panic() {
        let _ = CudaDeviceHandle::device_count();
    }

    #[test]
    fn vector_add_matches_cpu() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA test: no device");
            return;
        };
        let a: Vec<f32> = (0..1024).map(|i| i as f32 * 0.5).collect();
        let b: Vec<f32> = (0..1024).map(|i| i as f32 * -0.25).collect();
        let expected: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
        let got = handle.vector_add(&a, &b).unwrap();
        assert_eq!(got, expected);
    }

    #[test]
    fn matvec_f32_matches_cpu() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA test: no device");
            return;
        };
        let rows = 32;
        let cols = 64;
        let weights: Vec<f32> = (0..rows * cols).map(|i| (i as f32 * 0.01) - 1.0).collect();
        let x: Vec<f32> = (0..cols).map(|i| i as f32 * 0.1).collect();
        let mut expected = vec![0.0f32; rows];
        for i in 0..rows {
            let mut s = 0.0f32;
            for j in 0..cols {
                s += weights[i * cols + j] * x[j];
            }
            expected[i] = s;
        }
        let got = handle.matvec_f32(&weights, &x, rows, cols).unwrap();
        for (a, b) in expected.iter().zip(&got) {
            assert!((a - b).abs() < 1e-3, "diff {}", (a - b).abs());
        }
    }
}
