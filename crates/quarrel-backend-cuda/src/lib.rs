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

pub use cudarc::driver::CudaSlice;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

/// A handle to a single CUDA device.
///
/// Cloning a handle shares the underlying context and the PTX module cache,
/// so a `GpuForwardPass` and an `InferenceSession` can cheaply fork from one
/// another without recompiling kernels.
#[derive(Clone)]
pub struct CudaDeviceHandle {
    ctx: Arc<CudaContext>,
    modules: Arc<Mutex<HashMap<String, Arc<cudarc::driver::CudaModule>>>>,
    compiles: Arc<AtomicU64>,
}

impl CudaDeviceHandle {
    /// Initialise device 0.
    pub fn new() -> Result<Self, CudaError> {
        let ctx = CudaContext::new(0).map_err(CudaError::from)?;
        Ok(Self {
            ctx,
            modules: Arc::new(Mutex::new(HashMap::new())),
            compiles: Arc::new(AtomicU64::new(0)),
        })
    }

    /// Number of NVRTC compilations this handle's module cache has performed.
    ///
    /// Every kernel is compiled at most once per handle; this counter exists so
    /// tests can assert that repeated calls do not recompile.
    #[must_use]
    pub fn compile_count(&self) -> u64 {
        self.compiles.load(Ordering::Relaxed)
    }

    /// Number of devices reported by the driver (best effort).
    pub fn device_count() -> usize {
        CudaContext::new(0).map(|_| 1usize).unwrap_or(0)
    }

    /// Upload a host slice to device memory.
    pub fn upload_f32(&self, data: &[f32]) -> Result<CudaSlice<f32>, CudaError> {
        self.ctx
            .default_stream()
            .clone_htod(data)
            .map_err(CudaError::from)
    }

    /// Allocate zeroed device memory.
    pub fn alloc_f32(&self, n: usize) -> Result<CudaSlice<f32>, CudaError> {
        self.ctx
            .default_stream()
            .alloc_zeros::<f32>(n)
            .map_err(CudaError::from)
    }

    /// Download device memory to a host vector.
    pub fn download_f32(&self, s: &CudaSlice<f32>) -> Result<Vec<f32>, CudaError> {
        self.ctx
            .default_stream()
            .clone_dtoh(s)
            .map_err(CudaError::from)
    }

    /// Borrow the underlying context.
    pub fn context(&self) -> Arc<CudaContext> {
        self.ctx.clone()
    }

    /// Fetch (or compile once) the PTX module for `name`.
    ///
    /// The NVRTC compile runs *outside* the cache lock: it is a multi-millisecond
    /// operation and holding the mutex across it would serialise every other
    /// kernel launch behind it. A second check after compiling drops the work if
    /// another thread won the race.
    fn load_ptx_cached(
        &self,
        name: &str,
        ptx_src: &str,
    ) -> Result<Arc<cudarc::driver::CudaModule>, CudaError> {
        if let Some(m) = self
            .modules
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(name)
            .cloned()
        {
            return Ok(m);
        }
        let ptx = compile_ptx(ptx_src).map_err(|e| CudaError::Compile(e.to_string()))?;
        self.compiles.fetch_add(1, Ordering::Relaxed);
        let m = self
            .ctx
            .load_module(ptx)
            .map_err(|e| CudaError::Driver(e.to_string()))?;
        let mut mods = self.modules.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(existing) = mods.get(name) {
            // Another thread compiled the same kernel while we were compiling.
            return Ok(existing.clone());
        }
        mods.insert(name.to_owned(), m.clone());
        Ok(m)
    }

    /// Device-resident F32 matvec: out = W @ x, where W is [rows, cols] on device.
    pub fn matvec_f32_dev(
        &self,
        w: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<CudaSlice<f32>, CudaError> {
        let ptx = r#"
extern "C" __global__ void mv_f32(const float* w, const float* x, float* out, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    float acc = 0.0f;
    for (int j = 0; j < cols; j++) acc += w[i*cols + j] * x[j];
    out[i] = acc;
}
"#;
        let module = self.load_ptx_cached("mv_f32", ptx)?;
        let f = module
            .load_function("mv_f32")
            .map_err(|e| CudaError::Driver(e.to_string()))?;
        let stream = self.ctx.default_stream();
        let mut d_out = stream.alloc_zeros::<f32>(rows).map_err(CudaError::from)?;
        let cfg = LaunchConfig::for_num_elems(rows as u32);
        let mut launch = stream.launch_builder(&f);
        launch.arg(w);
        launch.arg(x);
        launch.arg(&mut d_out);
        let r = rows as i32;
        let c = cols as i32;
        launch.arg(&r);
        launch.arg(&c);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(d_out)
    }

    /// Device-resident RMSNorm: returns x / rms * w.
    pub fn rmsnorm_dev(
        &self,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        eps: f32,
        n: usize,
    ) -> Result<CudaSlice<f32>, CudaError> {
        let ptx = r#"
extern "C" __global__ void rmsnorm_d(const float* xin, const float* w, float* xout, int n, float eps) {
    __shared__ float ssum;
    if (threadIdx.x == 0) ssum = 0.0f;
    __syncthreads();
    float local = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) local += xin[i] * xin[i];
    atomicAdd(&ssum, local);
    __syncthreads();
    float rms = sqrtf(ssum / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) xout[i] = xin[i] / rms * w[i];
}
"#;
        let module = self.load_ptx_cached("rmsnorm_d", ptx)?;
        let f = module
            .load_function("rmsnorm_d")
            .map_err(|e| CudaError::Driver(e.to_string()))?;
        let stream = self.ctx.default_stream();
        let mut d_out = stream.alloc_zeros::<f32>(n).map_err(CudaError::from)?;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&f);
        launch.arg(x);
        launch.arg(w);
        launch.arg(&mut d_out);
        let ni = n as i32;
        launch.arg(&ni);
        launch.arg(&eps);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(d_out)
    }

    /// Device-resident RoPE in place.
    // Kernel wrapper mirrors the CUDA signature one-to-one; splitting it would obscure that.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_dev(
        &self,
        data: &mut CudaSlice<f32>,
        heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        position: usize,
        theta: f32,
        neox: bool,
    ) -> Result<(), CudaError> {
        let ptx = if neox {
            r#"
extern "C" __global__ void rope_neox(float* data, int heads, int head_dim, int rotary_dim, int position, float theta) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half = rotary_dim / 2;
    int total = heads * half;
    if (idx >= total) return;
    int h = idx / half;
    int i = idx % half;
    int base = h * head_dim;
    float freq = 1.0f / powf(theta, (2.0f * (float)i) / (float)rotary_dim);
    float angle = (float)position * freq;
    float c = cosf(angle);
    float s = sinf(angle);
    float x0 = data[base + i];
    float x1 = data[base + half + i];
    data[base + i] = x0 * c - x1 * s;
    data[base + half + i] = x0 * s + x1 * c;
}
"#
        } else {
            r#"
extern "C" __global__ void rope_interleaved(float* data, int heads, int head_dim, int rotary_dim, int position, float theta) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = heads * (rotary_dim / 2);
    if (idx >= total) return;
    int h = idx / (rotary_dim / 2);
    int i = idx % (rotary_dim / 2);
    int base = h * head_dim + 2 * i;
    float freq = 1.0f / powf(theta, (2.0f * (float)i) / (float)rotary_dim);
    float angle = (float)position * freq;
    float c = cosf(angle);
    float s = sinf(angle);
    float x0 = data[base];
    float x1 = data[base + 1];
    data[base] = x0 * c - x1 * s;
    data[base + 1] = x0 * s + x1 * c;
}
"#
        };
        let name = if neox { "rope_neox_d" } else { "rope_inter_d" };
        let fname = if neox {
            "rope_neox"
        } else {
            "rope_interleaved"
        };
        let module = self.load_ptx_cached(name, ptx)?;
        let f = module
            .load_function(fname)
            .map_err(|e| CudaError::Driver(e.to_string()))?;
        let stream = self.ctx.default_stream();
        let nthreads = heads * (rotary_dim / 2);
        let cfg = LaunchConfig::for_num_elems(nthreads as u32);
        let mut launch = stream.launch_builder(&f);
        launch.arg(data);
        let hi = heads as i32;
        let hdi = head_dim as i32;
        let rdi = rotary_dim as i32;
        let pos = position as i32;
        launch.arg(&hi);
        launch.arg(&hdi);
        launch.arg(&rdi);
        launch.arg(&pos);
        launch.arg(&theta);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Device-resident SiLU in place.
    pub fn silu_dev(&self, x: &mut CudaSlice<f32>) -> Result<(), CudaError> {
        let n = x.len();
        let ptx = r#"
extern "C" __global__ void silu_d(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
}
"#;
        let module = self.load_ptx_cached("silu_d", ptx)?;
        let f = module
            .load_function("silu_d")
            .map_err(|e| CudaError::Driver(e.to_string()))?;
        let stream = self.ctx.default_stream();
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut launch = stream.launch_builder(&f);
        launch.arg(x);
        let ni = n as i32;
        launch.arg(&ni);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Device-resident attention. Returns attended [num_heads*head_dim].
    // Mirrors the multi-head attention kernel's parameter list one-to-one.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_dev(
        &self,
        q: &CudaSlice<f32>,
        keys: &CudaSlice<f32>,
        values: &CudaSlice<f32>,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        seq_len: usize,
        scale: f32,
    ) -> Result<CudaSlice<f32>, CudaError> {
        let out_size = num_heads * head_dim;
        let ptx = r#"
extern "C" __global__ void attn_d(const float* q, const float* K, const float* V, float* out,
    int num_heads, int num_kv_heads, int head_dim, int seq_len, float scale) {
    int h = blockIdx.x;
    if (h >= num_heads) return;
    if (threadIdx.x != 0) return;
    int kv_head = h / (num_heads / num_kv_heads);
    int hd = head_dim;
    float* scores = (float*)malloc(seq_len * sizeof(float));
    float maxs = -1e30f;
    for (int t = 0; t < seq_len; t++) {
        float s = 0.0f;
        for (int d = 0; d < hd; d++) s += q[h*hd + d] * K[t*num_kv_heads*hd + kv_head*hd + d];
        s *= scale;
        scores[t] = s;
        if (s > maxs) maxs = s;
    }
    float sum = 0.0f;
    for (int t = 0; t < seq_len; t++) { scores[t] = expf(scores[t] - maxs); sum += scores[t]; }
    for (int t = 0; t < seq_len; t++) scores[t] /= sum;
    for (int d = 0; d < hd; d++) {
        float acc = 0.0f;
        for (int t = 0; t < seq_len; t++) acc += scores[t] * V[t*num_kv_heads*hd + kv_head*hd + d];
        out[h*hd + d] = acc;
    }
    free(scores);
}
"#;
        let module = self.load_ptx_cached("attn_d", ptx)?;
        let f = module
            .load_function("attn_d")
            .map_err(|e| CudaError::Driver(e.to_string()))?;
        let stream = self.ctx.default_stream();
        let mut d_out = stream
            .alloc_zeros::<f32>(out_size)
            .map_err(CudaError::from)?;
        let cfg = LaunchConfig {
            grid_dim: (num_heads as u32, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&f);
        launch.arg(q);
        launch.arg(keys);
        launch.arg(values);
        launch.arg(&mut d_out);
        let nh = num_heads as i32;
        let nkh = num_kv_heads as i32;
        let hd = head_dim as i32;
        let sl = seq_len as i32;
        launch.arg(&nh);
        launch.arg(&nkh);
        launch.arg(&hd);
        launch.arg(&sl);
        launch.arg(&scale);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(d_out)
    }

    /// Run a vector-add kernel: `out[i] = a[i] + b[i]`.
    pub fn vector_add(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>, CudaError> {
        if a.len() != b.len() {
            return Err(CudaError::Driver("length mismatch".to_owned()));
        }
        let n = a.len();
        let module = self.load_ptx_cached(
            "vadd",
            r#"
extern "C" __global__ void vadd(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}
"#,
        )?;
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
        let module = self.load_ptx_cached("matvec_f32",
        r#"
extern "C" __global__ void matvec_f32(const float* w, const float* x, float* out, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) {
        float acc = 0.0f;
        for (int j = 0; j < cols; j++) acc += w[i*cols + j] * x[j];
        out[i] = acc;
    }
}
"#)?;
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

    /// Q4_K matrix-vector product on the device.
    pub fn matvec_q4_k(
        &self,
        weights: &[u8],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        // cols must be multiple of 256
        let blocks_per_row = cols / 256;
        let row_bytes = blocks_per_row * 144;
        if weights.len() != rows * row_bytes || x.len() != cols {
            return Err(CudaError::Driver("shape mismatch".to_owned()));
        }
        let module = self.load_ptx_cached("matvec_q4k",
        r#"
__device__ float f16_to_f32(unsigned short h) {
    unsigned int sign = (h & 0x8000) << 16;
    int exp = (h >> 10) & 0x1f;
    unsigned int mant = h & 0x3ff;
    unsigned int f;
    if (exp == 0) {
        if (mant == 0) { f = sign; }
        else {
            exp = 1;
            while ((mant & 0x400) == 0) { mant <<= 1; exp--; }
            mant &= 0x3ff;
            f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7f800000 | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float r; memcpy(&r, &f, sizeof(r)); return r;
}
extern "C" __global__ void matvec_q4k(const unsigned char* w, const float* x, float* out, int rows, int cols, int bpr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    float acc = 0.0f;
    for (int b = 0; b < bpr; b++) {
        const unsigned char* block = w + (i * bpr + b) * 144;
        float d = f16_to_f32(*(const unsigned short*)block);
        float dmin = f16_to_f32(*(const unsigned short*)(block + 2));
        const unsigned char* packed = block + 4;
        const unsigned char* qs = block + 16;
        // params for 8 groups of 32
        float dl[8], ml[8];
        for (int j = 0; j < 8; j++) {
            unsigned char sc, m;
            if (j < 4) {
                sc = packed[j] & 0x3f;
                m = packed[j + 4] & 0x3f;
            } else {
                sc = (packed[j + 4] & 0x0f) | ((packed[j - 4] >> 6) << 4);
                m = (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4);
            }
            dl[j] = d * (float)sc;
            ml[j] = dmin * (float)m;
        }
        for (int n = 0; n < 256; n++) {
            unsigned char byte = qs[32 * (n / 64) + (n % 32)];
            int q = (n % 64 < 32) ? (byte & 0x0f) : (byte >> 4);
            int gi = n / 32;
            float wval = dl[gi] * (float)q - ml[gi];
            acc += wval * x[b * 256 + n];
        }
    }
    out[i] = acc;
}
"#)?;
        let f = module
            .load_function("matvec_q4k")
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
        let bpr = blocks_per_row as i32;
        launch.arg(&r);
        launch.arg(&c);
        launch.arg(&bpr);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        stream.clone_dtoh(&d_out).map_err(CudaError::from)
    }

    /// Q8_0 matrix-vector product on the device.
    pub fn matvec_q8_0(
        &self,
        weights: &[u8],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        let blocks_per_row = cols / 32;
        let row_bytes = blocks_per_row * 34;
        if weights.len() != rows * row_bytes || x.len() != cols {
            return Err(CudaError::Driver("shape mismatch".to_owned()));
        }
        let module = self.load_ptx_cached("matvec_q8_0",
        r#"
__device__ float f16_to_f32(unsigned short h) {
    unsigned int sign = (h & 0x8000) << 16;
    int exp = (h >> 10) & 0x1f;
    unsigned int mant = h & 0x3ff;
    unsigned int f;
    if (exp == 0) {
        if (mant == 0) { f = sign; }
        else { exp = 1; while ((mant & 0x400) == 0) { mant <<= 1; exp--; } mant &= 0x3ff; f = sign | ((exp + 127 - 15) << 23) | (mant << 13); }
    } else if (exp == 31) { f = sign | 0x7f800000 | (mant << 13); }
    else { f = sign | ((exp + 127 - 15) << 23) | (mant << 13); }
    float r; memcpy(&r, &f, sizeof(r)); return r;
}
extern "C" __global__ void matvec_q8_0(const unsigned char* w, const float* x, float* out, int rows, int cols, int bpr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    float acc = 0.0f;
    for (int b = 0; b < bpr; b++) {
        const unsigned char* block = w + (i * bpr + b) * 34;
        float d = f16_to_f32(*(const unsigned short*)block);
        const signed char* qs = (const signed char*)(block + 2);
        for (int j = 0; j < 32; j++) {
            acc += d * (float)qs[j] * x[b * 32 + j];
        }
    }
    out[i] = acc;
}
"#)?;
        let f = module
            .load_function("matvec_q8_0")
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
        let bpr = blocks_per_row as i32;
        launch.arg(&r);
        launch.arg(&c);
        launch.arg(&bpr);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        stream.clone_dtoh(&d_out).map_err(CudaError::from)
    }

    /// Q4_0 matrix-vector product on the device.
    pub fn matvec_q4_0(
        &self,
        weights: &[u8],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        // Q4_0: 18 bytes per 32 values: f16 scale + 16 bytes of nibbles.
        let blocks_per_row = cols / 32;
        let row_bytes = blocks_per_row * 18;
        if weights.len() != rows * row_bytes || x.len() != cols {
            return Err(CudaError::Driver("shape mismatch".to_owned()));
        }
        let module = self.load_ptx_cached("matvec_q4_0",
        r#"
__device__ float f16_to_f32(unsigned short h) {
    unsigned int sign = (h & 0x8000) << 16;
    int exp = (h >> 10) & 0x1f;
    unsigned int mant = h & 0x3ff;
    unsigned int f;
    if (exp == 0) {
        if (mant == 0) { f = sign; }
        else { exp = 1; while ((mant & 0x400) == 0) { mant <<= 1; exp--; } mant &= 0x3ff; f = sign | ((exp + 127 - 15) << 23) | (mant << 13); }
    } else if (exp == 31) { f = sign | 0x7f800000 | (mant << 13); }
    else { f = sign | ((exp + 127 - 15) << 23) | (mant << 13); }
    float r; memcpy(&r, &f, sizeof(r)); return r;
}
extern "C" __global__ void matvec_q4_0(const unsigned char* w, const float* x, float* out, int rows, int cols, int bpr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    float acc = 0.0f;
    for (int b = 0; b < bpr; b++) {
        const unsigned char* block = w + (i * bpr + b) * 18;
        float d = f16_to_f32(*(const unsigned short*)block);
        const unsigned char* qs = block + 2;
        for (int j = 0; j < 32; j++) {
            int q = (j % 2 == 0) ? (qs[j/2] & 0x0f) : (qs[j/2] >> 4);
            float wval = d * (float)(q - 8);
            acc += wval * x[b * 32 + j];
        }
    }
    out[i] = acc;
}
"#)?;
        let f = module
            .load_function("matvec_q4_0")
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
        let bpr = blocks_per_row as i32;
        launch.arg(&r);
        launch.arg(&c);
        launch.arg(&bpr);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        stream.clone_dtoh(&d_out).map_err(CudaError::from)
    }

    /// Q6_K matrix-vector product on the device.
    pub fn matvec_q6_k(
        &self,
        weights: &[u8],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        // Q6_K: 210 bytes per 256 values.
        let blocks_per_row = cols / 256;
        let row_bytes = blocks_per_row * 210;
        if weights.len() != rows * row_bytes || x.len() != cols {
            return Err(CudaError::Driver("shape mismatch".to_owned()));
        }
        let module = self.load_ptx_cached("matvec_q6k",
        r#"
__device__ float f16_to_f32(unsigned short h) {
    unsigned int sign = (h & 0x8000) << 16;
    int exp = (h >> 10) & 0x1f;
    unsigned int mant = h & 0x3ff;
    unsigned int f;
    if (exp == 0) {
        if (mant == 0) { f = sign; }
        else { exp = 1; while ((mant & 0x400) == 0) { mant <<= 1; exp--; } mant &= 0x3ff; f = sign | ((exp + 127 - 15) << 23) | (mant << 13); }
    } else if (exp == 31) { f = sign | 0x7f800000 | (mant << 13); }
    else { f = sign | ((exp + 127 - 15) << 23) | (mant << 13); }
    float r; memcpy(&r, &f, sizeof(r)); return r;
}
extern "C" __global__ void matvec_q6k(const unsigned char* w, const float* x, float* out, int rows, int cols, int bpr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    float acc = 0.0f;
    for (int b = 0; b < bpr; b++) {
        const unsigned char* block = w + (i * bpr + b) * 210;
        // Q6_K layout: ql[128], qh[64], scales[16], d (f16) at end.
        const unsigned char* ql = block;
        const unsigned char* qh = block + 128;
        const signed char* sc = (const signed char*)(block + 192);
        float d = f16_to_f32(*(const unsigned short*)(block + 208));
        for (int n = 0; n < 256; n++) {
            int half = n / 128;
            int lane = (n % 128) / 32;
            int l = n % 32;
            int low, high_shift, scale_delta;
            if (lane == 0) { low = ql[64*half + l] & 0x0f; high_shift = 0; scale_delta = 0; }
            else if (lane == 1) { low = ql[64*half + 32 + l] & 0x0f; high_shift = 2; scale_delta = 2; }
            else if (lane == 2) { low = ql[64*half + l] >> 4; high_shift = 4; scale_delta = 4; }
            else { low = ql[64*half + 32 + l] >> 4; high_shift = 6; scale_delta = 6; }
            int qh_idx = 32 * half + l;
            int high = (qh[qh_idx] >> high_shift) & 0x03;
            int q = (low | (high << 4)) - 32;
            int scale_idx = 8 * half + l / 16 + scale_delta;
            float scale = (float)((signed char)sc[scale_idx]);
            float wval = d * scale * (float)q;
            acc += wval * x[b * 256 + n];
        }
    }
    out[i] = acc;
}
"#)?;
        let f = module
            .load_function("matvec_q6k")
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
        let bpr = blocks_per_row as i32;
        launch.arg(&r);
        launch.arg(&c);
        launch.arg(&bpr);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        stream.clone_dtoh(&d_out).map_err(CudaError::from)
    }

    /// RMSNorm on the device: out[i] = x[i] / sqrt(mean(x^2)+eps) * w[i].
    pub fn rmsnorm(&self, x: &[f32], w: &[f32], eps: f32) -> Result<Vec<f32>, CudaError> {
        let n = x.len();
        if w.len() != n {
            return Err(CudaError::Driver("length mismatch".to_owned()));
        }
        let module = self.load_ptx_cached(
            "rmsnorm",
            r#"
extern "C" __global__ void rmsnorm(const float* x, const float* w, float* out, int n, float eps) {
    // single-block reduction
    __shared__ float ssum;
    if (threadIdx.x == 0) ssum = 0.0f;
    __syncthreads();
    float local = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) local += x[i] * x[i];
    atomicAdd(&ssum, local);
    __syncthreads();
    float rms = sqrtf(ssum / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = x[i] / rms * w[i];
}
"#,
        )?;
        let f = module
            .load_function("rmsnorm")
            .map_err(|e| CudaError::Driver(e.to_string()))?;
        let stream = self.ctx.default_stream();
        let d_x = stream.clone_htod(x).map_err(CudaError::from)?;
        let d_w = stream.clone_htod(w).map_err(CudaError::from)?;
        let mut d_out = stream.alloc_zeros::<f32>(n).map_err(CudaError::from)?;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&f);
        launch.arg(&d_x);
        launch.arg(&d_w);
        launch.arg(&mut d_out);
        let ni = n as i32;
        launch.arg(&ni);
        launch.arg(&eps);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        stream.clone_dtoh(&d_out).map_err(CudaError::from)
    }

    /// Apply RoPE to Q/K in place. q: [heads, head_dim], position, theta, rotary_dim.
    pub fn rope(
        &self,
        data: &mut [f32],
        heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        position: usize,
        theta: f32,
    ) -> Result<(), CudaError> {
        let module = self.load_ptx_cached("rope",
        r#"
extern "C" __global__ void rope(float* data, int heads, int head_dim, int rotary_dim, int position, float theta) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = heads * (rotary_dim / 2);
    if (idx >= total) return;
    int h = idx / (rotary_dim / 2);
    int i = idx % (rotary_dim / 2);
    int base = h * head_dim + 2 * i;
    float freq = 1.0f / powf(theta, (2.0f * i) / (float)rotary_dim);
    float angle = (float)position * freq;
    float c = cosf(angle);
    float s = sinf(angle);
    float x0 = data[base];
    float x1 = data[base + 1];
    data[base] = x0 * c - x1 * s;
    data[base + 1] = x0 * s + x1 * c;
}
"#)?;
        let f = module
            .load_function("rope")
            .map_err(|e| CudaError::Driver(e.to_string()))?;
        let stream = self.ctx.default_stream();
        let mut d = stream.clone_htod(data).map_err(CudaError::from)?;
        let cfg = LaunchConfig::for_num_elems((heads * rotary_dim / 2) as u32);
        let mut launch = stream.launch_builder(&f);
        launch.arg(&mut d);
        let hi = heads as i32;
        let hdi = head_dim as i32;
        let rdi = rotary_dim as i32;
        let pos = position as i32;
        launch.arg(&hi);
        launch.arg(&hdi);
        launch.arg(&rdi);
        launch.arg(&pos);
        launch.arg(&theta);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        let out = stream.clone_dtoh(&d).map_err(CudaError::from)?;
        data.copy_from_slice(&out);
        Ok(())
    }

    /// SiLU activation in place: x = x * sigmoid(x).
    pub fn silu(&self, x: &mut [f32]) -> Result<(), CudaError> {
        let n = x.len();
        let module = self.load_ptx_cached(
            "silu",
            r#"
extern "C" __global__ void silu(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
}
"#,
        )?;
        let f = module
            .load_function("silu")
            .map_err(|e| CudaError::Driver(e.to_string()))?;
        let stream = self.ctx.default_stream();
        let mut d = stream.clone_htod(x).map_err(CudaError::from)?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut launch = stream.launch_builder(&f);
        launch.arg(&mut d);
        let ni = n as i32;
        launch.arg(&ni);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        let out = stream.clone_dtoh(&d).map_err(CudaError::from)?;
        x.copy_from_slice(&out);
        Ok(())
    }

    /// Multi-head attention over a cached KV store.
    // Host reference kernel takes the same explicit geometry as its device twin.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        q: &[f32],
        keys: &[f32],
        values: &[f32],
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        seq_len: usize,
        scale: f32,
    ) -> Result<Vec<f32>, CudaError> {
        let out_size = num_heads * head_dim;
        let module = self.load_ptx_cached(
            "attn",
            r#"
extern "C" __global__ void attn(
    const float* q, const float* K, const float* V, float* out,
    int num_heads, int num_kv_heads, int head_dim, int seq_len, float scale) {
    int h = blockIdx.x;
    if (h >= num_heads) return;
    if (threadIdx.x != 0) return;
    int kv_head = h / (num_heads / num_kv_heads);
    int hd = head_dim;
    float* scores = (float*)malloc(seq_len * sizeof(float));
    float maxs = -1e30f;
    for (int t = 0; t < seq_len; t++) {
        float s = 0.0f;
        for (int d = 0; d < hd; d++) {
            s += q[h*hd + d] * K[t*num_kv_heads*hd + kv_head*hd + d];
        }
        s *= scale;
        scores[t] = s;
        if (s > maxs) maxs = s;
    }
    float sum = 0.0f;
    for (int t = 0; t < seq_len; t++) {
        scores[t] = expf(scores[t] - maxs);
        sum += scores[t];
    }
    for (int t = 0; t < seq_len; t++) scores[t] /= sum;
    for (int d = 0; d < hd; d++) {
        float acc = 0.0f;
        for (int t = 0; t < seq_len; t++) {
            acc += scores[t] * V[t*num_kv_heads*hd + kv_head*hd + d];
        }
        out[h*hd + d] = acc;
    }
    free(scores);
}
"#,
        )?;
        let f = module
            .load_function("attn")
            .map_err(|e| CudaError::Driver(e.to_string()))?;
        let stream = self.ctx.default_stream();
        let d_q = stream.clone_htod(q).map_err(CudaError::from)?;
        let d_k = stream.clone_htod(keys).map_err(CudaError::from)?;
        let d_v = stream.clone_htod(values).map_err(CudaError::from)?;
        let mut d_out = stream
            .alloc_zeros::<f32>(out_size)
            .map_err(CudaError::from)?;
        let cfg = LaunchConfig {
            grid_dim: (num_heads as u32, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&f);
        launch.arg(&d_q);
        launch.arg(&d_k);
        launch.arg(&d_v);
        launch.arg(&mut d_out);
        let nh = num_heads as i32;
        let nkh = num_kv_heads as i32;
        let hd = head_dim as i32;
        let sl = seq_len as i32;
        launch.arg(&nh);
        launch.arg(&nkh);
        launch.arg(&hd);
        launch.arg(&sl);
        launch.arg(&scale);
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
    fn module_cache_compiles_each_kernel_once() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA test: no device");
            return;
        };
        let a: Vec<f32> = (0..64).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..64).map(|i| i as f32 * 2.0).collect();

        // First call compiles the kernel...
        let before = handle.compile_count();
        let first = handle.vector_add(&a, &b).unwrap();
        let after_first = handle.compile_count();
        assert!(after_first > before, "first call should compile the kernel");

        // ...repeated calls must hit the module cache instead of recompiling.
        let second = handle.vector_add(&a, &b).unwrap();
        assert_eq!(
            handle.compile_count(),
            after_first,
            "second call recompiled"
        );

        // A clone shares the same module cache.
        let clone = handle.clone();
        let _ = clone.vector_add(&a, &b).unwrap();
        assert_eq!(
            handle.compile_count(),
            after_first,
            "cloned handle must share the cache"
        );
        assert_eq!(first, second);
    }

    #[test]
    fn matvec_q4_k_matches_cpu() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA test: no device");
            return;
        };
        use quarrel_gguf::matvec::matvec_q4_k as cpu_q4k;
        use quarrel_gguf::quant::quantize_f32_to_q4_k;
        let cols = 256;
        let rows = 4;
        let values: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.001) - 2.0)
            .collect();
        let bytes = quantize_f32_to_q4_k(&values).unwrap();
        let x: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.05).collect();
        // CPU reference
        let mut cpu_out = vec![0.0f32; rows];
        cpu_q4k(&bytes, &x, &mut cpu_out).unwrap();
        // GPU
        let gpu_out = handle.matvec_q4_k(&bytes, &x, rows, cols).unwrap();
        for (a, b) in cpu_out.iter().zip(&gpu_out) {
            assert!((a - b).abs() < 1e-2, "diff {}", (a - b).abs());
        }
    }

    #[test]
    fn matvec_q8_0_matches_cpu() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA test: no device");
            return;
        };
        use quarrel_gguf::matvec::matvec_q8_0 as cpu;
        use quarrel_gguf::quant::quantize_f32_to_q8_0;
        // quarrel-gguf may name differently; fall back to dequantize+cpu f32 if needed.
        let cols = 32;
        let rows = 4;
        let values: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.01) - 1.0)
            .collect();
        let bytes = quantize_f32_to_q8_0(&values).unwrap();
        let x: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.05).collect();
        let mut cpu_out = vec![0.0f32; rows];
        cpu(&bytes, &x, &mut cpu_out).unwrap();
        let gpu_out = handle.matvec_q8_0(&bytes, &x, rows, cols).unwrap();
        for (a, b) in cpu_out.iter().zip(&gpu_out) {
            assert!((a - b).abs() < 1e-2, "diff {}", (a - b).abs());
        }
    }

    #[test]
    fn matvec_q4_0_matches_cpu() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA test: no device");
            return;
        };
        use quarrel_gguf::matvec::matvec_q4_0 as cpu;
        let cols = 32;
        let rows = 4;
        // Build valid Q4_0 blocks: f16 scale=1.0, all nibbles 0 (value -8).
        let mut bytes = Vec::new();
        for _ in 0..rows {
            // f16 1.0 = 0x3C00
            bytes.extend_from_slice(&0x3C00u16.to_le_bytes());
            bytes.extend_from_slice(&[0u8; 16]);
        }
        let x: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.05).collect();
        let mut cpu_out = vec![0.0f32; rows];
        cpu(&bytes, &x, &mut cpu_out).unwrap();
        let gpu_out = handle.matvec_q4_0(&bytes, &x, rows, cols).unwrap();
        for (a, b) in cpu_out.iter().zip(&gpu_out) {
            assert!((a - b).abs() < 1e-3, "diff {}", (a - b).abs());
        }
    }

    #[test]
    fn matvec_q6_k_matches_cpu() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA test: no device");
            return;
        };
        use quarrel_gguf::matvec::matvec_q6_k as cpu;
        use quarrel_gguf::quant::quantize_f32_to_q6_k;
        let cols = 256;
        let rows = 4;
        let values: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.001) - 2.0)
            .collect();
        let bytes = quantize_f32_to_q6_k(&values).unwrap();
        let x: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.05).collect();
        let mut cpu_out = vec![0.0f32; rows];
        cpu(&bytes, &x, &mut cpu_out).unwrap();
        let gpu_out = handle.matvec_q6_k(&bytes, &x, rows, cols).unwrap();
        for (a, b) in cpu_out.iter().zip(&gpu_out) {
            assert!((a - b).abs() < 1e-1, "diff {}", (a - b).abs());
        }
    }

    #[test]
    fn rmsnorm_matches_cpu() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA test: no device");
            return;
        };
        let x: Vec<f32> = (0..64).map(|i| (i as f32) * 0.1 - 2.0).collect();
        let w: Vec<f32> = (0..64).map(|i| 1.0 + (i as f32) * 0.01).collect();
        // CPU reference
        let eps = 1e-5f32;
        let mut sq = 0.0f32;
        for v in &x {
            sq += v * v;
        }
        let rms = (sq / x.len() as f32 + eps).sqrt();
        let expected: Vec<f32> = x.iter().zip(&w).map(|(a, b)| a / rms * b).collect();
        let got = handle.rmsnorm(&x, &w, eps).unwrap();
        for (a, b) in expected.iter().zip(&got) {
            assert!((a - b).abs() < 1e-4, "diff {}", (a - b).abs());
        }
    }

    #[test]
    fn rope_matches_cpu() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA test: no device");
            return;
        };
        let heads = 2;
        let head_dim = 4;
        let rotary_dim = 4;
        let mut data: Vec<f32> = (0..heads * head_dim).map(|i| (i as f32) * 0.1).collect();
        let original = data.clone();
        let theta = 10000.0f32;
        let position = 3usize;
        // CPU reference
        let mut expected = original.clone();
        for h in 0..heads {
            for i in 0..(rotary_dim / 2) {
                let base = h * head_dim + 2 * i;
                let freq = 1.0 / theta.powf((2.0 * i as f32) / rotary_dim as f32);
                let angle = position as f32 * freq;
                let (s, c) = angle.sin_cos();
                let x0 = expected[base];
                let x1 = expected[base + 1];
                expected[base] = x0 * c - x1 * s;
                expected[base + 1] = x0 * s + x1 * c;
            }
        }
        handle
            .rope(&mut data, heads, head_dim, rotary_dim, position, theta)
            .unwrap();
        for (a, b) in expected.iter().zip(&data) {
            assert!((a - b).abs() < 1e-4, "diff {}", (a - b).abs());
        }
    }

    #[test]
    fn silu_matches_cpu() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA test: no device");
            return;
        };
        let mut x: Vec<f32> = (0..64).map(|i| (i as f32) * 0.1 - 2.0).collect();
        let expected: Vec<f32> = x.iter().map(|v| v / (1.0 + (-v).exp())).collect();
        handle.silu(&mut x).unwrap();
        for (a, b) in expected.iter().zip(&x) {
            assert!((a - b).abs() < 1e-4, "diff {}", (a - b).abs());
        }
    }

    #[test]
    fn attention_matches_cpu() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA test: no device");
            return;
        };
        let num_heads = 2;
        let num_kv_heads = 1;
        let head_dim = 4;
        let seq_len = 3;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let q: Vec<f32> = (0..num_heads * head_dim).map(|i| i as f32 * 0.1).collect();
        let keys: Vec<f32> = (0..seq_len * num_kv_heads * head_dim)
            .map(|i| i as f32 * 0.05)
            .collect();
        let values: Vec<f32> = (0..seq_len * num_kv_heads * head_dim)
            .map(|i| i as f32 * 0.07)
            .collect();
        // CPU reference
        let mut expected = vec![0.0f32; num_heads * head_dim];
        for h in 0..num_heads {
            let kv_head = h / (num_heads / num_kv_heads);
            let mut scores = vec![0.0f32; seq_len];
            let mut maxs = f32::NEG_INFINITY;
            for t in 0..seq_len {
                let mut s = 0.0f32;
                for d in 0..head_dim {
                    s += q[h * head_dim + d]
                        * keys[t * num_kv_heads * head_dim + kv_head * head_dim + d];
                }
                s *= scale;
                scores[t] = s;
                if s > maxs {
                    maxs = s;
                }
            }
            let mut sum = 0.0f32;
            for score in scores.iter_mut() {
                *score = (*score - maxs).exp();
                sum += *score;
            }
            for score in scores.iter_mut() {
                *score /= sum;
            }
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for t in 0..seq_len {
                    acc += scores[t] * values[t * num_kv_heads * head_dim + kv_head * head_dim + d];
                }
                expected[h * head_dim + d] = acc;
            }
        }
        let got = handle
            .attention(
                &q,
                &keys,
                &values,
                num_heads,
                num_kv_heads,
                head_dim,
                seq_len,
                scale,
            )
            .unwrap();
        for (a, b) in expected.iter().zip(&got) {
            assert!((a - b).abs() < 1e-4, "diff {}", (a - b).abs());
        }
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
