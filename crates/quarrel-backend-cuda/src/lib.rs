//! CUDA backend for `quarrel-rs` (roadmap P6-01 / P6-02).
//!
//! Provides device discovery, NVRTC PTX module caching, VRAM budget tracking,
//! dynamic `-ngl` layer offload planning, and device-resident inference kernels
//! (F32/F16/Q4_K/Q8_0/Q4_0/Q6_K matvec, RMSNorm, per-head RMSNorm, NeoX and
//! interleaved RoPE, SiLU, SwiGLU, GeGLU-tanh, vector add, KV cache write, and
//! sliding-window multi-head attention without device `malloc`).

#![deny(missing_docs)]

use cudarc::driver::{CudaContext, DriverError, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::compile_ptx;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use thiserror::Error;

pub use cudarc::driver::CudaSlice;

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
    /// A kernel received invalid dimensions, alignment or buffer lengths.
    #[error("invalid CUDA kernel input: {0}")]
    InvalidInput(String),
    /// A device allocation would exceed the configured VRAM ceiling.
    #[error(
        "VRAM budget exceeded: requested {requested} bytes with {allocated} already allocated (budget {budget} bytes)"
    )]
    VramBudgetExceeded {
        /// Requested allocation size in bytes.
        requested: u64,
        /// Bytes currently accounted as allocated on this handle.
        allocated: u64,
        /// Configured VRAM budget in bytes.
        budget: u64,
    },
}

impl From<DriverError> for CudaError {
    fn from(err: DriverError) -> Self {
        CudaError::Driver(err.to_string())
    }
}

/// Dynamic `-ngl` layer split between GPU and CPU execution (P6-01).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerOffloadPlan {
    total_layers: usize,
    gpu_layers: usize,
}

impl LayerOffloadPlan {
    /// Plan how many of `total_layers` execute on the GPU (clamped to `total_layers`).
    #[must_use]
    pub const fn new(total_layers: usize, requested_gpu_layers: usize) -> Self {
        let gpu_layers = if requested_gpu_layers > total_layers {
            total_layers
        } else {
            requested_gpu_layers
        };
        Self {
            total_layers,
            gpu_layers,
        }
    }

    /// Total transformer blocks in the model.
    #[must_use]
    pub const fn total_layers(self) -> usize {
        self.total_layers
    }

    /// Number of leading layers assigned to the GPU (`0..gpu_layers`).
    #[must_use]
    pub const fn gpu_layers(self) -> usize {
        self.gpu_layers
    }

    /// Number of trailing layers assigned to the CPU (`gpu_layers..total_layers`).
    #[must_use]
    pub const fn cpu_layers(self) -> usize {
        self.total_layers - self.gpu_layers
    }

    /// Whether `layer` runs on the GPU.
    #[must_use]
    pub const fn is_gpu_layer(self, layer: usize) -> bool {
        layer < self.gpu_layers
    }

    /// Number of host↔device activation boundary transfers required per token.
    ///
    /// Full CPU (`gpu_layers == 0`) requires 0 transfers; full GPU requires 1
    /// host-to-device embedding upload and 1 device-to-host logits download; a
    /// split plan transfers once from host to device at entry and once from
    /// device to host at the GPU→CPU boundary.
    #[must_use]
    pub const fn boundary_transfers_per_token(self) -> usize {
        if self.gpu_layers == 0 { 0 } else { 2 }
    }
}

/// Shared CUDA device helper for IEEE-754 binary16 → binary32 conversion.
const F16_TO_F32_DEVICE_FN: &str = r#"
__device__ float f16_to_f32(unsigned short h) {
    unsigned int sign = (h & 0x8000) << 16;
    int exp = (h >> 10) & 0x1f;
    unsigned int mant = h & 0x3ff;
    unsigned int f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x400) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3ff;
            f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7f800000 | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float r;
    memcpy(&r, &f, sizeof(r));
    return r;
}
"#;

/// A handle to a single CUDA device.
///
/// Cloning a handle shares the underlying context, PTX module cache, and VRAM
/// accounting, so a `GpuForwardPass` and an `InferenceSession` can cheaply
/// fork from one another without recompiling kernels.
#[derive(Clone)]
pub struct CudaDeviceHandle {
    ctx: Arc<CudaContext>,
    modules: Arc<Mutex<HashMap<String, Arc<cudarc::driver::CudaModule>>>>,
    compiles: Arc<AtomicU64>,
    vram_allocated: Arc<AtomicU64>,
    vram_budget: Option<u64>,
}

impl CudaDeviceHandle {
    /// Initialise device 0 with no artificial VRAM ceiling.
    pub fn new() -> Result<Self, CudaError> {
        let ctx = CudaContext::new(0).map_err(CudaError::from)?;
        Ok(Self {
            ctx,
            modules: Arc::new(Mutex::new(HashMap::new())),
            compiles: Arc::new(AtomicU64::new(0)),
            vram_allocated: Arc::new(AtomicU64::new(0)),
            vram_budget: None,
        })
    }

    /// Initialise device 0 with an explicit VRAM allocation budget in bytes.
    ///
    /// Persistent uploads and allocations made through this handle fail with
    /// [`CudaError::VramBudgetExceeded`] once the tracked total would exceed
    /// `budget_bytes`.
    pub fn with_vram_budget(budget_bytes: u64) -> Result<Self, CudaError> {
        let mut handle = Self::new()?;
        handle.vram_budget = Some(budget_bytes);
        Ok(handle)
    }

    /// Return a cloned handle sharing the same context and module cache with a
    /// different VRAM budget ceiling.
    #[must_use]
    pub fn with_budget(&self, budget_bytes: Option<u64>) -> Self {
        Self {
            ctx: self.ctx.clone(),
            modules: self.modules.clone(),
            compiles: self.compiles.clone(),
            vram_allocated: self.vram_allocated.clone(),
            vram_budget: budget_bytes,
        }
    }

    /// Number of NVRTC compilations this handle's module cache has performed.
    ///
    /// Every kernel is compiled at most once per handle; this counter exists so
    /// tests can assert that repeated calls do not recompile.
    #[must_use]
    pub fn compile_count(&self) -> u64 {
        self.compiles.load(Ordering::Relaxed)
    }

    /// Tracked persistent device bytes allocated through upload/alloc helpers.
    #[must_use]
    pub fn vram_allocated_bytes(&self) -> u64 {
        self.vram_allocated.load(Ordering::Relaxed)
    }

    /// Configured VRAM ceiling in bytes, if any.
    #[must_use]
    pub const fn vram_budget_bytes(&self) -> Option<u64> {
        self.vram_budget
    }

    /// Subtract `bytes` from tracked VRAM accounting when callers drop buffers.
    pub fn release_vram_bytes(&self, bytes: u64) {
        let _ = self
            .vram_allocated
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                Some(cur.saturating_sub(bytes))
            });
    }

    fn reserve_vram(&self, requested: u64) -> Result<(), CudaError> {
        if let Some(budget) = self.vram_budget {
            loop {
                let current = self.vram_allocated.load(Ordering::Relaxed);
                let next = current.saturating_add(requested);
                if next > budget {
                    return Err(CudaError::VramBudgetExceeded {
                        requested,
                        allocated: current,
                        budget,
                    });
                }
                if self
                    .vram_allocated
                    .compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed)
                    .is_ok()
                {
                    return Ok(());
                }
            }
        }
        self.vram_allocated.fetch_add(requested, Ordering::Relaxed);
        Ok(())
    }

    /// Number of devices reported by the driver (best effort).
    #[must_use]
    pub fn device_count() -> usize {
        CudaContext::new(0).map(|_| 1usize).unwrap_or(0)
    }

    /// Upload a host `f32` slice to device memory.
    pub fn upload_f32(&self, data: &[f32]) -> Result<CudaSlice<f32>, CudaError> {
        if data.is_empty() {
            return Err(CudaError::InvalidInput(
                "cannot upload an empty f32 slice".to_owned(),
            ));
        }
        let bytes = std::mem::size_of_val(data) as u64;
        self.reserve_vram(bytes)?;
        match self.ctx.default_stream().clone_htod(data) {
            Ok(slice) => Ok(slice),
            Err(err) => {
                self.release_vram_bytes(bytes);
                Err(CudaError::from(err))
            }
        }
    }

    /// Upload a host byte slice (such as quantized weight blocks) to device memory.
    pub fn upload_u8(&self, data: &[u8]) -> Result<CudaSlice<u8>, CudaError> {
        if data.is_empty() {
            return Err(CudaError::InvalidInput(
                "cannot upload an empty u8 slice".to_owned(),
            ));
        }
        let bytes = data.len() as u64;
        self.reserve_vram(bytes)?;
        match self.ctx.default_stream().clone_htod(data) {
            Ok(slice) => Ok(slice),
            Err(err) => {
                self.release_vram_bytes(bytes);
                Err(CudaError::from(err))
            }
        }
    }

    /// Upload raw IEEE-754 binary16 weights (as little-endian `u16` bit patterns)
    /// to device memory.
    pub fn upload_f16(&self, data: &[u16]) -> Result<CudaSlice<u16>, CudaError> {
        if data.is_empty() {
            return Err(CudaError::InvalidInput(
                "cannot upload an empty f16 slice".to_owned(),
            ));
        }
        let bytes = std::mem::size_of_val(data) as u64;
        self.reserve_vram(bytes)?;
        match self.ctx.default_stream().clone_htod(data) {
            Ok(slice) => Ok(slice),
            Err(err) => {
                self.release_vram_bytes(bytes);
                Err(CudaError::from(err))
            }
        }
    }

    /// Allocate zeroed `f32` device memory.
    pub fn alloc_f32(&self, n: usize) -> Result<CudaSlice<f32>, CudaError> {
        if n == 0 {
            return Err(CudaError::InvalidInput(
                "cannot allocate zero f32 elements".to_owned(),
            ));
        }
        let bytes = (n * std::mem::size_of::<f32>()) as u64;
        self.reserve_vram(bytes)?;
        match self.ctx.default_stream().alloc_zeros::<f32>(n) {
            Ok(slice) => Ok(slice),
            Err(err) => {
                self.release_vram_bytes(bytes);
                Err(CudaError::from(err))
            }
        }
    }

    /// Download device memory to a host vector.
    pub fn download_f32(&self, s: &CudaSlice<f32>) -> Result<Vec<f32>, CudaError> {
        self.ctx
            .default_stream()
            .clone_dtoh(s)
            .map_err(CudaError::from)
    }

    /// Borrow the underlying context.
    #[must_use]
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
            return Ok(existing.clone());
        }
        mods.insert(name.to_owned(), m.clone());
        Ok(m)
    }

    /// Device-resident F32 matvec: `out = W @ x`, where `W` is `[rows, cols]` on device.
    pub fn matvec_f32_dev(
        &self,
        w: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<CudaSlice<f32>, CudaError> {
        let total = checked_matvec_elems(rows, cols)?;
        if w.len() != total || x.len() != cols {
            return Err(CudaError::InvalidInput(format!(
                "matvec_f32 shape mismatch: w={}, x={}, expected w={}, x={}",
                w.len(),
                x.len(),
                total,
                cols
            )));
        }
        let ptx = r#"
extern "C" __global__ void mv_f32(const float* w, const float* x, float* out, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    float acc = 0.0f;
    long long base = (long long)i * (long long)cols;
    for (int j = 0; j < cols; j++) acc += w[base + j] * x[j];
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

    /// Device-resident FP16 weights × FP32 activations matvec (`out` is FP32).
    ///
    /// Matches the CUDA element-size audit contract (`weights = F16`,
    /// `activations = F32`).
    pub fn matvec_f16_dev(
        &self,
        w: &CudaSlice<u16>,
        x: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<CudaSlice<f32>, CudaError> {
        let total = checked_matvec_elems(rows, cols)?;
        if w.len() != total || x.len() != cols {
            return Err(CudaError::InvalidInput(format!(
                "matvec_f16 shape mismatch: w={}, x={}, expected w={}, x={}",
                w.len(),
                x.len(),
                total,
                cols
            )));
        }
        let ptx = format!(
            "{F16_TO_F32_DEVICE_FN}\n{}",
            r#"
extern "C" __global__ void mv_f16(const unsigned short* w, const float* x, float* out, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    float acc = 0.0f;
    long long base = (long long)i * (long long)cols;
    for (int j = 0; j < cols; j++) acc += f16_to_f32(w[base + j]) * x[j];
    out[i] = acc;
}
"#
        );
        let module = self.load_ptx_cached("mv_f16", &ptx)?;
        let f = module
            .load_function("mv_f16")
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

    /// Device-resident Q4_K matvec supporting both row-aligned (`cols % 256 == 0`)
    /// and row-straddling K-quant layouts (such as Gemma 3's 640-wide rows and
    /// SmolLM2's 960-wide rows).
    pub fn matvec_q4_k_dev(
        &self,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<CudaSlice<f32>, CudaError> {
        validate_quant_shape("matvec_q4_k", w.len(), x.len(), rows, cols, 256, 144)?;
        let ptx = format!(
            "{F16_TO_F32_DEVICE_FN}\n{}",
            r#"
extern "C" __global__ void matvec_q4k(const unsigned char* w, const float* x, float* out, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    long long row_start = (long long)i * (long long)cols;
    long long row_end = row_start + (long long)cols;
    long long b_start = row_start / 256;
    long long b_end = (row_end - 1) / 256;
    float acc = 0.0f;
    for (long long b = b_start; b <= b_end; b++) {
        const unsigned char* block = w + b * 144;
        float d = f16_to_f32(*(const unsigned short*)block);
        float dmin = f16_to_f32(*(const unsigned short*)(block + 2));
        const unsigned char* packed = block + 4;
        const unsigned char* qs = block + 16;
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
        long long block_base = b * 256;
        int n_begin = (row_start > block_base) ? (int)(row_start - block_base) : 0;
        int n_end = (row_end < block_base + 256) ? (int)(row_end - block_base) : 256;
        for (int n = n_begin; n < n_end; n++) {
            unsigned char byte = qs[32 * (n / 64) + (n % 32)];
            int q = (n % 64 < 32) ? (byte & 0x0f) : (byte >> 4);
            int gi = n / 32;
            float wval = dl[gi] * (float)q - ml[gi];
            acc += wval * x[(int)(block_base + n - row_start)];
        }
    }
    out[i] = acc;
}
"#
        );
        let module = self.load_ptx_cached("matvec_q4k", &ptx)?;
        let f = module
            .load_function("matvec_q4k")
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

    /// Device-resident Q8_0 matvec supporting both row-aligned and row-straddling layouts.
    pub fn matvec_q8_0_dev(
        &self,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<CudaSlice<f32>, CudaError> {
        validate_quant_shape("matvec_q8_0", w.len(), x.len(), rows, cols, 32, 34)?;
        let ptx = format!(
            "{F16_TO_F32_DEVICE_FN}\n{}",
            r#"
extern "C" __global__ void matvec_q8_0(const unsigned char* w, const float* x, float* out, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    long long row_start = (long long)i * (long long)cols;
    long long row_end = row_start + (long long)cols;
    long long b_start = row_start / 32;
    long long b_end = (row_end - 1) / 32;
    float acc = 0.0f;
    for (long long b = b_start; b <= b_end; b++) {
        const unsigned char* block = w + b * 34;
        float d = f16_to_f32(*(const unsigned short*)block);
        const signed char* qs = (const signed char*)(block + 2);
        long long block_base = b * 32;
        int n_begin = (row_start > block_base) ? (int)(row_start - block_base) : 0;
        int n_end = (row_end < block_base + 32) ? (int)(row_end - block_base) : 32;
        for (int j = n_begin; j < n_end; j++) {
            acc += d * (float)qs[j] * x[(int)(block_base + j - row_start)];
        }
    }
    out[i] = acc;
}
"#
        );
        let module = self.load_ptx_cached("matvec_q8_0", &ptx)?;
        let f = module
            .load_function("matvec_q8_0")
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

    /// Device-resident Q4_0 matvec supporting both row-aligned and row-straddling layouts.
    pub fn matvec_q4_0_dev(
        &self,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<CudaSlice<f32>, CudaError> {
        validate_quant_shape("matvec_q4_0", w.len(), x.len(), rows, cols, 32, 18)?;
        let ptx = format!(
            "{F16_TO_F32_DEVICE_FN}\n{}",
            r#"
extern "C" __global__ void matvec_q4_0(const unsigned char* w, const float* x, float* out, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    long long row_start = (long long)i * (long long)cols;
    long long row_end = row_start + (long long)cols;
    long long b_start = row_start / 32;
    long long b_end = (row_end - 1) / 32;
    float acc = 0.0f;
    for (long long b = b_start; b <= b_end; b++) {
        const unsigned char* block = w + b * 18;
        float d = f16_to_f32(*(const unsigned short*)block);
        const unsigned char* qs = block + 2;
        long long block_base = b * 32;
        int n_begin = (row_start > block_base) ? (int)(row_start - block_base) : 0;
        int n_end = (row_end < block_base + 32) ? (int)(row_end - block_base) : 32;
        for (int j = n_begin; j < n_end; j++) {
            int q = (j % 2 == 0) ? (qs[j / 2] & 0x0f) : (qs[j / 2] >> 4);
            float wval = d * (float)(q - 8);
            acc += wval * x[(int)(block_base + j - row_start)];
        }
    }
    out[i] = acc;
}
"#
        );
        let module = self.load_ptx_cached("matvec_q4_0", &ptx)?;
        let f = module
            .load_function("matvec_q4_0")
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

    /// Device-resident Q6_K matvec supporting both row-aligned and row-straddling layouts.
    pub fn matvec_q6_k_dev(
        &self,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<CudaSlice<f32>, CudaError> {
        validate_quant_shape("matvec_q6_k", w.len(), x.len(), rows, cols, 256, 210)?;
        let ptx = format!(
            "{F16_TO_F32_DEVICE_FN}\n{}",
            r#"
extern "C" __global__ void matvec_q6k(const unsigned char* w, const float* x, float* out, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    long long row_start = (long long)i * (long long)cols;
    long long row_end = row_start + (long long)cols;
    long long b_start = row_start / 256;
    long long b_end = (row_end - 1) / 256;
    float acc = 0.0f;
    for (long long b = b_start; b <= b_end; b++) {
        const unsigned char* block = w + b * 210;
        const unsigned char* ql = block;
        const unsigned char* qh = block + 128;
        const signed char* sc = (const signed char*)(block + 192);
        float d = f16_to_f32(*(const unsigned short*)(block + 208));
        long long block_base = b * 256;
        int n_begin = (row_start > block_base) ? (int)(row_start - block_base) : 0;
        int n_end = (row_end < block_base + 256) ? (int)(row_end - block_base) : 256;
        for (int n = n_begin; n < n_end; n++) {
            int half = n / 128;
            int lane = (n % 128) / 32;
            int l = n % 32;
            int low, high_shift, scale_delta;
            if (lane == 0) { low = ql[64 * half + l] & 0x0f; high_shift = 0; scale_delta = 0; }
            else if (lane == 1) { low = ql[64 * half + 32 + l] & 0x0f; high_shift = 2; scale_delta = 2; }
            else if (lane == 2) { low = ql[64 * half + l] >> 4; high_shift = 4; scale_delta = 4; }
            else { low = ql[64 * half + 32 + l] >> 4; high_shift = 6; scale_delta = 6; }
            int qh_idx = 32 * half + l;
            int high = (qh[qh_idx] >> high_shift) & 0x03;
            int q = (low | (high << 4)) - 32;
            int scale_idx = 8 * half + l / 16 + scale_delta;
            float scale = (float)((signed char)sc[scale_idx]);
            float wval = d * scale * (float)q;
            acc += wval * x[(int)(block_base + n - row_start)];
        }
    }
    out[i] = acc;
}
"#
        );
        let module = self.load_ptx_cached("matvec_q6k", &ptx)?;
        let f = module
            .load_function("matvec_q6k")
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

    /// Device-resident RMSNorm: returns `x / sqrt(mean(x^2) + eps) * w`.
    pub fn rmsnorm_dev(
        &self,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        eps: f32,
        n: usize,
    ) -> Result<CudaSlice<f32>, CudaError> {
        if n == 0 || x.len() != n || w.len() != n {
            return Err(CudaError::InvalidInput(format!(
                "rmsnorm_dev shape mismatch: x={}, w={}, n={n}",
                x.len(),
                w.len()
            )));
        }
        let ptx = r#"
extern "C" __global__ void rmsnorm_d(const float* xin, const float* w, float* xout, int n, float eps) {
    __shared__ float ssum;
    if (threadIdx.x == 0) ssum = 0.0f;
    __syncthreads();
    float local = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) local += xin[i] * xin[i];
    atomicAdd(&ssum, local);
    __syncthreads();
    float scale = rsqrtf(ssum / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) xout[i] = (xin[i] * scale) * w[i];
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

    /// Device-resident per-head RMSNorm in place (`data` has shape `[heads, head_dim]`,
    /// `w` has length `head_dim`).
    pub fn head_rmsnorm_dev(
        &self,
        data: &mut CudaSlice<f32>,
        w: &CudaSlice<f32>,
        heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<(), CudaError> {
        let total = checked_matvec_elems(heads, head_dim)?;
        if data.len() != total || w.len() != head_dim {
            return Err(CudaError::InvalidInput(format!(
                "head_rmsnorm_dev shape mismatch: data={}, w={}, heads={heads}, head_dim={head_dim}",
                data.len(),
                w.len()
            )));
        }
        let ptx = r#"
extern "C" __global__ void head_rmsnorm_d(float* data, const float* w, int heads, int head_dim, float eps) {
    int h = blockIdx.x;
    if (h >= heads) return;
    __shared__ float ssum;
    if (threadIdx.x == 0) ssum = 0.0f;
    __syncthreads();
    float* row = data + h * head_dim;
    float local = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) local += row[i] * row[i];
    atomicAdd(&ssum, local);
    __syncthreads();
    float scale = rsqrtf(ssum / (float)head_dim + eps);
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) row[i] = (row[i] * scale) * w[i];
}
"#;
        let module = self.load_ptx_cached("head_rmsnorm_d", ptx)?;
        let f = module
            .load_function("head_rmsnorm_d")
            .map_err(|e| CudaError::Driver(e.to_string()))?;
        let stream = self.ctx.default_stream();
        let cfg = LaunchConfig {
            grid_dim: (heads as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&f);
        launch.arg(data);
        launch.arg(w);
        let hi = heads as i32;
        let hdi = head_dim as i32;
        launch.arg(&hi);
        launch.arg(&hdi);
        launch.arg(&eps);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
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
        let total = checked_matvec_elems(heads, head_dim)?;
        if data.len() != total {
            return Err(CudaError::InvalidInput(format!(
                "rope_dev data length {} != heads*head_dim {}",
                data.len(),
                total
            )));
        }
        if rotary_dim == 0 || rotary_dim > head_dim || !rotary_dim.is_multiple_of(2) {
            return Err(CudaError::InvalidInput(format!(
                "rope_dev invalid rotary_dim {rotary_dim} for head_dim {head_dim}"
            )));
        }
        if !theta.is_finite() || theta <= 0.0 {
            return Err(CudaError::InvalidInput(format!(
                "rope_dev theta must be finite and positive, got {theta}"
            )));
        }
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
    double freq = pow((double)theta, -(2.0 * (double)i) / (double)rotary_dim);
    double angle = (double)position * freq;
    float c = (float)cos(angle);
    float s = (float)sin(angle);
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
    int half = rotary_dim / 2;
    int total = heads * half;
    if (idx >= total) return;
    int h = idx / half;
    int i = idx % half;
    int base = h * head_dim + 2 * i;
    double freq = pow((double)theta, -(2.0 * (double)i) / (double)rotary_dim);
    double angle = (double)position * freq;
    float c = (float)cos(angle);
    float s = (float)sin(angle);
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

    /// Device-resident SiLU in place: `x[i] = x[i] / (1 + exp(-x[i]))`.
    pub fn silu_dev(&self, x: &mut CudaSlice<f32>) -> Result<(), CudaError> {
        let n = x.len();
        if n == 0 {
            return Err(CudaError::InvalidInput(
                "silu_dev requires non-empty input".to_owned(),
            ));
        }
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

    /// Device-resident SwiGLU activation: `out[i] = silu(gate[i]) * up[i]`.
    pub fn swiglu_dev(
        &self,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        n: usize,
    ) -> Result<CudaSlice<f32>, CudaError> {
        if n == 0 || gate.len() != n || up.len() != n {
            return Err(CudaError::InvalidInput(format!(
                "swiglu_dev length mismatch: gate={}, up={}, n={n}",
                gate.len(),
                up.len()
            )));
        }
        let ptx = r#"
extern "C" __global__ void swiglu_d(const float* gate, const float* up, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}
"#;
        let module = self.load_ptx_cached("swiglu_d", ptx)?;
        let f = module
            .load_function("swiglu_d")
            .map_err(|e| CudaError::Driver(e.to_string()))?;
        let stream = self.ctx.default_stream();
        let mut d_out = stream.alloc_zeros::<f32>(n).map_err(CudaError::from)?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut launch = stream.launch_builder(&f);
        launch.arg(gate);
        launch.arg(up);
        launch.arg(&mut d_out);
        let ni = n as i32;
        launch.arg(&ni);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(d_out)
    }

    /// Device-resident GeGLU-tanh activation for Gemma 3:
    /// `out[i] = gelu_tanh(gate[i]) * up[i]`.
    pub fn geglu_tanh_dev(
        &self,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        n: usize,
    ) -> Result<CudaSlice<f32>, CudaError> {
        if n == 0 || gate.len() != n || up.len() != n {
            return Err(CudaError::InvalidInput(format!(
                "geglu_tanh_dev length mismatch: gate={}, up={}, n={n}",
                gate.len(),
                up.len()
            )));
        }
        let ptx = r#"
extern "C" __global__ void geglu_tanh_d(const float* gate, const float* up, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        double inner = 0.7978845608028654 * (double)(g + 0.044715f * g * g * g);
        float gelu = 0.5f * g * (1.0f + (float)tanh(inner));
        out[i] = gelu * up[i];
    }
}
"#;
        let module = self.load_ptx_cached("geglu_tanh_d", ptx)?;
        let f = module
            .load_function("geglu_tanh_d")
            .map_err(|e| CudaError::Driver(e.to_string()))?;
        let stream = self.ctx.default_stream();
        let mut d_out = stream.alloc_zeros::<f32>(n).map_err(CudaError::from)?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut launch = stream.launch_builder(&f);
        launch.arg(gate);
        launch.arg(up);
        launch.arg(&mut d_out);
        let ni = n as i32;
        launch.arg(&ni);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(d_out)
    }

    /// Device-resident vector add: `out[i] = a[i] + b[i]`.
    pub fn vector_add_dev(
        &self,
        a: &CudaSlice<f32>,
        b: &CudaSlice<f32>,
        n: usize,
    ) -> Result<CudaSlice<f32>, CudaError> {
        if n == 0 || a.len() != n || b.len() != n {
            return Err(CudaError::InvalidInput(format!(
                "vector_add_dev length mismatch: a={}, b={}, n={n}",
                a.len(),
                b.len()
            )));
        }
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
        let mut d_out = stream.alloc_zeros::<f32>(n).map_err(CudaError::from)?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut launch = stream.launch_builder(&f);
        launch.arg(a);
        launch.arg(b);
        launch.arg(&mut d_out);
        let ni = n as i32;
        launch.arg(&ni);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(d_out)
    }

    /// Device-resident in-place residual add: `dst[i] += rhs[i]`.
    pub fn add_assign_dev(
        &self,
        dst: &mut CudaSlice<f32>,
        rhs: &CudaSlice<f32>,
        n: usize,
    ) -> Result<(), CudaError> {
        if n == 0 || dst.len() != n || rhs.len() != n {
            return Err(CudaError::InvalidInput(format!(
                "add_assign_dev length mismatch: dst={}, rhs={}, n={n}",
                dst.len(),
                rhs.len()
            )));
        }
        let module = self.load_ptx_cached(
            "add_assign_d",
            r#"
extern "C" __global__ void add_assign_d(float* dst, const float* rhs, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += rhs[i];
}
"#,
        )?;
        let f = module
            .load_function("add_assign_d")
            .map_err(|err| CudaError::Driver(err.to_string()))?;
        let stream = self.ctx.default_stream();
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut launch = stream.launch_builder(&f);
        launch.arg(dst);
        launch.arg(rhs);
        let ni = n as i32;
        launch.arg(&ni);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Device-resident scalar multiply in place: `x[i] *= scale`.
    pub fn scale_in_place_dev(&self, x: &mut CudaSlice<f32>, scale: f32) -> Result<(), CudaError> {
        let n = x.len();
        if n == 0 {
            return Err(CudaError::InvalidInput(
                "scale_in_place_dev requires non-empty input".to_owned(),
            ));
        }
        let module = self.load_ptx_cached(
            "scale_d",
            r#"
extern "C" __global__ void scale_d(float* x, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= scale;
}
"#,
        )?;
        let f = module
            .load_function("scale_d")
            .map_err(|err| CudaError::Driver(err.to_string()))?;
        let stream = self.ctx.default_stream();
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut launch = stream.launch_builder(&f);
        launch.arg(x);
        launch.arg(&scale);
        let ni = n as i32;
        launch.arg(&ni);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Write one token's key/value vector (`src`, length `dim`) into a device KV
    /// cache buffer at slot `position` (`cache[position*dim .. (position+1)*dim]`).
    pub fn kv_write_dev(
        &self,
        cache: &mut CudaSlice<f32>,
        src: &CudaSlice<f32>,
        position: usize,
        dim: usize,
    ) -> Result<(), CudaError> {
        if dim == 0 || src.len() != dim {
            return Err(CudaError::InvalidInput(format!(
                "kv_write_dev src length {} != dim {dim}",
                src.len()
            )));
        }
        let offset = position
            .checked_mul(dim)
            .and_then(|o| o.checked_add(dim))
            .ok_or_else(|| CudaError::InvalidInput("kv_write_dev offset overflow".to_owned()))?;
        if offset > cache.len() {
            return Err(CudaError::InvalidInput(format!(
                "kv_write_dev slot {position} (end {offset}) exceeds cache capacity {}",
                cache.len()
            )));
        }
        let module = self.load_ptx_cached(
            "kv_write_d",
            r#"
extern "C" __global__ void kv_write_d(float* cache, const float* src, long long offset, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) cache[offset + i] = src[i];
}
"#,
        )?;
        let f = module
            .load_function("kv_write_d")
            .map_err(|err| CudaError::Driver(err.to_string()))?;
        let stream = self.ctx.default_stream();
        let cfg = LaunchConfig::for_num_elems(dim as u32);
        let mut launch = stream.launch_builder(&f);
        launch.arg(cache);
        launch.arg(src);
        let byte_off = (position * dim) as i64;
        let di = dim as i32;
        launch.arg(&byte_off);
        launch.arg(&di);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Device-resident sliding-window multi-head attention over `[start_pos, seq_len)`.
    ///
    /// Uses a 2-pass numerically stable softmax in registers with zero device
    /// `malloc`, avoiding CUDA heap exhaustion on long contexts.
    // Mirrors the multi-head attention kernel's explicit geometry parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_window_dev(
        &self,
        q: &CudaSlice<f32>,
        keys: &CudaSlice<f32>,
        values: &CudaSlice<f32>,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        seq_len: usize,
        scale: f32,
    ) -> Result<CudaSlice<f32>, CudaError> {
        if num_heads == 0
            || num_kv_heads == 0
            || head_dim == 0
            || !num_heads.is_multiple_of(num_kv_heads)
            || seq_len == 0
            || start_pos >= seq_len
        {
            return Err(CudaError::InvalidInput(format!(
                "attention_window_dev invalid geometry: heads={num_heads}, kv_heads={num_kv_heads}, head_dim={head_dim}, window={start_pos}..{seq_len}"
            )));
        }
        let out_size = checked_matvec_elems(num_heads, head_dim)?;
        let kv_step = checked_matvec_elems(num_kv_heads, head_dim)?;
        let kv_needed = seq_len.checked_mul(kv_step).ok_or_else(|| {
            CudaError::InvalidInput("attention_window_dev kv size overflow".to_owned())
        })?;
        if q.len() != out_size || keys.len() < kv_needed || values.len() < kv_needed {
            return Err(CudaError::InvalidInput(format!(
                "attention_window_dev buffer mismatch: q={} (need {out_size}), k={} (need >={kv_needed}), v={} (need >={kv_needed})",
                q.len(),
                keys.len(),
                values.len()
            )));
        }
        let ptx = r#"
extern "C" __global__ void attn_window_d(
    const float* q, const float* K, const float* V, float* out,
    int num_heads, int num_kv_heads, int head_dim, int start_pos, int seq_len, float scale) {
    int h = blockIdx.x;
    if (h >= num_heads) return;
    if (threadIdx.x != 0) return;
    int kv_head = h / (num_heads / num_kv_heads);
    int hd = head_dim;
    long long kv_stride = (long long)num_kv_heads * (long long)hd;
    // Pass 1: find maximum logit over [start_pos, seq_len) with O(1) state.
    float maxs = -3.402823466e+38f;
    for (int t = start_pos; t < seq_len; t++) {
        float s = 0.0f;
        long long kbase = (long long)t * kv_stride + (long long)kv_head * (long long)hd;
        for (int d = 0; d < hd; d++) {
            s += q[h * hd + d] * K[kbase + d];
        }
        s *= scale;
        if (s > maxs) maxs = s;
    }
    // Pass 2: online accumulation of exp(s - maxs) and weighted V without malloc.
    for (int d = 0; d < hd; d++) out[h * hd + d] = 0.0f;
    float sum = 0.0f;
    for (int t = start_pos; t < seq_len; t++) {
        float s = 0.0f;
        long long base = (long long)t * kv_stride + (long long)kv_head * (long long)hd;
        for (int d = 0; d < hd; d++) {
            s += q[h * hd + d] * K[base + d];
        }
        float w = expf(s * scale - maxs);
        sum += w;
        for (int d = 0; d < hd; d++) {
            out[h * hd + d] += w * V[base + d];
        }
    }
    float inv_sum = 1.0f / sum;
    for (int d = 0; d < hd; d++) {
        out[h * hd + d] *= inv_sum;
    }
}
"#;
        let module = self.load_ptx_cached("attn_window_d", ptx)?;
        let f = module
            .load_function("attn_window_d")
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
        let sp = start_pos as i32;
        let sl = seq_len as i32;
        launch.arg(&nh);
        launch.arg(&nkh);
        launch.arg(&hd);
        launch.arg(&sp);
        launch.arg(&sl);
        launch.arg(&scale);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(d_out)
    }

    /// Device-resident full-context multi-head attention. Returns attended `[num_heads * head_dim]`.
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
        self.attention_window_dev(
            q,
            keys,
            values,
            num_heads,
            num_kv_heads,
            head_dim,
            0,
            seq_len,
            scale,
        )
    }

    /// Run a vector-add kernel: `out[i] = a[i] + b[i]`.
    pub fn vector_add(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>, CudaError> {
        if a.is_empty() || a.len() != b.len() {
            return Err(CudaError::InvalidInput("length mismatch".to_owned()));
        }
        let stream = self.ctx.default_stream();
        let d_a = stream.clone_htod(a).map_err(CudaError::from)?;
        let d_b = stream.clone_htod(b).map_err(CudaError::from)?;
        let d_out = self.vector_add_dev(&d_a, &d_b, a.len())?;
        self.download_f32(&d_out)
    }

    /// F32 matrix-vector product on the device: `out[i] = sum_j W[i*cols+j]*x[j]`.
    pub fn matvec_f32(
        &self,
        weights: &[f32],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        let total = checked_matvec_elems(rows, cols)?;
        if weights.len() != total || x.len() != cols {
            return Err(CudaError::InvalidInput("shape mismatch".to_owned()));
        }
        let stream = self.ctx.default_stream();
        let d_w = stream.clone_htod(weights).map_err(CudaError::from)?;
        let d_x = stream.clone_htod(x).map_err(CudaError::from)?;
        let d_out = self.matvec_f32_dev(&d_w, &d_x, rows, cols)?;
        self.download_f32(&d_out)
    }

    /// FP16 weights × FP32 activations matrix-vector product on the device.
    pub fn matvec_f16(
        &self,
        weights_f16: &[u16],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        let total = checked_matvec_elems(rows, cols)?;
        if weights_f16.len() != total || x.len() != cols {
            return Err(CudaError::InvalidInput("shape mismatch".to_owned()));
        }
        let stream = self.ctx.default_stream();
        let d_w = stream.clone_htod(weights_f16).map_err(CudaError::from)?;
        let d_x = stream.clone_htod(x).map_err(CudaError::from)?;
        let d_out = self.matvec_f16_dev(&d_w, &d_x, rows, cols)?;
        self.download_f32(&d_out)
    }

    /// Q4_K matrix-vector product on the device.
    pub fn matvec_q4_k(
        &self,
        weights: &[u8],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        validate_quant_shape("matvec_q4_k", weights.len(), x.len(), rows, cols, 256, 144)?;
        let stream = self.ctx.default_stream();
        let d_w = stream.clone_htod(weights).map_err(CudaError::from)?;
        let d_x = stream.clone_htod(x).map_err(CudaError::from)?;
        let d_out = self.matvec_q4_k_dev(&d_w, &d_x, rows, cols)?;
        self.download_f32(&d_out)
    }

    /// Q8_0 matrix-vector product on the device.
    pub fn matvec_q8_0(
        &self,
        weights: &[u8],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        validate_quant_shape("matvec_q8_0", weights.len(), x.len(), rows, cols, 32, 34)?;
        let stream = self.ctx.default_stream();
        let d_w = stream.clone_htod(weights).map_err(CudaError::from)?;
        let d_x = stream.clone_htod(x).map_err(CudaError::from)?;
        let d_out = self.matvec_q8_0_dev(&d_w, &d_x, rows, cols)?;
        self.download_f32(&d_out)
    }

    /// Q4_0 matrix-vector product on the device.
    pub fn matvec_q4_0(
        &self,
        weights: &[u8],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        validate_quant_shape("matvec_q4_0", weights.len(), x.len(), rows, cols, 32, 18)?;
        let stream = self.ctx.default_stream();
        let d_w = stream.clone_htod(weights).map_err(CudaError::from)?;
        let d_x = stream.clone_htod(x).map_err(CudaError::from)?;
        let d_out = self.matvec_q4_0_dev(&d_w, &d_x, rows, cols)?;
        self.download_f32(&d_out)
    }

    /// Q6_K matrix-vector product on the device.
    pub fn matvec_q6_k(
        &self,
        weights: &[u8],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        validate_quant_shape("matvec_q6_k", weights.len(), x.len(), rows, cols, 256, 210)?;
        let stream = self.ctx.default_stream();
        let d_w = stream.clone_htod(weights).map_err(CudaError::from)?;
        let d_x = stream.clone_htod(x).map_err(CudaError::from)?;
        let d_out = self.matvec_q6_k_dev(&d_w, &d_x, rows, cols)?;
        self.download_f32(&d_out)
    }

    /// RMSNorm on the device: `out[i] = x[i] / sqrt(mean(x^2)+eps) * w[i]`.
    pub fn rmsnorm(&self, x: &[f32], w: &[f32], eps: f32) -> Result<Vec<f32>, CudaError> {
        if x.is_empty() || w.len() != x.len() {
            return Err(CudaError::InvalidInput("length mismatch".to_owned()));
        }
        let stream = self.ctx.default_stream();
        let d_x = stream.clone_htod(x).map_err(CudaError::from)?;
        let d_w = stream.clone_htod(w).map_err(CudaError::from)?;
        let d_out = self.rmsnorm_dev(&d_x, &d_w, eps, x.len())?;
        self.download_f32(&d_out)
    }

    /// Apply interleaved RoPE to Q/K in place. `data`: `[heads, head_dim]`.
    pub fn rope(
        &self,
        data: &mut [f32],
        heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        position: usize,
        theta: f32,
    ) -> Result<(), CudaError> {
        let total = checked_matvec_elems(heads, head_dim)?;
        if data.len() != total {
            return Err(CudaError::InvalidInput("rope length mismatch".to_owned()));
        }
        let stream = self.ctx.default_stream();
        let mut d = stream.clone_htod(data).map_err(CudaError::from)?;
        self.rope_dev(&mut d, heads, head_dim, rotary_dim, position, theta, false)?;
        let out = self.download_f32(&d)?;
        data.copy_from_slice(&out);
        Ok(())
    }

    /// SiLU activation in place: `x = x * sigmoid(x)`.
    pub fn silu(&self, x: &mut [f32]) -> Result<(), CudaError> {
        if x.is_empty() {
            return Err(CudaError::InvalidInput("empty input".to_owned()));
        }
        let stream = self.ctx.default_stream();
        let mut d = stream.clone_htod(x).map_err(CudaError::from)?;
        self.silu_dev(&mut d)?;
        let out = self.download_f32(&d)?;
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
        if q.is_empty() || keys.is_empty() || values.is_empty() {
            return Err(CudaError::InvalidInput(
                "attention inputs must be non-empty".to_owned(),
            ));
        }
        let stream = self.ctx.default_stream();
        let d_q = stream.clone_htod(q).map_err(CudaError::from)?;
        let d_k = stream.clone_htod(keys).map_err(CudaError::from)?;
        let d_v = stream.clone_htod(values).map_err(CudaError::from)?;
        let d_out = self.attention_dev(
            &d_q,
            &d_k,
            &d_v,
            num_heads,
            num_kv_heads,
            head_dim,
            seq_len,
            scale,
        )?;
        self.download_f32(&d_out)
    }
}

fn checked_matvec_elems(rows: usize, cols: usize) -> Result<usize, CudaError> {
    if rows == 0 || cols == 0 {
        return Err(CudaError::InvalidInput(format!(
            "matrix dimensions must be non-zero, got [{rows}, {cols}]"
        )));
    }
    rows.checked_mul(cols)
        .ok_or_else(|| CudaError::InvalidInput("matrix dimensions overflow usize".to_owned()))
}

fn validate_quant_shape(
    op: &'static str,
    weight_bytes: usize,
    x_len: usize,
    rows: usize,
    cols: usize,
    block_elems: usize,
    block_bytes: usize,
) -> Result<(), CudaError> {
    let total = checked_matvec_elems(rows, cols)?;
    if x_len != cols {
        return Err(CudaError::InvalidInput(format!(
            "{op} input length {x_len} != cols {cols}"
        )));
    }
    if !total.is_multiple_of(block_elems) {
        return Err(CudaError::InvalidInput(format!(
            "{op} total elements {total} is not a multiple of block size {block_elems}"
        )));
    }
    let expected_bytes = (total / block_elems)
        .checked_mul(block_bytes)
        .ok_or_else(|| CudaError::InvalidInput(format!("{op} byte length overflow")))?;
    if weight_bytes != expected_bytes {
        return Err(CudaError::InvalidInput(format!(
            "{op} weight length {weight_bytes} != expected {expected_bytes} for [{rows}, {cols}]"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_discovery_does_not_panic() {
        let _ = CudaDeviceHandle::device_count();
    }

    #[test]
    fn layer_offload_plan_splits_layers_and_counts_transfers() {
        let full_cpu = LayerOffloadPlan::new(24, 0);
        assert_eq!(full_cpu.total_layers(), 24);
        assert_eq!(full_cpu.gpu_layers(), 0);
        assert_eq!(full_cpu.cpu_layers(), 24);
        assert!(!full_cpu.is_gpu_layer(0));
        assert_eq!(full_cpu.boundary_transfers_per_token(), 0);

        let split = LayerOffloadPlan::new(24, 16);
        assert_eq!(split.gpu_layers(), 16);
        assert_eq!(split.cpu_layers(), 8);
        assert!(split.is_gpu_layer(15));
        assert!(!split.is_gpu_layer(16));
        assert_eq!(split.boundary_transfers_per_token(), 2);

        let clamped = LayerOffloadPlan::new(18, 99);
        assert_eq!(clamped.gpu_layers(), 18);
        assert_eq!(clamped.cpu_layers(), 0);
        assert_eq!(clamped.boundary_transfers_per_token(), 2);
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

        assert!(matches!(
            handle.vector_add(&[1.0], &[1.0, 2.0]),
            Err(CudaError::InvalidInput(_))
        ));
        assert!(matches!(
            handle.vector_add(&[], &[]),
            Err(CudaError::InvalidInput(_))
        ));
    }

    #[test]
    fn module_cache_compiles_each_kernel_once() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA test: no device");
            return;
        };
        let a: Vec<f32> = (0..64).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..64).map(|i| i as f32 * 2.0).collect();

        let before = handle.compile_count();
        let first = handle.vector_add(&a, &b).unwrap();
        let after_first = handle.compile_count();
        assert!(after_first > before, "first call should compile the kernel");

        let second = handle.vector_add(&a, &b).unwrap();
        assert_eq!(
            handle.compile_count(),
            after_first,
            "second call recompiled"
        );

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
    fn vram_budget_enforces_allocation_ceiling() {
        let Ok(handle) = CudaDeviceHandle::with_vram_budget(256) else {
            eprintln!("skipping CUDA test: no device");
            return;
        };
        assert_eq!(handle.vram_budget_bytes(), Some(256));
        assert_eq!(handle.vram_allocated_bytes(), 0);

        let a = handle.alloc_f32(32).unwrap(); // 128 bytes
        assert_eq!(handle.vram_allocated_bytes(), 128);
        let b = handle.upload_u8(&[1u8; 64]).unwrap(); // +64 = 192 bytes
        assert_eq!(handle.vram_allocated_bytes(), 192);
        let c = handle.upload_f16(&[0x3C00u16; 32]).unwrap(); // +64 = 256 bytes
        assert_eq!(handle.vram_allocated_bytes(), 256);

        // Next allocation must fail with typed VramBudgetExceeded.
        assert!(matches!(
            handle.alloc_f32(1),
            Err(CudaError::VramBudgetExceeded {
                requested: 4,
                allocated: 256,
                budget: 256
            })
        ));
        assert_eq!(handle.vram_allocated_bytes(), 256);

        drop((a, b, c));
        handle.release_vram_bytes(256);
        assert_eq!(handle.vram_allocated_bytes(), 0);
        assert!(handle.alloc_f32(16).is_ok());

        // Empty uploads/allocs are rejected cleanly.
        assert!(matches!(
            handle.upload_f32(&[]),
            Err(CudaError::InvalidInput(_))
        ));
        assert!(matches!(
            handle.upload_u8(&[]),
            Err(CudaError::InvalidInput(_))
        ));
        assert!(matches!(
            handle.upload_f16(&[]),
            Err(CudaError::InvalidInput(_))
        ));
        assert!(matches!(
            handle.alloc_f32(0),
            Err(CudaError::InvalidInput(_))
        ));
    }

    #[test]
    fn matvec_f32_and_f16_match_cpu() {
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
            assert!((a - b).abs() < 1e-3, "f32 diff {}", (a - b).abs());
        }

        // Device-resident F32 matvec.
        let d_w = handle.upload_f32(&weights).unwrap();
        let d_x = handle.upload_f32(&x).unwrap();
        let d_out = handle.matvec_f32_dev(&d_w, &d_x, rows, cols).unwrap();
        let got_dev = handle.download_f32(&d_out).unwrap();
        assert_eq!(got, got_dev);

        // FP16 weights × FP32 activations (P6-01/P6-05 contract).
        let weights_f16: Vec<u16> = weights
            .iter()
            .map(|&v| half::f16::from_f32(v).to_bits())
            .collect();
        let got_f16 = handle.matvec_f16(&weights_f16, &x, rows, cols).unwrap();
        for (a, b) in expected.iter().zip(&got_f16) {
            assert!((a - b).abs() < 1e-1, "f16 diff {}", (a - b).abs());
        }

        // Shape errors.
        assert!(matches!(
            handle.matvec_f32(&weights, &x, 0, cols),
            Err(CudaError::InvalidInput(_))
        ));
        assert!(matches!(
            handle.matvec_f16(&weights_f16[..10], &x, rows, cols),
            Err(CudaError::InvalidInput(_))
        ));
    }

    #[test]
    fn matvec_q4_k_matches_cpu_aligned_and_straddling() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA test: no device");
            return;
        };
        use quarrel_gguf::matvec::matvec_q4_k as cpu_q4k;
        use quarrel_gguf::quant::quantize_f32_to_q4_k;

        for (rows, cols) in [(4usize, 256usize), (8, 640), (4, 960)] {
            let values: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32) * 0.0005) - 1.5)
                .collect();
            let bytes = quantize_f32_to_q4_k(&values).unwrap();
            let x: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.01 - 0.5).collect();
            let mut cpu_out = vec![0.0f32; rows];
            cpu_q4k(&bytes, &x, &mut cpu_out).unwrap();
            let gpu_out = handle.matvec_q4_k(&bytes, &x, rows, cols).unwrap();
            for (a, b) in cpu_out.iter().zip(&gpu_out) {
                assert!(
                    (a - b).abs() < 1e-2,
                    "q4_k [{rows}x{cols}] diff {}",
                    (a - b).abs()
                );
            }
        }

        // Non-multiple total elements rejected cleanly.
        assert!(matches!(
            handle.matvec_q4_k(&[], &[1.0; 10], 1, 10),
            Err(CudaError::InvalidInput(_))
        ));
    }

    #[test]
    fn matvec_q8_0_matches_cpu_aligned_and_straddling() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA test: no device");
            return;
        };
        use quarrel_gguf::matvec::matvec_q8_0 as cpu;
        use quarrel_gguf::quant::quantize_f32_to_q8_0;

        for (rows, cols) in [(4usize, 32usize), (4, 48)] {
            let values: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32) * 0.01) - 1.0)
                .collect();
            let bytes = quantize_f32_to_q8_0(&values).unwrap();
            let x: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.05).collect();
            let mut cpu_out = vec![0.0f32; rows];
            cpu(&bytes, &x, &mut cpu_out).unwrap();
            let gpu_out = handle.matvec_q8_0(&bytes, &x, rows, cols).unwrap();
            for (a, b) in cpu_out.iter().zip(&gpu_out) {
                assert!(
                    (a - b).abs() < 1e-2,
                    "q8_0 [{rows}x{cols}] diff {}",
                    (a - b).abs()
                );
            }
        }
        assert!(matches!(
            handle.matvec_q8_0(&[], &[1.0; 5], 1, 5),
            Err(CudaError::InvalidInput(_))
        ));
    }

    #[test]
    fn matvec_q4_0_matches_cpu_with_varied_nibbles() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA test: no device");
            return;
        };
        use quarrel_gguf::matvec::matvec_q4_0 as cpu;
        let cols = 32;
        let rows = 4;
        // Varied nibbles (both low and high halves distinct) so nibble ordering is strictly tested.
        let mut bytes = Vec::new();
        for r in 0..rows {
            bytes.extend_from_slice(&half::f16::from_f32(0.25 + r as f32 * 0.1).to_le_bytes());
            for j in 0..16u8 {
                let lo = (j + r as u8) & 0x0f;
                let hi = (15u8.wrapping_sub(j) + r as u8) & 0x0f;
                bytes.push(lo | (hi << 4));
            }
        }
        let x: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.05 - 0.8).collect();
        let mut cpu_out = vec![0.0f32; rows];
        cpu(&bytes, &x, &mut cpu_out).unwrap();
        let gpu_out = handle.matvec_q4_0(&bytes, &x, rows, cols).unwrap();
        for (a, b) in cpu_out.iter().zip(&gpu_out) {
            assert!((a - b).abs() < 1e-3, "q4_0 diff {}", (a - b).abs());
        }
    }

    #[test]
    fn matvec_q6_k_matches_cpu_aligned_and_straddling() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA test: no device");
            return;
        };
        use quarrel_gguf::matvec::matvec_q6_k as cpu;
        use quarrel_gguf::quant::quantize_f32_to_q6_k;

        for (rows, cols) in [(4usize, 256usize), (8, 640)] {
            let values: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32) * 0.0005) - 1.5)
                .collect();
            let bytes = quantize_f32_to_q6_k(&values).unwrap();
            let x: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.01 - 0.5).collect();
            let mut cpu_out = vec![0.0f32; rows];
            cpu(&bytes, &x, &mut cpu_out).unwrap();
            let gpu_out = handle.matvec_q6_k(&bytes, &x, rows, cols).unwrap();
            for (a, b) in cpu_out.iter().zip(&gpu_out) {
                assert!(
                    (a - b).abs() < 1e-1,
                    "q6_k [{rows}x{cols}] diff {}",
                    (a - b).abs()
                );
            }
        }
    }

    #[test]
    fn rmsnorm_and_head_rmsnorm_match_cpu() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA test: no device");
            return;
        };
        let x: Vec<f32> = (0..64).map(|i| (i as f32) * 0.1 - 2.0).collect();
        let w: Vec<f32> = (0..64).map(|i| 1.0 + (i as f32) * 0.01).collect();
        let eps = 1e-5f32;
        let sq: f32 = x.iter().map(|v| v * v).sum();
        let rms = (sq / x.len() as f32 + eps).sqrt();
        let expected: Vec<f32> = x.iter().zip(&w).map(|(a, b)| a / rms * b).collect();
        let got = handle.rmsnorm(&x, &w, eps).unwrap();
        for (a, b) in expected.iter().zip(&got) {
            assert!((a - b).abs() < 1e-4, "rmsnorm diff {}", (a - b).abs());
        }

        // Per-head RMSNorm on device.
        let heads = 4;
        let head_dim = 16;
        let hw: Vec<f32> = (0..head_dim).map(|i| 0.5 + i as f32 * 0.05).collect();
        let mut expected_head = x.clone();
        for h in 0..heads {
            let slice = &mut expected_head[h * head_dim..(h + 1) * head_dim];
            let s: f32 = slice.iter().map(|v| v * v).sum();
            let inv = 1.0 / (s / head_dim as f32 + eps).sqrt();
            for (v, &wt) in slice.iter_mut().zip(&hw) {
                *v = (*v * inv) * wt;
            }
        }
        let mut d_x = handle.upload_f32(&x).unwrap();
        let d_hw = handle.upload_f32(&hw).unwrap();
        handle
            .head_rmsnorm_dev(&mut d_x, &d_hw, heads, head_dim, eps)
            .unwrap();
        let got_head = handle.download_f32(&d_x).unwrap();
        for (a, b) in expected_head.iter().zip(&got_head) {
            assert!((a - b).abs() < 1e-4, "head_rmsnorm diff {}", (a - b).abs());
        }
    }

    #[test]
    fn rope_interleaved_and_neox_match_cpu() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA test: no device");
            return;
        };
        let heads = 2;
        let head_dim = 8;
        let rotary_dim = 8;
        let original: Vec<f32> = (0..heads * head_dim)
            .map(|i| (i as f32) * 0.1 - 0.5)
            .collect();
        let theta = 10000.0f32;
        let position = 5usize;

        // Interleaved (host + dev).
        let mut expected_inter = original.clone();
        for h in 0..heads {
            for i in 0..(rotary_dim / 2) {
                let base = h * head_dim + 2 * i;
                let freq = f64::from(theta).powf(-(2.0 * i as f64) / rotary_dim as f64);
                let angle = position as f64 * freq;
                let (s, c) = (angle.sin() as f32, angle.cos() as f32);
                let (x0, x1) = (expected_inter[base], expected_inter[base + 1]);
                expected_inter[base] = x0 * c - x1 * s;
                expected_inter[base + 1] = x0 * s + x1 * c;
            }
        }
        let mut data = original.clone();
        handle
            .rope(&mut data, heads, head_dim, rotary_dim, position, theta)
            .unwrap();
        for (a, b) in expected_inter.iter().zip(&data) {
            assert!((a - b).abs() < 1e-5, "rope inter diff {}", (a - b).abs());
        }

        // NeoX (device).
        let mut expected_neox = original.clone();
        let half = rotary_dim / 2;
        for h in 0..heads {
            for i in 0..half {
                let base = h * head_dim;
                let freq = f64::from(theta).powf(-(2.0 * i as f64) / rotary_dim as f64);
                let angle = position as f64 * freq;
                let (s, c) = (angle.sin() as f32, angle.cos() as f32);
                let (x0, x1) = (expected_neox[base + i], expected_neox[base + half + i]);
                expected_neox[base + i] = x0 * c - x1 * s;
                expected_neox[base + half + i] = x0 * s + x1 * c;
            }
        }
        let mut d_neox = handle.upload_f32(&original).unwrap();
        handle
            .rope_dev(
                &mut d_neox,
                heads,
                head_dim,
                rotary_dim,
                position,
                theta,
                true,
            )
            .unwrap();
        let got_neox = handle.download_f32(&d_neox).unwrap();
        for (a, b) in expected_neox.iter().zip(&got_neox) {
            assert!((a - b).abs() < 1e-5, "rope neox diff {}", (a - b).abs());
        }

        // Invalid rotary_dim rejected.
        assert!(matches!(
            handle.rope_dev(&mut d_neox, heads, head_dim, 3, position, theta, true),
            Err(CudaError::InvalidInput(_))
        ));
    }

    #[test]
    fn activations_residual_scale_and_kv_write_match_cpu() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA test: no device");
            return;
        };
        let gate: Vec<f32> = (0..64).map(|i| (i as f32) * 0.1 - 3.0).collect();
        let up: Vec<f32> = (0..64).map(|i| (i as f32) * -0.05 + 1.5).collect();

        // SiLU host & dev.
        let mut silu_got = gate.clone();
        let silu_expected: Vec<f32> = gate.iter().map(|v| v / (1.0 + (-v).exp())).collect();
        handle.silu(&mut silu_got).unwrap();
        for (a, b) in silu_expected.iter().zip(&silu_got) {
            assert!((a - b).abs() < 1e-5);
        }

        // SwiGLU dev.
        let d_gate = handle.upload_f32(&gate).unwrap();
        let d_up = handle.upload_f32(&up).unwrap();
        let d_swiglu = handle.swiglu_dev(&d_gate, &d_up, gate.len()).unwrap();
        let swiglu_got = handle.download_f32(&d_swiglu).unwrap();
        for ((&g, &u), &got) in gate.iter().zip(&up).zip(&swiglu_got) {
            let exp = (g / (1.0 + (-g).exp())) * u;
            assert!(
                (exp - got).abs() < 1e-5,
                "swiglu diff {}",
                (exp - got).abs()
            );
        }

        // GeGLU-tanh dev (Gemma 3).
        let d_geglu = handle.geglu_tanh_dev(&d_gate, &d_up, gate.len()).unwrap();
        let geglu_got = handle.download_f32(&d_geglu).unwrap();
        const SQRT_TWO_OVER_PI: f64 = 0.797_884_560_802_865_4;
        for ((&g, &u), &got) in gate.iter().zip(&up).zip(&geglu_got) {
            let inner = SQRT_TWO_OVER_PI * f64::from(g + 0.044_715 * g * g * g);
            let exp = 0.5 * g * (1.0 + inner.tanh() as f32) * u;
            assert!((exp - got).abs() < 1e-5, "geglu diff {}", (exp - got).abs());
        }

        // add_assign_dev + scale_in_place_dev.
        let mut d_acc = handle.upload_f32(&gate).unwrap();
        handle
            .add_assign_dev(&mut d_acc, &d_up, gate.len())
            .unwrap();
        handle.scale_in_place_dev(&mut d_acc, 0.25).unwrap();
        let acc_got = handle.download_f32(&d_acc).unwrap();
        for ((&g, &u), &got) in gate.iter().zip(&up).zip(&acc_got) {
            assert!(((g + u) * 0.25 - got).abs() < 1e-5);
        }

        // kv_write_dev writes strictly to the target slot.
        let mut d_cache = handle.alloc_f32(4 * 8).unwrap();
        let slot1: Vec<f32> = (1..=8).map(|v| v as f32).collect();
        let d_slot1 = handle.upload_f32(&slot1).unwrap();
        handle.kv_write_dev(&mut d_cache, &d_slot1, 2, 8).unwrap();
        let cache_host = handle.download_f32(&d_cache).unwrap();
        assert_eq!(&cache_host[0..16], &[0.0f32; 16]);
        assert_eq!(&cache_host[16..24], &slot1[..]);
        assert_eq!(&cache_host[24..32], &[0.0f32; 8]);
        assert!(matches!(
            handle.kv_write_dev(&mut d_cache, &d_slot1, 4, 8),
            Err(CudaError::InvalidInput(_))
        ));
    }

    #[test]
    fn attention_full_and_sliding_window_match_cpu() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA test: no device");
            return;
        };
        let num_heads = 4;
        let num_kv_heads = 2;
        let head_dim = 4;
        let seq_len = 5;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let q: Vec<f32> = (0..num_heads * head_dim).map(|i| i as f32 * 0.1).collect();
        let keys: Vec<f32> = (0..seq_len * num_kv_heads * head_dim)
            .map(|i| i as f32 * 0.05 - 0.3)
            .collect();
        let values: Vec<f32> = (0..seq_len * num_kv_heads * head_dim)
            .map(|i| i as f32 * 0.07 - 0.2)
            .collect();

        let cpu_attn = |start_pos: usize| -> Vec<f32> {
            let mut expected = vec![0.0f32; num_heads * head_dim];
            for h in 0..num_heads {
                let kv_head = h / (num_heads / num_kv_heads);
                let mut scores = Vec::new();
                let mut maxs = f32::NEG_INFINITY;
                for t in start_pos..seq_len {
                    let mut s = 0.0f32;
                    for d in 0..head_dim {
                        s += q[h * head_dim + d]
                            * keys[t * num_kv_heads * head_dim + kv_head * head_dim + d];
                    }
                    s *= scale;
                    scores.push(s);
                    if s > maxs {
                        maxs = s;
                    }
                }
                let mut sum = 0.0f32;
                for score in &mut scores {
                    *score = (*score - maxs).exp();
                    sum += *score;
                }
                for score in &mut scores {
                    *score /= sum;
                }
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for (idx, t) in (start_pos..seq_len).enumerate() {
                        acc += scores[idx]
                            * values[t * num_kv_heads * head_dim + kv_head * head_dim + d];
                    }
                    expected[h * head_dim + d] = acc;
                }
            }
            expected
        };

        // Full attention (host wrapper).
        let got_full = handle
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
        for (a, b) in cpu_attn(0).iter().zip(&got_full) {
            assert!((a - b).abs() < 1e-4, "full attn diff {}", (a - b).abs());
        }

        // Sliding window [2, 5) on device.
        let d_q = handle.upload_f32(&q).unwrap();
        let d_k = handle.upload_f32(&keys).unwrap();
        let d_v = handle.upload_f32(&values).unwrap();
        let d_win = handle
            .attention_window_dev(
                &d_q,
                &d_k,
                &d_v,
                num_heads,
                num_kv_heads,
                head_dim,
                2,
                seq_len,
                scale,
            )
            .unwrap();
        let got_win = handle.download_f32(&d_win).unwrap();
        for (a, b) in cpu_attn(2).iter().zip(&got_win) {
            assert!((a - b).abs() < 1e-4, "window attn diff {}", (a - b).abs());
        }

        // Invalid window rejected.
        assert!(matches!(
            handle.attention_window_dev(
                &d_q,
                &d_k,
                &d_v,
                num_heads,
                num_kv_heads,
                head_dim,
                seq_len,
                seq_len,
                scale,
            ),
            Err(CudaError::InvalidInput(_))
        ));
    }
}
