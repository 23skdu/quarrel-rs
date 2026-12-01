//! CUDA backend for `quarrel-rs` (roadmap P6-01 / P6-02).
//!
//! Provides device discovery, NVRTC PTX module caching, VRAM budget tracking,
//! dynamic `-ngl` layer offload planning, and device-resident inference kernels
//! (F32/F16/Q4_K/Q8_0/Q4_0/Q6_K matvec, RMSNorm, per-head RMSNorm, NeoX and
//! interleaved RoPE, SiLU, SwiGLU, GeGLU-tanh, vector add, KV cache write, and
//! sliding-window multi-head attention without device `malloc`).

#![deny(missing_docs)]

use cudarc::driver::{
    CudaContext, CudaFunction, CudaStream, DriverError, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::compile_ptx;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use thiserror::Error;

pub use cudarc::driver::CudaSlice;

/// Maximum micro-batch size supported by the register-tiled prefill `matmul_*`
/// kernels (8 scalar register accumulators with zero local-memory spilling).
pub const MAX_PREFILL_BATCH: usize = 8;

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

/// Shared CUDA device helper for IEEE-754 binary16 → binary32 conversion
/// using the single-cycle hardware PTX `cvt.f32.f16` instruction.
const F16_TO_F32_DEVICE_FN: &str = r#"
__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}
"#;

/// A handle to a single CUDA device.
///
/// Cloning a handle shares the underlying context, default stream, PTX
/// module/function cache, and VRAM accounting, so a `GpuForwardPass` and an
/// `InferenceSession` can cheaply fork from one another without recompiling
/// kernels.
#[derive(Clone)]
pub struct CudaDeviceHandle {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    modules: Arc<Mutex<HashMap<String, Arc<cudarc::driver::CudaModule>>>>,
    functions: Arc<Mutex<HashMap<&'static str, CudaFunction>>>,
    compiles: Arc<AtomicU64>,
    vram_allocated: Arc<AtomicU64>,
    vram_budget: Option<u64>,
}

impl CudaDeviceHandle {
    /// Initialise device 0 with no artificial VRAM ceiling.
    pub fn new() -> Result<Self, CudaError> {
        let ctx = CudaContext::new(0).map_err(CudaError::from)?;
        let stream = ctx.default_stream();
        Ok(Self {
            ctx,
            stream,
            modules: Arc::new(Mutex::new(HashMap::new())),
            functions: Arc::new(Mutex::new(HashMap::new())),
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
            stream: self.stream.clone(),
            modules: self.modules.clone(),
            functions: self.functions.clone(),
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

    /// Upload `u32` indices to device memory, charging the VRAM budget.
    pub fn upload_u32(&self, data: &[u32]) -> Result<CudaSlice<u32>, CudaError> {
        if data.is_empty() {
            return Err(CudaError::InvalidInput(
                "cannot upload an empty u32 slice".to_owned(),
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

    /// Allocate zeroed `u32` device memory.
    pub fn alloc_u32(&self, n: usize) -> Result<CudaSlice<u32>, CudaError> {
        if n == 0 {
            return Err(CudaError::InvalidInput(
                "cannot allocate zero u32 elements".to_owned(),
            ));
        }
        let bytes = (n * std::mem::size_of::<u32>()) as u64;
        self.reserve_vram(bytes)?;
        match self.ctx.default_stream().alloc_zeros::<u32>(n) {
            Ok(slice) => Ok(slice),
            Err(err) => {
                self.release_vram_bytes(bytes);
                Err(CudaError::from(err))
            }
        }
    }

    /// Allocate zeroed `u8` device memory.
    pub fn alloc_u8(&self, n: usize) -> Result<CudaSlice<u8>, CudaError> {
        if n == 0 {
            return Err(CudaError::InvalidInput(
                "cannot allocate zero u8 elements".to_owned(),
            ));
        }
        let bytes = n as u64;
        self.reserve_vram(bytes)?;
        match self.ctx.default_stream().alloc_zeros::<u8>(n) {
            Ok(slice) => Ok(slice),
            Err(err) => {
                self.release_vram_bytes(bytes);
                Err(CudaError::from(err))
            }
        }
    }

    /// Copy host `f32` data into the leading prefix `dst[..src.len()]` without allocating.
    pub fn copy_htod_prefix(&self, src: &[f32], dst: &mut CudaSlice<f32>) -> Result<(), CudaError> {
        if src.is_empty() || src.len() > dst.len() {
            return Err(CudaError::InvalidInput(format!(
                "copy_htod_prefix length mismatch: src={}, dst={}",
                src.len(),
                dst.len()
            )));
        }
        let mut view = dst.slice_mut(0..src.len());
        self.stream
            .memcpy_htod(src, &mut view)
            .map_err(CudaError::from)
    }

    /// Copy host `f32` data into an existing device buffer without allocating.
    pub fn copy_htod_into(&self, src: &[f32], dst: &mut CudaSlice<f32>) -> Result<(), CudaError> {
        if src.len() != dst.len() {
            return Err(CudaError::InvalidInput(format!(
                "copy_htod_into length mismatch: src={}, dst={}",
                src.len(),
                dst.len()
            )));
        }
        self.stream.memcpy_htod(src, dst).map_err(CudaError::from)
    }

    /// Download device memory to a host vector.
    pub fn download_f32(&self, s: &CudaSlice<f32>) -> Result<Vec<f32>, CudaError> {
        self.ctx
            .default_stream()
            .clone_dtoh(s)
            .map_err(CudaError::from)
    }

    /// Download device `u32` memory to a host vector.
    pub fn download_u32(&self, s: &CudaSlice<u32>) -> Result<Vec<u32>, CudaError> {
        self.ctx
            .default_stream()
            .clone_dtoh(s)
            .map_err(CudaError::from)
    }

    /// Download device `u8` memory to a host vector.
    pub fn download_u8(&self, s: &CudaSlice<u8>) -> Result<Vec<u8>, CudaError> {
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

    /// Fetch (or compile and cache once) a kernel [`CudaFunction`] with zero
    /// per-launch string allocation on the hot path.
    fn load_fn_cached(
        &self,
        key: &'static str,
        fn_name: &'static str,
        build_src: impl FnOnce() -> String,
    ) -> Result<CudaFunction, CudaError> {
        if let Some(f) = self
            .functions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(key)
            .cloned()
        {
            return Ok(f);
        }
        let src = build_src();
        let module = self.load_ptx_cached(key, &src)?;
        let f = module
            .load_function(fn_name)
            .map_err(|e| CudaError::Driver(e.to_string()))?;
        let mut fns = self
            .functions
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        Ok(fns.entry(key).or_insert(f).clone())
    }

    /// Device-resident F32 matvec into a pre-allocated output buffer: `out = W @ x`.
    pub fn matvec_f32_dev_into(
        &self,
        w: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        let total = checked_matvec_elems(rows, cols)?;
        if w.len() != total || x.len() != cols || out.len() != rows {
            return Err(CudaError::InvalidInput(format!(
                "matvec_f32 shape mismatch: w={}, x={}, out={}, expected w={}, x={}, out={}",
                w.len(),
                x.len(),
                out.len(),
                total,
                cols,
                rows
            )));
        }
        let f = self.load_fn_cached("mv_f32_w", "mv_f32_w", || {
            r#"
extern "C" __global__ void mv_f32_w(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int rows, int cols) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * 4 + warp_id;
    if (i >= rows) return;
    float acc = 0.0f;
    long long base = (long long)i * (long long)cols;
    for (int j = lane; j < cols; j += 32) {
        acc += w[base + j] * x[j];
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) out[i] = acc;
}
"#
            .to_owned()
        })?;
        let stream = self.ctx.default_stream();
        let cfg = warp4_launch_cfg(rows);
        let mut launch = stream.launch_builder(&f);
        launch.arg(w);
        launch.arg(x);
        launch.arg(out);
        let r = rows as i32;
        let c = cols as i32;
        launch.arg(&r);
        launch.arg(&c);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Device-resident F32 matvec: `out = W @ x`, where `W` is `[rows, cols]` on device.
    pub fn matvec_f32_dev(
        &self,
        w: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<CudaSlice<f32>, CudaError> {
        checked_matvec_elems(rows, cols)?;
        let mut d_out = self
            .ctx
            .default_stream()
            .alloc_zeros::<f32>(rows)
            .map_err(CudaError::from)?;
        self.matvec_f32_dev_into(w, x, &mut d_out, rows, cols)?;
        Ok(d_out)
    }

    /// Device-resident FP16 weights × FP32 activations matvec into `out`.
    pub fn matvec_f16_dev_into(
        &self,
        w: &CudaSlice<u16>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        let total = checked_matvec_elems(rows, cols)?;
        if w.len() != total || x.len() != cols || out.len() != rows {
            return Err(CudaError::InvalidInput(format!(
                "matvec_f16 shape mismatch: w={}, x={}, out={}, expected w={}, x={}, out={}",
                w.len(),
                x.len(),
                out.len(),
                total,
                cols,
                rows
            )));
        }
        let f = self.load_fn_cached("mv_f16_w", "mv_f16_w", || {
            format!(
                "{F16_TO_F32_DEVICE_FN}\n{}",
                r#"
extern "C" __global__ void mv_f16_w(const unsigned short* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int rows, int cols) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * 4 + warp_id;
    if (i >= rows) return;
    float acc = 0.0f;
    long long base = (long long)i * (long long)cols;
    for (int j = lane; j < cols; j += 32) {
        acc += f16_to_f32(w[base + j]) * x[j];
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) out[i] = acc;
}
"#
            )
        })?;
        let stream = self.ctx.default_stream();
        let cfg = warp4_launch_cfg(rows);
        let mut launch = stream.launch_builder(&f);
        launch.arg(w);
        launch.arg(x);
        launch.arg(out);
        let r = rows as i32;
        let c = cols as i32;
        launch.arg(&r);
        launch.arg(&c);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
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
        checked_matvec_elems(rows, cols)?;
        let mut d_out = self
            .ctx
            .default_stream()
            .alloc_zeros::<f32>(rows)
            .map_err(CudaError::from)?;
        self.matvec_f16_dev_into(w, x, &mut d_out, rows, cols)?;
        Ok(d_out)
    }

    /// Device-resident BF16 weights x FP32 activations matvec into a pre-allocated
    /// output buffer: `out = W @ x`. BF16 weights are converted to F32 on device.
    pub fn matvec_bf16_dev_into(
        &self,
        w: &CudaSlice<u16>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        let total = checked_matvec_elems(rows, cols)?;
        if w.len() != total || x.len() != cols || out.len() != rows {
            return Err(CudaError::InvalidInput(format!(
                "matvec_bf16 shape mismatch: w={}, x={}, out={}, expected w={}, x={}, out={}",
                w.len(),
                x.len(),
                out.len(),
                total,
                cols,
                rows
            )));
        }
        let f = self.load_fn_cached("mv_bf16_w", "mv_bf16_w", || {
            r#"
extern "C" __global__ void mv_bf16_w(const unsigned short* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int rows, int cols) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * 4 + warp_id;
    if (i >= rows) return;
    float acc = 0.0f;
    long long base = (long long)i * (long long)cols;
    for (int j = lane; j < cols; j += 32) {
        float wv = __uint_as_float((unsigned int)w[base + j] << 16);
        acc += wv * x[j];
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) out[i] = acc;
}
"#
            .to_owned()
        })?;
        let stream = self.ctx.default_stream();
        let cfg = warp4_launch_cfg(rows);
        let mut launch = stream.launch_builder(&f);
        launch.arg(w);
        launch.arg(x);
        launch.arg(out);
        let r = rows as i32;
        let c = cols as i32;
        launch.arg(&r);
        launch.arg(&c);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Device-resident BF16 weights x FP32 activations matvec (`out` is FP32).
    pub fn matvec_bf16_dev(
        &self,
        w: &CudaSlice<u16>,
        x: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<CudaSlice<f32>, CudaError> {
        checked_matvec_elems(rows, cols)?;
        let mut d_out = self
            .ctx
            .default_stream()
            .alloc_zeros::<f32>(rows)
            .map_err(CudaError::from)?;
        self.matvec_bf16_dev_into(w, x, &mut d_out, rows, cols)?;
        Ok(d_out)
    }

    /// Device-resident Q4_K matvec into `out`, supporting aligned and straddling rows.
    pub fn matvec_q4_k_dev_into(
        &self,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        validate_quant_shape("matvec_q4_k", w.len(), x.len(), rows, cols, 256, 144)?;
        if out.len() != rows {
            return Err(CudaError::InvalidInput(format!(
                "matvec_q4_k out length {} != rows {rows}",
                out.len()
            )));
        }
        let f = self.load_fn_cached("matvec_q4k_w", "matvec_q4k_w", || {
            format!(
                "{F16_TO_F32_DEVICE_FN}\n{}",
                r#"
extern "C" __global__ void matvec_q4k_w(const unsigned char* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int rows, int cols) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * 4 + warp_id;
    if (i >= rows) return;
    long long row_start = (long long)i * (long long)cols;
    long long row_end = row_start + (long long)cols;
    long long b_start = row_start >> 8;
    long long b_end = (row_end - 1) >> 8;
    float acc = 0.0f;
    for (long long b = b_start; b <= b_end; b++) {
        const unsigned char* block = w + b * 144;
        float d = 0.0f, dmin = 0.0f;
        if (lane == 0) {
            unsigned short dh = (unsigned short)block[0] | ((unsigned short)block[1] << 8);
            unsigned short dmh = (unsigned short)block[2] | ((unsigned short)block[3] << 8);
            d = f16_to_f32(dh);
            dmin = f16_to_f32(dmh);
        }
        d = __shfl_sync(0xffffffffu, d, 0);
        dmin = __shfl_sync(0xffffffffu, dmin, 0);
        const unsigned char* packed = block + 4;
        const unsigned char* qs = block + 16;
        long long block_base = b << 8;
        int n_begin = (row_start > block_base) ? (int)(row_start - block_base) : 0;
        int n_end = (row_end < block_base + 256) ? (int)(row_end - block_base) : 256;
        if (n_begin == 0 && n_end == 256) {
            const float* xb = x + (int)(block_base - row_start);
            #pragma unroll
            for (int gi = 0; gi < 8; gi++) {
                unsigned char sc, m;
                if (gi < 4) {
                    sc = packed[gi] & 0x3f;
                    m = packed[gi + 4] & 0x3f;
                } else {
                    sc = (packed[gi + 4] & 0x0f) | ((packed[gi - 4] >> 6) << 4);
                    m = (packed[gi + 4] >> 4) | ((packed[gi] >> 6) << 4);
                }
                unsigned char byte = qs[32 * (gi >> 1) + lane];
                int q = ((gi & 1) == 0) ? (byte & 0x0f) : (byte >> 4);
                float wval = d * (float)sc * (float)q - dmin * (float)m;
                acc += wval * xb[(gi << 5) + lane];
            }
        } else {
            for (int n = n_begin + lane; n < n_end; n += 32) {
                int gi = n >> 5;
                unsigned char sc, m;
                if (gi < 4) {
                    sc = packed[gi] & 0x3f;
                    m = packed[gi + 4] & 0x3f;
                } else {
                    sc = (packed[gi + 4] & 0x0f) | ((packed[gi - 4] >> 6) << 4);
                    m = (packed[gi + 4] >> 4) | ((packed[gi] >> 6) << 4);
                }
                unsigned char byte = qs[32 * (n >> 6) + (n & 31)];
                int q = ((n & 63) < 32) ? (byte & 0x0f) : (byte >> 4);
                float wval = d * (float)sc * (float)q - dmin * (float)m;
                acc += wval * x[(int)(block_base + n - row_start)];
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) out[i] = acc;
}
"#
            )
        })?;
        let stream = &self.stream;
        let cfg = warp4_launch_cfg(rows);
        let mut launch = stream.launch_builder(&f);
        launch.arg(w);
        launch.arg(x);
        launch.arg(out);
        let r = rows as i32;
        let c = cols as i32;
        launch.arg(&r);
        launch.arg(&c);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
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
        let mut d_out = self
            .ctx
            .default_stream()
            .alloc_zeros::<f32>(rows)
            .map_err(CudaError::from)?;
        self.matvec_q4_k_dev_into(w, x, &mut d_out, rows, cols)?;
        Ok(d_out)
    }

    /// Device-resident Q5_K matvec into a pre-allocated output buffer.
    ///
    /// Matches `quarrel_gguf::matvec::decode_q5_k` (176-byte blocks, 256 values).
    pub fn matvec_q5_k_dev_into(
        &self,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        checked_matvec_elems(rows, cols)?;
        // Q5_K: 176 bytes per 256 values.
        let blocks_per_row = cols.div_ceil(256);
        let expected_w = rows * blocks_per_row * 176;
        if w.len() != expected_w || x.len() != cols || out.len() != rows {
            return Err(CudaError::InvalidInput(format!(
                "matvec_q5_k shape mismatch: w={}, x={}, out={}, expected w={}, x={}, out={}",
                w.len(),
                x.len(),
                out.len(),
                expected_w,
                cols,
                rows
            )));
        }
        let f = self.load_fn_cached("matvec_q5k_w", "matvec_q5k_w", || {
            format!(
                "{F16_TO_F32_DEVICE_FN}\n{}",
                r#"
extern "C" __global__ void matvec_q5k_w(const unsigned char* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    int blocks_per_row = (cols + 255) / 256;
    float acc = 0.0f;
    for (int b = 0; b < blocks_per_row; b++) {
        const unsigned char* block = w + ((long long)i * blocks_per_row + b) * 176;
        // d, dmin as f16
        unsigned short dh = (unsigned short)block[0] | ((unsigned short)block[1] << 8);
        unsigned short dmh = (unsigned short)block[2] | ((unsigned short)block[3] << 8);
        float d = f16_to_f32(dh);
        float dmin = f16_to_f32(dmh);
        const unsigned char* packed = block + 4;
        const unsigned char* qh = block + 16;
        const unsigned char* qs = block + 48;
        int base = b * 256;
        for (int n = 0; n < 256; n++) {
            int col = base + n;
            if (col >= cols) break;
            int half = n / 64;
            int l = n % 32;
            unsigned char bit = (unsigned char)(1u << (2 * half + (n % 64) / 32));
            unsigned char high = (qh[l] & bit) != 0 ? 16 : 0;
            unsigned char byte = qs[32 * half + l];
            unsigned char q = ((n % 64) < 32) ? (byte & 0x0f) : (byte >> 4);
            q += high;
            // scale/min params
            int j = n / 32;
            unsigned char sc, m;
            if (j < 4) {
                sc = packed[j] & 0x3f;
                m = packed[j + 4] & 0x3f;
            } else {
                sc = (packed[j + 4] & 0x0f) | ((packed[j - 4] >> 6) << 4);
                m = (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4);
            }
            float dl = d * (float)sc;
            float ml = dmin * (float)m;
            float wval = dl * (float)q - ml;
            acc += wval * x[col];
        }
    }
    out[i] = acc;
}
"#,
            )
            .to_owned()
        })?;
        let stream = self.ctx.default_stream();
        // launch one thread per row
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: ((rows as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&f);
        launch.arg(w);
        launch.arg(x);
        launch.arg(out);
        let r = rows as i32;
        let c = cols as i32;
        launch.arg(&r);
        launch.arg(&c);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Device-resident Q5_K matvec.
    pub fn matvec_q5_k_dev(
        &self,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<CudaSlice<f32>, CudaError> {
        let blocks_per_row = cols.div_ceil(256);
        let expected_w = rows * blocks_per_row * 176;
        if w.len() != expected_w || x.len() != cols {
            return Err(CudaError::InvalidInput("shape mismatch".to_owned()));
        }
        let mut d_out = self
            .ctx
            .default_stream()
            .alloc_zeros::<f32>(rows)
            .map_err(CudaError::from)?;
        self.matvec_q5_k_dev_into(w, x, &mut d_out, rows, cols)?;
        Ok(d_out)
    }

    /// Device-resident Q5_0 matvec into `out`, supporting aligned and straddling rows.
    ///
    /// Matches `quarrel_gguf::matvec::decode_q5_0` (22-byte blocks: 2B f16 scale,
    /// 4B little-endian high-bit mask, 16B low nibbles).
    pub fn matvec_q5_0_dev_into(
        &self,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        validate_quant_shape("matvec_q5_0", w.len(), x.len(), rows, cols, 32, 22)?;
        if out.len() != rows {
            return Err(CudaError::InvalidInput(format!(
                "matvec_q5_0 out length {} != rows {rows}",
                out.len()
            )));
        }
        let f = self.load_fn_cached("matvec_q5_0_w", "matvec_q5_0_w", || {
            format!(
                "{F16_TO_F32_DEVICE_FN}\n{}",
                r#"
extern "C" __global__ void matvec_q5_0_w(const unsigned char* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int rows, int cols) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * 4 + warp_id;
    if (i >= rows) return;
    long long row_start = (long long)i * (long long)cols;
    float acc = 0.0f;
    if ((cols & 31) == 0) {
        long long b_base = row_start >> 5;
        int nb = cols >> 5;
        int blk_lane = lane >> 2;
        int sub = lane & 3;
        int k = sub << 2;
        for (int b = blk_lane; b < nb; b += 8) {
            const unsigned char* block = w + (b_base + b) * 22;
            const unsigned short* h16 = (const unsigned short*)block;
            float d = f16_to_f32(h16[0]);
            unsigned int qh = (unsigned int)h16[1] | ((unsigned int)h16[2] << 16);
            const unsigned char* qs = block + 6 + k;
            unsigned char c0 = qs[0];
            unsigned char c1 = qs[1];
            unsigned char c2 = qs[2];
            unsigned char c3 = qs[3];
            const float* xb = x + (b << 5) + k;
            float4 xlo = *(const float4*)xb;
            float4 xhi = *(const float4*)(xb + 16);
            unsigned int qh_lo = qh >> k;
            unsigned int qh_hi = qh >> (16 + k);
            float sum =
                (float)(((int)(c0 & 0x0f) | (int)((qh_lo & 1u) << 4)) - 16) * xlo.x +
                (float)(((int)(c1 & 0x0f) | (int)(((qh_lo >> 1) & 1u) << 4)) - 16) * xlo.y +
                (float)(((int)(c2 & 0x0f) | (int)(((qh_lo >> 2) & 1u) << 4)) - 16) * xlo.z +
                (float)(((int)(c3 & 0x0f) | (int)(((qh_lo >> 3) & 1u) << 4)) - 16) * xlo.w +
                (float)(((int)(c0 >> 4) | (int)((qh_hi & 1u) << 4)) - 16) * xhi.x +
                (float)(((int)(c1 >> 4) | (int)(((qh_hi >> 1) & 1u) << 4)) - 16) * xhi.y +
                (float)(((int)(c2 >> 4) | (int)(((qh_hi >> 2) & 1u) << 4)) - 16) * xhi.z +
                (float)(((int)(c3 >> 4) | (int)(((qh_hi >> 3) & 1u) << 4)) - 16) * xhi.w;
            acc += d * sum;
        }
    } else {
        long long row_end = row_start + (long long)cols;
        long long b_start = row_start >> 5;
        long long b_end = (row_end - 1) >> 5;
        for (long long b = b_start; b <= b_end; b++) {
            const unsigned char* block = w + b * 22;
            const unsigned short* h16 = (const unsigned short*)block;
            float d = f16_to_f32(h16[0]);
            unsigned int qh = (unsigned int)h16[1] | ((unsigned int)h16[2] << 16);
            const unsigned char* qs = block + 6;
            long long block_base = b << 5;
            int n_begin = (row_start > block_base) ? (int)(row_start - block_base) : 0;
            int n_end = (row_end < block_base + 32) ? (int)(row_end - block_base) : 32;
            int j = n_begin + lane;
            if (j < n_end) {
                int low_nib = (j < 16) ? (qs[j] & 0x0f) : (qs[j - 16] >> 4);
                int hi_bit = (int)(((qh >> j) & 1u) << 4);
                int q = (low_nib | hi_bit) - 16;
                acc += (d * (float)q) * x[(int)(block_base + j - row_start)];
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) out[i] = acc;
}
"#
            )
        })?;
        let stream = &self.stream;
        let cfg = warp4_launch_cfg(rows);
        let mut launch = stream.launch_builder(&f);
        launch.arg(w);
        launch.arg(x);
        launch.arg(out);
        let r = rows as i32;
        let c = cols as i32;
        launch.arg(&r);
        launch.arg(&c);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Device-resident Q5_0 matvec supporting both row-aligned and row-straddling layouts.
    pub fn matvec_q5_0_dev(
        &self,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<CudaSlice<f32>, CudaError> {
        validate_quant_shape("matvec_q5_0", w.len(), x.len(), rows, cols, 32, 22)?;
        let mut d_out = self
            .ctx
            .default_stream()
            .alloc_zeros::<f32>(rows)
            .map_err(CudaError::from)?;
        self.matvec_q5_0_dev_into(w, x, &mut d_out, rows, cols)?;
        Ok(d_out)
    }

    /// Device-resident Q8_0 matvec into `out`, supporting aligned and straddling rows.
    pub fn matvec_q8_0_dev_into(
        &self,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        validate_quant_shape("matvec_q8_0", w.len(), x.len(), rows, cols, 32, 34)?;
        if out.len() != rows {
            return Err(CudaError::InvalidInput(format!(
                "matvec_q8_0 out length {} != rows {rows}",
                out.len()
            )));
        }
        let f = self.load_fn_cached("matvec_q8_0_w", "matvec_q8_0_w", || {
            format!(
                "{F16_TO_F32_DEVICE_FN}\n{}",
                r#"
extern "C" __global__ void matvec_q8_0_w(const unsigned char* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int rows, int cols) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * 4 + warp_id;
    if (i >= rows) return;
    long long row_start = (long long)i * (long long)cols;
    float acc = 0.0f;
    if ((cols & 31) == 0) {
        long long b_base = row_start >> 5;
        int nb = cols >> 5;
        int blk_lane = lane >> 2;
        int sub = lane & 3;
        int k = sub << 3;
        for (int b = blk_lane; b < nb; b += 8) {
            const unsigned char* block = w + (b_base + b) * 34;
            float d = f16_to_f32(*(const unsigned short*)block);
            const signed char* qs = (const signed char*)(block + 2 + k);
            const float* xb = x + (b << 5) + k;
            float4 x0 = *(const float4*)xb;
            float4 x1 = *(const float4*)(xb + 4);
            float sum =
                (float)qs[0] * x0.x + (float)qs[1] * x0.y +
                (float)qs[2] * x0.z + (float)qs[3] * x0.w +
                (float)qs[4] * x1.x + (float)qs[5] * x1.y +
                (float)qs[6] * x1.z + (float)qs[7] * x1.w;
            acc += d * sum;
        }
    } else {
        long long row_end = row_start + (long long)cols;
        long long b_start = row_start >> 5;
        long long b_end = (row_end - 1) >> 5;
        for (long long b = b_start; b <= b_end; b++) {
            const unsigned char* block = w + b * 34;
            float d = f16_to_f32(*(const unsigned short*)block);
            const signed char* qs = (const signed char*)(block + 2);
            long long block_base = b << 5;
            int n_begin = (row_start > block_base) ? (int)(row_start - block_base) : 0;
            int n_end = (row_end < block_base + 32) ? (int)(row_end - block_base) : 32;
            int j = n_begin + lane;
            if (j < n_end) {
                acc += d * (float)qs[j] * x[(int)(block_base + j - row_start)];
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) out[i] = acc;
}
"#
            )
        })?;
        let stream = &self.stream;
        let cfg = warp4_launch_cfg(rows);
        let mut launch = stream.launch_builder(&f);
        launch.arg(w);
        launch.arg(x);
        launch.arg(out);
        let r = rows as i32;
        let c = cols as i32;
        launch.arg(&r);
        launch.arg(&c);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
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
        let mut d_out = self
            .ctx
            .default_stream()
            .alloc_zeros::<f32>(rows)
            .map_err(CudaError::from)?;
        self.matvec_q8_0_dev_into(w, x, &mut d_out, rows, cols)?;
        Ok(d_out)
    }

    /// Device-resident Q4_0 matvec into `out`, supporting aligned and straddling rows.
    pub fn matvec_q4_0_dev_into(
        &self,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        validate_quant_shape("matvec_q4_0", w.len(), x.len(), rows, cols, 32, 18)?;
        if out.len() != rows {
            return Err(CudaError::InvalidInput(format!(
                "matvec_q4_0 out length {} != rows {rows}",
                out.len()
            )));
        }
        let f = self.load_fn_cached("matvec_q4_0_w", "matvec_q4_0_w", || {
            format!(
                "{F16_TO_F32_DEVICE_FN}\n{}",
                r#"
extern "C" __global__ void matvec_q4_0_w(const unsigned char* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int rows, int cols) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * 4 + warp_id;
    if (i >= rows) return;
    long long row_start = (long long)i * (long long)cols;
    float acc = 0.0f;
    if ((cols & 31) == 0) {
        long long b_base = row_start >> 5;
        int nb = cols >> 5;
        for (int b = 0; b < nb; b++) {
            const unsigned char* block = w + (b_base + b) * 18;
            unsigned short dh = (unsigned short)block[0] | ((unsigned short)block[1] << 8);
            float d = f16_to_f32(dh);
            const unsigned char* qs = block + 2;
            int q = ((lane & 1) == 0) ? (qs[lane >> 1] & 0x0f) : (qs[lane >> 1] >> 4);
            acc += (d * (float)(q - 8)) * x[(b << 5) + lane];
        }
    } else {
        long long row_end = row_start + (long long)cols;
        long long b_start = row_start >> 5;
        long long b_end = (row_end - 1) >> 5;
        for (long long b = b_start; b <= b_end; b++) {
            const unsigned char* block = w + b * 18;
            unsigned short dh = (unsigned short)block[0] | ((unsigned short)block[1] << 8);
            float d = f16_to_f32(dh);
            const unsigned char* qs = block + 2;
            long long block_base = b << 5;
            int n_begin = (row_start > block_base) ? (int)(row_start - block_base) : 0;
            int n_end = (row_end < block_base + 32) ? (int)(row_end - block_base) : 32;
            int j = n_begin + lane;
            if (j < n_end) {
                int q = ((j & 1) == 0) ? (qs[j >> 1] & 0x0f) : (qs[j >> 1] >> 4);
                acc += (d * (float)(q - 8)) * x[(int)(block_base + j - row_start)];
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) out[i] = acc;
}
"#
            )
        })?;
        let stream = self.ctx.default_stream();
        let cfg = warp4_launch_cfg(rows);
        let mut launch = stream.launch_builder(&f);
        launch.arg(w);
        launch.arg(x);
        launch.arg(out);
        let r = rows as i32;
        let c = cols as i32;
        launch.arg(&r);
        launch.arg(&c);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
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
        let mut d_out = self
            .ctx
            .default_stream()
            .alloc_zeros::<f32>(rows)
            .map_err(CudaError::from)?;
        self.matvec_q4_0_dev_into(w, x, &mut d_out, rows, cols)?;
        Ok(d_out)
    }

    /// Device-resident Q6_K matvec into `out`, supporting aligned and straddling rows.
    pub fn matvec_q6_k_dev_into(
        &self,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        validate_quant_shape("matvec_q6_k", w.len(), x.len(), rows, cols, 256, 210)?;
        if out.len() != rows {
            return Err(CudaError::InvalidInput(format!(
                "matvec_q6_k out length {} != rows {rows}",
                out.len()
            )));
        }
        let f = self.load_fn_cached("matvec_q6k_w", "matvec_q6k_w", || {
            format!(
                "{F16_TO_F32_DEVICE_FN}\n{}",
                r#"
extern "C" __global__ void matvec_q6k_w(const unsigned char* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int rows, int cols) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * 4 + warp_id;
    if (i >= rows) return;
    long long row_start = (long long)i * (long long)cols;
    long long row_end = row_start + (long long)cols;
    long long b_start = row_start >> 8;
    long long b_end = (row_end - 1) >> 8;
    float acc = 0.0f;
    for (long long b = b_start; b <= b_end; b++) {
        const unsigned char* block = w + b * 210;
        const unsigned char* ql = block;
        const unsigned char* qh = block + 128;
        const signed char* sc = (const signed char*)(block + 192);
        float d = 0.0f;
        if (lane == 0) {
            unsigned short dh = (unsigned short)block[208] | ((unsigned short)block[209] << 8);
            d = f16_to_f32(dh);
        }
        d = __shfl_sync(0xffffffffu, d, 0);
        long long block_base = b << 8;
        int n_begin = (row_start > block_base) ? (int)(row_start - block_base) : 0;
        int n_end = (row_end < block_base + 256) ? (int)(row_end - block_base) : 256;
        for (int n = n_begin + lane; n < n_end; n += 32) {
            int half = n >> 7;
            int q_lane = (n & 127) >> 5;
            int l = n & 31;
            int low, high_shift, scale_delta;
            if (q_lane == 0) { low = ql[64 * half + l] & 0x0f; high_shift = 0; scale_delta = 0; }
            else if (q_lane == 1) { low = ql[64 * half + 32 + l] & 0x0f; high_shift = 2; scale_delta = 2; }
            else if (q_lane == 2) { low = ql[64 * half + l] >> 4; high_shift = 4; scale_delta = 4; }
            else { low = ql[64 * half + 32 + l] >> 4; high_shift = 6; scale_delta = 6; }
            int qh_idx = 32 * half + l;
            int high = (qh[qh_idx] >> high_shift) & 0x03;
            int q = (low | (high << 4)) - 32;
            int scale_idx = 8 * half + (l >> 4) + scale_delta;
            float scale = (float)sc[scale_idx];
            float wval = d * scale * (float)q;
            acc += wval * x[(int)(block_base + n - row_start)];
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) out[i] = acc;
}
"#
            )
        })?;
        let stream = &self.stream;
        let cfg = warp4_launch_cfg(rows);
        let mut launch = stream.launch_builder(&f);
        launch.arg(w);
        launch.arg(x);
        launch.arg(out);
        let r = rows as i32;
        let c = cols as i32;
        launch.arg(&r);
        launch.arg(&c);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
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
        let mut d_out = self
            .ctx
            .default_stream()
            .alloc_zeros::<f32>(rows)
            .map_err(CudaError::from)?;
        self.matvec_q6_k_dev_into(w, x, &mut d_out, rows, cols)?;
        Ok(d_out)
    }

    /// Device-resident RMSNorm into `out`: `out = x / sqrt(mean(x^2) + eps) * w`.
    pub fn rmsnorm_dev_into(
        &self,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        eps: f32,
        n: usize,
    ) -> Result<(), CudaError> {
        if n == 0 || x.len() != n || w.len() != n || out.len() != n {
            return Err(CudaError::InvalidInput(format!(
                "rmsnorm_dev shape mismatch: x={}, w={}, out={}, n={n}",
                x.len(),
                w.len(),
                out.len()
            )));
        }
        let f = self.load_fn_cached("rmsnorm_d_w", "rmsnorm_d_w", || {
            r#"
extern "C" __global__ void rmsnorm_d_w(const float* __restrict__ xin, const float* __restrict__ w, float* __restrict__ xout, int n, float eps) {
    __shared__ float warp_sums[8];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    float local = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = xin[i];
        local += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        local += __shfl_down_sync(0xffffffffu, local, off);
    }
    if (lane == 0) warp_sums[warp_id] = local;
    __syncthreads();
    float total = 0.0f;
    if (warp_id == 0) {
        total = (lane < (blockDim.x >> 5)) ? warp_sums[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, off);
        }
        if (lane == 0) warp_sums[0] = rsqrtf(total / (float)n + eps);
    }
    __syncthreads();
    float scale = warp_sums[0];
    for (int i = tid; i < n; i += blockDim.x) {
        xout[i] = (xin[i] * scale) * w[i];
    }
}
"#
            .to_owned()
        })?;
        let stream = self.ctx.default_stream();
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&f);
        launch.arg(x);
        launch.arg(w);
        launch.arg(out);
        let ni = n as i32;
        launch.arg(&ni);
        launch.arg(&eps);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Device-resident RMSNorm: returns `x / sqrt(mean(x^2) + eps) * w`.
    pub fn rmsnorm_dev(
        &self,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        eps: f32,
        n: usize,
    ) -> Result<CudaSlice<f32>, CudaError> {
        if n == 0 {
            return Err(CudaError::InvalidInput("rmsnorm_dev n must be > 0".into()));
        }
        let mut d_out = self
            .ctx
            .default_stream()
            .alloc_zeros::<f32>(n)
            .map_err(CudaError::from)?;
        self.rmsnorm_dev_into(x, w, &mut d_out, eps, n)?;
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
        let f = self.load_fn_cached("head_rmsnorm_d_w", "head_rmsnorm_d_w", || {
            r#"
extern "C" __global__ void head_rmsnorm_d_w(float* __restrict__ data, const float* __restrict__ w, int heads, int head_dim, float eps) {
    int h = blockIdx.x;
    if (h >= heads) return;
    __shared__ float warp_sums[4];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    float* row = data + h * head_dim;
    float local = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float v = row[i];
        local += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        local += __shfl_down_sync(0xffffffffu, local, off);
    }
    if (lane == 0) warp_sums[warp_id] = local;
    __syncthreads();
    if (warp_id == 0) {
        float tot = (lane < 4) ? warp_sums[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_down_sync(0xffffffffu, tot, off);
        }
        if (lane == 0) warp_sums[0] = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();
    float scale = warp_sums[0];
    for (int i = tid; i < head_dim; i += blockDim.x) {
        row[i] = (row[i] * scale) * w[i];
    }
}
"#
            .to_owned()
        })?;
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
        let f = if neox {
            self.load_fn_cached("rope_neox_d", "rope_neox", || {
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
                .to_owned()
            })?
        } else {
            self.load_fn_cached("rope_inter_d", "rope_interleaved", || {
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
                .to_owned()
            })?
        };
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
        let f = self.load_fn_cached("silu_d", "silu_d", || {
            r#"
extern "C" __global__ void silu_d(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
}
"#
            .to_owned()
        })?;
        let stream = self.ctx.default_stream();
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut launch = stream.launch_builder(&f);
        launch.arg(x);
        let ni = n as i32;
        launch.arg(&ni);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Device-resident SwiGLU activation into `out`: `out[i] = silu(gate[i]) * up[i]`.
    pub fn swiglu_dev_into(
        &self,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<(), CudaError> {
        if n == 0 || gate.len() != n || up.len() != n || out.len() != n {
            return Err(CudaError::InvalidInput(format!(
                "swiglu_dev length mismatch: gate={}, up={}, out={}, n={n}",
                gate.len(),
                up.len(),
                out.len()
            )));
        }
        let f = self.load_fn_cached("swiglu_d", "swiglu_d", || {
            r#"
extern "C" __global__ void swiglu_d(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}
"#
            .to_owned()
        })?;
        let stream = self.ctx.default_stream();
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut launch = stream.launch_builder(&f);
        launch.arg(gate);
        launch.arg(up);
        launch.arg(out);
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
        if n == 0 {
            return Err(CudaError::InvalidInput("swiglu_dev n must be > 0".into()));
        }
        let mut d_out = self
            .ctx
            .default_stream()
            .alloc_zeros::<f32>(n)
            .map_err(CudaError::from)?;
        self.swiglu_dev_into(gate, up, &mut d_out, n)?;
        Ok(d_out)
    }

    /// Device-resident GeGLU-tanh activation into `out` for Gemma 3.
    pub fn geglu_tanh_dev_into(
        &self,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<(), CudaError> {
        if n == 0 || gate.len() != n || up.len() != n || out.len() != n {
            return Err(CudaError::InvalidInput(format!(
                "geglu_tanh_dev length mismatch: gate={}, up={}, out={}, n={n}",
                gate.len(),
                up.len(),
                out.len()
            )));
        }
        let f = self.load_fn_cached("geglu_tanh_d", "geglu_tanh_d", || {
            r#"
extern "C" __global__ void geglu_tanh_d(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        double inner = 0.7978845608028654 * (double)(g + 0.044715f * g * g * g);
        float gelu = 0.5f * g * (1.0f + (float)tanh(inner));
        out[i] = gelu * up[i];
    }
}
"#
            .to_owned()
        })?;
        let stream = self.ctx.default_stream();
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut launch = stream.launch_builder(&f);
        launch.arg(gate);
        launch.arg(up);
        launch.arg(out);
        let ni = n as i32;
        launch.arg(&ni);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Device-resident GeGLU-tanh activation for Gemma 3:
    /// `out[i] = gelu_tanh(gate[i]) * up[i]`.
    pub fn geglu_tanh_dev(
        &self,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        n: usize,
    ) -> Result<CudaSlice<f32>, CudaError> {
        if n == 0 {
            return Err(CudaError::InvalidInput(
                "geglu_tanh_dev n must be > 0".into(),
            ));
        }
        let mut d_out = self
            .ctx
            .default_stream()
            .alloc_zeros::<f32>(n)
            .map_err(CudaError::from)?;
        self.geglu_tanh_dev_into(gate, up, &mut d_out, n)?;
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
        let f = self.load_fn_cached("vadd", "vadd", || {
            r#"
extern "C" __global__ void vadd(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}
"#
            .to_owned()
        })?;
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
        let f = self.load_fn_cached("add_assign_d", "add_assign_d", || {
            r#"
extern "C" __global__ void add_assign_d(float* dst, const float* rhs, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += rhs[i];
}
"#
            .to_owned()
        })?;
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
        let f = self.load_fn_cached("scale_d", "scale_d", || {
            r#"
extern "C" __global__ void scale_d(float* x, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= scale;
}
"#
            .to_owned()
        })?;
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
        let f = self.load_fn_cached("kv_write_d", "kv_write_d", || {
            r#"
extern "C" __global__ void kv_write_d(float* cache, const float* src, long long offset, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) cache[offset + i] = src[i];
}
"#
            .to_owned()
        })?;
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

    /// Device-resident sliding-window multi-head attention into `out` over `[start_pos, seq_len)`.
    ///
    /// Uses one warp (32 lanes) per head with 2-pass numerically stable softmax and
    /// zero device `malloc`.
    // Mirrors the multi-head attention kernel's explicit geometry parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_window_dev_into(
        &self,
        q: &CudaSlice<f32>,
        keys: &CudaSlice<f32>,
        values: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        seq_len: usize,
        scale: f32,
    ) -> Result<(), CudaError> {
        self.attention_window_ring_dev_into(
            q,
            keys,
            values,
            out,
            num_heads,
            num_kv_heads,
            head_dim,
            start_pos,
            seq_len,
            0,
            scale,
        )
    }

    /// Sliding-window attention with optional ring-buffer KV capacity (`kv_capacity > 0`
    /// wraps token positions `t` via `t % kv_capacity` for constant-VRAM long-context decode).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_window_ring_dev_into(
        &self,
        q: &CudaSlice<f32>,
        keys: &CudaSlice<f32>,
        values: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        seq_len: usize,
        kv_capacity: usize,
        scale: f32,
    ) -> Result<(), CudaError> {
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
        let effective_slots = if kv_capacity > 0 {
            if seq_len - start_pos > kv_capacity {
                return Err(CudaError::InvalidInput(format!(
                    "attention_window_ring_dev window {start_pos}..{seq_len} exceeds kv_capacity {kv_capacity}"
                )));
            }
            seq_len.min(kv_capacity)
        } else {
            seq_len
        };
        let kv_needed = effective_slots.checked_mul(kv_step).ok_or_else(|| {
            CudaError::InvalidInput("attention_window_dev kv size overflow".to_owned())
        })?;
        if q.len() != out_size
            || out.len() != out_size
            || keys.len() < kv_needed
            || values.len() < kv_needed
        {
            return Err(CudaError::InvalidInput(format!(
                "attention_window_dev buffer mismatch: q={} out={} (need {out_size}), k={} (need >={kv_needed}), v={} (need >={kv_needed})",
                q.len(),
                out.len(),
                keys.len(),
                values.len()
            )));
        }
        let f = self.load_fn_cached("attn_window_ring_d_w", "attn_window_ring_d_w", || {
            r#"
extern "C" __global__ void attn_window_ring_d_w(
    const float* __restrict__ q, const float* __restrict__ K, const float* __restrict__ V, float* __restrict__ out,
    int num_heads, int num_kv_heads, int head_dim, int start_pos, int seq_len, int kv_capacity, float scale) {
    int h = blockIdx.x;
    if (h >= num_heads) return;
    int lane = threadIdx.x & 31;
    int kv_head = h / (num_heads / num_kv_heads);
    int hd = head_dim;
    long long kv_stride = (long long)num_kv_heads * (long long)hd;
    const float* qh = q + (long long)h * (long long)hd;
    float* outh = out + (long long)h * (long long)hd;

    // Pass 1: find maximum logit over [start_pos, seq_len).
    float maxs = -3.402823466e+38f;
    for (int t = start_pos; t < seq_len; t++) {
        int slot = (kv_capacity > 0) ? (t % kv_capacity) : t;
        float s = 0.0f;
        long long kbase = (long long)slot * kv_stride + (long long)kv_head * (long long)hd;
        for (int d = lane; d < hd; d += 32) {
            s += qh[d] * K[kbase + d];
        }
        for (int off = 16; off > 0; off >>= 1) {
            s += __shfl_down_sync(0xffffffffu, s, off);
        }
        s = __shfl_sync(0xffffffffu, s, 0) * scale;
        if (s > maxs) maxs = s;
    }

    // Pass 2: online accumulation of exp(s - maxs) and weighted V.
    for (int d = lane; d < hd; d += 32) outh[d] = 0.0f;
    float sum = 0.0f;
    for (int t = start_pos; t < seq_len; t++) {
        int slot = (kv_capacity > 0) ? (t % kv_capacity) : t;
        float s = 0.0f;
        long long base = (long long)slot * kv_stride + (long long)kv_head * (long long)hd;
        for (int d = lane; d < hd; d += 32) {
            s += qh[d] * K[base + d];
        }
        for (int off = 16; off > 0; off >>= 1) {
            s += __shfl_down_sync(0xffffffffu, s, off);
        }
        s = __shfl_sync(0xffffffffu, s, 0);
        float w = expf(s * scale - maxs);
        sum += w;
        for (int d = lane; d < hd; d += 32) {
            outh[d] += w * V[base + d];
        }
    }
    float inv_sum = 1.0f / sum;
    for (int d = lane; d < hd; d += 32) {
        outh[d] *= inv_sum;
    }
}
"#
            .to_owned()
        })?;
        let stream = self.ctx.default_stream();
        let cfg = LaunchConfig {
            grid_dim: (num_heads as u32, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&f);
        launch.arg(q);
        launch.arg(keys);
        launch.arg(values);
        launch.arg(out);
        let nh = num_heads as i32;
        let nkh = num_kv_heads as i32;
        let hd = head_dim as i32;
        let sp = start_pos as i32;
        let sl = seq_len as i32;
        let cap = kv_capacity as i32;
        launch.arg(&nh);
        launch.arg(&nkh);
        launch.arg(&hd);
        launch.arg(&sp);
        launch.arg(&sl);
        launch.arg(&cap);
        launch.arg(&scale);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Device-resident sliding-window multi-head attention over `[start_pos, seq_len)`.
    ///
    /// Uses a 2-pass numerically stable softmax with zero device `malloc`.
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
        let out_size = checked_matvec_elems(num_heads, head_dim)?;
        let mut d_out = self
            .ctx
            .default_stream()
            .alloc_zeros::<f32>(out_size)
            .map_err(CudaError::from)?;
        self.attention_window_dev_into(
            q,
            keys,
            values,
            &mut d_out,
            num_heads,
            num_kv_heads,
            head_dim,
            start_pos,
            seq_len,
            scale,
        )?;
        Ok(d_out)
    }

    /// Device-resident argmax returning the lowest index achieving the maximum
    /// finite value in `x`, using pre-allocated 256-element scratch buffers so
    /// greedy decoding transfers only 8 bytes back to the host.
    ///
    /// # Errors
    ///
    /// Returns [`CudaError::InvalidInput`] for empty input, undersized scratch
    /// buffers, or non-finite logits.
    pub fn argmax_dev(
        &self,
        x: &CudaSlice<f32>,
        scratch_vals: &mut CudaSlice<f32>,
        scratch_idxs: &mut CudaSlice<u32>,
        n: usize,
    ) -> Result<u32, CudaError> {
        const BLOCKS_CAP: usize = 256;
        if n == 0 || x.len() != n {
            return Err(CudaError::InvalidInput(format!(
                "argmax_dev length mismatch: x={}, n={n}",
                x.len()
            )));
        }
        if scratch_vals.len() < BLOCKS_CAP || scratch_idxs.len() < BLOCKS_CAP {
            return Err(CudaError::InvalidInput(format!(
                "argmax_dev scratch buffers must hold at least {BLOCKS_CAP} elements"
            )));
        }
        let f1 = self.load_fn_cached("argmax_s1", "argmax_stage1", || {
            r#"
extern "C" __global__ void argmax_stage1(const float* __restrict__ x, float* __restrict__ out_v, unsigned int* __restrict__ out_i, int n) {
    __shared__ float sv[256];
    __shared__ unsigned int si[256];
    int tid = threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float best_v = -3.402823466e+38f;
    unsigned int best_i = 0xffffffffu;
    int has_bad = 0;
    for (int idx = blockIdx.x * blockDim.x + tid; idx < n; idx += stride) {
        float v = x[idx];
        if (isnan(v) || isinf(v)) {
            has_bad = 1;
        } else if (best_i == 0xffffffffu || v > best_v || (v == best_v && (unsigned int)idx < best_i)) {
            best_v = v;
            best_i = (unsigned int)idx;
        }
    }
    sv[tid] = has_bad ? (0.0f / 0.0f) : best_v;
    si[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            float av = sv[tid];
            unsigned int ai = si[tid];
            float bv = sv[tid + s];
            unsigned int bi = si[tid + s];
            if (isnan(av) || isnan(bv)) {
                sv[tid] = 0.0f / 0.0f;
                si[tid] = 0u;
            } else if (ai == 0xffffffffu || (bi != 0xffffffffu && (bv > av || (bv == av && bi < ai)))) {
                sv[tid] = bv;
                si[tid] = bi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_v[blockIdx.x] = sv[0];
        out_i[blockIdx.x] = si[0];
    }
}
"#
            .to_owned()
        })?;
        let f2 = self.load_fn_cached("argmax_s2", "argmax_stage2", || {
            r#"
extern "C" __global__ void argmax_stage2(float* __restrict__ vals, unsigned int* __restrict__ idxs, int m) {
    __shared__ float sv[256];
    __shared__ unsigned int si[256];
    int tid = threadIdx.x;
    if (tid < m) {
        sv[tid] = vals[tid];
        si[tid] = idxs[tid];
    } else {
        sv[tid] = -3.402823466e+38f;
        si[tid] = 0xffffffffu;
    }
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            float av = sv[tid];
            unsigned int ai = si[tid];
            float bv = sv[tid + s];
            unsigned int bi = si[tid + s];
            if (isnan(av) || isnan(bv)) {
                sv[tid] = 0.0f / 0.0f;
                si[tid] = 0u;
            } else if (ai == 0xffffffffu || (bi != 0xffffffffu && (bv > av || (bv == av && bi < ai)))) {
                sv[tid] = bv;
                si[tid] = bi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        vals[0] = sv[0];
        idxs[0] = si[0];
    }
}
"#
            .to_owned()
        })?;
        let stream = self.ctx.default_stream();
        let num_blocks = n.div_ceil(256).min(BLOCKS_CAP);
        let cfg1 = LaunchConfig {
            grid_dim: (num_blocks as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut l1 = stream.launch_builder(&f1);
        l1.arg(x);
        l1.arg(&mut *scratch_vals);
        l1.arg(&mut *scratch_idxs);
        let ni = n as i32;
        l1.arg(&ni);
        unsafe { l1.launch(cfg1) }.map_err(CudaError::from)?;

        if num_blocks > 1 {
            let cfg2 = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut l2 = stream.launch_builder(&f2);
            l2.arg(&mut *scratch_vals);
            l2.arg(&mut *scratch_idxs);
            let mi = num_blocks as i32;
            l2.arg(&mi);
            unsafe { l2.launch(cfg2) }.map_err(CudaError::from)?;
        }

        let mut best_v = [0.0f32; 1];
        let mut best_i = [0u32; 1];
        stream
            .memcpy_dtoh(&scratch_vals.slice(0..1), &mut best_v)
            .map_err(CudaError::from)?;
        stream
            .memcpy_dtoh(&scratch_idxs.slice(0..1), &mut best_i)
            .map_err(CudaError::from)?;
        if !best_v[0].is_finite() {
            return Err(CudaError::InvalidInput(
                "argmax_dev encountered non-finite logit".to_owned(),
            ));
        }
        Ok(best_i[0])
    }

    /// Persistent grouped GEMM for Mixture-of-Experts (`P9-02`): executes `k = expert_ids.len()`
    /// selected expert projections `out[g] = experts_w[expert_ids[g]] @ x` in a single kernel
    /// launch (`grid_dim.y = k`), where each expert matrix has shape `[rows, cols]`.
    #[allow(clippy::too_many_arguments)]
    pub fn grouped_gemm_f32_dev_into(
        &self,
        experts_w: &CudaSlice<f32>,
        expert_ids: &CudaSlice<u32>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        num_experts: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        let k = expert_ids.len();
        if k == 0 || num_experts == 0 || rows == 0 || cols == 0 {
            return Err(CudaError::InvalidInput(
                "grouped_gemm_f32 dimensions and expert count must be non-zero".to_owned(),
            ));
        }
        let expected_w = num_experts
            .checked_mul(rows)
            .and_then(|v| v.checked_mul(cols))
            .ok_or_else(|| {
                CudaError::InvalidInput("grouped_gemm weight size overflow".to_owned())
            })?;
        if experts_w.len() != expected_w || x.len() != cols || out.len() != k * rows {
            return Err(CudaError::InvalidInput(format!(
                "grouped_gemm_f32 shape mismatch: w={} (expected {expected_w}), x={} (expected {cols}), out={} (expected {})",
                experts_w.len(),
                x.len(),
                out.len(),
                k * rows
            )));
        }
        let f = self.load_fn_cached("grouped_gemm_f32", "grouped_gemm_f32", || {
            r#"
extern "C" __global__ void grouped_gemm_f32(
    const float* __restrict__ experts_w,
    const unsigned int* __restrict__ expert_ids,
    const float* __restrict__ x,
    float* __restrict__ out,
    int num_experts,
    int rows,
    int cols
) {
    int g = blockIdx.y;
    unsigned int eid = expert_ids[g];
    if (eid >= (unsigned int)num_experts) return;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * 4 + warp_id;
    if (i >= rows) return;
    long long expert_stride = (long long)rows * (long long)cols;
    long long base = (long long)eid * expert_stride + (long long)i * (long long)cols;
    float acc = 0.0f;
    for (int j = lane; j < cols; j += 32) {
        acc += experts_w[base + j] * x[j];
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        out[(long long)g * (long long)rows + i] = acc;
    }
}
"#
            .to_owned()
        })?;
        let mut cfg = warp4_launch_cfg(rows);
        cfg.grid_dim.1 = k as u32;
        let mut launch = self.stream.launch_builder(&f);
        launch.arg(experts_w);
        launch.arg(expert_ids);
        launch.arg(x);
        launch.arg(out);
        let ne = num_experts as i32;
        let r = rows as i32;
        let c = cols as i32;
        launch.arg(&ne);
        launch.arg(&r);
        launch.arg(&c);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Batched F32 matmul for prefill (`1 <= batch <= MAX_PREFILL_BATCH`):
    /// `out[t] = W @ x[t]` for `t in 0..batch`, reading `W` from VRAM once.
    pub fn matmul_f32_dev_into(
        &self,
        w: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        let total = checked_matvec_elems(rows, cols)?;
        validate_batch_io("matmul_f32", batch, rows, cols, x.len(), out.len())?;
        if w.len() != total {
            return Err(CudaError::InvalidInput(format!(
                "matmul_f32 weight length {} != {total}",
                w.len()
            )));
        }
        let f = self.load_fn_cached("mm_f32_w8", "mm_f32_w8", || {
            r#"
extern "C" __global__ void mm_f32_w8(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int batch, int rows, int cols) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * 4 + warp_id;
    if (i >= rows) return;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    long long base = (long long)i * (long long)cols;
    for (int j = lane; j < cols; j += 32) {
        float wv = w[base + j];
        a0 += wv * x[j];
        if (batch > 1) a1 += wv * x[cols + j];
        if (batch > 2) a2 += wv * x[2 * cols + j];
        if (batch > 3) a3 += wv * x[3 * cols + j];
        if (batch > 4) a4 += wv * x[4 * cols + j];
        if (batch > 5) a5 += wv * x[5 * cols + j];
        if (batch > 6) a6 += wv * x[6 * cols + j];
        if (batch > 7) a7 += wv * x[7 * cols + j];
    }
    #define REDUCE_WRITE(v, idx) do { \
        if (batch > (idx)) { \
            float r = (v); \
            for (int off = 16; off > 0; off >>= 1) r += __shfl_down_sync(0xffffffffu, r, off); \
            if (lane == 0) out[(idx) * rows + i] = r; \
        } \
    } while (0)
    REDUCE_WRITE(a0, 0); REDUCE_WRITE(a1, 1); REDUCE_WRITE(a2, 2); REDUCE_WRITE(a3, 3);
    REDUCE_WRITE(a4, 4); REDUCE_WRITE(a5, 5); REDUCE_WRITE(a6, 6); REDUCE_WRITE(a7, 7);
    #undef REDUCE_WRITE
}
"#
            .to_owned()
        })?;
        let cfg = warp4_launch_cfg(rows);
        let mut launch = self.stream.launch_builder(&f);
        launch.arg(w);
        launch.arg(x);
        launch.arg(out);
        let b = batch as i32;
        let r = rows as i32;
        let c = cols as i32;
        launch.arg(&b);
        launch.arg(&r);
        launch.arg(&c);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Batched F16 matmul for prefill (`1 <= batch <= MAX_PREFILL_BATCH`).
    pub fn matmul_f16_dev_into(
        &self,
        w: &CudaSlice<u16>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        let total = checked_matvec_elems(rows, cols)?;
        validate_batch_io("matmul_f16", batch, rows, cols, x.len(), out.len())?;
        if w.len() != total {
            return Err(CudaError::InvalidInput(format!(
                "matmul_f16 weight length {} != {total}",
                w.len()
            )));
        }
        let f = self.load_fn_cached("mm_f16_w", "mm_f16_w", || {
            format!(
                "{F16_TO_F32_DEVICE_FN}\n{}",
                r#"
extern "C" __global__ void mm_f16_w(const unsigned short* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int batch, int rows, int cols) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * 4 + warp_id;
    if (i >= rows) return;
    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; t++) acc[t] = 0.0f;
    long long base = (long long)i * (long long)cols;
    for (int j = lane; j < cols; j += 32) {
        float wv = f16_to_f32(w[base + j]);
        for (int t = 0; t < batch; t++) {
            acc[t] += wv * x[t * cols + j];
        }
    }
    for (int t = 0; t < batch; t++) {
        float a = acc[t];
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, off);
        }
        if (lane == 0) out[t * rows + i] = a;
    }
}
"#
            )
        })?;
        let cfg = warp4_launch_cfg(rows);
        let mut launch = self.stream.launch_builder(&f);
        launch.arg(w);
        launch.arg(x);
        launch.arg(out);
        let b = batch as i32;
        let r = rows as i32;
        let c = cols as i32;
        launch.arg(&b);
        launch.arg(&r);
        launch.arg(&c);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Batched BF16 matmul for prefill (`1 <= batch <= MAX_PREFILL_BATCH`).
    pub fn matmul_bf16_dev_into(
        &self,
        w: &CudaSlice<u16>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        let total = checked_matvec_elems(rows, cols)?;
        validate_batch_io("matmul_bf16", batch, rows, cols, x.len(), out.len())?;
        if w.len() != total {
            return Err(CudaError::InvalidInput(format!(
                "matmul_bf16 weight length {} != {total}",
                w.len()
            )));
        }
        let f = self.load_fn_cached("mm_bf16_w", "mm_bf16_w", || {
            r#"
extern "C" __global__ void mm_bf16_w(const unsigned short* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int batch, int rows, int cols) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * 4 + warp_id;
    if (i >= rows) return;
    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; t++) acc[t] = 0.0f;
    long long base = (long long)i * (long long)cols;
    for (int j = lane; j < cols; j += 32) {
        float wv = __uint_as_float((unsigned int)w[base + j] << 16);
        for (int t = 0; t < batch; t++) {
            acc[t] += wv * x[t * cols + j];
        }
    }
    for (int t = 0; t < batch; t++) {
        float a = acc[t];
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, off);
        }
        if (lane == 0) out[t * rows + i] = a;
    }
}
"#
            .to_owned()
        })?;
        let cfg = warp4_launch_cfg(rows);
        let mut launch = self.stream.launch_builder(&f);
        launch.arg(w);
        launch.arg(x);
        launch.arg(out);
        let b = batch as i32;
        let r = rows as i32;
        let c = cols as i32;
        launch.arg(&b);
        launch.arg(&r);
        launch.arg(&c);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Batched Q5_K matmul for prefill (`1 <= batch <= MAX_PREFILL_BATCH`).
    pub fn matmul_q5_k_dev_into(
        &self,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        validate_quant_weight("matmul_q5_k", w.len(), rows, cols, 256, 176)?;
        validate_batch_io("matmul_q5_k", batch, rows, cols, x.len(), out.len())?;
        let f = self.load_fn_cached("mm_q5k_w", "mm_q5k_w", || {
            format!(
                "{F16_TO_F32_DEVICE_FN}\n{}",
                r#"
extern "C" __global__ void mm_q5k_w(const unsigned char* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int batch, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    int blocks_per_row = (cols + 255) / 256;
    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; t++) acc[t] = 0.0f;
    for (int b = 0; b < blocks_per_row; b++) {
        const unsigned char* block = w + ((long long)i * blocks_per_row + b) * 176;
        unsigned short dh = (unsigned short)block[0] | ((unsigned short)block[1] << 8);
        unsigned short dmh = (unsigned short)block[2] | ((unsigned short)block[3] << 8);
        float d = f16_to_f32(dh);
        float dmin = f16_to_f32(dmh);
        const unsigned char* packed = block + 4;
        const unsigned char* qh = block + 16;
        const unsigned char* qs = block + 48;
        int base = b * 256;
        for (int n = 0; n < 256; n++) {
            int col = base + n;
            if (col >= cols) break;
            int half = n / 64;
            int l = n % 32;
            unsigned char bit = (unsigned char)(1u << (2 * half + (n % 64) / 32));
            unsigned char high = (qh[l] & bit) != 0 ? 16 : 0;
            unsigned char byte = qs[32 * half + l];
            unsigned char q = ((n % 64) < 32) ? (byte & 0x0f) : (byte >> 4);
            q += high;
            int j = n / 32;
            unsigned char sc, m;
            if (j < 4) {
                sc = packed[j] & 0x3f;
                m = packed[j + 4] & 0x3f;
            } else {
                sc = (packed[j + 4] & 0x0f) | ((packed[j - 4] >> 6) << 4);
                m = (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4);
            }
            float wval = (d * (float)sc) * (float)q - (dmin * (float)m);
            for (int t = 0; t < batch; t++) {
                acc[t] += wval * x[t * cols + col];
            }
        }
    }
    for (int t = 0; t < batch; t++) {
        out[t * rows + i] = acc[t];
    }
}
"#
            )
        })?;
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: ((rows as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&f);
        launch.arg(w);
        launch.arg(x);
        launch.arg(out);
        let b = batch as i32;
        let r = rows as i32;
        let c = cols as i32;
        launch.arg(&b);
        launch.arg(&r);
        launch.arg(&c);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Device-resident Q2_K matvec into a pre-allocated output buffer (84 bytes per 256 values).
    pub fn matvec_q2_k_dev_into(
        &self,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        validate_quant_weight("matvec_q2_k", w.len(), rows, cols, 256, 84)?;
        if x.len() != cols || out.len() != rows {
            return Err(CudaError::InvalidInput(format!(
                "matvec_q2_k shape mismatch: x={}, out={}, expected cols={cols}, rows={rows}",
                x.len(),
                out.len()
            )));
        }
        let f = self.load_fn_cached("mv_q2k_w", "mv_q2k_w", || {
            format!(
                "{F16_TO_F32_DEVICE_FN}\n{}",
                r#"
extern "C" __global__ void mv_q2k_w(const unsigned char* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    int blocks_per_row = (cols + 255) / 256;
    float acc = 0.0f;
    for (int b = 0; b < blocks_per_row; b++) {
        const unsigned char* block = w + ((long long)i * blocks_per_row + b) * 84;
        const unsigned char* scales = block;
        const unsigned char* qs = block + 16;
        unsigned short dh = (unsigned short)block[80] | ((unsigned short)block[81] << 8);
        unsigned short dmh = (unsigned short)block[82] | ((unsigned short)block[83] << 8);
        float d = f16_to_f32(dh);
        float dmin = f16_to_f32(dmh);
        int base = b * 256;
        for (int n = 0; n < 256; n++) {
            int col = base + n;
            if (col >= cols) break;
            unsigned char packed = scales[n / 16];
            float dl = d * (float)(packed & 0x0f);
            float ml = dmin * (float)(packed >> 4);
            int shift = 2 * ((n % 128) / 32);
            unsigned char q = (qs[32 * (n / 128) + (n % 32)] >> shift) & 0x03;
            acc += (dl * (float)q - ml) * x[col];
        }
    }
    out[i] = acc;
}
"#
            )
        })?;
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: ((rows as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&f);
        launch.arg(w);
        launch.arg(x);
        launch.arg(out);
        let r = rows as i32;
        let c = cols as i32;
        launch.arg(&r);
        launch.arg(&c);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Batched Q2_K matmul for prefill (`1 <= batch <= MAX_PREFILL_BATCH`).
    pub fn matmul_q2_k_dev_into(
        &self,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        validate_quant_weight("matmul_q2_k", w.len(), rows, cols, 256, 84)?;
        validate_batch_io("matmul_q2_k", batch, rows, cols, x.len(), out.len())?;
        let f = self.load_fn_cached("mm_q2k_w", "mm_q2k_w", || {
            format!(
                "{F16_TO_F32_DEVICE_FN}\n{}",
                r#"
extern "C" __global__ void mm_q2k_w(const unsigned char* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int batch, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    int blocks_per_row = (cols + 255) / 256;
    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; t++) acc[t] = 0.0f;
    for (int b = 0; b < blocks_per_row; b++) {
        const unsigned char* block = w + ((long long)i * blocks_per_row + b) * 84;
        const unsigned char* scales = block;
        const unsigned char* qs = block + 16;
        unsigned short dh = (unsigned short)block[80] | ((unsigned short)block[81] << 8);
        unsigned short dmh = (unsigned short)block[82] | ((unsigned short)block[83] << 8);
        float d = f16_to_f32(dh);
        float dmin = f16_to_f32(dmh);
        int base = b * 256;
        for (int n = 0; n < 256; n++) {
            int col = base + n;
            if (col >= cols) break;
            unsigned char packed = scales[n / 16];
            float dl = d * (float)(packed & 0x0f);
            float ml = dmin * (float)(packed >> 4);
            int shift = 2 * ((n % 128) / 32);
            unsigned char q = (qs[32 * (n / 128) + (n % 32)] >> shift) & 0x03;
            float wval = dl * (float)q - ml;
            for (int t = 0; t < batch; t++) {
                acc[t] += wval * x[t * cols + col];
            }
        }
    }
    for (int t = 0; t < batch; t++) {
        out[t * rows + i] = acc[t];
    }
}
"#
            )
        })?;
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: ((rows as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&f);
        launch.arg(w);
        launch.arg(x);
        launch.arg(out);
        let b = batch as i32;
        let r = rows as i32;
        let c = cols as i32;
        launch.arg(&b);
        launch.arg(&r);
        launch.arg(&c);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Device-resident Q3_K matvec into a pre-allocated output buffer (110 bytes per 256 values).
    pub fn matvec_q3_k_dev_into(
        &self,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        validate_quant_weight("matvec_q3_k", w.len(), rows, cols, 256, 110)?;
        if x.len() != cols || out.len() != rows {
            return Err(CudaError::InvalidInput(format!(
                "matvec_q3_k shape mismatch: x={}, out={}, expected cols={cols}, rows={rows}",
                x.len(),
                out.len()
            )));
        }
        let f = self.load_fn_cached("mv_q3k_w", "mv_q3k_w", || {
            format!(
                "{F16_TO_F32_DEVICE_FN}\n{}",
                r#"
extern "C" __global__ void mv_q3k_w(const unsigned char* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    int blocks_per_row = (cols + 255) / 256;
    float acc = 0.0f;
    for (int b = 0; b < blocks_per_row; b++) {
        const unsigned char* block = w + ((long long)i * blocks_per_row + b) * 110;
        const unsigned char* hmask = block;
        const unsigned char* qs = block + 32;
        const unsigned char* packed = block + 96;
        int scales[16];
        for (int k = 0; k < 4; k++) {
            scales[k]      = (int)((packed[k] & 0x0f) | ((packed[8 + k] & 0x03) << 4)) - 32;
            scales[4 + k]  = (int)((packed[4 + k] & 0x0f) | (((packed[8 + k] >> 2) & 0x03) << 4)) - 32;
            scales[8 + k]  = (int)(((packed[k] >> 4) & 0x0f) | (((packed[8 + k] >> 4) & 0x03) << 4)) - 32;
            scales[12 + k] = (int)(((packed[4 + k] >> 4) & 0x0f) | (((packed[8 + k] >> 6) & 0x03) << 4)) - 32;
        }
        unsigned short dh = (unsigned short)block[108] | ((unsigned short)block[109] << 8);
        float d = f16_to_f32(dh);
        int base = b * 256;
        for (int n = 0; n < 256; n++) {
            int col = base + n;
            if (col >= cols) break;
            int half = n / 128;
            int shift = 2 * ((n % 128) / 32);
            int l = n % 32;
            int low = (int)((qs[32 * half + l] >> shift) & 0x03);
            unsigned char mask = (unsigned char)(1u << (4 * half + (n % 128) / 32));
            int sign_adjust = (hmask[l] & mask) != 0 ? 0 : 4;
            float wval = d * (float)scales[n / 16] * (float)(low - sign_adjust);
            acc += wval * x[col];
        }
    }
    out[i] = acc;
}
"#
            )
        })?;
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: ((rows as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&f);
        launch.arg(w);
        launch.arg(x);
        launch.arg(out);
        let r = rows as i32;
        let c = cols as i32;
        launch.arg(&r);
        launch.arg(&c);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Batched Q3_K matmul for prefill (`1 <= batch <= MAX_PREFILL_BATCH`).
    pub fn matmul_q3_k_dev_into(
        &self,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        validate_quant_weight("matmul_q3_k", w.len(), rows, cols, 256, 110)?;
        validate_batch_io("matmul_q3_k", batch, rows, cols, x.len(), out.len())?;
        let f = self.load_fn_cached("mm_q3k_w", "mm_q3k_w", || {
            format!(
                "{F16_TO_F32_DEVICE_FN}\n{}",
                r#"
extern "C" __global__ void mm_q3k_w(const unsigned char* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int batch, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    int blocks_per_row = (cols + 255) / 256;
    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; t++) acc[t] = 0.0f;
    for (int b = 0; b < blocks_per_row; b++) {
        const unsigned char* block = w + ((long long)i * blocks_per_row + b) * 110;
        const unsigned char* hmask = block;
        const unsigned char* qs = block + 32;
        const unsigned char* packed = block + 96;
        int scales[16];
        for (int k = 0; k < 4; k++) {
            scales[k]      = (int)((packed[k] & 0x0f) | ((packed[8 + k] & 0x03) << 4)) - 32;
            scales[4 + k]  = (int)((packed[4 + k] & 0x0f) | (((packed[8 + k] >> 2) & 0x03) << 4)) - 32;
            scales[8 + k]  = (int)(((packed[k] >> 4) & 0x0f) | (((packed[8 + k] >> 4) & 0x03) << 4)) - 32;
            scales[12 + k] = (int)(((packed[4 + k] >> 4) & 0x0f) | (((packed[8 + k] >> 6) & 0x03) << 4)) - 32;
        }
        unsigned short dh = (unsigned short)block[108] | ((unsigned short)block[109] << 8);
        float d = f16_to_f32(dh);
        int base = b * 256;
        for (int n = 0; n < 256; n++) {
            int col = base + n;
            if (col >= cols) break;
            int half = n / 128;
            int shift = 2 * ((n % 128) / 32);
            int l = n % 32;
            int low = (int)((qs[32 * half + l] >> shift) & 0x03);
            unsigned char mask = (unsigned char)(1u << (4 * half + (n % 128) / 32));
            int sign_adjust = (hmask[l] & mask) != 0 ? 0 : 4;
            float wval = d * (float)scales[n / 16] * (float)(low - sign_adjust);
            for (int t = 0; t < batch; t++) {
                acc[t] += wval * x[t * cols + col];
            }
        }
    }
    for (int t = 0; t < batch; t++) {
        out[t * rows + i] = acc[t];
    }
}
"#
            )
        })?;
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: ((rows as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&f);
        launch.arg(w);
        launch.arg(x);
        launch.arg(out);
        let b = batch as i32;
        let r = rows as i32;
        let c = cols as i32;
        launch.arg(&b);
        launch.arg(&r);
        launch.arg(&c);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Batched Q4_K matmul for prefill (`1 <= batch <= MAX_PREFILL_BATCH`).
    pub fn matmul_q4_k_dev_into(
        &self,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        validate_quant_weight("matmul_q4_k", w.len(), rows, cols, 256, 144)?;
        validate_batch_io("matmul_q4_k", batch, rows, cols, x.len(), out.len())?;
        let f = self.load_fn_cached("mm_q4k_w8", "mm_q4k_w8", || {
            format!(
                "{F16_TO_F32_DEVICE_FN}\n{}",
                r#"
extern "C" __global__ void mm_q4k_w8(const unsigned char* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int batch, int rows, int cols) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * 4 + warp_id;
    if (i >= rows) return;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    long long row_start = (long long)i * (long long)cols;
    long long row_end = row_start + (long long)cols;
    long long b_start = row_start >> 8;
    long long b_end = (row_end - 1) >> 8;
    for (long long b = b_start; b <= b_end; b++) {
        const unsigned char* block = w + b * 144;
        float d = 0.0f, dmin = 0.0f;
        if (lane == 0) {
            unsigned short dh = (unsigned short)block[0] | ((unsigned short)block[1] << 8);
            unsigned short dmh = (unsigned short)block[2] | ((unsigned short)block[3] << 8);
            d = f16_to_f32(dh);
            dmin = f16_to_f32(dmh);
        }
        d = __shfl_sync(0xffffffffu, d, 0);
        dmin = __shfl_sync(0xffffffffu, dmin, 0);
        const unsigned char* packed = block + 4;
        const unsigned char* qs = block + 16;
        long long block_base = b << 8;
        int n_begin = (row_start > block_base) ? (int)(row_start - block_base) : 0;
        int n_end = (row_end < block_base + 256) ? (int)(row_end - block_base) : 256;
        for (int n = n_begin + lane; n < n_end; n += 32) {
            int gi = n >> 5;
            unsigned char sc, m;
            if (gi < 4) {
                sc = packed[gi] & 0x3f;
                m = packed[gi + 4] & 0x3f;
            } else {
                sc = (packed[gi + 4] & 0x0f) | ((packed[gi - 4] >> 6) << 4);
                m = (packed[gi + 4] >> 4) | ((packed[gi] >> 6) << 4);
            }
            unsigned char byte = qs[32 * (n >> 6) + (n & 31)];
            int q = ((n & 63) < 32) ? (byte & 0x0f) : (byte >> 4);
            float wval = d * (float)sc * (float)q - dmin * (float)m;
            int col = (int)(block_base + n - row_start);
            a0 += wval * x[col];
            if (batch > 1) a1 += wval * x[cols + col];
            if (batch > 2) a2 += wval * x[2 * cols + col];
            if (batch > 3) a3 += wval * x[3 * cols + col];
            if (batch > 4) a4 += wval * x[4 * cols + col];
            if (batch > 5) a5 += wval * x[5 * cols + col];
            if (batch > 6) a6 += wval * x[6 * cols + col];
            if (batch > 7) a7 += wval * x[7 * cols + col];
        }
    }
    #define REDUCE_WRITE(v, idx) do { \
        if (batch > (idx)) { \
            float r = (v); \
            for (int off = 16; off > 0; off >>= 1) r += __shfl_down_sync(0xffffffffu, r, off); \
            if (lane == 0) out[(idx) * rows + i] = r; \
        } \
    } while (0)
    REDUCE_WRITE(a0, 0); REDUCE_WRITE(a1, 1); REDUCE_WRITE(a2, 2); REDUCE_WRITE(a3, 3);
    REDUCE_WRITE(a4, 4); REDUCE_WRITE(a5, 5); REDUCE_WRITE(a6, 6); REDUCE_WRITE(a7, 7);
    #undef REDUCE_WRITE
}
"#
            )
        })?;
        let cfg = warp4_launch_cfg(rows);
        let mut launch = self.stream.launch_builder(&f);
        launch.arg(w);
        launch.arg(x);
        launch.arg(out);
        let b = batch as i32;
        let r = rows as i32;
        let c = cols as i32;
        launch.arg(&b);
        launch.arg(&r);
        launch.arg(&c);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Batched Q5_0 matmul for prefill (`1 <= batch <= MAX_PREFILL_BATCH`).
    pub fn matmul_q5_0_dev_into(
        &self,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        validate_quant_weight("matmul_q5_0", w.len(), rows, cols, 32, 22)?;
        validate_batch_io("matmul_q5_0", batch, rows, cols, x.len(), out.len())?;
        let f = self.load_fn_cached("mm_q5_0_w8", "mm_q5_0_w8", || {
            format!(
                "{F16_TO_F32_DEVICE_FN}\n{}",
                r#"
extern "C" __global__ void mm_q5_0_w8(const unsigned char* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int batch, int rows, int cols) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * 4 + warp_id;
    if (i >= rows) return;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    long long row_start = (long long)i * (long long)cols;
    if ((cols & 31) == 0) {
        long long b_base = row_start >> 5;
        int nb = cols >> 5;
        int blk_lane = lane >> 2;
        int sub = lane & 3;
        int k = sub << 2;
        for (int b = blk_lane; b < nb; b += 8) {
            const unsigned char* block = w + (b_base + b) * 22;
            const unsigned short* h16 = (const unsigned short*)block;
            float d = f16_to_f32(h16[0]);
            unsigned int qh = (unsigned int)h16[1] | ((unsigned int)h16[2] << 16);
            const unsigned char* qs = block + 6 + k;
            unsigned char c0 = qs[0];
            unsigned char c1 = qs[1];
            unsigned char c2 = qs[2];
            unsigned char c3 = qs[3];
            unsigned int qh_lo = qh >> k;
            unsigned int qh_hi = qh >> (16 + k);
            float w0 = d * (float)(((int)(c0 & 0x0f) | (int)((qh_lo & 1u) << 4)) - 16);
            float w1 = d * (float)(((int)(c1 & 0x0f) | (int)(((qh_lo >> 1) & 1u) << 4)) - 16);
            float w2 = d * (float)(((int)(c2 & 0x0f) | (int)(((qh_lo >> 2) & 1u) << 4)) - 16);
            float w3 = d * (float)(((int)(c3 & 0x0f) | (int)(((qh_lo >> 3) & 1u) << 4)) - 16);
            float w4 = d * (float)(((int)(c0 >> 4) | (int)((qh_hi & 1u) << 4)) - 16);
            float w5 = d * (float)(((int)(c1 >> 4) | (int)(((qh_hi >> 1) & 1u) << 4)) - 16);
            float w6 = d * (float)(((int)(c2 >> 4) | (int)(((qh_hi >> 2) & 1u) << 4)) - 16);
            float w7 = d * (float)(((int)(c3 >> 4) | (int)(((qh_hi >> 3) & 1u) << 4)) - 16);
            int col_lo = (b << 5) + k;
            #define ACC_TOK(acc_var, idx) do { \
                if (batch > (idx)) { \
                    const float* xb = x + (idx) * cols + col_lo; \
                    float4 xlo = *(const float4*)xb; \
                    float4 xhi = *(const float4*)(xb + 16); \
                    (acc_var) += w0 * xlo.x + w1 * xlo.y + w2 * xlo.z + w3 * xlo.w \
                               + w4 * xhi.x + w5 * xhi.y + w6 * xhi.z + w7 * xhi.w; \
                } \
            } while (0)
            ACC_TOK(a0, 0); ACC_TOK(a1, 1); ACC_TOK(a2, 2); ACC_TOK(a3, 3);
            ACC_TOK(a4, 4); ACC_TOK(a5, 5); ACC_TOK(a6, 6); ACC_TOK(a7, 7);
            #undef ACC_TOK
        }
    } else {
        long long row_end = row_start + (long long)cols;
        long long b_start = row_start >> 5;
        long long b_end = (row_end - 1) >> 5;
        for (long long b = b_start; b <= b_end; b++) {
            const unsigned char* block = w + b * 22;
            const unsigned short* h16 = (const unsigned short*)block;
            float d = f16_to_f32(h16[0]);
            unsigned int qh = (unsigned int)h16[1] | ((unsigned int)h16[2] << 16);
            const unsigned char* qs = block + 6;
            long long block_base = b << 5;
            int n_begin = (row_start > block_base) ? (int)(row_start - block_base) : 0;
            int n_end = (row_end < block_base + 32) ? (int)(row_end - block_base) : 32;
            int j = n_begin + lane;
            if (j < n_end) {
                int low_nib = (j < 16) ? (qs[j] & 0x0f) : (qs[j - 16] >> 4);
                int hi_bit = (int)(((qh >> j) & 1u) << 4);
                float wval = d * (float)((low_nib | hi_bit) - 16);
                int col = (int)(block_base + j - row_start);
                a0 += wval * x[col];
                if (batch > 1) a1 += wval * x[cols + col];
                if (batch > 2) a2 += wval * x[2 * cols + col];
                if (batch > 3) a3 += wval * x[3 * cols + col];
                if (batch > 4) a4 += wval * x[4 * cols + col];
                if (batch > 5) a5 += wval * x[5 * cols + col];
                if (batch > 6) a6 += wval * x[6 * cols + col];
                if (batch > 7) a7 += wval * x[7 * cols + col];
            }
        }
    }
    #define REDUCE_WRITE(v, idx) do { \
        if (batch > (idx)) { \
            float r = (v); \
            for (int off = 16; off > 0; off >>= 1) r += __shfl_down_sync(0xffffffffu, r, off); \
            if (lane == 0) out[(idx) * rows + i] = r; \
        } \
    } while (0)
    REDUCE_WRITE(a0, 0); REDUCE_WRITE(a1, 1); REDUCE_WRITE(a2, 2); REDUCE_WRITE(a3, 3);
    REDUCE_WRITE(a4, 4); REDUCE_WRITE(a5, 5); REDUCE_WRITE(a6, 6); REDUCE_WRITE(a7, 7);
    #undef REDUCE_WRITE
}
"#
            )
        })?;
        let cfg = warp4_launch_cfg(rows);
        let mut launch = self.stream.launch_builder(&f);
        launch.arg(w);
        launch.arg(x);
        launch.arg(out);
        let b = batch as i32;
        let r = rows as i32;
        let c = cols as i32;
        launch.arg(&b);
        launch.arg(&r);
        launch.arg(&c);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Batched Q8_0 matmul for prefill (`1 <= batch <= MAX_PREFILL_BATCH`).
    pub fn matmul_q8_0_dev_into(
        &self,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        validate_quant_weight("matmul_q8_0", w.len(), rows, cols, 32, 34)?;
        validate_batch_io("matmul_q8_0", batch, rows, cols, x.len(), out.len())?;
        let f = self.load_fn_cached("mm_q8_0_w8", "mm_q8_0_w8", || {
            format!(
                "{F16_TO_F32_DEVICE_FN}\n{}",
                r#"
extern "C" __global__ void mm_q8_0_w8(const unsigned char* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int batch, int rows, int cols) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * 4 + warp_id;
    if (i >= rows) return;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    long long row_start = (long long)i * (long long)cols;
    if ((cols & 31) == 0) {
        long long b_base = row_start >> 5;
        int nb = cols >> 5;
        int blk_lane = lane >> 2;
        int sub = lane & 3;
        int k = sub << 3;
        for (int b = blk_lane; b < nb; b += 8) {
            const unsigned char* block = w + (b_base + b) * 34;
            float d = f16_to_f32(*(const unsigned short*)block);
            const signed char* qs = (const signed char*)(block + 2 + k);
            float w0 = d * (float)qs[0], w1 = d * (float)qs[1], w2 = d * (float)qs[2], w3 = d * (float)qs[3];
            float w4 = d * (float)qs[4], w5 = d * (float)qs[5], w6 = d * (float)qs[6], w7 = d * (float)qs[7];
            int col = (b << 5) + k;
            #define ACC_TOK(acc_var, idx) do { \
                if (batch > (idx)) { \
                    const float* xb = x + (idx) * cols + col; \
                    float4 x0 = *(const float4*)xb; \
                    float4 x1 = *(const float4*)(xb + 4); \
                    (acc_var) += w0 * x0.x + w1 * x0.y + w2 * x0.z + w3 * x0.w \
                               + w4 * x1.x + w5 * x1.y + w6 * x1.z + w7 * x1.w; \
                } \
            } while (0)
            ACC_TOK(a0, 0); ACC_TOK(a1, 1); ACC_TOK(a2, 2); ACC_TOK(a3, 3);
            ACC_TOK(a4, 4); ACC_TOK(a5, 5); ACC_TOK(a6, 6); ACC_TOK(a7, 7);
            #undef ACC_TOK
        }
    } else {
        long long row_end = row_start + (long long)cols;
        long long b_start = row_start >> 5;
        long long b_end = (row_end - 1) >> 5;
        for (long long b = b_start; b <= b_end; b++) {
            const unsigned char* block = w + b * 34;
            float d = f16_to_f32(*(const unsigned short*)block);
            const signed char* qs = (const signed char*)(block + 2);
            long long block_base = b << 5;
            int n_begin = (row_start > block_base) ? (int)(row_start - block_base) : 0;
            int n_end = (row_end < block_base + 32) ? (int)(row_end - block_base) : 32;
            int j = n_begin + lane;
            if (j < n_end) {
                float wval = d * (float)qs[j];
                int col = (int)(block_base + j - row_start);
                a0 += wval * x[col];
                if (batch > 1) a1 += wval * x[cols + col];
                if (batch > 2) a2 += wval * x[2 * cols + col];
                if (batch > 3) a3 += wval * x[3 * cols + col];
                if (batch > 4) a4 += wval * x[4 * cols + col];
                if (batch > 5) a5 += wval * x[5 * cols + col];
                if (batch > 6) a6 += wval * x[6 * cols + col];
                if (batch > 7) a7 += wval * x[7 * cols + col];
            }
        }
    }
    #define REDUCE_WRITE(v, idx) do { \
        if (batch > (idx)) { \
            float r = (v); \
            for (int off = 16; off > 0; off >>= 1) r += __shfl_down_sync(0xffffffffu, r, off); \
            if (lane == 0) out[(idx) * rows + i] = r; \
        } \
    } while (0)
    REDUCE_WRITE(a0, 0); REDUCE_WRITE(a1, 1); REDUCE_WRITE(a2, 2); REDUCE_WRITE(a3, 3);
    REDUCE_WRITE(a4, 4); REDUCE_WRITE(a5, 5); REDUCE_WRITE(a6, 6); REDUCE_WRITE(a7, 7);
    #undef REDUCE_WRITE
}
"#
            )
        })?;
        let cfg = warp4_launch_cfg(rows);
        let mut launch = self.stream.launch_builder(&f);
        launch.arg(w);
        launch.arg(x);
        launch.arg(out);
        let b = batch as i32;
        let r = rows as i32;
        let c = cols as i32;
        launch.arg(&b);
        launch.arg(&r);
        launch.arg(&c);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Batched Q4_0 matmul for prefill (`1 <= batch <= MAX_PREFILL_BATCH`).
    pub fn matmul_q4_0_dev_into(
        &self,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        validate_quant_weight("matmul_q4_0", w.len(), rows, cols, 32, 18)?;
        validate_batch_io("matmul_q4_0", batch, rows, cols, x.len(), out.len())?;
        let f = self.load_fn_cached("mm_q4_0_w", "mm_q4_0_w", || {
            format!(
                "{F16_TO_F32_DEVICE_FN}\n{}",
                r#"
extern "C" __global__ void mm_q4_0_w(const unsigned char* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int batch, int rows, int cols) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * 4 + warp_id;
    if (i >= rows) return;
    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; t++) acc[t] = 0.0f;
    long long row_start = (long long)i * (long long)cols;
    long long row_end = row_start + (long long)cols;
    long long b_start = row_start >> 5;
    long long b_end = (row_end - 1) >> 5;
    for (long long b = b_start; b <= b_end; b++) {
        const unsigned char* block = w + b * 18;
        float d = f16_to_f32(*(const unsigned short*)block);
        const unsigned char* qs = block + 2;
        long long block_base = b << 5;
        int n_begin = (row_start > block_base) ? (int)(row_start - block_base) : 0;
        int n_end = (row_end < block_base + 32) ? (int)(row_end - block_base) : 32;
        int j = n_begin + lane;
        if (j < n_end) {
            int q = ((j & 1) == 0) ? (qs[j >> 1] & 0x0f) : (qs[j >> 1] >> 4);
            float wval = d * (float)(q - 8);
            int col = (int)(block_base + j - row_start);
            for (int t = 0; t < batch; t++) {
                acc[t] += wval * x[t * cols + col];
            }
        }
    }
    for (int t = 0; t < batch; t++) {
        float a = acc[t];
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, off);
        }
        if (lane == 0) out[t * rows + i] = a;
    }
}
"#
            )
        })?;
        let cfg = warp4_launch_cfg(rows);
        let mut launch = self.stream.launch_builder(&f);
        launch.arg(w);
        launch.arg(x);
        launch.arg(out);
        let b = batch as i32;
        let r = rows as i32;
        let c = cols as i32;
        launch.arg(&b);
        launch.arg(&r);
        launch.arg(&c);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Batched Q6_K matmul for prefill (`1 <= batch <= MAX_PREFILL_BATCH`).
    pub fn matmul_q6_k_dev_into(
        &self,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        validate_quant_weight("matmul_q6_k", w.len(), rows, cols, 256, 210)?;
        validate_batch_io("matmul_q6_k", batch, rows, cols, x.len(), out.len())?;
        let f = self.load_fn_cached("mm_q6k_w8", "mm_q6k_w8", || {
            format!(
                "{F16_TO_F32_DEVICE_FN}\n{}",
                r#"
extern "C" __global__ void mm_q6k_w8(const unsigned char* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int batch, int rows, int cols) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * 4 + warp_id;
    if (i >= rows) return;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    long long row_start = (long long)i * (long long)cols;
    long long row_end = row_start + (long long)cols;
    long long b_start = row_start >> 8;
    long long b_end = (row_end - 1) >> 8;
    for (long long b = b_start; b <= b_end; b++) {
        const unsigned char* block = w + b * 210;
        const unsigned char* ql = block;
        const unsigned char* qh = block + 128;
        const signed char* sc = (const signed char*)(block + 192);
        float d = 0.0f;
        if (lane == 0) {
            unsigned short dh = (unsigned short)block[208] | ((unsigned short)block[209] << 8);
            d = f16_to_f32(dh);
        }
        d = __shfl_sync(0xffffffffu, d, 0);
        long long block_base = b << 8;
        int n_begin = (row_start > block_base) ? (int)(row_start - block_base) : 0;
        int n_end = (row_end < block_base + 256) ? (int)(row_end - block_base) : 256;
        for (int n = n_begin + lane; n < n_end; n += 32) {
            int half = n >> 7;
            int q_lane = (n & 127) >> 5;
            int l = n & 31;
            int low, high_shift, scale_delta;
            if (q_lane == 0) { low = ql[64 * half + l] & 0x0f; high_shift = 0; scale_delta = 0; }
            else if (q_lane == 1) { low = ql[64 * half + 32 + l] & 0x0f; high_shift = 2; scale_delta = 2; }
            else if (q_lane == 2) { low = ql[64 * half + l] >> 4; high_shift = 4; scale_delta = 4; }
            else { low = ql[64 * half + 32 + l] >> 4; high_shift = 6; scale_delta = 6; }
            int qh_idx = 32 * half + l;
            int high = (qh[qh_idx] >> high_shift) & 0x03;
            int q = (low | (high << 4)) - 32;
            int scale_idx = 8 * half + (l >> 4) + scale_delta;
            float wval = d * (float)sc[scale_idx] * (float)q;
            int col = (int)(block_base + n - row_start);
            a0 += wval * x[col];
            if (batch > 1) a1 += wval * x[cols + col];
            if (batch > 2) a2 += wval * x[2 * cols + col];
            if (batch > 3) a3 += wval * x[3 * cols + col];
            if (batch > 4) a4 += wval * x[4 * cols + col];
            if (batch > 5) a5 += wval * x[5 * cols + col];
            if (batch > 6) a6 += wval * x[6 * cols + col];
            if (batch > 7) a7 += wval * x[7 * cols + col];
        }
    }
    #define REDUCE_WRITE(v, idx) do { \
        if (batch > (idx)) { \
            float r = (v); \
            for (int off = 16; off > 0; off >>= 1) r += __shfl_down_sync(0xffffffffu, r, off); \
            if (lane == 0) out[(idx) * rows + i] = r; \
        } \
    } while (0)
    REDUCE_WRITE(a0, 0); REDUCE_WRITE(a1, 1); REDUCE_WRITE(a2, 2); REDUCE_WRITE(a3, 3);
    REDUCE_WRITE(a4, 4); REDUCE_WRITE(a5, 5); REDUCE_WRITE(a6, 6); REDUCE_WRITE(a7, 7);
    #undef REDUCE_WRITE
}
"#
            )
        })?;
        let cfg = warp4_launch_cfg(rows);
        let mut launch = self.stream.launch_builder(&f);
        launch.arg(w);
        launch.arg(x);
        launch.arg(out);
        let b = batch as i32;
        let r = rows as i32;
        let c = cols as i32;
        launch.arg(&b);
        launch.arg(&r);
        launch.arg(&c);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Batched RMSNorm over `batch` vectors of length `n`.
    pub fn rmsnorm_batch_dev_into(
        &self,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        eps: f32,
        batch: usize,
        n: usize,
    ) -> Result<(), CudaError> {
        let total = checked_matvec_elems(batch, n)?;
        if w.len() != n || x.len() < total || out.len() < total {
            return Err(CudaError::InvalidInput(format!(
                "rmsnorm_batch_dev shape mismatch: x={}, w={}, out={}, batch={batch}, n={n}",
                x.len(),
                w.len(),
                out.len()
            )));
        }
        let f = self.load_fn_cached("rmsnorm_batch_w", "rmsnorm_batch_w", || {
            r#"
extern "C" __global__ void rmsnorm_batch_w(const float* __restrict__ xin, const float* __restrict__ w, float* __restrict__ xout, int n, float eps) {
    __shared__ float warp_sums[8];
    int t = blockIdx.x;
    const float* xrow = xin + (long long)t * n;
    float* orow = xout + (long long)t * n;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    float local = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = xrow[i];
        local += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        local += __shfl_down_sync(0xffffffffu, local, off);
    }
    if (lane == 0) warp_sums[warp_id] = local;
    __syncthreads();
    if (warp_id == 0) {
        float total = (lane < 8) ? warp_sums[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, off);
        }
        if (lane == 0) warp_sums[0] = rsqrtf(total / (float)n + eps);
    }
    __syncthreads();
    float scale = warp_sums[0];
    for (int i = tid; i < n; i += blockDim.x) {
        orow[i] = (xrow[i] * scale) * w[i];
    }
}
"#
            .to_owned()
        })?;
        let cfg = LaunchConfig {
            grid_dim: (batch as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&f);
        launch.arg(x);
        launch.arg(w);
        launch.arg(out);
        let ni = n as i32;
        launch.arg(&ni);
        launch.arg(&eps);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Fused residual add + RMSNorm over `batch` vectors:
    /// `x[t] += residual[t]; out[t] = rmsnorm(x[t], w, eps)`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_and_rmsnorm_batch_dev_into(
        &self,
        x: &mut CudaSlice<f32>,
        residual: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        eps: f32,
        batch: usize,
        n: usize,
    ) -> Result<(), CudaError> {
        let total = checked_matvec_elems(batch, n)?;
        if w.len() != n || x.len() < total || residual.len() < total || out.len() < total {
            return Err(CudaError::InvalidInput(format!(
                "add_and_rmsnorm_batch_dev shape mismatch: x={}, res={}, w={}, out={}, batch={batch}, n={n}",
                x.len(),
                residual.len(),
                w.len(),
                out.len()
            )));
        }
        let f = self.load_fn_cached("add_rmsnorm_batch_w", "add_rmsnorm_batch_w", || {
            r#"
extern "C" __global__ void add_rmsnorm_batch_w(float* __restrict__ x, const float* __restrict__ res, const float* __restrict__ w, float* __restrict__ xout, int n, float eps) {
    __shared__ float warp_sums[8];
    int t = blockIdx.x;
    long long base = (long long)t * n;
    float* xrow = x + base;
    const float* rrow = res + base;
    float* orow = xout + base;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    float local = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = xrow[i] + rrow[i];
        xrow[i] = v;
        local += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        local += __shfl_down_sync(0xffffffffu, local, off);
    }
    if (lane == 0) warp_sums[warp_id] = local;
    __syncthreads();
    if (warp_id == 0) {
        float total = (lane < 8) ? warp_sums[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, off);
        }
        if (lane == 0) warp_sums[0] = rsqrtf(total / (float)n + eps);
    }
    __syncthreads();
    float scale = warp_sums[0];
    for (int i = tid; i < n; i += blockDim.x) {
        orow[i] = (xrow[i] * scale) * w[i];
    }
}
"#
            .to_owned()
        })?;
        let cfg = LaunchConfig {
            grid_dim: (batch as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&f);
        launch.arg(x);
        launch.arg(residual);
        launch.arg(w);
        launch.arg(out);
        let ni = n as i32;
        launch.arg(&ni);
        launch.arg(&eps);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Fused post-branch RMSNorm + residual add for Gemma 3 over `batch` vectors:
    /// `x[t] += rmsnorm(branch[t], w, eps)`.
    pub fn rmsnorm_add_assign_batch_dev(
        &self,
        x: &mut CudaSlice<f32>,
        branch: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        eps: f32,
        batch: usize,
        n: usize,
    ) -> Result<(), CudaError> {
        let total = checked_matvec_elems(batch, n)?;
        if w.len() != n || x.len() < total || branch.len() < total {
            return Err(CudaError::InvalidInput(format!(
                "rmsnorm_add_assign_batch_dev shape mismatch: x={}, branch={}, w={}, batch={batch}, n={n}",
                x.len(),
                branch.len(),
                w.len()
            )));
        }
        let f = self.load_fn_cached("rmsnorm_add_batch_w", "rmsnorm_add_batch_w", || {
            r#"
extern "C" __global__ void rmsnorm_add_batch_w(float* __restrict__ x, const float* __restrict__ br, const float* __restrict__ w, int n, float eps) {
    __shared__ float warp_sums[8];
    int t = blockIdx.x;
    long long base = (long long)t * n;
    float* xrow = x + base;
    const float* brow = br + base;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    float local = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = brow[i];
        local += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        local += __shfl_down_sync(0xffffffffu, local, off);
    }
    if (lane == 0) warp_sums[warp_id] = local;
    __syncthreads();
    if (warp_id == 0) {
        float total = (lane < 8) ? warp_sums[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, off);
        }
        if (lane == 0) warp_sums[0] = rsqrtf(total / (float)n + eps);
    }
    __syncthreads();
    float scale = warp_sums[0];
    for (int i = tid; i < n; i += blockDim.x) {
        xrow[i] += (brow[i] * scale) * w[i];
    }
}
"#
            .to_owned()
        })?;
        let cfg = LaunchConfig {
            grid_dim: (batch as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&f);
        launch.arg(x);
        launch.arg(branch);
        launch.arg(w);
        let ni = n as i32;
        launch.arg(&ni);
        launch.arg(&eps);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Batched per-head RMSNorm in place (`data` has shape `[batch, heads, head_dim]`).
    pub fn head_rmsnorm_batch_dev(
        &self,
        data: &mut CudaSlice<f32>,
        w: &CudaSlice<f32>,
        batch: usize,
        heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<(), CudaError> {
        let per_tok = checked_matvec_elems(heads, head_dim)?;
        let total = checked_matvec_elems(batch, per_tok)?;
        if data.len() < total || w.len() != head_dim {
            return Err(CudaError::InvalidInput(format!(
                "head_rmsnorm_batch_dev shape mismatch: data={}, w={}, batch={batch}, heads={heads}, head_dim={head_dim}",
                data.len(),
                w.len()
            )));
        }
        let f = self.load_fn_cached("head_rmsnorm_batch_w", "head_rmsnorm_batch_w", || {
            r#"
extern "C" __global__ void head_rmsnorm_batch_w(float* __restrict__ data, const float* __restrict__ w, int heads, int head_dim, float eps) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= heads) return;
    __shared__ float warp_sums[4];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    float* row = data + ((long long)t * heads + h) * head_dim;
    float local = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float v = row[i];
        local += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        local += __shfl_down_sync(0xffffffffu, local, off);
    }
    if (lane == 0) warp_sums[warp_id] = local;
    __syncthreads();
    if (warp_id == 0) {
        float tot = (lane < 4) ? warp_sums[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_down_sync(0xffffffffu, tot, off);
        }
        if (lane == 0) warp_sums[0] = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();
    float scale = warp_sums[0];
    for (int i = tid; i < head_dim; i += blockDim.x) {
        row[i] = (row[i] * scale) * w[i];
    }
}
"#
            .to_owned()
        })?;
        let cfg = LaunchConfig {
            grid_dim: (heads as u32, batch as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&f);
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

    /// Fused RoPE on Q/K, optional Gemma 3 Q scaling, and KV cache writes for
    /// `batch` consecutive positions `[start_pos, start_pos + batch)`.
    ///
    /// Replaces up to 5 separate kernel launches (`rope(q)`, `rope(k)`,
    /// `scale(q)`, `kv_write(k)`, `kv_write(v)`) with a single launch.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_and_kv_write_batch_dev(
        &self,
        q: &mut CudaSlice<f32>,
        k: &mut CudaSlice<f32>,
        v: &CudaSlice<f32>,
        kv_k: &mut CudaSlice<f32>,
        kv_v: &mut CudaSlice<f32>,
        batch: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        start_pos: usize,
        theta: f32,
        neox: bool,
        q_scale: f32,
    ) -> Result<(), CudaError> {
        self.rope_and_kv_write_ring_batch_dev(
            q, k, v, kv_k, kv_v, batch, heads, kv_heads, head_dim, rotary_dim, start_pos, 0, theta,
            neox, q_scale,
        )
    }

    /// Ring-buffer variant of [`Self::rope_and_kv_write_batch_dev`] (`kv_capacity > 0` wraps
    /// KV writes modulo `kv_capacity` while computing RoPE angles from the true logical position).
    #[allow(clippy::too_many_arguments)]
    pub fn rope_and_kv_write_ring_batch_dev(
        &self,
        q: &mut CudaSlice<f32>,
        k: &mut CudaSlice<f32>,
        v: &CudaSlice<f32>,
        kv_k: &mut CudaSlice<f32>,
        kv_v: &mut CudaSlice<f32>,
        batch: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        start_pos: usize,
        kv_capacity: usize,
        theta: f32,
        neox: bool,
        q_scale: f32,
    ) -> Result<(), CudaError> {
        let q_stride = checked_matvec_elems(heads, head_dim)?;
        let kv_stride = checked_matvec_elems(kv_heads, head_dim)?;
        let q_need = checked_matvec_elems(batch, q_stride)?;
        let kv_need = checked_matvec_elems(batch, kv_stride)?;
        let slots_needed = if kv_capacity > 0 {
            if batch > kv_capacity {
                return Err(CudaError::InvalidInput(format!(
                    "rope_and_kv_write_ring batch {batch} exceeds kv_capacity {kv_capacity}"
                )));
            }
            (start_pos + batch).min(kv_capacity)
        } else {
            start_pos + batch
        };
        let kv_end = slots_needed
            .checked_mul(kv_stride)
            .ok_or_else(|| CudaError::InvalidInput("rope_and_kv_write offset overflow".into()))?;
        if q.len() < q_need
            || k.len() < kv_need
            || v.len() < kv_need
            || kv_k.len() < kv_end
            || kv_v.len() < kv_end
        {
            return Err(CudaError::InvalidInput(
                "rope_and_kv_write buffer too small".to_owned(),
            ));
        }
        if rotary_dim == 0 || rotary_dim > head_dim || !rotary_dim.is_multiple_of(2) {
            return Err(CudaError::InvalidInput(format!(
                "rope_and_kv_write invalid rotary_dim {rotary_dim} for head_dim {head_dim}"
            )));
        }
        let f = self.load_fn_cached("rope_kv_ring_batch_w", "rope_kv_ring_batch_w", || {
            r#"
extern "C" __global__ void rope_kv_ring_batch_w(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ kv_k,
    float* __restrict__ kv_v,
    int heads,
    int kv_heads,
    int head_dim,
    int rotary_dim,
    int start_pos,
    int kv_capacity,
    float theta,
    int neox,
    float q_scale
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    int pos = start_pos + t;
    int slot = (kv_capacity > 0) ? (pos % kv_capacity) : pos;
    int half = rotary_dim >> 1;
    int q_stride = heads * head_dim;
    int kv_stride = kv_heads * head_dim;
    float* qt = q + (long long)t * q_stride;
    float* kt = k + (long long)t * kv_stride;
    const float* vt = v + (long long)t * kv_stride;
    float* kdst = kv_k + (long long)slot * kv_stride;
    float* vdst = kv_v + (long long)slot * kv_stride;

    int q_pairs = heads * half;
    if (idx < q_pairs) {
        int h = idx / half;
        int i = idx % half;
        double freq = pow((double)theta, -(2.0 * (double)i) / (double)rotary_dim);
        double angle = (double)pos * freq;
        float c = (float)cos(angle);
        float s = (float)sin(angle);
        int i0 = neox ? (h * head_dim + i) : (h * head_dim + 2 * i);
        int i1 = neox ? (h * head_dim + half + i) : (h * head_dim + 2 * i + 1);
        float x0 = qt[i0];
        float x1 = qt[i1];
        qt[i0] = (x0 * c - x1 * s) * q_scale;
        qt[i1] = (x0 * s + x1 * c) * q_scale;
    }

    int rem = head_dim - rotary_dim;
    if (rem > 0 && idx < heads * rem) {
        int h = idx / rem;
        int r = idx % rem;
        qt[h * head_dim + rotary_dim + r] *= q_scale;
    }

    int k_pairs = kv_heads * half;
    if (idx < k_pairs) {
        int h = idx / half;
        int i = idx % half;
        double freq = pow((double)theta, -(2.0 * (double)i) / (double)rotary_dim);
        double angle = (double)pos * freq;
        float c = (float)cos(angle);
        float s = (float)sin(angle);
        int i0 = neox ? (h * head_dim + i) : (h * head_dim + 2 * i);
        int i1 = neox ? (h * head_dim + half + i) : (h * head_dim + 2 * i + 1);
        float x0 = kt[i0];
        float x1 = kt[i1];
        float y0 = x0 * c - x1 * s;
        float y1 = x0 * s + x1 * c;
        kt[i0] = y0;
        kt[i1] = y1;
        kdst[i0] = y0;
        kdst[i1] = y1;
    }

    if (rem > 0 && idx < kv_heads * rem) {
        int h = idx / rem;
        int r = idx % rem;
        int off = h * head_dim + rotary_dim + r;
        kdst[off] = kt[off];
    }

    if (idx < kv_stride) {
        vdst[idx] = vt[idx];
    }
}
"#
            .to_owned()
        })?;
        let work = (heads * (rotary_dim / 2))
            .max(kv_stride)
            .max(heads * (head_dim - rotary_dim));
        let blocks_x = (work as u32).div_ceil(256).max(1);
        let cfg = LaunchConfig {
            grid_dim: (blocks_x, batch as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&f);
        launch.arg(q);
        launch.arg(k);
        launch.arg(v);
        launch.arg(kv_k);
        launch.arg(kv_v);
        let hi = heads as i32;
        let khi = kv_heads as i32;
        let hdi = head_dim as i32;
        let rdi = rotary_dim as i32;
        let sp = start_pos as i32;
        let cap = kv_capacity as i32;
        let nx = i32::from(neox);
        launch.arg(&hi);
        launch.arg(&khi);
        launch.arg(&hdi);
        launch.arg(&rdi);
        launch.arg(&sp);
        launch.arg(&cap);
        launch.arg(&theta);
        launch.arg(&nx);
        launch.arg(&q_scale);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Batched causal sliding-window multi-head attention for prefill over
    /// `batch` consecutive positions `[start_pos, start_pos + batch)`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_causal_batch_dev_into(
        &self,
        q: &CudaSlice<f32>,
        keys: &CudaSlice<f32>,
        values: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        batch: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        window: usize,
        scale: f32,
    ) -> Result<(), CudaError> {
        self.attention_causal_ring_batch_dev_into(
            q,
            keys,
            values,
            out,
            batch,
            num_heads,
            num_kv_heads,
            head_dim,
            start_pos,
            window,
            0,
            scale,
        )
    }

    /// Ring-buffer variant of [`Self::attention_causal_batch_dev_into`] (`kv_capacity > 0`
    /// reads KV slots modulo `kv_capacity`).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_causal_ring_batch_dev_into(
        &self,
        q: &CudaSlice<f32>,
        keys: &CudaSlice<f32>,
        values: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        batch: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        window: usize,
        kv_capacity: usize,
        scale: f32,
    ) -> Result<(), CudaError> {
        if batch == 0
            || num_heads == 0
            || num_kv_heads == 0
            || head_dim == 0
            || window == 0
            || !num_heads.is_multiple_of(num_kv_heads)
        {
            return Err(CudaError::InvalidInput(
                "attention_causal_batch_dev invalid geometry".to_owned(),
            ));
        }
        let q_stride = checked_matvec_elems(num_heads, head_dim)?;
        let kv_stride = checked_matvec_elems(num_kv_heads, head_dim)?;
        let q_need = checked_matvec_elems(batch, q_stride)?;
        let slots_needed = if kv_capacity > 0 {
            if window > kv_capacity {
                return Err(CudaError::InvalidInput(format!(
                    "attention_causal_ring_batch_dev window {window} exceeds kv_capacity {kv_capacity}"
                )));
            }
            (start_pos + batch).min(kv_capacity)
        } else {
            start_pos + batch
        };
        let kv_need = slots_needed.checked_mul(kv_stride).ok_or_else(|| {
            CudaError::InvalidInput("attention_causal_batch_dev kv overflow".into())
        })?;
        if q.len() < q_need || out.len() < q_need || keys.len() < kv_need || values.len() < kv_need
        {
            return Err(CudaError::InvalidInput(
                "attention_causal_batch_dev buffer too small".to_owned(),
            ));
        }
        let f = self.load_fn_cached(
            "attn_causal_ring_batch_w",
            "attn_causal_ring_batch_w",
            || {
                r#"
extern "C" __global__ void attn_causal_ring_batch_w(
    const float* __restrict__ q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int start_pos,
    int window,
    int kv_capacity,
    float scale
) {
    int h = blockIdx.x;
    int bi = blockIdx.y;
    if (h >= num_heads) return;
    int lane = threadIdx.x & 31;
    int cur_pos = start_pos + bi;
    int seq_len = cur_pos + 1;
    int win_start = cur_pos - (window - 1);
    if (win_start < 0) win_start = 0;

    int kv_head = h / (num_heads / num_kv_heads);
    int hd = head_dim;
    long long q_stride = (long long)num_heads * (long long)hd;
    long long kv_stride = (long long)num_kv_heads * (long long)hd;
    const float* qh = q + (long long)bi * q_stride + (long long)h * (long long)hd;
    float* outh = out + (long long)bi * q_stride + (long long)h * (long long)hd;

    float maxs = -3.402823466e+38f;
    for (int t = win_start; t < seq_len; t++) {
        int slot = (kv_capacity > 0) ? (t % kv_capacity) : t;
        float s = 0.0f;
        long long kbase = (long long)slot * kv_stride + (long long)kv_head * (long long)hd;
        for (int d = lane; d < hd; d += 32) {
            s += qh[d] * K[kbase + d];
        }
        for (int off = 16; off > 0; off >>= 1) {
            s += __shfl_down_sync(0xffffffffu, s, off);
        }
        s = __shfl_sync(0xffffffffu, s, 0) * scale;
        if (s > maxs) maxs = s;
    }

    for (int d = lane; d < hd; d += 32) outh[d] = 0.0f;
    float sum = 0.0f;
    for (int t = win_start; t < seq_len; t++) {
        int slot = (kv_capacity > 0) ? (t % kv_capacity) : t;
        float s = 0.0f;
        long long base = (long long)slot * kv_stride + (long long)kv_head * (long long)hd;
        for (int d = lane; d < hd; d += 32) {
            s += qh[d] * K[base + d];
        }
        for (int off = 16; off > 0; off >>= 1) {
            s += __shfl_down_sync(0xffffffffu, s, off);
        }
        s = __shfl_sync(0xffffffffu, s, 0);
        float w = expf(s * scale - maxs);
        sum += w;
        for (int d = lane; d < hd; d += 32) {
            outh[d] += w * V[base + d];
        }
    }
    float inv_sum = 1.0f / sum;
    for (int d = lane; d < hd; d += 32) {
        outh[d] *= inv_sum;
    }
}
"#
                .to_owned()
            },
        )?;
        let cfg = LaunchConfig {
            grid_dim: (num_heads as u32, batch as u32, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&f);
        launch.arg(q);
        launch.arg(keys);
        launch.arg(values);
        launch.arg(out);
        let nh = num_heads as i32;
        let nkh = num_kv_heads as i32;
        let hd = head_dim as i32;
        let sp = start_pos as i32;
        let wi = window.min(i32::MAX as usize) as i32;
        let cap = kv_capacity as i32;
        launch.arg(&nh);
        launch.arg(&nkh);
        launch.arg(&hd);
        launch.arg(&sp);
        launch.arg(&wi);
        launch.arg(&cap);
        launch.arg(&scale);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Prefix SwiGLU over the first `n` elements of larger scratch buffers.
    pub fn swiglu_prefix_dev_into(
        &self,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<(), CudaError> {
        if n == 0 || gate.len() < n || up.len() < n || out.len() < n {
            return Err(CudaError::InvalidInput(format!(
                "swiglu_prefix_dev length mismatch: gate={}, up={}, out={}, n={n}",
                gate.len(),
                up.len(),
                out.len()
            )));
        }
        let f = self.load_fn_cached("swiglu_d", "swiglu_d", || {
            r#"
extern "C" __global__ void swiglu_d(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}
"#
            .to_owned()
        })?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut launch = self.stream.launch_builder(&f);
        launch.arg(gate);
        launch.arg(up);
        launch.arg(out);
        let ni = n as i32;
        launch.arg(&ni);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Prefix GeGLU-tanh over the first `n` elements of larger scratch buffers.
    pub fn geglu_tanh_prefix_dev_into(
        &self,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<(), CudaError> {
        if n == 0 || gate.len() < n || up.len() < n || out.len() < n {
            return Err(CudaError::InvalidInput(format!(
                "geglu_tanh_prefix_dev length mismatch: gate={}, up={}, out={}, n={n}",
                gate.len(),
                up.len(),
                out.len()
            )));
        }
        let f = self.load_fn_cached("geglu_tanh_d", "geglu_tanh_d", || {
            r#"
extern "C" __global__ void geglu_tanh_d(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        double inner = 0.7978845608028654 * (double)(g + 0.044715f * g * g * g);
        float gelu = 0.5f * g * (1.0f + (float)tanh(inner));
        out[i] = gelu * up[i];
    }
}
"#
            .to_owned()
        })?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut launch = self.stream.launch_builder(&f);
        launch.arg(gate);
        launch.arg(up);
        launch.arg(out);
        let ni = n as i32;
        launch.arg(&ni);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
    }

    /// Prefix in-place residual add over the first `n` elements of larger scratch buffers.
    pub fn add_assign_prefix_dev(
        &self,
        dst: &mut CudaSlice<f32>,
        rhs: &CudaSlice<f32>,
        n: usize,
    ) -> Result<(), CudaError> {
        if n == 0 || dst.len() < n || rhs.len() < n {
            return Err(CudaError::InvalidInput(format!(
                "add_assign_prefix_dev length mismatch: dst={}, rhs={}, n={n}",
                dst.len(),
                rhs.len()
            )));
        }
        let f = self.load_fn_cached("add_assign_d", "add_assign_d", || {
            r#"
extern "C" __global__ void add_assign_d(float* dst, const float* rhs, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += rhs[i];
}
"#
            .to_owned()
        })?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut launch = self.stream.launch_builder(&f);
        launch.arg(dst);
        launch.arg(rhs);
        let ni = n as i32;
        launch.arg(&ni);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        Ok(())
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

    /// Device-resident TurboQuant PolarQuant encoding matching `quarrel_simd::turboquant::polar_quant`.
    ///
    /// Returns `(quantized_i8_as_u8, scale, residual_in_original_space)`.
    pub fn turboquant_polar_quant_dev(
        &self,
        input: &CudaSlice<f32>,
        rotation: Option<&CudaSlice<f32>>,
        n: usize,
        bits: usize,
    ) -> Result<(CudaSlice<u8>, f32, CudaSlice<f32>), CudaError> {
        if n == 0 || input.len() < n {
            return Err(CudaError::InvalidInput(format!(
                "turboquant_polar_quant invalid n={n}, input={}",
                input.len()
            )));
        }
        if let Some(rot) = rotation
            && rot.len() < n * n
        {
            return Err(CudaError::InvalidInput(format!(
                "turboquant_polar_quant rotation length {} < {}",
                rot.len(),
                n * n
            )));
        }
        let bits = bits.max(2);
        let max_quant_val = ((1i32 << (bits - 1)) - 1) as f32;

        let mut rotated = self.alloc_f32(n)?;
        if let Some(rot) = rotation {
            let f_rot = self.load_fn_cached("tq_fwd_rot", "tq_fwd_rot", || {
                r#"
extern "C" __global__ void tq_fwd_rot(const float* __restrict__ rot, const float* __restrict__ inp, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float sum = 0.0f;
    long long base = (long long)i * (long long)n;
    for (int j = 0; j < n; j++) {
        sum += rot[base + j] * inp[j];
    }
    out[i] = sum;
}
"#
                .to_owned()
            })?;
            let cfg = cudarc::driver::LaunchConfig {
                grid_dim: ((n as u32).div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut launch = self.stream.launch_builder(&f_rot);
            launch.arg(rot);
            launch.arg(input);
            launch.arg(&mut rotated);
            let ni = n as i32;
            launch.arg(&ni);
            unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        } else {
            self.stream
                .memcpy_dtod(&input.slice(0..n), &mut rotated)
                .map_err(CudaError::from)?;
        }

        let rotated_host = self.download_f32(&rotated)?;
        let max_abs = rotated_host.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        let mut scale = if max_abs == 0.0 {
            1.0
        } else {
            max_abs / max_quant_val
        };
        if scale == 0.0 {
            scale = 1.0;
        }
        let inv_scale = 1.0 / scale;

        let mut quantized = self.alloc_u8(n)?;
        let mut res_rotated = self.alloc_f32(n)?;
        let f_q = self.load_fn_cached("tq_quant_res", "tq_quant_res", || {
            r#"
extern "C" __global__ void tq_quant_res(const float* __restrict__ rotated, unsigned char* __restrict__ quant, float* __restrict__ res_rot, float inv_scale, float scale, float max_q, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float q = rintf(rotated[i] * inv_scale);
    if (q < -max_q) q = -max_q;
    if (q > max_q) q = max_q;
    quant[i] = (unsigned char)((signed char)q);
    res_rot[i] = rotated[i] - (q * scale);
}
"#
            .to_owned()
        })?;
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: ((n as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&f_q);
        launch.arg(&rotated);
        launch.arg(&mut quantized);
        launch.arg(&mut res_rotated);
        launch.arg(&inv_scale);
        launch.arg(&scale);
        launch.arg(&max_quant_val);
        let ni = n as i32;
        launch.arg(&ni);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;

        let mut residual = self.alloc_f32(n)?;
        if let Some(rot) = rotation {
            let f_inv = self.load_fn_cached("tq_inv_rot", "tq_inv_rot", || {
                r#"
extern "C" __global__ void tq_inv_rot(const float* __restrict__ rot, const float* __restrict__ inp, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float sum = 0.0f;
    for (int j = 0; j < n; j++) {
        sum += rot[(long long)j * (long long)n + i] * inp[j];
    }
    out[i] = sum;
}
"#
                .to_owned()
            })?;
            let mut launch = self.stream.launch_builder(&f_inv);
            launch.arg(rot);
            launch.arg(&res_rotated);
            launch.arg(&mut residual);
            launch.arg(&ni);
            unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        } else {
            self.stream
                .memcpy_dtod(&res_rotated, &mut residual)
                .map_err(CudaError::from)?;
        }

        Ok((quantized, scale, residual))
    }

    /// Device-resident TurboQuant dequantization matching `quarrel_simd::turboquant::dequantize_turbo_quant`.
    pub fn turboquant_dequantize_dev(
        &self,
        quantized: &CudaSlice<u8>,
        scale: f32,
        rotation: Option<&CudaSlice<f32>>,
        out: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<(), CudaError> {
        if n == 0 || quantized.len() < n || out.len() < n {
            return Err(CudaError::InvalidInput(format!(
                "turboquant_dequantize invalid n={n}, quant={}, out={}",
                quantized.len(),
                out.len()
            )));
        }
        if !scale.is_finite() || scale == 0.0 {
            return Err(CudaError::InvalidInput(format!(
                "turboquant_dequantize invalid scale={scale}"
            )));
        }
        if let Some(rot) = rotation
            && rot.len() < n * n
        {
            return Err(CudaError::InvalidInput(format!(
                "turboquant_dequantize rotation length {} < {}",
                rot.len(),
                n * n
            )));
        }

        let mut scaled = self.alloc_f32(n)?;
        let f_sc = self.load_fn_cached("tq_dequant_scale", "tq_dequant_scale", || {
            r#"
extern "C" __global__ void tq_dequant_scale(const unsigned char* __restrict__ quant, float* __restrict__ out, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = (float)((signed char)quant[i]) * scale;
}
"#
            .to_owned()
        })?;
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: ((n as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&f_sc);
        launch.arg(quantized);
        launch.arg(&mut scaled);
        launch.arg(&scale);
        let ni = n as i32;
        launch.arg(&ni);
        unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;

        if let Some(rot) = rotation {
            let f_inv = self.load_fn_cached("tq_inv_rot", "tq_inv_rot", || {
                r#"
extern "C" __global__ void tq_inv_rot(const float* __restrict__ rot, const float* __restrict__ inp, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float sum = 0.0f;
    for (int j = 0; j < n; j++) {
        sum += rot[(long long)j * (long long)n + i] * inp[j];
    }
    out[i] = sum;
}
"#
                .to_owned()
            })?;
            let mut launch = self.stream.launch_builder(&f_inv);
            launch.arg(rot);
            launch.arg(&scaled);
            launch.arg(out);
            launch.arg(&ni);
            unsafe { launch.launch(cfg) }.map_err(CudaError::from)?;
        } else {
            let mut view = out.slice_mut(0..n);
            self.stream
                .memcpy_dtod(&scaled, &mut view)
                .map_err(CudaError::from)?;
        }

        Ok(())
    }

    /// BF16 weights × FP32 activations matrix-vector product on the device.
    pub fn matvec_bf16(
        &self,
        weights_bf16: &[u16],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        let total = checked_matvec_elems(rows, cols)?;
        if weights_bf16.len() != total || x.len() != cols {
            return Err(CudaError::InvalidInput("shape mismatch".to_owned()));
        }
        let stream = self.ctx.default_stream();
        let d_w = stream.clone_htod(weights_bf16).map_err(CudaError::from)?;
        let d_x = stream.clone_htod(x).map_err(CudaError::from)?;
        let d_out = self.matvec_bf16_dev(&d_w, &d_x, rows, cols)?;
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

    /// Q5_0 matrix-vector product on the device.
    pub fn matvec_q5_0(
        &self,
        weights: &[u8],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        validate_quant_shape("matvec_q5_0", weights.len(), x.len(), rows, cols, 32, 22)?;
        let stream = self.ctx.default_stream();
        let d_w = stream.clone_htod(weights).map_err(CudaError::from)?;
        let d_x = stream.clone_htod(x).map_err(CudaError::from)?;
        let d_out = self.matvec_q5_0_dev(&d_w, &d_x, rows, cols)?;
        self.download_f32(&d_out)
    }

    /// Q5_K matrix-vector product on the device.
    pub fn matvec_q5_k(
        &self,
        weights: &[u8],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        let blocks_per_row = cols.div_ceil(256);
        let expected_w = rows * blocks_per_row * 176;
        if weights.len() != expected_w || x.len() != cols {
            return Err(CudaError::InvalidInput("shape mismatch".to_owned()));
        }
        let stream = self.ctx.default_stream();
        let d_w = stream.clone_htod(weights).map_err(CudaError::from)?;
        let d_x = stream.clone_htod(x).map_err(CudaError::from)?;
        let d_out = self.matvec_q5_k_dev(&d_w, &d_x, rows, cols)?;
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

const fn warp4_launch_cfg(rows: usize) -> LaunchConfig {
    let blocks = rows.div_ceil(4) as u32;
    LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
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

fn validate_quant_weight(
    op: &'static str,
    weight_bytes: usize,
    rows: usize,
    cols: usize,
    block_elems: usize,
    block_bytes: usize,
) -> Result<(), CudaError> {
    let total = checked_matvec_elems(rows, cols)?;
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

fn validate_batch_io(
    op: &'static str,
    batch: usize,
    rows: usize,
    cols: usize,
    x_len: usize,
    out_len: usize,
) -> Result<(), CudaError> {
    if batch == 0 || batch > MAX_PREFILL_BATCH {
        return Err(CudaError::InvalidInput(format!(
            "{op} batch {batch} must be in 1..={MAX_PREFILL_BATCH}"
        )));
    }
    let x_need = checked_matvec_elems(batch, cols)?;
    let out_need = checked_matvec_elems(batch, rows)?;
    if x_len < x_need || out_len < out_need {
        return Err(CudaError::InvalidInput(format!(
            "{op} buffer too small: x={x_len} (need {x_need}), out={out_len} (need {out_need})"
        )));
    }
    Ok(())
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
    validate_quant_weight(op, weight_bytes, rows, cols, block_elems, block_bytes)?;
    if x_len != cols {
        return Err(CudaError::InvalidInput(format!(
            "{op} input length {x_len} != cols {cols}"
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
    fn matvec_q5_0_matches_cpu_aligned_and_straddling() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA test: no device");
            return;
        };
        use quarrel_gguf::matvec::matvec_q5_0 as cpu;
        for (rows, cols) in [(4usize, 32usize), (6, 64), (4, 48)] {
            let nblocks = (rows * cols) / 32;
            let mut bytes = Vec::with_capacity(nblocks * 22);
            for b in 0..nblocks {
                let d = half::f16::from_f32(0.05 + (b % 7) as f32 * 0.03);
                bytes.extend_from_slice(&d.to_le_bytes());
                let qh: u32 = 0xA55A_3C0F_u32.rotate_left((b * 5) as u32);
                bytes.extend_from_slice(&qh.to_le_bytes());
                for lane in 0..16u8 {
                    let lo = (lane.wrapping_add(b as u8)) & 0x0f;
                    let hi = (15u8.wrapping_sub(lane).wrapping_add((b * 3) as u8)) & 0x0f;
                    bytes.push(lo | (hi << 4));
                }
            }
            let x: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.04 - 0.7).collect();
            let mut cpu_out = vec![0.0f32; rows];
            cpu(&bytes, &x, &mut cpu_out).unwrap();
            let gpu_out = handle.matvec_q5_0(&bytes, &x, rows, cols).unwrap();
            for (a, b) in cpu_out.iter().zip(&gpu_out) {
                assert!(
                    (a - b).abs() < 1e-3,
                    "q5_0 [{rows}x{cols}] diff {} (cpu={a}, gpu={b})",
                    (a - b).abs()
                );
            }
        }
        assert!(matches!(
            handle.matvec_q5_0(&[], &[1.0; 5], 1, 5),
            Err(CudaError::InvalidInput(_))
        ));
    }

    #[test]
    fn matvec_q5_k_matches_cpu() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA test: no device");
            return;
        };
        use quarrel_gguf::matvec::matvec_q5_k as cpu;
        // One 256-wide block, one row.
        let mut bytes = vec![0u8; 176];
        // d = 1.0 f16
        let d = half::f16::from_f32(1.0);
        bytes[0..2].copy_from_slice(&d.to_le_bytes());
        // dmin = 0.0
        // packed scales: sc=1, m=0 for all 8 sub-blocks (each 32 values)
        for j in 0..8usize {
            // set sc=1 in low 6 bits
            bytes[4 + (if j < 4 { j } else { j + 4 })] = 1;
        }
        // qs: all 0x11 -> low nibble 1, high nibble 1
        for byte in &mut bytes[48..176] {
            *byte = 0x11;
        }
        let x: Vec<f32> = (0..256).map(|i| (i as f32) * 0.01).collect();
        let mut cpu_out = vec![0.0f32; 1];
        cpu(&bytes, &x, &mut cpu_out).unwrap();
        let gpu_out = handle.matvec_q5_k(&bytes, &x, 1, 256).unwrap();
        for (a, b) in cpu_out.iter().zip(&gpu_out) {
            assert!(
                (a - b).abs() < 1e-2,
                "q5_k diff {} (cpu={a}, gpu={b})",
                (a - b).abs()
            );
        }
        assert!(matches!(
            handle.matvec_q5_k(&[], &[1.0; 5], 1, 5),
            Err(CudaError::InvalidInput(_))
        ));
    }

    #[test]
    fn argmax_dev_matches_cpu_including_tie_breaking_and_nan_rejection() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA test: no device");
            return;
        };
        let mut s_vals = handle.alloc_f32(256).unwrap();
        let mut s_idxs = handle.alloc_u32(256).unwrap();

        let mut logits: Vec<f32> = (0..10_000)
            .map(|i| ((i * 37) % 1000) as f32 - 500.0)
            .collect();
        logits[4321] = 999.5;
        logits[7777] = 999.5; // tie must pick lower index 4321
        let d_logits = handle.upload_f32(&logits).unwrap();
        let best = handle
            .argmax_dev(&d_logits, &mut s_vals, &mut s_idxs, logits.len())
            .unwrap();
        assert_eq!(best, 4321);

        // Non-finite logits rejected cleanly.
        logits[123] = f32::NAN;
        let d_nan = handle.upload_f32(&logits).unwrap();
        assert!(matches!(
            handle.argmax_dev(&d_nan, &mut s_vals, &mut s_idxs, logits.len()),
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

    #[test]
    fn batched_matmul_fused_ops_and_causal_attention_match_single_step() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA test: no device");
            return;
        };
        let batch = 5usize;
        let rows = 12usize;
        let cols = 64usize;
        let w_f32: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.05)
            .collect();
        let x_batch: Vec<f32> = (0..batch * cols)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.04)
            .collect();

        // F32 batched matmul matches single-vector matvec.
        let d_w_f32 = handle.upload_f32(&w_f32).unwrap();
        let d_x = handle.upload_f32(&x_batch).unwrap();
        let mut d_out = handle.alloc_f32(batch * rows).unwrap();
        handle
            .matmul_f32_dev_into(&d_w_f32, &d_x, &mut d_out, batch, rows, cols)
            .unwrap();
        let got_f32 = handle.download_f32(&d_out).unwrap();
        for t in 0..batch {
            let expected = handle
                .matvec_f32(&w_f32, &x_batch[t * cols..(t + 1) * cols], rows, cols)
                .unwrap();
            for (a, b) in expected.iter().zip(&got_f32[t * rows..(t + 1) * rows]) {
                assert!((a - b).abs() < 1e-4, "mm_f32 diff {}", (a - b).abs());
            }
        }

        // Q8_0 batched matmul matches single-vector matvec.
        let q8 = quarrel_gguf::quant::quantize_f32_to_q8_0(&w_f32).unwrap();
        let d_q8 = handle.upload_u8(&q8).unwrap();
        handle
            .matmul_q8_0_dev_into(&d_q8, &d_x, &mut d_out, batch, rows, cols)
            .unwrap();
        let got_q8 = handle.download_f32(&d_out).unwrap();
        for t in 0..batch {
            let expected = handle
                .matvec_q8_0(&q8, &x_batch[t * cols..(t + 1) * cols], rows, cols)
                .unwrap();
            for (a, b) in expected.iter().zip(&got_q8[t * rows..(t + 1) * rows]) {
                assert!((a - b).abs() < 1e-3, "mm_q8_0 diff {}", (a - b).abs());
            }
        }

        // Fused add_and_rmsnorm matches sequential add + rmsnorm.
        let res: Vec<f32> = (0..batch * cols).map(|i| (i as f32) * 0.01 - 0.5).collect();
        let norm_w: Vec<f32> = (0..cols).map(|i| 0.8 + (i % 5) as f32 * 0.1).collect();
        let mut d_x_mut = handle.upload_f32(&x_batch).unwrap();
        let d_res = handle.upload_f32(&res).unwrap();
        let d_nw = handle.upload_f32(&norm_w).unwrap();
        let mut d_normed = handle.alloc_f32(batch * cols).unwrap();
        handle
            .add_and_rmsnorm_batch_dev_into(
                &mut d_x_mut,
                &d_res,
                &d_nw,
                &mut d_normed,
                1e-5,
                batch,
                cols,
            )
            .unwrap();
        let got_x = handle.download_f32(&d_x_mut).unwrap();
        let got_norm = handle.download_f32(&d_normed).unwrap();
        for t in 0..batch {
            let added: Vec<f32> = x_batch[t * cols..(t + 1) * cols]
                .iter()
                .zip(&res[t * cols..(t + 1) * cols])
                .map(|(a, b)| a + b)
                .collect();
            let expected_norm = handle.rmsnorm(&added, &norm_w, 1e-5).unwrap();
            for (a, b) in added.iter().zip(&got_x[t * cols..(t + 1) * cols]) {
                assert!((a - b).abs() < 1e-5);
            }
            for (a, b) in expected_norm
                .iter()
                .zip(&got_norm[t * cols..(t + 1) * cols])
            {
                assert!((a - b).abs() < 1e-4);
            }
        }

        // Batched RoPE + KV write + causal sliding-window attention matches step-by-step.
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 8usize;
        let q_stride = heads * head_dim;
        let kv_stride = kv_heads * head_dim;
        let q_in: Vec<f32> = (0..batch * q_stride)
            .map(|i| (i as f32) * 0.03 - 0.4)
            .collect();
        let k_in: Vec<f32> = (0..batch * kv_stride)
            .map(|i| (i as f32) * 0.02 - 0.2)
            .collect();
        let v_in: Vec<f32> = (0..batch * kv_stride)
            .map(|i| (i as f32) * 0.04 - 0.3)
            .collect();
        let q_scale = 0.5f32;
        let window = 3usize;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let mut d_q_b = handle.upload_f32(&q_in).unwrap();
        let mut d_k_b = handle.upload_f32(&k_in).unwrap();
        let d_v_b = handle.upload_f32(&v_in).unwrap();
        let mut d_kv_k_b = handle.alloc_f32(batch * kv_stride).unwrap();
        let mut d_kv_v_b = handle.alloc_f32(batch * kv_stride).unwrap();
        let mut d_att_b = handle.alloc_f32(batch * q_stride).unwrap();

        handle
            .rope_and_kv_write_batch_dev(
                &mut d_q_b,
                &mut d_k_b,
                &d_v_b,
                &mut d_kv_k_b,
                &mut d_kv_v_b,
                batch,
                heads,
                kv_heads,
                head_dim,
                head_dim,
                0,
                10_000.0,
                true,
                q_scale,
            )
            .unwrap();
        handle
            .attention_causal_batch_dev_into(
                &d_q_b,
                &d_kv_k_b,
                &d_kv_v_b,
                &mut d_att_b,
                batch,
                heads,
                kv_heads,
                head_dim,
                0,
                window,
                scale,
            )
            .unwrap();
        let got_att = handle.download_f32(&d_att_b).unwrap();

        let mut d_kv_k_ref = handle.alloc_f32(batch * kv_stride).unwrap();
        let mut d_kv_v_ref = handle.alloc_f32(batch * kv_stride).unwrap();
        for t in 0..batch {
            let mut d_qt = handle
                .upload_f32(&q_in[t * q_stride..(t + 1) * q_stride])
                .unwrap();
            let mut d_kt = handle
                .upload_f32(&k_in[t * kv_stride..(t + 1) * kv_stride])
                .unwrap();
            let d_vt = handle
                .upload_f32(&v_in[t * kv_stride..(t + 1) * kv_stride])
                .unwrap();
            handle
                .rope_dev(&mut d_qt, heads, head_dim, head_dim, t, 10_000.0, true)
                .unwrap();
            handle
                .rope_dev(&mut d_kt, kv_heads, head_dim, head_dim, t, 10_000.0, true)
                .unwrap();
            handle.scale_in_place_dev(&mut d_qt, q_scale).unwrap();
            handle
                .kv_write_dev(&mut d_kv_k_ref, &d_kt, t, kv_stride)
                .unwrap();
            handle
                .kv_write_dev(&mut d_kv_v_ref, &d_vt, t, kv_stride)
                .unwrap();
            let start = t.saturating_sub(window - 1);
            let d_ref = handle
                .attention_window_dev(
                    &d_qt,
                    &d_kv_k_ref,
                    &d_kv_v_ref,
                    heads,
                    kv_heads,
                    head_dim,
                    start,
                    t + 1,
                    scale,
                )
                .unwrap();
            let ref_t = handle.download_f32(&d_ref).unwrap();
            for (a, b) in ref_t.iter().zip(&got_att[t * q_stride..(t + 1) * q_stride]) {
                assert!(
                    (a - b).abs() < 1e-4,
                    "causal batch attn t={t} diff {}",
                    (a - b).abs()
                );
            }
        }
    }

    #[test]
    fn ring_buffer_kv_matches_unwrapped_reference_across_wraps() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            return;
        };
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 8usize;
        let rotary_dim = 8usize;
        let window = 4usize;
        let total_steps = 11usize; // wraps ring buffer nearly 3x
        let q_stride = heads * head_dim;
        let kv_stride = kv_heads * head_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let mut kv_k_flat = handle.alloc_f32(total_steps * kv_stride).unwrap();
        let mut kv_v_flat = handle.alloc_f32(total_steps * kv_stride).unwrap();
        let mut kv_k_ring = handle.alloc_f32(window * kv_stride).unwrap();
        let mut kv_v_ring = handle.alloc_f32(window * kv_stride).unwrap();
        let mut out_flat = handle.alloc_f32(q_stride).unwrap();
        let mut out_ring = handle.alloc_f32(q_stride).unwrap();

        for pos in 0..total_steps {
            let q: Vec<f32> = (0..q_stride)
                .map(|i| (((pos * 13 + i) % 19) as f32 - 9.0) * 0.1)
                .collect();
            let k: Vec<f32> = (0..kv_stride)
                .map(|i| (((pos * 7 + i) % 17) as f32 - 8.0) * 0.1)
                .collect();
            let v: Vec<f32> = (0..kv_stride)
                .map(|i| (((pos * 11 + i) % 23) as f32 - 11.0) * 0.1)
                .collect();

            let mut d_q_flat = handle.upload_f32(&q).unwrap();
            let mut d_k_flat = handle.upload_f32(&k).unwrap();
            let d_v_flat = handle.upload_f32(&v).unwrap();
            handle
                .rope_and_kv_write_batch_dev(
                    &mut d_q_flat,
                    &mut d_k_flat,
                    &d_v_flat,
                    &mut kv_k_flat,
                    &mut kv_v_flat,
                    1,
                    heads,
                    kv_heads,
                    head_dim,
                    rotary_dim,
                    pos,
                    10_000.0,
                    true,
                    1.0,
                )
                .unwrap();

            let mut d_q_ring = handle.upload_f32(&q).unwrap();
            let mut d_k_ring = handle.upload_f32(&k).unwrap();
            let d_v_ring = handle.upload_f32(&v).unwrap();
            handle
                .rope_and_kv_write_ring_batch_dev(
                    &mut d_q_ring,
                    &mut d_k_ring,
                    &d_v_ring,
                    &mut kv_k_ring,
                    &mut kv_v_ring,
                    1,
                    heads,
                    kv_heads,
                    head_dim,
                    rotary_dim,
                    pos,
                    window,
                    10_000.0,
                    true,
                    1.0,
                )
                .unwrap();

            let start = pos.saturating_sub(window - 1);
            handle
                .attention_window_dev_into(
                    &d_q_flat,
                    &kv_k_flat,
                    &kv_v_flat,
                    &mut out_flat,
                    heads,
                    kv_heads,
                    head_dim,
                    start,
                    pos + 1,
                    scale,
                )
                .unwrap();
            handle
                .attention_window_ring_dev_into(
                    &d_q_ring,
                    &kv_k_ring,
                    &kv_v_ring,
                    &mut out_ring,
                    heads,
                    kv_heads,
                    head_dim,
                    start,
                    pos + 1,
                    window,
                    scale,
                )
                .unwrap();

            let flat_host = handle.download_f32(&out_flat).unwrap();
            let ring_host = handle.download_f32(&out_ring).unwrap();
            for (a, b) in flat_host.iter().zip(&ring_host) {
                assert!(
                    (a - b).abs() < 1e-5,
                    "ring attn pos={pos} mismatch flat={a} ring={b}"
                );
            }
        }
    }

    #[test]
    fn bf16_and_q5k_matmul_match_matvec() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA bf16/q5k test: no CUDA device");
            return;
        };
        let rows = 8usize;
        let cols = 256usize;
        let batch = 3usize;
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
            .collect();
        let d_x = handle.upload_f32(&x).unwrap();

        // BF16 weights: test both matvec and batched matmul
        let bf16_w: Vec<u16> = (0..rows * cols)
            .map(|i| {
                let v = ((i % 11) as f32 - 5.0) * 0.25;
                (v.to_bits() >> 16) as u16
            })
            .collect();
        let d_bf16 = handle.upload_f16(&bf16_w).unwrap();
        let mut d_out_batch = handle.alloc_f32(batch * rows).unwrap();
        handle
            .matmul_bf16_dev_into(&d_bf16, &d_x, &mut d_out_batch, batch, rows, cols)
            .unwrap();
        let mm_bf16 = handle.download_f32(&d_out_batch).unwrap();
        for t in 0..batch {
            let d_xt = handle.upload_f32(&x[t * cols..(t + 1) * cols]).unwrap();
            let mut d_yt = handle.alloc_f32(rows).unwrap();
            handle
                .matvec_bf16_dev_into(&d_bf16, &d_xt, &mut d_yt, rows, cols)
                .unwrap();
            let mv_t = handle.download_f32(&d_yt).unwrap();
            for r in 0..rows {
                assert!(
                    (mm_bf16[t * rows + r] - mv_t[r]).abs() < 1e-4,
                    "bf16 mismatch t={t} r={r}"
                );
            }
        }

        // Q5_K weights: 176 bytes per 256 values
        let q5k_w: Vec<u8> = (0..rows * 176).map(|i| ((i * 7 + 3) % 251) as u8).collect();
        let d_q5k = handle.upload_u8(&q5k_w).unwrap();
        let mut d_out_q5k = handle.alloc_f32(batch * rows).unwrap();
        handle
            .matmul_q5_k_dev_into(&d_q5k, &d_x, &mut d_out_q5k, batch, rows, cols)
            .unwrap();
        let mm_q5k = handle.download_f32(&d_out_q5k).unwrap();
        for t in 0..batch {
            let d_xt = handle.upload_f32(&x[t * cols..(t + 1) * cols]).unwrap();
            let mut d_yt = handle.alloc_f32(rows).unwrap();
            handle
                .matvec_q5_k_dev_into(&d_q5k, &d_xt, &mut d_yt, rows, cols)
                .unwrap();
            let mv_t = handle.download_f32(&d_yt).unwrap();
            for r in 0..rows {
                assert!(
                    (mm_q5k[t * rows + r] - mv_t[r]).abs() < 1e-4,
                    "q5k mismatch t={t} r={r}"
                );
            }
        }
    }

    #[test]
    fn q2k_and_q3k_matvec_and_matmul_match_cpu() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA q2k/q3k test: no CUDA device");
            return;
        };
        let rows = 4usize;
        let cols = 256usize;
        let batch = 2usize;
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.1)
            .collect();
        let d_x = handle.upload_f32(&x).unwrap();

        // Q2_K: 84 bytes per 256 values (valid f16 d/dmin at bytes 80..84)
        let mut q2k_w = vec![0u8; rows * 84];
        for r in 0..rows {
            for i in 0..80 {
                q2k_w[r * 84 + i] = ((r * 37 + i * 13) % 251) as u8;
            }
            let d = half::f16::from_f32(0.125).to_le_bytes();
            let dmin = half::f16::from_f32(0.0625).to_le_bytes();
            q2k_w[r * 84 + 80..r * 84 + 82].copy_from_slice(&d);
            q2k_w[r * 84 + 82..r * 84 + 84].copy_from_slice(&dmin);
        }
        let mut q2k_cpu = vec![0.0f32; rows * cols];
        quarrel_gguf::quant::dequantize_q2_k(&q2k_w, &mut q2k_cpu).unwrap();
        let d_q2k = handle.upload_u8(&q2k_w).unwrap();
        let mut d_out_q2k = handle.alloc_f32(batch * rows).unwrap();
        handle
            .matmul_q2_k_dev_into(&d_q2k, &d_x, &mut d_out_q2k, batch, rows, cols)
            .unwrap();
        let gpu_q2k = handle.download_f32(&d_out_q2k).unwrap();
        for t in 0..batch {
            for r in 0..rows {
                let cpu: f32 = (0..cols)
                    .map(|c| q2k_cpu[r * cols + c] * x[t * cols + c])
                    .sum();
                assert!(
                    (gpu_q2k[t * rows + r] - cpu).abs() < 1e-4,
                    "q2k mismatch t={t} r={r} gpu={} cpu={cpu}",
                    gpu_q2k[t * rows + r]
                );
            }
        }

        // Q3_K: 110 bytes per 256 values (valid f16 d at bytes 108..110)
        let mut q3k_w = vec![0u8; rows * 110];
        for r in 0..rows {
            for i in 0..108 {
                q3k_w[r * 110 + i] = ((r * 29 + i * 19) % 251) as u8;
            }
            let d = half::f16::from_f32(0.0625).to_le_bytes();
            q3k_w[r * 110 + 108..r * 110 + 110].copy_from_slice(&d);
        }
        let mut q3k_cpu = vec![0.0f32; rows * cols];
        quarrel_gguf::quant::dequantize_q3_k(&q3k_w, &mut q3k_cpu).unwrap();
        let d_q3k = handle.upload_u8(&q3k_w).unwrap();
        let mut d_out_q3k = handle.alloc_f32(batch * rows).unwrap();
        handle
            .matmul_q3_k_dev_into(&d_q3k, &d_x, &mut d_out_q3k, batch, rows, cols)
            .unwrap();
        let gpu_q3k = handle.download_f32(&d_out_q3k).unwrap();
        for t in 0..batch {
            for r in 0..rows {
                let cpu: f32 = (0..cols)
                    .map(|c| q3k_cpu[r * cols + c] * x[t * cols + c])
                    .sum();
                assert!(
                    (gpu_q3k[t * rows + r] - cpu).abs() < 1e-4,
                    "q3k mismatch t={t} r={r} gpu={} cpu={cpu}",
                    gpu_q3k[t * rows + r]
                );
            }
        }
    }

    #[test]
    fn turboquant_gpu_matches_simd_reference() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA turboquant test: no CUDA device");
            return;
        };
        let n = 32usize;
        let input: Vec<f32> = (0..n).map(|i| ((i as f32) - 15.5) * 0.37).collect();
        // Orthonormal-ish DCT-II rotation matrix
        let mut rot = vec![0.0f32; n * n];
        let s0 = (1.0 / n as f64).sqrt() as f32;
        let sn = (2.0 / n as f64).sqrt() as f32;
        for i in 0..n {
            let s = if i == 0 { s0 } else { sn };
            for j in 0..n {
                rot[i * n + j] = s
                    * (std::f64::consts::PI * i as f64 * (j as f64 + 0.5) / n as f64).cos() as f32;
            }
        }

        let (cpu_q, cpu_scale, cpu_res) =
            quarrel_simd::turboquant::polar_quant(&input, &rot, n, 4).unwrap();
        let cpu_deq =
            quarrel_simd::turboquant::dequantize_turbo_quant(&cpu_q, cpu_scale, &rot, n).unwrap();

        let d_in = handle.upload_f32(&input).unwrap();
        let d_rot = handle.upload_f32(&rot).unwrap();
        let (d_q, gpu_scale, d_res) = handle
            .turboquant_polar_quant_dev(&d_in, Some(&d_rot), n, 4)
            .unwrap();
        let gpu_q: Vec<i8> = handle
            .download_u8(&d_q)
            .unwrap()
            .into_iter()
            .map(|b| b as i8)
            .collect();
        let gpu_res = handle.download_f32(&d_res).unwrap();
        let mut d_deq = handle.alloc_f32(n).unwrap();
        handle
            .turboquant_dequantize_dev(&d_q, gpu_scale, Some(&d_rot), &mut d_deq, n)
            .unwrap();
        let gpu_deq = handle.download_f32(&d_deq).unwrap();

        assert!((cpu_scale - gpu_scale).abs() < 1e-5);
        assert_eq!(cpu_q, gpu_q);
        for i in 0..n {
            assert!((cpu_res[i] - gpu_res[i]).abs() < 1e-4, "res mismatch i={i}");
            assert!((cpu_deq[i] - gpu_deq[i]).abs() < 1e-4, "deq mismatch i={i}");
        }
    }

    #[test]
    fn grouped_gemm_moe_matches_cpu() {
        let Ok(handle) = CudaDeviceHandle::new() else {
            eprintln!("skipping CUDA grouped GEMM test: no CUDA device");
            return;
        };
        let num_experts = 4usize;
        let rows = 6usize;
        let cols = 16usize;
        let experts_w: Vec<f32> = (0..num_experts * rows * cols)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 + 1.0) * 0.25).collect();
        let selected = [2u32, 0u32];

        let d_w = handle.upload_f32(&experts_w).unwrap();
        let d_ids = handle.upload_u32(&selected).unwrap();
        let d_x = handle.upload_f32(&x).unwrap();
        let mut d_out = handle.alloc_f32(selected.len() * rows).unwrap();

        handle
            .grouped_gemm_f32_dev_into(&d_w, &d_ids, &d_x, &mut d_out, num_experts, rows, cols)
            .unwrap();
        let gpu = handle.download_f32(&d_out).unwrap();
        for (g, &eid) in selected.iter().enumerate() {
            for r in 0..rows {
                let base = (eid as usize) * rows * cols + r * cols;
                let cpu: f32 = (0..cols).map(|c| experts_w[base + c] * x[c]).sum();
                assert!(
                    (gpu[g * rows + r] - cpu).abs() < 1e-4,
                    "grouped gemm mismatch g={g} r={r}"
                );
            }
        }
    }
}
