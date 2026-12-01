//! G5 RSS gate: a Q8_0 / GGUF model keeps steady-state heap and RSS within 20 MB of mapped weights.
//!
//! - `rss_stays_within_twenty_megabytes_of_mapped_weights` runs against `QUARREL_RSS_MODEL` or
//!   `$QUARREL_MODEL_DIR/q8_0-4b.gguf` when present (skips when absent).
//! - `local_real_models_stay_within_twenty_megabytes_of_mapped_weights` runs against any real
//!   Q4_K_M models in `QUARREL_MODEL_DIR` (`smollm2-360m-q4_k_m.gguf`, `gemma-3-270m-it-q4_k_m.gguf`).
//! - `synthetic_q8_0_mmap_stays_within_twenty_megabytes_of_mapped_weights` always runs offline
//!   with a synthetic `Q8_0` GGUF so the measurement harness is verified on every `make rss-gate`.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    fs,
    path::{Path, PathBuf},
    ptr,
    sync::atomic::{AtomicI64, AtomicU64, Ordering},
};

use quarrel_gguf::{DType, GgufVersion, GgufWriter, MetadataValue};
use quarrel_runtime::{
    ChatMessage, GenerationOptions, InferenceSession, Model, Tokenizer, generate,
};
use quarrel_server::metrics::process_rss_bytes;

const MAX_OVERHEAD_BYTES: i64 = 20 * 1024 * 1024;

#[repr(C)]
struct Header {
    size: usize,
    epoch: u64,
}

fn padded_header_size(align: usize) -> usize {
    let min = std::mem::size_of::<Header>();
    let mask = align.max(std::mem::align_of::<Header>()) - 1;
    (min + mask) & !mask
}

struct CountingAllocator;

static TRACKED_EPOCH: AtomicU64 = AtomicU64::new(1);
static LIVE_BYTES: AtomicI64 = AtomicI64::new(0);

thread_local! {
    static TRACKING_ENABLED: Cell<bool> = const { Cell::new(false) };
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

// SAFETY: Every allocation prepends an aligned `Header`, delegates the underlying memory block
// to `System`, and preserves the alignment and size invariants required by `GlobalAlloc`.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let header_size = padded_header_size(layout.align());
        let align = layout.align().max(std::mem::align_of::<Header>());
        let Ok(total_layout) = Layout::from_size_align(layout.size() + header_size, align) else {
            return ptr::null_mut();
        };
        // SAFETY: `total_layout` is non-zero and valid.
        let raw = unsafe { System.alloc(total_layout) };
        if raw.is_null() {
            return ptr::null_mut();
        }
        let tracked = TRACKING_ENABLED.with(Cell::get);
        let epoch = if tracked {
            TRACKED_EPOCH.load(Ordering::Relaxed)
        } else {
            0
        };
        // SAFETY: `raw` is aligned to at least `align_of::<Header>()` and has `header_size` bytes.
        let header_ptr =
            unsafe { raw.add(header_size - std::mem::size_of::<Header>()) }.cast::<Header>();
        unsafe {
            header_ptr.write(Header {
                size: layout.size(),
                epoch,
            });
        }
        if tracked {
            LIVE_BYTES.fetch_add(layout.size() as i64, Ordering::Relaxed);
        }
        // SAFETY: `raw.add(header_size)` is aligned for `layout` and has `layout.size()` bytes.
        unsafe { raw.add(header_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if ptr.is_null() {
            return;
        }
        let header_size = padded_header_size(layout.align());
        let align = layout.align().max(std::mem::align_of::<Header>());
        // SAFETY: `ptr` was returned by `alloc` with `header_size` prepended.
        let raw = unsafe { ptr.sub(header_size) };
        let header_ptr = unsafe { ptr.sub(std::mem::size_of::<Header>()) }.cast::<Header>();
        let header = unsafe { header_ptr.read() };
        if header.epoch != 0 && header.epoch == TRACKED_EPOCH.load(Ordering::Relaxed) {
            LIVE_BYTES.fetch_sub(header.size as i64, Ordering::Relaxed);
        }
        if let Ok(total_layout) = Layout::from_size_align(layout.size() + header_size, align) {
            // SAFETY: `raw` was allocated from `System` with `total_layout`.
            unsafe { System.dealloc(raw, total_layout) };
        }
    }
}

struct TrackingGuard;

impl TrackingGuard {
    fn start() -> Self {
        TRACKED_EPOCH.fetch_add(1, Ordering::Relaxed);
        LIVE_BYTES.store(0, Ordering::Relaxed);
        TRACKING_ENABLED.with(|flag| flag.set(true));
        Self
    }
}

impl Drop for TrackingGuard {
    fn drop(&mut self) {
        TRACKING_ENABLED.with(|flag| flag.set(false));
    }
}

fn verify_model_rss_and_heap(path: &Path, use_chat: bool) {
    let mapped_bytes = fs::metadata(path).expect("stat model file").len() as i64;
    let rss_before = process_rss_bytes() as i64;
    let _guard = TrackingGuard::start();

    let model = Model::open(path).expect("open GGUF model");
    let heap_after_open = LIVE_BYTES.load(Ordering::Relaxed);
    let tokenizer = Tokenizer::from_header(model.header()).expect("build tokenizer");
    let heap_after_tok = LIVE_BYTES.load(Ordering::Relaxed);
    let rss_after_tok = process_rss_bytes() as i64;
    let prompt = if use_chat {
        tokenizer
            .encode_chat(&[ChatMessage::new("user", "What is the capital of France?")])
            .expect("encode chat prompt")
    } else {
        vec![1, 2]
    };
    let mut session = InferenceSession::new(&model);
    let heap_after_session = LIVE_BYTES.load(Ordering::Relaxed);
    let options = GenerationOptions {
        max_new_tokens: 4,
        temperature: 0.0,
        stop_on_eos: false,
        ..GenerationOptions::default()
    };
    let _tokens = generate(&mut session, &prompt, &options).expect("generate tokens");

    let live_heap = LIVE_BYTES.load(Ordering::Relaxed);
    let steady_heap = live_heap - heap_after_tok;
    let rss_after = process_rss_bytes() as i64;
    let steady_rss_delta = rss_after.saturating_sub(rss_after_tok);
    let steady_rss_above_mapped = steady_rss_delta - mapped_bytes;

    eprintln!(
        "rss_gate {}: mapped={} MiB, heap_open={} KiB, heap_tok={} KiB, heap_session={} KiB, steady_heap={} KiB, steady_rss_delta={} KiB, steady_rss_above_mapped={} KiB (rss_before={} KiB)",
        path.display(),
        mapped_bytes / (1024 * 1024),
        heap_after_open / 1024,
        heap_after_tok / 1024,
        heap_after_session / 1024,
        steady_heap / 1024,
        steady_rss_delta / 1024,
        steady_rss_above_mapped / 1024,
        rss_before / 1024,
    );

    assert!(
        steady_heap < MAX_OVERHEAD_BYTES,
        "steady-state inference heap exceeded 20 MiB: {steady_heap} bytes"
    );
    assert!(
        steady_rss_above_mapped < MAX_OVERHEAD_BYTES,
        "steady-state RSS exceeded mapped weights + 20 MiB: steady_rss_above_mapped={steady_rss_above_mapped} bytes"
    );
}

#[test]
fn rss_stays_within_twenty_megabytes_of_mapped_weights() {
    let path = std::env::var_os("QUARREL_RSS_MODEL")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("QUARREL_MODEL_DIR").map(|d| PathBuf::from(d).join("q8_0-4b.gguf"))
        });
    let Some(path) = path else {
        eprintln!("skipping 4B Q8_0 rss gate: QUARREL_MODEL_DIR / QUARREL_RSS_MODEL is not set");
        return;
    };
    if !path.exists() {
        eprintln!("skipping 4B Q8_0 rss gate: {} is absent", path.display());
        return;
    }
    verify_model_rss_and_heap(&path, true);
}

#[test]
fn local_real_models_stay_within_twenty_megabytes_of_mapped_weights() {
    let Some(dir) = std::env::var_os("QUARREL_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("skipping local real-model rss gate: QUARREL_MODEL_DIR is not set");
        return;
    };
    for name in ["smollm2-360m-q4_k_m.gguf", "gemma-3-270m-it-q4_k_m.gguf"] {
        let path = dir.join(name);
        if path.exists() {
            verify_model_rss_and_heap(&path, true);
        }
    }
}

#[test]
fn synthetic_q8_0_mmap_stays_within_twenty_megabytes_of_mapped_weights() {
    let path =
        std::env::temp_dir().join(format!("quarrel-rss-gate-q8-{}.gguf", std::process::id()));
    let vocab = 16usize;
    let hidden = 32usize;
    let intermediate = 64usize;
    let heads = 2usize;
    let kv_heads = 2usize;

    let mut writer = GgufWriter::new(GgufVersion::V3);
    writer
        .set_metadata(
            "general.architecture",
            MetadataValue::String("llama".to_owned()),
        )
        .unwrap();
    writer
        .set_metadata("llama.block_count", MetadataValue::Uint32(1))
        .unwrap();
    writer
        .set_metadata(
            "llama.embedding_length",
            MetadataValue::Uint32(hidden as u32),
        )
        .unwrap();
    writer
        .set_metadata(
            "llama.feed_forward_length",
            MetadataValue::Uint32(intermediate as u32),
        )
        .unwrap();
    writer
        .set_metadata(
            "llama.attention.head_count",
            MetadataValue::Uint32(heads as u32),
        )
        .unwrap();
    writer
        .set_metadata(
            "llama.attention.head_count_kv",
            MetadataValue::Uint32(kv_heads as u32),
        )
        .unwrap();
    writer
        .set_metadata("llama.context_length", MetadataValue::Uint32(64))
        .unwrap();
    writer
        .set_metadata(
            "llama.attention.layer_norm_rms_epsilon",
            MetadataValue::Float32(1e-5),
        )
        .unwrap();
    writer
        .set_metadata("llama.rope.freq_base", MetadataValue::Float32(10000.0))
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
    let q8_zero = |blocks: usize| -> Vec<u8> { vec![0u8; blocks * 34] };
    writer
        .add_tensor(
            "token_embd.weight",
            vec![hidden as u64, vocab as u64],
            DType::Q8_0,
            q8_zero(vocab * (hidden / 32)),
        )
        .unwrap();
    let ones_h = f32_bytes(&vec![1.0f32; hidden]);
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
                DType::Q8_0,
                q8_zero(hidden * (hidden / 32)),
            )
            .unwrap();
    }
    writer
        .add_tensor(
            "blk.0.ffn_gate.weight",
            vec![hidden as u64, intermediate as u64],
            DType::Q8_0,
            q8_zero(intermediate * (hidden / 32)),
        )
        .unwrap();
    writer
        .add_tensor(
            "blk.0.ffn_up.weight",
            vec![hidden as u64, intermediate as u64],
            DType::Q8_0,
            q8_zero(intermediate * (hidden / 32)),
        )
        .unwrap();
    writer
        .add_tensor(
            "blk.0.ffn_down.weight",
            vec![intermediate as u64, hidden as u64],
            DType::Q8_0,
            q8_zero(hidden * (intermediate / 32)),
        )
        .unwrap();

    let mut file = fs::File::create(&path).unwrap();
    writer.write_to(&mut file).unwrap();
    drop(file);

    verify_model_rss_and_heap(&path, false);
    let _ = fs::remove_file(&path);
}
