#![no_main]

use libfuzzer_sys::fuzz_target;
use quarrel_gguf::GgufFile;
use quarrel_runtime::{GenerationOptions, LoraAdapter, Tokenizer};

// Runtime LoRA adapters, generation options and GGUF-embedded tokenizers accept
// untrusted external payloads and must never panic or allocate unbounded memory.
fuzz_target!(|data: &[u8]| {
    if data.len() < 8 {
        return;
    }

    // 1. GenerationOptions validation on arbitrary float bit patterns.
    let temp = f32::from_le_bytes([data[0], data[1], data[2], data[3]]);
    let top_p = f32::from_le_bytes([data[4], data[5], data[6], data[7]]);
    let opts = GenerationOptions {
        temperature: temp,
        top_p,
        ..GenerationOptions::default()
    };
    let _ = opts.validate();

    // 2. LoRA adapter geometry validation and bounded merge.
    let rank = usize::from(data[0] % 5);
    let in_f = usize::from(data[1] % 9);
    let out_f = usize::from(data[2] % 9);
    let a_len = rank.saturating_mul(in_f);
    let b_len = out_f.saturating_mul(rank);
    let a: Vec<f32> = (0..a_len)
        .map(|i| f32::from(*data.get(8 + i).unwrap_or(&0)) * 0.01)
        .collect();
    let b: Vec<f32> = (0..b_len)
        .map(|i| f32::from(*data.get(8 + a_len + i).unwrap_or(&0)) * 0.01)
        .collect();
    if let Ok(adapter) = LoraAdapter::new("blk.0.attn_q.weight", rank, temp.abs() + 0.5, a, b) {
        let base = vec![0.1f32; in_f.saturating_mul(out_f)];
        let _ = adapter.merge(&base);
    }

    // 3. GGUF-embedded tokenizer extraction on arbitrary GGUF bytes.
    if let Ok(file) = GgufFile::from_bytes(data)
        && let Ok(tokenizer) = Tokenizer::from_header(file.header())
        && let Ok(ids) = tokenizer.encode("hello", false)
    {
        let _ = tokenizer.decode(&ids);
    }
});
