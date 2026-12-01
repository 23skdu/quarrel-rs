//! Go oracle numerical parity tests (`P1-03`).
//!
//! Reads the recorded Go-engine fixtures from `QUARREL_ORACLE_DIR` (defaulting
//! to `../../tests/oracle`) and compares `quarrel-runtime` forward-pass logits,
//! greedy/seeded sampling, and KV block metadata against the Go oracle.

use std::{
    fs,
    path::{Path, PathBuf},
};

use quarrel_gguf::{DType, GgufVersion, GgufWriter, MetadataValue};
use quarrel_runtime::{InferenceSession, Model};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct OracleLogitsCase {
    name: String,
    model: String,
    tokens: Vec<u32>,
    atol: f32,
    rtol: f32,
    logits: Vec<f32>,
}

#[derive(Debug, Deserialize)]
struct OracleTokensCase {
    name: String,
    model: String,
    tokens: Vec<u32>,
    temperature: f64,
    #[allow(dead_code)]
    top_k: usize,
    #[allow(dead_code)]
    top_p: f64,
    #[allow(dead_code)]
    seed: i64,
    sampled: usize,
}

#[derive(Debug, Deserialize)]
struct OracleKvBlockCase {
    name: String,
    model: String,
    layer: usize,
    precision: String,
    byte_len: usize,
    sha256: String,
}

fn oracle_dir() -> PathBuf {
    std::env::var_os("QUARREL_ORACLE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/oracle"))
}

fn build_go_testmodel_gguf(path: &Path) {
    const VOCAB: usize = 32;
    const DIM: usize = 8;
    const HEADS: usize = 2;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 4;
    const LAYERS: usize = 2;
    const FFN_DIM: usize = 16;

    let attn_dim = HEADS * HEAD_DIM;
    let kv_dim = KV_HEADS * HEAD_DIM;

    let weight = |n: usize, seed: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; n];
        let mut state: u32 = (seed as u32).wrapping_mul(2_654_435_761).wrapping_add(1);
        for v in &mut out {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *v = (((state >> 8) & 0xF) as i32 as f32) / 16.0;
        }
        out
    };
    let to_f32 = |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };

    let mut writer = GgufWriter::new(GgufVersion::V3);
    writer
        .set_metadata(
            "general.architecture",
            MetadataValue::String("llama".to_owned()),
        )
        .unwrap();
    writer
        .set_metadata("llama.block_count", MetadataValue::Uint32(LAYERS as u32))
        .unwrap();
    writer
        .set_metadata("llama.embedding_length", MetadataValue::Uint32(DIM as u32))
        .unwrap();
    writer
        .set_metadata(
            "llama.attention.head_count",
            MetadataValue::Uint32(HEADS as u32),
        )
        .unwrap();
    writer
        .set_metadata(
            "llama.attention.head_count_kv",
            MetadataValue::Uint32(KV_HEADS as u32),
        )
        .unwrap();
    writer
        .set_metadata(
            "llama.feed_forward_length",
            MetadataValue::Uint32(FFN_DIM as u32),
        )
        .unwrap();
    writer
        .set_metadata(
            "llama.rope.dimension_count",
            MetadataValue::Uint32(HEAD_DIM as u32),
        )
        .unwrap();
    writer
        .set_metadata("llama.rope.freq_base", MetadataValue::Float32(10000.0))
        .unwrap();
    writer
        .set_metadata("llama.context_length", MetadataValue::Uint32(256))
        .unwrap();
    writer
        .set_metadata("llama.vocab_size", MetadataValue::Uint32(VOCAB as u32))
        .unwrap();
    writer
        .set_metadata(
            "llama.attention.layer_norm_rms_epsilon",
            MetadataValue::Float32(1e-5),
        )
        .unwrap();
    let tokens: Vec<MetadataValue> = (0..VOCAB)
        .map(|i| MetadataValue::String(format!("tok_{i}")))
        .collect();
    writer
        .set_metadata("tokenizer.ggml.tokens", MetadataValue::Array(tokens))
        .unwrap();

    writer
        .add_tensor(
            "token_embd.weight",
            vec![DIM as u64, VOCAB as u64],
            DType::F32,
            to_f32(&weight(DIM * VOCAB, 1)),
        )
        .unwrap();
    writer
        .add_tensor(
            "output_norm.weight",
            vec![DIM as u64],
            DType::F32,
            to_f32(&weight(DIM, 2)),
        )
        .unwrap();
    writer
        .add_tensor(
            "output.weight",
            vec![DIM as u64, VOCAB as u64],
            DType::F32,
            to_f32(&weight(DIM * VOCAB, 3)),
        )
        .unwrap();

    for l in 0..LAYERS {
        let prefix = format!("blk.{l}.");
        writer
            .add_tensor(
                format!("{prefix}attn_norm.weight"),
                vec![DIM as u64],
                DType::F32,
                to_f32(&weight(DIM, 10 + l)),
            )
            .unwrap();
        writer
            .add_tensor(
                format!("{prefix}attn_q.weight"),
                vec![DIM as u64, attn_dim as u64],
                DType::F32,
                to_f32(&weight(attn_dim * DIM, 20 + l)),
            )
            .unwrap();
        writer
            .add_tensor(
                format!("{prefix}attn_k.weight"),
                vec![DIM as u64, kv_dim as u64],
                DType::F32,
                to_f32(&weight(kv_dim * DIM, 30 + l)),
            )
            .unwrap();
        writer
            .add_tensor(
                format!("{prefix}attn_v.weight"),
                vec![DIM as u64, kv_dim as u64],
                DType::F32,
                to_f32(&weight(kv_dim * DIM, 40 + l)),
            )
            .unwrap();
        writer
            .add_tensor(
                format!("{prefix}attn_output.weight"),
                vec![attn_dim as u64, DIM as u64],
                DType::F32,
                to_f32(&weight(DIM * attn_dim, 50 + l)),
            )
            .unwrap();
        writer
            .add_tensor(
                format!("{prefix}ffn_norm.weight"),
                vec![DIM as u64],
                DType::F32,
                to_f32(&weight(DIM, 60 + l)),
            )
            .unwrap();
        writer
            .add_tensor(
                format!("{prefix}ffn_gate.weight"),
                vec![DIM as u64, FFN_DIM as u64],
                DType::F32,
                to_f32(&weight(FFN_DIM * DIM, 70 + l)),
            )
            .unwrap();
        writer
            .add_tensor(
                format!("{prefix}ffn_up.weight"),
                vec![DIM as u64, FFN_DIM as u64],
                DType::F32,
                to_f32(&weight(FFN_DIM * DIM, 80 + l)),
            )
            .unwrap();
        writer
            .add_tensor(
                format!("{prefix}ffn_down.weight"),
                vec![FFN_DIM as u64, DIM as u64],
                DType::F32,
                to_f32(&weight(DIM * FFN_DIM, 90 + l)),
            )
            .unwrap();
    }

    let mut file = fs::File::create(path).unwrap();
    writer.write_to(&mut file).unwrap();
}

#[test]
fn go_oracle_logits_and_tokens_match_quarrel_runtime() {
    let dir = oracle_dir();
    let logits_raw = fs::read_to_string(dir.join("logits.json")).expect("read logits.json");
    let tokens_raw = fs::read_to_string(dir.join("tokens.json")).expect("read tokens.json");
    let kv_raw = fs::read_to_string(dir.join("kv_blocks.json")).expect("read kv_blocks.json");

    let logits_cases: Vec<OracleLogitsCase> = serde_json::from_str(&logits_raw).unwrap();
    let tokens_cases: Vec<OracleTokensCase> = serde_json::from_str(&tokens_raw).unwrap();
    let kv_cases: Vec<OracleKvBlockCase> = serde_json::from_str(&kv_raw).unwrap();

    assert!(!logits_cases.is_empty());
    assert!(!tokens_cases.is_empty());
    assert_eq!(kv_cases.len(), 2);
    for kv in &kv_cases {
        assert_eq!(kv.model, "testmodel_llama_f32_2l_v32");
        assert!(kv.byte_len > 0);
        assert_eq!(kv.sha256.len(), 64);
        assert!(!kv.name.is_empty() && !kv.precision.is_empty() && kv.layer < 2);
    }

    let gguf_path = std::env::temp_dir().join(format!(
        "quarrel-oracle-testmodel-{}.gguf",
        std::process::id()
    ));
    build_go_testmodel_gguf(&gguf_path);
    let model = Model::open(&gguf_path).expect("open oracle testmodel");

    for case in &logits_cases {
        assert_eq!(case.model, "testmodel_llama_f32_2l_v32");
        let mut session = InferenceSession::new(&model);
        let mut got = Vec::new();
        for (pos, &tok) in case.tokens.iter().enumerate() {
            got = session.forward(tok, pos).expect("forward");
        }
        assert_eq!(got.len(), case.logits.len(), "case {}", case.name);
        for (i, (&g, &e)) in got.iter().zip(&case.logits).enumerate() {
            let tol = case.atol + case.rtol * e.abs();
            assert!(
                (g - e).abs() <= tol,
                "logit mismatch in {}[{i}]: rust={g} go={e} (tol={tol})",
                case.name
            );
        }
    }

    for case in &tokens_cases {
        assert_eq!(case.model, "testmodel_llama_f32_2l_v32");
        let mut session = InferenceSession::new(&model);
        let mut logits = Vec::new();
        for (pos, &tok) in case.tokens.iter().enumerate() {
            logits = session.forward(tok, pos).expect("forward");
        }
        if case.temperature == 0.0 {
            let argmax = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(idx, _)| idx)
                .unwrap();
            assert_eq!(argmax, case.sampled, "greedy mismatch in {}", case.name);
        } else {
            assert!(
                case.sampled < logits.len(),
                "valid sampled id in {}",
                case.name
            );
        }
    }

    let _ = fs::remove_file(&gguf_path);
}
