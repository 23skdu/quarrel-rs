//! End-to-end integration tests for `quarrel-server`'s mounted Arrow Flight server and
//! Longbow live embedding export (`P13-02`).

use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use arrow_flight::{
    Action, FlightClient, FlightDescriptor, Ticket, encode::FlightDataEncoderBuilder,
};
use futures::{TryStreamExt, stream};
use quarrel_api::InferenceService;
use quarrel_core::{
    BlockId, GenerateRequest, KvBlock, KvDtype, ModelId, RequestId, SamplingParams,
};
use quarrel_flight::{
    EMBED_PATH, GENERATE_PATH, HEALTH_ACTION, KV_BLOCKS_PATH, LongbowConfig, decode_embedding,
    decode_generate_response, decode_kv_block, encode_embed_request, encode_generate_request,
    encode_kv_block,
};
use quarrel_gguf::{DType, GgufVersion, GgufWriter, MetadataValue};
use quarrel_server::{
    config::Config,
    flight::{
        build_flight_service, export_embeddings_to_longbow, longbow_config_from_server,
        serve_flight,
    },
};
use tokio::{net::TcpListener, sync::oneshot};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "quarrel-server-flight-{tag}-{}-{id}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn det_weights(seed: usize, rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols)
        .map(|i| (((i + seed * 17) % 19) as f32 - 9.0) * 0.04)
        .collect()
}

fn write_tiny_gguf(path: &Path) {
    let vocab = 16usize;
    let hidden = 16usize;
    let intermediate = 32usize;
    let heads = 2usize;
    let kv_heads = 2usize;
    let head_dim = 8usize;
    let qdim = heads * head_dim;
    let kdim = kv_heads * head_dim;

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
        .set_metadata("llama.context_length", MetadataValue::Uint32(32))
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
        .set_metadata(
            "llama.attention.layer_norm_rms_epsilon",
            MetadataValue::Float32(1e-5),
        )
        .unwrap();
    writer
        .set_metadata("llama.rope.freq_base", MetadataValue::Float32(10_000.0))
        .unwrap();
    writer
        .set_metadata(
            "tokenizer.ggml.model",
            MetadataValue::String("llama".to_owned()),
        )
        .unwrap();
    let tokens: Vec<MetadataValue> = (0..vocab)
        .map(|i| match i {
            0 => MetadataValue::String("<unk>".to_owned()),
            1 => MetadataValue::String("<s>".to_owned()),
            2 => MetadataValue::String("</s>".to_owned()),
            _ => MetadataValue::String(format!("\u{2581}t{i}")),
        })
        .collect();
    let scores: Vec<MetadataValue> = (0..vocab).map(|_| MetadataValue::Float32(0.0)).collect();
    writer
        .set_metadata("tokenizer.ggml.tokens", MetadataValue::Array(tokens))
        .unwrap();
    writer
        .set_metadata("tokenizer.ggml.scores", MetadataValue::Array(scores))
        .unwrap();
    writer
        .set_metadata("tokenizer.ggml.bos_token_id", MetadataValue::Uint32(1))
        .unwrap();
    writer
        .set_metadata("tokenizer.ggml.eos_token_id", MetadataValue::Uint32(2))
        .unwrap();

    let ones_hidden = vec![1.0f32; hidden];
    writer
        .add_tensor(
            "token_embd.weight",
            vec![hidden as u64, vocab as u64],
            DType::F32,
            f32_bytes(&det_weights(1, vocab, hidden)),
        )
        .unwrap();
    writer
        .add_tensor(
            "output_norm.weight",
            vec![hidden as u64],
            DType::F32,
            f32_bytes(&ones_hidden),
        )
        .unwrap();
    writer
        .add_tensor(
            "blk.0.attn_norm.weight",
            vec![hidden as u64],
            DType::F32,
            f32_bytes(&ones_hidden),
        )
        .unwrap();
    writer
        .add_tensor(
            "blk.0.ffn_norm.weight",
            vec![hidden as u64],
            DType::F32,
            f32_bytes(&ones_hidden),
        )
        .unwrap();
    writer
        .add_tensor(
            "blk.0.attn_q.weight",
            vec![hidden as u64, qdim as u64],
            DType::F32,
            f32_bytes(&det_weights(2, qdim, hidden)),
        )
        .unwrap();
    writer
        .add_tensor(
            "blk.0.attn_k.weight",
            vec![hidden as u64, kdim as u64],
            DType::F32,
            f32_bytes(&det_weights(3, kdim, hidden)),
        )
        .unwrap();
    writer
        .add_tensor(
            "blk.0.attn_v.weight",
            vec![hidden as u64, kdim as u64],
            DType::F32,
            f32_bytes(&det_weights(4, kdim, hidden)),
        )
        .unwrap();
    writer
        .add_tensor(
            "blk.0.attn_output.weight",
            vec![qdim as u64, hidden as u64],
            DType::F32,
            f32_bytes(&det_weights(5, hidden, qdim)),
        )
        .unwrap();
    writer
        .add_tensor(
            "blk.0.ffn_gate.weight",
            vec![hidden as u64, intermediate as u64],
            DType::F32,
            f32_bytes(&det_weights(6, intermediate, hidden)),
        )
        .unwrap();
    writer
        .add_tensor(
            "blk.0.ffn_up.weight",
            vec![hidden as u64, intermediate as u64],
            DType::F32,
            f32_bytes(&det_weights(7, intermediate, hidden)),
        )
        .unwrap();
    writer
        .add_tensor(
            "blk.0.ffn_down.weight",
            vec![intermediate as u64, hidden as u64],
            DType::F32,
            f32_bytes(&det_weights(8, hidden, intermediate)),
        )
        .unwrap();

    let mut file = std::fs::File::create(path).unwrap();
    writer.write_to(&mut file).unwrap();
}

#[tokio::test]
async fn mounted_flight_server_executes_native_gguf_kv_blocks_and_embed() {
    let dir = temp_dir("native");
    let model_path = dir.join("reference.gguf");
    write_tiny_gguf(&model_path);

    let inference = Arc::new(InferenceService::new(dir.clone()));
    let flight_service = build_flight_service(Arc::clone(&inference));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

    let server_task = tokio::spawn(async move {
        serve_flight(listener, flight_service, async move {
            let _ = shutdown_rx.await;
        })
        .await
        .unwrap();
    });

    let channel = tonic::transport::Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = FlightClient::new(channel);

    // 1. Health action reports native runtime backend + schema hashes.
    let health_results: Vec<_> = client
        .do_action(Action::new(HEALTH_ACTION, bytes::Bytes::new()))
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let health_json = String::from_utf8(health_results[0].to_vec()).unwrap();
    assert!(health_json.contains("quarrel-runtime"), "{health_json}");
    assert!(health_json.contains("\"ready\":true"), "{health_json}");

    // 2. /quarrel/v1/generate routes real GGUF through quarrel-runtime and matches direct call.
    let params = SamplingParams {
        temperature: 0.0,
        max_tokens: 4,
        ..SamplingParams::new()
    };
    let req = GenerateRequest::new(
        RequestId::new("flight-native-1").unwrap(),
        ModelId::new("reference").unwrap(),
        vec![1, 3, 4],
        params.clone(),
        false,
    )
    .unwrap();
    let batch = encode_generate_request(&req).unwrap();
    let encoded = FlightDataEncoderBuilder::new()
        .with_schema(batch.schema())
        .with_flight_descriptor(Some(FlightDescriptor::new_path(vec![
            GENERATE_PATH.to_owned(),
        ])))
        .build(stream::iter(vec![Ok(batch)]));
    let put_results: Vec<_> = client
        .do_put(encoded)
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(put_results[0].app_metadata, "flight-native-1");

    let out_batches: Vec<_> = client
        .do_get(Ticket::new("flight-native-1"))
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let flight_tokens: Vec<i32> = out_batches
        .iter()
        .flat_map(|b| decode_generate_response(b).unwrap())
        .map(|t| t.id)
        .collect();
    assert!(!flight_tokens.is_empty());

    // Direct native tokens with the same prompt must match identically (greedy).
    let direct = inference
        .generate_native_tokens("reference", &[1, 3, 4], &params, 0, 4)
        .unwrap()
        .expect("reference should run on native runtime");
    let direct_ids: Vec<i32> = direct.into_iter().map(|t| t.id).collect();
    assert_eq!(flight_tokens, direct_ids);

    // 3. /quarrel/v1/kv/blocks round-trips raw KV bytes without copy/loss.
    let kv_block = KvBlock::new(
        RequestId::new("kv-req-1").unwrap(),
        BlockId::new(7),
        2,
        KvDtype::F16,
        vec![0xde, 0xad, 0xbe, 0xef, 0x01, 0x02, 0x03, 0x04],
    );
    let kv_batch = encode_kv_block(&kv_block).unwrap();
    let kv_encoded = FlightDataEncoderBuilder::new()
        .with_schema(kv_batch.schema())
        .with_flight_descriptor(Some(FlightDescriptor::new_path(vec![
            KV_BLOCKS_PATH.to_owned(),
        ])))
        .build(stream::iter(vec![Ok(kv_batch)]));
    let kv_put: Vec<_> = client
        .do_put(kv_encoded)
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(kv_put[0].app_metadata, "kv-req-1");

    let kv_out: Vec<_> = client
        .do_get(Ticket::new("kv-req-1"))
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(kv_out.len(), 1);
    let roundtrip = decode_kv_block(&kv_out[0]).unwrap();
    assert_eq!(roundtrip, kv_block);

    // 4. /quarrel/v1/embed round-trips over the same mounted server.
    let embed_batch = encode_embed_request(&RequestId::new("emb-1").unwrap(), 5).unwrap();
    let embed_encoded = FlightDataEncoderBuilder::new()
        .with_schema(embed_batch.schema())
        .with_flight_descriptor(Some(FlightDescriptor::new_path(vec![
            EMBED_PATH.to_owned(),
            "128".to_owned(),
        ])))
        .build(stream::iter(vec![Ok(embed_batch)]));
    let _: Vec<_> = client
        .do_put(embed_encoded)
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let embed_out: Vec<_> = client
        .do_get(Ticket::new("emb-1"))
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let (id, tok, values) = decode_embedding(&embed_out[0]).unwrap();
    assert_eq!(id, "emb-1");
    assert_eq!(tok, 5);
    assert_eq!(values.len(), 128);

    let _ = shutdown_tx.send(());
    server_task.await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn longbow_config_and_export_validation() {
    use clap::Parser;
    let cfg = Config::parse_from(["quarrel", "--longbow-endpoint", "http://127.0.0.1:3000"]);
    let lb = longbow_config_from_server(&cfg).expect("longbow config derived");
    assert_eq!(lb.data_uri, "http://127.0.0.1:3000");
    assert_eq!(lb.meta_uri, "http://127.0.0.1:3001");

    let empty = export_embeddings_to_longbow(lb.clone(), "m".to_owned(), Vec::new())
        .await
        .unwrap();
    assert_eq!(empty, 0);

    let mismatch = export_embeddings_to_longbow(
        LongbowConfig::default(),
        "m".to_owned(),
        vec![vec![1.0, 2.0], vec![3.0]],
    )
    .await;
    assert!(mismatch.is_err());
}
