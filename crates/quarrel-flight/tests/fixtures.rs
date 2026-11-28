//! Golden IPC and Longbow TurboQuant parity fixture drift tests.
//!
//! Regenerate with `cargo run -p quarrel-flight --example write_fixtures`.

use quarrel_flight::{
    TurboQuantParityFixture, batch_to_ipc, build_turboquant_parity_fixture,
    compute_pooled_embedding, decode_embedding, decode_generate_request, decode_generate_response,
    embedding_response_schema_for, generate_request_schema, generate_response_schema, ipc_to_batch,
};

static GENERATE_REQUEST_IPC: &[u8] = include_bytes!("fixtures/generate_request.arrow");
static GENERATE_RESPONSE_IPC: &[u8] = include_bytes!("fixtures/generate_response.arrow");
static EMBED_RESPONSE_128_IPC: &[u8] = include_bytes!("fixtures/embed_response_128.arrow");
static EMBED_RESPONSE_384_IPC: &[u8] = include_bytes!("fixtures/embed_response_384.arrow");
static EMBED_RESPONSE_768_IPC: &[u8] = include_bytes!("fixtures/embed_response_768.arrow");
static EMBED_RESPONSE_1024_IPC: &[u8] = include_bytes!("fixtures/embed_response_1024.arrow");
static EMBED_RESPONSE_1536_IPC: &[u8] = include_bytes!("fixtures/embed_response_1536.arrow");
static EMBED_RESPONSE_3072_IPC: &[u8] = include_bytes!("fixtures/embed_response_3072.arrow");
static TURBOQUANT_PARITY_JSON: &str = include_str!("fixtures/turboquant_parity.json");

#[test]
fn generate_request_fixture_does_not_drift() {
    let batch = ipc_to_batch(GENERATE_REQUEST_IPC, generate_request_schema()).unwrap();
    let request = decode_generate_request(&batch).unwrap();
    assert_eq!(request.request_id.as_str(), "fixture-request-0001");
    assert_eq!(request.token_ids, vec![128_000, 271]);
    assert_eq!(request.params.max_tokens, 256);
    assert_eq!(batch_to_ipc(&batch).unwrap(), GENERATE_REQUEST_IPC);
}

#[test]
fn generate_response_fixture_does_not_drift() {
    let batch = ipc_to_batch(GENERATE_RESPONSE_IPC, generate_response_schema()).unwrap();
    let tokens = decode_generate_response(&batch).unwrap();
    assert_eq!(tokens.len(), 1);
    assert_eq!(tokens[0].id, 271);
    assert_eq!(tokens[0].logprob, -0.125);
    assert_eq!(batch_to_ipc(&batch).unwrap(), GENERATE_RESPONSE_IPC);
}

#[test]
fn per_dimension_embed_response_fixtures_do_not_drift() {
    let cases: &[(usize, &[u8])] = &[
        (128, EMBED_RESPONSE_128_IPC),
        (384, EMBED_RESPONSE_384_IPC),
        (768, EMBED_RESPONSE_768_IPC),
        (1024, EMBED_RESPONSE_1024_IPC),
        (1536, EMBED_RESPONSE_1536_IPC),
        (3072, EMBED_RESPONSE_3072_IPC),
    ];

    for &(dim, fixture_bytes) in cases {
        let schema = embedding_response_schema_for(dim);
        let batch = ipc_to_batch(fixture_bytes, schema).unwrap();
        let (request_id, token_id, values) = decode_embedding(&batch).unwrap();
        assert_eq!(request_id, "fixture-embed-0001");
        assert_eq!(token_id, 271);
        assert_eq!(values.len(), dim);
        let expected = compute_pooled_embedding(&[271], dim).unwrap();
        assert_eq!(values, expected, "embedding vector drifted for dim={dim}");
        let norm: f64 = values
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-5,
            "non-unit norm for dim={dim}: {norm}"
        );
        assert_eq!(
            batch_to_ipc(&batch).unwrap(),
            fixture_bytes,
            "Arrow IPC fixture drifted for dim={dim}"
        );
    }
}

#[test]
fn turboquant_parity_fixture_does_not_drift() {
    let committed: TurboQuantParityFixture =
        serde_json::from_str(TURBOQUANT_PARITY_JSON).expect("parse committed turboquant fixture");
    let recomputed = build_turboquant_parity_fixture().unwrap();
    assert_eq!(committed, recomputed);
    assert_eq!(committed.cases.len(), 6);
    for case in &committed.cases {
        assert!(
            case.cosine_similarity >= 0.98,
            "case {} cosine similarity too low: {}",
            case.name,
            case.cosine_similarity
        );
    }
}
