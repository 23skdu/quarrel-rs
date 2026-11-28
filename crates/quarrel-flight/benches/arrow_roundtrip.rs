//! 250k x 384 (P4-08) and 250k x 768 (P12-05) f32 Arrow/IPC round-trip benchmarks.
//!
//! Each fixture is a canonical `FixedSizeList<Float32>` embedding matrix. The
//! benchmark times IPC encoding, IPC decode plus a borrowed slice read, and
//! Longbow zero-copy batch construction without converting payloads to JSON.

use std::{hint::black_box, sync::Arc, time::Duration};

use arrow::{
    array::{
        FixedSizeListArray, Float32Array, Int32Builder, Int64Array, RecordBatch, StringBuilder,
    },
    datatypes::{DataType, Field},
};
use criterion::{Criterion, criterion_group, criterion_main};
use quarrel_flight::{
    LongbowBatchMetadata, batch_to_ipc, embedding_matrix_values, embedding_response_schema_for,
    encode_longbow_f32_batch_zero_copy, ipc_to_batch, longbow_f32_vector_slice,
};

const ROWS: usize = 250_000;
const DIM_384: usize = 384;
const DIM_768: usize = 768;

fn matrix_batch(rows: usize, dim: usize) -> RecordBatch {
    let values = Float32Array::from_iter_values((0..rows * dim).map(|index| {
        let column = index % dim;
        (column as f32) * 0.001
    }));
    let embeddings = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Float32, true)),
        i32::try_from(dim).expect("dimension fits in i32"),
        Arc::new(values),
        None,
    )
    .expect("valid fixed-size list");

    let mut request_ids = StringBuilder::with_capacity(rows, rows.saturating_mul(8));
    let mut token_ids = Int32Builder::with_capacity(rows);
    for row in 0..rows {
        request_ids.append_value("bench");
        token_ids.append_value(i32::try_from(row).unwrap_or(i32::MAX));
    }

    RecordBatch::try_new(
        embedding_response_schema_for(dim),
        vec![
            Arc::new(request_ids.finish()),
            Arc::new(token_ids.finish()),
            Arc::new(embeddings),
        ],
    )
    .expect("valid matrix batch")
}

fn arrow_roundtrip(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("arrow_f32_matrix");
    group.sample_size(10);
    group.warm_up_time(Duration::from_millis(500));
    group.measurement_time(Duration::from_secs(3));

    for &(dim, enc_name, dec_name) in &[
        (
            DIM_384,
            "encode_ipc_250k_x_384",
            "decode_ipc_and_borrow_slices_250k_x_384",
        ),
        (
            DIM_768,
            "encode_ipc_250k_x_768",
            "decode_ipc_and_borrow_slices_250k_x_768",
        ),
    ] {
        let batch = matrix_batch(ROWS, dim);
        let ipc = batch_to_ipc(&batch).expect("encode benchmark fixture");
        let schema = embedding_response_schema_for(dim);

        group.bench_function(enc_name, |bencher| {
            bencher.iter(|| {
                let encoded = batch_to_ipc(black_box(&batch)).expect("encode batch");
                black_box(encoded.len());
            });
        });
        group.bench_function(dec_name, |bencher| {
            bencher.iter(|| {
                let decoded = ipc_to_batch(black_box(&ipc), schema.clone()).expect("decode batch");
                let values = embedding_matrix_values(&decoded).expect("borrow values");
                black_box(values.len());
                black_box(values[0]);
            });
        });
    }

    // P12-05 Longbow zero-copy wrap + borrowed read on a 250k x 768 corpus.
    let ids = Int64Array::from_iter_values(0..ROWS as i64);
    let vectors =
        Float32Array::from_iter_values((0..ROWS * DIM_768).map(|i| (i % DIM_768) as f32 * 0.001));
    let meta = LongbowBatchMetadata::float32("quarrel-embed-v1", DIM_768, "bench-250k");
    group.bench_function("longbow_zero_copy_wrap_250k_x_768", |bencher| {
        bencher.iter(|| {
            let batch = encode_longbow_f32_batch_zero_copy(
                black_box(ids.clone()),
                black_box(vectors.clone()),
                DIM_768,
                &meta,
            )
            .expect("zero-copy wrap");
            let (slice, width) = longbow_f32_vector_slice(&batch).expect("borrow slice");
            black_box((slice.len(), width, slice[0]));
        });
    });

    group.finish();
}

criterion_group!(benches, arrow_roundtrip);
criterion_main!(benches);
