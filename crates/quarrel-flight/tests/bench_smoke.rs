//! Small-shape smoke tests for the 250k x 384 (P4-08) and 250k x 768 (P12-05)
//! Arrow/IPC and Longbow zero-copy benchmark paths.

use std::sync::Arc;

use arrow::{
    array::{FixedSizeListArray, Float32Array, Int32Builder, Int64Array, StringBuilder},
    datatypes::{DataType, Field},
    record_batch::RecordBatch,
};
use quarrel_flight::{
    LONGBOW_PRIMARY_DIMS, LongbowBatchMetadata, LongbowDtype, batch_to_ipc,
    compute_pooled_embedding, embedding_matrix_values, embedding_response_schema_for,
    encode_longbow_f32_batch_zero_copy, ipc_to_batch, longbow_embedding_schema,
    longbow_f32_vector_slice, validate_longbow_export_batch,
};

const ROWS: usize = 8;

fn matrix_batch(rows: usize, dim: usize) -> RecordBatch {
    let values = Float32Array::from_iter_values((0..rows * dim).map(|index| (index % dim) as f32));
    let embeddings = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Float32, true)),
        i32::try_from(dim).unwrap(),
        Arc::new(values),
        None,
    )
    .unwrap();
    let mut request_ids = StringBuilder::new();
    let mut token_ids = Int32Builder::new();
    for row in 0..rows {
        request_ids.append_value("smoke");
        token_ids.append_value(i32::try_from(row).unwrap());
    }
    RecordBatch::try_new(
        embedding_response_schema_for(dim),
        vec![
            Arc::new(request_ids.finish()),
            Arc::new(token_ids.finish()),
            Arc::new(embeddings),
        ],
    )
    .unwrap()
}

#[test]
fn small_float_matrix_ipc_round_trip() {
    for &dim in &[16usize, 128, 384, 768] {
        let batch = matrix_batch(ROWS, dim);
        let ipc = batch_to_ipc(&batch).unwrap();
        let decoded = ipc_to_batch(&ipc, embedding_response_schema_for(dim)).unwrap();
        let values = embedding_matrix_values(&decoded).unwrap();
        assert_eq!(values.len(), ROWS * dim);
        assert_eq!(values[0], 0.0);
        assert_eq!(values[dim - 1], (dim - 1) as f32);
        assert_eq!(values[(ROWS - 1) * dim], 0.0);
    }
}

#[test]
fn longbow_zero_copy_matrix_round_trip_across_canonical_dims() {
    for &dim in LONGBOW_PRIMARY_DIMS {
        let mut flat = Vec::with_capacity(ROWS * dim);
        for row in 0..ROWS {
            flat.extend(compute_pooled_embedding(&[row as i32 + 1, 42], dim).unwrap());
        }
        let ids = Int64Array::from_iter_values(0..ROWS as i64);
        let vectors = Float32Array::from(flat);
        let original_ptr = vectors.values().as_ptr();
        let meta = LongbowBatchMetadata::float32("quarrel-embed-v1", dim, "smoke");

        let batch = encode_longbow_f32_batch_zero_copy(ids, vectors, dim, &meta).unwrap();
        let (borrowed, width) = longbow_f32_vector_slice(&batch).unwrap();
        assert_eq!(width, dim);
        assert_eq!(borrowed.len(), ROWS * dim);
        assert_eq!(
            borrowed.as_ptr(),
            original_ptr,
            "Longbow export batch must share the original Float32Array buffer (dim={dim})"
        );

        let validated = validate_longbow_export_batch(&batch, dim, LongbowDtype::Float32).unwrap();
        assert_eq!(validated, meta);

        let ipc = batch_to_ipc(&batch).unwrap();
        let schema = longbow_embedding_schema(dim, &meta).unwrap();
        let decoded = ipc_to_batch(&ipc, schema).unwrap();
        let (decoded_slice, decoded_dim) = longbow_f32_vector_slice(&decoded).unwrap();
        assert_eq!(decoded_dim, dim);
        assert_eq!(decoded_slice, borrowed);
    }
}
