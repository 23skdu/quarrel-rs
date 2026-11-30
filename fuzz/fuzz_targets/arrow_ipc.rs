#![no_main]

use libfuzzer_sys::fuzz_target;

use quarrel_flight::{
    LongbowDtype, decode_embed_request_rows_with_dim, decode_generate_request_view,
    decode_kv_block, embed_request_schema, embed_request_schema_with_dim, embed_response_schema,
    generate_request_schema, ipc_to_batch, kv_blocks_schema, validate_longbow_export_batch,
};

// Arrow IPC bytes arrive from other Agents over Flight. Decoding arbitrary bytes must stay inside
// the typed FlightError path; the helper catches panics from the Arrow decoder as a backstop.
fuzz_target!(|data: &[u8]| {
    let tag = data.first().copied().unwrap_or(0);
    let schema = match tag {
        1 => embed_request_schema(),
        2 => kv_blocks_schema(),
        3 => embed_request_schema_with_dim(),
        4 => embed_response_schema(),
        _ => generate_request_schema(),
    };
    if let Ok(batch) = ipc_to_batch(data, schema) {
        let _ = decode_generate_request_view(&batch);
        let _ = decode_embed_request_rows_with_dim(&batch);
        let _ = decode_kv_block(&batch);
        let _ = validate_longbow_export_batch(&batch, 384, LongbowDtype::Float32);
        let _ = validate_longbow_export_batch(&batch, 384, LongbowDtype::TurboQuant);
    }
});
