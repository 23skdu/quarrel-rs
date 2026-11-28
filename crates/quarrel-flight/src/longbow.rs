//! Longbow zero-copy Arrow Flight streaming and parity helpers (Phase 12).
//!
//! Implements Longbow's split-port Arrow Flight model:
//!
//! - **Data Server (default `:3000`)**: high-throughput `DoPut` ingestion and
//!   `DoGet` vector search / bulk retrieval.
//! - **Meta Server (default `:3001`)**: lightweight discovery (`ListFlights`,
//!   `GetFlightInfo`, `DoAction`) kept off the heavy I/O path.
//!
//! Embedding batches carry Arrow schema-level metadata (`quarrel.model_id`,
//! `quarrel.dimension`, `quarrel.dtype`, `quarrel.corpus_tag`) and share the
//! caller's `Float32Array` buffer directly with zero payload copies.

use std::{collections::HashMap, str::FromStr, sync::Arc};

use arrow::{
    array::{
        Array, FixedSizeListArray, Float32Array, Float32Builder, Int64Array, Int64Builder,
        UInt8Array, UInt8Builder,
    },
    datatypes::{DataType, Field, Metadata, Schema, SchemaRef},
    record_batch::RecordBatch,
};
use arrow_flight::{
    Action, Criteria, FlightClient, FlightDescriptor, FlightInfo, Ticket,
    encode::FlightDataEncoderBuilder, flight_service_client::FlightServiceClient,
};
use bytes::Bytes;
use futures::{StreamExt, TryStreamExt};
use quarrel_simd::turboquant::{dequantize_turbo_quant, polar_quant};
use serde::{Deserialize, Serialize};
use tonic::transport::{Channel, Endpoint};

use crate::{FlightError, MAX_EMBEDDING_DIM, compute_pooled_embedding};

/// Default Longbow data-plane Arrow Flight URI (`DoPut` / `DoGet`).
pub const DEFAULT_LONGBOW_DATA_URI: &str = "http://127.0.0.1:3000";

/// Default Longbow meta-plane Arrow Flight URI (`ListFlights` / `GetFlightInfo` / `DoAction`).
pub const DEFAULT_LONGBOW_META_URI: &str = "http://127.0.0.1:3001";

/// Environment variable configuring the Longbow data-plane endpoint.
pub const LONGBOW_ENDPOINT_ENV: &str = "QUARREL_LONGBOW_ENDPOINT";

/// Environment variable overriding the Longbow meta-plane endpoint.
pub const LONGBOW_META_ENDPOINT_ENV: &str = "QUARREL_LONGBOW_META_ENDPOINT";

/// Primary retrieval widths shared between `quarrel-rs` and Longbow's SIMD kernels.
pub const LONGBOW_PRIMARY_DIMS: &[usize] = &[128, 384, 768];

/// Schema metadata key identifying the producing embedding model.
pub const META_MODEL_ID: &str = "quarrel.model_id";

/// Schema metadata key recording the vector width `D`.
pub const META_DIMENSION: &str = "quarrel.dimension";

/// Schema metadata key recording the wire vector dtype (`float32` or `turboquant`).
pub const META_DTYPE: &str = "quarrel.dtype";

/// Schema metadata key tagging the source corpus / dataset partition.
pub const META_CORPUS_TAG: &str = "quarrel.corpus_tag";

/// Schema metadata key recording the TurboQuant bit width when `dtype == turboquant`.
pub const META_TURBOQUANT_BITS: &str = "quarrel.turboquant_bits";

/// Vector wire encoding exported to Longbow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LongbowDtype {
    /// Uncompressed IEEE-754 single-precision floating point (`FixedSizeList<Float32, D>`).
    Float32,
    /// PolarQuant + QJL TurboQuant encoded vector (`FixedSizeList<UInt8, D>` + `scale: Float32`).
    TurboQuant,
}

impl LongbowDtype {
    /// Canonical lowercase dtype wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Float32 => "float32",
            Self::TurboQuant => "turboquant",
        }
    }
}

impl FromStr for LongbowDtype {
    type Err = FlightError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "float32" | "f32" => Ok(Self::Float32),
            "turboquant" | "tq" => Ok(Self::TurboQuant),
            other => Err(FlightError::InvalidArgument(format!(
                "unsupported Longbow vector dtype: {other}"
            ))),
        }
    }
}

/// Split-port connection configuration for a Longbow cluster.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LongbowConfig {
    /// Data-plane URI for heavy I/O (`DoPut`, `DoGet`), typically port `3000`.
    pub data_uri: String,
    /// Meta-plane URI for discovery/control (`ListFlights`, `GetFlightInfo`, `DoAction`), typically port `3001`.
    pub meta_uri: String,
    /// Target Longbow dataset name.
    pub dataset: String,
    /// Embedding model identifier stamped onto exported Arrow schemas.
    pub model_id: String,
    /// Corpus tag stamped onto exported Arrow schemas.
    pub corpus_tag: String,
}

impl Default for LongbowConfig {
    fn default() -> Self {
        Self {
            data_uri: DEFAULT_LONGBOW_DATA_URI.to_owned(),
            meta_uri: DEFAULT_LONGBOW_META_URI.to_owned(),
            dataset: "quarrel-embeddings".to_owned(),
            model_id: "quarrel-embed-v1".to_owned(),
            corpus_tag: "default".to_owned(),
        }
    }
}

impl LongbowConfig {
    /// Construct a split-port configuration from explicit data and meta URIs.
    #[must_use]
    pub fn new(
        data_uri: impl Into<String>,
        meta_uri: impl Into<String>,
        dataset: impl Into<String>,
    ) -> Self {
        Self {
            data_uri: data_uri.into(),
            meta_uri: meta_uri.into(),
            dataset: dataset.into(),
            ..Self::default()
        }
    }

    /// Derive the default meta URI from a data URI by incrementing its TCP port by 1
    /// (for example `http://127.0.0.1:3000` -> `http://127.0.0.1:3001`).
    #[must_use]
    pub fn derive_meta_uri(data_uri: &str) -> String {
        if let Some((prefix, port_str)) = data_uri.rsplit_once(':')
            && let Ok(port) = port_str.trim_end_matches('/').parse::<u16>()
            && let Some(meta_port) = port.checked_add(1)
        {
            return format!("{prefix}:{meta_port}");
        }
        DEFAULT_LONGBOW_META_URI.to_owned()
    }

    /// Read configuration from `QUARREL_LONGBOW_ENDPOINT` (and optional
    /// `QUARREL_LONGBOW_META_ENDPOINT`). Returns `None` when unset or empty.
    #[must_use]
    pub fn from_env() -> Option<Self> {
        let data_uri = std::env::var(LONGBOW_ENDPOINT_ENV).ok()?;
        let data_uri = data_uri.trim().to_owned();
        if data_uri.is_empty() {
            return None;
        }
        let meta_uri = std::env::var(LONGBOW_META_ENDPOINT_ENV)
            .ok()
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| Self::derive_meta_uri(&data_uri));
        Some(Self {
            data_uri,
            meta_uri,
            ..Self::default()
        })
    }
}

/// Row-group / schema metadata carried on every Longbow export batch (P12-01).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LongbowBatchMetadata {
    /// Embedding model identifier.
    pub model_id: String,
    /// Vector dimension `D`.
    pub dimension: usize,
    /// Wire vector encoding (`float32` or `turboquant`).
    pub dtype: LongbowDtype,
    /// Logical corpus tag.
    pub corpus_tag: String,
    /// Bit width for `turboquant` batches (`2`, `4`, or `8`), omitted for `float32`.
    pub turboquant_bits: Option<usize>,
}

impl LongbowBatchMetadata {
    /// Construct metadata for an uncompressed `float32` embedding batch.
    #[must_use]
    pub fn float32(
        model_id: impl Into<String>,
        dimension: usize,
        corpus_tag: impl Into<String>,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            dimension,
            dtype: LongbowDtype::Float32,
            corpus_tag: corpus_tag.into(),
            turboquant_bits: None,
        }
    }

    /// Construct metadata for a `turboquant`-encoded embedding batch.
    #[must_use]
    pub fn turboquant(
        model_id: impl Into<String>,
        dimension: usize,
        bits: usize,
        corpus_tag: impl Into<String>,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            dimension,
            dtype: LongbowDtype::TurboQuant,
            corpus_tag: corpus_tag.into(),
            turboquant_bits: Some(bits),
        }
    }

    /// Convert to Arrow schema key/value metadata.
    #[must_use]
    pub fn to_arrow_metadata(&self) -> HashMap<String, String> {
        let mut map = HashMap::with_capacity(5);
        map.insert(META_MODEL_ID.to_owned(), self.model_id.clone());
        map.insert(META_DIMENSION.to_owned(), self.dimension.to_string());
        map.insert(META_DTYPE.to_owned(), self.dtype.as_str().to_owned());
        map.insert(META_CORPUS_TAG.to_owned(), self.corpus_tag.clone());
        if let Some(bits) = self.turboquant_bits {
            map.insert(META_TURBOQUANT_BITS.to_owned(), bits.to_string());
        }
        map
    }

    /// Parse and validate metadata attached to an Arrow schema.
    ///
    /// # Errors
    ///
    /// Returns [`FlightError::InvalidArgument`] if any required key is missing or malformed.
    pub fn from_arrow_metadata(map: &Metadata) -> Result<Self, FlightError> {
        let lookup = |key: &str| map.get(key);
        let model_id = lookup(META_MODEL_ID)
            .filter(|v| !v.is_empty())
            .cloned()
            .ok_or_else(|| {
                FlightError::InvalidArgument(format!("missing schema metadata key {META_MODEL_ID}"))
            })?;
        let dim_str = lookup(META_DIMENSION).ok_or_else(|| {
            FlightError::InvalidArgument(format!("missing schema metadata key {META_DIMENSION}"))
        })?;
        let dimension = dim_str.parse::<usize>().map_err(|_| {
            FlightError::InvalidArgument(format!("invalid {META_DIMENSION} value: {dim_str}"))
        })?;
        if dimension == 0 || dimension > MAX_EMBEDDING_DIM {
            return Err(FlightError::InvalidArgument(format!(
                "Longbow metadata dimension must be in 1..={MAX_EMBEDDING_DIM}, got {dimension}"
            )));
        }
        let dtype_str = lookup(META_DTYPE).ok_or_else(|| {
            FlightError::InvalidArgument(format!("missing schema metadata key {META_DTYPE}"))
        })?;
        let dtype = LongbowDtype::from_str(dtype_str)?;
        let corpus_tag = lookup(META_CORPUS_TAG)
            .filter(|v| !v.is_empty())
            .cloned()
            .ok_or_else(|| {
                FlightError::InvalidArgument(format!(
                    "missing schema metadata key {META_CORPUS_TAG}"
                ))
            })?;
        let turboquant_bits = match lookup(META_TURBOQUANT_BITS) {
            Some(raw) => {
                let parsed = raw.parse::<usize>().map_err(|_| {
                    FlightError::InvalidArgument(format!(
                        "invalid {META_TURBOQUANT_BITS} value: {raw}"
                    ))
                })?;
                if !matches!(parsed, 2 | 4 | 8) {
                    return Err(FlightError::InvalidArgument(format!(
                        "turboquant bits must be 2, 4 or 8, got {parsed}"
                    )));
                }
                Some(parsed)
            }
            None => None,
        };
        Ok(Self {
            model_id,
            dimension,
            dtype,
            corpus_tag,
            turboquant_bits,
        })
    }
}

/// Build the Arrow schema for a Longbow `float32` vector `DoPut` batch.
///
/// # Errors
///
/// Returns [`FlightError::InvalidArgument`] when `dim` is outside `1..=MAX_EMBEDDING_DIM`
/// or `meta` disagrees with `dim` / `Float32`.
pub fn longbow_embedding_schema(
    dim: usize,
    meta: &LongbowBatchMetadata,
) -> Result<SchemaRef, FlightError> {
    if dim == 0 || dim > MAX_EMBEDDING_DIM {
        return Err(FlightError::InvalidArgument(format!(
            "Longbow embedding dimension must be in 1..={MAX_EMBEDDING_DIM}, got {dim}"
        )));
    }
    if meta.dimension != dim {
        return Err(FlightError::InvalidArgument(format!(
            "metadata dimension {} disagrees with schema dimension {dim}",
            meta.dimension
        )));
    }
    if meta.dtype != LongbowDtype::Float32 {
        return Err(FlightError::InvalidArgument(format!(
            "expected float32 metadata dtype, got {}",
            meta.dtype.as_str()
        )));
    }
    let dim_i32 = i32::try_from(dim)
        .map_err(|_| FlightError::InvalidArgument("dimension overflows i32".into()))?;
    Ok(Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("id", DataType::Int64, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    dim_i32,
                ),
                false,
            ),
        ],
        meta.to_arrow_metadata(),
    )))
}

/// Build the Arrow schema for a Longbow `turboquant` vector `DoPut` batch.
///
/// # Errors
///
/// Returns [`FlightError::InvalidArgument`] when `dim` is outside `1..=MAX_EMBEDDING_DIM`
/// or `meta` disagrees with `dim` / `TurboQuant`.
pub fn longbow_turboquant_schema(
    dim: usize,
    meta: &LongbowBatchMetadata,
) -> Result<SchemaRef, FlightError> {
    if dim == 0 || dim > MAX_EMBEDDING_DIM {
        return Err(FlightError::InvalidArgument(format!(
            "Longbow turboquant dimension must be in 1..={MAX_EMBEDDING_DIM}, got {dim}"
        )));
    }
    if meta.dimension != dim {
        return Err(FlightError::InvalidArgument(format!(
            "metadata dimension {} disagrees with schema dimension {dim}",
            meta.dimension
        )));
    }
    if meta.dtype != LongbowDtype::TurboQuant {
        return Err(FlightError::InvalidArgument(format!(
            "expected turboquant metadata dtype, got {}",
            meta.dtype.as_str()
        )));
    }
    let dim_i32 = i32::try_from(dim)
        .map_err(|_| FlightError::InvalidArgument("dimension overflows i32".into()))?;
    Ok(Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("id", DataType::Int64, false),
            Field::new("scale", DataType::Float32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::UInt8, true)),
                    dim_i32,
                ),
                false,
            ),
        ],
        meta.to_arrow_metadata(),
    )))
}

/// Wrap an existing Arrow [`Int64Array`] of ids and [`Float32Array`] of row-major
/// vectors into a Longbow `RecordBatch` with **zero payload copies** (P12-01).
///
/// The returned `FixedSizeListArray` references `vectors`'s underlying Arrow buffer
/// directly without reallocating or copying the floats.
///
/// # Errors
///
/// Returns [`FlightError::InvalidArgument`] on dimension, length or null violations.
pub fn encode_longbow_f32_batch_zero_copy(
    ids: Int64Array,
    vectors: Float32Array,
    dim: usize,
    meta: &LongbowBatchMetadata,
) -> Result<RecordBatch, FlightError> {
    let schema = longbow_embedding_schema(dim, meta)?;
    if ids.null_count() != 0 || vectors.null_count() != 0 {
        return Err(FlightError::InvalidArgument(
            "Longbow export batch cannot contain null ids or vector elements".into(),
        ));
    }
    let expected = ids
        .len()
        .checked_mul(dim)
        .ok_or_else(|| FlightError::InvalidArgument("vector buffer length overflow".into()))?;
    if vectors.len() != expected {
        return Err(FlightError::InvalidArgument(format!(
            "vector float count {} != ids ({}) * dim ({dim})",
            vectors.len(),
            ids.len()
        )));
    }
    let dim_i32 = i32::try_from(dim)
        .map_err(|_| FlightError::InvalidArgument("dimension overflows i32".into()))?;
    let list = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Float32, true)),
        dim_i32,
        Arc::new(vectors),
        None,
    )?;
    Ok(RecordBatch::try_new(
        schema,
        vec![Arc::new(ids), Arc::new(list)],
    )?)
}

/// Convenience helper constructing a Longbow `float32` `RecordBatch` from Rust slices.
///
/// # Errors
///
/// Returns [`FlightError::InvalidArgument`] on dimension or length mismatches.
pub fn encode_longbow_f32_batch(
    ids: &[i64],
    flat_vectors: &[f32],
    dim: usize,
    meta: &LongbowBatchMetadata,
) -> Result<RecordBatch, FlightError> {
    let id_array = Int64Array::from(ids.to_vec());
    let vector_array = Float32Array::from(flat_vectors.to_vec());
    encode_longbow_f32_batch_zero_copy(id_array, vector_array, dim, meta)
}

/// Borrow the flat row-major float slice from a Longbow `float32` batch without copying.
///
/// # Errors
///
/// Returns [`FlightError::InvalidArgument`] or [`FlightError::MissingField`] if the
/// column layout does not match the `float32` Longbow schema.
pub fn longbow_f32_vector_slice(batch: &RecordBatch) -> Result<(&[f32], usize), FlightError> {
    let schema = batch.schema();
    let (index, field) = schema
        .column_with_name("vector")
        .ok_or(FlightError::MissingField("vector"))?;
    let DataType::FixedSizeList(_, width) = field.data_type() else {
        return Err(FlightError::InvalidArgument(
            "Longbow vector column must be a FixedSizeList".into(),
        ));
    };
    let dim = usize::try_from(*width).unwrap_or(0);
    if dim == 0 {
        return Err(FlightError::InvalidArgument(
            "Longbow vector dimension must be positive".into(),
        ));
    }
    let list = batch
        .column(index)
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .ok_or(FlightError::MissingField("vector"))?;
    let floats = list
        .values()
        .as_any()
        .downcast_ref::<Float32Array>()
        .ok_or_else(|| {
            FlightError::InvalidArgument("Longbow float32 vector items must be Float32".into())
        })?;
    if floats.null_count() != 0 {
        return Err(FlightError::InvalidArgument(
            "null value inside Longbow float32 vector".into(),
        ));
    }
    let total = dim
        .checked_mul(list.len())
        .ok_or_else(|| FlightError::InvalidArgument("Longbow vector buffer overflow".into()))?;
    let start = list.value_offset_at(0);
    let end = start.saturating_add(total);
    if end > floats.len() {
        return Err(FlightError::InvalidArgument(format!(
            "Longbow vector buffer too short: expected {total}, got {}",
            end.saturating_sub(start)
        )));
    }
    Ok((&floats.values().as_ref()[start..end], dim))
}

/// Validate a Longbow export batch against an expected dimension and dtype (P12-02).
///
/// Dimension or dtype mismatches always return a typed [`FlightError::InvalidArgument`]
/// rather than silently dropping or truncating batches.
///
/// # Errors
///
/// Returns [`FlightError::InvalidArgument`] if schema metadata, column types or vector
/// width disagree with `(expected_dim, expected_dtype)`.
pub fn validate_longbow_export_batch(
    batch: &RecordBatch,
    expected_dim: usize,
    expected_dtype: LongbowDtype,
) -> Result<LongbowBatchMetadata, FlightError> {
    let schema = batch.schema();
    let meta = LongbowBatchMetadata::from_arrow_metadata(schema.metadata())?;
    if meta.dimension != expected_dim {
        return Err(FlightError::InvalidArgument(format!(
            "dimension mismatch: expected {expected_dim}, got {}",
            meta.dimension
        )));
    }
    if meta.dtype != expected_dtype {
        return Err(FlightError::InvalidArgument(format!(
            "dtype mismatch: expected {}, got {}",
            expected_dtype.as_str(),
            meta.dtype.as_str()
        )));
    }
    let (vec_idx, vec_field) = schema
        .column_with_name("vector")
        .ok_or_else(|| FlightError::InvalidArgument("missing vector column".into()))?;
    let DataType::FixedSizeList(item_field, width) = vec_field.data_type() else {
        return Err(FlightError::InvalidArgument(
            "vector column must be FixedSizeList".into(),
        ));
    };
    let actual_dim = usize::try_from(*width).unwrap_or(0);
    if actual_dim != expected_dim {
        return Err(FlightError::InvalidArgument(format!(
            "FixedSizeList width mismatch: expected {expected_dim}, got {actual_dim}"
        )));
    }
    match expected_dtype {
        LongbowDtype::Float32 => {
            if item_field.data_type() != &DataType::Float32 {
                return Err(FlightError::InvalidArgument(format!(
                    "dtype mismatch: expected Float32 items, got {:?}",
                    item_field.data_type()
                )));
            }
            let _ = longbow_f32_vector_slice(batch)?;
        }
        LongbowDtype::TurboQuant => {
            if item_field.data_type() != &DataType::UInt8 {
                return Err(FlightError::InvalidArgument(format!(
                    "dtype mismatch: expected UInt8 items for turboquant, got {:?}",
                    item_field.data_type()
                )));
            }
            let Some((_, scale_field)) = schema.column_with_name("scale") else {
                return Err(FlightError::InvalidArgument(
                    "turboquant batch missing scale column".into(),
                ));
            };
            if scale_field.data_type() != &DataType::Float32 {
                return Err(FlightError::InvalidArgument(format!(
                    "turboquant scale column must be Float32, got {:?}",
                    scale_field.data_type()
                )));
            }
            let _ = batch
                .column(vec_idx)
                .as_any()
                .downcast_ref::<FixedSizeListArray>()
                .ok_or_else(|| {
                    FlightError::InvalidArgument("vector column downcast failed".into())
                })?;
        }
    }
    Ok(meta)
}

/// Encode `float32` vectors using the `quarrel-simd::turboquant` codec into a
/// Longbow `turboquant` `RecordBatch` (P12-02).
///
/// # Errors
///
/// Returns [`FlightError::InvalidArgument`] for invalid dimensions, bit widths,
/// lengths or non-finite inputs.
pub fn encode_longbow_turboquant_batch(
    ids: &[i64],
    flat_vectors: &[f32],
    dim: usize,
    bits: usize,
    meta: &LongbowBatchMetadata,
) -> Result<RecordBatch, FlightError> {
    if !matches!(bits, 2 | 4 | 8) {
        return Err(FlightError::InvalidArgument(format!(
            "turboquant bits must be 2, 4 or 8, got {bits}"
        )));
    }
    let schema = longbow_turboquant_schema(dim, meta)?;
    let expected = ids
        .len()
        .checked_mul(dim)
        .ok_or_else(|| FlightError::InvalidArgument("vector buffer length overflow".into()))?;
    if flat_vectors.len() != expected {
        return Err(FlightError::InvalidArgument(format!(
            "vector float count {} != ids ({}) * dim ({dim})",
            flat_vectors.len(),
            ids.len()
        )));
    }
    let dim_i32 = i32::try_from(dim)
        .map_err(|_| FlightError::InvalidArgument("dimension overflows i32".into()))?;

    let mut id_builder = Int64Builder::with_capacity(ids.len());
    let mut scale_builder = Float32Builder::with_capacity(ids.len());
    let mut code_builder = UInt8Builder::with_capacity(expected);

    for (row, &id) in ids.iter().enumerate() {
        let start = row * dim;
        let vec_slice = &flat_vectors[start..start + dim];
        let (quantized, scale, _residual) = polar_quant(vec_slice, &[], dim, bits)
            .map_err(|err| FlightError::InvalidArgument(err.to_string()))?;
        id_builder.append_value(id);
        scale_builder.append_value(scale);
        for q in quantized {
            code_builder.append_value(q as u8);
        }
    }

    let codes_array = code_builder.finish();
    let list = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::UInt8, true)),
        dim_i32,
        Arc::new(codes_array),
        None,
    )?;

    Ok(RecordBatch::try_new(
        schema,
        vec![
            Arc::new(id_builder.finish()),
            Arc::new(scale_builder.finish()),
            Arc::new(list),
        ],
    )?)
}

/// Decode a Longbow `turboquant` `RecordBatch` back to `(ids, reconstructed_f32_vectors)`.
///
/// # Errors
///
/// Returns [`FlightError::InvalidArgument`] if the batch fails validation or
/// dequantisation.
pub fn decode_longbow_turboquant_batch(
    batch: &RecordBatch,
) -> Result<(Vec<i64>, Vec<Vec<f32>>), FlightError> {
    let schema = batch.schema();
    let meta = LongbowBatchMetadata::from_arrow_metadata(schema.metadata())?;
    validate_longbow_export_batch(batch, meta.dimension, LongbowDtype::TurboQuant)?;

    let ids_col = batch
        .column(
            schema
                .index_of("id")
                .map_err(|_| FlightError::MissingField("id"))?,
        )
        .as_any()
        .downcast_ref::<Int64Array>()
        .ok_or(FlightError::MissingField("id"))?;
    let scale_col = batch
        .column(
            schema
                .index_of("scale")
                .map_err(|_| FlightError::MissingField("scale"))?,
        )
        .as_any()
        .downcast_ref::<Float32Array>()
        .ok_or(FlightError::MissingField("scale"))?;
    let vec_col = batch
        .column(
            schema
                .index_of("vector")
                .map_err(|_| FlightError::MissingField("vector"))?,
        )
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .ok_or(FlightError::MissingField("vector"))?;
    let raw_bytes = vec_col
        .values()
        .as_any()
        .downcast_ref::<UInt8Array>()
        .ok_or(FlightError::MissingField("vector.item"))?;

    let dim = meta.dimension;
    let mut ids = Vec::with_capacity(batch.num_rows());
    let mut vectors = Vec::with_capacity(batch.num_rows());
    let mut scratch = vec![0i8; dim];
    for row in 0..batch.num_rows() {
        ids.push(ids_col.value(row));
        let scale = scale_col.value(row);
        let start = vec_col.value_offset_at(row);
        let slice = &raw_bytes.values().as_ref()[start..start + dim];
        for (dst, &byte) in scratch.iter_mut().zip(slice.iter()) {
            *dst = byte as i8;
        }
        let decoded = dequantize_turbo_quant(&scratch, scale, &[], dim)
            .map_err(|err| FlightError::InvalidArgument(err.to_string()))?;
        vectors.push(decoded);
    }
    Ok((ids, vectors))
}

/// One vector-search result returned by Longbow or the brute-force baseline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchHit {
    /// Vector identifier.
    pub id: i64,
    /// Similarity or distance score (higher is more similar for cosine similarity).
    pub score: f32,
}

/// Longbow JSON search ticket transmitted over `DoGet`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LongbowSearchTicket {
    /// Dataset name to query.
    pub dataset: String,
    /// Operation name (`"search"`).
    pub operation: String,
    /// Number of nearest neighbours requested.
    pub k: usize,
    /// Query embedding vector.
    pub vector: Vec<f32>,
}

/// Arrow schema returned by Longbow vector search `DoGet` streams (`id: Int64`, `score: Float32`).
#[must_use]
pub fn longbow_search_result_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("score", DataType::Float32, false),
    ]))
}

/// Encode vector-search hits into a Longbow search-result `RecordBatch`.
///
/// # Errors
///
/// Returns [`FlightError::Arrow`] if Arrow cannot construct the batch.
pub fn encode_search_hits(hits: &[SearchHit]) -> Result<RecordBatch, FlightError> {
    let ids = Int64Array::from_iter_values(hits.iter().map(|h| h.id));
    let scores = Float32Array::from_iter_values(hits.iter().map(|h| h.score));
    Ok(RecordBatch::try_new(
        longbow_search_result_schema(),
        vec![Arc::new(ids), Arc::new(scores)],
    )?)
}

/// Decode vector-search hits from a Longbow `DoGet` result batch.
///
/// Accepts either `"score"` or `"distance"` as the float column name so both
/// cosine-similarity and distance-returning servers decode cleanly.
///
/// # Errors
///
/// Returns [`FlightError::MissingField`] or [`FlightError::InvalidArgument`] if
/// required columns are absent or malformed.
pub fn decode_search_hits(batch: &RecordBatch) -> Result<Vec<SearchHit>, FlightError> {
    let schema = batch.schema();
    let id_idx = schema
        .index_of("id")
        .map_err(|_| FlightError::MissingField("id"))?;
    let score_idx = schema
        .index_of("score")
        .or_else(|_| schema.index_of("distance"))
        .map_err(|_| FlightError::MissingField("score"))?;
    let ids = batch
        .column(id_idx)
        .as_any()
        .downcast_ref::<Int64Array>()
        .ok_or(FlightError::MissingField("id"))?;
    let scores = batch
        .column(score_idx)
        .as_any()
        .downcast_ref::<Float32Array>()
        .ok_or(FlightError::MissingField("score"))?;
    let mut hits = Vec::with_capacity(batch.num_rows());
    for row in 0..batch.num_rows() {
        hits.push(SearchHit {
            id: ids.value(row),
            score: scores.value(row),
        });
    }
    Ok(hits)
}

/// Split-port Arrow Flight client targeting Longbow's Data (`:3000`) and Meta (`:3001`) planes (P12-01).
#[derive(Debug, Clone)]
pub struct LongbowClient {
    config: LongbowConfig,
    data_channel: Channel,
    meta_channel: Channel,
}

impl LongbowClient {
    /// Connect independently to Longbow's data plane (`config.data_uri`) and
    /// meta plane (`config.meta_uri`).
    ///
    /// # Errors
    ///
    /// Returns [`FlightError::InvalidArgument`] for malformed URIs or
    /// [`FlightError::Transport`] when either endpoint is unreachable.
    pub async fn connect(config: LongbowConfig) -> Result<Self, FlightError> {
        let data_endpoint = Endpoint::from_shared(config.data_uri.clone()).map_err(|err| {
            FlightError::InvalidArgument(format!("invalid Longbow data URI: {err}"))
        })?;
        let meta_endpoint = Endpoint::from_shared(config.meta_uri.clone()).map_err(|err| {
            FlightError::InvalidArgument(format!("invalid Longbow meta URI: {err}"))
        })?;
        let data_channel = data_endpoint
            .connect()
            .await
            .map_err(|err| FlightError::Transport(format!("Longbow data connect failed: {err}")))?;
        let meta_channel = meta_endpoint
            .connect()
            .await
            .map_err(|err| FlightError::Transport(format!("Longbow meta connect failed: {err}")))?;
        Ok(Self {
            config,
            data_channel,
            meta_channel,
        })
    }

    /// Access the client's split-port configuration.
    #[must_use]
    pub fn config(&self) -> &LongbowConfig {
        &self.config
    }

    /// Stream an Arrow `RecordBatch` zero-copy to Longbow's **data server** (`DoPut`).
    ///
    /// Rejects dimension or dtype mismatches returned by the server as a typed
    /// [`FlightError::InvalidArgument`] (P12-02).
    ///
    /// # Errors
    ///
    /// Returns [`FlightError::InvalidArgument`] on invalid dataset/metadata or server
    /// schema rejection, and [`FlightError::Transport`] on transport errors.
    pub async fn do_put_batch(
        &self,
        dataset: &str,
        batch: RecordBatch,
    ) -> Result<Vec<Bytes>, FlightError> {
        if dataset.trim().is_empty() {
            return Err(FlightError::InvalidArgument(
                "Longbow dataset name must be non-empty".into(),
            ));
        }
        // Validate metadata locally before hitting the wire.
        let _ = LongbowBatchMetadata::from_arrow_metadata(batch.schema().metadata())?;

        let descriptor = FlightDescriptor::new_path(vec![dataset.to_owned()]);
        let uploads = FlightDataEncoderBuilder::new()
            .with_flight_descriptor(Some(descriptor))
            .build(futures::stream::iter(vec![Ok::<
                RecordBatch,
                arrow_flight::error::FlightError,
            >(batch)]));

        let mut client = FlightClient::new(self.data_channel.clone());
        let mut results = client
            .do_put(uploads)
            .await
            .map_err(map_arrow_flight_error)?;
        let mut metadata = Vec::new();
        while let Some(item) = results.next().await {
            let put = item.map_err(map_arrow_flight_error)?;
            metadata.push(put.app_metadata);
        }
        Ok(metadata)
    }

    /// Query available datasets on Longbow's **meta server** (`ListFlights`).
    ///
    /// # Errors
    ///
    /// Returns [`FlightError::Transport`] if the meta RPC fails.
    pub async fn list_flights(
        &self,
        criteria_json: Option<&str>,
    ) -> Result<Vec<FlightInfo>, FlightError> {
        let mut client = FlightServiceClient::new(self.meta_channel.clone());
        let expression = criteria_json
            .map(|s| Bytes::from(s.as_bytes().to_vec()))
            .unwrap_or_default();
        let response = client
            .list_flights(Criteria { expression })
            .await
            .map_err(map_tonic_status)?;
        let mut stream = response.into_inner();
        let mut infos = Vec::new();
        while let Some(info) = stream.message().await.map_err(map_tonic_status)? {
            infos.push(info);
        }
        Ok(infos)
    }

    /// Retrieve schema and endpoint info for `dataset` from Longbow's **meta server** (`GetFlightInfo`).
    ///
    /// # Errors
    ///
    /// Returns [`FlightError::UnknownDescriptor`] if the dataset does not exist, or
    /// [`FlightError::Transport`] on network failures.
    pub async fn get_flight_info(&self, dataset: &str) -> Result<FlightInfo, FlightError> {
        let mut client = FlightServiceClient::new(self.meta_channel.clone());
        let descriptor = FlightDescriptor::new_path(vec![dataset.to_owned()]);
        let response = client
            .get_flight_info(descriptor)
            .await
            .map_err(map_tonic_status)?;
        Ok(response.into_inner())
    }

    /// Execute an administrative action on Longbow's **meta server** (`DoAction`).
    ///
    /// # Errors
    ///
    /// Returns [`FlightError::InvalidArgument`] or [`FlightError::Transport`] if the action fails.
    pub async fn do_action(
        &self,
        action_type: &str,
        body: impl Into<Bytes>,
    ) -> Result<Vec<Bytes>, FlightError> {
        let mut client = FlightServiceClient::new(self.meta_channel.clone());
        let response = client
            .do_action(Action {
                r#type: action_type.to_owned(),
                body: body.into(),
            })
            .await
            .map_err(map_tonic_status)?;
        let mut stream = response.into_inner();
        let mut bodies = Vec::new();
        while let Some(item) = stream.message().await.map_err(map_tonic_status)? {
            bodies.push(item.body);
        }
        Ok(bodies)
    }

    /// Execute a k-NN/ANN vector search via `DoGet` on Longbow's **data server**.
    ///
    /// # Errors
    ///
    /// Returns [`FlightError::InvalidArgument`] for invalid `k`/query or server rejection,
    /// and [`FlightError::Transport`] on network failures.
    pub async fn vector_search(
        &self,
        dataset: &str,
        query: &[f32],
        k: usize,
    ) -> Result<Vec<SearchHit>, FlightError> {
        if dataset.trim().is_empty() || query.is_empty() || k == 0 {
            return Err(FlightError::InvalidArgument(
                "vector_search requires non-empty dataset, non-empty query, and k > 0".into(),
            ));
        }
        let ticket_payload = serde_json::to_vec(&LongbowSearchTicket {
            dataset: dataset.to_owned(),
            operation: "search".to_owned(),
            k,
            vector: query.to_vec(),
        })
        .map_err(|err| FlightError::InvalidArgument(err.to_string()))?;

        let mut client = FlightClient::new(self.data_channel.clone());
        let stream = client
            .do_get(Ticket::new(ticket_payload))
            .await
            .map_err(map_arrow_flight_error)?;
        let batches: Vec<RecordBatch> =
            stream.try_collect().await.map_err(map_arrow_flight_error)?;
        let mut hits = Vec::new();
        for batch in &batches {
            hits.extend(decode_search_hits(batch)?);
        }
        Ok(hits)
    }
}

fn map_tonic_status(status: tonic::Status) -> FlightError {
    match status.code() {
        tonic::Code::InvalidArgument | tonic::Code::FailedPrecondition => {
            FlightError::InvalidArgument(status.message().to_owned())
        }
        tonic::Code::NotFound => FlightError::UnknownDescriptor(status.message().to_owned()),
        _ => FlightError::Transport(status.to_string()),
    }
}

fn map_arrow_flight_error(err: arrow_flight::error::FlightError) -> FlightError {
    match err {
        arrow_flight::error::FlightError::Tonic(status) => map_tonic_status(*status),
        other => FlightError::Transport(other.to_string()),
    }
}

/// Cosine similarity between two equal-length vectors (`f64` accumulation).
#[must_use]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if denom <= 0.0 || !denom.is_finite() {
        0.0
    } else {
        (dot / denom) as f32
    }
}

/// Squared Euclidean distance between two equal-length vectors (`f64` accumulation).
#[must_use]
pub fn l2_distance_squared(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum::<f64>() as f32
}

/// In-repo exact brute-force top-`k` cosine search baseline (P12-03 / P12-04).
#[must_use]
pub fn brute_force_topk(corpus: &[(i64, Vec<f32>)], query: &[f32], k: usize) -> Vec<SearchHit> {
    let mut scored: Vec<SearchHit> = corpus
        .iter()
        .map(|(id, vec)| SearchHit {
            id: *id,
            score: cosine_similarity(vec, query),
        })
        .collect();
    scored.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
    scored.truncate(k);
    scored
}

/// Compute `recall@k` comparing retrieved hits against a brute-force baseline.
#[must_use]
pub fn recall_at_k(expected: &[SearchHit], actual: &[SearchHit], k: usize) -> f64 {
    let target_k = k.min(expected.len());
    if target_k == 0 {
        return 1.0;
    }
    let expected_ids: std::collections::HashSet<i64> =
        expected.iter().take(target_k).map(|h| h.id).collect();
    let hits = actual
        .iter()
        .take(k)
        .filter(|h| expected_ids.contains(&h.id))
        .count();
    hits as f64 / target_k as f64
}

/// One deterministic codec parity case shared between `quarrel-rs` and Longbow (P12-02).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurboQuantParityCase {
    /// Human-readable case label (e.g. `dim128_bits8`).
    pub name: String,
    /// Vector width `D`.
    pub dimension: usize,
    /// PolarQuant bit depth (`4` or `8`).
    pub bits: usize,
    /// Seed token sequence used with [`compute_pooled_embedding`] to build the source vector.
    pub seed_tokens: Vec<i32>,
    /// PolarQuant output scale.
    pub scale: f32,
    /// First 16 signed quantised codes for fast spot-check across languages.
    pub quantized_prefix: Vec<i8>,
    /// FNV-1a 64-bit hex digest of the full quantised byte sequence.
    pub quantized_digest: String,
    /// FNV-1a 64-bit hex digest of the reconstructed `f32` little-endian bytes.
    pub reconstructed_digest: String,
    /// Cosine similarity between original and reconstructed vectors.
    pub cosine_similarity: f32,
    /// Maximum element-wise absolute reconstruction error.
    pub max_abs_error: f32,
}

/// Shared cross-project TurboQuant codec parity fixture (P12-02).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurboQuantParityFixture {
    /// Fixture format version.
    pub version: u32,
    /// Codec identifier (`"polar_quant_identity_rotation"`).
    pub codec: String,
    /// Canonical parity test cases across `128`, `384`, and `768` dimensions.
    pub cases: Vec<TurboQuantParityCase>,
}

/// Build the deterministic cross-project TurboQuant parity fixture across
/// `128`, `384`, and `768` dimensions at `4`-bit and `8`-bit precision.
///
/// # Errors
///
/// Returns [`FlightError::InvalidArgument`] if embedding or quantisation fails.
pub fn build_turboquant_parity_fixture() -> Result<TurboQuantParityFixture, FlightError> {
    let seed_tokens = vec![128_000, 271, 42, 7];
    let mut cases = Vec::new();
    for &dim in LONGBOW_PRIMARY_DIMS {
        let source = compute_pooled_embedding(&seed_tokens, dim)?;
        for bits in [4usize, 8usize] {
            let (quantized, scale, _residual) = polar_quant(&source, &[], dim, bits)
                .map_err(|err| FlightError::InvalidArgument(err.to_string()))?;
            let reconstructed = dequantize_turbo_quant(&quantized, scale, &[], dim)
                .map_err(|err| FlightError::InvalidArgument(err.to_string()))?;
            let cos = cosine_similarity(&source, &reconstructed);
            let max_abs_error = source
                .iter()
                .zip(reconstructed.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            cases.push(TurboQuantParityCase {
                name: format!("dim{dim}_bits{bits}"),
                dimension: dim,
                bits,
                seed_tokens: seed_tokens.clone(),
                scale,
                quantized_prefix: quantized.iter().take(16).copied().collect(),
                quantized_digest: fnv1a_i8_digest(&quantized),
                reconstructed_digest: fnv1a_f32_digest(&reconstructed),
                cosine_similarity: cos,
                max_abs_error,
            });
        }
    }
    Ok(TurboQuantParityFixture {
        version: 1,
        codec: "polar_quant_identity_rotation".to_owned(),
        cases,
    })
}

fn fnv1a_i8_digest(values: &[i8]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &v in values {
        hash ^= u64::from(v as u8);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

fn fnv1a_f32_digest(values: &[f32]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &v in values {
        for byte in v.to_bits().to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    format!("{hash:016x}")
}
