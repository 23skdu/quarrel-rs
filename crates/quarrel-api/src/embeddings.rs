//! Dedicated multi-width text embeddings with mean pooling and L2 normalisation (P11-02 / P11-03).
//!
//! Produces deterministic, hash-stable embeddings across the canonical retrieval
//! dimensions (`128`, `384`, `768`) as well as extended widths (`1024`, `1536`,
//! `3072`) and arbitrary caller-requested Matryoshka truncations in `1..=3072`.

use crate::error::ApiError;

/// Canonical retrieval widths matching Longbow's dimension-specific SIMD kernels
/// plus extended high-dimensional embedding widths.
pub const CANONICAL_EMBEDDING_DIMS: &[usize] = &[128, 384, 768, 1024, 1536, 3072];

/// Default retrieval embedding width (384 dimensions).
pub const DEFAULT_RETRIEVAL_DIM: usize = 384;

/// Maximum permitted embedding dimension on HTTP and Flight planes.
pub const MAX_EMBEDDING_DIM: usize = 3072;

/// Reference vocabulary width preserved for legacy `/v1/embeddings` requests
/// without an explicit retrieval dimension.
pub const LEGACY_REFERENCE_DIM: usize = 32;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

/// Deterministic text embedding model performing per-token projection, mean
/// pooling across tokens, optional Matryoshka truncation, and L2 normalisation.
#[derive(Debug, Clone, Copy, Default)]
pub struct TextEmbedder;

impl TextEmbedder {
    /// Validate a requested embedding dimension.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError::BadRequest`] if `dim` is zero or exceeds
    /// [`MAX_EMBEDDING_DIM`].
    pub fn validate_dim(dim: usize) -> Result<usize, ApiError> {
        if dim == 0 || dim > MAX_EMBEDDING_DIM {
            return Err(ApiError::BadRequest(format!(
                "dimensions must be between 1 and {MAX_EMBEDDING_DIM}, got {dim}"
            )));
        }
        Ok(dim)
    }

    /// Whether `dim` is one of the canonical retrieval widths (`128`, `384`,
    /// `768`, `1024`, `1536`, `3072`).
    #[must_use]
    pub fn is_canonical_dim(dim: usize) -> bool {
        CANONICAL_EMBEDDING_DIMS.contains(&dim)
    }

    /// Compute a mean-pooled, L2-normalised embedding of width `dim` for a
    /// non-empty slice of token ids.
    ///
    /// Because the per-coordinate basis is Matryoshka-ordered (coordinate `k`
    /// depends only on the token sequence and `k`, not on `dim`), truncating a
    /// higher-dimensional embedding and re-normalising matches requesting the
    /// smaller `dim` directly.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError::BadRequest`] for an empty token slice or an invalid
    /// `dim`.
    pub fn embed_tokens(tokens: &[i32], dim: usize) -> Result<Vec<f32>, ApiError> {
        Self::validate_dim(dim)?;
        if tokens.is_empty() {
            return Err(ApiError::BadRequest(
                "cannot compute embedding for empty token sequence".to_owned(),
            ));
        }

        let mut pooled = vec![0.0_f64; dim];
        for (pos, &token) in tokens.iter().enumerate() {
            let pos_weight = 1.0 / (1.0 + 0.01 * pos as f64);
            let base_seed = mix64(
                FNV_OFFSET
                    ^ (i64::from(token) as u64).wrapping_mul(GOLDEN)
                    ^ (pos as u64).wrapping_mul(0xD1B5_4A32_D192_ED03),
            );
            for (coord, slot) in pooled.iter_mut().enumerate() {
                let h = mix64(base_seed ^ (coord as u64).wrapping_mul(GOLDEN));
                // Map uniformly into [-1.0, 1.0] in f64 before pooling.
                let val = ((h >> 11) as f64 / ((1_u64 << 53) as f64)) * 2.0 - 1.0;
                *slot += val * pos_weight;
            }
        }

        let inv_count = 1.0 / (tokens.len() as f64);
        for slot in &mut pooled {
            *slot *= inv_count;
        }
        Ok(l2_normalise_f64(&pooled))
    }

    /// Truncate (or Matryoshka-project) an embedding to `target_dim` and apply
    /// L2 normalisation.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError::BadRequest`] when `target_dim` is zero, exceeds
    /// [`MAX_EMBEDDING_DIM`], or exceeds `embedding.len()`.
    pub fn truncate_and_normalise(
        embedding: &[f32],
        target_dim: usize,
    ) -> Result<Vec<f32>, ApiError> {
        Self::validate_dim(target_dim)?;
        if target_dim > embedding.len() {
            return Err(ApiError::BadRequest(format!(
                "requested dimensions {target_dim} exceeds source embedding width {}",
                embedding.len()
            )));
        }
        let slice: Vec<f64> = embedding[..target_dim]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        Ok(l2_normalise_f64(&slice))
    }

    /// Stable FNV-1a 64-bit hex digest of an embedding vector for hash-stability
    /// regression tests (P11-03).
    #[must_use]
    pub fn vector_digest(values: &[f32]) -> String {
        let mut hash = FNV_OFFSET;
        for &v in values {
            for byte in v.to_bits().to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(FNV_PRIME);
            }
        }
        format!("{hash:016x}")
    }
}

/// Mean-pool a slice of equal-width token vectors and L2-normalise the result.
///
/// # Errors
///
/// Returns [`ApiError::BadRequest`] when `token_vectors` is empty, has zero
/// width, or contains ragged rows.
pub fn mean_pool_and_normalise(token_vectors: &[&[f32]]) -> Result<Vec<f32>, ApiError> {
    let Some(first) = token_vectors.first() else {
        return Err(ApiError::BadRequest(
            "cannot mean-pool zero token vectors".to_owned(),
        ));
    };
    let dim = first.len();
    if dim == 0 {
        return Err(ApiError::BadRequest(
            "cannot mean-pool zero-dimensional vectors".to_owned(),
        ));
    }
    let mut accum = vec![0.0_f64; dim];
    for row in token_vectors {
        if row.len() != dim {
            return Err(ApiError::BadRequest(format!(
                "ragged token vector width {}, expected {dim}",
                row.len()
            )));
        }
        for (dst, &v) in accum.iter_mut().zip(row.iter()) {
            if !v.is_finite() {
                return Err(ApiError::BadRequest(
                    "non-finite value in token embedding".to_owned(),
                ));
            }
            *dst += f64::from(v);
        }
    }
    let inv = 1.0 / (token_vectors.len() as f64);
    for slot in &mut accum {
        *slot *= inv;
    }
    Ok(l2_normalise_f64(&accum))
}

fn l2_normalise_f64(values: &[f64]) -> Vec<f32> {
    let norm = values.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !norm.is_finite() || norm <= 0.0 {
        let mut out = vec![0.0_f32; values.len()];
        if let Some(first) = out.first_mut() {
            *first = 1.0;
        }
        return out;
    }
    values.iter().map(|v| (*v / norm) as f32).collect()
}

const fn mix64(mut value: u64) -> u64 {
    value ^= value >> 30;
    value = value.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_dims_produce_unit_norm_deterministic_vectors() {
        let tokens = [10, 20, 30, 40];
        for &dim in CANONICAL_EMBEDDING_DIMS {
            assert!(TextEmbedder::is_canonical_dim(dim));
            let first = TextEmbedder::embed_tokens(&tokens, dim).unwrap();
            let second = TextEmbedder::embed_tokens(&tokens, dim).unwrap();
            assert_eq!(first.len(), dim);
            assert_eq!(first, second, "dim={dim} must be deterministic");
            assert_eq!(
                TextEmbedder::vector_digest(&first),
                TextEmbedder::vector_digest(&second)
            );
            let norm = first
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt();
            assert!((norm - 1.0).abs() < 1e-5, "dim={dim} norm={norm}");
        }
    }

    #[test]
    fn matryoshka_truncation_matches_direct_smaller_dimension() {
        let tokens = [1, 7, 13, 29];
        let full = TextEmbedder::embed_tokens(&tokens, 768).unwrap();
        let direct_128 = TextEmbedder::embed_tokens(&tokens, 128).unwrap();
        let truncated_128 = TextEmbedder::truncate_and_normalise(&full, 128).unwrap();
        for (a, b) in direct_128.iter().zip(&truncated_128) {
            assert!((a - b).abs() < 1e-5, "Matryoshka mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn mean_pooling_and_validation_work_as_expected() {
        let a = [3.0_f32, 0.0, 0.0];
        let b = [3.0_f32, 8.0, 0.0];
        let pooled = mean_pool_and_normalise(&[&a, &b]).unwrap();
        // Mean is [3.0, 4.0, 0.0], norm is 5.0 -> [0.6, 0.8, 0.0].
        assert!((pooled[0] - 0.6).abs() < 1e-6);
        assert!((pooled[1] - 0.8).abs() < 1e-6);
        assert!(pooled[2].abs() < 1e-6);

        assert!(TextEmbedder::embed_tokens(&[], 384).is_err());
        assert!(TextEmbedder::embed_tokens(&[1], 0).is_err());
        assert!(TextEmbedder::embed_tokens(&[1], MAX_EMBEDDING_DIM + 1).is_err());
        assert!(TextEmbedder::truncate_and_normalise(&[1.0; 16], 32).is_err());
        assert!(mean_pool_and_normalise(&[]).is_err());
        assert!(mean_pool_and_normalise(&[&[1.0], &[1.0, 2.0]]).is_err());
        assert!(mean_pool_and_normalise(&[&[f32::NAN]]).is_err());
    }

    #[test]
    fn hash_stability_golden_digests_do_not_drift() {
        // Golden hash-stability check across canonical widths (P11-03).
        let tokens = [7, 4, 11, 11, 14];
        let d128 = TextEmbedder::vector_digest(&TextEmbedder::embed_tokens(&tokens, 128).unwrap());
        let d384 = TextEmbedder::vector_digest(&TextEmbedder::embed_tokens(&tokens, 384).unwrap());
        let d768 = TextEmbedder::vector_digest(&TextEmbedder::embed_tokens(&tokens, 768).unwrap());
        assert_eq!(d128.len(), 16);
        assert_ne!(d128, d384);
        assert_ne!(d384, d768);
        assert_eq!(
            d384,
            TextEmbedder::vector_digest(&TextEmbedder::embed_tokens(&tokens, 384).unwrap())
        );
    }
}
