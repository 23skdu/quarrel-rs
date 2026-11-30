//! TurboQuant KV-cache codec: PolarQuant rotation/quantisation plus the
//! QJL residual correction.
//!
//! This module ports the canonical pure-Rust reference implementation of the
//! PolarQuant + QJL transform from the upstream Go engine. It is the
//! definition of the algorithm; any future SIMD/GPU acceleration must match
//! it. The residual of [`polar_quant`] is returned in the **original
//! (un-rotated) space**, matching the CUDA kernel and the decoder, which adds
//! the QJL contribution in original space.

use thiserror::Error;

/// Bit depth of a TurboQuant encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TurboQuantType {
    /// 2-bit PolarQuant + 1-bit QJL residual.
    Two,
    /// 4-bit PolarQuant + 1-bit QJL residual.
    Four,
    /// 8-bit PolarQuant + 1-bit QJL residual.
    Eight,
}

impl TurboQuantType {
    /// Number of PolarQuant bits.
    #[must_use]
    pub const fn bits(self) -> usize {
        match self {
            Self::Two => 2,
            Self::Four => 4,
            Self::Eight => 8,
        }
    }

    /// Stable lowercase name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Two => "turboquant2",
            Self::Four => "turboquant4",
            Self::Eight => "turboquant8",
        }
    }
}

impl std::str::FromStr for TurboQuantType {
    type Err = TurboQuantError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "turboquant2" | "2" => Ok(Self::Two),
            "turboquant4" | "4" => Ok(Self::Four),
            "turboquant8" | "8" => Ok(Self::Eight),
            other => Err(TurboQuantError::UnknownType(other.to_owned())),
        }
    }
}

/// Failures reported by the TurboQuant codec.
#[derive(Clone, Debug, PartialEq, Error)]
#[non_exhaustive]
pub enum TurboQuantError {
    /// `n` was not positive or the input was shorter than `n`.
    #[error("invalid length: n={n}, input len={input_len}")]
    InvalidLength {
        /// Requested vector length.
        n: usize,
        /// Actual input length.
        input_len: usize,
    },

    /// `rows`/`cols` were not positive or a buffer was too short.
    #[error("invalid QJL shape: rows={rows}, cols={cols}")]
    InvalidShape {
        /// Requested row count.
        rows: usize,
        /// Requested column count.
        cols: usize,
    },

    /// A rotation or sign matrix was too short.
    #[error("matrix too short: need {needed}, got {actual}")]
    MatrixTooShort {
        /// Required element count.
        needed: usize,
        /// Actual element count.
        actual: usize,
    },

    /// A non-finite value was encountered where only finite values are allowed.
    #[error("non-finite value at index {index}")]
    NonFinite {
        /// Index of the offending element.
        index: usize,
    },

    /// An unknown TurboQuant type string.
    #[error("unknown TurboQuant type: {0}")]
    UnknownType(String),

    /// `scale` was zero or non-finite.
    #[error("invalid scale: {0}")]
    InvalidScale(f32),
}

/// PolarQuant step: rotate `input`, quantise to `bits` bits, and return the
/// residual in the original (un-rotated) space.
///
/// `rotation` may be empty or shorter than `n*n`; in that case the input is
/// treated as already rotated and no inverse rotation is applied. When
/// `rotation` has at least `n*n` entries it is used for both the forward and
/// inverse rotations.
///
/// # Errors
///
/// Returns an error when `n` is zero, `input` is shorter than `n`, or any
/// input element is non-finite. `bits` below 2 is clamped to 2.
pub fn polar_quant(
    input: &[f32],
    rotation: &[f32],
    n: usize,
    bits: usize,
) -> Result<(Vec<i8>, f32, Vec<f32>), TurboQuantError> {
    if n == 0 || input.len() < n {
        return Err(TurboQuantError::InvalidLength {
            n,
            input_len: input.len(),
        });
    }
    for (index, value) in input.iter().enumerate().take(n) {
        if !value.is_finite() {
            return Err(TurboQuantError::NonFinite { index });
        }
    }

    let bits = bits.max(2);
    let has_matrix = rotation.len() >= n * n;

    // Forward rotation.
    let mut rotated = vec![0.0f32; n];
    let mut max_abs = 0.0f32;
    if !has_matrix {
        rotated[..n].copy_from_slice(&input[..n]);
        for &x in &rotated {
            let a = x.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
    } else {
        for i in 0..n {
            let mut sum = 0.0f32;
            for j in 0..n {
                sum += rotation[i * n + j] * input[j];
            }
            rotated[i] = sum;
            let a = sum.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
    }

    let shift = (bits - 1) as u32;
    let max_quant_int = (1i32 << shift) - 1;
    let max_quant_val = max_quant_int as f32;
    let mut scale = if max_abs == 0.0 {
        1.0
    } else {
        max_abs / max_quant_val
    };
    if scale == 0.0 {
        scale = 1.0;
    }
    let inverse_scale = 1.0 / scale;

    let mut quantized = vec![0i8; n];
    let mut res_rotated = vec![0.0f32; n];
    for i in 0..n {
        let mut q = (rotated[i] * inverse_scale).round();
        if q > max_quant_val {
            q = max_quant_val;
        } else if q < -max_quant_val {
            q = -max_quant_val;
        }
        quantized[i] = q as i8;
        res_rotated[i] = rotated[i] - (q * scale);
    }

    // Inverse rotation: bring the residual back to the original space.
    let mut residual = vec![0.0f32; n];
    if has_matrix {
        for i in 0..n {
            let mut sum = 0.0f32;
            for j in 0..n {
                sum += rotation[j * n + i] * res_rotated[j];
            }
            residual[i] = sum;
        }
    } else {
        residual.copy_from_slice(&res_rotated);
    }

    Ok((quantized, scale, residual))
}

/// PolarQuant with a typed bit depth.
pub fn polar_quant_variant(
    input: &[f32],
    rotation: &[f32],
    n: usize,
    tq_type: TurboQuantType,
) -> Result<(Vec<i8>, f32, Vec<f32>), TurboQuantError> {
    polar_quant(input, rotation, n, tq_type.bits())
}

/// QJL transform: project the residual onto a sign matrix and quantise the
/// projection to a sign, returning the RMS scale of the projection.
pub fn qjl_transform(
    residual: &[f32],
    sign_matrix: &[f32],
    rows: usize,
    cols: usize,
) -> Result<(Vec<i8>, f32), TurboQuantError> {
    if rows == 0 || cols == 0 {
        return Err(TurboQuantError::InvalidShape { rows, cols });
    }
    if residual.len() < cols {
        return Err(TurboQuantError::InvalidLength {
            n: cols,
            input_len: residual.len(),
        });
    }
    let needed = rows
        .checked_mul(cols)
        .ok_or(TurboQuantError::InvalidShape { rows, cols })?;
    if sign_matrix.len() < needed {
        return Err(TurboQuantError::MatrixTooShort {
            needed,
            actual: sign_matrix.len(),
        });
    }

    let mut projected = vec![0.0f32; rows];
    let mut norm_sq = 0.0f32;
    for i in 0..rows {
        let mut sum = 0.0f32;
        for j in 0..cols {
            sum += sign_matrix[i * cols + j] * residual[j];
        }
        projected[i] = sum;
        norm_sq += sum * sum;
    }

    let scale = (norm_sq / rows as f32).sqrt();
    let mut quantized = vec![0i8; rows];
    for i in 0..rows {
        quantized[i] = if projected[i] >= 0.0 { 1 } else { -1 };
    }
    Ok((quantized, scale))
}

/// Reconstruct an `f32` vector from TurboQuant-encoded data.
pub fn dequantize_turbo_quant(
    quantized: &[i8],
    scale: f32,
    rotation: &[f32],
    n: usize,
) -> Result<Vec<f32>, TurboQuantError> {
    if n == 0 || quantized.len() < n {
        return Err(TurboQuantError::InvalidLength {
            n,
            input_len: quantized.len(),
        });
    }
    if !scale.is_finite() || scale == 0.0 {
        return Err(TurboQuantError::InvalidScale(scale));
    }
    let has_matrix = rotation.len() >= n * n;

    let mut result = vec![0.0f32; n];
    for i in 0..n {
        result[i] = f32::from(quantized[i]) * scale;
    }

    if !has_matrix {
        return Ok(result);
    }

    // Apply inverse rotation.
    let mut rotated = vec![0.0f32; n];
    for i in 0..n {
        let mut sum = 0.0f32;
        for j in 0..n {
            sum += rotation[j * n + i] * result[j];
        }
        rotated[i] = sum;
    }
    Ok(rotated)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rotation_matrix(n: usize, seed: i64) -> Vec<f32> {
        // DCT-II orthonormal basis, matching upstream parity tests.
        let phase = (seed % 3) as f64 * std::f64::consts::PI / 4.0;
        let mut m = vec![0.0f32; n * n];
        let scale0 = (1.0 / n as f64).sqrt() as f32;
        let scale_n = (2.0 / n as f64).sqrt() as f32;
        for i in 0..n {
            let scale = if i == 0 { scale0 } else { scale_n };
            for j in 0..n {
                m[i * n + j] = scale
                    * (std::f64::consts::PI * i as f64 * (j as f64 + 0.5 + phase) / n as f64).cos()
                        as f32;
            }
        }
        m
    }

    fn random_input(n: usize, seed: i64) -> Vec<f32> {
        // Simple deterministic pseudo-random normal-ish input.
        let mut v = vec![0.0f32; n];
        let mut x = seed as u64;
        for val in &mut v {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            *val = ((x >> 32) as i32 as f32) / 1000.0 * 10.0;
        }
        v
    }

    #[test]
    fn polar_quant_clamps() {
        let n = 64;
        let bits = 2;
        let input = random_input(n, 1);
        let rot = rotation_matrix(n, 2);
        let (q, scale, _) = polar_quant(&input, &rot, n, bits).unwrap();
        assert!(scale > 0.0);
        let max_q = (1i32 << (bits - 1)) - 1;
        for v in q {
            assert!(v >= -max_q as i8 && v <= max_q as i8);
        }
    }

    #[test]
    fn polar_quant_residual_in_original_space() {
        let n = 32;
        let bits = 4;
        let input = random_input(n, 3);
        let rot = rotation_matrix(n, 4);
        let (q, scale, residual) = polar_quant(&input, &rot, n, bits).unwrap();

        // Recompute rotated independently.
        let mut rotated = vec![0.0f32; n];
        for i in 0..n {
            let mut sum = 0.0f32;
            for j in 0..n {
                sum += rot[i * n + j] * input[j];
            }
            rotated[i] = sum;
        }
        let max_q = ((1i32 << (bits - 1)) - 1) as f32;
        for i in 0..n {
            let want_q = (rotated[i] / scale).round().clamp(-max_q, max_q);
            assert_eq!(q[i] as f32, want_q);
        }
        // residual == R^T * (rotated - q*scale)
        let mut res_rot = vec![0.0f32; n];
        for i in 0..n {
            res_rot[i] = rotated[i] - f32::from(q[i]) * scale;
        }
        for i in 0..n {
            let mut want = 0.0f32;
            for j in 0..n {
                want += rot[j * n + i] * res_rot[j];
            }
            assert!((residual[i] - want).abs() < 1e-4 * (1.0 + want.abs()));
        }
    }

    #[test]
    fn polar_quant_no_matrix_treats_input_as_rotated() {
        let n = 8;
        let input = random_input(n, 5);
        let (q, scale, residual) = polar_quant(&input, &[], n, 4).unwrap();
        assert_eq!(q.len(), n);
        assert!(scale.is_finite() && scale > 0.0);
        assert_eq!(residual.len(), n);
        // residual == rotated - q*scale with identity rotation
        for i in 0..n {
            let reconstructed = f32::from(q[i]) * scale + residual[i];
            assert!((reconstructed - input[i]).abs() < 1e-5 * (1.0 + input[i].abs()));
        }
    }

    #[test]
    fn polar_quant_intermediate_length_rotation_is_not_a_matrix() {
        // A rotation shorter than n*n must take the no-matrix path even when its
        // length reaches n+n, killing the n*n -> n+n threshold mutation.
        let n = 4;
        let input = vec![1.0f32, 2.0, -3.0, 4.0];
        let rot = vec![0.0f32; 2 * n]; // between n+n and n*n? 8 < 16, take no-matrix
        let (q, scale, residual) = polar_quant(&input, &rot, n, 4).unwrap();
        assert_eq!(q.len(), n);
        assert!(scale.is_finite() && scale > 0.0);
        // no-matrix path: residual == rotated - q*scale (identity rotation)
        for i in 0..n {
            let reconstructed = f32::from(q[i]) * scale + residual[i];
            assert!((reconstructed - input[i]).abs() < 1e-5 * (1.0 + input[i].abs()));
        }
    }

    #[test]
    fn qjl_transform_basic() {
        let cols = 8;
        let rows = 4;
        let residual = random_input(cols, 11);
        let mut sign = vec![0.0f32; rows * cols];
        for (i, v) in sign.iter_mut().enumerate() {
            *v = if i % 3 == 0 { -1.0 } else { 1.0 };
        }
        let (q, scale) = qjl_transform(&residual, &sign, rows, cols).unwrap();
        assert_eq!(q.len(), rows);
        assert!(scale.is_finite() && scale >= 0.0);
        for v in q {
            assert!(v == 1 || v == -1);
        }
    }

    #[test]
    fn qjl_transform_validation() {
        assert!(qjl_transform(&[], &[1.0], 1, 1).is_err());
        assert!(qjl_transform(&[1.0], &[], 1, 1).is_err());
        assert!(qjl_transform(&[1.0], &[1.0], 0, 1).is_err());
        assert!(qjl_transform(&[1.0], &[1.0], 1, 0).is_err());
    }

    #[test]
    fn dequantize_round_trip_approx() {
        let n = 16;
        let input = random_input(n, 7);
        let rot = rotation_matrix(n, 8);
        let (q, scale, _res) = polar_quant(&input, &rot, n, 4).unwrap();
        let recon = dequantize_turbo_quant(&q, scale, &rot, n).unwrap();
        assert_eq!(recon.len(), n);
        // Reconstruction is lossy but finite.
        for v in recon {
            assert!(v.is_finite());
        }
    }

    #[test]
    fn polar_quant_validation() {
        assert!(polar_quant(&[], &[], 1, 4).is_err());
        assert!(polar_quant(&[1.0], &[], 0, 4).is_err());
        assert!(polar_quant(&[f32::NAN], &[], 1, 4).is_err());
        assert!(polar_quant(&[f32::INFINITY], &[], 1, 4).is_err());
    }

    #[test]
    fn dequantize_validation() {
        assert!(dequantize_turbo_quant(&[1], 0.0, &[], 1).is_err());
        assert!(dequantize_turbo_quant(&[1], f32::NAN, &[], 1).is_err());
        assert!(dequantize_turbo_quant(&[], 1.0, &[], 1).is_err());
    }

    #[test]
    fn turbo_quant_type_round_trip() {
        for (s, t) in [
            ("2", TurboQuantType::Two),
            ("4", TurboQuantType::Four),
            ("8", TurboQuantType::Eight),
        ] {
            assert_eq!(s.parse::<TurboQuantType>().unwrap(), t);
            assert_eq!(t.bits(), s.parse::<usize>().unwrap());
        }
        assert!("nope".parse::<TurboQuantType>().is_err());
    }

    #[test]
    fn turbo_quant_type_as_str_is_exact() {
        assert_eq!(TurboQuantType::Two.as_str(), "turboquant2");
        assert_eq!(TurboQuantType::Four.as_str(), "turboquant4");
        assert_eq!(TurboQuantType::Eight.as_str(), "turboquant8");
    }

    #[test]
    fn polar_quant_variant_matches_polar_quant() {
        let input = vec![1.0f32, 2.0, -3.0, 4.0];
        let rot = vec![];
        let a = polar_quant(&input, &rot, 4, 4).unwrap();
        let b = polar_quant_variant(&input, &rot, 4, TurboQuantType::Four).unwrap();
        assert_eq!(a, b);
        // non-constant output
        assert!(!b.0.is_empty());
    }

    #[test]
    fn polar_quant_with_rotation_matrix_exact() {
        let input = vec![1.0f32, 2.0, -3.0, 4.0];
        let rot = vec![
            0.0f32, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let (q, scale, residual) = polar_quant(&input, &rot, 4, 4).unwrap();
        assert_eq!(q, vec![3, 2, -5, 7]);
        assert!((scale - 0.5714286).abs() < 1e-6);
        assert_eq!(residual, vec![-0.1428572, 0.28571415, -0.14285707, 0.0]);
        // zero input => scale 1.0
        let (q0, s0, _) = polar_quant(&[0.0f32; 4], &rot, 4, 4).unwrap();
        assert_eq!(q0, vec![0, 0, 0, 0]);
        assert_eq!(s0, 1.0);
    }

    #[test]
    fn exact_golden_values_kill_arithmetic_mutants() {
        let input = vec![1.0f32, 2.0, -3.0, 4.0, 0.5, -1.5, 2.5, -0.25];
        let rot = vec![]; // no matrix => identity
        let (q, scale, residual) = polar_quant(&input, &rot, 8, 4).unwrap();
        assert_eq!(q, vec![2, 3, -5, 7, 1, -3, 4, 0]);
        assert!((scale - 0.5714286).abs() < 1e-6);
        assert_eq!(
            residual,
            vec![
                -0.1428572,
                0.28571415,
                -0.14285707,
                0.0,
                -0.0714286,
                0.21428585,
                0.21428561,
                -0.25
            ]
        );
        let sign = vec![
            1.0f32, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0,
            -1.0,
        ];
        let (jq, jscale) = qjl_transform(&residual, &sign, 2, 8).unwrap();
        assert_eq!(jq, vec![-1, -1]);
        assert!((jscale - 0.39285725).abs() < 1e-6);
        let recon = dequantize_turbo_quant(&q, scale, &rot, 8).unwrap();
        assert_eq!(
            recon,
            vec![
                1.1428572, 1.7142859, -2.857143, 4.0, 0.5714286, -1.7142859, 2.2857144, 0.0
            ]
        );
    }

    #[test]
    fn qjl_transform_exact_golden() {
        let residual = vec![1.0f32, -2.0, 0.5, -0.25, 3.0, -1.0, 0.75, -1.5];
        let sign: Vec<f32> = (0..16)
            .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
            .collect();
        let (q, scale) = qjl_transform(&residual, &sign, 2, 8).unwrap();
        assert_eq!(q, vec![-1, 1]);
        assert!((scale - 2.0615528).abs() < 1e-6);
    }

    #[test]
    fn dequantize_short_rotation_skips_inverse() {
        let q = vec![3i8, 2, -5, 7];
        let scale = 0.5714286f32;
        // 10 elements: short of n*n=16, so no inverse rotation is applied.
        let rot = vec![0.0f32; 10];
        let r = dequantize_turbo_quant(&q, scale, &rot, 4).unwrap();
        assert_eq!(r, vec![1.7142859, 1.1428572, -2.857143, 4.0]);
    }

    #[test]
    fn dequantize_with_rotation_matrix_exact() {
        let q = vec![3i8, 2, -5, 7];
        let scale = 0.5714286f32;
        let rot = vec![
            0.0f32, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let r = dequantize_turbo_quant(&q, scale, &rot, 4).unwrap();
        assert_eq!(r, vec![1.1428572, 1.7142859, -2.857143, 4.0]);
    }

    #[test]
    fn bits_below_two_clamped() {
        let input = vec![1.0f32; 4];
        let (a, _, _) = polar_quant(&input, &[], 4, 1).unwrap();
        let (b, _, _) = polar_quant(&input, &[], 4, 2).unwrap();
        assert_eq!(a, b);
    }

    #[cfg(test)]
    mod proptest_turbo {
        use super::super::*;
        use proptest::prelude::*;

        proptest! {
            #[test]
            fn polar_quant_never_panics_and_stays_finite(
                n in 1usize..32,
                bits in 2usize..9,
            ) {
                let input = vec![0.5f32; n];
                let rot = vec![];
                let res = polar_quant(&input, &rot, n, bits);
                prop_assert!(res.is_ok());
                let (q, scale, residual) = res.unwrap();
                prop_assert_eq!(q.len(), n);
                prop_assert!(scale.is_finite() && scale > 0.0);
                prop_assert_eq!(residual.len(), n);
                prop_assert!(residual.iter().all(|v| v.is_finite()));
                let _ = q;
            }

            #[test]
            fn dequantize_finite(
                n in 1usize..16,
            ) {
                let q = vec![1i8; n];
                let r = dequantize_turbo_quant(&q, 0.25, &[], n);
                prop_assert!(r.is_ok());
                prop_assert!(r.unwrap().iter().all(|v| v.is_finite()));
            }
        }
    }
}
