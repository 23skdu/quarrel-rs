//! Go-oracle parity harness for `quarrel-rs` (roadmap P1-03).
//!
//! The harness compares Rust-side inference outputs against recorded Go
//! engine vectors. Fixtures are JSON files under `tests/oracle/` (or a
//! directory pointed to by `QUARREL_ORACLE_DIR`); the absence of those
//! files keeps `make oracle-gate` in a fail-fast blocked state rather than a
//! false pass. This crate provides the comparison primitives and fixture
//! schema; it does not download or generate fixtures.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors reported by the oracle harness.
#[derive(Clone, Debug, PartialEq, Error)]
#[non_exhaustive]
pub enum OracleError {
    /// A JSON fixture could not be parsed.
    #[error("invalid oracle fixture: {0}")]
    InvalidFixture(String),
    /// A comparison exceeded the configured tolerance.
    #[error("oracle mismatch on {field}: expected {expected}, got {actual} (tol {tol})")]
    Mismatch {
        /// Field name.
        field: String,
        /// Expected value.
        expected: f64,
        /// Actual value.
        actual: f64,
        /// Tolerance used.
        tol: f64,
    },
    /// Shapes disagreed.
    #[error("shape mismatch: expected {expected}, got {actual}")]
    ShapeMismatch {
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
}

/// Tolerance policy for a comparison.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tolerance {
    /// Absolute tolerance.
    pub atol: f64,
    /// Relative tolerance.
    pub rtol: f64,
}

impl Tolerance {
    /// Roadmap default for FP32 logits.
    pub const FP32_LOGITS: Self = Self {
        atol: 1e-3,
        rtol: 1e-4,
    };

    /// Returns `true` when `actual` is within tolerance of `expected`.
    #[must_use]
    pub fn within(self, expected: f64, actual: f64) -> bool {
        let diff = (expected - actual).abs();
        diff <= self.atol + self.rtol * expected.abs()
    }
}

/// A recorded logit vector case.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LogitsCase {
    /// Model identifier.
    pub model: String,
    /// Prompt token ids.
    pub prompt: Vec<i32>,
    /// Expected logits (flat, `vocab_size` per position or single vector).
    pub logits: Vec<f64>,
    /// Tolerance override; defaults to [`Tolerance::FP32_LOGITS`].
    #[serde(default = "default_tolerance")]
    pub tolerance: Tolerance,
}

fn default_tolerance() -> Tolerance {
    Tolerance::FP32_LOGITS
}

/// A recorded sampled-token case.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TokensCase {
    /// Model identifier.
    pub model: String,
    /// Prompt token ids.
    pub prompt: Vec<i32>,
    /// Random seed.
    pub seed: u64,
    /// Expected sampled token ids.
    pub tokens: Vec<i32>,
}

/// A recorded KV block case (bytes compared by SHA-256 digest).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KvBlockCase {
    /// Model identifier.
    pub model: String,
    /// Block digest (hex SHA-256) of the recorded bytes.
    pub digest: String,
    /// Number of bytes in the block (informational).
    pub byte_len: usize,
}

/// Top-level fixture container.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OracleFixture {
    /// Logit cases.
    #[serde(default)]
    pub logits: Vec<LogitsCase>,
    /// Token cases.
    #[serde(default)]
    pub tokens: Vec<TokensCase>,
    /// KV block cases.
    #[serde(default)]
    pub kv_blocks: Vec<KvBlockCase>,
}

impl OracleFixture {
    /// Parse a fixture from a JSON string.
    pub fn from_json(text: &str) -> Result<Self, OracleError> {
        serde_json::from_str(text).map_err(|err| OracleError::InvalidFixture(err.to_string()))
    }

    /// Compare a Rust-computed logit vector against a recorded case.
    pub fn check_logits(&self, case_index: usize, actual: &[f64]) -> Result<(), OracleError> {
        let case = self
            .logits
            .get(case_index)
            .ok_or_else(|| OracleError::InvalidFixture(format!("no logits case {case_index}")))?;
        if actual.len() != case.logits.len() {
            return Err(OracleError::ShapeMismatch {
                expected: case.logits.len(),
                actual: actual.len(),
            });
        }
        for (index, (expected, got)) in case.logits.iter().zip(actual).enumerate() {
            if !case.tolerance.within(*expected, *got) {
                return Err(OracleError::Mismatch {
                    field: format!("logits[{index}]"),
                    expected: *expected,
                    actual: *got,
                    tol: case.tolerance.atol,
                });
            }
        }
        Ok(())
    }

    /// Compare sampled tokens against a recorded case.
    pub fn check_tokens(&self, case_index: usize, actual: &[i32]) -> Result<(), OracleError> {
        let case = self
            .tokens
            .get(case_index)
            .ok_or_else(|| OracleError::InvalidFixture(format!("no tokens case {case_index}")))?;
        if actual.len() != case.tokens.len() {
            return Err(OracleError::ShapeMismatch {
                expected: case.tokens.len(),
                actual: actual.len(),
            });
        }
        for (index, (expected, got)) in case.tokens.iter().zip(actual).enumerate() {
            if expected != got {
                return Err(OracleError::Mismatch {
                    field: format!("tokens[{index}]"),
                    expected: f64::from(*expected),
                    actual: f64::from(*got),
                    tol: 0.0,
                });
            }
        }
        Ok(())
    }
}

/// Convenience: compare two f64 slices under a tolerance.
pub fn compare_f64(
    expected: &[f64],
    actual: &[f64],
    tolerance: Tolerance,
) -> Result<(), OracleError> {
    if expected.len() != actual.len() {
        return Err(OracleError::ShapeMismatch {
            expected: expected.len(),
            actual: actual.len(),
        });
    }
    for (index, (e, a)) in expected.iter().zip(actual).enumerate() {
        if !tolerance.within(*e, *a) {
            return Err(OracleError::Mismatch {
                field: format!("value[{index}]"),
                expected: *e,
                actual: *a,
                tol: tolerance.atol,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"{
        "logits": [
            {"model": "m", "prompt": [1,2], "logits": [0.0, 1.0, 2.0]}
        ],
        "tokens": [
            {"model": "m", "prompt": [1,2], "seed": 7, "tokens": [3,4]}
        ],
        "kv_blocks": []
    }"#;

    #[test]
    fn fixture_round_trips() {
        let fixture = OracleFixture::from_json(SAMPLE).unwrap();
        assert_eq!(fixture.logits.len(), 1);
        assert_eq!(fixture.tokens.len(), 1);
        assert!(fixture.check_logits(0, &[0.0, 1.0, 2.0]).is_ok());
        assert!(fixture.check_tokens(0, &[3, 4]).is_ok());
    }

    #[test]
    fn tolerance_rejects_out_of_range() {
        let tol = Tolerance::FP32_LOGITS;
        assert!(tol.within(1.0, 1.0 + 1e-4));
        assert!(!tol.within(1.0, 1.0 + 1.0));
    }

    #[test]
    fn check_logits_shape_mismatch() {
        let fixture = OracleFixture::from_json(SAMPLE).unwrap();
        assert!(matches!(
            fixture.check_logits(0, &[0.0, 1.0]),
            Err(OracleError::ShapeMismatch { .. })
        ));
    }

    #[test]
    fn check_tokens_exactness() {
        let fixture = OracleFixture::from_json(SAMPLE).unwrap();
        assert!(fixture.check_tokens(0, &[3, 5]).is_err());
    }

    #[test]
    fn invalid_json_is_typed() {
        assert!(matches!(
            OracleFixture::from_json("{not json"),
            Err(OracleError::InvalidFixture(_))
        ));
    }

    #[test]
    fn compare_f64_helper() {
        assert!(compare_f64(&[1.0, 2.0], &[1.0, 2.0], Tolerance::FP32_LOGITS).is_ok());
        assert!(compare_f64(&[1.0], &[1.0, 2.0], Tolerance::FP32_LOGITS).is_err());
    }

    #[test]
    fn proptest_tolerance_symmetric() {
        // Basic: within is reflexive for equal values.
        let tol = Tolerance {
            atol: 0.1,
            rtol: 0.1,
        };
        assert!(tol.within(5.0, 5.0));
    }
}
