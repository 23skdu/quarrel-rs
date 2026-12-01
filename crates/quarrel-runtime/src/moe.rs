//! Mixture-of-Experts (MoE) top-k routing and grouped SwiGLU expert execution (`P9-02`).

use quarrel_simd::{dot_f32, softmax_into};

use crate::RuntimeError;

/// One routed feed-forward expert (`gate`, `up`, `down` projection matrices).
#[derive(Debug, Clone)]
pub struct ExpertWeights<'a> {
    /// Gate projection `[intermediate_size, hidden_size]`.
    pub gate: &'a [f32],
    /// Up projection `[intermediate_size, hidden_size]`.
    pub up: &'a [f32],
    /// Down projection `[hidden_size, intermediate_size]`.
    pub down: &'a [f32],
}

/// Top-k softmax router for Mixture-of-Experts layers.
#[derive(Debug, Clone)]
pub struct MoeRouter {
    num_experts: usize,
    hidden_size: usize,
    gate_weights: Vec<f32>,
}

impl MoeRouter {
    /// Creates a router from a `[num_experts, hidden_size]` gating matrix.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::TensorShape`] if `gate_weights.len() != num_experts * hidden_size`
    /// or either dimension is zero.
    pub fn new(
        num_experts: usize,
        hidden_size: usize,
        gate_weights: Vec<f32>,
    ) -> Result<Self, RuntimeError> {
        let expected = num_experts.saturating_mul(hidden_size);
        if num_experts == 0 || hidden_size == 0 || gate_weights.len() != expected {
            return Err(RuntimeError::TensorShape {
                name: "moe.gate".to_owned(),
                shape: vec![gate_weights.len() as u64],
                expected: vec![expected as u64],
            });
        }
        Ok(Self {
            num_experts,
            hidden_size,
            gate_weights,
        })
    }

    /// Selects the top `k` experts for `x` and returns `(expert_index, normalized_weight)` pairs.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] if `k == 0 || k > num_experts` or `x.len() != hidden_size`.
    pub fn route(&self, x: &[f32], k: usize) -> Result<Vec<(usize, f32)>, RuntimeError> {
        if k == 0 || k > self.num_experts {
            return Err(RuntimeError::Generation(format!(
                "invalid MoE top-k {k} for {} experts",
                self.num_experts
            )));
        }
        if x.len() != self.hidden_size {
            return Err(RuntimeError::TensorShape {
                name: "moe.input".to_owned(),
                shape: vec![x.len() as u64],
                expected: vec![self.hidden_size as u64],
            });
        }
        let mut logits = vec![0.0f32; self.num_experts];
        for (eid, dst) in logits.iter_mut().enumerate() {
            let row = &self.gate_weights[eid * self.hidden_size..(eid + 1) * self.hidden_size];
            *dst = dot_f32(row, x).map_err(|e| RuntimeError::Numeric {
                operation: "moe router dot",
                reason: e.to_string(),
            })?;
        }
        let mut probs = vec![0.0f32; self.num_experts];
        softmax_into(&logits, &mut probs).map_err(|e| RuntimeError::Numeric {
            operation: "moe router softmax",
            reason: e.to_string(),
        })?;
        let mut ranked: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
        ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        ranked.truncate(k);
        let sum: f32 = ranked.iter().map(|(_, w)| *w).sum();
        if sum > 0.0 {
            for (_, w) in &mut ranked {
                *w /= sum;
            }
        }
        Ok(ranked)
    }
}

/// Evaluates only the selected `(expert_id, weight)` SwiGLU experts and returns their weighted sum.
///
/// # Errors
///
/// Returns [`RuntimeError`] on out-of-range expert IDs or mismatched projection dimensions.
pub fn grouped_moe_ffn(
    experts: &[ExpertWeights<'_>],
    selected: &[(usize, f32)],
    x: &[f32],
    hidden_size: usize,
    intermediate_size: usize,
) -> Result<Vec<f32>, RuntimeError> {
    if x.len() != hidden_size || hidden_size == 0 || intermediate_size == 0 {
        return Err(RuntimeError::TensorShape {
            name: "moe.x".to_owned(),
            shape: vec![x.len() as u64],
            expected: vec![hidden_size as u64],
        });
    }
    let mut out = vec![0.0f32; hidden_size];
    let mut hidden_buf = vec![0.0f32; intermediate_size];
    for &(eid, weight) in selected {
        let expert = experts
            .get(eid)
            .ok_or_else(|| RuntimeError::Generation(format!("expert index {eid} out of range")))?;
        if expert.gate.len() != intermediate_size * hidden_size
            || expert.up.len() != intermediate_size * hidden_size
            || expert.down.len() != hidden_size * intermediate_size
        {
            return Err(RuntimeError::TensorShape {
                name: format!("moe.expert.{eid}"),
                shape: vec![expert.gate.len() as u64],
                expected: vec![(intermediate_size * hidden_size) as u64],
            });
        }
        for i in 0..intermediate_size {
            let g_row = &expert.gate[i * hidden_size..(i + 1) * hidden_size];
            let u_row = &expert.up[i * hidden_size..(i + 1) * hidden_size];
            let g = dot_f32(g_row, x).map_err(|e| RuntimeError::Numeric {
                operation: "moe expert gate",
                reason: e.to_string(),
            })?;
            let u = dot_f32(u_row, x).map_err(|e| RuntimeError::Numeric {
                operation: "moe expert up",
                reason: e.to_string(),
            })?;
            let silu_g = g / (1.0 + (-g).exp());
            hidden_buf[i] = silu_g * u;
        }
        for (r, dst) in out.iter_mut().enumerate() {
            let d_row = &expert.down[r * intermediate_size..(r + 1) * intermediate_size];
            let v = dot_f32(d_row, &hidden_buf).map_err(|e| RuntimeError::Numeric {
                operation: "moe expert down",
                reason: e.to_string(),
            })?;
            *dst = weight.mul_add(v, *dst);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moe_router_and_grouped_ffn_compute_weighted_top_k() {
        let router = MoeRouter::new(
            3,
            2,
            vec![
                1.0, 0.0, // expert 0: score 2.0
                0.0, 1.0, // expert 1: score 1.0
                -1.0, -1.0, // expert 2: score -3.0
            ],
        )
        .unwrap();
        let selected = router.route(&[2.0, 1.0], 2).unwrap();
        assert_eq!(selected.len(), 2);
        assert_eq!(selected[0].0, 0);
        assert_eq!(selected[1].0, 1);
        assert!(((selected[0].1 + selected[1].1) - 1.0).abs() < 1e-6);

        let e0 = ExpertWeights {
            gate: &[1.0, 0.0, 0.0, 1.0],
            up: &[1.0, 0.0, 0.0, 1.0],
            down: &[1.0, 0.0, 0.0, 1.0],
        };
        let e1 = ExpertWeights {
            gate: &[0.5, 0.0, 0.0, 0.5],
            up: &[1.0, 1.0, 1.0, 1.0],
            down: &[1.0, 0.0, 0.0, 1.0],
        };
        let e2 = ExpertWeights {
            gate: &[0.0; 4],
            up: &[0.0; 4],
            down: &[0.0; 4],
        };
        let out = grouped_moe_ffn(&[e0, e1, e2], &selected, &[2.0, 1.0], 2, 2).unwrap();
        assert_eq!(out.len(), 2);
        assert!(out.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(router.route(&[2.0, 1.0], 0).is_err());
        assert!(router.route(&[2.0], 1).is_err());
    }
}
