//! Low-rank adapters for the native GGUF runtime.
//!
//! An adapter describes the usual `B · A` update to a linear projection: `A`
//! maps `in_features → rank` and `B` maps `rank → out_features`. The runtime
//! merges the update into an owned F32 copy of the base weight **once at
//! install time**, so the decode path still performs a single matvec per
//! projection. Merged sets are held behind a lock in [`crate::model::Model`],
//! which makes adapter installation, activation and hot swapping safe while a
//! generator is running.

use crate::error::RuntimeError;
use std::collections::HashMap;
use std::sync::Arc;

/// A validated LoRA update for one GGUF projection tensor.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraAdapter {
    target: String,
    rank: usize,
    alpha: f32,
    a: Vec<f32>,
    b: Vec<f32>,
}

impl LoraAdapter {
    /// Build an adapter for `target`.
    ///
    /// `a` is row-major `[rank, in_features]` and `b` is row-major
    /// `[out_features, rank]`. `alpha` is the conventional LoRA scaling
    /// numerator; the effective scale is `alpha / rank`.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::Lora`] when the rank is zero, `alpha` is not
    /// finite and positive, either matrix has a ragged or empty shape, or any
    /// entry is non-finite.
    pub fn new(
        target: impl Into<String>,
        rank: usize,
        alpha: f32,
        a: Vec<f32>,
        b: Vec<f32>,
    ) -> Result<Self, RuntimeError> {
        let target = target.into();
        let invalid = |reason: String| RuntimeError::Lora {
            target: target.clone(),
            reason,
        };
        if rank == 0 {
            return Err(invalid("rank must be non-zero".to_owned()));
        }
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(invalid("alpha must be finite and positive".to_owned()));
        }
        if a.is_empty()
            || b.is_empty()
            || !a.len().is_multiple_of(rank)
            || !b.len().is_multiple_of(rank)
        {
            return Err(invalid(format!(
                "matrix lengths {} and {} must be non-empty multiples of rank {rank}",
                a.len(),
                b.len()
            )));
        }
        if a.iter().chain(&b).any(|value| !value.is_finite()) {
            return Err(invalid("adapter matrices must be finite".to_owned()));
        }
        Ok(Self {
            target,
            rank,
            alpha,
            a,
            b,
        })
    }

    /// GGUF tensor this adapter updates.
    #[must_use]
    pub fn target(&self) -> &str {
        &self.target
    }

    /// LoRA rank.
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// LoRA alpha scaling numerator.
    #[must_use]
    pub const fn alpha(&self) -> f32 {
        self.alpha
    }

    /// Effective `alpha / rank` scaling factor.
    #[must_use]
    pub fn scale(&self) -> f32 {
        self.alpha / self.rank as f32
    }

    /// Width of the adapter input.
    #[must_use]
    pub fn in_features(&self) -> usize {
        self.a.len() / self.rank
    }

    /// Width of the adapter output.
    #[must_use]
    pub fn out_features(&self) -> usize {
        self.b.len() / self.rank
    }

    /// Merge this adapter into a flat base weight buffer.
    ///
    /// GGUF stores 2-D weights in `[out_features, in_features]` order even
    /// though the tensor descriptor is `[in_features, out_features]`, so the
    /// returned buffer uses the same flat layout accepted by
    /// [`quarrel_gguf::matvec::matvec_f32`].
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::Lora`] when `base` does not have exactly
    /// `out_features * in_features` entries or the merge produces a non-finite
    /// value.
    pub fn merge(&self, base: &[f32]) -> Result<Vec<f32>, RuntimeError> {
        Self::merge_weighted(base, &[(self, 1.0)])
    }

    /// Merge multiple LoRA adapters with per-adapter `weight` multipliers into `base` in one pass.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::Lora`] when `adapters` is empty, any adapter geometry mismatches
    /// `base`, any weight is non-finite, or the fused weights become non-finite.
    pub fn merge_weighted(
        base: &[f32],
        adapters: &[(&Self, f32)],
    ) -> Result<Vec<f32>, RuntimeError> {
        let Some(&(first, _)) = adapters.first() else {
            return Err(RuntimeError::Lora {
                target: String::new(),
                reason: "at least one LoRA adapter is required for fusion".to_owned(),
            });
        };
        let in_features = first.in_features();
        let out_features = first.out_features();
        let expected = out_features
            .checked_mul(in_features)
            .ok_or_else(|| first.invalid("adapter geometry overflows usize".to_owned()))?;
        if base.len() != expected {
            return Err(first.invalid(format!(
                "base weight has {} entries, expected {expected}",
                base.len()
            )));
        }

        let mut fused = base.to_vec();
        for &(adapter, weight) in adapters {
            if !weight.is_finite() {
                return Err(adapter.invalid("fusion weight must be finite".to_owned()));
            }
            if adapter.in_features() != in_features || adapter.out_features() != out_features {
                return Err(adapter.invalid(format!(
                    "adapter geometry ({}x{}) mismatches ({out_features}x{in_features})",
                    adapter.out_features(),
                    adapter.in_features()
                )));
            }
            let scale = adapter.scale() * weight;
            for (out_index, row) in fused.chunks_exact_mut(in_features).enumerate() {
                for (in_index, dst) in row.iter_mut().enumerate() {
                    let mut delta = 0.0f32;
                    for rank_index in 0..adapter.rank {
                        let b = adapter.b[out_index * adapter.rank + rank_index];
                        let a = adapter.a[rank_index * in_features + in_index];
                        delta = b.mul_add(a, delta);
                    }
                    *dst = delta.mul_add(scale, *dst);
                }
            }
        }
        if fused.iter().any(|value| !value.is_finite()) {
            return Err(first.invalid("merged weights are not finite".to_owned()));
        }
        Ok(fused)
    }

    fn invalid(&self, reason: String) -> RuntimeError {
        RuntimeError::Lora {
            target: self.target.clone(),
            reason,
        }
    }
}

/// A named, immutable set of merged weights keyed by target tensor name.
#[derive(Debug, Default, Clone)]
pub(crate) struct LoraSet {
    merged: HashMap<String, Arc<[f32]>>,
}

impl LoraSet {
    pub(crate) fn insert(&mut self, target: String, weights: Vec<f32>) {
        self.merged.insert(target, Arc::from(weights));
    }
}

/// Installed adapter sets plus the currently active name.
#[derive(Debug, Default)]
pub(crate) struct LoraRegistry {
    sets: HashMap<String, Arc<LoraSet>>,
    active: Option<String>,
    revision: u64,
}

impl LoraRegistry {
    pub(crate) fn install(&mut self, name: String, set: LoraSet) {
        self.sets.insert(name.clone(), Arc::new(set));
        if self.active.is_none() {
            self.active = Some(name);
        }
        self.revision = self.revision.wrapping_add(1);
    }

    pub(crate) fn activate(&mut self, name: &str) -> Result<(), RuntimeError> {
        if !self.sets.contains_key(name) {
            return Err(RuntimeError::UnknownLora(name.to_owned()));
        }
        self.active = Some(name.to_owned());
        self.revision = self.revision.wrapping_add(1);
        Ok(())
    }

    pub(crate) fn deactivate(&mut self) {
        self.active = None;
        self.revision = self.revision.wrapping_add(1);
    }

    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn revision(&self) -> u64 {
        self.revision
    }

    pub(crate) fn installed(&self) -> Vec<String> {
        let mut names: Vec<String> = self.sets.keys().cloned().collect();
        names.sort_unstable();
        names
    }

    pub(crate) fn active_name(&self) -> Option<&str> {
        self.active.as_deref()
    }

    pub(crate) fn merged_weight(&self, target: &str) -> Option<Arc<[f32]>> {
        let active = self.active.as_ref()?;
        self.sets
            .get(active)
            .and_then(|set| set.merged.get(target).cloned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapter_validation_rejects_malformed_geometry() {
        assert!(LoraAdapter::new("blk.0.attn_q.weight", 0, 1.0, vec![1.0], vec![1.0]).is_err());
        assert!(
            LoraAdapter::new("blk.0.attn_q.weight", 1, f32::NAN, vec![1.0], vec![1.0]).is_err()
        );
        assert!(
            LoraAdapter::new(
                "blk.0.attn_q.weight",
                2,
                1.0,
                vec![1.0, 2.0, 3.0],
                vec![1.0, 2.0]
            )
            .is_err()
        );
        assert!(
            LoraAdapter::new(
                "blk.0.attn_q.weight",
                1,
                1.0,
                vec![1.0, f32::INFINITY],
                vec![1.0, 2.0]
            )
            .is_err()
        );
    }

    #[test]
    fn rank_one_merge_matches_the_low_rank_update() {
        let adapter = LoraAdapter::new(
            "blk.0.attn_q.weight",
            1,
            1.0,
            vec![1.0, 2.0],
            vec![3.0, 4.0],
        )
        .unwrap();
        assert_eq!(adapter.target(), "blk.0.attn_q.weight");
        assert_eq!(adapter.rank(), 1);
        assert_eq!(adapter.alpha(), 1.0);
        assert_eq!(adapter.scale(), 1.0);
        assert_eq!(adapter.in_features(), 2);
        assert_eq!(adapter.out_features(), 2);

        let merged = adapter.merge(&[0.0; 4]).unwrap();
        assert_eq!(merged, [3.0, 6.0, 4.0, 8.0]);
        assert!(
            adapter
                .merge(&[1.0; 5])
                .unwrap_err()
                .to_string()
                .contains("base weight")
        );
    }

    #[test]
    fn rank_two_merge_uses_alpha_over_rank() {
        let adapter = LoraAdapter::new(
            "blk.0.ffn_down.weight",
            2,
            4.0,
            vec![1.0, 0.0, 0.0, 1.0],
            vec![1.0, 2.0, 3.0, 4.0],
        )
        .unwrap();
        assert_eq!(adapter.scale(), 2.0);
        let merged = adapter.merge(&[0.0; 4]).unwrap();
        // A = I, so delta = 2 * B: [2,4,6,8] in [out, in] order.
        assert_eq!(merged, [2.0, 4.0, 6.0, 8.0]);
    }

    #[test]
    fn registry_supports_install_activate_swap_and_clear() {
        let mut set = LoraSet::default();
        set.insert("blk.0.attn_q.weight".to_owned(), vec![1.0, 2.0]);

        let mut registry = LoraRegistry::default();
        assert_eq!(registry.revision(), 0);
        assert!(registry.merged_weight("blk.0.attn_q.weight").is_none());
        registry.install("first".to_owned(), set);
        assert_eq!(registry.revision(), 1);
        assert_eq!(registry.active_name(), Some("first"));
        assert_eq!(
            registry.merged_weight("blk.0.attn_q.weight").as_deref(),
            Some(&[1.0, 2.0][..])
        );

        let mut second = LoraSet::default();
        second.insert("blk.0.attn_q.weight".to_owned(), vec![3.0, 4.0]);
        registry.install("second".to_owned(), second);
        assert_eq!(registry.active_name(), Some("first"));
        registry.activate("second").unwrap();
        assert_eq!(
            registry.merged_weight("blk.0.attn_q.weight").as_deref(),
            Some(&[3.0, 4.0][..])
        );
        assert!(registry.activate("missing").is_err());
        assert!(registry.merged_weight("missing.target").is_none());

        registry.deactivate();
        assert!(registry.merged_weight("blk.0.attn_q.weight").is_none());
    }

    #[test]
    fn multi_lora_weighted_fusion_matches_linear_superposition() {
        let base = vec![1.0, 2.0, 3.0, 4.0];
        let a1 = LoraAdapter::new(
            "blk.0.attn_q.weight",
            1,
            2.0,
            vec![1.0, -1.0],
            vec![2.0, 0.5],
        )
        .unwrap();
        let a2 = LoraAdapter::new(
            "blk.0.attn_q.weight",
            1,
            1.0,
            vec![0.5, 1.0],
            vec![1.0, -2.0],
        )
        .unwrap();
        let fused = LoraAdapter::merge_weighted(&base, &[(&a1, 0.5), (&a2, 0.25)]).unwrap();
        // a1 scale = 2.0 * 0.5 = 1.0; delta1 = [[2, -2], [0.5, -0.5]]
        // a2 scale = 1.0 * 0.25 = 0.25; delta2 = [[0.125, 0.25], [-0.25, -0.5]]
        let expected = [
            1.0 + 2.0 + 0.125,
            2.0 - 2.0 + 0.25,
            3.0 + 0.5 - 0.25,
            4.0 - 0.5 - 0.5,
        ];
        for (got, exp) in fused.iter().zip(expected) {
            assert!((got - exp).abs() < 1e-6, "got={got} exp={exp}");
        }
        assert!(LoraAdapter::merge_weighted(&base, &[]).is_err());
        assert!(LoraAdapter::merge_weighted(&base, &[(&a1, f32::NAN)]).is_err());
    }
}
