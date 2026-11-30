//! Vector similarity store with exact flat search and coarse IVF indexing.
//!
//! Uses [`quarrel_simd::dot_f32`] for inner-product acceleration and enforces
//! finite-element and dimension invariants on all inserts and queries.

use std::cmp::Ordering;

use crate::EngineError;

/// Similarity / distance metric used by [`VectorStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistanceMetric {
    /// Cosine similarity in `[-1.0, 1.0]` (higher is more similar).
    Cosine,
    /// Inner product `dot(a, b)` (higher is more similar).
    Dot,
    /// Negative squared Euclidean distance `-||a - b||^2` (higher is closer, max `0.0`).
    L2,
}

/// Search result returned by [`VectorStore::search`] and [`VectorStore::search_ivf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchHit {
    /// Identifier of the matched vector.
    pub id: u64,
    /// Similarity score under the store's [`DistanceMetric`] (higher is better).
    pub score: f32,
}

/// Optional inverted-file (IVF) coarse partition built over a [`VectorStore`].
#[derive(Debug, Clone, PartialEq)]
struct IvfIndex {
    centroids: Vec<Vec<f32>>,
    lists: Vec<Vec<usize>>,
}

/// In-memory vector store supporting exact flat scan and coarse IVF search.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorStore {
    dim: usize,
    metric: DistanceMetric,
    ids: Vec<u64>,
    vectors: Vec<Vec<f32>>,
    ivf: Option<IvfIndex>,
}

impl VectorStore {
    /// Creates an empty vector store for vectors of length `dim`.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidParams`] if `dim == 0`.
    pub fn new(dim: usize, metric: DistanceMetric) -> Result<Self, EngineError> {
        if dim == 0 {
            return Err(EngineError::InvalidParams {
                reason: "vector dimension must be non-zero",
            });
        }
        Ok(Self {
            dim,
            metric,
            ids: Vec::new(),
            vectors: Vec::new(),
            ivf: None,
        })
    }

    /// Vector dimensionality enforced by this store.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Similarity metric configured for this store.
    #[must_use]
    pub const fn metric(&self) -> DistanceMetric {
        self.metric
    }

    /// Number of stored vectors.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Returns `true` if no vectors have been inserted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Inserts a vector under `id`. Invalidates any previously built IVF index.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidParams`] if `values.len() != self.dim()` or any element is
    /// non-finite.
    pub fn insert(&mut self, id: u64, values: Vec<f32>) -> Result<(), EngineError> {
        self.validate_vector(&values)?;
        self.ids.push(id);
        self.vectors.push(values);
        self.ivf = None;
        Ok(())
    }

    /// Computes exact similarity scores against all stored vectors and returns the top `k` hits
    /// ordered from highest score to lowest.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidParams`] if `query.len() != self.dim()` or contains non-finite
    /// values.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<SearchHit>, EngineError> {
        self.validate_vector(query)?;
        if k == 0 || self.is_empty() {
            return Ok(Vec::new());
        }
        let mut hits: Vec<SearchHit> = self
            .ids
            .iter()
            .zip(&self.vectors)
            .map(|(&id, vec)| SearchHit {
                id,
                score: self.score_pair(query, vec),
            })
            .collect();
        sort_and_truncate(&mut hits, k);
        Ok(hits)
    }

    /// Builds a deterministic coarse IVF index with up to `n_lists` centroids via k-means.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidParams`] if `n_lists == 0`.
    pub fn build_ivf(&mut self, n_lists: usize) -> Result<(), EngineError> {
        if n_lists == 0 {
            return Err(EngineError::InvalidParams {
                reason: "IVF list count must be non-zero",
            });
        }
        if self.vectors.is_empty() {
            self.ivf = Some(IvfIndex {
                centroids: Vec::new(),
                lists: Vec::new(),
            });
            return Ok(());
        }
        let k = n_lists.min(self.vectors.len());
        let step = (self.vectors.len() / k).max(1);
        let mut centroids: Vec<Vec<f32>> = (0..k)
            .map(|i| self.vectors[(i * step).min(self.vectors.len() - 1)].clone())
            .collect();
        let mut assignments = vec![0usize; self.vectors.len()];

        // 8 deterministic Lloyd iterations are plenty for coarse IVF partitioning.
        for _ in 0..8 {
            for (idx, vec) in self.vectors.iter().enumerate() {
                assignments[idx] = nearest_centroid(vec, &centroids);
            }
            let mut sums = vec![vec![0.0f32; self.dim]; k];
            let mut counts = vec![0usize; k];
            for (idx, vec) in self.vectors.iter().enumerate() {
                let cluster = assignments[idx];
                counts[cluster] += 1;
                for (dst, &src) in sums[cluster].iter_mut().zip(vec) {
                    *dst += src;
                }
            }
            for (c, sum) in sums.into_iter().enumerate() {
                if counts[c] > 0 {
                    let inv = 1.0 / (counts[c] as f32);
                    for (dst, s) in centroids[c].iter_mut().zip(sum) {
                        *dst = s * inv;
                    }
                }
            }
        }

        let mut lists = vec![Vec::new(); k];
        for (idx, &cluster) in assignments.iter().enumerate() {
            lists[cluster].push(idx);
        }
        self.ivf = Some(IvfIndex { centroids, lists });
        Ok(())
    }

    /// Searches at most `n_probe` nearest IVF lists and returns the top `k` hits.
    ///
    /// Falls back to exact [`Self::search`] if [`Self::build_ivf`] has not been called.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidParams`] if `n_probe == 0`, `query.len() != self.dim()`, or
    /// `query` contains non-finite values.
    pub fn search_ivf(
        &self,
        query: &[f32],
        k: usize,
        n_probe: usize,
    ) -> Result<Vec<SearchHit>, EngineError> {
        if n_probe == 0 {
            return Err(EngineError::InvalidParams {
                reason: "n_probe must be non-zero",
            });
        }
        self.validate_vector(query)?;
        if k == 0 || self.is_empty() {
            return Ok(Vec::new());
        }
        let Some(ivf) = &self.ivf else {
            return self.search(query, k);
        };
        if ivf.centroids.is_empty() {
            return Ok(Vec::new());
        }

        let mut centroid_scores: Vec<(usize, f32)> = ivf
            .centroids
            .iter()
            .enumerate()
            .map(|(cid, c)| (cid, -squared_l2(query, c)))
            .collect();
        centroid_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));

        let mut hits = Vec::new();
        for (cid, _) in centroid_scores.into_iter().take(n_probe) {
            for &row in &ivf.lists[cid] {
                hits.push(SearchHit {
                    id: self.ids[row],
                    score: self.score_pair(query, &self.vectors[row]),
                });
            }
        }
        sort_and_truncate(&mut hits, k);
        Ok(hits)
    }

    fn validate_vector(&self, vec: &[f32]) -> Result<(), EngineError> {
        if vec.len() != self.dim {
            return Err(EngineError::InvalidParams {
                reason: "vector dimension mismatch",
            });
        }
        if vec.iter().any(|v| !v.is_finite()) {
            return Err(EngineError::InvalidParams {
                reason: "vector contains non-finite elements",
            });
        }
        Ok(())
    }

    fn score_pair(&self, a: &[f32], b: &[f32]) -> f32 {
        match self.metric {
            DistanceMetric::Dot => quarrel_simd::dot_f32(a, b).unwrap_or(0.0),
            DistanceMetric::L2 => -squared_l2(a, b),
            DistanceMetric::Cosine => {
                let dot = quarrel_simd::dot_f32(a, b).unwrap_or(0.0);
                let na = quarrel_simd::dot_f32(a, a).unwrap_or(0.0).sqrt();
                let nb = quarrel_simd::dot_f32(b, b).unwrap_or(0.0).sqrt();
                if na == 0.0 || nb == 0.0 {
                    0.0
                } else {
                    (dot / (na * nb)).clamp(-1.0, 1.0)
                }
            }
        }
    }
}

fn squared_l2(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum()
}

fn nearest_centroid(vec: &[f32], centroids: &[Vec<f32>]) -> usize {
    let mut best_idx = 0usize;
    let mut best_dist = f32::INFINITY;
    for (idx, c) in centroids.iter().enumerate() {
        let d = squared_l2(vec, c);
        if d < best_dist {
            best_dist = d;
            best_idx = idx;
        }
    }
    best_idx
}

fn sort_and_truncate(hits: &mut Vec<SearchHit>, k: usize) {
    hits.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.id.cmp(&b.id))
    });
    hits.truncate(k);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_dimensions_and_finiteness() {
        assert!(VectorStore::new(0, DistanceMetric::Cosine).is_err());
        let mut store = VectorStore::new(3, DistanceMetric::Cosine).unwrap();
        assert!(store.is_empty());
        assert_eq!(store.dim(), 3);
        assert_eq!(store.metric(), DistanceMetric::Cosine);

        assert!(store.insert(1, vec![1.0, 2.0]).is_err());
        assert!(store.insert(1, vec![1.0, f32::NAN, 0.0]).is_err());
        assert!(store.search(&[1.0, 2.0], 1).is_err());
        assert!(store.search(&[1.0, f32::INFINITY, 0.0], 1).is_err());
        assert!(store.build_ivf(0).is_err());
        assert!(store.search_ivf(&[1.0, 0.0, 0.0], 1, 0).is_err());
    }

    #[test]
    fn exact_cosine_dot_and_l2_search_rank_correctly() {
        let mut cos = VectorStore::new(2, DistanceMetric::Cosine).unwrap();
        cos.insert(10, vec![1.0, 0.0]).unwrap();
        cos.insert(20, vec![0.0, 1.0]).unwrap();
        cos.insert(30, vec![2.0, 2.0]).unwrap();
        assert_eq!(cos.len(), 3);
        let hits = cos.search(&[1.0, 0.0], 2).unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].id, 10);
        assert!((hits[0].score - 1.0).abs() < 1e-6);
        assert_eq!(hits[1].id, 30);

        let mut l2 = VectorStore::new(2, DistanceMetric::L2).unwrap();
        l2.insert(1, vec![10.0, 10.0]).unwrap();
        l2.insert(2, vec![1.0, 1.0]).unwrap();
        let l2_hits = l2.search(&[1.0, 2.0], 2).unwrap();
        assert_eq!(l2_hits[0].id, 2);
        assert!((l2_hits[0].score - (-1.0)).abs() < 1e-6);

        let mut dot = VectorStore::new(2, DistanceMetric::Dot).unwrap();
        dot.insert(1, vec![1.0, 2.0]).unwrap();
        dot.insert(2, vec![3.0, 4.0]).unwrap();
        let dot_hits = dot.search(&[1.0, 1.0], 1).unwrap();
        assert_eq!(dot_hits[0].id, 2);
        assert!((dot_hits[0].score - 7.0).abs() < 1e-6);
    }

    #[test]
    fn ivf_index_finds_exact_nearest_neighbor() {
        let mut store = VectorStore::new(3, DistanceMetric::Cosine).unwrap();
        for i in 0..24u64 {
            let angle = (i as f32) * 0.25;
            store
                .insert(i, vec![angle.cos(), angle.sin(), (i % 3) as f32 * 0.1])
                .unwrap();
        }
        store.build_ivf(4).unwrap();
        let query = [0.25f32.cos(), 0.25f32.sin(), 0.1];
        let exact = store.search(&query, 1).unwrap();
        let approx = store.search_ivf(&query, 1, 2).unwrap();
        assert_eq!(exact[0].id, 1);
        assert_eq!(approx[0].id, exact[0].id);
    }
}
