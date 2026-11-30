//! GGUF multimodal projector (`mmproj`) weight loader and projection execution.
//!
//! Loads CLIP/SigLIP vision and audio projector tensors (`mm.0.weight`,
//! `mm.2.weight`, `v.mm.*`, `a.mm.*`, `mmproj.*`) from standalone `mmproj`
//! GGUF files via [`quarrel_gguf::GgufFile`] and projects vision/audio feature
//! vectors into the language model's `hidden_size` embedding space.

use std::path::Path;

use quarrel_gguf::{GgufFile, GgufHeader, MetadataValue, quant};

use crate::RuntimeError;
use crate::forward::gelu_tanh;

/// Metadata extracted from a GGUF `mmproj` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MmprojConfig {
    /// Vision encoder hidden width (`clip.vision.embedding_length`), if present.
    pub vision_hidden_size: Option<usize>,
    /// Vision patch edge size (`clip.vision.patch_size`), if present.
    pub vision_patch_size: Option<usize>,
    /// Vision input resolution (`clip.vision.image_size`), if present.
    pub vision_image_size: Option<usize>,
    /// Output projection width matching the text model's `hidden_size`.
    pub projection_dim: usize,
    /// Audio encoder hidden width (`clip.audio.embedding_length`), if present.
    pub audio_hidden_size: Option<usize>,
}

#[derive(Debug, Clone)]
struct LinearLayer {
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
    rows: usize,
    cols: usize,
}

impl LinearLayer {
    fn forward(&self, input: &[f32]) -> Result<Vec<f32>, RuntimeError> {
        if input.len() != self.cols {
            return Err(RuntimeError::TensorShape {
                name: "mmproj.input".to_owned(),
                shape: vec![input.len() as u64],
                expected: vec![self.cols as u64],
            });
        }
        let mut out = vec![0.0f32; self.rows];
        for (r, dst) in out.iter_mut().enumerate() {
            let row = &self.weight[r * self.cols..(r + 1) * self.cols];
            let mut acc = 0.0f32;
            for (&w, &x) in row.iter().zip(input) {
                acc += w * x;
            }
            if let Some(bias) = &self.bias {
                acc += bias[r];
            }
            *dst = acc;
        }
        Ok(out)
    }
}

/// Loaded CLIP/SigLIP vision and audio multimodal projector from a GGUF file.
#[derive(Debug, Clone)]
pub struct MmprojProjector {
    config: MmprojConfig,
    vision_l1: Option<LinearLayer>,
    vision_l2: Option<LinearLayer>,
    audio_l1: Option<LinearLayer>,
}

impl MmprojProjector {
    /// Opens and loads an `mmproj` GGUF file from `path`.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] if the file cannot be parsed, has no recognized
    /// vision or audio projector tensors, or has mismatched tensor shapes.
    pub fn open(path: &Path) -> Result<Self, RuntimeError> {
        let bytes = std::fs::read(path).map_err(|err| RuntimeError::Generation(err.to_string()))?;
        let gguf = GgufFile::from_bytes(&bytes)?;
        let header = gguf.header();

        let vision_l1 = load_first_linear(
            &gguf,
            &[
                ("mm.0.weight", Some("mm.0.bias")),
                ("v.mm.0.weight", Some("v.mm.0.bias")),
                ("vision_proj.weight", Some("vision_proj.bias")),
            ],
        )?;
        let vision_l2 = load_first_linear(
            &gguf,
            &[
                ("mm.2.weight", Some("mm.2.bias")),
                ("v.mm.2.weight", Some("v.mm.2.bias")),
            ],
        )?;
        let audio_l1 = load_first_linear(
            &gguf,
            &[
                ("a.mm.0.weight", Some("a.mm.0.bias")),
                ("audio_proj.weight", Some("audio_proj.bias")),
            ],
        )?;

        if vision_l1.is_none() && audio_l1.is_none() {
            return Err(RuntimeError::Metadata {
                key: "mm.0.weight / a.mm.0.weight".to_owned(),
                reason: "mmproj vision or audio projector tensors not found".to_owned(),
            });
        }

        let inferred_proj_dim = vision_l2
            .as_ref()
            .or(vision_l1.as_ref())
            .or(audio_l1.as_ref())
            .map_or(0, |l| l.rows);

        let config = MmprojConfig {
            vision_hidden_size: opt_usize(header, "clip.vision.embedding_length")
                .or_else(|| vision_l1.as_ref().map(|l| l.cols)),
            vision_patch_size: opt_usize(header, "clip.vision.patch_size"),
            vision_image_size: opt_usize(header, "clip.vision.image_size"),
            projection_dim: opt_usize(header, "clip.vision.projection_dim")
                .unwrap_or(inferred_proj_dim),
            audio_hidden_size: opt_usize(header, "clip.audio.embedding_length")
                .or_else(|| audio_l1.as_ref().map(|l| l.cols)),
        };

        Ok(Self {
            config,
            vision_l1,
            vision_l2,
            audio_l1,
        })
    }

    /// Projector metadata and inferred dimensions.
    #[must_use]
    pub const fn config(&self) -> &MmprojConfig {
        &self.config
    }

    /// Returns `true` if vision projector weights were loaded.
    #[must_use]
    pub const fn has_vision(&self) -> bool {
        self.vision_l1.is_some()
    }

    /// Returns `true` if audio projector weights were loaded.
    #[must_use]
    pub const fn has_audio(&self) -> bool {
        self.audio_l1.is_some()
    }

    /// Projects a vision encoder feature vector into the text model's `hidden_size` space.
    ///
    /// Runs `Linear1` followed by `GELU + Linear2` when a 2-layer MLP is present.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] if no vision projector was loaded or `features.len()` does not
    /// match the input width.
    pub fn project_vision_features(&self, features: &[f32]) -> Result<Vec<f32>, RuntimeError> {
        let Some(l1) = &self.vision_l1 else {
            return Err(RuntimeError::Generation(
                "vision projector weights not loaded".to_owned(),
            ));
        };
        let mut hidden = l1.forward(features)?;
        if let Some(l2) = &self.vision_l2 {
            for v in &mut hidden {
                *v = gelu_tanh(*v);
            }
            hidden = l2.forward(&hidden)?;
        }
        Ok(hidden)
    }

    /// Projects an audio encoder feature vector into the text model's `hidden_size` space.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] if no audio projector was loaded or `features.len()` does not
    /// match the input width.
    pub fn project_audio_features(&self, features: &[f32]) -> Result<Vec<f32>, RuntimeError> {
        let Some(l1) = &self.audio_l1 else {
            return Err(RuntimeError::Generation(
                "audio projector weights not loaded".to_owned(),
            ));
        };
        l1.forward(features)
    }
}

fn opt_usize(header: &GgufHeader, key: &str) -> Option<usize> {
    match header.metadata.get(key)? {
        MetadataValue::Uint32(v) => Some(*v as usize),
        MetadataValue::Int32(v) if *v >= 0 => Some(*v as usize),
        MetadataValue::Uint64(v) => usize::try_from(*v).ok(),
        MetadataValue::Int64(v) if *v >= 0 => usize::try_from(*v).ok(),
        _ => None,
    }
}

fn load_first_linear(
    gguf: &GgufFile,
    candidates: &[(&str, Option<&str>)],
) -> Result<Option<LinearLayer>, RuntimeError> {
    for &(weight_name, bias_name) in candidates {
        let Ok(tensor) = gguf.tensor(weight_name) else {
            continue;
        };
        let shape = tensor.shape();
        if shape.len() != 2 {
            return Err(RuntimeError::TensorShape {
                name: weight_name.to_owned(),
                shape: shape.to_vec(),
                expected: vec![0, 0],
            });
        }
        let cols = shape[0] as usize;
        let rows = shape[1] as usize;
        let mut weight = vec![0.0f32; rows * cols];
        quant::dequantize(tensor.as_bytes(), tensor.dtype(), &mut weight)?;

        let bias = if let Some(b_name) = bias_name
            && let Ok(b_tensor) = gguf.tensor(b_name)
        {
            if b_tensor.shape() != [rows as u64] {
                return Err(RuntimeError::TensorShape {
                    name: b_name.to_owned(),
                    shape: b_tensor.shape().to_vec(),
                    expected: vec![rows as u64],
                });
            }
            let mut b_vec = vec![0.0f32; rows];
            quant::dequantize(b_tensor.as_bytes(), b_tensor.dtype(), &mut b_vec)?;
            Some(b_vec)
        } else {
            None
        };

        return Ok(Some(LinearLayer {
            weight,
            bias,
            rows,
            cols,
        }));
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use quarrel_gguf::{DType, GgufVersion, GgufWriter};
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * 4);
        for &v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn loads_and_executes_vision_mlp_and_audio_projector_from_gguf() {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("quarrel-mmproj-{}-{id}.gguf", std::process::id()));

        let mut writer = GgufWriter::new(GgufVersion::V3);
        writer
            .set_metadata("clip.vision.embedding_length", MetadataValue::Uint32(3))
            .unwrap();
        writer
            .set_metadata("clip.vision.patch_size", MetadataValue::Uint32(14))
            .unwrap();
        writer
            .set_metadata("clip.vision.image_size", MetadataValue::Uint32(28))
            .unwrap();
        writer
            .set_metadata("clip.vision.projection_dim", MetadataValue::Uint32(2))
            .unwrap();
        writer
            .set_metadata("clip.audio.embedding_length", MetadataValue::Uint32(2))
            .unwrap();

        // mm.0: [cols=3, rows=2]
        writer
            .add_tensor(
                "mm.0.weight",
                vec![3, 2],
                DType::F32,
                f32_bytes(&[1.0, 0.0, -1.0, 0.0, 2.0, 0.5]),
            )
            .unwrap();
        writer
            .add_tensor("mm.0.bias", vec![2], DType::F32, f32_bytes(&[0.25, -0.5]))
            .unwrap();
        // mm.2: [cols=2, rows=2]
        writer
            .add_tensor(
                "mm.2.weight",
                vec![2, 2],
                DType::F32,
                f32_bytes(&[1.0, 0.5, -0.5, 1.0]),
            )
            .unwrap();
        writer
            .add_tensor("mm.2.bias", vec![2], DType::F32, f32_bytes(&[0.1, 0.2]))
            .unwrap();

        // a.mm.0: [cols=2, rows=2]
        writer
            .add_tensor(
                "a.mm.0.weight",
                vec![2, 2],
                DType::F32,
                f32_bytes(&[2.0, -1.0, 0.5, 1.5]),
            )
            .unwrap();
        writer
            .add_tensor("a.mm.0.bias", vec![2], DType::F32, f32_bytes(&[0.0, 1.0]))
            .unwrap();

        let mut file = std::fs::File::create(&path).unwrap();
        writer.write_to(&mut file).unwrap();

        let proj = MmprojProjector::open(&path).unwrap();
        assert!(proj.has_vision());
        assert!(proj.has_audio());
        assert_eq!(proj.config().vision_hidden_size, Some(3));
        assert_eq!(proj.config().vision_patch_size, Some(14));
        assert_eq!(proj.config().vision_image_size, Some(28));
        assert_eq!(proj.config().projection_dim, 2);
        assert_eq!(proj.config().audio_hidden_size, Some(2));

        let vis = proj.project_vision_features(&[2.0, 1.0, 1.0]).unwrap();
        let h0 = gelu_tanh(1.0 * 2.0 + 0.0 * 1.0 - 1.0 * 1.0 + 0.25);
        let h1 = gelu_tanh(0.0 * 2.0 + 2.0 * 1.0 + 0.5 * 1.0 - 0.5);
        let expected_v0 = 1.0 * h0 + 0.5 * h1 + 0.1;
        let expected_v1 = -0.5 * h0 + 1.0 * h1 + 0.2;
        assert!((vis[0] - expected_v0).abs() < 1e-6);
        assert!((vis[1] - expected_v1).abs() < 1e-6);

        let aud = proj.project_audio_features(&[3.0, 2.0]).unwrap();
        assert!((aud[0] - 4.0).abs() < 1e-6);
        assert!((aud[1] - 5.5).abs() < 1e-6);

        // Shape mismatch errors are typed.
        assert!(proj.project_vision_features(&[1.0]).is_err());
        assert!(proj.project_audio_features(&[1.0, 2.0, 3.0]).is_err());

        let _ = std::fs::remove_file(&path);
    }
}
