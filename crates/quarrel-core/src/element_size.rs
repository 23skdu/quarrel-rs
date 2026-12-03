//! Canonical element-size contract for each execution backend.
//!
//! The runtime deliberately keeps different precisions in different buffers:
//! CPU executes F32 activations over dequantized weights, CUDA stores FP16
//! weights but keeps activations in FP32, and Metal uses FP16 for both. Token
//! positions and paged-KV block tables stay FP32 on every backend because they
//! are addressing/index metadata, not model values. This module is the single
//! machine-readable form of that contract; the tests in this module fail if a
//! declared buffer width changes.

use crate::CoreError;

/// Execution backend whose buffer widths are audited.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Backend {
    /// Scalar/SIMD CPU execution.
    Cpu,
    /// NVIDIA GPU execution through CUDA.
    Cuda,
    /// Apple GPU execution through Metal.
    Metal,
}

impl Backend {
    /// Stable lowercase name used in error messages and documentation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::Metal => "metal",
        }
    }
}

/// Buffer category covered by the audit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Buffer {
    /// Persistent model weights (quantized storage is expanded to this width).
    Weights,
    /// Transformer activations and attention scores.
    Activations,
    /// RoPE token positions.
    Positions,
    /// Paged-KV block table indices.
    BlockTables,
}

impl Buffer {
    /// Stable lowercase name used in error messages and documentation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Weights => "weights",
            Self::Activations => "activations",
            Self::Positions => "positions",
            Self::BlockTables => "block_tables",
        }
    }
}

/// Element type stored in a backend buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Element {
    /// IEEE binary32.
    F32,
    /// IEEE binary16.
    F16,
}

impl Element {
    /// Number of bytes occupied by one element.
    #[must_use]
    pub const fn bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }
}

/// Declared buffer widths for one backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElementSizeAudit {
    /// Backend these widths apply to.
    pub backend: Backend,
    /// Width used for model weights.
    pub weights: Element,
    /// Width used for activations.
    pub activations: Element,
    /// Width used for token positions.
    pub positions: Element,
    /// Width used for paged-KV block tables.
    pub block_tables: Element,
}

impl ElementSizeAudit {
    /// Width of one buffer category.
    #[must_use]
    pub const fn element(self, buffer: Buffer) -> Element {
        match buffer {
            Buffer::Weights => self.weights,
            Buffer::Activations => self.activations,
            Buffer::Positions => self.positions,
            Buffer::BlockTables => self.block_tables,
        }
    }

    /// Bytes per element for one buffer category.
    #[must_use]
    pub const fn bytes_per_element(self, buffer: Buffer) -> usize {
        self.element(buffer).bytes()
    }

    /// Verify that this backend follows the project-wide element-size policy.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::ElementSizeAudit`] naming the first buffer whose
    /// declared width does not match the contract.
    pub fn validate(self) -> Result<(), CoreError> {
        let expected = match self.backend {
            Backend::Cpu => (Element::F32, Element::F32),
            Backend::Cuda => (Element::F16, Element::F32),
            Backend::Metal => (Element::F16, Element::F16),
        };
        for (buffer, actual, wanted) in [
            (Buffer::Weights, self.weights, expected.0),
            (Buffer::Activations, self.activations, expected.1),
            (Buffer::Positions, self.positions, Element::F32),
            (Buffer::BlockTables, self.block_tables, Element::F32),
        ] {
            if actual != wanted {
                return Err(CoreError::ElementSizeAudit(format!(
                    "{} {} must be {:?}, found {:?}",
                    self.backend.as_str(),
                    buffer.as_str(),
                    wanted,
                    actual
                )));
            }
        }
        Ok(())
    }
}

/// CPU element-size contract: F32 weights and F32 activations.
pub const CPU: ElementSizeAudit = ElementSizeAudit {
    backend: Backend::Cpu,
    weights: Element::F32,
    activations: Element::F32,
    positions: Element::F32,
    block_tables: Element::F32,
};

/// CUDA element-size contract: FP16 weights, FP32 activations.
pub const CUDA: ElementSizeAudit = ElementSizeAudit {
    backend: Backend::Cuda,
    weights: Element::F16,
    activations: Element::F32,
    positions: Element::F32,
    block_tables: Element::F32,
};

/// Metal element-size contract: FP16 weights and activations.
pub const METAL: ElementSizeAudit = ElementSizeAudit {
    backend: Backend::Metal,
    weights: Element::F16,
    activations: Element::F16,
    positions: Element::F32,
    block_tables: Element::F32,
};

/// Every audited backend, in stable order.
pub const ALL: [ElementSizeAudit; 3] = [CPU, CUDA, METAL];

/// Look up the element-size contract for a backend.
#[must_use]
pub const fn for_backend(backend: Backend) -> &'static ElementSizeAudit {
    match backend {
        Backend::Cpu => &CPU,
        Backend::Cuda => &CUDA,
        Backend::Metal => &METAL,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn declared_backend_widths_match_the_roadmap_contract() {
        assert_eq!(CPU.weights, Element::F32);
        assert_eq!(CPU.activations, Element::F32);
        assert_eq!(CUDA.weights, Element::F16);
        assert_eq!(CUDA.activations, Element::F32);
        assert_eq!(METAL.weights, Element::F16);
        assert_eq!(METAL.activations, Element::F16);

        for audit in ALL {
            assert_eq!(audit.positions, Element::F32);
            assert_eq!(audit.block_tables, Element::F32);
            audit.validate().unwrap();
            assert_eq!(for_backend(audit.backend), &audit);
        }
    }

    #[test]
    fn every_buffer_is_audited_for_every_backend() {
        let buffers = [
            Buffer::Weights,
            Buffer::Activations,
            Buffer::Positions,
            Buffer::BlockTables,
        ];
        for audit in ALL {
            let mut names: Vec<String> = buffers
                .iter()
                .map(|buffer| format!("{:?}", audit.element(*buffer)))
                .collect();
            names.sort_unstable();
            assert_eq!(names.len(), 4);
        }
        assert_eq!(CPU.backend.as_str(), "cpu");
        assert_eq!(CUDA.backend.as_str(), "cuda");
        assert_eq!(METAL.backend.as_str(), "metal");
        assert_eq!(Buffer::BlockTables.as_str(), "block_tables");
    }

    #[test]
    fn invalid_widths_are_rejected() {
        let bad_positions = ElementSizeAudit {
            positions: Element::F16,
            ..CPU
        };
        assert!(matches!(
            bad_positions.validate(),
            Err(CoreError::ElementSizeAudit(message)) if message.contains("positions")
        ));
        let bad_weights = ElementSizeAudit {
            weights: Element::F32,
            ..CUDA
        };
        assert!(matches!(
            bad_weights.validate(),
            Err(CoreError::ElementSizeAudit(message)) if message.contains("weights")
        ));
        let bad_activations = ElementSizeAudit {
            activations: Element::F32,
            ..METAL
        };
        assert!(matches!(
            bad_activations.validate(),
            Err(CoreError::ElementSizeAudit(message)) if message.contains("activations")
        ));
    }

    #[test]
    fn element_widths_are_stable() {
        assert_eq!(Element::F32.bytes(), std::mem::size_of::<f32>());
        assert_eq!(Element::F16.bytes(), 2);
        assert_eq!(CPU.bytes_per_element(Buffer::Activations), 4);
        assert_eq!(CUDA.bytes_per_element(Buffer::Weights), 2);
    }

    #[test]
    fn forbid_unsafe_code_is_enforced_outside_simd_and_ffi_crates() {
        let workspace_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(std::path::Path::parent)
            .expect("workspace root");
        let safe_roots = [
            "crates/quarrel-api/src/lib.rs",
            "crates/quarrel-backend-cpu/src/lib.rs",
            "crates/quarrel-backend-metal/src/lib.rs",
            "crates/quarrel-backend-rocm/src/lib.rs",
            "crates/quarrel-backend-vulkan/src/lib.rs",
            "crates/quarrel-cli/src/main.rs",
            "crates/quarrel-core/src/lib.rs",
            "crates/quarrel-engine/src/lib.rs",
            "crates/quarrel-flight/src/lib.rs",
            "crates/quarrel-gguf/src/bin/quarrel-quantize.rs",
            "crates/quarrel-observability/src/lib.rs",
            "crates/quarrel-oracle/src/lib.rs",
            "crates/quarrel-runtime/src/lib.rs",
            "crates/quarrel-runtime/src/bin/quarrel-generate.rs",
            "crates/quarrel-runtime/src/bin/quarrel-tokens.rs",
            "crates/quarrel-server/src/lib.rs",
            "crates/quarrel-server/src/main.rs",
        ];
        for rel in safe_roots {
            let source = std::fs::read_to_string(workspace_root.join(rel)).expect(rel);
            assert!(
                source.contains("#![forbid(unsafe_code)]"),
                "{rel} must declare #![forbid(unsafe_code)] per Goal G7"
            );
        }
    }
}
