//! Metal backend stub.
//!
//! Real MSL kernels and the tensor pool are tracked under `P6-03` and require
//! macOS to build and test. This crate currently provides a no-op placeholder so
//! the workspace compiles on every platform; the implementation is pending.

#![cfg_attr(not(target_os = "macos"), allow(unused))]

/// Placeholder backend type. Replaced by the real Metal implementation in `P6-03`.
pub struct MetalBackend;

impl MetalBackend {
    /// Construct a placeholder backend (no-op on non-macOS).
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl Default for MetalBackend {
    fn default() -> Self {
        Self::new()
    }
}
