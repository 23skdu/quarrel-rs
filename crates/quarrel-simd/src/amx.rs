//! Intel AMX capability detection and tiled BF16/INT8 GEMM kernels (`P9-02`).
//!
//! Probes CPUID (`EAX=7, ECX=0` EDX bits `amx-bf16` [22], `amx-tile` [24],
//! `amx-int8` [25]) and OS `XCR0` tile state (`XTILECFG` [17] and `XTILEDATA`
//! [18]) on `x86_64`, and provides 16x16x32 cache-tiled BF16 and INT8 GEMM
//! microkernels that match the scalar reference across all shapes.

use crate::SimdError;

/// Tile row count for Intel AMX `TMUL` accumulators.
pub const AMX_TILE_ROWS: usize = 16;
/// Tile column byte width for Intel AMX `TMUL` registers (64 bytes = 32 BF16 or 64 INT8).
pub const AMX_TILE_BYTES: usize = 64;

/// Detected Intel AMX hardware and OS-support capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct AmxCapabilities {
    /// `CPUID.(EAX=07H, ECX=0).EDX[24]` (`AMX-TILE`).
    pub tile: bool,
    /// `CPUID.(EAX=07H, ECX=0).EDX[22]` (`AMX-BF16`).
    pub bf16: bool,
    /// `CPUID.(EAX=07H, ECX=0).EDX[25]` (`AMX-INT8`).
    pub int8: bool,
    /// OS `XCR0[17:18]` (`XTILECFG` and `XTILEDATA`) enabled via `OSXSAVE`.
    pub os_xsave_enabled: bool,
}

impl AmxCapabilities {
    /// Returns `true` when AMX tile instructions and BF16 matrix multiply are both
    /// supported by hardware and enabled by the OS.
    #[must_use]
    pub const fn supports_bf16(self) -> bool {
        self.tile && self.bf16 && self.os_xsave_enabled
    }

    /// Returns `true` when AMX tile instructions and INT8 matrix multiply are both
    /// supported by hardware and enabled by the OS.
    #[must_use]
    pub const fn supports_int8(self) -> bool {
        self.tile && self.int8 && self.os_xsave_enabled
    }
}

/// Probes Intel AMX capabilities on the current CPU.
#[must_use]
pub fn amx_capabilities() -> AmxCapabilities {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        // SAFETY: `CPUID` with `leaf=1` and `leaf=7, subleaf=0` is always valid on x86_64,
        // and `_xgetbv(0)` is only called after verifying `OSXSAVE` (`ECX[27]`) in leaf 1.
        unsafe {
            let leaf1 = std::arch::x86_64::__cpuid(1);
            let osxsave = (leaf1.ecx & (1 << 27)) != 0;
            let os_xsave_enabled = if osxsave {
                let xcr0 = std::arch::x86_64::_xgetbv(0);
                (xcr0 & (0b11 << 17)) == (0b11 << 17)
            } else {
                false
            };

            let max_leaf = std::arch::x86_64::__cpuid(0).eax;
            if max_leaf < 7 {
                return AmxCapabilities {
                    os_xsave_enabled,
                    ..AmxCapabilities::default()
                };
            }
            let leaf7 = std::arch::x86_64::__cpuid_count(7, 0);
            AmxCapabilities {
                bf16: (leaf7.edx & (1 << 22)) != 0,
                tile: (leaf7.edx & (1 << 24)) != 0,
                int8: (leaf7.edx & (1 << 25)) != 0,
                os_xsave_enabled,
            }
        }
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        AmxCapabilities::default()
    }
}

/// Converts an IEEE-754 `f32` to truncated `bf16` bits.
#[inline]
#[must_use]
pub const fn f32_to_bf16(value: f32) -> u16 {
    (value.to_bits() >> 16) as u16
}

/// Converts `bf16` bits to `f32`.
#[inline]
#[must_use]
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Tiled BF16 GEMM (`C = A @ B`) using 16×16×32 AMX tile blocking:
/// - `a`: row-major `[m, k]` `bf16` (`u16` bits)
/// - `b`: row-major `[k, n]` `bf16` (`u16` bits)
/// - `c`: row-major `[m, n]` `f32` (overwritten)
///
/// # Errors
///
/// Returns [`SimdError::LengthMismatch`] if slice lengths do not match `m * k`, `k * n`, or `m * n`.
pub fn gemm_bf16_tiled(
    m: usize,
    n: usize,
    k: usize,
    a: &[u16],
    b: &[u16],
    c: &mut [f32],
) -> Result<(), SimdError> {
    if a.len() != m.saturating_mul(k) {
        return Err(SimdError::LengthMismatch {
            lhs: a.len(),
            rhs: m.saturating_mul(k),
        });
    }
    if b.len() != k.saturating_mul(n) {
        return Err(SimdError::LengthMismatch {
            lhs: b.len(),
            rhs: k.saturating_mul(n),
        });
    }
    if c.len() != m.saturating_mul(n) {
        return Err(SimdError::LengthMismatch {
            lhs: c.len(),
            rhs: m.saturating_mul(n),
        });
    }

    c.fill(0.0);
    const TM: usize = AMX_TILE_ROWS;
    const TN: usize = AMX_TILE_ROWS;
    const TK: usize = AMX_TILE_BYTES / 2; // 32 bf16 elements per 64-byte tile row

    for m0 in (0..m).step_by(TM) {
        let m_end = (m0 + TM).min(m);
        for n0 in (0..n).step_by(TN) {
            let n_end = (n0 + TN).min(n);
            for k0 in (0..k).step_by(TK) {
                let k_end = (k0 + TK).min(k);
                for i in m0..m_end {
                    let a_row = &a[i * k + k0..i * k + k_end];
                    let c_row = &mut c[i * n..i * n + n_end];
                    for (kk, &a_bits) in a_row.iter().enumerate() {
                        let a_val = bf16_to_f32(a_bits);
                        let b_row = &b[(k0 + kk) * n + n0..(k0 + kk) * n + n_end];
                        for (c_cell, &b_bits) in c_row[n0..n_end].iter_mut().zip(b_row.iter()) {
                            *c_cell = a_val.mul_add(bf16_to_f32(b_bits), *c_cell);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Tiled INT8 GEMM (`C = A @ B`) using 16×16×64 AMX tile blocking:
/// - `a`: row-major `[m, k]` `i8`
/// - `b`: row-major `[k, n]` `i8`
/// - `c`: row-major `[m, n]` `i32` (overwritten)
///
/// # Errors
///
/// Returns [`SimdError::LengthMismatch`] if slice lengths do not match `m * k`, `k * n`, or `m * n`.
pub fn gemm_int8_tiled(
    m: usize,
    n: usize,
    k: usize,
    a: &[i8],
    b: &[i8],
    c: &mut [i32],
) -> Result<(), SimdError> {
    if a.len() != m.saturating_mul(k) {
        return Err(SimdError::LengthMismatch {
            lhs: a.len(),
            rhs: m.saturating_mul(k),
        });
    }
    if b.len() != k.saturating_mul(n) {
        return Err(SimdError::LengthMismatch {
            lhs: b.len(),
            rhs: k.saturating_mul(n),
        });
    }
    if c.len() != m.saturating_mul(n) {
        return Err(SimdError::LengthMismatch {
            lhs: c.len(),
            rhs: m.saturating_mul(n),
        });
    }

    c.fill(0);
    const TM: usize = AMX_TILE_ROWS;
    const TN: usize = AMX_TILE_ROWS;
    const TK: usize = AMX_TILE_BYTES; // 64 i8 elements per 64-byte tile row

    for m0 in (0..m).step_by(TM) {
        let m_end = (m0 + TM).min(m);
        for n0 in (0..n).step_by(TN) {
            let n_end = (n0 + TN).min(n);
            for k0 in (0..k).step_by(TK) {
                let k_end = (k0 + TK).min(k);
                for i in m0..m_end {
                    let a_row = &a[i * k + k0..i * k + k_end];
                    let c_row = &mut c[i * n..i * n + n_end];
                    for (kk, &a_val) in a_row.iter().enumerate() {
                        let a_i32 = i32::from(a_val);
                        let b_row = &b[(k0 + kk) * n + n0..(k0 + kk) * n + n_end];
                        for (c_cell, &b_val) in c_row[n0..n_end].iter_mut().zip(b_row.iter()) {
                            *c_cell += a_i32 * i32::from(b_val);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capabilities_probe_is_consistent() {
        let caps = amx_capabilities();
        assert_eq!(
            caps.supports_bf16(),
            caps.tile && caps.bf16 && caps.os_xsave_enabled
        );
        assert_eq!(
            caps.supports_int8(),
            caps.tile && caps.int8 && caps.os_xsave_enabled
        );
    }

    #[test]
    fn supports_requires_all_components() {
        for tile in [false, true] {
            for bf16 in [false, true] {
                for int8 in [false, true] {
                    for os in [false, true] {
                        let caps = AmxCapabilities {
                            tile,
                            bf16,
                            int8,
                            os_xsave_enabled: os,
                        };
                        assert_eq!(caps.supports_bf16(), tile && bf16 && os);
                        assert_eq!(caps.supports_int8(), tile && int8 && os);
                    }
                }
            }
        }
    }

    #[test]
    fn bf16_conversion_uses_high_half() {
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(f32_to_bf16(2.5)), 2.5);
        assert_eq!(f32_to_bf16(0.0), 0);
    }

    #[test]
    fn bf16_tiled_gemm_matches_naive_across_tile_boundaries() {
        let (m, n, k) = (19, 17, 35);
        let a: Vec<u16> = (0..m * k)
            .map(|i| f32_to_bf16(((i % 11) as f32 - 5.0) * 0.25))
            .collect();
        let b: Vec<u16> = (0..k * n)
            .map(|i| f32_to_bf16(((i % 7) as f32 - 3.0) * 0.5))
            .collect();
        let mut got = vec![0.0f32; m * n];
        gemm_bf16_tiled(m, n, k, &a, &b, &mut got).unwrap();

        for i in 0..m {
            for j in 0..n {
                let mut expected = 0.0f32;
                for kk in 0..k {
                    expected += bf16_to_f32(a[i * k + kk]) * bf16_to_f32(b[kk * n + j]);
                }
                assert!(
                    (got[i * n + j] - expected).abs() < 1e-4,
                    "bf16 mismatch at ({i},{j}): got={} expected={expected}",
                    got[i * n + j]
                );
            }
        }
    }

    #[test]
    fn int8_tiled_gemm_matches_exact_i32_across_tile_boundaries() {
        let (m, n, k) = (18, 20, 67);
        let a: Vec<i8> = (0..m * k).map(|i| ((i % 15) as i8) - 7).collect();
        let b: Vec<i8> = (0..k * n).map(|i| ((i % 13) as i8) - 6).collect();
        let mut got = vec![0i32; m * n];
        gemm_int8_tiled(m, n, k, &a, &b, &mut got).unwrap();

        for i in 0..m {
            for j in 0..n {
                let mut expected = 0i32;
                for kk in 0..k {
                    expected += i32::from(a[i * k + kk]) * i32::from(b[kk * n + j]);
                }
                assert_eq!(got[i * n + j], expected, "i8 mismatch at ({i},{j})");
            }
        }
    }

    #[test]
    fn tiled_gemm_rejects_mismatched_dimensions() {
        let mut c_f32 = vec![0.0f32; 4];
        assert!(gemm_bf16_tiled(2, 2, 3, &[0; 5], &[0; 6], &mut c_f32).is_err());
        assert!(gemm_bf16_tiled(2, 2, 3, &[0; 6], &[0; 5], &mut c_f32).is_err());
        assert!(gemm_bf16_tiled(2, 2, 3, &[0; 6], &[0; 6], &mut [0.0; 3]).is_err());

        let mut c_i32 = vec![0i32; 4];
        assert!(gemm_int8_tiled(2, 2, 3, &[0; 5], &[0; 6], &mut c_i32).is_err());
        assert!(gemm_int8_tiled(2, 2, 3, &[0; 6], &[0; 5], &mut c_i32).is_err());
        assert!(gemm_int8_tiled(2, 2, 3, &[0; 6], &[0; 6], &mut [0; 3]).is_err());
    }
}
