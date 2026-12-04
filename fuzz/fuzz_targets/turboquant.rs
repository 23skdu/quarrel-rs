#![no_main]

use libfuzzer_sys::fuzz_target;

use quarrel_simd::turboquant::{
    TurboQuantType, dequantize_turbo_quant, polar_quant, polar_quant_variant, qjl_transform,
};

// TurboQuant codec inputs are untrusted: dimensions and matrix lengths are derived
// from arbitrary bytes and must never panic or allocate unbounded buffers.
fuzz_target!(|data: &[u8]| {
    if data.len() < 4 {
        return;
    }
    let n = (data[0] as usize).rem_euclid(64) + 1;
    let bits = (data[1] as usize).rem_euclid(8) + 1;
    let tq_type = match data[1] % 3 {
        0 => TurboQuantType::Two,
        1 => TurboQuantType::Four,
        _ => TurboQuantType::Eight,
    };
    let input: Vec<f32> = data[2..]
        .chunks(4)
        .take(n)
        .map(|c| {
            let mut b = [0u8; 4];
            for (i, x) in c.iter().enumerate() {
                b[i] = *x;
            }
            f32::from_le_bytes(b)
        })
        .collect();
    if input.len() < n {
        return;
    }
    // Rotation matrix may be short/empty; codec must handle both.
    let rot_len = (data.len() / 4).min(n * n);
    let rotation: Vec<f32> = data[..(rot_len * 4).min(data.len())]
        .chunks(4)
        .map(|c| {
            let mut b = [0u8; 4];
            for (i, x) in c.iter().enumerate() {
                b[i] = *x;
            }
            f32::from_le_bytes(b)
        })
        .collect();

    if let Ok((q, scale, residual)) = polar_quant(&input[..n], &rotation, n, bits) {
        let _ = dequantize_turbo_quant(&q, scale, &rotation, n);
        // QJL on the residual with a possibly short sign matrix: must not panic.
        let rows = (n / 4).max(1);
        let cols = n;
        let sign_len = rows * cols;
        let sign: Vec<f32> = (0..sign_len)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let _ = qjl_transform(&residual, &sign, rows, cols);
    }
    if let Ok((q, scale, _res)) = polar_quant_variant(&input[..n], &rotation, n, tq_type) {
        let _ = dequantize_turbo_quant(&q, scale, &rotation, n);
    }
});
