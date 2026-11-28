#![no_main]

use libfuzzer_sys::fuzz_target;
use quarrel_oracle::{OracleFixture, Tolerance, compare_f64};

// Recorded Go-oracle fixtures arrive as external JSON files. Parsing and
// tolerance checks must stay within typed OracleError paths without panicking.
fuzz_target!(|data: &[u8]| {
    if let Ok(text) = std::str::from_utf8(data)
        && let Ok(fixture) = OracleFixture::from_json(text)
    {
        for idx in 0..fixture.logits.len().min(4) {
            let expected = &fixture.logits[idx].logits;
            let _ = fixture.check_logits(idx, expected);
            let shifted: Vec<f64> = expected.iter().map(|v| v + 1.0).collect();
            let _ = fixture.check_logits(idx, &shifted);
            let _ = compare_f64(expected, &shifted, Tolerance::FP32_LOGITS);
        }
        for idx in 0..fixture.tokens.len().min(4) {
            let expected = &fixture.tokens[idx].tokens;
            let _ = fixture.check_tokens(idx, expected);
        }
    }
});
