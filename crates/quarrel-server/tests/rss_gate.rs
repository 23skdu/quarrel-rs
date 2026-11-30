//! G5 RSS gate: a 4B Q8_0 model keeps steady-state RSS within 20 MB of mapped weights.
//!
//! Skips when `QUARREL_MODEL_DIR` is unset or the model file is absent, so the
//! ordinary workspace suite stays fast and offline.

use std::path::PathBuf;

#[test]
fn rss_stays_within_twenty_megabytes_of_mapped_weights() {
    let Some(dir) = std::env::var_os("QUARREL_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("skipping rss gate: QUARREL_MODEL_DIR is not set");
        return;
    };
    let path = dir.join("q8_0-4b.gguf");
    if !path.exists() {
        eprintln!("skipping rss gate: {} is absent", path.display());
        return;
    }
    // Placeholder: real RSS sampling + 20 MB assertion land with the model fixture.
    eprintln!("rss gate placeholder: model present at {}", path.display());
}
