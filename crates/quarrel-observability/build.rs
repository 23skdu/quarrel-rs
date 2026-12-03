//! Embed the git commit SHA into `quarrel_build_info{commit=...}` at build time.

use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=QUARREL_GIT_COMMIT");
    println!("cargo:rerun-if-changed=../../.git/HEAD");

    let commit = std::env::var("QUARREL_GIT_COMMIT")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .or_else(git_short_rev)
        .unwrap_or_else(|| "unknown".to_owned());

    println!("cargo:rustc-env=QUARREL_GIT_COMMIT={commit}");
}

fn git_short_rev() -> Option<String> {
    let output = Command::new("git")
        .args(["rev-parse", "--short=12", "HEAD"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let rev = String::from_utf8(output.stdout).ok()?.trim().to_owned();
    if rev.is_empty() { None } else { Some(rev) }
}
