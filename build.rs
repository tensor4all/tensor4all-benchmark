//! Export the pinned `tensor4all-rs` revision from `Cargo.toml` so input cache
//! keys automatically invalidate whenever the upstream pin moves.

use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set by Cargo"),
    );
    let manifest_path = manifest_dir.join("Cargo.toml");
    println!("cargo:rerun-if-changed={}", manifest_path.display());

    let cargo_toml =
        std::fs::read_to_string(&manifest_path).expect("failed to read Cargo.toml for pin");
    let mut pinned_rev: Option<String> = None;

    for line in cargo_toml.lines() {
        if !line.contains("tensor4all/tensor4all-rs") {
            continue;
        }
        let Some(after_rev) = line.split("rev = \"").nth(1) else {
            panic!("tensor4all-rs dependency line is missing rev = \"...\": {line}");
        };
        let Some(rev) = after_rev.split('"').next() else {
            panic!("unterminated rev quote in Cargo.toml: {line}");
        };
        assert!(
            !rev.is_empty() && rev.bytes().all(|b| b.is_ascii_hexdigit()),
            "invalid tensor4all-rs revision {rev:?} in Cargo.toml"
        );
        match &pinned_rev {
            None => pinned_rev = Some(rev.to_string()),
            Some(existing) => assert_eq!(
                existing, rev,
                "mismatched tensor4all-rs pins in Cargo.toml: {existing} vs {rev}"
            ),
        }
    }

    let rev = pinned_rev.expect("no tensor4all/tensor4all-rs git pin found in Cargo.toml");
    println!("cargo:rustc-env=TENSOR4ALL_RS_REV={rev}");
}
