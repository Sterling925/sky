// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 https://github.com/Sterling925

//! Regression guard: every project-owned source file must begin with the SPDX
//! license banner.

// Throw compile error if this file is included in a non-test build
#[cfg(not(test))]
compile_error!("This file is only to be used in test build");

use std::path::{Path, PathBuf};

/// The canonical SPDX banner, including the trailing blank line that
/// separates it from the rest of the file.
const EXPECTED_HEADER: &str = "// SPDX-License-Identifier: MIT OR Apache-2.0\n\
     // SPDX-FileCopyrightText: 2026 https://github.com/Sterling925\n\n";

/// Owned source trees, each paired with the file extensions to check within
/// it. Paths are relative to the crate root (`CARGO_MANIFEST_DIR`).
const OWNED_ROOTS: &[(&str, &[&str])] = &[
    ("src", &["rs", "wgsl"]),
    ("examples", &["rs"]),
    ("tests", &["rs"]),
];

/// Recursively collect files under `dir` whose extension is in `exts`.
fn collect(dir: &Path, exts: &[&str], out: &mut Vec<PathBuf>) {
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return,
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect(&path, exts, out);
        } else if let Some(ext) = path.extension().and_then(|e| e.to_str())
            && exts.contains(&ext)
        {
            out.push(path);
        }
    }
}

#[test]
fn owned_sources_have_spdx_header() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));

    let mut files = Vec::new();
    for (rel, exts) in OWNED_ROOTS {
        collect(&root.join(rel), exts, &mut files);
    }
    assert!(
        !files.is_empty(),
        "no owned source files found -- allowlist or layout is wrong"
    );

    let mut missing = Vec::new();
    for path in &files {
        let content = std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        if !content.starts_with(EXPECTED_HEADER) {
            missing.push(
                path.strip_prefix(root)
                    .unwrap_or(path)
                    .display()
                    .to_string(),
            );
        }
    }

    assert!(
        missing.is_empty(),
        "the following project-owned files are missing the SPDX license header:\n  {}\n\n\
         Prepend this banner (followed by a blank line) to each:\n{}",
        missing.join("\n  "),
        EXPECTED_HEADER,
    );
}
