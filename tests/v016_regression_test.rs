//! One regression test per bug fixed in v0.1.6. Each fails on v0.1.5.

use std::path::PathBuf;
use std::process::{Command, Output};

#[path = "v016/cli.rs"]
mod cli;
#[path = "v016/climb.rs"]
mod climb;
#[path = "v016/data.rs"]
mod data;
#[path = "v016/model.rs"]
mod model;
#[path = "v016/stats.rs"]
mod stats;
#[path = "v016/teacher.rs"]
mod teacher;
#[path = "v016/train.rs"]
mod train;

/// A new, empty directory for one test.
#[allow(dead_code)]
fn tmp(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("lemmata_v016_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Runs the built binary from the repository root.
#[allow(dead_code)]
fn lemmata(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .args(args)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .unwrap()
}
