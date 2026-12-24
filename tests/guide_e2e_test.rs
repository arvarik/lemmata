//! `lemmata guide` as a user runs it: write the sample files, then run the printed commands.

use std::path::Path;
use std::process::{Command, Output};

/// Runs one shell line in `dir`, with `lemmata` on the PATH and the mock backend.
fn shell(dir: &Path, line: &str) -> Output {
    let bin = Path::new(env!("CARGO_BIN_EXE_lemmata")).parent().unwrap();
    let path = std::env::var("PATH").unwrap_or_default();
    Command::new("sh")
        .args(["-c", line])
        .current_dir(dir)
        .env("PATH", format!("{}:{path}", bin.display()))
        .env("LEMMATA_BACKEND", "mock")
        .env("LEMMATA_MODELS_DIR", dir.join("models"))
        .env("LEMMATA_ATTEST_KEY", "guide-test-key")
        .output()
        .unwrap()
}

fn stdout(dir: &Path, line: &str) -> String {
    let out = shell(dir, line);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "`{line}` failed: {err}");
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn every_recipe_command_runs_on_the_sample_files() {
    let dir = std::env::temp_dir().join(format!("lemmata_guide_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    // `schema optimize` counts with the tokenizer of its model. In this one, each word is a token.
    std::fs::create_dir_all(dir.join("models/laya")).unwrap();
    let tokenizer = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
        "decoder": null, "model": {"type": "WordLevel", "vocab": {"?": 0}, "unk_token": "?"},
    });
    std::fs::write(
        dir.join("models/laya/tokenizer.json"),
        tokenizer.to_string(),
    )
    .unwrap();

    stdout(&dir, "lemmata guide --samples .");
    let printed = stdout(&dir, "lemmata guide");
    let recipes: serde_json::Value =
        serde_json::from_str(&stdout(&dir, "lemmata guide --json")).unwrap();

    let mut slugs = Vec::new();
    let mut failures = Vec::new();
    for recipe in recipes.as_array().unwrap() {
        slugs.push(recipe["slug"].as_str().unwrap());
        for step in recipe["steps"].as_array().unwrap() {
            let command = step[1].as_str().unwrap();
            // A command that shares its line with other text cannot be copied.
            if !printed.lines().any(|line| line.trim() == command) {
                failures.push(format!("not printed on its own line: {command}"));
            }
            let out = shell(&dir, command);
            if !out.status.success() {
                let err = String::from_utf8_lossy(&out.stderr);
                failures.push(format!("exit {:?}: {command}\n{err}", out.status.code()));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    // `lemmata guide --help` names these topics. Each one selects its own recipe.
    let topics = [
        "quickstart",
        "arena",
        "calibration",
        "scaling",
        "production",
    ];
    assert_eq!(slugs, topics);
    for topic in topics {
        let one = stdout(&dir, &format!("lemmata guide {topic}"));
        assert_eq!(one.matches("[topic: ").count(), 1, "{topic}");
        assert!(one.contains(&format!("[topic: {topic}]")));
    }

    // A second `--samples` keeps a file that the user changed, and restores a missing one.
    let (edited, missing) = ("data/customer_support.jsonl", "schema/questions.json");
    std::fs::write(dir.join(edited), "mine").unwrap();
    std::fs::remove_file(dir.join(missing)).unwrap();
    stdout(&dir, "lemmata guide --samples .");
    assert_eq!(std::fs::read_to_string(dir.join(edited)).unwrap(), "mine");
    assert!(dir.join(missing).exists());
    std::fs::remove_dir_all(&dir).unwrap();
}
