//! `--trajectory-format` and `--preprocessor` end to end through the built binary: they change the
//! text classify scores and its cache fingerprint, manifests record the preprocessor SHA-256,
//! bundles hold the served text, and the preflight leakage check sees through both.
#![cfg(unix)]

use std::collections::HashMap;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use lemmata::datasource::trajectory::preprocessor_sha256;
use serde_json::{Value, json};

const MODULES: [&str; 20] = [
    "parser",
    "billing",
    "auth",
    "cache",
    "router",
    "scheduler",
    "exporter",
    "importer",
    "renderer",
    "tokenizer",
    "indexer",
    "mailer",
    "uploader",
    "resizer",
    "validator",
    "migrator",
    "notifier",
    "profiler",
    "sanitizer",
    "throttler",
];

/// An OpenAI-style agent run; odd ones fail with a non-zero exit code.
fn trajectory(i: usize) -> Value {
    let m = MODULES[i / 2];
    let failed = i % 2 == 1;
    let output = if failed {
        format!("FAILED tests/test_{m}.py::test_{m}_roundtrip - AssertionError: {m} returned None")
    } else {
        format!("collected 3 items\ntests/test_{m}.py ...  [100%]\n3 passed in 0.4s")
    };
    let last = if failed {
        format!("The {m} fix did not work, giving up.")
    } else {
        format!("All {m} tests pass now.")
    };
    json!({
        "id": format!("run-{i:02}"),
        "state": {
            "task": format!("Make the {m} tests pass"),
            "messages": [
                {"role": "user", "content": format!("The {m} suite is red, please fix it.")},
                {"role": "assistant", "content": format!("Running the {m} tests first."),
                 "tool_calls": [{"id": "call_1", "type": "function", "function": {
                     "name": "bash", "arguments": format!("{{\"cmd\": \"pytest tests/test_{m}.py\"}}")}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": output, "exit_code": i32::from(failed)},
                {"role": "assistant", "content": last}
            ]
        },
        "ground_truth": {"outcome": if failed { "failure" } else { "success" }}
    })
}

fn lemmata(tmp: &Path, args: &[&str]) -> Result<String, String> {
    let out = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .env("LEMMATA_BACKEND", "mock")
        .env("LEMMATA_CACHE_DIR", tmp.join("cache"))
        .env_remove("LEMMATA_TRAJECTORY_FORMAT")
        .env_remove("LEMMATA_MAX_TOOL_CHARS")
        .env_remove("LEMMATA_PREPROCESSOR")
        .args(args)
        .output()
        .expect("failed to run lemmata");
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).into_owned())
    }
}

fn script(tmp: &Path, name: &str, body: &str) -> String {
    let path = tmp.join(name);
    std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path.to_str().unwrap().to_string()
}

fn read_json(path: PathBuf) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn rows(path: PathBuf) -> Vec<Value> {
    let text = std::fs::read_to_string(path).unwrap();
    text.lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

#[test]
fn trajectory_flags_reach_classify_cache_manifests_bundles_and_leakage_checks() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let tmp = std::env::temp_dir().join(format!(
        "lemmata_trajectory_e2e_{}_{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&tmp).unwrap();
    let path = |name: &str| tmp.join(name).to_str().unwrap().to_string();
    let (runs, schema) = (path("runs.jsonl"), path("schema.json"));
    let lines: String = (0..40).map(|i| format!("{}\n", trajectory(i))).collect();
    std::fs::write(&runs, lines).unwrap();
    let questions = json!({"outcome": {
        "type": "choice",
        "instructions": "Did the agent finish its task?",
        "criteria": {"success": "tests pass, task done", "failure": "error, failed, gave up"}
    }});
    std::fs::write(&schema, questions.to_string()).unwrap();
    let prep = script(
        &tmp,
        "prep.sh",
        r#"exec sed -e 's/"state":"/"state":"PREPROCESSED /' -e 's/"state":{/"state":{"note":"rewritten by prep.sh",/'"#,
    );
    let ok = |args: &[&str]| lemmata(&tmp, args).unwrap_or_else(|e| panic!("{args:?}: {e}"));

    // 1. Each setting scores other text and keeps its own cache file.
    let classify = |flags: &[&str]| -> Vec<u64> {
        let mut args = vec![
            "classify", "--file", &runs, "--schema", &schema, "--format", "json", "--cache",
        ];
        args.extend_from_slice(flags);
        let out: Value = serde_json::from_str(&ok(&args)).unwrap();
        let out = out.as_array().unwrap();
        assert_eq!(out.len(), 40);
        out.iter()
            .map(|r| r[1]["input_tokens"].as_u64().unwrap())
            .collect()
    };
    let raw = classify(&[]);
    let turns = classify(&["--trajectory-format", "turns"]);
    let prepped = classify(&["--preprocessor", &prep]);
    let both = classify(&["--trajectory-format", "turns", "--preprocessor", &prep]);
    assert_ne!(raw, turns);
    assert_ne!(raw, prepped);
    assert_ne!(turns, both);
    assert_eq!(classify(&["--trajectory-format", "turns"]), turns);
    let cache_files = std::fs::read_dir(tmp.join("cache"))
        .unwrap()
        .filter(|e| e.as_ref().unwrap().path().extension() == Some("json".as_ref()))
        .count();
    assert_eq!(cache_files, 4, "one cache fingerprint per setting");

    // 2. `dataset split` writes the served text and records what produced it.
    let split = |dir: &str, flags: &[&str]| {
        let out = path(dir);
        let mut args = vec![
            "dataset",
            "split",
            "--file",
            &runs,
            "--schema",
            &schema,
            "--out-dir",
            &out,
        ];
        args.extend_from_slice(flags);
        ok(&args);
    };
    let served_flags = ["--trajectory-format", "turns", "--preprocessor", &prep];
    split("served", &served_flags);
    let record = json!({
        "command": prep,
        "sha256": preprocessor_sha256(&prep),
        "trajectory_format": "turns",
        "max_tool_chars": 2000
    });
    assert_eq!(
        read_json(tmp.join("served/dataset_manifest.json"))["preprocessor"],
        record
    );
    let served: HashMap<String, Value> = ["train", "val", "cal", "test"]
        .iter()
        .flat_map(|s| rows(tmp.join(format!("served/{s}.jsonl"))))
        .map(|r| (r["id"].as_str().unwrap().to_string(), r["state"].clone()))
        .collect();
    assert_eq!(served.len(), 40);
    let failed = served["run-01"].as_str().unwrap();
    assert!(
        failed.starts_with("PREPROCESSED task: Make the parser tests pass\n\n[T01 USER] "),
        "{failed}"
    );
    assert!(
        failed.contains("\n\n[T03 TOOL:bash ERR] FAILED"),
        "{failed}"
    );

    // 3. `finetune prepare` on raw splits bundles that same served text, never test.jsonl.
    split("raw", &[]);
    let prepare = |out: &str, test: &str, flags: &[&str]| {
        let (train, val, out) = (path("raw/train.jsonl"), path("raw/val.jsonl"), path(out));
        let mut args = vec![
            "finetune",
            "prepare",
            "--train",
            &train,
            "--val",
            &val,
            "--forbid-test",
            test,
            "-s",
            &schema,
            "--out",
            &out,
        ];
        args.extend_from_slice(flags);
        lemmata(&tmp, &args)
    };
    let raw_test = path("raw/test.jsonl");
    prepare("run", &raw_test, &served_flags).unwrap_or_else(|e| panic!("{e}"));
    let bundle = tmp.join("run/bundle");
    assert_eq!(
        read_json(bundle.join("bundle_manifest.json"))["preprocessor"],
        record
    );
    assert!(!bundle.join("data/test.jsonl").exists());
    let train = rows(bundle.join("data/train.jsonl"));
    assert!(!train.is_empty());
    for row in &train {
        assert_eq!(row["state"], served[row["id"].as_str().unwrap()]);
    }
    // Splits written with a preprocessor already hold its output: never apply it twice.
    let (served_dir, out) = (path("served"), path("twice"));
    let e = lemmata(
        &tmp,
        &[
            "finetune",
            "prepare",
            "--split-dir",
            &served_dir,
            "-s",
            &schema,
            "--out",
            &out,
            "--preprocessor",
            &prep,
        ],
    )
    .expect_err("finetune prepare must not preprocess a preprocessed split again");
    assert!(e.contains("already hold its output"), "{e}");

    // 4. A preprocessor that maps test rows onto training text leaks them...
    let collapse = script(
        &tmp,
        "collapse.sh",
        r#"exec sed -E 's/"state":"([^"\\]|\\.)*"/"state":"same text"/'"#,
    );
    let e = prepare(
        "collapsed",
        &raw_test,
        &["--trajectory-format", "turns", "--preprocessor", &collapse],
    )
    .expect_err("finetune prepare must refuse a leaking test split");
    assert!(e.contains("Preflight leakage check FAILED"), "{e}");
    // ...and one that makes every text unique cannot hide a test row copied from training.
    let mut copied = rows(tmp.join("raw/train.jsonl")).remove(0);
    copied["id"] = json!("copied");
    let leaky_test = path("leaky_test.jsonl");
    let leaky = format!("{}{copied}\n", std::fs::read_to_string(&raw_test).unwrap());
    std::fs::write(&leaky_test, leaky).unwrap();
    let numbered = script(
        &tmp,
        "numbered.sh",
        r#"exec awk '{ sub(/"state":"/, "\"state\":\"" NR " "); print }'"#,
    );
    let e = prepare(
        "numbered",
        &leaky_test,
        &["--trajectory-format", "turns", "--preprocessor", &numbered],
    )
    .expect_err("finetune prepare must refuse a leaking test split");
    assert!(
        e.contains("Preflight leakage check FAILED") && e.contains("copied"),
        "{e}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}
