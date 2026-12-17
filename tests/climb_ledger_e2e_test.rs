//! The run ledger's hooks and `lemmata climb`, run through the binary with the mock backend.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

fn repo(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

/// A fresh working directory for one test.
fn workdir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("lemmata_climb_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn lemmata(cwd: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .env("LEMMATA_BACKEND", "mock")
        .env_remove("LEMMATA_GPU_HOURLY_USD")
        .current_dir(cwd)
        .args(args)
        .output()
        .unwrap()
}

fn ok(out: &Output) -> String {
    let (stdout, stderr) = (
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    assert!(out.status.success(), "stdout:\n{stdout}\nstderr:\n{stderr}");
    format!("{stdout}{stderr}")
}

fn ledger(path: &Path) -> Vec<Value> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn close(v: &Value, expected: f64) -> bool {
    v.as_f64().is_some_and(|x| (x - expected).abs() < 1e-9)
}

#[test]
fn defer_fit_appends_one_record_and_never_a_test_split() {
    let dir = workdir("defer_hook");
    let data = repo("data/system1_golden_benchmark.jsonl");
    let schema = repo("schema/system1_benchmark_questions.json");
    let (data, schema) = (data.to_str().unwrap(), schema.to_str().unwrap());
    let fit = |data: &str, extra: &[&str]| {
        let mut args = vec![
            "defer",
            "fit",
            "--val-data",
            data,
            "--schema",
            schema,
            "--target-accuracy",
            "0.5",
            "--confidence",
            "0.5",
            "--gpu-hourly-usd",
            "1.0",
        ];
        args.extend(extra);
        lemmata(&dir, &args)
    };
    ok(&fit(data, &[]));
    let records = ledger(&dir.join("runs/ledger.jsonl"));
    assert_eq!(records.len(), 1, "{records:?}");
    let r = &records[0];
    assert_eq!(r["kind"], "defer");
    assert_eq!(r["split_eval"], "val");
    assert_eq!(
        r["split_sha256"],
        lemmata::engine::file_sha256_hex(Path::new(data)).unwrap()
    );
    assert_eq!(r["model_spec"], "english");
    // The mock model keeps 18 of 24 items at tau 0.7, 15 of them correct.
    let c = &r["cascade"];
    assert!(close(&c["target_accuracy"], 0.5), "{c}");
    assert!(close(&c["coverage_s1"], 0.75), "{c}");
    assert!(close(&c["deferral_rate"], 0.25), "{c}");
    assert!(
        close(&c["system2_cost_per_1k_usd"], 0.25 * 1000.0 * 0.005),
        "{c}"
    );
    let effective = 0.75 * (15.0 / 18.0) + 0.25 * 0.98;
    assert!(close(&r["metrics"]["accuracy"], effective), "{r}");
    let total = c["system1_cost_per_1k_usd"].as_f64().unwrap() + 1.25;
    assert!(close(&c["total_cost_per_1k_usd"], total), "{c}");
    assert!(
        close(&c["cost_per_1k_correct_usd"], total / effective),
        "{c}"
    );
    assert!(close(&r["config"]["rates"]["gpu_hourly_usd"], 1.0), "{r}");
    assert!(r["metrics"]["p95_ms"].is_number(), "{r}");

    // --no-ledger records nothing, and neither does a fit on a test split.
    ok(&fit(data, &["--no-ledger"]));
    let splits = dir.join("splits");
    std::fs::create_dir_all(&splits).unwrap();
    std::fs::copy(data, splits.join("test.jsonl")).unwrap();
    let out = ok(&fit(splits.join("test.jsonl").to_str().unwrap(), &[]));
    assert!(out.contains("climb finalize"), "{out}");
    assert_eq!(ledger(&dir.join("runs/ledger.jsonl")).len(), 1);
}
