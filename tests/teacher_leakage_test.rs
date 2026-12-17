//! The teacher pipeline under `--trajectory-format` and `--preprocessor`. A split made with them
//! holds their output, so only the raw pool gets them, and teacher rows never repeat a held-out
//! item. `select` runs with the mock backend; `finetune prepare` needs no weights.
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const SCHEMA: &str = r#"{"dept": {"type": "choice", "instructions": "Which team should handle this ticket?", "criteria": {"billing": "invoices, payments, refunds", "technical": "bugs, crashes, outages"}}}"#;

/// Prefixes each item's text with "[P] ": running it twice shows.
const PREFIX_PY: &str = r#"import json, sys
for line in sys.stdin:
    item = json.loads(line)
    s = item["state"]
    item["state"] = "[P] " + (s if isinstance(s, str) else s["text"])
    print(json.dumps(item))
"#;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "lemmata_teacher_leakage_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("schema.json"), SCHEMA).unwrap();
    std::fs::write(dir.join("prefix.py"), PREFIX_PY).unwrap();
    dir
}

fn lemmata(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .current_dir(dir)
        .env("LEMMATA_BACKEND", "mock")
        .env("LEMMATA_CACHE_DIR", dir.join("cache"))
        .env_remove("LEMMATA_TRAJECTORY_FORMAT")
        .env_remove("LEMMATA_PREPROCESSOR")
        .args(args)
        .output()
        .unwrap()
}

fn ok(out: &Output) {
    assert!(
        out.status.success(),
        "lemmata failed\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn refused(out: &Output, needle: &str) {
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "accepted, expected {needle:?}");
    assert!(stderr.contains(needle), "{needle:?} not in: {stderr}");
}

fn write_jsonl(path: &Path, rows: &[Value]) {
    let text: String = rows.iter().map(|r| format!("{r}\n")).collect();
    std::fs::write(path, text).unwrap();
}

fn read_jsonl(path: &Path) -> Vec<Value> {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn has_python() -> bool {
    let ok = Command::new("python3")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    if !ok {
        eprintln!("skipping: needs python3");
    }
    ok
}

fn ticket(i: usize) -> (String, &'static str) {
    const BILLING: [&str; 5] = [
        "why was my invoice charged twice",
        "please refund the annual plan",
        "update the card on file",
        "the receipt shows the wrong tax",
        "cancel the renewal before it bills",
    ];
    const TECHNICAL: [&str; 5] = [
        "the app crashes on startup",
        "login returns an error page",
        "sync drops every upload",
        "search times out under load",
        "the export button does nothing",
    ];
    let (topics, dept) = match i % 2 {
        0 => (BILLING, "billing"),
        _ => (TECHNICAL, "technical"),
    };
    (
        format!("Customer {i} writes: {}", topics[(i / 2) % 5]),
        dept,
    )
}

/// Twenty labelled tickets, as agent trajectories or as plain text.
fn raw_rows(trajectory: bool) -> Vec<Value> {
    (0..20)
        .map(|i| {
            let (text, dept) = ticket(i);
            let state = match trajectory {
                true => json!({"messages": [{"role": "user", "content": text},
                                            {"role": "assistant", "content": format!("Routing ticket {i}.")}]}),
                false => json!({"text": text}),
            };
            json!({"id": format!("r{i}"), "state": state, "ground_truth": {"dept": dept}})
        })
        .collect()
}

/// Splits `raw.jsonl` into `out` with `flags`, and returns a pool holding the raw form of the
/// first test row (`p_test`) and two new rows.
fn split_and_pool(dir: &Path, flags: &[&str], out: &str, trajectory: bool) -> Vec<Value> {
    let raw = raw_rows(trajectory);
    write_jsonl(&dir.join("raw.jsonl"), &raw);
    let args = [
        flags,
        &[
            "dataset",
            "split",
            "-f",
            "raw.jsonl",
            "-s",
            "schema.json",
            "-o",
            out,
            "--dedup-sim",
            "0.99",
        ],
    ]
    .concat();
    ok(&lemmata(dir, &args));
    let test = read_jsonl(&dir.join(out).join("test.jsonl"));
    let t = raw.iter().find(|r| r["id"] == test[0]["id"]).unwrap();
    let mut pool = vec![json!({"id": "p_test", "state": t["state"]})];
    for (id, text) in [
        ("p_new1", "A new customer asks about a refund for order 77"),
        ("p_new2", "A new report says the sync service loses files"),
    ] {
        pool.push(match trajectory {
            true => json!({"id": id, "state": {"messages": [{"role": "user", "content": text}]}}),
            false => json!({"id": id, "state": {"text": text}}),
        });
    }
    pool
}

fn select(dir: &Path, flags: &[&str], split_dir: &str, output: &str) -> Output {
    let args = [
        flags,
        &[
            "teacher",
            "select",
            "--unlabeled",
            "pool.jsonl",
            "--split-dir",
            split_dir,
            "--schema",
            "schema.json",
            "-c",
            "english",
            "--output",
            output,
        ],
    ]
    .concat();
    lemmata(dir, &args)
}

fn summary(dir: &Path, queue: &str) -> Value {
    let path = dir.join(queue).with_extension("summary.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn select_needs_the_trajectory_format_its_split_was_written_with() {
    let dir = temp_dir("traj");
    let turns = ["--trajectory-format", "turns"];
    let pool = split_and_pool(&dir, &turns, "splits", true);
    write_jsonl(&dir.join("pool.jsonl"), &pool);
    // The split files hold rendered turns: a raw pool would never match them.
    refused(
        &select(&dir, &[], "splits", "q0.jsonl"),
        "--trajectory-format turns",
    );
    assert!(!dir.join("q0.jsonl").exists());
    ok(&select(&dir, &turns, "splits", "q1.jsonl"));
    assert_eq!(summary(&dir, "q1.jsonl")["excluded"]["in_test"], 1);
    let queued: Vec<Value> = read_jsonl(&dir.join("q1.jsonl"));
    assert!(queued.iter().all(|q| q["id"] != "p_test"), "{queued:?}");
}

#[test]
fn select_reads_a_preprocessed_split_as_written_and_rewrites_only_the_pool() {
    if !has_python() {
        return;
    }
    let dir = temp_dir("pre");
    let pre = ["--preprocessor", "python3 prefix.py"];
    let pool = split_and_pool(&dir, &pre, "splits", false);
    write_jsonl(&dir.join("pool.jsonl"), &pool);
    let test = read_jsonl(&dir.join("splits/test.jsonl"));
    assert!(
        test[0]["state"]
            .as_str()
            .unwrap()
            .starts_with("[P] Customer")
    );

    // Without the preprocessor the raw pool cannot be compared with the split.
    refused(&select(&dir, &[], "splits", "q0.jsonl"), "--preprocessor");
    // With it, the pool is rewritten once and the split files are read as written.
    ok(&select(&dir, &pre, "splits", "q1.jsonl"));
    assert_eq!(summary(&dir, "q1.jsonl")["excluded"]["in_test"], 1);
    let queued = read_jsonl(&dir.join("q1.jsonl"));
    assert_eq!(queued.len(), 2, "{queued:?}");
    for q in &queued {
        let state = q["state"].as_str().unwrap();
        assert!(
            state.starts_with("[P] A new") && !state.starts_with("[P] [P]"),
            "{state}"
        );
    }

    // A split made without it holds raw text, which a preprocessed pool never matches.
    let _ = split_and_pool(&dir, &[], "raw_splits", false);
    refused(
        &select(&dir, &pre, "raw_splits", "q2.jsonl"),
        "dataset split",
    );
}

#[test]
fn prepare_refuses_teacher_rows_that_repeat_val_or_cal_items() {
    let dir = temp_dir("prepare_teacher");
    let _ = split_and_pool(&dir, &[], "splits", false);
    let mut train = read_jsonl(&dir.join("splits/train.jsonl"));
    let val = read_jsonl(&dir.join("splits/val.jsonl"));
    let mut copy = json!({"id": "teacher_copy", "state": val[0]["state"],
                          "ground_truth": val[0]["ground_truth"]});
    copy["metadata"] = json!({"label_source": "teacher:cmd:0123456789ab", "teacher_round": 1});
    train.push(copy);
    write_jsonl(&dir.join("train_plus.jsonl"), &train);
    let out = lemmata(
        &dir,
        &[
            "finetune",
            "prepare",
            "--split-dir",
            "splits",
            "--train",
            "train_plus.jsonl",
            "--schema",
            "schema.json",
            "-c",
            "english",
            "--out",
            "run",
        ],
    );
    refused(&out, "teacher_copy");
    assert!(!dir.join("run/bundle/bundle_manifest.json").exists());
}
