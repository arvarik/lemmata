//! `lemmata probe refresh` and `lemmata teacher round`, run through the binary on the real
//! `english` weights with a mock teacher command. They skip without the weights or `python3`;
//! the Tier 2 test also needs `LEMMATA_TRAIN_SMOKE=1` (it runs `uv run train.py`).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use lemmata::model::Checkpoint;
use lemmata::model::native::native_available;
use serde_json::{Value, json};

fn workdir(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "lemmata_round_{tag}_{}_{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("models"),
        dir.join("models"),
    )
    .unwrap();
    dir
}

/// The weights and python3 the mock teacher needs.
fn ready() -> bool {
    let python = Command::new("python3")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    let ok = cfg!(unix) && python && native_available(Checkpoint::English);
    if !ok {
        eprintln!("skipping: needs python3 and the english weights in models/");
    }
    ok
}

/// A round that trains for real: on the CPU, unless LEMMATA_TEST_DEVICE is cuda.
fn tier_2_args() -> Vec<&'static str> {
    let cuda = std::env::var("LEMMATA_TEST_DEVICE").is_ok_and(|d| d == "cuda");
    let mut args = vec!["--tier", "2", "--smoke-test"];
    args.extend((!cuda).then_some("--cpu"));
    args
}

fn lemmata(dir: &Path, args: &[&str]) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_lemmata"));
    // On the CPU, unless LEMMATA_TEST_DEVICE names another device.
    match std::env::var("LEMMATA_TEST_DEVICE") {
        Ok(device) => command.env("LEMMATA_DEVICE", device),
        Err(_) => command
            .env("LEMMATA_DEVICE", "cpu")
            .env("CUDA_VISIBLE_DEVICES", ""),
    };
    // Programs in `<dir>/bin` win, as a stub `uv` does.
    let path = std::env::var("PATH").unwrap();
    command
        .current_dir(dir)
        .env("PATH", format!("{}:{path}", dir.join("bin").display()))
        .env("LEMMATA_CACHE_DIR", dir.join("cache"))
        .env("UV_OFFLINE", "1")
        .env_remove("LEMMATA_BACKEND")
        .env_remove("LEMMATA_GPU_HOURLY_USD")
        .env_remove("LEMMATA_TRAJECTORY_FORMAT")
        .env_remove("LEMMATA_PREPROCESSOR")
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
    stdout.into_owned()
}

fn read_jsonl(path: &Path) -> Vec<Value> {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn write_jsonl(path: &Path, rows: &[Value]) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let text: String = rows.iter().map(|r| format!("{r}\n")).collect();
    std::fs::write(path, text).unwrap();
}

const SCHEMA: &str = r#"{"topic": {"type": "choice", "instructions": "Which project does this message belong to?", "criteria": {"alpha": "Project Alpha", "beta": "Project Beta"}}}"#;

/// Message `i` about billing (project alpha) or a technical fault (beta). The label names mean
/// nothing to a zero-shot model, so only a probe learns them. No two messages are near-duplicates.
fn message(alpha: bool, i: usize) -> String {
    const BILLING: [&str; 12] = [
        "My invoice",
        "The receipt",
        "Our subscription",
        "The refund",
        "My credit card",
        "The annual plan",
        "Our billing account",
        "The late fee",
        "My bank statement",
        "The quarterly charge",
        "Our payment method",
        "The discount code",
    ];
    const BILLING_ISSUES: [&str; 6] = [
        "shows a double charge",
        "lists the wrong amount",
        "was declined twice at checkout",
        "never arrived by email",
        "renewed without any notice",
        "charged tax we do not owe",
    ];
    const TECHNICAL: [&str; 12] = [
        "The mobile app",
        "Our API gateway",
        "The dashboard",
        "The export job",
        "The login page",
        "Our database cluster",
        "The search index",
        "The sync service",
        "The upload widget",
        "The reporting module",
        "The webhook relay",
        "The admin console",
    ];
    const TECHNICAL_ISSUES: [&str; 6] = [
        "crashes on startup",
        "returns HTTP 500 errors",
        "times out under load",
        "freezes after the update",
        "drops every websocket connection",
        "throws a null pointer exception",
    ];
    let (subjects, issues) = if alpha {
        (BILLING, BILLING_ISSUES)
    } else {
        (TECHNICAL, TECHNICAL_ISSUES)
    };
    let (a, b) = (i % 12, i / 12);
    format!("{} {}", subjects[a], issues[(a + b) % 6])
}

/// Rows `from..to` of each topic, with ids ending in their label (the mock teacher reads it).
fn rows(prefix: &str, from: usize, to: usize, labelled: bool) -> Vec<Value> {
    let mut out = Vec::new();
    for i in from..to {
        for (alpha, label) in [(true, "alpha"), (false, "beta")] {
            let mut row =
                json!({"id": format!("{prefix}{i}_{label}"), "state": {"text": message(alpha, i)}});
            if labelled {
                row["ground_truth"] = json!({"topic": label});
            }
            out.push(row);
        }
    }
    out
}

/// One gold train row per topic, 8 val, 16 cal, and 2 test rows, and a pool of 24 unlabeled
/// rows plus the two test rows and a val row, which must never be queued.
fn fixture(tag: &str) -> PathBuf {
    let dir = workdir(tag);
    std::fs::write(dir.join("schema.json"), SCHEMA).unwrap();
    let s = dir.join("splits");
    write_jsonl(&s.join("train.jsonl"), &rows("g", 0, 1, true));
    write_jsonl(&s.join("val.jsonl"), &rows("v", 1, 5, true));
    write_jsonl(&s.join("cal.jsonl"), &rows("c", 5, 13, true));
    write_jsonl(&s.join("test.jsonl"), &rows("t", 13, 14, true));
    let mut pool = rows("p", 14, 26, false);
    pool.extend(rows("leak_t", 13, 14, false));
    pool.push(json!({"id": "leak_v1_alpha", "state": {"text": message(true, 1)}}));
    write_jsonl(&dir.join("pool.jsonl"), &pool);
    // Labels each item by its id, with confidence 0.3; once `poison` exists, the other label,
    // with confidence 1. Logs each call.
    std::fs::write(
        dir.join("teacher.py"),
        r#"import json, os, sys
poison = os.path.exists("poison")
with open("teacher_calls.txt", "a") as log:
    log.write("call\n")
for line in sys.stdin:
    q = json.loads(line)
    label = q["id"].rsplit("_", 1)[1]
    if poison:
        label = {"alpha": "beta", "beta": "alpha"}[label]
    conf = 1.0 if poison else 0.3
    print(json.dumps({"id": q["id"], "ground_truth": {"topic": label},
                      "teacher_confidence": {"topic": conf}, "cost_usd": 0.01}), flush=True)
"#,
    )
    .unwrap();
    dir
}

fn test_texts() -> Vec<String> {
    (13..14)
        .flat_map(|i| [message(true, i), message(false, i)])
        .collect()
}

#[test]
fn probe_refresh_writes_bundle_and_ledger_record() {
    if !ready() {
        return;
    }
    let dir = fixture("refresh");
    // The pool's first rows, labelled by a teacher.
    let mut teacher = rows("p", 14, 20, true);
    for row in &mut teacher {
        row["metadata"] = json!({"label_source": "teacher:cmd:0123456789ab", "teacher_round": 1,
                                 "teacher_confidence": {"topic": 0.9}});
    }
    write_jsonl(&dir.join("teacher.jsonl"), &teacher);
    ok(&lemmata(
        &dir,
        &[
            "probe",
            "refresh",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "-c",
            "english",
            "--teacher-data",
            "teacher.jsonl",
            "--target-accuracy",
            "0.5",
            "--out",
            "a",
        ],
    ));
    let mut names: Vec<String> = std::fs::read_dir(dir.join("a"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert!(names.contains(&"probe_bundle.json".to_string()));
    // The removed v0.1 alias exits 2 and points to `lemmata probe refresh`.
    let removed = lemmata(
        &dir,
        &[
            "teacher",
            "refresh",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "-c",
            "english",
            "--teacher-data",
            "teacher.jsonl",
            "--out",
            "b",
        ],
    );
    assert_eq!(removed.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&removed.stderr)
            .contains("removed in v0.3: use 'lemmata probe refresh'")
    );
    // Each refresh is one teacher_refresh record.
    let ledger = read_jsonl(&dir.join("runs/ledger.jsonl"));
    assert_eq!(ledger.len(), 1);
    for rec in &ledger {
        assert_eq!(rec["kind"], "teacher_refresh");
        assert_eq!(rec["model_spec"], "english");
        assert_eq!(rec["split_eval"], "val");
        let c = &rec["config"];
        assert_eq!(c["promoted"], true, "{rec}");
        assert_eq!(
            (&c["gold_rows"], &c["teacher_rows"]),
            (&json!(2), &json!(12))
        );
        assert!(c["candidate"]["accuracy"].is_number() && c["current"]["nll"].is_number());
        assert_eq!(rec["metrics"]["accuracy"], c["candidate"]["accuracy"]);
    }
}

#[test]
fn refresh_drops_teacher_rows_that_repeat_held_out_items() {
    if !ready() {
        return;
    }
    let dir = fixture("refresh_held_out");
    // Eight pool rows, and teacher copies of a val, a cal, and a test row (as after a re-split).
    let mut teacher = rows("p", 14, 18, true);
    for (prefix, i) in [("v", 1), ("c", 5), ("t", 13)] {
        let mut copy = rows(prefix, i, i + 1, true).remove(0);
        copy["id"] = json!(format!("copy_{}", copy["id"].as_str().unwrap()));
        teacher.push(copy);
    }
    for row in &mut teacher {
        row["metadata"] = json!({"label_source": "teacher:cmd:0123456789ab", "teacher_round": 1,
                                 "teacher_confidence": {"topic": 0.9}});
    }
    write_jsonl(&dir.join("teacher.jsonl"), &teacher);
    let out = lemmata(
        &dir,
        &[
            "probe",
            "refresh",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "-c",
            "english",
            "--teacher-data",
            "teacher.jsonl",
            "--out",
            "out",
        ],
    );
    ok(&out);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("3 teacher rows") && stderr.contains("copy_t13_alpha"),
        "{stderr}"
    );
    assert_eq!(
        read_json(&dir.join("out/refresh_report.json"))["teacher_rows"],
        8
    );
}

/// Prefixes each item's text with "[P] ": running it twice shows.
const PREFIX_PY: &str = r#"import json, sys
for line in sys.stdin:
    item = json.loads(line)
    s = item["state"]
    item["state"] = "[P] " + (s if isinstance(s, str) else s["text"])
    print(json.dumps(item))
"#;

#[test]
fn a_preprocessed_split_never_queues_a_held_out_or_queued_row_again() {
    if !ready() {
        return;
    }
    let dir = fixture("preprocessed");
    std::fs::write(dir.join("prefix.py"), PREFIX_PY).unwrap();
    // The split as `lemmata --preprocessor "python3 prefix.py" dataset split` writes it.
    let command = "python3 prefix.py";
    for name in ["train", "val", "cal", "test"] {
        let path = dir.join("splits").join(format!("{name}.jsonl"));
        let mut rows = read_jsonl(&path);
        for row in &mut rows {
            row["state"] = json!(format!("[P] {}", row["state"]["text"].as_str().unwrap()));
        }
        write_jsonl(&path, &rows);
    }
    let record = json!({"command": command,
                        "sha256": lemmata::datasource::trajectory::preprocessor_sha256(command),
                        "trajectory_format": null, "max_tool_chars": null});
    std::fs::write(
        dir.join("splits/dataset_manifest.json"),
        json!({"preprocessor": record}).to_string(),
    )
    .unwrap();
    ok(&round(&dir, "2", &["--preprocessor", command]));
    let queued = |k: usize| -> Vec<String> {
        read_jsonl(&dir.join(format!("flywheel/round_{k}/queue.jsonl")))
            .iter()
            .map(|r| r["id"].as_str().unwrap().to_string())
            .collect()
    };
    let (q1, q2) = (queued(1), queued(2));
    assert!(!q1.is_empty() && !q2.is_empty(), "{q1:?} {q2:?}");
    assert!(q2.iter().all(|id| !q1.contains(id)), "{q1:?} {q2:?}");
    assert!(
        q1.iter().chain(&q2).all(|id| !id.starts_with("leak")),
        "{q1:?} {q2:?}"
    );
    for row in read_jsonl(&dir.join("flywheel/round_2/teacher_rows.jsonl")) {
        let state = row["state"].as_str().unwrap();
        assert!(
            state.starts_with("[P] ") && !state.starts_with("[P] [P]"),
            "{state}"
        );
    }
}

fn round(dir: &Path, rounds: &str, extra: &[&str]) -> Output {
    let mut args = vec![
        "teacher",
        "round",
        "--unlabeled",
        "pool.jsonl",
        "--split-dir",
        "splits",
        "--schema",
        "schema.json",
        "-c",
        "english",
        "--teacher-cmd",
        "python3 teacher.py",
        "--rounds",
        rounds,
        "--max-queries-per-round",
        "10",
        "--audit-val-sample",
        "4",
        "--min-teacher-val-acc",
        "0.75",
        "--target-accuracy",
        "0.5",
        "--out",
        "flywheel",
    ];
    args.extend(extra);
    lemmata(dir, &args)
}

fn kinds(dir: &Path) -> Vec<String> {
    read_jsonl(&dir.join("runs/ledger.jsonl"))
        .iter()
        .map(|r| r["kind"].as_str().unwrap().to_string())
        .collect()
}

#[test]
fn a_mock_teacher_flywheel_promotes_resumes_and_rejects_a_poisoned_round() {
    if !ready() {
        return;
    }
    let dir = fixture("flywheel");
    let fly = dir.join("flywheel");

    // Round 1: the honest teacher's rows teach the probe what alpha and beta mean.
    let out = ok(&round(&dir, "1", &[]));
    let r1 = read_json(&fly.join("round_1/round.json"));
    assert_eq!(r1["complete"], true, "{r1}");
    assert_eq!(
        (&r1["gold_rows"], &r1["teacher_rows"]),
        (&json!(2), &json!(10))
    );
    assert_eq!(r1["tier1"]["promoted"], true, "{r1}");
    let r0 = read_json(&fly.join("round_0/round.json"));
    assert!(
        r1["val"]["accuracy"].as_f64().unwrap() > r0["val"]["accuracy"].as_f64().unwrap(),
        "{r0}\n{r1}"
    );
    let summary = read_json(&fly.join("round_1/labeled.summary.json"));
    assert_eq!(summary["audit"]["sample"], 4, "{summary}");
    assert!(
        out.contains("R0") && out.contains("R1") && out.contains("2 + 10"),
        "{out}"
    );
    assert_eq!(
        kinds(&dir),
        ["teacher_label", "teacher_refresh", "teacher_round"]
    );

    // Round 2 resumes after round 1, which is not redone, and its teacher is poisoned.
    std::fs::write(dir.join("poison"), "").unwrap();
    let probe_1 = std::fs::read(fly.join("round_1/tier1/probe_bundle.json")).unwrap();
    let out = ok(&round(&dir, "2", &[]));
    let r2 = read_json(&fly.join("round_2/round.json"));
    assert_eq!(r2["complete"], true, "{r2}");
    assert_eq!(
        (&r2["gold_rows"], &r2["teacher_rows"]),
        (&json!(2), &json!(20))
    );
    let merged = |k: u32| read_jsonl(&fly.join(format!("round_{k}/train_merged.jsonl"))).len();
    assert_eq!((merged(1), merged(2)), (12, 22));
    // The gate keeps the round-1 probe.
    assert_eq!(r2["tier1"]["promoted"], false, "{r2}");
    assert_eq!(
        std::fs::read(fly.join("round_2/tier1/probe_bundle.json")).unwrap(),
        probe_1
    );
    assert_eq!(r2["val"]["accuracy"], r1["val"]["accuracy"], "{r2}");
    // Round 2 queued none of round 1's items, and its audit is round 1's, from the cache.
    let queued = |k: u32| -> Vec<String> {
        read_jsonl(&fly.join(format!("round_{k}/queue.jsonl")))
            .iter()
            .map(|r| r["id"].as_str().unwrap().to_string())
            .collect()
    };
    assert_eq!((queued(1).len(), queued(2).len()), (10, 10));
    assert!(queued(2).iter().all(|id| !queued(1).contains(id)));
    let audit = &read_json(&fly.join("round_2/labeled.summary.json"))["audit"];
    assert_eq!(
        (&audit["cached"], &audit["sample"]),
        (&json!(true), &json!(4))
    );
    for row in [
        "R0",
        "R1",
        "R2",
        "2 + 0",
        "2 + 10",
        "2 + 20",
        "Gold + Teach",
    ] {
        assert!(out.contains(row), "{row}: {out}");
    }
    assert_eq!(
        kinds(&dir),
        [
            "teacher_label",
            "teacher_refresh",
            "teacher_round",
            "teacher_label",
            "teacher_refresh",
            "teacher_round"
        ]
    );
    let rounds: Vec<Value> = read_jsonl(&dir.join("runs/ledger.jsonl"))
        .into_iter()
        .filter(|r| r["kind"] == "teacher_round")
        .collect();
    assert_eq!(
        (&rounds[0]["config"]["round"], &rounds[1]["config"]["round"]),
        (&json!(1), &json!(2))
    );
    assert_eq!(rounds[1]["parent_run_id"], rounds[0]["run_id"]);
    // Round 1 paid for the 4-row audit and 10 labels, round 2 for 10 labels, at $0.01 each.
    for (r, cost) in rounds.iter().zip([0.14, 0.10]) {
        assert!(r["metrics"]["accuracy"].is_number(), "{r}");
        assert!(r["cascade"]["cost_per_1k_correct_usd"].is_number(), "{r}");
        assert!(
            (r["config"]["teacher_cost_usd"].as_f64().unwrap() - cost).abs() < 1e-9,
            "{r}"
        );
    }

    // Held-out rows never enter a round.
    for k in [1, 2] {
        for file in ["queue.jsonl", "labeled.jsonl", "train_merged.jsonl"] {
            let text = std::fs::read_to_string(fly.join(format!("round_{k}/{file}"))).unwrap();
            for held_out in test_texts().iter().chain([&message(true, 1)]) {
                assert!(!text.contains(held_out.as_str()), "{k}/{file}: {held_out}");
            }
        }
    }

    // A rerun skips both rounds: no teacher call, no new record, the same table.
    let calls = std::fs::read_to_string(dir.join("teacher_calls.txt")).unwrap();
    let again = ok(&round(&dir, "2", &[]));
    assert_eq!(
        std::fs::read_to_string(dir.join("teacher_calls.txt")).unwrap(),
        calls
    );
    assert_eq!(kinds(&dir).len(), 6);
    let table = |s: &str| -> Vec<String> {
        s.lines()
            .filter(|l| l.starts_with(['|', '+']))
            .map(str::to_string)
            .collect()
    };
    assert_eq!(table(&again), table(&out));

    // Neither round ran Tier 2, so --tier 2 goes on with round 1's rows: it trains (this `uv` is a
    // training that fails), and asks the teacher nothing.
    let uv = dir.join("bin/uv");
    std::fs::create_dir_all(uv.parent().unwrap()).unwrap();
    let log = dir.join("uv_calls.txt");
    std::fs::write(
        &uv,
        format!("#!/bin/sh\necho \"$@\" >> '{}'\nexit 1\n", log.display()),
    )
    .unwrap();
    #[cfg(unix)]
    std::fs::set_permissions(&uv, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    let tier2 = round(&dir, "2", &["--tier", "2", "--smoke-test", "--cpu"]);
    let (stdout, stderr) = (
        String::from_utf8_lossy(&tier2.stdout),
        String::from_utf8_lossy(&tier2.stderr),
    );
    assert!(!tier2.status.success(), "{stdout}");
    let trained = std::fs::read_to_string(&log).unwrap_or_default();
    assert!(
        trained.contains("train.py"),
        "{trained}\n{stdout}\n{stderr}"
    );
    assert!(fly.join("round_1/tier2").exists() && !fly.join("round_2/tier2").exists());
    assert_eq!(
        std::fs::read_to_string(dir.join("teacher_calls.txt")).unwrap(),
        calls
    );
    // The failure leaves both rounds as they were: --tier 1 still skips them.
    ok(&round(&dir, "2", &[]));
    assert_eq!(kinds(&dir).len(), 6);
}

#[test]
fn a_budget_too_small_for_an_answer_ends_the_flywheel_before_any_training() {
    if !ready() {
        return;
    }
    let dir = fixture("small_budget");
    let args = "teacher round --unlabeled pool.jsonl --split-dir splits --schema schema.json \
                -c english --teacher mock:first,cost=0.1 --max-teacher-usd 0.05 \
                --max-queries-per-round 4 --out flywheel";
    let raw = lemmata(&dir, &args.split_whitespace().collect::<Vec<_>>());
    let _ = ok(&raw);
    let stderr = String::from_utf8_lossy(&raw.stderr);
    assert!(
        stderr.contains("Teacher budget spent") || stderr.contains("budget is spent"),
        "expected budget-spent notice on stderr:\n{stderr}"
    );
    let round_1 = dir.join("flywheel/round_1");
    let summary = read_json(&round_1.join("labeled.summary.json"));
    assert_eq!(summary["cost_usd"], 0.0, "{summary}");
    assert_eq!(summary["rejected_by_reason"], json!({"over_budget": 4}));
    assert!(!round_1.join("tier1").exists());
}

#[test]
fn tier_2_distills_the_teacher_rows_and_never_trains_on_test() {
    if std::env::var_os("LEMMATA_TRAIN_SMOKE").is_none() || !ready() {
        eprintln!("skipping: set LEMMATA_TRAIN_SMOKE=1 with the english weights installed");
        return;
    }
    let dir = fixture("tier2");
    let fly = dir.join("flywheel");
    // Tier 1 alone completes the round. --tier 2 then trains on its rows, without the teacher, and
    // a second --tier 2 has nothing left to do.
    ok(&round(&dir, "1", &[]));
    let calls = std::fs::read_to_string(dir.join("teacher_calls.txt")).unwrap();
    for _ in 0..2 {
        ok(&round(&dir, "1", &tier_2_args()));
        assert_eq!(
            std::fs::read_to_string(dir.join("teacher_calls.txt")).unwrap(),
            calls
        );
        assert_eq!(
            kinds(&dir),
            [
                "teacher_label",
                "teacher_refresh",
                "teacher_round",
                "teacher_round"
            ]
        );
    }
    let r1 = read_json(&fly.join("round_1/round.json"));
    assert_eq!(r1["complete"], true, "{r1}");
    assert!(r1["tier1"]["promoted"].is_boolean(), "{r1}");
    assert!(r1["tier2"]["promoted"].is_boolean(), "{r1}");
    assert!(
        r1["training"]["estimated_train_cost_usd"].as_f64().unwrap() > 0.0,
        "{r1}"
    );
    let artifacts = fly.join("round_1/tier2/artifacts");
    let manifest = read_json(&artifacts.join("training_manifest.json"));
    assert_eq!(manifest["distillation"]["teacher_rows"], 10, "{manifest}");
    assert_eq!(manifest["distillation"]["gold_rows"], 2, "{manifest}");

    // The teacher rows' states are in the trained-inputs filter, and no test row is.
    let filter = lemmata::engine::TrainedInputsFilter::load_from_file(
        &artifacts.join("trained_inputs.sha256.bin"),
    )
    .unwrap();
    let item = |r: &Value| {
        lemmata::datasource::DataItem::new(r["id"].as_str().unwrap(), r["state"].clone(), "x")
    };
    let teacher: Vec<_> = read_jsonl(&fly.join("round_1/labeled.jsonl"))
        .iter()
        .map(item)
        .collect();
    assert_eq!(teacher.len(), 10);
    assert_eq!(filter.check_overlap(&teacher).exact_overlap_ids.len(), 10);
    let test: Vec<_> = read_jsonl(&dir.join("splits/test.jsonl"))
        .iter()
        .map(item)
        .collect();
    assert!(!filter.check_overlap(&test).has_overlap());
    let rounds: Vec<Value> = read_jsonl(&dir.join("runs/ledger.jsonl"))
        .into_iter()
        .filter(|r| r["kind"] == "teacher_round")
        .collect();
    assert!(
        rounds[1]["training"]["wall_secs"].as_f64().unwrap() > 0.0,
        "{rounds:?}"
    );
}

/// Answers each item by its id at $0.01, logging the ids it reads and what it bills; with a
/// `fail_after` file holding n, it exits 1 after n answers, as a provider error would.
const FLAKY_TEACHER: &str = r#"import json, os, sys
fail_after = int(open("fail_after").read()) if os.path.exists("fail_after") else None
answered = 0
for line in sys.stdin:
    q = json.loads(line)
    with open("asked.txt", "a") as log:
        log.write(q["id"] + "\n")
    label = q["id"].rsplit("_", 1)[1]
    print(json.dumps({"id": q["id"], "ground_truth": {"topic": label}, "cost_usd": 0.01}), flush=True)
    with open("billed.txt", "a") as bill:
        bill.write("0.01\n")
    answered += 1
    if fail_after is not None and answered >= fail_after:
        sys.exit(1)
"#;

#[test]
fn a_failed_labelling_attempt_is_reused_and_counted_against_the_budget() {
    if !ready() {
        return;
    }
    let dir = fixture("flaky");
    std::fs::write(dir.join("flaky.py"), FLAKY_TEACHER).unwrap();
    let run = || {
        lemmata(
            &dir,
            &[
                "teacher",
                "round",
                "--unlabeled",
                "pool.jsonl",
                "--split-dir",
                "splits",
                "--schema",
                "schema.json",
                "-c",
                "english",
                "--teacher-cmd",
                "python3 flaky.py",
                "--max-queries-per-round",
                "10",
                "--max-teacher-usd",
                "0.10",
                "--out",
                "flywheel",
            ],
        )
    };
    let lines = |file: &str| -> Vec<String> {
        std::fs::read_to_string(dir.join(file))
            .unwrap_or_default()
            .lines()
            .map(str::to_string)
            .collect()
    };

    // The teacher fails after 4 paid answers, and so does the round.
    std::fs::write(dir.join("fail_after"), "4").unwrap();
    let out = run();
    assert!(
        !out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );
    let first = lines("asked.txt");
    assert_eq!(first.len(), 4);

    // Rerun with the teacher fixed: the 4 answers are reused, only the other 6 items are asked,
    // and the round's spend over both attempts stays within --max-teacher-usd.
    std::fs::remove_file(dir.join("fail_after")).unwrap();
    ok(&run());
    let second = lines("asked.txt")[first.len()..].to_vec();
    assert_eq!(second.len(), 6, "{second:?}");
    assert!(
        second.iter().all(|id| !first.contains(id)),
        "{first:?} {second:?}"
    );
    let billed: f64 = lines("billed.txt")
        .iter()
        .map(|c| c.parse::<f64>().unwrap())
        .sum();
    assert!(billed <= 0.10 + 1e-9, "billed {billed}");
    let r1 = read_json(&dir.join("flywheel/round_1/round.json"));
    assert!(
        (r1["teacher_cost_usd"].as_f64().unwrap() - billed).abs() < 1e-9,
        "{r1}"
    );
    assert_eq!(r1["teacher_rows"], 10, "{r1}");
}

/// Rows that the budget cut off were never asked, and a later round left them out all the same.
#[test]
fn a_later_round_takes_the_rows_without_an_answer_and_the_errors_only_on_request() {
    if !ready() {
        return;
    }
    let dir = fixture("retry_errors");
    // The first three answers are errors, until `fixed` exists.
    std::fs::write(
        dir.join("errors.py"),
        r#"import json, os, sys
for n, line in enumerate(sys.stdin):
    out = {"id": json.loads(line)["id"], "cost_usd": 0.01}
    if n < 3 and not os.path.exists("fixed"):
        out[["error", "terminal_error"][n % 2]] = "no answer"
    else:
        out["ground_truth"] = {"topic": out["id"].rsplit("_", 1)[1]}
    print(json.dumps(out), flush=True)
"#,
    )
    .unwrap();
    // Every pool row fits in the queue of a round: 24.
    let run = |rounds: &str, usd: &str, more: &[&str]| -> (String, String) {
        let args = format!(
            "teacher round --unlabeled pool.jsonl --split-dir splits --schema schema.json \
             -c english --max-teacher-usd {usd} --rounds {rounds} --out flywheel --teacher-cmd"
        );
        let args: Vec<&str> = args
            .split_whitespace()
            .chain(["python3 errors.py"])
            .collect();
        let raw = lemmata(&dir, &[&args, more].concat());
        let stdout = ok(&raw);
        let stderr = String::from_utf8_lossy(&raw.stderr).into_owned();
        (stdout, stderr)
    };
    let ids = |k: u32, file: &str| -> BTreeSet<String> {
        read_jsonl(&dir.join(format!("flywheel/round_{k}/{file}")))
            .iter()
            .map(|r| r["id"].as_str().unwrap().to_string())
            .collect()
    };
    let rejected = |reasons: &[&str]| -> BTreeSet<String> {
        read_jsonl(&dir.join("flywheel/round_1/labeled.rejected.jsonl"))
            .iter()
            .filter(|r| reasons.contains(&r["reasons"][0].as_str().unwrap()))
            .map(|r| r["id"].as_str().unwrap().to_string())
            .collect()
    };
    // The budget ends the first round after 21 answers.
    run("1", "0.205", &[]);
    std::fs::write(dir.join("fixed"), "").unwrap();
    let (cut_off, errors) = (
        rejected(&["over_budget"]),
        rejected(&["teacher_error", "terminal_error"]),
    );
    assert_eq!(
        (ids(1, "queue.jsonl").len(), cut_off.len(), errors.len()),
        (24, 3, 3)
    );
    run("2", "1", &[]);
    assert_eq!(ids(2, "queue.jsonl"), cut_off);
    assert_eq!(ids(2, "labeled.jsonl"), cut_off);
    let (_, err3) = run("3", "1", &[]);
    assert!(
        err3.contains("no pool row is left"),
        "expected empty-pool notice on stderr:\n{err3}"
    );
    // Its queue is empty, so a rerun selects again.
    run("3", "1", &["--retry-errors"]);
    assert_eq!(ids(3, "queue.jsonl"), errors);
    assert_eq!(ids(3, "teacher_rows.jsonl").len(), 24);
}

#[test]
fn tier_2_never_unpickles_a_planted_trainer_state() {
    if std::env::var_os("LEMMATA_TRAIN_SMOKE").is_none() || !ready() {
        eprintln!("skipping: set LEMMATA_TRAIN_SMOKE=1 with the english weights installed");
        return;
    }
    let dir = fixture("planted");
    let last = dir.join("flywheel/round_1/tier2/checkpoints/last");
    std::fs::create_dir_all(&last).unwrap();
    // A pickle that creates `pwned` when unpickled with code allowed (protocol 0: builtins.open).
    let marker = dir.join("pwned");
    std::fs::write(
        last.join("trainer_state.pt"),
        format!("cbuiltins\nopen\n(V{}\nVw\ntR.", marker.display()),
    )
    .unwrap();
    let tier2 = tier_2_args();
    let out = round(&dir, "1", &tier2);
    assert!(!out.status.success());
    assert!(!marker.exists(), "the planted pickle ran");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("trainer_state.pt"), "{stderr}");

    // Without it, the same command picks the round up at Tier 2: no new teacher call.
    let calls = std::fs::read_to_string(dir.join("teacher_calls.txt")).unwrap();
    std::fs::remove_dir_all(dir.join("flywheel/round_1/tier2/checkpoints")).unwrap();
    ok(&round(&dir, "1", &tier2));
    assert_eq!(
        std::fs::read_to_string(dir.join("teacher_calls.txt")).unwrap(),
        calls
    );
    assert_eq!(
        read_json(&dir.join("flywheel/round_1/round.json"))["complete"],
        true
    );
}
