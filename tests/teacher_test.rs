//! `lemmata teacher select` and `lemmata teacher label`, run through the binary with the mock
//! backend. The label tests use small Python teachers and skip without `python3`.

use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const SCHEMA: &str = r#"{"dept": {"type": "choice", "instructions": "Which team should handle this ticket?", "criteria": {"billing": "invoices, payments, refunds", "technical": "bugs, crashes, outages"}}}"#;

fn unique_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "lemmata_teacher_test_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn lemmata(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .current_dir(dir)
        .env("LEMMATA_BACKEND", "mock")
        .env("LEMMATA_CACHE_DIR", dir.join("cache"))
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

fn write_jsonl(path: &Path, rows: &[Value]) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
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

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn row(id: &str, text: &str) -> Value {
    json!({"id": id, "state": {"text": text}, "source_uri": "test"})
}

fn gold(id: &str, text: &str, dept: &str) -> Value {
    json!({"id": id, "state": {"text": text}, "ground_truth": {"dept": dept}, "source_uri": "test"})
}

const TRAIN_TEXT: &str = "My invoice shows a late fee I did not expect at all";
const VAL_TEXT: &str = "The app crashes every time I open the settings page";
const CAL_TEXT: &str = "Please update the card on file for my subscription renewal";
const TEST_TEXT: &str = "Login fails with error 500 after the latest update today";
// Two near-duplicates (5-gram Jaccard 0.98) that the mock model finds uncertain (risk 0.4875).
const DUP_A: &str = "Hello there, how are you doing today my good friend? I hope all is well with you and the family.";
const DUP_B: &str = "Hello there, how are you doing today my good friend? I hope all is well with you and the family!";

fn select_fixture(tag: &str) -> PathBuf {
    let dir = unique_temp_dir(tag);
    std::fs::write(dir.join("schema.json"), SCHEMA).unwrap();
    let splits = dir.join("splits");
    write_jsonl(
        &splits.join("train.jsonl"),
        &[gold("tr1", TRAIN_TEXT, "billing")],
    );
    write_jsonl(
        &splits.join("val.jsonl"),
        &[gold("v1", VAL_TEXT, "technical")],
    );
    write_jsonl(
        &splits.join("cal.jsonl"),
        &[gold("c1", CAL_TEXT, "billing")],
    );
    write_jsonl(
        &splits.join("test.jsonl"),
        &[gold("t1", TEST_TEXT, "technical")],
    );
    write_jsonl(
        &dir.join("pool.jsonl"),
        &[
            row("p_low", "Invoice payment billing refund charge"),
            // The val row with other case and spacing: the normalized hash still matches.
            row(
                "p_val",
                "the app  CRASHES every time I open the settings page",
            ),
            row("p_mid", "My card was charged for the annual plan twice"),
            row("p_cal", CAL_TEXT),
            row("dup_a", DUP_A),
            row("p_test", TEST_TEXT),
            row("dup_b", DUP_B),
            row("p_train", TRAIN_TEXT),
        ],
    );
    // q = 0.6 gives the 0.5125/0.4875 rows a two-label set and the confident rows one label.
    std::fs::write(
        dir.join("conformal.json"),
        json!({"alpha": 0.1, "target_coverage_pct": 90.0, "quantile_threshold": 0.6,
               "empirical_coverage_pct": 90.0, "average_set_size": 1.2, "singleton_rate_pct": 80.0,
               "multi_label_rate_pct": 20.0, "empty_set_rate_pct": 0.0, "total_evaluated": 10})
        .to_string(),
    )
    .unwrap();
    dir
}

fn ids(rows: &[Value]) -> Vec<&str> {
    rows.iter().map(|r| r["id"].as_str().unwrap()).collect()
}

#[test]
fn select_ranks_dedups_and_excludes_held_out_rows() {
    let dir = select_fixture("select");
    // An OOD profile fitted on the gold rows, so the --ood path runs end to end.
    let questions = lemmata::load_questions_from_file(&dir.join("schema.json")).unwrap();
    let items: Vec<lemmata::datasource::DataItem> = [
        gold("a", TRAIN_TEXT, "billing"),
        gold("b", VAL_TEXT, "technical"),
    ]
    .into_iter()
    .map(|v| serde_json::from_value(v).unwrap())
    .collect();
    let profile = lemmata::engine::OodDetector::fit(
        "test",
        &items,
        &lemmata::engine::LayaClassifier::with_checkpoint(lemmata::model::Checkpoint::English),
        &questions,
        "dept",
        0.05,
    )
    .unwrap();
    std::fs::write(
        dir.join("ood.json"),
        serde_json::to_string(&profile).unwrap(),
    )
    .unwrap();

    let out = lemmata(
        &dir,
        &[
            "teacher",
            "select",
            "--unlabeled",
            "pool.jsonl",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "-c",
            "english",
            "--conformal",
            "conformal.json",
            "--ensemble",
            "english,typed-decisions",
            "--ood",
            "ood.json",
            "--output",
            "runs/queue.jsonl",
        ],
    );
    ok(&out);
    let queue = read_jsonl(&dir.join("runs/queue.jsonl"));
    // Held-out and train rows are gone, dup_b goes as a near-duplicate of dup_a, and the
    // uncertain row ranks first although the pool lists it fifth.
    assert_eq!(ids(&queue), ["dup_a", "p_mid", "p_low"]);
    let first = &queue[0];
    let reasons: Vec<&str> = first["escalation_reasons"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r.as_str().unwrap())
        .collect();
    assert!(reasons.contains(&"defer_risk=0.4875"), "{reasons:?}");
    assert!(reasons.contains(&"conformal_set_size=2"), "{reasons:?}");
    assert_eq!(
        first["system1_priors"],
        json!({"dept": {"billing": 0.5125, "technical": 0.4875}})
    );
    assert_eq!(first["state"], json!({"text": DUP_A}));
    assert_eq!(
        first["schema"],
        serde_json::from_str::<Value>(SCHEMA).unwrap()
    );
    let low = queue.iter().find(|r| r["id"] == "p_low").unwrap();
    assert!(
        low["escalation_reasons"]
            .as_array()
            .unwrap()
            .iter()
            .all(|r| !r.as_str().unwrap().starts_with("defer_risk")
                && !r.as_str().unwrap().starts_with("conformal"))
    );

    let summary = read_json(&dir.join("runs/queue.summary.json"));
    assert_eq!(summary["pool_rows"], 8);
    assert_eq!(
        summary["excluded"],
        json!({"in_cal": 1, "in_test": 1, "in_train": 1, "in_val": 1})
    );
    assert_eq!(summary["near_duplicates"], 1);
    assert_eq!(summary["queued"], 3);

    // --max-queries keeps the top of the ranking.
    let out = lemmata(
        &dir,
        &[
            "teacher",
            "select",
            "--unlabeled",
            "pool.jsonl",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "--conformal",
            "conformal.json",
            "--max-queries",
            "1",
            "--output",
            "runs/top1.jsonl",
        ],
    );
    ok(&out);
    assert_eq!(ids(&read_jsonl(&dir.join("runs/top1.jsonl"))), ["dup_a"]);
}

#[test]
fn select_refuses_a_test_pool_and_teacher_rows_in_held_out_splits() {
    let dir = select_fixture("select_refuse");
    std::fs::copy(
        dir.join("splits/test.jsonl"),
        dir.join("same_as_test.jsonl"),
    )
    .unwrap();
    let select = |pool: &str| {
        lemmata(
            &dir,
            &[
                "teacher",
                "select",
                "--unlabeled",
                pool,
                "--split-dir",
                "splits",
                "--schema",
                "schema.json",
                "--output",
                "queue.jsonl",
            ],
        )
    };
    let out = select("same_as_test.jsonl");
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("test.jsonl"),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!dir.join("queue.jsonl").exists());

    let mut teacher_row = gold("v2", "Refund my last order please", "billing");
    teacher_row["metadata"] = json!({"label_source": "teacher:mock:first", "teacher_round": 1});
    write_jsonl(
        &dir.join("splits/val.jsonl"),
        &[gold("v1", VAL_TEXT, "technical"), teacher_row],
    );
    let out = select("pool.jsonl");
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("teacher"),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}
