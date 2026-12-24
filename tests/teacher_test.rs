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
        // A test never reaches the network, not even to install teacher.py's packages.
        .env("UV_OFFLINE", "1")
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
    // An OOD profile fitted on the gold rows with the same model, so the --ood path runs end to
    // end. Fitted by the binary in `dir`, so its weight fingerprint matches select's.
    fit_ood(&dir, "english");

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

/// `lemmata ood fit` on 20 gold rows with `checkpoint`, into `dir/ood.json`.
fn fit_ood(dir: &Path, checkpoint: &str) {
    let rows: Vec<Value> = (0..20)
        .map(|i| {
            let (text, dept) = [(TRAIN_TEXT, "billing"), (VAL_TEXT, "technical")][i % 2];
            gold(&format!("g{i}"), &format!("{text}, case {i}"), dept)
        })
        .collect();
    write_jsonl(&dir.join("ood_gold.jsonl"), &rows);
    ok(&lemmata(
        dir,
        &[
            "ood",
            "fit",
            "--file",
            "ood_gold.jsonl",
            "--schema",
            "schema.json",
            "-c",
            checkpoint,
            "--output",
            "ood.json",
        ],
    ));
}

#[test]
fn select_refuses_an_ood_profile_fitted_with_another_model() {
    let dir = select_fixture("select_ood_model");
    fit_ood(&dir, "typed-decisions");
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
            "--ood",
            "ood.json",
            "--output",
            "queue.jsonl",
        ],
    );
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{err}");
    assert!(
        err.contains("was fitted with mock:convaiinnovations/laya-typed-decisions"),
        "{err}"
    );
    assert!(!dir.join("queue.jsonl").exists());
}

#[test]
fn select_takes_an_ensemble_file() {
    let dir = select_fixture("select_ensemble_file");
    ok(&lemmata(
        &dir,
        &[
            "ensemble",
            "-c",
            "english,typed-decisions",
            "--export-ensemble",
            "ens.json",
        ],
    ));
    let select = |ensemble: &str, output: &str| {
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
                "--ensemble",
                ensemble,
                "--output",
                output,
            ],
        );
        ok(&out);
        let summary = read_json(&dir.join(output).with_extension("summary.json"));
        summary["flagged"]["ensemble_mi"].as_u64().unwrap_or(0)
    };
    // The file's own threshold applies: at 0, any disagreement of the mock members flags an item.
    let mut file = read_json(&dir.join("ens.json"));
    file["disagreement_threshold"] = json!(0.0);
    std::fs::write(dir.join("ens.json"), file.to_string()).unwrap();
    assert!(select("ens.json", "file.jsonl") > 0);
    // The same members as a list keep the default 0.15, which no mock disagreement passes.
    assert_eq!(select("english,typed-decisions", "list.jsonl"), 0);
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

fn has_python() -> bool {
    let found = Command::new("python3")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    if !found {
        eprintln!("python3 not found: skipping");
    }
    found
}

fn label_fixture(tag: &str, queue: &[(&str, &str)]) -> PathBuf {
    let dir = unique_temp_dir(tag);
    std::fs::write(dir.join("schema.json"), SCHEMA).unwrap();
    let schema: Value = serde_json::from_str(SCHEMA).unwrap();
    let lines: Vec<Value> = queue
        .iter()
        .map(|(id, text)| {
            json!({"id": id, "state": {"text": text}, "schema": schema,
                   "system1_priors": {"dept": {"billing": 0.5, "technical": 0.5}},
                   "escalation_reasons": ["defer_risk=0.5000"]})
        })
        .collect();
    write_jsonl(&dir.join("queue.jsonl"), &lines);
    dir
}

fn by_id(rows: &[Value]) -> std::collections::BTreeMap<String, Value> {
    rows.iter()
        .map(|r| (r["id"].as_str().unwrap_or("").to_string(), r.clone()))
        .collect()
}

#[test]
fn label_gate_rejects_bad_answers_and_tags_provenance() {
    if !has_python() {
        return;
    }
    let dir = label_fixture(
        "label_gate",
        &[
            ("good", "Refund the invoice"),
            ("hard", "The app crashes"),
            ("ood", "Upgrade my plan"),
            ("missing", "Hello"),
            ("badprobs", "Charged twice"),
            ("lowconf", "Something odd"),
        ],
    );
    std::fs::write(
        dir.join("gate_teacher.py"),
        r#"import json, sys
answers = {
    "good": {"ground_truth": {"dept": "Billing"}, "teacher_probs": {"dept": {"billing": 0.9, "technical": 0.1}}, "teacher_confidence": {"dept": 0.9}, "rationale": "invoice"},
    "hard": {"ground_truth": {"dept": "technical"}, "teacher_confidence": {"dept": 0.8}},
    "ood": {"ground_truth": {"dept": "sales"}, "teacher_confidence": {"dept": 0.9}},
    "missing": {"ground_truth": {}},
    "badprobs": {"ground_truth": {"dept": "billing"}, "teacher_probs": {"dept": {"billing": 0.7, "technical": 0.7}}},
    "lowconf": {"ground_truth": {"dept": "billing"}, "teacher_confidence": {"dept": 0.3}},
}
for line in sys.stdin:
    q = json.loads(line)
    assert q["schema"]["dept"]["type"] == "choice" and "text" in q["state"]
    out = {"id": q["id"], "cost_usd": 0.01, "input_tokens": 100, "output_tokens": 10}
    out.update(answers[q["id"]])
    print(json.dumps(out), flush=True)
print(json.dumps({"id": "ghost", "ground_truth": {"dept": "billing"}}), flush=True)
"#,
    )
    .unwrap();
    let cmd = "python3 gate_teacher.py";
    let out = lemmata(
        &dir,
        &[
            "teacher",
            "label",
            "--queue",
            "queue.jsonl",
            "--schema",
            "schema.json",
            "--teacher-cmd",
            cmd,
            "--min-teacher-confidence",
            "0.5",
            "--round",
            "3",
            "--output",
            "out/labeled.jsonl",
        ],
    );
    ok(&out);
    let source = format!(
        "teacher:cmd:{}",
        &lemmata::engine::sha256_hex(cmd.as_bytes())[..12]
    );

    let rows = read_jsonl(&dir.join("out/labeled.jsonl"));
    assert_eq!(ids(&rows), ["good", "hard"]);
    let good = &rows[0];
    assert_eq!(good["ground_truth"], json!({"dept": "billing"}));
    assert_eq!(good["state"], json!({"text": "Refund the invoice"}));
    assert_eq!(good["metadata"]["label_source"], json!(source));
    assert_eq!(good["metadata"]["teacher_round"], 3);
    assert_eq!(
        good["metadata"]["teacher_probs"],
        json!({"dept": {"billing": 0.9, "technical": 0.1}})
    );
    assert_eq!(good["metadata"]["teacher_confidence"], json!({"dept": 0.9}));
    assert!(good.get("teacher_probs").is_none() && good.get("teacher_confidence").is_none());
    let hard = &rows[1];
    assert_eq!(hard["ground_truth"], json!({"dept": "technical"}));
    assert!(hard["metadata"].get("teacher_probs").is_none());

    let rejected = by_id(&read_jsonl(&dir.join("out/labeled.rejected.jsonl")));
    let reasons = |id: &str| rejected[id]["reasons"].clone();
    assert_eq!(reasons("ood"), json!(["label_out_of_domain:dept"]));
    assert_eq!(reasons("missing"), json!(["missing_question:dept"]));
    assert_eq!(reasons("badprobs"), json!(["bad_probs:dept"]));
    assert_eq!(reasons("lowconf"), json!(["low_confidence:dept"]));
    assert_eq!(reasons("ghost"), json!(["unknown_id"]));

    let summary = read_json(&dir.join("out/labeled.summary.json"));
    assert_eq!(summary["teacher"], json!(source));
    assert_eq!(summary["items_sent"], 6);
    assert_eq!(summary["accepted"], 2);
    assert_eq!(
        summary["rejected_by_reason"],
        json!({"bad_probs": 1, "label_out_of_domain": 1, "low_confidence": 1,
               "missing_question": 1, "unknown_id": 1})
    );
    assert!((summary["cost_usd"].as_f64().unwrap() - 0.06).abs() < 1e-9);
    assert_eq!(summary["input_tokens"], 600);
    assert_eq!(summary["output_tokens"], 60);
    assert_eq!(summary["audit"], Value::Null);

    // One teacher_label record in the run ledger; none with --no-ledger.
    let ledger = read_jsonl(&dir.join("runs/ledger.jsonl"));
    assert_eq!(ledger.len(), 1);
    let rec = &ledger[0];
    assert_eq!(rec["kind"], "teacher_label");
    assert_eq!(rec["model_spec"], json!(source));
    let c = &rec["config"];
    assert_eq!(
        [
            &c["round"],
            &c["items_sent"],
            &c["accepted"],
            &c["rejected"]
        ],
        [&json!(3), &json!(6), &json!(2), &json!(5)]
    );
    assert!((c["cost_usd"].as_f64().unwrap() - 0.06).abs() < 1e-9);
    assert_eq!(
        (&c["input_tokens"], &c["output_tokens"]),
        (&json!(600), &json!(60))
    );
    assert_eq!(c["audit_accuracy"], Value::Null);
    ok(&lemmata(
        &dir,
        &[
            "teacher",
            "label",
            "--queue",
            "queue.jsonl",
            "--schema",
            "schema.json",
            "--teacher-cmd",
            cmd,
            "--no-ledger",
            "--output",
            "out/again.jsonl",
        ],
    ));
    assert_eq!(read_jsonl(&dir.join("runs/ledger.jsonl")).len(), 1);
}

#[test]
fn label_gate_refuses_a_list_label() {
    if !has_python() {
        return;
    }
    let dir = label_fixture(
        "label_list",
        &[("list", "Refund the invoice"), ("one", "The app crashes")],
    );
    // A list label would make the row multi-label, which probes and Tier 2 refuse.
    std::fs::write(
        dir.join("list_teacher.py"),
        r#"import json, sys
answers = {
    "list": {"ground_truth": {"dept": ["billing"]}, "teacher_probs": {"dept": {"billing": 0.7, "technical": 0.7}}},
    "one": {"ground_truth": {"dept": "technical"}},
}
for line in sys.stdin:
    q = json.loads(line)
    print(json.dumps({"id": q["id"], **answers[q["id"]]}), flush=True)
"#,
    )
    .unwrap();
    ok(&lemmata(
        &dir,
        &[
            "teacher",
            "label",
            "--queue",
            "queue.jsonl",
            "--schema",
            "schema.json",
            "--teacher-cmd",
            "python3 list_teacher.py",
            "--output",
            "labeled.jsonl",
        ],
    ));
    assert_eq!(ids(&read_jsonl(&dir.join("labeled.jsonl"))), ["one"]);
    let rejected = read_jsonl(&dir.join("labeled.rejected.jsonl"));
    assert_eq!(ids(&rejected), ["list"]);
    assert_eq!(rejected[0]["reasons"], json!(["list_label:dept"]));
    let summary = read_json(&dir.join("labeled.summary.json"));
    assert_eq!(summary["rejected_by_reason"], json!({"list_label": 1}));
}

#[test]
fn label_stops_feeding_the_teacher_at_the_budget() {
    if !has_python() {
        return;
    }
    let queue: Vec<(String, String)> = (0..10)
        .map(|i| (format!("q{i}"), format!("ticket number {i}")))
        .collect();
    let queue: Vec<(&str, &str)> = queue
        .iter()
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .collect();
    let dir = label_fixture("label_budget", &queue);
    std::fs::write(
        dir.join("dollar_teacher.py"),
        r#"import json, sys
for line in sys.stdin:
    q = json.loads(line)
    print(json.dumps({"id": q["id"], "ground_truth": {"dept": "billing"}, "cost_usd": 1.0}), flush=True)
"#,
    )
    .unwrap();
    let out = lemmata(
        &dir,
        &[
            "teacher",
            "label",
            "--queue",
            "queue.jsonl",
            "--schema",
            "schema.json",
            "--teacher-cmd",
            "python3 dollar_teacher.py",
            "--max-teacher-usd",
            "2.5",
            "--output",
            "labeled.jsonl",
        ],
    );
    ok(&out);
    // The third answer passes $2.50: lemmata keeps it, stops feeding, and kills the teacher.
    assert_eq!(
        ids(&read_jsonl(&dir.join("labeled.jsonl"))),
        ["q0", "q1", "q2"]
    );
    let summary = read_json(&dir.join("labeled.summary.json"));
    assert_eq!(summary["accepted"], 3);
    assert!((summary["cost_usd"].as_f64().unwrap() - 3.0).abs() < 1e-9);
    // Every queue item is accounted for: the 7 the budget did not cover are listed.
    assert_eq!(summary["rejected_by_reason"], json!({"over_budget": 7}));
    let rejected = read_jsonl(&dir.join("labeled.rejected.jsonl"));
    assert_eq!(ids(&rejected), ["q3", "q4", "q5", "q6", "q7", "q8", "q9"]);
}

#[cfg(unix)]
#[test]
fn label_refuses_an_unpriced_model_under_a_budget() {
    if !has_python() {
        return;
    }
    let dir = label_fixture("label_unpriced", &[("q1", "Refund the invoice")]);
    // A `uv` that runs teacher.py with plain python3: no package is installed, nothing fetched.
    let bin = dir.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    std::fs::write(bin.join("uv"), "#!/bin/sh\nshift\nexec python3 \"$@\"\n").unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(bin.join("uv"), std::fs::Permissions::from_mode(0o755)).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .current_dir(&dir)
        .env("LEMMATA_BACKEND", "mock")
        .env("LEMMATA_CACHE_DIR", dir.join("cache"))
        .env(
            "PATH",
            format!("{}:{}", bin.display(), std::env::var("PATH").unwrap()),
        )
        .env_remove("OPENAI_API_KEY")
        .args([
            "teacher",
            "label",
            "--queue",
            "queue.jsonl",
            "--schema",
            "schema.json",
            "--teacher",
            "openai:gpt-5-pro",
            "--max-teacher-usd",
            "1",
            "--output",
            "labeled.jsonl",
        ])
        .output()
        .unwrap();
    // gpt-5-pro contains gpt-5's key but has no price of its own, so the budget could not hold:
    // teacher.py stops before it builds a client, and says which flags give the price.
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{err}");
    assert!(err.contains("no list price for 'gpt-5-pro'"), "{err}");
    assert!(
        err.contains("--price-in-per-mtok") && err.contains("--price-out-per-mtok"),
        "{err}"
    );
    assert!(!err.contains("Traceback"), "{err}");
    assert!(read_jsonl(&dir.join("labeled.jsonl")).is_empty());
}

#[test]
fn label_reuses_the_answers_an_earlier_attempt_paid_for() {
    if !has_python() {
        return;
    }
    let queue: Vec<(String, String)> = (0..6)
        .map(|i| (format!("q{i}"), format!("ticket number {i}")))
        .collect();
    let queue: Vec<(&str, &str)> = queue
        .iter()
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .collect();
    let dir = label_fixture("label_journal", &queue);
    // $1 an answer; logs the ids it reads; with `fail_after` holding n, exits 1 after n answers.
    std::fs::write(
        dir.join("flaky_teacher.py"),
        r#"import json, os, sys
fail_after = int(open("fail_after").read()) if os.path.exists("fail_after") else None
for n, line in enumerate(sys.stdin, 1):
    q = json.loads(line)
    with open("asked.txt", "a") as log:
        log.write(q["id"] + "\n")
    print(json.dumps({"id": q["id"], "ground_truth": {"dept": "billing"}, "cost_usd": 1.0}), flush=True)
    if fail_after is not None and n >= fail_after:
        sys.exit(1)
"#,
    )
    .unwrap();
    let label = |cmd: &str| {
        lemmata(
            &dir,
            &[
                "teacher",
                "label",
                "--queue",
                "queue.jsonl",
                "--schema",
                "schema.json",
                "--teacher-cmd",
                cmd,
                "--max-teacher-usd",
                "4.5",
                "--output",
                "labeled.jsonl",
            ],
        )
    };
    let asked = || -> Vec<String> {
        std::fs::read_to_string(dir.join("asked.txt"))
            .unwrap()
            .lines()
            .map(str::to_string)
            .collect()
    };

    // The teacher fails after 2 paid answers, and a third arrives torn by a crash.
    std::fs::write(dir.join("fail_after"), "2").unwrap();
    assert!(!label("python3 flaky_teacher.py").status.success());
    assert_eq!(asked(), ["q0", "q1"]);
    let journal = dir.join("labeled.answers.jsonl");
    let mut text = std::fs::read_to_string(&journal).unwrap();
    text.push_str(r#"{"sent_sha256":"0f3a"#);
    std::fs::write(&journal, text).unwrap();

    // The rerun asks only for the rest, and the $2 already spent counts against the $4.50
    // budget: the answer that passes it is the last.
    std::fs::remove_file(dir.join("fail_after")).unwrap();
    ok(&label("python3 flaky_teacher.py"));
    // (The teacher may read one item past the budget before lemmata kills it.)
    let again = asked()[2..].to_vec();
    assert_eq!(again[..3], ["q2", "q3", "q4"], "{again:?}");
    assert!(
        !again.iter().any(|id| id == "q0" || id == "q1"),
        "{again:?}"
    );
    let summary = read_json(&dir.join("labeled.summary.json"));
    assert_eq!(summary["accepted"], 5, "{summary}");
    assert!((summary["cost_usd"].as_f64().unwrap() - 5.0).abs() < 1e-9);
    assert_eq!(summary["rejected_by_reason"]["over_budget"], 1, "{summary}");
    // Every answer the teacher sent is a line of its own in the journal.
    let lines: Vec<String> = std::fs::read_to_string(&journal)
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(lines.len(), 1 + 2 + 1 + 3, "{lines:?}");
    assert!(
        lines[4..]
            .iter()
            .all(|l| serde_json::from_str::<Value>(l).is_ok())
    );

    // Another teacher does not get this teacher's answers.
    let before = asked().len();
    let out = label("python3 flaky_teacher.py --other");
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("labeled.answers.jsonl"),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(asked().len(), before);
}

#[test]
fn label_reuses_an_answer_only_for_the_content_it_answered() {
    if !has_python() {
        return;
    }
    let dir = label_fixture(
        "label_content",
        &[
            ("q0", "billing for my invoice"),
            ("q1", "technical issue with login"),
            ("q2", "billing question on a charge"),
        ],
    );
    let val = |v1: &str| {
        write_jsonl(
            &dir.join("val.jsonl"),
            &[
                gold("v0", "billing invoice refund please", "billing"),
                gold("v1", v1, "technical"),
            ],
        )
    };
    val("technical crash in the app");
    // Labels by keyword, and logs the id of every item it reads.
    std::fs::write(
        dir.join("logging_teacher.py"),
        r#"import json, sys
for line in sys.stdin:
    q = json.loads(line)
    with open("asked.txt", "a") as log:
        log.write(q["id"] + "\n")
    label = "technical" if "technical" in q["state"]["text"] else "billing"
    print(json.dumps({"id": q["id"], "ground_truth": {"dept": label}, "cost_usd": 0.5}), flush=True)
"#,
    )
    .unwrap();
    let label = || {
        lemmata(
            &dir,
            &[
                "teacher",
                "label",
                "--queue",
                "queue.jsonl",
                "--schema",
                "schema.json",
                "--teacher-cmd",
                "python3 logging_teacher.py",
                "--audit-val",
                "val.jsonl",
                "--audit-val-sample",
                "2",
                "--output",
                "labeled.jsonl",
            ],
        )
    };
    let asked = || -> Vec<String> {
        std::fs::read_to_string(dir.join("asked.txt"))
            .unwrap_or_default()
            .lines()
            .map(str::to_string)
            .collect()
    };
    ok(&label());
    assert_eq!(asked().len(), 2 + 3);

    // q2's text changes under the same id: q2 alone is asked again, and labelled by its new text.
    let mut queue = read_jsonl(&dir.join("queue.jsonl"));
    queue[2]["state"]["text"] = json!("technical outage on the dashboard");
    write_jsonl(&dir.join("queue.jsonl"), &queue);
    ok(&label());
    assert_eq!(asked()[5..], ["q2"]);
    let rows = by_id(&read_jsonl(&dir.join("labeled.jsonl")));
    assert_eq!(rows["q2"]["ground_truth"]["dept"], "technical");
    assert_eq!(
        rows["q2"]["state"]["text"],
        "technical outage on the dashboard"
    );
    // Every answer paid for counts, the one for q2's old text too: 2 audit + 4 queue at $0.50.
    let summary = read_json(&dir.join("labeled.summary.json"));
    assert!(
        (summary["cost_usd"].as_f64().unwrap() - 3.0).abs() < 1e-9,
        "{summary}"
    );

    // A val row changes under the same id: the audit journal answered another sample, and is
    // refused without asking anything.
    val("technical failure of the app");
    let out = label();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("labeled.audit_answers.jsonl"), "{stderr}");
    assert_eq!(asked().len(), 6);
    // Moved away, the audit asks the new sample again (the cache holds the old sample's result),
    // and the queue's answers are reused.
    std::fs::rename(
        dir.join("labeled.audit_answers.jsonl"),
        dir.join("old_audit_answers.jsonl"),
    )
    .unwrap();
    ok(&label());
    let mut again = asked()[6..].to_vec();
    again.sort();
    assert_eq!(again, ["v0", "v1"]);
    assert_eq!(
        read_json(&dir.join("labeled.summary.json"))["audit"]["cached"],
        false
    );
}

#[test]
fn label_runs_the_embedded_teacher_py_with_the_mock_provider() {
    if !has_python() {
        return;
    }
    let dir = label_fixture(
        "label_teacher_py",
        &[
            ("q1", "A billing question about my invoice"),
            ("q2", "A technical crash in the app"),
        ],
    );
    let label = |teacher: &str, samples: &str, output: &str| {
        lemmata(
            &dir,
            &[
                "teacher",
                "label",
                "--queue",
                "queue.jsonl",
                "--schema",
                "schema.json",
                "--teacher",
                teacher,
                "--teacher-samples",
                samples,
                "--output",
                output,
            ],
        )
    };
    let out = label("mock:keyword,p=0.8,cost=0.002", "1", "one.jsonl");
    ok(&out);
    let rows = read_jsonl(&dir.join("one.jsonl"));
    assert_eq!(ids(&rows), ["q1", "q2"]);
    assert_eq!(rows[0]["ground_truth"], json!({"dept": "billing"}));
    assert_eq!(rows[1]["ground_truth"], json!({"dept": "technical"}));
    assert_eq!(
        rows[0]["metadata"]["label_source"],
        "teacher:mock:keyword,p=0.8,cost=0.002"
    );
    assert_eq!(
        rows[0]["metadata"]["teacher_probs"],
        json!({"dept": {"billing": 0.8, "technical": 0.2}})
    );
    assert_eq!(
        rows[0]["metadata"]["teacher_confidence"],
        json!({"dept": 0.8})
    );
    let summary = read_json(&dir.join("one.summary.json"));
    assert!((summary["cost_usd"].as_f64().unwrap() - 0.004).abs() < 1e-9);

    // Self-consistency: three votes give the vote shares as probabilities, and cost three calls.
    let out = label("mock:keyword,cost=0.002", "3", "three.jsonl");
    ok(&out);
    let rows = read_jsonl(&dir.join("three.jsonl"));
    assert_eq!(
        rows[1]["metadata"]["teacher_probs"],
        json!({"dept": {"billing": 0.0, "technical": 1.0}})
    );
    let summary = read_json(&dir.join("three.summary.json"));
    assert!((summary["cost_usd"].as_f64().unwrap() - 0.012).abs() < 1e-9);

    // An unknown provider is refused before anything runs.
    let out = label("bogus:model", "1", "bogus.jsonl");
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("provider"));
    assert!(!dir.join("bogus.jsonl").exists());

    // teacher.py's offline checks of its JSON, logprob, and vote parsing.
    let script = dir.join("teacher.py");
    std::fs::write(&script, lemmata::teacher::label::TEACHER_PY).unwrap();
    let out = Command::new("python3")
        .arg(&script)
        .arg("--self-test")
        .output()
        .unwrap();
    ok(&out);
}

#[test]
fn label_val_audit_gates_the_teacher_and_keeps_val_rows_out() {
    if !has_python() {
        return;
    }
    let dir = label_fixture(
        "label_audit",
        &[
            ("q1", "billing for my second invoice"),
            ("q2", "technical issue with login"),
            ("q_leak", "technical crash in the app"),
        ],
    );
    write_jsonl(
        &dir.join("val.jsonl"),
        &[
            gold("v1", "billing invoice refund please", "billing"),
            gold("v2", "invoice billing charge question", "billing"),
            gold("v3", "technical crash in the app", "technical"),
            gold("v4", "the app has a technical outage", "technical"),
        ],
    );
    // Labels by keyword, and logs every line it is sent.
    std::fs::write(
        dir.join("keyword_teacher.py"),
        r#"import json, sys
always = sys.argv[1] if len(sys.argv) > 1 else None
with open("seen.jsonl", "a") as log:
    for line in sys.stdin:
        log.write(line)
        q = json.loads(line)
        text = q["state"]["text"]
        label = always or ("technical" if "technical" in text else "billing")
        print(json.dumps({"id": q["id"], "ground_truth": {"dept": label}, "cost_usd": 0.5}), flush=True)
"#,
    )
    .unwrap();
    let label = |cmd: &str, output: &str| {
        lemmata(
            &dir,
            &[
                "teacher",
                "label",
                "--queue",
                "queue.jsonl",
                "--schema",
                "schema.json",
                "--teacher-cmd",
                cmd,
                "--audit-val",
                "val.jsonl",
                "--audit-val-sample",
                "4",
                "--min-teacher-val-acc",
                "0.75",
                "--output",
                output,
            ],
        )
    };

    let out = label("python3 keyword_teacher.py", "good.jsonl");
    ok(&out);
    let rows = read_jsonl(&dir.join("good.jsonl"));
    // q_leak repeats a val row: it is never sent, and no val row reaches the output.
    assert_eq!(ids(&rows), ["q1", "q2"]);
    let rejected = by_id(&read_jsonl(&dir.join("good.rejected.jsonl")));
    assert_eq!(rejected["q_leak"]["reasons"], json!(["in_val"]));
    let summary = read_json(&dir.join("good.summary.json"));
    assert_eq!(summary["items_sent"], 2);
    let audit = &summary["audit"];
    assert_eq!(audit["sample"], 4);
    assert_eq!(audit["accuracy"], 1.0);
    assert_eq!(audit["kappa"], json!({"dept": 1.0}));
    assert_eq!(audit["cost_usd"], 2.0);
    assert_eq!(audit["cached"], false);
    // The audit and the labelling: 4 + 2 calls at $0.50.
    assert!((summary["cost_usd"].as_f64().unwrap() - 3.0).abs() < 1e-9);
    // The teacher never sees a gold label.
    let seen = std::fs::read_to_string(dir.join("seen.jsonl")).unwrap();
    assert_eq!(seen.lines().count(), 6);
    assert!(!seen.contains("ground_truth"));

    // Same teacher, prompt, and sample: the audit comes from runs/teacher/audit/.
    let out = label("python3 keyword_teacher.py", "again.jsonl");
    ok(&out);
    let summary = read_json(&dir.join("again.summary.json"));
    assert_eq!(summary["audit"]["cached"], true);
    assert!((summary["cost_usd"].as_f64().unwrap() - 1.0).abs() < 1e-9);
    assert!(
        std::fs::read_dir(dir.join("runs/teacher/audit"))
            .unwrap()
            .count()
            >= 1
    );

    // A teacher that always answers billing gets half the sample right and is refused.
    let out = label("python3 keyword_teacher.py billing", "bad.jsonl");
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("0.50") || stderr.contains("50"), "{stderr}");
    assert!(!dir.join("bad.jsonl").exists());

    // The two runs that labelled are in the ledger with their audit accuracy; the refused one is not.
    let ledger = read_jsonl(&dir.join("runs/ledger.jsonl"));
    let audits: Vec<&Value> = ledger
        .iter()
        .map(|r| &r["config"]["audit_accuracy"])
        .collect();
    assert_eq!(audits, [&json!(1.0), &json!(1.0)]);
}

#[test]
fn label_refuses_base_urls_that_could_carry_a_secret() {
    let dir = label_fixture("label_secret_url", &[("q1", "A billing question")]);
    for url in [
        "http://user:s3cret@localhost:8000/v1",
        "https://localhost:8000/v1?api_key=s3cret",
        "https://localhost:8000/v1#s3cret",
    ] {
        for provider in ["vllm", "openai-compat"] {
            let spec = format!("{provider}:{url}|Qwen/Qwen3-32B");
            let out = lemmata(
                &dir,
                &[
                    "teacher",
                    "label",
                    "--queue",
                    "queue.jsonl",
                    "--schema",
                    "schema.json",
                    "--teacher",
                    &spec,
                    "--output",
                    "out.jsonl",
                ],
            );
            assert!(!out.status.success(), "{spec}");
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(stderr.contains("TEACHER_API_KEY"), "{stderr}");
            assert!(!stderr.contains("s3cret"), "{stderr}");
            assert!(!dir.join("out.jsonl").exists());
        }
    }
}

#[test]
fn a_clean_base_url_is_recorded_only_as_a_hash() {
    use lemmata::teacher::label::Teacher;
    let label_source = |spec: &str| {
        Teacher::Provider {
            spec: spec.to_string(),
            samples: 1,
            price_in_per_mtok: None,
            price_out_per_mtok: None,
        }
        .label_source()
    };
    let source = label_source("vllm:https://gpu-box.internal:8000/v1|Qwen/Qwen3-32B");
    assert!(source.starts_with("teacher:vllm:"), "{source}");
    assert!(source.ends_with("|Qwen/Qwen3-32B"), "{source}");
    for part in ["http", "gpu-box", ":8000", "/v1"] {
        assert!(!source.contains(part), "{source}");
    }
    // Another server with the same model is another teacher.
    assert_ne!(
        source,
        label_source("vllm:https://other-box:8000/v1|Qwen/Qwen3-32B")
    );
    assert_eq!(
        label_source("anthropic:claude-opus-5-5"),
        "teacher:anthropic:claude-opus-5-5"
    );
}
