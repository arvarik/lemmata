//! Regression tests for package G1:
//! 1. `calibrate --chunk-strategy` parses and scores long texts with the chosen strategy.
//! 2. `defer fit` and `conformal eval` deduplicate `leakage_group_id` into one independent unit.
//! 3. Atomic writes (temp file + rename) across `climb`, `teacher`, `probe/cache`, and commands.
//! 4. `compare` without `--paired` asks stock models for label sets when gold labels are sets,
//!    refuses local + remote + `--chunk-strategy` before scoring local, and `schema infer`
//!    ignores `"N/A"` placeholders.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use lemmata::datasource::DataItem;
use lemmata::engine::{
    CascadeRouter, ConformalProfile, ExperimentParticipant, ExperimentRunner, LayaClassifier,
    PairedExperimentConfig, PairedExperimentRunner, SchemaSynthesizer,
};
use lemmata::model::native::{self, Backend};
use lemmata::model::{Checkpoint, ModelSpec, Question, QuestionType};
use serde_json::{Value, json};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "lemmata_g1_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn write(&self, rel: &str, text: &str) -> PathBuf {
        let p = self.0.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(&p, text).unwrap();
        p
    }

    fn write_jsonl(&self, rel: &str, rows: &[Value]) -> PathBuf {
        let text: String = rows.iter().map(|r| format!("{r}\n")).collect();
        self.write(rel, &text)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run_bin(dir: &Path, args: &[&str], env_extra: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_lemmata"));
    cmd.current_dir(dir)
        .args(args)
        .env("LEMMATA_BACKEND", "mock")
        .env("LEMMATA_CACHE_DIR", dir.join("cache"))
        .env("UV_OFFLINE", "1");
    for &(k, v) in env_extra {
        cmd.env(k, v);
    }
    cmd.output().unwrap()
}

fn assert_ok(out: &Output, label: &str) -> (String, String) {
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "{label} failed (code {:?})\nstdout: {stdout}\nstderr: {stderr}",
        out.status.code()
    );
    (stdout, stderr)
}

/// Minimal mock System One server on 127.0.0.1 that answers the startup connection check and
/// counts non-check inference requests.
struct MockRemote {
    url: String,
    inference_requests: Arc<AtomicUsize>,
}

impl MockRemote {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let counter = Arc::new(AtomicUsize::new(0));
        let counter_bg = counter.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let c = counter_bg.clone();
                std::thread::spawn(move || serve_once(stream, &c));
            }
        });
        Self {
            url,
            inference_requests: counter,
        }
    }

    fn asked(&self) -> usize {
        self.inference_requests.load(Ordering::SeqCst)
    }
}

fn serve_once(mut stream: TcpStream, inference_requests: &AtomicUsize) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut size = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
            break;
        }
        if let Some(n) = line.to_ascii_lowercase().strip_prefix("content-length:") {
            size = n.trim().parse().unwrap_or(0);
        }
    }
    let mut body = vec![0u8; size];
    if reader.read_exact(&mut body).is_err() {
        return;
    }
    let body: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(_) => return,
    };
    let questions = body["questions"].as_object().unwrap();
    if !questions.contains_key("check") {
        inference_requests.fetch_add(1, Ordering::SeqCst);
    }
    let mut answers = serde_json::Map::new();
    for (qid, q) in questions {
        let ans = match q["type"].as_str().unwrap_or("choice") {
            "noul" => json!({
                "type": "noul",
                "noul": 0.7,
                "probabilities": {"false": 0.3, "true": 0.7}
            }),
            _ => {
                let opts: Vec<&String> = q["criteria"].as_object().unwrap().keys().collect();
                let first = opts[0].clone();
                let mut probs = serde_json::Map::new();
                let rest = 0.3 / (opts.len().saturating_sub(1).max(1)) as f64;
                for (idx, key) in opts.iter().enumerate() {
                    probs.insert((*key).clone(), json!(if idx == 0 { 0.7 } else { rest }));
                }
                json!({"type": "choice", "choice": first, "probabilities": probs})
            }
        };
        answers.insert(qid.clone(), ans);
    }
    let reply = json!({
        "model": body["model"],
        "answers": answers,
        "usage": {"input_tokens": 8}
    })
    .to_string();
    let _ = write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
        reply.len()
    );
}

fn lock_mock_backend() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    native::set_backend(Backend::Mock);
    guard
}

fn dept_schema() -> BTreeMap<String, Question> {
    BTreeMap::from([(
        "dept".to_string(),
        Question::new_choice(
            "Which team handles this ticket?",
            vec!["billing".into(), "technical".into()],
        ),
    )])
}

/// Assert no `*.tmp` files remain under `dir` (recursively).
fn assert_no_tmp_files(dir: &Path) {
    fn walk(d: &Path, found: &mut Vec<PathBuf>) {
        if let Ok(entries) = std::fs::read_dir(d) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    walk(&p, found);
                } else if p.extension().is_some_and(|e| e == "tmp") {
                    found.push(p);
                }
            }
        }
    }
    let mut found = Vec::new();
    walk(dir, &mut found);
    assert!(
        found.is_empty(),
        "Stray temporary files left behind: {found:?}"
    );
}

/// Prove that writing `path` replaced its inode atomically (temp file + rename) rather than
/// truncating and overwriting the file in place: a hard link created before the write still holds
/// the pre-write sentinel bytes after the write completes.
#[cfg(unix)]
fn check_atomic_replacement(path: &Path, action: impl FnOnce()) {
    let sentinel = "ATOMIC_SENTINEL_BEFORE_WRITE\n";
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(path, sentinel).unwrap();
    let link = path.with_extension("hardlink_sentinel");
    let _ = std::fs::remove_file(&link);
    std::fs::hard_link(path, &link).unwrap();

    action();

    let preserved = std::fs::read_to_string(&link).unwrap();
    let _ = std::fs::remove_file(&link);
    assert_eq!(
        preserved,
        sentinel,
        "{} was modified in place (hard link overwritten instead of atomic temp+rename)",
        path.display()
    );
    let after = std::fs::read(path).unwrap();
    assert_ne!(
        after.as_slice(),
        sentinel.as_bytes(),
        "{} was not updated by action",
        path.display()
    );
}

// ============================================================================
// 1. `calibrate --chunk-strategy`
// ============================================================================

#[test]
fn calibrate_cli_accepts_chunk_strategy_and_scores_tail_of_long_text() {
    let dir = TempDir::new("cal_chunk");
    let schema = json!({
        "dept": {
            "type": "choice",
            "instructions": "Which team handles this ticket?",
            "criteria": {
                "billing": "invoice payment billing refund charge",
                "technical": "bug error crash outage server"
            }
        }
    });
    dir.write("schema.json", &schema.to_string());

    // Long neutral prefix (> 512 token window of `english`) followed by the signal at the tail.
    let padding = "neutral preamble filler token ".repeat(220);
    let rows: Vec<Value> = (0..8)
        .map(|i| {
            let (tail, label) = if i % 2 == 0 {
                ("invoice payment billing refund charge", "billing")
            } else {
                ("bug error crash outage server", "technical")
            };
            json!({
                "id": format!("long_{i}"),
                "text": format!("{padding} {tail}"),
                "dept": label
            })
        })
        .collect();
    dir.write_jsonl("val.jsonl", &rows);

    let run_cal = |strategy: &str, out_cfg: &str| -> Value {
        let out = run_bin(
            dir.path(),
            &[
                "calibrate",
                "--val-data",
                "val.jsonl",
                "--schema",
                "schema.json",
                "-c",
                "english",
                "--chunk-strategy",
                strategy,
                "--min-bucket-samples",
                "2",
                "--export-config",
                out_cfg,
                "--json",
            ],
            &[],
        );
        let (stdout, _) = assert_ok(&out, &format!("calibrate --chunk-strategy {strategy}"));
        serde_json::from_str(&stdout).unwrap()
    };

    let trunc = run_cal("truncate-prefix", "cal_trunc.json");
    let head_tail = run_cal("head-tail", "cal_ht.json");
    let sliding = run_cal("sliding-window", "cal_sw.json");

    let nll_of = |rep: &Value| rep["buckets"][0]["raw_nll"].as_f64().unwrap();
    let nll_trunc = nll_of(&trunc);
    let nll_ht = nll_of(&head_tail);
    let nll_sw = nll_of(&sliding);

    assert!(
        nll_ht < nll_trunc - 0.05,
        "head-tail should read the tail signal and achieve much lower raw_nll than truncate-prefix \
         (head-tail={nll_ht:.4}, truncate-prefix={nll_trunc:.4})"
    );
    assert!(
        nll_sw < nll_trunc - 0.05,
        "sliding-window should read the tail signal and achieve much lower raw_nll than truncate-prefix \
         (sliding-window={nll_sw:.4}, truncate-prefix={nll_trunc:.4})"
    );

    // Invalid strategy fails cleanly.
    let bad = run_bin(
        dir.path(),
        &[
            "calibrate",
            "--val-data",
            "val.jsonl",
            "--schema",
            "schema.json",
            "--chunk-strategy",
            "not-a-strategy",
        ],
        &[],
    );
    assert!(!bad.status.success());

    // Remote model + non-default --chunk-strategy is refused before asking the server.
    let remote = MockRemote::start();
    let remote_spec = format!("{}|m", remote.url);
    let out = run_bin(
        dir.path(),
        &[
            "calibrate",
            "--val-data",
            "val.jsonl",
            "--schema",
            "schema.json",
            "-c",
            &remote_spec,
            "--chunk-strategy",
            "head-tail",
        ],
        &[],
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success() && stderr.contains("words and cuts the input itself"),
        "expected remote chunk-strategy refusal, got: {stderr}"
    );
    assert_eq!(remote.asked(), 0, "no calibration texts should hit server");
}

// ============================================================================
// 2A. Leakage-group deduplication in `defer fit`
// ============================================================================

#[test]
fn defer_fit_deduplicates_leakage_groups() {
    let _guard = lock_mock_backend();
    let questions = dept_schema();
    let classifier = LayaClassifier::with_checkpoint(Checkpoint::English);

    let make_item = |id: String, case_idx: usize, wording_idx: usize| {
        let (text, label) = if case_idx % 2 == 0 {
            (
                format!(
                    "Invoice payment billing refund charge duplicate debit #{case_idx} v{wording_idx}"
                ),
                "billing",
            )
        } else {
            (
                format!(
                    "Server crash bug error outage exception failure #{case_idx} v{wording_idx}"
                ),
                "technical",
            )
        };
        DataItem::new(id, json!({"text": text}), "test")
            .with_ground_truth(BTreeMap::from([("dept".to_string(), json!(label))]))
            .with_metadata(BTreeMap::from([(
                "leakage_group_id".to_string(),
                json!(format!("case_{case_idx}")),
            )]))
    };

    // 15 independent cases (all confident & correct under mock): at target=0.85, conf=0.95,
    // alpha=0.05/20=0.0025 -> Clopper-Pearson lower bound for 15/15 is 0.0025^(1/15) ~= 0.671 < 0.85.
    let unique_items: Vec<DataItem> = (0..15).map(|i| make_item(format!("u_{i}"), i, 0)).collect();
    // Same 15 cases duplicated across 5 wordings each (75 rows total, 15 leakage_group_ids).
    // Without group deduplication, 75/75 yields 0.0025^(1/75) ~= 0.923 >= 0.85 (false certification!).
    let dup_items: Vec<DataItem> = (0..15)
        .flat_map(|i| (0..5).map(move |w| make_item(format!("d_{i}_{w}"), i, w)))
        .collect();

    let fit_unique =
        CascadeRouter::fit(&unique_items, &questions, &classifier, 0.85, 0.95, 0.005).unwrap();
    let fit_dup =
        CascadeRouter::fit(&dup_items, &questions, &classifier, 0.85, 0.95, 0.005).unwrap();

    assert!(
        fit_unique.policy.is_none(),
        "15 cases cannot certify 85% at 95% confidence"
    );
    assert!(
        fit_dup.policy.is_none(),
        "duplicating 15 cases across 5 wordings must NOT certify 85% accuracy (got {:?})",
        fit_dup.policy
    );
    assert_eq!(fit_unique.labelled_groups, None);
    assert_eq!(fit_dup.labelled_items, 75);
    assert_eq!(fit_dup.labelled_groups, Some(15));

    for (pu, pd) in fit_unique.points.iter().zip(&fit_dup.points) {
        assert!(
            (pu.accuracy_lower_bound - pd.accuracy_lower_bound).abs() < 1e-9,
            "threshold {}: duplicated wordings inflated lower bound from {} to {}",
            pu.threshold,
            pu.accuracy_lower_bound,
            pd.accuracy_lower_bound
        );
        assert!(
            (pu.coverage - pd.coverage).abs() < 1e-9,
            "threshold {}: coverage differed ({} vs {})",
            pu.threshold,
            pu.coverage,
            pd.coverage
        );
    }

    // Unbalanced group sizes: 5 wordings of 1 correct case + 1 wording of 1 wrong case.
    // Group-weighted kept accuracy must be 0.50 (1 right group, 1 wrong group), not 5/6 = 0.833.
    let mut unbalanced: Vec<DataItem> =
        (0..5).map(|w| make_item(format!("ok_{w}"), 0, w)).collect();
    // Wrongly labelled item (billing text labelled technical) in its own group.
    unbalanced.push(
        DataItem::new(
            "bad_0",
            json!({"text": "Invoice payment billing refund charge duplicate debit"}),
            "test",
        )
        .with_ground_truth(BTreeMap::from([("dept".to_string(), json!("technical"))]))
        .with_metadata(BTreeMap::from([(
            "leakage_group_id".to_string(),
            json!("case_bad"),
        )])),
    );
    let fit_unbal =
        CascadeRouter::fit(&unbalanced, &questions, &classifier, 0.50, 0.95, 0.005).unwrap();
    let at_one = fit_unbal.points.last().unwrap();
    assert!(
        (at_one.kept_accuracy.unwrap() - 0.5).abs() < 1e-9,
        "1 right group (5 wordings) + 1 wrong group (1 wording) must have kept_accuracy=0.5, got {:?}",
        at_one.kept_accuracy
    );

    // CLI check: stale warning ("counts each item as independent") must be gone.
    let dir = TempDir::new("defer_cli");
    dir.write("schema.json", &serde_json::to_string(&questions).unwrap());
    let rows: Vec<Value> = dup_items
        .iter()
        .map(|it| serde_json::to_value(it).unwrap())
        .collect();
    dir.write_jsonl("cal.jsonl", &rows);
    let out = run_bin(
        dir.path(),
        &[
            "defer",
            "fit",
            "-v",
            "cal.jsonl",
            "-s",
            "schema.json",
            "--target-accuracy",
            "0.01",
            "--json",
        ],
        &[],
    );
    let (_, stderr) = assert_ok(&out, "defer fit CLI");
    assert!(
        !stderr.contains("counts each item as independent"),
        "stale warning still printed: {stderr}"
    );
}

// ============================================================================
// 2B. Leakage-group deduplication in `conformal eval`
// ============================================================================

#[test]
fn conformal_eval_deduplicates_leakage_groups() {
    let _guard = lock_mock_backend();
    let questions = dept_schema();
    let classifier = LayaClassifier::with_checkpoint(Checkpoint::English);

    let cal_items: Vec<DataItem> = (0..24)
        .map(|i| {
            let (text, label) = if i % 2 == 0 {
                (
                    format!("Invoice charge billing refund payment cal_{i}"),
                    "billing",
                )
            } else {
                (
                    format!("Crash bug error server outage failure cal_{i}"),
                    "technical",
                )
            };
            DataItem::new(format!("c_{i}"), json!({"text": text}), "cal")
                .with_ground_truth(BTreeMap::from([("dept".to_string(), json!(label))]))
        })
        .collect();
    let profile = ConformalProfile::fit(&classifier, &cal_items, &questions, 0.2).unwrap();

    // 10 distinct test cases (8 right, 2 wrong -> 80% coverage on singleton sets).
    let make_test = |id: String, case_idx: usize, wording_idx: usize| {
        let (text, true_label) = if case_idx % 2 == 0 {
            (
                format!("Invoice payment billing refund charge test_{case_idx}_w{wording_idx}"),
                "billing",
            )
        } else {
            (
                format!("Server crash bug error outage failure test_{case_idx}_w{wording_idx}"),
                "technical",
            )
        };
        // Flip label on cases 8 and 9 so coverage is strictly between 0 and 1 (makes Wilson CI clear).
        let label = if case_idx >= 8 {
            if true_label == "billing" {
                "technical"
            } else {
                "billing"
            }
        } else {
            true_label
        };
        DataItem::new(id, json!({"text": text}), "test")
            .with_ground_truth(BTreeMap::from([("dept".to_string(), json!(label))]))
            .with_metadata(BTreeMap::from([(
                "leakage_group_id".to_string(),
                json!(format!("tcase_{case_idx}")),
            )]))
    };

    let unique_test: Vec<DataItem> = (0..10)
        .map(|i| make_test(format!("tu_{i}"), i, 0))
        .collect();
    let dup_test: Vec<DataItem> = (0..10)
        .flat_map(|i| (0..5).map(move |w| make_test(format!("td_{i}_{w}"), i, w)))
        .collect();

    let eval_unique = profile
        .evaluate(&classifier, &unique_test, &questions)
        .unwrap();
    let eval_dup = profile
        .evaluate(&classifier, &dup_test, &questions)
        .unwrap();

    let ru = &eval_unique.questions["dept"];
    let rd = &eval_dup.questions["dept"];
    assert_eq!(ru.labelled_groups, None);
    assert_eq!(rd.labelled_items, 50);
    assert_eq!(rd.labelled_groups, Some(10));
    assert!(
        (ru.coverage.unwrap() - rd.coverage.unwrap()).abs() < 1e-9,
        "coverage changed on 5x duplication: {:?} vs {:?}",
        ru.coverage,
        rd.coverage
    );
    let ci_u = ru.coverage_ci95.unwrap();
    let ci_d = rd.coverage_ci95.unwrap();
    assert!(
        (ci_u[0] - ci_d[0]).abs() < 1e-9 && (ci_u[1] - ci_d[1]).abs() < 1e-9,
        "duplicating each test case 5x narrowed the Wilson CI from {ci_u:?} to {ci_d:?}"
    );

    // Unbalanced test: 5 wordings of 1 covered case + 1 wording of 1 missed case.
    let mut unbalanced: Vec<DataItem> = (0..5)
        .map(|w| make_test(format!("cov_{w}"), 0, w))
        .collect();
    unbalanced.push(make_test("miss_0".into(), 8, 0));
    let eval_unbal = profile
        .evaluate(&classifier, &unbalanced, &questions)
        .unwrap();
    let r_unbal = &eval_unbal.questions["dept"];
    assert!(
        (r_unbal.coverage.unwrap() - 0.5).abs() < 1e-9,
        "1 covered group (5 wordings) + 1 missed group (1 wording) must have coverage=0.5, got {:?}",
        r_unbal.coverage
    );
}

// ============================================================================
// 3. Atomic writes (temp file + rename, no stray .tmp files)
// ============================================================================

#[cfg(unix)]
#[test]
fn atomic_writes_replace_inodes_and_leave_no_tmp_files() {
    let dir = TempDir::new("atomic");
    let schema = json!({
        "dept": {
            "type": "choice",
            "instructions": "Which team handles this ticket?",
            "criteria": {
                "billing": "invoice payment billing refund charge",
                "technical": "bug error crash outage server"
            }
        }
    });
    dir.write("schema.json", &schema.to_string());

    let make_rows = |prefix: &str, n: usize| -> Vec<Value> {
        (0..n)
            .map(|i| {
                let (text, label) = if i % 2 == 0 {
                    (
                        format!("Invoice payment billing refund charge {prefix}_{i}"),
                        "billing",
                    )
                } else {
                    (
                        format!("Bug error crash outage server {prefix}_{i}"),
                        "technical",
                    )
                };
                json!({
                    "id": format!("{prefix}_{i}"),
                    "state": {"text": text},
                    "ground_truth": {"dept": label},
                    "source_uri": prefix
                })
            })
            .collect()
    };
    dir.write_jsonl("splits/train.jsonl", &make_rows("tr", 12));
    dir.write_jsonl("splits/val.jsonl", &make_rows("va", 12));
    dir.write_jsonl("splits/cal.jsonl", &make_rows("ca", 12));
    dir.write_jsonl("splits/test.jsonl", &make_rows("te", 4));
    dir.write_jsonl(
        "pool.jsonl",
        &[
            json!({"id": "p1", "state": {"text": "Hello can someone check my account status please"}, "source_uri": "pool"}),
            json!({"id": "p2", "state": {"text": "My dashboard shows a strange banner message today"}, "source_uri": "pool"}),
        ],
    );

    // 3a. `climb init` (src/engine/climb.rs:762)
    let plan_path = dir.path().join("plan.json");
    check_atomic_replacement(&plan_path, || {
        let out = run_bin(
            dir.path(),
            &[
                "climb",
                "init",
                "--split-dir",
                "splits",
                "--schema",
                "schema.json",
                "--candidate",
                "eurobert",
                "--out",
                "plan.json",
                "--force",
            ],
            &[],
        );
        assert_ok(&out, "climb init");
    });

    // 3b. `climb run` ensemble file (src/engine/climb.rs:1749)
    let ens_plan = json!({
        "version": 1,
        "split_dir": "splits",
        "schema": "schema.json",
        "ledger": "runs/ledger.jsonl",
        "objective": "accuracy",
        "stages": [
            {
                "name": "stock",
                "candidates": [
                    {"id": "eng", "eval": "english"},
                    {"id": "multi", "eval": "multilingual"}
                ]
            },
            {
                "name": "ens",
                "ensemble_top_k": 2
            }
        ]
    });
    dir.write("ens_plan.json", &ens_plan.to_string());
    let out = run_bin(
        dir.path(),
        &["climb", "run", "--plan", "ens_plan.json"],
        &[],
    );
    assert_ok(&out, "climb run initial");
    // Locate the ensemble file written inside `runs/climb/`, hard-link it, drop its ledger line,
    // and re-run `climb run` to prove the ensemble file is replaced atomically.
    let climb_dir = dir.path().join("runs/climb");
    let ens_file = std::fs::read_dir(&climb_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|e| e == "json"))
        .expect("climb run must write an ensemble JSON file");
    // Keep only the stock candidate records in the ledger so ensemble_top2 runs again.
    let ledger_path = dir.path().join("runs/ledger.jsonl");
    let kept_lines: String = std::fs::read_to_string(&ledger_path)
        .unwrap()
        .lines()
        .filter(|l| !l.contains("ensemble_top2"))
        .map(|l| format!("{l}\n"))
        .collect();
    std::fs::write(&ledger_path, kept_lines).unwrap();
    check_atomic_replacement(&ens_file, || {
        let out = run_bin(
            dir.path(),
            &["climb", "run", "--plan", "ens_plan.json", "--resume"],
            &[],
        );
        assert_ok(&out, "climb run ensemble rewrite");
    });

    // 3c. `teacher select` queue + summary (src/teacher/select.rs:277, 289)
    let queue_path = dir.path().join("teacher/queue.jsonl");
    let queue_summary = queue_path.with_extension("summary.json");
    check_atomic_replacement(&queue_path, || {
        check_atomic_replacement(&queue_summary, || {
            let out = run_bin(
                dir.path(),
                &[
                    "teacher",
                    "select",
                    "--unlabeled",
                    "pool.jsonl",
                    "--split-dir",
                    "splits",
                    "--schema",
                    "schema.json",
                    "--output",
                    "teacher/queue.jsonl",
                ],
                &[],
            );
            assert_ok(&out, "teacher select");
        });
    });

    // 3d. `teacher label` output + rejected + summary + audit cache (src/teacher/label.rs:429,431,432,605)
    let python_ok = Command::new("python3")
        .arg("-c")
        .arg("import sys")
        .status()
        .is_ok_and(|s| s.success());
    if python_ok {
        dir.write(
            "mock_teacher.py",
            r#"import json, sys
for line in sys.stdin:
    q = json.loads(line)
    txt = q["state"]["text"].lower()
    lbl = "billing" if "billing" in txt or "invoice" in txt else "technical"
    print(json.dumps({"id": q["id"], "ground_truth": {"dept": lbl}, "cost_usd": 0.01}), flush=True)
"#,
        );
        let labeled_path = dir.path().join("teacher/labeled.jsonl");
        let rejected_path = labeled_path.with_extension("rejected.jsonl");
        let summary_path = labeled_path.with_extension("summary.json");
        // First run to discover audit cache filename, then verify atomic rewrite on all 4 files.
        let out = run_bin(
            dir.path(),
            &[
                "teacher",
                "label",
                "--queue",
                "teacher/queue.jsonl",
                "--schema",
                "schema.json",
                "--teacher-cmd",
                "python3 mock_teacher.py",
                "--audit-val",
                "splits/val.jsonl",
                "--audit-val-sample",
                "4",
                "--min-teacher-val-acc",
                "0.5",
                "--output",
                "teacher/labeled.jsonl",
            ],
            &[],
        );
        assert_ok(&out, "teacher label initial");
        let audit_dir = dir.path().join("runs/teacher/audit");
        let audit_cache = std::fs::read_dir(&audit_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|e| e == "json"))
            .expect("audit cache file should exist");
        // Remove journals so re-running rewrites the audit cache + output/rejected/summary.
        let _ = std::fs::remove_file(labeled_path.with_extension("answers.jsonl"));
        let _ = std::fs::remove_file(labeled_path.with_extension("audit_answers.jsonl"));
        check_atomic_replacement(&labeled_path, || {
            check_atomic_replacement(&rejected_path, || {
                check_atomic_replacement(&summary_path, || {
                    check_atomic_replacement(&audit_cache, || {
                        let out = run_bin(
                            dir.path(),
                            &[
                                "teacher",
                                "label",
                                "--queue",
                                "teacher/queue.jsonl",
                                "--schema",
                                "schema.json",
                                "--teacher-cmd",
                                "python3 mock_teacher.py",
                                "--audit-val",
                                "splits/val.jsonl",
                                "--audit-val-sample",
                                "4",
                                "--min-teacher-val-acc",
                                "0.5",
                                "--output",
                                "teacher/labeled.jsonl",
                            ],
                            &[],
                        );
                        assert_ok(&out, "teacher label rewrite");
                    });
                });
            });
        });
    }

    // 3e & 3f need local encoder weights (embeddings for `probe fit` / `teacher round --tier 1`).
    // Use `minilm-nli` (22M) so this finishes in a few seconds; skip cleanly when absent
    // (weightless CI). Unit tests in `probe/cache.rs` and `teacher/round.rs` also cover those
    // atomic writers without weights.
    let models_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models");
    let has_minilm_weights = models_dir.join("minilm-nli/model.safetensors").exists();
    if has_minilm_weights {
        let models_env = [
            ("LEMMATA_MODELS_DIR", models_dir.to_str().unwrap()),
            ("LEMMATA_BACKEND", "native"),
        ];

        // 3e. `probe fit --embedding-cache` (src/engine/probe/cache.rs:117-118)
        let emb_path = dir.path().join("probe/emb.safetensors");
        let idx_path = emb_path.with_extension("index.json");
        let out = run_bin(
            dir.path(),
            &[
                "probe",
                "fit",
                "-c",
                "minilm-nli",
                "--data",
                "splits/train.jsonl",
                "--schema",
                "schema.json",
                "--embedding-cache",
                "probe/emb.safetensors",
                "-o",
                "probe/bundle.json",
            ],
            &models_env,
        );
        assert_ok(&out, "probe fit initial");
        // Fit on val.jsonl (new items -> triggers embedding cache save!).
        check_atomic_replacement(&emb_path, || {
            check_atomic_replacement(&idx_path, || {
                let out = run_bin(
                    dir.path(),
                    &[
                        "probe",
                        "fit",
                        "-c",
                        "minilm-nli",
                        "--data",
                        "splits/val.jsonl",
                        "--schema",
                        "schema.json",
                        "--embedding-cache",
                        "probe/emb.safetensors",
                        "-o",
                        "probe/bundle2.json",
                    ],
                    &models_env,
                );
                assert_ok(&out, "probe fit cache update");
            });
        });

        // 3f. `teacher round` answered_before.jsonl, teacher_rows.jsonl, train_merged.jsonl
        if python_ok {
            dir.write_jsonl(
                "round_pool.jsonl",
                &[
                    json!({"id": "rp1", "state": {"text": "Hello could someone inspect my billing statement"}, "source_uri": "pool"}),
                    json!({"id": "rp2", "state": {"text": "My dashboard throws a weird timeout today"}, "source_uri": "pool"}),
                    json!({"id": "rp3", "state": {"text": "Can I get a receipt copy for last month"}, "source_uri": "pool"}),
                    json!({"id": "rp4", "state": {"text": "The export spinner never finishes loading"}, "source_uri": "pool"}),
                ],
            );
            // Round 1
            let out = run_bin(
                dir.path(),
                &[
                    "teacher",
                    "round",
                    "-c",
                    "minilm-nli",
                    "--unlabeled",
                    "round_pool.jsonl",
                    "--split-dir",
                    "splits",
                    "--schema",
                    "schema.json",
                    "--teacher-cmd",
                    "python3 mock_teacher.py",
                    "--tier",
                    "1",
                    "--rounds",
                    "1",
                    "--max-queries-per-round",
                    "2",
                    "--out",
                    "runs/round_test",
                    "--no-ledger",
                ],
                &models_env,
            );
            assert_ok(&out, "teacher round 1");

            // Pre-seed round_2 files so running round 2 replaces them atomically.
            let r2 = dir.path().join("runs/round_test/round_2");
            let answered_before = r2.join("answered_before.jsonl");
            let teacher_rows = r2.join("teacher_rows.jsonl");
            let train_merged = r2.join("train_merged.jsonl");
            check_atomic_replacement(&answered_before, || {
                check_atomic_replacement(&teacher_rows, || {
                    check_atomic_replacement(&train_merged, || {
                        let out = run_bin(
                            dir.path(),
                            &[
                                "teacher",
                                "round",
                                "-c",
                                "minilm-nli",
                                "--unlabeled",
                                "round_pool.jsonl",
                                "--split-dir",
                                "splits",
                                "--schema",
                                "schema.json",
                                "--teacher-cmd",
                                "python3 mock_teacher.py",
                                "--tier",
                                "1",
                                "--rounds",
                                "2",
                                "--max-queries-per-round",
                                "2",
                                "--out",
                                "runs/round_test",
                                "--no-ledger",
                            ],
                            &models_env,
                        );
                        assert_ok(&out, "teacher round 2");
                    });
                });
            });
        }
    }

    assert_no_tmp_files(dir.path());
}

#[cfg(unix)]
#[test]
fn atomic_write_preserves_existing_file_on_write_failure() {
    use std::os::unix::fs::PermissionsExt;

    let dir = TempDir::new("atomic_fail");
    let locked = dir.path().join("readonly");
    std::fs::create_dir_all(&locked).unwrap();
    let target = locked.join("plan.json");
    let original = "{\"name\": \"keep-me\"}\n";
    std::fs::write(&target, original).unwrap();
    // Make directory read-only so creating a temp file next to `target` fails, while the file
    // itself remains writable (so an in-place `std::fs::write` WOULD have succeeded/clobbered it!).
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o555)).unwrap();
    // Skip if running as root (CAP_DAC_OVERRIDE ignores 0o555).
    if std::fs::File::create(locked.join("perm_probe")).is_ok() {
        let _ = std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755));
        return;
    }

    let schema = json!({
        "dept": {
            "type": "choice",
            "instructions": "Which team?",
            "criteria": {"billing": "invoices", "technical": "bugs"}
        }
    });
    dir.write("schema.json", &schema.to_string());
    dir.write_jsonl(
        "splits/train.jsonl",
        &[json!({"id": "t1", "state": {"text": "invoice"}, "ground_truth": {"dept": "billing"}, "source_uri": "tr"})],
    );
    dir.write_jsonl(
        "splits/val.jsonl",
        &[json!({"id": "v1", "state": {"text": "invoice"}, "ground_truth": {"dept": "billing"}, "source_uri": "va"})],
    );

    let out = run_bin(
        dir.path(),
        &[
            "climb",
            "init",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "--candidate",
            "eurobert",
            "--out",
            "readonly/plan.json",
            "--force",
        ],
        &[],
    );
    // Restore permissions before assertions so TempDir Drop can clean up.
    let _ = std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755));

    assert!(
        !out.status.success(),
        "atomic write into read-only directory must fail instead of overwriting in place"
    );
    assert_eq!(
        std::fs::read_to_string(&target).unwrap(),
        original,
        "existing file must stay intact when atomic temp creation fails"
    );
    assert_no_tmp_files(dir.path());
}

// ============================================================================
// 4A. `compare` without `--paired` asks stock models for label sets
// ============================================================================

#[test]
fn compare_arena_asks_stock_models_for_label_sets_when_gold_labels_are_sets() {
    let _guard = lock_mock_backend();
    let questions = BTreeMap::from([(
        "tags".to_string(),
        Question {
            qtype: QuestionType::Choice,
            instructions: "Which topics does the message mention?".into(),
            criteria: Some(json!({
                "billing": "invoice, charge, or refund",
                "bug": "error or crash",
                "access": "login or password",
                "churn": "cancel or leave"
            })),
            hypothesis_template: None,
            allow_abstain: false,
        },
    )]);
    // Every gold label is a 2-label set (or empty set). A model asked for ONE label gets 0.0
    // exact-match accuracy and `brier_score = None` (single-label distribution cannot score a
    // label set). Asked for label sets (`multi_label = true`), it predicts sets (`brier_score =
    // Some`, `ece = None`) and matches multi-label targets.
    let items: Vec<DataItem> = [
        (
            "m1",
            "Refund the invoice and fix the crash. There is no login trouble, and we do not leave.",
            vec!["billing", "bug"],
        ),
        (
            "m2",
            "We cancel because of the price and invoice charge. There is no crash, and no login trouble.",
            vec!["billing", "churn"],
        ),
        (
            "m3",
            "My password does not work and the app crashes. There is no charge, and we do not leave.",
            vec!["access", "bug"],
        ),
        (
            "m4",
            "I like the new look. There is no crash, no login trouble, no charge, and we do not leave.",
            vec![],
        ),
    ]
    .into_iter()
    .map(|(id, text, tags)| {
        DataItem::new(id, json!({"text": text}), "test")
            .with_ground_truth(BTreeMap::from([("tags".to_string(), json!(tags))]))
    })
    .collect();

    let specs = vec![
        ModelSpec::from_checkpoint(Checkpoint::English),
        ModelSpec::from_checkpoint(Checkpoint::Multilingual),
    ];
    let report =
        ExperimentRunner::run_arena(&items, &questions, &specs, 5, None, None, None).unwrap();

    for entry in &report.models {
        assert_eq!(
            entry.ece, None,
            "stock model {} should run in multi-label set mode (ece = None) when gold labels are sets, got {:?}",
            entry.checkpoint, entry.ece
        );
        assert!(
            entry.brier_score.is_some(),
            "stock model {} in multi-label set mode must report multi-label brier_score (was None in single-label mode): {:?}",
            entry.checkpoint,
            entry
        );
    }
    assert!(
        report
            .models
            .iter()
            .any(|m| m.accuracy.is_some_and(|a| a > 0.0)),
        "at least one stock model should match multi-label sets instead of scoring 0.0: {:?}",
        report.models
    );

    // Single-label gold data must keep single-label mode (ece.is_some()).
    let single_items: Vec<DataItem> = [
        ("s1", "Invoice payment billing refund charge", "billing"),
        ("s2", "Server crash bug error outage", "bug"),
    ]
    .into_iter()
    .map(|(id, text, tag)| {
        DataItem::new(id, json!({"text": text}), "test")
            .with_ground_truth(BTreeMap::from([("tags".to_string(), json!(tag))]))
    })
    .collect();
    let single_report =
        ExperimentRunner::run_arena(&single_items, &questions, &specs, 5, None, None, None)
            .unwrap();
    for entry in &single_report.models {
        assert!(
            entry.ece.is_some(),
            "single-label gold data should stay in single-label mode (ece.is_some())"
        );
    }
}

// ============================================================================
// 4B. `compare` local + remote + `--chunk-strategy` refuses BEFORE scoring local
// ============================================================================

#[test]
fn compare_refuses_local_and_remote_with_chunk_strategy_before_scoring_local() {
    let dir = TempDir::new("cmp_remote");
    let empty_models = dir.path().join("empty_models");
    std::fs::create_dir_all(&empty_models).unwrap();
    let schema = json!({
        "dept": {
            "type": "choice",
            "instructions": "Which team?",
            "criteria": {"billing": "invoices", "technical": "bugs"}
        }
    });
    dir.write("schema.json", &schema.to_string());
    dir.write_jsonl(
        "test.jsonl",
        &[
            json!({"id": "t1", "text": "Invoice payment billing", "dept": "billing"}),
            json!({"id": "t2", "text": "Server crash error", "dept": "technical"}),
        ],
    );

    let remote = MockRemote::start();
    let checkpoints = format!("english,{}|m", remote.url);
    let remote_cand = format!("{}|m", remote.url);
    let empty_models_str = empty_models.to_str().unwrap();

    // With LEMMATA_BACKEND=native and an empty models dir, attempting to score `english` fails
    // immediately with a missing-weights error. Refusing BEFORE scoring `english` must fail with
    // "words and cuts the input itself" instead!
    let arena_out = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .current_dir(dir.path())
        .env("LEMMATA_BACKEND", "native")
        .env("LEMMATA_MODELS_DIR", empty_models_str)
        .env("LEMMATA_CACHE_DIR", dir.path().join("cache"))
        .args([
            "compare",
            "-c",
            &checkpoints,
            "--chunk-strategy",
            "head-tail",
            "-f",
            "test.jsonl",
            "-s",
            "schema.json",
        ])
        .output()
        .unwrap();
    let arena_err = String::from_utf8_lossy(&arena_out.stderr);
    assert!(
        !arena_out.status.success() && arena_err.contains("words and cuts the input itself"),
        "compare (arena) should refuse --chunk-strategy on remote BEFORE scoring local english; got:\n{arena_err}"
    );
    assert_eq!(remote.asked(), 0, "no scoring requests should hit server");

    // Same check for `compare --paired` with local --base and remote --candidate.
    let paired_out = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .current_dir(dir.path())
        .env("LEMMATA_BACKEND", "native")
        .env("LEMMATA_MODELS_DIR", empty_models_str)
        .env("LEMMATA_CACHE_DIR", dir.path().join("cache"))
        .args([
            "compare",
            "--paired",
            "--base",
            "english",
            "--candidate",
            &remote_cand,
            "--chunk-strategy",
            "head-tail",
            "-f",
            "test.jsonl",
            "-s",
            "schema.json",
        ])
        .output()
        .unwrap();
    let paired_err = String::from_utf8_lossy(&paired_out.stderr);
    assert!(
        !paired_out.status.success() && paired_err.contains("words and cuts the input itself"),
        "compare --paired should refuse --chunk-strategy on remote BEFORE scoring local base; got:\n{paired_err}"
    );
    assert_eq!(remote.asked(), 0, "no scoring requests should hit server");
}

// ============================================================================
// 4C. `schema infer` ignores `"N/A"` placeholders
// ============================================================================

#[test]
fn schema_infer_ignores_na_placeholders() {
    let dir = TempDir::new("infer_na");
    let csv = "\
text,dept,urgent,severity,only_one,tone
Invoice payment refund,billing,yes,2,active,none
Server crash outage,technical,no,1,active,mild
Card charge failed,N/A,N/A,N/A,N/A,severe
Login broken again,n/a, n/a ,n/a,active,mild
Duplicate invoice fee, N/A ,yes,0,N/A,none
Database timeout bug,null,no,2,active,severe
Receipt copy needed,NaN,yes,1,active,none
";
    let path = dir.write("rows.csv", csv);

    let inferred = SchemaSynthesizer::new(Checkpoint::English)
        .with_text_col("text")
        .infer_from_file(&path)
        .unwrap();

    // 1. Choice column `dept` must NOT contain "n/a", "null", or "nan".
    let dept = &inferred.schema["dept"];
    assert_eq!(dept.qtype, QuestionType::Choice);
    let dept_opts: Vec<String> = dept
        .criteria
        .as_ref()
        .unwrap()
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .collect();
    assert_eq!(
        dept_opts,
        vec!["billing", "technical"],
        "N/A placeholders leaked into choice options: {dept_opts:?}"
    );
    assert!(
        !inferred.examples["dept"].contains_key("n/a"),
        "N/A leaked into examples"
    );

    // 2. Boolean column `urgent` with N/A rows must stay Noul (not 3-option Choice).
    assert_eq!(
        inferred.schema["urgent"].qtype,
        QuestionType::Noul,
        "urgent with N/A should remain Noul, got {:?}",
        inferred.schema["urgent"]
    );

    // 3. Score column `severity` with N/A rows must stay Score (not 4-option Choice).
    assert_eq!(
        inferred.schema["severity"].qtype,
        QuestionType::Score,
        "severity with N/A should remain Score, got {:?}",
        inferred.schema["severity"]
    );

    // 4. Column `only_one` with only one real label ("active") plus N/A must NOT be detected.
    assert!(
        !inferred.schema.contains_key("only_one"),
        "column with only one non-N/A value should not become a question"
    );

    // 5. Real label `"none"` must STILL be kept as a valid choice option.
    let tone_opts: Vec<String> = inferred.schema["tone"]
        .criteria
        .as_ref()
        .unwrap()
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .collect();
    assert_eq!(tone_opts, vec!["mild", "none", "severe"]);
}

// ============================================================================
// 5. `compare --paired` post-hoc deferral deduplicates `leakage_group_id`
// ============================================================================

#[test]
fn paired_eval_post_hoc_deferral_deduplicates_leakage_groups() {
    let _guard = lock_mock_backend();
    let questions = dept_schema();

    let make_cal = |id: String, case_idx: usize, wording_idx: usize| {
        let (text, label) = if case_idx % 2 == 0 {
            (
                format!("Invoice payment billing refund charge cal_{case_idx} v{wording_idx}"),
                "billing",
            )
        } else {
            (
                format!("Server crash bug error outage failure cal_{case_idx} v{wording_idx}"),
                "technical",
            )
        };
        DataItem::new(id, json!({"text": text}), "cal")
            .with_ground_truth(BTreeMap::from([("dept".to_string(), json!(label))]))
            .with_metadata(BTreeMap::from([(
                "leakage_group_id".to_string(),
                json!(format!("cal_case_{case_idx}")),
            )]))
    };

    let cal_unique: Vec<DataItem> = (0..15).map(|i| make_cal(format!("cu_{i}"), i, 0)).collect();
    // Same 15 cases duplicated across 5 wordings each (75 rows, 15 groups).
    let cal_dup: Vec<DataItem> = (0..15)
        .flat_map(|i| (0..5).map(move |w| make_cal(format!("cd_{i}_{w}"), i, w)))
        .collect();
    let test_items: Vec<DataItem> = (0..6)
        .map(|i| {
            let (text, label) = if i % 2 == 0 {
                (
                    format!("Receipt invoice duplicate payment test_{i}"),
                    "billing",
                )
            } else {
                (format!("Crash stacktrace outage bug test_{i}"), "technical")
            };
            DataItem::new(format!("t_{i}"), json!({"text": text}), "test")
                .with_ground_truth(BTreeMap::from([("dept".to_string(), json!(label))]))
        })
        .collect();

    let cfg = PairedExperimentConfig {
        bootstrap_samples: 50,
        permutations: 50,
        target_accuracy: 0.85,
        confidence: 0.95,
        warmup_runs: 0,
        ..PairedExperimentConfig::default()
    };
    let base =
        ExperimentParticipant::new("base", LayaClassifier::with_checkpoint(Checkpoint::English));
    let cand = ExperimentParticipant::new(
        "cand",
        LayaClassifier::with_checkpoint(Checkpoint::Multilingual),
    );

    let rep_unique = PairedExperimentRunner::run_paired(
        &cfg,
        &base,
        &cand,
        &test_items,
        Some(&cal_unique),
        &questions,
        None,
        None,
    )
    .unwrap();
    let rep_dup = PairedExperimentRunner::run_paired(
        &cfg,
        &base,
        &cand,
        &test_items,
        Some(&cal_dup),
        &questions,
        None,
        None,
    )
    .unwrap();

    let du_unique = rep_unique
        .primary
        .selective_risk
        .as_ref()
        .expect("selective_risk should be computed with cal split");
    let du_dup = rep_dup
        .primary
        .selective_risk
        .as_ref()
        .expect("selective_risk should be computed with cal split");

    assert_eq!(
        du_unique.base_defer_threshold, None,
        "15 unique cal cases cannot certify 85% at 95% confidence"
    );
    assert_eq!(
        du_dup.base_defer_threshold, None,
        "duplicating 15 cal cases 5x must NOT certify a base deferral threshold (got {:?})",
        du_dup.base_defer_threshold
    );
    assert_eq!(
        du_dup.candidate_defer_threshold, None,
        "duplicating 15 cal cases 5x must NOT certify a candidate deferral threshold (got {:?})",
        du_dup.candidate_defer_threshold
    );
}
