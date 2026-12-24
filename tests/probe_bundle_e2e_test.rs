//! Probe bundles over every question type, Tier 1 refresh, and `lemmata ood`.
//!
//! The tests that run a model need weights in `models/`, so they skip on CI.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use lemmata::datasource::DataItem;
use lemmata::engine::{
    ClassifierConfig, LayaClassifier, ProbeBundle, ProbeFitOptions, RefreshOptions,
    fit_probe_bundle, refresh,
};
use lemmata::model::native::{Backend, native_available, set_backend};
use lemmata::model::{Checkpoint, ChunkStrategy, ModelSpec, Question, QuestionType};
use serde_json::{Value, json};

fn temp_dir(name: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("lemmata_{name}_{}_{nanos}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn english_available() -> bool {
    let ok = native_available(Checkpoint::English);
    if !ok {
        eprintln!("skipping: english is not installed");
    }
    ok
}

fn golden() -> (std::collections::BTreeMap<String, Question>, Vec<DataItem>) {
    let questions =
        lemmata::load_questions_from_file("schema/system1_benchmark_questions.json".as_ref())
            .unwrap();
    let items = lemmata::resolve_data_source(
        "data".as_ref(),
        Some("data/system1_golden_benchmark.jsonl".as_ref()),
        false,
        None,
    )
    .unwrap()
    .read_items()
    .unwrap();
    (questions, items)
}

#[test]
fn a_bundle_probes_every_question_type_and_a_refit_embeds_only_new_items() {
    if !english_available() {
        return;
    }
    set_backend(Backend::Native);
    let (questions, items) = golden();
    let dir = temp_dir("bundle");
    let spec = ModelSpec::from_checkpoint(Checkpoint::English);
    let opts = ProbeFitOptions {
        strategy: ChunkStrategy::TruncatePrefix,
        embedding_cache: Some(dir.join("embeddings.safetensors")),
        ..ProbeFitOptions::default()
    };

    let first = fit_probe_bundle(&spec, &items[..21], &questions, &opts).unwrap();
    assert_eq!((first.embedded_new, first.embedded_cached), (21, 0));
    // The same items plus 3 new ones: only the 3 are embedded.
    let bundle = fit_probe_bundle(&spec, &items, &questions, &opts).unwrap();
    assert_eq!((bundle.embedded_new, bundle.embedded_cached), (3, 21));
    assert_eq!((bundle.gold_rows, bundle.teacher_rows), (items.len(), 0));

    let kinds: Vec<(QuestionType, Vec<String>)> = ["department", "urgency", "requires_escalation"]
        .iter()
        .map(|q| (bundle.probes[*q].qtype, bundle.probes[*q].labels.clone()))
        .collect();
    assert_eq!(kinds[0].0, QuestionType::Choice);
    assert_eq!(
        kinds[1],
        (
            QuestionType::Score,
            vec!["0".into(), "1".into(), "2".into(), "3".into()]
        )
    );
    assert_eq!(
        kinds[2],
        (QuestionType::Noul, vec!["false".into(), "true".into()])
    );
    assert!(bundle.probes["urgency"].validation_loss.is_some());
    assert!(
        bundle.probes["requires_escalation"]
            .validation_brier
            .is_some()
    );

    // Through a file, as `probe fit` writes it and `--probe` reads it.
    let path = dir.join("bundle.json");
    std::fs::write(&path, serde_json::to_string_pretty(&bundle).unwrap()).unwrap();
    let loaded = ProbeBundle::load(&path).unwrap();
    assert_eq!(loaded.probes.len(), 3);

    let mut cfg = ClassifierConfig::with_checkpoint(Checkpoint::English);
    cfg.chunk_strategy = ChunkStrategy::TruncatePrefix;
    cfg.probe = Some(Arc::new(loaded));
    let results = LayaClassifier::new(cfg)
        .classify_batch(&items, &questions)
        .unwrap();
    let mut correct = [0usize; 3];
    for (item, (_, res)) in items.iter().zip(&results) {
        let truth = item.ground_truth.as_ref().unwrap();
        for ans in res.answers.values() {
            let sum: f64 = ans.probabilities.values().sum();
            assert!((sum - 1.0).abs() < 2e-3, "probabilities sum to {sum}");
        }
        let dept = &res.answers["department"];
        correct[0] += usize::from(dept.choice.as_deref() == truth["department"].as_str());
        let urgency = res.answers["urgency"].score.unwrap();
        correct[1] += usize::from((urgency - truth["urgency"].as_f64().unwrap()).abs() < 0.5);
        let escalate = res.answers["requires_escalation"].noul.unwrap() >= 0.5;
        correct[2] += usize::from(Some(escalate) == truth["requires_escalation"].as_bool());
    }
    // The probes saw these items, so each beats chance (1/4, 1/4, 1/2) by far on them.
    let n = items.len();
    assert!(correct[0] * 10 >= n * 9, "department {correct:?} of {n}");
    assert!(correct[1] * 2 >= n, "urgency {correct:?} of {n}");
    assert!(
        correct[2] * 4 >= n * 3,
        "requires_escalation {correct:?} of {n}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A message about billing (`alpha`) or a technical fault (`beta`). The label names mean
/// nothing to a zero-shot model, so only a probe can learn them.
fn message(alpha: bool, i: usize, n: usize) -> String {
    const BILLING: [&str; 6] = [
        "I was charged twice for my subscription this month and need a refund of ${n}.",
        "Invoice {n} lists the wrong amount for our team plan.",
        "My card payment of ${n} was declined but the money left my account.",
        "Please send a receipt for order {n} so I can file my expenses.",
        "Why did my monthly price go up by ${n} without any notice?",
        "We were billed for {n} seats but our team only uses five.",
    ];
    const TECHNICAL: [&str; 6] = [
        "The app crashes with error code {n} whenever I open the settings page.",
        "Your API returns HTTP 500 on the /v{n}/orders endpoint since the deploy.",
        "The dashboard times out after {n} seconds and never loads the charts.",
        "After update {n} the mobile app freezes on the splash screen.",
        "Database connections fail with timeout {n} during peak load.",
        "The export job throws a null pointer exception at line {n}.",
    ];
    let templates = if alpha { BILLING } else { TECHNICAL };
    templates[i % templates.len()].replace("{n}", &n.to_string())
}

/// `count` rows per label, `topic` labelled `alpha` or `beta` (swapped when `flip`).
fn rows(split: usize, count: usize, flip: bool, teacher: bool) -> Vec<DataItem> {
    let mut out = Vec::new();
    for i in 0..count {
        for alpha in [true, false] {
            let n = 1000 * (split + 1) + 10 * i + usize::from(alpha);
            let label = if alpha != flip { "alpha" } else { "beta" };
            let id = format!("s{split}_{i}_{label}");
            let mut item =
                DataItem::new(&id, json!({"text": message(alpha, i + split, n)}), "test");
            item.ground_truth = Some([("topic".to_string(), json!(label))].into());
            if teacher {
                item.metadata = serde_json::from_value(json!({
                    "label_source": "teacher:mock:rule",
                    "teacher_round": 1,
                    "teacher_confidence": {"topic": 0.5}
                }))
                .unwrap();
            }
            out.push(item);
        }
    }
    out
}

fn write_rows(path: &Path, rows: &[DataItem]) {
    let text: String = rows
        .iter()
        .map(|r| serde_json::to_string(r).unwrap() + "\n")
        .collect();
    std::fs::write(path, text).unwrap();
}

fn topic_schema() -> std::collections::BTreeMap<String, Question> {
    serde_json::from_value(json!({
        "topic": {
            "type": "choice",
            "instructions": "Which project does this message belong to?",
            "criteria": {"alpha": "Project Alpha", "beta": "Project Beta"}
        }
    }))
    .unwrap()
}

fn splits(dir: &Path, flip: bool) {
    std::fs::create_dir_all(dir).unwrap();
    write_rows(&dir.join("train.jsonl"), &rows(0, 8, flip, false));
    write_rows(&dir.join("cal.jsonl"), &rows(1, 4, false, false));
    write_rows(&dir.join("val.jsonl"), &rows(2, 4, false, false));
}

fn refresh_options(dir: &Path, split_dir: PathBuf, teacher: Vec<PathBuf>) -> RefreshOptions {
    RefreshOptions {
        spec: ModelSpec::from_checkpoint(Checkpoint::English),
        questions: topic_schema(),
        split_dir,
        teacher_data: teacher,
        fit: ProbeFitOptions {
            strategy: ChunkStrategy::TruncatePrefix,
            embedding_cache: Some(dir.join("embeddings.safetensors")),
            ..ProbeFitOptions::default()
        },
        target_accuracy: Some(0.5),
        confidence: 0.8,
        max_val_acc_drop: 0.0,
        max_val_nll_rise: 0.0,
        out: dir.join("tier1"),
    }
}

#[test]
fn refresh_promotes_an_improving_bundle_and_rejects_a_poisoned_one() {
    if !english_available() {
        return;
    }
    set_backend(Backend::Native);
    let dir = temp_dir("refresh");
    splits(&dir.join("splits"), false);
    let teacher = dir.join("teacher.jsonl");
    write_rows(&teacher, &rows(3, 2, false, true));

    // Against the model without a probe, which cannot know what alpha and beta mean.
    let opts = refresh_options(&dir, dir.join("splits"), vec![teacher]);
    let report = refresh(&opts).unwrap();
    assert!(report.promoted, "{report:?}");
    assert_eq!((report.gold_rows, report.teacher_rows), (16, 4));
    assert_eq!((report.embedded_new, report.embedded_cached), (20, 0));
    assert!(
        report.candidate.accuracy > report.current.accuracy,
        "{report:?}"
    );
    assert!(report.candidate.questions.contains_key("topic"));
    let out = dir.join("tier1");
    let bundle_path = out.join("probe_bundle.json");
    let promoted = std::fs::read(&bundle_path).unwrap();
    assert!(
        ProbeBundle::load(&bundle_path)
            .unwrap()
            .probes
            .contains_key("topic")
    );
    let saved: Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("refresh_report.json")).unwrap())
            .unwrap();
    assert_eq!(saved["promoted"], json!(true));

    // Train rows with flipped labels: val accuracy falls, so the promoted bundle stays.
    splits(&dir.join("poisoned"), true);
    let report = refresh(&refresh_options(&dir, dir.join("poisoned"), vec![])).unwrap();
    assert!(!report.promoted, "{report:?}");
    assert!(
        report.candidate.accuracy < report.current.accuracy,
        "{report:?}"
    );
    assert_eq!((report.embedded_new, report.embedded_cached), (0, 16));
    assert_eq!(std::fs::read(&bundle_path).unwrap(), promoted);
    let saved: Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("refresh_report.json")).unwrap())
            .unwrap();
    assert_eq!(saved["promoted"], json!(false));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn refresh_refuses_teacher_rows_in_val_or_cal() {
    let dir = temp_dir("refresh_refuse");
    for split in ["val", "cal"] {
        let split_dir = dir.join(split);
        splits(&split_dir, false);
        let mut held_out = rows(5, 2, false, false);
        held_out.extend(rows(6, 1, false, true));
        write_rows(&split_dir.join(format!("{split}.jsonl")), &held_out);
        let err = refresh(&refresh_options(&dir, split_dir, vec![]))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(&format!("{split}.jsonl")) && err.contains("teacher"),
            "{err}"
        );
        assert!(!dir.join("tier1").exists());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn lemmata(args: &[&str]) -> std::process::Output {
    // On the CPU, unless LEMMATA_TEST_DEVICE names another device.
    let device = std::env::var("LEMMATA_TEST_DEVICE").unwrap_or_else(|_| "cpu".into());
    Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .env("LEMMATA_DEVICE", device)
        .env_remove("LEMMATA_BACKEND")
        .env_remove("LEMMATA_TRAJECTORY_FORMAT")
        .env_remove("LEMMATA_PREPROCESSOR")
        .args(args)
        .output()
        .expect("failed to run lemmata")
}

#[test]
fn ood_fit_then_score_flags_shifted_text_and_refuses_another_model() {
    if !english_available() {
        return;
    }
    let dir = temp_dir("ood");
    let profile = dir.join("ood.json");
    let profile_arg = profile.to_str().unwrap();
    let fit = lemmata(&[
        "ood",
        "fit",
        "-f",
        "data/system1_golden_benchmark.jsonl",
        "-s",
        "schema/system1_benchmark_questions.json",
        "-c",
        "english",
        "--question",
        "department",
        "-o",
        profile_arg,
    ]);
    assert!(
        fit.status.success(),
        "{}",
        String::from_utf8_lossy(&fit.stderr)
    );
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&profile).unwrap()).unwrap();
    assert_eq!(saved["model"], json!("convaiinnovations/laya"));
    // A SHA-256, after the version prefix if it has one.
    let sha256 = saved["fingerprint"].as_str().unwrap().rsplit(':').next();
    assert_eq!(sha256.map(str::len), Some(64));

    let score = |file: &Path, checkpoint: &str| {
        lemmata(&[
            "ood",
            "score",
            "--profile",
            profile_arg,
            "-f",
            file.to_str().unwrap(),
            "-c",
            checkpoint,
            "--format",
            "json",
        ])
    };
    let parse = |out: std::process::Output| -> Value {
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    };
    // In-distribution: support tickets like the ones the profile was fitted on.
    let in_dist = parse(score(Path::new("data/customer_support.jsonl"), "english"));
    let total = in_dist["items"].as_array().unwrap().len();
    let flagged = in_dist["ood_count"].as_u64().unwrap() as usize;
    assert!(total == 6 && flagged * 2 <= total, "{in_dist}");

    // Clearly shifted text: none of it reads like a support ticket.
    let shifted = dir.join("shifted.jsonl");
    let lines = [
        "zxqw kljpoiu 9823412 @#$%^&*!@# kjashdkh qpwoeiruty",
        "fn main() { let x: Vec<u8> = vec![0xde, 0xad, 0xbe, 0xef]; println!(\"{:?}\", x); }",
        "Preheat the oven to 220C, then knead the dough with olive oil, rosemary and sea salt.",
        "1729 3141 2718 1618 6022 9109 6626 2998 1380 8314 5772 4669",
    ];
    let text: String = lines
        .iter()
        .enumerate()
        .map(|(i, l)| json!({"id": format!("x{i}"), "text": l}).to_string() + "\n")
        .collect();
    std::fs::write(&shifted, text).unwrap();
    let out = parse(score(&shifted, "english"));
    assert_eq!(out["ood_count"], json!(lines.len()), "{out}");

    // Energies depend on the model's logits: another model's profile is refused.
    let other = score(&shifted, "multilingual");
    assert!(!other.status.success());
    let err = String::from_utf8_lossy(&other.stderr);
    assert!(err.contains("convaiinnovations/laya"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}
