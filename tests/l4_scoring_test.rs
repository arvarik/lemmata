//! Tests for package L4:
//! - Parallel deterministic `compare --paired` statistics (`aurc`, `e_aurc`, `ace`, `ece`,
//!   `macro_f1`, `weighted_f1`, `micro_f1`, `nll`, `brier`, per-question & per-label deltas,
//!   unequal leakage groups, probability ties, and large-N speed/determinism).
//! - Live stderr `ScoringProgress` rendering (progress counts, `/s` rate, ETA, clear-on-finish,
//!   `LEMMATA_NO_PROGRESS` suppression) and clean CLI stdout under JSON/CSV/JSONL/text.
//! - Native batched GPU/CPU numerical parity (`<= 1e-4` vs single-row across installed checkpoints).

use std::collections::BTreeMap;
use std::io;
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex};

use indicatif::{ProgressDrawTarget, TermLike};
use lemmata::datasource::DataItem;
use lemmata::engine::classifier::ScoringProgress;
use lemmata::engine::{
    CalibrationMode, ClassifierConfig, ExperimentParticipant, LayaClassifier,
    PairedExperimentConfig, PairedExperimentRunner,
};
use lemmata::model::native::{
    Backend, DEFAULT_BATCH_SIZE, DEFAULT_CUDA_BATCH_SIZE, batch_size, native_available,
    set_backend, set_batch_size,
};
use lemmata::model::{Checkpoint, DecisionAnswer, DecisionResult, Question, QuestionType};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("lemmata_l4_{tag}_{}_{nanos}", std::process::id()));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[derive(Clone, Default, Debug)]
struct CaptureTerm {
    writes: Arc<Mutex<Vec<String>>>,
    clears: Arc<Mutex<usize>>,
}

impl CaptureTerm {
    fn snapshot(&self) -> String {
        self.writes.lock().unwrap().join("")
    }

    fn clear_count(&self) -> usize {
        *self.clears.lock().unwrap()
    }
}

impl TermLike for CaptureTerm {
    fn width(&self) -> u16 {
        100
    }
    fn height(&self) -> u16 {
        24
    }
    fn move_cursor_up(&self, _: usize) -> io::Result<()> {
        Ok(())
    }
    fn move_cursor_down(&self, _: usize) -> io::Result<()> {
        Ok(())
    }
    fn move_cursor_right(&self, _: usize) -> io::Result<()> {
        Ok(())
    }
    fn move_cursor_left(&self, _: usize) -> io::Result<()> {
        Ok(())
    }
    fn write_line(&self, text: &str) -> io::Result<()> {
        self.writes.lock().unwrap().push(format!("{text}\n"));
        Ok(())
    }
    fn write_str(&self, text: &str) -> io::Result<()> {
        self.writes.lock().unwrap().push(text.to_string());
        Ok(())
    }
    fn clear_line(&self) -> io::Result<()> {
        *self.clears.lock().unwrap() += 1;
        Ok(())
    }
    fn flush(&self) -> io::Result<()> {
        Ok(())
    }
}

/// Exact textbook brute-force AURC and E-AURC on `(probability, correct)` samples with
/// tie-splitting (equal probabilities share their exact average error rate across all positions
/// spanned by the tied run).
fn reference_aurc_and_eaurc(samples: &[(f64, bool)]) -> (f64, f64) {
    let n = samples.len();
    assert!(n > 0);
    let mut ranked = samples.to_vec();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut seen = 0usize;
    let mut wrong = 0.0f64;
    let mut risks = 0.0f64;
    let mut i = 0;
    while i < n {
        let p = ranked[i].0;
        let mut c = 0usize;
        let mut r = 0usize;
        while i < n && ranked[i].0 == p {
            c += 1;
            r += usize::from(ranked[i].1);
            i += 1;
        }
        let share = (c - r) as f64 / c as f64;
        for _ in 0..c {
            seen += 1;
            wrong += share;
            risks += wrong / seen as f64;
        }
    }
    let aurc = risks / n as f64;
    let right = samples.iter().filter(|&&(_, ok)| ok).count();
    let perfect: f64 = ((right + 1)..=n)
        .map(|k| (k - right) as f64 / k as f64)
        .sum();
    let e_aurc = ((risks - perfect) / n as f64).max(0.0);
    (aurc, e_aurc)
}

fn choice_answer(probs: [f64; 3]) -> DecisionAnswer {
    let labels = ["alpha", "beta", "gamma"];
    let mut best = 0;
    for i in 1..3 {
        if probs[i] > probs[best] {
            best = i;
        }
    }
    let map = BTreeMap::from([
        (labels[0].to_string(), probs[0]),
        (labels[1].to_string(), probs[1]),
        (labels[2].to_string(), probs[2]),
    ]);
    let confidence = probs[best];
    DecisionAnswer {
        qtype: QuestionType::Choice,
        choice: Some(labels[best].to_string()),
        selected_labels: None,
        score: None,
        noul: None,
        confidence,
        probabilities: map,
        logits: Some(probs.iter().map(|p| p.max(1e-9).ln()).collect()),
        evidence: None,
        act_probability: Some(1.0 - confidence),
        ..Default::default()
    }
}

fn make_choice_schema() -> BTreeMap<String, Question> {
    BTreeMap::from([(
        "topic".to_string(),
        Question::new_choice(
            "Which topic fits?",
            vec!["alpha".into(), "beta".into(), "gamma".into()],
        ),
    )])
}

#[test]
fn paired_eval_parallel_matches_reference_and_is_deterministic() {
    set_backend(Backend::Mock);
    let questions = make_choice_schema();
    let labels = ["alpha", "beta", "gamma"];

    // 1. Exact tie-handling + unequal leakage groups + reference AURC / E-AURC verification.
    let mut items = Vec::new();
    let mut base_res = Vec::new();
    let mut cand_res = Vec::new();
    let mut base_samples = Vec::new();
    let mut cand_samples = Vec::new();

    // Create 180 items with deliberate probability ties (only 5 discrete confidence levels) and
    // unequal template groups (some templates repeat 1, 2, or 4 times).
    let conf_levels = [0.90, 0.75, 0.60, 0.50, 0.40];
    for i in 0..180usize {
        let gold_idx = i % 3;
        let group = i / (1 + (i % 3));
        let text = format!("template group {group} body payload {}", i % 7);
        let item =
            DataItem::new(format!("r_{i:04}"), serde_json::json!(text), "test").with_ground_truth(
                BTreeMap::from([("topic".to_string(), serde_json::json!(labels[gold_idx]))]),
            );

        let base_ok = (i % 5) != 0 && (i % 7) != 0;
        let cand_ok = (i % 6) != 0;
        let b_conf = conf_levels[i % conf_levels.len()];
        let c_conf = conf_levels[(i * 3 + 1) % conf_levels.len()];

        let make_probs = |ok: bool, conf: f64| -> [f64; 3] {
            let pick = if ok { gold_idx } else { (gold_idx + 1) % 3 };
            let rest = (1.0 - conf) / 2.0;
            let mut p = [rest; 3];
            p[pick] = conf;
            p
        };
        let ba = choice_answer(make_probs(base_ok, b_conf));
        let ca = choice_answer(make_probs(cand_ok, c_conf));
        base_samples.push((b_conf, base_ok));
        cand_samples.push((c_conf, cand_ok));

        base_res.push((
            item.id.clone(),
            DecisionResult {
                model: "mock:base".into(),
                answers: BTreeMap::from([("topic".into(), ba)]),
                input_tokens: 16,
                latency_ms: 1.0,
            },
        ));
        cand_res.push((
            item.id.clone(),
            DecisionResult {
                model: "mock:cand".into(),
                answers: BTreeMap::from([("topic".into(), ca)]),
                input_tokens: 16,
                latency_ms: 1.0,
            },
        ));
        items.push(item);
    }

    let (ref_base_aurc, ref_base_eaurc) = reference_aurc_and_eaurc(&base_samples);
    let (ref_cand_aurc, ref_cand_eaurc) = reference_aurc_and_eaurc(&cand_samples);

    let cfg = PairedExperimentConfig {
        bootstrap_samples: 600,
        permutations: 1200,
        seed: 20250401,
        calibration_mode: CalibrationMode::Raw,
        ..PairedExperimentConfig::default()
    };

    let base_cfg = ClassifierConfig::with_checkpoint(Checkpoint::English);
    let cand_cfg = ClassifierConfig::with_checkpoint(Checkpoint::Multilingual);
    let run_once = || {
        PairedExperimentRunner::evaluate_precomputed_pair(
            &cfg, "base", "cand", &base_cfg, &cand_cfg, &base_res, &cand_res, &items, None,
            &questions,
        )
        .expect("paired run")
    };

    let r1 = run_once();
    let r2 = run_once();

    // Exact AURC / E-AURC tie-splitting parity against brute-force reference.
    let raw = r1.raw_comparison.as_ref().expect("raw_comparison present");
    let aurc = &raw.aurc;
    let e_aurc = &raw.e_aurc;
    assert!(
        (aurc.base - ref_base_aurc).abs() <= 1e-4,
        "aurc.base {} vs ref {}",
        aurc.base,
        ref_base_aurc
    );
    assert!(
        (aurc.candidate - ref_cand_aurc).abs() <= 1e-4,
        "aurc.candidate {} vs ref {}",
        aurc.candidate,
        ref_cand_aurc
    );
    assert!(
        (e_aurc.base - ref_base_eaurc).abs() <= 1e-4,
        "e_aurc.base {} vs ref {}",
        e_aurc.base,
        ref_base_eaurc
    );
    assert!(
        (e_aurc.candidate - ref_cand_eaurc).abs() <= 1e-4,
        "e_aurc.candidate {} vs ref {}",
        e_aurc.candidate,
        ref_cand_eaurc
    );

    // 100% deterministic bit-exact JSON across repeated parallel runs.
    let j1 = serde_json::to_value(&r1.raw_comparison).unwrap();
    let j2 = serde_json::to_value(&r2.raw_comparison).unwrap();
    assert_eq!(
        j1, j2,
        "parallel paired evaluation must be bit-identical across runs"
    );
}

#[test]
fn paired_eval_large_parallel_threshold_is_deterministic_and_fast() {
    set_backend(Backend::Mock);
    let questions = make_choice_schema();
    let labels = ["alpha", "beta", "gamma"];

    // 2,500 distinct units x 200 bootstrap / 500 permutations exercises the parallel rayon
    // bootstrap chunking AND GF(2)-jumped parallel permutation path (`> 200_000` work units).
    let n = 2_500usize;
    let mut items = Vec::with_capacity(n);
    let mut base_res = Vec::with_capacity(n);
    let mut cand_res = Vec::with_capacity(n);
    for i in 0..n {
        let gold_idx = i % 3;
        let item = DataItem::new(
            format!("item_{i:05}"),
            serde_json::json!(format!("unique review number {i} content alpha_{}", i * 17)),
            "test",
        )
        .with_ground_truth(BTreeMap::from([(
            "topic".to_string(),
            serde_json::json!(labels[gold_idx]),
        )]));
        let base_ok = (i % 4) != 0;
        let cand_ok = (i % 5) != 0;
        let b_conf = 0.55 + ((i % 40) as f64) * 0.01;
        let c_conf = 0.58 + (((i * 7) % 38) as f64) * 0.01;
        let mk = |ok: bool, conf: f64| -> [f64; 3] {
            let pick = if ok { gold_idx } else { (gold_idx + 1) % 3 };
            let rest = (1.0 - conf) / 2.0;
            let mut p = [rest; 3];
            p[pick] = conf;
            p
        };
        base_res.push((
            item.id.clone(),
            DecisionResult {
                model: "mock:base".into(),
                answers: BTreeMap::from([("topic".into(), choice_answer(mk(base_ok, b_conf)))]),
                input_tokens: 12,
                latency_ms: 1.0,
            },
        ));
        cand_res.push((
            item.id.clone(),
            DecisionResult {
                model: "mock:cand".into(),
                answers: BTreeMap::from([("topic".into(), choice_answer(mk(cand_ok, c_conf)))]),
                input_tokens: 12,
                latency_ms: 1.0,
            },
        ));
        items.push(item);
    }

    let cfg = PairedExperimentConfig {
        bootstrap_samples: 200,
        permutations: 500,
        seed: 77,
        calibration_mode: CalibrationMode::Raw,
        ..PairedExperimentConfig::default()
    };
    let base_cfg = ClassifierConfig::with_checkpoint(Checkpoint::English);
    let cand_cfg = ClassifierConfig::with_checkpoint(Checkpoint::Multilingual);
    let run_once = || {
        PairedExperimentRunner::evaluate_precomputed_pair(
            &cfg, "base", "cand", &base_cfg, &cand_cfg, &base_res, &cand_res, &items, None,
            &questions,
        )
        .expect("large paired run")
    };

    let t0 = std::time::Instant::now();
    let r1 = run_once();
    let elapsed = t0.elapsed();
    let r2 = run_once();

    assert_eq!(
        serde_json::to_value(&r1.raw_comparison).unwrap(),
        serde_json::to_value(&r2.raw_comparison).unwrap(),
        "parallel GF(2) permutations and chunked bootstrap must be strictly deterministic"
    );
    assert!(
        elapsed.as_secs() < 30,
        "2,500-row parallel paired stats should complete quickly (took {:?})",
        elapsed
    );
}

#[test]
fn scoring_progress_renders_rate_eta_clears_and_handles_hidden_cases() {
    // Hidden for 0 or 1 item, or explicit hidden target.
    assert!(
        !ScoringProgress::with_draw_target(0, "Scoring", ProgressDrawTarget::hidden()).is_visible()
    );
    assert!(
        !ScoringProgress::with_draw_target(1, "Scoring", ProgressDrawTarget::hidden()).is_visible()
    );

    let term = CaptureTerm::default();
    let single = ScoringProgress::with_draw_target(
        1,
        "Scoring multilingual",
        ProgressDrawTarget::term_like_with_hz(Box::new(term.clone()), 255),
    );
    assert!(!single.is_visible(), "single-item runs suppress progress");

    let target = ProgressDrawTarget::term_like_with_hz(Box::new(term.clone()), 255);
    let progress = ScoringProgress::with_draw_target(50, "Scoring multilingual", target);
    assert!(progress.is_visible());
    for _ in 0..5 {
        progress.inc(10);
        std::thread::sleep(std::time::Duration::from_millis(8));
    }
    let rendered = term.snapshot();
    assert!(
        rendered.contains("Scoring multilingual"),
        "progress bar must show label; got: {rendered:?}"
    );
    assert!(
        rendered.contains("/50"),
        "progress bar must show pos/len; got: {rendered:?}"
    );
    assert!(
        rendered.contains("/s"),
        "progress bar must show items/sec throughput; got: {rendered:?}"
    );
    assert!(
        rendered.contains("ETA"),
        "progress bar must show ETA; got: {rendered:?}"
    );

    let clears_before = term.clear_count();
    progress.finish();
    assert!(
        term.clear_count() > clears_before,
        "finish() must clear the progress line cleanly"
    );
}

#[test]
fn cli_scoring_commands_keep_stdout_clean_under_json_csv_and_text() {
    let dir = TempDir::new("cli_progress");
    let schema_path = dir.path.join("schema.json");
    let data_path = dir.path.join("data.jsonl");
    std::fs::write(
        &schema_path,
        serde_json::to_string_pretty(&serde_json::json!({
            "sentiment": {
                "type": "choice",
                "instructions": "Is this review positive or negative?",
                "criteria": {
                    "negative": "complaint or defect",
                    "positive": "praise or recommendation"
                }
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let mut lines = String::new();
    for i in 0..40usize {
        let label = if i % 2 == 0 { "positive" } else { "negative" };
        let text = if i % 2 == 0 {
            format!("Great product #{i}, highly recommend and love it!")
        } else {
            format!("Terrible defect #{i}, broken and awful complaint.")
        };
        lines.push_str(
            &serde_json::to_string(&serde_json::json!({
                "id": format!("row_{i:02}"),
                "state": text,
                "ground_truth": { "sentiment": label }
            }))
            .unwrap(),
        );
        lines.push('\n');
    }
    std::fs::write(&data_path, &lines).unwrap();

    let bin = env!("CARGO_BIN_EXE_lemmata");

    // 1. `eval --json` -> pure JSON stdout, zero progress bar chars.
    let out = Command::new(bin)
        .args([
            "--backend",
            "mock",
            "eval",
            "-f",
            data_path.to_str().unwrap(),
            "-s",
            schema_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run eval --json");
    assert!(
        out.status.success(),
        "eval failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&stdout).expect("valid eval JSON");
    assert_eq!(parsed.get("items").and_then(|v| v.as_u64()), Some(40));
    assert!(parsed.get("accuracy").is_some());
    assert!(!stdout.contains("ETA"));

    // 2. `classify --format json`, `csv`, and `jsonl` with `LEMMATA_NO_PROGRESS=1`.
    for fmt in ["json", "csv", "jsonl"] {
        let out = Command::new(bin)
            .env("LEMMATA_NO_PROGRESS", "1")
            .args([
                "--backend",
                "mock",
                "classify",
                "-f",
                data_path.to_str().unwrap(),
                "-s",
                schema_path.to_str().unwrap(),
                "--format",
                fmt,
            ])
            .output()
            .expect("run classify");
        assert!(
            out.status.success(),
            "classify --format {fmt} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let s = String::from_utf8(out.stdout).unwrap();
        let err = String::from_utf8(out.stderr).unwrap();
        assert!(!s.contains("ETA"), "stdout polluted on --format {fmt}");
        assert!(
            !err.contains("ETA"),
            "stderr showed progress despite LEMMATA_NO_PROGRESS=1"
        );
        match fmt {
            "json" => {
                let v: serde_json::Value = serde_json::from_str(&s).expect("valid classify JSON");
                assert_eq!(v.as_array().map(Vec::len), Some(40));
            }
            "jsonl" => {
                let rows: Vec<serde_json::Value> = s
                    .lines()
                    .filter(|l| !l.trim().is_empty())
                    .map(|l| serde_json::from_str(l).expect("valid JSONL line"))
                    .collect();
                assert_eq!(rows.len(), 40);
            }
            "csv" => {
                assert!(s.lines().count() >= 41, "expected CSV header + 40 rows");
            }
            _ => unreachable!(),
        }
    }

    // 3. `calibrate --json` -> pure JSON stdout.
    let out = Command::new(bin)
        .args([
            "--backend",
            "mock",
            "calibrate",
            "--file",
            data_path.to_str().unwrap(),
            "--schema",
            schema_path.to_str().unwrap(),
            "--min-bucket-samples",
            "5",
            "--json",
        ])
        .output()
        .expect("run calibrate --json");
    assert!(
        out.status.success(),
        "calibrate failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let cal_json: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("valid calibrate JSON");
    assert!(cal_json.get("buckets").is_some());

    // 4. `compare --paired --json` -> pure JSON stdout.
    let out = Command::new(bin)
        .args([
            "--backend",
            "mock",
            "compare",
            "--paired",
            "--base",
            "english",
            "--candidate",
            "multilingual",
            "-f",
            data_path.to_str().unwrap(),
            "-s",
            schema_path.to_str().unwrap(),
            "--calibration-mode",
            "raw",
            "--bootstrap-samples",
            "50",
            "--permutations",
            "100",
            "--json",
        ])
        .output()
        .expect("run compare --paired --json");
    assert!(
        out.status.success(),
        "compare --paired failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let cmp_json: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("valid compare JSON");
    assert!(cmp_json.get("raw_comparison").is_some());
}

static BATCH_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn gpu_batch_size_honors_explicit_overrides() {
    let _guard = BATCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    const {
        assert!(DEFAULT_BATCH_SIZE == 1);
        assert!(DEFAULT_CUDA_BATCH_SIZE > 1);
    }
    set_batch_size(16);
    assert_eq!(batch_size(), 16);
    set_batch_size(1);
    // Explicit 1 stays 1 when overridden via set_batch_size after a prior explicit override.
    assert_eq!(batch_size(), 1);
    set_batch_size(DEFAULT_CUDA_BATCH_SIZE);
}

#[test]
fn native_batched_matches_single_row_within_1e4_all_installed_checkpoints() {
    let _guard = BATCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    set_backend(Backend::Native);
    set_batch_size(8);
    let checkpoints: Vec<Checkpoint> = Checkpoint::all()
        .iter()
        .copied()
        .filter(|&c| native_available(c))
        .collect();
    if checkpoints.is_empty() {
        eprintln!("skipping native parity check: no native weights installed");
        return;
    }

    let questions: BTreeMap<String, Question> = serde_json::from_value(serde_json::json!({
        "sentiment": {
            "type": "choice",
            "instructions": "Is this product review positive or negative?",
            "criteria": {
                "negative": "dissatisfied review, complaint, defect, or low rating",
                "positive": "satisfied review, praise, recommendation, or high rating"
            }
        }
    }))
    .unwrap();

    // Mixed lengths (very short, medium, long, multilingual) to stress length-sorted padding
    // masks, local/global attention masks, and final-layer marker extraction.
    let texts = [
        "Great!",
        "Terrible quality, broke on the first day and customer service refused a refund.",
        "Works exactly as described. Fast shipping, sturdy packaging, and solid build quality for the price.",
        "I wanted to love this coffee maker, really I did. The first two weeks were fine, then the heating element started tripping the breaker every single morning, the carafe lid cracked near the hinge, and replacement parts are permanently out of stock. Save your money and buy something reliable instead.",
        "Excelente producto, muy recomendable y llegó a tiempo.",
        "OK.",
        "Not worth the money at all — noisy motor, flimsy plastic handle, and battery dies in ten minutes.",
        "Five stars! My third purchase from this brand and every single unit has lasted years without a hiccup.",
    ];
    let items: Vec<DataItem> = texts
        .iter()
        .enumerate()
        .map(|(i, t)| DataItem::new(format!("p_{i}"), serde_json::json!(t), "test"))
        .collect();

    const MAX_PROB_TOL: f64 = 1e-4 + 1e-9;

    for ckpt in checkpoints {
        let clf = LayaClassifier::with_checkpoint(ckpt);

        // Single-row reference (`classify` one item at a time).
        let singles: Vec<DecisionResult> = items
            .iter()
            .map(|item| clf.classify(&item.state, &questions).unwrap())
            .collect();

        // Batched path (`classify_in_batches` with batch size 8).
        let batched: Vec<(String, DecisionResult)> = clf
            .classify_in_batches(&items, &questions, 8)
            .unwrap()
            .into_iter()
            .map(Result::unwrap)
            .collect();
        assert_eq!(batched.len(), singles.len());

        let mut max_diff = 0.0f64;
        for ((id, b), (item, s)) in batched.iter().zip(items.iter().zip(&singles)) {
            assert_eq!(id, &item.id, "{ckpt}: batch order preserved");
            let sa = &s.answers["sentiment"];
            let ba = &b.answers["sentiment"];
            assert_eq!(
                sa.choice, ba.choice,
                "{ckpt} item {id}: choice mismatch ({:?} vs {:?})",
                sa.choice, ba.choice
            );
            for (lbl, &sp) in &sa.probabilities {
                let bp = ba.probabilities[lbl];
                let diff = (sp - bp).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
                assert!(
                    diff <= MAX_PROB_TOL,
                    "{ckpt} item {id} label {lbl}: batched prob {bp} vs single {sp} (diff={diff:.6} > 1e-4)"
                );
            }
        }
        eprintln!("  {ckpt}: batched vs single-row max_prob_diff = {max_diff:.6} (<= 1e-4 OK)");

        // Also verify `compute_logits` (used by `calibrate`) matches single-row option logits.
        let asked: Vec<(&DataItem, Vec<&str>)> =
            items.iter().map(|it| (it, vec!["sentiment"])).collect();
        let batch_logits = clf.compute_logits(&asked, &questions).unwrap();
        let q = &questions["sentiment"];
        let opts = q.render_options();
        for (item, got) in items.iter().zip(&batch_logits) {
            let ref_z = clf
                .compute_question_logits(&item.state_text(), "sentiment", q, &opts)
                .unwrap();
            assert_eq!(got[0].len(), ref_z.len());
            for (&a, &b) in got[0].iter().zip(&ref_z) {
                assert!(
                    (a - b).abs() <= 5e-3,
                    "{ckpt} compute_logits item {}: {a} vs {b}",
                    item.id
                );
            }
        }
        lemmata::model::native::release_models();
    }
}

#[test]
fn native_batched_parity_across_temperatures_multilabel_score_noul_and_calibrated_compare() {
    let _guard = BATCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    set_backend(Backend::Native);
    let ckpt = [Checkpoint::Multilingual, Checkpoint::English]
        .into_iter()
        .find(|&c| native_available(c));
    let Some(ckpt) = ckpt else {
        eprintln!("skipping temperature/multilabel/calibrated parity: no Laya weights installed");
        return;
    };

    let questions: BTreeMap<String, Question> = serde_json::from_value(serde_json::json!({
        "sentiment": {
            "type": "choice",
            "instructions": "Is this product review positive or negative?",
            "criteria": {
                "negative": "dissatisfied review, complaint, defect, or low rating",
                "positive": "satisfied review, praise, recommendation, or high rating"
            }
        },
        "quality": {
            "type": "score",
            "instructions": "Rate the product quality from 0 (terrible) to 4 (excellent).",
            "criteria": {
                "0": "completely broken or unusable",
                "1": "poor quality with major flaws",
                "2": "mediocre or average quality",
                "3": "good quality with minor flaws",
                "4": "excellent quality, flawless"
            }
        },
        "recommend": {
            "type": "noul",
            "instructions": "The reviewer recommends buying this product."
        }
    }))
    .unwrap();

    let texts = [
        (
            "r0",
            "Great! Best purchase I have made all year.",
            "positive",
            "4",
            "true",
        ),
        (
            "r1",
            "Terrible quality, broke on the first day and refused a refund.",
            "negative",
            "0",
            "false",
        ),
        (
            "r2",
            "Works fine, nothing special but decent for the price.",
            "positive",
            "2",
            "true",
        ),
        ("r3", "OK.", "positive", "2", "false"),
        (
            "r4",
            "Noisy motor, flimsy plastic handle, and battery dies in ten minutes.",
            "negative",
            "1",
            "false",
        ),
        (
            "r5",
            "Five stars! Solid build quality and arrived early.",
            "positive",
            "4",
            "true",
        ),
        (
            "r6",
            "Arrived scratched and missing screws, very disappointed.",
            "negative",
            "1",
            "false",
        ),
        (
            "r7",
            "Good value overall, minor quirks but I would buy again.",
            "positive",
            "3",
            "true",
        ),
    ];
    let items: Vec<DataItem> = texts
        .iter()
        .map(|(id, text, sent, qual, rec)| {
            let mut item = DataItem::new(*id, serde_json::json!(text), "test");
            item.ground_truth = Some(BTreeMap::from([
                ("sentiment".to_string(), serde_json::json!(sent)),
                ("quality".to_string(), serde_json::json!(qual)),
                ("recommend".to_string(), serde_json::json!(rec)),
            ]));
            item
        })
        .collect();

    const TOL: f64 = 1e-4 + 1e-9;

    for (label, temp, multi_label) in [
        ("T=0.1", 0.1, false),
        ("T=2.0", 2.0, false),
        ("multi_label_T=1.0", 1.0, true),
    ] {
        let mut cfg = ClassifierConfig::with_checkpoint(ckpt);
        cfg.temperature = temp;
        cfg.multi_label = multi_label;
        let clf = LayaClassifier::new(cfg);

        set_batch_size(1);
        let singles: Vec<DecisionResult> = items
            .iter()
            .map(|it| clf.classify(&it.state, &questions).unwrap())
            .collect();

        set_batch_size(8);
        let batched: Vec<(String, DecisionResult)> = clf
            .classify_in_batches(&items, &questions, 8)
            .unwrap()
            .into_iter()
            .map(Result::unwrap)
            .collect();

        for ((id, b), s) in batched.iter().zip(&singles) {
            for qid in ["sentiment", "quality", "recommend"] {
                let sa = &s.answers[qid];
                let ba = &b.answers[qid];
                assert_eq!(sa.choice, ba.choice, "{label}/{id}/{qid} choice mismatch");
                for (lbl, &sp) in &sa.probabilities {
                    let bp = ba.probabilities[lbl];
                    assert!(
                        (sp - bp).abs() <= TOL,
                        "{label}/{id}/{qid}/{lbl}: batched {bp} vs single {sp}"
                    );
                }
                if let (Some(ss), Some(bs)) = (sa.score, ba.score) {
                    assert!(
                        (ss - bs).abs() <= TOL,
                        "{label}/{id}/{qid} score: {bs} vs {ss}"
                    );
                }
                if let (Some(sn), Some(bn)) = (sa.noul, ba.noul) {
                    assert!(
                        (sn - bn).abs() <= TOL,
                        "{label}/{id}/{qid} noul: {bn} vs {sn}"
                    );
                }
                assert!(
                    (sa.confidence - ba.confidence).abs() <= TOL,
                    "{label}/{id}/{qid} confidence: {} vs {}",
                    ba.confidence,
                    sa.confidence
                );
                if let (Some(sa_act), Some(ba_act)) = (sa.act_probability, ba.act_probability) {
                    assert!(
                        (sa_act - ba_act).abs() <= TOL,
                        "{label}/{id}/{qid} act_probability: {ba_act} vs {sa_act}"
                    );
                }
            }
        }
    }

    // Calibrated `compare --paired` (`CalibrationMode::Both`): strict F32 logits guarantee
    // identical post-hoc recalibrated metrics between `--gpu-batch 1` and `--gpu-batch 8`.
    let cmp_questions: BTreeMap<String, Question> =
        BTreeMap::from([("sentiment".into(), questions["sentiment"].clone())]);
    let cmp_cfg = PairedExperimentConfig {
        calibration_mode: CalibrationMode::Both,
        bootstrap_samples: 40,
        permutations: 60,
        seed: 7,
        warmup_runs: 0,
        timing_iterations: 1,
        ..Default::default()
    };
    let make_pair = || {
        let mut c1 = ClassifierConfig::with_checkpoint(ckpt);
        c1.temperature = 1.0;
        let mut c2 = ClassifierConfig::with_checkpoint(ckpt);
        c2.temperature = 0.5;
        (
            ExperimentParticipant::new("base", LayaClassifier::new(c1)),
            ExperimentParticipant::new("cand", LayaClassifier::new(c2)),
        )
    };
    let (b1, c1) = make_pair();
    set_batch_size(1);
    let rep_single = PairedExperimentRunner::run_paired(
        &cmp_cfg,
        &b1,
        &c1,
        &items,
        Some(&items),
        &cmp_questions,
        None,
        None,
    )
    .unwrap();

    let (b8, c8) = make_pair();
    set_batch_size(8);
    let rep_batch = PairedExperimentRunner::run_paired(
        &cmp_cfg,
        &b8,
        &c8,
        &items,
        Some(&items),
        &cmp_questions,
        None,
        None,
    )
    .unwrap();

    assert_eq!(rep_single.verdict, rep_batch.verdict);
    let cal_single = rep_single.calibrated_comparison.as_ref().unwrap();
    let cal_batch = rep_batch.calibrated_comparison.as_ref().unwrap();
    let nll_single = cal_single.nll.as_ref().unwrap();
    let nll_batch = cal_batch.nll.as_ref().unwrap();
    let brier_single = cal_single.brier.as_ref().unwrap();
    let brier_batch = cal_batch.brier.as_ref().unwrap();
    assert!(
        (nll_single.base - nll_batch.base).abs() <= TOL,
        "calibrated base NLL: {} vs {}",
        nll_single.base,
        nll_batch.base
    );
    assert!(
        (nll_single.candidate - nll_batch.candidate).abs() <= TOL,
        "calibrated cand NLL: {} vs {}",
        nll_single.candidate,
        nll_batch.candidate
    );
    assert!(
        (brier_single.candidate - brier_batch.candidate).abs() <= TOL,
        "calibrated cand Brier: {} vs {}",
        brier_single.candidate,
        brier_batch.candidate
    );

    set_batch_size(DEFAULT_CUDA_BATCH_SIZE);
    lemmata::model::native::release_models();
}
