//! v0.1.6 regressions: stats.

use std::collections::BTreeMap;
use std::sync::Arc;

use lemmata::datasource::DataItem;
use lemmata::engine::{
    CalibrationMode, ClassifierConfig, ConsensusEngine, ExperimentVerdict, PairedExperimentConfig,
    PairedExperimentReport, PairedExperimentRunner, Probe, ProbeBundle,
};
use lemmata::model::{Checkpoint, DecisionAnswer, DecisionResult, Question, QuestionType};
use serde_json::{Value, json};

#[path = "../common/served.rs"]
mod served;
use served::serve;

/// One labelled item: for each question, in question order, its label, the base's raw logits, and
/// the candidate's. Items with the same `group` are one leakage group.
struct Row {
    cells: Vec<(Value, Vec<f64>, Vec<f64>)>,
    group: Option<usize>,
}

/// Raw logits for "yes" and "no": probability 1 / (1 + e^-3) = 0.9526 at temperature 1.
const YES: [f64; 2] = [0.0, 3.0];
const NO: [f64; 2] = [3.0, 0.0];

/// An item whose every label is `true`, by whether each model answers each question right.
fn flips(right: &[(bool, bool)]) -> Row {
    let logits = |ok: bool| if ok { YES } else { NO }.to_vec();
    Row {
        cells: right
            .iter()
            .map(|&(base, cand)| (json!(true), logits(base), logits(cand)))
            .collect(),
        group: None,
    }
}

fn nouls(n: usize) -> BTreeMap<String, Question> {
    (0..n)
        .map(|i| (format!("q{i}"), Question::new_noul("Is it so?")))
        .collect()
}

/// A model that serves at temperature 1.
fn model() -> ClassifierConfig {
    let mut cfg = ClassifierConfig::with_checkpoint(Checkpoint::Multilingual);
    cfg.temperature = 1.0;
    cfg.temperature_by_options.clear();
    cfg
}

fn result(answers: BTreeMap<String, DecisionAnswer>) -> DecisionResult {
    DecisionResult {
        model: "m".into(),
        answers,
        input_tokens: 0,
        latency_ms: 0.0,
    }
}

/// The default gate, with fewer resamples.
fn gate() -> PairedExperimentConfig {
    PairedExperimentConfig {
        calibration_mode: CalibrationMode::Both,
        bootstrap_samples: 500,
        permutations: 2000,
        ..Default::default()
    }
}

/// The paired report on these rows. With `calibrated`, the same rows are the calibration split.
fn paired(
    config: PairedExperimentConfig,
    model: &ClassifierConfig,
    questions: &BTreeMap<String, Question>,
    rows: &[Row],
    calibrated: bool,
) -> PairedExperimentReport {
    let (mut items, mut base, mut cand) = (Vec::new(), Vec::new(), Vec::new());
    let answer = |qid: &str, q: &Question, logits: &[f64]| {
        let probe = model.probe.as_ref().and_then(|b| b.probes.get(qid));
        let bucket = model.temperature_by_options.get("noul:2").copied();
        let t = probe.map(|p| p.temperature).or(bucket);
        serve(model, qid, q, logits, t.unwrap_or(model.temperature))
    };
    for (i, row) in rows.iter().enumerate() {
        let id = format!("i{i}");
        let (mut truth, mut b, mut c) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
        for ((qid, q), (label, base_z, cand_z)) in questions.iter().zip(&row.cells) {
            truth.insert(qid.clone(), label.clone());
            b.insert(qid.clone(), answer(qid, q, base_z));
            c.insert(qid.clone(), answer(qid, q, cand_z));
        }
        let mut item = DataItem::new(id.clone(), json!({"text": format!("item {i}")}), "test")
            .with_ground_truth(truth);
        if let Some(g) = row.group {
            item.metadata
                .insert("leakage_group_id".into(), json!(format!("g{g}")));
        }
        items.push(item);
        base.push((id.clone(), result(b)));
        cand.push((id, result(c)));
    }
    PairedExperimentRunner::evaluate_precomputed_pair(
        &config,
        "base",
        "cand",
        model,
        model,
        &base,
        &cand,
        &items,
        calibrated.then_some((items.as_slice(), base.as_slice(), cand.as_slice())),
        questions,
    )
    .unwrap()
}

/// The verdict on these rows with the default gate, and its reasons as one line.
fn verdict(questions: &BTreeMap<String, Question>, rows: &[Row]) -> (ExperimentVerdict, String) {
    let r = paired(gate(), &model(), questions, rows, false);
    (r.verdict, r.verdict_reasons.join("; "))
}

/// `n` items that both models get right, the candidate with more confidence.
/// NLL per item: base ln(1 + e^-1) = 0.3133, candidate ln(1 + e^-2) = 0.1269.
fn only_calibration_improves(n: usize) -> Vec<Row> {
    (0..n)
        .map(|_| Row {
            cells: vec![(json!(true), vec![0.0, 1.0], vec![0.0, 2.0])],
            group: None,
        })
        .collect()
}

/// Two items with the same answers and a lower NLL. Every bootstrap resample of two equal items is
/// the same, so the interval has width zero and looks certain. It is evidence of nothing.
#[test]
fn two_items_with_a_lower_nll_do_not_promote() {
    let mut rows = only_calibration_improves(2);
    // Items without a label add nothing to N.
    rows.extend((0..30).map(|_| Row {
        cells: vec![(Value::Null, YES.to_vec(), YES.to_vec())],
        group: None,
    }));
    let (v, why) = verdict(&nouls(1), &rows);
    assert_eq!(v, ExperimentVerdict::Inconclusive, "{why}");
    assert!(
        why.contains("insufficient statistical power (N=2 items"),
        "{why}"
    );
    assert!(why.contains("at least 20"), "{why}");
}

/// A lower NLL with the same answers improves the probabilities, not the decisions. It promotes
/// only when the caller accepts that, and never below the floor.
#[test]
fn a_calibration_only_gain_promotes_only_when_allowed() {
    let run = |n: usize, allow: bool| {
        let cfg = PairedExperimentConfig {
            allow_calibration_only_promote: allow,
            ..gate()
        };
        let rows = only_calibration_improves(n);
        let r = paired(cfg, &model(), &nouls(1), &rows, false);
        (r.verdict, r.verdict_reasons.join("; "))
    };
    let (v, why) = run(30, false);
    assert_eq!(v, ExperimentVerdict::Inconclusive, "{why}");
    assert!(why.contains("only the calibration improved"), "{why}");
    assert!(why.contains("--allow-calibration-only-promote"), "{why}");
    assert_eq!(run(30, true).0, ExperimentVerdict::Promote);
    assert_eq!(run(19, true).0, ExperimentVerdict::Inconclusive);
}

/// All 8 items fixed: McNemar's mid-p is 2^-8 = 0.004, so the floor alone stops the promotion. A
/// caller who lowers it gets the promotion with a warning.
#[test]
fn a_lowered_floor_promotes_with_a_warning() {
    let rows: Vec<Row> = (0..8).map(|_| flips(&[(false, true)])).collect();
    for (floor, expected) in [
        (20, ExperimentVerdict::Inconclusive),
        (9, ExperimentVerdict::Inconclusive),
        (8, ExperimentVerdict::Promote),
    ] {
        let cfg = PairedExperimentConfig {
            min_promote_units: floor,
            ..gate()
        };
        let r = paired(cfg, &model(), &nouls(1), &rows, false);
        let why = r.verdict_reasons.join("; ");
        assert_eq!(r.verdict, expected, "floor {floor}: {why}");
        assert_eq!(why.contains("WARNING"), floor == 8, "{why}");
    }
}

/// 10 random sign flips cannot give a p-value below 1/11 = 0.09. The verdict must say so, and not
/// call 30 fixed items noise. With 3 questions an item, accuracy needs the sign flips too.
#[test]
fn too_few_permutations_are_named_as_the_reason() {
    let rows: Vec<Row> = (0..30).map(|_| flips(&[(false, true); 3])).collect();
    let cfg = PairedExperimentConfig {
        permutations: 10,
        ..gate()
    };
    let r = paired(cfg, &model(), &nouls(3), &rows, false);
    let why = r.verdict_reasons.join("; ");
    assert_eq!(r.verdict, ExperimentVerdict::Inconclusive, "{why}");
    assert!(why.contains("10 permutations are too few"), "{why}");
}

/// Three questions on one item are one piece of evidence, and so are three items of one leakage
/// group. The candidate fixes 3 of 24 units, each three times over. Counted as 9 independent wins,
/// McNemar's mid-p is 2^-9 = 0.002. Counted as 3 units, the smallest two-sided p is 2 * 2^-3 = 0.25.
#[test]
fn correlated_decisions_do_not_add_evidence() {
    let unit = |u: usize| (u >= 3, true);
    let one_item: Vec<Row> = (0..24).map(|u| flips(&[unit(u); 3])).collect();
    let one_group: Vec<Row> = (0..72)
        .map(|i| Row {
            group: Some(i / 3),
            ..flips(&[unit(i / 3)])
        })
        .collect();
    for (questions, rows) in [(nouls(3), one_item), (nouls(1), one_group)] {
        let r = paired(gate(), &model(), &questions, &rows, false);
        assert_eq!(r.primary.overall_mcnemar.n01_fixed, 9);
        assert!(r.primary.overall_mcnemar.p_mid < 0.002);
        assert_eq!(r.primary.evaluated_units, 24);
        assert_eq!(
            r.verdict,
            ExperimentVerdict::Inconclusive,
            "{:?}",
            r.verdict_reasons
        );
    }
}

/// A regression needs proof when there are few items, and proof is possible. With every item
/// broken, McNemar's mid-p is 2^-n, and Holm takes it times 3 (accuracy, NLL, and Macro-F1 are
/// tested): 2 items give 0.75, 5 give 0.094, and 6 give 0.047, the first below 0.05.
#[test]
fn a_regression_on_few_items_needs_an_exact_test() {
    for (n, expected) in [
        (2, ExperimentVerdict::Inconclusive),
        (5, ExperimentVerdict::Inconclusive),
        (6, ExperimentVerdict::Regressed),
        (30, ExperimentVerdict::Regressed),
    ] {
        let rows: Vec<Row> = (0..n).map(|_| flips(&[(true, false)])).collect();
        let (v, why) = verdict(&nouls(1), &rows);
        assert_eq!(v, expected, "{n} items: {why}");
    }
}

/// Level 1 of 0 to 2 is right. The base answers 0.25, 0.5, 0.25: score 1.0, error 0, NLL 0.693. The
/// candidate answers 0.05, 0.55, 0.40: score 1.35, error 0.35, NLL 0.598. The better NLL must not
/// hide that every score moved away from the truth.
#[test]
fn a_worse_score_error_is_a_regression() {
    let levels = ["low", "medium", "high"].map(String::from).to_vec();
    let questions = BTreeMap::from([("q".to_string(), Question::new_score("How bad?", levels))]);
    let ln = |p: [f64; 3]| p.map(f64::ln).to_vec();
    let rows: Vec<Row> = (0..30)
        .map(|_| Row {
            cells: vec![(json!(1), ln([0.25, 0.5, 0.25]), ln([0.05, 0.55, 0.40]))],
            group: None,
        })
        .collect();
    let (v, why) = verdict(&questions, &rows);
    assert_eq!(v, ExperimentVerdict::Regressed, "{why}");
    assert!(why.contains("Score MAE"), "{why}");
}

/// The floor holds for each metric alone. The Score MAE of 3 items said REGRESSED here for a model
/// that answers 100 of 200 items better.
#[test]
fn a_metric_that_few_items_carry_decides_nothing() {
    let levels = ["low", "medium", "high"].map(String::from).to_vec();
    let questions = BTreeMap::from([
        ("a".to_string(), Question::new_noul("Is it so?")),
        ("b".to_string(), Question::new_score("How bad?", levels)),
    ]);
    let ln = |p: [f64; 3]| p.map(f64::ln).to_vec();
    let rows: Vec<Row> = (0..200)
        .map(|i| {
            let base = if i % 2 == 0 { YES } else { NO }.to_vec();
            let score = if i < 3 { json!(1) } else { Value::Null };
            let (sure, less) = (ln([0.01, 0.98, 0.01]), ln([0.01, 0.95, 0.04]));
            Row {
                cells: vec![(json!(true), base, YES.to_vec()), (score, sure, less)],
                group: None,
            }
        })
        .collect();
    let report = paired(gate(), &model(), &questions, &rows, false);
    let mae = report.primary.score_mae.as_ref().unwrap();
    assert!(mae.units == 3 && mae.ci_low > 0.0, "{mae:?}");
    let why = report.verdict_reasons.join("; ");
    assert_eq!(report.verdict, ExperimentVerdict::Promote, "{why}");
}

/// Better answers with worse confidence are for calibration to fix. Without calibration data, the
/// verdict was REGRESSED in about a third of simulated comparisons with a much better model.
#[test]
fn a_better_model_with_worse_confidence_is_to_be_calibrated() {
    // Every answer has probability 0.62. The base is right on 60 of 100 items, the candidate on 85.
    let gap = (0.62f64 / 0.38).ln();
    let logits = |right: bool| {
        if right {
            vec![0.0, gap]
        } else {
            vec![gap, 0.0]
        }
    };
    let rows: Vec<Row> = (0..100)
        .map(|i| Row {
            cells: vec![(json!(true), logits(i < 60), logits(i < 85))],
            group: None,
        })
        .collect();
    let report = paired(gate(), &model(), &nouls(1), &rows, false);
    let why = report.verdict_reasons.join("; ");
    let ece = report.primary.ece.as_ref().unwrap();
    assert!(ece.delta > 0.05 && ece.ci_low > 0.0, "{ece:?}");
    assert_eq!(
        report.verdict,
        ExperimentVerdict::PromoteWithCalibration,
        "{why}"
    );
    assert!(why.contains("--cal-data"), "{why}");
}

/// A worse ECE is a regression only when its interval is clear of zero. An ECE on 30 items is noisy:
/// by the estimate alone, about one in six simulated comparisons of equal models was a regression.
#[test]
fn a_worse_ece_is_a_regression_only_with_an_interval_clear_of_zero() {
    // The raw logit gap that gives the top answer probability p.
    let gap = |p: f64| (p / (1.0 - p)).ln();
    // `right` of 30 items are right, all with probability p.
    let logits = |i: usize, right: usize, p: f64| {
        if i < right {
            vec![0.0, gap(p)]
        } else {
            vec![gap(p), 0.0]
        }
    };
    let run = |base: (usize, f64), cand: (usize, f64), resamples: usize| {
        let rows: Vec<Row> = (0..30)
            .map(|i| Row {
                cells: vec![(
                    json!(true),
                    logits(i, base.0, base.1),
                    logits(i, cand.0, cand.1),
                )],
                group: None,
            })
            .collect();
        let cfg = PairedExperimentConfig {
            bootstrap_samples: resamples,
            ..gate()
        };
        let r = paired(cfg, &model(), &nouls(1), &rows, false);
        (
            r.primary.ece.clone().unwrap(),
            r.verdict,
            r.verdict_reasons.join("; "),
        )
    };

    // The same 24 right answers. Base |0.8 - 0.82| = 0.02, candidate |0.8 - 0.88| = 0.08: +0.06. In
    // a resample with 27 or more right, the candidate is the better calibrated one.
    let (ece, v, why) = run((24, 0.82), (24, 0.88), 500);
    assert!(
        (ece.delta - 0.06).abs() < 1e-3 && ece.ci_low < 0.0,
        "{ece:?}"
    );
    assert_eq!(v, ExperimentVerdict::Inconclusive, "{why}");

    // One more right answer, given with 0.98. Base |0.5 - 0.52| = 0.02, candidate
    // |0.5333 - 0.98| = 0.4467. No resample brings the candidate close.
    let (ece, v, why) = run((15, 0.52), (16, 0.98), 500);
    assert!(
        (ece.delta - 0.4267).abs() < 1e-3 && ece.ci_low > 0.0,
        "{ece:?}"
    );
    assert_eq!(v, ExperimentVerdict::Regressed, "{why}");
    assert!(why.starts_with("Top-label ECE degraded"), "{why}");

    // Without a bootstrap the interval is the estimate itself, and shows nothing.
    let (ece, v, why) = run((15, 0.52), (16, 0.98), 0);
    assert_eq!(ece.ci_method, "point");
    assert_eq!(v, ExperimentVerdict::Inconclusive, "{why}");
}

/// All of a, b, c are right. One model picks {a}: F1 = 2*1 / (2*1 + 2) = 0.5. The other picks
/// {a, b}: F1 = 2*2 / (2*2 + 1) = 0.8. Neither is an exact match, so accuracy is 0 for both, and
/// only the multi-label F1 shows the difference.
#[test]
fn multi_label_f1_decides_in_both_directions() {
    let options = ["a", "b", "c"].map(String::from).to_vec();
    let questions = BTreeMap::from([("q".to_string(), Question::new_choice("Which?", options))]);
    // A label is picked at sigmoid(z) >= 0.40, that is at z >= -0.405.
    let (one, two) = (vec![2.0, -0.5, -0.5], vec![2.0, -0.3, -0.7]);
    let mut model = model();
    model.multi_label = true;
    for (base, cand, expected) in [
        (&one, &two, ExperimentVerdict::Promote),
        (&two, &one, ExperimentVerdict::Regressed),
    ] {
        let rows: Vec<Row> = (0..30)
            .map(|_| Row {
                cells: vec![(json!(["a", "b", "c"]), base.clone(), cand.clone())],
                group: None,
            })
            .collect();
        let r = paired(gate(), &model, &questions, &rows, false);
        let why = r.verdict_reasons.join("; ");
        assert_eq!(r.verdict, expected, "{why}");
        // The Markdown report shows the number that its verdict rests on.
        let md = PairedExperimentRunner::format_markdown(&r);
        assert!(why.contains("Multi-Label Micro-F1"), "{why}");
        assert!(md.contains("| Multi-Label Micro-F1 |"), "{md}");
    }
}

/// `PROMOTE_WITH_CALIBRATION` has the same floor. The candidate fixes 6 of every 10 items, and its
/// ECE is 0.03 worse: base |0.4 - 0.5744| = 0.1744, candidate 1 - 0.7958 = 0.2042.
#[test]
fn promote_with_calibration_has_the_same_floor() {
    let rows = |n: usize| -> Vec<Row> {
        (0..n)
            .map(|i| Row {
                cells: vec![(
                    json!(true),
                    if i % 10 < 6 {
                        vec![0.3, 0.0]
                    } else {
                        vec![0.0, 0.3]
                    },
                    vec![0.0, 1.36],
                )],
                group: None,
            })
            .collect()
    };
    let (v, why) = verdict(&nouls(1), &rows(10));
    assert_eq!(v, ExperimentVerdict::Inconclusive, "{why}");
    let (v, why) = verdict(&nouls(1), &rows(30));
    assert_eq!(v, ExperimentVerdict::PromoteWithCalibration, "{why}");
    assert!(why.contains("supply `--cal-data`"), "{why}");
}

/// A caller who gave calibration data is not told to give it. The candidate fixes the base's 10
/// errors of 40, but at the lowest temperature, 0.5, it still answers with only 0.96 what is always
/// right: its ECE stays at 0.04, and the base's falls to 0.
#[test]
fn the_advice_after_a_calibration_is_not_to_calibrate() {
    let rows: Vec<Row> = (0..40)
        .map(|i| Row {
            cells: vec![(
                json!(true),
                if i < 10 { NO } else { YES }.to_vec(),
                vec![0.0, 1.589],
            )],
            group: None,
        })
        .collect();
    let r = paired(gate(), &model(), &nouls(1), &rows, true);
    let why = r.verdict_reasons.join("; ");
    assert_eq!(
        r.verdict,
        ExperimentVerdict::PromoteWithCalibration,
        "{why}"
    );
    assert!(why.contains("calibrate on more data"), "{why}");
    assert!(!why.contains("--cal-data"), "{why}");
}

/// `PROMOTE_WITH_CALIBRATION` has the same quality rule. Both models get the same 32 of 40 items
/// right. The candidate is unsure on 16 items, and those hold all 8 errors, so its calibrated NLL is
/// much better. No answer improved.
#[test]
fn promote_with_calibration_needs_a_quality_gain() {
    let rows: Vec<Row> = (0..40)
        .map(|i| {
            let right = i >= 8;
            let z = |gap: f64| {
                if right {
                    vec![0.0, gap]
                } else {
                    vec![gap, 0.0]
                }
            };
            Row {
                cells: vec![(
                    json!(true),
                    z(if i % 2 == 0 { 2.0 } else { 0.5 }),
                    z(if i < 16 { 3.0 } else { 24.0 }),
                )],
                group: None,
            }
        })
        .collect();
    let r = paired(gate(), &model(), &nouls(1), &rows, true);
    let why = r.verdict_reasons.join("; ");
    assert_eq!(r.primary.accuracy.delta, 0.0);
    let nll = r.primary.nll.unwrap();
    assert!(nll.ci_high < 0.0, "{nll:?}");
    assert_eq!(r.verdict, ExperimentVerdict::Inconclusive, "{why}");
    assert!(why.contains("only the calibration improved"), "{why}");
}

/// Paired evaluation reads a yes/no label however it is written. The base says yes to all four
/// items and the candidate no, so each gets 2 of 4.
#[test]
fn paired_eval_reads_every_spelling_of_a_yes_no_label() {
    for labels in [
        [json!(true), json!(true), json!(false), json!(false)],
        [json!(1.0), json!("yes"), json!(0.0), json!("N")],
        [json!("1.0"), json!("Y"), json!("0.0"), json!("f")],
    ] {
        let rows: Vec<Row> = labels
            .iter()
            .map(|l| Row {
                cells: vec![(l.clone(), YES.to_vec(), NO.to_vec())],
                group: None,
            })
            .collect();
        let p = paired(gate(), &model(), &nouls(1), &rows, false).primary;
        assert_eq!(p.total_decisions, 4, "{labels:?}");
        assert_eq!((p.accuracy.base, p.accuracy.candidate), (0.5, 0.5));
    }
}

/// A model that answers `q0` with a probe served at temperature 2.
fn model_with_a_probe() -> ClassifierConfig {
    let probe: Probe = serde_json::from_value(json!({
        "kind": "test", "checkpoint": Checkpoint::Multilingual, "question_id": "q0",
        "qtype": QuestionType::Noul, "labels": ["false", "true"], "mean": [], "std": [],
        "weights": [], "bias": [], "l2": 1.0, "train_samples": 1, "validation_accuracy": 1.0,
        "temperature": 2.0,
    }))
    .unwrap();
    let mut cfg = model();
    cfg.probe = Some(Arc::new(ProbeBundle::from(probe)));
    cfg
}

/// A probed question is served at its probe's temperature, any other at its bucket's. Here both
/// come to a scaled logit gap of 1, so both NLLs are ln(1 + e^-1) = 0.3133: q0 has a gap of 2 and
/// a probe with T = 2, and q1 a gap of 4 and a bucket with T = 4.
#[test]
fn paired_eval_serves_each_question_at_its_own_temperature() {
    let mut cfg = model_with_a_probe();
    cfg.temperature_by_options.insert("noul:2".into(), 4.0);
    let (q0, q1) = (vec![0.0, 2.0], vec![0.0, 4.0]);
    let rows: Vec<Row> = (0..4)
        .map(|_| Row {
            cells: vec![
                (json!(true), q0.clone(), q0.clone()),
                (json!(true), q1.clone(), q1.clone()),
            ],
            group: None,
        })
        .collect();
    let p = paired(gate(), &cfg, &nouls(2), &rows, false).primary;
    for qid in ["q0", "q1"] {
        let nll = p.questions[qid].nll.as_ref().unwrap().base;
        assert!((nll - 0.3133).abs() < 1e-3, "{qid}: {nll}");
    }
}

/// The bucket's temperature is fitted without the probed question, which it never serves. q1 is
/// right on 30 of 40 items at a logit gap of 3, so its best T has 1 / (1 + e^(-3/T)) = 0.75, that is
/// T = 3 / ln 3 = 2.731. q0 is always right. With it in the fit, 70 of 80 are right: T = 3 / ln 7 =
/// 1.542.
#[test]
fn a_probed_question_stays_out_of_the_temperature_fit() {
    let rows: Vec<Row> = (0..40)
        .map(|i| flips(&[(true, true), (i >= 10, i >= 10)]))
        .collect();
    let p = paired(gate(), &model_with_a_probe(), &nouls(2), &rows, true).primary;
    let t = p.base_fitted_temperatures["noul:2"];
    assert!((t - 2.731).abs() < 0.01, "{t}");
    // The probe keeps its own temperature after the fit: ln(1 + e^(-3/2)) = 0.2014.
    let nll = p.questions["q0"].nll.as_ref().unwrap().base;
    assert!((nll - 0.2014).abs() < 1e-3, "{nll}");
}

/// The golden benchmark with each label rewritten by `f(question, label)`.
fn relabelled(name: &str, f: impl Fn(&str, &Value) -> Value) -> String {
    let path = super::tmp(&format!("stats_{name}")).join("val.jsonl");
    let golden = std::fs::read_to_string("data/system1_golden_benchmark.jsonl").unwrap();
    let mut out = String::new();
    for line in golden.lines() {
        let mut row: Value = serde_json::from_str(line).unwrap();
        for (qid, label) in row["ground_truth"].as_object_mut().unwrap() {
            *label = f(qid, label);
        }
        out.push_str(&format!("{row}\n"));
    }
    std::fs::write(&path, out).unwrap();
    path.to_str().unwrap().to_string()
}

/// The JSON that a command prints with the mock model and the golden benchmark's schema.
fn json_of(args: &[&str]) -> Value {
    let mut all = vec!["--backend", "mock"];
    all.extend(args);
    all.extend(["--schema", "schema/system1_benchmark_questions.json"]);
    let out = super::lemmata(&all);
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

/// The golden benchmark, and the same labels as other tools write them: a yes/no as 1.0 or 0.0, a
/// score as a float or as text, and a choice as a list of one.
fn spellings(test: &str) -> [String; 3] {
    let floats = |qid: &str, l: &Value| match qid {
        "requires_escalation" => json!(f64::from(u8::from(l.as_bool().unwrap()))),
        "urgency" => json!(l.as_f64().unwrap()),
        _ => json!([l]),
    };
    let words = |qid: &str, l: &Value| match qid {
        "requires_escalation" => json!(if l.as_bool().unwrap() { "Yes" } else { "n" }),
        "urgency" => json!(format!(" {}.0", l.as_u64().unwrap())),
        _ => l.clone(),
    };
    [
        relabelled(&format!("{test}_golden"), |_, l| l.clone()),
        relabelled(&format!("{test}_floats"), floats),
        relabelled(&format!("{test}_words"), words),
    ]
}

/// A label means the same however it is written, so the deferral table must not change. v0.1.5 read
/// 1.0, 0.0, and `["billing"]` as wrong answers, and "yes" as false.
#[test]
fn defer_fit_reads_every_spelling_of_a_label() {
    let fits = spellings("defer").map(|f| {
        let fit = ["defer", "fit", "--no-ledger", "--json", "--val-data", &f];
        json_of(
            &[
                &fit[..],
                &["--target-accuracy", "0.5", "--confidence", "0.5"],
            ]
            .concat(),
        )
    });
    // At risk 1.0 every item is kept.
    let all = fits[0]["points"].as_array().unwrap().last().unwrap();
    assert_eq!(all["kept"], 24);
    assert!(all["kept_correct"].as_u64().unwrap() > 12, "{all}");
    assert_eq!(fits[0], fits[1]);
    assert_eq!(fits[0], fits[2]);
}

/// The temperature of a score question must not depend on how its labels are written. v0.1.5 read
/// 2.0 as level 0.
#[test]
fn calibrate_reads_every_spelling_of_a_score() {
    let score_bucket = |f: &str| {
        let r = json_of(&["calibrate", "--json", "--val-data", f]);
        let buckets = r["buckets"].as_array().unwrap().clone();
        buckets.into_iter().find(|b| b["bucket"] == "score:3-5")
    };
    let [golden, floats, words] = spellings("calibrate").map(|f| score_bucket(&f).unwrap());
    assert_eq!(golden["sample_count"], 24);
    assert_eq!(golden, floats);
    assert_eq!(golden, words);
}

/// Conformal coverage counts the same labels however they are written. v0.1.5 looked for an option
/// named `1` or `2.0`, found none, and stopped.
#[test]
fn conformal_reads_every_spelling_of_a_label() {
    let files = spellings("conformal");
    let evals = files.each_ref().map(|f| {
        let profile = format!("{f}.conformal.json");
        let fit = [
            "--backend",
            "mock",
            "conformal",
            "fit",
            "--file",
            f,
            "--schema",
            "schema/system1_benchmark_questions.json",
            "--alpha",
            "0.2",
            "--output",
            &profile,
        ];
        let out = super::lemmata(&fit);
        assert!(
            out.status.success(),
            "fit {f}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        json_of(&[
            "conformal",
            "eval",
            "--profile",
            &profile,
            "--allow-leakage",
            "--json",
            "--file",
            f,
        ])
    });
    let [golden, floats, words] = evals;
    for qid in ["requires_escalation", "urgency"] {
        assert!(
            golden["questions"][qid]["coverage"].as_f64().unwrap() > 0.5,
            "{qid}: {golden}"
        );
        assert_eq!(golden["questions"][qid], floats["questions"][qid], "{qid}");
        assert_eq!(golden["questions"][qid], words["questions"][qid], "{qid}");
    }
}

/// An empty CSV cell, a null, and a soft label of 0.2 are not labels: those decisions are left out.
/// v0.1.5 counted each as `false`, as 0, or as a wrong answer, which changes the accuracy.
#[test]
fn a_value_that_is_no_label_is_not_scored() {
    // Only the first item keeps its three labels.
    let kept = std::cell::Cell::new(0);
    let file = relabelled("no_label", |qid, l| {
        kept.set(kept.get() + 1);
        match qid {
            _ if kept.get() <= 3 => l.clone(),
            "requires_escalation" => json!(0.2),
            "urgency" => json!(""),
            _ => Value::Null,
        }
    });
    let test = json_of(&["eval", "--json", "--file", &file]);
    assert_eq!(test["sample_count"], 3, "{test}");
    let once = ["eval", "--iterations", "1", "--format", "json", "--file"];
    let stats = json_of(&[&once[..], &[&file]].concat());
    assert_eq!(stats["sample_count"], 3, "{stats}");
    assert_eq!(stats["accuracy"], test["accuracy"]);
    assert!(stats["speed"].is_object(), "{stats}");
    // One item is too few to fit a threshold on, and the error says how many it counted.
    let fit = [
        "--backend",
        "mock",
        "defer",
        "fit",
        "--no-ledger",
        "--val-data",
        &file,
    ];
    let schema = ["--schema", "schema/system1_benchmark_questions.json"];
    let out = super::lemmata(&[&fit[..], &schema].concat());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success());
    assert!(err.contains("on 1 labelled items"), "{err}");
    // The fit of an ensemble's weights says which labels it leaves out, as `defer fit` does.
    let (members, ensemble) = ("english,multilingual", format!("{file}.ensemble.json"));
    let fit = [
        "--backend",
        "mock",
        "ensemble",
        "-c",
        members,
        "--no-ledger",
    ];
    let files = ["--fit-weights", &file, "--export-ensemble", &ensemble];
    let out = super::lemmata(&[&fit[..], &files, &schema].concat());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    assert!(err.contains("gold labels are not in the schema"), "{err}");
}

/// Two members answer `a` with 0.9 and 0.2. The best weights for a true label `a` are all on the
/// first member. A label that is no option says nothing about the members, and neither does one that
/// they answer alike: v0.1.5 then gave all the weight to the last one.
#[test]
fn ensemble_weights_come_only_from_labels_that_are_options() {
    let engine = || ConsensusEngine::new([Checkpoint::English, Checkpoint::DebertaV3ZeroShot]);
    let q = Question::new_choice("Which?", vec!["a".into(), "b".into()]);
    let member = |p: f64| {
        let ans = DecisionAnswer {
            probabilities: BTreeMap::from([("a".into(), p), ("b".into(), 1.0 - p)]),
            ..serve(&model(), "q", &q, &[0.0, 0.0], 1.0)
        };
        let one = result(BTreeMap::from([("q".to_string(), ans)]));
        vec![("i0".to_string(), one.clone()), ("i1".to_string(), one)]
    };
    let questions = BTreeMap::from([("q".to_string(), q.clone())]);
    let fit = |labels: [&str; 2], second: f64| {
        let items = labels.map(|l| {
            DataItem::new("i", json!({"text": "t"}), "test")
                .with_ground_truth(BTreeMap::from([("q".to_string(), json!(l))]))
        });
        engine().fit_weights(&items, &questions, &vec![member(0.9), member(second)])
    };
    let good = fit(["a", "no such option"], 0.2).unwrap();
    assert_eq!(good.weights, [1.0, 0.0]);
    assert_eq!(good.labelled_decisions, 1);
    // -ln 0.9, not averaged with the label that no member can give.
    assert!((good.log_loss - 0.10536).abs() < 1e-4, "{}", good.log_loss);
    assert!(fit(["no such option", "nor this"], 0.2).is_err());
    assert_eq!(fit(["a", "a"], 0.9).unwrap().weights, [0.5, 0.5]);
}

/// A weight that is not a number passes `sum <= 0` and `w < 0`, and makes every pooled probability
/// NaN.
#[test]
fn ensemble_weights_must_be_finite() {
    for bad in [f64::NAN, f64::INFINITY, -1.0] {
        let engine = ConsensusEngine::new([Checkpoint::English, Checkpoint::DebertaV3ZeroShot]);
        assert!(engine.with_weights(vec![bad, 1.0]).is_err(), "{bad}");
    }
}
