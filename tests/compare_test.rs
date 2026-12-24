//! `experiment` and `compare` measure each model as `test` does, and judge the difference between
//! two of them as computed by hand.

use std::collections::BTreeMap;

use lemmata::datasource::DataItem;
use lemmata::engine::{
    CalibrationMode, ClassifierConfig, EvalEngine, EvalOptions, ExperimentRunner, LayaClassifier,
    PairedExperimentConfig, PairedExperimentRunner,
};
use lemmata::model::{Checkpoint, DecisionResult, ModelSpec, Question};
use serde_json::{Value, json};

#[path = "common/served.rs"]
mod served;
use served::serve;

type Results = Vec<(String, DecisionResult)>;
/// An item's gold labels and one model's raw logits, both in question order.
type Row = (Vec<Value>, Vec<Vec<f64>>);

/// A model that serves at temperature 1 with these cost weights.
fn model(cost_weights: &[(&str, f64)]) -> ClassifierConfig {
    let mut cfg = ClassifierConfig::with_checkpoint(Checkpoint::Multilingual);
    cfg.temperature = 1.0;
    cfg.temperature_by_options.clear();
    cfg.cost_weights = cost_weights
        .iter()
        .map(|(l, w)| (l.to_string(), *w))
        .collect();
    cfg
}

fn names<const N: usize>(labels: [&str; N]) -> Vec<String> {
    labels.map(String::from).to_vec()
}

fn items(questions: &BTreeMap<String, Question>, rows: &[Row]) -> Vec<DataItem> {
    let item = |(i, (gold, _)): (usize, &Row)| {
        let gold = questions.keys().cloned().zip(gold.iter().cloned());
        DataItem::new(
            format!("i{i}"),
            json!({"text": format!("item {i}")}),
            "test",
        )
        .with_ground_truth(gold.collect())
    };
    rows.iter().enumerate().map(item).collect()
}

/// What `cfg` answers for the logits in `rows`, at its own temperature.
fn answers(
    cfg: &ClassifierConfig,
    questions: &BTreeMap<String, Question>,
    rows: &[Row],
) -> Results {
    let result = |(i, (_, logits)): (usize, &Row)| {
        let answers = questions.iter().zip(logits);
        let result = DecisionResult {
            model: "m".into(),
            answers: answers
                .map(|((qid, q), z)| (qid.clone(), serve(cfg, qid, q, z, cfg.temperature)))
                .collect(),
            input_tokens: 0,
            latency_ms: 0.0,
        };
        (format!("i{i}"), result)
    };
    rows.iter().enumerate().map(result).collect()
}

/// The paired report as JSON. With `cal`, those rows calibrate both models.
fn paired(
    config: &PairedExperimentConfig,
    cfg: &ClassifierConfig,
    questions: &BTreeMap<String, Question>,
    [base, cand]: [&[Row]; 2],
    cal: Option<&[Row]>,
) -> Value {
    let test_items = items(questions, base);
    let cal = cal.map(|rows| (items(questions, rows), answers(cfg, questions, rows)));
    let report = PairedExperimentRunner::evaluate_precomputed_pair(
        config,
        "base",
        "candidate",
        cfg,
        cfg,
        &answers(cfg, questions, base),
        &answers(cfg, questions, cand),
        &test_items,
        cal.as_ref()
            .map(|(i, r)| (i.as_slice(), r.as_slice(), r.as_slice())),
        questions,
    );
    json!(report.unwrap())
}

fn raw(bootstrap_samples: usize, permutations: usize) -> PairedExperimentConfig {
    PairedExperimentConfig {
        calibration_mode: CalibrationMode::Raw,
        bootstrap_samples,
        permutations,
        ..Default::default()
    }
}

#[track_caller]
fn close(got: &Value, want: f64) {
    let got = got
        .as_f64()
        .unwrap_or_else(|| panic!("got {got}, want {want}"));
    // Both reports round to 4 decimals.
    assert!((got - want).abs() < 1.01e-4, "got {got}, want {want}");
}

/// For each model, the paired metrics are those of `eval` on the same answers: with cost weights,
/// with label sets, and with many equal probabilities.
#[test]
fn the_paired_metrics_are_those_of_the_eval_report() {
    let questions = BTreeMap::from([
        (
            "dept".to_string(),
            Question::new_choice("Which team?", names(["billing", "technical", "sales"])),
        ),
        ("refund".to_string(), Question::new_noul("A refund?")),
        (
            "urgency".to_string(),
            Question::new_score("How urgent?", names(["low", "normal", "high", "critical"])),
        ),
    ]);
    // Few logit values, so that many answers have the same probability.
    let mut state = 7u64;
    let mut draw = |n: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize % n
    };
    let mut rows = |sets: bool, gold: Option<&[Row]>| -> Vec<Row> {
        let mut row = |i: usize| {
            let dept = json!(["billing", "technical", "sales"][draw(3)]);
            let labels = match gold {
                Some(rows) => rows[i].0.clone(),
                // One label, a set of two, and none.
                None if sets => {
                    let sets = [json!([dept]), json!(["sales", "billing"]), json!([])];
                    vec![sets[draw(3)].clone(), json!(draw(2) == 1), json!(draw(4))]
                }
                None => vec![dept, json!(draw(2) == 1), json!(draw(4))],
            };
            let mut logits = |n: usize| (0..n).map(|_| draw(4) as f64 - 1.5).collect();
            (labels, vec![logits(3), logits(2), logits(4)])
        };
        (0..40).map(&mut row).collect()
    };

    let mut multi_label = model(&[]);
    multi_label.multi_label = true;
    for (what, cfg) in [
        ("plain", model(&[])),
        ("cost weights", model(&[("true", 3.0), ("sales", 2.0)])),
        ("label sets", multi_label),
    ] {
        let base = rows(cfg.multi_label, None);
        let cand = rows(cfg.multi_label, Some(&base));
        let report = paired(&raw(0, 0), &cfg, &questions, [&base, &cand], None);
        let classifier = LayaClassifier::new(cfg.clone());
        for (side, rows) in [("base", &base), ("candidate", &cand)] {
            let own = EvalEngine::new(&classifier, EvalOptions::default())
                .evaluate_results(
                    &items(&questions, rows),
                    &questions,
                    &answers(&cfg, &questions, rows),
                )
                .unwrap()
                .report;
            let compare = |place: &str, paired: &Value, metrics: Value| {
                for (paired_name, name) in [
                    ("accuracy", "accuracy"),
                    ("nll", "nll"),
                    ("brier", "brier_score"),
                    ("ece", "ece"),
                    ("ace", "ace"),
                    ("aurc", "aurc"),
                    ("e_aurc", "excess_aurc"),
                    ("macro_f1", "macro_f1"),
                    ("weighted_f1", "weighted_f1"),
                    ("multi_label_f1", "micro_f1"),
                    ("score_mae", "score_mae"),
                ] {
                    // A question's report has no ACE and no AURC.
                    let Some(metric) = paired.get(paired_name) else {
                        let left_out = place != "all" || metrics[name].is_null();
                        assert!(left_out, "{what}, {place}: no {paired_name}");
                        continue;
                    };
                    match metrics[name].as_f64() {
                        None => {
                            assert!(metric.is_null(), "{what}, {place}: {paired_name} {metric}")
                        }
                        Some(want) => {
                            let got = metric[side].as_f64();
                            assert!(
                                got.is_some_and(|got| (got - want).abs() < 1.01e-4),
                                "{what}, {side}, {place}: {paired_name} is {got:?}, eval has {want}"
                            );
                        }
                    }
                }
            };
            compare("all", &report["primary"], json!(own.overall));
            for (qid, question) in &own.questions {
                compare(
                    qid,
                    &report["primary"]["questions"][qid],
                    json!(question.metrics),
                );
            }
        }
    }
}

/// Cost weights move the answer that is served, not what the model believes. With a weight of 3 for
/// `true`, a probability of 0.5 is served as 3 * 0.5 / (3 * 0.5 + 0.5) = 0.75. The gold label is
/// `false`, so the NLL is -ln 0.5 = 0.6931, and the Brier score 0.5^2 = 0.25.
#[test]
fn nll_and_brier_leave_the_cost_weights_out() {
    let questions = BTreeMap::from([("refund".to_string(), Question::new_noul("A refund?"))]);
    let rows = vec![(vec![json!(false)], vec![vec![0.0, 0.0]]); 3];
    let cfg = model(&[("true", 3.0)]);
    assert_eq!(
        answers(&cfg, &questions, &rows)[0].1.answers["refund"].noul,
        Some(0.75)
    );
    let report = paired(&raw(0, 0), &cfg, &questions, [&rows, &rows], None);
    close(&report["primary"]["nll"]["base"], std::f64::consts::LN_2);
    close(&report["primary"]["brier"]["base"], 0.25);
    close(&report["primary"]["accuracy"]["base"], 0.0);
}

/// Four answers with one probability, two of them right, in any order. Every coverage has a risk of
/// 0.5, so the AURC is 0.5. A perfect ranking has the risks 0, 0, 1/3, and 1/2, whose mean is
/// 0.2083, so the excess is 0.2917.
#[test]
fn equal_probabilities_have_no_order_in_the_aurc() {
    let questions = BTreeMap::from([("refund".to_string(), Question::new_noul("A refund?"))]);
    for right in [
        [true, true, false, false],
        [false, false, true, true],
        [false, true, true, false],
    ] {
        let rows: Vec<Row> = right
            .iter()
            .map(|&right| (vec![json!(right)], vec![vec![0.0, 1.0]]))
            .collect();
        let report = paired(&raw(0, 0), &model(&[]), &questions, [&rows, &rows], None);
        close(&report["primary"]["aurc"]["base"], 0.5);
        close(&report["primary"]["e_aurc"]["base"], 0.2917);
    }
}

/// A schema with only scores has no ECE. That is no reason to hold a better model back: the base is
/// a level off on each of 30 items, and the candidate is right on all.
#[test]
fn a_better_model_without_an_ece_is_promoted() {
    let levels = names(["low", "normal", "high"]);
    let questions = BTreeMap::from([("urgency".to_string(), Question::new_score("How?", levels))]);
    let rows = |z: [f64; 3]| vec![(vec![json!(2)], vec![z.to_vec()]); 30];
    let (base, cand) = (rows([0.0, 9.0, 0.0]), rows([0.0, 0.0, 9.0]));
    let report = paired(
        &raw(200, 500),
        &model(&[]),
        &questions,
        [&base, &cand],
        None,
    );
    assert_eq!(report["primary"]["ece"], Value::Null);
    assert_eq!(report["primary"]["ace"], Value::Null);
    assert_eq!(
        report["verdict"], "PROMOTE",
        "{}",
        report["verdict_reasons"]
    );
}

/// The calibration data labels only `refund`. `dept` has nothing to fit a temperature on, so it
/// keeps the 2 that it is served at: the logits 0 and 2 give -ln(1 / (1 + e^-1)) = 0.3133, and at 1
/// they would give 0.1269.
#[test]
fn a_question_without_calibration_labels_keeps_its_temperature() {
    let questions = BTreeMap::from([
        (
            "dept".to_string(),
            Question::new_choice("Which team?", names(["billing", "sales"])),
        ),
        ("refund".to_string(), Question::new_noul("A refund?")),
    ]);
    let mut cfg = model(&[]);
    cfg.temperature = 2.0;
    let rows = |dept: Value| vec![(vec![dept, json!(true)], vec![vec![0.0, 2.0]; 2]); 12];
    let (test, cal) = (rows(json!("sales")), rows(Value::Null));
    let config = PairedExperimentConfig {
        calibration_mode: CalibrationMode::Both,
        ..raw(0, 0)
    };
    let report = paired(&config, &cfg, &questions, [&test, &test], Some(&cal));
    let nll = |regime: &str, qid: &str| report[regime]["questions"][qid]["nll"]["base"].clone();
    close(&nll("raw_comparison", "dept"), 0.3133);
    close(&nll("calibrated_comparison", "dept"), 0.3133);
    // `refund` is always right, so its fit goes to the lowest temperature, 0.5: ln(1 + e^-4).
    close(&nll("raw_comparison", "refund"), 0.3133);
    close(&nll("calibrated_comparison", "refund"), 0.0181);
}

/// The models of the arena tests, on the keyword mock. EuroBERT and NeoBERT read "no crash" as a
/// crash, and the multilingual model does not.
const MODELS: [Checkpoint; 3] = [
    Checkpoint::Multilingual,
    Checkpoint::EuroBert,
    Checkpoint::NeoBert,
];

/// The models in `compare`'s report, as JSON. Each row is a text and the gold label of every
/// question on it.
fn arena(
    questions: &BTreeMap<String, Question>,
    rows: &[(&str, Value)],
    families: &[Checkpoint],
) -> Vec<Value> {
    let item = |(i, (text, gold)): (usize, &(&str, Value))| {
        let gold = questions.keys().map(|qid| (qid.clone(), gold.clone()));
        DataItem::new(format!("i{i}"), json!({"text": text}), "test")
            .with_ground_truth(gold.collect())
    };
    let items: Vec<DataItem> = rows.iter().enumerate().map(item).collect();
    let specs: Vec<ModelSpec> = families
        .iter()
        .copied()
        .map(ModelSpec::from_checkpoint)
        .collect();
    let report = ExperimentRunner::run_arena(&items, questions, &specs, 0, None, None, None);
    report.unwrap().models.iter().map(|m| json!(m)).collect()
}

/// Score questions with these numbers of levels.
fn rubrics(levels: &[usize]) -> BTreeMap<String, Question> {
    let question = |&n: &usize| {
        let levels = (0..n).map(|i| format!("step {i}")).collect();
        (format!("q{n}"), Question::new_score("How severe?", levels))
    };
    levels.iter().map(question).collect()
}

/// McNemar's test counts the answers that the accuracy calls right. The gold label is the text of
/// an option here, as `test` accepts it. An ECE does not apply to a score.
#[test]
fn compare_judges_an_answer_as_test_does() {
    let topic: Question = serde_json::from_value(json!({
        "type": "choice",
        "instructions": "Which topic?",
        "criteria": {"crash": "a defect", "praise": "a compliment"},
    }))
    .unwrap();
    let rows = vec![("We saw no crash.", json!("praise: a compliment")); 6];
    let models = arena(
        &BTreeMap::from([("topic".to_string(), topic)]),
        &rows,
        &MODELS[..2],
    );
    assert_eq!(models[0]["accuracy"], 1.0);
    assert_eq!(models[1]["accuracy"], 0.0);
    // Only the first model is right, 6 times: (6 - 1)^2 / 6.
    assert_eq!(models[1]["mcnemar_chi2"], 4.167);

    let models = arena(&rubrics(&[5]), &[("We saw no crash.", json!(1))], &MODELS);
    assert_eq!(models[0]["accuracy"], 1.0);
    assert_eq!(models[0]["ece"], Value::Null);
}

/// The time to load the weights is a number of its own, as in `bench`, and not in the latency.
#[test]
fn compare_shows_the_load_of_the_weights_apart_from_the_latency() {
    for model in arena(&rubrics(&[5]), &[("Fine.", json!(1))], &MODELS) {
        assert!(model["cold_load_ms"].is_number(), "{model}");
    }
}

/// On "no crash" the first model answers level 1, and on an outage the last level. The second
/// model always answers the last level, so on each question the two agree on half of the items,
/// which is what chance gives: kappa 0. The last level is 4 in one question and 2 in the other, so
/// one kappa over the answers of both questions would be (0.5 - 0.25) / (1 - 0.25) = 0.3333.
#[test]
fn compare_averages_the_kappa_of_each_question() {
    let mut rows = vec![("We saw no crash.", json!(1)); 2];
    rows.extend(vec![("A critical outage.", json!(1)); 2]);
    let models = arena(&rubrics(&[3, 5]), &rows, &MODELS[..2]);
    assert_eq!(models[1]["agreement_with_ref"], 0.5);
    assert_eq!(models[1]["cohens_kappa"], 0.0);
    assert_eq!(models[0]["cohens_kappa"], 1.0);
}

/// 6 answers are right in the first model and wrong in each other model. The exact p-value is
/// 2 * 0.5^6 = 0.03125. With two models to compare, the Holm correction doubles it. The chi-square
/// of 4.167 is above its 5 % point, 3.841, in both cases.
#[test]
fn compare_corrects_the_test_for_the_number_of_models() {
    let rows = vec![("We saw no crash.", json!(1)); 6];
    let tested = |models: &[Checkpoint]| -> Vec<Value> {
        let row = |m: &Value| {
            let of = |key: &str| m[key].clone();
            json!([
                of("mcnemar_p"),
                of("mcnemar_p_holm"),
                of("significant_diff")
            ])
        };
        arena(&rubrics(&[5]), &rows, models)
            .iter()
            .map(row)
            .collect()
    };
    let reference = json!([null, null, false]);
    let two = [reference.clone(), json!([0.03125, 0.03125, true])];
    assert_eq!(tested(&MODELS[..2]), two);
    let corrected = json!([0.03125, 0.0625, false]);
    assert_eq!(tested(&MODELS), [reference, corrected.clone(), corrected]);
}
