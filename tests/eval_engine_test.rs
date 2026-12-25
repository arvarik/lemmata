//! The evaluation engine: what counts as correct, the metrics against hand-computed cases and
//! scikit-learn, the predictions file, and the gates.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use lemmata::datasource::{DataItem, DataSource, FileSource};
use lemmata::engine::eval::{Interval, Metrics, OperatingPoint, P_FLOOR};
use lemmata::engine::metrics::winning_probability;
use lemmata::engine::{
    Baseline, ClassifierConfig, EvalEngine, EvalOptions, EvalReport, Evaluation, Gates,
    LayaClassifier, Predictions, QuestionJudge, SliceBy, check_gates, file_sha256_hex,
    read_predictions, write_predictions,
};
use lemmata::load_questions_from_file;
use lemmata::model::native::{Backend, native_available, set_backend};
use lemmata::model::{Checkpoint, DecisionAnswer, DecisionResult, Question, QuestionType};
use serde_json::{Value, json};

/// The backend is global, so the tests that run a model take turns.
static BACKEND: Mutex<()> = Mutex::new(());

fn close(got: Option<f64>, want: f64) {
    let got = got.unwrap_or_else(|| panic!("got None, want {want}"));
    assert!((got - want).abs() < 1e-9, "got {got}, want {want}");
}

fn answer(qtype: QuestionType, probabilities: &[(&str, f64)]) -> DecisionAnswer {
    let probabilities = probabilities.iter().map(|(l, p)| (l.to_string(), *p));
    DecisionAnswer {
        qtype,
        choice: None,
        selected_labels: None,
        score: None,
        noul: None,
        confidence: 0.123,
        probabilities: probabilities.collect(),
        act_probability: None,
        logits: None,
        evidence: None,
        ..Default::default()
    }
}

/// Answers the first of the most probable labels.
fn choice(p: &[(&str, f64)]) -> DecisionAnswer {
    let best = p.iter().fold(p[0], |b, x| if x.1 > b.1 { *x } else { b });
    DecisionAnswer {
        choice: Some(best.0.to_string()),
        ..answer(QuestionType::Choice, p)
    }
}

/// Answers the labels from 0.4, or else the first of the most probable ones, as the classifier.
fn set(p: &[(&str, f64)]) -> DecisionAnswer {
    let first = choice(p);
    let picked: Vec<String> = p
        .iter()
        .filter(|x| x.1 >= 0.4)
        .map(|x| x.0.to_string())
        .collect();
    DecisionAnswer {
        selected_labels: Some(match picked.is_empty() {
            true => first.choice.iter().cloned().collect(),
            false => picked,
        }),
        ..first
    }
}

fn score(p: &[f64]) -> DecisionAnswer {
    let names: Vec<String> = (0..p.len()).map(|i| i.to_string()).collect();
    let pairs: Vec<(&str, f64)> = names.iter().map(String::as_str).zip(p.to_vec()).collect();
    DecisionAnswer {
        score: Some(p.iter().enumerate().map(|(i, p)| i as f64 * p).sum()),
        ..answer(QuestionType::Score, &pairs)
    }
}

fn noul(p: f64) -> DecisionAnswer {
    DecisionAnswer {
        noul: Some(p),
        ..answer(QuestionType::Noul, &[("false", 1.0 - p), ("true", p)])
    }
}

fn labels(names: &[&str]) -> Question {
    Question::new_choice("Pick.", names.iter().map(|n| n.to_string()).collect())
}

fn levels(n: usize) -> Question {
    Question::new_score("Rate.", vec!["level".to_string(); n])
}

/// Evaluate given answers to one question `q`. Every `group` items in a row are one cluster, and
/// `cost_weights` are the classifier's.
fn evaluate_with(
    question: &Question,
    rows: &[(Value, DecisionAnswer)],
    group: usize,
    cost_weights: &[(&str, f64)],
) -> Evaluation {
    let mut config = ClassifierConfig::with_checkpoint(Checkpoint::English);
    config.cost_weights = cost_weights
        .iter()
        .map(|(k, w)| (k.to_string(), *w))
        .collect();
    let (mut items, mut results) = (Vec::new(), Vec::new());
    for (i, (gold, answer)) in rows.iter().enumerate() {
        let id = format!("item_{i}");
        let mut item = DataItem::new(&id, json!(format!("text {i}")), "test")
            .with_ground_truth(BTreeMap::from([("q".to_string(), gold.clone())]));
        if group > 1 {
            let key = json!(format!("{}", i / group));
            item.metadata.insert("leakage_group_id".to_string(), key);
        }
        items.push(item);
        let result = DecisionResult {
            model: "test".to_string(),
            answers: BTreeMap::from([("q".to_string(), answer.clone())]),
            input_tokens: 1,
            latency_ms: 1.0 + i as f64,
        };
        results.push((id, result));
    }
    let questions = BTreeMap::from([("q".to_string(), question.clone())]);
    EvalEngine::new(&LayaClassifier::new(config), EvalOptions::default())
        .evaluate_results(&items, &questions, &results)
        .unwrap()
}

fn evaluate(question: &Question, rows: &[(Value, DecisionAnswer)]) -> Evaluation {
    evaluate_with(question, rows, 1, &[])
}

#[test]
fn answers_are_judged_by_the_metric_spec() {
    let judge = |q: &Question| QuestionJudge::new("q", q, &BTreeMap::new());
    let judged = |q: &Question, a: &DecisionAnswer, gold: Value| {
        let judge = judge(q);
        let gold = judge.gold(Some(&gold)).unwrap().unwrap();
        let judged = judge.judge(a, &gold).unwrap();
        if a.selected_labels.is_none() {
            assert_eq!(judged.confidence, winning_probability(a));
        }
        judged
    };

    // Choice, with a gold label of probability 0.7, then of exactly 0, then of exactly 1.
    let abc = labels(&["a", "b", "c"]);
    let a = choice(&[("a", 0.7), ("b", 0.3), ("c", 0.0)]);
    let right = judged(&abc, &a, json!(" A "));
    assert!(right.correct && !right.multi_label);
    assert_eq!((right.confidence, right.p_gold), (0.7, Some(0.7)));
    assert_eq!((right.soft_accuracy, right.score_error), (0.7, None));
    close(right.nll, -0.7f64.ln());
    close(right.brier, 0.3 * 0.3 + 0.3 * 0.3);
    let wrong = judged(&abc, &a, json!("c"));
    assert!(!wrong.correct);
    assert_eq!((wrong.predicted, wrong.gold), (vec![0], vec![2]));
    close(wrong.nll, -P_FLOOR.ln());
    close(wrong.brier, 0.49 + 0.09 + 1.0);
    let sure = judged(
        &abc,
        &choice(&[("a", 0.0), ("b", 1.0), ("c", 0.0)]),
        json!(["b"]),
    );
    assert!(sure.correct && !sure.multi_label);
    assert_eq!((sure.nll, sure.brier), (Some(0.0), Some(0.0)));

    // Score: the expected level is 2.0, one of 3 steps from gold level 1. Its probability is 0.3.
    let s = score(&[0.1, 0.2, 0.3, 0.4]);
    let j = judged(&levels(4), &s, json!("1"));
    assert_eq!((j.predicted, j.gold, j.correct), (vec![2], vec![1], false));
    assert_eq!((j.confidence, j.top_probability), (0.3, 0.4));
    close(j.score_error, 1.0);
    close(Some(j.soft_accuracy), 1.0 - 1.0 / 3.0);
    close(j.nll, -0.2f64.ln());
    close(j.brier, 0.01 + 0.64 + 0.09 + 0.16);
    // A mean of raters lies between two levels. Half a level away is too far.
    let j = judged(&levels(4), &s, json!(1.6));
    assert!(j.correct);
    close(j.score_error, 0.4);
    assert!(!judged(&levels(4), &s, json!(1.5)).correct);
    // With 2 levels, one level is the whole scale.
    let j = judged(&levels(2), &score(&[0.25, 0.75]), json!(0));
    close(Some(j.soft_accuracy), 0.25);

    // Noul: 0.5 is true.
    let yes_no = Question::new_noul("Is it?");
    for (p, gold, correct) in [
        (0.5, json!(true), true),
        (0.5, json!("no"), false),
        (0.4999, json!(1.0), false),
        (0.0, json!(false), true),
        (1.0, json!("yes"), true),
    ] {
        let j = judged(&yes_no, &noul(p), gold);
        assert_eq!(j.correct, correct, "{p}");
        let y = f64::from(j.gold == [1]);
        close(j.brier, (p - y) * (p - y));
        close(
            j.nll,
            -(if y == 1.0 { p } else { 1.0 - p }).max(P_FLOOR).ln(),
        );
    }

    // A set is right only as a whole. Its loss and squared error are means over the labels.
    let ab = set(&[("a", 0.9), ("b", 0.6), ("c", 0.2)]);
    let j = judged(&abc, &ab, json!(["b", "A", "b"]));
    assert!(j.correct && j.multi_label);
    assert_eq!((j.confidence, j.p_gold), (0.9, None));
    close(j.nll, -(0.9f64.ln() + 0.6f64.ln() + 0.8f64.ln()) / 3.0);
    close(j.brier, (0.01 + 0.16 + 0.04) / 3.0);
    close(Some(j.soft_accuracy), 0.75);
    assert!(
        !judged(&abc, &ab, json!("a")).correct,
        "b is an extra label"
    );
    let none = judged(&abc, &ab, json!([]));
    assert!(!none.correct);
    close(Some(none.soft_accuracy), 0.1);
    // One distribution over the labels gives a gold set no probability.
    let j = judged(&abc, &a, json!(["a", "b"]));
    assert_eq!((j.correct, j.nll, j.brier), (false, None, None));
}

#[test]
fn gold_labels_outside_the_schema_are_reported_and_not_scored() {
    let described: Question = serde_json::from_value(json!({"type": "choice",
        "instructions": "Who?", "criteria": {"billing": "refunds", "Tech": "bugs", "tech": "other",
        "1": "one"}}))
    .unwrap();
    let judge = |q: &Question| QuestionJudge::new("q", q, &BTreeMap::new());
    let gold = |q: &Question, v: Value| judge(q).gold(Some(&v)).map(|g| g.unwrap().labels);
    assert_eq!(gold(&described, json!("billing: refunds")), Ok(vec![0]));
    assert_eq!(gold(&described, json!("tech")), Ok(vec![2]), "exact first");
    assert_eq!(gold(&described, json!("BILLING ")), Ok(vec![0]));
    assert_eq!(gold(&described, json!(1)), Ok(vec![3]));
    assert_eq!(
        gold(&described, json!("sales")).unwrap_err(),
        "\"sales\" is not a label"
    );
    for bad in [json!(["billing", "sales"]), json!({"a": 1})] {
        assert!(gold(&described, bad).is_err());
    }
    // `--labels "billing: refunds"` keeps both parts in the label. A first part names one label.
    let inline = labels(&["billing: refunds", "tech: bugs", "tech: outages"]);
    assert_eq!(gold(&inline, json!("Billing")), Ok(vec![0]));
    assert_eq!(gold(&inline, json!("tech: outages")), Ok(vec![2]));
    assert!(gold(&inline, json!("tech")).is_err());
    for bad in [
        json!(3),
        json!(-1),
        json!("high"),
        json!(true),
        json!("NaN"),
    ] {
        assert!(gold(&levels(3), bad.clone()).is_err(), "{bad}");
    }
    for bad in [json!("maybe"), json!([true])] {
        assert!(
            gold(&Question::new_noul("?"), bad.clone()).is_err(),
            "{bad}"
        );
    }

    let a = choice(&[("a", 0.7), ("b", 0.3)]);
    let rows = [json!("a"), json!("b"), json!("z"), Value::Null, json!(" ")];
    let rows = rows.map(|gold| (gold, a.clone()));
    let evaluation = evaluate(&labels(&["a", "b"]), &rows);
    let report = &evaluation.report;
    assert_eq!((report.items, report.overall.sample_count), (5, 2));
    assert_eq!((report.unlabelled, report.invalid_label_count), (2, 1));
    let invalid = &report.invalid_labels[0];
    assert_eq!((&*invalid.item_id, &*invalid.question_id), ("item_2", "q"));
    assert_eq!(report.overall.accuracy, Some(0.5));
    assert!(
        report
            .to_table()
            .contains("item 'item_2', question 'q': \"z\" is not a label")
    );
}

/// The expected numbers are the output of this script. Its data repeats in the test.
///
/// ```python
/// import numpy as np
/// from scipy.stats import binomtest
/// from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
///                              precision_recall_fscore_support, roc_auc_score)
/// i = np.arange(60)
///
/// def show(name, gold, pred, labels, p_gold, brier, conf):
///     right = pred == gold
///     gaps = [conf[b] - right[b] for b in np.array([np.digitize(conf, np.arange(1, 10) / 10) == k
///                                                  for k in range(10)]) if b.any()]
///     share = np.array([right[conf == c].mean() for c in conf])  # ties take their mean
///     mass = np.array_split((conf - share)[np.argsort(conf, kind="stable")], 10)
///     risk = np.cumsum((1 - share)[np.argsort(-conf, kind="stable")]) / (i + 1)
///     f1 = [f1_score(gold, pred, average=a, labels=labels) for a in ("macro", "weighted")]
///     print(name, right.mean(), *f1, -np.log(np.maximum(p_gold, 5e-5)).mean(), brier,
///           sum(abs(g.sum()) for g in gaps) / 60, sum(abs(m.sum()) for m in mass) / 60,
///           max(abs(g.mean()) for g in gaps), risk.mean())
///
/// # Choice over a to e. Label d is predicted but never gold, and e is neither.
/// a, b = i * 7 % 17, i * 5 % 4
/// c = (20 - a - b) * (i % 3) // 2
/// p = np.stack([a, b, c, 20 - a - b - c, 0 * i], axis=1) / 20
/// gold = (i * i + i // 7) % 3
/// show("choice", gold, p.argmax(1), [0, 1, 2], p[i, gold], ((p - np.eye(5)[gold])**2).sum(1).mean(), p.max(1))
/// print(*precision_recall_fscore_support(gold, p.argmax(1), labels=[0, 1, 2, 3], zero_division=0))
/// print("wilson", binomtest(int((p.argmax(1) == gold).sum()), 60).proportion_ci(0.95, "wilson"))
///
/// # Noul with ties, and with probabilities of exactly 0 and 1.
/// q = (i * 13 % 21) / 20
/// y = ((i * i + 3 * i) % 7 < 3) | (q > 0.8)
/// show("noul", y, q >= 0.5, [False, True], np.where(y, q, 1 - q), brier_score_loss(y, q), np.maximum(q, 1 - q))
/// print("auc", roc_auc_score(y, q), average_precision_score(y, q))
/// print("best f1", max((f1_score(y, q >= t), t) for t in np.unique(q)))
///
/// # Sets over 3 labels: those from 0.4, or else the most probable one.
/// s = np.stack([i * k % 21 for k in (8, 11, 4)], axis=1) / 20
/// picked = np.where(s.max(1, keepdims=True) < 0.4, np.eye(3)[s.argmax(1)] == 1, s >= 0.4)
/// sets = np.stack([(i + k) * (i + 2 * k) % 5 < 2 for k in range(3)], axis=1) ^ (s > 0.7)
/// print("sets", (picked == sets).all(1).mean(),
///       *[f1_score(sets, picked, average=a) for a in ("macro", "weighted", "micro")],
///       -np.log(np.maximum(np.where(sets, s, 1 - s), 5e-5)).mean(), ((s - sets)**2).mean())
/// ```
#[test]
fn metrics_equal_scikit_learn() {
    fn check(m: &Metrics, want: [f64; 9]) {
        let got = [
            m.accuracy,
            m.macro_f1,
            m.weighted_f1,
            m.nll,
            m.brier_score,
            m.ece,
            m.ace,
            m.mce,
            m.aurc,
        ];
        got.into_iter().zip(want).for_each(|(g, w)| close(g, w));
    }
    let rows = |row: &dyn Fn(u32) -> (Value, DecisionAnswer)| -> Vec<(Value, DecisionAnswer)> {
        (0..60).map(row).collect()
    };
    let twentieths = |n: u32| f64::from(n) / 20.0;

    let report = evaluate(
        &labels(&["a", "b", "c", "d", "e"]),
        &rows(&|i| {
            let (a, b) = (i * 7 % 17, i * 5 % 4);
            let c = (20 - a - b) * (i % 3) / 2;
            let p = [a, b, c, 20 - a - b - c, 0].map(twentieths);
            let p: Vec<_> = ["a", "b", "c", "d", "e"].into_iter().zip(p).collect();
            let gold = ["a", "b", "c"][((i * i + i / 7) % 3) as usize];
            (json!(gold), choice(&p))
        }),
    )
    .report;
    let question = &report.questions["q"];
    // One question: its metrics are the overall ones.
    for metrics in [&question.metrics, &report.overall] {
        check(
            metrics,
            [
                0.25,
                0.22595704948646125,
                0.23902894491129784,
                2.9192454994936576,
                1.0043333333333333,
                0.3791666666666666,
                0.37416666666666665,
                0.9399999999999998,
                0.792441764543965,
            ],
        );
        let [low, high] = metrics.accuracy_wilson95.unwrap();
        close(Some(low), 0.15776522530056677);
        close(Some(high), 0.3723207007704782);
        assert_eq!((metrics.micro_f1, metrics.exact_match), (None, None));
        assert_eq!((metrics.roc_auc, metrics.pr_auc), (None, None));
    }
    let l = &question.labels;
    let support: Vec<usize> = l.iter().map(|l| l.support).collect();
    assert_eq!(support, [22, 18, 20, 0, 0]);
    for (label, precision, recall, f1) in [
        (0, 10.0 / 29.0, 10.0 / 22.0, 0.39215686274509803),
        (2, 5.0 / 15.0, 0.25, 0.2857142857142857),
    ] {
        close(l[label].precision, precision);
        close(l[label].recall, recall);
        close(l[label].f1, f1);
    }
    // Never predicted, never gold, and neither: 0 divided by 0 is not 0.
    let ratios = |label: usize| (l[label].precision, l[label].recall, l[label].f1);
    assert_eq!(ratios(1), (None, Some(0.0), Some(0.0)));
    assert_eq!(ratios(3), (Some(0.0), None, Some(0.0)));
    assert_eq!(ratios(4), (None, None, None));
    let confusion = question.confusion.as_ref().unwrap();
    for (row, label) in confusion.iter().zip(l) {
        assert_eq!(row.iter().sum::<usize>(), label.support);
    }
    let diagonal: usize = (0..5).map(|i| confusion[i][i]).sum();
    assert_eq!(diagonal, 15);
    let confused: usize = question.confused_pairs.iter().map(|p| p.count).sum();
    assert_eq!(confused, 45);
    let ece: f64 = question
        .reliability
        .iter()
        .filter_map(|bin| Some(bin.count as f64 / 60.0 * bin.gap?.abs()))
        .sum();
    close(question.metrics.ece, ece);

    let report = evaluate(
        &Question::new_noul("Is it?"),
        &rows(&|i| {
            let q = i * 13 % 21;
            (
                json!((i * i + 3 * i) % 7 < 3 || q > 16),
                noul(twentieths(q)),
            )
        }),
    )
    .report;
    check(
        &report.overall,
        [
            0.6333333333333333,
            0.6329254727474972,
            0.6345569150908417,
            1.0386733257008416,
            0.24337499999999998,
            0.17916666666666667,
            0.2041666666666667,
            0.4454545454545454,
            0.31100481189989565,
        ],
    );
    close(report.overall.roc_auc, 0.6923076923076923);
    close(report.overall.pr_auc, 0.7582484917043741);
    let thresholds = report.questions["q"].thresholds.as_ref().unwrap();
    let best = thresholds.best_f1.as_ref().unwrap();
    assert_eq!(best.threshold, 0.7);
    close(best.f1, 0.6521739130434783);

    let report = evaluate(
        &labels(&["a", "b", "c"]),
        &rows(&|i| {
            let s = [8, 11, 4].map(|k| i * k % 21);
            let p: Vec<_> = ["a", "b", "c"].into_iter().zip(s.map(twentieths)).collect();
            let gold = (0..3).filter(|k| ((i + k) * (i + 2 * k) % 5 < 2) ^ (s[*k as usize] > 14));
            let gold: Vec<&str> = gold.map(|k| ["a", "b", "c"][k as usize]).collect();
            (json!(gold), set(&p))
        }),
    )
    .report;
    let m = &report.overall;
    for (got, want) in [
        (m.accuracy, 0.15),
        (m.exact_match, 0.15),
        (m.macro_f1, 0.5509163097263784),
        (m.weighted_f1, 0.5520884944274081),
        (m.micro_f1, 0.5523809523809524),
        (m.nll, 1.343961709341898),
        (m.brier_score, 0.3626666666666667),
    ] {
        close(got, want);
    }
    assert_eq!((m.ece, m.ace, m.mce), (None, None, None));
    assert!(report.questions["q"].confusion.is_none());
}

#[test]
fn tied_answers_have_no_order() {
    // Two of the four answers tie at 0.8, one right and one wrong, so each counts as half right.
    let q = labels(&["a", "b"]);
    let rows = [(0.9, "a"), (0.8, "b"), (0.8, "a"), (0.6, "b")];
    let mut rows = rows.map(|(p, gold)| (json!(gold), choice(&[("a", p), ("b", 1.0 - p)])));
    let report = evaluate(&q, &rows).report;
    let m = &report.overall;
    // Error rate of the 1, 2, 3, and 4 most confident: 0, 0.5/2, 1/3, 2/4. A perfect ranking
    // gives 0, 0, 1/3, 2/4.
    close(m.aurc, (0.25 + 1.0 / 3.0 + 0.5) / 4.0);
    close(m.excess_aurc, 0.25 / 4.0);
    close(m.ace, (0.1 + 0.3 + 0.3 + 0.6) / 4.0);
    let half = &report.risk_coverage[4];
    assert_eq!(
        (half.coverage, half.count, half.min_probability),
        (0.5, 2, 0.8)
    );
    close(Some(half.accuracy), 0.75);

    rows.reverse();
    let reversed = evaluate(&q, &rows).report.overall;
    close(reversed.aurc, m.aurc.unwrap());
    close(reversed.ace, m.ace.unwrap());

    // `defer` ranks by the largest option probability, and so does the AURC. The first answer is
    // level 1, which has probability 0, and it is right. The second is level 1 with 0.3, and it is
    // wrong. Their largest probabilities are 0.5 and 0.45. ECE does not cover a score.
    let rows = [
        (json!(1), score(&[0.5, 0.0, 0.5])),
        (json!(0), score(&[0.45, 0.3, 0.25])),
    ];
    let report = evaluate(&levels(3), &rows).report;
    close(report.overall.aurc, (0.0 + 0.5) / 2.0);
    assert_eq!(report.risk_coverage[0].min_probability, 0.5);
    assert_eq!((report.overall.ece, report.overall.ace), (None, None));
    assert!(report.reliability.is_empty());
}

#[test]
fn questions_without_an_answer_are_counted_and_left_out() {
    let q = labels(&["a", "b"]);
    let a = choice(&[("a", 0.7), ("b", 0.3)]);
    let Evaluation {
        mut predictions,
        report,
    } = evaluate(
        &q,
        &[
            (json!("a"), a.clone()),
            // An answer without a label is none.
            (json!("a"), answer(QuestionType::Choice, &[])),
            (json!("b"), a),
        ],
    );
    let counts = |r: &EvalReport| (r.items, r.unanswered, r.unlabelled, r.overall.sample_count);
    assert_eq!(counts(&report), (3, 1, 0, 2));
    assert_eq!(report.questions["q"].unanswered, 1);
    assert_eq!(report.overall.accuracy, Some(0.5));
    // The answers keep their own confidence field, here always 0.123.
    close(report.overall.avg_confidence, 0.123);
    assert!(
        report
            .to_table()
            .contains("left 1 questions without an answer")
    );

    // The same in a predictions file.
    predictions.rows[2].answers.clear();
    let report = predictions.report(&EvalOptions::default()).unwrap();
    assert_eq!(counts(&report), (3, 2, 0, 1));
}

#[test]
fn what_does_not_apply_is_null() {
    // Nothing is labelled.
    let q = labels(&["a", "b"]);
    let a = choice(&[("a", 1.0), ("b", 0.0)]);
    let report = evaluate(&q, &[(Value::Null, a.clone())]).report;
    let json: Value = serde_json::from_str(&report.to_json().unwrap()).unwrap();
    assert_eq!(json["sample_count"], 0);
    let metrics = serde_json::to_value(&report.overall).unwrap();
    for (name, value) in metrics.as_object().unwrap() {
        assert!(
            name == "sample_count" || (value.is_null() && json[name].is_null()),
            "{name}"
        );
    }
    assert_eq!(json["avg_latency_ms"], 1.0);
    assert_eq!(json["act_escalate_rate"], Value::Null);
    assert!(report.to_table().contains(" -"), "{}", report.to_table());

    // One item: no cluster to resample, and an interval that says how little 1 of 1 means.
    let m = evaluate(&q, &[(json!("a"), a)]).report.overall;
    assert_eq!(
        (m.accuracy, m.nll, m.ece),
        (Some(1.0), Some(0.0), Some(0.0))
    );
    assert_eq!((m.aurc, m.excess_aurc), (Some(0.0), Some(0.0)));
    assert_eq!((m.accuracy_ci95, m.score_mae), (None, None));
    let [low, high] = m.accuracy_wilson95.unwrap();
    close(Some(low), 0.20654931437723745);
    assert_eq!(high, 1.0);

    // One class only: nothing to tell apart.
    let q = Question::new_noul("Is it?");
    let report = evaluate(&q, &[(json!(false), noul(0.2)), (json!(false), noul(0.9))]).report;
    let m = &report.overall;
    assert_eq!((m.roc_auc, m.pr_auc), (None, None));
    let thresholds = report.questions["q"].thresholds.as_ref().unwrap();
    assert!(thresholds.best_f1.is_none());
    assert_eq!(
        (thresholds.at_half.recall, thresholds.at_half.f1),
        (None, Some(0.0))
    );
    // Never to answer true costs least.
    assert_eq!(
        (
            thresholds.lowest_cost.threshold,
            thresholds.lowest_cost.cost
        ),
        (0.9001, 0.0)
    );
}

#[test]
fn a_slice_without_a_judged_answer_is_counted() {
    let gold = [json!("a"), json!("b"), Value::Null, Value::Null, json!("c")];
    let rows = gold.map(|gold| (gold, choice(&[("a", 0.9), ("b", 0.1)])));
    let mut predictions = evaluate(&labels(&["a", "b"]), &rows).predictions;
    let languages = ["en", "en", "fr", "fr", "de"];
    for (row, language) in predictions.rows.iter_mut().zip(languages) {
        row.prefix = language.to_string();
    }
    let report = predictions.report(&options(Some(SliceBy::AutoPrefix)));
    let report = report.unwrap();
    let judged: Vec<&str> = report.slices.iter().map(|s| s.slice.as_str()).collect();
    assert_eq!(judged, ["en"]);
    let json: Value = serde_json::from_str(&report.to_json().unwrap()).unwrap();
    assert_eq!(json["slices_left_out"], 2);
    assert_eq!(json["slice_items_left_out"], 3);
    let note = "Slices without a judged answer are left out: 2, with 3 of 5 items.";
    assert!(report.to_table().contains(note), "{}", report.to_table());
    assert!(report.to_markdown().contains(note));
}

#[test]
fn noul_thresholds_weigh_both_mistakes() {
    let q = Question::new_noul("Is it?");
    let rows = [
        (0.9, true),
        (0.7, false),
        (0.6, true),
        (0.3, true),
        (0.1, false),
    ];
    let rows = rows.map(|(p, gold)| (json!(gold), noul(p)));
    let thresholds = |weights: &[(&str, f64)]| {
        let report = evaluate_with(&q, &rows, 1, weights).report;
        report.questions["q"].thresholds.clone().unwrap()
    };
    let point = |p: &OperatingPoint| (p.threshold, p.precision, p.recall, p.cost);

    let even = thresholds(&[]);
    assert_eq!(
        point(&even.at_half),
        (0.5, Some(2.0 / 3.0), Some(2.0 / 3.0), 0.4)
    );
    let best = even.best_f1.as_ref().unwrap();
    assert_eq!(point(best), (0.3, Some(0.75), Some(1.0), 0.2));
    close(best.f1, 6.0 / 7.0);
    assert_eq!(point(&even.lowest_cost), (0.3, Some(0.75), Some(1.0), 0.2));
    // A wrong true costs 4: only 0.9 is worth it.
    let costly = thresholds(&[("false", 4.0)]);
    assert_eq!(
        (costly.false_positive_cost, costly.false_negative_cost),
        (4.0, 1.0)
    );
    assert_eq!(
        point(&costly.lowest_cost),
        (0.9, Some(1.0), Some(1.0 / 3.0), 0.4)
    );

    // The classifier's cost weights move its probability: 4 * 0.4 / (4 * 0.4 + 0.6) = 0.7273. The
    // answer is what the weights ask for, and the probability metrics use the model's own 0.4.
    let judge = QuestionJudge::new("q", &q, &BTreeMap::from([("true".to_string(), 4.0)]));
    let gold = judge.gold(Some(&json!(false))).unwrap().unwrap();
    let judged = judge.judge(&noul(0.7273), &gold).unwrap();
    assert_eq!(judged.predicted, [1]);
    assert!((judged.brier.unwrap() - 0.16).abs() < 1e-4, "{judged:?}");
    assert!((judged.confidence - 0.4).abs() < 1e-4, "{judged:?}");
    assert!(
        (judged.nll.unwrap() + 0.6f64.ln()).abs() < 1e-3,
        "{judged:?}"
    );
}

#[test]
fn bootstrap_intervals_resample_clusters() {
    let q = labels(&["a", "b"]);
    let half_width = |[low, high]: Interval| (high - low) / 2.0;
    // 400 answers, 70% right. In groups of 4 equal answers they weigh as much as 100 answers.
    for (group, independent) in [(1, 400.0), (4, 100.0)] {
        let rows: Vec<_> = (0..400)
            .map(|i| {
                let p = 0.6 + f64::from(i / 4 % 7) / 20.0;
                let gold = if i / 4 % 10 < 7 { "a" } else { "b" };
                (json!(gold), choice(&[("a", p), ("b", 1.0 - p)]))
            })
            .collect();
        let evaluation = evaluate_with(&q, &rows, group, &[]);
        let m = &evaluation.report.overall;
        assert_eq!(evaluation.report.clusters, 400 / group);
        close(m.accuracy, 0.7);
        let [low, high] = m.accuracy_ci95.unwrap();
        assert!(low < 0.7 && 0.7 < high);
        // The standard error of a share, times 1.96.
        let want = 1.96 * (0.7f64 * 0.3 / independent).sqrt();
        let got = half_width([low, high]);
        assert!((got / want - 1.0).abs() < 0.1, "{group}: {got} vs {want}");
        for (value, interval) in [
            (m.macro_f1, m.macro_f1_ci95),
            (m.weighted_f1, m.weighted_f1_ci95),
            (m.nll, m.nll_ci95),
        ] {
            let ([low, high], value) = (interval.unwrap(), value.unwrap());
            assert!(low < value && value < high, "{low} {value} {high}");
        }

        let options = |bootstrap_samples, seed| EvalOptions {
            bootstrap_samples,
            seed,
            slice_by: None,
        };
        let interval = |options| {
            let report = evaluation.predictions.report(&options).unwrap();
            report.overall.accuracy_ci95
        };
        assert_eq!(interval(options(1000, 42)), Some([low, high]));
        assert_ne!(interval(options(1000, 7)), Some([low, high]));
        assert_eq!(interval(options(0, 42)), None);
    }
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("lemmata_eval_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// With few resamples, which keeps a debug build quick.
fn options(slice_by: Option<SliceBy>) -> EvalOptions {
    EvalOptions {
        bootstrap_samples: 100,
        slice_by,
        ..EvalOptions::default()
    }
}

fn report_json(predictions: &Predictions, slice_by: Option<SliceBy>) -> String {
    let report = predictions.report(&options(slice_by)).unwrap();
    report.to_json().unwrap()
}

/// Evaluate the first `limit` items of a data file, and check that the predictions file alone
/// gives the same reports.
fn evaluate_and_rebuild(config: ClassifierConfig, limit: usize, dir: &Path) -> Evaluation {
    let data = Path::new("data/system1_golden_benchmark.jsonl");
    let mut items = FileSource::new(data).read_items().unwrap();
    items.truncate(limit);
    let schema = Path::new("schema/system1_benchmark_questions.json");
    let questions = load_questions_from_file(schema).unwrap();
    let classifier = LayaClassifier::new(config);
    let engine = EvalEngine::new(&classifier, options(None));
    let engine = engine.with_data_file(data).unwrap();
    let evaluation = engine.evaluate(&items, &questions).unwrap();

    let path = dir.join("new/predictions.jsonl");
    write_predictions(&path, &evaluation.predictions).unwrap();
    let read = read_predictions(&path).unwrap();
    assert_eq!(
        read.header.data_sha256,
        Some(file_sha256_hex(data).unwrap())
    );
    assert_eq!(
        report_json(&read, None),
        evaluation.report.to_json().unwrap()
    );
    for by in [
        SliceBy::AutoPrefix,
        SliceBy::Script,
        SliceBy::LengthBucket,
        SliceBy::Field("event_type".to_string()),
    ] {
        let rebuilt = report_json(&read, Some(by.clone()));
        assert_eq!(rebuilt, report_json(&evaluation.predictions, Some(by)));
    }

    // A saved report reads back.
    let saved = report_json(&read, Some(SliceBy::AutoPrefix));
    let saved: EvalReport = serde_json::from_str(&saved).unwrap();
    close(saved.overall.nll, evaluation.report.overall.nll.unwrap());
    assert_eq!(saved.questions.len(), questions.len());

    // The results that the predictions hold measure the same, without scoring the items again.
    let again = engine.evaluate_results(&items, &questions, &read.results());
    let again = again.unwrap().report.to_json().unwrap();
    assert_eq!(again, evaluation.report.to_json().unwrap());
    evaluation
}

#[test]
fn a_predictions_file_gives_the_same_report() {
    let _turn = BACKEND.lock().unwrap_or_else(|e| e.into_inner());
    set_backend(Backend::Mock);
    let dir = temp_dir("mock");
    let config = ClassifierConfig::with_checkpoint(Checkpoint::English);
    let Evaluation {
        predictions,
        report,
    } = evaluate_and_rebuild(config.clone(), 24, &dir);
    assert!(report.model.starts_with("mock:"), "{}", report.model);
    assert_eq!((report.items, report.overall.sample_count), (24, 72));
    assert!(report.overall.score_mae.is_some() && report.overall.roc_auc.is_some());
    assert!(report.overall.micro_f1.is_none());
    // The overall macro-F1 is the mean over the three questions.
    let macro_f1 = report.questions.values().filter_map(|q| q.metrics.macro_f1);
    close(report.overall.macro_f1, macro_f1.sum::<f64>() / 3.0);

    let by_prefix = options(Some(SliceBy::AutoPrefix));
    let slices = predictions.report(&by_prefix).unwrap().slices;
    let names: Vec<&str> = slices.iter().map(|s| s.slice.as_str()).collect();
    assert_eq!(names, ["en", "long", "multi", "neg", "struct"]);
    let judged: usize = slices.iter().map(|s| s.metrics.sample_count).sum();
    assert_eq!(judged, 72);

    let multi_label = ClassifierConfig {
        multi_label: true,
        ..config
    };
    let report = evaluate_and_rebuild(multi_label, 24, &dir).report;
    assert!(report.overall.micro_f1.is_some() && report.overall.exact_match.is_some());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_predictions_file_gives_the_same_report_on_real_weights() {
    let _turn = BACKEND.lock().unwrap_or_else(|e| e.into_inner());
    let installed = Checkpoint::all().iter().find(|c| native_available(**c));
    let Some(checkpoint) = installed else {
        eprintln!("skipping: no native weights installed");
        return;
    };
    set_backend(Backend::Native);
    let dir = temp_dir("native");
    let config = ClassifierConfig::with_checkpoint(*checkpoint);
    // A few items, which a CPU scores in seconds.
    let report = evaluate_and_rebuild(config, 6, &dir).report;
    set_backend(Backend::Mock);
    assert!(!report.model.starts_with("mock:"), "{}", report.model);
    assert_eq!(report.overall.sample_count, 18);
    assert!(report.overall.accuracy > Some(0.5), "{}", report.to_table());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_predictions_file_shares_no_temporary_file() {
    let dir = temp_dir("temporary");
    let predictions = evaluate(&levels(3), &[(json!(1), score(&[0.1, 0.8, 0.1]))]).predictions;
    // Another run writes `answers.multilingual` now. The folder stands for its unfinished file, which
    // had this name for every `answers.*`.
    std::fs::create_dir(dir.join("answers.jsonl.tmp")).unwrap();
    let path = dir.join("answers.english");
    write_predictions(&path, &predictions).unwrap();
    assert_eq!(read_predictions(&path).unwrap().rows.len(), 1);
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn predictions_are_compared_only_on_the_same_data_and_schema() {
    let a = choice(&[("a", 0.7), ("b", 0.3)]);
    let b = choice(&[("a", 0.2), ("b", 0.8)]);
    let q = labels(&["a", "b"]);
    let one = evaluate(&q, &[(json!("a"), a.clone()), (json!("b"), a.clone())]).predictions;
    let other_model = evaluate(&q, &[(json!("a"), b.clone()), (json!("b"), b)]).predictions;
    one.ensure_comparable(&other_model).unwrap();

    let other_gold = evaluate(&q, &[(json!("a"), a.clone()), (json!("a"), a.clone())]);
    let error = one.ensure_comparable(&other_gold.predictions).unwrap_err();
    assert!(error.to_string().contains("different data"), "{error}");
    let other_schema = Question::new_choice("Choose.", vec!["a".into(), "b".into()]);
    let other_schema = evaluate(&other_schema, &[(json!("a"), a.clone()), (json!("b"), a)]);
    let error = one
        .ensure_comparable(&other_schema.predictions)
        .unwrap_err();
    assert!(error.to_string().contains("different schema"), "{error}");
    let mut shuffled = one.clone();
    shuffled.rows.reverse();
    assert!(one.ensure_comparable(&shuffled).is_err());

    // Damaged files say what is wrong with them.
    let dir = temp_dir("damaged");
    let path = dir.join("p.jsonl");
    write_predictions(&path, &one).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    for (damaged, message) in [
        (lines[..2].join("\n"), "has 1 of 2 predictions"),
        (lines[1..].join("\n"), "not a predictions file"),
        (String::new(), "not a predictions file"),
        (text.replace("\"version\":1", "\"version\":2"), "format 2"),
        (format!("{}\n{{\n{}", lines[0], lines[2]), "line 2"),
    ] {
        std::fs::write(&path, damaged).unwrap();
        let error = read_predictions(&path).unwrap_err().to_string();
        assert!(error.contains(message), "{error}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn results_that_do_not_fit_the_items_or_the_schema_are_refused() {
    let questions = BTreeMap::from([("q".to_string(), labels(&["a", "b"]))]);
    let classifier = LayaClassifier::with_checkpoint(Checkpoint::English);
    let engine = EvalEngine::new(&classifier, EvalOptions::default());
    let items = [DataItem::new("x", json!("text"), "test")];
    let result = |id: &str, answers: &[(&str, DecisionAnswer)]| {
        let answers = answers.iter().map(|(q, a)| (q.to_string(), a.clone()));
        let result = DecisionResult {
            model: "test".to_string(),
            answers: answers.collect(),
            input_tokens: 1,
            latency_ms: 1.0,
        };
        vec![(id.to_string(), result)]
    };
    let good = choice(&[("a", 0.7), ("b", 0.3)]);
    engine
        .evaluate_results(&items, &questions, &result("x", &[("q", good.clone())]))
        .unwrap();
    for (results, message) in [
        (Vec::new(), "0 results for 1 items"),
        (result("y", &[("q", good.clone())]), "is for item 'y'"),
        (result("x", &[("q", noul(0.5))]), "Noul answer to a Choice"),
        (result("x", &[("q", choice(&[("z", 1.0)]))]), "no label 'z'"),
        (result("x", &[("q", choice(&[("a", 1.0)]))]), "for 'b'"),
        (
            result("x", &[("q", choice(&[("a", 1.5), ("b", 0.0)]))]),
            "not a number from 0 to 1",
        ),
    ] {
        let error = engine.evaluate_results(&items, &questions, &results);
        let error = format!("{:#}", error.unwrap_err());
        assert!(error.contains(message), "{error}");
    }
}

#[test]
fn gates_and_their_table_agree() {
    // 8 of 10 right at confidence 0.9: accuracy 0.8, ECE 0.1.
    let rows: Vec<_> = (0..10)
        .map(|i| {
            let gold = if i < 8 { "a" } else { "b" };
            (json!(gold), choice(&[("a", 0.9), ("b", 0.1)]))
        })
        .collect();
    let report = evaluate(&labels(&["a", "b"]), &rows).report;
    let baseline = |accuracy: f64, ece: f64| Baseline {
        accuracy: Some(accuracy),
        ece: Some(ece),
        ..Baseline::from(&report)
    };
    let failures = |gates: Gates| {
        let gate = check_gates(&report, &gates);
        let failures: Vec<String> = gate.failures().iter().map(|f| f.to_string()).collect();
        for text in [gate.to_table(), gate.to_markdown()] {
            assert_eq!(text.matches("FAIL").count(), failures.len(), "{text}");
            assert!(failures.iter().all(|f| text.contains(f)), "{text}");
        }
        failures
    };
    let none: Vec<String> = Vec::new();

    let gates = Gates {
        min_accuracy: Some(0.8),
        min_macro_f1: Some(0.4),
        max_ece: Some(0.1),
        max_nll: Some(1.0),
        ..Gates::default()
    };
    assert_eq!(failures(gates.clone()), none, "a bound itself passes");
    let missed = failures(Gates {
        min_accuracy: Some(0.81),
        max_ece: Some(0.09),
        ..gates.clone()
    });
    assert_eq!(
        missed,
        [
            "accuracy is 0.8000. The gate needs >= 0.81.",
            "ece is 0.1000. The gate needs <= 0.09."
        ]
    );

    // A drop or an ECE rise within --max-regression passes, in the table too.
    let compare = |accuracy, ece, max_regression, max_ece| {
        failures(Gates {
            baseline: Some(baseline(accuracy, ece)),
            max_regression,
            max_ece,
            ..Gates::default()
        })
    };
    assert_eq!(compare(0.85, 0.1, 0.05, None), none);
    assert_eq!(compare(0.8, 0.05, 0.05, None), none);
    assert_eq!(
        compare(0.8, 0.08, 0.0, None),
        none,
        "0.02 is allowed always"
    );
    let missed = compare(0.85, 0.05, 0.01, None);
    assert_eq!(
        missed,
        [
            "accuracy went from 0.8500 to 0.8000. The gate needs >= 0.84.",
            "ece went from 0.0500 to 0.1000. The gate needs <= 0.07."
        ]
    );
    // An absolute bound fails beside a baseline that passes.
    assert_eq!(compare(0.8, 0.1, 0.0, Some(0.05)).len(), 1);

    // A metric that does not apply, and a bound that is not a number, never pass.
    let unlabelled = evaluate(
        &labels(&["a", "b"]),
        &[(Value::Null, choice(&[("a", 0.9), ("b", 0.1)]))],
    );
    let gate = check_gates(&unlabelled.report, &gates);
    assert_eq!(gate.failures().len(), 4);
    assert!(gate.failures()[0].starts_with("accuracy was not measured"));
    let not_a_number = Gates {
        min_accuracy: Some(f64::NAN),
        ..Gates::default()
    };
    assert_eq!(failures(not_a_number).len(), 1);

    // A saved report is a baseline, and so are the metrics that --save-baseline wrote before.
    let dir = temp_dir("baseline");
    let path = dir.join("baseline.json");
    std::fs::write(&path, report.to_json().unwrap()).unwrap();
    let saved = Baseline::read(&path).unwrap();
    assert_eq!(saved.macro_f1, report.overall.macro_f1);
    let gate = check_gates(
        &report,
        &Gates {
            baseline: Some(saved),
            ..Gates::default()
        },
    );
    assert!(gate.failures().is_empty() && !gate.other_data);
    let old = json!({"accuracy": 0.8, "soft_accuracy": 0.7, "brier_score": 0.2, "ece": 0.2,
        "act_escalate_rate": 0.0, "sample_count": 10, "avg_confidence": 0.9, "avg_latency_ms": 1.0});
    std::fs::write(&path, old.to_string()).unwrap();
    let old = Baseline::read(&path).unwrap();
    // Its other metrics were defined in another way.
    assert_eq!(
        (old.accuracy, old.ece, old.brier_score, old.soft_accuracy),
        (Some(0.8), None, None, None)
    );
    // A schema of scores has no ECE. A baseline that has one says nothing about it.
    let scores = evaluate(&levels(3), &[(json!(1), score(&[0.1, 0.8, 0.1]))]).report;
    let other = baseline(0.8, 0.1);
    for (max_ece, failed) in [(None, 0), (Some(0.5), 1)] {
        let baseline = Some(other.clone());
        let gates = Gates {
            baseline,
            max_ece,
            ..Gates::default()
        };
        let gate = check_gates(&scores, &gates);
        assert_eq!(gate.failures().len(), failed, "{}", gate.to_table());
        let reason = "ece was not measured, because it does not apply";
        assert!(gate.failures().iter().all(|f| f.starts_with(reason)));
    }
    std::fs::write(&path, "{}").unwrap();
    assert!(Baseline::read(&path).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn csv_and_markdown_keep_odd_labels_in_their_cells() {
    let odd = "x|y, \"z\"";
    let q = Question::new_choice("Pick.", vec![odd.to_string(), "b".to_string()]);
    let a = choice(&[(odd, 0.7), ("b", 0.3)]);
    let report = evaluate(&q, &[(json!(odd), a.clone()), (json!("b"), a)]).report;

    let text = report.to_csv().unwrap();
    let mut csv = csv::Reader::from_reader(text.as_bytes());
    let records: Vec<csv::StringRecord> = csv.records().map(|r| r.unwrap()).collect();
    let find = |scope: &str, label: &str, metric: &str| {
        let mut found = records
            .iter()
            .filter(|r| &r[0] == scope && &r[2] == label && &r[3] == metric);
        found.next().unwrap()[4].to_string()
    };
    assert_eq!(find("overall", "", "accuracy"), "0.5");
    assert_eq!(find("overall", "", "score_mae"), "", "not 0");
    assert_eq!(find("label", odd, "precision"), "0.5");

    let markdown = report.to_markdown();
    assert!(markdown.contains("## Labels of q"), "{markdown}");
    let row = markdown
        .lines()
        .find(|l| l.contains("x\\|y, \"z\"") && l.contains("0.5000"));
    let cells = row.unwrap().replace("\\|", "").matches('|').count();
    let header = markdown.lines().find(|l| l.contains("Gold label")).unwrap();
    assert_eq!(cells, header.replace("\\|", "").matches('|').count());
}

const BENCHMARK: [&str; 4] = [
    "--file",
    "data/system1_golden_benchmark.jsonl",
    "--schema",
    "schema/system1_benchmark_questions.json",
];

/// [`run`] on the benchmark.
fn lemmata(command: &str, args: &[&str]) -> (bool, Value, String) {
    run(&[&[command], &BENCHMARK[..], args].concat())
}

/// Runs `lemmata` on the mock with `args`.
fn output(args: &[&str]) -> std::process::Output {
    std::process::Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .args(["--backend", "mock"])
        .args(args)
        .output()
        .unwrap()
}

/// [`output`]: whether it succeeded, the JSON of its output, and its error text.
fn run(args: &[&str]) -> (bool, Value, String) {
    let out = output(args);
    let json = serde_json::from_slice(&out.stdout).unwrap_or_default();
    let errors = String::from_utf8_lossy(&out.stderr).into_owned();
    (out.status.success(), json, errors)
}

#[test]
fn eval_and_timed_eval_save_the_answers_and_fail_on_a_gate() {
    let dir = temp_dir("commands");
    let file = |name: &str| dir.join(name).display().to_string();
    let (tested, reported) = (file("runs/test.jsonl"), file("report.jsonl"));

    let (ok, test, errors) = lemmata("eval", &["--json", "--predictions-out", &tested]);
    assert!(ok, "{errors}");
    // The file gives the numbers that the command printed.
    let predictions = read_predictions(Path::new(&tested)).unwrap();
    let rebuilt = predictions.report(&EvalOptions::default()).unwrap();
    let rebuilt: Value = serde_json::from_str(&rebuilt.to_json().unwrap()).unwrap();
    assert_eq!(rebuilt, test);
    assert!(test["macro_f1"].is_f64() && test.get("gates").is_none());

    // Timed `eval` judges the same answers by the same rules. Every answer escalates from 0.
    let args = ["--format", "json", "--iterations", "1"];
    let more = ["--escalate-threshold", "0", "--predictions-out", &reported];
    let (ok, report, errors) = lemmata("eval", &[&args[..], &more].concat());
    assert!(ok, "{errors}");
    assert_eq!(report["uncertainty"]["act_escalate_rate"], 1.0);
    assert!(test["act_escalate_rate"].as_f64() < Some(1.0));
    for metric in ["accuracy", "nll", "ece", "aurc", "macro_f1"] {
        assert_eq!(report[metric], test[metric], "{metric}");
    }
    let saved = read_predictions(Path::new(&reported)).unwrap();
    predictions.ensure_comparable(&saved).unwrap();

    // Every gate that fails is named, in the error and in the JSON.
    let gates = ["--json", "--min-macro-f1", "0.99", "--max-nll", "0.01"];
    let (ok, failed, errors) = lemmata("eval", &gates);
    assert!(!ok);
    assert_eq!(failed["gates"]["rows"].as_array().unwrap().len(), 2);
    for metric in ["macro_f1 is 0.", "nll is 0."] {
        assert!(errors.contains(metric), "{errors}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_gate_fails_on_data_that_it_cannot_judge() {
    let dir = temp_dir("gated");
    let file = |name: &str, text: &str| {
        std::fs::write(dir.join(name), text).unwrap();
        dir.join(name).display().to_string()
    };
    let baseline = file("baseline.json", r#"{"accuracy": 0.1}"#);
    let on = |data: &str, args: &[&str]| {
        let data = ["--schema", BENCHMARK[3], "--file", data];
        run(&[args, &data[..]].concat())
    };

    // No item: no gate passes, and an older predictions file is not taken for this run's.
    let (empty, answers) = (file("empty.jsonl", ""), file("answers.jsonl", ""));
    for args in [
        &["eval", "--min-accuracy", "0"][..],
        &["eval", "--baseline", &baseline],
        &["eval", "--iterations", "1", "--predictions-out", &answers],
    ] {
        let (ok, _, errors) = on(&empty, args);
        assert!(!ok && errors.contains("no items"), "{args:?}: {errors}");
    }

    // Labels that the schema does not have: the metrics leave them out, but a gate fails.
    let benchmark = std::fs::read_to_string(BENCHMARK[1]).unwrap();
    let (first, others) = benchmark.split_once('\n').unwrap();
    let others = others.replace("\"department\":\"", "\"department\":\"no ");
    let broken = file("broken.jsonl", &format!("{first}\n{others}"));
    let (ok, report, errors) = on(&broken, &["eval", "--json"]);
    assert!(ok, "{errors}");
    let count = format!("{} gold labels", report["invalid_label_count"]);
    for gate in [["--min-accuracy", "0"], ["--baseline", &baseline]] {
        let (ok, json, errors) = on(&broken, &[&["eval", "--json"], &gate[..]].concat());
        assert!(!ok, "{gate:?}");
        for text in [count.as_str(), "item 'en_02', question 'department'"] {
            assert!(errors.contains(text), "{text}: {errors}");
        }
        assert_eq!(json["accuracy"], report["accuracy"]);
        if gate[0] == "--baseline" {
            assert_eq!(json["baseline_diff"]["regressed"], true);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn an_output_does_not_replace_an_input() {
    let dir = temp_dir("inputs");
    let path = |name: &str| dir.join(name).display().to_string();
    let (data, schema, baseline) = (path("train.jsonl"), path("schema.json"), path("base.json"));
    std::fs::copy(BENCHMARK[1], &data).unwrap();
    std::fs::copy(BENCHMARK[3], &schema).unwrap();
    std::fs::write(&baseline, r#"{"accuracy": 0.1}"#).unwrap();
    let link = path("link.jsonl");
    std::os::unix::fs::symlink(&data, &link).unwrap();
    let read = || [&data, &schema, &baseline].map(|p| std::fs::read_to_string(p).unwrap());
    let before = read();

    let report = [
        "eval",
        "--iterations",
        "1",
        "--file",
        &data,
        "--schema",
        &schema,
    ];
    let test = ["eval", "--file", &data, "--schema", &schema];
    let test = [&test[..], &["--baseline", &baseline]].concat();
    let paired = ["compare", "--paired", "-k", "multilingual", "-f", &data];
    let folder = ["eval", "--data-dir", dir.to_str().unwrap()];
    let new = path("new.json");
    let twice = [&test[..], &["--output", &new]].concat();
    for (command, output, target) in [
        (&test[..], "--predictions-out", &data),
        (&test, "--predictions-out", &baseline),
        (&test, "--html-out", &schema),
        (&test, "--save-baseline", &path("./train.jsonl")),
        (&report[..], "--output", &link),
        (&report[..], "--predictions-out", &data),
        (&paired[..], "--output", &link),
        (&folder[..], "--output", &data),
        (&folder[..], "--save-baseline", &data),
        // The file of another output, which does not exist yet.
        (&twice, "--save-baseline", &path("./new.json")),
        (&twice, "--predictions-out", &new),
    ] {
        let (ok, _, errors) = run(&[command, &[output, target]].concat());
        let refused = format!("{output} would replace ");
        assert!(!ok && errors.contains(&refused), "{refused}: {errors}");
    }
    assert!(!Path::new(&new).exists());

    let file = format!("--file {data} --schema {schema}");
    let folder = format!("--data-dir {}", dir.display());
    let mut not_refused = Vec::new();
    for (command, output) in [
        (format!("classify {file}"), "--output"),
        (format!("classify {folder}"), "--output"),
        (format!("ensemble {folder}"), "--output"),
        (format!("calibrate {file}"), "--export-config"),
        (format!("calibrate {folder}"), "--export-config"),
        (format!("taxonomy run {file}"), "--output"),
        (format!("defer fit {file}"), "--export-policy"),
        (format!("ood fit {file}"), "--output"),
        (
            format!("ood score --file {data} --profile {baseline}"),
            "--output",
        ),
        (
            format!("probe fit --data {data} --schema {schema}"),
            "--output",
        ),
        (format!("schema infer --data {data}"), "--output"),
        (format!("conformal fit {file}"), "--output"),
        (
            format!("conformal predict --file {data} --profile {baseline}"),
            "--output",
        ),
        (format!("dataset import --file {data}"), "--output"),
        (
            format!("dataset import --dir {}", dir.display()),
            "--output",
        ),
        (
            format!("teacher select --unlabeled {data} --schema {schema} --split-dir splits"),
            "--output",
        ),
        (
            format!("teacher label --queue {data} --schema {schema} --teacher mock:first"),
            "--output",
        ),
    ] {
        let args: Vec<&str> = command.split(' ').chain([output, &data]).collect();
        let (ok, _, errors) = run(&args);
        if ok || !errors.contains(&format!("{output} would replace ")) {
            not_refused.push(format!("{command}: {errors}"));
        }
    }
    assert!(not_refused.is_empty(), "{not_refused:#?}");
    let split = format!("dataset split {file} --out-dir {}", dir.display());
    let (ok, _, errors) = run(&split.split(' ').collect::<Vec<_>>());
    assert!(
        !ok && errors.contains("--out-dir would replace "),
        "{errors}"
    );
    assert_eq!(read(), before);
    // A missing input is reported as missing.
    let (ok, _, errors) = run(&["eval", "--file", &new, "--output", &new]);
    assert!(!ok && !errors.contains("would replace"), "{errors}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A link stays a link, and the file behind it gets the output. `/dev/stdout` is a pipe here.
#[cfg(unix)]
#[test]
fn an_output_can_be_a_link_or_a_pipe() {
    let dir = temp_dir("linked");
    let path = |name: &str| dir.join(name).display().to_string();
    let (file, link) = (path("report-1"), path("latest"));
    std::os::unix::fs::symlink(&file, &link).unwrap();
    let eval = [&["eval"], &BENCHMARK[..]].concat();
    let paired = "compare --paired -k multilingual --bootstrap-samples 50 --permutations 50";
    let paired: Vec<&str> = paired.split(' ').chain(BENCHMARK).collect();
    for (command, flag, text) in [
        (&eval, "--output", "\"macro_f1\""),
        (&eval, "--html-out", "<html"),
        (&eval, "--predictions-out", "\"schema_sha256\""),
        (&eval, "--save-baseline", "\"macro_f1\""),
        (&paired, "--output", "\"candidates_compared\""),
    ] {
        std::fs::write(&file, "the last run").unwrap();
        let (ok, _, errors) = run(&[&command[..], &[flag, &link]].concat());
        assert!(ok && Path::new(&link).is_symlink(), "{flag}: {errors}");
        assert!(std::fs::read_to_string(&file).unwrap().contains(text));
        let out = output(&[&command[..], &[flag, "/dev/stdout"]].concat());
        let printed = String::from_utf8_lossy(&out.stdout);
        assert!(printed.contains(text) && out.status.success(), "{out:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_run_that_fails_its_gates_does_not_become_the_baseline() {
    let dir = temp_dir("kept_baseline");
    let path = dir.join("baseline.json");
    let name = path.display().to_string();
    let args = ["--json", "--baseline", &name, "--save-baseline", &name];
    let best = r#"{"accuracy": 1.0, "ece": 0.01}"#;
    std::fs::write(&path, best).unwrap();
    let (ok, _, errors) = lemmata("eval", &args);
    assert!(
        !ok && errors.contains("accuracy went from 1.0000"),
        "{errors}"
    );
    assert_eq!(std::fs::read_to_string(&path).unwrap(), best);

    // A run that passes does. The ECE of an old baseline is another metric, and is not compared.
    std::fs::write(&path, r#"{"accuracy": 0.5, "ece": 0.01}"#).unwrap();
    let (ok, report, errors) = lemmata("eval", &args);
    assert!(ok && errors.contains("Save the baseline again"), "{errors}");
    let diff = &report["baseline_diff"];
    let gain = report["accuracy"].as_f64().unwrap() - 0.5;
    assert!((diff["accuracy_delta"].as_f64().unwrap() - gain).abs() < 1e-4);
    assert!(diff["current_ece"].is_f64() && diff["baseline_ece"].is_null());
    let (ok, report, errors) = lemmata("eval", &args);
    assert!(
        ok && !errors.contains("Save the baseline again"),
        "{errors}"
    );
    let diff = report["baseline_diff"].as_object().unwrap();
    for metric in ["accuracy", "soft_accuracy", "ece", "brier"] {
        assert_eq!(diff[&format!("{metric}_delta")], 0.0, "{metric}");
    }
    for metric in ["accuracy", "ece", "brier"] {
        let [before, now] = ["baseline", "current"].map(|run| &diff[&format!("{run}_{metric}")]);
        assert!(before.is_f64() && before == now, "{metric}");
    }
    let saved = Baseline::read(&path).unwrap().accuracy;
    assert_eq!(saved, report["accuracy"].as_f64());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bench_times_one_request_or_a_batch() {
    let run = |args: &[&str]| {
        let args = [&["--json", "--iterations", "2", "--warmup", "1"], args].concat();
        let (ok, json, errors) = lemmata("bench", &args);
        assert!(ok, "{errors}");
        json
    };
    let (one, batch) = (run(&[]), run(&["--mode", "batched"]));
    let items = one["total_items"].as_u64().unwrap();
    for (json, mode) in [(&one, "sequential"), (&batch, "batched")] {
        assert_eq!(json["mode"], mode);
        assert_eq!(json["total_items"], items);
        for rate in ["items_per_sec", "decisions_per_sec", "tokens_per_sec"] {
            assert!(json[rate].as_f64().unwrap() > 0.0, "{mode}: {rate}");
        }
        // The mock runs on no GPU.
        assert!(json["peak_vram_mib"].is_null() && json["gpu_batch"].is_null());
        #[cfg(unix)]
        assert!(json["peak_rss_mib"].as_f64().unwrap() > 1.0);
    }
    // An item of a batch has no latency of its own.
    assert!(one["latency_p50_ms"].is_f64() && batch["latency_p50_ms"].is_null());

    let cold = run(&["--include-cold-load"]);
    assert_eq!(cold["total_items"], items + 1);
    assert_eq!(cold["cold_load_included"], true);
}

#[test]
fn the_web_page_draws_the_curves_and_runs_nothing() {
    // Two false items score below three true ones, so one threshold separates them.
    let urgent = Question::new_noul("Is it urgent?");
    let answers = [
        (false, 0.1),
        (false, 0.3),
        (true, 0.4),
        (true, 0.7),
        (true, 0.9),
    ];
    let page = evaluate(&urgent, &answers.map(|(gold, p)| (json!(gold), noul(p))));
    let page = page.to_html().unwrap();
    // ROC curve, Precision-Recall curve, Reliability diagram, and Accuracy-Coverage curve are drawn.
    assert!(
        page.contains("ROC curve, area 1.000")
            && page.contains("Precision-recall curve, area 1.000")
            && page.contains("Confidence against truth.")
            && page.contains("Accuracy when answering alone.")
            && page.contains("Equal-weight precision-recall score across labels. 1 is perfect."),
        "{page}"
    );
    // Track table uses unified 0 % .. 100 % scale and strict CSP.
    assert!(page.contains("class=\"track-table\""));
    assert!(page.contains("default-src 'none'"));

    // Text of the data stays text, and the page loads nothing.
    let bad = "<script>alert('1')</script>\" onmouseover=\"x javascript:alert(1)";
    let choice_of = Question::new_choice("Pick.", vec![bad.to_string(), "b".to_string()]);
    let answer = choice(&[(bad, 0.7), ("b", 0.3)]);
    let page = evaluate(
        &choice_of,
        &[(json!(bad), answer.clone()), (json!("b"), answer)],
    );
    let page = page.to_html().unwrap();
    assert!(page.contains("&lt;script&gt;alert(&#39;1&#39;)&lt;/script&gt;"));
    assert!(page.contains("--html-examples"));
    for active in [
        "<script",
        "http://",
        "https://",
        "src=",
        "url(",
        "@import",
        "onmouseover=\"x",
    ] {
        assert!(!page.contains(active), "found disallowed {active}");
    }

    // Without a gold label there is nothing to draw, and no metric is 0 or NaN.
    let unlabelled = evaluate(
        &urgent,
        &[(Value::Null, noul(0.9)), (Value::Null, noul(0.2))],
    );
    let page = unlabelled.to_html().unwrap();
    assert!(
        page.contains("No judged answers on this split.")
            && page.contains("–")
            && !page.contains("NaN")
            && !page.contains("ROC curve")
    );

    // High-cardinality (> 10 labels) replaces the N x N matrix with top mix-ups + 0.0..1.0 F1 track.
    let labels: Vec<String> = (0..12).map(|i| format!("category_label_{i:02}")).collect();
    let many = Question::new_choice("Topic?", labels.clone());
    let rows: Vec<_> = labels
        .iter()
        .enumerate()
        .map(|(i, lbl)| {
            let pred_idx = (i + 1) % labels.len();
            let probs: Vec<(&str, f64)> = labels
                .iter()
                .enumerate()
                .map(|(j, l)| (l.as_str(), if j == pred_idx { 0.89 } else { 0.01 }))
                .collect();
            (json!(lbl), choice(&probs))
        })
        .collect();
    let page = evaluate(&many, &rows).to_html().unwrap();
    assert!(
        page.contains("Hardest labels (lowest F1)")
            && page.contains("Top mix-up pairs")
            && page.contains("0.25")
            && page.contains("0.75")
            && !page.contains("<table class=\"matrix\">")
    );
}
