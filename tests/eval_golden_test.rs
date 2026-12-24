//! Golden numbers for every loop that scores decisions against labels.
//!
//! Each of these loops has its own scoring code. They will move to one shared `EvalEngine`, and
//! this file makes sure that a number changes only on purpose. Every loop in `LOOPS` runs on the
//! cases of `tests/fixtures/eval_golden/cases.json`, and its report must equal the committed one.
//!
//! - `golden_mock.json` comes from the keyword mock, which needs no weights. Platforms differ in
//!   the last digit of `exp`, `ln`, and `powf`, and that moves no number here by more than 2e-6.
//!   It could turn a tie into another answer where `experiment` computes the probabilities again
//!   from the logits, so the tied logits in the `literal` case are 1e-9 apart.
//! - `golden_native.json` comes from the weights in `models/laya`, on the CPU. A GPU
//!   (`LEMMATA_DEVICE`) or another CPU must agree to 2e-3, as in `native_consistency_test.rs`.
//!   The test does nothing without the weights.
//!
//! To change a number on purpose, run `LEMMATA_BLESS=1 cargo test --test eval_golden_test`, read
//! the diff of the golden files, and update the table below in the same commit.
//!
//! Not covered: latency, `ood`, the fits of `probe fit` and `probe refresh`, `climb finalize`, and
//! the metrics in `train.py`.
//!
//! # Metric Spec Table
//!
//! A loop that prints a metric and is not listed agrees with the definition. `test`, `test_slices`,
//! `report`, `ensemble_served`, and the `climb` row of `ledger` score with `EvalEngine`, which
//! follows every definition. So do the accuracy, ECE, and Brier of `compare`.
//!
//! | Metric | Definition | Differs today |
//! |---|---|---|
//! | Noul answer | true when `p >= 0.5` | `calibrate` takes false on a tie |
//! | Two options with equal probability | the first option of the schema wins | |
//! | Score answer is right | `abs(score - y) < 0.5` | `calibrate` takes the most likely level |
//! | Label set is right | the selected set equals the true set | `teacher_audit`: two or more true labels are always wrong, because the teacher may give only one. `experiment`: ignores a true label that is no option. One true label as text: `defer` accepts any set that has it, and `probe_refresh` compares only the first selected label |
//! | A label that the question cannot read: no option, no level of a Score, neither yes nor no | left out of every metric, counted, and reported in one warning | No option: the answer is wrong for `defer` and `probe_refresh`, and not covered for `conformal`. Above the last level: `calibrate` takes the last level, and so does `experiment` for NLL and Brier |
//! | A rate without a decision to score | `None`: `null` in JSON, `N/A` in a table | `compare`: ECE 0.0, and an accuracy of 0.0 in the slice table |
//! | ECE and ACE | one-label Choice and Noul decisions, by the probability of the answer without cost weights | `experiment` takes Scores and label sets when there is no other decision |
//! | NLL | every type, without cost weights, and with 5e-5 as the lowest p. A Score takes the level nearest to its label. A label set takes the mean over its labels | `experiment`: no lowest p, and the weighted Noul probability. `calibrate`: 1e-12 as the lowest p, and it weights the rows |
//! | Brier, one label and Score | sum over the options of `(p - y)^2`, 0 to 2 | |
//! | Brier, Noul | `(p - y)^2`, 0 to 1 | `experiment`, `calibrate`: `2(p - y)^2` |
//! | Brier, label set | mean over the labels of `(p - y)^2`, 0 to 1 | |
//! | AURC | mean risk over all coverages, by the largest option probability, overall and per question. Equal confidences share their average rank | `experiment`: equal confidences keep the input order, and the confidence is the probability of the answer, which is not the largest for some Scores or with cost weights |
//! | Macro-F1 | mean over the questions of every type | `experiment` takes only Choice questions without label sets |
//! | Score soft accuracy | `1 - min(abs(score - y) / max(levels - 1, 1), 1)` | |
//! | Escalation rate | share of all answers, with or without a label. `None` when the model gives no act probability | |
//!
//! These have no agreed definition yet, and the loops disagree:
//!
//! - A label with spaces around it: `probe_refresh` calls the answer wrong. The command itself
//!   trims the labels when it reads them.
//! - Kappa: `compare` pools all questions and unlabelled items. `teacher_audit` gives one kappa per
//!   question.
//! - Risk of an item: 1 minus the smallest confidence of its answers. `defer` takes all answers and
//!   the largest option probability. `experiment` takes the labelled answers and the probability of
//!   the answer.
//! - Accuracy when no item is kept: 0.0.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use anyhow::Result;
use lemmata::benchmark::BenchmarkRunner;
use lemmata::datasource::{DataItem, DataSource, FileSource};
use lemmata::engine::cascade::{CascadeConfig, CascadeRouter, DeferFit};
use lemmata::engine::consensus::{ConsensusEngine, MemberResults};
use lemmata::engine::ledger::{LedgerMetrics, LedgerRecord, Rates, content_id};
use lemmata::engine::paired_eval::{
    CalibrationMode, ExperimentParticipant, PairedExperimentConfig, PairedExperimentRunner,
};
use lemmata::engine::probe::{val_gate, val_metrics};
use lemmata::engine::slicing::{SliceBy, evaluate_slices_with_results};
use lemmata::engine::stats::{StatsEngine, SystemStatsReport};
use lemmata::engine::{
    Baseline, CalibrationTuner, ConformalEngine, EvalEngine, EvalOptions, EvalReport,
    ExperimentRunner, Gates, LayaClassifier, check_gates, fit_label_bias,
};
use lemmata::model::native::{self, Backend, DeviceChoice};
use lemmata::model::{Checkpoint, ModelSpec, Question, QuestionType};
use lemmata::teacher::label::{self, LabelOptions, Teacher};
use serde_json::{Map, Value, json};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/eval_golden");
const TMP: &str = concat!(env!("CARGO_TARGET_TMPDIR"), "/eval_golden");

/// Low, so that a dozen items can certify a deferral threshold.
const TARGET_ACCURACY: f64 = 0.2;
const CONFIDENCE: f64 = 0.8;

/// Timings and timestamps, which change from run to run, and a hash that has the file paths in it.
const VOLATILE: &[&str] = &[
    "avg_latency_ms",
    "calibrated_at",
    "created_at",
    "latency",
    "latency_ms",
    "model_fingerprint",
    "speed",
    "speedup_vs_ref",
    "throughput_decisions_per_sec",
    "throughput_items_per_sec",
    "total_latency_ms",
    "tuning_duration_ms",
];

struct Case {
    name: &'static str,
    questions: BTreeMap<String, Question>,
    items: Vec<DataItem>,
    /// The models under test, the base first.
    specs: Vec<ModelSpec>,
    /// Each model's decisions on the items.
    decisions: MemberResults,
    /// The decisions come from the fixture, so a loop that classifies cannot use this case.
    literal: bool,
}

impl Case {
    fn load(
        name: &'static str,
        dataset: &str,
        families: &[Checkpoint],
        model_dir: Option<&str>,
    ) -> Self {
        let text = std::fs::read_to_string(format!("{FIXTURES}/cases.json")).unwrap();
        let file: Value = serde_json::from_str(&text).unwrap();
        let strings = |v: &Value| -> Vec<String> { serde_json::from_value(v.clone()).unwrap() };
        let data = &file["datasets"][dataset];
        let ids = strings(&data["questions"]);
        let questions: BTreeMap<String, Question> = ids
            .iter()
            .map(|id| {
                let q = file["questions"][id].clone();
                (id.clone(), serde_json::from_value(q).unwrap())
            })
            .collect();
        let rows = data["items"].as_array().unwrap();
        // Read as the commands read a file: the schema says which fields are labels.
        std::fs::create_dir_all(TMP).unwrap();
        let path = format!("{TMP}/{name}.json");
        std::fs::write(&path, data["items"].to_string()).unwrap();
        let items = FileSource::new(path).read_items_for(&questions).unwrap();
        let specs: Vec<ModelSpec> = families
            .iter()
            .map(|&family| ModelSpec {
                family,
                model_dir: model_dir.map(PathBuf::from),
                adapter_dir: None,
            })
            .collect();
        let literal = rows[0].get("decisions").is_some();
        let decisions = specs.iter().enumerate().map(|(m, spec)| {
            if !literal {
                let clf = LayaClassifier::with_model_spec(spec);
                return clf.classify_batch(&items, &questions).unwrap();
            }
            let row = |r: &Value| {
                let answers: Map<String, Value> = ids
                    .iter()
                    .zip(strings(&r["decisions"][m]))
                    .map(|(q, answer)| (q.clone(), file["answers"][answer].clone()))
                    .collect();
                let result = json!({
                    "model": "literal", "answers": answers, "input_tokens": 0, "latency_ms": 0.0,
                });
                let id = r["id"].as_str().unwrap().to_string();
                (id, serde_json::from_value(result).unwrap())
            };
            rows.iter().map(row).collect()
        });
        Self {
            decisions: decisions.collect(),
            name,
            questions,
            items,
            specs,
            literal,
        }
    }

    fn classifier(&self, model: usize) -> LayaClassifier {
        LayaClassifier::with_model_spec(&self.specs[model])
    }

    fn stats(&self) -> Result<SystemStatsReport> {
        StatsEngine::new(self.classifier(0))
            .with_iterations(1)
            .with_warmup(0)
            .evaluate(&self.items, &self.questions)
    }

    fn defer_fit(&self) -> Result<DeferFit> {
        CascadeRouter::fit(
            &self.items,
            &self.questions,
            &self.classifier(0),
            TARGET_ACCURACY,
            CONFIDENCE,
            0.005,
        )
    }
}

type Loop = fn(&Case) -> Result<Value>;

/// Every loop, by the command that runs it, and whether it scores decisions that it is given.
const LOOPS: &[(&str, bool, Loop)] = &[
    ("test", true, test),
    ("test_slices", true, test_slices),
    ("report", false, report),
    ("compare", false, compare),
    ("bench", false, bench),
    ("experiment", true, experiment),
    ("defer_fit", false, defer_fit),
    ("defer_run", true, defer_run),
    ("conformal", false, conformal),
    ("ensemble", true, ensemble),
    ("ensemble_served", false, ensemble_served),
    ("calibrate", false, calibrate),
    ("label_bias", false, label_bias),
    ("probe_refresh", false, probe_refresh),
    ("ledger", false, ledger),
    ("teacher_audit", false, teacher_audit),
];

fn test(c: &Case) -> Result<Value> {
    let score = |m: usize| -> Result<EvalReport> {
        let clf = c.classifier(m);
        let engine = EvalEngine::new(&clf, EvalOptions::default());
        let evaluation = engine.evaluate_results(&c.items, &c.questions, &c.decisions[m])?;
        Ok(evaluation.report)
    };
    let (base, candidate) = (score(0)?, score(1)?);
    let gates = Gates {
        baseline: Some(Baseline::from(&base)),
        max_ece: Some(0.1),
        ..Gates::default()
    };
    // The gate has the candidate's numbers too.
    Ok(json!({"base": base, "gate": check_gates(&candidate, &gates)}))
}

fn test_slices(c: &Case) -> Result<Value> {
    let slices = evaluate_slices_with_results(
        &c.classifier(0),
        &c.items,
        &c.questions,
        &c.decisions[0],
        &SliceBy::AutoPrefix,
    )?;
    Ok(json!({ "slices": slices }))
}

fn report(c: &Case) -> Result<Value> {
    let mut report = json!(c.stats()?);
    // `test` has these numbers.
    report
        .as_object_mut()
        .unwrap()
        .remove("evaluation")
        .unwrap();
    Ok(report)
}

fn compare(c: &Case) -> Result<Value> {
    let (arena, slices) = ExperimentRunner::run_arena_specs_with_slices(
        &c.items,
        &c.questions,
        &c.specs,
        3,
        None,
        None,
        Some(&SliceBy::AutoPrefix),
    )?;
    Ok(json!({"arena": arena, "slices": slices}))
}

fn bench(c: &Case) -> Result<Value> {
    let r = BenchmarkRunner::new(&c.classifier(0))
        .with_warmup(0)
        .run(&c.items, &c.questions, 1)?;
    Ok(json!({"total_items": r.total_items, "total_questions": r.total_questions}))
}

fn experiment(c: &Case) -> Result<Value> {
    let config = PairedExperimentConfig {
        // Without a fit, the raw comparison repeats the calibrated one.
        calibration_mode: match c.literal {
            true => CalibrationMode::Calibrated,
            false => CalibrationMode::Both,
        },
        bootstrap_samples: 200,
        permutations: 200,
        confidence: CONFIDENCE,
        alpha: 0.2,
        target_accuracy: TARGET_ACCURACY,
        slice_by: Some(SliceBy::AutoPrefix),
        warmup_runs: 0,
        top_regressions: 2,
        // Some cases have fewer labelled items than this, and some have more.
        min_promote_units: 10,
        ..PairedExperimentConfig::default()
    };
    let (base, candidate) = (c.classifier(0), c.classifier(1));
    let report = if c.literal {
        PairedExperimentRunner::evaluate_precomputed_pair(
            &config,
            "base",
            "candidate",
            base.config(),
            candidate.config(),
            &c.decisions[0],
            &c.decisions[1],
            &c.items,
            Some((&c.items, &c.decisions[0], &c.decisions[1])),
            &c.questions,
        )?
    } else {
        PairedExperimentRunner::run_paired(
            &config,
            &ExperimentParticipant::new("base", base),
            &ExperimentParticipant::new("candidate", candidate),
            &c.items,
            // Only this case has enough labels for a fit. The cal items are not all the test
            // items, so that a mix-up of the two shows.
            (c.name == "mixed").then(|| &c.items[4..]),
            &c.questions,
            None,
            None,
        )?
    };
    let mut report = json!(report);
    // `primary` repeats the active regime's comparison.
    let regime = report["active_regime"].as_str().unwrap().to_string() + "_comparison";
    assert_eq!(report["primary"], report[&regime]);
    report.as_object_mut().unwrap().remove("primary");
    Ok(report)
}

fn defer_fit(c: &Case) -> Result<Value> {
    let mut fit = c.defer_fit()?;
    // A threshold that keeps the same items as the one below it adds nothing.
    fit.points.dedup_by_key(|p| p.kept);
    Ok(json!(fit))
}

fn defer_run(c: &Case) -> Result<Value> {
    let router = CascadeRouter::new(CascadeConfig::default());
    let routes = c.items.iter().zip(&c.decisions[0]).map(|(item, (_, r))| {
        let d = router.route_with_result(item, r.clone());
        (d.item_id, json!([d.tier, d.risk, d.cost_usd]))
    });
    Ok(Value::Object(routes.collect()))
}

fn conformal(c: &Case) -> Result<Value> {
    let clf = c.classifier(0);
    let questions = c.questions.iter().map(|(qid, q)| {
        let result = ConformalEngine::evaluate(&clf, &c.items, qid, q, 0.2);
        let result = result.map(|(report, sets)| {
            let sets = sets.into_iter();
            let sets = sets.map(|s| (s.id, json!([s.prediction_set, s.is_covered])));
            json!({"report": report, "sets": sets.collect::<Map<_, _>>()})
        });
        (qid.clone(), result.unwrap_or_else(|e| json!(e.to_string())))
    });
    Ok(Value::Object(questions.collect()))
}

fn ensemble(c: &Case) -> Result<Value> {
    let engine = ConsensusEngine::new(c.specs.clone());
    let fit = engine.fit_weights(&c.items, &c.questions, &c.decisions);
    let fit = fit.map_or_else(|e| json!(e.to_string()), |f| json!(f));
    let pool = engine.pool(&c.items, &c.questions, &c.decisions);
    let pool = pool.into_iter().map(|item| {
        let questions = item.questions.into_iter().map(|(qid, q)| {
            let votes = engine.member_names().iter();
            let votes: Vec<_> = votes.map(|m| q.checkpoint_votes.get(m)).collect();
            let answer = json!([
                q.consensus_prediction,
                q.consensus_confidence,
                q.disagreement,
                q.member_entropy,
                q.status,
                votes
            ]);
            (qid, answer)
        });
        (item.item_id, Value::Object(questions.collect()))
    });
    Ok(json!({"fit_weights": fit, "pool": pool.collect::<Map<_, _>>()}))
}

/// `--ensemble`: the pool in place of one model, scored as `test` scores it.
fn ensemble_served(c: &Case) -> Result<Value> {
    let pool = ConsensusEngine::new(c.specs.clone()).with_weights(vec![1.0; c.specs.len()])?;
    let pool = LayaClassifier::new(pool.into_config());
    let engine = EvalEngine::new(&pool, EvalOptions::default());
    let evaluation = engine.evaluate(&c.items, &c.questions)?;
    Ok(json!({ "metrics": evaluation.report.overall }))
}

fn calibrate(c: &Case) -> Result<Value> {
    let (report, config, bias) = CalibrationTuner::with_model_spec(&c.specs[0])
        .with_min_bucket_samples(4)
        .fit_full(&c.items, &c.questions, "golden", true)?;
    let bias = bias.map(|b| json!({"weights": b.weights, "questions": b.questions}));
    Ok(json!({"report": report, "config": config, "label_bias": bias}))
}

fn label_bias(c: &Case) -> Result<Value> {
    let bias = fit_label_bias(&c.classifier(0), &c.items, &c.questions)?;
    Ok(json!({"weights": bias.weights, "questions": bias.questions}))
}

fn probe_refresh(c: &Case) -> Result<Value> {
    let score = |m: usize| val_metrics(&c.classifier(m), &c.items, &c.questions);
    let (current, candidate) = (score(0)?.0, score(1)?.0);
    let (promoted, reason) = val_gate(&current, &candidate, 0.05, 0.05, "model");
    Ok(json!({
        "current": current, "candidate": candidate, "promoted": promoted, "reason": reason,
    }))
}

/// The rows of `climb board`: the numbers of `report`, `defer fit`, and `probe refresh`.
fn ledger(c: &Case) -> Result<Value> {
    let rates = Rates::default();
    // The cost columns come from the latency, so the latency is fixed.
    let mut report = c.stats()?;
    report.speed.latency_avg_ms = 10.0;
    report.speed.latency_p50_ms = 10.0;
    report.speed.latency_p95_ms = 10.0;
    let climb = LedgerRecord::new("climb", "run", "model").with_report(&report, &rates);
    let defer = c.defer_fit().ok().and_then(|mut fit| {
        fit.latencies_ms = vec![10.0, 20.0];
        LedgerRecord::from_defer(&fit, "model", &rates)
    });
    let refresh = val_metrics(&c.classifier(0), &c.items, &c.questions);
    Ok(json!({
        "climb": {"metrics": climb.metrics, "cascade": climb.cascade},
        "defer": defer.map(|d| json!({"metrics": d.metrics, "cascade": d.cascade})),
        "refresh": refresh.ok().map(|(m, _)| LedgerMetrics::from(&m)),
    }))
}

/// The candidate's decisions are the teacher's answers.
fn teacher_audit(c: &Case) -> Result<Value> {
    let dir = Path::new(TMP).join(format!("audit_{}", c.name));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;
    let file = |name: &str| dir.join(name);
    let answers = c.decisions[1].iter().map(|(id, r)| {
        let labels: Map<String, Value> = r
            .answers
            .iter()
            .map(|(q, a)| {
                let label = match a.qtype {
                    QuestionType::Choice => json!(a.choice),
                    QuestionType::Score => json!(a.score.map(f64::round)),
                    QuestionType::Noul => json!(a.noul.map(|p| p >= 0.5)),
                };
                (q.clone(), label)
            })
            .collect();
        format!("{}\n", json!({"id": id, "ground_truth": labels}))
    });
    std::fs::write(file("answers.jsonl"), answers.collect::<String>())?;
    let val = c.items.iter().map(|i| format!("{}\n", json!(i)));
    std::fs::write(file("val.jsonl"), val.collect::<String>())?;
    std::fs::write(file("schema.json"), json!(c.questions).to_string())?;
    std::fs::write(file("queue.jsonl"), "")?;
    let summary = label::run(&LabelOptions {
        queue: file("queue.jsonl"),
        schema: file("schema.json"),
        teacher: Teacher::Cmd(format!("cat '{}'", file("answers.jsonl").display())),
        max_teacher_usd: None,
        min_teacher_confidence: 0.0,
        audit_val: Some(file("val.jsonl")),
        audit_val_sample: c.items.len(),
        min_teacher_val_acc: None,
        round: 1,
        output: file("out.jsonl"),
        audit_cache_dir: file("cache"),
        retry_errors: false,
    })?;
    Ok(json!({ "audit": summary.audit }))
}

/// Every loop's report on every case, as `<loop>/<case>`. `skip` names loops or such pairs.
fn run(cases: &[Case], skip: &[&str]) -> Map<String, Value> {
    let mut golden = Map::new();
    for (name, literal, f) in LOOPS {
        for c in cases.iter().filter(|c| *literal || !c.literal) {
            let path = format!("{name}/{}", c.name);
            if skip.contains(name) || skip.contains(&path.as_str()) {
                continue;
            }
            let report = f(c).unwrap_or_else(|e| {
                let message = format!("{e:#}").replace(TMP, "");
                json!({ "error": message })
            });
            golden.insert(path, stable(report));
        }
    }
    golden
}

/// `v` without its volatile fields, and with its floats at 9 decimals, so a bless on another
/// machine does not rewrite the last digits.
fn stable(v: Value) -> Value {
    match v {
        Value::Object(m) => m
            .into_iter()
            .filter(|(k, _)| !VOLATILE.contains(&k.as_str()))
            .map(|(k, v)| (k, stable(v)))
            .collect(),
        Value::Array(a) => a.into_iter().map(stable).collect(),
        Value::Number(n) if n.is_f64() => json!((n.as_f64().unwrap() * 1e9).round() / 1e9),
        v => v,
    }
}

/// Every scalar (or empty container) in `v`, by its path.
fn leaves(path: String, v: &Value, out: &mut Map<String, Value>) {
    match v {
        Value::Object(m) if !m.is_empty() => {
            for (k, v) in m {
                leaves(format!("{path}.{k}"), v, out);
            }
        }
        Value::Array(a) if !a.is_empty() => {
            for (i, v) in a.iter().enumerate() {
                leaves(format!("{path}[{i}]"), v, out);
            }
        }
        _ => {
            out.insert(path, v.clone());
        }
    }
}

/// The golden file's lines: a value that fits on one line stays whole, and a longer one gives a
/// line to its own scalars and one to each container in it.
fn lines(path: String, v: &Value, out: &mut Vec<String>) {
    let mut line = |v: &Value| out.push(format!("  {}: {v}", json!(path)));
    let short = v.to_string().len() <= 480;
    match v {
        Value::Object(m) if !short => {
            let nested = |v: &Value| v.is_object() || v.is_array();
            let scalars = m.iter().filter(|(_, v)| !nested(v));
            let scalars: Map<_, _> = scalars.map(|(k, v)| (k.clone(), v.clone())).collect();
            if !scalars.is_empty() {
                line(&Value::Object(scalars));
            }
            for (k, v) in m.iter().filter(|(_, v)| nested(v)) {
                lines(format!("{path}.{k}"), v, out);
            }
        }
        Value::Array(a) if !short => {
            for (i, v) in a.iter().enumerate() {
                lines(format!("{path}[{i}]"), v, out);
            }
        }
        _ => line(v),
    }
}

/// Equal, or numbers no more than `tolerance` apart. A text may have such numbers in it, as in
/// `ECE degraded by +0.0228 (0.4772 -> 0.5000)`.
fn same(a: &Value, b: &Value, tolerance: f64) -> bool {
    let close = |a: f64, b: f64| (a - b).abs() <= tolerance;
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => close(a.as_f64().unwrap(), b.as_f64().unwrap()),
        (Value::String(a), Value::String(b)) => {
            let words = |s| str::split(s, [' ', ',', '=', '%', '(', ')', '[', ']']);
            // A number can end a sentence.
            let number = |s: &str| s.trim_end_matches('.').parse::<f64>().ok();
            words(a).count() == words(b).count()
                && words(a).zip(words(b)).all(|(a, b)| {
                    a == b || number(a).zip(number(b)).is_some_and(|(a, b)| close(a, b))
                })
        }
        _ => a == b,
    }
}

/// One line per value that differs between two goldens by more than `tolerance`.
fn diff(want: &Map<String, Value>, got: &Map<String, Value>, tolerance: f64) -> Vec<String> {
    let scalars = |golden: &Map<String, Value>| {
        let mut out = Map::new();
        for (name, report) in golden {
            leaves(name.clone(), report, &mut out);
        }
        out
    };
    let (want, got) = (scalars(want), scalars(got));
    let show = |v: Option<&Value>| v.map_or("nothing".to_string(), Value::to_string);
    let added = got.keys().filter(|k| !want.contains_key(*k));
    want.keys()
        .chain(added)
        .filter(
            |k| !matches!((want.get(*k), got.get(*k)), (Some(a), Some(b)) if same(a, b, tolerance)),
        )
        .map(|k| {
            let (name, path) = k.split_once('.').unwrap_or((k, ""));
            let (of, case) = name.split_once('/').unwrap_or((name, ""));
            format!(
                "loop {of}, case {case}, {path}: expected {}, got {}",
                show(want.get(k)),
                show(got.get(k))
            )
        })
        .collect()
}

fn blessing() -> bool {
    std::env::var_os("LEMMATA_BLESS").is_some()
}

fn check(file: &str, golden: &Map<String, Value>, tolerance: f64, skip: &[&str]) {
    let path = format!("{FIXTURES}/{file}");
    if blessing() {
        let mut out = Vec::new();
        for (name, report) in golden {
            lines(name.clone(), report, &mut out);
        }
        std::fs::write(&path, format!("{{\n{}\n}}\n", out.join(",\n"))).unwrap();
    }
    let committed = std::fs::read_to_string(&path).expect("run once with LEMMATA_BLESS=1");
    let mut want: Map<String, Value> = serde_json::from_str(&committed).unwrap();
    want.retain(|path, _| !skip.contains(&path.split('/').next().unwrap()));
    let diffs = diff(&want, golden, tolerance);
    assert!(
        diffs.is_empty(),
        "{} values differ from {file} (the first 100 follow):\n  {}\nIf every change is intended, rerun with LEMMATA_BLESS=1, and update the Metric Spec Table.",
        diffs.len(),
        diffs[..diffs.len().min(100)].join("\n  ")
    );
}

/// The backend and the working directory (where `models/` is looked up) belong to the process,
/// so one layer runs at a time.
fn enter(backend: Backend, dir: &str) -> MutexGuard<'static, ()> {
    static LAYER: Mutex<()> = Mutex::new(());
    let guard = LAYER.lock().unwrap_or_else(|e| e.into_inner());
    native::set_backend(backend);
    std::env::set_current_dir(dir).unwrap();
    guard
}

/// Model directories for what a built-in checkpoint cannot give: tied probabilities (a huge
/// temperature), probabilities of exactly 0 and 1 (a tiny one), cost weights, and multi-label
/// answers.
fn write_model_dirs() {
    let calibration = |temperature: f64, cost_weights: Value| {
        let metadata = json!({
            "dataset": "", "samples_evaluated": 0, "raw_mean_ece": 0.0, "calibrated_mean_ece": 0.0,
            "improvement_pct": 0.0, "calibrated_at": "",
        });
        json!({
            "checkpoint": "", "temperature": temperature, "temperature_by_options": {},
            "loss_function": "nll", "metadata": metadata, "cost_weights": cost_weights,
        })
    };
    let multi_label = json!({
        "manifest_version": "1", "run_id": "", "status": "completed",
        "hyperparameters": {"multi_label": true},
    });
    for (dir, file, content) in [
        (
            "flat",
            "lemmata_calibration.json",
            calibration(1e9, json!({})),
        ),
        (
            "sharp",
            "lemmata_calibration.json",
            calibration(0.01, json!({})),
        ),
        (
            "weighted",
            "lemmata_calibration.json",
            calibration(1.5, json!({"true": 3.0})),
        ),
        ("multi_label", "training_manifest.json", multi_label),
    ] {
        std::fs::create_dir_all(format!("{TMP}/{dir}")).unwrap();
        std::fs::write(format!("{TMP}/{dir}/{file}"), content.to_string()).unwrap();
    }
}

#[test]
fn mock_numbers_match_the_golden() {
    write_model_dirs();
    let _layer = enter(Backend::Mock, TMP);
    let models = [
        Checkpoint::English,
        Checkpoint::EuroBert,
        Checkpoint::Multilingual,
    ];
    let cases = [
        Case::load("mixed", "mixed", &models, None),
        Case::load("ties", "mixed", &models, Some("flat")),
        Case::load("choice", "choice", &models, Some("sharp")),
        Case::load("noul", "noul", &models, Some("weighted")),
        Case::load("scores", "scores", &models, None),
        Case::load("multi_label", "multi_label", &models, Some("multi_label")),
        Case::load("one_label", "one_label", &models, Some("multi_label")),
        Case::load("unlabelled", "unlabelled", &models, None),
        Case::load("literal", "literal", &models[..2], None),
    ];
    // `experiment` computes the probabilities again from the logits, so the order of equal ones
    // (and with it the AURC) depends on the last digit of the platform's `exp`.
    let mut golden = run(&cases, &["experiment/ties"]);
    // When a digest changes, the decisions changed, and the loops above may only follow them.
    for c in &cases {
        let digests = c.decisions.iter().map(|d| {
            let answers: Map<_, _> = d
                .iter()
                .map(|(id, r)| (id.clone(), json!(r.answers)))
                .collect();
            json!(content_id("decisions", &stable(Value::Object(answers))))
        });
        golden.insert(format!("decisions/{}", c.name), digests.collect());
    }
    // The reports round p-values to 6 decimals, so a last digit in `exp` can move one by 1e-6.
    check("golden_mock.json", &golden, 2e-6, &[]);
}

#[test]
fn real_weight_numbers_match_the_golden() {
    let _layer = enter(Backend::Native, env!("CARGO_MANIFEST_DIR"));
    if blessing() {
        // `LEMMATA_DEVICE` picks where the test runs. The golden always comes from the CPU.
        native::set_device(DeviceChoice::Cpu);
    }
    // The base answers for more loops than the candidate, so it is the smaller model.
    let models = [Checkpoint::Multilingual, Checkpoint::English];
    if let Some(ckpt) = models.iter().find(|c| !native::native_available(**c)) {
        let dir = ckpt.local_dir();
        eprintln!(
            "skipping the real-weight goldens: no weights in {}",
            dir.display()
        );
        return;
    }
    // These repeat the numbers of `calibrate`, `report`, `defer_fit`, and `probe_refresh`.
    let mut skip = vec!["bench", "label_bias", "ledger"];
    if !blessing() && !native::runs_on_gpu() {
        // These run both models again, and two of them also load the weights again. That takes
        // minutes on a busy CPU, so only a GPU checks them.
        skip.extend(["compare", "experiment", "ensemble_served", "probe_refresh"]);
    }
    let golden = run(&[Case::load("laya", "laya", &models, None)], &skip);
    check("golden_native.json", &golden, 2e-3, &skip);
}

#[test]
fn a_changed_missing_or_added_value_is_reported_with_its_path() {
    let golden = |v: Value| v.as_object().unwrap().clone();
    let want = golden(json!({"report/mixed": {"ece": 0.25, "points": [1, 2], "f1": 0.5}}));
    let got = golden(json!({"report/mixed": {"ece": null, "points": [1, 2, 3], "nll": 0.1}}));
    assert_eq!(
        diff(&want, &got, 1e-9),
        [
            "loop report, case mixed, ece: expected 0.25, got null",
            "loop report, case mixed, f1: expected 0.5, got nothing",
            "loop report, case mixed, points[2]: expected nothing, got 3",
            "loop report, case mixed, nll: expected nothing, got 0.1",
        ]
    );
    let near = golden(json!({"report/mixed": {"ece": 0.2501, "points": [1, 2], "f1": 0.5}}));
    assert_eq!(diff(&want, &near, 1e-3), [""; 0]);
    assert_eq!(diff(&want, &near, 1e-9).len(), 1);

    // Numbers in a text get the same tolerance, and its other words must be equal.
    let ece = json!("ECE rose by +0.0228 (0.4772 -> 0.5000), and ΔNLL=-0.3854.");
    for (text, equal) in [
        (
            "ECE rose by +0.0229 (0.4771 -> 0.5000), and ΔNLL=-0.3855.",
            true,
        ),
        (
            "ECE rose by +0.0328 (0.4672 -> 0.5000), and ΔNLL=-0.3854.",
            false,
        ),
        (
            "ECE rose by +0.0228 (0.4772 -> 0.5000), and ΔNLL=-0.4854.",
            false,
        ),
        (
            "ECE fell by +0.0228 (0.4772 -> 0.5000), and ΔNLL=-0.3854.",
            false,
        ),
    ] {
        assert_eq!(same(&ece, &json!(text), 1e-3), equal, "{text}");
    }
}
