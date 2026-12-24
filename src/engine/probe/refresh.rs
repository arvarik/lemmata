//! Tier 1 refresh (`lemmata probe refresh`): refit the probe bundle on gold and teacher rows,
//! fit its temperatures (and a deferral policy) on cal, and promote it only when val does not
//! get worse.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use super::{ProbeBundle, ProbeFitOptions, fit_probe_bundle, is_teacher_row, target_index};
use crate::datasource::DataItem;
use crate::engine::TrainedInputsFilter;
use crate::engine::calibrate::{
    DEFAULT_MIN_BUCKET_SAMPLES, MAX_TEMPERATURE, MIN_TEMPERATURE, ValidationSample,
    compute_bucket_metrics, golden_section_search,
};
use crate::engine::cascade::{CascadeConfig, CascadeRouter};
use crate::engine::classifier::{ClassifierConfig, LayaClassifier};
use crate::engine::metrics::{
    calculate_ece, parse_noul_ground_truth, resolve_ground_truth_for_question, winning_probability,
};
use crate::model::{ChunkStrategy, DecisionAnswer, ModelSpec, Question, QuestionType};

/// The promoted bundle in `--out`.
pub const BUNDLE_FILE: &str = "probe_bundle.json";
/// The deferral policy fitted with the promoted bundle.
pub const POLICY_FILE: &str = "defer_policy.json";
/// The last refresh's report, promoted or not.
pub const REPORT_FILE: &str = "refresh_report.json";

/// What `refresh` fits, and on which files.
#[derive(Debug, Clone)]
pub struct RefreshOptions {
    pub spec: ModelSpec,
    pub questions: BTreeMap<String, Question>,
    /// Holds `train.jsonl`, `cal.jsonl`, and `val.jsonl`. `test.jsonl` is never read.
    pub split_dir: PathBuf,
    /// Teacher-labelled rows, fitted with the train rows.
    pub teacher_data: Vec<PathBuf>,
    pub fit: ProbeFitOptions,
    /// Refit the deferral policy on cal for this accuracy.
    pub target_accuracy: Option<f64>,
    /// Confidence of the deferral policy's accuracy bound.
    pub confidence: f64,
    /// The candidate is promoted when val accuracy drops by at most this much...
    pub max_val_acc_drop: f64,
    /// ...and val NLL rises by at most this much.
    pub max_val_nll_rise: f64,
    /// Where the promoted files and the report live.
    pub out: PathBuf,
}

/// Accuracy, NLL, and ECE on val over every (item, question) pair with a label, macro-F1 as the
/// mean of the questions' macro-F1, and each question's metrics in `questions`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ValMetrics {
    pub accuracy: f64,
    pub macro_f1: f64,
    pub nll: f64,
    pub ece: f64,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub questions: BTreeMap<String, ValMetrics>,
}

/// What a refresh did (`refresh_report.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RefreshReport {
    pub promoted: bool,
    pub reason: String,
    pub candidate: ValMetrics,
    /// The promoted bundle before this refresh, or the model without a probe.
    pub current: ValMetrics,
    pub gold_rows: usize,
    pub teacher_rows: usize,
    pub embedded_new: usize,
    pub embedded_cached: usize,
    pub seconds: f64,
}

/// Answers round probabilities to 1e-4, so a 0 means less than this.
const P_FLOOR: f64 = 5e-5;

/// Fit a candidate bundle on the gold train rows and the teacher rows, fit each probe's
/// temperature on cal (and the deferral policy, with `target_accuracy`), and compare candidate
/// and current on val. The candidate is promoted (`probe_bundle.json`, `defer_policy.json`) only
/// within the allowed accuracy drop and NLL rise; `refresh_report.json` is written either way.
pub fn refresh(opts: &RefreshOptions) -> Result<RefreshReport> {
    let start = Instant::now();
    crate::datasource::trajectory::ensure_split_rewrite(&opts.split_dir)?;
    let read = |path: &Path| -> Result<Vec<DataItem>> {
        if !path.exists() {
            bail!(
                "{} is missing. A refresh reads train, cal, and val.",
                path.display()
            );
        }
        crate::engine::read_dataset_items(path, &opts.questions)
    };
    let split = |name: &str| read(&opts.split_dir.join(format!("{name}.jsonl")));
    let (mut train, cal, val) = (split("train")?, split("cal")?, split("val")?);
    for (name, rows) in [("val", &val), ("cal", &cal)] {
        let teacher: Vec<&str> = rows
            .iter()
            .filter(|r| is_teacher_row(r))
            .map(|r| r.id.as_str())
            .collect();
        if !teacher.is_empty() {
            bail!(
                "{name}.jsonl holds {} teacher-labelled rows ({}). Val and cal must hold human labels only.",
                teacher.len(),
                teacher[..teacher.len().min(5)].join(", ")
            );
        }
    }
    // A teacher row that repeats a val, cal, or test item never trains: val gates, cal
    // calibrates, and test scores the result. A re-split can move a labelled item into them.
    let test = opts.split_dir.join("test.jsonl");
    let mut held_out: Vec<DataItem> = val.iter().chain(&cal).cloned().collect();
    if test.exists() {
        held_out.extend(read(&test)?);
    }
    let held_out = TrainedInputsFilter::from_items(&held_out);
    let mut dropped = Vec::new();
    for path in &opts.teacher_data {
        for row in read(path)? {
            match held_out
                .check_overlap(std::slice::from_ref(&row))
                .has_overlap()
            {
                true => dropped.push(row.id),
                false => train.push(row),
            }
        }
    }
    if !dropped.is_empty() {
        eprintln!(
            "⚠️  Dropped {} teacher rows that repeat val, cal, or test items ({})",
            dropped.len(),
            dropped[..dropped.len().min(5)].join(", ")
        );
    }

    let bundle_path = opts.out.join(BUNDLE_FILE);
    let current = match bundle_path.exists() {
        true => Some(ProbeBundle::load(&bundle_path)?),
        false => None,
    };
    let fingerprint = opts.spec.portable_fingerprint()?;
    if let Some(c) = current.as_ref().filter(|c| c.fingerprint != fingerprint) {
        bail!(
            "{} holds probes for {}, not {}. Refresh this model into another --out.",
            bundle_path.display(),
            c.model,
            opts.spec.display_model_id()
        );
    }

    let mut candidate = fit_probe_bundle(&opts.spec, &train, &opts.questions, &opts.fit)?;
    // Questions this fit left out keep their promoted probes, if they read text chunked the same way.
    if let Some(c) = &current {
        for (qid, probe) in &c.probes {
            if candidate.probes.contains_key(qid) {
                continue;
            }
            if c.strategy == candidate.strategy {
                candidate.probes.insert(qid.clone(), probe.clone());
            } else {
                eprintln!(
                    "⚠️  Dropping the '{qid}' probe: it reads text chunked by {}, and this refresh by {}.",
                    c.strategy, candidate.strategy
                );
            }
        }
    }
    fit_temperatures(&mut candidate, &opts.spec, &cal, &opts.questions)?;
    let candidate_clf = classifier(&opts.spec, Some(&candidate), None);
    let policy = match opts.target_accuracy {
        Some(target) => {
            let cost = CascadeConfig::default().system2_cost_per_call;
            let fit = CascadeRouter::fit(
                &cal,
                &opts.questions,
                &candidate_clf,
                target,
                opts.confidence,
                cost,
            )?;
            fit.policy
        }
        None => None,
    };
    let (candidate_val, _) = val_metrics(&candidate_clf, &val, &opts.questions)?;
    let current_clf = classifier(&opts.spec, current.as_ref(), Some(opts.fit.strategy));
    let (current_val, _) = val_metrics(&current_clf, &val, &opts.questions)?;
    let (promoted, reason) = val_gate(
        &current_val,
        &candidate_val,
        opts.max_val_acc_drop,
        opts.max_val_nll_rise,
        "probes",
    );
    let report = RefreshReport {
        promoted,
        reason,
        candidate: candidate_val,
        current: current_val,
        gold_rows: candidate.gold_rows,
        teacher_rows: candidate.teacher_rows,
        embedded_new: candidate.embedded_new,
        embedded_cached: candidate.embedded_cached,
        seconds: start.elapsed().as_secs_f64(),
    };
    std::fs::create_dir_all(&opts.out)
        .with_context(|| format!("Failed to create {}", opts.out.display()))?;
    if promoted {
        write_json(&bundle_path, &candidate)?;
        let policy_path = opts.out.join(POLICY_FILE);
        match &policy {
            Some(p) => write_json(&policy_path, p)?,
            // A policy fitted for the old probes does not hold for the new ones.
            None if policy_path.exists() => {
                std::fs::remove_file(&policy_path)?;
                eprintln!(
                    "⚠️  Removed {}: it was fitted for the previous probes.",
                    policy_path.display()
                );
            }
            None => {}
        }
    }
    write_json(&opts.out.join(REPORT_FILE), &report)?;
    Ok(report)
}

/// The val gate: `candidate` replaces `current` when val accuracy drops by at most `max_drop` and
/// val NLL rises by at most `max_rise`. Returns the verdict and why, naming what stays (`kept`).
pub fn val_gate(
    current: &ValMetrics,
    candidate: &ValMetrics,
    max_drop: f64,
    max_rise: f64,
    kept: &str,
) -> (bool, String) {
    let drop = current.accuracy - candidate.accuracy;
    let rise = candidate.nll - current.nll;
    let promoted = drop <= max_drop + 1e-12 && rise <= max_rise + 1e-12;
    let reason = format!(
        "{}: val accuracy {:.4} -> {:.4} (allowed drop {max_drop}), val NLL {:.4} -> {:.4} (allowed rise {max_rise})",
        if promoted {
            "promoted".to_string()
        } else {
            format!("kept the current {kept}")
        },
        current.accuracy,
        candidate.accuracy,
        current.nll,
        candidate.nll,
    );
    (promoted, reason)
}

/// Write through a temporary file, so a promoted file is never left half written.
pub(crate) fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(value)?)
        .with_context(|| format!("Failed to write {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("Failed to write {}", path.display()))
}

/// `spec`'s classifier, scoring with `bundle`'s probes on text chunked as they were fitted, or
/// alone, chunked by `strategy` (the model's default without one).
pub fn classifier(
    spec: &ModelSpec,
    bundle: Option<&ProbeBundle>,
    strategy: Option<ChunkStrategy>,
) -> LayaClassifier {
    let mut cfg = ClassifierConfig::with_model_spec(spec);
    if let Some(s) = bundle.map(|b| b.strategy).or(strategy) {
        cfg.chunk_strategy = s;
    }
    cfg.probe = bundle.map(|b| Arc::new(b.clone()));
    LayaClassifier::new(cfg)
}

/// The temperature in the calibration range that minimizes the NLL of `samples`, by `lemmata
/// calibrate`'s search, or 1 when that does no better. `None` when they are too few to tell: a fit
/// to a handful of answers makes the probe over- or underconfident on all others.
fn best_temperature(samples: &[ValidationSample]) -> Option<f64> {
    if samples.len() < DEFAULT_MIN_BUCKET_SAMPLES {
        return None;
    }
    let nll = |t: f64| compute_bucket_metrics(samples, t, 10).1;
    let (t, _, _) = golden_section_search(nll, MIN_TEMPERATURE, MAX_TEMPERATURE, 1e-4, 60);
    Some(if nll(t) < nll(1.0) {
        (t * 1000.0).round() / 1000.0
    } else {
        1.0
    })
}

/// Set each probe's temperature to the best one on `cal`. With too few labels for its question
/// there, it keeps the one it has: 1, or what an earlier refresh gave a probe that this fit left
/// out.
fn fit_temperatures(
    bundle: &mut ProbeBundle,
    spec: &ModelSpec,
    cal: &[DataItem],
    questions: &BTreeMap<String, Question>,
) -> Result<()> {
    // The fit reads logits at temperature 1.
    let mut before = BTreeMap::new();
    for (qid, probe) in &mut bundle.probes {
        if questions.contains_key(qid) {
            let was = std::mem::replace(&mut probe.temperature, 1.0);
            before.insert(qid.clone(), was);
        }
    }
    let probed: BTreeMap<String, Question> = questions
        .iter()
        .filter(|(qid, _)| bundle.probes.contains_key(*qid))
        .map(|(qid, q)| (qid.clone(), q.clone()))
        .collect();
    let results = classifier(spec, Some(bundle), None).classify_batch(cal, &probed)?;
    for (qid, probe) in &mut bundle.probes {
        let Some(q) = questions.get(qid) else {
            continue;
        };
        let samples: Vec<ValidationSample> = cal
            .iter()
            .zip(&results)
            .filter_map(|(item, (_, res))| {
                let truth = resolve_ground_truth_for_question(
                    item.ground_truth.as_ref(),
                    qid,
                    q,
                    questions.len(),
                )?;
                Some(ValidationSample {
                    raw_logits: res.answers.get(qid)?.logits.clone()?,
                    target_index: target_index(truth, q.qtype, &probe.labels)?,
                    target_label: String::new(),
                    option_weights: vec![1.0; probe.labels.len()],
                })
            })
            .collect();
        probe.temperature = best_temperature(&samples).unwrap_or_else(|| {
            let kept = before[qid];
            eprintln!(
                "⚠️  The '{qid}' probe keeps temperature {kept}: cal has {} labels for it, and a fit needs {DEFAULT_MIN_BUCKET_SAMPLES}.",
                samples.len()
            );
            kept
        });
    }
    Ok(())
}

/// One answer judged against its label as `lemmata test` judges it: (true label, predicted
/// label, correct, probability of the true label).
fn judge(ans: &DecisionAnswer, truth: &serde_json::Value) -> Option<(String, String, bool, f64)> {
    let prob = |key: &str| {
        ans.probabilities
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map_or(0.0, |(_, &p)| p)
    };
    match ans.qtype {
        QuestionType::Choice => {
            let t = truth.as_str()?;
            let predicted = ans.choice.as_deref().unwrap_or_default();
            let correct = predicted.eq_ignore_ascii_case(t);
            Some((t.to_lowercase(), predicted.to_lowercase(), correct, prob(t)))
        }
        QuestionType::Noul => {
            let t = parse_noul_ground_truth(truth)?;
            let p = ans.noul.unwrap_or(0.5);
            let p_true = if t { p } else { 1.0 - p };
            Some((
                t.to_string(),
                (p >= 0.5).to_string(),
                (p >= 0.5) == t,
                p_true,
            ))
        }
        QuestionType::Score => {
            let y = truth
                .as_f64()
                .or_else(|| truth.as_str()?.trim().parse().ok())?;
            let s = ans.score.unwrap_or(0.0);
            let level = format!("{}", y.round() as i64);
            let predicted = format!("{}", s.round() as i64);
            Some((level.clone(), predicted, (s - y).abs() < 0.5, prob(&level)))
        }
    }
}

/// `clf`'s metrics on the labelled answers of `items`, and its latency on each item in ms.
pub fn val_metrics(
    clf: &LayaClassifier,
    items: &[DataItem],
    questions: &BTreeMap<String, Question>,
) -> Result<(ValMetrics, Vec<f64>)> {
    let results = clf.classify_batch(items, questions)?;
    // Per question: (true, predicted) labels, correct, NLL, and top probability per answer.
    type Judged = (Vec<(String, String)>, Vec<bool>, Vec<f64>, Vec<f64>);
    let mut judged: BTreeMap<&str, Judged> = BTreeMap::new();
    for (item, (_, res)) in items.iter().zip(&results) {
        for (qid, q) in questions {
            let Some(truth) = resolve_ground_truth_for_question(
                item.ground_truth.as_ref(),
                qid,
                q,
                questions.len(),
            ) else {
                continue;
            };
            let Some(ans) = res.answers.get(qid) else {
                continue;
            };
            let Some((t, p, correct, p_true)) = judge(ans, truth) else {
                continue;
            };
            let j = judged.entry(qid).or_default();
            j.0.push((t, p));
            j.1.push(correct);
            j.2.push(-p_true.max(P_FLOOR).ln());
            j.3.push(winning_probability(ans));
        }
    }
    if judged.is_empty() {
        bail!("The val rows have no labels for the schema's questions.");
    }
    let metrics = |pairs: &[(String, String)], correct: &[bool], nll: &[f64], conf: &[f64]| {
        let n = correct.len().max(1) as f64;
        let labels = crate::engine::stats::label_stats(pairs);
        ValMetrics {
            accuracy: correct.iter().filter(|&&c| c).count() as f64 / n,
            macro_f1: crate::engine::stats::f1_averages(&labels).0.unwrap_or(0.0),
            nll: nll.iter().sum::<f64>() / n,
            ece: calculate_ece(conf, correct, 10),
            questions: BTreeMap::new(),
        }
    };
    let mut all: Judged = Default::default();
    let mut per_question = BTreeMap::new();
    for (qid, (pairs, correct, nll, conf)) in judged {
        per_question.insert(qid.to_string(), metrics(&pairs, &correct, &nll, &conf));
        all.1.extend(correct);
        all.2.extend(nll);
        all.3.extend(conf);
    }
    let mut overall = metrics(&[], &all.1, &all.2, &all.3);
    overall.macro_f1 =
        per_question.values().map(|m| m.macro_f1).sum::<f64>() / per_question.len() as f64;
    overall.questions = per_question;
    Ok((overall, results.iter().map(|(_, r)| r.latency_ms).collect()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_temperature_needs_enough_cal_answers() {
        // An overconfident probe: sure of every answer, and wrong on every third.
        let sample = |i: usize| ValidationSample {
            raw_logits: vec![6.0, 0.0],
            target_index: usize::from(i.is_multiple_of(3)),
            target_label: String::new(),
            option_weights: vec![1.0; 2],
        };
        let samples: Vec<_> = (0..DEFAULT_MIN_BUCKET_SAMPLES).map(sample).collect();
        assert!(best_temperature(&samples).unwrap() > 2.0);
        assert_eq!(best_temperature(&samples[1..]), None);
        assert_eq!(best_temperature(&[]), None);
    }
}
