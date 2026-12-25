//! Label errors by confident learning (Northcutt et al. 2021, "Confident Learning: Estimating
//! Uncertainty in Dataset Labels").
//!
//! A probe on the model's frozen embeddings predicts each row's label without having seen the
//! row, nor any near duplicate of it: near duplicates often share a wrong label, and would
//! confirm it. A row is a suspect when another label reaches the confidence that is usual for
//! that label, and beats the given one.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashSet};

use anyhow::{Context, Result, bail};
use serde::Serialize;
use serde_json::Value;

use super::{DoctorOptions, Questions, clusters, label_key};
use crate::datasource::DataItem;
use crate::engine::dataset::DeterministicRng;
use crate::engine::probe::{self, ProbeFitOptions, fit_probe_bundle, probe_labels};
use crate::engine::{ClassifierConfig, cache_dir};
use crate::model::{Checkpoint, Question, QuestionType, native};

/// Fewest labelled rows of a question worth a cross-validation: each fold's probe needs 10.
const MIN_ROWS: usize = 20;

/// Maximum rows passed to `--find-label-errors` before switching to a deterministic seeded sample.
pub const MAX_LABEL_ERROR_ROWS: usize = 100_000;

/// A row whose label is probably wrong. One line of `suspected_mislabels.jsonl`.
#[derive(Debug, Clone, Serialize)]
pub struct SuspectedLabel {
    pub id: String,
    pub question: String,
    pub text: String,
    pub given_label: String,
    pub suggested_label: String,
    /// The probability of the given label, from the probe that did not see the row.
    pub self_confidence: f64,
    pub suggested_prob: f64,
    /// `self_confidence` minus the best other probability. Below 0, another label wins.
    pub normalized_margin: f64,
    /// Entropy of the probabilities: 0 is certain, 1 is evenly spread.
    pub entropy: f64,
    /// From 0 (surely wrong) to 1 (surely right): the margin after each label's probability is
    /// compared with the one that is usual for that label. `--drop-label-errors` reads this.
    pub label_quality_score: f64,
    /// What a person or `--drop-label-errors` decided: `kept`, `accepted`, or `dropped`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decision: Option<String>,
    /// The suggested label as `ground_truth` stores it.
    #[serde(skip)]
    pub(super) suggested_value: Value,
}

/// How the labels of one question held up.
#[derive(Debug, Clone, Serialize)]
pub struct QuestionLabelErrors {
    pub question: String,
    pub rows: usize,
    pub clusters: usize,
    /// How often the out-of-fold probe agrees with the given label.
    pub accuracy: f64,
    /// The estimated share of wrong labels: 1 minus the diagonal of `joint`.
    pub error_rate: f64,
    /// Per label, the mean probability that the probe gives it on rows with this label. Another
    /// label must reach its own threshold to be suggested.
    pub thresholds: BTreeMap<String, f64>,
    /// The estimated joint distribution: given label, then true label, then the share of rows.
    pub joint: BTreeMap<String, BTreeMap<String, f64>>,
    pub suspects: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LabelErrorReport {
    pub model: String,
    pub fingerprint: String,
    pub folds: usize,
    pub embedding_cache: String,
    /// Total rows in the dataset when a deterministic seeded sample was used.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_rows: Option<usize>,
    /// Number of rows sampled when the dataset exceeded the 100,000-row cap.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampled_rows: Option<usize>,
    /// Seed used for deterministic sampling when `sampled_rows` is set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_seed: Option<u64>,
    /// Clear explanation of the deterministic sample when `sampled_rows` is set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_note: Option<String>,
    pub questions: Vec<QuestionLabelErrors>,
    /// Most suspect first, over all questions.
    pub suspects: Vec<SuspectedLabel>,
}

/// Deterministic unbiased selection of `limit` sorted row indices from `0..total` using Floyd's
/// $O(\text{limit})$ algorithm without replacement.
pub(super) fn sample_indices(total: usize, limit: usize, seed: u64) -> Vec<usize> {
    if total <= limit {
        return (0..total).collect();
    }
    let mut rng = DeterministicRng::new(seed ^ 0x4C41_4245_4C5F_5341);
    let mut chosen = HashSet::with_capacity(limit);
    for j in (total - limit)..total {
        let t = rng.gen_range(j + 1);
        if !chosen.insert(t) {
            chosen.insert(j);
        }
    }
    let mut indices: Vec<usize> = chosen.into_iter().collect();
    indices.sort_unstable();
    indices
}

fn sample_metadata(
    total_rows: usize,
    used_rows: usize,
    seed: u64,
) -> (Option<usize>, Option<usize>, Option<u64>, Option<String>) {
    if total_rows > used_rows {
        let note = format!(
            "Dataset has {total_rows} rows (> {MAX_LABEL_ERROR_ROWS}); ran label-error detection on a deterministic seeded sample of {used_rows} rows (seed={seed})."
        );
        (Some(total_rows), Some(used_rows), Some(seed), Some(note))
    } else {
        (None, None, None, None)
    }
}

/// One question that can be checked.
struct Plan<'a> {
    qid: &'a String,
    labels: Vec<String>,
    /// Per item, its label's place in `labels`.
    given: Vec<Option<usize>>,
    /// The labels with rows in enough clusters.
    checked: Vec<bool>,
}

/// Per row, the logits of each question.
type Logits = Vec<BTreeMap<String, Vec<f64>>>;
/// Fits a probe on the first rows, and lets it judge the second ones.
type Predict<'a> = &'a dyn Fn(&[DataItem], &[DataItem], &Questions) -> Result<Logits>;

pub(super) fn find(
    items: &[DataItem],
    questions: &Questions,
    opts: &DoctorOptions,
) -> Result<LabelErrorReport> {
    if items.len() > MAX_LABEL_ERROR_ROWS {
        let indices = sample_indices(items.len(), MAX_LABEL_ERROR_ROWS, opts.seed);
        let sampled: Vec<DataItem> = indices.into_iter().map(|i| items[i].clone()).collect();
        find_sampled(&sampled, items.len(), questions, opts)
    } else {
        find_sampled(items, items.len(), questions, opts)
    }
}

/// Runs label-error detection on `sampled_items` drawn deterministically from a dataset of
/// `total_rows` rows. When `total_rows > sampled_items.len()`, records the sample clearly in the
/// returned [`LabelErrorReport`].
pub(super) fn find_sampled(
    sampled_items: &[DataItem],
    total_rows: usize,
    questions: &Questions,
    opts: &DoctorOptions,
) -> Result<LabelErrorReport> {
    let spec = opts
        .model
        .as_ref()
        .context("--find-label-errors needs a model")?;
    if spec.family == Checkpoint::AutoRoute {
        bail!(
            "--find-label-errors reads one model's embeddings. Choose a checkpoint other than route."
        );
    }
    if !native::uses_native(spec.family, &spec.base_weights_dir()) {
        bail!(
            "--find-label-errors needs the real weights of {}. Run `lemmata models download {}`, and do not use `--backend mock`.",
            spec.display_model_id(),
            spec.family
        );
    }
    let config = ClassifierConfig::with_model_spec(spec);
    let strategy = opts.chunk_strategy.unwrap_or(config.chunk_strategy);
    let model = native::shared_with_adapter(
        spec.family,
        &spec.base_weights_dir(),
        spec.adapter_dir.as_deref(),
    )?;
    let fingerprint = spec.portable_fingerprint()?;
    let cache = opts.embedding_cache.clone().unwrap_or_else(|| {
        let name = format!(
            "{}-{strategy}-{}.safetensors",
            &fingerprint[..16],
            model.max_len()
        );
        cache_dir().join("doctor-embeddings").join(name)
    });
    let predict = |train: &[DataItem], held: &[DataItem], asked: &Questions| -> Result<Logits> {
        let options = ProbeFitOptions {
            strategy,
            embedding_cache: Some(cache.clone()),
            only: Some(asked.keys().cloned().collect()),
            ..ProbeFitOptions::default()
        };
        let bundle = fit_probe_bundle(spec, train, asked, &options)?;
        let answers = probe::classifier(spec, Some(&bundle), None).classify_batch(held, asked)?;
        let logits = answers.into_iter().map(|(_, result)| {
            let answers = result.answers.into_iter();
            answers
                .filter_map(|(qid, a)| Some((qid, a.logits?)))
                .collect()
        });
        Ok(logits.collect())
    };
    let (questions, suspects) =
        find_with(&predict, sampled_items, questions, opts, config.multi_label)?;
    let (total_rows_opt, sampled_rows_opt, sample_seed, sample_note) =
        sample_metadata(total_rows, sampled_items.len(), opts.seed);
    if let Some(ref note) = sample_note {
        let _ = crate::ui::term::eprint_status(note);
    }
    Ok(LabelErrorReport {
        model: spec.display_model_id(),
        fingerprint,
        folds: opts.folds,
        embedding_cache: cache.display().to_string(),
        total_rows: total_rows_opt,
        sampled_rows: sampled_rows_opt,
        sample_seed,
        sample_note,
        questions,
        suspects,
    })
}

/// Helper used by [`find`] and tests: applies deterministic [`MAX_LABEL_ERROR_ROWS`] sampling
/// before delegating to [`find_with`] and builds a [`LabelErrorReport`].
#[cfg(test)]
fn find_report_with_predict(
    predict: Predict,
    items: &[DataItem],
    questions: &Questions,
    opts: &DoctorOptions,
    multi_label_model: bool,
) -> Result<LabelErrorReport> {
    let total_rows = items.len();
    let sampled_buf;
    let slice = if total_rows > MAX_LABEL_ERROR_ROWS {
        let indices = sample_indices(total_rows, MAX_LABEL_ERROR_ROWS, opts.seed);
        sampled_buf = indices
            .into_iter()
            .map(|i| items[i].clone())
            .collect::<Vec<_>>();
        sampled_buf.as_slice()
    } else {
        items
    };
    let (q_reports, suspects) = find_with(predict, slice, questions, opts, multi_label_model)?;
    let (total_rows_opt, sampled_rows_opt, sample_seed, sample_note) =
        sample_metadata(total_rows, slice.len(), opts.seed);
    Ok(LabelErrorReport {
        model: "mock-test-model".into(),
        fingerprint: "0".repeat(16),
        folds: opts.folds,
        embedding_cache: String::new(),
        total_rows: total_rows_opt,
        sampled_rows: sampled_rows_opt,
        sample_seed,
        sample_note,
        questions: q_reports,
        suspects,
    })
}

/// All of [`find`] but the model.
fn find_with(
    predict: Predict,
    items: &[DataItem],
    questions: &Questions,
    opts: &DoctorOptions,
    multi_label_model: bool,
) -> Result<(Vec<QuestionLabelErrors>, Vec<SuspectedLabel>)> {
    // `dataset split` leaves its groups in this column, so its --group-col is not needed again.
    let group_col = opts.group_col.as_deref().unwrap_or("leakage_group_id");
    let cluster = clusters(items, Some(group_col), questions, opts)?;
    let mut checked = Vec::new();
    let mut plans = Vec::new();
    for (qid, q) in questions {
        match plan(qid, q, items, &cluster, opts.folds, multi_label_model) {
            Ok((plan, notes)) => {
                plans.push(plan);
                checked.push(QuestionLabelErrors {
                    notes,
                    ..unchecked(qid, String::new())
                });
            }
            Err(why) => checked.push(unchecked(qid, why)),
        }
    }

    let folds = assign_folds(&plans, &cluster, opts.folds);
    // A question whose rows lie in a few big clusters can leave a fold too little to learn from.
    plans.retain(|plan| {
        let rows = |fold| (0..items.len()).filter(|&i| plan.given[i].is_some() && folds[i] != fold).count();
        let enough = (0..opts.folds).all(|fold| rows(fold) >= MIN_ROWS / 2);
        if !enough && let Some(q) = checked.iter_mut().find(|q| q.question == *plan.qid) {
            *q = unchecked(plan.qid, "most of its rows are near duplicates of each other, so a fold leaves too few rows to learn from".into());
        }
        enough
    });
    let predicted = out_of_fold(&plans, &folds, items, questions, opts.folds, predict)?;

    let mut suspects = Vec::new();
    for (plan, predicted) in plans.iter().zip(&predicted) {
        let rows: Vec<usize> = (0..items.len())
            .filter(|&i| predicted[i].is_some())
            .collect();
        let given: Vec<usize> = rows.iter().filter_map(|&i| plan.given[i]).collect();
        let p: Vec<&[f64]> = rows
            .iter()
            .filter_map(|&i| predicted[i].as_deref())
            .collect();
        let found = confident_learning(&given, &p, &plan.checked);
        let name = |label: usize| plan.labels[label].clone();
        for &(at, suggested) in &found.suspects {
            let (item, p, given) = (&items[rows[at]], p[at], given[at]);
            let other = best(p, |label| label != given).map_or(0.0, |label| p[label]);
            let spread: f64 = p.iter().filter(|&&x| x > 0.0).map(|x| -x * x.ln()).sum();
            suspects.push(SuspectedLabel {
                id: item.id.clone(),
                question: plan.qid.clone(),
                text: item.state_text().into_owned(),
                given_label: name(given),
                suggested_label: name(suggested),
                self_confidence: round(p[given]),
                suggested_prob: round(p[suggested]),
                normalized_margin: round(p[given] - other),
                entropy: round(spread / (p.len() as f64).ln()),
                label_quality_score: round(found.quality(p, given)),
                decision: None,
                suggested_value: match questions[plan.qid].qtype {
                    QuestionType::Choice => name(suggested).into(),
                    QuestionType::Noul => (suggested == 1).into(),
                    QuestionType::Score => suggested.into(),
                },
            });
        }
        let Some(q) = checked.iter_mut().find(|q| q.question == *plan.qid) else {
            continue;
        };
        let labels = || (0..plan.labels.len()).filter(|&label| plan.checked[label]);
        let agrees = given
            .iter()
            .zip(&p)
            .filter(|(given, p)| best(p, |_| true) == Some(**given));
        let accuracy = agrees.count() as f64 / rows.len().max(1) as f64;
        if accuracy < 0.8 {
            q.notes.push(format!(
                "'{}': the probe agrees with {:.0}% of the labels only. Many of these suspects are its own mistakes, and the estimated share of wrong labels is too high. Start with the most suspect ones, or use a model that knows this question better.",
                plan.qid,
                100.0 * accuracy
            ));
        }
        *q = QuestionLabelErrors {
            rows: rows.len(),
            clusters: rows
                .iter()
                .map(|&i| cluster[i])
                .collect::<BTreeSet<_>>()
                .len(),
            accuracy: round(accuracy),
            error_rate: round(1.0 - labels().map(|label| found.joint[label][label]).sum::<f64>()),
            thresholds: labels()
                .map(|label| (name(label), round(found.thresholds[label])))
                .collect(),
            joint: labels()
                .map(|given| {
                    let shares = labels().filter(|&label| found.joint[given][label] > 0.0);
                    (
                        name(given),
                        shares
                            .map(|label| (name(label), round(found.joint[given][label])))
                            .collect(),
                    )
                })
                .collect(),
            suspects: found.suspects.len(),
            ..q.clone()
        };
    }
    suspects.sort_by(|a, b| a.label_quality_score.total_cmp(&b.label_quality_score));
    Ok((checked, suspects))
}

fn round(x: f64) -> f64 {
    (x * 10_000.0).round() / 10_000.0
}

/// The label with the highest probability among those that `allowed` accepts.
fn best(p: &[f64], allowed: impl Fn(usize) -> bool) -> Option<usize> {
    (0..p.len())
        .filter(|&label| allowed(label))
        .max_by(|&a, &b| p[a].total_cmp(&p[b]))
}

/// The entry of a question that was not checked, and why.
fn unchecked(qid: &str, why: String) -> QuestionLabelErrors {
    QuestionLabelErrors {
        question: qid.to_string(),
        rows: 0,
        clusters: 0,
        accuracy: 0.0,
        error_rate: 0.0,
        thresholds: BTreeMap::new(),
        joint: BTreeMap::new(),
        suspects: 0,
        notes: vec![format!("'{qid}' was not checked: {why}.")],
    }
}

/// What to check for one question, with notes on the labels that are too rare. `Err` says why
/// the question cannot be checked.
fn plan<'a>(
    qid: &'a String,
    q: &Question,
    items: &[DataItem],
    cluster: &[usize],
    folds: usize,
    multi_label_model: bool,
) -> Result<(Plan<'a>, Vec<String>), String> {
    let labels = probe_labels(q);
    let lists = items.iter().any(|i| {
        i.ground_truth
            .as_ref()
            .and_then(|gt| gt.get(qid))
            .is_some_and(Value::is_array)
    });
    if lists || (multi_label_model && q.qtype == QuestionType::Choice) {
        return Err(
            "a row can have several labels for it, and a probe learns one label per row".into(),
        );
    }
    let place =
        |item| label_key(item, qid, q).and_then(|label| labels.iter().position(|l| *l == label));
    let given: Vec<Option<usize>> = items.iter().map(place).collect();
    let rows = given.iter().flatten().count();
    if rows < MIN_ROWS {
        return Err(format!(
            "it has {rows} labelled rows, and the check needs at least {MIN_ROWS}"
        ));
    }
    let mut spread: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); labels.len()];
    for (given, cluster) in given.iter().zip(cluster) {
        if let Some(label) = given {
            spread[*label].insert(*cluster);
        }
    }
    let used: Vec<usize> = (0..labels.len())
        .filter(|&label| !spread[label].is_empty())
        .collect();
    if let [only] = used[..] {
        return Err(format!(
            "every labelled row has the label '{}', so there is no other label to suggest",
            labels[only]
        ));
    }
    let checked: Vec<bool> = spread
        .iter()
        .map(|clusters| clusters.len() >= folds)
        .collect();
    if checked.iter().filter(|c| **c).count() < 2 {
        return Err(format!(
            "fewer than two of its labels have rows in {folds} clusters of near duplicates, one for each fold. Label more rows, or use fewer --folds"
        ));
    }
    let rare = used.iter().filter(|&&label| !checked[label]).map(|&label| {
        let rows = given.iter().filter(|g| **g == Some(label)).count();
        format!("'{qid}': the label '{}' has {rows} rows in {} clusters, and {folds} folds need {folds} clusters. These rows are not checked, and the label is not suggested.", labels[label], spread[label].len())
    });
    let notes = rare.collect();
    Ok((
        Plan {
            qid,
            labels,
            given,
            checked,
        },
        notes,
    ))
}

/// Puts each cluster into one fold, so that every label of every question is spread as evenly
/// as the clusters allow.
fn assign_folds(plans: &[Plan], cluster: &[usize], folds: usize) -> Vec<usize> {
    let clusters = cluster.iter().max().map_or(0, |c| c + 1);
    let mut rows = vec![0usize; clusters];
    let mut labels: Vec<BTreeMap<(usize, usize), usize>> = vec![BTreeMap::new(); clusters];
    let mut total: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for (i, &c) in cluster.iter().enumerate() {
        rows[c] += 1;
        for (question, plan) in plans.iter().enumerate() {
            if let Some(label) = plan.given[i] {
                *labels[c].entry((question, label)).or_default() += 1;
                *total.entry((question, label)).or_default() += 1;
            }
        }
    }
    // The rarest labels choose first, then the biggest clusters. The rest fills the gaps.
    let mut order: Vec<usize> = (0..clusters).collect();
    order.sort_by_key(|&c| {
        (
            labels[c].keys().map(|label| total[label]).min(),
            Reverse(rows[c]),
            c,
        )
    });
    let mut filled = vec![(BTreeMap::<(usize, usize), usize>::new(), 0usize); folds];
    let mut fold_of = vec![0; clusters];
    for c in order {
        let load = |fold: usize| -> f64 {
            let have = |label| *filled[fold].0.get(label).unwrap_or(&0) as f64;
            labels[c]
                .keys()
                .map(|label| have(label) / total[label] as f64)
                .sum()
        };
        let emptiest = (0..folds).min_by(|&a, &b| {
            load(a)
                .total_cmp(&load(b))
                .then(filled[a].1.cmp(&filled[b].1))
        });
        let fold = emptiest.unwrap_or(0);
        fold_of[c] = fold;
        filled[fold].1 += rows[c];
        for (label, n) in &labels[c] {
            *filled[fold].0.entry(*label).or_default() += n;
        }
    }
    cluster.iter().map(|&c| fold_of[c]).collect()
}

/// Per plan and item, the probabilities of the labels, from a probe that was fitted on the other
/// folds.
// ponytail: each fold scores its training rows with the model again, for the residual probes, so
// this costs `folds` passes over the data. One shared pass needs `fit_probe_bundle` to take the
// zero-shot logits.
fn out_of_fold(
    plans: &[Plan],
    fold_of: &[usize],
    items: &[DataItem],
    questions: &Questions,
    folds: usize,
    predict: Predict,
) -> Result<Vec<Vec<Option<Vec<f64>>>>> {
    let mut predicted = vec![vec![None; items.len()]; plans.len()];
    if plans.is_empty() {
        return Ok(predicted);
    }
    let asked: Questions = plans
        .iter()
        .map(|p| (p.qid.clone(), questions[p.qid].clone()))
        .collect();
    for fold in 0..folds {
        let _ =
            crate::ui::term::eprint_status(&format!("Label errors: fold {} of {folds}", fold + 1));
        let labelled = (0..items.len()).filter(|&i| plans.iter().any(|p| p.given[i].is_some()));
        let (held, train): (Vec<usize>, Vec<usize>) = labelled.partition(|&i| fold_of[i] == fold);
        let copy = |rows: &[usize]| rows.iter().map(|&i| items[i].clone()).collect::<Vec<_>>();
        let answers = predict(&copy(&train), &copy(&held), &asked)?;
        for (&i, logits) in held.iter().zip(&answers) {
            for (plan, predicted) in plans.iter().zip(&mut predicted) {
                if plan.given[i].is_some() {
                    let logits = logits.get(plan.qid).context("the probe gave no logits")?;
                    predicted[i] = Some(softmax(logits));
                }
            }
        }
    }
    Ok(predicted)
}

fn softmax(logits: &[f64]) -> Vec<f64> {
    let top = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let parts: Vec<f64> = logits.iter().map(|z| (z - top).exp()).collect();
    let sum: f64 = parts.iter().sum();
    parts.iter().map(|x| x / sum).collect()
}

/// What confident learning makes of one question. Every index is a place in its labels.
struct Confident {
    thresholds: Vec<f64>,
    joint: Vec<Vec<f64>>,
    /// The row, and the label that beats its given one.
    suspects: Vec<(usize, usize)>,
    checked: Vec<bool>,
}

fn confident_learning(given: &[usize], p: &[&[f64]], checked: &[bool]) -> Confident {
    let k = checked.len();
    let mut rows = vec![0.0; k];
    let mut thresholds = vec![0.0; k];
    for (&label, p) in given.iter().zip(p) {
        rows[label] += 1.0;
        thresholds[label] += p[label];
    }
    for (threshold, rows) in thresholds.iter_mut().zip(&rows) {
        *threshold /= f64::max(*rows, 1.0);
    }
    let mut joint = vec![vec![0.0; k]; k];
    let mut suspects = Vec::new();
    for (row, (&label, p)) in given.iter().zip(p).enumerate() {
        let confident = best(p, |j| checked[j] && p[j] >= thresholds[j]).filter(|_| checked[label]);
        if let Some(other) = confident {
            joint[label][other] += 1.0;
            if p[other] > p[label] {
                suspects.push((row, other));
            }
        }
    }
    // Scale the counts to the rows of each given label, then to shares of all rows.
    let total: f64 = (0..k)
        .filter(|&label| checked[label])
        .map(|label| rows[label])
        .sum();
    for label in (0..k).filter(|&label| checked[label]) {
        let sum: f64 = joint[label].iter().sum();
        if sum == 0.0 {
            joint[label][label] = rows[label] / total;
        } else {
            joint[label]
                .iter_mut()
                .for_each(|n| *n *= rows[label] / sum / total);
        }
    }
    Confident {
        thresholds,
        joint,
        suspects,
        checked: checked.to_vec(),
    }
}

impl Confident {
    /// The margin of the given label, from 0 to 1, after each probability is taken relative to
    /// its label's threshold (cleanlab's `adjust_pred_probs`): a label that the probe is always
    /// unsure about is not worse for it.
    fn quality(&self, p: &[f64], given: usize) -> f64 {
        let labels = || (0..p.len()).filter(|&label| self.checked[label]);
        let shift = labels()
            .map(|label| self.thresholds[label])
            .fold(0.0, f64::max);
        let adjusted: Vec<f64> = p
            .iter()
            .zip(&self.thresholds)
            .map(|(p, t)| p - t + shift)
            .collect();
        let sum: f64 = labels().map(|label| adjusted[label]).sum();
        let other = best(&adjusted, |label| self.checked[label] && label != given);
        let other = other.map_or(0.0, |label| adjusted[label]);
        ((adjusted[given] - other) / f64::max(sum, 1e-12) + 1.0) / 2.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::dataset::DeterministicRng;
    use serde_json::json;

    /// Six rows and two labels, worked out by hand with the formulas of the paper and of
    /// cleanlab's `get_normalized_margin_for_each_label` with `adjust_pred_probs`.
    #[test]
    fn confident_learning_finds_the_row_that_beats_the_threshold() {
        let given = [0, 0, 0, 1, 1, 1];
        let p: Vec<[f64; 2]> = [0.1, 0.2, 0.9, 0.85, 0.7, 0.9]
            .map(|p: f64| [1.0 - p, p])
            .to_vec();
        let p: Vec<&[f64]> = p.iter().map(|p| p.as_slice()).collect();
        let found = confident_learning(&given, &p, &[true, true]);
        assert_eq!(found.suspects, [(2, 1)]);
        let near = |a: f64, b: f64| (a - b).abs() < 1e-9;
        assert!(near(found.thresholds[0], 0.6) && near(found.thresholds[1], 2.45 / 3.0));
        let joint = [[1.0 / 3.0, 1.0 / 6.0], [0.0, 0.5]];
        assert!(
            (0..4).all(|i| near(found.joint[i / 2][i % 2], joint[i / 2][i % 2])),
            "{:?}",
            found.joint
        );
        // (0.31667 - 0.9) / 1.21667, moved from -1..1 to 0..1.
        assert!(
            (found.quality(p[2], 0) - 0.260_274).abs() < 1e-5,
            "{}",
            found.quality(p[2], 0)
        );
        assert!(found.quality(p[0], 0) > 0.7);

        // A label with too few rows is neither a suspect nor a suggestion.
        let p = [
            [0.1, 0.0, 0.9],
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.9, 0.05, 0.05],
        ];
        let p: Vec<&[f64]> = p.iter().map(|p| p.as_slice()).collect();
        let found = confident_learning(&[0, 0, 1, 2], &p, &[true, true, false]);
        assert_eq!(found.suspects, []);
    }

    /// Near duplicates often share a wrong label, so no probe may see one of a row that it
    /// judges, nor a row of the same group. And a probe that prefers another label with less
    /// confidence than is usual for that label proves nothing. A fake takes the place of the probe.
    #[test]
    fn no_probe_sees_a_row_like_the_one_it_judges_and_a_weak_preference_is_no_suspect() {
        let mut rng = DeterministicRng::new(3);
        let mut word = || -> String {
            (0..6)
                .map(|_| (b'a' + rng.gen_range(26) as u8) as char)
                .collect()
        };
        let texts: Vec<String> = (0..20)
            .map(|_| (0..8).map(|_| word()).collect::<Vec<_>>().join(" "))
            .collect();
        // Three copies of each text, which differ in a number only. The last two texts are of one
        // group, as `dataset split` writes it.
        let group = |i: usize| (i / 3).min(18);
        let items: Vec<DataItem> = (0..60)
            .map(|i| {
                let text = format!("{} {}", texts[i / 3], 1000 + i);
                let mut item = DataItem::new(i.to_string(), text.into(), "");
                let label = ["a", "b"][i / 3 % 2];
                item.ground_truth = Some(BTreeMap::from([("team".to_string(), json!(label))]));
                if group(i) == 18 {
                    let key = "leakage_group_id".to_string();
                    item.metadata.insert(key, json!("one customer"));
                }
                item
            })
            .collect();
        let questions = Questions::from([(
            "team".to_string(),
            Question::new_choice("?", vec!["a".into(), "b".into()]),
        )]);
        let place = |item: &DataItem| item.id.parse::<usize>().unwrap();
        let predict = |train: &[DataItem], held: &[DataItem], _: &Questions| -> Result<Logits> {
            for item in held {
                let seen = train.iter().find(|t| group(place(t)) == group(place(item)));
                assert!(
                    seen.is_none(),
                    "{item:?} is judged by a probe that saw {seen:?}"
                );
            }
            let logits = held.iter().map(|item| {
                let b: f64 = match place(item) {
                    0 => 0.6,
                    6 => 0.95,
                    i => [0.1, 0.9][i / 3 % 2],
                };
                BTreeMap::from([("team".to_string(), vec![(1.0 - b).ln(), b.ln()])])
            });
            Ok(logits.collect())
        };
        let opts = DoctorOptions::new("rows.jsonl");
        let (checked, suspects) = find_with(&predict, &items, &questions, &opts, false).unwrap();
        assert_eq!((checked[0].rows, checked[0].clusters), (60, 19));
        assert_eq!(checked[0].thresholds["b"], 0.9);
        // Row 0 prefers `b` too, with 0.6.
        let suspects: Vec<&str> = suspects.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(suspects, ["6"]);
    }

    #[test]
    fn a_question_that_cannot_be_checked_says_why() {
        let q = Question::new_choice("?", vec!["a".into(), "b".into(), "c".into()]);
        let qid = "team".to_string();
        let check = |labels: &[&str], rows_per_cluster: usize, folds: usize| {
            let items: Vec<DataItem> = labels
                .iter()
                .map(|label| {
                    let mut item = DataItem::new("", "text".into(), "");
                    item.ground_truth = Some(BTreeMap::from([(qid.clone(), json!(label))]));
                    item
                })
                .collect();
            let cluster: Vec<usize> = (0..labels.len()).map(|i| i / rows_per_cluster).collect();
            plan(&qid, &q, &items, &cluster, folds, false)
                .map(|(plan, notes)| (plan.checked, notes.join(" ")))
        };
        let why = |result: Result<(Vec<bool>, String), String>| result.unwrap_err();
        let several = plan(&qid, &q, &[], &[], 5, true).err().unwrap();
        assert!(several.contains("several labels"), "{several}");
        assert!(why(check(&["a"; 19], 1, 5)).contains("has 19 labelled rows"));
        assert!(why(check(&["a"; 30], 1, 5)).contains("every labelled row has the label 'a'"));
        // 40 rows, but only 4 clusters per label.
        let mixed = [["a"; 20], ["b"; 20]].concat();
        assert!(why(check(&mixed, 5, 5)).contains("fewer than two of its labels"));
        // `c` has fewer rows than folds: the others are still checked.
        let rare = [&mixed[..], &["c"; 3]].concat();
        let (checked, notes) = check(&rare, 1, 5).unwrap();
        assert_eq!(checked, [true, true, false]);
        assert!(notes.contains("'c' has 3 rows"), "{notes}");
    }

    #[test]
    fn folds_keep_clusters_whole_and_spread_every_label() {
        let qid = "q".to_string();
        // Clusters of 1 to 3 rows, and a big one. Every sixth cluster has the rare label.
        let size = |c: usize| if c == 0 { 12 } else { c % 3 + 1 };
        let cluster: Vec<usize> = (0..30).flat_map(|c| vec![c; size(c)]).collect();
        let given: Vec<Option<usize>> = cluster
            .iter()
            .map(|c| Some(if c % 6 == 0 { 2 } else { c % 2 }))
            .collect();
        let labels = vec!["a".to_string(), "b".into(), "c".into()];
        let plans = [Plan {
            qid: &qid,
            labels,
            given: given.clone(),
            checked: vec![true; 3],
        }];
        let folds = assign_folds(&plans, &cluster, 5);
        let mut fold_of = BTreeMap::new();
        for (c, fold) in cluster.iter().zip(&folds) {
            assert_eq!(
                fold_of.entry(c).or_insert(fold),
                &fold,
                "cluster {c} is in two folds"
            );
        }
        for fold in 0..5 {
            let rows = |label| {
                given
                    .iter()
                    .zip(&folds)
                    .filter(|(g, f)| **g == Some(label) && **f == fold)
                    .count()
            };
            assert!([1, 12].contains(&rows(2)), "the rare label in fold {fold}");
            assert!(
                (3..=7).contains(&rows(0)) && (3..=7).contains(&rows(1)),
                "fold {fold}: {} {}",
                rows(0),
                rows(1)
            );
        }
    }

    #[test]
    fn label_errors_samples_deterministically_above_100k_rows_and_reports_it() {
        let total = MAX_LABEL_ERROR_ROWS + 50;
        let idx_a = sample_indices(total, MAX_LABEL_ERROR_ROWS, 7);
        let idx_b = sample_indices(total, MAX_LABEL_ERROR_ROWS, 7);
        let idx_c = sample_indices(total, MAX_LABEL_ERROR_ROWS, 8);
        assert_eq!(idx_a.len(), MAX_LABEL_ERROR_ROWS);
        assert_eq!(idx_a, idx_b, "same seed must yield identical sample");
        assert_ne!(idx_a, idx_c, "different seed must yield different sample");
        assert!(
            idx_a.windows(2).all(|w| w[0] < w[1]),
            "must be strictly sorted & unique"
        );
        assert!(*idx_a.last().unwrap() < total);

        // End-to-end check on >100,000 rows using a fast fake predictor.
        let alpha_word = |mut n: usize| -> String {
            let mut buf = [b'a'; 6];
            for slot in &mut buf {
                *slot = b'a' + (n % 26) as u8;
                n /= 26;
            }
            String::from_utf8(buf.to_vec()).unwrap()
        };
        let items: Vec<DataItem> = (0..total)
            .map(|i| {
                // Distinct non-numeric 1-word texts (each its own template cluster; <4 words skips LSH).
                let mut item = DataItem::new(format!("r{i}"), alpha_word(i).into(), "");
                let lbl = if i % 2 == 0 { "a" } else { "b" };
                item.ground_truth = Some(BTreeMap::from([("team".to_string(), json!(lbl))]));
                item
            })
            .collect();
        let questions = Questions::from([(
            "team".to_string(),
            Question::new_choice("?", vec!["a".into(), "b".into()]),
        )]);
        let predict = |_: &[DataItem], held: &[DataItem], _: &Questions| -> Result<Logits> {
            Ok(held
                .iter()
                .map(|item| {
                    let i: usize = item.id[1..].parse().unwrap();
                    let p_b: f64 = if i % 2 == 0 { 0.05 } else { 0.95 };
                    BTreeMap::from([("team".to_string(), vec![(1.0 - p_b).ln(), p_b.ln()])])
                })
                .collect())
        };
        let mut opts = DoctorOptions::new("big.jsonl");
        opts.seed = 99;
        opts.folds = 2;
        let report = find_report_with_predict(&predict, &items, &questions, &opts, false).unwrap();
        assert_eq!(report.total_rows, Some(total));
        assert_eq!(report.sampled_rows, Some(MAX_LABEL_ERROR_ROWS));
        assert_eq!(report.sample_seed, Some(99));
        let note = report.sample_note.as_deref().unwrap_or("");
        assert!(note.contains("100050"), "{note}");
        assert!(note.contains("100000"), "{note}");
        assert!(note.contains("seed=99"), "{note}");
        assert_eq!(report.questions[0].rows, MAX_LABEL_ERROR_ROWS);

        // Verify JSON and text output both surface the sampling clearly.
        let doctor_report = super::super::DoctorReport {
            kind: super::super::REPORT_KIND.into(),
            input: super::super::FileRecord {
                path: "big.jsonl".into(),
                sha256: "0".repeat(64),
                rows: total,
            },
            output: None,
            review_files: Vec::new(),
            findings: Vec::new(),
            label_mappings: Vec::new(),
            repairs: Vec::new(),
            truncation: None,
            trajectories: None,
            label_errors: Some(report),
            drift: None,
            notes: Vec::new(),
            total_repairs: None,
            label_counts: BTreeMap::new(),
            split_labels: None,
            text_lengths: None,
        };
        let json_str = super::super::format_json(&doctor_report).unwrap();
        assert!(json_str.contains("\"sampled_rows\": 100000"), "{json_str}");
        assert!(json_str.contains("\"total_rows\": 100050"), "{json_str}");
        assert!(json_str.contains("\"sample_note\""), "{json_str}");
        let table_str = super::super::format_table(&doctor_report);
        assert!(
            table_str.contains("deterministic seeded sample of 100000 rows"),
            "{table_str}"
        );
    }
}
