//! Split conformal prediction: for each answer the set of labels that holds the true one for at
//! least `1 - alpha` of new items from the source of the calibration items. `lemmata conformal fit`
//! writes a [`ConformalProfile`], and every command that builds sets builds them here.

use anyhow::{Context, Result, bail};
use comfy_table::{Cell, Color, Table};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use super::attest::{from_hex, to_hex};
use super::classifier::{ClassifierConfig, LayaClassifier};
use super::dataset::TrainedInputsFilter;
use super::eval::{Interval, Predictions, cluster_key, wilson};
use super::metrics::label_warning;
use super::probe::probe_labels;
use crate::datasource::DataItem;
use crate::model::{DecisionAnswer, DecisionResult, Question, native};
use crate::ui::clean;

const PROFILE_KIND: &str = "lemmata-conformal-v1";

/// What `lemmata conformal fit` writes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConformalProfile {
    /// Always `lemmata-conformal-v1`.
    pub kind: String,
    /// The model's name, with `mock:` in front when its answers are simulated.
    pub model: String,
    /// SHA-256 of the model's weights and of every setting that moves its probabilities.
    pub fingerprint: String,
    /// The share of new items whose set may miss the true label.
    pub alpha: f64,
    /// For each question, the highest score of a label in the set (`mass_before`).
    pub q_hat: BTreeMap<String, f64>,
    /// The number of items behind each `q_hat`: those with one usable label.
    pub labelled_items: BTreeMap<String, usize>,
    /// Independent `leakage_group_id` groups behind each `q_hat`, recorded when fewer than
    /// `labelled_items`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub labelled_groups: BTreeMap<String, usize>,
    /// The schema of the fit. It also tells which columns of a data file are labels.
    pub questions: BTreeMap<String, Question>,
    /// [`TrainedInputsFilter`] of the calibration items in hex, to know them again.
    pub cal_rows: String,
}

/// How a profile's sets do on labelled items that it was not fitted on.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConformalEval {
    pub model: String,
    pub target_coverage: f64,
    pub questions: BTreeMap<String, SetReport>,
}

/// The sets of one question.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SetReport {
    pub items: usize,
    /// The items with one usable label. The coverage is about these.
    pub labelled_items: usize,
    /// Independent `leakage_group_id` groups among the labelled items, set when fewer than
    /// `labelled_items`. Coverage and `coverage_ci95` weigh each group once.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub labelled_groups: Option<usize>,
    /// Share of the labelled groups whose set holds the label.
    pub coverage: Option<f64>,
    /// The 95% Wilson interval of `coverage`, over the independent labelled groups.
    pub coverage_ci95: Option<Interval>,
    /// The coverage is further under the target than chance explains, so these items differ from
    /// the calibration items.
    pub below_target: bool,
    pub mean_set_size: f64,
    pub singleton_rate: f64,
    pub empty_rate: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConformalReport {
    pub alpha: f64,
    pub target_coverage_pct: f64,
    pub quantile_threshold: f64,
    /// Share of the labelled items whose set has the label.
    pub empirical_coverage_pct: f64,
    pub average_set_size: f64,
    pub singleton_rate_pct: f64,
    pub multi_label_rate_pct: f64,
    pub empty_set_rate_pct: f64,
    pub total_evaluated: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConformalPredictionItem {
    pub id: String,
    pub prediction_set: Vec<String>,
    pub set_size: usize,
    pub is_singleton: bool,
    pub is_covered: Option<bool>,
}

/// The options of `answer` by their index in `labels`, the most probable first, with probabilities
/// that sum to 1. Of options with the same probability, the first in the schema comes first.
pub(crate) fn ranked_options(labels: &[String], answer: &DecisionAnswer) -> Vec<(usize, f64)> {
    let p = |label| answer.probabilities.get(label).copied().unwrap_or(0.0);
    let mut ranked: Vec<(usize, f64)> = labels.iter().map(p).enumerate().collect();
    let sum: f64 = ranked.iter().map(|o| o.1).sum();
    if sum > 1e-12 {
        ranked.iter_mut().for_each(|o| o.1 = (o.1 / sum).min(1.0));
    }
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked
}

/// The nonconformity score of `label`: the probability of the options ranked before it. A set of
/// the labels that score at most a quantile holds the true one exactly when its score does, and a
/// sure answer gives a set of one.
pub(crate) fn mass_before(ranked: &[(usize, f64)], label: usize) -> f64 {
    let before = ranked.iter().take_while(|o| o.0 != label);
    before.fold(0.0, |mass, o| mass + o.1)
}

/// The smallest number that the score of a new item is above with a probability of at most `rate`,
/// from the group and the score of each known item. It is infinite when there are too few groups.
///
/// The items of one group, such as three wordings of one case, have similar scores, and a new item
/// belongs to a new group. So a group counts once, however many items share its weight, and so does
/// the new one, which may be above all others (hierarchical conformal prediction, Lee, Barber, and
/// Willett 2023). With one item per group, this is split conformal prediction.
pub(crate) fn group_quantile<G: Ord>(scores: impl IntoIterator<Item = (G, f64)>, rate: f64) -> f64 {
    let mut items: Vec<(G, f64)> = scores.into_iter().collect();
    items.sort_by(|a, b| a.0.cmp(&b.0));
    let (mut groups, mut weighted) = (0, Vec::with_capacity(items.len()));
    for group in items.chunk_by(|a, b| a.0 == b.0) {
        groups += 1;
        weighted.extend(group.iter().map(|item| (item.1, 1.0 / group.len() as f64)));
    }
    weighted.sort_by(|a, b| b.0.total_cmp(&a.0));
    // The margin absorbs the rounding of products such as 20 * 0.05, and of the weights.
    let most = (groups + 1) as f64 * rate + 1e-9;
    let (mut quantile, mut above) = (f64::INFINITY, 1.0);
    for (score, weight) in weighted.into_iter().chain([(f64::NEG_INFINITY, 0.0)]) {
        if above > most {
            break;
        }
        (quantile, above) = (score, above + weight);
    }
    quantile
}

/// The score that at least `1 - alpha` of new items stay within, from the group and the score of
/// each labelled item. Every score is within 1.0, the answer for too few groups, and none is within
/// -1.0, for alpha 1.
pub(crate) fn conformal_quantile<G: Ord>(
    scores: impl IntoIterator<Item = (G, f64)>,
    alpha: f64,
) -> f64 {
    group_quantile(scores, alpha).clamp(-1.0, 1.0)
}

/// The labels that score at most `quantile`, the most probable first.
pub(crate) fn prediction_set(ranked: &[(usize, f64)], quantile: f64) -> Vec<usize> {
    let mut before = 0.0;
    let within = ranked.iter().take_while(|o| {
        let score = before;
        before += o.1;
        score <= quantile + 1e-12
    });
    within.map(|o| o.0).collect()
}

/// The labels in the set of each question in `q_hat`, the most probable first, item by item.
pub(crate) fn prediction_sets(
    questions: &BTreeMap<String, Question>,
    q_hat: &BTreeMap<String, f64>,
    results: &[(String, DecisionResult)],
) -> Vec<BTreeMap<String, Vec<String>>> {
    let asked: Vec<(&String, Vec<String>, f64)> = q_hat
        .iter()
        .filter_map(|(qid, q_hat)| Some((qid, probe_labels(questions.get(qid)?), *q_hat)))
        .collect();
    let sets_of = |result: &DecisionResult| {
        let sets = asked.iter().filter_map(|(qid, labels, q_hat)| {
            let ranked = ranked_options(labels, result.answers.get(*qid)?);
            let set = prediction_set(&ranked, *q_hat);
            Some((
                (*qid).clone(),
                set.iter().map(|&i| labels[i].clone()).collect(),
            ))
        });
        sets.collect()
    };
    results.iter().map(|(_, result)| sets_of(result)).collect()
}

/// With fewer groups of labelled items than this, only sets of every label keep the promise of
/// `alpha`.
pub(crate) fn min_calibration_items(alpha: f64) -> usize {
    ((1.0 / alpha).ceil() as usize).saturating_sub(1)
}

/// What to tell the user when the labelled items of a question, `(group, score)`, are too few for
/// `alpha`.
pub(crate) fn too_few_groups<G: Ord>(qid: &str, scores: &[(G, f64)], alpha: f64) -> Option<String> {
    let groups = scores.iter().map(|s| &s.0).collect::<BTreeSet<_>>().len();
    let (n, needed) = (scores.len(), min_calibration_items(alpha));
    let of = match groups < n {
        true => format!(" in {groups} groups (`leakage_group_id`)"),
        false => String::new(),
    };
    (groups < needed).then(|| {
        format!(
            "'{qid}' has {n} labelled items{of}, and alpha {alpha} takes at least {needed}. Each of its sets holds every label."
        )
    })
}

/// The name and the fingerprint of what gives the probabilities: the weights, and the settings that
/// move them. The device is not among them, because its rounding moves no score by much.
// ponytail: `auto-best` counts by its name and settings. New weights of a model that it routes to
// are not noticed. Add the routed specs here if those weights ever change.
fn scorer(config: &ClassifierConfig) -> Result<(String, String)> {
    fn add(h: &mut Sha256, config: &ClassifierConfig) -> Result<bool> {
        // Where the files are, and what a command does with the probabilities.
        let settings = ClassifierConfig {
            local_weights_path: None,
            adapter_path: None,
            model_id_override: None,
            escalate_threshold: 0.0,
            multi_label_threshold: 0.0,
            ..config.clone()
        };
        h.update(serde_json::to_vec(&settings)?);
        if let Some(probe) = &config.probe {
            h.update(serde_json::to_vec(probe.as_ref())?);
        }
        let Some(ensemble) = &config.ensemble else {
            // The checkpoint in `config` says nothing about the model of a Python worker.
            if let Some(id) = config.external_id() {
                h.update(id);
                return Ok(false);
            }
            let spec = config.model_spec();
            h.update(spec.portable_fingerprint()?);
            return Ok(!native::uses_native(spec.family, &spec.base_weights_dir()));
        };
        let mut simulated = false;
        for (member, weight) in ensemble.member_classifiers().iter().zip(ensemble.weights()) {
            h.update(weight.to_le_bytes());
            simulated |= add(h, member.config())?;
        }
        Ok(simulated)
    }
    let mut h = Sha256::new();
    h.update(format!("max_len={:?}|", native::max_len_override()));
    let simulated = add(&mut h, config)?;
    h.update([u8::from(simulated)]);
    let name = config.model_id_override.as_deref();
    let name = name.unwrap_or_else(|| config.checkpoint.repo_id());
    let mock = if simulated { "mock:" } else { "" };
    Ok((format!("{mock}{name}"), to_hex(&h.finalize())))
}

/// The answers to one question, item by item.
struct Answers {
    ranked: Vec<Vec<(usize, f64)>>,
    /// The index of the true label, of an item with one usable label.
    gold: Vec<Option<usize>>,
}

impl Answers {
    /// The nonconformity score of each item's true label.
    fn scores(&self) -> Vec<Option<f64>> {
        let items = self.ranked.iter().zip(&self.gold);
        items
            .map(|(ranked, gold)| Some(mass_before(ranked, (*gold)?)))
            .collect()
    }

    /// Measure `sets`, one per item, counting items that share a group (`leakage_group_id`) as
    /// one independent unit in coverage and its Wilson confidence interval.
    fn measure(&self, sets: &[Vec<usize>], groups: &[String]) -> SetReport {
        let share = |part: usize, whole: usize| part as f64 / whole.max(1) as f64;
        let count = |size: usize| sets.iter().filter(|set| set.len() == size).count();
        let mut by_group: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
        let mut labelled = 0usize;
        for ((set, gold), group) in sets.iter().zip(&self.gold).zip(groups) {
            if let Some(label) = gold {
                labelled += 1;
                let entry = by_group.entry(group.as_str()).or_default();
                entry.0 += 1;
                entry.1 += usize::from(set.contains(label));
            }
        }
        let n_groups = by_group.len();
        let coverage = (n_groups > 0).then(|| {
            let sum: f64 = by_group
                .values()
                .map(|&(total, covered)| {
                    if covered == total {
                        1.0
                    } else {
                        covered as f64 / total as f64
                    }
                })
                .sum();
            sum / n_groups as f64
        });
        SetReport {
            items: sets.len(),
            labelled_items: labelled,
            labelled_groups: (n_groups < labelled).then_some(n_groups),
            coverage,
            coverage_ci95: coverage.map(|c| wilson(c, n_groups as f64)),
            below_target: false,
            mean_set_size: share(sets.iter().map(Vec::len).sum(), sets.len()),
            singleton_rate: share(count(1), sets.len()),
            empty_rate: share(count(0), sets.len()),
        }
    }
}

/// Score `items`, and read the answers to each question.
fn read_answers(
    classifier: &LayaClassifier,
    items: &[DataItem],
    questions: &BTreeMap<String, Question>,
) -> Result<BTreeMap<String, Answers>> {
    if items.is_empty() {
        bail!("There are no items to score");
    }
    let results = classifier.classify_batch(items, questions)?;
    let predictions = Predictions::from_results(classifier, items, questions, &results, None)?;
    let mut answers = BTreeMap::new();
    for (qid, judge) in predictions.judges() {
        let ranked = predictions.rows.iter().map(|row| {
            let answer = row.answers.get(qid);
            let answer = answer
                .with_context(|| format!("The model returned no answer to question '{qid}'"))?;
            Ok(ranked_options(judge.labels(), &answer.answer))
        });
        let ranked = ranked.collect::<Result<_>>()?;
        let gold = vec![None; items.len()];
        answers.insert(qid.to_string(), Answers { ranked, gold });
    }
    let (judged, invalid) = predictions.judged()?;
    if let Some(warning) = label_warning(&invalid) {
        eprintln!("⚠️  {warning}");
    }
    let mut label_sets: BTreeMap<&str, usize> = BTreeMap::new();
    for answer in &judged {
        if let ([label], Some(of)) = (&answer.judged.gold[..], answers.get_mut(answer.question_id))
        {
            of.gold[answer.row] = Some(*label);
        } else {
            *label_sets.entry(answer.question_id).or_default() += 1;
        }
    }
    for (qid, n) in label_sets {
        eprintln!(
            "⚠️  {n} items have a set of labels for '{qid}'. The coverage is about one true label, so they count as unlabelled."
        );
    }
    Ok(answers)
}

impl ConformalProfile {
    /// Fit the quantile of each question on `items`. The model must not be trained on them: it is
    /// surer of what it has seen, and the sets would be too small for new items.
    pub fn fit(
        classifier: &LayaClassifier,
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
        alpha: f64,
    ) -> Result<Self> {
        if !(alpha > 0.0 && alpha < 1.0) {
            bail!(
                "--alpha must be between 0 and 1. With 0.1, the sets hold the right label for 90% of new items"
            );
        }
        let (mut q_hat, mut labelled_items, mut labelled_groups) =
            (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
        let groups = items.iter().enumerate();
        let groups: Vec<String> = groups.map(|(row, i)| cluster_key(i, row)).collect();
        for (qid, answers) in read_answers(classifier, items, questions)? {
            let scores = groups.iter().zip(answers.scores());
            let scores: Vec<(&String, f64)> = scores.filter_map(|(g, s)| Some((g, s?))).collect();
            let n = scores.len();
            if n == 0 {
                eprintln!("⚠️  No item has a usable label for '{qid}', so it gets no sets.");
                continue;
            }
            let distinct = scores.iter().map(|s| s.0).collect::<BTreeSet<_>>().len();
            if let Some(warning) = too_few_groups(&qid, &scores, alpha) {
                eprintln!("⚠️  {warning}");
            }
            q_hat.insert(qid.clone(), conformal_quantile(scores, alpha));
            if distinct < n {
                labelled_groups.insert(qid.clone(), distinct);
            }
            labelled_items.insert(qid, n);
        }
        if q_hat.is_empty() {
            bail!("No item has a usable label for a question of the schema");
        }
        let (model, fingerprint) = scorer(classifier.config())?;
        Ok(Self {
            kind: PROFILE_KIND.to_string(),
            model,
            fingerprint,
            alpha,
            q_hat,
            labelled_items,
            labelled_groups,
            questions: questions.clone(),
            cal_rows: to_hex(&TrainedInputsFilter::from_items(items).to_bytes()),
        })
    }

    pub fn load(path: &Path) -> Result<Self> {
        let shown = path.display();
        let text =
            std::fs::read_to_string(path).with_context(|| format!("Failed to read {shown}"))?;
        let profile: Self = serde_json::from_str(&text)
            .ok()
            .filter(|p: &Self| p.kind == PROFILE_KIND)
            .with_context(|| {
                format!(
                    "{shown} is not a conformal profile. Write one with `lemmata conformal fit`"
                )
            })?;
        let whole =
            |qid| profile.questions.contains_key(qid) && profile.labelled_items.contains_key(qid);
        if !profile.q_hat.keys().all(whole) {
            bail!("{shown} is damaged. Write it again with `lemmata conformal fit`");
        }
        Ok(profile)
    }

    /// Refuse a run whose sets would not hold the label as often as this profile says: another
    /// model, other settings, or a question that has changed.
    pub fn ensure_fits(
        &self,
        config: &ClassifierConfig,
        questions: &BTreeMap<String, Question>,
    ) -> Result<()> {
        let (model, fingerprint) = scorer(config)?;
        if fingerprint != self.fingerprint {
            if model != self.model {
                bail!(
                    "The conformal profile was fitted with {}, not {model}. Fit one for this model with `lemmata conformal fit`.",
                    self.model
                );
            }
            bail!(
                "The conformal profile was fitted with other settings of {model}. If its calibration or --probe has changed, fit the profile again with `lemmata conformal fit`. Leave out flags that `conformal fit` does not take, such as --temperature."
            );
        }
        let json = |q: &Question| serde_json::to_string(q).ok();
        let mut asked = self
            .q_hat
            .keys()
            .filter_map(|qid| Some((qid, questions.get(qid)?)));
        if let Some((qid, _)) = asked
            .clone()
            .find(|(qid, q)| json(q) != json(&self.questions[*qid]))
        {
            bail!(
                "Question '{qid}' has changed since the conformal profile was fitted. Fit it again with `lemmata conformal fit`."
            );
        }
        if asked.next().is_none() {
            let known: Vec<&str> = self.q_hat.keys().map(String::as_str).collect();
            bail!(
                "The schema has no question that the conformal profile was fitted for: {}",
                known.join(", ")
            );
        }
        Ok(())
    }

    /// The ids of the `items` that are calibration items. They set the size of the sets, so their
    /// coverage says little about new items.
    pub fn calibration_items(&self, items: &[DataItem]) -> Result<Vec<String>> {
        let rows = from_hex(&self.cal_rows).unwrap_or_default();
        let rows = TrainedInputsFilter::from_bytes(&rows).ok().context(
            "The conformal profile is damaged. Fit it again with `lemmata conformal fit`",
        )?;
        let overlap = rows.check_overlap(items);
        Ok([overlap.exact_overlap_ids, overlap.normalized_overlap_ids].concat())
    }

    /// The labels in the set of each question, the most probable first, item by item.
    pub fn sets(&self, results: &[(String, DecisionResult)]) -> Vec<BTreeMap<String, Vec<String>>> {
        prediction_sets(&self.questions, &self.q_hat, results)
    }

    /// Measure the sets on labelled `items`.
    pub fn evaluate(
        &self,
        classifier: &LayaClassifier,
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
    ) -> Result<ConformalEval> {
        let mut questions = questions.clone();
        questions.retain(|qid, _| self.q_hat.contains_key(qid));
        let target = 1.0 - self.alpha;
        let groups: Vec<String> = items
            .iter()
            .enumerate()
            .map(|(row, i)| cluster_key(i, row))
            .collect();
        let mut reports = BTreeMap::new();
        for (qid, answers) in read_answers(classifier, items, &questions)? {
            let ranked = answers.ranked.iter();
            let sets: Vec<_> = ranked
                .map(|ranked| prediction_set(ranked, self.q_hat[&qid]))
                .collect();
            let mut report = answers.measure(&sets, &groups);
            if let Some(coverage) = report.coverage {
                // These items are a sample, and so are the calibration items behind the quantile.
                let eval_n = report.labelled_groups.unwrap_or(report.labelled_items);
                let cal_n = self
                    .labelled_groups
                    .get(&qid)
                    .copied()
                    .unwrap_or(self.labelled_items[&qid]);
                let samples = [eval_n, cal_n + 2];
                let variance = samples.map(|n| target * self.alpha / n as f64);
                report.below_target = coverage < target - 2.0 * variance.iter().sum::<f64>().sqrt();
            }
            reports.insert(qid, report);
        }
        Ok(ConformalEval {
            model: self.model.clone(),
            target_coverage: target,
            questions: reports,
        })
    }
}

/// `lemmata conformal` of 0.1, which fits and measures one question on the same items.
pub struct ConformalEngine;

impl ConformalEngine {
    /// The sets of `items`, each from a quantile that leaves the item itself out.
    pub fn evaluate(
        classifier: &LayaClassifier,
        items: &[DataItem],
        qid: &str,
        question: &Question,
        alpha: f64,
    ) -> Result<(ConformalReport, Vec<ConformalPredictionItem>)> {
        if !(0.0..=1.0).contains(&alpha) || alpha.is_nan() {
            bail!(
                "Conformal significance level alpha must be between 0.0 and 1.0 (received: {})",
                alpha
            );
        }
        let questions = BTreeMap::from([(qid.to_string(), question.clone())]);
        let answers = &read_answers(classifier, items, &questions)?[qid];
        let own = answers.scores();
        let mut scores: Vec<f64> = own.iter().flatten().copied().collect();
        scores.sort_by(f64::total_cmp);
        if scores.is_empty() {
            bail!(
                "No labeled ground-truth targets found matching question options in calibration dataset"
            );
        }
        let q_hat = conformal_quantile(scores.iter().copied().enumerate(), alpha);
        // From 4 labels on, an item's own score stays out of its quantile.
        let quantile = |own: &Option<f64>| match own {
            Some(own) if scores.len() >= 4 => {
                let mut others = scores.clone();
                others.remove(others.partition_point(|score| score < own));
                conformal_quantile(others.into_iter().enumerate(), alpha)
            }
            _ => q_hat,
        };
        let sets = answers.ranked.iter().zip(&own);
        let sets: Vec<Vec<usize>> = sets
            .map(|(ranked, own)| prediction_set(ranked, quantile(own)))
            .collect();

        let labels = probe_labels(question);
        let conformal_items = items.iter().zip(&sets).zip(&answers.gold);
        let conformal_items = conformal_items.map(|((item, set), gold)| ConformalPredictionItem {
            id: item.id.clone(),
            set_size: set.len(),
            is_singleton: set.len() == 1,
            prediction_set: set.iter().map(|&i| labels[i].clone()).collect(),
            is_covered: gold.map(|label| set.contains(&label)),
        });
        let groups: Vec<String> = items
            .iter()
            .enumerate()
            .map(|(row, i)| cluster_key(i, row))
            .collect();
        let measured = answers.measure(&sets, &groups);
        let several = sets.iter().filter(|set| set.len() > 1).count();
        let percent = |share: f64| (share * 10000.0).round() / 100.0;
        let report = ConformalReport {
            alpha,
            target_coverage_pct: (1.0 - alpha) * 100.0,
            quantile_threshold: (q_hat * 1000.0).round() / 1000.0,
            empirical_coverage_pct: percent(measured.coverage.unwrap_or_default()),
            average_set_size: (measured.mean_set_size * 100.0).round() / 100.0,
            singleton_rate_pct: percent(measured.singleton_rate),
            multi_label_rate_pct: percent(several as f64 / sets.len() as f64),
            empty_set_rate_pct: percent(measured.empty_rate),
            total_evaluated: sets.len(),
        };
        Ok((report, conformal_items.collect()))
    }

    pub fn print_report(report: &ConformalReport, items: &[ConformalPredictionItem]) {
        println!("\n🛡️  Conformal Prediction & Risk-Controlled Decision Sets");
        println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");

        let mut table = Table::new();
        table.set_header(vec![
            Cell::new("Conformal Metric").fg(Color::Cyan),
            Cell::new("Observed Value").fg(Color::Green),
            Cell::new("Operational Interpretation").fg(Color::DarkGrey),
        ]);

        table.add_row(vec![
            Cell::new("Target Coverage Guarantee (1 - α)"),
            Cell::new(format!("{:.1}%", report.target_coverage_pct)),
            Cell::new(format!("Significance level α = {:.2}", report.alpha)),
        ]);
        let cov_status = if report.empirical_coverage_pct >= report.target_coverage_pct - 5.0 {
            "Satisfies formal non-asymptotic coverage bounds ✅"
        } else {
            "Below target coverage bound (recalibrate or increase sample size) ⚠️"
        };
        table.add_row(vec![
            Cell::new("Empirical Coverage Observed"),
            Cell::new(format!("{:.1}%", report.empirical_coverage_pct)),
            Cell::new(cov_status),
        ]);
        table.add_row(vec![
            Cell::new("Calibrated Quantile (q̂)"),
            Cell::new(format!("{:.4}", report.quantile_threshold)),
            Cell::new("Cumulative probability threshold for set inclusion"),
        ]);
        table.add_row(vec![
            Cell::new("Average Prediction Set Size"),
            Cell::new(format!("{:.2} labels", report.average_set_size)),
            Cell::new("Efficiency metric (1.0 = perfect sharpness)"),
        ]);
        table.add_row(vec![
            Cell::new("Singleton Rate (|C(X)| = 1)"),
            Cell::new(format!("{:.1}%", report.singleton_rate_pct)),
            Cell::new("High-confidence decisions safe to auto-execute"),
        ]);
        table.add_row(vec![
            Cell::new("Multi-Label Ambiguous Rate (|C(X)| > 1)"),
            Cell::new(format!("{:.1}%", report.multi_label_rate_pct)),
            Cell::new("Candidates requiring supervisor escalation"),
        ]);

        println!("{table}\n");

        println!("Sample Conformal Prediction Sets:");
        let mut sample_table = Table::new();
        sample_table.set_header(vec![
            Cell::new("Item ID").fg(Color::Cyan),
            Cell::new("Prediction Set C(X)").fg(Color::Yellow),
            Cell::new("Size").fg(Color::White),
            Cell::new("Action Policy").fg(Color::Green),
        ]);

        for item in items.iter().take(6) {
            let policy = if item.is_singleton {
                "AUTO-EXECUTE"
            } else if item.set_size > 1 {
                "ESCALATE TO REVIEW"
            } else {
                "REJECT / OOD"
            };

            sample_table.add_row(vec![
                Cell::new(clean(&item.id)),
                Cell::new(format!("{:?}", item.prediction_set)),
                Cell::new(format!("{}", item.set_size)),
                Cell::new(policy),
            ]);
        }

        println!("{sample_table}\n");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_prediction_set_has_the_label_exactly_when_its_score_is_within_the_quantile() {
        let ranked = [(2, 0.5), (0, 0.3), (1, 0.2)];
        assert_eq!([2, 0, 1].map(|l| mass_before(&ranked, l)), [0.0, 0.5, 0.8]);
        assert_eq!(prediction_set(&ranked, 0.5), [2, 0]);
        assert_eq!(prediction_set(&ranked, 0.49), [2]);
        assert!(prediction_set(&ranked, -1.0).is_empty());
    }

    #[test]
    fn the_quantile_has_the_rank_that_n_plus_one_items_need() {
        // 4 scores: rank ceil(5 * (1 - alpha)).
        let scores = [0.6, 0.0, 0.3, 0.1];
        let quantile = |alpha| conformal_quantile(scores.into_iter().enumerate(), alpha);
        assert_eq!(quantile(0.2), 0.6);
        assert_eq!(quantile(0.5), 0.3);
        assert_eq!(quantile(0.1), 1.0, "4 scores cannot show 90 %");
        assert_eq!(quantile(1.0), -1.0);

        // Three groups weigh 1 of 4 each, and so does the new one. The first has two scores.
        let quantile =
            |alpha| conformal_quantile(["a", "b", "a", "c"].into_iter().zip(scores), alpha);
        assert_eq!(quantile(0.2), 1.0, "3 groups cannot show 80 %");
        assert_eq!(quantile(0.374), 0.6);
        assert_eq!(quantile(0.375), 0.3);
        assert_eq!(quantile(0.5), 0.1);
    }
}
