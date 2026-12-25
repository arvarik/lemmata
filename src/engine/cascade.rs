//! Deferral to System 2: decide which items System 1 keeps and which it hands to a larger model or
//! a person.
//!
//! `fit` picks the loosest risk threshold whose kept items reach a target accuracy with a stated
//! confidence. It tests a fixed grid of thresholds with an exact binomial test and a Bonferroni
//! correction, as in Learn then Test (Angelopoulos et al., arXiv:2110.01052). lemmata never
//! calls System 2 itself.

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::datasource::DataItem;
use crate::engine::attest::model_provenance_id;
use crate::engine::classifier::LayaClassifier;
use crate::engine::eval::{JudgedAnswer, Predictions};
use crate::engine::hierarchical::deciding_answers;
use crate::engine::metrics::label_warning;
use crate::model::{DecisionAnswer, DecisionResult, Question};

/// Where an item goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SystemTier {
    System1Fast,
    System2Deliberative,
}

impl SystemTier {
    pub fn badge(&self) -> &'static str {
        match self {
            Self::System1Fast => "⚡ KEEP (System 1)",
            Self::System2Deliberative => "🧠 DEFER (System 2)",
        }
    }
}

/// Settings for `defer run`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CascadeConfig {
    /// Keep an item when its risk is at or below this value.
    pub risk_threshold: f64,
    pub system2_cost_per_call: f64,
}

impl Default for CascadeConfig {
    fn default() -> Self {
        Self {
            risk_threshold: 0.45,
            system2_cost_per_call: 0.005,
        }
    }
}

/// The routing decision for one item.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CascadeDecision {
    pub item_id: String,
    pub tier: SystemTier,
    /// 1 minus the smallest top-option probability across the item's questions.
    pub risk: f64,
    /// The model abstained on a question of the item, so the item goes to System 2 at any risk.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub abstained: bool,
    pub system1_result: DecisionResult,
    pub cost_usd: f64,
    /// A prompt for System 2 with the System 1 probabilities, for deferred items only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_seed: Option<String>,
}

impl CascadeDecision {
    /// Where the item goes, and in a word why.
    pub fn badge(&self) -> &'static str {
        match self.abstained {
            true => "🤷 ABSTAIN (System 2)",
            false => self.tier.badge(),
        }
    }
}

/// How a run divides its items: the three shares add up to 1.
#[derive(Debug, Clone, PartialEq)]
pub struct DeferSummary {
    /// Share of the items that System 1 keeps, the total coverage.
    pub coverage: f64,
    /// Share of the items in which the model abstained. `None` when no answer says whether it did.
    pub abstain_rate: Option<f64>,
    /// Share of the items that the threshold defers.
    pub deferral_rate: f64,
    /// Accuracy of the kept items that have a label. `None` without any.
    pub kept_accuracy: Option<f64>,
}

/// The fixed risk thresholds that `fit` tests. Fixing them before the data arrives keeps the
/// Bonferroni guarantee valid.
pub const RISK_GRID: [f64; 20] = [
    0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
    0.60, 0.70, 0.80, 0.90, 1.00,
];

/// One tested threshold.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeferPoint {
    pub threshold: f64,
    pub kept: usize,
    pub kept_correct: usize,
    /// Independent kept groups (`leakage_group_id`) used in the Clopper-Pearson bound, set when
    /// several labelled items share a group.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kept_groups: Option<usize>,
    /// Share of the labelled items that System 1 keeps. An item in which the model abstained is
    /// never one of them.
    pub coverage: f64,
    /// `None` when the threshold keeps no item.
    pub kept_accuracy: Option<f64>,
    /// One-sided Clopper-Pearson lower bound on the accuracy of kept items.
    pub accuracy_lower_bound: f64,
    pub deferral_cost_per_1000: f64,
    /// The lower bound reaches the target accuracy.
    pub certified: bool,
}

/// The threshold that `fit` chose. `defer run --policy` reads this file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeferPolicy {
    pub checkpoint: String,
    pub threshold: f64,
    pub target_accuracy: f64,
    /// With this probability, the kept items reach the target accuracy on new data from the same
    /// distribution.
    pub confidence: f64,
    pub labelled_items: usize,
    /// Distinct `leakage_group_id` groups among the labelled items, set when fewer than
    /// `labelled_items`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub labelled_groups: Option<usize>,
    pub coverage: f64,
    pub kept_accuracy: f64,
    pub accuracy_lower_bound: f64,
    /// Share of the labelled items in which the model abstained. They go to System 2 before the
    /// threshold. `coverage`, `abstain_rate`, and `deferral_rate` add up to 1.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub abstain_rate: f64,
    /// Share of the labelled items that the threshold defers.
    pub deferral_rate: f64,
    /// What System 2 costs for 1000 items, abstentions included.
    pub deferral_cost_per_1000: f64,
}

pub(crate) fn is_zero(share: &f64) -> bool {
    *share == 0.0
}

/// The result of `fit`: every tested threshold, and the chosen one when one is certified.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeferFit {
    pub labelled_items: usize,
    /// Distinct `leakage_group_id` groups among the labelled items, set when fewer than
    /// `labelled_items`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub labelled_groups: Option<usize>,
    /// As [`DeferPolicy::abstain_rate`].
    #[serde(default, skip_serializing_if = "is_zero")]
    pub abstain_rate: f64,
    /// Per-threshold error level: (1 - confidence) / number of thresholds.
    pub alpha: f64,
    pub points: Vec<DeferPoint>,
    pub policy: Option<DeferPolicy>,
    /// Kept items, all correct, that the smallest certifiable set needs.
    pub min_items_needed: usize,
    /// System 1's accuracy on every labelled item, for the run ledger. An abstention is right only
    /// when it is the label.
    #[serde(skip)]
    pub accuracy: Option<f64>,
    /// System 1's latency on each scored item, for the run ledger's cost columns.
    #[serde(skip)]
    pub latencies_ms: Vec<f64>,
}

pub struct CascadeRouter {
    config: CascadeConfig,
}

impl CascadeRouter {
    pub fn new(config: CascadeConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &CascadeConfig {
        &self.config
    }

    /// 1 minus the smallest top-option probability across the questions: an item is only as safe
    /// as its least certain answer, in a taxonomy on its path. An answer without option
    /// probabilities uses its confidence.
    pub fn risk(result: &DecisionResult) -> f64 {
        risk_of(deciding_answers(&result.answers).into_values())
    }

    /// Build a keep-or-defer decision from an already-computed `DecisionResult`.
    pub fn route_with_result(&self, item: &DataItem, res: DecisionResult) -> CascadeDecision {
        let risk = Self::risk(&res);
        let decides = deciding_answers(&res.answers);
        let abstained = decides.values().any(|a| a.abstained == Some(true));
        let tier = if !abstained && risk <= self.config.risk_threshold {
            SystemTier::System1Fast
        } else {
            SystemTier::System2Deliberative
        };
        let (cost_usd, prompt_seed) = match tier {
            SystemTier::System1Fast => (0.0, None),
            SystemTier::System2Deliberative => {
                let state = item.state_text();
                let prompt = format!(
                    "Input context:\n{state}\n\nSystem 1 probabilities:\n{}\nSystem 1 risk: {:.1}%\n\nPlease deliberate and provide the final structured classification.",
                    format_priors(&res),
                    risk * 100.0
                );
                (self.config.system2_cost_per_call, Some(prompt))
            }
        };
        CascadeDecision {
            item_id: item.id.clone(),
            tier,
            risk: (risk * 10000.0).round() / 10000.0,
            abstained,
            system1_result: res,
            cost_usd,
            prompt_seed,
        }
    }

    /// Classify one item and keep it or defer it.
    pub fn route(
        &self,
        item: &DataItem,
        questions: &BTreeMap<String, Question>,
        classifier: &LayaClassifier,
    ) -> Result<CascadeDecision> {
        let res = classifier.classify(&item.state, questions)?;
        Ok(self.route_with_result(item, res))
    }

    /// How [`Self::route_with_result`] divided `items`. `classifier` gave the results.
    pub fn summarize(
        decisions: &[CascadeDecision],
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
        classifier: &LayaClassifier,
    ) -> Result<DeferSummary> {
        let keeps = |d: &&CascadeDecision| d.tier == SystemTier::System1Fast;
        let share = |n: usize| n as f64 / decisions.len().max(1) as f64;
        let kept = decisions.iter().filter(keeps).count();
        let abstained = decisions.iter().filter(|d| d.abstained).count();
        let mut answers = decisions
            .iter()
            .flat_map(|d| d.system1_result.answers.values());
        let says = answers.any(|a| a.abstained.is_some());
        let results: Vec<_> = decisions
            .iter()
            .map(|d| (d.item_id.clone(), d.system1_result.clone()))
            .collect();
        let predictions = Predictions::from_results(classifier, items, questions, &results, None)?;
        let samples = defer_samples(&predictions, &predictions.judged()?.0);
        let labelled = decisions.iter().zip(samples).filter(|(d, _)| keeps(d));
        let right: Vec<bool> = labelled.filter_map(|(_, s)| Some(s?.1)).collect();
        Ok(DeferSummary {
            coverage: share(kept),
            abstain_rate: says.then(|| share(abstained)),
            deferral_rate: share(decisions.len() - kept - abstained),
            kept_accuracy: (!right.is_empty())
                .then(|| right.iter().filter(|r| **r).count() as f64 / right.len() as f64),
        })
    }

    /// Test every threshold in `RISK_GRID` on labelled items, and choose the loosest one whose
    /// kept items reach `target_accuracy` with probability `confidence`.
    pub fn fit(
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
        classifier: &LayaClassifier,
        target_accuracy: f64,
        confidence: f64,
        system2_cost: f64,
    ) -> Result<DeferFit> {
        if !(target_accuracy > 0.0 && target_accuracy < 1.0)
            || !(confidence > 0.0 && confidence < 1.0)
        {
            bail!("--target-accuracy and --confidence must be strictly between 0 and 1");
        }
        if items.is_empty() {
            bail!("Cannot fit a deferral threshold on an empty dataset");
        }
        let results = classifier.classify_batch(items, questions)?;
        let predictions = Predictions::from_results(classifier, items, questions, &results, None)?;
        let (judged, invalid) = predictions.judged()?;
        if let Some(warning) = label_warning(&invalid) {
            eprintln!("⚠️  {warning}");
        }
        let rows = predictions.rows.iter().map(|row| row.cluster.as_str());
        let samples: Vec<(&str, f64, bool)> = rows
            .zip(defer_samples(&predictions, &judged))
            .filter_map(|(group, s)| {
                let (risk, correct) = s?;
                Some((group, risk, correct))
            })
            .collect();
        if samples.is_empty() {
            bail!("No labelled items with ground truth found. `defer fit` needs labelled data");
        }
        let cfg = classifier.config();
        let name = match cfg.external_id() {
            Some(id) => id,
            None => model_provenance_id(&cfg.model_spec())?,
        };
        Ok(DeferFit {
            latencies_ms: results.iter().map(|(_, r)| r.latency_ms).collect(),
            ..fit_grouped_samples(&samples, target_accuracy, confidence, system2_cost, &name)
        })
    }
}

/// `fit` on `(risk, correct)` pairs that are already scored, treating each sample as its own
/// independent group. An infinite risk is an abstention, which no threshold keeps.
pub fn fit_samples(
    samples: &[(f64, bool)],
    target_accuracy: f64,
    confidence: f64,
    system2_cost: f64,
    checkpoint: &str,
) -> DeferFit {
    let grouped: Vec<(usize, f64, bool)> = samples
        .iter()
        .enumerate()
        .map(|(i, &(risk, correct))| (i, risk, correct))
        .collect();
    fit_grouped_samples(
        &grouped,
        target_accuracy,
        confidence,
        system2_cost,
        checkpoint,
    )
}

/// `fit` on `(group, risk, correct)` triples that are already scored. Items sharing a `group`
/// (`leakage_group_id`) are wordings of one case and share one unit of weight (`1 / group_len`),
/// so correlated wordings do not inflate coverage or the Clopper-Pearson lower bound. An infinite
/// risk is an abstention, which no threshold keeps.
pub fn fit_grouped_samples<G: Ord>(
    samples: &[(G, f64, bool)],
    target_accuracy: f64,
    confidence: f64,
    system2_cost: f64,
    checkpoint: &str,
) -> DeferFit {
    let n_items = samples.len();
    let mut by_group: BTreeMap<&G, Vec<(f64, bool)>> = BTreeMap::new();
    for (group, risk, correct) in samples {
        by_group.entry(group).or_default().push((*risk, *correct));
    }
    let n_groups = by_group.len();
    let has_groups = n_groups < n_items;
    let labelled_groups = has_groups.then_some(n_groups);

    let unit_weight = |count: usize, total: usize| {
        if count == total {
            1.0
        } else {
            count as f64 / total as f64
        }
    };
    let group_share = |pred: fn(&(f64, bool)) -> bool| -> f64 {
        if n_groups == 0 {
            return 0.0;
        }
        let sum: f64 = by_group
            .values()
            .map(|items| unit_weight(items.iter().filter(|s| pred(s)).count(), items.len()))
            .sum();
        sum / n_groups as f64
    };
    let abstain_rate = group_share(|(r, _)| r.is_infinite());
    let accuracy = group_share(|(_, right)| *right);
    let alpha = ((1.0 - confidence) / RISK_GRID.len() as f64).clamp(1e-15, 1.0);
    let safe_target = target_accuracy.clamp(1e-9, 1.0 - 1e-9);

    let points: Vec<DeferPoint> = RISK_GRID
        .iter()
        .map(|&threshold| {
            let mut kept_items = 0usize;
            let mut kept_correct_items = 0usize;
            let mut kept_weight = 0.0f64;
            let mut kept_correct_weight = 0.0f64;
            let mut kept_error_weight = 0.0f64;
            for items in by_group.values() {
                let m = items.len();
                let k_g = items.iter().filter(|(risk, _)| *risk <= threshold).count();
                let c_g = items
                    .iter()
                    .filter(|(risk, correct)| *risk <= threshold && *correct)
                    .count();
                let e_g = k_g - c_g;
                kept_items += k_g;
                kept_correct_items += c_g;
                kept_weight += unit_weight(k_g, m);
                kept_correct_weight += unit_weight(c_g, m);
                kept_error_weight += unit_weight(e_g, m);
            }
            // Floor effective trials and ceil effective errors so fractional group weights never
            // overstate either sample size or kept accuracy in the exact binomial lower bound.
            let n_eff = (kept_weight + 1e-12).floor() as usize;
            let errors_eff = (kept_error_weight - 1e-12).max(0.0).ceil() as usize;
            let k_eff = n_eff.saturating_sub(errors_eff);
            let lower_bound = binomial_lower_bound(k_eff, n_eff, alpha);
            let coverage = if n_groups == 0 {
                0.0
            } else {
                kept_weight / n_groups as f64
            };
            DeferPoint {
                threshold,
                kept: kept_items,
                kept_correct: kept_correct_items,
                kept_groups: has_groups.then_some(n_eff),
                coverage,
                kept_accuracy: (kept_items > 0).then_some(kept_correct_weight / kept_weight),
                accuracy_lower_bound: lower_bound,
                deferral_cost_per_1000: (1.0 - coverage) * 1000.0 * system2_cost,
                certified: n_eff > 0 && lower_bound >= target_accuracy,
            }
        })
        .collect();

    let policy = points
        .iter()
        .filter(|p| p.certified)
        .max_by(|a, b| a.coverage.total_cmp(&b.coverage))
        .map(|p| DeferPolicy {
            checkpoint: checkpoint.to_string(),
            threshold: p.threshold,
            target_accuracy,
            confidence,
            labelled_items: n_items,
            labelled_groups,
            coverage: p.coverage,
            kept_accuracy: p.kept_accuracy.unwrap_or(0.0),
            accuracy_lower_bound: p.accuracy_lower_bound,
            abstain_rate,
            deferral_rate: (1.0 - p.coverage - abstain_rate).max(0.0),
            deferral_cost_per_1000: p.deferral_cost_per_1000,
        });

    DeferFit {
        labelled_items: n_items,
        labelled_groups,
        abstain_rate,
        alpha,
        points,
        policy,
        min_items_needed: (alpha.ln() / safe_target.ln()).ceil().max(1.0) as usize,
        accuracy: (n_groups > 0).then_some(accuracy),
        latencies_ms: Vec::new(),
    }
}

/// The highest option probability of an answer.
fn top_probability(answer: &DecisionAnswer) -> f64 {
    if let Some(p) = answer.probabilities.values().copied().reduce(f64::max) {
        return p;
    }
    if let Some(p) = answer.noul {
        return p.max(1.0 - p);
    }
    answer.confidence
}

/// [`CascadeRouter::risk`] of one item's answers. Without an answer, nothing is certain.
fn risk_of<'a>(answers: impl Iterator<Item = &'a DecisionAnswer>) -> f64 {
    let least_certain = answers.map(top_probability).reduce(f64::min).unwrap_or(0.0);
    let raw = (1.0 - least_certain).clamp(0.0, 1.0);
    // Round to 1e-6 so IEEE-754 representation drift (`1.0 - 0.85 = 0.15000000000000002`)
    // matches `RISK_GRID` thresholds identically in both `fit_samples` and `route`.
    (raw * 1_000_000.0).round() / 1_000_000.0
}

/// The risk of each row of `predictions`, and whether all its `judged` answers are right: `None`
/// for a row without one. The risk takes the answers without a label too, because `defer run`
/// decides on all [`deciding_answers`], and a threshold holds only for the risk that it was fitted
/// on. It is infinite where the model abstained: the row counts, and no threshold keeps it.
pub(crate) fn defer_samples(
    predictions: &Predictions,
    judged: &[JudgedAnswer],
) -> Vec<Option<(f64, bool)>> {
    let mut right = vec![None; predictions.rows.len()];
    for answer in judged {
        let right = &mut right[answer.row];
        *right = Some(right.unwrap_or(true) && answer.judged.correct);
    }
    let rows = predictions.rows.iter().zip(right);
    rows.map(|(row, right)| {
        let answers = row.deciding_answers();
        let risk = match answers.values().any(|a| a.abstained == Some(true)) {
            true => f64::INFINITY,
            false => risk_of(answers.into_values()),
        };
        Some((risk, right?))
    })
    .collect()
}

fn ln_factorials(n: usize) -> Vec<f64> {
    let mut table = vec![0.0; n + 1];
    for i in 1..=n {
        table[i] = table[i - 1] + (i as f64).ln();
    }
    table
}

/// P(X >= k) for X ~ Binomial(n, p).
fn binomial_upper_tail(k: usize, n: usize, p: f64, ln_fact: &[f64]) -> f64 {
    if k == 0 || p >= 1.0 {
        return 1.0;
    }
    if p <= 0.0 {
        return 0.0;
    }
    let (ln_p, ln_q) = (p.ln(), (1.0 - p).ln());
    (k..=n)
        .map(|i| {
            (ln_fact[n] - ln_fact[i] - ln_fact[n - i] + i as f64 * ln_p + (n - i) as f64 * ln_q)
                .exp()
        })
        .sum::<f64>()
        .min(1.0)
}

/// One-sided Clopper-Pearson lower bound on a success rate: with probability 1 - `alpha`, the
/// true rate is at least this value. `correct` of `n` trials succeeded.
pub fn binomial_lower_bound(correct: usize, n: usize, alpha: f64) -> f64 {
    if n == 0 || correct == 0 {
        return 0.0;
    }
    let ln_fact = ln_factorials(n);
    // The tail grows with p. Bisect for the p where it reaches alpha, and keep the lower end so
    // the bound never overstates accuracy.
    let (mut lo, mut hi) = (0.0, correct as f64 / n as f64);
    for _ in 0..60 {
        let mid = (lo + hi) / 2.0;
        if binomial_upper_tail(correct, n, mid, &ln_fact) < alpha {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

fn format_priors(res: &DecisionResult) -> String {
    let mut out = Vec::new();
    for (qid, ans) in &res.answers {
        let mut prob_list: Vec<String> = ans
            .probabilities
            .iter()
            .map(|(k, v)| format!("{}: {:.1}%", k, v * 100.0))
            .collect();
        prob_list.sort();
        out.push(format!("- {}: [{}]", qid, prob_list.join(", ")));
    }
    out.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Checkpoint;

    fn dept_questions() -> BTreeMap<String, Question> {
        BTreeMap::from([(
            "dept".to_string(),
            Question::new_choice("Department", vec!["billing".into(), "technical".into()]),
        )])
    }

    #[test]
    fn lower_bound_matches_exact_clopper_pearson() {
        // Reference values from exact integer binomial sums in Python.
        assert!((binomial_lower_bound(95, 100, 0.05) - 0.897747).abs() < 1e-5);
        assert!((binomial_lower_bound(95, 100, 0.025) - 0.887165).abs() < 1e-5);
        // All correct: the bound is alpha^(1/n).
        assert!((binomial_lower_bound(20, 20, 0.05) - 0.05f64.powf(1.0 / 20.0)).abs() < 1e-6);
        assert_eq!(binomial_lower_bound(0, 10, 0.05), 0.0);
        assert_eq!(binomial_lower_bound(0, 0, 0.05), 0.0);
    }

    #[test]
    fn a_sample_has_the_risk_that_defer_run_sees() {
        // `a` is labelled, and right at 0.9. `b` has no label, but `defer run` keeps or defers the
        // item by its 0.6: the risk is 0.4, not 0.1.
        let questions = BTreeMap::from(
            ["a", "b"].map(|qid| (qid.to_string(), Question::new_noul("Is it so?"))),
        );
        let noul = |p: f64| {
            serde_json::json!({
                "type": "noul", "noul": p, "confidence": 0.0,
                "probabilities": {"false": 1.0 - p, "true": p},
            })
        };
        let result: DecisionResult = serde_json::from_value(serde_json::json!({
            "model": "m", "answers": {"a": noul(0.9), "b": noul(0.6)},
            "input_tokens": 0, "latency_ms": 0.0,
        }))
        .unwrap();
        let item = |id: &str| DataItem::new(id, serde_json::json!({"text": id}), "test");
        let items = [
            item("labelled")
                .with_ground_truth(BTreeMap::from([("a".into(), serde_json::json!(true))])),
            item("unlabelled"),
        ];
        let results = ["labelled", "unlabelled"].map(|id| (id.to_string(), result.clone()));
        let classifier = LayaClassifier::with_checkpoint(Checkpoint::English);
        let predictions =
            Predictions::from_results(&classifier, &items, &questions, &results, None).unwrap();
        let samples = defer_samples(&predictions, &predictions.judged().unwrap().0);
        assert_eq!(samples, [Some((0.4, true)), None]);
        assert_eq!(CascadeRouter::risk(&result), 0.4);
    }

    #[test]
    fn route_keeps_low_risk_and_defers_high_risk() {
        let item = DataItem::new(
            "c1",
            serde_json::json!({ "text": "Invoice payment billing refund charge immediate" }),
            "test",
        );
        let classifier = LayaClassifier::with_checkpoint(Checkpoint::English);
        let keep_all = CascadeRouter::new(CascadeConfig {
            risk_threshold: 1.0,
            ..Default::default()
        });
        let decision = keep_all
            .route(&item, &dept_questions(), &classifier)
            .unwrap();
        assert_eq!(decision.tier, SystemTier::System1Fast);
        assert_eq!(decision.cost_usd, 0.0);

        let defer_all = CascadeRouter::new(CascadeConfig {
            risk_threshold: -1.0,
            ..Default::default()
        });
        let decision = defer_all
            .route(&item, &dept_questions(), &classifier)
            .unwrap();
        assert_eq!(decision.tier, SystemTier::System2Deliberative);
        assert!(decision.cost_usd > 0.0);
        assert!(decision.prompt_seed.is_some());
    }

    #[test]
    fn fit_chooses_the_loosest_certified_threshold() {
        // 200 confident items, all correct, and 100 risky items, half correct.
        let mut samples = vec![(0.01, true); 200];
        samples.extend((0..100).map(|i| (0.5, i % 2 == 0)));
        let fit = fit_samples(&samples, 0.95, 0.95, 0.01, "test");
        let policy = fit.policy.expect("the confident items alone reach 95%");
        // Thresholds from 0.01 to 0.45 keep the same 200 items, and the loosest of them wins.
        assert!((policy.threshold - 0.45).abs() < 1e-9);
        assert!((policy.coverage - 200.0 / 300.0).abs() < 1e-9);
        assert!(policy.accuracy_lower_bound >= 0.95);
        let at = |t: f64| {
            fit.points
                .iter()
                .find(|p| (p.threshold - t).abs() < 1e-9)
                .unwrap()
        };
        assert!(!at(0.005).certified, "keeps nothing");
        assert!(at(0.45).certified);
        assert!(
            !at(0.5).certified,
            "the risky items drop accuracy to 250 / 300"
        );
        assert!(!at(1.0).certified);
    }

    #[test]
    fn fit_needs_labels_and_enough_items() {
        let classifier = LayaClassifier::with_checkpoint(Checkpoint::English);
        let unlabelled = DataItem::new("c3", serde_json::json!({ "text": "Invoice" }), "test");
        assert!(
            CascadeRouter::fit(
                &[unlabelled],
                &dept_questions(),
                &classifier,
                0.95,
                0.95,
                0.005
            )
            .is_err()
        );

        let gt = BTreeMap::from([("dept".to_string(), serde_json::json!("billing"))]);
        let item = DataItem::new(
            "c4",
            serde_json::json!({ "text": "Invoice payment billing refund immediate" }),
            "test",
        )
        .with_ground_truth(gt);
        let fit =
            CascadeRouter::fit(&[item], &dept_questions(), &classifier, 0.95, 0.95, 0.005).unwrap();
        // One item cannot show 95% accuracy at 95% confidence.
        assert!(fit.policy.is_none());
        assert_eq!(fit.points.len(), RISK_GRID.len());
        assert_eq!(fit.min_items_needed, 117);
    }
}
