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
use std::fmt::Write as _;

use crate::datasource::DataItem;
use crate::engine::attest::model_provenance_id;
use crate::engine::classifier::LayaClassifier;
use crate::engine::eval::{JudgedAnswer, Predictions};
use crate::engine::hierarchical::deciding_answers;
use crate::engine::metrics::label_warning;
use crate::model::{DecisionAnswer, DecisionResult, Question};
use crate::ui::html::{
    self, ChartUnit, CoveragePoint, ExampleRow, LegendKind, LineChart, LineSeries, Page, TableCol,
    TableRow, Tone, TrackBaseStyle, TrackLegendItem, data_table, escape, example_list,
    examples_included_note, examples_omitted_note, figure, fmt_cost_usd, fmt_count, fmt_pct,
    fmt_pct_opt, fmt_ratio_of_100, fmt_score, kv_table, line_chart, metric_glossary,
    selective_accuracy_chart_titled, track_legend, track_svg,
};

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
        Self::fit_with_examples(
            items,
            questions,
            classifier,
            target_accuracy,
            confidence,
            system2_cost,
            false,
        )
        .map(|(fit, _)| fit)
    }

    /// Like [`Self::fit`], and when `collect_examples` is `true`, also returns deferred/abstained
    /// items (sorted abstained first, then highest risk first) without scoring the dataset twice.
    pub fn fit_with_examples(
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
        classifier: &LayaClassifier,
        target_accuracy: f64,
        confidence: f64,
        system2_cost: f64,
        collect_examples: bool,
    ) -> Result<(DeferFit, Vec<DeferredExample>)> {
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
        let raw_samples = defer_samples(&predictions, &judged);
        let samples: Vec<(&str, f64, bool)> = predictions
            .rows
            .iter()
            .zip(&raw_samples)
            .filter_map(|(row, s)| {
                let (risk, correct) = (*s)?;
                Some((row.cluster.as_str(), risk, correct))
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
        let fit = DeferFit {
            latencies_ms: results.iter().map(|(_, r)| r.latency_ms).collect(),
            ..fit_grouped_samples(&samples, target_accuracy, confidence, system2_cost, &name)
        };
        let examples = if collect_examples {
            let threshold = fit.policy.as_ref().map(|p| p.threshold);
            let mut out = Vec::new();
            for ((item, pred), sample) in items.iter().zip(&predictions.rows).zip(&raw_samples) {
                let Some((risk, correct)) = *sample else {
                    continue;
                };
                let abstained = risk.is_infinite();
                let deferred = match threshold {
                    Some(tau) => abstained || risk.is_nan() || risk > tau,
                    None => true,
                };
                if !deferred {
                    continue;
                }
                let reason = defer_example_reason(pred);
                out.push(DeferredExample {
                    item_id: item.id.clone(),
                    text: display_item_text(item),
                    risk,
                    abstained,
                    correct,
                    reason,
                });
            }
            sort_deferred_examples(&mut out);
            out
        } else {
            Vec::new()
        };
        Ok((fit, examples))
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

// ============================================================================
// Standalone offline HTML page for `defer fit` (built strictly on `crate::ui::html`)
// ============================================================================

/// Maximum number of deferred-item rows embedded when `--html-examples` is enabled.
const MAX_DEFERRED_EXAMPLES: usize = 500;

/// Deferred-item rows shown outside `<details>` before folding the remainder.
const VISIBLE_DEFERRED_EXAMPLES: usize = 4;

/// Character cap per displayed user-text excerpt so even 500 hostile rows stay well under 2 MB.
const MAX_EXAMPLE_CHARS: usize = 360;

/// One deferred or abstained calibration item shown when `--html-examples` is passed.
#[derive(Debug, Clone)]
pub struct DeferredExample {
    pub item_id: String,
    pub text: String,
    /// `1.0 - min_top_prob`, or `f64::INFINITY` when the model abstained.
    pub risk: f64,
    pub abstained: bool,
    /// Whether System 1 answered all judged questions of this item correctly.
    pub correct: bool,
    /// Concise summary of the least-certain question (e.g. `"department: account 62.1 %"`).
    pub reason: String,
}

/// Context and display options for [`render_defer_html`].
#[derive(Debug, Clone)]
pub struct DeferHtmlContext {
    pub checkpoint: String,
    pub questions: Vec<String>,
    pub val_data: String,
    pub val_data_sha256: Option<String>,
    pub target_accuracy: f64,
    pub confidence: f64,
    pub system2_cost: f64,
    pub include_examples: bool,
    pub deferred_examples: Vec<DeferredExample>,
    pub rerun_cmd: Option<String>,
    pub next_cmd: Option<String>,
}

fn short_checkpoint_name(checkpoint: &str) -> String {
    if let Some((base, _)) = checkpoint.split_once("+ft:") {
        let base = base.split_once('@').map_or(base, |(b, _)| b);
        let short = base.rsplit('/').next().unwrap_or(base);
        format!("{short} (fine-tuned)")
    } else if let Some((base, _)) = checkpoint.split_once('@') {
        base.rsplit('/').next().unwrap_or(base).to_string()
    } else if let Some(short) = checkpoint.strip_prefix("convaiinnovations/") {
        short.to_string()
    } else {
        checkpoint.to_string()
    }
}

fn display_item_text(item: &DataItem) -> String {
    let raw = item
        .state
        .as_object()
        .and_then(|map| map.get("text"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty());
    let text = match raw {
        Some(s) => s.to_string(),
        None => item.state_text().into_owned(),
    };
    let mut iter = text.chars();
    let head: String = iter.by_ref().take(MAX_EXAMPLE_CHARS).collect();
    if iter.next().is_some() {
        format!("{head}…")
    } else {
        head
    }
}

fn defer_example_reason(pred: &crate::engine::eval::Prediction) -> String {
    let deciding = pred.deciding_answers();
    if let Some((qid, _)) = deciding.iter().find(|(_, a)| a.abstained == Some(true)) {
        return format!("{qid}: abstained");
    }
    let least = deciding
        .iter()
        .min_by(|a, b| top_probability(a.1).total_cmp(&top_probability(b.1)));
    let Some((qid, ans)) = least else {
        return String::new();
    };
    let prob = top_probability(ans);
    let label = pred
        .answers
        .get(*qid)
        .map(|p| match &p.predicted {
            serde_json::Value::String(s) => s.clone(),
            other => other.to_string(),
        })
        .unwrap_or_default();
    if label.is_empty() {
        format!("{qid}: top confidence {}", nbsp_pct(prob))
    } else {
        format!("{qid}: {label} ({})", nbsp_pct(prob))
    }
}

fn nbsp_pct(share: f64) -> String {
    fmt_pct(share).replace(" %", "\u{00A0}%")
}

fn nbsp_nonzero_pct(share: f64) -> String {
    if !share.is_finite() {
        return html::DASH.to_string();
    }
    if share > 0.0 && share * 100.0 < 0.05 {
        "<\u{00A0}0.1\u{00A0}%".to_string()
    } else {
        nbsp_pct(share)
    }
}

fn format_alpha(alpha: f64) -> String {
    if !alpha.is_finite() || alpha < 0.0 {
        return html::DASH.to_string();
    }
    if alpha > 0.0 && alpha < 0.0001 {
        format!("{alpha:.2e}")
    } else {
        format!("{alpha:.4}")
    }
}

fn is_exact_full_coverage(fit: &DeferFit, policy: &DeferPolicy) -> bool {
    if fit.abstain_rate > 0.0 || policy.abstain_rate > 0.0 {
        return false;
    }
    if let Some(chosen) = fit
        .points
        .iter()
        .find(|p| (p.threshold - policy.threshold).abs() < 1e-12)
    {
        chosen.kept == fit.labelled_items
    } else {
        policy.coverage >= 1.0 - 1e-12 && policy.deferral_rate <= 1e-12
    }
}

fn sort_deferred_examples(examples: &mut [DeferredExample]) {
    examples.sort_by(|a, b| {
        b.abstained
            .cmp(&a.abstained)
            .then_with(|| b.risk.total_cmp(&a.risk))
            .then_with(|| a.item_id.cmp(&b.item_id))
    });
}

fn format_conf_pct(confidence: f64) -> String {
    if !confidence.is_finite() {
        return html::DASH.to_string();
    }
    let pct = confidence * 100.0;
    if (pct - pct.round()).abs() < 0.05 {
        format!("{:.0}\u{00A0}%", pct.round())
    } else {
        nbsp_pct(confidence)
    }
}

/// Renders a `defer fit` report as one standalone offline HTML page using [`crate::ui::html`].
pub fn render_defer_html(fit: &DeferFit, ctx: &DeferHtmlContext) -> String {
    let display_model = short_checkpoint_name(&ctx.checkpoint);
    let (title, kicker_left, scope_word) = match ctx.questions.as_slice() {
        [one] => (
            format!("Deferral policy: {one} | lemmata"),
            format!("{display_model} · {one}"),
            format!("{one} "),
        ),
        [] => (
            format!("Deferral policy: {display_model} | lemmata"),
            display_model.clone(),
            String::new(),
        ),
        many => (
            format!("Deferral policy: {display_model} | lemmata"),
            format!("{display_model} · {} questions", many.len()),
            String::new(),
        ),
    };
    let item_word = if fit.labelled_items == 1 {
        "item"
    } else {
        "items"
    };
    let counts = match fit.labelled_groups {
        Some(g) => {
            let grp_word = if g == 1 { "group" } else { "groups" };
            format!(
                "{} {item_word}, {} {grp_word}",
                fmt_count(fit.labelled_items as u64),
                fmt_count(g as u64)
            )
        }
        None => format!("{} {item_word}", fmt_count(fit.labelled_items as u64)),
    };
    let kicker_right = format!("defer fit · {} ({counts})", ctx.val_data);

    let conf_str = format_conf_pct(ctx.confidence);
    let target_str = nbsp_pct(ctx.target_accuracy);
    let unit = if fit.labelled_groups.is_some() {
        "group"
    } else {
        "item"
    };
    let eff_n = fit.labelled_groups.unwrap_or(fit.labelled_items);

    let (verdict_tone, verdict_word, headline, lead_note, hint_line) = if let Some(policy) =
        &fit.policy
    {
        let full = is_exact_full_coverage(fit, policy);
        let (word, headline, lead) = if full {
            (
                "Certified at full coverage.".to_string(),
                format!(
                    "The model can answer every {scope_word}item alone and hold above the {target_str} accuracy promise."
                ),
                format!(
                    "Fitted at {conf_str} confidence across {} candidate thresholds.",
                    fmt_count(fit.points.len() as u64),
                ),
            )
        } else if policy.abstain_rate > 0.0 {
            (
                "Certified.".to_string(),
                format!(
                    "The model answers {} {scope_word}items alone (abstain rate {}) to hold above the {target_str} accuracy promise.",
                    fmt_ratio_of_100(policy.coverage),
                    nbsp_nonzero_pct(policy.abstain_rate),
                ),
                format!(
                    "Fitted at {conf_str} confidence across {} candidate thresholds (abstained items go to System 2 before the risk limit).",
                    fmt_count(fit.points.len() as u64)
                ),
            )
        } else if policy.coverage >= 0.995 {
            (
                "Certified.".to_string(),
                format!(
                    "The model answers {} of {scope_word}items alone (deferring {}) to hold above the {target_str} accuracy promise.",
                    nbsp_pct(policy.coverage),
                    nbsp_nonzero_pct(policy.deferral_rate)
                ),
                format!(
                    "Fitted at {conf_str} confidence across {} candidate thresholds.",
                    fmt_count(fit.points.len() as u64),
                ),
            )
        } else {
            (
                "Certified.".to_string(),
                format!(
                    "The model answers {} {scope_word}items alone to hold above the {target_str} accuracy promise.",
                    fmt_ratio_of_100(policy.coverage),
                ),
                format!(
                    "Fitted at {conf_str} confidence across {} candidate thresholds.",
                    fmt_count(fit.points.len() as u64),
                ),
            )
        };
        let hint = (eff_n < 120).then(|| {
            format!(
                "! Small calibration split ({} {unit}s). Allocate at least 120 labelled {unit}s to certify stricter targets with tighter bounds.",
                fmt_count(eff_n as u64)
            )
        });
        (Tone::Good, word, headline, lead, hint)
    } else {
        let has_kept = fit.points.iter().any(|p| p.kept > 0);
        let headline = if has_kept {
            format!("Nothing reaches the {target_str} accuracy promise at {conf_str} confidence.")
        } else {
            format!(
                "No tested threshold kept any labelled item against the {target_str} accuracy promise at {conf_str} confidence."
            )
        };
        let abstain_suffix = if fit.abstain_rate > 0.0 {
            format!(" Abstain rate: {}.", nbsp_nonzero_pct(fit.abstain_rate))
        } else {
            String::new()
        };
        let lead = format!(
            "Tested {} candidate thresholds; certifying this target needs at least {} kept {unit}s with zero errors.{abstain_suffix}",
            fmt_count(fit.points.len() as u64),
            fmt_count(fit.min_items_needed as u64),
        );
        let hint = Some(
            "! Add labelled calibration data, or lower --target-accuracy or --confidence."
                .to_string(),
        );
        (
            Tone::Bad,
            "No threshold certified.".to_string(),
            headline,
            lead,
            hint,
        )
    };

    let mut page = Page::new(title, &kicker_left, kicker_right, headline)
        .verdict(verdict_tone, verdict_word)
        .lead_note(lead_note);
    if let Some(hint) = hint_line {
        page = page.hint(hint);
    }

    // Section 1: Operating curve (selective accuracy vs coverage)
    let curve_html = build_defer_curve_section(fit, ctx, &conf_str);
    page = page.section(
        "curve",
        "Accuracy of kept items against share answered alone",
        curve_html,
    );

    // Section 2: Key operating points (chosen in blue, alternatives strictly in grey --base)
    let points_html = build_key_points_section(fit, ctx, &conf_str);
    page = page.section("points", "Key operating points", points_html);

    // Section 3: Deferred items (privacy-safe default; opt-in via --html-examples, capped at 500)
    let (deferred_html, folded_deferred) = build_deferred_examples_section(fit, ctx);
    page = page.section("deferred", "Deferred items", deferred_html);

    // Folded <details>: remaining deferred examples (if > 4), all 20 thresholds, settings
    if let Some((summary, body)) = folded_deferred {
        page = page.details(summary, body);
    }
    let all_thresholds = build_all_thresholds_details(fit, &conf_str);
    if !all_thresholds.is_empty() {
        page = page.details("All threshold points", all_thresholds);
    }
    page = page.details(
        "Settings and fingerprints",
        build_defer_settings_details(fit, ctx, &conf_str, &target_str, unit),
    );

    if let Some(cmd) = &ctx.next_cmd {
        page = page.next_cmd(cmd);
    }

    page.render()
}

fn build_defer_curve_section(fit: &DeferFit, ctx: &DeferHtmlContext, conf_str: &str) -> String {
    let chosen_threshold = fit.policy.as_ref().map(|p| p.threshold);
    let non_empty: Vec<&DeferPoint> = fit
        .points
        .iter()
        .filter(|p| p.kept > 0 && p.kept_accuracy.is_some())
        .collect();
    if non_empty.is_empty() {
        return "<p class=\"note\">No tested threshold kept any labelled item (all items abstained or exceeded every risk limit).</p>\n"
            .to_string();
    }

    // Group identical (kept, kept_correct) points while preserving coverage order and keeping the
    // chosen operating point highlighted.
    let mut curve_points: Vec<CoveragePoint> = Vec::new();
    let mut i = 0;
    while i < non_empty.len() {
        let key = (non_empty[i].kept, non_empty[i].kept_correct);
        let start = i;
        while i < non_empty.len() && (non_empty[i].kept, non_empty[i].kept_correct) == key {
            i += 1;
        }
        let group = &non_empty[start..i];
        let chosen_pt = group
            .iter()
            .copied()
            .find(|p| chosen_threshold.is_some_and(|tau| (p.threshold - tau).abs() < 1e-12));
        let rep = chosen_pt.unwrap_or(group[group.len() - 1]);
        curve_points.push(CoveragePoint {
            coverage: rep.coverage,
            accuracy: rep.kept_accuracy.unwrap_or(0.0),
            lower_bound: Some(rep.accuracy_lower_bound),
            min_probability: Some((1.0 - rep.threshold).clamp(0.0, 1.0)),
            count: rep.kept,
            chosen: chosen_pt.is_some(),
        });
    }

    let min_val = curve_points
        .iter()
        .flat_map(|p| [p.accuracy, p.lower_bound.unwrap_or(1.0)])
        .chain([ctx.target_accuracy])
        .fold(1.0_f64, f64::min);
    let y_min = if min_val >= 0.50 { 0.50 } else { 0.0 };

    let min_acc = curve_points
        .iter()
        .map(|p| p.accuracy)
        .fold(1.0_f64, f64::min);
    let max_acc = curve_points
        .iter()
        .map(|p| p.accuracy)
        .fold(0.0_f64, f64::max);
    let min_lb = curve_points
        .iter()
        .filter_map(|p| p.lower_bound)
        .fold(1.0_f64, f64::min);
    let max_lb = curve_points
        .iter()
        .filter_map(|p| p.lower_bound)
        .fold(0.0_f64, f64::max);
    let scale_desc = if y_min >= 0.49 {
        "50 to 100 % accuracy scale"
    } else {
        "0 to 100 % accuracy scale"
    };
    let chosen_desc = match &fit.policy {
        Some(p) => format!(
            "chosen operating point is {} coverage at risk limit {}",
            fmt_pct(p.coverage),
            fmt_score(p.threshold)
        ),
        None => "no operating point reaches the accuracy promise".to_string(),
    };
    let aria = format!(
        "Kept accuracy versus share answered alone on a {scale_desc}: kept accuracy spans {} to {}; {conf_str} certified lower bound spans {} to {} against the {} promise line; {chosen_desc}.",
        fmt_pct(min_acc),
        fmt_pct(max_acc),
        fmt_pct(min_lb),
        fmt_pct(max_lb),
        fmt_pct(ctx.target_accuracy),
    );

    let legend = track_legend(&[
        TrackLegendItem::new(LegendKind::ValLine, "kept accuracy"),
        TrackLegendItem::new(
            LegendKind::BoundLine,
            format!("{conf_str} certified lower bound"),
        ),
        TrackLegendItem::new(LegendKind::RefLine, "accuracy promise"),
    ]);
    let svg = selective_accuracy_chart_titled(
        &curve_points,
        Some(ctx.target_accuracy),
        y_min,
        "Share answered alone",
        &aria,
    );
    let cap_lead = if y_min >= 0.49 {
        "Operating curve (50 to 100\u{00A0}% scale).".to_string()
    } else {
        "Operating curve.".to_string()
    };
    let cap_rest = match &fit.policy {
        Some(_) => format!(
            "The circled blue point selects the highest coverage whose {conf_str} lower bound stays above the dashed promise line.",
        ),
        None => format!(
            "The {conf_str} lower bound stays below the dashed promise line across all tested thresholds.",
        ),
    };
    let left_fig = figure(&svg, &cap_lead, &cap_rest);

    // Side-by-side companion chart (460x216 with matching top=14, bottom=170):
    // share answered alone across the tested risk limits, with chosen limit marked when certified.
    let cov_pts: Vec<(f64, f64)> = fit
        .points
        .iter()
        .filter(|p| p.threshold.is_finite() && p.coverage.is_finite())
        .map(|p| (p.threshold, p.coverage))
        .collect();
    let cov_svg = line_chart(&LineChart {
        x_title: "Risk limit".to_string(),
        y_title: String::new(),
        x_unit: ChartUnit::Number,
        y_unit: ChartUnit::Percent,
        x_bounds: Some((0.0, 1.0)),
        y_bounds: Some((0.0, 1.0)),
        series: vec![LineSeries {
            name: String::new(),
            points: cov_pts,
            highlight: true,
            dashed: false,
            show_dots: true,
        }],
        v_marker: chosen_threshold.map(|tau| (tau, String::new())),
        width: 460.0,
        height: 216.0,
        top_pad: Some(14.0),
        aria_label: format!(
            "Share of items answered alone across {} tested risk limits from 0.0 to 1.0.",
            fit.points.len()
        ),
        ..LineChart::default()
    });
    if let Some(right_svg) = cov_svg {
        let right_rest = if fit.policy.is_some() {
            "Tightening the risk limit defers uncertain items to System 2; the vertical dashed line marks the chosen limit."
        } else {
            "Tightening the risk limit defers uncertain items to System 2 across the tested risk limits."
        };
        let right_fig = figure(
            &right_svg,
            "Share answered alone by risk limit.",
            right_rest,
        );
        format!("{legend}<div class=\"charts-2\">\n{left_fig}{right_fig}</div>\n")
    } else {
        format!("{legend}<div class=\"curve-fig\">\n{left_fig}</div>\n")
    }
}

fn select_key_operating_points<'a>(fit: &'a DeferFit) -> Vec<(&'static str, &'a DeferPoint, bool)> {
    fn try_push<'a>(
        selected: &mut Vec<(&'static str, &'a DeferPoint, bool)>,
        seen_counts: &mut Vec<(usize, usize)>,
        label: &'static str,
        pt: &'a DeferPoint,
        is_chosen: bool,
    ) {
        let counts = (pt.kept, pt.kept_correct);
        if !is_chosen && seen_counts.contains(&counts) {
            return;
        }
        seen_counts.push(counts);
        selected.push((label, pt, is_chosen));
    }

    let non_empty: Vec<&'a DeferPoint> = fit.points.iter().filter(|p| p.kept > 0).collect();
    if non_empty.is_empty() {
        return Vec::new();
    }
    let mut selected: Vec<(&'static str, &'a DeferPoint, bool)> = Vec::new();
    let mut seen_counts: Vec<(usize, usize)> = Vec::new();

    if let Some(policy) = &fit.policy
        && let Some(chosen_pt) = non_empty
            .iter()
            .copied()
            .find(|p| (p.threshold - policy.threshold).abs() < 1e-12)
    {
        try_push(
            &mut selected,
            &mut seen_counts,
            "Chosen policy",
            chosen_pt,
            true,
        );
    }

    // Loosest threshold with zero errors among kept items.
    if let Some(zero_err) = non_empty
        .iter()
        .rev()
        .copied()
        .find(|p| p.kept_correct == p.kept)
    {
        try_push(
            &mut selected,
            &mut seen_counts,
            "Widest zero-error point",
            zero_err,
            false,
        );
    }

    // Highest certified lower bound.
    if let Some(best_lb) = non_empty.iter().copied().max_by(|a, b| {
        a.accuracy_lower_bound
            .total_cmp(&b.accuracy_lower_bound)
            .then_with(|| a.coverage.total_cmp(&b.coverage))
    }) {
        try_push(
            &mut selected,
            &mut seen_counts,
            "Highest lower bound",
            best_lb,
            false,
        );
    }

    // Strictest non-empty tested threshold.
    if let Some(&strictest) = non_empty.first() {
        try_push(
            &mut selected,
            &mut seen_counts,
            "Strictest tested",
            strictest,
            false,
        );
    }

    // Loosest non-empty tested threshold if still room.
    if selected.len() < 3
        && let Some(&loosest) = non_empty.last()
    {
        try_push(
            &mut selected,
            &mut seen_counts,
            "Loosest tested",
            loosest,
            false,
        );
    }

    selected.truncate(4);
    selected
}

fn build_key_points_section(fit: &DeferFit, ctx: &DeferHtmlContext, conf_str: &str) -> String {
    let key_points = select_key_operating_points(fit);
    let mut out = String::new();
    if key_points.is_empty() {
        out.push_str(
            "<p class=\"note\">No tested threshold kept any labelled calibration item.</p>\n",
        );
    } else {
        let bound_head = format!("{conf_str} bound");
        out.push_str(
            "<div class=\"track-axis-mobile\" aria-hidden=\"true\">\
             <span>0\u{00A0}%</span><span>25</span><span>50</span><span>75</span><span>100\u{00A0}%</span></div>\n",
        );
        let _ = writeln!(
            out,
            "<div class=\"scroll\" tabindex=\"0\" role=\"region\" aria-label=\"Operating points table\">\n\
             <table class=\"stack-table\">\n<thead>\n<tr>\
             <th scope=\"col\">Operating point</th>\
             <th scope=\"col\" class=\"track-col track-col-compact\">\
             <div class=\"scale-head\" aria-hidden=\"true\"><span>0\u{00A0}%</span><span class=\"mid-tick\">25</span><span>50</span><span class=\"mid-tick\">75</span><span>100\u{00A0}%</span></div>\
             </th>\
             <th scope=\"col\" class=\"num\">Risk limit</th>\
             <th scope=\"col\" class=\"num\">Kept</th>\
             <th scope=\"col\" class=\"num\">Accuracy</th>\
             <th scope=\"col\" class=\"num\">{}</th>\
             <th scope=\"col\" class=\"num\">S2 / 1k</th>\
             <th scope=\"col\">Status</th>\
             </tr>\n</thead>\n<tbody>",
            escape(&bound_head)
        );
        for (label, pt, is_chosen) in key_points {
            let tr_cls = if is_chosen {
                " class=\"chosen-row\""
            } else {
                ""
            };
            let aria = format!(
                "{label}: {} kept ({} of {}), {} accuracy, {} lower bound.",
                fmt_pct(pt.coverage),
                fmt_count(pt.kept as u64),
                fmt_count(fit.labelled_items as u64),
                fmt_pct_opt(pt.kept_accuracy),
                fmt_pct(pt.accuracy_lower_bound)
            );
            let svg = track_svg(
                TrackBaseStyle::None,
                Some(pt.coverage),
                Some([0.0, pt.coverage]),
                None,
                is_chosen,
                &aria,
            );
            let kept_str = format!(
                "{} ({}/{})",
                fmt_pct(pt.coverage),
                fmt_count(pt.kept as u64),
                fmt_count(fit.labelled_items as u64)
            );
            let (status_cls, status_txt) = if pt.certified {
                ("status-col good", "✓ Certified")
            } else {
                ("status-col bad", "✗ Below target")
            };
            let _ = writeln!(
                out,
                "<tr{tr_cls}>\
                 <th scope=\"row\">{}</th>\
                 <td class=\"track-col track-col-compact\">{svg}</td>\
                 <td class=\"num\" data-label=\"Risk limit\">{}</td>\
                 <td class=\"num\" data-label=\"Kept\">{}</td>\
                 <td class=\"num\" data-label=\"Accuracy\">{}</td>\
                 <td class=\"num\" data-label=\"{}\">{}</td>\
                 <td class=\"num\" data-label=\"S2 / 1k\">{}</td>\
                 <td class=\"{status_cls}\" data-label=\"Status\">{status_txt}</td>\
                 </tr>",
                escape(label),
                escape(&fmt_score(pt.threshold)),
                escape(&kept_str),
                escape(&fmt_pct_opt(pt.kept_accuracy)),
                escape(&bound_head),
                escape(&fmt_pct(pt.accuracy_lower_bound)),
                escape(&fmt_cost_usd(pt.deferral_cost_per_1000)),
            );
        }
        out.push_str("</tbody>\n</table>\n</div>\n");
    }

    let risk_def = metric_glossary("Risk limit").unwrap_or_default();
    let s2_def = metric_glossary("S2 / 1k")
        .unwrap_or_default()
        .trim_end_matches('.');
    let _ = writeln!(
        out,
        "<p class=\"note\">Risk limit: {} S2 / 1k: {} ({} per deferred call to System 2, the fallback model or human reviewer; System 1 is this fast local model).</p>",
        escape(risk_def),
        escape(s2_def),
        escape(&fmt_cost_usd(ctx.system2_cost))
    );
    out
}

fn build_deferred_examples_section(
    fit: &DeferFit,
    ctx: &DeferHtmlContext,
) -> (String, Option<(String, String)>) {
    if !ctx.include_examples {
        if fit
            .policy
            .as_ref()
            .is_some_and(|p| is_exact_full_coverage(fit, p))
        {
            return (
                "<p><span class=\"good\">✓ No items deferred at the chosen threshold.</span> \
                 Row text is omitted by default; pass <code>--html-examples</code> when deferring items to inspect them here.</p>\n"
                    .to_string(),
                None,
            );
        }
        return (
            examples_omitted_note("deferred items", ctx.rerun_cmd.as_deref()),
            None,
        );
    }

    if ctx.deferred_examples.is_empty() {
        return (
            format!(
                "<p><span class=\"good\">✓ No items deferred at the chosen threshold.</span> \
                 All {} labelled items are kept by System 1.</p>\n",
                fmt_count(fit.labelled_items as u64)
            ),
            None,
        );
    }

    let mut sorted = ctx.deferred_examples.clone();
    sort_deferred_examples(&mut sorted);
    let total = sorted.len();
    sorted.truncate(MAX_DEFERRED_EXAMPLES);
    let shown_total = sorted.len();
    let omitted = total.saturating_sub(shown_total);

    let rows: Vec<ExampleRow> = sorted
        .into_iter()
        .map(|ex| {
            let badge = ex
                .abstained
                .then(|| ("abstained".to_string(), Some(Tone::Warn)));
            let mut meta = Vec::new();
            if ex.abstained {
                meta.push((
                    "decision: ".to_string(),
                    Some("abstained (System 2)".to_string()),
                ));
            } else {
                meta.push(("risk: ".to_string(), Some(fmt_score(ex.risk))));
            }
            meta.push((
                "System 1: ".to_string(),
                Some(if ex.correct { "right" } else { "wrong" }.to_string()),
            ));
            if !ex.reason.is_empty() {
                meta.push(("least certain: ".to_string(), Some(ex.reason)));
            }
            ExampleRow {
                id: None,
                question: format!("item {}", ex.item_id),
                badge,
                data_kind: None,
                text: {
                    let mut iter = ex.text.chars();
                    let head: String = iter.by_ref().take(MAX_EXAMPLE_CHARS).collect();
                    if iter.next().is_some() {
                        let trimmed = head.trim_end().trim_end_matches(['.', '…']);
                        format!("{trimmed}…")
                    } else {
                        head
                    }
                },
                meta_segments: meta,
            }
        })
        .collect();

    let visible_n = rows.len().min(VISIBLE_DEFERRED_EXAMPLES);
    let folded_n = rows.len().saturating_sub(visible_n);
    let mut visible_html =
        examples_included_note(&ctx.val_data, shown_total, total, "deferred items");
    visible_html.push_str(&example_list(&rows[..visible_n]));

    let folded = if folded_n > 0 {
        let summary = if omitted > 0 {
            format!(
                "Remaining {} deferred items ({} omitted)",
                fmt_count(folded_n as u64),
                fmt_count(omitted as u64)
            )
        } else {
            let def_word = if folded_n == 1 {
                "deferred item"
            } else {
                "deferred items"
            };
            format!("Remaining {} {def_word}", fmt_count(folded_n as u64))
        };
        let mut body = example_list(&rows[visible_n..]);
        if omitted > 0 {
            let _ = writeln!(
                body,
                "<p class=\"note\">Showing {} highest-risk deferred items out of {} ({} omitted).</p>",
                fmt_count(shown_total as u64),
                fmt_count(total as u64),
                fmt_count(omitted as u64)
            );
        }
        Some((summary, body))
    } else {
        None
    };

    (visible_html, folded)
}

fn build_all_thresholds_details(fit: &DeferFit, conf_str: &str) -> String {
    if fit.points.is_empty() {
        return String::new();
    }
    let has_groups = fit.labelled_groups.is_some();
    let chosen = fit.policy.as_ref().map(|p| p.threshold);
    let mut cols = vec![
        TableCol::num("Risk limit"),
        TableCol::num("Kept"),
        TableCol::num("Right"),
    ];
    if has_groups {
        cols.push(TableCol::num("Groups"));
    }
    cols.extend([
        TableCol::num("Coverage"),
        TableCol::num("Accuracy"),
        TableCol::num(format!("{conf_str} bound")),
        TableCol::num("S2 / 1k"),
        TableCol::text("Status"),
    ]);

    let rows: Vec<TableRow> = fit
        .points
        .iter()
        .map(|p| {
            let mut cells = vec![
                fmt_score(p.threshold),
                fmt_count(p.kept as u64),
                fmt_count(p.kept_correct as u64),
            ];
            if has_groups {
                cells.push(
                    p.kept_groups
                        .map_or_else(|| html::DASH.to_string(), |g| fmt_count(g as u64)),
                );
            }
            let status_cell = if p.certified {
                "✓ Certified"
            } else {
                html::DASH
            };
            cells.extend([
                fmt_pct(p.coverage),
                fmt_pct_opt(p.kept_accuracy),
                fmt_pct(p.accuracy_lower_bound),
                fmt_cost_usd(p.deferral_cost_per_1000),
                status_cell.to_string(),
            ]);
            let mut row = TableRow::new(cells);
            if chosen.is_some_and(|tau| (p.threshold - tau).abs() < 1e-12) {
                row = row.summary();
            }
            row
        })
        .collect();
    data_table("All deferral threshold points", &cols, &rows, false)
}

fn build_defer_settings_details(
    fit: &DeferFit,
    ctx: &DeferHtmlContext,
    conf_str: &str,
    target_str: &str,
    unit: &str,
) -> String {
    let mut rows = vec![("Checkpoint".to_string(), ctx.checkpoint.clone(), true)];
    if !ctx.questions.is_empty() {
        let label = if ctx.questions.len() == 1 {
            "Question"
        } else {
            "Questions"
        };
        rows.push((label.to_string(), ctx.questions.join(", "), true));
    }
    let cal_desc = match (fit.labelled_groups, &ctx.val_data_sha256) {
        (Some(g), Some(sha)) => format!(
            "{} ({} items, {} groups, SHA-256 {sha})",
            ctx.val_data,
            fmt_count(fit.labelled_items as u64),
            fmt_count(g as u64)
        ),
        (Some(g), None) => format!(
            "{} ({} items, {} groups)",
            ctx.val_data,
            fmt_count(fit.labelled_items as u64),
            fmt_count(g as u64)
        ),
        (None, Some(sha)) => format!(
            "{} ({} items, SHA-256 {sha})",
            ctx.val_data,
            fmt_count(fit.labelled_items as u64)
        ),
        (None, None) => format!(
            "{} ({} items)",
            ctx.val_data,
            fmt_count(fit.labelled_items as u64)
        ),
    };
    rows.push(("Calibration data".to_string(), cal_desc, false));
    rows.push((
        "Certification floor".to_string(),
        format!(
            "{} {unit}s minimum for {target_str} target at {conf_str} confidence (Bonferroni alpha {} across {} thresholds)",
            fmt_count(fit.min_items_needed as u64),
            format_alpha(fit.alpha),
            fit.points.len()
        ),
        false,
    ));
    rows.push((
        "System 2 rate".to_string(),
        format!("{} per deferred call", fmt_cost_usd(ctx.system2_cost)),
        false,
    ));
    if fit.abstain_rate > 0.0 {
        rows.push(("Abstain rate".to_string(), fmt_pct(fit.abstain_rate), false));
    }
    kv_table(&rows)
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
