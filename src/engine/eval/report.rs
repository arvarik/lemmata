//! What the predictions measure: over all answers, for each question, and for each slice.

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

use anyhow::Result;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::judge::{Judged, QuestionJudge};
use super::predictions::{InvalidLabel, JudgedAnswer, Prediction, Predictions};
use crate::engine::dataset::DeterministicRng;
use crate::engine::metrics::calculate_ece;
use crate::engine::slicing::SliceBy;
use crate::engine::stats::{ConfusedPair, escalate_rate, interpolated_percentile};
use crate::model::QuestionType;

/// Confidence bins of ECE, ACE, and MCE.
const BINS: usize = 10;

/// Invalid gold labels, and confused pairs, that a report lists.
const MAX_LISTED: usize = 10;

/// A 95% interval, from its low end to its high end.
pub type Interval = [f64; 2];

/// What a report measures beside the metrics themselves.
#[derive(Debug, Clone)]
pub struct EvalOptions {
    /// Resamples behind each bootstrap interval. 0 leaves these intervals out.
    pub bootstrap_samples: usize,
    pub seed: u64,
    /// Also measure each slice of the items.
    pub slice_by: Option<SliceBy>,
}

impl Default for EvalOptions {
    fn default() -> Self {
        Self {
            bootstrap_samples: 1000,
            seed: 42,
            slice_by: None,
        }
    }
}

/// Everything that one evaluation measured. In JSON the overall metrics are at the top level,
/// under the names that `lemmata test --json` gives them.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalReport {
    pub model: String,
    pub model_fingerprint: String,
    pub schema_sha256: String,
    pub data_sha256: Option<String>,
    pub items_sha256: String,
    /// Items in the data, with or without gold labels.
    pub items: usize,
    /// Questions that the model did not answer, over all items. The metrics leave them out.
    pub unanswered: usize,
    /// Answers without a gold label. The metrics leave them out.
    pub unlabelled: usize,
    /// Answers whose gold label the schema does not have. The metrics leave them out too, so
    /// correct these labels and evaluate again.
    pub invalid_label_count: usize,
    /// The first 10 of them.
    pub invalid_labels: Vec<InvalidLabel>,
    /// All judged answers together. Means over questions of different types mix their scales.
    #[serde(flatten)]
    pub overall: Metrics,
    /// Share of the answers, with or without gold labels, that ask for escalation, 0 to 1.
    pub act_escalate_rate: Option<f64>,
    /// Mean of the items' latencies. On a GPU, an item takes its share of its batch.
    pub avg_latency_ms: Option<f64>,
    pub latency: Option<Latency>,
    pub reliability: Vec<ReliabilityBin>,
    pub risk_coverage: Vec<CoverageLevel>,
    pub questions: BTreeMap<String, QuestionReport>,
    pub slice_by: Option<SliceBy>,
    /// The slices with a judged answer.
    pub slices: Vec<SliceReport>,
    /// How many slices have no judged answer, so that `slices` leaves them out. Only with
    /// `slice_by`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slices_left_out: Option<usize>,
    /// Items in those slices.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slice_items_left_out: Option<usize>,
    pub bootstrap_samples: usize,
    pub bootstrap_seed: u64,
    /// Groups of items that the bootstrap resamples. Items without a `leakage_group_id` are a
    /// group each.
    pub clusters: usize,
}

/// The metrics of a group of answers. All are about the judged answers: those with a gold label
/// that the schema has. A metric that does not apply is `None` (`null`), never 0.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Metrics {
    /// Judged answers.
    pub sample_count: usize,
    /// Share of the answers that equal their gold label, or their whole gold set, 0 to 1.
    pub accuracy: Option<f64>,
    /// Wilson interval of `accuracy`. It takes the answers as independent, which answers about
    /// one item or one cluster are not.
    pub accuracy_wilson95: Option<Interval>,
    /// Bootstrap interval of `accuracy`, as all `_ci95` fields: percentiles over resamples of
    /// whole clusters. `None` with fewer than 2 clusters.
    pub accuracy_ci95: Option<Interval>,
    /// F1 averaged over the labels that occur as gold labels, 0 to 1. Over several questions,
    /// this is the mean of the questions' averages, as in `weighted_f1`, `roc_auc`, and `pr_auc`.
    pub macro_f1: Option<f64>,
    pub macro_f1_ci95: Option<Interval>,
    /// As `macro_f1`, with each label weighted by its number of gold labels.
    pub weighted_f1: Option<f64>,
    pub weighted_f1_ci95: Option<Interval>,
    /// Multi-label answers only: F1 over every label decision of every answer, 0 to 1.
    pub micro_f1: Option<f64>,
    /// Multi-label answers only: their `accuracy`.
    pub exact_match: Option<f64>,
    /// Mean partial credit, 0 to 1: see [`Judged::soft_accuracy`](super::Judged::soft_accuracy).
    pub soft_accuracy: Option<f64>,
    /// `score` answers only: mean distance to the gold level, in levels.
    pub score_mae: Option<f64>,
    /// Mean negative log-likelihood in nats, 0 to 9.9: see [`Judged::nll`](super::Judged::nll).
    pub nll: Option<f64>,
    pub nll_ci95: Option<Interval>,
    /// Mean squared error of the probabilities. 0 to 2 for `choice` and `score`, 0 to 1 for
    /// `noul` and multi-label answers: see [`Judged::brier`](super::Judged::brier).
    pub brier_score: Option<f64>,
    /// Expected calibration error, 0 to 1: the gap between confidence and accuracy, averaged over
    /// 10 confidence bins of equal width. As `ace` and `mce`, it covers the answers that
    /// [`Judged::has_calibration`](super::Judged::has_calibration) names: one-label `choice` and
    /// `noul`.
    pub ece: Option<f64>,
    /// `ece` over 10 bins with an equal number of answers.
    pub ace: Option<f64>,
    /// The largest gap of a bin of `ece`.
    pub mce: Option<f64>,
    /// Mean of the answers' `confidence` field, 0 to 1. That field also counts how many options
    /// there are and how the probability spreads over them, so do not compare it with `accuracy`:
    /// the reliability bins have the mean probability.
    pub avg_confidence: Option<f64>,
    /// Area under the risk-coverage curve, 0 to 1: the error rate of the answers with the highest
    /// [`Judged::top_probability`](super::Judged::top_probability), averaged over every number of
    /// them. Lower is better. An answer in which the model abstained is not on the curve, because
    /// `defer` never keeps it.
    pub aurc: Option<f64>,
    /// `aurc` minus that of a perfect ranking, which puts every wrong answer last. At least 0.
    pub excess_aurc: Option<f64>,
    /// `noul` questions only: the probability that a true item scores above a false one.
    /// `None` unless both occur, as `pr_auc`.
    pub roc_auc: Option<f64>,
    /// `noul` questions only: average precision of `true`, 0 to 1.
    pub pr_auc: Option<f64>,
    /// Share of the answers in which the model abstained, 0 to 1. As the next two, it is only there
    /// when an answer says whether the model abstained.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abstain_rate: Option<f64>,
    /// `accuracy` of the other answers, which the model decided.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decided_accuracy: Option<f64>,
    /// Share of all answers that the model decided and got wrong, 0 to 1:
    /// `(1 - abstain_rate) * (1 - decided_accuracy)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overall_selective_risk: Option<f64>,
    /// Share of the answers with [`DecisionAnswer::unbound`](crate::model::DecisionAnswer::unbound)
    /// set. `None` for a model that does not report it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unbound_rate: Option<f64>,
}

/// One question's metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuestionReport {
    #[serde(rename = "type")]
    pub qtype: QuestionType,
    pub unanswered: usize,
    pub unlabelled: usize,
    pub invalid_label_count: usize,
    #[serde(flatten)]
    pub metrics: Metrics,
    /// Every label of the schema, in schema order.
    pub labels: Vec<LabelReport>,
    /// Answers by gold label (row) and predicted label (column), in the order of `labels`.
    /// `None` for multi-label answers.
    pub confusion: Option<Vec<Vec<usize>>>,
    /// The 10 most frequent mistakes in `confusion`.
    pub confused_pairs: Vec<ConfusedPair>,
    pub reliability: Vec<ReliabilityBin>,
    pub risk_coverage: Vec<CoverageLevel>,
    /// `noul` questions only.
    pub thresholds: Option<Thresholds>,
}

/// How often a label is right. The ratios are 0 to 1, and `None` when they divide by 0.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LabelReport {
    pub label: String,
    /// Answers with this gold label.
    pub support: usize,
    /// Answers that predict this label.
    pub predicted: usize,
    /// Answers that do both.
    #[serde(default)]
    pub correct: usize,
    /// `correct / predicted`.
    pub precision: Option<f64>,
    /// `correct / support`.
    pub recall: Option<f64>,
    /// `2 * correct / (support + predicted)`.
    pub f1: Option<f64>,
}

/// One slice's metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SliceReport {
    pub slice: String,
    #[serde(flatten)]
    pub metrics: Metrics,
}

/// The answers with a confidence from `low` to `high`, `high` itself only in the last bin.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReliabilityBin {
    pub low: f64,
    pub high: f64,
    pub count: usize,
    pub mean_confidence: Option<f64>,
    pub accuracy: Option<f64>,
    /// `mean_confidence - accuracy`: above 0, the model is too confident.
    pub gap: Option<f64>,
}

/// What stays when only the answers with the highest top probabilities are kept.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoverageLevel {
    /// Share of the decided answers to keep: 0.1, 0.2, and so on to 1.
    pub coverage: f64,
    /// Answers kept: `coverage` of them, rounded up.
    #[serde(default)]
    pub count: usize,
    /// The lowest [`Judged::top_probability`](super::Judged::top_probability) among them.
    #[serde(default)]
    pub min_probability: f64,
    /// Their accuracy. Answers that tie with the last one kept count with their mean accuracy.
    pub accuracy: f64,
}

/// A `noul` question answers `true` from a probability of 0.5. This is what that gives, and what
/// the best thresholds on these answers would give.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Thresholds {
    /// What a wrong `true` costs: the classifier's cost weight of `false`, else 1.
    pub false_positive_cost: f64,
    /// What a missed `true` costs: the classifier's cost weight of `true`, else 1.
    pub false_negative_cost: f64,
    pub at_half: OperatingPoint,
    /// The threshold with the highest F1, and the highest of those on a tie. `None` without a
    /// gold `true`.
    pub best_f1: Option<OperatingPoint>,
    /// The threshold with the lowest cost, and the highest of those on a tie. Above every
    /// observed probability when it costs least never to answer `true`.
    pub lowest_cost: OperatingPoint,
}

/// Quality of `true` when it takes a probability of at least `threshold`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OperatingPoint {
    pub threshold: f64,
    pub precision: Option<f64>,
    pub recall: Option<f64>,
    pub f1: Option<f64>,
    /// Mean cost of an answer, from the two costs in [`Thresholds`].
    pub cost: f64,
}

/// Percentiles of the items' latencies.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Latency {
    pub min_ms: f64,
    pub p50_ms: f64,
    pub p90_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
}

impl Predictions {
    /// Measure the predictions. It needs no model, and the same predictions and options always
    /// give the same report.
    pub fn report(&self, options: &EvalOptions) -> Result<EvalReport> {
        let judges = self.judges();
        let (judged, mut invalid) = self.judged()?;
        let groups = Groups::new(self, &judges, options);

        let mut by_question: BTreeMap<&str, Vec<&JudgedAnswer>> =
            judges.keys().map(|qid| (*qid, Vec::new())).collect();
        let mut by_slice: BTreeMap<&str, Vec<&JudgedAnswer>> = BTreeMap::new();
        for answer in &judged {
            by_question
                .entry(answer.question_id)
                .or_default()
                .push(answer);
            if let Some(by) = &options.slice_by {
                let slice = self.rows[answer.row].slice(by);
                by_slice.entry(slice).or_default().push(answer);
            }
        }

        let questions = by_question
            .par_iter()
            .map(|(&qid, answers)| {
                let has_answer = |row: &&Prediction| row.answers.contains_key(qid);
                let answered = self.rows.iter().filter(has_answer).count();
                let count = invalid.iter().filter(|i| i.question_id == qid).count();
                let (metrics, labels) = groups.measure(answers);
                let labels = &labels[groups.labels[qid].clone()];
                let mut question = question_report(&judges[qid], answers, metrics, labels);
                question.invalid_label_count = count;
                question.unanswered = self.rows.len() - answered;
                question.unlabelled = answered - answers.len() - count;
                (qid.to_string(), question)
            })
            .collect::<BTreeMap<_, _>>();
        // The items of each slice that no answer above is in.
        let mut left_out: BTreeMap<&str, usize> = BTreeMap::new();
        if let Some(by) = &options.slice_by {
            for slice in self.rows.iter().map(|row| row.slice(by)) {
                if !by_slice.contains_key(slice) {
                    *left_out.entry(slice).or_default() += 1;
                }
            }
        }
        let slices = by_slice
            .par_iter()
            .map(|(slice, answers)| SliceReport {
                slice: slice.to_string(),
                metrics: groups.measure(answers).0,
            })
            .collect();

        let all: Vec<&JudgedAnswer> = judged.iter().collect();
        let decides = self.rows.iter().map(Prediction::deciding_answers);
        let decides: Vec<_> = decides.flat_map(BTreeMap::into_values).collect();
        let mut latencies: Vec<f64> = self.rows.iter().map(|row| row.latency_ms).collect();
        latencies.sort_by(f64::total_cmp);
        let invalid_label_count = invalid.len();
        invalid.truncate(MAX_LISTED);

        let header = &self.header;
        Ok(EvalReport {
            model: header.model.clone(),
            model_fingerprint: header.model_fingerprint.clone(),
            schema_sha256: header.schema_sha256.clone(),
            data_sha256: header.data_sha256.clone(),
            items_sha256: header.items_sha256.clone(),
            items: self.rows.len(),
            unanswered: questions.values().map(|q| q.unanswered).sum(),
            unlabelled: questions.values().map(|q| q.unlabelled).sum(),
            invalid_label_count,
            invalid_labels: invalid,
            overall: groups.measure(&all).0,
            act_escalate_rate: escalate_rate(&decides, header.escalate_threshold),
            avg_latency_ms: mean(latencies.iter().copied()),
            latency: (!latencies.is_empty()).then(|| Latency {
                min_ms: latencies[0],
                p50_ms: interpolated_percentile(&latencies, 0.50),
                p90_ms: interpolated_percentile(&latencies, 0.90),
                p95_ms: interpolated_percentile(&latencies, 0.95),
                p99_ms: interpolated_percentile(&latencies, 0.99),
                max_ms: latencies[latencies.len() - 1],
            }),
            reliability: reliability(&all),
            risk_coverage: risk_coverage(&ranked(&decided(&all), |j| j.top_probability)),
            questions,
            slice_by: options.slice_by.clone(),
            slices,
            slices_left_out: options.slice_by.as_ref().map(|_| left_out.len()),
            slice_items_left_out: options.slice_by.as_ref().map(|_| left_out.values().sum()),
            bootstrap_samples: options.bootstrap_samples,
            bootstrap_seed: options.seed,
            clusters: groups.cluster_count,
        })
    }
}

/// What it takes to measure any group of the judged answers.
struct Groups<'a> {
    /// Each question's labels in [`Counts::labels`].
    labels: BTreeMap<&'a str, Range<usize>>,
    /// Cluster of each row.
    clusters: Vec<usize>,
    cluster_count: usize,
    options: &'a EvalOptions,
}

impl<'a> Groups<'a> {
    fn new(
        predictions: &'a Predictions,
        judges: &BTreeMap<&'a str, QuestionJudge>,
        options: &'a EvalOptions,
    ) -> Self {
        let mut end = 0;
        let labels = judges
            .iter()
            .map(|(qid, judge)| {
                let start = end;
                end += judge.labels().len();
                (*qid, start..end)
            })
            .collect();
        let mut ids: HashMap<&str, usize> = HashMap::new();
        let clusters = predictions
            .rows
            .iter()
            .map(|row| {
                let next = ids.len();
                *ids.entry(&row.cluster).or_insert(next)
            })
            .collect();
        Self {
            labels,
            clusters,
            cluster_count: ids.len(),
            options,
        }
    }

    /// The metrics of `answers`, and the counts of every question's labels behind their F1.
    fn measure(&self, answers: &[&JudgedAnswer]) -> (Metrics, Vec<LabelCounts>) {
        let judged = || answers.iter().map(|a| &a.judged);
        let sets = || judged().filter(|j| j.multi_label);
        let calibrated: Vec<&JudgedAnswer> = answers
            .iter()
            .copied()
            .filter(|a| a.judged.has_calibration())
            .collect();

        let clusters = self.clusters_of(answers);
        let all = self.sum(&clusters, 0..clusters.each.len());
        let [accuracy, macro_f1, weighted_f1, nll] = all.metrics(&self.labels);
        let [accuracy_ci95, macro_f1_ci95, weighted_f1_ci95, nll_ci95] = self.intervals(&clusters);

        let hits: usize = sets()
            .map(|j| j.gold.iter().filter(|l| j.predicted.contains(l)).count())
            .sum();
        let labels: usize = sets().map(|j| j.gold.len() + j.predicted.len()).sum();

        let decided = decided(answers);
        let ranked_answers = ranked(&decided, |j| j.top_probability);
        let aurc = mean(risks(&ranked_answers));
        let right = decided.iter().filter(|a| a.judged.correct).count();
        let perfect = (1..=decided.len()).map(|k| k.saturating_sub(right) as f64 / k as f64);
        let says = answers.iter().any(|a| a.answer.abstained.is_some());
        let of_all = says.then_some(answers.len());

        let curves: Vec<Curve> = self
            .labels
            .keys()
            .filter_map(|qid| {
                let answers = answers.iter().copied();
                Curve::new(answers.filter(|a| a.question_id == *qid))
            })
            .collect();

        let metrics = Metrics {
            sample_count: answers.len(),
            accuracy,
            accuracy_wilson95: accuracy.map(|p| wilson(p, answers.len() as f64)),
            accuracy_ci95,
            macro_f1,
            macro_f1_ci95,
            weighted_f1,
            weighted_f1_ci95,
            micro_f1: ratio(2 * hits, labels),
            exact_match: mean(sets().map(|j| f64::from(j.correct))),
            soft_accuracy: mean(judged().map(|j| j.soft_accuracy)),
            score_mae: mean(judged().filter_map(|j| j.score_error)),
            nll,
            nll_ci95,
            brier_score: mean(judged().filter_map(|j| j.brier)),
            ece: expected_calibration_error(&calibrated),
            ace: equal_mass_error(&ranked(&calibrated, |j| j.confidence)),
            mce: reliability(&calibrated)
                .iter()
                .filter_map(|b| b.gap)
                .map(f64::abs)
                .reduce(f64::max),
            avg_confidence: mean(answers.iter().map(|a| a.answer.confidence)),
            excess_aurc: aurc
                .zip(mean(perfect))
                .map(|(area, best)| (area - best).max(0.0)),
            aurc,
            roc_auc: mean(curves.iter().filter_map(Curve::roc_auc)),
            pr_auc: mean(curves.iter().filter_map(Curve::pr_auc)),
            abstain_rate: of_all.and_then(|n| ratio(n - decided.len(), n)),
            decided_accuracy: of_all.and_then(|_| ratio(right, decided.len())),
            overall_selective_risk: of_all.and_then(|n| ratio(decided.len() - right, n)),
            unbound_rate: mean(
                answers
                    .iter()
                    .filter_map(|a| a.answer.unbound.map(f64::from)),
            ),
        };
        (metrics, all.labels)
    }

    fn clusters_of(&self, answers: &[&JudgedAnswer]) -> Clusters {
        let mut index: HashMap<usize, usize> = HashMap::new();
        let mut clusters: Vec<(ClusterCounts, f64)> = Vec::new();
        for answer in answers {
            let i = *index.entry(self.clusters[answer.row]).or_insert_with(|| {
                clusters.push(Default::default());
                clusters.len() - 1
            });
            let ((counts, nll), judged) = (&mut clusters[i], &answer.judged);
            counts.answers += 1;
            counts.correct += u32::from(judged.correct);
            if let Some(value) = judged.nll {
                counts.nll_answers += 1;
                *nll += value;
            }
            let first = self.labels[answer.question_id].start;
            for &label in &judged.gold {
                let hit = judged.predicted.contains(&label);
                counts.labels.push((first + label, [1, 0, u32::from(hit)]));
            }
            for &label in &judged.predicted {
                counts.labels.push((first + label, [0, 1, 0]));
            }
        }

        let mut kinds: Vec<ClusterCounts> = Vec::new();
        let mut index: HashMap<ClusterCounts, usize> = HashMap::new();
        let kind_of = |(counts, nll)| {
            let kind = index.entry(counts).or_insert_with_key(|counts| {
                kinds.push(counts.clone());
                kinds.len() - 1
            });
            (*kind, nll)
        };
        let each = clusters.into_iter().map(kind_of).collect();
        Clusters { each, kinds }
    }

    /// The sums over the clusters with the indices `drawn`.
    fn sum(&self, clusters: &Clusters, drawn: impl Iterator<Item = usize>) -> Counts {
        let labels = self.labels.values().map(|range| range.end).max();
        let mut counts = Counts {
            answers: 0,
            correct: 0,
            nll_answers: 0,
            nll: 0.0,
            labels: vec![[0; 3]; labels.unwrap_or(0)],
        };
        let mut times = vec![0u32; clusters.kinds.len()];
        for i in drawn {
            let (kind, nll) = clusters.each[i];
            times[kind] += 1;
            counts.nll += nll;
        }
        for (kind, times) in clusters.kinds.iter().zip(times) {
            counts.answers += times * kind.answers;
            counts.correct += times * kind.correct;
            counts.nll_answers += times * kind.nll_answers;
            for (label, one) in &kind.labels {
                for (sum, one) in counts.labels[*label].iter_mut().zip(one) {
                    *sum += times * one;
                }
            }
        }
        counts
    }

    /// Percentile intervals of [`Counts::metrics`] over resamples of the clusters. A resample adds
    /// up the clusters' counts and judges nothing again.
    fn intervals(&self, clusters: &Clusters) -> [Option<Interval>; 4] {
        let n = clusters.each.len();
        if n < 2 || self.options.bootstrap_samples == 0 {
            return [None; 4];
        }
        let mut rng = DeterministicRng::new(self.options.seed);
        let mut samples: [Vec<f64>; 4] = Default::default();
        for _ in 0..self.options.bootstrap_samples {
            let resample = self.sum(clusters, (0..n).map(|_| rng.gen_range(n)));
            for (values, value) in samples.iter_mut().zip(resample.metrics(&self.labels)) {
                values.extend(value);
            }
        }
        samples.map(|mut values| {
            values.sort_by(f64::total_cmp);
            let end = |q| interpolated_percentile(&values, q);
            (!values.is_empty()).then(|| [end(0.025), end(0.975)])
        })
    }
}

/// Gold, predicted, and correct answers of one label.
type LabelCounts = [u32; 3];

/// Clusters of answers. Most are like many others, for example one right answer of one label, and
/// a resample counts how often it draws each kind in place of adding up every cluster.
struct Clusters {
    /// The kind of each cluster, and the sum of its answers' NLL.
    each: Vec<(usize, f64)>,
    kinds: Vec<ClusterCounts>,
}

/// What a cluster of one kind adds to [`Counts`].
#[derive(Clone, Default, PartialEq, Eq, Hash)]
struct ClusterCounts {
    answers: u32,
    correct: u32,
    nll_answers: u32,
    labels: Vec<(usize, LabelCounts)>,
}

/// Sums over answers, from which accuracy, F1, and NLL follow.
struct Counts {
    answers: u32,
    correct: u32,
    nll_answers: u32,
    nll: f64,
    /// The labels of all questions, one question after the other.
    labels: Vec<LabelCounts>,
}

impl Counts {
    /// Accuracy, macro-F1, weighted F1, and NLL.
    fn metrics(&self, questions: &BTreeMap<&str, Range<usize>>) -> [Option<f64>; 4] {
        let (mut questions_with_f1, mut macro_sum, mut weighted_sum) = (0usize, 0.0, 0.0);
        for range in questions.values() {
            let (mut present, mut support_sum, mut f1_sum, mut f1_by_support) = (0, 0, 0.0, 0.0);
            for &[support, predicted, correct] in &self.labels[range.clone()] {
                if support > 0 {
                    let f1 = f64::from(2 * correct) / f64::from(support + predicted);
                    present += 1;
                    support_sum += support;
                    f1_sum += f1;
                    f1_by_support += f1 * f64::from(support);
                }
            }
            if present > 0 {
                questions_with_f1 += 1;
                macro_sum += f1_sum / f64::from(present);
                weighted_sum += f1_by_support / f64::from(support_sum);
            }
        }
        let over = |sum: f64, n: usize| (n > 0).then_some(sum / n as f64);
        [
            over(f64::from(self.correct), self.answers as usize),
            over(macro_sum, questions_with_f1),
            over(weighted_sum, questions_with_f1),
            over(self.nll, self.nll_answers as usize),
        ]
    }
}

fn question_report(
    judge: &QuestionJudge,
    answers: &[&JudgedAnswer],
    metrics: Metrics,
    counts: &[LabelCounts],
) -> QuestionReport {
    let names = judge.labels();
    let labels = names.iter().zip(counts).map(|(label, counts)| {
        let [support, predicted, correct] = counts.map(|n| n as usize);
        LabelReport {
            label: label.clone(),
            support,
            predicted,
            correct,
            precision: ratio(correct, predicted),
            recall: ratio(correct, support),
            f1: ratio(2 * correct, support + predicted),
        }
    });
    let confusion = answers.iter().all(|a| !a.judged.multi_label).then(|| {
        let mut matrix = vec![vec![0; names.len()]; names.len()];
        for answer in answers {
            matrix[answer.judged.gold[0]][answer.judged.predicted[0]] += 1;
        }
        matrix
    });
    let mut confused_pairs: Vec<ConfusedPair> = confusion
        .iter()
        .flat_map(|matrix| matrix.iter().enumerate())
        .flat_map(|(gold, row)| row.iter().enumerate().map(move |(p, n)| (gold, p, *n)))
        .filter(|(gold, predicted, n)| gold != predicted && *n > 0)
        .map(|(gold, predicted, count)| ConfusedPair {
            truth: names[gold].clone(),
            predicted: names[predicted].clone(),
            count,
        })
        .collect();
    confused_pairs.sort_by_key(|pair| std::cmp::Reverse(pair.count));
    confused_pairs.truncate(MAX_LISTED);

    QuestionReport {
        qtype: judge.qtype(),
        unanswered: 0,
        unlabelled: 0,
        invalid_label_count: 0,
        metrics,
        labels: labels.collect(),
        confusion,
        confused_pairs,
        reliability: reliability(answers),
        risk_coverage: risk_coverage(&ranked(&decided(answers), |j| j.top_probability)),
        thresholds: Curve::new(answers.iter().copied()).map(|c| c.thresholds(judge.noul_costs())),
    }
}

/// The answers in which the model did not abstain.
fn decided<'a>(answers: &[&'a JudgedAnswer<'a>]) -> Vec<&'a JudgedAnswer<'a>> {
    let answers = answers.iter().copied();
    let decided = answers.filter(|a| a.answer.abstained != Some(true));
    decided.collect()
}

fn mean(values: impl Iterator<Item = f64>) -> Option<f64> {
    let (n, sum) = values.fold((0usize, 0.0), |(n, sum), v| (n + 1, sum + v));
    (n > 0).then_some(sum / n as f64)
}

fn ratio(part: usize, whole: usize) -> Option<f64> {
    (whole > 0).then_some(part as f64 / whole as f64)
}

/// The 95% Wilson score interval of a share `p` of `n`.
pub(crate) fn wilson(p: f64, n: f64) -> Interval {
    const Z: f64 = 1.959_963_984_540_054;
    let z2 = Z * Z / n;
    let centre = (p + z2 / 2.0) / (1.0 + z2);
    let half = Z * (p * (1.0 - p) / n + z2 / (4.0 * n)).sqrt() / (1.0 + z2);
    [(centre - half).max(0.0), (centre + half).min(1.0)]
}

fn expected_calibration_error(answers: &[&JudgedAnswer]) -> Option<f64> {
    let confidence: Vec<f64> = answers.iter().map(|a| a.judged.confidence).collect();
    let correct: Vec<bool> = answers.iter().map(|a| a.judged.correct).collect();
    (!answers.is_empty()).then(|| calculate_ece(&confidence, &correct, BINS))
}

/// The bins of [`Metrics::ece`]. Empty when it covers no answer.
fn reliability(answers: &[&JudgedAnswer]) -> Vec<ReliabilityBin> {
    let edge = |b: usize| b as f64 / BINS as f64;
    let mut bins: Vec<Vec<&JudgedAnswer>> = vec![Vec::new(); BINS];
    for answer in answers.iter().filter(|a| a.judged.has_calibration()) {
        let bin = (1..BINS).filter(|b| answer.judged.confidence >= edge(*b));
        bins[bin.count()].push(answer);
    }
    if bins.iter().all(Vec::is_empty) {
        return Vec::new();
    }
    let bin = |(b, answers): (usize, Vec<&JudgedAnswer>)| {
        let mean_confidence = mean(answers.iter().map(|a| a.judged.confidence));
        let accuracy = mean(answers.iter().map(|a| f64::from(a.judged.correct)));
        ReliabilityBin {
            low: edge(b),
            high: edge(b + 1),
            count: answers.len(),
            mean_confidence,
            accuracy,
            gap: mean_confidence.zip(accuracy).map(|(c, a)| c - a),
        }
    };
    bins.into_iter().enumerate().map(bin).collect()
}

/// The probability that `by` takes and the correctness of the answers, highest first. Answers with
/// the same probability have no order among them, so each takes the share of them that is correct.
fn ranked(answers: &[&JudgedAnswer], by: fn(&Judged) -> f64) -> Vec<(f64, f64)> {
    let mut ranked: Vec<(f64, f64)> = answers
        .iter()
        .map(|a| (by(&a.judged), f64::from(a.judged.correct)))
        .collect();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    for tied in ranked.chunk_by_mut(|a, b| a.0 == b.0) {
        let share = tied.iter().map(|t| t.1).sum::<f64>() / tied.len() as f64;
        tied.iter_mut().for_each(|t| t.1 = share);
    }
    ranked
}

/// The error rate of the first `k` answers, for every `k` from 1.
fn risks(ranked: &[(f64, f64)]) -> impl Iterator<Item = f64> {
    ranked.iter().enumerate().scan(0.0, |wrong, (i, answer)| {
        *wrong += 1.0 - answer.1;
        Some(*wrong / (i + 1) as f64)
    })
}

fn risk_coverage(ranked: &[(f64, f64)]) -> Vec<CoverageLevel> {
    let risks: Vec<f64> = risks(ranked).collect();
    let level = |tenth: usize| {
        let count = (tenth * ranked.len()).div_ceil(10);
        CoverageLevel {
            coverage: tenth as f64 / 10.0,
            count,
            min_probability: ranked[count - 1].0,
            accuracy: 1.0 - risks[count - 1],
        }
    };
    match ranked.is_empty() {
        true => Vec::new(),
        false => (1..=10).map(level).collect(),
    }
}

fn equal_mass_error(ranked: &[(f64, f64)]) -> Option<f64> {
    let (n, bins) = (ranked.len(), BINS.min(ranked.len()));
    let mut rest = ranked.iter().rev();
    let gaps = (0..bins).map(|b| {
        let size = n / bins + usize::from(b < n % bins);
        let bin = rest.by_ref().take(size);
        bin.map(|(confidence, correct)| confidence - correct)
            .sum::<f64>()
            .abs()
    });
    let sum: f64 = gaps.sum();
    (n > 0).then_some(sum / n as f64)
}

/// Every threshold on the probability of `true` that one `noul` question's answers can tell apart.
pub(super) struct Curve {
    /// Threshold, and the wrong and the right `true` answers from it on, from the highest.
    points: Vec<(f64, usize, usize)>,
    pub negatives: usize,
    pub positives: usize,
}

impl Curve {
    /// `None` when `answers` are not to a `noul` question.
    pub fn new<'a>(answers: impl Iterator<Item = &'a JudgedAnswer<'a>>) -> Option<Self> {
        let mut scored: Vec<(f64, bool)> = answers
            .filter_map(|a| Some((a.answer.noul?, a.judged.gold == [1])))
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (mut wrong, mut right) = (0, 0);
        let points = scored
            .chunk_by(|a, b| a.0 == b.0)
            .map(|tied| {
                let positives = tied.iter().filter(|t| t.1).count();
                right += positives;
                wrong += tied.len() - positives;
                (tied[0].0, wrong, right)
            })
            .collect();
        (!scored.is_empty()).then_some(Self {
            points,
            negatives: wrong,
            positives: right,
        })
    }

    /// The steps of the curve: false and true positives before and after each threshold.
    pub fn steps(&self) -> impl Iterator<Item = ([f64; 2], [f64; 2])> {
        let after = self.points.iter().map(|p| [p.1 as f64, p.2 as f64]);
        std::iter::once([0.0; 2]).chain(after.clone()).zip(after)
    }

    pub fn has_both_classes(&self) -> bool {
        self.negatives > 0 && self.positives > 0
    }

    /// The wrong and the right `true` answers from `threshold` on.
    pub fn at(&self, threshold: f64) -> (usize, usize) {
        let last = self.points.iter().rev().find(|p| p.0 >= threshold);
        last.map_or((0, 0), |p| (p.1, p.2))
    }

    fn roc_auc(&self) -> Option<f64> {
        let area: f64 = self
            .steps()
            .map(|([fp0, tp0], [fp1, tp1])| (fp1 - fp0) * (tp0 + tp1) / 2.0)
            .sum();
        self.has_both_classes()
            .then_some(area / (self.negatives as f64 * self.positives as f64))
    }

    fn pr_auc(&self) -> Option<f64> {
        let area: f64 = self
            .steps()
            .map(|([_, tp0], [fp1, tp1])| (tp1 - tp0) * tp1 / (fp1 + tp1))
            .sum();
        self.has_both_classes()
            .then_some(area / self.positives as f64)
    }

    fn thresholds(&self, [false_positive_cost, false_negative_cost]: [f64; 2]) -> Thresholds {
        let at = |(threshold, wrong, right): (f64, usize, usize)| {
            let missed = self.positives - right;
            OperatingPoint {
                threshold,
                precision: ratio(right, wrong + right),
                recall: ratio(right, self.positives),
                f1: ratio(2 * right, self.positives + wrong + right),
                cost: (false_positive_cost * wrong as f64 + false_negative_cost * missed as f64)
                    / (self.negatives + self.positives) as f64,
            }
        };
        let (wrong, right) = self.at(0.5);
        // Probabilities have 4 decimals, so this is the next threshold above them all.
        let never = (((self.points[0].0 + 1e-4) * 1e4).round() / 1e4, 0, 0);
        let points = || self.points.iter().map(|p| at(*p));
        let better = |a: OperatingPoint, b: OperatingPoint| if b.f1 > a.f1 { b } else { a };
        let cheaper = |a: OperatingPoint, b: OperatingPoint| if b.cost < a.cost { b } else { a };
        Thresholds {
            false_positive_cost,
            false_negative_cost,
            at_half: at((0.5, wrong, right)),
            best_f1: points().reduce(better).filter(|_| self.positives > 0),
            lowest_cost: points().fold(at(never), cheaper),
        }
    }
}
