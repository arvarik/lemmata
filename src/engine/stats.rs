//! `lemmata report`: the speed of one model, and what the evaluation engine measures on its answers.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::benchmark::{BenchMode, BenchmarkRunner};
use crate::datasource::DataItem;
use crate::engine::classifier::LayaClassifier;
use crate::engine::eval::{
    CoverageLevel, EvalEngine, EvalOptions, EvalReport, Evaluation, LabelReport, Latency, Section,
    number,
};
use crate::model::{DecisionAnswer, Question, QuestionType, native};

/// How long the items of a timed run took. On a GPU with `--gpu-batch` above 1, an item takes its
/// share of its batch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeedStats {
    pub total_elapsed_secs: f64,
    pub latency_min_ms: f64,
    pub latency_p50_ms: f64,
    pub latency_p90_ms: f64,
    pub latency_p95_ms: f64,
    pub latency_p99_ms: f64,
    pub latency_max_ms: f64,
    pub latency_avg_ms: f64,
    pub latency_std_dev_ms: f64,
}

impl SpeedStats {
    pub(crate) fn new(mut latencies_ms: Vec<f64>, elapsed_secs: f64) -> Self {
        latencies_ms.sort_by(f64::total_cmp);
        let avg = latencies_ms.iter().sum::<f64>() / latencies_ms.len().max(1) as f64;
        let at = |q| interpolated_percentile(&latencies_ms, q);
        Self {
            total_elapsed_secs: elapsed_secs,
            latency_min_ms: at(0.0),
            latency_p50_ms: at(0.50),
            latency_p90_ms: at(0.90),
            latency_p95_ms: at(0.95),
            latency_p99_ms: at(0.99),
            latency_max_ms: at(1.0),
            latency_avg_ms: avg,
            latency_std_dev_ms: compute_std_dev(&latencies_ms, avg),
        }
    }
}

/// System throughput and hardware efficiency statistics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerformanceStats {
    pub throughput_items_per_sec: f64,
    pub throughput_decisions_per_sec: f64,
    pub total_items_processed: usize,
    pub total_decisions_evaluated: usize,
    pub avg_head_token_utilization_pct: f64,
}

/// The overall numbers of the [`EvalReport`], under the names that `lemmata report` gave them first.
/// A metric that does not apply is `null`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AccuracyStats {
    pub labeled_sample_count: usize,
    pub overall_accuracy: f64,
    pub soft_accuracy: f64,
    pub expected_calibration_error: Option<f64>,
    pub brier_score: Option<f64>,
    /// Mean negative log probability of the true option.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nll: Option<f64>,
    /// Area under the risk-coverage curve over all labelled decisions (lower is better).
    pub aurc: f64,
}

/// Precision, recall, and F1 for one label, as `probe refresh` counts them.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LabelStats {
    pub label: String,
    /// Items whose true label is this label.
    pub support: usize,
    /// Items that the model gave this label.
    pub predicted: usize,
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
}

/// A true label that the model gave another label, and how often.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfusedPair {
    pub truth: String,
    pub predicted: String,
    pub count: usize,
}

/// How sure the model is of its answers, with or without gold labels. All are 0 to 1.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UncertaintyStats {
    pub mean_confidence: f64,
    /// Mean gap between an answer's two largest option probabilities.
    pub mean_top2_margin: f64,
    /// Mean entropy of an answer's option probabilities, as a share of the highest possible.
    pub mean_entropy: f64,
    /// Share of the answers that ask for escalation. `null` when the model does not say, as an
    /// ensemble.
    pub act_escalate_rate: Option<f64>,
}

/// Granular evaluation breakdown for an individual question schema.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuestionStats {
    pub question_id: String,
    pub question_type: String,
    pub options_count: usize,
    pub est_head_tokens: usize,
    pub head_budget: usize,
    pub head_utilization_pct: f64,
    /// Items with an answer to the question.
    pub evaluated_samples: usize,
    pub accuracy: Option<f64>,
    pub soft_accuracy: Option<f64>,
    #[serde(flatten)]
    pub uncertainty: UncertaintyStats,
    /// Precision, recall, and F1 of every label in the schema.
    #[serde(default)]
    pub labels: Vec<LabelReport>,
    /// F1 averaged over the labels that occur in the data.
    pub macro_f1: Option<f64>,
    /// F1 averaged over the labels, weighted by support.
    pub weighted_f1: Option<f64>,
    /// The most frequent mistakes, most frequent first.
    #[serde(default)]
    pub confused_pairs: Vec<ConfusedPair>,
    /// Area under the risk-coverage curve (lower is better).
    pub aurc: Option<f64>,
    /// Accuracy at 10%, 20%, ..., 100% coverage, highest probability first.
    #[serde(default)]
    pub risk_coverage: Vec<CoverageLevel>,
}

/// The JSON of `lemmata report`, which the run ledger reads too.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemStatsReport {
    pub checkpoint: String,
    pub head_budget: usize,
    pub dataset_items: usize,
    pub benchmark_iterations: usize,
    pub warmup_runs: usize,
    pub speed: SpeedStats,
    pub performance: PerformanceStats,
    /// `None` without gold labels.
    pub accuracy: Option<AccuracyStats>,
    pub uncertainty: UncertaintyStats,
    pub questions: BTreeMap<String, QuestionStats>,
    /// Everything that `lemmata test --json` prints. `accuracy` and `questions` repeat a part of it
    /// under the older names.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluation: Option<EvalReport>,
}

/// Times one model and evaluates the answers of the last pass.
pub struct StatsEngine {
    classifier: LayaClassifier,
    iterations: usize,
    warmup_runs: usize,
}

impl StatsEngine {
    pub fn new(classifier: LayaClassifier) -> Self {
        Self {
            classifier,
            iterations: 3,
            warmup_runs: 2,
        }
    }

    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations.max(1);
        self
    }

    pub fn with_warmup(mut self, warmup: usize) -> Self {
        self.warmup_runs = warmup;
        self
    }

    pub fn evaluate(
        &self,
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
    ) -> Result<SystemStatsReport> {
        Ok(self.evaluate_file(items, questions, None)?.0)
    }

    /// [`Self::evaluate`] with the evaluation behind it. `data_file` is where the items come from.
    pub fn evaluate_file(
        &self,
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
        data_file: Option<&Path>,
    ) -> Result<(SystemStatsReport, Evaluation)> {
        let mode = match native::runs_on_gpu() && native::batch_size() > 1 {
            true => BenchMode::Batched,
            false => BenchMode::Sequential,
        };
        let timed = BenchmarkRunner::new(&self.classifier)
            .with_mode(mode)
            .with_warmup(self.warmup_runs)
            .run(items, questions, self.iterations)?;

        let mut engine = EvalEngine::new(&self.classifier, EvalOptions::default());
        if let Some(path) = data_file {
            engine = engine.with_data_file(path)?;
        }
        let mut evaluation = engine.evaluate_results(items, questions, &timed.answers)?;
        // The latency of every pass, not only of the last one.
        let speed = timed.speed;
        evaluation.report.avg_latency_ms = Some(speed.latency_avg_ms);
        evaluation.report.latency = Some(Latency {
            min_ms: speed.latency_min_ms,
            p50_ms: speed.latency_p50_ms,
            p90_ms: speed.latency_p90_ms,
            p95_ms: speed.latency_p95_ms,
            p99_ms: speed.latency_p99_ms,
            max_ms: speed.latency_max_ms,
        });

        let config = self.classifier.config();
        let head_budget = config.checkpoint.head_budget();
        let answers = |qid: Option<&str>| {
            let rows = evaluation.predictions.rows.iter();
            let answers: Vec<&DecisionAnswer> = rows
                .flat_map(|row| &row.answers)
                .filter(|(id, _)| qid.is_none_or(|qid| qid == id.as_str()))
                .map(|(_, p)| &p.answer)
                .collect();
            answers
        };
        let mut question_stats = BTreeMap::new();
        for (qid, q) in questions {
            let options = q.render_options();
            let est_head_tokens: usize = options
                .iter()
                .map(|o| crate::model::estimate_tokens(o) + 1)
                .sum();
            let answers = answers(Some(qid));
            let measured = &evaluation.report.questions[qid];
            question_stats.insert(
                qid.clone(),
                QuestionStats {
                    question_id: qid.clone(),
                    question_type: match q.qtype {
                        QuestionType::Choice => "choice",
                        QuestionType::Score => "score",
                        QuestionType::Noul => "noul",
                    }
                    .to_string(),
                    options_count: options.len(),
                    est_head_tokens,
                    head_budget,
                    head_utilization_pct: (est_head_tokens as f64 / head_budget as f64 * 100.0)
                        .clamp(0.0, 200.0),
                    evaluated_samples: answers.len(),
                    accuracy: measured.metrics.accuracy,
                    soft_accuracy: measured.metrics.soft_accuracy,
                    uncertainty: UncertaintyStats::new(&answers, config.escalate_threshold),
                    labels: measured.labels.clone(),
                    macro_f1: measured.metrics.macro_f1,
                    weighted_f1: measured.metrics.weighted_f1,
                    confused_pairs: measured.confused_pairs.clone(),
                    aurc: measured.metrics.aurc,
                    risk_coverage: measured.risk_coverage.clone(),
                },
            );
        }
        let head_utilization = question_stats.values().map(|q| q.head_utilization_pct);
        let overall = &evaluation.report.overall;
        let report = SystemStatsReport {
            checkpoint: config.ensemble.as_ref().map_or_else(
                || config.checkpoint.repo_id().to_string(),
                |ensemble| ensemble.id(),
            ),
            head_budget,
            dataset_items: items.len(),
            benchmark_iterations: self.iterations,
            warmup_runs: self.warmup_runs,
            speed,
            performance: PerformanceStats {
                throughput_items_per_sec: timed.throughput_items_per_sec,
                throughput_decisions_per_sec: timed.throughput_questions_per_sec,
                total_items_processed: timed.total_items,
                total_decisions_evaluated: timed.total_questions,
                avg_head_token_utilization_pct: head_utilization.sum::<f64>()
                    / questions.len() as f64,
            },
            accuracy: overall.accuracy.map(|overall_accuracy| AccuracyStats {
                labeled_sample_count: overall.sample_count,
                overall_accuracy,
                soft_accuracy: overall.soft_accuracy.unwrap_or_default(),
                expected_calibration_error: overall.ece,
                brier_score: overall.brier_score,
                nll: overall.nll,
                aurc: overall.aurc.unwrap_or_default(),
            }),
            uncertainty: UncertaintyStats::new(&answers(None), config.escalate_threshold),
            questions: question_stats,
            evaluation: Some(evaluation.report.clone()),
        };
        Ok((report, evaluation))
    }

    /// The report as tables for a terminal.
    pub fn format_table(report: &SystemStatsReport) -> String {
        let evaluation = report.evaluation.iter().map(EvalReport::to_table);
        let speed = Self::sections(report);
        let sections: Vec<String> = evaluation
            .chain(speed.iter().map(Section::to_table))
            .collect();
        sections.join("\n")
    }

    /// The report as Markdown, for a PR description or a model card.
    pub fn format_markdown(report: &SystemStatsReport) -> String {
        let evaluation = report.evaluation.iter().map(EvalReport::to_markdown);
        let speed = Self::sections(report);
        evaluation
            .chain(speed.iter().map(Section::to_markdown))
            .collect()
    }

    /// What `report` shows beside the evaluation: how sure the answers are, and the speed.
    fn sections(report: &SystemStatsReport) -> [Section; 2] {
        let percent =
            |v: Option<f64>| v.map_or("N/A".to_string(), |v| format!("{:.1}%", v * 100.0));
        let answers = |name: &str, kind: &str, head_pct: f64, u: &UncertaintyStats| {
            vec![
                name.to_string(),
                kind.to_string(),
                format!("{head_pct:.1}%"),
                number(Some(u.mean_confidence)),
                number(Some(u.mean_top2_margin)),
                number(Some(u.mean_entropy)),
                percent(u.act_escalate_rate),
            ]
        };
        let head_pct = report.performance.avg_head_token_utilization_pct;
        let mut rows = vec![answers("all", "", head_pct, &report.uncertainty)];
        rows.extend(report.questions.iter().map(|(qid, q)| {
            let kind = &q.question_type;
            answers(qid, kind, q.head_utilization_pct, &q.uncertainty)
        }));
        let mut certainty = Section::new(
            "How sure the answers are",
            &[
                "Answers to",
                "Type",
                "Head tokens",
                "Confidence",
                "Top-2 margin",
                "Entropy",
                "Escalated",
            ],
            rows,
        );
        certainty.notes.push(format!(
            "Head tokens are the options' share of the {} tokens that the model's head reads.",
            report.head_budget
        ));

        let (speed, performance) = (&report.speed, &report.performance);
        let ms = |v: f64| format!("{v:.3} ms");
        let rows = [
            ("Latency p50", ms(speed.latency_p50_ms)),
            ("Latency p90", ms(speed.latency_p90_ms)),
            ("Latency p95", ms(speed.latency_p95_ms)),
            ("Latency p99", ms(speed.latency_p99_ms)),
            ("Latency, lowest", ms(speed.latency_min_ms)),
            ("Latency, highest", ms(speed.latency_max_ms)),
            ("Latency, mean", ms(speed.latency_avg_ms)),
            ("Latency, standard deviation", ms(speed.latency_std_dev_ms)),
            (
                "Items per second",
                format!("{:.1}", performance.throughput_items_per_sec),
            ),
            (
                "Answers per second",
                format!("{:.1}", performance.throughput_decisions_per_sec),
            ),
        ];
        let rows = rows.map(|(name, value)| vec![name.to_string(), value]);
        let mut speed = Section::new("Speed", &["Metric", "Value"], rows.to_vec());
        speed.notes.push(format!(
            "{} passes over {} items, after {} warm-up passes.",
            report.benchmark_iterations, report.dataset_items, report.warmup_runs
        ));
        [certainty, speed]
    }

    /// Renders the statistics report as formatted JSON string.
    pub fn format_json(report: &SystemStatsReport) -> Result<String> {
        Ok(serde_json::to_string_pretty(report)?)
    }

    /// Renders a single-line or compact summary string suitable for logs or CI/CD pipelines.
    pub fn format_compact(report: &SystemStatsReport) -> String {
        let short = |v: Option<f64>| v.map_or("N/A".to_string(), |v| format!("{v:.3}"));
        let percent =
            |v: Option<f64>| v.map_or("N/A".to_string(), |v| format!("{:.1}%", v * 100.0));
        let acc_str = if let Some(acc) = &report.accuracy {
            format!(
                "ACC: {:.1}% (Soft: {:.1}%, ECE: {}, NLL: {}, Brier: {}, AURC: {:.3})",
                acc.overall_accuracy * 100.0,
                acc.soft_accuracy * 100.0,
                short(acc.expected_calibration_error),
                short(acc.nll),
                short(acc.brier_score),
                acc.aurc
            )
        } else {
            "ACC: N/A (unlabeled)".into()
        };

        format!(
            "⚡ SPEED: {:.2}ms p50 (p95: {:.2}ms, avg: {:.2}ms) | 🚀 PERF: {:.1} items/s ({:.1} dec/s, {:.1}% head) | 🎯 {} | 🛡️ RISK: {} escalate (conf: {:.1}%)",
            report.speed.latency_p50_ms,
            report.speed.latency_p95_ms,
            report.speed.latency_avg_ms,
            report.performance.throughput_items_per_sec,
            report.performance.throughput_decisions_per_sec,
            report.performance.avg_head_token_utilization_pct,
            acc_str,
            percent(report.uncertainty.act_escalate_rate),
            report.uncertainty.mean_confidence * 100.0
        )
    }

    /// Renders key metrics as CSV rows. A metric that does not apply has no row.
    pub fn format_csv(report: &SystemStatsReport) -> Result<String> {
        let (speed, performance) = (&report.speed, &report.performance);
        let (accuracy, uncertainty) = (report.accuracy.as_ref(), &report.uncertainty);
        let overall = report.evaluation.as_ref().map(|e| &e.overall);
        let rows = [
            ("speed", "latency_p50", Some(speed.latency_p50_ms), "ms"),
            ("speed", "latency_p90", Some(speed.latency_p90_ms), "ms"),
            ("speed", "latency_p95", Some(speed.latency_p95_ms), "ms"),
            ("speed", "latency_p99", Some(speed.latency_p99_ms), "ms"),
            ("speed", "latency_avg", Some(speed.latency_avg_ms), "ms"),
            ("speed", "latency_min", Some(speed.latency_min_ms), "ms"),
            ("speed", "latency_max", Some(speed.latency_max_ms), "ms"),
            (
                "speed",
                "latency_std_dev",
                Some(speed.latency_std_dev_ms),
                "ms",
            ),
            (
                "performance",
                "throughput_items",
                Some(performance.throughput_items_per_sec),
                "items/sec",
            ),
            (
                "performance",
                "throughput_decisions",
                Some(performance.throughput_decisions_per_sec),
                "decisions/sec",
            ),
            (
                "performance",
                "head_token_utilization",
                Some(performance.avg_head_token_utilization_pct),
                "%",
            ),
            (
                "accuracy",
                "overall_accuracy",
                accuracy.map(|a| a.overall_accuracy),
                "ratio",
            ),
            (
                "accuracy",
                "soft_accuracy",
                accuracy.map(|a| a.soft_accuracy),
                "ratio",
            ),
            (
                "accuracy",
                "macro_f1",
                overall.and_then(|o| o.macro_f1),
                "ratio",
            ),
            ("accuracy", "nll", accuracy.and_then(|a| a.nll), "nats"),
            (
                "accuracy",
                "ece",
                accuracy.and_then(|a| a.expected_calibration_error),
                "error",
            ),
            ("accuracy", "ace", overall.and_then(|o| o.ace), "error"),
            ("accuracy", "mce", overall.and_then(|o| o.mce), "error"),
            (
                "accuracy",
                "brier_score",
                accuracy.and_then(|a| a.brier_score),
                "score",
            ),
            ("accuracy", "aurc", accuracy.map(|a| a.aurc), "area"),
            (
                "uncertainty",
                "mean_confidence",
                Some(uncertainty.mean_confidence),
                "ratio",
            ),
            (
                "uncertainty",
                "mean_top2_margin",
                Some(uncertainty.mean_top2_margin),
                "margin",
            ),
            (
                "uncertainty",
                "mean_entropy",
                Some(uncertainty.mean_entropy),
                "entropy",
            ),
            (
                "uncertainty",
                "act_escalate_rate",
                uncertainty.act_escalate_rate,
                "ratio",
            ),
        ];
        let mut csv = csv::Writer::from_writer(Vec::new());
        csv.write_record(["category", "metric", "value", "unit"])?;
        let mut line = |category: &str, metric, value: Option<f64>, unit| match value {
            Some(v) => csv.write_record([category, metric, &format!("{v:.4}"), unit]),
            None => Ok(()),
        };
        for (category, metric, value, unit) in rows {
            line(category, metric, value, unit)?;
        }
        for (qid, q) in &report.questions {
            let category = format!("question:{qid}");
            line(&category, "macro_f1", q.macro_f1, "ratio")?;
            line(&category, "weighted_f1", q.weighted_f1, "ratio")?;
            line(&category, "aurc", q.aurc, "ratio")?;
        }
        Ok(String::from_utf8(csv.into_inner()?)?)
    }

    /// Write the report to `destination`: CSV for `.csv`, Markdown for `.md`, else JSON.
    pub fn export_report(report: &SystemStatsReport, destination: &Path) -> Result<()> {
        if let Some(parent) = destination.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }

        let extension = destination
            .extension()
            .and_then(|ext| ext.to_str())
            .map(str::to_ascii_lowercase);
        let content = match extension.as_deref() {
            Some("csv") => Self::format_csv(report)?,
            Some("md") => Self::format_markdown(report),
            _ => Self::format_json(report)?,
        };

        std::fs::write(destination, content).with_context(|| {
            format!("Failed to export stats report to {}", destination.display())
        })?;

        Ok(())
    }
}

impl UncertaintyStats {
    fn new(answers: &[&DecisionAnswer], escalate_threshold: f64) -> Self {
        let mean = |values: Vec<f64>| values.iter().sum::<f64>() / values.len().max(1) as f64;
        let (margins, entropies) = answers.iter().map(|a| margin_and_entropy(a)).unzip();
        let escalated: Vec<f64> = answers
            .iter()
            .filter_map(|a| Some(f64::from(a.act_probability? >= escalate_threshold)))
            .collect();
        Self {
            mean_confidence: mean(answers.iter().map(|a| a.confidence).collect()),
            mean_top2_margin: mean(margins),
            mean_entropy: mean(entropies),
            act_escalate_rate: (!escalated.is_empty()).then(|| mean(escalated)),
        }
    }
}

/// The gap between an answer's two largest option probabilities, and the entropy of all of them as
/// a share of the highest possible.
fn margin_and_entropy(answer: &DecisionAnswer) -> (f64, f64) {
    let mut p: Vec<f64> = answer.probabilities.values().copied().collect();
    p.sort_by(|a, b| b.total_cmp(a));
    let top = |i: usize, missing| p.get(i).copied().unwrap_or(missing);
    let entropy: f64 = p.iter().filter(|p| **p > 1e-9).map(|p| -p * p.ln()).sum();
    (
        (top(0, 1.0) - top(1, 0.0)).clamp(0.0, 1.0),
        (entropy / (p.len().max(2) as f64).ln()).clamp(0.0, 1.0),
    )
}

/// Compute interpolated percentile between ranks.
pub(crate) fn interpolated_percentile(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let p = pct.clamp(0.0, 1.0);
    let rank = p * (sorted.len() - 1) as f64;
    let lower = rank.floor() as usize;
    let upper = rank.ceil() as usize;
    let weight = rank - lower as f64;
    sorted[lower] * (1.0 - weight) + sorted[upper] * weight
}

/// Precision, recall, and F1 for every label that occurs as a true or a predicted label.
pub(crate) fn label_stats(truth_predicted: &[(String, String)]) -> Vec<LabelStats> {
    // (support, predicted, true positives) per label.
    let mut counts: BTreeMap<&str, (usize, usize, usize)> = BTreeMap::new();
    for (truth, predicted) in truth_predicted {
        if !truth.is_empty() {
            counts.entry(truth).or_default().0 += 1;
        }
        if !predicted.is_empty() {
            counts.entry(predicted).or_default().1 += 1;
        }
        if !truth.is_empty() && truth == predicted {
            counts.entry(truth).or_default().2 += 1;
        }
    }
    let ratio = |n: usize, d: usize| if d == 0 { 0.0 } else { n as f64 / d as f64 };
    counts
        .into_iter()
        .map(|(label, (support, predicted, tp))| {
            let precision = ratio(tp, predicted);
            let recall = ratio(tp, support);
            let f1 = if precision + recall > 0.0 {
                2.0 * precision * recall / (precision + recall)
            } else {
                0.0
            };
            LabelStats {
                label: label.to_string(),
                support,
                predicted,
                precision,
                recall,
                f1,
            }
        })
        .collect()
}

/// Macro F1 over the labels that occur as true labels, and F1 weighted by their support.
pub(crate) fn f1_averages(labels: &[LabelStats]) -> (Option<f64>, Option<f64>) {
    let present: Vec<&LabelStats> = labels.iter().filter(|l| l.support > 0).collect();
    if present.is_empty() {
        return (None, None);
    }
    let total: usize = present.iter().map(|l| l.support).sum();
    let macro_f1 = present.iter().map(|l| l.f1).sum::<f64>() / present.len() as f64;
    let weighted = present.iter().map(|l| l.f1 * l.support as f64).sum::<f64>() / total as f64;
    (Some(macro_f1), Some(weighted))
}

/// Compute sample standard deviation.
fn compute_std_dev(values: &[f64], mean: f64) -> f64 {
    if values.len() <= 1 {
        return 0.0;
    }
    let sum_sq_diff: f64 = values.iter().map(|&x| (x - mean).powi(2)).sum();
    (sum_sq_diff / (values.len() - 1) as f64).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Checkpoint;

    #[test]
    fn test_interpolated_percentile() {
        let vals = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let p50 = interpolated_percentile(&vals, 0.50);
        assert!((p50 - 3.0).abs() < 1e-6);

        let p0 = interpolated_percentile(&vals, 0.0);
        assert!((p0 - 1.0).abs() < 1e-6);

        let p100 = interpolated_percentile(&vals, 1.0);
        assert!((p100 - 5.0).abs() < 1e-6);
    }

    #[test]
    fn test_std_dev() {
        let vals = vec![2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        let mean = vals.iter().sum::<f64>() / vals.len() as f64;
        let std_dev = compute_std_dev(&vals, mean);
        assert!((std_dev - 2.138).abs() < 0.01);
    }

    #[test]
    fn test_stats_engine_with_mock_data() {
        let mut questions = BTreeMap::new();
        questions.insert(
            "dept".into(),
            Question::new_choice(
                "Pick department",
                vec!["billing".into(), "technical".into()],
            ),
        );
        questions.insert("urgent".into(), Question::new_noul("Is urgent?"));

        let mut gt = BTreeMap::new();
        gt.insert("dept".into(), serde_json::json!("billing"));
        gt.insert("urgent".into(), serde_json::json!(true));

        let items = vec![
            DataItem::new(
                "item_1",
                serde_json::json!({ "text": "Invoice payment billing issue refund" }),
                "mock",
            )
            .with_ground_truth(gt.clone()),
            DataItem::new(
                "item_2",
                serde_json::json!({ "text": "Server connection failed technical crash" }),
                "mock",
            )
            .with_ground_truth(gt),
        ];

        let classifier = LayaClassifier::with_checkpoint(Checkpoint::English);
        let engine = StatsEngine::new(classifier)
            .with_iterations(2)
            .with_warmup(1);

        let report = engine.evaluate(&items, &questions).unwrap();

        assert_eq!(report.dataset_items, 2);
        assert_eq!(report.benchmark_iterations, 2);
        assert_eq!(report.performance.total_items_processed, 4);
        assert!(report.speed.latency_avg_ms > 0.0);
        assert!(report.speed.latency_p50_ms > 0.0);
        assert!(report.performance.throughput_items_per_sec > 0.0);
        assert!(report.performance.throughput_decisions_per_sec > 0.0);

        // The older names repeat the evaluation's numbers.
        let measured = report.evaluation.as_ref().unwrap();
        let acc = report.accuracy.as_ref().unwrap();
        assert_eq!(Some(acc.overall_accuracy), measured.overall.accuracy);
        assert_eq!(acc.expected_calibration_error, measured.overall.ece);
        assert_eq!(acc.nll, measured.overall.nll);
        assert!(acc.nll.is_some_and(|v| v > 0.0), "{:?}", acc.nll);
        let latency = measured.latency.as_ref().unwrap();
        assert_eq!(latency.p95_ms, report.speed.latency_p95_ms);
        let dept = &report.questions["dept"];
        assert_eq!(dept.macro_f1, measured.questions["dept"].metrics.macro_f1);
        assert_eq!(dept.labels.len(), 2);

        // Every format has the NLL, the speed, and the escalation.
        let table = StatsEngine::format_table(&report);
        for text in ["NLL", "Speed", "Items per second", "Escalated"] {
            assert!(table.contains(text), "{text}: {table}");
        }
        let md = StatsEngine::format_markdown(&report);
        for text in ["NLL", "## Speed", "| Items per second", "Escalated"] {
            assert!(md.contains(text), "{text}: {md}");
        }
        let compact = StatsEngine::format_compact(&report);
        for text in ["SPEED:", "PERF:", "ACC:", "NLL:", "RISK:"] {
            assert!(compact.contains(text), "{text}: {compact}");
        }
        let csv = StatsEngine::format_csv(&report).unwrap();
        for text in ["speed,latency_p50,", "accuracy,nll,", "act_escalate_rate,"] {
            assert!(csv.contains(text), "{text}: {csv}");
        }

        // A file of an earlier version has none of these fields.
        let mut json = serde_json::to_value(&report).unwrap();
        json.as_object_mut().unwrap().remove("evaluation");
        let label = json["questions"]["dept"]["labels"][0].as_object_mut();
        label.unwrap().remove("correct").unwrap();
        let point = json["questions"]["dept"]["risk_coverage"][0].as_object_mut();
        point
            .unwrap()
            .retain(|k, _| k == "coverage" || k == "accuracy");
        let old: SystemStatsReport = serde_json::from_value(json).unwrap();
        assert!(StatsEngine::format_table(&old).starts_with("How sure"));
    }

    #[test]
    fn per_label_metrics_match_hand_counts() {
        let pairs: Vec<(String, String)> = [("a", "a"), ("a", "b"), ("b", "b"), ("b", "b")]
            .iter()
            .map(|(t, p)| (t.to_string(), p.to_string()))
            .collect();
        let labels = label_stats(&pairs);
        // a: support 2, predicted 1, 1 correct. b: support 2, predicted 3, 2 correct.
        assert_eq!((labels[0].support, labels[0].predicted), (2, 1));
        assert!((labels[0].f1 - 2.0 / 3.0).abs() < 1e-9);
        assert!((labels[1].f1 - 0.8).abs() < 1e-9);
        let (macro_f1, weighted) = f1_averages(&labels);
        assert!((macro_f1.unwrap() - (2.0 / 3.0 + 0.8) / 2.0).abs() < 1e-9);
        assert!((weighted.unwrap() - macro_f1.unwrap()).abs() < 1e-9);
    }
}
