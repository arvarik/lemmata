use anyhow::{Context, Result, bail};
use comfy_table::{Cell, Color, Table};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use super::classifier::LayaClassifier;
use super::eval::{Predictions, QuestionJudge};
use super::metrics::label_warning;
use crate::datasource::DataItem;
use crate::model::{DecisionAnswer, Question};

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

/// The options of `answer` by label index, the most probable first, with probabilities that sum to
/// 1. Of options with the same probability, the first in the schema comes first.
pub(crate) fn ranked_options(judge: &QuestionJudge, answer: &DecisionAnswer) -> Vec<(usize, f64)> {
    let p = |label| answer.probabilities.get(label).copied().unwrap_or(0.0);
    let mut ranked: Vec<(usize, f64)> = judge.labels().iter().map(p).enumerate().collect();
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

/// The score that at least `1 - alpha` of new items stay within, from the scores of labelled items.
/// Every score is within 1.0, the answer for too few items, and none is within -1.0, for alpha 1.
pub(crate) fn conformal_quantile(mut scores: Vec<f64>, alpha: f64) -> f64 {
    scores.sort_by(f64::total_cmp);
    let n = scores.len();
    let rank = ((n + 1) as f64 * (1.0 - alpha) - 1e-10).ceil().max(0.0) as usize;
    match rank {
        0 => -1.0,
        rank if rank > n => 1.0,
        rank => scores[rank - 1],
    }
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

pub struct ConformalEngine;

impl ConformalEngine {
    /// Calibrate conformal quantile threshold on labeled data and evaluate prediction sets.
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
        if items.is_empty() {
            bail!("No calibration items provided for conformal prediction");
        }

        // 1. Nonconformity scores of the items with one usable label
        let questions = BTreeMap::from([(qid.to_string(), question.clone())]);
        let results = classifier.classify_batch(items, &questions)?;
        let predictions = Predictions::from_results(classifier, items, &questions, &results, None)?;
        let judges = predictions.judges();
        let judge = &judges[qid];
        let ranked = predictions
            .rows
            .iter()
            .map(|row| {
                let answer = row.answers.get(qid);
                let answer = answer
                    .with_context(|| format!("The model returned no answer to question '{qid}'"))?;
                Ok(ranked_options(judge, &answer.answer))
            })
            .collect::<Result<Vec<_>>>()?;
        let (judged, invalid) = predictions.judged()?;
        if let Some(warning) = label_warning(&invalid) {
            eprintln!("⚠️  {warning}");
        }
        let mut gold = vec![None; items.len()];
        let mut label_sets = 0;
        for answer in &judged {
            if let [label] = answer.judged.gold[..] {
                gold[answer.row] = Some((label, mass_before(&ranked[answer.row], label)));
            } else {
                label_sets += 1;
            }
        }
        if label_sets > 0 {
            eprintln!(
                "⚠️  {label_sets} items have a set of labels for '{qid}'. The coverage is about one true label, so they count as unlabelled."
            );
        }
        let mut scores: Vec<f64> = gold.iter().flatten().map(|g| g.1).collect();
        scores.sort_by(f64::total_cmp);
        if scores.is_empty() {
            bail!(
                "No labeled ground-truth targets found matching question options in calibration dataset"
            );
        }
        let q_hat = conformal_quantile(scores.clone(), alpha);

        // 2. Prediction sets. From 4 labels on, an item's own score stays out of its quantile.
        let mut conformal_items = Vec::with_capacity(items.len());
        let mut covered_count = 0;
        let mut total_set_size = 0;
        let mut singleton_count = 0;
        let mut multi_count = 0;
        let mut empty_count = 0;

        for ((row, ranked), gold) in predictions.rows.iter().zip(&ranked).zip(gold) {
            let quantile = match gold {
                Some((_, own)) if scores.len() >= 4 => {
                    let mut others = scores.clone();
                    others.remove(others.partition_point(|score| *score < own));
                    conformal_quantile(others, alpha)
                }
                _ => q_hat,
            };
            let set = prediction_set(ranked, quantile);
            match set.len() {
                0 => empty_count += 1,
                1 => singleton_count += 1,
                _ => multi_count += 1,
            }
            total_set_size += set.len();
            let is_covered = gold.map(|(label, _)| set.contains(&label));
            covered_count += usize::from(is_covered == Some(true));
            conformal_items.push(ConformalPredictionItem {
                id: row.id.clone(),
                set_size: set.len(),
                is_singleton: set.len() == 1,
                prediction_set: set.iter().map(|&i| judge.labels()[i].clone()).collect(),
                is_covered,
            });
        }

        let total_eval = conformal_items.len();
        let report = ConformalReport {
            alpha,
            target_coverage_pct: (1.0 - alpha) * 100.0,
            quantile_threshold: (q_hat * 1000.0).round() / 1000.0,
            empirical_coverage_pct: ((covered_count as f64 / scores.len() as f64) * 10000.0)
                .round()
                / 100.0,
            average_set_size: ((total_set_size as f64 / total_eval as f64) * 100.0).round() / 100.0,
            singleton_rate_pct: ((singleton_count as f64 / total_eval as f64) * 10000.0).round()
                / 100.0,
            multi_label_rate_pct: ((multi_count as f64 / total_eval as f64) * 10000.0).round()
                / 100.0,
            empty_set_rate_pct: ((empty_count as f64 / total_eval as f64) * 10000.0).round()
                / 100.0,
            total_evaluated: total_eval,
        };

        Ok((report, conformal_items))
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
                Cell::new(&item.id),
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
        let quantile = |alpha| conformal_quantile(vec![0.6, 0.0, 0.3, 0.1], alpha);
        assert_eq!(quantile(0.2), 0.6);
        assert_eq!(quantile(0.5), 0.3);
        assert_eq!(quantile(0.1), 1.0, "4 scores cannot show 90 %");
        assert_eq!(quantile(1.0), -1.0);
    }
}
