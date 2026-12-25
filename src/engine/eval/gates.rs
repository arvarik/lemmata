//! CI gates: the bounds that a report must keep, and the table that shows them.

use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use super::render::{Section, number};
use super::report::EvalReport;

/// A baseline's ECE can rise by at least this much, because ECE is noisy on small data.
const MIN_ECE_REGRESSION: f64 = 0.02;

/// Differences below this come from floating point.
const EPSILON: f64 = 1e-9;

/// What a report must keep. Each bound applies to the overall metrics.
#[derive(Debug, Clone, Default)]
pub struct Gates {
    pub min_accuracy: Option<f64>,
    pub min_macro_f1: Option<f64>,
    pub max_ece: Option<f64>,
    pub max_nll: Option<f64>,
    pub baseline: Option<Baseline>,
    /// How far accuracy and macro-F1 can fall below the baseline's, 0 to 1. ECE can rise by as
    /// much, and always by 0.02.
    pub max_regression: f64,
}

/// The metrics of an earlier evaluation, to compare a report with.
#[derive(Debug, Clone, Deserialize)]
pub struct Baseline {
    pub accuracy: Option<f64>,
    pub soft_accuracy: Option<f64>,
    pub macro_f1: Option<f64>,
    pub ece: Option<f64>,
    pub nll: Option<f64>,
    pub brier_score: Option<f64>,
    pub items_sha256: Option<String>,
}

impl Baseline {
    /// Read a saved [`EvalReport`], or the metrics that `--save-baseline` wrote before it.
    pub fn read(path: &Path) -> Result<Self> {
        let name = path.display();
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read the baseline {name}"))?;
        let mut baseline: Self = serde_json::from_str(&text).with_context(|| {
            format!("{name} is not a saved evaluation. Write one with --save-baseline.")
        })?;
        if baseline.accuracy.is_none() {
            bail!(
                "The baseline {name} has no accuracy to compare with. Write one with --save-baseline on labelled data."
            );
        }
        // The older format has no digest. Its ECE counted score answers, its Brier score left them out
        // and was twice as high for yes/no, and its soft accuracy divided a score's error by 5.
        if baseline.items_sha256.is_none() {
            crate::ui::warn(&format!(
                "The baseline {name} is from 0.1.6 or older, whose ECE counts score answers. Its ECE, Brier score, and soft accuracy are not compared. Save the baseline again."
            ));
            (baseline.ece, baseline.brier_score, baseline.soft_accuracy) = (None, None, None);
        }
        Ok(baseline)
    }
}

impl From<&EvalReport> for Baseline {
    fn from(report: &EvalReport) -> Self {
        Self {
            accuracy: report.overall.accuracy,
            soft_accuracy: report.overall.soft_accuracy,
            macro_f1: report.overall.macro_f1,
            ece: report.overall.ece,
            nll: report.overall.nll,
            brier_score: report.overall.brier_score,
            items_sha256: Some(report.items_sha256.clone()),
        }
    }
}

/// Check `report` against `gates`. This compares the values as the table prints them, with 4
/// decimals, so the table always shows why a gate fails. With any gate, a report without a judged
/// answer fails, and so does one with a gold label that the schema does not have.
pub fn check_gates(report: &EvalReport, gates: &Gates) -> GateReport {
    let shown = |value: Option<f64>| value.map(|v| (v * 1e4).round() / 1e4);
    let now = &report.overall;
    let mut rows = Vec::new();
    let mut check = |metric: &str, baseline, current, min: Option<f64>, max: Option<f64>| {
        let (baseline, current): (Option<f64>, Option<f64>) = (shown(baseline), shown(current));
        // A bound that is not a number fails every comparison, and so the gate.
        let passes = match (current, min, max) {
            (_, None, None) => true,
            (None, ..) => false,
            (Some(now), min, max) => {
                min.is_none_or(|min| now >= min - EPSILON)
                    && max.is_none_or(|max| now <= max + EPSILON)
            }
        };
        let failure = match (baseline, current) {
            _ if passes => None,
            (_, None) if now.sample_count == 0 => Some(format!(
                "{metric} was not measured, because no answer has a gold label to judge it by."
            )),
            (_, None) => Some(format!(
                "{metric} was not measured, because it does not apply to these answers. Remove its gate, or evaluate data that has it."
            )),
            (Some(before), Some(now)) => Some(format!(
                "{metric} went from {before:.4} to {now:.4}. The gate needs {}.",
                bound(min, max)
            )),
            (None, Some(now)) => Some(format!(
                "{metric} is {now:.4}. The gate needs {}.",
                bound(min, max)
            )),
        };
        rows.push(GateRow {
            metric: metric.to_string(),
            baseline,
            current,
            min,
            max,
            failure,
        });
    };

    for (metric, current, min, max) in [
        ("accuracy", now.accuracy, gates.min_accuracy, None),
        ("macro_f1", now.macro_f1, gates.min_macro_f1, None),
        ("ece", now.ece, None, gates.max_ece),
        ("nll", now.nll, None, gates.max_nll),
    ] {
        if min.or(max).is_some() {
            check(metric, None, current, min, max);
        }
    }
    if let Some(before) = &gates.baseline {
        let drop = gates.max_regression.max(0.0);
        let min = |value| shown(value).map(|v| v - drop);
        // Every judged answer has an accuracy, so a report without one compares nothing, and fails.
        // Another metric of the baseline can be one that the new answers do not have.
        let (accuracy, f1) = (before.accuracy, before.macro_f1);
        let min_accuracy = min(accuracy).or(Some(0.0));
        let min_f1 = now.macro_f1.and(min(f1));
        let max_ece = shown(now.ece.and(before.ece)).map(|v| v + drop.max(MIN_ECE_REGRESSION));
        check("accuracy", accuracy, now.accuracy, min_accuracy, None);
        check("macro_f1", f1, now.macro_f1, min_f1, None);
        check("ece", before.ece, now.ece, None, max_ece);
        check("nll", before.nll, now.nll, None, None);
    }
    // The metrics leave these labels out, so the other gates see only a part of the data.
    if let Some(first) = report.invalid_labels.first()
        && !rows.is_empty()
    {
        let count = report.invalid_label_count;
        rows.push(GateRow {
            metric: "unreadable_labels".to_string(),
            baseline: None,
            current: Some(count as f64),
            min: None,
            max: Some(0.0),
            failure: Some(format!(
                "{count} gold labels are not in the schema, so the gates cannot judge their answers. Correct the labels or the schema. The first is {first}."
            )),
        });
    }
    let digest = gates
        .baseline
        .as_ref()
        .and_then(|b| b.items_sha256.as_ref());
    GateReport {
        rows,
        other_data: digest.is_some_and(|sha| *sha != report.items_sha256),
    }
}

fn bound(min: Option<f64>, max: Option<f64>) -> String {
    // Without the digits that come from floating point.
    let text = |v: f64| (v * 1e6).round() / 1e6;
    match (min, max) {
        (Some(min), _) => format!(">= {}", text(min)),
        (_, Some(max)) => format!("<= {}", text(max)),
        _ => "none".to_string(),
    }
}

/// One bound and whether the report keeps it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateRow {
    pub metric: String,
    /// The baseline's value, when the row compares with it.
    pub baseline: Option<f64>,
    pub current: Option<f64>,
    /// The lowest value that passes.
    pub min: Option<f64>,
    /// The highest value that passes. A row without `min` and `max` only informs.
    pub max: Option<f64>,
    /// Why the gate fails. `None` when it passes.
    pub failure: Option<String>,
}

/// The gates' verdict. The failures and the table come from the same rows, so they agree.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateReport {
    pub rows: Vec<GateRow>,
    /// The baseline was measured on other items, so a change can come from the data.
    pub other_data: bool,
}

impl GateReport {
    /// Why the report fails, one message per failed gate. Empty when it passes.
    pub fn failures(&self) -> Vec<&str> {
        let failures = self.rows.iter().filter_map(|row| row.failure.as_deref());
        failures.collect()
    }

    fn section(&self) -> Section {
        let row = |row: &GateRow| {
            let change = row.baseline.zip(row.current).map(|(b, c)| c - b);
            vec![
                row.metric.clone(),
                number(row.baseline),
                number(row.current),
                change.map_or("N/A".to_string(), |c| format!("{c:+.4}")),
                bound(row.min, row.max),
                match (&row.failure, row.min.or(row.max)) {
                    (Some(_), _) => "FAIL".to_string(),
                    (None, Some(_)) => "pass".to_string(),
                    (None, None) => "not gated".to_string(),
                },
            ]
        };
        let mut notes: Vec<String> = self.failures().iter().map(|f| f.to_string()).collect();
        if self.other_data {
            notes.push(
                "The baseline was measured on other items, so a change can come from the data."
                    .to_string(),
            );
        }
        let header = ["Metric", "Baseline", "Current", "Change", "Limit", "Status"];
        let mut section = Section::new("Gates", &header, self.rows.iter().map(row).collect());
        section.notes = notes;
        section
    }

    /// The gates as a table, with the failures above it.
    pub fn to_table(&self) -> String {
        self.section().to_table()
    }

    pub fn to_markdown(&self) -> String {
        self.section().to_markdown()
    }
}
