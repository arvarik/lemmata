//! Tier 1 refresh (`lemmata probe refresh`): refit the probe bundle on gold and teacher rows,
//! fit its temperatures (and a deferral policy) on cal, and promote it only when val does not
//! get worse.

use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use super::ProbeFitOptions;
use crate::model::{ModelSpec, Question};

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

/// Accuracy, macro-F1, NLL, and ECE on val, over every (item, question) pair with a label, and
/// per question in `questions`.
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

pub fn refresh(opts: &RefreshOptions) -> Result<RefreshReport> {
    todo!("{opts:?}")
}
