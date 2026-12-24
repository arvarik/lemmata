//! One evaluation engine for every command that scores answers.
//!
//! The model's answers become [`Predictions`]. The [`EvalReport`], the [`Gates`], the slices, and a
//! comparison of two models read only those, so they need the model once, or not at all with a
//! predictions file. [`QuestionJudge`] decides for all of them what is correct.

mod gates;
mod html;
mod judge;
mod predictions;
mod render;
mod report;
mod taxonomy;

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result};

pub use gates::{Baseline, GateReport, GateRow, Gates, check_gates};
pub use judge::{Gold, Judged, QuestionJudge};
pub use predictions::{
    InvalidLabel, JudgedAnswer, PredictedAnswer, Prediction, Predictions, PredictionsHeader,
    cluster_key, read_predictions, write_predictions,
};
pub use report::{
    CoverageLevel, EvalOptions, EvalReport, Interval, LabelReport, Latency, Metrics,
    OperatingPoint, QuestionReport, ReliabilityBin, SliceReport, Thresholds,
};
pub use taxonomy::{DepthAccuracy, TaxonomyMetrics};

pub(crate) use render::{Section, number};
pub(crate) use report::wilson;

pub use super::metrics::P_FLOOR;

use crate::datasource::DataItem;
use crate::engine::classifier::LayaClassifier;
use crate::engine::dataset::file_sha256_hex;
use crate::model::{DecisionResult, Question};

/// What a model answered, and what that measures.
#[derive(Debug, Clone)]
pub struct Evaluation {
    pub predictions: Predictions,
    pub report: EvalReport,
}

/// Evaluates one classifier.
#[derive(Debug)]
pub struct EvalEngine<'a> {
    classifier: &'a LayaClassifier,
    options: EvalOptions,
    data_sha256: Option<String>,
}

impl<'a> EvalEngine<'a> {
    pub fn new(classifier: &'a LayaClassifier, options: EvalOptions) -> Self {
        Self {
            classifier,
            options,
            data_sha256: None,
        }
    }

    /// Record the hash of the file that the items come from.
    pub fn with_data_file(mut self, path: &Path) -> Result<Self> {
        let sha256 = file_sha256_hex(path)
            .with_context(|| format!("Failed to hash the data file {}", path.display()))?;
        self.data_sha256 = Some(sha256);
        Ok(self)
    }

    /// Score `items` once, in batches on a GPU, and measure the answers.
    pub fn evaluate(
        &self,
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
    ) -> Result<Evaluation> {
        let results = self.classifier.classify_batch(items, questions)?;
        self.evaluate_results(items, questions, &results)
    }

    /// Measure `results`, which `classify_batch` gave for `items`, without scoring them again.
    pub fn evaluate_results(
        &self,
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
        results: &[(String, DecisionResult)],
    ) -> Result<Evaluation> {
        let predictions = Predictions::from_results(
            self.classifier,
            items,
            questions,
            results,
            self.data_sha256.as_deref(),
        )?;
        let report = predictions.report(&self.options)?;
        Ok(Evaluation {
            predictions,
            report,
        })
    }
}
