//! The three numbers that `compare` shows of each model. `experiment.rs` is the last caller. Once it
//! reads the [`EvalReport`](super::eval::EvalReport) itself, this file can go.

use std::collections::BTreeMap;

use anyhow::{Context, Result};

use super::classifier::LayaClassifier;
use super::eval::{EvalEngine, EvalOptions};
use crate::datasource::DataItem;
use crate::model::{DecisionResult, Question};

/// Rounded to 4 decimals. An ECE that does not apply is 0 here, and `null` in an `EvalReport`.
#[derive(Debug, Clone)]
pub struct EvaluationMetrics {
    pub accuracy: f64,
    pub ece: f64,
    pub brier_score: f64,
}

pub struct Evaluator {
    classifier: LayaClassifier,
}

impl Evaluator {
    pub fn new(classifier: LayaClassifier) -> Self {
        Self { classifier }
    }

    pub fn evaluate_with_results(
        &self,
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
        batch_results: &[(String, DecisionResult)],
    ) -> Result<EvaluationMetrics> {
        let options = EvalOptions {
            bootstrap_samples: 0,
            ..EvalOptions::default()
        };
        let engine = EvalEngine::new(&self.classifier, options);
        let evaluation = engine.evaluate_results(items, questions, batch_results)?;
        let overall = evaluation.report.overall;
        let round = |v: f64| (v * 1e4).round() / 1e4;
        let accuracy = overall
            .accuracy
            .context("No ground-truth labels matched between data items and questions")?;
        Ok(EvaluationMetrics {
            accuracy: round(accuracy),
            ece: round(overall.ece.unwrap_or(0.0)),
            brier_score: round(overall.brier_score.unwrap_or(0.0)),
        })
    }
}
