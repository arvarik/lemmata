//! What the predictions of a taxonomy measure beside the report: how much of each path is right.

use std::collections::BTreeMap;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use super::predictions::Predictions;
use super::render::{Section, number};

/// The quality of the paths through a taxonomy, over the items whose gold label is a leaf. A path
/// counts as the set of its leaf and every label above it, without an abstention at its end. The
/// ratios are 0 to 1, and `None` when they divide by 0.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TaxonomyMetrics {
    pub items: usize,
    /// Share of the labels on all predicted paths that are on the gold path of their item.
    pub hierarchical_precision: Option<f64>,
    /// Share of the labels on all gold paths that are on the predicted path of their item.
    pub hierarchical_recall: Option<f64>,
    /// The harmonic mean of the two.
    pub hierarchical_f1: Option<f64>,
    /// Share of the items whose whole path is right.
    pub exact_match: Option<f64>,
    /// How many labels are right down to each depth, from 1.
    pub depths: Vec<DepthAccuracy>,
    /// Mean score of the predicted paths, which the path threshold reads.
    pub avg_path_score: Option<f64>,
    pub path_threshold: f64,
    /// Share of the items whose path score is below the threshold, or whose path ends in an
    /// abstention.
    pub escalation_rate: Option<f64>,
    /// `exact_match` of the other items.
    pub kept_accuracy: Option<f64>,
}

/// The items whose gold path has at least `depth` labels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DepthAccuracy {
    pub depth: usize,
    pub items: usize,
    /// Share of them whose first `depth` labels are all right.
    pub accuracy: f64,
}

impl TaxonomyMetrics {
    /// `predictions` answer one choice question whose options are `leaves`, each with the labels of
    /// its path. An answer's confidence is its path score.
    pub fn measure(
        predictions: &Predictions,
        leaves: &BTreeMap<String, Vec<String>>,
        path_threshold: f64,
    ) -> Result<Self> {
        let judges = predictions.judges();
        let (judged, _) = predictions.judged()?;
        let mut sums = Self {
            items: judged.len(),
            path_threshold,
            ..Self::default()
        };
        let (mut shared_labels, mut predicted_labels, mut gold_labels) = (0, 0, 0);
        let (mut correct, mut kept, mut kept_correct, mut score) = (0, 0, 0, 0.0);
        // For each depth, the items that have it, and those that are right down to it.
        let mut depths: Vec<(usize, usize)> = Vec::new();
        for answer in &judged {
            let labels = judges[answer.question_id].labels();
            let path = |indices: &[usize]| {
                let leaf = indices.first().map(|&i| labels[i].as_str());
                leaf.and_then(|leaf| leaves.get(leaf))
                    .context("an answer names no leaf of the taxonomy")
            };
            let (gold, predicted) = (path(&answer.judged.gold)?, path(&answer.judged.predicted)?);
            let shared = gold
                .iter()
                .zip(predicted)
                .take_while(|(g, p)| g == p)
                .count();
            shared_labels += shared;
            predicted_labels += predicted.len();
            gold_labels += gold.len();
            depths.resize(depths.len().max(gold.len()), (0, 0));
            for (i, (items, right)) in depths.iter_mut().take(gold.len()).enumerate() {
                *items += 1;
                *right += usize::from(shared > i);
            }
            correct += usize::from(answer.judged.correct);
            score += answer.answer.confidence;
            let abstained = answer.answer.abstained == Some(true);
            if !abstained && answer.answer.confidence >= path_threshold {
                kept += 1;
                kept_correct += usize::from(answer.judged.correct);
            }
        }
        let ratio = |a: usize, b: usize| (b > 0).then_some(a as f64 / b as f64);
        let n = judged.len();
        sums.hierarchical_precision = ratio(shared_labels, predicted_labels);
        sums.hierarchical_recall = ratio(shared_labels, gold_labels);
        sums.hierarchical_f1 = ratio(2 * shared_labels, predicted_labels + gold_labels);
        sums.exact_match = ratio(correct, n);
        sums.avg_path_score = (n > 0).then_some(score / n as f64);
        sums.escalation_rate = ratio(n - kept, n);
        sums.kept_accuracy = ratio(kept_correct, kept);
        sums.depths = (1..)
            .zip(depths)
            .map(|(depth, (items, right))| DepthAccuracy {
                depth,
                items,
                accuracy: right as f64 / items as f64,
            })
            .collect();
        Ok(sums)
    }

    /// The measures as tables for a terminal.
    pub fn to_table(&self) -> String {
        let mut paths = Section::new(
            "Paths through the taxonomy",
            &["Metric", "Value"],
            vec![
                vec!["Items".to_string(), self.items.to_string()],
                vec!["Hierarchical F1".to_string(), number(self.hierarchical_f1)],
                vec![
                    "Hierarchical precision".to_string(),
                    number(self.hierarchical_precision),
                ],
                vec![
                    "Hierarchical recall".to_string(),
                    number(self.hierarchical_recall),
                ],
                vec!["Exact path".to_string(), number(self.exact_match)],
                vec!["Path score".to_string(), number(self.avg_path_score)],
                vec!["Escalated".to_string(), number(self.escalation_rate)],
                vec![
                    "Accuracy of the others".to_string(),
                    number(self.kept_accuracy),
                ],
            ],
        );
        paths.notes.push(format!(
            "An item is escalated when its path score is below {}, or when its path ends in an abstention.",
            self.path_threshold
        ));
        let depths = Section::new(
            "Accuracy by depth",
            &["Depth", "Items", "Accuracy"],
            self.depths
                .iter()
                .map(|d| {
                    vec![
                        d.depth.to_string(),
                        d.items.to_string(),
                        number(Some(d.accuracy)),
                    ]
                })
                .collect(),
        );
        format!("{}\n{}", paths.to_table(), depths.to_table())
    }
}
