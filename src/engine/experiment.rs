//! The model arena of `compare`: several models on the same items, each against the first one.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Result, bail};
use serde_json::Value;

use super::classifier::{ClassifierConfig, LayaClassifier};
use super::eval::{EvalEngine, EvalOptions};
use super::metrics::{SETS_FOR_STOCK, cohens_kappa, has_label_sets};
use super::paired_eval::{compute_mcnemar_over_records, holm_bonferroni};
use super::slicing::{ArenaSliceRow, SliceBy};
use crate::benchmark::{BenchMode, BenchmarkRunner};
use crate::datasource::DataItem;
use crate::model::{ChunkStrategy, ModelSpec, Question};
use crate::ui::term::{self, ColorMode, Column, Report, Table, Verdict};

/// A model differs from the reference when its adjusted p-value is below this.
const ALPHA: f64 = 0.05;

pub struct ExperimentRunner;

impl ExperimentRunner {
    /// Score `items` with each model in `specs`, one in memory at a time, and compare each with
    /// the first. `slice_by` adds each model's accuracy on the slices of the items.
    pub fn run_arena(
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
        specs: &[ModelSpec],
        top_disagreements: usize,
        chunk_strategy: Option<ChunkStrategy>,
        hypothesis_template: Option<&str>,
        slice_by: Option<&SliceBy>,
    ) -> Result<ModelArenaReport> {
        if items.is_empty() {
            bail!("No items provided for Model Arena comparison");
        }
        if specs.is_empty() {
            bail!("At least one checkpoint is required for Model Arena");
        }
        // Validate every participant before scoring any local model.
        for spec in specs {
            if let Some(remote) = &spec.remote
                && (hypothesis_template.is_some()
                    || chunk_strategy.is_some_and(|s| s != ChunkStrategy::default()))
            {
                bail!(
                    "{remote} is on a server, which words and cuts the input itself, so --hypothesis-template and --chunk-strategy cannot apply to it. Leave them out."
                );
            }
        }

        let label_sets = has_label_sets(items, questions, SETS_FOR_STOCK);
        let options = EvalOptions {
            bootstrap_samples: 0,
            slice_by: slice_by.cloned(),
            ..EvalOptions::default()
        };
        let mut runs = Vec::with_capacity(specs.len());
        for spec in specs {
            let mut cfg = ClassifierConfig::with_model_spec(spec);
            if let Some(s) = chunk_strategy {
                cfg.chunk_strategy = s;
            }
            if let Some(tpl) = hypothesis_template {
                cfg.hypothesis_template = Some(tpl.to_string());
            }
            // Match `compare --paired` and `climb`: ask stock models for label sets when the gold
            // labels are sets, while trained models keep the form they were trained for.
            if label_sets && spec.is_zero_shot() {
                cfg.multi_label = true;
            }
            let cls = LayaClassifier::new(cfg);
            // It answers one item before the clock starts, so the weights are loaded by then.
            let timed = BenchmarkRunner::new(&cls)
                .with_mode(BenchMode::Batched)
                .with_warmup(0)
                .run(items, questions, 1)?;
            let engine = EvalEngine::new(&cls, options.clone());
            let evaluation = engine.evaluate_results(items, questions, &timed.answers)?;
            // The arena runs one checkpoint at a time. Keeping all nine models loaded took 14.6 GB.
            crate::model::native::release_models();
            let latency_ms = 1000.0 / timed.throughput_items_per_sec;
            runs.push((spec, evaluation, latency_ms, timed.cold_load_ms));
        }
        let (_, reference, reference_ms, _) = &runs[0];
        if let Some(warning) = reference.report.label_warning() {
            crate::ui::warn(&warning);
        }

        let mut models = Vec::with_capacity(runs.len());
        for (i, (spec, evaluation, latency_ms, cold_load_ms)) in runs.iter().enumerate() {
            // Both models' answers to each question, and whether they are right.
            let mut said: BTreeMap<&str, Vec<(String, String)>> = BTreeMap::new();
            let mut right = Vec::new();
            let rows = reference.predictions.rows.iter();
            for (a, b) in rows.zip(&evaluation.predictions.rows) {
                for (qid, a) in &a.answers {
                    let Some(b) = b.answers.get(qid) else {
                        continue;
                    };
                    let pair = (label_text(&a.predicted), label_text(&b.predicted));
                    said.entry(qid).or_default().push(pair);
                    right.extend(a.correct.zip(b.correct));
                }
            }
            let answers: Vec<_> = said.values().flatten().collect();
            let agreed = answers.iter().filter(|(a, b)| a == b).count();
            let kappas: Vec<f64> = said.values().map(|pairs| cohens_kappa(pairs)).collect();

            let mcnemar = compute_mcnemar_over_records(right.iter().copied());
            let gap = mcnemar.n10_broken.abs_diff(mcnemar.n01_fixed) as f64;
            let chi2 = (gap - 1.0).max(0.0).powi(2) / mcnemar.discordant_pairs.max(1) as f64;
            let overall = &evaluation.report.overall;
            models.push(ModelArenaEntry {
                checkpoint: spec.display_model_id(),
                backbone: spec.family.backbone().to_string(),
                params: spec.family.param_count().to_string(),
                accuracy: overall.accuracy.map(round4),
                ece: overall.ece.map(round4),
                brier_score: overall.brier_score.map(round4),
                avg_latency_ms: round3(*latency_ms),
                cold_load_ms: round3(*cold_load_ms),
                speedup_vs_ref: (reference_ms / latency_ms.max(1e-6) * 100.0).round() / 100.0,
                agreement_with_ref: (!answers.is_empty())
                    .then(|| round4(agreed as f64 / answers.len() as f64)),
                cohens_kappa: (!kappas.is_empty())
                    .then(|| round4(kappas.iter().sum::<f64>() / kappas.len() as f64)),
                mcnemar_chi2: round3(chi2),
                mcnemar_p: (i > 0 && !right.is_empty()).then_some(mcnemar.p_exact),
                mcnemar_p_holm: None,
                significant_diff: false,
            });
        }
        // Each model is one more chance to find a difference in noise.
        let tests: Vec<f64> = models.iter().filter_map(|m| m.mcnemar_p).collect();
        let tested = models.iter_mut().filter(|m| m.mcnemar_p.is_some());
        for (model, p) in tested.zip(holm_bonferroni(&tests)) {
            model.mcnemar_p_holm = Some(p);
            model.significant_diff = p < ALPHA;
        }

        let mut disagreements = Vec::new();
        for (row, first) in reference.predictions.rows.iter().enumerate() {
            for qid in first.answers.keys() {
                let answers = runs.iter().filter_map(|(spec, evaluation, ..)| {
                    let answer = evaluation.predictions.rows[row].answers.get(qid)?;
                    let label = label_text(&answer.predicted);
                    Some((spec.display_model_id(), label, answer.answer.confidence))
                });
                let answers: Vec<_> = answers.collect();
                if answers.iter().all(|(_, label, _)| *label == answers[0].1) {
                    continue;
                }
                let confidences = || answers.iter().map(|(.., confidence)| *confidence);
                let highest = confidences().fold(f64::MIN, f64::max);
                let lowest = confidences().fold(f64::MAX, f64::min);
                let quote = |(model, label, confidence): (String, String, f64)| {
                    (model, format!("{label} ({:.0}%)", confidence * 100.0))
                };
                disagreements.push(ArenaDisagreement {
                    item_question: format!("{}:{qid}", first.id),
                    confidence_spread: round4(highest - lowest),
                    predictions: answers.into_iter().map(quote).collect(),
                });
            }
        }
        disagreements.sort_by(|a, b| b.confidence_spread.total_cmp(&a.confidence_spread));
        disagreements.truncate(top_disagreements);

        let slice_matrix = slice_by.map(|_| {
            let rows = runs.iter().map(|(spec, evaluation, ..)| {
                let slices = evaluation.report.slices.iter();
                ArenaSliceRow {
                    checkpoint: spec.display_model_id(),
                    slice_accuracies: slices
                        .filter_map(|s| Some((s.slice.clone(), round4(s.metrics.accuracy?))))
                        .collect(),
                    overall_accuracy: evaluation.report.overall.accuracy.map(round4),
                }
            });
            let rows: Vec<ArenaSliceRow> = rows.collect();
            let names = rows.iter().flat_map(|row| row.slice_accuracies.keys());
            let slices: BTreeSet<String> = names.cloned().collect();
            ArenaSliceMatrix {
                slices: slices.into_iter().collect(),
                rows,
            }
        });

        Ok(ModelArenaReport {
            reference_model: specs[0].display_model_id(),
            sample_count: items.len(),
            models,
            top_disagreements: disagreements,
            slice_matrix,
        })
    }

    pub fn print_arena_report(report: &ModelArenaReport) {
        let mut table = Table::new([
            Column::left("Model"),
            Column::right("Acc"),
            Column::right("ECE"),
            Column::right("Agree"),
            Column::right("Kappa"),
            Column::right("p"),
            Column::right("Latency"),
        ]);

        for m in &report.models {
            let sig = if m.significant_diff { "*" } else { "" };
            let p_str = match m.mcnemar_p_holm {
                Some(p) => format!("{}{sig}", term::fmt_p_value(p)),
                None => term::DASH.into(),
            };
            let short = m.checkpoint.rsplit('/').next().unwrap_or(&m.checkpoint);
            table.row([
                short.to_string(),
                term::fmt_pct_opt(m.accuracy),
                term::fmt_score_opt(m.ece),
                term::fmt_pct_opt(m.agreement_with_ref),
                term::fmt_score_opt(m.cohens_kappa),
                p_str,
                format!(
                    "{} ({:.2}x)",
                    term::fmt_ms(m.avg_latency_ms),
                    m.speedup_vs_ref
                ),
            ]);
        }

        let best = report
            .models
            .iter()
            .filter_map(|m| m.accuracy.map(|a| (a, &m.checkpoint)))
            .max_by(|a, b| a.0.total_cmp(&b.0));
        let headline = match best {
            Some((acc, ckpt)) => {
                let short = ckpt.rsplit('/').next().unwrap_or(ckpt);
                format!(
                    "Arena ({} models, {} items): best {short} at {}.",
                    report.models.len(),
                    term::fmt_count(report.sample_count as u64),
                    term::fmt_pct(acc)
                )
            }
            None => format!(
                "Arena ({} models, {} items, reference {}).",
                report.models.len(),
                term::fmt_count(report.sample_count as u64),
                report.reference_model
            ),
        };

        let mut rep = Report::status(Verdict::Pass, headline)
            .table(table)
            .note(format!("Reference model: {}.", report.reference_model));

        if !report.top_disagreements.is_empty() {
            for d in report.top_disagreements.iter().take(5) {
                let preds: Vec<String> = d
                    .predictions
                    .iter()
                    .map(|(k, v)| {
                        let short = k.rsplit('/').next().unwrap_or(k);
                        format!("{short}={v}")
                    })
                    .collect();
                rep = rep.note(format!(
                    "Disagreement [{}] (spread {:.2}): {}",
                    d.item_question,
                    d.confidence_spread,
                    preds.join(", ")
                ));
            }
        }
        print!("{}", rep.render(ColorMode::for_stdout()));
    }
}

/// A predicted label, level, or truth value as text, and a set with commas between its labels.
fn label_text(predicted: &Value) -> String {
    match predicted {
        Value::String(label) => label.clone(),
        Value::Array(set) => set.iter().map(label_text).collect::<Vec<_>>().join(","),
        value => value.to_string(),
    }
}

fn round3(v: f64) -> f64 {
    (v * 1e3).round() / 1e3
}

fn round4(v: f64) -> f64 {
    (v * 1e4).round() / 1e4
}

/// One model of the arena. A number that does not apply is `None` (`null`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ModelArenaEntry {
    pub checkpoint: String,
    pub backbone: String,
    pub params: String,
    pub accuracy: Option<f64>,
    pub ece: Option<f64>,
    pub brier_score: Option<f64>,
    /// The time for all items divided by their number, with the weights loaded.
    pub avg_latency_ms: f64,
    /// The time to load the weights and to answer the first item, as in `bench`.
    #[serde(default)]
    pub cold_load_ms: f64,
    pub speedup_vs_ref: f64,
    /// Share of the answers that are the same as the reference's.
    pub agreement_with_ref: Option<f64>,
    /// Cohen's kappa with the reference for each question, averaged over the questions.
    pub cohens_kappa: Option<f64>,
    /// McNemar's statistic with the continuity correction. 0 without a judged answer.
    pub mcnemar_chi2: f64,
    /// McNemar's exact p-value of the difference in accuracy. It takes the answers as independent,
    /// which several answers about one item are not: `experiment` tests whole items. `None` for the
    /// reference itself.
    #[serde(default)]
    pub mcnemar_p: Option<f64>,
    /// `mcnemar_p`, Holm-adjusted over the models that are compared with the reference.
    #[serde(default)]
    pub mcnemar_p_holm: Option<f64>,
    /// Whether `mcnemar_p_holm` is below 0.05.
    pub significant_diff: bool,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ArenaDisagreement {
    pub item_question: String,
    pub confidence_spread: f64,
    pub predictions: BTreeMap<String, String>,
}

/// Each model's accuracy on each slice that has a judged answer.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ArenaSliceMatrix {
    pub slices: Vec<String>,
    pub rows: Vec<ArenaSliceRow>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ModelArenaReport {
    pub reference_model: String,
    pub sample_count: usize,
    pub models: Vec<ModelArenaEntry>,
    pub top_disagreements: Vec<ArenaDisagreement>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slice_matrix: Option<ArenaSliceMatrix>,
}
