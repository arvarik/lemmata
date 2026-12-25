//! Supervised linear probes on a native model's mean-pooled embeddings, one per question.
//!
//! A probe learns one question from labelled examples, with the loss train.py uses for it:
//! softmax regression for choice questions, binary logistic regression for noul (the two-class
//! softmax), and ordinal softmax regression over the levels of a score question (a Gaussian
//! soft-target KL plus the ranked probability score). Base encoders without a classifier
//! (EuroBERT, NeoBERT) score far better through a probe than through zero-shot label words, and
//! every model gains on tasks with many labels. A bundle holds one probe per question.

mod cache;
mod refresh;

pub(crate) use refresh::write_json;
pub use refresh::{
    BUNDLE_FILE, POLICY_FILE, REPORT_FILE, RefreshOptions, RefreshReport, ValMetrics, classifier,
    refresh, val_gate, val_metrics,
};

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use candle_core::{Device, Tensor};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::datasource::DataItem;
use crate::model::{Checkpoint, ChunkStrategy, DecisionAnswer, ModelSpec, Question, QuestionType};

/// File format of this build's probes.
pub const PROBE_KIND: &str = "lemmata-probe-v1";
/// File format of this build's probe bundles.
pub const BUNDLE_KIND: &str = "lemmata-probe-bundle-v1";
/// Weight of a teacher-labelled row, before its confidence (`--teacher-weight`).
pub const DEFAULT_TEACHER_WEIGHT: f64 = 0.7;
/// L2 strengths tried on the held-out fifth of the training data. The large values let a
/// residual probe shrink to the zero-shot logits plus a per-label bias.
const L2_GRID: [f64; 6] = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0];
const ITERATIONS: usize = 1000;
/// Width, in levels, of train.py's Gaussian soft target around a score label.
const SCORE_SIGMA: f64 = 0.65;

fn choice() -> QuestionType {
    QuestionType::Choice
}

fn one() -> f64 {
    1.0
}

/// A fitted probe for one question of one checkpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Probe {
    pub kind: String,
    pub checkpoint: Checkpoint,
    pub question_id: String,
    /// The question's type. Probe files from before noul and score probes are choice probes.
    #[serde(default = "choice")]
    pub qtype: QuestionType,
    /// What the logits score, in order: the choice labels, `false` and `true` for noul, and the
    /// levels `0..k` for score.
    pub labels: Vec<String>,
    /// Per-dimension mean and standard deviation of the training embeddings.
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    /// Row-major `labels × dim` weights, and one bias per label.
    pub weights: Vec<f32>,
    pub bias: Vec<f32>,
    pub l2: f64,
    pub train_samples: usize,
    /// Accuracy on the held-out fifth, with the chosen L2 (weighted by sample weight).
    pub validation_accuracy: f64,
    /// Zero-shot accuracy of the same checkpoint on the same held-out fifth.
    #[serde(default)]
    pub zero_shot_validation_accuracy: f64,
    /// The probe's logits are added to the checkpoint's zero-shot logits for the question, so it
    /// learns a correction instead of replacing the zero-shot head. The fit keeps this when it
    /// beats the plain probe on the held-out fifth.
    #[serde(default)]
    pub residual: bool,
    /// The zero-shot logits are appended to the embedding as extra features, so `mean`, `std`,
    /// and each weight row have one entry per label after the embedding's. With enough data this
    /// learns how far to trust the zero-shot head, which a residual probe cannot rescale.
    #[serde(default)]
    pub stacked: bool,
    /// Portable SHA-256 fingerprint of the base weights + optional PEFT adapter used when fitting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_fingerprint: Option<String>,
    /// Divides the logits before the softmax. `probe refresh` fits it on cal; 1 otherwise.
    #[serde(default = "one")]
    pub temperature: f64,
    /// Held-out loss: log-loss for noul, which chooses the L2 strength and the probe kind by it,
    /// and train.py's loss for score, which chooses by accuracy, then by it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub validation_loss: Option<f64>,
    /// Held-out Brier score of a noul probe.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub validation_brier: Option<f64>,
}

impl Probe {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read probe {}", path.display()))?;
        let probe: Probe = serde_json::from_str(&text)
            .with_context(|| format!("Malformed probe {}", path.display()))?;
        probe.validate(path)?;
        Ok(probe)
    }

    fn validate(&self, path: &Path) -> Result<()> {
        let p = path.display();
        if self.kind != PROBE_KIND {
            bail!(
                "{p} holds a '{}' probe, and this build reads '{PROBE_KIND}'. Refit it with `lemmata probe fit`.",
                self.kind
            );
        }
        if self.labels.is_empty() {
            bail!("Probe {p} has no labels");
        }
        if self.qtype == QuestionType::Noul && self.labels != ["false", "true"] {
            bail!("Noul probe {p} must score the labels false and true");
        }
        if self.mean.is_empty() || self.mean.len() != self.std.len() {
            bail!(
                "Probe {p} has mismatched standardization vectors (mean={}, std={})",
                self.mean.len(),
                self.std.len()
            );
        }
        if self.bias.len() != self.labels.len() {
            bail!(
                "Probe {p} bias length ({}) does not match label count ({})",
                self.bias.len(),
                self.labels.len()
            );
        }
        let expected_weights = self
            .labels
            .len()
            .checked_mul(self.mean.len())
            .ok_or_else(|| anyhow::anyhow!("Probe {p} weight matrix dimensions overflow"))?;
        if self.weights.len() != expected_weights {
            bail!(
                "Probe {p} weight count ({}) does not match labels * dim ({} * {} = {})",
                self.weights.len(),
                self.labels.len(),
                self.mean.len(),
                expected_weights
            );
        }
        if self.residual && self.stacked {
            bail!("Probe {p} cannot be both residual and stacked simultaneously");
        }
        if self.stacked && self.mean.len() <= self.labels.len() {
            bail!(
                "Stacked probe {p} feature dimension ({}) must exceed label count ({})",
                self.mean.len(),
                self.labels.len()
            );
        }
        if self.std.iter().any(|s| !s.is_finite() || *s <= 0.0)
            || self.mean.iter().any(|v| !v.is_finite())
            || self.weights.iter().any(|v| !v.is_finite())
            || self.bias.iter().any(|v| !v.is_finite())
            || !self.l2.is_finite()
            || !(self.temperature.is_finite() && self.temperature > 0.0)
        {
            bail!("Probe {p} contains non-finite or non-positive parameters");
        }
        Ok(())
    }

    /// Whether scoring needs the checkpoint's zero-shot logits.
    pub fn uses_zero_shot(&self) -> bool {
        self.residual || self.stacked
    }

    /// Length of the embedding the probe expects, without stacked zero-shot features.
    pub fn embedding_dim(&self) -> usize {
        self.mean.len() - if self.stacked { self.labels.len() } else { 0 }
    }

    pub fn mode(&self) -> &'static str {
        match (self.residual, self.stacked) {
            (true, _) => "residual",
            (_, true) => "stacked",
            _ => "plain",
        }
    }

    /// One logit per label, in `labels` order. `zero_shot` holds the checkpoint's raw logits for
    /// the question, rounded to 4 decimals as answers report them. A residual probe adds them, and
    /// a stacked probe reads them as features.
    pub fn logits(&self, embedding: &[f32], zero_shot: Option<&[f64]>) -> Vec<f64> {
        let base = zero_shot.filter(|_| self.residual);
        let d = self.mean.len();
        let stacked: Vec<f32> = zero_shot
            .filter(|_| self.stacked)
            .map(|z| z.iter().map(|&v| v as f32).collect())
            .unwrap_or_default();
        let x: Vec<f32> = embedding
            .iter()
            .chain(&stacked)
            .zip(&self.mean)
            .zip(&self.std)
            .map(|((e, m), s)| (e - m) / s)
            .collect();
        self.bias
            .iter()
            .enumerate()
            .map(|(j, b)| {
                let row = &self.weights[j * d..(j + 1) * d];
                f64::from(b + row.iter().zip(&x).map(|(w, v)| w * v).sum::<f32>())
                    + base.map_or(0.0, |z| z[j])
            })
            .collect()
    }
}

/// One probe per question, all reading one model's embeddings (`lemmata probe fit` writes one).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeBundle {
    pub kind: String,
    /// Display id of the model whose embeddings the probes read.
    pub model: String,
    /// Portable fingerprint of its base weights and adapter.
    pub fingerprint: String,
    /// How long text was split into windows for the embeddings.
    pub strategy: ChunkStrategy,
    /// Tokens per window of the embeddings (0 for a bundle read from a single-probe file).
    pub max_len: usize,
    pub probes: BTreeMap<String, Probe>,
    /// Training rows with a human label and with a teacher's label.
    #[serde(default)]
    pub gold_rows: usize,
    #[serde(default)]
    pub teacher_rows: usize,
    /// Items this fit embedded, and items it read from the embedding cache.
    #[serde(skip)]
    pub embedded_new: usize,
    #[serde(skip)]
    pub embedded_cached: usize,
}

impl From<Probe> for ProbeBundle {
    fn from(probe: Probe) -> Self {
        Self {
            kind: BUNDLE_KIND.to_string(),
            model: probe.checkpoint.repo_id().to_string(),
            fingerprint: probe.model_fingerprint.clone().unwrap_or_default(),
            strategy: ChunkStrategy::default(),
            max_len: 0,
            gold_rows: probe.train_samples,
            teacher_rows: 0,
            embedded_new: 0,
            embedded_cached: 0,
            probes: BTreeMap::from([(probe.question_id.clone(), probe)]),
        }
    }
}

impl ProbeBundle {
    /// Read a bundle, or a single-probe file as a bundle of one.
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read probe {}", path.display()))?;
        let value: serde_json::Value = serde_json::from_str(&text)
            .with_context(|| format!("Malformed probe {}", path.display()))?;
        match value.get("kind").and_then(serde_json::Value::as_str) {
            Some(PROBE_KIND) => Ok(Probe::load(path)?.into()),
            Some(BUNDLE_KIND) => {
                let bundle: ProbeBundle = serde_json::from_value(value)
                    .with_context(|| format!("Malformed probe bundle {}", path.display()))?;
                for (qid, probe) in &bundle.probes {
                    probe.validate(path)?;
                    if &probe.question_id != qid {
                        bail!(
                            "{} files the probe for '{}' under '{qid}'",
                            path.display(),
                            probe.question_id
                        );
                    }
                }
                Ok(bundle)
            }
            kind => bail!(
                "{} is a '{}' file, and `--probe` reads '{PROBE_KIND}' and '{BUNDLE_KIND}'. Refit it with `lemmata probe fit`.",
                path.display(),
                kind.unwrap_or("unknown")
            ),
        }
    }
}

/// How `fit_probe_bundle` fits.
#[derive(Debug, Clone)]
pub struct ProbeFitOptions {
    pub strategy: ChunkStrategy,
    /// A teacher-labelled row weighs this times its confidence for the question.
    pub teacher_weight: f64,
    /// Safetensors file of cached embeddings, with a JSON index beside it.
    pub embedding_cache: Option<PathBuf>,
    /// Questions to fit. `None` fits every question that can be probed and skips the others
    /// with a note; a question named here that cannot be probed is an error.
    pub only: Option<Vec<String>>,
}

impl Default for ProbeFitOptions {
    fn default() -> Self {
        Self {
            strategy: ChunkStrategy::default(),
            teacher_weight: DEFAULT_TEACHER_WEIGHT,
            embedding_cache: None,
            only: None,
        }
    }
}

pub use crate::finetune::is_teacher_row;

/// The weight of `item`'s label for `qid` in a probe's loss: 1 for a human (gold) label, and
/// `teacher_weight × metadata.teacher_confidence[qid]` for a teacher's (the confidence counts
/// as 1 when the teacher gave none). train.py weighs rows the same way.
pub fn sample_weight(item: &DataItem, qid: &str, teacher_weight: f64) -> f64 {
    if !is_teacher_row(item) {
        return 1.0;
    }
    let confidence = item
        .metadata
        .get("teacher_confidence")
        .and_then(|c| c.get(qid))
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(1.0);
    teacher_weight * confidence.clamp(0.0, 1.0)
}

/// The choice labels of `q`, in schema order.
pub fn choice_labels(q: &Question) -> Vec<String> {
    match &q.criteria {
        Some(serde_json::Value::Object(map)) => map.keys().cloned().collect(),
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str())
            .map(|s| s.split(':').next().unwrap_or(s).trim().to_string())
            .collect(),
        _ => Vec::new(),
    }
}

/// The labels a probe for `q` scores, in the order of the question's options.
pub fn probe_labels(q: &Question) -> Vec<String> {
    match q.qtype {
        QuestionType::Choice => choice_labels(q),
        QuestionType::Noul => vec!["false".to_string(), "true".to_string()],
        QuestionType::Score => (0..q.render_options().len())
            .map(|i| i.to_string())
            .collect(),
    }
}

/// The index in `labels` of a ground-truth value: the choice label, `true` or `false` for noul,
/// or the level for score.
fn target_index(
    value: &serde_json::Value,
    qtype: QuestionType,
    labels: &[String],
) -> Option<usize> {
    match qtype {
        QuestionType::Choice => {
            let t = value.as_str()?.to_lowercase();
            labels.iter().position(|l| l.to_lowercase() == t)
        }
        QuestionType::Noul => {
            crate::engine::metrics::parse_noul_ground_truth(value).map(usize::from)
        }
        QuestionType::Score => value
            .as_f64()
            .or_else(|| value.as_str()?.trim().parse().ok())
            .filter(|y| y.fract() == 0.0 && *y >= 0.0 && (*y as usize) < labels.len())
            .map(|y| y as usize),
    }
}

/// Whether a zero-shot answer gets label `y` right, as `lemmata test` judges it.
fn zero_shot_correct(ans: &DecisionAnswer, labels: &[String], y: usize) -> bool {
    match ans.qtype {
        QuestionType::Choice => {
            ans.choice.as_deref().map(str::to_lowercase) == Some(labels[y].to_lowercase())
        }
        QuestionType::Noul => ans.noul.is_some_and(|p| (p >= 0.5) == (y == 1)),
        QuestionType::Score => ans.score.is_some_and(|s| (s - y as f64).abs() < 0.5),
    }
}

/// A question's labels and labelled rows `(item index, label index, weight)`, or why it cannot be
/// probed.
type Labelled = (Vec<String>, Vec<(usize, usize, f64)>);

fn labelled_rows(
    items: &[DataItem],
    qid: &str,
    q: &Question,
    questions: usize,
    multi_label_model: bool,
    teacher_weight: f64,
) -> std::result::Result<Labelled, String> {
    if q.qtype == QuestionType::Choice && multi_label_model {
        return Err(
            "the model was fine-tuned multi-label, and probes fit single-label questions".into(),
        );
    }
    let labels = probe_labels(q);
    let mut rows = Vec::new();
    for (i, item) in items.iter().enumerate() {
        let Some(value) = crate::engine::metrics::resolve_ground_truth_for_question(
            item.ground_truth.as_ref(),
            qid,
            q,
            questions,
        ) else {
            continue;
        };
        if q.qtype == QuestionType::Choice && value.is_array() {
            return Err(format!(
                "item '{}' has a list of labels, and multi-label choice questions cannot be probed",
                item.id
            ));
        }
        if let Some(y) = target_index(value, q.qtype, &labels) {
            rows.push((i, y, sample_weight(item, qid, teacher_weight)));
        }
    }
    if rows.len() < 10 {
        return Err(format!(
            "{} labelled items match its labels, and a probe needs at least 10",
            rows.len()
        ));
    }
    if rows.iter().all(|r| r.2 <= 0.0) {
        return Err("every labelled item has weight 0".into());
    }
    Ok((labels, rows))
}

/// Fit a probe for choice question `qid` on labelled `items`, with `ckpt`'s real weights.
pub fn fit_probe(
    ckpt: Checkpoint,
    items: &[DataItem],
    qid: &str,
    q: &Question,
    strategy: ChunkStrategy,
) -> Result<Probe> {
    fit_probe_with_spec(&ModelSpec::from_checkpoint(ckpt), items, qid, q, strategy)
}

/// Fit a probe for question `qid` on labelled `items`, using `spec`'s base weights and optional
/// PEFT adapter.
pub fn fit_probe_with_spec(
    spec: &ModelSpec,
    items: &[DataItem],
    qid: &str,
    q: &Question,
    strategy: ChunkStrategy,
) -> Result<Probe> {
    let questions = BTreeMap::from([(qid.to_string(), q.clone())]);
    let opts = ProbeFitOptions {
        strategy,
        only: Some(vec![qid.to_string()]),
        ..ProbeFitOptions::default()
    };
    let mut bundle = fit_probe_bundle(spec, items, &questions, &opts)?;
    bundle
        .probes
        .remove(qid)
        .ok_or_else(|| anyhow::anyhow!("no probe was fitted for '{qid}'"))
}

/// The model that the cached embeddings came from. Without the record of a download, `fingerprint`
/// covers only the header of the weights, which a retrained model keeps.
fn embedded_by(spec: &ModelSpec, fingerprint: &str) -> String {
    let stamp = crate::model::home::weights_stamp(&spec.base_weights_dir());
    format!("{fingerprint}|{}", stamp.unwrap_or_default())
}

/// Fit one probe per question of `questions` (or of `opts.only`) on labelled `items`, with
/// `spec`'s real weights. Each item is embedded once, or read from `opts.embedding_cache`.
pub fn fit_probe_bundle(
    spec: &ModelSpec,
    items: &[DataItem],
    questions: &BTreeMap<String, Question>,
    opts: &ProbeFitOptions,
) -> Result<ProbeBundle> {
    if !(0.0..=1.0).contains(&opts.teacher_weight) {
        bail!(
            "--teacher-weight must be between 0 and 1, not {}",
            opts.teacher_weight
        );
    }
    if matches!(spec.family, Checkpoint::AutoRoute | Checkpoint::Remote) {
        bail!(
            "A probe reads one model's embeddings. Choose a local checkpoint other than route. A model on a server sends none."
        );
    }
    let multi_label_model = crate::engine::ClassifierConfig::with_model_spec(spec).multi_label;
    let wanted: Vec<&String> = match &opts.only {
        Some(ids) => ids.iter().collect(),
        None => questions.keys().collect(),
    };
    let mut plans: Vec<(&String, &Question, Labelled)> = Vec::new();
    for qid in wanted {
        let q = questions
            .get(qid)
            .ok_or_else(|| anyhow::anyhow!("Question '{qid}' is not in the schema"))?;
        let teacher_weight = opts.teacher_weight;
        match labelled_rows(
            items,
            qid,
            q,
            questions.len(),
            multi_label_model,
            teacher_weight,
        ) {
            Ok(rows) => plans.push((qid, q, rows)),
            Err(reason) if opts.only.is_none() => {
                crate::ui::warn(&format!("No probe for '{qid}': {reason}."));
            }
            Err(reason) => bail!("Cannot fit a probe for '{qid}': {reason}."),
        }
    }
    if plans.is_empty() {
        bail!("No question of the schema can be probed with these items.");
    }

    // Every item labelled for some probed question, embedded once.
    let used: BTreeSet<usize> = plans
        .iter()
        .flat_map(|(_, _, (_, rows))| rows.iter().map(|r| r.0))
        .collect();
    let kept: Vec<DataItem> = used.iter().map(|&i| items[i].clone()).collect();
    let at: HashMap<usize, usize> = used.iter().enumerate().map(|(j, &i)| (i, j)).collect();
    let model = crate::model::native::shared_with_adapter(
        spec.family,
        &spec.base_weights_dir(),
        spec.adapter_dir.as_deref(),
    )?;
    let fingerprint = spec.portable_fingerprint()?;
    let max_len = model.max_len();
    let (embeddings, embedded_new, embedded_cached) = cache::embed(
        opts.embedding_cache.as_deref(),
        &cache::Key {
            fingerprint: &embedded_by(spec, &fingerprint),
            strategy: opts.strategy,
            max_len,
        },
        &kept,
        |item| model.embed(&item.state_text(), opts.strategy),
    )?;

    // Zero-shot logits for every item: the residual and stacked probes' input, and the baseline
    // to beat.
    let probed: BTreeMap<String, Question> = plans
        .iter()
        .map(|(qid, q, _)| ((*qid).clone(), (*q).clone()))
        .collect();
    let zero_shot = crate::engine::LayaClassifier::with_model_spec(spec)
        .with_chunk_strategy(opts.strategy)
        .classify_batch(&kept, &probed)?;

    // Every fit below is independent and reads shared rows, so all of them share rayon's pool.
    let fit = |(qid, q, (labels, rows)): (&String, &Question, Labelled)| {
        let k = labels.len();
        let xs: Vec<Vec<f32>> = rows.iter().map(|r| embeddings[at[&r.0]].clone()).collect();
        let ys: Vec<usize> = rows.iter().map(|r| r.1).collect();
        let w: Vec<f64> = rows.iter().map(|r| r.2).collect();
        let mut zs_logits = Vec::with_capacity(rows.len());
        let mut zs_hit = Vec::with_capacity(rows.len());
        for &(i, y, _) in &rows {
            let ans = zero_shot[at[&i]]
                .1
                .answers
                .get(qid)
                .ok_or_else(|| anyhow::anyhow!("no zero-shot answer for '{qid}'"))?;
            zs_hit.push(zero_shot_correct(ans, &labels, y));
            let logits = ans.logits.as_deref().unwrap_or_default();
            zs_logits.push(logits.iter().map(|&z| z as f32).collect::<Vec<_>>());
        }
        if zs_logits.iter().any(|z| z.len() != k) {
            bail!("zero-shot scoring of '{qid}' did not return one logit per label");
        }
        let stacked_xs: Vec<Vec<f32>> = xs
            .iter()
            .zip(&zs_logits)
            .map(|(x, z)| x.iter().chain(z).copied().collect())
            .collect();
        let t = Targets {
            ys: &ys,
            w: &w,
            k,
            qtype: q.qtype,
        };
        // Keep the best held-out score. On ties, prefer the residual probe, which stays closest
        // to zero-shot, then the stacked one.
        let (fit, residual, stacked) = [
            (&xs, Some(&zs_logits[..]), true, false),
            (&stacked_xs, None, false, true),
            (&xs, None, false, false),
        ]
        .into_par_iter()
        .map(|(xs, base, residual, stacked)| Ok((fit_features(xs, &t, base)?, residual, stacked)))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .reduce(|best, c| {
            if c.0.validation.score > best.0.validation.score {
                c
            } else {
                best
            }
        })
        .expect("three candidates");

        let (_, valid) = stratified_train_valid_split(&ys, k);
        let valid_weight: f64 = valid.iter().map(|&i| w[i]).sum();
        let zs_correct: f64 = valid.iter().filter(|&&i| zs_hit[i]).map(|&i| w[i]).sum();
        Ok(Probe {
            kind: PROBE_KIND.to_string(),
            checkpoint: spec.family,
            question_id: qid.clone(),
            qtype: q.qtype,
            labels,
            mean: fit.mean,
            std: fit.std,
            weights: fit.weights,
            bias: fit.bias,
            l2: fit.l2,
            train_samples: ys.len(),
            validation_accuracy: fit.validation.accuracy,
            zero_shot_validation_accuracy: zs_correct / valid_weight.max(1e-12),
            residual,
            stacked,
            model_fingerprint: Some(fingerprint.clone()),
            temperature: 1.0,
            validation_loss: fit.validation.loss,
            validation_brier: fit.validation.brier,
        })
    };
    let fits: Vec<Result<Probe>> = plans.into_par_iter().map(fit).collect();
    let mut probes = BTreeMap::new();
    for probe in fits {
        let probe = probe?;
        probes.insert(probe.question_id.clone(), probe);
    }
    let teacher_rows = kept.iter().filter(|it| is_teacher_row(it)).count();
    Ok(ProbeBundle {
        kind: BUNDLE_KIND.to_string(),
        model: spec.display_model_id(),
        fingerprint,
        strategy: opts.strategy,
        max_len,
        probes,
        gold_rows: kept.len() - teacher_rows,
        teacher_rows,
        embedded_new,
        embedded_cached,
    })
}

/// The labels a probe fits, with their weights and the loss that fits them.
struct Targets<'a> {
    ys: &'a [usize],
    w: &'a [f64],
    k: usize,
    qtype: QuestionType,
}

/// How a fit did on the held-out fifth, weighted by sample weight.
#[derive(Debug)]
struct Validation {
    accuracy: f64,
    /// Log-loss (noul) or train.py's score loss (score).
    loss: Option<f64>,
    /// Brier score (noul).
    brier: Option<f64>,
    /// What chooses the L2 strength and the probe kind, compared in order, higher being better:
    /// accuracy for choice; log-loss, then Brier, for noul (negated); accuracy, then the loss, for
    /// score. On a small held-out fifth, score loss alone picks the strongest L2, whose flat
    /// distributions put the mean level between levels.
    score: (f64, f64),
}

struct FeatureFit {
    mean: Vec<f32>,
    std: Vec<f32>,
    weights: Vec<f32>,
    bias: Vec<f32>,
    l2: f64,
    validation: Validation,
}

/// Deterministic per-class stratified 80/20 split so class-sorted or round-robin datasets
/// never starve `train` or `valid` of an entire class.
fn stratified_train_valid_split(ys: &[usize], k: usize) -> (Vec<usize>, Vec<usize>) {
    let mut by_class: Vec<Vec<usize>> = vec![Vec::new(); k.max(1)];
    for (idx, &y) in ys.iter().enumerate() {
        if let Some(bucket) = by_class.get_mut(y) {
            bucket.push(idx);
        }
    }
    let mut is_valid = vec![false; ys.len()];
    for indices in &by_class {
        let m = indices.len();
        if m >= 5 {
            for (pos, &idx) in indices.iter().enumerate() {
                if pos % 5 == 4 {
                    is_valid[idx] = true;
                }
            }
        } else if m >= 2 {
            is_valid[indices[m - 1]] = true;
        }
    }
    // Fallback if every class was a singleton (e.g. extreme K with 1 example per class).
    if !is_valid.iter().any(|&v| v) && ys.len() >= 5 {
        for (i, flag) in is_valid.iter_mut().enumerate() {
            if i % 5 == 4 {
                *flag = true;
            }
        }
    }
    let mut train = Vec::new();
    let mut valid = Vec::new();
    for (i, &v) in is_valid.iter().enumerate() {
        if v {
            valid.push(i);
        } else {
            train.push(i);
        }
    }
    (train, valid)
}

fn compute_standardization(xs: &[Vec<f32>], subset: &[usize]) -> (Vec<f32>, Vec<f32>) {
    let d = xs[0].len();
    let denom = subset.len().max(1) as f32;
    let mut mean = vec![0f32; d];
    for &idx in subset {
        for (m, v) in mean.iter_mut().zip(&xs[idx]) {
            *m += v / denom;
        }
    }
    let mut var = vec![0f32; d];
    for &idx in subset {
        for ((s, v), m) in var.iter_mut().zip(&xs[idx]).zip(&mean) {
            *s += (v - m).powi(2) / denom;
        }
    }
    let std: Vec<f32> = var.into_iter().map(|v| v.sqrt() + 1e-6).collect();
    (mean, std)
}

fn standardize_rows(xs: &[Vec<f32>], mean: &[f32], std: &[f32]) -> Vec<Vec<f32>> {
    xs.iter()
        .map(|x| {
            x.iter()
                .zip(mean)
                .zip(std)
                .map(|((v, m), s)| (v - m) / s)
                .collect()
        })
        .collect()
}

/// Standardize `xs` on `train` only when selecting L2 on the stratified held-out fifth, then
/// recompute standardization and refit on all items with that L2.
/// `base` holds per-item logits that the model's output is added to (a residual probe).
fn fit_features(xs: &[Vec<f32>], t: &Targets, base: Option<&[Vec<f32>]>) -> Result<FeatureFit> {
    let n = xs.len();
    let (train, valid) = stratified_train_valid_split(t.ys, t.k);
    let (cv_mean, cv_std) = compute_standardization(xs, &train);
    let cv_rows = standardize_rows(xs, &cv_mean, &cv_std);

    let mut best: Option<(Validation, f64)> = None;
    for (l2, (w, b)) in L2_GRID
        .into_iter()
        .zip(fit_linear(&cv_rows, t, &train, &L2_GRID, base)?)
    {
        let v = validate(&cv_rows, t, &valid, &w, &b, base);
        // On ties, prefer the stronger penalty.
        if best.as_ref().is_none_or(|(bv, _)| v.score >= bv.score) {
            best = Some((v, l2));
        }
    }
    let (validation, l2) = best.expect("L2_GRID is not empty");
    let all: Vec<usize> = (0..n).collect();
    let (mean, std) = compute_standardization(xs, &all);
    let full_rows = standardize_rows(xs, &mean, &std);
    let (weights, bias) = fit_linear(&full_rows, t, &all, &[l2], base)?.remove(0);
    Ok(FeatureFit {
        mean,
        std,
        weights,
        bias,
        l2,
        validation,
    })
}

/// Weighted accuracy, loss, and Brier score on the rows `valid`.
fn validate(
    rows: &[Vec<f32>],
    t: &Targets,
    valid: &[usize],
    w: &[f32],
    b: &[f32],
    base: Option<&[Vec<f32>]>,
) -> Validation {
    let d = rows[0].len();
    let (mut total, mut hits, mut loss, mut brier) = (0.0, 0.0, 0.0, 0.0);
    for &i in valid {
        let mut z = linear(w, b, &rows[i], d);
        if let Some(base) = base {
            for (zj, bj) in z.iter_mut().zip(&base[i]) {
                *zj += bj;
            }
        }
        let y = t.ys[i];
        let p: Vec<f64> = log_softmax(&z).into_iter().map(f64::exp).collect();
        let hit = match t.qtype {
            QuestionType::Score => (expected_level(&p) - y as f64).abs() < 0.5,
            _ => argmax(&z) == y,
        };
        let wi = t.w[i];
        total += wi;
        hits += wi * f64::from(u8::from(hit));
        loss += wi * row_loss(&z, y, t.qtype).0;
        brier += wi
            * p.iter()
                .enumerate()
                .map(|(j, pj)| (pj - f64::from(u8::from(j == y))).powi(2))
                .sum::<f64>();
    }
    let total = total.max(1e-12);
    let (accuracy, loss, brier) = (hits / total, loss / total, brier / total);
    match t.qtype {
        QuestionType::Choice => Validation {
            accuracy,
            loss: None,
            brier: None,
            score: (accuracy, 0.0),
        },
        QuestionType::Noul => Validation {
            accuracy,
            loss: Some(loss),
            brier: Some(brier),
            score: (-loss, -brier),
        },
        QuestionType::Score => Validation {
            accuracy,
            loss: Some(loss),
            brier: None,
            score: (accuracy, -loss),
        },
    }
}

fn linear(w: &[f32], b: &[f32], x: &[f32], d: usize) -> Vec<f32> {
    b.iter()
        .enumerate()
        .map(|(j, bj)| {
            bj + w[j * d..(j + 1) * d]
                .iter()
                .zip(x)
                .map(|(a, v)| a * v)
                .sum::<f32>()
        })
        .collect()
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i)
}

fn log_softmax(z: &[f32]) -> Vec<f64> {
    let max = z.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = max
        + z.iter()
            .map(|&v| (f64::from(v) - max).exp())
            .sum::<f64>()
            .ln();
    z.iter().map(|&v| f64::from(v) - lse).collect()
}

/// The mean level `Σ j·p_j` of a score question's probabilities, as `classify` reports it.
fn expected_level(p: &[f64]) -> f64 {
    p.iter().enumerate().map(|(j, pj)| j as f64 * pj).sum()
}

/// One row's loss for label `y` and its gradient in the logits `z`, as train.py's
/// `compute_example_loss` defines it: cross-entropy for choice and noul (two-class
/// cross-entropy is binary logistic regression), and for score `0.5 · KL(q ‖ p) + 0.5 · RPS`
/// with `q` a Gaussian soft target around `y` and RPS the squared gap of the cumulative
/// probabilities.
fn row_loss(z: &[f32], y: usize, qtype: QuestionType) -> (f64, Vec<f64>) {
    let log_p = log_softmax(z);
    let p: Vec<f64> = log_p.iter().map(|v| v.exp()).collect();
    if qtype != QuestionType::Score {
        let grad = p
            .iter()
            .enumerate()
            .map(|(j, pj)| pj - f64::from(u8::from(j == y)))
            .collect();
        return (-log_p[y], grad);
    }
    let k = p.len();
    let target = log_softmax(
        &(0..k)
            .map(|j| (-((j as f64 - y as f64).powi(2)) / (2.0 * SCORE_SIGMA * SCORE_SIGMA)) as f32)
            .collect::<Vec<_>>(),
    );
    let kl: f64 = target
        .iter()
        .zip(&log_p)
        .map(|(lq, lp)| lq.exp() * (lq - lp))
        .sum();
    // r_j = 2 (C_j - T_j) for the cumulative probabilities C_j, j < k - 1, and the step T_j.
    let (mut cdf, mut rps) = (0.0, 0.0);
    let mut r = vec![0.0; k];
    for j in 0..k - 1 {
        cdf += p[j];
        let gap = cdf - f64::from(u8::from(j >= y));
        rps += gap * gap;
        r[j] = 2.0 * gap;
    }
    // ∂RPS/∂p_m = Σ_{j ≥ m} r_j, then through the softmax: p_m (g_m - Σ p g).
    let mut g = r;
    for m in (0..k.saturating_sub(1)).rev() {
        g[m] += g[m + 1];
    }
    let pg: f64 = p.iter().zip(&g).map(|(a, b)| a * b).sum();
    let grad = (0..k)
        .map(|j| 0.5 * (p[j] - target[j].exp()) + 0.5 * p[j] * (g[j] - pg))
        .collect();
    (0.5 * kl + 0.5 * rps, grad)
}

/// Full-batch gradient descent on the weighted mean loss plus `l2 · |W|²`. The first step is
/// `1 / (L / 2 + l2)`, with `L` the largest eigenvalue of the weighted `XᵀX` (power iteration),
/// which keeps cross-entropy's convex descent stable for any feature scale. A step that would
/// raise the objective is halved instead: train.py's score loss curves more than cross-entropy.
/// The result has the weights and the bias for each strength of `grid`.
fn fit_linear(
    rows: &[Vec<f32>],
    t: &Targets,
    subset: &[usize],
    grid: &[f64],
    base: Option<&[Vec<f32>]>,
) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
    use candle_core::DType::F32;
    let dev = Device::Cpu;
    let (n, d, k) = (subset.len(), rows[0].len(), t.k);
    let total: f64 = subset.iter().map(|&i| t.w[i]).sum();
    if total <= 0.0 {
        bail!("no training row has a positive weight");
    }
    let share: Vec<f64> = subset.iter().map(|&i| t.w[i] / total).collect();
    let flat: Vec<f32> = subset
        .iter()
        .flat_map(|&i| rows[i].iter().copied())
        .collect();
    let x = Tensor::from_vec(flat, (n, d), &dev)?;
    let xt = x.t()?.contiguous()?;
    let offset: Vec<f32> = match base {
        Some(base) => subset
            .iter()
            .flat_map(|&i| base[i].iter().copied())
            .collect(),
        None => vec![0.0; n * k],
    };
    let offset = Tensor::from_vec(offset, (n, k), &dev)?;
    let share_col = Tensor::from_vec(
        share.iter().map(|&s| s as f32).collect::<Vec<_>>(),
        (n, 1),
        &dev,
    )?;

    let mut v = Tensor::ones((d, 1), F32, &dev)?;
    let mut eig = 1.0f32;
    for _ in 0..30 {
        let next = xt.matmul(&x.matmul(&v)?.broadcast_mul(&share_col)?)?;
        eig = next.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
        v = (next / f64::from(eig.max(1e-12)))?;
    }
    let same = |a: &Tensor, b: &Tensor| -> Result<bool> {
        Ok(a.flatten_all()?.to_vec1::<f32>()? == b.flatten_all()?.to_vec1::<f32>()?)
    };
    let descend = |&l2: &f64| -> Result<(Vec<f32>, Vec<f32>)> {
        let mut lr = 1.0 / (f64::from(eig) / 2.0 + l2);

        // The objective at (w, b), and its gradients in w and b.
        let objective = |w: &Tensor, b: &Tensor| -> Result<(f64, Tensor, Tensor)> {
            let z = (x.matmul(w)?.broadcast_add(b)? + &offset)?.to_vec2::<f32>()?;
            let mut loss = 0.0;
            let mut g = Vec::with_capacity(n * k);
            for (r, zr) in z.iter().enumerate() {
                let (l, grad) = row_loss(zr, t.ys[subset[r]], t.qtype);
                loss += share[r] * l;
                g.extend(grad.iter().map(|gj| (share[r] * gj) as f32));
            }
            let g = Tensor::from_vec(g, (n, k), &dev)?;
            let penalty = l2 * f64::from(w.sqr()?.sum_all()?.to_scalar::<f32>()?);
            let gw = (xt.matmul(&g)? + (w * (2.0 * l2))?)?;
            Ok((loss + penalty, gw, g.sum(0)?))
        };
        let mut w = Tensor::zeros((d, k), F32, &dev)?;
        let mut b = Tensor::zeros(k, F32, &dev)?;
        let (mut obj, mut gw, mut gb) = objective(&w, &b)?;
        for _ in 0..ITERATIONS {
            let w_next = (&w - (&gw * lr)?)?;
            let b_next = (&b - (&gb * lr)?)?;
            let (o, gw_next, gb_next) = objective(&w_next, &b_next)?;
            // A step that changes nothing: the ones after it are the same step.
            if o == obj && same(&w, &w_next)? && same(&b, &b_next)? {
                break;
            }
            if o <= obj {
                (w, b, obj, gw, gb) = (w_next, b_next, o, gw_next, gb_next);
            } else {
                lr /= 2.0;
            }
        }
        // Store `labels × dim`, so each label's weights are one contiguous row.
        let weights = w.t()?.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
        Ok((weights, b.to_vec1::<f32>()?))
    };
    grid.par_iter().map(descend).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    // `--embedding-cache` gave the embeddings of the old weights after a retrain in place.
    #[test]
    fn replaced_weights_do_not_use_the_cached_embeddings_of_the_old_ones() {
        let dir = std::env::temp_dir().join(format!("lemmata_embedded_by_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let spec = ModelSpec {
            family: Checkpoint::English,
            model_dir: Some(dir.clone()),
            adapter_dir: None,
            remote: None,
        };
        let install = |value: f32, minutes: u64| {
            let path = dir.join("model.safetensors");
            let tensor = candle_core::Tensor::new(&[value], &candle_core::Device::Cpu).unwrap();
            candle_core::safetensors::save(&HashMap::from([("x", tensor)]), &path).unwrap();
            let time = std::time::UNIX_EPOCH + std::time::Duration::from_secs(60 * minutes);
            let file = std::fs::File::options().append(true).open(&path).unwrap();
            file.set_modified(time).unwrap();
            let fingerprint = spec.portable_fingerprint().unwrap();
            (embedded_by(&spec, &fingerprint), fingerprint)
        };
        let (old, new) = (install(1.0, 1), install(2.0, 2));
        assert_eq!(old.1, new.1, "both have one header");
        assert_ne!(old.0, new.0);
        assert_eq!(install(2.0, 2).0, new.0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Equal weights for `ys`.
    fn ones(ys: &[usize]) -> Vec<f64> {
        vec![1.0; ys.len()]
    }

    /// Deterministic noise in [-0.5, 0.5).
    fn noise(i: usize) -> f32 {
        ((i * 37 + 11) % 23) as f32 / 23.0 - 0.5
    }

    fn toy_probe() -> Probe {
        Probe {
            kind: PROBE_KIND.to_string(),
            checkpoint: Checkpoint::English,
            question_id: "q".to_string(),
            qtype: QuestionType::Choice,
            labels: vec!["a".to_string(), "b".to_string()],
            mean: vec![0.0; 3],
            std: vec![1.0; 3],
            weights: vec![0.5, -1.0, 0.25, -0.5, 1.0, 0.0],
            bias: vec![0.1, -0.1],
            l2: 0.1,
            train_samples: 10,
            validation_accuracy: 0.9,
            zero_shot_validation_accuracy: 0.5,
            residual: false,
            stacked: false,
            model_fingerprint: None,
            temperature: 1.0,
            validation_loss: None,
            validation_brier: None,
        }
    }

    #[test]
    fn softmax_regression_separates_shifted_clusters() {
        // Two labels whose embeddings differ only in the first dimension.
        let rows: Vec<Vec<f32>> = (0..40)
            .map(|i| {
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                vec![sign + (i as f32 * 0.01), 0.3, -0.2]
            })
            .collect();
        let ys: Vec<usize> = (0..40).map(|i| i % 2).collect();
        let w = ones(&ys);
        let t = Targets {
            ys: &ys,
            w: &w,
            k: 2,
            qtype: QuestionType::Choice,
        };
        let all: Vec<usize> = (0..40).collect();
        let (w, b) = fit_linear(&rows, &t, &all, &[1e-3], None)
            .unwrap()
            .remove(0);
        let correct = all
            .iter()
            .filter(|&&i| argmax(&linear(&w, &b, &rows[i], 3)) == ys[i])
            .count();
        assert_eq!(correct, 40);
    }

    #[test]
    fn stacked_probe_reads_zero_shot_logits_after_the_embedding() {
        // One embedding dimension, then one feature per label. Each label's weight picks its own
        // zero-shot logit, so the probe's logits equal the zero-shot logits.
        let probe = Probe {
            weights: vec![0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            bias: vec![0.0; 2],
            stacked: true,
            ..toy_probe()
        };
        assert_eq!(probe.embedding_dim(), 1);
        assert_eq!(probe.logits(&[5.0], Some(&[0.25, -1.0])), [0.25, -1.0]);
    }

    #[test]
    fn residual_fit_keeps_correct_zero_shot_logits() {
        // The zero-shot logits already name the label, and the embedding is noise.
        let ys: Vec<usize> = (0..60).map(|i| i % 3).collect();
        let xs: Vec<Vec<f32>> = (0..60)
            .map(|i| vec![((i * 37) % 11) as f32, ((i * 17) % 7) as f32])
            .collect();
        let base: Vec<Vec<f32>> = ys
            .iter()
            .map(|&y| (0..3).map(|j| if j == y { 2.0 } else { 0.0 }).collect())
            .collect();
        let w = ones(&ys);
        let t = Targets {
            ys: &ys,
            w: &w,
            k: 3,
            qtype: QuestionType::Choice,
        };
        let fit = fit_features(&xs, &t, Some(&base)).unwrap();
        assert_eq!(fit.validation.accuracy, 1.0);
    }

    #[test]
    fn stratified_split_handles_five_class_round_robin_and_sorted_labels() {
        // Previously `i % 5 == 4` put 100% of class 4 into valid and 0% into train!
        for ys in [
            (0..50).map(|i| i % 5).collect::<Vec<usize>>(),
            (0..50).map(|i| i / 10).collect(),
        ] {
            let xs: Vec<Vec<f32>> = ys
                .iter()
                .map(|&y| (0..5).map(|j| if j == y { 3.0 } else { 0.0 }).collect())
                .collect();
            let w = ones(&ys);
            let t = Targets {
                ys: &ys,
                w: &w,
                k: 5,
                qtype: QuestionType::Choice,
            };
            assert_eq!(
                fit_features(&xs, &t, None).unwrap().validation.accuracy,
                1.0
            );
        }
    }

    #[test]
    fn probe_load_rejects_malformed_dimensions() {
        let path = std::env::temp_dir().join(format!("bad_probe_{}.json", std::process::id()));
        let bad = Probe {
            labels: vec!["a".into(), "b".into(), "c".into()],
            mean: vec![0.0; 2],
            std: vec![1.0; 2],
            weights: vec![0.0; 6],
            bias: vec![0.0; 3],
            stacked: true, // invalid: mean.len() == 2 <= labels.len() == 3
            ..toy_probe()
        };
        std::fs::write(&path, serde_json::to_string(&bad).unwrap()).unwrap();
        assert!(Probe::load(&path).is_err());
        assert!(ProbeBundle::load(&path).is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn noul_and_score_losses_have_the_gradients_they_claim() {
        // Central differences of train.py's losses against the analytic gradient.
        let z = [0.3f32, -1.2, 0.8, 0.1];
        for (qtype, y) in [
            (QuestionType::Score, 0),
            (QuestionType::Score, 2),
            (QuestionType::Score, 3),
            (QuestionType::Choice, 1),
        ] {
            let (_, grad) = row_loss(&z, y, qtype);
            for j in 0..z.len() {
                let h = 1e-3f32;
                let (mut up, mut down) = (z, z);
                up[j] += h;
                down[j] -= h;
                let numeric = (row_loss(&up, y, qtype).0 - row_loss(&down, y, qtype).0)
                    / (2.0 * f64::from(h));
                assert!(
                    (numeric - grad[j]).abs() < 1e-3,
                    "{qtype:?} y={y} j={j}: numeric {numeric}, analytic {}",
                    grad[j]
                );
            }
        }
        // Noul is the two-class case: the loss is the log-loss of the true side.
        let (loss, _) = row_loss(&[0.0, 0.0], 1, QuestionType::Noul);
        assert!((loss - 2f64.ln()).abs() < 1e-9);
    }

    #[test]
    fn noul_and_score_probes_beat_chance() {
        // Noul: the truth is the sign of the first dimension, under noise.
        let ys: Vec<usize> = (0..60).map(|i| i % 2).collect();
        let xs: Vec<Vec<f32>> = ys
            .iter()
            .enumerate()
            .map(|(i, &y)| vec![if y == 1 { 1.0 } else { -1.0 } + noise(i), noise(i + 1)])
            .collect();
        let w = ones(&ys);
        let t = Targets {
            ys: &ys,
            w: &w,
            k: 2,
            qtype: QuestionType::Noul,
        };
        let noul = fit_features(&xs, &t, None).unwrap().validation;
        assert!(noul.accuracy > 0.9, "noul accuracy {}", noul.accuracy);
        // Chance: log-loss ln 2 and Brier 0.5 for p = 0.5.
        assert!(noul.loss.unwrap() < 0.5 * 2f64.ln(), "{noul:?}");
        assert!(noul.brier.unwrap() < 0.25, "{noul:?}");

        // Score: four levels along the first dimension.
        let ys: Vec<usize> = (0..80).map(|i| i % 4).collect();
        let xs: Vec<Vec<f32>> = ys
            .iter()
            .enumerate()
            .map(|(i, &y)| vec![y as f32 + 0.6 * noise(i), noise(i + 3)])
            .collect();
        let w = ones(&ys);
        let t = Targets {
            ys: &ys,
            w: &w,
            k: 4,
            qtype: QuestionType::Score,
        };
        let score = fit_features(&xs, &t, None).unwrap().validation;
        // Chance: 1 in 4 levels, and the loss of uniform predictions.
        let uniform = ys
            .iter()
            .map(|&y| row_loss(&[0.0; 4], y, QuestionType::Score).0)
            .sum::<f64>()
            / ys.len() as f64;
        assert!(score.accuracy > 0.75, "score accuracy {}", score.accuracy);
        assert!(
            score.loss.unwrap() < 0.5 * uniform,
            "{score:?} vs {uniform}"
        );
    }

    #[test]
    fn teacher_rows_weigh_teacher_weight_times_confidence() {
        let mut teacher = DataItem::new("t", serde_json::json!("text"), "test");
        teacher.metadata = serde_json::from_value(serde_json::json!({
            "label_source": "teacher:anthropic:claude",
            "teacher_confidence": {"q": 0.5}
        }))
        .unwrap();
        assert!((sample_weight(&teacher, "q", 0.7) - 0.35).abs() < 1e-12);
        // No confidence for the question: the teacher weight alone.
        assert!((sample_weight(&teacher, "other", 0.7) - 0.7).abs() < 1e-12);
        let mut gold = DataItem::new("g", serde_json::json!("text"), "test");
        assert_eq!(sample_weight(&gold, "q", 0.7), 1.0);
        gold.metadata
            .insert("label_source".into(), serde_json::json!("gold"));
        assert_eq!(sample_weight(&gold, "q", 0.7), 1.0);
        assert!(is_teacher_row(&teacher) && !is_teacher_row(&gold));

        // The weights reach the loss: weight-0 rows with flipped labels change nothing.
        let ys: Vec<usize> = (0..80).map(|i| i % 2).collect();
        let xs: Vec<Vec<f32>> = (0..80)
            .map(|i| vec![if i % 2 == 1 { 1.0 } else { -1.0 } + 0.3 * noise(i)])
            .collect();
        let flipped: Vec<usize> = ys
            .iter()
            .enumerate()
            .map(|(i, &y)| if i % 4 < 2 { 1 - y } else { y })
            .collect();
        let w: Vec<f64> = (0..80).map(|i| if i % 4 < 2 { 0.0 } else { 1.0 }).collect();
        let t = Targets {
            ys: &flipped,
            w: &w,
            k: 2,
            qtype: QuestionType::Choice,
        };
        let fit = fit_features(&xs, &t, None).unwrap();
        assert_eq!(fit.validation.accuracy, 1.0);
        let all: Vec<usize> = (0..80).collect();
        let correct = all
            .iter()
            .filter(|&&i| {
                argmax(&linear(
                    &fit.weights,
                    &fit.bias,
                    &standardize_rows(&xs[i..=i], &fit.mean, &fit.std)[0],
                    1,
                )) == ys[i]
            })
            .count();
        assert_eq!(correct, 80);
    }

    #[test]
    fn a_v1_probe_file_loads_as_a_one_question_bundle_that_scores_the_same() {
        // A probe file as lemmata 0.1.3 wrote it: no qtype, temperature, or validation loss.
        let v1 = serde_json::json!({
            "kind": "lemmata-probe-v1",
            "checkpoint": "convaiinnovations/laya",
            "question_id": "q",
            "labels": ["a", "b"],
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
            "weights": [0.5, -1.0, 0.25, -0.5, 1.0, 0.0],
            "bias": [0.1, -0.1],
            "l2": 0.1,
            "train_samples": 10,
            "validation_accuracy": 0.9,
            "zero_shot_validation_accuracy": 0.5,
            "residual": false,
            "stacked": false
        });
        let path = std::env::temp_dir().join(format!("v1_probe_{}.json", std::process::id()));
        std::fs::write(&path, v1.to_string()).unwrap();
        let single = Probe::load(&path).unwrap();
        let bundle = ProbeBundle::load(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(bundle.probes.len(), 1);
        let probe = &bundle.probes["q"];
        assert_eq!(probe.qtype, QuestionType::Choice);
        assert_eq!(probe.temperature, 1.0);
        let x = [0.3, -2.0, 1.5];
        assert_eq!(probe.logits(&x, None), single.logits(&x, None));
        assert_eq!(single.logits(&x, None), toy_probe().logits(&x, None));
    }

    #[test]
    fn a_multi_label_choice_question_is_refused_with_a_reason() {
        let questions = BTreeMap::from([(
            "topics".to_string(),
            Question::new_choice("Topics", vec!["billing".into(), "technical".into()]),
        )]);
        let items: Vec<DataItem> = (0..12)
            .map(|i| {
                let mut item = DataItem::new(format!("i{i}"), serde_json::json!("text"), "t");
                item.ground_truth = Some(BTreeMap::from([(
                    "topics".to_string(),
                    serde_json::json!(["billing", "technical"]),
                )]));
                item
            })
            .collect();
        let opts = ProbeFitOptions {
            only: Some(vec!["topics".into()]),
            ..ProbeFitOptions::default()
        };
        let spec = ModelSpec::from_checkpoint(Checkpoint::English);
        let err = fit_probe_bundle(&spec, &items, &questions, &opts)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("multi-label choice questions cannot be probed"),
            "{err}"
        );
    }

    #[test]
    fn a_text_row_keeps_its_metadata_out_of_its_text() {
        // `{"id", "text", "metadata"}` without "state": the reader must not embed the teacher's
        // labels as text, and the row must weigh as a teacher row.
        let path =
            std::env::temp_dir().join(format!("lemmata_misread_{}.jsonl", std::process::id()));
        let row = serde_json::json!({
            "id": "t1",
            "text": "refund please",
            "ground_truth": {"topic": "billing"},
            "metadata": {"label_source": "teacher:mock:x", "teacher_confidence": {"topic": 0.5}}
        });
        std::fs::write(&path, format!("{row}\n")).unwrap();
        let items =
            crate::datasource::DataSource::read_items(&crate::datasource::FileSource::new(&path))
                .unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(
            items[0].state.get("metadata").is_none(),
            "{:?}",
            items[0].state
        );
        assert!((sample_weight(&items[0], "topic", 0.7) - 0.35).abs() < 1e-12);
    }

    #[test]
    fn a_bundle_round_trips_through_its_file() {
        let noul = Probe {
            question_id: "n".into(),
            qtype: QuestionType::Noul,
            labels: vec!["false".into(), "true".into()],
            temperature: 1.7,
            validation_loss: Some(0.3),
            validation_brier: Some(0.1),
            ..toy_probe()
        };
        let score = Probe {
            question_id: "s".into(),
            qtype: QuestionType::Score,
            labels: vec!["0".into(), "1".into(), "2".into()],
            weights: vec![0.0; 9],
            bias: vec![0.0; 3],
            ..toy_probe()
        };
        let bundle = ProbeBundle {
            kind: BUNDLE_KIND.into(),
            model: "convaiinnovations/laya".into(),
            fingerprint: "ab".repeat(32),
            strategy: ChunkStrategy::HeadTail,
            max_len: 512,
            probes: [toy_probe(), noul, score]
                .into_iter()
                .map(|p| (p.question_id.clone(), p))
                .collect(),
            gold_rows: 20,
            teacher_rows: 5,
            embedded_new: 0,
            embedded_cached: 0,
        };
        let path = std::env::temp_dir().join(format!("bundle_{}.json", std::process::id()));
        std::fs::write(&path, serde_json::to_string(&bundle).unwrap()).unwrap();
        let back = ProbeBundle::load(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(
            serde_json::to_value(&back).unwrap(),
            serde_json::to_value(&bundle).unwrap()
        );
        assert_eq!(back.probes["n"].temperature, 1.7);
        assert_eq!(back.probes["s"].qtype, QuestionType::Score);
    }
}
