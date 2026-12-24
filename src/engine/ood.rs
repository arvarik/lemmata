//! Out-of-distribution (OOD) detection: does a text look like the items a profile was fitted on?
//!
//! Two signals come from the frozen model: the free energy of one question's logits, and the
//! distance of the text's embedding to the nearest class of the fitted items. A text's score is the
//! larger of the two, each in standard deviations above its in-distribution mean, so either signal
//! can flag a text and neither can cancel the other. The threshold is a quantile of the scores that
//! the fitted items get from fits that left out their whole group, which is why `--fpr` also holds
//! for new items.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::datasource::DataItem;
use crate::engine::attest::GuardAction;
use crate::engine::cache::write_output;
use crate::engine::classifier::LayaClassifier;
use crate::engine::conformal::group_quantile;
use crate::engine::dataset::DeterministicRng;
use crate::engine::eval::cluster_key;
use crate::engine::metrics::{
    fnv1a64, parse_noul_ground_truth, parse_score_ground_truth, resolve_ground_truth_for_question,
};
use crate::engine::probe::probe_labels;
use crate::model::{Checkpoint, DecisionResult, ModelSpec, Question, QuestionType, native};

/// The file format. Profiles whose distance read hashed words have no `kind`.
pub const PROFILE_KIND: &str = "lemmata-ood-v2";
/// Folds of the held-out scores. Up to this many groups of items, each fold leaves out one group.
const FOLDS: usize = 20;
/// Items that shape the covariance. With 256 of 800 items, the Laya checkpoints told foreign text
/// apart as well as with 512, and a profile stays at a few MB.
const COVARIANCE_ITEMS: usize = 256;

/// Mean and standard deviation of a signal over the in-distribution items.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Scale {
    pub mean: f64,
    pub std: f64,
}

impl Scale {
    fn of(values: &[f64]) -> Self {
        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
        Self {
            mean,
            std: variance.sqrt().max(1e-6),
        }
    }

    fn z(&self, value: f64) -> f64 {
        (value - self.mean) / self.std
    }
}

/// A class of the in-distribution items.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Centroid {
    /// The mean of the class's embeddings, scaled to length 1.
    pub at: Vec<f32>,
    /// `W at`, for [`EmbeddingSpace::nearest`].
    mapped: Vec<f32>,
}

/// Where the in-distribution embeddings lie: a centroid per class, and one covariance `Σ` for how
/// all items spread around their centroids.
///
/// There are fewer items than embedding dimensions, so the sample covariance has no inverse. `Σ` is
/// shrunk towards a multiple of the identity, by the amount that Ledoit and Wolf (2004) estimate
/// from the items. `map` holds the `W` of `Σ⁻¹ = (I - WᵀW) / ridge`, one row per item, in place of
/// the inverse.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingSpace {
    pub centroids: BTreeMap<String, Centroid>,
    ridge: f64,
    map: Vec<Vec<f32>>,
}

impl EmbeddingSpace {
    /// Fit `rows`, in random order: the class and the embedding (of length 1) of each item.
    fn fit(rows: &[(&str, &[f32])]) -> Self {
        let dim = rows[0].1.len();
        let mut centroids: BTreeMap<&str, Vec<f32>> = BTreeMap::new();
        for (class, x) in rows {
            let sum = centroids.entry(class).or_insert_with(|| vec![0.0; dim]);
            sum.iter_mut().zip(*x).for_each(|(s, v)| *s += v);
        }
        centroids.values_mut().for_each(|c| scale_to_one(c));

        let residuals: Vec<Vec<f64>> = rows
            .iter()
            .take(COVARIANCE_ITEMS)
            .map(|(class, x)| {
                let centroid = &centroids[class];
                x.iter()
                    .zip(centroid)
                    .map(|(v, c)| f64::from(v - c))
                    .collect()
            })
            .collect();

        // Ledoit-Wolf, from the residuals' dot products: with S the sample covariance and mu the
        // mean of its eigenvalues, the shrinkage is the noise in S over |S - mu I|².
        let n = residuals.len() as f64;
        let (mut trace, mut fourth, mut square) = (0.0, 0.0, 0.0);
        for (i, r) in residuals.iter().enumerate() {
            let norm = dot(r, r);
            trace += norm / n;
            fourth += norm * norm / n;
            let others: f64 = residuals[..i].iter().map(|o| dot(r, o).powi(2)).sum();
            square += (norm * norm + 2.0 * others) / (n * n);
        }
        let mu = trace / dim as f64;
        let from_identity = square - trace * mu;
        let shrinkage = if from_identity > 0.0 {
            ((fourth - square) / n / from_identity).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let ridge = (shrinkage * mu).max(1e-12);
        let weight = (1.0 - shrinkage) / n;

        // Σ = ridge I + weight Σ r rᵀ, inverted one residual at a time (Sherman-Morrison).
        let mut map: Vec<Vec<f64>> = Vec::with_capacity(residuals.len());
        for r in &residuals {
            let mut u = r.clone();
            for w in &map {
                let along = dot(w, r);
                u.iter_mut().zip(w).for_each(|(u, w)| *u -= along * w);
            }
            let scale = (weight / (ridge + weight * dot(&u, r))).sqrt();
            u.iter_mut().for_each(|u| *u *= scale);
            map.push(u);
        }
        let map: Vec<Vec<f32>> = map
            .into_iter()
            .map(|w| w.into_iter().map(|v| v as f32).collect())
            .collect();
        let centroids = centroids
            .into_iter()
            .map(|(class, at)| {
                let mapped = apply(&map, &at);
                (class.to_string(), Centroid { at, mapped })
            })
            .collect();
        Self {
            centroids,
            ridge,
            map,
        }
    }

    /// The class with the nearest centroid, and the Mahalanobis distance to it.
    fn nearest(&self, x: &[f32]) -> (f64, &str) {
        let mapped = apply(&self.map, x);
        self.centroids
            .iter()
            .map(|(class, c)| {
                let square = (gap(x, &c.at) - gap(&mapped, &c.mapped)) / self.ridge;
                // Rounding can put a distance of zero just below it. NaN is infinitely far.
                let distance = if square.is_nan() {
                    f64::INFINITY
                } else {
                    square.max(0.0).sqrt()
                };
                (distance, class.as_str())
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap_or((f64::INFINITY, "unknown"))
    }

    /// Whether every vector has the length that the others ask for, as in a file written whole.
    fn is_whole(&self) -> bool {
        let dim = self.map.first().map_or(0, Vec::len);
        dim > 0
            && self.ridge > 0.0
            && !self.centroids.is_empty()
            && self.map.iter().all(|w| w.len() == dim)
            && self
                .centroids
                .values()
                .all(|c| c.at.len() == dim && c.mapped.len() == self.map.len())
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// `map x`.
fn apply(map: &[Vec<f32>], x: &[f32]) -> Vec<f32> {
    map.iter()
        .map(|w| {
            let sum: f64 = w
                .iter()
                .zip(x)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum();
            sum as f32
        })
        .collect()
}

/// Squared Euclidean distance.
fn gap(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
        .sum()
}

fn scale_to_one(x: &mut [f32]) {
    let norm = x
        .iter()
        .map(|v| f64::from(*v).powi(2))
        .sum::<f64>()
        .sqrt()
        .max(1e-12);
    x.iter_mut()
        .for_each(|v| *v = (f64::from(*v) / norm) as f32);
}

/// What `lemmata ood fit` learned from in-distribution items.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OodProfile {
    /// File format ([`PROFILE_KIND`]).
    pub kind: String,
    pub name: String,
    /// Display id of the model that gave the logits and embeddings, with `mock:` in front when
    /// they were simulated.
    pub model: String,
    /// That model's weight fingerprint: another model's signals are not comparable.
    pub fingerprint: String,
    pub question_id: String,
    /// The question whose logits give the energy.
    pub question: Question,
    /// The share of new in-distribution items that may be flagged.
    pub fpr: f64,
    /// How many items the profile was fitted on.
    pub items: usize,
    /// An item with a higher score is out of distribution.
    pub threshold: f64,
    pub energy: Scale,
    /// Of the distances that the items got from fits without them.
    pub distance: Scale,
    pub space: EmbeddingSpace,
}

impl OodProfile {
    /// Refuse a model other than the one this profile was fitted with.
    pub fn ensure_model(&self, spec: &ModelSpec) -> Result<()> {
        let now = model_id(spec);
        let simulated = |id: &str| id.starts_with("mock:");
        if simulated(&self.model) != simulated(&now) || !spec.is_recorded_as(&self.fingerprint)? {
            // The name of a built-in checkpoint stays when its weights change.
            let now = match self.model == now {
                true => "the weights that it has now".to_string(),
                false => now,
            };
            bail!(
                "OOD profile '{}' was fitted with {}, not {now}: another model's energies and embeddings are not comparable. Fit a profile for it with `lemmata ood fit`.",
                self.name,
                self.model
            );
        }
        Ok(())
    }

    /// Write this profile to the file `path`, on one line: the covariance alone can hold 256
    /// rows of 1024 numbers.
    pub fn save(&self, path: &Path) -> Result<()> {
        write_output(path, serde_json::to_vec(self)?)
    }
}

/// The larger of two z-scores. NaN counts as infinitely far.
fn larger(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::INFINITY
    } else {
        a.max(b)
    }
}

/// `spec`'s display id, with `mock:` in front when this run simulates it.
fn model_id(spec: &ModelSpec) -> String {
    let id = spec.display_model_id();
    if native::uses_native(spec.family, &spec.base_weights_dir()) {
        id
    } else {
        format!("mock:{id}")
    }
}

/// How one item compares with a profile.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OodEvaluation {
    pub item_id: String,
    pub is_ood: bool,
    pub free_energy: f64,
    pub energy_z_score: f64,
    /// Distance of the item's embedding to the centroid of `closest_class`.
    pub mahalanobis_distance: f64,
    #[serde(default)]
    pub distance_z_score: f64,
    /// The larger z-score on a scale from 0 to 1. The threshold is at 0.5.
    pub anomaly_score: f64,
    pub closest_class: String,
    /// `escalate` past the threshold, `quarantine` about one standard deviation past it.
    pub action: GuardAction,
}

/// Compares items with an [`OodProfile`].
pub struct OodDetector {
    profile: OodProfile,
}

impl OodDetector {
    pub fn new(profile: OodProfile) -> Result<Self> {
        if profile.kind != PROFILE_KIND || !profile.space.is_whole() {
            bail!(
                "OOD profile '{}' is damaged, or another version of lemmata wrote it. Fit it again with `lemmata ood fit`.",
                profile.name
            );
        }
        Ok(Self { profile })
    }

    /// Read the profile in `path`, which must be of the model `spec`.
    pub fn load(path: &Path, spec: &ModelSpec) -> Result<Self> {
        let shown = path.display();
        let text =
            std::fs::read_to_string(path).with_context(|| format!("Failed to read {shown}"))?;
        let value: serde_json::Value = serde_json::from_str(&text)
            .with_context(|| format!("{shown} is not an OOD profile"))?;
        if value.get("kind").is_none() && value.get("centroids").is_some() {
            bail!(
                "{shown} is from an older lemmata, which measured the distance on hashed words and flagged more items than --fpr asked for. Fit it again with `lemmata ood fit`."
            );
        }
        let profile: OodProfile = serde_json::from_value(value).with_context(|| {
            format!("{shown} is not an OOD profile. Write one with `lemmata ood fit`")
        })?;
        profile.ensure_model(spec)?;
        Self::new(profile)
    }

    pub fn profile(&self) -> &OodProfile {
        &self.profile
    }

    /// Fit a profile on in-distribution `items`, labelled for `target_qid` or not. It flags about
    /// `fpr` of new items like them. The model must not be trained on them: it is surer of what it
    /// has seen, and the profile would flag too many new items.
    pub fn fit(
        name: impl Into<String>,
        items: &[DataItem],
        classifier: &LayaClassifier,
        questions: &BTreeMap<String, Question>,
        target_qid: &str,
        fpr: f64,
    ) -> Result<OodProfile> {
        let q = questions
            .get(target_qid)
            .ok_or_else(|| anyhow::anyhow!("Question '{target_qid}' is not in the schema"))?;
        let labels = probe_labels(q);
        if labels.is_empty() {
            bail!("Question '{target_qid}' has no options, so it has no logits to read");
        }
        let spec = classifier.config().model_spec();
        if matches!(spec.family, Checkpoint::AutoRoute | Checkpoint::Remote) {
            bail!(
                "An OOD profile reads one model's logits and embeddings. Choose a local checkpoint other than route. A model on a server sends neither."
            );
        }
        let groups = items.iter().enumerate();
        let groups: Vec<String> = groups.map(|(row, i)| cluster_key(i, row)).collect();
        ensure_enough(
            items.len(),
            groups.iter().collect::<BTreeSet<_>>().len(),
            fpr,
        )?;

        // One pass for the logits and one for the embedding. Laya, NLI, and masked-LM models score
        // the text together with the question, so their scoring pass has no embedding of the text.
        let only = BTreeMap::from([(target_qid.to_string(), q.clone())]);
        let answers = classifier.classify_batch(items, &only)?;
        let embeddings = embed(items, classifier)?;

        // In a fixed random order: with rows that repeat a pattern, such as one topic in every 20th
        // row, a fold would hold one topic only.
        let mut order: Vec<usize> = (0..items.len()).collect();
        DeterministicRng::new(42).shuffle(&mut order);
        let groups: Vec<&str> = order.iter().map(|&i| groups[i].as_str()).collect();
        let mut energies = Vec::with_capacity(items.len());
        let mut rows: Vec<(&str, &[f32])> = Vec::with_capacity(items.len());
        for i in order {
            let logits = question_logits(&answers[i].1, target_qid)?;
            energies.push(compute_free_energy(logits));
            let truth = items[i].ground_truth.as_ref();
            let label = resolve_ground_truth_for_question(truth, target_qid, q, questions.len())
                .and_then(|value| label_index(value, q.qtype, &labels));
            // An item without a label that names an option joins the class that the model picks.
            let picked = || (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b]));
            let class = label.or_else(picked).and_then(|i| labels.get(i));
            rows.push((class.map_or("unknown", String::as_str), &embeddings[i]));
        }

        let distances = held_out_distances(&rows, &groups);
        let (energy, distance) = (Scale::of(&energies), Scale::of(&distances));
        let scores = energies.iter().zip(&distances);
        let scores = scores.map(|(&e, &d)| larger(energy.z(e), distance.z(d)));
        let threshold = group_quantile(groups.iter().zip(scores), fpr);
        let model = model_id(&spec);
        if !threshold.is_finite() {
            bail!("{model} gave logits or embeddings that are not finite numbers for these items");
        }
        Ok(OodProfile {
            kind: PROFILE_KIND.to_string(),
            name: name.into(),
            model,
            fingerprint: spec.portable_fingerprint()?,
            question_id: target_qid.to_string(),
            question: q.clone(),
            fpr,
            items: items.len(),
            threshold,
            energy,
            distance,
            space: EmbeddingSpace::fit(&rows),
        })
    }

    /// Whether the answers to `questions` hold the logits that the profile's energy is read from:
    /// its question is among them, word for word.
    pub fn reads(&self, questions: &BTreeMap<String, Question>) -> bool {
        let json = |q: &Question| serde_json::to_string(q).ok();
        questions
            .get(&self.profile.question_id)
            .is_some_and(|q| json(q) == json(&self.profile.question))
    }

    /// Compare items with the profile, given `classifier`'s own answers to questions that
    /// [`Self::reads`] accepts. This adds one encoder pass per item, for its embedding.
    pub fn evaluate_answered(
        &self,
        items: &[DataItem],
        answers: &[(String, DecisionResult)],
        classifier: &LayaClassifier,
    ) -> Result<Vec<OodEvaluation>> {
        items
            .iter()
            .zip(answers)
            .zip(embed(items, classifier)?)
            .map(|((item, (_, res)), x)| self.judge(&item.id, &x, res))
            .collect()
    }

    /// Compare items with the profile.
    pub fn evaluate_batch(
        &self,
        items: &[DataItem],
        classifier: &LayaClassifier,
    ) -> Result<Vec<OodEvaluation>> {
        let p = &self.profile;
        let only = BTreeMap::from([(p.question_id.clone(), p.question.clone())]);
        let answers = classifier.classify_batch(items, &only)?;
        self.evaluate_answered(items, &answers, classifier)
    }

    fn judge(&self, id: &str, embedding: &[f32], res: &DecisionResult) -> Result<OodEvaluation> {
        let p = &self.profile;
        let dim = p.space.map[0].len();
        if embedding.len() != dim {
            bail!(
                "OOD profile '{}' holds embeddings of length {dim}, and this model's have length {}. Fit it again with `lemmata ood fit`.",
                p.name,
                embedding.len()
            );
        }
        let energy = compute_free_energy(question_logits(res, &p.question_id)?);
        let (distance, class) = p.space.nearest(embedding);
        let score = larger(p.energy.z(energy), p.distance.z(distance));
        let anomaly = 1.0 / (1.0 + (p.threshold - score).exp());
        let is_ood = score > p.threshold;
        let round = |v: f64| (v * 10000.0).round() / 10000.0;
        Ok(OodEvaluation {
            item_id: id.to_string(),
            is_ood,
            free_energy: round(energy),
            energy_z_score: round(p.energy.z(energy)),
            mahalanobis_distance: round(distance),
            distance_z_score: round(p.distance.z(distance)),
            anomaly_score: round(anomaly),
            closest_class: class.to_string(),
            action: match is_ood {
                true if anomaly >= 0.75 => GuardAction::Quarantine,
                true => GuardAction::Escalate,
                false => GuardAction::Allow,
            },
        })
    }
}

/// Refuse an `fpr` that so few items cannot hold. Items of one group count once.
fn ensure_enough(items: usize, groups: usize, fpr: f64) -> Result<()> {
    if !(fpr > 0.0 && fpr < 1.0) {
        bail!("--fpr must be above 0 and below 1, not {fpr}");
    }
    // The margin absorbs the rounding of quotients such as 1 / 0.05.
    let needed = ((1.0 / fpr - 1.0 - 1e-9).ceil() as usize).max(2);
    if groups < needed {
        let least = (1000.0 / (groups + 1) as f64).ceil() / 1000.0;
        let or = match groups {
            0 | 1 => String::new(),
            _ => format!(", or pass --fpr {least} or more"),
        };
        if groups < items {
            bail!(
                "--fpr {fpr} takes in-distribution items from at least {needed} groups (`leakage_group_id`), and the {items} items are from {groups}. Add items from other groups{or}."
            );
        }
        bail!(
            "--fpr {fpr} takes at least {needed} in-distribution items, and there are {items}. Add items{or}."
        );
    }
    Ok(())
}

/// Each row's distance to the nearest class of a fit on the other folds, which hold no row of its
/// group. The rows that shape a centroid lie closer to it than new ones do, and so do the rows that
/// are like them, so distances from one fit would be too small.
fn held_out_distances<G: Ord>(rows: &[(&str, &[f32])], groups: &[G]) -> Vec<f64> {
    let mut numbers = BTreeMap::new();
    for group in groups {
        let next = numbers.len();
        numbers.entry(group).or_insert(next);
    }
    let folds = numbers.len().min(FOLDS);
    let fold_of: Vec<usize> = groups.iter().map(|group| numbers[group] % folds).collect();
    let spaces: Vec<EmbeddingSpace> = (0..folds)
        .into_par_iter()
        .map(|fold| {
            let kept = rows.iter().zip(&fold_of).filter(|(_, of)| **of != fold);
            EmbeddingSpace::fit(&kept.map(|(row, _)| *row).collect::<Vec<_>>())
        })
        .collect();
    rows.par_iter()
        .zip(&fold_of)
        .map(|((_, x), fold)| spaces[*fold].nearest(x).0)
        .collect()
}

/// The option that a label names, or `None` when it names none: the shared label parser reads
/// yes/no and score labels, and a choice matches in any case.
fn label_index(value: &serde_json::Value, qtype: QuestionType, labels: &[String]) -> Option<usize> {
    let named = match qtype {
        QuestionType::Choice => value.as_str()?.trim().to_lowercase(),
        QuestionType::Noul => parse_noul_ground_truth(value)?.to_string(),
        QuestionType::Score => parse_score_ground_truth(value)?.to_string(),
    };
    labels.iter().position(|l| l.to_lowercase() == named)
}

/// Each item's embedding, scaled to length 1: the frozen encoder's, or a stand-in when the mock
/// simulates the model.
fn embed(items: &[DataItem], classifier: &LayaClassifier) -> Result<Vec<Vec<f32>>> {
    let spec = classifier.config().model_spec();
    let dir = spec.base_weights_dir();
    let model = native::uses_native(spec.family, &dir)
        .then(|| native::shared_with_adapter(spec.family, &dir, spec.adapter_dir.as_deref()))
        .transpose()?;
    native::map_items(items, |item| {
        let text = item.state_text();
        let mut x = match &model {
            Some(model) => model.embed(&text, classifier.config().chunk_strategy)?,
            None => mock_embedding(&text),
        };
        scale_to_one(&mut x);
        Ok(x)
    })
    .into_iter()
    .collect()
}

/// The mock backend's embedding, so that the commands run without weights: every word adds 1 or -1
/// at one of 64 places, both picked by its hash.
fn mock_embedding(text: &str) -> Vec<f32> {
    let mut x = vec![0.0; 64];
    for word in text.to_lowercase().split(|c: char| !c.is_alphanumeric()) {
        if !word.is_empty() {
            let hash = fnv1a64(word.as_bytes());
            x[(hash % 64) as usize] += if hash >> 63 == 0 { 1.0 } else { -1.0 };
        }
    }
    x
}

/// Energy score of Liu et al. 2020, `E(x) = -logsumexp(z)` over raw logits with T = 1.
/// Lower energy means more in-distribution. Probabilities cannot replace the logits, because
/// softmax drops the logsumexp term that this score measures.
pub fn compute_free_energy(logits: &[f64]) -> f64 {
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return f64::INFINITY;
    }
    -(max + logits.iter().map(|z| (z - max).exp()).sum::<f64>().ln())
}

fn question_logits<'a>(res: &'a DecisionResult, qid: &str) -> Result<&'a [f64]> {
    res.answers
        .get(qid)
        .and_then(|a| a.logits.as_deref())
        .ok_or_else(|| {
            anyhow::anyhow!("The answer for '{qid}' has no raw logits, which energy scoring needs")
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn energy_uses_logits_not_probabilities() {
        // Shifting every logit leaves the softmax unchanged but moves the energy by the shift.
        let z = [4.0, 1.0, 0.5];
        let shifted = [6.0, 3.0, 2.5];
        assert!((compute_free_energy(&z) - compute_free_energy(&shifted) - 2.0).abs() < 1e-12);
        // Uniform logits: E = -(c + ln K).
        assert!((compute_free_energy(&[1.0, 1.0]) + 1.0 + 2f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn the_distance_inverts_the_shrunk_covariance() {
        // They spread mostly along one direction.
        let rows = [
            [0.9, 0.1, 0.3, 0.2],
            [0.1, 0.9, 0.3, 0.1],
            [0.7, 0.3, 0.3, 0.2],
            [0.3, 0.7, 0.2, 0.2],
            [0.8, 0.2, 0.4, 0.1],
            [0.2, 0.8, 0.3, 0.3],
            [0.6, 0.4, 0.3, 0.1],
            [0.4, 0.6, 0.4, 0.2],
        ]
        .map(|x: [f32; 4]| ("a", x));
        let rows: Vec<(&str, &[f32])> = rows.iter().map(|(c, x)| (*c, &x[..])).collect();
        let space = EmbeddingSpace::fit(&rows);
        let center = &space.centroids["a"].at;
        let off = |x: &[f32]| -> Vec<f64> {
            x.iter()
                .zip(center)
                .map(|(x, c)| f64::from(x - c))
                .collect()
        };
        let residuals: Vec<Vec<f64>> = rows.iter().map(|(_, x)| off(x)).collect();
        let mu = residuals.iter().map(|r| dot(r, r)).sum::<f64>() / 32.0;
        let shrinkage = space.ridge / mu;
        // What scikit-learn's `ledoit_wolf_shrinkage` gives for these residuals.
        assert!((shrinkage - 0.248_550_7).abs() < 1e-6, "{shrinkage}");

        // With y = Σ⁻¹ (x - c) as `nearest` applies it, Σ y must give x - c back.
        let x = [0.2, 0.9, 0.1, 0.6];
        let v = off(&x);
        let map: Vec<Vec<f64>> = space
            .map
            .iter()
            .map(|w| w.iter().map(|w| f64::from(*w)).collect())
            .collect();
        let mut y = v.clone();
        for w in &map {
            let along = dot(w, &v);
            y.iter_mut().zip(w).for_each(|(y, w)| *y -= along * w);
        }
        y.iter_mut().for_each(|y| *y /= space.ridge);
        for (i, expected) in v.iter().enumerate() {
            let sample: f64 = residuals.iter().map(|r| r[i] * dot(r, &y)).sum::<f64>() / 8.0;
            let back = space.ridge * y[i] + (1.0 - shrinkage) * sample;
            assert!((back - expected).abs() < 1e-5, "{back} is not {expected}");
        }
        let (distance, class) = space.nearest(&x);
        assert_eq!(class, "a");
        assert!((distance - dot(&v, &y).sqrt()).abs() < 1e-4 * distance);
    }

    /// The rank, from the highest, of the threshold of `items` scores that each have their own group.
    fn threshold_rank(items: usize, fpr: f64) -> Result<usize> {
        ensure_enough(items, items, fpr)?;
        let scores = (0..items).map(|i| (i, i as f64));
        Ok(items - group_quantile(scores, fpr) as usize)
    }

    #[test]
    fn the_rank_and_the_items_that_a_rate_takes() {
        for (items, fpr, rank) in [
            (19, 0.05, 1),
            (20, 0.10, 2),
            (99, 0.01, 1),
            (316, 0.05, 15),
            (2, 0.9999, 2),
        ] {
            assert_eq!(threshold_rank(items, fpr).unwrap(), rank, "{items} {fpr}");
        }
        for (items, fpr) in [(18, 0.05), (98, 0.01), (1, 0.6), (50, 0.0), (50, 1.0)] {
            assert!(threshold_rank(items, fpr).is_err(), "{items} {fpr}");
        }
    }

    #[test]
    fn the_rate_holds_for_new_groups_only_when_a_group_counts_once() {
        // Three rows of a group lie close together, like three wordings of one case.
        let mut rng = DeterministicRng::new(42);
        let mut sample = |groups: usize| -> Vec<Vec<f32>> {
            let mut rows = Vec::new();
            for _ in 0..groups {
                let place: Vec<f64> = (0..32).map(|_| 1.0 + rng.next_f64()).collect();
                for _ in 0..3 {
                    let row = place.iter().map(|at| (at + 0.1 * rng.next_f64()) as f32);
                    let mut row: Vec<f32> = row.collect();
                    scale_to_one(&mut row);
                    rows.push(row);
                }
            }
            rows
        };
        // The share of rows of new groups that are above the threshold: with folds and a threshold
        // by group, and with those by row.
        let (mut by_group, mut by_row) = (0.0, 0.0);
        for _ in 0..20 {
            let (known, new) = (sample(19), sample(19));
            let known: Vec<(&str, &[f32])> = known.iter().map(|x| ("a", &x[..])).collect();
            let space = EmbeddingSpace::fit(&known);
            let flagged = |groups: &[usize]| {
                let distances = held_out_distances(&known, groups);
                let threshold = group_quantile(groups.iter().zip(distances), 0.1);
                let above = new.iter().filter(|x| space.nearest(x).0 > threshold);
                above.count() as f64 / (new.len() * 20) as f64
            };
            by_group += flagged(&(0..known.len()).map(|row| row / 3).collect::<Vec<_>>());
            by_row += flagged(&(0..known.len()).collect::<Vec<_>>());
        }
        let found = format!("by group {by_group}, by row {by_row}");
        assert!((0.04..0.13).contains(&by_group) && by_row > 0.5, "{found}");
    }

    #[test]
    fn a_label_in_any_spelling_names_its_option() {
        let dept = ["Billing".to_string(), "sales".to_string()];
        let level = ["0".to_string(), "1".to_string(), "2".to_string()];
        for (value, qtype, options, index) in [
            (json!(" billing "), QuestionType::Choice, &dept[..], Some(0)),
            (json!("legal"), QuestionType::Choice, &dept[..], None),
            (json!(2.0), QuestionType::Score, &level[..], Some(2)),
            (json!("1"), QuestionType::Score, &level[..], Some(1)),
        ] {
            assert_eq!(label_index(&value, qtype, options), index, "{value}");
        }
    }
}
