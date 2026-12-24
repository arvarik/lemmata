use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::datasource::DataItem;
use crate::engine::classifier::LayaClassifier;
use crate::engine::features::vectorize_text;
use crate::engine::guardrail::GuardAction;
use crate::engine::metrics::resolve_ground_truth_for_question;
use crate::model::{DecisionResult, ModelSpec, Question};

/// How this build computes energy. A profile fitted another way cannot be compared with it.
pub const ENERGY_KIND: &str = "neg-logsumexp-raw-logits";

/// Out-of-distribution (OOD) detection profile fitted on in-distribution data.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OodProfile {
    /// Energy definition used to fit this profile (see [`ENERGY_KIND`]).
    #[serde(default)]
    pub energy_kind: String,
    pub name: String,
    pub question_id: String,
    pub target_classes: Vec<String>,
    pub centroids: BTreeMap<String, Vec<f64>>,
    pub class_variances: BTreeMap<String, f64>,
    pub mean_energy: f64,
    pub std_energy: f64,
    pub energy_threshold: f64,
    pub distance_threshold: f64,
    /// The model whose logits gave the energies (its display id). Empty in profiles from before
    /// lemmata recorded it.
    #[serde(default)]
    pub model: String,
    /// That model's weight fingerprint: another model's energies are not comparable.
    #[serde(default)]
    pub fingerprint: String,
    /// The question whose logits give the energy, so `lemmata ood score` needs no schema.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub question: Option<Question>,
}

impl OodProfile {
    /// Refuse a model other than the one this profile was fitted with.
    pub fn ensure_model(&self, spec: &ModelSpec) -> Result<()> {
        if self.fingerprint.is_empty() {
            eprintln!(
                "⚠️  OOD profile '{}' does not record its model, so lemmata cannot check that it was fitted with {}.",
                self.name,
                spec.display_model_id()
            );
        } else if self.fingerprint != spec.portable_fingerprint()? {
            bail!(
                "OOD profile '{}' was fitted with {}, not {}: another model's energies are not comparable. Fit a profile for it with `lemmata ood fit`.",
                self.name,
                self.model,
                spec.display_model_id()
            );
        }
        Ok(())
    }
}

/// Evaluation report for a single input tested for OOD anomalies.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OodEvaluation {
    pub item_id: String,
    pub is_ood: bool,
    pub free_energy: f64,
    pub energy_z_score: f64,
    pub mahalanobis_distance: f64,
    pub anomaly_score: f64,
    pub closest_class: String,
    pub action: GuardAction,
}

/// OOD detector combining energy on raw logits with a distance to class centroids of hashed
/// word features (not model embeddings).
pub struct OodDetector {
    profile: OodProfile,
}

impl OodDetector {
    pub fn new(profile: OodProfile) -> Result<Self> {
        if profile.energy_kind != ENERGY_KIND {
            bail!(
                "OOD profile '{}' was fitted by an older lemmata that computed energy from probabilities. Refit it with `OodDetector::fit` or `lemmata calibrate --adaptive`.",
                profile.name
            );
        }
        Ok(Self { profile })
    }

    pub fn profile(&self) -> &OodProfile {
        &self.profile
    }

    /// Fit an OOD profile on a golden in-distribution baseline dataset.
    ///
    /// The energy threshold and the distance threshold each flag `fpr_rate` of the
    /// in-distribution items (0.05 keeps 95% TPR).
    pub fn fit(
        name: impl Into<String>,
        items: &[DataItem],
        classifier: &LayaClassifier,
        questions: &BTreeMap<String, Question>,
        target_qid: &str,
        fpr_rate: f64,
    ) -> Result<OodProfile> {
        let q = questions.get(target_qid).ok_or_else(|| {
            anyhow::anyhow!("Question '{}' not found in questions schema", target_qid)
        })?;

        let options = q.render_options();
        if options.is_empty() {
            bail!("Question '{}' has no candidate options", target_qid);
        }

        let mut class_features: BTreeMap<String, Vec<Vec<f64>>> = BTreeMap::new();
        let mut all_features = Vec::with_capacity(items.len());
        let mut energy_scores = Vec::with_capacity(items.len());
        let batch_results = classifier.classify_batch(items, questions)?;

        for (item, (_, res)) in items.iter().zip(batch_results.iter()) {
            let text = item.state_text();

            let feat = vectorize_text(&text);
            let ans = res
                .answers
                .get(target_qid)
                .ok_or_else(|| anyhow::anyhow!("No answer for '{}'", target_qid))?;

            let assigned_class = resolve_ground_truth_for_question(
                item.ground_truth.as_ref(),
                target_qid,
                q,
                questions.len(),
            )
            .and_then(|v| match v {
                serde_json::Value::String(s) => Some(s.clone()),
                serde_json::Value::Bool(b) => Some(b.to_string()),
                serde_json::Value::Number(n) => Some(n.to_string()),
                _ => None,
            })
            .or_else(|| ans.choice.clone())
            .unwrap_or_else(|| "unknown".into());

            energy_scores.push(compute_free_energy(answer_logits(ans, target_qid)?));

            all_features.push(feat.clone());
            class_features.entry(assigned_class).or_default().push(feat);
        }

        if energy_scores.is_empty() {
            bail!("Cannot fit OOD profile on empty dataset");
        }

        let n = energy_scores.len() as f64;
        let mean_energy = energy_scores.iter().sum::<f64>() / n;
        let var_energy = energy_scores
            .iter()
            .map(|e| (e - mean_energy).powi(2))
            .sum::<f64>()
            / n;
        let std_energy = var_energy.sqrt().max(1e-4);

        let mut centroids = BTreeMap::new();
        let mut class_variances = BTreeMap::new();
        let mut target_classes = Vec::new();

        for (cls, feats) in class_features {
            target_classes.push(cls.clone());
            let count = feats.len() as f64;
            let dim = feats[0].len();
            let mut mean_vec = vec![0.0f64; dim];

            for feat in &feats {
                for (i, &val) in feat.iter().enumerate() {
                    mean_vec[i] += val / count;
                }
            }

            let norm = mean_vec.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-6);
            for val in &mut mean_vec {
                *val /= norm;
            }

            let avg_dist = feats
                .iter()
                .map(|feat| euclidean_distance(feat, &mean_vec))
                .sum::<f64>()
                / count;

            centroids.insert(cls.clone(), mean_vec);
            class_variances.insert(cls, avg_dist.max(1e-3));
        }

        // Empirical (1 - fpr_rate) quantiles of the in-distribution energies and distances.
        let quantile = |mut values: Vec<f64>| {
            values.sort_by(f64::total_cmp);
            let rank = ((1.0 - fpr_rate.clamp(0.0, 1.0)) * n).ceil() as usize;
            values[rank.clamp(1, values.len()) - 1]
        };
        let energy_threshold = quantile(energy_scores);
        let distances = all_features
            .iter()
            .map(|f| nearest_class(&centroids, &class_variances, f).0)
            .collect();
        let distance_threshold = quantile(distances);

        let spec = classifier.config().model_spec();
        Ok(OodProfile {
            model: spec.display_model_id(),
            fingerprint: spec.portable_fingerprint()?,
            question: Some(q.clone()),
            energy_kind: ENERGY_KIND.to_string(),
            name: name.into(),
            question_id: target_qid.to_string(),
            target_classes,
            centroids,
            class_variances,
            mean_energy,
            std_energy,
            energy_threshold,
            distance_threshold,
        })
    }

    /// Evaluate an input item against the OOD profile using a pre-computed DecisionResult.
    pub fn evaluate_with_decision(
        &self,
        item_id: &str,
        text: &str,
        res: &DecisionResult,
    ) -> Result<OodEvaluation> {
        let ans = res.answers.get(&self.profile.question_id).ok_or_else(|| {
            anyhow::anyhow!("No answer for question '{}'", self.profile.question_id)
        })?;

        let feat = vectorize_text(text);
        let energy = compute_free_energy(answer_logits(ans, &self.profile.question_id)?);
        let energy_z = (energy - self.profile.mean_energy) / self.profile.std_energy;
        let (min_dist, closest_class) = nearest_class(
            &self.profile.centroids,
            &self.profile.class_variances,
            &feat,
        );

        let energy_factor = 1.0 / (1.0 + (-energy_z + 1.5).exp());
        let dist_factor = 1.0 / (1.0 + (-(min_dist - self.profile.distance_threshold) * 2.0).exp());
        let anomaly_score = (0.5 * energy_factor + 0.5 * dist_factor).clamp(0.0, 1.0);

        let is_ood = anomaly_score.is_nan()
            || anomaly_score >= 0.55
            || energy >= self.profile.energy_threshold
            // Strictly past it: the threshold is an in-distribution item's own distance.
            || min_dist > self.profile.distance_threshold;

        let action = if anomaly_score.is_nan()
            || min_dist.is_nan()
            || anomaly_score >= 0.75
            || min_dist >= self.profile.distance_threshold * 1.5
        {
            GuardAction::Quarantine
        } else if is_ood {
            GuardAction::Escalate
        } else {
            GuardAction::Allow
        };

        Ok(OodEvaluation {
            item_id: item_id.to_string(),
            is_ood,
            free_energy: (energy * 10000.0).round() / 10000.0,
            energy_z_score: (energy_z * 10000.0).round() / 10000.0,
            mahalanobis_distance: (min_dist * 10000.0).round() / 10000.0,
            anomaly_score: (anomaly_score * 10000.0).round() / 10000.0,
            closest_class: closest_class.to_string(),
            action,
        })
    }

    /// Evaluate an input item against the OOD profile.
    pub fn evaluate(
        &self,
        item_id: &str,
        text: &str,
        classifier: &LayaClassifier,
        questions: &BTreeMap<String, Question>,
    ) -> Result<OodEvaluation> {
        let state = serde_json::Value::String(text.to_string());
        let res = classifier.classify(&state, questions)?;
        self.evaluate_with_decision(item_id, text, &res)
    }

    /// Evaluate a batch of items.
    pub fn evaluate_batch(
        &self,
        items: &[DataItem],
        classifier: &LayaClassifier,
        questions: &BTreeMap<String, Question>,
    ) -> Result<Vec<OodEvaluation>> {
        let batch_results = classifier.classify_batch(items, questions)?;
        let mut results = Vec::with_capacity(items.len());
        for (item, (_, res)) in items.iter().zip(batch_results.iter()) {
            let text = item.state_text();
            results.push(self.evaluate_with_decision(&item.id, &text, res)?);
        }
        Ok(results)
    }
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

fn answer_logits<'a>(ans: &'a crate::model::DecisionAnswer, qid: &str) -> Result<&'a [f64]> {
    ans.logits.as_deref().ok_or_else(|| {
        anyhow::anyhow!("The answer for '{qid}' has no raw logits, which energy scoring needs")
    })
}

/// The class whose centroid is nearest `feat`, in units of that class's spread.
fn nearest_class<'a>(
    centroids: &'a BTreeMap<String, Vec<f64>>,
    variances: &BTreeMap<String, f64>,
    feat: &[f64],
) -> (f64, &'a str) {
    centroids
        .iter()
        .map(|(cls, c)| {
            let variance = variances.get(cls).copied().unwrap_or(1.0);
            (euclidean_distance(feat, c) / variance, cls.as_str())
        })
        .fold((f64::INFINITY, "unknown"), |best, d| {
            if d.0 < best.0 { d } else { best }
        })
}

pub fn euclidean_distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Checkpoint;

    #[test]
    fn test_ood_profile_fit_and_separation() {
        let mut questions = BTreeMap::new();
        questions.insert(
            "dept".into(),
            Question::new_choice("Department", vec!["billing".into(), "technical".into()]),
        );

        let id_items = vec![
            DataItem::new(
                "b1",
                serde_json::json!({ "text": "Invoice refund billing payment charge" }),
                "id",
            ),
            DataItem::new(
                "b2",
                serde_json::json!({ "text": "Payment credit card billing refund" }),
                "id",
            ),
            DataItem::new(
                "t1",
                serde_json::json!({ "text": "Server crash bug exception stack trace" }),
                "id",
            ),
            DataItem::new(
                "t2",
                serde_json::json!({ "text": "System error crash stack technical outage" }),
                "id",
            ),
        ];

        let classifier = LayaClassifier::with_checkpoint(Checkpoint::English);
        let profile = OodDetector::fit(
            "support_profile",
            &id_items,
            &classifier,
            &questions,
            "dept",
            0.05,
        )
        .unwrap();

        assert_eq!(profile.target_classes.len(), 2);
        assert!(
            profile.centroids.contains_key("billing")
                || profile.centroids.contains_key("technical")
        );

        let detector = OodDetector::new(profile).unwrap();

        // In-distribution test
        let id_eval = detector
            .evaluate(
                "id_test",
                "Invoice refund payment billing charge",
                &classifier,
                &questions,
            )
            .unwrap();
        assert!(!id_eval.is_ood || id_eval.anomaly_score < 0.70);

        // Completely out-of-distribution test (gibberish / alien text)
        let ood_eval = detector
            .evaluate(
                "ood_test",
                "zxqw kljpoiu 9823412 @#$%%^&*!@# kjashdkh",
                &classifier,
                &questions,
            )
            .unwrap();
        assert!(ood_eval.mahalanobis_distance > 0.5);
    }

    #[test]
    fn the_distance_threshold_is_fitted_like_the_energy_threshold() {
        // Real tickets spread out within a class, so no text lies 1.65 class spreads away.
        let questions =
            crate::load_questions_from_file("schema/system1_benchmark_questions.json".as_ref())
                .unwrap();
        let read = |path: &str| {
            crate::resolve_data_source("data".as_ref(), Some(path.as_ref()), false, None)
                .unwrap()
                .read_items()
                .unwrap()
        };
        let items = read("data/system1_golden_benchmark.jsonl");
        let classifier = LayaClassifier::with_checkpoint(Checkpoint::English);
        let profile =
            OodDetector::fit("p", &items, &classifier, &questions, "department", 0.05).unwrap();
        let threshold = profile.distance_threshold;
        let detector = OodDetector::new(profile).unwrap();
        let distance = |text: &str| {
            detector
                .evaluate("x", text, &classifier, &questions)
                .unwrap()
                .mahalanobis_distance
        };
        // Held-out tickets from the same domain stay within it; text sharing no words lies past it.
        for ticket in read("data/customer_support.jsonl") {
            assert!(distance(&ticket.state_text()) <= threshold, "{}", ticket.id);
        }
        for text in [
            "Preheat the oven to 220C, then knead the dough with olive oil, rosemary and sea salt.",
            "1729 3141 2718 1618 6022 9109 6626 2998 1380 8314 5772 4669",
        ] {
            assert!(
                distance(text) > threshold,
                "{text}: {} vs {threshold}",
                distance(text)
            );
        }
    }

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
    fn a_profile_records_its_model_and_refuses_another() {
        let questions = BTreeMap::from([(
            "dept".to_string(),
            Question::new_choice("Department", vec!["billing".into(), "technical".into()]),
        )]);
        let items: Vec<DataItem> = (0..4)
            .map(|i| {
                DataItem::new(
                    format!("i{i}"),
                    serde_json::json!(format!("refund {i}")),
                    "t",
                )
            })
            .collect();
        let classifier = LayaClassifier::with_checkpoint(Checkpoint::English);
        let profile = OodDetector::fit("p", &items, &classifier, &questions, "dept", 0.05).unwrap();
        assert_eq!(profile.model, Checkpoint::English.repo_id());
        // A SHA-256, after the version prefix if it has one.
        let sha256 = profile.fingerprint.rsplit(':').next().unwrap();
        assert_eq!(sha256.len(), 64);
        assert_eq!(
            profile.question.as_ref().map(|q| q.render_options()),
            Some(questions["dept"].render_options())
        );
        let english = crate::model::ModelSpec::from_checkpoint(Checkpoint::English);
        let multilingual = crate::model::ModelSpec::from_checkpoint(Checkpoint::Multilingual);
        assert!(profile.ensure_model(&english).is_ok());
        let err = profile.ensure_model(&multilingual).unwrap_err().to_string();
        assert!(err.contains(Checkpoint::English.repo_id()), "{err}");
    }

    #[test]
    fn stale_profiles_are_rejected() {
        let profile: OodProfile = serde_json::from_value(serde_json::json!({
            "name": "old", "question_id": "dept", "target_classes": [], "centroids": {},
            "class_variances": {}, "mean_energy": 0.0, "std_energy": 1.0,
            "energy_threshold": 0.1, "distance_threshold": 1.65
        }))
        .unwrap();
        // It loads (a profile from before lemmata recorded the model), then fails the energy check.
        assert!(profile.fingerprint.is_empty() && profile.question.is_none());
        assert!(OodDetector::new(profile).is_err());
    }
}
