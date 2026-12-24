use anyhow::{Context, Result, bail};
use comfy_table::{Cell, Color, Table};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;

use super::classifier::{ClassifierConfig, LayaClassifier, confidence_from_probs};
use crate::datasource::DataItem;
use crate::model::{DecisionAnswer, DecisionResult, ModelSpec, Question, QuestionType};

/// Whether the members agree on an item or question.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConsensusStatus {
    Agreed,
    Disputed,
}

impl ConsensusStatus {
    pub fn badge(&self) -> &'static str {
        match self {
            Self::Agreed => "✅ AGREED",
            Self::Disputed => "🚨 DISPUTED (review)",
        }
    }
}

/// The pooled decision for one question.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuestionConsensus {
    pub qid: String,
    pub qtype: QuestionType,
    pub consensus_prediction: String,
    pub consensus_confidence: f64,
    /// Mutual information between the members (nats): the pooled entropy minus the weighted mean
    /// of the member entropies. It is 0 when every member gives the same distribution.
    pub disagreement: f64,
    /// Weighted mean of the member entropies (nats).
    pub member_entropy: f64,
    pub status: ConsensusStatus,
    pub checkpoint_votes: BTreeMap<String, String>,
}

/// The pooled decisions for one item.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsensusResult {
    pub item_id: String,
    pub questions: BTreeMap<String, QuestionConsensus>,
    pub overall_status: ConsensusStatus,
    pub total_latency_ms: f64,
}

/// Member weights fitted on labelled data.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeightFit {
    pub checkpoints: Vec<String>,
    pub weights: Vec<f64>,
    /// Mean negative log probability of the true label under the fitted weights.
    pub log_loss: f64,
    /// The same with equal weights, for comparison.
    pub equal_weights_log_loss: f64,
    pub labelled_decisions: usize,
}

/// Each member's results, in item order: `member_results[c][i]` is member `c` on item `i`.
pub type MemberResults = Vec<Vec<(String, DecisionResult)>>;

/// The file `lemmata ensemble --export-ensemble` writes and `--ensemble` reads.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnsembleFile {
    pub version: u32,
    /// The members as `-c` takes them. A relative path resolves against the file's directory
    /// first, then the working directory.
    pub members: Vec<String>,
    /// Each member's [`ModelSpec::display_model_id`], whose `@` fingerprint covers its weights and
    /// adapter. Loading refuses a member that no longer matches.
    pub member_ids: Vec<String>,
    pub weights: Vec<f64>,
    pub disagreement_threshold: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<EnsembleFit>,
}

/// How `--fit-weights` fitted an ensemble file's weights.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnsembleFit {
    /// SHA-256 of the labelled file.
    pub file_sha256: String,
    pub labelled_decisions: usize,
    pub log_loss: f64,
    pub equal_weights_log_loss: f64,
}

/// Pools several models (checkpoints, `hf:` models, local dirs, base+adapter) into one ensemble
/// with a linear pool: the weighted average of the members' probabilities.
#[derive(Debug)]
pub struct ConsensusEngine {
    members: Vec<ModelSpec>,
    names: Vec<String>,
    weights: Vec<f64>,
    disagreement_threshold: f64,
    /// Each member served as it was trained (length, chunking, multi-label, calibration).
    classifiers: Vec<LayaClassifier>,
    /// How a loaded file's weights were fitted: scoring on that file would grade the weights on
    /// what they were tuned to.
    fit: Option<EnsembleFit>,
}

impl ConsensusEngine {
    pub fn new<M: Into<ModelSpec>>(members: impl IntoIterator<Item = M>) -> Self {
        let members: Vec<ModelSpec> = members.into_iter().map(Into::into).collect();
        let n = members.len().max(1);
        Self {
            names: members.iter().map(ModelSpec::display_model_id).collect(),
            classifiers: members
                .iter()
                .map(LayaClassifier::with_model_spec)
                .collect(),
            members,
            weights: vec![1.0 / n as f64; n],
            disagreement_threshold: 0.15,
            fit: None,
        }
    }

    /// Whether `path` is an ensemble file: JSON with members. A model's own JSON
    /// (`config.json`, `adapter_config.json`) names that model's directory instead.
    pub fn is_ensemble_file(path: &Path) -> bool {
        path.extension().is_some_and(|e| e == "json")
            && std::fs::read(path)
                .ok()
                .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
                .is_some_and(|v| v.get("members").is_some_and(serde_json::Value::is_array))
    }

    /// Scoring on the file whose SHA-256 is `sha` when this ensemble's weights were fit on it:
    /// refused, or with `allow_leakage` the warning to show.
    pub fn fit_leakage(&self, sha: &str, allow_leakage: bool) -> Result<Option<String>> {
        let Some(fit) = self.fit.as_ref().filter(|f| f.file_sha256 == sha) else {
            return Ok(None);
        };
        let what = format!(
            "the ensemble's weights were fit on this file ({} labelled decisions, SHA-256 {})",
            fit.labelled_decisions,
            &sha[..sha.len().min(12)]
        );
        if allow_leakage {
            return Ok(Some(what));
        }
        bail!(
            "Refusing to score on leaked data: {what}. Score it on a file it was not fit on (pass `--allow-leakage` only for debugging)"
        )
    }

    pub fn with_weights(mut self, weights: Vec<f64>) -> Result<Self> {
        if weights.len() != self.members.len() {
            bail!(
                "Weights count ({}) does not match members count ({})",
                weights.len(),
                self.members.len()
            );
        }
        let sum: f64 = weights.iter().sum();
        // NaN passes both comparisons, and makes the sum NaN.
        if !sum.is_finite() || sum <= 0.0 || weights.iter().any(|w| *w < 0.0) {
            bail!("Weights must be finite and non-negative, with a positive sum");
        }
        self.weights = weights.iter().map(|w| w / sum).collect();
        Ok(self)
    }

    /// Flag a question as disputed when the members' disagreement exceeds `threshold` nats.
    pub fn with_threshold(mut self, threshold: f64) -> Self {
        self.disagreement_threshold = threshold;
        self
    }

    /// The members' model ids, as results and receipts name them.
    pub fn member_names(&self) -> &[String] {
        &self.names
    }

    pub fn members(&self) -> &[ModelSpec] {
        &self.members
    }

    /// The member weights, which sum to 1.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    pub(crate) fn member_classifiers(&self) -> &[LayaClassifier] {
        &self.classifiers
    }

    /// `ensemble:<12 hex>`, from the SHA-256 of the member ids and weights: the model name of
    /// the pool's decisions, receipts, and cache entries.
    pub fn id(&self) -> String {
        let canonical = serde_json::json!({ "member_ids": self.names, "weights": self.weights });
        let digest = crate::engine::attest::to_hex(&Sha256::digest(canonical.to_string()));
        format!("ensemble:{}", &digest[..12])
    }

    /// This ensemble as a file, with its members as `-c` took them.
    pub fn to_file(&self, members: Vec<String>, fit: Option<EnsembleFit>) -> EnsembleFile {
        EnsembleFile {
            version: 1,
            members,
            member_ids: self.names.clone(),
            weights: self.weights.clone(),
            disagreement_threshold: self.disagreement_threshold,
            fit,
        }
    }

    /// Read an ensemble file. A member whose weights or adapter changed since the file was
    /// written is refused, by name.
    pub fn load(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path)
            .with_context(|| format!("Failed to open ensemble file {}", path.display()))?;
        let file: EnsembleFile = serde_json::from_reader(file)
            .with_context(|| format!("{} is not an ensemble file", path.display()))?;
        if file.version != 1 {
            bail!(
                "{} is ensemble file version {}, and this lemmata reads version 1",
                path.display(),
                file.version
            );
        }
        let n = file.members.len();
        if n == 0 || file.member_ids.len() != n || file.weights.len() != n {
            bail!(
                "{} needs one member id and one weight per member",
                path.display()
            );
        }
        let dir = path.parent().unwrap_or(Path::new(""));
        let specs = file
            .members
            .iter()
            .map(|m| {
                ModelSpec::resolve(&rebase_member(m, dir), None)
                    .with_context(|| format!("Ensemble member {m} in {}", path.display()))
            })
            .collect::<Result<Vec<_>>>()?;
        for ((member, was), spec) in file.members.iter().zip(&file.member_ids).zip(&specs) {
            if !spec.is_recorded_as(was)? {
                bail!(
                    "Ensemble member {member} changed since {} was written: it was {was} and is now {}. Fit the ensemble again with `lemmata ensemble --export-ensemble`.",
                    path.display(),
                    spec.display_model_id()
                );
            }
        }
        let mut engine = Self::new(specs)
            .with_weights(file.weights)?
            .with_threshold(file.disagreement_threshold);
        engine.fit = file.fit;
        Ok(engine)
    }

    /// The members with a positive weight. Only they run: a member weighted 0 adds nothing.
    fn active(&self) -> Vec<(f64, &LayaClassifier)> {
        self.weights
            .iter()
            .copied()
            .zip(&self.classifiers)
            .filter(|(w, _)| *w > 0.0)
            .collect()
    }

    /// A config whose [`LayaClassifier`] scores with this pool where one model would
    /// (`--ensemble`). A pool with one weighted member is that member. A larger pool's answers
    /// carry logits that give their probabilities back at temperature 1, so its config has no
    /// temperatures, which keeps `experiment`'s refits on those logits right.
    pub fn into_config(self) -> ClassifierConfig {
        let mut cfg = {
            let active = self.active();
            let mut cfg = active
                .first()
                .map_or_else(ClassifierConfig::default, |(_, c)| c.config().clone());
            if active.len() > 1 {
                cfg.temperature = 1.0;
                cfg.temperature_by_options.clear();
                cfg.qats_profile = None;
                cfg.cost_weights.clear();
                cfg.local_weights_path = None;
                cfg.adapter_path = None;
                cfg.is_custom_model = true;
                cfg.multi_label = active.iter().any(|(_, c)| c.config().multi_label);
            }
            cfg
        };
        cfg.model_id_override = Some(self.id());
        cfg.ensemble = Some(std::sync::Arc::new(self));
        cfg
    }

    /// Score every item with the pool, as [`LayaClassifier::classify_batch`] scores with one
    /// model: each answer is the weighted mean of the members' probabilities.
    pub fn classify_batch(
        &self,
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
    ) -> Result<Vec<(String, DecisionResult)>> {
        let active = self.active();
        let Some((_, first)) = active.first() else {
            bail!("No models configured for the ensemble");
        };
        let threshold = first.config().multi_label_threshold;
        let runs = crate::model::native::map_items(&active, |(_, clf)| {
            clf.classify_batch(items, questions)
        })
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
        let id = self.id();
        Ok(items
            .iter()
            .enumerate()
            .map(|(n, item)| {
                let decisions: Vec<(f64, &DecisionResult)> = active
                    .iter()
                    .zip(&runs)
                    .map(|((w, _), run)| (*w, &run[n].1))
                    .collect();
                let pooled = pool_decision(&id, threshold, &decisions, questions);
                (item.id.clone(), pooled)
            })
            .collect())
    }

    /// [`Self::classify_batch`] for one state.
    pub fn classify(
        &self,
        state: &serde_json::Value,
        questions: &BTreeMap<String, Question>,
    ) -> Result<DecisionResult> {
        let active = self.active();
        let Some((_, first)) = active.first() else {
            bail!("No models configured for the ensemble");
        };
        let threshold = first.config().multi_label_threshold;
        let decisions = active
            .iter()
            .map(|(w, clf)| Ok((*w, clf.classify(state, questions)?)))
            .collect::<Result<Vec<_>>>()?;
        let decisions: Vec<(f64, &DecisionResult)> =
            decisions.iter().map(|(w, d)| (*w, d)).collect();
        Ok(pool_decision(&self.id(), threshold, &decisions, questions))
    }

    /// Run every member on every item.
    pub fn member_results(
        &self,
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
    ) -> Result<MemberResults> {
        if self.members.is_empty() {
            bail!("No models configured for the ensemble");
        }
        crate::model::native::map_items(&self.classifiers, |clf| {
            clf.classify_batch(items, questions)
        })
        .into_iter()
        .collect()
    }

    /// Pool the members' decisions for every item.
    pub fn evaluate_batch(
        &self,
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
    ) -> Result<Vec<ConsensusResult>> {
        let members = self.member_results(items, questions)?;
        Ok(self.pool(items, questions, &members))
    }

    /// Pool already computed member results.
    pub fn pool(
        &self,
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
        members: &MemberResults,
    ) -> Vec<ConsensusResult> {
        (0..items.len())
            .into_par_iter()
            .map(|item_idx| self.pool_item(&items[item_idx].id, item_idx, questions, members))
            .collect()
    }

    fn pool_item(
        &self,
        item_id: &str,
        item_idx: usize,
        questions: &BTreeMap<String, Question>,
        members: &MemberResults,
    ) -> ConsensusResult {
        let mut q_consensus_map = BTreeMap::new();
        let mut overall_disputed = false;
        let mut max_latency = 0.0f64;

        for (qid, q) in questions {
            let mut votes: BTreeMap<String, String> = BTreeMap::new();
            let mut member_probs: Vec<(f64, BTreeMap<String, f64>)> = Vec::new();
            for (c_idx, name) in self.names.iter().enumerate() {
                let (_, dec) = &members[c_idx][item_idx];
                max_latency = max_latency.max(dec.latency_ms);
                if let Some(ans) = dec.answers.get(qid) {
                    let pred = if let Some(c) = &ans.choice {
                        c.clone()
                    } else if let Some(s) = ans.score {
                        format!("{:.0}", s.round())
                    } else if let Some(n) = ans.noul {
                        (n > 0.5).to_string()
                    } else {
                        "N/A".into()
                    };
                    votes.insert(name.clone(), pred);
                    member_probs.push((self.weights[c_idx], normalized(&ans.probabilities)));
                }
            }

            let pooled = linear_pool(&member_probs);
            let pooled_entropy = shannon_entropy(pooled.values().copied());
            let member_entropy: f64 = member_probs
                .iter()
                .map(|(w, p)| w * shannon_entropy(p.values().copied()))
                .sum();
            let disagreement = (pooled_entropy - member_entropy).max(0.0);

            let (best_label, best_p) = pooled
                .iter()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(k, &p)| (k.clone(), p))
                .unwrap_or_else(|| ("unknown".to_string(), 0.0));
            let k = pooled.len().max(2) as f64;
            // Chance-corrected confidence: 0 at a uniform pool, 1 at certainty.
            let consensus_confidence =
                ((best_p - (1.0 - best_p) / (k - 1.0)).max(0.0) * 10000.0).round() / 10000.0;

            let status = if disagreement > self.disagreement_threshold {
                overall_disputed = true;
                ConsensusStatus::Disputed
            } else {
                ConsensusStatus::Agreed
            };

            let prediction = match q.qtype {
                QuestionType::Choice => best_label,
                QuestionType::Score => {
                    let expected: f64 = pooled
                        .iter()
                        .filter_map(|(k, &p)| k.parse::<f64>().ok().map(|v| v * p))
                        .sum();
                    format!("{expected:.2}")
                }
                QuestionType::Noul => {
                    format!("{:.4}", pooled.get("true").copied().unwrap_or(best_p))
                }
            };

            q_consensus_map.insert(
                qid.clone(),
                QuestionConsensus {
                    qid: qid.clone(),
                    qtype: q.qtype,
                    consensus_prediction: prediction,
                    consensus_confidence,
                    disagreement: (disagreement * 10000.0).round() / 10000.0,
                    member_entropy: (member_entropy * 10000.0).round() / 10000.0,
                    status,
                    checkpoint_votes: votes,
                },
            );
        }

        ConsensusResult {
            item_id: item_id.to_string(),
            questions: q_consensus_map,
            overall_status: if overall_disputed {
                ConsensusStatus::Disputed
            } else {
                ConsensusStatus::Agreed
            },
            total_latency_ms: (max_latency * 100.0).round() / 100.0,
        }
    }

    /// Search the weight simplex in steps of 0.05 for the weights with the lowest log loss of the
    /// true label on the labelled choice questions.
    pub fn fit_weights(
        &self,
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
        members: &MemberResults,
    ) -> Result<WeightFit> {
        let m = self.members.len();
        if !(2..=5).contains(&m) {
            bail!("--fit-weights needs 2 to 5 checkpoints, not {m}");
        }
        // Per labelled decision: each member's probability for the true label.
        let mut true_label_probs: Vec<Vec<f64>> = Vec::new();
        for (i, item) in items.iter().enumerate() {
            for (qid, q) in questions {
                if q.qtype != QuestionType::Choice {
                    continue;
                }
                let Some(truth) = crate::engine::metrics::resolve_ground_truth_for_question(
                    item.ground_truth.as_ref(),
                    qid,
                    q,
                    questions.len(),
                )
                .and_then(|v| v.as_str().map(|s| s.trim().to_lowercase())) else {
                    continue;
                };
                let row: Vec<Option<f64>> = (0..m)
                    .map(|c| {
                        normalized(&members[c][i].1.answers.get(qid)?.probabilities)
                            .iter()
                            .find(|(k, _)| k.to_lowercase() == truth)
                            .map(|(_, &p)| p)
                    })
                    .collect();
                // A label that no member has as an option costs every weighting the same: it says
                // nothing about the members, and only inflates the loss.
                if row.iter().any(Option::is_some) {
                    true_label_probs.push(row.into_iter().map(|p| p.unwrap_or(0.0)).collect());
                }
            }
        }
        if true_label_probs.is_empty() {
            bail!(
                "--fit-weights found no choice question in the data with a label that is one of its options"
            );
        }

        let log_loss = |w: &[f64]| {
            true_label_probs
                .iter()
                .map(|row| {
                    let p: f64 = row.iter().zip(w).map(|(p, w)| p * w).sum();
                    -p.max(1e-12).ln()
                })
                .sum::<f64>()
                / true_label_probs.len() as f64
        };
        const STEPS: usize = 20;
        // Equal weights win a tie, and the fit is never worse than they are (for 3 members they are
        // not on the grid). A loss that is lower by rounding noise is a tie.
        let equal = vec![1.0 / m as f64; m];
        let equal_loss = log_loss(&equal);
        let mut best = (equal, equal_loss);
        for counts in simplex_points(m, STEPS) {
            let w: Vec<f64> = counts.iter().map(|&c| c as f64 / STEPS as f64).collect();
            let loss = log_loss(&w);
            if loss < best.1 - 1e-12 {
                best = (w, loss);
            }
        }
        Ok(WeightFit {
            checkpoints: self.names.clone(),
            equal_weights_log_loss: equal_loss,
            weights: best.0,
            log_loss: best.1,
            labelled_decisions: true_label_probs.len(),
        })
    }

    pub fn print_report(results: &[ConsensusResult]) {
        println!("\n🏛️  lemmata ensemble: pooled decisions and member disagreement");
        println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");

        let mut table = Table::new();
        table.set_header(vec![
            Cell::new("Item ID").fg(Color::Cyan),
            Cell::new("Question").fg(Color::Blue),
            Cell::new("Pooled Decision").fg(Color::Green),
            Cell::new("Confidence").fg(Color::Yellow),
            Cell::new("Disagreement (MI)").fg(Color::Magenta),
            Cell::new("Status").fg(Color::White),
            Cell::new("Member Votes").fg(Color::DarkGrey),
        ]);

        let mut agreed_count = 0;
        let mut disputed_count = 0;
        for res in results {
            for (qid, qc) in &res.questions {
                let status_cell = match qc.status {
                    ConsensusStatus::Agreed => {
                        agreed_count += 1;
                        Cell::new(qc.status.badge()).fg(Color::Green)
                    }
                    ConsensusStatus::Disputed => {
                        disputed_count += 1;
                        Cell::new(qc.status.badge()).fg(Color::Red)
                    }
                };
                let votes: Vec<String> = qc
                    .checkpoint_votes
                    .iter()
                    .map(|(ckpt, vote)| {
                        let short_name = ckpt.split('/').next_back().unwrap_or(ckpt);
                        format!("{short_name}: {vote}")
                    })
                    .collect();
                table.add_row(vec![
                    Cell::new(&res.item_id),
                    Cell::new(qid),
                    Cell::new(&qc.consensus_prediction),
                    Cell::new(format!("{:.1}%", qc.consensus_confidence * 100.0)),
                    Cell::new(format!("{:.4}", qc.disagreement)),
                    status_cell,
                    Cell::new(votes.join(" | ")),
                ]);
            }
        }

        println!("{table}\n");
        println!(
            "Summary: {} decisions | {} agreed | {} disputed (flagged for review)\n",
            agreed_count + disputed_count,
            agreed_count,
            disputed_count
        );
    }
}

/// `member` with each relative path in it (a directory, or a side of `base+adapter`) moved under
/// `dir` when it exists there.
fn rebase_member(member: &str, dir: &Path) -> String {
    member
        .split('+')
        .map(|part| {
            let path = Path::new(part.trim());
            let under = dir.join(path);
            if path.is_relative() && !part.trim().starts_with("hf:") && under.exists() {
                under.display().to_string()
            } else {
                part.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("+")
}

fn round4(x: f64) -> f64 {
    (x * 10000.0).round() / 10000.0
}

/// One decision from the weighted members' decisions on the same item, named `id` (`mock:` when
/// any member was simulated). Latency is the slowest member's. A sole member's decision passes
/// through unchanged.
fn pool_decision(
    id: &str,
    multi_label_threshold: f64,
    decisions: &[(f64, &DecisionResult)],
    questions: &BTreeMap<String, Question>,
) -> DecisionResult {
    let model = if decisions.iter().any(|(_, d)| d.model.starts_with("mock:")) {
        format!("mock:{id}")
    } else {
        id.to_string()
    };
    if let [(_, only)] = decisions {
        return DecisionResult {
            model,
            ..(*only).clone()
        };
    }
    let answers = questions
        .iter()
        .filter_map(|(qid, q)| {
            let members: Vec<(f64, &DecisionAnswer)> = decisions
                .iter()
                .filter_map(|(w, d)| d.answers.get(qid).map(|a| (*w, a)))
                .collect();
            (!members.is_empty())
                .then(|| (qid.clone(), pool_answer(q, &members, multi_label_threshold)))
        })
        .collect();
    DecisionResult {
        model,
        answers,
        input_tokens: decisions.iter().map(|(_, d)| d.input_tokens).sum(),
        // Members run one after another on a GPU: the pool takes, and costs, their time together.
        latency_ms: decisions.iter().map(|(_, d)| d.latency_ms).sum(),
    }
}

/// One answer from the members' answers: the weighted mean of their probabilities (a linear
/// pool), and the rest read off it as one model reads its answer off its probabilities. Ties go to
/// the option the schema lists first. The logits give the pooled probabilities back at temperature
/// 1 (log-probabilities, or log-odds for multi-label). Evidence is the heaviest member's, because
/// the members read the text in their own windows.
fn pool_answer(q: &Question, members: &[(f64, &DecisionAnswer)], threshold: f64) -> DecisionAnswer {
    let total: f64 = members.iter().map(|(w, _)| w).sum();
    let mut probabilities: BTreeMap<String, f64> = BTreeMap::new();
    for (w, ans) in members {
        for (label, p) in &ans.probabilities {
            *probabilities.entry(label.clone()).or_default() += w / total * p;
        }
    }
    probabilities.values_mut().for_each(|p| *p = round4(*p));

    let labels: Vec<String> = match q.qtype {
        QuestionType::Choice => Some(crate::engine::probe::choice_labels(q))
            .filter(|l| !l.is_empty())
            .unwrap_or_else(|| probabilities.keys().cloned().collect()),
        QuestionType::Score => (0..probabilities.len()).map(|i| i.to_string()).collect(),
        QuestionType::Noul => vec!["false".into(), "true".into()],
    };
    let probs: Vec<f64> = labels
        .iter()
        .map(|l| probabilities.get(l).copied().unwrap_or(0.0))
        .collect();
    let best = (0..probs.len()).fold(0, |b, i| if probs[i] > probs[b] { i } else { b });
    let multi_label = members.iter().any(|(_, a)| a.selected_labels.is_some());

    let sum = probs.iter().sum::<f64>().max(1e-12);
    let dist: Vec<f64> = probs.iter().map(|p| p / sum).collect();
    let negentropy = confidence_from_probs(&dist);
    let p_max = dist.get(best).copied().unwrap_or(0.0);
    let margin = (p_max - (1.0 - p_max) / (dist.len().max(2) as f64 - 1.0)).max(0.0);

    let (choice, selected_labels, score, noul) = match q.qtype {
        QuestionType::Choice if multi_label => {
            let mut selected: Vec<String> = labels
                .iter()
                .zip(&probs)
                .filter(|(_, p)| **p >= threshold)
                .map(|(l, _)| l.clone())
                .collect();
            if selected.is_empty() {
                selected.extend(labels.get(best).cloned());
            }
            (selected.first().cloned(), Some(selected), None, None)
        }
        QuestionType::Choice => (labels.get(best).cloned(), None, None, None),
        QuestionType::Score => {
            let expected = probs.iter().enumerate().map(|(i, p)| i as f64 * p).sum();
            (None, None, Some(round4(expected)), None)
        }
        QuestionType::Noul => (None, None, None, Some(probs[1])),
    };
    let logits = probs
        .iter()
        .map(|&p| {
            round4(if multi_label {
                let p = p.clamp(1e-9, 1.0 - 1e-9);
                (p / (1.0 - p)).ln()
            } else {
                p.max(1e-9).ln()
            })
        })
        .collect();
    let heaviest = members
        .iter()
        .fold(&members[0], |h, m| if m.0 > h.0 { m } else { h });
    DecisionAnswer {
        qtype: q.qtype,
        choice,
        selected_labels,
        score,
        noul,
        confidence: round4((0.25 * negentropy + 0.75 * margin).clamp(0.0, 1.0)),
        probabilities,
        act_probability: Some(round4((0.05 + 0.9 * (1.0 - negentropy)).clamp(0.0, 1.0))),
        logits: Some(logits),
        evidence: heaviest.1.evidence.clone(),
    }
}

/// A probability map scaled to sum to 1.
fn normalized(probs: &BTreeMap<String, f64>) -> BTreeMap<String, f64> {
    let sum = probs.values().sum::<f64>().max(1e-12);
    probs.iter().map(|(k, &p)| (k.clone(), p / sum)).collect()
}

/// The weighted average of the member distributions.
fn linear_pool(members: &[(f64, BTreeMap<String, f64>)]) -> BTreeMap<String, f64> {
    let mut pooled = BTreeMap::new();
    for (w, probs) in members {
        for (k, &p) in probs {
            *pooled.entry(k.clone()).or_insert(0.0) += w * p;
        }
    }
    pooled
}

/// Every way to split `steps` units over `m` members: the grid points of the weight simplex.
fn simplex_points(m: usize, steps: usize) -> Vec<Vec<usize>> {
    if m == 1 {
        return vec![vec![steps]];
    }
    (0..=steps)
        .flat_map(|first| {
            simplex_points(m - 1, steps - first)
                .into_iter()
                .map(move |mut rest| {
                    rest.insert(0, first);
                    rest
                })
        })
        .collect()
}

fn shannon_entropy(probs: impl IntoIterator<Item = f64>) -> f64 {
    probs
        .into_iter()
        .filter(|&p| p > 1e-9)
        .map(|p| -p * p.ln())
        .sum::<f64>()
        .max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simplex_grid_covers_every_split() {
        let points = simplex_points(3, 20);
        assert_eq!(
            points.len(),
            231,
            "C(22, 2) splits of 20 units over 3 members"
        );
        assert!(points.iter().all(|p| p.iter().sum::<usize>() == 20));
    }

    #[test]
    fn pooled_decision_takes_its_members_time_together_and_keeps_multi_label() {
        let q = Question::new_choice("Tags", vec!["refund".into(), "outage".into()]);
        let questions = BTreeMap::from([("tags".to_string(), q)]);
        let decision = |model: &str, refund: f64, outage: f64, latency_ms: f64| DecisionResult {
            model: model.into(),
            answers: BTreeMap::from([(
                "tags".to_string(),
                DecisionAnswer {
                    qtype: QuestionType::Choice,
                    choice: Some("refund".into()),
                    selected_labels: Some(vec!["refund".into()]),
                    score: None,
                    noul: None,
                    confidence: 0.5,
                    probabilities: BTreeMap::from([
                        ("refund".to_string(), refund),
                        ("outage".to_string(), outage),
                    ]),
                    act_probability: None,
                    logits: None,
                    evidence: None,
                },
            )]),
            input_tokens: 10,
            latency_ms,
        };
        let (a, b) = (
            decision("a", 0.9, 0.2, 5.0),
            decision("mock:b", 0.5, 0.6, 7.0),
        );
        let pooled = pool_decision("ensemble:x", 0.4, &[(0.5, &a), (0.5, &b)], &questions);
        assert_eq!(pooled.model, "mock:ensemble:x");
        // Members run one after another on a GPU: the pool costs what its members cost together.
        assert_eq!((pooled.latency_ms, pooled.input_tokens), (12.0, 20));
        let ans = &pooled.answers["tags"];
        // Independent label probabilities: 0.7 and 0.4 both reach the 0.4 threshold.
        assert_eq!(
            ans.selected_labels.as_deref(),
            Some(&["refund".into(), "outage".into()][..])
        );
        let back: Vec<f64> = ans
            .logits
            .as_ref()
            .unwrap()
            .iter()
            .map(|z| 1.0 / (1.0 + (-z).exp()))
            .collect();
        assert!(
            (back[0] - 0.7).abs() < 1e-4 && (back[1] - 0.4).abs() < 1e-4,
            "{back:?}"
        );
    }

    #[test]
    fn disagreement_is_mutual_information() {
        let a = BTreeMap::from([("x".to_string(), 1.0), ("y".to_string(), 0.0)]);
        let b = BTreeMap::from([("x".to_string(), 0.0), ("y".to_string(), 1.0)]);
        let pooled = linear_pool(&[(0.5, a.clone()), (0.5, b)]);
        // Two certain members that disagree: the pool is uniform, so MI = ln 2.
        let mi = shannon_entropy(pooled.values().copied());
        assert!((mi - 2f64.ln()).abs() < 1e-9);
        let same = linear_pool(&[(0.5, a.clone()), (0.5, a)]);
        assert!(shannon_entropy(same.values().copied()).abs() < 1e-9);
    }
}
