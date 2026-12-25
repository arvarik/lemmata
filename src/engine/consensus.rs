use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;

use super::attest::model_provenance_id;
use super::classifier::{ClassifierConfig, LayaClassifier, confidence_from_probs};
use super::eval::{InvalidLabel, P_FLOOR, QuestionJudge};
use super::hierarchical::deciding_answers;
use super::metrics::{label_warning, resolve_ground_truth_for_question};
use super::probe::probe_labels;
use crate::datasource::DataItem;
use crate::model::{DecisionAnswer, DecisionResult, ModelSpec, Question, QuestionType};
use crate::ui::clean;

/// Whether the members agree on an item or question.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConsensusStatus {
    Agreed,
    Disputed,
}

impl ConsensusStatus {
    pub fn badge(&self) -> &'static str {
        match self {
            Self::Agreed => "AGREED",
            Self::Disputed => "DISPUTED",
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
    /// The time of the members with a weight above 0 together, because they run one after another.
    /// It is the latency of the same decision with `--ensemble`.
    pub total_latency_ms: f64,
}

/// Member weights fitted on labelled data.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeightFit {
    pub checkpoints: Vec<String>,
    pub weights: Vec<f64>,
    /// Mean [`Judged::nll`](crate::engine::eval::Judged::nll) of the pool's answers with the
    /// fitted weights.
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
    /// Each member's [`model_provenance_id`], whose `@` fingerprint covers its weights and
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
    /// The names with a fingerprint, also for a built-in checkpoint.
    ids: Vec<String>,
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
        let names: Vec<String> = members.iter().map(ModelSpec::display_model_id).collect();
        let id = |(spec, name): (&ModelSpec, &String)| match spec.is_custom_or_adapted() {
            true => name.clone(),
            false => model_provenance_id(spec).unwrap_or_else(|_| name.clone()),
        };
        Self {
            ids: members.iter().zip(&names).map(id).collect(),
            names,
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
    /// the pool's decisions, receipts, and cache entries. It ends in `+remote` when a member is on
    /// a server.
    pub fn id(&self) -> String {
        self.id_over(&self.ids)
    }

    /// Whether `recorded`, the ensemble that a policy names, is this one. Lemmata 0.1.6 left the
    /// SHA-256 of the members' weights out of the id.
    pub fn is_recorded_as(&self, recorded: &str) -> bool {
        let old = self.members.iter().map(ModelSpec::display_model_id_v016);
        recorded == self.id() || recorded == self.id_over(&old.collect::<Vec<_>>())
    }

    fn id_over(&self, member_ids: &[String]) -> String {
        let canonical = serde_json::json!({ "member_ids": member_ids, "weights": self.weights });
        let digest = crate::engine::attest::to_hex(&Sha256::digest(canonical.to_string()));
        let remote = self
            .active()
            .iter()
            .any(|(_, m)| m.config().remote.is_some());
        let remote = if remote { "+remote" } else { "" };
        format!("ensemble:{}{remote}", &digest[..12])
    }

    /// This ensemble as a file, with its members as `-c` took them.
    pub fn to_file(&self, members: Vec<String>, fit: Option<EnsembleFit>) -> EnsembleFile {
        EnsembleFile {
            version: 1,
            members,
            member_ids: self.ids.clone(),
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
                ModelSpec::resolve_in_file(&rebase_member(m, dir), path)
                    .with_context(|| format!("Ensemble member {m} in {}", path.display()))
            })
            .collect::<Result<Vec<_>>>()?;
        for ((member, was), spec) in file.members.iter().zip(&file.member_ids).zip(&specs) {
            if !spec.is_recorded_as(was)? {
                bail!(
                    "Ensemble member {member} changed since {} was written: it was {was} and is now {}. Fit the ensemble again with `lemmata ensemble --export-ensemble`.",
                    path.display(),
                    model_provenance_id(spec)?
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
                cfg.cost_weights.clear();
                cfg.local_weights_path = None;
                cfg.adapter_path = None;
                cfg.is_custom_model = true;
                cfg.multi_label = active.iter().any(|(_, c)| c.config().multi_label);
            }
            cfg
        };
        // The pool asks its members, and this config is not one of them.
        cfg.remote = None;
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
        let runs = if active.iter().all(|(_, clf)| clf.config().asks_server()) {
            use rayon::prelude::*;
            active
                .par_iter()
                .map(|(_, clf)| clf.classify_batch(items, questions))
                .collect::<Result<Vec<_>>>()?
        } else {
            crate::model::native::map_items(&active, |(_, clf)| {
                clf.classify_batch(items, questions)
            })
            .into_iter()
            .collect::<Result<Vec<_>>>()?
        };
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
        if self
            .classifiers
            .iter()
            .all(|clf| clf.config().asks_server())
        {
            use rayon::prelude::*;
            return self
                .classifiers
                .par_iter()
                .map(|clf| clf.classify_batch(items, questions))
                .collect();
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
        let id = self.id();
        let threshold = self
            .active()
            .first()
            .map_or(0.5, |(_, clf)| clf.config().multi_label_threshold);
        (0..items.len())
            .into_par_iter()
            .map(|n| {
                let runs = self.weights.iter().zip(members).filter(|(w, _)| **w > 0.0);
                let decisions: Vec<_> = runs.map(|(w, run)| (*w, &run[n].1)).collect();
                let served = pool_decision(&id, threshold, &decisions, questions);
                self.pool_item(&items[n].id, n, questions, members, &served)
            })
            .collect()
    }

    fn pool_item(
        &self,
        item_id: &str,
        item_idx: usize,
        questions: &BTreeMap<String, Question>,
        members: &MemberResults,
        served: &DecisionResult,
    ) -> ConsensusResult {
        let mut q_consensus_map = BTreeMap::new();

        for (qid, q) in questions {
            let mut votes: BTreeMap<String, String> = BTreeMap::new();
            let mut member_probs: Vec<(f64, BTreeMap<String, f64>)> = Vec::new();
            for (c_idx, name) in self.names.iter().enumerate() {
                let (_, dec) = &members[c_idx][item_idx];
                if let Some(ans) = dec.answers.get(qid) {
                    let pred = if let Some(c) = &ans.choice {
                        c.clone()
                    } else if let Some(s) = ans.score {
                        format!("{:.0}", s.round())
                    } else if let Some(n) = ans.noul {
                        (n >= 0.5).to_string()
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

            let labels = probe_labels(q);
            let (best_label, best_p) = labels
                .iter()
                .chain(pooled.keys())
                .filter_map(|l| Some((l.clone(), *pooled.get(l)?)))
                .reduce(|best, next| if next.1 > best.1 { next } else { best })
                .unwrap_or_else(|| ("unknown".to_string(), 0.0));
            let k = pooled.len().max(2) as f64;
            // Chance-corrected confidence: 0 at a uniform pool, 1 at certainty.
            let consensus_confidence =
                ((best_p - (1.0 - best_p) / (k - 1.0)).max(0.0) * 10000.0).round() / 10000.0;

            let status = if disagreement > self.disagreement_threshold {
                ConsensusStatus::Disputed
            } else {
                ConsensusStatus::Agreed
            };

            // The answer that the pool serves. Of a label set, the most probable label.
            let answer = served.answers.get(qid);
            let prediction = match q.qtype {
                QuestionType::Choice => answer
                    .filter(|a| a.selected_labels.is_none())
                    .and_then(|a| a.choice.clone())
                    .unwrap_or(best_label),
                QuestionType::Score => {
                    let expected: f64 = pooled
                        .iter()
                        .filter_map(|(k, &p)| k.parse::<f64>().ok().map(|v| v * p))
                        .sum();
                    format!("{expected:.2}")
                }
                QuestionType::Noul => format!("{:.4}", answer.and_then(|a| a.noul).unwrap_or(0.0)),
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

        let decides = deciding_answers(&served.answers);
        let disputed = |q: &QuestionConsensus| {
            q.status == ConsensusStatus::Disputed && decides.contains_key(q.qid.as_str())
        };
        ConsensusResult {
            item_id: item_id.to_string(),
            overall_status: if q_consensus_map.values().any(disputed) {
                ConsensusStatus::Disputed
            } else {
                ConsensusStatus::Agreed
            },
            questions: q_consensus_map,
            total_latency_ms: (served.latency_ms * 100.0).round() / 100.0,
        }
    }

    /// Search the weight simplex in steps of 0.05 for the weights with the lowest
    /// [`WeightFit::log_loss`] on the labelled decisions, of every question type.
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
        // The pooled probabilities that the loss takes the log of: what each member gives for one,
        // and its share of its decision's loss. A pooled probability is the weighted mean of the
        // members', so no answer is pooled or judged again for each weighting.
        let mut terms: Vec<(Vec<f64>, f64)> = Vec::new();
        let mut labelled_decisions = 0;
        let mut invalid = Vec::new();
        for (qid, q) in questions {
            // The pool serves without cost weights.
            let judge = QuestionJudge::new(qid, q, &BTreeMap::new());
            for (i, item) in items.iter().enumerate() {
                let gold = match judge.gold(resolve_ground_truth_for_question(
                    item.ground_truth.as_ref(),
                    qid,
                    q,
                    questions.len(),
                )) {
                    Ok(Some(gold)) => gold,
                    Ok(None) => continue,
                    // A label that is no option costs every weighting the same: it says nothing
                    // about the members, and only inflates the loss.
                    Err(reason) => {
                        invalid.push(InvalidLabel {
                            item_id: item.id.clone(),
                            question_id: qid.clone(),
                            reason,
                        });
                        continue;
                    }
                };
                let answers = members.iter().map(|run| run[i].1.answers.get(qid));
                let Some(answers) = answers.collect::<Option<Vec<&DecisionAnswer>>>() else {
                    continue;
                };
                // The pool answers with a set when a member does. Without one, it gives a gold set
                // no probability.
                let labels = match gold.labels.as_slice() {
                    _ if answers.iter().any(|a| a.selected_labels.is_some()) => {
                        0..judge.labels().len()
                    }
                    &[one] => one..one + 1,
                    _ => continue,
                };
                for l in labels.clone() {
                    let label = &judge.labels()[l];
                    let p = answers.iter().map(|a| {
                        let p = a.probabilities.get(label).copied().unwrap_or(0.0);
                        if gold.labels.contains(&l) { p } else { 1.0 - p }
                    });
                    terms.push((p.collect(), 1.0 / labels.len() as f64));
                }
                labelled_decisions += 1;
            }
        }
        if let Some(warning) = label_warning(&invalid) {
            crate::ui::warn(&warning);
        }
        if labelled_decisions == 0 {
            bail!(
                "--fit-weights found no decision to fit on: no item has a label that its question in the schema takes"
            );
        }

        let log_loss = |w: &[f64]| {
            let term = |(row, share): &(Vec<f64>, f64)| {
                let p: f64 = row.iter().zip(w).map(|(p, w)| p * w).sum();
                -p.max(P_FLOOR).ln() * share
            };
            terms.iter().map(term).sum::<f64>() / labelled_decisions as f64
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
            labelled_decisions,
        })
    }

    pub fn print_report(results: &[ConsensusResult]) {
        use crate::ui::term::{self, Cell, ColorMode, Column, Report, Table, Verdict};

        let mut table = Table::new([
            Column::left("Item"),
            Column::left("Question"),
            Column::left("Decision"),
            Column::right("Conf"),
            Column::right("MI"),
            Column::left("Status"),
        ]);

        let mut agreed_count = 0usize;
        let mut disputed_count = 0usize;
        for res in results {
            for (qid, qc) in &res.questions {
                let status_cell = match qc.status {
                    ConsensusStatus::Agreed => {
                        agreed_count += 1;
                        Cell::status(Verdict::Pass, "agreed")
                    }
                    ConsensusStatus::Disputed => {
                        disputed_count += 1;
                        Cell::status(Verdict::Warn, "disputed")
                    }
                };
                table.row([
                    Cell::text(clean(&res.item_id)),
                    Cell::text(qid),
                    Cell::text(&qc.consensus_prediction),
                    Cell::text(term::fmt_pct(qc.consensus_confidence)),
                    Cell::text(term::fmt_score(qc.disagreement)),
                    status_cell,
                ]);
            }
        }

        let total = agreed_count + disputed_count;
        let verdict = if disputed_count > 0 {
            Verdict::Warn
        } else {
            Verdict::Pass
        };
        let rep = Report::status(
            verdict,
            format!(
                "Ensemble pooled {} decisions ({} agreed, {} disputed).",
                term::fmt_count(total as u64),
                term::fmt_count(agreed_count as u64),
                term::fmt_count(disputed_count as u64)
            ),
        )
        .table(table);
        print!("{}", rep.render(ColorMode::for_stdout()));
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
/// any member was simulated). A sole member's decision passes through unchanged.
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
    // A sum of products carries noise, which must not decide a tie.
    probabilities
        .values_mut()
        .for_each(|p| *p = (*p * 1e9).round() / 1e9);

    let labels: Vec<String> = match q.qtype {
        QuestionType::Choice => Some(crate::engine::probe::choice_labels(q))
            .filter(|l| !l.is_empty())
            .unwrap_or_else(|| probabilities.keys().cloned().collect()),
        QuestionType::Score => (0..probabilities.len()).map(|i| i.to_string()).collect(),
        QuestionType::Noul => vec!["false".into(), "true".into()],
    };
    let values = |probabilities: &BTreeMap<String, f64>| -> Vec<f64> {
        let value = |l| probabilities.get(l).copied().unwrap_or(0.0);
        labels.iter().map(value).collect()
    };
    // The answer comes from the probabilities before their rounding, which can make a tie or reach
    // a threshold. A yes/no answer is read off its rounded probability, so that stays below 0.5.
    let exact = values(&probabilities);
    let best = (0..exact.len()).fold(0, |b, i| if exact[i] > exact[b] { i } else { b });
    probabilities.values_mut().for_each(|p| *p = round4(*p));
    if q.qtype == QuestionType::Noul
        && exact[1] < 0.5
        && let Some(yes) = probabilities.get_mut("true")
    {
        *yes = yes.min(0.4999);
    }
    let probs = values(&probabilities);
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
                .zip(&exact)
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
    // A member with a signal of its own that would rather not decide sends the item to a person,
    // also when the others are sure. The option to abstain is one of the pooled ones.
    let signals = members.iter().filter(|(w, _)| *w > 0.0);
    let signals = signals.filter_map(|(_, a)| Some(a.abstained? && !q.picks_abstain(a)));
    let abstained = signals.reduce(|a, b| a || b);
    let act = (0.05 + 0.9 * (1.0 - negentropy)).clamp(0.0, 1.0);
    let mut answer = DecisionAnswer {
        qtype: q.qtype,
        choice,
        selected_labels,
        score,
        noul,
        confidence: round4((0.25 * negentropy + 0.75 * margin).clamp(0.0, 1.0)),
        probabilities,
        act_probability: Some(if abstained == Some(true) {
            1.0
        } else {
            round4(act)
        }),
        logits: Some(logits),
        evidence: heaviest.1.evidence.clone(),
        abstained,
        ..Default::default()
    };
    q.note_abstention(&mut answer);
    answer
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
    use crate::model::Checkpoint;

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
                    ..Default::default()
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

    fn given(q: &Question, probabilities: &[(&str, f64)]) -> DecisionAnswer {
        DecisionAnswer {
            qtype: q.qtype,
            choice: None,
            selected_labels: None,
            score: None,
            noul: None,
            confidence: 0.5,
            probabilities: probabilities
                .iter()
                .map(|(l, p)| (l.to_string(), *p))
                .collect(),
            act_probability: None,
            logits: None,
            evidence: None,
            ..Default::default()
        }
    }

    /// Two members give three gold probabilities 0.9, 0.9, 0.2 and 0.3, 0.3, 0.9. The loss
    /// -(2 ln(0.3 + 0.6w) + ln(0.9 - 0.7w)) / 3 is lowest at w = 0.87 / 1.26 = 0.69, so at 0.70 on
    /// the grid, where it is -(2 ln 0.72 + ln 0.41) / 3 = 0.516202. The three are one question's on
    /// three items, or one label set's three labels.
    #[test]
    fn weights_fit_the_nll_of_the_pool_for_every_question_type() {
        let labels = |l: &[&str]| l.iter().map(|l| l.to_string()).collect::<Vec<_>>();
        let schema = BTreeMap::from([
            (
                "choice".to_string(),
                Question::new_choice("?", labels(&["b", "a"])),
            ),
            ("noul".to_string(), Question::new_noul("?")),
            (
                "score".to_string(),
                Question::new_score("?", labels(&["low", "mid", "high"])),
            ),
            (
                "tags".to_string(),
                Question::new_choice("?", labels(&["x", "y", "z"])),
            ),
        ]);
        let gold = [
            serde_json::json!({"choice": "A", "noul": "yes", "score": 1, "tags": ["y", "x"]}),
            serde_json::json!({"choice": "a", "noul": true, "score": 1.0, "tags": null}),
            serde_json::json!({"choice": " a ", "noul": 0, "score": "1", "tags": ["no option"]}),
        ];
        let items: Vec<DataItem> = gold
            .iter()
            .enumerate()
            .map(|(i, gold)| {
                DataItem::new(i.to_string(), "text".into(), "test")
                    .with_ground_truth(serde_json::from_value(gold.clone()).unwrap())
            })
            .collect();
        let member = |p: [f64; 3]| -> Vec<(String, DecisionResult)> {
            let answers = |i: usize| {
                let (p, rest) = (p[i], (1.0 - p[i]) / 2.0);
                let yes = if i == 2 { 1.0 - p } else { p };
                let tags = &schema["tags"];
                [
                    given(&schema["choice"], &[("a", p), ("b", 1.0 - p)]),
                    given(&schema["noul"], &[("true", yes), ("false", 1.0 - yes)]),
                    given(&schema["score"], &[("0", rest), ("1", p), ("2", rest)]),
                    DecisionAnswer {
                        selected_labels: Some(vec!["x".into()]),
                        ..given(tags, &[("x", 0.0), ("y", 0.0), ("z", 0.0)])
                    },
                ]
            };
            (0..3)
                .map(|i| {
                    let mut answers: BTreeMap<_, _> =
                        schema.keys().cloned().zip(answers(i)).collect();
                    let tags = [("x", p[0]), ("y", p[1]), ("z", 1.0 - p[2])];
                    answers.get_mut("tags").unwrap().probabilities =
                        tags.map(|(l, p)| (l.to_string(), p)).into();
                    let result = DecisionResult {
                        model: "m".into(),
                        answers,
                        input_tokens: 1,
                        latency_ms: 1.0,
                    };
                    (i.to_string(), result)
                })
                .collect()
        };
        let members = vec![member([0.9, 0.9, 0.2]), member([0.3, 0.3, 0.9])];
        let engine = || ConsensusEngine::new([Checkpoint::English, Checkpoint::DebertaV3ZeroShot]);
        let mut checks: Vec<(BTreeMap<String, Question>, usize)> = schema
            .iter()
            .map(|(id, q)| {
                let decisions = if id == "tags" { 1 } else { 3 };
                (BTreeMap::from([(id.clone(), q.clone())]), decisions)
            })
            .collect();
        checks.push((schema.clone(), 10));
        for (questions, decisions) in checks {
            let what = questions.keys().cloned().collect::<Vec<_>>().join("+");
            let fit = engine().fit_weights(&items, &questions, &members).unwrap();
            assert_eq!(fit.labelled_decisions, decisions, "{what}");
            assert!((fit.weights[0] - 0.7).abs() < 1e-9, "{what}: {fit:?}");
            assert!((fit.log_loss - 0.516202).abs() < 1e-6, "{what}: {fit:?}");

            // The same number from the pool's own answers, which have 4 decimals.
            let (mut nll, mut n) = (0.0, 0);
            for (i, item) in items.iter().enumerate() {
                let decisions = [(0.7, &members[0][i].1), (0.3, &members[1][i].1)];
                let pooled = pool_decision("p", 0.5, &decisions, &questions);
                for (id, q) in &questions {
                    let judge = QuestionJudge::new(id, q, &BTreeMap::new());
                    let gold = item.ground_truth.as_ref().unwrap().get(id);
                    if let Ok(Some(gold)) = judge.gold(gold) {
                        let judged = judge.judge(&pooled.answers[id], &gold).unwrap();
                        nll += judged.nll.unwrap();
                        n += 1;
                    }
                }
            }
            assert!((nll / f64::from(n) - fit.log_loss).abs() < 1e-3, "{what}");
        }

        // An answer has 4 decimals, so a gold label at 0.0000 costs -ln 0.00005 = 9.9035 nats.
        let noul = BTreeMap::from([("noul".to_string(), schema["noul"].clone())]);
        let wrong = vec![member([0.0; 3]), member([0.0; 3])];
        let fit = engine().fit_weights(&items, &noul, &wrong).unwrap();
        assert!((fit.log_loss - 9.9035).abs() < 1e-4, "{fit:?}");
    }

    #[test]
    fn a_dispute_about_a_node_that_the_item_does_not_reach_is_none() {
        let choice = |a: &str, b: &str| Question::new_choice("?", vec![a.into(), b.into()]);
        let questions = BTreeMap::from([
            ("coarse".to_string(), choice("cards", "loans")),
            ("cards".to_string(), choice("pin", "lost")),
            ("loans".to_string(), choice("rate", "early")),
        ]);
        let member = |cards: f64, loans: f64| {
            let ps = [("coarse", 0.9), ("cards", cards), ("loans", loans)];
            let answers = ps.map(|(id, p)| {
                let q = &questions[id];
                let options = probe_labels(q);
                let ps = [(options[0].as_str(), p), (options[1].as_str(), 1.0 - p)];
                (id.to_string(), given(q, &ps))
            });
            let result = DecisionResult {
                model: "m".into(),
                answers: answers.into(),
                input_tokens: 1,
                latency_ms: 1.0,
            };
            vec![("i".to_string(), result)]
        };
        let items = [DataItem::new("i", "text".into(), "test")];
        let engine = ConsensusEngine::new([Checkpoint::English, Checkpoint::DebertaV3ZeroShot]);
        for (other, status) in [
            (member(0.99, 0.01), ConsensusStatus::Agreed),
            (member(0.01, 0.99), ConsensusStatus::Disputed),
        ] {
            let members: MemberResults = vec![member(0.99, 0.99), other];
            let pooled = &engine.pool(&items, &questions, &members)[0];
            assert_eq!(pooled.overall_status, status, "{pooled:?}");
        }
    }

    /// `pool` and `pool_decision` report one decision, so they must agree: 0.5 is true, a tie goes
    /// to the first label of the schema, and the time is the sum over the members that run.
    #[test]
    fn a_pooled_result_is_the_decision_that_the_pool_serves() {
        let q = Question::new_choice("?", vec!["m".into(), "a".into(), "z".into()]);
        let questions = BTreeMap::from([
            ("noul".to_string(), Question::new_noul("?")),
            ("which".to_string(), q.clone()),
        ]);
        let member = |latency_ms: f64| {
            let noul = DecisionAnswer {
                noul: Some(0.5),
                ..given(&questions["noul"], &[("true", 0.5), ("false", 0.5)])
            };
            let which = given(&q, &[("a", 0.3), ("m", 0.3), ("z", 0.3)]);
            DecisionResult {
                model: "m".into(),
                answers: [("noul".to_string(), noul), ("which".to_string(), which)].into(),
                input_tokens: 1,
                latency_ms,
            }
        };
        let runs = [member(5.0), member(7.25)];
        let items = [DataItem::new("i", "text".into(), "test")];
        let members: MemberResults = runs.iter().map(|r| vec![("i".into(), r.clone())]).collect();
        for (weights, latency_ms) in [([0.5, 0.5], 12.25), ([0.0, 1.0], 7.25)] {
            let engine = ConsensusEngine::new([Checkpoint::English, Checkpoint::DebertaV3ZeroShot])
                .with_weights(weights.to_vec())
                .unwrap();
            let pooled = &engine.pool(&items, &questions, &members)[0];
            assert_eq!(pooled.total_latency_ms, latency_ms);
            let votes = pooled.questions["noul"].checkpoint_votes.values();
            assert!(votes.clone().all(|v| v == "true"), "{votes:?}");
            assert_eq!(pooled.questions["which"].consensus_prediction, "m");
        }
        let served = pool_decision("p", 0.5, &[(0.5, &runs[0]), (0.5, &runs[1])], &questions);
        assert_eq!(served.latency_ms, 12.25);
        assert_eq!(served.answers["which"].choice.as_deref(), Some("m"));

        // The rounding makes a tie of 0.399975 and 0.4, and a yes of 0.499975. The answer comes
        // before it. A sole member's answer passes through, with its own pick on such a tie.
        let near = |yes: f64, m: f64| {
            let mut run = member(1.0);
            let which = DecisionAnswer {
                choice: Some("a".into()),
                ..given(&q, &[("m", m), ("a", 0.4), ("z", 0.2)])
            };
            let noul = DecisionAnswer {
                noul: Some(yes),
                ..given(&questions["noul"], &[("true", yes), ("false", 0.5)])
            };
            run.answers = [("noul".to_string(), noul), ("which".to_string(), which)].into();
            run
        };
        let runs = [near(0.4999, 0.3999), near(0.5, 0.4)];
        let members: MemberResults = runs.iter().map(|r| vec![("i".into(), r.clone())]).collect();
        for (weights, yes) in [([0.25, 0.75], "0.4999"), ([0.0, 1.0], "0.5000")] {
            let engine = ConsensusEngine::new([Checkpoint::English, Checkpoint::DebertaV3ZeroShot])
                .with_weights(weights.to_vec())
                .unwrap();
            let pooled = &engine.pool(&items, &questions, &members)[0].questions;
            assert_eq!(pooled["which"].consensus_prediction, "a", "{weights:?}");
            assert_eq!(pooled["noul"].consensus_prediction, yes);
        }
        let served = pool_decision("p", 0.5, &[(0.25, &runs[0]), (0.75, &runs[1])], &questions);
        assert_eq!(served.answers["which"].choice.as_deref(), Some("a"));
        assert_eq!(served.answers["noul"].noul, Some(0.4999));
        assert_eq!(served.answers["noul"].probabilities["true"], 0.4999);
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
