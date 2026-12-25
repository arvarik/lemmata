use anyhow::{Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::datasource::DataItem;
use crate::datasource::file::named_question;
use crate::engine::cache::{DecisionCache, compute_schema_hash};
use crate::engine::classifier::LayaClassifier;
use crate::engine::eval::{EvalEngine, EvalOptions, Evaluation, TaxonomyMetrics};
use crate::engine::probe::probe_labels;
use crate::model::{
    DecisionAnswer, DecisionResult, HierarchicalNode, HierarchicalSchema, Question, QuestionType,
};

/// Nested taxonomies deeper than this stop expanding.
const MAX_DEPTH: usize = 10;

/// Untimed passes before a benchmark, as `lemmata bench` runs by default.
const WARMUP_PASSES: usize = 3;

/// The id of a taxonomy's root question, as in its file. Every other node has its path as its id.
const ROOT_ID: &str = "coarse";

/// The question that all leaves of a taxonomy answer together. A label that is no path of the tree
/// stays under this id.
const LEAF_ID: &str = "taxonomy";

/// The names of the levels in a label, from the root. `taxonomy run` calls the second `level_1`.
const LEVELS: [&str; 12] = [
    ROOT_ID, "fine", "level_1", "level_2", "level_3", "level_4", "level_5", "level_6", "level_7",
    "level_8", "level_9", "level_10",
];

/// A single step in a hierarchical routing trajectory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HierarchicalStep {
    pub level: usize,
    pub stage_name: String,
    pub question_instructions: String,
    pub chosen_option: String,
    pub confidence: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub act_probability: Option<f64>,
    pub probabilities: BTreeMap<String, f64>,
    pub latency_ms: f64,
    /// Whether the model did not decide here: the path ends in the option to abstain, or the model
    /// has a signal of its own, and then the path goes on with its best guess. `None` where it cannot
    /// say so.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abstained: Option<bool>,
}

/// The end-to-end outcome of hierarchical coarse-to-fine classification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HierarchicalDecisionResult {
    pub item_id: Option<String>,
    pub input_text: String,
    pub path: Vec<String>,
    pub formatted_path: String,
    pub final_choice: String,
    /// The product of the probabilities on the path: the probability of the leaf.
    pub compound_confidence: f64,
    /// What `--path-threshold` reads: the geometric mean of the probabilities on the path, so a
    /// deep path is not below a shallow one for its length alone. With `--raw-path-product`, the
    /// same as `compound_confidence`.
    #[serde(default)]
    pub path_score: f64,
    pub coarse_confidence: f64,
    pub fine_confidence: Option<f64>,
    pub steps: Vec<HierarchicalStep>,
    pub total_latency_ms: f64,
    pub escalated: bool,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub escalation_reason: Option<String>,
    pub cache_hit: bool,
}

/// Benchmark statistics for hierarchical classification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HierarchicalBenchResult {
    pub total_samples: usize,
    pub iterations: usize,
    pub avg_coarse_latency_ms: f64,
    pub avg_fine_latency_ms: f64,
    pub avg_total_latency_ms: f64,
    pub escalation_rate: f64,
    pub completion_rate: f64,
    pub avg_compound_confidence: f64,
    pub throughput_qps: f64,
}

/// One scored path through the taxonomy.
struct Candidate {
    probability: f64,
    steps: Vec<HierarchicalStep>,
}

impl Candidate {
    fn labels(&self) -> Vec<String> {
        self.steps.iter().map(|s| s.chosen_option.clone()).collect()
    }

    /// Whether the model abstained at a node of the path.
    fn abstained(&self) -> Option<bool> {
        let said = self.steps.iter().filter_map(|s| s.abstained);
        said.reduce(|a, b| a || b)
    }
}

/// What the beam found for one text.
#[derive(Default)]
struct Routed {
    candidates: Vec<Candidate>,
    /// The probability of every option of every question that was asked, by its path.
    reached: BTreeMap<String, f64>,
    model: String,
    input_tokens: usize,
    /// An answer did not come from the cache.
    missed: bool,
}

/// Classifies text against a label taxonomy. At each level it follows the top `beam` options,
/// scores each path as the product of its probabilities, and returns the best path.
pub struct HierarchicalRouter {
    schema: HierarchicalSchema,
    classifier: LayaClassifier,
    beam: usize,
    path_threshold: f64,
    raw_path_product: bool,
    cache: Option<Arc<Mutex<DecisionCache>>>,
}

impl HierarchicalRouter {
    pub fn new(schema: HierarchicalSchema, classifier: LayaClassifier) -> Self {
        Self {
            schema,
            classifier,
            beam: 2,
            path_threshold: 0.50,
            raw_path_product: false,
            cache: None,
        }
    }

    /// Follow the top `beam` options at each level. 1 is the greedy top-down router.
    pub fn with_beam(mut self, beam: usize) -> Self {
        self.beam = beam.max(1);
        self
    }

    /// Escalate an item when the score of its best path is below `threshold`.
    pub fn with_path_threshold(mut self, threshold: f64) -> Self {
        self.path_threshold = threshold;
        self
    }

    /// Score a path by the product of its probabilities, which falls with its length, and not by
    /// their geometric mean.
    pub fn with_raw_path_product(mut self, raw: bool) -> Self {
        self.raw_path_product = raw;
        self
    }

    pub fn with_cache(mut self, cache: Arc<Mutex<DecisionCache>>) -> Self {
        self.cache = Some(cache);
        self
    }

    pub fn schema(&self) -> &HierarchicalSchema {
        &self.schema
    }

    /// Route one text through the taxonomy.
    pub fn route_text(
        &self,
        text: &str,
        item_id: Option<String>,
    ) -> Result<HierarchicalDecisionResult> {
        let clean_text = text.trim();
        let start = Instant::now();
        let mut routed = self.explore(clean_text)?;
        let best = best_path(&mut routed)?;

        let path = best.labels();
        let path_score = self.path_score(&best);
        let abstained = best.abstained() == Some(true);
        let escalated = abstained || path_score < self.path_threshold;
        Ok(HierarchicalDecisionResult {
            item_id,
            input_text: clean_text.to_string(),
            formatted_path: path.join(" -> "),
            final_choice: path.last().cloned().unwrap_or_default(),
            compound_confidence: (best.probability * 10000.0).round() / 10000.0,
            path_score,
            coarse_confidence: best.steps.first().map_or(0.0, |s| s.confidence),
            fine_confidence: (best.steps.len() > 1)
                .then(|| best.steps.last().map_or(0.0, |s| s.confidence)),
            path,
            steps: best.steps,
            total_latency_ms: start.elapsed().as_secs_f64() * 1000.0,
            escalated,
            status: if escalated { "ESCALATED" } else { "COMPLETED" }.to_string(),
            escalation_reason: escalated.then(|| match abstained {
                true => "The model abstained".to_string(),
                false => format!(
                    "Path score {path_score:.4} is below the threshold {:.4}",
                    self.path_threshold
                ),
            }),
            cache_hit: self.cache.is_some() && !routed.missed,
        })
    }

    /// What the threshold reads, with 4 decimals as the output shows it. It does not choose the
    /// path: the product does, because the most probable leaf is right most often.
    fn path_score(&self, path: &Candidate) -> f64 {
        let score = match self.raw_path_product {
            true => path.probability,
            false => path.probability.powf(1.0 / path.steps.len().max(1) as f64),
        };
        (score * 10000.0).round() / 10000.0
    }

    /// Every path that the beam reaches for `text`.
    fn explore(&self, text: &str) -> Result<Routed> {
        let mut out = Routed::default();
        let root = Candidate {
            probability: 1.0,
            steps: Vec::new(),
        };
        self.expand(text, &self.schema, root, &mut out)?;
        Ok(out)
    }

    /// Score the top `beam` options of `node.coarse`, then expand each one into its branch.
    fn expand(
        &self,
        text: &str,
        node: &HierarchicalSchema,
        path: Candidate,
        out: &mut Routed,
    ) -> Result<()> {
        if path.steps.len() >= MAX_DEPTH {
            out.candidates.push(path);
            return Ok(());
        }
        for path in self.ask(text, &node.coarse, self.beam, &path, out)? {
            let label = path.steps.last().map_or("", |s| s.chosen_option.as_str());
            match node.branch(label) {
                None => out.candidates.push(path),
                // A leaf question ends the path, so only its best option can win.
                Some(HierarchicalNode::Leaf(question)) => {
                    let best = self.ask(text, question, 1, &path, out)?;
                    out.candidates.extend(best);
                }
                Some(HierarchicalNode::Subtree(sub)) => self.expand(text, sub, path, out)?,
            }
        }
        Ok(())
    }

    /// Ask the question of the node at the end of `path`, and go on with its `k` best options.
    fn ask(
        &self,
        text: &str,
        question: &Question,
        k: usize,
        path: &Candidate,
        out: &mut Routed,
    ) -> Result<Vec<Candidate>> {
        let labels = path.labels();
        let (answer, latency_ms) = self.classify(text, &labels, question, out)?;
        for (label, p) in &answer.probabilities {
            let option = child(&labels, label).join("/");
            out.reached.insert(option, path.probability * p);
        }
        let options = top_options(&answer, k).into_iter();
        Ok(options
            .map(|(label, p)| {
                let mut steps = path.steps.clone();
                let next = step(steps.len(), question, &label, p, &answer, latency_ms);
                steps.push(next);
                Candidate {
                    probability: path.probability * p,
                    steps,
                }
            })
            .collect())
    }

    /// Classify `text` against the question of the node at `path`, through the cache when one is
    /// set. The cache key is the question itself, so different taxonomies and levels never share an
    /// entry. The question has the node's id, by which a fine-tuned head finds it.
    fn classify(
        &self,
        text: &str,
        path: &[String],
        question: &Question,
        out: &mut Routed,
    ) -> Result<(DecisionAnswer, f64)> {
        let id = node_id(path);
        let questions = BTreeMap::from([(id.clone(), question.clone())]);
        let schema_hash = compute_schema_hash(&questions);
        let start = Instant::now();
        let hit = self
            .cache
            .as_ref()
            .and_then(|cache| cache.lock().ok()?.lookup(text, &schema_hash))
            .filter(|hit| hit.answers.contains_key(&id));
        let cached = hit.is_some();
        let mut result = match hit {
            Some(hit) => hit,
            None => self
                .classifier
                .classify(&Value::String(text.to_string()), &questions)?,
        };
        let latency_ms = match cached {
            true => 0.0,
            false => start.elapsed().as_secs_f64() * 1000.0,
        };
        if !cached {
            out.missed = true;
            if let Some(cache) = &self.cache
                && let Ok(mut c) = cache.lock()
            {
                c.insert(text, &schema_hash, &result);
            }
        }
        out.input_tokens += result.input_tokens;
        out.model = std::mem::take(&mut result.model);
        let answer = result
            .answers
            .remove(&id)
            .ok_or_else(|| anyhow!("Failed to extract hierarchical decision answer"))?;
        Ok((answer, latency_ms))
    }

    /// Classify a slice of DataItems in parallel using Rayon.
    pub fn classify_items(&self, items: &[DataItem]) -> Result<Vec<HierarchicalDecisionResult>> {
        let route = |item: &DataItem| {
            let text = item.state_text();
            self.route_text(&text, Some(item.id.clone()))
        };
        if self.classifier.config().asks_server() {
            use rayon::prelude::*;
            return items.par_iter().map(route).collect();
        }
        crate::model::native::map_items(items, route)
            .into_iter()
            .collect()
    }

    /// Route `items` and judge the paths. The report is the evaluation engine's, about one choice
    /// question whose options are the leaves, so its accuracy counts whole paths. `file` is where the
    /// items come from. An option that the beam did not reach has the probability 0.
    pub fn evaluate(
        &self,
        items: &[DataItem],
        file: Option<&Path>,
    ) -> Result<(Evaluation, TaxonomyMetrics)> {
        let nodes = self.schema.node_questions()?;
        let leaves: BTreeMap<String, Vec<String>> = self
            .schema
            .leaf_paths()
            .into_iter()
            .map(|mut path| {
                let leaf = path.join("/");
                // A path that ends in an abstention claims only the labels above it.
                if let Some(last) = path.pop()
                    && !nodes[&node_id(&path)].abstains_by(&last)
                {
                    path.push(last);
                }
                (leaf, path)
            })
            .collect();
        let question = Question::new_choice(
            &self.schema.coarse.instructions,
            leaves.keys().cloned().collect(),
        );
        let questions = BTreeMap::from([(LEAF_ID.to_string(), question)]);

        let mut items = items.to_vec();
        for labels in items.iter_mut().filter_map(|i| i.ground_truth.as_mut()) {
            let path = match gold_nodes(labels, &nodes) {
                Ok(path) => path
                    .into_iter()
                    .map(|(_, l)| l)
                    .collect::<Vec<_>>()
                    .join("/"),
                // The report lists it, because it is not one of the leaves.
                Err(problem) => problem,
            };
            if !path.is_empty() {
                labels.insert(LEAF_ID.to_string(), path.into());
            }
        }
        let score_item = |item: &DataItem| -> Result<(String, DecisionResult)> {
            let start = Instant::now();
            let mut routed = self.explore(item.state_text().trim())?;
            let best = best_path(&mut routed)?;
            let reached = |leaf: &String| routed.reached.get(leaf).copied().unwrap_or(0.0);
            let answer = DecisionAnswer {
                qtype: QuestionType::Choice,
                choice: Some(best.labels().join("/")),
                selected_labels: None,
                score: None,
                noul: None,
                confidence: self.path_score(&best),
                probabilities: leaves.keys().map(|l| (l.clone(), reached(l))).collect(),
                act_probability: None,
                logits: None,
                evidence: None,
                abstained: best.abstained(),
                ..Default::default()
            };
            let result = DecisionResult {
                model: routed.model,
                answers: BTreeMap::from([(LEAF_ID.to_string(), answer)]),
                input_tokens: routed.input_tokens,
                latency_ms: start.elapsed().as_secs_f64() * 1000.0,
            };
            Ok((item.id.clone(), result))
        };
        let results = if self.classifier.config().asks_server() {
            use rayon::prelude::*;
            items
                .par_iter()
                .map(score_item)
                .collect::<Result<Vec<_>>>()?
        } else {
            crate::model::native::map_items(&items, score_item)
                .into_iter()
                .collect::<Result<Vec<_>>>()?
        };

        let mut engine = EvalEngine::new(&self.classifier, EvalOptions::default());
        if let Some(file) = file {
            engine = engine.with_data_file(file)?;
        }
        let evaluation = engine.evaluate_results(&items, &questions, &results)?;
        let metrics =
            TaxonomyMetrics::measure(&evaluation.predictions, &leaves, self.path_threshold)?;
        Ok((evaluation, metrics))
    }

    /// Benchmark hierarchical routing over a test dataset.
    pub fn benchmark(
        &self,
        items: &[DataItem],
        iterations: usize,
    ) -> Result<HierarchicalBenchResult> {
        if items.is_empty() || iterations == 0 {
            bail!("Cannot benchmark with 0 items or 0 iterations");
        }
        // The first passes load the model and fill its kernels, so they are not part of the times.
        let warmup = &items[..items.len().min(5)];
        for _ in 0..WARMUP_PASSES {
            self.classify_items(warmup)?;
        }

        let total_samples = items.len() * iterations;
        let mut total_coarse_lat = 0.0;
        let mut total_fine_lat = 0.0;
        let mut total_lat = 0.0;
        let mut escalations = 0;
        let mut completions = 0;
        let mut fine_stage_count = 0;
        let mut compound_conf_sum = 0.0;

        let bench_start = Instant::now();

        for _ in 0..iterations {
            let results = self.classify_items(items)?;
            for res in results {
                total_lat += res.total_latency_ms;
                compound_conf_sum += res.compound_confidence;

                if let Some(s0) = res.steps.first() {
                    total_coarse_lat += s0.latency_ms;
                }
                if let Some(s1) = res.steps.get(1) {
                    total_fine_lat += s1.latency_ms;
                    fine_stage_count += 1;
                }

                if res.escalated {
                    escalations += 1;
                } else {
                    completions += 1;
                }
            }
        }

        let wall_time_sec = bench_start.elapsed().as_secs_f64();
        let throughput = if wall_time_sec > 0.0 {
            total_samples as f64 / wall_time_sec
        } else {
            0.0
        };

        Ok(HierarchicalBenchResult {
            total_samples,
            iterations,
            avg_coarse_latency_ms: total_coarse_lat / total_samples as f64,
            avg_fine_latency_ms: if fine_stage_count > 0 {
                total_fine_lat / fine_stage_count as f64
            } else {
                0.0
            },
            avg_total_latency_ms: total_lat / total_samples as f64,
            escalation_rate: escalations as f64 / total_samples as f64,
            completion_rate: completions as f64 / total_samples as f64,
            avg_compound_confidence: compound_conf_sum / total_samples as f64,
            throughput_qps: throughput,
        })
    }

    /// Format results as a frameless `<= 80`-column table.
    pub fn format_table(results: &[HierarchicalDecisionResult]) -> String {
        use crate::ui::term::{self, ColorMode, Column, Table};

        let mut table = Table::new([
            Column::right("#"),
            Column::left("Input Snippet"),
            Column::left("Coarse Intent"),
            Column::left("Branch Intent"),
            Column::right("Score"),
            Column::left("Status"),
            Column::right("Time"),
        ]);

        for (i, r) in results.iter().enumerate() {
            let text = crate::ui::clean(&r.input_text);
            let snippet: String = text.chars().take(20).collect();
            let snippet = if text.chars().count() > 20 {
                format!("{snippet}…")
            } else {
                snippet
            };
            let coarse = r
                .steps
                .first()
                .map(|s| format!("{}:{:.2}", s.chosen_option, s.confidence))
                .or_else(|| {
                    r.path
                        .first()
                        .map(|p| format!("{p}:{:.2}", r.coarse_confidence))
                })
                .unwrap_or_else(|| term::DASH.into());
            let fine = r
                .steps
                .get(1)
                .map(|s| format!("{}:{:.2}", s.chosen_option, s.confidence))
                .or_else(|| {
                    r.path.get(1).map(|p| {
                        format!(
                            "{p}:{:.2}",
                            r.fine_confidence.unwrap_or(r.compound_confidence)
                        )
                    })
                })
                .unwrap_or_else(|| term::DASH.into());

            table.row([
                (i + 1).to_string(),
                snippet,
                coarse,
                fine,
                term::fmt_score(r.path_score),
                r.status.clone(),
                term::fmt_ms(r.total_latency_ms),
            ]);
        }

        table.render(ColorMode::for_stdout())
    }

    /// Format results as CSV string.
    pub fn format_csv(results: &[HierarchicalDecisionResult]) -> String {
        let mut out = String::new();
        out.push_str("id,input_snippet,coarse_intent,coarse_conf,fine_intent,fine_conf,path,compound_conf,status,escalated,latency_ms,path_score\n");
        let quoted = |text: &str| text.replace('"', "\"\"").replace('\n', " ");
        for (i, r) in results.iter().enumerate() {
            let id = r.item_id.clone().unwrap_or_else(|| format!("item_{}", i));
            let coarse_opt = r
                .steps
                .first()
                .map(|s| s.chosen_option.as_str())
                .or_else(|| r.path.first().map(|s| s.as_str()))
                .unwrap_or("");
            let coarse_conf = r.coarse_confidence;
            let fine_opt = r
                .steps
                .get(1)
                .map(|s| s.chosen_option.as_str())
                .or_else(|| r.path.get(1).map(|s| s.as_str()))
                .unwrap_or("");
            let fine_conf = r.fine_confidence.unwrap_or(0.0);

            out.push_str(&format!(
                "\"{}\",\"{}\",\"{}\",{:.4},\"{}\",{:.4},\"{}\",{:.4},\"{}\",{},{:.2},{:.4}\n",
                quoted(&id),
                quoted(&r.input_text),
                quoted(coarse_opt),
                coarse_conf,
                quoted(fine_opt),
                fine_conf,
                quoted(&r.formatted_path),
                r.compound_confidence,
                r.status,
                r.escalated,
                r.total_latency_ms,
                r.path_score
            ));
        }
        out
    }

    /// Format results as JSONL string.
    pub fn format_jsonl(results: &[HierarchicalDecisionResult]) -> Result<String> {
        let mut out = String::new();
        for r in results {
            out.push_str(&serde_json::to_string(r)?);
            out.push('\n');
        }
        Ok(out)
    }
}

impl HierarchicalSchema {
    /// The question of every node with the labels that lead to it, the root first.
    fn nodes(&self) -> Vec<(Vec<String>, &Question)> {
        fn walk<'a>(
            node: &'a HierarchicalSchema,
            path: Vec<String>,
            out: &mut Vec<(Vec<String>, &'a Question)>,
        ) {
            if path.len() >= MAX_DEPTH {
                return;
            }
            out.push((path.clone(), &node.coarse));
            for label in probe_labels(&node.coarse) {
                let path = child(&path, &label);
                match node.branch(&label) {
                    Some(HierarchicalNode::Subtree(sub)) => walk(sub, path, out),
                    Some(HierarchicalNode::Leaf(question)) => out.push((path, question)),
                    None => {}
                }
            }
        }
        let mut out = Vec::new();
        walk(self, Vec::new(), &mut out);
        out
    }

    /// The tree as one question per node: `coarse` for the root, and each other one under its path,
    /// such as `cards` or `cards/debit`. A row then has a label for each node on its path, and none
    /// for the others.
    pub fn node_questions(&self) -> Result<BTreeMap<String, Question>> {
        let mut questions = BTreeMap::new();
        for (path, question) in self.nodes() {
            let id = node_id(&path);
            if questions.insert(id.clone(), question.clone()).is_some() {
                bail!(
                    "Two questions of the taxonomy have the name '{id}'. Rename the option '{id}': `{ROOT_ID}` is the name of the first question, and `/` separates the levels"
                );
            }
        }
        Ok(questions)
    }

    /// Every leaf, as the labels that lead to it.
    fn leaf_paths(&self) -> Vec<Vec<String>> {
        let nodes = self.nodes();
        let inner: HashSet<&Vec<String>> = nodes.iter().map(|(path, _)| path).collect();
        let options = nodes.iter().flat_map(|(path, question)| {
            let labels = probe_labels(question).into_iter();
            labels.map(|label| child(path, &label))
        });
        options.filter(|path| !inner.contains(path)).collect()
    }
}

fn child(path: &[String], label: &str) -> Vec<String> {
    let mut path = path.to_vec();
    path.push(label.to_string());
    path
}

fn node_id(path: &[String]) -> String {
    match path {
        [] => ROOT_ID.to_string(),
        path => path.join("/"),
    }
}

/// Whether `questions` are the nodes of a taxonomy: an option of the first question has a question
/// of its own.
pub fn is_taxonomy(questions: &BTreeMap<String, Question>) -> bool {
    questions
        .get(ROOT_ID)
        .is_some_and(|root| probe_labels(root).iter().any(|l| questions.contains_key(l)))
}

/// The answers that decide about an item, by question: all of them, or in a taxonomy those on the
/// path that the answers take from the first question on. The item reaches no other node, so an
/// unsure answer there says nothing about it.
pub fn deciding_answers<'a>(
    answers: impl IntoIterator<Item = (&'a String, &'a DecisionAnswer)>,
) -> BTreeMap<&'a str, &'a DecisionAnswer> {
    let answers = answers.into_iter().map(|(id, a)| (id.as_str(), a));
    let mut answers: BTreeMap<_, _> = answers.collect();
    let root = answers.get(ROOT_ID).map(|root| &root.probabilities);
    let mut options = root.into_iter().flat_map(BTreeMap::keys);
    if !options.any(|option| answers.contains_key(option.as_str())) {
        return answers;
    }
    let (mut path, mut reached) = (Vec::new(), BTreeMap::new());
    while let Some((id, answer)) = answers.remove_entry(node_id(&path).as_str()) {
        reached.insert(id, answer);
        path.extend(answer.choice.clone());
    }
    reached
}

/// `name` as the name of a taxonomy's level, such as `fine`.
pub(crate) fn level_name(name: &str) -> Option<&'static str> {
    LEVELS.into_iter().find(|l| l.eq_ignore_ascii_case(name))
}

/// The names that a label for `questions` can have: their ids, and in a taxonomy its levels too.
pub(crate) fn label_names(questions: &BTreeMap<String, Question>) -> Vec<String> {
    let levels = LEVELS.into_iter().filter(|_| is_taxonomy(questions));
    let ids = questions.keys().cloned();
    levels.map(String::from).chain(ids).collect()
}

/// The columns of `rows` that are called like a node of the taxonomy `questions` below its first
/// level, each with the node's id and whether it holds labels: `None` for a column without a value.
/// One value that `is_label` is enough. A column taken for labels by mistake costs an input, and one
/// taken for an input shows the model the answers. A number of `cards` has no such value.
pub(crate) fn node_columns<'a>(
    rows: impl Iterator<Item = &'a serde_json::Map<String, Value>>,
    questions: &BTreeMap<String, Question>,
    is_label: impl Fn(&str, &str, &Value) -> bool,
) -> BTreeMap<String, (String, Option<bool>)> {
    let questions = Some(questions).filter(|q| is_taxonomy(q));
    let node = |column| named_question(column, questions).filter(|id| level_name(id).is_none());
    let mut columns: BTreeMap<&str, Option<(&str, Option<bool>)>> = BTreeMap::new();
    for (column, value) in rows.flatten() {
        let node = columns
            .entry(column)
            .or_insert_with(|| Some((node(column)?, None)));
        let empty = value.is_null() || value.as_str().is_some_and(|text| text.trim().is_empty());
        if let Some((id, labels)) = node
            && !empty
        {
            *labels = Some(*labels == Some(true) || is_label(id, column, value));
        }
    }
    let nodes = columns.into_iter().filter_map(|(column, node)| {
        let (id, labels) = node?;
        Some((column.to_string(), (id.to_string(), labels)))
    });
    nodes.collect()
}

/// Whether a label under `key` was to say a path of the taxonomy `questions`, and fits none.
pub(crate) fn is_path_label(key: &str, questions: &BTreeMap<String, Question>) -> bool {
    let named = key == "default" || key == LEAF_ID || level_name(key).is_some();
    named && is_taxonomy(questions)
}

/// The names of the level below `depth` labels.
fn level_names(depth: usize) -> impl Iterator<Item = &'static str> {
    let names = match depth {
        0 => 0..1,
        1 => 1..3,
        _ => depth + 1..depth + 2,
    };
    LEVELS.get(names).into_iter().flatten().copied()
}

fn label_text(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.trim().to_string()).filter(|t| !t.is_empty()),
        Value::Number(_) | Value::Bool(_) => Some(value.to_string()),
        _ => None,
    }
}

/// The nodes that an item's labels name, from the root: the id of each node with its label. The
/// labels are a path under `default` ("cards/lost_or_stolen", or only its last label when one leaf
/// has it), or one label per level, under the level's name (`coarse`, `fine`, `level_2`) or the
/// node's id. With both, the path goes on where the levels end. Without the first level, the last
/// one says the path, as under `default`. The path ends where the labels end, and an error says what
/// does not fit the tree.
pub(crate) fn gold_nodes(
    labels: &BTreeMap<String, Value>,
    questions: &BTreeMap<String, Question>,
) -> Result<Vec<(String, String)>, String> {
    let label = |name: &str| match labels.get(name)? {
        list @ (Value::Array(_) | Value::Object(_)) => Some(Err(format!(
            "{list} is no label of a taxonomy, which is one option or a path such as 'a/b'"
        ))),
        value => label_text(value).map(Ok),
    };
    let last_level = || match labels.contains_key(ROOT_ID) {
        true => None,
        false => LEVELS.into_iter().rev().find_map(label),
    };
    let written = label("default").or_else(|| label(LEAF_ID));
    let written = written.or_else(last_level).transpose()?;
    let mut rest = written.map(|text| path_of_leaf(&text, questions).unwrap_or(text));
    let mut nodes: Vec<(String, String)> = Vec::new();
    let mut path = Vec::new();
    while let Some(question) = questions.get(&node_id(&path)) {
        let id = node_id(&path);
        let options = probe_labels(question);
        // The longest option that starts the text, and what follows it in a path: an option can have
        // a `/` too.
        let find = |text: &str, is_path: bool| {
            let found = options.iter().filter_map(|label| {
                let after = text
                    .to_lowercase()
                    .strip_prefix(&label.to_lowercase())?
                    .trim()
                    .to_string();
                (after.is_empty() || is_path && after.starts_with('/')).then_some((label, after))
            });
            let unknown = || format!("'{id}' has no option '{text}'");
            let longest = found.max_by_key(|(label, _)| label.len());
            longest.ok_or_else(unknown)
        };
        let level = label(&id).or_else(|| level_names(path.len()).find_map(label));
        let on_path = rest.as_ref().map(|text| find(text, true));
        let label = match (level.transpose()?, &on_path) {
            (Some(level), _) => find(&level, false)?.0,
            (None, Some(found)) => found.clone()?.0,
            (None, None) => break,
        };
        // A text that does not start with this level's label is about the levels below it.
        if let Some(Ok((start, after))) = on_path
            && start == label
        {
            let after = after.trim_start_matches('/').trim();
            rest = Some(after.to_string()).filter(|after| !after.is_empty());
        }
        nodes.push((id, label.clone()));
        path.push(label.clone());
    }
    match rest {
        Some(rest) => Err(format!(
            "'{}' has no option '{rest}': it is a leaf",
            path.join("/")
        )),
        None => Ok(nodes),
    }
}

/// The path of the leaf called `name`, when no other option of the tree has that name.
fn path_of_leaf(name: &str, questions: &BTreeMap<String, Question>) -> Option<String> {
    let mut found = questions.iter().flat_map(|(id, question)| {
        let labels = probe_labels(question).into_iter();
        let labels = labels.filter(|label| label.eq_ignore_ascii_case(name));
        labels.map(move |label| match id.as_str() {
            ROOT_ID => label,
            id => format!("{id}/{label}"),
        })
    });
    let path = found.next()?;
    (found.next().is_none() && !questions.contains_key(&path)).then_some(path)
}

/// Gives each node on an item's path its label, from a path or from one label per level, and takes
/// those away. A node that the item does not reach gets none: its label would teach the model a
/// wrong answer. The labels of a schema that is no taxonomy stay as they are. An error says which
/// label does not fit the tree, or the other labels. That one stays, so that a check can name it,
/// unless it answers a node that the item does not reach.
pub(crate) fn label_nodes(
    labels: &mut BTreeMap<String, Value>,
    questions: &BTreeMap<String, Question>,
) -> Result<(), String> {
    if !is_taxonomy(questions) {
        return Ok(());
    }
    let nodes = match gold_nodes(labels, questions) {
        Ok(nodes) => nodes,
        Err(problem) => {
            // `default` answers every question that has such an option.
            if let Some(path) = labels.remove("default") {
                labels.insert(LEAF_ID.to_string(), path);
            }
            return Err(problem);
        }
    };
    let Some((_, last)) = nodes.last() else {
        return Ok(());
    };
    // A teacher answers every question. In a row with only some answers, one off the path is a mistake.
    let every_node = questions.keys().all(|id| labels.contains_key(id));
    let mut against = None;
    labels.retain(|key, value| {
        let text = label_text(value).map(|text| text.to_lowercase());
        let says = |label: &String| text.as_ref() == Some(&label.to_lowercase());
        let (fits, stays) = match LEVELS.iter().position(|level| level == key) {
            Some(at) => {
                // `fine` and `level_1` are one level. A label below a leaf can repeat it.
                let label = nodes.get(at - usize::from(at > 1));
                let fits = says(label.map_or(last, |(_, label)| label));
                (fits, !fits)
            }
            None => match questions.get(key) {
                Some(question) => {
                    let quiet = every_node || nodes.iter().any(|(id, _)| id == key);
                    (quiet || !probe_labels(question).iter().any(says), false)
                }
                None => (true, key != "default" && key != LEAF_ID),
            },
        };
        if !fits && against.is_none() {
            let path: Vec<&str> = nodes.iter().map(|(_, label)| label.as_str()).collect();
            against = Some(format!(
                "`{key}` says {value}, and the path is '{}'",
                path.join("/")
            ));
        }
        stays
    });
    labels.extend(nodes.into_iter().map(|(id, label)| (id, label.into())));
    against.map_or(Ok(()), Err)
}

/// How many of `items` should have a label for the question `id`: in a taxonomy, those whose other
/// labels lead to its node, and else all.
pub(crate) fn expected_labels<'a>(
    id: &str,
    items: impl Iterator<Item = &'a DataItem>,
    questions: &BTreeMap<String, Question>,
) -> usize {
    if id == ROOT_ID || !is_taxonomy(questions) {
        return items.count();
    }
    let leads_here = |(node, label): (&String, &Value)| {
        let label = label_text(label).unwrap_or_default();
        match node.as_str() {
            ROOT_ID => label == id,
            node => format!("{node}/{label}") == id,
        }
    };
    items
        .filter(|item| item.ground_truth.iter().flatten().any(leads_here))
        .count()
}

/// Shares the loss weight of each row over the nodes of its path, in `metadata.taxonomy_weights`,
/// so that a deep path does not count more than a shallow one. With `depths`, a label weighs what
/// its depth says instead, and the last number is for every deeper one.
pub(crate) fn weigh_labels(
    rows: &mut [DataItem],
    questions: &BTreeMap<String, Question>,
    depths: &[f64],
) -> Result<()> {
    if !is_taxonomy(questions) {
        if !depths.is_empty() {
            bail!("--taxonomy-depth-weights needs a taxonomy as the --schema");
        }
        return Ok(());
    }
    let usable = |w: &f64| w.is_finite() && *w >= 0.0;
    if !depths.iter().all(usable) || !depths.is_empty() && depths.iter().all(|w| *w == 0.0) {
        bail!("--taxonomy-depth-weights needs numbers from 0 up, and at least one above 0");
    }
    for row in rows {
        let labels = row.ground_truth.iter();
        let nodes = labels.flat_map(|labels| gold_nodes(labels, questions).unwrap_or_default());
        let ids: Vec<String> = nodes.map(|(id, _)| id).collect();
        let share = 1.0 / ids.len() as f64;
        let weight = |depth| {
            depths
                .get(depth)
                .or(depths.last())
                .copied()
                .unwrap_or(share)
        };
        let weights: serde_json::Map<String, Value> = ids
            .iter()
            .enumerate()
            .map(|(depth, id)| (id.clone(), weight(depth).into()))
            .collect();
        if !weights.is_empty() {
            let weights = Value::Object(weights);
            row.metadata.insert("taxonomy_weights".to_string(), weights);
        }
    }
    Ok(())
}

/// The most probable path of `routed`.
fn best_path(routed: &mut Routed) -> Result<Candidate> {
    std::mem::take(&mut routed.candidates)
        .into_iter()
        .max_by(|a, b| a.probability.total_cmp(&b.probability))
        .ok_or_else(|| anyhow!("The taxonomy produced no path for this input"))
}

/// The `k` most probable options of an answer. An answer without option probabilities (a score
/// or yes/no question) gives its single choice.
fn top_options(answer: &DecisionAnswer, k: usize) -> Vec<(String, f64)> {
    let mut options: Vec<(String, f64)> = answer
        .probabilities
        .iter()
        .map(|(label, &p)| (label.clone(), p))
        .collect();
    if options.is_empty() {
        options.push((
            answer
                .choice
                .clone()
                .unwrap_or_else(|| "unknown".to_string()),
            answer.confidence,
        ));
    }
    options.sort_by(|a, b| b.1.total_cmp(&a.1));
    options.truncate(k.max(1));
    options
}

fn step(
    level: usize,
    question: &Question,
    label: &str,
    probability: f64,
    answer: &DecisionAnswer,
    latency_ms: f64,
) -> HierarchicalStep {
    // The option to abstain counts only on the path that takes it.
    let own_signal = |abstained| abstained && !question.picks_abstain(answer);
    let abstained = |said| own_signal(said) || question.abstains_by(label);
    HierarchicalStep {
        level,
        stage_name: if level == 0 {
            "coarse".to_string()
        } else {
            format!("level_{level}")
        },
        question_instructions: question.instructions.clone(),
        chosen_option: label.to_string(),
        confidence: probability,
        act_probability: answer.act_probability,
        probabilities: answer.probabilities.clone(),
        latency_ms,
        abstained: answer.abstained.map(abstained),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Checkpoint, Question};
    use serde_json::json;

    #[test]
    fn wider_beam_never_lowers_the_best_path() {
        let schema: HierarchicalSchema =
            serde_json::from_str(include_str!("../../schema/banking_hierarchy.json")).unwrap();
        let greedy = HierarchicalRouter::new(
            schema.clone(),
            LayaClassifier::with_checkpoint(Checkpoint::English),
        )
        .with_beam(1);
        let wide =
            HierarchicalRouter::new(schema, LayaClassifier::with_checkpoint(Checkpoint::English))
                .with_beam(3);
        for text in [
            "my debit card was stolen in London",
            "the wire transfer has not arrived after 48 hours",
            "someone logged into my account from another country",
            "how do I change my ATM PIN",
        ] {
            let g = greedy.route_text(text, None).unwrap();
            let w = wide.route_text(text, None).unwrap();
            // The wide beam also scores the greedy path, so its best path is at least as likely.
            assert!(w.compound_confidence >= g.compound_confidence, "{text}");
            assert_eq!(w.path.len(), w.steps.len());
            assert_eq!(w.escalated, w.path_score < 0.5);
        }
    }

    #[test]
    fn labels_become_one_label_per_node() {
        let tree: HierarchicalSchema = serde_json::from_value(json!({
            "coarse": {"type": "choice", "instructions": "", "criteria": ["a", "b", "c/d"]},
            "branches": {
                "a": {
                    "coarse": {"type": "choice", "instructions": "", "criteria": ["x", "other"]},
                    "branches": {
                        "x": {"type": "choice", "instructions": "", "criteria": ["1", "2"]}
                    }
                },
                "c/d": {"type": "choice", "instructions": "", "criteria": ["other", "only"]}
            }
        }))
        .unwrap();
        let nodes = tree.node_questions().unwrap();
        assert_eq!(
            nodes.keys().collect::<Vec<_>>(),
            ["a", "a/x", "c/d", "coarse"]
        );
        let mut paths: Vec<String> = tree.leaf_paths().iter().map(|p| p.join("/")).collect();
        paths.sort();
        assert_eq!(
            paths,
            ["a/other", "a/x/1", "a/x/2", "b", "c/d/only", "c/d/other"]
        );

        let read = |labels: Value| {
            let mut labels = serde_json::from_value(labels).unwrap();
            let fits = label_nodes(&mut labels, &nodes).is_ok();
            // The reader calls it again for the other columns of the row.
            let before = labels.clone();
            let _ = label_nodes(&mut labels, &nodes);
            assert_eq!(labels, before);
            (fits, json!(labels))
        };
        let deep = json!({"coarse": "a", "a": "x", "a/x": "2"});
        for same in [
            json!({"default": "a/x/2"}),
            json!({"default": " A / x / 2"}),
            json!({"default": 2}),
            json!({"coarse": "a", "fine": "x", "level_2": "2"}),
            json!({"coarse": "a", "level_1": "x", "a/x": 2}),
            deep.clone(),
        ] {
            assert_eq!(read(same.clone()), (true, deep.clone()), "{same}");
        }
        // An option can have a `/`, and a path can end early.
        let split = json!({"coarse": "c/d", "c/d": "only"});
        assert_eq!(read(json!({"default": "c/d/only"})), (true, split));
        assert_eq!(
            read(json!({"default": "a"})),
            (true, json!({"coarse": "a"}))
        );
        // The last level says the path when only one option of the tree has its name.
        let only = json!({"coarse": "c/d", "c/d": "only"});
        assert_eq!(read(json!({"fine": "only"})), (true, only));
        for alone in [json!({"fine": "other"}), json!({"fine": "a", "level_2": 3})] {
            assert_eq!(read(alone.clone()), (false, alone));
        }
        let list = json!({"coarse": ["a"]});
        assert_eq!(read(list.clone()), (false, list));
        // A node beside the path gets no label. That is no contradiction in a row that answers all.
        let stray = json!({"coarse": "b", "a": "x", "note": 1});
        assert_eq!(read(stray), (false, json!({"coarse": "b", "note": 1})));
        let all = json!({"coarse": "b", "a": "x", "a/x": "1", "c/d": "only"});
        assert_eq!(read(all), (true, json!({"coarse": "b"})));
        // Two leaves are called `other`, and `b` has no options.
        for bad in ["other", "b/1", "a/y"] {
            let kept = json!({"taxonomy": bad});
            assert_eq!(read(json!({"default": bad})), (false, kept.clone()));
            assert_eq!(read(kept.clone()), (false, kept));
        }
        let wrong = json!({"coarse": "a", "fine": "only"});
        assert_eq!(read(wrong.clone()), (false, wrong));
        // Nobody knows which of two labels is right, so both stay.
        let both = json!({"default": "a/x/2", "fine": "other"});
        let kept = json!({"taxonomy": "a/x/2", "fine": "other"});
        assert_eq!(read(both), (false, kept));

        // No option of `coarse` has a question here, so these are ordinary questions.
        let flat = BTreeMap::from([
            ("coarse".to_string(), nodes["coarse"].clone()),
            ("fine".to_string(), nodes["a"].clone()),
        ]);
        let mut labels = BTreeMap::from([("fine".to_string(), json!("x"))]);
        label_nodes(&mut labels, &flat).unwrap();
        assert_eq!(json!(labels), json!({"fine": "x"}));
    }

    #[test]
    fn top_options_ranks_by_probability() {
        let answer = DecisionAnswer {
            qtype: crate::model::QuestionType::Choice,
            choice: Some("b".into()),
            selected_labels: None,
            score: None,
            noul: None,
            confidence: 0.6,
            probabilities: BTreeMap::from([
                ("a".to_string(), 0.1),
                ("b".to_string(), 0.6),
                ("c".to_string(), 0.3),
            ]),
            act_probability: None,
            logits: None,
            evidence: None,
            ..Default::default()
        };
        let top = top_options(&answer, 2);
        assert_eq!(top.len(), 2);
        assert_eq!((top[0].0.as_str(), top[1].0.as_str()), ("b", "c"));
        let no_probs = DecisionAnswer {
            probabilities: BTreeMap::new(),
            ..answer
        };
        assert_eq!(top_options(&no_probs, 3), vec![("b".to_string(), 0.6)]);
    }

    #[test]
    fn test_hierarchical_benchmark_zero_iterations() {
        let schema = HierarchicalSchema {
            coarse: Question::new_choice("Dept", vec!["billing".into()]),
            branches: BTreeMap::new(),
        };
        let classifier = LayaClassifier::with_checkpoint(Checkpoint::English);
        let router = HierarchicalRouter::new(schema, classifier);
        let items = vec![DataItem::new(
            "1",
            serde_json::json!({"text": "test"}),
            "test",
        )];
        assert!(router.benchmark(&items, 0).is_err());
    }

    #[test]
    fn test_hierarchical_formatters_cache_hit_fallback() {
        let res = HierarchicalDecisionResult {
            item_id: Some("5\" screen".into()),
            input_text: "Need payment assistance".into(),
            path: vec!["billing".into(), "invoices".into()],
            formatted_path: "billing -> invoices".into(),
            final_choice: "invoices".into(),
            compound_confidence: 0.95,
            path_score: 0.97,
            coarse_confidence: 0.95,
            fine_confidence: Some(0.95),
            steps: vec![],
            total_latency_ms: 0.5,
            escalated: false,
            status: "COMPLETED (CACHED)".into(),
            escalation_reason: None,
            cache_hit: true,
        };

        let table = HierarchicalRouter::format_table(std::slice::from_ref(&res));
        assert!(table.contains("billing:0.95"));
        assert!(table.contains("invoices:0.95"));

        let csv = HierarchicalRouter::format_csv(&[res]);
        assert!(csv.contains("\"billing\""));
        assert!(csv.contains("\"invoices\""));
        assert!(csv.contains("\n\"5\"\" screen\",\"Need"), "{csv}");
    }
}
