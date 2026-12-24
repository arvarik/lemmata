//! What a run answered, item by item, with everything that a report, a slice, or a comparison
//! needs. Those read a predictions file in place of running the model again.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::judge::{Judged, QuestionJudge};
use crate::datasource::DataItem;
use crate::engine::cache::{compute_schema_hash, fingerprint, write_output};
use crate::engine::classifier::LayaClassifier;
use crate::engine::dataset::compute_item_set_digest;
use crate::engine::hierarchical::deciding_answers;
use crate::engine::metrics::resolve_ground_truth_for_question;
use crate::engine::slicing::{SliceBy, extract_item_slice};
use crate::model::{DecisionAnswer, DecisionResult, Question};

const KIND: &str = "lemmata_predictions";
const VERSION: u32 = 1;

/// Longer text in a field is content, not a category to slice by.
const MAX_FIELD_CHARS: usize = 64;

/// The first line of a predictions file: which model answered which questions on which data.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredictionsHeader {
    /// Always `lemmata_predictions`.
    pub kind: String,
    /// Format version of the file.
    pub version: u32,
    /// The model name that the answers carry. `mock:` marks simulated answers.
    pub model: String,
    /// [`fingerprint`] of the classifier: its weights, settings, and device.
    pub model_fingerprint: String,
    /// [`compute_schema_hash`] of `questions`.
    pub schema_sha256: String,
    /// SHA-256 of the data file. `null` when the items do not come from one file.
    pub data_sha256: Option<String>,
    /// [`compute_item_set_digest`] of the items: their ids, texts, and gold labels, in any order.
    pub items_sha256: String,
    /// Number of prediction lines that follow.
    pub items: usize,
    /// An answer with an `act_probability` from here on counts as escalated.
    pub escalate_threshold: f64,
    /// The classifier's cost weights. They moved its `noul` probabilities.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub cost_weights: BTreeMap<String, f64>,
    pub questions: BTreeMap<String, Question>,
}

/// One answer in a predictions file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredictedAnswer {
    /// The gold label as the schema spells it. The data's own value when the schema does not have
    /// it, and `null` for an item without a label.
    pub gold: Option<Value>,
    /// The predicted label, level, or truth value, and an array for a multi-label answer.
    pub predicted: Value,
    /// Whether `predicted` equals `gold`, and `null` without a usable gold label. This field and
    /// `predicted` are for other tools: lemmata judges `answer` against `gold` again.
    pub correct: Option<bool>,
    /// The model's answer: calibrated probabilities, and raw logits and evidence spans when the
    /// model gave them.
    #[serde(flatten)]
    pub answer: DecisionAnswer,
}

/// One item's line in a predictions file. It holds short fields and evidence excerpts of the
/// data, so keep the file where the data is kept.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Prediction {
    pub id: String,
    /// The resampling unit, from [`cluster_key`].
    pub cluster: String,
    pub model: String,
    /// The item's latency, or its share of its batch on a GPU.
    pub latency_ms: f64,
    pub input_tokens: usize,
    /// The item's [`SliceBy::AutoPrefix`], [`SliceBy::Script`], and [`SliceBy::LengthBucket`].
    pub prefix: String,
    pub script: String,
    pub length: String,
    /// The item's short fields, for [`SliceBy::Field`].
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub fields: BTreeMap<String, String>,
    /// The answers by question. A question that the model did not answer is not here.
    pub answers: BTreeMap<String, PredictedAnswer>,
}

impl Prediction {
    /// The item's slice, as [`extract_item_slice`] names it. A field of more than 64 characters
    /// counts as `unknown`.
    pub fn slice(&self, by: &SliceBy) -> &str {
        match by {
            SliceBy::AutoPrefix => &self.prefix,
            SliceBy::Script => &self.script,
            SliceBy::LengthBucket => &self.length,
            SliceBy::Field(key) => self.fields.get(key).map_or("unknown", String::as_str),
        }
    }

    /// The item's [`deciding_answers`].
    pub(crate) fn deciding_answers(&self) -> BTreeMap<&str, &DecisionAnswer> {
        deciding_answers(self.answers.iter().map(|(id, p)| (id, &p.answer)))
    }
}

/// A run's predictions, one per item in data order.
#[derive(Debug, Clone)]
pub struct Predictions {
    pub header: PredictionsHeader,
    pub rows: Vec<Prediction>,
}

/// A judged answer, and the item and question it belongs to.
#[derive(Debug, Clone)]
pub struct JudgedAnswer<'a> {
    /// Index into [`Predictions::rows`].
    pub row: usize,
    pub question_id: &'a str,
    pub answer: &'a DecisionAnswer,
    pub judged: Judged,
}

/// A gold label that its question's schema does not have. Such an answer is not judged.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InvalidLabel {
    pub item_id: String,
    pub question_id: String,
    pub reason: String,
}

impl std::fmt::Display for InvalidLabel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (item, question) = (&self.item_id, &self.question_id);
        write!(f, "item '{item}', question '{question}': {}", self.reason)
    }
}

/// The group that a bootstrap resamples item `row` with: its `leakage_group_id`, else the item
/// alone.
pub fn cluster_key(item: &DataItem, row: usize) -> String {
    match item
        .metadata
        .get("leakage_group_id")
        .and_then(|v| v.as_str())
    {
        Some(group) => format!("g:{group}"),
        None => format!("i:{row}"),
    }
}

/// The fields of `item` that [`extract_item_slice`] finds, when they are short.
fn slice_fields(item: &DataItem) -> BTreeMap<String, String> {
    let state = item.state.as_object();
    let nested = state.and_then(|s| s.get("metadata")?.as_object());
    let keys = item.metadata.keys();
    keys.chain(state.into_iter().flat_map(|s| s.keys()))
        .chain(nested.into_iter().flat_map(|s| s.keys()))
        .chain(item.ground_truth.iter().flat_map(|g| g.keys()))
        // The text of an item is not a category, however short it is.
        .filter(|key| *key != "text")
        .map(|key| {
            let value = extract_item_slice(item, &SliceBy::Field(key.clone()));
            (key.clone(), value)
        })
        .filter(|(_, value)| value != "unknown" && value.chars().count() <= MAX_FIELD_CHARS)
        .collect()
}

impl Predictions {
    /// Refuse to compare runs on other data or another schema: their numbers differ for more
    /// reasons than the model. Row `i` is the same item in both when this passes.
    pub fn ensure_comparable(&self, other: &Self) -> Result<()> {
        let (a, b) = (&self.header, &other.header);
        for (what, x, y) in [
            ("schema", &a.schema_sha256, &b.schema_sha256),
            ("data", &a.items_sha256, &b.items_sha256),
        ] {
            if x != y {
                bail!(
                    "Cannot compare the predictions of {} and {}: they were made with different {what} (SHA-256 {x} and {y}). Evaluate both models with the same {what}.",
                    a.model,
                    b.model
                );
            }
        }
        if !self
            .rows
            .iter()
            .map(|r| &r.id)
            .eq(other.rows.iter().map(|r| &r.id))
        {
            bail!(
                "Cannot compare the predictions of {} and {}: their items are in another order. Evaluate both models on the same file.",
                a.model,
                b.model
            );
        }
        Ok(())
    }

    /// The predictions behind `results`, which `classifier` gave for `items`. `data_sha256` is the
    /// hash of the data file, if the items come from one. For a loop that needs [`Self::judged`]
    /// and no report.
    pub fn from_results(
        classifier: &LayaClassifier,
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
        results: &[(String, DecisionResult)],
        data_sha256: Option<&str>,
    ) -> Result<Self> {
        if items.len() != results.len() {
            bail!(
                "There are {} results for {} items. Pass one result per item, in item order.",
                results.len(),
                items.len()
            );
        }
        let config = classifier.config();
        let judges = judges(questions, &config.cost_weights);
        let mut rows = Vec::with_capacity(items.len());
        for (i, (item, (id, result))) in items.iter().zip(results).enumerate() {
            if *id != item.id {
                bail!(
                    "Result {i} is for item '{id}', and item {i} is '{}'. Pass the results in item order.",
                    item.id
                );
            }
            let mut answers = BTreeMap::new();
            for (qid, question) in questions {
                let judge = &judges[qid.as_str()];
                let Some(answer) = result.answers.get(qid).filter(|a| has_value(a)) else {
                    continue;
                };
                let predict = || -> Result<PredictedAnswer> {
                    let set = answer.selected_labels.is_some();
                    let label = judge.value(&judge.predicted(answer)?, set);
                    judge.probabilities(answer)?;
                    let value = resolve_ground_truth_for_question(
                        item.ground_truth.as_ref(),
                        qid,
                        question,
                        questions.len(),
                    );
                    let mut predicted = PredictedAnswer {
                        gold: value.cloned(),
                        predicted: label,
                        correct: None,
                        answer: answer.clone(),
                    };
                    match judge.gold(value) {
                        Ok(None) => predicted.gold = None,
                        // The data's own value stays, and `judged` says what is wrong with it.
                        Err(_) => {}
                        Ok(Some(gold)) => {
                            let judged = judge.judge(answer, &gold)?;
                            predicted.correct = Some(judged.correct);
                            predicted.gold = Some(match gold.score {
                                Some(level) if level.fract() != 0.0 => Value::from(level),
                                _ => judge.value(&gold.labels, judged.multi_label),
                            });
                        }
                    }
                    Ok(predicted)
                };
                let answer = predict().with_context(|| {
                    format!("Cannot evaluate item '{id}', question '{qid}'. Do the results come from this schema?")
                })?;
                answers.insert(qid.clone(), answer);
            }
            rows.push(Prediction {
                id: id.clone(),
                cluster: cluster_key(item, i),
                model: result.model.clone(),
                // A pooled latency is a sum. 2 decimals, as one model reports, survive JSON.
                latency_ms: (result.latency_ms * 100.0).round() / 100.0,
                input_tokens: result.input_tokens,
                prefix: extract_item_slice(item, &SliceBy::AutoPrefix),
                script: extract_item_slice(item, &SliceBy::Script),
                length: extract_item_slice(item, &SliceBy::LengthBucket),
                fields: slice_fields(item),
                answers,
            });
        }
        // `auto` routes each item to a model. Otherwise every answer names the same one.
        let model = match rows.first() {
            Some(first) if rows.iter().all(|r| r.model == first.model) => first.model.clone(),
            _ => config
                .model_id_override
                .clone()
                .unwrap_or_else(|| config.checkpoint.repo_id().to_string()),
        };
        Ok(Self {
            header: PredictionsHeader {
                kind: KIND.to_string(),
                version: VERSION,
                model,
                model_fingerprint: fingerprint(classifier)?,
                schema_sha256: compute_schema_hash(questions),
                data_sha256: data_sha256.map(str::to_string),
                items_sha256: compute_item_set_digest(items),
                items: rows.len(),
                escalate_threshold: config.escalate_threshold,
                cost_weights: config.cost_weights.clone(),
                questions: questions.clone(),
            },
            rows,
        })
    }

    /// One judge per question. They name the labels that a [`Judged`] holds as indices.
    pub fn judges(&self) -> BTreeMap<&str, QuestionJudge> {
        judges(&self.header.questions, &self.header.cost_weights)
    }

    /// Judge every answer that has a gold label, item by item and then in question order, and
    /// list the gold labels that the schema does not have.
    pub fn judged(&self) -> Result<(Vec<JudgedAnswer<'_>>, Vec<InvalidLabel>)> {
        let judges = self.judges();
        let (mut judged, mut invalid) = (Vec::new(), Vec::new());
        for (row, prediction) in self.rows.iter().enumerate() {
            for (&question_id, judge) in &judges {
                let Some(p) = prediction.answers.get(question_id) else {
                    continue;
                };
                let at = || format!("Item '{}', question '{question_id}'", prediction.id);
                match judge.gold(p.gold.as_ref()) {
                    Ok(None) => {}
                    Err(reason) => invalid.push(InvalidLabel {
                        item_id: prediction.id.clone(),
                        question_id: question_id.to_string(),
                        reason,
                    }),
                    Ok(Some(gold)) => judged.push(JudgedAnswer {
                        row,
                        question_id,
                        answer: &p.answer,
                        judged: judge.judge(&p.answer, &gold).with_context(at)?,
                    }),
                }
            }
        }
        Ok((judged, invalid))
    }

    /// The answers in the form that `classify_batch` returns, for code that takes its results.
    pub fn results(&self) -> Vec<(String, DecisionResult)> {
        self.rows
            .iter()
            .map(|row| {
                let answers = row.answers.iter();
                let result = DecisionResult {
                    model: row.model.clone(),
                    answers: answers
                        .map(|(q, p)| (q.clone(), p.answer.clone()))
                        .collect(),
                    input_tokens: row.input_tokens,
                    latency_ms: row.latency_ms,
                };
                (row.id.clone(), result)
            })
            .collect()
    }
}

/// Whether `answer` says anything: a label, a set, a level, or a probability of true.
fn has_value(answer: &DecisionAnswer) -> bool {
    answer.choice.is_some()
        || answer.selected_labels.is_some()
        || answer.score.is_some()
        || answer.noul.is_some()
}

fn judges<'a>(
    questions: &'a BTreeMap<String, Question>,
    cost_weights: &BTreeMap<String, f64>,
) -> BTreeMap<&'a str, QuestionJudge> {
    questions
        .iter()
        .map(|(qid, q)| (qid.as_str(), QuestionJudge::new(qid, q, cost_weights)))
        .collect()
}

/// Write `predictions` to `path` as JSONL: the header, then one line per item.
pub fn write_predictions(path: &Path, predictions: &Predictions) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut lines = serde_json::to_vec(&predictions.header)?;
    lines.push(b'\n');
    for row in &predictions.rows {
        serde_json::to_writer(&mut lines, row)?;
        lines.push(b'\n');
    }
    write_output(path, lines)
}

/// Read a file that [`write_predictions`] wrote.
pub fn read_predictions(path: &Path) -> Result<Predictions> {
    let name = path.display();
    let file = File::open(path).with_context(|| format!("Failed to open predictions {name}"))?;
    let mut lines = BufReader::new(file).lines();
    let first: Value = match lines.next() {
        Some(line) => serde_json::from_str(&line?).unwrap_or_default(),
        None => Value::Null,
    };
    if first["kind"] != KIND {
        bail!(
            "{name} is not a predictions file: its first line is not a `{KIND}` header. Write one with --predictions-out."
        );
    }
    if first["version"] != VERSION {
        bail!(
            "{name} has predictions format {}, and this lemmata reads format {VERSION}. Evaluate again with this lemmata.",
            first["version"]
        );
    }
    let header: PredictionsHeader = serde_json::from_value(first)
        .with_context(|| format!("{name} has a damaged header. Evaluate again."))?;
    let mut rows: Vec<Prediction> = Vec::new();
    for (i, line) in lines.enumerate() {
        rows.push(
            serde_json::from_str(&line?)
                .with_context(|| format!("{name} line {}: not a prediction", i + 2))?,
        );
    }
    if rows.len() != header.items {
        bail!(
            "{name} is incomplete: it has {} of {} predictions. Evaluate again.",
            rows.len(),
            header.items
        );
    }
    Ok(Predictions { header, rows })
}
