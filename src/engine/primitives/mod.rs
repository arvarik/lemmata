//! Questions with more than one label for an answer: `rank` orders candidates, `span` finds parts of
//! a text, and `extract` fills a record. Each reads heads of a direct classifier
//! ([`DirectModel`]), so it needs a model that `lemmata finetune` trained with `--direct-head`.
//!
//! A [`Schema`] is a questions file that can have them beside `choice`, `score`, and `noul`
//! questions, which lemmata answers as it always does.

pub mod extract;
pub(crate) mod offsets;
pub mod rank;
pub mod span;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize, Serializer};
use serde_json::{Map, Value, json};

use crate::datasource::DataItem;
use crate::engine::classifier::{ClassifierConfig, LayaClassifier};
use crate::model::direct::{CACHED_TEXTS, DirectModel, HeadKind};
use crate::model::native::{NativeModel, map_items, shared_with_adapter, uses_native};
use crate::model::{ChunkStrategy, DecisionAnswer, DecisionResult, Question, QuestionType};

use extract::{ExtractAnswer, ExtractQuestion};
use rank::{RankAnswer, RankQuestion, relevance};
use span::{SpanAnswer, SpanQuestion};

/// What the one output of a `rank` head stands for. train.py gives the head the same name.
const RELEVANCE: &str = "relevance";

/// A question that heads of a direct classifier answer together.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Primitive {
    Rank(RankQuestion),
    Span(SpanQuestion),
    Extract(ExtractQuestion),
}

impl Primitive {
    /// Its `type` in a questions file.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Rank(_) => "rank",
            Self::Span(_) => "span",
            Self::Extract(_) => "extract",
        }
    }

    fn validate(&self) -> Result<(), String> {
        match self {
            Self::Rank(q) => q.validate(),
            Self::Span(q) => q.validate(),
            Self::Extract(q) => q.validate(),
        }
    }

    /// The head that a `rank` or a `span` question reads: its kind, and what each output is for.
    fn head(&self) -> Option<(HeadKind, Vec<String>)> {
        match self {
            Self::Rank(_) => Some((HeadKind::Rank, vec![RELEVANCE.to_string()])),
            Self::Span(q) => Some((HeadKind::Span, q.options())),
            Self::Extract(_) => None,
        }
    }
}

/// One question of a questions file.
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum Entry {
    Plain(Question),
    Primitive(Primitive),
}

impl Entry {
    /// Its `type` in a questions file.
    pub fn kind(&self) -> Value {
        match self {
            Self::Plain(q) => json!(q.qtype),
            Self::Primitive(q) => q.kind().into(),
        }
    }

    /// How many outputs its heads have together.
    pub fn outputs(&self) -> usize {
        match self {
            Self::Plain(q) => q.render_options().len(),
            Self::Primitive(Primitive::Extract(q)) => {
                q.heads("").iter().map(|(_, part)| part.outputs()).sum()
            }
            Self::Primitive(q) => q.head().map_or(0, |(_, options)| options.len()),
        }
    }
}

/// A questions file.
#[derive(Debug, Clone)]
pub struct Schema {
    /// The questions as the file has them. The schema's hash covers these.
    pub entries: BTreeMap<String, Entry>,
    /// The `choice`, `score`, and `noul` questions: those of the file, and the parts of `extract`.
    pub questions: BTreeMap<String, Question>,
    /// The `rank` and `span` questions: those of the file, and the parts of `extract`.
    pub heads: BTreeMap<String, Primitive>,
}

/// The questions in `path`, when one of them is a `rank`, `span`, or `extract` question. `None` for
/// every other file. What is wrong with one that is no schema is for
/// [`load_questions_from_file`](crate::load_questions_from_file) to say.
fn with_primitives(path: &Path) -> Option<BTreeMap<String, Value>> {
    let text = schema_text(path).ok()?;
    let questions: BTreeMap<String, Value> = serde_json::from_str(&text).ok()?;
    questions.values().any(is_primitive).then_some(questions)
}

/// Whether `question`, as a schema or a training manifest has it, is one of this module.
pub fn is_primitive(question: &Value) -> bool {
    matches!(question["type"].as_str(), Some("rank" | "span" | "extract"))
}

/// The text of the schema file at `path`. A command can read its schema more than once, and a pipe
/// (`--schema <(...)`, `/dev/stdin`) gives its text only the first time, so that text is kept.
pub fn schema_text(path: &Path) -> std::io::Result<String> {
    static PIPES: Mutex<BTreeMap<PathBuf, String>> = Mutex::new(BTreeMap::new());
    if path.is_file() && !path.starts_with("/dev") {
        return std::fs::read_to_string(path);
    }
    let mut pipes = PIPES.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(text) = pipes.get(path) {
        return Ok(text.clone());
    }
    let text = std::fs::read_to_string(path)?;
    pipes.insert(path.to_path_buf(), text.clone());
    Ok(text)
}

/// Why a command that reads only `choice`, `score`, and `noul` questions cannot use `path`, when
/// the reason is a question of another type.
pub fn unsupported(path: &Path) -> Option<anyhow::Error> {
    let Some(questions) = with_primitives(path) else {
        return in_taxonomy(path);
    };
    let (id, question) = questions.iter().find(|(_, q)| is_primitive(q))?;
    Some(anyhow!(
        "Question '{id}' in {} has the type {}, and this command reads only choice, score, and noul questions. `schema validate`, `dataset import`, `dataset split`, `finetune prepare`, `finetune run`, `finetune verify`, `models push`, `classify`, and `eval` read it too. For this command, keep the other questions in a file of their own.",
        path.display(),
        question["type"].as_str().unwrap_or_default()
    ))
}

/// Why no command can use `path`, when a node of its taxonomy is a question of this module.
fn in_taxonomy(path: &Path) -> Option<anyhow::Error> {
    let levels: BTreeMap<String, Value> = serde_json::from_str(&schema_text(path).ok()?).ok()?;
    let nodes = levels
        .iter()
        .filter_map(|(l, nodes)| Some((l, nodes.as_object()?)));
    let mut nodes = nodes.flat_map(|(level, nodes)| nodes.iter().map(move |n| (level, n)));
    let (level, (id, question)) = nodes.find(|(_, (_, q))| is_primitive(q))?;
    Some(anyhow!(
        "Question '{id}' in `{level}` of {} has the type {}, and a question in a taxonomy can only be a choice question. Put it into a schema file without the taxonomy.",
        path.display(),
        question["type"].as_str().unwrap_or_default()
    ))
}

impl Schema {
    /// The questions in `path`, of every type.
    pub fn load(path: &Path) -> Result<Self> {
        let Some(questions) = with_primitives(path) else {
            let plain = crate::load_questions_from_file(path)?;
            let entries = plain.into_iter().map(|(id, q)| (id, Entry::Plain(q)));
            return Self::new(entries.collect());
        };
        let mut entries = BTreeMap::new();
        for (id, question) in questions {
            let wrong = |why: String| {
                let kind = question["type"]
                    .as_str()
                    .unwrap_or("question without a type");
                anyhow!("Question '{id}' ({kind}) in {}: {why}", path.display())
            };
            let entry = if is_primitive(&question) {
                let q = Primitive::deserialize(&question).map_err(|e| wrong(e.to_string()))?;
                q.validate().map_err(wrong)?;
                Entry::Primitive(q)
            } else {
                let q = serde_json::from_value(question.clone());
                Entry::Plain(q.map_err(|e| wrong(e.to_string()))?)
            };
            entries.insert(id, entry);
        }
        Self::new(entries)
            .with_context(|| format!("Malformed questions schema in: {}", path.display()))
    }

    /// [`Self::load`] for a file that has a `rank`, `span`, or `extract` question, else `None`.
    pub fn open(path: Option<&Path>) -> Result<Option<Self>> {
        path.filter(|p| with_primitives(p).is_some())
            .map(Self::load)
            .transpose()
    }

    fn new(entries: BTreeMap<String, Entry>) -> Result<Self> {
        let (mut questions, mut heads) = (BTreeMap::new(), BTreeMap::new());
        for (id, entry) in &entries {
            let parts = match entry {
                Entry::Primitive(Primitive::Extract(q)) => q.heads(id),
                other => vec![(id.clone(), other.clone())],
            };
            for (head, part) in parts {
                if questions.contains_key(&head) || heads.contains_key(&head) {
                    bail!(
                        "'{id}' needs a head called '{head}', and another question has that name. Rename one of them"
                    );
                }
                match part {
                    Entry::Plain(q) => drop(questions.insert(head, q)),
                    Entry::Primitive(q) => drop(heads.insert(head, q)),
                }
            }
        }
        Ok(Self {
            entries,
            questions,
            heads,
        })
    }

    /// The first `rank`, `span`, or `extract` question, for a message about it.
    pub fn first_primitive(&self) -> Option<(&str, &'static str)> {
        self.entries.iter().find_map(|(id, entry)| match entry {
            Entry::Primitive(q) => Some((id.as_str(), q.kind())),
            Entry::Plain(_) => None,
        })
    }

    /// The questions as a reader of data files wants them: it needs their ids, to tell the columns
    /// with labels from the inputs. The offsets of `span` and `extract` questions count in the text of
    /// the file, so the reader leaves it as it is. A command that `writes` the rows cleans the text and
    /// moves the offsets.
    pub fn label_ids(&self, writes: bool) -> BTreeMap<String, Question> {
        let question = |entry: &Entry| match entry {
            Entry::Plain(q) => q.clone(),
            Entry::Primitive(_) if writes => stand_in(false),
            Entry::Primitive(q) => reader_question(q.kind()),
        };
        let entries = self.entries.iter();
        entries.map(|(id, e)| (id.clone(), question(e))).collect()
    }

    /// The `choice`, `score`, and `noul` questions of the file itself.
    pub fn plain(&self) -> BTreeMap<String, Question> {
        let entries = self.entries.iter();
        let plain = entries.filter_map(|(id, entry)| match entry {
            Entry::Plain(q) => Some((id.clone(), q.clone())),
            Entry::Primitive(_) => None,
        });
        plain.collect()
    }

    fn primitives(&self) -> impl Iterator<Item = (&String, &Primitive)> {
        self.entries.iter().filter_map(|(id, entry)| match entry {
            Entry::Primitive(q) => Some((id, q)),
            Entry::Plain(_) => None,
        })
    }

    /// The label of `item` for question `id`. A label without a question's name is for the only
    /// question of the file.
    fn label<'a>(&self, item: &'a DataItem, id: &str) -> Option<&'a Value> {
        let labels = item.ground_truth.as_ref()?;
        let unnamed = || labels.get("default").filter(|_| self.entries.len() == 1);
        labels.get(id).or_else(unnamed).filter(|v| !v.is_null())
    }

    /// Whether `item` has a label for a `rank`, `span`, or `extract` question.
    pub fn is_labeled(&self, item: &DataItem) -> bool {
        self.primitives()
            .any(|(id, _)| self.label(item, id).is_some())
    }

    /// Put a label without a question's name under the only question of the file.
    pub fn name_labels(&self, items: &mut [DataItem]) {
        let Some((id, _)) = self.primitives().next().filter(|_| self.entries.len() == 1) else {
            return;
        };
        for labels in items.iter_mut().filter_map(|i| i.ground_truth.as_mut()) {
            if let Some(label) = labels.remove("default") {
                labels.entry(id.clone()).or_insert(label);
            }
        }
    }

    /// Refuse a fine-tune that cannot train the heads of the `rank`, `span`, and `extract` questions,
    /// and return a warning for each of its settings that they do not follow. `weighted` says that it
    /// uses --focal-gamma or --class-weights.
    pub fn check_training(
        &self,
        direct: bool,
        rdrop_alpha: f64,
        weighted: bool,
    ) -> Result<Vec<String>> {
        if let Some((id, kind)) = self.first_primitive().filter(|_| !direct) {
            bail!(
                "Question '{id}' has the type {kind}, which only a direct classifier can learn. Add --direct-head to train new heads on this model's encoder."
            );
        }
        let span = |(_, q): &(&String, &Primitive)| matches!(q, Primitive::Span(_));
        if let Some((id, _)) = self.heads.iter().find(span).filter(|_| rdrop_alpha > 0.0) {
            bail!(
                "--rdrop-alpha compares the answers of two passes, and '{id}' answers each token or turn on its own. Set --rdrop-alpha to 0."
            );
        }
        let first = self.heads.keys().next().filter(|_| weighted);
        Ok(first
            .map(|id| {
                format!(
                    "--focal-gamma and --class-weights change the loss of choice, score, and noul questions only, and not of '{id}'"
                )
            })
            .into_iter()
            .collect())
    }

    /// Write `heads.json` into a fine-tuning bundle: the question of each head that train.py trains,
    /// by id. Without a `rank`, `span`, or `extract` question, those are the ones of `schema.json`.
    pub fn write_heads(&self, bundle_dir: &Path) -> Result<()> {
        let path = bundle_dir.join("heads.json");
        if self.first_primitive().is_none() {
            // An earlier bundle in this directory can have left one.
            return match std::fs::remove_file(&path) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
                _ => Ok(()),
            };
        }
        let plain = self.questions.iter().map(|(id, q)| (id, json!(q)));
        let own = self.heads.iter().map(|(id, q)| (id, json!(q)));
        let heads: BTreeMap<_, _> = plain.chain(own).collect();
        std::fs::write(&path, serde_json::to_string_pretty(&heads)?)?;
        Ok(())
    }

    /// `items` with the labels of `rank`, `span`, and `extract` questions as train.py reads them,
    /// each under its head's id. The items have their final text, which the labels' offsets are for.
    pub fn training_rows(&self, mut items: Vec<DataItem>) -> Result<Vec<DataItem>> {
        for item in &mut items {
            if self.is_labeled(item) && python_writes_otherwise(&item.state) {
                item.state = Value::String(item.state_text().into_owned());
            }
            for (id, question) in self.primitives() {
                let Some(label) = self.label(item, id).cloned() else {
                    continue;
                };
                let wrong = |why: String| {
                    anyhow!("The label of row '{}' for question '{id}': {why}", item.id)
                };
                let labels = match question {
                    Primitive::Rank(q) => {
                        let candidates = q.candidates(item).map_err(wrong)?;
                        let grades = relevance(&label, &candidates).map_err(wrong)?;
                        let (candidates, grades) = rank::training_row(&candidates, &grades);
                        item.metadata.insert(q.candidates_field.clone(), candidates);
                        vec![(id.clone(), grades)]
                    }
                    Primitive::Span(q) => {
                        vec![(id.clone(), json!(q.gold(&label, item).map_err(wrong)?))]
                    }
                    Primitive::Extract(q) => {
                        let text = item.state_text();
                        q.head_labels(id, &label, &text).map_err(wrong)?
                    }
                };
                let all = item.ground_truth.get_or_insert_default();
                all.remove(id);
                all.extend(labels);
            }
        }
        Ok(items)
    }

    /// The answers for each item, in item order. The model reads a text once for all its questions,
    /// and each candidate of a `rank` question once with the text. With `labeled`, a `rank`, `span`,
    /// or `extract` question has an answer only for the items with a label for it.
    fn answer(
        &self,
        classifier: &LayaClassifier,
        items: &[DataItem],
        labeled: bool,
    ) -> Result<Vec<(String, Answers)>> {
        let config = classifier.config();
        let shared = self.model(config)?;
        let NativeModel::Direct(model) = &*shared else {
            bail!("{} is no direct classifier", config.checkpoint);
        };
        let mut out = Vec::with_capacity(items.len());
        // The model keeps this many texts, so the second look at each one costs no forward pass.
        for chunk in items.chunks(CACHED_TEXTS) {
            let mut plain: Vec<Option<DecisionResult>> = vec![None; chunk.len()];
            if !self.questions.is_empty() {
                let results = classifier.classify_batch(chunk, &self.questions)?;
                plain = results.into_iter().map(|(_, r)| Some(r)).collect();
            }
            let work: Vec<_> = chunk.iter().zip(plain).collect();
            let answers = map_items(&work, |(item, plain)| {
                self.answer_one(model, config, item, plain.as_ref(), labeled)
                    .with_context(|| format!("Item '{}'", item.id))
            });
            for (item, answer) in chunk.iter().zip(answers) {
                out.push((item.id.clone(), answer?));
            }
        }
        let mut partly = out.iter().filter(|(_, r)| r.read_in_part());
        if let Some((first, _)) = partly.next() {
            crate::ui::warn(&format!(
                "The model read only a part of {} item(s), the first is '{first}'. The JSON answers say what is missing, in `cut_candidates`, `unread_spans`, and `unread_turns`. For long texts, pass --chunk-strategy sliding-window, or train with a larger --max-len.",
                partly.count() + 1
            ));
        }
        Ok(out)
    }

    /// What [`Self::metrics`] reads: all candidates of each ranking, and no answer without a label.
    /// The rows of a file can be for different questions, and a row for another one has no candidates.
    pub fn answer_labeled(
        &self,
        classifier: &LayaClassifier,
        items: &[DataItem],
    ) -> Result<Vec<(String, Answers)>> {
        self.answer(classifier, items, true)
    }

    /// Every question's answer for each item, in item order. A ranking has the `top_k` candidates
    /// that its question asks for.
    pub fn classify(
        &self,
        classifier: &LayaClassifier,
        items: &[DataItem],
    ) -> Result<Vec<(String, Answers)>> {
        let mut results = self.answer(classifier, items, false)?;
        for (_, result) in &mut results {
            for (id, answer) in &mut result.answers {
                if let Answer::Primitive(PrimitiveAnswer::Rank(a)) = answer
                    && let Some(Primitive::Rank(RankQuestion { top_k: Some(k), .. })) =
                        self.heads.get(id)
                {
                    a.ranking.truncate(*k);
                }
            }
        }
        Ok(results)
    }

    /// The direct classifier of `config`, which has the head of every `rank` and `span` question.
    fn model(&self, config: &ClassifierConfig) -> Result<Arc<NativeModel>> {
        let spec = config.model_spec();
        let dir = spec.base_weights_dir();
        let needs = || {
            let (id, kind) = self.first_primitive().unwrap_or_default();
            format!(
                "Question '{id}' has the type {kind}, and only a model that was fine-tuned for it can answer it. Train one with `lemmata finetune run --direct-head --schema <this schema>`, and pass its artifacts with --adapter."
            )
        };
        if let Some(name) = config.external_id() {
            bail!(
                "{} {name} cannot get such heads: they are only for one model that lemmata loads itself, not for an ensemble, a server, or a model that runs its own Python code.",
                needs()
            );
        }
        if !uses_native(spec.family, &dir) {
            bail!(
                "{} Here the keyword mock would answer, because the backend is `mock` or {} has no weights.",
                needs(),
                dir.display()
            );
        }
        let model = shared_with_adapter(spec.family, &dir, spec.adapter_dir.as_deref())?;
        let NativeModel::Direct(direct) = &*model else {
            bail!("{} {} is no direct classifier.", needs(), spec.family);
        };
        for (id, question) in &self.heads {
            if let Some((kind, options)) = question.head() {
                direct.head(id, kind, &options)?;
            }
        }
        Ok(model)
    }

    fn answer_one(
        &self,
        model: &DirectModel,
        config: &ClassifierConfig,
        item: &DataItem,
        plain: Option<&DecisionResult>,
        labeled: bool,
    ) -> Result<Answers> {
        let start = Instant::now();
        let text = item.state_text();
        let strategy: ChunkStrategy = config.chunk_strategy;
        let none = BTreeMap::new();
        let parts = plain.map_or(&none, |r| &r.answers);
        // The `choice`, `score`, and `noul` questions have counted the text's tokens.
        let mut text_tokens = plain.map(|r| r.input_tokens);
        let mut pair_tokens = 0;
        let mut tokens_of = |id: &str, q: &SpanQuestion| {
            let (tokens, n) = model.tokens(id, &q.options(), &text, strategy)?;
            text_tokens.get_or_insert(n);
            anyhow::Ok(tokens)
        };
        let mut answers = BTreeMap::new();
        for (id, entry) in &self.entries {
            let primitive = matches!(entry, Entry::Primitive(_));
            if labeled && primitive && self.label(item, id).is_none() {
                continue;
            }
            let named = || format!("question '{id}'");
            let wrong = |why: String| anyhow!("question '{id}': {why}");
            let answer = match entry {
                Entry::Plain(_) => {
                    let answer = parts.get(id).with_context(named)?;
                    Answer::Plain(Box::new(answer.clone()))
                }
                Entry::Primitive(Primitive::Rank(q)) => {
                    let candidates = q.candidates(item).map_err(wrong)?;
                    let texts: Vec<&str> = candidates.iter().map(|c| c.text.as_str()).collect();
                    let ranked = model.rank(id, &[RELEVANCE.into()], &text, &texts, strategy);
                    let (logits, cut, n) = ranked.with_context(named)?;
                    pair_tokens += n;
                    let answer = q.answer(candidates, &logits, &cut);
                    Answer::Primitive(PrimitiveAnswer::Rank(answer))
                }
                Entry::Primitive(Primitive::Span(q)) => {
                    q.check_turns(item).map_err(wrong)?;
                    let tokens = tokens_of(id, q).with_context(named)?;
                    Answer::Primitive(PrimitiveAnswer::Span(q.answer(&tokens, item)))
                }
                Entry::Primitive(Primitive::Extract(q)) => {
                    let mut fields = BTreeMap::new();
                    for (head, _) in q.heads(id) {
                        if let Some(Primitive::Span(part)) = self.heads.get(&head) {
                            let tokens = tokens_of(&head, part).with_context(named)?;
                            fields.insert(head, tokens);
                        }
                    }
                    let answer = q.answer(id, parts, &fields, &text).map_err(wrong)?;
                    Answer::Primitive(PrimitiveAnswer::Extract(answer))
                }
            };
            answers.insert(id.clone(), answer);
        }
        let name = plain
            .map(|r| r.model.clone())
            .or_else(|| config.model_id_override.clone());
        let spent = start.elapsed().as_secs_f64() * 1000.0 + plain.map_or(0.0, |r| r.latency_ms);
        Ok(Answers {
            model: name.unwrap_or_else(|| config.checkpoint.repo_id().to_string()),
            answers,
            input_tokens: text_tokens.unwrap_or(0) + pair_tokens,
            latency_ms: (spent * 100.0).round() / 100.0,
        })
    }

    /// The metrics of each `rank`, `span`, and `extract` question over the items that have a label
    /// for it. `results` are what [`Self::answer_labeled`] gave for `items`.
    pub fn metrics(
        &self,
        items: &[DataItem],
        results: &[(String, Answers)],
    ) -> BTreeMap<String, Map<String, Value>> {
        let mut out = BTreeMap::new();
        for (id, question) in self.primitives() {
            let mut labeled = 0;
            let mut invalid = Vec::new();
            let mut judged = |item: &DataItem, why: Option<String>| match why {
                Some(why) => invalid.push(format!("item '{}': {why}", item.id)),
                None => labeled += 1,
            };
            let rows = items.iter().zip(results).filter_map(|(item, (_, r))| {
                match (self.label(item, id), r.answers.get(id)) {
                    (Some(label), Some(Answer::Primitive(answer))) => Some((item, label, answer)),
                    _ => None,
                }
            });
            let metrics = match question {
                Primitive::Rank(q) => {
                    let mut lists = Vec::new();
                    for (item, label, answer) in rows {
                        let PrimitiveAnswer::Rank(a) = answer else {
                            continue;
                        };
                        let gains = q.candidates(item).and_then(|c| a.gains(label, &c));
                        judged(item, gains.as_ref().err().cloned());
                        lists.extend(gains);
                    }
                    rank::metrics(&lists)
                }
                Primitive::Span(q) => {
                    let mut found = Vec::new();
                    for (item, label, answer) in rows {
                        let PrimitiveAnswer::Span(a) = answer else {
                            continue;
                        };
                        let gold = q.gold(label, item);
                        judged(item, gold.as_ref().err().cloned());
                        let text = item.state_text().into_owned();
                        found.extend(gold.map(|g| (a.spans.as_slice(), g, text)));
                    }
                    q.metrics(&found)
                }
                Primitive::Extract(q) => {
                    let mut records = Vec::new();
                    for (item, label, answer) in rows {
                        let PrimitiveAnswer::Extract(a) = answer else {
                            continue;
                        };
                        let gold = q.gold(label, &item.state_text());
                        judged(item, gold.as_ref().err().cloned());
                        records.extend(gold.map(|g| (a, g)));
                    }
                    q.metrics(&records)
                }
            };
            let mut row = Map::new();
            row.insert("type".into(), question.kind().into());
            row.insert("labeled".into(), labeled.into());
            if let Some(first) = invalid.first() {
                row.insert("invalid_labels".into(), invalid.len().into());
                row.insert("first_invalid_label".into(), first.as_str().into());
            }
            row.extend(metrics);
            out.insert(id.clone(), row);
        }
        out
    }
}

/// One item's answers.
#[derive(Debug, Clone, Serialize)]
pub struct Answers {
    pub model: String,
    pub answers: BTreeMap<String, Answer>,
    pub input_tokens: usize,
    pub latency_ms: f64,
}

impl Answers {
    /// Whether an answer says that the model did not read all of the item.
    fn read_in_part(&self) -> bool {
        self.answers.values().any(|answer| match answer {
            Answer::Plain(_) => false,
            Answer::Primitive(PrimitiveAnswer::Rank(a)) => !a.cut_candidates.is_empty(),
            Answer::Primitive(PrimitiveAnswer::Span(a)) => {
                !(a.unread_spans.is_empty() && a.unread_turns.is_empty())
            }
            Answer::Primitive(PrimitiveAnswer::Extract(a)) => !a.unread_spans.is_empty(),
        })
    }

    /// The answers to the file's own `choice`, `score`, and `noul` questions, as
    /// [`LayaClassifier::classify_batch`] gives them.
    pub fn plain(&self) -> DecisionResult {
        let answers = self.answers.iter();
        let plain = answers.filter_map(|(id, answer)| match answer {
            Answer::Plain(a) => Some((id.clone(), (**a).clone())),
            Answer::Primitive(_) => None,
        });
        DecisionResult {
            model: self.model.clone(),
            answers: plain.collect(),
            input_tokens: self.input_tokens,
            latency_ms: self.latency_ms,
        }
    }
}

/// The answer to one question of a file.
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum Answer {
    Plain(Box<DecisionAnswer>),
    Primitive(PrimitiveAnswer),
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum PrimitiveAnswer {
    Rank(RankAnswer),
    Span(SpanAnswer),
    Extract(ExtractAnswer),
}

impl PrimitiveAnswer {
    /// The answer in one line, and how sure the model is of it. `state` is the item's text.
    pub fn summary(&self, state: &str) -> (String, f64) {
        match self {
            Self::Rank(a) => {
                let ids: Vec<&str> = a.ranking.iter().map(|c| c.id.as_str()).collect();
                let top = a.ranking.first().map_or(0.0, |c| c.probability);
                (ids.join(" > "), top)
            }
            Self::Span(a) => {
                let part = |m: &span::Mark| {
                    let text = m.turn_id.as_deref().unwrap_or(&state[m.start..m.end]);
                    format!("{}: {text}", m.label)
                };
                let parts: Vec<String> = a.spans.iter().map(part).collect();
                match parts.is_empty() {
                    true => ("none".into(), a.confidence),
                    false => (parts.join("; "), a.confidence),
                }
            }
            Self::Extract(a) => (Value::Object(a.record.clone()).to_string(), a.confidence),
        }
    }
}

/// The `instructions` of a [`stand_in`] whose rows a reader must not clean.
const AS_IT_IS: &str = "as it is";

/// Stands for a question of this module where a reader of data files wants a [`Question`]. The reader
/// keeps its labels as the file has them, and with `as_it_is` also the text of the rows. No schema
/// can have a `choice` question without `criteria`.
fn stand_in(as_it_is: bool) -> Question {
    Question {
        criteria: None,
        ..Question::new_choice(if as_it_is { AS_IT_IS } else { "" }, Vec::new())
    }
}

/// What a reader of data files needs to know about a question of this type.
pub(crate) fn reader_question(kind: &str) -> Question {
    match kind {
        "rank" => stand_in(false),
        "span" | "extract" => stand_in(true),
        _ => Question::new_choice("", Vec::new()),
    }
}

pub(crate) fn is_stand_in(q: &Question) -> bool {
    q.qtype == QuestionType::Choice && q.criteria.is_none()
}

pub(crate) fn keeps_text(q: &Question) -> bool {
    is_stand_in(q) && q.instructions == AS_IT_IS
}

/// Whether `json.dumps` in Python writes a number of `state` in another form than this program does,
/// such as 3e-06 for 3e-6. The offsets of a label would be wrong in the text that train.py then reads.
fn python_writes_otherwise(state: &Value) -> bool {
    match state {
        Value::Number(n) => n
            .as_f64()
            .is_some_and(|x| n.is_f64() && x != 0.0 && !(1e-4..1e16).contains(&x.abs())),
        Value::Array(values) => values.iter().any(python_writes_otherwise),
        Value::Object(fields) => fields.values().any(python_writes_otherwise),
        _ => false,
    }
}

/// A number of an answer, with 4 decimals like the other answers.
fn round4<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_f64((value * 1e4).round() / 1e4)
}

/// A metric with 4 decimals, or `null` when it does not apply.
fn metric(value: Option<f64>) -> Value {
    value.map_or(Value::Null, |v| json!((v * 1e4).round() / 1e4))
}

/// Refuse an empty name, one with white space at an end, and one that is there twice.
fn distinct_names(field: &str, names: &[String]) -> Result<(), String> {
    for (i, name) in names.iter().enumerate() {
        if name.trim().is_empty() {
            return Err(format!("`{field}` has an empty name"));
        }
        if name.trim() != name {
            return Err(format!(
                "`{field}` has {name:?}, with white space at an end. Leave that out"
            ));
        }
        if names[..i].iter().any(|n| n.eq_ignore_ascii_case(name)) {
            return Err(format!("`{field}` has '{name}' twice"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::datasource::{DataSource, FileSource};
    use crate::engine::dataset::{Loader, RawFile, json_record};
    use crate::engine::doctor::DoctorOptions;
    use crate::engine::{
        DatasetImporter, DatasetSplitter, ImportConfig, ImportSource, SplitConfig,
    };
    use crate::model::HierarchicalSchema;
    use span::Mark;

    fn write(name: &str, schema: &Value) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("lemmata_primitives_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        std::fs::write(&path, schema.to_string()).unwrap();
        path
    }

    /// The schemas of the documentation, beside a question of each other type.
    fn mixed() -> Value {
        json!({
            "best_tool": {"type": "rank", "instructions": "Rank candidate tools by suitability for this user request",
                          "candidates_field": "candidates", "top_k": 5},
            "root_cause_turn": {"type": "span", "unit": "turn", "labels": ["root_cause", "symptom"],
                                "instructions": "Locate the agent turn where the failure originated"},
            "invoice_fields": {"type": "extract", "fields": {
                "currency": {"kind": "enum", "options": ["USD", "EUR", "GBP"]},
                "invoice_id": {"kind": "span", "pattern": "^INV-[0-9]+$"},
                "amount": {"kind": "span", "value_type": "number"},
                "is_duplicate": {"kind": "bool"}}},
            "team": {"type": "choice", "instructions": "Which team?", "allow_abstain": true,
                     "criteria": {"billing": null, "tech": "bugs", "abstain": "unclear"}},
            "urgency": {"type": "score", "instructions": "How urgent?", "criteria": ["low", "high"]},
            "churn": {"type": "noul", "instructions": "The customer may leave."},
        })
    }

    #[test]
    fn a_mixed_schema_compiles_onto_its_heads_and_keeps_its_own_text() {
        let path = write("mixed.json", &mixed());
        let schema = Schema::load(&path).unwrap();
        let questions: Vec<&str> = schema.questions.keys().map(String::as_str).collect();
        assert_eq!(
            questions,
            [
                "churn",
                "invoice_fields.currency",
                "invoice_fields.currency.null",
                "invoice_fields.is_duplicate",
                "invoice_fields.is_duplicate.null",
                "team",
                "urgency"
            ]
        );
        let heads: Vec<&str> = schema.heads.keys().map(String::as_str).collect();
        assert_eq!(
            heads,
            [
                "best_tool",
                "invoice_fields.amount",
                "invoice_fields.invoice_id",
                "root_cause_turn"
            ]
        );
        // The schema is written back as it was read, so its hash is that of the user's file.
        let written = serde_json::to_value(&schema.entries).unwrap();
        for (id, question) in mixed().as_object().unwrap() {
            assert_eq!(&written[id], question, "{id}");
        }
        assert!(Schema::open(Some(&path)).unwrap().is_some());
        let heads = path.with_file_name("heads.json");
        schema.write_heads(path.parent().unwrap()).unwrap();
        assert!(heads.exists());

        // A question called `coarse` makes no taxonomy of it, which would leave the others out.
        let mut other = mixed();
        other["coarse"] = other["team"].take();
        other.as_object_mut().unwrap().remove("team");
        let err = crate::load_questions_from_file(&write("coarse.json", &other)).unwrap_err();
        assert!(err.to_string().contains("Question 'best_tool'"), "{err}");

        // A file with other questions only is read as before.
        let plain = json!({"team": mixed()["team"], "churn": mixed()["churn"]});
        let path = write("plain.json", &plain);
        assert!(Schema::open(Some(&path)).unwrap().is_none());
        assert!(unsupported(&path).is_none());
        let schema = Schema::load(&path).unwrap();
        assert_eq!(
            serde_json::to_string(&schema.entries).unwrap(),
            serde_json::to_string(&crate::load_questions_from_file(&path).unwrap()).unwrap()
        );
        // train.py would train the heads of a file that an earlier bundle left.
        schema.write_heads(path.parent().unwrap()).unwrap();
        assert!(!heads.exists());
    }

    #[test]
    fn a_fine_tune_that_cannot_train_the_heads_is_refused() {
        let schema = Schema::load(&write("train.json", &mixed())).unwrap();
        for (direct, rdrop_alpha, why) in
            [(false, 0.0, "--direct-head"), (true, 0.5, "--rdrop-alpha")]
        {
            let err = schema
                .check_training(direct, rdrop_alpha, false)
                .unwrap_err();
            assert!(err.to_string().contains(why), "{err}");
        }
        assert!(schema.check_training(true, 0.0, false).unwrap().is_empty());
        let warnings = schema.check_training(true, 0.0, true).unwrap();
        assert!(warnings[0].contains("'best_tool'"), "{warnings:?}");
    }

    #[test]
    fn a_wrong_schema_says_what_to_fix() {
        let nested = json!({
            "coarse": {"type": "choice", "instructions": "i", "criteria": {"tools": null, "rest": null}},
            "branches": {"tools": {"type": "rank", "instructions": "i", "candidates_field": "c"}},
        });
        let nested = write("nested.json", &nested);
        for err in [
            Schema::load(&nested).unwrap_err(),
            HierarchicalSchema::load_from_file(&nested).unwrap_err(),
        ] {
            assert!(
                err.to_string().contains("Question 'tools' in `branches`"),
                "{err}"
            );
        }
        let extract = |fields: Value| json!({"type": "extract", "fields": fields});
        for (question, why) in [
            (json!({"type": "rank"}), "missing field `instructions`"),
            (
                json!({"type": "rank", "instructions": "i", "topk": 3}),
                "unknown field `topk`, expected one of",
            ),
            (
                json!({"type": "rank", "instructions": "i", "top_k": 0}),
                "Set it to 1 or more",
            ),
            (
                json!({"type": "span", "instructions": "i", "labels": ["a"]}),
                "missing field `unit`",
            ),
            (
                json!({"type": "span", "instructions": "i", "unit": "word", "labels": ["a"]}),
                "unknown variant `word`, expected `token` or `turn`",
            ),
            (
                json!({"type": "span", "instructions": "i", "unit": "turn", "labels": []}),
                "List the labels to find",
            ),
            (
                json!({"type": "span", "instructions": "i", "unit": "turn", "labels": ["a", "A"]}),
                "`labels` has 'A' twice",
            ),
            (extract(json!({})), "Name at least one"),
            (
                extract(json!({"c": {"kind": "enum", "options": ["USD"]}})),
                "field 'c': `options` has 1",
            ),
            (
                extract(json!({"c": {"kind": "enum", "options": ["a: b", "c"]}})),
                "has a ':'",
            ),
            (
                extract(json!({"c": {"kind": "enum", "options": ["a", " b "]}})),
                "`options` has \" b \", with white space",
            ),
            (
                extract(json!({"c": {"kind": "bool", "options": ["USD"]}})),
                "unknown field `options`",
            ),
            (
                extract(json!({"c": {"kind": "date"}})),
                "unknown variant `date`, expected one of",
            ),
            (
                extract(json!({"c": {"kind": "span", "pattern": "("}})),
                "is not a regular expression",
            ),
            (
                extract(json!({"c": {"kind": "span", "value_type": "date"}})),
                "unknown variant `date`",
            ),
        ] {
            let path = write("wrong.json", &json!({"q": question}));
            let err = format!("{:#}", Schema::load(&path).unwrap_err());
            assert!(err.contains("Question 'q'") && err.contains(why), "{err}");
        }
        let same = json!({"q": extract(json!({"c": {"kind": "bool"}})),
                          "q.c": {"type": "noul", "instructions": "i"}});
        let err = Schema::load(&write("same.json", &same)).unwrap_err();
        assert!(
            format!("{err:#}").contains("a head called 'q.c'"),
            "{err:#}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_schema_can_come_through_a_pipe() {
        use std::{io::Write, os::fd::AsRawFd};
        let (reader, mut writer) = std::io::pipe().unwrap();
        let noul = br#"{"q": {"type": "noul", "instructions": "i"}}"#;
        writer.write_all(noul).unwrap();
        drop(writer);
        let path = PathBuf::from(format!("/dev/fd/{}", reader.as_raw_fd()));
        assert!(Schema::open(Some(&path)).unwrap().is_none());
        assert_eq!(crate::load_questions_from_file(&path).unwrap().len(), 1);
    }

    #[test]
    fn rows_get_the_labels_that_train_py_reads() {
        let schema = Schema::load(&write("rows.json", &mixed())).unwrap();
        let row = json!({
            "id": "r1", "state": "INV-7 costs 12 EUR", "source_uri": "t",
            "metadata": {"candidates": ["web", {"id": "mail", "text": "Send mail"}]},
            "evidence_units": [{"id": "T01", "char_span": [0, 5]}],
            "ground_truth": {"best_tool": ["mail", "web"], "team": "tech",
                "root_cause_turn": [{"turn_id": "T01", "label": "symptom"}],
                "invoice_fields": {"invoice_id": "INV-7", "currency": "EUR", "amount": 12}},
        });
        let mut items = vec![serde_json::from_value::<DataItem>(row).unwrap()];
        assert!(schema.is_labeled(&items[0]));
        items = schema.training_rows(items).unwrap();
        assert_eq!(
            json!(items[0].ground_truth),
            json!({
                "best_tool": {"web": 1.0, "mail": 2.0},
                "invoice_fields.amount": [{"start": 12, "end": 14, "label": "amount"}],
                "invoice_fields.currency": "EUR", "invoice_fields.currency.null": false,
                "invoice_fields.invoice_id": [{"start": 0, "end": 5, "label": "invoice_id"}],
                "invoice_fields.is_duplicate.null": true,
                "root_cause_turn": [{"turn_id": "T01", "start": 0, "end": 5, "label": "symptom"}],
                "team": "tech",
            })
        );
        assert_eq!(
            items[0].metadata["candidates"],
            json!([{"id": "web", "text": "web"}, {"id": "mail", "text": "Send mail"}])
        );

        // Python writes 3e-06, so the offsets of the label would be wrong in the text that it reads.
        for (cost, as_text) in [(3e-6, true), (0.5, false)] {
            let row = json!({
                "id": "r2", "state": {"cost": cost, "text": "INV-7 for Zoé"}, "source_uri": "t",
                "ground_truth": {"invoice_fields": {"invoice_id": "INV-7"}},
            });
            let item: DataItem = serde_json::from_value(row).unwrap();
            let text = item.state_text().into_owned();
            let row = schema.training_rows(vec![item.clone()]).unwrap().remove(0);
            assert_eq!(row.state == json!(text), as_text, "{cost}");
            assert_eq!(row.state == item.state, !as_text, "{cost}");
        }

        // The only question of a file can leave its name out of the labels.
        let one = json!({"best_tool": mixed()["best_tool"]});
        let one = Schema::load(&write("one.json", &one)).unwrap();
        items[0].ground_truth = Some(BTreeMap::from([("default".into(), json!("web"))]));
        one.name_labels(&mut items);
        assert_eq!(json!(items[0].ground_truth), json!({"best_tool": "web"}));

        items[0].ground_truth = Some(BTreeMap::from([("best_tool".into(), json!("fax"))]));
        let err = schema.training_rows(items).unwrap_err().to_string();
        assert!(
            err.contains("row 'r1' for question 'best_tool'") && err.contains("'fax'"),
            "{err}"
        );
    }

    fn read(row: &Value, questions: BTreeMap<String, Question>) -> (Value, Vec<String>) {
        let config = ImportConfig::reading(Some(&questions));
        let mut loader = Loader::new(&config, false);
        let mut file = RawFile::default();
        file.rows.push((1, json_record(row.clone())));
        let items = loader.add(file, "rows", "rows", "rows").unwrap();
        (json!(items[0]), loader.report.warnings)
    }

    /// The reader takes "1" and "yes" for true, "none" for no label, and "a" and "A" for one option.
    #[test]
    fn a_reader_leaves_the_labels_of_these_questions_alone() {
        let schema = Schema::load(&write("labels.json", &mixed())).unwrap();
        let ranks = json!(["1", 1, "yes", "none", " a ", ["a", "A"], {"a": 2, "b": 1}]);
        for label in ranks.as_array().unwrap() {
            let labels = json!({
                "best_tool": label, "team": "tech",
                "root_cause_turn": [{"turn_id": "T01", "label": "symptom"}],
                "invoice_fields": {"invoice_id": {"start": 0, "end": 2}, "amount": "n/a", "currency": null},
            });
            let row = json!({"id": "r", "state": "Hi", "ground_truth": labels});
            for writes in [false, true] {
                let (item, warnings) = read(&row, schema.label_ids(writes));
                assert_eq!(item["ground_truth"], labels);
                assert!(warnings.is_empty(), "{warnings:?}");
            }
        }
    }

    /// Offsets count in the text of the file for a model that finds parts of it. A command that
    /// writes the rows cleans the text, and moves the offsets.
    #[test]
    fn offsets_fit_the_text_that_each_command_gives() {
        let schema = Schema::load(&write("offsets.json", &mixed())).unwrap();
        let text = "\u{FEFF}Hi\r\n\"Zo\u{e9}\"\r \0M\u{fc}\u{FEFF}ller\r\n\u{1F389} \\r INV-7\r\n";
        let parts = ["Zo\u{e9}", "\0M\u{fc}\u{FEFF}ller\r\n\u{1F389}", "INV-7"];
        let clean = |s: &str| s.replace(['\u{FEFF}', '\0'], "").replace("\r\n", "\n");
        let fields = json!({"a": ["x\r\n\0"], "b\r\n": 1, "note": text, "c": "\r\nZo\u{e9}"});
        for state in [json!(text), json!({"text": text}), fields] {
            let (old, escaped) = (DataItem::state_to_text(&state), state.get("note").is_some());
            let written = |s: &str| match escaped {
                true => json!(s).to_string().trim_matches('"').to_string(),
                false => s.to_string(),
            };
            let at = |part: &str| {
                let start = old.find(&written(part)).unwrap();
                json!({"start": start, "end": start + written(part).len(), "label": "x"})
            };
            let labels: Vec<Value> = parts.iter().map(|part| at(part)).collect();
            let span = [labels[0]["start"].clone(), labels[2]["end"].clone()];
            let row = json!({
                "id": "r", "state": state, "ground_truth": {"names": labels, "team": "tech"},
                "evidence_units": [{"id": "T01", "error": false, "char_span": span}],
            });
            let (same, _) = read(&row, schema.label_ids(false));
            for key in ["state", "ground_truth", "evidence_units"] {
                assert_eq!(same[key], row[key]);
            }

            for questions in [schema.label_ids(true), schema.plain()] {
                let (item, warnings) = read(&row, questions);
                assert!(warnings.is_empty(), "{warnings:?}");
                let text = DataItem::state_to_text(&item["state"]);
                let cut = |span: [&Value; 2]| {
                    let [start, end] = span.map(|n| n.as_u64().unwrap() as usize);
                    text[start..end].to_string()
                };
                assert!(!text.contains(['\r', '\0', '\u{FEFF}']), "{text:?}");
                for (label, part) in item["ground_truth"]["names"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .zip(parts)
                {
                    assert_eq!(cut([&label["start"], &label["end"]]), written(&clean(part)));
                }
                let turn = &item["evidence_units"][0]["char_span"];
                let turn = cut([&turn[0], &turn[1]]);
                assert!(
                    turn.starts_with("Zo\u{e9}") && turn.ends_with("INV-7"),
                    "{turn:?}"
                );
            }
        }
    }

    #[test]
    fn a_turn_that_fits_no_text_is_left_out() {
        let turn = json!({"id": "T01", "error": false, "char_span": [2, 999]});
        let row = json!({"id": "r", "state": "Zoe\r\n", "evidence_units": [turn]});
        let (item, warnings) = read(&row, BTreeMap::new());
        assert!(item["evidence_units"].is_null(), "{item}");
        assert!(warnings[0].contains("turns are left out"), "{warnings:?}");
    }

    /// The rows of `path` as `eval` reads them, and the exact F1 of a model that finds each name.
    fn perfect(schema: &Schema, path: &Path) -> (Vec<DataItem>, Value) {
        let items = FileSource::new(path)
            .read_items_for(&schema.label_ids(false))
            .unwrap();
        let answer = |item: &DataItem| {
            let text = item.state_text();
            let mark = Mark {
                turn_id: None,
                start: text.find("Zo").unwrap(),
                end: text.find(" owes").unwrap(),
                label: "person".into(),
                confidence: None,
            };
            let answer = SpanAnswer {
                spans: vec![mark],
                confidence: 1.0,
                unread_turns: Vec::new(),
                unread_spans: Vec::new(),
            };
            Answer::Primitive(PrimitiveAnswer::Span(answer))
        };
        let results: Vec<_> = items
            .iter()
            .map(|item| {
                let answers = Answers {
                    model: String::new(),
                    answers: BTreeMap::from([("names".to_string(), answer(item))]),
                    input_tokens: 0,
                    latency_ms: 0.0,
                };
                (item.id.clone(), answers)
            })
            .collect();
        let f1 = schema.metrics(&items, &results)["names"]["exact_f1"].clone();
        (items, f1)
    }

    #[test]
    fn a_perfect_model_stays_perfect_through_import_split_doctor_and_prepare() {
        let schema = json!({"names": {"type": "span", "instructions": "Find the names",
                                      "unit": "token", "labels": ["person"]}});
        let schema = Schema::load(&write("chain.json", &schema)).unwrap();
        let row = |i: usize| {
            let name = format!("Zo\u{e9}\0 M\u{FEFF}\u{fc}ller\r\n& S\u{f6}hne {i}");
            let text = format!("\u{FEFF}Hi {i}\r\n{name} owes us\r\n{i}.\0");
            let start = text.find(&name).unwrap();
            let label = json!([{"start": start, "end": start + name.len(), "label": "person"}]);
            json!({"id": format!("r{i}"), "state": text, "ground_truth": {"names": label, "vip": true}})
        };
        let rows: Vec<String> = (0..24).map(|i| row(i).to_string()).collect();
        let raw = write("chain.jsonl", &Value::Null);
        std::fs::write(&raw, rows.join("\n")).unwrap();
        let dir = raw.with_extension("out");
        let _ = std::fs::remove_dir_all(&dir);
        let mut files = vec![raw.clone()];

        let source = ImportSource::File(raw.clone());
        for (name, questions) in [("a.jsonl", None), ("b.jsonl", Some(schema.label_ids(true)))] {
            let config = ImportConfig {
                schema: questions,
                ..ImportConfig::default()
            };
            files.push(dir.join(name));
            DatasetImporter::import(&config, &source, files.last().map(|f| f.as_path())).unwrap();
        }
        let config = SplitConfig {
            dedup_sim: 0.0,
            ..SplitConfig::default()
        };
        DatasetSplitter::split_to_dir(&config, &raw, &schema.label_ids(true), &dir).unwrap();
        files.extend(["train", "val", "cal", "test"].map(|s| dir.join(s).with_extension("jsonl")));
        let vip = BTreeMap::from([("vip".to_string(), Question::new_noul("VIP?"))]);
        let fixed = dir.join("fixed.jsonl");
        let mut doctor = DoctorOptions::new(&raw);
        (doctor.fix, doctor.out) = (true, Some(fixed.clone()));
        crate::engine::doctor::run(&doctor, &vip).unwrap();
        files.push(fixed);

        for (i, path) in files.iter().enumerate() {
            let (items, f1) = perfect(&schema, path);
            assert_eq!(f1, 1.0, "{path:?}");
            assert_eq!(
                items[0].state_text().contains('\u{FEFF}'),
                i == 0,
                "{path:?}"
            );
            for row in schema.training_rows(items).unwrap() {
                let label = &row.ground_truth.as_ref().unwrap()["names"][0];
                let at = |key: &str| label[key].as_u64().unwrap() as usize;
                let text = &row.state_text()[at("start")..at("end")];
                assert!(
                    text.starts_with("Zo") && text.ends_with(char::is_numeric),
                    "{text:?}"
                );
            }
        }

        // No text fits a label that ends inside a character or after the text, that has a letter
        // without its accent or the accent alone, or of which the cleaning leaves nothing. A label of
        // messages counts in the text that --trajectory-format makes of them.
        let config = ImportConfig {
            normalize_nfc: true,
            ..ImportConfig::default()
        };
        let messages = json!({"messages": [{"role": "user", "content": "Hi\u{200B}\r\nZoe"}]});
        for (state, span) in [
            (json!("Zo\u{e9}\r\n"), [0, 3]),
            (json!("Zo\u{e9}\r\n"), [0, 999]),
            (json!("Zoe\u{301}\r\n"), [0, 3]),
            (json!("Zoe\u{301}\r\n"), [3, 5]),
            (json!("Zoe\0"), [3, 4]),
            (messages.clone(), [17, 20]),
        ] {
            let label = json!([{"start": span[0], "end": span[1], "label": "person"}]);
            let row = json!({"id": "bad", "state": state, "ground_truth": {"names": label}});
            std::fs::write(&raw, row.to_string()).unwrap();
            let out = dir.join("bad.jsonl");
            let err = DatasetImporter::import(&config, &source, Some(&out));
            let mut errors = vec![err.unwrap_err().to_string()];
            if state == messages {
                doctor.out = Some(dir.join("messages/bad.jsonl"));
                let err = crate::engine::doctor::run(&doctor, &vip).unwrap_err();
                errors.push(err.to_string());
            }
            for err in errors {
                assert!(
                    err.contains("'bad'") && err.contains("question 'names'"),
                    "{err}"
                );
            }
            assert!(!out.exists());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
