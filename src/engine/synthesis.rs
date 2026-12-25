use anyhow::{Result, anyhow, bail};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use super::dataset::{read_raw_rows, resolve_ckpt_token_limits};
use super::doctor::tokenizer;
use crate::model::adapter::TrainingManifest;
use crate::model::direct::is_direct_classifier;
use crate::model::native::MAX_OPTION_TOKENS;
use crate::model::{Checkpoint, ModelSpec, Question, QuestionType, estimate_tokens};

/// Texts per option that [`InferredSchemaResult::examples`] keeps.
const EXAMPLES: usize = 5;

/// Inferred schema report with token budget analysis.
#[derive(Debug, Clone)]
pub struct InferredSchemaResult {
    pub schema: BTreeMap<String, Question>,
    pub total_questions: usize,
    pub total_samples_analyzed: usize,
    pub token_budgets: BTreeMap<String, (usize, usize)>, // qid -> (est_tokens, max_budget)
    /// A few texts of each option, per question: `{qid: {option: [text]}}`. A level is an option by
    /// its index, and a yes/no question has `false` and `true`.
    pub examples: BTreeMap<String, BTreeMap<String, Vec<String>>>,
    /// What the user must know before the schema fits the data.
    pub notes: Vec<String>,
}

pub struct SchemaSynthesizer {
    checkpoint: Checkpoint,
    text_col: Option<String>,
    target_cols: Vec<String>,
}

impl SchemaSynthesizer {
    pub fn new(checkpoint: Checkpoint) -> Self {
        Self {
            checkpoint,
            text_col: None,
            target_cols: Vec::new(),
        }
    }

    pub fn with_text_col(mut self, col: impl Into<String>) -> Self {
        self.text_col = Some(col.into());
        self
    }

    pub fn with_target_cols(mut self, cols: Vec<String>) -> Self {
        self.target_cols = cols;
        self
    }

    /// Infer the schema of a data file that `dataset import` can read, or of a directory of them.
    pub fn infer_from_file(&self, path: &Path) -> Result<InferredSchemaResult> {
        let records = read_raw_rows(path)?;
        if records.is_empty() {
            bail!("Input file contains no rows: {}", path.display());
        }
        // Beside `ground_truth`, the fields of the state are inputs, and never a question.
        let labels: BTreeSet<String> = (records.iter())
            .filter_map(|r| r.get("ground_truth")?.as_object())
            .flat_map(|gt| gt.keys().cloned())
            .collect();
        let rows: Vec<_> = (records.into_iter())
            .map(Self::flatten_json_object)
            .collect();

        // Identify text column
        let text_column = if let Some(tc) = &self.text_col {
            tc.clone()
        } else {
            self.detect_text_column(&rows)?
        };

        // Identify target columns
        let targets = if !self.target_cols.is_empty() {
            self.target_cols.clone()
        } else {
            self.detect_target_columns(&rows, &text_column, &labels)
        };

        if targets.is_empty() {
            bail!("Could not identify any categorical or rubric columns to infer questions from");
        }

        let head_budget = self.checkpoint.head_budget();
        let mut result = InferredSchemaResult {
            total_questions: targets.len(),
            total_samples_analyzed: rows.len(),
            token_budgets: BTreeMap::new(),
            schema: BTreeMap::new(),
            examples: BTreeMap::new(),
            notes: Vec::new(),
        };
        for target in &targets {
            // Collect unique values and group texts by label
            let mut label_texts: BTreeMap<String, Vec<String>> = BTreeMap::new();
            for r in &rows {
                if let (Some(target_val), Some(text_val)) = (r.get(target), r.get(&text_column))
                    && !is_missing_label(target_val)
                {
                    let clean_target = target_val.trim().to_lowercase();
                    label_texts
                        .entry(clean_target)
                        .or_default()
                        .push(text_val.clone());
                }
            }
            let (q, est_tokens) =
                self.synthesize_question(target, &text_column, &rows, &label_texts, head_budget);
            let from_1 = q.qtype == QuestionType::Score
                && (q.criteria.as_ref()).is_some_and(|levels| levels[0] == "1");
            if from_1 {
                result.notes.push(format!(
                    "The scores of '{target}' count from 1, and lemmata counts levels from 0. Move the labels before you use this schema: `lemmata dataset doctor --fix`, or `lemmata dataset import --score-offset -1`"
                ));
            }
            let examples = label_texts.into_iter().map(|(label, texts)| {
                let option = match q.qtype {
                    QuestionType::Choice => label,
                    QuestionType::Score => {
                        let level: i64 = label.parse().unwrap_or_default();
                        (level - i64::from(from_1)).to_string()
                    }
                    QuestionType::Noul => is_yes(&label).to_string(),
                };
                let apart = texts.len().div_ceil(EXAMPLES).max(1);
                (option, texts.into_iter().step_by(apart).collect())
            });
            result.examples.insert(target.clone(), examples.collect());
            result
                .token_budgets
                .insert(target.clone(), (est_tokens, head_budget));
            result.schema.insert(target.clone(), q);
        }
        Ok(result)
    }

    fn synthesize_question(
        &self,
        target_col: &str,
        text_col: &str,
        rows: &[BTreeMap<String, String>],
        label_texts: &BTreeMap<String, Vec<String>>,
        head_budget: usize,
    ) -> (Question, usize) {
        let unique_labels: Vec<String> = label_texts.keys().cloned().collect();

        // 1. Check for boolean assertion -> Noul
        if unique_labels.len() == 2 {
            let is_bool = unique_labels.iter().all(|l| {
                matches!(
                    l.as_str(),
                    "true" | "false" | "yes" | "no" | "0" | "1" | "t" | "f"
                )
            });
            if is_bool {
                let instructions = format!(
                    "Evaluate whether {} holds true for this input",
                    target_col.replace('_', " ")
                );
                let q = Question::new_noul(instructions);
                let est_tokens = q
                    .render_options()
                    .iter()
                    .map(|o| estimate_tokens(o) + 1)
                    .sum();
                return (q, est_tokens);
            }
        }

        // 2. Check for ordinal rubric -> Score (an integer scale from 0, or from 1)
        let all_integers =
            !unique_labels.is_empty() && unique_labels.iter().all(|l| l.parse::<i64>().is_ok());
        if all_integers && unique_labels.len() <= 6 {
            let mut int_vals: Vec<i64> = unique_labels
                .iter()
                .filter_map(|l| l.parse::<i64>().ok())
                .collect();
            int_vals.sort();
            let min_val = *int_vals.first().unwrap_or(&0);
            let max_val = *int_vals.last().unwrap_or(&0);
            if min_val >= 0 && (1..=6).contains(&max_val) {
                // On a scale from 1, nobody gives a level 0.
                let first = min_val.min(i64::from(max_val > 1));
                let levels: Vec<String> = (first..=max_val).map(|v| v.to_string()).collect();
                let instructions =
                    format!("Rate {} on ordinal rubric", target_col.replace('_', " "));
                let q = Question::new_score(instructions, levels);
                let est_tokens = q
                    .render_options()
                    .iter()
                    .map(|o| estimate_tokens(o) + 1)
                    .sum();
                return (q, est_tokens);
            }
        }

        // 3. Multi-class Categorical -> Choice with synthesized criteria
        let mut criteria_map = serde_json::Map::new();
        let total_docs = rows.len() as f64;

        // Compute global document frequency
        let mut doc_freq: BTreeMap<String, usize> = BTreeMap::new();
        for r in rows {
            if let Some(txt) = r.get(text_col) {
                let words: BTreeSet<String> = extract_keywords(txt);
                for w in words {
                    *doc_freq.entry(w).or_default() += 1;
                }
            }
        }

        for (label, texts) in label_texts {
            let mut label_word_counts: BTreeMap<String, usize> = BTreeMap::new();
            for t in texts {
                for w in extract_keywords(t) {
                    *label_word_counts.entry(w).or_default() += 1;
                }
            }

            // Rank words by TF-IDF relative to corpus
            let mut scored_words: Vec<(String, f64)> = label_word_counts
                .into_iter()
                .map(|(w, count)| {
                    let df = *doc_freq.get(&w).unwrap_or(&1) as f64;
                    let idf = (total_docs / (df + 1.0)).ln().max(0.1);
                    let tf = count as f64 / texts.len() as f64;
                    let score = tf * idf;
                    (w, score)
                })
                .collect();

            scored_words.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

            // Take top 4-5 distinctive keywords
            let top_keywords: Vec<String> =
                scored_words.into_iter().take(5).map(|(w, _)| w).collect();

            let desc = if top_keywords.is_empty() {
                label.clone()
            } else {
                top_keywords.join(", ")
            };

            criteria_map.insert(label.clone(), serde_json::Value::String(desc));
        }

        // Apply knapsack token budget reduction if criteria exceed head budget
        let mut question = Question {
            qtype: QuestionType::Choice,
            instructions: format!(
                "Which {} best categorizes this request?",
                target_col.replace('_', " ")
            ),
            criteria: Some(serde_json::Value::Object(criteria_map)),
            hypothesis_template: None,
            allow_abstain: false,
        };

        // Iterative pruning to guarantee fitting into head_budget
        loop {
            let est_tokens: usize = question
                .render_options()
                .iter()
                .map(|o| estimate_tokens(o) + 1)
                .sum();

            if est_tokens <= head_budget {
                return (question, est_tokens);
            }

            // Prune longest criteria description
            if let Some(serde_json::Value::Object(map)) = &mut question.criteria {
                let mut longest_key = None;
                let mut max_words = 0;
                for (k, v) in map.iter() {
                    if let Some(s) = v.as_str() {
                        let cnt = estimate_tokens(s);
                        if cnt > max_words && cnt > 1 {
                            max_words = cnt;
                            longest_key = Some(k.clone());
                        }
                    }
                }

                if let Some(lk) = longest_key {
                    if let Some(serde_json::Value::String(s)) = map.get_mut(&lk) {
                        let trimmed: Vec<&str> = s.split(',').map(|w| w.trim()).collect();
                        if trimmed.len() > 1 {
                            *s = trimmed[..trimmed.len() - 1].join(", ");
                        } else {
                            break;
                        }
                    }
                } else {
                    break;
                }
            } else {
                break;
            }
        }

        let final_tokens = question
            .render_options()
            .iter()
            .map(|o| estimate_tokens(o) + 1)
            .sum();

        (question, final_tokens)
    }

    fn flatten_json_object(
        mut map: serde_json::Map<String, serde_json::Value>,
    ) -> BTreeMap<String, String> {
        let mut row = BTreeMap::new();
        let val_to_string = |v: serde_json::Value| match v {
            serde_json::Value::String(text) => text,
            serde_json::Value::Null => String::new(),
            other => other.to_string(),
        };

        // Unwrap canonical DataItem envelopes (`state` + `ground_truth`) if present
        let has_envelope = map.contains_key("state") || map.contains_key("ground_truth");
        if has_envelope {
            if let Some(id_val) = map.remove("id") {
                row.insert("id".to_string(), val_to_string(id_val));
            }
            if let Some(st) = map.remove("state") {
                match st {
                    serde_json::Value::String(s) => {
                        row.insert("text".to_string(), s);
                    }
                    serde_json::Value::Object(st_map) => {
                        for (k, v) in st_map {
                            row.insert(k, val_to_string(v));
                        }
                    }
                    other => {
                        row.insert("text".to_string(), val_to_string(other));
                    }
                }
            }
            if let Some(serde_json::Value::Object(gt_map)) = map.remove("ground_truth") {
                for (k, v) in gt_map {
                    row.insert(k, val_to_string(v));
                }
            }
            map.remove("source_uri");
            map.remove("metadata");
        }

        for (k, v) in map {
            row.entry(k).or_insert_with(|| val_to_string(v));
        }
        row
    }

    fn detect_text_column(&self, rows: &[BTreeMap<String, String>]) -> Result<String> {
        let candidate_names = [
            "text",
            "body",
            "input",
            "message",
            "description",
            "content",
            "feedback",
            "snippet",
        ];
        for name in candidate_names {
            if rows.iter().any(|r| r.contains_key(name)) {
                return Ok(name.to_string());
            }
        }

        // Fallback: choose the column with longest average length
        let mut col_lens: BTreeMap<String, usize> = BTreeMap::new();
        for r in rows.iter().take(50) {
            for (col, val) in r {
                *col_lens.entry(col.clone()).or_default() += val.len();
            }
        }

        let best_col = col_lens
            .into_iter()
            .max_by_key(|(_, l)| *l)
            .map(|(c, _)| c)
            .ok_or_else(|| anyhow::anyhow!("No columns found in data"))?;

        Ok(best_col)
    }

    fn detect_target_columns(
        &self,
        rows: &[BTreeMap<String, String>],
        text_col: &str,
        labels: &BTreeSet<String>,
    ) -> Vec<String> {
        let mut targets = Vec::new();
        let total = rows.len().max(1);

        let mut unique_vals_per_col: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for r in rows {
            for (k, v) in r {
                if k != text_col
                    && !is_missing_label(v)
                    && (labels.is_empty() || labels.contains(k))
                {
                    unique_vals_per_col
                        .entry(k.clone())
                        .or_default()
                        .insert(v.trim().to_lowercase());
                }
            }
        }

        for (col, vals) in unique_vals_per_col {
            // Target columns typically have between 2 and 20 discrete categories and are not identifier columns
            if col != "id"
                && !col.ends_with("_id")
                && vals.len() >= 2
                && vals.len() <= 20
                && (total <= 10 || vals.len() <= total / 2)
            {
                targets.push(col);
            }
        }

        targets
    }
}

/// Missing-value placeholders that CSV/JSON tables use for an unlabelled cell.
/// `"none"` is intentionally kept because it is a common real label (e.g. "no issue").
fn is_missing_label(raw: &str) -> bool {
    let t = raw.trim();
    t.is_empty()
        || t.eq_ignore_ascii_case("n/a")
        || t.eq_ignore_ascii_case("null")
        || t.eq_ignore_ascii_case("nan")
}

/// Whether a label of a yes/no question says yes.
fn is_yes(label: &str) -> bool {
    matches!(label, "true" | "yes" | "1" | "t")
}

/// Tokenize and clean text into informative keywords (ignoring standard English stopwords).
fn extract_keywords(text: &str) -> BTreeSet<String> {
    let stopwords = [
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "with", "is", "was",
        "are", "were", "be", "been", "have", "has", "had", "do", "does", "did", "this", "that",
        "it", "i", "we", "you", "they", "my", "our", "your", "their", "of", "from", "by", "as",
        "can", "will", "would", "should", "could", "please", "hello", "hi", "thanks", "thank",
    ];

    let mut words = BTreeSet::new();
    for raw in text.split(|c: char| !c.is_alphanumeric()) {
        let lower = raw.to_lowercase();
        // Two capitals are a name, such as UI, QA, or DB.
        let is_name = lower.len() == 2 && raw.chars().all(|c| c.is_ascii_uppercase());
        if is_name || (lower.len() >= 3 && !stopwords.contains(&lower.as_str())) {
            words.insert(lower);
        }
    }
    words
}

/// What [`SchemaKnapsackOptimizer::optimize`] did. The tokens of a question are those of its
/// instructions and options in the prompt of the model.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct SchemaOptimizationResult {
    pub original_tokens: usize,
    pub optimized_tokens: usize,
    pub target_budget: usize,
    pub pruned_clauses: usize,
    pub per_question_tokens: BTreeMap<String, (usize, usize)>, // qid -> (before, after)
    pub optimized_schema: BTreeMap<String, Question>,
    /// What still does not fit, and why.
    #[serde(default)]
    pub notes: Vec<String>,
}

/// Shortens the descriptions of options until a model reads each question in one pass. A Laya model
/// has `head_max_len` tokens for the instructions and all options of a question together.
pub struct SchemaKnapsackOptimizer {
    tokenizer: tokenizers::Tokenizer,
    head_max_len: usize,
}

/// A clause of a description, its tokens, and its keywords.
type Clause = (String, usize, usize);

/// The most that an option takes: its marker, and the tokens that the model reads of its text.
const LONGEST_OPTION: usize = 1 + MAX_OPTION_TOKENS;

impl SchemaKnapsackOptimizer {
    /// Reads the tokenizer and the config of `spec`, and not its weights.
    pub fn new(spec: &ModelSpec) -> Result<Self> {
        let family = spec.family;
        if family == Checkpoint::AutoRoute {
            bail!("route picks a model for each text. Name one model with -c, such as english.");
        }
        let config_dir = spec.active_config_dir();
        if !Checkpoint::laya_checkpoints().contains(&family) || is_direct_classifier(&config_dir) {
            bail!(
                "{} does not read the options of a question together, so they share no budget. `schema optimize` is for models such as english and multilingual.",
                spec.display_model_id()
            );
        }
        let dir = spec.base_weights_dir();
        let Some(tokenizer) = tokenizer(spec)? else {
            bail!(
                "There is no tokenizer of {family} in {}, and nothing else can count the tokens that the model reads. Run `lemmata models download {family}`.",
                dir.display()
            );
        };
        // As the model itself does: the value of its training, else that of its config.
        let manifest = TrainingManifest::load_opt(&config_dir);
        let manifest = manifest.or_else(|| TrainingManifest::load_opt(&dir));
        let trained = manifest.and_then(|m| m.base_model.head_max_len);
        Ok(Self {
            tokenizer,
            head_max_len: trained.unwrap_or_else(|| resolve_ckpt_token_limits(family, &dir).1),
        })
    }

    /// Drops the clauses with the fewest keywords until each question fits into `budget` tokens, by
    /// default all that the model reads.
    pub fn optimize(
        &self,
        questions: &BTreeMap<String, Question>,
        budget: Option<usize>,
    ) -> Result<SchemaOptimizationResult> {
        let budget = budget.unwrap_or(self.head_max_len);
        if budget > self.head_max_len {
            bail!(
                "--budget {budget} is more than the {} tokens (`head_max_len`) that this model reads. Give a smaller one, or name another model with -c.",
                self.head_max_len
            );
        }
        let mut result = SchemaOptimizationResult {
            target_budget: budget,
            ..Default::default()
        };
        for (qid, question) in questions {
            let (head, options) = self.tokens(question)?;
            let before = head + options.iter().sum::<usize>();
            let mut q = question.clone();
            if before > budget || options.iter().any(|&o| o > LONGEST_OPTION) {
                result.pruned_clauses += self.shorten(&mut q, budget)?;
            }
            let (_, options) = self.tokens(&q)?;
            let after = head + options.iter().sum::<usize>();
            let read = tokens_read(head, &options);
            if read > budget {
                let cut = if read > self.head_max_len {
                    " The model cuts the instructions, or reads the options in rounds."
                } else {
                    ""
                };
                result.notes.push(format!(
                    "'{qid}' takes {read} tokens, {head} of them for its instructions, and the budget is {budget}.{cut} Shorten the instructions or the options by hand, or group the options with `lemmata taxonomy`"
                ));
            }
            let long = options.iter().filter(|&&o| o > LONGEST_OPTION).count();
            if long > 0 {
                result.notes.push(format!(
                    "{long} option(s) of '{qid}' are still longer than the {MAX_OPTION_TOKENS} tokens that the model reads of one. Shorten them by hand"
                ));
            }
            result.original_tokens += before;
            result.optimized_tokens += after;
            result
                .per_question_tokens
                .insert(qid.clone(), (before, after));
            result.optimized_schema.insert(qid.clone(), q);
        }
        Ok(result)
    }

    fn count(&self, text: &str) -> Result<usize> {
        let encoding = self.tokenizer.encode(text, false);
        Ok(encoding.map_err(|e| anyhow!(e))?.len())
    }

    /// The tokens of the instructions, and of each option with its marker.
    fn tokens(&self, q: &Question) -> Result<(usize, Vec<usize>)> {
        let kind = format!("{:?}", q.qtype).to_lowercase();
        let head = self.count(&format!("{kind} question: {}", q.instructions))?;
        let options = q.render_options();
        let options = options
            .iter()
            .map(|o| Ok(1 + self.count(&format!(" {o}"))?));
        // The model keeps 16 tokens for the instructions, also when they are shorter.
        Ok((head.max(16), options.collect::<Result<_>>()?))
    }

    /// Drops clauses of the descriptions of `q`, and returns how many. Each option keeps one. If
    /// that is too much for `budget`, every description keeps all that the model reads of an option.
    fn shorten(&self, q: &mut Question, budget: usize) -> Result<usize> {
        let original = q.clone();
        let (head, tokens) = self.tokens(q)?;
        let mut room = budget.checked_sub(head);
        let mut options: Vec<(usize, Vec<Clause>)> = Vec::new();
        for (description, tokens) in descriptions(q).into_iter().zip(tokens) {
            let text = description.as_str().unwrap_or_default();
            let name = tokens.saturating_sub(self.count(&format!(" {text}"))?);
            let most = LONGEST_OPTION.saturating_sub(name);
            let mut clauses = Vec::new();
            for clause in split_clauses(text) {
                let keywords = extract_keywords(clause).len().max(1);
                let tokens = self.count(&format!(" {}", clause.trim()))?;
                clauses.push((clause.to_string(), tokens, keywords));
            }
            let mut fixed = name;
            if clauses.iter().all(|(_, tokens, _)| *tokens > most) {
                clauses.clear();
                fixed = tokens.min(LONGEST_OPTION);
            }
            room = room.and_then(|room| room.checked_sub(fixed));
            options.push((most, clauses));
        }
        loop {
            let shared = room.and_then(|room| share_room(&options, room));
            let one_pass = shared.is_some();
            let alone = |(most, clauses): &(usize, Vec<Clause>)| best_clauses(clauses, *most).pop();
            let kept = shared.unwrap_or_else(|| {
                let kept = options.iter().filter_map(alone);
                kept.map(|(_, kept)| kept).collect()
            });
            *q = original.clone();
            let mut dropped = 0;
            for ((description, (_, clauses)), kept) in
                descriptions(q).into_iter().zip(&options).zip(&kept)
            {
                if kept.len() < clauses.len() {
                    dropped += clauses.len() - kept.len();
                    let text: String = kept.iter().map(|&i| &*clauses[i].0).collect();
                    let marks = [',', ';', '，', '；', '、'];
                    *description = text.trim().trim_end_matches(marks).into();
                }
            }
            // A text can have a token more than its clauses.
            let (head, tokens) = self.tokens(q)?;
            let over = tokens_read(head, &tokens).saturating_sub(budget);
            if !one_pass || over == 0 {
                return Ok(dropped);
            }
            room = room.and_then(|room| room.checked_sub(over));
        }
    }
}

/// What the model reads of a question with these tokens: it cuts a longer option.
fn tokens_read(head: usize, options: &[usize]) -> usize {
    head + options
        .iter()
        .map(|&o| o.min(LONGEST_OPTION))
        .sum::<usize>()
}

/// The descriptions in a question, in the order of its options.
fn descriptions(q: &mut Question) -> Vec<&mut serde_json::Value> {
    match (q.qtype, &mut q.criteria) {
        (QuestionType::Choice, Some(serde_json::Value::Object(map))) => map.values_mut().collect(),
        (QuestionType::Score, Some(serde_json::Value::Array(levels))) => {
            levels.iter_mut().collect()
        }
        _ => Vec::new(),
    }
}

/// The parts of a description, each with the mark that ends it and the spaces after that. A mark
/// inside a word or a number ends none, as in `3.5`.
fn split_clauses(text: &str) -> Vec<&str> {
    let mut clauses = Vec::new();
    let mut from = 0;
    for (i, c) in text.char_indices() {
        let end = i + c.len_utf8();
        let next = text.len() - text[end..].trim_start().len();
        if i >= from && ("\n，；。、".contains(c) || (",;.".contains(c) && next > end)) {
            clauses.push(&text[from..next]);
            from = next;
        }
    }
    clauses.push(&text[from..]);
    clauses.retain(|clause| !clause.trim().is_empty());
    clauses
}

/// For each number of tokens up to `most`, the clauses with the most keywords that fit into it.
fn best_clauses(clauses: &[Clause], most: usize) -> Vec<(usize, Vec<usize>)> {
    let mut best = vec![(0, Vec::new()); most + 1];
    for (i, (_, tokens, keywords)) in clauses.iter().enumerate() {
        for room in (*tokens..=most).rev() {
            let (before, kept) = &best[room - tokens];
            if before + keywords > best[room].0 {
                best[room] = (before + keywords, [kept, &[i][..]].concat());
            }
        }
    }
    best
}

/// The clauses that each option keeps, for the most keywords in `room` tokens together. `options`
/// has the tokens that one description can take, and its clauses. `None` if there is no room for a
/// clause of each option.
fn share_room(options: &[(usize, Vec<Clause>)], room: usize) -> Option<Vec<Vec<usize>>> {
    // For each number of tokens, the keywords of the options so far.
    let mut keywords = vec![Some(0); room + 1];
    let mut steps = Vec::new();
    for (most, clauses) in options {
        let own = best_clauses(clauses, room.min(*most));
        let best: Vec<Option<(usize, Reverse<usize>)>> = (0..=room)
            .map(|room| {
                let shares = (0..own.len()).take(room + 1);
                let shares = shares.filter(|&s| clauses.is_empty() || !own[s].1.is_empty());
                let sum = |s: usize| Some((keywords[room - s]? + own[s].0, Reverse(s)));
                shares.filter_map(sum).max()
            })
            .collect();
        keywords = best.iter().map(|b| b.map(|(sum, _)| sum)).collect();
        steps.push((own, best));
    }
    let mut room = room;
    let mut kept = Vec::new();
    for (own, best) in steps.iter().rev() {
        let (_, Reverse(share)) = best[room]?;
        kept.push(own[share].1.clone());
        room -= share;
    }
    kept.reverse();
    Some(kept)
}
