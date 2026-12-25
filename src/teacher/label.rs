//! `lemmata teacher label`: send the queue to a teacher, pass every answer through the audit gate,
//! and write the accepted answers as dataset rows (design Interface 1): the teacher's hard labels in
//! `ground_truth`, its probabilities and confidence under `metadata`, with `label_source` and
//! `teacher_round`.
//!
//! The teacher is a child process that reads queue lines (spec §3) on stdin and writes one answer
//! line per item on stdout: any `--teacher-cmd`, or the embedded `teacher.py` for
//! `--teacher <provider>:<model>`. lemmata itself makes no network calls.
//!
//! Every answer is appended to a journal next to the output the moment it arrives, with the
//! SHA-256 of the line it answered, so a rerun after a failure or a crash counts what was paid for
//! against the budget, and reuses each answer for an item whose line is unchanged. That includes
//! an error: an item the teacher cannot answer is asked again only with `retry_errors`.

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{File, OpenOptions, TryLockError};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::datasource::DataItem;
use crate::engine::cache::{replace_file, uv_run, write_output, write_script};
use crate::engine::eval::{InvalidLabel, QuestionJudge};
use crate::engine::metrics::{cohens_kappa, label_warning};
use crate::engine::{
    DeterministicRng, TrainedInputsFilter, choice_labels, compute_item_set_digest,
    read_dataset_items, resolve_ground_truth_for_question, sha256_hex,
};
use crate::model::{Question, QuestionType};

/// The embedded PEP 723 runner behind `--teacher <provider>:<model>`.
pub const TEACHER_PY: &str = include_str!("templates/teacher.py");

/// The providers teacher.py knows.
pub const PROVIDERS: [&str; 7] = [
    "bedrock",
    "anthropic",
    "openai",
    "gemini",
    "vllm",
    "openai-compat",
    "mock",
];

/// Who answers the queue.
#[derive(Debug, Clone)]
pub enum Teacher {
    /// `<provider>:<model>`, run by the embedded teacher.py (`uv run`; plain `python3` for `mock:`).
    Provider {
        spec: String,
        /// Answers per item: more than 1 makes the vote shares `teacher_probs`.
        samples: u32,
        /// Requests in flight at a time.
        concurrency: u32,
        price_in_per_mtok: Option<f64>,
        price_out_per_mtok: Option<f64>,
        /// JSON of `{model: [input, output]}` in US dollars per million tokens, which adds to
        /// teacher.py's list prices or replaces them.
        prices_file: Option<PathBuf>,
    },
    /// Any shell command, run with `sh -c`.
    Cmd(String),
}

/// No cost ever passes a NaN budget, and a negative price would buy budget back.
pub(super) fn check_usd(flag: &str, usd: Option<f64>) -> Result<()> {
    if usd.is_some_and(|usd| !usd.is_finite() || usd < 0.0) {
        bail!("{flag} must be an amount in US dollars, 0 or more");
    }
    Ok(())
}

impl Teacher {
    /// Refuse a model spec, given with `flag`, or a price that teacher.py cannot use.
    pub(super) fn check(&self, flag: &str) -> Result<()> {
        let Self::Provider {
            spec,
            price_in_per_mtok,
            price_out_per_mtok,
            ..
        } = self
        else {
            return Ok(());
        };
        check_usd("--price-in-per-mtok", *price_in_per_mtok)?;
        check_usd("--price-out-per-mtok", *price_out_per_mtok)?;
        // Errors never echo the spec: a base URL in it could carry a secret.
        if !spec
            .split_once(':')
            .is_some_and(|(provider, model)| PROVIDERS.contains(&provider) && !model.is_empty())
        {
            bail!("{flag} takes <provider>:<model>, with provider one of {PROVIDERS:?}");
        }
        if let Some((provider, url, model)) = url_and_model(spec) {
            check_base_url(url)?;
            if model.is_empty() {
                bail!("{flag} takes {provider}:<base-url>|<model>");
            }
        }
        Ok(())
    }

    /// Start `cmd`, which is this teacher's.
    pub(super) fn spawn(&self, cmd: &mut Command) -> Result<Child> {
        cmd.spawn().map_err(|e| match self {
            Self::Provider { spec, .. } if !spec.starts_with("mock:") => anyhow!(
                "Cannot run `uv` ({e}). Install it with `curl -LsSf https://astral.sh/uv/install.sh | sh`"
            ),
            Self::Provider { .. } => anyhow!("Cannot run `python3` ({e})"),
            Self::Cmd(_) => anyhow!("Cannot start the teacher ({e})"),
        })
    }

    /// `metadata.label_source`: `teacher:<provider>:<model>`, or `teacher:cmd:<12 hex>` (the
    /// command's SHA-256, so a key on the command line is never stored). A vLLM or
    /// OpenAI-compatible base URL is recorded the same way, as `teacher:vllm:<12 hex>|<model>`.
    pub fn label_source(&self) -> String {
        let short_hash = |text: &str| sha256_hex(text.as_bytes())[..12].to_string();
        match self {
            Self::Provider { spec, .. } => match url_and_model(spec) {
                Some((provider, url, model)) => {
                    format!("teacher:{provider}:{}|{model}", short_hash(url))
                }
                None => format!("teacher:{spec}"),
            },
            Self::Cmd(cmd) => format!("teacher:cmd:{}", short_hash(cmd)),
        }
    }

    /// The first line of an answer journal: who answers, under which prompt.
    fn journal_header(&self, schema: &Value) -> Value {
        let mut header =
            json!({"teacher": self.label_source(), "prompt_sha256": self.prompt_hash(schema)});
        if let Self::Provider { samples, .. } = self {
            header["samples"] = json!(samples);
            header["prompt"] = json!(teacher_prompt());
        }
        header
    }

    /// What decides the answers besides the items: the schema, plus teacher.py's prompt and sample
    /// count, or the bytes of every file the command names.
    fn prompt_hash(&self, schema: &Value) -> String {
        let mut bytes = schema.to_string().into_bytes();
        match self {
            Self::Provider { samples, .. } => {
                bytes.extend_from_slice(teacher_prompt().as_bytes());
                bytes.extend_from_slice(samples.to_string().as_bytes());
            }
            Self::Cmd(cmd) => {
                for word in cmd.split_whitespace().filter(|w| Path::new(w).is_file()) {
                    bytes.extend(std::fs::read(word).unwrap_or_default());
                }
            }
        }
        sha256_hex(&bytes)
    }

    /// The teacher's process. `left` is what the budget still allows: teacher.py never spends
    /// more, and refuses a model it cannot price.
    pub(super) fn command(&self, left: Option<f64>) -> Result<Command> {
        match self {
            Self::Cmd(cmd) => {
                let mut c = Command::new("sh");
                c.arg("-c").arg(cmd);
                Ok(c)
            }
            Self::Provider {
                spec,
                samples,
                concurrency,
                price_in_per_mtok,
                price_out_per_mtok,
                prices_file,
            } => {
                let mut c = if spec.starts_with("mock:") {
                    // It needs no packages, so plain python3 runs it, without uv.
                    let mut c = Command::new("python3");
                    c.arg(teacher_py_path()?);
                    c
                } else {
                    uv_run("uv", &[], &teacher_py_path()?)?
                };
                c.arg("--teacher")
                    .arg(spec)
                    .arg("--samples")
                    .arg(samples.to_string())
                    .arg("--concurrency")
                    .arg(concurrency.to_string());
                for (flag, usd) in [
                    ("--price-in-per-mtok", price_in_per_mtok),
                    ("--price-out-per-mtok", price_out_per_mtok),
                    ("--max-usd", &left),
                ] {
                    if let Some(usd) = usd {
                        c.arg(flag).arg(usd.to_string());
                    }
                }
                if let Some(path) = prices_file {
                    c.arg("--prices-file").arg(path);
                }
                Ok(c)
            }
        }
    }
}

/// The name teacher.py gives its prompts. Its self-test checks that the name still fits them.
fn teacher_prompt() -> &'static str {
    TEACHER_PY
        .split_once("\nPROMPT = \"")
        .and_then(|(_, rest)| rest.split_once('"'))
        .expect("teacher.py names its prompts")
        .0
}

/// The provider, base URL, and model of a `vllm:` or `openai-compat:` spec.
pub(super) fn url_and_model(spec: &str) -> Option<(&str, &str, &str)> {
    let (provider, rest) = spec.split_once(':')?;
    if !matches!(provider, "vllm" | "openai-compat") {
        return None;
    }
    let (url, model) = rest.split_once('|').unwrap_or((rest, ""));
    Some((provider, url, model))
}

/// A base URL must not carry a secret: it reaches teacher.py's command line, so a key belongs in
/// `TEACHER_API_KEY`, never in a user, password, query, or fragment.
fn check_base_url(url: &str) -> Result<()> {
    let host = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))
        .and_then(|rest| rest.split('/').next());
    if host.is_none_or(str::is_empty) || url.contains(['@', '?', '#']) {
        bail!(
            "The base URL in --teacher must be http(s)://host[:port][/path], with no user, password, query, or fragment. Put an API key in TEACHER_API_KEY"
        );
    }
    Ok(())
}

/// Options of [`run`].
#[derive(Debug, Clone)]
pub struct LabelOptions {
    /// Queue from `teacher select`: spec §3 input lines with unique ids.
    pub queue: PathBuf,
    pub schema: PathBuf,
    pub teacher: Teacher,
    /// The most that this output may cost, over every attempt at it. teacher.py starts no request
    /// that could pass it. A command is stopped once the cost it reports passes it, and must
    /// report one.
    pub max_teacher_usd: Option<f64>,
    pub min_teacher_confidence: f64,
    /// Gold val rows: a stratified sample of them audits the teacher before any labelling.
    pub audit_val: Option<PathBuf>,
    pub audit_val_sample: usize,
    pub min_teacher_val_acc: Option<f64>,
    /// Written to each row's `metadata.teacher_round`.
    pub round: u32,
    /// Labelled rows. `<stem>.rejected.jsonl`, `<stem>.summary.json`, and the answer journals
    /// `<stem>.answers.jsonl` and `<stem>.audit_answers.jsonl` go next to it.
    pub output: PathBuf,
    /// Where audit results are kept, keyed by teacher, prompt hash, and sample (the CLI uses
    /// `runs/teacher/audit`).
    pub audit_cache_dir: PathBuf,
    /// Ask again for the items whose answer in the journal is an error. What the errors cost still
    /// counts.
    pub retry_errors: bool,
}

/// What [`run`] did; also written to `<output stem>.summary.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LabelSummary {
    /// The rows' `label_source`.
    pub teacher: String,
    /// Items sent to the teacher over every attempt at this output.
    pub items_sent: usize,
    pub accepted: usize,
    /// Rows in `<stem>.rejected.jsonl`.
    #[serde(default)]
    pub rejected: usize,
    /// Rejected rows per reason (a row with two reasons counts under both).
    pub rejected_by_reason: BTreeMap<String, usize>,
    /// What the answers cost over every attempt at this output (a rerun reuses the answers in
    /// its journals, never buying them twice), and the most that the lost replies can cost, plus
    /// the val audit unless another output paid for it (the cache).
    pub cost_usd: f64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub audit: Option<AuditSummary>,
}

/// The teacher on a stratified sample of gold val rows.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditSummary {
    pub sample: usize,
    /// Share of (row, question) labels the teacher got right. A rejected or missing answer is wrong.
    pub accuracy: f64,
    pub accuracy_by_question: BTreeMap<String, f64>,
    /// Cohen's kappa between gold and teacher labels, per question.
    pub kappa: BTreeMap<String, f64>,
    /// What the audit cost when it ran.
    pub cost_usd: f64,
    /// This run read the result from the audit cache and paid nothing for it.
    #[serde(default)]
    pub cached: bool,
}

struct Queued {
    id: String,
    state: Value,
    line: String,
}

/// Label the queue and write the rows, the rejected answers, and the summary.
pub fn run(opts: &LabelOptions) -> Result<LabelSummary> {
    if !(0.0..=1.0).contains(&opts.min_teacher_confidence)
        || opts
            .min_teacher_val_acc
            .is_some_and(|a| !(0.0..=1.0).contains(&a))
    {
        bail!("--min-teacher-confidence and --min-teacher-val-acc must be between 0 and 1");
    }
    opts.teacher.check("--teacher")?;
    check_usd("--max-teacher-usd", opts.max_teacher_usd)?;
    let questions = crate::load_questions_from_file(&opts.schema)?;
    let schema = serde_json::to_value(&questions)?;
    let mut queue = read_queue(&opts.queue, &schema)?;
    let mut summary = LabelSummary {
        teacher: opts.teacher.label_source(),
        items_sent: 0,
        accepted: 0,
        rejected: 0,
        rejected_by_reason: BTreeMap::new(),
        cost_usd: 0.0,
        input_tokens: 0,
        output_tokens: 0,
        audit: None,
    };
    let mut rejected = Vec::new();

    if let Some(val_path) = &opts.audit_val {
        let val = read_dataset_items(val_path, &questions)?;
        super::ensure_gold_only(&val, val_path)?;
        // A queue row that repeats a val row is never sent: val rows must not reach train.
        let filter = TrainedInputsFilter::from_items(&val);
        queue.retain(|q| {
            let item = DataItem::new(q.id.clone(), q.state.clone(), "");
            let in_val = filter
                .check_overlap(std::slice::from_ref(&item))
                .has_overlap();
            if in_val {
                rejected.push(json!({"id": q.id, "reasons": ["in_val"]}));
            }
            !in_val
        });
        let audit = audit(opts, &questions, &schema, &val, &mut summary)?;
        if let Some(min) = opts.min_teacher_val_acc
            && audit.accuracy < min
        {
            bail!(
                "The teacher's accuracy on {} val rows is {:.2} (kappa {:?}), below --min-teacher-val-acc {min}. Nothing was labelled",
                audit.sample,
                audit.accuracy,
                audit.kappa
            );
        }
        summary.audit = Some(audit);
    }

    let budget = opts.max_teacher_usd.map(|b| b - summary.cost_usd);
    let items: Vec<(&str, &str)> = queue
        .iter()
        .map(|q| (q.id.as_str(), q.line.as_str()))
        .collect();
    let journal = opts.output.with_extension("answers.jsonl");
    let header = opts.teacher.journal_header(&schema);
    let asked = ask(opts, &items, budget, &journal, &header)?;
    add_spend(&mut summary, &asked);
    summary.items_sent = asked.sent;
    let ids: Vec<&str> = queue.iter().map(|q| q.id.as_str()).collect();
    let mut gated = gate(&asked, &ids, &questions, opts.min_teacher_confidence);
    rejected.append(&mut gated.rejected);

    let items: Vec<DataItem> = queue
        .iter()
        .filter_map(|q| {
            let accepted = gated.accepted.remove(&q.id)?;
            let mut metadata = BTreeMap::from([
                ("label_source".to_string(), json!(summary.teacher)),
                ("teacher_round".to_string(), json!(opts.round)),
            ]);
            if !accepted.confidence.is_empty() {
                metadata.insert("teacher_confidence".into(), json!(accepted.confidence));
            }
            if !accepted.probs.is_empty() {
                metadata.insert("teacher_probs".into(), json!(accepted.probs));
            }
            let source_uri = opts.queue.display().to_string();
            Some(
                DataItem::new(q.id.clone(), q.state.clone(), source_uri)
                    .with_ground_truth(accepted.labels)
                    .with_metadata(metadata),
            )
        })
        .collect();
    summary.accepted = items.len();
    summary.rejected = rejected.len();
    for row in &rejected {
        let kinds: BTreeSet<&str> = row["reasons"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|r| r.as_str()?.split(':').next())
            .collect();
        for kind in kinds {
            *summary
                .rejected_by_reason
                .entry(kind.to_string())
                .or_insert(0) += 1;
        }
    }

    if let Some(parent) = opts.output.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let mut out_bytes = Vec::new();
    for item in &items {
        serde_json::to_writer(&mut out_bytes, item)?;
        out_bytes.push(b'\n');
    }
    write_output(&opts.output, out_bytes)?;
    let rejected_text: String = rejected.iter().map(|r| format!("{r}\n")).collect();
    replace_file(&opts.output.with_extension("rejected.jsonl"), |out| {
        Ok(out.write_all(rejected_text.as_bytes())?)
    })?;
    replace_file(&opts.output.with_extension("summary.json"), |out| {
        Ok(serde_json::to_writer_pretty(out, &summary)?)
    })?;
    if let Some(failure) = asked.failure {
        bail!(
            "{failure}. The {} answers that arrived and passed the gate are in {}",
            summary.accepted,
            opts.output.display()
        );
    }
    Ok(summary)
}

/// The queue's lines, each re-pointed at `schema` (the schema the gate checks).
fn read_queue(path: &Path, schema: &Value) -> Result<Vec<Queued>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("Cannot read the queue {}", path.display()))?;
    let mut seen = HashSet::new();
    let mut queue = Vec::new();
    for (n, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let at = || format!("{}:{}", path.display(), n + 1);
        let mut obj: Map<String, Value> =
            serde_json::from_str(line).with_context(|| format!("{}: not a JSON object", at()))?;
        let id = obj
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("{}: no string id", at()))?
            .to_string();
        let state = obj
            .get("state")
            .cloned()
            .ok_or_else(|| anyhow!("{}: no state", at()))?;
        if !seen.insert(id.clone()) {
            bail!(
                "{}: the id {id:?} repeats. The gate matches answers to items by id",
                at()
            );
        }
        obj.insert("schema".into(), schema.clone());
        queue.push(Queued {
            id,
            state,
            line: Value::Object(obj).to_string(),
        });
    }
    Ok(queue)
}

/// Ask the teacher on a stratified sample of gold val rows, or read the cached result.
fn audit(
    opts: &LabelOptions,
    questions: &BTreeMap<String, Question>,
    schema: &Value,
    val: &[DataItem],
    summary: &mut LabelSummary,
) -> Result<AuditSummary> {
    let sample = stratified_sample(val, opts.audit_val_sample);
    if sample.is_empty() {
        bail!(
            "The val audit sample is empty: --audit-val-sample must be at least 1, and the --audit-val file needs gold-labelled rows"
        );
    }
    let digest = compute_item_set_digest(&sample);
    let key = sha256_hex(
        format!(
            "{}\0{}\0{digest}",
            opts.teacher.label_source(),
            opts.teacher.prompt_hash(schema),
        )
        .as_bytes(),
    );
    let cache = opts.audit_cache_dir.join(format!("{}.json", &key[..16]));
    // An earlier attempt at this output paid for its audit answers here: reuse and count them.
    let journal = opts.output.with_extension("audit_answers.jsonl");
    if !journal.exists()
        && let Ok(text) = std::fs::read_to_string(&cache)
        && let Ok(mut cached) = serde_json::from_str::<AuditSummary>(&text)
    {
        cached.cached = true;
        return Ok(cached);
    }

    // Queue-shaped lines, without a gold label.
    let lines: Vec<String> = sample
        .iter()
        .map(|item| {
            json!({"id": item.id, "state": item.state, "schema": schema,
                   "system1_priors": {}, "escalation_reasons": []})
            .to_string()
        })
        .collect();
    let items: Vec<(&str, &str)> = sample
        .iter()
        .zip(&lines)
        .map(|(item, line)| (item.id.as_str(), line.as_str()))
        .collect();
    // The audit's answers stand for this sample alone: answers to another are another audit.
    let mut header = opts.teacher.journal_header(schema);
    header["sample_sha256"] = json!(digest);
    let asked = ask(opts, &items, opts.max_teacher_usd, &journal, &header)?;
    add_spend(summary, &asked);
    if let Some(failure) = asked.failure {
        bail!("The val audit failed: {failure}");
    }
    if asked.stopped {
        bail!(
            "--max-teacher-usd ran out during the val audit, after ${:.4}. Raise it, or lower --audit-val-sample",
            asked.cost_usd
        );
    }
    let ids: Vec<&str> = sample.iter().map(|i| i.id.as_str()).collect();
    // The audit measures the teacher itself, so no confidence floor applies.
    let gated = gate(&asked, &ids, questions, 0.0);

    let mut pairs: BTreeMap<&str, Vec<(String, String)>> = BTreeMap::new();
    let mut unknown = Vec::new();
    for item in &sample {
        for (qid, q) in questions {
            let Some(label) = resolve_ground_truth_for_question(
                item.ground_truth.as_ref(),
                qid,
                q,
                questions.len(),
            ) else {
                continue;
            };
            let Some(gold) = canonical_label(q, label) else {
                // `eval` takes some labels that no teacher gives: no option, an option's text, 2.5.
                if let Err(reason) = QuestionJudge::new(qid, q, &BTreeMap::new()).gold(Some(label))
                {
                    unknown.push(InvalidLabel {
                        item_id: item.id.clone(),
                        question_id: qid.clone(),
                        reason,
                    });
                }
                continue;
            };
            let said = gated
                .accepted
                .get(&item.id)
                .and_then(|a| a.labels.get(qid))
                .map_or_else(|| "<none>".to_string(), label_key);
            pairs.entry(qid).or_default().push((label_key(&gold), said));
        }
    }
    if let Some(warning) = label_warning(&unknown) {
        crate::ui::warn(&format!("--audit-val: {warning}"));
    }
    let right = |p: &[(String, String)]| p.iter().filter(|(g, t)| g == t).count();
    let total: usize = pairs.values().map(Vec::len).sum();
    if total == 0 {
        bail!("No gold label in the audit sample matches the schema");
    }
    let result = AuditSummary {
        sample: sample.len(),
        accuracy: pairs.values().map(|p| right(p)).sum::<usize>() as f64 / total as f64,
        accuracy_by_question: pairs
            .iter()
            .map(|(q, p)| (q.to_string(), right(p) as f64 / p.len() as f64))
            .collect(),
        kappa: pairs
            .iter()
            .map(|(q, p)| (q.to_string(), cohens_kappa(p)))
            .collect(),
        cost_usd: asked.cost_usd,
        cached: false,
    };
    std::fs::create_dir_all(&opts.audit_cache_dir)?;
    replace_file(&cache, |out| {
        Ok(serde_json::to_writer_pretty(out, &result)?)
    })?;
    Ok(result)
}

/// Up to `n` gold rows, one per stratum (the rows' joint gold labels) in turn, so every stratum
/// gets an equal share. The strata, and the rows in each, are shuffled with a fixed seed: with
/// more strata than `n`, any can be drawn, and the same val file gives the same sample, so the
/// cache hits.
fn stratified_sample(val: &[DataItem], n: usize) -> Vec<DataItem> {
    let mut strata: BTreeMap<String, Vec<&DataItem>> = BTreeMap::new();
    for item in val
        .iter()
        .filter(|i| i.ground_truth.as_ref().is_some_and(|g| !g.is_empty()))
    {
        let key = serde_json::to_string(&item.ground_truth).unwrap_or_default();
        strata.entry(key).or_default().push(item);
    }
    let mut rng = DeterministicRng::new(42);
    for rows in strata.values_mut() {
        rng.shuffle(rows);
    }
    let mut strata: Vec<_> = strata.into_values().collect();
    rng.shuffle(&mut strata);
    let mut sample = Vec::new();
    for round in 0.. {
        let before = sample.len();
        for rows in &strata {
            if sample.len() < n
                && let Some(item) = rows.get(round)
            {
                sample.push((*item).clone());
            }
        }
        if sample.len() == before || sample.len() >= n {
            break;
        }
    }
    sample
}

/// What came back from one teacher process.
#[derive(Default)]
struct Asked {
    answers: Vec<String>,
    /// Lines written to the teacher's stdin.
    sent: usize,
    /// The budget ended the run.
    stopped: bool,
    cost_usd: f64,
    input_tokens: u64,
    output_tokens: u64,
    /// How the teacher failed, if it did (not when the budget ended the run).
    failure: Option<String>,
}

impl Asked {
    /// Count the cost and tokens `answer` reports.
    fn pay(&mut self, answer: &Answer) {
        let number = |k: &str| answer.get(k).and_then(Value::as_f64).unwrap_or(0.0);
        self.cost_usd += cost_of(answer).unwrap_or(0.0);
        self.input_tokens += number("input_tokens").max(0.0) as u64;
        self.output_tokens += number("output_tokens").max(0.0) as u64;
    }
}

/// An answer journal line: an answer as the teacher sent it, and the SHA-256 of the line it
/// answered (none when its id names no item asked about).
#[derive(Serialize, Deserialize)]
struct Journaled {
    sent_sha256: Option<String>,
    answer: String,
    /// `terminal_error` for an item that no try can answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    status: Option<String>,
}

/// The fields of an answer line: none when it is not a JSON object.
pub(super) type Answer = Map<String, Value>;

pub(super) fn read_answer(line: &str) -> Answer {
    serde_json::from_str(line).unwrap_or_default()
}

/// The id an answer names.
pub(super) fn answer_id(answer: &Answer) -> Option<String> {
    Some(answer.get("id")?.as_str()?.to_string())
}

/// The cost that an answer reports. A negative one is none: it must not buy budget back.
pub(super) fn cost_of(answer: &Answer) -> Option<f64> {
    answer.get("cost_usd")?.as_f64().filter(|usd| *usd >= 0.0)
}

/// The gate's reason for an answer that reports an error: `terminal_error` when no try can answer
/// the item (too long, refused, malformed), and `teacher_error` otherwise.
fn error_reason(answer: &Answer) -> Option<&'static str> {
    let reports = |field: &str| answer.get(field).is_some_and(|e| !e.is_null());
    if reports("terminal_error") {
        Some("terminal_error")
    } else if reports("error") {
        Some("teacher_error")
    } else {
        None
    }
}

/// The prompt of v0.1.5 and v0.1.6, whose journals do not name it.
const UNNAMED_PROMPT: &str = "72f42519ae307b0c";

/// Whether a journal that starts with the line `found` holds answers under `header`. v0.1.5 and
/// v0.1.6 hashed the whole of teacher.py in it. Its code has changed since, so their answers stand
/// for as long as the prompt is the one that they sent. v0.1.5 did not note the sample count
/// either: its answers count as single ones.
fn same_teacher(found: &str, header: &Value) -> bool {
    let mut found = read_answer(found);
    if header["prompt"] == UNNAMED_PROMPT && !found.contains_key("prompt") {
        found.entry("samples").or_insert(json!(1));
        for field in ["prompt", "prompt_sha256"] {
            found.insert(field.into(), header[field].clone());
        }
    }
    Value::Object(found) == *header
}

fn add_spend(summary: &mut LabelSummary, asked: &Asked) {
    summary.cost_usd += asked.cost_usd;
    summary.input_tokens += asked.input_tokens;
    summary.output_tokens += asked.output_tokens;
}

/// An answer journal, locked until this is dropped. Closing the file is not enough: a process that
/// another thread is just starting can hold a copy of it.
struct Record(File);

impl Drop for Record {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

/// teacher.py's exit status when the budget ends the run (`BUDGET_SPENT` there).
const BUDGET_SPENT: i32 = 3;

const NO_COST: &str = "The --teacher-cmd program printed a line without `cost_usd`, so --max-teacher-usd could never stop it. Let it report what each answer cost (0 if that was free) and print nothing else, or run without --max-teacher-usd";

/// Ask the teacher about the `(id, line)` items that `journal` holds no answer to, and append
/// each answer to `journal` the moment it arrives, with the SHA-256 of the line it answered, so
/// whatever stops this run, an answer is paid for once and its cost is never lost. An earlier
/// answer is reused only for the very line it answered: an item whose line changed is asked again,
/// though the earlier answer still counts as spent, and with `retry_errors` so is an item whose
/// earlier answer is an error. A new journal starts with `header`; one with another header holds
/// answers under another teacher, prompt, or audit sample, and is refused, and so is one that
/// another run is writing to. Returns the reused answers and the new ones.
///
/// The lines stream from a writer thread. teacher.py keeps to `budget` by itself. A command is
/// killed (its whole process group) once the answers' reported cost passes `budget`: what arrived
/// is kept, and the items it was already working on can still be paid for. At Ctrl-C the teacher
/// is asked to stop, and what it still answers is kept too (`interrupt`).
fn ask(
    opts: &LabelOptions,
    items: &[(&str, &str)],
    budget: Option<f64>,
    journal: &Path,
    header: &Value,
) -> Result<Asked> {
    let teacher = &opts.teacher;
    let sha: HashMap<&str, String> = items
        .iter()
        .map(|(id, line)| (*id, sha256_hex(line.as_bytes())))
        .collect();
    let mut asked = Asked::default();
    let mut answered = HashSet::new();
    let is_command = matches!(teacher, Teacher::Cmd(_));

    if let Some(dir) = journal.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let file = OpenOptions::new()
        .read(true)
        .append(true)
        .create(true)
        .open(journal)
        .with_context(|| format!("Cannot write {}", journal.display()))?;
    // Two runs would each pay for the items without an answer.
    match file.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => bail!(
            "Another run is writing its teacher's answers to {}. Wait until it ends, or use another --output",
            journal.display()
        ),
        Err(TryLockError::Error(e)) => crate::ui::warn(&format!(
            "Cannot lock {} ({e}). Do not start another run with the same --output",
            journal.display()
        )),
    }
    let mut record = Record(file);
    let mut text = String::new();
    record
        .0
        .read_to_string(&mut text)
        .with_context(|| format!("Cannot read {}", journal.display()))?;
    let mut lines = text.lines();
    match lines.next() {
        None => record.0.write_all(format!("{header}\n").as_bytes())?,
        Some(found) if !same_teacher(found, header) => bail!(
            "{} holds answers already paid for under another teacher, sample count, prompt, schema, or audit sample. Move it away to ask again",
            journal.display()
        ),
        // A run that died mid-line left no newline: the next answer starts a line of its own.
        Some(_) if !text.ends_with('\n') => record.0.write_all(b"\n")?,
        Some(_) => {}
    }
    // A line torn by a crash holds no answer.
    for earlier in lines.filter_map(|l| serde_json::from_str::<Journaled>(l).ok()) {
        let answer = read_answer(&earlier.answer);
        asked.sent += usize::from(earlier.sent_sha256.is_some());
        asked.pay(&answer);
        if let Some(id) = answer_id(&answer)
            && sha
                .get(id.as_str())
                .is_some_and(|s| earlier.sent_sha256.as_ref() == Some(s))
        {
            if !opts.retry_errors || error_reason(&answer).is_none() {
                answered.insert(id);
            }
            asked.answers.push(earlier.answer);
        }
    }
    let input: Vec<String> = items
        .iter()
        .filter(|(id, _)| !answered.contains(*id))
        .map(|(_, line)| format!("{line}\n"))
        .collect();
    if input.is_empty() {
        return Ok(asked);
    }
    if budget.is_some_and(|b| asked.cost_usd >= b) {
        asked.stopped = true;
        return Ok(asked);
    }
    let mut cmd = teacher.command(budget.map(|b| b - asked.cost_usd))?;
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut cmd, 0);
    let mut child = teacher.spawn(&mut cmd)?;
    let watch = interrupt::watch(child.id());

    let stop = Arc::new(AtomicBool::new(false));
    let sent = Arc::new(AtomicUsize::new(0));
    let mut stdin = child.stdin.take().expect("stdin is piped");
    let writer = {
        let (stop, sent) = (stop.clone(), sent.clone());
        // Dropping stdin at the end closes the pipe, which ends the teacher's input.
        std::thread::spawn(move || {
            for line in input {
                if stop.load(Ordering::Relaxed)
                    || interrupt::seen()
                    || stdin.write_all(line.as_bytes()).is_err()
                {
                    break;
                }
                sent.fetch_add(1, Ordering::Relaxed);
            }
        })
    };

    let stdout = BufReader::new(child.stdout.take().expect("stdout is piped"));
    for line in stdout.split(b'\n') {
        let Ok(line) = line else { break };
        let line = String::from_utf8_lossy(&line).trim().to_string();
        if line.is_empty() {
            continue;
        }
        let answer = read_answer(&line);
        let entry = Journaled {
            sent_sha256: answer_id(&answer).and_then(|id| sha.get(id.as_str()).cloned()),
            answer: line,
            status: error_reason(&answer)
                .filter(|r| *r == "terminal_error")
                .map(str::to_string),
        };
        if let Err(e) = record.0.write_all(format!("{}\n", json!(entry)).as_bytes()) {
            kill(&mut child);
            let _ = child.wait();
            return Err(e)
                .with_context(|| format!("Cannot record an answer in {}", journal.display()));
        }
        asked.pay(&answer);
        // teacher.py reports the cost of an item that got no answer, and of a request that got no reply,
        // under a null id.
        if !answer.get("id").is_some_and(Value::is_null)
            || answer.contains_key("ground_truth")
            || error_reason(&answer).is_some()
        {
            asked.answers.push(entry.answer);
        }
        match budget {
            Some(_) if is_command && cost_of(&answer).is_none() => {
                asked.failure = Some(NO_COST.into());
            }
            Some(budget) if is_command && asked.cost_usd > budget => asked.stopped = true,
            _ => continue,
        }
        stop.store(true, Ordering::Relaxed);
        kill(&mut child);
        break;
    }
    let status = child.wait()?;
    drop(watch);
    let _ = writer.join();
    asked.sent += sent.load(Ordering::Relaxed);
    if interrupt::seen() {
        asked.failure = Some("Stopped by a signal: the same command goes on from here".into());
    } else if !is_command && status.code() == Some(BUDGET_SPENT) {
        asked.stopped = true;
    } else if !asked.stopped && asked.failure.is_none() && !status.success() {
        asked.failure = Some(format!("The teacher exited with {status}"));
    }
    Ok(asked)
}

/// Ctrl-C, SIGTERM, and a hangup while a teacher works. It leads its own process group, so it only
/// gets the signals passed on here. They ask it to stop, and lemmata lives to record what it still
/// answers: teacher.py finishes the items in flight, since they are paid for. A second Ctrl-C kills
/// it.
#[cfg(unix)]
mod interrupt {
    use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};

    static GROUP: AtomicI32 = AtomicI32::new(0);
    static SIGNALS: AtomicUsize = AtomicUsize::new(0);

    extern "C" fn on_signal(signal: libc::c_int) {
        let first = SIGNALS.fetch_add(1, Ordering::Relaxed) == 0;
        let group = GROUP.load(Ordering::Relaxed);
        let say = b"\nStopping: the teacher finishes the items it has begun. Press Ctrl-C again to kill it.\n";
        // SAFETY: open, dup2, write, and kill are async-signal-safe.
        unsafe {
            if signal == libc::SIGHUP {
                // The terminal is gone, and a message to it would be a panic.
                let null = libc::open(c"/dev/null".as_ptr(), libc::O_WRONLY);
                if null >= 0 {
                    libc::dup2(null, 1);
                    libc::dup2(null, 2);
                }
            }
            if first {
                libc::write(2, say.as_ptr().cast(), say.len());
            }
            if group > 0 {
                let pass_on = match signal {
                    libc::SIGINT if first => libc::SIGINT,
                    libc::SIGINT => libc::SIGKILL,
                    // A closed terminal can send several of these, so they never kill.
                    _ => libc::SIGTERM,
                };
                libc::kill(-group, pass_on);
            }
        }
    }

    /// The dispositions to put back.
    pub struct Watch([(libc::c_int, libc::sighandler_t); 3]);

    pub fn watch(teacher: u32) -> Watch {
        SIGNALS.store(0, Ordering::Relaxed);
        GROUP.store(teacher as i32, Ordering::Relaxed);
        let handler = on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
        Watch([libc::SIGINT, libc::SIGTERM, libc::SIGHUP].map(|signal| {
            // SAFETY: the handler only calls async-signal-safe functions.
            unsafe {
                let old = libc::signal(signal, handler);
                // What nohup or a script had lemmata ignore stays ignored.
                if old == libc::SIG_IGN {
                    libc::signal(signal, old);
                }
                (signal, old)
            }
        }))
    }

    impl Drop for Watch {
        fn drop(&mut self) {
            GROUP.store(0, Ordering::Relaxed);
            for (signal, old) in self.0 {
                // SAFETY: puts back what `watch` found.
                unsafe {
                    libc::signal(signal, old);
                }
            }
        }
    }

    pub fn seen() -> bool {
        SIGNALS.load(Ordering::Relaxed) > 0
    }
}

#[cfg(not(unix))]
mod interrupt {
    pub fn watch(_teacher: u32) {}

    pub fn seen() -> bool {
        false
    }
}

fn kill(child: &mut Child) {
    // The teacher leads its own process group, so `sh -c` and whatever it started go together.
    #[cfg(unix)]
    // SAFETY: kill(2) has no memory-safety preconditions.
    unsafe {
        libc::kill(-(child.id() as libc::pid_t), libc::SIGKILL);
    }
    let _ = child.kill();
}

/// teacher.py, written to `<cache>/teacher/teacher-<12 hex of its SHA-256>.py` when missing or
/// changed.
fn teacher_py_path() -> Result<PathBuf> {
    let name = format!("teacher-{}.py", &sha256_hex(TEACHER_PY.as_bytes())[..12]);
    let path = crate::engine::cache_dir().join("teacher").join(name);
    write_script(&path, TEACHER_PY.as_bytes())?;
    Ok(path)
}

/// An answer that passed the gate.
#[derive(Debug, Default)]
struct Accepted {
    labels: BTreeMap<String, Value>,
    probs: BTreeMap<String, BTreeMap<String, f64>>,
    confidence: BTreeMap<String, f64>,
}

#[derive(Default)]
struct Gated {
    accepted: HashMap<String, Accepted>,
    rejected: Vec<Value>,
}

/// The audit gate. An answer is accepted when its id is a queue item answered once, and every
/// question has a valid label, valid probabilities and confidence (when given), and enough
/// confidence. An error counts until a later answer to the item (`retry_errors`) replaces it. A
/// queue item without an answer is rejected as `over_budget` when the budget ended the run, and as
/// `no_response` otherwise.
fn gate(
    asked: &Asked,
    queue_ids: &[&str],
    questions: &BTreeMap<String, Question>,
    min_confidence: f64,
) -> Gated {
    let place: HashMap<&str, usize> = (queue_ids.iter().enumerate())
        .map(|(n, id)| (*id, n))
        .collect();
    let last: HashMap<String, usize> = (asked.answers.iter().enumerate())
        .filter_map(|(n, line)| Some((answer_id(&read_answer(line))?, n)))
        .collect();
    let mut answered = HashSet::new();
    let mut gated = Gated::default();
    for (n, line) in asked.answers.iter().enumerate() {
        let parsed: Option<Answer> = serde_json::from_str(line).ok();
        let id = parsed.as_ref().and_then(answer_id);
        if let (Some(answer), Some(id)) = (&parsed, &id)
            && error_reason(answer).is_some()
            && last[id] > n
        {
            continue;
        }
        let verdict = match (&parsed, &id) {
            (None, _) => Err(vec!["malformed_json".to_string()]),
            (Some(_), None) => Err(vec!["unknown_id".to_string()]),
            (Some(_), Some(id)) if !place.contains_key(id.as_str()) => {
                Err(vec!["unknown_id".to_string()])
            }
            (Some(_), Some(id)) if !answered.insert(id.clone()) => {
                Err(vec!["duplicate_id".to_string()])
            }
            (Some(answer), Some(_)) => check_answer(answer, questions, min_confidence),
        };
        match (verdict, id) {
            (Ok(accepted), Some(id)) => {
                gated.accepted.insert(id, accepted);
            }
            (verdict, id) => gated.rejected.push(json!({
                "id": id,
                "reasons": verdict.err().unwrap_or_default(),
                "answer": parsed.map_or_else(|| Value::String(line.clone()), Value::Object),
            })),
        }
    }
    let unanswered = if asked.stopped {
        "over_budget"
    } else {
        "no_response"
    };
    for id in queue_ids.iter().filter(|id| !answered.contains(**id)) {
        gated
            .rejected
            .push(json!({"id": id, "reasons": [unanswered]}));
    }
    // The answers come in any order.
    gated.rejected.sort_by_key(|row| {
        let place = row["id"].as_str().and_then(|id| place.get(id));
        place.copied().unwrap_or(usize::MAX)
    });
    gated
}

/// The per-question checks of the gate. Reasons read `<kind>:<question>`.
fn check_answer(
    answer: &Answer,
    questions: &BTreeMap<String, Question>,
    min_confidence: f64,
) -> Result<Accepted, Vec<String>> {
    if let Some(reason) = error_reason(answer) {
        return Err(vec![reason.to_string()]);
    }
    let field = |name: &str| answer.get(name).and_then(Value::as_object);
    let (labels, probs, confidence) = (
        field("ground_truth"),
        field("teacher_probs"),
        field("teacher_confidence"),
    );
    let mut reasons = Vec::new();
    let unknown: BTreeSet<&String> = [labels, probs, confidence]
        .into_iter()
        .flatten()
        .flat_map(|m| m.keys())
        .filter(|qid| !questions.contains_key(*qid))
        .collect();
    reasons.extend(unknown.iter().map(|qid| format!("unknown_question:{qid}")));

    fn given<'a>(field: Option<&'a Map<String, Value>>, qid: &str) -> Option<&'a Value> {
        field?.get(qid).filter(|v| !v.is_null())
    }
    let mut accepted = Accepted::default();
    for (qid, q) in questions {
        let Some(raw) = given(labels, qid) else {
            reasons.push(format!("missing_question:{qid}"));
            continue;
        };
        // One label per question: a list makes the row multi-label, which probes refuse and
        // Tier 2's single-label `finetune prepare` cannot take, so it would break later rounds.
        if raw.is_array() {
            reasons.push(format!("list_label:{qid}"));
            continue;
        }
        let Some(label) = canonical_label(q, raw) else {
            reasons.push(format!("label_out_of_domain:{qid}"));
            continue;
        };
        let p = match given(probs, qid) {
            None => None,
            Some(v) => match check_probs(q, v) {
                Some(p) => Some(p),
                None => {
                    reasons.push(format!("bad_probs:{qid}"));
                    continue;
                }
            },
        };
        let top = p.as_ref().map(|p| p.values().copied().fold(0.0, f64::max));
        if let (Some(p), Some(top)) = (&p, top)
            && p.get(&label_key(&label))
                .is_none_or(|&mine| mine < top - 1e-9)
        {
            reasons.push(format!("label_not_argmax:{qid}"));
            continue;
        }
        let c = match given(confidence, qid) {
            None => None,
            Some(v) => match v.as_f64().filter(|c| (0.0..=1.0).contains(c)) {
                Some(c) => Some(c),
                None => {
                    reasons.push(format!("bad_confidence:{qid}"));
                    continue;
                }
            },
        };
        // A teacher is never more sure of a label than its own probability for it.
        let c = c.map(|c| top.map_or(c, |t| c.min(t)));
        if min_confidence > 0.0 {
            match c.or(top) {
                None => {
                    reasons.push(format!("missing_confidence:{qid}"));
                    continue;
                }
                Some(c) if c < min_confidence => {
                    reasons.push(format!("low_confidence:{qid}"));
                    continue;
                }
                Some(_) => {}
            }
        }
        accepted.labels.insert(qid.clone(), label);
        if let Some(p) = p {
            accepted.probs.insert(qid.clone(), p);
        }
        if let Some(c) = c {
            accepted.confidence.insert(qid.clone(), c);
        }
    }
    if reasons.is_empty() {
        Ok(accepted)
    } else {
        Err(reasons)
    }
}

/// A question's option keys: choice keys, score levels `"0"`..`"K-1"`, or `"false"`/`"true"`.
fn option_keys(q: &Question) -> Vec<String> {
    match q.qtype {
        QuestionType::Choice => choice_labels(q),
        QuestionType::Score => (0..q.render_options().len())
            .map(|i| i.to_string())
            .collect(),
        QuestionType::Noul => vec!["false".into(), "true".into()],
    }
}

/// `raw` as the dataset stores a label of `q` (a choice key in the schema's case, or an array of
/// them; an integer level; a boolean), or `None` when it is not one of `q`'s options.
fn canonical_label(q: &Question, raw: &Value) -> Option<Value> {
    match q.qtype {
        QuestionType::Choice => {
            let keys = choice_labels(q);
            let one = |v: &Value| {
                let s = v.as_str()?.trim();
                keys.iter()
                    .find(|k| k.eq_ignore_ascii_case(s))
                    .map(|k| Value::String(k.clone()))
            };
            match raw {
                Value::Array(labels) if !labels.is_empty() => labels
                    .iter()
                    .map(one)
                    .collect::<Option<Vec<_>>>()
                    .map(Value::Array),
                one_label => one(one_label),
            }
        }
        QuestionType::Score => {
            let level = raw.as_f64().or_else(|| raw.as_str()?.trim().parse().ok())?;
            let levels = q.render_options().len() as f64;
            (level.fract() == 0.0 && (0.0..levels).contains(&level)).then(|| json!(level as i64))
        }
        QuestionType::Noul => {
            let b = match raw {
                Value::Bool(b) => *b,
                Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
                    "true" | "yes" => true,
                    "false" | "no" => false,
                    _ => return None,
                },
                Value::Number(n) if n.as_f64() == Some(1.0) => true,
                Value::Number(n) if n.as_f64() == Some(0.0) => false,
                _ => return None,
            };
            Some(Value::Bool(b))
        }
    }
}

/// The option key a canonical label names (`"2"` for a level, `"true"` for a boolean), and for
/// several labels, the sorted keys joined by `|`.
fn label_key(label: &Value) -> String {
    match label {
        Value::String(s) => s.clone(),
        Value::Array(labels) => {
            let mut keys: Vec<String> = labels.iter().map(label_key).collect();
            keys.sort();
            keys.join("|")
        }
        other => other.to_string(),
    }
}

/// `teacher_probs` for one question, over all of its option keys (absent ones are 0): each in
/// [0, 1], summing to 1 ± 1e-3.
fn check_probs(q: &Question, raw: &Value) -> Option<BTreeMap<String, f64>> {
    let keys = option_keys(q);
    let mut probs: BTreeMap<String, f64> = keys.iter().map(|k| (k.clone(), 0.0)).collect();
    for (key, p) in raw.as_object()? {
        let key = keys.iter().find(|k| k.eq_ignore_ascii_case(key.trim()))?;
        probs.insert(key.clone(), p.as_f64().filter(|p| (0.0..=1.0).contains(p))?);
    }
    let sum: f64 = probs.values().sum();
    ((sum - 1.0).abs() <= 1e-3).then_some(probs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(answer: Value, min_confidence: f64) -> Result<Accepted, Vec<String>> {
        let questions = BTreeMap::from([
            (
                "urgency".to_string(),
                Question::new_score(
                    "How urgent?",
                    vec!["low".into(), "mid".into(), "high".into()],
                ),
            ),
            (
                "escalate".to_string(),
                Question::new_noul("Escalate to a person?"),
            ),
        ]);
        check_answer(answer.as_object().unwrap(), &questions, min_confidence)
    }

    #[test]
    fn the_gate_reads_score_levels_and_noul_answers() {
        let ok = check(
            json!({"ground_truth": {"urgency": "2", "escalate": "yes"},
                   "teacher_probs": {"urgency": {"0": 0.1, "1": 0.2, "2": 0.7}, "escalate": {"true": 0.6, "false": 0.4}}}),
            0.6,
        )
        .unwrap();
        assert_eq!(ok.labels["urgency"], json!(2));
        assert_eq!(ok.labels["escalate"], json!(true));
        assert_eq!(ok.probs["urgency"]["2"], 0.7);

        let bad = check(
            json!({"ground_truth": {"urgency": 3, "escalate": "maybe", "tone": "calm"}}),
            0.0,
        )
        .unwrap_err();
        assert_eq!(
            bad,
            [
                "unknown_question:tone",
                "label_out_of_domain:escalate",
                "label_out_of_domain:urgency"
            ]
        );

        // The label must top its own probabilities, and the top must clear the floor.
        let bad = check(
            json!({"ground_truth": {"urgency": 0, "escalate": false},
                   "teacher_probs": {"urgency": {"0": 0.2, "2": 0.8}, "escalate": {"false": 0.55, "true": 0.45}}}),
            0.6,
        )
        .unwrap_err();
        assert_eq!(bad, ["low_confidence:escalate", "label_not_argmax:urgency"]);
        assert_eq!(
            check(
                json!({"ground_truth": {"urgency": 1, "escalate": true}}),
                0.5
            )
            .unwrap_err(),
            ["missing_confidence:escalate", "missing_confidence:urgency"]
        );
    }

    #[test]
    fn an_old_journal_header_stands_for_its_own_teacher_samples_and_audit_sample() {
        let header = |samples: u32| {
            let teacher = Teacher::Provider {
                spec: "mock:first".into(),
                samples,
                concurrency: 1,
                price_in_per_mtok: None,
                price_out_per_mtok: None,
                prices_file: None,
            };
            let mut header = teacher.journal_header(&json!({}));
            header["sample_sha256"] = json!("a");
            header
        };
        let same = |found: &Value, samples: u32| same_teacher(&found.to_string(), &header(samples));
        // v0.1.5 noted no sample count: its answers count as single ones, and never as votes.
        let v015 = |teacher: &str, sample: &str| json!({"teacher": teacher, "prompt_sha256": "old", "sample_sha256": sample});
        assert!(same(&v015("teacher:mock:first", "a"), 1));
        assert!(!same(&v015("teacher:mock:first", "a"), 5));
        assert!(!same(&v015("teacher:mock:first", "b"), 1));
        assert!(!same(&v015("teacher:mock:last", "a"), 1));
        // v0.1.6 did.
        let mut v016 = v015("teacher:mock:first", "a");
        v016["samples"] = json!(5);
        assert!(same(&v016, 5) && !same(&v016, 1));
        // A header that names its prompt must match in full.
        assert!(same(&header(5), 5) && !same(&header(5), 1));
        for field in ["prompt", "prompt_sha256"] {
            let mut found = header(5);
            found[field] = json!("old");
            assert!(!same(&found, 5), "{field}");
        }
        assert!(!same_teacher("", &header(1)) && !same_teacher("[1]", &header(1)));
    }

    #[test]
    fn a_stated_confidence_never_exceeds_the_top_probability() {
        let answer = json!({"ground_truth": {"urgency": 2, "escalate": true},
            "teacher_probs": {"urgency": {"0": 0.1, "1": 0.2, "2": 0.7}, "escalate": {"true": 0.55, "false": 0.45}},
            "teacher_confidence": {"urgency": 0.6, "escalate": 0.95}});
        assert_eq!(
            check(answer.clone(), 0.6).unwrap_err(),
            ["low_confidence:escalate"]
        );
        let ok = check(answer, 0.5).unwrap();
        assert_eq!(ok.confidence["escalate"], 0.55);
        assert_eq!(ok.confidence["urgency"], 0.6);
    }

    #[test]
    fn the_audit_sample_reaches_the_strata_that_sort_last() {
        // 40 strata of 2 rows each, and 30 rows to draw.
        let val: Vec<DataItem> = (0..80)
            .map(|i| {
                let gold = BTreeMap::from([("dept".to_string(), json!(format!("o{:02}", i % 40)))]);
                DataItem::new(format!("v{i}"), json!(format!("text {i}")), "val")
                    .with_ground_truth(gold)
            })
            .collect();
        let strata = |sample: &[DataItem]| -> BTreeSet<String> {
            sample
                .iter()
                .map(|i| {
                    i.ground_truth.as_ref().unwrap()["dept"]
                        .as_str()
                        .unwrap()
                        .to_string()
                })
                .collect()
        };
        let sample = stratified_sample(&val, 30);
        // One row from each of 30 strata, and not only from the 30 that sort first.
        assert_eq!((sample.len(), strata(&sample).len()), (30, 30));
        assert!(
            strata(&sample).iter().any(|s| s.as_str() >= "o30"),
            "{:?}",
            strata(&sample)
        );
        // Seeded: the same val rows give the same sample, so the audit cache hits.
        let ids = |s: &[DataItem]| s.iter().map(|i| i.id.clone()).collect::<Vec<_>>();
        assert_eq!(ids(&stratified_sample(&val, 30)), ids(&sample));
    }

    #[test]
    fn kappa_corrects_agreement_for_chance() {
        let pairs = |v: &[(&str, &str)]| -> Vec<(String, String)> {
            v.iter()
                .map(|(a, b)| (a.to_string(), b.to_string()))
                .collect()
        };
        // Half agree, as chance predicts when both say "a" half the time: kappa 0.
        let p = pairs(&[("a", "a"), ("a", "b"), ("b", "b"), ("b", "a")]);
        assert!(cohens_kappa(&p).abs() < 1e-12);
        // 3 of 4 agree against chance 0.5: kappa (0.75 - 0.5) / (1 - 0.5).
        let p = pairs(&[("a", "a"), ("a", "a"), ("b", "b"), ("b", "a")]);
        assert!((cohens_kappa(&p) - 0.5).abs() < 1e-12);
        assert_eq!(cohens_kappa(&pairs(&[("a", "a"), ("a", "a")])), 1.0);
    }
}
