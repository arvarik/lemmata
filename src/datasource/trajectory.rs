//! Agent-trajectory serializer (`--trajectory-format`) and the external `--preprocessor` hook.
//!
//! Both rewrite items where lemmata loads them, before any model, cache, split, or leakage hash
//! sees them: the serializer first, then the preprocessor. `main` sets them once per process with
//! [`set_item_transform`], and every item-loading path calls [`prepare_items`], so a fine-tuning
//! bundle holds the same text that inference later scores.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use super::file::FileSource;
use super::traits::{DataItem, DataSource, EvidenceUnit, state_to_text};
use crate::model::Question;

/// Default `--max-tool-chars`.
pub const DEFAULT_MAX_TOOL_CHARS: usize = 2000;

/// How `--trajectory-format` renders an agent trajectory.
#[derive(clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TrajectoryFormat {
    /// One turn per line, whitespace collapsed, tool calls as `name(args)`.
    Compact,
    /// `[T01 USER] ...`, one turn per paragraph, text as written.
    Turns,
    /// Compact, with non-error tool outputs cut to a quarter of `--max-tool-chars`.
    ErrorsFocused,
}

/// The per-process item rewrite: `--trajectory-format`, `--max-tool-chars`, `--preprocessor`.
#[derive(Debug, Clone, Default)]
pub struct ItemTransform {
    pub format: Option<TrajectoryFormat>,
    /// Characters kept from each tool output, head and tail (0 keeps everything).
    pub max_tool_chars: usize,
    /// Shell command run with `sh -c`: DataItem JSONL in on stdin, out on stdout.
    pub preprocessor: Option<String>,
}

/// An [`ItemTransform`] as recorded in `dataset_manifest.json`, `bundle_manifest.json`, and the
/// decision-cache fingerprint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreprocessorRecord {
    pub command: Option<String>,
    /// [`preprocessor_sha256`] of `command`.
    pub sha256: Option<String>,
    pub trajectory_format: Option<TrajectoryFormat>,
    /// Set with `trajectory_format`: it changes the serialized text too.
    pub max_tool_chars: Option<usize>,
}

impl ItemTransform {
    /// Whether loading rewrites items at all.
    pub fn is_active(&self) -> bool {
        self.format.is_some() || self.preprocessor.is_some()
    }

    /// This rewrite for files that already hold its output: the trajectory format leaves
    /// rendered text as it is, and the preprocessor must not run twice.
    pub fn without_preprocessor(&self) -> ItemTransform {
        ItemTransform {
            preprocessor: None,
            ..self.clone()
        }
    }

    /// This rewrite for the rows of `path`. Rows that already hold a preprocessor's output
    /// ([`held_rewrite`]) are read as they are when this run has the flags they were split with,
    /// and refused otherwise: a preprocessor must not run twice.
    pub fn for_file(&self, path: &Path) -> Result<ItemTransform> {
        if self.preprocessor.is_none() {
            return Ok(self.clone());
        }
        let Some(held) = held_rewrite(path)? else {
            return Ok(self.clone());
        };
        let active = self.record();
        if active.as_ref() != Some(&held) {
            bail!(
                "{} was split with {}, so its rows already hold its output, and this run has {}. Pass the flags of the split to read them as they are, or split the raw data again with the new ones",
                path.display(),
                describe(Some(&held)),
                describe(active.as_ref())
            );
        }
        Ok(ItemTransform::default())
    }

    /// What manifests and fingerprints record: `None` when the transform is off.
    pub fn record(&self) -> Option<PreprocessorRecord> {
        self.is_active().then(|| PreprocessorRecord {
            command: self.preprocessor.clone(),
            sha256: self.preprocessor.as_deref().map(preprocessor_sha256),
            trajectory_format: self.format,
            max_tool_chars: self.format.map(|_| self.max_tool_chars),
        })
    }

    /// Rewrite `items`: the trajectory serializer, then the preprocessor.
    pub fn apply(&self, mut items: Vec<DataItem>) -> Result<Vec<DataItem>> {
        if let Some(format) = self.format {
            for item in &mut items {
                if let Some((text, units)) =
                    serialize_state(&item.state, format, self.max_tool_chars)
                {
                    item.state = Value::String(text);
                    item.evidence_units = units;
                }
            }
        }
        match &self.preprocessor {
            Some(command) if !items.is_empty() => run_preprocessor(command, items),
            _ => Ok(items),
        }
    }
}

static TRANSFORM: OnceLock<ItemTransform> = OnceLock::new();
static RAW_TRANSFORM: OnceLock<ItemTransform> = OnceLock::new();

/// Set the process-wide transform before the first item loads. Later calls have no effect.
pub fn set_item_transform(transform: ItemTransform) {
    let _ = TRANSFORM.set(transform);
}

/// For the teacher pipeline, whose files hold `--preprocessor`'s output already (its split must
/// be made with it, see [`ensure_split_rewrite`]): every read skips the preprocessor, and only
/// the raw pool, read with [`raw_input_transform`], gets it.
pub fn set_item_transform_for_written_files(transform: ItemTransform) {
    let _ = TRANSFORM.set(transform.without_preprocessor());
    let _ = RAW_TRANSFORM.set(transform);
}

/// The whole rewrite the flags ask for, for raw rows such as the teacher pool.
pub fn raw_input_transform() -> &'static ItemTransform {
    RAW_TRANSFORM.get().unwrap_or_else(item_transform)
}

/// The rewrite a split's files hold, from its `dataset_manifest.json`.
pub fn split_record(split_dir: &Path) -> Option<PreprocessorRecord> {
    manifest_record(&split_manifest(split_dir)?)
}

fn split_manifest(split_dir: &Path) -> Option<Value> {
    let text = std::fs::read_to_string(split_dir.join("dataset_manifest.json")).ok()?;
    serde_json::from_str(&text).ok()
}

fn manifest_record(manifest: &Value) -> Option<PreprocessorRecord> {
    serde_json::from_value(manifest.get("preprocessor")?.clone()).ok()
}

/// The rewrite that the rows of `path` already hold: `dataset split` wrote the file with a
/// preprocessor, and the `dataset_manifest.json` beside it (or beside the file it links to) names
/// both. An error when the file changed since then.
pub fn held_rewrite(path: &Path) -> Result<Option<PreprocessorRecord>> {
    let real = path.canonicalize();
    for file in [Some(path), real.as_deref().ok()].into_iter().flatten() {
        let Some(manifest) = file.parent().and_then(split_manifest) else {
            continue;
        };
        let Some(held) = manifest_record(&manifest).filter(|r| r.command.is_some()) else {
            continue;
        };
        let lists = |key: &str, value: &str| {
            let files = manifest["splits"].as_object();
            files.is_some_and(|f| f.values().any(|f| f[key] == value))
        };
        if lists("sha256", &crate::engine::file_sha256_hex(file)?) {
            return Ok(Some(held));
        }
        if lists(
            "file",
            &file.file_name().unwrap_or_default().to_string_lossy(),
        ) {
            bail!(
                "{} changed since `dataset split` wrote it with {}, so nothing tells which of its rows hold that output. Split the raw data again, or drop --preprocessor to read the file as it is",
                path.display(),
                describe(Some(&held))
            );
        }
    }
    Ok(None)
}

/// Refuses a split whose files hold another rewrite than the one raw rows get in this run: a raw
/// row and its copy in the split would never match, and teacher rows would read unlike gold rows.
/// A preprocessor needs a split made with it, since split files are never preprocessed again.
pub fn ensure_split_rewrite(split_dir: &Path) -> Result<()> {
    let active = raw_input_transform().record();
    match split_record(split_dir) {
        Some(split) if active.as_ref() != Some(&split) => bail!(
            "{} was split with {}, and this run has {}. Pass the same flags, so new rows are rewritten the way its rows were",
            split_dir.display(),
            describe(Some(&split)),
            describe(active.as_ref())
        ),
        None if active.as_ref().is_some_and(|a| a.command.is_some()) => bail!(
            "{} was split without --preprocessor, so its rows are raw and never match preprocessed ones. Split the raw data with it first (`lemmata --preprocessor ... dataset split`), then pass it here too",
            split_dir.display()
        ),
        _ => Ok(()),
    }
}

/// `record` as the flags that ask for it.
pub(crate) fn describe(record: Option<&PreprocessorRecord>) -> String {
    let Some(r) = record else {
        return "neither --trajectory-format nor --preprocessor".to_string();
    };
    let mut flags = Vec::new();
    if let Some(format) = r.trajectory_format {
        let name = clap::ValueEnum::to_possible_value(&format)
            .map(|v| v.get_name().to_string())
            .unwrap_or_default();
        flags.push(format!(
            "--trajectory-format {name} --max-tool-chars {}",
            r.max_tool_chars.unwrap_or(DEFAULT_MAX_TOOL_CHARS)
        ));
    }
    if let Some(command) = &r.command {
        let sha = r.sha256.as_deref().unwrap_or_default();
        flags.push(format!(
            "--preprocessor `{command}` (SHA-256 {})",
            &sha[..sha.len().min(12)]
        ));
    }
    flags.join(" ")
}

/// The process-wide transform: off until [`set_item_transform`].
pub fn item_transform() -> &'static ItemTransform {
    TRANSFORM.get_or_init(ItemTransform::default)
}

/// Apply the process-wide transform to items that no file holds (stdin, inline text) or that come
/// from a whole directory. [`prepare_file_items`] is for the rows of one file.
pub fn prepare_items(items: Vec<DataItem>) -> Result<Vec<DataItem>> {
    item_transform().apply(items)
}

/// Apply the process-wide transform to the rows of `path`, unless its split already did
/// ([`ItemTransform::for_file`]). Every path that loads a file for a model, a cache, a split, or a
/// fine-tuning bundle goes through here.
pub fn prepare_file_items(path: &Path, items: Vec<DataItem>) -> Result<Vec<DataItem>> {
    item_transform().for_file(path)?.apply(items)
}

/// A source whose items go through [`prepare_items`].
pub struct Prepared(pub Box<dyn DataSource>);

impl DataSource for Prepared {
    fn name(&self) -> &str {
        self.0.name()
    }

    fn read_items(&self) -> Result<Vec<DataItem>> {
        prepare_items(self.0.read_items()?)
    }

    fn read_items_for(&self, questions: &BTreeMap<String, Question>) -> Result<Vec<DataItem>> {
        prepare_items(self.0.read_items_for(questions)?)
    }
}

/// A [`FileSource`] whose items go through [`prepare_file_items`].
pub struct PreparedFile(pub PathBuf);

impl DataSource for PreparedFile {
    fn name(&self) -> &str {
        "FileSource"
    }

    fn read_items(&self) -> Result<Vec<DataItem>> {
        prepare_file_items(&self.0, FileSource::new(&self.0).read_items()?)
    }

    fn read_items_for(&self, questions: &BTreeMap<String, Question>) -> Result<Vec<DataItem>> {
        prepare_file_items(&self.0, FileSource::new(&self.0).read_items_for(questions)?)
    }
}

/// The script that `command` hands to an interpreter, as in `python3 prep.py`:
/// [`preprocessor_sha256`] does not cover its bytes.
pub fn unhashed_script(command: &str) -> Option<&str> {
    const INTERPRETERS: [&str; 12] = [
        "sh", "bash", "zsh", "env", "python", "uv", "node", "deno", "bun", "ruby", "perl",
        "Rscript",
    ];
    let mut words = command.split_whitespace();
    let program = Path::new(words.next()?).file_name()?.to_str()?;
    // `python3.12` is `python`.
    let program = program.trim_end_matches(|c: char| c.is_ascii_digit() || c == '.');
    INTERPRETERS
        .contains(&program)
        .then(|| words.find(|w| Path::new(w).is_file()))?
}

/// SHA-256 over `command`, then `\0` and the file's bytes when its first word names a file: editing
/// `./prep.py` changes the hash, while `python3 prep.py` hashes the command only
/// ([`unhashed_script`]).
pub fn preprocessor_sha256(command: &str) -> String {
    let mut h = Sha256::new();
    h.update(command.as_bytes());
    if let Some(bytes) = command
        .split_whitespace()
        .next()
        .filter(|w| Path::new(w).is_file())
        .and_then(|w| std::fs::read(w).ok())
    {
        h.update([0u8]);
        h.update(&bytes);
    }
    crate::engine::attest::to_hex(&h.finalize())
}

// ============================================================================
// Trajectory serializer
// ============================================================================

/// Keys that hold a trajectory, in priority order.
const TRAJECTORY_KEYS: [&str; 4] = ["messages", "turns", "steps", "trajectory"];
/// Fields that only agent turns have: one turn must have one.
const AGENT_FIELDS: [&str; 9] = [
    "role",
    "tool_calls",
    "function_call",
    "tool_call_id",
    "tool_output",
    "observation",
    "action",
    "error",
    "is_error",
];
/// Other fields a turn may consist of.
const CONTENT_FIELDS: [&str; 5] = ["content", "text", "thought", "output", "result"];
/// Tool-output fields of a turn object.
const OUTPUT_FIELDS: [&str; 4] = ["tool_output", "output", "observation", "result"];
/// Text streams of a structured tool output.
const STREAMS: [&str; 4] = ["stdout", "stderr", "output", "content"];

/// One turn: who acted, what it holds, and whether it carries an error.
pub(crate) struct Turn {
    /// Lowercase: `user`, `assistant`, `system`, `tool`, `step` (no role), or the role as written.
    pub(crate) role: String,
    /// Tool names of a `tool` turn.
    tools: Vec<String>,
    pub(crate) parts: Vec<Part>,
    pub(crate) error: bool,
    /// The ids of its tool calls.
    pub(crate) calls: Vec<String>,
    /// The ids of the calls that its tool results answer.
    pub(crate) results: Vec<String>,
    /// The model stopped because it had no tokens left.
    pub(crate) at_token_limit: bool,
}

pub(crate) enum Part {
    Text(String),
    /// Tool name and arguments.
    Call(String, String),
    /// Tool output: capped by `--max-tool-chars`.
    Output(String),
}

impl Turn {
    /// `user`, `assistant`, `tool:bash`, ...
    fn label(&self) -> String {
        if self.role == "tool" && !self.tools.is_empty() {
            format!("tool:{}", self.tools.join(","))
        } else {
            self.role.clone()
        }
    }
}

/// Render `state` as indexed turns, with one evidence unit per turn, or `None` when it is not a
/// trajectory: an object, or a JSON string holding one, whose first `messages` / `turns` /
/// `steps` / `trajectory` array is all turn objects (role, content, tool calls, tool output,
/// errors). The object's other fields come first, as `key: value` paragraphs.
///
/// The text depends only on the content, not on key order: `dataset import` sorted object keys
/// before v0.1.6, and a file from then must still give the text a model was trained on.
pub fn serialize_state(
    state: &Value,
    format: TrajectoryFormat,
    max_tool_chars: usize,
) -> Option<(String, Vec<EvidenceUnit>)> {
    let (obj, key) = trajectory_of(state)?;
    let turns = obj[key].as_array()?;
    let compact = format != TrajectoryFormat::Turns;
    let sep = if compact { "\n" } else { "\n\n" };
    let mut out = String::new();
    let mut others: Vec<_> = obj.iter().filter(|(k, _)| *k != key).collect();
    others.sort_unstable_by_key(|(k, _)| *k);
    for (k, v) in others {
        let text = match v {
            Value::String(s) => tidy(s, compact),
            other => cap(&value_text(other), max_tool_chars).into_owned(),
        };
        let _ = write!(out, "{k}: {text}{sep}");
    }
    let mut units = Vec::with_capacity(turns.len());
    let mut names = HashMap::new();
    for (i, t) in turns.iter().enumerate() {
        let turn = read_turn(t.as_object()?, &mut names);
        if i > 0 {
            out.push_str(sep);
        }
        let start = out.len();
        let id = format!("T{:02}", i + 1);
        render_turn(&mut out, &id, &turn, format, max_tool_chars);
        units.push(EvidenceUnit {
            id,
            label: Some(turn.label()),
            error: turn.error,
            char_span: [start, out.len()],
        });
    }
    Some((out, units))
}

/// The object that holds the trajectory of `state`, and the key of its turns.
fn trajectory_of(state: &Value) -> Option<(Cow<'_, Map<String, Value>>, &'static str)> {
    let obj = match state {
        Value::Object(obj) => Cow::Borrowed(obj),
        Value::String(s) if s.trim_start().starts_with('{') => {
            Cow::Owned(serde_json::from_str(s).ok()?)
        }
        _ => return None,
    };
    let (key, turns) = TRAJECTORY_KEYS
        .iter()
        .find_map(|k| Some((*k, obj.get(*k)?.as_array()?)))?;
    are_turns(turns).then_some((obj, key))
}

/// Whether `--trajectory-format` changes the text of `state`.
pub(crate) fn is_trajectory(state: &Value) -> bool {
    trajectory_of(state).is_some()
}

/// Whether each element is a turn, and one of them is that of an agent.
fn are_turns(list: &[Value]) -> bool {
    let has = |t: &Value, fields: &[&str]| {
        t.as_object()
            .is_some_and(|o| fields.iter().any(|f| o.contains_key(*f)))
    };
    list.iter()
        .all(|t| has(t, &AGENT_FIELDS) || has(t, &CONTENT_FIELDS))
        && list.iter().any(|t| has(t, &AGENT_FIELDS))
}

/// The turns of `state`, or `None` when it is not a trajectory. It is one where
/// [`serialize_state`] reads one, and a list of turns is one too.
pub(crate) fn read_trajectory(state: &Value) -> Option<Vec<Turn>> {
    let holder;
    let turns = match state {
        Value::Array(turns) if are_turns(turns) => turns,
        _ => {
            holder = trajectory_of(state)?;
            holder.0[holder.1].as_array()?
        }
    };
    let mut names = HashMap::new();
    let turns = turns.iter();
    turns
        .map(|t| Some(read_turn(t.as_object()?, &mut names)))
        .collect()
}

/// Read one turn object. `names` maps tool-call ids to tool names, so a later tool result that
/// only carries the id is still labelled `tool:<name>`.
fn read_turn(o: &Map<String, Value>, names: &mut HashMap<String, String>) -> Turn {
    let role = o
        .get("role")
        .and_then(Value::as_str)
        .map(str::to_ascii_lowercase);
    let mut role = match role.as_deref() {
        None => "step".to_string(),
        Some("human") => "user".to_string(),
        Some("ai" | "model" | "agent" | "bot" | "gpt") => "assistant".to_string(),
        Some("function" | "ipython" | "observation" | "environment") => "tool".to_string(),
        Some(r) => r.to_string(),
    };
    let blocks = o.get("content").and_then(Value::as_array);
    // Anthropic sends tool results as a user message of `tool_result` blocks.
    if role == "user"
        && blocks.is_some_and(|b| {
            !b.is_empty()
                && b.iter()
                    .all(|x| x.get("type").and_then(Value::as_str) == Some("tool_result"))
        })
    {
        role = "tool".to_string();
    }
    let is_tool = role == "tool";
    let mut turn = Turn {
        role,
        tools: Vec::new(),
        parts: Vec::new(),
        error: flags_error(o),
        calls: Vec::new(),
        results: Vec::new(),
        at_token_limit: hit_token_limit(o),
    };
    let answers = o.get("tool_call_id").and_then(Value::as_str);
    turn.results.extend(answers.map(str::to_string));
    if is_tool {
        let name = ["name", "tool", "tool_name"]
            .iter()
            .find_map(|k| o.get(*k)?.as_str())
            .or_else(|| {
                names
                    .get(o.get("tool_call_id")?.as_str()?)
                    .map(String::as_str)
            });
        turn.tools.extend(name.map(str::to_string));
    }

    match o.get("content").or_else(|| o.get("text")) {
        Some(Value::String(s)) if is_tool => turn.parts.push(Part::Output(s.clone())),
        Some(Value::String(s)) => turn.parts.push(Part::Text(s.clone())),
        Some(Value::Array(blocks)) => {
            for b in blocks {
                read_block(b, is_tool, names, &mut turn);
            }
        }
        None | Some(Value::Null) => {}
        Some(other) => turn.parts.push(Part::Text(value_text(other))),
    }
    for key in ["thought", "action"] {
        if let Some(v) = o.get(key).filter(|v| !v.is_null()) {
            turn.parts
                .push(Part::Text(format!("{key}: {}", value_text(v))));
        }
    }
    let calls = o
        .get("tool_calls")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .chain(o.get("function_call"));
    for c in calls {
        let f = c.get("function").unwrap_or(c);
        let name = f.get("name").and_then(Value::as_str).unwrap_or("tool");
        let args = ["arguments", "input", "args"]
            .iter()
            .find_map(|k| f.get(*k))
            .map(value_text)
            .unwrap_or_default();
        if let Some(id) = c.get("id").and_then(Value::as_str) {
            names.insert(id.to_string(), name.to_string());
            turn.calls.push(id.to_string());
        }
        turn.parts.push(Part::Call(name.to_string(), args));
    }
    for key in OUTPUT_FIELDS {
        if let Some(v) = o.get(key).filter(|v| !v.is_null()) {
            turn.error |= v.as_object().is_some_and(flags_error);
            turn.parts.push(Part::Output(output_text(v)));
        }
    }
    if let Some(e) = o.get("error").filter(|e| truthy(e) && !e.is_boolean()) {
        turn.parts
            .push(Part::Output(format!("error: {}", value_text(e))));
    }
    turn
}

/// One content block: OpenAI / Anthropic text, Anthropic `tool_use` and `tool_result`.
fn read_block(b: &Value, is_tool: bool, names: &mut HashMap<String, String>, turn: &mut Turn) {
    match b.get("type").and_then(Value::as_str) {
        Some("tool_use") => {
            let name = b.get("name").and_then(Value::as_str).unwrap_or("tool");
            if let Some(id) = b.get("id").and_then(Value::as_str) {
                names.insert(id.to_string(), name.to_string());
                turn.calls.push(id.to_string());
            }
            let args = b.get("input").map(value_text).unwrap_or_default();
            turn.parts.push(Part::Call(name.to_string(), args));
        }
        Some("tool_result") => {
            let id = b.get("tool_use_id").and_then(Value::as_str);
            turn.results.extend(id.map(str::to_string));
            let name = id.and_then(|id| names.get(id));
            if let Some(n) = name.filter(|n| !turn.tools.contains(n)) {
                turn.tools.push(n.clone());
            }
            turn.error |= b.as_object().is_some_and(flags_error);
            let text = b.get("content").map(output_text).unwrap_or_default();
            turn.parts.push(Part::Output(text));
        }
        _ => {
            let text = b
                .as_str()
                .or_else(|| b.get("text").or_else(|| b.get("thinking"))?.as_str());
            if let Some(s) = text {
                turn.parts.push(if is_tool {
                    Part::Output(s.to_string())
                } else {
                    Part::Text(s.to_string())
                });
            }
        }
    }
}

/// An `error` or `is_error` flag, a non-zero exit code, or a failed status.
fn flags_error(o: &Map<String, Value>) -> bool {
    o.get("is_error") == Some(&Value::Bool(true))
        || o.get("success") == Some(&Value::Bool(false))
        || o.get("error").is_some_and(truthy)
        || ["exit_code", "exitCode", "returncode", "return_code"]
            .iter()
            .any(|k| o.get(*k).and_then(Value::as_i64).is_some_and(|c| c != 0))
        || o.get("status").and_then(Value::as_str).is_some_and(|s| {
            ["error", "failed", "failure"].contains(&s.to_ascii_lowercase().as_str())
        })
}

/// The stop reason of the APIs when the output or the context is full.
fn hit_token_limit(o: &Map<String, Value>) -> bool {
    const LIMITS: [&str; 5] = [
        "length",
        "max_tokens",
        "max_output_tokens",
        "model_length",
        "model_context_window_exceeded",
    ];
    ["finish_reason", "stop_reason", "finishReason", "stopReason"]
        .iter()
        .filter_map(|k| o.get(*k)?.as_str())
        .any(|reason| LIMITS.contains(&reason.to_ascii_lowercase().as_str()))
}

fn truthy(v: &Value) -> bool {
    !matches!(v, Value::Null | Value::Bool(false)) && v.as_str() != Some("")
}

/// A string as written; anything else as compact JSON with sorted keys.
fn value_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => crate::finetune::canonical_json_string(other).unwrap_or_default(),
    }
}

/// Tool output as text: a string, the text of a block list, the streams of an object, or JSON.
fn output_text(v: &Value) -> String {
    let joined = |parts: Vec<&str>| (!parts.is_empty()).then(|| parts.join("\n"));
    let text = match v {
        Value::Array(blocks) => joined(
            blocks
                .iter()
                .filter_map(|b| b.as_str().or_else(|| b.get("text")?.as_str()))
                .collect(),
        ),
        Value::Object(o) => joined(
            STREAMS
                .iter()
                .filter_map(|k| o.get(*k)?.as_str())
                .filter(|s| !s.is_empty())
                .collect(),
        ),
        _ => None,
    };
    text.unwrap_or_else(|| value_text(v))
}

fn render_turn(
    out: &mut String,
    id: &str,
    turn: &Turn,
    format: TrajectoryFormat,
    max_tool_chars: usize,
) {
    let compact = format != TrajectoryFormat::Turns;
    let label = turn.label();
    let head = match label.split_once(':') {
        Some((role, name)) => format!("{}:{name}", role.to_uppercase()),
        None => label.to_uppercase(),
    };
    let _ = write!(out, "[{id} {head}{}]", if turn.error { " ERR" } else { "" });
    let budget = match format {
        TrajectoryFormat::ErrorsFocused if !turn.error && max_tool_chars > 0 => {
            (max_tool_chars / 4).max(1)
        }
        _ => max_tool_chars,
    };
    let mut first = true;
    for part in &turn.parts {
        let text = match part {
            Part::Text(s) => tidy(s, compact),
            Part::Call(name, args) if compact => format!("{name}({})", tidy(args, true)),
            Part::Call(name, args) => format!("call {name}: {}", args.trim()),
            Part::Output(s) => cap(&tidy(s, compact), budget).into_owned(),
        };
        if text.is_empty() {
            continue;
        }
        out.push(if compact || first { ' ' } else { '\n' });
        out.push_str(&text);
        first = false;
    }
}

/// Trimmed text, or with whitespace runs collapsed to single spaces for the compact formats.
fn tidy(s: &str, compact: bool) -> String {
    if compact {
        s.split_whitespace().collect::<Vec<_>>().join(" ")
    } else {
        s.trim().to_string()
    }
}

/// `s` cut to `max` chars, its head and tail around a `…[k chars cut]…` marker (0 keeps all).
fn cap(s: &str, max: usize) -> Cow<'_, str> {
    let n = s.chars().count();
    if max == 0 || n <= max {
        return Cow::Borrowed(s);
    }
    let byte = |c: usize| s.char_indices().nth(c).map_or(s.len(), |(b, _)| b);
    let head = max / 2;
    Cow::Owned(format!(
        "{}…[{} chars cut]…{}",
        &s[..byte(head)],
        n - max,
        &s[byte(n - (max - head))..]
    ))
}

// ============================================================================
// External preprocessor
// ============================================================================

/// A preprocessor output line: the fields it may change, and the ones it must keep.
#[derive(Deserialize)]
struct Returned {
    id: String,
    state: Value,
    #[serde(default)]
    ground_truth: Option<BTreeMap<String, Value>>,
    #[serde(default)]
    metadata: BTreeMap<String, Value>,
    #[serde(default)]
    evidence_units: Vec<EvidenceUnit>,
}

/// Run `sh -c command` with `items` as DataItem JSONL on stdin, and read the same items, in the
/// same order, back from its stdout. Only `state` and `evidence_units` may change; units it passes
/// through unchanged are dropped once they no longer cover the same text.
fn run_preprocessor(command: &str, items: Vec<DataItem>) -> Result<Vec<DataItem>> {
    let mut input = Vec::new();
    for item in &items {
        serde_json::to_writer(&mut input, item)?;
        input.push(b'\n');
    }
    let mut child = Command::new("sh")
        .arg("-c")
        .arg(command)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("Cannot run --preprocessor `{command}`"))?;
    let mut stdin = child.stdin.take().expect("stdin is piped");
    // Write from another thread: a child that writes output while it reads would otherwise
    // block on a full stdout pipe while lemmata blocks on a full stdin pipe.
    let writer = std::thread::spawn(move || stdin.write_all(&input));
    let out = child
        .wait_with_output()
        .with_context(|| format!("--preprocessor `{command}` did not finish"))?;
    // A child that stops reading early fails below, on its exit status or its output.
    let _ = writer.join();

    let stderr = String::from_utf8_lossy(&out.stderr);
    let stderr = stderr.trim_end();
    let tail_start = (stderr.len().saturating_sub(2000)..=stderr.len())
        .find(|&i| stderr.is_char_boundary(i))
        .unwrap_or(0);
    let fail = |msg: String| {
        let mut e = format!("--preprocessor `{command}` {msg}");
        if !stderr.is_empty() {
            let _ = write!(e, "\nIts stderr ends with:\n{}", &stderr[tail_start..]);
        }
        anyhow!(e)
    };
    if !out.status.success() {
        return Err(fail(format!("failed ({})", out.status)));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.len() != items.len() {
        return Err(fail(format!(
            "returned {} items for {} inputs (it must write one DataItem line per input line)",
            lines.len(),
            items.len()
        )));
    }
    items
        .into_iter()
        .zip(lines)
        .enumerate()
        .map(|(i, (mut item, line))| {
            let back: Returned = serde_json::from_str(line)
                .map_err(|e| fail(format!("output line {} is not a DataItem: {e}", i + 1)))?;
            if back.id != item.id {
                return Err(fail(format!(
                    "changed the ids or their order: output line {} has id {:?}, expected {:?}",
                    i + 1,
                    back.id,
                    item.id
                )));
            }
            if back.ground_truth != item.ground_truth || back.metadata != item.metadata {
                return Err(fail(format!(
                    "changed the ground_truth or metadata of item {:?} (only state and evidence_units may change)",
                    item.id
                )));
            }
            let text = state_to_text(&back.state);
            let span = |u: &EvidenceUnit| u.char_span[0]..u.char_span[1];
            if back.evidence_units == item.evidence_units {
                // Passed through untouched: they hold only while they cover the same text.
                let old = state_to_text(&item.state);
                if back.evidence_units.iter().any(|u| old.get(span(u)) != text.get(span(u))) {
                    item.evidence_units.clear();
                }
                item.state = back.state;
                return Ok(item);
            }
            if let Some(u) = back
                .evidence_units
                .iter()
                .find(|u| text.get(span(u)).is_none())
            {
                return Err(fail(format!(
                    "gave item {:?} evidence unit {} with span {:?}, outside its {}-byte state text or not on character boundaries",
                    item.id,
                    u.id,
                    u.char_span,
                    text.len()
                )));
            }
            item.state = back.state;
            item.evidence_units = back.evidence_units;
            Ok(item)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn openai() -> Value {
        json!({
            "task": "Fix the failing test",
            "messages": [
                {"role": "system", "content": "You are a coding agent."},
                {"role": "user", "content": "Tests  fail\nin foo.py"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "c1", "type": "function",
                     "function": {"name": "bash", "arguments": "{\"cmd\": \"pytest  -q\"}"}}
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": "1 failed\nAssertionError", "exit_code": 1},
                {"role": "assistant", "content": "Fixed it."}
            ],
            "final_answer": "patched foo.py"
        })
    }

    fn serialize(
        state: &Value,
        format: TrajectoryFormat,
        max: usize,
    ) -> (String, Vec<EvidenceUnit>) {
        serialize_state(state, format, max).expect("a trajectory")
    }

    #[test]
    fn turns_format_keeps_text_and_numbers_every_turn() {
        let (text, units) = serialize(&openai(), TrajectoryFormat::Turns, 2000);
        assert_eq!(
            text,
            "final_answer: patched foo.py\n\n\
             task: Fix the failing test\n\n\
             [T01 SYSTEM] You are a coding agent.\n\n\
             [T02 USER] Tests  fail\nin foo.py\n\n\
             [T03 ASSISTANT] call bash: {\"cmd\": \"pytest  -q\"}\n\n\
             [T04 TOOL:bash ERR] 1 failed\nAssertionError\n\n\
             [T05 ASSISTANT] Fixed it."
        );
        let labels: Vec<_> = units.iter().map(|u| u.label.as_deref().unwrap()).collect();
        assert_eq!(
            labels,
            ["system", "user", "assistant", "tool:bash", "assistant"]
        );
        let errors: Vec<_> = units.iter().map(|u| u.error).collect();
        assert_eq!(errors, [false, false, false, true, false]);
    }

    #[test]
    fn compact_format_collapses_whitespace_and_inlines_calls() {
        let (text, _) = serialize(&openai(), TrajectoryFormat::Compact, 2000);
        assert_eq!(
            text,
            "final_answer: patched foo.py\n\
             task: Fix the failing test\n\
             [T01 SYSTEM] You are a coding agent.\n\
             [T02 USER] Tests fail in foo.py\n\
             [T03 ASSISTANT] bash({\"cmd\": \"pytest -q\"})\n\
             [T04 TOOL:bash ERR] 1 failed AssertionError\n\
             [T05 ASSISTANT] Fixed it."
        );
    }

    // `dataset import` sorted object keys before v0.1.6: such a file must still give the same text.
    #[test]
    fn text_ignores_key_order_and_json_string_wrapping() {
        let state = openai();
        let expected = serialize(&state, TrajectoryFormat::Compact, 2000);
        let mut reordered = Map::new();
        for k in ["messages", "final_answer", "task"] {
            reordered.insert(k.to_string(), state[k].clone());
        }
        let wrapped = Value::String(state.to_string());
        for variant in [Value::Object(reordered), wrapped] {
            assert_eq!(
                serialize(&variant, TrajectoryFormat::Compact, 2000),
                expected
            );
        }
        let call = |input: Value| {
            let s = json!({"messages": [{"role": "assistant", "content": [
                {"type": "tool_use", "id": "t", "name": "edit", "input": input}]}]});
            serialize(&s, TrajectoryFormat::Compact, 2000).0
        };
        let sorted = call(json!({"a": 1, "b": {"c": 2, "d": 3}}));
        assert_eq!(
            sorted,
            "[T01 ASSISTANT] edit({\"a\":1,\"b\":{\"c\":2,\"d\":3}})"
        );
        assert_eq!(call(json!({"b": {"d": 3, "c": 2}, "a": 1})), sorted);
    }

    #[test]
    fn spans_point_at_their_turns() {
        for format in [
            TrajectoryFormat::Turns,
            TrajectoryFormat::Compact,
            TrajectoryFormat::ErrorsFocused,
        ] {
            let (text, units) = serialize(&openai(), format, 2000);
            assert_eq!(units.len(), 5);
            let mut prev_end = 0;
            for u in &units {
                let [a, b] = u.char_span;
                assert!(
                    prev_end <= a && a < b,
                    "{format:?}: ordered, disjoint spans"
                );
                assert!(text[a..b].starts_with(&format!("[{} ", u.id)));
                prev_end = b;
            }
            let tool = &units[3];
            assert_eq!(tool.id, "T04");
            let span = &text[tool.char_span[0]..tool.char_span[1]];
            assert!(span.ends_with("AssertionError"), "{format:?}: {span}");
            assert!(text[units[4].char_span[0]..].starts_with("[T05 ASSISTANT] Fixed it."));
        }
    }

    #[test]
    fn anthropic_blocks_resolve_tool_names_and_is_error() {
        let state = json!({"messages": [
            {"role": "user", "content": "List files"},
            {"role": "assistant", "content": [
                {"type": "text", "text": "Listing."},
                {"type": "tool_use", "id": "tu1", "name": "bash", "input": {"command": "ls"}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "tu1", "is_error": true,
                 "content": [{"type": "text", "text": "ls: permission denied"}]}
            ]}
        ]});
        let (text, units) = serialize(&state, TrajectoryFormat::Compact, 2000);
        assert_eq!(
            text,
            "[T01 USER] List files\n\
             [T02 ASSISTANT] Listing. bash({\"command\":\"ls\"})\n\
             [T03 TOOL:bash ERR] ls: permission denied"
        );
        assert_eq!(units[2].label.as_deref(), Some("tool:bash"));
        assert!(units[2].error && !units[1].error);
    }

    #[test]
    fn simple_steps_detect_errors_from_every_flag() {
        let state = json!({"steps": [
            {"role": "assistant", "content": "run it"},
            {"role": "tool", "name": "pytest", "content": "boom", "error": "AssertionError: 500"},
            {"role": "tool", "name": "sh", "tool_output": {"stdout": "", "stderr": "no such file", "exit_code": 2}},
            {"thought": "check", "action": "ls", "observation": "a.py"},
            {"role": "tool", "content": "ok", "error": null, "exit_code": 0}
        ]});
        let (text, units) = serialize(&state, TrajectoryFormat::Compact, 2000);
        assert_eq!(
            text,
            "[T01 ASSISTANT] run it\n\
             [T02 TOOL:pytest ERR] boom error: AssertionError: 500\n\
             [T03 TOOL:sh ERR] no such file\n\
             [T04 STEP] thought: check action: ls a.py\n\
             [T05 TOOL] ok"
        );
        let errors: Vec<_> = units.iter().map(|u| u.error).collect();
        assert_eq!(errors, [false, true, true, false, false]);
        assert_eq!(units[3].label.as_deref(), Some("step"));
    }

    #[test]
    fn tool_output_budget_keeps_head_and_tail_utf8_safely() {
        let long = format!("{}{}", "é".repeat(30), "z".repeat(30));
        assert_eq!(cap(&long, 10), "ééééé…[50 chars cut]…zzzzz");
        assert_eq!(cap(&long, 0), long, "0 keeps everything");
        assert_eq!(cap("short", 10), "short");
        let state = json!({"messages": [
            {"role": "tool", "name": "cat", "content": long},
            {"role": "tool", "name": "cat", "content": long, "is_error": true},
            {"role": "user", "content": long}
        ]});
        let (text, _) = serialize(&state, TrajectoryFormat::Turns, 8);
        assert_eq!(
            text,
            format!(
                "[T01 TOOL:cat] éééé…[52 chars cut]…zzzz\n\n\
                 [T02 TOOL:cat ERR] éééé…[52 chars cut]…zzzz\n\n\
                 [T03 USER] {long}"
            ),
            "only tool output is capped"
        );
        let (focused, _) = serialize(&state, TrajectoryFormat::ErrorsFocused, 8);
        assert_eq!(
            focused,
            format!(
                "[T01 TOOL:cat] é…[58 chars cut]…z\n\
                 [T02 TOOL:cat ERR] éééé…[52 chars cut]…zzzz\n\
                 [T03 USER] {long}"
            ),
            "errors keep the whole budget, other output a quarter"
        );
    }

    #[test]
    fn non_trajectories_pass_through_unchanged() {
        let transform = ItemTransform {
            format: Some(TrajectoryFormat::Turns),
            max_tool_chars: 10,
            preprocessor: None,
        };
        let states = [
            json!("plain text"),
            json!({"text": "wrapped"}),
            json!({"subject": "refund", "body": "charged twice"}),
            json!({"messages": "not an array"}),
            json!({"messages": []}),
            json!({"steps": [{"text": "Preheat the oven"}, {"text": "Mix"}]}),
            json!({"messages": [{"role": "user", "content": "hi"}, 3]}),
            json!("{not json"),
            json!(["role", "content"]),
        ];
        let items: Vec<DataItem> = states
            .iter()
            .enumerate()
            .map(|(i, s)| DataItem::new(i.to_string(), s.clone(), "t"))
            .collect();
        let out = transform.apply(items).unwrap();
        for (item, state) in out.iter().zip(&states) {
            assert_eq!(&item.state, state);
            assert!(item.evidence_units.is_empty());
        }
    }

    #[test]
    fn records_and_serialized_items_survive_a_dataset_round_trip() {
        assert_eq!(ItemTransform::default().record(), None);
        let transform = ItemTransform {
            format: Some(TrajectoryFormat::ErrorsFocused),
            max_tool_chars: 300,
            preprocessor: None,
        };
        assert_eq!(
            serde_json::to_value(transform.record()).unwrap(),
            json!({"command": null, "sha256": null, "trajectory_format": "errors-focused", "max_tool_chars": 300})
        );
        let item = DataItem::new("a", openai(), "t");
        let out = transform.apply(vec![item]).unwrap();
        let dir = std::env::temp_dir().join(format!("lemmata_traj_rt_{}", std::process::id()));
        let path = dir.join("items.jsonl");
        crate::engine::dataset::write_dataset_jsonl(&path, &out).unwrap();
        let back = crate::engine::dataset::read_dataset_items(&path, &Default::default()).unwrap();
        let file = crate::datasource::FileSource::new(&path)
            .read_items()
            .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        for read in [&back[0], &file[0]] {
            assert_eq!(read.state, out[0].state);
            assert_eq!(read.evidence_units, out[0].evidence_units);
            assert!(read.metadata.is_empty(), "units stay out of metadata");
        }
    }

    #[test]
    fn sha256_covers_the_command_and_its_script() {
        let plain = "python3 nowhere/prep.py";
        assert_eq!(
            preprocessor_sha256(plain),
            crate::engine::attest::to_hex(&Sha256::digest(plain.as_bytes()))
        );
        let dir = std::env::temp_dir().join(format!("lemmata_traj_sha_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("prep.sh");
        std::fs::write(&script, "cat\n").unwrap();
        let cmd = format!("{} --flag", script.display());
        let mut expected = cmd.clone().into_bytes();
        expected.push(0);
        expected.extend_from_slice(b"cat\n");
        let first = preprocessor_sha256(&cmd);
        assert_eq!(
            first,
            crate::engine::attest::to_hex(&Sha256::digest(&expected))
        );
        std::fs::write(&script, "cat # edited\n").unwrap();
        assert_ne!(
            preprocessor_sha256(&cmd),
            first,
            "editing the script changes the hash"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    mod preprocessor {
        use super::*;

        fn items() -> Vec<DataItem> {
            let gt = BTreeMap::from([("q".to_string(), json!("x"))]);
            vec![
                DataItem::new("a", json!("first"), "t").with_ground_truth(gt),
                DataItem::new("b", json!("second"), "t"),
            ]
        }

        fn err(command: &str) -> String {
            run_preprocessor(command, items()).unwrap_err().to_string()
        }

        #[test]
        fn rewrites_state_and_keeps_everything_else() {
            let out = run_preprocessor(r#"sed 's/"state":"/"state":"PRE /'"#, items()).unwrap();
            assert_eq!(out[0].state, json!("PRE first"));
            assert_eq!(out[1].state, json!("PRE second"));
            assert_eq!(out[0].ground_truth, items()[0].ground_truth);
            assert_eq!(out[0].source_uri, "t");
        }

        #[test]
        fn accepts_valid_evidence_units() {
            let cmd =
                r#"sed 's/}$/,"evidence_units":[{"id":"T01","label":"user","char_span":[0,5]}]}/'"#;
            let out = run_preprocessor(cmd, items()).unwrap();
            assert_eq!(out[1].evidence_units[0].char_span, [0, 5]);
            assert_eq!(out[1].evidence_units[0].label.as_deref(), Some("user"));
        }

        #[test]
        fn drops_passed_through_units_that_no_longer_line_up() {
            let unit = |a, b| EvidenceUnit {
                id: "T01".into(),
                label: None,
                error: false,
                char_span: [a, b],
            };
            let mut with_units = items();
            with_units[0].evidence_units = vec![unit(0, 5)];
            with_units[1].evidence_units = vec![unit(0, 6)];
            // Appending text leaves the spans on their turns; prefixing shifts them.
            let out = run_preprocessor(
                r#"sed 's/"state":"\([^"]*\)"/"state":"\1 END"/'"#,
                with_units.clone(),
            )
            .unwrap();
            assert_eq!(out[0].state, json!("first END"));
            assert_eq!(out[0].evidence_units, vec![unit(0, 5)]);
            let out = run_preprocessor(r#"sed 's/"state":"/"state":"PRE /'"#, with_units).unwrap();
            assert_eq!(out[1].state, json!("PRE second"));
            assert!(out[0].evidence_units.is_empty() && out[1].evidence_units.is_empty());
        }

        #[test]
        fn reports_every_contract_break_with_its_stderr() {
            let e = err("echo boom >&2; exit 3");
            assert!(e.contains("failed") && e.contains("boom"), "{e}");
            assert!(err("head -n 1").contains("returned 1 items for 2 inputs"));
            assert!(err("cat; echo extra").contains("returned 3 items"));
            assert!(err("echo nope; echo nope").contains("output line 1 is not a DataItem"));
            assert!(err(r#"sed 's/"id":"a"/"id":"z"/'"#).contains("ids or their order"));
            assert!(err("sed -n '1h;2{p;g;p;}'").contains("ids or their order"));
            let gt = r#"sed 's/"q":"x"/"q":"y"/'"#;
            assert!(err(gt).contains("ground_truth or metadata"));
            let meta = r#"sed 's/}$/,"metadata":{"k":1}}/'"#;
            assert!(err(meta).contains("ground_truth or metadata"));
            let span = r#"sed 's/}$/,"evidence_units":[{"id":"T09","char_span":[0,99]}]}/'"#;
            assert!(err(span).contains("evidence unit T09"));
        }

        #[test]
        fn large_batches_do_not_deadlock_the_pipes() {
            let big: Vec<DataItem> = (0..3000)
                .map(|i| DataItem::new(i.to_string(), json!("x".repeat(400)), "t"))
                .collect();
            let out = run_preprocessor("cat", big).unwrap();
            assert_eq!(out.len(), 3000);
            assert_eq!(out[2999].id, "2999");
        }
    }
}
