//! Models that only their authors' own Python code can run: vllm-sr Decision 1.0 and 2.0, vllm-sr
//! d3, NVIDIA Nemotron 3.5 Decision, and vega-U. lemmata starts one Python process per model, the
//! worker, keeps it for the whole run, and sends it one item after another
//! (`workers/lemmata_worker.py` describes the protocol).
//!
//! This is the only place where lemmata runs code that came with a model, so [`Worker::start`]:
//!
//! - refuses every model that the user did not name: with [`Options::trust_remote_code`], or with
//!   its repository, its commit, and the SHA-256 of its files in
//!   `~/.config/lemmata/trusted_models.toml`;
//! - runs only what `lemmata models download` recorded in `lemmata_source.json`, one full commit and
//!   the SHA-256 of each file, from a private copy of the files it checked;
//! - gives the worker an empty home directory, and of lemmata's own environment only `PATH` and
//!   `CUDA_VISIBLE_DEVICES`;
//! - installs the pinned packages first, and runs the model with the Hugging Face Hub offline.
//!
//! None of this is a sandbox. The worker is a process of the same user, so code that means harm can
//! still open that user's files by their full path, and use the network.

use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::hub::SourceRecord;
use super::native::DeviceChoice;
use super::{DecisionAnswer, DecisionResult, HfRepo, Question, QuestionType, home, sha256_file};
use crate::engine::cache::write_script;
use crate::engine::classifier::confidence_from_probs;
use crate::engine::probe::probe_labels;
use crate::engine::sha256_hex;

/// Where `lemmata models download` records the commit and the hashes of a model directory.
const SOURCE_FILE: &str = "lemmata_source.json";

/// The version of the protocol that both sides speak.
const PROTOCOL: u32 = 1;
const PROTOCOL_PY: &str = include_str!("workers/lemmata_worker.py");

/// The longest line that a worker may send.
const MAX_REPLY: u64 = 16 << 20;

/// How much of the worker's stderr lemmata keeps, for the message when the worker dies.
const STDERR_TAIL: usize = 8 << 10;

/// Models that one script serves. `marker` is what their config.json names: the class of their own
/// code (`auto_map.AutoModel`), or their `model_type` when they bring no code.
#[derive(Debug)]
struct Family {
    marker: &'static str,
    name: &'static str,
    script: &'static str,
}

const DECISION12_PY: &str = include_str!("workers/worker_decision12.py");

const FAMILIES: [Family; 5] = [
    Family {
        marker: "modeling_decision1.Decision1Model",
        name: "decision12",
        script: DECISION12_PY,
    },
    Family {
        marker: "modeling_decision2.Decision2Model",
        name: "decision12",
        script: DECISION12_PY,
    },
    Family {
        marker: "modeling_d3.D3Model",
        name: "d3",
        script: include_str!("workers/worker_d3.py"),
    },
    Family {
        marker: "modeling_nemotron_decision.NemotronForDecision",
        name: "nemotron",
        script: include_str!("workers/worker_nemotron.py"),
    },
    Family {
        marker: "vega-universal",
        name: "vega",
        script: include_str!("workers/worker_vega.py"),
    },
];

/// vega-U reads its input with this second model, and its calibration fits no other one.
pub const VEGA_READER: &str = "hf:Qwen/Qwen3.5-0.8B";

fn config(dir: &Path) -> Value {
    std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default()
}

fn family(config: &Value) -> Option<&'static Family> {
    let marker = config
        .pointer("/auto_map/AutoModel")
        .or_else(|| config.get("model_type"))?
        .as_str()?;
    FAMILIES.iter().find(|f| f.marker == marker)
}

/// Whether the model in `dir` is one that a [`Worker`] serves. lemmata's own loaders read every
/// other model, and never run the Python files that come with it.
pub fn serves(dir: &Path) -> bool {
    serves_config(&config(dir))
}

/// [`serves`], for a config.json that is not on disk yet. A download of such a model needs every
/// file of the repository: its code reads some of them, and checks that others are there.
/// [`VEGA_READER`] is not such a model, but a download must take it too.
pub fn serves_config(config: &Value) -> bool {
    family(config).is_some()
}

/// Whether a worker loads the model that a model home keeps as `name` in `dir`: one that it serves,
/// or [`VEGA_READER`].
pub(super) fn loads(name: &str, dir: &Path) -> bool {
    let reader = HfRepo::parse(VEGA_READER).ok().flatten();
    serves(dir) || (reader.is_some_and(|hf| hf.local_subdir() == name) && dir.exists())
}

/// The files that the model in `dir` has lost, out of those that its download recorded.
pub fn missing_files(dir: &Path) -> Vec<String> {
    let Some(record) = SourceRecord::load(dir) else {
        return vec![SourceRecord::FILE.to_string()];
    };
    let names = record.files.into_keys();
    names.filter(|name| !dir.join(name).exists()).collect()
}

/// How to start a worker.
#[derive(Debug, Clone)]
pub struct Options {
    /// The user accepts that the model's own code runs on this machine (`--trust-remote-code`).
    pub trust_remote_code: bool,
    /// `Auto` is the first CUDA GPU that PyTorch sees, else the CPU.
    pub device: DeviceChoice,
    /// For the model to load, once its packages are installed.
    pub start_timeout: Duration,
    /// For one item.
    pub request_timeout: Duration,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            trust_remote_code: false,
            device: DeviceChoice::Auto,
            start_timeout: Duration::from_secs(15 * 60),
            request_timeout: Duration::from_secs(10 * 60),
        }
    }
}

/// What a worker says once its model is loaded.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ready {
    protocol: u32,
    pub family: String,
    pub repo_id: String,
    pub revision: String,
    pub device: String,
    /// The longest input in tokens, for a model that has a limit. The model does not cut a longer
    /// one: it is an [`ItemError`] with the code `max_length_exceeded`.
    pub max_input_tokens: Option<usize>,
    /// Of Python and of the packages that run the model.
    pub versions: BTreeMap<String, String>,
}

/// Why the model gave no answer for one item. The items after it are not affected.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ItemError {
    /// `max_length_exceeded`, `invalid_question`, `invalid_model_output`, or `model_error`.
    pub code: String,
    pub message: String,
}

impl std::fmt::Display for ItemError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for ItemError {}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reply {
    id: u64,
    answers: Option<BTreeMap<String, RawAnswer>>,
    input_tokens: Option<usize>,
    error: Option<ItemError>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawAnswer {
    probs: BTreeMap<String, f64>,
    abstain: Option<bool>,
    unbound: Option<bool>,
}

/// One model in one Python process, which ends when this is dropped or lemmata ends.
#[derive(Debug)]
pub struct Worker {
    ready: Ready,
    files: String,
    request_timeout: Duration,
    process: Mutex<Process>,
}

impl Worker {
    /// Load the model in `dir`. This installs the family's packages the first time.
    pub fn start(dir: &Path, options: &Options) -> Result<Self> {
        if !cfg!(unix) {
            bail!("lemmata runs models that need Python workers on Linux and macOS only");
        }
        let config = config(dir);
        let Some(family) = family(&config) else {
            bail!(
                "No worker for the model in {}. lemmata has workers for vllm-sr Decision 1.0, Decision 2.0, and d3, for NVIDIA Nemotron 3.5 Decision, and for vega-U (nandakishorm/vega-U)",
                dir.display()
            );
        };
        let dir = dir
            .canonicalize()
            .with_context(|| format!("Cannot open {}", dir.display()))?;
        let source = Source::read(&dir)?;
        let mut files = source.files_sha256();
        if !options.trust_remote_code {
            require_trust(&source, &files, &dir, family)?;
        }

        hide_environment()?;
        let started = Instant::now();
        let private = PrivateDir::new()?;
        let model = private.0.join("model");
        source.copy_checked(&dir, &model)?;
        if family.name == "vega" {
            let repo = HfRepo::parse(VEGA_READER)?.expect("an hf: spec");
            let reader = repo.local_dir();
            if !reader.is_dir() || home::is_unnamed(&reader) {
                bail!(
                    "{} reads its input with {VEGA_READER}, which is not in {}. Run `lemmata models download {VEGA_READER}`.{}",
                    source.repo_id,
                    reader.display(),
                    home::passed_over_hint(&repo.local_subdir())
                );
            }
            let weights = Source::read(&reader)?;
            // The opt-in was for the other repository.
            if weights.repo_id != repo.repo_id() || weights.has_code(&reader) {
                bail!(
                    "{} is not a copy of {VEGA_READER} without Python code. Delete it, and run `lemmata models download {VEGA_READER}`",
                    reader.display()
                );
            }
            weights.copy_checked(&reader, &model.join("backbone"))?;
            files += &weights.files_sha256();
        }

        let scripts = private.0.join("worker");
        std::fs::create_dir(&scripts)?;
        std::fs::write(scripts.join("lemmata_worker.py"), PROTOCOL_PY)?;
        let script = scripts.join(format!("worker_{}.py", family.name));
        std::fs::write(&script, family.script)?;
        let mut cmd = Command::new(install(family)?);
        cmd.arg(script)
            .arg(model)
            .args([&source.repo_id, &source.revision])
            .arg(match options.device {
                DeviceChoice::Auto => "auto".to_string(),
                DeviceChoice::Cpu => "cpu".to_string(),
                DeviceChoice::Metal => "mps".to_string(),
                DeviceChoice::Cuda => format!(
                    "cuda:{}",
                    std::env::var("LEMMATA_CUDA_ORDINAL").unwrap_or_else(|_| "0".into())
                ),
            });
        isolate(&mut cmd, &private.0)?;

        let id = source.model_id();
        let _ = crate::ui::term::eprint_status(&format!(
            "Loading {id} from {} in a Python worker",
            dir.display()
        ));
        let mut process = Process::spawn(cmd, format!("The worker for {id}"), private)?;
        let line = process.receive(options.start_timeout)?;
        let expected = (family.name, &source.repo_id, &source.revision);
        let ready = match parse_ready(&line) {
            Ok(r) if (r.family.as_str(), &r.repo_id, &r.revision) == expected => r,
            Ok(r) => {
                let why = format!(
                    "says that it serves {} {}@{}",
                    r.family, r.repo_id, r.revision
                );
                return Err(process.fail(&why, Duration::ZERO));
            }
            Err(e) => {
                let why = format!("did not say that it is ready ({e:#})");
                return Err(process.fail(&why, Duration::ZERO));
            }
        };
        let _ = crate::ui::term::eprint_status(&format!(
            "Loaded {id} on {} in {:.0} ms",
            ready.device,
            started.elapsed().as_secs_f64() * 1000.0
        ));
        Ok(Self {
            ready,
            files,
            request_timeout: options.request_timeout,
            process: Mutex::new(process),
        })
    }

    pub fn ready(&self) -> &Ready {
        &self.ready
    }

    /// Which files run, for a cache of the answers: a folder can claim any commit as its own.
    pub fn files(&self) -> &str {
        &self.files
    }

    /// `<org>/<repo>@<first 12 characters of the commit>`, the name that its decisions carry.
    pub fn model_id(&self) -> String {
        model_id(&self.ready.repo_id, &self.ready.revision)
    }

    /// Ask the model `questions` about each state, in order. An inner error is the model's, for one
    /// item. The outer error is final: the worker died, hung, or broke the protocol, and is stopped.
    pub fn decide<'a>(
        &self,
        states: impl IntoIterator<Item = &'a Value>,
        questions: &BTreeMap<String, Question>,
    ) -> Result<Vec<Result<DecisionResult, ItemError>>> {
        if questions.is_empty() {
            bail!("No questions provided for classification");
        }
        let asked = questions
            .iter()
            .map(|(name, q)| Ok((name.clone(), system_one_question(name, q)?)))
            .collect::<Result<Map<_, _>>>()?;
        let asked = Value::Object(asked);
        let mut process = self.process.lock().map_err(|_| {
            anyhow!(
                "The worker for {} is unusable after a panic",
                self.model_id()
            )
        })?;

        let mut states = states.into_iter();
        let mut waiting = std::collections::VecDeque::new();
        let mut decisions = Vec::new();
        loop {
            // One item is ahead of the one that the model works on, so it never waits for lemmata.
            while waiting.len() < 2
                && let Some(state) = states.next()
            {
                waiting.push_back(process.send(state, &asked)?);
            }
            let Some(id) = waiting.pop_front() else {
                return Ok(decisions);
            };
            let started = Instant::now();
            let line = process.receive(self.request_timeout)?;
            match self.read_reply(&line, id, questions, started) {
                Ok(decision) => decisions.push(decision),
                Err(e) => {
                    let why = format!("sent a reply that lemmata cannot use ({e:#})");
                    return Err(process.fail(&why, Duration::ZERO));
                }
            }
        }
    }

    /// Check every field of a reply. The worker runs code that lemmata did not write.
    fn read_reply(
        &self,
        line: &[u8],
        id: u64,
        questions: &BTreeMap<String, Question>,
        started: Instant,
    ) -> Result<Result<DecisionResult, ItemError>> {
        let reply: Reply = serde_json::from_slice(line)?;
        if reply.id != id {
            bail!("it answers request {}, not {id}", reply.id);
        }
        let (mut raw, input_tokens) = match (reply.answers, reply.input_tokens, reply.error) {
            (Some(answers), Some(tokens), None) => (answers, tokens),
            (None, None, Some(e)) => {
                return Ok(Err(ItemError {
                    code: printable(&e.code, 64),
                    message: printable(&e.message, 1000),
                }));
            }
            _ => bail!("it needs either answers and input_tokens, or an error"),
        };
        let mut answers = BTreeMap::new();
        for (name, q) in questions {
            let answer = raw
                .remove(name)
                .with_context(|| format!("no answer to '{name}'"))?;
            let labels = probe_labels(q);
            let probs = check_probs(&labels, answer.probs).with_context(|| format!("'{name}'"))?;
            if answer.abstain.is_some() != answer.unbound.is_some() {
                bail!("'{name}' has only one of abstain and unbound");
            }
            let mut flagged = DecisionAnswer {
                abstained: answer.abstain,
                unbound: answer.unbound,
                ..decision_answer(q.qtype, &labels, &probs)
            };
            q.note_abstention(&mut flagged);
            answers.insert(name.clone(), flagged);
        }
        if let Some(name) = raw.keys().next() {
            bail!("it answers '{}', which nobody asked", printable(name, 64));
        }
        Ok(Ok(DecisionResult {
            model: self.model_id(),
            answers,
            input_tokens,
            latency_ms: (started.elapsed().as_secs_f64() * 100_000.0).round() / 100.0,
        }))
    }
}

fn model_id(repo_id: &str, revision: &str) -> String {
    format!("{repo_id}@{}", &revision[..12])
}

fn parse_ready(line: &[u8]) -> Result<Ready> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Hello {
        ready: Ready,
    }
    let Hello { ready } = serde_json::from_slice(line)?;
    if ready.protocol != PROTOCOL {
        bail!("it speaks protocol {}, not {PROTOCOL}", ready.protocol);
    }
    let shown = ready.versions.iter().flat_map(|(package, v)| [package, v]);
    for text in shown.chain([&ready.device]) {
        if printable(text, 64) != *text {
            bail!("{text:?} is not a device, a package, or a version");
        }
    }
    Ok(ready)
}

/// The probabilities in option order: one for each option, none for anything else, and a sum of 1.
fn check_probs(labels: &[String], probs: BTreeMap<String, f64>) -> Result<Vec<f64>> {
    if probs.len() != labels.len() {
        bail!("{} probabilities for {} options", probs.len(), labels.len());
    }
    let probs = labels
        .iter()
        .map(|label| {
            let p = probs
                .get(label)
                .with_context(|| format!("no probability for the option '{label}'"))?;
            // The models compute in 32 bits, so a sure answer can be a hair over 1.
            if !(-1e-6..=1.0 + 1e-6).contains(p) {
                bail!("the probability of '{label}' is {p}");
            }
            Ok(p.clamp(0.0, 1.0))
        })
        .collect::<Result<Vec<f64>>>()?;
    let sum: f64 = probs.iter().sum();
    if (sum - 1.0).abs() > 1e-3 {
        bail!("the probabilities sum to {sum}");
    }
    Ok(probs)
}

/// The model's probabilities as a lemmata answer, with the confidence and the escalation signal
/// that `LayaClassifier` gives its own.
fn decision_answer(qtype: QuestionType, labels: &[String], probs: &[f64]) -> DecisionAnswer {
    let round4 = |x: f64| (x * 10000.0).round() / 10000.0;
    let best = (0..probs.len()).fold(0, |b, i| if probs[i] > probs[b] { i } else { b });
    let negentropy = confidence_from_probs(probs);
    let others = (1.0 - probs[best]) / (probs.len() as f64 - 1.0);
    let margin = (probs[best] - others).max(0.0);
    let expected: f64 = probs.iter().enumerate().map(|(i, p)| i as f64 * p).sum();
    DecisionAnswer {
        qtype,
        choice: (qtype == QuestionType::Choice).then(|| labels[best].clone()),
        selected_labels: None,
        score: (qtype == QuestionType::Score).then(|| round4(expected)),
        noul: (qtype == QuestionType::Noul).then(|| round4(probs[1])),
        confidence: round4((0.25 * negentropy + 0.75 * margin).clamp(0.0, 1.0)),
        probabilities: labels
            .iter()
            .zip(probs)
            .map(|(label, p)| (label.clone(), round4(*p)))
            .collect(),
        act_probability: Some(round4((0.95 - 0.9 * negentropy).clamp(0.0, 1.0))),
        logits: None,
        evidence: None,
        ..Default::default()
    }
}

/// `q` in the System One form, which every family takes: a choice's options as an object, a
/// score's levels as a list.
fn system_one_question(name: &str, q: &Question) -> Result<Value> {
    let mut asked = json!({"type": q.qtype, "instructions": q.instructions});
    let options = q.render_options();
    if options.len() < 2 {
        bail!("Question '{name}' needs at least 2 options");
    }
    match q.qtype {
        QuestionType::Choice => {
            let mut criteria = Map::new();
            for (label, option) in probe_labels(q).into_iter().zip(&options) {
                // `render_options` writes "label" or "label: description".
                let about = option
                    .trim_start()
                    .strip_prefix(label.trim_start())
                    .and_then(|rest| rest.trim_start().strip_prefix(':'))
                    .map(str::trim)
                    .filter(|about| !about.is_empty());
                if label.trim().is_empty() || criteria.contains_key(&label) {
                    bail!("Question '{name}': the option '{label}' is blank or listed twice");
                }
                criteria.insert(label, json!(about));
            }
            asked["criteria"] = Value::Object(criteria);
        }
        QuestionType::Score => {
            let level = |i: usize| q.criteria.as_ref()?.get(i)?.as_str();
            asked["criteria"] = (0..options.len())
                .map(|i| match level(i).filter(|text| !text.trim().is_empty()) {
                    Some(text) => text.to_string(),
                    None => format!("level {i}"),
                })
                .collect();
        }
        QuestionType::Noul => {
            if let Some((no, yes)) = q.noul_descriptions() {
                asked["criteria"] = [("false", no), ("true", yes)]
                    .into_iter()
                    .filter(|(_, about)| !about.is_empty())
                    .map(|(key, about)| (key.to_string(), Value::String(about)))
                    .collect();
            }
        }
    }
    Ok(asked)
}

/// Text goes as text, also out of lemmata's `{"text": ..}` wrapper. The model renders an object or
/// a list itself, in the form it was trained on.
fn model_state(state: &Value) -> Value {
    let wrapped_text =
        |m: &Map<String, Value>| m.len() == 1 && m.get("text").is_some_and(Value::is_string);
    match state {
        Value::Array(_) => state.clone(),
        Value::Object(m) if !wrapped_text(m) => state.clone(),
        _ => crate::datasource::DataItem::state_to_text(state).into(),
    }
}

/// The start of `text` as plain text that keeps its lines; see [`crate::ui::clean`].
fn printable(text: &str, max_chars: usize) -> String {
    let start: String = text.chars().take(max_chars).collect();
    let lines: Vec<String> = start.split('\n').map(crate::ui::clean).collect();
    lines.join("\n")
}

/// The worker process, its pipes, and its private directory.
#[derive(Debug)]
struct Process {
    child: Child,
    name: String,
    /// Lines for the worker's stdin. Dropping it closes stdin. `None` once the worker is stopped.
    requests: Option<Sender<String>>,
    replies: Receiver<Vec<u8>>,
    stderr: Arc<Mutex<Vec<u8>>>,
    stderr_reader: JoinHandle<()>,
    last_id: u64,
    _private: PrivateDir,
}

impl Process {
    fn spawn(mut cmd: Command, name: String, private: PrivateDir) -> Result<Self> {
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        // A group of its own, so that lemmata can end everything that the model starts.
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(&mut cmd, 0);
        let mut child = cmd
            .spawn()
            .with_context(|| format!("Cannot start {}", cmd.get_program().display()))?;

        // Each pipe has its own thread, so a worker that stops reading, or that writes a lot to
        // stderr, can block neither lemmata nor itself.
        let (requests, lines) = mpsc::channel::<String>();
        let mut stdin = child.stdin.take().expect("stdin is piped");
        std::thread::spawn(move || {
            for line in lines {
                if stdin.write_all(line.as_bytes()).is_err() {
                    break;
                }
            }
        });
        // At most the two replies that can be due: a worker that floods stdout waits.
        let (sender, replies) = mpsc::sync_channel(2);
        let mut stdout = BufReader::new(child.stdout.take().expect("stdout is piped"));
        std::thread::spawn(move || {
            loop {
                let mut line = Vec::new();
                let read = (&mut stdout).take(MAX_REPLY).read_until(b'\n', &mut line);
                if !read.is_ok_and(|n| n > 0) || sender.send(line).is_err() {
                    break;
                }
            }
        });
        let stderr = Arc::new(Mutex::new(Vec::new()));
        let tail = Arc::clone(&stderr);
        let mut pipe = child.stderr.take().expect("stderr is piped");
        let stderr_reader = std::thread::spawn(move || {
            let mut buf = [0; 4096];
            loop {
                match pipe.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        let Ok(mut tail) = tail.lock() else { break };
                        tail.extend_from_slice(&buf[..n]);
                        let old = tail.len().saturating_sub(STDERR_TAIL);
                        tail.drain(..old);
                    }
                    Err(e) if e.kind() == ErrorKind::Interrupted => {}
                    Err(_) => break,
                }
            }
        });
        Ok(Self {
            child,
            name,
            requests: Some(requests),
            replies,
            stderr,
            stderr_reader,
            last_id: 0,
            _private: private,
        })
    }

    /// Send one item and return the id that its reply must carry.
    fn send(&mut self, state: &Value, questions: &Value) -> Result<u64> {
        let Some(requests) = &self.requests else {
            bail!("{} has stopped after an earlier error", self.name);
        };
        self.last_id += 1;
        let request =
            json!({"id": self.last_id, "state": model_state(state), "questions": questions});
        // This fails only when the worker is gone, and then `receive` says why.
        let _ = requests.send(format!("{request}\n"));
        Ok(self.last_id)
    }

    fn receive(&mut self, timeout: Duration) -> Result<Vec<u8>> {
        self.replies.recv_timeout(timeout).map_err(|e| match e {
            RecvTimeoutError::Timeout => {
                let why = format!("gave no reply within {timeout:?}");
                self.fail(&why, Duration::ZERO)
            }
            // Its stdout is closed. Let it end by itself, so that the exit status is its own.
            RecvTimeoutError::Disconnected => self.fail("ended", Duration::from_secs(1)),
        })
    }

    /// Stop the worker, and report `why` with the last lines that it wrote to stderr.
    fn fail(&mut self, why: &str, grace: Duration) -> anyhow::Error {
        let status = self.stop(grace);
        let until = Instant::now() + Duration::from_secs(1);
        while !self.stderr_reader.is_finished() && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(5));
        }
        let tail = self.stderr.lock().map(|t| t.clone()).unwrap_or_default();
        let tail = printable(
            &String::from_utf8_lossy(&tail).replace('\r', "\n"),
            STDERR_TAIL,
        );
        let lines: Vec<&str> = tail.lines().filter(|l| !l.trim().is_empty()).collect();
        let last = match &lines[lines.len().saturating_sub(20)..] {
            [] => "It wrote no message".to_string(),
            last => format!("The last lines it wrote:\n  {}", last.join("\n  ")),
        };
        let status = status.map_or_else(String::new, |s| format!(", {s}"));
        let why = printable(why, 1000);
        anyhow!("{} {why}{status}. {last}", self.name)
    }

    /// End the worker and everything in its process group. Closing stdin ends it, and after
    /// `grace` it is killed. Returns the exit status only if it ended before that.
    fn stop(&mut self, grace: Duration) -> Option<ExitStatus> {
        self.requests = None;
        let until = Instant::now() + grace;
        let mut status = self.child.try_wait().ok().flatten();
        while status.is_none() && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(10));
            status = self.child.try_wait().ok().flatten();
        }
        #[cfg(unix)]
        // SAFETY: kill(2) has no memory-safety preconditions.
        unsafe {
            libc::kill(-(self.child.id() as libc::pid_t), libc::SIGKILL);
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
        status
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        // Not after an earlier stop: another process may have the group's id by now.
        if self.requests.is_some() {
            self.stop(Duration::from_secs(2));
        }
    }
}

/// Where the worker scripts and the private directories live, in lemmata's cache.
fn workers_dir() -> Result<PathBuf> {
    Ok(std::path::absolute(crate::engine::cache_dir())?.join("workers"))
}

/// A new directory that only this user can open. It goes, with everything in it, when dropped.
#[derive(Debug)]
struct PrivateDir(PathBuf);

impl PrivateDir {
    fn new() -> Result<Self> {
        static COUNT: AtomicU32 = AtomicU32::new(0);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        // Not in the system's temporary directory, which can be in memory: Decision 2.0 refuses
        // symbolic links, so it makes hard links to its weights in here.
        // ponytail: for a model on another disk than the cache it copies them, at every start.
        // LEMMATA_CACHE_DIR moves the cache to that disk.
        let parent = workers_dir()?;
        std::fs::create_dir_all(&parent)
            .with_context(|| format!("Cannot create {}", parent.display()))?;
        let dir = parent.join(format!(
            "run-{}-{}-{nanos}",
            std::process::id(),
            COUNT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        builder
            .create(&dir)
            .with_context(|| format!("Cannot create {}", dir.display()))?;
        Ok(Self(dir))
    }
}

impl Drop for PrivateDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// What `lemmata_source.json` says about a model directory.
#[derive(Debug, Deserialize)]
struct Source {
    schema_version: u32,
    repo_id: String,
    revision: String,
    /// SHA-256 by path in the repository.
    files: BTreeMap<String, String>,
}

/// Whether `text` is a hash as lemmata writes it: 40 digits for a commit, 64 for a SHA-256.
fn is_hash(text: &str, digits: usize) -> bool {
    text.len() == digits
        && text
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn is_repo_id(repo_id: &str) -> bool {
    matches!(HfRepo::parse(&format!("hf:{repo_id}")), Ok(Some(_)))
}

impl Source {
    fn read(dir: &Path) -> Result<Self> {
        let path = dir.join(SOURCE_FILE);
        let again = "Download the model again with `lemmata models download hf:<org>/<repo>`";
        let text = std::fs::read_to_string(&path).with_context(|| {
            format!(
                "Cannot read {}, which says which commit the files are from. lemmata runs a model's own code only from a known commit. {again}",
                path.display()
            )
        })?;
        let source: Self = serde_json::from_str(&text)
            .with_context(|| format!("{} is not valid. {again}", path.display()))?;
        if source.schema_version != 1 || !is_repo_id(&source.repo_id) {
            bail!("{} is not valid. {again}", path.display());
        }
        if !is_hash(&source.revision, 40) {
            bail!(
                "{} names the revision '{}'. lemmata runs a model's own code only from a full 40-character commit, because a branch or a tag can change. {again}",
                path.display(),
                source.revision
            );
        }
        Ok(source)
    }

    fn model_id(&self) -> String {
        model_id(&self.repo_id, &self.revision)
    }

    /// One SHA-256 over the name and the hash of every file. As JSON, no name can pass for the end
    /// of one entry and the start of the next.
    fn files_sha256(&self) -> String {
        sha256_hex(json!(self.files).to_string().as_bytes())
    }

    /// Whether loading this model could run Python code that came with it.
    fn has_code(&self, dir: &Path) -> bool {
        self.files.keys().any(|f| f.ends_with(".py")) || config(dir).get("auto_map").is_some()
    }

    /// Copy the recorded files from `dir` to `to`, and check the hash of each one on the way: what
    /// the worker reads is what was checked, whatever happens to `dir` later. Weights are data, and
    /// large, so they are linked instead, and hashed only when they are newer than the record. The
    /// download checked the others.
    fn copy_checked(&self, dir: &Path, to: &Path) -> Result<()> {
        let mut python = Vec::new();
        find_python(dir, dir, &mut python)?;
        if let Some(added) = python.iter().find(|f| !self.files.contains_key(*f)) {
            bail!(
                "{} is not in {SOURCE_FILE}, so it is not a file of {}. Remove it, or download the model again",
                dir.join(added).display(),
                self.model_id()
            );
        }
        for (name, sha256) in &self.files {
            let inside = Path::new(name)
                .components()
                .all(|c| matches!(c, Component::Normal(_)));
            if !inside {
                bail!("{SOURCE_FILE} names '{name}', which is not in the model directory");
            }
            let (from, to) = (dir.join(name), to.join(name));
            std::fs::create_dir_all(to.parent().unwrap_or(&to))?;
            let missing = || format!("Cannot read {}. Download the model again", from.display());
            let changed = || {
                anyhow!(
                    "{} is not the file that was downloaded: its SHA-256 differs from the one in {SOURCE_FILE}. Delete it, and download the model again",
                    from.display()
                )
            };
            if name.ends_with(".safetensors") || name.ends_with(".npz") {
                if home::is_newer_than_record(dir, name) != Some(false)
                    && sha256_file(&from).with_context(missing)? != *sha256
                {
                    return Err(changed());
                }
                let from = from.canonicalize().with_context(missing)?;
                #[cfg(unix)]
                std::os::unix::fs::symlink(from, to)?;
                #[cfg(not(unix))]
                std::fs::copy(from, to)?;
                continue;
            }
            let bytes = std::fs::read(&from).with_context(missing)?;
            if sha256_hex(&bytes) != *sha256 {
                return Err(changed());
            }
            std::fs::write(to, bytes)?;
        }
        Ok(())
    }
}

/// The `.py` files anywhere under `dir`, by their path from `root`.
fn find_python(root: &Path, dir: &Path, found: &mut Vec<String>) -> Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            find_python(root, &path, found)?;
        } else if path.extension().is_some_and(|e| e == "py") {
            let name = path.strip_prefix(root).unwrap_or(&path);
            found.push(name.to_string_lossy().into_owned());
        }
    }
    Ok(())
}

/// Refuse a model whose repository, commit, and `files` are not in `trusted_models.toml`. The
/// commit alone is only what the folder says about itself.
fn require_trust(source: &Source, files: &str, dir: &Path, family: &Family) -> Result<()> {
    let allowed = format!("{} {files}", source.revision);
    let list = std::env::var_os("HOME")
        .filter(|home| !home.is_empty())
        .map(|home| PathBuf::from(home).join(".config/lemmata/trusted_models.toml"));
    let mut or_list = String::new();
    if let Some(list) = &list {
        let shown = list.display();
        let edit = match read_trusted(list)?.get(&source.repo_id) {
            Some(line) if *line == allowed => return Ok(()),
            Some(_) => format!(
                "replace the line of this model in {shown}, which does not allow these files, with this one"
            ),
            None => format!("add this line to {shown}"),
        };
        or_list = format!(", or {edit}:\n  \"{}\" = \"{allowed}\"", source.repo_id);
    }
    let (needs, place) = match family.name {
        "vega" => (
            "a third-party Python package, vegaml".to_string(),
            "at https://pypi.org/project/vegaml".to_string(),
        ),
        _ => (
            format!("the Python code in its repository ({})", family.marker),
            format!("in {}", dir.display()),
        ),
    };
    bail!(
        "{} needs {needs}, and lemmata runs downloaded code only when you allow it. That code can do everything that you can do on this machine. Read it {place}. If you trust it, pass --trust-remote-code{or_list}",
        source.model_id()
    )
}

/// The commit and the files that the user trusts, by repository. The file is a flat subset of TOML:
/// comments, blank lines, and `"<org>/<repo>" = "<commit> <SHA-256 of the files>"`. Anything else
/// makes the whole file an error, so a line that lemmata does not understand never decides what may
/// run. A line with only a commit can be read, so that the refusal shows the line to replace it.
fn read_trusted(path: &Path) -> Result<BTreeMap<String, String>> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(BTreeMap::new()),
        Err(e) => return Err(e).with_context(|| format!("Cannot read {}", path.display())),
    };
    // Who can write to the directory can replace the file.
    #[cfg(unix)]
    for path in [path, path.parent().unwrap_or(path)] {
        if std::os::unix::fs::MetadataExt::mode(&std::fs::metadata(path)?) & 0o022 != 0 {
            bail!(
                "Other users can change {}, which decides what code runs as you. Run `chmod go-w {}`",
                path.display(),
                path.display()
            );
        }
    }
    let quoted = |s: &str| Some(s.trim().strip_prefix('"')?.strip_suffix('"')?.to_string());
    let mut trusted = BTreeMap::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let is_valid = |value: &str| match value.split_once(' ') {
            Some((commit, files)) => is_hash(commit, 40) && is_hash(files, 64),
            None => is_hash(value, 40),
        };
        let entry = line
            .split_once('=')
            .and_then(|(repo, value)| Some((quoted(repo)?, quoted(value)?)))
            .filter(|(repo, value)| is_repo_id(repo) && is_valid(value));
        let unique = entry.is_some_and(|(repo, value)| trusted.insert(repo, value).is_none());
        if !unique {
            bail!(
                "{}, line {}: expected `\"<org>/<repo>\" = \"<40-character commit> <SHA-256 of the files>\"`, once per repository. Comments need their own line. Delete the line, and lemmata shows the right one when it refuses the model",
                path.display(),
                n + 1
            );
        }
    }
    Ok(trusted)
}

/// Linux shows the environment of a process to every process of the same user, in /proc. Close
/// lemmata's, before any code runs that lemmata did not write.
fn hide_environment() -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        let off: libc::c_ulong = 0;
        // SAFETY: PR_SET_DUMPABLE only sets a flag of this process.
        if unsafe { libc::prctl(libc::PR_SET_DUMPABLE, off, off, off, off) } != 0 {
            return Err(std::io::Error::last_os_error())
                .context("Cannot hide lemmata's environment from the model's code");
        }
    }
    Ok(())
}

/// Give the worker its own home, caches, and temporary directory in `private`, and nothing of
/// lemmata's environment but what is named here: no keys, tokens, or agent sockets.
fn isolate(cmd: &mut Command, private: &Path) -> Result<()> {
    cmd.env_clear().current_dir(private);
    for name in ["PATH", "CUDA_VISIBLE_DEVICES"] {
        if let Some(value) = std::env::var_os(name) {
            cmd.env(name, value);
        }
    }
    for (name, dir) in [("HOME", "home"), ("HF_HOME", "hf"), ("TMPDIR", "tmp")] {
        std::fs::create_dir(private.join(dir))?;
        cmd.env(name, private.join(dir));
    }
    cmd.env("HF_HUB_OFFLINE", "1").env("USE_HUB_KERNELS", "NO");
    // The worker deletes this directory when lemmata was killed and cannot.
    cmd.env("LEMMATA_WORKER_DIR", private);
    if cfg!(target_os = "macos") {
        cmd.env("PYTORCH_ENABLE_MPS_FALLBACK", "1");
    }
    Ok(())
}

/// What `uv` needs from lemmata's environment: its cache, and the way to the network.
const UV_ENV: [&str; 15] = [
    "PATH",
    "HOME",
    "TMPDIR",
    "UV_CACHE_DIR",
    "UV_OFFLINE",
    "XDG_CACHE_HOME",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "XDG_DATA_HOME",
];

/// Install the packages that the family's script pins, and return the Python that has them. `uv`
/// keeps them in its own cache, and installs wheels only, so no package code runs here.
fn install(family: &Family) -> Result<PathBuf> {
    let wheels = crate::gpu::wheels_for(&crate::gpu::gpus());
    let script = family
        .script
        .replace("/whl/cu126", &format!("/whl/{}", wheels.as_str()));
    // `uv` knows an environment by the path of its script, so the path names the content.
    let dir = workers_dir()?.join(&sha256_hex(script.as_bytes())[..12]);
    let path = dir.join(format!("worker_{}.py", family.name));
    write_script(&path, script.as_bytes())?;
    // `uv` starts in that folder, and CI jobs give this one relative to their project.
    let cache = std::env::var_os("UV_CACHE_DIR").filter(|cache| !cache.is_empty());
    let cache = cache.map(std::path::absolute).transpose()?;
    let uv = |args: &[&str]| {
        let mut cmd = Command::new("uv");
        cmd.env_clear().current_dir(&dir).stdin(Stdio::null());
        for name in UV_ENV {
            if let Some(value) = std::env::var_os(name) {
                cmd.env(name, value);
            }
        }
        cmd.envs(cache.as_ref().map(|cache| ("UV_CACHE_DIR", cache)));
        cmd.args(args).arg("--script").arg(&path);
        cmd
    };
    let no_uv = |e| {
        anyhow!(
            "Cannot run `uv` ({e}). Install it with `curl -LsSf https://astral.sh/uv/install.sh | sh`"
        )
    };
    let installed = uv(&["sync", "--no-build", "--offline"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map_err(no_uv)?
        .success();
    if !installed {
        let _ = crate::ui::term::eprint_status(&format!(
            "Installing the Python packages for {} models (once, about 7 GB with CUDA)",
            family.name
        ));
        // `uv` shows its progress, and its errors, on stderr.
        let status = uv(&["sync", "--no-build"])
            .stdout(Stdio::null())
            .status()
            .map_err(no_uv)?;
        if !status.success() {
            bail!(
                "`uv` could not install the packages of {} (see its message above)",
                path.display()
            );
        }
    }
    let found = uv(&["python", "find"]).output().map_err(no_uv)?;
    let python = PathBuf::from(String::from_utf8_lossy(&found.stdout).trim());
    if !found.status.success() || !python.is_file() {
        bail!(
            "`uv python find --script {}` found no Python: {}",
            path.display(),
            String::from_utf8_lossy(&found.stderr).trim()
        );
    }
    Ok(python)
}
