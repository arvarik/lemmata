//! Live progress of training jobs: the event stream a trainer writes, a reader that follows it,
//! and a dashboard that shows it as bars on a terminal, readable plain lines without one, or JSON
//! lines when `--progress jsonl` is requested.
//!
//! # The event stream
//!
//! A trainer writes `events.jsonl`: one JSON object per line, flushed line by line. `train.py`
//! writes it, a remote worker's copy of it comes back through S3, and a log bridge writes it for
//! any other trainer. `event` names the kind of line, and every other field is optional:
//!
//! | `event` | Written | Fields |
//! |---|---|---|
//! | `step` | every few steps | `step`, `total_steps`, `epoch`, `train_loss`, `lr`, `tok_per_sec`, `gpu_vram_gb`, `gpu_vram_total_gb`, `gpu_util_pct`, `elapsed_s`, `eta_s` |
//! | `eval` | after each validation | `step`, `val_loss`, `val_true_nll`, `val_acc`, `val_macro_f1`, `val_ece`, `is_best`, `bad_evals`, `patience` |
//! | `checkpoint` | after a resumable checkpoint is saved | `step` |
//! | `oom_backoff` | when a batch did not fit in GPU memory | `step`, and the new `batch_size` and `grad_accum` |
//! | `done` | when training has finished | `step`, `elapsed_s`, and the best checkpoint's `val_*` fields |
//! | `failed` | when training stops for good | `step`, `elapsed_s`, `error` |
//!
//! Each line also carries the `run_id`. `step` counts optimizer steps and goes on counting after a
//! resume, and `elapsed_s` includes the time before an interruption. Accuracy, F1, and ECE are
//! fractions of 1, `gpu_util_pct` is out of 100, memory is in GB, and times are in seconds.
//!
//! A reader has to take what comes: other kinds of events and other fields, fields that are missing
//! or `null`, the bare `NaN` and `Infinity` that Python writes, a last line that is half written,
//! and events that arrive twice or out of order. [`Event::parse`], [`EventTail`], and
//! [`Dashboard`] do.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use indicatif::{MultiProgress, ProgressBar, ProgressDrawTarget, ProgressStyle};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::term;
use super::{clean, clock, shorten};

/// Maximum line width for `--progress plain` output on stderr.
const PLAIN_COLS: usize = term::MAX_WIDTH;

/// How long a loop that follows event files should sleep between two rounds.
pub const POLL: Duration = Duration::from_millis(250);
/// A log gets one `step` line per job in this time, and one line with the money spent in ten
/// times this.
const STEP_LINE_EVERY: Duration = Duration::from_secs(5);

// ============================================================================
// The event stream
// ============================================================================

/// The kinds of events. The module documentation says when each is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventKind {
    Step,
    Eval,
    Checkpoint,
    OomBackoff,
    Done,
    Failed,
}

/// Per-question validation metrics emitted by `train.py` on `eval` and `done` events.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct QuestionMetrics {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loss: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub true_nll: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accuracy: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub macro_f1: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ece: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n: Option<u64>,
}

/// Non-overlapping wall-clock seconds spent per training activity.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ActivitySecs {
    #[serde(default)]
    pub forward_backward: f64,
    #[serde(default)]
    pub load_setup: f64,
    #[serde(default)]
    pub batching_tokens: f64,
    #[serde(default)]
    pub validation: f64,
    #[serde(default)]
    pub checkpoints: f64,
}

impl ActivitySecs {
    /// Sum of finite, non-negative activity durations in seconds.
    pub fn total(&self) -> f64 {
        [
            self.forward_backward,
            self.load_setup,
            self.batching_tokens,
            self.validation,
            self.checkpoints,
        ]
        .into_iter()
        .filter(|v| v.is_finite() && *v > 0.0)
        .sum()
    }
}

/// One line of the event stream. A field the line did not have is `None`. A number that was `NaN`
/// or infinite still is: a loss that turned into `NaN` is news.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Event {
    #[serde(rename = "event")]
    pub kind: EventKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_steps: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub epoch: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_loss: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lr: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tok_per_sec: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_vram_gb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_vram_total_gb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_util_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub elapsed_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eta_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eta_source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub val_loss: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub val_true_nll: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub val_acc: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub val_macro_f1: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub val_ece: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_best: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bad_evals: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub patience: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grad_accum: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub val_scope: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub per_question: Option<BTreeMap<String, QuestionMetrics>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_loss_per_question: Option<BTreeMap<String, f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub activity_secs: Option<ActivitySecs>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl Event {
    /// The event on one line, or `None` for a line without one: blank, half written, or of a kind
    /// that this lemmata does not know. `loss` is read as `train_loss`, the name other trainers
    /// log it by.
    pub fn parse(line: &str) -> Option<Self> {
        let map: Map<String, Value> = serde_json::from_str(line)
            .or_else(|_| serde_json::from_str(&quote_non_finite(line)))
            .ok()?;
        let num = |key: &str| match map.get(key)? {
            Value::String(s) => s.parse().ok(),
            v => v.as_f64(),
        };
        let int = |key: &str| {
            num(key)
                .filter(|n| (0.0..1e15).contains(n))
                .map(|n| n as u64)
        };
        let text = |key: &str| map.get(key)?.as_str().map(clean);
        let num_val = |v: &Value| match v {
            Value::String(s) => s.parse().ok(),
            v => v.as_f64(),
        };
        let int_val = |v: &Value| {
            num_val(v)
                .filter(|n| (0.0..1e15).contains(n))
                .map(|n| n as u64)
        };
        let per_question = map
            .get("per_question")
            .and_then(Value::as_object)
            .and_then(|obj| {
                let mut out = BTreeMap::new();
                for (qid, v) in obj {
                    let Some(qm) = v.as_object() else { continue };
                    let q = QuestionMetrics {
                        loss: qm.get("loss").and_then(num_val),
                        true_nll: qm.get("true_nll").and_then(num_val),
                        accuracy: qm.get("accuracy").and_then(num_val),
                        macro_f1: qm.get("macro_f1").and_then(num_val),
                        ece: qm.get("ece").and_then(num_val),
                        n: qm.get("n").and_then(int_val),
                    };
                    out.insert(clean(qid), q);
                }
                (!out.is_empty()).then_some(out)
            });
        let train_loss_per_question = map
            .get("train_loss_per_question")
            .and_then(Value::as_object)
            .and_then(|obj| {
                let mut out = BTreeMap::new();
                for (qid, v) in obj {
                    if let Some(loss) = num_val(v) {
                        out.insert(clean(qid), loss);
                    }
                }
                (!out.is_empty()).then_some(out)
            });
        let activity_secs = map
            .get("activity_secs")
            .and_then(Value::as_object)
            .map(|obj| {
                let get = |k: &str| {
                    obj.get(k)
                        .and_then(num_val)
                        .filter(|v| v.is_finite() && *v >= 0.0)
                        .unwrap_or(0.0)
                };
                ActivitySecs {
                    forward_backward: get("forward_backward"),
                    load_setup: get("load_setup"),
                    batching_tokens: get("batching_tokens"),
                    validation: get("validation"),
                    checkpoints: get("checkpoints"),
                }
            });
        Some(Self {
            kind: serde_json::from_value(map.get("event")?.clone()).ok()?,
            run_id: text("run_id"),
            step: int("step"),
            total_steps: int("total_steps"),
            epoch: num("epoch"),
            train_loss: num("train_loss").or_else(|| num("loss")),
            lr: num("lr"),
            tok_per_sec: num("tok_per_sec"),
            gpu_vram_gb: num("gpu_vram_gb"),
            gpu_vram_total_gb: num("gpu_vram_total_gb"),
            gpu_util_pct: num("gpu_util_pct"),
            elapsed_s: num("elapsed_s"),
            eta_s: num("eta_s"),
            eta_source: text("eta_source"),
            val_loss: num("val_loss"),
            val_true_nll: num("val_true_nll"),
            val_acc: num("val_acc"),
            val_macro_f1: num("val_macro_f1"),
            val_ece: num("val_ece"),
            is_best: map.get("is_best").and_then(Value::as_bool),
            bad_evals: int("bad_evals"),
            patience: int("patience"),
            batch_size: int("batch_size"),
            grad_accum: int("grad_accum"),
            val_scope: text("val_scope"),
            per_question,
            train_loss_per_question,
            activity_secs,
            error: text("error"),
        })
    }
}

/// Python writes `NaN`, `Infinity`, and `-Infinity` as bare words, which are not JSON. In quotes
/// they are, and [`Event::parse`] reads them back as numbers. The same words inside a string stay.
fn quote_non_finite(line: &str) -> String {
    let mut out = String::with_capacity(line.len() + 8);
    let (mut rest, mut in_string) = (line, false);
    while let Some(c) = rest.chars().next() {
        let word = ["NaN", "Infinity", "-Infinity"]
            .into_iter()
            .find(|w| !in_string && rest.starts_with(w));
        let len = match (word, c) {
            (Some(w), _) => w.len(),
            // A backslash and the character it escapes, which may be a quote.
            (None, '\\') => 1 + rest[1..].chars().next().map_or(0, char::len_utf8),
            (None, _) => c.len_utf8(),
        };
        let quote = if word.is_some() { "\"" } else { "" };
        out.extend([quote, &rest[..len], quote]);
        in_string ^= c == '"';
        rest = &rest[len..];
    }
    out
}

/// Follows an `events.jsonl` that may not exist yet, may still be growing, and may be replaced by
/// another run's. It never waits: call [`EventTail::read`] once per round of the loop that sleeps
/// for [`POLL`].
#[derive(Debug)]
pub struct EventTail {
    path: PathBuf,
    /// The end of the last whole line read.
    offset: u64,
    /// The first bytes read. They tell this run's file, or a newer copy of it, from another run's.
    head: Vec<u8>,
}

impl EventTail {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            offset: 0,
            head: Vec::new(),
        }
    }

    /// The events added since the last call. A line that is still being written comes with a later
    /// call, once it is whole.
    pub fn read(&mut self) -> io::Result<Vec<Event>> {
        let mut file = match File::open(&self.path) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e),
        };
        // A file that got shorter, or that starts differently, is another run: read all of it.
        let mut head = vec![0; self.head.len()];
        if file.metadata()?.len() < self.offset
            || file.read_exact(&mut head).is_err()
            || head != self.head
        {
            (self.offset, self.head) = (0, Vec::new());
        }
        file.seek(SeekFrom::Start(self.offset))?;
        let mut new = Vec::new();
        file.read_to_end(&mut new)?;
        new.truncate(new.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1));
        if self.offset == 0 {
            self.head = new[..new.len().min(512)].to_vec();
        }
        self.offset += new.len() as u64;
        let text = String::from_utf8_lossy(&new);
        Ok(text.lines().filter_map(Event::parse).collect())
    }
}

// ============================================================================
// Jobs
// ============================================================================

/// Where a job is. Only the caller knows: it sees exit codes, machines, and verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobState {
    Queued,
    Starting,
    Running,
    /// Stopped at a checkpoint that it can go on from.
    Interrupted,
    /// Running again after an interruption.
    Resumed,
    Done,
    Failed,
    /// Stopped early, because other jobs were doing better.
    Pruned,
}

impl JobState {
    fn name(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Starting => "starting",
            Self::Running => "running",
            Self::Interrupted => "interrupted",
            Self::Resumed => "resumed",
            Self::Done => "done",
            Self::Failed => "failed",
            Self::Pruned => "pruned",
        }
    }

    fn ended(self) -> bool {
        matches!(self, Self::Done | Self::Failed | Self::Pruned)
    }
}

/// Money spent so far, as the caller knows it.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize)]
pub struct Cost {
    pub spent_usd: f64,
    /// What the running machines cost per hour.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hourly_usd: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget_usd: Option<f64>,
}

#[derive(Debug)]
struct Job {
    id: String,
    state: JobState,
    note: String,
    baseline_f1: Option<f64>,
    cost_usd: Option<f64>,
    /// When it first started, for a job whose events carry no `elapsed_s`.
    started: Option<Instant>,
    progress: Progress,
    /// The newest `step` event that has not gone to the log yet, and when the last one did.
    unlogged: Option<Event>,
    logged_at: Option<Instant>,
}

/// What a job's events have told so far.
#[derive(Debug, Default)]
struct Progress {
    run_id: Option<String>,
    step: u64,
    total: Option<u64>,
    elapsed_s: Option<f64>,
    /// The newest event of each kind.
    newest: Vec<Event>,
    /// The newest validation that was the best one so far.
    best: Option<Event>,
    /// When the newest `step` event came. Its ETA counts down from there.
    step_at: Option<Instant>,
    /// First `(step, elapsed_s)` observed on a `step` event.
    first_step_sample: Option<(u64, f64)>,
    /// First `(step, elapsed_s)` observed once `elapsed_s` passed 30 s of training warmup.
    post_warmup_sample: Option<(u64, f64)>,
    /// Latest `(step, elapsed_s)` observed on a `step` event.
    latest_step_sample: Option<(u64, f64)>,
}

impl Progress {
    fn newest(&self, kind: EventKind) -> Option<&Event> {
        self.newest.iter().find(|e| e.kind == kind)
    }

    /// Takes in `ev`. False for a repeat, or for an event older than the newest of its kind.
    fn take(&mut self, ev: &Event, now: Instant) -> bool {
        if self.run_id.is_some() && ev.run_id.is_some() && self.run_id != ev.run_id {
            // Another run in the same place.
            *self = Self::default();
        }
        if let Some(old) = self.newest(ev.kind) {
            let older = matches!((ev.step, old.step), (Some(new), Some(old)) if new < old);
            // Compared as JSON, where NaN equals NaN.
            if older || serde_json::to_value(ev).ok() == serde_json::to_value(old).ok() {
                return false;
            }
        }
        self.run_id = ev.run_id.clone().or(self.run_id.take());
        self.step = self.step.max(ev.step.unwrap_or(0));
        self.total = ev.total_steps.filter(|t| *t > 0).or(self.total);
        self.elapsed_s = amount(ev.elapsed_s).or(self.elapsed_s);
        if ev.kind == EventKind::Step {
            self.step_at = Some(now);
            if let (Some(step), Some(elapsed)) = (ev.step, amount(ev.elapsed_s)) {
                if self
                    .latest_step_sample
                    .is_some_and(|(sl, tl)| elapsed < tl || step < sl)
                {
                    self.first_step_sample = None;
                    self.post_warmup_sample = None;
                }
                let first = *self.first_step_sample.get_or_insert((step, elapsed));
                if elapsed - first.1 >= 30.0 {
                    self.post_warmup_sample.get_or_insert((step, elapsed));
                }
                self.latest_step_sample = Some((step, elapsed));
            }
        }
        // `done` repeats the best checkpoint's numbers. A trainer that never says which
        // validation was best is taken at its last one.
        let scored = val_text(ev).is_some();
        if scored && (ev.kind == EventKind::Done || ev.is_best != Some(false)) {
            self.best = Some(ev.clone());
        }
        self.newest.retain(|e| e.kind != ev.kind);
        self.newest.push(ev.clone());
        true
    }

    /// `45/60`, or `step 45` for a trainer that does not say how many there are.
    fn at(&self) -> Option<String> {
        match self.total {
            Some(total) => Some(format!("{}/{total}", self.step)),
            None => (self.step > 0).then(|| format!("step {}", self.step)),
        }
    }

    /// Seconds to go: after two minutes of training, comes from the real measured speed; before
    /// then, what the trainer said, less the time since, or else at the speed so far.
    fn eta(&self, now: Instant) -> Option<f64> {
        let ev = self.newest(EventKind::Step)?;
        let measured = self.measured_eta_after_two_mins();
        let said = match (measured, ev.eta_source.as_deref()) {
            (Some(_), Some("measured")) => amount(ev.eta_s).or(measured),
            (Some(est), _) => Some(est),
            (None, _) => amount(ev.eta_s).or_else(|| {
                let (step, total) = (ev.step.filter(|s| *s > 0)?, self.total?);
                Some(amount(ev.elapsed_s)? / step as f64 * total.saturating_sub(step) as f64)
            }),
        }?;
        let since = now.saturating_duration_since(self.step_at?).as_secs_f64();
        Some((said - since).max(0.0))
    }

    /// Measured ETA once at least 120 seconds of training have elapsed, using the post-warmup
    /// step rate when available so compile/loading spikes do not skew remaining time.
    fn measured_eta_after_two_mins(&self) -> Option<f64> {
        let total = self.total?;
        let (s_first, t_first) = self.first_step_sample?;
        let (s_now, t_now) = self.latest_step_sample?;
        if t_now - t_first < 120.0 {
            return None;
        }
        let (s_base, t_base) = self
            .post_warmup_sample
            .filter(|&(sb, tb)| s_now > sb && t_now - tb >= 30.0)
            .unwrap_or((s_first, t_first));
        let dt = t_now - t_base;
        let ds = s_now.saturating_sub(s_base);
        if dt <= 0.0 || ds == 0 {
            return None;
        }
        let steps_per_sec = ds as f64 / dt;
        Some(total.saturating_sub(s_now) as f64 / steps_per_sec)
    }
}

/// `x` if it is an amount that can be shown: not `NaN`, below zero, or absurdly large.
fn amount(x: Option<f64>) -> Option<f64> {
    x.filter(|x| (0.0..1e9).contains(x))
}

/// The best validation number an event has: `val F1 0.874`.
fn val_text(ev: &Event) -> Option<String> {
    [
        ("F1", ev.val_macro_f1),
        ("acc", ev.val_acc),
        ("NLL", ev.val_true_nll),
        ("loss", ev.val_loss),
    ]
    .into_iter()
    .find_map(|(name, v)| Some(format!("val {name} {:.3}", v?)))
}

/// Validation NLL used for best-checkpoint selection (`val_loss`, falling back to `val_true_nll`).
fn eval_nll(ev: &Event) -> Option<f64> {
    ev.val_loss.or(ev.val_true_nll).filter(|v| v.is_finite())
}

impl Job {
    fn wall_secs(&self, now: Instant) -> Option<f64> {
        let watched = || Some(now.saturating_duration_since(self.started?).as_secs_f64());
        self.progress.elapsed_s.or_else(watched)
    }

    /// Macro-F1 of the best checkpoint less the baseline's, in points with two decimals.
    fn delta_pts(&self) -> Option<f64> {
        let f1 = self.progress.best.as_ref()?.val_macro_f1?;
        Some(((f1 - self.baseline_f1?) * 1e4).round() / 1e2).filter(|d| d.is_finite())
    }

    /// The job's live line in at most `cols` columns, its name padded to `pad`.
    fn live_line(&self, now: Instant, pad: usize, cols: usize) -> String {
        let p = &self.progress;
        let name = format!("[{}]", shorten(&plain(&self.id), pad));
        // What goes first when the terminal is narrow has the highest number.
        let mut parts = vec![(0, format!("{name:<0$}", pad + 2))];
        let mut add = |rank: u8, text: Option<String>| parts.extend(text.map(|t| (rank, t)));
        let running = matches!(self.state, JobState::Running | JobState::Resumed);
        if let Some(at) = p.at().filter(|_| running) {
            let step = |f: fn(&Event) -> Option<f64>| p.newest(EventKind::Step).and_then(f);
            if let Some(total) = p.total {
                // Full only at the last step.
                let cells = match p.step >= total {
                    true => 10,
                    false => ((p.step * 10 + total / 2) / total).min(9) as usize,
                };
                let bar = format!(" {}{}", "█".repeat(cells), "░".repeat(10 - cells));
                add(5, Some(bar));
            }
            let pct = p.total.map(|total| (p.step * 100 / total).min(100));
            add(1, Some(format!(" {at}")));
            add(1, pct.map(|pct| format!(" ({pct}%)")));
            add(2, p.eta(now).map(|s| format!(" ETA {}", clock(s))));
            add(4, step(|e| e.train_loss).map(|x| format!(" | loss {x:.3}")));
            if let Some(eval) = p.newest(EventKind::Eval) {
                let star = if eval.is_best == Some(true) { " *" } else { "" };
                let nll = eval_nll(eval)
                    .filter(|_| eval.val_macro_f1.is_some() || eval.val_acc.is_some());
                if let Some(v) = val_text(eval) {
                    let v_star = if nll.is_some() { "" } else { star };
                    add(3, Some(format!(" | {v}{v_star}")));
                }
                if let Some(acc) = eval.val_acc.filter(|v| v.is_finite())
                    && eval.val_macro_f1.is_some()
                    && nll.is_some()
                {
                    add(6, Some(format!(" | acc {:.1}%", acc * 100.0)));
                }
                if let Some(nll) = nll {
                    add(3, Some(format!(" | NLL {nll:.3}{star}")));
                }
            }
            let speed = amount(step(|e| e.tok_per_sec)).map(|x| match x {
                1e3.. => format!(" | {:.1}k tok/s", x / 1e3),
                _ => format!(" | {x:.0} tok/s"),
            });
            add(6, speed);
            if let Some(used) = amount(step(|e| e.gpu_vram_gb)) {
                let total = amount(step(|e| e.gpu_vram_total_gb)).map(|x| format!("/{x:.0}"));
                let util = amount(step(|e| e.gpu_util_pct)).map(|x| format!(" (GPU {x:.0}%)"));
                let (total, util) = (total.unwrap_or_default(), util.unwrap_or_default());
                add(7, Some(format!(" | VRAM {used:.1}{total}G{util}")));
            }
        } else {
            let at = p.at().map(|at| format!(" at {at}")).unwrap_or_default();
            add(1, Some(format!(" {}{at}", self.state.name())));
        }
        if !self.note.is_empty() {
            add(8, Some(format!(" | {}", plain(&self.note))));
        }
        fit(parts, cols)
    }

    /// Compact per-question validation line (<= `cols`, frameless) when `per_question` is present.
    fn question_line(&self, cols: usize) -> Option<String> {
        let eval = self.progress.newest(EventKind::Eval)?;
        let pq = eval.per_question.as_ref().filter(|m| !m.is_empty())?;
        let mut parts = vec![(0u8, "  val:".to_string())];
        let mut rank = 1u8;
        for (qid, qm) in pq {
            let name = shorten(&plain(qid), 18);
            let metric = if let Some(acc) = qm.accuracy.filter(|v| v.is_finite()) {
                if let Some(loss) = qm.loss.filter(|v| v.is_finite()) {
                    format!("{name} {:.1}% ({loss:.3})", acc * 100.0)
                } else {
                    format!("{name} {:.1}%", acc * 100.0)
                }
            } else if let Some(loss) = qm.loss.filter(|v| v.is_finite()) {
                format!("{name} loss {loss:.3}")
            } else {
                continue;
            };
            let sep = if parts.len() == 1 { " " } else { " | " };
            parts.push((rank, format!("{sep}{metric}")));
            rank = rank.saturating_add(1);
        }
        if parts.len() <= 1 {
            return None;
        }
        let line = fit(parts, cols);
        (line.trim() != "val:").then_some(line)
    }

    /// Compact time-by-activity line (<= `cols`, frameless) when `activity_secs` is present.
    fn activity_line(&self, cols: usize) -> Option<String> {
        let act = [EventKind::Step, EventKind::Eval, EventKind::Done]
            .into_iter()
            .filter_map(|kind| self.progress.newest(kind)?.activity_secs.as_ref())
            .filter(|a| {
                let t = a.total();
                t.is_finite() && t > 0.0
            })
            .max_by(|a, b| a.total().total_cmp(&b.total()))?;
        let total = act.total();
        if !total.is_finite() || total <= 0.0 {
            return None;
        }
        let pct = |s: f64| {
            if s.is_finite() && s > 0.0 {
                ((s / total) * 100.0).round() as u64
            } else {
                0
            }
        };
        let parts = vec![
            (0u8, format!("  time: train {}%", pct(act.forward_backward))),
            (2, format!(" | load {}%", pct(act.load_setup))),
            (3, format!(" | data {}%", pct(act.batching_tokens))),
            (1, format!(" | val {}%", pct(act.validation))),
            (4, format!(" | ckpt {}%", pct(act.checkpoints))),
        ];
        Some(fit(parts, cols))
    }

    /// One clean single-line step update for `--progress plain` (`<= PLAIN_COLS`, zero ANSI/CR).
    fn plain_step_line(&self, ev: &Event, now: Instant) -> String {
        let p = &self.progress;
        let name = format!("[{}]", shorten(&plain(&self.id), 24));
        let mut parts = vec![(0u8, name)];
        let step_text = match (ev.step.or((p.step > 0).then_some(p.step)), p.total) {
            (Some(s), Some(t)) => {
                let pct = (s * 100 / t).min(100);
                format!(" step {s}/{t} ({pct}%)")
            }
            (Some(s), None) => format!(" step {s}"),
            (None, _) => " running".to_string(),
        };
        parts.push((0, step_text));
        if let Some(loss) = ev.train_loss.filter(|v| v.is_finite()) {
            parts.push((2, format!(" | loss {loss:.3}")));
        }
        if let Some(eta) = p.eta(now) {
            parts.push((1, format!(" | ETA {}", clock(eta))));
        }
        if let Some(speed) = amount(ev.tok_per_sec) {
            let s = match speed {
                1e3.. => format!(" | {:.1}k tok/s", speed / 1e3),
                _ => format!(" | {speed:.0} tok/s"),
            };
            parts.push((3, s));
        }
        fit(parts, PLAIN_COLS)
    }

    /// One clean single-line eval/checkpoint/oom/failed update for `--progress plain`.
    fn plain_event_line(&self, ev: &Event, now: Instant) -> Option<String> {
        let name = format!("[{}]", shorten(&plain(&self.id), 24));
        let line = match ev.kind {
            EventKind::Step => self.plain_step_line(ev, now),
            EventKind::Eval => {
                let mut parts = vec![(0u8, name)];
                let at = match (ev.step, self.progress.total) {
                    (Some(s), Some(t)) => format!(" step {s}/{t}"),
                    (Some(s), None) => format!(" step {s}"),
                    _ => " eval".to_string(),
                };
                parts.push((0, at));
                let best = if ev.is_best == Some(true) { " *" } else { "" };
                let nll =
                    eval_nll(ev).filter(|_| ev.val_macro_f1.is_some() || ev.val_acc.is_some());
                if let Some(v) = val_text(ev) {
                    let v_star = if nll.is_some() { "" } else { best };
                    parts.push((1, format!(" | {v}{v_star}")));
                }
                if let Some(acc) = ev.val_acc.filter(|v| v.is_finite())
                    && ev.val_macro_f1.is_some()
                {
                    let rank = if nll.is_some() { 3 } else { 2 };
                    parts.push((rank, format!(" | acc {:.1}%", acc * 100.0)));
                }
                if let Some(nll) = nll {
                    parts.push((2, format!(" | NLL {nll:.3}{best}")));
                }
                fit(parts, PLAIN_COLS)
            }
            EventKind::Checkpoint => {
                let at = ev.step.map_or(String::new(), |s| format!(" at step {s}"));
                fit(vec![(0, name), (0, format!(" checkpoint{at}"))], PLAIN_COLS)
            }
            EventKind::OomBackoff => {
                let sz = |n: Option<u64>| n.map_or("?".to_string(), |n| n.to_string());
                fit(
                    vec![
                        (0, format!("! {name} OOM at step {}", self.progress.step)),
                        (
                            1,
                            format!(
                                ": batch {}, grad_accum {}",
                                sz(ev.batch_size),
                                sz(ev.grad_accum)
                            ),
                        ),
                    ],
                    PLAIN_COLS,
                )
            }
            EventKind::Failed => {
                let at = ev.step.map_or(String::new(), |s| format!(" at step {s}"));
                let mut line = format!("✗ {name} failed{at}");
                if let Some(err) = ev.error.as_deref().filter(|s| !s.is_empty()) {
                    line.push_str(" | ");
                    line.push_str(&term::sanitize(err));
                }
                line
            }
            EventKind::Done => return None,
        };
        Some(line)
    }

    /// Plain summary fitted cleanly to `PLAIN_COLS` (`<= 80` cols).
    fn plain_summary(&self, now: Instant) -> String {
        let p = &self.progress;
        let mark = match self.state {
            JobState::Done => "✓",
            JobState::Failed => "✗",
            JobState::Interrupted => "!",
            _ => "-",
        };
        let mut parts = vec![(
            0u8,
            format!(
                "{mark} [{}] {}",
                shorten(&plain(&self.id), 24),
                self.state.name()
            ),
        )];
        if let Some(at) = p.at() {
            parts.push((1, format!(" at {at}")));
        }
        if let Some(val) = p.best.as_ref().and_then(val_text) {
            parts.push((2, format!(" | {val}")));
        }
        if let Some(pts) = self.delta_pts() {
            parts.push((3, format!(" ({pts:+.1} pts)")));
        }
        if let Some(secs) = self.wall_secs(now) {
            parts.push((4, format!(" | {}", clock(secs))));
        }
        if let Some(usd) = self.cost_usd {
            parts.push((5, format!(" | ${usd:.2}")));
        }
        if let Some(why) = self.why() {
            parts.push((6, format!(" | {}", shorten(&plain(why), 32))));
        }
        fit(parts, PLAIN_COLS)
    }

    /// The line that stays on the terminal for a job that ended, or that was not seen to end.
    fn summary(&self, now: Instant) -> String {
        let p = &self.progress;
        let mark = match self.state {
            JobState::Done => "✓",
            JobState::Failed => "✗",
            _ => "-",
        };
        let mut line = format!("{mark} [{}] {}", clean(&self.id), self.state.name());
        if let Some(at) = p.at() {
            line += &format!(" at {at}");
        }
        if let Some(val) = p.best.as_ref().and_then(val_text) {
            line += &format!(" | {val}");
        }
        if let Some(pts) = self.delta_pts() {
            line += &format!(" ({pts:+.1} pts)");
        }
        if let Some(secs) = self.wall_secs(now) {
            line += &format!(" | {}", clock(secs));
        }
        if let Some(usd) = self.cost_usd {
            line += &format!(" | ${usd:.2}");
        }
        if let Some(why) = self.why() {
            line += &format!(" | {why}");
        }
        line
    }

    /// The caller's note, or else the error the trainer reported.
    fn why(&self) -> Option<&str> {
        let failed = self.state == JobState::Failed;
        let error = || self.progress.newest(EventKind::Failed)?.error.as_deref();
        Some(self.note.as_str())
            .filter(|note| !note.is_empty())
            .or_else(|| error().filter(|_| failed))
    }
}

/// `s` for a line that is redrawn: indicatif counts every character as one column, so one that
/// may take none or two would leave broken lines behind.
fn plain(s: &str) -> String {
    let shown = |c| match c {
        ' '..='~' | '¡'..='¬' | '®'..='ʯ' | 'Ͱ'..='҂' | 'Ҋ'..='ԯ' => c,
        '–' | '—' | '…' => c,
        _ => '?',
    };
    clean(s).chars().map(shown).collect()
}

/// `parts` in order as one line. While it is wider than `cols`, the part with the highest rank
/// goes. Rank 0 always stays.
fn fit(mut parts: Vec<(u8, String)>, cols: usize) -> String {
    loop {
        let line: String = parts.iter().map(|(_, text)| text.as_str()).collect();
        let worst = parts.iter().map(|(rank, _)| *rank).max().unwrap_or(0);
        if worst == 0 || line.chars().count() <= cols {
            return line;
        }
        parts.retain(|(rank, _)| *rank != worst);
    }
}

// ============================================================================
// The dashboard
// ============================================================================

/// `--progress`: how a command shows the jobs it waits for.
#[derive(clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProgressMode {
    /// Live bars on a terminal, readable plain lines anywhere else
    #[default]
    Auto,
    /// Live terminal bars (falls back to plain lines without a terminal)
    Tui,
    /// Readable single-line progress updates on stderr (<= 80 columns, no cursor movement)
    Plain,
    /// One JSON line on stderr per change
    Jsonl,
    /// No progress, only the output of the trainer
    None,
}

impl ProgressMode {
    /// True when this mode writes structured JSON lines to stderr (`Jsonl` only; `Auto` resolves to
    /// `Plain` without a terminal).
    pub fn emits_jsonl(self) -> bool {
        matches!(self, Self::Jsonl)
    }
}

/// The live display of the jobs a command waits for: bars on a terminal, or JSON lines in a log.
/// It writes to stderr only, because commands print their results on stdout.
///
/// Dropping it, also on the way out of a failed function, takes the bars away and leaves one plain
/// line per job. So drop it before you print anything else, and print through [`Dashboard::log`]
/// while it lives.
///
/// ```no_run
/// # use std::time::Instant;
/// # use lemmata::ui::progress::*;
/// # fn main() -> std::io::Result<()> {
/// # let mut child = std::process::Command::new("true").spawn()?;
/// let mut dash = Dashboard::new(ProgressMode::Auto, "finetune ft_v1");
/// dash.add_job("ft_v1", None);
/// let mut events = EventTail::new("runs/ft_v1/artifacts/events.jsonl");
/// let status = loop {
///     let status = child.try_wait()?;
///     // Training goes on, also when its progress cannot be read.
///     for ev in events.read().unwrap_or_default() {
///         dash.event("ft_v1", &ev);
///     }
///     dash.tick(Instant::now());
///     match status {
///         Some(status) => break status,
///         None => std::thread::sleep(POLL),
///     }
/// };
/// let state = if status.success() { JobState::Done } else { JobState::Failed };
/// dash.state("ft_v1", state, "");
/// drop(dash);
/// # Ok(())
/// # }
/// ```
pub struct Dashboard {
    title: String,
    jobs: Vec<Job>,
    cost: Option<Cost>,
    started: Instant,
    now: Instant,
    view: View,
    /// Gets the lines that stay: JSON lines, and what the bars leave behind.
    out: Box<dyn Write + Send>,
}

enum View {
    Bars {
        multi: MultiProgress,
        /// One per live line, the header first.
        bars: Vec<ProgressBar>,
        size: TerminalSize,
    },
    Plain {
        cost_logged: Option<(Cost, Instant)>,
    },
    Lines {
        cost_logged: Option<(Cost, Instant)>,
    },
    Nothing,
}

/// Gives the rows and columns of a terminal, which may change at any time.
pub type TerminalSize = Box<dyn Fn() -> (u16, u16) + Send>;

impl Dashboard {
    /// A dashboard on stderr. `title` names the command and what it works on.
    pub fn new(mode: ProgressMode, title: &str) -> Self {
        let out = Box::new(io::stderr());
        let target = ProgressDrawTarget::stderr();
        match mode {
            ProgressMode::None => Self::build(title, View::Nothing, out),
            ProgressMode::Jsonl => Self::with_lines(title, out),
            ProgressMode::Plain => Self::with_plain(title, out),
            // A hidden target is no terminal, or one that cannot move its cursor.
            ProgressMode::Auto | ProgressMode::Tui if !target.is_hidden() => {
                Self::with_terminal(title, target, Box::new(stderr_size), out)
            }
            ProgressMode::Auto | ProgressMode::Tui => Self::with_plain(title, out),
        }
    }

    /// Bars on the terminal that both `target` and `out` write to.
    pub fn with_terminal(
        title: &str,
        target: ProgressDrawTarget,
        size: TerminalSize,
        out: Box<dyn Write + Send>,
    ) -> Self {
        let view = View::Bars {
            multi: MultiProgress::with_draw_target(target),
            bars: Vec::new(),
            size,
        };
        Self::build(title, view, out)
    }

    /// Readable single-line plain progress updates to `out` (`<= 80` cols, zero ANSI/CR).
    pub fn with_plain(title: &str, out: Box<dyn Write + Send>) -> Self {
        Self::build(title, View::Plain { cost_logged: None }, out)
    }

    /// JSON lines to `out`.
    pub fn with_lines(title: &str, out: Box<dyn Write + Send>) -> Self {
        Self::build(title, View::Lines { cost_logged: None }, out)
    }

    fn build(title: &str, view: View, out: Box<dyn Write + Send>) -> Self {
        let now = Instant::now();
        Self {
            title: clean(title),
            jobs: Vec::new(),
            cost: None,
            started: now,
            now,
            view,
            out,
        }
    }

    /// Adds a queued job. `baseline_f1` is the macro-F1 to compare its result with, such as the
    /// champion's. Without one, that is the base model's, if its events begin with a validation.
    pub fn add_job(&mut self, id: &str, baseline_f1: Option<f64>) {
        let i = self.job(id);
        self.jobs[i].baseline_f1 = baseline_f1;
    }

    /// The index of job `id`, which is added if it is new.
    fn job(&mut self, id: &str) -> usize {
        if let Some(i) = self.jobs.iter().position(|j| j.id == id) {
            return i;
        }
        self.jobs.push(Job {
            id: id.to_string(),
            state: JobState::Queued,
            note: String::new(),
            baseline_f1: None,
            cost_usd: None,
            started: None,
            progress: Progress::default(),
            unlogged: None,
            logged_at: None,
        });
        let i = self.jobs.len() - 1;
        self.log_state(i);
        i
    }

    /// Takes in an event of job `id`. The first `step` or `eval` sets a queued or starting job to
    /// running. Nothing else here changes a job's state, not even `done`: the caller still has to
    /// verify the result, and sets the state with [`Dashboard::state`]. A job that has ended takes
    /// no more events.
    pub fn event(&mut self, id: &str, ev: &Event) {
        let i = self.job(id);
        let job = &mut self.jobs[i];
        if job.state.ended() || !job.progress.take(ev, self.now) {
            return;
        }
        // The validation before the first step. A head with random weights is no best model yet.
        if ev.kind == EventKind::Eval && ev.step == Some(0) && ev.is_best == Some(true) {
            job.baseline_f1 = job.baseline_f1.or(ev.val_macro_f1);
        }
        if matches!(job.state, JobState::Queued | JobState::Starting)
            && matches!(ev.kind, EventKind::Step | EventKind::Eval)
        {
            self.state(id, JobState::Running, "");
        }
        match (&self.view, ev.kind) {
            (View::Lines { .. } | View::Plain { .. }, EventKind::Step) => {
                self.jobs[i].unlogged = Some(ev.clone());
                self.log_due();
            }
            (View::Lines { .. }, _) => {
                // A step line that still waits would come out of order after this one.
                self.jobs[i].unlogged = None;
                self.log_event(i, ev);
            }
            (View::Plain { .. }, EventKind::Failed) => {
                self.jobs[i].unlogged = None;
                if let Some(line) = self.jobs[i].plain_event_line(ev, self.now) {
                    self.write_plain_raw(&line);
                }
            }
            (View::Plain { .. }, _) => {
                self.jobs[i].unlogged = None;
                if let Some(line) = self.jobs[i].plain_event_line(ev, self.now) {
                    self.write_plain_line(&line);
                }
            }
            (View::Bars { .. }, EventKind::OomBackoff) => {
                let size = |n: Option<u64>| n.map_or("?".to_string(), |n| n.to_string());
                self.print(&format!(
                    "[{}] out of GPU memory at step {}: goes on with batch size {} and gradient accumulation {}",
                    clean(id),
                    self.jobs[i].progress.step,
                    size(ev.batch_size),
                    size(ev.grad_accum)
                ));
            }
            _ => {}
        }
    }

    /// Sets the state of job `id`. `note` says more, such as `Spot reclaim` or why it failed, and
    /// may be empty. An ended job leaves one line with its result, so give its cost first.
    pub fn state(&mut self, id: &str, state: JobState, note: &str) {
        let i = self.job(id);
        let job = &mut self.jobs[i];
        let note = clean(note);
        if job.state == state && (state.ended() || job.note == note) {
            return;
        }
        // A job that stopped and starts again without a word of resuming starts from step 0.
        let stopped = job.state.ended() || job.state == JobState::Interrupted;
        if stopped && matches!(state, JobState::Queued | JobState::Starting) {
            job.progress = Progress::default();
        }
        // Interruption or resume resets speed anchors so the resumed run measures its own post-warmup
        // speed cleanly even when cumulative `elapsed_s` continues monotonically.
        if matches!(state, JobState::Interrupted | JobState::Resumed) {
            job.progress.first_step_sample = None;
            job.progress.post_warmup_sample = None;
            job.progress.latest_step_sample = None;
        }
        if matches!(
            state,
            JobState::Starting | JobState::Running | JobState::Resumed
        ) {
            job.started.get_or_insert(self.now);
        } else {
            // What the trainer said last does not hold any more: its ETA, and a waiting step line.
            job.progress.step_at = None;
            job.unlogged = None;
        }
        (job.state, job.note) = (state, note);
        self.log_state(i);
        if state.ended() && matches!(self.view, View::Bars { .. }) {
            self.print(&self.jobs[i].summary(self.now));
        }
    }

    /// What job `id` has cost.
    pub fn job_cost(&mut self, id: &str, usd: f64) {
        let i = self.job(id);
        self.jobs[i].cost_usd = Some(usd);
    }

    /// What all jobs have cost.
    pub fn cost(&mut self, cost: Cost) {
        self.cost = Some(cost);
    }

    /// Shows a line of other output, such as the trainer's own, without breaking the bars.
    pub fn log(&mut self, line: &str) {
        // A line that redraws itself, such as a download's, counts as its last state.
        let Some(last) = line.rsplit('\r').find(|s| !s.trim().is_empty()) else {
            return;
        };
        let line = clean(last.trim_end());
        match self.view {
            View::Lines { .. } => self.json(&json!({"event": "log", "message": line})),
            // Forward trainer/subprocess log lines untruncated so fatal error messages and
            // file paths (e.g. `trainer_state.pt`) are never cut off by an ellipsis.
            View::Plain { .. } => self.write_plain_raw(&line),
            _ => self.print(&line),
        }
    }

    /// Sets the time and redraws. Call this on every round of the loop, also without news: clocks
    /// and ETAs move, and a `step` line that had to wait goes to the log.
    pub fn tick(&mut self, now: Instant) {
        self.now = now;
        self.log_due();
        self.draw(false);
    }

    // --- JSON lines ---------------------------------------------------------

    /// One JSON object on one line, in a single write, so that nothing else lands inside it.
    fn json(&mut self, line: &impl Serialize) {
        if let Ok(mut text) = serde_json::to_string(line) {
            text.push('\n');
            let _ = self.out.write_all(text.as_bytes());
        }
    }

    fn log_event(&mut self, i: usize, ev: &Event) {
        #[derive(Serialize)]
        struct Line<'a> {
            job: &'a str,
            #[serde(flatten)]
            event: &'a Event,
        }
        let job = clean(&self.jobs[i].id);
        self.json(&Line {
            job: &job,
            event: ev,
        });
    }

    fn write_plain_line(&mut self, line: &str) {
        let mut text = term::sanitize(line);
        if term::display_width(&text) > PLAIN_COLS {
            text = shorten(&plain(&text), PLAIN_COLS);
        }
        text.push('\n');
        let _ = self.out.write_all(text.as_bytes());
    }

    /// Writes a sanitized plain line without column truncation (used for forwarded trainer logs
    /// and failure diagnostics whose full paths/messages must stay intact).
    fn write_plain_raw(&mut self, line: &str) {
        let mut text = term::sanitize(line);
        text.push('\n');
        let _ = self.out.write_all(text.as_bytes());
    }

    fn log_state(&mut self, i: usize) {
        match &self.view {
            View::Lines { .. } => {
                let job = &self.jobs[i];
                let mut line =
                    json!({"job": clean(&job.id), "event": "state", "state": job.state.name()});
                let mut add = |key: &str, value: Value| {
                    if !value.is_null() {
                        line[key] = value;
                    }
                };
                add("note", json!(job.why()));
                if job.state.ended() {
                    let best = job.progress.best.as_ref();
                    add("step", json!(job.progress.step));
                    add("total_steps", json!(job.progress.total));
                    add("val_acc", json!(best.and_then(|e| e.val_acc)));
                    add("val_macro_f1", json!(best.and_then(|e| e.val_macro_f1)));
                    add("delta_f1_pts", json!(job.delta_pts()));
                    add("elapsed_s", json!(job.wall_secs(self.now)));
                    add("cost_usd", json!(job.cost_usd));
                }
                self.json(&line);
            }
            View::Plain { .. } => {
                let job = &self.jobs[i];
                match job.state {
                    JobState::Queued | JobState::Running => {}
                    JobState::Failed => {
                        let line = job.summary(self.now);
                        self.write_plain_raw(&line);
                    }
                    JobState::Done | JobState::Pruned => {
                        let line = job.plain_summary(self.now);
                        self.write_plain_line(&line);
                    }
                    JobState::Starting | JobState::Resumed | JobState::Interrupted => {
                        let prefix = if job.state == JobState::Interrupted {
                            "! "
                        } else {
                            ""
                        };
                        let name = shorten(&plain(&job.id), 24);
                        let at = job
                            .progress
                            .at()
                            .map(|a| format!(" at {a}"))
                            .unwrap_or_default();
                        let mut parts =
                            vec![(0u8, format!("{prefix}[{name}] {}{at}", job.state.name()))];
                        if let Some(why) = job.why() {
                            parts.push((1, format!(" | {}", shorten(&plain(why), 32))));
                        }
                        let line = fit(parts, PLAIN_COLS);
                        self.write_plain_line(&line);
                    }
                }
            }
            _ => {}
        }
    }

    /// The `step` and cost lines whose turn it is.
    fn log_due(&mut self) {
        let is_plain = match &self.view {
            View::Lines { .. } => false,
            View::Plain { .. } => true,
            _ => return,
        };
        let now = self.now;
        let due = |last: Instant, wait| now.saturating_duration_since(last) >= wait;
        let cost = {
            let cost_logged = match &mut self.view {
                View::Lines { cost_logged } | View::Plain { cost_logged } => cost_logged,
                _ => return,
            };
            let picked = self.cost.filter(|cost| {
                cost_logged.is_none_or(|(last, at)| last != *cost && due(at, STEP_LINE_EVERY * 10))
            });
            if let Some(cost) = picked {
                *cost_logged = Some((cost, now));
            }
            picked
        };
        if let Some(cost) = cost {
            if is_plain {
                let budget = cost.budget_usd.map(|b| format!(" / ${b:.2} budget"));
                let rate = cost.hourly_usd.map(|u| format!(", ${u:.2}/hr"));
                let line = fit(
                    vec![
                        (0, format!("[{}]", shorten(&plain(&self.title), 24))),
                        (
                            0,
                            format!(" cost ${:.2}{}", cost.spent_usd, budget.unwrap_or_default()),
                        ),
                        (1, rate.unwrap_or_default()),
                    ],
                    PLAIN_COLS,
                );
                self.write_plain_line(&line);
            } else {
                self.json(&json!({"event": "cost", "cost": cost}));
            }
        }
        for i in 0..self.jobs.len() {
            let due_step = self.jobs[i]
                .logged_at
                .is_none_or(|at| due(at, STEP_LINE_EVERY));
            if due_step && let Some(ev) = self.jobs[i].unlogged.take() {
                self.jobs[i].logged_at = Some(now);
                if is_plain {
                    let line = self.jobs[i].plain_step_line(&ev, now);
                    self.write_plain_line(&line);
                } else {
                    self.log_event(i, &ev);
                }
            }
        }
    }

    // --- Bars ---------------------------------------------------------------

    /// Writes a line that stays, above the bars.
    fn print(&mut self, line: &str) {
        if let View::Bars { multi, .. } = &self.view {
            let _ = multi.clear();
        }
        let _ = self.out.write_all(format!("{line}\n").as_bytes());
        self.draw(true);
    }

    /// Draws the bars again, when their text has changed or `cleared` says that they are gone.
    fn draw(&mut self, cleared: bool) {
        let View::Bars { size, .. } = &self.view else {
            return;
        };
        let lines = self.live_lines(size());
        let View::Bars { multi, bars, .. } = &mut self.view else {
            return;
        };
        let mut changed = cleared || bars.len() != lines.len();
        for bar in bars.drain(lines.len().min(bars.len())..) {
            multi.remove(&bar);
        }
        for (i, line) in lines.into_iter().enumerate() {
            if i == bars.len() {
                let style = ProgressStyle::with_template("{wide_msg}").expect("a valid template");
                bars.push(multi.add(ProgressBar::no_length().with_style(style)));
            }
            if bars[i].message() != line {
                bars[i].set_message(line);
                changed = true;
            }
        }
        if !changed {
            return;
        }
        // Draws them all, also when indicatif has just drawn and would wait.
        bars[0].force_draw();
        // At the end of the last line, the `^C` that a terminal echoes would take a line of its
        // own, and the next redraw would start one line too low.
        let _ = self.out.write_all(b"\r");
    }

    /// The header and a line for each job that is on a machine, with one row of the terminal left
    /// free. Jobs that do not fit are counted in the last line.
    fn live_lines(&self, (rows, cols): (u16, u16)) -> Vec<String> {
        let (rows, cols) = (usize::from(rows), usize::from(cols));
        let live: Vec<&Job> = self
            .jobs
            .iter()
            .filter(|j| !j.state.ended() && j.state != JobState::Queued)
            .collect();
        let room = rows.saturating_sub(2);
        let shown = match live.len() > room {
            true => room.saturating_sub(1),
            false => live.len(),
        };
        let longest = live[..shown].iter().map(|j| j.id.chars().count()).max();
        let pad = longest.unwrap_or(0).min((cols / 3).clamp(8, 32));
        let mut lines = vec![self.header(cols)];
        lines.extend(
            live[..shown]
                .iter()
                .map(|j| j.live_line(self.now, pad, cols)),
        );
        if live.len() == 1 && shown == 1 && rows >= 5 {
            let j = live[0];
            if let Some(ql) = j.question_line(cols) {
                lines.push(ql);
            }
            if lines.len() < rows.saturating_sub(1)
                && let Some(al) = j.activity_line(cols)
            {
                lines.push(al);
            }
        }
        if shown < live.len() {
            lines.push(format!("… and {} more", live.len() - shown));
        }
        lines
    }

    /// `climb routing | 3 done, 2 running on 2 GPUs, 4 queued | 12:34 | $1.42 / $10.00 budget, $2.14/hr`
    fn header(&self, cols: usize) -> String {
        use JobState::*;
        let count = |states: &[JobState]| {
            self.jobs
                .iter()
                .filter(|j| states.contains(&j.state))
                .count()
        };
        let running = [Starting, Running, Resumed];
        // Each job has a GPU of its own, when its events say anything about one.
        let gpus = self.jobs.iter().filter(|j| {
            let step = j.progress.newest(EventKind::Step);
            running.contains(&j.state) && step.is_some_and(|e| e.gpu_vram_gb.is_some())
        });
        let on = match gpus.count() {
            0 => String::new(),
            1 => " on 1 GPU".to_string(),
            n => format!(" on {n} GPUs"),
        };
        let counts: Vec<String> = [
            (count(&[Done]), "done", ""),
            (count(&running), "running", on.as_str()),
            (count(&[Queued]), "queued", ""),
            (count(&[Interrupted]), "interrupted", ""),
            (count(&[Failed]), "failed", ""),
            (count(&[Pruned]), "pruned", ""),
        ]
        .into_iter()
        .filter(|(n, ..)| *n > 0)
        .map(|(n, what, on)| format!("{n} {what}{on}"))
        .collect();
        let elapsed = self.now.saturating_duration_since(self.started);
        let mut parts = vec![
            (0, shorten(&plain(&self.title), (cols / 3).max(12))),
            (2, format!(" | {}", counts.join(", "))),
            (3, format!(" | {}", clock(elapsed.as_secs_f64()))),
        ];
        if counts.is_empty() {
            parts.remove(1);
        }
        if let Some(cost) = self.cost {
            let budget = cost.budget_usd.map(|b| format!(" / ${b:.2} budget"));
            let spent = format!(" | ${:.2}{}", cost.spent_usd, budget.unwrap_or_default());
            parts.push((1, spent));
            parts.extend(cost.hourly_usd.map(|usd| (4, format!(", ${usd:.2}/hr"))));
        }
        fit(parts, cols)
    }
}

impl Drop for Dashboard {
    fn drop(&mut self) {
        let now = self.now;
        match &mut self.view {
            View::Bars { multi, bars, .. } => {
                let _ = multi.clear();
                // A bar that is dropped while it is still in the display draws once more.
                for bar in bars.drain(..) {
                    multi.remove(&bar);
                }
                let not_ended = self.jobs.iter().filter(|j| !j.state.ended());
                let mut text: String = not_ended
                    .filter(|j| j.state != JobState::Queued)
                    .map(|j| j.summary(now) + "\n")
                    .collect();
                if self.jobs.len() > 1 {
                    text += &(self.header(usize::MAX) + "\n");
                }
                let _ = self.out.write_all(text.as_bytes());
            }
            View::Plain { .. } if !self.jobs.is_empty() => {
                let mut lines: Vec<String> = self
                    .jobs
                    .iter()
                    .filter(|j| {
                        !j.state.ended()
                            && !matches!(j.state, JobState::Queued | JobState::Interrupted)
                    })
                    .map(|j| j.plain_summary(now))
                    .collect();
                if self.jobs.len() > 1 {
                    lines.push(self.header(PLAIN_COLS));
                }
                for line in lines {
                    let mut text = term::sanitize(&line);
                    text.push('\n');
                    let _ = self.out.write_all(text.as_bytes());
                }
            }
            View::Lines { .. } if !self.jobs.is_empty() => {
                let mut jobs = Map::new();
                for job in &self.jobs {
                    let n = jobs.entry(job.state.name()).or_insert(json!(0));
                    *n = json!(n.as_u64().unwrap_or(0) + 1);
                }
                let elapsed = now.saturating_duration_since(self.started).as_secs_f64();
                let line = json!({
                    "event": "summary",
                    "title": self.title,
                    "elapsed_s": elapsed,
                    "jobs": jobs,
                    "cost": self.cost,
                });
                self.json(&line);
            }
            _ => {}
        }
    }
}

/// Rows and columns of the terminal on stderr, or what indicatif assumes when it has no size.
fn stderr_size() -> (u16, u16) {
    #[cfg(unix)]
    {
        // SAFETY: TIOCGWINSZ only fills in the `winsize` that it is given.
        let size = unsafe {
            let mut size: libc::winsize = std::mem::zeroed();
            libc::ioctl(libc::STDERR_FILENO, libc::TIOCGWINSZ, &mut size);
            size
        };
        if size.ws_row > 0 && size.ws_col > 0 {
            return (size.ws_row, size.ws_col);
        }
    }
    (24, 79)
}
