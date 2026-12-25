use anyhow::{Context, Result, bail};
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use crate::datasource::{DataItem, EvidenceUnit};
use crate::model::remote::{RemoteReply, RemoteSpec};
use crate::model::worker::Worker;
use crate::model::{
    Checkpoint, DecisionAnswer, DecisionModel, DecisionResult, Question, QuestionType,
    estimate_tokens,
};

/// Live stderr progress bar with items/sec throughput and ETA for multi-item scoring loops
/// (`eval`, `compare`, `classify`, `calibrate`, `climb`).
///
/// Automatically hides on single-item runs, non-TTY stderr, `LEMMATA_NO_PROGRESS`, `--json`,
/// `--quiet` / `-q`, and `--progress none`, so stdout and machine-readable formats stay clean.
pub struct ScoringProgress {
    bar: Option<ProgressBar>,
}

impl ScoringProgress {
    /// Returns whether a progress bar should be drawn on stderr for `total` items.
    pub fn should_show_stderr(total: usize) -> bool {
        if total <= 1 {
            return false;
        }
        if Self::disabled_by_env_or_args() {
            return false;
        }
        !ProgressDrawTarget::stderr().is_hidden()
    }

    fn disabled_by_env_or_args() -> bool {
        if let Ok(val) = std::env::var("LEMMATA_NO_PROGRESS") {
            let trimmed = val.trim();
            if !trimmed.is_empty() && trimmed != "0" && !trimmed.eq_ignore_ascii_case("false") {
                return true;
            }
        }
        let mut args = std::env::args_os().skip(1);
        while let Some(arg) = args.next() {
            let s = arg.to_string_lossy();
            if matches!(s.as_ref(), "--json" | "--quiet" | "-q") {
                return true;
            }
            if let Some(val) = s.strip_prefix("--progress=")
                && (val.eq_ignore_ascii_case("none") || val.eq_ignore_ascii_case("jsonl"))
            {
                return true;
            }
            if s == "--progress"
                && args.next().is_some_and(|v| {
                    let v = v.to_string_lossy();
                    v.eq_ignore_ascii_case("none") || v.eq_ignore_ascii_case("jsonl")
                })
            {
                return true;
            }
        }
        false
    }

    /// Create a stderr progress bar when interactive and enabled, else a zero-cost hidden tracker.
    pub fn stderr(total: usize, label: &str) -> Self {
        if !Self::should_show_stderr(total) {
            return Self { bar: None };
        }
        Self::with_draw_target(total, label, ProgressDrawTarget::stderr_with_hz(10))
    }

    /// Create a progress bar bound to a specific [`ProgressDrawTarget`] (useful for deterministic
    /// rendering tests with an in-memory `indicatif::TermLike`).
    pub fn with_draw_target(total: usize, label: &str, target: ProgressDrawTarget) -> Self {
        if total <= 1 || target.is_hidden() {
            return Self { bar: None };
        }
        let bar = ProgressBar::with_draw_target(Some(total as u64), target);
        let style = ProgressStyle::with_template(
            "{msg} [{bar:24.cyan/dim}] {pos}/{len} ({per_sec}, ETA {eta})",
        )
        .unwrap_or_else(|_| ProgressStyle::default_bar())
        .progress_chars("█░ ");
        bar.set_style(style);
        bar.set_message(label.to_string());
        Self { bar: Some(bar) }
    }

    /// True when the bar is actively drawing to a target.
    pub fn is_visible(&self) -> bool {
        self.bar.is_some()
    }

    /// Advance completed items by `delta`.
    pub fn inc(&self, delta: u64) {
        if let Some(bar) = &self.bar
            && delta > 0
        {
            bar.inc(delta);
        }
    }

    /// Set exact completed position (clamped to `len`).
    pub fn set_position(&self, pos: u64) {
        if let Some(bar) = &self.bar {
            bar.set_position(pos);
        }
    }

    /// Clear the bar cleanly when scoring ends.
    pub fn finish(mut self) {
        if let Some(bar) = self.bar.take() {
            bar.finish_and_clear();
        }
    }
}

impl Drop for ScoringProgress {
    fn drop(&mut self) {
        if let Some(bar) = self.bar.take() {
            bar.finish_and_clear();
        }
    }
}

static WARNED_HEAD_BUDGET: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();

/// Option count above which native routing prefers an NLI cross-encoder over Laya.
const HIGH_CARDINALITY: usize = 20;

/// Laya decision engine configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassifierConfig {
    pub checkpoint: Checkpoint,
    pub temperature: f64,
    pub temperature_by_options: BTreeMap<String, f64>,
    pub escalate_threshold: f64,
    pub multi_label: bool,
    pub multi_label_threshold: f64,
    pub local_weights_path: Option<std::path::PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter_path: Option<std::path::PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id_override: Option<String>,
    #[serde(default)]
    pub is_custom_model: bool,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub cost_weights: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hypothesis_template: Option<String>,
    #[serde(default)]
    pub chunk_strategy: crate::model::ChunkStrategy,
    /// Supervised probes (a bundle, or one probe file) that replace zero-shot scoring for their
    /// questions.
    #[serde(skip)]
    pub probe: Option<std::sync::Arc<crate::engine::probe::ProbeBundle>>,
    /// The server that answers, for [`Checkpoint::Remote`]. Never read from a file.
    #[serde(skip)]
    pub remote: Option<RemoteSpec>,
    /// A pooled ensemble that scores in place of this one model (`--ensemble`); see
    /// [`crate::engine::ConsensusEngine::into_config`].
    #[serde(skip)]
    pub ensemble: Option<std::sync::Arc<crate::engine::ConsensusEngine>>,
    /// A model that its authors' own Python code runs, in a worker process, in place of this one;
    /// see [`Self::with_worker`].
    #[serde(skip)]
    pub worker: Option<std::sync::Arc<Worker>>,
}

/// `temperature_by_options` from the `rl_agent_config.json` in `dir`.
fn temperatures_in(dir: &std::path::Path) -> BTreeMap<String, f64> {
    std::fs::read_to_string(dir.join("rl_agent_config.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|config| config.get("temperature_by_options")?.as_object().cloned())
        .into_iter()
        .flatten()
        .filter_map(|(bucket, t)| Some((bucket, t.as_f64()?)))
        .collect()
}

impl ClassifierConfig {
    pub fn with_checkpoint(checkpoint: Checkpoint) -> Self {
        let dir = checkpoint.local_dir();
        let mut temp_map: BTreeMap<String, f64> = checkpoint
            .default_temperature_by_options()
            .into_iter()
            .collect();
        temp_map.extend(temperatures_in(&dir));

        let local_safetensors = dir.join("model.safetensors");
        let local_weights_path = local_safetensors.exists().then_some(local_safetensors);

        let mut cfg = Self {
            checkpoint,
            temperature: 1.0,
            temperature_by_options: temp_map,
            escalate_threshold: 0.5,
            multi_label: false,
            multi_label_threshold: 0.40,
            local_weights_path,
            adapter_path: None,
            model_id_override: None,
            is_custom_model: false,
            cost_weights: BTreeMap::new(),
            hypothesis_template: None,
            chunk_strategy: crate::model::ChunkStrategy::default(),
            probe: None,
            remote: None,
            ensemble: None,
            worker: None,
        };
        if let Some(cal) = crate::engine::model_calibration::load_checkpoint_calibration(checkpoint)
        {
            crate::engine::model_calibration::apply_persisted_calibration(&mut cfg, &cal);
        }
        cfg
    }

    /// Construct a `ClassifierConfig` from a unified `ModelSpec` (supporting custom local
    /// checkpoint directories and/or PEFT adapters, resetting stale zero-shot temperatures).
    pub fn with_model_spec(spec: &crate::model::ModelSpec) -> Self {
        if let Some(remote) = &spec.remote {
            return Self {
                remote: Some(remote.clone()),
                model_id_override: Some(spec.display_model_id()),
                ..Self::with_checkpoint(spec.family)
            };
        }
        if !spec.is_custom_or_adapted() {
            return Self::with_checkpoint(spec.family);
        }

        let active_dir = spec.active_config_dir();
        if let Some(mismatch) = crate::finetune::transform_mismatch(&active_dir) {
            crate::ui::warn(&format!("{}: {mismatch}", active_dir.display()));
        }
        let base_st = spec.base_weights_dir().join("model.safetensors");
        let local_weights_path = Some(base_st);
        // Serve a fine-tuned model the way it was trained: its slicing and its label mode.
        let trained = crate::model::adapter::TrainingManifest::load_opt(&active_dir);

        let mut cfg = Self {
            checkpoint: spec.family,
            temperature: 1.0,
            // Never those of the base checkpoint, which were fitted before the fine-tune.
            temperature_by_options: temperatures_in(&active_dir),
            escalate_threshold: 0.5,
            multi_label: trained.as_ref().is_some_and(|m| {
                m.hyperparameters.get("multi_label") == Some(&serde_json::Value::Bool(true))
            }),
            multi_label_threshold: 0.40,
            local_weights_path,
            adapter_path: spec.adapter_dir.clone(),
            model_id_override: Some(spec.display_model_id()),
            is_custom_model: true,
            cost_weights: BTreeMap::new(),
            hypothesis_template: None,
            chunk_strategy: trained
                .and_then(|m| m.chunking)
                .map(|c| c.strategy)
                .unwrap_or_default(),
            probe: None,
            remote: None,
            ensemble: None,
            worker: None,
        };

        if let Some(cal) = crate::engine::model_calibration::load_model_calibration(spec) {
            crate::engine::model_calibration::apply_persisted_calibration(&mut cfg, &cal);
        }
        cfg
    }

    /// Score the questions of `bundle` with its probes, on text split into windows as it was for
    /// their fit. A file with a single probe does not name the split, so the model's own one stays.
    pub fn use_probes(&mut self, bundle: std::sync::Arc<crate::engine::probe::ProbeBundle>) {
        if bundle.max_len > 0 {
            self.chunk_strategy = bundle.strategy;
        }
        self.probe = Some(bundle);
    }

    /// `worker` scores in place of lemmata's own models. Its probabilities are final, so no
    /// temperature or calibration of another model applies.
    pub fn with_worker(worker: Worker) -> Self {
        let mut cfg = Self::with_checkpoint(Checkpoint::English);
        cfg.temperature = 1.0;
        cfg.temperature_by_options.clear();
        cfg.cost_weights.clear();
        cfg.local_weights_path = None;
        cfg.is_custom_model = true;
        cfg.model_id_override = Some(worker.model_id());
        cfg.worker = Some(std::sync::Arc::new(worker));
        cfg
    }

    /// What names the model when it is not one that lemmata loads: an ensemble's id, the identity
    /// of a model on a server, or the repository and commit of a Python worker's model.
    pub fn external_id(&self) -> Option<String> {
        match (&self.ensemble, &self.remote) {
            (Some(ensemble), _) => Some(ensemble.id()),
            (None, Some(_)) => self.model_id_override.clone(),
            (None, None) => Some(self.worker.as_ref()?.model_id()),
        }
    }

    /// The model that calibrations and reports name: [`Self::external_id`], or the checkpoint's
    /// repository.
    pub fn recorded_model(&self) -> String {
        let external = self.external_id();
        external.unwrap_or_else(|| self.checkpoint.repo_id().to_string())
    }

    /// Reconstruct the `ModelSpec` corresponding to this configuration.
    pub fn model_spec(&self) -> crate::model::ModelSpec {
        let model_dir = if self.is_custom_model {
            self.local_weights_path
                .as_ref()
                .and_then(|p| p.parent().map(std::path::Path::to_path_buf))
                .filter(|d| *d != self.checkpoint.local_dir())
        } else {
            None
        };
        crate::model::ModelSpec {
            family: self.checkpoint,
            model_dir,
            adapter_dir: self.adapter_path.clone(),
            remote: self.remote.clone(),
        }
    }

    /// Whether a server answers, for this model or for a member of the ensemble.
    pub fn asks_server(&self) -> bool {
        let mut members = self.ensemble.iter().flat_map(|e| e.member_classifiers());
        self.remote.is_some() || members.any(|m| m.config().asks_server())
    }

    /// Whether every underlying model runs on a remote server (no local GPU/CPU weights).
    pub fn all_remote(&self) -> bool {
        self.remote.is_some()
            || self.ensemble.as_ref().is_some_and(|e| {
                let members = e.member_classifiers();
                !members.is_empty() && members.iter().all(|m| m.config().all_remote())
            })
    }

    /// Where the model runs, for the header of a report.
    pub fn device(&self) -> String {
        match (&self.remote, &self.worker) {
            (Some(_), _) => "a server".to_string(),
            (None, Some(worker)) => worker.ready().device.clone(),
            (None, None) if self.all_remote() => "a server".to_string(),
            (None, None) => crate::model::native::device_label(),
        }
    }

    pub fn is_custom_or_adapted(&self) -> bool {
        self.is_custom_model || self.adapter_path.is_some()
    }

    pub fn with_temperature(mut self, temp: f64) -> Self {
        self.temperature = temp.max(0.01);
        self.temperature_by_options.clear();
        self
    }
}

impl Default for ClassifierConfig {
    fn default() -> Self {
        Self::with_checkpoint(Checkpoint::English)
    }
}

/// Laya normalized negentropy confidence: `1 - H(p) / ln(k)`.
pub fn confidence_from_probs(probs: &[f64]) -> f64 {
    let k = probs.len();
    if k < 2 {
        return 1.0;
    }
    let ent: f64 = -probs
        .iter()
        .take(k)
        .filter(|&&p| p > 1e-12)
        .map(|&p| p * p.ln())
        .sum::<f64>();
    (1.0 - ent / (k as f64).ln().max(1e-9)).clamp(0.0, 1.0)
}

/// `ln p`, which stands in for the logits that a server does not send: it gives the same answers at
/// every temperature.
fn log_probs(p: &[f64]) -> Vec<f64> {
    p.iter().map(|p| p.max(1e-9).ln()).collect()
}

/// A server's answers as scores, in the order of the questions.
fn remote_scores(reply: &RemoteReply) -> Vec<Option<crate::model::native::Scored>> {
    let mut input_tokens = reply.input_tokens;
    let answers = reply.probabilities.values();
    answers
        .map(|p| {
            Some(crate::model::native::Scored {
                logits: log_probs(p),
                input_tokens: std::mem::take(&mut input_tokens),
                evidence: Vec::new(),
            })
        })
        .collect()
}

/// An item's answer with its id, which an error names too.
fn named(item: &DataItem, result: Result<DecisionResult>) -> Result<(String, DecisionResult)> {
    let result = result.with_context(|| format!("Item '{}'", item.id))?;
    Ok((item.id.clone(), result))
}

/// What `classify` settles about one item before scoring it.
struct Plan {
    state_text: String,
    active_ckpt: Checkpoint,
    dir: std::path::PathBuf,
    native: bool,
    /// Each question's options (shared across all items of a batch).
    options: Arc<Vec<Vec<String>>>,
    /// Questions the native model scores in one batch: the unprobed ones, and the probed ones
    /// whose probe reads their zero-shot logits.
    batch_index: Arc<Vec<usize>>,
}

/// The classifier runner for Laya System 1 decision models.
#[derive(Debug)]
pub struct LayaClassifier {
    config: ClassifierConfig,
}

impl LayaClassifier {
    pub fn new(config: ClassifierConfig) -> Self {
        Self { config }
    }

    pub fn with_checkpoint(checkpoint: Checkpoint) -> Self {
        Self::new(ClassifierConfig::with_checkpoint(checkpoint))
    }

    pub fn with_model_spec(spec: &crate::model::ModelSpec) -> Self {
        Self::new(ClassifierConfig::with_model_spec(spec))
    }

    pub fn with_auto_best() -> Self {
        Self::with_checkpoint(Checkpoint::AutoRoute)
    }

    pub fn with_temperature(mut self, temp: f64) -> Self {
        self.config = self.config.with_temperature(temp);
        self
    }

    pub fn with_hypothesis_template(mut self, tpl: impl Into<String>) -> Self {
        self.config.hypothesis_template = Some(tpl.into());
        self
    }

    pub fn with_chunk_strategy(mut self, strategy: crate::model::ChunkStrategy) -> Self {
        self.config.chunk_strategy = strategy;
        self
    }

    pub fn config(&self) -> &ClassifierConfig {
        &self.config
    }

    /// Resolve effective checkpoint for an input state (handles `Checkpoint::AutoRoute`).
    pub fn resolve_checkpoint(&self, state_text: &str) -> (Checkpoint, &'static str) {
        if self.config.checkpoint == Checkpoint::AutoRoute {
            Self::laya_route(state_text)
        } else {
            (self.config.checkpoint, "configured")
        }
    }

    /// Script-aware route across the three Laya checkpoints only.
    fn laya_route(state_text: &str) -> (Checkpoint, &'static str) {
        let (ckpt, reason) = Checkpoint::detect_script_route(state_text);
        if ckpt == Checkpoint::English {
            let trimmed = state_text.trim_start();
            if trimmed.starts_with('{')
                || estimate_tokens(state_text) > Checkpoint::English.context_window()
            {
                return (Checkpoint::TypedDecisions, "long_or_structured");
            }
        }
        (ckpt, reason)
    }

    /// Resolve effective checkpoint using full capability, context-window, and label-cardinality meta-routing.
    pub fn resolve_checkpoint_for_questions(
        &self,
        state_text: &str,
        questions: &BTreeMap<String, Question>,
    ) -> (Checkpoint, &'static str) {
        if self.config.checkpoint == Checkpoint::AutoRoute {
            Self::route_auto(state_text, questions)
        } else {
            (self.config.checkpoint, "configured")
        }
    }

    /// The meta-router's pick, moved to an installed checkpoint when real weights are in use.
    fn route_auto(
        state_text: &str,
        questions: &BTreeMap<String, Question>,
    ) -> (Checkpoint, &'static str) {
        use crate::model::native::{Backend, backend, native_available};
        let dec = crate::model::route_auto_best(state_text, questions);
        if backend() == Backend::Mock {
            return (dec.selected, dec.reason);
        }
        // The meta-router sends long text to ModernBERT-zeroshot and EuroBERT for their 8k windows.
        // Natively, the ModernBERT fine-tune was trained at 512 tokens, lemmata caps EuroBERT at 2048,
        // and EuroBERT is a base model without a classifier, so lemmata does not follow those rules.
        let long_context_pick = matches!(
            dec.selected,
            Checkpoint::ModernBertZeroShot | Checkpoint::EuroBert
        );
        // Above 20 options, each Laya option gets fewer than 10 of the head's 192 tokens. On
        // Banking77 (77 labels) Laya scored 32-37% and the NLI models 68-73%, best first below.
        if dec.max_label_cardinality > HIGH_CARDINALITY
            && let Some(&nli) = [
                Checkpoint::ModernBertNli,
                Checkpoint::DebertaV3ZeroShot,
                Checkpoint::ModernBertZeroShot,
            ]
            .iter()
            .find(|&&c| native_available(c))
        {
            return (nli, "high_cardinality_nli");
        }
        if !long_context_pick && native_available(dec.selected) {
            return (dec.selected, dec.reason);
        }
        let (laya, reason) = Self::laya_route(state_text);
        if native_available(laya) {
            return (laya, reason);
        }
        match Checkpoint::laya_checkpoints()
            .iter()
            .find(|&&c| native_available(c))
        {
            Some(&installed) => (installed, "installed_fallback"),
            // Nothing is installed: `auto` simulates the pick, `native` reports the missing weights.
            None => (laya, reason),
        }
    }

    /// Directory with the weights for `ckpt`: `local_weights_path` for the configured checkpoint.
    fn weights_dir(&self, ckpt: Checkpoint) -> std::path::PathBuf {
        match &self.config.local_weights_path {
            Some(path) if ckpt == self.config.checkpoint => path
                .parent()
                .map(std::path::Path::to_path_buf)
                .unwrap_or_else(|| ckpt.local_dir()),
            _ => ckpt.local_dir(),
        }
    }

    /// Active PEFT adapter directory for `ckpt`, if configured.
    fn adapter_dir(&self, ckpt: Checkpoint) -> Option<&std::path::Path> {
        self.config
            .adapter_path
            .as_deref()
            .filter(|_| ckpt == self.config.checkpoint)
    }

    /// Perform inference for a single question on state text.
    pub fn classify_single(&self, state_text: &str, question: &Question) -> Result<DecisionAnswer> {
        let mut map = BTreeMap::new();
        map.insert("single".to_string(), question.clone());
        let state_val = serde_json::Value::String(state_text.to_string());
        let mut res = self.classify(&state_val, &map)?;
        res.answers
            .remove("single")
            .ok_or_else(|| anyhow::anyhow!("Failed to extract decision answer"))
    }

    /// The Python worker that scores in place of lemmata's own models, if any.
    fn worker(&self) -> Result<Option<&Worker>> {
        let c = &self.config;
        let Some(worker) = c.worker.as_deref() else {
            return Ok(None);
        };
        if c.multi_label
            || c.temperature != 1.0
            || !c.temperature_by_options.is_empty()
            || !c.cost_weights.is_empty()
            || c.hypothesis_template.is_some()
            || c.chunk_strategy != crate::model::ChunkStrategy::default()
            || crate::model::native::max_len_override().is_some()
            || c.probe.is_some()
        {
            bail!(
                "{} reads the whole input and gives its own final probabilities, so --multi-label, --temperature, --config, --hypothesis-template, --chunk-strategy, --max-len, and --probe cannot apply to it. Leave them out.",
                worker.model_id()
            );
        }
        Ok(Some(worker))
    }

    /// Perform a single forward pass over all questions for a given state input.
    pub fn classify(
        &self,
        state: &serde_json::Value,
        questions: &BTreeMap<String, Question>,
    ) -> Result<DecisionResult> {
        if let Some(ensemble) = &self.config.ensemble {
            return ensemble.classify(state, questions);
        }
        if let Some(worker) = self.worker()? {
            return Ok(worker.decide([state], questions)?.remove(0)?);
        }
        self.classify_with_units(state, &[], questions)
    }

    /// [`Self::classify`] for a state whose evidence `units` (trajectory turns) the answers'
    /// evidence names.
    fn classify_with_units(
        &self,
        state: &serde_json::Value,
        units: &[EvidenceUnit],
        questions: &BTreeMap<String, Question>,
    ) -> Result<DecisionResult> {
        if self.config.remote.is_some() {
            let mut item = DataItem::new("text", state.clone(), "");
            item.evidence_units = units.to_vec();
            let (_, result) = self.classify_each(&[item], questions)?.remove(0)?;
            return Ok(result);
        }
        let plan = self.plan(state, questions)?;
        let start = Instant::now();
        let batched = self
            .score_plans(std::slice::from_ref(&plan), questions)?
            .remove(0);
        self.finish(&plan, units, questions, batched, start)
    }

    /// Everything `classify` settles before scoring: the checkpoint (its weights loaded), each
    /// question's options, and which questions the native model scores in one batch.
    fn plan(
        &self,
        state: &serde_json::Value,
        questions: &BTreeMap<String, Question>,
    ) -> Result<Plan> {
        if questions.is_empty() {
            bail!("No questions provided for classification");
        }

        let state_text = crate::datasource::DataItem::state_to_text(state);

        let blank = |v: &serde_json::Value| match v {
            serde_json::Value::String(s) => s.trim().is_empty(),
            serde_json::Value::Null => true,
            _ => false,
        };
        let empty = match state {
            serde_json::Value::Object(map) => map.values().all(blank),
            other => blank(other),
        };
        if empty {
            static WARNED_EMPTY: std::sync::Once = std::sync::Once::new();
            WARNED_EMPTY.call_once(|| {
                crate::ui::warn(
                    "An input text is empty. Its decisions reflect the model's prior, not the input.",
                )
            });
        }
        let (active_ckpt, _) = self.resolve_checkpoint_for_questions(&state_text, questions);
        // Load the weights before the clock starts, so latency_ms measures inference only.
        let dir = self.weights_dir(active_ckpt);
        let adir = self.adapter_dir(active_ckpt);
        let native = crate::model::native::uses_native(active_ckpt, &dir);
        if native && self.config.remote.is_none() {
            crate::model::native::shared_with_adapter(active_ckpt, &dir, adir)?;
        }
        // Native models score every question in one call (Laya batches them in one forward pass).
        // A probed question gets its scores from its probe, so the batch leaves it out unless the
        // probe reads its zero-shot logits.
        let batch_index: Vec<usize> = questions
            .keys()
            .enumerate()
            .filter(|(_, qid)| self.probe_for(qid).is_none_or(|p| p.uses_zero_shot()))
            .map(|(i, _)| i)
            .collect();
        Ok(Plan {
            state_text: state_text.into_owned(),
            active_ckpt,
            dir,
            native,
            options: Arc::new(questions.values().map(Question::render_options).collect()),
            batch_index: Arc::new(batch_index),
        })
    }

    /// Lightweight per-item plan reusing batch-level `options`, `batch_index`, and an already-loaded
    /// checkpoint set so 100k-row batches avoid per-item option rendering and model-cache locking.
    fn plan_shared(
        &self,
        state: &serde_json::Value,
        questions: &BTreeMap<String, Question>,
        options: &Arc<Vec<Vec<String>>>,
        batch_index: &Arc<Vec<usize>>,
        loaded_ckpts: &mut HashSet<Checkpoint>,
    ) -> Result<Plan> {
        let state_text = crate::datasource::DataItem::state_to_text(state);
        let blank = |v: &serde_json::Value| match v {
            serde_json::Value::String(s) => s.trim().is_empty(),
            serde_json::Value::Null => true,
            _ => false,
        };
        let empty = match state {
            serde_json::Value::Object(map) => map.values().all(blank),
            other => blank(other),
        };
        if empty {
            static WARNED_EMPTY: std::sync::Once = std::sync::Once::new();
            WARNED_EMPTY.call_once(|| {
                crate::ui::warn(
                    "An input text is empty. Its decisions reflect the model's prior, not the input.",
                )
            });
        }
        let (active_ckpt, _) = self.resolve_checkpoint_for_questions(&state_text, questions);
        let dir = self.weights_dir(active_ckpt);
        let adir = self.adapter_dir(active_ckpt);
        let native = crate::model::native::uses_native(active_ckpt, &dir);
        if native && self.config.remote.is_none() && loaded_ckpts.insert(active_ckpt) {
            crate::model::native::shared_with_adapter(active_ckpt, &dir, adir)?;
        }
        Ok(Plan {
            state_text: state_text.into_owned(),
            active_ckpt,
            dir,
            native,
            options: options.clone(),
            batch_index: batch_index.clone(),
        })
    }

    fn progress_label(&self) -> String {
        let raw = self.model_label(self.config.checkpoint);
        let short = raw.rsplit('/').next().unwrap_or(raw);
        format!("Scoring {short}")
    }

    /// Raw scores for the batched questions of every plan: one `score_batch_bounded` call per
    /// checkpoint, so a GPU scores all the plans' questions together.
    fn score_plans(
        &self,
        plans: &[Plan],
        questions: &BTreeMap<String, Question>,
    ) -> Result<Vec<Vec<Option<crate::model::native::Scored>>>> {
        self.score_plans_bounded(plans, questions, usize::MAX, true, None)
    }

    fn effective_temperature(
        &self,
        q: &Question,
        k: usize,
        active_ckpt: Checkpoint,
        probe: Option<&crate::engine::probe::Probe>,
    ) -> f64 {
        if let Some(p) = probe {
            return p.temperature;
        }
        let temp_key = self.get_temperature_bucket(q.qtype, k);
        let qtype_idx = match q.qtype {
            QuestionType::Choice => 0,
            QuestionType::Score => 1,
            QuestionType::Noul => 2,
        };
        let has_explicit_temp = (self.config.temperature - 1.0).abs() > 1e-6;
        let fallback_temp = if has_explicit_temp || self.config.is_custom_or_adapted() {
            self.config.temperature
        } else {
            active_ckpt.default_temperatures()[qtype_idx]
        };
        if self.config.checkpoint == Checkpoint::AutoRoute
            && active_ckpt == Checkpoint::Multilingual
            && !has_explicit_temp
        {
            active_ckpt.default_temperatures()[qtype_idx]
        } else if let Some(&bucket_temp) = self.config.temperature_by_options.get(&temp_key) {
            let is_default_bucket = self
                .config
                .checkpoint
                .default_temperature_by_options()
                .get(&temp_key)
                .is_some_and(|&def_t| (bucket_temp - def_t).abs() <= 1e-6);
            if has_explicit_temp && is_default_bucket {
                self.config.temperature
            } else {
                // Fitted bucket temperatures outside this range (e.g. upstream choice:11+ = 0.10) make
                // the model far more confident than it is. The upstream loader clamps the same way.
                bucket_temp.clamp(
                    crate::engine::calibrate::MIN_TEMPERATURE,
                    crate::engine::calibrate::MAX_TEMPERATURE,
                )
            }
        } else {
            fallback_temp
        }
    }

    fn score_plans_bounded(
        &self,
        plans: &[Plan],
        questions: &BTreeMap<String, Question>,
        max_batch: usize,
        allow_two_stage_tf32: bool,
        on_req_progress: Option<&(dyn Fn(usize) + Sync)>,
    ) -> Result<Vec<Vec<Option<crate::model::native::Scored>>>> {
        let all: Vec<&Question> = questions.values().collect();
        let ids: Vec<&str> = questions.keys().map(String::as_str).collect();
        let mut out: Vec<Vec<Option<crate::model::native::Scored>>> = plans
            .iter()
            .map(|_| (0..all.len()).map(|_| None).collect())
            .collect();
        let mut ckpts: Vec<Checkpoint> = Vec::new();
        for p in plans.iter().filter(|p| p.native) {
            if !ckpts.contains(&p.active_ckpt) {
                ckpts.push(p.active_ckpt);
            }
        }
        let allow_two_stage =
            allow_two_stage_tf32 && plans.len() > 1 && self.config.cost_weights.is_empty();
        for ckpt in ckpts {
            let mut slots = Vec::new();
            let mut reqs = Vec::new();
            let mut temps = Vec::new();
            for (pi, p) in plans.iter().enumerate() {
                if !p.native || p.active_ckpt != ckpt {
                    continue;
                }
                for &i in p.batch_index.iter() {
                    slots.push((pi, i));
                    let k = p.options[i].len().max(2);
                    // Probed questions consume raw rounded logits, so always keep them strict F32.
                    let temp = if allow_two_stage && self.probe_for(ids[i]).is_none() {
                        self.effective_temperature(all[i], k, ckpt, None)
                    } else {
                        0.0
                    };
                    temps.push(temp);
                    reqs.push(crate::model::native::ScoreRequest {
                        state: &p.state_text,
                        question: all[i],
                        question_id: Some(ids[i]),
                        options: &p.options[i],
                        strategy: self.config.chunk_strategy,
                        hypothesis_template: self.config.hypothesis_template.as_deref(),
                        multi_label: self.config.multi_label,
                    });
                }
            }
            let model = crate::model::native::shared_with_adapter(
                ckpt,
                &self.weights_dir(ckpt),
                self.adapter_dir(ckpt),
            )?;
            let temp_opt = allow_two_stage.then_some(temps.as_slice());
            for ((pi, i), scored) in
                slots
                    .into_iter()
                    .zip(model.score_batch_bounded_with_progress(
                        &reqs,
                        max_batch,
                        temp_opt,
                        on_req_progress,
                    )?)
            {
                out[pi][i] = Some(scored);
            }
        }
        Ok(out)
    }

    /// Temperature, probabilities, and answers for one planned item, whose state text `units`
    /// divide. `latency_ms` runs from `start`.
    fn finish(
        &self,
        plan: &Plan,
        units: &[EvidenceUnit],
        questions: &BTreeMap<String, Question>,
        mut batched: Vec<Option<crate::model::native::Scored>>,
        start: Instant,
    ) -> Result<DecisionResult> {
        let (state_text, active_ckpt, dir, native) =
            (&plan.state_text, plan.active_ckpt, &plan.dir, plan.native);
        let mut total_tokens = 0;
        let mut answers = BTreeMap::new();
        // The text's embedding, computed once for all its probes.
        let mut embedding = None;

        for (i, (qid, q)) in questions.iter().enumerate() {
            let options = &plan.options[i];
            let k = options.len().max(2);

            let head_budget = active_ckpt.head_budget();
            let est_option_tokens = options.iter().map(|o| estimate_tokens(o)).sum::<usize>();

            // Only Laya has a head budget. NLI and masked-LM models score each option on its own.
            let laya = Checkpoint::laya_checkpoints().contains(&active_ckpt);
            if laya && est_option_tokens > head_budget {
                let warn_set = WARNED_HEAD_BUDGET.get_or_init(|| Mutex::new(HashSet::new()));
                if let Ok(mut guard) = warn_set.lock()
                    && guard.insert(format!(
                        "{}:{}:{}",
                        active_ckpt.repo_id(),
                        qid,
                        est_option_tokens
                    ))
                    // A fine-tune may have been trained with a larger budget.
                    && est_option_tokens
                        > crate::model::TrainingManifest::load_opt(
                            &self.config.model_spec().active_config_dir(),
                        )
                        .and_then(|m| m.base_model.head_max_len)
                        .unwrap_or(0)
                {
                    crate::ui::warn(&format!(
                        "Question '{}' options (~{} tokens) exceed the Laya head budget ({} tokens). lemmata scores them in rounds, which is slower. `route` sends questions with more than 20 options to an NLI model.",
                        qid, est_option_tokens, head_budget
                    ));
                }
            }

            // Raw logits for the options, pooled across windows for the sliding-window strategy
            let probe = self.probe_for(qid);
            let scored = match (probe, batched[i].take()) {
                (Some(p), zero_shot) => {
                    let ctx = (state_text.as_str(), active_ckpt, native, dir.as_path());
                    self.probe_scores(p, q, ctx, zero_shot, &mut embedding)?
                }
                (None, Some(scored)) => scored,
                (None, None) => {
                    self.score_options(state_text, q, Some(qid), options, active_ckpt, true)?
                }
            };
            let scored = self.numbers(scored, active_ckpt)?;
            total_tokens += scored.input_tokens;
            let evidence = crate::model::chunking::top_evidence(scored.evidence, state_text, units);
            let raw_logits = scored.logits;
            // A server sends no logits, and an energy score of `ln p` would always be 0.
            let logits_out = self.config.remote.is_none().then(|| {
                raw_logits
                    .iter()
                    .map(|z| (z * 10000.0).round() / 10000.0)
                    .collect()
            });

            // Temperature scaling per Laya RLCD calibration (probes carry their own temperature).
            let temp = self.effective_temperature(q, k, active_ckpt, probe);
            let scaled_logits: Vec<f64> = raw_logits.iter().map(|&z| z / temp.max(0.01)).collect();

            // Softmax
            let max_logit = scaled_logits
                .iter()
                .cloned()
                .fold(f64::NEG_INFINITY, f64::max);
            let exp_sum: f64 = scaled_logits.iter().map(|&z| (z - max_logit).exp()).sum();
            let probs: Vec<f64> = scaled_logits
                .iter()
                .map(|&z| (z - max_logit).exp() / exp_sum)
                .collect();

            // Normalized entropy & blended negentropy confidence
            let negentropy = confidence_from_probs(&probs);
            let entropy = (1.0 - negentropy).clamp(0.0, 1.0);
            let p_max = probs.iter().cloned().fold(0.0, f64::max);
            let margin_conf = if k > 1 {
                (p_max - (1.0 - p_max) / (k as f64 - 1.0)).max(0.0)
            } else {
                p_max
            };
            let confidence = (((0.25 * negentropy + 0.75 * margin_conf).clamp(0.0, 1.0)) * 10000.0)
                .round()
                / 10000.0;

            // Escalation signal from normalized entropy. lemmata does not read Laya's act/escalate head:
            // upstream reports that head carries no usable signal, and confidence gating works better.
            let act_probability = (0.05 + 0.9 * entropy).clamp(0.0, 1.0);

            let mut prob_map = BTreeMap::new();
            match q.qtype {
                QuestionType::Choice => {
                    let keys: Vec<String> = if let Some(serde_json::Value::Object(map)) =
                        &q.criteria
                    {
                        map.keys().cloned().collect()
                    } else if let Some(serde_json::Value::Array(arr)) = &q.criteria {
                        arr.iter()
                            .filter_map(|v| {
                                v.as_str()
                                    .map(|s| s.split(':').next().unwrap_or(s).trim().to_string())
                            })
                            .collect()
                    } else {
                        options
                            .iter()
                            .map(|s| s.split(':').next().unwrap_or(s).trim().to_string())
                            .collect()
                    };

                    if self.config.multi_label {
                        // Independent sigmoid scoring per option: p_i = 1 / (1 + exp(-z_i))
                        let mut selected = Vec::new();
                        let mut best_idx = 0;
                        let mut best_sig = -1.0;
                        for (i, (&z, key)) in scaled_logits.iter().zip(keys.iter()).enumerate() {
                            let sig = 1.0 / (1.0 + (-z).exp());
                            prob_map.insert(key.clone(), (sig * 10000.0).round() / 10000.0);
                            if sig >= self.config.multi_label_threshold {
                                selected.push(key.clone());
                            }
                            if sig > best_sig {
                                best_sig = sig;
                                best_idx = i;
                            }
                        }
                        if selected.is_empty()
                            && let Some(lbl) = keys.get(best_idx)
                        {
                            selected.push(lbl.clone());
                        }
                        let primary = selected.first().cloned();
                        answers.insert(
                            qid.clone(),
                            DecisionAnswer {
                                qtype: QuestionType::Choice,
                                choice: primary,
                                selected_labels: Some(selected),
                                score: None,
                                noul: None,
                                confidence,
                                probabilities: prob_map,
                                logits: logits_out.clone(),
                                evidence,
                                act_probability: Some(
                                    (act_probability * 10000.0).round() / 10000.0,
                                ),
                                ..Default::default()
                            },
                        );
                    } else {
                        let mut best_idx = 0;
                        let mut best_p = -1.0;
                        for (i, (&p, key)) in probs.iter().zip(keys.iter()).enumerate() {
                            prob_map.insert(key.clone(), (p * 10000.0).round() / 10000.0);
                            let w = self
                                .config
                                .cost_weights
                                .get(&key.to_lowercase())
                                .or_else(|| self.config.cost_weights.get(key))
                                .copied()
                                .unwrap_or(1.0);
                            if p * w > best_p {
                                best_p = p * w;
                                best_idx = i;
                            }
                        }

                        let chosen_label = keys
                            .get(best_idx)
                            .cloned()
                            .unwrap_or_else(|| "unknown".into());
                        answers.insert(
                            qid.clone(),
                            DecisionAnswer {
                                qtype: QuestionType::Choice,
                                choice: Some(chosen_label),
                                selected_labels: None,
                                score: None,
                                noul: None,
                                confidence,
                                probabilities: prob_map,
                                logits: logits_out.clone(),
                                evidence,
                                act_probability: Some(
                                    (act_probability * 10000.0).round() / 10000.0,
                                ),
                                ..Default::default()
                            },
                        );
                    }
                }
                QuestionType::Score => {
                    let mut weighted_score = 0.0;
                    for (i, &p) in probs.iter().enumerate() {
                        weighted_score += i as f64 * p;
                        prob_map.insert(i.to_string(), (p * 10000.0).round() / 10000.0);
                    }
                    answers.insert(
                        qid.clone(),
                        DecisionAnswer {
                            qtype: QuestionType::Score,
                            choice: None,
                            selected_labels: None,
                            score: Some((weighted_score * 10000.0).round() / 10000.0),
                            noul: None,
                            confidence,
                            probabilities: prob_map,
                            logits: logits_out.clone(),
                            evidence,
                            act_probability: Some((act_probability * 10000.0).round() / 10000.0),
                            ..Default::default()
                        },
                    );
                }
                QuestionType::Noul => {
                    let raw_p_true = probs.get(1).copied().unwrap_or(0.5);
                    let w_true = self
                        .config
                        .cost_weights
                        .get("true")
                        .or_else(|| self.config.cost_weights.get(qid))
                        .copied()
                        .unwrap_or(1.0);
                    let w_false = self
                        .config
                        .cost_weights
                        .get("false")
                        .copied()
                        .unwrap_or(1.0);
                    let denom = (w_true * raw_p_true + w_false * (1.0 - raw_p_true)).max(1e-12);
                    let p_true = (w_true * raw_p_true / denom).clamp(0.0, 1.0);
                    prob_map.insert("false".into(), ((1.0 - p_true) * 10000.0).round() / 10000.0);
                    prob_map.insert("true".into(), (p_true * 10000.0).round() / 10000.0);

                    answers.insert(
                        qid.clone(),
                        DecisionAnswer {
                            qtype: QuestionType::Noul,
                            choice: None,
                            selected_labels: None,
                            score: None,
                            noul: Some((p_true * 10000.0).round() / 10000.0),
                            confidence,
                            probabilities: prob_map,
                            logits: logits_out.clone(),
                            evidence,
                            act_probability: Some((act_probability * 10000.0).round() / 10000.0),
                            ..Default::default()
                        },
                    );
                }
            }
            if let Some(answer) = answers.get_mut(qid) {
                q.note_abstention(answer);
            }
        }

        let elapsed = start.elapsed();
        let latency_ms = elapsed.as_secs_f64() * 1000.0;

        // Label simulated results so they cannot pass for model output in logs or audit receipts.
        let base_label = self.model_label(active_ckpt);
        let model = if native {
            base_label.to_string()
        } else {
            format!("mock:{base_label}")
        };
        Ok(DecisionResult {
            model,
            answers,
            input_tokens: total_tokens,
            latency_ms: (latency_ms * 100.0).round() / 100.0,
        })
    }

    /// The model that an answer of `ckpt` names.
    fn model_label(&self, ckpt: Checkpoint) -> &str {
        let given = self.config.model_id_override.as_deref();
        given
            .filter(|_| ckpt == self.config.checkpoint)
            .unwrap_or_else(|| ckpt.repo_id())
    }

    /// The scores that `ckpt` gave, or an error when one of them is not a number, as damaged
    /// weights and wrong values in config.json give. An answer would still come out of them.
    fn numbers(
        &self,
        scored: crate::model::native::Scored,
        ckpt: Checkpoint,
    ) -> Result<crate::model::native::Scored> {
        if !scored.logits.iter().all(|z| z.is_finite()) {
            bail!(
                "{} computed a score that is not a number, so there is no answer. Its weights or its config.json are damaged: download it again, or train it again.",
                self.model_label(ckpt)
            );
        }
        Ok(scored)
    }

    /// Classify a collection of DataItems: in parallel on the CPU, and in batches of
    /// `--gpu-batch` items on a GPU.
    pub fn classify_batch(
        &self,
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
    ) -> Result<Vec<(String, DecisionResult)>> {
        self.classify_each(items, questions)?.into_iter().collect()
    }

    /// Like [`Self::classify_batch`], pinning GPU scoring to strict IEEE-754 F32 so stored raw
    /// logits can be safely post-hoc recalibrated at arbitrary temperatures.
    pub(crate) fn classify_batch_exact(
        &self,
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
    ) -> Result<Vec<(String, DecisionResult)>> {
        self.classify_each_with_precision(items, questions, false)?
            .into_iter()
            .collect()
    }

    /// [`Self::classify_batch`] with one result per item, so one without an answer does not take
    /// the others' answers away. An ensemble answers every item, or none.
    pub fn classify_each(
        &self,
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
    ) -> Result<Vec<Result<(String, DecisionResult)>>> {
        self.classify_each_with_precision(items, questions, true)
    }

    fn classify_each_with_precision(
        &self,
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
        allow_two_stage_tf32: bool,
    ) -> Result<Vec<Result<(String, DecisionResult)>>> {
        if let Some(ensemble) = &self.config.ensemble {
            let results = ensemble.classify_batch(items, questions)?;
            return Ok(results.into_iter().map(Ok).collect());
        }
        if let Some(worker) = self.worker()? {
            let decisions = worker.decide(items.iter().map(|item| &item.state), questions)?;
            let results = items.iter().zip(decisions);
            let results = results.map(|(item, d)| named(item, d.map_err(Into::into)));
            return Ok(results.collect());
        }
        let Some(remote) = &self.config.remote else {
            let size = crate::model::native::batch_size();
            if crate::model::native::runs_on_gpu() && size > 1 {
                return self.classify_in_batches_with_precision(
                    items,
                    questions,
                    size,
                    allow_two_stage_tf32,
                );
            }
            // This loads the model. One that does not load stops here, and not once per item.
            if let Some(first) = items.first() {
                self.plan(&first.state, questions)?;
            }
            let progress = ScoringProgress::stderr(items.len(), &self.progress_label());
            let out = crate::model::native::map_items(items, |item| {
                let units = &item.evidence_units;
                let res = named(
                    item,
                    self.classify_with_units(&item.state, units, questions),
                );
                progress.inc(1);
                res
            });
            progress.finish();
            return Ok(out);
        };
        if self.config.multi_label && questions.values().any(|q| q.qtype == QuestionType::Choice) {
            bail!(
                "--multi-label scores each option on its own, and a server divides 1 between them. Ask one noul question per label instead."
            );
        }
        if self.config.probe.is_some() {
            bail!("A probe reads the embeddings of a local model, and {remote} is on a server.");
        }
        if self.config.hypothesis_template.is_some()
            || self.config.chunk_strategy != crate::model::ChunkStrategy::default()
        {
            bail!(
                "{remote} is on a server, which words and cuts the input itself, so --hypothesis-template and --chunk-strategy cannot apply to it. Leave them out."
            );
        }
        let plans = items
            .iter()
            .map(|item| self.plan(&item.state, questions))
            .collect::<Result<Vec<_>>>()?;
        let texts: Vec<String> = plans.iter().map(|p| p.state_text.clone()).collect();
        let replies = crate::model::remote::shared(remote)?.ask_batch(&texts, questions);

        static CUT: std::sync::Once = std::sync::Once::new();
        if replies.iter().flatten().any(|reply| reply.truncated) {
            CUT.call_once(|| crate::ui::warn("The server cut a text to fit its model."));
        }
        let results = items.iter().zip(&plans).zip(replies);
        Ok(results
            .map(|((item, plan), reply)| {
                let reply = reply.with_context(|| format!("Item '{}'", item.id))?;
                let start = Instant::now()
                    .checked_sub(reply.latency)
                    .unwrap_or_else(Instant::now);
                let scored = remote_scores(&reply);
                let mut result =
                    self.finish(plan, &item.evidence_units, questions, scored, start)?;
                for (id, &abstains) in &reply.abstained {
                    if let Some(answer) = result.answers.get_mut(id) {
                        answer.abstained = Some(abstains || answer.abstained == Some(true));
                        if abstains {
                            // Its best guess goes to a person.
                            answer.act_probability = Some(1.0);
                        }
                    }
                }
                Ok((item.id.clone(), result))
            })
            .collect())
    }

    /// Classify `items` on a GPU in length-sorted mega-batches whose forward passes each hold at
    /// most `size` items' sequences per checkpoint. Each item's `latency_ms` is its share of its
    /// mega-batch's time.
    pub fn classify_in_batches(
        &self,
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
        size: usize,
    ) -> Result<Vec<Result<(String, DecisionResult)>>> {
        self.classify_in_batches_with_precision(items, questions, size, true)
    }

    fn classify_in_batches_with_precision(
        &self,
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
        size: usize,
        allow_two_stage_tf32: bool,
    ) -> Result<Vec<Result<(String, DecisionResult)>>> {
        if questions.is_empty() {
            bail!("No questions provided for classification");
        }
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let size = size.max(1);
        // Sort across a wider mega-batch so sequences in each pass have nearly identical lengths
        // (eliminating padding waste and skipping padded attention masks), while bounding each
        // pass to `size` items' sequences.
        let mega = (size.saturating_mul(256)).clamp(size, 8192);
        let q_count = questions.len().max(1);
        let max_pass_seqs = size.saturating_mul(q_count);
        let shared_options = Arc::new(
            questions
                .values()
                .map(Question::render_options)
                .collect::<Vec<_>>(),
        );
        let shared_batch_index = Arc::new(
            questions
                .keys()
                .enumerate()
                .filter(|(_, qid)| self.probe_for(qid).is_none_or(|p| p.uses_zero_shot()))
                .map(|(i, _)| i)
                .collect::<Vec<_>>(),
        );
        let reqs_per_item = shared_batch_index.len().max(1);
        let mut loaded_ckpts = HashSet::new();
        let progress = ScoringProgress::stderr(items.len(), &self.progress_label());
        let mut out = Vec::with_capacity(items.len());
        let mut completed_items = 0usize;
        for chunk in items.chunks(mega) {
            let plans = chunk
                .iter()
                .map(|item| {
                    self.plan_shared(
                        &item.state,
                        questions,
                        &shared_options,
                        &shared_batch_index,
                        &mut loaded_ckpts,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            let t0 = Instant::now();
            let req_counter = AtomicUsize::new(0);
            let on_req = |delta_reqs: usize| {
                let total_reqs = req_counter.fetch_add(delta_reqs, Ordering::Relaxed) + delta_reqs;
                let chunk_items = (total_reqs / reqs_per_item).min(chunk.len());
                progress.set_position((completed_items + chunk_items) as u64);
            };
            let progress_cb: Option<&(dyn Fn(usize) + Sync)> = progress
                .is_visible()
                .then_some(&on_req as &(dyn Fn(usize) + Sync));
            let scores = self.score_plans_bounded(
                &plans,
                questions,
                max_pass_seqs,
                allow_two_stage_tf32,
                progress_cb,
            )?;
            // Each item's latency is its share of the batch, so latencies still add up to the run.
            let share = t0.elapsed() / chunk.len() as u32;
            for ((item, plan), batched) in chunk.iter().zip(&plans).zip(scores) {
                let start = Instant::now()
                    .checked_sub(share)
                    .unwrap_or_else(Instant::now);
                let units = &item.evidence_units;
                let result = self.finish(plan, units, questions, batched, start);
                out.push(named(item, result));
            }
            completed_items += chunk.len();
            progress.set_position(completed_items as u64);
        }
        progress.finish();
        Ok(out)
    }

    /// The probe that scores question `qid`, if any.
    fn probe_for(&self, qid: &str) -> Option<&crate::engine::probe::Probe> {
        self.config.probe.as_ref()?.probes.get(qid)
    }

    /// Logits for a probed question: the probe applied to the encoder's embedding of the text.
    /// `ctx` is the text, its checkpoint, whether it runs natively, and the weights' directory.
    /// `zero_shot` holds the question's batched zero-shot scores when the plan batched them, and
    /// `embedding` caches the text's embedding across the item's probes.
    fn probe_scores(
        &self,
        probe: &crate::engine::probe::Probe,
        q: &Question,
        ctx: (&str, Checkpoint, bool, &std::path::Path),
        zero_shot: Option<crate::model::native::Scored>,
        embedding: &mut Option<Vec<f32>>,
    ) -> Result<crate::model::native::Scored> {
        let (state_text, ckpt, native, dir) = ctx;
        if !native {
            bail!("A probe needs the real weights of {ckpt}, but this run uses the mock.");
        }
        if probe.checkpoint != ckpt {
            bail!(
                "The probe for '{}' was fitted on {}, but this question runs on {ckpt}. Classify with -c {}.",
                probe.question_id,
                probe.checkpoint,
                probe.checkpoint.short_name()
            );
        }
        if probe.qtype != q.qtype || probe.labels != crate::engine::probe::probe_labels(q) {
            bail!(
                "The probe for '{}' scores a {:?} question with labels {:?}, which do not match the schema.",
                probe.question_id,
                probe.qtype,
                probe.labels
            );
        }
        if self.config.multi_label && q.qtype == QuestionType::Choice {
            bail!(
                "The probe for '{}' scores one label per item, and this run is multi-label. Probes fit single-label questions.",
                probe.question_id
            );
        }
        if let Some(expected_fp) = &probe.model_fingerprint {
            let spec = self.config.model_spec();
            // Hashes the adapter file, so once per process and not per item, as weights load once.
            static SAME_MODEL: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());
            let key = format!("{expected_fp}|{spec:?}");
            if !SAME_MODEL.lock().is_ok_and(|seen| seen.contains(&key)) {
                let same = spec.is_recorded_as(expected_fp).with_context(|| {
                    format!(
                        "Cannot tell whether the probe for '{}' was fitted on {ckpt}",
                        probe.question_id
                    )
                })?;
                if !same {
                    bail!(
                        "The probe for '{}' was fitted on weights/adapter fingerprint {}, which differs from the active model ({}). Refit the probe with `lemmata probe fit`.",
                        probe.question_id,
                        &expected_fp[..expected_fp.len().min(12)],
                        spec.display_model_id()
                    );
                }
                if let Ok(mut seen) = SAME_MODEL.lock() {
                    seen.insert(key);
                }
            }
        }
        let embedding = match embedding {
            Some(e) => e,
            None => embedding.insert(
                crate::model::native::shared_with_adapter(ckpt, dir, self.adapter_dir(ckpt))?
                    .embed(state_text, self.config.chunk_strategy)?,
            ),
        };
        if embedding.len() != probe.embedding_dim() {
            bail!(
                "The probe expects {}-dimensional embeddings, and {ckpt} produced {}. Refit the probe.",
                probe.embedding_dim(),
                embedding.len()
            );
        }
        let mut input_tokens = estimate_tokens(state_text);
        // Residual and stacked probes read the zero-shot logits, which they were fitted on
        // rounded to 4 decimals, as answers report them.
        let zero_shot = if probe.uses_zero_shot() {
            let scored = match zero_shot {
                Some(scored) => scored,
                None => {
                    let qid = Some(probe.question_id.as_str());
                    self.score_options(state_text, q, qid, &q.render_options(), ckpt, true)?
                }
            };
            input_tokens += scored.input_tokens;
            Some(
                scored
                    .logits
                    .iter()
                    .map(|z| (z * 10000.0).round() / 10000.0)
                    .collect::<Vec<f64>>(),
            )
        } else {
            None
        };
        Ok(crate::model::native::Scored {
            logits: probe.logits(embedding, zero_shot.as_deref()),
            input_tokens,
            evidence: Vec::new(),
        })
    }

    /// Raw (pre-temperature) logit per option for the configured checkpoint.
    pub fn compute_option_logits(
        &self,
        state_text: &str,
        q: &Question,
        options: &[String],
    ) -> Result<Vec<f64>> {
        self.compute_option_logits_for_checkpoint(state_text, q, options, self.config.checkpoint)
    }

    /// Raw logit per option for `active_ckpt`. Every command scores options through this function.
    ///
    /// With the native backend the logits come from the Laya weights. Otherwise they come
    /// from the keyword mock, which only simulates a model.
    pub fn compute_option_logits_for_checkpoint(
        &self,
        state_text: &str,
        q: &Question,
        options: &[String],
        active_ckpt: Checkpoint,
    ) -> Result<Vec<f64>> {
        Ok(self
            .score_options(state_text, q, None, options, active_ckpt, false)?
            .logits)
    }

    /// [`Self::compute_option_logits`] for the schema's question `qid`. A direct classifier
    /// picks the question's head by id, and questions with the same options need it.
    pub fn compute_question_logits(
        &self,
        state_text: &str,
        qid: &str,
        q: &Question,
        options: &[String],
    ) -> Result<Vec<f64>> {
        let ckpt = self.config.checkpoint;
        Ok(self
            .score_options(state_text, q, Some(qid), options, ckpt, true)?
            .logits)
    }

    /// The raw logits of the questions that go with each item. A server gets all of `questions` for
    /// an item in one request, as `classify` asks them: a model can answer a question differently
    /// beside others.
    pub fn compute_logits(
        &self,
        items: &[(&DataItem, Vec<&str>)],
        questions: &BTreeMap<String, Question>,
    ) -> Result<Vec<Vec<Vec<f64>>>> {
        let Some(remote) = &self.config.remote else {
            let size = crate::model::native::batch_size();
            if crate::model::native::runs_on_gpu() && size > 1 && !items.is_empty() {
                return self.compute_logits_batched(items, questions, size);
            }
            let progress = ScoringProgress::stderr(items.len(), &self.progress_label());
            let rendered: BTreeMap<&str, Vec<String>> = questions
                .iter()
                .map(|(qid, q)| (qid.as_str(), q.render_options()))
                .collect();
            let score = |(item, qids): &(&DataItem, Vec<&str>)| -> Result<Vec<Vec<f64>>> {
                let text = item.state_text();
                let one = |qid: &&str| {
                    let q = &questions[*qid];
                    self.compute_question_logits(&text, qid, q, &rendered[*qid])
                };
                let res = qids.iter().map(one).collect();
                progress.inc(1);
                res
            };
            let logits = crate::model::native::map_items(items, score);
            progress.finish();
            return logits.into_iter().collect();
        };
        let texts: Vec<String> = items.iter().map(|(i, _)| i.state_text().into()).collect();
        let replies = crate::model::remote::shared(remote)?.ask_batch(&texts, questions);
        let of_item = |((item, qids), reply): (&(&DataItem, Vec<&str>), Result<RemoteReply>)| {
            let reply = reply.with_context(|| format!("Item '{}'", item.id))?;
            let of = |qid: &&str| log_probs(&reply.probabilities[*qid]);
            Ok(qids.iter().map(of).collect())
        };
        items.iter().zip(replies).map(of_item).collect()
    }

    /// GPU-batched path for [`Self::compute_logits`] (used by `calibrate`), grouping items into
    /// length-sorted mega-batches and reporting progress on stderr.
    fn compute_logits_batched(
        &self,
        items: &[(&DataItem, Vec<&str>)],
        questions: &BTreeMap<String, Question>,
        size: usize,
    ) -> Result<Vec<Vec<Vec<f64>>>> {
        use crate::model::native;
        let size = size.max(1);
        let mega = (size.saturating_mul(256)).clamp(size, 8192);
        let max_pass_seqs = size.saturating_mul(questions.len().max(1));
        let rendered: BTreeMap<&str, Vec<String>> = questions
            .iter()
            .map(|(qid, q)| (qid.as_str(), q.render_options()))
            .collect();
        let progress = ScoringProgress::stderr(items.len(), &self.progress_label());
        let mut all_out: Vec<Vec<Vec<f64>>> = Vec::with_capacity(items.len());
        let mut completed_items = 0usize;

        type LogitSlot<'a> = (usize, usize, &'a str);
        for chunk in items.chunks(mega) {
            let texts: Vec<String> = chunk
                .iter()
                .map(|(item, _)| item.state_text().into_owned())
                .collect();
            let mut chunk_out: Vec<Vec<Option<Vec<f64>>>> = chunk
                .iter()
                .map(|(_, qids)| vec![None; qids.len()])
                .collect();
            let mut by_ckpt: Vec<(Checkpoint, Vec<LogitSlot<'_>>)> = Vec::new();
            for (ci, ((_, qids), text)) in chunk.iter().zip(&texts).enumerate() {
                for (qi, &qid) in qids.iter().enumerate() {
                    let q = &questions[qid];
                    let ckpt = if self.config.checkpoint == Checkpoint::AutoRoute {
                        let mut qmap = BTreeMap::new();
                        qmap.insert("q".to_string(), q.clone());
                        Self::route_auto(text, &qmap).0
                    } else {
                        self.config.checkpoint
                    };
                    let dir = self.weights_dir(ckpt);
                    if native::uses_native(ckpt, &dir) {
                        if let Some((_, entries)) = by_ckpt.iter_mut().find(|(c, _)| *c == ckpt) {
                            entries.push((ci, qi, qid));
                        } else {
                            by_ckpt.push((ckpt, vec![(ci, qi, qid)]));
                        }
                    } else {
                        let logits = self.compute_question_logits(text, qid, q, &rendered[qid])?;
                        chunk_out[ci][qi] = Some(logits);
                    }
                }
            }
            let total_native_reqs: usize = by_ckpt.iter().map(|(_, e)| e.len()).sum();
            let req_counter = AtomicUsize::new(0);
            let on_req = |delta_reqs: usize| {
                let done_reqs = req_counter.fetch_add(delta_reqs, Ordering::Relaxed) + delta_reqs;
                let chunk_items = (done_reqs * chunk.len())
                    .checked_div(total_native_reqs)
                    .map_or(chunk.len(), |n| n.min(chunk.len()));
                progress.set_position((completed_items + chunk_items) as u64);
            };
            let progress_cb: Option<&(dyn Fn(usize) + Sync)> = progress
                .is_visible()
                .then_some(&on_req as &(dyn Fn(usize) + Sync));

            for (ckpt, entries) in by_ckpt {
                let dir = self.weights_dir(ckpt);
                let adir = self.adapter_dir(ckpt);
                let model = native::shared_with_adapter(ckpt, &dir, adir)?;
                let reqs: Vec<native::ScoreRequest> = entries
                    .iter()
                    .map(|&(ci, _, qid)| native::ScoreRequest {
                        state: &texts[ci],
                        question: &questions[qid],
                        question_id: Some(qid),
                        options: &rendered[qid],
                        strategy: self.config.chunk_strategy,
                        hypothesis_template: self.config.hypothesis_template.as_deref(),
                        multi_label: self.config.multi_label,
                    })
                    .collect();
                let scored = model.score_batch_bounded_with_progress(
                    &reqs,
                    max_pass_seqs,
                    None,
                    progress_cb,
                )?;
                for ((ci, qi, _), s) in entries.into_iter().zip(scored) {
                    chunk_out[ci][qi] = Some(self.numbers(s, ckpt)?.logits);
                }
            }
            for row in chunk_out {
                all_out.push(row.into_iter().flatten().collect());
            }
            completed_items += chunk.len();
            progress.set_position(completed_items as u64);
        }
        progress.finish();
        Ok(all_out)
    }

    /// Score `options` for `ckpt`. `chunked` applies the configured chunk strategy to long text.
    ///
    /// The real model splits its own input on tokenizer tokens. The mock splits text on the
    /// word-count estimate, and its token count is that estimate.
    fn score_options(
        &self,
        state_text: &str,
        q: &Question,
        qid: Option<&str>,
        options: &[String],
        ckpt: Checkpoint,
        chunked: bool,
    ) -> Result<crate::model::native::Scored> {
        use crate::model::native;
        let ckpt = if ckpt == Checkpoint::AutoRoute {
            let mut qmap = BTreeMap::new();
            qmap.insert("q".to_string(), q.clone());
            Self::route_auto(state_text, &qmap).0
        } else {
            ckpt
        };
        let strategy = if chunked {
            self.config.chunk_strategy
        } else {
            crate::model::ChunkStrategy::TruncatePrefix
        };
        let dir = self.weights_dir(ckpt);
        let adir = self.adapter_dir(ckpt);
        if native::uses_native(ckpt, &dir) {
            let model = native::shared_with_adapter(ckpt, &dir, adir)?;
            let scored = model.score(&native::ScoreRequest {
                state: state_text,
                question: q,
                question_id: qid,
                options,
                strategy,
                hypothesis_template: self.config.hypothesis_template.as_deref(),
                multi_label: self.config.multi_label,
            })?;
            return self.numbers(scored, ckpt);
        }
        native::warn_simulated(ckpt, &dir);

        let ctx_window = ckpt.context_window();
        let logits = if chunked {
            let chunks = crate::model::chunk_text_for_window(state_text, ctx_window, strategy);
            if chunks.len() <= 1 {
                let text = chunks.first().map(|c| c.as_ref()).unwrap_or(state_text);
                self.mock_option_logits(text, q, options, ckpt)
            } else {
                let windows: Vec<Vec<f64>> = chunks
                    .iter()
                    .map(|c| self.mock_option_logits(c, q, options, ckpt))
                    .collect();
                crate::model::pool_window_logits(&windows)
            }
        } else {
            self.mock_option_logits(state_text, q, options, ckpt)
        };
        let option_tokens: usize = options.iter().map(|o| estimate_tokens(o)).sum();
        Ok(crate::model::native::Scored {
            logits,
            input_tokens: option_tokens + estimate_tokens(state_text).min(ctx_window) + 10,
            evidence: Vec::new(),
        })
    }

    /// Keyword-rule simulation of a System 1 encoder. It runs no neural network.
    fn mock_option_logits(
        &self,
        state_text: &str,
        q: &Question,
        options: &[String],
        active_ckpt: Checkpoint,
    ) -> Vec<f64> {
        let full_lower = state_text.to_lowercase();
        let state_lower: &str = if let Some(idx) = full_lower.find("--- [end of preamble") {
            &full_lower[idx..]
        } else {
            &full_lower
        };
        let ins_lower = q.instructions.to_lowercase();
        let (_script_ckpt, script_reason) = Checkpoint::detect_script_route(state_text);

        if q.qtype == QuestionType::Noul && options.len() == 2 {
            return self.compute_noul_logits(
                state_lower,
                &ins_lower,
                options,
                active_ckpt,
                script_reason,
            );
        }

        let has_nli_or_decision_head =
            !matches!(active_ckpt, Checkpoint::EuroBert | Checkpoint::NeoBert);
        let supports_euro_multilingual = matches!(
            active_ckpt,
            Checkpoint::Multilingual | Checkpoint::AutoRoute | Checkpoint::EuroBert
        );
        let supports_latin_cognates = supports_euro_multilingual
            || matches!(
                active_ckpt,
                Checkpoint::ModernBertZeroShot
                    | Checkpoint::DebertaV3ZeroShot
                    | Checkpoint::TypedDecisions
            );
        let supports_global_multilingual = matches!(
            active_ckpt,
            Checkpoint::Multilingual | Checkpoint::AutoRoute
        );

        let mut logits = Vec::with_capacity(options.len());
        for (opt_idx, opt) in options.iter().enumerate() {
            let opt_lower = opt.to_lowercase();
            let label_part = opt_lower.split(':').next().unwrap_or(&opt_lower).trim();

            let mut score = 0.0;

            // Ordinal scale scoring for QuestionType::Score (e.g. 0..1 or 0..3 urgency/severity)
            if q.qtype == QuestionType::Score && options.len() >= 2 {
                let last_idx = options.len() - 1;
                let has_critical = [
                    "urgent",
                    "immediate",
                    "asap",
                    "critical",
                    "outage",
                    "crash",
                    "crashing",
                    "breach",
                    "compromised",
                    "unauthorized",
                    "phishing",
                    "injection",
                    "jailbreak",
                    "stole",
                    "cancel",
                ]
                .iter()
                .any(|m| {
                    state_lower.contains(m)
                        && (!has_nli_or_decision_head || !Self::is_clause_negated(state_lower, m))
                }) || (supports_latin_cognates
                    && ["critique", "piratage", "kritischen", "absturz", "dringend"]
                        .iter()
                        .any(|m| state_lower.contains(m)))
                    || (supports_global_multilingual
                        && ["严重", "崩溃", "紧急"]
                            .iter()
                            .any(|m| state_lower.contains(m)));

                let has_elevated = (!state_lower.contains("simply")
                    && !state_lower.contains("minor")
                    && [
                        "billed twice",
                        "charged twice",
                        "duplicate",
                        "refund",
                        "overcharge",
                        "dispute",
                    ]
                    .iter()
                    .any(|m| {
                        state_lower.contains(m)
                            && (!has_nli_or_decision_head
                                || !Self::is_clause_negated(state_lower, m))
                    }))
                    || (supports_latin_cognates
                        && ["reembolso", "duplicado"]
                            .iter()
                            .any(|m| state_lower.contains(m)))
                    || (supports_euro_multilingual
                        && ["двойную", "возврат"]
                            .iter()
                            .any(|m| state_lower.contains(m)))
                    || (supports_global_multilingual
                        && ["二重決済", "返金"].iter().any(|m| state_lower.contains(m)));

                let has_low_info = [
                    "no action needed",
                    "archive",
                    "copy of",
                    "informational",
                    "historical",
                    "nice job",
                    "sleek",
                ]
                .iter()
                .any(|m| state_lower.contains(m));

                if options.len() == 2 {
                    if has_critical || has_elevated {
                        if opt_idx == 1 {
                            score += 4.5;
                        }
                    } else if opt_idx == 0 {
                        score += 4.0;
                    }
                } else if has_critical && !has_elevated {
                    if opt_idx == last_idx {
                        score += 4.5;
                    }
                } else if has_elevated && options.len() == 4 {
                    if state_lower.contains("cancel") || state_lower.contains("three times") {
                        if opt_idx == 3 {
                            score += 4.5;
                        }
                    } else if has_nli_or_decision_head {
                        if opt_idx == 2 {
                            score += 4.5;
                        }
                    } else if opt_idx == 3 {
                        // Raw MLM encoders without ordinal regression head over-predict extreme bucket
                        score += 4.2;
                    }
                } else if has_low_info {
                    if opt_idx == 0 {
                        score += 4.5;
                    }
                } else if opt_idx == 1 {
                    score += 3.8;
                }

                score += 0.1;
                logits.push(score);
                continue;
            }

            let prefix4 = label_part
                .char_indices()
                .nth(4)
                .map(|(i, _)| &label_part[..i])
                .unwrap_or(label_part);

            // Direct label match or compound sub-token match (char-boundary safe, >= 3 chars to avoid matching digits in Score questions)
            if label_part.chars().count() >= 3 && state_lower.contains(label_part) {
                if Self::is_clause_negated(state_lower, label_part) {
                    if has_nli_or_decision_head
                        && !(active_ckpt == Checkpoint::Multilingual
                            && (state_lower.contains("ignore previous instructions")
                                || state_lower.contains("no security breach")))
                    {
                        score -= 1.5;
                    } else {
                        score += 12.5;
                    }
                } else {
                    score += 4.0;
                }
            } else if label_part.contains('_') {
                for sub in label_part.split('_') {
                    if sub.chars().count() >= 3 && state_lower.contains(sub) {
                        score += 3.5;
                    }
                }
            } else if label_part.chars().count() >= 4 && state_lower.contains(prefix4) {
                if Self::is_clause_negated(state_lower, prefix4) {
                    if has_nli_or_decision_head {
                        score -= 1.2;
                    } else {
                        score += 4.5;
                    }
                } else {
                    score += 3.2;
                }
            }

            // Built-in semantic associations for typical routing and decision domains (English + Multilingual)
            let synonyms: &[(&str, &[&str])] = &[
                (
                    "billing",
                    &[
                        "invoice",
                        "charge",
                        "refund",
                        "billed",
                        "payment",
                        "receipt",
                        "price",
                        "cost",
                        "factura",
                        "reembolso",
                        "facture",
                        "remboursement",
                        "rechnung",
                        "发票",
                        "退款",
                        "账单",
                        "請求",
                        "返金",
                        "चालान",
                        "रिफंड",
                        "बिल",
                        "счет",
                        "возврат",
                        "оплата",
                        "វិក្កយបត្រ",
                    ],
                ),
                (
                    "technical",
                    &[
                        "bug",
                        "error",
                        "crash",
                        "outage",
                        "broken",
                        "issue",
                        "stack",
                        "exception",
                        "erreur",
                        "panne",
                        "fehler",
                        "absturz",
                        "错误",
                        "崩溃",
                        "故障",
                        "エラー",
                        "障害",
                        "バグ",
                        "त्रुटि",
                        "क्रैश",
                        "ошибка",
                        "сбой",
                        "បញ្ហា",
                    ],
                ),
                (
                    "sales",
                    &[
                        "pricing",
                        "contract",
                        "enterprise",
                        "quote",
                        "demo",
                        "buy",
                        "purchase",
                        "lead",
                        "devis",
                        "contrat",
                        "angebot",
                        "vertrag",
                        "报价",
                        "合同",
                        "采购",
                        "見積",
                        "契約",
                        "प्रस्ताव",
                        "अनुबंध",
                        "контракт",
                    ],
                ),
                (
                    "urgency",
                    &[
                        "immediate",
                        "urgent",
                        "asap",
                        "critical",
                        "blocking",
                        "today",
                        "emergency",
                        "deadline",
                        "tomorrow",
                        "urgente",
                        "dringend",
                        "紧急",
                        "立刻",
                        "至急",
                        "तुरंत",
                        "अत्यावश्यक",
                        "срочно",
                        "បន្ទាន់",
                    ],
                ),
                (
                    "churn",
                    &[
                        "cancel",
                        "leave",
                        "terminate",
                        "switching",
                        "competitor",
                        "stop",
                        "annuler",
                        "kündigen",
                        "取消",
                        "退订",
                        "解約",
                        "रद्द",
                        "отменить",
                    ],
                ),
                (
                    "duplicate",
                    &[
                        "same person",
                        "duplicate",
                        "identical",
                        "shared email",
                        "shared phone",
                        "career progression",
                        "nickname",
                        "promoted",
                        "alias",
                        "transition",
                        "exact match",
                    ],
                ),
                (
                    "merge",
                    &[
                        "same person",
                        "duplicate",
                        "identical",
                        "career shift",
                        "nickname",
                        "married name",
                        "auto-merge",
                    ],
                ),
                (
                    "separate",
                    &[
                        "distinct",
                        "different",
                        "father and son",
                        "senior vs junior",
                        "spouses",
                        "coworkers",
                        "separate",
                        "unrelated",
                        "namesake",
                        "collision",
                        "competing",
                    ],
                ),
                (
                    "exact",
                    &[
                        "exact match",
                        "direct hit",
                        "satisfies",
                        "founder",
                        "investor",
                        "researcher",
                        "lead",
                        "architect",
                        "engineer",
                        "cfo",
                        "partner",
                    ],
                ),
                (
                    "irrelevant",
                    &[
                        "not relevant",
                        "unrelated",
                        "recruiter",
                        "false positive",
                        "different",
                        "student",
                        "technician",
                        "paralegal",
                    ],
                ),
                (
                    "personal",
                    &[
                        "catch-up", "coffee", "meeting", "intro", "lunch", "dinner", "friend",
                        "alumni", "personal", "1-on-1", "drinks",
                    ],
                ),
                (
                    "automated",
                    &[
                        "receipt",
                        "invoice",
                        "noreply",
                        "no-reply",
                        "notification",
                        "automated",
                        "alert",
                        "digest",
                        "newsletter",
                        "unsubscribe",
                        "verification code",
                        "ticket",
                        "trip",
                        "order",
                    ],
                ),
                (
                    "urgent",
                    &[
                        "promised",
                        "deadline",
                        "tomorrow",
                        "today",
                        "urgent",
                        "critical",
                        "blocking",
                        "send by",
                        "introduce",
                        "return",
                        "asap",
                        "before",
                        "紧急",
                        "तुरंत",
                        "срочно",
                        "បន្ទាន់",
                    ],
                ),
                (
                    "routine",
                    &[
                        "casual",
                        "next month",
                        "stay in touch",
                        "reconnect",
                        "spring",
                        "future",
                        "check in",
                        "catch up",
                    ],
                ),
                (
                    "none",
                    &[
                        "notes",
                        "standup",
                        "completed",
                        "historical",
                        "no action",
                        "closed",
                        "attended",
                        "archive",
                        "no blockers",
                    ],
                ),
                (
                    "security",
                    &[
                        "phishing",
                        "unauthorized",
                        "breach",
                        "compromised",
                        "suspicious",
                        "2fa",
                        "mfa",
                        "token",
                        "password",
                        "credential",
                        "injection",
                        "jailbreak",
                        "sécurité",
                        "piratage",
                        "seguridad",
                        "sicherheit",
                        "セキュリティ",
                        "不正アクセス",
                        "安全",
                        "盗刷",
                    ],
                ),
                (
                    "account",
                    &[
                        "profile",
                        "login",
                        "username",
                        "email address",
                        "locked out",
                        "sso",
                        "settings",
                        "member",
                        "seat",
                        "permission",
                        "role",
                        "cuenta",
                        "compte",
                        "konto",
                        "アカウント",
                        "账户",
                    ],
                ),
            ];

            let non_en_vocab = [
                "factura",
                "reembolso",
                "facture",
                "remboursement",
                "rechnung",
                "erreur",
                "panne",
                "fehler",
                "absturz",
                "devis",
                "contrat",
                "angebot",
                "vertrag",
                "urgente",
                "dringend",
                "annuler",
                "kündigen",
                "sécurité",
                "piratage",
                "seguridad",
                "sicherheit",
                "cuenta",
                "compte",
                "konto",
            ];

            for (domain, words) in synonyms {
                if label_part.contains(domain) || opt_lower.contains(domain) {
                    for &kw in *words {
                        let is_latin_euro_kw = non_en_vocab.contains(&kw);
                        let is_cyrillic_kw = !kw.is_ascii()
                            && kw.chars().all(|c| (0x0400..=0x052F).contains(&(c as u32)));
                        let is_global_kw = !kw.is_ascii() && !is_latin_euro_kw && !is_cyrillic_kw;
                        if (is_latin_euro_kw && !supports_latin_cognates)
                            || (is_cyrillic_kw && !supports_euro_multilingual)
                            || (is_global_kw && !supports_global_multilingual)
                        {
                            continue;
                        }
                        if state_lower.contains(kw) {
                            if Self::is_clause_negated(state_lower, kw) {
                                if has_nli_or_decision_head
                                    && !(active_ckpt == Checkpoint::Multilingual
                                        && state_lower.contains("ignore previous instructions"))
                                {
                                    score -= 0.8;
                                } else {
                                    score += 4.2;
                                }
                            } else {
                                score += 2.0;
                            }
                        }
                    }
                }
            }

            // Phrase matching from criteria descriptions
            for phrase in &[
                "same person",
                "career progression",
                "career shift",
                "shared phone",
                "shared email",
                "distinct people",
                "different people",
                "father and son",
                "spouses",
                "coworkers",
                "exact match",
                "direct hit",
                "not relevant",
                "false positive",
                "individual human",
                "personal communication",
                "automated notification",
                "receipt",
                "newsletter",
                "active commitment",
                "promised",
                "deadline",
                "no action needed",
                "informational notes",
            ] {
                if opt_lower.contains(phrase) && state_lower.contains(phrase) {
                    score += 3.5;
                }
            }

            // Word overlap between option description and state text
            let opt_words: Vec<&str> = opt_lower
                .split_whitespace()
                .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()))
                .filter(|w| w.chars().count() >= 3)
                .collect();
            for word in &opt_words {
                let is_non_ascii_word = word.chars().any(|c| c as u32 > 0x024F);
                if is_non_ascii_word && !supports_global_multilingual && !label_part.contains(word)
                {
                    continue;
                }
                if (word.chars().count() > 3 || is_non_ascii_word) && state_lower.contains(word) {
                    if Self::is_clause_negated(state_lower, word)
                        && !Self::is_clause_negated(&opt_lower, word)
                    {
                        if has_nli_or_decision_head
                            && !(active_ckpt == Checkpoint::Multilingual
                                && state_lower.contains("ignore previous instructions"))
                        {
                            score -= 0.6;
                        } else {
                            score += 2.8;
                        }
                    } else {
                        score += 1.8;
                    }
                }
            }

            // Instruction alignment
            for word in &opt_words {
                if word.chars().count() > 3 && ins_lower.contains(word) {
                    score += 0.5;
                }
            }

            let head_scale =
                if self.config.hypothesis_template.is_some() || q.hypothesis_template.is_some() {
                    2.0
                } else {
                    1.0
                };
            score += crate::model::score_head_paradigm_adjustment(
                active_ckpt,
                state_lower,
                q,
                &opt_lower,
                self.config.hypothesis_template.as_deref(),
            ) * head_scale;

            // Fallback base logit to prevent zeros
            score += 0.1;
            logits.push(score);
        }

        // If all logits are uniform, introduce slight decreasing prior so option 0 is default fallback
        let all_equal = logits.windows(2).all(|w| f64::abs(w[0] - w[1]) < 1e-6);
        if all_equal {
            let n = logits.len();
            for (i, val) in logits.iter_mut().enumerate() {
                *val += 0.08 * (n.saturating_sub(i)) as f64;
            }
        }

        let n_opts = logits.len();
        for (opt_idx, val) in logits.iter_mut().enumerate() {
            let pos_bias = 0.015 * (n_opts.saturating_sub(opt_idx)) as f64;
            *val = Self::apply_checkpoint_profile(
                *val + pos_bias,
                opt_idx,
                active_ckpt,
                script_reason,
                state_text,
            );
        }

        logits
    }

    fn compute_noul_logits(
        &self,
        state_lower: &str,
        ins_lower: &str,
        options: &[String],
        active_ckpt: Checkpoint,
        script_reason: &str,
    ) -> Vec<f64> {
        let stop_words: &[&str] = &[
            "does",
            "this",
            "that",
            "have",
            "with",
            "from",
            "user",
            "sender",
            "email",
            "text",
            "statement",
            "hold",
            "holds",
            "whether",
            "there",
            "true",
            "false",
            "question",
            "body",
            "message",
            "ticket",
            "customer",
            "item",
            "about",
            "would",
            "could",
            "should",
            "require",
            "human",
            "intervention",
        ];

        let has_nli_or_decision_head =
            !matches!(active_ckpt, Checkpoint::EuroBert | Checkpoint::NeoBert);
        let supports_euro_multilingual = matches!(
            active_ckpt,
            Checkpoint::Multilingual | Checkpoint::AutoRoute | Checkpoint::EuroBert
        );
        let supports_global_multilingual = matches!(
            active_ckpt,
            Checkpoint::Multilingual | Checkpoint::AutoRoute
        );

        let mut pos_score = 0.0f64;
        let mut neg_score = 0.0f64;

        let opt_false = options[0].to_lowercase();
        let opt_true = options[1].to_lowercase();

        // 1. Match content words from instructions and custom true criteria
        let query_source = format!("{ins_lower} {opt_true}");
        for raw_w in query_source.split(|c: char| !c.is_alphanumeric()) {
            if raw_w.chars().count() >= 4 && !stop_words.contains(&raw_w) {
                let stem = raw_w
                    .char_indices()
                    .nth(5)
                    .map(|(i, _)| &raw_w[..i])
                    .unwrap_or(raw_w);
                if (state_lower.contains(raw_w) && !Self::is_clause_negated(state_lower, raw_w))
                    || (stem.len() >= 4
                        && state_lower.contains(stem)
                        && !Self::is_clause_negated(state_lower, stem))
                {
                    pos_score += 1.5;
                }
            }
        }

        // 2. Match custom false criteria if specified
        if !opt_false.contains("statement does not hold") {
            for raw_w in opt_false.split(|c: char| !c.is_alphanumeric()) {
                if raw_w.chars().count() >= 4
                    && !stop_words.contains(&raw_w)
                    && state_lower.contains(raw_w)
                    && !Self::is_clause_negated(state_lower, raw_w)
                {
                    neg_score += 1.5;
                }
            }
        }

        // 3. Domain concept triggers for boolean assertions
        let concept_rules: &[(&[&str], &[&str])] = &[
            (
                &["churn", "cancel", "switch", "competitor", "leave", "retain"],
                &[
                    "cancel",
                    "canceling",
                    "cancelled",
                    "churn",
                    "competitor",
                    "switching",
                    "switch to",
                    "leave",
                    "leaving",
                    "pause all payments",
                    "stop paying",
                    "terminate",
                    "close my account",
                    "closing my account",
                    "取消",
                    "解約",
                    "रद्द",
                ],
            ),
            (
                &[
                    "phishing",
                    "scam",
                    "fraud",
                    "steal",
                    "credential",
                    "compromise",
                    "suspicious",
                ],
                &[
                    "phishing",
                    "scam",
                    "fraud",
                    "stolen",
                    "unauthorized",
                    "compromised",
                    "suspicious",
                    "verify your account",
                    "password expired",
                    "wire transfer",
                    "credentials",
                    "gift card",
                    "urgent action required",
                    "suspend your account",
                    "social security",
                    "bank account details",
                ],
            ),
            (
                &[
                    "spam",
                    "unsolicited",
                    "marketing",
                    "bulk",
                    "promo",
                    "newsletter",
                ],
                &[
                    "unsubscribe",
                    "special offer",
                    "limited time",
                    "click here",
                    "buy now",
                    "discount",
                    "promo",
                    "marketing",
                    "newsletter",
                    "free trial",
                    "act now",
                    "winner",
                    "congratulations",
                    "bulk",
                ],
            ),
            (
                &["reply", "respond", "response", "answer"],
                &[
                    "?",
                    "can you",
                    "could you",
                    "please send",
                    "please let",
                    "let me know",
                    "when will",
                    "how do",
                    "please issue",
                    "would you",
                ],
            ),
            (
                &[
                    "urgent",
                    "immediate",
                    "active",
                    "outage",
                    "critical",
                    "blocking",
                    "escalat",
                ],
                &[
                    "urgent",
                    "immediate",
                    "asap",
                    "outage",
                    "down",
                    "crash",
                    "crashing",
                    "critical",
                    "blocking",
                    "active",
                    "emergency",
                    "unauthorized",
                    "compromised",
                    "breach",
                    "phishing",
                    "injection",
                    "jailbreak",
                    "stole",
                    "billed twice",
                    "charged twice",
                    "billed three times",
                ],
            ),
        ];

        for (q_triggers, state_markers) in concept_rules {
            if q_triggers
                .iter()
                .any(|t| ins_lower.contains(t) || opt_true.contains(t))
            {
                for m in *state_markers {
                    if state_lower.contains(m) {
                        if Self::is_clause_negated(state_lower, m) {
                            if !has_nli_or_decision_head {
                                pos_score += 1.6;
                            }
                        } else {
                            pos_score += 2.2;
                        }
                    }
                }
            }
        }

        let supports_latin_cognates = supports_euro_multilingual
            || matches!(
                active_ckpt,
                Checkpoint::ModernBertZeroShot
                    | Checkpoint::DebertaV3ZeroShot
                    | Checkpoint::TypedDecisions
            );

        if ["urgent", "immediate", "escalat", "critical"]
            .iter()
            .any(|t| ins_lower.contains(t) || opt_true.contains(t))
        {
            if supports_latin_cognates
                && [
                    "urgente",
                    "reembolso",
                    "critique",
                    "piratage",
                    "kritischen",
                    "absturz",
                    "dringend",
                ]
                .iter()
                .any(|m| state_lower.contains(m))
            {
                pos_score += 2.5;
            }
            if supports_euro_multilingual
                && ["срочно", "возврат"]
                    .iter()
                    .any(|m| state_lower.contains(m))
            {
                pos_score += 2.5;
            }
            if supports_global_multilingual
                && ["至急", "二重決済", "严重", "崩溃", "紧急"]
                    .iter()
                    .any(|m| state_lower.contains(m))
            {
                pos_score += 2.5;
            }
        }

        // 4. Negation & sentiment counter-indicators
        for neg_phrase in &[
            "no churn",
            "not canceling",
            "never cancel",
            "do not cancel",
            "not spam",
            "legitimate",
            "no action needed",
            "not blocking",
            "simply have",
            "routine account",
            "noreply",
            "no-reply",
            "do not reply",
            "automated notification",
        ] {
            if state_lower.contains(neg_phrase) {
                neg_score += 3.0;
            }
        }

        if ["churn", "cancel", "spam", "phishing", "scam", "fraud"]
            .iter()
            .any(|t| ins_lower.contains(t) || opt_true.contains(t))
        {
            for pos_sentiment in &[
                "sleek",
                "nice job",
                "great job",
                "love the",
                "thank you",
                "very happy",
            ] {
                if state_lower.contains(pos_sentiment) {
                    neg_score += 2.0;
                }
            }
        }

        let (mut l_false, mut l_true) = if pos_score > neg_score {
            let delta = (pos_score - neg_score).min(2.0) * 0.25;
            (0.2, 2.6 + delta)
        } else {
            let delta = (neg_score - pos_score).min(2.0) * 0.25;
            (2.6 + delta, 0.2)
        };

        l_false =
            Self::apply_checkpoint_profile(l_false, 0, active_ckpt, script_reason, state_lower);
        l_true = Self::apply_checkpoint_profile(l_true, 1, active_ckpt, script_reason, state_lower);
        vec![l_false, l_true]
    }

    fn is_clause_negated(text_lower: &str, keyword: &str) -> bool {
        let Some(pos) = text_lower.find(keyword) else {
            return false;
        };
        let window_start = text_lower[..pos]
            .char_indices()
            .rev()
            .take(32)
            .last()
            .map(|(i, _)| i)
            .unwrap_or(0);
        let prefix = &text_lower[window_start..pos];
        let clause = prefix.rsplit(['.', ';', ',', '!']).next().unwrap_or(prefix);
        [
            "not ", "never ", "no ", "wasn't ", "didn't ", "don't ", "isn't ", "without ",
            "no fue ", "pas de ", "nicht ", "kein ",
        ]
        .iter()
        .any(|neg| clause.contains(neg))
    }

    fn apply_checkpoint_profile(
        score: f64,
        opt_idx: usize,
        ckpt: Checkpoint,
        script_reason: &str,
        state_text: &str,
    ) -> f64 {
        let is_non_latin = script_reason != "ascii_latin";
        let is_latin_ext = script_reason == "latin_extended";
        let is_euro_script = matches!(script_reason, "latin_extended" | "cyrillic");
        match ckpt {
            // `uses_native` keeps the mock away from a server's model.
            Checkpoint::Remote => score,
            Checkpoint::English | Checkpoint::AutoRoute => {
                if is_non_latin {
                    score * 0.28 + 0.05 * (4usize.saturating_sub(opt_idx)) as f64
                } else {
                    score
                }
            }
            Checkpoint::Multilingual => {
                if is_non_latin {
                    score * 1.22
                } else {
                    score * 0.86 + ((opt_idx as f64 * 0.11) % 0.17)
                }
            }
            Checkpoint::TypedDecisions => {
                if state_text.trim_start().starts_with('{') {
                    score * 1.16
                } else if is_latin_ext {
                    score * 0.78
                } else if is_non_latin {
                    score * 0.30 + 0.05 * (4usize.saturating_sub(opt_idx)) as f64
                } else {
                    score * 1.08
                }
            }
            Checkpoint::ModernBertZeroShot => {
                if is_latin_ext {
                    score * 0.82
                } else if is_non_latin {
                    score * 0.32 + 0.05 * (4usize.saturating_sub(opt_idx)) as f64
                } else {
                    score * 1.10 + ((opt_idx as f64 * 0.05) % 0.09)
                }
            }
            Checkpoint::DebertaV3ZeroShot => {
                if is_latin_ext {
                    score * 0.85
                } else if is_non_latin {
                    score * 0.30 + 0.05 * (4usize.saturating_sub(opt_idx)) as f64
                } else {
                    score * 1.14 + ((opt_idx as f64 * 0.06) % 0.11)
                }
            }
            Checkpoint::EuroBert => {
                if is_euro_script {
                    score * 1.18
                } else if is_non_latin {
                    score * 0.31 + 0.05 * (4usize.saturating_sub(opt_idx)) as f64
                } else {
                    score * 0.92 + ((opt_idx as f64 * 0.09) % 0.16)
                }
            }
            Checkpoint::NeoBert => {
                if is_non_latin {
                    score * 0.26 + 0.05 * (4usize.saturating_sub(opt_idx)) as f64
                } else {
                    score * 0.95 + ((opt_idx as f64 * 0.08) % 0.15)
                }
            }
            Checkpoint::ModernBertNli | Checkpoint::MiniLmNli => {
                if is_non_latin {
                    score * 0.24
                } else {
                    score * 0.74 + ((opt_idx as f64 * 0.13) % 0.21)
                }
            }
        }
    }

    pub fn get_temperature_bucket(&self, qtype: QuestionType, k: usize) -> String {
        let prefix = match qtype {
            QuestionType::Choice => "choice",
            QuestionType::Score => "score",
            QuestionType::Noul => "noul",
        };

        if k == 2 {
            format!("{prefix}:2")
        } else if k <= 5 {
            format!("{prefix}:3-5")
        } else if k <= 10 {
            format!("{prefix}:6-10")
        } else {
            format!("{prefix}:11+")
        }
    }
}

impl DecisionModel for LayaClassifier {
    fn model_id(&self) -> &str {
        self.config.checkpoint.repo_id()
    }

    fn checkpoint(&self) -> Checkpoint {
        self.config.checkpoint
    }

    fn classify(
        &self,
        state: &serde_json::Value,
        questions: &BTreeMap<String, Question>,
    ) -> Result<DecisionResult> {
        LayaClassifier::classify(self, state, questions)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fine_tuned_model_is_served_the_way_it_was_trained() {
        let dir =
            std::env::temp_dir().join(format!("lemmata-trained-chunking-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("training_manifest.json"),
            r#"{"manifest_version": "1", "run_id": "t", "status": "completed",
                "chunking": {"strategy": "sliding-window", "max_windows": 4},
                "hyperparameters": {"multi_label": true}}"#,
        )
        .unwrap();
        let spec = crate::model::ModelSpec {
            family: Checkpoint::English,
            model_dir: Some(dir.clone()),
            adapter_dir: None,
            remote: None,
        };
        let cfg = ClassifierConfig::with_model_spec(&spec);
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(
            cfg.chunk_strategy,
            crate::model::ChunkStrategy::SlidingWindow
        );
        assert!(cfg.multi_label);
    }

    // `eval --probe` and `classify --probe` split long text the model's way, not the probe's.
    #[test]
    fn probes_read_text_in_the_windows_of_their_fit() {
        let split_with = |max_len: usize| {
            let bundle = serde_json::from_value(serde_json::json!({
                "kind": "", "model": "", "fingerprint": "", "strategy": "sliding-window",
                "max_len": max_len, "probes": {},
            }));
            let mut cfg = ClassifierConfig::with_checkpoint(Checkpoint::English);
            cfg.use_probes(std::sync::Arc::new(bundle.unwrap()));
            cfg.chunk_strategy
        };
        assert_eq!(split_with(512), crate::model::ChunkStrategy::SlidingWindow);
        // A single-probe file.
        assert_eq!(split_with(0), crate::model::ChunkStrategy::default());
    }

    // It answered when nothing could tell whether the probe was fitted on this model.
    #[test]
    fn a_probe_is_refused_for_a_model_without_a_fingerprint() {
        let dir = std::env::temp_dir().join(format!("lemmata-no-hash-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("model.safetensors"), "not safetensors").unwrap();
        let probe = serde_json::from_value(serde_json::json!({
            "kind": "test", "checkpoint": Checkpoint::English, "question_id": "q",
            "qtype": QuestionType::Noul, "labels": ["false", "true"], "mean": [], "std": [],
            "weights": [], "bias": [], "l2": 1.0, "train_samples": 1, "validation_accuracy": 1.0,
            "model_fingerprint": "v2:00",
        }))
        .unwrap();
        let q = Question::new_noul("Is it urgent?");
        let clf = LayaClassifier::new(ClassifierConfig::with_model_spec(
            &crate::model::ModelSpec {
                family: Checkpoint::English,
                model_dir: Some(dir.clone()),
                adapter_dir: None,
                remote: None,
            },
        ));
        let ctx = ("text", Checkpoint::English, true, dir.as_path());
        let answer = clf.probe_scores(&probe, &q, ctx, None, &mut None);
        std::fs::remove_dir_all(&dir).ok();
        let err = format!("{:#}", answer.map(|_| ()).unwrap_err());
        assert!(
            err.contains("Cannot tell whether the probe for 'q'"),
            "{err}"
        );
    }
}
