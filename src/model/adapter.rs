//! Native Hugging Face PEFT (`LoRA`, `rsLoRA`, `DoRA`, `modules_to_save`) adapter loader,
//! standalone weight merger, and unified `ModelSpec` resolution for `candle`.
//!
//! `PeftBackend` implements `candle_nn::var_builder::SimpleBackend` and folds low-rank and
//! weight-decomposed updates into base weights in `F32` at load time, adding zero runtime
//! latency overhead during inference.

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Once};

use anyhow::{Context, Result, anyhow, bail};
use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device, Shape, Tensor};
use candle_nn::VarBuilder;
use candle_nn::var_builder::SimpleBackend;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::bert;
use super::checkpoint::Checkpoint;
use super::direct::{HEAD_CONFIG, HEAD_WEIGHTS, encoder_prefix, is_direct_classifier};
use super::downloader::HfRepo;
use super::head_dispatch::head_paradigm_for;
use super::registry::inspect_model_directory;
use super::remote::{RemoteSpec, check_in_file, shared};
use super::safetensors::{inspect_safetensors, is_classifier_output, safetensors_header_sha256};
use crate::ui::clean;

/// Canonical schema version for `training_manifest.json`.
pub const TRAINING_MANIFEST_VERSION: &str = "lemmata-ft-2026.1";

static ALLOW_BASE_MISMATCH: AtomicBool = AtomicBool::new(false);
static CHECKPOINT_GIVEN: AtomicBool = AtomicBool::new(false);

/// `--allow-base-mismatch`: warn, rather than fail, when an adapter goes onto a base other than
/// the one it was trained on. A base with another architecture still fails.
pub fn set_allow_base_mismatch(allow: bool) {
    ALLOW_BASE_MISMATCH.store(allow, Ordering::Relaxed);
}

pub fn allow_base_mismatch() -> bool {
    ALLOW_BASE_MISMATCH.load(Ordering::Relaxed)
}

/// Say whether the user typed `-c`. Its default, `english`, gives way to the base that an adapter
/// names; a typed `english` must be that base.
pub fn set_checkpoint_given(given: bool) {
    CHECKPOINT_GIVEN.store(given, Ordering::Relaxed);
}

fn default_lora_r() -> usize {
    8
}

fn default_lora_alpha() -> f64 {
    8.0
}

fn default_bias_mode() -> String {
    "none".to_string()
}

/// Reads null as false, as PEFT does.
fn null_is_false<'de, D: serde::Deserializer<'de>>(value: D) -> Result<bool, D::Error> {
    Ok(Option::deserialize(value)?.unwrap_or_default())
}

/// Hugging Face PEFT `adapter_config.json` specification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterConfig {
    #[serde(default)]
    pub peft_type: Option<String>,
    #[serde(default)]
    pub base_model_name_or_path: Option<String>,
    #[serde(default = "default_lora_r")]
    pub r: usize,
    #[serde(default = "default_lora_alpha")]
    pub lora_alpha: f64,
    #[serde(default)]
    pub use_rslora: bool,
    #[serde(default)]
    pub use_dora: bool,
    /// Axolotl writes null here when its own config does not set it.
    #[serde(default, deserialize_with = "null_is_false")]
    pub fan_in_fan_out: bool,
    #[serde(default)]
    pub lora_dropout: f64,
    #[serde(default = "default_bias_mode")]
    pub bias: String,
    #[serde(default)]
    pub target_modules: Option<serde_json::Value>,
    #[serde(default)]
    pub modules_to_save: Option<Vec<String>>,
    #[serde(default)]
    pub rank_pattern: HashMap<String, usize>,
    #[serde(default)]
    pub alpha_pattern: HashMap<String, f64>,
    #[serde(default)]
    pub task_type: Option<String>,
}

impl AdapterConfig {
    /// Load `adapter_config.json` from an adapter directory or direct file path.
    pub fn load(path: &Path) -> Result<Self> {
        let cfg_path = if path.is_dir() {
            path.join("adapter_config.json")
        } else {
            path.to_path_buf()
        };
        let raw = std::fs::read_to_string(&cfg_path)
            .with_context(|| format!("Failed to read PEFT config {}", cfg_path.display()))?;
        let cfg: Self = serde_json::from_str(&raw)
            .with_context(|| format!("Malformed PEFT config in {}", cfg_path.display()))?;
        if let Some(pt) = &cfg.peft_type {
            let up = pt.to_ascii_uppercase();
            if up != "LORA" && up != "DORA" {
                bail!(
                    "Unsupported PEFT adapter type '{}' in {} (supported: LORA, DORA)",
                    pt,
                    cfg_path.display()
                );
            }
        }
        Ok(cfg)
    }

    /// True when Weight-Decomposed Low-Rank Adaptation (DoRA) is enabled.
    pub fn is_dora(&self) -> bool {
        self.use_dora
            || self
                .peft_type
                .as_deref()
                .is_some_and(|p| p.eq_ignore_ascii_case("DORA"))
    }

    /// Effective `lora_alpha` for `module_name`, honoring per-layer `alpha_pattern` overrides.
    pub fn alpha_for(&self, module_name: &str) -> f64 {
        if let Some(&exact) = self.alpha_pattern.get(module_name) {
            return exact;
        }
        let mut best: Option<(usize, f64)> = None;
        for (pat, &val) in &self.alpha_pattern {
            let matches = module_name == pat
                || module_name
                    .strip_suffix(pat.as_str())
                    .is_some_and(|prefix| prefix.ends_with('.'));
            if matches && best.is_none_or(|(len, _)| pat.len() > len) {
                best = Some((pat.len(), val));
            }
        }
        best.map_or(self.lora_alpha, |(_, v)| v)
    }

    /// Effective scaling factor (`alpha / sqrt(r)` for rsLoRA, `alpha / r` for standard LoRA).
    pub fn scaling_for(&self, module_name: &str, rank: usize) -> Result<f64> {
        if rank == 0 {
            bail!("LoRA rank cannot be 0 for module '{module_name}'");
        }
        let alpha = self.alpha_for(module_name);
        if self.use_rslora {
            Ok(alpha / (rank as f64).sqrt())
        } else {
            Ok(alpha / (rank as f64))
        }
    }
}

/// Base model provenance recorded inside `training_manifest.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BaseModelProvenance {
    #[serde(default)]
    pub checkpoint_slug: String,
    #[serde(default)]
    pub repo_id: String,
    #[serde(default)]
    pub hf_revision: Option<String>,
    #[serde(default)]
    pub paradigm: String,
    #[serde(default)]
    pub local_base_header_sha256: Option<String>,
    #[serde(default)]
    pub remote_base_header_sha256: Option<String>,
    #[serde(default)]
    pub max_len: Option<usize>,
    #[serde(default)]
    pub head_max_len: Option<usize>,
}

impl BaseModelProvenance {
    /// The header digest of the base's `model.safetensors`: the file train.py read, else the one
    /// that `finetune prepare` saw.
    pub fn header_sha256(&self) -> Option<&str> {
        self.remote_base_header_sha256
            .as_deref()
            .or(self.local_base_header_sha256.as_deref())
    }
}

/// Schema provenance recorded inside `training_manifest.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SchemaProvenance {
    #[serde(default)]
    pub schema_sha256: String,
    #[serde(default)]
    pub questions: BTreeMap<String, serde_json::Value>,
}

/// Per-split digest provenance recorded inside `training_manifest.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SplitProvenance {
    #[serde(default)]
    pub rows: usize,
    #[serde(default)]
    pub file_sha256: String,
    #[serde(default)]
    pub state_merkle_sha256: String,
    #[serde(default)]
    pub item_set_digest: Option<String>,
}

/// Test-split anti-leakage metadata recorded inside `training_manifest.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LockedTestGuard {
    #[serde(default)]
    pub expected_test_file_sha256: Option<String>,
    #[serde(default)]
    pub trained_inputs_filter_file: Option<String>,
    #[serde(default)]
    pub trained_unique_exact_hashes: usize,
    #[serde(default)]
    pub trained_unique_norm_hashes: usize,
}

/// Dataset split provenance recorded inside `training_manifest.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DatasetProvenance {
    #[serde(default)]
    pub split_id: Option<String>,
    #[serde(default)]
    pub train: SplitProvenance,
    #[serde(default)]
    pub val: Option<SplitProvenance>,
    #[serde(default)]
    pub cal: Option<SplitProvenance>,
    #[serde(default)]
    pub locked_test_guard: LockedTestGuard,
}

/// Fine-tuning method metadata recorded inside `training_manifest.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MethodProvenance {
    #[serde(default)]
    pub mode: String,
    #[serde(default)]
    pub peft_type: Option<String>,
    #[serde(default)]
    pub r: Option<usize>,
    #[serde(default)]
    pub lora_alpha: Option<f64>,
    #[serde(default)]
    pub use_rslora: bool,
    #[serde(default)]
    pub use_dora: bool,
    #[serde(default)]
    pub lora_dropout: f64,
    #[serde(default)]
    pub target_modules: Vec<String>,
    #[serde(default)]
    pub modules_to_save: Vec<String>,
}

/// Emitted artifact digests recorded inside `training_manifest.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ArtifactDigests {
    #[serde(default)]
    pub adapter_safetensors_sha256: Option<String>,
    #[serde(default)]
    pub merged_safetensors_header_sha256: Option<String>,
    #[serde(default)]
    pub adapter_bytes: Option<u64>,
    #[serde(default)]
    pub calibration_sha256: Option<String>,
    /// A direct classifier's `direct_head.safetensors`.
    #[serde(default)]
    pub direct_head_sha256: Option<String>,
}

/// `chunking` in `training_manifest.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainedChunking {
    pub strategy: super::ChunkStrategy,
    #[serde(default)]
    pub max_windows: usize,
}

/// Cryptographic provenance, hyperparameters, and metrics emitted by `train.py`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingManifest {
    pub manifest_version: String,
    pub run_id: String,
    pub status: String,
    #[serde(default)]
    pub created_by_lemmata_version: String,
    #[serde(default)]
    pub git_commit: Option<String>,
    #[serde(default)]
    pub base_model: BaseModelProvenance,
    #[serde(default)]
    pub schema: SchemaProvenance,
    #[serde(default)]
    pub dataset_provenance: DatasetProvenance,
    #[serde(default)]
    pub method: MethodProvenance,
    #[serde(default)]
    pub hyperparameters: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub results: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub environment: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub artifacts: ArtifactDigests,
    /// How train.py sliced long text; inference slices the same way.
    #[serde(default)]
    pub chunking: Option<TrainedChunking>,
    /// Every other field, such as `preprocessor`, so that `finetune merge` keeps it.
    #[serde(flatten)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

impl TrainingManifest {
    /// Load `training_manifest.json` from a directory or direct JSON file path.
    pub fn load(path: &Path) -> Result<Self> {
        let p = if path.is_dir() {
            path.join("training_manifest.json")
        } else {
            path.to_path_buf()
        };
        let raw = std::fs::read_to_string(&p)
            .with_context(|| format!("Failed to read {}", p.display()))?;
        serde_json::from_str(&raw)
            .map_err(plain_error)
            .and_then(Self::from_json)
            .with_context(|| format!("Malformed training manifest in {}", p.display()))
    }

    /// Refuses control characters: a manifest can come from another machine, and a terminal obeys
    /// what commands print of it. The questions, the results by question, and the extra fields,
    /// such as the preprocessor, hold the user's own text. That can have several lines, and is not
    /// printed as it is.
    pub(crate) fn from_json(json: serde_json::Value) -> Result<Self> {
        let manifest: Self = serde_json::from_value(json).map_err(plain_error)?;
        let mut printed = manifest.clone();
        printed.schema.questions.clear();
        printed.results.clear();
        printed.extra.clear();
        if !is_plain(&serde_json::to_value(printed)?) {
            bail!(
                "It has control characters, which lemmata never writes there, so do not trust it. Copy the artifacts again, or train again"
            );
        }
        Ok(manifest)
    }

    /// The `training_manifest.json` in `dir`, if there is one. One that cannot be read is an
    /// error: the checks that need it would be skipped without a word.
    pub fn load_if_present(dir: &Path) -> Result<Option<Self>> {
        let path = dir.join("training_manifest.json");
        if !path.try_exists()? {
            return Ok(None);
        }
        let malformed = || {
            format!(
                "Malformed training manifest in {}. The file is damaged. Copy the artifacts again",
                path.display()
            )
        };
        let raw = std::fs::read(&path).with_context(malformed)?;
        let json: serde_json::Value = serde_json::from_slice(&raw)
            .map_err(plain_error)
            .with_context(malformed)?;
        // Another tool's file of that name, as an `hf:` download can have.
        if json.get("manifest_version").is_none() {
            return Ok(None);
        }
        Self::from_json(json).map(Some).with_context(malformed)
    }

    /// Load `training_manifest.json` if present and valid in `dir`.
    pub fn load_opt(dir: &Path) -> Option<Self> {
        Self::load(dir).ok()
    }
}

/// The filter of the trained texts in the artifacts `dir`, by the `name` that their manifest gives.
/// It must be a file there, because a manifest can come from another machine.
pub(crate) fn trained_inputs_filter(dir: &Path, name: Option<&str>) -> Result<PathBuf> {
    let name = name.unwrap_or("trained_inputs.sha256.bin");
    if Path::new(name).file_name() != Some(name.as_ref()) {
        bail!(
            "The training_manifest.json in {} names {name:?} as trained_inputs_filter_file, and that must be the name of a file beside it. Do not trust it: copy the artifacts again, or train again",
            dir.display()
        );
    }
    Ok(dir.join(name))
}

/// `error` without control characters: serde_json quotes a value that it does not know.
fn plain_error(error: serde_json::Error) -> anyhow::Error {
    anyhow!("{}", clean(&error.to_string()))
}

/// Whether a terminal shows each name and text in `value` as one line, and obeys none of them.
fn is_plain(value: &serde_json::Value) -> bool {
    use serde_json::Value;
    match value {
        Value::String(s) => clean(s) == *s,
        Value::Array(items) => items.iter().all(is_plain),
        Value::Object(fields) => fields.iter().all(|(k, v)| clean(k) == *k && is_plain(v)),
        _ => true,
    }
}

/// Compute streaming SHA-256 hex digest of a file on disk.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file =
        File::open(path).with_context(|| format!("Failed to open file {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// Unified model target combining a canonical `Checkpoint` architecture archetype with
/// an optional standalone local checkpoint directory and/or PEFT adapter directory.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ModelSpec {
    pub family: Checkpoint,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_dir: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter_dir: Option<PathBuf>,
    /// A model on a server, with `family` [`Checkpoint::Remote`]. Never read from a file.
    #[serde(skip)]
    pub remote: Option<RemoteSpec>,
}

impl From<Checkpoint> for ModelSpec {
    fn from(family: Checkpoint) -> Self {
        Self::from_checkpoint(family)
    }
}

impl ModelSpec {
    pub fn from_checkpoint(family: Checkpoint) -> Self {
        Self {
            family,
            model_dir: None,
            adapter_dir: None,
            remote: None,
        }
    }

    /// True when pointing at a custom local model directory or a PEFT adapter.
    pub fn is_custom_or_adapted(&self) -> bool {
        self.model_dir.is_some() || self.adapter_dir.is_some()
    }

    /// A stock model as downloaded: no adapter, no weights that a fine-tune wrote, and not on a
    /// server, where nobody knows that.
    pub fn is_zero_shot(&self) -> bool {
        self.remote.is_none()
            && self.adapter_dir.is_none()
            && !self
                .base_weights_dir()
                .join("training_manifest.json")
                .exists()
    }

    /// Directory holding the base `model.safetensors`.
    pub fn base_weights_dir(&self) -> PathBuf {
        self.model_dir
            .clone()
            .unwrap_or_else(|| self.family.local_dir())
    }

    /// Directory holding the active calibration / `rl_agent_config.json` / manifest metadata.
    pub fn active_config_dir(&self) -> PathBuf {
        self.adapter_dir
            .clone()
            .or_else(|| self.model_dir.clone())
            .unwrap_or_else(|| self.family.local_dir())
    }

    /// Stable human-readable and receipt-safe model identifier.
    ///
    /// For custom local checkpoints and PEFT adapters, appends `@` and the first 12 hex digits of
    /// [`Self::portable_fingerprint`] over the calibration that training fitted too, so
    /// `DecisionResult.model` and signed `DecisionReceipt`s bind cryptographically to the exact
    /// base header, adapter weights, and calibration.
    /// A model on a server has its identity, `remote:<server>:<model>:<revision>`.
    pub fn display_model_id(&self) -> String {
        self.display_id_over(self.recorded_weights().as_deref())
    }

    /// [`Self::display_model_id`] of lemmata 0.1.6, without the SHA-256 of the base weights.
    pub(crate) fn display_model_id_v016(&self) -> String {
        self.display_id_over(None)
    }

    fn display_id_over(&self, weights: Option<&str>) -> String {
        if self.remote.is_some() {
            // `resolve_or_connect` did connect, so this does not fail.
            let identity = self.portable_fingerprint();
            return identity.unwrap_or_else(|_| self.family.repo_id().to_string());
        }
        if !self.is_custom_or_adapted() {
            return self.family.repo_id().to_string();
        }
        let whole = self
            .fingerprint_v1()
            .and_then(|v1| self.fingerprint_v2(&v1, weights, true));
        self.display_id_with(whole.ok().as_deref())
    }

    fn display_id_with(&self, fingerprint: Option<&str>) -> String {
        let short_sha = fingerprint
            .map(|fp| {
                let digits = if fp.starts_with("v2:") { 15 } else { 12 };
                format!("@{}", &fp[..digits.min(fp.len())])
            })
            .unwrap_or_default();
        if !self.is_custom_or_adapted() {
            return format!("{}{short_sha}", self.family.repo_id());
        }
        let active_dir = self.active_config_dir();
        if let Some(manifest) = TrainingManifest::load_opt(&active_dir)
            && !manifest.run_id.is_empty()
        {
            let base = if !manifest.base_model.repo_id.is_empty() {
                manifest.base_model.repo_id
            } else {
                self.family.repo_id().to_string()
            };
            return format!("{base}+ft:{}{short_sha}", manifest.run_id);
        }
        match (&self.model_dir, &self.adapter_dir) {
            (None, None) => self.family.repo_id().to_string(),
            (Some(mdir), None) => {
                let name = mdir
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("custom");
                format!("local:{name}{short_sha}")
            }
            (_, Some(adir)) => {
                let base = match &self.model_dir {
                    Some(mdir) => format!(
                        "local:{}",
                        mdir.file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("custom")
                    ),
                    None => self.family.repo_id().to_string(),
                };
                let name = adir
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("adapter");
                format!("{base}+adapter:{name}{short_sha}")
            }
        }
    }

    /// Machine-independent SHA-256 fingerprint over the base's safetensors header and the SHA-256
    /// that its download recorded, the adapter weights, a direct classifier's heads, and
    /// `training_manifest.json`. To check one that a file recorded, call [`Self::is_recorded_as`].
    ///
    /// Probes and OOD profiles record it. They read embeddings, so it leaves out the calibration
    /// that `calibrate --persist-to-model` replaces. Policies and ensembles weigh calibrated
    /// probabilities, and record [`Self::display_model_id`], which covers it.
    pub fn portable_fingerprint(&self) -> Result<String> {
        if let Some(remote) = &self.remote {
            return Ok(shared(remote)?.identity().to_string());
        }
        let weights = self.recorded_weights();
        self.fingerprint_v2(&self.fingerprint_v1()?, weights.as_deref(), false)
    }

    /// The fingerprint that models with one shape of base weights share. It does not depend on
    /// how the weights came here.
    pub(crate) fn shape_fingerprint(&self) -> Result<String> {
        self.fingerprint_v2(&self.fingerprint_v1()?, None, false)
    }

    /// Whether `recorded`, a fingerprint or a model id that a file kept, is this model's. Files
    /// from older versions, or from a model that no download recorded, hold ones that leave the
    /// training manifest or the SHA-256 of the base weights out. Those still count, with one
    /// notice per process.
    pub fn is_recorded_as(&self, recorded: &str) -> Result<bool> {
        if self.remote.is_some() {
            return Ok(recorded == self.portable_fingerprint()?);
        }
        let is_built_in = !self.is_custom_or_adapted();
        if is_built_in && recorded == self.family.repo_id() {
            return Ok(true);
        }
        let v1 = self.fingerprint_v1()?;
        let is_over = |weights: Option<&str>| -> Result<bool> {
            let id = self.fingerprint_v2(&v1, weights, !is_built_in)?;
            Ok(recorded == self.display_id_with(Some(&id))
                || recorded == self.fingerprint_v2(&v1, weights, false)?)
        };
        let weights = self.recorded_weights();
        if is_over(weights.as_deref())? {
            return Ok(true);
        }
        let is_older = recorded == v1
            || recorded == self.display_id_with(Some(&v1))
            || (weights.is_some() && is_over(None)?);
        if !is_older {
            // A copy without the record of the download: only the weights themselves tell.
            let read = super::home::weights_sha256;
            return match weights.is_none().then(|| self.base_weights_sha256(read)) {
                Some(Some(sha)) => is_over(Some(&sha)),
                _ => Ok(false),
            };
        }
        static NOTICE: Once = Once::new();
        NOTICE.call_once(|| {
            let _ = crate::ui::term::eprint_status(&format!(
                "A file names {} by an older fingerprint, which does not cover its training manifest or the content of its base weights. It still matches. If the model changed since, fit that file again.",
                self.display_model_id()
            ));
        });
        Ok(true)
    }

    /// The SHA-256 of the base weights, from the record of their download.
    fn recorded_weights(&self) -> Option<String> {
        self.base_weights_sha256(super::home::recorded_weights)
    }

    /// What `sha256` says of the directory of the base weights. `route` scores with two models.
    fn base_weights_sha256(&self, sha256: impl Fn(&Path) -> Option<String>) -> Option<String> {
        match (self.family, &self.model_dir) {
            (Checkpoint::AutoRoute, None) => [Checkpoint::English, Checkpoint::Multilingual]
                .iter()
                .map(|part| sha256(&part.local_dir()))
                .collect(),
            _ => sha256(&self.base_weights_dir()),
        }
    }

    fn fingerprint_v2(
        &self,
        v1: &str,
        weights: Option<&str>,
        with_calibration: bool,
    ) -> Result<String> {
        let mut h = Sha256::new();
        h.update(v1.as_bytes());
        if let Some(sha) = weights {
            h.update(b"|base_sha:");
            h.update(sha.as_bytes());
        }
        let path = self.active_config_dir().join("training_manifest.json");
        if path.exists() {
            let mut text = std::fs::read_to_string(&path)?;
            if !with_calibration
                && let Some(sha) = TrainingManifest::load(&path)?.artifacts.calibration_sha256
                && !sha.is_empty()
            {
                text = text.replace(&sha, "");
            }
            h.update(b"|training_manifest.json:");
            h.update(text.as_bytes());
        }
        let hex: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
        Ok(format!("v2:{hex}"))
    }

    /// The fingerprint of lemmata 0.1.5 and older. Its formula must not change.
    fn fingerprint_v1(&self) -> Result<String> {
        let mut h = Sha256::new();
        h.update(self.family.repo_id().as_bytes());
        let base_st = self.base_weights_dir().join("model.safetensors");
        if base_st.exists() {
            h.update(b"|base_hdr:");
            h.update(safetensors_header_sha256(&base_st)?.as_bytes());
        } else if let Some(mdir) = &self.model_dir {
            h.update(b"|model_dir:");
            h.update(mdir.to_string_lossy().as_bytes());
        }
        if let Some(adir) = &self.adapter_dir {
            if is_direct_classifier(adir) && !adir.join("adapter_config.json").exists() {
                // A direct classifier's full fine-tune: the encoder itself, not an adapter.
                h.update(b"|tuned_hdr:");
                h.update(safetensors_header_sha256(&adir.join("model.safetensors"))?.as_bytes());
            } else {
                let cfg_bytes =
                    std::fs::read(adir.join("adapter_config.json")).with_context(|| {
                        format!("Missing adapter_config.json in {}", adir.display())
                    })?;
                h.update(b"|adapter_cfg:");
                h.update(&cfg_bytes);
                let adapter_st = adir.join("adapter_model.safetensors");
                h.update(b"|adapter_sha:");
                h.update(sha256_file(&adapter_st)?.as_bytes());
            }
        }
        // Direct-classifier heads, beside the adapter or the fine-tuned model.
        let active = self.active_config_dir();
        for name in [HEAD_CONFIG, HEAD_WEIGHTS] {
            let path = active.join(name);
            if path.exists() {
                h.update(format!("|{name}:").as_bytes());
                h.update(sha256_file(&path)?.as_bytes());
            }
        }
        Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
    }

    /// [`Self::resolve`], or a model on a server (`URL|model[|revision]`), for a name that the user
    /// typed. A name from a file goes to [`Self::resolve_in_file`].
    pub fn resolve_or_connect(checkpoint_arg: &str, adapter_arg: Option<&Path>) -> Result<Self> {
        let Some(remote) = RemoteSpec::parse(checkpoint_arg)? else {
            return Self::resolve(checkpoint_arg, adapter_arg);
        };
        if adapter_arg.is_some() {
            bail!(
                "--adapter needs the weights of its base, and {remote} is on a server. Serve the merged model from `lemmata finetune merge`, and name that one"
            );
        }
        // Connects now, so that a server that is down stops the command before it does work.
        shared(&remote)?;
        Ok(Self {
            remote: Some(remote),
            ..Self::from_checkpoint(Checkpoint::Remote)
        })
    }

    /// [`Self::resolve_or_connect`] for a name in `file`, which does not choose a server unless the
    /// user allows it.
    pub fn resolve_in_file(spec: &str, file: &Path) -> Result<Self> {
        check_in_file(spec, file)?;
        Self::resolve_or_connect(spec, None)
    }

    /// Resolve CLI `--checkpoint <slug|dir|hf:<org>/<repo>|base+adapter>` and optional
    /// `--adapter <dir>` to a model lemmata can classify with: a base encoder without a task
    /// head is refused, with the command that fine-tunes it.
    pub fn resolve(checkpoint_arg: &str, adapter_arg: Option<&Path>) -> Result<Self> {
        let spec = Self::locate(checkpoint_arg, adapter_arg)?;
        if spec.adapter_dir.is_none() && spec.model_dir.as_deref().is_some_and(is_base_encoder) {
            let arg = checkpoint_arg.trim();
            bail!(
                "{arg} is a base encoder without a task head; fine-tune it with `lemmata finetune run -c {arg} --split-dir <splits> --schema <schema.json>`, then pass `--adapter <run>/artifacts`"
            );
        }
        Ok(spec)
    }

    /// [`Self::resolve`] without the task-head check, for commands that inspect or fine-tune a
    /// model rather than classify with it.
    pub fn locate(checkpoint_arg: &str, adapter_arg: Option<&Path>) -> Result<Self> {
        let given = CHECKPOINT_GIVEN.load(Ordering::Relaxed);
        Self::locate_with(checkpoint_arg, adapter_arg, given, allow_base_mismatch())
    }

    /// The `-c` and `--adapter` that gave this model as one argument, which the ledger records and
    /// `-c` takes.
    pub fn as_arg(&self, checkpoint: &str, adapter: Option<&Path>) -> String {
        let checkpoint = checkpoint.trim();
        let Some(adapter) = adapter else {
            return checkpoint.to_string();
        };
        // `-c` kept its default, and the adapter was trained on another base, which it names.
        let other_base = self.family != Checkpoint::English || self.model_dir.is_some();
        if other_base && checkpoint.eq_ignore_ascii_case("english") {
            return self.active_config_dir().display().to_string();
        }
        format!("{checkpoint}+{}", adapter.display())
    }

    /// [`Self::locate`], with what [`set_checkpoint_given`] and [`set_allow_base_mismatch`] set.
    fn locate_with(
        checkpoint_arg: &str,
        adapter_arg: Option<&Path>,
        given: bool,
        allow: bool,
    ) -> Result<Self> {
        let trimmed = checkpoint_arg.trim();
        if let Some(remote) = RemoteSpec::parse(trimmed)? {
            bail!("{remote} is on a server, and this needs the weights. Use a local model");
        }

        // Support inline `base+adapter_dir` specification (e.g. in `compare` or `experiment`).
        if adapter_arg.is_none()
            && let Some((lhs, rhs)) = trimmed.split_once('+')
            && !lhs.is_empty()
            && !rhs.is_empty()
        {
            let rhs_path = Path::new(rhs.trim());
            if rhs_path.exists() || rhs.contains('/') || rhs.contains('\\') || rhs.starts_with('.')
            {
                // Its base is written out, also when it is the default of `-c`.
                return Self::locate_with(lhs.trim(), Some(rhs_path), true, allow);
            }
        }

        // First try canonical checkpoint slug if it doesn't look like an explicit filesystem path.
        let looks_like_path = trimmed.contains('/')
            || trimmed.contains('\\')
            || trimmed.starts_with('.')
            || Path::new(trimmed).exists();

        let mut model_dir: Option<PathBuf> = None;
        let mut inline_adapter_dir: Option<PathBuf> = None;

        let parsed_ckpt = if let Some(hf) = HfRepo::parse(trimmed)? {
            let dir = hf.local_dir();
            hf.verify_download(&dir)?;
            let detected = detect_checkpoint_family(&dir)?;
            model_dir = Some(dir);
            Some(detected)
        } else if let Ok(ckpt) = Checkpoint::from_str(trimmed) {
            Some(ckpt)
        } else if looks_like_path {
            let raw_path = Path::new(trimmed);
            let dir = if raw_path.is_file() {
                raw_path
                    .parent()
                    .map(Path::to_path_buf)
                    .ok_or_else(|| anyhow!("Invalid model file path: {}", raw_path.display()))?
            } else {
                raw_path.to_path_buf()
            };
            if !dir.exists() {
                bail!(
                    "Model or adapter directory does not exist: {}",
                    dir.display()
                );
            }
            // `--merge-full` leaves merged weights beside a direct classifier's adapter. The
            // directory stays an adapter on its base: loading the adapter over the merged
            // weights would apply it twice.
            if dir.join("adapter_config.json").exists()
                && (!dir.join("model.safetensors").exists() || is_direct_classifier(&dir))
            {
                inline_adapter_dir = Some(dir);
                None
            } else {
                let detected = detect_checkpoint_family(&dir)?;
                model_dir = Some(dir);
                Some(detected)
            }
        } else {
            return Err(anyhow!("{}", Checkpoint::from_str(trimmed).unwrap_err()));
        };

        let effective_adapter = match (inline_adapter_dir, adapter_arg) {
            (Some(a), Some(b)) if a != b => bail!(
                "Conflicting adapter directories: '{}' in --checkpoint vs '{}' in --adapter",
                a.display(),
                b.display()
            ),
            (Some(a), _) => Some(a),
            (None, Some(b)) => Some(normalize_adapter_dir(b)?),
            (None, None) => None,
        };

        for dir in [&model_dir, &effective_adapter].into_iter().flatten() {
            if let Some(manifest) = TrainingManifest::load_if_present(dir)? {
                refuse_stale_artifact(dir, &manifest)?;
            }
        }
        let Some(adir) = effective_adapter else {
            return Ok(Self {
                family: parsed_ckpt.unwrap_or(Checkpoint::English),
                model_dir,
                adapter_dir: None,
                remote: None,
            });
        };
        if parsed_ckpt == Some(Checkpoint::AutoRoute) {
            bail!("Cannot attach a PEFT --adapter to dynamic meta-router checkpoint 'route'");
        }
        let whole = is_whole_model(&adir);
        if !whole {
            validate_adapter_directory(&adir)?;
        }
        let manifest = TrainingManifest::load_if_present(&adir)?;
        // `-c` kept its default, so the base is the one the adapter names.
        let by_default = !given && trimmed.eq_ignore_ascii_case("english");
        // Trained on an hf: base: that download is the base, unless -c names one.
        if !whole
            && model_dir.is_none()
            && (parsed_ckpt.is_none() || by_default)
            && let Some(m) = &manifest
            && let Ok(Some(hf)) = HfRepo::parse(&m.base_model.checkpoint_slug)
        {
            return Self::locate_with(&hf.to_string(), Some(&adir), given, allow);
        }

        // Checkpoints share backbones, so an adapter loads on the wrong one and answers garbage.
        // Compare the names first: they need no download. A directory in -c has no name.
        let named = match HfRepo::parse(trimmed)? {
            Some(hf) => Some(hf.repo_id()),
            None if model_dir.is_none() && !by_default => {
                parsed_ckpt.map(|c| c.repo_id().to_string())
            }
            None => None,
        };
        if let (Some(named), Some((slug, repo))) = (named, recorded_base(&adir, manifest.as_ref()))
            && !named.eq_ignore_ascii_case(&repo)
        {
            let what = format!(
                "'{}' was trained on {repo}, not on {named}: pass -c {slug}",
                adir.display()
            );
            base_mismatch(&what, allow)?;
        }
        if whole {
            return Ok(Self {
                family: detect_checkpoint_family(&adir)?,
                model_dir: Some(adir),
                adapter_dir: None,
                remote: None,
            });
        }

        let family = match (parsed_ckpt, infer_base_checkpoint_from_adapter(&adir)) {
            (Some(_), Some(inf)) if by_default => inf,
            (Some(ckpt), Some(inf))
                if head_paradigm_for(ckpt) != head_paradigm_for(inf)
                    || ckpt.backbone() != inf.backbone() =>
            {
                bail!(
                    "Adapter in '{}' was trained on {} ({}), which is incompatible with -c {} ({})",
                    adir.display(),
                    inf.repo_id(),
                    inf.backbone(),
                    ckpt.repo_id(),
                    ckpt.backbone()
                )
            }
            (Some(ckpt), _) => ckpt,
            (None, inf) => inf.unwrap_or(Checkpoint::English),
        };
        let spec = Self {
            family,
            model_dir,
            adapter_dir: Some(adir.clone()),
            remote: None,
        };
        // Then the weights: a directory, or another revision under the same name. A retrained base
        // has the header of the old one, so the SHA-256 of the file counts too. A direct
        // classifier's full fine-tune brings its own.
        let dir = spec.base_weights_dir();
        let base = dir.join("model.safetensors");
        if let Some(manifest) = &manifest
            && adir.join("adapter_config.json").exists()
            && base.exists()
        {
            let mut other = None;
            if let Some(trained_on) = manifest.base_model.header_sha256() {
                let here = safetensors_header_sha256(&base)?;
                other = (here != trained_on).then_some(("safetensors header", trained_on, here));
            }
            let run = manifest.extra.get("trained_as");
            if other.is_none()
                && let Some(trained_on) = run.and_then(|run| run.get("base_sha256")?.as_str())
                && let Some(here) = super::home::weights_sha256(&dir)
                && here != trained_on
            {
                other = Some(("weights SHA-256", trained_on, here));
            }
            if let Some((part, trained_on, here)) = other {
                let short = |sha: &str| sha.chars().take(12).collect::<String>();
                let what = format!(
                    "'{}' was trained on a base with {part} {}, and {} has {}: pass the base it was trained on with -c",
                    adir.display(),
                    short(trained_on),
                    base.display(),
                    short(&here)
                );
                base_mismatch(&what, allow)?;
            }
        }
        Ok(spec)
    }

    /// Parse comma-separated model specs (e.g. `"english,english+runs/ft1/artifacts,models/custom"`).
    pub fn parse_list(csv_specs: &str) -> Result<Vec<Self>> {
        let mut out = Vec::new();
        for raw in csv_specs.split(',') {
            let s = raw.trim();
            if s.is_empty() {
                continue;
            }
            out.push(Self::resolve_or_connect(s, None)?);
        }
        if out.is_empty() {
            bail!("At least one checkpoint or model directory must be specified");
        }
        Ok(out)
    }
}

fn normalize_adapter_dir(path: &Path) -> Result<PathBuf> {
    if path.is_file() {
        path.parent()
            .map(Path::to_path_buf)
            .ok_or_else(|| anyhow!("Invalid adapter file path: {}", path.display()))
    } else {
        let is_artifacts = |d: &Path| {
            d.join("adapter_config.json").exists()
                || d.join(HEAD_CONFIG).exists()
                || is_whole_model(d)
        };
        let nested = path.join("artifacts");
        if !is_artifacts(path) && is_artifacts(&nested) {
            Ok(nested)
        } else {
            Ok(path.to_path_buf())
        }
    }
}

/// Fine-tuning artifacts that hold a whole model, not an adapter: a `--method full` run's, or what
/// `finetune merge` wrote. A direct classifier's stay an `adapter_dir`, whose loader knows both.
fn is_whole_model(dir: &Path) -> bool {
    dir.join("training_manifest.json").exists()
        && dir.join("model.safetensors").exists()
        && !dir.join("adapter_config.json").exists()
        && !is_direct_classifier(dir)
}

/// The base that the artifacts in `dir` were trained on: what `-c` calls it, and its Hub repo.
fn recorded_base(dir: &Path, manifest: Option<&TrainingManifest>) -> Option<(String, String)> {
    let repo_of = |name: &str| match HfRepo::parse(name) {
        Ok(Some(hf)) => Some(hf.repo_id()),
        _ => Checkpoint::from_str(name)
            .ok()
            .map(|c| c.repo_id().to_string()),
    };
    let Some(m) = manifest else {
        // Another trainer's adapter. PEFT records any path here, so only a known name counts.
        let name = AdapterConfig::load(dir).ok()?.base_model_name_or_path?;
        return repo_of(&name).map(|repo| (name, repo));
    };
    let slug = &m.base_model.checkpoint_slug;
    let repo = match m.base_model.repo_id.as_str() {
        "" => repo_of(slug)?,
        repo => repo.to_string(),
    };
    // `-c` does not take every slug a manifest records: a newer version can have more.
    let name = repo_of(slug).map_or(&repo, |_| slug);
    Some((name.clone(), repo))
}

fn base_mismatch(what: &str, allow: bool) -> Result<()> {
    if !allow {
        bail!("{what}, or --allow-base-mismatch to load it anyway");
    }
    crate::ui::warn(&format!(
        "{what}. Loading it anyway (--allow-base-mismatch)."
    ));
    Ok(())
}

/// Refuse artifacts whose weights are not the ones their manifest describes. Runs that share a
/// directory can leave an older run's weights beside a newer manifest, and lemmata would serve
/// them under the newer run's id.
pub fn refuse_stale_artifact(dir: &Path, manifest: &TrainingManifest) -> Result<()> {
    let adapter = dir.join("adapter_model.safetensors");
    let merged = dir.join("model.safetensors");
    let run = &manifest.run_id;
    let mode = manifest.method.mode.to_ascii_lowercase();
    let paradigm = manifest.base_model.paradigm.as_str();
    let (stale, why, fix) =
        if manifest.status == "interrupted_resumable" && (adapter.exists() || merged.exists()) {
            // train.py writes this status when it stops before it exports anything.
            let left = if adapter.exists() { adapter } else { merged };
            let why = format!("run {run} stopped before it wrote any");
            (left, why, "Finish that run with --resume")
        } else if mode == "full" && adapter.exists() {
            let why = format!("run {run} trained the whole model, in model.safetensors");
            let fix = "Delete adapter_model.safetensors and adapter_config.json";
            (adapter, why, fix)
        } else if matches!(mode.as_str(), "lora" | "dora")
            && merged.exists()
            && manifest.artifacts.merged_safetensors_header_sha256
                != Some(safetensors_header_sha256(&merged)?)
        {
            let why = format!("run {run} trained a {mode} adapter and records no such file");
            (merged, why, "Delete it")
        } else if is_direct_classifier(dir) && !matches!(paradigm, "" | "direct_classifier") {
            let why = format!("run {run} trained the base's own {paradigm} head");
            let fix = "Delete it and lemmata_head_config.json";
            (dir.join(HEAD_WEIGHTS), why, fix)
        } else {
            return Ok(());
        };
    bail!(
        "{} holds the weights of an older run: {why}. {fix}, or train again into an empty directory.",
        stale.display()
    )
}

/// Validate that an adapter directory contains `adapter_config.json` and `adapter_model.safetensors`.
/// A direct classifier's directory also holds its heads, and after a full fine-tune it holds
/// `model.safetensors` in place of the adapter.
pub fn validate_adapter_directory(dir: &Path) -> Result<()> {
    if !dir.exists() {
        bail!("Adapter directory does not exist: {}", dir.display());
    }
    if is_direct_classifier(dir) {
        let heads = dir.join(HEAD_WEIGHTS);
        if !heads.exists() {
            bail!(
                "Missing {HEAD_WEIGHTS} in direct-classifier directory {}",
                dir.display()
            );
        }
        inspect_safetensors(&heads)?;
        let tuned = dir.join("model.safetensors");
        if !dir.join("adapter_config.json").exists() && tuned.exists() {
            inspect_safetensors(&tuned)?;
            return Ok(());
        }
    }
    let cfg = dir.join("adapter_config.json");
    if !cfg.exists() {
        bail!(
            "Missing adapter_config.json in adapter directory {}",
            dir.display()
        );
    }
    let st = dir.join("adapter_model.safetensors");
    if !st.exists() {
        bail!(
            "Missing adapter_model.safetensors in adapter directory {}",
            dir.display()
        );
    }
    let _ = AdapterConfig::load(dir)?;
    let _ = inspect_safetensors(&st)?;
    Ok(())
}

/// Infer the canonical `Checkpoint` base from `training_manifest.json` or `adapter_config.json`.
pub fn infer_base_checkpoint_from_adapter(adapter_dir: &Path) -> Option<Checkpoint> {
    if let Some(manifest) = TrainingManifest::load_opt(adapter_dir) {
        if let Ok(c) = Checkpoint::from_str(&manifest.base_model.checkpoint_slug) {
            return Some(c);
        }
        // An hf: base's family is whatever its download holds.
        if let Ok(Some(hf)) = HfRepo::parse(&manifest.base_model.checkpoint_slug) {
            return detect_checkpoint_family(&hf.local_dir()).ok();
        }
        if let Ok(c) = Checkpoint::from_str(&manifest.base_model.repo_id) {
            return Some(c);
        }
    }
    let cfg = AdapterConfig::load(adapter_dir).ok()?;
    let base = cfg.base_model_name_or_path?;
    if let Ok(c) = Checkpoint::from_str(&base) {
        return Some(c);
    }
    let lower = base.to_lowercase();
    if lower.contains("laya-multilingual") || lower.contains("mmbert") {
        Some(Checkpoint::Multilingual)
    } else if lower.contains("typed-decisions") {
        Some(Checkpoint::TypedDecisions)
    } else if lower.contains("laya") {
        Some(Checkpoint::English)
    } else if lower.contains("deberta") {
        Some(Checkpoint::DebertaV3ZeroShot)
    } else if lower.contains("modernbert") && lower.contains("nli") {
        Some(Checkpoint::ModernBertNli)
    } else if lower.contains("modernbert") {
        Some(Checkpoint::ModernBertZeroShot)
    } else if lower.contains("eurobert") {
        Some(Checkpoint::EuroBert)
    } else if lower.contains("neobert") {
        Some(Checkpoint::NeoBert)
    } else {
        None
    }
}

/// `model_type` in `dir`'s config.json.
pub(crate) fn config_model_type(dir: &Path) -> Option<String> {
    let config = std::fs::read_to_string(dir.join("config.json")).ok()?;
    let config: serde_json::Value = serde_json::from_str(&config).ok()?;
    config["model_type"].as_str().map(str::to_lowercase)
}

/// Whether lemmata scores with an encoder of this `model_type` only when it has a task head.
pub fn needs_task_head(model_type: &str) -> bool {
    model_type == "modernbert"
        || model_type.contains("deberta")
        || bert::MODEL_TYPES.contains(&model_type)
}

/// A ModernBERT, DeBERTa or BERT-family encoder without the classification head lemmata's NLI
/// loaders read, such as `answerdotai/ModernBERT-base` (an MLM head) or
/// `microsoft/deberta-v3-base`. It can only be served once fine-tuned. EuroBERT and NeoBERT bases
/// are served by MLM cloze instead, and direct-classifier heads beside the weights make any
/// encoder servable.
pub fn is_base_encoder(dir: &Path) -> bool {
    config_model_type(dir).is_some_and(|mt| needs_task_head(&mt))
        && !is_direct_classifier(dir)
        && inspect_safetensors(&dir.join("model.safetensors")).is_ok_and(|st| {
            !st.is_laya_compatible && !st.tensor_shapes.keys().any(|k| is_classifier_output(k))
        })
}

/// Detect the native `Checkpoint` loader family for an arbitrary local model directory.
pub fn detect_checkpoint_family(dir: &Path) -> Result<Checkpoint> {
    if super::worker::serves(dir) {
        bail!(
            "This command cannot use the model in {}: only the Python code of its authors can run it, as `lemmata classify --trust-remote-code` does",
            dir.display()
        );
    }
    if let Some(manifest) = TrainingManifest::load_if_present(dir)? {
        if let Ok(c) = Checkpoint::from_str(&manifest.base_model.checkpoint_slug) {
            return Ok(c);
        }
        if let Ok(c) = Checkpoint::from_str(&manifest.base_model.repo_id) {
            return Ok(c);
        }
    }

    if dir.join("rl_agent_config.json").exists() || dir.join("encoder/config.json").exists() {
        let rl_val = std::fs::read_to_string(dir.join("rl_agent_config.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .unwrap_or(serde_json::Value::Null);
        let enc_val = std::fs::read_to_string(dir.join("encoder/config.json"))
            .or_else(|_| std::fs::read_to_string(dir.join("config.json")))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .unwrap_or(serde_json::Value::Null);
        let vocab = enc_val
            .get("vocab_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let max_len = rl_val.get("max_len").and_then(|v| v.as_u64()).unwrap_or(0);
        if vocab >= 200_000 {
            return Ok(Checkpoint::Multilingual);
        } else if max_len >= 1024 {
            return Ok(Checkpoint::TypedDecisions);
        } else {
            return Ok(Checkpoint::English);
        }
    }

    let spec = inspect_model_directory(dir)?;
    if let Ok(c) = Checkpoint::from_str(&spec.model_id) {
        return Ok(c);
    }
    let mt = spec.model_type.to_lowercase();
    if mt == "laya" {
        if spec.vocab_size >= 200_000 {
            Ok(Checkpoint::Multilingual)
        } else {
            Ok(Checkpoint::English)
        }
    } else if mt == "deberta-v2" || mt.contains("deberta") {
        Ok(Checkpoint::DebertaV3ZeroShot)
    } else if mt == "modernbert" {
        let cfg_raw = std::fs::read_to_string(dir.join("config.json")).unwrap_or_default();
        if cfg_raw.to_lowercase().contains("neutral") {
            Ok(Checkpoint::ModernBertNli)
        } else {
            Ok(Checkpoint::ModernBertZeroShot)
        }
    } else if mt == "eurobert" {
        Ok(Checkpoint::EuroBert)
    } else if mt == "neobert" {
        Ok(Checkpoint::NeoBert)
    } else if bert::MODEL_TYPES.contains(&&*mt) {
        Ok(Checkpoint::MiniLmNli)
    } else {
        bail!(
            "Unsupported model_type '{}' in {}",
            spec.model_type,
            dir.display()
        )
    }
}

#[derive(Debug, Clone)]
struct LoraEntry {
    module_name: String,
    a_key: String,
    b_key: String,
    mag_key: Option<String>,
    is_embedding: bool,
}

#[derive(Debug)]
enum ParsedAdapterKey {
    LoraA {
        target_weight: String,
        module_name: String,
        is_embedding: bool,
    },
    LoraB {
        target_weight: String,
        module_name: String,
        is_embedding: bool,
    },
    DoraMag {
        target_weight: String,
        module_name: String,
    },
    BaseLayer {
        target_param: String,
    },
    FullOverride {
        target_param: String,
    },
    IgnoredShadow,
}

fn strip_peft_prefixes(mut key: &str) -> &str {
    while let Some(rest) = key.strip_prefix("base_model.model.") {
        key = rest;
    }
    key
}

fn strip_adapter_infix<'a>(suffix: &'a str, marker: &str) -> Option<&'a str> {
    let rest = suffix.strip_prefix(marker)?;
    if rest.is_empty() || rest == "weight" {
        return Some("");
    }
    if let Some(after_dot) = rest.strip_prefix('.') {
        if after_dot == "weight" {
            return Some("");
        }
        // `<adapter_name>.weight` or `<adapter_name>`
        if let Some((_, leaf)) = after_dot.split_once('.') {
            if leaf == "weight" {
                return Some("");
            }
        } else {
            return Some("");
        }
    }
    None
}

fn parse_adapter_key(raw_key: &str) -> ParsedAdapterKey {
    let s = strip_peft_prefixes(raw_key);

    if s.contains(".original_module.") {
        return ParsedAdapterKey::IgnoredShadow;
    }

    if let Some((module, rest)) = s.split_once(".modules_to_save.") {
        // Format: `<module>.modules_to_save.<adapter_name>.<param_leaf>`
        if let Some((_, leaf)) = rest.split_once('.') {
            return ParsedAdapterKey::FullOverride {
                target_param: format!("{module}.{leaf}"),
            };
        }
    }

    if let Some((module, rest)) = s.split_once(".base_layer.") {
        return ParsedAdapterKey::BaseLayer {
            target_param: format!("{module}.{rest}"),
        };
    }

    // Check LoRA linear & embedding markers
    for (marker, is_a, is_emb) in [
        (".lora_A", true, false),
        (".lora_B", false, false),
        (".lora_embedding_A", true, true),
        (".lora_embedding_B", false, true),
    ] {
        if let Some(idx) = s.find(marker) {
            let module = &s[..idx];
            let tail = &s[idx..];
            if strip_adapter_infix(tail, marker).is_some() {
                let target_weight = format!("{module}.weight");
                return if is_a {
                    ParsedAdapterKey::LoraA {
                        target_weight,
                        module_name: module.to_string(),
                        is_embedding: is_emb,
                    }
                } else {
                    ParsedAdapterKey::LoraB {
                        target_weight,
                        module_name: module.to_string(),
                        is_embedding: is_emb,
                    }
                };
            }
        }
    }

    if let Some(idx) = s.find(".lora_magnitude_vector") {
        let module = &s[..idx];
        let tail = &s[idx..];
        if strip_adapter_infix(tail, ".lora_magnitude_vector").is_some() {
            return ParsedAdapterKey::DoraMag {
                target_weight: format!("{module}.weight"),
                module_name: module.to_string(),
            };
        }
    }

    ParsedAdapterKey::FullOverride {
        target_param: s.to_string(),
    }
}

fn is_optional_unqueried_key(name: &str) -> bool {
    name.starts_with("act_head.")
        || name.contains(".act_head.")
        || name == "temperature"
        || name.ends_with(".temperature")
}

/// Zero-overhead `SimpleBackend` merging PEFT `LoRA` / `rsLoRA` / `DoRA` and `modules_to_save`
/// tensors into base Safetensors weights in `F32` at model load time.
pub struct PeftBackend {
    base: MmapedSafetensors,
    /// Prefix of the adapted model's tensors in the base file (see [`PeftBackend::open_under`]).
    base_prefix: String,
    adapter: MmapedSafetensors,
    cfg: AdapterConfig,
    lora: HashMap<String, LoraEntry>,
    base_layer_overrides: HashMap<String, String>,
    overrides: HashMap<String, String>,
    consumed_lora: Mutex<HashSet<String>>,
    consumed_overrides: Mutex<HashSet<String>>,
}

impl PeftBackend {
    /// Open `base_safetensors_path` and `adapter_dir`, indexing and validating all PEFT keys.
    pub fn open(base_safetensors_path: &Path, adapter_dir: &Path) -> Result<Self> {
        Self::open_under(base_safetensors_path, adapter_dir, "")
    }

    /// [`Self::open`] for an adapter trained on a sub-model that the base file stores under
    /// `base_prefix`. A direct classifier's adapter is trained on the bare encoder, so its keys
    /// are `base_model.model.layers.0…` while the base file holds `model.layers.0…`. Callers ask
    /// for the bare names, and base tensors are read from `<base_prefix><name>`.
    pub fn open_under(
        base_safetensors_path: &Path,
        adapter_dir: &Path,
        base_prefix: &str,
    ) -> Result<Self> {
        let cfg = AdapterConfig::load(adapter_dir)?;
        let adapter_st_path = if adapter_dir.is_dir() {
            adapter_dir.join("adapter_model.safetensors")
        } else {
            adapter_dir.to_path_buf()
        };
        let adapter_report = inspect_safetensors(&adapter_st_path)?;

        // SAFETY: Both safetensors files are memory-mapped read-only for model loading.
        let base = unsafe { MmapedSafetensors::new(base_safetensors_path) }.with_context(|| {
            format!(
                "Failed to mmap base weights {}",
                base_safetensors_path.display()
            )
        })?;
        let adapter = unsafe { MmapedSafetensors::new(&adapter_st_path) }.with_context(|| {
            format!(
                "Failed to mmap adapter weights {}",
                adapter_st_path.display()
            )
        })?;

        #[derive(Default)]
        struct PartialLora {
            module_name: String,
            a_key: Option<String>,
            b_key: Option<String>,
            mag_key: Option<String>,
            is_embedding: bool,
        }

        let mut partials: BTreeMap<String, PartialLora> = BTreeMap::new();
        let mut base_layer_overrides = HashMap::new();
        let mut overrides = HashMap::new();

        for raw_key in adapter_report.tensor_shapes.keys() {
            match parse_adapter_key(raw_key) {
                ParsedAdapterKey::LoraA {
                    target_weight,
                    module_name,
                    is_embedding,
                } => {
                    let entry = partials.entry(target_weight).or_default();
                    entry.module_name = module_name;
                    entry.a_key = Some(raw_key.clone());
                    entry.is_embedding = is_embedding;
                }
                ParsedAdapterKey::LoraB {
                    target_weight,
                    module_name,
                    is_embedding,
                } => {
                    let entry = partials.entry(target_weight).or_default();
                    if entry.module_name.is_empty() {
                        entry.module_name = module_name;
                    }
                    entry.b_key = Some(raw_key.clone());
                    entry.is_embedding |= is_embedding;
                }
                ParsedAdapterKey::DoraMag {
                    target_weight,
                    module_name,
                } => {
                    let entry = partials.entry(target_weight).or_default();
                    if entry.module_name.is_empty() {
                        entry.module_name = module_name;
                    }
                    entry.mag_key = Some(raw_key.clone());
                }
                ParsedAdapterKey::BaseLayer { target_param } => {
                    base_layer_overrides.insert(target_param, raw_key.clone());
                }
                ParsedAdapterKey::FullOverride { target_param } => {
                    overrides.insert(target_param, raw_key.clone());
                }
                ParsedAdapterKey::IgnoredShadow => {}
            }
        }

        let mut lora = HashMap::with_capacity(partials.len());
        for (target_weight, p) in partials {
            let a_key = p.a_key.ok_or_else(|| {
                anyhow!(
                    "Incomplete LoRA adapter in {}: missing lora_A for '{}'",
                    adapter_st_path.display(),
                    target_weight
                )
            })?;
            let b_key = p.b_key.ok_or_else(|| {
                anyhow!(
                    "Incomplete LoRA adapter in {}: missing lora_B for '{}'",
                    adapter_st_path.display(),
                    target_weight
                )
            })?;
            if cfg.is_dora() && p.mag_key.is_none() {
                bail!(
                    "DoRA adapter in {} is missing lora_magnitude_vector for '{}'",
                    adapter_st_path.display(),
                    target_weight
                );
            }
            lora.insert(
                target_weight,
                LoraEntry {
                    module_name: p.module_name,
                    a_key,
                    b_key,
                    mag_key: p.mag_key,
                    is_embedding: p.is_embedding,
                },
            );
        }

        if lora.is_empty() && overrides.is_empty() {
            bail!(
                "Adapter {} contains no recognizable LoRA or modules_to_save tensors",
                adapter_st_path.display()
            );
        }

        Ok(Self {
            base,
            base_prefix: base_prefix.to_string(),
            adapter,
            cfg,
            lora,
            base_layer_overrides,
            overrides,
            consumed_lora: Mutex::new(HashSet::new()),
            consumed_overrides: Mutex::new(HashSet::new()),
        })
    }

    /// Construct a `VarBuilder` backed by an `Arc<PeftBackend>` so the caller can run
    /// `verify_all_consumed()` after model construction completes.
    pub fn into_var_builder(self: &Arc<Self>, dtype: DType, dev: &Device) -> VarBuilder<'static> {
        VarBuilder::from_backend(
            Box::new(SharedPeftBackend(Arc::clone(self))),
            dtype,
            dev.clone(),
        )
    }

    /// Number of LoRA/DoRA adapted weight matrices in this adapter.
    pub fn lora_count(&self) -> usize {
        self.lora.len()
    }

    /// Number of full-tensor `modules_to_save` / bias overrides in this adapter.
    pub fn override_count(&self) -> usize {
        self.overrides.len()
    }

    /// Verify that every LoRA module and `modules_to_save` tensor in `adapter_model.safetensors`
    /// was actually consumed when loading the target model.
    pub fn verify_all_consumed(&self) -> Result<()> {
        let used_lora = self
            .consumed_lora
            .lock()
            .map_err(|_| anyhow!("PeftBackend consumed_lora lock poisoned"))?;
        let used_ov = self
            .consumed_overrides
            .lock()
            .map_err(|_| anyhow!("PeftBackend consumed_overrides lock poisoned"))?;

        let mut unused: Vec<&str> = self
            .lora
            .keys()
            .filter(|k| !used_lora.contains(*k) && !is_optional_unqueried_key(k))
            .map(String::as_str)
            .chain(
                self.overrides
                    .keys()
                    .filter(|k| {
                        !self.lora.contains_key(*k)
                            && !used_ov.contains(*k)
                            && !is_optional_unqueried_key(k)
                    })
                    .map(String::as_str),
            )
            .collect();
        unused.sort_unstable();

        if !unused.is_empty() {
            let preview: Vec<&str> = unused.iter().copied().take(8).collect();
            bail!(
                "Adapter architecture mismatch: {} adapter tensor(s) were not matched by the base model (e.g. {:?}). Verify that `--checkpoint` matches the base model the adapter was trained on.",
                unused.len(),
                preview
            );
        }
        Ok(())
    }

    fn load_merged(&self, name: &str, dtype: DType, dev: &Device) -> candle_core::Result<Tensor> {
        // 1. Direct full-tensor override (`modules_to_save` or trained bias) when no LoRA targets `name`.
        if !self.lora.contains_key(name)
            && let Some(raw_ov) = self.overrides.get(name)
        {
            if let Ok(mut guard) = self.consumed_overrides.lock() {
                guard.insert(name.to_string());
            }
            return self.adapter.load(raw_ov, dev)?.to_dtype(dtype);
        }

        // 2. Load base weight (preferring `base_layer` in adapter if present, else base safetensors).
        let base_tensor = if let Some(raw_base) = self.base_layer_overrides.get(name) {
            self.adapter.load(raw_base, dev)?
        } else if let Some(raw_ov) = self.overrides.get(name) {
            if let Ok(mut guard) = self.consumed_overrides.lock() {
                guard.insert(name.to_string());
            }
            self.adapter.load(raw_ov, dev)?
        } else {
            self.base
                .load(&format!("{}{name}", self.base_prefix), dev)?
        };

        let Some(entry) = self.lora.get(name) else {
            return base_tensor.to_dtype(dtype);
        };

        if let Ok(mut guard) = self.consumed_lora.lock() {
            guard.insert(name.to_string());
        }

        // Perform all LoRA / rsLoRA / DoRA arithmetic in F32 for numerical parity with PyTorch.
        let w = base_tensor.to_dtype(DType::F32)?;
        let a = self.adapter.load(&entry.a_key, dev)?.to_dtype(DType::F32)?;
        let b = self.adapter.load(&entry.b_key, dev)?.to_dtype(DType::F32)?;
        let r = a.dim(0)?;
        let scale = self
            .cfg
            .scaling_for(&entry.module_name, r)
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;

        let use_dora = self.cfg.is_dora() || entry.mag_key.is_some();

        let merged_f32 = if entry.is_embedding {
            // Embedding w: (vocab, dim), lora_embedding_A: (r, vocab), lora_embedding_B: (dim, r)
            let delta = (a.t()?.contiguous()?.matmul(&b.t()?.contiguous()?)? * scale)?;
            let v = (&w + &delta)?;
            if use_dora {
                let mag_key = entry.mag_key.as_deref().ok_or_else(|| {
                    candle_core::Error::Msg(format!(
                        "DoRA missing lora_magnitude_vector for {name}"
                    ))
                })?;
                let m = self
                    .adapter
                    .load(mag_key, dev)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?;
                // Embedding output features correspond to dim=1 (`dim`), or vocab rows if m matches vocab.
                if m.elem_count() == v.dim(0)? {
                    let norm = v.sqr()?.sum_keepdim(1)?.sqrt()?.clamp(1e-12f32, f32::MAX)?;
                    let factor = m.reshape((v.dim(0)?, 1))?.broadcast_div(&norm)?;
                    v.broadcast_mul(&factor)?
                } else {
                    let norm = v.sqr()?.sum_keepdim(0)?.sqrt()?.clamp(1e-12f32, f32::MAX)?;
                    let factor = m.reshape((1, v.dim(1)?))?.broadcast_div(&norm)?;
                    v.broadcast_mul(&factor)?
                }
            } else {
                v
            }
        } else {
            // Linear w: (d_out, d_in) when !fan_in_fan_out; (d_in, d_out) when fan_in_fan_out.
            // B @ A is always (d_out, d_in).
            let ba_scaled = (b.matmul(&a)? * scale)?;
            let w_oriented = if self.cfg.fan_in_fan_out {
                w.t()?.contiguous()?
            } else {
                w
            };
            let v = (&w_oriented + &ba_scaled)?;
            let v_final = if use_dora {
                let mag_key = entry.mag_key.as_deref().ok_or_else(|| {
                    candle_core::Error::Msg(format!(
                        "DoRA missing lora_magnitude_vector for {name}"
                    ))
                })?;
                let m = self
                    .adapter
                    .load(mag_key, dev)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?;
                let d_out = v.dim(0)?;
                if m.elem_count() != d_out {
                    return Err(candle_core::Error::Msg(format!(
                        "DoRA magnitude vector length {} does not match out_features {} for '{}'",
                        m.elem_count(),
                        d_out,
                        name
                    )));
                }
                // PyTorch `dora.py`: `weight_norm = torch.linalg.norm(weight, dim=1)`
                let row_norm = v.sqr()?.sum_keepdim(1)?.sqrt()?.clamp(1e-12f32, f32::MAX)?;
                let factor = m.reshape((d_out, 1))?.broadcast_div(&row_norm)?;
                v.broadcast_mul(&factor)?
            } else {
                v
            };
            if self.cfg.fan_in_fan_out {
                v_final.t()?.contiguous()?
            } else {
                v_final
            }
        };

        merged_f32.to_dtype(dtype)
    }
}

impl SimpleBackend for PeftBackend {
    fn get(
        &self,
        s: Shape,
        name: &str,
        _: candle_nn::Init,
        dtype: DType,
        dev: &Device,
    ) -> candle_core::Result<Tensor> {
        let tensor = self.load_merged(name, dtype, dev)?;
        if tensor.shape() != &s {
            return Err(candle_core::Error::UnexpectedShape {
                msg: format!("shape mismatch for {name}"),
                expected: s,
                got: tensor.shape().clone(),
            }
            .bt());
        }
        Ok(tensor)
    }

    fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> candle_core::Result<Tensor> {
        self.load_merged(name, dtype, dev)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.overrides.contains_key(name)
            || self.base_layer_overrides.contains_key(name)
            || self
                .base
                .get(&format!("{}{name}", self.base_prefix))
                .is_ok()
    }
}

/// Newtype wrapper satisfying Rust's orphan rule for `Arc<PeftBackend>`.
#[derive(Clone)]
pub struct SharedPeftBackend(pub Arc<PeftBackend>);

impl SimpleBackend for SharedPeftBackend {
    fn get(
        &self,
        s: Shape,
        name: &str,
        h: candle_nn::Init,
        dtype: DType,
        dev: &Device,
    ) -> candle_core::Result<Tensor> {
        self.0.get(s, name, h, dtype, dev)
    }

    fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> candle_core::Result<Tensor> {
        self.0.get_unchecked(name, dtype, dev)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.0.contains_tensor(name)
    }
}

/// Summary report emitted by `merge_adapter_to_dir`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MergeReport {
    pub base_dir: PathBuf,
    pub adapter_dir: PathBuf,
    pub output_dir: PathBuf,
    pub total_tensors_written: usize,
    pub lora_tensors_merged: usize,
    pub override_tensors_applied: usize,
    pub merged_file_bytes: u64,
    pub merged_header_sha256: String,
}

fn parse_safetensors_dtype(dtype_str: &str) -> DType {
    match dtype_str.to_ascii_uppercase().as_str() {
        "BF16" => DType::BF16,
        "F16" => DType::F16,
        "F64" => DType::F64,
        "I64" => DType::I64,
        "U32" => DType::U32,
        "U8" => DType::U8,
        _ => DType::F32,
    }
}

/// Delete what `path` names, if anything, so that the next write makes a new file. Writing into a
/// link would change the file of another directory, such as the Hugging Face cache.
pub(super) fn unlink(path: &Path) -> Result<()> {
    match std::fs::remove_file(path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            Err(e).with_context(|| format!("Failed to replace {}", path.display()))
        }
        _ => Ok(()),
    }
}

fn copy_if_exists(src: &Path, dst: &Path) -> Result<()> {
    if src.is_file() {
        unlink(dst)?;
        std::fs::copy(src, dst)
            .with_context(|| format!("Failed to copy {} to {}", src.display(), dst.display()))?;
    }
    Ok(())
}

fn copy_subdir_files_if_exists(src_dir: &Path, dst_dir: &Path) -> Result<()> {
    if !src_dir.is_dir() {
        return Ok(());
    }
    if dst_dir.is_symlink() {
        unlink(dst_dir)?;
    }
    std::fs::create_dir_all(dst_dir)?;
    for entry in std::fs::read_dir(src_dir)? {
        let entry = entry?;
        copy_if_exists(&entry.path(), &dst_dir.join(entry.file_name()))?;
    }
    Ok(())
}

/// What fine-tuning artifacts hold beside the weights and the manifest.
const ARTIFACT_FILES: [&str; 6] = [
    "config.json",
    "rl_agent_config.json",
    "lemmata_calibration.json",
    "trained_inputs.sha256.bin",
    HEAD_CONFIG,
    HEAD_WEIGHTS,
];

/// Merge a PEFT adapter (`adapter_dir`) into the standalone base checkpoint (`base_dir`) and
/// write a complete standalone checkpoint directory to `output_dir`. A direct classifier's
/// directory also gets its heads.
pub fn merge_adapter_to_dir(
    base_dir: &Path,
    adapter_dir: &Path,
    output_dir: &Path,
    force_f32: bool,
) -> Result<MergeReport> {
    let base_st_path = base_dir.join("model.safetensors");
    if !base_st_path.exists() {
        bail!(
            "Base checkpoint weights not found at {}. Run `lemmata models download <model>` first.",
            base_st_path.display()
        );
    }
    validate_adapter_directory(adapter_dir)?;
    let manifest = TrainingManifest::load_if_present(adapter_dir)?;
    super::home::refuse_hf_cache(output_dir)?;
    std::fs::create_dir_all(output_dir)
        .with_context(|| format!("Failed to create output directory {}", output_dir.display()))?;
    // Copying a base's file onto itself empties it, and an adapter left beside the merged
    // weights would apply twice.
    if output_dir.canonicalize()? == base_dir.canonicalize()?
        || output_dir.join("adapter_config.json").exists()
        || output_dir.join("adapter_model.safetensors").exists()
    {
        bail!(
            "Cannot merge into {}: it holds the base or an adapter. Choose another output directory.",
            output_dir.display()
        );
    }

    let base_report = inspect_safetensors(&base_st_path)?;
    let adapter_report = inspect_safetensors(&adapter_dir.join("adapter_model.safetensors"))?;
    // A direct classifier's adapter names the bare encoder's tensors.
    let prefix = if is_direct_classifier(adapter_dir) {
        encoder_prefix(base_dir)?
    } else {
        String::new()
    };
    let peft = PeftBackend::open_under(&base_st_path, adapter_dir, &prefix)?;
    let dev = Device::Cpu;

    let mut merged: HashMap<String, Tensor> =
        HashMap::with_capacity(base_report.total_tensors + peft.override_count());

    for (name, dtype_str) in &base_report.tensor_dtypes {
        let out_dtype = if force_f32 {
            DType::F32
        } else {
            parse_safetensors_dtype(dtype_str)
        };
        let t = match name.strip_prefix(&prefix) {
            Some(bare) => peft.get_unchecked(bare, out_dtype, &dev)?,
            // A tensor outside the encoder, such as the base's MLM head.
            None => peft.base.load(name, &dev)?.to_dtype(out_dtype)?,
        };
        merged.insert(name.clone(), t);
    }

    // Include any new tensors introduced solely in `modules_to_save` (e.g. a newly added head).
    for (target_name, raw_key) in &peft.overrides {
        if let Entry::Vacant(slot) = merged.entry(format!("{prefix}{target_name}")) {
            let out_dtype = if force_f32 {
                DType::F32
            } else {
                adapter_report
                    .tensor_dtypes
                    .get(raw_key)
                    .map(|d| parse_safetensors_dtype(d))
                    .unwrap_or(DType::F32)
            };
            slot.insert(peft.get_unchecked(target_name, out_dtype, &dev)?);
        }
    }

    peft.verify_all_consumed()?;

    let out_st = output_dir.join("model.safetensors");
    let tmp_st = output_dir.join("model.safetensors.tmp");
    candle_core::safetensors::save(&merged, &tmp_st).with_context(|| {
        format!(
            "Failed to serialize merged safetensors to {}",
            tmp_st.display()
        )
    })?;
    // Nothing of the model that --force overwrites may describe the new weights.
    for filename in ARTIFACT_FILES.iter().chain(&["training_manifest.json"]) {
        unlink(&output_dir.join(filename))?;
    }
    std::fs::rename(&tmp_st, &out_st)?;

    // Copy config & tokenizer metadata from base_dir (covering both HF flat and Laya nested layouts).
    for filename in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "spm.model",
        "vocab.json",
        "merges.txt",
    ] {
        copy_if_exists(&base_dir.join(filename), &output_dir.join(filename))?;
    }
    // Strip stale zero-shot temperatures when copying base `rl_agent_config.json` into a fine-tuned dir.
    let base_rl_cfg = base_dir.join("rl_agent_config.json");
    if base_rl_cfg.is_file() {
        if let Ok(raw) = std::fs::read_to_string(&base_rl_cfg)
            && let Ok(mut val) = serde_json::from_str::<serde_json::Value>(&raw)
        {
            if let Some(obj) = val.as_object_mut() {
                obj.remove("temperature");
                obj.remove("temperature_by_options");
            }
            std::fs::write(
                output_dir.join("rl_agent_config.json"),
                serde_json::to_string_pretty(&val)?,
            )?;
        } else {
            copy_if_exists(&base_rl_cfg, &output_dir.join("rl_agent_config.json"))?;
        }
    }
    copy_subdir_files_if_exists(&base_dir.join("encoder"), &output_dir.join("encoder"))?;
    copy_subdir_files_if_exists(&base_dir.join("tokenizer"), &output_dir.join("tokenizer"))?;

    // Overlay updated configs / calibration / heads / provenance from adapter_dir.
    for filename in ARTIFACT_FILES {
        copy_if_exists(&adapter_dir.join(filename), &output_dir.join(filename))?;
    }

    let merged_bytes = std::fs::metadata(&out_st)?.len();
    let merged_header_sha256 = safetensors_header_sha256(&out_st)?;

    if manifest.is_some() {
        // Edit the file's own JSON: the struct does not hold every field train.py writes.
        let raw = std::fs::read(adapter_dir.join("training_manifest.json"))?;
        let mut manifest: serde_json::Value = serde_json::from_slice(&raw)?;
        let artifacts = &mut manifest["artifacts"];
        artifacts["merged_safetensors_header_sha256"] = merged_header_sha256.as_str().into();
        // The adapter is in the merged weights now, not in a file beside them.
        artifacts["adapter_safetensors_sha256"] = serde_json::Value::Null;
        artifacts["adapter_bytes"] = serde_json::Value::Null;
        let json = serde_json::to_string_pretty(&manifest)?;
        std::fs::write(output_dir.join("training_manifest.json"), json)?;
    }

    Ok(MergeReport {
        base_dir: base_dir.to_path_buf(),
        adapter_dir: adapter_dir.to_path_buf(),
        output_dir: output_dir.to_path_buf(),
        total_tensors_written: merged.len(),
        lora_tensors_merged: peft.lora_count(),
        override_tensors_applied: peft.override_count(),
        merged_file_bytes: merged_bytes,
        merged_header_sha256,
    })
}

#[cfg(test)]
mod tests {
    use super::super::direct::{HEAD_CONFIG, HEAD_WEIGHTS};
    use super::*;
    use serde_json::json;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("lemmata_spec_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A safetensors file that names these tensors and holds no data: enough for header reads.
    fn header_only(path: &Path, names: &[&str]) {
        let entry = json!({"dtype": "F32", "shape": [0], "data_offsets": [0, 0]});
        let header: serde_json::Map<String, serde_json::Value> = names
            .iter()
            .map(|n| (n.to_string(), entry.clone()))
            .collect();
        let header = serde_json::Value::Object(header).to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        std::fs::write(path, bytes).unwrap();
    }

    fn encoder_dir(tag: &str, config: serde_json::Value, tensors: &[&str]) -> PathBuf {
        let dir = temp_dir(tag);
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        header_only(&dir.join("model.safetensors"), tensors);
        dir
    }

    /// What train.py leaves for a direct classifier trained on `slug`: heads, a manifest, and
    /// the encoder as a LoRA adapter or, for a full fine-tune, model.safetensors.
    fn direct_artifacts(tag: &str, slug: &str, lora: bool) -> PathBuf {
        let dir = temp_dir(tag);
        let head = json!({"paradigm": "direct_classifier", "pooling": "mean", "hidden_size": 8,
            "model_type": "eurobert", "questions": []});
        std::fs::write(dir.join(HEAD_CONFIG), head.to_string()).unwrap();
        header_only(&dir.join(HEAD_WEIGHTS), &["heads.0.weight", "heads.0.bias"]);
        let manifest = json!({"manifest_version": TRAINING_MANIFEST_VERSION, "run_id": "ft_x",
            "status": "completed", "base_model": {"checkpoint_slug": slug, "paradigm": "direct_classifier"}});
        std::fs::write(dir.join("training_manifest.json"), manifest.to_string()).unwrap();
        if lora {
            let cfg = json!({"peft_type": "LORA", "r": 4, "lora_alpha": 8.0});
            std::fs::write(dir.join("adapter_config.json"), cfg.to_string()).unwrap();
            let key = "base_model.model.layers.0.self_attn.q_proj";
            header_only(
                &dir.join("adapter_model.safetensors"),
                &[
                    &format!("{key}.lora_A.weight"),
                    &format!("{key}.lora_B.weight"),
                ],
            );
        } else {
            std::fs::write(
                dir.join("config.json"),
                json!({"model_type": "eurobert"}).to_string(),
            )
            .unwrap();
            header_only(&dir.join("model.safetensors"), &["embed_tokens.weight"]);
        }
        dir
    }

    #[test]
    fn an_hf_spec_that_is_not_downloaded_says_how_to_download_it() {
        let lora = direct_artifacts("hf_missing", "eurobert-210m", true);
        let inline = format!("hf:acme/never-downloaded+{}", lora.display());
        for err in [
            ModelSpec::resolve("hf:acme/never-downloaded", None),
            ModelSpec::resolve("hf:acme/never-downloaded", Some(&lora)),
            ModelSpec::resolve(&inline, None),
        ] {
            let err = err.unwrap_err().to_string();
            assert!(
                err.contains("Run `lemmata models download hf:acme/never-downloaded`"),
                "{err}"
            );
        }
        let err = ModelSpec::resolve("hf:acme/../x", None).unwrap_err();
        assert!(err.to_string().contains("hf:<org>/<repo>"), "{err}");
    }

    /// `compare --paired` asks a stock base for sets of labels, and a server gives one label.
    #[test]
    fn a_model_on_a_server_is_no_stock_model() {
        let spec = ModelSpec {
            remote: RemoteSpec::parse("https://host|m").unwrap(),
            ..ModelSpec::from_checkpoint(Checkpoint::Remote)
        };
        assert!(spec.remote.is_some() && !spec.is_zero_shot());
    }

    #[test]
    fn base_encoders_without_a_task_head_are_told_to_fine_tune() {
        let modernbert =
            json!({"model_type": "modernbert", "architectures": ["ModernBertForMaskedLM"]});
        let mlm = encoder_dir(
            "mb_mlm",
            modernbert.clone(),
            &[
                "model.embeddings.tok_embeddings.weight",
                "head.dense.weight",
                "decoder.bias",
            ],
        );
        // DeBERTa-v3 bases list no architectures and keep an lm_head.
        let deberta = encoder_dir(
            "deb_base",
            json!({"model_type": "deberta-v2"}),
            &[
                "deberta.embeddings.word_embeddings.weight",
                "lm_predictions.lm_head.bias",
            ],
        );
        let nli = encoder_dir(
            "mb_nli",
            json!({"model_type": "modernbert", "architectures": ["ModernBertForSequenceClassification"]}),
            &[
                "model.embeddings.tok_embeddings.weight",
                "classifier.weight",
            ],
        );
        let euro = encoder_dir(
            "euro_mlm",
            json!({"model_type": "eurobert", "architectures": ["EuroBertForMaskedLM"]}),
            &["model.embed_tokens.weight", "lm_head.weight"],
        );
        assert!(is_base_encoder(&mlm) && is_base_encoder(&deberta));
        assert!(!is_base_encoder(&nli) && !is_base_encoder(&euro));
        let no_weights = temp_dir("mb_config_only");
        std::fs::write(no_weights.join("config.json"), modernbert.to_string()).unwrap();
        assert!(!is_base_encoder(&no_weights));

        // The family stays the nearest backbone archetype; serving the base is what fails.
        let arg = mlm.to_str().unwrap();
        let spec = ModelSpec::locate(arg, None).unwrap();
        assert_eq!(spec.family, Checkpoint::ModernBertZeroShot);
        let err = ModelSpec::resolve(arg, None).unwrap_err().to_string();
        assert!(
            err.contains("is a base encoder without a task head"),
            "{err}"
        );
        assert!(
            err.contains(&format!("lemmata finetune run -c {arg} ")),
            "{err}"
        );
        assert!(err.contains("--adapter"), "{err}");
        assert!(ModelSpec::resolve(nli.to_str().unwrap(), None).is_ok());
        assert!(ModelSpec::resolve(euro.to_str().unwrap(), None).is_ok());

        // With direct heads beside it, it classifies.
        std::fs::write(
            mlm.join(HEAD_CONFIG),
            json!({"paradigm": "direct_classifier"}).to_string(),
        )
        .unwrap();
        assert!(!is_base_encoder(&mlm));
    }

    #[test]
    fn direct_artifacts_validate_and_name_their_base() {
        let lora = direct_artifacts("direct_lora", "eurobert-210m", true);
        let full = direct_artifacts("direct_full", "eurobert-210m", false);
        for dir in [&lora, &full] {
            validate_adapter_directory(dir).unwrap();
            assert_eq!(
                infer_base_checkpoint_from_adapter(dir),
                Some(Checkpoint::EuroBert)
            );
        }
        // `-c <base> --adapter <artifacts>` and a bare `-c <artifacts>` both resolve.
        let spec = ModelSpec::resolve("eurobert", Some(&full)).unwrap();
        assert_eq!(spec.family, Checkpoint::EuroBert);
        assert_eq!(spec.adapter_dir.as_deref(), Some(full.as_path()));
        let spec = ModelSpec::resolve(full.to_str().unwrap(), None).unwrap();
        assert_eq!(spec.family, Checkpoint::EuroBert);
        let spec = ModelSpec::resolve(lora.to_str().unwrap(), None).unwrap();
        assert_eq!(spec.family, Checkpoint::EuroBert);
        assert_eq!(spec.model_dir, None);
        assert_eq!(spec.adapter_dir.as_deref(), Some(lora.as_path()));

        // `--merge-full` adds merged weights beside the adapter. Loading the adapter over them
        // would apply it twice, so the directory stays an adapter on its base.
        header_only(&lora.join("model.safetensors"), &["embed_tokens.weight"]);
        let spec = ModelSpec::resolve(lora.to_str().unwrap(), None).unwrap();
        assert_eq!(spec.adapter_dir.as_deref(), Some(lora.as_path()));
        assert_eq!(spec.model_dir, None);

        std::fs::remove_file(full.join(HEAD_WEIGHTS)).unwrap();
        let err = validate_adapter_directory(&full).unwrap_err().to_string();
        assert!(err.contains(HEAD_WEIGHTS), "{err}");
    }

    #[test]
    fn artifacts_trained_on_an_hf_base_resolve_to_that_base() {
        let lora = direct_artifacts("direct_hf", "hf:acme/never-downloaded", true);
        // Classify's default `-c english` does not override the base the heads were trained on.
        for spec in [
            ModelSpec::resolve(lora.to_str().unwrap(), None),
            ModelSpec::resolve("english", Some(&lora)),
        ] {
            let err = spec.unwrap_err().to_string();
            assert!(
                err.contains("lemmata models download hf:acme/never-downloaded"),
                "{err}"
            );
        }
    }

    // `english` is the default of `-c`, so only a typed one must be the adapter's own base.
    #[test]
    fn a_typed_checkpoint_must_be_the_base_of_the_adapter() {
        // These two checkpoints share a backbone, so nothing but the name tells them apart.
        let lora = direct_artifacts("typed_base", "laya-typed", true);
        let locate = |given, allow| ModelSpec::locate_with("english", Some(&lora), given, allow);
        assert_eq!(
            locate(false, false).unwrap().family,
            Checkpoint::TypedDecisions
        );
        let err = locate(true, false).unwrap_err().to_string();
        assert!(err.contains("pass -c laya-typed"), "{err}");
        assert!(err.contains("--allow-base-mismatch"), "{err}");
        assert_eq!(locate(true, true).unwrap().family, Checkpoint::English);

        // So is the base in `english+<adapter>`, which `compare` and `ensemble` take.
        let inline = format!("english+{}", lora.display());
        let err = ModelSpec::parse_list(&inline).unwrap_err().to_string();
        assert!(err.contains("pass -c laya-typed"), "{err}");
        // What the ledger records for the default `-c` loads the model that was used.
        let spec = locate(false, false).unwrap();
        let recorded = spec.as_arg("english", Some(&lora));
        assert_eq!(ModelSpec::resolve(&recorded, None).unwrap(), spec);
        let own = locate(true, true).unwrap();
        assert_eq!(own.as_arg("english", Some(&lora)), inline);

        // The hint names a base that `-c` takes, which the recorded slug is not here.
        let repo = Checkpoint::DebertaV3ZeroShot.repo_id();
        let manifest = json!({"manifest_version": TRAINING_MANIFEST_VERSION, "run_id": "ft_x",
            "status": "completed",
            "base_model": {"checkpoint_slug": "deberta-v9", "repo_id": repo}});
        std::fs::write(lora.join("training_manifest.json"), manifest.to_string()).unwrap();
        let err = locate(true, false).unwrap_err().to_string();
        assert!(err.contains(&format!("pass -c {repo}")), "{err}");
    }

    #[test]
    fn an_older_run_s_heads_and_unfinished_runs_are_refused() {
        let dir = direct_artifacts("stale_heads", "eurobert-210m", true);
        let resolve = |status: &str, paradigm: &str| {
            let manifest = json!({"manifest_version": TRAINING_MANIFEST_VERSION, "run_id": "ft_x",
                "status": status, "base_model": {"checkpoint_slug": "eurobert-210m",
                "paradigm": paradigm}});
            std::fs::write(dir.join("training_manifest.json"), manifest.to_string()).unwrap();
            ModelSpec::resolve(dir.to_str().unwrap(), None).map_err(|e| e.to_string())
        };
        resolve("completed", "direct_classifier").unwrap();
        let err = resolve("completed", "mlm_cloze").unwrap_err();
        assert!(
            err.contains(HEAD_WEIGHTS) && err.contains("older run"),
            "{err}"
        );
        let err = resolve("interrupted_resumable", "direct_classifier").unwrap_err();
        assert!(err.contains("--resume"), "{err}");
    }

    #[test]
    fn the_fingerprint_covers_direct_heads() {
        let a = direct_artifacts("fp_a", "eurobert-210m", true);
        let b = direct_artifacts("fp_b", "eurobert-210m", true);
        let fp = |spec: &ModelSpec| spec.portable_fingerprint().unwrap();
        let spec_a = ModelSpec::resolve("eurobert", Some(&a)).unwrap();
        let spec_b = ModelSpec::resolve("eurobert", Some(&b)).unwrap();
        assert_eq!(fp(&spec_a), fp(&spec_b));
        header_only(&b.join(HEAD_WEIGHTS), &["heads.0.weight", "heads.1.weight"]);
        assert_ne!(fp(&spec_a), fp(&spec_b));

        // A full fine-tune has no adapter_config.json, as `--adapter` or as `-c`.
        let full = direct_artifacts("fp_full", "eurobert-210m", false);
        for (n, spec) in [
            ModelSpec::resolve("eurobert", Some(&full)).unwrap(),
            ModelSpec::resolve(full.to_str().unwrap(), None).unwrap(),
        ]
        .into_iter()
        .enumerate()
        {
            let before = fp(&spec);
            let head = json!({"paradigm": "direct_classifier", "questions": [{"id": n}]});
            std::fs::write(full.join(HEAD_CONFIG), head.to_string()).unwrap();
            assert_ne!(before, fp(&spec));
        }
    }
}
