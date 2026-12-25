//! External-GPU fine-tuning bundle generator, 5-layer artifact & leakage verifier,
//! standalone PEFT merger, and zero-crate `rsync` / `aws s3` transport helpers.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, TryLockError};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::str::FromStr;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::datasource::trajectory::{
    PreprocessorRecord, describe, held_rewrite, item_transform, prepare_file_items,
    raw_input_transform,
};
use crate::datasource::{DataItem, DataSource, FileSource};
use crate::engine::cache::{uv_run, write_script};
use crate::engine::dataset::short_digest;
use crate::engine::eval::QuestionJudge;
use crate::engine::metrics::{
    is_ground_truth_for, parse_noul_ground_truth, parse_score_ground_truth,
    resolve_ground_truth_for_question,
};
use crate::engine::primitives::{Schema, reader_question};
use crate::engine::{TrainedInputsFilter, cache_dir, compute_schema_hash, sha256_hex};
use crate::model::adapter::{
    SplitProvenance, allow_base_mismatch, refuse_stale_artifact, trained_inputs_filter,
};
use crate::model::home::pinned_source;
use crate::model::native::DeviceChoice;
use crate::model::{
    Checkpoint, ChunkStrategy, HfRepo, MergeReport, ModelSpec, Question, QuestionType,
    TRAINING_MANIFEST_VERSION, TrainingManifest, is_base_encoder, merge_adapter_to_dir,
    safetensors_header_sha256, sha256_file,
};
use crate::ui::clean;
use crate::ui::progress::{Dashboard, EventTail, JobState, POLL, ProgressMode};

pub mod external;

/// Embedded PEP 723 self-bootstrapping training script (`uv run train.py`).
pub const TRAIN_PY_TEMPLATE: &str = include_str!("templates/train.py");

/// Fine-tuning adaptation strategy on the external GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FinetuneMethod {
    /// Rank-stabilized Low-Rank Adaptation (`LoRA` / `rsLoRA`).
    Lora,
    /// Weight-Decomposed Low-Rank Adaptation (`DoRA`).
    Dora,
    /// Full parameter fine-tuning of encoder + classification/decision head.
    Full,
}

impl FinetuneMethod {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Lora => "lora",
            Self::Dora => "dora",
            Self::Full => "full",
        }
    }
}

impl FromStr for FinetuneMethod {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "lora" | "rslora" => Ok(Self::Lora),
            "dora" => Ok(Self::Dora),
            "full" | "fft" => Ok(Self::Full),
            other => bail!("Unknown fine-tuning method '{other}'. Supported: lora, dora, full"),
        }
    }
}

/// PyTorch wheel index target written into the PEP 723 `uv run` header of `train.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CudaBackend {
    /// CUDA 12.6 wheels (supports AWS T4 `g4dn`, A10G `g5`, L4 `g6`, L40S `g6e`, A100 `p4d`, H100 `p5`).
    Cu126,
    /// CUDA 12.9 wheels (adds Blackwell `B200`/`p6`). PyTorch's last cu128 build (2.11) fails
    /// `pip-audit`, so `cu128` selects these wheels too.
    Cu129,
    /// CPU-only PyTorch wheels (for local smoke testing).
    Cpu,
}

impl CudaBackend {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Cu126 => "cu126",
            Self::Cu129 => "cu129",
            Self::Cpu => "cpu",
        }
    }
}

impl FromStr for CudaBackend {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cu126" | "cuda126" | "12.6" => Ok(Self::Cu126),
            "cu129" | "cuda129" | "12.9" | "cu128" | "cuda128" | "12.8" => Ok(Self::Cu129),
            "cpu" => Ok(Self::Cpu),
            other => bail!("Unknown CUDA wheel target '{other}'. Supported: cu126, cu129, cpu"),
        }
    }
}

pub(crate) fn canonical_sorted_json_value(val: &serde_json::Value) -> serde_json::Value {
    match val {
        serde_json::Value::Object(map) => {
            let mut sorted: Vec<(&String, &serde_json::Value)> = map.iter().collect();
            sorted.sort_by_key(|(a, _)| *a);
            let mut out = serde_json::Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k.clone(), canonical_sorted_json_value(v));
            }
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(arr) => {
            serde_json::Value::Array(arr.iter().map(canonical_sorted_json_value).collect())
        }
        other => other.clone(),
    }
}

/// Canonical compact JSON bytes with recursively sorted object keys (matching Python
/// `json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`).
pub fn canonical_json_string<T: Serialize>(value: &T) -> Result<String> {
    let raw = serde_json::to_value(value)?;
    let sorted = canonical_sorted_json_value(&raw);
    Ok(serde_json::to_string(&sorted)?)
}

/// Recommended PEFT architecture defaults for a `Checkpoint`.
#[derive(Debug, Clone)]
pub struct ParadigmPeftDefaults {
    pub paradigm: &'static str,
    pub target_modules: Vec<String>,
    pub modules_to_save: Vec<String>,
    pub default_lr_lora: f64,
    pub default_lr_head: f64,
}

/// Return the paradigm identifier and exact PEFT target modules for `ckpt`: its native head, or
/// with `direct` one linear head per question on the pooled encoder (train.py's
/// `DIRECT_LORA_TARGETS`, keyed by [`Checkpoint::model_type`]).
pub fn peft_defaults_for(
    ckpt: Checkpoint,
    unfreeze_laya_head: bool,
    direct: bool,
) -> Result<ParadigmPeftDefaults> {
    if direct {
        if ckpt.model_type() == "laya" {
            bail!(
                "{ckpt} is a Laya checkpoint with its own joint decision head; direct heads need a bare encoder (modernbert, deberta-v3, eurobert, neobert, minilm-nli, or an hf:<org>/<repo> encoder)"
            );
        }
        // The encoder layers the native paradigm adapts. The base's own head is not used, and the new
        // ones start random, so they learn ten times as fast as a pretrained head.
        return Ok(ParadigmPeftDefaults {
            paradigm: "direct_classifier",
            modules_to_save: Vec::new(),
            default_lr_head: 1.0e-3,
            ..peft_defaults_for(ckpt, false, false)?
        });
    }
    let s = |list: &[&str]| list.iter().map(|x| (*x).to_string()).collect::<Vec<_>>();
    match ckpt {
        Checkpoint::English | Checkpoint::Multilingual | Checkpoint::TypedDecisions => {
            let (targets, mts) = if unfreeze_laya_head {
                (
                    s(&["attn.Wqkv", "attn.Wo", "mlp.Wi", "mlp.Wo"]),
                    s(&["type_emb", "head", "scorer"]),
                )
            } else {
                (
                    s(&[
                        "attn.Wqkv",
                        "attn.Wo",
                        "mlp.Wi",
                        "mlp.Wo",
                        "self_attn.out_proj",
                        "linear1",
                        "linear2",
                    ]),
                    s(&["type_emb", "scorer"]),
                )
            };
            Ok(ParadigmPeftDefaults {
                paradigm: "laya_joint_decision",
                target_modules: targets,
                modules_to_save: mts,
                default_lr_lora: 1.5e-4,
                default_lr_head: 1.0e-4,
            })
        }
        Checkpoint::ModernBertZeroShot | Checkpoint::ModernBertNli => Ok(ParadigmPeftDefaults {
            paradigm: "nli_cross_encoder",
            target_modules: s(&["attn.Wqkv", "attn.Wo", "mlp.Wi", "mlp.Wo"]),
            modules_to_save: s(&["head", "classifier"]),
            default_lr_lora: 1.5e-4,
            default_lr_head: 1.0e-4,
        }),
        Checkpoint::DebertaV3ZeroShot => Ok(ParadigmPeftDefaults {
            paradigm: "nli_cross_encoder",
            target_modules: s(&[
                "query_proj",
                "key_proj",
                "value_proj",
                "pos_key_proj",
                "pos_query_proj",
                "dense",
            ]),
            modules_to_save: s(&["pooler", "classifier"]),
            default_lr_lora: 1.0e-4,
            default_lr_head: 1.0e-4,
        }),
        Checkpoint::EuroBert => Ok(ParadigmPeftDefaults {
            paradigm: "mlm_cloze",
            target_modules: s(&[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ]),
            modules_to_save: Vec::new(),
            default_lr_lora: 2.0e-4,
            default_lr_head: 1.0e-4,
        }),
        Checkpoint::NeoBert => Ok(ParadigmPeftDefaults {
            paradigm: "mlm_cloze",
            target_modules: s(&["qkv", "wo", "w12", "w3"]),
            modules_to_save: Vec::new(),
            default_lr_lora: 2.0e-4,
            default_lr_head: 1.0e-4,
        }),
        // The layers of BERT, RoBERTa, XLM-R and ELECTRA, then DistilBERT's, and the heads of all
        // five. train.py keeps the names that the base has.
        Checkpoint::MiniLmNli => Ok(ParadigmPeftDefaults {
            paradigm: "nli_cross_encoder",
            target_modules: s(&[
                "query", "key", "value", "dense", "q_lin", "k_lin", "v_lin", "out_lin", "lin1",
                "lin2",
            ]),
            modules_to_save: s(&["pooler", "pre_classifier", "classifier"]),
            default_lr_lora: 1.5e-4,
            default_lr_head: 1.0e-4,
        }),
        Checkpoint::AutoRoute => bail!(
            "Cannot fine-tune meta-router 'route' directly. Pick a concrete checkpoint such as 'english', 'multilingual', 'typed-decisions', 'modernbert-zeroshot', 'deberta-v3', 'eurobert', 'neobert', or 'minilm-nli'."
        ),
        Checkpoint::Remote => {
            bail!("Fine-tuning needs local weights, and this model is on a server")
        }
    }
}

/// Options for `lemmata finetune prepare`.
#[derive(Debug, Clone)]
pub struct PrepareOptions {
    pub split_dir: Option<PathBuf>,
    pub train_file: Option<PathBuf>,
    pub val_file: Option<PathBuf>,
    pub cal_file: Option<PathBuf>,
    pub forbid_test_file: Option<PathBuf>,
    pub schema_path: PathBuf,
    /// The base: a checkpoint slug, or an `hf:` download (`model_dir`) named by `hf`.
    pub model: ModelSpec,
    pub hf: Option<HfRepo>,
    /// Train direct-classifier heads even when the base has a paradigm of its own.
    pub direct_head: bool,
    pub method: FinetuneMethod,
    pub rank: usize,
    pub alpha: f64,
    pub use_rslora: bool,
    pub lora_dropout: f64,
    pub unfreeze_laya_head: bool,
    pub epochs: usize,
    pub lr: Option<f64>,
    /// Learning rate of the heads; `None` keeps their default ratio to `lr`.
    pub lr_head: Option<f64>,
    pub batch_size: usize,
    pub grad_accum: usize,
    pub label_smoothing: f64,
    pub neftune_alpha: f64,
    pub rdrop_alpha: f64,
    pub multi_label: bool,
    /// Tokens per training window; `None` keeps the paradigm's default.
    pub max_len: Option<usize>,
    /// Laya's option-head budget; `None` keeps the checkpoint's.
    pub head_max_len: Option<usize>,
    pub chunk_strategy: ChunkStrategy,
    pub max_windows: usize,
    /// `auto`, `none`, a JSON file, or inline JSON `{question_id: {option: weight}}`.
    pub class_weights: String,
    pub focal_gamma: f64,
    /// `auto`, `on`, or `off`.
    pub grad_checkpointing: String,
    /// Weight of the task loss against the teacher's soft targets, 0 to 1.
    pub distill_alpha: f64,
    /// Distillation temperature, > 0.
    pub distill_temp: f64,
    /// Loss weight of a teacher-labelled row (times its confidence), 0 to 1.
    pub teacher_weight: f64,
    /// In a taxonomy, the loss weight of a label at each depth, the root first. Empty: the labels of
    /// a row share one weight.
    pub taxonomy_depth_weights: Vec<f64>,
    pub cuda: CudaBackend,
    pub seed: u64,
    pub create_tar: bool,
    pub out_dir: PathBuf,
    /// Flags of train.py for the command that RUN.md shows. They do not change the model.
    pub train_args: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BundleSplitEntry {
    pub rel_path: String,
    pub rows: usize,
    pub file_sha256: String,
    pub state_merkle_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BundleManifest {
    pub manifest_version: String,
    pub run_id: String,
    pub created_by_lemmata_version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub split_id: Option<String>,
    pub base_model: serde_json::Value,
    pub schema: serde_json::Value,
    pub splits: BTreeMap<String, BundleSplitEntry>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_test_file_sha256: Option<String>,
    pub method: serde_json::Value,
    pub hyperparameters: serde_json::Value,
    /// How train.py cuts long texts: `{"strategy", "max_windows"}`.
    #[serde(default)]
    pub chunking: serde_json::Value,
    /// `--trajectory-format` / `--preprocessor` behind the split files (`null` if neither).
    #[serde(default)]
    pub preprocessor: Option<PreprocessorRecord>,
}

/// Summary returned by `prepare_bundle`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrepareReport {
    pub run_id: String,
    pub out_dir: PathBuf,
    pub bundle_dir: PathBuf,
    pub tar_path: Option<PathBuf>,
    pub checkpoint: String,
    pub paradigm: String,
    pub method: String,
    pub train_rows: usize,
    pub val_rows: usize,
    pub cal_rows: usize,
    pub bundle_bytes: u64,
    pub warnings: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epochs: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epochs_reason: Option<String>,
}

/// `--max-train-rows`: a positive row count (`50000`) or percentage (`10%`).
#[derive(Debug, Clone, PartialEq)]
pub enum MaxTrainRows {
    Count(usize),
    Percent(f64),
}

impl MaxTrainRows {
    pub fn parse(raw: &str) -> Result<Self> {
        let s = raw.trim();
        if s.is_empty() {
            bail!(
                "--max-train-rows cannot be empty; pass a positive integer or percentage like 10%"
            );
        }
        if let Some(pct_str) = s.strip_suffix('%') {
            let p: f64 = pct_str.trim().parse().map_err(|_| {
                anyhow!("--max-train-rows percentage must be a number in (0, 100], not '{raw}'")
            })?;
            if !(p.is_finite() && p > 0.0 && p <= 100.0) {
                bail!("--max-train-rows percentage must be in (0, 100], not '{raw}'");
            }
            return Ok(Self::Percent(p));
        }
        let n: usize = s.parse().map_err(|_| {
            anyhow!(
                "--max-train-rows must be a positive integer or percentage like 10%, not '{raw}'"
            )
        })?;
        if n == 0 {
            bail!("--max-train-rows must be >= 1, not 0");
        }
        Ok(Self::Count(n))
    }

    pub fn canonical(&self) -> String {
        match self {
            Self::Count(n) => n.to_string(),
            Self::Percent(p) => {
                if (p - p.round()).abs() < 1e-9 {
                    format!("{}%", p.round() as u64)
                } else {
                    format!("{p}%")
                }
            }
        }
    }

    pub fn resolve(&self, total_rows: usize) -> usize {
        if total_rows == 0 {
            return 0;
        }
        match self {
            Self::Count(n) => (*n).clamp(1, total_rows),
            Self::Percent(p) => {
                let target = (total_rows as f64 * (p / 100.0) + 0.5).floor() as usize;
                target.clamp(1, total_rows)
            }
        }
    }
}

/// Chosen training epoch count and the human-readable reason printed before launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpochChoice {
    pub epochs: usize,
    pub explicit: bool,
    pub reason: String,
}

/// Default epoch count by effective training row count (size-based rule calibrated on empirical
/// 300 / 3,000 / 30,000 / 300,000 row sweeps). Explicit `--epochs` always overrides this.
pub fn default_epochs_for_rows(train_rows: usize, direct_head: bool) -> (usize, String) {
    let rows_fmt = format_int_commas(train_rows as u64);
    let (ep, note) = if direct_head {
        match train_rows {
            0..=1_500 => (6, "small dataset with new head"),
            1_501..=20_000 => (4, "medium dataset with new head"),
            20_001..=300_000 => (2, "large dataset with new head"),
            _ => (1, "very large dataset"),
        }
    } else {
        match train_rows {
            0..=2_000 => (4, "small dataset"),
            2_001..=25_000 => (3, "medium dataset"),
            25_001..=500_000 => (2, "large dataset"),
            _ => (1, "very large dataset"),
        }
    };
    (
        ep,
        format!("{ep} (auto for {rows_fmt} rows, {note}; pass --epochs to override)"),
    )
}

/// Resolve the epoch count: explicit `--epochs` always wins; otherwise chooses by training rows.
pub fn choose_epochs(
    explicit: Option<usize>,
    train_rows: usize,
    direct_head: bool,
) -> Result<EpochChoice> {
    match explicit {
        Some(0) => bail!("--epochs must be >= 1"),
        Some(n) => Ok(EpochChoice {
            epochs: n,
            explicit: true,
            reason: format!("{n} (explicit --epochs)"),
        }),
        None => {
            let (epochs, reason) = default_epochs_for_rows(train_rows, direct_head);
            Ok(EpochChoice {
                epochs,
                explicit: false,
                reason,
            })
        }
    }
}

/// Parse CLI `--batch-size`: `None` or `"auto"` selects GPU auto-fit; positive integers pin it.
fn parse_batch_size_arg(raw: Option<&str>) -> Result<(bool, usize)> {
    match raw {
        None => Ok((true, 8)),
        Some(s) => {
            let trimmed = s.trim();
            if trimmed.eq_ignore_ascii_case("auto") {
                return Ok((true, 8));
            }
            let n: usize = trimmed
                .parse()
                .map_err(|_| anyhow!("--batch-size must be >= 1 or 'auto', not '{s}'"))?;
            if n == 0 {
                bail!("--batch-size must be >= 1 or 'auto', not '0'");
            }
            Ok((false, n))
        }
    }
}

/// Extra L3 training controls carried from CLI arguments into bundle creation without changing the
/// public `PrepareOptions` struct layout used by existing callers and tests.
#[derive(Debug, Clone, Default)]
struct BundleControls {
    epochs_explicit: bool,
    batch_size_auto: bool,
    grad_accum_explicit: bool,
    max_train_rows: Option<MaxTrainRows>,
    max_steps: Option<usize>,
}

impl BundleControls {
    fn from_prepare_args(prep: &crate::cli::FinetunePrepareArgs) -> Result<Self> {
        let (batch_size_auto, _) = parse_batch_size_arg(prep.batch_size.as_deref())?;
        if let Some(0) = prep.epochs {
            bail!("--epochs must be >= 1");
        }
        if let Some(0) = prep.grad_accum {
            bail!("--grad-accum must be >= 1");
        }
        if let Some(0) = prep.max_steps {
            bail!("--max-steps must be >= 1");
        }
        let max_train_rows = prep
            .max_train_rows
            .as_deref()
            .map(MaxTrainRows::parse)
            .transpose()?;
        Ok(Self {
            epochs_explicit: prep.epochs.is_some(),
            batch_size_auto,
            grad_accum_explicit: prep.grad_accum.is_some(),
            max_train_rows,
            max_steps: prep.max_steps,
        })
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic seeded sample of `keep` distinct indices in `0..total`, returned in ascending order.
fn deterministic_sample_indices(total: usize, keep: usize, seed: u64) -> Vec<usize> {
    if keep >= total {
        return (0..total).collect();
    }
    let mut rng = seed ^ 0x5452_4149_4E52_4F57;
    // Floyd's O(keep) exact uniform sampling without replacement.
    let mut chosen = BTreeSet::new();
    for j in (total - keep)..total {
        let t = (splitmix64(&mut rng) as usize) % (j + 1);
        if !chosen.insert(t) {
            chosen.insert(j);
        }
    }
    chosen.into_iter().collect()
}

fn format_int_commas(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// Target hardware for pre-launch speed and cost estimation.
#[derive(Debug, Clone)]
pub enum PreviewHardware {
    LocalGpu {
        name: String,
        vram_gb: f64,
        hourly_usd: f64,
    },
    LocalMps {
        hourly_usd: f64,
    },
    LocalCpu {
        hourly_usd: f64,
    },
    AwsInstance {
        instance_type: String,
        hourly_usd: f64,
    },
}

/// Inputs to [`estimate_training_preview`].
#[derive(Debug, Clone)]
pub struct PreviewRequest {
    pub train_path: PathBuf,
    pub val_path: Option<PathBuf>,
    pub schema_path: PathBuf,
    pub checkpoint: String,
    pub direct_head: bool,
    pub method: String,
    pub max_len: Option<usize>,
    pub chunk_strategy: ChunkStrategy,
    pub max_windows: usize,
    pub epochs: Option<usize>,
    pub batch_size: Option<String>,
    pub grad_accum: Option<usize>,
    pub max_train_rows: Option<String>,
    pub max_steps: Option<usize>,
    pub eval_steps: Option<usize>,
    pub val_sample_rows: Option<usize>,
    pub smoke_test: bool,
    pub hardware: PreviewHardware,
    pub max_hours: Option<f64>,
    pub budget_usd: Option<f64>,
}

/// Pre-launch estimate of a training run's rows, tokens, steps, duration, and cost.
#[derive(Debug, Clone)]
pub struct TrainingPreview {
    pub checkpoint: String,
    pub method: String,
    pub hardware_label: String,
    pub source_train_rows: usize,
    pub effective_train_rows: usize,
    pub val_rows: usize,
    pub val_sample_rows: usize,
    pub epochs: usize,
    pub epochs_reason: String,
    pub batch_size_label: String,
    pub effective_batch_size: usize,
    pub steps_per_epoch: usize,
    pub planned_steps: usize,
    pub eval_every: usize,
    pub planned_evals: usize,
    pub estimated_tokens: u64,
    pub estimated_tok_per_sec: f64,
    pub estimated_secs: f64,
    pub estimated_hours: f64,
    pub hourly_usd: f64,
    pub estimated_cost_usd: f64,
    pub show_cost: bool,
    pub warnings: Vec<String>,
}

/// Extract approximate character length of a streamed `RawRecord`'s text field.
fn raw_record_text_len(rec: &serde_json::Map<String, serde_json::Value>) -> usize {
    for key in ["state", "text", "input", "content", "prompt", "review"] {
        if let Some(v) = rec.get(key)
            && !v.is_null()
        {
            return match v.as_str() {
                Some(s) => s.chars().count(),
                None => v.to_string().chars().count(),
            };
        }
    }
    rec.values()
        .filter_map(|v| v.as_str())
        .map(|s| s.chars().count())
        .max()
        .unwrap_or(0)
}

/// Count rows in a split file without loading the file into RAM (streaming across `.jsonl`,
/// `.jsonl.gz`, `.jsonl.zst`, `.ndjson`, `.csv`, `.tsv`, `.parquet`, `.json`, `.txt`).
fn count_split_rows_streaming(path: &Path) -> Result<usize> {
    if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("jsonl"))
    {
        return count_jsonl_rows(path);
    }
    let mut total = 0usize;
    crate::engine::dataset::stream_raw_file_chunks(
        path,
        false,
        &|json| serde_json::from_str(json),
        false,
        None,
        &mut |chunk| {
            total += chunk.rows.len();
            Ok(())
        },
    )?;
    Ok(total)
}

/// Fast single-pass streaming scan of a dataset file: counts total rows and reservoir-samples up
/// to 1,024 rows to estimate average and p95 state text length without loading the file into RAM
/// (handles plain `.jsonl` directly and streams `.jsonl.gz`, `.jsonl.zst`, `.csv`, `.tsv`,
/// `.ndjson`, `.parquet`, and `.json` chunk-by-chunk).
fn scan_split_for_preview(path: &Path) -> Result<(usize, f64, f64)> {
    let mut total_rows = 0usize;
    let mut sample: Vec<usize> = Vec::with_capacity(1024);
    let mut rng = 0x4C33_5052_4556_4945u64;

    let is_plain_jsonl = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("jsonl"));
    if !is_plain_jsonl {
        crate::engine::dataset::stream_raw_file_chunks(
            path,
            false,
            &|json| serde_json::from_str(json),
            false,
            None,
            &mut |chunk| {
                for (_, rec_res) in &chunk.rows {
                    let idx = total_rows;
                    total_rows += 1;
                    let len = rec_res.as_ref().map_or(0, raw_record_text_len);
                    if sample.len() < 1024 {
                        sample.push(len);
                    } else {
                        let slot = (splitmix64(&mut rng) as usize) % (idx + 1);
                        if slot < 1024 {
                            sample[slot] = len;
                        }
                    }
                }
                Ok(())
            },
        )?;
        if sample.is_empty() {
            return Ok((0, 0.0, 0.0));
        }
        let mean = sample.iter().sum::<usize>() as f64 / sample.len() as f64;
        sample.sort_unstable();
        let p95 = sample[((sample.len() as f64 * 0.95) as usize).min(sample.len() - 1)] as f64;
        return Ok((total_rows, mean, p95));
    }

    let f = File::open(path).with_context(|| format!("Cannot open {}", path.display()))?;
    let reader = BufReader::new(f);

    let extract_len = |line: &str| -> usize {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
            if let Some(s) = v.get("state").and_then(|x| x.as_str()) {
                return s.chars().count();
            }
            if let Some(s) = v.get("state")
                && !s.is_null()
            {
                return s.to_string().chars().count();
            }
            if let Some(s) = v.get("text").and_then(|x| x.as_str()) {
                return s.chars().count();
            }
        }
        line.len().saturating_sub(48)
    };

    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let idx = total_rows;
        total_rows += 1;
        if sample.len() < 1024 {
            sample.push(extract_len(trimmed));
        } else {
            let slot = (splitmix64(&mut rng) as usize) % (idx + 1);
            if slot < 1024 {
                sample[slot] = extract_len(trimmed);
            }
        }
    }
    if sample.is_empty() {
        return Ok((0, 0.0, 0.0));
    }
    let mean = sample.iter().sum::<usize>() as f64 / sample.len() as f64;
    sample.sort_unstable();
    let p95 = sample[((sample.len() as f64 * 0.95) as usize).min(sample.len() - 1)] as f64;
    Ok((total_rows, mean, p95))
}

/// Calibrated baseline throughput (tokens/sec for 395M Laya/ModernBERT LoRA) + hardware label +
/// VRAM GB + hourly USD for pre-launch estimation.
fn hardware_profile(hw: &PreviewHardware) -> (String, f64, f64, f64, bool) {
    match hw {
        PreviewHardware::LocalGpu {
            name,
            vram_gb,
            hourly_usd,
        } => {
            let upper = name.to_uppercase();
            let tps = if upper.contains("H200") || upper.contains("H100") {
                140_000.0
            } else if upper.contains("A100") {
                75_000.0
            } else if upper.contains("L40") {
                48_000.0
            } else if upper.contains("L4") {
                26_500.0
            } else if upper.contains("A10") {
                22_000.0
            } else if upper.contains("T4") {
                9_500.0
            } else {
                20_000.0
            };
            (name.clone(), tps, *vram_gb, *hourly_usd, true)
        }
        PreviewHardware::LocalMps { hourly_usd } => (
            "Apple Silicon (MPS)".into(),
            4_500.0,
            16.0,
            *hourly_usd,
            false,
        ),
        PreviewHardware::LocalCpu { hourly_usd } => ("CPU".into(), 600.0, 0.0, *hourly_usd, false),
        PreviewHardware::AwsInstance {
            instance_type,
            hourly_usd,
        } => {
            let (gpu, tps, vram) = if instance_type.starts_with("g6e.") {
                ("NVIDIA L40S", 48_000.0, 48.0)
            } else if instance_type.starts_with("g6.") {
                ("NVIDIA L4", 26_500.0, 24.0)
            } else if instance_type.starts_with("g5.") {
                ("NVIDIA A10G", 22_000.0, 24.0)
            } else if instance_type.starts_with("g4dn.") {
                ("NVIDIA T4", 9_500.0, 16.0)
            } else if instance_type.starts_with("p4d.") || instance_type.starts_with("p4de.") {
                ("NVIDIA A100", 75_000.0, 40.0)
            } else if instance_type.starts_with("p5.") {
                ("NVIDIA H100", 140_000.0, 80.0)
            } else {
                ("AWS GPU", 26_500.0, 24.0)
            };
            (
                format!("{instance_type} ({gpu})"),
                tps,
                vram,
                *hourly_usd,
                true,
            )
        }
    }
}

/// Default on-demand hourly USD for an AWS instance type (used in pre-launch cost preview).
fn aws_preview_hourly_usd(instance_type: &str, custom: &[(String, f64)]) -> f64 {
    if let Some((_, usd)) = custom.iter().find(|(t, _)| t == instance_type) {
        return *usd;
    }
    match instance_type {
        "g5.xlarge" => 1.006,
        "g5.2xlarge" => 1.212,
        "g5.12xlarge" => 5.672,
        "g6.xlarge" => 0.8048,
        "g6.2xlarge" => 0.9776,
        "g6.12xlarge" => 4.6016,
        "g6e.xlarge" => 1.861,
        "g6e.2xlarge" => 2.2421,
        "g6e.12xlarge" => 10.4926,
        _ => crate::engine::ledger::DEFAULT_GPU_HOURLY_USD,
    }
}

/// Compute a pre-launch training preview from split files, schema, and target hardware.
pub fn estimate_training_preview(req: &PreviewRequest) -> Result<TrainingPreview> {
    let (source_train_rows, mean_chars, p95_chars) = scan_split_for_preview(&req.train_path)?;
    if source_train_rows == 0 {
        bail!("Training split {} is empty", req.train_path.display());
    }
    let val_rows = match &req.val_path {
        Some(p) if p.exists() => count_split_rows_streaming(p).unwrap_or(0),
        _ => source_train_rows.min(32),
    };
    let max_train_spec = req
        .max_train_rows
        .as_deref()
        .map(MaxTrainRows::parse)
        .transpose()?;
    let effective_train_rows = match &max_train_spec {
        Some(spec) => spec.resolve(source_train_rows),
        None => source_train_rows,
    };

    let schema = Schema::load(&req.schema_path)?;
    let n_questions = schema.entries.len().max(1);
    let total_options: usize = schema
        .entries
        .values()
        .map(|q| q.outputs().max(2))
        .sum::<usize>()
        .max(2);

    let model_spec = ModelSpec::locate(&req.checkpoint, None).ok();
    let ckpt = model_spec.as_ref().map(|m| m.family);
    let base_dir = model_spec.as_ref().map(|m| m.base_weights_dir());
    let direct = req.direct_head || base_dir.as_deref().is_some_and(is_base_encoder);
    let defaults = ckpt.and_then(|c| peft_defaults_for(c, false, direct).ok());
    let paradigm = defaults
        .as_ref()
        .map(|d| d.paradigm)
        .unwrap_or("laya_joint_decision");
    let max_len = req.max_len.unwrap_or_else(|| match paradigm {
        "nli_cross_encoder" | "direct_classifier" => 512,
        "mlm_cloze" => 2048,
        _ => ckpt.map_or(2048, |c| c.context_window()),
    });

    let epoch_choice = choose_epochs(req.epochs, effective_train_rows, direct)?;
    let epochs = if req.smoke_test {
        1
    } else {
        epoch_choice.epochs
    };

    let (bs_auto, bs_explicit) = parse_batch_size_arg(req.batch_size.as_deref())?;
    let (hw_label, base_tps, vram_gb, hourly_usd, is_cuda) = hardware_profile(&req.hardware);

    let (est_bs, est_ga, bs_label) = if req.smoke_test {
        (4usize, 1usize, "4 (smoke)".to_string())
    } else if bs_auto {
        let bs = 16usize;
        let ga = req.grad_accum.unwrap_or(if is_cuda { 1 } else { 2 }).max(1);
        (bs, ga, format!("auto (~{bs})"))
    } else {
        let ga = req.grad_accum.unwrap_or(2).max(1);
        let label = if ga > 1 {
            format!("{bs_explicit} x {ga} accum")
        } else {
            bs_explicit.to_string()
        };
        (bs_explicit, ga, label)
    };
    let eff_bs = (est_bs * est_ga).max(1);

    // Estimate examples per row and tokens per example.
    let examples_per_row = if paradigm == "direct_classifier" {
        1usize
    } else {
        n_questions
    };
    let total_examples = effective_train_rows.saturating_mul(examples_per_row);
    let steps_per_epoch = total_examples.div_ceil(eff_bs).max(1);
    let mut planned_steps = if req.smoke_test {
        3.min(steps_per_epoch)
    } else {
        epochs.saturating_mul(steps_per_epoch)
    };
    if let Some(ms) = req.max_steps {
        if ms == 0 {
            bail!("--max-steps must be >= 1");
        }
        planned_steps = planned_steps.min(ms);
    }

    let eval_every = if let Some(es) = req.eval_steps.filter(|&n| n > 0) {
        es
    } else if planned_steps >= 20 {
        ((planned_steps as f64 / 20.0).round() as usize).max(1)
    } else {
        (steps_per_epoch / 2).max(1)
    };
    let mut planned_evals = planned_steps / eval_every;
    if planned_steps % eval_every != 0 {
        planned_evals += 1;
    }

    let chars_per_tok = 4.4_f64;
    let avg_prompt_chars: f64 = schema
        .questions
        .values()
        .map(|q| {
            let mut n = q.instructions.len();
            if let Some(c) = &q.criteria {
                n += match c {
                    serde_json::Value::Array(items) => items
                        .iter()
                        .map(|v| v.as_str().map_or(8, str::len) + 4)
                        .sum(),
                    serde_json::Value::Object(map) => map
                        .iter()
                        .map(|(k, v)| k.len() + v.as_str().map_or(8, str::len) + 6)
                        .sum(),
                    _ => 0,
                };
            }
            n
        })
        .sum::<usize>() as f64
        / schema.questions.len().max(1) as f64;
    let prompt_toks = ((avg_prompt_chars / chars_per_tok).ceil() + 5.0).min(256.0);
    let mean_state_toks = (mean_chars / chars_per_tok).max(4.0);
    let p95_state_toks = (p95_chars / chars_per_tok).max(mean_state_toks);

    let room = (max_len as f64 - prompt_toks - 4.0).max(32.0);
    let windows = if matches!(req.chunk_strategy, ChunkStrategy::SlidingWindow) {
        (mean_state_toks / room)
            .ceil()
            .clamp(1.0, req.max_windows.max(1) as f64)
    } else {
        1.0
    };
    let toks_per_row: f64 = match paradigm {
        "laya_joint_decision" => {
            n_questions as f64 * (mean_state_toks.min(room) + prompt_toks + 2.0) * windows
        }
        "nli_cross_encoder" => {
            total_options as f64
                * (mean_state_toks.min((max_len as f64 - 28.0).max(32.0)) + 28.0)
                * windows
        }
        "mlm_cloze" => {
            n_questions as f64
                * (mean_state_toks.min((max_len as f64 - 36.0).max(32.0)) + 36.0)
                * windows
        }
        _ => (mean_state_toks.min((max_len as f64 - 4.0).max(32.0)) + 4.0) * windows,
    };
    let p95_seq_toks = (p95_state_toks + prompt_toks).min(max_len as f64);

    let full_epoch_steps = epochs.saturating_mul(steps_per_epoch).max(1);
    let step_frac = (planned_steps as f64 / full_epoch_steps as f64).min(1.0);
    let estimated_tokens =
        ((effective_train_rows as f64) * (epochs as f64) * toks_per_row * step_frac).round() as u64;

    // Throughput scaling from L2 L4 calibration (`multilingual` 322M LoRA = 26,500 tok/s).
    let params_m = ckpt
        .and_then(|c| c.param_count().strip_suffix('M'))
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(322.0);
    let param_factor = (322.0 / params_m.max(20.0)).powf(0.65).clamp(0.45, 2.2);
    let method_factor = if req.method.eq_ignore_ascii_case("full") {
        0.65
    } else {
        1.0
    };
    let auto_gc = p95_seq_toks > 768.0
        || (is_cuda && vram_gb <= 16.0 && p95_seq_toks > 512.0)
        || (req.method.eq_ignore_ascii_case("full")
            && is_cuda
            && vram_gb <= 24.0
            && p95_seq_toks > 384.0);
    let gc_factor = if auto_gc { 0.55 } else { 1.0 };
    let compile_active =
        is_cuda && !req.smoke_test && !auto_gc && total_examples.saturating_mul(epochs) >= 50_000;
    let eager_factor = if is_cuda && !compile_active {
        0.72
    } else {
        1.0
    };

    let estimated_tok_per_sec =
        (base_tps * param_factor * method_factor * gc_factor * eager_factor).max(100.0);

    let val_sample_cap = req.val_sample_rows.unwrap_or(2048);
    let val_sample_rows = if val_sample_cap == 0 {
        val_rows
    } else {
        val_rows.min(val_sample_cap)
    };

    let startup_secs = 12.0
        + 30.0 * (effective_train_rows as f64 / 1_000_000.0)
        + if compile_active { 36.0 } else { 0.0 };
    let eval_tps = estimated_tok_per_sec * 1.4;
    let mid_eval_secs =
        ((planned_evals + 1) as f64) * (val_sample_rows as f64 * toks_per_row / eval_tps);
    let final_val_secs = if val_rows > val_sample_rows {
        val_rows as f64 * toks_per_row / eval_tps
    } else {
        0.0
    };
    let train_secs = estimated_tokens as f64 / estimated_tok_per_sec;
    let estimated_secs = startup_secs + train_secs + mid_eval_secs + final_val_secs;
    let estimated_hours = estimated_secs / 3600.0;
    let estimated_cost_usd = estimated_hours * hourly_usd;

    let mut warnings = Vec::new();
    if let Some(limit_h) = req.max_hours
        && estimated_hours > limit_h
    {
        warnings.push(format!(
            "Estimated time ({estimated_hours:.1} h) exceeds --max-hours {limit_h:.1} h. Training will stop early at a checkpoint; raise --max-hours or pass --max-train-rows / --max-steps."
        ));
    }
    if let Some(budget) = req.budget_usd
        && estimated_cost_usd > budget
    {
        warnings.push(format!(
            "Estimated cost (${estimated_cost_usd:.2}) exceeds --budget-usd ${budget:.2}. Raise --budget-usd or pass --max-train-rows / --max-steps."
        ));
    }

    Ok(TrainingPreview {
        checkpoint: req.checkpoint.clone(),
        method: req.method.clone(),
        hardware_label: hw_label,
        source_train_rows,
        effective_train_rows,
        val_rows,
        val_sample_rows,
        epochs,
        epochs_reason: epoch_choice.reason,
        batch_size_label: bs_label,
        effective_batch_size: eff_bs,
        steps_per_epoch,
        planned_steps,
        eval_every,
        planned_evals,
        estimated_tokens,
        estimated_tok_per_sec,
        estimated_secs,
        estimated_hours,
        hourly_usd,
        estimated_cost_usd,
        show_cost: matches!(req.hardware, PreviewHardware::AwsInstance { .. }),
        warnings,
    })
}

/// True when `CUDA_VISIBLE_DEVICES` is explicitly set to empty or a sentinel that hides all GPUs.
fn cuda_hidden_by_env() -> bool {
    match std::env::var("CUDA_VISIBLE_DEVICES") {
        Ok(val) => {
            let t = val.trim();
            t.is_empty()
                || t == "-1"
                || t.eq_ignore_ascii_case("none")
                || t.eq_ignore_ascii_case("nodevfiles")
        }
        Err(_) => false,
    }
}

/// True when local training must stay on CPU (`--cpu`, `--device cpu`, `LEMMATA_DEVICE=cpu`,
/// `--cuda cpu`, or `CUDA_VISIBLE_DEVICES=""`).
fn force_cpu_training(run: &crate::cli::FinetuneRunArgs) -> bool {
    run.cpu
        || TRAIN_DEVICE.get().copied() == Some(DeviceChoice::Cpu)
        || std::env::var("LEMMATA_DEVICE")
            .ok()
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("cpu"))
        || run
            .prepare
            .cuda
            .as_deref()
            .is_some_and(|c| c.eq_ignore_ascii_case("cpu"))
        || cuda_hidden_by_env()
}

/// Read local AWS provider defaults (no subprocess or network calls) for pre-launch previews.
fn aws_config_for_preview() -> crate::provider::aws::AwsConfig {
    let dir = |name| {
        std::env::var_os(name)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    let path = dir("XDG_CONFIG_HOME")
        .or_else(|| Some(dir("HOME")?.join(".config")))
        .map(|d| d.join("lemmata/providers.toml"));
    path.and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|t| crate::provider::aws::AwsConfig::parse(&t).ok())
        .unwrap_or_default()
}

/// Build a pre-launch [`TrainingPreview`] directly from `lemmata finetune run` CLI arguments.
pub fn preview_for_run_args(
    run: &crate::cli::FinetuneRunArgs,
    max_len: Option<u32>,
) -> Result<TrainingPreview> {
    let prep = &run.prepare;
    let train_path = match (&prep.train, &prep.split_dir) {
        (Some(p), _) => p.clone(),
        (None, Some(dir)) => dir.join("train.jsonl"),
        (None, None) => bail!("Specify --split-dir or --train"),
    };
    let val_path = prep
        .val
        .clone()
        .or_else(|| prep.split_dir.as_ref().map(|d| d.join("val.jsonl")));

    let aws_cfg = run.remote.on.provider.map(|_| aws_config_for_preview());
    let force_cpu = force_cpu_training(run);
    let hardware = if let Some(cfg) = &aws_cfg {
        let params_billion = ModelSpec::locate(&prep.checkpoint, None)
            .ok()
            .and_then(|m| {
                m.family
                    .param_count()
                    .strip_suffix('M')
                    .and_then(|s| s.parse::<f64>().ok())
                    .map(|mb| mb / 1e3)
            });
        let raw_bytes = std::fs::metadata(&train_path).ok().map(|m| m.len());
        let scaled_bytes = match (
            raw_bytes,
            prep.max_train_rows
                .as_deref()
                .and_then(|s| MaxTrainRows::parse(s).ok()),
        ) {
            (Some(b), Some(MaxTrainRows::Percent(p))) => {
                Some(((b as f64) * (p / 100.0)).round() as u64)
            }
            (b, _) => b,
        };
        let hw_spec = crate::provider::JobHardwareSpec {
            kind: crate::provider::ModelKind::Encoder,
            params_billion,
            qlora: prep.qlora,
            expected_minutes: None,
            instance_type: run.remote.on.instance_type.clone(),
            dataset_bytes: scaled_bytes,
            dataset_rows: None,
            estimated_tokens: scaled_bytes.map(|b| b / 4),
        };
        let inst = crate::provider::explain_choice(&hw_spec, &cfg.default_instance_type)
            .map(|(chosen, _)| chosen)
            .unwrap_or_else(|_| {
                run.remote
                    .on
                    .instance_type
                    .clone()
                    .unwrap_or_else(|| cfg.default_instance_type.clone())
            });
        let hourly = aws_preview_hourly_usd(&inst, &run.remote.on.aws.aws_hourly_usd);
        PreviewHardware::AwsInstance {
            instance_type: inst,
            hourly_usd: hourly,
        }
    } else if force_cpu {
        PreviewHardware::LocalCpu {
            hourly_usd: run.ledger.gpu_hourly_usd,
        }
    } else {
        let gpus = crate::gpu::gpus();
        if let Some(g) = gpus.first() {
            PreviewHardware::LocalGpu {
                name: g.name.clone(),
                vram_gb: g.memory_mib as f64 / 1024.0,
                hourly_usd: run.ledger.gpu_hourly_usd,
            }
        } else if cfg!(target_os = "macos") {
            PreviewHardware::LocalMps {
                hourly_usd: run.ledger.gpu_hourly_usd,
            }
        } else {
            PreviewHardware::LocalCpu {
                hourly_usd: run.ledger.gpu_hourly_usd,
            }
        }
    };

    let max_hours = run
        .remote
        .max_hours
        .or_else(|| aws_cfg.as_ref().map(|c| c.max_hours_default));

    estimate_training_preview(&PreviewRequest {
        train_path,
        val_path,
        schema_path: prep.schema.clone(),
        checkpoint: prep.checkpoint.clone(),
        direct_head: prep.direct_head,
        method: prep.method.clone(),
        max_len: max_len.map(|n| n as usize),
        chunk_strategy: prep.chunk_strategy,
        max_windows: prep.max_windows as usize,
        epochs: prep.epochs,
        batch_size: prep.batch_size.clone(),
        grad_accum: prep.grad_accum,
        max_train_rows: prep.max_train_rows.clone(),
        max_steps: prep.max_steps,
        eval_steps: run.eval_steps,
        val_sample_rows: run.val_sample_rows,
        smoke_test: run.smoke_test,
        hardware,
        max_hours,
        budget_usd: run.remote.budget_usd,
    })
}

/// Format a [`TrainingPreview`] as a compact, <= 80-column pre-launch summary.
pub fn format_training_preview(p: &TrainingPreview) -> String {
    let mut out = String::new();
    let tok_str = if p.estimated_tokens >= 1_000_000 {
        format!("~{:.1}M", p.estimated_tokens as f64 / 1e6)
    } else if p.estimated_tokens >= 1_000 {
        format!("~{:.1}k", p.estimated_tokens as f64 / 1e3)
    } else {
        format!("~{}", p.estimated_tokens)
    };
    let time_str = if p.estimated_secs >= 3600.0 {
        format!("~{:.2} h", p.estimated_hours)
    } else if p.estimated_secs >= 60.0 {
        format!("~{:.1} min", p.estimated_secs / 60.0)
    } else {
        format!("~{:.0} s", p.estimated_secs)
    };
    let speed_str = if p.estimated_tok_per_sec >= 1000.0 {
        format!("{:.1}k tok/s", p.estimated_tok_per_sec / 1000.0)
    } else {
        format!("{:.0} tok/s", p.estimated_tok_per_sec)
    };
    let rows_part = if p.effective_train_rows < p.source_train_rows {
        format!(
            "{} / {} train (capped)",
            format_int_commas(p.effective_train_rows as u64),
            format_int_commas(p.source_train_rows as u64)
        )
    } else {
        format!("{} train", format_int_commas(p.effective_train_rows as u64))
    };
    let val_part = if p.val_sample_rows < p.val_rows {
        format!(
            "{}/{} val sample, final on all {}",
            format_int_commas(p.val_sample_rows as u64),
            format_int_commas(p.val_rows as u64),
            format_int_commas(p.val_rows as u64)
        )
    } else {
        format!("{} val", format_int_commas(p.val_rows as u64))
    };
    out.push_str(&format!(
        "Training preview ({}, {}, {})\n",
        p.checkpoint, p.method, p.hardware_label
    ));
    out.push_str(&format!("  Rows    {rows_part} | {val_part}\n"));
    out.push_str(&format!("  Epochs  {}\n", p.epochs_reason));
    out.push_str(&format!("  Tokens  {tok_str} tokens\n"));
    out.push_str(&format!(
        "  Steps   {} (batch {}, ~{} evals every {} steps)\n",
        format_int_commas(p.planned_steps as u64),
        p.batch_size_label,
        p.planned_evals,
        format_int_commas(p.eval_every as u64)
    ));
    out.push_str(&format!("  Time    {time_str} (est. {speed_str})\n"));
    if p.show_cost {
        out.push_str(&format!(
            "  Cost    ~${:.2} (at ${:.2}/hr)\n",
            p.estimated_cost_usd, p.hourly_usd
        ));
    }
    for w in &p.warnings {
        out.push_str(&format!("! {w}\n"));
    }
    out
}

/// Format a [`TrainingPreview`] as a single-line JSON event for `--progress jsonl` / non-TTY stderr.
pub fn format_training_preview_jsonl(p: &TrainingPreview) -> String {
    serde_json::json!({
        "event": "preview",
        "checkpoint": p.checkpoint,
        "method": p.method,
        "hardware": p.hardware_label,
        "source_train_rows": p.source_train_rows,
        "effective_train_rows": p.effective_train_rows,
        "val_rows": p.val_rows,
        "val_sample_rows": p.val_sample_rows,
        "epochs": p.epochs,
        "epochs_reason": p.epochs_reason,
        "batch_size": p.batch_size_label,
        "effective_batch_size": p.effective_batch_size,
        "steps_per_epoch": p.steps_per_epoch,
        "planned_steps": p.planned_steps,
        "eval_every": p.eval_every,
        "planned_evals": p.planned_evals,
        "estimated_tokens": p.estimated_tokens,
        "estimated_tok_per_sec": p.estimated_tok_per_sec.round() as u64,
        "estimated_secs": (p.estimated_secs * 10.0).round() / 10.0,
        "estimated_hours": (p.estimated_hours * 100.0).round() / 100.0,
        "hourly_usd": p.hourly_usd,
        "estimated_cost_usd": (p.estimated_cost_usd * 100.0).round() / 100.0,
        "warnings": p.warnings,
    })
    .to_string()
}

fn compute_state_merkle(items: &[DataItem]) -> String {
    let mut digests: Vec<String> = items
        .iter()
        .map(|it| {
            Sha256::digest(it.state_text().as_bytes())
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        })
        .collect();
    digests.sort_unstable();
    Sha256::digest(digests.join("\n").as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// A split's rows. A malformed `.jsonl` line is an error here: the reader only warns and skips it,
/// and the bundle would train or validate on fewer rows than the file has.
fn read_split(path: &Path, questions: &BTreeMap<String, Question>) -> Result<Vec<DataItem>> {
    let items = FileSource::new(path).read_items_for(questions)?;
    let jsonl = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("jsonl"));
    if jsonl {
        let lines = count_jsonl_rows(path)?;
        if lines != items.len() {
            bail!(
                "{} of {lines} rows in {} are not valid JSON (see the warnings above). Fix or delete them.",
                lines.abs_diff(items.len()),
                path.display()
            );
        }
    }
    Ok(items)
}

/// Labels as every metric reads them, each under its question: train.py must learn from the answers
/// that lemmata scores. Returns what was left out because training cannot use it, such as a yes/no
/// label of 0.8.
fn canonical_labels(
    items: &mut [DataItem],
    questions: &BTreeMap<String, Question>,
    multi_label: bool,
) -> Option<String> {
    let mut left_out = 0usize;
    let mut first = None;
    for item in items {
        let Some(gt) = item.ground_truth.take() else {
            continue;
        };
        let mut labels = gt.clone();
        let unnamed = labels.remove("default");
        for (qid, q) in questions {
            let Some(raw) = resolve_ground_truth_for_question(Some(&gt), qid, q, questions.len())
            else {
                continue;
            };
            let label = match q.qtype {
                QuestionType::Noul => parse_noul_ground_truth(raw).map(Into::into),
                QuestionType::Score if raw.is_number() => Some(raw.clone()),
                QuestionType::Score => parse_score_ground_truth(raw).map(Into::into),
                QuestionType::Choice => match raw.as_array() {
                    Some(one) if !multi_label => one.first().filter(|_| one.len() == 1).cloned(),
                    _ => is_ground_truth_for(q.qtype, raw).then(|| raw.clone()),
                },
            };
            labels.retain(|known, _| !known.eq_ignore_ascii_case(qid));
            if let Some(label) = label {
                labels.insert(qid.clone(), label);
            } else {
                left_out += 1;
                first.get_or_insert_with(|| format!("{raw} for '{qid}' in row {}", item.id));
            }
        }
        if let Some(raw) = unnamed.filter(|_| labels.is_empty()) {
            left_out += 1;
            first.get_or_insert_with(|| format!("{raw} in row {}", item.id));
        }
        item.ground_truth = Some(labels);
    }
    first.map(|f| {
        format!(
            "left out {left_out} label(s) that training cannot use, first {f}. A list of labels needs --multi-label"
        )
    })
}

/// Write rows as lemmata read them, for train.py: it knows only `DataItem`'s fields, and both
/// sides must hash the same text.
fn write_canonical_jsonl(items: &[DataItem], dst: &Path) -> Result<()> {
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut w = std::io::BufWriter::new(File::create(dst)?);
    for item in items {
        serde_json::to_writer(&mut w, item)?;
        w.write_all(b"\n")?;
    }
    w.flush()?;
    Ok(())
}

/// `train.py` with its PEP 723 header pointing at the `cuda` wheels.
pub fn render_train_py(cuda: CudaBackend) -> String {
    match cuda {
        CudaBackend::Cu126 => TRAIN_PY_TEMPLATE.to_string(),
        CudaBackend::Cu129 => TRAIN_PY_TEMPLATE.replace(
            "https://download.pytorch.org/whl/cu126",
            "https://download.pytorch.org/whl/cu129",
        ),
        CudaBackend::Cpu => TRAIN_PY_TEMPLATE.replace(
            r#"{ index = "pytorch-cuda", marker = "sys_platform == 'linux'" }"#,
            r#"{ index = "pytorch-cpu", marker = "sys_platform == 'linux'" }"#,
        ),
    }
}

fn render_run_md(
    run_id: &str,
    repo: &str,
    backbone: &str,
    method: FinetuneMethod,
    out_dir: &Path,
    train_args: &[String],
) -> String {
    let out_disp = out_dir.display();
    let train = train_command(train_args);
    format!(
        "# Lemmata Fine-Tuning Bundle: `{run_id}`\n\n\
         - **Base Checkpoint**: `{repo}` (`{backbone}`)\n\
         - **Method**: `{method}`\n\
         - **Safety Guarantee**: `test.jsonl` is NEVER included in this bundle.\n\n\
         ## 1. Local Preflight / Smoke Test (Optional)\n\
         ```bash\n\
         python3 {out_disp}/bundle/train.py --dry-validate\n\
         (cd {out_disp}/bundle && uv run train.py --smoke-test --cpu)\n\
         ```\n\n\
         ## 2. Run on External AWS GPU (`g6.xlarge` L4 / `g5.xlarge` A10G / `g6e.xlarge` L40S)\n\
         ```bash\n\
         # Push lightweight bundle (~1-10 MB) to GPU instance:\n\
         lemmata finetune push --run {out_disp} --remote ubuntu@ec2-gpu:~/ft/{run_id}\n\n\
         # On the GPU instance (zero virtualenv/conda setup required):\n\
         curl -LsSf https://astral.sh/uv/install.sh | sh\n\
         cd ~/ft/{run_id}/bundle && {train}\n\
         # train.py saves checkpoints as it goes. After a Spot interruption or a crash, go on with:\n\
         # {train} --resume\n\
         ```\n\n\
         ## 3. Pull Adapter Artifacts Back & Run Paired Evaluation\n\
         ```bash\n\
         lemmata finetune pull --run {out_disp} --remote ubuntu@ec2-gpu:~/ft/{run_id}\n\
         lemmata finetune verify --artifact {out_disp}/artifacts\n\
         lemmata classify --adapter {out_disp}/artifacts \"Sample text\" --schema {out_disp}/bundle/schema.json\n\
         ```\n",
        method = method.as_str(),
    )
}

/// The shell command that trains with these flags of train.py. It must start in the bundle: `uv`
/// would also read the settings of another folder.
pub fn train_command(train_args: &[String]) -> String {
    let words = ["uv".to_string(), "run".to_string()]
        .into_iter()
        .chain(uv_with(train_args))
        .chain(["train.py".to_string()])
        .chain(train_args.iter().cloned());
    words.map(|w| shell_quote(&w)).collect::<Vec<_>>().join(" ")
}

/// What `uv run` must install for `train_args`: train.py does not list the trackers as packages.
fn uv_with(train_args: &[String]) -> Vec<String> {
    [("--wandb", "wandb"), ("--tensorboard", "tensorboard")]
        .into_iter()
        .filter(|(flag, _)| train_args.iter().any(|a| a == flag))
        .flat_map(|(_, package)| ["--with".to_string(), package.to_string()])
        .collect()
}

/// `word` as one word of a POSIX shell command.
pub fn shell_quote(word: &str) -> String {
    crate::ui::term::shell_quote(word)
}

fn dir_files_bytes_recursive(dir: &Path) -> u64 {
    let mut sum = 0u64;
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                sum += dir_files_bytes_recursive(&p);
            } else if let Ok(m) = entry.metadata() {
                sum += m.len();
            }
        }
    }
    sum
}

/// The longest input the model in `dir` reads, from the encoder's own config.json, as train.py's
/// `position_limit` finds it. `None` when the base is not on this machine.
pub(crate) fn position_limit(dir: &Path) -> Option<usize> {
    let encoder = dir.join("encoder/config.json");
    let cfg = if encoder.exists() {
        encoder
    } else {
        dir.join("config.json")
    };
    let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(cfg).ok()?).ok()?;
    crate::model::native::position_limit(&cfg)
}

/// The index of the option that `name` names in the question of `judge`: a choice's key or text, a
/// score level's number, a noul's true/false (yes/no, 1/0).
fn option_index(judge: &QuestionJudge, name: &str) -> Option<usize> {
    let n = name.trim().to_lowercase();
    match judge.qtype() {
        QuestionType::Choice => judge.find(name),
        QuestionType::Score => n
            .parse::<f64>()
            .ok()
            .map(f64::round)
            .filter(|v| *v >= 0.0 && *v < judge.labels().len() as f64)
            .map(|v| v as usize),
        QuestionType::Noul => match n.as_str() {
            "false" | "no" | "0" => Some(0),
            "true" | "yes" | "1" => Some(1),
            _ => None,
        },
    }
}

/// A row a teacher labelled (`metadata.label_source` = `teacher:<provider>:<model>`), not a human.
pub fn is_teacher_row(item: &DataItem) -> bool {
    item.metadata
        .get("label_source")
        .and_then(|v| v.as_str())
        .is_some_and(|s| s.split(':').next() == Some("teacher"))
}

/// Refuse teacher fields train.py cannot use (Interface 1): a confidence outside [0, 1], and
/// probabilities that name no option or fall outside [0, 1], or, unless multi-label, do not sum to 1.
fn check_teacher_fields(
    items: &[DataItem],
    questions: &BTreeMap<String, Question>,
    multi_label: bool,
) -> Result<()> {
    for item in items {
        let row = &item.id;
        let per_question = |field: &str| -> Result<Vec<(&Question, &str, &serde_json::Value)>> {
            let Some(v) = item.metadata.get(field).filter(|v| !v.is_null()) else {
                return Ok(Vec::new());
            };
            let map = v.as_object().ok_or_else(|| {
                anyhow!("row {row}: metadata.{field} must be an object {{question_id: ...}}")
            })?;
            map.iter()
                .map(|(qid, v)| match questions.get(qid) {
                    Some(q) => Ok((q, qid.as_str(), v)),
                    None => {
                        bail!("row {row}: {field}.{qid}: '{qid}' is not a question in the schema")
                    }
                })
                .collect()
        };
        for (_, qid, c) in per_question("teacher_confidence")? {
            if !c.as_f64().is_some_and(|c| (0.0..=1.0).contains(&c)) {
                bail!("row {row}: teacher_confidence.{qid} must be in [0, 1], not {c}");
            }
        }
        for (q, qid, dist) in per_question("teacher_probs")? {
            let dist = dist.as_object().ok_or_else(|| {
                anyhow!("row {row}: teacher_probs.{qid} must be an object {{option: probability}}")
            })?;
            let judge = QuestionJudge::new(qid, q, &BTreeMap::new());
            let mut seen = BTreeSet::new();
            let mut sum = 0.0;
            for (name, p) in dist {
                let i = option_index(&judge, name).ok_or_else(|| {
                    anyhow!(
                        "row {row}: teacher_probs.{qid}: '{name}' is not an option of '{qid}' (options: {})",
                        q.render_options().join(" | ")
                    )
                })?;
                if !seen.insert(i) {
                    bail!("row {row}: teacher_probs.{qid} names option '{name}' twice");
                }
                let p = p
                    .as_f64()
                    .filter(|p| (0.0..=1.0).contains(p))
                    .ok_or_else(|| {
                        anyhow!("row {row}: teacher_probs.{qid}.{name} must be in [0, 1], not {p}")
                    })?;
                sum += p;
            }
            let multi = multi_label && q.qtype == QuestionType::Choice;
            if !multi && (sum - 1.0).abs() > 1e-3 {
                bail!("row {row}: teacher_probs.{qid} sums to {sum}, not 1");
            }
        }
    }
    Ok(())
}

/// Val, cal, and test hold gold labels only: refuse `path` when it holds teacher-labelled rows.
fn refuse_teacher_rows(path: &Path, items: &[DataItem]) -> Result<()> {
    let ids: Vec<&str> = items
        .iter()
        .filter(|it| is_teacher_row(it))
        .map(|it| it.id.as_str())
        .collect();
    if !ids.is_empty() {
        bail!(
            "{} holds {} teacher-labelled row(s) ({}{}): val, cal, and test take gold labels only, so teacher rows go in train",
            path.display(),
            ids.len(),
            ids[..ids.len().min(10)].join(", "),
            if ids.len() > 10 { ", ..." } else { "" }
        );
    }
    Ok(())
}

/// `--class-weights` as the bundle records it: `"auto"`, `"none"`, or the
/// `{question_id: {option: weight}}` object (from a file or inline), each option named as
/// [`option_index`] reads it.
fn parse_class_weights(
    spec: &str,
    questions: &BTreeMap<String, Question>,
) -> Result<serde_json::Value> {
    let spec = spec.trim();
    if spec.eq_ignore_ascii_case("auto") || spec.eq_ignore_ascii_case("none") {
        return Ok(spec.to_lowercase().into());
    }
    let raw = if spec.starts_with('{') {
        spec.to_string()
    } else {
        std::fs::read_to_string(spec).with_context(|| {
            format!(
                "--class-weights takes auto, none, a JSON file, or inline JSON; cannot read {spec}"
            )
        })?
    };
    let weights: serde_json::Map<String, serde_json::Value> = serde_json::from_str(&raw)
        .context("--class-weights JSON must be an object {question_id: {option: weight}}")?;
    for (qid, options) in &weights {
        let q = questions
            .get(qid)
            .ok_or_else(|| anyhow!("--class-weights: '{qid}' is not a question in the schema"))?;
        let options = options.as_object().ok_or_else(|| {
            anyhow!("--class-weights: '{qid}' needs an object {{option: weight}}")
        })?;
        let judge = QuestionJudge::new(qid, q, &BTreeMap::new());
        for (name, w) in options {
            if option_index(&judge, name).is_none() {
                bail!(
                    "--class-weights: '{name}' is not an option of '{qid}' (options: {})",
                    q.render_options().join(" | ")
                );
            }
            if !w.as_f64().is_some_and(|w| w.is_finite() && w >= 0.0) {
                bail!("--class-weights: '{qid}' option '{name}' needs a weight >= 0, not {w}");
            }
        }
    }
    Ok(weights.into())
}

/// `finetune prepare` options from its arguments and the global `--max-len`, with the wheels
/// already chosen.
pub fn prepare_options(
    prep: &crate::cli::FinetunePrepareArgs,
    cuda: CudaBackend,
    max_len: Option<u32>,
) -> Result<PrepareOptions> {
    let model = ModelSpec::locate(&prep.checkpoint, None)?;
    options_on(model, prep, cuda, max_len)
}

/// The options for [`external::prepare_external`] when an external trainer trains `prep`'s base.
/// `None`: `train.py` trains it, with [`prepare_options`].
fn external_options(
    prep: &crate::cli::FinetunePrepareArgs,
    max_len: Option<u32>,
) -> Result<Option<(PrepareOptions, external::ExternalOptions)>> {
    let trainer = external::trainer_for(&prep.checkpoint, prep.trainer_cmd.as_deref())?;
    let hf = HfRepo::parse(&prep.checkpoint)?;
    let Some(hf) = hf.filter(|_| trainer != external::Trainer::TrainPy) else {
        if prep.qlora {
            bail!("--qlora is for T-Decision-1. train.py trains this base, with --method lora.");
        }
        return Ok(None);
    };
    if prep.cuda.is_some() {
        bail!("--cuda is for train.py. An external trainer brings its own PyTorch.");
    }
    if prep.max_train_rows.is_some() {
        bail!(
            "--max-train-rows is not supported for external trainers; slice the train split first."
        );
    }
    if prep.max_steps.is_some() {
        bail!("--max-steps is not supported for external trainers; pass --epochs instead.");
    }
    let opts = options_on(external::base_spec(&hf), prep, CudaBackend::Cu126, max_len)?;
    let ext = external::ExternalOptions {
        trainer_cmd: prep.trainer_cmd.clone(),
        qlora: prep.qlora,
        trust_remote_code: prep.trust_remote_code,
    };
    Ok(Some((opts, ext)))
}

/// Writes the bundle for the trainer of `prep`'s base: `train.py`, with these wheels, or an external
/// one. `tar` packs it too.
pub fn write_bundle(
    prep: &crate::cli::FinetunePrepareArgs,
    cuda: CudaBackend,
    max_len: Option<u32>,
    tar: bool,
) -> Result<(PrepareOptions, PrepareReport)> {
    let controls = BundleControls::from_prepare_args(prep)?;
    let (opts, ext) = match external_options(prep, max_len)? {
        Some((opts, ext)) => (opts, Some(ext)),
        None => (prepare_options(prep, cuda, max_len)?, None),
    };
    let opts = PrepareOptions {
        create_tar: tar,
        ..opts
    };
    let _lock = lock_artifacts(&opts.out_dir)?;
    let report = match &ext {
        Some(ext) => external::prepare_external(&opts, ext)?,
        None => prepare_bundle_with_controls(&opts, &controls)?,
    };
    Ok((opts, report))
}

fn options_on(
    model: ModelSpec,
    prep: &crate::cli::FinetunePrepareArgs,
    cuda: CudaBackend,
    max_len: Option<u32>,
) -> Result<PrepareOptions> {
    let method = prep.method.parse::<FinetuneMethod>()?;
    let (_, batch_size) = parse_batch_size_arg(prep.batch_size.as_deref())?;
    let grad_accum = prep.grad_accum.unwrap_or(2);
    if grad_accum == 0 {
        bail!("--grad-accum must be >= 1");
    }
    if let Some(0) = prep.epochs {
        bail!("--epochs must be >= 1");
    }
    if let Some(0) = prep.max_steps {
        bail!("--max-steps must be >= 1");
    }
    let epochs = prep.epochs.unwrap_or(4);
    Ok(PrepareOptions {
        split_dir: prep.split_dir.clone(),
        train_file: prep.train.clone(),
        val_file: prep.val.clone(),
        cal_file: prep.cal.clone(),
        forbid_test_file: prep.forbid_test.clone(),
        schema_path: prep.schema.clone(),
        model,
        hf: HfRepo::parse(&prep.checkpoint)?,
        direct_head: prep.direct_head,
        method,
        rank: prep.rank,
        alpha: prep.alpha,
        use_rslora: !prep.no_rslora,
        lora_dropout: prep.lora_dropout,
        unfreeze_laya_head: prep.unfreeze_laya_head,
        epochs,
        lr: prep.lr,
        lr_head: prep.lr_head,
        batch_size,
        grad_accum,
        label_smoothing: prep.label_smoothing,
        neftune_alpha: prep.neftune_alpha,
        rdrop_alpha: prep.rdrop_alpha,
        multi_label: prep.multi_label,
        max_len: max_len.map(|n| n as usize),
        head_max_len: prep.head_max_len.map(|n| n as usize),
        chunk_strategy: prep.chunk_strategy,
        max_windows: prep.max_windows as usize,
        class_weights: prep.class_weights.clone(),
        focal_gamma: prep.focal_gamma,
        grad_checkpointing: prep.grad_checkpointing.clone(),
        distill_alpha: prep.distill_alpha,
        distill_temp: prep.distill_temp,
        teacher_weight: prep.teacher_weight,
        taxonomy_depth_weights: prep.taxonomy_depth_weights.clone(),
        cuda,
        seed: prep.seed,
        create_tar: prep.tar,
        out_dir: prep.out.clone(),
        train_args: trainer_args(&prep.trainer, TRAIN_DEVICE.get().copied()),
    })
}

/// A fine-tune that [`check_training_setup`] accepted, with what [`prepare_bundle`] needs of it.
#[derive(Debug)]
pub struct TrainingSetup {
    /// How lemmata names the base, and what train.py downloads.
    slug: String,
    repo_id: String,
    base_dir: PathBuf,
    /// Trains direct-classifier heads.
    direct: bool,
    defaults: ParadigmPeftDefaults,
    schema: Schema,
    max_len: usize,
    head_budget: usize,
    class_weights: serde_json::Value,
    warnings: Vec<String>,
}

/// Refuse a fine-tune whose base, method, heads, schema, and settings cannot train together, or
/// whose result lemmata could not serve. This reads the schema and the base's config, and no
/// dataset, so a caller can check every fine-tune of a plan before the first one takes GPU time.
pub fn check_training_setup(opts: &PrepareOptions) -> Result<TrainingSetup> {
    let ckpt = opts.model.family;
    if opts.model.adapter_dir.is_some() || (opts.model.model_dir.is_some() && opts.hf.is_none()) {
        bail!("finetune trains a checkpoint slug or a downloaded hf:<org>/<repo>");
    }
    // How lemmata names the base, and what train.py downloads.
    let (slug, repo_id) = match &opts.hf {
        Some(hf) => (hf.to_string(), hf.repo_id()),
        None => (ckpt.short_name().to_string(), ckpt.repo_id().to_string()),
    };
    if opts.hf.is_some() && ckpt == Checkpoint::NeoBert {
        bail!(
            "{slug} trains only with the Python code in its repository, and lemmata never runs code from an hf: base. Pass -c neobert for the built-in NeoBERT."
        );
    }
    let base_dir = opts.model.base_weights_dir();
    // A base encoder has no head to train, so it gets direct heads.
    let direct = opts.direct_head || is_base_encoder(&base_dir);
    let defaults = peft_defaults_for(ckpt, opts.unfreeze_laya_head, direct)?;
    let laya = defaults.paradigm == "laya_joint_decision";
    if opts.hf.is_some() && defaults.paradigm == "nli_cross_encoder" && !has_nli_labels(&base_dir) {
        bail!(
            "{slug} has a classifier that is not an NLI head: id2label in its config.json names no entailment label. Pass --direct-head to train a new head per question on its encoder."
        );
    }
    if opts.rank == 0 && opts.method != FinetuneMethod::Full {
        bail!("LoRA/DoRA rank (--rank) must be >= 1");
    }
    if opts.epochs == 0 {
        bail!("--epochs must be >= 1");
    }
    if opts.batch_size == 0 || opts.grad_accum == 0 {
        bail!("--batch-size and --grad-accum must be >= 1");
    }

    let schema = Schema::load(&opts.schema_path)?;
    if schema.entries.is_empty() {
        bail!(
            "Schema {} contains no questions",
            opts.schema_path.display()
        );
    }
    let weighted = opts.focal_gamma > 0.0 || opts.class_weights != "none";
    let mut warnings = schema.check_training(direct, opts.rdrop_alpha, weighted)?;

    let position_limit = position_limit(&base_dir);
    let max_len = match opts.max_len {
        Some(n) if !(1..=8192).contains(&n) => bail!("--max-len must be 1 to 8192, not {n}"),
        Some(n) => match position_limit {
            Some(limit) if n > limit => bail!(
                "--max-len {n} is more than {slug} reads: its config.json has positions for {limit} tokens"
            ),
            _ => n,
        },
        None => match defaults.paradigm {
            "nli_cross_encoder" => ckpt.context_window().min(512),
            "mlm_cloze" => ckpt.context_window().min(2048),
            "direct_classifier" => 512,
            _ => ckpt.context_window(),
        }
        .min(position_limit.unwrap_or(usize::MAX)),
    };
    let head_budget = match opts.head_max_len {
        Some(_) if !laya => bail!(
            "--head-max-len sets a Laya checkpoint's option-head budget, and {slug} is not Laya"
        ),
        Some(n) if n == 0 || n >= max_len => {
            bail!(
                "--head-max-len must be 1 to {} (below --max-len), not {n}",
                max_len - 1
            )
        }
        Some(n) => n,
        None => ckpt.head_budget(),
    };
    for (flag, v) in [
        ("--focal-gamma", opts.focal_gamma),
        ("--neftune-alpha", opts.neftune_alpha),
        ("--rdrop-alpha", opts.rdrop_alpha),
        ("--lr", opts.lr.unwrap_or(0.0)),
        ("--lr-head", opts.lr_head.unwrap_or(0.0)),
    ] {
        if !(v.is_finite() && v >= 0.0) {
            bail!("{flag} must be >= 0, not {v}");
        }
    }
    if opts.method != FinetuneMethod::Full && !(opts.alpha.is_finite() && opts.alpha > 0.0) {
        bail!("--alpha must be > 0, not {}", opts.alpha);
    }
    if opts.max_windows == 0 {
        bail!("--max-windows must be >= 1");
    }
    if !matches!(opts.grad_checkpointing.as_str(), "auto" | "on" | "off") {
        bail!(
            "--grad-checkpointing must be auto, on, or off, not '{}'",
            opts.grad_checkpointing
        );
    }
    let class_weights = parse_class_weights(&opts.class_weights, &schema.questions)?;
    for (flag, v) in [
        ("--distill-alpha", opts.distill_alpha),
        ("--teacher-weight", opts.teacher_weight),
        ("--lora-dropout", opts.lora_dropout),
        ("--label-smoothing", opts.label_smoothing),
    ] {
        if !(0.0..=1.0).contains(&v) {
            bail!("{flag} must be 0 to 1, not {v}");
        }
    }
    if !(opts.distill_temp.is_finite() && opts.distill_temp > 0.0) {
        bail!("--distill-temp must be > 0, not {}", opts.distill_temp);
    }

    for (qid, q) in &schema.questions {
        match q.validate(qid, head_budget) {
            Ok(w) => warnings.extend(w),
            Err(e) => bail!("Schema validation failed: {e}"),
        }
    }
    Ok(TrainingSetup {
        slug,
        repo_id,
        base_dir,
        direct,
        defaults,
        schema,
        max_len,
        head_budget,
        class_weights,
        warnings,
    })
}

/// Whether the classifier in `dir` scores entailment, which training and serving both look up in
/// its config's `id2label`.
fn has_nli_labels(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|cfg| {
            let labels = cfg.get("id2label")?.as_object()?;
            let mut names = labels.values().filter_map(|l| l.as_str());
            Some(names.any(|l| l.to_lowercase().starts_with("entail")))
        })
        .unwrap_or(false)
}

/// Packs `out_dir/bundle` into `out_dir/bundle.tar.gz`.
fn pack_bundle(out_dir: &Path) -> Result<PathBuf> {
    let mut tar = Command::new("tar");
    if cfg!(target_os = "macos") {
        // A Mac's tar adds a `._` file for each file, and attributes that a Linux host warns of.
        tar.env("COPYFILE_DISABLE", "1").arg("--no-xattrs");
    }
    let status = tar
        .args(["-czf", "bundle.tar.gz", "bundle"])
        .current_dir(out_dir)
        .status()
        .context("Cannot run `tar`")?;
    if !status.success() {
        bail!(
            "`tar` could not pack {} ({status})",
            out_dir.join("bundle").display()
        );
    }
    Ok(out_dir.join("bundle.tar.gz"))
}

/// Validate dataset splits, check zero train/test overlap, and generate a portable GPU bundle.
pub fn prepare_bundle(opts: &PrepareOptions) -> Result<PrepareReport> {
    prepare_bundle_with_controls(
        opts,
        &BundleControls {
            epochs_explicit: true,
            ..BundleControls::default()
        },
    )
}

fn prepare_bundle_with_controls(
    opts: &PrepareOptions,
    controls: &BundleControls,
) -> Result<PrepareReport> {
    let ckpt = opts.model.family;
    let TrainingSetup {
        slug,
        repo_id,
        base_dir,
        direct,
        defaults,
        schema,
        max_len,
        head_budget,
        class_weights,
        mut warnings,
    } = check_training_setup(opts)?;
    let questions = &schema.questions;
    // The commit that these files came from, and their folder in the repo, so that a GPU host
    // downloads the same ones.
    let (hf_revision, local_subdir) = pinned_source(&base_dir, &repo_id).unzip();
    if hf_revision.is_none() {
        warnings.push(format!(
            "No download record in {} names the commit of {repo_id}, so a host without these files trains on its newest one. Pin it with `lemmata models download {slug}`.",
            base_dir.display()
        ));
    }

    let (train_src, val_src, cal_src, test_src, split_id) = if let Some(sdir) = &opts.split_dir {
        if !sdir.exists() {
            bail!("Split directory does not exist: {}", sdir.display());
        }
        let tr = opts
            .train_file
            .clone()
            .unwrap_or_else(|| sdir.join("train.jsonl"));
        let vl = opts
            .val_file
            .clone()
            .unwrap_or_else(|| sdir.join("val.jsonl"));
        let cl = opts
            .cal_file
            .clone()
            .or_else(|| Some(sdir.join("cal.jsonl")).filter(|p| p.exists()));
        let ts = opts
            .forbid_test_file
            .clone()
            .or_else(|| Some(sdir.join("test.jsonl")).filter(|p| p.exists()));
        let ds_manifest = std::fs::read_to_string(sdir.join("dataset_manifest.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());
        let ds_manifest_id = ds_manifest.and_then(|v| {
            v.get("split_id")
                .and_then(|x| x.as_str())
                .map(String::from)
                .or_else(|| {
                    v.get("source_sha256")
                        .and_then(|x| x.as_str())
                        .map(|s| short_digest(s, 16))
                })
        });
        (tr, vl, cl, ts, ds_manifest_id)
    } else {
        let tr = opts.train_file.clone().ok_or_else(|| {
            anyhow!("Specify either --split-dir <DIR> or --train <FILE> + --val <FILE>")
        })?;
        let vl = opts
            .val_file
            .clone()
            .ok_or_else(|| anyhow!("Specify --val <FILE> alongside --train <FILE>"))?;
        (
            tr,
            vl,
            opts.cal_file.clone(),
            opts.forbid_test_file.clone(),
            None,
        )
    };

    if !train_src.exists() {
        bail!("Training split file not found: {}", train_src.display());
    }
    if !val_src.exists() {
        bail!("Validation split file not found: {}", val_src.display());
    }
    if let Some(ref ts) = test_src
        && (ts == &train_src || ts == &val_src || cal_src.as_ref() == Some(ts))
    {
        bail!(
            "Locked test file ({}) cannot also be passed as train, val, or cal!",
            ts.display()
        );
    }

    // Every file of a split holds the same rewrite, so one warning is enough.
    if item_transform().preprocessor.is_none()
        && let Some(held) = held_rewrite(&train_src)?
    {
        warnings.push(format!(
            "{} was split with {}. Pass the flags of the split here too: the rows are read as they are, and the model's manifest then names the rewrite that its inputs need",
            train_src.display(),
            describe(Some(&held))
        ));
    }

    let mut read = |path: &Path| -> Result<Vec<DataItem>> {
        let mut items = read_split(path, &schema.label_ids(false))?;
        schema.name_labels(&mut items);
        if let Some(left_out) = canonical_labels(&mut items, questions, opts.multi_label) {
            warnings.push(format!("{}: {left_out}", path.display()));
        }
        Ok(items)
    };
    let mut train_items = read(&train_src)?;
    let val_items = read(&val_src)?;
    let cal_items = cal_src.as_deref().map(read).transpose()?;

    if train_items.is_empty() {
        bail!("Training split {} is empty", train_src.display());
    }
    if val_items.is_empty() {
        bail!("Validation split {} is empty", val_src.display());
    }
    let source_train_rows = train_items.len();
    if let Some(spec) = &controls.max_train_rows {
        let keep = spec.resolve(source_train_rows);
        if keep < source_train_rows {
            let idxs = deterministic_sample_indices(source_train_rows, keep, opts.seed);
            let mut idx_pos = 0usize;
            let mut cur = 0usize;
            train_items.retain(|_| {
                let keep_this = idxs.get(idx_pos).copied() == Some(cur);
                if keep_this {
                    idx_pos += 1;
                }
                cur += 1;
                keep_this
            });
        }
    }
    let epoch_choice = choose_epochs(
        controls.epochs_explicit.then_some(opts.epochs),
        train_items.len(),
        direct,
    )?;
    let resolved_epochs = epoch_choice.epochs;
    check_teacher_fields(&train_items, questions, opts.multi_label)?;
    refuse_teacher_rows(&val_src, &val_items)?;
    if let (Some(path), Some(items)) = (&cal_src, &cal_items) {
        refuse_teacher_rows(path, items)?;
    }

    // Verify ground-truth presence across schema questions
    let count_labeled = |items: &[DataItem]| -> usize {
        items
            .iter()
            .filter(|it| {
                questions.iter().any(|(qid, q)| {
                    resolve_ground_truth_for_question(
                        it.ground_truth.as_ref(),
                        qid,
                        q,
                        questions.len(),
                    )
                    .is_some_and(|label| is_ground_truth_for(q.qtype, label))
                }) || schema.is_labeled(it)
            })
            .count()
    };
    let labeled_train = count_labeled(&train_items);
    if labeled_train == 0 {
        bail!(
            "No items in {} have ground-truth labels matching schema {}",
            train_src.display(),
            opts.schema_path.display()
        );
    }
    if count_labeled(&val_items) == 0 {
        bail!(
            "No items in {} have ground-truth labels matching schema {}",
            val_src.display(),
            opts.schema_path.display()
        );
    }

    // Build leakage filter across train ∪ val ∪ cal and check locked test split BEFORE bundling!
    // With --trajectory-format / --preprocessor it hashes the text before and after the rewrite,
    // so a nondeterministic preprocessor cannot hide a test row; the bundle holds the rewrite.
    let filter_of = |sets: [Option<&[DataItem]>; 3]| {
        let mut f = TrainedInputsFilter::default();
        for set in sets.into_iter().flatten() {
            f.extend_from(&TrainedInputsFilter::from_items(set));
        }
        f
    };
    let mut filter = filter_of([Some(&train_items), Some(&val_items), cal_items.as_deref()]);
    // Val gates and cal calibrates, so a teacher row must not repeat one of their items.
    let mut held_out = filter_of([None, Some(&val_items), cal_items.as_deref()]);
    let teacher_rows = |items: &[DataItem]| -> Vec<DataItem> {
        items
            .iter()
            .filter(|i| is_teacher_row(i))
            .cloned()
            .collect()
    };
    let mut teacher = teacher_rows(&train_items);
    let transformed = item_transform().is_active();
    let final_rows = |path, items| schema.training_rows(prepare_file_items(path, items)?);
    let train_items = final_rows(&train_src, train_items)?;
    let val_items = final_rows(&val_src, val_items)?;
    let cal_items = match &cal_src {
        Some(path) => cal_items.map(|c| final_rows(path, c)).transpose()?,
        None => None,
    };
    if transformed {
        filter.extend_from(&filter_of([
            Some(&train_items),
            Some(&val_items),
            cal_items.as_deref(),
        ]));
        held_out.extend_from(&filter_of([None, Some(&val_items), cal_items.as_deref()]));
        teacher.extend(teacher_rows(&train_items));
    }
    let repeats = held_out.check_overlap(&teacher);
    if repeats.has_overlap() {
        let mut ids: Vec<&String> = repeats
            .exact_overlap_ids
            .iter()
            .chain(&repeats.normalized_overlap_ids)
            .collect();
        ids.sort();
        ids.dedup();
        bail!(
            "{} teacher-labelled rows in {} repeat val or cal items ({}). Teacher rows must label unlabeled data: drop them, or label the item in its split",
            ids.len(),
            train_src.display(),
            ids.iter()
                .take(5)
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        );
    }

    let expected_test_file_sha256 = if let Some(ref ts) = test_src {
        let check = |test_items: &[DataItem]| -> Result<()> {
            let leak = filter.check_overlap(test_items);
            if leak.has_overlap() {
                bail!(
                    "Preflight leakage check FAILED before bundle creation: {} exact and {} normalized state collisions found between train/val/cal and test split {} (e.g. {:?}). Re-run `lemmata dataset split`.",
                    leak.exact_overlap_ids.len(),
                    leak.normalized_overlap_ids.len(),
                    ts.display(),
                    leak.exact_overlap_ids
                        .iter()
                        .chain(&leak.normalized_overlap_ids)
                        .take(5)
                        .collect::<Vec<_>>()
                );
            }
            Ok(())
        };
        let test_items = FileSource::new(ts).read_items_for(&schema.label_ids(false))?;
        refuse_teacher_rows(ts, &test_items)?;
        check(&test_items)?;
        if transformed {
            check(&prepare_file_items(ts, test_items)?)?;
        }
        Some(sha256_file(ts)?)
    } else {
        warnings.push(
            "No locked test.jsonl was supplied at bundle creation time; pass --test-file during `finetune verify` and `experiment`."
                .to_string(),
        );
        None
    };

    // Assemble `<out_dir>/bundle/` (strictly excluding test.jsonl!)
    let bundle_dir = opts.out_dir.join("bundle");
    let data_dir = bundle_dir.join("data");
    if data_dir.join("test.jsonl").exists() {
        std::fs::remove_file(data_dir.join("test.jsonl"))?;
    }
    std::fs::create_dir_all(&data_dir)?;
    std::fs::create_dir_all(opts.out_dir.join("artifacts"))?;
    external::clear(&bundle_dir)?;

    let mut splits_map = BTreeMap::new();

    let mut train_items = train_items;
    let depths = &opts.taxonomy_depth_weights;
    crate::engine::hierarchical::weigh_labels(&mut train_items, questions, depths)?;
    let train_dst = data_dir.join("train.jsonl");
    write_canonical_jsonl(&train_items, &train_dst)?;
    splits_map.insert(
        "train".to_string(),
        BundleSplitEntry {
            rel_path: "data/train.jsonl".to_string(),
            rows: train_items.len(),
            file_sha256: sha256_file(&train_dst)?,
            state_merkle_sha256: compute_state_merkle(&train_items),
        },
    );

    let val_dst = data_dir.join("val.jsonl");
    write_canonical_jsonl(&val_items, &val_dst)?;
    splits_map.insert(
        "val".to_string(),
        BundleSplitEntry {
            rel_path: "data/val.jsonl".to_string(),
            rows: val_items.len(),
            file_sha256: sha256_file(&val_dst)?,
            state_merkle_sha256: compute_state_merkle(&val_items),
        },
    );

    let cal_rows = if let Some(ci) = &cal_items {
        let cal_dst = data_dir.join("cal.jsonl");
        write_canonical_jsonl(ci, &cal_dst)?;
        splits_map.insert(
            "cal".to_string(),
            BundleSplitEntry {
                rel_path: "data/cal.jsonl".to_string(),
                rows: ci.len(),
                file_sha256: sha256_file(&cal_dst)?,
                state_merkle_sha256: compute_state_merkle(ci),
            },
        );
        ci.len()
    } else {
        0
    };

    debug_assert!(!data_dir.join("test.jsonl").exists());

    // Write canonical schema.json
    let schema_dst = bundle_dir.join("schema.json");
    std::fs::write(&schema_dst, serde_json::to_string_pretty(&schema.entries)?)?;
    let schema_sha256 = compute_schema_hash(&schema.entries);
    schema.write_heads(&bundle_dir)?;

    let questions_summary: BTreeMap<String, serde_json::Value> = schema
        .entries
        .iter()
        .map(|(qid, q)| {
            (
                qid.clone(),
                serde_json::json!({
                    "type": q.kind(),
                    "num_options": q.outputs(),
                }),
            )
        })
        .collect();

    let local_base_st = base_dir.join("model.safetensors");
    let local_base_header_sha256 = local_base_st
        .exists()
        .then(|| safetensors_header_sha256(&local_base_st))
        .transpose()?;

    let default_lr = match opts.method {
        FinetuneMethod::Full => 2.0e-5,
        FinetuneMethod::Lora | FinetuneMethod::Dora => defaults.default_lr_lora,
    };
    let effective_lr = opts.lr.unwrap_or(default_lr);
    let lr_head = opts
        .lr_head
        .unwrap_or(defaults.default_lr_head * (effective_lr / default_lr));
    let method = serde_json::json!({
        "mode": opts.method.as_str(),
        "peft_type": match opts.method {
            FinetuneMethod::Lora => Some("LORA"),
            FinetuneMethod::Dora => Some("DORA"),
            FinetuneMethod::Full => None,
        },
        "r": (opts.method != FinetuneMethod::Full).then_some(opts.rank),
        "lora_alpha": (opts.method != FinetuneMethod::Full).then_some(opts.alpha),
        "use_rslora": opts.use_rslora,
        "use_dora": opts.method == FinetuneMethod::Dora,
        "lora_dropout": opts.lora_dropout,
        "target_modules": defaults.target_modules,
        "modules_to_save": defaults.modules_to_save,
    });
    let mut hyperparameters = serde_json::json!({
        "seed": opts.seed,
        "epochs": resolved_epochs,
        "batch_size": if controls.batch_size_auto {
            serde_json::json!("auto")
        } else {
            serde_json::json!(opts.batch_size)
        },
        "grad_accum": opts.grad_accum,
        "lr_lora": effective_lr,
        "lr_head": lr_head,
        "weight_decay": 0.01,
        "warmup_ratio": 0.08,
        "label_smoothing": opts.label_smoothing,
        "neftune_alpha": opts.neftune_alpha,
        "rdrop_alpha": opts.rdrop_alpha,
        "multi_label": opts.multi_label,
        "cuda_wheel": opts.cuda.as_str(),
        "class_weights": class_weights,
        "focal_gamma": opts.focal_gamma,
        "grad_checkpointing": opts.grad_checkpointing,
        "distill_alpha": opts.distill_alpha,
        "distill_temp": opts.distill_temp,
        "teacher_weight": opts.teacher_weight,
    });
    if controls.batch_size_auto {
        hyperparameters["batch_size_auto"] = serde_json::json!(true);
    }
    if controls.grad_accum_explicit {
        hyperparameters["grad_accum_explicit"] = serde_json::json!(true);
    }
    if let Some(spec) = &controls.max_train_rows {
        hyperparameters["max_train_rows"] = serde_json::json!(spec.canonical());
        hyperparameters["max_train_rows_applied"] = serde_json::json!(true);
        hyperparameters["source_train_rows"] = serde_json::json!(source_train_rows);
    }
    if let Some(max_steps) = controls.max_steps {
        hyperparameters["max_steps"] = serde_json::json!(max_steps);
    }
    // Only when given, so that the id of every other run stays what it was.
    if !depths.is_empty() {
        hyperparameters["taxonomy_depth_weights"] = serde_json::json!(depths);
    }
    let chunking = serde_json::json!({
        "strategy": opts.chunk_strategy.as_str(),
        "max_windows": opts.max_windows,
    });

    // Deterministic short hash over the base, the schema, the splits, and every training setting,
    // because a remote folder and the ledger name a model by it. How the host trains is not part of
    // it: a Spot replacement that needs other wheels or gradient checkpointing resumes the same run.
    let mut trained = hyperparameters.clone();
    if let Some(settings) = trained.as_object_mut() {
        settings.retain(|k, _| !matches!(k.as_str(), "cuda_wheel" | "grad_checkpointing"));
    }
    let mut id_seed = format!(
        "{}|{schema_sha256}|{}|{}|{}|{}|{max_len}|{head_budget}|{}",
        repo_id,
        canonical_json_string(&splits_map)?,
        canonical_json_string(&method)?,
        canonical_json_string(&trained)?,
        canonical_json_string(&chunking)?,
        canonical_json_string(&raw_input_transform().record())?,
    );
    if direct {
        id_seed.push_str("|direct_classifier");
    }
    let id_hex: String = Sha256::digest(id_seed.as_bytes())
        .iter()
        .take(4)
        .map(|b| format!("{b:02x}"))
        .collect();
    let name = match &opts.hf {
        Some(hf) => hf.repo.to_lowercase(),
        None => ckpt.short_name().to_string(),
    };
    let run_id = format!(
        "ft_{}_{}",
        name.replace(|c: char| !c.is_ascii_alphanumeric(), "_"),
        id_hex
    );

    // The base's own type: one checkpoint family can hold several.
    let model_type = crate::model::adapter::config_model_type(&base_dir)
        .unwrap_or_else(|| ckpt.model_type().to_string());
    let bundle_manifest = BundleManifest {
        manifest_version: TRAINING_MANIFEST_VERSION.to_string(),
        run_id: run_id.clone(),
        created_by_lemmata_version: env!("CARGO_PKG_VERSION").to_string(),
        split_id,
        base_model: serde_json::json!({
            "checkpoint_slug": slug,
            "repo_id": repo_id,
            "hf_revision": hf_revision,
            "local_subdir": local_subdir.unwrap_or_default(),
            "paradigm": defaults.paradigm,
            "model_type": model_type,
            "local_base_header_sha256": local_base_header_sha256,
            "max_len": max_len,
            "head_max_len": head_budget,
        }),
        schema: serde_json::json!({
            "schema_sha256": schema_sha256,
            "questions": questions_summary,
        }),
        splits: splits_map,
        expected_test_file_sha256,
        method,
        hyperparameters,
        chunking,
        preprocessor: raw_input_transform().record(),
    };

    std::fs::write(
        bundle_dir.join("bundle_manifest.json"),
        serde_json::to_string_pretty(&bundle_manifest)?,
    )?;

    // What it writes beside train.py also counts for `run_external.sh`, which starts `uv` in here.
    let train_py_path = bundle_dir.join("train.py");
    write_script(&train_py_path, render_train_py(opts.cuda).as_bytes())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&train_py_path)?.permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&train_py_path, perms)?;
    }

    std::fs::write(
        bundle_dir.join("RUN.md"),
        render_run_md(
            &run_id,
            &repo_id,
            if opts.hf.is_some() {
                &model_type
            } else {
                ckpt.backbone()
            },
            opts.method,
            &opts.out_dir,
            &opts.train_args,
        ),
    )?;

    let tar_path = match opts.create_tar {
        true => Some(pack_bundle(&opts.out_dir)?),
        false => None,
    };

    let bundle_bytes = dir_files_bytes_recursive(&bundle_dir);

    Ok(PrepareReport {
        run_id,
        out_dir: opts.out_dir.clone(),
        bundle_dir,
        tar_path,
        checkpoint: repo_id,
        paradigm: defaults.paradigm.to_string(),
        method: opts.method.as_str().to_string(),
        train_rows: train_items.len(),
        val_rows: val_items.len(),
        cal_rows,
        bundle_bytes,
        warnings,
        epochs: Some(resolved_epochs),
        epochs_reason: Some(epoch_choice.reason),
    })
}

/// Options for `lemmata finetune verify`.
#[derive(Debug, Clone)]
pub struct VerifyArtifactOptions {
    pub artifact_dir: PathBuf,
    pub split_dir: Option<PathBuf>,
    pub test_file: Option<PathBuf>,
    pub schema_path: Option<PathBuf>,
    pub base_dir: Option<PathBuf>,
}

/// Detailed 5-layer artifact verification & zero-leakage report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactVerificationReport {
    pub valid: bool,
    pub run_id: String,
    pub artifact_dir: PathBuf,
    pub base_checkpoint: String,
    pub method: String,
    pub weights_verified: bool,
    pub base_header_verified: Option<bool>,
    pub schema_verified: Option<bool>,
    pub split_hashes_verified: Option<bool>,
    pub row_leakage_checked: bool,
    pub leaked_item_ids: Vec<String>,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}

/// Execute the 5-layer local integrity & zero-leakage verification on an `artifacts/` directory.
pub fn verify_artifact(opts: &VerifyArtifactOptions) -> Result<ArtifactVerificationReport> {
    let adir = if !opts.artifact_dir.join("training_manifest.json").exists()
        && opts
            .artifact_dir
            .join("artifacts/training_manifest.json")
            .exists()
    {
        opts.artifact_dir.join("artifacts")
    } else {
        opts.artifact_dir.clone()
    };

    if !adir.exists() {
        bail!("Artifact directory does not exist: {}", adir.display());
    }

    let manifest = TrainingManifest::load(&adir)?;
    let mut errors = Vec::new();
    let mut warnings = Vec::new();

    if manifest.manifest_version != TRAINING_MANIFEST_VERSION {
        warnings.push(format!(
            "Manifest version '{}' differs from '{}'",
            manifest.manifest_version, TRAINING_MANIFEST_VERSION
        ));
    }
    if manifest.status != "completed" {
        errors.push(format!(
            "Training run status is '{}' (expected 'completed')",
            manifest.status
        ));
    }

    // Layer 1: Weights & Calibration SHA-256 Tamper Check
    let mut weights_verified = false;
    let mode = manifest.method.mode.to_ascii_lowercase();
    // `finetune merge` leaves a LoRA run's merged weights without the adapter.
    let is_adapter = ["adapter_config.json", "adapter_model.safetensors"]
        .iter()
        .any(|f| adir.join(f).exists())
        || (matches!(mode.as_str(), "lora" | "dora")
            && manifest
                .artifacts
                .merged_safetensors_header_sha256
                .is_none());
    if let Err(e) = refuse_stale_artifact(&adir, &manifest) {
        errors.push(format!("{e:#}"));
    } else if is_adapter {
        let st_path = adir.join("adapter_model.safetensors");
        if !st_path.exists() {
            errors.push(format!("Missing {}", st_path.display()));
        } else if !adir.join("adapter_config.json").exists() {
            errors.push(format!(
                "Missing {}",
                adir.join("adapter_config.json").display()
            ));
        } else {
            let actual_sha = sha256_file(&st_path)?;
            if let Some(expected_sha) = &manifest.artifacts.adapter_safetensors_sha256 {
                if &actual_sha != expected_sha {
                    errors.push(format!(
                        "Tamper/corruption detected on adapter_model.safetensors: expected SHA-256 {expected_sha}, got {actual_sha}"
                    ));
                } else {
                    weights_verified = true;
                }
            } else {
                warnings.push(
                    "Manifest omits artifacts.adapter_safetensors_sha256; verified header format only."
                        .to_string(),
                );
                let _ = crate::model::inspect_safetensors(&st_path)?;
                weights_verified = true;
            }
        }
    } else {
        let st_path = adir.join("model.safetensors");
        if !st_path.exists() {
            errors.push(format!("Missing merged weights {}", st_path.display()));
        } else {
            let actual_hdr = safetensors_header_sha256(&st_path)?;
            if let Some(expected_hdr) = &manifest.artifacts.merged_safetensors_header_sha256 {
                if &actual_hdr != expected_hdr {
                    errors.push(format!(
                        "Merged model.safetensors header SHA-256 mismatch: expected {expected_hdr}, got {actual_hdr}"
                    ));
                } else {
                    weights_verified = true;
                }
            } else {
                weights_verified = true;
            }
        }
    }

    for (key, file, expected) in [
        (
            "calibration_sha256",
            "lemmata_calibration.json",
            &manifest.artifacts.calibration_sha256,
        ),
        (
            "direct_head_sha256",
            "direct_head.safetensors",
            &manifest.artifacts.direct_head_sha256,
        ),
    ] {
        let Some(expected) = expected else { continue };
        let path = adir.join(file);
        if !path.exists() {
            errors.push(format!(
                "Manifest records {key}, but {} is missing",
                path.display()
            ));
        } else {
            let actual = sha256_file(&path)?;
            if &actual != expected {
                errors.push(format!(
                    "{file} SHA-256 mismatch: expected {expected}, got {actual}"
                ));
            }
        }
    }

    // Layer 2: Base Checkpoint Header SHA-256 Compatibility Check
    let base_st = opts
        .base_dir
        .clone()
        .or_else(|| {
            let bm = &manifest.base_model;
            downloaded_base_dir(&bm.checkpoint_slug, &bm.repo_id)
        })
        .map(|d| d.join("model.safetensors"));

    let base_header_verified = if let Some(bst) = base_st.filter(|p| p.exists()) {
        if let Some(remote_hdr) = &manifest.base_model.remote_base_header_sha256 {
            let local_hdr = safetensors_header_sha256(&bst)?;
            if &local_hdr != remote_hdr {
                let what = format!(
                    "Base checkpoint incompatibility: adapter was trained against safetensors header {}, but local {} has header {}",
                    short_digest(remote_hdr, 16),
                    bst.display(),
                    short_digest(&local_hdr, 16)
                );
                // A whole model does not load the base again.
                if is_adapter && !allow_base_mismatch() {
                    errors.push(what);
                } else {
                    warnings.push(what);
                }
                Some(false)
            } else {
                Some(true)
            }
        } else {
            None
        }
    } else {
        None
    };

    // Layer 3: Schema SHA-256 Check
    let schema_verified = if let Some(sp) = &opts.schema_path {
        let cur_sha = compute_schema_hash(&Schema::load(sp)?.entries);
        if !manifest.schema.schema_sha256.is_empty() && cur_sha != manifest.schema.schema_sha256 {
            errors.push(format!(
                "Schema digest ({}) differs from training schema digest ({})",
                short_digest(&cur_sha, 12),
                short_digest(&manifest.schema.schema_sha256, 12)
            ));
            Some(false)
        } else {
            Some(true)
        }
    } else {
        None
    };

    errors.extend(transform_mismatch(&adir));

    // Layer 4 & Layer 5: Split File Hash Guard + Row-Level Binary Search (`trained_inputs.sha256.bin`)
    let effective_test_file = opts.test_file.clone().or_else(|| {
        opts.split_dir
            .as_ref()
            .map(|d| d.join("test.jsonl"))
            .filter(|p| p.exists())
    });

    let guard = &manifest.dataset_provenance.locked_test_guard;
    let filter_path = trained_inputs_filter(&adir, guard.trained_inputs_filter_file.as_deref())?;

    let mut split_hashes_verified = None;
    let mut row_leakage_checked = false;
    let mut leaked_item_ids = Vec::new();

    if let Some(ref test_path) = effective_test_file {
        if !test_path.exists() {
            bail!("Test file does not exist: {}", test_path.display());
        }
        let test_sha = sha256_file(test_path)?;
        // train.py hashed the served text, so hash the test rows the same way. The ids of the
        // questions it was trained on tell their label columns from the inputs.
        let trained = &manifest.schema.questions;
        let kind = |q: &serde_json::Value| q["type"].as_str().unwrap_or_default().to_string();
        let questions = trained
            .iter()
            .map(|(id, q)| (id.clone(), reader_question(&kind(q))));
        let rows = FileSource::new(test_path).read_items_for(&questions.collect())?;
        let test_items = prepare_file_items(test_path, rows)?;
        let test_merkle = compute_state_merkle(&test_items);
        let dp = &manifest.dataset_provenance;
        let mut split_collision = false;

        for (split_label, split_prov) in [
            ("train", Some(&dp.train)),
            ("val", dp.val.as_ref()),
            ("cal", dp.cal.as_ref()),
        ] {
            if let Some(sp) = split_prov {
                let file_match = !sp.file_sha256.is_empty() && sp.file_sha256 == test_sha;
                let merkle_match =
                    !sp.state_merkle_sha256.is_empty() && sp.state_merkle_sha256 == test_merkle;
                if file_match || merkle_match {
                    errors.push(format!(
                        "DATA LEAKAGE DETECTED: test file {} matches training '{split_label}' split digest!",
                        test_path.display()
                    ));
                    split_collision = true;
                }
            }
        }

        if let Some(expected_test_sha) = &dp.locked_test_guard.expected_test_file_sha256
            && expected_test_sha != &test_sha
        {
            warnings.push(format!(
                "Test file {} SHA-256 ({}) differs from locked test split recorded at prepare time ({}). Running row-level overlap guard.",
                test_path.display(),
                short_digest(&test_sha, 12),
                short_digest(expected_test_sha, 12)
            ));
        }
        split_hashes_verified = Some(!split_collision);

        if filter_path.exists() {
            let filter = TrainedInputsFilter::load_from_file(&filter_path)?;
            let check = filter.check_overlap(&test_items);
            row_leakage_checked = true;
            if check.has_overlap() {
                for id in &check.exact_overlap_ids {
                    leaked_item_ids.push(format!("{id} (exact)"));
                }
                for id in &check.normalized_overlap_ids {
                    leaked_item_ids.push(format!("{id} (normalized)"));
                }
                errors.push(format!(
                    "ROW-LEVEL DATA LEAKAGE DETECTED: {} exact and {} normalized test items in {} were present in train/val/cal during fine-tuning!",
                    check.exact_overlap_ids.len(),
                    check.normalized_overlap_ids.len(),
                    test_path.display()
                ));
            }
        } else {
            warnings.push(format!(
                "Missing {} — row-level state leakage filter could not be checked.",
                filter_path.display()
            ));
        }
    } else if filter_path.exists() {
        // Still validate binary integrity of `trained_inputs.sha256.bin` even when no test file is given.
        let _ = TrainedInputsFilter::load_from_file(&filter_path)?;
    }

    let valid = errors.is_empty();
    Ok(ArtifactVerificationReport {
        valid,
        run_id: manifest.run_id,
        artifact_dir: adir,
        base_checkpoint: manifest.base_model.repo_id,
        method: manifest.method.mode,
        weights_verified,
        base_header_verified,
        schema_verified,
        split_hashes_verified,
        row_leakage_checked,
        leaked_item_ids,
        errors,
        warnings,
    })
}

/// An error when this run's `--trajectory-format` / `--preprocessor` differ from the ones
/// `artifact_dir` was trained with (the `preprocessor` that train.py copies from the bundle into
/// `training_manifest.json`). The leakage checks hash the served text, so they would miss every
/// overlap. Artifacts without that field are not checked.
pub fn transform_mismatch(artifact_dir: &Path) -> Option<String> {
    let bytes = std::fs::read(artifact_dir.join("training_manifest.json")).ok()?;
    let manifest: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    let trained: Option<PreprocessorRecord> =
        serde_json::from_value(manifest.get("preprocessor")?.clone()).ok()?;
    let serving = raw_input_transform().record();
    let show = |r: &Option<PreprocessorRecord>| serde_json::to_string(r).unwrap_or_default();
    (trained != serving).then(|| {
        format!(
            "Items were transformed with {} for training but with {} now: pass the same --trajectory-format, --max-tool-chars, and --preprocessor, or the model reads text unlike its training text and the leakage checks compare different text",
            show(&trained),
            show(&serving)
        )
    })
}

/// Guard helper invoked by `experiment` and `test` before evaluating a fine-tuned model/adapter
/// on `test_items`. Returns `Ok(Some(report))` when `candidate_dir` contains `training_manifest.json`.
pub fn guard_eval_against_training_leakage(
    spec: &ModelSpec,
    test_file: Option<&Path>,
    test_items: &[DataItem],
    questions: &BTreeMap<String, impl Serialize>,
    allow_leakage: bool,
) -> Result<Option<ArtifactVerificationReport>> {
    let active_dir = spec.active_config_dir();
    if !active_dir.join("training_manifest.json").exists() {
        return Ok(None);
    }

    let opts = VerifyArtifactOptions {
        artifact_dir: active_dir.clone(),
        split_dir: None,
        test_file: test_file.map(Path::to_path_buf),
        schema_path: None,
        // A whole model's own weights are not the base it was trained on.
        base_dir: spec.adapter_dir.is_some().then(|| spec.base_weights_dir()),
    };
    let mut report = verify_artifact(&opts)?;

    let cur_schema_sha = compute_schema_hash(questions);
    if let Some(manifest) = TrainingManifest::load_opt(&active_dir)
        && !manifest.schema.schema_sha256.is_empty()
    {
        if manifest.schema.schema_sha256 != cur_schema_sha {
            report.schema_verified = Some(false);
            report.warnings.push(format!(
                "Evaluation schema digest ({}) differs from fine-tuning schema digest ({})",
                short_digest(&cur_schema_sha, 12),
                short_digest(&manifest.schema.schema_sha256, 12)
            ));
        } else {
            report.schema_verified = Some(true);
        }
    }

    // Even if `test_file` was `None` (e.g. directory or in-memory items), check `test_items` against `trained_inputs.sha256.bin`.
    let filter_path = active_dir.join("trained_inputs.sha256.bin");
    if !report.row_leakage_checked && filter_path.exists() && !test_items.is_empty() {
        let filter = TrainedInputsFilter::load_from_file(&filter_path)?;
        let check = filter.check_overlap(test_items);
        report.row_leakage_checked = true;
        if check.has_overlap() {
            for id in &check.exact_overlap_ids {
                report.leaked_item_ids.push(format!("{id} (exact)"));
            }
            for id in &check.normalized_overlap_ids {
                report.leaked_item_ids.push(format!("{id} (normalized)"));
            }
            report.errors.push(format!(
                "ROW-LEVEL DATA LEAKAGE DETECTED: {} exact and {} normalized evaluation items were seen during fine-tuning!",
                check.exact_overlap_ids.len(),
                check.normalized_overlap_ids.len()
            ));
            report.valid = false;
        }
    }

    if !report.valid && !allow_leakage {
        bail!(
            "Refusing to evaluate contaminated or invalid fine-tuned artifact '{}' (pass --allow-leakage to override):\n  - {}",
            active_dir.display(),
            report.errors.join("\n  - ")
        );
    }
    if !report.valid {
        // --allow-leakage excuses the overlap with the evaluation items and nothing else. An error
        // that is left without a test file is one of the artifact itself.
        let artifact = verify_artifact(&VerifyArtifactOptions {
            test_file: None,
            ..opts
        })?;
        if !artifact.valid {
            bail!(
                "Refusing to evaluate invalid fine-tuned artifact '{}' (--allow-leakage covers only the overlap with training data):\n  - {}",
                active_dir.display(),
                artifact.errors.join("\n  - ")
            );
        }
    }
    Ok(Some(report))
}

/// The `items` that the training of `spec` saw, for a command whose fit needs answers as unsure as
/// those to new items. The filter of the trained texts holds val and cal too, and cannot tell their
/// rows from those of train. So one of these splits passes only as a whole, by its digest: no weight
/// was fitted on it.
pub fn trained_items(spec: &ModelSpec, items: &[DataItem]) -> Result<Vec<DataItem>> {
    let dir = spec.active_config_dir();
    let Some(manifest) = TrainingManifest::load_if_present(&dir)? else {
        return Ok(Vec::new());
    };
    let splits = manifest.dataset_provenance;
    let name = splits.locked_test_guard.trained_inputs_filter_file;
    let filter = trained_inputs_filter(&dir, name.as_deref())?;
    let is_split = |split: &SplitProvenance, items: &[DataItem]| {
        !split.state_merkle_sha256.is_empty()
            && split.state_merkle_sha256 == compute_state_merkle(items)
    };
    if !filter.exists() {
        // Only the whole of train is known without it.
        let is_train = is_split(&splits.train, items);
        return Ok(if is_train { items.to_vec() } else { Vec::new() });
    }
    let filter = TrainedInputsFilter::load_from_file(&filter)?;
    let seen = |item: &&DataItem| {
        filter
            .check_overlap(std::slice::from_ref(*item))
            .has_overlap()
    };
    let seen: Vec<DataItem> = items.iter().filter(seen).cloned().collect();
    let held_out = [splits.val, splits.cal];
    if held_out
        .iter()
        .flatten()
        .any(|split| is_split(split, &seen))
    {
        return Ok(Vec::new());
    }
    Ok(seen)
}

/// The one-line verdict `finetune run` prints: which verification layers were skipped, if any
/// (a layer is skipped when its input, such as the locked test split, was not given).
pub fn verified_summary(rep: &ArtifactVerificationReport) -> String {
    let skipped: Vec<&str> = [
        (rep.base_header_verified.is_none(), "2"),
        (rep.schema_verified.is_none(), "3"),
        (rep.split_hashes_verified.is_none(), "4"),
        (!rep.row_leakage_checked, "5"),
    ]
    .into_iter()
    .filter_map(|(skip, n)| skip.then_some(n))
    .collect();
    match skipped.split_last() {
        None => "Fine-tuned and verified".into(),
        Some((last, [])) => format!("Fine-tuned and verified, except layer {last} (skipped)"),
        Some((last, rest)) => format!(
            "Fine-tuned and verified, except layers {} and {last} (skipped)",
            rest.join(", ")
        ),
    }
}

/// Format an `ArtifactVerificationReport` as a frameless `<= 80`-column table.
fn build_verification_report(rep: &ArtifactVerificationReport) -> crate::ui::term::Report {
    use crate::ui::term::{Cell, Column, Report, Table, Verdict, WarningBag};

    let mut table = Table::new([
        Column::left("Verification Layer"),
        Column::left("Status"),
        Column::left("Details"),
    ]);

    let badge = |ok: Option<bool>| match ok {
        Some(true) => Cell::status(Verdict::Pass, "PASS"),
        Some(false) => Cell::status(Verdict::Fail, "FAIL"),
        None => Cell::status(Verdict::Warn, "SKIP"),
    };

    table.row([
        Cell::text("1. Adapter / Weights SHA-256"),
        badge(Some(rep.weights_verified)),
        Cell::text(clean(&format!("Run {} ({})", rep.run_id, rep.method))),
    ]);

    table.row([
        Cell::text("2. Base Safetensors Header"),
        badge(rep.base_header_verified),
        Cell::text(clean(&rep.base_checkpoint)),
    ]);

    table.row([
        Cell::text("3. Schema Digest Match"),
        badge(rep.schema_verified),
        Cell::text("Question & option schema compatibility"),
    ]);

    table.row([
        Cell::text("4. Split File Hash Guard"),
        badge(rep.split_hashes_verified),
        Cell::text("Test file SHA-256 disjoint from train/val/cal"),
    ]);

    let row_ok = rep
        .row_leakage_checked
        .then_some(rep.leaked_item_ids.is_empty());
    table.row([
        Cell::text("5. Row-Level State Filter"),
        badge(row_ok),
        Cell::text(if rep.row_leakage_checked {
            format!("{} leaked item(s)", rep.leaked_item_ids.len())
        } else {
            "Pass --test-file or --split-dir to verify".to_string()
        }),
    ]);

    let (verdict, tag, headline) = if rep.valid {
        (
            Verdict::Pass,
            "VERIFIED",
            format!("{} ({})", verified_summary(rep), rep.run_id),
        )
    } else {
        (
            Verdict::Fail,
            "FAILED",
            format!(
                "Artifact verification failed ({} error(s)).",
                rep.errors.len()
            ),
        )
    };

    let mut warnings = WarningBag::new();
    warnings.extend(&rep.warnings);

    let mut report = Report::verdict(verdict, tag, headline).table(table);
    for e in &rep.errors {
        report = report.note(format!("{} {}", crate::ui::term::FAIL, clean(e)));
    }
    report.warnings(warnings)
}

pub fn format_verification_table(rep: &ArtifactVerificationReport) -> String {
    build_verification_report(rep).render(crate::ui::term::ColorMode::for_stdout())
}

pub fn print_verification_table(rep: &ArtifactVerificationReport) -> std::io::Result<()> {
    build_verification_report(rep).print()
}

/// Planned external shell command for `finetune push` or `finetune pull`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransportPlan {
    pub program: String,
    pub args: Vec<String>,
    pub description: String,
}

impl TransportPlan {
    pub fn command_line(&self) -> String {
        let mut parts = vec![self.program.clone()];
        for a in &self.args {
            if a.contains(' ') || a.contains('*') {
                parts.push(format!("'{a}'"));
            } else {
                parts.push(a.clone());
            }
        }
        parts.join(" ")
    }
}

/// Build or execute `lemmata finetune push` (`<run_dir>/bundle/` -> `<remote>/bundle/`).
pub fn push_bundle(run_dir: &Path, remote: &str, dry_run: bool) -> Result<TransportPlan> {
    let bundle_dir = if run_dir.ends_with("bundle") {
        run_dir.to_path_buf()
    } else {
        run_dir.join("bundle")
    };
    if !bundle_dir.join("train.py").exists() && !bundle_dir.join("run_external.sh").exists() {
        bail!(
            "Bundle directory {} does not contain train.py or run_external.sh. Run `lemmata finetune prepare` first.",
            bundle_dir.display()
        );
    }
    if bundle_dir.join("data/test.jsonl").exists() {
        bail!(
            "Refusing to push bundle {}: data/test.jsonl must never be uploaded to training host!",
            bundle_dir.display()
        );
    }

    let remote_trimmed = remote.trim().trim_end_matches('/');
    if remote_trimmed.is_empty() {
        bail!("Remote destination cannot be empty");
    }

    let plan = if remote_trimmed.starts_with("s3://") {
        TransportPlan {
            program: "aws".to_string(),
            args: vec![
                "s3".to_string(),
                "sync".to_string(),
                // Its real path: with the next flag, a bundle that is itself a link uploads nothing.
                bundle_dir.canonicalize()?.display().to_string(),
                format!("{remote_trimmed}/bundle/"),
                // Or it uploads the file behind a link.
                "--no-follow-symlinks".to_string(),
                "--exclude".to_string(),
                "*test.jsonl*".to_string(),
            ],
            description: format!("Sync training bundle to {remote_trimmed}/bundle/"),
        }
    } else {
        let mut src = bundle_dir.display().to_string();
        if !src.ends_with('/') {
            src.push('/');
        }
        TransportPlan {
            program: "rsync".to_string(),
            args: vec![
                "-rtvz".to_string(), // `-a` copies links and pipes too
                "--exclude".to_string(),
                "*test.jsonl*".to_string(),
                src,
                format!("{remote_trimmed}/bundle/"),
            ],
            description: format!("Sync training bundle via SSH/rsync to {remote_trimmed}/bundle/"),
        }
    };

    if !dry_run {
        let status = Command::new(&plan.program)
            .args(&plan.args)
            .status()
            .with_context(|| format!("Failed to execute `{}`", plan.program))?;
        if !status.success() {
            bail!("`{}` failed ({status})", plan.command_line());
        }
    }

    Ok(plan)
}

/// Build or execute `lemmata finetune pull` (`<remote>/artifacts/` -> `<run_dir>/artifacts/`),
/// explicitly excluding multi-GB resumable optimizer `checkpoints/`.
pub fn pull_artifacts(run_dir: &Path, remote: &str, dry_run: bool) -> Result<TransportPlan> {
    let artifacts_dir = if run_dir.ends_with("artifacts") {
        run_dir.to_path_buf()
    } else {
        run_dir.join("artifacts")
    };
    let remote_trimmed = remote.trim().trim_end_matches('/');
    if remote_trimmed.is_empty() {
        bail!("Remote source cannot be empty");
    }

    let remote_artifacts = if remote_trimmed.ends_with("/artifacts") {
        format!("{remote_trimmed}/")
    } else {
        format!("{remote_trimmed}/artifacts/")
    };

    let plan = if remote_trimmed.starts_with("s3://") {
        TransportPlan {
            program: "aws".to_string(),
            args: vec![
                "s3".to_string(),
                "sync".to_string(),
                remote_artifacts,
                artifacts_dir.display().to_string(),
                "--exclude".to_string(),
                "checkpoints/*".to_string(),
                "--exclude".to_string(),
                "*.pt".to_string(),
            ],
            description: format!(
                "Pull lightweight fine-tuned artifacts from {remote_trimmed} (skipping optimizer checkpoints)"
            ),
        }
    } else {
        let mut dst = artifacts_dir.display().to_string();
        if !dst.ends_with('/') {
            dst.push('/');
        }
        TransportPlan {
            program: "rsync".to_string(),
            args: vec![
                "-rtvz".to_string(), // `-a` copies links and pipes too
                "--exclude".to_string(),
                "checkpoints/".to_string(),
                "--exclude".to_string(),
                "*.pt".to_string(),
                remote_artifacts,
                dst,
            ],
            description: format!(
                "Pull lightweight fine-tuned artifacts via SSH/rsync from {remote_trimmed} (skipping optimizer checkpoints)"
            ),
        }
    };

    if !dry_run {
        std::fs::create_dir_all(&artifacts_dir)?;
        let status = Command::new(&plan.program)
            .args(&plan.args)
            .status()
            .with_context(|| format!("Failed to execute `{}`", plan.program))?;
        if !status.success() {
            bail!("`{}` failed ({status})", plan.command_line());
        }
    }

    Ok(plan)
}

/// Merge a fine-tuned PEFT adapter directory into a standalone checkpoint directory (`finetune merge`).
pub fn merge_finetuned_adapter(
    adapter_dir: &Path,
    checkpoint_override: Option<&str>,
    output_dir: &Path,
    overwrite: bool,
) -> Result<MergeReport> {
    merge_finetuned_adapter_with_options(
        adapter_dir,
        checkpoint_override,
        output_dir,
        overwrite,
        false,
    )
}

/// Merge a fine-tuned PEFT adapter directory into a standalone checkpoint directory with explicit
/// `overwrite` (`--force`) and `force_f32` (`--f32`) controls.
pub fn merge_finetuned_adapter_with_options(
    adapter_dir: &Path,
    checkpoint_override: Option<&str>,
    output_dir: &Path,
    overwrite: bool,
    force_f32: bool,
) -> Result<MergeReport> {
    if output_dir.join("model.safetensors").exists() && !overwrite {
        bail!(
            "Destination directory '{}' already contains model.safetensors. Pass --force to overwrite.",
            output_dir.display()
        );
    }
    let ckpt_arg = checkpoint_override.unwrap_or("english");
    let spec = ModelSpec::resolve(ckpt_arg, Some(adapter_dir))?;
    let adir = spec
        .adapter_dir
        .as_deref()
        .filter(|d| d.join("adapter_config.json").exists())
        .ok_or_else(|| {
            anyhow!(
                "'{}' holds a whole fine-tuned model, not an adapter, so there is nothing to merge: pass that directory with -c",
                adapter_dir.display()
            )
        })?;
    merge_adapter_to_dir(&spec.base_weights_dir(), adir, output_dir, force_f32)
}

/// Count JSONL non-empty lines in a file.
pub fn count_jsonl_rows(path: &Path) -> Result<usize> {
    let f = File::open(path)?;
    let reader = BufReader::new(f);
    let mut n = 0usize;
    for line in reader.lines() {
        if !line?.trim().is_empty() {
            n += 1;
        }
    }
    Ok(n)
}

// ============================================================================
// On-host training (`lemmata finetune run`)
// ============================================================================

/// `train.py`'s exit code when a Spot interruption or a signal stopped it at a checkpoint.
pub const EXIT_INTERRUPTED: i32 = 75;

pub struct RunOptions {
    pub prepare: PrepareOptions,
    /// Arguments for `train.py`, such as `--resume`. `run` adds `--bundle-dir` and
    /// `--local-base-dir`.
    pub train_args: Vec<String>,
    /// S3 prefix that checkpoints and artifacts are copied to with `aws s3 sync`.
    pub s3_backup: Option<String>,
    pub progress: ProgressMode,
}

pub enum RunOutcome {
    /// train.py finished, and the artifact passed verification.
    Trained {
        artifacts: PathBuf,
        report: Box<ArtifactVerificationReport>,
    },
    /// train.py stopped at a resumable checkpoint (exit 75).
    Interrupted { checkpoints: PathBuf },
}

/// The bundle's train.py for these wheels, at `<cache>/trainers/<12 hex of its SHA-256>/train.py`.
/// `uv` makes one environment per script path, and Python compiles PyTorch and Transformers in each
/// new one: some seconds on an idle host, and minutes on a busy one. So `gpu setup` and all runs with
/// the same train.py start the same file.
pub(crate) fn shared_train_py(cache: &Path, cuda: CudaBackend) -> Result<PathBuf> {
    let text = render_train_py(cuda);
    let dir = cache
        .join("trainers")
        .join(&sha256_hex(text.as_bytes())[..12]);
    let path = dir.join("train.py");
    write_script(&path, text.as_bytes())?;
    Ok(path)
}

/// Guard holding the `flock` on `<out>/artifacts`. Explicitly unlocks before closing the fd so
/// a sibling thread's concurrent `fork()` -> `exec()` cannot briefly keep the lock alive.
pub(crate) struct ArtifactsLock(File);

impl Drop for ArtifactsLock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

/// Refuses `out` while a train.py trains into it. The lock is the one that train.py itself takes
/// (`only_trainer`), so it has to be free again when one starts.
fn lock_artifacts(out: &Path) -> Result<Option<ArtifactsLock>> {
    let dir = out.join("artifacts");
    // No training made the directory yet. Windows opens none, and train.py has no lock there.
    let Ok(lock) = File::open(&dir) else {
        return Ok(None);
    };
    if let Err(TryLockError::WouldBlock) = lock.try_lock() {
        bail!(
            "Another training still writes to {}. Wait until it ends, or stop it, or give this run another --out.",
            dir.display()
        );
    }
    Ok(Some(ArtifactsLock(lock))) // on a file system without locks too, as in train.py
}

/// Prepare the bundle, train it with `uv run train.py`, and verify the artifact. The base
/// weights are reused when they are downloaded already, so train.py does not fetch them again.
pub fn run(opts: &RunOptions) -> Result<RunOutcome> {
    run_with_controls(
        opts,
        &BundleControls {
            epochs_explicit: true,
            ..BundleControls::default()
        },
    )
}

fn run_with_controls(opts: &RunOptions, controls: &BundleControls) -> Result<RunOutcome> {
    let s3 = opts.s3_backup.as_deref().map(|s| s.trim_end_matches('/'));
    if let Some(s3) = s3 {
        if !s3.starts_with("s3://") {
            bail!("--s3-backup takes an S3 prefix such as s3://my-bucket/runs/ft_v1, not `{s3}`");
        }
        let aws = Command::new("aws")
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        if !aws.is_ok_and(|s| s.success()) {
            bail!("--s3-backup needs the AWS CLI (`aws`), and it does not run here");
        }
    }
    // Held while the bundle, the checkpoints, and the events change.
    let lock = lock_artifacts(&opts.prepare.out_dir)?;
    let report = prepare_bundle_with_controls(&opts.prepare, controls)?;
    if !report.warnings.is_empty() {
        if opts.progress.emits_jsonl() {
            for w in &report.warnings {
                println!("! {}", clean(w));
            }
        } else {
            let mut bag = crate::ui::term::WarningBag::new();
            bag.extend(&report.warnings);
            let _ = crate::ui::term::eprint_warnings(&bag, false);
        }
    }
    let out = &report.out_dir;
    let checkpoints = out.join("checkpoints");
    // A Spot replacement starts without the old instance's disk: bring its checkpoints back.
    if let Some(s3) = s3
        && opts.train_args.iter().any(|a| a == "--resume")
        && !checkpoints.join("last").exists()
    {
        println!("==> Restoring checkpoints from {s3}/checkpoints (none here)");
        s3_sync(format!("{s3}/checkpoints").as_ref(), checkpoints.as_ref());
    }
    let base = opts.prepare.model.base_weights_dir();
    let base = base
        .join("model.safetensors")
        .exists()
        .then(|| std::path::absolute(&base))
        .transpose()?;
    if !opts.train_args.iter().any(|a| a == "--resume") {
        // Whoever follows the events must not take an earlier run's for this one's.
        std::fs::remove_file(out.join("artifacts/events.jsonl")).ok();
    }
    let shared = shared_train_py(&cache_dir(), opts.prepare.cuda);
    let script = shared.unwrap_or_else(|e| {
        crate::ui::warn(&format!(
            "This run starts later, because Python has to compile PyTorch again: {e:#}. Set \
             LEMMATA_CACHE_DIR to a directory that you can write to."
        ));
        report.bundle_dir.join("train.py")
    });
    let mut cmd = uv_run("uv", &uv_with(&opts.train_args), &script)?;
    cmd.arg("--bundle-dir").arg(&report.bundle_dir);
    cmd.args(&opts.train_args);
    if let Some(dir) = &base {
        cmd.arg("--local-base-dir").arg(dir);
    }
    // Python holds back what it prints into a pipe, unless it is told not to.
    cmd.env("PYTHONUNBUFFERED", "1");
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    // A resumed run finds the events of its earlier attempt. They are read now, and never shown.
    let mut events = EventTail::new(out.join("artifacts/events.jsonl"));
    let _ = events.read();
    drop(lock); // train.py takes it now
    let mut child = cmd.spawn().map_err(|e| {
        anyhow!("Cannot run `uv` ({e}). Install it with `lemmata gpu setup` or `curl -LsSf https://astral.sh/uv/install.sh | sh`.")
    })?;
    signals::forward_to(child.id());
    let mut dash = Dashboard::new(opts.progress, "finetune run");
    dash.state(
        &report.run_id,
        JobState::Starting,
        "installs PyTorch and loads the model",
    );
    let status = watch(&mut child, &mut events, &mut dash, &report.run_id);
    signals::restore();
    let status = status.context("Waiting for train.py failed")?;
    let state = match status.code() {
        Some(0) => JobState::Done,
        Some(EXIT_INTERRUPTED) => JobState::Interrupted,
        _ => JobState::Failed,
    };
    dash.state(&report.run_id, state, "");
    // Takes the bars away before anything else is printed.
    drop(dash);

    match status.code() {
        Some(0) => {
            if let Some(s3) = s3 {
                s3_sync(
                    out.join("artifacts").as_ref(),
                    format!("{s3}/artifacts").as_ref(),
                );
            }
            verify_run(&opts.prepare)
        }
        Some(EXIT_INTERRUPTED) => {
            if let Some(s3) = s3 {
                s3_sync(checkpoints.as_ref(), format!("{s3}/checkpoints").as_ref());
            }
            Ok(RunOutcome::Interrupted { checkpoints })
        }
        _ => bail!("train.py failed ({status}). Its output is above."),
    }
}

/// Waits for train.py, and shows its events as the progress of job `id` and its output as lines.
fn watch(
    child: &mut Child,
    events: &mut EventTail,
    dash: &mut Dashboard,
    id: &str,
) -> std::io::Result<ExitStatus> {
    let (tx, lines) = std::sync::mpsc::channel();
    let pipes: [Option<Box<dyn Read + Send>>; 2] = [
        child.stdout.take().map(|p| Box::new(p) as _),
        child.stderr.take().map(|p| Box::new(p) as _),
    ];
    for pipe in pipes.into_iter().flatten() {
        let tx = tx.clone();
        std::thread::spawn(move || {
            let (mut pipe, mut line) = (BufReader::new(pipe), Vec::new());
            while pipe.read_until(b'\n', &mut line).is_ok_and(|n| n > 0) {
                let _ = tx.send(String::from_utf8_lossy(&line).into_owned());
                line.clear();
            }
        });
    }
    drop(tx);
    let status = loop {
        let status = child.try_wait()?;
        lines.try_iter().for_each(|line| dash.log(&line));
        // Training goes on, also when its progress cannot be read.
        for event in events.read().unwrap_or_default() {
            dash.event(id, &event);
        }
        dash.tick(Instant::now());
        match status {
            Some(status) => break status,
            None => std::thread::sleep(POLL),
        }
    };
    // The last lines. A program that train.py left behind may keep the pipes open.
    let end = Instant::now() + Duration::from_secs(1);
    while let Some(left) = end.checked_duration_since(Instant::now())
        && let Ok(line) = lines.recv_timeout(left)
    {
        dash.log(&line);
    }
    Ok(status)
}

/// Verifies what a training left in `<out_dir>/artifacts`, against its data, its schema, and the
/// local base if there is one, and prints the result. Artifacts that fail are an error.
pub(crate) fn verify_run(prep: &PrepareOptions) -> Result<RunOutcome> {
    let base = prep.model.base_weights_dir();
    let artifacts = prep.out_dir.join("artifacts");
    let report = verify_artifact(&VerifyArtifactOptions {
        artifact_dir: artifacts.clone(),
        split_dir: prep.split_dir.clone(),
        test_file: prep.forbid_test_file.clone(),
        // The schema that was trained on. Yours can be another one by now.
        schema_path: Some(prep.out_dir.join("bundle/schema.json")),
        base_dir: base.join("model.safetensors").exists().then_some(base),
    })?;
    let _ = print_verification_table(&report);
    if !report.valid {
        bail!(
            "Fine-tuning artifact verification failed: {}",
            report.errors.join("; ")
        );
    }
    Ok(RunOutcome::Trained {
        artifacts,
        report: Box::new(report),
    })
}

/// The arguments of train.py that `finetune run` takes from its own flags.
pub(crate) fn train_args(run: &crate::cli::FinetuneRunArgs) -> Vec<String> {
    let mut args = Vec::new();
    for (on, flag) in [
        (run.resume, "--resume"),
        (run.smoke_test, "--smoke-test"),
        (run.cpu, "--cpu"),
        (run.merge_full, "--merge-full"),
    ] {
        if on {
            args.push(flag.to_string());
        }
    }
    if let Some(n) = run.eval_steps {
        args.extend(["--eval-steps".into(), n.to_string()]);
    }
    if let Some(n) = run.val_sample_rows {
        args.extend(["--val-sample-rows".into(), n.to_string()]);
    }
    if let Some(n) = run.patience {
        args.extend(["--patience".into(), n.to_string()]);
    }
    if let Some(cmd) = &run.on_checkpoint_cmd {
        args.extend(["--on-checkpoint-cmd".into(), cmd.clone()]);
    }
    let device = TRAIN_DEVICE.get().copied().filter(|_| !run.cpu);
    args.extend(trainer_args(&run.prepare.trainer, device));
    args
}

/// The device to train on: a `--device` that was typed for this command. LEMMATA_DEVICE is about
/// inference on this machine, and a bundle often trains on another one.
static TRAIN_DEVICE: std::sync::OnceLock<DeviceChoice> = std::sync::OnceLock::new();

/// Set the device to train on. The first call wins.
pub fn set_train_device(choice: DeviceChoice) {
    let _ = TRAIN_DEVICE.set(choice);
}

/// The flags of train.py that `finetune prepare` and `finetune run` share. A flag that is not given
/// is left out, so that train.py's own default holds.
fn trainer_args(t: &crate::cli::TrainerArgs, device: Option<DeviceChoice>) -> Vec<String> {
    let path = |p: &Option<PathBuf>| p.as_ref().map(|p| p.display().to_string());
    let device = match device {
        None | Some(DeviceChoice::Auto) => None,
        Some(DeviceChoice::Cpu) => Some("cpu".to_string()),
        Some(DeviceChoice::Metal) => Some("mps".to_string()),
        Some(DeviceChoice::Cuda) => Some("cuda".to_string()),
    };
    let mut args = Vec::new();
    for (flag, value) in [
        ("--device", device),
        (
            "--save-every-mins",
            t.save_every_mins.map(|n| n.to_string()),
        ),
        ("--metrics-out", path(&t.metrics_out)),
        ("--tensorboard", path(&t.tensorboard)),
        ("--wandb", t.wandb.clone()),
    ] {
        if let Some(value) = value {
            args.extend([flag.to_string(), value]);
        }
    }
    match t.save_every_eval {
        Some(true) => args.push("--save-every-eval".into()),
        Some(false) => args.push("--no-save-every-eval".into()),
        None => {}
    }
    args
}

/// Refuses the flags of `finetune run` that an external trainer cannot follow.
pub(crate) fn check_external_run(run: &crate::cli::FinetuneRunArgs) -> Result<()> {
    let for_train_py = train_args(run);
    let flag = for_train_py.first().map(String::as_str);
    let flag = flag.or(run.s3_backup.is_some().then_some("--s3-backup"));
    if let Some(flag) = flag.or(run.auto_eval.then_some("--auto-eval")) {
        bail!(
            "{flag} works only with train.py, and an external trainer trains this base. Leave it out."
        );
    }
    Ok(())
}

/// `finetune run`: choose the PyTorch wheels for this host's GPU, prepare the bundle, train it,
/// and verify the artifact. An artifact that fails verification is an error.
pub fn run_from_args(
    run: &crate::cli::FinetuneRunArgs,
    max_len: Option<u32>,
) -> Result<RunOutcome> {
    let prep = &run.prepare;
    if let Some((opts, ext)) = external_options(prep, max_len)? {
        check_external_run(run)?;
        return external::run_external(&opts, &ext, run.progress);
    }
    let cuda = match &prep.cuda {
        Some(c) => c.parse::<CudaBackend>()?,
        None if force_cpu_training(run) => {
            println!("==> CPU training selected: CPU PyTorch wheels");
            CudaBackend::Cpu
        }
        None => {
            let gpus = crate::gpu::gpus();
            let wheels = crate::gpu::wheels_for(&gpus);
            match gpus.first() {
                Some(g) => println!("==> {} found: {} PyTorch wheels", g.name, wheels.as_str()),
                None => println!("==> No NVIDIA GPU found: CPU PyTorch wheels"),
            }
            wheels
        }
    };
    let controls = BundleControls::from_prepare_args(prep)?;
    let opts = RunOptions {
        prepare: prepare_options(prep, cuda, max_len)?,
        train_args: train_args(run),
        s3_backup: run.s3_backup.clone(),
        progress: run.progress,
    };
    run_with_controls(&opts, &controls)
}

/// `aws s3 sync from to`. A failed copy warns and goes on: the source files are still there.
fn s3_sync(from: &std::ffi::OsStr, to: &std::ffi::OsStr) {
    let (from_s, to_s) = (from.to_string_lossy(), to.to_string_lossy());
    println!("==> aws s3 sync {from_s} {to_s}");
    match Command::new("aws")
        .args(["s3", "sync"])
        .arg(from)
        .arg(to)
        .status()
    {
        Ok(s) if s.success() => {}
        Ok(s) => crate::ui::warn(&format!("aws s3 sync {from_s} {to_s} exited with {s}")),
        Err(e) => crate::ui::warn(&format!(
            "Cannot run the AWS CLI ({e}) to copy {from_s} to {to_s}"
        )),
    }
}

/// While `finetune run` waits for train.py. Ctrl-C reaches train.py directly (same process
/// group), so lemmata only survives it, to report the checkpoint. A SIGTERM sent to lemmata
/// alone is passed on, so train.py saves a checkpoint instead of being orphaned.
#[cfg(unix)]
mod signals {
    use std::sync::atomic::{AtomicI32, Ordering};

    static CHILD: AtomicI32 = AtomicI32::new(0);

    /// SIGTERM goes on to train.py, which saves a checkpoint and exits 75. SIGINT already reaches
    /// it from the terminal. A hangup (a dropped SSH session) sends lemmata's own output nowhere,
    /// since the terminal is gone, so lemmata lives to back the checkpoint up and exit 75.
    extern "C" fn on_signal(sig: libc::c_int) {
        // SAFETY: open, dup2 and kill are async-signal-safe.
        unsafe {
            if sig == libc::SIGHUP {
                let null = libc::open(c"/dev/null".as_ptr(), libc::O_WRONLY);
                if null >= 0 {
                    libc::dup2(null, 1);
                    libc::dup2(null, 2);
                }
            }
            let pid = CHILD.load(Ordering::Relaxed);
            if (sig == libc::SIGTERM || sig == libc::SIGHUP) && pid > 0 {
                libc::kill(pid, libc::SIGTERM);
            }
        }
    }

    pub fn forward_to(pid: u32) {
        CHILD.store(pid as i32, Ordering::Relaxed);
        let handler = on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
        // SAFETY: the handler only calls async-signal-safe functions.
        unsafe {
            libc::signal(libc::SIGINT, handler);
            libc::signal(libc::SIGTERM, handler);
            // Under nohup, hangups stay ignored.
            if libc::signal(libc::SIGHUP, handler) == libc::SIG_IGN {
                libc::signal(libc::SIGHUP, libc::SIG_IGN);
            }
        }
    }

    pub fn restore() {
        CHILD.store(0, Ordering::Relaxed);
        // SAFETY: restores the default dispositions, and an ignored SIGHUP stays ignored.
        unsafe {
            libc::signal(libc::SIGINT, libc::SIG_DFL);
            libc::signal(libc::SIGTERM, libc::SIG_DFL);
            if libc::signal(libc::SIGHUP, libc::SIG_DFL) == libc::SIG_IGN {
                libc::signal(libc::SIGHUP, libc::SIG_IGN);
            }
        }
    }
}

#[cfg(not(unix))]
mod signals {
    pub fn forward_to(_pid: u32) {}
    pub fn restore() {}
}

/// Where `lemmata models download` keeps a run's base model.
fn downloaded_base_dir(slug: &str, repo_id: &str) -> Option<PathBuf> {
    if let Ok(Some(hf)) = HfRepo::parse(slug) {
        return Some(hf.local_dir());
    }
    Checkpoint::from_str(slug)
        .or_else(|_| Checkpoint::from_str(repo_id))
        .ok()
        .map(|c| c.local_dir())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// macOS gives the files that a program writes an attribute, and its tar keeps attributes in
    /// extra files. Its own `tar -t` hides them, so this looks at the bytes.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_bundle_from_a_mac_has_no_mac_files() {
        let dir = std::env::temp_dir().join(format!("lemmata_mac_tar_{}", std::process::id()));
        std::fs::create_dir_all(dir.join("bundle")).unwrap();
        let file = dir.join("bundle/train.py");
        std::fs::write(&file, "x").unwrap();
        let mark = Command::new("xattr")
            .args(["-w", "com.example.mark", "1"])
            .arg(&file)
            .status();
        assert!(mark.unwrap().success());
        let archive = pack_bundle(&dir).unwrap();
        let bytes = Command::new("gzip").arg("-dc").arg(archive).output();
        let text = String::from_utf8_lossy(&bytes.unwrap().stdout).into_owned();
        assert!(text.contains("bundle/train.py"));
        assert!(!text.contains("._train.py") && !text.contains("com.example.mark"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// The key was cut at its first colon, so no name matched it, and `api` took the first option.
    #[test]
    fn class_weights_name_a_choice_key_with_a_colon() {
        let team = serde_json::json!({"type": "choice", "instructions": "Team",
            "criteria": {"api:billing": "Invoices", "api:limits": "Quotas"}});
        let team: Question = serde_json::from_value(team).unwrap();
        let questions = BTreeMap::from([("team".to_string(), team)]);
        let parse = |weights| parse_class_weights(weights, &questions);
        assert!(parse(r#"{"team": {"API:limits": 2}}"#).is_ok());
        let shared = parse(r#"{"team": {"api": 2}}"#).unwrap_err();
        assert!(shared.to_string().contains("not an option"), "{shared}");
    }

    #[test]
    fn verify_finds_an_hf_base_where_lemmata_download_put_it() {
        assert_eq!(
            downloaded_base_dir("hf:acme/enc-base", "acme/enc-base"),
            Some(crate::model::home::checkpoint_dir("hf/acme--enc-base"))
        );
        assert_eq!(
            downloaded_base_dir("eurobert", "EuroBERT/EuroBERT-210m"),
            Some(Checkpoint::EuroBert.local_dir())
        );
        assert_eq!(downloaded_base_dir("hf:../x", ""), None);
    }

    #[test]
    fn the_summary_names_skipped_verification_layers() {
        let mut rep = ArtifactVerificationReport {
            valid: true,
            run_id: "r".into(),
            artifact_dir: PathBuf::from("a"),
            base_checkpoint: "b".into(),
            method: "lora".into(),
            weights_verified: true,
            base_header_verified: Some(true),
            schema_verified: Some(true),
            split_hashes_verified: Some(true),
            row_leakage_checked: true,
            leaked_item_ids: vec![],
            errors: vec![],
            warnings: vec![],
        };
        assert_eq!(verified_summary(&rep), "Fine-tuned and verified");
        rep.split_hashes_verified = None;
        rep.row_leakage_checked = false;
        assert_eq!(
            verified_summary(&rep),
            "Fine-tuned and verified, except layers 4 and 5 (skipped)"
        );
        rep.base_header_verified = None;
        assert_eq!(
            verified_summary(&rep),
            "Fine-tuned and verified, except layers 2, 4 and 5 (skipped)"
        );
    }

    // render_train_py rewrites the PEP 723 header by exact string match, so a header edit that
    // misses the pattern would silently keep the default CUDA 12.6 wheels.
    #[test]
    fn every_wheel_target_rewrites_the_header() {
        let linux_cuda = r#"{ index = "pytorch-cuda", marker = "sys_platform == 'linux'" }"#;
        let cu126 = render_train_py(CudaBackend::Cu126);
        assert!(cu126.contains(linux_cuda) && cu126.contains("/whl/cu126"));
        let cu129 = render_train_py(CudaBackend::Cu129);
        assert!(cu129.contains("/whl/cu129") && !cu129.contains("/whl/cu126"));
        assert_eq!("cu128".parse::<CudaBackend>().unwrap(), CudaBackend::Cu129);
        let cpu = render_train_py(CudaBackend::Cpu);
        assert!(!cpu.contains(linux_cuda));
        assert!(cpu.contains(r#"{ index = "pytorch-cpu", marker = "sys_platform == 'linux'" }"#));
    }

    // train.py trains a direct classifier with its own LoRA targets when a bundle names none, so
    // the bundle's targets must be the same lists, keyed by the base's config.json model_type.
    #[test]
    fn direct_heads_train_the_encoder_layers_train_py_names() {
        let start = TRAIN_PY_TEMPLATE.find("DIRECT_LORA_TARGETS = {").unwrap();
        let block = &TRAIN_PY_TEMPLATE[start..];
        let block = &block[block.find('{').unwrap()..=block.find("\n}").unwrap() + 1];
        let block: String = block.split_whitespace().collect();
        let py: BTreeMap<String, Vec<String>> =
            serde_json::from_str(&block.replace(",]", "]").replace(",}", "}")).unwrap();
        let direct = [
            Checkpoint::ModernBertZeroShot,
            Checkpoint::ModernBertNli,
            Checkpoint::DebertaV3ZeroShot,
            Checkpoint::EuroBert,
            Checkpoint::NeoBert,
        ];
        for ckpt in direct {
            let d = peft_defaults_for(ckpt, false, true).unwrap();
            assert_eq!(d.paradigm, "direct_classifier");
            assert_eq!(d.target_modules, py[ckpt.model_type()], "{ckpt}");
            assert!(d.modules_to_save.is_empty(), "{ckpt}");
            let native = peft_defaults_for(ckpt, false, false).unwrap();
            assert_eq!(
                (d.default_lr_head, native.default_lr_head),
                (1e-3, 1e-4),
                "{ckpt}"
            );
            assert_eq!(d.default_lr_lora, native.default_lr_lora, "{ckpt}");
        }
        // The BERT family is one checkpoint with the layer names of its five types.
        let types = crate::model::bert::MODEL_TYPES;
        let bert = peft_defaults_for(Checkpoint::MiniLmNli, false, true).unwrap();
        let layers: BTreeSet<_> = types.iter().flat_map(|t| &py[*t]).collect();
        assert_eq!(bert.target_modules.iter().collect::<BTreeSet<_>>(), layers);
        let names = direct.iter().map(Checkpoint::model_type).chain(types);
        assert_eq!(
            names.collect::<BTreeSet<_>>(),
            py.keys().map(String::as_str).collect()
        );
        let laya = peft_defaults_for(Checkpoint::English, false, true).unwrap_err();
        assert!(laya.to_string().contains("Laya"), "{laya}");
        assert_eq!(Checkpoint::Multilingual.model_type(), "laya");
        let laya = peft_defaults_for(Checkpoint::Multilingual, false, false).unwrap();
        assert_eq!((laya.default_lr_lora, laya.default_lr_head), (1.5e-4, 1e-4));
        assert_eq!(
            peft_defaults_for(Checkpoint::EuroBert, false, false)
                .unwrap()
                .paradigm,
            "mlm_cloze"
        );
    }

    // The leakage hashes cover served text, so serving other text than training must be flagged.
    // Unit tests never call `set_item_transform`, so this process serves raw items.
    #[test]
    fn transform_mismatch_flags_artifacts_trained_on_other_text() {
        let dir = std::env::temp_dir().join(format!("lemmata_transform_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let check = |preprocessor: Option<serde_json::Value>| {
            let mut manifest = serde_json::json!({ "run_id": "r" });
            if let Some(p) = preprocessor {
                manifest["preprocessor"] = p;
            }
            std::fs::write(dir.join("training_manifest.json"), manifest.to_string()).unwrap();
            transform_mismatch(&dir)
        };
        assert_eq!(check(None), None);
        assert_eq!(check(Some(serde_json::Value::Null)), None);
        let turns = serde_json::json!({ "trajectory_format": "turns", "max_tool_chars": 2000 });
        assert!(check(Some(turns)).unwrap().contains("--trajectory-format"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
