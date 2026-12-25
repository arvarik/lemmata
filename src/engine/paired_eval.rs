//! Statistically rigorous paired model experimentation (`base` vs `candidate` / fine-tuned):
//! 5-layer zero-leakage provenance guard, fair post-hoc `cal`-split calibration, Lancaster
//! McNemar mid-p & exact binomial tests, group-aware paired BCa/percentile bootstrap CIs,
//! Phipson-Smyth sign-flip permutation tests, Holm-Bonferroni multiplicity correction,
//! conformal & deferral efficiency deltas, per-label F1 deltas, and 2x2 prediction flip matrices.
//!
//! The metrics are those of an [`EvalReport`](crate::engine::eval::EvalReport), measured on the
//! same [`Predictions`].

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::File;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::datasource::DataItem;
use crate::engine::ConsensusEngine;
use crate::engine::cache::{compute_schema_hash, write_output};
use crate::engine::calibrate::{
    MAX_TEMPERATURE, MIN_TEMPERATURE, ValidationSample, compute_bucket_metrics,
    golden_section_search, softmax,
};
use crate::engine::cascade::{defer_samples, fit_grouped_samples};
use crate::engine::classifier::{ClassifierConfig, LayaClassifier};
use crate::engine::conformal::{
    conformal_quantile, mass_before, prediction_set, ranked_options, too_few_groups,
};
use crate::engine::dataset::{
    DatasetManifest, SplitMix64, TrainedInputsFilter, compute_item_set_digest,
    compute_state_merkle_sha256, file_sha256_hex, short_digest,
};
use crate::engine::eval::{InvalidLabel, Judged, JudgedAnswer, Predictions, QuestionJudge, number};
use crate::engine::metrics::{SETS_FOR_STOCK, has_label_sets, label_warning};
use crate::engine::probe::probe_labels;
use crate::engine::slicing::SliceBy;
use crate::model::adapter::trained_inputs_filter;
use crate::model::{DecisionAnswer, DecisionResult, ModelSpec, Question, QuestionType};
use crate::ui::clean;

/// Calibration comparison protocol for `PairedExperimentRunner`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CalibrationMode {
    /// Evaluate `base` and `candidate` with their as-configured temperatures only.
    Raw,
    /// Fit fresh post-hoc temperatures, conformal quantiles, and deferral thresholds on `cal_data` for both models.
    Calibrated,
    /// Run both `Raw` and `Calibrated` modes when `cal_data` is supplied (falls back to `Raw` otherwise).
    #[default]
    Both,
}

impl std::str::FromStr for CalibrationMode {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "raw" | "uncalibrated" => Ok(Self::Raw),
            "calibrated" | "fair" | "cal" => Ok(Self::Calibrated),
            "both" | "all" => Ok(Self::Both),
            other => bail!("Unknown calibration mode '{other}'. Options: raw, calibrated, both"),
        }
    }
}

/// Automated promotion gate verdict emitted by `PairedExperimentRunner`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ExperimentVerdict {
    Promote,
    PromoteWithCalibration,
    Inconclusive,
    Regressed,
}

impl ExperimentVerdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Promote => "PROMOTE",
            Self::PromoteWithCalibration => "PROMOTE_WITH_CALIBRATION",
            Self::Inconclusive => "INCONCLUSIVE",
            Self::Regressed => "REGRESSED",
        }
    }
}

/// One model participating in a paired head-to-head experiment.
pub struct ExperimentParticipant {
    pub label: String,
    pub classifier: LayaClassifier,
    /// Optional model/adapter artifact directory containing `training_manifest.json` and `trained_inputs.sha256.bin`.
    pub artifact_dir: Option<PathBuf>,
    /// How this model is asked, when that is not the experiment's wording.
    questions: Option<BTreeMap<String, Question>>,
    /// Whether the caller chose one label or sets for this model.
    as_configured: bool,
}

impl ExperimentParticipant {
    pub fn new(label: impl Into<String>, classifier: LayaClassifier) -> Self {
        Self {
            label: label.into(),
            classifier,
            artifact_dir: None,
            questions: None,
            as_configured: false,
        }
    }

    pub fn with_artifact_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.artifact_dir = Some(dir.into());
        self
    }

    /// Ask this model `questions`: the experiment's decisions in other words.
    pub fn with_questions(mut self, questions: BTreeMap<String, Question>) -> Self {
        self.questions = Some(questions);
        self
    }

    /// Ask this model for one label or for sets as its classifier says. Without this, a stock model
    /// can be asked for sets against a model that serves them (see [`has_label_sets`]).
    pub fn as_configured(mut self) -> Self {
        self.as_configured = true;
        self
    }

    /// What this model is asked. Its logits are read by position, so its options must be those of
    /// `shared`, in the same order.
    fn asked<'a>(
        &'a self,
        shared: &'a BTreeMap<String, Question>,
    ) -> Result<&'a BTreeMap<String, Question>> {
        let Some(own) = &self.questions else {
            return Ok(shared);
        };
        for qid in shared.keys().chain(own.keys()) {
            let decision =
                |q: &BTreeMap<String, Question>| q.get(qid).map(|q| (q.qtype, probe_labels(q)));
            if decision(shared) != decision(own) {
                bail!(
                    "{} cannot be compared: its question `{qid}` has another type or other options, or has them in another order",
                    self.label
                );
            }
        }
        Ok(own)
    }

    /// The same model, asked for a set of labels to each choice.
    fn asked_for_sets(&self) -> Self {
        let mut cfg = self.classifier.config().clone();
        cfg.multi_label = true;
        Self {
            label: self.label.clone(),
            classifier: LayaClassifier::new(cfg),
            artifact_dir: self.artifact_dir.clone(),
            questions: self.questions.clone(),
            as_configured: true,
        }
    }
}

/// Default of `PairedExperimentConfig::min_promote_units`.
pub const MIN_PROMOTE_UNITS: usize = 20;

/// Maximum number of changed-answer rows retained for standalone HTML reports (`--html-examples`).
pub const MAX_HTML_CHANGED_ANSWERS: usize = 500;

/// Maximum character count retained per changed-answer user text so 500 rows stay well under 2 MB.
const MAX_CHANGED_TEXT_CHARS: usize = 360;

/// Configuration for `PairedExperimentRunner`.
#[derive(Debug, Clone)]
pub struct PairedExperimentConfig {
    pub calibration_mode: CalibrationMode,
    pub bootstrap_samples: usize,
    pub permutations: usize,
    /// Confidence level for bootstrap CIs and deferral certification (default `0.95`).
    pub confidence: f64,
    /// Significance threshold `alpha` for conformal sets and hypothesis tests (default `0.05`).
    pub alpha: f64,
    /// Target accuracy for System 1 / System 2 deferral policy fitting (default `0.95`).
    pub target_accuracy: f64,
    pub system2_cost: f64,
    pub seed: u64,
    pub slice_by: Option<SliceBy>,
    pub warmup_runs: usize,
    pub timing_iterations: usize,
    /// Override hard failure when train/val/cal leakage is detected in `test_items`.
    pub allow_leakage: bool,
    pub top_regressions: usize,
    /// Fewest labelled units a promotion can rest on (default `20`). A unit is a leakage group when
    /// the test split has them, else an item. With fewer, the verdict is `INCONCLUSIVE`, or
    /// `REGRESSED` when an exact test shows a regression.
    pub min_promote_units: usize,
    /// Let a lower NLL promote a candidate whose answers are no better (default `false`).
    pub allow_calibration_only_promote: bool,
}

impl Default for PairedExperimentConfig {
    fn default() -> Self {
        Self {
            calibration_mode: CalibrationMode::Both,
            bootstrap_samples: 2000,
            permutations: 5000,
            confidence: 0.95,
            alpha: 0.05,
            target_accuracy: 0.95,
            system2_cost: 0.005,
            seed: 42,
            slice_by: None,
            warmup_runs: 1,
            timing_iterations: 1,
            allow_leakage: false,
            top_regressions: 5,
            min_promote_units: MIN_PROMOTE_UNITS,
            allow_calibration_only_promote: false,
        }
    }
}

// ============================================================================
// Provenance & Zero-Leakage Guard (`training_manifest.json` + `dataset_manifest.json`)
// ============================================================================

#[derive(Debug, Clone, Default, Deserialize)]
struct TrainingManifestSummary {
    #[serde(default)]
    manifest_version: Option<String>,
    #[serde(default)]
    run_id: Option<String>,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    base_model: Option<TrainingBaseModel>,
    #[serde(default)]
    base_checkpoint: Option<String>,
    #[serde(default)]
    schema: Option<TrainingSchemaSection>,
    #[serde(default)]
    schema_digest: Option<String>,
    #[serde(default)]
    dataset_provenance: Option<TrainingDatasetProvenance>,
    #[serde(default)]
    train_split_sha256: Option<String>,
    #[serde(default)]
    val_split_sha256: Option<String>,
    #[serde(default)]
    cal_split_sha256: Option<String>,
    #[serde(default)]
    artifacts: Option<TrainingArtifactsSection>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct TrainingBaseModel {
    #[serde(default)]
    checkpoint_slug: Option<String>,
    #[serde(default)]
    repo_id: Option<String>,
    #[serde(default)]
    remote_base_header_sha256: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct TrainingSchemaSection {
    #[serde(default)]
    schema_sha256: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct TrainingSplitHashEntry {
    #[serde(default)]
    file_sha256: Option<String>,
    #[serde(default)]
    state_merkle_sha256: Option<String>,
    #[serde(default)]
    item_set_digest: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct LockedTestGuard {
    #[serde(default)]
    expected_test_file_sha256: Option<String>,
    #[serde(default)]
    trained_inputs_filter_file: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct TrainingDatasetProvenance {
    #[serde(default)]
    split_id: Option<String>,
    #[serde(default)]
    train: Option<TrainingSplitHashEntry>,
    #[serde(default)]
    val: Option<TrainingSplitHashEntry>,
    #[serde(default)]
    cal: Option<TrainingSplitHashEntry>,
    #[serde(default)]
    locked_test_guard: Option<LockedTestGuard>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct TrainingArtifactsSection {
    #[serde(default)]
    adapter_safetensors_sha256: Option<String>,
    #[serde(default)]
    merged_safetensors_header_sha256: Option<String>,
    #[serde(default)]
    calibration_sha256: Option<String>,
    #[serde(default)]
    direct_head_sha256: Option<String>,
}

/// Cryptographic provenance and leakage verification report for a paired experiment.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProvenanceAuditReport {
    pub verified: bool,
    pub leakage_detected: bool,
    pub leakage_overridden: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub split_id: Option<String>,
    pub test_item_set_digest: String,
    pub test_state_merkle_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub test_file_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub leaked_item_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

impl ProvenanceAuditReport {
    /// Add what the audit of another model on the same test items found.
    fn absorb(&mut self, other: Self) {
        self.verified &= other.verified;
        self.leakage_detected |= other.leakage_detected;
        self.leakage_overridden |= other.leakage_overridden;
        self.leaked_item_ids.extend(other.leaked_item_ids);
        self.leaked_item_ids.sort();
        self.leaked_item_ids.dedup();
        self.leaked_item_ids.truncate(25);
        self.warnings.extend(other.warnings);
    }
}

/// Auto-infer the base checkpoint slug or repo ID from `<artifact_dir>/training_manifest.json`
/// or `<artifact_dir>/adapter_config.json`.
pub fn infer_base_checkpoint_from_artifact(artifact_dir: &Path) -> Option<String> {
    let tm_path = artifact_dir.join("training_manifest.json");
    if let Ok(text) = std::fs::read_to_string(&tm_path)
        && let Ok(tm) = serde_json::from_str::<TrainingManifestSummary>(&text)
    {
        if let Some(bm) = tm.base_model {
            if let Some(slug) = bm.checkpoint_slug.filter(|s| !s.is_empty()) {
                return Some(slug);
            }
            if let Some(repo) = bm.repo_id.filter(|s| !s.is_empty()) {
                return Some(repo);
            }
        }
        if let Some(bc) = tm.base_checkpoint.filter(|s| !s.is_empty()) {
            return Some(bc);
        }
    }
    let peft_path = artifact_dir.join("adapter_config.json");
    if let Ok(text) = std::fs::read_to_string(&peft_path)
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&text)
        && let Some(base) = val
            .get("base_model_name_or_path")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
    {
        return Some(base.to_string());
    }
    None
}

/// Run the 5-layer provenance & zero-leakage verification before paired evaluation.
pub fn verify_experiment_provenance(
    test_items: &[DataItem],
    test_path: Option<&Path>,
    questions: &BTreeMap<String, Question>,
    base_checkpoint_id: Option<&str>,
    dataset_manifest_path: Option<&Path>,
    candidate_artifact_dir: Option<&Path>,
    allow_leakage: bool,
) -> Result<ProvenanceAuditReport> {
    verify_experiment_provenance_with_base_dir(
        test_items,
        test_path,
        questions,
        base_checkpoint_id,
        dataset_manifest_path,
        candidate_artifact_dir,
        None,
        allow_leakage,
    )
}

/// Run the 5-layer provenance & zero-leakage verification before paired evaluation, including
/// Layer 4 base Safetensors header verification against `candidate_base_dir`.
#[allow(clippy::too_many_arguments)]
pub fn verify_experiment_provenance_with_base_dir(
    test_items: &[DataItem],
    test_path: Option<&Path>,
    questions: &BTreeMap<String, Question>,
    base_checkpoint_id: Option<&str>,
    dataset_manifest_path: Option<&Path>,
    candidate_artifact_dir: Option<&Path>,
    candidate_base_dir: Option<&Path>,
    allow_leakage: bool,
) -> Result<ProvenanceAuditReport> {
    let mut report = ProvenanceAuditReport {
        verified: true,
        leakage_detected: false,
        leakage_overridden: false,
        test_item_set_digest: compute_item_set_digest(test_items),
        test_state_merkle_sha256: compute_state_merkle_sha256(test_items),
        test_file_sha256: test_path.and_then(|p| file_sha256_hex(p).ok()),
        ..Default::default()
    };

    let schema_sha = compute_schema_hash(questions);
    let mut hard_errors = Vec::new();
    let mut leaked_ids_set: BTreeSet<String> = BTreeSet::new();

    // Resolve optional `dataset_manifest.json`
    let resolved_dm_path = dataset_manifest_path.map(Path::to_path_buf).or_else(|| {
        test_path
            .and_then(|p| p.parent())
            .map(|dir| dir.join("dataset_manifest.json"))
            .filter(|p| p.exists())
    });

    if let Some(dm_path) = &resolved_dm_path
        && dm_path.exists()
    {
        let dm: DatasetManifest = serde_json::from_reader(
            File::open(dm_path).with_context(|| format!("Failed to open {}", dm_path.display()))?,
        )?;
        report.split_id = Some(dm.split_id.clone());
        if dm.schema_digest != schema_sha {
            report.warnings.push(format!(
                "Question schema digest differs from dataset_manifest.json ({} vs {})",
                short_digest(&schema_sha, 12),
                short_digest(&dm.schema_digest, 12)
            ));
        }
        for forbidden in ["train", "val", "cal"] {
            if let Some(meta) = dm.splits.get(forbidden)
                && (report.test_file_sha256.as_deref() == Some(meta.sha256.as_str())
                    || report.test_item_set_digest == meta.item_set_digest
                    || report.test_state_merkle_sha256 == meta.state_merkle_sha256)
            {
                report.leakage_detected = true;
                hard_errors.push(format!(
                    "Test dataset matches '{forbidden}' split in {} (split_id={})!",
                    dm_path.display(),
                    dm.split_id
                ));
            }
        }
        // Check row-level overlap against sibling train/val/cal files if present in split dir
        if let Some(split_dir) = dm_path.parent() {
            let mut non_test_items = Vec::new();
            for forbidden in ["train", "val", "cal"] {
                let fp = split_dir.join(format!("{forbidden}.jsonl"));
                if fp.exists() && test_path.is_none_or(|tp| tp != fp) {
                    non_test_items
                        .extend(crate::engine::dataset::read_dataset_items(&fp, questions)?);
                }
            }
            if !non_test_items.is_empty() {
                let filter = TrainedInputsFilter::from_items(&non_test_items);
                let ov = filter.check_overlap(test_items);
                if ov.has_overlap() {
                    report.leakage_detected = true;
                    for id in ov
                        .exact_overlap_ids
                        .into_iter()
                        .chain(ov.normalized_overlap_ids)
                    {
                        leaked_ids_set.insert(id);
                    }
                    hard_errors.push(format!(
                        "Test items overlap with sibling train/val/cal splits in {}",
                        split_dir.display()
                    ));
                }
            }
        }
    }

    // Check candidate `training_manifest.json` + `trained_inputs.sha256.bin`
    if let Some(art_dir) = candidate_artifact_dir {
        if let Some(e) = crate::finetune::transform_mismatch(art_dir) {
            bail!("{e}");
        }
        let tm_path = art_dir.join("training_manifest.json");
        if tm_path.exists() {
            let tm: TrainingManifestSummary = serde_json::from_reader(
                File::open(&tm_path)
                    .with_context(|| format!("Failed to open {}", tm_path.display()))?,
            )?;
            let _ = &tm.manifest_version;
            report.run_id = tm.run_id.clone();

            if let Some(status) = tm.status.as_deref().filter(|s| !s.is_empty())
                && status != "completed"
            {
                bail!(
                    "Artifact integrity check failed: training run status is '{}' (expected 'completed') in {}",
                    status,
                    tm_path.display()
                );
            }

            // Layer 1: Adapter / merged weights & calibration SHA-256 tamper checks
            if let Some(expected_sha) = tm
                .artifacts
                .as_ref()
                .and_then(|a| a.adapter_safetensors_sha256.as_deref())
                .filter(|s| !s.is_empty())
            {
                let adapter_st = art_dir.join("adapter_model.safetensors");
                if !adapter_st.exists() {
                    bail!(
                        "Artifact integrity check failed: missing {} required by training_manifest.json",
                        adapter_st.display()
                    );
                }
                let actual_sha = file_sha256_hex(&adapter_st)?;
                if !actual_sha.eq_ignore_ascii_case(expected_sha) {
                    bail!(
                        "Artifact integrity check failed: adapter_model.safetensors SHA-256 ({}) != training_manifest.json ({})",
                        short_digest(&actual_sha, 16),
                        short_digest(expected_sha, 16)
                    );
                }
            }
            if let Some(expected_hdr) = tm
                .artifacts
                .as_ref()
                .and_then(|a| a.merged_safetensors_header_sha256.as_deref())
                .filter(|s| !s.is_empty())
            {
                let merged_st = art_dir.join("model.safetensors");
                if !merged_st.exists() {
                    bail!(
                        "Artifact integrity check failed: missing merged weights {} required by training_manifest.json",
                        merged_st.display()
                    );
                }
                let actual_hdr = crate::model::safetensors_header_sha256(&merged_st)?;
                if !actual_hdr.eq_ignore_ascii_case(expected_hdr) {
                    bail!(
                        "Artifact integrity check failed: merged model.safetensors header SHA-256 ({}) != training_manifest.json ({})",
                        short_digest(&actual_hdr, 16),
                        short_digest(expected_hdr, 16)
                    );
                }
            }
            let digests = tm.artifacts.clone().unwrap_or_default();
            for (file, expected) in [
                ("lemmata_calibration.json", digests.calibration_sha256),
                ("direct_head.safetensors", digests.direct_head_sha256),
            ] {
                let Some(expected) = expected.filter(|s| !s.is_empty()) else {
                    continue;
                };
                let path = art_dir.join(file);
                if !path.exists() {
                    bail!(
                        "Artifact integrity check failed: missing {} required by training_manifest.json",
                        path.display()
                    );
                }
                let actual = file_sha256_hex(&path)?;
                if !actual.eq_ignore_ascii_case(&expected) {
                    bail!(
                        "Artifact integrity check failed: {file} SHA-256 ({}) != training_manifest.json ({})",
                        short_digest(&actual, 16),
                        short_digest(&expected, 16)
                    );
                }
            }

            // Layer 4: Base Safetensors header SHA-256 compatibility check + schema/checkpoint warnings
            if let Some(remote_hdr) = tm
                .base_model
                .as_ref()
                .and_then(|b| b.remote_base_header_sha256.as_deref())
                .filter(|s| !s.is_empty())
            {
                let fallback_base = tm.base_model.as_ref().and_then(|bm| {
                    bm.checkpoint_slug
                        .as_deref()
                        .and_then(|s| s.parse::<crate::model::Checkpoint>().ok())
                        .or_else(|| {
                            bm.repo_id
                                .as_deref()
                                .and_then(|r| r.parse::<crate::model::Checkpoint>().ok())
                        })
                        .map(|c| c.local_dir())
                });
                let resolved_base_dir = candidate_base_dir.map(Path::to_path_buf).or(fallback_base);
                if let Some(bdir) = resolved_base_dir
                    && (art_dir.join("adapter_model.safetensors").exists() || bdir != art_dir)
                {
                    let base_st = bdir.join("model.safetensors");
                    if base_st.exists() {
                        let local_hdr = crate::model::safetensors_header_sha256(&base_st)?;
                        if !local_hdr.eq_ignore_ascii_case(remote_hdr) {
                            let what = format!(
                                "Base checkpoint header mismatch: candidate adapter was trained against safetensors header {}, but local base {} has header {}",
                                short_digest(remote_hdr, 16),
                                base_st.display(),
                                short_digest(&local_hdr, 16)
                            );
                            if !crate::model::adapter::allow_base_mismatch() {
                                bail!("{what}");
                            }
                            report.warnings.push(what);
                        }
                    }
                }
            }
            if let Some(tm_schema_sha) = tm
                .schema
                .as_ref()
                .and_then(|s| s.schema_sha256.as_deref())
                .or(tm.schema_digest.as_deref())
                .filter(|s| !s.is_empty())
                && !tm_schema_sha.eq_ignore_ascii_case(&schema_sha)
            {
                report.warnings.push(format!(
                    "Evaluation schema SHA-256 ({}) differs from training_manifest.json ({})",
                    short_digest(&schema_sha, 12),
                    short_digest(tm_schema_sha, 12)
                ));
            }
            if let Some(base_id) = base_checkpoint_id
                && let Some(bm) = &tm.base_model
            {
                let matches_slug = bm
                    .checkpoint_slug
                    .as_deref()
                    .is_some_and(|s| s.eq_ignore_ascii_case(base_id));
                let matches_repo = bm
                    .repo_id
                    .as_deref()
                    .is_some_and(|r| r.eq_ignore_ascii_case(base_id));
                if (bm.checkpoint_slug.is_some() || bm.repo_id.is_some())
                    && !matches_slug
                    && !matches_repo
                {
                    report.warnings.push(format!(
                        "Base model '{base_id}' differs from candidate's training base ({:?} / {:?})",
                        bm.checkpoint_slug, bm.repo_id
                    ));
                }
            }

            // Layer 2: Split file & state merkle guards against `dataset_provenance`
            if let Some(dp) = &tm.dataset_provenance {
                if report.split_id.is_none() {
                    report.split_id = dp.split_id.clone();
                }
                for (name, entry_opt) in [("train", &dp.train), ("val", &dp.val), ("cal", &dp.cal)]
                {
                    if let Some(entry) = entry_opt {
                        if let (Some(tf), Some(ef)) = (&report.test_file_sha256, &entry.file_sha256)
                            && tf.eq_ignore_ascii_case(ef)
                        {
                            report.leakage_detected = true;
                            hard_errors.push(format!(
                                "Test file SHA-256 matches fine-tuning '{name}' split in training_manifest.json!"
                            ));
                        }
                        if let Some(em) = &entry.state_merkle_sha256
                            && em.eq_ignore_ascii_case(&report.test_state_merkle_sha256)
                        {
                            report.leakage_detected = true;
                            hard_errors.push(format!(
                                "Test state Merkle digest matches fine-tuning '{name}' split!"
                            ));
                        }
                        if let Some(eid) = &entry.item_set_digest
                            && eid.eq_ignore_ascii_case(&report.test_item_set_digest)
                        {
                            report.leakage_detected = true;
                            hard_errors.push(format!(
                                "Test item-set digest matches fine-tuning '{name}' split!"
                            ));
                        }
                    }
                }
                if let Some(ltg) = &dp.locked_test_guard
                    && let (Some(expected_test), Some(actual_test)) = (
                        ltg.expected_test_file_sha256
                            .as_deref()
                            .filter(|s| !s.is_empty()),
                        report.test_file_sha256.as_deref(),
                    )
                    && !expected_test.eq_ignore_ascii_case(actual_test)
                {
                    report.warnings.push(format!(
                        "Test file SHA-256 ({}) differs from locked_test_guard ({})",
                        short_digest(actual_test, 12),
                        short_digest(expected_test, 12)
                    ));
                }
            }

            for (name, flat_sha) in [
                ("train", &tm.train_split_sha256),
                ("val", &tm.val_split_sha256),
                ("cal", &tm.cal_split_sha256),
            ] {
                if let (Some(tf), Some(fs)) = (&report.test_file_sha256, flat_sha)
                    && tf.eq_ignore_ascii_case(fs)
                {
                    report.leakage_detected = true;
                    hard_errors.push(format!(
                        "Test file SHA-256 matches `{name}_split_sha256` in training_manifest.json!"
                    ));
                }
            }

            // Layer 3: Binary prefix filter (`trained_inputs.sha256.bin`)
            let filter_name = tm
                .dataset_provenance
                .as_ref()
                .and_then(|d| d.locked_test_guard.as_ref())
                .and_then(|g| g.trained_inputs_filter_file.as_deref());
            let filter_path = trained_inputs_filter(art_dir, filter_name)?;
            if filter_path.exists() {
                let filter = TrainedInputsFilter::load_from_file(&filter_path)?;
                let ov = filter.check_overlap(test_items);
                if ov.has_overlap() {
                    report.leakage_detected = true;
                    let cnt = ov.total_overlapping_items();
                    for id in ov
                        .exact_overlap_ids
                        .into_iter()
                        .chain(ov.normalized_overlap_ids)
                    {
                        leaked_ids_set.insert(id);
                    }
                    hard_errors.push(format!(
                        "{cnt} test item(s) matched trained_inputs.sha256.bin (train/val/cal contamination)!"
                    ));
                }
            }
        } else {
            // Even without training_manifest.json, check trained_inputs.sha256.bin if present
            let filter_path = art_dir.join("trained_inputs.sha256.bin");
            if filter_path.exists() {
                let filter = TrainedInputsFilter::load_from_file(&filter_path)?;
                let ov = filter.check_overlap(test_items);
                if ov.has_overlap() {
                    report.leakage_detected = true;
                    let cnt = ov.total_overlapping_items();
                    for id in ov
                        .exact_overlap_ids
                        .into_iter()
                        .chain(ov.normalized_overlap_ids)
                    {
                        leaked_ids_set.insert(id);
                    }
                    hard_errors.push(format!(
                        "{cnt} test item(s) matched {}!",
                        filter_path.display()
                    ));
                }
            }
        }
    }

    report.leaked_item_ids = leaked_ids_set.into_iter().take(25).collect();

    if report.leakage_detected {
        if allow_leakage {
            report.verified = false;
            report.leakage_overridden = true;
            for err in hard_errors {
                report.warnings.push(format!("LEAKAGE OVERRIDDEN: {err}"));
            }
        } else {
            let sample_str = if report.leaked_item_ids.is_empty() {
                String::new()
            } else {
                format!(" Offending item IDs: {:?}", report.leaked_item_ids)
            };
            bail!(
                "Refusing to run paired experiment due to train/test data leakage: {}{sample_str} (pass `--allow-leakage` only for debugging)",
                hard_errors.join("; ")
            );
        }
    }

    Ok(report)
}

// ============================================================================
// Core Statistical Primitives (McNemar Mid-p, BCa Bootstrap, Permutation, Holm)
// ============================================================================

/// Contingency counts and exact / Lancaster mid-p statistics for paired binary correctness.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McNemarStats {
    pub n11_both_correct: usize,
    pub n10_broken: usize,
    pub n01_fixed: usize,
    pub n00_both_wrong: usize,
    pub discordant_pairs: usize,
    pub p_exact: f64,
    pub p_mid: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p_mid_holm: Option<f64>,
    pub haldane_anscombe_or: f64,
}

fn ln_factorials(n: usize) -> Vec<f64> {
    let mut table = vec![0.0; n + 1];
    for i in 1..=n {
        table[i] = table[i - 1] + (i as f64).ln();
    }
    table
}

/// Exact two-sided binomial McNemar test and Lancaster's McNemar mid-p adjustment.
///
/// `b_broken` (`n10`): Base correct, Candidate wrong.
/// `c_fixed` (`n01`): Base wrong, Candidate correct.
pub fn mcnemar_test(
    n11_both_correct: usize,
    b_broken: usize,
    c_fixed: usize,
    n00_both_wrong: usize,
) -> McNemarStats {
    let nd = b_broken + c_fixed;
    let or = (c_fixed as f64 + 0.5) / (b_broken as f64 + 0.5);
    if nd == 0 {
        return McNemarStats {
            n11_both_correct,
            n10_broken: b_broken,
            n01_fixed: c_fixed,
            n00_both_wrong,
            discordant_pairs: 0,
            p_exact: 1.0,
            p_mid: 1.0,
            p_mid_holm: None,
            haldane_anscombe_or: round6(or),
        };
    }

    let k = b_broken.min(c_fixed);
    let lnf = ln_factorials(nd);
    let ln2 = std::f64::consts::LN_2;
    let prob_at = |j: usize| -> f64 { (lnf[nd] - lnf[j] - lnf[nd - j] - (nd as f64) * ln2).exp() };

    let mut lower_strict_sum = 0.0;
    for j in 0..k {
        lower_strict_sum += prob_at(j);
    }
    let pk = prob_at(k);
    let p_exact = (2.0 * (lower_strict_sum + pk)).clamp(0.0, 1.0);
    let p_mid = if b_broken == c_fixed {
        1.0
    } else {
        (2.0 * lower_strict_sum + pk).clamp(0.0, 1.0)
    };

    McNemarStats {
        n11_both_correct,
        n10_broken: b_broken,
        n01_fixed: c_fixed,
        n00_both_wrong,
        discordant_pairs: nd,
        p_exact: round6(p_exact),
        p_mid: round6(p_mid),
        p_mid_holm: None,
        haldane_anscombe_or: round6(or),
    }
}

/// Holm-Bonferroni step-down multiplicity correction across a family of `p_values`.
pub fn holm_bonferroni(p_values: &[f64]) -> Vec<f64> {
    let m = p_values.len();
    if m == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| p_values[a].total_cmp(&p_values[b]));

    let mut adjusted = vec![1.0; m];
    let mut running_max: f64 = 0.0;
    for (rank, &orig_idx) in order.iter().enumerate() {
        let mult = (m - rank) as f64;
        let scaled = (p_values[orig_idx].clamp(0.0, 1.0) * mult).min(1.0);
        running_max = running_max.max(scaled);
        adjusted[orig_idx] = round6(running_max);
    }
    adjusted
}

/// Standard normal CDF `\Phi(z)` (Abramowitz & Stegun 7.1.26, error `< 1.5e-7`).
pub fn normal_cdf(z: f64) -> f64 {
    if !z.is_finite() {
        return if z.is_sign_positive() { 1.0 } else { 0.0 };
    }
    let x = z.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = (((((1.061_405_429 * t - 1.453_152_027) * t + 1.421_413_741) * t - 0.284_496_736)
        * t
        + 0.254_829_592)
        * t)
        * (-x * x).exp();
    let erf = 1.0 - poly;
    if z >= 0.0 {
        0.5 * (1.0 + erf)
    } else {
        0.5 * (1.0 - erf)
    }
}

/// Inverse standard normal CDF `\Phi^{-1}(p)` (Peter Acklam rational approximation, error `< 1.15e-9`).
pub fn inv_normal_cdf(p: f64) -> f64 {
    let p = p.clamp(1e-12, 1.0 - 1e-12);
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];

    let p_low = 0.02425;
    let p_high = 1.0 - p_low;

    if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

fn sorted_quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let p = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = p.floor() as usize;
    let hi = p.ceil() as usize;
    let w = p - lo as f64;
    sorted[lo] * (1.0 - w) + sorted[hi] * w
}

/// Compute BCa (Bias-Corrected and Accelerated) or Percentile CI from sorted bootstrap replicates.
fn compute_bootstrap_ci(
    observed: f64,
    sorted_replicates: &[f64],
    jackknife_loo: Option<&[f64]>,
    confidence: f64,
) -> (f64, f64, &'static str) {
    if sorted_replicates.is_empty() {
        return (observed, observed, "point");
    }
    let alpha = (1.0 - confidence).clamp(1e-4, 0.5);
    let first = sorted_replicates[0];
    let last = sorted_replicates[sorted_replicates.len() - 1];
    if (last - first).abs() < 1e-12 {
        return (observed, observed, "constant");
    }

    if let Some(jack) = jackknife_loo
        && jack.len() >= 4
    {
        let b = sorted_replicates.len() as f64;
        let less = sorted_replicates
            .iter()
            .filter(|&&v| v < observed - 1e-12)
            .count() as f64;
        let eq = sorted_replicates
            .iter()
            .filter(|&&v| (v - observed).abs() <= 1e-12)
            .count() as f64;
        let prop = (less + 0.5 * eq) / b;
        if prop > 1e-4 && prop < 1.0 - 1e-4 {
            let z0 = inv_normal_cdf(prop);
            let u_len = jack.len() as f64;
            let mean_j = jack.iter().sum::<f64>() / u_len;
            let mut num = 0.0;
            let mut den_sq = 0.0;
            for &jv in jack {
                let d = mean_j - jv;
                num += d.powi(3);
                den_sq += d.powi(2);
            }
            let accel = if den_sq > 1e-18 {
                (num / (6.0 * den_sq.powf(1.5))).clamp(-0.5, 0.5)
            } else {
                0.0
            };
            let adj_q = |p: f64| -> Option<f64> {
                let z_alpha = inv_normal_cdf(p);
                let denom = 1.0 - accel * (z0 + z_alpha);
                if denom.abs() < 1e-6 {
                    return None;
                }
                Some(normal_cdf(z0 + (z0 + z_alpha) / denom))
            };
            if let (Some(q_lo), Some(q_hi)) = (adj_q(alpha / 2.0), adj_q(1.0 - alpha / 2.0)) {
                return (
                    sorted_quantile(sorted_replicates, q_lo),
                    sorted_quantile(sorted_replicates, q_hi),
                    "bca",
                );
            }
        }
    }

    (
        sorted_quantile(sorted_replicates, alpha / 2.0),
        sorted_quantile(sorted_replicates, 1.0 - alpha / 2.0),
        "percentile",
    )
}

#[inline]
fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

#[inline]
fn round6(v: f64) -> f64 {
    (v * 1_000_000.0).round() / 1_000_000.0
}

/// A difference with its sign and 4 decimals, or `N/A`.
fn signed(delta: Option<f64>) -> String {
    delta.map_or("N/A".to_string(), |d| format!("{d:+.4}"))
}

// ============================================================================
// Report Data Structures
// ============================================================================

/// Paired metric comparison with bootstrap CI and paired sign-flip permutation p-value.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricDeltaCi {
    pub base: f64,
    pub candidate: f64,
    /// `candidate - base`
    pub delta: f64,
    pub ci_low: f64,
    pub ci_high: f64,
    pub ci_method: String,
    pub p_perm: f64,
    /// `true` when `higher_is_better` (`accuracy`, `f1`, `coverage`), `false` when `lower_is_better` (`nll`, `ece`, `brier`, `aurc`, `mae`).
    pub higher_is_better: bool,
    /// Units with an answer that this metric covers: a Score MAE counts only those with a score.
    /// An F1 that is a mean over questions counts those of the question with the fewest.
    #[serde(default)]
    pub units: usize,
}

/// Per-label F1 delta and win/regression breakdown on a `Choice` question.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LabelDeltaRow {
    pub label: String,
    pub support: usize,
    pub base_f1: f64,
    pub candidate_f1: f64,
    pub delta_f1: f64,
    pub ci_low: f64,
    pub ci_high: f64,
    pub fixed_count: usize,
    pub broken_count: usize,
}

/// Kind of prediction flip between `base` and `candidate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlipKind {
    Fixed,
    Broken,
    ShiftedError,
}

/// Aggregated transition `(truth: base_pred -> candidate_pred)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlipTransition {
    pub truth: String,
    pub base_pred: String,
    pub candidate_pred: String,
    pub count: usize,
    pub kind: FlipKind,
}

/// One concrete regression (`base` right, `candidate` wrong) ranked by candidate confidence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegressionCase {
    pub item_id: String,
    pub question_id: String,
    pub snippet: String,
    pub truth: String,
    pub base_pred: String,
    pub base_prob: f64,
    pub candidate_pred: String,
    pub candidate_prob: f64,
}

/// One answer whose correctness changed between `base` and `candidate`, retained for HTML reports.
#[derive(Debug, Clone)]
pub struct ChangedAnswer {
    pub item_id: String,
    pub question_id: String,
    pub text: String,
    pub truth: String,
    pub base_pred: String,
    pub base_prob: f64,
    pub candidate_pred: String,
    pub candidate_prob: f64,
    /// `true` when `base` was right and `candidate` was wrong (`broken`); `false` when `fixed`.
    pub broken: bool,
}

/// Paired reliability and selective-accuracy curve points used for HTML calibration charts.
#[derive(Debug, Clone, Default)]
pub struct PairedCurves {
    /// `(mean_confidence, accuracy, count)` for non-empty equal-width bins (`base`).
    pub base_reliability: Vec<(f64, f64, usize)>,
    /// `(mean_confidence, accuracy, count)` for non-empty equal-width bins (`candidate`).
    pub candidate_reliability: Vec<(f64, f64, usize)>,
    /// `(coverage, accuracy, count)` across deciles (`base`).
    pub base_risk_coverage: Vec<(f64, f64, usize)>,
    /// `(coverage, accuracy, count)` across deciles (`candidate`).
    pub candidate_risk_coverage: Vec<(f64, f64, usize)>,
}

/// Per-question paired evaluation breakdown.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuestionPairedReport {
    pub question_id: String,
    pub question_type: String,
    pub evaluated_samples: usize,
    pub accuracy: MetricDeltaCi,
    /// `None` when no pair of answers has it: the gold label is a set, and an answer is not.
    #[serde(default)]
    pub nll: Option<MetricDeltaCi>,
    /// On the scale of [`Judged::brier`], and `None` as in `nll`.
    #[serde(default)]
    pub brier: Option<MetricDeltaCi>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ece: Option<MetricDeltaCi>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub macro_f1: Option<MetricDeltaCi>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weighted_f1: Option<MetricDeltaCi>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub multi_label_f1: Option<MetricDeltaCi>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score_mae: Option<MetricDeltaCi>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score_rps: Option<MetricDeltaCi>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p_perm_nll_holm: Option<f64>,
    pub mcnemar: McNemarStats,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub labels: Vec<LabelDeltaRow>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_transitions: Vec<FlipTransition>,
}

/// Per-slice paired accuracy and NLL breakdown (`--slice-by`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedSliceRow {
    pub slice: String,
    pub samples: usize,
    pub base_accuracy: f64,
    pub candidate_accuracy: f64,
    pub delta_accuracy: f64,
    /// `None` when no pair of answers in the slice has an NLL.
    #[serde(default)]
    pub base_nll: Option<f64>,
    #[serde(default)]
    pub candidate_nll: Option<f64>,
    #[serde(default)]
    pub delta_nll: Option<f64>,
    pub fixed: usize,
    pub broken: usize,
}

/// Conformal and System 1/2 deferral comparison fitted on `cal_data` and evaluated on `test_data`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelectiveRiskSummary {
    pub alpha: f64,
    /// Mean quantile over the questions. The six conformal fields are `None` when no question has
    /// one true label in both the calibration and the test data.
    pub base_conformal_q_hat: Option<f64>,
    pub candidate_conformal_q_hat: Option<f64>,
    pub base_conformal_coverage: Option<f64>,
    pub candidate_conformal_coverage: Option<f64>,
    pub conformal_set_size: Option<MetricDeltaCi>,
    pub conformal_singleton_rate: Option<MetricDeltaCi>,
    pub target_accuracy: f64,
    pub base_defer_threshold: Option<f64>,
    pub candidate_defer_threshold: Option<f64>,
    /// `None` when the model defers every item.
    pub base_defer_kept_accuracy: Option<f64>,
    pub candidate_defer_kept_accuracy: Option<f64>,
    pub defer_coverage: MetricDeltaCi,
    pub base_defer_cost_per_1000: f64,
    pub candidate_defer_cost_per_1000: f64,
}

/// Complete paired evaluation summary under one calibration regime (`raw` or `calibrated`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedComparisonSummary {
    pub regime: String,
    pub total_items: usize,
    pub total_groups: usize,
    /// Units (leakage groups, else items) with a labelled decision: the sample size of the verdict.
    #[serde(default)]
    pub evaluated_units: usize,
    pub total_decisions: usize,
    pub accuracy: MetricDeltaCi,
    /// `None` when no pair of answers has it: the gold label is a set, and an answer is not.
    #[serde(default)]
    pub nll: Option<MetricDeltaCi>,
    /// Mean of [`Judged::brier`], whose scale is 0 to 2 for a choice of one label and a score, and
    /// 0 to 1 for a yes/no answer and a set. `None` as in `nll`.
    #[serde(default)]
    pub brier: Option<MetricDeltaCi>,
    /// Over the choices of one label and the yes/no answers. `None` without any, and so is `ace`.
    #[serde(default)]
    pub ece: Option<MetricDeltaCi>,
    #[serde(default)]
    pub ace: Option<MetricDeltaCi>,
    pub aurc: MetricDeltaCi,
    pub e_aurc: MetricDeltaCi,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub macro_f1: Option<MetricDeltaCi>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weighted_f1: Option<MetricDeltaCi>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub multi_label_f1: Option<MetricDeltaCi>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score_mae: Option<MetricDeltaCi>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score_rps: Option<MetricDeltaCi>,
    pub overall_mcnemar: McNemarStats,
    pub item_exact_match_mcnemar: McNemarStats,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selective_risk: Option<SelectiveRiskSummary>,
    pub questions: BTreeMap<String, QuestionPairedReport>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slices: Vec<PairedSliceRow>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_regressions: Vec<RegressionCase>,
    /// The gold labels that the schema does not have. No metric counts their answers.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub invalid_labels: Vec<InvalidLabel>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub base_fitted_temperatures: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub candidate_fitted_temperatures: BTreeMap<String, f64>,
    /// Changed answers (`broken` first, then `fixed`), capped at [`MAX_HTML_CHANGED_ANSWERS`].
    /// Skipped in JSON to keep `--json` backward-compatible and free of bulk user row text.
    #[serde(skip)]
    pub changed_answers: Vec<ChangedAnswer>,
    /// Total changed answers before capping (`overall_mcnemar.n10_broken + n01_fixed`).
    #[serde(skip)]
    pub changed_answers_total: usize,
    /// Paired reliability and selective-accuracy curves for HTML charts.
    #[serde(skip)]
    pub curves: PairedCurves,
}

impl PairedComparisonSummary {
    fn unit_name(&self) -> &'static str {
        if self.total_groups < self.total_items {
            "leakage groups"
        } else {
            "items"
        }
    }

    /// The p-value of the accuracy, from a test over whole units: McNemar's mid-p when each unit has
    /// one decision, else a permutation test. To choose among several candidates on the same items,
    /// pass this of every candidate to [`holm_bonferroni`].
    pub fn accuracy_p(&self) -> f64 {
        match self.total_decisions == self.evaluated_units {
            true => self.overall_mcnemar.p_mid,
            false => self.accuracy.p_perm,
        }
    }

    /// Why the flip matrix's p-values are not the verdict's, when units hold several decisions.
    fn flip_matrix_note(&self) -> Option<String> {
        (1..self.total_decisions)
            .contains(&self.evaluated_units)
            .then(|| {
                format!(
                    "These p-values count all {} decisions as independent. The verdict tests the {} {} they come from.",
                    self.total_decisions,
                    self.evaluated_units,
                    self.unit_name()
                )
            })
    }
}

/// Paired ABBA timing and throughput summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedLatencyStats {
    pub warmup_runs: usize,
    pub timing_iterations: usize,
    pub base_p50_ms: f64,
    pub base_p95_ms: f64,
    pub base_p99_ms: f64,
    pub base_items_per_sec: f64,
    pub candidate_p50_ms: f64,
    pub candidate_p95_ms: f64,
    pub candidate_p99_ms: f64,
    pub candidate_items_per_sec: f64,
    /// `base_p50_ms / candidate_p50_ms` (`> 1.0` means candidate is faster).
    pub speedup_ratio: f64,
}

/// Top-level report returned by `PairedExperimentRunner`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedExperimentReport {
    pub created_at: String,
    pub base_label: String,
    pub candidate_label: String,
    pub active_regime: String,
    pub verdict: ExperimentVerdict,
    pub verdict_reasons: Vec<String>,
    /// How many candidates the run compared with the base. A promotion is corrected for all of
    /// them. 0 in a report from before 0.2, which corrected for none.
    #[serde(default)]
    pub candidates_compared: usize,
    /// Confidence level of the intervals. 0 in a report from before 0.2, which did not save it.
    #[serde(default)]
    pub confidence: f64,
    pub provenance: ProvenanceAuditReport,
    pub primary: PairedComparisonSummary,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw_comparison: Option<PairedComparisonSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibrated_comparison: Option<PairedComparisonSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latency: Option<PairedLatencyStats>,
}

impl PairedExperimentReport {
    /// What the intervals are, as in `95% CI`.
    fn interval(&self) -> String {
        match (self.confidence * 1e4).round() / 1e2 {
            0.0 => "CI".into(),
            level => format!("{level}% CI"),
        }
    }

    /// `, one of 5 candidates (…)`, or nothing for one alone.
    fn among(&self) -> String {
        match self.candidates_compared {
            0 | 1 => String::new(),
            k => format!(", one of {k} candidates (a promotion is Holm-adjusted for all of them)"),
        }
    }
}

/// Pre-computed calibration split bundle: `(cal_items, base_cal_results, candidate_cal_results)`.
pub type PrecomputedCalBundle<'a> = (
    &'a [DataItem],
    &'a [(String, DecisionResult)],
    &'a [(String, DecisionResult)],
);

pub struct PairedExperimentRunner;

impl PairedExperimentRunner {
    /// Run a complete end-to-end paired experiment comparing `base` vs `candidate` on `test_items`,
    /// optionally fitting fair post-hoc calibration on `cal_items` for both models.
    #[allow(clippy::too_many_arguments)]
    pub fn run_paired(
        config: &PairedExperimentConfig,
        base: &ExperimentParticipant,
        candidate: &ExperimentParticipant,
        test_items: &[DataItem],
        cal_items: Option<&[DataItem]>,
        questions: &BTreeMap<String, Question>,
        test_path: Option<&Path>,
        dataset_manifest_path: Option<&Path>,
    ) -> Result<PairedExperimentReport> {
        if test_items.is_empty() {
            bail!("Test dataset cannot be empty for paired experimentation");
        }
        if questions.is_empty() {
            bail!("Question schema cannot be empty for paired experimentation");
        }
        // At `--alpha 5`, every difference is significant.
        let levels = [config.alpha, config.confidence, config.target_accuracy];
        if !levels.iter().all(|level| *level > 0.0 && *level < 1.0) {
            bail!("--alpha, --confidence, and --target-accuracy must be strictly between 0 and 1");
        }

        // A stock model gives one label or a set, as it is asked. Asked for one label where the gold
        // labels are sets, it would lose to a model that serves sets by the form of its answers. A
        // trained model and an ensemble keep the form that they are served in.
        let sets = has_label_sets(test_items, questions, SETS_FOR_STOCK);
        let with_sets = [(base, candidate), (candidate, base)].map(|(p, other)| {
            let cfg = p.classifier.config();
            let is_stock = cfg.ensemble.is_none() && cfg.model_spec().is_zero_shot();
            let ask = sets && other.classifier.config().multi_label && !cfg.multi_label;
            (ask && is_stock && !p.as_configured).then(|| p.asked_for_sets())
        });
        let base = with_sets[0].as_ref().unwrap_or(base);
        let candidate = with_sets[1].as_ref().unwrap_or(candidate);

        // 1. 5-layer provenance & train/test leakage guard, on every member of an ensemble
        let asked = [base.asked(questions)?, candidate.asked(questions)?];
        let artifacts = |p: &ExperimentParticipant| {
            let spec = p.classifier.config().model_spec();
            let own = p.artifact_dir.clone();
            own.or(spec.adapter_dir).or(spec.model_dir)
        };
        let audit = |p: &ExperimentParticipant, asked, trained_from| {
            let check = |spec: &ModelSpec, art_dir: Option<&Path>| {
                let mut report = verify_experiment_provenance_with_base_dir(
                    test_items,
                    test_path,
                    asked,
                    trained_from,
                    dataset_manifest_path,
                    art_dir,
                    Some(&spec.base_weights_dir()),
                    config.allow_leakage,
                )?;
                if spec.remote.is_some() {
                    report.verified = false;
                    report.warnings.push(format!(
                        "{} is on a server, so nobody can check that it was not trained on these test items",
                        spec.display_model_id()
                    ));
                }
                Ok(report)
            };
            let model = p.classifier.config();
            match model.ensemble.as_deref() {
                Some(ensemble) => {
                    ensemble_provenance(ensemble, check, test_path, config.allow_leakage)
                }
                None => check(&model.model_spec(), artifacts(p).as_deref()),
            }
        };
        let base_id = base.classifier.config().checkpoint.repo_id();
        let mut provenance = audit(candidate, asked[1], Some(base_id))?;
        // A baseline that trained on the test rows looks better than it is.
        let model = base.classifier.config();
        if model.ensemble.is_some() || model.remote.is_some() || artifacts(base).is_some() {
            let mut own = audit(base, asked[0], None)
                .with_context(|| format!("The baseline {}", base.label))?;
            // Those about the data came with the candidate.
            own.warnings.retain(|w| !provenance.warnings.contains(w));
            for w in &mut own.warnings {
                *w = format!("{}: {w}", base.label);
            }
            provenance.absorb(own);
        }

        for p in with_sets.iter().flatten() {
            provenance.warnings.push(format!(
                "At least half of the gold labels are sets, and the other model serves sets, so {} was asked for sets too, as with --multi-label.",
                p.label
            ));
        }

        // 2. Execute raw test passes + ABBA timing passes
        let (base_raw_results, cand_raw_results, latency) =
            run_paired_inference_and_timing(config, base, candidate, test_items, asked)?;

        // 3. Each model's answers to the calibration items, with one model in memory at a time
        let cal_items = cal_items.filter(|_| config.calibration_mode != CalibrationMode::Raw);
        let scored = |p: &ExperimentParticipant, asked, test: &[(String, DecisionResult)]| {
            let answers = |items: &[DataItem], results: &[(String, DecisionResult)]| {
                Predictions::from_results(&p.classifier, items, questions, results, None)
            };
            let cal = match cal_items {
                Some(items) => {
                    let results = p.classifier.classify_batch_exact(items, asked)?;
                    crate::model::native::release_models();
                    Some(answers(items, &results)?)
                }
                None => None,
            };
            ScoredModel::new(config, &p.classifier, answers(test_items, test)?, cal)
        };
        let with_mock_prefix =
            |label: &str, results: &[(String, DecisionResult)], cfg: &ClassifierConfig| -> String {
                if label.starts_with("mock:") {
                    return label.to_string();
                }
                let is_mock = results.iter().any(|(_, r)| r.model.starts_with("mock:"))
                    || (results.is_empty()
                        && cfg.remote.is_none()
                        && cfg.worker.is_none()
                        && crate::model::native::backend() == crate::model::native::Backend::Mock);
                if is_mock {
                    format!("mock:{label}")
                } else {
                    label.to_string()
                }
            };
        let base_label = with_mock_prefix(&base.label, &base_raw_results, base.classifier.config());
        let cand_label = with_mock_prefix(
            &candidate.label,
            &cand_raw_results,
            candidate.classifier.config(),
        );
        pair_report(
            config,
            [&base_label, &cand_label],
            [
                &scored(base, asked[0], &base_raw_results)?,
                &scored(candidate, asked[1], &cand_raw_results)?,
            ],
            test_items,
            provenance,
            Some(latency),
        )
    }

    /// Evaluate pre-computed `(base_decisions, candidate_decisions)` directly (offline tests or
    /// custom pipelines), optionally with pre-computed calibration split decisions.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_precomputed_pair(
        config: &PairedExperimentConfig,
        base_label: impl Into<String>,
        candidate_label: impl Into<String>,
        base_cfg: &ClassifierConfig,
        candidate_cfg: &ClassifierConfig,
        base_test_results: &[(String, DecisionResult)],
        candidate_test_results: &[(String, DecisionResult)],
        test_items: &[DataItem],
        cal_bundle: Option<PrecomputedCalBundle<'_>>,
        questions: &BTreeMap<String, Question>,
    ) -> Result<PairedExperimentReport> {
        let provenance = verify_experiment_provenance(
            test_items,
            None,
            questions,
            Some(base_cfg.checkpoint.repo_id()),
            None,
            None,
            config.allow_leakage,
        )?;

        let (cal_items, base_cal, cand_cal) = cal_bundle.unwrap_or_default();
        let scored = |cfg: &ClassifierConfig, test, cal| {
            let classifier = LayaClassifier::new(cfg.clone());
            let answers = |items: &[DataItem], results: &[(String, DecisionResult)]| {
                Predictions::from_results(&classifier, items, questions, results, None)
            };
            let (test, cal) = (answers(test_items, test)?, answers(cal_items, cal)?);
            ScoredModel::new(config, &classifier, test, Some(cal))
        };
        let base_label_raw = base_label.into();
        let cand_label_raw = candidate_label.into();
        let base_label = if !base_label_raw.starts_with("mock:")
            && base_test_results
                .iter()
                .any(|(_, r)| r.model.starts_with("mock:"))
        {
            format!("mock:{base_label_raw}")
        } else {
            base_label_raw
        };
        let cand_label = if !cand_label_raw.starts_with("mock:")
            && candidate_test_results
                .iter()
                .any(|(_, r)| r.model.starts_with("mock:"))
        {
            format!("mock:{cand_label_raw}")
        } else {
            cand_label_raw
        };
        pair_report(
            config,
            [&base_label, &cand_label],
            [
                &scored(base_cfg, base_test_results, base_cal)?,
                &scored(candidate_cfg, candidate_test_results, cand_cal)?,
            ],
            test_items,
            provenance,
            None,
        )
    }

    /// Render the paired experiment report as a frameless `<= 80`-column terminal report
    /// matching `design/cli/compare.txt`, with grouped conformal reliability warnings.
    fn build_table_report(report: &PairedExperimentReport) -> crate::ui::term::Report {
        use crate::ui::term::{self, Column, Report, Table, Verdict, WarningBag};

        let p = &report.primary;
        let (verdict, tag) = match report.verdict {
            ExperimentVerdict::Promote => (Verdict::Pass, "PROMOTE"),
            ExperimentVerdict::PromoteWithCalibration => {
                (Verdict::Pass, "PROMOTE (WITH CALIBRATION)")
            }
            ExperimentVerdict::Inconclusive => (Verdict::Warn, "INCONCLUSIVE"),
            ExperimentVerdict::Regressed => (Verdict::Fail, "REGRESSED"),
        };

        let acc = &p.accuracy;
        let headline = match report.verdict {
            ExperimentVerdict::Promote | ExperimentVerdict::PromoteWithCalibration => format!(
                "Use the new model: {} right vs {} base ({}).",
                term::fmt_pct(acc.candidate),
                term::fmt_pct(acc.base),
                term::fmt_pts_delta(acc.delta)
            ),
            ExperimentVerdict::Regressed => format!(
                "Keep the base model: {} right vs {} base ({}).",
                term::fmt_pct(acc.candidate),
                term::fmt_pct(acc.base),
                term::fmt_pts_delta(acc.delta)
            ),
            ExperimentVerdict::Inconclusive => format!(
                "No clear change: {} right vs {} base ({}).",
                term::fmt_pct(acc.candidate),
                term::fmt_pct(acc.base),
                term::fmt_pts_delta(acc.delta)
            ),
        };

        let interval_str = report.interval();
        let ci_num = interval_str
            .trim_end_matches(" CI")
            .trim_end_matches('%')
            .trim();
        let ci_col = format!("{ci_num} % interval");

        let mut table = Table::new([
            Column::left("Question"),
            Column::right("Base"),
            Column::right("New"),
            Column::right("Change"),
            Column::right(ci_col),
        ]);
        table.row([
            "All answers".to_string(),
            term::fmt_pct(acc.base),
            term::fmt_pct(acc.candidate),
            term::fmt_pts_delta(acc.delta),
            term::fmt_pts_interval(acc.ci_low, acc.ci_high),
        ]);

        let mut q_rows: Vec<(&String, &QuestionPairedReport)> = p.questions.iter().collect();
        q_rows.sort_by(|a, b| {
            b.1.accuracy
                .candidate
                .total_cmp(&a.1.accuracy.candidate)
                .then_with(|| a.0.cmp(b.0))
        });
        for (qid, qr) in &q_rows {
            let qa = &qr.accuracy;
            table.row([
                (*qid).clone(),
                term::fmt_pct(qa.base),
                term::fmt_pct(qa.candidate),
                term::fmt_pts_delta(qa.delta),
                term::fmt_pts_interval(qa.ci_low, qa.ci_high),
            ]);
        }

        let mut rep = Report::verdict(verdict, tag, headline).table(table);

        // Concise summary notes matching design/cli/compare.txt.
        let among = report.among();
        rep = rep.note(format!(
            "Base {} vs candidate {}{among}. Regime: {} ({} items, {} groups).",
            report.base_label,
            report.candidate_label,
            report.active_regime,
            term::fmt_count(p.total_items as u64),
            term::fmt_count(p.total_groups as u64)
        ));

        let mc = &p.overall_mcnemar;
        rep = rep.note(format!(
            "{} fixed, {} broken, {} right in both, {} wrong in both (McNemar p {}, perm p {}).",
            term::fmt_count(mc.n01_fixed as u64),
            term::fmt_count(mc.n10_broken as u64),
            term::fmt_count(mc.n11_both_correct as u64),
            term::fmt_count(mc.n00_both_wrong as u64),
            term::fmt_p_value(mc.p_mid),
            term::fmt_p_value(acc.p_perm)
        ));
        if let Some(note) = p.flip_matrix_note() {
            rep = rep.note(note);
        }

        let mut metric_parts = Vec::new();
        if let Some(mf1) = &p.macro_f1 {
            metric_parts.push(format!(
                "Macro-F1 {} -> {}",
                term::fmt_score(mf1.base),
                term::fmt_score(mf1.candidate)
            ));
        }
        if let Some(nll) = &p.nll {
            metric_parts.push(format!(
                "NLL {} -> {}",
                term::fmt_score(nll.base),
                term::fmt_score(nll.candidate)
            ));
        }
        if let Some(ece) = &p.ece {
            metric_parts.push(format!(
                "ECE {} -> {}",
                term::fmt_score(ece.base),
                term::fmt_score(ece.candidate)
            ));
        }
        if let Some(lat) = &report.latency {
            metric_parts.push(format!(
                "p50 {} -> {} ({:.2}x)",
                term::fmt_ms(lat.base_p50_ms),
                term::fmt_ms(lat.candidate_p50_ms),
                lat.speedup_ratio
            ));
        }
        if !metric_parts.is_empty() {
            rep = rep.note(format!("{}.", metric_parts.join(", ")));
        }

        for reason in &report.verdict_reasons {
            rep = rep.note(clean(reason));
        }

        if !p.slices.is_empty() {
            let mut s_tbl = Table::new([
                Column::left("Slice"),
                Column::right("Rows"),
                Column::right("Base"),
                Column::right("New"),
                Column::right("Change"),
                Column::right("+/-"),
            ]);
            for s in &p.slices {
                s_tbl.row([
                    s.slice.clone(),
                    term::fmt_count(s.samples as u64),
                    term::fmt_pct(s.base_accuracy),
                    term::fmt_pct(s.candidate_accuracy),
                    term::fmt_pts_delta(s.delta_accuracy),
                    format!("+{}/-{}", s.fixed, s.broken),
                ]);
            }
            rep = rep.table(s_tbl);
        }

        if !p.top_regressions.is_empty() {
            rep = rep.note("Top regressions (base right -> candidate wrong):");
            for reg in p.top_regressions.iter().take(5) {
                rep = rep.note(format!(
                    "  {}:{} truth={} | {} ({}) -> {} ({})",
                    clean(&reg.item_id),
                    reg.question_id,
                    clean(&reg.truth),
                    clean(&reg.base_pred),
                    term::fmt_pct(reg.base_prob),
                    clean(&reg.candidate_pred),
                    term::fmt_pct(reg.candidate_prob)
                ));
            }
        }

        // Group identical / same-template warnings (especially per-question conformal floor notices).
        fn parse_conformal_warning_group(w: &str) -> Option<(String, String)> {
            if !w.starts_with("Conformal sets:") {
                return None;
            }
            let after_has = w.rsplit_once("' has ")?.1;
            let (before_alpha, after_alpha) = after_has.split_once(", and alpha ")?;
            let (count, unit) =
                if let Some((_, after_in)) = before_alpha.split_once(" labelled items in ") {
                    (after_in.split(" groups").next()?.trim(), "groups")
                } else {
                    (
                        before_alpha.strip_suffix(" labelled items")?.trim(),
                        "labelled items",
                    )
                };
            if count.is_empty() || !count.chars().all(|c| c.is_ascii_digit()) {
                return None;
            }
            let alpha_str = after_alpha.split_whitespace().next()?;
            let needed: String = after_alpha
                .split_once("takes at least ")?
                .1
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if needed.is_empty() {
                return None;
            }
            let cov = alpha_str
                .parse::<f64>()
                .ok()
                .filter(|a| a.is_finite() && *a > 0.0 && *a < 1.0)
                .map(|a| format!("{:.0} %", (1.0 - a) * 100.0))
                .unwrap_or_else(|| "target".to_string());
            let key = format!("conformal:{count}:{unit}:{needed}:{alpha_str}");
            let tpl = format!(
                "Prediction sets of {{n}} questions are not reliable: cal has {count} {unit}, and {needed} are needed for {cov} coverage."
            );
            Some((key, tpl))
        }

        let mut warnings = WarningBag::new();
        for w in &report.provenance.warnings {
            if let Some((key, tpl)) = parse_conformal_warning_group(w) {
                warnings.push_group(key, tpl, w);
            } else {
                warnings.push(w);
            }
        }
        if let Some(w) = label_warning(&p.invalid_labels) {
            warnings.push(w);
        }

        rep.warnings(warnings)
    }

    pub fn format_table(report: &PairedExperimentReport) -> String {
        Self::build_table_report(report).render(crate::ui::term::ColorMode::for_stdout())
    }

    /// Prints results to `stdout` and grouped warnings to `stderr`.
    pub fn print_table(report: &PairedExperimentReport) -> std::io::Result<()> {
        Self::build_table_report(report).print()
    }

    /// Render the paired experiment report as GitHub-flavored Markdown (PR / model-card ready).
    pub fn format_markdown(report: &PairedExperimentReport) -> String {
        let p = &report.primary;
        let esc = |s: &str| clean(s).replace('|', "\\|");
        let mut md = format!(
            "# Lemmata Paired Experiment: `{}` vs `{}`\n\n**Verdict:** `{}` (regime: `{}`, {} test items, {} groups){}\n\n",
            esc(&report.base_label),
            esc(&report.candidate_label),
            report.verdict.as_str(),
            report.active_regime,
            p.total_items,
            p.total_groups,
            report.among()
        );
        for reason in &report.verdict_reasons {
            md.push_str(&format!("- {}\n", reason));
        }
        let labels = label_warning(&p.invalid_labels);
        for w in report.provenance.warnings.iter().chain(&labels) {
            md.push_str(&format!("- ! {w}\n"));
        }
        md.push_str(&format!(
            "\n## Aggregate Paired Metrics\n\n| Metric | Base | Candidate | Delta [{}] | p_perm |\n|---|---:|---:|---:|---:|\n",
            report.interval()
        ));

        let add_md_row = |md: &mut String, name: &str, m: &MetricDeltaCi, pct: bool| {
            if pct {
                md.push_str(&format!(
                    "| {} | {:.2}% | {:.2}% | {:+.2}% [{:+.2}%, {:+.2}%] | {:.4} |\n",
                    name,
                    m.base * 100.0,
                    m.candidate * 100.0,
                    m.delta * 100.0,
                    m.ci_low * 100.0,
                    m.ci_high * 100.0,
                    m.p_perm
                ));
            } else {
                md.push_str(&format!(
                    "| {} | {:.4} | {:.4} | {:+.4} [{:+.4}, {:+.4}] | {:.4} |\n",
                    name, m.base, m.candidate, m.delta, m.ci_low, m.ci_high, m.p_perm
                ));
            }
        };

        add_md_row(&mut md, "Accuracy", &p.accuracy, true);
        if let Some(mf1) = &p.macro_f1 {
            add_md_row(&mut md, "Macro-F1", mf1, false);
        }
        if let Some(mlf1) = &p.multi_label_f1 {
            add_md_row(&mut md, "Multi-Label Micro-F1", mlf1, false);
        }
        for (name, m) in [
            ("NLL (Log-Softmax)", &p.nll),
            ("Top-Label ECE", &p.ece),
            ("Adaptive ECE (ACE)", &p.ace),
            ("Brier Score", &p.brier),
        ] {
            match m {
                Some(m) => add_md_row(&mut md, name, m, false),
                None => md.push_str(&format!("| {name} | N/A | N/A | N/A | N/A |\n")),
            }
        }
        add_md_row(&mut md, "AURC", &p.aurc, false);
        add_md_row(&mut md, "Excess-AURC", &p.e_aurc, false);
        if let Some(mae) = &p.score_mae {
            add_md_row(&mut md, "Score MAE", mae, false);
        }

        let mc = &p.overall_mcnemar;
        md.push_str(&format!(
            "\n## 2x2 Prediction Flip Summary\n\n- **Both Correct (`n11`)**: {}\n- **Wins / Fixed (`n01`, Base ✗ → Cand ✓)**: {}\n- **Regressions / Broken (`n10`, Base ✓ → Cand ✗)**: {}\n- **Persistent Errors (`n00`, Both ✗)**: {}\n- **Lancaster McNemar mid-p**: `{:.4}` (exact binomial p = `{:.4}`, OR = `{:.2}x`)\n",
            mc.n11_both_correct,
            mc.n01_fixed,
            mc.n10_broken,
            mc.n00_both_wrong,
            mc.p_mid,
            mc.p_exact,
            mc.haldane_anscombe_or
        ));
        if let Some(note) = p.flip_matrix_note() {
            md.push_str(&format!("- {note}\n"));
        }

        for (qid, qr) in &p.questions {
            md.push_str(&format!(
                "\n### Question `{}` (`{}`)\n\nMcNemar mid-p = `{:.4}` (Holm-adjusted = `{:.4}`), ΔAcc = `{:+.2}%`, ΔNLL = `{}`\n",
                esc(qid),
                qr.question_type,
                qr.mcnemar.p_mid,
                qr.mcnemar.p_mid_holm.unwrap_or(qr.mcnemar.p_mid),
                qr.accuracy.delta * 100.0,
                signed(qr.nll.as_ref().map(|m| m.delta))
            ));
            if !qr.labels.is_empty() {
                md.push_str(&format!(
                    "\n| Label | Support | Base F1 | Cand F1 | ΔF1 [{}] | +Fixed | -Broken |\n|---|---:|---:|---:|---:|---:|---:|\n",
                    report.interval()
                ));
                for l in &qr.labels {
                    md.push_str(&format!(
                        "| `{}` | {} | {:.3} | {:.3} | {:+.3} [{:+.3}, {:+.3}] | +{} | -{} |\n",
                        esc(&l.label),
                        l.support,
                        l.base_f1,
                        l.candidate_f1,
                        l.delta_f1,
                        l.ci_low,
                        l.ci_high,
                        l.fixed_count,
                        l.broken_count
                    ));
                }
            }
        }

        if !p.top_regressions.is_empty() {
            md.push_str("\n## Top High-Confidence Regressions\n\n");
            for reg in &p.top_regressions {
                md.push_str(&format!(
                    "- **`{}:{}`** (truth `{}`): base `{}` ({:.1}%) → cand `{}` ({:.1}%) — _{}_\n",
                    esc(&reg.item_id),
                    esc(&reg.question_id),
                    esc(&reg.truth),
                    esc(&reg.base_pred),
                    reg.base_prob * 100.0,
                    esc(&reg.candidate_pred),
                    reg.candidate_prob * 100.0,
                    esc(&reg.snippet)
                ));
            }
        }
        md
    }

    pub fn format_json(report: &PairedExperimentReport) -> Result<String> {
        Ok(serde_json::to_string_pretty(report)?)
    }

    /// Give `reports` their verdicts: all the candidates that a run compared with one base on the
    /// same items. With k candidates, luck has k chances to make one look better, so a promotion
    /// needs a p-value that is Holm-adjusted over the metrics of all of them. A regression is
    /// judged alone: a model is no better because others were tried too.
    pub fn judge_together(config: &PairedExperimentConfig, reports: &mut [PairedExperimentReport]) {
        let metrics: Vec<_> = reports.iter().map(|r| tested_metrics(&r.primary)).collect();
        let raw: Vec<f64> = metrics.iter().flatten().map(|m| m.2).collect();
        let mut of_all = holm_bonferroni(&raw).into_iter();
        let mut verdict = |(report, metrics): (_, Vec<(_, _, f64)>)| {
            let own: Vec<f64> = metrics.iter().map(|m| m.2).collect();
            let adjusted = holm_bonferroni(&own).into_iter().zip(of_all.by_ref());
            let tested: Vec<TestedMetric> = metrics
                .into_iter()
                .zip(adjusted)
                .map(|((name, m, _), (p, p_of_all))| TestedMetric {
                    name,
                    m,
                    p,
                    p_of_all,
                })
                .collect();
            determine_verdict(config, report, &tested, raw.len())
        };
        let verdicts: Vec<_> = reports.iter().zip(metrics).map(&mut verdict).collect();
        let candidates = reports.len();
        for (report, verdict) in reports.iter_mut().zip(verdicts) {
            report.candidates_compared = candidates;
            (report.verdict, report.verdict_reasons) = verdict;
        }
    }

    pub fn export_report(report: &PairedExperimentReport, path: &Path) -> Result<()> {
        Self::export_reports(std::slice::from_ref(report), path)
    }

    /// Write the reports to `path`: Markdown for `.md`, else JSON, which is a list when there are
    /// several.
    pub fn export_reports(reports: &[PairedExperimentReport], path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let content = match (ext.as_str(), reports) {
            ("md" | "markdown", _) => {
                let texts: Vec<String> = reports.iter().map(Self::format_markdown).collect();
                texts.join("\n---\n\n")
            }
            (_, [report]) => Self::format_json(report)?,
            _ => serde_json::to_string_pretty(reports)?,
        };
        write_output(path, content)
    }
}

/// The provenance of an ensemble candidate: each member's artifacts must pass the checks one
/// candidate's do, and a refusal names the member.
fn ensemble_provenance(
    ensemble: &ConsensusEngine,
    check: impl Fn(&ModelSpec, Option<&Path>) -> Result<ProvenanceAuditReport>,
    test_path: Option<&Path>,
    allow_leakage: bool,
) -> Result<ProvenanceAuditReport> {
    let mut merged: Option<ProvenanceAuditReport> = None;
    for (spec, name) in ensemble.members().iter().zip(ensemble.member_names()) {
        let art_dir = spec.adapter_dir.as_deref().or(spec.model_dir.as_deref());
        let mut rep = check(spec, art_dir).with_context(|| format!("Ensemble member {name}"))?;
        rep.warnings
            .iter_mut()
            .for_each(|w| *w = format!("{name}: {w}"));
        merged = Some(match merged {
            None => rep,
            Some(mut all) => {
                all.run_id = match (all.run_id, rep.run_id.take()) {
                    (Some(a), Some(b)) => Some(format!("{a},{b}")),
                    (a, b) => a.or(b),
                };
                all.split_id = all.split_id.or(rep.split_id.take());
                all.absorb(rep);
                all
            }
        });
    }
    let mut merged = merged.context("The ensemble candidate has no members")?;
    // The weights are part of the system: fit on the test file, they were tuned on it.
    if let Some(path) = test_path
        && let Some(why) = ensemble.fit_leakage(&file_sha256_hex(path)?, allow_leakage)?
    {
        merged.verified = false;
        merged.leakage_detected = true;
        merged.leakage_overridden = true;
        merged.warnings.push(format!("LEAKAGE OVERRIDDEN: {why}"));
    }
    Ok(merged)
}

type DecisionStream = Vec<(String, DecisionResult)>;
type SinglePassTiming = (DecisionStream, Vec<f64>, f64);

fn run_paired_inference_and_timing(
    config: &PairedExperimentConfig,
    base: &ExperimentParticipant,
    candidate: &ExperimentParticipant,
    test_items: &[DataItem],
    [base_asked, cand_asked]: [&BTreeMap<String, Question>; 2],
) -> Result<(DecisionStream, DecisionStream, PairedLatencyStats)> {
    let warmup_slice = &test_items[..test_items.len().min(5)];
    for _ in 0..config.warmup_runs {
        for item in warmup_slice {
            let _ = base.classifier.classify(&item.state, base_asked);
            let _ = candidate.classifier.classify(&item.state, cand_asked);
        }
    }

    let iters = config.timing_iterations.max(1);
    let mut base_latencies = Vec::with_capacity(test_items.len() * iters);
    let mut cand_latencies = Vec::with_capacity(test_items.len() * iters);
    let mut base_elapsed_total = 0.0;
    let mut cand_elapsed_total = 0.0;
    let mut base_final = Vec::new();
    let mut cand_final = Vec::new();

    let needs_exact_logits = config.calibration_mode != CalibrationMode::Raw;
    // ABBA interleaved passes so CPU thermal/cache state treats both models symmetrically
    for round in 0..iters {
        let base_first = round % 2 == 0;
        let run_one = |cls: &LayaClassifier, questions| -> Result<SinglePassTiming> {
            let t_batch = Instant::now();
            let out = if needs_exact_logits {
                cls.classify_batch_exact(test_items, questions)?
            } else {
                cls.classify_batch(test_items, questions)?
            };
            let elapsed = t_batch.elapsed().as_secs_f64();
            let lats: Vec<f64> = out.iter().map(|(_, dec)| dec.latency_ms).collect();
            Ok((out, lats, elapsed))
        };

        if base_first {
            let (b_out, b_lat, b_el) = run_one(&base.classifier, base_asked)?;
            let (c_out, c_lat, c_el) = run_one(&candidate.classifier, cand_asked)?;
            base_latencies.extend(b_lat);
            cand_latencies.extend(c_lat);
            base_elapsed_total += b_el;
            cand_elapsed_total += c_el;
            if round + 1 == iters {
                base_final = b_out;
                cand_final = c_out;
            }
        } else {
            let (c_out, c_lat, c_el) = run_one(&candidate.classifier, cand_asked)?;
            let (b_out, b_lat, b_el) = run_one(&base.classifier, base_asked)?;
            base_latencies.extend(b_lat);
            cand_latencies.extend(c_lat);
            base_elapsed_total += b_el;
            cand_elapsed_total += c_el;
            if round + 1 == iters {
                base_final = b_out;
                cand_final = c_out;
            }
        }
    }

    crate::model::native::release_models();

    base_latencies.sort_by(|a, b| a.total_cmp(b));
    cand_latencies.sort_by(|a, b| a.total_cmp(b));

    let base_p50 = sorted_quantile(&base_latencies, 0.50);
    let cand_p50 = sorted_quantile(&cand_latencies, 0.50);
    let total_processed = (test_items.len() * iters) as f64;

    let latency = PairedLatencyStats {
        warmup_runs: config.warmup_runs,
        timing_iterations: iters,
        base_p50_ms: round4(base_p50),
        base_p95_ms: round4(sorted_quantile(&base_latencies, 0.95)),
        base_p99_ms: round4(sorted_quantile(&base_latencies, 0.99)),
        base_items_per_sec: round4(total_processed / base_elapsed_total.max(1e-9)),
        candidate_p50_ms: round4(cand_p50),
        candidate_p95_ms: round4(sorted_quantile(&cand_latencies, 0.95)),
        candidate_p99_ms: round4(sorted_quantile(&cand_latencies, 0.99)),
        candidate_items_per_sec: round4(total_processed / cand_elapsed_total.max(1e-9)),
        speedup_ratio: round4(base_p50 / cand_p50.max(1e-6)),
    };

    Ok((base_final, cand_final, latency))
}

// ============================================================================
// One Model's Answers, As Served And At Fitted Temperatures
// ============================================================================

/// What the calibration data gives one model.
#[derive(Debug, Clone)]
struct FittedPostHocCalibration {
    /// Every bucket's temperature. A bucket with too few labels keeps the one it is served at.
    bucket_temperatures: BTreeMap<String, f64>,
    /// Per-question symmetric APS quantile `\hat{q}_{1-\alpha}` on `cal`.
    conformal_quantiles: BTreeMap<String, f64>,
    /// The questions with too few labels on `cal` for conformal sets.
    warnings: Vec<String>,
    /// Certified deferral risk threshold `\tau^*` on `cal` (`None` if uncertifiable).
    defer_threshold: Option<f64>,
}

/// One model's answers to the test items.
struct ScoredModel {
    test: Predictions,
    /// The answers at the temperatures fitted on the calibration data, and the fit.
    calibrated: Option<(Predictions, FittedPostHocCalibration)>,
}

impl ScoredModel {
    /// `cal` are the model's answers to the calibration items, if there are any.
    fn new(
        config: &PairedExperimentConfig,
        classifier: &LayaClassifier,
        test: Predictions,
        cal: Option<Predictions>,
    ) -> Result<Self> {
        let calibrate = |cal: Predictions| {
            let (bucket_temperatures, fitted) = fit_temperatures(classifier, &cal)?;
            let cal = at_temperatures(cal, classifier, &fitted);
            let fit = fit_on_cal(config, &cal, bucket_temperatures)?;
            anyhow::Ok((at_temperatures(test.clone(), classifier, &fitted), fit))
        };
        let calibrated = cal
            .filter(|cal| config.calibration_mode != CalibrationMode::Raw && !cal.rows.is_empty())
            .map(calibrate)
            .transpose()?;
        Ok(Self { test, calibrated })
    }
}

/// The report on two scored models. `items` are the test items, for the quotes of the regressions.
fn pair_report(
    config: &PairedExperimentConfig,
    [base_label, candidate_label]: [&str; 2],
    [base, cand]: [&ScoredModel; 2],
    items: &[DataItem],
    mut provenance: ProvenanceAuditReport,
    latency: Option<PairedLatencyStats>,
) -> Result<PairedExperimentReport> {
    // Both models answered the same calibration items.
    if let Some((_, fit)) = &cand.calibrated {
        let warnings = fit.warnings.iter();
        let warnings = warnings.map(|w| format!("Conformal sets: in the calibration data, {w}"));
        provenance.warnings.extend(warnings);
    }
    let calibrated_comparison = match (&base.calibrated, &cand.calibrated) {
        (Some((base, base_fit)), Some((cand, cand_fit))) => Some(evaluate_paired_decisions(
            "calibrated",
            config,
            [base, cand],
            Some([base_fit, cand_fit]),
            items,
        )?),
        _ => None,
    };
    let raw_comparison = match &calibrated_comparison {
        Some(_) if config.calibration_mode == CalibrationMode::Calibrated => None,
        _ => Some(evaluate_paired_decisions(
            "raw",
            config,
            [&base.test, &cand.test],
            None,
            items,
        )?),
    };
    let primary = calibrated_comparison.as_ref().or(raw_comparison.as_ref());
    let primary = primary.context("No comparison regime executed")?.clone();
    let mut report = PairedExperimentReport {
        created_at: crate::engine::metrics::format_utc_iso8601(),
        base_label: base_label.to_string(),
        candidate_label: candidate_label.to_string(),
        active_regime: primary.regime.clone(),
        verdict: ExperimentVerdict::Inconclusive,
        verdict_reasons: Vec::new(),
        candidates_compared: 1,
        confidence: config.confidence,
        provenance,
        primary,
        raw_comparison,
        calibrated_comparison,
        latency,
    };
    PairedExperimentRunner::judge_together(config, std::slice::from_mut(&mut report));
    Ok(report)
}

/// The raw logits of a one-label answer, one per label.
fn raw_logits<'a>(answer: &'a DecisionAnswer, labels: &[String]) -> Option<&'a [f64]> {
    let logits = answer.logits.as_deref()?;
    (answer.selected_labels.is_none() && logits.len() == labels.len()).then_some(logits)
}

/// Fewest labels that a bucket's temperature is fitted on. `lemmata calibrate` asks for 30, because
/// it saves the fit. This one only makes the comparison of two models fair.
const MIN_BUCKET_SAMPLES: usize = 10;

/// Fit a temperature `T* \in [0.5, 5.0]` per bucket on the labelled answers in `cal`. Returns every
/// bucket's temperature, and those of the buckets with enough labels for a fit.
fn fit_temperatures(
    classifier: &LayaClassifier,
    cal: &Predictions,
) -> Result<(BTreeMap<String, f64>, BTreeMap<String, f64>)> {
    let cfg = classifier.config();
    let judges = cal.judges();
    let mut buckets: BTreeMap<String, (QuestionType, Vec<ValidationSample>)> = BTreeMap::new();
    for answer in cal.judged()?.0 {
        let judge = &judges[answer.question_id];
        // A probed question is served at its probe's temperature, never at its bucket's.
        if answer.judged.multi_label || probe_temperature(cfg, answer.question_id).is_some() {
            continue;
        }
        let Some(logits) = raw_logits(answer.answer, judge.labels()) else {
            continue;
        };
        let bucket = classifier.get_temperature_bucket(judge.qtype(), logits.len());
        let (_, samples) = buckets.entry(bucket).or_insert((judge.qtype(), Vec::new()));
        samples.push(ValidationSample {
            raw_logits: logits.to_vec(),
            target_index: answer.judged.gold[0],
            option_weights: vec![1.0; logits.len()],
        });
    }

    let mut all = cfg.temperature_by_options.clone();
    let mut fitted = BTreeMap::new();
    for (bucket, (qtype, samples)) in buckets {
        let served = resolve_effective_temperature(cfg, &bucket, qtype);
        if samples.len() < MIN_BUCKET_SAMPLES {
            all.insert(bucket, served);
        } else {
            let t = fit_temperature(&samples, served, qtype != QuestionType::Score);
            all.insert(bucket.clone(), t);
            fitted.insert(bucket, t);
        }
    }
    Ok((all, fitted))
}

/// The temperature with the lowest NLL. When the bucket `has_ece`, among those with an ECE at most
/// 0.03 above the ECE at `prior`.
fn fit_temperature(samples: &[ValidationSample], prior: f64, has_ece: bool) -> f64 {
    let nll_and_ece = |t: f64| {
        let (ece, nll, _) = compute_bucket_metrics(samples, t, BINS);
        (nll, ece)
    };
    let grid_n = 48usize;
    let ln_lo = MIN_TEMPERATURE.ln();
    let ln_hi = MAX_TEMPERATURE.ln();
    let mut grid: Vec<f64> = (0..grid_n)
        .map(|i| (ln_lo + (ln_hi - ln_lo) * (i as f64 / (grid_n - 1) as f64)).exp())
        .collect();
    grid.extend([1.0, prior]);
    grid.sort_by(f64::total_cmp);
    let losses: Vec<f64> = grid.iter().map(|&t| nll_and_ece(t).0).collect();
    let best = (0..grid.len()).fold(0, |b, i| if losses[i] < losses[b] { i } else { b });
    let low = grid[best.saturating_sub(1)];
    let high = grid[(best + 1).min(grid.len() - 1)];
    let (refined, _, _) = golden_section_search(|t| nll_and_ece(t).0, low, high, 1e-5, 24);
    grid.push(refined);

    let (mut chosen, (mut lowest, prior_ece)) = (prior, nll_and_ece(prior));
    for t in grid {
        let t = (t * 1000.0).round() / 1000.0;
        let (nll, ece) = nll_and_ece(t);
        if nll < lowest - 1e-6 && (!has_ece || ece <= prior_ece + 0.03) {
            (chosen, lowest) = (t, nll);
        }
    }
    chosen
}

/// `predictions` as `classifier` would answer with the bucket temperatures in `fitted`. An answer
/// that they do not serve stays as it is: a probe's, a label set, and one without logits.
fn at_temperatures(
    mut predictions: Predictions,
    classifier: &LayaClassifier,
    fitted: &BTreeMap<String, f64>,
) -> Predictions {
    let cfg = classifier.config();
    let questions = predictions.header.questions.clone();
    for (qid, question) in &questions {
        let labels = probe_labels(question);
        let bucket = classifier.get_temperature_bucket(question.qtype, labels.len());
        let Some(&t) = fitted.get(&bucket) else {
            continue;
        };
        if probe_temperature(cfg, qid).is_some() {
            continue;
        }
        for row in &mut predictions.rows {
            if let Some(answer) = row.answers.get_mut(qid).map(|p| &mut p.answer)
                && let Some(logits) = raw_logits(answer, &labels)
            {
                *answer = answer_at(answer, softmax(logits, t), qid, &labels, cfg);
                question.note_abstention(answer);
            }
        }
    }
    predictions
}

/// `answer` with the option probabilities `probs`, read off them as [`LayaClassifier`] does.
/// `confidence` and `act_probability` keep their old values, because no metric here uses them.
// ponytail: a second copy of these rules, after `LayaClassifier::finish`. Make them one function in
// the classifier when either changes.
fn answer_at(
    answer: &DecisionAnswer,
    mut probs: Vec<f64>,
    qid: &str,
    labels: &[String],
    cfg: &ClassifierConfig,
) -> DecisionAnswer {
    let weight = |key: &str| cfg.cost_weights.get(key).copied();
    let mut answer = answer.clone();
    match answer.qtype {
        QuestionType::Choice => {
            let weighted = |i: usize| {
                let w = weight(&labels[i].to_lowercase()).or_else(|| weight(&labels[i]));
                probs[i] * w.unwrap_or(1.0)
            };
            let better = |b, i| if weighted(i) > weighted(b) { i } else { b };
            answer.choice = Some(labels[(0..probs.len()).fold(0, better)].clone());
        }
        QuestionType::Score => {
            let level = probs.iter().enumerate().map(|(i, p)| i as f64 * p).sum();
            answer.score = Some(round4(level));
        }
        QuestionType::Noul => {
            let yes = probs[1] * weight("true").or_else(|| weight(qid)).unwrap_or(1.0);
            let no = probs[0] * weight("false").unwrap_or(1.0);
            let p = yes / (yes + no).max(1e-12);
            probs = vec![1.0 - p, p];
            answer.noul = Some(round4(p));
        }
    }
    let probs = probs.into_iter().map(round4);
    answer.probabilities = labels.iter().cloned().zip(probs).collect();
    answer
}

/// The conformal quantiles and the deferral threshold of a model with the answers `cal`.
fn fit_on_cal(
    config: &PairedExperimentConfig,
    cal: &Predictions,
    bucket_temperatures: BTreeMap<String, f64>,
) -> Result<FittedPostHocCalibration> {
    let judges = cal.judges();
    let (judged, _) = cal.judged()?;
    let mut scores: BTreeMap<String, Vec<(&str, f64)>> = BTreeMap::new();
    for answer in judged.iter().filter(|a| !a.judged.multi_label) {
        let ranked = ranked_options(judges[answer.question_id].labels(), answer.answer);
        let score = mass_before(&ranked, answer.judged.gold[0]);
        let of_question = scores.entry(answer.question_id.to_string());
        let group = cal.rows[answer.row].cluster.as_str();
        of_question.or_default().push((group, score));
    }
    let samples: Vec<(&str, f64, bool)> = cal
        .rows
        .iter()
        .zip(defer_samples(cal, &judged))
        .filter_map(|(row, s)| {
            let (risk, correct) = s?;
            Some((row.cluster.as_str(), risk, correct))
        })
        .collect();
    let deferral = fit_grouped_samples(
        &samples,
        config.target_accuracy,
        config.confidence,
        config.system2_cost,
        &cal.header.model,
    );
    let too_few = |(qid, scores): (&String, &Vec<_>)| too_few_groups(qid, scores, config.alpha);
    Ok(FittedPostHocCalibration {
        bucket_temperatures,
        warnings: scores.iter().filter_map(too_few).collect(),
        conformal_quantiles: scores
            .into_iter()
            .map(|(qid, scores)| (qid, conformal_quantile(scores, config.alpha)))
            .collect(),
        defer_threshold: deferral.policy.map(|p| p.threshold),
    })
}

/// The temperature of the probe that answers `qid`, if one does.
fn probe_temperature(cfg: &ClassifierConfig, qid: &str) -> Option<f64> {
    Some(cfg.probe.as_ref()?.probes.get(qid)?.temperature)
}

fn resolve_effective_temperature(
    cfg: &ClassifierConfig,
    bucket_key: &str,
    qtype: QuestionType,
) -> f64 {
    let has_explicit = (cfg.temperature - 1.0).abs() > 1e-6;
    if let Some(&bt) = cfg.temperature_by_options.get(bucket_key) {
        let is_default = cfg
            .checkpoint
            .default_temperature_by_options()
            .get(bucket_key)
            .is_some_and(|&d| (bt - d).abs() <= 1e-6);
        if has_explicit && is_default {
            return cfg.temperature.max(0.01);
        }
        return bt.clamp(MIN_TEMPERATURE, MAX_TEMPERATURE);
    }
    if has_explicit || cfg.is_custom_or_adapted() {
        cfg.temperature.max(0.01)
    } else {
        let idx = match qtype {
            QuestionType::Choice => 0,
            QuestionType::Score => 1,
            QuestionType::Noul => 2,
        };
        cfg.checkpoint.default_temperatures()[idx].max(0.01)
    }
}

// ============================================================================
// Paired Metrics Over Resampled Units
// ============================================================================

/// Bins of the ECE and the ACE, as in [`Metrics`](crate::engine::eval::Metrics).
const BINS: usize = 10;

/// Up to this many units, an interval gets the leave-one-out estimates that BCa needs.
const MAX_JACKKNIFE_UNITS: usize = 2000;

/// One question of one item, answered by both models and judged against its gold label.
struct Pair<'a> {
    base: JudgedAnswer<'a>,
    cand: JudgedAnswer<'a>,
}

impl<'a> Pair<'a> {
    fn sides(&self) -> [&JudgedAnswer<'a>; 2] {
        [&self.base, &self.cand]
    }

    /// `value` of both answers, when both have one.
    fn both(&self, value: impl Fn(&JudgedAnswer) -> Option<f64>) -> Option<[f64; 2]> {
        Some([value(&self.base)?, value(&self.cand)?])
    }

    fn is_set(&self) -> bool {
        self.sides().iter().any(|a| a.judged.multi_label)
    }
}

/// Jumpable `Xoshiro256**` bit-identical to [`crate::engine::dataset::DeterministicRng`].
/// Because the state transition is linear over GF(2), any exact `k`-step jump is a `256x256`
/// bit-matrix product, letting permutation replicates run in parallel with exact sequential parity.
#[derive(Clone, Copy)]
struct Xoshiro256 {
    s: [u64; 4],
}

type Gf2Mat = [[u64; 4]; 256];

impl Xoshiro256 {
    fn new(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        Self {
            s: [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()],
        }
    }

    #[inline]
    fn step_state(mut s: [u64; 4]) -> [u64; 4] {
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        s
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        self.s = Self::step_state(self.s);
        result
    }

    #[inline]
    fn gen_range(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0);
        let bound = upper as u64;
        if bound.is_power_of_two() {
            return (self.next_u64() & (bound - 1)) as usize;
        }
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let r = self.next_u64();
            let prod = (r as u128) * (bound as u128);
            if (prod as u64) >= threshold {
                return (prod >> 64) as usize;
            }
        }
    }

    fn step_matrix() -> &'static Gf2Mat {
        static STEP: OnceLock<Gf2Mat> = OnceLock::new();
        STEP.get_or_init(|| {
            let mut m = [[0u64; 4]; 256];
            for (bit, col) in m.iter_mut().enumerate() {
                let mut e = [0u64; 4];
                e[bit / 64] = 1u64 << (bit % 64);
                *col = Self::step_state(e);
            }
            m
        })
    }

    #[inline]
    fn apply_mat(m: &Gf2Mat, s: [u64; 4]) -> [u64; 4] {
        let mut out = [0u64; 4];
        for (w, &word) in s.iter().enumerate() {
            let mut bits = word;
            let base = w * 64;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let col = m[base + tz];
                out[0] ^= col[0];
                out[1] ^= col[1];
                out[2] ^= col[2];
                out[3] ^= col[3];
                bits &= bits - 1;
            }
        }
        out
    }

    fn mul_mat(a: &Gf2Mat, b: &Gf2Mat) -> Gf2Mat {
        let mut out = [[0u64; 4]; 256];
        for (dst, &col) in out.iter_mut().zip(b.iter()) {
            *dst = Self::apply_mat(a, col);
        }
        out
    }

    fn pow_step_matrix(mut steps: u64) -> Gf2Mat {
        let mut acc = [[0u64; 4]; 256];
        for (bit, col) in acc.iter_mut().enumerate() {
            col[bit / 64] = 1u64 << (bit % 64);
        }
        let mut base = *Self::step_matrix();
        while steps > 0 {
            if steps & 1 == 1 {
                acc = Self::mul_mat(&base, &acc);
            }
            steps >>= 1;
            if steps > 0 {
                base = Self::mul_mat(&base, &base);
            }
        }
        acc
    }

    #[inline]
    fn jump_by(&mut self, mat: &Gf2Mat) {
        self.s = Self::apply_mat(mat, self.s);
    }
}

/// Intervals and p-values of paired metrics. The bootstrap draws whole units, and the permutation
/// test swaps the two models' answers to whole units. The metrics are those of
/// [`Metrics`](crate::engine::eval::Metrics).
///
/// A metric here is a function of how often each unit counts and which units are swapped. It gives
/// the base's and the candidate's value, or `None` without an answer to measure.
struct Resampler<'a> {
    config: &'a PairedExperimentConfig,
    /// The unit of each row: its leakage group, else the item alone.
    unit_of: Vec<usize>,
    units: usize,
    /// Precomputed `M^units` jump matrix for exact parallel sign-flip permutations.
    perm_jump: Gf2Mat,
}

impl<'a> Resampler<'a> {
    fn new(config: &'a PairedExperimentConfig, unit_of: Vec<usize>, units: usize) -> Self {
        let perm_jump = Xoshiro256::pow_step_matrix(units as u64);
        Self {
            config,
            unit_of,
            units,
            perm_jump,
        }
    }

    /// Starting RNG state for each of `n` consecutive `units`-step sign-flip permutations.
    fn perm_starts(&self, seed: u64, n: usize) -> Vec<Xoshiro256> {
        let mut rng = Xoshiro256::new(seed);
        let mut starts = Vec::with_capacity(n);
        for _ in 0..n {
            starts.push(rng);
            rng.jump_by(&self.perm_jump);
        }
        starts
    }

    /// `carriers` are the units of the answers that `metric` covers.
    fn compare(
        &self,
        salt: u64,
        higher_is_better: bool,
        carriers: impl Iterator<Item = usize>,
        metric: impl Fn(&[u32], &[bool]) -> Option<[f64; 2]> + Sync,
    ) -> Option<MetricDeltaCi> {
        let config = self.config;
        let once = vec![1; self.units];
        let swapped = vec![false; self.units];
        let [base, candidate] = metric(&once, &swapped)?;
        let delta = candidate - base;
        let (ci_low, ci_high, ci_method) =
            self.interval(config.seed ^ salt, config.bootstrap_samples, true, &metric)?;

        let p_perm = if config.permutations == 0 || delta.abs() < 1e-12 {
            1.0
        } else {
            let perm_seed = config.seed ^ salt ^ 0x5045_524D_5445_5354;
            let abs_delta = delta.abs() - 1e-12;
            let extreme: usize = if config.permutations.saturating_mul(self.units) < 200_000 {
                let mut rng = Xoshiro256::new(perm_seed);
                let mut swapped = vec![false; self.units];
                let mut count = 0usize;
                for _ in 0..config.permutations {
                    swapped.fill_with(|| rng.next_u64() & 1 == 1);
                    let as_large = |[b, c]: [f64; 2]| (c - b).abs() >= abs_delta;
                    count += usize::from(metric(&once, &swapped).is_some_and(as_large));
                }
                count
            } else {
                let starts = self.perm_starts(perm_seed, config.permutations);
                let units = self.units;
                starts
                    .into_par_iter()
                    .map_init(
                        || vec![false; units],
                        |swapped, mut rng| {
                            for s in swapped.iter_mut() {
                                *s = (rng.next_u64() & 1) == 1;
                            }
                            let as_large = |[b, c]: [f64; 2]| (c - b).abs() >= abs_delta;
                            usize::from(metric(&once, swapped).is_some_and(as_large))
                        },
                    )
                    .sum()
            };
            (1.0 + extreme as f64) / (config.permutations as f64 + 1.0)
        };

        Some(MetricDeltaCi {
            base: round4(base),
            candidate: round4(candidate),
            delta: round4(delta),
            ci_low: round4(ci_low),
            ci_high: round4(ci_high),
            ci_method: ci_method.to_string(),
            p_perm: round6(p_perm),
            higher_is_better,
            units: carriers.collect::<HashSet<_>>().len(),
        })
    }

    /// The bootstrap interval of the difference of `metric`, and its method.
    fn interval(
        &self,
        seed: u64,
        samples: usize,
        bca: bool,
        metric: impl Fn(&[u32], &[bool]) -> Option<[f64; 2]> + Sync,
    ) -> Option<(f64, f64, &'static str)> {
        let units = self.units;
        let unswapped = vec![false; units];
        let delta = |times: &[u32]| metric(times, &unswapped).map(|[b, c]| c - b);
        let once = vec![1; units];
        let observed = delta(&once)?;
        let jackknife: Vec<f64> =
            if bca && samples > 0 && (4..=MAX_JACKKNIFE_UNITS).contains(&units) {
                if units < 64 {
                    let mut times = vec![1; units];
                    let mut out = Vec::with_capacity(units);
                    for unit in 0..units {
                        times[unit] = 0;
                        out.extend(delta(&times));
                        times[unit] = 1;
                    }
                    out
                } else {
                    (0..units)
                        .into_par_iter()
                        .map_init(
                            || vec![1u32; units],
                            |times, unit| {
                                times[unit] = 0;
                                let v = delta(times);
                                times[unit] = 1;
                                v
                            },
                        )
                        .flatten()
                        .collect()
                }
            } else {
                Vec::new()
            };
        let mut rng = Xoshiro256::new(seed);
        let mut resampled = Vec::with_capacity(samples);
        if samples.saturating_mul(units) < 200_000 {
            let mut times = vec![0u32; units];
            for _ in 0..samples {
                times.fill(0);
                for _ in 0..units {
                    times[rng.gen_range(units)] += 1;
                }
                resampled.extend(delta(&times));
            }
        } else {
            // Generate deterministic resample weight vectors in bounded chunks and evaluate in
            // parallel with rayon so straggler metrics use all cores while keeping exact RNG order.
            const CHUNK: usize = 32;
            let mut batch: Vec<Vec<u32>> =
                (0..CHUNK.min(samples)).map(|_| vec![0u32; units]).collect();
            let mut done = 0;
            while done < samples {
                let take = (samples - done).min(batch.len());
                for times in &mut batch[..take] {
                    times.fill(0);
                    for _ in 0..units {
                        times[rng.gen_range(units)] += 1;
                    }
                }
                let part: Vec<f64> = batch[..take]
                    .par_iter()
                    .filter_map(|times| delta(times))
                    .collect();
                resampled.extend(part);
                done += take;
            }
        }
        resampled.sort_by(f64::total_cmp);
        Some(compute_bootstrap_ci(
            observed,
            &resampled,
            (jackknife.len() == units).then_some(&jackknife),
            self.config.confidence,
        ))
    }

    /// The mean of `values`, each with its row.
    fn mean(
        &self,
        salt: u64,
        higher_is_better: bool,
        values: impl Iterator<Item = (usize, [f64; 2])>,
    ) -> Option<MetricDeltaCi> {
        let mut sums = vec![(0u32, [0.0; 2]); self.units];
        for (row, [base, cand]) in values {
            let (n, sum) = &mut sums[self.unit_of[row]];
            *n += 1;
            sum[0] += base;
            sum[1] += cand;
        }
        let unit_count = sums.iter().filter(|(n, _)| *n > 0).count();
        if unit_count == 0 {
            return None;
        }
        let total_n: u64 = sums.iter().map(|(n, _)| u64::from(*n)).sum();
        let total_base: f64 = sums.iter().map(|(_, s)| s[0]).sum();
        let total_cand: f64 = sums.iter().map(|(_, s)| s[1]).sum();
        let base = total_base / total_n as f64;
        let candidate = total_cand / total_n as f64;
        let delta = candidate - base;

        let diffs: Vec<f64> = sums.iter().map(|(_, [b, c])| c - b).collect();
        let counts: Vec<u32> = sums.iter().map(|(n, _)| *n).collect();
        let const_count = counts
            .first()
            .copied()
            .filter(|&c0| c0 > 0 && counts.iter().all(|&c| c == c0));
        let config = self.config;
        let (ci_low, ci_high, ci_method) = self.interval(
            config.seed ^ salt,
            config.bootstrap_samples,
            true,
            |times, _swapped| {
                let mut diff_sum = 0.0f64;
                if let Some(c0) = const_count {
                    let mut t_sum = 0u64;
                    for (&d, &t) in diffs.iter().zip(times) {
                        t_sum += u64::from(t);
                        diff_sum += f64::from(t) * d;
                    }
                    (t_sum > 0).then_some([0.0, diff_sum / ((t_sum as f64) * f64::from(c0))])
                } else {
                    let mut n = 0u64;
                    for ((&c, &d), &t) in counts.iter().zip(&diffs).zip(times) {
                        n += u64::from(t) * u64::from(c);
                        diff_sum += f64::from(t) * d;
                    }
                    (n > 0).then_some([0.0, diff_sum / n as f64])
                }
            },
        )?;

        let p_perm = if config.permutations == 0 || delta.abs() < 1e-12 {
            1.0
        } else {
            let perm_seed = config.seed ^ salt ^ 0x5045_524D_5445_5354;
            let abs_threshold = (delta.abs() - 1e-12) * total_n as f64;
            let extreme: usize = if config.permutations.saturating_mul(self.units) < 200_000 {
                let mut rng = Xoshiro256::new(perm_seed);
                let mut count = 0usize;
                for _ in 0..config.permutations {
                    let mut diff_sum = 0.0f64;
                    for &d in &diffs {
                        let flip = (rng.next_u64() & 1) == 1;
                        diff_sum += if flip { -d } else { d };
                    }
                    count += usize::from(diff_sum.abs() >= abs_threshold);
                }
                count
            } else {
                let starts = self.perm_starts(perm_seed, config.permutations);
                starts
                    .into_par_iter()
                    .map(|mut rng| {
                        let mut diff_sum = 0.0f64;
                        for &d in &diffs {
                            let flip = (rng.next_u64() & 1) == 1;
                            diff_sum += if flip { -d } else { d };
                        }
                        usize::from(diff_sum.abs() >= abs_threshold)
                    })
                    .sum()
            };
            (1.0 + extreme as f64) / (config.permutations as f64 + 1.0)
        };

        Some(MetricDeltaCi {
            base: round4(base),
            candidate: round4(candidate),
            delta: round4(delta),
            ci_low: round4(ci_low),
            ci_high: round4(ci_high),
            ci_method: ci_method.to_string(),
            p_perm: round6(p_perm),
            higher_is_better,
            units: unit_count,
        })
    }

    /// The mean of `value` over the pairs in which both answers have it.
    fn mean_of(
        &self,
        salt: u64,
        higher_is_better: bool,
        pairs: &[&Pair],
        value: impl Fn(&JudgedAnswer) -> Option<f64>,
    ) -> Option<MetricDeltaCi> {
        let values = pairs
            .iter()
            .filter_map(|p| Some((p.base.row, p.both(&value)?)));
        self.mean(salt, higher_is_better, values)
    }

    fn ece(&self, salt: u64, pairs: &[&Pair]) -> Option<MetricDeltaCi> {
        let bin_and_gap = |a: &JudgedAnswer| {
            let p = a.judged.confidence;
            let bin = (1..BINS).filter(|b| p >= *b as f64 / BINS as f64).count() as u8;
            (bin, p - f64::from(a.judged.correct))
        };
        let answers: Vec<(u32, u8, u8, f64, f64)> = with_calibration(pairs)
            .map(|p| {
                let [(b0, g0), (b1, g1)] = p.sides().map(bin_and_gap);
                (self.unit_of[p.base.row] as u32, b0, b1, g0, g1)
            })
            .collect();
        let carriers = answers.iter().map(|&(unit, ..)| unit as usize);
        self.compare(salt, false, carriers, |times, swapped| {
            let (mut n, mut gaps) = (0u64, [[0.0; BINS]; 2]);
            for &(unit, b0, b1, g0, g1) in &answers {
                let u = unit as usize;
                let t = times[u];
                if t == 0 {
                    continue;
                }
                n += u64::from(t);
                let tf = f64::from(t);
                let s = usize::from(swapped[u]);
                gaps[s][b0 as usize] += tf * g0;
                gaps[1 ^ s][b1 as usize] += tf * g1;
            }
            let ece = |gaps: [f64; BINS]| gaps.map(f64::abs).iter().sum::<f64>() / n as f64;
            (n > 0).then(|| gaps.map(ece))
        })
    }

    fn ace(&self, salt: u64, pairs: &[&Pair]) -> Option<MetricDeltaCi> {
        let ranked = self.ranked_runs(with_calibration(pairs), |j| j.confidence, false);
        let carriers = ranked.carriers();
        self.compare(salt, false, carriers, |times, swapped| {
            let n: usize = ranked
                .per_unit_count
                .iter()
                .zip(times)
                .map(|(&c, &t)| c as usize * t as usize)
                .sum();
            if n == 0 {
                return None;
            }
            let bins = BINS.min(n);
            // The first bins take the answers that are left over.
            let size = |bin: usize| match bin < bins {
                true => n / bins + usize::from(bin < n % bins),
                false => 0,
            };
            // Per model: the bin that fills up, its free places, its gap, and the sum of the others.
            let mut sides = [(0, size(0), 0.0f64, 0.0f64); 2];
            for &(p, start, end) in ranked.runs.iter().rev() {
                let counts = ranked.run_counts(start, end, times, swapped);
                for ((bin, free, gap, sum), [count, right]) in sides.iter_mut().zip(counts) {
                    let mut left = count as usize;
                    if left == 0 {
                        continue;
                    }
                    let err_gap = p - f64::from(right) / f64::from(count);
                    while left > 0 && *free > 0 {
                        let taken = left.min(*free);
                        *gap += taken as f64 * err_gap;
                        *free -= taken;
                        left -= taken;
                        if *free == 0 {
                            *sum += gap.abs();
                            (*bin, *gap) = (*bin + 1, 0.0);
                            *free = size(*bin);
                        }
                    }
                }
            }
            Some(sides.map(|(.., sum)| sum / n as f64))
        })
    }

    /// The area under the risk-coverage curve, or with `excess`, its distance from the area of a
    /// perfect ranking of the same answers, using pre-grouped runs and `O(1)` harmonic sums.
    fn aurc_from_runs(
        &self,
        salt: u64,
        ranked: &RankedRuns,
        excess: bool,
    ) -> Option<MetricDeltaCi> {
        let carriers = ranked.carriers();
        self.compare(salt, false, carriers, |times, swapped| {
            // Per model: the answers so far, the wrong ones, and the sum of the risks.
            let mut sides = [(0u32, 0.0f64, 0.0f64); 2];
            for &(_, start, end) in &ranked.runs {
                let counts = ranked.run_counts(start, end, times, swapped);
                for ((n, wrong, risks), [count, right]) in sides.iter_mut().zip(counts) {
                    if count == 0 {
                        continue;
                    }
                    if count == 1 {
                        *n += 1;
                        *wrong += f64::from(1 - right);
                        *risks += *wrong / f64::from(*n);
                    } else {
                        // Answers with the same probability share their risk:
                        // sum_{j=1..=c} (w0 + j * s) / (n0 + j)
                        //   = c * s + (w0 - n0 * s) * (H_{n0 + c} - H_{n0}).
                        let n0 = *n as usize;
                        let n1 = n0 + count as usize;
                        let c_f = f64::from(count);
                        let share = f64::from(count - right) / c_f;
                        let h_diff = harmonic_diff(&ranked.harmonic, n0, n1);
                        *risks += c_f * share + (*wrong - (n0 as f64) * share) * h_diff;
                        *wrong += c_f * share;
                        *n = n1 as u32;
                    }
                }
            }
            let area = |(n, wrong, risks): (u32, f64, f64)| {
                if !excess {
                    return risks / f64::from(n);
                }
                let right = n - wrong.round() as u32;
                let perfect = f64::from(n - right)
                    - f64::from(right)
                        * harmonic_diff(&ranked.harmonic, right as usize, n as usize);
                ((risks - perfect) / f64::from(n)).max(0.0)
            };
            (sides[0].0 > 0).then(|| sides.map(area))
        })
    }

    /// Both models' answers in one compact pre-grouped list, highest probability first, so no
    /// resample sorts or compares floats.
    fn ranked_runs<'p>(
        &self,
        pairs: impl Iterator<Item = &'p Pair<'a>>,
        by: fn(&Judged) -> f64,
        with_harmonic: bool,
    ) -> RankedRuns
    where
        'a: 'p,
    {
        assert!(
            self.units < (1 << 30),
            "paired evaluation supports fewer than 2^30 units"
        );
        let mut raw: Vec<(f64, u32)> = Vec::new();
        let mut per_unit_count = vec![0u32; self.units];
        let mut n_per_side = 0usize;
        for pair in pairs {
            let unit = self.unit_of[pair.base.row];
            per_unit_count[unit] += 1;
            n_per_side += 1;
            for (side, a) in pair.sides().into_iter().enumerate() {
                let packed =
                    (unit as u32) | ((side as u32) << 30) | (u32::from(a.judged.correct) << 31);
                raw.push((by(&a.judged), packed));
            }
        }
        raw.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut entries = Vec::with_capacity(raw.len());
        let mut runs = Vec::new();
        let mut i = 0;
        while i < raw.len() {
            let prob = raw[i].0;
            let start = i as u32;
            entries.push(raw[i].1);
            i += 1;
            while i < raw.len() && raw[i].0 == prob {
                entries.push(raw[i].1);
                i += 1;
            }
            runs.push((prob, start, i as u32));
        }
        let harmonic = if with_harmonic {
            let cap = n_per_side.saturating_add(1024);
            let mut h = Vec::with_capacity(cap + 1);
            h.push(0.0);
            let mut acc = 0.0f64;
            for k in 1..=cap {
                acc += 1.0 / k as f64;
                h.push(acc);
            }
            h
        } else {
            Vec::new()
        };
        RankedRuns {
            entries,
            runs,
            per_unit_count,
            harmonic,
        }
    }

    /// F1 averaged over the labels that occur, or weighted by how often they do, and then over the
    /// questions. `counts` come from [`Self::label_counts`], and `questions` holds the label range
    /// of each question.
    fn label_f1(
        &self,
        salt: u64,
        counts: &GroupedLabelCounts,
        questions: &[Range<usize>],
        weighted: bool,
    ) -> Option<MetricDeltaCi> {
        let end = questions.iter().map(|labels| labels.end).max()?;
        // Each question weighs the same in the mean, so the mean is as uncertain as the question
        // with the fewest units.
        let units = |labels: &Range<usize>| -> HashSet<usize> {
            let mut set = HashSet::new();
            for l in labels.clone() {
                if let Some(entries) = counts.by_label.get(l) {
                    set.extend(entries.iter().map(|&(u, _)| u as usize));
                }
            }
            set
        };
        let units = questions.iter().map(units).filter(|u| !u.is_empty());
        let carriers = units.min_by_key(HashSet::len)?.into_iter();
        self.compare(salt, true, carriers, |times, swapped| {
            let mut total = vec![[[0u32; 3]; 2]; end];
            for (label, entries) in counts.by_label.iter().enumerate().take(end) {
                let dst = &mut total[label];
                for &(unit, sides) in entries {
                    let u = unit as usize;
                    let t = times[u];
                    if t == 0 {
                        continue;
                    }
                    let swap = usize::from(swapped[u]);
                    for (side, c) in sides.iter().enumerate() {
                        let d = &mut dst[side ^ swap];
                        d[0] += t * c[0];
                        d[1] += t * c[1];
                        d[2] += t * c[2];
                    }
                }
            }
            let (mut n, mut sum) = (0, [0.0; 2]);
            for labels in questions {
                let (mut weights, mut f1s) = (0, [0.0; 2]);
                for sides in &total[labels.clone()] {
                    // Both models have the same gold labels.
                    let support = sides[0][0];
                    let weight = if weighted { support } else { support.min(1) };
                    weights += weight;
                    for (sum, counts) in f1s.iter_mut().zip(sides) {
                        *sum += f64::from(weight) * f1(*counts).unwrap_or(0.0);
                    }
                }
                if weights > 0 {
                    n += 1;
                    for (sum, f1s) in sum.iter_mut().zip(f1s) {
                        *sum += f1s / f64::from(weights);
                    }
                }
            }
            (n > 0).then(|| sum.map(|sum| sum / f64::from(n)))
        })
    }

    /// F1 over all the label decisions in `counts`.
    fn micro_f1(&self, salt: u64, counts: &GroupedLabelCounts) -> Option<MetricDeltaCi> {
        let carriers = counts
            .by_label
            .iter()
            .flat_map(|entries| entries.iter().map(|&(u, _)| u as usize));
        self.compare(salt, true, carriers, |times, swapped| {
            let mut total = [[0u32; 3]; 2];
            for entries in &counts.by_label {
                for &(unit, sides) in entries {
                    let u = unit as usize;
                    let t = times[u];
                    if t == 0 {
                        continue;
                    }
                    let swap = usize::from(swapped[u]);
                    for (side, c) in sides.iter().enumerate() {
                        let d = &mut total[side ^ swap];
                        d[0] += t * c[0];
                        d[1] += t * c[1];
                        d[2] += t * c[2];
                    }
                }
            }
            Some([f1(total[0])?, f1(total[1])?])
        })
    }

    /// How often each label occurs in each unit of `pairs`, grouped by global label index.
    fn label_counts<'p>(
        &self,
        pairs: impl Iterator<Item = &'p Pair<'a>>,
        labels: &BTreeMap<&str, Range<usize>>,
        total_labels: usize,
    ) -> GroupedLabelCounts
    where
        'a: 'p,
    {
        let mut maps: Vec<HashMap<u32, [[u32; 3]; 2]>> =
            (0..total_labels).map(|_| HashMap::new()).collect();
        for pair in pairs {
            let first = labels[pair.base.question_id].start;
            let unit = self.unit_of[pair.base.row] as u32;
            for (side, a) in pair.sides().into_iter().enumerate() {
                let (gold, predicted) = (&a.judged.gold, &a.judged.predicted);
                for &label in gold {
                    maps[first + label].entry(unit).or_default()[side][0] += 1;
                }
                for &label in predicted {
                    maps[first + label].entry(unit).or_default()[side][1] += 1;
                }
                for &label in gold.iter().filter(|label| predicted.contains(label)) {
                    maps[first + label].entry(unit).or_default()[side][2] += 1;
                }
            }
        }
        let by_label = maps
            .into_iter()
            .map(|m| m.into_iter().collect::<Vec<_>>())
            .collect();
        GroupedLabelCounts { by_label }
    }
}

/// The pairs that ECE and ACE cover.
fn with_calibration<'p, 'a: 'p>(pairs: &'p [&'p Pair<'a>]) -> impl Iterator<Item = &'p Pair<'a>> {
    let covered = |p: &&Pair| p.sides().iter().all(|a| a.judged.has_calibration());
    pairs.iter().copied().filter(covered)
}

#[inline]
fn harmonic_diff(table: &[f64], lo: usize, hi: usize) -> f64 {
    if hi < table.len() {
        table[hi] - table[lo]
    } else {
        (lo + 1..=hi).map(|k| 1.0 / k as f64).sum()
    }
}

struct RankedRuns {
    /// Bit 31 = correct, bit 30 = side (`0` base, `1` cand), bits `0..30` = unit index.
    entries: Vec<u32>,
    /// Equal-probability runs `(probability, start, end)` in descending probability order.
    runs: Vec<(f64, u32, u32)>,
    /// Answers per unit on one side, so ACE computes `n` in `O(units)` instead of scanning `2N`.
    per_unit_count: Vec<u32>,
    /// Precomputed `H_k = sum_{i=1..=k} 1/i` for `O(1)` tied-run and excess-AURC sums.
    harmonic: Vec<f64>,
}

impl RankedRuns {
    fn carriers(&self) -> impl Iterator<Item = usize> + '_ {
        self.per_unit_count
            .iter()
            .enumerate()
            .filter_map(|(u, &c)| (c > 0).then_some(u))
    }

    #[inline]
    fn run_counts(&self, start: u32, end: u32, times: &[u32], swapped: &[bool]) -> [[u32; 2]; 2] {
        let mut counts = [[0u32; 2]; 2];
        for &entry in &self.entries[start as usize..end as usize] {
            let unit = (entry & 0x3FFF_FFFF) as usize;
            let t = times[unit];
            let side = ((entry >> 30) & 1) as usize ^ usize::from(swapped[unit]);
            counts[side][0] += t;
            counts[side][1] += t & 0u32.wrapping_sub(entry >> 31);
        }
        counts
    }
}

/// Per-label `(unit, [[gold, predicted, matching]; 2])` counts.
struct GroupedLabelCounts {
    by_label: Vec<Vec<(u32, [[u32; 3]; 2])>>,
}

/// `None` without a gold or a predicted label.
fn f1([gold, predicted, matching]: [u32; 3]) -> Option<f64> {
    let labels = gold + predicted;
    (labels > 0).then(|| f64::from(2 * matching) / f64::from(labels))
}

/// Ranked probability score of a `score` answer against the label's level: the mean squared error
/// of the cumulative level probabilities, 0 to 1.
fn ranked_probability_score(answer: &JudgedAnswer) -> Option<f64> {
    answer.judged.score_error?;
    let gold = answer.judged.gold[0];
    let cuts = answer.answer.probabilities.len().saturating_sub(1);
    let (mut cumulative, mut sum) = (0.0, 0.0);
    for level in 0..cuts {
        cumulative += answer.answer.probabilities.get(&level.to_string())?;
        sum += (cumulative - f64::from(gold <= level)).powi(2);
    }
    Some(sum / cuts.max(1) as f64)
}

// ============================================================================
// The Comparison Of Two Models
// ============================================================================

/// Compare the candidate's answers with the base's under one regime. `fits` are the two models'
/// fits when the answers are the calibrated ones.
fn evaluate_paired_decisions(
    regime: &str,
    config: &PairedExperimentConfig,
    [base, cand]: [&Predictions; 2],
    fits: Option<[&FittedPostHocCalibration; 2]>,
    items: &[DataItem],
) -> Result<PairedComparisonSummary> {
    base.ensure_comparable(cand)?;
    let judges = base.judges();
    let (base_judged, invalid_labels) = base.judged()?;
    let (cand_judged, _) = cand.judged()?;
    let deferral = fits.map(|fits| {
        let samples = [
            defer_samples(base, &base_judged),
            defer_samples(cand, &cand_judged),
        ];
        (fits, samples)
    });
    let mut cand_judged: HashMap<(usize, &str), JudgedAnswer> = cand_judged
        .into_iter()
        .map(|a| ((a.row, a.question_id), a))
        .collect();
    let pairs: Vec<Pair> = base_judged
        .into_iter()
        .filter_map(|base| {
            let cand = cand_judged.remove(&(base.row, base.question_id))?;
            Some(Pair { base, cand })
        })
        .collect();
    if pairs.is_empty() {
        let why = label_warning(&invalid_labels).map_or(String::new(), |w| format!(": {w}"));
        bail!("No labeled ground-truth decisions matched between test dataset and schema{why}");
    }
    let all: Vec<&Pair> = pairs.iter().collect();

    let mut unit_ids: HashMap<&str, usize> = HashMap::new();
    let unit_of: Vec<usize> = base
        .rows
        .iter()
        .map(|row| {
            let next = unit_ids.len();
            *unit_ids.entry(&row.cluster).or_insert(next)
        })
        .collect();
    let resampler = Resampler::new(config, unit_of, unit_ids.len());

    let mut total_labels = 0;
    let labels: BTreeMap<&str, Range<usize>> = judges
        .iter()
        .map(|(qid, judge)| {
            let start = total_labels;
            total_labels += judge.labels().len();
            (*qid, start..total_labels)
        })
        .collect();
    let label_counts = |pairs: &[&Pair]| {
        let sets = pairs.iter().copied().filter(|p| p.is_set());
        (
            resampler.label_counts(pairs.iter().copied(), &labels, total_labels),
            resampler.label_counts(sets, &labels, total_labels),
        )
    };
    let every_question: Vec<Range<usize>> = labels.values().cloned().collect();

    let correct = |a: &JudgedAnswer| Some(f64::from(a.judged.correct));
    let nll = |a: &JudgedAnswer| a.judged.nll;
    let brier = |a: &JudgedAnswer| a.judged.brier;
    let score_error = |a: &JudgedAnswer| a.judged.score_error;
    let covers_all = "this metric covers every pair, and there is one";

    // Compute per-question reports and overall metrics in parallel across cores.
    let judge_list: Vec<(&str, &QuestionJudge)> =
        judges.iter().map(|(&qid, judge)| (qid, judge)).collect();
    let (question_entries, overall_metrics) = rayon::join(
        || {
            judge_list
                .par_iter()
                .enumerate()
                .filter_map(|(q_idx, &(qid, judge))| {
                    let q_pairs: Vec<&Pair> =
                        pairs.iter().filter(|p| p.base.question_id == qid).collect();
                    if q_pairs.is_empty() {
                        return None;
                    }
                    let salt = 0x1000 + (q_idx as u64) * 0x100;
                    let (counts, set_counts) = label_counts(&q_pairs);
                    let own = std::slice::from_ref(&labels[qid]);
                    let one_label = judge.qtype() == QuestionType::Choice
                        && !q_pairs.iter().any(|p| p.is_set());
                    let (
                        (q_acc, q_nll, q_brier, q_ece),
                        (q_mf1, q_wf1, q_mlf1, q_mae, q_rps, q_labels),
                    ) = rayon::join(
                        || {
                            let (a, b) = rayon::join(
                                || {
                                    rayon::join(
                                        || {
                                            resampler
                                                .mean_of(salt + 1, true, &q_pairs, correct)
                                                .expect(covers_all)
                                        },
                                        || resampler.mean_of(salt + 2, false, &q_pairs, nll),
                                    )
                                },
                                || {
                                    rayon::join(
                                        || resampler.mean_of(salt + 3, false, &q_pairs, brier),
                                        || resampler.ece(salt + 4, &q_pairs),
                                    )
                                },
                            );
                            (a.0, a.1, b.0, b.1)
                        },
                        || {
                            let (f1s, rest) = rayon::join(
                                || {
                                    let (m, w) = rayon::join(
                                        || resampler.label_f1(salt + 7, &counts, own, false),
                                        || resampler.label_f1(salt + 8, &counts, own, true),
                                    );
                                    let ml = resampler.micro_f1(salt + 9, &set_counts);
                                    (m, w, ml)
                                },
                                || {
                                    let (sc, lbls) = rayon::join(
                                        || {
                                            rayon::join(
                                                || {
                                                    resampler.mean_of(
                                                        salt + 5,
                                                        false,
                                                        &q_pairs,
                                                        score_error,
                                                    )
                                                },
                                                || {
                                                    resampler.mean_of(
                                                        salt + 6,
                                                        false,
                                                        &q_pairs,
                                                        ranked_probability_score,
                                                    )
                                                },
                                            )
                                        },
                                        || match one_label {
                                            true => label_deltas(
                                                &resampler,
                                                judge,
                                                &own[0],
                                                &counts,
                                                &q_pairs,
                                                salt + 20,
                                            ),
                                            false => Vec::new(),
                                        },
                                    );
                                    (sc.0, sc.1, lbls)
                                },
                            );
                            (f1s.0, f1s.1, f1s.2, rest.0, rest.1, rest.2)
                        },
                    );
                    let report = QuestionPairedReport {
                        question_id: qid.to_string(),
                        question_type: match judge.qtype() {
                            QuestionType::Choice => "choice",
                            QuestionType::Score => "score",
                            QuestionType::Noul => "noul",
                        }
                        .to_string(),
                        evaluated_samples: q_pairs.len(),
                        accuracy: q_acc,
                        nll: q_nll,
                        brier: q_brier,
                        ece: q_ece,
                        macro_f1: q_mf1,
                        weighted_f1: q_wf1,
                        multi_label_f1: q_mlf1,
                        score_mae: q_mae,
                        score_rps: q_rps,
                        p_perm_nll_holm: None,
                        mcnemar: mcnemar(&q_pairs),
                        labels: q_labels,
                        top_transitions: flip_transitions(judge, &q_pairs, 8),
                    };
                    Some((qid.to_string(), report))
                })
                .collect::<Vec<_>>()
        },
        || {
            let (counts, set_counts) = label_counts(&all);
            let aurc_runs = resampler.ranked_runs(all.iter().copied(), |j| j.top_probability, true);
            let (basic, ranked_and_f1) = rayon::join(
                || {
                    let (a, b) = rayon::join(
                        || {
                            rayon::join(
                                || {
                                    resampler
                                        .mean_of(0x0101, true, &all, correct)
                                        .expect(covers_all)
                                },
                                || resampler.mean_of(0x0102, false, &all, nll),
                            )
                        },
                        || {
                            rayon::join(
                                || resampler.mean_of(0x0103, false, &all, brier),
                                || {
                                    rayon::join(
                                        || resampler.mean_of(0x0104, false, &all, score_error),
                                        || {
                                            resampler.mean_of(
                                                0x0105,
                                                false,
                                                &all,
                                                ranked_probability_score,
                                            )
                                        },
                                    )
                                },
                            )
                        },
                    );
                    (a.0, a.1, b.0, b.1.0, b.1.1)
                },
                || {
                    let (cal_and_aurc, f1s) = rayon::join(
                        || {
                            let (ec, au) = rayon::join(
                                || {
                                    rayon::join(
                                        || resampler.ece(0x0201, &all),
                                        || resampler.ace(0x0202, &all),
                                    )
                                },
                                || {
                                    rayon::join(
                                        || {
                                            resampler
                                                .aurc_from_runs(0x0203, &aurc_runs, false)
                                                .expect(covers_all)
                                        },
                                        || {
                                            resampler
                                                .aurc_from_runs(0x0204, &aurc_runs, true)
                                                .expect(covers_all)
                                        },
                                    )
                                },
                            );
                            (ec.0, ec.1, au.0, au.1)
                        },
                        || {
                            let (m, w) = rayon::join(
                                || resampler.label_f1(0x0301, &counts, &every_question, false),
                                || resampler.label_f1(0x0302, &counts, &every_question, true),
                            );
                            let ml = resampler.micro_f1(0x0303, &set_counts);
                            (m, w, ml)
                        },
                    );
                    (cal_and_aurc, f1s)
                },
            );
            (basic, ranked_and_f1)
        },
    );
    let mut questions: BTreeMap<String, QuestionPairedReport> =
        question_entries.into_iter().collect();
    // Holm-Bonferroni step-down multiplicity correction across questions
    let p_mid: Vec<f64> = questions.values().map(|q| q.mcnemar.p_mid).collect();
    for (question, p) in questions.values_mut().zip(holm_bonferroni(&p_mid)) {
        question.mcnemar.p_mid_holm = Some(p);
    }
    let with_nll = |q: &&mut QuestionPairedReport| q.nll.is_some();
    let p_nll: Vec<f64> = questions
        .values()
        .filter_map(|q| Some(q.nll.as_ref()?.p_perm))
        .collect();
    let measured = questions.values_mut().filter(with_nll);
    for (question, p) in measured.zip(holm_bonferroni(&p_nll)) {
        question.p_perm_nll_holm = Some(p);
    }

    let mut right_items: BTreeMap<usize, (bool, bool)> = BTreeMap::new();
    for p in &pairs {
        let (base, cand) = right_items.entry(p.base.row).or_insert((true, true));
        *base &= p.base.judged.correct;
        *cand &= p.cand.judged.correct;
    }

    let mut regressions: Vec<&Pair> = pairs
        .iter()
        .filter(|p| p.base.judged.correct && !p.cand.judged.correct)
        .collect();
    regressions.sort_by(|a, b| {
        let probability = |p: &Pair| p.cand.judged.confidence;
        let id = |p: &Pair| &base.rows[p.base.row].id;
        probability(b)
            .total_cmp(&probability(a))
            .then_with(|| a.base.question_id.cmp(b.base.question_id))
            .then_with(|| id(a).cmp(id(b)))
    });
    let mut fixes: Vec<&Pair> = pairs
        .iter()
        .filter(|p| !p.base.judged.correct && p.cand.judged.correct)
        .collect();
    fixes.sort_by(|a, b| {
        let probability = |p: &Pair| p.cand.judged.confidence;
        let id = |p: &Pair| &base.rows[p.base.row].id;
        probability(b)
            .total_cmp(&probability(a))
            .then_with(|| a.base.question_id.cmp(b.base.question_id))
            .then_with(|| id(a).cmp(id(b)))
    });

    let changed_answers_total = regressions.len() + fixes.len();
    let changed_answers = collect_changed_answers(&regressions, &fixes, base, &judges, items);
    let curves = compute_paired_curves(&all);

    regressions.truncate(config.top_regressions);

    let temperatures = |side: usize| {
        fits.map(|fits| fits[side].bucket_temperatures.clone())
            .unwrap_or_default()
    };
    let (
        (accuracy, nll_m, brier_m, score_mae, score_rps),
        ((ece, ace, aurc, e_aurc), (macro_f1, weighted_f1, multi_label_f1)),
    ) = overall_metrics;
    Ok(PairedComparisonSummary {
        regime: regime.to_string(),
        total_items: base.rows.len(),
        total_groups: resampler.units,
        evaluated_units: accuracy.units,
        total_decisions: pairs.len(),
        accuracy,
        nll: nll_m,
        brier: brier_m,
        ece,
        ace,
        aurc,
        e_aurc,
        macro_f1,
        weighted_f1,
        multi_label_f1,
        score_mae,
        score_rps,
        overall_mcnemar: mcnemar(&all),
        item_exact_match_mcnemar: compute_mcnemar_over_records(right_items.into_values()),
        selective_risk: deferral
            .and_then(|(fits, samples)| selective_risk(&resampler, fits, samples, &judges, &pairs)),
        questions,
        slices: match &config.slice_by {
            Some(by) => slice_rows(base, by, &pairs),
            None => Vec::new(),
        },
        top_regressions: regressions
            .into_iter()
            .map(|p| {
                let judge = &judges[p.base.question_id];
                let item = items.get(p.base.row);
                RegressionCase {
                    item_id: base.rows[p.base.row].id.clone(),
                    question_id: p.base.question_id.to_string(),
                    snippet: item.map(|i| i.preview_text(64)).unwrap_or_default(),
                    truth: label_names(judge, &p.base.judged.gold),
                    base_pred: label_names(judge, &p.base.judged.predicted),
                    base_prob: round4(p.base.judged.confidence),
                    candidate_pred: label_names(judge, &p.cand.judged.predicted),
                    candidate_prob: round4(p.cand.judged.confidence),
                }
            })
            .collect(),
        invalid_labels,
        base_fitted_temperatures: temperatures(0),
        candidate_fitted_temperatures: temperatures(1),
        changed_answers,
        changed_answers_total,
        curves,
    })
}

/// Extracts human-readable item text for HTML example rows, unwrapping `{"text": "..."}` cleanly.
fn changed_item_text(item: &DataItem) -> String {
    let raw = item
        .state
        .as_object()
        .and_then(|map| map.get("text"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty());
    let text = match raw {
        Some(s) => s.to_string(),
        None => item.state_text().into_owned(),
    };
    let mut iter = text.chars();
    let head: String = iter.by_ref().take(MAX_CHANGED_TEXT_CHARS).collect();
    if iter.next().is_some() {
        let trimmed = head.trim_end().trim_end_matches(['.', '…']);
        format!("{trimmed}…")
    } else {
        head
    }
}

/// Captures up to [`MAX_HTML_CHANGED_ANSWERS`] changed answers (`broken` first, then `fixed`).
///
/// Only touches user item text for the capped rows so 100k-row comparisons add negligible overhead.
fn collect_changed_answers(
    broken: &[&Pair],
    fixed: &[&Pair],
    base: &Predictions,
    judges: &BTreeMap<&str, QuestionJudge>,
    items: &[DataItem],
) -> Vec<ChangedAnswer> {
    let total = broken.len() + fixed.len();
    if total == 0 {
        return Vec::new();
    }
    let (take_broken, take_fixed) = if total <= MAX_HTML_CHANGED_ANSWERS {
        (broken.len(), fixed.len())
    } else if fixed.is_empty() {
        (MAX_HTML_CHANGED_ANSWERS, 0)
    } else if broken.len() <= MAX_HTML_CHANGED_ANSWERS.saturating_sub(100) {
        (broken.len(), MAX_HTML_CHANGED_ANSWERS - broken.len())
    } else {
        let f = fixed.len().min(100);
        (MAX_HTML_CHANGED_ANSWERS - f, f)
    };

    let mut by_id: Option<HashMap<&str, &DataItem>> = None;
    let mut make_row = |p: &Pair, is_broken: bool| {
        let judge = &judges[p.base.question_id];
        let row_id = &base.rows[p.base.row].id;
        let item = items
            .get(p.base.row)
            .filter(|it| it.id == *row_id)
            .or_else(|| {
                let map = by_id
                    .get_or_insert_with(|| items.iter().map(|it| (it.id.as_str(), it)).collect());
                map.get(row_id.as_str()).copied()
            });
        ChangedAnswer {
            item_id: row_id.clone(),
            question_id: p.base.question_id.to_string(),
            text: item.map(changed_item_text).unwrap_or_default(),
            truth: label_names(judge, &p.base.judged.gold),
            base_pred: label_names(judge, &p.base.judged.predicted),
            base_prob: round4(p.base.judged.confidence),
            candidate_pred: label_names(judge, &p.cand.judged.predicted),
            candidate_prob: round4(p.cand.judged.confidence),
            broken: is_broken,
        }
    };

    let mut out = Vec::with_capacity(take_broken + take_fixed);
    for p in broken.iter().take(take_broken) {
        out.push(make_row(p, true));
    }
    for p in fixed.iter().take(take_fixed) {
        out.push(make_row(p, false));
    }
    out
}

/// Computes paired equal-width reliability bins and decile selective-accuracy curves for HTML.
fn compute_paired_curves(all: &[&Pair]) -> PairedCurves {
    let reliability_for = |side: usize| -> Vec<(f64, f64, usize)> {
        let mut sums = [(0.0f64, 0.0f64, 0usize); BINS];
        for p in with_calibration(all) {
            let a = p.sides()[side];
            let conf = a.judged.confidence;
            if !conf.is_finite() {
                continue;
            }
            let bin = (1..BINS)
                .filter(|b| conf >= *b as f64 / BINS as f64)
                .count();
            sums[bin].0 += conf;
            sums[bin].1 += f64::from(a.judged.correct);
            sums[bin].2 += 1;
        }
        sums.into_iter()
            .filter(|(_, _, n)| *n > 0)
            .map(|(c, ok, n)| (round4(c / n as f64), round4(ok / n as f64), n))
            .collect()
    };

    let coverage_for = |side: usize| -> Vec<(f64, f64, usize)> {
        let mut ranked: Vec<(f64, f64)> = all
            .iter()
            .filter_map(|p| {
                let a = p.sides()[side];
                (a.answer.abstained != Some(true) && a.judged.top_probability.is_finite())
                    .then_some((a.judged.top_probability, f64::from(a.judged.correct)))
            })
            .collect();
        if ranked.is_empty() {
            return Vec::new();
        }
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
        for tied in ranked.chunk_by_mut(|a, b| a.0 == b.0) {
            let share = tied.iter().map(|t| t.1).sum::<f64>() / tied.len() as f64;
            tied.iter_mut().for_each(|t| t.1 = share);
        }
        let mut prefix_ok = Vec::with_capacity(ranked.len());
        let mut acc = 0.0;
        for &(_, ok) in &ranked {
            acc += ok;
            prefix_ok.push(acc);
        }
        let n = ranked.len();
        let mut out = Vec::with_capacity(10);
        let mut last_count = 0usize;
        for tenth in 1..=10usize {
            let count = (tenth * n).div_ceil(10).min(n);
            if count == 0 || count == last_count {
                continue;
            }
            last_count = count;
            let cov = round4(count as f64 / n as f64);
            let accuracy = round4(prefix_ok[count - 1] / count as f64);
            out.push((cov, accuracy, count));
        }
        out
    };

    PairedCurves {
        base_reliability: reliability_for(0),
        candidate_reliability: reliability_for(1),
        base_risk_coverage: coverage_for(0),
        candidate_risk_coverage: coverage_for(1),
    }
}

/// The labels at these indices, a set with `;` between them.
fn label_names(judge: &QuestionJudge, labels: &[usize]) -> String {
    let names: Vec<&str> = labels.iter().map(|&i| judge.labels()[i].as_str()).collect();
    names.join(";")
}

fn mcnemar(pairs: &[&Pair]) -> McNemarStats {
    let right = |p: &&Pair| (p.base.judged.correct, p.cand.judged.correct);
    compute_mcnemar_over_records(pairs.iter().map(right))
}

/// Conformal sets of the questions with one true label, and deferral, on the test items with the
/// quantiles and thresholds in `fits`. `samples` are each model's [`defer_samples`].
fn selective_risk(
    resampler: &Resampler,
    fits: [&FittedPostHocCalibration; 2],
    samples: [Vec<Option<(f64, bool)>>; 2],
    judges: &BTreeMap<&str, QuestionJudge>,
    pairs: &[Pair],
) -> Option<SelectiveRiskSummary> {
    let config = resampler.config;
    // Row, and per model the size of the set and whether it has the label.
    let sets: Vec<(usize, [(usize, bool); 2])> = pairs
        .iter()
        .filter(|p| !p.is_set())
        .filter_map(|p| {
            let judge = &judges[p.base.question_id];
            let set = |fit: &FittedPostHocCalibration, a: &JudgedAnswer| {
                let quantile = *fit.conformal_quantiles.get(a.question_id)?;
                let set = prediction_set(&ranked_options(judge.labels(), a.answer), quantile);
                Some((set.len(), set.contains(&a.judged.gold[0])))
            };
            let sides = [set(fits[0], &p.base)?, set(fits[1], &p.cand)?];
            Some((p.base.row, sides))
        })
        .collect();
    let of = |value: fn((usize, bool)) -> f64| {
        sets.iter()
            .map(move |(row, sides)| (*row, sides.map(value)))
    };
    let share = |part: usize, whole: usize| (whole > 0).then(|| round4(part as f64 / whole as f64));
    let coverage = |side: usize| {
        let covered = sets.iter().filter(|(_, sides)| sides[side].1).count();
        share(covered, sets.len())
    };
    let mean_quantile = |side: usize| {
        let quantiles = &fits[side].conformal_quantiles;
        let sum: f64 = quantiles.values().sum();
        (!quantiles.is_empty()).then(|| round4(sum / quantiles.len() as f64))
    };

    let is_kept = |side: usize, risk: f64| fits[side].defer_threshold.is_some_and(|t| risk <= t);
    let rows = samples[0].iter().zip(&samples[1]).enumerate();
    let kept = rows.filter_map(|(row, (base, cand))| {
        let kept = [is_kept(0, (*base)?.0), is_kept(1, (*cand)?.0)];
        Some((row, kept.map(f64::from)))
    });
    let defer_coverage = resampler.mean(0x0403, true, kept)?;
    let kept_accuracy = |side: usize| {
        let kept = samples[side]
            .iter()
            .flatten()
            .filter(|s| is_kept(side, s.0));
        share(kept.clone().filter(|s| s.1).count(), kept.count())
    };
    let cost = |coverage: f64| round4((1.0 - coverage) * 1000.0 * config.system2_cost);
    Some(SelectiveRiskSummary {
        alpha: config.alpha,
        base_conformal_q_hat: mean_quantile(0),
        candidate_conformal_q_hat: mean_quantile(1),
        base_conformal_coverage: coverage(0),
        candidate_conformal_coverage: coverage(1),
        conformal_set_size: resampler.mean(0x0401, false, of(|(size, _)| size as f64)),
        conformal_singleton_rate: resampler.mean(0x0402, true, of(|(n, _)| f64::from(n == 1))),
        target_accuracy: config.target_accuracy,
        base_defer_threshold: fits[0].defer_threshold,
        candidate_defer_threshold: fits[1].defer_threshold,
        base_defer_kept_accuracy: kept_accuracy(0),
        candidate_defer_kept_accuracy: kept_accuracy(1),
        base_defer_cost_per_1000: cost(defer_coverage.base),
        candidate_defer_cost_per_1000: cost(defer_coverage.candidate),
        defer_coverage,
    })
}

/// The accuracy and the NLL of each slice (`--slice-by`).
fn slice_rows(base: &Predictions, by: &SliceBy, pairs: &[Pair]) -> Vec<PairedSliceRow> {
    let mut by_slice: BTreeMap<&str, Vec<&Pair>> = BTreeMap::new();
    for p in pairs {
        let slice = base.rows[p.base.row].slice(by);
        by_slice.entry(slice).or_default().push(p);
    }
    by_slice
        .into_iter()
        .map(|(slice, pairs)| {
            let flips = mcnemar(&pairs);
            let share = |right: usize| right as f64 / pairs.len() as f64;
            let base_accuracy = share(flips.n11_both_correct + flips.n10_broken);
            let candidate_accuracy = share(flips.n11_both_correct + flips.n01_fixed);
            let nll: Vec<[f64; 2]> = pairs
                .iter()
                .filter_map(|p| p.both(|a| a.judged.nll))
                .collect();
            let mean_nll = |side: usize| {
                let sum: f64 = nll.iter().map(|sides| sides[side]).sum();
                (!nll.is_empty()).then_some(sum / nll.len() as f64)
            };
            let (base_nll, candidate_nll) = (mean_nll(0), mean_nll(1));
            PairedSliceRow {
                slice: slice.to_string(),
                samples: pairs.len(),
                base_accuracy: round4(base_accuracy),
                candidate_accuracy: round4(candidate_accuracy),
                delta_accuracy: round4(candidate_accuracy - base_accuracy),
                base_nll: base_nll.map(round4),
                candidate_nll: candidate_nll.map(round4),
                delta_nll: base_nll.zip(candidate_nll).map(|(b, c)| round4(c - b)),
                fixed: flips.n01_fixed,
                broken: flips.n10_broken,
            }
        })
        .collect()
}

pub(crate) fn compute_mcnemar_over_records(
    iter: impl Iterator<Item = (bool, bool)>,
) -> McNemarStats {
    let (mut n11, mut n10, mut n01, mut n00) = (0usize, 0usize, 0usize, 0usize);
    for (b_ok, c_ok) in iter {
        match (b_ok, c_ok) {
            (true, true) => n11 += 1,
            (true, false) => n10 += 1,
            (false, true) => n01 += 1,
            (false, false) => n00 += 1,
        }
    }
    mcnemar_test(n11, n10, n01, n00)
}

/// The F1 of each label of a one-label `Choice` question that the data or a model gives. `labels`
/// is the question's range in `counts`.
fn label_deltas(
    resampler: &Resampler,
    judge: &QuestionJudge,
    labels: &Range<usize>,
    counts: &GroupedLabelCounts,
    pairs: &[&Pair],
    salt: u64,
) -> Vec<LabelDeltaRow> {
    let config = resampler.config;
    let once = vec![1u32; resampler.units];
    let unswapped = vec![false; resampler.units];
    let mut fixed_by_label = vec![0usize; judge.labels().len()];
    let mut broken_by_label = vec![0usize; judge.labels().len()];
    for p in pairs {
        if let [gold] = p.base.judged.gold.as_slice()
            && *gold < fixed_by_label.len()
        {
            match (p.base.judged.correct, p.cand.judged.correct) {
                (false, true) => fixed_by_label[*gold] += 1,
                (true, false) => broken_by_label[*gold] += 1,
                _ => {}
            }
        }
    }
    judge
        .labels()
        .par_iter()
        .enumerate()
        .filter_map(|(i, label)| {
            let own = counts
                .by_label
                .get(labels.start + i)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let totals = |times: &[u32], swapped: &[bool]| {
                let mut total = [[0u32; 3]; 2];
                for &(unit, sides) in own {
                    let u = unit as usize;
                    let t = times[u];
                    if t == 0 {
                        continue;
                    }
                    let swap = usize::from(swapped[u]);
                    for (side, c) in sides.iter().enumerate() {
                        let d = &mut total[side ^ swap];
                        d[0] += t * c[0];
                        d[1] += t * c[1];
                        d[2] += t * c[2];
                    }
                }
                total
            };
            // A model that never gives a label that occurs has an F1 of 0 for it.
            let f1s = |times: &[u32], swapped: &[bool]| match totals(times, swapped).map(f1) {
                [None, None] => None,
                sides => Some(sides.map(|f1| f1.unwrap_or(0.0))),
            };
            let [base, cand] = f1s(&once, &unswapped)?;
            let interval = resampler.interval(
                config.seed ^ salt ^ (i as u64),
                config.bootstrap_samples.min(1000),
                false,
                f1s,
            );
            let (ci_low, ci_high, _) = interval.unwrap_or((cand - base, cand - base, "point"));
            Some(LabelDeltaRow {
                label: label.clone(),
                support: totals(&once, &unswapped)[0][0] as usize,
                base_f1: round4(base),
                candidate_f1: round4(cand),
                delta_f1: round4(cand - base),
                ci_low: round4(ci_low),
                ci_high: round4(ci_high),
                fixed_count: fixed_by_label[i],
                broken_count: broken_by_label[i],
            })
        })
        .collect()
}

fn flip_transitions(judge: &QuestionJudge, pairs: &[&Pair], top_k: usize) -> Vec<FlipTransition> {
    let mut counts: BTreeMap<([String; 3], FlipKind), usize> = BTreeMap::new();
    for p in pairs {
        let (base, cand) = (&p.base.judged, &p.cand.judged);
        // Two scores with the same rounded level can lie on two sides of the tolerance.
        if base.predicted == cand.predicted && base.correct == cand.correct {
            continue;
        }
        let kind = match (base.correct, cand.correct) {
            (false, true) => FlipKind::Fixed,
            (true, false) => FlipKind::Broken,
            _ => FlipKind::ShiftedError,
        };
        let names = [&base.gold, &base.predicted, &cand.predicted].map(|l| label_names(judge, l));
        *counts.entry((names, kind)).or_default() += 1;
    }
    let mut list: Vec<FlipTransition> = counts
        .into_iter()
        .map(
            |(([truth, base_pred, candidate_pred], kind), count)| FlipTransition {
                truth,
                base_pred,
                candidate_pred,
                count,
                kind,
            },
        )
        .collect();
    list.sort_by_key(|t| std::cmp::Reverse(t.count));
    list.truncate(top_k);
    list
}

/// A metric that the verdict tests. Its p-values come from a test over whole units.
struct TestedMetric<'a> {
    name: &'static str,
    m: &'a MetricDeltaCi,
    /// Holm-adjusted over the metrics of this candidate: it decides a regression.
    p: f64,
    /// Holm-adjusted over the metrics of every candidate of the run: it decides a promotion.
    p_of_all: f64,
}

impl TestedMetric<'_> {
    /// The change and its confidence interval `(delta, low, high)`, positive when the candidate is
    /// better.
    fn gain(&self) -> (f64, f64, f64) {
        let m = self.m;
        if m.higher_is_better {
            (m.delta, m.ci_low, m.ci_high)
        } else {
            (-m.delta, -m.ci_high, -m.ci_low)
        }
    }

    fn describe(&self, p: f64) -> String {
        let m = self.m;
        format!(
            "{} {:.4} -> {:.4} ({:+.4}, CI [{:+.4}, {:+.4}], Holm-adjusted p = {p:.4})",
            self.name, m.base, m.candidate, m.delta, m.ci_low, m.ci_high
        )
    }
}

const NLL: &str = "NLL";

/// The metrics that decide the verdict, each with its p-value: NLL, and those that say whether the
/// answers got better. The decisions of one item are correlated, and so are the items of one leakage
/// group. A test that counts them as independent finds significance in noise, so each test here
/// moves whole units.
fn tested_metrics(s: &PairedComparisonSummary) -> Vec<(&'static str, &MetricDeltaCi, f64)> {
    let mut tested = vec![("Accuracy", &s.accuracy, s.accuracy_p())];
    let optional = [
        (NLL, &s.nll),
        ("Macro-F1", &s.macro_f1),
        ("Multi-Label Micro-F1", &s.multi_label_f1),
        ("Score MAE", &s.score_mae),
    ];
    tested.extend(
        optional
            .into_iter()
            .filter_map(|(name, m)| m.as_ref().map(|m| (name, m, m.p_perm))),
    );
    tested
}

/// The verdict on the candidate of `report`. The run made `tests` tests, on all its candidates.
fn determine_verdict(
    config: &PairedExperimentConfig,
    report: &PairedExperimentReport,
    tested: &[TestedMetric],
    tests: usize,
) -> (ExperimentVerdict, Vec<String>) {
    let alpha = config.alpha;
    let primary = &report.primary;
    let raw = report.raw_comparison.as_ref();
    let cal = report.calibrated_comparison.as_ref();
    let nll = tested.iter().find(|t| t.name == NLL);
    let quality = || tested.iter().filter(|t| t.name != NLL);
    let (units, unit_name) = (primary.evaluated_units, primary.unit_name());
    let powered = units >= config.min_promote_units;
    // The floor holds for each metric alone: 3 of 100 items may carry the only score.
    let enough = |m: &MetricDeltaCi| m.units >= config.min_promote_units;
    let acc_delta = primary.accuracy.delta;
    let ece = primary.ece.as_ref();

    // Regressions first. A test over units is valid at every N: with 5 units its p-value cannot go
    // below 0.03, so a small one is proof however few there are, and hiding it would pass a worse
    // model. A bootstrap interval is not (two units that agree give one of width zero), so it
    // counts only from the floor up. There it keeps the check as sensitive as one unadjusted test
    // per metric. An estimate without an interval is proof of nothing.
    let worse = |t: &TestedMetric| {
        let (gain, _, high) = t.gain();
        (gain < 0.0 && t.p < alpha) || (enough(t.m) && high < 0.0 && t.m.ci_method != "point")
    };
    // A promotion needs both: an adjusted p-value below alpha, and an interval clear of zero.
    let better_at = |t: &TestedMetric, p: f64| {
        let (gain, low, _) = t.gain();
        enough(t.m) && gain > 0.0 && low > 0.0 && p < alpha
    };
    let better = |t: &TestedMetric| better_at(t, t.p_of_all);
    let mut reasons: Vec<String> = quality()
        .filter(|t| worse(t))
        .map(|t| format!("{} got worse", t.describe(t.p)))
        .collect();
    // A model that answers better may be less calibrated: that is for calibration to fix.
    if let Some(nll) = nll
        && worse(nll)
        && nll.m.ci_low > 0.02
        && acc_delta <= 0.0
    {
        reasons.push(format!("{} got worse", nll.describe(nll.p)));
    }
    // Better answers with worse confidence are for calibration to fix, unless it was tried. The
    // other candidates do not count here either, or trying more of them would make this one worse.
    let calibrate_first = cal.is_none() && quality().any(|t| better_at(t, t.p));
    if let Some(ece) = ece
        && enough(ece)
        && ece.delta > 0.05
        && ece.ci_low > 0.0
        && ece.ci_method != "point"
        && !calibrate_first
    {
        reasons.push(format!(
            "Top-label ECE degraded by {:+.4} ({:.4} -> {:.4})",
            ece.delta, ece.base, ece.candidate
        ));
    }
    if !reasons.is_empty() {
        return (ExperimentVerdict::Regressed, reasons);
    }

    if !powered {
        reasons.push(format!(
            "insufficient statistical power (N={units} {unit_name}, and a promotion needs at least {}): ΔAcc={:+.2}%, ΔNLL={}. Score more labelled test data",
            config.min_promote_units,
            acc_delta * 100.0,
            signed(nll.map(|t| t.m.delta))
        ));
        return (ExperimentVerdict::Inconclusive, reasons);
    }

    let describe = |t: &TestedMetric| t.describe(t.p_of_all);
    reasons.extend(quality().filter(|t| better(t)).map(describe));
    let quality_gain = !reasons.is_empty();
    let calibration_gain = nll.filter(|t| better(t) && acc_delta >= 0.0);
    reasons.extend(calibration_gain.map(describe));

    // Without an answer that ECE covers, there is no confidence to calibrate.
    let ece_delta = ece.map_or(0.0, |m| m.delta);
    if quality_gain || (calibration_gain.is_some() && config.allow_calibration_only_promote) {
        if units < MIN_PROMOTE_UNITS {
            reasons.push(format!(
                "WARNING: this rests on {units} {unit_name}. The floor was lowered from {MIN_PROMOTE_UNITS} to {}, and so few can mislead",
                config.min_promote_units
            ));
        }
        // Raw fine-tuning overconfidence that the calibration split cured
        if let (Some(r), Some(c)) = (raw, cal) {
            let delta = |m: &Option<MetricDeltaCi>| m.as_ref().map_or(0.0, |m| m.delta);
            let after = |m: &Option<MetricDeltaCi>| m.as_ref().map(|m| m.candidate);
            let (raw_ece, cal_ece) = (after(&r.ece), after(&c.ece));
            let (raw_nll, cal_nll) = (after(&r.nll), after(&c.nll));
            let drop =
                |raw: Option<f64>, cal: Option<f64>| raw.zip(cal).map_or(0.0, |(r, c)| r - c);
            let raw_inflated = delta(&r.ece) > 0.02
                || delta(&r.nll) > 0.02
                || (raw_ece > Some(0.08) && drop(raw_ece, cal_ece) >= 0.025)
                || drop(raw_nll, cal_nll) >= 0.10;
            if raw_inflated && delta(&c.ece) <= 0.02 && delta(&c.nll) <= 0.01 {
                reasons.push(format!(
                    "Serve it calibrated: post-hoc calibration resolves the raw candidate's overconfidence (ECE {} -> {}, NLL {} -> {})",
                    number(raw_ece),
                    number(cal_ece),
                    number(raw_nll),
                    number(cal_nll)
                ));
                return (ExperimentVerdict::PromoteWithCalibration, reasons);
            }
        }
        if ece_delta <= 0.02 {
            return (ExperimentVerdict::Promote, reasons);
        }
        if quality_gain {
            let next = if cal.is_some() {
                "the temperatures fitted on the calibration data did not fix it, so calibrate on more data before promotion"
            } else {
                "supply `--cal-data` (`lemmata calibrate`) before promotion"
            };
            reasons.push(format!("Top-label ECE degraded by {ece_delta:+.4}; {next}"));
            return (ExperimentVerdict::PromoteWithCalibration, reasons);
        }
    }

    if calibration_gain.is_some() {
        reasons.push(
            "only the calibration improved: no significant gain in accuracy, F1, or score error (`--allow-calibration-only-promote` accepts this when ECE is no worse)"
                .to_string(),
        );
        return (ExperimentVerdict::Inconclusive, reasons);
    }

    reasons.push(format!(
        "Observed differences are within statistical noise over {units} {unit_name}: {}",
        tested.iter().map(describe).collect::<Vec<_>>().join("; ")
    ));
    // The smallest p-value that this many random sign flips can give, after Holm.
    let tests = tests as f64;
    if tests / (config.permutations as f64 + 1.0) >= alpha {
        reasons.push(format!(
            "{} permutations are too few to show a gain at alpha = {alpha}: pass --permutations {} or more",
            config.permutations,
            (tests / alpha).ceil()
        ));
    }
    (ExperimentVerdict::Inconclusive, reasons)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xoshiro256_gf2_jump_matches_sequential_stream() {
        for &step in &[1u64, 7, 64, 137, 1000, 10_003] {
            let jump = Xoshiro256::pow_step_matrix(step);
            let mut seq = Xoshiro256::new(0xDEAD_BEEF_CAFE_1234 ^ step);
            let mut jumped = seq;
            for _ in 0..5 {
                jumped.jump_by(&jump);
                for _ in 0..step {
                    let _ = seq.next_u64();
                }
                assert_eq!(
                    jumped.next_u64(),
                    seq.next_u64(),
                    "GF(2) jump by {step} must match sequential xoshiro256** output bit-for-bit"
                );
            }
        }
    }

    #[test]
    fn harmonic_diff_matches_direct_sum() {
        let mut h = vec![0.0f64];
        let mut acc = 0.0;
        for k in 1..=200 {
            acc += 1.0 / k as f64;
            h.push(acc);
        }
        for &(lo, hi) in &[(0, 1), (0, 50), (17, 93), (150, 250)] {
            let exact: f64 = (lo + 1..=hi).map(|k| 1.0 / k as f64).sum();
            assert!((harmonic_diff(&h, lo, hi) - exact).abs() < 1e-12);
        }
    }

    #[test]
    fn ranked_runs_handles_nan_probabilities_without_hanging() {
        let cfg = PairedExperimentConfig {
            bootstrap_samples: 8,
            permutations: 8,
            ..Default::default()
        };
        let resampler = Resampler::new(&cfg, vec![0, 1, 2, 3], 4);
        let dummy = DecisionAnswer::default();
        let make_ans = |row: usize, conf: f64, correct: bool| JudgedAnswer {
            row,
            question_id: "q",
            answer: &dummy,
            judged: Judged {
                predicted: vec![0],
                gold: vec![0],
                multi_label: false,
                correct,
                confidence: conf,
                top_probability: conf,
                p_gold: Some(conf),
                nll: Some(0.0),
                brier: Some(0.0),
                soft_accuracy: if correct { 1.0 } else { 0.0 },
                score_error: None,
            },
        };
        let pairs = [
            Pair {
                base: make_ans(0, f64::NAN, true),
                cand: make_ans(0, f64::NAN, false),
            },
            Pair {
                base: make_ans(1, 0.8, true),
                cand: make_ans(1, 0.9, true),
            },
            Pair {
                base: make_ans(2, -0.0, false),
                cand: make_ans(2, 0.0, true),
            },
            Pair {
                base: make_ans(3, 0.0, true),
                cand: make_ans(3, -0.0, false),
            },
        ];
        let ranked = resampler.ranked_runs(pairs.iter(), |j| j.top_probability, true);
        assert_eq!(ranked.entries.len(), 8);
        // Each NaN forms its own 1-element run (2 NaNs -> 2 runs); -0.0 and 0.0 merge into 1 run.
        let nan_runs = ranked.runs.iter().filter(|(p, _, _)| p.is_nan()).count();
        assert_eq!(nan_runs, 2);
        let zero_runs: Vec<_> = ranked.runs.iter().filter(|&&(p, _, _)| p == 0.0).collect();
        assert_eq!(zero_runs.len(), 1);
        assert_eq!(zero_runs[0].2 - zero_runs[0].1, 4);
    }

    #[test]
    fn resampler_mean_const_count_jackknife_matches_general_path() {
        // 4 equal-sized units where jackknife leaves one unit out (t_sum = 3, not 4).
        let cfg = PairedExperimentConfig {
            bootstrap_samples: 32,
            permutations: 16,
            seed: 42,
            ..Default::default()
        };
        let resampler = Resampler::new(&cfg, vec![0, 1, 2, 3], 4);
        // Tiny diffs near the BCa den_sq = 1e-18 threshold where (3/4)^2 error used to distort den_sq.
        let vals = [
            (0usize, [0.5, 0.5 + 1.0e-9]),
            (1, [0.5, 0.5 + 1.5e-9]),
            (2, [0.5, 0.5 + 2.0e-9]),
            (3, [0.5, 0.5 + 2.5e-9]),
        ];
        let ci = resampler.mean(0x1234, true, vals.into_iter()).unwrap();
        assert!(ci.ci_low.is_finite() && ci.ci_high.is_finite());
        assert_eq!(ci.units, 4);
    }
}
