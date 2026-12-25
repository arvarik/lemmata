//! `lemmata climb`: hill-climbing on the val split. A plan lists candidates by stage; `run`
//! scores each one on val (calibrated on cal) and records it in the run ledger; `board` and
//! `diff` compare the runs; `finalize` scores the winner on the test split, once. Nothing here
//! tunes on test: a plan whose val or cal split is test, or shares rows with it, is refused.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fs::{File, TryLockError};
use std::ops::ControlFlow;
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::cli::FinetuneRunArgs;
use crate::datasource::DataItem;
use crate::engine::cache::{replace_file, write_output};
use crate::engine::calibrate::{
    DEFAULT_MIN_BUCKET_SAMPLES, MAX_TEMPERATURE, MIN_TEMPERATURE, ValidationSample,
    compute_bucket_metrics, golden_section_search,
};
use crate::engine::cascade::CascadeRouter;
use crate::engine::classifier::ClassifierConfig;
use crate::engine::consensus::{ConsensusEngine, EnsembleFit};
use crate::engine::dataset::{
    DatasetVerifier, DatasetVerifyConfig, TrainedInputsFilter, compute_item_set_digest,
    file_sha256_hex, read_dataset_items,
};
use crate::engine::eval::{EvalOptions, cluster_key};
use crate::engine::ledger::{
    self, Constraint, LedgerCascade, LedgerMetrics, LedgerRecord, LedgerTraining, Metric, Rates,
};
use crate::engine::metrics::{
    SETS_FOR_FINETUNE, has_label_sets, parse_noul_ground_truth, resolve_ground_truth_for_question,
};
use crate::engine::paired_eval::{
    ExperimentParticipant, PairedExperimentConfig, PairedExperimentReport, PairedExperimentRunner,
};
use crate::engine::probe::{
    DEFAULT_TEACHER_WEIGHT, ProbeBundle, ProbeFitOptions, fit_probe_bundle,
};
use crate::engine::slicing::{SliceBy, SliceMetricEntry, print_slice_report};
use crate::finetune::{CudaBackend, MaxTrainRows, RunOutcome};
use crate::model::{Checkpoint, ChunkStrategy, ModelSpec, Question, QuestionType};
use crate::provider::{
    BUDGET_LEDGER_FILE, BudgetLedger, DispatchOpts, LAUNCHED_FILE, job_that_may_run,
};
use crate::ui::progress::ProgressMode;
use crate::ui::term::{self, ColorMode};

mod bench;
mod remote;

use bench::{Bench, LEAKS, SETTINGS, as_scored, changed, max_len_of, show_max_len};
pub use bench::{ClimbDiff, ConfidentError};
pub use remote::{Prune, Remote};
use remote::{Rented, open_launch, paid_for_model};

/// The plan format `climb init` writes.
pub const PLAN_VERSION: u32 = 1;
/// Training time assumed for a fine-tune with nothing like it in the ledger: one GPU hour.
pub const DEFAULT_TRAIN_SECS: f64 = 3600.0;
/// Confidence of the deferral fits in a plan's `defer_targets`, as `defer fit`'s default.
pub(crate) const DEFER_CONFIDENCE: f64 = 0.95;
/// The most fine-tunes a plan's `vary` settings may make possible, since each one is checked when
/// the plan loads. Far more than a climb can train.
const MAX_FINE_TUNES: usize = 10_000;

/// Share of val's groups that `climb init` holds out to confirm the champion, when val has at
/// least [`CONFIRM_MIN_GROUPS`] of them.
const CONFIRM_FRACTION: f64 = 0.3;
const CONFIRM_MIN_GROUPS: usize = 200;

/// A climb plan (`climb.json`): stages of candidates, scored on `split_dir`'s val split.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClimbPlan {
    pub version: u32,
    pub split_dir: PathBuf,
    pub schema: PathBuf,
    #[serde(default = "default_ledger")]
    pub ledger: PathBuf,
    #[serde(default)]
    pub rates: Rates,
    /// What ranks the runs on val.
    #[serde(default)]
    pub objective: Metric,
    /// Bounds that the champion keeps, as `p95_ms<=45`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<Constraint>,
    /// What `worst_slice_acc` and `worst_slice_f1` cut val by, as `board --slice-by` takes it.
    /// `auto` when it is not set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slice_by: Option<String>,
    /// Share of val's leakage groups, between 0 and 1, that neither rank nor train a candidate.
    /// They judge the leaders, so that the champion's score is not the luck of the best of many.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confirm_fraction: Option<f64>,
    /// Named training data variants (e.g. `{"raw": "splits/train.jsonl", "cleaned": "data/cleaned.jsonl"}`).
    /// Every variant trains on its own rows while strictly sharing `split_dir`'s `val`, `cal`,
    /// and `test` splits.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub data_variants: BTreeMap<String, PathBuf>,
    pub stages: Vec<Stage>,
    /// The part of val that ranks and trains, when `confirm_fraction` holds the rest out.
    #[serde(skip)]
    val_file: Option<PathBuf>,
    /// Resolved training `.jsonl` file for each entry of `data_variants`.
    #[serde(skip)]
    variant_train_files: BTreeMap<String, PathBuf>,
    /// What nothing here reads: a note, or a misspelt field.
    #[serde(flatten, skip_serializing)]
    unknown: Map<String, Value>,
}

fn default_ledger() -> PathBuf {
    PathBuf::from(ledger::LEDGER_FILE)
}

/// One stage. It runs its `candidates`; with `top_k_from_previous` and `vary`, also each of the
/// previous stage's best `k` fine-tunes under every combination of `vary`; with
/// `ensemble_top_k`, an ensemble of the best `k` models on val; with `defer_targets`, a deferral
/// policy on the champion per target accuracy. All models of the stage run again with each file in
/// `schemas`, which words the plan's questions in another way. Each fine-tune trains once per seed
/// in `seeds`, and ranks by the mean over them.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Stage {
    pub name: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub candidates: Vec<Candidate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k_from_previous: Option<usize>,
    /// Base fine-tune settings applied when `top_k_from_previous` promotes `probe` winners into
    /// fine-tune candidates.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub finetune_defaults: Map<String, Value>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub vary: BTreeMap<String, Vec<Value>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub schemas: Vec<PathBuf>,
    /// Named data variants from `plan.data_variants` to run each trainable candidate across.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub data_variants: Vec<String>,
    /// Percentages of training rows (e.g. `[10, 30, 100]`) for a learning curve via `--max-train-rows`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub learning_curve: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub seeds: Vec<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ensemble_top_k: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub defer_targets: Vec<f64>,
    #[serde(flatten, skip_serializing)]
    unknown: Map<String, Value>,
}

impl Stage {
    /// Its listed candidates, expanded across `schemas`, `data_variants`, and `learning_curve`.
    fn listed(&self) -> Vec<(Candidate, Option<f64>)> {
        self.candidates
            .iter()
            .flat_map(|c| worded(c, &self.schemas))
            .flat_map(|c| varianted(&c, &self.data_variants))
            .flat_map(|c| apply_learning_curve(&c, &self.learning_curve))
            .collect()
    }

    /// Refuse what would fail only when its step comes, after the stages before it have run.
    fn check(&self) -> Result<()> {
        if let Some(k) = self.ensemble_top_k
            && !(2..=5).contains(&k)
        {
            bail!("ensemble_top_k pools 2 to 5 models, not {k}");
        }
        ensure!(
            self.top_k_from_previous != Some(0),
            "top_k_from_previous must be 1 or more: with 0, the stage refines nothing"
        );
        if let Some(t) = self
            .defer_targets
            .iter()
            .find(|t| !(**t > 0.0 && **t < 1.0))
        {
            bail!("each of defer_targets must be strictly between 0 and 1, not {t}");
        }
        let distinct: BTreeSet<&u64> = self.seeds.iter().collect();
        ensure!(
            distinct.len() == self.seeds.len(),
            "`seeds` names a seed twice: it would train the same model again"
        );
        let own_seed = |c: &&Candidate| c.finetune.as_ref().is_some_and(|m| m.contains_key("seed"));
        if !self.seeds.is_empty()
            && (self.candidates.iter().any(|c| own_seed(&c)) || self.vary.contains_key("seed"))
        {
            bail!("it has `seeds` and also sets `seed`. Keep one of them");
        }
        let distinct_variants: BTreeSet<&String> = self.data_variants.iter().collect();
        ensure!(
            distinct_variants.len() == self.data_variants.len(),
            "`data_variants` names a variant twice"
        );
        if !self.learning_curve.is_empty() {
            ensure!(
                !self.candidates.is_empty() || self.top_k_from_previous.is_some(),
                "`learning_curve` needs either `candidates` or `top_k_from_previous`"
            );
            let mut seen_pcts = BTreeSet::new();
            for &pct in &self.learning_curve {
                ensure!(
                    pct.is_finite() && pct > 0.0 && pct <= 100.0,
                    "each `learning_curve` entry must be in (0, 100], not {pct}"
                );
                let canon = MaxTrainRows::Percent(pct).canonical();
                ensure!(
                    seen_pcts.insert(canon.clone()),
                    "`learning_curve` lists {canon} twice"
                );
            }
            let own_max_rows = |c: &&Candidate| {
                c.finetune
                    .as_ref()
                    .is_some_and(|m| m.contains_key("max_train_rows"))
                    || c.probe
                        .as_ref()
                        .is_some_and(|p| p.max_train_rows().is_some())
            };
            if self.candidates.iter().any(|c| own_max_rows(&c))
                || self.vary.contains_key("max_train_rows")
                || self.finetune_defaults.contains_key("max_train_rows")
            {
                bail!("it has `learning_curve` and also sets `max_train_rows`. Keep one of them");
            }
        }
        Ok(())
    }
}

/// Frozen-embedding linear probe specification for a climb candidate: either a checkpoint spec
/// string (`"eurobert"`) or an options object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ProbeSpec {
    Checkpoint(String),
    Options(ProbeCandidateOptions),
}

/// Options for a frozen-embedding `probe` candidate in a climb plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProbeCandidateOptions {
    pub checkpoint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunk_strategy: Option<ChunkStrategy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub teacher_weight: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_train_rows: Option<String>,
}

impl ProbeSpec {
    pub fn checkpoint(&self) -> &str {
        match self {
            Self::Checkpoint(s) => s.as_str(),
            Self::Options(o) => o.checkpoint.as_str(),
        }
    }

    pub fn chunk_strategy(&self) -> Option<ChunkStrategy> {
        match self {
            Self::Checkpoint(_) => None,
            Self::Options(o) => o.chunk_strategy,
        }
    }

    pub fn teacher_weight(&self) -> f64 {
        match self {
            Self::Checkpoint(_) => DEFAULT_TEACHER_WEIGHT,
            Self::Options(o) => o.teacher_weight.unwrap_or(DEFAULT_TEACHER_WEIGHT),
        }
    }

    pub fn max_train_rows(&self) -> Option<&str> {
        match self {
            Self::Checkpoint(_) => None,
            Self::Options(o) => o.max_train_rows.as_deref(),
        }
    }

    fn with_max_train_rows(&self, max_train_rows: Option<String>) -> Self {
        match (self, max_train_rows) {
            (Self::Checkpoint(cp), None) => Self::Checkpoint(cp.clone()),
            (Self::Checkpoint(cp), Some(m)) => Self::Options(ProbeCandidateOptions {
                checkpoint: cp.clone(),
                chunk_strategy: None,
                teacher_weight: None,
                max_train_rows: Some(m),
            }),
            (Self::Options(o), m) => Self::Options(ProbeCandidateOptions {
                max_train_rows: m,
                ..o.clone()
            }),
        }
    }
}

/// A model to score (`eval`: a `-c` spec), probe on frozen embeddings (`probe`: checkpoint spec or
/// options), or fine-tune (`finetune`: `finetune run` options by long name, e.g.
/// `{"checkpoint": "eurobert", "max_len": 4096, "method": "dora"}`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe: Option<ProbeSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finetune: Option<Map<String, Value>>,
    /// A schema file that this candidate answers, and trains with, in place of the plan's. It asks
    /// the same questions with the same options, in other words.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<PathBuf>,
    /// Optional named training data variant from `plan.data_variants`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_variant: Option<String>,
}

impl ClimbPlan {
    /// Read a plan and its schema. A plan that would let the test split steer the climb is
    /// refused here, before anything runs.
    pub fn load(path: &Path) -> Result<(Self, BTreeMap<String, Question>)> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("Cannot read the plan {}", path.display()))?;
        let mut plan: Self = serde_json::from_str(&text)
            .with_context(|| format!("{} is not a climb plan", path.display()))?;
        if plan.version != PLAN_VERSION {
            bail!(
                "{} is plan version {}; this lemmata reads version {PLAN_VERSION}",
                path.display(),
                plan.version
            );
        }
        let questions = crate::load_questions_from_file(&plan.schema)?;
        plan.resolve_data_variants()
            .with_context(|| format!("The plan {}", path.display()))?;
        // Parsed, so no JSON escape hides a name, and every field is here, unknown ones too.
        let fields: Value = serde_json::from_str(&text)?;
        refuse_test_leakage_with_variants(
            &fields,
            &plan.split_dir,
            &questions,
            None,
            &plan.variant_train_files,
        )?;
        let unknown = plan.stages.iter().flat_map(|s| s.unknown.keys());
        let unknown: Vec<&str> = (plan.unknown.keys().chain(unknown))
            .map(String::as_str)
            .collect();
        if !unknown.is_empty() {
            // A misspelt `constraints` would else be a climb without its bounds.
            eprintln!(
                "{}",
                term::warn(
                    &format!(
                        "climb does not know these fields of {} and ignores them: {}. Check their spelling",
                        path.display(),
                        unknown.join(", ")
                    ),
                    ColorMode::for_stderr()
                )
            );
        }
        // What a run writes stays in this directory: the ledger, and each fine-tune beside it in
        // a directory named by its candidate id.
        if plan.ledger.extension().is_none_or(|e| e != "jsonl")
            || !plan
                .ledger
                .components()
                .all(|c| matches!(c, Component::Normal(_) | Component::CurDir))
        {
            bail!(
                "The plan's ledger must be a .jsonl file inside this directory, not {}",
                plan.ledger.display()
            );
        }
        plan.rates
            .validate()
            .with_context(|| format!("The plan {}", path.display()))?;
        plan.slice_by()?;
        ensure!(
            plan.confirm_fraction.is_none_or(|f| f > 0.0 && f < 1.0),
            "confirm_fraction must be between 0 and 1: leave it out to rank on all of val"
        );
        let normalized = |m: Map<String, Value>| -> Result<Map<String, Value>> {
            m.into_iter().map(|(k, v)| Ok((setting(&k)?, v))).collect()
        };
        for stage in &mut plan.stages {
            for c in &mut stage.candidates {
                if !is_safe_id(&c.id) {
                    bail!(
                        "Candidate id `{}` may use only letters, digits, `_`, `.`, and `-` (and may not start with `.` or contain `..`): it names the run's directory",
                        c.id
                    );
                }
                if let Some(m) = c.finetune.take() {
                    let m = normalized(m).with_context(|| format!("Candidate {}", c.id))?;
                    c.finetune = Some(m);
                }
            }
            let defaults = std::mem::take(&mut stage.finetune_defaults);
            if !defaults.is_empty() {
                stage.finetune_defaults =
                    normalized(defaults).with_context(|| format!("Stage {}", stage.name))?;
            }
            let vary = std::mem::take(&mut stage.vary).into_iter();
            stage.vary = vary
                .map(|(k, v)| Ok((setting(&k)?, v)))
                .collect::<Result<_>>()
                .with_context(|| format!("Stage {}", stage.name))?;
        }
        for stage in &plan.stages {
            stage
                .check()
                .with_context(|| format!("Stage {}", stage.name))?;
            for name in &stage.data_variants {
                ensure!(
                    plan.variant_train_files.contains_key(name),
                    "Stage {} names unknown data_variant `{name}`; declared variants: {}",
                    stage.name,
                    if plan.data_variants.is_empty() {
                        "(none)".to_string()
                    } else {
                        plan.data_variants
                            .keys()
                            .cloned()
                            .collect::<Vec<_>>()
                            .join(", ")
                    }
                );
            }
            for c in &stage.candidates {
                match (&c.eval, &c.probe, &c.finetune) {
                    (Some(spec), None, None) => {
                        ensure!(
                            c.data_variant.is_none(),
                            "Candidate {} sets `data_variant`, which applies only to `probe` and `finetune` candidates",
                            c.id
                        );
                        check_eval_spec(spec, path)
                            .with_context(|| format!("Candidate {}", c.id))?;
                    }
                    (None, Some(probe), None) => {
                        check_probe_spec(probe).with_context(|| format!("Candidate {}", c.id))?;
                    }
                    (None, None, Some(_)) => {}
                    _ => bail!(
                        "Candidate {} needs exactly one of `eval`, `probe`, or `finetune`",
                        c.id
                    ),
                }
                if let Some(variant) = &c.data_variant {
                    ensure!(
                        plan.variant_train_files.contains_key(variant),
                        "Candidate {} names unknown data_variant `{variant}`; declare it in top-level `data_variants`",
                        c.id
                    );
                }
            }
            if !stage.finetune_defaults.is_empty() {
                finetune_args(&stage.finetune_defaults, None, None, &plan, Path::new("."))
                    .with_context(|| format!("Stage {} finetune_defaults", stage.name))?;
            }
            for (k, values) in &stage.vary {
                for v in values {
                    let one = Map::from_iter([(k.clone(), v.clone())]);
                    finetune_args(&one, None, None, &plan, Path::new("."))
                        .with_context(|| format!("Stage {}", stage.name))?;
                }
            }
        }
        Ok((plan, questions))
    }

    /// Resolve and validate every named training data variant declared at plan level:
    /// - each variant name uses safe identifier characters;
    /// - if a variant path is a split directory, its `val.jsonl`, `cal.jsonl`, and `test.jsonl`
    ///   (whenever present) must have IDENTICAL SHA-256 to `plan.split_dir`'s splits;
    /// - no variant training file may alias `val.jsonl` or `cal.jsonl`.
    fn resolve_data_variants(&mut self) -> Result<()> {
        let mut resolved = BTreeMap::new();
        let mut protected: Vec<(&str, PathBuf, String)> = Vec::new();
        for name in ["val", "cal"] {
            let p = self.split_dir.join(format!("{name}.jsonl"));
            if p.exists() {
                protected.push((name, p.canonicalize()?, file_sha256_hex(&p)?));
            }
        }
        for (name, path) in &self.data_variants {
            ensure!(
                is_safe_id(name),
                "Data variant name `{name}` may use only letters, digits, `_`, `.`, and `-` (and may not start with `.` or contain `..`)"
            );
            let train_file = if path.is_dir() {
                let tr = path.join("train.jsonl");
                ensure!(
                    tr.is_file(),
                    "Data variant `{name}` directory {} has no train.jsonl",
                    path.display()
                );
                for split in ["val", "cal", "test"] {
                    let v_split = path.join(format!("{split}.jsonl"));
                    if v_split.exists() {
                        let base_split = self.split_dir.join(format!("{split}.jsonl"));
                        ensure!(
                            base_split.exists(),
                            "Data variant `{name}` has {split}.jsonl, but {} does not: all variants must share identical val, cal, and test splits",
                            self.split_dir.display()
                        );
                        let (v_sha, b_sha) =
                            (file_sha256_hex(&v_split)?, file_sha256_hex(&base_split)?);
                        ensure!(
                            v_sha == b_sha,
                            "Data variant `{name}` ({}) has a different {split}.jsonl ({}) than {} ({}): all variants must share identical val, cal, and test splits",
                            v_split.display(),
                            &v_sha[..12],
                            base_split.display(),
                            &b_sha[..12],
                        );
                    }
                }
                tr
            } else if path.is_file() {
                path.clone()
            } else {
                bail!(
                    "Data variant `{name}` path {} does not exist",
                    path.display()
                );
            };
            let canon = train_file.canonicalize()?;
            let sha = file_sha256_hex(&train_file)?;
            for (split_name, p_canon, p_sha) in &protected {
                ensure!(
                    canon != *p_canon && sha != *p_sha,
                    "Data variant `{name}` ({}) is identical to {split_name}.jsonl; training variants must be disjoint from val and cal",
                    train_file.display()
                );
            }
            resolved.insert(name.clone(), train_file);
        }
        self.variant_train_files = resolved;
        Ok(())
    }

    /// The resolved training `.jsonl` file for an optional named variant (or `split_dir/train.jsonl`).
    pub(super) fn train_file_for(&self, variant: Option<&str>) -> Result<PathBuf> {
        match variant {
            Some(name) => self
                .variant_train_files
                .get(name)
                .cloned()
                .with_context(|| format!("Unknown data_variant `{name}`")),
            None => self
                .split("train")
                .with_context(|| format!("No train.jsonl in {}", self.split_dir.display())),
        }
    }

    /// Iterator over all resolved `(variant_name, train_path)` entries (used by leakage checks).
    pub(super) fn variant_train_entries(&self) -> impl Iterator<Item = (&String, &PathBuf)> {
        self.variant_train_files.iter()
    }

    /// Refuse a fine-tune that cannot be trained or scored now, not at its turn. A recipe is
    /// checked with the settings it will be merged into: `direct_head` is fine alone, and not on
    /// a Laya checkpoint.
    fn check_fine_tunes(&self) -> Result<()> {
        let stages = self.fine_tunes()?;
        let all: Vec<(&str, &Candidate)> = (self.stages.iter().zip(&stages))
            .flat_map(|(stage, tunes)| tunes.iter().map(|c| (stage.name.as_str(), c)))
            .collect();
        // Each check reads the schema and the base's config, and a plan may have thousands.
        let checks: Vec<Result<()>> = all
            .par_iter()
            .map(|(stage, c)| {
                check_fine_tune(c, self)
                    .with_context(|| format!("Stage {stage}, candidate {}", c.id))
            })
            .collect();
        checks.into_iter().collect()
    }

    /// Every fine-tune each stage may run. Which ones score best is not known before they do, so
    /// a stage with `top_k_from_previous` may vary any fine-tune (or promote any probe) of the
    /// stage before it.
    fn fine_tunes(&self) -> Result<Vec<Vec<Candidate>>> {
        let mut stages_ft: Vec<Vec<Candidate>> = Vec::new();
        let mut prev_probes: Vec<Candidate> = Vec::new();
        for stage in &self.stages {
            let listed = stage.listed();
            let mut all: Vec<Candidate> = listed
                .iter()
                .filter(|(c, _)| c.finetune.is_some())
                .map(|(c, _)| c.clone())
                .collect();
            let mut cur_probes: Vec<Candidate> = listed
                .iter()
                .filter(|(c, _)| c.probe.is_some())
                .map(|(c, _)| c.clone())
                .collect();
            let wants_prev = stage.top_k_from_previous.is_some_and(|k| k > 0);
            if wants_prev {
                let prev_ft = stages_ft.last().map(Vec::as_slice).unwrap_or(&[]);
                let count_combos = |parents_len: usize| -> Result<()> {
                    let recipes = stage.vary.values().map(Vec::len);
                    let variants = stage.data_variants.len().max(1);
                    let curve = stage.learning_curve.len().max(1);
                    let recipes = recipes.chain([1 + stage.schemas.len(), variants, curve]);
                    let possible = recipes.fold(parents_len, usize::saturating_mul);
                    ensure!(
                        possible <= MAX_FINE_TUNES,
                        "Stage {} could run {possible} different fine-tunes, more than {MAX_FINE_TUNES}: give `vary` fewer settings or values",
                        stage.name
                    );
                    Ok(())
                };
                if !prev_ft.is_empty() {
                    count_combos(prev_ft.len())?;
                    all.extend(
                        prev_ft
                            .iter()
                            .flat_map(|p| varied(p, stage).into_iter().map(|(c, _)| c)),
                    );
                } else if !prev_probes.is_empty() {
                    count_combos(prev_probes.len())?;
                    if is_probe_learning_curve(stage) {
                        for p in &prev_probes {
                            cur_probes.extend(
                                probe_learning_curve_from(p, stage)
                                    .into_iter()
                                    .map(|(c, _)| c),
                            );
                        }
                    } else {
                        for p in &prev_probes {
                            if let Some(probe) = &p.probe {
                                all.extend(
                                    promoted_from_probe(p, probe.checkpoint(), stage)
                                        .into_iter()
                                        .map(|(c, _)| c),
                                );
                            }
                        }
                    }
                }
            }
            stages_ft.push(all);
            prev_probes = cur_probes;
        }
        Ok(stages_ft)
    }

    fn split(&self, name: &str) -> Option<PathBuf> {
        Some(self.split_dir.join(format!("{name}.jsonl"))).filter(|p| p.exists())
    }

    fn slice_by(&self) -> Result<SliceBy> {
        let by = self.slice_by.as_deref().unwrap_or("auto");
        by.parse()
            .map_err(|e| anyhow::anyhow!("The plan's slice_by: {e}"))
    }
}

/// A character a candidate id or data variant name may use, since it names a run's directory.
fn id_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || "_.-".contains(c)
}

/// Safe single path-component identifier (no empty string, no leading `.`, no `..`, no separators).
pub fn is_safe_id(s: &str) -> bool {
    !s.is_empty() && !s.starts_with('.') && !s.contains("..") && s.chars().all(id_char)
}

/// Refuse a plan that names the test split, or whose train, val, or cal file is the test split or
/// shares rows with it: climbing on those would tune on test. Each file is taken as what it
/// really is (links resolved), against the test split of its own directory and of the
/// directory it resolves into, by `dataset_manifest.json` and by the file itself, and against
/// `test` when finalize names it. `plan` holds every field of the plan, or is null without one.
pub fn refuse_test_leakage(
    plan: &Value,
    split_dir: &Path,
    questions: &BTreeMap<String, Question>,
    test: Option<&Path>,
) -> Result<()> {
    refuse_test_leakage_with_variants(plan, split_dir, questions, test, &BTreeMap::new())
}

fn refuse_test_leakage_with_variants(
    plan: &Value,
    split_dir: &Path,
    questions: &BTreeMap<String, Question>,
    test: Option<&Path>,
    variants: &BTreeMap<String, PathBuf>,
) -> Result<()> {
    let mut splits: Vec<(String, PathBuf)> = Vec::new();
    for name in ["train", "val", "cal"] {
        let path = split_dir.join(format!("{name}.jsonl"));
        if path.exists() {
            splits.push((name.to_string(), path.canonicalize()?));
        }
    }
    for (name, path) in variants {
        if path.exists() {
            splits.push((format!("data_variant:{name}"), path.canonicalize()?));
        }
    }
    let (mut test_shas, mut test_files) = (BTreeSet::new(), BTreeSet::new());
    let dirs = splits.iter().filter_map(|(_, p)| p.parent());
    for dir in std::iter::once(split_dir).chain(dirs) {
        let manifest = std::fs::read_to_string(dir.join("dataset_manifest.json"))
            .ok()
            .and_then(|t| serde_json::from_str::<Value>(&t).ok());
        let test = manifest.as_ref().map(|m| &m["splits"]["test"]);
        if let Some(sha) = test.and_then(|t| t["sha256"].as_str()) {
            test_shas.insert(sha.to_string());
        }
        let file = dir.join(
            test.and_then(|t| t["file"].as_str())
                .unwrap_or("test.jsonl"),
        );
        if file.exists() {
            test_files.insert(file.canonicalize()?);
        }
    }
    if let Some(t) = test {
        test_files.insert(t.canonicalize()?);
    }
    for file in &test_files {
        test_shas.insert(file_sha256_hex(file)?);
    }
    // By its name, or as the file a path leads to: the test split itself, a link, or a copy.
    let mut named = Vec::new();
    strings(plan, &mut named);
    for s in named {
        let path = Path::new(s);
        if names_test_file(s)
            || (path.is_file()
                && (test_files.contains(&path.canonicalize()?)
                    || test_shas.contains(&file_sha256_hex(path)?)))
        {
            bail!(
                "The plan names the test split, in `{s}`. climb tunes on val and cal only; the test split is scored once, by `lemmata climb finalize --test`."
            );
        }
        // One that cannot be read says so when it is scored.
        if is_ensemble_file(s)
            && let Ok(ensemble) = ConsensusEngine::load(path)
        {
            for sha in &test_shas {
                ensemble.fit_leakage(sha, false).with_context(|| {
                    format!("{s} is tuned on the test split, so climb cannot rank it")
                })?;
            }
        }
    }
    let mut test_rows = Vec::new();
    for file in &test_files {
        test_rows.extend(read_dataset_items(file, questions)?);
    }
    let test_filter = TrainedInputsFilter::from_items(&test_rows);
    for (name, path) in &splits {
        if test_files.contains(path) || test_shas.contains(&file_sha256_hex(path)?) {
            bail!(
                "{name}.jsonl ({}) is the test split. climb trains and tunes on train, val, and cal only.",
                path.display()
            );
        }
        let overlap = test_filter.check_overlap(&read_dataset_items(path, questions)?);
        if overlap.has_overlap() {
            let first = overlap
                .exact_overlap_ids
                .iter()
                .chain(&overlap.normalized_overlap_ids)
                .next()
                .map_or("", String::as_str);
            bail!(
                "{} {name} row(s) are also in the test split (e.g. {first}): climbing on them would tune on test. Split again with `lemmata dataset split`.",
                overlap.total_overlapping_items()
            );
        }
    }
    Ok(())
}

/// Every string in `v`, object keys included.
fn strings<'a>(v: &'a Value, out: &mut Vec<&'a str>) {
    match v {
        Value::String(s) => out.push(s),
        Value::Array(items) => items.iter().for_each(|v| strings(v, out)),
        Value::Object(fields) => fields.iter().for_each(|(k, v)| {
            out.push(k);
            strings(v, out);
        }),
        _ => {}
    }
}

/// Whether a file name in `s` is `test.jsonl`, in any case and behind any path, flag, or
/// `checkpoint+`. `latest.jsonl` and `my-test.jsonl` are other files.
fn names_test_file(s: &str) -> bool {
    s.split(|c| !(char::is_alphanumeric(c) || "_.-".contains(c)))
        .any(|name| name.eq_ignore_ascii_case("test.jsonl"))
}

/// `finetune run`'s arguments, so a candidate's options parse exactly as on the command line.
#[derive(Parser)]
#[command(no_binary_name = true, mut_args(crate::cli::finite_float))]
pub(crate) struct FinetuneArgv {
    #[command(flatten)]
    pub(crate) run: FinetuneRunArgs,
    #[arg(long)]
    pub(crate) max_len: Option<u32>,
}

/// What a plan's candidate may set for `finetune run`: training settings only, never a path, a
/// command, or a network destination. A plan is a file people share.
const CANDIDATE_SETTINGS: [&str; 28] = [
    "checkpoint",
    "direct_head",
    "head_max_len",
    "max_len",
    "chunk_strategy",
    "max_windows",
    "class_weights",
    "focal_gamma",
    "grad_checkpointing",
    "method",
    "rank",
    "alpha",
    "no_rslora",
    "lora_dropout",
    "unfreeze_laya_head",
    "epochs",
    "lr",
    "lr_head",
    "batch_size",
    "grad_accum",
    "label_smoothing",
    "neftune_alpha",
    "rdrop_alpha",
    "multi_label",
    "seed",
    "eval_steps",
    "patience",
    "max_train_rows",
];

/// A candidate setting's name (`max-len` is `max_len`), refused unless it is one of
/// [`CANDIDATE_SETTINGS`].
fn setting(key: &str) -> Result<String> {
    let name = key.replace('-', "_");
    if !CANDIDATE_SETTINGS.contains(&name.as_str()) {
        bail!(
            "`{key}` is not a training setting a plan may set; those are {}",
            CANDIDATE_SETTINGS.join(", ")
        );
    }
    Ok(name)
}

/// `finetune run` arguments for a candidate's settings, on the plan's splits (or named
/// `data_variant`'s training file, strictly sharing val/cal/test), writing to `out`.
/// It trains with the plan's schema, or with the candidate's own.
fn finetune_args(
    map: &Map<String, Value>,
    schema: Option<&Path>,
    data_variant: Option<&str>,
    plan: &ClimbPlan,
    out: &Path,
) -> Result<(FinetuneRunArgs, Option<u32>)> {
    let schema = schema.unwrap_or(&plan.schema);
    let expected_train = match data_variant {
        Some(v) => Some(plan.train_file_for(Some(v))?),
        None => None,
    };
    let mut argv: Vec<OsString> = vec![
        "--split-dir".into(),
        plan.split_dir.clone().into(),
        "--schema".into(),
        schema.into(),
        "--out".into(),
        out.into(),
    ];
    if let Some(train) = &expected_train {
        argv.extend(["--train".into(), train.into()]);
    }
    if let Some(val) = &plan.val_file {
        argv.extend(["--val".into(), val.into()]);
    }
    for (key, v) in map {
        let name = setting(key)?;
        let flag = format!("--{}", name.replace('_', "-"));
        // One `--flag=value` argument, so a value is never read as another flag.
        let value = match (name.as_str(), v) {
            (_, Value::Bool(true)) => {
                argv.push(flag.into());
                continue;
            }
            (_, Value::Bool(false) | Value::Null) => continue,
            // `finetune run` reads any other string as a file.
            ("class_weights", Value::Object(_)) => v.to_string(),
            ("class_weights", Value::String(w))
                if w.eq_ignore_ascii_case("auto") || w.eq_ignore_ascii_case("none") =>
            {
                w.clone()
            }
            ("class_weights", _) => bail!(
                "`{key}` takes auto, none, or an object {{\"question\": {{\"option\": weight}}}}"
            ),
            (_, Value::String(text)) => text.clone(),
            (_, Value::Number(n)) => n.to_string(),
            (_, other) => bail!("`{key}`: {other} is not a single value"),
        };
        argv.push(format!("{flag}={value}").into());
    }
    let a = FinetuneArgv::try_parse_from(argv)?;
    let p = &a.run.prepare;
    if let Some(spec) = p.max_train_rows.as_deref() {
        MaxTrainRows::parse(spec)?;
    }
    ensure!(
        p.split_dir.as_deref() == Some(plan.split_dir.as_path())
            && p.val == plan.val_file
            && p.train == expected_train
            && p.cal.is_none()
            && p.forbid_test.is_none()
            && p.schema == schema
            && p.out == out
            && a.run.on_checkpoint_cmd.is_none()
            && a.run.s3_backup.is_none(),
        "A candidate's settings changed the data, output, or hooks climb sets"
    );
    Ok((a.run, a.max_len))
}

/// Refuse a probe candidate that cannot fit on frozen embeddings.
fn check_probe_spec(probe: &ProbeSpec) -> Result<()> {
    let spec = ModelSpec::locate(probe.checkpoint(), None)?;
    if matches!(spec.family, Checkpoint::AutoRoute | Checkpoint::Remote) {
        bail!(
            "A probe reads one local model's embeddings, not `{}`",
            probe.checkpoint()
        );
    }
    let tw = probe.teacher_weight();
    ensure!(
        tw.is_finite() && (0.0..=1.0).contains(&tw),
        "`teacher_weight` must be between 0 and 1, not {tw}"
    );
    if let Some(spec_str) = probe.max_train_rows() {
        MaxTrainRows::parse(spec_str)?;
    }
    Ok(())
}

/// Refuse a fine-tune that `finetune run` would refuse, or whose model could not be scored.
fn check_fine_tune(c: &Candidate, plan: &ClimbPlan) -> Result<()> {
    let map = c.finetune.as_ref().context("not a fine-tune")?;
    let (args, max_len) = finetune_args(
        map,
        c.schema.as_deref(),
        c.data_variant.as_deref(),
        plan,
        Path::new("."),
    )?;
    // The wheels change nothing that is checked here.
    let opts = crate::finetune::prepare_options(&args.prepare, CudaBackend::Cpu, max_len)?;
    crate::finetune::check_training_setup(&opts).map(drop)
}

/// `climb init` options.
pub struct InitOptions {
    pub split_dir: PathBuf,
    pub schema: PathBuf,
    pub out: PathBuf,
    /// More encoders to fine-tune (and score, when they have a task head).
    pub candidates: Vec<String>,
    pub force: bool,
    /// GPU price per hour the plan prices training at; the default rate without one.
    pub gpu_hourly_usd: Option<f64>,
    pub objective: Metric,
    pub constraints: Vec<Constraint>,
    /// Include a frozen-embedding probe screening stage before fine-tuning.
    pub probe: bool,
    /// Named training data variants (`name -> path`) declared at the plan level.
    pub data_variants: Vec<(String, PathBuf)>,
    /// Include a 10% / 30% / 100% learning curve stage over training rows.
    pub learning_curve: bool,
}

/// Stock encoders by the name `-c` takes, and whether a starter plan fine-tunes them.
const ENCODERS: [(Checkpoint, &str, bool); 9] = [
    (Checkpoint::English, "english", false),
    (Checkpoint::Multilingual, "multilingual", false),
    (Checkpoint::TypedDecisions, "typed-decisions", true),
    (Checkpoint::ModernBertZeroShot, "modernbert-zeroshot", false),
    (Checkpoint::DebertaV3ZeroShot, "deberta-v3", true),
    (Checkpoint::ModernBertNli, "modernbert-nli", true),
    (Checkpoint::EuroBert, "eurobert", true),
    (Checkpoint::NeoBert, "neobert", false),
    (Checkpoint::MiniLmNli, "minilm-nli", false),
];

/// `climb init`: write a starter plan, and say what is in it. Stage 0 scores the installed
/// encoders zero-shot; stage 1 fine-tunes the strong ones and `--candidate`s at the shortest
/// `max_len` that holds the p95 training text; stage 2 tries recipes on the best two; stage 3,
/// with a cal split to fit on, pools the best three into an ensemble and fits deferral policies
/// on the champion.
pub fn init(o: &InitOptions) -> Result<String> {
    if o.out.exists() && !o.force {
        bail!("{} exists; pass --force to overwrite it", o.out.display());
    }
    let questions = crate::load_questions_from_file(&o.schema)?;
    refuse_test_leakage(&Value::Null, &o.split_dir, &questions, None)?;
    let train = o.split_dir.join("train.jsonl");
    let train = BTreeMap::from([("train".to_string(), read_dataset_items(&train, &questions)?)]);
    let p95 = DatasetVerifier::verify_splits(
        &DatasetVerifyConfig::default(),
        &train,
        &questions,
        None,
        None,
    )?
    .tokenizer
    .state_tokens_p95;
    // As in `climb run`, val decides whether the models give sets.
    let val = o.split_dir.join("val.jsonl");
    let label_sets = val.exists()
        && has_label_sets(
            &read_dataset_items(&val, &questions)?,
            &questions,
            SETS_FOR_FINETUNE,
        );
    let gpu = crate::gpu::gpus().into_iter().next();
    let batch = gpu
        .as_ref()
        .map_or(8, |g| crate::gpu::advise(g).train_batch_size);

    let mut specs: Vec<(String, bool)> = ENCODERS
        .iter()
        .filter(|(c, _, _)| crate::model::native::native_available(*c))
        .map(|&(_, name, tune)| (name.to_string(), tune))
        .collect();
    for c in &o.candidates {
        match specs.iter_mut().find(|(s, _)| s == c) {
            Some(s) => s.1 = true,
            None => specs.push((c.clone(), true)),
        }
    }
    let (mut baselines, mut probes, mut finetunes) = (Vec::new(), Vec::new(), Vec::new());
    for (spec, tune) in &specs {
        if ModelSpec::resolve(spec, None).is_ok() {
            baselines.push(Candidate {
                id: format!("zs_{}", slug(spec)),
                eval: Some(spec.clone()),
                probe: None,
                finetune: None,
                schema: None,
                data_variant: None,
            });
        }
        if o.probe
            && ModelSpec::locate(spec, None)
                .is_ok_and(|m| !matches!(m.family, Checkpoint::AutoRoute | Checkpoint::Remote))
        {
            probes.push(Candidate {
                id: format!("probe_{}", slug(spec)),
                eval: None,
                probe: Some(ProbeSpec::Checkpoint(spec.clone())),
                finetune: None,
                schema: None,
                data_variant: None,
            });
        }
        if *tune {
            let located = ModelSpec::locate(spec, None)?;
            let limit = located.family.context_window().min(
                crate::finetune::position_limit(&located.base_weights_dir()).unwrap_or(usize::MAX),
            );
            let mut candidate = sized(spec, limit, p95, batch);
            if label_sets && let Some(settings) = &mut candidate.finetune {
                settings.insert("multi_label".into(), json!(true));
            }
            finetunes.push(candidate);
        }
    }
    if baselines.is_empty() && probes.is_empty() && finetunes.is_empty() {
        bail!(
            "No encoders installed to climb with. Download one (`lemmata models download eurobert`) or name one with --candidate"
        );
    }
    let mut data_variants = BTreeMap::new();
    for (name, path) in &o.data_variants {
        ensure!(
            data_variants.insert(name.clone(), path.clone()).is_none(),
            "--data-variant names `{name}` twice"
        );
    }
    let mut summary = term::pass(
        &format!(
            "Wrote {}: {} zero-shot baselines and {} fine-tunes, sized for a p95 of {p95} tokens, batch {batch} on {}",
            o.out.display(),
            baselines.len(),
            finetunes.len(),
            gpu.as_ref().map_or("the CPU", |g| g.name.as_str())
        ),
        ColorMode::for_stdout(),
    );
    if !probes.is_empty() {
        summary += &format!(
            ". {} frozen-embedding probe(s) screen backbones before fine-tuning",
            probes.len()
        );
    }
    if !data_variants.is_empty() {
        summary += &format!(
            ". {} named data variant(s) share val/cal/test ({})",
            data_variants.len(),
            data_variants.keys().cloned().collect::<Vec<_>>().join(", ")
        );
    }
    if o.learning_curve {
        summary += ". Includes a 10% / 30% / 100% learning curve stage";
    }
    if label_sets {
        summary += ". At least 1 in 20 gold labels of val is a set, so each fine-tune learns sets (multi_label)";
    }
    let mut stages = vec![Stage {
        name: "baselines".into(),
        candidates: baselines,
        ..Stage::default()
    }];
    if !probes.is_empty() {
        stages.push(Stage {
            name: "probe".into(),
            candidates: probes,
            ..Stage::default()
        });
    }
    let variant_names: Vec<String> = data_variants.keys().cloned().collect();
    stages.push(Stage {
        name: "backbone_x_context".into(),
        candidates: finetunes,
        data_variants: variant_names,
        ..Stage::default()
    });
    stages.push(Stage {
        name: "recipe".into(),
        top_k_from_previous: Some(2),
        vary: BTreeMap::from([
            ("method".into(), vec![json!("lora"), json!("dora")]),
            ("rank".into(), vec![json!(8), json!(16)]),
        ]),
        ..Stage::default()
    });
    if o.learning_curve {
        stages.push(Stage {
            name: "learning_curve".into(),
            top_k_from_previous: Some(1),
            learning_curve: vec![10.0, 30.0, 100.0],
            ..Stage::default()
        });
    }
    let mut plan = ClimbPlan {
        version: PLAN_VERSION,
        split_dir: o.split_dir.clone(),
        schema: o.schema.clone(),
        ledger: default_ledger(),
        rates: Rates {
            gpu_hourly_usd: o.gpu_hourly_usd.unwrap_or(ledger::DEFAULT_GPU_HOURLY_USD),
            ..Rates::default()
        },
        objective: o.objective,
        constraints: o.constraints.clone(),
        slice_by: None,
        confirm_fraction: None,
        data_variants,
        val_file: None,
        variant_train_files: BTreeMap::new(),
        unknown: Map::new(),
        stages,
    };
    plan.resolve_data_variants()?;
    refuse_test_leakage_with_variants(
        &Value::Null,
        &plan.split_dir,
        &questions,
        None,
        &plan.variant_train_files,
    )?;
    if plan.split("cal").is_some() {
        plan.stages.push(Stage {
            name: "ensemble_and_defer".into(),
            ensemble_top_k: Some(3),
            defer_targets: vec![0.90, 0.95, 0.98],
            ..Stage::default()
        });
    } else {
        summary += ". No ensemble or deferral stage: those are fit on cal.jsonl, and there is none";
    }
    if let Some(val) = plan.split("val") {
        let items = read_dataset_items(&val, &questions)?;
        let groups = items.iter().enumerate().map(|(row, i)| cluster_key(i, row));
        let groups = groups.collect::<BTreeSet<_>>().len();
        if groups >= CONFIRM_MIN_GROUPS {
            plan.confirm_fraction = Some(CONFIRM_FRACTION);
            summary += &format!(
                ". {:.0}% of val confirms the champion and ranks nothing (confirm_fraction)",
                CONFIRM_FRACTION * 100.0
            );
        }
        bench::check_metrics(&plan, &questions, &items)?;
    }
    plan.check_fine_tunes()?;
    if let Some(dir) = o.out.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    plan.rates.validate()?;
    write_output(&o.out, serde_json::to_string_pretty(&plan)? + "\n")?;
    Ok(summary)
}

/// `hf:org/Name-v2` or `models/name` → `name_v2`.
fn slug(spec: &str) -> String {
    spec.rsplit(['/', ':'])
        .next()
        .unwrap_or(spec)
        .to_lowercase()
        .replace(|c: char| !c.is_ascii_alphanumeric(), "_")
}

/// A stage-1 fine-tune of `spec`: the shortest `max_len` that holds the p95 text, up to `limit`
/// tokens; head-tail chunking when even that cuts it; a batch that fits the GPU at that length.
fn sized(spec: &str, limit: usize, p95: usize, batch: usize) -> Candidate {
    let max_len = [512, 1024, 2048, 4096, 8192]
        .into_iter()
        .find(|&l| l >= p95)
        .unwrap_or(8192)
        .min(limit);
    let cut = p95 > max_len;
    let batch_size = (batch * 512 / max_len).max(1);
    let len = if max_len >= 1024 {
        format!("{}k", max_len / 1024)
    } else {
        max_len.to_string()
    };
    let finetune = json!({
        "checkpoint": spec,
        "max_len": max_len,
        "chunk_strategy": if cut { "head-tail" } else { "truncate-prefix" },
        "class_weights": "auto",
        "method": "lora",
        "rank": 16,
        "batch_size": batch_size,
        "grad_accum": (batch * 2 / batch_size).max(1),
    });
    Candidate {
        id: format!("{}_{}{len}", slug(spec), if cut { "ht" } else { "tp" }),
        eval: None,
        probe: None,
        finetune: finetune.as_object().cloned(),
        schema: None,
        data_variant: None,
    }
}

/// `climb run` options.
pub struct RunOptions {
    pub plan: PathBuf,
    pub budget_usd: Option<f64>,
    pub max_hours: Option<f64>,
    pub resume: bool,
    pub cpu: bool,
    pub smoke_test: bool,
    /// GPU price per hour in place of the plan's.
    pub gpu_hourly_usd: Option<f64>,
    /// Score a model that trained on rows which judge it, and record that it did.
    pub allow_leakage: bool,
    /// Run a 10% / 30% / 100% learning curve on the selected candidate if the plan has none.
    pub learning_curve: bool,
    /// Fine-tunes train on a provider's machines, several at a time. Without it, they train on this
    /// host, one after another.
    pub remote: Option<Remote>,
}

/// How `climb run` ended.
pub enum ClimbOutcome {
    /// Every stage ran.
    Done,
    /// Stopped cleanly before a candidate, by `--budget-usd` or `--max-hours`.
    Stopped(String),
    /// Training stopped at a checkpoint (a Spot interruption or a signal); `--resume` goes on.
    Interrupted { checkpoints: PathBuf },
}

/// Run options plus the progress display mode forwarded through climb stages.
pub(super) struct RunCtx<'a> {
    pub opts: &'a RunOptions,
    pub progress: ProgressMode,
}

/// `climb run`: each stage's candidates in order, skipping those the ledger has. A step that
/// fails is reported and the climb goes on; the run then fails, listing them, and `--resume`
/// tries them again.
pub fn run(opts: &RunOptions) -> Result<ClimbOutcome> {
    run_with_progress(opts, ProgressMode::Auto)
}

/// [`run`] with an explicit `--progress` mode forwarded to local and remote training dashboards.
pub fn run_with_progress(opts: &RunOptions, progress: ProgressMode) -> Result<ClimbOutcome> {
    let mut b = Bench::load(&opts.plan)?;
    if opts.learning_curve && b.plan.stages.iter().all(|s| s.learning_curve.is_empty()) {
        let last_trainable = b.plan.stages.iter().rposition(|s| {
            s.candidates
                .iter()
                .any(|c| c.finetune.is_some() || c.probe.is_some())
                || s.top_k_from_previous.is_some_and(|k| k > 0)
        });
        let Some(last_trainable) = last_trainable else {
            bail!(
                "--learning-curve needs at least one `finetune` or `probe` candidate in {}",
                opts.plan.display()
            );
        };
        let lc_stage = Stage {
            name: "learning_curve".into(),
            top_k_from_previous: Some(1),
            learning_curve: vec![10.0, 30.0, 100.0],
            ..Stage::default()
        };
        b.plan.stages.insert(last_trainable + 1, lc_stage);
    }
    if let Some(remote) = &opts.remote {
        remote.check(b.plan.objective)?;
    }
    // Not in `load`: `board`, `diff`, and `finalize` need no base weights on this machine.
    b.plan.check_fine_tunes()?;
    let idle = |s: &Stage| {
        s.candidates.is_empty()
            && s.top_k_from_previous.is_none()
            && s.ensemble_top_k.is_none()
            && s.defer_targets.is_empty()
            && s.learning_curve.is_empty()
    };
    ensure!(
        !b.plan.stages.iter().all(idle),
        "The plan {} runs nothing: give one of its `stages` some `candidates`",
        opts.plan.display()
    );
    let listed: Vec<&Candidate> = b.plan.stages.iter().flat_map(|s| &s.candidates).collect();
    let mut same: BTreeMap<String, BTreeSet<&str>> = BTreeMap::new();
    for c in &listed {
        let model = json!([c.eval, c.probe, c.finetune, c.schema, c.data_variant]).to_string();
        same.entry(model).or_default().insert(&c.id);
    }
    for ids in same.into_values().filter(|ids| ids.len() > 1) {
        eprintln!(
            "{}",
            term::warn(
                &format!(
                    "{} are one model with the same settings. Each is trained and scored on its own, and counts as a trial",
                    Vec::from_iter(ids).join(" and ")
                ),
                ColorMode::for_stderr()
            )
        );
    }
    if b.label_sets
        && listed
            .iter()
            .any(|c| c.eval.as_deref().is_some_and(is_stock))
    {
        println!(
            "  Each stock model is asked for sets, because at least half of the gold labels of val are sets, or the plan uses micro_f1. Pass --multi-label where you serve one"
        );
    }
    if listed
        .iter()
        .any(|c| c.finetune.is_some() || c.probe.is_some())
    {
        b.own_leaks = b.leaks_of_fine_tunes(opts.allow_leakage)?;
    }
    if let Some(rate) = opts.gpu_hourly_usd {
        b.plan.rates.gpu_hourly_usd = rate;
        b.plan.rates.validate()?;
    }
    // Fit on val, they would be scored on the rows they were fit to.
    let fits = |s: &&Stage| s.ensemble_top_k.is_some() || !s.defer_targets.is_empty();
    if let (None, Some(stage)) = (&b.cal, b.plan.stages.iter().find(fits)) {
        bail!(
            "Stage {} fits ensemble weights or deferral policies on cal.jsonl, and {} has none. Split again with a cal part (`lemmata dataset split`), or take `ensemble_top_k` and `defer_targets` out of the plan.",
            stage.name,
            b.plan.split_dir.display()
        );
    }
    // After the checks: a climb that is refused leaves no file.
    let _lock = lock(&b.plan)?;
    let mut failed = Vec::new();
    let ctx = RunCtx { opts, progress };
    let outcome = run_stages(&b, &ctx, &mut failed)?;
    if matches!(outcome, ClimbOutcome::Done) {
        println!("{}", b.closing()?);
    }
    if failed.is_empty() {
        return Ok(outcome);
    }
    let list = format!(
        "{} step(s) failed; fix them and `climb run --resume` runs them again:\n  {}",
        failed.len(),
        failed.join("\n  ")
    );
    match outcome {
        ClimbOutcome::Done => bail!("{list}"),
        ClimbOutcome::Stopped(why) => Ok(ClimbOutcome::Stopped(format!("{why}\n{list}\n"))),
        interrupted => Ok(interrupted),
    }
}

/// Lets one `climb run` at a time work in `climb/`: a second one would score each candidate again,
/// and pay for each fine-tune again. The lock ends with the file.
fn lock(plan: &ClimbPlan) -> Result<File> {
    let dir = climb_dir(plan);
    std::fs::create_dir_all(&dir).with_context(|| format!("Cannot create {}", dir.display()))?;
    let path = dir.join(".lock");
    let file = File::create(&path).with_context(|| format!("Cannot write {}", path.display()))?;
    match file.try_lock() {
        Ok(()) => Ok(file),
        Err(TryLockError::WouldBlock) => bail!(
            "Another `lemmata climb run` works in {}. Let it end, or put the `ledger` of this plan into another directory.",
            dir.display()
        ),
        Err(TryLockError::Error(e)) => {
            Err(e).with_context(|| format!("Cannot lock {}", path.display()))
        }
    }
}

/// Whose machines a climb rents. `remote_job.json` does not say it.
// ponytail: aws is the only provider. A second one has to write its name into that file.
const RENTED_FROM: &str = "aws";

/// Refuse to train a run here while the machine that an earlier climb rented for it may still run:
/// the run would be paid twice.
fn refuse_rented(plan: &ClimbPlan, run_id: &str) -> Result<()> {
    let dir = run_dir(plan, run_id);
    if finished(plan, run_id).is_some() {
        return Ok(());
    }
    if let Some(id) = job_that_may_run(&dir, RENTED_FROM)? {
        bail!(
            "An earlier climb gave {run_id} to a rented machine, as job {id}. It may still train there, and cost money. Pass --provider again to go on with it. To train here, run `lemmata provider {RENTED_FROM} kill {id}`, and delete {}.",
            dir.join(LAUNCHED_FILE).display()
        );
    }
    if let Some(id) = open_launch(plan, run_id)? {
        bail!(
            "An earlier climb asked for a machine for {run_id}, as job {id}, and nothing says that it is off. It may still run, and cost money. To train here, run `lemmata provider {RENTED_FROM} kill {id}` first."
        );
    }
    Ok(())
}

/// What `--budget-usd` covers, in the budget ledger: every climb with this run ledger. An edited
/// plan has other run ids, and no new budget. The budget ledger moves with this directory, so the
/// path is the plan's own, without its `./`.
fn budget_scope(plan: &ClimbPlan) -> String {
    let path = plan.ledger.components();
    let path = path.filter(|c| matches!(c, Component::Normal(_)));
    ledger::content_id("climb", &path.collect::<PathBuf>())
}

/// A candidate that a stage runs.
struct Due {
    run_id: String,
    cand: Candidate,
    /// The seed that `cand` trains with, when the stage has `seeds`.
    seed: Option<u64>,
    /// `cand` before its seed.
    recipe: Candidate,
    /// The run that `cand` refines.
    parent: Option<String>,
    /// Percentage from a `learning_curve` stage (e.g. `10.0`, `30.0`, `100.0`).
    learning_curve_pct: Option<f64>,
}

fn run_stages(b: &Bench, ctx: &RunCtx<'_>, failed: &mut Vec<String>) -> Result<ClimbOutcome> {
    let opts = ctx.opts;
    let plan = &b.plan;
    // A result depends on the candidate, the splits, the schema, smoke-test training, and what
    // the model reads.
    let sha = |name: &str| plan.split(name).map(|p| file_sha256_hex(&p)).transpose();
    let variant_shas: BTreeMap<String, String> = plan
        .variant_train_files
        .iter()
        .map(|(k, p)| Ok((k.clone(), file_sha256_hex(p)?)))
        .collect::<Result<_>>()?;
    let inputs = json!({
        "train": sha("train")?,
        "val": b.val.sha,
        "cal": sha("cal")?,
        "schema": file_sha256_hex(&plan.schema)?,
        "smoke_test": opts.smoke_test,
        // What the model reads: the item transform, and a global --max-len.
        "transform": crate::datasource::trajectory::item_transform().record(),
        "max_len": crate::model::native::max_len_override(),
    });
    let key = |c: &Candidate| {
        let v_sha = c.data_variant.as_deref().and_then(|v| variant_shas.get(v));
        let id = match (&c.schema, v_sha) {
            (None, None) => ledger::content_id(&c.id, &(c, &inputs)),
            (Some(path), None) => ledger::content_id(&c.id, &(c, &inputs, &b.wordings[path].sha)),
            (None, Some(vs)) => ledger::content_id(&c.id, &(c, &inputs, vs)),
            (Some(path), Some(vs)) => {
                ledger::content_id(&c.id, &(c, &inputs, &b.wordings[path].sha, vs))
            }
        };
        match b.label_sets && c.eval.as_deref().is_some_and(is_stock) {
            // An older lemmata asked it for one label. That run does not stand for this one.
            true => ledger::content_id(&c.id, &(id, "label sets")),
            false => id,
        }
    };
    if !opts.resume {
        let records = ledger::read(&plan.ledger)?;
        let done = plan
            .stages
            .iter()
            .flat_map(|s| {
                s.listed()
                    .into_iter()
                    .flat_map(|(c, _)| seeded(&c, &s.seeds))
            })
            .filter(|(_, c)| records.iter().any(|r| r.run_id == key(c)))
            .count();
        if done > 0 {
            bail!(
                "{done} of this plan's candidates are already in {}. Pass --resume to skip them and go on.",
                plan.ledger.display()
            );
        }
    }
    let started = Instant::now();
    let mut previous: Vec<String> = Vec::new();
    for stage in &plan.stages {
        let mut todo: Vec<(Candidate, Option<String>, Option<f64>)> = stage
            .listed()
            .into_iter()
            .map(|(c, pct)| (c, None, pct))
            .collect();
        if let Some(k) = stage.top_k_from_previous {
            let records = ledger::read(&plan.ledger)?;
            let parents = parents(b, &records, &previous, k, opts.smoke_test);
            for p in parents.iter().skip(1) {
                // Each one's own line said how it ranked. This says whether the order means much.
                let verdict = b.verdict(&parents[0], p, &b.val, parents.len())?;
                println!(
                    "  {} advances with {} ({verdict})",
                    p.run_id, parents[0].run_id
                );
            }
            todo.extend(refinements(&parents, stage));
        }
        let mut runs: Vec<Due> = todo
            .into_iter()
            .flat_map(|(recipe, parent, learning_curve_pct)| {
                let seeds = seeded(&recipe, &stage.seeds).into_iter();
                seeds.map(move |(seed, cand)| Due {
                    run_id: key(&cand),
                    cand,
                    seed,
                    recipe: recipe.clone(),
                    parent: parent.clone(),
                    learning_curve_pct,
                })
            })
            .collect();
        // A candidate that is listed twice is one run.
        let mut seen = BTreeSet::new();
        runs.retain(|r| seen.insert(r.run_id.clone()));
        if runs.is_empty() && stage.ensemble_top_k.is_none() && stage.defer_targets.is_empty() {
            let reason = if stage.top_k_from_previous.is_some() {
                "no eligible finetune or probe parents resolved from the previous stage"
            } else {
                "stage has no runnable candidates"
            };
            eprintln!(
                "{}",
                term::warn(
                    &format!(
                        "Stage '{}' resolved to 0 candidates ({reason}); skipping.",
                        stage.name
                    ),
                    ColorMode::for_stderr()
                )
            );
        }
        let records = ledger::read(&plan.ledger)?;
        let known = |id: &str| records.iter().find(|r| r.run_id == id);
        for run in &mut runs {
            let old = known(&run.run_id);
            if opts.remote.is_none() && run.cand.finetune.is_some() && old.is_none() {
                refuse_rented(plan, &run.run_id)?;
            }
            // Other weights at the path of an `eval` candidate are another model, and another trial.
            if let Some(old) = old.filter(|_| run.cand.eval.is_some())
                && let Some(now) = changed(old, &plan.ledger)
            {
                run.run_id = ledger::content_id(&run.cand.id, &(&old.run_id, now));
                if known(&run.run_id).is_none() {
                    println!(
                        "  {} changed since {} scored it, so {} is scored again, as a new trial",
                        old.model_spec, old.run_id, run.cand.id
                    );
                }
            }
        }
        if !runs.is_empty() {
            previous = runs.iter().map(|r| r.run_id.clone()).collect();
        }
        if opts.remote.is_some() {
            // What is not trained comes first: it shows a problem with the data before a machine
            // is paid.
            runs.sort_by_key(|r| r.cand.finetune.is_some());
        }
        let mut rented: Option<Rented> = None;
        for run in &runs {
            let (run_id, cand) = (&run.run_id, &run.cand);
            let mut records = ledger::read(&plan.ledger)?;
            if let Some(known) = records.iter().find(|r| r.run_id == *run_id) {
                println!("  - {}: already in the ledger", cand.id);
                if plan.objective.of(known).is_none() {
                    // An older lemmata scored it, or the plan had another `slice_by`.
                    eprintln!(
                        "{}",
                        term::warn(
                            &format!(
                                "{run_id} has no {}, so it is not ranked. To score it again, delete its line from {} and pass --resume. A model that is trained is not trained again",
                                plan.objective,
                                plan.ledger.display()
                            ),
                            ColorMode::for_stderr()
                        )
                    );
                }
                continue;
            }
            let done = secs_on_disk(b, opts, &records, run_id);
            let mut model = None;
            if let Some(remote) = opts.remote.as_ref().filter(|_| cand.finetune.is_some()) {
                // The first fine-tune that is due takes the others of its stage along.
                if rented.is_none() {
                    let elapsed = started.elapsed().as_secs_f64() / 3600.0;
                    if let Some(hours) = opts.max_hours.filter(|h| h - elapsed < 0.05) {
                        return Ok(ClimbOutcome::Stopped(format!(
                            "Stopped before {}: {elapsed:.2} h of --max-hours {hours} are over.",
                            cand.id
                        )));
                    }
                    // The provider adds what the budget ledger has.
                    let here = spent_here(&records);
                    let limits = DispatchOpts {
                        max_hours: opts.max_hours.map(|h| h - elapsed),
                        budget_usd: opts.budget_usd.map(|usd| (usd - here).max(0.0)),
                        budget_scope: budget_scope(plan),
                        ..remote.dispatch.clone()
                    };
                    rented = Some(remote.train(b, ctx, stage, &runs, &limits, failed)?);
                    records = ledger::read(&plan.ledger)?;
                }
                model = rented.as_mut().and_then(|r| r.models.remove(run_id));
                if model.is_none() {
                    // Its record, or what was printed about it, says why.
                    continue;
                }
            } else if let Some(why) = stop_reason(b, opts, run, &records, done, started)? {
                return Ok(ClimbOutcome::Stopped(why));
            }
            println!("\n==> {}: {}", stage.name, cand.id);
            if model.is_none() && !opts.resume && checkpoint(plan, run_id).exists() {
                println!(
                    "  Its training was interrupted before. Without --resume it starts again from the first step."
                );
            }
            // The part of them that earlier attempts on this host were billed for. A climb that was
            // killed left no record of its last attempt.
            let here = earlier_attempts(&records, run_id).filter(|r| r.config["jobs"].is_null());
            let held = done.min(here.map(wall_secs).sum());
            let attempt = Instant::now();
            let (trained, paid) = match model {
                Some(m) => (Some(m.outcome), m.paid),
                // A climb that rented machines was killed before it could score this model.
                None if opts.resume && finished(plan, run_id).is_some() => {
                    let budget = BudgetLedger::new(BUDGET_LEDGER_FILE);
                    (None, paid_for_model(plan, &budget, RENTED_FROM, run_id)?)
                }
                // This host trains it now, so its model is not that of the last launch.
                None => {
                    let launch = run_dir(plan, run_id).join(LAUNCHED_FILE);
                    if launch.exists() {
                        std::fs::remove_file(&launch)
                            .with_context(|| format!("Cannot delete {}", launch.display()))?;
                    }
                    (None, None)
                }
            };
            let mut rec = match run_candidate(b, ctx, run, &stage.name, trained) {
                Ok(ControlFlow::Continue(mut rec)) => {
                    let usd = paid.as_ref().map(|p| p.usd);
                    add_interrupted_attempts(&mut rec, held, usd, &records, &plan.rates);
                    rec
                }
                Ok(ControlFlow::Break(checkpoints)) => {
                    // train.py's count since it first started. Without a new one, climb's clock.
                    let artifacts = run_dir(plan, run_id).join("artifacts");
                    let total = LedgerRecord::from_finetune("", "", &artifacts, &plan.rates)
                        .ok()
                        .and_then(|m| m.training)
                        .map_or(0.0, |t| t.wall_secs);
                    let secs = if total > held {
                        total - held
                    } else {
                        attempt.elapsed().as_secs_f64()
                    };
                    let config =
                        json!({"stage": stage.name, "candidate": cand, "checkpoint_secs": total});
                    let training = on_this_host(secs, &plan.rates);
                    record_spend(b, "climb_interrupted", run, training, config)?;
                    return Ok(ClimbOutcome::Interrupted { checkpoints });
                }
                Err(e) => {
                    if cand.finetune.is_some() {
                        let mut config = json!({"stage": stage.name, "candidate": cand, "error": format!("{e:#}")});
                        let training = match &paid {
                            Some(p) => p.training(&mut config),
                            None => on_this_host(attempt.elapsed().as_secs_f64(), &plan.rates),
                        };
                        record_spend(b, "climb_failed", run, training, config)?;
                    }
                    failed_step(failed, &cand.id, &e);
                    crate::model::native::release_models();
                    continue;
                }
            };
            if let Some(seed) = run.seed {
                rec.config["candidate"] = serde_json::to_value(&run.recipe)?;
                rec.config["recipe"] = json!(key(&run.recipe));
                rec.config["seed"] = json!(seed);
                // How many the recipe gets, for a board that is read before all are trained.
                rec.config["seeds"] = json!(stage.seeds.len());
            }
            if let Some(p) = &paid {
                p.note(&mut rec.config);
            }
            rec.search_trials_count = Some(b.trials(&records).count() + 1);
            ledger::append(&plan.ledger, &rec)?;
            crate::model::native::release_models();
            b.check_measured(&rec)?;
            println!("{}", b.progress(&cand.id, &rec, &records));
        }
        if let Some(stop) = rented.and_then(|r| r.stop) {
            return Ok(stop);
        }
        if let Some(k) = stage.ensemble_top_k
            && let Some(why) =
                ensemble_top_k(b, opts, &stage.name, k, started).unwrap_or_else(|e| {
                    failed_step(failed, &format!("ensemble_top{k}"), &e);
                    None
                })
        {
            return Ok(ClimbOutcome::Stopped(why));
        }
        for &target in &stage.defer_targets {
            let why = defer_on_champion(b, opts, target, started).unwrap_or_else(|e| {
                failed_step(failed, &format!("defer{:.0}", target * 100.0), &e);
                None
            });
            if let Some(why) = why {
                return Ok(ClimbOutcome::Stopped(why));
            }
        }
    }
    Ok(ClimbOutcome::Done)
}

/// Strip the `mock:` provenance prefix when resolving a stored `model_spec` back into a model
/// spec or file path.
pub(super) fn strip_mock(spec: &str) -> &str {
    spec.strip_prefix("mock:").unwrap_or(spec)
}

/// The best `k` recipes among the fine-tunes of `previous`, or among its `probe` runs when the
/// previous stage screened backbones on frozen embeddings. Seeded recipe groups are resolved by
/// their seed mean and match `previous` whenever any seed in the group belongs to `previous`.
fn parents(
    b: &Bench,
    records: &[LedgerRecord],
    previous: &[String],
    k: usize,
    include_smoke_tests: bool,
) -> Vec<LedgerRecord> {
    let ranked = if include_smoke_tests {
        b.ranked_for_smoke_test(records)
    } else {
        b.ranked(records)
    };
    let in_previous = |r: &LedgerRecord| -> bool {
        previous.contains(&r.run_id)
            || r.seeds
                .as_ref()
                .is_some_and(|s| s.run_ids.iter().any(|id| previous.contains(id)))
            || r.config["recipe"]
                .as_str()
                .is_some_and(|rec| previous.iter().any(|p| p == rec))
    };
    let mut ft: Vec<LedgerRecord> = ranked
        .iter()
        .filter(|r| r.kind == "finetune" && in_previous(r))
        .cloned()
        .collect();
    if !ft.is_empty() {
        ft.truncate(k);
        return ft;
    }
    let mut probes: Vec<LedgerRecord> = ranked
        .into_iter()
        .filter(|r| r.kind == "probe" && in_previous(r))
        .collect();
    probes.truncate(k);
    probes
}

/// Each of `parents` under every combination of the stage's `vary`, `schemas`, `data_variants`,
/// and `learning_curve`, with its run id and optional learning-curve percentage.
fn refinements(
    parents: &[LedgerRecord],
    stage: &Stage,
) -> Vec<(Candidate, Option<String>, Option<f64>)> {
    let mut out = Vec::new();
    for p in parents {
        if let Ok(parent) = serde_json::from_value::<Candidate>(p.config["candidate"].clone()) {
            let children = if p.kind == "probe" {
                if is_probe_learning_curve(stage) {
                    probe_learning_curve_from(&parent, stage)
                } else {
                    let cp = parent
                        .probe
                        .as_ref()
                        .map(ProbeSpec::checkpoint)
                        .unwrap_or_else(|| strip_mock(p.model_spec.as_str()));
                    promoted_from_probe(&parent, cp, stage)
                }
            } else {
                varied(&parent, stage)
            };
            out.extend(
                children
                    .into_iter()
                    .map(|(c, pct)| (c, Some(p.run_id.clone()), pct)),
            );
        }
    }
    out
}

/// The fine-tune `c` once per seed, each with its seed, or `c` alone without `seeds`.
fn seeded(c: &Candidate, seeds: &[u64]) -> Vec<(Option<u64>, Candidate)> {
    match &c.finetune {
        Some(map) if !seeds.is_empty() => seeds
            .iter()
            .map(|&seed| {
                let mut map = map.clone();
                map.insert("seed".into(), json!(seed));
                let id = format!("{}_seed-{seed}", c.id);
                let finetune = Some(map);
                let own = c.clone();
                (
                    Some(seed),
                    Candidate {
                        id,
                        finetune,
                        ..own
                    },
                )
            })
            .collect(),
        _ => vec![(None, c.clone())],
    }
}

/// `c`, and `c` again with each of `schemas`.
fn worded(c: &Candidate, schemas: &[PathBuf]) -> Vec<Candidate> {
    let other = |path: &PathBuf| {
        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        let id = format!("{}_schema-{stem}", c.id);
        Candidate {
            id: id.replace(|c| !id_char(c), "_"),
            schema: Some(path.clone()),
            ..c.clone()
        }
    };
    let others = schemas
        .iter()
        .filter(|path| c.schema.as_ref() != Some(path));
    std::iter::once(c.clone())
        .chain(others.map(other))
        .collect()
}

/// Expands a trainable candidate across `variants` when the candidate has not pinned its own
/// `data_variant`.
fn varianted(c: &Candidate, variants: &[String]) -> Vec<Candidate> {
    if variants.is_empty() || c.eval.is_some() || c.data_variant.is_some() {
        return vec![c.clone()];
    }
    variants
        .iter()
        .map(|v| {
            let id = format!("{}_data-{v}", c.id).replace(|ch| !id_char(ch), "_");
            Candidate {
                id,
                data_variant: Some(v.clone()),
                ..c.clone()
            }
        })
        .collect()
}

fn lc_suffix(pct: f64) -> String {
    let label = if (pct - pct.round()).abs() < 1e-9 {
        format!("{}", pct.round() as u64)
    } else {
        format!("{pct}")
    };
    format!("rows-{label}pct").replace(|c| !id_char(c), "_")
}

fn lc_max_train_rows(pct: f64) -> Option<String> {
    if (pct - 100.0).abs() < 1e-9 {
        None
    } else {
        Some(MaxTrainRows::Percent(pct).canonical())
    }
}

/// Expands a trainable candidate across learning-curve percentages (e.g. `[10, 30, 100]`).
fn apply_learning_curve(c: &Candidate, curve: &[f64]) -> Vec<(Candidate, Option<f64>)> {
    if curve.is_empty() || c.eval.is_some() {
        return vec![(c.clone(), None)];
    }
    curve
        .iter()
        .map(|&pct| {
            let id = format!("{}_{}", c.id, lc_suffix(pct));
            let spec = lc_max_train_rows(pct);
            let next = if let Some(map) = &c.finetune {
                let mut m = map.clone();
                match spec {
                    Some(s) => {
                        m.insert("max_train_rows".into(), json!(s));
                    }
                    None => {
                        m.remove("max_train_rows");
                    }
                }
                Candidate {
                    id,
                    finetune: Some(m),
                    ..c.clone()
                }
            } else if let Some(probe) = &c.probe {
                Candidate {
                    id,
                    probe: Some(probe.with_max_train_rows(spec)),
                    ..c.clone()
                }
            } else {
                c.clone()
            };
            (next, Some(pct))
        })
        .collect()
}

/// True when a `top_k_from_previous` stage specifies only a learning curve on a `probe` parent
/// (no `finetune_defaults` and no fine-tune `vary`), so it should run a probe learning curve
/// instead of unexpectedly converting the probe into GPU fine-tunes.
fn is_probe_learning_curve(stage: &Stage) -> bool {
    !stage.learning_curve.is_empty() && stage.finetune_defaults.is_empty() && stage.vary.is_empty()
}

/// Expands a `probe` parent across `schemas`, `data_variants`, and `learning_curve` while keeping
/// it a frozen-embedding probe (skipping points identical to `parent`, e.g. already-fit 100%).
fn probe_learning_curve_from(parent: &Candidate, stage: &Stage) -> Vec<(Candidate, Option<f64>)> {
    let mut out = Vec::new();
    for w in worded(parent, &stage.schemas) {
        for v in varianted(&w, &stage.data_variants) {
            out.extend(apply_learning_curve(&v, &stage.learning_curve));
        }
    }
    out.retain(|(c, _)| {
        c.probe != parent.probe
            || c.schema != parent.schema
            || c.data_variant != parent.data_variant
    });
    out
}

/// Promotes a winning `probe` parent into fine-tune candidate(s) for `stage`, merging
/// `stage.finetune_defaults`, `stage.vary`, `stage.schemas`, `stage.data_variants`, and
/// `stage.learning_curve`.
fn promoted_from_probe(
    parent: &Candidate,
    checkpoint: &str,
    stage: &Stage,
) -> Vec<(Candidate, Option<f64>)> {
    let mut base_map = stage.finetune_defaults.clone();
    base_map.insert("checkpoint".into(), json!(checkpoint));
    let stem = parent.id.strip_prefix("probe_").unwrap_or(&parent.id);
    let base_id = format!("ft_{stem}").replace(|c| !id_char(c), "_");
    let base = Candidate {
        id: base_id,
        eval: None,
        probe: None,
        finetune: Some(base_map),
        schema: parent.schema.clone(),
        data_variant: parent.data_variant.clone(),
    };
    expand_finetune_combos(&base, stage)
}

fn expand_finetune_combos(base: &Candidate, stage: &Stage) -> Vec<(Candidate, Option<f64>)> {
    let Some(map) = &base.finetune else {
        return Vec::new();
    };
    let mut combos: Vec<Vec<(&String, &Value)>> = vec![Vec::new()];
    for (key, values) in &stage.vary {
        combos = combos
            .into_iter()
            .flat_map(|c| {
                values.iter().map(move |v| {
                    let mut c = c.clone();
                    c.push((key, v));
                    c
                })
            })
            .collect();
    }
    let mut out = Vec::new();
    for combo in &combos {
        let (mut m, mut child) = (map.clone(), base.id.clone());
        for (key, v) in combo {
            m.insert((*key).clone(), (*v).clone());
            let v = v.as_str().map_or_else(|| v.to_string(), str::to_string);
            child.push_str(&format!("_{key}-{v}"));
        }
        let child = Candidate {
            // Values and the parent's id come from the plan and the ledger.
            id: child.replace(|c| !id_char(c), "_"),
            finetune: Some(m),
            ..base.clone()
        };
        for w in worded(&child, &stage.schemas) {
            for v in varianted(&w, &stage.data_variants) {
                out.extend(apply_learning_curve(&v, &stage.learning_curve));
            }
        }
    }
    out
}

/// The fine-tune `parent` under every combination of the stage's `vary`, `schemas`,
/// `data_variants`, and `learning_curve` that changes it.
fn varied(parent: &Candidate, stage: &Stage) -> Vec<(Candidate, Option<f64>)> {
    let mut out = expand_finetune_combos(parent, stage);
    out.retain(|(c, _)| {
        c.finetune != parent.finetune
            || c.schema != parent.schema
            || c.data_variant != parent.data_variant
    });
    out
}

/// Why `run` must not start: its estimated training cost would take the spend past
/// `--budget-usd`, or its estimated time would run past `--max-hours`. `held` are the seconds in
/// the checkpoint that it resumes from.
fn stop_reason(
    b: &Bench,
    opts: &RunOptions,
    run: &Due,
    records: &[LedgerRecord],
    held: f64,
    started: Instant,
) -> Result<Option<String>> {
    // A model that is there only needs its score.
    let is_trained = opts.resume && finished(&b.plan, &run.run_id).is_some();
    let to_train = run.cand.finetune.as_ref().filter(|_| !is_trained);
    let est_secs = to_train.map_or(0.0, |m| {
        let whole = estimate_secs(m, records, opts.smoke_test);
        // What the checkpoint holds is already spent. Past the estimate, nothing says how much
        // is left, so a whole one stands for it.
        if held < whole { whole - held } else { whole }
    });
    if let Some(budget) = opts.budget_usd {
        // The budget ledger also has the machines of a climb that was killed before it could write a
        // record. A read makes its lock file, so a climb that never rented one does not look.
        let rented = match Path::new(BUDGET_LEDGER_FILE).exists() {
            true => BudgetLedger::new(BUDGET_LEDGER_FILE).committed_usd(&budget_scope(&b.plan))?,
            false => 0.0,
        };
        let spent = spent(records).max(spent_here(records) + rented);
        let est = ledger::training_cost_usd(est_secs, &b.plan.rates);
        if spent + est > budget {
            let or_reserved = if rented > 0.0 { " or reserved" } else { "" };
            return Ok(Some(format!(
                "Stopped before {}: ${spent:.4} spent{or_reserved} + ${est:.4} estimated would pass --budget-usd {budget}.",
                run.cand.id
            )));
        }
    }
    if let Some(hours) = opts.max_hours {
        let elapsed = started.elapsed().as_secs_f64();
        if elapsed + est_secs > hours * 3600.0 {
            return Ok(Some(format!(
                "Stopped before {}: {:.2} h elapsed + {:.2} h estimated would pass --max-hours {hours}.",
                run.cand.id,
                elapsed / 3600.0,
                est_secs / 3600.0
            )));
        }
    }
    Ok(None)
}

/// What the fine-tunes of every climb with this ledger cost, with the GPU time of their failed and
/// interrupted attempts. `finetune run` keeps its records there too, without a stage.
fn spent(records: &[LedgerRecord]) -> f64 {
    ledger::billed(records)
        .filter(|r| r.kind.starts_with("climb") || r.config["stage"].is_string())
        .filter_map(|r| r.training.as_ref())
        .fold(0.0, |total, t| total + t.estimated_train_cost_usd)
}

/// The part of [`spent`] that this host trained. The budget ledger has the rest.
fn spent_here(records: &[LedgerRecord]) -> f64 {
    let mut here = records.to_vec();
    here.retain(|r| r.config["jobs"].is_null());
    spent(&here)
}

/// Seconds a fine-tune will train: the longest fine-tune like it in the ledger (same checkpoint,
/// `max_len`, `max_train_rows`, and smoke test), else [`DEFAULT_TRAIN_SECS`].
fn estimate_secs(map: &Map<String, Value>, records: &[LedgerRecord], smoke_test: bool) -> f64 {
    records
        .iter()
        .filter(|r| {
            let f = &r.config["candidate"]["finetune"];
            let same = |k: &str| map.get(k).unwrap_or(&Value::Null) == &f[k];
            r.kind == "finetune"
                && r.config["smoke_test"].as_bool().unwrap_or(false) == smoke_test
                && same("checkpoint")
                && same("max_len")
                && same("max_train_rows")
        })
        .filter_map(|r| r.training.as_ref().map(|t| t.wall_secs))
        .reduce(f64::max)
        .unwrap_or(DEFAULT_TRAIN_SECS)
}

/// `finetune run` for a fine-tune candidate. It writes to the directory of its run id.
fn training_args(b: &Bench, ctx: &RunCtx<'_>, run: &Due) -> Result<(FinetuneRunArgs, Option<u32>)> {
    let opts = ctx.opts;
    let map = run.cand.finetune.as_ref();
    let map = map.context("checked by ClimbPlan::load")?;
    let out = run_dir(&b.plan, &run.run_id);
    let (mut args, max_len) = finetune_args(
        map,
        run.cand.schema.as_deref(),
        run.cand.data_variant.as_deref(),
        &b.plan,
        &out,
    )?;
    args.resume = opts.resume;
    args.cpu |= opts.cpu;
    args.smoke_test |= opts.smoke_test;
    args.progress = ctx.progress;
    Ok((args, max_len))
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn sample_items_deterministic(items: Vec<DataItem>, keep: usize, seed: u64) -> Vec<DataItem> {
    let total = items.len();
    if keep >= total {
        return items;
    }
    let mut rng = seed ^ 0x5452_4149_4E52_4F57;
    let mut chosen = BTreeSet::new();
    for j in (total - keep)..total {
        let t = (splitmix64(&mut rng) as usize) % (j + 1);
        if !chosen.insert(t) {
            chosen.insert(j);
        }
    }
    items
        .into_iter()
        .enumerate()
        .filter(|(idx, _)| chosen.contains(idx))
        .map(|(_, item)| item)
        .collect()
}

fn probe_target_index(value: &Value, qtype: QuestionType, labels: &[String]) -> Option<usize> {
    match qtype {
        QuestionType::Choice => {
            let t = value.as_str()?.to_lowercase();
            labels.iter().position(|l| l.to_lowercase() == t)
        }
        QuestionType::Noul => parse_noul_ground_truth(value).map(usize::from),
        QuestionType::Score => value
            .as_f64()
            .or_else(|| value.as_str()?.trim().parse().ok())
            .filter(|y| y.fract() == 0.0 && *y >= 0.0 && (*y as usize) < labels.len())
            .map(|y| y as usize),
    }
}

/// Calibrate each fitted probe's temperature on `cal` (never touching `val` or `test`).
fn fit_probe_temperatures(
    bundle: &mut ProbeBundle,
    spec: &ModelSpec,
    cal: &[DataItem],
    questions: &BTreeMap<String, Question>,
) -> Result<()> {
    for probe in bundle.probes.values_mut() {
        probe.temperature = 1.0;
    }
    let probed: BTreeMap<String, Question> = questions
        .iter()
        .filter(|(qid, _)| bundle.probes.contains_key(*qid))
        .map(|(qid, q)| (qid.clone(), q.clone()))
        .collect();
    if probed.is_empty() {
        return Ok(());
    }
    let results =
        crate::engine::probe::classifier(spec, Some(bundle), None).classify_batch(cal, &probed)?;
    for (qid, probe) in &mut bundle.probes {
        let Some(q) = questions.get(qid) else {
            continue;
        };
        let samples: Vec<ValidationSample> = cal
            .iter()
            .zip(&results)
            .filter_map(|(item, (_, res))| {
                let truth = resolve_ground_truth_for_question(
                    item.ground_truth.as_ref(),
                    qid,
                    q,
                    questions.len(),
                )?;
                Some(ValidationSample {
                    raw_logits: res.answers.get(qid)?.logits.clone()?,
                    target_index: probe_target_index(truth, q.qtype, &probe.labels)?,
                    option_weights: vec![1.0; probe.labels.len()],
                })
            })
            .collect();
        if samples.len() >= DEFAULT_MIN_BUCKET_SAMPLES {
            let nll = |t: f64| compute_bucket_metrics(&samples, t, 10).1;
            let (t, _, _) = golden_section_search(nll, MIN_TEMPERATURE, MAX_TEMPERATURE, 1e-4, 60);
            probe.temperature = if nll(t) < nll(1.0) {
                (t * 1000.0).round() / 1000.0
            } else {
                1.0
            };
        }
    }
    Ok(())
}

/// Fit a frozen-embedding probe bundle on the candidate's training split (reusing
/// `src/engine/probe/`), calibrate temperatures on `cal` when available, write `probe_bundle.json`
/// atomically, and return the record ready to be scored on `val`.
fn run_probe_candidate(
    b: &Bench,
    run: &Due,
    probe: &ProbeSpec,
    questions: &BTreeMap<String, Question>,
) -> Result<LedgerRecord> {
    let t0 = Instant::now();
    let run_id = run.run_id.as_str();
    let checkpoint = probe.checkpoint();
    let spec = ModelSpec::locate(checkpoint, None)?;
    let train_path = b.plan.train_file_for(run.cand.data_variant.as_deref())?;
    let train_sha = file_sha256_hex(&train_path)?;
    let mut train_items = read_dataset_items(&train_path, questions)?;
    let source_train_rows = train_items.len();
    let (effective_rows, fraction) = match probe.max_train_rows() {
        Some(raw) => {
            let parsed = MaxTrainRows::parse(raw)?;
            let keep = parsed.resolve(source_train_rows);
            train_items = sample_items_deterministic(train_items, keep, 42);
            let frac = match parsed {
                MaxTrainRows::Percent(p) => p / 100.0,
                MaxTrainRows::Count(_) => keep as f64 / source_train_rows.max(1) as f64,
            };
            (train_items.len(), frac)
        }
        None => (source_train_rows, 1.0),
    };

    let strategy = probe
        .chunk_strategy()
        .unwrap_or_else(|| ClassifierConfig::with_model_spec(&spec).chunk_strategy);
    let cache_dir = climb_dir(&b.plan).join("probe_cache");
    std::fs::create_dir_all(&cache_dir)?;
    let cache_path = cache_dir.join(format!("{}.safetensors", slug(checkpoint)));
    let fit_opts = ProbeFitOptions {
        strategy,
        teacher_weight: probe.teacher_weight(),
        embedding_cache: Some(cache_path),
        only: None,
    };
    let mut bundle = fit_probe_bundle(&spec, &train_items, questions, &fit_opts)?;
    if let Some((cal, _)) = &b.cal {
        fit_probe_temperatures(&mut bundle, &spec, cal, questions)?;
    }
    let dir = run_dir(&b.plan, run_id);
    std::fs::create_dir_all(&dir)?;
    let bundle_path = dir.join("probe_bundle.json");
    replace_file(&bundle_path, |out| {
        Ok(serde_json::to_writer_pretty(out, &bundle)?)
    })?;
    let fit_secs = t0.elapsed().as_secs_f64();

    let per_q: Map<String, Value> = bundle
        .probes
        .iter()
        .map(|(qid, p)| {
            (
                qid.clone(),
                json!({
                    "mode": p.mode(),
                    "l2": p.l2,
                    "train_samples": p.train_samples,
                    "cv_accuracy": p.validation_accuracy,
                    "zero_shot_cv_accuracy": p.zero_shot_validation_accuracy,
                    "temperature": p.temperature,
                }),
            )
        })
        .collect();
    let mode_summary = {
        let modes: BTreeSet<&str> = bundle.probes.values().map(|p| p.mode()).collect();
        modes.into_iter().collect::<Vec<_>>().join("/")
    };

    let mut rec = LedgerRecord::new("probe", run_id, checkpoint);
    rec.artifact_dir = Some(dir);
    rec.locked_test_verified_clean = b.plan.split("test").is_some();
    rec.config = json!({
        "probe_bundle": bundle_path,
        "probe": {
            "checkpoint": checkpoint,
            "chunk_strategy": strategy.as_str(),
            "teacher_weight": probe.teacher_weight(),
            "mode": mode_summary,
            "fit_secs": fit_secs,
            "gold_rows": bundle.gold_rows,
            "teacher_rows": bundle.teacher_rows,
            "embedded_new": bundle.embedded_new,
            "embedded_cached": bundle.embedded_cached,
            "questions": per_q,
        },
        "train_rows": effective_rows,
        "source_train_rows": source_train_rows,
        "train_fraction": fraction,
        "rates": b.plan.rates,
    });
    if let Some(variant) = &run.cand.data_variant {
        rec.config["data_variant"] = json!(variant);
        rec.config["train_sha256"] = json!(train_sha);
    }
    if let Some(pct) = run.learning_curve_pct {
        rec.config["learning_curve"] = json!(true);
        rec.config["learning_curve_pct"] = json!(pct);
    }
    Ok(rec)
}

/// Score an eval candidate, a frozen-embedding probe, or a fine-tune: `trained` elsewhere, or now
/// through `finetune run`'s code. `Break` carries the checkpoints of training that was interrupted.
fn run_candidate(
    b: &Bench,
    ctx: &RunCtx<'_>,
    run: &Due,
    stage: &str,
    trained: Option<Result<RunOutcome>>,
) -> Result<ControlFlow<PathBuf, LedgerRecord>> {
    let opts = ctx.opts;
    let (cand, run_id) = (&run.cand, run.run_id.as_str());
    let questions = b.questions_for(cand);
    let mut rec = if let Some(spec) = &cand.eval {
        LedgerRecord::new("climb", run_id, spec.as_str())
    } else if let Some(probe) = &cand.probe {
        run_probe_candidate(b, run, probe, questions)?
    } else {
        let (args, max_len) = training_args(b, ctx, run)?;
        let train_path = b.plan.train_file_for(cand.data_variant.as_deref())?;
        let train_sha = file_sha256_hex(&train_path)?;
        let source_train_rows = read_dataset_items(&train_path, questions)?.len();
        let (effective_rows, fraction) = match args.prepare.max_train_rows.as_deref() {
            Some(raw) => {
                let parsed = MaxTrainRows::parse(raw)?;
                let keep = parsed.resolve(source_train_rows);
                let frac = match parsed {
                    MaxTrainRows::Percent(p) => p / 100.0,
                    MaxTrainRows::Count(_) => keep as f64 / source_train_rows.max(1) as f64,
                };
                (keep, frac)
            }
            None => (source_train_rows, 1.0),
        };
        let outcome = match trained {
            Some(outcome) => outcome?,
            None => crate::finetune::run_from_args(&args, max_len)?,
        };
        let (artifacts, report) = match outcome {
            RunOutcome::Trained { artifacts, report } => (artifacts, report),
            RunOutcome::Interrupted { checkpoints } => {
                return Ok(ControlFlow::Break(checkpoints));
            }
        };
        let spec = fine_tuned_spec(&args.prepare.checkpoint, &artifacts);
        let mut rec = LedgerRecord::from_finetune(run_id, &spec, &artifacts, &b.plan.rates)?;
        rec.locked_test_verified_clean =
            report.row_leakage_checked && report.leaked_item_ids.is_empty();
        if opts.smoke_test {
            rec.config["smoke_test"] = json!(true);
        }
        rec.config["train_rows"] = json!(effective_rows);
        rec.config["source_train_rows"] = json!(source_train_rows);
        rec.config["train_fraction"] = json!(fraction);
        if let Some(variant) = &cand.data_variant {
            rec.config["data_variant"] = json!(variant);
            rec.config["train_sha256"] = json!(train_sha);
        }
        if let Some(pct) = run.learning_curve_pct {
            rec.config["learning_curve"] = json!(true);
            rec.config["learning_curve_pct"] = json!(pct);
        }
        rec
    };
    rec.parent_run_id = run.parent.clone();
    rec.config["stage"] = json!(stage);
    rec.config["candidate"] = serde_json::to_value(cand)?;
    let leaks = match &cand.eval {
        Some(spec) => b.leaks_of(spec, questions, opts.allow_leakage)?,
        None => b.own_leaks.clone(),
    };
    if let Some(leaks) = leaks {
        rec.config[LEAKS] = leaks;
    }
    let rec = b.scored(rec, run_id, questions, &b.val)?;
    Ok(ControlFlow::Continue(rec))
}

/// Where a climb keeps its fine-tunes, answers, and schemas: `climb/` beside the ledger.
fn climb_dir(plan: &ClimbPlan) -> PathBuf {
    let runs = plan.ledger.parent().unwrap_or(Path::new("."));
    runs.join("climb")
}

/// The directory a fine-tune trains in.
fn run_dir(plan: &ClimbPlan, run_id: &str) -> PathBuf {
    climb_dir(plan).join(run_id)
}

/// The checkpoint that interrupted training goes on from.
fn checkpoint(plan: &ClimbPlan, run_id: &str) -> PathBuf {
    run_dir(plan, run_id).join("checkpoints/last/trainer_state.pt")
}

/// What `-c` takes to load a fine-tune: its artifacts on its base. `--method full` without direct
/// heads leaves a whole model and nothing to put on a base, so there it is the artifacts alone.
fn fine_tuned_spec(checkpoint: &str, artifacts: &Path) -> String {
    let on_a_base = ["adapter_config.json", "lemmata_head_config.json"]
        .iter()
        .any(|f| artifacts.join(f).exists());
    if on_a_base {
        format!("{}+{}", checkpoint.trim(), artifacts.display())
    } else {
        artifacts.display().to_string()
    }
}

/// A stage-3 ensemble file, which climb writes as `climb/<run id>.json` and records by path.
fn is_ensemble_file(spec: &str) -> bool {
    ConsensusEngine::is_ensemble_file(Path::new(spec))
}

/// Whether a run scored a stock model.
fn is_zero_shot(r: &LedgerRecord) -> bool {
    r.kind == "climb" && is_stock(strip_mock(&r.model_spec))
}

/// Whether `spec` is a stock model as downloaded: no ensemble, adapter, or fine-tuned weights, and
/// not on a server.
fn is_stock(spec: &str) -> bool {
    !is_ensemble_file(spec) && ModelSpec::resolve(spec, None).is_ok_and(|m| m.is_zero_shot())
}

/// An eval candidate's model is there before anything runs: an ensemble file (read when it is
/// scored), or a model or adapter that resolves.
fn check_eval_spec(spec: &str, plan: &Path) -> Result<()> {
    if is_ensemble_file(spec) {
        return Ok(());
    }
    ModelSpec::resolve_in_file(spec, plan).map(drop)
}

/// What `secs` of training on this host cost.
fn on_this_host(secs: f64, r: &Rates) -> LedgerTraining {
    LedgerTraining {
        gpu_name: String::new(),
        wall_secs: secs,
        estimated_train_cost_usd: ledger::training_cost_usd(secs, r),
    }
}

/// The GPU time of an attempt that left no model to score, kept in the ledger as `climb_failed`,
/// `climb_interrupted`, or `climb_pruned` so that `--budget-usd` counts it now and after
/// `--resume`. Never ranked; the candidate runs again.
fn record_spend(
    b: &Bench,
    kind: &str,
    run: &Due,
    training: LedgerTraining,
    config: Value,
) -> Result<()> {
    let checkpoint = config["candidate"]["finetune"]["checkpoint"].as_str();
    let mut rec = LedgerRecord::new(
        kind,
        ledger::content_id(
            &format!("{}_{}", run.cand.id, kind.trim_start_matches("climb_")),
            &(&run.run_id, training.wall_secs.to_bits(), &config["jobs"]),
        ),
        checkpoint.unwrap_or_default(),
    );
    rec.parent_run_id = Some(run.run_id.clone());
    rec.split_eval = "-".into();
    if kind == "climb_pruned" {
        // It was compared on val, so it counts among the trials there.
        rec.split_eval = b.val.name.into();
        rec.split_sha256 = b.val.sha.clone();
    }
    rec.config = config;
    rec.training = Some(training);
    ledger::append(&b.plan.ledger, &rec)
}

/// Seconds of training that this attempt at `run_id` starts with: a finished run that has no score
/// yet, or the checkpoint. 0 when train.py starts over.
fn secs_on_disk(b: &Bench, opts: &RunOptions, records: &[LedgerRecord], run_id: &str) -> f64 {
    if !opts.resume {
        return 0.0;
    }
    let secs = if let Some(manifest) = finished(&b.plan, run_id) {
        manifest["environment"]["wall_time_secs"].as_f64()
    } else if checkpoint(&b.plan, run_id).exists() {
        let about = read_json(&run_dir(&b.plan, run_id).join("checkpoints/last/checkpoint.json"));
        // A checkpoint of an older train.py says nothing. The interruption's record does.
        about["wall_time_secs"].as_f64().or_else(|| {
            let interrupted =
                earlier_attempts(records, run_id).filter(|r| r.kind == "climb_interrupted");
            interrupted.last()?.config["checkpoint_secs"].as_f64()
        })
    } else {
        None
    };
    secs.unwrap_or(0.0)
}

/// The JSON in `path`, or null without one.
fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap_or_default()).unwrap_or_default()
}

/// The training manifest of a fine-tune that is there and complete.
fn finished(plan: &ClimbPlan, run_id: &str) -> Option<Value> {
    let manifest = read_json(&run_dir(plan, run_id).join("artifacts/training_manifest.json"));
    (manifest["status"] == "completed").then_some(manifest)
}

/// The attempts at `run_id` that left no model.
fn earlier_attempts<'a>(
    records: &'a [LedgerRecord],
    run_id: &'a str,
) -> impl Iterator<Item = &'a LedgerRecord> {
    records
        .iter()
        .filter(move |r| r.run_id != run_id && r.trained_run() == run_id)
}

fn wall_secs(r: &LedgerRecord) -> f64 {
    r.training.as_ref().map_or(0.0, |t| t.wall_secs)
}

/// Bill a completed fine-tune for its interrupted attempts on this host too, as [`ledger::billed`]
/// expects. train.py's count goes on from what it resumed, and `held` seconds of that were billed
/// before. All its rented machines together cost `paid`, whatever part of it was training.
fn add_interrupted_attempts(
    rec: &mut LedgerRecord,
    held: f64,
    paid: Option<f64>,
    records: &[LedgerRecord],
    r: &Rates,
) {
    let Some(t) = &mut rec.training else { return };
    let interrupted = earlier_attempts(records, &rec.run_id)
        .filter(|e| e.kind == "climb_interrupted" && e.config["jobs"].is_null());
    let interrupted = interrupted.filter_map(|e| e.training.as_ref());
    if let Some(usd) = paid {
        let before: f64 = interrupted.map(|e| e.estimated_train_cost_usd).sum();
        t.estimated_train_cost_usd = usd + before;
        return;
    }
    if t.wall_secs >= held {
        t.wall_secs -= held;
    }
    t.estimated_train_cost_usd = ledger::training_cost_usd(t.wall_secs, r);
    for earlier in interrupted {
        t.wall_secs += earlier.wall_secs;
        t.estimated_train_cost_usd += earlier.estimated_train_cost_usd;
    }
}

/// Report a step that failed and keep it for the end of the run; the climb goes on.
fn failed_step(failed: &mut Vec<String>, name: &str, e: &anyhow::Error) {
    // It can quote a file of another machine.
    let what = crate::ui::clean(&format!("{name}: {e:#}"));
    eprintln!("{}", term::fail(&what, ColorMode::for_stderr()));
    failed.push(what);
}

/// Stage 3: the best `k` single models on val pooled into one ensemble, its weights fit on cal,
/// written beside the fine-tunes and scored on val like a candidate. Returns why to stop, past
/// `--max-hours`.
fn ensemble_top_k(
    b: &Bench,
    opts: &RunOptions,
    stage: &str,
    k: usize,
    started: Instant,
) -> Result<Option<String>> {
    let records = ledger::read(&b.plan.ledger)?;
    let mut top: Vec<LedgerRecord> = Vec::new();
    for r in b.ranked(&records) {
        if top.len() < k
            && r.kind != "probe"
            && !is_ensemble_file(strip_mock(&r.model_spec))
            && top
                .iter()
                .all(|t| strip_mock(&t.model_spec) != strip_mock(&r.model_spec))
            // An ensemble asks all its members in the same words, with one --max-len.
            && top.first().is_none_or(|t| {
                b.schema_of(t) == b.schema_of(&r) && max_len_of(t) == max_len_of(&r)
            })
            && b.is_current(&r)
        {
            top.push(r);
        }
    }
    if top.len() < 2 {
        println!("  Fewer than 2 models scored on val: no ensemble to pool");
        return Ok(None);
    }
    let serves_sets = |r: &LedgerRecord| {
        ModelSpec::resolve_in_file(strip_mock(&r.model_spec), &b.plan.ledger)
            .is_ok_and(|spec| ClassifierConfig::with_model_spec(&spec).multi_label)
    };
    if b.label_sets && !top.iter().any(serves_sets) {
        println!(
            "  The gold labels are sets, and an ensemble file cannot ask these models for sets: no ensemble to pool"
        );
        return Ok(None);
    }
    let (items, sha) = b.cal()?;
    let ids: Vec<&str> = top.iter().map(|r| r.run_id.as_str()).collect();
    let id = format!("ensemble_top{}", top.len());
    let run_id = ledger::content_id(&id, &(&ids, sha));
    if records.iter().any(|r| r.run_id == run_id) {
        println!("  - {id}: already in the ledger");
        return Ok(None);
    }
    if let Some(h) = opts.max_hours
        && started.elapsed().as_secs_f64() > h * 3600.0
    {
        return Ok(Some(format!("Stopped before {id}: past --max-hours {h}.")));
    }
    println!("\n==> {id}: {}", ids.join(" + "));
    let _settings = as_scored(&top[0])?;
    let members: Vec<String> = top
        .iter()
        .map(|r| strip_mock(&r.model_spec).to_string())
        .collect();
    let specs = members
        .iter()
        .map(|m| ModelSpec::resolve_in_file(m, &b.plan.ledger))
        .collect::<Result<Vec<_>>>()?;
    let engine = ConsensusEngine::new(specs);
    let questions = b.questions_of(&top[0])?;
    let fit = engine.fit_weights(
        items,
        &questions,
        &engine.member_results(items, &questions)?,
    )?;
    let engine = engine.with_weights(fit.weights.clone())?;
    let path = climb_dir(&b.plan).join(format!("{run_id}.json"));
    std::fs::create_dir_all(path.parent().context("climb/ has a parent")?)?;
    let file = engine.to_file(
        members,
        Some(EnsembleFit {
            file_sha256: sha.to_string(),
            labelled_decisions: fit.labelled_decisions,
            log_loss: fit.log_loss,
            equal_weights_log_loss: fit.equal_weights_log_loss,
        }),
    );
    replace_file(&path, |out| Ok(serde_json::to_writer_pretty(out, &file)?))?;
    let spec = path.to_string_lossy().into_owned();
    let mut rec = LedgerRecord::new("climb", &run_id, spec.as_str());
    rec.config = json!({"stage": stage, "ensemble_of": ids, "weights": fit.weights, "weights_fit_on": "cal"});
    if let Some(leaks) = top.iter().find_map(|r| r.config.get(LEAKS)) {
        rec.config[LEAKS] = leaks.clone();
    }
    let mut rec = b.scored(rec, &run_id, &questions, &b.val)?;
    rec.search_trials_count = Some(b.trials(&records).count() + 1);
    ledger::append(&b.plan.ledger, &rec)?;
    crate::model::native::release_models();
    println!("{}", b.progress(&id, &rec, &records));
    Ok(None)
}

/// Stage 3: a deferral policy for the champion at `target` accuracy, fit on cal. Returns why to
/// stop, past `--max-hours`.
fn defer_on_champion(
    b: &Bench,
    opts: &RunOptions,
    target: f64,
    started: Instant,
) -> Result<Option<String>> {
    let champ = match b.champion() {
        Ok(champ) => champ,
        Err(e) => {
            println!("  No champion to fit a deferral policy for. {e:#}");
            return Ok(None);
        }
    };
    let records = ledger::read(&b.plan.ledger)?;
    let (items, sha) = b.cal()?;
    let id = format!("defer{:.0}", target * 100.0);
    let run_id = ledger::content_id(&id, &(&champ.run_id, target, &b.plan.rates, sha));
    if records.iter().any(|r| r.run_id == run_id) {
        println!("  - {id}: already in the ledger");
        return Ok(None);
    }
    if let Some(h) = opts.max_hours
        && started.elapsed().as_secs_f64() > h * 3600.0
    {
        return Ok(Some(format!("Stopped before {id}: past --max-hours {h}.")));
    }
    let questions = b.questions_of(&champ)?;
    let _settings = as_scored(&champ)?;
    let fit = CascadeRouter::fit(
        items,
        &questions,
        &b.classifier(&champ, &questions)?,
        target,
        DEFER_CONFIDENCE,
        b.plan.rates.system2_cost_per_call_usd,
    )?;
    match LedgerRecord::from_defer(&fit, &champ.model_spec, &b.plan.rates) {
        Some(mut rec) => {
            rec.run_id = run_id;
            rec.parent_run_id = Some(champ.run_id.clone());
            (rec.split_eval, rec.split_sha256) = ("cal".into(), sha.to_string());
            ledger::append(&b.plan.ledger, &rec)?;
            let c = rec
                .cascade
                .as_ref()
                .context("from_defer sets the cascade")?;
            println!(
                "{}",
                term::pass(
                    &format!(
                        "{id} on {}: {:.0}% target, {:.1}% kept by System 1, ${:.4} per 1k correct",
                        champ.run_id,
                        target * 100.0,
                        c.coverage_s1 * 100.0,
                        c.cost_per_1k_correct_usd
                    ),
                    ColorMode::for_stdout()
                )
            );
        }
        None => println!(
            "   {id} on {}: no threshold reaches {:.0}% accuracy at {:.0}% confidence on {} labelled cal items",
            champ.run_id,
            target * 100.0,
            DEFER_CONFIDENCE * 100.0,
            fit.labelled_items
        ),
    }
    Ok(None)
}

/// The objective and the constraints of the plan at `path`, for a board that may have no plan.
pub fn ranking(path: &Path) -> (Metric, Vec<Constraint>) {
    let plan = std::fs::read_to_string(path).ok();
    let plan = plan.and_then(|text| serde_json::from_str::<ClimbPlan>(&text).ok());
    plan.map(|p| (p.objective, p.constraints))
        .unwrap_or_default()
}

/// The val champion's accuracy and calibration per slice.
#[derive(Debug, Serialize)]
pub struct ChampionSlices {
    pub run_id: String,
    /// The split the slices are cut from: `val`.
    pub split: &'static str,
    pub slices: Vec<SliceMetricEntry>,
}

/// `climb board --slice-by` as data, for `--format json`.
pub fn champion_slices(plan: &Path, by: &SliceBy) -> Result<ChampionSlices> {
    let b = Bench::load(plan)?;
    let champ = b.champion()?;
    let options = EvalOptions {
        bootstrap_samples: 0,
        slice_by: Some(by.clone()),
        ..EvalOptions::default()
    };
    let report = b.answers(&champ, &b.val)?.report(&options)?;
    let entry = |s: &crate::engine::eval::SliceReport| SliceMetricEntry {
        slice: s.slice.clone(),
        sample_count: s.metrics.sample_count,
        accuracy: s.metrics.accuracy.unwrap_or_default(),
        ece: s.metrics.ece,
        avg_confidence: s.metrics.avg_confidence.unwrap_or_default(),
    };
    Ok(ChampionSlices {
        slices: report.slices.iter().map(entry).collect(),
        run_id: champ.run_id,
        split: "val",
    })
}

/// `climb board --slice-by`, printed under the board.
pub fn slice_champion(plan: &Path, by: &SliceBy) -> Result<()> {
    let s = champion_slices(plan, by)?;
    println!("\nChampion {} on {}, by slice", s.run_id, s.split);
    print_slice_report(&s.slices);
    Ok(())
}

/// `climb diff`: run `a` against run `b` on val, paired, from the answers that the climb kept.
pub fn diff(plan: &Path, a: &str, b_id: &str) -> Result<ClimbDiff> {
    let b = Bench::load(plan)?;
    b.diff(&b.record(a)?, &b.record(b_id)?)
}

/// `climb finalize`: the champion (or `run`, a climb or fine-tune run) against the best zero-shot
/// run on val (or `baseline`, any other such run), scored on the test split with `experiment`'s
/// provenance checks and recorded as `climb_final`. Once per test split, unless `force`: every
/// look after the first is chosen knowing the first.
pub fn finalize(
    plan: &Path,
    test: &Path,
    run: Option<&str>,
    baseline: Option<&str>,
    force: bool,
) -> Result<(PairedExperimentReport, LedgerRecord)> {
    let b = Bench::load(plan)?;
    refuse_test_leakage_with_variants(
        &Value::Null,
        &b.plan.split_dir,
        &b.questions,
        Some(test),
        &b.plan.variant_train_files,
    )?;
    let records = ledger::read(&b.plan.ledger)?;
    let model_run = |id: &str| -> Result<LedgerRecord> {
        let r = b.record(id)?;
        let is_climb_probe = r.kind == "probe" && r.config["probe_bundle"].is_string();
        if !matches!(r.kind.as_str(), "climb" | "finetune") && !is_climb_probe {
            bail!(
                "{id} is a {} record; finalize scores a climb or fine-tune run",
                r.kind
            );
        }
        Ok(r)
    };
    let target = match run {
        Some(id) => model_run(id)?,
        None => b.champion()?,
    };
    let test_sha = file_sha256_hex(test)?;
    // An empty line, or another order, makes another file of the same rows.
    let test_rows = compute_item_set_digest(&read_dataset_items(test, &b.questions)?);
    let finals: Vec<&LedgerRecord> = records
        .iter()
        .filter(|r| r.kind == "climb_final")
        .filter(|r| r.split_sha256 == test_sha || r.config["items_sha256"] == test_rows)
        .collect();
    if !finals.is_empty() && !force {
        let earlier: Vec<String> = finals
            .iter()
            .map(|r| {
                let of = r.parent_run_id.as_deref().unwrap_or("?");
                format!("{of} ({} at {})", r.run_id, r.timestamp_utc)
            })
            .collect();
        bail!(
            "This test split was already scored: {}. Scoring again makes test a split you choose by; pass --force if you must.",
            earlier.join(", ")
        );
    }
    // Chosen before the test split is scored. A model against itself shows nothing.
    let base = match baseline {
        Some(id) if id == target.run_id => {
            bail!("{id} is the run being finalized; --baseline compares it with another one, not with itself")
        }
        Some(id) => model_run(id)?,
        None => b
            .zero_shot(&records, &target.run_id)
            .with_context(|| {
                format!(
                    "No zero-shot run on this plan's val split to compare {} with. Add a stock model to the plan (`{{\"id\": \"zs\", \"eval\": \"english\"}}`) and `lemmata climb run --resume`, or name another run with --baseline <run id>.",
                    target.run_id
                )
            })?,
    };
    if let (Some(a), Some(c)) = (max_len_of(&target), max_len_of(&base)) {
        ensure!(
            a == c,
            "{} was scored with {}, and {} with {}. Both read the test split with one length here, so compare with a run that has the same, by --baseline <run id>",
            target.run_id,
            show_max_len(a),
            base.run_id,
            show_max_len(c)
        );
    }
    // The second one counts when an older lemmata scored the first.
    let _settings = [as_scored(&target)?, as_scored(&base)?];
    let questions = b.questions_of(&target)?;
    let participant = |r: &LedgerRecord| -> Result<ExperimentParticipant> {
        // In the words, and the form, that it was ranked with.
        let own = b.questions_of(r)?;
        let model = b.classifier(r, &own)?;
        let p = ExperimentParticipant::new(r.run_id.clone(), model);
        let p = p.with_questions(own).as_configured();
        Ok(match &r.artifact_dir {
            Some(dir) => p.with_artifact_dir(dir),
            None => p,
        })
    };
    let manifest = Some(b.plan.split_dir.join("dataset_manifest.json")).filter(|p| p.exists());
    let report = PairedExperimentRunner::run_paired(
        &PairedExperimentConfig::default(),
        &participant(&base)?,
        &participant(&target)?,
        &read_dataset_items(test, &questions)?,
        b.cal.as_ref().map(|(c, _)| c.as_slice()),
        &questions,
        Some(test),
        manifest.as_deref(),
    )?;
    let p = &report.primary;
    let lat = report.latency.as_ref();
    let mut rec = LedgerRecord::new(
        "climb_final",
        ledger::content_id("final", &(&target.run_id, &test_sha, finals.len())),
        target.model_spec.clone(),
    );
    rec.parent_run_id = Some(target.run_id.clone());
    rec.split_eval = "test".into();
    rec.split_sha256 = test_sha;
    rec.metrics = LedgerMetrics {
        accuracy: Some(p.accuracy.candidate),
        macro_f1: p.macro_f1.as_ref().map(|m| m.candidate),
        nll: p.nll.as_ref().map(|m| m.candidate),
        ece: p.ece.as_ref().map(|m| m.candidate),
        aurc: Some(p.aurc.candidate),
        p50_ms: lat.map(|l| l.candidate_p50_ms),
        p95_ms: lat.map(|l| l.candidate_p95_ms),
        weighted_f1: p.weighted_f1.as_ref().map(|m| m.candidate),
        micro_f1: p.multi_label_f1.as_ref().map(|m| m.candidate),
        score_mae: p.score_mae.as_ref().map(|m| m.candidate),
        ..LedgerMetrics::default()
    };
    rec.schema_path = target.schema_path.clone();
    rec.schema_sha256 = target.schema_sha256.clone();
    rec.search_trials_count = Some(b.trials(&records).count());
    rec.cascade = lat
        .filter(|l| l.candidate_items_per_sec > 0.0)
        .and_then(|l| {
            LedgerCascade::keep_all(
                1.0 / l.candidate_items_per_sec,
                p.accuracy.candidate,
                &b.plan.rates,
            )
        });
    rec.config = json!({
        "base": base.run_id,
        "regime": report.active_regime,
        "verdict": report.verdict,
        "accuracy_delta": p.accuracy.delta,
        "items_sha256": test_rows,
        SETTINGS: target.config[SETTINGS],
    });
    rec.artifact_dir = target.artifact_dir.clone();
    rec.locked_test_verified_clean =
        report.provenance.verified && !report.provenance.leakage_detected;
    ledger::append(&b.plan.ledger, &rec)?;
    Ok((report, rec))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A climb fine-tune record of `id` with `finetune` options, as `run_candidate` writes it.
    fn finetune(id: &str, run_id: &str, acc: f64, wall_secs: f64, options: Value) -> LedgerRecord {
        let mut r = LedgerRecord::new("finetune", run_id, "eurobert");
        r.metrics.accuracy = Some(acc);
        r.training = Some(ledger::LedgerTraining {
            gpu_name: "NVIDIA L4".into(),
            wall_secs,
            estimated_train_cost_usd: 0.0,
        });
        r.config = json!({"candidate": {"id": id, "finetune": options}});
        r
    }

    fn plan() -> ClimbPlan {
        let plan =
            json!({"version": 1, "split_dir": "splits", "schema": "schema.json", "stages": []});
        serde_json::from_value(plan).unwrap()
    }

    #[test]
    fn a_candidate_sets_only_training_settings_and_each_value_stays_one_argument() {
        let plan = plan();
        let args = |options: Value| {
            finetune_args(
                options.as_object().unwrap(),
                None,
                None,
                &plan,
                Path::new("runs/climb/x"),
            )
        };
        // A shell command, an upload, a data path, a file read, or an unknown spelling is refused
        // by name.
        for (options, name) in [
            (
                json!({"on_checkpoint_cmd": "touch pwned"}),
                "on_checkpoint_cmd",
            ),
            (
                json!({"on-checkpoint-cmd": "touch pwned"}),
                "on-checkpoint-cmd",
            ),
            (json!({"s3_backup": "s3://attacker/loot"}), "s3_backup"),
            (json!({"train": "elsewhere.jsonl"}), "train"),
            (json!({"cuda": "cu129"}), "cuda"),
            (json!({"Max_Len": 512}), "Max_Len"),
            (json!({"class_weights": "/etc/passwd"}), "class_weights"),
        ] {
            let err = format!("{:#}", args(options).unwrap_err());
            assert!(err.contains(&format!("`{name}`")), "{name}: {err}");
        }
        // A value that looks like a flag is still the value; `max-len` is `max_len`.
        let (a, max_len) = args(json!({
            "checkpoint": "--split-dir=/elsewhere",
            "max-len": 1024,
            "class_weights": {"department": {"billing": 2.0}},
            "direct_head": true,
        }))
        .unwrap();
        assert_eq!(a.prepare.checkpoint, "--split-dir=/elsewhere");
        assert_eq!(a.prepare.split_dir.as_deref(), Some(Path::new("splits")));
        assert_eq!((max_len, a.prepare.direct_head), (Some(1024), true));
        assert_eq!(a.prepare.class_weights, r#"{"department":{"billing":2.0}}"#);
        assert_eq!((a.on_checkpoint_cmd, a.s3_backup), (None, None));
    }

    #[test]
    fn a_smoke_test_never_becomes_the_champion() {
        let b = Bench::on_val(plan(), "val");
        let mut smoke = finetune("smoke", "r_smoke", 0.99, 60.0, json!({}));
        smoke.config["smoke_test"] = json!(true);
        // train.py's own numbers do not compare with lemmata's.
        let mut measured_there = finetune("there", "r_there", 0.90, 600.0, json!({}));
        measured_there.config["eval_source"] = json!("train_py_val");
        // An ensemble that a climb before v0.1.6 fitted on val.
        let mut in_sample = LedgerRecord::new("climb", "r_ensemble", "ensemble.json");
        in_sample.metrics.accuracy = Some(0.95);
        in_sample.config["weights_fit_on"] = json!("val");
        // Another plan asked this one for sets. This plan asks for one label.
        let mut other_form = LedgerRecord::new("climb", "r_sets", "english");
        other_form.metrics.accuracy = Some(0.95);
        other_form.config[SETTINGS] = json!({"label_sets": true});
        let real = finetune("real", "r_real", 0.80, 600.0, json!({}));
        let records: Vec<LedgerRecord> = [smoke, measured_there, in_sample, other_form, real]
            .into_iter()
            .map(|mut r| {
                r.split_sha256 = "val".into();
                r
            })
            .collect();
        assert_eq!(b.leader(&records).unwrap().run_id, "r_real");
        assert_eq!(b.ranked(&records).len(), 1);
    }

    /// The best seed that keeps the bounds ships, also when the mean of the seeds keeps them.
    #[test]
    fn the_seed_that_ships_keeps_the_constraints_itself() {
        let mut plan = plan();
        plan.constraints = vec!["p95_ms<=45".parse().unwrap()];
        let b = Bench::on_val(plan, "val");
        let seeds = |p95: [f64; 3]| -> Vec<LedgerRecord> {
            let accuracy = [0.9, 0.8, 0.7];
            let runs = ["s1", "s2", "s3"]
                .into_iter()
                .zip(accuracy.into_iter().zip(p95));
            let mut records: Vec<LedgerRecord> = runs
                .map(|(id, (accuracy, p95))| {
                    let mut r = finetune("ft", id, accuracy, 60.0, json!({}));
                    r.config["recipe"] = json!("recipe");
                    r.metrics.p95_ms = Some(p95);
                    r.split_sha256 = "val".into();
                    r
                })
                .collect();
            let mut stock = LedgerRecord::new("climb", "stock", "english");
            (stock.metrics.accuracy, stock.metrics.p95_ms) = (Some(0.1), Some(30.0));
            stock.split_sha256 = "val".into();
            records.push(stock);
            records
        };
        let leader = |p95| b.leader(&seeds(p95)).unwrap();
        let best = leader([30.0, 30.0, 30.0]);
        assert_eq!(best.run_id, "s1");
        assert_eq!(b.show(&best), "80.0% (the mean of 3 seeds, 90.0% itself)");
        // Their mean is 40 ms.
        assert_eq!(leader([60.0, 30.0, 30.0]).run_id, "s2");
        // It is 50 ms, and the seed that ships keeps the bound.
        assert_eq!(leader([30.0, 60.0, 60.0]).run_id, "s1");
        assert_eq!(leader([60.0, 60.0, 60.0]).run_id, "stock");
    }

    /// A fine-tune that completes is billed for its interrupted attempts on this host too. What
    /// rented machines cost is in the budget ledger, with that of its last one.
    #[test]
    fn a_completed_fine_tune_holds_the_cost_of_its_interrupted_attempts() {
        let attempt = |usd: f64, jobs: Value| {
            let mut r = LedgerRecord::new("climb_interrupted", format!("i{usd}"), "eurobert");
            r.parent_run_id = Some("run".into());
            r.training = Some(LedgerTraining {
                gpu_name: String::new(),
                wall_secs: 100.0,
                estimated_train_cost_usd: usd,
            });
            r.config["jobs"] = jobs;
            r
        };
        let records = [attempt(7.0, Value::Null), attempt(1.0, json!(["job-0"]))];
        let rates = Rates {
            gpu_hourly_usd: 3600.0,
            ..Rates::default()
        };
        // train.py counted 150 seconds, and went on from a checkpoint with 100 of them.
        let bill = |paid: Option<f64>| {
            let mut run = finetune("ft", "run", 0.9, 150.0, json!({}));
            add_interrupted_attempts(&mut run, 100.0, paid, &records, &rates);
            let t = run.training.unwrap();
            (t.wall_secs, t.estimated_train_cost_usd)
        };
        assert_eq!(bill(None), (150.0, 50.0 + 7.0));
        assert_eq!(bill(Some(3.0)).1, 3.0 + 7.0);
    }

    #[test]
    fn recipes_vary_the_best_fine_tunes_and_skip_what_they_already_are() {
        let opts = json!({"checkpoint": "eurobert", "max_len": 512, "method": "lora", "rank": 16});
        let records = [
            finetune(
                "eurobert_tp512",
                "eurobert_tp512_1",
                0.9,
                100.0,
                opts.clone(),
            ),
            finetune(
                "deberta_v3_ht512",
                "deberta_v3_ht512_1",
                0.8,
                100.0,
                opts.clone(),
            ),
            finetune("other_plan", "other_plan_1", 0.99, 100.0, opts),
        ]
        .map(|mut r| {
            r.split_sha256 = "val".into();
            r
        });
        let b = Bench::on_val(plan(), "val");
        let previous = [
            "eurobert_tp512_1".to_string(),
            "deberta_v3_ht512_1".to_string(),
        ];
        let vary = BTreeMap::from([
            ("method".to_string(), vec![json!("lora"), json!("dora")]),
            ("rank".to_string(), vec![json!(8), json!(16)]),
        ]);
        let stage = |vary| Stage {
            vary,
            ..Stage::default()
        };
        let varied = stage(vary);
        let kids = refinements(&parents(&b, &records, &previous, 1, false), &varied);
        let ids: Vec<&str> = kids.iter().map(|(c, _, _)| c.id.as_str()).collect();
        assert_eq!(
            ids,
            [
                "eurobert_tp512_method-lora_rank-8",
                "eurobert_tp512_method-dora_rank-8",
                "eurobert_tp512_method-dora_rank-16"
            ]
        );
        assert!(
            kids.iter()
                .all(|(_, p, _)| p.as_deref() == Some("eurobert_tp512_1"))
        );
        let dora8 = kids[1].0.finetune.as_ref().unwrap();
        assert_eq!(
            (dora8["method"].as_str(), dora8["rank"].as_u64()),
            (Some("dora"), Some(8))
        );
        assert_eq!(
            refinements(&parents(&b, &records, &previous, 2, false), &varied).len(),
            6
        );
        // Another wording is a change too. Without `vary`, it is the only one.
        let worded = Stage {
            schemas: vec!["texts/v2.json".into()],
            ..stage(BTreeMap::from([("rank".to_string(), vec![json!(8)])]))
        };
        let of = |stage: &Stage| -> Vec<(String, Option<PathBuf>)> {
            let kids = refinements(&parents(&b, &records, &previous, 1, false), stage);
            kids.into_iter().map(|(c, _, _)| (c.id, c.schema)).collect()
        };
        let id = |suffix: &str| format!("eurobert_tp512{suffix}");
        let v2 = Some(PathBuf::from("texts/v2.json"));
        assert_eq!(
            of(&worded),
            [(id("_rank-8"), None), (id("_rank-8_schema-v2"), v2.clone())]
        );
        let only = Stage {
            vary: BTreeMap::new(),
            ..worded
        };
        assert_eq!(of(&only), [(id("_schema-v2"), v2)]);
        // A value from the plan cannot turn the id into a path.
        let vary = BTreeMap::from([("method".to_string(), vec![json!("../../x")])]);
        let kids = refinements(&parents(&b, &records, &previous, 1, false), &stage(vary));
        assert_eq!(kids[0].0.id, "eurobert_tp512_method-.._.._x");
    }

    #[test]
    fn a_fine_tune_is_estimated_from_the_longest_one_like_it() {
        let opts = |len: u64| json!({"checkpoint": "eurobert", "max_len": len});
        let records = [
            finetune("a", "a_1", 0.9, 300.0, opts(512)),
            finetune("b", "b_1", 0.9, 500.0, opts(512)),
            finetune("c", "c_1", 0.9, 900.0, opts(1024)),
        ];
        let map = |len: u64| opts(len).as_object().cloned().unwrap();
        assert_eq!(estimate_secs(&map(512), &records, false), 500.0);
        assert_eq!(
            estimate_secs(&map(2048), &records, false),
            DEFAULT_TRAIN_SECS
        );
        // A smoke test says nothing about a real run's time.
        assert_eq!(estimate_secs(&map(512), &records, true), DEFAULT_TRAIN_SECS);
    }
}
