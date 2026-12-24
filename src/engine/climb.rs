//! `lemmata climb`: hill-climbing on the val split. A plan lists candidates by stage; `run`
//! scores each one on val (calibrated on cal) and records it in the run ledger; `board` and
//! `diff` compare the runs; `finalize` scores the winner on the test split, once. Nothing here
//! tunes on test: a plan whose val or cal split is test, or shares rows with it, is refused.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::ops::ControlFlow;
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::cli::FinetuneRunArgs;
use crate::datasource::DataItem;
use crate::engine::calibrate::CalibrationTuner;
use crate::engine::cascade::CascadeRouter;
use crate::engine::classifier::{ClassifierConfig, LayaClassifier};
use crate::engine::consensus::{ConsensusEngine, EnsembleFit};
use crate::engine::dataset::{
    DatasetVerifier, DatasetVerifyConfig, TrainedInputsFilter, file_sha256_hex, read_dataset_items,
};
use crate::engine::ledger::{self, BoardSort, LedgerCascade, LedgerMetrics, LedgerRecord, Rates};
use crate::engine::model_calibration::apply_persisted_calibration;
use crate::engine::paired_eval::{
    ExperimentParticipant, PairedExperimentConfig, PairedExperimentReport, PairedExperimentRunner,
    RegressionCase,
};
use crate::engine::slicing::{SliceBy, SliceMetricEntry, evaluate_slices, print_slice_report};
use crate::engine::stats::{StatsEngine, SystemStatsReport};
use crate::finetune::CudaBackend;
use crate::model::{Checkpoint, ModelSpec, Question};

/// The plan format `climb init` writes.
pub const PLAN_VERSION: u32 = 1;
/// Training time assumed for a fine-tune with nothing like it in the ledger: one GPU hour.
pub const DEFAULT_TRAIN_SECS: f64 = 3600.0;
/// Confidence of the deferral fits in a plan's `defer_targets`, as `defer fit`'s default.
pub(crate) const DEFER_CONFIDENCE: f64 = 0.95;
/// The most fine-tunes a plan's `vary` settings may make possible, since each one is checked when
/// the plan loads. Far more than a climb can train.
const MAX_FINE_TUNES: usize = 10_000;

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
    pub stages: Vec<Stage>,
}

fn default_ledger() -> PathBuf {
    PathBuf::from(ledger::LEDGER_FILE)
}

/// One stage. It runs its `candidates`; with `top_k_from_previous` and `vary`, also each of the
/// previous stage's best `k` fine-tunes under every combination of `vary`; with
/// `ensemble_top_k`, an ensemble of the best `k` models on val; with `defer_targets`, a deferral
/// policy on the champion per target accuracy.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Stage {
    pub name: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub candidates: Vec<Candidate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k_from_previous: Option<usize>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub vary: BTreeMap<String, Vec<Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ensemble_top_k: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub defer_targets: Vec<f64>,
}

impl Stage {
    /// Refuse what would fail only when its step comes, after the stages before it have run.
    fn check(&self) -> Result<()> {
        if let Some(k) = self.ensemble_top_k
            && !(2..=5).contains(&k)
        {
            bail!("ensemble_top_k pools 2 to 5 models, not {k}");
        }
        if let Some(t) = self
            .defer_targets
            .iter()
            .find(|t| !(**t > 0.0 && **t < 1.0))
        {
            bail!("each of defer_targets must be strictly between 0 and 1, not {t}");
        }
        Ok(())
    }
}

/// A model to score (`eval`: a `-c` spec) or to fine-tune (`finetune`: `finetune run` options by
/// long name, e.g. `{"checkpoint": "eurobert", "max_len": 4096, "method": "dora"}`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finetune: Option<Map<String, Value>>,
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
        // Parsed, so no JSON escape hides a name, and every field is here, unknown ones too.
        let fields: Value = serde_json::from_str(&text)?;
        refuse_test_leakage(&fields, &plan.split_dir, &questions, None)?;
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
        let normalized = |m: Map<String, Value>| -> Result<Map<String, Value>> {
            m.into_iter().map(|(k, v)| Ok((setting(&k)?, v))).collect()
        };
        for stage in &mut plan.stages {
            for c in &mut stage.candidates {
                if c.id.is_empty() || !c.id.chars().all(id_char) {
                    bail!(
                        "Candidate id `{}` may use only letters, digits, `_`, `.`, and `-`: it names the run's directory",
                        c.id
                    );
                }
                if let Some(m) = c.finetune.take() {
                    let m = normalized(m).with_context(|| format!("Candidate {}", c.id))?;
                    c.finetune = Some(m);
                }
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
            for c in &stage.candidates {
                match (&c.eval, &c.finetune) {
                    (Some(spec), None) => {
                        check_eval_spec(spec).with_context(|| format!("Candidate {}", c.id))?;
                    }
                    (None, Some(_)) => {}
                    _ => bail!("Candidate {} needs either `eval` or `finetune`", c.id),
                }
            }
            for (k, values) in &stage.vary {
                for v in values {
                    let one = Map::from_iter([(k.clone(), v.clone())]);
                    finetune_args(&one, &plan, Path::new("."))
                        .with_context(|| format!("Stage {}", stage.name))?;
                }
            }
        }
        Ok((plan, questions))
    }

    /// Refuse a fine-tune that cannot be trained or scored now, not at its turn. A recipe is
    /// checked with the settings it will be merged into: `direct_head` is fine alone, and not on
    /// a Laya checkpoint.
    fn check_fine_tunes(&self) -> Result<()> {
        for (stage, fine_tunes) in self.stages.iter().zip(self.fine_tunes()?) {
            for c in &fine_tunes {
                check_fine_tune(c, self)
                    .with_context(|| format!("Stage {}, candidate {}", stage.name, c.id))?;
            }
        }
        Ok(())
    }

    /// Every fine-tune each stage may run. Which ones score best is not known before they do, so
    /// a stage with `top_k_from_previous` may vary any fine-tune of the stage before it.
    fn fine_tunes(&self) -> Result<Vec<Vec<Candidate>>> {
        let mut stages: Vec<Vec<Candidate>> = Vec::new();
        for stage in &self.stages {
            let own = stage.candidates.iter().filter(|c| c.finetune.is_some());
            let mut all: Vec<Candidate> = own.cloned().collect();
            let parents = stages
                .last()
                .filter(|_| stage.top_k_from_previous.is_some_and(|k| k > 0));
            if let Some(parents) = parents {
                let recipes = stage.vary.values().map(Vec::len);
                let possible = recipes.fold(parents.len(), usize::saturating_mul);
                ensure!(
                    possible <= MAX_FINE_TUNES,
                    "Stage {} could run {possible} different fine-tunes, more than {MAX_FINE_TUNES}: give `vary` fewer settings or values",
                    stage.name
                );
                all.extend(parents.iter().flat_map(|p| varied(p, &stage.vary)));
            }
            stages.push(all);
        }
        Ok(stages)
    }

    fn split(&self, name: &str) -> Option<PathBuf> {
        Some(self.split_dir.join(format!("{name}.jsonl"))).filter(|p| p.exists())
    }
}

/// A character a candidate id may use, since it names the run's directory.
fn id_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || "_.-".contains(c)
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
    let mut splits = Vec::new();
    for name in ["train", "val", "cal"] {
        let path = split_dir.join(format!("{name}.jsonl"));
        if path.exists() {
            splits.push((name, path.canonicalize()?));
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
const CANDIDATE_SETTINGS: [&str; 26] = [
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
    "batch_size",
    "grad_accum",
    "label_smoothing",
    "neftune_alpha",
    "rdrop_alpha",
    "multi_label",
    "seed",
    "eval_steps",
    "patience",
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

/// `finetune run` arguments for a candidate's settings, on the plan's splits, writing to `out`.
fn finetune_args(
    map: &Map<String, Value>,
    plan: &ClimbPlan,
    out: &Path,
) -> Result<(FinetuneRunArgs, Option<u32>)> {
    let mut argv: Vec<OsString> = vec![
        "--split-dir".into(),
        plan.split_dir.clone().into(),
        "--schema".into(),
        plan.schema.clone().into(),
        "--out".into(),
        out.into(),
    ];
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
    ensure!(
        p.split_dir.as_deref() == Some(plan.split_dir.as_path())
            && [&p.train, &p.val, &p.cal, &p.forbid_test]
                .iter()
                .all(|f| f.is_none())
            && p.schema == plan.schema
            && p.out == out
            && a.run.on_checkpoint_cmd.is_none()
            && a.run.s3_backup.is_none(),
        "A candidate's settings changed the data, output, or hooks climb sets"
    );
    Ok((a.run, a.max_len))
}

/// Refuse a fine-tune that `finetune run` would refuse, or whose model could not be scored.
fn check_fine_tune(c: &Candidate, plan: &ClimbPlan) -> Result<()> {
    let map = c.finetune.as_ref().context("not a fine-tune")?;
    let (args, max_len) = finetune_args(map, plan, Path::new("."))?;
    // The wheels change nothing that is checked here.
    let opts = crate::finetune::prepare_options(&args.prepare, CudaBackend::Cpu, max_len)?;
    crate::finetune::check_training_setup(&opts).map(drop)
}

/// A loaded plan with its val and cal items.
struct Bench {
    plan: ClimbPlan,
    questions: BTreeMap<String, Question>,
    val: Vec<DataItem>,
    val_sha: String,
    cal: Option<(Vec<DataItem>, String)>,
}

impl Bench {
    fn load(path: &Path) -> Result<Self> {
        let (plan, questions) = ClimbPlan::load(path)?;
        let Some(val_path) = plan.split("val") else {
            bail!(
                "No val.jsonl in {}: climb scores candidates on it",
                plan.split_dir.display()
            );
        };
        let cal = match plan.split("cal") {
            Some(p) => Some((read_dataset_items(&p, &questions)?, file_sha256_hex(&p)?)),
            None => None,
        };
        Ok(Self {
            val: read_dataset_items(&val_path, &questions)?,
            val_sha: file_sha256_hex(&val_path)?,
            plan,
            questions,
            cal,
        })
    }

    /// The classifier `spec` names: an ensemble file (stage 3), a fine-tune with the calibration
    /// it trained with, or a stock model with temperatures fit on cal.
    fn classifier(&self, spec: &str) -> Result<LayaClassifier> {
        if is_ensemble_file(spec) {
            let ensemble = ConsensusEngine::load(Path::new(spec))?;
            ensemble.fit_leakage(&self.val_sha, false)?;
            return Ok(LayaClassifier::new(ensemble.into_config()));
        }
        let spec = ModelSpec::resolve(spec, None)?;
        let mut cfg = ClassifierConfig::with_model_spec(&spec);
        if !spec.is_custom_or_adapted()
            && let Some((cal, _)) = &self.cal
        {
            let (_, fit) =
                CalibrationTuner::with_model_spec(&spec).fit(cal, &self.questions, "cal")?;
            apply_persisted_calibration(&mut cfg, &fit);
        }
        Ok(LayaClassifier::new(cfg))
    }

    /// `spec` scored on val.
    fn score(&self, spec: &str) -> Result<SystemStatsReport> {
        StatsEngine::new(self.classifier(spec)?)
            .with_iterations(1)
            .with_warmup(1)
            .evaluate(&self.val, &self.questions)
    }

    /// The most accurate model scored on this val split.
    fn champion(&self, records: &[LedgerRecord]) -> Option<LedgerRecord> {
        self.ranked(records).into_iter().next()
    }

    /// The models scored on this val split, most accurate first, smoke tests and in-sample
    /// scores left out.
    fn ranked(&self, records: &[LedgerRecord]) -> Vec<LedgerRecord> {
        let mut scored: Vec<LedgerRecord> = records
            .iter()
            .filter(|r| {
                r.split_sha256 == self.val_sha
                    && matches!(r.kind.as_str(), "climb" | "finetune")
                    && r.metrics.accuracy.is_some()
                    // A smoke test trains a few steps: it only shows the run works.
                    && r.config["smoke_test"] != json!(true)
                    && !r.is_in_sample()
            })
            .cloned()
            .collect();
        ledger::sort_records(&mut scored, BoardSort::Accuracy);
        scored
    }

    /// The cal split and its SHA-256, which stage 3 fits on.
    fn cal(&self) -> Result<(&[DataItem], &str)> {
        let (items, sha) = self.cal.as_ref().context("`run` checked for a cal split")?;
        Ok((items, sha))
    }

    fn record(&self, run_id: &str) -> Result<LedgerRecord> {
        ledger::read(&self.plan.ledger)?
            .into_iter()
            .find(|r| r.run_id == run_id)
            .with_context(|| format!("No run {run_id} in {}", self.plan.ledger.display()))
    }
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
}

/// Stock encoders by the name `-c` takes, and whether a starter plan fine-tunes them.
const ENCODERS: [(Checkpoint, &str, bool); 8] = [
    (Checkpoint::English, "english", false),
    (Checkpoint::Multilingual, "multilingual", false),
    (Checkpoint::TypedDecisions, "typed-decisions", true),
    (Checkpoint::ModernBertZeroShot, "modernbert-zeroshot", false),
    (Checkpoint::DebertaV3ZeroShot, "deberta-v3", true),
    (Checkpoint::ModernBertNli, "modernbert-nli", true),
    (Checkpoint::EuroBert, "eurobert", true),
    (Checkpoint::NeoBert, "neobert", false),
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
    let (mut baselines, mut finetunes) = (Vec::new(), Vec::new());
    for (spec, tune) in &specs {
        if ModelSpec::resolve(spec, None).is_ok() {
            baselines.push(Candidate {
                id: format!("zs_{}", slug(spec)),
                eval: Some(spec.clone()),
                finetune: None,
            });
        }
        if *tune {
            let located = ModelSpec::locate(spec, None)?;
            let limit = located.family.context_window().min(
                crate::finetune::position_limit(&located.base_weights_dir()).unwrap_or(usize::MAX),
            );
            finetunes.push(sized(spec, limit, p95, batch));
        }
    }
    if baselines.is_empty() && finetunes.is_empty() {
        bail!(
            "No encoders installed to climb with. Download one (`lemmata models download eurobert`) or name one with --candidate"
        );
    }
    let mut summary = format!(
        "📝 Wrote {}: {} zero-shot baselines and {} fine-tunes, sized for a p95 of {p95} tokens, batch {batch} on {}",
        o.out.display(),
        baselines.len(),
        finetunes.len(),
        gpu.as_ref().map_or("the CPU", |g| g.name.as_str())
    );
    let mut plan = ClimbPlan {
        version: PLAN_VERSION,
        split_dir: o.split_dir.clone(),
        schema: o.schema.clone(),
        ledger: default_ledger(),
        rates: Rates {
            gpu_hourly_usd: o.gpu_hourly_usd.unwrap_or(ledger::DEFAULT_GPU_HOURLY_USD),
            ..Rates::default()
        },
        stages: vec![
            Stage {
                name: "baselines".into(),
                candidates: baselines,
                ..Stage::default()
            },
            Stage {
                name: "backbone_x_context".into(),
                candidates: finetunes,
                ..Stage::default()
            },
            Stage {
                name: "recipe".into(),
                top_k_from_previous: Some(2),
                vary: BTreeMap::from([
                    ("method".into(), vec![json!("lora"), json!("dora")]),
                    ("rank".into(), vec![json!(8), json!(16)]),
                ]),
                ..Stage::default()
            },
        ],
    };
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
    plan.check_fine_tunes()?;
    if let Some(dir) = o.out.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    plan.rates.validate()?;
    std::fs::write(&o.out, serde_json::to_string_pretty(&plan)? + "\n")?;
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
        finetune: finetune.as_object().cloned(),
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

/// `climb run`: each stage's candidates in order, skipping those the ledger has. A step that
/// fails is reported and the climb goes on; the run then fails, listing them, and `--resume`
/// tries them again.
pub fn run(opts: &RunOptions) -> Result<ClimbOutcome> {
    let mut b = Bench::load(&opts.plan)?;
    // Not in `load`: `board`, `diff`, and `finalize` need no base weights on this machine.
    b.plan.check_fine_tunes()?;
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
    let mut failed = Vec::new();
    let outcome = run_stages(&b, opts, &mut failed)?;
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

fn run_stages(b: &Bench, opts: &RunOptions, failed: &mut Vec<String>) -> Result<ClimbOutcome> {
    let plan = &b.plan;
    // A result depends on the candidate, the splits, the schema, smoke-test training, and what
    // the model reads.
    let sha = |name: &str| plan.split(name).map(|p| file_sha256_hex(&p)).transpose();
    let inputs = json!({
        "train": sha("train")?,
        "val": sha("val")?,
        "cal": sha("cal")?,
        "schema": file_sha256_hex(&plan.schema)?,
        "smoke_test": opts.smoke_test,
        // What the model reads: the item transform, and a global --max-len.
        "transform": crate::datasource::trajectory::item_transform().record(),
        "max_len": crate::model::native::max_len_override(),
    });
    let key = |c: &Candidate| ledger::content_id(&c.id, &(c, &inputs));
    if !opts.resume {
        let records = ledger::read(&plan.ledger)?;
        let done = plan
            .stages
            .iter()
            .flat_map(|s| &s.candidates)
            .filter(|c| records.iter().any(|r| r.run_id == key(c)))
            .count();
        if done > 0 {
            bail!(
                "{done} of this plan's candidates are already in {}. Pass --resume to skip them and go on.",
                plan.ledger.display()
            );
        }
    }
    // The spend that counts is the whole plan's: `--resume` may go back to an early candidate
    // after later ones have trained.
    let fine_tunes: BTreeSet<String> = plan.fine_tunes()?.iter().flatten().map(key).collect();
    let started = Instant::now();
    let mut previous = Vec::new();
    for stage in &plan.stages {
        let mut todo: Vec<(Candidate, Option<String>)> =
            stage.candidates.iter().map(|c| (c.clone(), None)).collect();
        if let Some(k) = stage.top_k_from_previous {
            let records = ledger::read(&plan.ledger)?;
            todo.extend(refinements(&records, &previous, k, &stage.vary));
        }
        let mut stage_keys = Vec::new();
        for (cand, parent) in todo {
            let run_id = key(&cand);
            stage_keys.push(run_id.clone());
            let records = ledger::read(&plan.ledger)?;
            if records.iter().any(|r| r.run_id == run_id) {
                println!("⏭  {}: already in the ledger", cand.id);
                continue;
            }
            let held = secs_in_checkpoint(b, opts, &records, &run_id);
            if let Some(why) = stop_reason(b, opts, &cand, &records, &fine_tunes, held, started) {
                return Ok(ClimbOutcome::Stopped(why));
            }
            println!("\n==> {}: {}", stage.name, cand.id);
            let attempt = Instant::now();
            let rec = match run_candidate(b, opts, &cand, &run_id, parent, &stage.name) {
                Ok(ControlFlow::Continue(mut rec)) => {
                    add_interrupted_attempts(&mut rec, held, &records, &plan.rates);
                    rec
                }
                Ok(ControlFlow::Break(checkpoints)) => {
                    // train.py's count since it first started. Without a new one, climb's clock.
                    let artifacts = run_dir(plan, &run_id).join("artifacts");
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
                    record_spend(b, "climb_interrupted", &cand, &run_id, secs, config)?;
                    return Ok(ClimbOutcome::Interrupted { checkpoints });
                }
                Err(e) => {
                    if cand.finetune.is_some() {
                        let secs = attempt.elapsed().as_secs_f64();
                        let config = json!({"stage": stage.name, "candidate": cand, "error": format!("{e:#}")});
                        record_spend(b, "climb_failed", &cand, &run_id, secs, config)?;
                    }
                    failed_step(failed, &cand.id, &e);
                    crate::model::native::release_models();
                    continue;
                }
            };
            let champion = b.champion(&records);
            ledger::append(&plan.ledger, &rec)?;
            println!("{}", delta_line(&cand.id, &rec, champion.as_ref()));
            crate::model::native::release_models();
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
        previous = stage_keys;
    }
    Ok(ClimbOutcome::Done)
}

/// Each of the best `k` fine-tunes among `previous` under every combination of `vary` that
/// changes it, with its parent's run id.
fn refinements(
    records: &[LedgerRecord],
    previous: &[String],
    k: usize,
    vary: &BTreeMap<String, Vec<Value>>,
) -> Vec<(Candidate, Option<String>)> {
    let mut parents: Vec<LedgerRecord> = records
        .iter()
        .filter(|r| r.kind == "finetune" && previous.contains(&r.run_id))
        .cloned()
        .collect();
    ledger::sort_records(&mut parents, BoardSort::Accuracy);
    let mut out = Vec::new();
    for p in parents.iter().take(k) {
        if let Ok(parent) = serde_json::from_value(p.config["candidate"].clone()) {
            let children = varied(&parent, vary).into_iter();
            out.extend(children.map(|c| (c, Some(p.run_id.clone()))));
        }
    }
    out
}

/// The fine-tune `parent` under every combination of `vary` that changes it.
fn varied(parent: &Candidate, vary: &BTreeMap<String, Vec<Value>>) -> Vec<Candidate> {
    let Some(map) = &parent.finetune else {
        return Vec::new();
    };
    let mut combos: Vec<Vec<(&String, &Value)>> = vec![Vec::new()];
    for (key, values) in vary {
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
        let (mut m, mut child) = (map.clone(), parent.id.clone());
        for (key, v) in combo {
            m.insert((*key).clone(), (*v).clone());
            let v = v.as_str().map_or_else(|| v.to_string(), str::to_string);
            child.push_str(&format!("_{key}-{v}"));
        }
        if m != *map {
            out.push(Candidate {
                // Values and the parent's id come from the plan and the ledger.
                id: child.replace(|c| !id_char(c), "_"),
                eval: None,
                finetune: Some(m),
            });
        }
    }
    out
}

/// Why `cand` must not start: its estimated training cost would take this plan's spend past
/// `--budget-usd`, or its estimated time would run past `--max-hours`. `fine_tunes` are the run
/// ids of this plan's, and `held` the seconds in the checkpoint `cand` resumes from.
fn stop_reason(
    b: &Bench,
    opts: &RunOptions,
    cand: &Candidate,
    records: &[LedgerRecord],
    fine_tunes: &BTreeSet<String>,
    held: f64,
    started: Instant,
) -> Option<String> {
    let est_secs = cand.finetune.as_ref().map_or(0.0, |m| {
        let whole = estimate_secs(m, records, opts.smoke_test);
        // What the checkpoint holds is already spent. Past the estimate, nothing says how much
        // is left, so a whole one stands for it.
        if held < whole { whole - held } else { whole }
    });
    if let Some(budget) = opts.budget_usd {
        // This plan's fine-tunes, and the GPU time its failed and interrupted attempts took.
        let spent: f64 = ledger::billed(records)
            .filter(|r| fine_tunes.contains(r.trained_run()))
            .filter_map(|r| r.training.as_ref())
            .map(|t| t.estimated_train_cost_usd)
            .fold(0.0, |total, c| total + c);
        let est = ledger::training_cost_usd(est_secs, &b.plan.rates);
        if spent + est > budget {
            return Some(format!(
                "Stopped before {}: ${spent:.4} spent + ${est:.4} estimated would pass --budget-usd {budget}.",
                cand.id
            ));
        }
    }
    if let Some(hours) = opts.max_hours {
        let elapsed = started.elapsed().as_secs_f64();
        if elapsed + est_secs > hours * 3600.0 {
            return Some(format!(
                "Stopped before {}: {:.2} h elapsed + {:.2} h estimated would pass --max-hours {hours}.",
                cand.id,
                elapsed / 3600.0,
                est_secs / 3600.0
            ));
        }
    }
    None
}

/// Seconds a fine-tune will train: the longest fine-tune like it in the ledger (same checkpoint,
/// `max_len`, and smoke test), else [`DEFAULT_TRAIN_SECS`].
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
        })
        .filter_map(|r| r.training.as_ref().map(|t| t.wall_secs))
        .reduce(f64::max)
        .unwrap_or(DEFAULT_TRAIN_SECS)
}

/// Score an eval candidate, or train a fine-tune through `finetune run`'s code and score it.
/// `Break` carries the checkpoints of training that was interrupted.
fn run_candidate(
    b: &Bench,
    opts: &RunOptions,
    cand: &Candidate,
    run_id: &str,
    parent: Option<String>,
    stage: &str,
) -> Result<ControlFlow<PathBuf, LedgerRecord>> {
    let r = &b.plan.rates;
    let mut rec = if let Some(spec) = &cand.eval {
        LedgerRecord::new("climb", run_id, spec.as_str()).with_report(&b.score(spec)?, r)
    } else {
        let map = cand
            .finetune
            .as_ref()
            .context("checked by ClimbPlan::load")?;
        let out = run_dir(&b.plan, run_id);
        let (mut args, max_len) = finetune_args(map, &b.plan, &out)?;
        args.resume = opts.resume;
        args.cpu |= opts.cpu;
        args.smoke_test |= opts.smoke_test;
        let (artifacts, report) = match crate::finetune::run_from_args(&args, max_len)? {
            crate::finetune::RunOutcome::Trained { artifacts, report } => (artifacts, report),
            crate::finetune::RunOutcome::Interrupted { checkpoints } => {
                return Ok(ControlFlow::Break(checkpoints));
            }
        };
        let spec = fine_tuned_spec(&args.prepare.checkpoint, &artifacts);
        let mut rec = LedgerRecord::from_finetune(run_id, &spec, &artifacts, r)?
            .with_report(&b.score(&spec)?, r);
        rec.locked_test_verified_clean =
            report.row_leakage_checked && report.leaked_item_ids.is_empty();
        if opts.smoke_test {
            rec.config["smoke_test"] = json!(true);
        }
        rec
    };
    rec.parent_run_id = parent;
    rec.split_sha256 = b.val_sha.clone();
    rec.config["stage"] = json!(stage);
    rec.config["candidate"] = serde_json::to_value(cand)?;
    Ok(ControlFlow::Continue(rec))
}

/// The directory a fine-tune trains in, beside the ledger.
fn run_dir(plan: &ClimbPlan, run_id: &str) -> PathBuf {
    let runs = plan.ledger.parent().unwrap_or(Path::new("."));
    runs.join("climb").join(run_id)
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

/// `id`'s val accuracy against the champion before it.
fn delta_line(id: &str, rec: &LedgerRecord, champion: Option<&LedgerRecord>) -> String {
    let acc = rec.metrics.accuracy.unwrap_or(0.0);
    match champion.and_then(|c| Some((c, c.metrics.accuracy?))) {
        Some((c, best)) if acc > best => format!(
            "🏆 {id}: val accuracy {:.1}%, the new champion ({:+.1} pts over {})",
            acc * 100.0,
            (acc - best) * 100.0,
            c.run_id
        ),
        Some((c, best)) => format!(
            "   {id}: val accuracy {:.1}% ({:+.1} pts against the champion {}, {:.1}%)",
            acc * 100.0,
            (acc - best) * 100.0,
            c.run_id,
            best * 100.0
        ),
        None => format!(
            "🏆 {id}: val accuracy {:.1}%, the first champion",
            acc * 100.0
        ),
    }
}

/// A stage-3 ensemble file, which climb writes as `climb/<run id>.json` and records by path.
fn is_ensemble_file(spec: &str) -> bool {
    ConsensusEngine::is_ensemble_file(Path::new(spec))
}

/// Whether a run scored a stock model as downloaded: no ensemble, adapter, or fine-tuned weights.
fn is_zero_shot(r: &LedgerRecord) -> bool {
    r.kind == "climb"
        && !is_ensemble_file(&r.model_spec)
        && ModelSpec::resolve(&r.model_spec, None).is_ok_and(|m| {
            m.adapter_dir.is_none() && !m.base_weights_dir().join("training_manifest.json").exists()
        })
}

/// An eval candidate's model is there before anything runs: an ensemble file (read when it is
/// scored), or a model or adapter that resolves.
fn check_eval_spec(spec: &str) -> Result<()> {
    if is_ensemble_file(spec) {
        return Ok(());
    }
    ModelSpec::resolve(spec, None).map(drop)
}

/// The GPU time of an attempt that left no model to score, kept in the ledger as `climb_failed` or
/// `climb_interrupted` so that `--budget-usd` counts it now and after `--resume`. Never ranked;
/// the candidate runs again.
fn record_spend(
    b: &Bench,
    kind: &str,
    cand: &Candidate,
    run_id: &str,
    secs: f64,
    config: Value,
) -> Result<()> {
    let checkpoint = config["candidate"]["finetune"]["checkpoint"].as_str();
    let mut rec = LedgerRecord::new(
        kind,
        ledger::content_id(
            &format!("{}_{}", cand.id, kind.trim_start_matches("climb_")),
            &(run_id, secs.to_bits()),
        ),
        checkpoint.unwrap_or_default(),
    );
    rec.parent_run_id = Some(run_id.to_string());
    rec.split_eval = "-".into();
    rec.config = config;
    rec.training = Some(ledger::LedgerTraining {
        gpu_name: String::new(),
        wall_secs: secs,
        estimated_train_cost_usd: ledger::training_cost_usd(secs, &b.plan.rates),
    });
    ledger::append(&b.plan.ledger, &rec)
}

/// Seconds of training in the checkpoint this attempt at `run_id` resumes from, as its last
/// interruption recorded them. 0 when train.py starts over: without `--resume`, or without the
/// file it resumes from.
fn secs_in_checkpoint(b: &Bench, opts: &RunOptions, records: &[LedgerRecord], run_id: &str) -> f64 {
    let saved = run_dir(&b.plan, run_id).join("checkpoints/last/trainer_state.pt");
    if !opts.resume || !saved.exists() {
        return 0.0;
    }
    interrupted_attempts(records, run_id)
        .last()
        .and_then(|r| r.config["checkpoint_secs"].as_f64())
        .unwrap_or(0.0)
}

fn interrupted_attempts<'a>(
    records: &'a [LedgerRecord],
    run_id: &'a str,
) -> impl Iterator<Item = &'a LedgerRecord> {
    records
        .iter()
        .filter(move |r| r.kind == "climb_interrupted" && r.trained_run() == run_id)
}

/// Bill a completed fine-tune for its interrupted attempts too, as [`ledger::billed`] expects.
/// train.py's count goes on from the checkpoint it resumed, which held `held` seconds of it.
fn add_interrupted_attempts(
    rec: &mut LedgerRecord,
    held: f64,
    records: &[LedgerRecord],
    r: &Rates,
) {
    let Some(t) = &mut rec.training else { return };
    if t.wall_secs >= held {
        t.wall_secs -= held;
    }
    t.estimated_train_cost_usd = ledger::training_cost_usd(t.wall_secs, r);
    for earlier in interrupted_attempts(records, &rec.run_id).filter_map(|e| e.training.as_ref()) {
        t.wall_secs += earlier.wall_secs;
        t.estimated_train_cost_usd += earlier.estimated_train_cost_usd;
    }
}

/// Report a step that failed and keep it for the end of the run; the climb goes on.
fn failed_step(failed: &mut Vec<String>, name: &str, e: &anyhow::Error) {
    eprintln!("❌ {name}: {e:#}");
    failed.push(format!("{name}: {e:#}"));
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
            && !is_ensemble_file(&r.model_spec)
            && top.iter().all(|t| t.model_spec != r.model_spec)
        {
            top.push(r);
        }
    }
    if top.len() < 2 {
        println!("ℹ️  Fewer than 2 models scored on val: no ensemble to pool");
        return Ok(None);
    }
    let (items, sha) = b.cal()?;
    let ids: Vec<&str> = top.iter().map(|r| r.run_id.as_str()).collect();
    let id = format!("ensemble_top{}", top.len());
    let run_id = ledger::content_id(&id, &(&ids, sha));
    if records.iter().any(|r| r.run_id == run_id) {
        println!("⏭  {id}: already in the ledger");
        return Ok(None);
    }
    if let Some(h) = opts.max_hours
        && started.elapsed().as_secs_f64() > h * 3600.0
    {
        return Ok(Some(format!("Stopped before {id}: past --max-hours {h}.")));
    }
    println!("\n==> {id}: {}", ids.join(" + "));
    let members: Vec<String> = top.iter().map(|r| r.model_spec.clone()).collect();
    let specs = members
        .iter()
        .map(|m| ModelSpec::resolve(m, None))
        .collect::<Result<Vec<_>>>()?;
    let engine = ConsensusEngine::new(specs);
    let fit = engine.fit_weights(
        items,
        &b.questions,
        &engine.member_results(items, &b.questions)?,
    )?;
    let engine = engine.with_weights(fit.weights.clone())?;
    let path = b
        .plan
        .ledger
        .parent()
        .unwrap_or(Path::new("."))
        .join("climb")
        .join(format!("{run_id}.json"));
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
    std::fs::write(&path, serde_json::to_string_pretty(&file)?)?;
    let spec = path.to_string_lossy().into_owned();
    let mut rec = LedgerRecord::new("climb", &run_id, spec.as_str())
        .with_report(&b.score(&spec)?, &b.plan.rates);
    rec.split_sha256 = b.val_sha.clone();
    rec.config = json!({"stage": stage, "ensemble_of": ids, "weights": fit.weights, "weights_fit_on": "cal"});
    ledger::append(&b.plan.ledger, &rec)?;
    println!("{}", delta_line(&id, &rec, b.champion(&records).as_ref()));
    crate::model::native::release_models();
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
    let records = ledger::read(&b.plan.ledger)?;
    let Some(champ) = b.champion(&records) else {
        println!("ℹ️  No champion on val yet to fit a deferral policy for");
        return Ok(None);
    };
    let (items, sha) = b.cal()?;
    let id = format!("defer{:.0}", target * 100.0);
    let run_id = ledger::content_id(&id, &(&champ.run_id, target, &b.plan.rates, sha));
    if records.iter().any(|r| r.run_id == run_id) {
        println!("⏭  {id}: already in the ledger");
        return Ok(None);
    }
    if let Some(h) = opts.max_hours
        && started.elapsed().as_secs_f64() > h * 3600.0
    {
        return Ok(Some(format!("Stopped before {id}: past --max-hours {h}.")));
    }
    let fit = CascadeRouter::fit(
        items,
        &b.questions,
        &b.classifier(&champ.model_spec)?,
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
                "✅ {id} on {}: {:.0}% target, {:.1}% kept by System 1, ${:.4} per 1k correct",
                champ.run_id,
                target * 100.0,
                c.coverage_s1 * 100.0,
                c.cost_per_1k_correct_usd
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
    let champ = b
        .champion(&ledger::read(&b.plan.ledger)?)
        .context("No run scored on this plan's val split yet")?;
    Ok(ChampionSlices {
        slices: evaluate_slices(&b.classifier(&champ.model_spec)?, &b.val, &b.questions, by)?,
        run_id: champ.run_id,
        split: "val",
    })
}

/// `climb board --slice-by`, printed under the board.
pub fn slice_champion(plan: &Path, by: &SliceBy) -> Result<()> {
    let s = champion_slices(plan, by)?;
    println!("\n🔎 The champion {} on {}, by slice", s.run_id, s.split);
    print_slice_report(&s.slices);
    Ok(())
}

/// `climb diff`: run `a` against run `b` on val, paired, and the items `b` newly gets right.
pub fn diff(
    plan: &Path,
    a: &str,
    b_id: &str,
) -> Result<(PairedExperimentReport, Vec<RegressionCase>)> {
    let b = Bench::load(plan)?;
    let (ra, rb) = (b.record(a)?, b.record(b_id)?);
    let (ca, cb) = (b.classifier(&ra.model_spec)?, b.classifier(&rb.model_spec)?);
    let res_a = ca.classify_batch(&b.val, &b.questions)?;
    crate::model::native::release_models();
    let res_b = cb.classify_batch(&b.val, &b.questions)?;
    let cfg = PairedExperimentConfig::default();
    let report = PairedExperimentRunner::evaluate_precomputed_pair(
        &cfg,
        &ra.run_id,
        &rb.run_id,
        ca.config(),
        cb.config(),
        &res_a,
        &res_b,
        &b.val,
        None,
        &b.questions,
    )?;
    // The other way round, `b`'s regressions are the items it fixed.
    let fixed = PairedExperimentRunner::evaluate_precomputed_pair(
        &cfg,
        &rb.run_id,
        &ra.run_id,
        cb.config(),
        ca.config(),
        &res_b,
        &res_a,
        &b.val,
        None,
        &b.questions,
    )?
    .primary
    .top_regressions;
    Ok((report, fixed))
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
    refuse_test_leakage(&Value::Null, &b.plan.split_dir, &b.questions, Some(test))?;
    let records = ledger::read(&b.plan.ledger)?;
    let model_run = |id: &str| -> Result<LedgerRecord> {
        let r = b.record(id)?;
        if !matches!(r.kind.as_str(), "climb" | "finetune") {
            bail!(
                "{id} is a {} record; finalize scores a climb or fine-tune run",
                r.kind
            );
        }
        Ok(r)
    };
    let target = match run {
        Some(id) => model_run(id)?,
        None => b
            .champion(&records)
            .context("No run scored on this plan's val split yet: `lemmata climb run` first")?,
    };
    let test_sha = file_sha256_hex(test)?;
    let finals: Vec<&LedgerRecord> = records
        .iter()
        .filter(|r| r.kind == "climb_final" && r.split_sha256 == test_sha)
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
            .ranked(&records)
            .into_iter()
            .find(|r| r.run_id != target.run_id && is_zero_shot(r))
            .with_context(|| {
                format!(
                    "No zero-shot run on this plan's val split to compare {} with. Add a stock model to the plan (`{{\"id\": \"zs\", \"eval\": \"english\"}}`) and `lemmata climb run --resume`, or name another run with --baseline <run id>.",
                    target.run_id
                )
            })?,
    };
    let participant = |r: &LedgerRecord| -> Result<ExperimentParticipant> {
        let p = ExperimentParticipant::new(r.run_id.clone(), b.classifier(&r.model_spec)?);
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
        &read_dataset_items(test, &b.questions)?,
        b.cal.as_ref().map(|(c, _)| c.as_slice()),
        &b.questions,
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
    };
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

    #[test]
    fn a_candidate_sets_only_training_settings_and_each_value_stays_one_argument() {
        let plan = ClimbPlan {
            version: PLAN_VERSION,
            split_dir: "splits".into(),
            schema: "schema.json".into(),
            ledger: default_ledger(),
            rates: Rates::default(),
            stages: Vec::new(),
        };
        let args = |options: Value| {
            finetune_args(
                options.as_object().unwrap(),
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
        let b = Bench {
            plan: ClimbPlan {
                version: PLAN_VERSION,
                split_dir: "splits".into(),
                schema: "schema.json".into(),
                ledger: default_ledger(),
                rates: Rates::default(),
                stages: Vec::new(),
            },
            questions: BTreeMap::new(),
            val: Vec::new(),
            val_sha: "val".into(),
            cal: None,
        };
        let mut smoke = finetune("smoke", "r_smoke", 0.99, 60.0, json!({}));
        smoke.config["smoke_test"] = json!(true);
        let real = finetune("real", "r_real", 0.80, 600.0, json!({}));
        let records: Vec<LedgerRecord> = [smoke, real]
            .into_iter()
            .map(|mut r| {
                r.split_sha256 = "val".into();
                r
            })
            .collect();
        assert_eq!(b.champion(&records).unwrap().run_id, "r_real");
        assert_eq!(b.ranked(&records).len(), 1);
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
        ];
        let previous = [
            "eurobert_tp512_1".to_string(),
            "deberta_v3_ht512_1".to_string(),
        ];
        let vary = BTreeMap::from([
            ("method".to_string(), vec![json!("lora"), json!("dora")]),
            ("rank".to_string(), vec![json!(8), json!(16)]),
        ]);
        let kids = refinements(&records, &previous, 1, &vary);
        let ids: Vec<&str> = kids.iter().map(|(c, _)| c.id.as_str()).collect();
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
                .all(|(_, p)| p.as_deref() == Some("eurobert_tp512_1"))
        );
        let dora8 = kids[1].0.finetune.as_ref().unwrap();
        assert_eq!(
            (dora8["method"].as_str(), dora8["rank"].as_u64()),
            (Some("dora"), Some(8))
        );
        assert_eq!(refinements(&records, &previous, 2, &vary).len(), 6);
        // A value from the plan cannot turn the id into a path.
        let vary = BTreeMap::from([("method".to_string(), vec![json!("../../x")])]);
        let kids = refinements(&records, &previous, 1, &vary);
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
