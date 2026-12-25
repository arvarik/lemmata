//! The run ledger, `runs/ledger.jsonl`: one JSON line per completed run, appended under a file
//! lock, and the cost model behind its `$/1k correct` column.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{Context, Result, bail, ensure};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};

use crate::engine::cascade::DeferFit;
use crate::engine::eval::EvalReport;
use crate::engine::stats::{SystemStatsReport, interpolated_percentile};

/// Where runs are recorded by default, relative to the working directory.
pub const LEDGER_FILE: &str = "runs/ledger.jsonl";

/// AWS g6.xlarge (one L4) on demand in us-east-1, USD per hour.
pub const DEFAULT_GPU_HOURLY_USD: f64 = 0.805;

/// One completed run.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct LedgerRecord {
    pub run_id: String,
    /// RFC 3339, UTC.
    pub timestamp_utc: String,
    #[serde(default)]
    pub parent_run_id: Option<String>,
    /// `finetune`, `probe`, `ensemble`, `defer`, `climb`, `climb_confirm`, `climb_final`,
    /// `climb_failed`, `climb_interrupted`, `climb_pruned`, `teacher_label`, `teacher_refresh`, or
    /// `teacher_round`.
    pub kind: String,
    /// What `-c` takes to load the model again.
    pub model_spec: String,
    /// Method, rank, max_len, chunking, class weights, rates: whatever made this run.
    #[serde(default)]
    pub config: serde_json::Value,
    /// `val`, `val_confirm` (the rows of val that a climb holds out), or `cal`. Only a
    /// `climb_final` record is scored on `test`.
    pub split_eval: String,
    pub split_sha256: String,
    #[serde(default)]
    pub metrics: LedgerMetrics,
    #[serde(default)]
    pub cascade: Option<LedgerCascade>,
    #[serde(default)]
    pub training: Option<LedgerTraining>,
    #[serde(default)]
    pub artifact_dir: Option<PathBuf>,
    #[serde(default)]
    pub locked_test_verified_clean: bool,
    /// The question schema this run answered, as `climb` keeps it, and its SHA-256.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema_sha256: Option<String>,
    /// How many models `climb` had scored on this val split with this one. The best of many is
    /// partly lucky.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search_trials_count: Option<usize>,
    /// Set on the board's row for a recipe that was trained with several seeds. The ledger holds
    /// one record per seed, without this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seeds: Option<Seeds>,
    /// Set on the board's row for a run that the plan rules out: the constraints that it breaks.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub breaks: Vec<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct LedgerMetrics {
    pub accuracy: Option<f64>,
    pub macro_f1: Option<f64>,
    pub nll: Option<f64>,
    pub ece: Option<f64>,
    pub aurc: Option<f64>,
    pub p50_ms: Option<f64>,
    pub p95_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weighted_f1: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub micro_f1: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pr_auc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roc_auc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score_mae: Option<f64>,
    /// The lowest accuracy and macro-F1 of a slice with [`MIN_SLICE_ANSWERS`] answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_slice_acc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_slice_f1: Option<f64>,
}

/// Fewest judged answers of a slice that can be the worst one. The score of a smaller slice is
/// mostly noise.
pub const MIN_SLICE_ANSWERS: usize = 10;

/// What runs are ranked by, and what a [`Constraint`] bounds.
#[derive(
    ValueEnum, Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord,
)]
#[serde(rename_all = "snake_case")]
pub enum Metric {
    #[default]
    Accuracy,
    #[value(alias = "macro_f1")]
    MacroF1,
    #[value(alias = "weighted_f1")]
    WeightedF1,
    /// Multi-label questions only
    #[value(alias = "micro_f1")]
    MicroF1,
    Nll,
    Ece,
    Aurc,
    /// `noul` questions only
    #[value(alias = "pr_auc")]
    PrAuc,
    /// `noul` questions only
    #[value(alias = "roc_auc")]
    RocAuc,
    /// `score` questions only
    #[value(alias = "score_mae")]
    ScoreMae,
    /// The lowest accuracy of a slice of the data
    #[value(alias = "worst_slice_acc")]
    WorstSliceAcc,
    /// The lowest macro-F1 of a slice of the data
    #[value(alias = "worst_slice_f1")]
    WorstSliceF1,
    #[serde(rename = "cost_per_1k_correct")]
    #[value(aliases = ["cost_per_1k_correct", "cost-per-1k-correct"])]
    CostPer1kCorrect,
    #[value(alias = "p50_ms")]
    P50Ms,
    #[value(alias = "p95_ms")]
    P95Ms,
}

impl Metric {
    /// `r`'s value: the mean over its seeds, when it stands for several.
    pub fn of(self, r: &LedgerRecord) -> Option<f64> {
        match &r.seeds {
            Some(seeds) => seeds.metrics.get(&self).map(|m| m.mean),
            None => self.of_run(r),
        }
    }

    /// The value of the run `r` itself, also when it stands for several seeds.
    pub fn of_run(self, r: &LedgerRecord) -> Option<f64> {
        let m = &r.metrics;
        match self {
            Self::Accuracy => m.accuracy,
            Self::MacroF1 => m.macro_f1,
            Self::WeightedF1 => m.weighted_f1,
            Self::MicroF1 => m.micro_f1,
            Self::Nll => m.nll,
            Self::Ece => m.ece,
            Self::Aurc => m.aurc,
            Self::PrAuc => m.pr_auc,
            Self::RocAuc => m.roc_auc,
            Self::ScoreMae => m.score_mae,
            Self::WorstSliceAcc => m.worst_slice_acc,
            Self::WorstSliceF1 => m.worst_slice_f1,
            Self::CostPer1kCorrect => r.cost_per_1k_correct(),
            Self::P50Ms => m.p50_ms,
            Self::P95Ms => m.p95_ms,
        }
    }

    pub fn higher_is_better(self) -> bool {
        !matches!(
            self,
            Self::Nll
                | Self::Ece
                | Self::Aurc
                | Self::ScoreMae
                | Self::CostPer1kCorrect
                | Self::P50Ms
                | Self::P95Ms
        )
    }

    /// `v` turned so that higher is better.
    pub(crate) fn gain(self, v: f64) -> f64 {
        if self.higher_is_better() { v } else { -v }
    }

    /// A share of answers, which reads as a percentage.
    fn is_share(self) -> bool {
        self.higher_is_better() && !matches!(self, Self::PrAuc | Self::RocAuc)
    }

    /// `v` as the board and the run's messages print it.
    pub fn show(self, v: f64) -> String {
        match self {
            Self::CostPer1kCorrect => format!("${v:.4}"),
            Self::P50Ms | Self::P95Ms => format!("{v:.1}"),
            _ if self.is_share() => format!("{:.1}%", v * 100.0),
            _ => format!("{v:.4}"),
        }
    }

    /// The change from `a` to `b`, in points for a percentage.
    pub fn show_change(self, a: f64, b: f64) -> String {
        match self.is_share() {
            true => format!("{:+.1} pts", (b - a) * 100.0),
            false => format!("{:+.4}", b - a),
        }
    }
}

/// The name a plan uses, as `macro_f1`.
impl std::fmt::Display for Metric {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.serialize(f)
    }
}

/// A bound that a champion keeps, written `p95_ms<=45` or `worst_slice_f1>=0.75`.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(try_from = "String", into = "String")]
pub struct Constraint {
    metric: Metric,
    at_least: bool,
    bound: f64,
}

impl Constraint {
    pub fn metric(&self) -> Metric {
        self.metric
    }

    /// Whether the run `r` itself keeps the bound: it is what ships, not the mean over its seeds. A
    /// run without the metric has not shown that it does.
    pub fn holds(&self, r: &LedgerRecord) -> bool {
        self.metric.of_run(r).is_some_and(|v| match self.at_least {
            true => v >= self.bound,
            false => v <= self.bound,
        })
    }
}

impl FromStr for Constraint {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        let (at_least, (name, bound)) = match (s.split_once(">="), s.split_once("<=")) {
            (Some(parts), None) => (true, parts),
            (None, Some(parts)) => (false, parts),
            _ => bail!(
                "`{s}` is not a constraint. Write a metric, <= or >=, and a number, as in p95_ms<=45"
            ),
        };
        let metric = <Metric as ValueEnum>::from_str(name.trim(), true).map_err(|_| {
            let names: Vec<String> = Metric::value_variants()
                .iter()
                .map(Metric::to_string)
                .collect();
            anyhow::anyhow!(
                "`{}` is not a metric. Use one of {}",
                name.trim(),
                names.join(", ")
            )
        })?;
        let bound: f64 = bound
            .trim()
            .parse()
            .with_context(|| format!("The bound of `{s}` is not a number"))?;
        ensure!(bound.is_finite(), "The bound of `{s}` is not a number");
        Ok(Self {
            metric,
            at_least,
            bound,
        })
    }
}

impl std::fmt::Display for Constraint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let op = if self.at_least { ">=" } else { "<=" };
        write!(f, "{}{op}{}", self.metric, self.bound)
    }
}

impl TryFrom<String> for Constraint {
    type Error = anyhow::Error;

    fn try_from(s: String) -> Result<Self> {
        s.parse()
    }
}

impl From<Constraint> for String {
    fn from(c: Constraint) -> Self {
        c.to_string()
    }
}

/// The runs of one recipe, trained once for each seed, and what they scored together.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Seeds {
    pub run_ids: Vec<String>,
    /// The metrics that every seed has.
    pub metrics: BTreeMap<Metric, MeanStd>,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct MeanStd {
    pub mean: f64,
    /// Sample standard deviation (n - 1).
    pub std: f64,
}

/// Put one row in place of the seeds of each recipe: its best seed on `by` that keeps
/// `constraints`, with what they all scored in [`LedgerRecord::seeds`]. One lucky seed then ranks
/// no higher than its recipe.
pub fn fold_seeds(
    records: Vec<LedgerRecord>,
    by: Metric,
    constraints: &[Constraint],
) -> Vec<LedgerRecord> {
    let mut recipes: BTreeMap<(String, String), Vec<LedgerRecord>> = BTreeMap::new();
    let mut out = Vec::new();
    for r in records {
        match r.config["recipe"].as_str().map(str::to_string) {
            Some(recipe) if r.kind == "finetune" => {
                let split = r.split_sha256.clone();
                recipes.entry((recipe, split)).or_default().push(r);
            }
            _ => out.push(r),
        }
    }
    for mut runs in recipes.into_values() {
        sort_records(&mut runs, by);
        // Stable: each kind stays in order.
        runs.sort_by_key(|r| !constraints.iter().all(|c| c.holds(r)));
        let n = runs.len() as f64;
        let over_seeds = |metric: &Metric| -> Option<(Metric, MeanStd)> {
            let values: Vec<f64> = runs.iter().map(|r| metric.of(r)).collect::<Option<_>>()?;
            let mean = values.iter().sum::<f64>() / n;
            let squares: f64 = values.iter().map(|v| (v - mean).powi(2)).sum();
            let std = (squares / (n - 1.0)).sqrt();
            Some((*metric, MeanStd { mean, std }))
        };
        let seeds = (runs.len() > 1).then(|| Seeds {
            metrics: Metric::value_variants()
                .iter()
                .filter_map(over_seeds)
                .collect(),
            run_ids: runs.iter().map(|r| r.run_id.clone()).collect(),
        });
        let training = runs.iter().filter_map(|r| r.training.as_ref());
        let (secs, cost) = training.fold((0.0, 0.0), |(secs, cost), t| {
            (secs + t.wall_secs, cost + t.estimated_train_cost_usd)
        });
        let mut best = runs.swap_remove(0);
        if let Some(t) = &mut best.training {
            (t.wall_secs, t.estimated_train_cost_usd) = (secs, cost);
        }
        best.seeds = seeds;
        out.push(best);
    }
    out
}

impl From<&crate::engine::probe::ValMetrics> for LedgerMetrics {
    fn from(v: &crate::engine::probe::ValMetrics) -> Self {
        Self {
            accuracy: Some(v.accuracy),
            macro_f1: Some(v.macro_f1),
            nll: Some(v.nll),
            ece: v.ece,
            ..Self::default()
        }
    }
}

/// A System 1 / System 2 operating point. Without a deferral policy, the one that keeps every
/// item (`coverage_s1` 1, `target_accuracy` 0).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct LedgerCascade {
    pub target_accuracy: f64,
    pub coverage_s1: f64,
    /// The share on which the model abstained. With the coverage and the deferral rate it makes 1.
    #[serde(default, skip_serializing_if = "crate::engine::cascade::is_zero")]
    pub abstain_rate: f64,
    pub deferral_rate: f64,
    /// Accuracy of the two systems together: kept items as measured, deferred ones at the assumed
    /// [`Rates::system2_accuracy`]. None when System 1 keeps every item. Records before v0.1.6
    /// have it in `metrics.accuracy` instead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_accuracy: Option<f64>,
    pub system1_cost_per_1k_usd: f64,
    pub system2_cost_per_1k_usd: f64,
    pub total_cost_per_1k_usd: f64,
    pub cost_per_1k_correct_usd: f64,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct LedgerTraining {
    pub gpu_name: String,
    pub wall_secs: f64,
    pub estimated_train_cost_usd: f64,
}

/// The prices behind every cost column.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct Rates {
    pub gpu_hourly_usd: f64,
    pub system2_cost_per_call_usd: f64,
    /// Assumed accuracy of System 2 on the items System 1 defers.
    pub system2_accuracy: f64,
}

impl Rates {
    /// Rates a budget can trip on and a cascade can be priced with.
    pub fn validate(&self) -> Result<()> {
        let ok = self.gpu_hourly_usd.is_finite()
            && self.gpu_hourly_usd > 0.0
            && self.system2_cost_per_call_usd.is_finite()
            && self.system2_cost_per_call_usd >= 0.0
            && self.system2_accuracy > 0.0
            && self.system2_accuracy <= 1.0;
        if !ok {
            bail!(
                "Rates need gpu_hourly_usd above 0, system2_cost_per_call_usd of 0 or more, and system2_accuracy in (0, 1], not {}, {}, and {}",
                self.gpu_hourly_usd,
                self.system2_cost_per_call_usd,
                self.system2_accuracy
            );
        }
        Ok(())
    }
}

impl Default for Rates {
    fn default() -> Self {
        Self {
            gpu_hourly_usd: DEFAULT_GPU_HOURLY_USD,
            system2_cost_per_call_usd: 0.005,
            system2_accuracy: 0.98,
        }
    }
}

/// GPU cost of scoring 1,000 items at `avg_latency_secs` each.
pub fn system1_cost_per_1k(avg_latency_secs: f64, r: &Rates) -> f64 {
    avg_latency_secs * r.gpu_hourly_usd / 3600.0 * 1000.0
}

/// System 2 cost per 1,000 items when `deferral_rate` of them go to it.
pub fn system2_cost_per_1k(deferral_rate: f64, r: &Rates) -> f64 {
    deferral_rate * 1000.0 * r.system2_cost_per_call_usd
}

/// Cost per 1,000 correct labels: kept items at `kept_accuracy`, deferred ones at
/// `r.system2_accuracy`.
pub fn cost_per_1k_correct(s1: f64, s2: f64, kept_accuracy: f64, coverage: f64, r: &Rates) -> f64 {
    (s1 + s2) / (coverage * kept_accuracy + (1.0 - coverage) * r.system2_accuracy)
}

/// GPU cost of `wall_secs` of training.
pub fn training_cost_usd(wall_secs: f64, r: &Rates) -> f64 {
    wall_secs / 3600.0 * r.gpu_hourly_usd
}

/// Append `rec` as one line: the directory is created, the file locked, and the line synced
/// to disk before the lock is released, so concurrent writers never interleave.
pub fn append(path: &Path, rec: &LedgerRecord) -> Result<()> {
    if rec.split_eval == "test" && rec.kind != "climb_final" {
        bail!(
            "Test-split results enter the ledger only through `lemmata climb finalize`, not as a `{}` record",
            rec.kind
        );
    }
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let mut line = serde_json::to_string(rec)?;
    line.push('\n');
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .read(true)
        .open(path)
        .with_context(|| format!("Cannot open the run ledger {}", path.display()))?;
    f.lock()?;
    // A writer that died mid-line left no newline: start a new one, so this record parses.
    if f.metadata()?.len() > 0 {
        let mut last = [0u8];
        f.seek(SeekFrom::End(-1))?;
        f.read_exact(&mut last)?;
        if last[0] != b'\n' {
            line.insert(0, '\n');
        }
    }
    f.write_all(line.as_bytes())?;
    f.sync_all()?;
    f.unlock()?;
    Ok(())
}

/// Append `rec` to the run ledger unless `--no-ledger`. The run itself succeeded, so a failure
/// here only warns.
pub fn record_run(args: &crate::cli::LedgerArgs, rec: &LedgerRecord) {
    if args.no_ledger {
        return;
    }
    match append(&args.ledger, rec) {
        Ok(()) => {
            let _ = crate::ui::term::eprint_status(&format!(
                "Recorded {} in {}",
                rec.run_id,
                args.ledger.display()
            ));
        }
        Err(e) => crate::ui::warn(&format!("Not recorded in {}: {e}", args.ledger.display())),
    }
}

/// Every record in `path` (none if it does not exist). A line that is not a whole record, such
/// as the torn tail of a writer that crashed, is skipped with a warning.
pub fn read(path: &Path) -> Result<Vec<LedgerRecord>> {
    let mut f = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("Cannot read {}", path.display())),
    };
    let mut text = String::new();
    // A shared lock: never read a line that a writer is halfway through.
    f.lock_shared()?;
    f.read_to_string(&mut text)?;
    f.unlock()?;
    let mut records = Vec::new();
    for (n, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str(line) {
            Ok(r) => records.push(r),
            Err(e) => crate::ui::warn(&format!(
                "{}:{}: skipped a line that is not a whole record ({e})",
                path.display(),
                n + 1
            )),
        }
    }
    Ok(records)
}

impl LedgerRecord {
    /// A record stamped now, scored on `val`, with everything else empty.
    pub fn new(kind: &str, run_id: impl Into<String>, model_spec: impl Into<String>) -> Self {
        Self {
            run_id: run_id.into(),
            timestamp_utc: crate::engine::metrics::format_utc_iso8601(),
            parent_run_id: None,
            kind: kind.to_string(),
            model_spec: model_spec.into(),
            config: serde_json::Value::Null,
            split_eval: "val".to_string(),
            split_sha256: String::new(),
            metrics: LedgerMetrics::default(),
            cascade: None,
            training: None,
            artifact_dir: None,
            locked_test_verified_clean: false,
            schema_path: None,
            schema_sha256: None,
            search_trials_count: None,
            seeds: None,
            breaks: Vec::new(),
        }
    }

    pub fn cost_per_1k_correct(&self) -> Option<f64> {
        self.cascade.as_ref().map(|c| c.cost_per_1k_correct_usd)
    }

    /// The run this record's training cost is for: the fine-tune of an attempt that failed, was
    /// interrupted, or was pruned, else this run.
    pub(crate) fn trained_run(&self) -> &str {
        match (self.kind.as_str(), &self.parent_run_id) {
            ("climb_failed" | "climb_interrupted" | "climb_pruned", Some(run)) => run,
            _ => &self.run_id,
        }
    }

    /// An ensemble scored on the rows that its weights were fit on: `ensemble --fit-weights`, and
    /// `climb` before v0.1.6 for want of a cal split. It never ranks and is never the champion.
    pub(crate) fn is_in_sample(&self) -> bool {
        self.kind == "ensemble" || self.config["weights_fit_on"] == "val"
    }
}

/// The records whose training cost counts, so that every GPU second is billed exactly once:
///
/// - An attempt that fails is billed when it ends, as `climb_failed`, and one that `climb` gives up
///   as `climb_pruned`.
/// - An attempt that is interrupted is billed when it stops, as `climb_interrupted`: only its own
///   seconds, not those already in the checkpoint it resumed from.
/// - A fine-tune that completes is billed for its last attempt plus every interrupted one before
///   it, all on its own record. That record replaces the `climb_interrupted` ones, which stay in
///   the ledger and are left out here.
/// - On rented machines (`config.jobs`), each record of a fine-tune is billed for all its launches
///   so far, as the budget ledger has them. It replaces the earlier ones.
/// - `finetune run --resume` on a complete run trains nothing, and records it again.
///
/// Each attempt keeps the price per hour it ran at.
pub(crate) fn billed(records: &[LedgerRecord]) -> impl Iterator<Item = &LedgerRecord> {
    not_replaced(records).filter(|r| r.training.is_some())
}

/// The records without those whose cost a later one holds (see [`billed`]).
fn not_replaced(records: &[LedgerRecord]) -> impl Iterator<Item = &LedgerRecord> {
    records.iter().enumerate().filter_map(move |(i, r)| {
        let run = r.trained_run();
        let secs = |r: &LedgerRecord| r.training.as_ref().map(|t| t.wall_secs);
        let mut later = records[i + 1..].iter().filter(|r| r.trained_run() == run);
        let replaced = match (r.config["jobs"].as_array(), r.kind.as_str()) {
            (Some(own), _) => later.any(|later| {
                let all = later.config["jobs"].as_array();
                all.is_some_and(|all| own.iter().all(|job| all.contains(job)))
            }),
            (None, "climb_interrupted") => records.iter().any(|done| done.run_id == run),
            (None, "finetune") => later.any(|same| same.run_id == run && secs(same) == secs(r)),
            _ => false,
        };
        (!replaced).then_some(r)
    })
}

impl LedgerRecord {
    /// Fill the metrics from a `lemmata report` evaluation, with the keep-everything cascade.
    pub fn with_report(mut self, report: &SystemStatsReport, r: &Rates) -> Self {
        let overall = report.evaluation.as_ref().map(|e| e.overall.clone());
        let overall = overall.unwrap_or_default();
        self.metrics = LedgerMetrics {
            accuracy: overall.accuracy,
            macro_f1: overall.macro_f1,
            nll: overall.nll,
            ece: overall.ece,
            aurc: overall.aurc,
            p50_ms: Some(report.speed.latency_p50_ms),
            p95_ms: Some(report.speed.latency_p95_ms),
            ..LedgerMetrics::default()
        };
        self.cascade = overall.accuracy.and_then(|accuracy| {
            LedgerCascade::keep_all(report.speed.latency_avg_ms / 1000.0, accuracy, r)
        });
        self.config["eval_source"] = "candle_val".into();
        self
    }

    /// Fill the metrics from an evaluation, with the keep-everything cascade. The `worst_slice_*`
    /// metrics are over the report's slices.
    pub fn with_eval(mut self, report: &EvalReport, r: &Rates) -> Self {
        let m = &report.overall;
        let latency = report.latency.as_ref();
        let slices = || {
            let metrics = report.slices.iter().map(|s| &s.metrics);
            metrics.filter(|m| m.sample_count >= MIN_SLICE_ANSWERS)
        };
        self.metrics = LedgerMetrics {
            accuracy: m.accuracy,
            macro_f1: m.macro_f1,
            nll: m.nll,
            ece: m.ece,
            aurc: m.aurc,
            p50_ms: latency.map(|l| l.p50_ms),
            p95_ms: latency.map(|l| l.p95_ms),
            weighted_f1: m.weighted_f1,
            micro_f1: m.micro_f1,
            pr_auc: m.pr_auc,
            roc_auc: m.roc_auc,
            score_mae: m.score_mae,
            worst_slice_acc: slices().filter_map(|m| m.accuracy).reduce(f64::min),
            worst_slice_f1: slices().filter_map(|m| m.macro_f1).reduce(f64::min),
        };
        self.cascade = m
            .accuracy
            .zip(report.avg_latency_ms)
            .and_then(|(accuracy, ms)| LedgerCascade::keep_all(ms / 1000.0, accuracy, r));
        self.config["eval_source"] = "candle_val".into();
        self
    }

    /// A fine-tune's record: what it trained, what that cost, and how it did on val, from its
    /// `training_manifest.json`. `config.eval_source` says who measured the metrics.
    pub fn from_finetune(
        run_id: &str,
        model_spec: &str,
        artifacts: &Path,
        r: &Rates,
    ) -> Result<Self> {
        let path = artifacts.join("training_manifest.json");
        let m: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&path)
                .with_context(|| format!("Cannot read {}", path.display()))?,
        )?;
        let hp = &m["hyperparameters"];
        let mut rec = Self::new("finetune", run_id, model_spec);
        rec.config = serde_json::json!({
            "checkpoint": m["base_model"]["checkpoint_slug"],
            "method": m["method"]["mode"],
            "rank": m["method"]["r"],
            "max_len": m["base_model"]["max_len"],
            "chunk_strategy": m["chunking"]["strategy"],
            "class_weights": hp["class_weights"],
            "epochs": hp["epochs"],
            "lr": hp["lr_lora"],
            "lr_head": hp["lr_head"],
            "seed": hp["seed"],
            "preprocessor": m["preprocessor"],
            "bundle_run_id": m["run_id"],
            "rates": r,
        });
        let env = &m["environment"];
        let wall_secs = env["wall_time_secs"].as_f64().unwrap_or(0.0);
        rec.training = Some(LedgerTraining {
            gpu_name: env["gpu_name"].as_str().unwrap_or("unknown").to_string(),
            wall_secs,
            estimated_train_cost_usd: training_cost_usd(wall_secs, r),
        });
        // train.py's own validation of the weights it exported, before their calibration.
        // `with_report` replaces it.
        let val = &m["results"]["val_best_raw"];
        rec.metrics = LedgerMetrics {
            accuracy: val["accuracy"].as_f64(),
            macro_f1: val["macro_f1"].as_f64(),
            nll: val["true_nll"].as_f64(),
            ece: val["ece"].as_f64(),
            ..LedgerMetrics::default()
        };
        rec.config["eval_source"] = "train_py_val".into();
        rec.artifact_dir = Some(artifacts.to_path_buf());
        Ok(rec)
    }

    /// A `teacher label` run (kind `teacher_label`): the teacher, what it was sent, what passed
    /// the gate, what it cost, and its val audit. A teacher is not a System 1 candidate, so its
    /// audit accuracy stays in `config` and out of the board's metrics.
    pub fn from_teacher_label(
        s: &crate::teacher::label::LabelSummary,
        queue: &Path,
        round: u32,
    ) -> Result<Self> {
        let config = serde_json::json!({
            "round": round,
            "queue_sha256": crate::engine::dataset::file_sha256_hex(queue)?,
            "items_sent": s.items_sent,
            "accepted": s.accepted,
            "rejected": s.rejected,
            "rejected_by_reason": s.rejected_by_reason,
            "cost_usd": s.cost_usd,
            "input_tokens": s.input_tokens,
            "output_tokens": s.output_tokens,
            "audit_accuracy": s.audit.as_ref().map(|a| a.accuracy),
            "audit": s.audit,
        });
        let mut rec = Self::new(
            "teacher_label",
            content_id("teacher_label", &(&s.teacher, &config)),
            &s.teacher,
        );
        rec.config = config;
        Ok(rec)
    }

    /// A `probe refresh` / `teacher refresh` (kind `teacher_refresh`), scored on the split's val:
    /// the candidate's metrics, and whether it was promoted over the current bundle.
    pub fn from_refresh(
        report: &crate::engine::probe::RefreshReport,
        model_spec: &str,
        split_dir: &Path,
        out: &Path,
    ) -> Result<Self> {
        let config = serde_json::json!({
            "promoted": report.promoted,
            "reason": report.reason,
            "candidate": report.candidate,
            "current": report.current,
            "gold_rows": report.gold_rows,
            "teacher_rows": report.teacher_rows,
        });
        let sha = crate::engine::dataset::file_sha256_hex(&split_dir.join("val.jsonl"))?;
        let id = content_id("teacher_refresh", &(model_spec, &config, &sha));
        let mut rec = Self::new("teacher_refresh", id, model_spec);
        rec.metrics = LedgerMetrics::from(&report.candidate);
        rec.split_sha256 = sha;
        rec.config = config;
        rec.artifact_dir = Some(out.to_path_buf());
        Ok(rec)
    }

    /// The `defer fit` operating point, or `None` when no threshold was certified. `metrics` are
    /// System 1's alone, on every labelled item (right when each of its questions is). What the
    /// two systems reach together is the cascade's `effective_accuracy`.
    pub fn from_defer(fit: &DeferFit, model_spec: &str, r: &Rates) -> Option<Self> {
        let p = fit.policy.as_ref()?;
        let mut lat = fit.latencies_ms.clone();
        lat.sort_by(f64::total_cmp);
        let mean_ms = lat.iter().sum::<f64>() / lat.len().max(1) as f64;
        let s1 = system1_cost_per_1k(mean_ms / 1000.0, r);
        // Every item that System 1 does not keep, abstentions included.
        let s2 = system2_cost_per_1k(1.0 - p.coverage, r);
        let config = serde_json::json!({
            "target_accuracy": p.target_accuracy,
            "confidence": p.confidence,
            "threshold": p.threshold,
            "labelled_items": p.labelled_items,
            "rates": r,
        });
        let mut rec = Self::new(
            "defer",
            content_id("defer", &(model_spec, &config)),
            model_spec,
        );
        rec.metrics.accuracy = fit.accuracy;
        rec.metrics.p50_ms = Some(interpolated_percentile(&lat, 0.50));
        rec.metrics.p95_ms = Some(interpolated_percentile(&lat, 0.95));
        rec.config = config;
        rec.cascade = Some(LedgerCascade {
            target_accuracy: p.target_accuracy,
            coverage_s1: p.coverage,
            abstain_rate: p.abstain_rate,
            deferral_rate: p.deferral_rate,
            effective_accuracy: Some(
                p.coverage * p.kept_accuracy + (1.0 - p.coverage) * r.system2_accuracy,
            ),
            system1_cost_per_1k_usd: s1,
            system2_cost_per_1k_usd: s2,
            total_cost_per_1k_usd: s1 + s2,
            cost_per_1k_correct_usd: cost_per_1k_correct(s1, s2, p.kept_accuracy, p.coverage, r),
        });
        Some(rec)
    }
}

/// `<prefix>_<12 hex>` from the canonical JSON of `content`: the same run gets the same id.
pub fn content_id(prefix: &str, content: &impl Serialize) -> String {
    let json = crate::finetune::canonical_json_string(content).unwrap_or_default();
    format!(
        "{prefix}_{}",
        &crate::engine::dataset::sha256_hex(json.as_bytes())[..12]
    )
}

/// Which split `path` is, and its SHA-256: `train`, `val`, `cal`, or `test` by the
/// `dataset_manifest.json` beside it, else by its file name, else `val`.
pub fn split_of(path: &Path) -> Result<(String, String)> {
    let sha = crate::engine::dataset::file_sha256_hex(path)?;
    let manifest: Option<serde_json::Value> = path
        .parent()
        .and_then(|d| std::fs::read_to_string(d.join("dataset_manifest.json")).ok())
        .and_then(|t| serde_json::from_str(&t).ok());
    let by_manifest = manifest.as_ref().and_then(|m| {
        m["splits"]
            .as_object()?
            .iter()
            .find(|(_, meta)| meta["sha256"].as_str() == Some(sha.as_str()))
            .map(|(name, _)| name.clone())
    });
    let by_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| ["train", "val", "cal", "test"].contains(s))
        .map(str::to_string);
    Ok((by_manifest.or(by_name).unwrap_or_else(|| "val".into()), sha))
}

impl LedgerCascade {
    /// System 1 keeps every item: its GPU cost per 1,000 items over its accuracy. `None` when
    /// nothing is correct.
    pub fn keep_all(avg_latency_secs: f64, accuracy: f64, r: &Rates) -> Option<Self> {
        let s1 = system1_cost_per_1k(avg_latency_secs, r);
        (accuracy > 0.0).then(|| Self {
            target_accuracy: 0.0,
            coverage_s1: 1.0,
            abstain_rate: 0.0,
            deferral_rate: 0.0,
            effective_accuracy: None,
            system1_cost_per_1k_usd: s1,
            system2_cost_per_1k_usd: 0.0,
            total_cost_per_1k_usd: s1,
            cost_per_1k_correct_usd: cost_per_1k_correct(s1, 0.0, accuracy, 1.0, r),
        })
    }
}

/// Records that no other record beats on `objective`, `$/1k correct` (lower), and p95 latency
/// (lower) together. A missing value counts as the worst. A cascade's cost pays for System 2, so
/// cascades compete among themselves, on the accuracy they reach with System 2.
pub fn pareto(records: &[LedgerRecord], objective: Metric) -> Vec<LedgerRecord> {
    let gain = |m: Metric, r: &LedgerRecord| m.of(r).map_or(f64::NEG_INFINITY, |v| m.gain(v));
    // Higher is better on each.
    let point = |r: &LedgerRecord| {
        let quality = match is_cascade(r) {
            true => effective_accuracy(r)
                .or(r.metrics.accuracy)
                .unwrap_or(f64::NEG_INFINITY),
            false => gain(objective, r),
        };
        [
            quality,
            gain(Metric::CostPer1kCorrect, r),
            gain(Metric::P95Ms, r),
        ]
    };
    let dominates = |a: &LedgerRecord, b: &LedgerRecord| {
        let (x, y) = (point(a), point(b));
        is_cascade(a) == is_cascade(b)
            && x.iter().zip(&y).all(|(x, y)| x >= y)
            && x.iter().zip(&y).any(|(x, y)| x > y)
    };
    records
        .iter()
        // An attempt that failed has none of the three.
        .filter(|r| point(r).iter().any(|v| v.is_finite()))
        .filter(|r| !records.iter().any(|o| dominates(o, r)))
        .cloned()
        .collect()
}

fn effective_accuracy(r: &LedgerRecord) -> Option<f64> {
    r.cascade.as_ref().and_then(|c| c.effective_accuracy)
}

/// Whether a row is a System 1 / System 2 policy, not a model on its own.
fn is_cascade(r: &LedgerRecord) -> bool {
    r.kind == "defer" || effective_accuracy(r).is_some()
}

/// Best first by `by`, missing values last.
pub fn sort_records(records: &mut [LedgerRecord], by: Metric) {
    let key = |r: &LedgerRecord| by.of(r).map(|v| by.gain(v));
    records.sort_by(|a, b| match (key(a), key(b)) {
        (Some(x), Some(y)) => y.total_cmp(&x),
        (a, b) => b.is_some().cmp(&a.is_some()),
    });
}

/// The board's rows: val and cal runs sorted by `by`, a recipe's seeds as one (see
/// [`fold_seeds`]), and then the System 2 policies, which are another kind of system. With `pareto`
/// only the Pareto front of those that keep `constraints`. After them in-sample runs, then the rows
/// on held-out data (`val_confirm`, `test`), oldest first: those are never ranked, against the rest
/// or each other. An attempt is left out once a later row holds its cost.
pub fn board_rows(
    records: Vec<LedgerRecord>,
    by: Metric,
    constraints: &[Constraint],
    pareto: bool,
) -> Vec<LedgerRecord> {
    let (mut held_out, rows): (Vec<_>, Vec<_>) = not_replaced(&records)
        .cloned()
        .partition(|r| matches!(r.split_eval.as_str(), "test" | "val_confirm"));
    let (in_sample, rows): (Vec<_>, Vec<_>) =
        rows.into_iter().partition(LedgerRecord::is_in_sample);
    let mut rows = fold_seeds(rows, by, constraints);
    // A run that was given up has nothing to hold against a bound.
    let scored = |r: &&mut LedgerRecord| r.split_eval == "val" && r.kind != "climb_pruned";
    for r in rows.iter_mut().filter(scored) {
        let broken = constraints.iter().filter(|c| !c.holds(r));
        r.breaks = broken.map(Constraint::to_string).collect();
    }
    if pareto {
        // One that breaks a bound would push one that keeps it off the front.
        rows.retain(|r| r.breaks.is_empty());
        rows = self::pareto(&rows, by);
    }
    sort_records(&mut rows, by);
    // Stable: each kind stays sorted.
    rows.sort_by_key(is_cascade);
    if !pareto {
        rows.extend(in_sample);
    }
    held_out.sort_by(|a, b| a.timestamp_utc.cmp(&b.timestamp_utc));
    rows.extend(held_out);
    rows
}

/// On how many val files the runs of a board were scored. A rank across two of them means little.
pub fn val_files(records: &[LedgerRecord]) -> usize {
    // Some records name no file, such as `teacher_label`.
    let val = records
        .iter()
        .filter(|r| r.split_eval == "val" && !r.split_sha256.is_empty());
    val.map(|r| &r.split_sha256).collect::<BTreeSet<_>>().len()
}

/// What the ledger's fine-tunes have cost, for the board.
pub fn training_spend(records: &[LedgerRecord]) -> String {
    let runs: BTreeSet<&str> = billed(records).map(LedgerRecord::trained_run).collect();
    let spent = billed(records)
        .filter_map(|r| r.training.as_ref())
        .fold(0.0, |total, t| total + t.estimated_train_cost_usd);
    format!(
        "Training spend: ${spent:.2} on {} fine-tune{}",
        runs.len(),
        if runs.len() == 1 { "" } else { "s" }
    )
}

/// The board as Markdown tables, for a PR or a model card.
pub fn board_markdown(records: &[LedgerRecord], objective: Metric) -> String {
    let row = |cells: Vec<String>| format!("| {} |\n", cells.join(" | "));
    let mut out = String::new();
    for (title, rows) in sections(records) {
        if !title.is_empty() {
            out += &format!("\n**{title}**\n\n");
        }
        let header = board_header(objective);
        out += &row(header.clone());
        out += &row(vec!["---".to_string(); header.len()]);
        for r in rows {
            out += &row(board_cells(r, objective));
        }
    }
    out
}

/// The board as frameless `<= 80`-column terminal tables matching
/// `design/cli/climb-board.txt`.
pub fn board_table(records: &[LedgerRecord], objective: Metric) -> String {
    use crate::ui::term::{self, ColorMode, Column, Table};

    let mut out = Vec::new();
    for (title, rows) in sections(records) {
        let is_cascade_section = !title.is_empty();
        let extra = extra_column(objective);
        let mut cols = if is_cascade_section {
            vec![
                Column::left("Run").truncate_middle(),
                Column::left("Kind"),
                Column::right("Acc"),
                Column::right("Cov"),
                Column::right("With S2"),
                Column::right("p95 ms"),
                Column::right("Train $"),
            ]
        } else {
            vec![
                Column::left("Run").truncate_middle(),
                Column::left("Kind"),
                Column::right("Acc"),
                Column::right("F1"),
                Column::right("NLL"),
                Column::right("ECE"),
                Column::right("p95 ms"),
                Column::right("Train $"),
            ]
        };
        if let Some(m) = extra {
            cols.insert(2, Column::right(m.to_string()));
        }
        let mut table = Table::new(cols);
        for r in rows {
            let trained = r.seeds.as_ref().map_or(1, |s| s.run_ids.len());
            let mut name = r.run_id.clone();
            match r.config["seeds"].as_u64() {
                Some(planned) if planned > trained as u64 => {
                    name += &format!(" ({trained} of {planned} seeds)");
                }
                _ if trained > 1 => name += &format!(" ({trained} seeds)"),
                _ => {}
            }
            if r.is_in_sample() {
                name += " (in-sample)";
            }
            if !r.breaks.is_empty() {
                name += &format!(" ! {}", r.breaks.join(", "));
            }
            let kind = match r.kind.as_str() {
                "finetune" => "ft",
                "baseline" => "base",
                "climb_final" => "final",
                other => other,
            };
            let fmt_m = |m: Metric| -> String {
                // Keep ± std dev on Accuracy (and the objective if custom) so multi-seed
                // tables stay readable within 80 columns without crushing the Run column.
                let show_spread = m == Metric::Accuracy || Some(m) == extra;
                let spread = show_spread
                    .then(|| r.seeds.as_ref().and_then(|s| s.metrics.get(&m)))
                    .flatten();
                match m.of(r) {
                    Some(v) => {
                        let base = match m {
                            Metric::Accuracy => {
                                if spread.is_some() {
                                    format!("{:.1}%", v * 100.0)
                                } else {
                                    term::fmt_pct(v)
                                }
                            }
                            Metric::MacroF1 | Metric::Nll | Metric::Ece => term::fmt_score(v),
                            Metric::P95Ms => format!("{v:.1}"),
                            Metric::CostPer1kCorrect => term::fmt_cost_per_1k(v),
                            _ => m.show(v),
                        };
                        match spread {
                            Some(s) => format!("{base} ± {}", m.show(s.std)),
                            None => base,
                        }
                    }
                    None => term::DASH.to_string(),
                }
            };
            let train_usd = r.training.as_ref().map_or_else(
                || term::DASH.to_string(),
                |t| term::fmt_cost_usd(t.estimated_train_cost_usd),
            );
            let mut cells = vec![name, kind.to_string()];
            if let Some(m) = extra {
                cells.push(fmt_m(m));
            }
            if is_cascade_section {
                let cov = r.cascade.as_ref().map_or_else(
                    || term::DASH.to_string(),
                    |c| format!("{:.1}%", c.coverage_s1 * 100.0),
                );
                let eff = effective_accuracy(r)
                    .map_or_else(|| term::DASH.to_string(), |a| format!("{:.1}%", a * 100.0));
                cells.extend([
                    fmt_m(Metric::Accuracy),
                    cov,
                    eff,
                    fmt_m(Metric::P95Ms),
                    train_usd,
                ]);
            } else {
                cells.extend([
                    fmt_m(Metric::Accuracy),
                    fmt_m(Metric::MacroF1),
                    fmt_m(Metric::Nll),
                    fmt_m(Metric::Ece),
                    fmt_m(Metric::P95Ms),
                    train_usd,
                ]);
            }
            table.row(cells);
        }
        let rendered = table.render(ColorMode::for_stdout());
        out.push(match title {
            "" => rendered,
            _ => format!("\n{title}\n{rendered}"),
        });
    }
    out.join("\n")
}

/// Models on their own, and apart from them the policies that send items on to System 2: the
/// accuracy of those rests on an assumed one.
fn sections(records: &[LedgerRecord]) -> Vec<(&'static str, Vec<&LedgerRecord>)> {
    let (cascades, models): (Vec<_>, Vec<_>) = records.iter().partition(|r| is_cascade(r));
    let mut out = Vec::new();
    if !models.is_empty() || cascades.is_empty() {
        out.push(("", models));
    }
    if !cascades.is_empty() {
        out.push(("System 1 with System 2 (defer policies)", cascades));
    }
    out
}

/// The board's columns that are metrics. The objective gets one of its own when it is not here.
const BOARD_METRICS: [(Metric, &str); 6] = [
    (Metric::Accuracy, "Accuracy"),
    (Metric::MacroF1, "Macro-F1"),
    (Metric::Nll, "NLL"),
    (Metric::Ece, "ECE"),
    (Metric::P95Ms, "p95 ms"),
    (Metric::CostPer1kCorrect, "$/1k correct"),
];

fn extra_column(objective: Metric) -> Option<Metric> {
    (!BOARD_METRICS.iter().any(|(m, _)| *m == objective)).then_some(objective)
}

fn board_header(objective: Metric) -> Vec<String> {
    let mut header: Vec<String> = ["Run", "Kind", "Split"].map(String::from).to_vec();
    header.extend(extra_column(objective).map(|m| m.to_string()));
    header.extend(BOARD_METRICS.map(|(_, name)| name.to_string()));
    header.extend(["Coverage", "With S2", "Train $"].map(String::from));
    header
}

fn board_cells(r: &LedgerRecord, objective: Metric) -> Vec<String> {
    let f = |v: Option<f64>, fmt: &dyn Fn(f64) -> String| v.map_or("-".to_string(), fmt);
    let pct = |v: f64| format!("{:.1}%", v * 100.0);
    let metric = |m: Metric| {
        let spread = r.seeds.as_ref().and_then(|s| s.metrics.get(&m));
        f(m.of(r), &|v| m.show(v))
            + &spread.map_or(String::new(), |s| format!(" ± {}", m.show(s.std)))
    };
    let trained = r.seeds.as_ref().map_or(1, |s| s.run_ids.len());
    let mut name = r.run_id.clone();
    match r.config["seeds"].as_u64() {
        Some(planned) if planned > trained as u64 => {
            name += &format!(" ({trained} of {planned} seeds)");
        }
        _ if trained > 1 => name += &format!(" ({trained} seeds)"),
        _ => {}
    }
    if !r.breaks.is_empty() {
        name += &format!(" ! breaks {}", r.breaks.join(", "));
    }
    let mut cells = vec![
        name,
        r.kind.clone(),
        match r.is_in_sample() {
            true => format!("{} (in-sample)", r.split_eval),
            false => r.split_eval.clone(),
        },
    ];
    cells.extend(extra_column(objective).map(metric));
    cells.extend(BOARD_METRICS.map(|(m, _)| metric(m)));
    cells.extend([
        f(r.cascade.as_ref().map(|c| c.coverage_s1), &pct),
        f(effective_accuracy(r), &pct),
        f(
            r.training.as_ref().map(|t| t.estimated_train_cost_usd),
            &|v| format!("${v:.3}"),
        ),
    ]);
    cells
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    fn rec(id: &str, accuracy: f64, cost: f64, p95: f64) -> LedgerRecord {
        let mut r = LedgerRecord::new("finetune", id, "english");
        r.metrics.accuracy = Some(accuracy);
        r.metrics.p95_ms = Some(p95);
        r.cascade = Some(LedgerCascade::keep_all(0.0, accuracy, &Rates::default()).unwrap());
        r.cascade.as_mut().unwrap().cost_per_1k_correct_usd = cost;
        r
    }

    #[test]
    fn the_board_lists_test_finals_in_the_order_they_were_taken() {
        let fin = |id: &str, at: &str, accuracy: f64| {
            let mut r = rec(id, accuracy, 1.0, 10.0);
            r.kind = "climb_final".into();
            r.split_eval = "test".into();
            r.timestamp_utc = at.into();
            r
        };
        let rows = board_rows(
            vec![
                fin("later_better", "2026-02-01T00:00:00Z", 0.9),
                rec("val_run", 0.5, 1.0, 10.0),
                fin("first", "2026-01-01T00:00:00Z", 0.4),
            ],
            Metric::Accuracy,
            &[],
            false,
        );
        let ids: Vec<&str> = rows.iter().map(|r| r.run_id.as_str()).collect();
        // Never a leaderboard on test: finals come after the val runs, oldest first.
        assert_eq!(ids, ["val_run", "first", "later_better"]);
    }

    fn tmp(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("lemmata_ledger_{}_{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir.join("runs/ledger.jsonl")
    }

    #[test]
    fn costs_match_the_worked_example() {
        let r = Rates::default();
        // g6.xlarge at $0.805/h, 20 ms an item: $0.0045 per 1,000 items.
        let s1 = system1_cost_per_1k(0.020, &r);
        assert!((s1 - 0.004_472_2).abs() < 1e-6, "{s1}");
        assert_eq!(format!("{s1:.4}"), "0.0045");
        // 18.8% deferred at $0.005 a call.
        let s2 = system2_cost_per_1k(0.188, &r);
        assert!((s2 - 0.94).abs() < 1e-12, "{s2}");
        // Kept: 81.2% at 90% accuracy; deferred: 18.8% at System 2's 98%.
        let c = cost_per_1k_correct(s1, s2, 0.90, 0.812, &r);
        let effective = 0.812 * 0.90 + 0.188 * 0.98;
        assert!((c - (s1 + s2) / effective).abs() < 1e-12, "{c}");
        // Without deferral it is the System 1 cost over the accuracy.
        assert!((cost_per_1k_correct(s1, 0.0, 0.8, 1.0, &r) - s1 / 0.8).abs() < 1e-12);
        // 142.5 s of training on the L4.
        let t = training_cost_usd(142.5, &r);
        assert!((t - 142.5 / 3600.0 * 0.805).abs() < 1e-12 && format!("{t:.3}") == "0.032");
    }

    #[test]
    fn a_finetune_record_reads_its_cost_and_settings_from_the_training_manifest() {
        let dir = tmp("finetune").with_file_name("artifacts");
        std::fs::create_dir_all(&dir).unwrap();
        let manifest = serde_json::json!({
            "run_id": "ft_eurobert_0a1b2c3d",
            "base_model": {"checkpoint_slug": "eurobert", "max_len": 4096},
            "method": {"mode": "dora", "r": 16},
            "hyperparameters": {"class_weights": "auto", "epochs": 4, "lr_lora": 2e-4, "seed": 42},
            "chunking": {"strategy": "head-tail", "max_windows": 4},
            "environment": {"gpu_name": "NVIDIA L4", "wall_time_secs": 142.5},
            "results": {"val_best_raw": {
                "nll": 0.5, "true_nll": 0.4, "accuracy": 0.8, "macro_f1": 0.7, "ece": 0.1
            }},
        });
        std::fs::write(dir.join("training_manifest.json"), manifest.to_string()).unwrap();
        let rec =
            LedgerRecord::from_finetune("ft_1", "eurobert+x", &dir, &Rates::default()).unwrap();
        assert_eq!(
            (rec.kind.as_str(), rec.run_id.as_str()),
            ("finetune", "ft_1")
        );
        let t = rec.training.unwrap();
        assert_eq!((t.gpu_name.as_str(), t.wall_secs), ("NVIDIA L4", 142.5));
        assert!((t.estimated_train_cost_usd - 142.5 / 3600.0 * 0.805).abs() < 1e-12);
        let c = &rec.config;
        assert_eq!(
            (c["method"].as_str(), c["rank"].as_u64()),
            (Some("dora"), Some(16))
        );
        assert_eq!(
            (c["max_len"].as_u64(), c["chunk_strategy"].as_str()),
            (Some(4096), Some("head-tail"))
        );
        assert_eq!(c["class_weights"], "auto");
        assert_eq!(c["bundle_run_id"], "ft_eurobert_0a1b2c3d");
        assert_eq!(rec.artifact_dir.as_deref(), Some(dir.as_path()));
        let val = &rec.metrics;
        assert_eq!(
            [val.accuracy, val.macro_f1, val.nll, val.ece, val.p50_ms],
            [Some(0.8), Some(0.7), Some(0.4), Some(0.1), None]
        );
        assert_eq!(c["eval_source"], "train_py_val");
    }

    #[test]
    fn records_round_trip_and_a_torn_line_is_skipped() {
        let path = tmp("round_trip");
        assert!(read(&path).unwrap().is_empty(), "no ledger yet");
        let a = rec("a", 0.8, 1.0, 20.0);
        let b = rec("b", 0.9, 2.0, 30.0);
        append(&path, &a).unwrap();
        append(&path, &b).unwrap();
        let back = read(&path).unwrap();
        assert_eq!(back.len(), 2);
        assert_eq!(back[1].run_id, "b");
        assert_eq!(back[1].metrics, b.metrics);
        assert_eq!(back[1].cascade, b.cascade);

        // A writer died mid-line: the next append starts a new line, and both readers skip it.
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        std::io::Write::write_all(&mut f, b"{\"run_id\": \"torn").unwrap();
        assert_eq!(read(&path).unwrap().len(), 2);
        append(&path, &rec("c", 0.7, 1.0, 10.0)).unwrap();
        let ids: Vec<String> = read(&path).unwrap().into_iter().map(|r| r.run_id).collect();
        assert_eq!(ids, ["a", "b", "c"]);
    }

    #[test]
    fn only_a_final_record_carries_test_metrics() {
        let path = tmp("test_split");
        let mut r = rec("a", 0.8, 1.0, 20.0);
        r.split_eval = "test".into();
        let e = append(&path, &r).unwrap_err().to_string();
        assert!(e.contains("climb finalize"), "{e}");
        r.kind = "climb_final".into();
        append(&path, &r).unwrap();
    }

    #[test]
    fn concurrent_appends_do_not_interleave() {
        let path = tmp("concurrent");
        let writers: Vec<_> = (0..4)
            .map(|w| {
                let path = path.clone();
                std::thread::spawn(move || {
                    for i in 0..25 {
                        let mut r = rec(&format!("w{w}_{i}"), 0.5, 1.0, 1.0);
                        // Long lines make a torn or interleaved write likely without the lock.
                        r.config = serde_json::json!({ "pad": "x".repeat(20_000) });
                        append(&path, &r).unwrap();
                    }
                })
            })
            .collect();
        for w in writers {
            w.join().unwrap();
        }
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(text.lines().count(), 100);
        let back = read(&path).unwrap();
        assert_eq!(back.len(), 100, "every line is a whole record");
        for w in 0..4 {
            let mine: Vec<String> = back
                .iter()
                .filter(|r| r.run_id.starts_with(&format!("w{w}_")))
                .map(|r| r.run_id.clone())
                .collect();
            let expected: Vec<String> = (0..25).map(|i| format!("w{w}_{i}")).collect();
            assert_eq!(mine, expected);
        }
    }

    #[test]
    fn the_pareto_front_drops_dominated_records_and_keeps_ties() {
        let records = vec![
            rec("best", 0.9, 1.0, 20.0),
            rec("tie", 0.9, 1.0, 20.0),
            rec("dominated", 0.8, 2.0, 30.0),
            rec("cheaper", 0.7, 0.5, 30.0),
            rec("faster", 0.6, 3.0, 5.0),
        ];
        let mut missing = rec("no_cost", 0.85, 0.0, 10.0);
        missing.cascade = None;
        let mut all = records.clone();
        all.push(missing);
        let ids: Vec<String> = pareto(&all, Metric::Accuracy)
            .into_iter()
            .map(|r| r.run_id)
            .collect();
        // `no_cost` beats `best` on latency, so it stays: a missing cost is worst, not fatal.
        assert_eq!(ids, ["best", "tie", "cheaper", "faster", "no_cost"]);
    }

    #[test]
    fn sort_puts_the_best_first_and_missing_values_last() {
        let mut records = vec![
            rec("mid", 0.8, 2.0, 1.0),
            rec("low", 0.6, 0.5, 1.0),
            rec("high", 0.9, 3.0, 1.0),
        ];
        records[0].metrics.nll = Some(0.4);
        records[2].metrics.nll = Some(0.3);
        let order = |records: &[LedgerRecord]| -> Vec<String> {
            records.iter().map(|r| r.run_id.clone()).collect()
        };
        sort_records(&mut records, Metric::Accuracy);
        assert_eq!(order(&records), ["high", "mid", "low"]);
        sort_records(&mut records, Metric::CostPer1kCorrect);
        assert_eq!(order(&records), ["low", "mid", "high"]);
        sort_records(&mut records, Metric::Nll);
        assert_eq!(order(&records), ["high", "mid", "low"]);
    }

    #[test]
    fn test_split_finals_come_last_and_stay_out_of_the_front() {
        let rec = |id: &str, split: &str, acc: f64| {
            let mut r = LedgerRecord::new("climb", id, "english");
            r.split_eval = split.into();
            r.split_sha256 = split.into();
            r.metrics.accuracy = Some(acc);
            r.cascade = LedgerCascade::keep_all(0.02, acc, &Rates::default());
            r.metrics.p95_ms = Some(20.0);
            r
        };
        let rows = |pareto| {
            let records = vec![
                rec("final", "test", 0.99),
                rec("a", "val", 0.8),
                rec("b", "val", 0.9),
            ];
            assert_eq!(val_files(&records), 1, "the test file is not one of them");
            let ids: Vec<String> = board_rows(records, Metric::Accuracy, &[], pareto)
                .into_iter()
                .map(|r| r.run_id)
                .collect();
            ids
        };
        assert_eq!(rows(false), ["b", "a", "final"]);
        assert_eq!(rows(true), ["b", "final"]);
    }

    /// A record replaces the ones before it whose launches it holds, and a second record of the same
    /// training counts once.
    #[test]
    fn each_launch_and_each_training_is_billed_once() {
        let attempt = |kind: &str, id: &str, usd: f64, jobs: Value| {
            let mut r = LedgerRecord::new(kind, id, "eurobert");
            r.parent_run_id = kind.starts_with("climb_").then(|| "run".into());
            r.training = Some(LedgerTraining {
                gpu_name: String::new(),
                wall_secs: 60.0,
                estimated_train_cost_usd: usd,
            });
            r.config["jobs"] = jobs;
            r
        };
        let billed_ids = |records: &[LedgerRecord]| -> Vec<String> {
            billed(records).map(|r| r.run_id.clone()).collect()
        };
        let rented = [
            attempt("climb_failed", "first", 1.0, json!(["a"])),
            // This host trained it in between.
            attempt("climb_failed", "here", 7.0, Value::Null),
            attempt("climb_interrupted", "second", 2.0, json!(["a", "b"])),
            // Its result could not be read, twice.
            attempt("climb_failed", "third", 3.0, json!(["a", "b", "c"])),
            attempt("finetune", "run", 3.0, json!(["a", "b", "c"])),
        ];
        assert_eq!(billed_ids(&rented[..3]), ["here", "second"]);
        assert_eq!(billed_ids(&rented), ["here", "run"]);

        let once = attempt("finetune", "run", 1.0, Value::Null);
        let mut longer = once.clone();
        longer.training.as_mut().unwrap().wall_secs = 90.0;
        assert_eq!(billed(&[once.clone(), once.clone()]).count(), 1);
        assert_eq!(billed(&[once, longer]).count(), 2, "it trained on");
    }

    /// The board says which runs the plan rules out, and which recipes are not complete.
    #[test]
    fn the_board_marks_a_broken_bound_and_missing_seeds() {
        let mut records = vec![rec("slow", 0.9, 1.0, 60.0), rec("fast", 0.8, 1.0, 30.0)];
        for r in &mut records {
            r.split_eval = "val".into();
        }
        records[1].config["seeds"] = json!(3);
        let bound = ["p95_ms<=45".parse().unwrap()];
        let rows = board_rows(records, Metric::Accuracy, &bound, false);
        let table = board_markdown(&rows, Metric::Accuracy);
        assert!(table.contains("| slow ! breaks p95_ms<=45 |"), "{table}");
        assert!(table.contains("| fast (1 of 3 seeds) |"), "{table}");
    }

    /// A run that breaks a bound does not push one that keeps it off the front, and an attempt that
    /// failed is never on it.
    #[test]
    fn the_pareto_front_is_of_the_runs_that_can_ship() {
        let mut records = vec![rec("better", 0.9, 1.0, 20.0), rec("keeps", 0.8, 2.0, 30.0)];
        for (r, nll) in records.iter_mut().zip([0.9, 0.3]) {
            r.split_eval = "val".into();
            r.metrics.nll = Some(nll);
        }
        let mut failed = LedgerRecord::new("climb_failed", "failed", "english");
        failed.split_eval = "-".into();
        records.push(failed);
        let front = |bound: &str| -> Vec<String> {
            let bound = [bound.parse().unwrap()];
            let rows = board_rows(records.clone(), Metric::Accuracy, &bound, true);
            rows.into_iter().map(|r| r.run_id).collect()
        };
        assert_eq!(front("nll<=1"), ["better"]);
        assert_eq!(front("nll<=0.5"), ["keeps"]);
        assert!(front("nll<=0.1").is_empty());
    }

    #[test]
    fn a_recipe_ranks_by_the_mean_of_its_seeds_not_by_the_lucky_one() {
        let seed = |id: &str, accuracy: f64| {
            let mut r = rec(id, accuracy, 1.0, 10.0);
            r.config = serde_json::json!({"recipe": "a"});
            r.training = Some(LedgerTraining {
                gpu_name: String::new(),
                wall_secs: 10.0,
                estimated_train_cost_usd: 0.5,
            });
            r
        };
        let steady = rec("steady", 0.8, 1.0, 10.0);
        let records = vec![seed("s1", 0.6), steady, seed("s2", 0.9), seed("s3", 0.75)];
        let rows = board_rows(records, Metric::Accuracy, &[], false);
        let ids: Vec<&str> = rows.iter().map(|r| r.run_id.as_str()).collect();
        assert_eq!(
            ids,
            ["steady", "s2"],
            "0.75 on average, though one seed got 0.9"
        );
        let seeds = rows[1].seeds.as_ref().unwrap();
        assert_eq!(seeds.run_ids, ["s2", "s3", "s1"]);
        let accuracy = seeds.metrics[&Metric::Accuracy];
        assert!((accuracy.mean - 0.75).abs() < 1e-12 && (accuracy.std - 0.15).abs() < 1e-12);
        assert!(
            !seeds.metrics.contains_key(&Metric::PrAuc),
            "no seed has it"
        );
        assert_eq!(
            rows[1].training.as_ref().unwrap().estimated_train_cost_usd,
            1.5
        );
        let table = board_table(&rows, Metric::Accuracy);
        assert!(
            table.contains("s2 (3 seeds)") && table.contains("75.0% ± 15.0%"),
            "{table}"
        );
    }

    #[test]
    fn a_constraint_reads_as_it_is_written_and_a_missing_metric_breaks_it() {
        let c: Constraint = " worst-slice-f1 >= 0.75".parse().unwrap();
        assert_eq!(c.to_string(), "worst_slice_f1>=0.75");
        let mut r = rec("r", 0.9, 1.0, 45.0);
        assert!(!c.holds(&r), "not measured, so not shown");
        r.metrics.worst_slice_f1 = Some(0.75);
        assert!(c.holds(&r));
        let fast = |s: &str| s.parse::<Constraint>().unwrap().holds(&r);
        assert!(fast("p95_ms<=45") && !fast("p95_ms<=44.9") && fast("cost_per_1k_correct<=1"));
        for bad in [
            "ece",
            "ece<0.1",
            "ece<=x",
            "ece<=NaN",
            "speed<=1",
            "0<=ece<=1",
            "0<=ece>=1",
        ] {
            assert!(bad.parse::<Constraint>().is_err(), "{bad}");
        }
    }

    #[test]
    fn system_2_policies_have_a_board_and_a_front_of_their_own() {
        let mut policy = rec("policy", 0.7, 5.0, 10.0);
        policy.kind = "defer".into();
        policy.cascade.as_mut().unwrap().effective_accuracy = Some(0.97);
        let model = rec("model", 0.8, 1.0, 10.0);
        // The model's front ignores the policy's 97%, which rests on an assumed System 2.
        let rows = board_rows(vec![policy, model], Metric::Accuracy, &[], true);
        let ids: Vec<&str> = rows.iter().map(|r| r.run_id.as_str()).collect();
        assert_eq!(ids, ["model", "policy"]);
        let table = board_table(&rows, Metric::PrAuc);
        let (models, policies) = table.split_once("System 1 with System 2").unwrap();
        assert!(
            models.contains("model") && !models.contains("policy"),
            "{table}"
        );
        assert!(
            policies.contains("97.0%") && models.contains("pr_auc"),
            "{table}"
        );
    }

    #[test]
    fn the_markdown_board_is_a_table() {
        let mut r = rec("ft_a", 0.874, 0.994, 27.1);
        r.metrics.macro_f1 = Some(0.851);
        let rows = [r, LedgerRecord::new("probe", "p1", "english")];
        let md = board_markdown(&rows, Metric::Accuracy);
        let lines: Vec<&str> = md.lines().collect();
        assert_eq!(lines.len(), 4, "{md}");
        assert!(
            lines[0].starts_with("| Run ") && lines[0].ends_with(" |"),
            "{md}"
        );
        assert!(lines[1].starts_with("| --- |"), "{md}");
        let cells = |l: &str| l.matches('|').count();
        assert!(lines.iter().all(|l| cells(l) == cells(lines[0])), "{md}");
        assert!(
            lines[2].contains("| ft_a |") && lines[2].contains("87.4%"),
            "{md}"
        );
        assert!(lines[2].contains("$0.9940"), "{md}");
        assert!(
            lines[3].contains("| p1 | probe |") && lines[3].contains("| - |"),
            "{md}"
        );
    }
}
