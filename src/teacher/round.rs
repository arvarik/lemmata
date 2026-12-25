//! `lemmata teacher round`: the flywheel of spec §4. Each round queues the pool rows System 1 is
//! least sure of, has the teacher label them, merges the accepted rows with the gold train rows,
//! refits the probes (Tier 1) and/or distills a fine-tune (Tier 2), and promotes a candidate only
//! when val accuracy and NLL do not get worse. `test.jsonl` only keeps its rows out of the queue.

use std::collections::HashSet;
use std::ffi::OsString;
use std::io::Write;
use std::ops::ControlFlow;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::Parser;
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::label::{self, LabelOptions};
use super::select::{self, NEAR_DUP_THRESHOLD, SelectOptions, SelectSummary};
use crate::cli::{FinetuneRunArgs, ProviderName, TeacherRoundArgs, Tier};
use crate::datasource::DataItem;
use crate::engine::cache::replace_file;
use crate::engine::cascade::DeferFit;
use crate::engine::climb::{DEFER_CONFIDENCE, FinetuneArgv};
use crate::engine::ledger::{
    LedgerCascade, LedgerMetrics, LedgerRecord, LedgerTraining, Rates, content_id,
    cost_per_1k_correct, record_run, system1_cost_per_1k, system2_cost_per_1k,
};
use crate::engine::probe::{
    BUNDLE_FILE, POLICY_FILE, ProbeBundle, ProbeFitOptions, RefreshOptions, ValMetrics, classifier,
    refresh, val_gate, val_metrics, write_json,
};
use crate::engine::stats::interpolated_percentile;
use crate::engine::{
    CascadeRouter, ClassifierConfig, TrainedInputsFilter, file_sha256_hex, read_dataset_items,
};
use crate::finetune::RunOutcome;
use crate::model::{ModelSpec, Question};
use crate::provider::aws::AwsProvider;
use crate::provider::{ComputeProvider, JobHardwareSpec, ModelKind, Secret, worst_case_usd};

/// A round's system: what `-c` loads, the probe bundle it scores with, and its deferral policy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct System {
    pub model: String,
    pub probe: Option<PathBuf>,
    pub policy: Option<PathBuf>,
}

/// A tier's candidate against the champion on val.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gate {
    pub promoted: bool,
    pub reason: String,
    pub candidate: ValMetrics,
}

/// `round_<k>/round.json`; round 0 is the starting system. Written after each step, so a rerun
/// goes on after the last step done, and skips the round once `complete` with the tiers it asks for.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Round {
    pub round: u32,
    pub complete: bool,
    /// The pool, splits, schema, and starting model the flywheel runs on.
    pub inputs: String,
    pub gold_rows: usize,
    pub teacher_rows: usize,
    /// Of `train.jsonl`, and of `teacher_rows.jsonl` (empty in round 0).
    pub gold_sha256: String,
    pub teacher_sha256: String,
    /// What this round's labelling and audit cost.
    pub teacher_cost_usd: f64,
    pub training: Option<LedgerTraining>,
    pub tier1: Option<Gate>,
    pub tier2: Option<Gate>,
    /// The champion: the system this round ends with, its val metrics, and its operating point.
    pub system: System,
    pub val: ValMetrics,
    pub cascade: Option<LedgerCascade>,
    /// Its `teacher_round` ledger record.
    pub run_id: Option<String>,
    /// Tier 2 training hyperparameters explicitly set for this round (omitted when unset).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epochs: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora_rank: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lr: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lr_head: Option<f64>,
    /// Remote provider used for Tier 2 training (e.g. `"aws"`), omitted for local training.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
}

impl Round {
    fn label(&self) -> &'static str {
        match (&self.tier1, &self.tier2) {
            _ if self.round == 0 => "base",
            (_, Some(g)) if g.promoted => "tier 2 distill",
            (Some(g), _) if g.promoted => "tier 1 probe",
            _ => "kept",
        }
    }

    /// Whether a run with `--tier` has nothing left to do in this round.
    fn done(&self, tier: Tier) -> bool {
        self.complete
            && (tier == Tier::Two || self.tier1.is_some())
            && (tier == Tier::One || self.tier2.is_some())
    }

    /// Go on from the champion of the round before when this round's is worse: a rerun with
    /// another `--tier` can have promoted a new one there.
    fn rebase(&mut self, prev: &Round, drop: f64, rise: f64) {
        let (holds, reason) = val_gate(&prev.val, &self.val, drop, rise, "system");
        if holds {
            return;
        }
        (self.system, self.val) = (prev.system.clone(), prev.val.clone());
        for gate in [&mut self.tier1, &mut self.tier2].into_iter().flatten() {
            if gate.promoted {
                (gate.promoted, gate.reason) = (false, reason.clone());
            }
        }
    }
}

struct Flywheel<'a> {
    a: &'a TeacherRoundArgs,
    questions: std::collections::BTreeMap<String, Question>,
    val: Vec<DataItem>,
    cal: Vec<DataItem>,
    val_sha: String,
    inputs: String,
    rates: Rates,
    /// Lower-bound worst-case USD for one AWS Tier 2 launch (`Some` when `--provider aws` trains Tier 2).
    aws_min_launch_usd: Option<(f64, f64)>,
}

/// Tier 2 trainer hook: trains a prepared `FinetuneRunArgs` locally or on a remote provider and
/// returns the training outcome alongside optional provider-billed USD.
pub type Tier2Trainer<'a> =
    dyn Fn(&FinetuneRunArgs, Option<u32>) -> Result<(RunOutcome, Option<f64>)> + 'a;

/// Sum of AWS-billed Tier 2 training USD across completed rounds in `done`.
fn aws_spent_usd(done: &[Round]) -> f64 {
    done.iter()
        .filter(|r| r.provider.as_deref() == Some("aws"))
        .filter_map(|r| r.training.as_ref())
        .map(|t| t.estimated_train_cost_usd)
        .sum()
}

/// Validate hyperparameter, diversity, and remote-provider bounds before spending teacher budget
/// or touching cloud resources.
fn validate_args(a: &TeacherRoundArgs) -> Result<()> {
    if a.epochs == Some(0) {
        bail!("--epochs must be >= 1, not 0");
    }
    if a.lora_rank == Some(0) {
        bail!("--lora-rank must be >= 1, not 0");
    }
    if let Some(lr) = a.lr
        && !(lr.is_finite() && lr > 0.0)
    {
        bail!("--lr must be finite and > 0, not {lr}");
    }
    if let Some(lr_head) = a.lr_head
        && !(lr_head.is_finite() && lr_head > 0.0)
    {
        bail!("--lr-head must be finite and > 0, not {lr_head}");
    }
    if !(a.max_similarity.is_finite() && (0.0..=1.0).contains(&a.max_similarity)) {
        bail!(
            "--max-similarity must be between 0 and 1, not {}",
            a.max_similarity
        );
    }
    if a.remote.detach {
        bail!(
            "--detach cannot be used with `teacher round`: each round must wait for training to finish so it can verify artifacts, evaluate on gold val, and gate promotion. Run without --detach, or use `lemmata finetune run --provider aws --detach`."
        );
    }
    if a.remote.on.provider.is_some() && a.cpu {
        bail!("--cpu does not work with --provider: the rented machine has a GPU.");
    }
    if a.remote.on.provider.is_some()
        && a.remote.on.send_hf_token
        && Secret::from_env("HF_TOKEN").is_none()
    {
        bail!("--send-hf-token sends the variable HF_TOKEN, and it is not set.");
    }
    if let Some(budget) = a.remote.budget_usd
        && !(budget.is_finite() && budget > 0.0)
    {
        bail!("--budget-usd must be finite and > 0, not {budget}");
    }
    if let Some(hours) = a.remote.max_hours
        && !(hours.is_finite() && hours > 0.0)
    {
        bail!("--max-hours must be finite and > 0, not {hours}");
    }
    Ok(())
}

/// Default Tier 2 trainer for direct library callers of [`run`]: runs locally via
/// [`crate::finetune::run_from_args`].
fn default_tier2_trainer(
    ft: &FinetuneRunArgs,
    max_len: Option<u32>,
) -> Result<(RunOutcome, Option<f64>)> {
    match ft.remote.on.provider {
        None => Ok((crate::finetune::run_from_args(ft, max_len)?, None)),
        Some(ProviderName::Aws) => bail!(
            "`teacher::round::run` trains locally; pass an AWS trainer via `teacher::round::run_with_trainer` (as `lemmata teacher round --provider aws` does)"
        ),
    }
}

/// Minimum worst-case USD and TTL hours for one Tier 2 AWS launch, used to fail/stop before
/// spending paid teacher budget when the remaining AWS budget cannot cover another launch.
fn aws_min_launch_cost(
    aws: &AwsProvider,
    a: &TeacherRoundArgs,
    start_spec: &ModelSpec,
) -> Result<(f64, f64)> {
    let params_billion = start_spec
        .family
        .param_count()
        .strip_suffix('M')
        .and_then(|m| m.parse::<f64>().ok())
        .map(|m| m / 1e3);
    let hardware = JobHardwareSpec {
        kind: ModelKind::Encoder,
        params_billion,
        qlora: false,
        expected_minutes: None,
        instance_type: a.remote.on.instance_type.clone(),
        dataset_bytes: None,
        dataset_rows: None,
        estimated_tokens: None,
    };
    let hours = a.remote.max_hours.unwrap_or(aws.config().max_hours_default);
    let hourly = aws.estimate_hourly_usd(&hardware)?;
    Ok((worst_case_usd(hourly, (hours * 3600.0) as u64), hours))
}

/// Run rounds 1 to `--rounds` after the starting system, skipping the complete ones; one that
/// lacks a tier of `--tier` runs it on the rows already labelled. Stops early when the teacher
/// budget is spent or the pool has no row left to queue. `Break` carries the checkpoints of Tier 2
/// training that was interrupted.
pub fn run(a: &TeacherRoundArgs, max_len: Option<u32>) -> Result<ControlFlow<PathBuf, Vec<Round>>> {
    run_with_trainer(a, max_len, &default_tier2_trainer)
}

/// [`run`] with a custom Tier 2 trainer (used by the CLI binary to share `commands::provider::train_on_aws`).
pub fn run_with_trainer(
    a: &TeacherRoundArgs,
    max_len: Option<u32>,
    trainer: &Tier2Trainer<'_>,
) -> Result<ControlFlow<PathBuf, Vec<Round>>> {
    validate_args(a)?;
    let adapter = a.adapter.as_deref();
    let start_spec = ModelSpec::locate(&a.checkpoint, adapter)?;
    let aws_min_launch_usd = if a.remote.on.provider == Some(ProviderName::Aws) {
        if a.tier == Tier::One {
            crate::ui::warn(
                "--provider aws applies to Tier 2 fine-tuning; pass --tier 2 or --tier both to train on AWS.",
            );
            None
        } else if a.rounds > 0 {
            // Fail fast on missing AWS credentials/config/pricing before spending teacher budget.
            let aws = AwsProvider::open(a.remote.on.aws.options())?;
            aws.identity()?;
            Some(aws_min_launch_cost(&aws, a, &start_spec)?)
        } else {
            None
        }
    } else {
        None
    };
    let questions = crate::load_questions_from_file(&a.schema)?;
    crate::datasource::trajectory::ensure_split_rewrite(&a.split_dir)?;
    let split = |name: &str| a.split_dir.join(format!("{name}.jsonl"));
    let held_out = |name: &str| -> Result<Vec<DataItem>> {
        let path = split(name);
        if !path.exists() {
            bail!(
                "{} is missing: each round gates on val.jsonl and calibrates on cal.jsonl",
                path.display()
            );
        }
        let items = read_dataset_items(&path, &questions)?;
        super::ensure_gold_only(&items, &path)?;
        Ok(items)
    };
    let (val, cal) = (held_out("val")?, held_out("cal")?);
    let train = split("train");
    let gold = read_dataset_items(&train, &questions)?;
    let start = start_spec.as_arg(&a.checkpoint, adapter);
    let mut shas = Vec::new();
    for path in [
        &a.unlabeled,
        &a.schema,
        &train,
        &split("val"),
        &split("cal"),
        &split("test"),
    ] {
        shas.push(if path.exists() {
            file_sha256_hex(path)?
        } else {
            String::new()
        });
    }
    let fw = Flywheel {
        a,
        val,
        cal,
        val_sha: shas[3].clone(),
        inputs: content_id("flywheel", &(&start, &shas)),
        rates: Rates {
            gpu_hourly_usd: a.ledger.gpu_hourly_usd,
            ..Rates::default()
        },
        questions,
        aws_min_launch_usd,
    };

    let r0 = match fw.load(0)? {
        Some(r) => r,
        None => {
            let mut r = Round {
                round: 0,
                complete: true,
                inputs: fw.inputs.clone(),
                gold_rows: gold.len(),
                teacher_rows: 0,
                gold_sha256: shas[2].clone(),
                teacher_sha256: String::new(),
                teacher_cost_usd: 0.0,
                training: None,
                tier1: None,
                tier2: None,
                system: System {
                    model: start,
                    probe: None,
                    policy: None,
                },
                val: ValMetrics::default(),
                cascade: None,
                run_id: None,
                epochs: None,
                lora_rank: None,
                lr: None,
                lr_head: None,
                provider: None,
            };
            fw.score(&mut r)?;
            fw.save(&r)?;
            r
        }
    };
    let mut rounds = vec![r0];
    for k in 1..=a.rounds {
        match fw.round(k, &rounds, &gold, max_len, trainer)? {
            ControlFlow::Continue(Some(r)) => rounds.push(r),
            ControlFlow::Continue(None) => break,
            ControlFlow::Break(checkpoints) => return Ok(ControlFlow::Break(checkpoints)),
        }
    }
    Ok(ControlFlow::Continue(rounds))
}

impl Flywheel<'_> {
    fn dir(&self, k: u32) -> PathBuf {
        self.a.out.join(format!("round_{k}"))
    }

    fn load(&self, k: u32) -> Result<Option<Round>> {
        let path = self.dir(k).join("round.json");
        let Ok(text) = std::fs::read_to_string(&path) else {
            return Ok(None);
        };
        let r: Round = serde_json::from_str(&text)
            .with_context(|| format!("{} is not a round record", path.display()))?;
        if r.inputs != self.inputs {
            bail!(
                "{} ran on another pool, split, schema, or starting model. Use another --out",
                self.a.out.display()
            );
        }
        Ok(Some(r))
    }

    fn save(&self, r: &Round) -> Result<()> {
        let dir = self.dir(r.round);
        std::fs::create_dir_all(&dir)?;
        write_json(&dir.join("round.json"), r)
    }

    /// The queue rows of the rounds before `k` that are not queued again, as a file in `round_<k>/`
    /// (none when there is no such row). A row that the budget left without an answer is not among
    /// them, and with `--retry-errors` neither is one whose answer was an error.
    fn answered_before(&self, k: u32) -> Result<Vec<PathBuf>> {
        let mut again = vec!["over_budget"];
        if self.a.retry_errors {
            again.extend(["teacher_error", "terminal_error", "no_response"]);
        }
        let mut answered = String::new();
        for dir in (1..k).map(|j| self.dir(j)) {
            let row = |line: &str| serde_json::from_str::<serde_json::Value>(line);
            let mut open = HashSet::new();
            let rejected = std::fs::read_to_string(dir.join("labeled.rejected.jsonl"))?;
            for line in rejected.lines() {
                let row = row(line)?;
                if row["reasons"][0]
                    .as_str()
                    .is_some_and(|r| again.contains(&r))
                {
                    open.insert(row["id"].to_string());
                }
            }
            for line in std::fs::read_to_string(dir.join("queue.jsonl"))?.lines() {
                if !open.contains(&row(line)?["id"].to_string()) {
                    answered.push_str(line);
                    answered.push('\n');
                }
            }
        }
        if answered.is_empty() {
            return Ok(Vec::new());
        }
        std::fs::create_dir_all(self.dir(k))?;
        let path = self.dir(k).join("answered_before.jsonl");
        replace_file(&path, |out| Ok(out.write_all(answered.as_bytes())?))?;
        Ok(vec![path])
    }

    /// Check whether the remaining `--budget-usd` can cover another AWS Tier 2 launch.
    /// Returns `Ok(Some(remaining))` when a launch is covered (or no AWS budget cap is set),
    /// `Ok(None)` when prior rounds already spent the AWS budget (clean early stop), or `Err`
    /// when the configured `--budget-usd` cannot cover even a single launch.
    fn check_aws_budget(&self, done: &[Round]) -> Result<Option<f64>> {
        let Some(max_aws) = self.a.remote.budget_usd else {
            return Ok(None);
        };
        let spent_aws = aws_spent_usd(done);
        let remaining = (max_aws - spent_aws).max(0.0);
        let Some((min_launch_usd, hours)) = self.aws_min_launch_usd else {
            return Ok(Some(remaining));
        };
        if remaining + 1e-9 < min_launch_usd {
            if spent_aws > 0.0 {
                crate::ui::warn(&format!(
                    "The AWS training budget is spent: ${spent_aws:.4} of ${max_aws} (${remaining:.2} left, need at least ${min_launch_usd:.2} for another launch)"
                ));
                return Ok(None);
            }
            bail!(
                "--budget-usd {max_aws} cannot cover an AWS training launch (worst case ${min_launch_usd:.2} for {hours} h); raise --budget-usd or lower --max-hours."
            );
        }
        Ok(Some(remaining))
    }

    /// Round `k` after `done`: `None` when it stopped before selecting anything.
    fn round(
        &self,
        k: u32,
        done: &[Round],
        gold: &[DataItem],
        max_len: Option<u32>,
        trainer: &Tier2Trainer<'_>,
    ) -> Result<ControlFlow<PathBuf, Option<Round>>> {
        let a = self.a;
        let dir = self.dir(k);
        let (drop, rise) = (a.max_val_acc_drop, a.max_val_nll_rise);
        let prev = done.last().context("round 0 comes first")?;
        let mut r = match self.load(k)? {
            Some(r) if r.done(a.tier) => {
                let _ = crate::ui::term::eprint_status(&format!("Round {k} is complete: skipped"));
                return Ok(ControlFlow::Continue(Some(r)));
            }
            Some(mut r) => {
                if r.complete {
                    let _ = crate::ui::term::eprint_status(&format!(
                        "Round {k} never ran this --tier: continuing with existing rows"
                    ));
                    r.complete = false;
                }
                r.rebase(prev, drop, rise);
                r
            }
            None => {
                let spent: f64 = done.iter().map(|r| r.teacher_cost_usd).sum();
                if let Some(max) = a.max_teacher_usd
                    && spent >= max
                {
                    let _ = crate::ui::term::eprint_status(&format!(
                        "Teacher budget spent: ${spent:.4} of ${max}"
                    ));
                    return Ok(ControlFlow::Continue(None));
                }
                if self.aws_min_launch_usd.is_some()
                    && a.remote.budget_usd.is_some()
                    && self.check_aws_budget(done)?.is_none()
                {
                    return Ok(ControlFlow::Continue(None));
                }
                // 1. Select, leaving out the rows answered in earlier rounds. The queue of an
                // earlier attempt at this round is kept, so label reuses its answers item for item. An
                // empty one is not: other flags can fill it.
                let queue = dir.join("queue.jsonl");
                // An OOD profile only scores the model that it was fitted with, and a conformal
                // profile the model with its probes.
                let (start, now) = (&done[0].system, &prev.system);
                let ood = (a.ood.clone()).filter(|_| now.model == start.model);
                if a.ood.is_some() && ood.is_none() {
                    crate::ui::warn(&format!(
                        "Round {k} selects without --ood: the profile fits the starting model, and tier 2 has replaced it"
                    ));
                }
                let conformal = (a.conformal.clone())
                    .filter(|_| (&now.model, &now.probe) == (&start.model, &start.probe));
                if a.conformal.is_some() && conformal.is_none() {
                    crate::ui::warn(&format!(
                        "Round {k} selects without --conformal: the profile fits the starting system, and an earlier round has replaced it"
                    ));
                }
                let earlier = std::fs::read_to_string(queue.with_extension("summary.json")).ok();
                let earlier = earlier.map(|text| serde_json::from_str::<SelectSummary>(&text));
                let selected = match earlier.transpose()?.filter(|s| s.queued > 0) {
                    Some(selected) => selected,
                    None => select::run(&SelectOptions {
                        unlabeled: a.unlabeled.clone(),
                        split_dir: a.split_dir.clone(),
                        schema: a.schema.clone(),
                        model: ModelSpec::resolve(&prev.system.model, None)?,
                        probe: prev.system.probe.clone(),
                        policy: prev.system.policy.clone(),
                        conformal,
                        ensemble: a.ensemble.clone(),
                        ood,
                        only_flagged: a.only_flagged,
                        max_queries: a.max_queries_per_round,
                        near_dup_threshold: NEAR_DUP_THRESHOLD,
                        diverse: !a.no_diverse,
                        max_similarity: a.max_similarity,
                        exclude: self.answered_before(k)?,
                        output: queue.clone(),
                    })?,
                };
                if selected.queued == 0 {
                    let flagged = if a.only_flagged { "flagged " } else { "" };
                    let _ = crate::ui::term::eprint_status(&format!(
                        "Round {k}: no {flagged}pool row is left to queue"
                    ));
                    return Ok(ControlFlow::Continue(None));
                }
                // 2. Label. The val audit runs once: later rounds read its cached result. Label
                // reuses and counts the answers an earlier attempt at this round paid for, so the
                // budget left is what earlier rounds did not spend.
                let labelled = label::run(&LabelOptions {
                    queue: queue.clone(),
                    schema: a.schema.clone(),
                    teacher: a.who.teacher(),
                    max_teacher_usd: a.max_teacher_usd.map(|max| max - spent),
                    min_teacher_confidence: a.min_teacher_confidence,
                    audit_val: a.audit_val_sample.map(|_| a.split_dir.join("val.jsonl")),
                    audit_val_sample: a.audit_val_sample.unwrap_or(0),
                    min_teacher_val_acc: a.min_teacher_val_acc,
                    round: k,
                    output: dir.join("labeled.jsonl"),
                    audit_cache_dir: (a.audit_cache_dir.clone())
                        .unwrap_or_else(|| a.out.join("audit")),
                    retry_errors: a.retry_errors,
                })?;
                record_run(
                    &a.ledger,
                    &LedgerRecord::from_teacher_label(&labelled, &queue, k)?,
                );
                let _ = crate::ui::term::eprint_status(&format!(
                    "Round {k}: {} of {} queued rows labelled, {}",
                    labelled.accepted,
                    selected.queued,
                    crate::ui::term::fmt_cost_usd(labelled.cost_usd)
                ));
                // The teacher stops before the budget, not past it: what is left can be too little
                // for one more answer, and then there is nothing new to train on.
                if labelled.accepted == 0 && labelled.rejected_by_reason.contains_key("over_budget")
                {
                    let _ = crate::ui::term::eprint_status(
                        "Teacher budget spent: remaining budget buys no answer",
                    );
                    return Ok(ControlFlow::Continue(None));
                }
                // 3. Merge: gold rows, then every teacher row so far whose state no gold row has.
                let gold_filter = TrainedInputsFilter::from_items(gold);
                let mut teacher = Vec::new();
                for j in 1..=k {
                    let path = self.dir(j).join("labeled.jsonl");
                    teacher.extend(
                        read_dataset_items(&path, &self.questions)?
                            .into_iter()
                            .filter(|row| {
                                !gold_filter
                                    .check_overlap(std::slice::from_ref(row))
                                    .has_overlap()
                            }),
                    );
                }
                let teacher_path = dir.join("teacher_rows.jsonl");
                std::fs::create_dir_all(&dir)?;
                replace_file(&teacher_path, |out| {
                    for item in &teacher {
                        serde_json::to_writer(&mut *out, item)?;
                        out.write_all(b"\n")?;
                    }
                    Ok(())
                })?;
                let mut merged = std::fs::read(a.split_dir.join("train.jsonl"))?;
                if merged.last().is_some_and(|b| *b != b'\n') {
                    merged.push(b'\n');
                }
                merged.extend(std::fs::read(&teacher_path)?);
                replace_file(&dir.join("train_merged.jsonl"), |out| {
                    Ok(out.write_all(&merged)?)
                })?;
                let r = Round {
                    round: k,
                    complete: false,
                    inputs: self.inputs.clone(),
                    gold_rows: gold.len(),
                    teacher_rows: teacher.len(),
                    gold_sha256: prev.gold_sha256.clone(),
                    teacher_sha256: file_sha256_hex(&teacher_path)?,
                    teacher_cost_usd: labelled.cost_usd,
                    training: None,
                    tier1: None,
                    tier2: None,
                    system: prev.system.clone(),
                    val: prev.val.clone(),
                    cascade: None,
                    run_id: None,
                    epochs: None,
                    lora_rank: None,
                    lr: None,
                    lr_head: None,
                    provider: None,
                };
                self.save(&r)?;
                r
            }
        };

        // 4. Tier 1: refit the champion's probes on the merged rows.
        if matches!(a.tier, Tier::One | Tier::Both) && r.tier1.is_none() {
            let out = dir.join("tier1");
            std::fs::create_dir_all(&out)?;
            let bundle = out.join(BUNDLE_FILE);
            if let Some(probe) = &r.system.probe {
                replace_file(&bundle, |out| {
                    let mut src = std::fs::File::open(probe)?;
                    std::io::copy(&mut src, out)?;
                    Ok(())
                })?;
            } else if bundle.exists() {
                std::fs::remove_file(&bundle)?;
            }
            let spec = ModelSpec::resolve(&r.system.model, None)?;
            let report = refresh(&RefreshOptions {
                fit: ProbeFitOptions {
                    strategy: ClassifierConfig::with_model_spec(&spec).chunk_strategy,
                    teacher_weight: a.teacher_weight,
                    embedding_cache: Some(a.out.join("embeddings.safetensors")),
                    only: None,
                },
                spec,
                questions: self.questions.clone(),
                split_dir: a.split_dir.clone(),
                teacher_data: vec![dir.join("teacher_rows.jsonl")],
                // Step 6 fits the policy of whichever system wins.
                target_accuracy: None,
                confidence: DEFER_CONFIDENCE,
                max_val_acc_drop: drop,
                max_val_nll_rise: rise,
                out: out.clone(),
            })?;
            record_run(
                &a.ledger,
                &LedgerRecord::from_refresh(&report, &r.system.model, &a.split_dir, &out)?,
            );
            let _ =
                crate::ui::term::eprint_status(&format!("Round {k}, tier 1: {}", report.reason));
            if report.promoted {
                r.system.probe = Some(bundle);
                r.val = report.candidate.clone();
            }
            r.tier1 = Some(Gate {
                promoted: report.promoted,
                reason: report.reason,
                candidate: report.candidate,
            });
            self.save(&r)?;
        }

        // 5. Tier 2: fine-tune the base on the merged rows with distillation; val and cal come
        // from the split, and its test.jsonl only guards against overlap.
        if matches!(a.tier, Tier::Two | Tier::Both) && r.tier2.is_none() {
            let aws_remaining =
                if self.aws_min_launch_usd.is_some() && a.remote.budget_usd.is_some() {
                    match self.check_aws_budget(done)? {
                        Some(rem) => Some(rem),
                        None => return Ok(ControlFlow::Continue(None)),
                    }
                } else {
                    a.remote.budget_usd
                };
            let out = dir.join("tier2");
            let argv: [OsString; 2] = ["--schema".into(), a.schema.clone().into()];
            let mut ft = FinetuneArgv::try_parse_from(argv)?.run;
            let p = &mut ft.prepare;
            p.split_dir = Some(a.split_dir.clone());
            p.train = Some(dir.join("train_merged.jsonl"));
            p.checkpoint = a.checkpoint.trim().to_string();
            (p.distill_alpha, p.distill_temp, p.teacher_weight) =
                (a.distill_alpha, a.distill_temp, a.teacher_weight);
            p.out = out.clone();
            if a.cpu {
                p.cuda = Some("cpu".into());
            }
            ft.smoke_test = a.smoke_test;
            ft.cpu = a.cpu;
            ft.progress = a.progress;
            ft.remote = a.remote.clone();
            ft.remote.budget_usd = aws_remaining;
            ft.resume = out.join("checkpoints/last/trainer_state.pt").exists();
            let max_len = tier2_settings(a, &mut ft.prepare, max_len)?;
            let (outcome, billed_usd) = trainer(&ft, max_len)?;
            let artifacts = match outcome {
                RunOutcome::Trained { artifacts, .. } => artifacts,
                RunOutcome::Interrupted { checkpoints } => {
                    return Ok(ControlFlow::Break(checkpoints));
                }
            };
            let model = format!("{}+{}", ft.prepare.checkpoint, artifacts.display());
            let clf = classifier(&ModelSpec::resolve(&model, None)?, None, None);
            let (candidate, _) = val_metrics(&clf, &self.val, &self.questions)?;
            let (promoted, reason) = val_gate(&r.val, &candidate, drop, rise, "system");
            let _ = crate::ui::term::eprint_status(&format!("Round {k}, tier 2: {reason}"));
            r.training = LedgerRecord::from_finetune("", &model, &artifacts, &self.rates)?.training;
            if let (Some(usd), Some(training)) = (billed_usd, r.training.as_mut()) {
                training.estimated_train_cost_usd = usd;
            }
            r.epochs = a.epochs;
            r.lora_rank = a.lora_rank;
            r.lr = a.lr;
            r.lr_head = a.lr_head;
            r.provider = a.remote.on.provider.map(|p| match p {
                ProviderName::Aws => "aws".to_string(),
            });
            if promoted {
                r.system = System {
                    model,
                    probe: None,
                    policy: None,
                };
                r.val = candidate.clone();
            }
            r.tier2 = Some(Gate {
                promoted,
                reason,
                candidate,
            });
            self.save(&r)?;
        }

        // 6. The champion's val metrics and operating point; 7. the ledger record.
        let latencies = self.score(&mut r)?;
        let training_cost = r
            .training
            .as_ref()
            .map_or(0.0, |t| t.estimated_train_cost_usd);
        let gate = |g: &Option<Gate>| {
            g.as_ref()
                .map(|g| json!({"promoted": g.promoted, "reason": g.reason}))
        };
        let mut config = json!({
            "round": k,
            "tier": a.tier,
            "gold_rows": r.gold_rows,
            "teacher_rows": r.teacher_rows,
            "gold_sha256": r.gold_sha256,
            "teacher_sha256": r.teacher_sha256,
            "teacher_cost_usd": r.teacher_cost_usd,
            "training_cost_usd": training_cost,
            "tier1": gate(&r.tier1),
            "tier2": gate(&r.tier2),
            "probe": r.system.probe,
            "policy": r.system.policy,
            "inputs": r.inputs,
            "rates": self.rates,
        });
        if let Some(obj) = config.as_object_mut() {
            if let Some(v) = r.epochs {
                obj.insert("epochs".into(), json!(v));
            }
            if let Some(v) = r.lora_rank {
                obj.insert("lora_rank".into(), json!(v));
            }
            if let Some(v) = r.lr {
                obj.insert("lr".into(), json!(v));
            }
            if let Some(v) = r.lr_head {
                obj.insert("lr_head".into(), json!(v));
            }
            if let Some(v) = &r.provider {
                obj.insert("provider".into(), json!(v));
            }
        }
        let mut rec = LedgerRecord::new(
            "teacher_round",
            content_id("teacher_round", &(&config, &r.system)),
            r.system.model.clone(),
        );
        rec.parent_run_id = prev.run_id.clone();
        rec.split_sha256 = self.val_sha.clone();
        rec.metrics = LedgerMetrics {
            p50_ms: Some(interpolated_percentile(&latencies, 0.50)),
            p95_ms: Some(interpolated_percentile(&latencies, 0.95)),
            ..LedgerMetrics::from(&r.val)
        };
        rec.cascade = r.cascade.clone();
        rec.training = r.training.clone();
        rec.config = config;
        rec.artifact_dir = Some(dir);
        record_run(&a.ledger, &rec);
        r.run_id = Some(rec.run_id);
        r.complete = true;
        self.save(&r)?;
        Ok(ControlFlow::Continue(Some(r)))
    }

    /// Score `r.system` on val, and with `--target-accuracy` refit its deferral policy on cal
    /// (`round_<k>/defer_policy.json` when one is certified). Returns the val latencies, sorted.
    fn score(&self, r: &mut Round) -> Result<Vec<f64>> {
        let spec = ModelSpec::resolve(&r.system.model, None)?;
        let probe = r
            .system
            .probe
            .as_deref()
            .map(ProbeBundle::load)
            .transpose()?;
        let clf = classifier(&spec, probe.as_ref(), None);
        let (val, mut latencies) = val_metrics(&clf, &self.val, &self.questions)?;
        latencies.sort_by(f64::total_cmp);
        let mean_secs = latencies.iter().sum::<f64>() / latencies.len().max(1) as f64 / 1000.0;
        r.val = val;
        r.system.policy = None;
        // A policy of the champion this round had before does not hold for a new one.
        let path = self.dir(r.round).join(POLICY_FILE);
        if path.exists() {
            std::fs::remove_file(&path)?;
        }
        r.cascade = match self.a.target_accuracy {
            None => LedgerCascade::keep_all(mean_secs, r.val.accuracy, &self.rates),
            Some(target) => {
                let fit = CascadeRouter::fit(
                    &self.cal,
                    &self.questions,
                    &clf,
                    target,
                    DEFER_CONFIDENCE,
                    self.rates.system2_cost_per_call_usd,
                )?;
                if let Some(policy) = &fit.policy {
                    std::fs::create_dir_all(self.dir(r.round))?;
                    write_json(&path, policy)?;
                    r.system.policy = Some(path);
                }
                Some(operating_point(&fit, target, &self.rates))
            }
        };
        Ok(latencies)
    }
}

/// The cascade at `fit`'s policy; without one, System 2 answers every item.
fn operating_point(fit: &DeferFit, target: f64, r: &Rates) -> LedgerCascade {
    if let Some(c) = LedgerRecord::from_defer(fit, "", r).and_then(|rec| rec.cascade) {
        return c;
    }
    let mean_secs =
        fit.latencies_ms.iter().sum::<f64>() / fit.latencies_ms.len().max(1) as f64 / 1000.0;
    let (s1, s2) = (
        system1_cost_per_1k(mean_secs, r),
        system2_cost_per_1k(1.0, r),
    );
    LedgerCascade {
        target_accuracy: target,
        coverage_s1: 0.0,
        abstain_rate: fit.abstain_rate,
        deferral_rate: 1.0 - fit.abstain_rate,
        effective_accuracy: Some(r.system2_accuracy),
        system1_cost_per_1k_usd: s1,
        system2_cost_per_1k_usd: s2,
        total_cost_per_1k_usd: s1 + s2,
        cost_per_1k_correct_usd: cost_per_1k_correct(s1, s2, 0.0, 0.0, r),
    }
}

/// The flywheel table of spec §4, one row per round from R0.
pub fn flywheel_table(rounds: &[Round], target: Option<f64>) -> String {
    use crate::ui::term::{self, ColorMode, Column, Table};

    let coverage = match target {
        Some(t) => format!("S1 cov ({:.0}%)", t * 100.0),
        None => "S1 cov".to_string(),
    };
    let mut table = Table::new([
        Column::left("Round"),
        Column::right("Gold + Teach"),
        Column::right("Val acc"),
        Column::right(coverage),
        Column::right("Defer"),
        Column::right("$/1k ok"),
    ]);
    for r in rounds {
        // Without a target, System 1 keeps every item and nothing is certified.
        let certified = r.cascade.as_ref().filter(|c| c.target_accuracy > 0.0);
        table.row([
            format!("R{} ({})", r.round, r.label()),
            format!("{} + {}", r.gold_rows, r.teacher_rows),
            term::fmt_pct(r.val.accuracy),
            certified.map_or_else(|| term::DASH.into(), |c| term::fmt_pct(c.coverage_s1)),
            certified.map_or_else(|| term::DASH.into(), |c| term::fmt_pct(c.deferral_rate)),
            r.cascade.as_ref().map_or_else(
                || term::DASH.into(),
                |c| term::fmt_cost_per_1k(c.cost_per_1k_correct_usd),
            ),
        ]);
    }
    table.render(ColorMode::for_stdout())
}

/// Tier 2 retrains the way the starting `--adapter` was trained, as its `training_manifest.json`
/// records: its base when `-c` kept the default `english` (as loading the adapter does), its
/// chunking and windows, its head settings, and its max length. `--chunk-strategy`,
/// `--max-windows`, and the global `--max-len` win; without an adapter, fine-tuning's defaults
/// stay. Returns the max length to train at.
fn tier2_settings(
    a: &TeacherRoundArgs,
    p: &mut crate::cli::FinetunePrepareArgs,
    mut max_len: Option<u32>,
) -> Result<Option<u32>> {
    let start = a
        .adapter
        .as_deref()
        .map(|dir| ModelSpec::locate(&a.checkpoint, Some(dir)))
        .transpose()?;
    let manifest = start
        .as_ref()
        .and_then(|spec| crate::model::TrainingManifest::load_opt(&spec.active_config_dir()));
    if let (Some(spec), Some(m)) = (&start, manifest) {
        let base = &m.base_model;
        if a.checkpoint.trim().eq_ignore_ascii_case("english") {
            // The base the adapter loads on: a name `-c` takes, unlike the manifest's short one.
            p.checkpoint = match crate::model::HfRepo::parse(&base.checkpoint_slug) {
                Ok(Some(hf)) => hf.to_string(),
                _ => spec.family.repo_id().to_string(),
            };
        }
        if let Some(c) = &m.chunking {
            p.chunk_strategy = c.strategy;
            if c.max_windows > 0 {
                p.max_windows = c.max_windows as u32;
            }
        }
        max_len = max_len.or(base.max_len.map(|n| n as u32));
        p.direct_head |= base.paradigm == "direct_classifier";
        if base.paradigm == "laya_joint_decision" {
            // A head budget at or above a shorter --max-len falls back to the checkpoint's own.
            p.head_max_len = base
                .head_max_len
                .map(|n| n as u32)
                .filter(|&n| max_len.is_none_or(|len| n < len));
        }
    }
    if let Some(strategy) = a.chunk_strategy {
        p.chunk_strategy = strategy;
    }
    if let Some(n) = a.max_windows {
        p.max_windows = n;
    }
    if let Some(epochs) = a.epochs {
        p.epochs = Some(epochs);
    }
    if let Some(rank) = a.lora_rank {
        p.rank = rank;
    }
    if let Some(lr) = a.lr {
        p.lr = Some(lr);
    }
    if let Some(lr_head) = a.lr_head {
        p.lr_head = Some(lr_head);
    }
    Ok(max_len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ChunkStrategy;
    use std::path::Path;

    /// A LoRA adapter whose manifest records training on `multilingual` with head-tail chunking
    /// at 1024 tokens, 6 windows, and a 200-token head.
    fn head_tail_adapter() -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "lemmata_tier2_settings_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = json!({"peft_type": "LORA", "r": 4, "lora_alpha": 8.0});
        std::fs::write(dir.join("adapter_config.json"), cfg.to_string()).unwrap();
        // A header-only safetensors file: two empty LoRA tensors.
        let entry = json!({"dtype": "F32", "shape": [0], "data_offsets": [0, 0]});
        let header = json!({"layers.0.attn.Wqkv.lora_A.weight": entry,
            "layers.0.attn.Wqkv.lora_B.weight": entry})
        .to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        std::fs::write(dir.join("adapter_model.safetensors"), bytes).unwrap();
        let manifest = json!({"manifest_version": "1", "run_id": "ft_x", "status": "completed",
            "base_model": {"checkpoint_slug": "laya-multi", "paradigm": "laya_joint_decision",
                           "max_len": 1024, "head_max_len": 200},
            "chunking": {"strategy": "head-tail", "max_windows": 6}});
        std::fs::write(dir.join("training_manifest.json"), manifest.to_string()).unwrap();
        dir
    }

    /// `teacher round` flags, and the `finetune run` arguments Tier 2 starts from.
    fn tier2(
        flags: &[&str],
        max_len: Option<u32>,
    ) -> (crate::cli::FinetunePrepareArgs, Option<u32>) {
        #[derive(Parser)]
        #[command(no_binary_name = true)]
        struct Round {
            #[command(flatten)]
            a: TeacherRoundArgs,
        }
        let required = ["--unlabeled", "u", "--split-dir", "s", "--schema", "q.json"];
        let a = Round::try_parse_from(required.iter().chain(flags).chain(&[
            "--teacher-cmd",
            "t",
            "--out",
            "o",
        ]))
        .unwrap()
        .a;
        let mut p = FinetuneArgv::try_parse_from(["--schema", "q.json"])
            .unwrap()
            .run
            .prepare;
        let max_len = tier2_settings(&a, &mut p, max_len).unwrap();
        (p, max_len)
    }

    #[test]
    fn tier_2_trains_with_the_starting_adapters_settings() {
        let adapter = head_tail_adapter();
        let adapter = adapter.to_str().unwrap();
        // The adapter's recorded base (-c kept its default), chunking, windows, head, and max
        // length.
        let (p, max_len) = tier2(&["--adapter", adapter], None);
        assert_eq!(
            (p.checkpoint.as_str(), p.chunk_strategy, p.max_windows),
            (
                "convaiinnovations/laya-multilingual",
                ChunkStrategy::HeadTail,
                6
            )
        );
        assert_eq!((p.head_max_len, max_len), (Some(200), Some(1024)));
        // The round's flags and the global --max-len win.
        let (p, max_len) = tier2(
            &[
                "--adapter",
                adapter,
                "--chunk-strategy",
                "sliding-window",
                "--max-windows",
                "3",
            ],
            Some(512),
        );
        assert_eq!(
            (p.chunk_strategy, p.max_windows, max_len),
            (ChunkStrategy::SlidingWindow, 3, Some(512))
        );
        // Without an adapter, fine-tuning's defaults.
        let (p, max_len) = tier2(&[], None);
        assert_eq!(
            (p.chunk_strategy, p.max_windows, p.head_max_len, max_len),
            (ChunkStrategy::TruncatePrefix, 4, None, None)
        );
        // Direct heads on EuroBERT: direct heads again, and no Laya head budget.
        let manifest = json!({"manifest_version": "1", "run_id": "ft_x", "status": "completed",
            "base_model": {"checkpoint_slug": "eurobert-210m", "paradigm": "direct_classifier",
                           "max_len": 2048, "head_max_len": 256}});
        std::fs::write(
            Path::new(adapter).join("training_manifest.json"),
            manifest.to_string(),
        )
        .unwrap();
        let (p, max_len) = tier2(&["--adapter", adapter], None);
        assert_eq!(
            (
                p.checkpoint.as_str(),
                p.direct_head,
                p.head_max_len,
                max_len
            ),
            ("EuroBERT/EuroBERT-210m", true, None, Some(2048))
        );
        let _ = std::fs::remove_dir_all(adapter);
    }

    /// A complete round: its model, its val accuracy, and whether each tier that ran promoted.
    fn record(model: &str, accuracy: f64, tier1: Option<bool>, tier2: Option<bool>) -> Round {
        let val =
            json!({"accuracy": accuracy, "macro_f1": accuracy, "nll": 1.0 - accuracy, "ece": 0.0});
        let gate = |promoted: Option<bool>| {
            promoted.map(|p| json!({"promoted": p, "reason": "", "candidate": val}))
        };
        serde_json::from_value(json!({
            "round": 1, "complete": true, "inputs": "", "gold_rows": 2, "teacher_rows": 10,
            "gold_sha256": "", "teacher_sha256": "", "teacher_cost_usd": 0.1,
            "tier1": gate(tier1), "tier2": gate(tier2), "system": {"model": model}, "val": val,
        }))
        .unwrap()
    }

    #[test]
    fn a_complete_round_is_done_only_with_the_tiers_it_ran() {
        let done = |r: &Round| [Tier::One, Tier::Two, Tier::Both].map(|tier| r.done(tier));
        let mut both = record("m", 0.8, Some(true), Some(false));
        assert_eq!(done(&both), [true, true, true]);
        both.complete = false;
        assert_eq!(done(&both), [false, false, false]);
        assert_eq!(
            done(&record("m", 0.8, Some(false), None)),
            [true, false, false]
        );
        assert_eq!(
            done(&record("m", 0.8, None, Some(true))),
            [false, true, false]
        );
    }

    #[test]
    fn a_round_goes_on_from_a_better_champion_of_the_round_before() {
        // A rerun with --tier 2 promoted a fine-tune in the round before.
        let prev = record("m+tier2", 0.9, Some(true), Some(true));
        let mut worse = record("m", 0.8, Some(true), None);
        // It is within these limits of the champion before, as --max-val-acc-drop can allow.
        worse.rebase(&prev, 0.11, 0.11);
        assert_eq!(worse.system.model, "m");
        worse.rebase(&prev, 0.0, 0.0);
        assert_eq!(
            (worse.system.model.as_str(), worse.val.accuracy),
            ("m+tier2", 0.9)
        );
        let gate = worse.tier1.unwrap();
        assert!(
            !gate.promoted && gate.reason.contains("0.9000 -> 0.8000"),
            "{}",
            gate.reason
        );
        for accuracy in [0.9, 0.95] {
            let mut holds = record("m", accuracy, Some(true), None);
            holds.rebase(&prev, 0.0, 0.0);
            assert_eq!(holds.system.model, "m");
            assert!(holds.tier1.unwrap().promoted);
        }
    }

    #[test]
    fn an_uncertified_round_defers_everything() {
        let r = Rates::default();
        let fit = DeferFit {
            labelled_items: 8,
            labelled_groups: None,
            abstain_rate: 0.0,
            alpha: 0.0025,
            points: Vec::new(),
            policy: None,
            min_items_needed: 16,
            accuracy: None,
            latencies_ms: vec![10.0, 30.0],
        };
        let c = operating_point(&fit, 0.9, &r);
        assert_eq!((c.coverage_s1, c.deferral_rate), (0.0, 1.0));
        assert!((c.system2_cost_per_1k_usd - 5.0).abs() < 1e-12);
        assert!((c.cost_per_1k_correct_usd - c.total_cost_per_1k_usd / 0.98).abs() < 1e-12);
    }

    #[cfg(unix)]
    #[test]
    fn answered_before_writes_atomically_without_tmp_files() {
        let dir = std::env::temp_dir().join(format!(
            "lemmata_round_atom_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let r1 = dir.join("round_1");
        let r2 = dir.join("round_2");
        std::fs::create_dir_all(&r1).unwrap();
        std::fs::create_dir_all(&r2).unwrap();
        std::fs::write(
            r1.join("queue.jsonl"),
            "{\"id\":\"q1\",\"state\":{\"text\":\"hello\"}}\n",
        )
        .unwrap();
        std::fs::write(r1.join("labeled.rejected.jsonl"), "").unwrap();

        let target = r2.join("answered_before.jsonl");
        let sentinel = "OLD_SENTINEL\n";
        std::fs::write(&target, sentinel).unwrap();
        let link = r2.join("answered_before.hardlink");
        std::fs::hard_link(&target, &link).unwrap();

        #[derive(Parser)]
        #[command(no_binary_name = true)]
        struct Wrap {
            #[command(flatten)]
            a: TeacherRoundArgs,
        }
        let args = Wrap::try_parse_from([
            "--unlabeled",
            "pool.jsonl",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "--teacher-cmd",
            "true",
            "--out",
            dir.to_str().unwrap(),
        ])
        .unwrap()
        .a;
        let fw = Flywheel {
            a: &args,
            questions: std::collections::BTreeMap::new(),
            val: Vec::new(),
            cal: Vec::new(),
            val_sha: String::new(),
            inputs: String::new(),
            rates: Rates::default(),
            aws_min_launch_usd: None,
        };
        let written = fw.answered_before(2).unwrap();
        assert_eq!(written, vec![target.clone()]);
        assert_eq!(std::fs::read_to_string(&link).unwrap(), sentinel);
        assert!(std::fs::read_to_string(&target).unwrap().contains("\"q1\""));
        let stray_tmp: Vec<_> = std::fs::read_dir(&r2)
            .unwrap()
            .flatten()
            .filter(|e| e.path().extension().is_some_and(|ext| ext == "tmp"))
            .collect();
        assert!(stray_tmp.is_empty(), "stray tmp files: {stray_tmp:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tier_2_forwards_epochs_lora_rank_and_learning_rates() {
        let (p, _) = tier2(
            &[
                "--epochs",
                "3",
                "--lora-rank",
                "8",
                "--lr",
                "0.00005",
                "--lr-head",
                "0.0002",
            ],
            None,
        );
        assert_eq!(p.epochs, Some(3));
        assert_eq!(p.rank, 8);
        assert_eq!(p.lr, Some(5e-5));
        assert_eq!(p.lr_head, Some(2e-4));

        // `--rank` visible alias works identically.
        let (p2, _) = tier2(&["--rank", "32"], None);
        assert_eq!(p2.rank, 32);
    }

    #[test]
    fn validate_args_rejects_bad_bounds_and_aws_detach() {
        #[derive(Parser)]
        #[command(no_binary_name = true)]
        struct Wrap {
            #[command(flatten)]
            a: TeacherRoundArgs,
        }
        let parse = |extra: &[&str]| {
            let base = [
                "--unlabeled",
                "u",
                "--split-dir",
                "s",
                "--schema",
                "q.json",
                "--teacher-cmd",
                "t",
                "--out",
                "o",
            ];
            Wrap::try_parse_from(base.iter().chain(extra)).unwrap().a
        };
        assert!(validate_args(&parse(&[])).is_ok());
        assert!(validate_args(&parse(&["--epochs", "0"])).is_err());
        assert!(validate_args(&parse(&["--lora-rank", "0"])).is_err());
        assert!(validate_args(&parse(&["--lr", "0"])).is_err());
        assert!(validate_args(&parse(&["--lr=-1e-4"])).is_err());
        assert!(validate_args(&parse(&["--lr-head", "0"])).is_err());
        assert!(validate_args(&parse(&["--max-similarity", "1.1"])).is_err());
        let mut nan_lr = parse(&[]);
        nan_lr.lr = Some(f64::NAN);
        assert!(validate_args(&nan_lr).is_err());
        let mut inf_lr = parse(&[]);
        inf_lr.lr = Some(f64::INFINITY);
        assert!(validate_args(&inf_lr).is_err());
        let err = validate_args(&parse(&["--provider", "aws", "--detach"])).unwrap_err();
        assert!(err.to_string().contains("--detach"), "{err}");
        let err = validate_args(&parse(&["--provider", "aws", "--cpu"])).unwrap_err();
        assert!(err.to_string().contains("--cpu"), "{err}");
        if std::env::var_os("HF_TOKEN").is_none() {
            let err = validate_args(&parse(&["--provider", "aws", "--send-hf-token"])).unwrap_err();
            assert!(err.to_string().contains("HF_TOKEN"), "{err}");
        }
        assert!(validate_args(&parse(&["--provider", "aws", "--budget-usd", "0"])).is_err());
        assert!(validate_args(&parse(&["--provider", "aws", "--max-hours", "0"])).is_err());
    }
}
