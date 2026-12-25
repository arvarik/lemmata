//! The fine-tunes of a climb on a provider's machines: those of one stage train at the same time,
//! within one budget, and one that falls behind the others can be given up.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::ControlFlow;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

use super::{
    Bench, ClimbOutcome, ClimbPlan, Due, RunCtx, Stage, budget_scope, earlier_attempts,
    estimate_secs, failed_step, finished, record_spend, run_dir, training_args,
};
use crate::cli::RemoteArgs;
use crate::engine::ledger::{self, LedgerRecord, LedgerTraining, Metric};
use crate::finetune::{self, CudaBackend, RunOutcome};
use crate::provider::spec::{RemoteRun, remote_run};
use crate::provider::watch::{Watch, explain};
use crate::provider::{
    BUDGET_LEDGER_FILE, BudgetLedger, ComputeProvider, DispatchOpts, JobOutcome, JobState,
    LAUNCHED_FILE, RunRequest, Stop, run_jobs,
};
use crate::ui::progress::{Dashboard, Event, EventKind, EventTail};
use crate::ui::term::{self, ColorMode};

/// Where the fine-tunes of a climb train, in place of this host.
pub struct Remote {
    pub provider: Box<dyn ComputeProvider>,
    /// What the provider's machines cost. It keeps `--budget-usd`.
    pub budget: BudgetLedger,
    /// The flags that each fine-tune passes on.
    pub on: RemoteArgs,
    /// How to launch. The climb sets the time limit and the budget.
    pub dispatch: DispatchOpts,
    pub prune: Option<Prune>,
}

/// Give up a fine-tune when its objective on val, once it trained `after_epoch` epochs, is more
/// than `margin` worse than the best of its stage was at that point.
#[derive(Debug, Clone, Copy)]
pub struct Prune {
    pub after_epoch: f64,
    pub margin: f64,
}

/// What the machines made of the fine-tunes of a stage.
#[derive(Default)]
pub(super) struct Rented {
    /// Those that are trained, by run id. The others have a record in the ledger, or failed.
    pub models: BTreeMap<String, Model>,
    /// Why the climb ends after this stage.
    pub stop: Option<ClimbOutcome>,
}

pub(super) struct Model {
    /// The verified artifacts, or what is wrong with them.
    pub outcome: Result<RunOutcome>,
    /// `None` when this host trained it.
    pub paid: Option<Paid>,
}

/// All launches of a fine-tune, and what they cost.
pub(super) struct Paid {
    provider: &'static str,
    jobs: Vec<String>,
    pub usd: f64,
    secs: f64,
}

impl Paid {
    /// Names the launches in a record's `config`, so that the record replaces those with fewer.
    pub fn note(&self, config: &mut Value) {
        config["provider"] = json!(self.provider);
        config["jobs"] = json!(self.jobs);
    }

    pub fn training(&self, config: &mut Value) -> LedgerTraining {
        self.note(config);
        LedgerTraining {
            gpu_name: String::new(),
            wall_secs: self.secs,
            estimated_train_cost_usd: self.usd,
        }
    }
}

/// What all launches of a run cost, by the budget ledger. It also has those of a climb that was
/// killed before it could write a record. One whose machine still runs counts with the most that it
/// can cost, unless its job reported its end in `now`: then --keep-warm leaves the machine on for
/// some minutes, and the job's cost is known.
fn paid(
    plan: &ClimbPlan,
    budget: &BudgetLedger,
    provider: &'static str,
    run_id: &str,
    secs: f64,
    now: Option<&JobOutcome>,
) -> Result<Paid> {
    let (name, scope) = (job_name(run_id), budget_scope(plan));
    let now = now.filter(|end| end.state != JobState::Lost);
    // The part of the jobs in `now` that no settled launch has.
    let mut on = now.map_or(0.0, |end| end.cost_usd);
    let (mut jobs, mut usd, mut is_on) = (Vec::new(), 0.0, false);
    for l in budget.reservations()?.iter().filter(|l| l.scope == scope) {
        let share = l.spent_usd.unwrap_or(l.reserved_usd) / l.job_ids.len() as f64;
        for (_, id) in l.names.iter().zip(&l.job_ids).filter(|(n, _)| *n == name) {
            match now.is_some_and(|end| end.job_ids.contains(id)) {
                true if l.is_open() => is_on = true,
                ended_now => {
                    usd += share;
                    on -= if ended_now { share } else { 0.0 };
                }
            }
            jobs.push(id.clone());
        }
    }
    if is_on {
        usd += on.max(0.0);
    }
    Ok(Paid {
        provider,
        jobs,
        usd,
        secs,
    })
}

/// The job of a launch of `run_id` that may still run, by the budget ledger. A climb that was killed
/// during the launch left nothing else.
pub(super) fn open_launch(plan: &ClimbPlan, run_id: &str) -> Result<Option<String>> {
    // A read makes the lock file, so a climb that never rented a machine does not look.
    if !Path::new(BUDGET_LEDGER_FILE).exists() {
        return Ok(None);
    }
    let (name, scope) = (job_name(run_id), budget_scope(plan));
    let all = BudgetLedger::new(BUDGET_LEDGER_FILE).reservations()?;
    let open = all.iter().filter(|l| l.scope == scope && l.may_run());
    let mut jobs = open.flat_map(|l| l.names.iter().zip(&l.job_ids));
    Ok(jobs.find(|(n, _)| **n == name).map(|(_, id)| id.clone()))
}

/// What was paid for a model that is there. `None` when this host trained it: `run_jobs` keeps the
/// last launch beside the artifacts, and a climb deletes that file when this host trains the run.
pub(super) fn paid_for_model(
    plan: &ClimbPlan,
    budget: &BudgetLedger,
    provider: &'static str,
    run_id: &str,
) -> Result<Option<Paid>> {
    let last = run_dir(plan, run_id).join(LAUNCHED_FILE);
    let Some(manifest) = finished(plan, run_id).filter(|_| last.exists()) else {
        return Ok(None);
    };
    let secs = manifest["environment"]["wall_time_secs"].as_f64();
    let paid = paid(
        plan,
        budget,
        provider,
        run_id,
        secs.unwrap_or_default(),
        None,
    )?;
    // A budget ledger that does not know the launch says nothing about its cost.
    Ok(Some(paid).filter(|p| !p.jobs.is_empty()))
}

impl Remote {
    /// Refuse what would show only once a machine is paid.
    pub(super) fn check(&self, objective: Metric) -> Result<()> {
        let Some(rule) = self.prune else {
            return Ok(());
        };
        ensure!(
            rule.after_epoch > 0.0 && rule.margin >= 0.0,
            "--prune-after-epoch must be more than 0, and --prune-margin 0 or more"
        );
        ensure!(
            MEASURED.contains(&objective),
            "--prune-after-epoch compares what the training measures on val: accuracy, macro_f1, nll, and ece. This plan's objective is {objective}"
        );
        Ok(())
    }

    /// Trains the fine-tunes among `runs` that have no model yet, as many at a time as `limits`
    /// allows. A machine that a killed climb started is taken over, so nothing trains twice.
    pub(super) fn train(
        &self,
        b: &Bench,
        ctx: &RunCtx<'_>,
        stage: &Stage,
        runs: &[Due],
        limits: &DispatchOpts,
        failed: &mut Vec<String>,
    ) -> Result<Rented> {
        let opts = ctx.opts;
        let records = ledger::read(&b.plan.ledger)?;
        let mut trials = Trials::new(b.plan.objective);
        // Without the seeds that fall behind, a recipe would rank by the mean of its lucky ones.
        // Learning-curve runs at 10%/30% are expected to trail 100%, so never prune them either.
        let prune = self
            .prune
            .filter(|_| stage.seeds.is_empty() && stage.learning_curve.is_empty());
        if self.prune.is_some() && prune.is_none() {
            let reason = if !stage.seeds.is_empty() {
                "`seeds`"
            } else {
                "`learning_curve`"
            };
            println!(
                "  {} has {reason}, so --prune-after-epoch gives up none of its fine-tunes",
                stage.name
            );
        }
        let mut fetched: Vec<(&Due, Result<RunOutcome>)> = Vec::new();
        let mut jobs: Vec<(&Due, RemoteRun)> = Vec::new();
        let mut warnings = BTreeSet::new();
        for run in runs.iter().filter(|r| r.cand.finetune.is_some()) {
            let dir = run_dir(&b.plan, &run.run_id);
            let known = records.iter().any(|r| r.run_id == run.run_id);
            if known || finished(&b.plan, &run.run_id).is_some() {
                let events = EventTail::new(dir.join("artifacts/events.jsonl")).read();
                trials.read(&run.run_id, events.unwrap_or_default());
                if !known {
                    // An earlier climb ended between its training and its score.
                    let artifacts = training_args(b, ctx, run).and_then(|(args, max_len)| {
                        // The wheels change nothing that is checked.
                        let wheels = CudaBackend::Cu126;
                        let o = finetune::prepare_options(&args.prepare, wheels, max_len)?;
                        finetune::verify_run(&o)
                    });
                    fetched.push((run, artifacts));
                }
                continue;
            }
            let pruned =
                |r: &LedgerRecord| r.kind == "climb_pruned" && r.trained_run() == run.run_id;
            if prune.is_some() && records.iter().any(pruned) {
                println!(
                    "  - {}: given up before. Without --prune-after-epoch it trains to the end",
                    run.cand.id
                );
                continue;
            }
            match self.job(b, ctx, run, &records) {
                Ok(job) => {
                    warnings.extend(job.bundle.warnings.iter().cloned());
                    jobs.push((run, job));
                }
                Err(e) => failed_step(failed, &run.cand.id, &e),
            }
        }
        for w in warnings {
            eprintln!("{}", term::warn(&w, ColorMode::for_stderr()));
        }

        let mut given_up: BTreeMap<String, String> = BTreeMap::new();
        let mut over = false;
        let mut ends = Vec::new();
        if !jobs.is_empty() {
            let budget = limits.budget_usd.map(|usd| format!(", within ${usd:.2}"));
            println!(
                "\n==> {}: {} fine-tune{} on {}, at most {} at a time{}",
                stage.name,
                jobs.len(),
                if jobs.len() == 1 { "" } else { "s" },
                self.provider.name(),
                limits.max_parallel,
                budget.unwrap_or_default()
            );
            let started = Instant::now();
            let requests: Vec<RunRequest> = jobs.iter().map(|(_, j)| j.request.clone()).collect();
            let before = self.budget.committed_usd(&limits.budget_scope)?;
            let dash = Dashboard::new(ctx.progress, &format!("climb {}", stage.name));
            let mut watch = Watch::new(dash, &requests, limits.budget_usd, before);
            ends = run_jobs(&*self.provider, &requests, limits, &mut |update| {
                let next = watch.update(update);
                let hours = started.elapsed().as_secs_f64() / 3600.0;
                over |= limits.max_hours.is_some_and(|limit| hours > limit);
                if over {
                    return ControlFlow::Break(Stop::All);
                }
                let Some(u) = update else { return next };
                trials.read(
                    &u.name,
                    u.events.iter().filter_map(|line| Event::parse(line)),
                );
                let rule = prune.filter(|_| next.is_continue() && !u.state.is_final());
                let Some(why) = rule.and_then(|rule| trials.behind(&u.name, rule)) else {
                    return next;
                };
                watch.pruned(&u.name, &why);
                given_up.insert(u.name.clone(), why);
                ControlFlow::Break(Stop::Job)
            })?;
            watch.finish(&ends);
        }

        let mut rented = Rented::default();
        let (budget, provider) = (&self.budget, self.provider.name());
        for (run, outcome) in fetched {
            let paid = paid_for_model(&b.plan, budget, provider, &run.run_id)?;
            let model = Model { outcome, paid };
            rented.models.insert(run.run_id.clone(), model);
        }
        for ((run, job), end) in jobs.iter().zip(&ends) {
            let secs = end.uptime_secs as f64;
            let paid = paid(&b.plan, budget, provider, &run.run_id, secs, Some(end))?;
            if end.state == JobState::Completed {
                // The model is there, but its machine could not be stopped.
                if let Some(why) = &end.error {
                    eprintln!(
                        "{}",
                        term::warn(
                            &format!("{}: {}", run.cand.id, why.trim()),
                            ColorMode::for_stderr()
                        )
                    );
                }
                let (outcome, paid) = (job.outcome(end), Some(paid));
                let model = Model { outcome, paid };
                rented.models.insert(run.run_id.clone(), model);
                continue;
            }
            let id = &run.cand.id;
            let ended = end.error.as_deref().map_or("no reason is known", explain);
            let mut config = json!({"stage": stage.name, "candidate": run.cand});
            let out_color = ColorMode::for_stdout();
            let kind = match (given_up.get(&end.name), end.state) {
                (Some(why), _) => {
                    println!(
                        "{}",
                        term::warn(&format!("{id}: pruned. {why}. {ended}"), out_color)
                    );
                    config["pruned"] = json!(why);
                    "climb_pruned"
                }
                (None, JobState::Interrupted | JobState::Refused) => {
                    println!(
                        "{}",
                        term::warn(&format!("{id}: interrupted. {ended}"), out_color)
                    );
                    rented.stop.get_or_insert_with(|| match (over, end.state) {
                        (true, _) => ClimbOutcome::Stopped(format!(
                            "Stopped the machines of {}: --max-hours {} are over.",
                            stage.name,
                            opts.max_hours.unwrap_or_default()
                        )),
                        (_, JobState::Refused) => {
                            ClimbOutcome::Stopped(format!("Stopped before {id}. {ended}"))
                        }
                        _ => ClimbOutcome::Interrupted {
                            checkpoints: "the provider's bucket".into(),
                        },
                    });
                    "climb_interrupted"
                }
                _ => {
                    if let Err(e) = job.outcome(end) {
                        failed_step(failed, id, &e);
                        config["error"] = json!(format!("{e:#}"));
                    }
                    "climb_failed"
                }
            };
            let noted: BTreeSet<&str> = earlier_attempts(&records, &run.run_id)
                .filter_map(|r| r.config["jobs"].as_array())
                .flatten()
                .filter_map(Value::as_str)
                .collect();
            // A job that was not launched now adds nothing to the record before.
            if paid.jobs.iter().any(|id| !noted.contains(id.as_str())) {
                let training = paid.training(&mut config);
                record_spend(b, kind, run, training, config)?;
            }
        }
        Ok(rented)
    }

    /// The job that trains `run`, with its bundle written.
    fn job(
        &self,
        b: &Bench,
        ctx: &RunCtx<'_>,
        run: &Due,
        records: &[LedgerRecord],
    ) -> Result<RemoteRun> {
        let (mut args, max_len) = training_args(b, ctx, run)?;
        args.remote.on = self.on.clone();
        let mut job = remote_run(&args, max_len)?;
        let spec = &mut job.request.spec;
        spec.name = job_name(&run.run_id).into();
        let map = run.cand.finetune.as_ref().context("not a fine-tune")?;
        let secs = estimate_secs(map, records, ctx.opts.smoke_test);
        spec.hardware.expected_minutes = Some(secs / 60.0);
        // Refuses a base whose machine is not known, before the others are launched.
        self.provider.estimate_hourly_usd(&spec.hardware)?;
        Ok(job)
    }
}

/// The name of the job that trains a run. It has a limit, and a run id ends in its hash.
fn job_name(run_id: &str) -> &str {
    let from = run_id.len().saturating_sub(128);
    run_id[from..].trim_start_matches(|c: char| !c.is_ascii_alphanumeric())
}

/// The metrics of [`measured`].
const MEASURED: [Metric; 4] = [Metric::Accuracy, Metric::MacroF1, Metric::Nll, Metric::Ece];

/// `by` in an `eval` event of train.py, on val.
fn measured(by: Metric, e: &Event) -> Option<f64> {
    match by {
        Metric::Accuracy => e.val_acc,
        Metric::MacroF1 => e.val_macro_f1,
        Metric::Nll => e.val_true_nll,
        Metric::Ece => e.val_ece,
        _ => None,
    }
}

/// What the fine-tunes of a stage measured on val while they trained.
struct Trials {
    by: Metric,
    trials: BTreeMap<String, Trial>,
}

#[derive(Default)]
struct Trial {
    epoch: f64,
    /// The objective of the checkpoint that it would keep now.
    kept: Option<f64>,
    /// Both, after each eval.
    evals: Vec<(f64, f64)>,
}

impl Trials {
    fn new(by: Metric) -> Self {
        let trials = BTreeMap::new();
        Self { by, trials }
    }

    fn read(&mut self, name: &str, events: impl IntoIterator<Item = Event>) {
        let t = self.trials.entry(name.to_string()).or_default();
        for e in events {
            // Only a `step` event has the epoch, and one comes before each eval.
            t.epoch = e.epoch.unwrap_or(t.epoch);
            if e.kind == EventKind::Eval {
                if e.is_best == Some(true) {
                    t.kept = measured(self.by, &e);
                }
                t.evals.extend(t.kept.map(|v| (t.epoch, v)));
            }
        }
    }

    /// How far `name` is behind the best that another trial had at the same point of its training,
    /// if `rule` gives it up for that.
    fn behind(&self, name: &str, rule: Prune) -> Option<String> {
        let (at, own) = *self.trials.get(name)?.evals.last()?;
        if at < rule.after_epoch {
            return None;
        }
        let others = self.trials.iter().filter(|(other, _)| *other != name);
        let then = others.filter_map(|(other, t)| {
            let (_, v) = t.evals.iter().rfind(|(epoch, _)| *epoch <= at)?;
            Some((other, *v))
        });
        let gain = |v: f64| self.by.gain(v);
        let (other, best) = then.max_by(|a, b| gain(a.1).total_cmp(&gain(b.1)))?;
        (gain(best) - gain(own) > rule.margin).then(|| {
            let (by, show) = (self.by, |v| self.by.show(v));
            format!(
                "After epoch {at:.1} its {by} is {}, and {other} had {} there",
                show(own),
                show(best)
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Events of train.py: an eval of the base model, then one each half epoch.
    fn evals(nll: &[f64], kept: &[bool]) -> Vec<Event> {
        let lines = nll.iter().zip(kept).enumerate().flat_map(|(i, (v, kept))| {
            let epoch = i as f64 / 2.0;
            let step = json!({"event": "step", "step": i, "epoch": epoch});
            let eval = json!({"event": "eval", "step": i, "val_true_nll": v, "is_best": kept});
            [step, eval].into_iter().skip(usize::from(i == 0))
        });
        lines
            .map(|e| Event::parse(&e.to_string()).unwrap())
            .collect()
    }

    /// A trial is judged by the checkpoint that it would keep, against what the others had at the
    /// same point, so that one which started later is not behind for that.
    #[test]
    fn a_trial_is_given_up_for_what_others_had_at_the_same_point() {
        let rule = Prune {
            after_epoch: 1.0,
            margin: 0.1,
        };
        let mut t = Trials::new(Metric::Nll);
        t.read("done", evals(&[0.9, 0.7, 0.5, 0.3, 0.2], &[true; 5]));
        assert_eq!(t.behind("done", rule), None, "nobody to be behind");

        t.read("late", evals(&[0.9, 0.65], &[true; 2]));
        assert_eq!(t.behind("late", rule), None, "before the first epoch");
        t.read("late", evals(&[0.9, 0.65, 0.55], &[true; 3]).split_off(3));
        assert_eq!(t.behind("late", rule), None, "0.05 behind, not 0.35");

        // Its last eval is worse, but it would keep the one before.
        t.read("noisy", evals(&[0.9, 0.58, 2.0], &[true, true, false]));
        assert_eq!(t.behind("noisy", rule), None);
        t.read("slow", evals(&[0.9, 0.8, 0.75], &[true; 3]));
        let why = t.behind("slow", rule).unwrap();
        assert!(
            why.contains("0.7500") && why.contains("done had 0.5000"),
            "{why}"
        );
        assert_eq!(t.behind("done", rule), None);
        assert_eq!(t.behind("unknown", rule), None);
    }
}
