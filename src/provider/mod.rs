//! Rented GPUs for fine-tuning: the [`ComputeProvider`] trait and its types.
//!
//! [`aws::AwsProvider`] is the first provider. A provider only launches, watches, and stops
//! machines, and it returns data: the caller prints it. Nothing here needs `clap`.
//!
//! [`run_jobs`] is the whole life of some jobs in one call: it launches them inside the budget,
//! passes their events on, resumes after a Spot interruption, downloads the artifacts, and stops
//! the instances.

pub mod aws;
mod budget;
mod presign;
mod sizing;
pub mod spec;
pub mod watch;
mod worker;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub use budget::{
    BUDGET_LEDGER_FILE, BudgetLedger, INFRA_OVERHEAD_HOURLY_USD, OverBudget, Reservation,
    ReservationState, worst_case_usd,
};
pub use sizing::{GPUS_PER_BOX, Sizing, advise, explain_choice, pack_jobs};

/// Where fine-tuning jobs run. Every method blocks.
pub trait ComputeProvider {
    fn name(&self) -> &'static str;

    /// The most an instance for `spec` can cost per hour. An unknown price is an error.
    fn estimate_hourly_usd(&self, spec: &JobHardwareSpec) -> Result<f64>;

    /// Launches every job, or none: when one launch fails, the instances that this call started are
    /// terminated, and the error names them. Returns one handle per job, in the same order. Refuses
    /// a job while an earlier launch of the same [`RemoteJobSpec::name`] may still run.
    fn submit(&self, jobs: &[RemoteJobSpec], opts: &DispatchOpts) -> Result<Vec<JobHandle>>;

    /// One update per handle, in the same order.
    fn poll_events(&self, handles: &[JobHandle]) -> Result<Vec<JobTelemetryUpdate>>;

    /// Downloads a completed job's artifacts to `<local_out>/artifacts`.
    fn fetch_artifacts(&self, handle: &JobHandle, local_out: &Path) -> Result<()>;

    /// Stops the job's instance if it still runs, and records what it cost. This also stops every
    /// other job on the instance ([`JobHandle::jobs_on_instance`]).
    fn cancel(&self, handle: &JobHandle) -> Result<()>;

    /// Every instance that lemmata started and that still exists, from any process or machine.
    fn list_active(&self) -> Result<Vec<ActiveInstance>>;

    /// Terminates instances past their time limit, and those older than `older_than` whose worker
    /// went silent.
    fn gc(&self, older_than: Duration) -> Result<GcReport>;

    /// Groups jobs (by index) that share one instance. The default is one instance per job.
    fn pack(&self, jobs: &[&JobHardwareSpec], _mode: PackMode) -> Result<Vec<Vec<usize>>> {
        Ok((0..jobs.len()).map(|i| vec![i]).collect())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    /// Laya, ModernBERT, DeBERTa, EuroBERT, NeoBERT, BERT, and other encoders.
    Encoder,
    /// A causal decision model. Another trainer than `train.py` trains it, and does not go on from a
    /// checkpoint, so Spot is only for a caller that asks for it.
    Decision,
    /// A head over cached embeddings of a frozen reader.
    FrozenHead,
}

/// What a job trains. It decides the GPU, the packing, and the price.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobHardwareSpec {
    pub kind: ModelKind,
    /// Billions of parameters in the base model. `None` uses the provider's default instance type.
    pub params_billion: Option<f64>,
    /// 4-bit base weights.
    #[serde(default)]
    pub qlora: bool,
    /// Expected minutes of training, when known: `auto` packs jobs of similar length.
    #[serde(default)]
    pub expected_minutes: Option<f64>,
    /// Replaces the sizing advice.
    #[serde(default)]
    pub instance_type: Option<String>,
    /// Size of the training split in bytes, when known.
    #[serde(default)]
    pub dataset_bytes: Option<u64>,
    /// Number of training rows, when known.
    #[serde(default)]
    pub dataset_rows: Option<usize>,
    /// Estimated tokens in the training split, when known.
    #[serde(default)]
    pub estimated_tokens: Option<u64>,
}

/// One fine-tuning job for a remote machine.
#[derive(Debug, Clone)]
pub struct RemoteJobSpec {
    /// Readable name, such as the run id: letters, digits, `_`, `.`, and `-`.
    pub name: String,
    /// `bundle.tar.gz` from `finetune::prepare_bundle` with `create_tar`.
    pub bundle_tar: PathBuf,
    /// Arguments for `train.py`. The worker adds `--resume` and `--on-checkpoint-cmd` itself.
    pub train_args: Vec<String>,
    pub hardware: JobHardwareSpec,
    /// The Hugging Face token. Set it only for a gated base model.
    pub hf_token: Option<Secret>,
    /// Continue from the last checkpoint of these earlier jobs ([`JobHandle::job_id`]), the newest
    /// first: the first one that saved a checkpoint counts. Without one, the job starts over.
    pub resume_from: Vec<String>,
}

/// A credential. `Debug` never shows it.
#[derive(Clone, PartialEq, Eq)]
pub struct Secret(String);

impl Secret {
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// The value of the environment variable `name`, if it is set and not empty.
    pub fn from_env(name: &str) -> Option<Self> {
        let value = std::env::var(name).ok()?;
        (!value.trim().is_empty()).then(|| Self(value.trim().to_string()))
    }

    pub(crate) fn expose(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Secret(..)")
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PackMode {
    /// One multi-GPU instance for three or more similar small jobs, else one instance per job.
    #[default]
    Auto,
    MultiGpu,
    PerJob,
}

impl std::str::FromStr for PackMode {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "auto" => Ok(Self::Auto),
            "multi-gpu" => Ok(Self::MultiGpu),
            "per-job" => Ok(Self::PerJob),
            _ => bail!("Unknown packing `{s}`. Use auto, multi-gpu, or per-job."),
        }
    }
}

/// How to launch. `None` uses the provider's configuration.
#[derive(Debug, Clone)]
pub struct DispatchOpts {
    /// Hard limit on an instance's life. It powers itself off then, whatever the job does.
    pub max_hours: Option<f64>,
    /// Refuse a launch whose worst case takes the scope's spend past this.
    pub budget_usd: Option<f64>,
    /// What shares `budget_usd`: launches with the same scope add up, also over days. Use the run
    /// id for a budget of one run. All climbs with one run ledger share theirs.
    pub budget_scope: String,
    pub pack: PackMode,
    /// The most jobs that run at the same time.
    pub max_parallel: usize,
    /// Spot instances.
    pub spot: Option<bool>,
    /// Keep a finished instance for the configured idle minutes, to look at it.
    pub keep_warm: bool,
    /// Pause between two polls, and between two attempts of a launch that AWS did not answer.
    pub poll_every: Duration,
}

impl Default for DispatchOpts {
    fn default() -> Self {
        Self {
            max_hours: None,
            budget_usd: None,
            budget_scope: "default".to_string(),
            pack: PackMode::Auto,
            max_parallel: GPUS_PER_BOX,
            spot: None,
            keep_warm: false,
            poll_every: Duration::from_secs(10),
        }
    }
}

/// A launched job. It is plain JSON, so another process can load it and go on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobHandle {
    /// [`RemoteJobSpec::name`].
    pub name: String,
    /// Unique per launch, also when the same job is launched again.
    pub job_id: String,
    /// The launch, which is also the id of its budget reservation.
    pub launch_id: String,
    pub instance_id: String,
    pub instance_type: String,
    pub spot: bool,
    /// The price at launch.
    pub hourly_usd: f64,
    /// How many jobs share the instance.
    pub jobs_on_instance: usize,
    pub launched_at: u64,
    /// The instance powers itself off this many seconds after its boot.
    pub max_secs: u64,
}

impl JobHandle {
    /// When its instance has powered itself off, unless it hangs.
    fn off_at(&self) -> u64 {
        self.launched_at + budget::BOOT_SECS + self.max_secs
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    /// The instance boots, or installs Python and the wheels.
    Starting,
    Running,
    /// Trained, and the artifacts are stored.
    Completed,
    /// Stopped at a checkpoint, by a Spot interruption or the time limit. It can resume.
    Interrupted,
    Failed,
    /// The instance is gone, and the job never reported an end.
    Lost,
    /// Not launched, because the budget does not cover the most it could cost.
    Refused,
}

impl JobState {
    pub fn is_final(self) -> bool {
        !matches!(self, Self::Starting | Self::Running)
    }
}

/// What changed in a job since the last poll.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct JobTelemetryUpdate {
    pub name: String,
    pub job_id: String,
    pub state: JobState,
    /// Why the job ended. While it runs, `resumed` says that it goes on from a checkpoint.
    pub reason: Option<String>,
    /// `train.py`'s exit code.
    pub exit_code: Option<i32>,
    /// Whole lines of the job's `events.jsonl` that this provider did not return before.
    pub events: Vec<String>,
    /// Seconds since the worker last reported.
    pub heartbeat_age_secs: Option<u64>,
    /// Life of the instance so far.
    pub uptime_secs: u64,
    /// This job's share of the instance's price, as it was at launch.
    pub hourly_usd: f64,
    /// This job's share of the instance's cost so far, at the price at launch. [`run_jobs`] adds
    /// what the earlier launches of the job cost.
    pub cost_usd: f64,
}

/// An instance that lemmata started.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ActiveInstance {
    pub instance_id: String,
    pub instance_type: String,
    pub state: String,
    pub spot: bool,
    /// Empty for an instance that carries the `ManagedBy` tag but was not started for a job.
    pub job_ids: Vec<String>,
    pub launched_at: u64,
    pub uptime_secs: u64,
    pub estimated_usd: Option<f64>,
    /// Seconds until its time limit. Negative when it is past it.
    pub ttl_remaining_secs: Option<i64>,
}

/// What [`ComputeProvider::gc`] did, as `(instance id, reason)`.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct GcReport {
    pub terminated: Vec<(String, String)>,
    pub kept: Vec<(String, String)>,
    /// Budget reservations that were closed.
    pub settled: usize,
}

/// Polls that may fail in a row before [`run_jobs`] gives up on a job that may still run.
const MAX_FAILED_POLLS: u32 = 30;
/// Spot interruptions that one job survives.
const MAX_RESUMES: usize = 5;
/// How often [`run_jobs`] calls back while it waits for the next poll.
const TICK: Duration = Duration::from_millis(250);

/// A job for [`run_jobs`], and the directory that receives its `artifacts/`.
#[derive(Debug, Clone)]
pub struct RunRequest {
    pub spec: RemoteJobSpec,
    pub out_dir: PathBuf,
    /// A hash of all that decides the result: the base, the splits, the schema, and every setting.
    /// A job that an earlier process launched into `out_dir` is this run only if it has the same
    /// one. An empty one never matches.
    pub fingerprint: String,
}

/// What `on_update` of [`run_jobs`] stops when it returns `Break`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    /// The job of this update, such as a trial that fell behind. It ends as `Interrupted`, and its
    /// instance runs on while another job needs it.
    Job,
    /// Every job and every instance (the user pressed Ctrl-C).
    All,
}

/// How a job of [`run_jobs`] ended.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct JobOutcome {
    pub name: String,
    /// `Completed` means that `<out_dir>/artifacts` is there.
    pub state: JobState,
    /// Every launch of the job. A resumed job has more than one.
    pub job_ids: Vec<String>,
    /// The job's share of the instance costs, all launches together.
    pub cost_usd: f64,
    /// Seconds on instances, all launches together.
    pub uptime_secs: u64,
    /// Why there are no artifacts.
    pub error: Option<String>,
}

/// Runs every job to its end and returns one outcome per request, in the same order.
///
/// At most `opts.max_parallel` jobs run at the same time. A launch that AWS or the budget refuses
/// waits until a running job ends, and fails when none runs. A job that a Spot interruption stopped
/// continues from its last checkpoint, inside the time limit of its first launch.
///
/// `on_update` gets every update of every job, and `None` four times per second in between, to
/// redraw a clock. It returns `Break` to stop one job or all of them: see [`Stop`].
///
/// If this process dies, the jobs go on, up to their time limit. `<out_dir>/remote_job.json` names
/// each one, and the next call for the same run takes it over, so nothing is trained twice. A job
/// that ended without a model since then is launched again and continues from its checkpoint. A
/// caller that wants to train from the start deletes that file.
pub fn run_jobs(
    provider: &dyn ComputeProvider,
    requests: &[RunRequest],
    opts: &DispatchOpts,
    on_update: &mut dyn FnMut(Option<&JobTelemetryUpdate>) -> ControlFlow<Stop>,
) -> Result<Vec<JobOutcome>> {
    let mut runs: Vec<Run> = requests.iter().map(Run::new).collect();
    let mut active: Vec<(usize, JobHandle)> = Vec::new();
    let mut waiting: Vec<usize> = Vec::new();
    for (i, r) in requests.iter().enumerate() {
        free_artifacts_dir(&r.out_dir)?;
        match earlier_launch(provider, r)? {
            Some(earlier) => {
                active.push((i, earlier.handle.clone()));
                runs[i].take_over(earlier);
            }
            None => waiting.push(i),
        }
    }
    let specs: Vec<&JobHardwareSpec> = waiting
        .iter()
        .map(|&i| &requests[i].spec.hardware)
        .collect();
    let width = opts.max_parallel.max(1);
    // A group is the jobs of one instance.
    let mut queue: VecDeque<Vec<usize>> = provider
        .pack(&specs, opts.pack)?
        .iter()
        .flat_map(|group| group.chunks(width))
        .map(|group| group.iter().map(|&n| waiting[n]).collect())
        .collect();
    let mut refused = false;
    let mut failed_polls = 0;
    // When attaching to a job that an earlier process launched, poll immediately instead of
    // waiting a full interval before showing progress or downloading finished artifacts.
    let mut skip_first_sleep = active.iter().any(|(i, _)| runs[*i].earlier.is_some());
    loop {
        while let Some(group) = queue.front() {
            let full = active.len() + group.len() > width;
            if !active.is_empty() && (full || refused) {
                break;
            }
            let jobs: Vec<RemoteJobSpec> = group.iter().map(|&i| runs[i].spec.clone()).collect();
            let launch = DispatchOpts {
                max_hours: runs[group[0]].hours_left().or(opts.max_hours),
                ..opts.clone()
            };
            match provider.submit(&jobs, &launch) {
                Ok(handles) => {
                    for (&i, h) in group.iter().zip(handles) {
                        runs[i].launched(&h);
                        active.push((i, h));
                    }
                    queue.pop_front();
                }
                // One machine for all of them is over the budget. A small one for each may not be.
                Err(e) if opts.pack == PackMode::Auto && jobs.len() > 1 && e.is::<OverBudget>() => {
                    for i in queue.pop_front().unwrap_or_default().into_iter().rev() {
                        queue.push_front(vec![i]);
                    }
                }
                Err(_) if !active.is_empty() => refused = true,
                Err(e) => {
                    let state = match e.is::<OverBudget>() {
                        true => JobState::Refused,
                        false => JobState::Failed,
                    };
                    for i in queue.pop_front().unwrap_or_default() {
                        runs[i].end(state, Some(format!("{e:#}")));
                    }
                }
            }
        }
        if active.is_empty() {
            break;
        }

        let mut stop = on_update(None) == ControlFlow::Break(Stop::All);
        if skip_first_sleep {
            skip_first_sleep = false;
        } else {
            let poll_at = Instant::now() + opts.poll_every;
            while !stop && Instant::now() < poll_at {
                std::thread::sleep(TICK.min(poll_at.saturating_duration_since(Instant::now())));
                stop = on_update(None) == ControlFlow::Break(Stop::All);
            }
        }
        if stop {
            stop_all(provider, &mut runs, active, queue);
            break;
        }
        let handles: Vec<JobHandle> = active.iter().map(|(_, h)| h.clone()).collect();
        let updates = match provider.poll_events(&handles) {
            Ok(updates) => updates,
            Err(_) if failed_polls < MAX_FAILED_POLLS => {
                failed_polls += 1;
                continue;
            }
            Err(e) => {
                let why = format!(
                    "The provider did not answer {MAX_FAILED_POLLS} times ({e:#}). The job may still run, up to its time limit."
                );
                for (i, _) in active.drain(..) {
                    runs[i].end(JobState::Lost, Some(why.clone()));
                }
                refused = false;
                continue;
            }
        };
        failed_polls = 0;
        let mut ended: Vec<(usize, JobHandle)> = Vec::new();
        for ((i, h), mut update) in std::mem::take(&mut active).into_iter().zip(updates) {
            let run = &mut runs[i];
            run.now = (update.cost_usd, update.uptime_secs);
            update.cost_usd += run.outcome.cost_usd;
            let next = on_update(Some(&update));
            stop |= next == ControlFlow::Break(Stop::All);
            let given_up = next == ControlFlow::Break(Stop::Job);
            let earlier = run.earlier.take();
            let (mut state, mut why) = (update.state, update.reason);
            if !state.is_final() {
                if !given_up {
                    active.push((i, h));
                    continue;
                }
                (state, why) = (JobState::Interrupted, Some(STOPPED.to_string()));
            }
            refused = false;
            // A provider that looks in another region or account does not see the job either.
            // When EC2 explicitly reports that the instance ended (e.g. hardware failure), recover
            // from its last checkpoint instead of treating it as invisible.
            let not_found = why
                .as_deref()
                .is_none_or(|w| w.starts_with("The instance is gone"));
            if state == JobState::Lost
                && not_found
                && earlier.as_ref().is_some_and(Launched::may_run)
            {
                let why = format!(
                    "Job {0} of an earlier process cannot be found ({1}), but it may still run. Look with the region and the account that started it. To train from the start, run `lemmata provider {2} kill {0}` and delete {3}.",
                    h.job_id,
                    why.unwrap_or_default(),
                    provider.name(),
                    run.out_dir.join(LAUNCHED_FILE).display()
                );
                run.end(state, Some(why));
                continue;
            }
            if state == JobState::Completed
                && let Err(e) = provider.fetch_artifacts(&h, &run.out_dir)
            {
                (state, why) = (JobState::Failed, Some(format!("{e:#}")));
            }
            let by_spot = state == JobState::Interrupted && why.as_deref() == Some("spot");
            // A training that failed would fail again from its checkpoint.
            let start_over = why.as_deref() == Some("train_error");
            run.end(state, why.filter(|_| state != JobState::Completed));
            let again = match earlier {
                // It ended before this process, which was asked to train, looked at it.
                Some(_) => update.state != JobState::Completed,
                None => {
                    by_spot
                        && run.outcome.job_ids.len() <= MAX_RESUMES
                        && run.hours_left().is_some_and(|h| h > 0.05)
                }
            };
            if again && !given_up {
                if earlier.is_some() {
                    run.max_secs = None;
                }
                let from = &mut run.spec.resume_from;
                match start_over {
                    true => from.clear(),
                    // An earlier process named it before its own launch was refused.
                    false if from.first() == Some(&h.job_id) => {}
                    false => from.insert(0, h.job_id.clone()),
                }
                queue.push_front(vec![i]);
            }
            ended.push((i, h));
        }
        // An instance stops itself after its last job, or some minutes later with `keep_warm`. This
        // makes sure of it, and settles its cost.
        for (i, h) in ended {
            let shared = active.iter().any(|(_, a)| a.instance_id == h.instance_id);
            if !shared && (!opts.keep_warm || now_secs() > h.off_at()) {
                runs[i].cancelled(&h, provider.cancel(&h));
            }
        }
        if stop {
            stop_all(provider, &mut runs, active, queue);
            break;
        }
    }
    Ok(runs.into_iter().map(|r| r.outcome).collect())
}

/// `<out_dir>/artifacts`, if a result can go there. An empty directory is free, because
/// `finetune::prepare_bundle` makes one.
fn free_artifacts_dir(out_dir: &Path) -> Result<PathBuf> {
    let target = out_dir.join("artifacts");
    let has_files = match std::fs::read_dir(&target) {
        Ok(mut files) => files.next().is_some(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
        Err(e) => return Err(e).with_context(|| format!("Cannot read {}", target.display())),
    };
    if has_files {
        bail!(
            "{} already holds files, and a new result never replaces them. Move them away first.",
            target.display()
        );
    }
    Ok(target)
}

/// Launches one job in detached mode and writes `<out_dir>/remote_job.json` atomically so
/// `lemmata provider <name> attach <job-id>` (or re-running the command) can attach later.
/// Returns `(handle, already_running)`.
pub fn launch_detached(
    provider: &dyn ComputeProvider,
    request: &RunRequest,
    opts: &DispatchOpts,
) -> Result<(JobHandle, bool)> {
    free_artifacts_dir(&request.out_dir)?;
    let mut spec = request.spec.clone();
    if let Some(earlier) = earlier_launch(provider, request)? {
        if earlier.may_run() {
            // Confirm live state with the provider instead of trusting the local clock alone.
            let update = provider
                .poll_events(std::slice::from_ref(&earlier.handle))?
                .into_iter()
                .next()
                .context("The provider returned no status for the earlier job")?;
            if !update.state.is_final() {
                return Ok((earlier.handle, true));
            }
            let not_found = update
                .reason
                .as_deref()
                .is_none_or(|w| w.starts_with("The instance is gone"));
            if update.state == JobState::Lost && not_found {
                bail!(
                    "Job {0} of an earlier process cannot be found ({1}), but it may still run. Look with the region and the account that started it. To train from the start, run `lemmata provider {2} kill {0}` and delete {3}.",
                    earlier.handle.job_id,
                    update.reason.unwrap_or_default(),
                    provider.name(),
                    request.out_dir.join(LAUNCHED_FILE).display()
                );
            }
            if update.state == JobState::Completed {
                bail!(
                    "Job {0} already finished. Download and verify its artifacts with:\n  lemmata provider {1} attach {0}",
                    earlier.handle.job_id,
                    provider.name()
                );
            }
            // Terminated, interrupted, or failed: settle/cancel its instance and relaunch.
            let _ = provider.cancel(&earlier.handle);
            let start_over = update.reason.as_deref() == Some("train_error");
            if !start_over {
                let mut from = earlier.resume_from;
                if from.first() != Some(&earlier.handle.job_id) {
                    from.insert(0, earlier.handle.job_id);
                }
                spec.resume_from = from;
            }
        } else {
            let mut from = earlier.resume_from;
            if from.first() != Some(&earlier.handle.job_id) {
                from.insert(0, earlier.handle.job_id);
            }
            spec.resume_from = from;
        }
    }
    let handle = provider
        .submit(std::slice::from_ref(&spec), opts)?
        .into_iter()
        .next()
        .context("The provider returned no job handle")?;
    let launched = Launched {
        handle: handle.clone(),
        fingerprint: request.fingerprint.clone(),
        stopped: false,
        resume_from: spec.resume_from,
    };
    write_launched(&request.out_dir, &launched)?;
    Ok((handle, false))
}

/// The launch id of an earlier job in `out_dir` that has not yet been stopped locally, used to
/// avoid double-counting its open reservation in live dashboard spend when taking it over.
pub fn active_launch_id(out_dir: &Path, provider: &str) -> Result<Option<String>> {
    Ok(last_launch(out_dir, provider)?
        .filter(|l| !l.stopped)
        .map(|l| l.handle.launch_id))
}

/// Metadata persisted atomically on `--detach` so `provider aws attach <job-id>` can stream live
/// progress, recover from interruptions, download artifacts, and run full 5-layer verification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetachedJob {
    pub version: u32,
    pub handle: JobHandle,
    pub fingerprint: String,
    pub out_dir: PathBuf,
    pub bundle_tar: PathBuf,
    pub train_args: Vec<String>,
    pub hardware: JobHardwareSpec,
    pub budget_scope: String,
    pub budget_usd: Option<f64>,
    pub budget_ledger: PathBuf,
    pub max_hours: Option<f64>,
    pub spot: Option<bool>,
    pub keep_warm: bool,
    /// Whether the launch requested `--send-hf-token` (the token itself is never persisted).
    #[serde(default)]
    pub send_hf_token: bool,
    /// Non-secret `--aws-*` CLI overrides from launch time so `attach <job-id>` reuses them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aws_profile: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aws_region: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aws_s3_bucket: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aws_subnet: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aws_sg: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aws_hourly_usd: Vec<(String, f64)>,
    pub checkpoint: String,
    pub split_dir: Option<PathBuf>,
    pub forbid_test_file: Option<PathBuf>,
    pub schema_path: PathBuf,
    pub base_dir: Option<PathBuf>,
    pub val_file: Option<PathBuf>,
    pub auto_eval: bool,
    pub smoke_test: bool,
    pub ledger_path: PathBuf,
    pub no_ledger: bool,
    pub gpu_hourly_usd: f64,
}

/// Writes detached job metadata atomically via temp file + fsync + rename.
pub fn save_detached_job(path: &Path, job: &DetachedJob) -> Result<()> {
    use std::io::Write;
    if let Some(dir) = path.parent()
        && !dir.as_os_str().is_empty()
    {
        std::fs::create_dir_all(dir).with_context(|| format!("Cannot create {}", dir.display()))?;
    }
    let json = serde_json::to_vec_pretty(job)?;
    crate::engine::cache::replace_file(path, |out| {
        out.write_all(&json)?;
        out.write_all(b"\n")?;
        Ok(())
    })
}

/// Reads detached job metadata from `path`, or `None` if it does not exist.
pub fn load_detached_job(path: &Path) -> Result<Option<DetachedJob>> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("Cannot read {}", path.display())),
    };
    let job: DetachedJob = serde_json::from_slice(&bytes)
        .with_context(|| format!("Detached job metadata {} is not valid", path.display()))?;
    if job.version != 1 {
        bail!(
            "{} has version {}, and this lemmata knows 1.",
            path.display(),
            job.version
        );
    }
    Ok(Some(job))
}

/// Writes `<out_dir>/remote_job.json` atomically via temp file + fsync + rename.
fn write_launched(out_dir: &Path, launched: &Launched) -> Result<()> {
    use std::io::Write;
    let json = serde_json::to_vec_pretty(launched)?;
    std::fs::create_dir_all(out_dir)
        .with_context(|| format!("Cannot create {}", out_dir.display()))?;
    crate::engine::cache::replace_file(&out_dir.join(LAUNCHED_FILE), |out| {
        out.write_all(&json)?;
        out.write_all(b"\n")?;
        Ok(())
    })
}

/// Keeps the last launch of a run in its `out_dir`, for a process that has to find it again.
pub(crate) const LAUNCHED_FILE: &str = "remote_job.json";
/// Why a job ended that the caller stopped.
const STOPPED: &str = "It was stopped.";

#[derive(Serialize, Deserialize)]
struct Launched {
    #[serde(flatten)]
    handle: JobHandle,
    fingerprint: String,
    /// The process that launched it also stopped its instance.
    stopped: bool,
    /// [`RemoteJobSpec::resume_from`] of this launch, for a job that saves no checkpoint itself.
    #[serde(default)]
    resume_from: Vec<String>,
}

impl Launched {
    fn may_run(&self) -> bool {
        !self.stopped && now_secs() < self.handle.off_at()
    }
}

/// The last launch that `out_dir` keeps.
fn last_launch(out_dir: &Path, provider: &str) -> Result<Option<Launched>> {
    let file = out_dir.join(LAUNCHED_FILE);
    let text = match std::fs::read(&file) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("Cannot read {}", file.display())),
    };
    serde_json::from_slice(&text).map(Some).with_context(|| {
        format!(
            "{} cannot be read, and it may name a job that still runs. Stop that job with `lemmata provider {provider} kill`, then delete the file.",
            file.display()
        )
    })
}

/// The id of the job that an earlier process launched into `out_dir`, while it may still run.
pub fn job_that_may_run(out_dir: &Path, provider: &str) -> Result<Option<String>> {
    let last = last_launch(out_dir, provider)?.filter(Launched::may_run);
    Ok(last.map(|l| l.handle.job_id))
}

/// The job that an earlier process launched for this run. A process that died between the launch and
/// its file leaves only the reservation, and `submit` then refuses to launch the job again.
fn earlier_launch(provider: &dyn ComputeProvider, r: &RunRequest) -> Result<Option<Launched>> {
    let Some(earlier) = last_launch(&r.out_dir, provider.name())? else {
        return Ok(None);
    };
    let same = !r.fingerprint.is_empty() && earlier.fingerprint == r.fingerprint;
    if !same && earlier.may_run() {
        bail!(
            "{} names a job with other settings or data, which may still run. Use another directory, or stop that job with `lemmata provider {} kill {}` and delete the file.",
            r.out_dir.join(LAUNCHED_FILE).display(),
            provider.name(),
            earlier.handle.job_id
        );
    }
    Ok(same.then_some(earlier))
}

/// Ends the jobs that run, with their instances, and those that wait.
fn stop_all(
    provider: &dyn ComputeProvider,
    runs: &mut [Run],
    active: Vec<(usize, JobHandle)>,
    queue: VecDeque<Vec<usize>>,
) {
    let why = || Some(STOPPED.to_string());
    for (i, h) in active {
        runs[i].end(JobState::Interrupted, why());
        runs[i].cancelled(&h, provider.cancel(&h));
    }
    for i in queue.into_iter().flatten() {
        runs[i].end(JobState::Interrupted, why());
    }
}

/// One job of [`run_jobs`], over all of its launches.
struct Run {
    spec: RemoteJobSpec,
    out_dir: PathBuf,
    fingerprint: String,
    /// The current launch, if an earlier process made it and no poll has told about it yet.
    earlier: Option<Launched>,
    /// Cost and seconds of the current launch, as of the last poll.
    now: (f64, u64),
    /// The time limit of the first launch, as a value of `outcome.uptime_secs`.
    max_secs: Option<u64>,
    outcome: JobOutcome,
}

impl Run {
    fn new(r: &RunRequest) -> Self {
        Self {
            spec: r.spec.clone(),
            out_dir: r.out_dir.clone(),
            fingerprint: r.fingerprint.clone(),
            earlier: None,
            now: (0.0, 0),
            max_secs: None,
            outcome: JobOutcome {
                name: r.spec.name.clone(),
                state: JobState::Failed,
                job_ids: Vec::new(),
                cost_usd: 0.0,
                uptime_secs: 0,
                error: None,
            },
        }
    }

    fn launched(&mut self, h: &JobHandle) {
        let used = self.outcome.uptime_secs;
        self.max_secs.get_or_insert(used + h.max_secs);
        self.outcome.job_ids.push(h.job_id.clone());
        self.save(h, false);
    }

    fn take_over(&mut self, earlier: Launched) {
        self.max_secs = Some(earlier.handle.max_secs);
        self.outcome.job_ids.push(earlier.handle.job_id.clone());
        self.spec.resume_from = earlier.resume_from.clone();
        self.earlier = Some(earlier);
    }

    /// Only for a process that has to find the job again, so a failure does not stop this one.
    fn save(&self, h: &JobHandle, stopped: bool) {
        let launched = Launched {
            handle: h.clone(),
            fingerprint: self.fingerprint.clone(),
            stopped,
            resume_from: self.spec.resume_from.clone(),
        };
        let _ = write_launched(&self.out_dir, &launched);
    }

    /// Ends the current launch. A resumed job ends again later.
    fn end(&mut self, state: JobState, error: Option<String>) {
        let (usd, secs) = std::mem::take(&mut self.now);
        self.outcome.cost_usd += usd;
        self.outcome.uptime_secs += secs;
        self.outcome.state = state;
        self.outcome.error = error;
    }

    /// The provider was told to stop the instance of `h`.
    fn cancelled(&mut self, h: &JobHandle, result: Result<()>) {
        match result {
            Ok(()) => self.save(h, true),
            Err(e) => {
                let error = self.outcome.error.get_or_insert_default();
                error.push_str(&format!(" Its instance may still run: {e:#}"));
            }
        }
    }

    /// `None` before the first launch.
    fn hours_left(&self) -> Option<f64> {
        let left = self.max_secs?.saturating_sub(self.outcome.uptime_secs);
        Some(left as f64 / 3600.0)
    }
}

/// Seconds since the Unix epoch.
pub(crate) fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::collections::HashMap;

    fn request(name: &str) -> RunRequest {
        RunRequest {
            spec: RemoteJobSpec {
                name: name.into(),
                bundle_tar: "b.tar.gz".into(),
                train_args: vec![],
                hardware: JobHardwareSpec {
                    kind: ModelKind::Encoder,
                    params_billion: None,
                    qlora: false,
                    expected_minutes: None,
                    instance_type: None,
                    dataset_bytes: None,
                    dataset_rows: None,
                    estimated_tokens: None,
                },
                hf_token: Some(Secret::new("hf_visible")),
                resume_from: Vec::new(),
            },
            // The thread has the name of the test.
            out_dir: std::env::temp_dir().join(format!(
                "lemmata_run_{name}_{}_{}",
                std::process::id(),
                std::thread::current()
                    .name()
                    .unwrap_or_default()
                    .replace("::", "_")
            )),
            fingerprint: "one".into(),
        }
    }

    fn clean(jobs: &[RunRequest]) {
        for j in jobs {
            let _ = std::fs::remove_dir_all(&j.out_dir);
        }
    }

    #[test]
    fn debug_never_shows_a_secret() {
        assert!(!format!("{:?}", request("job")).contains("hf_visible"));
    }

    /// A provider with room for two instances. Every job ends at its second poll, `long` at its
    /// third: the first launch of `spot` is interrupted after half an hour, and so is every launch of
    /// `unlucky`. Everything else completes.
    #[derive(Default)]
    struct Fake {
        /// Polls so far and the instance of each job.
        running: RefCell<HashMap<String, (usize, String)>>,
        log: RefCell<Vec<String>>,
        /// A job that ended before the first poll, and how.
        ended: Option<(&'static str, JobState, &'static str)>,
        /// Polls that get no answer.
        silent: Cell<u32>,
        budget: Option<(BudgetLedger, f64)>,
        /// `Auto` puts all jobs on one instance.
        shares: bool,
    }

    impl Fake {
        fn ended(job_id: &'static str, state: JobState, reason: &'static str) -> Self {
            Self {
                ended: Some((job_id, state, reason)),
                ..Self::default()
            }
        }
    }

    impl ComputeProvider for Fake {
        fn name(&self) -> &'static str {
            "fake"
        }
        fn estimate_hourly_usd(&self, _: &JobHardwareSpec) -> Result<f64> {
            Ok(1.0)
        }
        fn submit(&self, jobs: &[RemoteJobSpec], opts: &DispatchOpts) -> Result<Vec<JobHandle>> {
            let names: Vec<&str> = jobs.iter().map(|j| j.name.as_str()).collect();
            let names = names.join("+");
            let mut running = self.running.borrow_mut();
            let instances: std::collections::HashSet<&String> =
                running.values().map(|(_, instance)| instance).collect();
            if instances.len() == 2 {
                self.log.borrow_mut().push(format!("refuse {names}"));
                anyhow::bail!("no room");
            }
            let hours = opts.max_hours.unwrap_or(4.0);
            if let Some((ledger, limit)) = &self.budget {
                let secs = (hours * 3600.0) as u64;
                // A shared instance costs more than one instance for each job.
                let usd = jobs.len().pow(2) as f64;
                let worst = budget::worst_case(names.clone(), opts, "", vec![], "", usd, secs);
                ledger.reserve(worst, Some(*limit))?;
            }
            let from = match jobs[0].resume_from.join(",") {
                none if none.is_empty() => "-".to_string(),
                from => from,
            };
            let n = self.log.borrow().len();
            let entry = format!("launch {names} {hours} {from}");
            self.log.borrow_mut().push(entry);
            let handle = |job: &RemoteJobSpec| JobHandle {
                name: job.name.clone(),
                job_id: format!("{}-{n}", job.name),
                launch_id: String::new(),
                instance_id: format!("i-{n}"),
                instance_type: String::new(),
                spot: true,
                hourly_usd: 1.0,
                jobs_on_instance: jobs.len(),
                launched_at: 0,
                max_secs: (hours * 3600.0) as u64,
            };
            let handles: Vec<JobHandle> = jobs.iter().map(handle).collect();
            for h in &handles {
                running.insert(h.job_id.clone(), (0, h.instance_id.clone()));
            }
            Ok(handles)
        }
        fn poll_events(&self, handles: &[JobHandle]) -> Result<Vec<JobTelemetryUpdate>> {
            if self.silent.get() > 0 {
                self.silent.set(self.silent.get() - 1);
                anyhow::bail!("no answer");
            }
            Ok(handles
                .iter()
                .map(|h| {
                    let mut running = self.running.borrow_mut();
                    let (state, reason) = match self.ended {
                        Some((id, state, reason)) if id == h.job_id => {
                            (state, Some(reason.to_string()))
                        }
                        _ => {
                            let job = running.get_mut(&h.job_id);
                            let polls = &mut job.expect("a stopped job is polled").0;
                            *polls += 1;
                            match h.job_id.as_str() {
                                _ if *polls < 2 + (h.name == "long") as usize => {
                                    (JobState::Running, None)
                                }
                                id if id == "spot-0" || h.name == "unlucky" => {
                                    (JobState::Interrupted, Some("spot".to_string()))
                                }
                                _ => (JobState::Completed, None),
                            }
                        }
                    };
                    JobTelemetryUpdate {
                        name: h.name.clone(),
                        job_id: h.job_id.clone(),
                        state,
                        reason,
                        exit_code: None,
                        events: vec![],
                        heartbeat_age_secs: None,
                        uptime_secs: 1800,
                        hourly_usd: 1.0,
                        cost_usd: 0.5,
                    }
                })
                .collect())
        }
        fn fetch_artifacts(&self, h: &JobHandle, _: &Path) -> Result<()> {
            self.log.borrow_mut().push(format!("fetch {}", h.job_id));
            Ok(())
        }
        fn cancel(&self, h: &JobHandle) -> Result<()> {
            let mut running = self.running.borrow_mut();
            running.retain(|_, (_, instance)| *instance != h.instance_id);
            Ok(())
        }
        fn pack(&self, jobs: &[&JobHardwareSpec], mode: PackMode) -> Result<Vec<Vec<usize>>> {
            let all = 0..jobs.len();
            Ok(match mode == PackMode::MultiGpu || self.shares {
                true => vec![all.collect()],
                false => all.map(|i| vec![i]).collect(),
            })
        }
        fn list_active(&self) -> Result<Vec<ActiveInstance>> {
            Ok(vec![])
        }
        fn gc(&self, _: Duration) -> Result<GcReport> {
            Ok(GcReport::default())
        }
    }

    fn fast() -> DispatchOpts {
        DispatchOpts {
            max_hours: Some(2.0),
            poll_every: Duration::ZERO,
            ..DispatchOpts::default()
        }
    }

    #[test]
    fn jobs_wait_for_room_and_resume_after_spot() {
        let fake = Fake::default();
        let jobs = ["spot", "b", "c"].map(request);
        let mut seen_usd = Vec::new();
        let ends = run_jobs(&fake, &jobs, &fast(), &mut |update| {
            seen_usd.extend(update.filter(|u| u.name == "spot").map(|u| u.cost_usd));
            ControlFlow::Continue(())
        })
        .unwrap();
        assert_eq!(
            *fake.log.borrow(),
            [
                "launch spot 2 -",
                "launch b 2 -",
                "refuse c",
                "fetch b-1",
                // The interrupted job goes first, with the hours that are left to it.
                "launch spot 1.5 spot-0",
                "launch c 2 -",
                "fetch spot-4",
                "fetch c-5",
            ]
        );
        assert!(
            ends.iter()
                .all(|e| e.state == JobState::Completed && e.error.is_none())
        );
        assert_eq!(ends[0].job_ids, ["spot-0", "spot-4"]);
        assert_eq!((ends[0].cost_usd, ends[0].uptime_secs), (1.0, 3600));
        assert_eq!(seen_usd, [0.5, 0.5, 1.0, 1.0], "with the first launch");
        assert!(
            fake.running.borrow().is_empty(),
            "every instance was stopped"
        );
        let handle = std::fs::read(jobs[0].out_dir.join("remote_job.json")).unwrap();
        assert_eq!(
            serde_json::from_slice::<JobHandle>(&handle).unwrap().job_id,
            "spot-4"
        );
        for j in jobs {
            std::fs::remove_dir_all(j.out_dir).unwrap();
        }
    }

    #[test]
    fn a_job_that_spot_stops_again_and_again_is_given_up() {
        let (fake, jobs) = (Fake::default(), [request("unlucky")]);
        // Each launch takes half an hour of it.
        let day = DispatchOpts {
            max_hours: Some(24.0),
            ..fast()
        };
        let ends = run_jobs(&fake, &jobs, &day, &mut |_| ControlFlow::Continue(())).unwrap();
        let end = (ends[0].state, ends[0].error.as_deref());
        assert_eq!(end, (JobState::Interrupted, Some("spot")));
        assert_eq!(fake.log.borrow().len(), 1 + MAX_RESUMES);
        clean(&jobs);
    }

    #[test]
    fn a_result_never_replaces_an_earlier_one() {
        let fake = Fake::default();
        let job = [request("again")];
        let artifacts = job[0].out_dir.join("artifacts");
        let run = || run_jobs(&fake, &job, &fast(), &mut |_| ControlFlow::Continue(()));
        // `prepare_bundle` makes an empty directory.
        std::fs::create_dir_all(&artifacts).unwrap();
        assert_eq!(run().unwrap()[0].state, JobState::Completed);
        std::fs::write(artifacts.join("adapter_model.safetensors"), "x").unwrap();
        let e = run().unwrap_err().to_string();
        assert!(e.contains("already holds files"), "{e}");
        assert_eq!(*fake.log.borrow(), ["launch again 2 -", "fetch again-0"]);
        let _ = std::fs::remove_dir_all(&job[0].out_dir);
    }

    #[test]
    fn a_break_stops_every_instance() {
        let one = DispatchOpts {
            max_parallel: 1,
            ..fast()
        };
        let jobs = ["d", "e"].map(request);
        // With an update, and while it waits for one.
        for with_update in [true, false] {
            let fake = Fake::default();
            let ends = run_jobs(&fake, &jobs, &one, &mut |update| match update.is_some()
                == with_update
            {
                true => ControlFlow::Break(Stop::All),
                false => ControlFlow::Continue(()),
            });
            assert_eq!(*fake.log.borrow(), ["launch d 2 -"], "one at a time");
            assert!(
                ends.unwrap()
                    .iter()
                    .all(|e| e.state == JobState::Interrupted && e.error.is_some())
            );
            assert!(fake.running.borrow().is_empty());
            clean(&jobs);
        }
    }

    /// A box ends with the last of its jobs, not with the first one: the others still train.
    #[test]
    fn a_job_that_ends_leaves_the_box_to_the_others() {
        let jobs = ["a", "long"].map(request);
        let packed = DispatchOpts {
            pack: PackMode::MultiGpu,
            ..fast()
        };
        let fake = Fake::default();
        let ends = run_jobs(&fake, &jobs, &packed, &mut |_| ControlFlow::Continue(())).unwrap();
        assert_eq!(
            *fake.log.borrow(),
            ["launch a+long 2 -", "fetch a-0", "fetch long-0"]
        );
        assert!(
            ends.iter().all(|e| e.state == JobState::Completed),
            "{ends:?}"
        );
        assert!(fake.running.borrow().is_empty(), "the box was stopped");
        clean(&jobs);

        // The same when the caller gives the first one up.
        let fake = Fake::default();
        let ends = run_jobs(&fake, &jobs, &packed, &mut |update| match update {
            Some(u) if u.name == "a" => ControlFlow::Break(Stop::Job),
            _ => ControlFlow::Continue(()),
        })
        .unwrap();
        assert_eq!(*fake.log.borrow(), ["launch a+long 2 -", "fetch long-0"]);
        assert_eq!(ends[0].state, JobState::Interrupted);
        assert_eq!(ends[1].state, JobState::Completed);
        assert!(fake.running.borrow().is_empty(), "the box was stopped");
        clean(&jobs);
    }

    /// A job that is given up makes room at once, and is not resumed.
    #[test]
    fn a_job_that_is_given_up_makes_room() {
        let fake = Fake::default();
        let jobs = ["spot", "b"].map(request);
        let one = DispatchOpts {
            max_parallel: 1,
            ..fast()
        };
        let ends = run_jobs(&fake, &jobs, &one, &mut |update| match update {
            Some(u) if u.name == "spot" => ControlFlow::Break(Stop::Job),
            _ => ControlFlow::Continue(()),
        })
        .unwrap();
        assert_eq!(
            *fake.log.borrow(),
            ["launch spot 2 -", "launch b 2 -", "fetch b-1"]
        );
        assert_eq!(ends[0].state, JobState::Interrupted);
        assert_eq!(ends[0].cost_usd, 0.5, "what it cost until then");
        clean(&jobs);
    }

    /// What a process leaves that died while job `<name>-0` of `r` ran.
    fn died(fake: &Fake, r: &RunRequest) -> JobHandle {
        let handles = fake.submit(std::slice::from_ref(&r.spec), &fast()).unwrap();
        Run::new(r).launched(&handles[0]);
        handles[0].clone()
    }

    /// The outcome, and what the provider was asked since that process died.
    fn go_on(fake: &Fake, r: &RunRequest) -> (Result<JobOutcome>, Vec<String>) {
        let jobs = std::slice::from_ref(r);
        let ends = run_jobs(fake, jobs, &fast(), &mut |_| ControlFlow::Continue(()));
        clean(jobs);
        (
            ends.map(|mut e| e.remove(0)),
            fake.log.borrow()[1..].to_vec(),
        )
    }

    #[test]
    fn a_job_of_an_earlier_process_is_taken_over() {
        // The first answers fail, which says nothing about the job.
        let (fake, r) = (Fake::default(), request("a"));
        died(&fake, &r);
        fake.silent.set(3);
        let (end, log) = go_on(&fake, &r);
        assert_eq!(log, ["fetch a-0"], "it was launched again");
        let end = end.unwrap();
        assert_eq!((end.state, end.cost_usd), (JobState::Completed, 0.5));

        let fake = Fake::default();
        died(&fake, &r);
        fake.silent.set(u32::MAX);
        let (end, log) = go_on(&fake, &r);
        assert_eq!((end.unwrap().state, log.len()), (JobState::Lost, 0));
    }

    /// Such a job goes on from the newest checkpoint of its run with a new time limit, or from the
    /// start after its training failed.
    #[test]
    fn a_job_that_ended_unseen_is_launched_again() {
        for (state, reason, from) in [
            (JobState::Interrupted, "time_limit", "a-0,older"),
            (JobState::Lost, "The instance is gone.", "a-0,older"),
            (JobState::Failed, "worker_error", "a-0,older"),
            (JobState::Failed, "train_error", "-"),
        ] {
            let (fake, r) = (Fake::ended("a-0", state, reason), request("a"));
            // The job of the earlier process went on from another one.
            let mut resumed = r.clone();
            resumed.spec.resume_from = vec!["older".into()];
            died(&fake, &resumed);
            // The next process finds no room for its launch.
            for other in ["x", "y"] {
                let instance = (0, other.to_string());
                fake.running.borrow_mut().insert(other.into(), instance);
            }
            let run = run_jobs(&fake, std::slice::from_ref(&r), &fast(), &mut |_| {
                ControlFlow::Continue(())
            });
            assert_eq!(run.unwrap()[0].state, JobState::Failed);
            fake.running.borrow_mut().clear();
            let (end, log) = go_on(&fake, &r);
            let launch = format!("launch a 2 {from}");
            assert_eq!(log, ["refuse a", &launch, "fetch a-2"]);
            let end = end.unwrap();
            assert_eq!(end.job_ids, ["a-0", "a-2"]);
            assert_eq!((end.state, end.cost_usd), (JobState::Completed, 1.0));
        }
    }

    /// Another region or account does not see an instance that runs, and so does this one after the
    /// caller stopped it.
    #[test]
    fn a_job_that_is_not_visible_may_still_run() {
        for stopped in [false, true] {
            let fake = Fake::ended("a-0", JobState::Lost, "The instance is gone.");
            let r = request("a");
            let mut handle = died(&fake, &r);
            handle.launched_at = now_secs();
            Run::new(&r).save(&handle, stopped);
            let (end, log) = go_on(&fake, &r);
            let end = end.unwrap();
            if stopped {
                assert_eq!(log, ["launch a 2 a-0", "fetch a-1"]);
                continue;
            }
            assert_eq!((end.state, log.len()), (JobState::Lost, 0));
            let why = end.error.unwrap();
            assert!(why.contains("a-0") && why.contains(LAUNCHED_FILE), "{why}");
        }
    }

    #[test]
    fn a_job_of_another_run_is_not_taken_over() {
        for (theirs, ours, runs) in [
            ("two", "one", false),
            ("", "", false),
            ("two", "one", true),
            ("", "", true),
        ] {
            let (fake, r) = (Fake::default(), request("a"));
            let mut handle = died(&fake, &r);
            if runs {
                handle.launched_at = now_secs();
            }
            let of = |fingerprint: &str| RunRequest {
                fingerprint: fingerprint.into(),
                ..r.clone()
            };
            Run::new(&of(theirs)).save(&handle, false);
            let (end, log) = go_on(&fake, &of(ours));
            if runs {
                // The new launch would replace the only name of a job that costs money.
                let e = format!("{:#}", end.unwrap_err());
                assert!(e.contains("fake kill a-0") && log.is_empty(), "{e}");
            } else {
                assert_eq!(log, ["launch a 2 -", "fetch a-1"]);
                assert_eq!(end.unwrap().job_ids, ["a-1"]);
            }
        }

        let (fake, r) = (Fake::default(), request("a"));
        died(&fake, &r);
        std::fs::write(r.out_dir.join(LAUNCHED_FILE), "{\"job_id\": ").unwrap();
        let (end, log) = go_on(&fake, &r);
        let e = format!("{:#}", end.unwrap_err());
        assert!(e.contains(LAUNCHED_FILE) && log.is_empty(), "{e}");
    }

    /// The caller can tell a budget that is used up from a launch that failed.
    #[test]
    fn a_launch_over_the_budget_is_refused_not_failed() {
        let path = std::env::temp_dir().join(format!("lemmata_refuse_{}.json", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let fake = Fake {
            // Each launch may cost two dollars: two hours at one dollar.
            budget: Some((BudgetLedger::new(&path), 3.0)),
            ..Fake::default()
        };
        let jobs = ["in", "over"].map(request);
        let ends = run_jobs(&fake, &jobs, &fast(), &mut |_| ControlFlow::Continue(())).unwrap();
        assert_eq!(ends[0].state, JobState::Completed);
        assert_eq!(ends[1].state, JobState::Refused);
        let why = ends[1].error.as_deref().unwrap();
        assert!(why.contains("the budget of $3.00"), "{why}");
        assert!(ends[1].job_ids.is_empty());
        clean(&jobs);
        let _ = std::fs::remove_file(&path);
    }

    /// When a shared instance is over the budget, each job gets a small one, unless the user asked
    /// for the shared one.
    #[test]
    fn a_shared_instance_over_the_budget_is_split() {
        let dir = std::env::temp_dir().join(format!("lemmata_split_{}", std::process::id()));
        for (pack, launches, end) in [
            (PackMode::Auto, 2, JobState::Completed),
            (PackMode::MultiGpu, 0, JobState::Refused),
        ] {
            // The ledger goes with its lock: a lock without a ledger is a lost ledger.
            let _ = std::fs::remove_dir_all(&dir);
            let fake = Fake {
                // Two hours of the shared instance cost 8 dollars, and of two small ones 4.
                budget: Some((BudgetLedger::new(dir.join("budget.json")), 5.0)),
                shares: true,
                ..Fake::default()
            };
            let jobs = ["one", "two"].map(request);
            let opts = DispatchOpts { pack, ..fast() };
            let ends = run_jobs(&fake, &jobs, &opts, &mut |_| ControlFlow::Continue(())).unwrap();
            assert_eq!(ends.iter().map(|e| e.state).collect::<Vec<_>>(), [end; 2]);
            let log = fake.log.borrow();
            let launched = log.iter().filter(|l| l.starts_with("launch")).count();
            assert_eq!(launched, launches, "{log:?}");
            clean(&jobs);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
