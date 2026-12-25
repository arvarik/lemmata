//! `lemmata provider`, and training on a provider's machines.

use anyhow::{Context, Result, bail};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use lemmata::cli::{
    AwsArgs, AwsCommands, FinetuneRunArgs, LedgerArgs, ProviderArgs, ProviderAwsArgs,
    ProviderCommands,
};
use lemmata::finetune::{RunOutcome, VerifyArtifactOptions};
use lemmata::provider::aws::{
    Attach, AwsConfig, AwsOptions, AwsProvider, InitOptions, KillTarget, LogCursor,
};
use lemmata::provider::spec::{lock_dir, remote_run};
use lemmata::provider::watch::{Watch, explain};
use lemmata::provider::{
    ComputeProvider, DetachedJob, DispatchOpts, JobState, RemoteJobSpec, RunRequest, Secret,
    active_launch_id, launch_detached, load_detached_job, run_jobs, save_detached_job,
    worst_case_usd,
};
use lemmata::ui::progress::{Dashboard, ProgressMode};
use lemmata::ui::term::{self, Column, Report, Table, Verdict};

use super::finetune::{PostTrain, finish_trained_run};

/// Result of `finetune run --provider aws`.
pub enum AwsTrainOutcome {
    Finished(RunOutcome, f64),
    Detached,
}

pub fn handle_provider(args: ProviderArgs) -> Result<()> {
    match args.provider {
        ProviderCommands::Aws(args) => handle_aws(args),
    }
}

fn handle_aws(args: ProviderAwsArgs) -> Result<()> {
    let mut aws = AwsProvider::open(args.aws.options())?;
    match args.action {
        AwsCommands::Init(init) => {
            let report = aws.init(&InitOptions {
                bucket: init.bucket.or(args.aws.aws_s3_bucket),
                existing_bucket: init.use_existing_bucket,
                existing_role: init.use_existing_role,
                existing_security_group: init.use_existing_sg.or(args.aws.aws_sg),
                no_role: init.no_role,
                dry_run: init.dry_run,
            })?;
            if args.json {
                return print_json(&report);
            }
            println!(
                "Account {} ({}), region {}\n",
                report.identity.account, report.identity.arn, report.region
            );
            let done = if init.dry_run { "would" } else { "done:" };
            for action in &report.actions {
                println!("  {done} {action}");
            }
            println!("\nWorker access: {}", worker_access(&report.config));
            warn(&report.warnings);
            println!(
                "\nNext:\n  {}",
                match init.dry_run {
                    true => "the same command without --dry-run",
                    false => "lemmata provider aws status",
                }
            );
        }
        AwsCommands::Status => {
            let s = aws.status()?;
            if args.json {
                return print_json(&s);
            }
            let vcpus = |n: Option<f64>| n.map_or("unknown".into(), |n| format!("{n} vCPUs"));
            let prices: Vec<String> = s
                .spot_usd
                .iter()
                .map(|(t, usd)| format!("{t} ${usd:.3}"))
                .collect();
            println!("Account        {} ({})", s.identity.account, s.identity.arn);
            println!("Region         {}", s.region);
            println!(
                "Bucket         {}",
                s.bucket.as_deref().unwrap_or("not set")
            );
            println!("Worker access  {}", worker_access(aws.config()));
            println!(
                "GPU quota      On-Demand {}, Spot {}",
                vcpus(s.on_demand_vcpus),
                vcpus(s.spot_vcpus)
            );
            println!("Spot per hour  {}", prices.join(", "));
            warn(&s.warnings);
        }
        AwsCommands::Ls => {
            let active = aws.list_active()?;
            if args.json {
                return print_json(&active);
            }
            if active.is_empty() {
                println!(
                    "{}",
                    term::pass(
                        &format!("No instances of lemmata in {}.", aws.region()),
                        term::ColorMode::for_stdout()
                    )
                );
                return Ok(());
            }
            let count = active.len();
            let mut table = Table::new([
                Column::left("Instance"),
                Column::left("Type"),
                Column::left("Jobs"),
                Column::right("Up"),
                Column::right("Cost"),
                Column::right("Left"),
            ]);
            for i in active {
                let kind = if i.spot { "Spot" } else { "On-Demand" };
                let jobs = if i.job_ids.is_empty() {
                    term::DASH.to_string()
                } else {
                    i.job_ids.join(", ")
                };
                table.row([
                    i.instance_id,
                    format!("{} {kind}", i.instance_type),
                    jobs,
                    minutes(i.uptime_secs as i64),
                    usd(i.estimated_usd),
                    i.ttl_remaining_secs.map_or("none".into(), minutes),
                ]);
            }
            Report::status(
                Verdict::Pass,
                format!("{count} active lemmata instance(s) in {}.", aws.region()),
            )
            .table(table)
            .print()?;
        }
        AwsCommands::Logs { job_id, follow } => print_log(&aws, &job_id, follow)?,
        AwsCommands::Attach {
            job_id,
            progress,
            shell,
        } => {
            if !shell && let Some(detached) = load_detached_job(&aws.detached_job_path(&job_id)?)? {
                return attach_detached_job(&args.aws, detached, progress);
            }
            match aws.attach(&job_id)? {
                Attach::Session { argv } => open_session(&argv)?,
                Attach::LogOnly { reason } => {
                    eprintln!("{reason} This is its log:\n");
                    print_log(&aws, &job_id, true)?;
                }
            }
        }
        AwsCommands::Kill {
            target, all_owners, ..
        } => {
            let stopped = aws.kill(match target.as_deref() {
                None if all_owners => KillTarget::AllOwners,
                None => KillTarget::All,
                Some(id) if is_instance_id(id) => KillTarget::Instance(id),
                Some(id) => KillTarget::Job(id),
            })?;
            if args.json {
                return print_json(&stopped);
            }
            if stopped.is_empty() {
                println!("No instance runs a job in {}.", aws.region());
            }
            for s in stopped {
                let (jobs, cost) = (s.job_ids.join(", "), usd(s.cost_usd));
                match s.instance_id {
                    Some(id) => println!("Terminated {id} ({jobs}), cost {cost}"),
                    None => println!(
                        "No instance has the job {jobs} in {}. It can be launched again, and its budget counts {cost}",
                        aws.region()
                    ),
                }
            }
        }
        AwsCommands::Gc {
            older_than,
            all_owners,
            dry_run,
        } => {
            let report = aws.collect_owners(older_than, dry_run, all_owners)?;
            if args.json {
                return print_json(&report);
            }
            let verb = match dry_run {
                true => "Would terminate",
                false => "Terminated",
            };
            for (id, why) in &report.terminated {
                println!("{verb} {id}: {why}");
            }
            for (id, why) in &report.kept {
                println!("Kept {id}: {why}");
            }
            if report.terminated.is_empty() {
                println!("Nothing to terminate in {}.", aws.region());
            }
            if report.settled > 0 {
                println!("Closed {} budget reservations.", report.settled);
            }
        }
    }
    Ok(())
}

fn abs_path(p: &Path) -> PathBuf {
    std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf())
}

/// Spend already committed in `scope`, excluding the open reservation of an active launch we are
/// taking over so the live dashboard does not count the active launch twice.
fn spent_before_takeover(aws: &AwsProvider, scope: &str, out_dir: &Path) -> Result<f64> {
    let active_launch = active_launch_id(out_dir, aws.name())?;
    Ok(aws
        .budget()
        .reservations()?
        .iter()
        .filter(|r| r.scope == scope)
        .filter(|r| !(r.is_open() && active_launch.as_deref() == Some(r.id.as_str())))
        .map(|r| r.spent_usd.unwrap_or(r.reserved_usd))
        .sum())
}

/// `finetune run --provider aws`: how it ended, and what it cost (or detached).
pub fn train_on_aws(run: &FinetuneRunArgs, max_len: Option<u32>) -> Result<AwsTrainOutcome> {
    let aws = AwsProvider::open(run.remote.on.aws.options())?;
    // Without an account nothing below works, so this is the first question.
    aws.identity()?;
    let remote = remote_run(run, max_len)?;
    warn(&remote.bundle.warnings);
    let name = remote.request.spec.name.clone();
    let opts = DispatchOpts {
        max_hours: run.remote.max_hours,
        budget_usd: run.remote.budget_usd,
        budget_scope: name.clone(),
        spot: run.remote.on.on_demand.then_some(false),
        keep_warm: run.remote.on.keep_warm,
        ..DispatchOpts::default()
    };
    let hours = opts.max_hours.unwrap_or(aws.config().max_hours_default);
    let (_, rationale) = aws.explain_instance(&remote.request.spec.hardware)?;
    let hourly = aws.estimate_hourly_usd(&remote.request.spec.hardware)?;
    println!("==> Machine: {rationale}");
    println!(
        "==> {name} trains on AWS in {}. The instance powers itself off {hours} h after its boot, and costs at most ${:.2}",
        aws.region(),
        worst_case_usd(hourly, (hours * 3600.0) as u64)
    );
    if run.remote.detach {
        let (handle, already_running) = launch_detached(&aws, &remote.request, &opts)?;
        let prep = remote.prepare_options();
        let base = prep.model.base_weights_dir();
        let base_dir = base
            .join("model.safetensors")
            .exists()
            .then(|| abs_path(&base));
        let cli_aws = &run.remote.on.aws;
        let detached = DetachedJob {
            version: 1,
            handle: handle.clone(),
            fingerprint: remote.request.fingerprint.clone(),
            out_dir: abs_path(&remote.request.out_dir),
            bundle_tar: abs_path(&remote.request.spec.bundle_tar),
            train_args: remote.request.spec.train_args.clone(),
            hardware: remote.request.spec.hardware.clone(),
            budget_scope: opts.budget_scope.clone(),
            budget_usd: opts.budget_usd,
            budget_ledger: abs_path(aws.budget().path()),
            max_hours: opts.max_hours,
            spot: opts.spot,
            keep_warm: opts.keep_warm,
            send_hf_token: run.remote.on.send_hf_token,
            aws_profile: cli_aws.aws_profile.clone(),
            aws_region: cli_aws.aws_region.clone(),
            aws_s3_bucket: cli_aws.aws_s3_bucket.clone(),
            aws_subnet: cli_aws.aws_subnet.clone(),
            aws_sg: cli_aws.aws_sg.clone(),
            aws_hourly_usd: cli_aws.aws_hourly_usd.clone(),
            checkpoint: run.prepare.checkpoint.clone(),
            split_dir: prep.split_dir.as_deref().map(abs_path),
            forbid_test_file: prep.forbid_test_file.as_deref().map(abs_path),
            schema_path: abs_path(&run.prepare.schema),
            base_dir,
            val_file: run.prepare.val.as_deref().map(abs_path),
            auto_eval: run.auto_eval,
            smoke_test: run.smoke_test,
            ledger_path: abs_path(&run.ledger.ledger),
            no_ledger: run.ledger.no_ledger,
            gpu_hourly_usd: run.ledger.gpu_hourly_usd,
        };
        save_detached_job(&aws.detached_job_path(&handle.job_id)?, &detached)?;
        if already_running {
            println!(
                "==> Job {} is already running on {} ({}) in {}.",
                handle.job_id,
                handle.instance_type,
                handle.instance_id,
                aws.region()
            );
        } else {
            println!(
                "==> Launched detached job {} on {} ({}) in {}.",
                handle.job_id,
                handle.instance_type,
                handle.instance_id,
                aws.region()
            );
        }
        println!("Output: {}", detached.out_dir.display());
        println!("Next: lemmata provider aws attach {}", handle.job_id);
        println!("Status: lemmata provider aws ls");
        println!(
            "Logs:   lemmata provider aws logs {} --follow",
            handle.job_id
        );
        return Ok(AwsTrainOutcome::Detached);
    }
    let before = spent_before_takeover(&aws, &name, &remote.request.out_dir)?;
    let requests = [remote.request.clone()];
    let mut watch = Watch::new(
        Dashboard::new(run.progress, &format!("finetune {name}")),
        &requests,
        opts.budget_usd,
        before,
    );
    let outcomes = run_jobs(&aws, &requests, &opts, &mut |update| watch.update(update))?;
    watch.finish(&outcomes);
    let end = outcomes.first().context("The job has no outcome")?;
    let why = match (end.state, end.error.as_deref()) {
        (JobState::Interrupted, Some(why)) => format!(" ({})", explain(why).trim_end_matches('.')),
        _ => String::new(),
    };
    // The ledger also knows the launches of earlier commands for this run.
    let usd = aws.budget().committed_usd(&name)?;
    println!(
        "==> {name}: {} on AWS, ${usd:.2} for all launches of this run{why}",
        minutes(end.uptime_secs as i64)
    );
    Ok(AwsTrainOutcome::Finished(remote.outcome(end)?, usd))
}

/// Attaches to a detached training job, streaming live progress/events, handling Spot/terminated
/// recovery, and running full 5-layer verification on completion.
fn attach_detached_job(
    aws_args: &AwsArgs,
    detached: DetachedJob,
    progress: ProgressMode,
) -> Result<()> {
    let _lock = lock_dir(&detached.out_dir)?;
    let cli = aws_args.options();
    let aws_opts = AwsOptions {
        profile: cli.profile.or_else(|| detached.aws_profile.clone()),
        region: cli.region.or_else(|| detached.aws_region.clone()),
        s3_bucket: cli.s3_bucket.or_else(|| detached.aws_s3_bucket.clone()),
        subnet: cli.subnet.or_else(|| detached.aws_subnet.clone()),
        security_group: cli.security_group.or_else(|| detached.aws_sg.clone()),
        hourly_usd: if cli.hourly_usd.is_empty() {
            detached.aws_hourly_usd.clone()
        } else {
            cli.hourly_usd
        },
        budget_ledger: Some(detached.budget_ledger.clone()),
        ..cli
    };
    let aws = AwsProvider::open(aws_opts)?;
    aws.identity()?;
    let launched_file = detached.out_dir.join("remote_job.json");
    if !launched_file.exists() {
        bail!(
            "Cannot attach to {}: {} is missing. Check running instances with `lemmata provider aws ls`.",
            detached.handle.job_id,
            launched_file.display()
        );
    }
    let hf_token = if detached.send_hf_token {
        let token = Secret::from_env("HF_TOKEN");
        if token.is_none() {
            lemmata::ui::warn(
                "HF_TOKEN is not set; if this job needs Spot recovery, set HF_TOKEN before attaching.",
            );
        }
        token
    } else {
        None
    };
    let request = RunRequest {
        spec: RemoteJobSpec {
            name: detached.handle.name.clone(),
            bundle_tar: detached.bundle_tar.clone(),
            train_args: detached.train_args.clone(),
            hardware: detached.hardware.clone(),
            hf_token,
            resume_from: Vec::new(),
        },
        out_dir: detached.out_dir.clone(),
        fingerprint: detached.fingerprint.clone(),
    };
    let opts = DispatchOpts {
        max_hours: detached.max_hours,
        budget_usd: detached.budget_usd,
        budget_scope: detached.budget_scope.clone(),
        spot: detached.spot,
        keep_warm: detached.keep_warm,
        ..DispatchOpts::default()
    };
    let name = detached.handle.name.clone();
    println!(
        "==> Attaching to {} (job {}, out {}) in {}",
        name,
        detached.handle.job_id,
        detached.out_dir.display(),
        aws.region()
    );
    let before = spent_before_takeover(&aws, &detached.budget_scope, &detached.out_dir)?;
    let requests = [request];
    let mut watch = Watch::new(
        Dashboard::new(progress, &format!("finetune {name}")),
        &requests,
        opts.budget_usd,
        before,
    );
    let outcomes = run_jobs(&aws, &requests, &opts, &mut |update| watch.update(update))?;
    watch.finish(&outcomes);
    let end = outcomes.first().context("The job has no outcome")?;
    // If recovery launched a newer job id, save detached metadata under it too so re-attaching
    // works with either the original or the resumed job id.
    if let Some(latest_id) = end.job_ids.last()
        && *latest_id != detached.handle.job_id
    {
        let mut updated = detached.clone();
        updated.handle.job_id = latest_id.clone();
        let _ = save_detached_job(&aws.detached_job_path(latest_id)?, &updated);
    }
    let why = match (end.state, end.error.as_deref()) {
        (JobState::Interrupted, Some(why)) => format!(" ({})", explain(why).trim_end_matches('.')),
        _ => String::new(),
    };
    let usd = aws.budget().committed_usd(&detached.budget_scope)?;
    println!(
        "==> {name}: {} on AWS, ${usd:.2} for all launches of this run{why}",
        minutes(end.uptime_secs as i64)
    );
    let latest_job = end
        .job_ids
        .last()
        .map(String::as_str)
        .unwrap_or(&detached.handle.job_id);
    match end.state {
        JobState::Completed => {
            if detached.out_dir.join("bundle/external.json").exists() {
                for warning in lemmata::finetune::external::finish_external(&detached.out_dir)? {
                    lemmata::ui::warn(&warning);
                }
            }
            let artifacts = detached.out_dir.join("artifacts");
            let report = lemmata::finetune::verify_artifact(&VerifyArtifactOptions {
                artifact_dir: artifacts.clone(),
                split_dir: detached.split_dir.clone(),
                test_file: detached.forbid_test_file.clone(),
                schema_path: Some(detached.out_dir.join("bundle/schema.json")),
                base_dir: detached
                    .base_dir
                    .as_ref()
                    .filter(|d| d.join("model.safetensors").exists())
                    .cloned(),
            })?;
            lemmata::finetune::print_verification_table(&report)?;
            if !report.valid {
                bail!(
                    "Fine-tuning artifact verification failed: {}",
                    report.errors.join("; ")
                );
            }
            let post = PostTrain {
                checkpoint: detached.checkpoint,
                schema: detached.schema_path,
                split_dir: detached.split_dir,
                val: detached.val_file,
                out: detached.out_dir,
                auto_eval: detached.auto_eval,
                smoke_test: detached.smoke_test,
                ledger: LedgerArgs {
                    ledger: detached.ledger_path,
                    no_ledger: detached.no_ledger,
                    gpu_hourly_usd: detached.gpu_hourly_usd,
                },
            };
            finish_trained_run(&post, artifacts, report, Some(usd))
        }
        JobState::Interrupted => {
            let _ = Report::status(
                Verdict::Warn,
                "Training on the rented machine stopped. Attach again to resume from its last checkpoint.",
            )
            .next_cmd(format!(
                "lemmata provider aws attach {}",
                term::shell_quote(latest_job)
            ))
            .print();
            std::process::exit(lemmata::finetune::EXIT_INTERRUPTED)
        }
        JobState::Refused => {
            let reason = end.error.as_deref().map(explain).unwrap_or("over budget");
            bail!(
                "{} was stopped, and not launched again. {reason}\nAttach again once budget is raised: lemmata provider aws attach {}",
                end.name,
                term::shell_quote(latest_job)
            )
        }
        _ => {
            let reason = end
                .error
                .as_deref()
                .map(explain)
                .unwrap_or("no reason is known");
            bail!(
                "{} has no model: {reason}\nIts log: lemmata provider aws logs {}",
                end.name,
                term::shell_quote(latest_job)
            )
        }
    }
}

/// How the workers reach the bucket.
fn worker_access(config: &AwsConfig) -> String {
    match config.instance_profile.as_deref() {
        None => "not set. Run `lemmata provider aws init`".to_string(),
        Some("") => "no AWS role: a worker gets signed links to the files of its own job".into(),
        Some(role) => format!("the role {role}"),
    }
}

/// Instance ids are `i-` and hex digits, and a job id has more dashes.
fn is_instance_id(id: &str) -> bool {
    id.strip_prefix("i-")
        .is_some_and(|hex| hex.len() >= 8 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn print_log(aws: &AwsProvider, job_id: &str, follow: bool) -> Result<()> {
    let mut at = LogCursor::default();
    loop {
        let chunk = aws.logs(job_id, &mut at)?;
        print!("{}", chunk.text);
        std::io::stdout().flush()?;
        if chunk.ended || !follow {
            return Ok(());
        }
        std::thread::sleep(Duration::from_secs(5));
    }
}

/// Runs the session in place of this process, so that Ctrl-C reaches the remote shell only.
fn open_session(argv: &[String]) -> Result<()> {
    let (program, args) = argv.split_first().context("The session has no command")?;
    let mut session = Command::new(program);
    session.args(args);
    #[cfg(unix)]
    let failed = std::os::unix::process::CommandExt::exec(&mut session);
    #[cfg(not(unix))]
    let failed = match session.status() {
        Ok(status) => std::process::exit(status.code().unwrap_or(1)),
        Err(e) => e,
    };
    bail!("Cannot run {program}: {failed}")
}

fn print_json(report: &impl serde::Serialize) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(report)?);
    Ok(())
}

fn warn(warnings: &[String]) {
    for w in warnings {
        lemmata::ui::warn(w);
    }
}

fn usd(cost: Option<f64>) -> String {
    cost.map_or("unknown".to_string(), |c| format!("${c:.2}"))
}

fn minutes(secs: i64) -> String {
    match (secs / 60, secs / 3600) {
        (m, 0) => format!("{m} min"),
        (m, h) => format!("{h} h {} min", (m % 60).abs()),
    }
}
