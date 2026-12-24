//! `lemmata provider`, and training on a provider's machines.

use anyhow::{Context, Result, bail};
use comfy_table::Table;
use std::io::Write;
use std::process::Command;
use std::time::Duration;

use lemmata::cli::{AwsCommands, FinetuneRunArgs, ProviderArgs, ProviderAwsArgs, ProviderCommands};
use lemmata::finetune::RunOutcome;
use lemmata::provider::aws::{Attach, AwsConfig, AwsProvider, InitOptions, KillTarget, LogCursor};
use lemmata::provider::spec::remote_run;
use lemmata::provider::watch::{Watch, explain};
use lemmata::provider::{ComputeProvider, DispatchOpts, JobState, run_jobs, worst_case_usd};
use lemmata::ui::progress::Dashboard;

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
                println!("No instances of lemmata in {}.", aws.region());
                return Ok(());
            }
            let mut table = Table::new();
            table.set_header([
                "Instance",
                "Type",
                "State",
                "Jobs",
                "Up",
                "Cost",
                "Time left",
            ]);
            for i in active {
                let kind = if i.spot { "Spot" } else { "On-Demand" };
                table.add_row([
                    i.instance_id,
                    format!("{} {kind}", i.instance_type),
                    i.state,
                    match i.job_ids.is_empty() {
                        true => "none: not started for a job".to_string(),
                        false => i.job_ids.join("\n"),
                    },
                    minutes(i.uptime_secs as i64),
                    usd(i.estimated_usd),
                    i.ttl_remaining_secs.map_or("no limit".into(), minutes),
                ]);
            }
            println!("{table}");
        }
        AwsCommands::Logs { job_id, follow } => print_log(&aws, &job_id, follow)?,
        AwsCommands::Attach { job_id } => match aws.attach(&job_id)? {
            Attach::Session { argv } => open_session(&argv)?,
            Attach::LogOnly { reason } => {
                eprintln!("{reason} This is its log:\n");
                print_log(&aws, &job_id, true)?;
            }
        },
        AwsCommands::Kill { target, .. } => {
            let stopped = aws.kill(match target.as_deref() {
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
            dry_run,
        } => {
            let report = aws.collect(older_than, dry_run)?;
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

/// `finetune run --provider aws`: how it ended, and what it cost.
pub fn train_on_aws(run: &FinetuneRunArgs, max_len: Option<u32>) -> Result<(RunOutcome, f64)> {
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
    let hourly = aws.estimate_hourly_usd(&remote.request.spec.hardware)?;
    println!(
        "==> {name} trains on AWS in {}. The instance powers itself off {hours} h after its boot, and costs at most ${:.2}",
        aws.region(),
        worst_case_usd(hourly, (hours * 3600.0) as u64)
    );
    let before = aws.budget().committed_usd(&name)?;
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
    Ok((remote.outcome(end)?, usd))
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
        eprintln!("⚠️  {w}");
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
