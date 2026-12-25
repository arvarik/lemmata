//! `lemmata finetune`.

use anyhow::{Context, Result, anyhow, bail};

use lemmata::cli::{FinetuneArgs, FinetuneCommands, ProviderName};
use lemmata::datasource::trajectory::item_transform;
use lemmata::engine::SystemStatsReport;
use lemmata::engine::ledger::{LedgerRecord, Rates, record_run};
use lemmata::model::ModelSpec;
use lemmata::ui::clean;
use lemmata::ui::term::{self, ColorMode, Column, Report, Table, Verdict, WarningBag};

use super::provider::{AwsTrainOutcome, train_on_aws};
use super::scored_on;

/// Metadata needed to finish a verified training run (recording in the ledger, writing the HTML
/// report, optional `--auto-eval`, and printing the `Next:` commands). Shared between attached
/// `finetune run` and `provider aws attach <job-id>`.
pub(super) struct PostTrain {
    pub checkpoint: String,
    pub schema: std::path::PathBuf,
    pub split_dir: Option<std::path::PathBuf>,
    pub val: Option<std::path::PathBuf>,
    pub out: std::path::PathBuf,
    pub auto_eval: bool,
    pub smoke_test: bool,
    pub ledger: lemmata::cli::LedgerArgs,
}

pub(super) fn finish_trained_run(
    post: &PostTrain,
    artifacts: std::path::PathBuf,
    report: lemmata::finetune::ArtifactVerificationReport,
    billed_usd: Option<f64>,
) -> Result<()> {
    finish_trained_run_with_html(post, artifacts, report, billed_usd, None)
}

fn finish_trained_run_with_html(
    post: &PostTrain,
    artifacts: std::path::PathBuf,
    report: lemmata::finetune::ArtifactVerificationReport,
    billed_usd: Option<f64>,
    html_out: Option<&std::path::Path>,
) -> Result<()> {
    let ckpt = post.checkpoint.trim();
    let art = artifacts.display();
    let val = post
        .val
        .clone()
        .or_else(|| post.split_dir.as_ref().map(|d| d.join("val.jsonl")));
    let (mut val_report, mut unreported) = (None, None);
    if post.auto_eval {
        match &val {
            Some(val) => {
                // Training picked its best step on val, so its rows are in the
                // trained-inputs filter that `eval` refuses by default.
                println!(
                    "\n==> Report on {} (training chose its best step on these rows, so the numbers flatter the model; `lemmata compare --paired` on the test split is the real check)",
                    val.display()
                );
                // The report scores the text the model trained on.
                let exe = std::env::current_exe().unwrap_or_else(|_| "lemmata".into());
                let mut report = std::process::Command::new(exe);
                let t = item_transform();
                if let Some(f) = t
                    .format
                    .and_then(|f| clap::ValueEnum::to_possible_value(&f))
                {
                    report.env("LEMMATA_TRAJECTORY_FORMAT", f.get_name());
                }
                report.env("LEMMATA_MAX_TOOL_CHARS", t.max_tool_chars.to_string());
                if let Some(dir) = lemmata::model::home::models_dir() {
                    report.env("LEMMATA_MODELS_DIR", dir);
                }
                if let Some(cmd) = &t.preprocessor {
                    report.env("LEMMATA_PREPROCESSOR", cmd);
                }
                // Its numbers also go into the run ledger.
                let json = post.out.join("val_report.json");
                let status = report
                    .args(["eval", "--iterations", "3", "--warmup", "2"])
                    .args(["-c", ckpt, "--allow-leakage", "--adapter"])
                    .arg(&artifacts)
                    .arg("--file")
                    .arg(val)
                    .arg("--schema")
                    .arg(&post.schema)
                    .arg("--output")
                    .arg(&json)
                    .status();
                let scored = match status {
                    Ok(s) if s.success() => timed_report(&json),
                    Ok(s) => Err(anyhow!("{s}")),
                    // An upgrade during training replaced the program.
                    Err(e) => Err(e.into()),
                };
                match scored {
                    Ok(Some(r)) => val_report = Some(r),
                    Ok(None) => lemmata::ui::warn(&format!(
                        "The run ledger has no metrics for rank, span, and extract questions. They are in {}",
                        json.display()
                    )),
                    // Told after the run is recorded: its GPU time is spent.
                    Err(e) => {
                        let val = val.display();
                        unreported = Some(format!("`lemmata eval` on {val} failed: {e:#}"));
                    }
                }
            }
            None => lemmata::ui::warn("--auto-eval needs --split-dir or --val"),
        }
    }
    let rates = Rates {
        gpu_hourly_usd: post.ledger.gpu_hourly_usd,
        ..Rates::default()
    };
    let spec_str = format!("{ckpt}+{art}");
    let rec = LedgerRecord::from_finetune(&report.run_id, &spec_str, &artifacts, &rates).and_then(
        |mut rec| {
            if let Some(r) = &val_report {
                rec = rec.with_report(r, &rates);
            }
            rec.locked_test_verified_clean =
                report.row_leakage_checked && report.leaked_item_ids.is_empty();
            if post.smoke_test {
                rec.config["smoke_test"] = serde_json::json!(true);
            }
            // The whole life of the rented machine, not only the training.
            if let (Some(usd), Some(training)) = (billed_usd, rec.training.as_mut()) {
                training.estimated_train_cost_usd = usd;
            }
            match &val {
                Some(val) => scored_on(rec, val),
                None => Ok(rec),
            }
        },
    );
    let training = rec.as_ref().ok().and_then(|r| r.training.as_ref());
    let cost = training.map(|t| t.estimated_train_cost_usd);
    let report_ctx = lemmata::ui::report_html::ReportContext {
        checkpoint: ckpt.to_string(),
        schema: post.schema.clone(),
        split_dir: post.split_dir.clone(),
        val: val.clone(),
        artifacts: artifacts.clone(),
    };
    let page = lemmata::ui::report_html::write_training_report_with_options(
        &artifacts,
        cost,
        html_out,
        Some(&report_ctx),
    );
    match rec {
        Ok(rec) => record_run(&post.ledger, &rec),
        Err(e) => lemmata::ui::warn(&format!(
            "Not recorded in the run ledger: {}",
            clean(&e.to_string())
        )),
    }
    let mut rep = Report::status(
        Verdict::Pass,
        format!("{}: {art}", lemmata::finetune::verified_summary(&report)),
    );
    let mut html_err = None;
    match page {
        Ok(page) => {
            rep = rep.note(format!("Report written: {}", page.display()));
        }
        Err(e) => {
            if html_out.is_some() {
                html_err = Some(e);
            } else {
                rep = rep.warning(format!("No training report: {}", clean(&format!("{e:#}"))));
            }
        }
    }
    if post.out.join("bundle/external.json").exists() {
        rep.print()?;
        return match html_err {
            Some(e) => Err(e),
            None => Ok(()),
        }; // lemmata cannot run the models of an external trainer yet
    }
    let q_ckpt = term::shell_quote(ckpt);
    let q_art = term::shell_path(&artifacts);
    let q_schema = term::shell_path(&post.schema);
    if let Some(dir) = &post.split_dir {
        let q_dir = term::shell_path(dir);
        rep = rep.next_cmd(format!(
            "lemmata finetune verify --artifact {q_art} --split-dir {q_dir} --schema {q_schema}"
        ));
        if ModelSpec::resolve(ckpt, None).is_ok() {
            rep = rep.next_cmd(format!(
                "lemmata compare --paired --base {q_ckpt} --candidate {q_art} --split-dir {q_dir} --schema {q_schema} --html-out compare.html"
            ));
        } else {
            let test_file = dir.join("test.jsonl");
            rep = rep.next_cmd(format!(
                "lemmata eval -c {q_ckpt} --adapter {q_art} --file {} --schema {q_schema} --html-out eval.html",
                term::shell_path(&test_file)
            ));
        }
    } else {
        rep = rep.next_cmd(format!(
            "lemmata finetune verify --artifact {q_art} --schema {q_schema}"
        ));
        if let Some(val_path) = &val {
            rep = rep.next_cmd(format!(
                "lemmata eval -c {q_ckpt} --adapter {q_art} --file {} --schema {q_schema} --html-out eval.html",
                term::shell_path(val_path)
            ));
        }
    }
    rep.print()?;
    if let Some(e) = html_err {
        return Err(e);
    }
    unreported.map_or(Ok(()), |e| bail!(e))
}

/// Fail fast when `--html-out` points at a directory, an input split/schema, or a run artifact.
fn validate_html_out(run: &lemmata::cli::FinetuneRunArgs) -> Result<()> {
    let Some(html_out) = run.html_out.as_deref() else {
        return Ok(());
    };
    if run.remote.detach {
        bail!(
            "--html-out cannot be combined with --detach because detached jobs finish later; \
             `lemmata provider aws attach` writes <out>/training_report.html when the job finishes."
        );
    }
    if html_out.is_dir() {
        bail!(
            "--html-out {} is a directory; pass a file path.",
            html_out.display()
        );
    }
    let prep = &run.prepare;
    let split_paths: Vec<std::path::PathBuf> = prep
        .split_dir
        .as_ref()
        .map(|d| {
            [
                "train.jsonl",
                "val.jsonl",
                "cal.jsonl",
                "test.jsonl",
                "dataset_manifest.json",
            ]
            .into_iter()
            .map(|f| d.join(f))
            .collect()
        })
        .unwrap_or_default();
    let mut inputs: Vec<super::FileFlag<'_>> = vec![
        ("--schema", Some(prep.schema.as_path())),
        ("--train", prep.train.as_deref()),
        ("--val", prep.val.as_deref()),
        ("--cal", prep.cal.as_deref()),
        ("--forbid-test", prep.forbid_test.as_deref()),
    ];
    for p in &split_paths {
        inputs.push(("--split-dir", Some(p.as_path())));
    }
    let art_dir = prep.out.join("artifacts");
    let protected_outputs = [
        (
            "training_manifest.json",
            art_dir.join("training_manifest.json"),
        ),
        ("events.jsonl", art_dir.join("events.jsonl")),
        (
            "metrics_history.jsonl",
            art_dir.join("metrics_history.jsonl"),
        ),
        (
            "lemmata_calibration.json",
            art_dir.join("lemmata_calibration.json"),
        ),
        ("training_report.md", prep.out.join("training_report.md")),
        ("val_report.json", prep.out.join("val_report.json")),
    ];
    let mut outputs: Vec<super::FileFlag<'_>> = protected_outputs
        .iter()
        .map(|(lbl, p)| (*lbl, Some(p.as_path())))
        .collect();
    if let Some(m_out) = prep.trainer.metrics_out.as_deref() {
        outputs.push(("--metrics-out", Some(m_out)));
    }
    if !run.ledger.no_ledger {
        outputs.push(("--ledger", Some(run.ledger.ledger.as_path())));
    }
    outputs.push(("--html-out", Some(html_out)));
    super::keep_inputs(&outputs, &inputs)
}

/// `finetune run`: train on this host or on a provider's, then verify, and print what to run next.
fn handle_finetune_run(run: lemmata::cli::FinetuneRunArgs, max_len: Option<u32>) -> Result<()> {
    validate_html_out(&run)?;
    let prep = &run.prepare;
    if run.progress != lemmata::ui::progress::ProgressMode::None
        && let Ok(preview) = lemmata::finetune::preview_for_run_args(&run, max_len)
    {
        if run.progress.emits_jsonl() {
            eprintln!(
                "{}",
                lemmata::finetune::format_training_preview_jsonl(&preview)
            );
        } else {
            eprint!("{}", lemmata::finetune::format_training_preview(&preview));
        }
    }
    let (outcome, billed_usd) = match run.remote.on.provider {
        Some(ProviderName::Aws) => match train_on_aws(&run, max_len)? {
            AwsTrainOutcome::Finished(outcome, usd) => (outcome, Some(usd)),
            AwsTrainOutcome::Detached => return Ok(()),
        },
        None => (lemmata::finetune::run_from_args(&run, max_len)?, None),
    };
    match outcome {
        lemmata::finetune::RunOutcome::Trained { artifacts, report } => {
            let post = PostTrain {
                checkpoint: prep.checkpoint.clone(),
                schema: prep.schema.clone(),
                split_dir: prep.split_dir.clone(),
                val: prep.val.clone(),
                out: prep.out.clone(),
                auto_eval: run.auto_eval,
                smoke_test: run.smoke_test,
                ledger: run.ledger.clone(),
            };
            finish_trained_run_with_html(
                &post,
                artifacts,
                *report,
                billed_usd,
                run.html_out.as_deref(),
            )
        }
        lemmata::finetune::RunOutcome::Interrupted { .. } if billed_usd.is_some() => {
            let cmd = shell_line(std::env::args());
            let _ = Report::status(
                Verdict::Warn,
                "The training on the rented machine stopped. The same command goes on from its last checkpoint, or starts again when there is none.",
            )
            .next_cmd(cmd)
            .print();
            std::process::exit(lemmata::finetune::EXIT_INTERRUPTED)
        }
        lemmata::finetune::RunOutcome::Interrupted { checkpoints } => {
            exit_interrupted(&checkpoints, run.s3_backup.is_some())
        }
    }
}

/// A command that a shell reads as these arguments.
fn shell_line(argv: impl Iterator<Item = String>) -> String {
    let words: Vec<String> = argv.map(|a| lemmata::finetune::shell_quote(&a)).collect();
    words.join(" ")
}

/// The JSON file of `eval --iterations 3 --warmup 2`, as the report that the run ledger reads. `None`
/// for a schema with a rank, span, or extract question, which `eval` does not time.
fn timed_report(path: &std::path::Path) -> Result<Option<SystemStatsReport>> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("Cannot read {}", path.display()))?;
    let eval: serde_json::Value = serde_json::from_str(&text)?;
    if eval["speed"].is_null() {
        return Ok(None);
    }
    Ok(serde_json::from_value(serde_json::json!({
        "checkpoint": eval["model"], "dataset_items": eval["items"], "head_budget": 0,
        "benchmark_iterations": 3, "warmup_runs": 2, "speed": eval["speed"],
        "performance": eval["performance"], "uncertainty": eval["uncertainty"],
        "questions": {}, "evaluation": eval,
    }))?)
}

/// Training stopped at a checkpoint: print this command with `--resume`, and exit 75.
pub fn exit_interrupted(checkpoints: &std::path::Path, s3_backup: bool) -> ! {
    let mut argv: Vec<String> = std::env::args().collect();
    if !argv.iter().any(|a| a == "--resume") {
        argv.push("--resume".into());
    }
    let mut rep = Report::status(
        Verdict::Warn,
        format!(
            "Training stopped at a checkpoint in {} (Spot interruption or signal).",
            checkpoints.display()
        ),
    )
    .note("Resume with:")
    .next_cmd(shell_line(argv.into_iter()));
    if s3_backup {
        rep = rep.note("On a new instance, the same command first restores checkpoints from S3.");
    }
    let _ = rep.print();
    std::process::exit(lemmata::finetune::EXIT_INTERRUPTED);
}

/// Complete what an external trainer left in `artifacts`. Those of `train.py` are complete.
fn finish_external(artifacts: &std::path::Path) -> Result<()> {
    let run_dir = artifacts.parent().unwrap_or(std::path::Path::new(""));
    if run_dir.join("bundle/external.json").exists() {
        for warning in lemmata::finetune::external::finish_external(run_dir)? {
            lemmata::ui::warn(&warning);
        }
    }
    Ok(())
}

pub fn handle_finetune(args: FinetuneArgs, max_len: Option<u32>) -> Result<()> {
    match args.action {
        FinetuneCommands::Prepare(prep) => {
            let cuda = prep
                .cuda
                .as_deref()
                .unwrap_or("cu126")
                .parse::<lemmata::finetune::CudaBackend>()?;
            let (opts, report) = lemmata::finetune::write_bundle(&prep, cuda, max_len, prep.tar)?;
            if prep.json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                let mut table = Table::new([Column::left("Field"), Column::left("Value")]);
                table
                    .row(["Run ID", &report.run_id])
                    .row([
                        "Checkpoint",
                        &format!("{} ({})", report.checkpoint, report.paradigm),
                    ])
                    .row(["Method", &report.method])
                    .row([
                        "Splits",
                        &format!(
                            "{} train, {} val, {} cal",
                            term::fmt_count(report.train_rows as u64),
                            term::fmt_count(report.val_rows as u64),
                            term::fmt_count(report.cal_rows as u64)
                        ),
                    ])
                    .row([
                        "Bundle",
                        &format!(
                            "{} ({})",
                            report.bundle_dir.display(),
                            term::fmt_bytes(report.bundle_bytes)
                        ),
                    ]);
                if let Some(reason) = &report.epochs_reason {
                    table.row(["Epochs", reason]);
                }
                if let Some(tar) = &report.tar_path {
                    table.row(["Archive", &tar.display().to_string()]);
                }
                let mut warnings = WarningBag::new();
                warnings.extend(&report.warnings);

                let external = report.bundle_dir.join("run_external.sh");
                let train = if external.exists() {
                    shell_line(["sh".into(), external.display().to_string()].into_iter())
                } else {
                    let bundle = report.bundle_dir.display().to_string();
                    // `uv` starts in the bundle, and train.py reads the paths from this folder.
                    format!(
                        "(cd {} && LEMMATA_STARTED_IN=\"$OLDPWD\" {})",
                        lemmata::finetune::shell_quote(&bundle),
                        lemmata::finetune::train_command(&opts.train_args)
                    )
                };
                Report::status(
                    Verdict::Pass,
                    format!("Fine-tuning bundle ready: {}", report.run_id),
                )
                .table(table)
                .note(format!(
                    "Instructions written to {}.",
                    report.bundle_dir.join("RUN.md").display()
                ))
                .warnings(warnings)
                .next_cmd(train)
                .print()?;
            }
            Ok(())
        }
        FinetuneCommands::Run(run) => handle_finetune_run(*run, max_len),
        FinetuneCommands::Verify(ver) => {
            // Nobody pulled the result of a `run_external.sh` that ran on this host.
            if !ver.artifact.join("training_manifest.json").exists() {
                finish_external(&ver.artifact)?;
            }
            let art_path = ver.artifact.clone();
            let split_dir_ref = ver.split_dir.clone();
            let test_file_ref = ver.test_file.clone();
            let schema_arg = ver.schema.clone();
            let opts = lemmata::finetune::VerifyArtifactOptions {
                artifact_dir: ver.artifact,
                split_dir: ver.split_dir,
                test_file: ver.test_file,
                schema_path: ver.schema,
                base_dir: ver.base_dir,
            };
            let report = lemmata::finetune::verify_artifact(&opts)?;
            if ver.json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                lemmata::finetune::print_verification_table(&report)?;
            }
            let mut errors = report.errors;
            if ver.allow_leakage && !errors.is_empty() {
                // It excuses the overlap with the test data and nothing else. An error that is
                // left without a test file is one of the artifact itself.
                errors = lemmata::finetune::verify_artifact(
                    &lemmata::finetune::VerifyArtifactOptions {
                        split_dir: None,
                        test_file: None,
                        ..opts
                    },
                )?
                .errors;
            }
            if !errors.is_empty() {
                bail!(
                    "Fine-tuning artifact verification failed: {}",
                    errors.join("; ")
                );
            }
            if !ver.json {
                let base_slug = infer_base_cli_slug(&art_path, &report.base_checkpoint);
                let schema_path = schema_arg
                    .or_else(|| {
                        split_dir_ref
                            .as_ref()
                            .map(|d| d.join("schema.json"))
                            .filter(|p| p.exists())
                    })
                    .or_else(|| {
                        art_path
                            .parent()
                            .map(|d| d.join("bundle/schema.json"))
                            .filter(|p| p.exists())
                    })
                    .unwrap_or_else(|| std::path::PathBuf::from("schema.json"));
                let test_path =
                    test_file_ref.or_else(|| split_dir_ref.as_ref().map(|d| d.join("test.jsonl")));
                let mut next = Vec::new();
                if let Some(tf) = &test_path {
                    next.push(format!(
                        "lemmata eval -c {} --adapter {} --file {} --schema {} --html-out eval.html",
                        term::shell_quote(&base_slug),
                        term::shell_path(&art_path),
                        term::shell_path(tf),
                        term::shell_path(&schema_path)
                    ));
                }
                if let Some(sdir) = &split_dir_ref {
                    next.push(format!(
                        "lemmata compare --paired --base {} --candidate {} --split-dir {} --schema {} --html-out compare.html",
                        term::shell_quote(&base_slug),
                        term::shell_path(&art_path),
                        term::shell_path(sdir),
                        term::shell_path(&schema_path)
                    ));
                }
                if next.is_empty() {
                    next.push(format!(
                        "lemmata serve -c {} --adapter {} --schema {} --port 8080",
                        term::shell_quote(&base_slug),
                        term::shell_path(&art_path),
                        term::shell_path(&schema_path)
                    ));
                }
                term::print_next(&next);
            }
            Ok(())
        }
        FinetuneCommands::Merge(m) => {
            let report = lemmata::finetune::merge_finetuned_adapter_with_options(
                &m.adapter,
                m.checkpoint.as_deref(),
                &m.output,
                m.force,
                m.f32,
            )?;
            if m.json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                let mut table = Table::new([Column::left("Field"), Column::left("Value")]);
                let header_short: String = report.merged_header_sha256.chars().take(16).collect();
                table
                    .row(["Base", &report.base_dir.display().to_string()])
                    .row(["Adapter", &report.adapter_dir.display().to_string()])
                    .row([
                        "Output",
                        &format!(
                            "{} ({})",
                            report.output_dir.display(),
                            term::fmt_bytes(report.merged_file_bytes)
                        ),
                    ])
                    .row([
                        "Tensors",
                        &format!(
                            "{} ({} LoRA/DoRA, {} overrides)",
                            report.total_tensors_written,
                            report.lora_tensors_merged,
                            report.override_tensors_applied
                        ),
                    ])
                    .row(["Header SHA", &header_short]);
                Report::status(
                    Verdict::Pass,
                    format!(
                        "Merged adapter into standalone checkpoint at {}.",
                        report.output_dir.display()
                    ),
                )
                .table(table)
                .next_cmd(format!(
                    "lemmata serve -c {} --port 8080",
                    term::shell_path(&report.output_dir)
                ))
                .print()?;
            }
            Ok(())
        }
        FinetuneCommands::Push(sync) => {
            let plan = lemmata::finetune::push_bundle(&sync.run, &sync.remote, sync.dry_run)?;
            if sync.dry_run {
                println!("[dry-run] {}", plan.command_line());
            } else {
                println!("{}", term::pass(&plan.description, ColorMode::for_stdout()));
            }
            Ok(())
        }
        FinetuneCommands::Pull(sync) => {
            let plan = lemmata::finetune::pull_artifacts(&sync.run, &sync.remote, sync.dry_run)?;
            if sync.dry_run {
                println!("[dry-run] {}", plan.command_line());
            } else {
                println!("{}", term::pass(&plan.description, ColorMode::for_stdout()));
                let pulled = match sync.run.ends_with("artifacts") {
                    true => sync.run,
                    false => sync.run.join("artifacts"),
                };
                finish_external(&pulled)?;
            }
            Ok(())
        }
    }
}

fn infer_base_cli_slug(artifact_dir: &std::path::Path, fallback: &str) -> String {
    let normalize_repo = |raw: &str| -> String {
        if let Ok(ckpt) = raw.parse::<lemmata::model::Checkpoint>() {
            return lemmata::model::downloader::checkpoint_cli_name(ckpt).to_string();
        }
        if raw.starts_with("hf:") || std::path::Path::new(raw).exists() || !raw.contains('/') {
            raw.to_string()
        } else {
            format!("hf:{raw}")
        }
    };
    if let Some(m) = lemmata::model::TrainingManifest::load_opt(artifact_dir) {
        let slug = m.base_model.checkpoint_slug.trim();
        if !slug.is_empty() {
            return normalize_repo(slug);
        }
        let repo = m.base_model.repo_id.trim();
        if !repo.is_empty() {
            return normalize_repo(repo);
        }
    }
    let first = fallback
        .split_whitespace()
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or("multilingual");
    normalize_repo(first)
}
