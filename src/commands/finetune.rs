//! `lemmata finetune`.

use anyhow::{Result, bail};

use lemmata::cli::{FinetuneArgs, FinetuneCommands};
use lemmata::datasource::trajectory::item_transform;
use lemmata::engine::SystemStatsReport;
use lemmata::engine::ledger::{LedgerRecord, Rates, record_run};
use lemmata::model::ModelSpec;

use super::{scored_on, spec_arg};

/// `finetune run`: train on this host, then verify, and print what to run next.
fn handle_finetune_run(run: lemmata::cli::FinetuneRunArgs, max_len: Option<u32>) -> Result<()> {
    let prep = &run.prepare;
    match lemmata::finetune::run_from_args(&run, max_len)? {
        lemmata::finetune::RunOutcome::Trained { artifacts, report } => {
            let ckpt = prep.checkpoint.trim();
            let (art, schema) = (artifacts.display(), prep.schema.display());
            let val = prep
                .val
                .clone()
                .or_else(|| prep.split_dir.as_ref().map(|d| d.join("val.jsonl")));
            let (mut val_report, mut unreported) = (None, None);
            if run.auto_eval {
                match &val {
                    Some(val) => {
                        // Training picked its best step on val, so its rows are in the
                        // trained-inputs filter that `report` refuses by default.
                        println!(
                            "\n==> Report on {} (training chose its best step on these rows, so the numbers flatter the model; `lemmata experiment` on the test split is the real check)",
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
                        let json = prep.out.join("val_report.json");
                        let status = report
                            .args(["report", "-c", ckpt, "--allow-leakage", "--adapter"])
                            .arg(&artifacts)
                            .arg("--file")
                            .arg(val)
                            .arg("--schema")
                            .arg(&prep.schema)
                            .arg("--output")
                            .arg(&json)
                            .status();
                        let failure = match status {
                            Ok(s) if s.success() => None,
                            Ok(s) => Some(s.to_string()),
                            // An upgrade during training replaced the program.
                            Err(e) => Some(e.to_string()),
                        };
                        if failure.is_none() {
                            val_report = std::fs::read_to_string(&json)
                                .ok()
                                .and_then(|t| serde_json::from_str::<SystemStatsReport>(&t).ok());
                        }
                        // Told after the run is recorded: its GPU time is spent.
                        unreported = failure
                            .map(|e| format!("`lemmata report` on {} failed: {e}", val.display()));
                    }
                    None => eprintln!("⚠️  --auto-eval needs --split-dir or --val"),
                }
            }
            let rates = Rates {
                gpu_hourly_usd: run.ledger.gpu_hourly_usd,
                ..Rates::default()
            };
            let spec_str = spec_arg(ckpt, Some(&artifacts));
            let rec = LedgerRecord::from_finetune(&report.run_id, &spec_str, &artifacts, &rates)
                .and_then(|mut rec| {
                    if let Some(r) = &val_report {
                        rec = rec.with_report(r, &rates);
                    }
                    rec.locked_test_verified_clean =
                        report.row_leakage_checked && report.leaked_item_ids.is_empty();
                    if run.smoke_test {
                        rec.config["smoke_test"] = serde_json::json!(true);
                    }
                    match &val {
                        Some(val) => scored_on(rec, val),
                        None => Ok(rec),
                    }
                });
            match rec {
                Ok(rec) => record_run(&run.ledger, &rec),
                Err(e) => eprintln!("⚠️  Not recorded in the run ledger: {e}"),
            }
            println!(
                "\n✅ {}: {art}\nNext:",
                lemmata::finetune::verified_summary(&report)
            );
            println!("  lemmata classify -c {ckpt} --adapter {art} --schema {schema} \"<text>\"");
            // A base encoder without a task head has no baseline to compare against.
            if let Some(dir) = &prep.split_dir
                && ModelSpec::resolve(ckpt, None).is_ok()
            {
                println!(
                    "  lemmata experiment --base {ckpt} --candidate {art} --split-dir {} --schema {schema}",
                    dir.display()
                );
            }
            unreported.map_or(Ok(()), |e| bail!(e))
        }
        lemmata::finetune::RunOutcome::Interrupted { checkpoints } => {
            exit_interrupted(&checkpoints, run.s3_backup.is_some())
        }
    }
}

/// Training stopped at a checkpoint: print this command with `--resume`, and exit 75.
pub fn exit_interrupted(checkpoints: &std::path::Path, s3_backup: bool) -> ! {
    let mut argv: Vec<String> = std::env::args().collect();
    if !argv.iter().any(|a| a == "--resume") {
        argv.push("--resume".into());
    }
    let quoted: Vec<String> = argv
        .iter()
        .map(|a| {
            if a.chars()
                .all(|c| c.is_ascii_alphanumeric() || "-_./=:@,+".contains(c))
            {
                a.clone()
            } else {
                format!("'{}'", a.replace('\'', "'\\''"))
            }
        })
        .collect();
    println!(
        "\n⏸  Training stopped at a checkpoint in {} (Spot interruption or a signal).\nResume with:\n  {}",
        checkpoints.display(),
        quoted.join(" ")
    );
    if s3_backup {
        println!("On a new instance, the same command first restores the checkpoints from S3.");
    }
    std::process::exit(lemmata::finetune::EXIT_INTERRUPTED);
}

pub fn handle_finetune(args: FinetuneArgs, max_len: Option<u32>) -> Result<()> {
    match args.action {
        FinetuneCommands::Prepare(prep) => {
            let cuda = prep
                .cuda
                .as_deref()
                .unwrap_or("cu126")
                .parse::<lemmata::finetune::CudaBackend>()?;
            let opts = lemmata::finetune::prepare_options(&prep, cuda, max_len)?;
            let report = lemmata::finetune::prepare_bundle(&opts)?;
            if prep.json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "\n📦 Fine-Tuning Bundle Ready: `{}`\n   • Checkpoint : {} ({})\n   • Method     : {}\n   • Splits     : {} train | {} val | {} cal (test.jsonl excluded)\n   • Bundle Dir : {} ({:.1} KB)",
                    report.run_id,
                    report.checkpoint,
                    report.paradigm,
                    report.method,
                    report.train_rows,
                    report.val_rows,
                    report.cal_rows,
                    report.bundle_dir.display(),
                    report.bundle_bytes as f64 / 1024.0
                );
                if let Some(tar) = &report.tar_path {
                    println!("   • Archive    : {}", tar.display());
                }
                for w in &report.warnings {
                    println!("   ⚠️  {w}");
                }
                println!(
                    "   • Next Step  : see `{}` or run `uv run {}/train.py`\n",
                    report.bundle_dir.join("RUN.md").display(),
                    report.bundle_dir.display()
                );
            }
            Ok(())
        }
        FinetuneCommands::Run(run) => handle_finetune_run(*run, max_len),
        FinetuneCommands::Verify(ver) => {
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
                print!("{}", lemmata::finetune::format_verification_table(&report));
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
                println!(
                    "\n🔗 Merged PEFT Adapter into Standalone Checkpoint\n   • Base Dir    : {}\n   • Adapter Dir : {}\n   • Output Dir  : {} ({:.2} MB)\n   • Tensors     : {} total ({} LoRA/DoRA folded, {} overrides)\n   • Header SHA  : {}\n",
                    report.base_dir.display(),
                    report.adapter_dir.display(),
                    report.output_dir.display(),
                    report.merged_file_bytes as f64 / 1_048_576.0,
                    report.total_tensors_written,
                    report.lora_tensors_merged,
                    report.override_tensors_applied,
                    report.merged_header_sha256
                );
            }
            Ok(())
        }
        FinetuneCommands::Push(sync) => {
            let plan = lemmata::finetune::push_bundle(&sync.run, &sync.remote, sync.dry_run)?;
            if sync.dry_run {
                println!("[dry-run] {}", plan.command_line());
            } else {
                println!("✅ {}", plan.description);
            }
            Ok(())
        }
        FinetuneCommands::Pull(sync) => {
            let plan = lemmata::finetune::pull_artifacts(&sync.run, &sync.remote, sync.dry_run)?;
            if sync.dry_run {
                println!("[dry-run] {}", plan.command_line());
            } else {
                println!("✅ {}", plan.description);
            }
            Ok(())
        }
    }
}
