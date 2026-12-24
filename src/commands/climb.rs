//! `lemmata climb`.

use anyhow::Result;

use lemmata::cli::ExperimentFormat;
use lemmata::engine::PairedExperimentRunner;

use super::finetune::exit_interrupted;

pub fn handle_climb(args: lemmata::cli::ClimbArgs) -> Result<()> {
    use lemmata::cli::ClimbCommands as C;
    use lemmata::engine::climb;
    match args.action {
        C::Init {
            split_dir,
            schema,
            out,
            candidates,
            force,
            gpu_hourly_usd,
        } => {
            let opts = climb::InitOptions {
                split_dir,
                schema,
                out,
                candidates,
                force,
                gpu_hourly_usd,
            };
            println!("{}", climb::init(&opts)?);
            println!(
                "Edit it, then: lemmata climb run --plan {} --budget-usd 10",
                opts.out.display()
            );
        }
        C::Run {
            plan,
            budget_usd,
            max_hours,
            resume,
            cpu,
            smoke_test,
            gpu_hourly_usd,
        } => {
            let opts = climb::RunOptions {
                plan,
                budget_usd,
                max_hours,
                resume,
                cpu,
                smoke_test,
                gpu_hourly_usd,
            };
            match climb::run(&opts)? {
                climb::ClimbOutcome::Done => println!(
                    "\n✅ Every stage ran. Next: lemmata climb board --pareto, then lemmata climb finalize --test <split-dir>/test.jsonl"
                ),
                climb::ClimbOutcome::Stopped(why) => {
                    println!("\n⏹  {why} Raise the cap and run again with --resume to go on.")
                }
                climb::ClimbOutcome::Interrupted { checkpoints } => {
                    exit_interrupted(&checkpoints, false)
                }
            }
        }
        C::Board {
            ledger,
            sort,
            pareto,
            format,
            slice_by,
            plan,
        } => {
            use lemmata::engine::ledger as l;
            let all = l::read(&ledger)?;
            let spend = l::training_spend(&all);
            let records = l::board_rows(all, sort, pareto);
            let slice_by = slice_by
                .map(|by| by.parse::<lemmata::engine::SliceBy>())
                .transpose()
                .map_err(|e| anyhow::anyhow!(e))?;
            match (format, slice_by) {
                (ExperimentFormat::Json, None) => {
                    println!("{}", serde_json::to_string_pretty(&records)?)
                }
                (ExperimentFormat::Json, Some(by)) => {
                    let slices = climb::champion_slices(&plan, &by)?;
                    let board = serde_json::json!({"runs": records, "champion_slices": slices});
                    println!("{}", serde_json::to_string_pretty(&board)?);
                }
                (_, by) => {
                    match format {
                        ExperimentFormat::Md => {
                            print!("{}\n{spend}\n", l::board_markdown(&records))
                        }
                        _ => println!("{}\n{spend}", l::board_table(&records)),
                    }
                    if let Some(by) = by {
                        climb::slice_champion(&plan, &by)?;
                    }
                }
            }
        }
        C::Diff {
            run_a,
            run_b,
            plan,
            format,
        } => {
            let (report, fixed) = climb::diff(&plan, &run_a, &run_b)?;
            match format {
                ExperimentFormat::Json => println!(
                    "{}",
                    serde_json::to_string_pretty(
                        &serde_json::json!({"diff": report, "newly_fixed": fixed})
                    )?
                ),
                ExperimentFormat::Md => {
                    print!("{}", PairedExperimentRunner::format_markdown(&report))
                }
                ExperimentFormat::Table => {
                    print!("{}", PairedExperimentRunner::format_table(&report))
                }
            }
            if format != ExperimentFormat::Json && !fixed.is_empty() {
                println!("\n✅ Newly right with {run_b} (wrong with {run_a}):");
                for c in &fixed {
                    println!(
                        "  {} {}: {} (was {}) {}",
                        c.item_id, c.question_id, c.truth, c.candidate_pred, c.snippet
                    );
                }
            }
        }
        C::Finalize {
            test,
            run,
            champion: _,
            baseline,
            plan,
            force,
            format,
        } => {
            let (report, rec) =
                climb::finalize(&plan, &test, run.as_deref(), baseline.as_deref(), force)?;
            match format {
                ExperimentFormat::Json => {
                    println!("{}", PairedExperimentRunner::format_json(&report)?)
                }
                ExperimentFormat::Md => {
                    print!("{}", PairedExperimentRunner::format_markdown(&report))
                }
                ExperimentFormat::Table => {
                    print!("{}", PairedExperimentRunner::format_table(&report))
                }
            }
            eprintln!(
                "📒 Recorded {} for {} on {}: the test split is spent for this run",
                rec.run_id,
                rec.parent_run_id.as_deref().unwrap_or_default(),
                test.display()
            );
        }
    }
    Ok(())
}
