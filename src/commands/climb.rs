//! `lemmata climb`.

use anyhow::Result;

use lemmata::cli::{ExperimentFormat, ProviderName};
use lemmata::engine::{PairedExperimentReport, PairedExperimentRunner};
use lemmata::provider::{DispatchOpts, aws::AwsProvider};
use lemmata::ui::clean;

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
            objective,
            constraints,
        } => {
            let opts = climb::InitOptions {
                split_dir,
                schema,
                out,
                candidates,
                force,
                gpu_hourly_usd,
                objective,
                constraints,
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
            allow_leakage,
            on,
            max_parallel,
            pack,
            prune_after_epoch,
            prune_margin,
        } => {
            let remote = match on.provider {
                None => None,
                Some(ProviderName::Aws) => {
                    let aws = AwsProvider::open(on.aws.options())?;
                    Some(climb::Remote {
                        budget: aws.budget().clone(),
                        provider: Box::new(aws),
                        dispatch: DispatchOpts {
                            pack,
                            max_parallel: max_parallel as usize,
                            spot: on.on_demand.then_some(false),
                            keep_warm: on.keep_warm,
                            ..DispatchOpts::default()
                        },
                        prune: prune_after_epoch.map(|after_epoch| climb::Prune {
                            after_epoch,
                            margin: prune_margin,
                        }),
                        on: *on,
                    })
                }
            };
            let opts = climb::RunOptions {
                plan,
                budget_usd,
                max_hours,
                resume,
                cpu,
                smoke_test,
                gpu_hourly_usd,
                allow_leakage,
                remote,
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
            html_out,
            html_examples,
        } => {
            super::keep_inputs(
                &[("--html-out", html_out.as_deref())],
                &[
                    ("--ledger", Some(ledger.as_path())),
                    ("--plan", Some(plan.as_path())),
                ],
            )?;
            use lemmata::engine::climb_html::{ClimbBoardHtmlOptions, render_board_html};
            use lemmata::engine::ledger as l;
            let all = l::read(&ledger)?;
            let spend = l::training_spend(&all);
            let loaded_plan = std::fs::read_to_string(&plan)
                .ok()
                .and_then(|text| serde_json::from_str::<climb::ClimbPlan>(&text).ok());
            let (objective, constraints) = loaded_plan
                .as_ref()
                .map(|p| (p.objective, p.constraints.clone()))
                .unwrap_or_default();
            let sort = sort.unwrap_or(objective);
            let records = l::board_rows(all.clone(), sort, &constraints, pareto);
            let files = l::val_files(&records);
            if files > 1 {
                eprintln!(
                    "⚠️  These runs were scored on {files} different val files (`split_sha256` in the ledger), so compare only runs of the same one"
                );
            }
            let slice_by = slice_by
                .map(|by| by.parse::<lemmata::engine::SliceBy>())
                .transpose()
                .map_err(|e| anyhow::anyhow!(e))?;
            let slices = slice_by
                .as_ref()
                .filter(|_| format == ExperimentFormat::Json || html_out.is_some())
                .map(|by| climb::champion_slices(&plan, by))
                .transpose()?;
            if let Some(path) = &html_out {
                let html = render_board_html(&ClimbBoardHtmlOptions {
                    all_records: &all,
                    board_rows: &records,
                    sort,
                    constraints: &constraints,
                    pareto_only: pareto,
                    ledger_path: &ledger,
                    plan_path: Some(&plan),
                    plan: loaded_plan.as_ref(),
                    champion_slices: slices.as_ref(),
                    include_examples: html_examples,
                });
                super::ensure_parent_dir(path)?;
                lemmata::engine::cache::write_output(path, html)?;
                eprintln!("Wrote HTML board to {}", path.display());
            }
            match (format, slice_by) {
                (ExperimentFormat::Json, None) => {
                    println!("{}", serde_json::to_string_pretty(&records)?)
                }
                (ExperimentFormat::Json, Some(_)) => {
                    let board = serde_json::json!({"runs": records, "champion_slices": slices});
                    println!("{}", serde_json::to_string_pretty(&board)?);
                }
                (_, by) => {
                    match format {
                        ExperimentFormat::Md => {
                            print!("{}\n{spend}\n", l::board_markdown(&records, sort))
                        }
                        _ => println!("{}\n{spend}", l::board_table(&records, sort)),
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
            let d = climb::diff(&plan, &run_a, &run_b)?;
            match format {
                ExperimentFormat::Json => println!("{}", serde_json::to_string_pretty(&d)?),
                ExperimentFormat::Md => {
                    print!("{}", PairedExperimentRunner::format_markdown(&d.diff))
                }
                ExperimentFormat::Table => {
                    print!("{}", PairedExperimentRunner::format_table(&d.diff))
                }
            }
            if format != ExperimentFormat::Json && !d.newly_fixed.is_empty() {
                println!("\n✅ Newly right with {run_b} (wrong with {run_a}):");
                for c in &d.newly_fixed {
                    let line = format!(
                        "{} {}: {} (was {}) {}",
                        c.item_id, c.question_id, c.truth, c.candidate_pred, c.snippet
                    );
                    println!("  {}", clean(&line));
                }
            }
            if format != ExperimentFormat::Json && !d.confident_errors.is_empty() {
                println!("\n❌ The surest mistakes of {run_b}:");
                for e in &d.confident_errors {
                    let line = format!(
                        "{} {}: {} at {:.0}%, but it is {}",
                        e.item_id,
                        e.question_id,
                        e.predicted,
                        e.confidence * 100.0,
                        e.gold
                    );
                    println!("  {}", clean(&line));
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
            // The best of many on val is partly lucky there. Its test score is not, and says so.
            let trials = rec.search_trials_count.unwrap_or_default();
            match format {
                ExperimentFormat::Json => {
                    #[derive(serde::Serialize)]
                    struct Final<'a> {
                        #[serde(flatten)]
                        report: &'a PairedExperimentReport,
                        search_trials_count: usize,
                    }
                    let out = Final {
                        report: &report,
                        search_trials_count: trials,
                    };
                    println!("{}", serde_json::to_string_pretty(&out)?)
                }
                ExperimentFormat::Md => {
                    print!("{}", PairedExperimentRunner::format_markdown(&report))
                }
                ExperimentFormat::Table => {
                    print!("{}", PairedExperimentRunner::format_table(&report))
                }
            }
            if format != ExperimentFormat::Json {
                println!(
                    "\n{trials} run{} compared on val before this test.",
                    if trials == 1 { " was" } else { "s were" }
                );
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
