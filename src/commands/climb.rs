//! `lemmata climb`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{Result, bail};

use lemmata::cli::{ExperimentFormat, ProviderName};
use lemmata::engine::ledger::{LedgerRecord, Metric};
use lemmata::engine::{PairedExperimentReport, PairedExperimentRunner};
use lemmata::provider::{DispatchOpts, aws::AwsProvider};
use lemmata::ui::clean;
use lemmata::ui::term::{self, ColorMode, Column, Table};

use super::finetune::exit_interrupted;

fn parse_data_variant(raw: &str) -> Result<(String, PathBuf)> {
    let Some((name, path)) = raw.split_once('=') else {
        bail!(
            "--data-variant expects NAME=PATH (e.g. cleaned=data/train_cleaned.jsonl), got `{raw}`"
        );
    };
    let (name, path) = (name.trim(), path.trim());
    if name.is_empty() || path.is_empty() {
        bail!("--data-variant expects non-empty NAME=PATH, got `{raw}`");
    }
    if !lemmata::engine::climb::is_safe_id(name) {
        bail!(
            "--data-variant name `{name}` may use only letters, digits, `_`, `.`, and `-` (and may not start with `.` or contain `..`)"
        );
    }
    Ok((name.to_string(), PathBuf::from(path)))
}

fn short_run_label(r: &LedgerRecord) -> String {
    if let Some(id) = r.config["candidate"]["id"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return id.to_string();
    }
    if let Some((prefix, suffix)) = r.run_id.rsplit_once('_')
        && !prefix.is_empty()
        && suffix.len() == 12
        && suffix.chars().all(|c| c.is_ascii_hexdigit())
    {
        return prefix.to_string();
    }
    r.run_id.clone()
}

fn board_extra_sections(records: &[LedgerRecord], sort: Metric, markdown: bool) -> String {
    let color = ColorMode::for_stdout();
    let mut out = String::new();

    // 1. Frozen-embedding probe screening summary
    let probes: Vec<&LedgerRecord> = records
        .iter()
        .filter(|r| r.kind == "probe" && r.split_eval == "val")
        .collect();
    if !probes.is_empty() {
        let best_ft = records
            .iter()
            .find(|r| r.kind == "finetune" && r.split_eval == "val" && r.breaks.is_empty());
        let has_var = probes
            .iter()
            .any(|r| r.config["data_variant"].as_str().is_some());
        if markdown {
            out += "\n**Probe screening (frozen embeddings)**\n\n";
            if has_var {
                out += "| Run | Variant | Accuracy | Macro-F1 | ECE | p95 ms |\n| --- | --- | --- | --- | --- | --- |\n";
            } else {
                out += "| Run | Accuracy | Macro-F1 | ECE | p95 ms |\n| --- | --- | --- | --- | --- |\n";
            }
            for r in &probes {
                let mut cells = vec![clean(&short_run_label(r))];
                if has_var {
                    cells.push(clean(r.config["data_variant"].as_str().unwrap_or("-")));
                }
                cells.extend([
                    term::fmt_pct_opt(Metric::Accuracy.of(r)),
                    term::fmt_score_opt(Metric::MacroF1.of(r)),
                    term::fmt_score_opt(Metric::Ece.of(r)),
                    Metric::P95Ms
                        .of(r)
                        .map_or_else(|| "-".into(), |v| format!("{v:.1}")),
                ]);
                out += &format!("| {} |\n", cells.join(" | "));
            }
        } else {
            out += "\nProbe screening (frozen embeddings, $0 GPU spend)\n";
            let mut cols = vec![Column::left("Probe").truncate_middle()];
            if has_var {
                cols.push(Column::left("Variant"));
            }
            cols.extend([
                Column::right("Acc"),
                Column::right("F1"),
                Column::right("ECE"),
                Column::right("p95 ms"),
            ]);
            let mut tbl = Table::new(cols);
            for r in &probes {
                let mut cells = vec![short_run_label(r)];
                if has_var {
                    cells.push(r.config["data_variant"].as_str().unwrap_or("-").to_string());
                }
                cells.extend([
                    term::fmt_pct_opt(Metric::Accuracy.of(r)),
                    term::fmt_score_opt(Metric::MacroF1.of(r)),
                    term::fmt_score_opt(Metric::Ece.of(r)),
                    Metric::P95Ms
                        .of(r)
                        .map_or_else(|| "-".into(), |v| format!("{v:.1}")),
                ]);
                tbl.row(cells);
            }
            out += &tbl.render(color);
            let best_probe = probes
                .iter()
                .copied()
                .find(|r| r.breaks.is_empty())
                .unwrap_or(probes[0]);
            if let (Some(p_acc), Some(ft)) = (
                Metric::Accuracy.of(best_probe).filter(|v| v.is_finite()),
                best_ft,
            ) && let Some(ft_acc) = Metric::Accuracy.of(ft).filter(|v| v.is_finite())
            {
                let gap = (ft_acc - p_acc) * 100.0;
                out += &format!(
                    "\n  Best probe {} vs best fine-tune {}: {:+.1} pts.\n",
                    clean(&short_run_label(best_probe)),
                    clean(&short_run_label(ft)),
                    -gap
                );
            } else {
                out.push('\n');
            }
        }
    }

    // 2. Named data variants summary
    let mut by_variant: BTreeMap<&str, Vec<&LedgerRecord>> = BTreeMap::new();
    for r in records
        .iter()
        .filter(|r| r.split_eval == "val" && !r.kind.starts_with("climb_"))
    {
        if let Some(v) = r.config["data_variant"].as_str().filter(|s| !s.is_empty()) {
            by_variant.entry(v).or_default().push(r);
        }
    }
    if !by_variant.is_empty() {
        let mut groups: Vec<(&str, &LedgerRecord, usize)> = by_variant
            .into_iter()
            .filter_map(|(v, runs)| {
                let best = runs
                    .iter()
                    .copied()
                    .find(|r| r.breaks.is_empty())
                    .or_else(|| runs.first().copied())?;
                Some((v, best, runs.len()))
            })
            .collect();
        groups.sort_by(|a, b| {
            let gain = |v: f64| if sort.higher_is_better() { v } else { -v };
            let ga = sort
                .of(a.1)
                .filter(|v| v.is_finite())
                .map_or(f64::NEG_INFINITY, gain);
            let gb = sort
                .of(b.1)
                .filter(|v| v.is_finite())
                .map_or(f64::NEG_INFINITY, gain);
            gb.total_cmp(&ga).then_with(|| a.0.cmp(b.0))
        });
        if markdown {
            out += "\n**Data variants (shared val/cal/test)**\n\n";
            out += "| Variant | Best run | Runs | Accuracy | Macro-F1 | NLL | ECE |\n| --- | --- | --- | --- | --- | --- | --- |\n";
            for (v, best, n) in &groups {
                out += &format!(
                    "| {} | {} | {n} | {} | {} | {} | {} |\n",
                    clean(v),
                    clean(&short_run_label(best)),
                    term::fmt_pct_opt(Metric::Accuracy.of(best)),
                    term::fmt_score_opt(Metric::MacroF1.of(best)),
                    term::fmt_score_opt(Metric::Nll.of(best)),
                    term::fmt_score_opt(Metric::Ece.of(best)),
                );
            }
        } else {
            out += "\nData variants (shared val/cal/test)\n";
            let mut tbl = Table::new([
                Column::left("Variant"),
                Column::left("Best run").truncate_middle(),
                Column::right("Runs"),
                Column::right("Acc"),
                Column::right("F1"),
                Column::right("NLL"),
                Column::right("ECE"),
            ]);
            for (v, best, n) in &groups {
                tbl.row([
                    (*v).to_string(),
                    short_run_label(best),
                    n.to_string(),
                    term::fmt_pct_opt(Metric::Accuracy.of(best)),
                    term::fmt_score_opt(Metric::MacroF1.of(best)),
                    term::fmt_score_opt(Metric::Nll.of(best)),
                    term::fmt_score_opt(Metric::Ece.of(best)),
                ]);
            }
            out += &tbl.render(color);
            out.push('\n');
        }
    }

    // 3. Learning curve summary (2+ distinct training row counts within the same data variant,
    //    including `""` for runs without a named data_variant). Never blend single-point runs
    //    from distinct data variants into a fake learning curve.
    type LcMap<'a> = BTreeMap<u64, (&'a LedgerRecord, Option<f64>)>;
    let mut lc_by_variant: BTreeMap<&str, LcMap<'_>> = BTreeMap::new();
    for r in records
        .iter()
        .filter(|r| r.split_eval == "val" && matches!(r.kind.as_str(), "finetune" | "probe"))
    {
        let Some(rows) = r.config["train_rows"].as_u64().filter(|&n| n > 0) else {
            continue;
        };
        let frac = r.config["train_fraction"]
            .as_f64()
            .filter(|v| v.is_finite() && *v > 0.0)
            .or_else(|| {
                let src = r.config["source_train_rows"].as_u64().filter(|&n| n > 0)?;
                Some(rows as f64 / src as f64)
            });
        let acc = Metric::Accuracy
            .of(r)
            .filter(|v| v.is_finite())
            .unwrap_or(f64::NEG_INFINITY);
        let variant = r.config["data_variant"].as_str().unwrap_or("");
        lc_by_variant
            .entry(variant)
            .or_default()
            .entry(rows)
            .and_modify(|prev| {
                let prev_acc = Metric::Accuracy
                    .of(prev.0)
                    .filter(|v| v.is_finite())
                    .unwrap_or(f64::NEG_INFINITY);
                if acc > prev_acc {
                    *prev = (r, frac);
                }
            })
            .or_insert((r, frac));
    }
    let lc_groups: Vec<(&str, LcMap<'_>)> = lc_by_variant
        .into_iter()
        .filter(|(_, m)| m.len() >= 2)
        .collect();
    let share_label = |frac: Option<f64>| match frac {
        Some(f) => format!("{:.0}%", (f * 100.0).round()),
        None => "-".to_string(),
    };
    for (variant, lc_points) in &lc_groups {
        let heading = if variant.is_empty() {
            "Learning curve".to_string()
        } else {
            format!("Learning curve ({})", clean(variant))
        };
        if markdown {
            out += &format!("\n**{heading}**\n\n");
            out += "| Share | Rows | Run | Accuracy | Macro-F1 | NLL |\n| --- | --- | --- | --- | --- | --- |\n";
            for (rows, (r, frac)) in lc_points {
                out += &format!(
                    "| {} | {rows} | {} | {} | {} | {} |\n",
                    share_label(*frac),
                    clean(&short_run_label(r)),
                    term::fmt_pct_opt(Metric::Accuracy.of(r)),
                    term::fmt_score_opt(Metric::MacroF1.of(r)),
                    term::fmt_score_opt(Metric::Nll.of(r)),
                );
            }
        } else {
            out += &format!("\n{heading}\n");
            let mut tbl = Table::new([
                Column::right("Share"),
                Column::right("Rows"),
                Column::left("Run").truncate_middle(),
                Column::right("Acc"),
                Column::right("F1"),
                Column::right("NLL"),
            ]);
            for (rows, (r, frac)) in lc_points {
                tbl.row([
                    share_label(*frac),
                    rows.to_string(),
                    short_run_label(r),
                    term::fmt_pct_opt(Metric::Accuracy.of(r)),
                    term::fmt_score_opt(Metric::MacroF1.of(r)),
                    term::fmt_score_opt(Metric::Nll.of(r)),
                ]);
            }
            out += &tbl.render(color);
            out.push('\n');
        }
    }

    out
}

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
            probe,
            data_variants,
            learning_curve,
        } => {
            let parsed_variants = data_variants
                .iter()
                .map(|raw| parse_data_variant(raw))
                .collect::<Result<Vec<_>>>()?;
            let opts = climb::InitOptions {
                split_dir,
                schema,
                out,
                candidates,
                force,
                gpu_hourly_usd,
                objective,
                constraints,
                probe,
                data_variants: parsed_variants,
                learning_curve,
            };
            let color = ColorMode::for_stdout();
            println!("{}", climb::init(&opts)?);
            println!(
                "\n{}",
                term::render_next(
                    &[format!(
                        "lemmata climb run --plan {} --budget-usd 10",
                        opts.out.display()
                    )],
                    color
                )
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
            learning_curve,
            progress,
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
            let loaded_paths = std::fs::read_to_string(&plan)
                .ok()
                .and_then(|t| serde_json::from_str::<climb::ClimbPlan>(&t).ok());
            let ledger_path = loaded_paths
                .as_ref()
                .map(|p| term::shell_path(&p.ledger))
                .unwrap_or_else(|| term::shell_quote(lemmata::engine::ledger::LEDGER_FILE));
            let test_path = loaded_paths
                .as_ref()
                .map(|p| term::shell_path(&p.split_dir.join("test.jsonl")))
                .unwrap_or_else(|| "splits/test.jsonl".to_string());
            let plan_passed = std::env::args_os()
                .any(|a| a == "--plan" || a.to_string_lossy().starts_with("--plan="));
            let plan_flag = if plan_passed || plan != std::path::Path::new("climb.json") {
                format!(" --plan {}", term::shell_path(&plan))
            } else {
                String::new()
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
                learning_curve,
                remote,
            };
            let color = ColorMode::for_stdout();
            match climb::run_with_progress(&opts, progress)? {
                climb::ClimbOutcome::Done => {
                    println!(
                        "\n{}\n\n{}",
                        term::pass("Every stage ran.", color),
                        term::render_next(
                            &[
                                format!(
                                    "lemmata climb board --ledger {ledger_path}{plan_flag} --pareto --html-out runs/climb_board.html"
                                ),
                                format!("lemmata climb finalize --test {test_path}{plan_flag}"),
                            ],
                            color
                        )
                    );
                }
                climb::ClimbOutcome::Stopped(why) => {
                    println!(
                        "\n{}",
                        term::warn(
                            &format!("{why} Raise the cap and run again with --resume to go on."),
                            color
                        )
                    );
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
            json,
            slice_by,
            plan,
            html_out,
            html_examples,
        } => {
            let format = if json { ExperimentFormat::Json } else { format };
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
                    "{}",
                    term::warn(
                        &format!(
                            "These runs were scored on {files} different val files (`split_sha256` in the ledger), so compare only runs of the same one"
                        ),
                        ColorMode::for_stderr()
                    )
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
                    let extra =
                        board_extra_sections(&records, sort, format == ExperimentFormat::Md);
                    match format {
                        ExperimentFormat::Md => {
                            print!("{}\n{spend}\n{extra}", l::board_markdown(&records, sort))
                        }
                        _ => print!("{}\n{spend}\n{extra}", l::board_table(&records, sort)),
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
            let color = ColorMode::for_stdout();
            if format != ExperimentFormat::Json && !d.newly_fixed.is_empty() {
                println!(
                    "\n{}",
                    term::pass(
                        &format!("Newly right with {run_b} (wrong with {run_a}):"),
                        color
                    )
                );
                for c in &d.newly_fixed {
                    let line = format!(
                        "{} {}: {} (was {}) {}",
                        c.item_id, c.question_id, c.truth, c.candidate_pred, c.snippet
                    );
                    println!("  {}", clean(&line));
                }
            }
            if format != ExperimentFormat::Json && !d.confident_errors.is_empty() {
                println!(
                    "\n{}",
                    term::fail(&format!("The surest mistakes of {run_b}:"), color)
                );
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
            json,
        } => {
            let format = if json { ExperimentFormat::Json } else { format };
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
                "{}",
                term::pass(
                    &format!(
                        "Recorded {} for {} on {}: the test split is spent for this run",
                        rec.run_id,
                        rec.parent_run_id.as_deref().unwrap_or_default(),
                        test.display()
                    ),
                    ColorMode::for_stderr()
                )
            );
        }
    }
    Ok(())
}
