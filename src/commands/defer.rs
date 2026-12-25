//! `lemmata defer`.

use anyhow::{Context, Result, bail};
use comfy_table::{Cell, Color, Table};

use lemmata::cli::{DeferArgs, DeferCommands, OutputFormat};
use lemmata::datasource::trajectory::prepare_file_items;
use lemmata::datasource::{DataSource, FileSource};
use lemmata::engine::ledger::{LedgerRecord, Rates, record_run};
use lemmata::engine::{CascadeConfig, CascadeRouter, LayaClassifier, model_provenance_id};
use lemmata::ui::clean;
use lemmata::{load_questions_from_file, resolve_data_source};

use super::{
    guard_fit, keep_inputs, load_questions_or_inline, log_status, model_name, scored_on,
    scoring_model, use_probe, write_json_file,
};

fn handle_defer_fit(args: lemmata::cli::DeferFitArgs) -> Result<()> {
    let inputs = [
        ("--val-data", Some(&*args.val_data)),
        ("--schema", Some(&*args.schema)),
        ("--probe", args.probe.as_deref()),
        ("--ensemble", args.ensemble.as_deref()),
    ];
    keep_inputs(
        &[("--export-policy", args.export_policy.as_deref())],
        &inputs,
    )?;
    let (specs, config) = scoring_model(
        &args.checkpoint,
        args.adapter.as_deref(),
        args.ensemble.as_deref(),
    )?;
    let questions = load_questions_from_file(&args.schema)?;
    let items = prepare_file_items(
        &args.val_data,
        FileSource::new(&args.val_data).read_items_for(&questions)?,
    )?;
    guard_fit(
        &specs,
        &args.val_data,
        &items,
        "the policy would keep items that it gets wrong",
        args.allow_leakage,
    )?;
    let mut config = config;
    use_probe(&mut config, args.probe.as_deref())?;
    let classifier = LayaClassifier::new(config);
    log_status(
        args.json,
        format!(
            "📈 Fitting a deferral threshold on {} items (target {:.1}% accuracy at {:.0}% confidence)...",
            items.len(),
            args.target_accuracy * 100.0,
            args.confidence * 100.0
        ),
    );
    let fit = CascadeRouter::fit(
        &items,
        &questions,
        &classifier,
        args.target_accuracy,
        args.confidence,
        args.system2_cost,
    )?;

    if let (Some(path), Some(policy)) = (&args.export_policy, &fit.policy) {
        write_json_file(path, policy)?;
        log_status(
            args.json,
            format!("💾 Policy written to: {}", path.display()),
        );
    }

    if args.json {
        println!("{}", serde_json::to_string_pretty(&fit)?);
    } else {
        let mut table = Table::new();
        table.set_header(vec![
            Cell::new("Risk τ").fg(Color::Cyan),
            Cell::new("Kept").fg(Color::White),
            Cell::new("Coverage").fg(Color::Green),
            Cell::new("Kept Accuracy").fg(Color::White),
            Cell::new("Lower Bound").fg(Color::Yellow),
            Cell::new("Cost / 1k").fg(Color::Blue),
            Cell::new("Status").fg(Color::Green),
        ]);
        let chosen = fit.policy.as_ref().map(|p| p.threshold);
        for p in &fit.points {
            let status = if chosen == Some(p.threshold) {
                "⭐ Chosen"
            } else if p.certified {
                "✅ Reaches target"
            } else {
                ""
            };
            table.add_row(vec![
                Cell::new(format!("{:.3}", p.threshold)),
                Cell::new(p.kept),
                Cell::new(format!("{:.1}%", p.coverage * 100.0)),
                Cell::new(
                    p.kept_accuracy
                        .map_or("N/A".into(), |a| format!("{:.1}%", a * 100.0)),
                ),
                Cell::new(format!("{:.1}%", p.accuracy_lower_bound * 100.0)),
                Cell::new(format!("${:.2}", p.deferral_cost_per_1000)),
                Cell::new(status),
            ]);
        }
        let groups = fit
            .labelled_groups
            .map_or(String::new(), |g| format!(" ({g} groups)"));
        println!(
            "\n⚖️  Deferral thresholds on {} labelled items{groups}:\n{table}",
            fit.labelled_items
        );
        if let Some(p) = &fit.policy {
            println!(
                "\nChosen τ = {:.3}: System 1 keeps {:.1}% of items. With {:.0}% confidence, their accuracy is at least {:.1}%. {:.1}% go to System 2.",
                p.threshold,
                p.coverage * 100.0,
                p.confidence * 100.0,
                p.accuracy_lower_bound * 100.0,
                (1.0 - p.coverage) * 100.0
            );
        }
        if fit.abstain_rate > 0.0 {
            let deferred = fit.policy.as_ref().map(|p| p.deferral_rate * 100.0);
            println!(
                "The model abstained on {:.1}% of the items{}.",
                fit.abstain_rate * 100.0,
                deferred.map_or(String::new(), |d| format!(
                    ", and the threshold defers {d:.1}%"
                ))
            );
        }
    }
    let rates = Rates {
        gpu_hourly_usd: args.ledger.gpu_hourly_usd,
        system2_cost_per_call_usd: args.system2_cost,
        ..Rates::default()
    };
    let spec_str = match &args.ensemble {
        Some(file) => file.display().to_string(),
        None => match specs.first() {
            Some(spec) => spec.as_arg(&args.checkpoint, args.adapter.as_deref()),
            // A Python worker runs the model.
            None => args.checkpoint.trim().to_string(),
        },
    };
    if let Some(rec) = LedgerRecord::from_defer(&fit, &spec_str, &rates) {
        record_run(&args.ledger, &scored_on(rec, &args.val_data)?);
    }
    if fit.policy.is_none() {
        let (groups, unit) = match fit.labelled_groups {
            Some(g) => (format!(" ({g} groups)"), "group"),
            None => (String::new(), "item"),
        };
        bail!(
            "No threshold reaches {:.1}% accuracy at {:.0}% confidence on {} labelled items{groups}. Even with every kept {unit} correct, that needs at least {} kept {unit}s. Add labelled data, or lower --target-accuracy or --confidence.",
            args.target_accuracy * 100.0,
            args.confidence * 100.0,
            fit.labelled_items,
            fit.min_items_needed
        );
    }
    Ok(())
}

pub fn handle_defer(args: DeferArgs) -> Result<()> {
    match args.action {
        DeferCommands::Fit(fit_args) => handle_defer_fit(fit_args)?,
        DeferCommands::Run(run_args) => {
            let (_, config) = scoring_model(
                &run_args.checkpoint,
                run_args.adapter.as_deref(),
                run_args.ensemble.as_deref(),
            )?;
            let name = model_name(&config);
            let risk_threshold = match (&run_args.policy, run_args.risk_threshold) {
                (Some(path), _) => {
                    let cannot_read = || format!("Cannot read the policy {}", path.display());
                    let file = std::fs::File::open(path).with_context(cannot_read)?;
                    let policy: lemmata::engine::DeferPolicy =
                        serde_json::from_reader(file).with_context(cannot_read)?;
                    let fitted_for = &policy.checkpoint;
                    // Lemmata 0.1.6 named only the repo of the base, also for an adapter.
                    let (is_same, name) = match (&config.ensemble, &config.worker) {
                        (Some(pool), _) => (pool.is_recorded_as(fitted_for), name),
                        (_, Some(_)) => (*fitted_for == name, name),
                        _ => {
                            let spec = config.model_spec();
                            let is_same = fitted_for == config.checkpoint.repo_id()
                                || spec.is_recorded_as(fitted_for)?;
                            (is_same, model_provenance_id(&spec)?)
                        }
                    };
                    if !is_same {
                        eprintln!(
                            "⚠️  The policy was fitted for {fitted_for}, not {name}. Its accuracy bound does not carry over."
                        );
                    }
                    policy.threshold
                }
                (None, Some(t)) => t,
                (None, None) => bail!(
                    "Pass --policy (from `lemmata defer fit --export-policy`) or --risk-threshold."
                ),
            };
            let questions =
                load_questions_or_inline(run_args.schema.as_deref(), "Department triage")?;
            let items = resolve_data_source(
                std::path::Path::new("data"),
                run_args.file.as_deref(),
                false,
                run_args.text.as_deref(),
            )?
            .read_items_for(&questions)?;
            if items.is_empty() {
                bail!("No items found to route");
            }

            let mut config = config;
            use_probe(&mut config, run_args.probe.as_deref())?;
            let classifier = LayaClassifier::new(config);
            let router = CascadeRouter::new(CascadeConfig {
                risk_threshold,
                system2_cost_per_call: run_args.system2_cost,
            });
            let batch = classifier.classify_batch(&items, &questions)?;
            let decisions: Vec<_> = items
                .iter()
                .zip(batch)
                .map(|(item, (_, res))| router.route_with_result(item, res))
                .collect();

            if run_args.json || matches!(run_args.format, OutputFormat::Json | OutputFormat::Pretty)
            {
                println!("{}", serde_json::to_string_pretty(&decisions)?);
            } else {
                match run_args.format {
                    OutputFormat::Jsonl => {
                        for dec in &decisions {
                            println!("{}", serde_json::to_string(dec)?);
                        }
                    }
                    OutputFormat::Csv => {
                        let mut wtr = csv::Writer::from_writer(std::io::stdout());
                        wtr.write_record(["item_id", "tier", "risk", "cost_usd"])?;
                        for dec in &decisions {
                            wtr.write_record([
                                dec.item_id.as_str(),
                                dec.badge(),
                                &format!("{:.4}", dec.risk),
                                &format!("{:.4}", dec.cost_usd),
                            ])?;
                        }
                        wtr.flush()?;
                    }
                    OutputFormat::Compact => {
                        for dec in &decisions {
                            println!(
                                "{} => {} (risk={:.3}, cost=${:.4})",
                                clean(&dec.item_id),
                                dec.badge(),
                                dec.risk,
                                dec.cost_usd
                            );
                        }
                    }
                    _ => {
                        let mut table = Table::new();
                        table.set_header(vec![
                            Cell::new("Item ID").fg(Color::Cyan),
                            Cell::new("Decision").fg(Color::Green),
                            Cell::new("Risk").fg(Color::Yellow),
                            Cell::new("Cost ($)").fg(Color::Magenta),
                        ]);
                        for dec in &decisions {
                            table.add_row(vec![
                                Cell::new(clean(&dec.item_id)),
                                Cell::new(dec.badge()),
                                Cell::new(format!("{:.4}", dec.risk)),
                                Cell::new(format!("${:.4}", dec.cost_usd)),
                            ]);
                        }
                        println!("{table}");
                        println!("Risk threshold τ = {risk_threshold:.3}");
                    }
                }
            }
            // On stderr, so that a file with the decisions holds nothing else.
            let sum = CascadeRouter::summarize(&decisions, &items, &questions, &classifier)?;
            let [kept, deferred] = [sum.coverage, sum.deferral_rate].map(|share| share * 100.0);
            let abstained = sum.abstain_rate.map_or(String::new(), |share| {
                format!(" The model abstained on {:.1}%.", share * 100.0)
            });
            eprintln!(
                "System 1 keeps {kept:.1}% of the items.{abstained} The threshold defers {deferred:.1}%."
            );
            if let Some(accuracy) = sum.kept_accuracy {
                eprintln!(
                    "Accuracy of the kept items with a label: {:.1}%",
                    accuracy * 100.0
                );
            }
        }
    }
    Ok(())
}
