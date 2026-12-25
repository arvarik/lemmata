//! `lemmata defer`.

use anyhow::{Context, Result, bail};

use lemmata::cli::{DeferArgs, DeferCommands, OutputFormat};
use lemmata::datasource::trajectory::prepare_file_items;
use lemmata::datasource::{DataSource, FileSource};
use lemmata::engine::cascade::{DeferHtmlContext, render_defer_html};
use lemmata::engine::ledger::{LedgerRecord, Rates, record_run};
use lemmata::engine::{
    CascadeConfig, CascadeRouter, LayaClassifier, file_sha256_hex, model_provenance_id,
};
use lemmata::ui::clean;
use lemmata::ui::term::{self, Cell, Column, Report, Table, Verdict};
use lemmata::{load_questions_from_file, resolve_data_source};

use super::{
    ensure_parent_dir, guard_fit, keep_inputs, load_questions_or_inline, model_name, scored_on,
    scoring_model, use_probe, write_json_file, write_output,
};

fn handle_defer_fit(args: lemmata::cli::DeferFitArgs) -> Result<()> {
    let inputs = [
        ("--val-data", Some(&*args.val_data)),
        ("--schema", Some(&*args.schema)),
        ("--probe", args.probe.as_deref()),
        ("--ensemble", args.ensemble.as_deref()),
    ];
    keep_inputs(
        &[
            ("--export-policy", args.export_policy.as_deref()),
            ("--html-out", args.html_out.as_deref()),
        ],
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
    let (fit, deferred_examples) = CascadeRouter::fit_with_examples(
        &items,
        &questions,
        &classifier,
        args.target_accuracy,
        args.confidence,
        args.system2_cost,
        args.html_out.is_some() && args.html_examples,
    )?;

    if let (Some(path), Some(policy)) = (&args.export_policy, &fit.policy) {
        write_json_file(path, policy)?;
    }

    if let Some(html_path) = &args.html_out {
        let checkpoint = fit
            .policy
            .as_ref()
            .map(|p| p.checkpoint.clone())
            .unwrap_or_else(|| model_name(classifier.config()));
        let rerun_cmd =
            (!args.html_examples).then(|| defer_rerun_with_examples_cmd(&args, html_path));
        let next_cmd = defer_next_cmd(&args, &fit);
        let ctx = DeferHtmlContext {
            checkpoint,
            questions: questions.keys().cloned().collect(),
            val_data: args.val_data.display().to_string(),
            val_data_sha256: file_sha256_hex(&args.val_data).ok(),
            target_accuracy: args.target_accuracy,
            confidence: args.confidence,
            system2_cost: args.system2_cost,
            include_examples: args.html_examples,
            deferred_examples,
            rerun_cmd,
            next_cmd: Some(next_cmd),
        };
        let html = render_defer_html(&fit, &ctx);
        ensure_parent_dir(html_path)?;
        write_output(html_path, html)?;
    }

    if args.json {
        println!("{}", serde_json::to_string_pretty(&fit)?);
    } else {
        let chosen = fit.policy.as_ref().map(|p| p.threshold);
        let mut table = Table::new([
            Column::left("Risk limit"),
            Column::right("Kept"),
            Column::right("Coverage"),
            Column::right("Accuracy"),
            Column::right("Bound"),
            Column::right("S2 $/1k"),
            Column::left("Status"),
        ]);
        for p in &fit.points {
            let is_chosen = chosen == Some(p.threshold);
            let risk = if is_chosen {
                format!("{:.3} *", p.threshold)
            } else {
                format!("{:.3}", p.threshold)
            };
            let status = if is_chosen {
                Cell::status(Verdict::Pass, "chosen")
            } else if p.certified {
                Cell::status(Verdict::Pass, "pass")
            } else {
                Cell::text(term::DASH)
            };
            table.row([
                Cell::text(risk),
                Cell::text(format!("{}/{}", p.kept, fit.labelled_items)),
                Cell::text(term::fmt_pct(p.coverage)),
                Cell::text(term::fmt_pct_opt(p.kept_accuracy)),
                Cell::text(term::fmt_pct(p.accuracy_lower_bound)),
                Cell::text(term::fmt_cost_usd(p.deferral_cost_per_1000)),
                status,
            ]);
        }

        let mut rep = if let Some(p) = &fit.policy {
            Report::verdict(
                Verdict::Pass,
                "CERTIFIED",
                format!(
                    "Answer {} of items alone ({} bound >= {}).",
                    term::fmt_pct(p.coverage),
                    term::fmt_pct(p.accuracy_lower_bound),
                    term::fmt_pct(args.target_accuracy)
                ),
            )
        } else {
            Report::verdict(
                Verdict::Fail,
                "NOT CERTIFIED",
                format!(
                    "No threshold reaches {} accuracy at {:.0} % confidence.",
                    term::fmt_pct(args.target_accuracy),
                    args.confidence * 100.0
                ),
            )
        };
        rep = rep.table(table);

        let groups = fit
            .labelled_groups
            .map_or(String::new(), |g| format!(", {g} groups"));
        rep = rep.note(format!(
            "Fitted on {} ({} items{groups}) at {:.0} % confidence.",
            args.val_data.display(),
            term::fmt_count(fit.labelled_items as u64),
            args.confidence * 100.0
        ));
        if let (Some(path), Some(_)) = (&args.export_policy, &fit.policy) {
            rep = rep.note(format!("Policy written: {}.", path.display()));
        }
        if let Some(html_path) = &args.html_out {
            rep = rep.note(format!("Report written: {}.", html_path.display()));
        }
        if fit.abstain_rate > 0.0 {
            let deferred = fit.policy.as_ref().map(|p| term::fmt_pct(p.deferral_rate));
            rep = rep.note(format!(
                "Abstained on {} of items{}.",
                term::fmt_pct(fit.abstain_rate),
                deferred.map_or(String::new(), |d| format!(", threshold defers {d}"))
            ));
        }

        rep = rep.next_cmd(defer_next_cmd(&args, &fit));
        if fit.policy.is_some() {
            let model = defer_model_flags(&args);
            rep = rep.next_cmd(format!(
                "lemmata serve {model} --schema {} --port 8080",
                shell_arg(&args.schema.display().to_string())
            ));
        }
        rep.print()?;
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
                        lemmata::ui::warn(&format!(
                            "The policy was fitted for {fitted_for}, not {name}. Its accuracy bound does not carry over."
                        ));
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
                        let mut table = Table::new([
                            Column::left("Item"),
                            Column::left("Decision"),
                            Column::right("Risk"),
                            Column::right("Cost"),
                        ]);
                        for dec in &decisions {
                            let badge_cell = if dec.abstained
                                || dec.tier == lemmata::engine::SystemTier::System2Deliberative
                            {
                                Cell::warn(dec.badge())
                            } else {
                                Cell::pass(dec.badge())
                            };
                            table.row([
                                Cell::text(clean(&dec.item_id)),
                                badge_cell,
                                Cell::text(term::fmt_score(dec.risk)),
                                Cell::text(term::fmt_cost_usd(dec.cost_usd)),
                            ]);
                        }
                        let kept_n = decisions
                            .iter()
                            .filter(|d| {
                                !d.abstained && d.tier == lemmata::engine::SystemTier::System1Fast
                            })
                            .count();
                        Report::status(
                            Verdict::Pass,
                            format!(
                                "Routed {} items ({kept_n} kept, risk limit {:.3}).",
                                term::fmt_count(decisions.len() as u64),
                                risk_threshold
                            ),
                        )
                        .table(table)
                        .print()?;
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

fn shell_arg(s: &str) -> String {
    if !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '.' | '-' | '_' | ':' | '='))
    {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

fn defer_model_flags(args: &lemmata::cli::DeferFitArgs) -> String {
    let mut parts = Vec::new();
    if let Some(ens) = &args.ensemble {
        parts.push("--ensemble".to_string());
        parts.push(shell_arg(&ens.display().to_string()));
    } else {
        parts.push("-c".to_string());
        parts.push(shell_arg(&args.checkpoint));
        if let Some(adapter) = &args.adapter {
            parts.push("--adapter".to_string());
            parts.push(shell_arg(&adapter.display().to_string()));
        }
    }
    if let Some(probe) = &args.probe {
        parts.push("--probe".to_string());
        parts.push(shell_arg(&probe.display().to_string()));
    }
    parts.join(" ")
}

fn fmt_cli_prob(v: f64) -> String {
    if !v.is_finite() {
        return "0.95".to_string();
    }
    // Preserve exact precision for boundary targets like 0.9995 without rounding to 1.000.
    format!("{v}")
}

fn defer_rerun_with_examples_cmd(
    args: &lemmata::cli::DeferFitArgs,
    html_path: &std::path::Path,
) -> String {
    let mut cmd = format!(
        "lemmata defer fit {} --val-data {} --schema {} --target-accuracy {} --confidence {}",
        defer_model_flags(args),
        shell_arg(&args.val_data.display().to_string()),
        shell_arg(&args.schema.display().to_string()),
        fmt_cli_prob(args.target_accuracy),
        fmt_cli_prob(args.confidence)
    );
    if let Some(pol) = &args.export_policy {
        cmd.push_str(&format!(
            " --export-policy {}",
            shell_arg(&pol.display().to_string())
        ));
    }
    cmd.push_str(&format!(
        " --html-out {} --html-examples",
        shell_arg(&html_path.display().to_string())
    ));
    cmd
}

fn defer_next_cmd(args: &lemmata::cli::DeferFitArgs, fit: &lemmata::engine::DeferFit) -> String {
    let model = defer_model_flags(args);
    let schema = shell_arg(&args.schema.display().to_string());
    if let Some(policy) = &fit.policy {
        let policy_flag = match &args.export_policy {
            Some(path) => format!("--policy {}", shell_arg(&path.display().to_string())),
            None => format!("--risk-threshold {:.3}", policy.threshold),
        };
        let test_file = args
            .val_data
            .parent()
            .map(|dir| dir.join("test.jsonl"))
            .filter(|p| p.exists())
            .unwrap_or_else(|| args.val_data.clone());
        format!(
            "lemmata defer run {model} --file {} --schema {schema} {policy_flag}",
            shell_arg(&test_file.display().to_string())
        )
    } else {
        let best_lb = fit
            .points
            .iter()
            .filter(|p| p.kept > 0)
            .map(|p| p.accuracy_lower_bound)
            .fold(0.0_f64, f64::max);
        let raw = if best_lb >= 0.05 {
            (best_lb * 20.0).floor() / 20.0
        } else {
            args.target_accuracy * 0.5
        };
        let ceiling = (args.target_accuracy - 0.05).max(args.target_accuracy * 0.5);
        let suggested = raw.min(ceiling).clamp(0.01, 0.99);
        let html_flag = args
            .html_out
            .as_ref()
            .map(|p| format!(" --html-out {}", shell_arg(&p.display().to_string())))
            .unwrap_or_default();
        format!(
            "lemmata defer fit {model} --val-data {} --schema {schema} --target-accuracy {suggested:.2}{html_flag}",
            shell_arg(&args.val_data.display().to_string())
        )
    }
}
