//! `lemmata test` and `lemmata report`.

use std::path::Path;

use anyhow::{Context, Result, bail};

use lemmata::cli::{ReportArgs, ReportFormat, TestArgs};
use lemmata::engine::eval::Metrics;
use lemmata::engine::{
    Baseline, EvalEngine, EvalOptions, EvalReport, Evaluation, Gates, LayaClassifier, Predictions,
    SliceBy, StatsEngine, check_gates, write_predictions,
};
use lemmata::{load_questions_from_file, resolve_data_source_filtered};

use super::{
    apply_calibrated_config, chunk_strategy_arg, ensure_parent_dir, guard_leakage, load_probe,
    load_questions_or_inline, log_status, model_name, scoring_model, write_json_file,
};

/// Fail when the file of an output flag is one that the command reads, also by another path or
/// through a link. A list holds a flag and its path.
fn keep_inputs(outputs: &[(&str, Option<&Path>)], inputs: &[(&str, Option<&Path>)]) -> Result<()> {
    let real = |path: Option<&Path>| path?.canonicalize().ok();
    for (output, path) in outputs {
        // A file that does not exist yet is no input.
        let Some(file) = real(*path) else { continue };
        if let Some((input, _)) = inputs
            .iter()
            .find(|(_, p)| real(*p).as_ref() == Some(&file))
        {
            bail!(
                "{output} would replace {}, which {input} reads. Choose another path.",
                file.display()
            );
        }
    }
    Ok(())
}

pub fn handle_test(args: TestArgs) -> Result<()> {
    // All of this fails before the model runs.
    let inputs = [
        ("--file", args.file.as_deref()),
        ("--schema", args.schema.as_deref()),
        ("--config", args.config.as_deref()),
        ("--probe", args.probe.as_deref()),
        ("--ensemble", args.ensemble.as_deref()),
    ];
    let outputs = [
        ("--predictions-out", args.predictions_out.as_deref()),
        ("--html-out", args.html_out.as_deref()),
    ];
    keep_inputs(&outputs, &inputs)?;
    keep_inputs(
        &[("--save-baseline", args.save_baseline.as_deref())],
        &inputs,
    )?;
    // `--save-baseline` can replace the file of `--baseline`, but the other outputs cannot.
    keep_inputs(&outputs, &[("--baseline", args.baseline.as_deref())])?;
    let slice_by = args.slice_by.as_deref().map(str::parse::<SliceBy>);
    let slice_by = slice_by.transpose().map_err(anyhow::Error::msg)?;
    let baseline = args.baseline.as_deref().map(Baseline::read).transpose()?;
    let (members, mut cfg) = scoring_model(
        &args.checkpoint,
        args.adapter.as_deref(),
        args.ensemble.as_deref(),
    )?;
    let questions = load_questions_or_inline(args.schema.as_deref(), "Classify topic")?;
    let items = resolve_data_source_filtered(
        &args.data_dir,
        args.file.as_deref(),
        false,
        None,
        args.extensions.as_deref(),
        args.no_recursive,
    )?
    .read_items_for(&questions)?;

    // A run without data must not pass its gates.
    if items.is_empty() {
        bail!("The data source has no items to evaluate.");
    }

    guard_leakage(
        &members,
        &cfg,
        args.file.as_deref(),
        &items,
        &questions,
        args.allow_leakage,
    )?;

    let chunk_strategy = chunk_strategy_arg(&args.chunk_strategy)?;
    cfg.hypothesis_template = args.hypothesis_template.clone();
    if let Some(s) = chunk_strategy {
        cfg.chunk_strategy = s;
    }
    cfg.probe = load_probe(args.probe.as_deref())?;
    if let Some(config_path) = &args.config {
        apply_calibrated_config(&mut cfg, config_path, args.temperature.is_none())?;
    }
    if let Some(t) = args.temperature {
        cfg.temperature = t;
        if args.config.is_none() {
            cfg.temperature_by_options.clear();
        }
    }
    log_status(
        args.json,
        format!(
            "🔬 Evaluating {} items against ground truth with checkpoint {}...",
            items.len(),
            model_name(&cfg)
        ),
    );
    let options = EvalOptions {
        slice_by,
        ..EvalOptions::default()
    };
    let classifier = LayaClassifier::new(cfg);
    let mut engine = EvalEngine::new(&classifier, options);
    if let Some(file) = &args.file {
        engine = engine.with_data_file(file)?;
    }
    let evaluation = engine.evaluate(&items, &questions)?;
    let report = &evaluation.report;
    save_predictions(
        args.predictions_out.as_deref(),
        &evaluation.predictions,
        args.json,
    )?;
    if args.json {
        warn_labels(report);
    }
    if report.overall.sample_count == 0 {
        let why = report.label_warning().unwrap_or_default();
        bail!("No ground-truth labels matched between data items and questions. {why}");
    }

    let gates = Gates {
        min_accuracy: args.min_accuracy,
        min_macro_f1: args.min_macro_f1,
        max_ece: args.max_ece,
        max_nll: args.max_nll,
        baseline,
        max_regression: args.max_regression,
    };
    let verdict = check_gates(report, &gates);
    let failures = verdict.failures();

    if let Some(path) = &args.html_out {
        save_html(path, &evaluation, args.json)?;
    }
    if args.json {
        let mut json = serde_json::to_value(report)?;
        if !verdict.rows.is_empty() {
            json["gates"] = serde_json::to_value(&verdict)?;
        }
        if let Some(before) = &gates.baseline {
            json["baseline_diff"] = baseline_diff(before, &report.overall, &failures);
        }
        println!("{}", serde_json::to_string_pretty(&json)?);
    } else {
        println!("{}", report.to_table());
        if !verdict.rows.is_empty() {
            println!("{}", verdict.to_table());
        }
    }
    if !failures.is_empty() {
        let unsaved = match args.save_baseline {
            Some(_) => ", so --save-baseline wrote nothing",
            None => "",
        };
        bail!(
            "The evaluation failed its gates{unsaved}:\n   - {}",
            failures.join("\n   - ")
        );
    }
    // Only now: a run that fails must not become what the next run is compared with.
    if let Some(save_path) = &args.save_baseline {
        write_json_file(save_path, report)?;
        log_status(
            args.json,
            format!("💾 Saved baseline metrics to: {}", save_path.display()),
        );
    }
    Ok(())
}

/// `baseline_diff` in the JSON of `test --baseline`, with 4 decimals. A value that does not apply is
/// `null`.
fn baseline_diff(before: &Baseline, now: &Metrics, failures: &[&str]) -> serde_json::Value {
    let short = |v: Option<f64>| v.map(|v| (v * 1e4).round() / 1e4);
    let delta = |before, now| match (short(before), short(now)) {
        (Some(before), Some(now)) => short(Some(now - before)),
        _ => None,
    };
    serde_json::json!({
        "baseline_accuracy": short(before.accuracy),
        "current_accuracy": short(now.accuracy),
        "accuracy_delta": delta(before.accuracy, now.accuracy),
        "soft_accuracy_delta": delta(before.soft_accuracy, now.soft_accuracy),
        "baseline_ece": short(before.ece),
        "current_ece": short(now.ece),
        "ece_delta": delta(before.ece, now.ece),
        "baseline_brier": short(before.brier_score),
        "current_brier": short(now.brier_score),
        "brier_delta": delta(before.brier_score, now.brier_score),
        "regressed": !failures.is_empty(),
        "reasons": failures,
    })
}

fn save_predictions(path: Option<&Path>, predictions: &Predictions, quiet: bool) -> Result<()> {
    let Some(path) = path else { return Ok(()) };
    ensure_parent_dir(path)?;
    write_predictions(path, predictions)?;
    log_status(
        quiet,
        format!(
            "💾 Wrote the answers to {} items to: {}",
            predictions.rows.len(),
            path.display()
        ),
    );
    Ok(())
}

fn save_html(path: &Path, evaluation: &Evaluation, quiet: bool) -> Result<()> {
    ensure_parent_dir(path)?;
    std::fs::write(path, evaluation.to_html()?)
        .with_context(|| format!("Failed to write {}", path.display()))?;
    log_status(
        quiet,
        format!("💾 Wrote the web page to: {}", path.display()),
    );
    Ok(())
}

/// The tables and the Markdown have this as a note.
fn warn_labels(report: &EvalReport) {
    if let Some(warning) = report.label_warning() {
        eprintln!("⚠️  {warning}");
    }
}

pub fn handle_report(args: ReportArgs) -> Result<()> {
    keep_inputs(
        &[
            ("--output", args.output.as_deref()),
            ("--predictions-out", args.predictions_out.as_deref()),
        ],
        &[
            ("--file", args.file.as_deref()),
            ("--schema", Some(&args.schema)),
            ("--config", args.config.as_deref()),
            ("--probe", args.probe.as_deref()),
            ("--ensemble", args.ensemble.as_deref()),
        ],
    )?;
    let (members, mut cfg) = scoring_model(
        &args.checkpoint,
        args.adapter.as_deref(),
        args.ensemble.as_deref(),
    )?;
    let questions = load_questions_from_file(&args.schema)?;
    let items = resolve_data_source_filtered(
        &args.data_dir,
        args.file.as_deref(),
        args.stdin,
        args.text.as_deref(),
        args.extensions.as_deref(),
        args.no_recursive,
    )?
    .read_items_for(&questions)?;
    if items.is_empty() {
        bail!("The data source has no items for the report.");
    }

    guard_leakage(
        &members,
        &cfg,
        args.file.as_deref(),
        &items,
        &questions,
        args.allow_leakage,
    )?;

    let chunk_strategy = chunk_strategy_arg(&args.chunk_strategy)?;
    cfg.escalate_threshold = args.escalate_threshold;
    cfg.hypothesis_template = args.hypothesis_template.clone();
    if let Some(s) = chunk_strategy {
        cfg.chunk_strategy = s;
    }
    cfg.probe = load_probe(args.probe.as_deref())?;
    if let Some(config_path) = &args.config {
        apply_calibrated_config(&mut cfg, config_path, args.temperature.is_none())?;
    }
    if let Some(t) = args.temperature {
        cfg.temperature = t;
        if args.config.is_none() {
            cfg.temperature_by_options.clear();
        }
    }
    let classifier = LayaClassifier::new(cfg);

    log_status(
        args.format != ReportFormat::Table,
        format!("Device: {}", lemmata::model::native::device_label()),
    );
    let (report, evaluation) = StatsEngine::new(classifier)
        .with_iterations(args.iterations)
        .with_warmup(args.warmup)
        .evaluate_file(&items, &questions, args.file.as_deref())?;
    let quiet = args.format != ReportFormat::Table;
    save_predictions(
        args.predictions_out.as_deref(),
        &evaluation.predictions,
        quiet,
    )?;
    if quiet && args.format != ReportFormat::Md {
        warn_labels(&evaluation.report);
    }

    if let Some(dest) = &args.output {
        if dest
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("html"))
        {
            save_html(dest, &evaluation, quiet)?;
        } else {
            StatsEngine::export_report(&report, dest)?;
            log_status(quiet, format!("💾 Report written to: {}", dest.display()));
        }
    }

    match args.format {
        ReportFormat::Table => println!("{}", StatsEngine::format_table(&report)),
        ReportFormat::Json => println!("{}", StatsEngine::format_json(&report)?),
        ReportFormat::Compact => println!("{}", StatsEngine::format_compact(&report)),
        ReportFormat::Csv => print!("{}", StatsEngine::format_csv(&report)?),
        ReportFormat::Md => print!("{}", StatsEngine::format_markdown(&report)),
    }
    Ok(())
}
