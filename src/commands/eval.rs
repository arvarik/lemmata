//! `lemmata eval`, and its names in 0.1: `lemmata test` and `lemmata report`.

use std::path::Path;

use anyhow::{Context, Result, bail};

use lemmata::cli::{EvalArgs, ReportFormat};
use lemmata::engine::eval::Metrics;
use lemmata::engine::{
    Baseline, EvalEngine, EvalOptions, EvalReport, GateReport, Gates, LayaClassifier, SliceBy,
    StatsEngine, SystemStatsReport, check_gates, write_predictions,
};
use lemmata::resolve_data_source_filtered;

use super::{
    apply_calibrated_config, chunk_strategy_arg, ensure_parent_dir, guard_leakage, load_probe,
    load_questions_or_inline, log_status, model_name, scoring_model, write_json_file,
};

/// Fail when the file of an output flag is one that the command reads, also by another path or
/// through a link. A list holds a flag and its path.
pub(super) fn keep_inputs(
    outputs: &[(&str, Option<&Path>)],
    inputs: &[(&str, Option<&Path>)],
) -> Result<()> {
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

/// `as_report` prints what `lemmata report` did in 0.1. v0.3 removes it with that command.
pub fn handle_eval(args: EvalArgs, as_report: bool) -> Result<()> {
    // All of this fails before the model runs.
    let inputs = [
        ("--file", args.file.as_deref()),
        ("--schema", args.schema.as_deref()),
        ("--config", args.config.as_deref()),
        ("--probe", args.probe.as_deref()),
        ("--ensemble", args.ensemble.as_deref()),
    ];
    let outputs = [
        ("--output", args.output.as_deref()),
        ("--predictions-out", args.predictions_out.as_deref()),
        ("--html-out", args.html_out.as_deref()),
    ];
    let saved = ("--save-baseline", args.save_baseline.as_deref());
    keep_inputs(&outputs, &inputs)?;
    keep_inputs(&[saved], &inputs)?;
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
    let source = resolve_data_source_filtered(
        &args.data_dir,
        args.file.as_deref(),
        args.stdin,
        args.text.as_deref(),
        args.extensions.as_deref(),
        args.no_recursive,
    )?;
    let found = source.files();
    let found: Vec<_> = found.iter().map(|f| ("--data-dir", Some(&**f))).collect();
    keep_inputs(&outputs, &found)?;
    keep_inputs(&[saved], &found)?;
    let items = source.read_items_for(&questions)?;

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

    let format = match args.json {
        true => ReportFormat::Json,
        false => args.format,
    };
    let quiet = format != ReportFormat::Table;
    let timed = args.iterations.is_some() || args.warmup.is_some();
    if !as_report {
        log_status(
            quiet,
            format!(
                "🔬 Evaluating {} items against ground truth with checkpoint {}...",
                items.len(),
                model_name(&cfg)
            ),
        );
    }
    let options = EvalOptions {
        slice_by,
        ..EvalOptions::default()
    };
    let classifier = LayaClassifier::new(cfg);
    let (evaluation, speed) = if timed {
        let device = lemmata::model::native::device_label();
        log_status(quiet, format!("Device: {device}"));
        let (mut speed, mut evaluation) = StatsEngine::new(classifier)
            .with_iterations(args.iterations.unwrap_or(1))
            .with_warmup(args.warmup.unwrap_or(0))
            .evaluate_file(&items, &questions, args.file.as_deref())?;
        if options.slice_by.is_some() {
            let sliced = evaluation.predictions.report(&options)?;
            evaluation.report.slice_by = sliced.slice_by;
            evaluation.report.slices = sliced.slices;
            evaluation.report.slices_left_out = sliced.slices_left_out;
            evaluation.report.slice_items_left_out = sliced.slice_items_left_out;
            speed.evaluation = Some(evaluation.report.clone());
        }
        (evaluation, Some(speed))
    } else {
        let mut engine = EvalEngine::new(&classifier, options);
        if let Some(file) = &args.file {
            engine = engine.with_data_file(file)?;
        }
        (engine.evaluate(&items, &questions)?, None)
    };
    let report = &evaluation.report;

    if let Some(path) = &args.predictions_out {
        ensure_parent_dir(path)?;
        write_predictions(path, &evaluation.predictions)?;
        let (rows, path) = (evaluation.predictions.rows.len(), path.display());
        log_status(
            quiet,
            format!("💾 Wrote the answers to {rows} items to: {path}"),
        );
    }
    // The tables and the Markdown have this as a note.
    let warning = report.label_warning();
    if let Some(warning) = &warning
        && !matches!(format, ReportFormat::Table | ReportFormat::Md)
    {
        eprintln!("⚠️  {warning}");
    }
    // Items without a gold label can still be timed.
    if report.overall.sample_count == 0 && !timed {
        let why = warning.unwrap_or_default();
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
    let text = |format| render(format, report, speed.as_ref(), &gates, &verdict, as_report);

    let mut files = Vec::new();
    if let Some(path) = &args.html_out {
        files.push((path, evaluation.to_html()?));
    }
    if let Some(path) = &args.output {
        let extension = path.extension().unwrap_or_default().to_ascii_lowercase();
        let text = match extension.to_str() {
            Some("html") => evaluation.to_html()?,
            Some("csv") => text(ReportFormat::Csv)?,
            Some("md") => text(ReportFormat::Md)?,
            _ => text(ReportFormat::Json)?,
        };
        files.push((path, text));
    }
    for (path, text) in files {
        ensure_parent_dir(path)?;
        std::fs::write(path, text)
            .with_context(|| format!("Failed to write {}", path.display()))?;
        log_status(quiet, format!("💾 Report written to: {}", path.display()));
    }
    print!("{}", text(format)?);

    let failures = verdict.failures();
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
    if let Some(path) = &args.save_baseline {
        write_json_file(path, report)?;
        let path = path.display();
        log_status(quiet, format!("💾 Saved baseline metrics to: {path}"));
    }
    Ok(())
}

/// The evaluation as text, with its gates, and with what the timed passes measured.
fn render(
    format: ReportFormat,
    report: &EvalReport,
    speed: Option<&SystemStatsReport>,
    gates: &Gates,
    verdict: &GateReport,
    as_report: bool,
) -> Result<String> {
    Ok(match (format, speed) {
        (ReportFormat::Json, Some(speed)) if as_report => StatsEngine::format_json(speed)? + "\n",
        (ReportFormat::Csv, Some(speed)) if as_report => StatsEngine::format_csv(speed)?,
        (ReportFormat::Compact, Some(speed)) if as_report => {
            StatsEngine::format_compact(speed) + "\n"
        }
        (ReportFormat::Table, _) => {
            let mut text = speed.map_or_else(|| report.to_table(), StatsEngine::format_table);
            if !verdict.rows.is_empty() {
                text += &format!("\n{}", verdict.to_table());
            }
            text + "\n"
        }
        (ReportFormat::Md, _) => {
            let mut text = speed.map_or_else(|| report.to_markdown(), StatsEngine::format_markdown);
            if !verdict.rows.is_empty() {
                text += &verdict.to_markdown();
            }
            text
        }
        (ReportFormat::Json, _) => {
            let mut json = serde_json::to_value(report)?;
            if let Some(speed) = speed {
                json["speed"] = serde_json::to_value(&speed.speed)?;
                json["performance"] = serde_json::to_value(&speed.performance)?;
                json["uncertainty"] = serde_json::to_value(&speed.uncertainty)?;
            }
            if !verdict.rows.is_empty() {
                json["gates"] = serde_json::to_value(verdict)?;
            }
            if let Some(before) = &gates.baseline {
                json["baseline_diff"] = baseline_diff(before, &report.overall, &verdict.failures());
            }
            serde_json::to_string_pretty(&json)? + "\n"
        }
        (ReportFormat::Csv, _) => report.to_csv()?,
        (ReportFormat::Compact, _) => {
            let now = &report.overall;
            let metrics = [
                ("accuracy", now.accuracy),
                ("macro_f1", now.macro_f1),
                ("nll", now.nll),
                ("ece", now.ece),
                ("brier_score", now.brier_score),
                ("p95_ms", report.latency.as_ref().map(|l| l.p95_ms)),
            ];
            let mut text = report.model.clone();
            for (name, value) in metrics {
                if let Some(value) = value {
                    text += &format!(" {name}={value:.4}");
                }
            }
            format!("{text} sample_count={}\n", now.sample_count)
        }
    })
}

/// `baseline_diff` in the JSON of `eval --baseline`, with 4 decimals. A value that does not apply is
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
