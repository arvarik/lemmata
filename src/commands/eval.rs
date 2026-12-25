//! `lemmata eval`, and its names in 0.1: `lemmata test` and `lemmata report`.

use anyhow::{Result, bail};

use lemmata::cli::{EvalArgs, ReportFormat};
use lemmata::engine::eval::Metrics;
use lemmata::engine::primitives::Schema;
use lemmata::engine::{
    Baseline, EvalEngine, EvalOptions, EvalReport, GateReport, Gates, LayaClassifier, SliceBy,
    StatsEngine, SystemStatsReport, check_gates, write_predictions,
};
use lemmata::resolve_data_source_filtered;
use lemmata::ui::term;

use super::{
    apply_calibrated_config, chunk_strategy_arg, ensure_parent_dir, guard_leakage, keep_data_dir,
    keep_inputs, load_questions_or_inline, log_status, model_name, scoring_model, use_probe,
    write_json_file, write_output,
};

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
        ("--save-baseline", args.save_baseline.as_deref()),
    ];
    keep_inputs(&outputs, &inputs)?;
    // `--save-baseline` can replace the file of `--baseline`, but the other outputs cannot.
    keep_inputs(&outputs[..3], &[("--baseline", args.baseline.as_deref())])?;
    if let Some(schema) = Schema::open(args.schema.as_deref())? {
        return super::primitives::eval(&args, &schema);
    }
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
    keep_data_dir(&outputs, &*source)?;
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
    use_probe(&mut cfg, args.probe.as_deref())?;
    if let Some(s) = chunk_strategy {
        cfg.chunk_strategy = s;
    }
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
                "Evaluating {} items against ground truth with {}...",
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
        log_status(quiet, format!("Device: {}", classifier.config().device()));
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
            format!("Wrote the answers to {rows} items to: {path}"),
        );
    }
    // The tables and the Markdown have this as a note.
    let warning = report.label_warning();
    if let Some(warning) = &warning
        && !matches!(format, ReportFormat::Table | ReportFormat::Md)
    {
        lemmata::ui::warn(warning);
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

    let source_label = args
        .file
        .as_ref()
        .map(|p| p.display().to_string())
        .or_else(|| Some(source.name().to_string()));
    let next_cmd = eval_next_cmd(&args);
    let html_items = args.html_examples.then_some(items.as_slice());
    let render_html = |target: &std::path::Path| -> Result<String> {
        let rerun = (!args.html_examples).then(|| eval_rerun_with_examples_cmd(&args, target));
        evaluation.to_html_with_examples(
            html_items,
            source_label.as_deref(),
            rerun.as_deref(),
            next_cmd.as_deref(),
        )
    };

    let mut files = Vec::new();
    if let Some(path) = &args.html_out {
        files.push((path, render_html(path)?));
    }
    if let Some(path) = &args.output {
        let extension = path.extension().unwrap_or_default().to_ascii_lowercase();
        let text = match extension.to_str() {
            Some("html") => render_html(path)?,
            Some("csv") => text(ReportFormat::Csv)?,
            Some("md") => text(ReportFormat::Md)?,
            _ => text(ReportFormat::Json)?,
        };
        files.push((path, text));
    }
    for (path, text) in files {
        ensure_parent_dir(path)?;
        write_output(path, text)?;
        log_status(quiet, format!("Report written to: {}", path.display()));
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
        log_status(quiet, format!("Saved baseline metrics to: {path}"));
    }
    if format == ReportFormat::Table && !as_report {
        let cmds = eval_terminal_next_cmds(&args);
        if !cmds.is_empty() {
            term::print_next(&cmds);
        }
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
                if !text.ends_with('\n') {
                    text.push('\n');
                }
                text += &format!("\n{}", verdict.to_table());
            }
            if !text.ends_with('\n') {
                text.push('\n');
            }
            text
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

fn eval_rerun_with_examples_cmd(args: &EvalArgs, html_path: &std::path::Path) -> String {
    let mut parts = vec!["lemmata".to_string(), "eval".to_string()];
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
    if let Some(config) = &args.config {
        parts.push("--config".to_string());
        parts.push(shell_arg(&config.display().to_string()));
    }
    if let Some(file) = &args.file {
        parts.push("--file".to_string());
        parts.push(shell_arg(&file.display().to_string()));
    } else if args.stdin {
        parts.push("--stdin".to_string());
    } else if let Some(text) = &args.text {
        parts.push("--text".to_string());
        parts.push(shell_arg(text));
    } else {
        parts.push("--data-dir".to_string());
        parts.push(shell_arg(&args.data_dir.display().to_string()));
    }
    if let Some(schema) = &args.schema {
        parts.push("--schema".to_string());
        parts.push(shell_arg(&schema.display().to_string()));
    }
    parts.push("--html-out".to_string());
    parts.push(shell_arg(&html_path.display().to_string()));
    parts.push("--html-examples".to_string());
    parts.join(" ")
}

fn eval_terminal_next_cmds(args: &EvalArgs) -> Vec<String> {
    let mut cmds = Vec::new();
    let model = match (&args.ensemble, &args.adapter) {
        (Some(ens), _) => format!("--ensemble {}", shell_arg(&ens.display().to_string())),
        (None, Some(adapter)) => format!(
            "-c {} --adapter {}",
            shell_arg(&args.checkpoint),
            shell_arg(&adapter.display().to_string())
        ),
        (None, None) => format!("-c {}", shell_arg(&args.checkpoint)),
    };
    let schema_flag = args
        .schema
        .as_ref()
        .map(|s| format!(" --schema {}", shell_arg(&s.display().to_string())))
        .unwrap_or_default();

    if let Some(primary) = eval_next_cmd(args) {
        let with_html =
            if primary.starts_with("lemmata compare ") && !primary.contains("--html-out") {
                format!("{primary} --html-out compare.html")
            } else {
                primary
            };
        cmds.push(with_html);
    }
    // Offer direct serving for local models (skip remote URLs).
    let is_remote = args.ensemble.is_none()
        && lemmata::model::remote::RemoteSpec::parse(&args.checkpoint)
            .ok()
            .flatten()
            .is_some();
    if !is_remote {
        let serve_cmd = format!("lemmata serve {model}{schema_flag} --port 8080");
        if !cmds.contains(&serve_cmd) {
            cmds.push(serve_cmd);
        }
    }
    cmds
}

fn eval_next_cmd(args: &EvalArgs) -> Option<String> {
    if let (Some(adapter), Some(file), Some(schema)) = (&args.adapter, &args.file, &args.schema) {
        return Some(format!(
            "lemmata compare --paired --base {} --candidate {} --file {} --schema {}",
            shell_arg(&args.checkpoint),
            shell_arg(&adapter.display().to_string()),
            shell_arg(&file.display().to_string()),
            shell_arg(&schema.display().to_string()),
        ));
    }
    if let (Some(file), Some(schema)) = (&args.file, &args.schema) {
        let model = match &args.ensemble {
            Some(ens) => format!("--ensemble {}", shell_arg(&ens.display().to_string())),
            None => format!("-c {}", shell_arg(&args.checkpoint)),
        };
        let is_test_split = file
            .file_stem()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.eq_ignore_ascii_case("test"));
        let cal_sibling = file
            .parent()
            .map(|dir| dir.join("cal.jsonl"))
            .filter(|p| p.exists());
        if let Some(cal_path) = cal_sibling.filter(|_| is_test_split) {
            return Some(format!(
                "lemmata defer fit {model} --val-data {} --schema {} --html-out defer.html",
                shell_arg(&cal_path.display().to_string()),
                shell_arg(&schema.display().to_string()),
            ));
        }
        if is_test_split {
            return Some(format!(
                "lemmata classify {model} --file {} --schema {}",
                shell_arg(&file.display().to_string()),
                shell_arg(&schema.display().to_string()),
            ));
        }
        return Some(format!(
            "lemmata defer fit {model} --val-data {} --schema {} --html-out defer.html",
            shell_arg(&file.display().to_string()),
            shell_arg(&schema.display().to_string()),
        ));
    }
    let model = match (&args.ensemble, &args.adapter) {
        (Some(ens), _) => format!("--ensemble {}", shell_arg(&ens.display().to_string())),
        (None, Some(adapter)) => format!(
            "-c {} --adapter {}",
            shell_arg(&args.checkpoint),
            shell_arg(&adapter.display().to_string())
        ),
        (None, None) => format!("-c {}", shell_arg(&args.checkpoint)),
    };
    let schema = args
        .schema
        .as_ref()
        .map(|s| format!(" --schema {}", shell_arg(&s.display().to_string())))
        .unwrap_or_default();
    Some(format!("lemmata classify {model}{schema}"))
}
