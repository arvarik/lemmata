//! `lemmata test` and `lemmata report`.

use anyhow::{Result, bail};

use lemmata::cli::{ReportArgs, ReportFormat, TestArgs};
use lemmata::engine::{Evaluator, LayaClassifier, StatsEngine};
use lemmata::{load_questions_from_file, resolve_data_source_filtered};

use super::{
    apply_calibrated_config, chunk_strategy_arg, guard_leakage, load_probe,
    load_questions_or_inline, log_status, model_name, scoring_model, write_json_file,
};

pub fn handle_test(args: TestArgs) -> Result<()> {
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

    if items.is_empty() {
        eprintln!("⚠️  No labeled items found in data source.");
        return Ok(());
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
    cfg.shortlist_k = args.shortlist_k;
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
    let classifier = LayaClassifier::new(cfg.clone());
    let batch_results = classifier.classify_batch(&items, &questions)?;
    let slice_entries = if let Some(slice_str) = &args.slice_by {
        let mode = slice_str
            .parse::<lemmata::engine::SliceBy>()
            .map_err(|e| anyhow::anyhow!(e))?;
        Some(lemmata::engine::evaluate_slices_with_results(
            &classifier,
            &items,
            &questions,
            &batch_results,
            &mode,
        )?)
    } else {
        None
    };
    let evaluator = Evaluator::new(LayaClassifier::new(cfg));
    let metrics = evaluator.evaluate_with_results(&items, &questions, &batch_results)?;

    if let Some(save_path) = &args.save_baseline {
        write_json_file(save_path, &metrics)?;
        log_status(
            args.json,
            format!("💾 Saved baseline metrics to: {}", save_path.display()),
        );
    }

    let baseline_diff = if let Some(base_path) = &args.baseline {
        let base_metrics: lemmata::engine::EvaluationMetrics =
            serde_json::from_reader(std::fs::File::open(base_path)?)?;
        Some(Evaluator::compare_baseline(
            &metrics,
            &base_metrics,
            args.max_regression,
            args.max_ece,
        ))
    } else {
        None
    };

    if args.json {
        if baseline_diff.is_some() || slice_entries.is_some() {
            let mut val = serde_json::to_value(&metrics)?;
            if let Some(obj) = val.as_object_mut() {
                if let Some(diff) = &baseline_diff {
                    obj.insert("baseline_diff".into(), serde_json::to_value(diff)?);
                }
                if let Some(slices) = &slice_entries {
                    obj.insert("slices".into(), serde_json::to_value(slices)?);
                }
            }
            println!("{}", serde_json::to_string_pretty(&val)?);
        } else {
            println!("{}", serde_json::to_string_pretty(&metrics)?);
        }
    } else {
        Evaluator::print_report(&metrics);
        if let Some(slices) = &slice_entries {
            lemmata::engine::print_slice_report(slices);
        }
        if let Some(diff) = &baseline_diff {
            Evaluator::print_baseline_diff(diff);
        }
    }

    if let Some(min_acc) = args.min_accuracy {
        if metrics.accuracy < min_acc {
            bail!(
                "Accuracy test failed! Observed: {:.2}%, Required minimum: {:.2}%",
                metrics.accuracy * 100.0,
                min_acc * 100.0
            );
        }
        log_status(
            args.json,
            format!(
                "✅ Accuracy test passed: {:.2}% >= {:.2}%",
                metrics.accuracy * 100.0,
                min_acc * 100.0
            ),
        );
    }

    if let Some(limit_ece) = args.max_ece
        && metrics.ece > limit_ece + 1e-6
    {
        bail!(
            "Calibration gate failed! Observed ECE {:.4} exceeds maximum allowed {:.4}",
            metrics.ece,
            limit_ece
        );
    }

    if let Some(diff) = &baseline_diff
        && diff.regressed
    {
        bail!(
            "Baseline regression gate failed:\n   - {}",
            diff.reasons.join("\n   - ")
        );
    }
    Ok(())
}

pub fn handle_report(args: ReportArgs) -> Result<()> {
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
        eprintln!("⚠️  No data items found for the report.");
        return Ok(());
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
    cfg.shortlist_k = args.shortlist_k;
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
    let report = StatsEngine::new(classifier)
        .with_iterations(args.iterations)
        .with_warmup(args.warmup)
        .with_escalate_threshold(args.escalate_threshold)
        .evaluate(&items, &questions)?;

    if let Some(dest) = &args.output {
        StatsEngine::export_report(&report, dest)?;
        log_status(
            args.format != ReportFormat::Table,
            format!("💾 Report written to: {}", dest.display()),
        );
    }

    match args.format {
        ReportFormat::Table => println!("{}", StatsEngine::format_table(&report)),
        ReportFormat::Json => println!("{}", StatsEngine::format_json(&report)?),
        ReportFormat::Compact => println!("{}", StatsEngine::format_compact(&report)),
        ReportFormat::Csv => print!("{}", StatsEngine::format_csv(&report)),
        ReportFormat::Md => print!("{}", StatsEngine::format_markdown(&report)),
    }
    Ok(())
}
