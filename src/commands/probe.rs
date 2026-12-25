//! `lemmata probe`.

use anyhow::Result;

use lemmata::engine::ClassifierConfig;
use lemmata::engine::ledger::{LedgerRecord, record_run};
use lemmata::model::ModelSpec;
use lemmata::ui::term::{self, Column, Report, Table, Verdict, WarningBag};
use lemmata::{load_questions_from_file, resolve_data_source};

use super::{chunk_strategy_arg, keep_inputs, resolve_model_spec, write_json_file};

/// `--chunk-strategy` for a probe: auto is what the classifier would use for this model.
fn probe_strategy(spec: &ModelSpec, arg: &str) -> Result<lemmata::model::ChunkStrategy> {
    Ok(chunk_strategy_arg(arg)?
        .unwrap_or_else(|| ClassifierConfig::with_model_spec(spec).chunk_strategy))
}

pub fn handle_probe_fit(args: lemmata::cli::ProbeFitArgs) -> Result<()> {
    let outputs = [
        ("--output", Some(&*args.output)),
        ("--embedding-cache", args.embedding_cache.as_deref()),
    ];
    let inputs = [
        ("--data", Some(&*args.data)),
        ("--schema", Some(&*args.schema)),
    ];
    keep_inputs(&outputs, &inputs)?;
    let spec = resolve_model_spec(&args.checkpoint, args.adapter.as_deref())?;
    let questions = load_questions_from_file(&args.schema)?;
    let items = resolve_data_source(std::path::Path::new("data"), Some(&args.data), false, None)?
        .read_items_for(&questions)?;
    let opts = lemmata::engine::ProbeFitOptions {
        strategy: probe_strategy(&spec, &args.chunk_strategy)?,
        teacher_weight: args.teacher_weight,
        embedding_cache: args.embedding_cache,
        only: (!args.question.is_empty()).then_some(args.question),
    };
    let bundle = lemmata::engine::fit_probe_bundle(&spec, &items, &questions, &opts)?;
    write_json_file(&args.output, &bundle)?;

    let mut table = Table::new([
        Column::left("Question"),
        Column::left("Kind"),
        Column::right("Rows"),
        Column::right("Probe"),
        Column::right("Zero-shot"),
        Column::right("Loss"),
    ]);
    let mut warnings = WarningBag::new();
    for (qid, probe) in &bundle.probes {
        table.row([
            qid.clone(),
            probe.mode().to_string(),
            term::fmt_count(probe.train_samples as u64),
            term::fmt_pct(probe.validation_accuracy),
            term::fmt_pct(probe.zero_shot_validation_accuracy),
            term::fmt_score_opt(probe.validation_loss),
        ]);
        if probe.validation_accuracy < probe.zero_shot_validation_accuracy {
            warnings.push(format!(
                "The '{qid}' probe is less accurate than zero-shot scoring here. Fine-tuned checkpoints (Laya, NLI) usually do better with `lemmata calibrate --fit-label-bias`."
            ));
        }
    }

    let model_flag = match &args.adapter {
        Some(ad) => format!(
            "-c {} --adapter {}",
            term::shell_quote(&args.checkpoint),
            term::shell_path(ad)
        ),
        None => format!("-c {}", term::shell_quote(&args.checkpoint)),
    };
    let eval_file = args
        .data
        .parent()
        .map(|d| d.join("test.jsonl"))
        .filter(|p| p.exists())
        .unwrap_or_else(|| args.data.clone());
    Report::status(
        Verdict::Pass,
        format!(
            "Fitted {} probes on {} -> {}.",
            bundle.probes.len(),
            spec.display_model_id(),
            args.output.display()
        ),
    )
    .table(table)
    .note(format!(
        "{} gold rows, {} teacher rows (embedded {} new, {} cached).",
        term::fmt_count(bundle.gold_rows as u64),
        term::fmt_count(bundle.teacher_rows as u64),
        term::fmt_count(bundle.embedded_new as u64),
        term::fmt_count(bundle.embedded_cached as u64)
    ))
    .warnings(warnings)
    .next_cmd(format!(
        "lemmata eval {model_flag} --probe {} --file {} --schema {}",
        term::shell_path(&args.output),
        term::shell_path(&eval_file),
        term::shell_path(&args.schema)
    ))
    .print()?;

    // Scored on the held-out fifth of --data: a validation split, unless --data is the test split.
    let (split, sha) = lemmata::engine::ledger::split_of(&args.data)?;
    let spec_str = spec.as_arg(&args.checkpoint, args.adapter.as_deref());
    let probes: serde_json::Map<String, serde_json::Value> = bundle
        .probes
        .iter()
        .map(|(qid, p)| {
            let fit = serde_json::json!({
                "mode": p.mode(),
                "l2": p.l2,
                "train_samples": p.train_samples,
                "validation_accuracy": p.validation_accuracy,
                "zero_shot_validation_accuracy": p.zero_shot_validation_accuracy,
            });
            (qid.clone(), fit)
        })
        .collect();
    let config = serde_json::json!({
        "questions": probes,
        "chunk_strategy": args.chunk_strategy,
        "teacher_weight": args.teacher_weight,
        "gold_rows": bundle.gold_rows,
        "teacher_rows": bundle.teacher_rows,
        "data_sha256": sha,
    });
    let mut rec = LedgerRecord::new(
        "probe",
        lemmata::engine::ledger::content_id("probe", &(&spec_str, &config)),
        spec_str,
    );
    rec.split_eval = if split == "test" { split } else { "val".into() };
    rec.split_sha256 = sha;
    rec.config = config;
    // The bundle's mean held-out accuracy over its questions.
    let n = bundle.probes.len().max(1) as f64;
    rec.metrics.accuracy = Some(
        bundle
            .probes
            .values()
            .map(|p| p.validation_accuracy)
            .sum::<f64>()
            / n,
    );
    rec.artifact_dir = Some(args.output.clone());
    record_run(&args.ledger, &rec);
    Ok(())
}

pub fn handle_probe_refresh(args: lemmata::cli::ProbeRefreshArgs) -> Result<()> {
    let spec = resolve_model_spec(&args.checkpoint, args.adapter.as_deref())?;
    let spec_str = spec.as_arg(&args.checkpoint, args.adapter.as_deref());
    let opts = lemmata::engine::RefreshOptions {
        questions: load_questions_from_file(&args.schema)?,
        split_dir: args.split_dir,
        teacher_data: args.teacher_data,
        fit: lemmata::engine::ProbeFitOptions {
            strategy: probe_strategy(&spec, &args.chunk_strategy)?,
            teacher_weight: args.teacher_weight,
            embedding_cache: args.embedding_cache,
            only: (!args.question.is_empty()).then_some(args.question),
        },
        target_accuracy: args.target_accuracy,
        confidence: args.confidence,
        max_val_acc_drop: args.max_val_acc_drop,
        max_val_nll_rise: args.max_val_nll_rise,
        out: args.out,
        spec,
    };
    let report = lemmata::engine::refresh(&opts)?;
    let rec = LedgerRecord::from_refresh(&report, &spec_str, &opts.split_dir, &opts.out)?;
    record_run(&args.ledger, &rec);
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    let (current, candidate) = (&report.current, &report.candidate);
    let mut table = Table::new([
        Column::left("Question"),
        Column::right("Acc"),
        Column::right("F1"),
        Column::right("NLL"),
        Column::right("ECE"),
    ]);
    let rows = current
        .questions
        .iter()
        .filter_map(|(qid, c)| Some((qid.as_str(), c, candidate.questions.get(qid)?)))
        .chain([("All", current, candidate)]);
    for (name, c, n) in rows {
        let cell = |a: f64, b: f64| format!("{a:.3}->{b:.3}");
        table.row([
            name.to_string(),
            cell(c.accuracy, n.accuracy),
            cell(c.macro_f1, n.macro_f1),
            cell(c.nll, n.nll),
            match (c.ece, n.ece) {
                (Some(a), Some(b)) => cell(a, b),
                _ => term::DASH.to_string(),
            },
        ]);
    }
    Report::verdict(
        if report.promoted {
            Verdict::Pass
        } else {
            Verdict::Warn
        },
        if report.promoted { "PROMOTED" } else { "HELD" },
        &report.reason,
    )
    .table(table)
    .note(format!(
        "Trained on {} gold, {} teacher rows (embedded {} new, {} cached) in {}. Report: {}.",
        term::fmt_count(report.gold_rows as u64),
        term::fmt_count(report.teacher_rows as u64),
        term::fmt_count(report.embedded_new as u64),
        term::fmt_count(report.embedded_cached as u64),
        term::fmt_secs(report.seconds),
        opts.out.join(lemmata::engine::probe::REPORT_FILE).display()
    ))
    .print()?;
    Ok(())
}
