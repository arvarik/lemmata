//! `lemmata probe`.

use anyhow::Result;
use comfy_table::Table;

use lemmata::engine::ClassifierConfig;
use lemmata::engine::ledger::{LedgerRecord, record_run};
use lemmata::model::ModelSpec;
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
    for (qid, probe) in &bundle.probes {
        let loss = probe
            .validation_loss
            .map(|l| format!(", loss {l:.3}"))
            .unwrap_or_default();
        println!(
            "🧭 '{qid}' ({}): {} kind, {} labels, {} training items, L2 {}. Held-out accuracy: probe {:.1}%, zero-shot {:.1}%{loss}.",
            format!("{:?}", probe.qtype).to_lowercase(),
            probe.mode(),
            probe.labels.len(),
            probe.train_samples,
            probe.l2,
            probe.validation_accuracy * 100.0,
            probe.zero_shot_validation_accuracy * 100.0,
        );
        if probe.validation_accuracy < probe.zero_shot_validation_accuracy {
            eprintln!(
                "⚠️  The '{qid}' probe is less accurate than zero-shot scoring here. Fine-tuned checkpoints (Laya, NLI) usually do better with `lemmata calibrate --fit-label-bias`."
            );
        }
    }
    println!(
        "💾 {} probes on {} ({} gold rows, {} teacher rows; embedded {} new, {} cached). Saved to {}",
        bundle.probes.len(),
        spec.display_model_id(),
        bundle.gold_rows,
        bundle.teacher_rows,
        bundle.embedded_new,
        bundle.embedded_cached,
        args.output.display()
    );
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
    let mut table = Table::new();
    table.set_header(vec![
        "Val (current → candidate)",
        "Accuracy",
        "Macro-F1",
        "NLL",
        "ECE",
    ]);
    let rows = current
        .questions
        .iter()
        .filter_map(|(qid, c)| Some((qid.as_str(), c, candidate.questions.get(qid)?)))
        .chain([("all questions", current, candidate)]);
    for (name, c, n) in rows {
        let cell = |a: f64, b: f64| format!("{a:.3} → {b:.3}");
        table.add_row(vec![
            name.to_string(),
            cell(c.accuracy, n.accuracy),
            cell(c.macro_f1, n.macro_f1),
            cell(c.nll, n.nll),
            match (c.ece, n.ece) {
                (Some(a), Some(b)) => cell(a, b),
                _ => "N/A".to_string(),
            },
        ]);
    }
    println!("{table}");
    println!(
        "{} {}.\nTrained on {} gold and {} teacher rows (embedded {} new, {} cached) in {:.1}s. Report: {}",
        if report.promoted { "✅" } else { "⏸️ " },
        report.reason,
        report.gold_rows,
        report.teacher_rows,
        report.embedded_new,
        report.embedded_cached,
        report.seconds,
        opts.out.join(lemmata::engine::probe::REPORT_FILE).display()
    );
    Ok(())
}
