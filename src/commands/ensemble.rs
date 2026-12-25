//! `lemmata ensemble`.

use anyhow::{Result, bail};

use lemmata::cli::{EnsembleArgs, OutputFormat};
use lemmata::datasource::trajectory::prepare_file_items;
use lemmata::datasource::{DataSource, FileSource};
use lemmata::engine::ConsensusEngine;
use lemmata::engine::ledger::{LedgerRecord, record_run};
use lemmata::model::{Checkpoint, ModelSpec};
use lemmata::resolve_data_source;

use super::{
    guard_fit, keep_data_dir, keep_inputs, load_questions_or_inline, log_status, scored_on,
    write_json_file,
};

fn is_machine_format(format: OutputFormat) -> bool {
    matches!(
        format,
        OutputFormat::Json | OutputFormat::Jsonl | OutputFormat::Csv
    )
}

pub fn handle_ensemble(args: EnsembleArgs) -> Result<()> {
    use lemmata::model::native::{Backend, backend, native_available};
    let outputs = [
        ("--output", args.output.as_deref()),
        ("--export-ensemble", args.export_ensemble.as_deref()),
    ];
    let inputs = [
        ("--file", args.file.as_deref()),
        ("--schema", args.schema.as_deref()),
        ("--fit-weights", args.fit_weights.as_deref()),
    ];
    keep_inputs(&outputs, &inputs)?;
    let source = resolve_data_source(
        &args.data_dir,
        args.file.as_deref(),
        args.stdin,
        args.text.as_deref(),
    )?;
    // `--export-ensemble` without other data does not read the folder.
    keep_data_dir(&outputs[..1], &*source)?;
    let members: Vec<ModelSpec> = match &args.checkpoints {
        Some(list) => ModelSpec::parse_list(list)?,
        None => {
            let families = [
                Checkpoint::English,
                Checkpoint::DebertaV3ZeroShot,
                Checkpoint::ModernBertZeroShot,
            ];
            let installed: Vec<Checkpoint> = families
                .into_iter()
                .filter(|&c| backend() == Backend::Mock || native_available(c))
                .collect();
            if installed.len() < 2 {
                bail!(
                    "An ensemble needs 2 or more checkpoints, and {} of english, deberta-v3, and modernbert-zeroshot are installed. Download one with `lemmata models download deberta-v3`, or pass --checkpoints.",
                    installed.len()
                );
            }
            installed.into_iter().map(ModelSpec::from).collect()
        }
    };
    let engine = ConsensusEngine::new(members.clone());
    // What `--checkpoints` takes to rebuild this ensemble, for the run ledger.
    let member_specs = args.checkpoints.clone().unwrap_or_else(|| {
        let ids: Vec<&str> = members.iter().map(|m| m.family.repo_id()).collect();
        ids.join(",")
    });
    if backend() != Backend::Mock {
        for (spec, name) in members.iter().zip(engine.member_names()) {
            if spec.remote.is_none() && lemmata::engine::load_model_calibration(spec).is_none() {
                lemmata::ui::warn(&format!(
                    "{name} has no saved calibration, so its probabilities may be over-confident. Run `lemmata calibrate -c <model> --persist-to-model` on labelled data."
                ));
            }
        }
    }
    let ckpt_list = engine.member_names().join(", ");

    let questions = load_questions_or_inline(args.schema.as_deref(), "Classify topic")?;
    let mut engine = engine.with_threshold(args.disagreement_threshold);
    if let Some(w_str) = &args.weights {
        // `with_weights` checks the count and the sum.
        let weights = w_str.split(',').map(str::trim).map(|s| match s.parse::<f64>() {
            Ok(w) if w.is_finite() && w >= 0.0 => Ok(w),
            _ => bail!(
                "--weights entry '{s}' is not a number of 0 or more. Give one per member, such as 0.6,0.4"
            ),
        });
        engine = engine.with_weights(weights.collect::<Result<_>>()?)?;
    }
    let mut fit_record = None;
    if let Some(path) = &args.fit_weights {
        let labelled = prepare_file_items(path, FileSource::new(path).read_items_for(&questions)?)?;
        guard_fit(
            &members,
            path,
            &labelled,
            "its weight would be too high",
            args.allow_leakage,
        )?;
        let members = engine.member_results(&labelled, &questions)?;
        let fit = engine.fit_weights(&labelled, &questions, &members)?;
        let _ = lemmata::ui::term::eprint_status(&format!(
            "Fitted weights on {} labelled decisions: {} (log loss {:.3}, equal {:.3}). Reuse with -w {}",
            fit.labelled_decisions,
            fit.checkpoints
                .iter()
                .zip(&fit.weights)
                .map(|(c, w)| format!("{c}={w:.2}"))
                .collect::<Vec<_>>()
                .join(", "),
            fit.log_loss,
            fit.equal_weights_log_loss,
            fit.weights
                .iter()
                .map(|w| format!("{w:.2}"))
                .collect::<Vec<_>>()
                .join(",")
        ));
        fit_record = Some(lemmata::engine::EnsembleFit {
            file_sha256: lemmata::engine::file_sha256_hex(path)?,
            labelled_decisions: fit.labelled_decisions,
            log_loss: fit.log_loss,
            equal_weights_log_loss: fit.equal_weights_log_loss,
        });
        let config = serde_json::json!({
            "weights": fit.weights,
            "equal_weights_log_loss": fit.equal_weights_log_loss,
            "labelled_decisions": fit.labelled_decisions,
            "disagreement_threshold": args.disagreement_threshold,
        });
        let mut rec = LedgerRecord::new(
            "ensemble",
            lemmata::engine::ledger::content_id("ensemble", &(&member_specs, &config)),
            member_specs.clone(),
        );
        rec.config = config;
        rec.metrics.nll = Some(fit.log_loss);
        record_run(&args.ledger, &scored_on(rec, path)?);
        engine = engine.with_weights(fit.weights)?;
    }

    let quiet_stdout = args.json || is_machine_format(args.format);
    if let Some(path) = &args.export_ensemble {
        // The members as -c took them, so the file resolves them the same way.
        let member_args = match &args.checkpoints {
            Some(list) => list
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect(),
            None => members.iter().map(|m| m.family.repo_id().into()).collect(),
        };
        write_json_file(path, &engine.to_file(member_args, fit_record))?;
        log_status(
            quiet_stdout,
            format!(
                "Ensemble {} written to {}. Score with --ensemble {}",
                engine.id(),
                path.display(),
                path.display()
            ),
        );
        if args.file.is_none() && !args.stdin && args.text.is_none() {
            if !quiet_stdout {
                println!(
                    "{}",
                    lemmata::ui::term::pass(
                        &format!("Ensemble {} written to {}.", engine.id(), path.display()),
                        lemmata::ui::term::ColorMode::for_stdout()
                    )
                );
                let schema_flag = args
                    .schema
                    .as_ref()
                    .map(|s| format!(" --schema {}", lemmata::ui::term::shell_path(s)))
                    .unwrap_or_default();
                lemmata::ui::term::print_next(&[format!(
                    "lemmata serve --ensemble {}{schema_flag} --port 8080",
                    lemmata::ui::term::shell_path(path)
                )]);
            }
            return Ok(());
        }
    }

    let items = source.read_items_for(&questions)?;
    if items.is_empty() {
        lemmata::ui::warn("No data items found for the ensemble.");
        return Ok(());
    }
    log_status(
        quiet_stdout,
        format!("Pooling {} items across {}...", items.len(), ckpt_list),
    );

    let results = engine.evaluate_batch(&items, &questions)?;

    if let Some(out_path) = &args.output {
        write_json_file(out_path, &results)?;
        log_status(
            quiet_stdout,
            format!("Saved ensemble results to: {}", out_path.display()),
        );
    }

    if args.json || matches!(args.format, OutputFormat::Json | OutputFormat::Pretty) {
        println!("{}", serde_json::to_string_pretty(&results)?);
    } else {
        match args.format {
            OutputFormat::Jsonl => {
                for r in &results {
                    println!("{}", serde_json::to_string(r)?);
                }
            }
            OutputFormat::Csv => {
                let mut wtr = csv::Writer::from_writer(std::io::stdout());
                wtr.write_record([
                    "item_id",
                    "question_id",
                    "prediction",
                    "confidence",
                    "disagreement",
                    "status",
                ])?;
                for r in &results {
                    for (qid, qc) in &r.questions {
                        wtr.write_record([
                            r.item_id.as_str(),
                            qid.as_str(),
                            qc.consensus_prediction.as_str(),
                            &format!("{:.4}", qc.consensus_confidence),
                            &format!("{:.4}", qc.disagreement),
                            qc.status.badge(),
                        ])?;
                    }
                }
                wtr.flush()?;
            }
            OutputFormat::Compact => {
                for r in &results {
                    println!(
                        "{} => {} [{:.1}ms]",
                        r.item_id,
                        r.overall_status.badge(),
                        r.total_latency_ms
                    );
                }
            }
            _ => ConsensusEngine::print_report(&results),
        }
    }
    Ok(())
}
