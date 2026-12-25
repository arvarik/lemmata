//! `lemmata calibrate`.

use anyhow::{Result, bail};

use lemmata::cli::{CalibrateArgs, OutputFormat};
use lemmata::engine::{CalibrationLoss, CalibrationTuner, parse_cost_weights};
use lemmata::model::{Checkpoint, ChunkStrategy};
use lemmata::resolve_data_source;

use super::{
    chunk_strategy_arg, guard_fit, keep_data_dir, keep_inputs, load_schema_or_default,
    resolve_model_spec, write_json_file,
};

pub fn handle_calibrate(args: CalibrateArgs) -> Result<()> {
    let outputs = [("--export-config", args.export_config.as_deref())];
    let inputs = [
        ("--val-data", args.val_data.as_deref()),
        ("--schema", args.schema.as_deref()),
    ];
    keep_inputs(&outputs, &inputs)?;
    let source = resolve_data_source(&args.data_dir, args.val_data.as_deref(), false, None)?;
    keep_data_dir(&outputs, &*source)?;
    let chunk_strategy = chunk_strategy_arg(&args.chunk_strategy)?;
    let spec = resolve_model_spec(&args.checkpoint, args.adapter.as_deref())?;
    let checkpoint = spec.family;
    if args.persist_to_model && spec.remote.is_some() {
        bail!(
            "--persist-to-model saves beside a model's weights, and this one is on a server. Write a file with --export-config, and pass it with --config."
        );
    }
    if let Some(remote) = &spec.remote
        && chunk_strategy.is_some_and(|s| s != ChunkStrategy::default())
    {
        bail!(
            "{remote} is on a server, which words and cuts the input itself, so --hypothesis-template and --chunk-strategy cannot apply to it. Leave them out."
        );
    }
    let loss = args
        .loss
        .parse::<CalibrationLoss>()
        .map_err(|e| anyhow::anyhow!(e))?;
    let questions = load_schema_or_default(args.schema.as_deref())?;
    let items = source.read_items_for(&questions)?;

    if items.is_empty() {
        bail!("No validation items found to calibrate. Check --val-data path or data directory.");
    }
    guard_fit(
        std::slice::from_ref(&spec),
        args.val_data.as_deref().unwrap_or(&args.data_dir),
        &items,
        "its probabilities would stay too high",
        args.allow_leakage,
    )?;

    let dataset_name = args
        .val_data
        .as_ref()
        .and_then(|p| p.file_stem().and_then(|s| s.to_str()))
        .unwrap_or("validation_dataset");

    let mut tuner = CalibrationTuner::with_model_spec(&spec)
        .with_loss(loss)
        .with_bins(args.bins)
        .with_min_bucket_samples(args.min_bucket_samples);
    if let Some(strategy) = chunk_strategy {
        tuner = tuner.with_chunk_strategy(strategy);
    }

    if let Some(cw_spec) = &args.cost_weights {
        tuner = tuner.with_cost_weights(parse_cost_weights(cw_spec)?);
    }

    if args.fit_label_bias && checkpoint == Checkpoint::AutoRoute {
        // `route` picks a different model per input, so one bias vector cannot fit them all. On
        // multilingual sentiment it lowered route's accuracy from 57.8% to 54.0%.
        bail!(
            "--fit-label-bias needs a fixed checkpoint. `route` picks a different model per input, and one label bias does not fit them all."
        );
    }

    let (report, mut calibrated_config, label_bias_fit) =
        tuner.fit_full(&items, &questions, dataset_name, args.fit_label_bias)?;

    if let Some(fit) = label_bias_fit {
        for (qid, (n, before, after)) in &fit.questions {
            let _ = lemmata::ui::term::eprint_status(&format!(
                "Label bias for '{qid}': accuracy on {n} samples {:.1}% -> {:.1}%",
                before * 100.0,
                after * 100.0
            ));
        }
        for (label, w) in fit.weights {
            *calibrated_config.cost_weights.entry(label).or_insert(1.0) *= w;
        }
    }

    if args.persist_to_model {
        let saved = lemmata::engine::save_model_calibration(&spec, &calibrated_config)?;
        let _ = lemmata::ui::term::eprint_status(&format!(
            "Persisted checkpoint calibration profile to: {}",
            saved.display()
        ));
    }

    if let Some(export_path) = &args.export_config {
        write_json_file(export_path, &calibrated_config)?;
        let _ = lemmata::ui::term::eprint_status(&format!(
            "Calibrated config exported to: {}",
            export_path.display()
        ));
    }

    if args.json {
        println!("{}", CalibrationTuner::format_json(&report)?);
        return Ok(());
    }

    // Scores and label sets have no ECE.
    let number = |v: Option<f64>, digits: usize, none: &str| {
        v.map_or(none.to_string(), |v| format!("{v:.digits$}"))
    };
    match args.format {
        OutputFormat::Json => println!("{}", CalibrationTuner::format_json(&report)?),
        OutputFormat::Jsonl => println!("{}", serde_json::to_string(&report)?),
        OutputFormat::Compact => println!(
            "ECE: {} -> {} (-{}%) | Buckets: {} | Samples: {}",
            number(report.average_raw_ece, 4, "N/A"),
            number(report.average_calibrated_ece, 4, "N/A"),
            number(report.overall_improvement_pct, 1, "N/A"),
            report.buckets.len(),
            report.total_samples
        ),
        OutputFormat::Csv => {
            let mut wtr = csv::Writer::from_writer(std::io::stdout());
            wtr.write_record([
                "bucket_key",
                "sample_count",
                "optimal_temperature",
                "raw_ece",
                "calibrated_ece",
            ])?;
            for b in &report.buckets {
                wtr.write_record([
                    b.bucket.as_str(),
                    &b.sample_count.to_string(),
                    &format!("{:.4}", b.optimal_temperature),
                    &number(b.raw_ece, 4, ""),
                    &number(b.calibrated_ece, 4, ""),
                ])?;
            }
            wtr.flush()?;
        }
        OutputFormat::Table | OutputFormat::Pretty => {
            print!(
                "{}",
                CalibrationTuner::format_table(&report, args.export_config.as_deref())
            );
            let mut next = Vec::new();
            let model_flag = match &args.adapter {
                Some(ad) => format!(
                    "-c {} --adapter {}",
                    lemmata::ui::term::shell_quote(&args.checkpoint),
                    lemmata::ui::term::shell_path(ad)
                ),
                None => format!("-c {}", lemmata::ui::term::shell_quote(&args.checkpoint)),
            };
            let cfg_flag = args
                .export_config
                .as_ref()
                .map(|p| format!(" --config {}", lemmata::ui::term::shell_path(p)))
                .unwrap_or_default();
            let schema_flag = args
                .schema
                .as_ref()
                .map(|p| format!(" --schema {}", lemmata::ui::term::shell_path(p)))
                .unwrap_or_default();
            if let Some(val_path) = &args.val_data {
                let target_file = val_path
                    .parent()
                    .map(|d| d.join("test.jsonl"))
                    .filter(|p| p.exists())
                    .unwrap_or_else(|| val_path.clone());
                next.push(format!(
                    "lemmata eval {model_flag}{cfg_flag} --file {}{schema_flag}",
                    lemmata::ui::term::shell_path(&target_file)
                ));
            }
            if !next.is_empty() {
                lemmata::ui::term::print_next(&next);
            }
        }
    }
    Ok(())
}
