//! `lemmata bench`.

use anyhow::Result;

use lemmata::benchmark::BenchmarkRunner;
use lemmata::cli::BenchArgs;
use lemmata::engine::LayaClassifier;
use lemmata::resolve_data_source_filtered;

use super::{load_questions_or_inline, resolve_model_spec};

pub fn handle_bench(args: BenchArgs) -> Result<()> {
    let spec = resolve_model_spec(&args.checkpoint, args.adapter.as_deref())?;
    let questions =
        load_questions_or_inline(args.schema.as_deref(), "Classify department and priority")?;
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
        eprintln!("⚠️  No items found to benchmark. Please supply items in data/ or via --file.");
        return Ok(());
    }

    let runner = BenchmarkRunner::new(LayaClassifier::with_model_spec(&spec))
        .with_warmup(args.warmup)
        .with_silent(args.json);
    let report = runner.run(&items, &questions, args.iterations)?;

    if args.json {
        let json_report = serde_json::json!({
            "items_per_sec": report.throughput_items_per_sec,
            "decisions_per_sec": report.throughput_questions_per_sec,
            "latency_p50_ms": report.latency_p50_ms,
            "latency_p90_ms": report.latency_p90_ms,
            "latency_p95_ms": report.latency_p95_ms,
            "latency_p99_ms": report.latency_p99_ms,
            "latency_avg_ms": report.latency_avg_ms,
            "total_items": report.total_items,
            "device": lemmata::model::native::device_label(),
        });
        println!("{}", serde_json::to_string_pretty(&json_report)?);
    }
    Ok(())
}
