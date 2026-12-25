//! `lemmata bench`.

use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::Result;
use candle_core::Device;

use lemmata::benchmark::{BenchMode, BenchmarkRunner};
use lemmata::cli::BenchArgs;
use lemmata::engine::LayaClassifier;
use lemmata::model::native;
use lemmata::resolve_data_source_filtered;

use super::{
    apply_calibrated_config, load_questions_or_inline, log_status, model_name, scoring_model,
    use_probe,
};

pub fn handle_bench(args: BenchArgs) -> Result<()> {
    let (_, mut cfg) = scoring_model(
        &args.checkpoint,
        args.adapter.as_deref(),
        args.ensemble.as_deref(),
    )?;
    use_probe(&mut cfg, args.probe.as_deref())?;
    if let Some(path) = &args.config {
        apply_calibrated_config(&mut cfg, path, true)?;
    }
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
        lemmata::ui::warn(
            "No items found to benchmark. Please supply items in data/ or via --file.",
        );
        return Ok(());
    }

    let batched = args.mode == BenchMode::Batched;
    let asks_server = cfg.asks_server();
    let gpu_batch = (!asks_server && native::runs_on_gpu()).then(native::batch_size);
    if batched && gpu_batch == Some(1) {
        lemmata::ui::warn(
            "--gpu-batch is 1, so the GPU scores one item at a time. Set it, for example --gpu-batch 16.",
        );
    }
    let (model, device) = (model_name(&cfg), cfg.device());
    log_status(
        args.json,
        format!(
            "Timing {} items and {} questions with {model} on {device}...",
            items.len(),
            questions.len(),
        ),
    );
    let classifier = LayaClassifier::new(cfg);
    let report = BenchmarkRunner::new(&classifier)
        .with_mode(args.mode)
        .with_warmup(args.warmup)
        .with_cold_load(args.include_cold_load)
        .run(&items, &questions, args.iterations)?;
    // Nobody sees the memory of a server from here, and a look at the GPU scores the items again.
    let (peak_vram_mib, peak_rss_mib) = match asks_server {
        true => (None, None),
        false => {
            let vram = peak_vram_mib(|| {
                BenchmarkRunner::new(&classifier)
                    .with_mode(args.mode)
                    .with_warmup(0)
                    .run(&items, &questions, 1)
                    .map(drop)
            })?;
            (vram, peak_rss_mib())
        }
    };

    if args.json {
        // An item of a batch has no latency of its own.
        let latency = |ms: f64| (!batched).then_some(ms);
        let speed = &report.speed;
        let json = serde_json::json!({
            "mode": report.mode,
            "model": model,
            "device": device,
            "gpu_batch": gpu_batch.filter(|_| batched),
            "iterations": args.iterations,
            "warmup": args.warmup,
            "cold_load_included": args.include_cold_load,
            "items_per_sec": report.throughput_items_per_sec,
            "decisions_per_sec": report.throughput_questions_per_sec,
            "tokens_per_sec": report.throughput_tokens_per_sec,
            "latency_p50_ms": latency(speed.latency_p50_ms),
            "latency_p90_ms": latency(speed.latency_p90_ms),
            "latency_p95_ms": latency(speed.latency_p95_ms),
            "latency_p99_ms": latency(speed.latency_p99_ms),
            "latency_avg_ms": latency(speed.latency_avg_ms),
            "latency_min_ms": latency(speed.latency_min_ms),
            "latency_max_ms": latency(speed.latency_max_ms),
            "cold_load_ms": report.cold_load_ms,
            "total_items": report.total_items,
            "total_decisions": report.total_questions,
            "total_tokens": report.total_tokens,
            "elapsed_secs": speed.total_elapsed_secs,
            "peak_rss_mib": peak_rss_mib,
            "peak_vram_mib": peak_vram_mib,
        });
        println!("{}", serde_json::to_string_pretty(&json)?);
    } else {
        use lemmata::ui::term::{self, ColorMode, Column, Report, Table, Verdict};
        let model_short = model.rsplit('/').next().unwrap_or(&model);
        let head = if batched {
            format!(
                "{:.1} items/s ({:.1} answers/s)  {model_short} ({device})",
                report.throughput_items_per_sec, report.throughput_questions_per_sec
            )
        } else {
            format!(
                "{} p50 ({} p95, {:.1} it/s)  {model_short} ({device})",
                term::fmt_ms(report.speed.latency_p50_ms),
                term::fmt_ms(report.speed.latency_p95_ms),
                report.throughput_items_per_sec
            )
        };
        let mut table = Table::new([Column::left("Metric"), Column::right("Value")]);
        table
            .row([
                "Items per second",
                &format!("{:.1}", report.throughput_items_per_sec),
            ])
            .row([
                "Answers per second",
                &format!("{:.1}", report.throughput_questions_per_sec),
            ])
            .row([
                "Tokens per second",
                &term::fmt_count(report.throughput_tokens_per_sec.round() as u64),
            ]);
        if !batched {
            let s = &report.speed;
            table
                .row(["Latency p50", &term::fmt_ms(s.latency_p50_ms)])
                .row(["Latency p90", &term::fmt_ms(s.latency_p90_ms)])
                .row(["Latency p95", &term::fmt_ms(s.latency_p95_ms)])
                .row(["Latency p99", &term::fmt_ms(s.latency_p99_ms)])
                .row(["Latency mean", &term::fmt_ms(s.latency_avg_ms)]);
        }
        table.row([
            "First answer (cold load)",
            &term::fmt_ms(report.cold_load_ms),
        ]);

        let mut rep = Report::status(Verdict::Pass, head)
            .table(table)
            .note(format!(
                "{} items, {} answers in {}.",
                term::fmt_count(report.total_items as u64),
                term::fmt_count(report.total_questions as u64),
                term::fmt_secs(report.speed.total_elapsed_secs)
            ));
        let mib = |v: Option<f64>| v.map_or("N/A".to_string(), |v| format!("{v:.0} MiB"));
        if !asks_server {
            rep = rep.note(format!(
                "Peak memory: {} RAM, {} GPU.",
                mib(peak_rss_mib),
                mib(peak_vram_mib)
            ));
        }
        print!("{}", rep.render(ColorMode::for_stdout()));
    }
    Ok(())
}

/// The most RAM this process has used. `None` where the system does not say.
fn peak_rss_mib() -> Option<f64> {
    #[cfg(unix)]
    {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
        // SAFETY: `usage` is a valid place for the `rusage` that the call writes, and all zeros is
        // a valid one.
        let max = unsafe {
            if libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) != 0 {
                return None;
            }
            usage.assume_init().ru_maxrss
        };
        // Bytes on macOS, KiB elsewhere.
        let unit = if cfg!(target_os = "macos") { 1 } else { 1024 };
        Some(max as f64 * f64::from(unit) / (1 << 20) as f64)
    }
    #[cfg(not(unix))]
    None
}

/// The most GPU memory this process holds while `score` runs. The timed passes are over by then,
/// because a look at the memory takes time. `None` on the CPU, and when the driver does not say.
fn peak_vram_mib(score: impl Fn() -> Result<()>) -> Result<Option<f64>> {
    if !native::runs_on_gpu() {
        return Ok(None);
    }
    // Enough looks to see a short pass at work.
    const LOOKS: usize = 5;
    let (looks, stop) = (AtomicUsize::new(0), AtomicUsize::new(0));
    std::thread::scope(|scope| {
        let watch = scope.spawn(|| {
            let mut peak = None;
            while stop.load(Ordering::Relaxed) == 0 {
                peak = vram_mib().into_iter().chain(peak).reduce(f64::max);
                looks.fetch_add(1, Ordering::Relaxed);
            }
            peak
        });
        let mut scored = Ok(());
        while scored.is_ok() && looks.load(Ordering::Relaxed) < LOOKS {
            scored = score();
        }
        stop.store(1, Ordering::Relaxed);
        let peak = watch.join().ok().flatten();
        scored.map(|()| peak)
    })
}

/// The GPU memory this process holds now.
fn vram_mib() -> Option<f64> {
    match native::device().ok()? {
        Device::Cpu => None,
        #[cfg(target_os = "macos")]
        Device::Metal(metal) => {
            Some(metal.metal_device().current_allocated_size() as f64 / (1 << 20) as f64)
        }
        _ => {
            let out = Command::new("nvidia-smi")
                .args([
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits",
                ])
                .output()
                .ok()?;
            let pid = std::process::id().to_string();
            // One line for each GPU that the process uses.
            String::from_utf8_lossy(&out.stdout)
                .lines()
                .filter_map(|line| line.split_once(','))
                .filter(|(owner, _)| owner.trim() == pid)
                .filter_map(|(_, used)| used.trim().parse::<f64>().ok())
                .reduce(|a, b| a + b)
        }
    }
}
