#![allow(clippy::field_reassign_with_default, clippy::too_many_arguments)]

use anyhow::{Context, Result, bail};
use clap::{CommandFactory, FromArgMatches};
use comfy_table::{Cell, Color, Table};
use std::io::Write;
use std::str::FromStr;

use lemmata::benchmark::BenchmarkRunner;
use lemmata::cli::{
    AttestArgs, AttestCommands, BenchArgs, CacheArgs, CacheCommands, CalibrateArgs, Cli, Commands,
    CompareArgs, CompletionsArgs, ConformalArgs, DatasetArgs, DatasetCommands, DeferArgs,
    DeferCommands, DownloadArgs, EnsembleArgs, ExperimentArgs, ExperimentFormat, ExplainArgs,
    FinetuneArgs, FinetuneCommands, GpuArgs, GpuCommands, GuideArgs, InfoArgs, InspectArgs,
    LearnArgs, OutputFormat, ReportArgs, ReportFormat, SchemaArgs, SchemaCommands, SchemaInferArgs,
    SchemaOptimizeArgs, SchemaValidateArgs, TaxonomyCommands, TestArgs,
};
use lemmata::datasource::trajectory::{item_transform, prepare_file_items, unhashed_script};
use lemmata::datasource::{DataItem, DataSource, FileSource};
use lemmata::engine::SystemStatsReport;
use lemmata::engine::ledger::{LedgerRecord, Rates, record_run};
use lemmata::engine::{
    AttestationEngine, AttributionEngine, CalibrationLoss, CalibrationMode, CalibrationTuner,
    CascadeConfig, CascadeRouter, ClassifierConfig, ConformalEngine, ConsensusEngine,
    DatasetImporter, DatasetSplitter, DatasetVerifier, DatasetVerifyConfig, DecisionCache,
    DedupAction, Evaluator, ExperimentParticipant, ExperimentRunner, ExperimentVerdict,
    HierarchicalRouter, ImportConfig, ImportSource, LayaClassifier, PairedExperimentConfig,
    PairedExperimentRunner, SchemaKnapsackOptimizer, SchemaSynthesizer, SplitConfig, SplitRatios,
    StatsEngine, compute_schema_hash, infer_base_checkpoint_from_artifact, parse_cost_weights,
    parse_key_val_pairs, parse_value_map_specs, read_dataset_items,
};
use lemmata::model::{
    Checkpoint, Downloader, HfRepo, HierarchicalSchema, ModelSpec, inspect_safetensors,
};
use lemmata::{
    create_inline_question, load_questions_from_file, resolve_data_source,
    resolve_data_source_filtered,
};

/// Whether `-c` was typed for this command. Its default gives way to the base an adapter names.
fn checkpoint_given(mut args: &clap::ArgMatches) -> bool {
    while let Some((_, command)) = args.subcommand() {
        args = command;
    }
    args.try_contains_id("checkpoint").is_ok()
        && args.value_source("checkpoint") == Some(clap::parser::ValueSource::CommandLine)
}

fn main() -> Result<()> {
    let args = Cli::command().get_matches();
    let cli = Cli::from_arg_matches(&args).unwrap_or_else(|e| e.exit());
    lemmata::model::adapter::set_checkpoint_given(checkpoint_given(&args));
    lemmata::model::adapter::set_allow_base_mismatch(cli.allow_base_mismatch);
    lemmata::model::native::set_backend(cli.backend);
    lemmata::model::native::set_device(cli.device);
    lemmata::model::native::set_batch_size(cli.gpu_batch as usize);
    lemmata::model::native::set_max_len(cli.max_len.map(|n| n as usize));
    let transform = lemmata::datasource::trajectory::ItemTransform {
        format: cli.trajectory_format,
        max_tool_chars: cli.max_tool_chars,
        preprocessor: cli.preprocessor.clone().filter(|c| !c.trim().is_empty()),
    };
    if let Some(script) = transform.preprocessor.as_deref().and_then(unhashed_script) {
        let direct = if script.contains('/') { "" } else { "./" };
        eprintln!(
            "⚠️  The --preprocessor SHA-256 does not cover {script}, so an edit to it goes unnoticed. Make it executable with a #! line, and start the command with {direct}{script}"
        );
    }
    // The teacher pipeline reads split and pipeline files that hold the preprocessor's output
    // already; only its raw pool is preprocessed.
    let written_files = match &cli.command {
        Commands::Teacher(_) => true,
        Commands::Probe(p) => matches!(p.action, lemmata::cli::ProbeCommands::Refresh(_)),
        _ => false,
    };
    if written_files {
        lemmata::datasource::trajectory::set_item_transform_for_written_files(transform);
    } else {
        lemmata::datasource::trajectory::set_item_transform(transform);
    }
    if let Err(e) = run(cli) {
        if let Some(io_err) = e.downcast_ref::<std::io::Error>()
            && io_err.kind() == std::io::ErrorKind::BrokenPipe
        {
            return Ok(());
        }
        return Err(e);
    }
    Ok(())
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Commands::Download(args) => handle_download(args),
        Commands::Classify(args) => handle_classify(args),
        Commands::Compare(args) => handle_compare(args),
        Commands::Test(args) => handle_test(args),
        Commands::Bench(args) => handle_bench(args),
        Commands::Info(args) => handle_info(args),
        Commands::Inspect(args) => handle_inspect(args),
        Commands::Explain(args) => handle_explain(args),
        Commands::Conformal(args) => handle_conformal(args),
        Commands::Schema(args) => handle_schema(args),
        Commands::Ensemble(args) => handle_ensemble(args),
        Commands::Cache(args) => handle_cache(args),
        Commands::Defer(args) => handle_defer(args),
        Commands::Attest(args) => handle_attest(args),
        Commands::Taxonomy(args) => handle_taxonomy(args),
        Commands::Calibrate(args) => handle_calibrate(args),
        Commands::Probe(args) => match args.action {
            lemmata::cli::ProbeCommands::Fit(fit) => handle_probe_fit(fit),
            lemmata::cli::ProbeCommands::Refresh(r) => handle_probe_refresh(r),
        },
        Commands::Ood(args) => handle_ood(args),
        Commands::Report(args) => handle_report(args),
        Commands::Dataset(args) => handle_dataset(args),
        Commands::Finetune(args) => handle_finetune(args, cli.max_len),
        Commands::Gpu(args) => handle_gpu(args),
        Commands::Experiment(args) => handle_experiment(args),
        Commands::Teacher(args) => handle_teacher(args, cli.max_len),
        Commands::Climb(args) => handle_climb(args),
        Commands::Learn(args) => handle_learn(args),
        Commands::Guide(args) => handle_guide(args),
        Commands::Completions(args) => handle_completions(args),
    }
}

fn handle_completions(args: CompletionsArgs) -> Result<()> {
    use clap_complete::generate;

    let mut cmd = Cli::command();
    let mut buf = Vec::new();
    generate(args.shell, &mut cmd, "lemmata", &mut buf);
    let mut stdout = std::io::stdout();
    if let Err(e) = stdout.write_all(&buf) {
        if e.kind() == std::io::ErrorKind::BrokenPipe {
            return Ok(());
        }
        return Err(e.into());
    }
    Ok(())
}

fn is_machine_format(format: OutputFormat) -> bool {
    matches!(
        format,
        OutputFormat::Json | OutputFormat::Jsonl | OutputFormat::Csv
    )
}

fn log_status(quiet: bool, msg: impl std::fmt::Display) {
    if quiet {
        eprintln!("{msg}");
    } else {
        println!("{msg}");
    }
}

fn parse_checkpoint(s: &str) -> Result<Checkpoint> {
    Checkpoint::from_str(s).map_err(|e| anyhow::anyhow!(e))
}

/// `--chunk-strategy`. `auto` (None) keeps the strategy a fine-tuned model was trained with.
fn chunk_strategy_arg(arg: &str) -> Result<Option<lemmata::model::ChunkStrategy>> {
    if arg.trim().eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    arg.parse()
        .map(Some)
        .map_err(|e: String| anyhow::anyhow!(e))
}

fn resolve_model_spec(checkpoint: &str, adapter: Option<&std::path::Path>) -> Result<ModelSpec> {
    ModelSpec::resolve(checkpoint, adapter)
}

/// `--probe FILE`: a probe bundle, or a single probe read as a bundle of one.
fn load_probe(
    path: Option<&std::path::Path>,
) -> Result<Option<std::sync::Arc<lemmata::engine::ProbeBundle>>> {
    path.map(|p| lemmata::engine::ProbeBundle::load(p).map(std::sync::Arc::new))
        .transpose()
}

/// What a command scores with: the pooled ensemble of `--ensemble FILE`, else the one model of
/// `-c`/`--adapter`. The specs are the models whose artifacts the leakage checks cover.
fn scoring_model(
    checkpoint: &str,
    adapter: Option<&std::path::Path>,
    ensemble: Option<&std::path::Path>,
) -> Result<(Vec<ModelSpec>, ClassifierConfig)> {
    Ok(match ensemble {
        Some(path) => {
            let engine = ConsensusEngine::load(path)?;
            (engine.members().to_vec(), engine.into_config())
        }
        None => {
            let spec = resolve_model_spec(checkpoint, adapter)?;
            let config = ClassifierConfig::with_model_spec(&spec);
            (vec![spec], config)
        }
    })
}

/// The model name decisions carry: an ensemble's id, a fine-tune's id with its fingerprint, or a
/// checkpoint's repo id.
fn model_name(config: &ClassifierConfig) -> String {
    config
        .model_id_override
        .clone()
        .unwrap_or_else(|| config.checkpoint.repo_id().to_string())
}

/// `-c` and `--adapter` as one spec string, the form the ledger records.
/// The leakage guard over what a command scores with: each model's training inputs, and an
/// ensemble's weight fit.
fn guard_leakage(
    members: &[ModelSpec],
    cfg: &ClassifierConfig,
    file: Option<&std::path::Path>,
    items: &[DataItem],
    questions: &std::collections::BTreeMap<String, lemmata::model::Question>,
    allow_leakage: bool,
) -> Result<()> {
    for spec in members {
        lemmata::finetune::guard_eval_against_training_leakage(
            spec,
            file,
            items,
            questions,
            allow_leakage,
        )?;
    }
    if let (Some(ensemble), Some(file)) = (cfg.ensemble.as_deref(), file)
        && let Some(why) =
            ensemble.fit_leakage(&lemmata::engine::file_sha256_hex(file)?, allow_leakage)?
    {
        eprintln!("⚠️  LEAKAGE OVERRIDDEN: {why}");
    }
    Ok(())
}

fn spec_arg(checkpoint: &str, adapter: Option<&std::path::Path>) -> String {
    match adapter {
        Some(dir) => format!("{checkpoint}+{}", dir.display()),
        None => checkpoint.to_string(),
    }
}

/// `rec`, scored on `path`'s split.
fn scored_on(mut rec: LedgerRecord, path: &std::path::Path) -> Result<LedgerRecord> {
    (rec.split_eval, rec.split_sha256) = lemmata::engine::ledger::split_of(path)?;
    Ok(rec)
}

fn ensure_parent_dir(path: &std::path::Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    Ok(())
}

fn write_json_file<T: serde::Serialize>(path: &std::path::Path, value: &T) -> Result<()> {
    ensure_parent_dir(path)?;
    serde_json::to_writer_pretty(std::fs::File::create(path)?, value)?;
    Ok(())
}

fn open_output_writer(output: Option<&std::path::Path>) -> Result<Box<dyn Write>> {
    match output {
        Some(path) => {
            ensure_parent_dir(path)?;
            Ok(Box::new(std::io::BufWriter::new(std::fs::File::create(
                path,
            )?)))
        }
        None => Ok(Box::new(std::io::stdout())),
    }
}

fn load_schema_or_default(
    schema: Option<&std::path::Path>,
) -> Result<std::collections::BTreeMap<String, lemmata::model::Question>> {
    if let Some(path) = schema {
        load_questions_from_file(path)
    } else if std::path::Path::new("schema/questions.json").exists() {
        load_questions_from_file(std::path::Path::new("schema/questions.json"))
    } else {
        bail!("Question schema file is required. Specify with --schema <PATH>")
    }
}

fn load_questions_or_inline(
    schema: Option<&std::path::Path>,
    instruction: &str,
) -> Result<std::collections::BTreeMap<String, lemmata::model::Question>> {
    match schema {
        Some(path) => load_questions_from_file(path),
        None => create_inline_question("choice", instruction, "billing,technical,sales,other"),
    }
}

fn apply_calibrated_config(
    config: &mut ClassifierConfig,
    cfg_path: &std::path::Path,
    override_base_temp: bool,
) -> Result<()> {
    let val: serde_json::Value = serde_json::from_reader(std::fs::File::open(cfg_path)?)?;
    let malformed = |key: &str| format!("{}: malformed `{key}`", cfg_path.display());
    let numbers = |key: &str| -> Result<std::collections::BTreeMap<String, f64>> {
        let map = val.get(key).cloned().unwrap_or_default();
        let map: Option<_> = serde_json::from_value(map).with_context(|| malformed(key))?;
        Ok(map.unwrap_or_default())
    };
    if override_base_temp && let Some(t) = val.get("temperature").filter(|t| !t.is_null()) {
        // `rl_agent_config.json` holds one per question type.
        let first = t.as_array().and_then(|a| a.first()).unwrap_or(t);
        config.temperature = first.as_f64().with_context(|| malformed("temperature"))?;
    }
    config
        .temperature_by_options
        .extend(numbers("temperature_by_options")?);
    if let Some(qats) = val
        .get("qats")
        .or_else(|| val.get("qats_profile"))
        .filter(|q| !q.is_null())
    {
        let profile = serde_json::from_value(qats.clone()).with_context(|| malformed("qats"))?;
        config.qats_profile = Some(profile);
    }
    for (label, weight) in numbers("cost_weights")? {
        config.cost_weights.insert(label.to_lowercase(), weight);
    }
    Ok(())
}

fn handle_download(args: DownloadArgs) -> Result<()> {
    let download_all = args.all || args.checkpoint.eq_ignore_ascii_case("all");
    if !download_all && let Some(hf) = HfRepo::parse(&args.checkpoint)? {
        let dir = if args.target_dir == std::path::Path::new("models/laya") {
            hf.local_dir()
        } else {
            args.target_dir.clone()
        };
        if args.verify_only {
            hf.verify_download(&dir)?;
            println!("✅ {hf} in {} has what lemmata reads", dir.display());
            return Ok(());
        }
        return Downloader::detect()?.download_hf(&hf, &dir, args.dry_run);
    }
    let checkpoints: Vec<Checkpoint> = if download_all {
        Checkpoint::downloadable_checkpoints().to_vec()
    } else {
        vec![parse_checkpoint(&args.checkpoint)?]
    };

    let downloader = if args.verify_only {
        Downloader::detect().unwrap_or(Downloader {
            cli: lemmata::model::HfCli::named("hf"),
        })
    } else {
        Downloader::detect()?
    };

    let resolve_target_dir = |ckpt: Checkpoint| -> std::path::PathBuf {
        if download_all && args.target_dir != std::path::Path::new("models/laya") {
            args.target_dir.join(ckpt.short_name())
        } else {
            args.target_dir.clone()
        }
    };

    if args.verify_only {
        let mut failed = Vec::new();
        for &checkpoint in &checkpoints {
            let target = resolve_target_dir(checkpoint);
            let report = downloader.verify_checkpoint(checkpoint, &target)?;
            println!(
                "🔍 Verifying checkpoint {} in {}",
                checkpoint.repo_id(),
                report.path.display()
            );
            if report.is_valid {
                println!("✅ All required checkpoint files are valid and present!");
                for (f, sz) in report.found {
                    println!("   - {}: {:.2} MB", f, sz as f64 / 1_048_576.0);
                }
            } else {
                eprintln!("❌ Missing required files in {}:", report.path.display());
                for m in &report.missing {
                    eprintln!("   - {}", m);
                }
                failed.push((checkpoint.repo_id(), report.missing.len(), report.path));
            }
        }
        if !failed.is_empty() {
            let (repo, count, path) = &failed[0];
            bail!(
                "Checkpoint verification failed for {} ({}/{} checkpoint(s) incomplete): {} missing required file(s) in {}",
                repo,
                failed.len(),
                checkpoints.len(),
                count,
                path.display()
            );
        }
        return Ok(());
    }

    for checkpoint in checkpoints {
        let target = resolve_target_dir(checkpoint);
        downloader.download(checkpoint, &target, args.dry_run)?;
    }
    Ok(())
}

/// Append one signed receipt per decision to `path`, continuing the hash chain of the receipts
/// already in it. An item is escalated when any answer reaches `escalate_threshold`.
fn append_receipts(
    path: &std::path::Path,
    key: &str,
    items: &[DataItem],
    decisions: &[(String, lemmata::model::DecisionResult)],
    questions: &std::collections::BTreeMap<String, lemmata::model::Question>,
    escalate_threshold: f64,
) -> Result<()> {
    let existing = match std::fs::read_to_string(path) {
        Ok(log) => log,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e.into()),
    };
    let mut engine = match existing.lines().rev().find(|l| !l.trim().is_empty()) {
        Some(last) => {
            let last: lemmata::engine::DecisionReceipt = serde_json::from_str(last)?;
            AttestationEngine::with_latest_hash(key, last.receipt_digest)
        }
        None => AttestationEngine::new(key),
    };
    let schema_digest = lemmata::engine::schema_digest(questions)?;
    let mut lines = String::new();
    for (item, (_, decision)) in items.iter().zip(decisions) {
        let escalated = decision
            .answers
            .values()
            .any(|a| a.act_probability.unwrap_or(0.0) >= escalate_threshold);
        let action = if escalated {
            lemmata::engine::GuardAction::Escalate
        } else {
            lemmata::engine::GuardAction::Allow
        };
        let receipt = engine.create_receipt(item, decision, None, action, &schema_digest)?;
        lines.push_str(&serde_json::to_string(&receipt)?);
        lines.push('\n');
    }
    ensure_parent_dir(path)?;
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?
        .write_all(lines.as_bytes())?;
    Ok(())
}

fn handle_classify(args: lemmata::cli::ClassifyArgs) -> Result<()> {
    if args.receipts.is_some() && args.attest_key.as_deref().unwrap_or_default().is_empty() {
        bail!("--receipts needs a signing key. Set LEMMATA_ATTEST_KEY.");
    }
    let inline_text = args.text.as_deref().or(args.positional_text.as_deref());

    let source: Box<dyn DataSource> = if let Some(url_str) = &args.url {
        Box::new(lemmata::datasource::trajectory::Prepared(Box::new(
            lemmata::datasource::WebSource::new(
                vec![url_str.clone()],
                lemmata::datasource::ScrapeOptions::default(),
            ),
        )))
    } else {
        resolve_data_source_filtered(
            &args.data_dir,
            args.file.as_deref(),
            args.stdin,
            inline_text,
            args.extensions.as_deref(),
            args.no_recursive,
        )?
    };

    if let Some(hier_path) = &args.taxonomy {
        let spec = resolve_model_spec(&args.checkpoint, args.adapter.as_deref())?;
        return run_taxonomy_classification(
            hier_path,
            source,
            &spec,
            args.beam,
            args.path_threshold,
            args.cache,
            args.escalate_only,
            args.format,
            args.output.as_deref(),
            args.limit,
        );
    }

    let (_, mut config) = scoring_model(
        &args.checkpoint,
        args.adapter.as_deref(),
        args.ensemble.as_deref(),
    )?;
    let questions = match &args.schema {
        Some(p) => load_questions_from_file(p)?,
        None => create_inline_question(&args.qtype, &args.instruction, &args.labels)?,
    };

    let mut items = source.read_items_for(&questions)?;
    if let Some(limit) = args.limit {
        items.truncate(limit);
    }
    if items.is_empty() {
        eprintln!("⚠️  No data items found to classify. Check input path or data/ folder.");
        return Ok(());
    }

    let chunk_strategy = chunk_strategy_arg(&args.chunk_strategy)?;
    config.multi_label |= args.multi_label;
    config.multi_label_threshold = args.multi_label_threshold;
    config.escalate_threshold = args.escalate_threshold;
    config.hypothesis_template = args.hypothesis_template.clone();
    if let Some(s) = chunk_strategy {
        config.chunk_strategy = s;
    }
    config.shortlist_k = args.shortlist_k;
    config.probe = load_probe(args.probe.as_deref())?;
    if (args.temperature - 1.0).abs() > 1e-6 {
        config.temperature = args.temperature;
        if args.config.is_none() {
            config.temperature_by_options.clear();
        }
    }

    if let Some(cfg_path) = &args.config {
        apply_calibrated_config(
            &mut config,
            cfg_path,
            (args.temperature - 1.0).abs() <= 1e-6,
        )?;
    }
    let classifier = LayaClassifier::new(config);

    let mut cache = if args.cache {
        Some(DecisionCache::open(&classifier)?)
    } else {
        None
    };

    let schema_hash = compute_schema_hash(&questions);
    let mut raw_slots: Vec<Option<(String, lemmata::model::DecisionResult)>> =
        vec![None; items.len()];
    let mut miss_indices = Vec::new();
    let mut miss_items = Vec::new();
    let mut miss_texts = Vec::new();

    for (idx, item) in items.iter().enumerate() {
        let text = DecisionCache::item_text(item);
        if let Some(res) = cache.as_mut().and_then(|c| c.lookup(&text, &schema_hash)) {
            raw_slots[idx] = Some((item.id.clone(), res));
        } else {
            miss_indices.push(idx);
            miss_items.push(item.clone());
            miss_texts.push(text);
        }
    }

    if !miss_items.is_empty() {
        let batch_misses = classifier.classify_batch(&miss_items, &questions)?;
        for ((idx, text), (id, res)) in miss_indices.into_iter().zip(miss_texts).zip(batch_misses) {
            if let Some(c) = &mut cache {
                c.insert(&text, &schema_hash, &res);
            }
            raw_slots[idx] = Some((id, res));
        }
    }

    let raw_results: Vec<(String, lemmata::model::DecisionResult)> =
        raw_slots.into_iter().flatten().collect();

    if let Some(c) = &cache {
        // The answers are paid for: print them even when they cannot be saved.
        if let Err(e) = c.save() {
            eprintln!("⚠️  The decision cache was not saved: {e:#}");
        }
        if args.cache_stats {
            let stats = c.stats();
            eprintln!(
                "\n📊 Decision cache: {} hits, {} misses ({:.1}% hit rate), {} decisions saved",
                stats.hits,
                stats.misses,
                stats.hit_rate() * 100.0,
                c.len()
            );
        }
    }

    if let Some(path) = &args.receipts {
        let key = args.attest_key.as_deref().unwrap_or_default();
        append_receipts(
            path,
            key,
            &items,
            &raw_results,
            &questions,
            args.escalate_threshold,
        )?;
        eprintln!(
            "🔏 Appended {} signed receipts to {}",
            raw_results.len(),
            path.display()
        );
    }

    let indexed_results: Vec<(usize, (String, lemmata::model::DecisionResult))> =
        if args.escalate_only {
            raw_results
                .into_iter()
                .enumerate()
                .filter(|(_, (_, res))| {
                    res.answers
                        .values()
                        .any(|ans| ans.act_probability.unwrap_or(0.0) >= args.escalate_threshold)
                })
                .collect()
        } else {
            raw_results.into_iter().enumerate().collect()
        };
    let results: Vec<(String, lemmata::model::DecisionResult)> = indexed_results
        .iter()
        .map(|(_, pair)| pair.clone())
        .collect();

    let mut out_writer = open_output_writer(args.output.as_deref())?;

    match args.format {
        OutputFormat::Json => writeln!(out_writer, "{}", serde_json::to_string(&results)?)?,
        OutputFormat::Pretty => {
            writeln!(out_writer, "{}", serde_json::to_string_pretty(&results)?)?
        }
        OutputFormat::Jsonl => {
            for (id, res) in &results {
                let row = serde_json::json!({ "id": id, "answers": res.answers, "latency_ms": res.latency_ms });
                writeln!(out_writer, "{}", serde_json::to_string(&row)?)?;
            }
        }
        OutputFormat::Csv => {
            let mut wtr = csv::Writer::from_writer(out_writer);
            wtr.write_record([
                "item_id",
                "question_id",
                "prediction",
                "confidence",
                "act_probability",
                "latency_ms",
            ])?;
            for (id, res) in &results {
                for (qid, ans) in &res.answers {
                    wtr.write_record([
                        id.as_str(),
                        qid.as_str(),
                        &format_answer_value(ans, "; "),
                        &format!("{:.4}", ans.confidence),
                        &ans.act_probability
                            .map(|p| format!("{:.4}", p))
                            .unwrap_or_default(),
                        &format!("{:.2}", res.latency_ms),
                    ])?;
                }
            }
            wtr.flush()?;
        }
        OutputFormat::Compact => {
            for (id, res) in &results {
                write!(out_writer, "{id} => ")?;
                for (qid, ans) in &res.answers {
                    if let Some(labels) = &ans.selected_labels {
                        write!(
                            out_writer,
                            "{qid}:[{}] ({:.2}%) ",
                            labels.join(", "),
                            ans.confidence * 100.0
                        )?;
                    } else if let Some(c) = &ans.choice {
                        write!(out_writer, "{qid}:{c} ({:.2}%) ", ans.confidence * 100.0)?;
                    } else if let Some(s) = ans.score {
                        write!(out_writer, "{qid}:{s:.2} ")?;
                    } else if let Some(n) = ans.noul {
                        write!(out_writer, "{qid}:{n:.4} ")?;
                    }
                }
                writeln!(out_writer, "[{:.1}ms]", res.latency_ms)?;
            }
        }
        OutputFormat::Table => {
            let mut table = Table::new();
            table.set_header(vec![
                Cell::new("Item ID").fg(Color::Cyan),
                Cell::new("Input Snippet").fg(Color::White),
                Cell::new("Question").fg(Color::Blue),
                Cell::new("Prediction").fg(Color::Green),
                Cell::new("Confidence").fg(Color::Yellow),
                Cell::new("Escalate?").fg(Color::DarkGrey),
                Cell::new("Latency").fg(Color::DarkGrey),
            ]);

            for (orig_idx, (id, res)) in &indexed_results {
                let snippet = items
                    .get(*orig_idx)
                    .map(|it| it.preview_text(40))
                    .unwrap_or_default();
                for (qid, ans) in &res.answers {
                    let pred_str = match ans.noul {
                        Some(n) => format!("true: {:.2}%", n * 100.0),
                        None => format_answer_value(ans, ", "),
                    };
                    let esc_str = if ans.act_probability.unwrap_or(0.0) >= args.escalate_threshold {
                        "YES (⚠️)"
                    } else {
                        "no"
                    };
                    table.add_row(vec![
                        Cell::new(id),
                        Cell::new(&snippet),
                        Cell::new(qid),
                        Cell::new(pred_str),
                        Cell::new(format!("{:.1}%", ans.confidence * 100.0)),
                        Cell::new(esc_str),
                        Cell::new(format!("{:.1}ms", res.latency_ms)),
                    ]);
                }
            }

            writeln!(
                out_writer,
                "\n{table}\n\nClassified {} items across {} questions using {} checkpoint.\n",
                results.len(),
                questions.len(),
                model_name(classifier.config())
            )?;
        }
    }

    Ok(())
}

fn format_answer_value(ans: &lemmata::model::DecisionAnswer, sep: &str) -> String {
    if let Some(labels) = &ans.selected_labels {
        labels.join(sep)
    } else if let Some(c) = &ans.choice {
        c.clone()
    } else if let Some(s) = ans.score {
        format!("{:.2}", s)
    } else if let Some(n) = ans.noul {
        format!("{:.4}", n)
    } else {
        "N/A".into()
    }
}

fn handle_compare(args: CompareArgs) -> Result<()> {
    let chunk_strategy = chunk_strategy_arg(&args.chunk_strategy)?;
    let mut questions =
        load_questions_or_inline(args.schema.as_deref(), "Classify the topic or sentiment")?;
    if let Some(tpl) = &args.hypothesis_template {
        for q in questions.values_mut() {
            if q.hypothesis_template.is_none() {
                q.hypothesis_template = Some(tpl.clone());
            }
        }
    }
    let items = resolve_data_source(&args.data_dir, args.file.as_deref(), false, None)?
        .read_items_for(&questions)?;
    if items.is_empty() {
        bail!("No data items found for Model Arena comparison.");
    }

    let specs: Vec<ModelSpec> = if args.checkpoints.eq_ignore_ascii_case("all") {
        lemmata::model::native::runnable_checkpoints()
            .into_iter()
            .map(ModelSpec::from_checkpoint)
            .collect()
    } else {
        ModelSpec::parse_list(&args.checkpoints)?
    };

    let slice_mode = match &args.slice_by {
        Some(slice_str) => Some(
            slice_str
                .parse::<lemmata::engine::SliceBy>()
                .map_err(|e| anyhow::anyhow!(e))?,
        ),
        None => None,
    };
    let (report, slice_matrix) = ExperimentRunner::run_arena_specs_with_slices(
        &items,
        &questions,
        &specs,
        args.top_disagreements,
        chunk_strategy,
        args.hypothesis_template.as_deref(),
        args.shortlist_k,
        slice_mode.as_ref(),
    )?;

    if args.json {
        if let Some((slices, rows)) = &slice_matrix {
            let mut val = serde_json::to_value(&report)?;
            if let Some(obj) = val.as_object_mut() {
                obj.insert(
                    "slice_matrix".into(),
                    serde_json::json!({ "slices": slices, "rows": rows }),
                );
            }
            println!("{}", serde_json::to_string_pretty(&val)?);
        } else {
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
    } else {
        ExperimentRunner::print_arena_report(&report);
        if let Some((slices, rows)) = &slice_matrix {
            lemmata::engine::print_arena_slice_matrix(slices, rows);
        }
    }
    Ok(())
}

fn handle_test(args: TestArgs) -> Result<()> {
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

fn handle_bench(args: BenchArgs) -> Result<()> {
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

fn checkpoint_domain_summary(ckpt: Checkpoint) -> &'static str {
    match ckpt {
        Checkpoint::English => {
            "English text classification, email triage, toxicity guardrails (~39.5ms)"
        }
        Checkpoint::Multilingual => "100+ languages, 2.2x faster forward pass (~32.8ms)",
        Checkpoint::TypedDecisions => {
            "Specialized enterprise workflows (0.766 acc after fine-tuning)"
        }
        Checkpoint::AutoRoute => "<0.5ms Unicode script router between English & Multilingual",
        Checkpoint::ModernBertZeroShot => {
            "ModernBERT-large NLI zero-shot cross-encoder (8k context, RoPE + FlashAttn)"
        }
        Checkpoint::DebertaV3ZeroShot => {
            "DeBERTa-v3-large NLI zero-shot cross-encoder (512 context, disentangled attn)"
        }
        Checkpoint::EuroBert => {
            "Multilingual & European bidirectional encoder (8k context, RoPE + SwiGLU)"
        }
        Checkpoint::NeoBert => {
            "Compact 250M English representation encoder (4k context, RoPE + SwiGLU)"
        }
        Checkpoint::ModernBertNli => "Zero-shot NLI encoder baseline comparison profile",
    }
}

fn handle_info(args: InfoArgs) -> Result<()> {
    // An hf: spec or a model directory: inspect what it resolves to.
    let resolved = (!args.checkpoint.eq_ignore_ascii_case("all")
        && Checkpoint::from_str(&args.checkpoint).is_err())
    .then(|| ModelSpec::locate(&args.checkpoint, None))
    .transpose()?
    .map(|spec| spec.active_config_dir());
    if let Some(dir) = args.inspect_dir.as_ref().or(resolved.as_ref()) {
        let spec = lemmata::model::inspect_model_directory(dir)?;
        if args.json {
            println!("{}", serde_json::to_string_pretty(&spec)?);
        } else {
            lemmata::model::print_models_inventory(&[spec]);
        }
        return Ok(());
    }
    if args.inventory {
        let specs = lemmata::model::scan_registered_models();
        if args.json {
            println!("{}", serde_json::to_string_pretty(&specs)?);
        } else {
            lemmata::model::print_models_inventory(&specs);
        }
        return Ok(());
    }

    let checkpoints: Vec<Checkpoint> = if args.checkpoint.eq_ignore_ascii_case("all") {
        Checkpoint::all().to_vec()
    } else {
        vec![parse_checkpoint(&args.checkpoint)?]
    };

    let verifier = Downloader {
        cli: lemmata::model::HfCli::named("hf"),
    };
    let primary_ckpt = checkpoints.first().copied().unwrap_or(Checkpoint::English);
    let local_verification = verifier
        .verify_checkpoint(primary_ckpt, &args.local_dir)
        .ok();

    if args.json {
        let ckpt_json: Vec<_> = checkpoints
            .iter()
            .map(|&c| {
                let installed = verifier
                    .verify_checkpoint(c, &args.local_dir)
                    .map(|r| r.is_valid)
                    .unwrap_or(false);
                let paradigm = lemmata::model::head_paradigm_for(c);
                serde_json::json!({
                    "repo_id": c.repo_id(), "backbone": c.backbone(), "parameters": c.param_count(),
                    "context_window": c.context_window(), "head_budget": c.head_budget(),
                    "head_paradigm": paradigm.as_str(), "head_complexity": paradigm.complexity_notation(),
                    "local_dir": c.local_dir(), "installed": installed,
                    "domain": checkpoint_domain_summary(c),
                })
            })
            .collect();
        let out = serde_json::json!({
            "checkpoints": ckpt_json,
            "device": lemmata::model::native::device_label(),
            "local_dir": args.local_dir,
            "local_valid": local_verification.as_ref().map(|r| r.is_valid).unwrap_or(false),
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    println!(
        "\n🧠 System 1 Decision Model Registry\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    );
    println!("Device: {}", lemmata::model::native::device_label());

    let mut table = Table::new();
    table.set_header(vec![
        Cell::new("Checkpoint").fg(Color::Cyan),
        Cell::new("Backbone").fg(Color::Blue),
        Cell::new("Params").fg(Color::Green),
        Cell::new("Context").fg(Color::Yellow),
        Cell::new("Local").fg(Color::Magenta),
        Cell::new("Key Strengths / Domain").fg(Color::White),
    ]);

    for ckpt in checkpoints {
        let installed = verifier
            .verify_checkpoint(ckpt, &args.local_dir)
            .map(|r| r.is_valid)
            .unwrap_or(false);
        table.add_row(vec![
            Cell::new(ckpt.repo_id()),
            Cell::new(ckpt.backbone()),
            Cell::new(ckpt.param_count()),
            Cell::new(format!("{} tok", ckpt.context_window())),
            Cell::new(if installed {
                "✅ Ready"
            } else {
                "☁️ Remote"
            }),
            Cell::new(checkpoint_domain_summary(ckpt)),
        ]);
    }

    println!(
        "{table}\n\nLocal Cache Inspection ({}):",
        local_verification
            .as_ref()
            .map(|r| r.path.display().to_string())
            .unwrap_or_else(|| args.local_dir.display().to_string())
    );
    if let Some(rep) = local_verification {
        if rep.is_valid {
            println!("   Status: Local checkpoint ready and verified ✅");
            for (f, sz) in rep.found {
                println!("     • {}: {:.2} MB", f, sz as f64 / 1_048_576.0);
            }
        } else {
            println!("   Status: Incomplete or missing files:");
            for m in rep.missing {
                println!("     • missing: {}", m);
            }
        }
    } else {
        println!(
            "   Status: Directory does not exist yet. Run `lemmata download` to fetch weights."
        );
    }
    println!();
    Ok(())
}

fn handle_inspect(args: InspectArgs) -> Result<()> {
    let target_path = if let Some(ckpt_str) = &args.checkpoint {
        let ckpt = parse_checkpoint(ckpt_str)?;
        ckpt.local_dir().join("model.safetensors")
    } else {
        args.file.clone()
    };
    log_status(
        args.json,
        format!(
            "🔍 Inspecting Safetensors weights: {}",
            target_path.display()
        ),
    );
    let rep = inspect_safetensors(&target_path)?;

    if args.json {
        let json_val = serde_json::json!({
            "architecture": rep.architecture,
            "total_tensors": rep.total_tensors, "total_parameters": rep.total_parameters,
            "dtypes": rep.dtypes, "is_laya_compatible": rep.is_laya_compatible,
            "has_classifier_head": rep.has_classifier_head,
            "has_act_head": rep.has_act_head, "has_decision_scorer": rep.has_decision_scorer,
            "file_size_bytes": rep.file_size_bytes, "header_size_bytes": rep.header_size_bytes,
        });
        println!("{}", serde_json::to_string_pretty(&json_val)?);
        return Ok(());
    }

    let mut table = Table::new();
    table.set_header(vec![
        Cell::new("Inspection Property").fg(Color::Cyan),
        Cell::new("Observed Value").fg(Color::Green),
        Cell::new("Verification Details").fg(Color::DarkGrey),
    ]);
    table.add_row(vec![
        Cell::new("Detected Architecture"),
        Cell::new(&rep.architecture),
        Cell::new("Inferred from Safetensors weight hierarchy"),
    ]);
    table.add_row(vec![
        Cell::new("Total Tensors"),
        Cell::new(format!("{}", rep.total_tensors)),
        Cell::new("Number of distinct weight arrays"),
    ]);
    table.add_row(vec![
        Cell::new("Total Parameters"),
        Cell::new(format!(
            "{:.2}M ({} elements)",
            rep.total_parameters as f64 / 1_000_000.0,
            rep.total_parameters
        )),
        Cell::new("Exact parameter count across all tensors"),
    ]);
    table.add_row(vec![
        Cell::new("File Size"),
        Cell::new(format!(
            "{:.2} MB",
            rep.file_size_bytes as f64 / 1_048_576.0
        )),
        Cell::new(format!("Header JSON size: {} bytes", rep.header_size_bytes)),
    ]);
    table.add_row(vec![
        Cell::new("Dtype Distribution"),
        Cell::new(format!("{:?}", rep.dtypes)),
        Cell::new("Precision format (F16 / BF16 / F32)"),
    ]);
    table.add_row(vec![
        Cell::new("Classification / MLM Head"),
        Cell::new(if rep.has_classifier_head {
            "VERIFIED (✅)"
        } else {
            "BACKBONE ONLY (⚠️)"
        }),
        Cell::new(format!(
            "Laya native: {}, Act head: {}, Mask Scorer: {}",
            rep.is_laya_compatible, rep.has_act_head, rep.has_decision_scorer
        )),
    ]);

    println!("\n{table}\n\nSample Tensor Shapes:");
    for (name, shape) in rep.tensor_shapes.iter().take(8) {
        println!("  • {:<45} {:?}", name, shape);
    }
    println!(
        "  ... and {} more tensors.\n",
        rep.total_tensors.saturating_sub(8)
    );
    Ok(())
}

fn handle_explain(args: ExplainArgs) -> Result<()> {
    let text = args
        .text
        .as_deref()
        .or(args.input_text.as_deref())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Input text is required for `lemmata explain`. Pass `<TEXT>` positionally or via `--text <TEXT>`."
            )
        })?;
    let spec = resolve_model_spec(&args.checkpoint, args.adapter.as_deref())?;
    let questions = match &args.schema {
        Some(path) => load_questions_from_file(path)?,
        None => create_inline_question("choice", "Classify department", &args.labels)?,
    };

    let qid = args
        .qid
        .as_deref()
        .or_else(|| {
            let target_lower = args.target.as_ref()?.to_lowercase();
            questions
                .iter()
                .find(|(_, q)| {
                    q.render_options()
                        .iter()
                        .any(|o| o.to_lowercase().contains(&target_lower))
                })
                .map(|(k, _)| k.as_str())
        })
        .or_else(|| {
            questions
                .iter()
                .find(|(_, q)| q.qtype == lemmata::model::QuestionType::Choice)
                .map(|(k, _)| k.as_str())
        })
        .or_else(|| questions.keys().next().map(|s| s.as_str()))
        .unwrap_or("department");

    let question = questions
        .get(qid)
        .ok_or_else(|| anyhow::anyhow!("Question '{}' not found in schema", qid))?;

    let opt_keys: Vec<String> = match question.qtype {
        lemmata::model::QuestionType::Score => (0..question.render_options().len())
            .map(|i| i.to_string())
            .collect(),
        lemmata::model::QuestionType::Noul => vec!["false".into(), "true".into()],
        lemmata::model::QuestionType::Choice => question
            .render_options()
            .iter()
            .map(|o| {
                o.split(':')
                    .next()
                    .unwrap_or(o)
                    .trim()
                    .trim_matches('"')
                    .to_string()
            })
            .collect(),
    };

    let classifier = LayaClassifier::with_model_spec(&spec);
    let has_opt = |cand: &str| opt_keys.iter().any(|k| k.eq_ignore_ascii_case(cand));

    let (raw_target, raw_contrast, user_specified) = match (&args.target, &args.contrast) {
        (Some(t), Some(c)) => (t.clone(), c.clone(), true),
        (t_opt, c_opt) => {
            let ans = classifier.classify_single(text, question)?;
            let mut ranked: Vec<(String, f64)> = ans
                .probabilities
                .iter()
                .map(|(k, &v)| (k.clone(), v))
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let top1 = t_opt
                .clone()
                .or_else(|| ranked.first().map(|(k, _)| k.clone()))
                .or_else(|| opt_keys.first().cloned())
                .unwrap_or_else(|| "billing".to_string());
            let top2 = c_opt
                .clone()
                .or_else(|| {
                    ranked
                        .iter()
                        .find(|(k, _)| !k.eq_ignore_ascii_case(&top1))
                        .map(|(k, _)| k.clone())
                })
                .or_else(|| {
                    opt_keys
                        .iter()
                        .find(|k| !k.eq_ignore_ascii_case(&top1))
                        .cloned()
                })
                .unwrap_or_else(|| "technical".to_string());
            (top1, top2, t_opt.is_some() || c_opt.is_some())
        }
    };

    let (target, contrast) =
        if (!has_opt(&raw_target) || !has_opt(&raw_contrast)) && opt_keys.len() >= 2 {
            let t = if has_opt(&raw_target) {
                raw_target.clone()
            } else {
                opt_keys[0].clone()
            };
            let c = if has_opt(&raw_contrast) && !raw_contrast.eq_ignore_ascii_case(&t) {
                raw_contrast.clone()
            } else {
                opt_keys
                    .iter()
                    .find(|k| !k.eq_ignore_ascii_case(&t))
                    .cloned()
                    .unwrap_or_else(|| opt_keys[1].clone())
            };
            if user_specified {
                eprintln!(
                    "ℹ️  Option(s) '{}'/'{}' not in question '{}'; using '{}' vs '{}'",
                    raw_target, raw_contrast, qid, t, c
                );
            }
            (t, c)
        } else {
            (raw_target, raw_contrast)
        };

    let report =
        AttributionEngine::new(&classifier).explain(text, qid, question, &target, &contrast)?;
    if args.json {
        let attrs: Vec<_> = report
            .attributions
            .iter()
            .map(|a| serde_json::json!({ "token": a.token, "delta_margin": a.delta_margin, "relative_influence_pct": a.relative_influence_pct }))
            .collect();
        let out = serde_json::json!({
            "input_text": report.input_text, "question_id": report.question_id,
            "target_choice": report.target_choice, "contrast_choice": report.contrast_choice,
            "baseline_margin": report.baseline_margin, "attributions": attrs,
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else {
        AttributionEngine::print_report(&report);
    }
    Ok(())
}

fn handle_conformal(args: ConformalArgs) -> Result<()> {
    let spec = resolve_model_spec(&args.checkpoint, args.adapter.as_deref())?;
    let questions = load_questions_or_inline(args.schema.as_deref(), "Classify department")?;
    let items = resolve_data_source(&args.data_dir, args.file.as_deref(), false, None)?
        .read_items_for(&questions)?;

    let (qid, question) = if let Some(target_qid) = &args.qid {
        questions
            .get_key_value(target_qid)
            .ok_or_else(|| anyhow::anyhow!("Question '{}' not found in schema", target_qid))?
    } else {
        questions
            .iter()
            .find(|(_, q)| q.qtype == lemmata::model::QuestionType::Choice)
            .or_else(|| questions.iter().next())
            .ok_or_else(|| anyhow::anyhow!("The --schema file has no questions"))?
    };

    let classifier = LayaClassifier::with_model_spec(&spec);
    let (report, prediction_items) =
        ConformalEngine::evaluate(&classifier, &items, qid, question, args.alpha)?;

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        ConformalEngine::print_report(&report, &prediction_items);
    }
    Ok(())
}

fn handle_schema(args: SchemaArgs) -> Result<()> {
    match args.action {
        SchemaCommands::Validate(val_args) => handle_schema_validate(val_args),
        SchemaCommands::Infer(infer_args) => handle_schema_infer(infer_args),
        SchemaCommands::Optimize(opt_args) => handle_schema_optimize(opt_args),
    }
}

fn handle_schema_validate(val_args: SchemaValidateArgs) -> Result<()> {
    let checkpoint = parse_checkpoint(&val_args.checkpoint)?;
    let questions = load_questions_from_file(&val_args.schema)?;
    let head_budget = checkpoint.head_budget();

    println!(
        "\n📋 Validating Schema '{}' against Checkpoint '{}' (Head Budget: {} tokens)",
        val_args.schema.display(),
        checkpoint.repo_id(),
        head_budget
    );

    let mut all_valid = true;
    let mut total_warnings = 0;

    for (qid, q) in &questions {
        match q.validate(qid, head_budget) {
            Ok(warnings) => {
                println!(
                    "  ✅ Question '{}' (type: {:?}, {} options): valid",
                    qid,
                    q.qtype,
                    q.render_options().len()
                );
                for w in warnings {
                    println!("     ⚠️  {}", w);
                    total_warnings += 1;
                }
            }
            Err(err) => {
                println!("  ❌ Question '{}': {}", qid, err);
                all_valid = false;
            }
        }
    }

    println!();
    if all_valid {
        println!(
            "✨ Schema validation passed successfully ({} warnings).\n",
            total_warnings
        );
        Ok(())
    } else {
        bail!("Schema validation failed! Resolve errors above.");
    }
}

fn handle_schema_infer(args: SchemaInferArgs) -> Result<()> {
    let checkpoint = parse_checkpoint(&args.checkpoint)?;
    let mut synth = SchemaSynthesizer::new(checkpoint);
    if let Some(tc) = args.text_col {
        synth = synth.with_text_col(tc);
    }
    if let Some(target_str) = args.target_cols {
        let cols: Vec<String> = target_str
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        synth = synth.with_target_cols(cols);
    }

    println!(
        "🔍 Analyzing dataset for schema induction: {}",
        args.data.display()
    );
    let rep = synth.infer_from_file(&args.data)?;
    println!(
        "\n✨ Successfully inferred {} questions from {} samples:",
        rep.total_questions, rep.total_samples_analyzed
    );

    let mut table = Table::new();
    table.set_header(vec![
        Cell::new("Question ID").fg(Color::Cyan),
        Cell::new("Inferred Type").fg(Color::Green),
        Cell::new("Tokens / Budget").fg(Color::Yellow),
        Cell::new("Instructions").fg(Color::White),
        Cell::new("Candidate Criteria / Rubric").fg(Color::DarkGrey),
    ]);

    for (qid, q) in &rep.schema {
        let (tokens, budget) = rep
            .token_budgets
            .get(qid)
            .copied()
            .unwrap_or((0, checkpoint.head_budget()));
        let criteria_snippet = match q.qtype {
            lemmata::model::QuestionType::Choice => match &q.criteria {
                Some(serde_json::Value::Object(map)) => {
                    let keys: Vec<&str> = map.keys().map(|s| s.as_str()).collect();
                    format!("{} labels: {}", keys.len(), keys.join(", "))
                }
                _ => "-".into(),
            },
            lemmata::model::QuestionType::Score => match &q.criteria {
                Some(serde_json::Value::Array(arr)) => format!("{} rubric levels", arr.len()),
                _ => "-".into(),
            },
            lemmata::model::QuestionType::Noul => "boolean assertion [false, true]".into(),
        };

        table.add_row(vec![
            Cell::new(qid),
            Cell::new(format!("{:?}", q.qtype)),
            Cell::new(format!("{tokens} / {budget} tokens")),
            Cell::new(&q.instructions),
            Cell::new(criteria_snippet),
        ]);
    }
    println!("{table}\n");

    let json_schema = serde_json::to_string_pretty(&rep.schema)?;
    if let Some(out_path) = args.output {
        std::fs::write(&out_path, &json_schema)?;
        println!("💾 Inferred schema written to: {}\n", out_path.display());
    } else {
        println!("Generated Schema JSON:\n{}\n", json_schema);
    }
    Ok(())
}

fn handle_schema_optimize(args: SchemaOptimizeArgs) -> Result<()> {
    let questions = load_questions_from_file(&args.schema)?;
    let result = SchemaKnapsackOptimizer::optimize(&questions, args.budget);
    let reduction = if result.original_tokens > 0 {
        (1.0 - (result.optimized_tokens as f64 / result.original_tokens as f64)) * 100.0
    } else {
        0.0
    };

    println!(
        "\n✂️  Schema Criteria Knapsack Token Optimizer\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\nInput Schema    : {}\nTarget Budget   : {} tokens (ModernBERT / mmBERT head limit)\nOriginal Tokens : {} tokens\nOptimized Tokens: {} tokens\nPruned Clauses  : {}\nToken Reduction : -{:.1}%",
        args.schema.display(),
        args.budget,
        result.original_tokens,
        result.optimized_tokens,
        result.pruned_clauses,
        reduction
    );

    if args.diff {
        println!("\nPer-Question Token Allocation:");
        for (qid, (before, after)) in &result.per_question_tokens {
            println!("  - {}: {} -> {} tokens", qid, before, after);
        }
    }

    if let Some(out_path) = &args.output {
        write_json_file(out_path, &result.optimized_schema)?;
        println!(
            "\n✅ Saved optimized schema JSON to: {}",
            out_path.display()
        );
    }
    Ok(())
}

fn handle_ensemble(args: EnsembleArgs) -> Result<()> {
    use lemmata::model::native::{Backend, backend, native_available};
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
                    "An ensemble needs 2 or more checkpoints, and {} of english, deberta-v3, and modernbert-zeroshot are installed. Download one with `lemmata download --checkpoint deberta-v3`, or pass --checkpoints.",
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
            if lemmata::engine::load_checkpoint_calibration_from(&spec.active_config_dir())
                .is_none()
            {
                eprintln!(
                    "⚠️  {name} has no saved calibration, so its probabilities may be over-confident. Run `lemmata calibrate -c <model> --persist-to-model` on labelled data."
                );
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
        let members = engine.member_results(&labelled, &questions)?;
        let fit = engine.fit_weights(&labelled, &questions, &members)?;
        eprintln!(
            "⚖️  Fitted weights on {} labelled decisions: {} (log loss {:.4}, equal weights {:.4}). Reuse them with -w {}",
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
        );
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
                "💾 Ensemble {} written to {}. Score with it: --ensemble {}",
                engine.id(),
                path.display(),
                path.display()
            ),
        );
        if args.file.is_none() && !args.stdin && args.text.is_none() {
            return Ok(());
        }
    }

    let items = resolve_data_source(
        &args.data_dir,
        args.file.as_deref(),
        args.stdin,
        args.text.as_deref(),
    )?
    .read_items_for(&questions)?;
    if items.is_empty() {
        eprintln!("⚠️  No data items found for the ensemble.");
        return Ok(());
    }
    log_status(
        quiet_stdout,
        format!("🏛️  Pooling {} items across {}...", items.len(), ckpt_list),
    );

    let results = engine.evaluate_batch(&items, &questions)?;

    if let Some(out_path) = &args.output {
        write_json_file(out_path, &results)?;
        log_status(
            quiet_stdout,
            format!("🏛️  Saved ensemble results to: {}", out_path.display()),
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

fn handle_cache(args: CacheArgs) -> Result<()> {
    let dir = lemmata::engine::cache_dir();
    match args.action {
        CacheCommands::Stats { json } => {
            let files = lemmata::engine::cache_summary(&dir)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&files)?);
                return Ok(());
            }
            println!("📦 Decision cache: {}", dir.display());
            if files.is_empty() {
                println!("   Empty. `classify --cache` and `taxonomy run --cache` fill it.");
                return Ok(());
            }
            let mut table = Table::new();
            table.set_header(vec!["Model fingerprint", "Decisions", "Size"]);
            for f in &files {
                table.add_row(vec![
                    f.fingerprint[..16].to_string(),
                    f.entries.to_string(),
                    format!("{:.1} KB", f.bytes as f64 / 1024.0),
                ]);
            }
            println!("{table}");
            println!(
                "   {} files. A model, setting, or calibration change starts a new file.",
                files.len()
            );
        }
        CacheCommands::Clear => {
            let removed = lemmata::engine::clear_cache(&dir)?;
            println!("🧹 Deleted {removed} cache files from {}", dir.display());
        }
    }
    Ok(())
}

fn handle_defer_fit(args: lemmata::cli::DeferFitArgs) -> Result<()> {
    let (_, config) = scoring_model(
        &args.checkpoint,
        args.adapter.as_deref(),
        args.ensemble.as_deref(),
    )?;
    let questions = load_questions_from_file(&args.schema)?;
    let items = prepare_file_items(
        &args.val_data,
        FileSource::new(&args.val_data).read_items_for(&questions)?,
    )?;
    let mut config = config;
    config.probe = load_probe(args.probe.as_deref())?;
    let classifier = LayaClassifier::new(config);
    log_status(
        args.json,
        format!(
            "📈 Fitting a deferral threshold on {} items (target {:.1}% accuracy at {:.0}% confidence)...",
            items.len(),
            args.target_accuracy * 100.0,
            args.confidence * 100.0
        ),
    );
    let fit = CascadeRouter::fit(
        &items,
        &questions,
        &classifier,
        args.target_accuracy,
        args.confidence,
        args.system2_cost,
    )?;

    if let (Some(path), Some(policy)) = (&args.export_policy, &fit.policy) {
        write_json_file(path, policy)?;
        log_status(
            args.json,
            format!("💾 Policy written to: {}", path.display()),
        );
    }

    if args.json {
        println!("{}", serde_json::to_string_pretty(&fit)?);
    } else {
        let mut table = Table::new();
        table.set_header(vec![
            Cell::new("Risk τ").fg(Color::Cyan),
            Cell::new("Kept").fg(Color::White),
            Cell::new("Coverage").fg(Color::Green),
            Cell::new("Kept Accuracy").fg(Color::White),
            Cell::new("Lower Bound").fg(Color::Yellow),
            Cell::new("Cost / 1k").fg(Color::Blue),
            Cell::new("Status").fg(Color::Green),
        ]);
        let chosen = fit.policy.as_ref().map(|p| p.threshold);
        for p in &fit.points {
            let status = if chosen == Some(p.threshold) {
                "⭐ Chosen"
            } else if p.certified {
                "✅ Reaches target"
            } else {
                ""
            };
            table.add_row(vec![
                Cell::new(format!("{:.3}", p.threshold)),
                Cell::new(p.kept),
                Cell::new(format!("{:.1}%", p.coverage * 100.0)),
                Cell::new(format!("{:.1}%", p.kept_accuracy * 100.0)),
                Cell::new(format!("{:.1}%", p.accuracy_lower_bound * 100.0)),
                Cell::new(format!("${:.2}", p.deferral_cost_per_1000)),
                Cell::new(status),
            ]);
        }
        println!(
            "\n⚖️  Deferral thresholds on {} labelled items:\n{table}",
            fit.labelled_items
        );
        if let Some(p) = &fit.policy {
            println!(
                "\nChosen τ = {:.3}: System 1 keeps {:.1}% of items. With {:.0}% confidence, their accuracy is at least {:.1}%. {:.1}% go to System 2.",
                p.threshold,
                p.coverage * 100.0,
                p.confidence * 100.0,
                p.accuracy_lower_bound * 100.0,
                p.deferral_rate * 100.0
            );
        }
    }
    let rates = Rates {
        gpu_hourly_usd: args.ledger.gpu_hourly_usd,
        system2_cost_per_call_usd: args.system2_cost,
        ..Rates::default()
    };
    let spec_str = match &args.ensemble {
        Some(file) => file.display().to_string(),
        None => spec_arg(&args.checkpoint, args.adapter.as_deref()),
    };
    if let Some(rec) = LedgerRecord::from_defer(&fit, &spec_str, &rates) {
        record_run(&args.ledger, &scored_on(rec, &args.val_data)?);
    }
    if fit.policy.is_none() {
        bail!(
            "No threshold reaches {:.1}% accuracy at {:.0}% confidence on {} labelled items. Even with every kept item correct, that needs at least {} kept items. Add labelled data, or lower --target-accuracy or --confidence.",
            args.target_accuracy * 100.0,
            args.confidence * 100.0,
            fit.labelled_items,
            fit.min_items_needed
        );
    }
    Ok(())
}

fn handle_defer(args: DeferArgs) -> Result<()> {
    match args.action {
        DeferCommands::Fit(fit_args) => handle_defer_fit(fit_args)?,
        DeferCommands::Run(run_args) => {
            let (_, config) = scoring_model(
                &run_args.checkpoint,
                run_args.adapter.as_deref(),
                run_args.ensemble.as_deref(),
            )?;
            let name = model_name(&config);
            let risk_threshold = match (&run_args.policy, run_args.risk_threshold) {
                (Some(path), _) => {
                    let policy: lemmata::engine::DeferPolicy =
                        serde_json::from_reader(std::fs::File::open(path)?)?;
                    let same_checkpoint = config.ensemble.is_none()
                        && (policy.checkpoint == config.checkpoint.repo_id()
                            || config.model_spec().is_recorded_as(&policy.checkpoint)?);
                    if policy.checkpoint != name && !same_checkpoint {
                        eprintln!(
                            "⚠️  The policy was fitted for {}, not {name}. Its accuracy bound does not carry over.",
                            policy.checkpoint
                        );
                    }
                    policy.threshold
                }
                (None, Some(t)) => t,
                (None, None) => bail!(
                    "Pass --policy (from `lemmata defer fit --export-policy`) or --risk-threshold."
                ),
            };
            let questions =
                load_questions_or_inline(run_args.schema.as_deref(), "Department triage")?;
            let items = resolve_data_source(
                std::path::Path::new("data"),
                run_args.file.as_deref(),
                false,
                run_args.text.as_deref(),
            )?
            .read_items_for(&questions)?;
            if items.is_empty() {
                bail!("No items found to route");
            }

            let mut config = config;
            config.probe = load_probe(run_args.probe.as_deref())?;
            let classifier = LayaClassifier::new(config);
            let router = CascadeRouter::new(CascadeConfig {
                risk_threshold,
                system2_cost_per_call: run_args.system2_cost,
            });
            let batch = classifier.classify_batch(&items, &questions)?;
            let decisions: Vec<_> = items
                .iter()
                .zip(batch)
                .map(|(item, (_, res))| router.route_with_result(item, res))
                .collect();

            if run_args.json || matches!(run_args.format, OutputFormat::Json | OutputFormat::Pretty)
            {
                println!("{}", serde_json::to_string_pretty(&decisions)?);
            } else {
                match run_args.format {
                    OutputFormat::Jsonl => {
                        for dec in &decisions {
                            println!("{}", serde_json::to_string(dec)?);
                        }
                    }
                    OutputFormat::Csv => {
                        let mut wtr = csv::Writer::from_writer(std::io::stdout());
                        wtr.write_record(["item_id", "tier", "risk", "cost_usd"])?;
                        for dec in &decisions {
                            wtr.write_record([
                                dec.item_id.as_str(),
                                dec.tier.badge(),
                                &format!("{:.4}", dec.risk),
                                &format!("{:.4}", dec.cost_usd),
                            ])?;
                        }
                        wtr.flush()?;
                    }
                    OutputFormat::Compact => {
                        for dec in &decisions {
                            println!(
                                "{} => {} (risk={:.3}, cost=${:.4})",
                                dec.item_id,
                                dec.tier.badge(),
                                dec.risk,
                                dec.cost_usd
                            );
                        }
                    }
                    _ => {
                        let mut table = Table::new();
                        table.set_header(vec![
                            Cell::new("Item ID").fg(Color::Cyan),
                            Cell::new("Decision").fg(Color::Green),
                            Cell::new("Risk").fg(Color::Yellow),
                            Cell::new("Cost ($)").fg(Color::Magenta),
                        ]);
                        for dec in &decisions {
                            table.add_row(vec![
                                Cell::new(&dec.item_id),
                                Cell::new(dec.tier.badge()),
                                Cell::new(format!("{:.4}", dec.risk)),
                                Cell::new(format!("${:.4}", dec.cost_usd)),
                            ]);
                        }
                        println!("{table}");
                        println!("Risk threshold τ = {risk_threshold:.3}");
                    }
                }
            }
        }
    }
    Ok(())
}

fn handle_attest(args: AttestArgs) -> Result<()> {
    match args.action {
        AttestCommands::Verify(verify_args) => {
            let reader = std::io::BufReader::new(std::fs::File::open(&verify_args.receipt_log)?);
            let mut receipts: Vec<lemmata::engine::DecisionReceipt> = Vec::new();
            for line in std::io::BufRead::lines(reader) {
                let l = line?;
                if !l.trim().is_empty() {
                    receipts.push(serde_json::from_str(&l)?);
                }
            }

            log_status(
                verify_args.json,
                format!(
                    "🔍 Verifying cryptographic decision receipts in: {}",
                    verify_args.receipt_log.display()
                ),
            );
            let report = AttestationEngine::verify_ledger(&receipts, &verify_args.secret_key);

            if verify_args.json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "\n🛡️  Attestation Verification Report:\n   Total Receipts Evaluated : {}\n   Valid Cryptographic Sigs : {}\n   Invalid / Tampered Sigs  : {}\n   Hash Chain Intact        : {}",
                    report.total_receipts,
                    report.valid_receipts,
                    report.invalid_receipts,
                    if report.chain_intact {
                        "✅ YES"
                    } else {
                        "❌ NO (Chain Broken!)"
                    }
                );
                if let Some(idx) = report.broken_link_index {
                    println!("   ⚠️  First broken chain link at receipt #{}", idx);
                }
                for reason in &report.failure_reasons {
                    println!("   ❌ {}", reason);
                }
            }

            if !report.chain_intact || report.invalid_receipts > 0 {
                bail!("Attestation verification failed: Audit trail is tampered or invalid!");
            }
            if !verify_args.json {
                println!(
                    "\n✅ All receipt digests, HMAC-SHA256 signatures, and hash chain links verified."
                );
            }
        }
    }
    Ok(())
}

fn run_taxonomy_classification(
    schema_path: &std::path::Path,
    source: Box<dyn DataSource>,
    spec: &ModelSpec,
    beam: usize,
    path_threshold: f64,
    cache_enabled: bool,
    escalate_only: bool,
    format: OutputFormat,
    output: Option<&std::path::Path>,
    limit: Option<usize>,
) -> Result<()> {
    let schema = HierarchicalSchema::load_from_file(schema_path)?;
    let mut items = source.read_items()?;
    if let Some(limit) = limit {
        items.truncate(limit);
    }
    if items.is_empty() {
        eprintln!("⚠️  No data items found to classify.");
        return Ok(());
    }

    let classifier = LayaClassifier::new(ClassifierConfig::with_model_spec(spec));
    let cache = if cache_enabled {
        Some(std::sync::Arc::new(std::sync::Mutex::new(
            DecisionCache::open(&classifier)?,
        )))
    } else {
        None
    };
    let mut router = HierarchicalRouter::new(schema, classifier)
        .with_beam(beam)
        .with_path_threshold(path_threshold);
    if let Some(cache) = &cache {
        router = router.with_cache(cache.clone());
    }

    let mut results = router.classify_items(&items)?;
    if let Some(cache) = &cache
        && let Ok(c) = cache.lock()
        && let Err(e) = c.save()
    {
        eprintln!("⚠️  The decision cache was not saved: {e:#}");
    }
    if escalate_only {
        results.retain(|r| r.escalated);
    }

    let rendered = match format {
        OutputFormat::Table => HierarchicalRouter::format_table(&results),
        OutputFormat::Csv => HierarchicalRouter::format_csv(&results),
        OutputFormat::Jsonl => HierarchicalRouter::format_jsonl(&results)?,
        OutputFormat::Json | OutputFormat::Pretty => serde_json::to_string_pretty(&results)?,
        OutputFormat::Compact => serde_json::to_string(&results)?,
    };

    if let Some(out_path) = output {
        std::fs::write(out_path, rendered)?;
        println!(
            "💾 Successfully wrote {} hierarchical decision(s) to {}",
            results.len(),
            out_path.display()
        );
    } else {
        println!("{}", rendered);
    }
    Ok(())
}

fn handle_taxonomy(args: lemmata::cli::TaxonomyArgs) -> Result<()> {
    match args.command {
        TaxonomyCommands::Run(run_args) => {
            let spec = resolve_model_spec(&run_args.checkpoint, run_args.adapter.as_deref())?;
            let source = resolve_data_source(
                &run_args.data_dir,
                run_args.file.as_deref(),
                false,
                run_args.text.as_deref(),
            )?;
            run_taxonomy_classification(
                &run_args.schema,
                source,
                &spec,
                run_args.beam,
                run_args.path_threshold,
                run_args.cache,
                run_args.escalate_only,
                run_args.format,
                run_args.output.as_deref(),
                None,
            )
        }
        TaxonomyCommands::Show(tree_args) => {
            let checkpoint = parse_checkpoint(&tree_args.checkpoint)?;
            let schema = HierarchicalSchema::load_from_file(&tree_args.schema)?;
            let budget = checkpoint.head_budget();
            println!(
                "\n🌲 Hierarchical Decision Tree Visualization ({})\n{}\n\n{}",
                checkpoint.repo_id(),
                "=".repeat(65),
                schema.render_ascii_tree(budget)
            );
            Ok(())
        }
        TaxonomyCommands::Validate(val_args) => {
            let checkpoint = parse_checkpoint(&val_args.checkpoint)?;
            let schema = HierarchicalSchema::load_from_file(&val_args.schema)?;
            let budget = checkpoint.head_budget();
            println!(
                "\n🔍 Validating Hierarchical Schema against {} (Head Budget: {} tokens)\n{}\n",
                checkpoint.repo_id(),
                budget,
                "=".repeat(75)
            );
            match schema.validate(budget) {
                Ok(report) => {
                    println!(
                        "✅ Hierarchical schema is structurally VALID!\n   • Root coarse tokens:      ~{} tokens\n   • Max branch tokens:       ~{} tokens\n   • Coarse branches count:   {}\n   • Total leaf classes:      {}\n   • Tree depth:              {} levels",
                        report.root_tokens,
                        report.max_branch_tokens,
                        report.branch_count,
                        report.total_leaf_classes,
                        schema.max_depth()
                    );
                    if report.warnings.is_empty() {
                        println!(
                            "\n✨ Zero warnings: all coarse and fine nodes comfortably fit inside token budget!"
                        );
                    } else {
                        println!("\n⚠️  Warnings encountered ({}):", report.warnings.len());
                        for w in report.warnings {
                            println!("   - {}", w);
                        }
                    }
                    Ok(())
                }
                Err(err) => {
                    eprintln!("❌ Schema validation FAILED:\n   {}", err);
                    bail!("Hierarchical schema validation failed");
                }
            }
        }
        TaxonomyCommands::Bench(bench_args) => {
            let spec = resolve_model_spec(&bench_args.checkpoint, bench_args.adapter.as_deref())?;
            let schema = HierarchicalSchema::load_from_file(&bench_args.schema)?;
            let items = resolve_data_source(
                &bench_args.data_dir,
                bench_args.file.as_deref(),
                false,
                None,
            )?
            .read_items()?;
            if items.is_empty() {
                bail!("No data items found for benchmarking");
            }

            let router = HierarchicalRouter::new(
                schema,
                LayaClassifier::new(ClassifierConfig::with_model_spec(&spec)),
            )
            .with_beam(bench_args.beam)
            .with_path_threshold(bench_args.path_threshold);

            if !bench_args.json {
                println!(
                    "\n⚡ Benchmarking Taxonomy Router...\n   Checkpoint: {} | Samples: {} | Iterations: {}\n{}\n",
                    spec.display_model_id(),
                    items.len(),
                    bench_args.iterations,
                    "=".repeat(70)
                );
            } else {
                eprintln!(
                    "⚡ Benchmarking Taxonomy Router ({}, {} samples)...",
                    spec.display_model_id(),
                    items.len()
                );
            }

            let bench_res = router.benchmark(&items, bench_args.iterations)?;
            if bench_args.json {
                println!("{}", serde_json::to_string_pretty(&bench_res)?);
            } else {
                println!(
                    "📊 Benchmark Results:\n   • Total Evaluated:       {} decisions\n   • Avg Coarse Latency:    {:.2} ms\n   • Avg Fine Latency:      {:.2} ms\n   • Avg Total Latency:     {:.2} ms\n   • Escalation Rate:        {:.1}%\n   • Completion Rate:       {:.1}%\n   • Avg Compound Conf:     {:.3}\n   • Throughput:            {:.1} requests/sec",
                    bench_res.total_samples,
                    bench_res.avg_coarse_latency_ms,
                    bench_res.avg_fine_latency_ms,
                    bench_res.avg_total_latency_ms,
                    bench_res.escalation_rate * 100.0,
                    bench_res.completion_rate * 100.0,
                    bench_res.avg_compound_confidence,
                    bench_res.throughput_qps
                );
            }
            Ok(())
        }
    }
}

/// `--chunk-strategy` for a probe: auto is what the classifier would use for this model.
fn probe_strategy(spec: &ModelSpec, arg: &str) -> Result<lemmata::model::ChunkStrategy> {
    Ok(chunk_strategy_arg(arg)?
        .unwrap_or_else(|| ClassifierConfig::with_model_spec(spec).chunk_strategy))
}

fn handle_probe_fit(args: lemmata::cli::ProbeFitArgs) -> Result<()> {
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
    let spec_str = spec_arg(&args.checkpoint, args.adapter.as_deref());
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

fn handle_probe_refresh(args: lemmata::cli::ProbeRefreshArgs) -> Result<()> {
    let spec = resolve_model_spec(&args.checkpoint, args.adapter.as_deref())?;
    let spec_str = spec_arg(&args.checkpoint, args.adapter.as_deref());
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
            cell(c.ece, n.ece),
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

fn handle_ood(args: lemmata::cli::OodArgs) -> Result<()> {
    use lemmata::engine::{OodDetector, OodProfile};
    match args.action {
        lemmata::cli::OodCommands::Fit(a) => {
            let spec = resolve_model_spec(&a.checkpoint, a.adapter.as_deref())?;
            if spec.family == Checkpoint::AutoRoute {
                bail!(
                    "An OOD profile reads one model's logits. Choose a checkpoint other than route."
                );
            }
            let mut questions = load_questions_from_file(&a.schema)?;
            let qid = match a.question {
                Some(q) => q,
                None if questions.len() == 1 => {
                    questions.keys().next().cloned().unwrap_or_default()
                }
                None => bail!(
                    "The schema has {} questions. Pick one with --question.",
                    questions.len()
                ),
            };
            let items =
                resolve_data_source(std::path::Path::new("data"), Some(&a.file), false, None)?
                    .read_items_for(&questions)?;
            let q = questions
                .remove(&qid)
                .ok_or_else(|| anyhow::anyhow!("Question '{qid}' is not in the schema"))?;
            let questions = std::collections::BTreeMap::from([(qid.clone(), q)]);
            let name = a
                .file
                .file_stem()
                .map_or("ood".into(), |s| s.to_string_lossy().into_owned());
            let classifier = LayaClassifier::with_model_spec(&spec);
            let profile = OodDetector::fit(name, &items, &classifier, &questions, &qid, a.fpr)?;
            write_json_file(&a.output, &profile)?;
            println!(
                "🛰️  OOD profile for '{qid}' on {} from {} items ({} classes): energy threshold {:.3}, flagging about {:.0}% of them. Saved to {}",
                profile.model,
                items.len(),
                profile.target_classes.len(),
                profile.energy_threshold,
                a.fpr * 100.0,
                a.output.display()
            );
        }
        lemmata::cli::OodCommands::Score(a) => {
            let text = std::fs::read_to_string(&a.profile)
                .map_err(|e| anyhow::anyhow!("Failed to read {}: {e}", a.profile.display()))?;
            let profile: OodProfile = serde_json::from_str(&text).map_err(|e| {
                anyhow::anyhow!("{} is not an OOD profile: {e}", a.profile.display())
            })?;
            let spec = resolve_model_spec(&a.checkpoint, a.adapter.as_deref())?;
            profile.ensure_model(&spec)?;
            let question = profile.question.clone().ok_or_else(|| {
                anyhow::anyhow!(
                    "{} does not record its question: it predates `lemmata ood fit`. Refit it with `lemmata ood fit`.",
                    a.profile.display()
                )
            })?;
            let questions =
                std::collections::BTreeMap::from([(profile.question_id.clone(), question)]);
            let detector = OodDetector::new(profile)?;
            let items =
                resolve_data_source(std::path::Path::new("data"), Some(&a.file), false, None)?
                    .read_items_for(&questions)?;
            let evals = detector.evaluate_batch(
                &items,
                &LayaClassifier::with_model_spec(&spec),
                &questions,
            )?;
            let ood_count = evals.iter().filter(|e| e.is_ood).count();
            if let Some(path) = &a.output {
                ensure_parent_dir(path)?;
                let lines: String = evals
                    .iter()
                    .map(|e| serde_json::to_string(e).map(|l| l + "\n"))
                    .collect::<Result<_, _>>()?;
                std::fs::write(path, lines)?;
            }
            if a.format == "json" {
                let out = serde_json::json!({"items": evals, "ood_count": ood_count});
                println!("{}", serde_json::to_string_pretty(&out)?);
                return Ok(());
            }
            let mut table = Table::new();
            table.set_header(vec![
                "Item", "OOD", "Energy z", "Distance", "Anomaly", "Closest", "Action",
            ]);
            for e in &evals {
                table.add_row(vec![
                    e.item_id.clone(),
                    if e.is_ood { "yes" } else { "no" }.to_string(),
                    format!("{:.2}", e.energy_z_score),
                    format!("{:.2}", e.mahalanobis_distance),
                    format!("{:.2}", e.anomaly_score),
                    e.closest_class.clone(),
                    format!("{:?}", e.action),
                ]);
            }
            println!("{table}");
            println!(
                "🛰️  {ood_count} of {} items are out of distribution.",
                evals.len()
            );
        }
    }
    Ok(())
}

fn handle_calibrate(args: CalibrateArgs) -> Result<()> {
    let spec = resolve_model_spec(&args.checkpoint, args.adapter.as_deref())?;
    let checkpoint = spec.family;
    let loss = args
        .loss
        .parse::<CalibrationLoss>()
        .map_err(|e| anyhow::anyhow!(e))?;
    let questions = load_schema_or_default(args.schema.as_deref())?;
    let items = resolve_data_source(&args.data_dir, args.val_data.as_deref(), false, None)?
        .read_items_for(&questions)?;

    if items.is_empty() {
        bail!("No validation items found to calibrate. Check --val-data path or data directory.");
    }

    let dataset_name = args
        .val_data
        .as_ref()
        .and_then(|p| p.file_stem().and_then(|s| s.to_str()))
        .unwrap_or("validation_dataset");

    let mut tuner = CalibrationTuner::with_model_spec(&spec)
        .with_loss(loss)
        .with_bins(args.bins)
        .with_min_bucket_samples(args.min_bucket_samples)
        .with_qats(args.adaptive, args.adaptive_gamma);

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
            eprintln!(
                "🎯 Label bias for '{qid}': accuracy on these {n} samples {:.1}% -> {:.1}%",
                before * 100.0,
                after * 100.0
            );
        }
        for (label, w) in fit.weights {
            *calibrated_config.cost_weights.entry(label).or_insert(1.0) *= w;
        }
    }

    if args.persist_to_model {
        let saved = lemmata::engine::save_checkpoint_calibration_at(
            &spec.active_config_dir(),
            &calibrated_config,
        )?;
        eprintln!(
            "💾 Auto-persisted checkpoint calibration profile to: {}",
            saved.display()
        );
    }

    if let Some(export_path) = &args.export_config {
        write_json_file(export_path, &calibrated_config)?;
        eprintln!(
            "💾 Calibrated agent config exported to: {}",
            export_path.display()
        );
    }

    if args.json {
        println!("{}", CalibrationTuner::format_json(&report)?);
        return Ok(());
    }

    match args.format {
        OutputFormat::Json => println!("{}", CalibrationTuner::format_json(&report)?),
        OutputFormat::Jsonl => println!("{}", serde_json::to_string(&report)?),
        OutputFormat::Compact => println!(
            "ECE: {:.4} -> {:.4} (-{:.1}%) | Buckets: {} | Samples: {}",
            report.average_raw_ece,
            report.average_calibrated_ece,
            report.overall_improvement_pct,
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
                    &format!("{:.4}", b.raw_ece),
                    &format!("{:.4}", b.calibrated_ece),
                ])?;
            }
            wtr.flush()?;
        }
        OutputFormat::Table | OutputFormat::Pretty => {
            println!(
                "{}",
                CalibrationTuner::format_table(&report, args.export_config.as_deref())
            );
        }
    }
    Ok(())
}

fn handle_report(args: ReportArgs) -> Result<()> {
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

fn handle_learn(args: LearnArgs) -> Result<()> {
    let raw_target = args
        .phase
        .as_deref()
        .or(args.topic.as_deref())
        .map(str::trim);

    if args.glossary || raw_target.is_some_and(|t| t.eq_ignore_ascii_case("glossary")) {
        let filter = if args.glossary {
            raw_target.filter(|t| !t.eq_ignore_ascii_case("glossary"))
        } else {
            None
        };
        if args.json {
            let entries = lemmata::engine::build_glossary();
            let filtered: Vec<_> = match filter {
                Some(q) => {
                    let ql = q.to_lowercase();
                    entries
                        .into_iter()
                        .filter(|e| {
                            e.term.to_lowercase().contains(&ql)
                                || e.category.to_lowercase().contains(&ql)
                                || e.definition.to_lowercase().contains(&ql)
                        })
                        .collect()
                }
                None => entries,
            };
            println!("{}", serde_json::to_string_pretty(&filtered)?);
        } else {
            lemmata::engine::print_glossary(filter);
        }
        return Ok(());
    }

    let is_reading_topic = raw_target.is_some_and(|t| {
        matches!(
            t.to_ascii_lowercase().as_str(),
            "reading" | "papers" | "blogs" | "literature" | "references"
        )
    });
    if args.reading || is_reading_topic {
        let phase_num_filter = if args.reading {
            match raw_target {
                Some(t)
                    if !matches!(
                        t.to_ascii_lowercase().as_str(),
                        "reading" | "papers" | "blogs" | "literature" | "references" | "all"
                    ) =>
                {
                    Some(
                        t.parse::<lemmata::engine::CurriculumPhase>()
                            .map_err(|e| anyhow::anyhow!(e))?
                            .number(),
                    )
                }
                _ => None,
            }
        } else {
            None
        };
        if args.json {
            let list = lemmata::engine::learn::build_reading_list(phase_num_filter);
            println!("{}", serde_json::to_string_pretty(&list)?);
        } else {
            lemmata::engine::learn::print_reading_list(phase_num_filter);
        }
        return Ok(());
    }

    if args.all || raw_target.is_some_and(|t| t.eq_ignore_ascii_case("all")) {
        if args.json {
            let lessons: Vec<_> = lemmata::engine::CurriculumPhase::all()
                .into_iter()
                .map(lemmata::engine::build_phase_lesson)
                .collect();
            println!("{}", serde_json::to_string_pretty(&lessons)?);
        } else {
            lemmata::engine::print_all_phases();
        }
        return Ok(());
    }

    let phase_opt = match raw_target {
        Some(t) if !t.eq_ignore_ascii_case("quiz") => Some(
            t.parse::<lemmata::engine::CurriculumPhase>()
                .map_err(|e| anyhow::anyhow!(e))?,
        ),
        _ => None,
    };

    if args.interactive {
        lemmata::engine::run_interactive_session(phase_opt, args.quiz)?;
        return Ok(());
    }

    if args.quiz || raw_target.is_some_and(|t| t.eq_ignore_ascii_case("quiz")) {
        if args.json {
            let all_q = lemmata::engine::build_all_quiz_questions();
            let filtered: Vec<_> = match phase_opt {
                Some(p) => all_q
                    .into_iter()
                    .filter(|q| q.phase == p.number())
                    .collect(),
                None => all_q,
            };
            println!("{}", serde_json::to_string_pretty(&filtered)?);
        } else {
            lemmata::engine::run_quiz_non_interactive(phase_opt.map(|p| p.number()));
        }
        return Ok(());
    }

    if let Some(phase) = phase_opt {
        if args.json {
            let lesson = lemmata::engine::build_phase_lesson(phase);
            println!("{}", serde_json::to_string_pretty(&lesson)?);
        } else {
            lemmata::engine::print_phase_lesson(phase);
        }
        return Ok(());
    }

    if args.json {
        let phases: Vec<_> = lemmata::engine::CurriculumPhase::all()
            .into_iter()
            .map(|p| {
                serde_json::json!({
                    "phase": p.number(),
                    "slug": p.slug(),
                    "title": p.title(),
                    "subtitle": p.subtitle(),
                    "key_takeaways": p.key_takeaways(),
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&phases)?);
    } else {
        lemmata::engine::print_curriculum_overview();
    }
    Ok(())
}

fn handle_guide(args: GuideArgs) -> Result<()> {
    if let Some(dir) = &args.samples {
        let (written, kept) = lemmata::engine::write_sample_files(dir)?;
        for path in &written {
            println!("✅ Wrote {}", path.display());
        }
        for path in &kept {
            println!("⏭️  Kept existing {}", path.display());
        }
        println!(
            "Run the recipes from {}: `lemmata guide quickstart`",
            dir.display()
        );
        return Ok(());
    }
    if args.json {
        let recipes = lemmata::engine::build_workflow_recipes();
        let filtered: Vec<_> = match args.topic.as_deref() {
            Some(q) => {
                let ql = q.to_lowercase();
                recipes
                    .into_iter()
                    .filter(|r| {
                        r.slug.to_lowercase().contains(&ql) || r.title.to_lowercase().contains(&ql)
                    })
                    .collect()
            }
            None => recipes,
        };
        println!("{}", serde_json::to_string_pretty(&filtered)?);
    } else {
        lemmata::engine::print_workflow_guide(args.topic.as_deref());
    }
    Ok(())
}

fn parse_csv_list(opt: &Option<String>) -> Vec<String> {
    opt.as_deref()
        .map(|s| {
            s.split(',')
                .map(str::trim)
                .filter(|x| !x.is_empty())
                .map(String::from)
                .collect()
        })
        .unwrap_or_default()
}

fn handle_dataset(args: DatasetArgs) -> Result<()> {
    match args.action {
        DatasetCommands::Import(imp) => {
            let source = if let Some(file) = &imp.file {
                ImportSource::File(file.clone())
            } else if let Some(dir) = &imp.dir {
                let exts = imp.extensions.as_ref().map(|s| {
                    s.split(',')
                        .map(|x| x.trim().trim_start_matches('.').to_string())
                        .filter(|x| !x.is_empty())
                        .collect()
                });
                ImportSource::Directory {
                    path: dir.clone(),
                    recursive: !imp.no_recursive,
                    extensions: exts,
                }
            } else if let Some(repo_id) = &imp.hf {
                ImportSource::HuggingFace {
                    repo_id: repo_id.clone(),
                    subset: imp.subset.clone(),
                    split: imp.split.clone(),
                    revision: imp.revision.clone(),
                    cache_dir: imp.cache_dir.clone(),
                    dry_run: imp.dry_run,
                }
            } else {
                bail!(
                    "Specify an import source: `--file <PATH>`, `--dir <DIR>`, or `--hf <REPO_ID>`"
                );
            };

            let schema = match &imp.schema {
                Some(p) => Some(load_questions_from_file(p)?),
                None => None,
            };
            let cfg = ImportConfig {
                schema,
                id_col: imp.id_col,
                text_col: imp.text_col,
                state_cols: parse_csv_list(&imp.state_cols),
                meta_cols: parse_csv_list(&imp.meta_cols),
                label_map: parse_key_val_pairs(&imp.label_map)?,
                value_map: parse_value_map_specs(&imp.value_map)?,
                int_labels_from_schema: imp.int_labels_from_schema,
                score_offset: imp.score_offset,
                multi_label_sep: imp.multi_label_sep,
                normalize_nfc: imp.normalize_nfc,
                clean_email: imp.clean_email,
                drop_empty: imp.drop_empty,
                strict: imp.strict,
            };

            let (_, report) = DatasetImporter::import(&cfg, &source, imp.output.as_deref())?;
            if imp.json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print!("{}", DatasetImporter::format_table(&report));
            }
            if let (Some(out), Some(_)) = (&imp.output, &item_transform().preprocessor) {
                eprintln!(
                    "⚠️  {} now holds the output of --preprocessor, and nothing records that: a later command with the flag rewrites its rows again. Import without the flag and pass it to `dataset split`, which records it",
                    out.display()
                );
            }
            Ok(())
        }
        DatasetCommands::Split(sp) => {
            let questions = load_questions_from_file(&sp.schema)?;
            let ratios = if sp.no_cal && sp.ratios.trim() == "0.70,0.10,0.10,0.10" {
                SplitRatios::three_way_no_cal()
            } else {
                let mut r = SplitRatios::from_csv_str(&sp.ratios)?;
                if sp.no_cal && r.cal > 0.0 {
                    r.train += r.cal;
                    r.cal = 0.0;
                    r = r.validated()?;
                }
                r
            };
            let dedup_action = sp.dedup_action.parse::<DedupAction>()?;
            let cfg = SplitConfig {
                ratios,
                seed: sp.seed,
                group_col: sp.group_col,
                dedup_sim: sp.dedup_sim,
                dedup_action,
            };
            let manifest = DatasetSplitter::split_to_dir(&cfg, &sp.file, &questions, &sp.out_dir)?;
            if sp.json {
                println!("{}", serde_json::to_string_pretty(&manifest)?);
            } else {
                print!("{}", DatasetSplitter::format_table(&manifest));
            }
            Ok(())
        }
        DatasetCommands::Verify(ver) => {
            let questions = load_questions_from_file(&ver.schema)?;
            let checkpoint = parse_checkpoint(&ver.checkpoint)?;
            let chunk_strategy = chunk_strategy_arg(&ver.chunk_strategy)?.unwrap_or_default();
            let cfg = DatasetVerifyConfig {
                checkpoint,
                chunk_strategy,
                multi_label: ver.multi_label,
                alpha: ver.alpha,
                target_accuracy: ver.target_accuracy,
                defer_confidence: ver.confidence,
                dedup_sim: ver.dedup_sim,
                allow_partial_gt: ver.allow_partial_gt,
                require_tokenizer: ver.require_tokenizer,
                strict: ver.strict,
            };
            let report = if let Some(sdir) = &ver.split_dir {
                DatasetVerifier::verify_dir(&cfg, sdir, &questions)?
            } else if let Some(fpath) = &ver.file {
                DatasetVerifier::verify_file(&cfg, fpath, &questions)?
            } else {
                bail!("Specify either `--split-dir <DIR>` or `--file <PATH>` for `dataset verify`");
            };

            if ver.json {
                println!("{}", DatasetVerifier::format_json(&report)?);
            } else {
                print!("{}", DatasetVerifier::format_table(&report));
            }
            if !report.ready {
                bail!(
                    "Dataset preflight verification failed ({} failure(s), {} warning(s))",
                    report.fail_count,
                    report.warn_count
                );
            }
            Ok(())
        }
    }
}

fn handle_gpu(args: GpuArgs) -> Result<()> {
    match args.action {
        GpuCommands::Doctor { json } => {
            let report = lemmata::gpu::doctor();
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                lemmata::gpu::print_doctor(&report);
            }
            Ok(())
        }
        GpuCommands::Setup {
            nvme_dir,
            no_warm_uv,
            dry_run,
        } => lemmata::gpu::setup(&lemmata::gpu::SetupOptions {
            scratch_dir: nvme_dir,
            warm_uv: !no_warm_uv,
            dry_run,
        }),
    }
}

/// `finetune run`: train on this host, then verify, and print what to run next.
fn handle_finetune_run(run: lemmata::cli::FinetuneRunArgs, max_len: Option<u32>) -> Result<()> {
    let prep = &run.prepare;
    match lemmata::finetune::run_from_args(&run, max_len)? {
        lemmata::finetune::RunOutcome::Trained { artifacts, report } => {
            let ckpt = prep.checkpoint.trim();
            let (art, schema) = (artifacts.display(), prep.schema.display());
            let val = prep
                .val
                .clone()
                .or_else(|| prep.split_dir.as_ref().map(|d| d.join("val.jsonl")));
            let (mut val_report, mut unreported) = (None, None);
            if run.auto_eval {
                match &val {
                    Some(val) => {
                        // Training picked its best step on val, so its rows are in the
                        // trained-inputs filter that `report` refuses by default.
                        println!(
                            "\n==> Report on {} (training chose its best step on these rows, so the numbers flatter the model; `lemmata experiment` on the test split is the real check)",
                            val.display()
                        );
                        // The report scores the text the model trained on.
                        let exe = std::env::current_exe().unwrap_or_else(|_| "lemmata".into());
                        let mut report = std::process::Command::new(exe);
                        let t = item_transform();
                        if let Some(f) = t
                            .format
                            .and_then(|f| clap::ValueEnum::to_possible_value(&f))
                        {
                            report.env("LEMMATA_TRAJECTORY_FORMAT", f.get_name());
                        }
                        report.env("LEMMATA_MAX_TOOL_CHARS", t.max_tool_chars.to_string());
                        if let Some(cmd) = &t.preprocessor {
                            report.env("LEMMATA_PREPROCESSOR", cmd);
                        }
                        // Its numbers also go into the run ledger.
                        let json = prep.out.join("val_report.json");
                        let status = report
                            .args(["report", "-c", ckpt, "--allow-leakage", "--adapter"])
                            .arg(&artifacts)
                            .arg("--file")
                            .arg(val)
                            .arg("--schema")
                            .arg(&prep.schema)
                            .arg("--output")
                            .arg(&json)
                            .status();
                        let failure = match status {
                            Ok(s) if s.success() => None,
                            Ok(s) => Some(s.to_string()),
                            // An upgrade during training replaced the program.
                            Err(e) => Some(e.to_string()),
                        };
                        if failure.is_none() {
                            val_report = std::fs::read_to_string(&json)
                                .ok()
                                .and_then(|t| serde_json::from_str::<SystemStatsReport>(&t).ok());
                        }
                        // Told after the run is recorded: its GPU time is spent.
                        unreported = failure
                            .map(|e| format!("`lemmata report` on {} failed: {e}", val.display()));
                    }
                    None => eprintln!("⚠️  --auto-eval needs --split-dir or --val"),
                }
            }
            let rates = Rates {
                gpu_hourly_usd: run.ledger.gpu_hourly_usd,
                ..Rates::default()
            };
            let spec_str = spec_arg(ckpt, Some(&artifacts));
            let rec = LedgerRecord::from_finetune(&report.run_id, &spec_str, &artifacts, &rates)
                .and_then(|mut rec| {
                    if let Some(r) = &val_report {
                        rec = rec.with_report(r, &rates);
                    }
                    rec.locked_test_verified_clean =
                        report.row_leakage_checked && report.leaked_item_ids.is_empty();
                    if run.smoke_test {
                        rec.config["smoke_test"] = serde_json::json!(true);
                    }
                    match &val {
                        Some(val) => scored_on(rec, val),
                        None => Ok(rec),
                    }
                });
            match rec {
                Ok(rec) => record_run(&run.ledger, &rec),
                Err(e) => eprintln!("⚠️  Not recorded in the run ledger: {e}"),
            }
            println!(
                "\n✅ {}: {art}\nNext:",
                lemmata::finetune::verified_summary(&report)
            );
            println!("  lemmata classify -c {ckpt} --adapter {art} --schema {schema} \"<text>\"");
            // A base encoder without a task head has no baseline to compare against.
            if let Some(dir) = &prep.split_dir
                && ModelSpec::resolve(ckpt, None).is_ok()
            {
                println!(
                    "  lemmata experiment --base {ckpt} --candidate {art} --split-dir {} --schema {schema}",
                    dir.display()
                );
            }
            unreported.map_or(Ok(()), |e| bail!(e))
        }
        lemmata::finetune::RunOutcome::Interrupted { checkpoints } => {
            exit_interrupted(&checkpoints, run.s3_backup.is_some())
        }
    }
}

/// Training stopped at a checkpoint: print this command with `--resume`, and exit 75.
fn exit_interrupted(checkpoints: &std::path::Path, s3_backup: bool) -> ! {
    let mut argv: Vec<String> = std::env::args().collect();
    if !argv.iter().any(|a| a == "--resume") {
        argv.push("--resume".into());
    }
    let quoted: Vec<String> = argv
        .iter()
        .map(|a| {
            if a.chars()
                .all(|c| c.is_ascii_alphanumeric() || "-_./=:@,+".contains(c))
            {
                a.clone()
            } else {
                format!("'{}'", a.replace('\'', "'\\''"))
            }
        })
        .collect();
    println!(
        "\n⏸  Training stopped at a checkpoint in {} (Spot interruption or a signal).\nResume with:\n  {}",
        checkpoints.display(),
        quoted.join(" ")
    );
    if s3_backup {
        println!("On a new instance, the same command first restores the checkpoints from S3.");
    }
    std::process::exit(lemmata::finetune::EXIT_INTERRUPTED);
}

fn handle_climb(args: lemmata::cli::ClimbArgs) -> Result<()> {
    use lemmata::cli::ClimbCommands as C;
    use lemmata::engine::climb;
    match args.action {
        C::Init {
            split_dir,
            schema,
            out,
            candidates,
            force,
            gpu_hourly_usd,
        } => {
            let opts = climb::InitOptions {
                split_dir,
                schema,
                out,
                candidates,
                force,
                gpu_hourly_usd,
            };
            println!("{}", climb::init(&opts)?);
            println!(
                "Edit it, then: lemmata climb run --plan {} --budget-usd 10",
                opts.out.display()
            );
        }
        C::Run {
            plan,
            budget_usd,
            max_hours,
            resume,
            cpu,
            smoke_test,
            gpu_hourly_usd,
        } => {
            let opts = climb::RunOptions {
                plan,
                budget_usd,
                max_hours,
                resume,
                cpu,
                smoke_test,
                gpu_hourly_usd,
            };
            match climb::run(&opts)? {
                climb::ClimbOutcome::Done => println!(
                    "\n✅ Every stage ran. Next: lemmata climb board --pareto, then lemmata climb finalize --test <split-dir>/test.jsonl"
                ),
                climb::ClimbOutcome::Stopped(why) => {
                    println!("\n⏹  {why} Raise the cap and run again with --resume to go on.")
                }
                climb::ClimbOutcome::Interrupted { checkpoints } => {
                    exit_interrupted(&checkpoints, false)
                }
            }
        }
        C::Board {
            ledger,
            sort,
            pareto,
            format,
            slice_by,
            plan,
        } => {
            use lemmata::engine::ledger as l;
            let all = l::read(&ledger)?;
            let spend = l::training_spend(&all);
            let records = l::board_rows(all, sort, pareto);
            let slice_by = slice_by
                .map(|by| by.parse::<lemmata::engine::SliceBy>())
                .transpose()
                .map_err(|e| anyhow::anyhow!(e))?;
            match (format, slice_by) {
                (ExperimentFormat::Json, None) => {
                    println!("{}", serde_json::to_string_pretty(&records)?)
                }
                (ExperimentFormat::Json, Some(by)) => {
                    let slices = climb::champion_slices(&plan, &by)?;
                    let board = serde_json::json!({"runs": records, "champion_slices": slices});
                    println!("{}", serde_json::to_string_pretty(&board)?);
                }
                (_, by) => {
                    match format {
                        ExperimentFormat::Md => {
                            print!("{}\n{spend}\n", l::board_markdown(&records))
                        }
                        _ => println!("{}\n{spend}", l::board_table(&records)),
                    }
                    if let Some(by) = by {
                        climb::slice_champion(&plan, &by)?;
                    }
                }
            }
        }
        C::Diff {
            run_a,
            run_b,
            plan,
            format,
        } => {
            let (report, fixed) = climb::diff(&plan, &run_a, &run_b)?;
            match format {
                ExperimentFormat::Json => println!(
                    "{}",
                    serde_json::to_string_pretty(
                        &serde_json::json!({"diff": report, "newly_fixed": fixed})
                    )?
                ),
                ExperimentFormat::Md => {
                    print!("{}", PairedExperimentRunner::format_markdown(&report))
                }
                ExperimentFormat::Table => {
                    print!("{}", PairedExperimentRunner::format_table(&report))
                }
            }
            if format != ExperimentFormat::Json && !fixed.is_empty() {
                println!("\n✅ Newly right with {run_b} (wrong with {run_a}):");
                for c in &fixed {
                    println!(
                        "  {} {}: {} (was {}) {}",
                        c.item_id, c.question_id, c.truth, c.candidate_pred, c.snippet
                    );
                }
            }
        }
        C::Finalize {
            test,
            run,
            champion: _,
            baseline,
            plan,
            force,
            format,
        } => {
            let (report, rec) =
                climb::finalize(&plan, &test, run.as_deref(), baseline.as_deref(), force)?;
            match format {
                ExperimentFormat::Json => {
                    println!("{}", PairedExperimentRunner::format_json(&report)?)
                }
                ExperimentFormat::Md => {
                    print!("{}", PairedExperimentRunner::format_markdown(&report))
                }
                ExperimentFormat::Table => {
                    print!("{}", PairedExperimentRunner::format_table(&report))
                }
            }
            eprintln!(
                "📒 Recorded {} for {} on {}: the test split is spent for this run",
                rec.run_id,
                rec.parent_run_id.as_deref().unwrap_or_default(),
                test.display()
            );
        }
    }
    Ok(())
}

fn handle_finetune(args: FinetuneArgs, max_len: Option<u32>) -> Result<()> {
    match args.action {
        FinetuneCommands::Prepare(prep) => {
            let cuda = prep
                .cuda
                .as_deref()
                .unwrap_or("cu126")
                .parse::<lemmata::finetune::CudaBackend>()?;
            let opts = lemmata::finetune::prepare_options(&prep, cuda, max_len)?;
            let report = lemmata::finetune::prepare_bundle(&opts)?;
            if prep.json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "\n📦 Fine-Tuning Bundle Ready: `{}`\n   • Checkpoint : {} ({})\n   • Method     : {}\n   • Splits     : {} train | {} val | {} cal (test.jsonl excluded)\n   • Bundle Dir : {} ({:.1} KB)",
                    report.run_id,
                    report.checkpoint,
                    report.paradigm,
                    report.method,
                    report.train_rows,
                    report.val_rows,
                    report.cal_rows,
                    report.bundle_dir.display(),
                    report.bundle_bytes as f64 / 1024.0
                );
                if let Some(tar) = &report.tar_path {
                    println!("   • Archive    : {}", tar.display());
                }
                for w in &report.warnings {
                    println!("   ⚠️  {w}");
                }
                println!(
                    "   • Next Step  : see `{}` or run `uv run {}/train.py`\n",
                    report.bundle_dir.join("RUN.md").display(),
                    report.bundle_dir.display()
                );
            }
            Ok(())
        }
        FinetuneCommands::Run(run) => handle_finetune_run(*run, max_len),
        FinetuneCommands::Verify(ver) => {
            let opts = lemmata::finetune::VerifyArtifactOptions {
                artifact_dir: ver.artifact,
                split_dir: ver.split_dir,
                test_file: ver.test_file,
                schema_path: ver.schema,
                base_dir: ver.base_dir,
            };
            let report = lemmata::finetune::verify_artifact(&opts)?;
            if ver.json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print!("{}", lemmata::finetune::format_verification_table(&report));
            }
            let mut errors = report.errors;
            if ver.allow_leakage && !errors.is_empty() {
                // It excuses the overlap with the test data and nothing else. An error that is
                // left without a test file is one of the artifact itself.
                errors = lemmata::finetune::verify_artifact(
                    &lemmata::finetune::VerifyArtifactOptions {
                        split_dir: None,
                        test_file: None,
                        ..opts
                    },
                )?
                .errors;
            }
            if !errors.is_empty() {
                bail!(
                    "Fine-tuning artifact verification failed: {}",
                    errors.join("; ")
                );
            }
            Ok(())
        }
        FinetuneCommands::Merge(m) => {
            let report = lemmata::finetune::merge_finetuned_adapter_with_options(
                &m.adapter,
                m.checkpoint.as_deref(),
                &m.output,
                m.force,
                m.f32,
            )?;
            if m.json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "\n🔗 Merged PEFT Adapter into Standalone Checkpoint\n   • Base Dir    : {}\n   • Adapter Dir : {}\n   • Output Dir  : {} ({:.2} MB)\n   • Tensors     : {} total ({} LoRA/DoRA folded, {} overrides)\n   • Header SHA  : {}\n",
                    report.base_dir.display(),
                    report.adapter_dir.display(),
                    report.output_dir.display(),
                    report.merged_file_bytes as f64 / 1_048_576.0,
                    report.total_tensors_written,
                    report.lora_tensors_merged,
                    report.override_tensors_applied,
                    report.merged_header_sha256
                );
            }
            Ok(())
        }
        FinetuneCommands::Push(sync) => {
            let plan = lemmata::finetune::push_bundle(&sync.run, &sync.remote, sync.dry_run)?;
            if sync.dry_run {
                println!("[dry-run] {}", plan.command_line());
            } else {
                println!("✅ {}", plan.description);
            }
            Ok(())
        }
        FinetuneCommands::Pull(sync) => {
            let plan = lemmata::finetune::pull_artifacts(&sync.run, &sync.remote, sync.dry_run)?;
            if sync.dry_run {
                println!("[dry-run] {}", plan.command_line());
            } else {
                println!("✅ {}", plan.description);
            }
            Ok(())
        }
    }
}

fn normalize_candidate_arg(raw: &str) -> String {
    let p = std::path::Path::new(raw.trim());
    if p.is_dir() {
        let nested = p.join("artifacts");
        if nested.is_dir()
            && (nested.join("adapter_config.json").exists()
                || nested.join("model.safetensors").exists()
                || nested.join("training_manifest.json").exists())
        {
            return nested.to_string_lossy().into_owned();
        }
    }
    raw.trim().to_string()
}

/// A candidate's model, its artifact directory, and the ensemble it is when it names an ensemble
/// file. An ensemble's first member stands in for it when the base and schema are inferred.
fn resolve_experiment_candidate(
    raw: &str,
    explicit_base: Option<&str>,
) -> Result<(
    ModelSpec,
    Option<std::path::PathBuf>,
    Option<ConsensusEngine>,
)> {
    let norm = normalize_candidate_arg(raw);
    let p = std::path::Path::new(&norm);
    if ConsensusEngine::is_ensemble_file(p) {
        let engine = ConsensusEngine::load(p)?;
        let first = engine.members()[0].clone();
        let artifact_dir = first
            .adapter_dir
            .clone()
            .or_else(|| first.model_dir.clone());
        return Ok((first, artifact_dir, Some(engine)));
    }
    let spec = if p.is_dir()
        && p.join("adapter_config.json").exists()
        && !p.join("model.safetensors").exists()
    {
        if let Some(base_str) = explicit_base.filter(|b| !b.contains('+')) {
            // `--base` is the baseline. The adapter may have been trained on another base.
            ModelSpec::resolve(base_str, Some(p))
                .or_else(|e| ModelSpec::resolve(&norm, None).map_err(|_| e))?
        } else {
            ModelSpec::resolve(&norm, None)?
        }
    } else {
        ModelSpec::resolve(&norm, None)?
    };
    let artifact_dir = spec.adapter_dir.clone().or_else(|| spec.model_dir.clone());
    Ok((spec, artifact_dir, None))
}

fn handle_experiment(args: ExperimentArgs) -> Result<()> {
    let test_path = match (&args.file, &args.split_dir) {
        (Some(f), _) => f.clone(),
        (None, Some(sdir)) => {
            let p = sdir.join("test.jsonl");
            if !p.exists() {
                bail!(
                    "No `test.jsonl` found inside `--split-dir {}`. Pass `--file <PATH>` explicitly.",
                    sdir.display()
                );
            }
            p
        }
        (None, None) => bail!(
            "Specify `--file <TEST_FILE>` or `--split-dir <SPLITS_DIR>` for `lemmata experiment`"
        ),
    };
    let cal_path = args.cal_file.clone().or_else(|| {
        args.split_dir
            .as_ref()
            .map(|d| d.join("cal.jsonl"))
            .filter(|p| p.exists())
    });
    let dm_path = args.dataset_manifest.clone().or_else(|| {
        args.split_dir
            .as_ref()
            .map(|d| d.join("dataset_manifest.json"))
            .filter(|p| p.exists())
    });

    let mut resolved_candidates = Vec::with_capacity(args.candidate.len());
    for raw_c in &args.candidate {
        resolved_candidates.push(resolve_experiment_candidate(raw_c, args.base.as_deref())?);
    }

    let base_spec = if let Some(base_str) = &args.base {
        ModelSpec::resolve(base_str, None)?
    } else if let Some((_, Some(art_dir), _)) = resolved_candidates.first()
        && let Some(inferred) = infer_base_checkpoint_from_artifact(art_dir)
    {
        ModelSpec::resolve(&inferred, None)?
    } else {
        ModelSpec::from_checkpoint(resolved_candidates[0].0.family)
    };

    // Resolve schema from `--schema`, candidate run's `bundle/schema.json`, or `schema/questions.json`.
    let inferred_bundle_schema = resolved_candidates
        .first()
        .and_then(|(_, art, _)| art.as_ref())
        .and_then(|art| art.parent())
        .map(|run_dir| run_dir.join("bundle/schema.json"))
        .filter(|p| p.exists());
    let questions = if let Some(s) = &args.schema {
        load_questions_from_file(s)?
    } else if let Some(bs) = &inferred_bundle_schema {
        load_questions_from_file(bs)?
    } else {
        load_schema_or_default(None)?
    };

    let test_items = read_dataset_items(&test_path, &questions)?;
    let cal_items = match &cal_path {
        Some(cp) => Some(read_dataset_items(cp, &questions)?),
        None => None,
    };

    let chunk_strategy = chunk_strategy_arg(&args.chunk_strategy)?;
    let calibration_mode = args.calibration_mode.parse::<CalibrationMode>()?;
    let slice_by = match &args.slice_by {
        Some(s) => Some(
            s.parse::<lemmata::engine::SliceBy>()
                .map_err(|e| anyhow::anyhow!(e))?,
        ),
        None => None,
    };

    let overrides = chunk_strategy.is_some()
        || args.hypothesis_template.is_some()
        || args.shortlist_k != 0
        || args.multi_label
        || args.multi_label_threshold != 0.40;
    if overrides && resolved_candidates.iter().any(|c| c.2.is_some()) {
        bail!(
            "An ensemble file's members are served as they were trained, so --chunk-strategy, --hypothesis-template, --shortlist-k, --multi-label, and --multi-label-threshold cannot apply to it. Leave them out."
        );
    }
    let configure_cls = |spec: &ModelSpec| -> LayaClassifier {
        let mut cfg = ClassifierConfig::with_model_spec(spec);
        if let Some(s) = chunk_strategy {
            cfg.chunk_strategy = s;
        }
        cfg.hypothesis_template = args.hypothesis_template.clone();
        cfg.shortlist_k = args.shortlist_k;
        cfg.multi_label |= args.multi_label;
        cfg.multi_label_threshold = args.multi_label_threshold;
        LayaClassifier::new(cfg)
    };

    let base_participant =
        ExperimentParticipant::new(base_spec.display_model_id(), configure_cls(&base_spec));

    let exp_cfg = PairedExperimentConfig {
        calibration_mode,
        bootstrap_samples: args.bootstrap_samples,
        permutations: args.permutations,
        confidence: args.confidence,
        alpha: args.alpha,
        target_accuracy: args.target_accuracy,
        system2_cost: args.system2_cost,
        seed: args.seed,
        slice_by,
        warmup_runs: args.warmup,
        timing_iterations: args.iterations,
        allow_leakage: args.allow_leakage,
        top_regressions: 5,
        min_promote_units: args.min_eval_units,
        allow_calibration_only_promote: args.allow_calibration_only_promote,
    };

    let mut reports = Vec::with_capacity(resolved_candidates.len());
    for (cand_spec, art_dir, ensemble) in resolved_candidates {
        let cand_participant = match ensemble {
            // run_paired checks each member's artifacts.
            Some(engine) => {
                ExperimentParticipant::new(engine.id(), LayaClassifier::new(engine.into_config()))
            }
            None => {
                let participant = ExperimentParticipant::new(
                    cand_spec.display_model_id(),
                    configure_cls(&cand_spec),
                );
                match art_dir {
                    Some(dir) => participant.with_artifact_dir(dir),
                    None => participant,
                }
            }
        };
        let report = PairedExperimentRunner::run_paired(
            &exp_cfg,
            &base_participant,
            &cand_participant,
            &test_items,
            cal_items.as_deref(),
            &questions,
            Some(&test_path),
            dm_path.as_deref(),
        )?;
        reports.push(report);
    }

    let want_json = args.json || args.format == ExperimentFormat::Json;
    if reports.len() == 1 {
        let report = &reports[0];
        if let Some(out_path) = &args.output {
            PairedExperimentRunner::export_report(report, out_path)?;
            log_status(
                want_json,
                format!("💾 Experiment report written to: {}", out_path.display()),
            );
        }
        if want_json {
            println!("{}", PairedExperimentRunner::format_json(report)?);
        } else if args.format == ExperimentFormat::Md {
            print!("{}", PairedExperimentRunner::format_markdown(report));
        } else {
            print!("{}", PairedExperimentRunner::format_table(report));
        }
    } else {
        if let Some(out_path) = &args.output {
            ensure_parent_dir(out_path)?;
            let ext = out_path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let body = if ext == "md" || ext == "markdown" {
                reports
                    .iter()
                    .map(PairedExperimentRunner::format_markdown)
                    .collect::<Vec<_>>()
                    .join("\n---\n\n")
            } else {
                serde_json::to_string_pretty(&reports)?
            };
            std::fs::write(out_path, body)?;
        }
        if want_json {
            println!("{}", serde_json::to_string_pretty(&reports)?);
        } else if args.format == ExperimentFormat::Md {
            for (idx, r) in reports.iter().enumerate() {
                if idx > 0 {
                    println!("\n---\n");
                }
                print!("{}", PairedExperimentRunner::format_markdown(r));
            }
        } else {
            for r in &reports {
                print!("{}", PairedExperimentRunner::format_table(r));
            }
        }
    }

    if args.fail_on_regression
        && let Some(reg) = reports
            .iter()
            .find(|r| r.verdict == ExperimentVerdict::Regressed)
    {
        bail!(
            "Candidate '{}' regressed relative to '{}': {}",
            reg.candidate_label,
            reg.base_label,
            reg.verdict_reasons.join("; ")
        );
    }
    Ok(())
}

fn handle_teacher(args: lemmata::cli::TeacherArgs, max_len: Option<u32>) -> Result<()> {
    use lemmata::cli::TeacherCommands;
    match args.action {
        TeacherCommands::Select(a) => {
            let summary =
                lemmata::teacher::select::run(&lemmata::teacher::select::SelectOptions {
                    unlabeled: a.unlabeled,
                    split_dir: a.split_dir,
                    schema: a.schema,
                    model: resolve_model_spec(&a.checkpoint, a.adapter.as_deref())?,
                    probe: None,
                    policy: a.policy,
                    conformal: a.conformal,
                    ensemble: a.ensemble,
                    ood: a.ood,
                    max_queries: a.max_queries,
                    near_dup_threshold: a.near_dup_threshold,
                    exclude: Vec::new(),
                    output: a.output,
                })?;
            println!(
                "🧑‍🏫 Queued {} of {} pool items in {} ({} already in a split, {} near-duplicates). Flagged: {:?}",
                summary.queued,
                summary.pool_rows,
                summary.output.display(),
                summary.excluded.values().sum::<usize>(),
                summary.near_duplicates,
                summary.flagged
            );
        }
        TeacherCommands::Label(a) => {
            use lemmata::teacher::label::{LabelOptions, run};
            let summary = run(&LabelOptions {
                queue: a.queue.clone(),
                schema: a.schema,
                teacher: a.who.teacher(),
                max_teacher_usd: a.max_teacher_usd,
                retry_errors: a.retry_errors,
                min_teacher_confidence: a.min_teacher_confidence,
                audit_val: a.audit_val,
                audit_val_sample: a.audit_val_sample,
                min_teacher_val_acc: a.min_teacher_val_acc,
                round: a.round,
                output: a.output.clone(),
                audit_cache_dir: std::path::PathBuf::from("runs/teacher/audit"),
            })?;
            if let Some(audit) = &summary.audit {
                println!(
                    "🔎 Val audit{}: accuracy {:.3} on {} rows, kappa {:?}",
                    if audit.cached { " (cached)" } else { "" },
                    audit.accuracy,
                    audit.sample,
                    audit.kappa
                );
            }
            println!(
                "🧑‍🏫 {} of {} items sent passed the gate and are in {} (${:.4} spent). Rejected: {:?}",
                summary.accepted,
                summary.items_sent,
                a.output.display(),
                summary.cost_usd,
                summary.rejected_by_reason
            );
            let rec = LedgerRecord::from_teacher_label(&summary, &a.queue, a.round)?;
            record_run(&a.ledger, &rec);
        }
        TeacherCommands::Refresh(r) => handle_probe_refresh(r)?,
        TeacherCommands::Round(r) => match lemmata::teacher::round::run(&r, max_len)? {
            std::ops::ControlFlow::Continue(rounds) => {
                println!(
                    "\n{}",
                    lemmata::teacher::round::flywheel_table(&rounds, r.target_accuracy)
                );
            }
            std::ops::ControlFlow::Break(checkpoints) => {
                println!(
                    "\n⏸  Tier 2 training stopped at a checkpoint in {} (Spot interruption or a signal). Run the same command again to resume it.",
                    checkpoints.display()
                );
                std::process::exit(lemmata::finetune::EXIT_INTERRUPTED);
            }
        },
    }
    Ok(())
}
