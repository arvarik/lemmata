//! `lemmata taxonomy`.

use std::path::Path;

use anyhow::{Result, bail};

use lemmata::cli::{OutputFormat, TaxonomyCommands};
use lemmata::datasource::{DataItem, DataSource};
use lemmata::engine::{ClassifierConfig, DecisionCache, HierarchicalRouter, LayaClassifier};
use lemmata::model::{HierarchicalSchema, ModelSpec};
use lemmata::resolve_data_source;
use lemmata::ui::term::{self, ColorMode, Column, Report, Table, Verdict, WarningBag};

use super::{
    guard_leakage, keep_data_dir, keep_inputs, log_status, parse_checkpoint, resolve_model_spec,
    write_output,
};

/// The items of `source`, without the label columns that `schema` knows.
fn read_items(source: &dyn DataSource, schema: &HierarchicalSchema) -> Result<Vec<DataItem>> {
    source.read_items_for(&schema.node_questions()?)
}

fn run_taxonomy_classification(
    schema_path: &std::path::Path,
    source: Box<dyn DataSource>,
    spec: &ModelSpec,
    beam: usize,
    path_threshold: f64,
    raw_path_product: bool,
    cache_enabled: bool,
    escalate_only: bool,
    format: OutputFormat,
    output: Option<&std::path::Path>,
) -> Result<()> {
    let schema = HierarchicalSchema::load_from_file(schema_path)?;
    let items = read_items(source.as_ref(), &schema)?;
    if items.is_empty() {
        lemmata::ui::warn("No data items found to classify.");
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
        .with_path_threshold(path_threshold)
        .with_raw_path_product(raw_path_product);
    if let Some(cache) = &cache {
        router = router.with_cache(cache.clone());
    }

    let mut results = router.classify_items(&items)?;
    if let Some(cache) = &cache
        && let Ok(c) = cache.lock()
        && let Err(e) = c.save()
    {
        lemmata::ui::warn(&format!("The decision cache was not saved: {e:#}"));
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
        write_output(out_path, rendered)?;
        println!(
            "{}",
            term::pass(
                &format!(
                    "Wrote {} hierarchical decisions to {}.",
                    results.len(),
                    out_path.display()
                ),
                ColorMode::for_stdout()
            )
        );
    } else if !rendered.is_empty() {
        // JSONL and CSV end their last line themselves, and an empty line is no row.
        println!("{}", rendered.trim_end_matches('\n'));
    }
    Ok(())
}

pub fn handle_taxonomy(args: lemmata::cli::TaxonomyArgs) -> Result<()> {
    match args.command {
        TaxonomyCommands::Run(run_args) => {
            let outputs = [("--output", run_args.output.as_deref())];
            let inputs = [
                ("--file", run_args.file.as_deref()),
                ("--schema", Some(&*run_args.schema)),
            ];
            keep_inputs(&outputs, &inputs)?;
            let spec = resolve_model_spec(&run_args.checkpoint, run_args.adapter.as_deref())?;
            let source = resolve_data_source(
                &run_args.data_dir,
                run_args.file.as_deref(),
                false,
                run_args.text.as_deref(),
            )?;
            keep_data_dir(&outputs, &*source)?;
            run_taxonomy_classification(
                &run_args.schema,
                source,
                &spec,
                run_args.beam,
                run_args.path_threshold,
                run_args.raw_path_product,
                run_args.cache,
                run_args.escalate_only,
                run_args.format,
                run_args.output.as_deref(),
            )
        }
        TaxonomyCommands::Show(tree_args) => {
            let checkpoint = parse_checkpoint(&tree_args.checkpoint)?;
            let schema = HierarchicalSchema::load_from_file(&tree_args.schema)?;
            let budget = checkpoint.head_budget();
            println!(
                "{}\n\n{}",
                term::pass(
                    &format!(
                        "Taxonomy tree for {} (budget {} tok)",
                        checkpoint.repo_id(),
                        budget
                    ),
                    ColorMode::for_stdout()
                ),
                schema.render_ascii_tree(budget)
            );
            Ok(())
        }
        TaxonomyCommands::Validate(val_args) => {
            let checkpoint = parse_checkpoint(&val_args.checkpoint)?;
            let schema = HierarchicalSchema::load_from_file(&val_args.schema)?;
            let budget = checkpoint.head_budget();
            match schema.validate(budget) {
                Ok(report) => {
                    let mut table = Table::new([Column::left("Metric"), Column::right("Value")]);
                    table
                        .row([
                            "Root coarse tokens",
                            &format!("~{} tok", report.root_tokens),
                        ])
                        .row([
                            "Max branch tokens",
                            &format!("~{} tok", report.max_branch_tokens),
                        ])
                        .row(["Coarse branches", &report.branch_count.to_string()])
                        .row(["Leaf classes", &report.total_leaf_classes.to_string()])
                        .row(["Tree depth", &format!("{} levels", schema.max_depth())]);
                    let mut warnings = WarningBag::new();
                    warnings.extend(&report.warnings);
                    let mut rep = Report::status(
                        if warnings.is_empty() {
                            Verdict::Pass
                        } else {
                            Verdict::Warn
                        },
                        format!(
                            "Taxonomy {} is valid for {} (budget {} tok, {} warnings).",
                            val_args.schema.display(),
                            checkpoint.short_name(),
                            budget,
                            warnings.len()
                        ),
                    )
                    .table(table)
                    .warnings(warnings);
                    if report.warnings.is_empty() {
                        rep = rep.note("All coarse and fine nodes fit within the token budget.");
                    }
                    rep.print()?;
                    Ok(())
                }
                Err(err) => {
                    let _ = term::eprint_error(
                        "Hierarchical schema validation failed.",
                        &err.to_string(),
                        &[format!(
                            "lemmata taxonomy show --schema {} -c {}",
                            term::shell_path(&val_args.schema),
                            term::shell_quote(&val_args.checkpoint)
                        )],
                    );
                    bail!("Hierarchical schema validation failed");
                }
            }
        }
        TaxonomyCommands::Eval(args) => {
            let spec = resolve_model_spec(&args.checkpoint, args.adapter.as_deref())?;
            let schema = HierarchicalSchema::load_from_file(&args.schema)?;
            let source = resolve_data_source(Path::new("data"), Some(&args.file), false, None)?;
            let items = read_items(source.as_ref(), &schema)?;
            let config = ClassifierConfig::with_model_spec(&spec);
            guard_leakage(
                std::slice::from_ref(&spec),
                &config,
                Some(&args.file),
                &items,
                &schema.node_questions()?,
                args.allow_leakage,
            )?;
            log_status(
                args.json,
                format!(
                    "Evaluating {} items against taxonomy paths with {}...",
                    items.len(),
                    spec.display_model_id()
                ),
            );
            let router = HierarchicalRouter::new(schema, LayaClassifier::new(config))
                .with_beam(args.beam)
                .with_path_threshold(args.path_threshold)
                .with_raw_path_product(args.raw_path_product);
            let (evaluation, metrics) = router.evaluate(&items, Some(&args.file))?;
            let report = &evaluation.report;
            if metrics.items == 0 {
                let why = report.label_warning().unwrap_or_default();
                bail!(
                    "No item has a label that is a leaf of the taxonomy. Write a label as a path (`cards/lost_or_stolen`), or as one label per level. {why}"
                );
            }
            if args.json {
                let mut json = serde_json::to_value(report)?;
                json["taxonomy"] = serde_json::to_value(&metrics)?;
                println!("{}", serde_json::to_string_pretty(&json)?);
            } else {
                println!("{}\n{}", metrics.to_table(), report.to_table());
            }
            Ok(())
        }
        TaxonomyCommands::Bench(bench_args) => {
            let spec = resolve_model_spec(&bench_args.checkpoint, bench_args.adapter.as_deref())?;
            let schema = HierarchicalSchema::load_from_file(&bench_args.schema)?;
            let source = resolve_data_source(
                &bench_args.data_dir,
                bench_args.file.as_deref(),
                false,
                None,
            )?;
            let items = read_items(source.as_ref(), &schema)?;
            if items.is_empty() {
                bail!("No data items found for benchmarking");
            }

            let router = HierarchicalRouter::new(
                schema,
                LayaClassifier::new(ClassifierConfig::with_model_spec(&spec)),
            )
            .with_beam(bench_args.beam)
            .with_path_threshold(bench_args.path_threshold)
            .with_raw_path_product(bench_args.raw_path_product);

            let _ = term::eprint_status(&format!(
                "Benchmarking taxonomy router ({}, {} samples, {} iterations)...",
                spec.display_model_id(),
                items.len(),
                bench_args.iterations
            ));

            let bench_res = router.benchmark(&items, bench_args.iterations)?;
            if bench_args.json {
                println!("{}", serde_json::to_string_pretty(&bench_res)?);
            } else {
                let mut table = Table::new([Column::left("Metric"), Column::right("Value")]);
                table
                    .row([
                        "Decisions",
                        &term::fmt_count(bench_res.total_samples as u64),
                    ])
                    .row([
                        "Avg coarse latency",
                        &term::fmt_ms(bench_res.avg_coarse_latency_ms),
                    ])
                    .row([
                        "Avg fine latency",
                        &term::fmt_ms(bench_res.avg_fine_latency_ms),
                    ])
                    .row([
                        "Avg total latency",
                        &term::fmt_ms(bench_res.avg_total_latency_ms),
                    ])
                    .row(["Escalation rate", &term::fmt_pct(bench_res.escalation_rate)])
                    .row(["Completion rate", &term::fmt_pct(bench_res.completion_rate)])
                    .row([
                        "Avg confidence",
                        &term::fmt_score(bench_res.avg_compound_confidence),
                    ])
                    .row([
                        "Throughput",
                        &format!("{:.1} req/s", bench_res.throughput_qps),
                    ]);
                Report::status(
                    Verdict::Pass,
                    format!(
                        "Taxonomy bench: {} avg ({:.1} req/s)  {}",
                        term::fmt_ms(bench_res.avg_total_latency_ms),
                        bench_res.throughput_qps,
                        spec.display_model_id()
                    ),
                )
                .table(table)
                .print()?;
            }
            Ok(())
        }
    }
}
