//! `lemmata taxonomy`.

use anyhow::{Result, bail};

use lemmata::cli::{OutputFormat, TaxonomyCommands};
use lemmata::datasource::DataSource;
use lemmata::engine::{ClassifierConfig, DecisionCache, HierarchicalRouter, LayaClassifier};
use lemmata::model::{HierarchicalSchema, ModelSpec};
use lemmata::resolve_data_source;

use super::{keep_data_dir, keep_inputs, parse_checkpoint, resolve_model_spec, write_output};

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
) -> Result<()> {
    let schema = HierarchicalSchema::load_from_file(schema_path)?;
    let items = source.read_items()?;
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
        write_output(out_path, rendered)?;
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
