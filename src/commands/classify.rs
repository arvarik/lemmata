//! `lemmata classify`.

use anyhow::{Result, bail};
use comfy_table::{Cell, Color, Table};
use std::io::Write;

use lemmata::cli::OutputFormat;
use lemmata::datasource::{DataItem, DataSource};
use lemmata::engine::{AttestationEngine, DecisionCache, LayaClassifier, compute_schema_hash};
use lemmata::{create_inline_question, load_questions_from_file, resolve_data_source_filtered};

use super::taxonomy::run_taxonomy_classification;
use super::{
    apply_calibrated_config, chunk_strategy_arg, ensure_parent_dir, load_probe, model_name,
    open_output_writer, resolve_model_spec, scoring_model,
};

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

pub fn handle_classify(args: lemmata::cli::ClassifyArgs) -> Result<()> {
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
