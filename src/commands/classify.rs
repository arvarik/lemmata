//! `lemmata classify`.

use anyhow::{Result, bail};
use comfy_table::{Cell, Color, Table};
use std::io::Write;

use lemmata::cli::OutputFormat;
use lemmata::datasource::DataItem;
use lemmata::engine::primitives::Schema;
use lemmata::engine::{
    AttestationEngine, ConformalProfile, DecisionCache, LayaClassifier, compute_schema_hash,
    deciding_answers,
};
use lemmata::ui::clean;
use lemmata::{create_inline_question, load_questions_from_file, resolve_data_source_filtered};

use super::{
    apply_calibrated_config, chunk_strategy_arg, ensure_parent_dir, keep_data_dir, keep_inputs,
    model_name, open_output_writer, scoring_model, use_probe,
};

/// Whether an item needs a review: one of its [`deciding_answers`] does.
fn escalates(result: &lemmata::model::DecisionResult, threshold: f64) -> bool {
    let answers = deciding_answers(&result.answers);
    answers.values().any(|answer| answer.escalates(threshold))
}

/// Append one signed receipt per decision to `path`, continuing the hash chain of the receipts
/// already in it.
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
        let action = if escalates(decision, escalate_threshold) {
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
    let outputs = [
        ("--output", args.output.as_deref()),
        ("--receipts", args.receipts.as_deref()),
    ];
    let inputs = [
        ("--file", args.file.as_deref()),
        ("--schema", args.schema.as_deref()),
        ("--config", args.config.as_deref()),
        ("--probe", args.probe.as_deref()),
        ("--ensemble", args.ensemble.as_deref()),
        ("--conformal", args.conformal.as_deref()),
    ];
    keep_inputs(&outputs, &inputs)?;
    if let Some(schema) = Schema::open(args.schema.as_deref())? {
        return super::primitives::classify(&args, &schema);
    }
    let inline_text = args.text.as_deref().or(args.positional_text.as_deref());

    let source = resolve_data_source_filtered(
        &args.data_dir,
        args.file.as_deref(),
        args.stdin,
        inline_text,
        args.extensions.as_deref(),
        args.no_recursive,
    )?;
    // Receipts are added to their file, and replace nothing in it.
    keep_data_dir(&outputs[..1], &*source)?;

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
    use_probe(&mut config, args.probe.as_deref())?;
    if let Some(s) = chunk_strategy {
        config.chunk_strategy = s;
    }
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
    let conformal = match &args.conformal {
        Some(path) => {
            let profile = ConformalProfile::load(path)?;
            profile.ensure_fits(classifier.config(), &questions)?;
            Some(profile)
        }
        None => None,
    };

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

    let mut failure = None;
    if !miss_items.is_empty() {
        let batch_misses = classifier.classify_each(&miss_items, &questions)?;
        for ((idx, text), result) in miss_indices.into_iter().zip(miss_texts).zip(batch_misses) {
            match result {
                Ok((id, res)) => {
                    if let Some(c) = &mut cache {
                        c.insert(&text, &schema_hash, &res);
                    }
                    raw_slots[idx] = Some((id, res));
                }
                // The first error tells why: a server that fails gets no more requests.
                Err(e) => failure = failure.or(Some(e)),
            }
        }
    }

    // When an item has no answer, the other answers are saved and written, and then the command
    // fails. Only the items that have an answer go on, so that both lists keep the same order.
    let asked = items.len();
    let (items, raw_results): (Vec<DataItem>, Vec<(String, lemmata::model::DecisionResult)>) =
        std::iter::zip(items, raw_slots)
            .filter_map(|(item, slot)| Some((item, slot?)))
            .unzip();
    if raw_results.is_empty()
        && let Some(e) = failure
    {
        return Err(e);
    }
    let failure = failure.map(|e| {
        let without = asked - raw_results.len();
        e.context(format!(
            "{without} of {asked} items have no answer, and the output holds the others"
        ))
    });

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

    // The labels in the set of each answer, by item and question.
    let sets = conformal.map(|profile| profile.sets(&raw_results));

    let indexed_results: Vec<(usize, (String, lemmata::model::DecisionResult))> =
        if args.escalate_only {
            raw_results
                .into_iter()
                .enumerate()
                .filter(|(_, (_, res))| escalates(res, args.escalate_threshold))
                .collect()
        } else {
            raw_results.into_iter().enumerate().collect()
        };
    let as_json = || -> Result<Vec<(&String, serde_json::Value)>> {
        let rows = indexed_results.iter().map(|(i, (id, res))| {
            let mut res = serde_json::to_value(res)?;
            for (qid, set) in sets.iter().flat_map(|sets| &sets[*i]) {
                res["answers"][qid]["prediction_set"] = serde_json::json!(set);
            }
            Ok((id, res))
        });
        rows.collect()
    };
    let set_of = |i: usize, qid: &str, sep: &str| {
        let set = sets.as_ref()?[i].get(qid).map(|set| set.join(sep));
        Some(set.unwrap_or_default())
    };

    let mut out_writer = open_output_writer(args.output.as_deref())?;

    match args.format {
        OutputFormat::Json => writeln!(out_writer, "{}", serde_json::to_string(&as_json()?)?)?,
        OutputFormat::Pretty => {
            writeln!(out_writer, "{}", serde_json::to_string_pretty(&as_json()?)?)?
        }
        OutputFormat::Jsonl => {
            for (id, res) in as_json()? {
                let row = serde_json::json!({ "id": id, "answers": res["answers"], "latency_ms": res["latency_ms"] });
                writeln!(out_writer, "{}", serde_json::to_string(&row)?)?;
            }
        }
        OutputFormat::Csv => {
            let mut wtr = csv::Writer::from_writer(out_writer);
            let header = [
                "item_id",
                "question_id",
                "prediction",
                "confidence",
                "act_probability",
                "latency_ms",
            ];
            let set = sets.is_some().then_some("prediction_set");
            wtr.write_record(header.into_iter().chain(set))?;
            for (i, (id, res)) in &indexed_results {
                for (qid, ans) in &res.answers {
                    let row = [
                        id.clone(),
                        qid.clone(),
                        format_answer_value(ans, "; "),
                        format!("{:.4}", ans.confidence),
                        ans.act_probability
                            .map(|p| format!("{:.4}", p))
                            .unwrap_or_default(),
                        format!("{:.2}", res.latency_ms),
                    ];
                    wtr.write_record(row.into_iter().chain(set_of(*i, qid, "; ")))?;
                }
            }
            wtr.flush()?;
        }
        OutputFormat::Compact => {
            for (i, (id, res)) in &indexed_results {
                write!(out_writer, "{} => ", clean(id))?;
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
                    if let Some(set) = set_of(*i, qid, ", ") {
                        write!(out_writer, "{{{set}}} ")?;
                    }
                }
                writeln!(out_writer, "[{:.1}ms]", res.latency_ms)?;
            }
        }
        OutputFormat::Table => {
            let mut table = Table::new();
            let header = [
                Cell::new("Item ID").fg(Color::Cyan),
                Cell::new("Input Snippet").fg(Color::White),
                Cell::new("Question").fg(Color::Blue),
                Cell::new("Prediction").fg(Color::Green),
                Cell::new("Confidence").fg(Color::Yellow),
                Cell::new("Escalate?").fg(Color::DarkGrey),
                Cell::new("Latency").fg(Color::DarkGrey),
            ];
            let set = sets.is_some().then(|| Cell::new("Prediction Set"));
            table.set_header(header.into_iter().chain(set));

            for (orig_idx, (id, res)) in &indexed_results {
                let snippet = items
                    .get(*orig_idx)
                    .map(|it| clean(&it.preview_text(40)))
                    .unwrap_or_default();
                for (qid, ans) in &res.answers {
                    let pred_str = match ans.noul {
                        Some(n) => format!("true: {:.2}%", n * 100.0),
                        None => format_answer_value(ans, ", "),
                    };
                    let esc_str = if ans.escalates(args.escalate_threshold) {
                        "YES (⚠️)"
                    } else {
                        "no"
                    };
                    let row = [
                        Cell::new(clean(id)),
                        Cell::new(&snippet),
                        Cell::new(qid),
                        Cell::new(pred_str),
                        Cell::new(format!("{:.1}%", ans.confidence * 100.0)),
                        Cell::new(esc_str),
                        Cell::new(format!("{:.1}ms", res.latency_ms)),
                    ];
                    let set = set_of(*orig_idx, qid, ", ").map(Cell::new);
                    table.add_row(row.into_iter().chain(set));
                }
            }

            writeln!(
                out_writer,
                "\n{table}\n\nClassified {} items across {} questions using {} checkpoint.\n",
                indexed_results.len(),
                questions.len(),
                model_name(classifier.config())
            )?;
        }
    }

    failure.map_or(Ok(()), Err)
}

pub(super) fn format_answer_value(ans: &lemmata::model::DecisionAnswer, sep: &str) -> String {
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
