//! `classify` and `eval` for a schema with a `rank`, `span`, or `extract` question.
//! Questions of the other types in the same file are answered and measured as always.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde_json::{Map, Value, json};

use lemmata::cli::{ClassifyArgs, EvalArgs, OutputFormat, ReportFormat};
use lemmata::datasource::DataItem;
use lemmata::engine::primitives::{Answer, Schema};
use lemmata::engine::{
    ClassifierConfig, EvalEngine, EvalOptions, EvalReport, Gates, LayaClassifier, check_gates,
};
use lemmata::model::ModelSpec;
use lemmata::resolve_data_source_filtered;
use lemmata::ui::term::{self, Cell, ColorMode, Column, Report, Table, Verdict};

use super::classify::format_answer_value;
use super::{
    apply_calibrated_config, chunk_strategy_arg, guard_leakage, keep_data_dir, log_status,
    model_name, open_output_writer, write_json_file,
};

/// Refuse an option that was given and does not cover the new questions, with the name of one.
fn refuse(schema: &Schema, options: &[(&str, bool)]) -> Result<()> {
    let (id, kind) = schema.first_primitive().unwrap_or_default();
    if let Some((option, _)) = options.iter().find(|(_, given)| *given) {
        bail!(
            "{option} does not cover question '{id}', which has the type {kind}. Leave it out, or use it with a schema that has only choice, score, and noul questions."
        );
    }
    Ok(())
}

/// The model and the rows of one command.
struct Run<'a> {
    checkpoint: &'a str,
    adapter: Option<&'a Path>,
    chunk_strategy: &'a str,
    config: Option<&'a Path>,
    temperature: Option<f64>,
    escalate_threshold: f64,
    data_dir: &'a Path,
    file: Option<&'a Path>,
    stdin: bool,
    text: Option<&'a str>,
    extensions: Option<&'a str>,
    no_recursive: bool,
    output: Option<&'a Path>,
    /// For a measurement: whether it may read rows that the model was trained on.
    allow_leakage: Option<bool>,
}

impl Run<'_> {
    fn load(&self, schema: &Schema) -> Result<(ClassifierConfig, Vec<DataItem>)> {
        if schema.plain().is_empty() {
            // They change only the answers of choice, score, and noul questions.
            let threshold = self.escalate_threshold != 0.5;
            refuse(
                schema,
                &[
                    ("--temperature", self.temperature.is_some()),
                    ("--escalate-threshold", threshold),
                ],
            )?;
        }
        // Only a model that lemmata loads itself can have the heads, so this asks no server and starts
        // no Python code.
        let spec = ModelSpec::resolve(self.checkpoint, self.adapter).with_context(|| {
            let (id, kind) = schema.first_primitive().unwrap_or_default();
            format!(
                "Question '{id}' has the type {kind}, and needs a model that was fine-tuned for it"
            )
        })?;
        let mut config = ClassifierConfig::with_model_spec(&spec);
        let source = resolve_data_source_filtered(
            self.data_dir,
            self.file,
            self.stdin,
            self.text,
            self.extensions,
            self.no_recursive,
        )?;
        keep_data_dir(&[("--output", self.output)], &*source)?;
        let items = source.read_items_for(&schema.label_ids(false))?;
        if let Some(allow) = self.allow_leakage {
            guard_leakage(&[spec], &config, self.file, &items, &schema.entries, allow)?;
        }
        if let Some(strategy) = chunk_strategy_arg(self.chunk_strategy)? {
            config.chunk_strategy = strategy;
        }
        if let Some(path) = self.config {
            apply_calibrated_config(&mut config, path, self.temperature.is_none())?;
        }
        if let Some(t) = self.temperature {
            config.temperature = t;
            if self.config.is_none() {
                config.temperature_by_options.clear();
            }
        }
        config.escalate_threshold = self.escalate_threshold;
        Ok((config, items))
    }
}

pub fn classify(args: &ClassifyArgs, schema: &Schema) -> Result<()> {
    refuse(
        schema,
        &[
            ("--ensemble", args.ensemble.is_some()),
            ("--probe", args.probe.is_some()),
            ("--conformal", args.conformal.is_some()),
            ("--hypothesis-template", args.hypothesis_template.is_some()),
            ("--receipts", args.receipts.is_some()),
            ("--cache", args.cache),
            ("--escalate-only", args.escalate_only),
            // A model that was trained with --multi-label answers its choice questions so by itself.
            ("--multi-label", args.multi_label),
        ],
    )?;
    let run = Run {
        checkpoint: &args.checkpoint,
        adapter: args.adapter.as_deref(),
        chunk_strategy: &args.chunk_strategy,
        config: args.config.as_deref(),
        temperature: ((args.temperature - 1.0).abs() > 1e-6).then_some(args.temperature),
        escalate_threshold: args.escalate_threshold,
        data_dir: &args.data_dir,
        file: args.file.as_deref(),
        stdin: args.stdin,
        text: args.text.as_deref().or(args.positional_text.as_deref()),
        extensions: args.extensions.as_deref(),
        no_recursive: args.no_recursive,
        output: args.output.as_deref(),
        allow_leakage: None,
    };
    let (mut config, mut items) = run.load(schema)?;
    items.truncate(args.limit.unwrap_or(usize::MAX));
    if items.is_empty() {
        lemmata::ui::warn("No data items found to classify. Check input path or data/ folder.");
        return Ok(());
    }
    config.multi_label_threshold = args.multi_label_threshold;
    let classifier = LayaClassifier::new(config);
    let results = schema.classify(&classifier, &items)?;

    // One line for each answer: its item, question, prediction, and confidence. Only the older
    // question types have an escalation.
    let answers = items.iter().zip(&results).flat_map(|(item, (_, result))| {
        result.answers.iter().map(move |(qid, answer)| {
            let (text, sure, plain) = match answer {
                Answer::Plain(a) => (format_answer_value(a, "; "), a.confidence, Some(a)),
                Answer::Primitive(a) => {
                    let (text, sure) = a.summary(&item.state_text());
                    (text, sure, None)
                }
            };
            (item, qid.clone(), text, sure, plain, result.latency_ms)
        })
    });
    let mut out = open_output_writer(args.output.as_deref())?;
    match args.format {
        OutputFormat::Json => writeln!(out, "{}", serde_json::to_string(&results)?)?,
        OutputFormat::Pretty => writeln!(out, "{}", serde_json::to_string_pretty(&results)?)?,
        OutputFormat::Jsonl => {
            for (id, r) in &results {
                let row = json!({"id": id, "answers": r.answers, "latency_ms": r.latency_ms});
                writeln!(out, "{row}")?;
            }
        }
        OutputFormat::Csv => {
            let mut csv = csv::Writer::from_writer(out);
            csv.write_record([
                "item_id",
                "question_id",
                "prediction",
                "confidence",
                "act_probability",
                "latency_ms",
            ])?;
            for (item, qid, text, sure, plain, ms) in answers {
                let act = plain.and_then(|a| a.act_probability);
                let act = act.map_or(String::new(), |p| format!("{p:.4}"));
                let numbers = (format!("{sure:.4}"), format!("{ms:.2}"));
                csv.write_record([&item.id, &qid, &text, &numbers.0, &act, &numbers.1])?;
            }
            csv.flush()?;
        }
        OutputFormat::Compact => {
            for (item, qid, text, sure, _, _) in answers {
                writeln!(out, "{} => {qid}:{text} ({:.2}%)", item.id, sure * 100.0)?;
            }
        }
        OutputFormat::Table => {
            let color = if args.output.is_some() {
                ColorMode::Never
            } else {
                ColorMode::for_stdout()
            };
            let mut table = Table::new([
                Column::left("Item"),
                Column::left("Question"),
                Column::left("Answer"),
                Column::right("Conf"),
                Column::left("Esc"),
                Column::right("Time"),
            ]);
            for (item, qid, text, sure, plain, ms) in answers {
                let esc = match plain {
                    Some(a) if a.escalates(args.escalate_threshold) => {
                        Cell::status(Verdict::Warn, "yes")
                    }
                    Some(_) => Cell::text("no"),
                    None => Cell::text(term::DASH),
                };
                table.row([
                    Cell::text(&item.id),
                    Cell::text(qid),
                    Cell::text(text),
                    Cell::text(term::fmt_pct(sure)),
                    esc,
                    Cell::text(term::fmt_ms(ms)),
                ]);
            }
            let model_full = model_name(classifier.config());
            let model_short = model_full.rsplit('/').next().unwrap_or(&model_full);
            let rep = Report::status(
                Verdict::Pass,
                format!(
                    "Classified {} items across {} questions  {model_short}",
                    term::fmt_count(results.len() as u64),
                    schema.entries.len()
                ),
            )
            .table(table);
            write!(out, "{}", rep.render(color))?;
        }
    }
    Ok(())
}

/// The metrics of a run: the report of the `choice`, `score`, and `noul` questions, when the file
/// has some, and each other question's own metrics.
struct Measured {
    plain: Option<EvalReport>,
    primitives: BTreeMap<String, Map<String, Value>>,
}

impl Measured {
    fn new(run: &Run, schema: &Schema) -> Result<Self> {
        let (config, items) = run.load(schema)?;
        // A run without data must not pass its gates.
        if items.is_empty() {
            bail!("The data source has no items to evaluate.");
        }
        let classifier = LayaClassifier::new(config);
        let results = schema.answer_labeled(&classifier, &items)?;
        let primitives = schema.metrics(&items, &results);
        for (id, m) in &primitives {
            if let Some(first) = m.get("first_invalid_label").and_then(Value::as_str) {
                lemmata::ui::warn(&format!(
                    "{} labels of question '{id}' were left out, first of {first}",
                    m["invalid_labels"]
                ));
            }
        }
        let questions = schema.plain();
        let plain = if questions.is_empty() {
            None
        } else {
            let results: Vec<_> = results
                .iter()
                .map(|(id, r)| (id.clone(), r.plain()))
                .collect();
            let mut engine = EvalEngine::new(&classifier, EvalOptions::default());
            if let Some(file) = run.file {
                engine = engine.with_data_file(file)?;
            }
            let evaluation = engine.evaluate_results(&items, &questions, &results)?;
            if let Some(warning) = evaluation.report.label_warning() {
                lemmata::ui::warn(&warning);
            }
            Some(evaluation.report)
        };
        let labeled = plain.as_ref().is_some_and(|r| r.overall.sample_count > 0)
            || primitives.values().any(|m| m["labeled"] != 0);
        if !labeled {
            bail!(
                "No ground-truth labels matched between data items and questions. A row has its labels as {{\"ground_truth\": {{\"<question>\": <label>}}}}."
            );
        }
        Ok(Self { plain, primitives })
    }

    /// The report's JSON, with the other questions under `primitives`.
    fn to_json(&self) -> Result<Value> {
        let mut json = match &self.plain {
            Some(report) => serde_json::to_value(report)?,
            None => json!({}),
        };
        json["primitives"] = json!(self.primitives);
        Ok(json)
    }

    fn to_table(&self) -> String {
        let color = ColorMode::for_stdout();
        let mut text = self
            .plain
            .as_ref()
            .map_or(String::new(), |r| r.to_table_stdout() + "\n");
        for (id, metrics) in &self.primitives {
            let mut table = Table::new([Column::left("Metric"), Column::right("Value")]);
            for (name, value) in metrics {
                match value {
                    Value::Null => {
                        table.row([name.as_str(), term::DASH]);
                    }
                    Value::Number(n) if n.is_f64() => {
                        table.row([name.clone(), term::fmt_score(n.as_f64().unwrap_or(0.0))]);
                    }
                    Value::Number(n) => {
                        table.row([name.clone(), n.to_string()]);
                    }
                    _ => continue,
                }
            }
            let kind = metrics["type"].as_str().unwrap_or_default();
            text += &format!(
                "{}\n{}\n\n",
                term::pass(&format!("Question {id} ({kind})"), color),
                table.render(color)
            );
        }
        text
    }
}

pub fn eval(args: &EvalArgs, schema: &Schema) -> Result<()> {
    let is_table = |path: &Path| {
        let extension = path.extension().unwrap_or_default().to_ascii_lowercase();
        ["csv", "md", "html"].iter().any(|k| extension == *k)
    };
    let json = args.json || args.format == ReportFormat::Json;
    refuse(
        schema,
        &[
            ("--ensemble", args.ensemble.is_some()),
            ("--probe", args.probe.is_some()),
            ("--hypothesis-template", args.hypothesis_template.is_some()),
            ("--slice-by", args.slice_by.is_some()),
            ("--baseline", args.baseline.is_some()),
            ("--save-baseline", args.save_baseline.is_some()),
            ("--predictions-out", args.predictions_out.is_some()),
            ("--html-out", args.html_out.is_some()),
            (
                "A --format other than table and json",
                !json && args.format != ReportFormat::Table,
            ),
            (
                "A .csv, .md, or .html file as --output",
                args.output.as_deref().is_some_and(is_table),
            ),
        ],
    )?;
    let gates = Gates {
        min_accuracy: args.min_accuracy,
        min_macro_f1: args.min_macro_f1,
        max_ece: args.max_ece,
        max_nll: args.max_nll,
        baseline: None,
        max_regression: args.max_regression,
    };
    let given = [
        args.min_accuracy,
        args.min_macro_f1,
        args.max_ece,
        args.max_nll,
    ];
    let gated = given.iter().any(Option::is_some);
    if schema.plain().is_empty() {
        // They measure one label against another, which these questions do not have.
        refuse(schema, &[("A gate", gated)])?;
    }
    let run = Run {
        checkpoint: &args.checkpoint,
        adapter: args.adapter.as_deref(),
        chunk_strategy: &args.chunk_strategy,
        config: args.config.as_deref(),
        temperature: args.temperature,
        escalate_threshold: args.escalate_threshold,
        data_dir: &args.data_dir,
        file: args.file.as_deref(),
        stdin: args.stdin,
        text: args.text.as_deref(),
        extensions: args.extensions.as_deref(),
        no_recursive: args.no_recursive,
        output: args.output.as_deref(),
        allow_leakage: Some(args.allow_leakage),
    };
    let measured = Measured::new(&run, schema)?;
    if gated {
        let ids: Vec<&str> = measured.primitives.keys().map(String::as_str).collect();
        lemmata::ui::warn(&format!(
            "The gates measure the choice, score, and noul questions, and not: {}",
            ids.join(", ")
        ));
    }
    if args.iterations.is_some() || args.warmup.is_some() {
        let (id, kind) = schema.first_primitive().unwrap_or_default();
        lemmata::ui::warn(&format!(
            "Nothing is timed: question '{id}' has the type {kind}, so --iterations and --warmup change nothing."
        ));
    }
    let verdict = measured.plain.as_ref().map(|r| check_gates(r, &gates));
    let rows = verdict.as_ref().filter(|v| !v.rows.is_empty());
    let mut report = measured.to_json()?;
    if let Some(verdict) = rows {
        report["gates"] = json!(verdict);
    }
    if let Some(path) = &args.output {
        write_json_file(path, &report)?;
        log_status(json, format!("Report written to: {}", path.display()));
    }
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("{}", measured.to_table());
        if let Some(verdict) = rows {
            println!("{}", verdict.to_table());
        }
    }
    let failures = verdict.as_ref().map(|v| v.failures()).unwrap_or_default();
    if !failures.is_empty() {
        bail!(
            "The evaluation failed its gates:\n   - {}",
            failures.join("\n   - ")
        );
    }
    Ok(())
}
