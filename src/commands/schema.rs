//! `lemmata schema`.

use anyhow::{Result, bail};

use lemmata::cli::{
    SchemaArgs, SchemaCommands, SchemaInferArgs, SchemaOptimizeArgs, SchemaValidateArgs,
};
use lemmata::engine::hierarchical::is_taxonomy;
use lemmata::engine::primitives::Schema;
use lemmata::engine::{SchemaKnapsackOptimizer, SchemaSynthesizer};
use lemmata::load_questions_from_file;
use lemmata::teacher::{draft::write_questions, label::Teacher};
use lemmata::ui::term::{self, Cell, Column, Report, Table, Verdict};

use super::{keep_inputs, parse_checkpoint, resolve_model_spec, write_json_file, write_output};

pub fn handle_schema(args: SchemaArgs) -> Result<()> {
    match args.action {
        SchemaCommands::Validate(val_args) => handle_schema_validate(val_args),
        SchemaCommands::Infer(infer_args) => handle_schema_infer(infer_args),
        SchemaCommands::Optimize(opt_args) => handle_schema_optimize(opt_args),
    }
}

fn handle_schema_validate(val_args: SchemaValidateArgs) -> Result<()> {
    let checkpoint = parse_checkpoint(&val_args.checkpoint)?;
    let schema = Schema::load(&val_args.schema)?;
    let head_budget = checkpoint.head_budget();

    let mut table = Table::new([
        Column::left("Question"),
        Column::left("Type"),
        Column::right("Options"),
        Column::left("Status"),
    ]);

    let mut all_valid = true;
    let mut warnings = term::WarningBag::new();
    let mut errors = Vec::new();

    for (qid, q) in &schema.heads {
        table.row([
            Cell::text(qid),
            Cell::text(q.kind()),
            Cell::text(term::DASH),
            Cell::status(Verdict::Pass, "valid"),
        ]);
    }
    for (qid, q) in &schema.questions {
        let qtype = format!("{:?}", q.qtype).to_lowercase();
        let opts = q.render_options().len();
        match q.validate(qid, head_budget) {
            Ok(ws) => {
                let status = if ws.is_empty() {
                    Cell::status(Verdict::Pass, "valid")
                } else {
                    Cell::status(Verdict::Warn, format!("{} warn", ws.len()))
                };
                table.row([
                    Cell::text(qid),
                    Cell::text(qtype),
                    Cell::text(opts.to_string()),
                    status,
                ]);
                for w in ws {
                    warnings.push(format!("{qid}: {w}"));
                }
            }
            Err(err) => {
                table.row([
                    Cell::text(qid),
                    Cell::text(qtype),
                    Cell::text(opts.to_string()),
                    Cell::status(Verdict::Fail, "invalid"),
                ]);
                errors.push(format!("{qid}: {err}"));
                all_valid = false;
            }
        }
    }

    let total_q = schema.heads.len() + schema.questions.len();
    let headline = if all_valid {
        format!(
            "Schema {} is valid for {} ({total_q} questions, {} warnings).",
            val_args.schema.display(),
            checkpoint.short_name(),
            warnings.len()
        )
    } else {
        format!(
            "Schema {} failed validation for {} ({} errors).",
            val_args.schema.display(),
            checkpoint.short_name(),
            errors.len()
        )
    };

    let mut report = Report::status(
        if all_valid {
            Verdict::Pass
        } else {
            Verdict::Fail
        },
        headline,
    )
    .table(table)
    .note(format!(
        "Checkpoint {} head budget: {} tokens.",
        checkpoint.repo_id(),
        term::fmt_count(head_budget as u64)
    ))
    .warnings(warnings);

    for err in &errors {
        report = report.note(format!("{} {err}", term::FAIL));
    }
    report.print()?;

    if all_valid {
        Ok(())
    } else {
        bail!("Schema validation failed! Resolve errors above.");
    }
}

fn handle_schema_infer(args: SchemaInferArgs) -> Result<()> {
    let output = ("--output", args.output.as_deref());
    keep_inputs(&[output], &[("--data", Some(&*args.data))])?;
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

    let _ = term::eprint_status(&format!(
        "Analyzing {} for schema inference...",
        args.data.display()
    ));
    let mut rep = synth.infer_from_file(&args.data)?;
    let mut llm_note = None;
    if let Some(spec) = args.llm {
        let teacher = Teacher::Provider {
            spec,
            samples: 1,
            concurrency: 8,
            price_in_per_mtok: args.price_in_per_mtok,
            price_out_per_mtok: args.price_out_per_mtok,
            prices_file: args.prices_file,
        };
        let cost = write_questions(&teacher, &mut rep, args.max_llm_usd)?;
        llm_note = Some(format!(
            "Question wording refined by --llm ({}).",
            term::fmt_cost_usd(cost)
        ));
    }

    let mut table = Table::new([
        Column::left("Question"),
        Column::left("Type"),
        Column::right("Tokens"),
        Column::left("Criteria"),
    ]);

    for (qid, q) in &rep.schema {
        let (tokens, budget) = rep
            .token_budgets
            .get(qid)
            .copied()
            .unwrap_or((0, checkpoint.head_budget()));
        let qtype = format!("{:?}", q.qtype).to_lowercase();
        let criteria_snippet = match q.qtype {
            lemmata::model::QuestionType::Choice => match &q.criteria {
                Some(serde_json::Value::Object(map)) => {
                    let keys: Vec<&str> = map.keys().map(|s| s.as_str()).collect();
                    format!("{} labels: {}", keys.len(), keys.join(", "))
                }
                _ => term::DASH.into(),
            },
            lemmata::model::QuestionType::Score => match &q.criteria {
                Some(serde_json::Value::Array(arr)) => format!("{} rubric levels", arr.len()),
                _ => term::DASH.into(),
            },
            lemmata::model::QuestionType::Noul => "boolean [false, true]".into(),
        };

        table.row([
            Cell::text(qid),
            Cell::text(qtype),
            Cell::text(format!("{tokens}/{budget}")),
            Cell::text(criteria_snippet),
        ]);
    }

    let json_schema = serde_json::to_string_pretty(&rep.schema)?;
    let headline = match &args.output {
        Some(out_path) => {
            write_output(out_path, &json_schema)?;
            format!(
                "Inferred {} questions from {} samples -> {}.",
                rep.total_questions,
                term::fmt_count(rep.total_samples_analyzed as u64),
                out_path.display()
            )
        }
        None => format!(
            "Inferred {} questions from {} samples.",
            rep.total_questions,
            term::fmt_count(rep.total_samples_analyzed as u64)
        ),
    };

    let mut warnings = term::WarningBag::new();
    warnings.extend(&rep.notes);

    let mut report = Report::status(Verdict::Pass, headline)
        .table(table)
        .warnings(warnings);
    if let Some(note) = llm_note {
        report = report.note(note);
    }
    if let Some(out_path) = &args.output {
        report = report.next_cmd(format!(
            "lemmata dataset import --file {} --schema {} --output imported.jsonl",
            term::shell_path(&args.data),
            term::shell_path(out_path)
        ));
    }
    report.print()?;

    if args.output.is_none() {
        println!("\n{json_schema}");
    }
    Ok(())
}

fn handle_schema_optimize(args: SchemaOptimizeArgs) -> Result<()> {
    let questions = load_questions_from_file(&args.schema)?;
    if is_taxonomy(&questions) {
        bail!(
            "{} is a taxonomy, and `schema optimize` writes a flat schema without its branches. Shorten the texts by hand. `lemmata taxonomy validate` shows how long they are",
            args.schema.display()
        );
    }
    let spec = resolve_model_spec(&args.checkpoint, None)?;
    let result = SchemaKnapsackOptimizer::new(&spec)?.optimize(&questions, args.budget)?;
    let reduction = if result.original_tokens > 0 {
        1.0 - (result.optimized_tokens as f64 / result.original_tokens as f64)
    } else {
        0.0
    };

    let mut table = Table::new([Column::left("Metric"), Column::right("Value")]);
    table
        .row(["Input schema", &args.schema.display().to_string()])
        .row(["Model", &spec.display_model_id()])
        .row(["Target budget", &format!("{} tok", result.target_budget)])
        .row([
            "Original tokens",
            &format!("{} tok", result.original_tokens),
        ])
        .row([
            "Optimized tokens",
            &format!("{} tok", result.optimized_tokens),
        ])
        .row(["Pruned clauses", &result.pruned_clauses.to_string()]);

    let mut report = Report::status(
        Verdict::Pass,
        format!(
            "Optimized schema: {} -> {} tokens (-{}).",
            result.original_tokens,
            result.optimized_tokens,
            term::fmt_pct(reduction)
        ),
    )
    .table(table);

    if args.diff && !result.per_question_tokens.is_empty() {
        let mut diff_tbl = Table::new([
            Column::left("Question"),
            Column::right("Before"),
            Column::right("After"),
        ]);
        for (qid, (before, after)) in &result.per_question_tokens {
            diff_tbl.row([
                qid.as_str(),
                &format!("{before} tok"),
                &format!("{after} tok"),
            ]);
        }
        report = report.table(diff_tbl);
    }

    let mut warnings = term::WarningBag::new();
    warnings.extend(&result.notes);
    report = report.warnings(warnings);

    if let Some(out_path) = &args.output {
        write_json_file(out_path, &result.optimized_schema)?;
        report = report
            .note(format!("Saved optimized schema to {}.", out_path.display()))
            .next_cmd(format!(
                "lemmata schema validate {} -c {}",
                term::shell_path(out_path),
                term::shell_quote(&args.checkpoint)
            ));
    }
    report.print()?;
    Ok(())
}
