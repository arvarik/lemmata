//! `lemmata schema`.

use anyhow::{Result, bail};
use comfy_table::{Cell, Color, Table};

use lemmata::cli::{
    SchemaArgs, SchemaCommands, SchemaInferArgs, SchemaOptimizeArgs, SchemaValidateArgs,
};
use lemmata::engine::hierarchical::is_taxonomy;
use lemmata::engine::primitives::Schema;
use lemmata::engine::{SchemaKnapsackOptimizer, SchemaSynthesizer};
use lemmata::load_questions_from_file;
use lemmata::teacher::{draft::write_questions, label::Teacher};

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

    println!(
        "\n📋 Validating Schema '{}' against Checkpoint '{}' (Head Budget: {} tokens)",
        val_args.schema.display(),
        checkpoint.repo_id(),
        head_budget
    );

    let mut all_valid = true;
    let mut total_warnings = 0;

    for (qid, q) in &schema.heads {
        println!("  ✅ Question '{qid}' (type: {}): valid", q.kind());
    }
    for (qid, q) in &schema.questions {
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

    println!(
        "🔍 Analyzing dataset for schema induction: {}",
        args.data.display()
    );
    let mut rep = synth.infer_from_file(&args.data)?;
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
        println!("✍️  --llm wrote the text of the questions, for ${cost:.4}");
    }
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
    for note in &rep.notes {
        eprintln!("⚠️  {note}");
    }

    let json_schema = serde_json::to_string_pretty(&rep.schema)?;
    if let Some(out_path) = args.output {
        write_output(&out_path, &json_schema)?;
        println!("💾 Inferred schema written to: {}\n", out_path.display());
    } else {
        println!("Generated Schema JSON:\n{}\n", json_schema);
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
        (1.0 - (result.optimized_tokens as f64 / result.original_tokens as f64)) * 100.0
    } else {
        0.0
    };

    println!(
        "\n✂️  Schema Criteria Knapsack Token Optimizer\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\nInput Schema    : {}\nModel           : {}\nTarget Budget   : {} tokens for the instructions and options of a question\nOriginal Tokens : {} tokens\nOptimized Tokens: {} tokens\nPruned Clauses  : {}\nToken Reduction : -{:.1}%",
        args.schema.display(),
        spec.display_model_id(),
        result.target_budget,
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
    for note in &result.notes {
        lemmata::ui::warn(note);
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
