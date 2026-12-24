//! `lemmata conformal`.

use anyhow::Result;

use lemmata::cli::ConformalArgs;
use lemmata::engine::{ConformalEngine, LayaClassifier};
use lemmata::resolve_data_source;

use super::{load_questions_or_inline, resolve_model_spec};

pub fn handle_conformal(args: ConformalArgs) -> Result<()> {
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
