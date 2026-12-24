//! `lemmata explain`.

use anyhow::Result;

use lemmata::cli::ExplainArgs;
use lemmata::engine::{AttributionEngine, LayaClassifier};
use lemmata::{create_inline_question, load_questions_from_file};

use super::resolve_model_spec;

pub fn handle_explain(args: ExplainArgs) -> Result<()> {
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
