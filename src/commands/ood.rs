//! `lemmata ood`.

use anyhow::{Result, bail};
use comfy_table::Table;

use lemmata::engine::LayaClassifier;
use lemmata::model::Checkpoint;
use lemmata::{load_questions_from_file, resolve_data_source};

use super::{ensure_parent_dir, resolve_model_spec, write_json_file};

pub fn handle_ood(args: lemmata::cli::OodArgs) -> Result<()> {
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
