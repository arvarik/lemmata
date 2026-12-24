//! `lemmata ood`.

use anyhow::{Result, bail};
use comfy_table::Table;

use lemmata::engine::{LayaClassifier, OodDetector};
use lemmata::{load_questions_from_file, resolve_data_source};

use super::{ensure_parent_dir, resolve_model_spec};

pub fn handle_ood(args: lemmata::cli::OodArgs) -> Result<()> {
    match args.action {
        lemmata::cli::OodCommands::Fit(a) => {
            let spec = resolve_model_spec(&a.checkpoint, a.adapter.as_deref())?;
            let questions = load_questions_from_file(&a.schema)?;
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
            let name = a
                .file
                .file_stem()
                .map_or("ood".into(), |s| s.to_string_lossy().into_owned());
            let classifier = LayaClassifier::with_model_spec(&spec);
            let profile = OodDetector::fit(name, &items, &classifier, &questions, &qid, a.fpr)?;
            ensure_parent_dir(&a.output)?;
            // On one line: the covariance alone can hold 256 rows of 1024 numbers.
            std::fs::write(&a.output, serde_json::to_string(&profile)?)?;
            println!(
                "🛰️  OOD profile for '{qid}' on {} from {} items ({} classes). It flags about {:.1}% of new items like them. Saved to {}",
                profile.model,
                profile.items,
                profile.space.centroids.len(),
                a.fpr * 100.0,
                a.output.display()
            );
        }
        lemmata::cli::OodCommands::Score(a) => {
            let spec = resolve_model_spec(&a.checkpoint, a.adapter.as_deref())?;
            let detector = OodDetector::load(&a.profile, &spec)?;
            let p = detector.profile();
            let questions =
                std::collections::BTreeMap::from([(p.question_id.clone(), p.question.clone())]);
            let items =
                resolve_data_source(std::path::Path::new("data"), Some(&a.file), false, None)?
                    .read_items_for(&questions)?;
            let evals = detector.evaluate_batch(&items, &LayaClassifier::with_model_spec(&spec))?;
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
                "Item",
                "OOD",
                "Energy z",
                "Distance z",
                "Anomaly",
                "Closest",
                "Action",
            ]);
            for e in &evals {
                table.add_row(vec![
                    e.item_id.clone(),
                    if e.is_ood { "yes" } else { "no" }.to_string(),
                    format!("{:.2}", e.energy_z_score),
                    format!("{:.2}", e.distance_z_score),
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
