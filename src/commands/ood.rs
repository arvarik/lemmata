//! `lemmata ood`.

use anyhow::{Result, bail};

use lemmata::engine::{LayaClassifier, OodDetector};
use lemmata::ui::clean;
use lemmata::ui::term::{self, Cell, Column, Report, Table, Verdict};
use lemmata::{load_questions_from_file, resolve_data_source};

use super::{ensure_parent_dir, guard_fit, keep_inputs, resolve_model_spec, write_output};

pub fn handle_ood(args: lemmata::cli::OodArgs) -> Result<()> {
    match args.action {
        lemmata::cli::OodCommands::Fit(a) => {
            let inputs = [("--file", Some(&*a.file)), ("--schema", Some(&*a.schema))];
            keep_inputs(&[("--output", Some(&*a.output))], &inputs)?;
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
            guard_fit(
                std::slice::from_ref(&spec),
                &a.file,
                &items,
                "the profile would flag too many new items",
                a.allow_leakage,
            )?;
            let name = a
                .file
                .file_stem()
                .map_or("ood".into(), |s| s.to_string_lossy().into_owned());
            let classifier = LayaClassifier::with_model_spec(&spec);
            let profile = OodDetector::fit(name, &items, &classifier, &questions, &qid, a.fpr)?;
            ensure_parent_dir(&a.output)?;
            profile.save(&a.output)?;

            let mut table = Table::new([Column::left("Field"), Column::left("Value")]);
            table
                .row(["Question", &qid])
                .row(["Model", &profile.model])
                .row(["Items", &term::fmt_count(profile.items as u64)])
                .row(["Classes", &profile.space.centroids.len().to_string()])
                .row(["Target FPR", &term::fmt_pct(a.fpr)])
                .row(["Output", &a.output.display().to_string()]);

            let model_flag = match &a.adapter {
                Some(ad) => format!(
                    "-c {} --adapter {}",
                    term::shell_quote(&a.checkpoint),
                    term::shell_path(ad)
                ),
                None => format!("-c {}", term::shell_quote(&a.checkpoint)),
            };
            let score_file = a
                .file
                .parent()
                .map(|d| d.join("test.jsonl"))
                .filter(|p| p.exists())
                .unwrap_or_else(|| a.file.clone());
            Report::status(
                Verdict::Pass,
                format!(
                    "Fitted OOD profile for '{qid}' ({} items, {} classes) -> {}.",
                    term::fmt_count(profile.items as u64),
                    profile.space.centroids.len(),
                    a.output.display()
                ),
            )
            .table(table)
            .next_cmd(format!(
                "lemmata ood score {model_flag} --file {} --profile {}",
                term::shell_path(&score_file),
                term::shell_path(&a.output)
            ))
            .print()?;
        }
        lemmata::cli::OodCommands::Score(a) => {
            let inputs = [("--file", Some(&*a.file)), ("--profile", Some(&*a.profile))];
            keep_inputs(&[("--output", a.output.as_deref())], &inputs)?;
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
                write_output(path, lines)?;
            }
            if a.format == "json" {
                let out = serde_json::json!({"items": evals, "ood_count": ood_count});
                println!("{}", serde_json::to_string_pretty(&out)?);
                return Ok(());
            }
            let mut table = Table::new([
                Column::left("Item"),
                Column::left("OOD"),
                Column::right("Energy z"),
                Column::right("Dist z"),
                Column::right("Score"),
                Column::left("Closest"),
                Column::left("Action"),
            ]);
            for e in &evals {
                let ood_cell = if e.is_ood {
                    Cell::status(Verdict::Warn, "yes")
                } else {
                    Cell::text("no")
                };
                table.row([
                    Cell::text(clean(&e.item_id)),
                    ood_cell,
                    Cell::text(format!("{:.2}", e.energy_z_score)),
                    Cell::text(format!("{:.2}", e.distance_z_score)),
                    Cell::text(format!("{:.2}", e.anomaly_score)),
                    Cell::text(&e.closest_class),
                    Cell::text(format!("{:?}", e.action)),
                ]);
            }
            Report::status(
                if ood_count > 0 {
                    Verdict::Warn
                } else {
                    Verdict::Pass
                },
                format!(
                    "{} of {} items flagged as out of distribution.",
                    term::fmt_count(ood_count as u64),
                    term::fmt_count(evals.len() as u64)
                ),
            )
            .table(table)
            .print()?;
        }
    }
    Ok(())
}
