//! `lemmata conformal`.

use anyhow::{Result, bail};
use comfy_table::{Cell, Color, Table};
use serde_json::json;
use std::path::Path;

use lemmata::cli::{
    ConformalArgs, ConformalCommands, ConformalEvalArgs, ConformalFitArgs, ConformalModelArgs,
    ConformalOneFileArgs, ConformalPredictArgs,
};
use lemmata::engine::{ConformalEngine, ConformalProfile, LayaClassifier, read_dataset_items};
use lemmata::model::ModelSpec;
use lemmata::ui::{clean, warn};
use lemmata::{load_questions_from_file, resolve_data_source};

use super::{
    deprecated, ensure_parent_dir, guard_fit, guard_leakage, keep_inputs, load_questions_or_inline,
    resolve_model_spec, scoring_model, use_probe, write_json_file, write_output,
};

pub fn handle_conformal(args: ConformalArgs) -> Result<()> {
    match args.action {
        Some(ConformalCommands::Fit(args)) => handle_fit(args),
        Some(ConformalCommands::Eval(args)) => handle_eval(args),
        Some(ConformalCommands::Predict(args)) => handle_predict(args),
        None => {
            deprecated(
                "conformal --file",
                "'lemmata conformal fit' and 'lemmata conformal eval'",
            );
            handle_one_file(args.one_file)
        }
    }
}

fn model(args: &ConformalModelArgs) -> Result<(Vec<ModelSpec>, LayaClassifier)> {
    let (specs, mut config) = scoring_model(
        &args.checkpoint,
        args.adapter.as_deref(),
        args.ensemble.as_deref(),
    )?;
    use_probe(&mut config, args.probe.as_deref())?;
    Ok((specs, LayaClassifier::new(config)))
}

fn handle_fit(args: ConformalFitArgs) -> Result<()> {
    let inputs = [
        ("--file", Some(&*args.file)),
        ("--schema", Some(&*args.schema)),
        ("--probe", args.model.probe.as_deref()),
        ("--ensemble", args.model.ensemble.as_deref()),
    ];
    keep_inputs(&[("--output", Some(&*args.output))], &inputs)?;
    let (specs, classifier) = model(&args.model)?;
    let shown = args.file.display();
    let questions = load_questions_from_file(&args.schema)?;
    let items = read_dataset_items(&args.file, &questions)?;
    guard_fit(
        &specs,
        &args.file,
        &items,
        "the sets would be too small",
        args.allow_leakage,
    )?;
    let profile = ConformalProfile::fit(&classifier, &items, &questions, args.alpha)?;
    write_json_file(&args.output, &profile)?;

    let mut table = Table::new();
    table.set_header(vec!["Question", "Labelled items", "q̂"]);
    for (qid, q_hat) in &profile.q_hat {
        let labelled = match profile.labelled_groups.get(qid) {
            Some(groups) => format!("{} ({groups} groups)", profile.labelled_items[qid]),
            None => profile.labelled_items[qid].to_string(),
        };
        table.add_row(vec![qid.clone(), labelled, format!("{q_hat:.4}")]);
    }
    println!(
        "🛡️  Prediction sets of {} that hold the right label for {:.1}% of new items like those in {shown}:\n{table}\nSaved to {}. Measure the sets on other labelled items with `lemmata conformal eval`.",
        profile.model,
        (1.0 - profile.alpha) * 100.0,
        args.output.display()
    );
    Ok(())
}

fn handle_eval(args: ConformalEvalArgs) -> Result<()> {
    let (specs, classifier) = model(&args.model)?;
    let profile = ConformalProfile::load(&args.profile)?;
    let questions = match &args.schema {
        Some(path) => load_questions_from_file(path)?,
        None => profile.questions.clone(),
    };
    profile.ensure_fits(classifier.config(), &questions)?;
    let items = read_dataset_items(&args.file, &questions)?;
    let (shown, fitted) = (args.file.display(), args.profile.display());
    if let [first, more @ ..] = &profile.calibration_items(&items)?[..] {
        let what = format!(
            "{} of the {} items in {shown} are calibration items of {fitted}, such as '{first}'",
            more.len() + 1,
            items.len()
        );
        if !args.allow_leakage {
            bail!(
                "Refusing to score on leaked data: {what}. They set the size of the sets, so their coverage says little about new items. Score other labelled items, such as the test split (pass `--allow-leakage` only for debugging)"
            );
        }
        warn(&format!("LEAKAGE OVERRIDDEN: {what}"));
    }
    guard_leakage(
        &specs,
        classifier.config(),
        Some(&args.file),
        &items,
        &questions,
        args.allow_leakage,
    )?;
    let eval = profile.evaluate(&classifier, &items, &questions)?;
    if eval.questions.values().all(|q| q.coverage.is_none()) {
        bail!(
            "No item in {shown} has a usable label for a question of the profile, so there is no coverage to measure. `lemmata conformal predict` shows the sets of unlabelled items."
        );
    }
    if args.json {
        println!("{}", serde_json::to_string_pretty(&eval)?);
        return Ok(());
    }

    let percent = |share: f64| format!("{:.1}%", share * 100.0);
    let mut table = Table::new();
    table.set_header(vec![
        Cell::new("Question").fg(Color::Cyan),
        Cell::new("Labelled items").fg(Color::White),
        Cell::new("Coverage (95% interval)").fg(Color::Green),
        Cell::new("Mean set size").fg(Color::Yellow),
        Cell::new("One label").fg(Color::White),
        Cell::new("No label").fg(Color::DarkGrey),
    ]);
    for (qid, q) in &eval.questions {
        let coverage = match (q.coverage, q.coverage_ci95) {
            (Some(share), Some([low, high])) => {
                let mark = if q.below_target { " ⚠️" } else { "" };
                let (low, high) = (percent(low), percent(high));
                format!("{} ({low} to {high}){mark}", percent(share))
            }
            _ => "N/A".to_string(),
        };
        let labelled = match q.labelled_groups {
            Some(groups) => format!("{} ({groups} groups)", q.labelled_items),
            None => q.labelled_items.to_string(),
        };
        table.add_row(vec![
            Cell::new(qid),
            Cell::new(labelled),
            Cell::new(coverage),
            Cell::new(format!("{:.2}", q.mean_set_size)),
            Cell::new(percent(q.singleton_rate)),
            Cell::new(percent(q.empty_rate)),
        ]);
    }
    println!(
        "🛡️  Prediction sets of {} on {} items of {shown}. The target coverage is {}.\n{table}",
        eval.model,
        items.len(),
        percent(eval.target_coverage)
    );
    if eval.questions.values().any(|q| q.below_target) {
        println!(
            "⚠️  Chance does not explain a coverage this far under the target. These items differ from the calibration items: fit the profile on labelled items like them."
        );
    }
    Ok(())
}

fn handle_predict(args: ConformalPredictArgs) -> Result<()> {
    let inputs = [
        ("--file", args.file.as_deref()),
        ("--profile", Some(&*args.profile)),
        ("--schema", args.schema.as_deref()),
        ("--probe", args.model.probe.as_deref()),
        ("--ensemble", args.model.ensemble.as_deref()),
    ];
    keep_inputs(&[("--output", args.output.as_deref())], &inputs)?;
    let (_, classifier) = model(&args.model)?;
    let profile = ConformalProfile::load(&args.profile)?;
    let questions = match &args.schema {
        Some(path) => load_questions_from_file(path)?,
        None => profile.questions.clone(),
    };
    profile.ensure_fits(classifier.config(), &questions)?;
    let items = resolve_data_source(
        Path::new("data"),
        args.file.as_deref(),
        false,
        args.text.as_deref(),
    )?
    .read_items_for(&questions)?;
    let mut asked = questions;
    asked.retain(|qid, _| profile.q_hat.contains_key(qid));
    let results = classifier.classify_batch(&items, &asked)?;
    let sets = profile.sets(&results);
    let rows = items.iter().zip(&sets);
    let rows = rows.map(|(item, sets)| json!({"id": item.id, "sets": sets}));

    if args.json {
        let rows: Vec<_> = rows.collect();
        println!("{}", serde_json::to_string_pretty(&rows)?);
        return Ok(());
    }
    if let Some(path) = &args.output {
        ensure_parent_dir(path)?;
        write_output(path, rows.map(|row| format!("{row}\n")).collect::<String>())?;
        println!(
            "Wrote the sets of {} items to {}",
            items.len(),
            path.display()
        );
        return Ok(());
    }
    let mut table = Table::new();
    table.set_header(vec![
        Cell::new("Item ID").fg(Color::Cyan),
        Cell::new("Question").fg(Color::Blue),
        Cell::new("Prediction set").fg(Color::Yellow),
        Cell::new("Action").fg(Color::Green),
    ]);
    for (item, sets) in items.iter().zip(&sets) {
        for (qid, set) in sets {
            let action = match set.len() {
                0 => "REJECT / OOD",
                1 => "AUTO-EXECUTE",
                _ => "ESCALATE TO REVIEW",
            };
            table.add_row(vec![
                Cell::new(clean(&item.id)),
                Cell::new(qid),
                Cell::new(set.join(", ")),
                Cell::new(action),
            ]);
        }
    }
    println!(
        "{table}\nFor {:.1}% of new items, the set of a question holds the right label.",
        (1.0 - profile.alpha) * 100.0
    );
    Ok(())
}

fn handle_one_file(args: ConformalOneFileArgs) -> Result<()> {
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
