//! `lemmata conformal`.

use anyhow::{Result, bail};
use serde_json::json;
use std::path::Path;

use lemmata::cli::{
    ConformalArgs, ConformalCommands, ConformalEvalArgs, ConformalFitArgs, ConformalModelArgs,
    ConformalOneFileArgs, ConformalPredictArgs,
};
use lemmata::engine::{ConformalEngine, ConformalProfile, LayaClassifier, read_dataset_items};
use lemmata::model::ModelSpec;
use lemmata::ui::term::{self, Cell, Column, Report, Table, Verdict};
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

    let mut table = Table::new([
        Column::left("Question"),
        Column::right("Items"),
        Column::right("Quantile"),
    ]);
    for (qid, q_hat) in &profile.q_hat {
        let labelled = match profile.labelled_groups.get(qid) {
            Some(groups) => format!("{} ({groups} grp)", profile.labelled_items[qid]),
            None => term::fmt_count(profile.labelled_items[qid] as u64),
        };
        table.row([qid.clone(), labelled, term::fmt_score(*q_hat)]);
    }
    let test_file = args
        .file
        .parent()
        .map(|d| d.join("test.jsonl"))
        .filter(|p| p.exists())
        .unwrap_or_else(|| args.file.clone());
    let model_flag = conformal_model_flags(&args.model);
    Report::status(
        Verdict::Pass,
        format!(
            "Fitted conformal profile for {} ({} target coverage) -> {}.",
            profile.model,
            term::fmt_pct(1.0 - profile.alpha),
            args.output.display()
        ),
    )
    .table(table)
    .note(format!("Calibrated on {shown}."))
    .next_cmd(format!(
        "lemmata conformal eval {model_flag} --file {} --profile {}",
        term::shell_path(&test_file),
        term::shell_path(&args.output)
    ))
    .print()?;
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

    let mut table = Table::new([
        Column::left("Question"),
        Column::right("Items"),
        Column::right("Coverage"),
        Column::right("95 % CI"),
        Column::right("Size"),
        Column::right("Single"),
    ]);
    for (qid, q) in &eval.questions {
        let (cov_cell, ci_cell) = match (q.coverage, q.coverage_ci95) {
            (Some(share), Some([low, high])) => {
                let cov_txt = term::fmt_pct(share);
                let cell = if q.below_target {
                    Cell::status(Verdict::Warn, cov_txt)
                } else {
                    Cell::text(cov_txt)
                };
                (cell, Cell::text(term::fmt_pct_interval(low, high)))
            }
            _ => (Cell::text(term::DASH), Cell::text(term::DASH)),
        };
        let labelled = match q.labelled_groups {
            Some(groups) => format!("{} ({groups}g)", q.labelled_items),
            None => term::fmt_count(q.labelled_items as u64),
        };
        table.row([
            Cell::text(qid),
            Cell::text(labelled),
            cov_cell,
            ci_cell,
            Cell::text(format!("{:.2}", q.mean_set_size)),
            Cell::text(term::fmt_pct(q.singleton_rate)),
        ]);
    }
    let any_below = eval.questions.values().any(|q| q.below_target);
    let mut rep = Report::status(
        if any_below {
            Verdict::Warn
        } else {
            Verdict::Pass
        },
        format!(
            "Conformal sets of {} on {} items (target {} coverage).",
            eval.model,
            term::fmt_count(items.len() as u64),
            term::fmt_pct(eval.target_coverage)
        ),
    )
    .table(table)
    .note(format!("Evaluated on {shown}."));
    if any_below {
        rep = rep.warning(
            "Chance does not explain a coverage this far under the target. These items differ from the calibration items: fit the profile on labelled items like them.",
        );
    }
    rep.print()?;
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
    let mut table = Table::new([
        Column::left("Item"),
        Column::left("Question"),
        Column::left("Prediction set"),
        Column::left("Action"),
    ]);
    for (item, sets) in items.iter().zip(&sets) {
        for (qid, set) in sets {
            let action = match set.len() {
                0 => Cell::status(Verdict::Fail, "reject / OOD"),
                1 => Cell::status(Verdict::Pass, "auto-execute"),
                _ => Cell::status(Verdict::Warn, "escalate"),
            };
            table.row([
                Cell::text(clean(&item.id)),
                Cell::text(qid),
                Cell::text(set.join(", ")),
                action,
            ]);
        }
    }
    Report::status(
        Verdict::Pass,
        format!(
            "Built conformal prediction sets for {} items ({} target coverage).",
            term::fmt_count(items.len() as u64),
            term::fmt_pct(1.0 - profile.alpha)
        ),
    )
    .table(table)
    .print()?;
    Ok(())
}

fn conformal_model_flags(args: &ConformalModelArgs) -> String {
    let mut parts = Vec::new();
    if let Some(ens) = &args.ensemble {
        parts.push("--ensemble".to_string());
        parts.push(term::shell_path(ens));
    } else {
        parts.push("-c".to_string());
        parts.push(term::shell_quote(&args.checkpoint));
        if let Some(ad) = &args.adapter {
            parts.push("--adapter".to_string());
            parts.push(term::shell_path(ad));
        }
    }
    if let Some(probe) = &args.probe {
        parts.push("--probe".to_string());
        parts.push(term::shell_path(probe));
    }
    parts.join(" ")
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
