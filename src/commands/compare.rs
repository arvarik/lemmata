//! `lemmata compare` and `lemmata experiment`.

use anyhow::{Result, bail};

use lemmata::cli::{CompareArgs, ExperimentArgs, ExperimentFormat};
use lemmata::engine::{
    CalibrationMode, ClassifierConfig, ConsensusEngine, ExperimentParticipant, ExperimentRunner,
    ExperimentVerdict, LayaClassifier, PairedExperimentConfig, PairedExperimentRunner,
    infer_base_checkpoint_from_artifact, read_dataset_items,
};
use lemmata::model::ModelSpec;
use lemmata::{load_questions_from_file, resolve_data_source};

use super::{
    chunk_strategy_arg, ensure_parent_dir, load_questions_or_inline, load_schema_or_default,
    log_status,
};

pub fn handle_compare(args: CompareArgs) -> Result<()> {
    let chunk_strategy = chunk_strategy_arg(&args.chunk_strategy)?;
    let mut questions =
        load_questions_or_inline(args.schema.as_deref(), "Classify the topic or sentiment")?;
    if let Some(tpl) = &args.hypothesis_template {
        for q in questions.values_mut() {
            if q.hypothesis_template.is_none() {
                q.hypothesis_template = Some(tpl.clone());
            }
        }
    }
    let items = resolve_data_source(&args.data_dir, args.file.as_deref(), false, None)?
        .read_items_for(&questions)?;
    if items.is_empty() {
        bail!("No data items found for Model Arena comparison.");
    }

    let specs: Vec<ModelSpec> = if args.checkpoints.eq_ignore_ascii_case("all") {
        lemmata::model::native::runnable_checkpoints()
            .into_iter()
            .map(ModelSpec::from_checkpoint)
            .collect()
    } else {
        ModelSpec::parse_list(&args.checkpoints)?
    };

    let slice_mode = match &args.slice_by {
        Some(slice_str) => Some(
            slice_str
                .parse::<lemmata::engine::SliceBy>()
                .map_err(|e| anyhow::anyhow!(e))?,
        ),
        None => None,
    };
    let (report, slice_matrix) = ExperimentRunner::run_arena_specs_with_slices(
        &items,
        &questions,
        &specs,
        args.top_disagreements,
        chunk_strategy,
        args.hypothesis_template.as_deref(),
        args.shortlist_k,
        slice_mode.as_ref(),
    )?;

    if args.json {
        if let Some((slices, rows)) = &slice_matrix {
            let mut val = serde_json::to_value(&report)?;
            if let Some(obj) = val.as_object_mut() {
                obj.insert(
                    "slice_matrix".into(),
                    serde_json::json!({ "slices": slices, "rows": rows }),
                );
            }
            println!("{}", serde_json::to_string_pretty(&val)?);
        } else {
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
    } else {
        ExperimentRunner::print_arena_report(&report);
        if let Some((slices, rows)) = &slice_matrix {
            lemmata::engine::print_arena_slice_matrix(slices, rows);
        }
    }
    Ok(())
}

fn normalize_candidate_arg(raw: &str) -> String {
    let p = std::path::Path::new(raw.trim());
    if p.is_dir() {
        let nested = p.join("artifacts");
        if nested.is_dir()
            && (nested.join("adapter_config.json").exists()
                || nested.join("model.safetensors").exists()
                || nested.join("training_manifest.json").exists())
        {
            return nested.to_string_lossy().into_owned();
        }
    }
    raw.trim().to_string()
}

/// A candidate's model, its artifact directory, and the ensemble it is when it names an ensemble
/// file. An ensemble's first member stands in for it when the base and schema are inferred.
fn resolve_experiment_candidate(
    raw: &str,
    explicit_base: Option<&str>,
) -> Result<(
    ModelSpec,
    Option<std::path::PathBuf>,
    Option<ConsensusEngine>,
)> {
    let norm = normalize_candidate_arg(raw);
    let p = std::path::Path::new(&norm);
    if ConsensusEngine::is_ensemble_file(p) {
        let engine = ConsensusEngine::load(p)?;
        let first = engine.members()[0].clone();
        let artifact_dir = first
            .adapter_dir
            .clone()
            .or_else(|| first.model_dir.clone());
        return Ok((first, artifact_dir, Some(engine)));
    }
    let spec = if p.is_dir()
        && p.join("adapter_config.json").exists()
        && !p.join("model.safetensors").exists()
    {
        if let Some(base_str) = explicit_base.filter(|b| !b.contains('+')) {
            // `--base` is the baseline. The adapter may have been trained on another base.
            ModelSpec::resolve(base_str, Some(p))
                .or_else(|e| ModelSpec::resolve(&norm, None).map_err(|_| e))?
        } else {
            ModelSpec::resolve(&norm, None)?
        }
    } else {
        ModelSpec::resolve(&norm, None)?
    };
    let artifact_dir = spec.adapter_dir.clone().or_else(|| spec.model_dir.clone());
    Ok((spec, artifact_dir, None))
}

pub fn handle_experiment(args: ExperimentArgs) -> Result<()> {
    let test_path = match (&args.file, &args.split_dir) {
        (Some(f), _) => f.clone(),
        (None, Some(sdir)) => {
            let p = sdir.join("test.jsonl");
            if !p.exists() {
                bail!(
                    "No `test.jsonl` found inside `--split-dir {}`. Pass `--file <PATH>` explicitly.",
                    sdir.display()
                );
            }
            p
        }
        (None, None) => bail!(
            "Specify `--file <TEST_FILE>` or `--split-dir <SPLITS_DIR>` for `lemmata experiment`"
        ),
    };
    let cal_path = args.cal_file.clone().or_else(|| {
        args.split_dir
            .as_ref()
            .map(|d| d.join("cal.jsonl"))
            .filter(|p| p.exists())
    });
    let dm_path = args.dataset_manifest.clone().or_else(|| {
        args.split_dir
            .as_ref()
            .map(|d| d.join("dataset_manifest.json"))
            .filter(|p| p.exists())
    });

    let mut resolved_candidates = Vec::with_capacity(args.candidate.len());
    for raw_c in &args.candidate {
        resolved_candidates.push(resolve_experiment_candidate(raw_c, args.base.as_deref())?);
    }

    let base_spec = if let Some(base_str) = &args.base {
        ModelSpec::resolve(base_str, None)?
    } else if let Some((_, Some(art_dir), _)) = resolved_candidates.first()
        && let Some(inferred) = infer_base_checkpoint_from_artifact(art_dir)
    {
        ModelSpec::resolve(&inferred, None)?
    } else {
        ModelSpec::from_checkpoint(resolved_candidates[0].0.family)
    };

    // Resolve schema from `--schema`, candidate run's `bundle/schema.json`, or `schema/questions.json`.
    let inferred_bundle_schema = resolved_candidates
        .first()
        .and_then(|(_, art, _)| art.as_ref())
        .and_then(|art| art.parent())
        .map(|run_dir| run_dir.join("bundle/schema.json"))
        .filter(|p| p.exists());
    let questions = if let Some(s) = &args.schema {
        load_questions_from_file(s)?
    } else if let Some(bs) = &inferred_bundle_schema {
        load_questions_from_file(bs)?
    } else {
        load_schema_or_default(None)?
    };

    let test_items = read_dataset_items(&test_path, &questions)?;
    let cal_items = match &cal_path {
        Some(cp) => Some(read_dataset_items(cp, &questions)?),
        None => None,
    };

    let chunk_strategy = chunk_strategy_arg(&args.chunk_strategy)?;
    let calibration_mode = args.calibration_mode.parse::<CalibrationMode>()?;
    let slice_by = match &args.slice_by {
        Some(s) => Some(
            s.parse::<lemmata::engine::SliceBy>()
                .map_err(|e| anyhow::anyhow!(e))?,
        ),
        None => None,
    };

    let overrides = chunk_strategy.is_some()
        || args.hypothesis_template.is_some()
        || args.shortlist_k != 0
        || args.multi_label
        || args.multi_label_threshold != 0.40;
    if overrides && resolved_candidates.iter().any(|c| c.2.is_some()) {
        bail!(
            "An ensemble file's members are served as they were trained, so --chunk-strategy, --hypothesis-template, --shortlist-k, --multi-label, and --multi-label-threshold cannot apply to it. Leave them out."
        );
    }
    let configure_cls = |spec: &ModelSpec| -> LayaClassifier {
        let mut cfg = ClassifierConfig::with_model_spec(spec);
        if let Some(s) = chunk_strategy {
            cfg.chunk_strategy = s;
        }
        cfg.hypothesis_template = args.hypothesis_template.clone();
        cfg.shortlist_k = args.shortlist_k;
        cfg.multi_label |= args.multi_label;
        cfg.multi_label_threshold = args.multi_label_threshold;
        LayaClassifier::new(cfg)
    };

    let base_participant =
        ExperimentParticipant::new(base_spec.display_model_id(), configure_cls(&base_spec));

    let exp_cfg = PairedExperimentConfig {
        calibration_mode,
        bootstrap_samples: args.bootstrap_samples,
        permutations: args.permutations,
        confidence: args.confidence,
        alpha: args.alpha,
        target_accuracy: args.target_accuracy,
        system2_cost: args.system2_cost,
        seed: args.seed,
        slice_by,
        warmup_runs: args.warmup,
        timing_iterations: args.iterations,
        allow_leakage: args.allow_leakage,
        top_regressions: 5,
        min_promote_units: args.min_eval_units,
        allow_calibration_only_promote: args.allow_calibration_only_promote,
    };

    let mut reports = Vec::with_capacity(resolved_candidates.len());
    for (cand_spec, art_dir, ensemble) in resolved_candidates {
        let cand_participant = match ensemble {
            // run_paired checks each member's artifacts.
            Some(engine) => {
                ExperimentParticipant::new(engine.id(), LayaClassifier::new(engine.into_config()))
            }
            None => {
                let participant = ExperimentParticipant::new(
                    cand_spec.display_model_id(),
                    configure_cls(&cand_spec),
                );
                match art_dir {
                    Some(dir) => participant.with_artifact_dir(dir),
                    None => participant,
                }
            }
        };
        let report = PairedExperimentRunner::run_paired(
            &exp_cfg,
            &base_participant,
            &cand_participant,
            &test_items,
            cal_items.as_deref(),
            &questions,
            Some(&test_path),
            dm_path.as_deref(),
        )?;
        reports.push(report);
    }

    let want_json = args.json || args.format == ExperimentFormat::Json;
    if reports.len() == 1 {
        let report = &reports[0];
        if let Some(out_path) = &args.output {
            PairedExperimentRunner::export_report(report, out_path)?;
            log_status(
                want_json,
                format!("💾 Experiment report written to: {}", out_path.display()),
            );
        }
        if want_json {
            println!("{}", PairedExperimentRunner::format_json(report)?);
        } else if args.format == ExperimentFormat::Md {
            print!("{}", PairedExperimentRunner::format_markdown(report));
        } else {
            print!("{}", PairedExperimentRunner::format_table(report));
        }
    } else {
        if let Some(out_path) = &args.output {
            ensure_parent_dir(out_path)?;
            let ext = out_path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let body = if ext == "md" || ext == "markdown" {
                reports
                    .iter()
                    .map(PairedExperimentRunner::format_markdown)
                    .collect::<Vec<_>>()
                    .join("\n---\n\n")
            } else {
                serde_json::to_string_pretty(&reports)?
            };
            std::fs::write(out_path, body)?;
        }
        if want_json {
            println!("{}", serde_json::to_string_pretty(&reports)?);
        } else if args.format == ExperimentFormat::Md {
            for (idx, r) in reports.iter().enumerate() {
                if idx > 0 {
                    println!("\n---\n");
                }
                print!("{}", PairedExperimentRunner::format_markdown(r));
            }
        } else {
            for r in &reports {
                print!("{}", PairedExperimentRunner::format_table(r));
            }
        }
    }

    if args.fail_on_regression
        && let Some(reg) = reports
            .iter()
            .find(|r| r.verdict == ExperimentVerdict::Regressed)
    {
        bail!(
            "Candidate '{}' regressed relative to '{}': {}",
            reg.candidate_label,
            reg.base_label,
            reg.verdict_reasons.join("; ")
        );
    }
    Ok(())
}
