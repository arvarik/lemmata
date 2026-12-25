//! `lemmata compare` and `lemmata experiment`.

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};

use lemmata::cli::{CompareArgs, ExperimentArgs, ExperimentFormat};
use lemmata::engine::cache::write_output;
use lemmata::engine::compare_html::{
    ArenaHtmlOptions, CompareHtmlOptions, render_arena_html, render_paired_reports_html,
};
use lemmata::engine::{
    CalibrationMode, ClassifierConfig, ConsensusEngine, ExperimentParticipant, ExperimentRunner,
    ExperimentVerdict, LayaClassifier, PairedExperimentConfig, PairedExperimentRunner,
    infer_base_checkpoint_from_artifact, read_dataset_items,
};
use lemmata::model::{Checkpoint, ChunkStrategy, ModelSpec, QuestionType};
use lemmata::ui::term;
use lemmata::{load_questions_from_file, resolve_data_source};

use super::{
    chunk_strategy_arg, ensure_parent_dir, keep_data_dir, keep_inputs, load_questions_or_inline,
    load_schema_or_default, log_status,
};

fn reject_html_out_dir(html_out: Option<&Path>) -> Result<()> {
    if let Some(path) = html_out
        && path.is_dir()
    {
        bail!(
            "--html-out {} is an existing directory; pass a file path such as {}",
            path.display(),
            path.join("compare.html").display()
        );
    }
    Ok(())
}

pub fn handle_compare(args: CompareArgs) -> Result<()> {
    reject_html_out_dir(args.html_out.as_deref())?;
    let outputs = [("--html-out", args.html_out.as_deref())];
    keep_inputs(
        &outputs,
        &[
            ("--file", args.file.as_deref()),
            ("--schema", args.schema.as_deref()),
        ],
    )?;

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
    let source = resolve_data_source(&args.data_dir, args.file.as_deref(), false, None)?;
    keep_data_dir(&outputs, &*source)?;
    let items = source.read_items_for(&questions)?;
    if items.is_empty() {
        bail!("No data items found for Model Arena comparison.");
    }

    let (specs, cli_args): (Vec<ModelSpec>, Vec<String>) =
        if args.checkpoints.eq_ignore_ascii_case("all") {
            lemmata::model::native::runnable_checkpoints()
                .into_iter()
                .map(|c| {
                    (
                        ModelSpec::from_checkpoint(c),
                        checkpoint_cli_slug(c).to_string(),
                    )
                })
                .unzip()
        } else {
            let raw_tokens: Vec<String> = args
                .checkpoints
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect();
            let specs = ModelSpec::parse_list(&args.checkpoints)?;
            (specs, raw_tokens)
        };

    let slice_mode = match &args.slice_by {
        Some(slice_str) => Some(
            slice_str
                .parse::<lemmata::engine::SliceBy>()
                .map_err(|e| anyhow::anyhow!(e))?,
        ),
        None => None,
    };
    let report = ExperimentRunner::run_arena(
        &items,
        &questions,
        &specs,
        args.top_disagreements,
        chunk_strategy,
        args.hypothesis_template.as_deref(),
        slice_mode.as_ref(),
    )?;

    let html_written = args.html_out.as_deref().map(|path| {
        let source_label = args
            .file
            .as_ref()
            .map(|p| p.display().to_string())
            .or_else(|| Some(args.data_dir.display().to_string()));
        let html = render_arena_html(
            &report,
            &ArenaHtmlOptions {
                source_label,
                file_path: args.file.clone(),
                data_dir: args.file.is_none().then(|| args.data_dir.clone()),
                checkpoints_arg: Some(args.checkpoints.clone()),
                schema_path: args.schema.clone(),
                include_examples: args.html_examples,
                html_out_path: Some(path.to_path_buf()),
            },
        );
        ensure_parent_dir(path)?;
        write_output(path, html)?;
        let _ = term::eprint_status(&format!("HTML report written to: {}", path.display()));
        anyhow::Ok(())
    });

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        ExperimentRunner::print_arena_report(&report);
        if let Some(matrix) = &report.slice_matrix {
            lemmata::engine::print_arena_slice_matrix(&matrix.slices, &matrix.rows);
        }
        if let Some(file) = &args.file {
            let schema_flag = args
                .schema
                .as_ref()
                .map(|s| format!(" --schema {}", term::shell_path(s)))
                .unwrap_or_default();
            if cli_args.len() >= 2 {
                term::print_next(&[format!(
                    "lemmata compare --paired --base {} --candidate {} --file {}{schema_flag} --html-out compare.html",
                    term::shell_quote(&cli_args[0]),
                    term::shell_quote(&cli_args[1]),
                    term::shell_path(file)
                )]);
            }
        }
    }
    html_written.transpose()?;
    Ok(())
}

fn normalize_candidate_arg(raw: &str) -> String {
    let p = Path::new(raw.trim());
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
    let p = Path::new(&norm);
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
        ModelSpec::resolve_or_connect(&norm, None)?
    };
    let artifact_dir = spec.adapter_dir.clone().or_else(|| spec.model_dir.clone());
    Ok((spec, artifact_dir, None))
}

pub fn handle_experiment(args: ExperimentArgs) -> Result<()> {
    reject_html_out_dir(args.html_out.as_deref())?;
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
            "Specify `--file <TEST_FILE>` or `--split-dir <SPLITS_DIR>` for `lemmata compare --paired`"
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

    let read_by = |flag: &'static str, given: bool| if given { flag } else { "--split-dir" };
    let mut inputs = vec![
        (
            read_by("--file", args.file.is_some()),
            Some(test_path.as_path()),
        ),
        (
            read_by("--cal-file", args.cal_file.is_some()),
            cal_path.as_deref(),
        ),
        (
            read_by("--dataset-manifest", args.dataset_manifest.is_some()),
            dm_path.as_deref(),
        ),
        ("--schema", args.schema.as_deref()),
    ];
    if let Some(base) = args.base.as_deref() {
        inputs.push(("--base", Some(Path::new(base))));
    }
    // An ensemble candidate is a file.
    inputs.extend(
        args.candidate
            .iter()
            .map(|c| ("--candidate", Some(Path::new(c)))),
    );
    keep_inputs(
        &[
            ("--output", args.output.as_deref()),
            ("--html-out", args.html_out.as_deref()),
        ],
        &inputs,
    )?;

    let mut resolved_candidates = Vec::with_capacity(args.candidate.len());
    for raw_c in &args.candidate {
        resolved_candidates.push(resolve_experiment_candidate(raw_c, args.base.as_deref())?);
    }

    let base_spec = if let Some(base_str) = &args.base {
        ModelSpec::resolve_or_connect(base_str, None)?
    } else if let Some((_, Some(art_dir), _)) = resolved_candidates.first()
        && let Some(inferred) = infer_base_checkpoint_from_artifact(art_dir)
    {
        ModelSpec::resolve(&inferred, None)?
    } else if resolved_candidates[0].0.remote.is_some() {
        bail!(
            "Name the model to compare with: --base. A model on a server has no base of its own."
        );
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
    let default_schema_path = (args.schema.is_none() && inferred_bundle_schema.is_none())
        .then(|| PathBuf::from("schema/questions.json"))
        .filter(|p| p.exists());
    let resolved_schema_path = args
        .schema
        .clone()
        .or(inferred_bundle_schema.clone())
        .or(default_schema_path.clone());
    if let Some(bs) = &inferred_bundle_schema {
        keep_inputs(
            &[
                ("--output", args.output.as_deref()),
                ("--html-out", args.html_out.as_deref()),
            ],
            &[("bundle/schema.json", Some(bs.as_path()))],
        )?;
    }
    if let Some(ds) = &default_schema_path {
        keep_inputs(
            &[
                ("--output", args.output.as_deref()),
                ("--html-out", args.html_out.as_deref()),
            ],
            &[("schema/questions.json", Some(ds.as_path()))],
        )?;
    }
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
        || args.multi_label
        || args.multi_label_threshold != 0.40;
    if overrides && resolved_candidates.iter().any(|c| c.2.is_some()) {
        bail!(
            "An ensemble file's members are served as they were trained, so --chunk-strategy, --hypothesis-template, --multi-label, and --multi-label-threshold cannot apply to it. Leave them out."
        );
    }
    // Validate remote server incompatibilities before scoring a local base or candidate.
    let check_remote = |spec: &ModelSpec| -> Result<()> {
        let Some(remote) = &spec.remote else {
            return Ok(());
        };
        if args.multi_label && questions.values().any(|q| q.qtype == QuestionType::Choice) {
            bail!(
                "--multi-label scores each option on its own, and a server divides 1 between them. Ask one noul question per label instead."
            );
        }
        if args.hypothesis_template.is_some()
            || chunk_strategy.is_some_and(|s| s != ChunkStrategy::default())
        {
            bail!(
                "{remote} is on a server, which words and cuts the input itself, so --hypothesis-template and --chunk-strategy cannot apply to it. Leave them out."
            );
        }
        Ok(())
    };
    check_remote(&base_spec)?;
    for (cand_spec, _, ensemble) in &resolved_candidates {
        if ensemble.is_none() {
            check_remote(cand_spec)?;
        }
    }
    let configure_cls = |spec: &ModelSpec| -> LayaClassifier {
        let mut cfg = ClassifierConfig::with_model_spec(spec);
        if let Some(s) = chunk_strategy {
            cfg.chunk_strategy = s;
        }
        cfg.hypothesis_template = args.hypothesis_template.clone();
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

    let candidate_serve_flags: Vec<String> = args
        .candidate
        .iter()
        .zip(&resolved_candidates)
        .map(|(raw_c, (cand_spec, _art_dir, ensemble))| {
            resolved_candidate_serve_flags(raw_c, cand_spec, ensemble.is_some())
        })
        .collect();
    let candidate_is_remote: Vec<bool> = resolved_candidates
        .iter()
        .map(|(cand_spec, _art_dir, ensemble)| {
            ensemble.is_none()
                && (cand_spec.family == Checkpoint::Remote || cand_spec.remote.is_some())
        })
        .collect();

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
    PairedExperimentRunner::judge_together(&exp_cfg, &mut reports);

    let want_json = args.json || args.format == ExperimentFormat::Json;
    // Written before it is printed, because `| head` closes the pipe. A failure waits until the
    // reports are printed, so that a wrong path does not lose them.
    let written = args.output.as_deref().map(|path| {
        PairedExperimentRunner::export_reports(&reports, path)?;
        log_status(
            want_json,
            format!("Experiment report written to: {}", path.display()),
        );
        anyhow::Ok(())
    });
    let html_written = args.html_out.as_deref().map(|path| {
        let html_opts = CompareHtmlOptions {
            include_examples: args.html_examples,
            test_path: Some(test_path.clone()),
            cal_path: cal_path.clone(),
            cal_items: cal_items.as_ref().map(Vec::len),
            schema_path: resolved_schema_path.clone(),
            base_arg: args.base.clone(),
            candidate_args: args.candidate.clone(),
            candidate_serve_flags: candidate_serve_flags.clone(),
            split_dir: args.split_dir.clone(),
            calibration_mode: Some(calibration_mode),
            bootstrap_samples: Some(args.bootstrap_samples),
            permutations: Some(args.permutations),
            alpha: Some(args.alpha),
            seed: Some(args.seed),
            target_accuracy: Some(args.target_accuracy),
            system2_cost: Some(args.system2_cost),
            html_out_path: Some(path.to_path_buf()),
            command_line: Some(build_paired_command_line(
                &args,
                &test_path,
                cal_path.as_deref(),
            )),
        };
        let html = render_paired_reports_html(&reports, &html_opts);
        ensure_parent_dir(path)?;
        write_output(path, html)?;
        let _ = term::eprint_status(&format!("HTML report written to: {}", path.display()));
        anyhow::Ok(())
    });
    if want_json {
        match reports.as_slice() {
            [report] => println!("{}", PairedExperimentRunner::format_json(report)?),
            reports => println!("{}", serde_json::to_string_pretty(reports)?),
        }
    } else if args.format == ExperimentFormat::Md {
        for (idx, r) in reports.iter().enumerate() {
            if idx > 0 {
                println!("\n---\n");
            }
            print!("{}", PairedExperimentRunner::format_markdown(r));
        }
    } else {
        for r in &reports {
            PairedExperimentRunner::print_table(r)?;
        }
        let next = paired_next_cmds(
            &args,
            &reports,
            &candidate_serve_flags,
            &candidate_is_remote,
            resolved_schema_path.as_deref(),
            &test_path,
            cal_path.as_deref(),
        );
        if !next.is_empty() {
            term::print_next(&next);
        }
    }
    written.transpose()?;
    html_written.transpose()?;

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

fn build_paired_command_line(
    args: &ExperimentArgs,
    test_path: &Path,
    cal_path: Option<&Path>,
) -> String {
    let mut parts = vec![
        "lemmata".to_string(),
        "compare".to_string(),
        "--paired".to_string(),
    ];
    if let Some(b) = &args.base {
        parts.push("--base".to_string());
        parts.push(term::shell_quote(b));
    }
    for c in &args.candidate {
        parts.push("--candidate".to_string());
        parts.push(term::shell_quote(c));
    }
    if let Some(sd) = &args.split_dir {
        parts.push("--split-dir".to_string());
        parts.push(term::shell_path(sd));
    } else {
        parts.push("--file".to_string());
        parts.push(term::shell_path(test_path));
        if let Some(cp) = cal_path {
            parts.push("--cal-file".to_string());
            parts.push(term::shell_path(cp));
        }
    }
    if let Some(s) = &args.schema {
        parts.push("--schema".to_string());
        parts.push(term::shell_path(s));
    }
    if args.calibration_mode != "both" {
        parts.push("--calibration-mode".to_string());
        parts.push(term::shell_quote(&args.calibration_mode));
    }
    if args.allow_leakage {
        parts.push("--allow-leakage".to_string());
    }
    if let Some(h) = &args.html_out {
        parts.push("--html-out".to_string());
        parts.push(term::shell_path(h));
    }
    if args.html_examples {
        parts.push("--html-examples".to_string());
    }
    parts.join(" ")
}

fn checkpoint_cli_slug(family: Checkpoint) -> &'static str {
    match family {
        Checkpoint::English => "english",
        Checkpoint::Multilingual => "multilingual",
        Checkpoint::TypedDecisions => "typed-decisions",
        Checkpoint::AutoRoute => "route",
        Checkpoint::ModernBertZeroShot => "modernbert-zeroshot",
        Checkpoint::DebertaV3ZeroShot => "deberta-v3",
        Checkpoint::EuroBert => "eurobert",
        Checkpoint::NeoBert => "neobert",
        Checkpoint::ModernBertNli => "modernbert-nli",
        Checkpoint::MiniLmNli => "minilm-nli",
        Checkpoint::Remote => "remote",
    }
}

fn paired_next_cmds(
    args: &ExperimentArgs,
    reports: &[lemmata::engine::PairedExperimentReport],
    candidate_serve_flags: &[String],
    candidate_is_remote: &[bool],
    schema_path: Option<&Path>,
    test_path: &Path,
    cal_path: Option<&Path>,
) -> Vec<String> {
    let schema_flag = schema_path
        .map(|s| format!(" --schema {}", term::shell_path(s)))
        .unwrap_or_default();
    let mut cmds = Vec::new();
    let promoted = reports.iter().enumerate().find(|(_, r)| {
        matches!(
            r.verdict,
            ExperimentVerdict::Promote | ExperimentVerdict::PromoteWithCalibration
        )
    });
    if let Some((idx, _)) = promoted {
        let flags = candidate_serve_flags
            .get(idx)
            .map(String::as_str)
            .unwrap_or("-c multilingual");
        let is_remote = candidate_is_remote.get(idx).copied().unwrap_or(false);
        if !is_remote {
            cmds.push(format!("lemmata serve {flags}{schema_flag} --port 8080"));
        }
        if let Some(schema) = schema_path {
            let defer_data = cal_path.unwrap_or(test_path);
            cmds.push(format!(
                "lemmata defer fit {flags} --val-data {} --schema {} --export-policy policy.json --html-out defer.html",
                term::shell_path(defer_data),
                term::shell_path(schema)
            ));
        }
    } else {
        if args.html_out.is_none() {
            let base_cmd = build_paired_command_line(args, test_path, cal_path);
            cmds.push(format!("{base_cmd} --html-out compare.html"));
        }
        if let Some(flags) = candidate_serve_flags.first() {
            cmds.push(format!(
                "lemmata eval {flags} --file {}{schema_flag} --html-out eval.html --html-examples",
                term::shell_path(test_path)
            ));
        }
    }
    cmds
}

fn resolved_candidate_serve_flags(raw_c: &str, spec: &ModelSpec, is_ensemble: bool) -> String {
    let norm = normalize_candidate_arg(raw_c);
    if is_ensemble {
        return format!("--ensemble {}", term::shell_quote(&norm));
    }
    if let Some(adapter_dir) = &spec.adapter_dir {
        let base_str = spec
            .model_dir
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| checkpoint_cli_slug(spec.family).to_string());
        return format!(
            "-c {} --adapter {}",
            term::shell_quote(&base_str),
            term::shell_path(adapter_dir)
        );
    }
    if let Some(model_dir) = &spec.model_dir {
        return format!("-c {}", term::shell_path(model_dir));
    }
    format!("-c {}", term::shell_quote(raw_c.trim()))
}
