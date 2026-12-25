//! `lemmata dataset`.

use anyhow::{Result, bail};

use lemmata::cli::{DatasetArgs, DatasetCommands};
use lemmata::datasource::trajectory::item_transform;
use lemmata::engine::primitives::Schema;
use lemmata::engine::{
    DatasetImporter, DatasetSplitter, DatasetVerifier, DatasetVerifyConfig, DedupAction,
    ImportConfig, ImportSource, SplitConfig, SplitRatios, compute_schema_hash, parse_key_val_pairs,
    parse_value_map_specs,
};
use lemmata::load_questions_from_file;
use lemmata::model::ModelSpec;
use lemmata::ui::term;

use super::{chunk_strategy_arg, ensure_parent_dir, keep_inputs, parse_checkpoint};

fn parse_csv_list(opt: &Option<String>) -> Vec<String> {
    opt.as_deref()
        .map(|s| {
            s.split(',')
                .map(str::trim)
                .filter(|x| !x.is_empty())
                .map(String::from)
                .collect()
        })
        .unwrap_or_default()
}

pub fn handle_dataset(args: DatasetArgs) -> Result<()> {
    match args.action {
        DatasetCommands::Import(imp) => {
            let source = if let Some(file) = &imp.file {
                ImportSource::File(file.clone())
            } else if let Some(dir) = &imp.dir {
                let exts = imp.extensions.as_ref().map(|s| {
                    s.split(',')
                        .map(|x| x.trim().trim_start_matches('.').to_string())
                        .filter(|x| !x.is_empty())
                        .collect()
                });
                ImportSource::Directory {
                    path: dir.clone(),
                    recursive: !imp.no_recursive,
                    extensions: exts,
                }
            } else if let Some(repo_id) = &imp.hf {
                ImportSource::HuggingFace {
                    repo_id: repo_id.clone(),
                    subset: imp.subset.clone(),
                    split: imp.split.clone(),
                    revision: imp.revision.clone(),
                    cache_dir: imp.cache_dir.clone(),
                    dry_run: imp.dry_run,
                }
            } else {
                bail!(
                    "Specify an import source: `--file <PATH>`, `--dir <DIR>`, or `--hf <REPO_ID>`"
                );
            };

            let schema = match &imp.schema {
                Some(p) => Some(Schema::load(p)?.label_ids(true)),
                None => None,
            };
            let cfg = ImportConfig {
                schema,
                id_col: imp.id_col,
                text_col: imp.text_col,
                state_cols: parse_csv_list(&imp.state_cols),
                meta_cols: parse_csv_list(&imp.meta_cols),
                label_map: parse_key_val_pairs(&imp.label_map)?,
                value_map: parse_value_map_specs(&imp.value_map)?,
                int_labels_from_schema: imp.int_labels_from_schema,
                score_offset: imp.score_offset,
                multi_label_sep: imp.multi_label_sep,
                normalize_nfc: imp.normalize_nfc,
                normalize_nfkc: imp.normalize_nfkc,
                strip_invisible: imp.strip_invisible,
                strip_html: imp.strip_html,
                clean_email: imp.clean_email,
                drop_empty: imp.drop_empty,
                strict: imp.strict,
            };

            let report = DatasetImporter::import_streaming(&cfg, &source, imp.output.as_deref())?;
            if imp.json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                DatasetImporter::print_table(&report)?;
                if let Some(out) = &imp.output {
                    let next = match &imp.schema {
                        Some(schema_path) => format!(
                            "lemmata dataset doctor --file {} --schema {} --fix --out clean.jsonl --html-out doctor.html",
                            term::shell_path(out),
                            term::shell_path(schema_path)
                        ),
                        None => format!(
                            "lemmata schema infer --data {} --output schema.json",
                            term::shell_path(out)
                        ),
                    };
                    term::print_next(&[next]);
                }
            }
            if let (Some(out), Some(_)) = (&imp.output, &item_transform().preprocessor) {
                lemmata::ui::warn(&format!(
                    "{} now holds the output of --preprocessor, and nothing records that: a later command with the flag rewrites its rows again. Import without the flag and pass it to `dataset split`, which records it",
                    out.display()
                ));
            }
            Ok(())
        }
        DatasetCommands::Split(sp) => {
            let schema = Schema::load(&sp.schema)?;
            let questions = schema.label_ids(true);
            let ratios = if sp.no_cal && sp.ratios.trim() == "0.70,0.10,0.10,0.10" {
                SplitRatios::three_way_no_cal()
            } else {
                let mut r = SplitRatios::from_csv_str(&sp.ratios)?;
                if sp.no_cal && r.cal > 0.0 {
                    r.train += r.cal;
                    r.cal = 0.0;
                    r = r.validated()?;
                }
                r
            };
            let dedup_action = sp.dedup_action.parse::<DedupAction>()?;
            let cfg = SplitConfig {
                ratios,
                seed: sp.seed,
                group_col: sp.group_col,
                time_col: sp.time_col,
                dedup_sim: sp.dedup_sim,
                dedup_action,
                strict: sp.strict,
            };
            let mut manifest =
                DatasetSplitter::split_to_dir(&cfg, &sp.file, &questions, &sp.out_dir)?;
            if schema.first_primitive().is_some() {
                // The splitter saw only the ids of these questions.
                manifest.schema_digest = compute_schema_hash(&schema.entries);
                let path = sp.out_dir.join("dataset_manifest.json");
                lemmata::engine::cache::write_output(&path, serde_json::to_vec_pretty(&manifest)?)?;
            }
            if let Some(cal) = manifest.splits.get("cal")
                && (cal.items < 19 || (cal.groups > 0 && cal.groups < 19))
            {
                let cal_path = sp.out_dir.join("cal.jsonl");
                let recovery = format!(
                    "rm -f {} && lemmata dataset split --file {} --schema {} --out-dir {} --no-cal",
                    term::shell_path(&cal_path),
                    term::shell_path(&sp.file),
                    term::shell_path(&sp.schema),
                    term::shell_path(&sp.out_dir),
                );
                let detail = if cal.items < 19 {
                    format!(
                        "Calibration split has {} item(s) (< 19 required by `dataset verify` for conformal bounds).",
                        cal.items
                    )
                } else {
                    format!(
                        "Calibration split has {} group(s) across {} items (< 19 groups required by `dataset verify` for conformal bounds).",
                        cal.groups, cal.items
                    )
                };
                eprintln!(
                    "{}",
                    term::warn(
                        &format!("{detail} Remove cal.jsonl and re-split: {recovery}"),
                        term::ColorMode::for_stderr()
                    )
                );
            }
            if sp.json {
                println!("{}", serde_json::to_string_pretty(&manifest)?);
            } else {
                print!("{}", DatasetSplitter::format_table(&manifest));
                term::print_next(&[format!(
                    "lemmata dataset verify --split-dir {} --schema {}",
                    term::shell_path(&sp.out_dir),
                    term::shell_path(&sp.schema)
                )]);
            }
            Ok(())
        }
        DatasetCommands::Verify(ver) => {
            let questions = load_questions_from_file(&ver.schema)?;
            let checkpoint = parse_checkpoint(&ver.checkpoint)?;
            let chunk_strategy = chunk_strategy_arg(&ver.chunk_strategy)?.unwrap_or_default();
            let cfg = DatasetVerifyConfig {
                checkpoint,
                chunk_strategy,
                multi_label: ver.multi_label,
                alpha: ver.alpha,
                target_accuracy: ver.target_accuracy,
                defer_confidence: ver.confidence,
                dedup_sim: ver.dedup_sim,
                allow_partial_gt: ver.allow_partial_gt,
                require_tokenizer: ver.require_tokenizer,
                strict: ver.strict,
            };
            let mut report = if let Some(sdir) = &ver.split_dir {
                DatasetVerifier::verify_dir(&cfg, sdir, &questions)?
            } else if let Some(fpath) = &ver.file {
                DatasetVerifier::verify_file(&cfg, fpath, &questions)?
            } else {
                bail!("Specify either `--split-dir <DIR>` or `--file <PATH>` for `dataset verify`");
            };
            if let Some(sdir) = &ver.split_dir {
                let cal_path = sdir.join("cal.jsonl");
                let clean_arg = if std::path::Path::new("clean.jsonl").exists() {
                    "clean.jsonl"
                } else {
                    "<clean.jsonl>"
                };
                for f in &mut report.findings {
                    if f.code == "CAL_CONFORMAL_TRIVIAL_FLOOR" {
                        f.remediation = Some(format!(
                            "rm -f {} && lemmata dataset split --file {clean_arg} --schema {} --out-dir {} --no-cal",
                            term::shell_path(&cal_path),
                            term::shell_path(&ver.schema),
                            term::shell_path(sdir),
                        ));
                    }
                }
            }

            if ver.json {
                println!("{}", DatasetVerifier::format_json(&report)?);
            } else {
                DatasetVerifier::print_table(&report)?;
                if report.ready {
                    let next = if let Some(sdir) = &ver.split_dir {
                        format!(
                            "lemmata finetune run --split-dir {} --schema {} -c {} --out runs/ft --html-out training.html",
                            term::shell_path(sdir),
                            term::shell_path(&ver.schema),
                            term::shell_quote(&ver.checkpoint)
                        )
                    } else if let Some(fpath) = &ver.file {
                        let total_items: usize = report.split_item_counts.values().sum();
                        let no_cal = if total_items < 190 { " --no-cal" } else { "" };
                        format!(
                            "lemmata dataset split --file {} --schema {} --out-dir splits{no_cal}",
                            term::shell_path(fpath),
                            term::shell_path(&ver.schema)
                        )
                    } else {
                        String::new()
                    };
                    if !next.is_empty() {
                        term::print_next(&[next]);
                    }
                }
            }
            if !report.ready {
                bail!(
                    "Dataset preflight verification failed ({} failure(s), {} warning(s))",
                    report.fail_count,
                    report.warn_count
                );
            }
            Ok(())
        }
        DatasetCommands::Doctor(d) => {
            use lemmata::engine::cache::write_output;
            use lemmata::engine::doctor;
            use lemmata::engine::file_sha256_hex;

            let report_dir_path = match (&d.report_dir, &d.out) {
                (Some(dir), _) => dir.clone(),
                (None, Some(out)) => out
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or(std::path::Path::new("."))
                    .to_path_buf(),
                (None, None) => std::path::PathBuf::from("."),
            };
            let writes_report = d.fix || d.find_label_errors || d.report_dir.is_some();
            let report_json = writes_report.then(|| report_dir_path.join(doctor::REPORT_FILE));
            let conflicts_jsonl =
                writes_report.then(|| report_dir_path.join(doctor::CONFLICTS_FILE));
            let suspects_jsonl = (writes_report && d.find_label_errors)
                .then(|| report_dir_path.join(doctor::SUSPECTS_FILE));

            if d.html_out.is_some() {
                let inputs = [
                    ("--file", Some(d.file.as_path())),
                    ("--schema", Some(d.schema.as_path())),
                    ("--compare-to", d.compare_to.as_deref()),
                ];
                let outputs = [
                    ("--html-out", d.html_out.as_deref()),
                    ("--out", d.out.as_deref()),
                    ("--embedding-cache", d.embedding_cache.as_deref()),
                    ("doctor_report.json", report_json.as_deref()),
                    ("conflicts.jsonl", conflicts_jsonl.as_deref()),
                    ("suspected_mislabels.jsonl", suspects_jsonl.as_deref()),
                ];
                keep_inputs(&outputs, &inputs)?;
            }

            let questions = load_questions_from_file(&d.schema)?;
            let schema_sha256 = file_sha256_hex(&d.schema).ok();
            let opts = doctor::DoctorOptions {
                file: d.file,
                id_col: d.id_col,
                text_col: d.text_col,
                state_cols: parse_csv_list(&d.state_cols),
                meta_cols: parse_csv_list(&d.meta_cols),
                label_map: parse_key_val_pairs(&d.label_map)?,
                fix: d.fix,
                out: d.out,
                report_dir: d.report_dir,
                allow_test_read_only: d.allow_test_read_only,
                resolve_conflicts: d.resolve_conflicts,
                time_col: d.time_col,
                drop_leaky_cols: d.drop_leaky_cols,
                interactive: d.interactive,
                // The checks read the tokenizer and the embeddings, so the weights must be here.
                model: d
                    .checkpoint
                    .map(|c| ModelSpec::resolve(&c, None))
                    .transpose()?,
                chunk_strategy: chunk_strategy_arg(&d.chunk_strategy)?,
                find_label_errors: d.find_label_errors,
                folds: d.folds,
                group_col: d.group_col,
                dedup_sim: d.dedup_sim,
                seed: d.seed,
                drop_label_errors: d.drop_label_errors,
                embedding_cache: d.embedding_cache,
                compare_to: d.compare_to,
            };
            let input_file = opts.file.clone();
            let schema_file = d.schema.clone();
            let out_file = opts.out.clone();
            let did_fix = d.fix;
            let report = doctor::run(&opts, &questions)?;
            if let Some(html_path) = &d.html_out {
                let html_opts = doctor::html::DoctorHtmlOptions {
                    include_examples: d.html_examples,
                    schema_path: Some(d.schema.clone()),
                    schema_sha256,
                    questions: Some(questions),
                    seed: Some(opts.seed),
                    dedup_sim: Some(opts.dedup_sim),
                    report_dir: opts.report_dir.clone(),
                };
                let html = doctor::html::render(&report, &html_opts);
                ensure_parent_dir(html_path)?;
                write_output(html_path, html)?;
                let _ = term::eprint_status(&format!(
                    "HTML report written to: {}",
                    html_path.display()
                ));
            }
            if d.json {
                println!("{}", doctor::format_json(&report)?);
            } else {
                doctor::print_table(&report)?;
                let has_fixable = report.findings.iter().any(|f| f.fixable && !f.fixed)
                    || (!did_fix && !report.repairs.is_empty());
                let usable_rows = report
                    .output
                    .as_ref()
                    .map(|f| f.rows)
                    .or_else(|| report.text_lengths.as_ref().map(|tl| tl.rows))
                    .unwrap_or(report.input.rows);
                // Default 10% cal split has < 19 rows when total < 190, failing dataset verify.
                let no_cal = if usable_rows < 190 { " --no-cal" } else { "" };
                let next_cmds = if let Some(clean_path) = &out_file {
                    vec![format!(
                        "lemmata dataset split --file {} --schema {} --out-dir splits{no_cal}",
                        term::shell_path(clean_path),
                        term::shell_path(&schema_file)
                    )]
                } else if has_fixable {
                    vec![format!(
                        "lemmata dataset doctor --file {} --schema {} --fix --out clean.jsonl --html-out doctor.html",
                        term::shell_path(&input_file),
                        term::shell_path(&schema_file)
                    )]
                } else {
                    vec![format!(
                        "lemmata dataset split --file {} --schema {} --out-dir splits{no_cal}",
                        term::shell_path(&input_file),
                        term::shell_path(&schema_file)
                    )]
                };
                term::print_next(&next_cmds);
            }
            Ok(())
        }
    }
}
