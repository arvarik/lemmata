//! One file per command, and the option wiring that several commands share.

pub mod attest;
pub mod bench;
pub mod cache;
pub mod calibrate;
pub mod classify;
pub mod climb;
pub mod compare;
pub mod conformal;
pub mod dataset;
pub mod defer;
pub mod ensemble;
pub mod eval;
pub mod explain;
pub mod finetune;
pub mod gpu;
pub mod guide;
pub mod models;
pub mod ood;
pub mod primitives;
pub mod probe;
pub mod provider;
pub mod schema;
pub mod serve;
pub mod taxonomy;
pub mod teacher;

use anyhow::{Context, Result, bail};
use std::io::Write;
use std::path::Path;
use std::str::FromStr;

use lemmata::datasource::{DataItem, DataSource};
use lemmata::engine::cache::write_output;
use lemmata::engine::ledger::LedgerRecord;
use lemmata::engine::{ClassifierConfig, ConsensusEngine};
use lemmata::model::{Checkpoint, HfRepo, ModelSpec, home, native, worker};
use lemmata::{create_inline_question, load_questions_from_file};

/// What replaces a removed v0.1/v0.2 command or flag that `error` says does not exist.
pub fn removal_notice(error: &clap::Error) -> Option<&'static str> {
    use clap::error::ContextKind;
    let text = |kind| error.get(kind).map(ToString::to_string).unwrap_or_default();
    // "Usage: lemmata classify [OPTIONS] [TEXT]"
    let usage = text(ContextKind::Usage);
    let mut words = usage.split_whitespace();
    let command = words.nth(2).unwrap_or_default();
    let subcommand = words.next().unwrap_or_default();
    let is_invalid_subcommand = error.get(ContextKind::InvalidSubcommand).is_some();
    let is_top_level = !command
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_lowercase());
    let no_subcommand = !subcommand
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_lowercase());
    let unknown = text(ContextKind::InvalidSubcommand) + &text(ContextKind::InvalidArg);
    Some(match (command, unknown.as_str()) {
        // A text to classify can hold these words too.
        (_, "learn" | "educate" | "tutorial" | "course") if is_invalid_subcommand => {
            "removed in v0.2: use 'lemmata guide' for workflow recipes, and 'lemmata guide --samples DIR' for sample data"
        }
        ("classify", "--url" | "-u") => {
            "removed in v0.2: extract the text of the page with another tool, such as trafilatura, and pass it with '--text \"$(...)\"'. '--stdin' reads one item per line"
        }
        ("classify", "--taxonomy" | "--beam" | "--path-threshold") => {
            "removed in v0.2: use 'lemmata taxonomy run --schema ...'"
        }
        (_, "--shortlist-k") => {
            "removed in v0.2: Laya scores a long option list in rounds by itself. For a tree of labels, use 'lemmata taxonomy run'"
        }
        // `models` was a second name of `info`.
        ("models", "-c" | "-m" | "--checkpoint" | "--model") if no_subcommand => {
            "removed in v0.2: use 'lemmata models list' for every model, or 'lemmata models inspect <model>' for one that is installed"
        }
        ("models", "--inventory") if no_subcommand => "removed in v0.2: use 'lemmata models list'",
        ("models", "--inspect-dir" | "--local-dir") if no_subcommand => {
            "removed in v0.2: use 'lemmata models inspect DIR'"
        }
        ("calibrate", "--adaptive" | "--adaptive-gamma") => {
            "removed in v0.2: 'lemmata calibrate' fits a temperature per question type and option count. Add '--fit-label-bias' to also fit the bias of each label"
        }
        // v0.1 command names removed in v0.3.
        (_, "download" | "pull") if is_top_level && is_invalid_subcommand => {
            "removed in v0.3: use 'lemmata models download <model>' (or 'lemmata models inspect <model>' instead of --verify-only)"
        }
        (_, "test") if is_top_level && is_invalid_subcommand => {
            "removed in v0.3: use 'lemmata eval'"
        }
        (_, "report") if is_top_level && is_invalid_subcommand => {
            "removed in v0.3: use 'lemmata eval --iterations 3 --warmup 2'"
        }
        (_, "info") if is_top_level && is_invalid_subcommand => {
            "removed in v0.3: use 'lemmata models list' or 'lemmata models inspect <model>'"
        }
        (_, "inspect") if is_top_level && is_invalid_subcommand => {
            "removed in v0.3: use 'lemmata models inspect <model>'"
        }
        (_, "experiment" | "ab") if is_top_level && is_invalid_subcommand => {
            "removed in v0.3: use 'lemmata compare --paired'"
        }
        ("teacher", "refresh") if no_subcommand && is_invalid_subcommand => {
            "removed in v0.3: use 'lemmata probe refresh'"
        }
        (
            "conformal",
            "--file" | "-f" | "--data-dir" | "--qid" | "--alpha" | "-a" | "--schema" | "-s"
            | "--checkpoint" | "-c" | "--model" | "-m" | "--adapter" | "--json",
        ) if no_subcommand => {
            "removed in v0.3: use 'lemmata conformal fit', then 'lemmata conformal eval' on other items"
        }
        _ => return None,
    })
}

fn log_status(_quiet: bool, msg: impl std::fmt::Display) {
    let _ = lemmata::ui::term::eprint_status(&msg.to_string());
}

fn parse_checkpoint(s: &str) -> Result<Checkpoint> {
    Checkpoint::from_str(s).map_err(|e| anyhow::anyhow!(e))
}

/// `--chunk-strategy`. `auto` (None) keeps the strategy a fine-tuned model was trained with.
fn chunk_strategy_arg(arg: &str) -> Result<Option<lemmata::model::ChunkStrategy>> {
    if arg.trim().eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    arg.parse()
        .map(Some)
        .map_err(|e: String| anyhow::anyhow!(e))
}

fn resolve_model_spec(checkpoint: &str, adapter: Option<&std::path::Path>) -> Result<ModelSpec> {
    ModelSpec::resolve_or_connect(checkpoint, adapter)
}

/// `--probe FILE`: a probe bundle, or a single probe read as a bundle of one. An explicit
/// `--chunk-strategy` comes after it.
fn use_probe(config: &mut ClassifierConfig, path: Option<&std::path::Path>) -> Result<()> {
    if let Some(path) = path {
        config.use_probes(lemmata::engine::ProbeBundle::load(path)?.into());
    }
    Ok(())
}

/// `--trust-remote-code` and `--device`, for a model that a Python worker runs.
pub static WORKER_OPTIONS: std::sync::OnceLock<worker::Options> = std::sync::OnceLock::new();

/// The Python worker for `-c`, when lemmata's own loaders cannot read that model.
fn start_worker(
    checkpoint: &str,
    adapter: Option<&std::path::Path>,
) -> Result<Option<worker::Worker>> {
    let checkpoint = checkpoint.trim();
    let hf = match HfRepo::parse(checkpoint) {
        Ok(hf) if Checkpoint::from_str(checkpoint).is_err() => hf,
        // A built-in name is never a folder, and `ModelSpec` reads `<base>+<adapter>`.
        _ => return Ok(None),
    };
    let dir = match &hf {
        Some(hf) => hf.local_dir(),
        None => std::path::PathBuf::from(checkpoint),
    };
    if !worker::serves(&dir) {
        return Ok(None);
    }
    if let Some(hf) = &hf
        && home::is_unnamed(&dir)
    {
        let hint = home::passed_over_hint(&hf.local_subdir());
        bail!("{checkpoint} is in no other place than the current folder.{hint}");
    }
    if adapter.is_some() || native::backend() == native::Backend::Mock {
        bail!(
            "--adapter and --backend mock cannot apply to {checkpoint}, which the Python code of its authors runs. Leave them out."
        );
    }
    let options = WORKER_OPTIONS.get().cloned().unwrap_or_default();
    worker::Worker::start(&dir, &options).map(Some)
}

/// What a command scores with: the pooled ensemble of `--ensemble FILE`, else the one model of
/// `-c`/`--adapter`. The specs are the models whose artifacts the leakage checks cover.
fn scoring_model(
    checkpoint: &str,
    adapter: Option<&std::path::Path>,
    ensemble: Option<&std::path::Path>,
) -> Result<(Vec<ModelSpec>, ClassifierConfig)> {
    Ok(match ensemble {
        Some(path) => {
            let engine = ConsensusEngine::load(path)?;
            (engine.members().to_vec(), engine.into_config())
        }
        None => match start_worker(checkpoint, adapter)? {
            Some(worker) => (Vec::new(), ClassifierConfig::with_worker(worker)),
            None => {
                let spec = resolve_model_spec(checkpoint, adapter)?;
                let config = ClassifierConfig::with_model_spec(&spec);
                (vec![spec], config)
            }
        },
    })
}

/// The model name decisions carry: an ensemble's id, a fine-tune's id with its fingerprint, or a
/// checkpoint's repo id.
fn model_name(config: &ClassifierConfig) -> String {
    config
        .model_id_override
        .clone()
        .unwrap_or_else(|| config.checkpoint.repo_id().to_string())
}

/// The leakage guard over what a command scores with: each model's training inputs, and an
/// ensemble's weight fit.
fn guard_leakage(
    members: &[ModelSpec],
    cfg: &ClassifierConfig,
    file: Option<&std::path::Path>,
    items: &[DataItem],
    questions: &std::collections::BTreeMap<String, impl serde::Serialize>,
    allow_leakage: bool,
) -> Result<()> {
    for spec in members {
        lemmata::finetune::guard_eval_against_training_leakage(
            spec,
            file,
            items,
            questions,
            allow_leakage,
        )?;
    }
    if let (Some(ensemble), Some(file)) = (cfg.ensemble.as_deref(), file)
        && let Some(why) =
            ensemble.fit_leakage(&lemmata::engine::file_sha256_hex(file)?, allow_leakage)?
    {
        lemmata::ui::warn(&format!("LEAKAGE OVERRIDDEN: {why}"));
    }
    Ok(())
}

/// Stop a fit on the `items` of `file` that a model was trained on, or warn with
/// `--allow-leakage`. The model is surer of them than of new items, and `effect` says what that does
/// to the fit.
fn guard_fit(
    members: &[ModelSpec],
    file: &std::path::Path,
    items: &[DataItem],
    effect: &str,
    allow_leakage: bool,
) -> Result<()> {
    for spec in members {
        let trained = lemmata::finetune::trained_items(spec, items)?;
        let Some(first) = trained.first() else {
            continue;
        };
        let what = format!(
            "{} of the {} items in {} are in the training data of {}, such as '{}'",
            trained.len(),
            items.len(),
            file.display(),
            spec.display_model_id(),
            first.id
        );
        if !allow_leakage {
            bail!(
                "Refusing to fit on leaked data: {what}. A model is surer of the items that it was trained on than of new ones, so {effect}. Use labelled items that it has not seen, or its whole cal split: a part of that one cannot be told from the train split (pass `--allow-leakage` only for debugging)"
            );
        }
        lemmata::ui::warn(&format!("LEAKAGE OVERRIDDEN: {what}"));
    }
    Ok(())
}

/// `rec`, scored on `path`'s split.
fn scored_on(mut rec: LedgerRecord, path: &std::path::Path) -> Result<LedgerRecord> {
    (rec.split_eval, rec.split_sha256) = lemmata::engine::ledger::split_of(path)?;
    Ok(rec)
}

fn ensure_parent_dir(path: &std::path::Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    Ok(())
}

/// A flag that names a file, and its path.
type FileFlag<'a> = (&'a str, Option<&'a Path>);

/// Fail when the file of an output flag is one that the command reads, or that another output
/// writes, also by another path or through a link.
fn keep_inputs(outputs: &[FileFlag], inputs: &[FileFlag]) -> Result<()> {
    // A file that does not exist yet has no real path. A device, such as /dev/null, has no content
    // to lose.
    let real = |path: Option<&Path>| {
        let path = path.filter(|p| p.is_file() || !p.exists())?;
        path.canonicalize()
            .or_else(|_| std::path::absolute(path))
            .ok()
    };
    for (i, (output, path)) in outputs.iter().enumerate() {
        let Some(file) = real(*path) else { continue };
        let same = |flag: &&FileFlag| real(flag.1).as_ref() == Some(&file);
        let name = file.display();
        // An input that does not exist can be the name of a model. Else the command reports it.
        if file.exists()
            && let Some((input, _)) = inputs.iter().find(same)
        {
            bail!("{output} would replace {name}, which {input} reads. Choose another path.");
        }
        if let Some((other, _)) = outputs[..i].iter().find(same) {
            bail!("{output} would replace {name}, which {other} writes. Choose another path.");
        }
    }
    Ok(())
}

/// [`keep_inputs`] for the files that `source` finds in `--data-dir`.
fn keep_data_dir(outputs: &[FileFlag], source: &dyn DataSource) -> Result<()> {
    let found = source.files();
    let found: Vec<FileFlag> = found.iter().map(|f| ("--data-dir", Some(&**f))).collect();
    keep_inputs(outputs, &found)
}

fn write_json_file<T: serde::Serialize>(path: &std::path::Path, value: &T) -> Result<()> {
    ensure_parent_dir(path)?;
    write_output(path, serde_json::to_vec_pretty(value)?)
}

fn open_output_writer(output: Option<&std::path::Path>) -> Result<Box<dyn Write>> {
    match output {
        Some(path) => {
            ensure_parent_dir(path)?;
            Ok(Box::new(std::io::BufWriter::new(std::fs::File::create(
                path,
            )?)))
        }
        None => Ok(Box::new(std::io::stdout())),
    }
}

fn load_schema_or_default(
    schema: Option<&std::path::Path>,
) -> Result<std::collections::BTreeMap<String, lemmata::model::Question>> {
    if let Some(path) = schema {
        load_questions_from_file(path)
    } else if std::path::Path::new("schema/questions.json").exists() {
        load_questions_from_file(std::path::Path::new("schema/questions.json"))
    } else {
        bail!("Question schema file is required. Specify with --schema <PATH>")
    }
}

fn load_questions_or_inline(
    schema: Option<&std::path::Path>,
    instruction: &str,
) -> Result<std::collections::BTreeMap<String, lemmata::model::Question>> {
    match schema {
        Some(path) => load_questions_from_file(path),
        None => create_inline_question("choice", instruction, "billing,technical,sales,other"),
    }
}

fn apply_calibrated_config(
    config: &mut ClassifierConfig,
    cfg_path: &std::path::Path,
    override_base_temp: bool,
) -> Result<()> {
    let cannot_read = || format!("Cannot read {}", cfg_path.display());
    let file = std::fs::File::open(cfg_path).with_context(cannot_read)?;
    let val: serde_json::Value = serde_json::from_reader(file).with_context(cannot_read)?;
    let model = config.recorded_model();
    if let Some(fitted) = val["checkpoint"].as_str().filter(|fitted| *fitted != model) {
        lemmata::ui::warn(&format!(
            "{} was fitted for {fitted}, not {model}. Its temperatures may not fit this model.",
            cfg_path.display()
        ));
    }
    let malformed = |key: &str| format!("{}: malformed `{key}`", cfg_path.display());
    let numbers = |key: &str| -> Result<std::collections::BTreeMap<String, f64>> {
        let map = val.get(key).cloned().unwrap_or_default();
        let map: Option<_> = serde_json::from_value(map).with_context(|| malformed(key))?;
        Ok(map.unwrap_or_default())
    };
    if override_base_temp && let Some(t) = val.get("temperature").filter(|t| !t.is_null()) {
        // `rl_agent_config.json` holds one per question type.
        let first = t.as_array().and_then(|a| a.first()).unwrap_or(t);
        config.temperature = first.as_f64().with_context(|| malformed("temperature"))?;
    }
    config
        .temperature_by_options
        .extend(numbers("temperature_by_options")?);
    lemmata::engine::model_calibration::warn_qats_ignored(cfg_path, &val);
    for (label, weight) in numbers("cost_weights")? {
        config.cost_weights.insert(label.to_lowercase(), weight);
    }
    Ok(())
}
