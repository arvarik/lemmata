//! `lemmata models`, and the older `lemmata download`, `lemmata info`, and `lemmata inspect`.

use anyhow::{Context, Result, anyhow, bail};
use indicatif::HumanBytes;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::str::FromStr;

use lemmata::cli::{
    DownloadArgs, InfoArgs, InspectArgs, ModelsArgs, ModelsCommand, ModelsDownloadArgs,
    ModelsImportArgs, ModelsInfoArgs, ModelsPushArgs, ModelsSearchArgs,
};
use lemmata::engine::dataset::sha256_hex;
use lemmata::engine::primitives::{Entry, Schema, is_primitive};
use lemmata::finetune::external::{Trainer, trainer_for};
use lemmata::model::adapter::{AdapterConfig, needs_task_head};
use lemmata::model::direct::{HEAD_CONFIG, is_direct_classifier};
use lemmata::model::downloader::{download, refuse_other_model, refuse_shards};
use lemmata::model::hub::{self, Content, Hub, Plan, PlanFile, SourceRecord, Upload};
use lemmata::model::{
    Checkpoint, Downloader, HeadParadigm, HfCli, HfRepo, ModelSpec, TrainingManifest,
    detect_checkpoint_family, home, inspect_model_directory, inspect_safetensors, is_base_encoder,
    scan_registered_models, worker,
};
use lemmata::ui::clean;
use lemmata::ui::term::{self, Cell, ColorMode, Column, Table, Tone, Verdict};

use super::{log_status, parse_checkpoint};

pub fn handle_download(args: DownloadArgs) -> Result<()> {
    let color = ColorMode::for_stdout();
    let err_color = ColorMode::for_stderr();
    let download_all = args.all || args.checkpoint.eq_ignore_ascii_case("all");
    if !download_all && let Some(hf) = HfRepo::parse(&args.checkpoint)? {
        let dir = args.target_dir.unwrap_or_else(|| hf.local_dir());
        if args.verify_only {
            hf.verify_download_strict(&dir)?;
            println!(
                "{}",
                term::pass(
                    &format!("{hf} in {} has what lemmata reads", dir.display()),
                    color
                )
            );
            return Ok(());
        }
        return fetch(&hf, &dir, args.dry_run);
    }
    let checkpoints: Vec<Checkpoint> = if download_all {
        Checkpoint::downloadable_checkpoints().to_vec()
    } else {
        vec![parse_checkpoint(&args.checkpoint)?]
    };

    let resolve_target_dir = |ckpt: Checkpoint| match &args.target_dir {
        Some(dir) if download_all => Some(dir.join(ckpt.short_name())),
        dir => dir.clone(),
    };

    if args.verify_only {
        let verifier = Downloader {
            cli: HfCli::named("hf"),
        };
        let mut failed = Vec::new();
        for &checkpoint in &checkpoints {
            let target = resolve_target_dir(checkpoint);
            let report = verifier.verify_checkpoint(checkpoint, target.as_deref())?;
            println!(
                "Verifying checkpoint {} in {}",
                checkpoint.repo_id(),
                report.path.display()
            );
            if report.is_valid {
                println!(
                    "{}",
                    term::pass(
                        "All required checkpoint files are valid and present.",
                        color
                    )
                );
                for (f, sz) in report.found {
                    println!("  - {}: {}", f, term::fmt_bytes(sz));
                }
            } else {
                eprintln!(
                    "{}",
                    term::fail(
                        &format!("Missing required files in {}:", report.path.display()),
                        err_color
                    )
                );
                for m in &report.missing {
                    eprintln!("  - {}", m);
                }
                failed.push((checkpoint.repo_id(), report.missing.len(), report.path));
            }
        }
        if !failed.is_empty() {
            let (repo, count, path) = &failed[0];
            bail!(
                "Checkpoint verification failed for {} ({}/{} checkpoint(s) incomplete): {} missing required file(s) in {}",
                repo,
                failed.len(),
                checkpoints.len(),
                count,
                path.display()
            );
        }
        return Ok(());
    }

    for checkpoint in checkpoints {
        for (repo, dir) in checkpoint.downloads(resolve_target_dir(checkpoint).as_deref()) {
            fetch(&repo, &dir, args.dry_run)?;
        }
    }
    Ok(())
}

/// Download the root of `repo` into `dir`, or only list its files.
fn fetch(repo: &HfRepo, dir: &std::path::Path, dry_run: bool) -> Result<()> {
    let plan = download(repo, "main", "", false, dir, dry_run)?;
    if !dry_run {
        println!("{}", term::pass(&repo.ready(dir)?, ColorMode::for_stdout()));
        return Ok(());
    }
    println!(
        "[dry-run] {repo} at commit {}: {} into {}",
        plan.commit,
        HumanBytes(plan.total_bytes()),
        dir.display()
    );
    for file in &plan.files {
        println!("  - {} ({})", file.name, HumanBytes(file.size));
    }
    Ok(())
}

fn checkpoint_domain_summary(ckpt: Checkpoint) -> &'static str {
    match ckpt {
        Checkpoint::English => {
            "English text classification, email triage, toxicity guardrails (~39.5ms)"
        }
        Checkpoint::Multilingual => "100+ languages, 2.2x faster forward pass (~32.8ms)",
        Checkpoint::TypedDecisions => {
            "Specialized enterprise workflows (0.766 acc after fine-tuning)"
        }
        Checkpoint::AutoRoute => "<0.5ms Unicode script router between English & Multilingual",
        Checkpoint::ModernBertZeroShot => {
            "ModernBERT-large NLI zero-shot cross-encoder (8k context, RoPE + FlashAttn)"
        }
        Checkpoint::DebertaV3ZeroShot => {
            "DeBERTa-v3-large NLI zero-shot cross-encoder (512 context, disentangled attn)"
        }
        Checkpoint::EuroBert => {
            "Multilingual & European bidirectional encoder (8k context, RoPE + SwiGLU)"
        }
        Checkpoint::NeoBert => {
            "Compact 250M English representation encoder (4k context, RoPE + SwiGLU)"
        }
        Checkpoint::ModernBertNli => "Zero-shot NLI encoder baseline comparison profile",
        Checkpoint::MiniLmNli => "Small English NLI zero-shot cross-encoder (512 context)",
        Checkpoint::Remote => "A model on a server that speaks System One",
    }
}

pub fn handle_info(args: InfoArgs) -> Result<()> {
    // An hf: spec or a model directory: inspect what it resolves to.
    let resolved = (!args.checkpoint.eq_ignore_ascii_case("all")
        && Checkpoint::from_str(&args.checkpoint).is_err())
    .then(|| ModelSpec::locate(&args.checkpoint, None))
    .transpose()?
    .map(|spec| spec.active_config_dir());
    if let Some(dir) = args.inspect_dir.as_ref().or(resolved.as_ref()) {
        let spec = lemmata::model::inspect_model_directory(dir)?;
        if args.json {
            println!("{}", serde_json::to_string_pretty(&spec)?);
        } else {
            lemmata::model::print_models_inventory(&[spec]);
        }
        return Ok(());
    }
    if args.inventory {
        let specs = lemmata::model::scan_registered_models();
        if args.json {
            println!("{}", serde_json::to_string_pretty(&specs)?);
        } else {
            lemmata::model::print_models_inventory(&specs);
        }
        return Ok(());
    }

    let checkpoints: Vec<Checkpoint> = if args.checkpoint.eq_ignore_ascii_case("all") {
        Checkpoint::all().to_vec()
    } else {
        vec![parse_checkpoint(&args.checkpoint)?]
    };

    let verifier = Downloader {
        cli: HfCli::named("hf"),
    };
    let primary_ckpt = checkpoints.first().copied().unwrap_or(Checkpoint::English);
    let local_dir = args.local_dir.as_deref();
    let local_verification = verifier.verify_checkpoint(primary_ckpt, local_dir).ok();
    // What the command always reported when no directory was typed.
    let shown_dir = local_dir.unwrap_or(Path::new("models/laya"));

    if args.json {
        let ckpt_json: Vec<_> = checkpoints
            .iter()
            .map(|&c| {
                let installed = verifier
                    .verify_checkpoint(c, local_dir)
                    .map(|r| r.is_valid)
                    .unwrap_or(false);
                let paradigm = lemmata::model::head_paradigm_for(c);
                serde_json::json!({
                    "repo_id": c.repo_id(), "backbone": c.backbone(), "parameters": c.param_count(),
                    "context_window": c.context_window(), "head_budget": c.head_budget(),
                    "head_paradigm": paradigm.as_str(), "head_complexity": paradigm.complexity_notation(),
                    "local_dir": c.local_dir(), "installed": installed,
                    "domain": checkpoint_domain_summary(c),
                })
            })
            .collect();
        let out = serde_json::json!({
            "checkpoints": ckpt_json,
            "device": lemmata::model::native::device_label(),
            "local_dir": shown_dir,
            "local_valid": local_verification.as_ref().map(|r| r.is_valid).unwrap_or(false),
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    let color = ColorMode::for_stdout();
    println!(
        "{}",
        term::pass(
            &format!(
                "System 1 Decision Model Registry (device: {})",
                lemmata::model::native::device_label()
            ),
            color
        )
    );

    let mut table = Table::new([
        Column::left("Checkpoint").truncate_middle(),
        Column::left("Backbone").truncate_middle(),
        Column::right("Params"),
        Column::right("Ctx"),
        Column::left("State"),
    ]);

    for ckpt in checkpoints {
        let installed = verifier
            .verify_checkpoint(ckpt, local_dir)
            .map(|r| r.is_valid)
            .unwrap_or(false);
        let state = if installed {
            Cell::status(Verdict::Pass, "local")
        } else {
            Cell::dim("-")
        };
        table.row([
            Cell::text(ckpt.repo_id()),
            Cell::text(ckpt.backbone()),
            Cell::text(ckpt.param_count()),
            Cell::text(format!("{}", ckpt.context_window())),
            state,
        ]);
    }

    println!(
        "\n{}\n\nLocal cache ({}):",
        table.render(color),
        local_verification
            .as_ref()
            .map(|r| r.path.display().to_string())
            .unwrap_or_else(|| shown_dir.display().to_string())
    );
    if let Some(rep) = local_verification {
        if rep.is_valid {
            println!(
                "  {}",
                term::pass("Local checkpoint ready and verified.", color)
            );
            for (f, sz) in rep.found {
                println!("  - {}: {}", f, term::fmt_bytes(sz));
            }
        } else {
            println!("  {}", term::warn("Incomplete or missing files:", color));
            for m in rep.missing {
                println!("  - missing: {}", m);
            }
        }
    } else {
        println!(
            "  {}",
            term::warn(
                "Directory does not exist yet. Run `lemmata models download <model>` to fetch weights.",
                color
            )
        );
    }
    Ok(())
}

pub fn handle_inspect(args: InspectArgs) -> Result<()> {
    let target_path = match (&args.checkpoint, &args.file) {
        (None, Some(file)) => file.clone(),
        (ckpt, _) => parse_checkpoint(ckpt.as_deref().unwrap_or("english"))?
            .local_dir()
            .join("model.safetensors"),
    };
    log_status(
        args.json,
        format!("Inspecting Safetensors weights: {}", target_path.display()),
    );
    let rep = inspect_safetensors(&target_path)?;

    if args.json {
        let json_val = serde_json::json!({
            "architecture": rep.architecture,
            "total_tensors": rep.total_tensors, "total_parameters": rep.total_parameters,
            "dtypes": rep.dtypes, "is_laya_compatible": rep.is_laya_compatible,
            "has_classifier_head": rep.has_classifier_head,
            "has_act_head": rep.has_act_head, "has_decision_scorer": rep.has_decision_scorer,
            "file_size_bytes": rep.file_size_bytes, "header_size_bytes": rep.header_size_bytes,
        });
        println!("{}", serde_json::to_string_pretty(&json_val)?);
        return Ok(());
    }

    let color = ColorMode::for_stdout();
    let mut table = Table::new([
        Column::left("Property"),
        Column::left("Value").truncate_middle(),
    ]);
    table.row(["Architecture", rep.architecture.as_str()]);
    table.row(["Tensors", &term::fmt_count(rep.total_tensors as u64)]);
    table.row([
        "Parameters",
        &format!(
            "{:.2}M ({})",
            rep.total_parameters as f64 / 1_000_000.0,
            term::fmt_count(rep.total_parameters)
        ),
    ]);
    table.row([
        "File size",
        &format!(
            "{} (header {} B)",
            term::fmt_bytes(rep.file_size_bytes),
            term::fmt_count(rep.header_size_bytes)
        ),
    ]);
    table.row(["Dtypes", &format!("{:?}", rep.dtypes)]);
    table.row([
        Cell::text("Task head"),
        if rep.has_classifier_head {
            Cell::status(Verdict::Pass, "verified")
        } else {
            Cell::status(Verdict::Warn, "backbone only")
        },
    ]);

    println!("\n{}\n\nSample tensor shapes:", table.render(color));
    for (name, shape) in rep.tensor_shapes.iter().take(8) {
        println!("  - {:<45} {:?}", name, shape);
    }
    println!(
        "  ... and {} more tensors.",
        rep.total_tensors.saturating_sub(8)
    );
    Ok(())
}

pub fn handle_models(args: ModelsArgs) -> Result<()> {
    let json = args.json;
    match args.command.unwrap_or(ModelsCommand::List) {
        ModelsCommand::List => list_models(json),
        ModelsCommand::Search(a) => search_models(&a, json),
        ModelsCommand::Download(a) => download_models(&a, json),
        ModelsCommand::Import(a) => import_model(&a, json),
        ModelsCommand::Info(a) => model_info(&a, json),
        ModelsCommand::Inspect(a) => inspect_model(named(&a.model, &a.checkpoint), json),
        ModelsCommand::Push(a) => push_model(&a, json),
    }
}

/// The model of a command that takes it as an argument or after `-c`.
fn named<'a>(model: &'a Option<String>, checkpoint: &'a Option<String>) -> &'a str {
    let model = model.as_ref().or(checkpoint.as_ref());
    model.map_or("", |m| m.as_str())
}

/// The built-in checkpoints: what `-c` calls each one, its weights in bytes, and its license.
const BUILT_IN: [(&str, Checkpoint, u64, &str); 9] = [
    ("english", Checkpoint::English, 842_609_210, "apache-2.0"),
    (
        "multilingual",
        Checkpoint::Multilingual,
        643_835_514,
        "apache-2.0",
    ),
    (
        "typed-decisions",
        Checkpoint::TypedDecisions,
        842_609_220,
        "apache-2.0",
    ),
    (
        "modernbert-zeroshot",
        Checkpoint::ModernBertZeroShot,
        791_684_972,
        "apache-2.0",
    ),
    (
        "deberta-v3",
        Checkpoint::DebertaV3ZeroShot,
        870_176_356,
        "mit",
    ),
    (
        "modernbert-nli",
        Checkpoint::ModernBertNli,
        1_583_355_740,
        "apache-2.0",
    ),
    (
        "eurobert",
        Checkpoint::EuroBert,
        1_241_078_936,
        "apache-2.0",
    ),
    ("neobert", Checkpoint::NeoBert, 980_567_608, "mit"),
    (
        "minilm-nli",
        Checkpoint::MiniLmNli,
        328_499_560,
        "apache-2.0",
    ),
];

const NATIVE: &str = "lemmata";
const TUNED: &str = "lemmata, once fine-tuned";
/// The Python code of its authors runs the model, in a worker process that lemmata starts.
const WORKER: &str = "lemmata, with --trust-remote-code";
/// lemmata asks the server that runs the model.
const SERVER: &str = "vLLM or SGLang, with -c 'URL|MODEL'";

/// Other models worth knowing: repo, parameters, weights in bytes, context window, license, and
/// what runs it.
const OTHERS: [(&str, &str, u64, usize, &str, &str); 5] = [
    (
        "answerdotai/ModernBERT-base",
        "150M",
        598_635_032,
        8192,
        "apache-2.0",
        TUNED,
    ),
    (
        "vllm-sr/Decision-2.0-Kai-0.6B",
        "0.6B",
        1_507_642_792,
        8192,
        "apache-2.0",
        WORKER,
    ),
    (
        "vllm-sr/d3-lite",
        "0.9B",
        1_707_072_248,
        262_144,
        "apache-2.0",
        WORKER,
    ),
    (
        "t-tech/T-Decision-1-0.8B",
        "1.1B",
        2_723_154_808,
        262_144,
        "apache-2.0",
        SERVER,
    ),
    (
        "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16",
        "8.5B",
        16_979_143_792,
        131_072,
        "openmdw-1.1",
        WORKER,
    ),
];

fn print_json(value: &impl serde::Serialize) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(value)?);
    Ok(())
}

fn fmt_context_compact(ctx: Option<u64>) -> String {
    match ctx {
        None => term::DASH.to_string(),
        Some(n) if n >= 16_384 => format!("{}k", n / 1024),
        Some(n) => n.to_string(),
    }
}

fn compact_license(license: Option<&str>) -> &str {
    match license {
        None | Some("") => term::DASH,
        Some("openmdw-1.1") => "openmdw",
        Some(other) => other,
    }
}

fn compact_state_cell(installed: bool, runs_in: Option<&str>) -> Cell {
    if installed {
        return Cell::status(Verdict::Pass, "local");
    }
    match runs_in {
        Some(TUNED) => Cell::dim("ft only"),
        Some(WORKER) => Cell::dim("py code"),
        Some(SERVER) => Cell::dim("remote"),
        _ => Cell::dim(term::DASH),
    }
}

/// The Hub repo of a checkpoint name, `hf:<org>/<repo>`, or `<org>/<repo>`, and its directory in a
/// model home.
fn hub_model(model: &str) -> Result<(HfRepo, PathBuf, Option<Checkpoint>)> {
    let model = model.trim();
    let named = Checkpoint::from_str(model);
    let spec = match named {
        Ok(Checkpoint::AutoRoute) => {
            bail!("`route` picks between two models: name `english` or `multilingual`")
        }
        Ok(ckpt) => format!("hf:{}", ckpt.repo_id()),
        Err(_) if model.contains('/') && !model.contains(':') => format!("hf:{model}"),
        Err(_) => model.to_string(),
    };
    match (HfRepo::parse(&spec)?, named) {
        (Some(repo), Ok(ckpt)) => Ok((repo, ckpt.local_dir(), Some(ckpt))),
        (Some(repo), Err(_)) => Ok((repo.clone(), repo.local_dir(), None)),
        (None, named) => bail!(
            "{}, or hf:<org>/<repo> for a model on the Hugging Face Hub",
            named.err().unwrap_or_default()
        ),
    }
}

/// Where a directory's model came from, when lemmata recorded it, and whether its weights are here.
fn installed(dir: &Path) -> Value {
    let source = SourceRecord::load(dir);
    let here = source.is_some() || dir.join("model.safetensors").exists();
    json!({
        "installed": here,
        "path": here.then_some(dir),
        "revision": source.map(|s| s.revision),
    })
}

fn list_models(json: bool) -> Result<()> {
    let mut local = scan_registered_models();
    let mut models = Vec::new();
    let mut add = |mut model: Value, dir: &Path| {
        for (key, value) in installed(dir).as_object().into_iter().flatten() {
            model[key] = value.clone();
        }
        models.push(model);
    };
    for (name, ckpt, bytes, license) in BUILT_IN {
        let dir = ckpt.local_dir();
        local.retain(|m| m.local_path != dir);
        let model = json!({"model": name, "repo_id": ckpt.repo_id(), "parameters": ckpt.param_count(),
            "weights_bytes": bytes, "context_window": ckpt.context_window(), "license": license,
            "runs_in": NATIVE});
        add(model, &dir);
    }
    for (repo, params, bytes, context, license, runs_in) in OTHERS {
        let (_, dir, _) = hub_model(repo)?;
        local.retain(|m| m.local_path != dir);
        let model = json!({"model": format!("hf:{repo}"), "repo_id": repo, "parameters": params,
            "weights_bytes": bytes, "context_window": context, "license": license,
            "runs_in": runs_in});
        add(model, &dir);
    }
    // What is installed beside the recommended models.
    for m in local {
        // Not a copy that the name does not mean: that one has only its path.
        let hf = HfRepo::parse(&format!("hf:{}", m.model_id)).ok().flatten();
        let is_hf = hf.is_some_and(|hf| hf.local_dir() == m.local_path);
        let name = match is_hf {
            true => format!("hf:{}", m.model_id),
            false => m.local_path.display().to_string(),
        };
        // What `inspect` says: a sharded model from --raw has a known family, and no loader.
        let is_whole = missing_files(&m.local_path)?.is_empty();
        let native = is_whole && detect_checkpoint_family(&m.local_path).is_ok();
        let runs_in = match native {
            true if is_base_encoder(&m.local_path) => Some(TUNED),
            true => Some(NATIVE),
            false => (is_whole && worker::serves(&m.local_path)).then_some(WORKER),
        };
        // Without them, these numbers are guesses.
        let has_weights = m.local_path.join("model.safetensors").exists();
        let parameters = format!("{:.0}M", m.total_parameters as f64 / 1e6);
        let model = json!({"model": name, "repo_id": is_hf.then_some(m.model_id),
            "parameters": has_weights.then_some(parameters),
            "weights_bytes": m.disk_usage_bytes,
            "context_window": native.then_some(m.max_position_embeddings),
            "license": null, "runs_in": runs_in});
        add(model, &m.local_path);
    }

    let homes = home::model_homes();
    if json {
        return print_json(&json!({
            "device": lemmata::model::native::device_label(),
            "model_directories": homes,
            "models": models,
        }));
    }
    let color = ColorMode::for_stdout();
    let installed_count = models
        .iter()
        .filter(|m| m["installed"].as_bool() == Some(true))
        .count();
    let primary_home = homes
        .first()
        .map(|h| h.display().to_string())
        .unwrap_or_else(|| "models".to_string());
    let headline = format!(
        "{} models available ({installed_count} installed in {primary_home}).",
        models.len()
    );
    let headline = if term::display_width(&headline) + 2 > term::MAX_WIDTH {
        format!(
            "{} models available ({installed_count} installed).",
            models.len()
        )
    } else {
        headline
    };

    let mut out = Table::new([
        Column::left("Model").truncate_middle(),
        Column::right("Params"),
        Column::right("Size"),
        Column::right("Ctx"),
        Column::left("License"),
        Column::left("State"),
    ]);
    for m in &models {
        let model_name = m["model"].as_str().unwrap_or(term::DASH);
        let params = m["parameters"].as_str().unwrap_or(term::DASH);
        let size = m["weights_bytes"]
            .as_u64()
            .map(term::fmt_bytes)
            .unwrap_or_else(|| term::DASH.to_string());
        let ctx = fmt_context_compact(m["context_window"].as_u64());
        let license = compact_license(m["license"].as_str());
        let is_installed = m["installed"].as_bool() == Some(true);
        let state = compact_state_cell(is_installed, m["runs_in"].as_str());
        out.row([
            Cell::text(model_name),
            Cell::text(params),
            Cell::text(size),
            Cell::text(ctx),
            Cell::text(license),
            state,
        ]);
    }
    let next = term::render_next(
        &[
            "lemmata models download english",
            "lemmata models search toxicity",
        ],
        color,
    );
    println!(
        "{}\n\n{}\n\n{next}",
        term::pass(&headline, color),
        out.render(color)
    );
    Ok(())
}

/// The Hub tags of models that fit lemmata.
const SEARCH_TAGS: [&str; 4] = [
    "decision-model",
    "zero-shot-classification",
    "text-classification",
    "fill-mask",
];

fn search_models(args: &ModelsSearchArgs, json: bool) -> Result<()> {
    let hub = Hub::from_env()?;
    let limit = usize::from(args.limit);
    let mut hits = Vec::new();
    if args.tags.is_empty() {
        // The Hub has no "any of these tags", so each one is its own search.
        for tag in SEARCH_TAGS {
            hits.extend(hub.search(&args.query, limit, &[tag])?);
        }
        hits.sort_by_key(|hit| std::cmp::Reverse(hit.downloads));
        let mut seen = HashSet::new();
        hits.retain(|hit| seen.insert(hit.repo_id.clone()));
        hits.truncate(limit);
    } else {
        let tags: Vec<&str> = args.tags.iter().map(String::as_str).collect();
        hits = hub.search(&args.query, limit, &tags)?;
    }
    if json {
        return print_json(&hits);
    }
    let color = ColorMode::for_stdout();
    if hits.is_empty() {
        println!(
            "{}",
            term::warn(
                &format!("No model on the Hub matches '{}'.", args.query),
                color
            )
        );
        return Ok(());
    }
    let mut out = Table::new([
        Column::left("Model").truncate_middle(),
        Column::left("Task"),
        Column::right("Downloads"),
        Column::right("Likes"),
    ]);
    for hit in &hits {
        out.row([
            format!("hf:{}", hit.repo_id),
            hit.pipeline_tag
                .clone()
                .unwrap_or_else(|| term::DASH.into()),
            term::fmt_count(hit.downloads),
            term::fmt_count(hit.likes),
        ]);
    }
    let next_info = format!("lemmata models info hf:{}", hits[0].repo_id);
    println!(
        "{}\n\n{}\n\n{}",
        term::pass(
            &format!("{} models matching '{}'.", hits.len(), args.query),
            color
        ),
        out.render(color),
        term::render_next(&[next_info], color)
    );
    Ok(())
}

fn download_models(args: &ModelsDownloadArgs, json: bool) -> Result<()> {
    let named = named(&args.model, &args.checkpoint);
    let models = match Checkpoint::from_str(named) {
        _ if args.all => BUILT_IN.map(|(name, ..)| name).to_vec(),
        Ok(Checkpoint::AutoRoute) => vec!["english", "multilingual"],
        _ => vec![named],
    };
    if models.len() > 1 && args.target_dir.is_some() {
        bail!("`route` is two models. Download `english` and `multilingual` one at a time");
    }
    if args.via_hf_cli && json {
        bail!("--via-hf-cli shows what the Hugging Face CLI prints, so it has no --json");
    }
    let mut done = Vec::new();
    for model in models {
        let (repo, mut home, ckpt) = hub_model(model)?;
        if !args.subfolder.is_empty() {
            // One directory holds one model, so a folder of a repo gets its own.
            home.push(&args.subfolder);
        }
        let dir = args.target_dir.clone().unwrap_or(home);
        if args.via_hf_cli {
            let cli = Downloader::detect()?;
            match ckpt {
                Some(ckpt) => cli.download(ckpt, Some(&dir), args.dry_run)?,
                None => cli.download_hf(&repo, &dir, args.dry_run)?,
            }
            continue;
        }
        let (revision, folder) = (&args.revision, &args.subfolder);
        let plan = download(&repo, revision, folder, args.raw, &dir, args.dry_run)?;
        if !json {
            let what = format!(
                "{model}: {} files, {}, at commit {}",
                plan.files.len(),
                HumanBytes(plan.total_bytes()),
                &plan.commit[..8]
            );
            if args.dry_run {
                println!("Would download {what} of {repo}, in {}", dir.display());
                for file in &plan.files {
                    println!("  {:>12}  {}", HumanBytes(file.size).to_string(), file.name);
                }
            } else if args.raw {
                println!(
                    "{}",
                    term::pass(
                        &format!("{what} of {repo}, in {}", dir.display()),
                        ColorMode::for_stdout()
                    )
                );
            } else {
                // `ready` wants a config.json, and a folder in Laya's layout has none. The plan
                // has checked that lemmata runs it.
                let how = repo.ready(&dir).unwrap_or_else(|_| {
                    format!("It is in {0}. Use it with `-c {0}`.", dir.display())
                });
                println!("{}\n  {how}", term::pass(&what, ColorMode::for_stdout()));
            }
        }
        done.push(json!({"model": model, "repo_id": plan.repo.repo_id(), "subfolder": plan.subfolder,
            "revision": plan.commit, "path": dir, "total_bytes": plan.total_bytes(), "files": plan.files}));
    }
    match json {
        true => print_json(&json!({"dry_run": args.dry_run, "models": done})),
        false => Ok(()),
    }
}

const CALIBRATION: &str = "lemmata_calibration.json";

fn import_model(args: &ModelsImportArgs, json: bool) -> Result<()> {
    let typed = Path::new(&args.source);
    let (from, (repo, subfolder, commit)) = if typed.is_dir() {
        let known = match hub::source_of(typed) {
            Some(known) => known,
            None => {
                let named = args.as_model.as_deref().with_context(|| {
                    format!(
                        "{} does not say where it came from. Name the model it holds with --as, such as `--as hf:<org>/<repo>`. To use a folder as it is, a fine-tuned model for example, pass it with -c: that needs no import",
                        typed.display()
                    )
                })?;
                let (repo, ..) = hub_model(named)?;
                let commit = args
                    .revision
                    .clone()
                    .or_else(|| Some(home::hf_cli_record(typed, "config.json")?.0));
                let commit = commit.with_context(|| {
                    format!(
                        "{} does not say which commit of {repo} it holds. Pass it with --revision (the model's page on the Hub lists its commits)",
                        typed.display()
                    )
                })?;
                (repo, String::new(), commit)
            }
        };
        (typed.to_path_buf(), known)
    } else {
        let (repo, ..) = hub_model(&args.source).with_context(|| {
            format!(
                "There is no folder {}, and no model has that name",
                args.source
            )
        })?;
        let revision = args.revision.as_deref().unwrap_or("main");
        let (snapshot, commit) = Hub::from_env()?.cached(&repo, revision).with_context(|| {
            format!(
                "There is no folder {}, and the Hugging Face cache does not have {repo} at '{revision}'. `lemmata models download {}` gets it from the Hub",
                args.source, args.source
            )
        })?;
        (snapshot, (repo, String::new(), commit))
    };
    if typed.is_dir() && args.revision.as_ref().is_some_and(|r| *r != commit) {
        bail!(
            "{} holds commit {commit}, not the one that --revision gives",
            from.display()
        );
    }

    let model = match &args.as_model {
        Some(name) => name.clone(),
        // `org/repo` without `hf:` is also the name of a built-in checkpoint.
        None if typed.is_dir() => repo.repo_id(),
        None => args.source.clone(),
    };
    let (wanted, mut dir, mut named) = hub_model(&model)?;
    if named.is_none() && wanted != repo {
        bail!("{} holds {repo}, not {wanted}", from.display());
    }
    if args.as_model.is_none() && !subfolder.is_empty() {
        dir.push(&subfolder);
        named = None;
    }
    let all = hub::folder_files(&from)?;
    let mut files = hub::checkpoint_files(&from, &all)?;
    if let Some(record) = SourceRecord::load(&from) {
        // Weights never change after a download. Configs may: `calibrate` writes temperatures.
        for file in files
            .iter_mut()
            .filter(|f| f.name.ends_with(".safetensors"))
        {
            file.sha256 = record.files.get(&file.name).cloned();
        }
    } else {
        // What the Hugging Face CLI recorded beside each file.
        for file in &mut files {
            let Some((of, sha256)) = home::hf_cli_record(&from, &file.name) else {
                continue;
            };
            if !of.eq_ignore_ascii_case(&commit) {
                bail!(
                    "{} in {} is from commit {of}, not {commit}. An update that was interrupted leaves files of two commits. Get the model again with `lemmata models download {repo}`",
                    file.name,
                    from.display()
                );
            }
            file.sha256 = sha256.or(file.sha256.take());
        }
    }
    if let Some(ckpt) = named {
        let holds = detect_checkpoint_family(&from)?;
        if holds != ckpt {
            bail!("{} holds a {holds} model, not {model}", from.display());
        }
    }
    let plan = Plan {
        repo,
        subfolder,
        commit,
        files,
    };
    refuse_shards(&plan)?;
    refuse_other_model(&dir, &plan)?;
    if dir
        .canonicalize()
        .is_ok_and(|d| from.canonicalize().is_ok_and(|f| d == f))
    {
        bail!("{} is the model's directory already", dir.display());
    }
    let record = hub::import(&plan, &from, &dir)?;
    if json {
        return print_json(&json!({"model": model, "path": dir, "source": record}));
    }
    println!(
        "{}",
        term::pass(
            &format!(
                "{model} is ready in {} (commit {}, {} files, {})",
                dir.display(),
                &record.revision[..8],
                record.files.len(),
                HumanBytes(plan.total_bytes())
            ),
            ColorMode::for_stdout()
        )
    );
    Ok(())
}

fn model_info(args: &ModelsInfoArgs, json: bool) -> Result<()> {
    let (repo, mut dir, _) = hub_model(named(&args.model, &args.checkpoint))?;
    if !args.subfolder.is_empty() {
        dir.push(&args.subfolder);
    }
    let hub = Hub::from_env()?;
    let info = hub.info(&repo, &args.revision)?;
    let plan = hub.plan(&repo, &info.commit, &args.subfolder, false);
    let plan = plan.and_then(|plan| match repo.to_string() == worker::VEGA_READER {
        true => Err(anyhow!(
            "it answers no questions, and vega-U reads its input with it"
        )),
        false => refuse_shards(&plan).map(|()| plan),
    });
    let config = plan.as_ref().ok();
    let config = config.and_then(|plan| hub.read_json(plan, "config.json").ok());
    let config: Value = serde_json::from_slice(&config.unwrap_or_default()).unwrap_or_default();
    let by_worker = worker::serves_config(&config);
    // `is_base_encoder` reads the weights, and those are not here. The config says the same.
    let tune_first = plan.as_ref().ok().and_then(|plan| {
        if !needs_task_head(config["model_type"].as_str().unwrap_or_default())
            || plan.files.iter().any(|f| f.name.ends_with(HEAD_CONFIG))
        {
            return None;
        }
        let classes = config["architectures"].as_array().into_iter().flatten();
        let has_head = classes
            .filter_map(Value::as_str)
            .any(|class| class.ends_with("ForSequenceClassification"));
        match has_head {
            false => Some(("finetune run", "it is a base encoder")),
            true if !has_nli_labels(&config) => Some((
                "finetune run --direct-head",
                "its labels are not NLI labels",
            )),
            true => None,
        }
    });
    let here = installed(&dir);
    if json {
        let mut out = serde_json::to_value(&info)?;
        out["runs_in_lemmata"] = plan.is_ok().into();
        out["needs_fine_tuning"] = tune_first.is_some().into();
        out["needs_trust_remote_code"] = by_worker.into();
        out["why_not"] = plan.as_ref().err().map(|e| format!("{e:#}")).into();
        out["download_bytes"] = plan.as_ref().ok().map(Plan::total_bytes).into();
        out["download_files"] = json!(plan.as_ref().ok().map(|p| &p.files));
        out["installed"] = here;
        return print_json(&out);
    }
    let or_dash = |text: &Option<String>| text.clone().unwrap_or_else(|| "-".into());
    let access = match (info.private, info.gated) {
        (true, _) => "private",
        (_, true) => "gated: accept its terms on its page, and set HF_TOKEN",
        _ => "public",
    };
    let (runs, size) = match &plan {
        Ok(plan) => (
            match tune_first {
                _ if by_worker => {
                    "with --trust-remote-code, because only the Python code of its authors can run it"
                        .into()
                }
                Some((command, why)) => format!("after `lemmata {command}`, because {why}"),
                None => "yes".into(),
            },
            format!(
                "{} files, {}",
                plan.files.len(),
                HumanBytes(plan.total_bytes())
            ),
        ),
        Err(e) => (format!("no: {e:#}"), "-".into()),
    };
    let local = match here["path"].as_str() {
        Some(path) => format!(
            "{path} (commit {})",
            here["revision"].as_str().unwrap_or("unknown")
        ),
        None => "no".into(),
    };
    print_fields(&[
        ("Model", format!("https://huggingface.co/{}", info.repo_id)),
        ("Commit", info.commit),
        ("License", or_dash(&info.license)),
        ("Task", or_dash(&info.pipeline_tag)),
        ("Access", access.into()),
        (
            "Downloads",
            format!("{} ({} likes)", info.downloads, info.likes),
        ),
        ("Updated", or_dash(&info.last_modified)),
        ("Runs", runs),
        ("Download", size),
        ("Installed", local),
    ]);
    Ok(())
}

fn print_fields(fields: &[(&str, String)]) {
    for (name, value) in fields {
        println!("{:<13} {}", format!("{name}:"), clean(value));
    }
}

/// Every command that scores or embeds text with a model.
const SCORING: &str = "classify, eval, bench, compare, explain, calibrate, conformal, defer, ensemble, probe, ood, teacher select";

/// The same commands: those that take a model that a Python worker runs, and the others.
const WORKER_SCORING: [&str; 2] = [
    "classify, eval, defer, conformal",
    "bench, compare, explain, calibrate, ensemble, probe, ood, teacher select",
];

fn inspect_model(model: &str, json: bool) -> Result<()> {
    // An installed `<org>/<repo>`, as the other commands take it. A folder of that name goes first.
    let full_name = match hub_model(model) {
        Ok((repo, dir, None)) if !Path::new(model).exists() && dir.exists() => repo.to_string(),
        _ => model.to_string(),
    };
    let model = full_name.as_str();
    let is_hf = HfRepo::parse(model)?;
    let named = Checkpoint::from_str(model.trim());
    if named == Ok(Checkpoint::AutoRoute) {
        bail!("`route` picks between two models: inspect `english` or `multilingual`");
    }
    // `models inspect` is read-only: verify `hf:` downloads strictly so it never offers an
    // interactive download prompt in a terminal.
    let spec = match &is_hf {
        Some(hf) => {
            let dir = hf.local_dir();
            match hf.verify_download_strict(&dir) {
                Ok(()) => ModelSpec::locate(model, None),
                Err(e) => Err(e),
            }
        }
        None => ModelSpec::locate(model, None),
    };
    // A model that lemmata cannot run is still a folder to look at.
    let (base, adapter) = match (&spec, &is_hf) {
        (Ok(spec), _) => (spec.base_weights_dir(), spec.adapter_dir.clone()),
        (Err(_), Some(hf)) => (hf.local_dir(), None),
        (Err(_), None) => (PathBuf::from(model), None),
    };
    let weights = base.join("model.safetensors");
    if adapter.is_none() && !base.join("config.json").exists() && !weights.exists() {
        match (&spec, named.is_ok() || is_hf.is_some()) {
            (_, true) => bail!(
                "{model} is not in {}. Get it with `lemmata models download {model}`.{}",
                base.display(),
                is_hf.map_or_else(String::new, |hf| home::passed_over_hint(&hf.local_subdir()))
            ),
            (Err(e), _) => bail!("{}", clean(&format!("{e:#}"))),
            _ => bail!("{} holds no model", base.display()),
        }
    }

    let own = adapter.clone().unwrap_or_else(|| base.clone());
    let manifest = TrainingManifest::load_if_present(&own)?;
    let info = inspect_model_directory(&base).ok();
    let family = info.as_ref().map(|i| i.model_type.clone());
    let architectures = info.as_ref().map(|i| i.architectures.clone());
    let tensors = weights
        .exists()
        .then(|| inspect_safetensors(&weights))
        .transpose()?;
    let read = |path: PathBuf| -> Value {
        std::fs::read(path)
            .ok()
            .and_then(|raw| serde_json::from_slice(&raw).ok())
            .unwrap_or_default()
    };
    // For a model that lemmata cannot run, `info` has guesses.
    let info = info.filter(|_| spec.is_ok());
    let head = match &info {
        _ if is_direct_classifier(&own) => Some(HeadParadigm::DirectClassifier),
        _ if adapter.is_none() && is_base_encoder(&base) => None,
        info => info.as_ref().map(|i| i.detected_paradigm),
    };
    // What the loaders read per window: the trained length, else the default of the head.
    let limit = info.as_ref().map(|i| i.max_position_embeddings);
    let default = match head {
        Some(HeadParadigm::JointSinglePass) => read(base.join("rl_agent_config.json"))["max_len"]
            .as_u64()
            .map_or(512, |n| n as usize),
        Some(HeadParadigm::GenerativeMlmVerbalizer) => 2048,
        _ => 512,
    };
    let trained = manifest.as_ref().and_then(|m| m.base_model.max_len);
    let window = limit.map(|limit| trained.unwrap_or(default).min(limit));

    let missing = missing_files(&base)?;
    let supports = support(model, &spec, head, &base, &own, manifest.as_ref(), &missing);
    // An adapter is whole without its base, which is another folder. `locate` checked its files.
    let result = match &spec {
        _ if adapter.is_some() || missing.is_empty() => Ok(()),
        Err(e) if !worker::serves(&base) => match trainer_for(model, None) {
            // Only the GPU host downloads the weights of an external trainer's base.
            Ok(t) if t != Trainer::TrainPy && missing == ["model.safetensors"] => Ok(()),
            _ => Err(anyhow!("{}", clean(&format!("{e:#}")))),
        },
        _ => Err(anyhow!(
            "{model} is incomplete: lemmata needs {}",
            missing.join(", ")
        )),
    };
    let source = SourceRecord::load(&base);
    let peft = AdapterConfig::load(&own).ok();
    let out = json!({
        "model": model,
        "path": base,
        "missing_files": missing,
        "source": source.as_ref().map(|s| json!({"repo_id": s.repo_id, "subfolder": s.subfolder, "revision": s.revision})),
        "family": family,
        "architectures": architectures,
        "head": head.map(|h| h.as_str()),
        "parameters": tensors.as_ref().map(|t| t.total_parameters),
        "weights_bytes": tensors.as_ref().map(|t| t.file_size_bytes),
        "dtypes": tensors.as_ref().map(|t| &t.dtypes),
        "max_length": window,
        "max_length_limit": limit,
        "fine_tune": manifest.as_ref().map(|m| json!({
            "path": own, "run_id": m.run_id, "base": m.base_model.repo_id, "method": m.method.mode,
            "rank": peft.as_ref().map(|p| p.r),
            "questions": m.schema.questions.keys().collect::<Vec<_>>(),
        })),
        "commands": supports.iter().map(|(commands, works, note)| json!({
            "commands": commands.split(", ").collect::<Vec<_>>(), "works": works, "note": note,
        })).collect::<Vec<_>>(),
    });
    if json {
        print_json(&out)?;
        return result;
    }
    let text = |value: &Value| value.as_str().unwrap_or("-").to_string();
    let mut fields = vec![
        ("Model", model.to_string()),
        ("Weights in", text(&out["path"])),
    ];
    if let Some(s) = &source {
        fields.push((
            "Source",
            format!("hf:{} at commit {}", s.repo_id, s.revision),
        ));
    }
    if let Some(m) = &manifest {
        let base = &m.base_model.repo_id;
        let how = format!(
            "{} ({} of {base}) in {}",
            m.run_id,
            m.method.mode,
            own.display()
        );
        fields.push(("Fine-tune", how));
    }
    fields.push(("Family", text(&out["family"])));
    let head = match head {
        Some(head) => head.description(),
        None if spec.is_ok() => "none: a base encoder",
        None => "not one that lemmata runs",
    };
    fields.push(("Head", head.to_string()));
    if let Some(t) = &tensors {
        let kinds: Vec<&str> = t.dtypes.keys().map(String::as_str).collect();
        fields.push((
            "Parameters",
            format!("{:.1}M", t.total_parameters as f64 / 1e6),
        ));
        fields.push((
            "Weights",
            format!("{} ({})", HumanBytes(t.file_size_bytes), kinds.join(", ")),
        ));
    }
    if let (Some(window), Some(limit)) = (window, limit) {
        let text = format!("{window} tokens per window, up to {limit} with --max-len");
        fields.push(("Max length", text));
    }
    print_fields(&fields);
    if result.is_err() {
        eprintln!(
            "{}",
            term::fail(
                &format!("Missing required files in {}:", base.display()),
                ColorMode::for_stderr()
            )
        );
        for name in &missing {
            eprintln!("   - {}", clean(name));
        }
        return result;
    }
    let color = ColorMode::for_stdout();
    println!("Commands:");
    for (commands, works, note) in supports {
        let note = if note.is_empty() {
            note
        } else {
            format!("\n     {}", clean(&note))
        };
        let mark = if works {
            term::paint(term::PASS, Tone::Pass, color)
        } else {
            term::paint(term::FAIL, Tone::Fail, color)
        };
        println!("  {mark} {commands}{note}");
    }
    Ok(())
}

/// Whether one of the classes in a config.json is entailment.
fn has_nli_labels(config: &Value) -> bool {
    let labels = config["id2label"].as_object().into_iter().flatten();
    let mut names = labels.filter_map(|(_, name)| name.as_str());
    names.any(|name| name.to_lowercase().starts_with("entail"))
}

/// The files that lemmata needs in the model folder `dir` and that are not there: the check of
/// `lemmata download --verify-only`.
fn missing_files(dir: &Path) -> Result<Vec<String>> {
    if worker::serves(dir) {
        return Ok(worker::missing_files(dir));
    }
    let verifier = Downloader {
        cli: HfCli::named("hf"),
    };
    Ok(verifier.verify(dir)?.missing)
}

/// Which commands work with a model, and why not, or how. The first check is the one that the
/// commands themselves make. `missing` names the files that `base` does not have.
fn support(
    model: &str,
    spec: &Result<ModelSpec>,
    head: Option<HeadParadigm>,
    base: &Path,
    own: &Path,
    manifest: Option<&TrainingManifest>,
    missing: &[String],
) -> Vec<(&'static str, bool, String)> {
    let incomplete = || format!("{} has no {}", base.display(), missing.join(", "));
    let is_nli = head == Some(HeadParadigm::PairwiseNliCrossEncoder);
    let config = std::fs::read_to_string(base.join("config.json")).unwrap_or_default();
    let entails = has_nli_labels(&serde_json::from_str(&config).unwrap_or_default());
    let scoring = match ModelSpec::resolve(model, None) {
        Err(e) => Err(format!("{e:#}")),
        Ok(_) if !missing.is_empty() => Err(incomplete()),
        Ok(_) if is_nli && !entails => {
            Err("Its labels are not NLI labels: id2label in config.json has no `entailment`".into())
        }
        Ok(_) if head == Some(HeadParadigm::DirectClassifier) => Ok(format!(
            "Only with the questions of its fine-tune: {}",
            manifest.map_or_else(String::new, |m| {
                let name = |(id, q): (&String, &Value)| match q["type"].as_str() {
                    Some(kind) if is_primitive(q) => {
                        format!("{id} ({kind}, only in `classify` and `eval`)")
                    }
                    _ => id.clone(),
                };
                let names: Vec<String> = m.schema.questions.iter().map(name).collect();
                names.join(", ")
            })
        )),
        Ok(_) => Ok(String::new()),
    };
    let is_hf = matches!(HfRepo::parse(model), Ok(Some(_)));
    let by_name = is_hf || Checkpoint::from_str(model.trim()).is_ok();
    let finetune = match spec {
        Err(_) => match trainer_for(model, None) {
            Ok(trainer) if trainer != Trainer::TrainPy => {
                Ok(format!("{} trains it on a GPU host", trainer.name()))
            }
            _ => Err("lemmata cannot load it".into()),
        },
        Ok(_) if !by_name || own != base => {
            Err("It trains a checkpoint name or a downloaded hf:<org>/<repo>".into())
        }
        Ok(_) if !missing.is_empty() => Err(incomplete()),
        Ok(spec) if is_hf && spec.family == Checkpoint::NeoBert => {
            Err("It needs code from the repo, and lemmata never runs that. Use `neobert`".into())
        }
        Ok(_) if head.is_none() => Ok("It trains a new head for each question".into()),
        Ok(_) if is_nli && !entails => Ok("Only with --direct-head".to_string()),
        Ok(_) => Ok(String::new()),
    };
    let merge = match own.join("adapter_config.json").exists() {
        true if !missing.is_empty() => Err(incomplete()),
        true => Ok(String::new()),
        false => Err("It merges a LoRA or DoRA adapter into its base".to_string()),
    };
    let push = match manifest {
        Some(_) if own == base && !missing.is_empty() => Err(incomplete()),
        Some(_) => Ok(String::new()),
        None => Err("It publishes a fine-tuned model".to_string()),
    };
    let scoring = match worker::serves(base) {
        false => vec![(SCORING, scoring)],
        true => {
            let takes = match missing.is_empty() {
                true => Ok("Only with --trust-remote-code, and `eval` without timed passes".into()),
                false => Err(incomplete()),
            };
            WORKER_SCORING.into_iter().zip([takes, scoring]).collect()
        }
    };
    let others = [
        ("finetune run", finetune),
        ("finetune merge", merge),
        ("models push", push),
    ];
    let rows = scoring.into_iter().chain(others);
    rows.map(|(commands, result)| match result {
        Ok(note) => (commands, true, note),
        Err(why) => (commands, false, why),
    })
    .collect()
}

/// What training writes beside a model that has no rows of data in it. It is not sent, and it does
/// not stop a push.
const TELEMETRY: [&str; 2] = ["metrics_history.jsonl", "events.jsonl"];

/// Whether a file of this name can hold rows of data, a teacher's answers, receipts, or a log.
fn may_hold_data(name: &str) -> bool {
    let file = name.rsplit('/').next().unwrap_or(name).to_lowercase();
    let mut parts = file.split('.');
    let is_split = matches!(parts.next(), Some("train" | "val" | "cal" | "test"));
    let kinds = [
        "jsonl", "ndjson", "csv", "tsv", "parquet", "arrow", "xlsx", "db", "sqlite", "log", "zip",
        "tar", "gz", "zst",
    ];
    !TELEMETRY.contains(&file.as_str()) && (is_split || parts.any(|kind| kinds.contains(&kind)))
}

fn push_model(args: &ModelsPushArgs, json: bool) -> Result<()> {
    let id = args.repo.trim();
    let repo = HfRepo::parse(&format!("hf:{}", id.strip_prefix("hf:").unwrap_or(id)))?
        .context("--repo must be <org>/<name>")?;
    let dir = &args.folder;
    let all = hub::folder_files(dir)?;
    if let Some(name) = all.keys().find(|name| may_hold_data(name)) {
        bail!(
            "{} holds {name}, which can be training data or a log, so nothing was sent. Push the folder of the model alone, such as <run>/artifacts, or move that file out of it",
            dir.display()
        );
    }
    // A model's folder can come from anyone, and a link in it can name any file of this computer.
    let real = dir.canonicalize()?;
    let is_inside = |name: &String| {
        let file = dir.join(name).canonicalize();
        file.is_ok_and(|file| file.starts_with(&real))
    };
    if let Some(name) = all.keys().find(|name| !is_inside(name)) {
        bail!(
            "{name} in {} is a link to a file outside of it, so nothing was sent. Put a copy of the file there, or delete the link",
            dir.display()
        );
    }
    let manifest = TrainingManifest::load_if_present(dir)?.with_context(|| {
        format!(
            "{} is not a model that lemmata fine-tuned: it has no training_manifest.json. Push the artifacts folder of a run, or what `finetune merge` wrote",
            dir.display()
        )
    })?;
    let schema = args.schema.clone().or_else(|| {
        let own = dir.join(hub::SCHEMA);
        own.exists().then_some(own)
    });
    let report = lemmata::finetune::verify_artifact(&lemmata::finetune::VerifyArtifactOptions {
        artifact_dir: dir.clone(),
        split_dir: None,
        test_file: None,
        schema_path: schema.clone(),
        base_dir: None,
    })?;
    if let (Some(path), Some(false)) = (&schema, report.schema_verified) {
        bail!(
            "{} is not the schema that this model was trained on. Pass the one of its run, such as <run>/bundle/schema.json",
            path.display()
        );
    }
    if !report.valid {
        bail!(
            "{} is not a complete model, so nothing was sent:\n  - {}",
            dir.display(),
            report.errors.join("\n  - ")
        );
    }

    let questions = match &schema {
        Some(path) => Schema::load(path)?.entries,
        None => BTreeMap::new(),
    };

    let mut files = hub::checkpoint_files(dir, &all)?;
    files.retain(|f| f.name != hub::SCHEMA);
    let (mut uploads, hidden) = without_local_paths(dir, &files, &manifest)?;
    if schema.is_some() {
        uploads.push(Upload {
            name: hub::SCHEMA.into(),
            content: Content::Bytes(serde_json::to_vec_pretty(&questions)?),
            keep_theirs: false,
        });
    }
    // PEFT writes an empty template, which names the base by its local path.
    let theirs = std::fs::read_to_string(dir.join("README.md")).unwrap_or_default();
    let is_template = theirs.contains("# Model Card for Model ID")
        && theirs.contains("<!-- Provide a quick summary of what the model is/does. -->");
    let write_card = theirs.trim().is_empty() || is_template;
    let header = theirs.strip_prefix("---").unwrap_or_default();
    let header = header.split("\n---").next().unwrap_or_default();
    if !write_card && cut_paths(header).is_some() {
        bail!(
            "The header of {} names a path on this computer, so nothing was sent. Write `base_model: {}` there, or delete the file, and lemmata writes a new one",
            dir.join("README.md").display(),
            manifest.base_model.repo_id
        );
    }
    uploads.push(Upload {
        name: "README.md".into(),
        content: match write_card {
            true => Content::Bytes(model_card(&repo, &manifest, &files, &questions).into_bytes()),
            false => Content::File(dir.join("README.md")),
        },
        keep_theirs: write_card,
    });

    let mut sizes = Vec::new();
    for file in &uploads {
        sizes.push((file.name.clone(), file.content.size()?));
    }
    let pushed = match args.yes {
        true => Some(Hub::from_env()?.push(&repo, &uploads, args.public)?),
        false => None,
    };
    if let Some(p) = &pushed {
        sizes.retain(|(name, _)| p.files.contains(name));
    }
    let total: u64 = sizes.iter().map(|(_, size)| size).sum();
    let not_sent: Vec<&String> = all
        .keys()
        .filter(|name| !sizes.iter().any(|(sent, _)| sent == *name))
        .collect();
    let access = match pushed.as_ref().map_or(!args.public, |p| p.private) {
        true => "private",
        false => "public",
    };
    if json {
        return print_json(&json!({
            "repo_id": repo.repo_id(), "access": access, "dry_run": pushed.is_none(),
            "commit": pushed.map(|p| p.commit), "total_bytes": total, "has_schema": schema.is_some(),
            "files": sizes.iter().map(|(name, size)| json!({"name": name, "size": size,
                "local_paths_removed": hidden.contains(name)})).collect::<Vec<_>>(),
            "not_sent": not_sent,
        }));
    }
    println!(
        "{} {} files, {}, to {repo} ({access}{}):",
        if pushed.is_some() {
            "Sent"
        } else {
            "Would send"
        },
        sizes.len(),
        HumanBytes(total),
        if pushed.is_some() {
            ""
        } else {
            ", created if it does not exist"
        }
    );
    for (name, size) in &sizes {
        let note = match name.as_str() {
            "README.md" if write_card && pushed.is_none() => {
                "  (written by lemmata, unless the repo has one)"
            }
            _ if hidden.contains(name) => "  (local paths removed)",
            _ => "",
        };
        println!("  {:>12}  {name}{note}", HumanBytes(*size).to_string());
    }
    for name in not_sent {
        println!("      not sent  {name}");
    }
    let color = ColorMode::for_stdout();
    if schema.is_none() {
        println!(
            "{}",
            term::warn(
                "The model answers only the questions that it was trained on, and others do not have them. Pass the schema file of the run with --schema.",
                color
            )
        );
    }
    match pushed {
        Some(p) => println!(
            "{}",
            term::pass(
                &format!("{repo} is at commit {} ({access})", p.commit),
                color
            )
        ),
        None => println!("Nothing was sent. Run it again with --yes to publish."),
    }
    Ok(())
}

/// The files of a model, ready to send. The JSON files that name a local path are sent without it:
/// the name of a home directory is private, and nobody else has that path. Also returns their names.
fn without_local_paths(
    dir: &Path,
    files: &[PlanFile],
    manifest: &TrainingManifest,
) -> Result<(Vec<Upload>, HashSet<String>)> {
    let mut uploads = Vec::new();
    let mut hidden = HashSet::new();
    let mut calibration = None;
    // Sorted by name, so the calibration comes before the manifest, which records its SHA-256.
    for PlanFile { name, .. } in files {
        let path = dir.join(name);
        // The text in these is the vocabulary.
        let is_vocabulary = name.ends_with("tokenizer.json") || name == "vocab.json";
        let mut content = Content::File(path.clone());
        if name.ends_with(".json") && !is_vocabulary && !name.ends_with(".index.json") {
            let raw = std::fs::read(&path)?;
            let mut doc: Value = serde_json::from_slice(&raw)
                .with_context(|| format!("{} is not valid JSON", path.display()))?;
            let mut changed = hide_paths(&mut doc, &manifest.base_model.repo_id);
            if name == "training_manifest.json"
                && let Some(sha256) = calibration.take()
                && manifest.artifacts.calibration_sha256.is_some()
            {
                doc["artifacts"]["calibration_sha256"] = Value::String(sha256);
                changed = true;
            }
            if changed {
                let bytes = serde_json::to_vec_pretty(&doc)?;
                if name == CALIBRATION {
                    calibration = Some(sha256_hex(&bytes));
                }
                hidden.insert(name.clone());
                content = Content::Bytes(bytes);
            }
        }
        uploads.push(Upload {
            name: name.clone(),
            content,
            keep_theirs: false,
        });
    }
    Ok((uploads, hidden))
}

/// Take the local paths out of `value`: a field that names the base model gets `base`, and other
/// paths keep their last name. Returns whether there were any. Questions and labels stay as they
/// are: the model answers with them, and one can look like a path.
fn hide_paths(value: &mut Value, base: &str) -> bool {
    match value {
        Value::String(text) => match cut_paths(text) {
            Some(cut) => {
                *text = cut;
                true
            }
            None => false,
        },
        Value::Array(items) => items
            .iter_mut()
            .fold(false, |found, item| hide_paths(item, base) | found),
        Value::Object(map) => map.iter_mut().fold(false, |found, (key, item)| {
            found
                | match key.as_str() {
                    "schema" | "questions" | "id2label" | "label2id" => false,
                    "_name_or_path" | "name_or_path" | "base_model_name_or_path"
                        if item.as_str().is_some_and(|text| cut_paths(text).is_some()) =>
                    {
                        *item = base.into();
                        true
                    }
                    _ => hide_paths(item, base),
                }
        }),
        _ => false,
    }
}

/// `text` with every absolute path cut to its last name, or `None` when it has none:
/// `python3 /home/me/clean.py` becomes `python3 clean.py`.
fn cut_paths(text: &str) -> Option<String> {
    let mut out = String::new();
    let mut rest = text;
    let mut found = false;
    while let Some(c) = rest.chars().next() {
        let word = match out.ends_with(|b: char| b.is_alphanumeric() || "/\\._-~:".contains(b)) {
            true => "",
            false => rest
                .split(|c: char| c.is_whitespace() || "\"'`,;|<>()[]{}".contains(c))
                .next()
                .unwrap_or_default(),
        };
        if is_local_path(word) {
            let name = word.trim_end_matches(['/', '\\']);
            out.push_str(name.rsplit(['/', '\\']).next().unwrap_or_default());
            rest = &rest[word.len()..];
            found = true;
        } else {
            out.push(c);
            rest = &rest[c.len_utf8()..];
        }
    }
    found.then_some(out)
}

/// `/a/b`, `~/a`, `file:///a`, `C:\a`, or `\\server\a`. Not `/` alone, or `/a`.
fn is_local_path(word: &str) -> bool {
    let bytes = word.as_bytes();
    let has_drive = bytes.len() > 3 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
    word.starts_with("~/")
        || word.starts_with("file://")
        || word.starts_with("\\\\")
        || has_drive && matches!(bytes[2], b'\\' | b'/')
        || word
            .strip_prefix('/')
            .is_some_and(|rest| rest.trim_end_matches('/').contains('/'))
}

/// A README.md for the Hub: what the model is, what it answers, and how to use it.
fn model_card(
    repo: &HfRepo,
    m: &TrainingManifest,
    files: &[PlanFile],
    questions: &BTreeMap<String, Entry>,
) -> String {
    let has = |name: &str| files.iter().any(|f| f.name == name);
    let base = &m.base_model;
    let mut card = "---\n".to_string();
    if matches!(HfRepo::parse(&format!("hf:{}", base.repo_id)), Ok(Some(_))) {
        card += &format!("base_model: {}\n", base.repo_id);
    }
    if has("adapter_config.json") {
        card += "library_name: peft\n";
    }
    card += "pipeline_tag: text-classification\ntags:\n- lemmata\n---\n\n";
    card += &format!(
        "# {}\n\nA text classifier that [lemmata](https://github.com/arvarik/lemmata) fine-tuned.\n\n",
        repo.repo
    );
    let commit = base.hf_revision.as_ref();
    let commit = commit.map_or_else(String::new, |c| format!(" at commit `{c}`"));
    card += &format!("- Base model: `{}`{commit}\n", base.repo_id);
    card += &format!("- Method: {}\n", m.method.mode);
    card += &format!("- Training rows: {}\n", m.dataset_provenance.train.rows);

    let cell = |text: &str| text.replace('|', "\\|").replace(['\n', '\r'], " ");
    if !m.schema.questions.is_empty() {
        card += "\n## Questions\n\n| Question | Type | Options |\n|---|---|---|\n";
        // The manifest has the type of each question, and how many options it has.
        for (id, known) in &m.schema.questions {
            let kind = known["type"].as_str().unwrap_or("-");
            let options = match questions.get(id) {
                Some(Entry::Plain(question)) => question.render_options().join("; "),
                // Their number is that of the outputs of their heads.
                _ if is_primitive(known) => "-".to_string(),
                _ => known["num_options"].to_string(),
            };
            card += &format!("| {} | {kind} | {} |\n", cell(id), cell(&options));
        }
    }
    let metric = |stage: &str, name: &str| m.results.get(stage)?[name].as_f64();
    // `nll` in the manifest is the training loss, with its smoothing and weights.
    let rows: Vec<(&str, f64, f64)> = [
        ("accuracy", "accuracy"),
        ("macro_f1", "macro_f1"),
        ("nll", "true_nll"),
        ("ece", "ece"),
    ]
    .into_iter()
    .filter_map(|(n, key)| {
        Some((
            n,
            metric("val_pre_train", key)?,
            metric("val_best_raw", key)?,
        ))
    })
    .collect();
    if !rows.is_empty() {
        card += "\n## Validation split, before temperature scaling\n\n| Metric | Base | Fine-tuned |\n|---|---|---|\n";
        for (name, before, after) in rows {
            card += &format!("| {name} | {before:.4} | {after:.4} |\n");
        }
    }
    let model = match has("adapter_config.json") || has("lemmata_head_config.json") {
        true => "--adapter FOLDER".to_string(),
        false => format!("-c {repo}"),
    };
    card += &format!(
        "\n## Use\n\n`models download` prints the FOLDER of the model.\n\n```\nlemmata models download {repo}\nlemmata classify \"Some text\" --schema FOLDER/schema.json {model}\n```\n"
    );
    if questions.is_empty() {
        card += &format!(
            "\nThis repo does not have `schema.json`. The model answers only the questions that it was trained on, so ask its author for that file (schema SHA-256 `{}`).\n",
            m.schema.schema_sha256
        );
    }
    card
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_list_has_every_built_in_checkpoint_under_the_name_that_c_takes() {
        assert_eq!(
            BUILT_IN.map(|(_, ckpt, ..)| ckpt).to_vec(),
            Checkpoint::downloadable_checkpoints().to_vec()
        );
        for (name, ckpt, ..) in BUILT_IN {
            assert_eq!(Checkpoint::from_str(name), Ok(ckpt));
        }
    }

    #[test]
    fn local_paths_lose_their_folders_and_other_text_stays() {
        for (text, cut) in [
            ("/home/me/models/laya", "laya"),
            ("/home/me/run/", "run"),
            (
                "python3 /home/me/clean.py --keep",
                "python3 clean.py --keep",
            ),
            ("clean --map=~/me/map.json", "clean --map=map.json"),
            ("sh -c '/a/b.sh; /c/d.sh'", "sh -c 'b.sh; d.sh'"),
            ("file:///srv/me/base", "base"),
            (r"C:\Users\me\base", "base"),
            (r"\\server\me\base", "base"),
        ] {
            assert_eq!(cut_paths(text).as_deref(), Some(cut), "{text}");
        }
        for text in [
            "",
            "/",
            "//",
            "/refund",
            "/refund/",
            "and/or",
            "org/model",
            "hf:org/model",
            "https://hub.example/org/model",
            "runs/ft/artifacts",
            "./runs/ft/artifacts",
            "../runs/ft",
            "10:30 / 11:00",
        ] {
            assert_eq!(cut_paths(text), None, "{text}");
        }
    }

    #[test]
    fn questions_keep_their_text_and_names_become_the_base_repo() {
        let mut doc = json!({
            "base_model_name_or_path": "/home/me/laya", "auto_mapping": {"x": ["/home/me/y.py", 1]},
            "schema": {"questions": {"q": {"criteria": {"/billing/refund": null}}}}});
        assert!(hide_paths(&mut doc, "org/base"));
        assert_eq!(
            doc,
            json!({"base_model_name_or_path": "org/base", "auto_mapping": {"x": ["y.py", 1]},
                "schema": {"questions": {"q": {"criteria": {"/billing/refund": null}}}}})
        );
        assert!(!hide_paths(&mut doc, "org/base"));
    }

    #[test]
    fn data_and_journals_are_known_by_name() {
        for name in [
            "data/train.jsonl",
            "train.json",
            "ledger.jsonl",
            "r1.answers.jsonl",
            "rows.csv",
            "rows.CSV.GZ",
            "train.log",
        ] {
            assert!(may_hold_data(name), "{name}");
        }
        for name in [
            "metrics_history.jsonl",
            "events.jsonl",
            "training_manifest.json",
            "trained_inputs.sha256.bin",
            "adapter_model.safetensors",
            "vocab.txt",
        ] {
            assert!(!may_hold_data(name), "{name}");
        }
    }
}
