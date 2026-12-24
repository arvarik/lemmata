//! `lemmata download`, `lemmata info`, and `lemmata inspect`.

use anyhow::{Result, bail};
use comfy_table::{Cell, Color, Table};
use std::str::FromStr;

use lemmata::cli::{DownloadArgs, InfoArgs, InspectArgs};
use lemmata::model::{Checkpoint, Downloader, HfRepo, ModelSpec, inspect_safetensors};

use super::{log_status, parse_checkpoint};

pub fn handle_download(args: DownloadArgs) -> Result<()> {
    let download_all = args.all || args.checkpoint.eq_ignore_ascii_case("all");
    if !download_all && let Some(hf) = HfRepo::parse(&args.checkpoint)? {
        let dir = if args.target_dir == std::path::Path::new("models/laya") {
            hf.local_dir()
        } else {
            args.target_dir.clone()
        };
        if args.verify_only {
            hf.verify_download(&dir)?;
            println!("✅ {hf} in {} has what lemmata reads", dir.display());
            return Ok(());
        }
        return Downloader::detect()?.download_hf(&hf, &dir, args.dry_run);
    }
    let checkpoints: Vec<Checkpoint> = if download_all {
        Checkpoint::downloadable_checkpoints().to_vec()
    } else {
        vec![parse_checkpoint(&args.checkpoint)?]
    };

    let downloader = if args.verify_only {
        Downloader::detect().unwrap_or(Downloader {
            cli: lemmata::model::HfCli::named("hf"),
        })
    } else {
        Downloader::detect()?
    };

    let resolve_target_dir = |ckpt: Checkpoint| -> std::path::PathBuf {
        if download_all && args.target_dir != std::path::Path::new("models/laya") {
            args.target_dir.join(ckpt.short_name())
        } else {
            args.target_dir.clone()
        }
    };

    if args.verify_only {
        let mut failed = Vec::new();
        for &checkpoint in &checkpoints {
            let target = resolve_target_dir(checkpoint);
            let report = downloader.verify_checkpoint(checkpoint, &target)?;
            println!(
                "🔍 Verifying checkpoint {} in {}",
                checkpoint.repo_id(),
                report.path.display()
            );
            if report.is_valid {
                println!("✅ All required checkpoint files are valid and present!");
                for (f, sz) in report.found {
                    println!("   - {}: {:.2} MB", f, sz as f64 / 1_048_576.0);
                }
            } else {
                eprintln!("❌ Missing required files in {}:", report.path.display());
                for m in &report.missing {
                    eprintln!("   - {}", m);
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
        let target = resolve_target_dir(checkpoint);
        downloader.download(checkpoint, &target, args.dry_run)?;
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
        cli: lemmata::model::HfCli::named("hf"),
    };
    let primary_ckpt = checkpoints.first().copied().unwrap_or(Checkpoint::English);
    let local_verification = verifier
        .verify_checkpoint(primary_ckpt, &args.local_dir)
        .ok();

    if args.json {
        let ckpt_json: Vec<_> = checkpoints
            .iter()
            .map(|&c| {
                let installed = verifier
                    .verify_checkpoint(c, &args.local_dir)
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
            "local_dir": args.local_dir,
            "local_valid": local_verification.as_ref().map(|r| r.is_valid).unwrap_or(false),
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    println!(
        "\n🧠 System 1 Decision Model Registry\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    );
    println!("Device: {}", lemmata::model::native::device_label());

    let mut table = Table::new();
    table.set_header(vec![
        Cell::new("Checkpoint").fg(Color::Cyan),
        Cell::new("Backbone").fg(Color::Blue),
        Cell::new("Params").fg(Color::Green),
        Cell::new("Context").fg(Color::Yellow),
        Cell::new("Local").fg(Color::Magenta),
        Cell::new("Key Strengths / Domain").fg(Color::White),
    ]);

    for ckpt in checkpoints {
        let installed = verifier
            .verify_checkpoint(ckpt, &args.local_dir)
            .map(|r| r.is_valid)
            .unwrap_or(false);
        table.add_row(vec![
            Cell::new(ckpt.repo_id()),
            Cell::new(ckpt.backbone()),
            Cell::new(ckpt.param_count()),
            Cell::new(format!("{} tok", ckpt.context_window())),
            Cell::new(if installed {
                "✅ Ready"
            } else {
                "☁️ Remote"
            }),
            Cell::new(checkpoint_domain_summary(ckpt)),
        ]);
    }

    println!(
        "{table}\n\nLocal Cache Inspection ({}):",
        local_verification
            .as_ref()
            .map(|r| r.path.display().to_string())
            .unwrap_or_else(|| args.local_dir.display().to_string())
    );
    if let Some(rep) = local_verification {
        if rep.is_valid {
            println!("   Status: Local checkpoint ready and verified ✅");
            for (f, sz) in rep.found {
                println!("     • {}: {:.2} MB", f, sz as f64 / 1_048_576.0);
            }
        } else {
            println!("   Status: Incomplete or missing files:");
            for m in rep.missing {
                println!("     • missing: {}", m);
            }
        }
    } else {
        println!(
            "   Status: Directory does not exist yet. Run `lemmata download` to fetch weights."
        );
    }
    println!();
    Ok(())
}

pub fn handle_inspect(args: InspectArgs) -> Result<()> {
    let target_path = if let Some(ckpt_str) = &args.checkpoint {
        let ckpt = parse_checkpoint(ckpt_str)?;
        ckpt.local_dir().join("model.safetensors")
    } else {
        args.file.clone()
    };
    log_status(
        args.json,
        format!(
            "🔍 Inspecting Safetensors weights: {}",
            target_path.display()
        ),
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

    let mut table = Table::new();
    table.set_header(vec![
        Cell::new("Inspection Property").fg(Color::Cyan),
        Cell::new("Observed Value").fg(Color::Green),
        Cell::new("Verification Details").fg(Color::DarkGrey),
    ]);
    table.add_row(vec![
        Cell::new("Detected Architecture"),
        Cell::new(&rep.architecture),
        Cell::new("Inferred from Safetensors weight hierarchy"),
    ]);
    table.add_row(vec![
        Cell::new("Total Tensors"),
        Cell::new(format!("{}", rep.total_tensors)),
        Cell::new("Number of distinct weight arrays"),
    ]);
    table.add_row(vec![
        Cell::new("Total Parameters"),
        Cell::new(format!(
            "{:.2}M ({} elements)",
            rep.total_parameters as f64 / 1_000_000.0,
            rep.total_parameters
        )),
        Cell::new("Exact parameter count across all tensors"),
    ]);
    table.add_row(vec![
        Cell::new("File Size"),
        Cell::new(format!(
            "{:.2} MB",
            rep.file_size_bytes as f64 / 1_048_576.0
        )),
        Cell::new(format!("Header JSON size: {} bytes", rep.header_size_bytes)),
    ]);
    table.add_row(vec![
        Cell::new("Dtype Distribution"),
        Cell::new(format!("{:?}", rep.dtypes)),
        Cell::new("Precision format (F16 / BF16 / F32)"),
    ]);
    table.add_row(vec![
        Cell::new("Classification / MLM Head"),
        Cell::new(if rep.has_classifier_head {
            "VERIFIED (✅)"
        } else {
            "BACKBONE ONLY (⚠️)"
        }),
        Cell::new(format!(
            "Laya native: {}, Act head: {}, Mask Scorer: {}",
            rep.is_laya_compatible, rep.has_act_head, rep.has_decision_scorer
        )),
    ]);

    println!("\n{table}\n\nSample Tensor Shapes:");
    for (name, shape) in rep.tensor_shapes.iter().take(8) {
        println!("  • {:<45} {:?}", name, shape);
    }
    println!(
        "  ... and {} more tensors.\n",
        rep.total_tensors.saturating_sub(8)
    );
    Ok(())
}
