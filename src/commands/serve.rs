//! `lemmata serve`: System One HTTP server (`POST /v1/systemone`, `GET /healthz`, `GET /`).

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use anyhow::{Context, Result, bail};

use lemmata::cli::ServeArgs;
use lemmata::engine::{LayaClassifier, compute_schema_hash};
use lemmata::server::{
    ApiKey, ModelServer, ServerConfig, ensure_non_loopback_has_key, resolve_bind_addr,
    validate_env_var_name,
};
use lemmata::{create_inline_question, load_questions_from_file};

use super::{apply_calibrated_config, chunk_strategy_arg, model_name, scoring_model, use_probe};

pub fn handle_serve(args: ServeArgs) -> Result<()> {
    validate_env_var_name(&args.api_key_env)?;
    let bind = resolve_bind_addr(args.bind.as_deref(), &args.host, args.port)?;

    // Read API key from the configured environment variable only (never from a CLI flag value).
    // Fail closed if the variable is non-UTF-8, set to empty/whitespace, or explicitly named via
    // `--api-key-env` while unset.
    let api_key = match std::env::var(&args.api_key_env) {
        Ok(val) => {
            if val.trim().is_empty() {
                bail!(
                    "{} is set but empty or whitespace. Provide a non-empty API key, or unset {} for loopback-only access.",
                    args.api_key_env,
                    args.api_key_env
                );
            }
            Some(
                ApiKey::new(&val)
                    .with_context(|| format!("Invalid API key in {}", args.api_key_env))?,
            )
        }
        Err(std::env::VarError::NotUnicode(_)) => {
            bail!(
                "{} contains non-UTF-8 bytes and cannot be used as an HTTP Bearer API key.",
                args.api_key_env
            );
        }
        Err(std::env::VarError::NotPresent) => {
            if args.api_key_env != "LEMMATA_SERVE_API_KEY" {
                bail!(
                    "--api-key-env {} was specified, but {} is not set in the environment.",
                    args.api_key_env,
                    args.api_key_env
                );
            }
            None
        }
    };
    ensure_non_loopback_has_key(bind, api_key.as_ref(), &args.api_key_env)?;

    // Refuse serving a remote URL to avoid accidental open-proxy forwarding.
    if args.ensemble.is_none()
        && lemmata::model::remote::RemoteSpec::parse(&args.checkpoint)?.is_some()
    {
        bail!(
            "lemmata serve serves a local model, not a remote URL ({}). Pass a local checkpoint, hf:<org>/<repo>, or directory.",
            args.checkpoint
        );
    }

    let (_, mut cfg) = scoring_model(
        &args.checkpoint,
        args.adapter.as_deref(),
        args.ensemble.as_deref(),
    )?;
    if cfg.asks_server() {
        bail!(
            "lemmata serve cannot serve an ensemble that calls another remote server. Use local checkpoints."
        );
    }

    let chunk_strategy = chunk_strategy_arg(&args.chunk_strategy)?;
    cfg.hypothesis_template = args.hypothesis_template.clone();
    use_probe(&mut cfg, args.probe.as_deref())?;
    if let Some(s) = chunk_strategy {
        cfg.chunk_strategy = s;
    }
    if (args.temperature - 1.0).abs() > 1e-6 {
        cfg.temperature = args.temperature;
        if args.config.is_none() {
            cfg.temperature_by_options.clear();
        }
    }
    if let Some(cfg_path) = &args.config {
        apply_calibrated_config(&mut cfg, cfg_path, (args.temperature - 1.0).abs() <= 1e-6)?;
    }

    let (default_questions, schema_sha256, custom_labels) = match &args.schema {
        Some(path) => {
            let qs = load_questions_from_file(path)?;
            let sha = compute_schema_hash(&qs);
            (qs, Some(sha), false)
        }
        None => {
            let qs = create_inline_question("choice", &args.instruction, &args.labels)?;
            (qs, None, true)
        }
    };

    let model_id = model_name(&cfg);
    let display_model = short_display_name(&args, &cfg);
    let eval_model_arg = eval_model_slug(&args, &cfg);
    let classifier = LayaClassifier::new(cfg);

    let server_cfg = ServerConfig {
        bind,
        model_id: model_id.clone(),
        display_model,
        eval_model_arg: eval_model_arg.clone(),
        api_key_env: args.api_key_env.clone(),
        api_key,
        allow_hosts: args.allow_hosts.clone(),
        max_concurrency: args.max_concurrency as usize,
        max_body_bytes: args.max_body_bytes as usize,
        timeout: Duration::from_secs(args.timeout_secs),
        default_questions,
        schema_path: args.schema.clone(),
        schema_sha256,
        custom_labels,
        default_labels: args.labels.clone(),
        default_instruction: args.instruction.clone(),
    };

    let has_auth = server_cfg.api_key.is_some();
    let server = ModelServer::bind(server_cfg, classifier)?;
    let addr = server.local_addr();
    // Install SIGINT/SIGTERM handlers before announcing readiness so an immediate
    // shutdown signal from a supervisor or test exits cleanly instead of hitting the
    // default kernel disposition.
    let shutdown = Arc::new(AtomicBool::new(false));
    let _signal_guard = signals::install(Arc::clone(&shutdown));

    eprintln!("✓ Serving {model_id} at http://{addr}");
    eprintln!(
        "  Endpoints: POST http://{addr}/v1/systemone  GET http://{addr}/healthz  GET http://{addr}/"
    );
    if has_auth {
        eprintln!(
            "  Auth:      Bearer API key required from {} (constant-time check)",
            args.api_key_env
        );
    } else {
        eprintln!("  Auth:      loopback only (no API key required on 127.0.0.1 / ::1)");
    }
    eprintln!(
        "  Limits:    max {} concurrent, {} body, {} s timeout; input texts are never logged",
        args.max_concurrency,
        lemmata::ui::html::fmt_bytes(args.max_body_bytes),
        args.timeout_secs
    );
    if !addr.ip().is_loopback() {
        eprintln!(
            "! Plain HTTP on non-loopback address {addr}. Place a TLS reverse proxy in front before exposing to an untrusted network."
        );
    }
    let schema_hint = args
        .schema
        .as_ref()
        .map(|p| format!(" --schema {}", lemmata::ui::term::shell_path(p)))
        .unwrap_or_default();
    let sample_file = if std::path::Path::new("splits/test.jsonl").exists() {
        "splits/test.jsonl"
    } else {
        "data/customer_support.jsonl"
    };
    lemmata::ui::term::eprint_next(&[
        format!(
            "curl -s 'http://{addr}/v1/systemone' -H 'Content-Type: application/json' -d '{{\"state\":{{\"text\":\"My card was charged twice on my last invoice\"}}}}'"
        ),
        format!(
            "lemmata eval -c {} --file {sample_file}{schema_hint}",
            lemmata::ui::term::shell_quote(&format!("http://{addr}|{eval_model_arg}"))
        ),
    ]);

    server.serve_until(shutdown)
}

fn short_display_name(args: &ServeArgs, cfg: &lemmata::engine::ClassifierConfig) -> String {
    if args.ensemble.is_some() {
        return "ensemble".to_string();
    }
    let base = cfg
        .checkpoint
        .repo_id()
        .rsplit('/')
        .next()
        .unwrap_or(cfg.checkpoint.repo_id());
    if args.adapter.is_some() {
        format!("{base} (adapter)")
    } else if args.probe.is_some() {
        format!("{base} (probe)")
    } else {
        base.to_string()
    }
}

fn eval_model_slug(args: &ServeArgs, cfg: &lemmata::engine::ClassifierConfig) -> String {
    // `RemoteSpec::parse` allows `[A-Za-z0-9-_./:@]` (no `+`).
    let candidate = if args.ensemble.is_some() {
        "ensemble"
    } else if args
        .checkpoint
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/' | ':' | '@'))
    {
        &args.checkpoint
    } else {
        cfg.checkpoint.short_name()
    };
    candidate.to_string()
}

#[cfg(unix)]
mod signals {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, OnceLock};

    static SHUTDOWN: OnceLock<Arc<AtomicBool>> = OnceLock::new();

    extern "C" fn on_signal(_sig: libc::c_int) {
        if let Some(flag) = SHUTDOWN.get() {
            flag.store(true, Ordering::Release);
        }
    }

    pub struct Guard {
        prev_int: libc::sigaction,
        prev_term: libc::sigaction,
    }

    pub fn install(flag: Arc<AtomicBool>) -> Guard {
        let _ = SHUTDOWN.set(flag);
        // SAFETY: `on_signal` only performs an atomic store (async-signal-safe). Using `sigaction`
        // without `SA_RESTART` ensures a blocking `accept()` returns `EINTR` immediately.
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = on_signal as *const () as usize;
            action.sa_flags = 0;
            libc::sigemptyset(&mut action.sa_mask);
            let mut prev_int: libc::sigaction = std::mem::zeroed();
            let mut prev_term: libc::sigaction = std::mem::zeroed();
            libc::sigaction(libc::SIGINT, &action, &mut prev_int);
            libc::sigaction(libc::SIGTERM, &action, &mut prev_term);
            Guard {
                prev_int,
                prev_term,
            }
        }
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            // SAFETY: restores the previous signal dispositions.
            unsafe {
                libc::sigaction(libc::SIGINT, &self.prev_int, std::ptr::null_mut());
                libc::sigaction(libc::SIGTERM, &self.prev_term, std::ptr::null_mut());
            }
        }
    }
}

#[cfg(not(unix))]
mod signals {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    pub struct Guard;

    pub fn install(_flag: Arc<AtomicBool>) -> Guard {
        Guard
    }
}
