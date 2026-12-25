//! Built-in System One HTTP server (`lemmata serve`).
//!
//! Serves `POST /v1/systemone`, `GET /healthz`, and an offline interactive `/` try-it page on
//! top of pure `std::net::TcpListener` + `httparse` with zero async runtime.

pub mod html;
pub mod http;

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::io::ErrorKind;
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail, ensure};
use hmac::{Hmac, KeyInit, Mac};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::datasource::DataItem;
use crate::engine::classifier::LayaClassifier;
use crate::engine::probe::{Probe, probe_labels};
use crate::model::{Checkpoint, Question, QuestionType, estimate_tokens, native};

use self::html::{ServePageInfo, render_serve_page, serve_csp};
use self::http::{ConcurrencyLimiter, Response, handle_connection, reject_busy};

/// Maximum questions accepted in a single `POST /v1/systemone` request.
const MAX_QUESTIONS_PER_REQUEST: usize = 64;
/// Maximum candidate options accepted per question in a single request.
const MAX_OPTIONS_PER_QUESTION: usize = 256;
/// Maximum byte length of a per-question `hypothesis_template` (prevents expansion memory DoS).
const MAX_HYPOTHESIS_TEMPLATE_BYTES: usize = 1024;
/// Maximum placeholder substitutions allowed in a `hypothesis_template`.
const MAX_TEMPLATE_PLACEHOLDERS: usize = 4;

/// Constant-time API key verifier backed by per-process salted HMAC-SHA256.
///
/// The plaintext secret is discarded during construction; `Debug` always prints `[redacted]`.
#[derive(Clone)]
pub struct ApiKey {
    salt: [u8; 32],
    expected_tag: [u8; 32],
}

impl ApiKey {
    /// Creates a verifier for `secret`. Fails if `secret` is empty or contains HTTP control bytes.
    pub fn new(secret: &str) -> Result<Self> {
        let trimmed = secret.trim();
        ensure!(
            !trimmed.is_empty(),
            "API key must not be empty or whitespace"
        );
        ensure!(
            !trimmed
                .bytes()
                .any(|b| b.is_ascii_control() || b == b' ' || b == b'\t'),
            "API key contains whitespace or control characters"
        );
        let salt = process_salt(trimmed);
        let expected_tag = compute_tag(&salt, trimmed.as_bytes());
        Ok(Self { salt, expected_tag })
    }

    /// Verifies `candidate` in constant time without leaking key bytes or key length.
    pub fn verify(&self, candidate: &str) -> bool {
        let mut mac =
            Hmac::<Sha256>::new_from_slice(&self.salt).expect("HMAC takes any key length");
        mac.update(candidate.as_bytes());
        mac.verify_slice(&self.expected_tag).is_ok()
    }
}

impl fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ApiKey([redacted])")
    }
}

fn process_salt(secret: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    hasher.update(nanos.to_le_bytes());
    hasher.update(std::process::id().to_le_bytes());
    hasher.update((secret.as_ptr() as usize).to_le_bytes());
    // Mix OS randomness when available.
    #[cfg(unix)]
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        use std::io::Read as _;
        let mut rnd = [0u8; 32];
        if f.read_exact(&mut rnd).is_ok() {
            hasher.update(rnd);
        }
    }
    hasher.finalize().into()
}

fn compute_tag(salt: &[u8; 32], value: &[u8]) -> [u8; 32] {
    let mut mac = Hmac::<Sha256>::new_from_slice(salt).expect("HMAC takes any key length");
    mac.update(value);
    mac.finalize().into_bytes().into()
}

/// Validates that `--api-key-env` looks like an environment variable name rather than a secret.
pub fn validate_env_var_name(name: &str) -> Result<()> {
    let valid = !name.is_empty()
        && name.len() <= 128
        && name
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
    ensure!(
        valid,
        "--api-key-env expects an environment variable NAME (e.g. LEMMATA_SERVE_API_KEY), not a secret value. Never pass API keys on the command line."
    );
    Ok(())
}

/// Resolves `--bind` or (`--host`, `--port`) into a concrete [`SocketAddr`].
pub fn resolve_bind_addr(bind: Option<&str>, host: &str, port: u16) -> Result<SocketAddr> {
    if let Some(raw) = bind {
        let raw = raw.trim();
        if let Ok(addr) = raw.parse::<SocketAddr>() {
            return Ok(addr);
        }
        if let Some(p) = raw
            .strip_prefix("localhost:")
            .or_else(|| raw.strip_prefix("LOCALHOST:"))
            && let Ok(parsed_port) = p.parse::<u16>()
        {
            return Ok(SocketAddr::from(([127, 0, 0, 1], parsed_port)));
        }
        let mut addrs = raw.to_socket_addrs().with_context(|| {
            format!("Invalid --bind address '{raw}'. Use HOST:PORT (for example 127.0.0.1:8080)")
        })?;
        return addrs
            .next()
            .with_context(|| format!("Could not resolve --bind address '{raw}'"));
    }

    let host = host.trim();
    if host.eq_ignore_ascii_case("localhost") {
        return Ok(SocketAddr::from(([127, 0, 0, 1], port)));
    }
    let stripped = host.trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = stripped.parse::<IpAddr>() {
        return Ok(SocketAddr::new(ip, port));
    }
    let mut addrs = (host, port)
        .to_socket_addrs()
        .with_context(|| format!("Invalid --host '{host}'"))?;
    addrs
        .next()
        .with_context(|| format!("Could not resolve --host '{host}'"))
}

/// Refuses non-loopback binds unless an API key is configured via environment variable.
pub fn ensure_non_loopback_has_key(
    addr: SocketAddr,
    api_key: Option<&ApiKey>,
    env_name: &str,
) -> Result<()> {
    if !addr.ip().is_loopback() && api_key.is_none() {
        bail!(
            "Refusing to bind non-loopback address {addr} without an API key. \
             Set {env_name}=<secret> in the environment, or bind a loopback address such as 127.0.0.1."
        );
    }
    Ok(())
}

/// Configuration for [`ModelServer`].
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub bind: SocketAddr,
    pub model_id: String,
    pub display_model: String,
    pub eval_model_arg: String,
    pub api_key_env: String,
    pub api_key: Option<ApiKey>,
    pub allow_hosts: Vec<String>,
    pub max_concurrency: usize,
    pub max_body_bytes: usize,
    pub timeout: Duration,
    pub default_questions: BTreeMap<String, Question>,
    pub schema_path: Option<PathBuf>,
    pub schema_sha256: Option<String>,
    pub custom_labels: bool,
    pub default_labels: String,
    pub default_instruction: String,
}

pub(crate) struct ServerState {
    pub(crate) config: ServerConfig,
    pub(crate) local_addr: SocketAddr,
    pub(crate) classifier: LayaClassifier,
    /// Serializes GPU kernel submissions when running on Metal or CUDA; unused on CPU/mock.
    pub(crate) gpu_lock: Mutex<()>,
    pub(crate) index_html: String,
    pub(crate) index_csp: String,
}

/// A bound System One HTTP server ready to accept connections.
pub struct ModelServer {
    listener: TcpListener,
    local_addr: SocketAddr,
    state: Arc<ServerState>,
}

/// Background server handle returned by [`ModelServer::spawn`] (for tests and embedding).
pub struct ServerHandle {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl ServerHandle {
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    pub fn shutdown(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        // Wake the blocking `accept()` call immediately.
        let _ = TcpStream::connect(self.addr);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl ModelServer {
    /// Validates security settings, pre-warms native weights, binds the TCP socket, and builds
    /// the static offline `/` page with its exact CSP digest.
    pub fn bind(config: ServerConfig, classifier: LayaClassifier) -> Result<Self> {
        ensure!(
            !classifier.config().asks_server(),
            "lemmata serve serves a local model, not another HTTP server. Pass a local checkpoint, hf: model, or directory."
        );
        validate_env_var_name(&config.api_key_env)?;
        ensure_non_loopback_has_key(config.bind, config.api_key.as_ref(), &config.api_key_env)?;
        ensure!(
            !config.default_questions.is_empty(),
            "lemmata serve requires at least one default question"
        );

        // Pre-warm native weights and verify any probe fingerprints once at startup so missing or
        // mismatched artifacts fail immediately and are never re-hashed from disk per request.
        prewarm_model(&classifier)?;
        verify_startup_probes(&classifier)?;

        let listener = TcpListener::bind(config.bind)
            .with_context(|| format!("Failed to bind {}", config.bind))?;
        let local_addr = listener.local_addr()?;

        let page_info = ServePageInfo {
            display_model: config.display_model.clone(),
            model_id: config.model_id.clone(),
            eval_model_arg: config.eval_model_arg.clone(),
            bind_display: local_addr.to_string(),
            is_loopback: local_addr.ip().is_loopback(),
            auth_required: config.api_key.is_some(),
            api_key_env: config.api_key_env.clone(),
            max_body_bytes: config.max_body_bytes,
            max_concurrency: config.max_concurrency,
            timeout_secs: config.timeout.as_secs(),
            questions: config.default_questions.clone(),
            schema_path: config.schema_path.as_ref().map(|p| p.display().to_string()),
            schema_sha256: config.schema_sha256.clone(),
            custom_labels: config.custom_labels,
            default_labels: config.default_labels.clone(),
            default_instruction: config.default_instruction.clone(),
        };
        let index_html = render_serve_page(&page_info);
        let index_csp = serve_csp();

        let state = Arc::new(ServerState {
            config,
            local_addr,
            classifier,
            gpu_lock: Mutex::new(()),
            index_html,
            index_csp,
        });

        Ok(Self {
            listener,
            local_addr,
            state,
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn index_html(&self) -> &str {
        &self.state.index_html
    }

    pub fn index_csp(&self) -> &str {
        &self.state.index_csp
    }

    /// Runs the accept loop until `shutdown` becomes `true`.
    pub fn serve_until(self, shutdown: Arc<AtomicBool>) -> Result<()> {
        // Non-blocking accept with a short poll lets SIGTERM/SIGINT shut down promptly when idle
        // even if the OS delivers the signal to a worker thread instead of the accept thread.
        self.listener
            .set_nonblocking(true)
            .context("Failed to put listener in non-blocking mode")?;
        let limiter = ConcurrencyLimiter::new(self.state.config.max_concurrency);
        loop {
            if shutdown.load(Ordering::Acquire) {
                break;
            }
            match self.listener.accept() {
                Ok((stream, _peer)) => {
                    if shutdown.load(Ordering::Acquire) {
                        drop(stream);
                        break;
                    }
                    // Accepted streams on BSD/macOS inherit O_NONBLOCK from the listener.
                    let _ = stream.set_nonblocking(false);
                    let Some(permit) = limiter.try_acquire() else {
                        reject_busy(stream);
                        continue;
                    };
                    let state = Arc::clone(&self.state);
                    let spawn_res = std::thread::Builder::new()
                        .name("lemmata-serve-worker".into())
                        .spawn(move || {
                            let _permit = permit;
                            handle_connection(stream, &state);
                        });
                    if spawn_res.is_err() {
                        // Permit drops immediately if OS thread creation fails.
                        eprintln!("[serve] failed to spawn worker thread");
                    }
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(50));
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => {
                    if shutdown.load(Ordering::Acquire) {
                        break;
                    }
                }
                Err(_) => {
                    if shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
        }
        Ok(())
    }

    /// Spawns the server on a background thread and returns a [`ServerHandle`].
    pub fn spawn(self) -> ServerHandle {
        let addr = self.local_addr;
        let shutdown = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&shutdown);
        let join = std::thread::spawn(move || {
            let _ = self.serve_until(flag);
        });
        ServerHandle {
            addr,
            shutdown,
            join: Some(join),
        }
    }
}

fn prewarm_model(classifier: &LayaClassifier) -> Result<()> {
    let cfg = classifier.config();
    if cfg.ensemble.is_some() || cfg.worker.is_some() {
        return Ok(());
    }
    let ckpt = if cfg.checkpoint == Checkpoint::AutoRoute {
        Checkpoint::English
    } else {
        cfg.checkpoint
    };
    let dir = weights_dir(cfg, ckpt);
    let adir = adapter_dir(cfg, ckpt);
    if native::uses_native(ckpt, &dir) {
        native::shared_with_adapter(ckpt, &dir, adir)?;
    }
    Ok(())
}

/// Validates every configured probe's model fingerprint once at server startup so per-request
/// inference never re-hashes weights or adapters from disk.
fn verify_startup_probes(classifier: &LayaClassifier) -> Result<()> {
    let cfg = classifier.config();
    let Some(ref bundle) = cfg.probe else {
        return Ok(());
    };
    let spec = cfg.model_spec();
    let mut checked = HashSet::new();
    for probe in bundle.probes.values() {
        if let Some(ref expected_fp) = probe.model_fingerprint
            && checked.insert(expected_fp.clone())
        {
            let same = spec.is_recorded_as(expected_fp).with_context(|| {
                format!(
                    "Cannot verify probe '{}' against active model",
                    probe.question_id
                )
            })?;
            ensure!(
                same,
                "Probe '{}' was fitted on weights/adapter fingerprint {}, which differs from the active model ({}). Refit the probe with `lemmata probe fit`.",
                probe.question_id,
                &expected_fp[..expected_fp.len().min(12)],
                spec.display_model_id()
            );
        }
    }
    Ok(())
}

fn weights_dir(cfg: &crate::engine::ClassifierConfig, ckpt: Checkpoint) -> PathBuf {
    match &cfg.local_weights_path {
        Some(path) if ckpt == cfg.checkpoint => path
            .parent()
            .map(std::path::Path::to_path_buf)
            .unwrap_or_else(|| ckpt.local_dir()),
        _ => ckpt.local_dir(),
    }
}

fn adapter_dir(
    cfg: &crate::engine::ClassifierConfig,
    ckpt: Checkpoint,
) -> Option<&std::path::Path> {
    cfg.adapter_path
        .as_deref()
        .filter(|_| ckpt == cfg.checkpoint)
}

// ============================================================================
// System One wire protocol (`POST /v1/systemone`)
// ============================================================================

#[derive(Deserialize)]
struct SystemOneRequest {
    #[serde(default)]
    #[allow(dead_code)]
    model: Option<String>,
    state: Option<Value>,
    #[serde(default)]
    questions: Option<BTreeMap<String, Question>>,
}

#[derive(Serialize)]
struct SystemOneReply {
    model: String,
    latency_ms: f64,
    answers: BTreeMap<String, SystemOneAnswer>,
    usage: SystemOneUsage,
}

#[derive(Serialize)]
struct SystemOneUsage {
    input_tokens: usize,
    truncated: bool,
    state_tokens_dropped: usize,
}

#[derive(Serialize)]
struct SystemOneAnswer {
    #[serde(rename = "type")]
    qtype: QuestionType,
    #[serde(skip_serializing_if = "Option::is_none")]
    choice: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    noul: Option<f64>,
    probabilities: Map<String, Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    abstain: Option<bool>,
}

pub(crate) fn handle_systemone(
    body: &[u8],
    state: &ServerState,
) -> (Response, Option<usize>, Option<&'static str>) {
    let req: SystemOneRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(_) => {
            return (
                Response::json(400, json!({"error": "invalid JSON request body"})),
                None,
                Some("bad_json"),
            );
        }
    };

    let Some(state_val) = req.state else {
        return (
            Response::json(400, json!({"error": "missing required `state` field"})),
            None,
            Some("missing_state"),
        );
    };
    if !state_val.is_string() && !state_val.is_object() {
        return (
            Response::json(
                400,
                json!({"error": "`state` must be a JSON string or object"}),
            ),
            None,
            Some("invalid_state"),
        );
    }

    let questions = match req.questions {
        Some(qs) => qs,
        None => state.config.default_questions.clone(),
    };

    if let Err(msg) = validate_questions(&questions) {
        return (
            Response::json(400, json!({"error": msg})),
            Some(questions.len()),
            Some("invalid_questions"),
        );
    }

    let q_count = questions.len();
    let started = Instant::now();
    let scored = {
        let _gpu_guard = if native::runs_on_gpu() {
            Some(
                state
                    .gpu_lock
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()),
            )
        } else {
            None
        };
        score_questions(&state.classifier, &state_val, &questions)
    };

    let (answers, input_tokens) = match scored {
        Ok(res) => res,
        Err(err) => {
            // Direct classifiers and schema-locked probe bundles only have heads for their
            // trained schema, so answer RemoteClient's fixed startup connection probe cleanly.
            let state_text = DataItem::state_to_text(&state_val);
            if is_connection_probe(&state_text, &questions) {
                let mut probs = Map::new();
                probs.insert("false".into(), json!(0.0));
                probs.insert("true".into(), json!(1.0));
                let mut ans = BTreeMap::new();
                ans.insert(
                    "check".into(),
                    SystemOneAnswer {
                        qtype: QuestionType::Noul,
                        choice: None,
                        score: None,
                        noul: Some(1.0),
                        probabilities: probs,
                        abstain: None,
                    },
                );
                (ans, 0)
            } else {
                let msg = format!("{err:#}");
                let is_client_err = msg.contains("direct classifier has no head")
                    || msg.contains("direct-classifier head")
                    || msg.contains("has the same options")
                    || msg.contains("do not match the schema")
                    || msg.contains("must specify at least")
                    || msg.contains("requires at least");
                let (status, reason, safe_msg) = if is_client_err {
                    (
                        400,
                        "schema_mismatch",
                        "requested question does not match the loaded model schema",
                    )
                } else {
                    (500, "inference_error", "model inference failed")
                };
                return (
                    Response::json(status, json!({"error": safe_msg})),
                    Some(q_count),
                    Some(reason),
                );
            }
        }
    };

    let latency_ms = (started.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
    let reply = SystemOneReply {
        model: state.config.model_id.clone(),
        latency_ms,
        answers,
        usage: SystemOneUsage {
            input_tokens,
            truncated: false,
            state_tokens_dropped: 0,
        },
    };
    let val = serde_json::to_value(reply).unwrap_or_else(|_| json!({}));
    (Response::json(200, val), Some(q_count), None)
}

fn is_connection_probe(state_text: &str, questions: &BTreeMap<String, Question>) -> bool {
    state_text == "lemmata connection check"
        && questions.len() == 1
        && questions.get("check").is_some_and(|q| {
            q.qtype == QuestionType::Noul && q.instructions == "Is this text a connection check?"
        })
}

fn validate_questions(questions: &BTreeMap<String, Question>) -> Result<(), String> {
    if questions.is_empty() {
        return Err("`questions` must contain at least one question".to_string());
    }
    if questions.len() > MAX_QUESTIONS_PER_REQUEST {
        return Err(format!(
            "`questions` has {} entries (maximum is {MAX_QUESTIONS_PER_REQUEST})",
            questions.len()
        ));
    }
    for (qid, q) in questions {
        if qid.trim().is_empty() || qid.len() > 200 {
            return Err("question id must be 1..=200 non-whitespace characters".to_string());
        }
        q.validate(qid, usize::MAX)?;
        if let Some(ref tpl) = q.hypothesis_template {
            if tpl.len() > MAX_HYPOTHESIS_TEMPLATE_BYTES {
                return Err(format!(
                    "question '{qid}' hypothesis_template exceeds {MAX_HYPOTHESIS_TEMPLATE_BYTES} bytes"
                ));
            }
            let placeholders = tpl.matches("{label}").count()
                + tpl.matches("{description}").count()
                + tpl.matches("{}").count();
            if placeholders > MAX_TEMPLATE_PLACEHOLDERS {
                return Err(format!(
                    "question '{qid}' hypothesis_template has {placeholders} placeholders (maximum is {MAX_TEMPLATE_PLACEHOLDERS})"
                ));
            }
        }
        let labels = probe_labels(q);
        if labels.len() > MAX_OPTIONS_PER_QUESTION {
            return Err(format!(
                "question '{qid}' has {} options (maximum is {MAX_OPTIONS_PER_QUESTION})",
                labels.len()
            ));
        }
        if q.qtype == QuestionType::Choice {
            let mut seen = HashSet::with_capacity(labels.len());
            for lbl in &labels {
                if lbl.trim().is_empty() {
                    return Err(format!("question '{qid}' has an empty option label"));
                }
                if !seen.insert(lbl.as_str()) {
                    return Err(format!(
                        "question '{qid}' has duplicate option label '{lbl}'"
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Scores every question with full `f64` probability precision matching local [`LayaClassifier`].
fn score_questions(
    classifier: &LayaClassifier,
    state_val: &Value,
    questions: &BTreeMap<String, Question>,
) -> Result<(BTreeMap<String, SystemOneAnswer>, usize)> {
    let cfg = classifier.config();
    let state_text = DataItem::state_to_text(state_val);

    // Fast exact path for native models (built-in, hf:, merged fine-tune, --adapter, direct
    // classifier, and --probe): computes unrounded f64 softmax directly from raw model logits.
    if cfg.ensemble.is_none() && cfg.worker.is_none() && cfg.remote.is_none() {
        let (active_ckpt, _) = classifier.resolve_checkpoint_for_questions(&state_text, questions);
        let dir = weights_dir(cfg, active_ckpt);
        if native::uses_native(active_ckpt, &dir) {
            return score_native_exact(classifier, &state_text, active_ckpt, &dir, questions);
        }
    }

    // Mock backend, worker, or ensemble path via `LayaClassifier::classify`.
    let result = classifier.classify(state_val, questions)?;
    let (active_ckpt, _) = classifier.resolve_checkpoint_for_questions(&state_text, questions);
    let can_use_unrounded_mock = cfg.ensemble.is_none()
        && cfg.worker.is_none()
        && cfg.probe.is_none()
        && estimate_tokens(&state_text) <= active_ckpt.context_window();

    let mut answers = BTreeMap::new();
    for (qid, q) in questions {
        let dec = result
            .answers
            .get(qid)
            .ok_or_else(|| anyhow!("missing answer for question '{qid}'"))?;
        let labels = probe_labels(q);
        let options = q.render_options();
        let k = options.len().max(2);

        let probs = if can_use_unrounded_mock {
            let logits = classifier.compute_option_logits_for_checkpoint(
                &state_text,
                q,
                &options,
                active_ckpt,
            )?;
            let temp = effective_temperature(classifier, active_ckpt, q, k, None);
            softmax_full(&logits, temp)
        } else if let Some(ref logits) = dec.logits {
            let probe = cfg.probe.as_ref().and_then(|b| b.probes.get(qid));
            let temp = effective_temperature(classifier, active_ckpt, q, k, probe);
            softmax_full(logits, temp)
        } else {
            // Worker / ensemble: extract probabilities in label order and normalize to sum 1.0.
            let raw: Vec<f64> = labels
                .iter()
                .map(|l| dec.probabilities.get(l).copied().unwrap_or(0.0).max(0.0))
                .collect();
            normalize_probs(&raw)
        };

        let explicit_abstain = if cfg.worker.is_some()
            || cfg.ensemble.is_some()
            || (q.allow_abstain && q.qtype == QuestionType::Choice)
        {
            dec.abstained
        } else {
            None
        };
        let sys_ans =
            build_systemone_answer(q, &labels, &probs, &cfg.cost_weights, qid, explicit_abstain);
        answers.insert(qid.clone(), sys_ans);
    }
    Ok((answers, result.input_tokens))
}

fn score_native_exact(
    classifier: &LayaClassifier,
    state_text: &str,
    active_ckpt: Checkpoint,
    dir: &std::path::Path,
    questions: &BTreeMap<String, Question>,
) -> Result<(BTreeMap<String, SystemOneAnswer>, usize)> {
    let cfg = classifier.config();
    let adir = adapter_dir(cfg, active_ckpt);
    let model = native::shared_with_adapter(active_ckpt, dir, adir)?;

    let ids: Vec<&str> = questions.keys().map(String::as_str).collect();
    let qs: Vec<&Question> = questions.values().collect();
    let options_list: Vec<Vec<String>> = qs.iter().map(|q| q.render_options()).collect();
    let probe_for = |qid: &str| cfg.probe.as_ref().and_then(|b| b.probes.get(qid));

    let mut batch_indices = Vec::new();
    let mut reqs = Vec::new();
    for (i, (&qid, &q)) in ids.iter().zip(&qs).enumerate() {
        if probe_for(qid).is_none_or(|p| p.uses_zero_shot()) {
            batch_indices.push(i);
            reqs.push(native::ScoreRequest {
                state: state_text,
                question: q,
                question_id: Some(qid),
                options: &options_list[i],
                strategy: cfg.chunk_strategy,
                hypothesis_template: cfg.hypothesis_template.as_deref(),
                multi_label: cfg.multi_label,
            });
        }
    }

    let mut batched: Vec<Option<native::Scored>> = (0..qs.len()).map(|_| None).collect();
    if !reqs.is_empty() {
        for (idx, scored) in batch_indices.into_iter().zip(model.score_batch(&reqs)?) {
            batched[idx] = Some(scored);
        }
    }

    let mut embedding: Option<Vec<f32>> = None;
    let mut total_tokens = 0usize;
    let mut answers = BTreeMap::new();

    for (i, (&qid, &q)) in ids.iter().zip(&qs).enumerate() {
        let labels = probe_labels(q);
        let k = options_list[i].len().max(2);
        let probe = probe_for(qid);

        let scored = match (probe, batched[i].take()) {
            (Some(p), zero_shot) => {
                validate_probe(p, q, active_ckpt)?;
                let emb = match embedding.as_ref() {
                    Some(e) => e,
                    None => {
                        let e = model.embed(state_text, cfg.chunk_strategy)?;
                        embedding.insert(e)
                    }
                };
                ensure!(
                    emb.len() == p.embedding_dim(),
                    "probe expects {}-dimensional embeddings, got {}",
                    p.embedding_dim(),
                    emb.len()
                );
                let mut input_tokens = estimate_tokens(state_text);
                let zs_logits = if p.uses_zero_shot() {
                    let s = zero_shot.ok_or_else(|| anyhow!("missing zero-shot scores"))?;
                    input_tokens += s.input_tokens;
                    Some(
                        s.logits
                            .iter()
                            .map(|z| (z * 10000.0).round() / 10000.0)
                            .collect::<Vec<f64>>(),
                    )
                } else {
                    None
                };
                native::Scored {
                    logits: p.logits(emb, zs_logits.as_deref()),
                    input_tokens,
                    evidence: Vec::new(),
                }
            }
            (None, Some(s)) => s,
            (None, None) => bail!("missing native score for question '{qid}'"),
        };

        ensure!(
            scored.logits.iter().all(|z| z.is_finite()),
            "model produced non-finite logits for question '{qid}'"
        );
        total_tokens += scored.input_tokens;

        let temp = effective_temperature(classifier, active_ckpt, q, k, probe);
        let probs = softmax_full(&scored.logits, temp);
        let explicit_abstain = if q.allow_abstain && q.qtype == QuestionType::Choice {
            let best_idx = argmax(&probs);
            Some(
                labels
                    .get(best_idx)
                    .is_some_and(|l| l.eq_ignore_ascii_case("abstain")),
            )
        } else {
            None
        };
        let sys_ans =
            build_systemone_answer(q, &labels, &probs, &cfg.cost_weights, qid, explicit_abstain);
        answers.insert(qid.to_string(), sys_ans);
    }

    Ok((answers, total_tokens))
}

/// Per-request in-memory probe compatibility check (model fingerprint is verified once at
/// server startup in [`verify_startup_probes`]).
fn validate_probe(probe: &Probe, q: &Question, active_ckpt: Checkpoint) -> Result<()> {
    ensure!(
        probe.checkpoint == active_ckpt,
        "probe for '{}' was fitted on {}, not {active_ckpt}",
        probe.question_id,
        probe.checkpoint
    );
    ensure!(
        probe.qtype == q.qtype && probe.labels == probe_labels(q),
        "probe for '{}' labels/type do not match the schema",
        probe.question_id
    );
    Ok(())
}

/// Exact temperature lookup matching `LayaClassifier::finish`.
fn effective_temperature(
    classifier: &LayaClassifier,
    active_ckpt: Checkpoint,
    q: &Question,
    k: usize,
    probe: Option<&Probe>,
) -> f64 {
    if let Some(p) = probe {
        return p.temperature;
    }
    let cfg = classifier.config();
    let temp_key = classifier.get_temperature_bucket(q.qtype, k);
    let qtype_idx = match q.qtype {
        QuestionType::Choice => 0,
        QuestionType::Score => 1,
        QuestionType::Noul => 2,
    };
    let has_explicit_temp = (cfg.temperature - 1.0).abs() > 1e-6;
    let fallback_temp = if has_explicit_temp || cfg.is_custom_or_adapted() {
        cfg.temperature
    } else {
        active_ckpt.default_temperatures()[qtype_idx]
    };

    if cfg.checkpoint == Checkpoint::AutoRoute
        && active_ckpt == Checkpoint::Multilingual
        && !has_explicit_temp
    {
        active_ckpt.default_temperatures()[qtype_idx]
    } else if let Some(&bucket_temp) = cfg.temperature_by_options.get(&temp_key) {
        let is_default_bucket = cfg
            .checkpoint
            .default_temperature_by_options()
            .get(&temp_key)
            .is_some_and(|&def_t| (bucket_temp - def_t).abs() <= 1e-6);
        if has_explicit_temp && is_default_bucket {
            cfg.temperature
        } else {
            bucket_temp.clamp(
                crate::engine::calibrate::MIN_TEMPERATURE,
                crate::engine::calibrate::MAX_TEMPERATURE,
            )
        }
    } else {
        fallback_temp
    }
}

fn softmax_full(logits: &[f64], temp: f64) -> Vec<f64> {
    let t = temp.max(0.01);
    let scaled: Vec<f64> = logits.iter().map(|&z| z / t).collect();
    let max_z = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = scaled.iter().map(|&z| (z - max_z).exp()).collect();
    let sum: f64 = exps.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        exps.into_iter().map(|e| e / sum).collect()
    } else {
        let n = logits.len().max(1) as f64;
        vec![1.0 / n; logits.len()]
    }
}

fn normalize_probs(raw: &[f64]) -> Vec<f64> {
    let sum: f64 = raw.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        raw.iter().map(|&p| p / sum).collect()
    } else {
        let n = raw.len().max(1) as f64;
        vec![1.0 / n; raw.len()]
    }
}

fn argmax(values: &[f64]) -> usize {
    let mut best_i = 0;
    let mut best_v = f64::NEG_INFINITY;
    for (i, &v) in values.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

fn build_systemone_answer(
    q: &Question,
    labels: &[String],
    probs: &[f64],
    cost_weights: &BTreeMap<String, f64>,
    qid: &str,
    explicit_abstain: Option<bool>,
) -> SystemOneAnswer {
    match q.qtype {
        QuestionType::Choice => {
            let best_idx = argmax(probs);
            let choice = labels
                .get(best_idx)
                .cloned()
                .unwrap_or_else(|| "unknown".into());
            let mut map = Map::with_capacity(labels.len());
            for (lbl, &p) in labels.iter().zip(probs.iter()) {
                map.insert(lbl.clone(), json!(p));
            }
            SystemOneAnswer {
                qtype: QuestionType::Choice,
                choice: Some(choice),
                score: None,
                noul: None,
                probabilities: map,
                abstain: explicit_abstain,
            }
        }
        QuestionType::Score => {
            let mut expected = 0.0;
            let mut map = Map::with_capacity(probs.len());
            for (i, &p) in probs.iter().enumerate() {
                expected += i as f64 * p;
                map.insert(i.to_string(), json!(p));
            }
            SystemOneAnswer {
                qtype: QuestionType::Score,
                choice: None,
                score: Some(expected),
                noul: None,
                probabilities: map,
                abstain: explicit_abstain,
            }
        }
        QuestionType::Noul => {
            let raw_p_true = probs.get(1).copied().unwrap_or(0.5);
            let w_true = cost_weights
                .get("true")
                .or_else(|| cost_weights.get(qid))
                .copied()
                .unwrap_or(1.0);
            let w_false = cost_weights.get("false").copied().unwrap_or(1.0);
            let denom = (w_true * raw_p_true + w_false * (1.0 - raw_p_true)).max(1e-12);
            let p_true = (w_true * raw_p_true / denom).clamp(0.0, 1.0);
            let p_false = (1.0 - p_true).clamp(0.0, 1.0);
            let mut map = Map::with_capacity(2);
            map.insert("false".into(), json!(p_false));
            map.insert("true".into(), json!(p_true));
            SystemOneAnswer {
                qtype: QuestionType::Noul,
                choice: None,
                score: None,
                noul: Some(p_true),
                probabilities: map,
                abstain: explicit_abstain,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn api_key_verifies_in_constant_time_and_redacts_debug() {
        let key = ApiKey::new("s3cr3t-token-value").unwrap();
        assert!(key.verify("s3cr3t-token-value"));
        assert!(!key.verify("s3cr3t-token-valu"));
        assert!(!key.verify("s3cr3t-token-value!"));
        assert!(!key.verify(""));
        let dbg = format!("{key:?}");
        assert!(!dbg.contains("s3cr3t"));
        assert!(dbg.contains("redacted"));
    }

    #[test]
    fn env_var_name_validation_rejects_secret_literals() {
        assert!(validate_env_var_name("LEMMATA_SERVE_API_KEY").is_ok());
        assert!(validate_env_var_name("_MY_KEY_1").is_ok());
        assert!(validate_env_var_name("sk-12345678").is_err());
        assert!(validate_env_var_name("KEY=VAL").is_err());
        assert!(validate_env_var_name("").is_err());
        assert!(validate_env_var_name("123BAD").is_err());
    }
}
