//! A client for decision models behind an HTTP server that speaks System One
//! (`POST /v1/systemone`): vLLM, vLLM Semantic Router, `laya-serve`, Ollama, and hosted services.
//!
//! ```no_run
//! use lemmata::model::remote::{RemoteClient, RemoteOptions, RemoteSpec};
//! # fn main() -> anyhow::Result<()> {
//! let spec = RemoteSpec::parse("http://127.0.0.1:8000|org/model")?.expect("a URL");
//! let client = RemoteClient::connect(&spec, &RemoteOptions::default())?;
//! let questions = serde_json::from_str(
//!     r#"{"urgent": {"type": "noul", "instructions": "Is this urgent?"}}"#,
//! )?;
//! let reply = client.ask("The site is down", &questions)?;
//! println!("{}: {}", client.identity(), reply.probabilities["urgent"][1]);
//! # Ok(()) }
//! ```
//!
//! What a server sends is untrusted. A reply counts only when it is complete: an answer to every
//! question that was asked and to no other, a probability for every option and for no other, and
//! a sum of 1. Its choice and its noul must agree with the probabilities. Its score must only lie
//! between the levels, because servers define a score in different ways and lemmata computes its
//! own. Anything else is an error, never a result. Text from a server does not reach an error
//! message, except its reason for a refusal, without control characters or the API key.

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::Deserialize;
use serde::de::{Deserializer, MapAccess, Visitor};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fmt;
use std::marker::PhantomData;
use std::net::IpAddr;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use ureq::http::{HeaderValue, Response, Uri};

use super::{Question, QuestionType};
use crate::engine::dataset::sha256_hex;
use crate::engine::probe::probe_labels;

/// The only place an API key comes from.
const API_KEY: &str = "LEMMATA_REMOTE_API_KEY";
/// The largest reply read into memory. 64 questions of 255 options are below 2 MiB.
const REPLY_LIMIT: u64 = 4 << 20;
/// Requests per text. Only errors that can pass are sent again.
const ATTEMPTS: u32 = 4;
const FIRST_WAIT: Duration = Duration::from_millis(500);
const LONGEST_WAIT: Duration = Duration::from_secs(60);

/// A model on a server, as `-c` names it: `http(s)://host[:port][/path]|model[|revision]`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RemoteSpec {
    // Private, so that every spec has passed `parse`.
    url: String,
    model: String,
    revision: Option<String>,
}

impl RemoteSpec {
    /// `None` when `spec` is not a URL, so that it names a local model.
    pub fn parse(spec: &str) -> Result<Option<Self>> {
        let spec = spec.trim();
        let starts = |scheme: &str| {
            spec.get(..scheme.len())
                .is_some_and(|s| s.eq_ignore_ascii_case(scheme))
        };
        if !starts("http://") && !starts("https://") {
            return Ok(None);
        }
        let mut parts = spec.splitn(3, '|').map(str::trim);
        let url = normalize(parts.next().unwrap_or_default())?;
        let model = parts.next().unwrap_or_default();
        // No `+`: `base+adapter` names a local adapter, and a server that does not know the name
        // could answer without it.
        ensure!(
            is_id(model, "-_./:@"),
            "Name the model after the URL, as in http://127.0.0.1:8000|org/model. A model id has only letters, digits, and -_./:@"
        );
        let revision = parts.next();
        // No `:`, so that the last one of an identity always starts the revision.
        ensure!(
            revision.is_none_or(|r| is_id(r, "-_.") && r != UNVERIFIED),
            "The revision after the second | has only letters, digits, and -_. (a commit, for example)"
        );
        Ok(Some(Self {
            url,
            model: model.to_string(),
            revision: revision.map(str::to_string),
        }))
    }

    /// Whether the user states a revision, so that a later run may reuse this model's decisions.
    /// It relies on the user's word: no server states one.
    pub fn is_pinned(&self) -> bool {
        self.revision.is_some()
    }
}

impl fmt::Display for RemoteSpec {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}|{}", self.url, self.model)?;
        self.revision.iter().try_for_each(|r| write!(f, "|{r}"))
    }
}

/// How a client talks to its server.
#[derive(Debug, Clone)]
pub struct RemoteOptions {
    /// Requests at the same time, from all threads together.
    pub concurrency: usize,
    /// For one request, from the connection to the last byte of the reply. A server may load its
    /// model in that time.
    pub timeout: Duration,
    /// Allow `http://` to another machine, where every network on the way can read the texts and
    /// the API key.
    pub allow_http: bool,
    /// Allow a file to name a server. See [`check_in_file`].
    pub allow_in_files: bool,
}

impl Default for RemoteOptions {
    fn default() -> Self {
        Self {
            concurrency: 4,
            timeout: Duration::from_secs(120),
            allow_http: false,
            allow_in_files: false,
        }
    }
}

const UNVERIFIED: &str = "unverified";

/// What files record for a remote model, where a local one has a fingerprint of its weights:
/// `remote:<server>:<model>[=<reported>]:<revision>`.
///
/// It changes with the server, the model id, the name in the server's replies, and the revision
/// that the user states. The protocol shows nothing else: a server that puts other weights behind
/// the same name looks the same. So without a stated revision it ends in `unverified`, and
/// decisions must not be reused in a later run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteModelIdentity {
    /// 12 hex digits of the SHA-256 of the server's URL, which can name a private host.
    pub server: String,
    /// The model id that requests name.
    pub model: String,
    /// The model name in the server's replies, when it is another one. A server that moves
    /// `latest` to a new model says so here.
    pub reported: Option<String>,
    /// Stated by the user. No server states one.
    pub revision: Option<String>,
}

impl RemoteModelIdentity {
    /// For receipts: nobody has hashed these weights.
    pub const WEIGHT_PROVENANCE: &str = "remote_unverified";
}

impl fmt::Display for RemoteModelIdentity {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "remote:{}:{}", self.server, self.model)?;
        // `is_id` keeps `=` out of both names, so no two identities look the same.
        self.reported.iter().try_for_each(|r| write!(f, "={r}"))?;
        write!(f, ":{}", self.revision.as_deref().unwrap_or(UNVERIFIED))
    }
}

/// A server's checked answers about one text.
#[derive(Debug, Clone, PartialEq)]
pub struct RemoteReply {
    /// For each question, the probability of each option, in the order of
    /// [`Question::render_options`]. There are no raw logits: `ln p` stands in for them where a
    /// constant shift does not matter (temperatures), but not for energy scores.
    pub probabilities: BTreeMap<String, Vec<f64>>,
    /// Whether the server would rather not decide a question (`abstain`), for each one where it
    /// says so. The probabilities are then its best guess.
    pub abstained: BTreeMap<String, bool>,
    /// The server cut the text to fit its model, so its answers are about a part of it.
    pub truncated: bool,
    /// 0 when the server does not say.
    pub input_tokens: usize,
    /// The request that worked, without the failed ones before it and the waits between them.
    pub latency: Duration,
}

/// A connection to one model on one server.
#[derive(Debug)]
pub struct RemoteClient {
    agent: ureq::Agent,
    /// The server's URL, for messages. It holds no secret.
    url: String,
    /// `Bearer <key>`, marked sensitive, so `Debug` does not show it.
    auth: Option<HeaderValue>,
    concurrency: usize,
    /// One entry per running request. When it is full, the next request waits.
    running: (SyncSender<()>, Mutex<Receiver<()>>),
    identity: RemoteModelIdentity,
}

/// A failed request.
enum Fail {
    /// It may work when sent again, after this long if the server said so.
    Retry(anyhow::Error, Option<Duration>),
    Stop(anyhow::Error),
}

impl RemoteClient {
    /// Connect to `spec`, with the API key of `LEMMATA_REMOTE_API_KEY` when there is one.
    ///
    /// This asks the server one fixed question. The reply gives the model name that it reports,
    /// and shows that it speaks System One before it gets any text of the user.
    pub fn connect(spec: &RemoteSpec, options: &RemoteOptions) -> Result<Self> {
        Self::connect_with_env(spec, options, |name| std::env::var_os(name))
    }

    /// `connect`, with `env` giving the value of an environment variable.
    pub fn connect_with_env(
        spec: &RemoteSpec,
        options: &RemoteOptions,
        env: impl Fn(&str) -> Option<OsString>,
    ) -> Result<Self> {
        let https = spec.url.starts_with("https://");
        ensure!(
            https || options.allow_http || is_loopback(&spec.url),
            "{}: over http:// every network on the way can read your texts and your API key. Use https://, or pass --remote-allow-http",
            spec.url
        );
        let auth = env(API_KEY)
            .filter(|key| !key.is_empty())
            .map(|key| {
                let key = key.to_str().map(str::trim).unwrap_or_default();
                let mut header = HeaderValue::from_str(&format!("Bearer {key}"))
                    .ok()
                    .filter(|_| !key.is_empty())
                    .with_context(|| {
                        format!("{API_KEY} has characters that no API key has. Set it again")
                    })?;
                header.set_sensitive(true);
                anyhow::Ok(header)
            })
            .transpose()?;

        let concurrency = options.concurrency.max(1);
        let mut config = ureq::Agent::config_builder()
            .http_status_as_error(false)
            // A redirect could take the text and the key to another host.
            .max_redirects(0)
            .max_idle_connections_per_host(concurrency)
            .timeout_connect(Some(options.timeout.min(Duration::from_secs(30))))
            .timeout_global(Some(options.timeout));
        if !https {
            // ureq takes a proxy from the environment. Through https it sees only the host, but it
            // could read a whole http request, even one to this machine.
            config = config.proxy(None);
        }
        let (start, end) = sync_channel(concurrency);
        let mut client = Self {
            agent: config.build().new_agent(),
            url: spec.url.clone(),
            auth,
            concurrency,
            running: (start, Mutex::new(end)),
            identity: RemoteModelIdentity {
                server: sha256_hex(spec.url.as_bytes())[..12].to_string(),
                model: spec.model.clone(),
                reported: None,
                revision: spec.revision.clone(),
            },
        };
        let question = Question::new_noul("Is this text a connection check?");
        let questions = BTreeMap::from([("check".to_string(), question)]);
        let (_, reported) = client.exchange(
            "lemmata connection check",
            &questions,
            &AtomicBool::new(false),
        )?;
        client.identity.reported = reported;
        Ok(client)
    }

    pub fn identity(&self) -> &RemoteModelIdentity {
        &self.identity
    }

    /// Ask every question about `text`.
    pub fn ask(&self, text: &str, questions: &BTreeMap<String, Question>) -> Result<RemoteReply> {
        self.ask_unless(&AtomicBool::new(false), text, questions)
    }

    /// Ask every question about each text, several at a time. There is one result per text, in
    /// order. After a failure no new request starts, and the replies that came are still there.
    pub fn ask_batch(
        &self,
        texts: &[String],
        questions: &BTreeMap<String, Question>,
    ) -> Vec<Result<RemoteReply>> {
        let slots: Vec<OnceLock<Result<RemoteReply>>> =
            texts.iter().map(|_| OnceLock::new()).collect();
        let (next, failed) = (AtomicUsize::new(0), AtomicBool::new(false));
        std::thread::scope(|scope| {
            for _ in 0..self.concurrency.min(texts.len()) {
                scope.spawn(|| {
                    while !failed.load(Relaxed) {
                        let i = next.fetch_add(1, Relaxed);
                        let Some(text) = texts.get(i) else { break };
                        let reply = self.ask_unless(&failed, text, questions);
                        failed.fetch_or(reply.is_err(), Relaxed);
                        let _ = slots[i].set(reply);
                    }
                });
            }
        });
        slots
            .into_iter()
            .map(|slot| {
                let unsent = || Err(anyhow!("Not sent, because an earlier request failed"));
                slot.into_inner().unwrap_or_else(unsent)
            })
            .collect()
    }

    fn ask_unless(
        &self,
        stop: &AtomicBool,
        text: &str,
        questions: &BTreeMap<String, Question>,
    ) -> Result<RemoteReply> {
        let (reply, reported) = self.exchange(text, questions, stop)?;
        ensure!(
            reported == self.identity.reported,
            "{}: the server changed its model during the run. Its replies named {}, and now {}. One run measures one model, so ask for a model by its exact name",
            self.url,
            self.identity
                .reported
                .as_ref()
                .unwrap_or(&self.identity.model),
            reported.as_ref().unwrap_or(&self.identity.model),
        );
        Ok(reply)
    }

    /// Send one request until it works, stops, or has failed [`ATTEMPTS`] times. Returns the
    /// checked reply, and the model name in it when that is not the one asked for.
    fn exchange(
        &self,
        text: &str,
        questions: &BTreeMap<String, Question>,
        stop: &AtomicBool,
    ) -> Result<(RemoteReply, Option<String>)> {
        ensure!(!questions.is_empty(), "There are no questions to ask");
        let asked = questions
            .iter()
            .map(|(id, q)| {
                let wire = to_wire(q).with_context(|| format!("Question '{id}'"))?;
                Ok((id.clone(), wire))
            })
            .collect::<Result<Map<_, _>>>()?;
        let body = json!({"model": self.identity.model, "state": text, "questions": asked});
        let body = serde_json::to_vec(&body)?;

        let mut wait = FIRST_WAIT;
        let mut left = ATTEMPTS;
        let (bytes, latency) = loop {
            left -= 1;
            let (error, after) = match self.send(&body) {
                Ok(sent) => break sent,
                Err(Fail::Stop(e)) => return Err(e),
                Err(Fail::Retry(e, after)) => (e, after),
            };
            let pause = after.map_or(wait, |after| after.max(wait));
            if left == 0 {
                return Err(error.context(format!("Gave up after {ATTEMPTS} attempts")));
            }
            if pause > LONGEST_WAIT {
                return Err(error.context(format!("The server asks to wait {pause:?}")));
            }
            if stop.load(Relaxed) {
                return Err(error);
            }
            eprintln!("{error:#}. Trying again in {pause:?}");
            std::thread::sleep(pause);
            wait *= 2;
        };
        // The same question gets the same answer, so a reply that fails a check is not asked for
        // again.
        let read = || -> Result<_> {
            let reply: Reply = serde_json::from_slice(&bytes).map_err(|e| {
                let (line, column) = (e.line(), e.column());
                anyhow!("it is not a System One reply (line {line}, column {column})")
            })?;
            let reported = self.reported(reply.model.as_deref())?;
            Ok((check(questions, reply, latency)?, reported))
        };
        read().with_context(|| format!("{}: lemmata cannot use the server's reply", self.url))
    }

    /// One request, when fewer than `concurrency` are running.
    fn send(&self, body: &[u8]) -> Result<(Vec<u8>, Duration), Fail> {
        let _ = self.running.0.send(());
        let start = Instant::now();
        let sent = self.send_now(body).map(|bytes| (bytes, start.elapsed()));
        let _ = self.running.1.lock().map(|running| running.recv());
        sent
    }

    /// The key goes to this server only.
    fn send_now(&self, body: &[u8]) -> Result<Vec<u8>, Fail> {
        let mut request = self
            .agent
            .post(format!("{}/v1/systemone", self.url))
            .header("Content-Type", "application/json")
            .header("Accept", "application/json");
        if let Some(auth) = &self.auth {
            request = request.header("Authorization", auth.clone());
        }
        let mut res = request.send(body).map_err(|e| self.unreachable(e))?;
        if res.status() != 200 {
            return Err(self.refused(&mut res));
        }
        let body = res.body_mut().with_config().limit(REPLY_LIMIT);
        body.read_to_vec().map_err(|e| self.unreachable(e))
    }

    fn unreachable(&self, e: ureq::Error) -> Fail {
        use ureq::Error::*;
        let url = &self.url;
        match e {
            BodyExceedsLimit(_) => Fail::Stop(anyhow!(
                "{url}: the reply is larger than {} MiB, the most that lemmata reads",
                REPLY_LIMIT >> 20
            )),
            // Its message can quote what the server sent.
            Protocol(_) => Fail::Retry(anyhow!("{url}: the server broke the HTTP protocol"), None),
            Timeout(_) => Fail::Retry(
                anyhow!("{url}: no reply in time. Raise --remote-timeout for a slow model"),
                None,
            ),
            Io(_) | ConnectionFailed | HostNotFound => {
                let why = printable(&e.to_string());
                Fail::Retry(anyhow!("{url}: no reply from the server ({why})"), None)
            }
            e => {
                let why = printable(&e.to_string());
                Fail::Stop(anyhow!("{url}: cannot connect to the server ({why})"))
            }
        }
    }

    /// Why the server did not answer.
    fn refused(&self, res: &mut Response<ureq::Body>) -> Fail {
        let status = res.status().as_u16();
        let why = match status {
            300..=399 => {
                "it redirects to another address, and lemmata does not take your texts and your API key there. Name the final address"
            }
            401 | 403 if self.auth.is_some() => "it refused the key in LEMMATA_REMOTE_API_KEY",
            401 | 403 => "it wants an API key. Set LEMMATA_REMOTE_API_KEY",
            404 => "it has no /v1/systemone, or no such model",
            429 => "it limits the request rate. Lower --remote-concurrency",
            500..=599 => "the server failed",
            _ => "it refused the request",
        };
        let mut error = format!("{}: {why} (HTTP {status})", self.url);
        // An answer to a wrong key can hold a part of it.
        if !matches!(status, 401 | 403)
            && let Some(reason) = self.reason(res)
        {
            error.push_str(&format!(". It says: {reason}"));
        }
        let error = anyhow!(error);
        match status {
            // Hosted services send 524 for a timeout and 529 when they are overloaded.
            408 | 429 | 500 | 502 | 503 | 504 | 524 | 529 => {
                let after = res.headers().get("retry-after");
                // A date is rare here, and gets the usual wait.
                let after = after.and_then(|v| v.to_str().ok()?.trim().parse().ok());
                Fail::Retry(error, after.map(Duration::from_secs))
            }
            _ => Fail::Stop(error),
        }
    }

    /// The reason in the body of a refusal: up to 300 characters of one line, and nothing at all
    /// when it quotes the API key.
    fn reason(&self, res: &mut Response<ureq::Body>) -> Option<String> {
        let body = res.body_mut().with_config().limit(64 << 10);
        let body: Value = serde_json::from_slice(&body.read_to_vec().ok()?).ok()?;
        let detail = &body["detail"];
        let text = [
            &body["error"]["message"],
            &body["error"],
            &body["message"],
            detail,
            &detail[0]["msg"],
        ]
        .into_iter()
        .find_map(Value::as_str)
        .filter(|text| !self.quotes_key(text))?;
        Some(printable(text).chars().take(300).collect())
    }

    /// Whether `text` holds the API key, or 8 characters of it in a row: some servers print a key
    /// with only its middle hidden.
    fn quotes_key(&self, text: &str) -> bool {
        let header = self.auth.as_ref().and_then(|h| h.to_str().ok());
        let Some(key) = header.and_then(|h| h.strip_prefix("Bearer ")) else {
            return false;
        };
        let part = key.len().min(8);
        key.as_bytes()
            .windows(part)
            .any(|part| text.as_bytes().windows(part.len()).any(|t| t == part))
    }

    /// The model name in a reply, when it is not the one asked for.
    fn reported(&self, name: Option<&str>) -> Result<Option<String>> {
        let Some(name) = name.filter(|name| *name != self.identity.model) else {
            return Ok(None);
        };
        // It goes into every record of the run.
        ensure!(!self.quotes_key(name), "it names the API key as its model");
        let plain = |c: char| {
            if is_id(c.encode_utf8(&mut [0; 4]), "-_./:@+") {
                c
            } else {
                '_'
            }
        };
        let name: String = name.chars().take(200).map(plain).collect();
        Ok(Some(name).filter(|name| !name.is_empty()))
    }
}

/// The client for `spec`, connected once per process with the options of [`set_options`].
pub fn shared(spec: &RemoteSpec) -> Result<Arc<RemoteClient>> {
    static CLIENTS: Mutex<Vec<(RemoteSpec, Arc<RemoteClient>)>> = Mutex::new(Vec::new());
    // ponytail: one lock covers connecting, so a second server waits while the first one answers.
    let mut clients = CLIENTS
        .lock()
        .map_err(|_| anyhow!("remote client lock poisoned"))?;
    if let Some((_, client)) = clients.iter().find(|(known, _)| known == spec) {
        return Ok(client.clone());
    }
    // There is one key, so a second server would get the key of the first.
    let host = |spec: &RemoteSpec| spec.url.split('/').nth(2).map(str::to_string);
    let other = |(known, client): &&(RemoteSpec, Arc<RemoteClient>)| {
        client.auth.is_some() && host(known) != host(spec)
    };
    if let Some((known, _)) = clients.iter().find(other) {
        bail!(
            "{API_KEY} would go to both {} and {}. Unset it, or use one server per command",
            known.url,
            spec.url
        );
    }
    let client = RemoteClient::connect(spec, options())?;
    let client = Arc::new(client);
    clients.push((spec.clone(), client.clone()));
    Ok(client)
}

static OPTIONS: OnceLock<RemoteOptions> = OnceLock::new();

/// The options of every client that [`shared`] connects. Call it before the first one.
pub fn set_options(options: RemoteOptions) {
    let _ = OPTIONS.set(options);
}

fn options() -> &'static RemoteOptions {
    OPTIONS.get_or_init(Default::default)
}

/// Refuse a model on a server that `file` names: that server would get the texts and the API key,
/// and the file (a climb plan, a ledger, an ensemble) may come from someone else. A server on this
/// machine is no exception: each of its users can listen on a port, and a port can lead to
/// another machine.
pub fn check_in_file(spec: &str, file: &Path) -> Result<()> {
    if let Some(spec) = RemoteSpec::parse(spec)? {
        ensure!(
            options().allow_in_files,
            "{} names the server {}, which would get your texts and your API key. If you trust the file, pass --remote-allow-in-files",
            file.display(),
            spec.url
        );
    }
    Ok(())
}

/// Letters, digits, and `more`: what ids that go into records and messages are made of.
fn is_id(text: &str, more: &str) -> bool {
    (1..=200).contains(&text.len())
        && text
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || more.contains(c))
}

/// The one form of a server's URL, whatever its spelling: a lower-case scheme and host, no default
/// port, and no `/v1/systemone`, `/v1`, or slash at the end. The error does not show `raw`, which
/// may hold a password.
fn normalize(raw: &str) -> Result<String> {
    let url = || -> Option<String> {
        let uri: Uri = raw.parse().ok()?;
        let scheme = uri.scheme_str()?;
        let host = uri.host().filter(|h| !h.is_empty())?.to_ascii_lowercase();
        let port = uri.port_u16().map_or(String::new(), |p| format!(":{p}"));
        let authority = format!("{host}{port}");
        // Anything else in there is a user, a password, or a port that is not one.
        let plain = uri.authority()?.as_str().eq_ignore_ascii_case(&authority);
        if !plain || raw.contains(['@', '?', '#']) {
            return None;
        }
        let authority = match (scheme, port.as_str()) {
            ("https", ":443") | ("http", ":80") => host,
            _ => authority,
        };
        let path = uri.path().trim_end_matches('/');
        let path = ["/v1/systemone", "/v1"]
            .iter()
            .find_map(|end| path.strip_suffix(end))
            .unwrap_or(path)
            .trim_end_matches('/');
        Some(format!("{scheme}://{authority}{path}"))
    };
    url().with_context(|| {
        format!(
            "The URL of a remote model must be http(s)://host[:port][/path], with no user, password, query, or fragment. Put an API key in {API_KEY}"
        )
    })
}

/// Whether a normalized URL names this machine. Any doubt says no.
fn is_loopback(url: &str) -> bool {
    let host = url.parse::<Uri>().ok().and_then(|uri| {
        let host = uri.host()?.trim_start_matches('[').trim_end_matches(']');
        Some(host.to_string())
    });
    host.is_some_and(|host| {
        host == "localhost" || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
    })
}

/// `q` as System One has it. vLLM refuses a question with any other field.
fn to_wire(q: &Question) -> Result<Value> {
    let labels = probe_labels(q);
    let options = q.render_options();
    let criteria = match q.qtype {
        QuestionType::Choice => {
            let mut criteria = Map::new();
            for (label, option) in labels.iter().zip(&options) {
                let about = option.trim_start().strip_prefix(label.as_str());
                let about = about.and_then(|rest| rest.trim_start().strip_prefix(':'));
                let about = about.map(str::trim).filter(|about| !about.is_empty());
                criteria.insert(label.clone(), json!(about));
            }
            // Equal labels would collapse into one option.
            ensure!(
                !criteria.is_empty() && criteria.len() == options.len(),
                "it needs options, each with its own label"
            );
            Value::Object(criteria)
        }
        QuestionType::Score => match &q.criteria {
            Some(Value::Array(levels)) => levels
                .iter()
                .map(|level| level.as_str().unwrap_or_default())
                .collect(),
            _ => json!(options),
        },
        QuestionType::Noul => match q.noul_descriptions() {
            Some((no, yes)) => json!({"true": yes, "false": no}),
            None => Value::Null,
        },
    };
    let mut wire = json!({"type": q.qtype, "instructions": q.instructions});
    if !criteria.is_null() {
        wire["criteria"] = criteria;
    }
    Ok(wire)
}

#[derive(Deserialize)]
struct Reply {
    model: Option<String>,
    answers: Entries<Answer>,
    #[serde(default)]
    usage: Value,
}

/// Its `confidence` is not read, because every server has its own formula for it. lemmata computes
/// one from the probabilities, as for a local model.
#[derive(Deserialize)]
struct Answer {
    #[serde(rename = "type")]
    qtype: String,
    choice: Option<String>,
    score: Option<f64>,
    noul: Option<f64>,
    probabilities: Option<Entries<f64>>,
    abstain: Option<bool>,
}

/// The entries of a JSON object as they came. A map would keep only the last of two equal keys.
struct Entries<T>(Vec<(String, T)>);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Entries<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct InOrder<T>(PhantomData<T>);
        impl<'de, T: Deserialize<'de>> Visitor<'de> for InOrder<T> {
            type Value = Entries<T>;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("an object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Entries<T>, A::Error> {
                let mut entries = Vec::new();
                while let Some(entry) = map.next_entry()? {
                    entries.push(entry);
                }
                Ok(Entries(entries))
            }
        }
        deserializer.deserialize_map(InOrder(PhantomData))
    }
}

impl<T> Entries<T> {
    /// The values in the order of `keys`, when each key is there once and there is no other.
    fn in_order(self, keys: &[&str], what: &str) -> Result<Vec<T>> {
        let mut found: Vec<Option<T>> = keys.iter().map(|_| None).collect();
        for (key, value) in self.0 {
            let i = keys.iter().position(|k| *k == key);
            let i = i.with_context(|| format!("it has a {what} that lemmata did not ask about"))?;
            ensure!(found[i].is_none(), "it has the {what} '{}' twice", keys[i]);
            found[i] = Some(value);
        }
        let missing = |i: usize| format!("it leaves out the {what} '{}'", keys[i]);
        let found = found.into_iter().enumerate();
        found
            .map(|(i, value)| value.with_context(|| missing(i)))
            .collect()
    }
}

/// `reply` as probabilities, when it is a complete and consistent answer to `questions`.
fn check(
    questions: &BTreeMap<String, Question>,
    reply: Reply,
    latency: Duration,
) -> Result<RemoteReply> {
    let ids: Vec<&str> = questions.keys().map(String::as_str).collect();
    let answers = reply.answers.in_order(&ids, "question")?;
    let mut probabilities = BTreeMap::new();
    let mut abstained = BTreeMap::new();
    for ((id, q), answer) in questions.iter().zip(answers) {
        if let Some(abstains) = answer.abstain {
            abstained.insert(id.clone(), abstains);
        }
        let p = distribution(q, answer).with_context(|| format!("question '{id}'"))?;
        probabilities.insert(id.clone(), p);
    }
    let usage = &reply.usage;
    let dropped = usage["state_tokens_dropped"].as_u64().unwrap_or(0);
    Ok(RemoteReply {
        probabilities,
        abstained,
        truncated: dropped > 0 || usage["truncated"] == true,
        input_tokens: usage["input_tokens"].as_u64().unwrap_or(0) as usize,
        latency,
    })
}

/// The probability of each option of `q`. The server's choice or noul must agree with them, because
/// a server that contradicts itself is wrong somewhere. Its score is not compared: nothing uses it,
/// and the one in vLLM's documentation is not the mean level.
fn distribution(q: &Question, answer: Answer) -> Result<Vec<f64>> {
    ensure!(answer.qtype != "refusal", "the server refused to answer it");
    ensure!(
        json!(q.qtype) == answer.qtype,
        "the answer is of another type"
    );
    let labels = probe_labels(q);
    let mut labels: Vec<&str> = labels.iter().map(String::as_str).collect();
    let given = answer.probabilities;
    // vLLM names the options of a noul so.
    if q.qtype == QuestionType::Noul
        && let Some(given) = &given
        && given.0.iter().any(|(label, _)| label == "yes")
    {
        labels = vec!["no", "yes"];
    }
    let given = given
        .map(|given| -> Result<_> {
            let p = given.in_order(&labels, "option")?;
            // Rounding in the server can put a sum of tokens a hair above 1.
            ensure!(
                p.iter().all(|p| (0.0..=1.0 + 1e-6).contains(p)),
                "it has a probability that is not between 0 and 1"
            );
            let sum: f64 = p.iter().sum();
            ensure!(
                (sum - 1.0).abs() <= (p.len() as f64 * rounding(&p)).clamp(0.001, 0.1) + 1e-9,
                "its probabilities sum to {sum:.4}, not to 1"
            );
            Ok(p)
        })
        .transpose()?;

    if q.qtype == QuestionType::Noul {
        // Most servers send only this number for a noul.
        let yes = answer.noul.context("it has no `noul`")?;
        ensure!(
            (0.0..=1.0 + 1e-6).contains(&yes),
            "its `noul` is not between 0 and 1"
        );
        let agrees = given.is_none_or(|p| (p[1] - yes).abs() <= 2.0 * rounding(&p) + 0.001);
        ensure!(agrees, "its `noul` and its probabilities disagree");
        return Ok(vec![(1.0 - yes).max(0.0), yes]);
    }
    let mut p = given.context("it has a result, but no probabilities")?;
    if q.qtype == QuestionType::Choice {
        let choice = answer.choice.context("it has no `choice`")?;
        let chosen = labels.iter().position(|label| *label == choice);
        let chosen = chosen.context("it chooses an option that the question does not have")?;
        let top = p.iter().copied().fold(0.0, f64::max);
        ensure!(
            p[chosen] >= top,
            "it chooses '{}', but another option is more probable",
            labels[chosen]
        );
        // Rounding can make two options equal. The server chose with all the digits.
        if p.iter().filter(|p| **p == top).count() > 1 {
            p[chosen] += 1e-9;
        }
    } else {
        let score = answer.score.context("it has no `score`")?;
        let highest = (p.len() - 1) as f64;
        ensure!(
            (0.0..=highest * (1.0 + 1e-6)).contains(&score),
            "its score is {score}, not between 0 and {highest}"
        );
    }
    Ok(p)
}

/// How far rounding can move one value of `p`: half a unit of the last decimal. Servers send two
/// decimals, four, or all.
fn rounding(p: &[f64]) -> f64 {
    let short = |unit: f64| {
        p.iter()
            .all(|p| (p / unit - (p / unit).round()).abs() < 1e-6)
    };
    let unit = [0.01, 0.001].into_iter().find(|unit| short(*unit));
    unit.unwrap_or(0.0001) / 2.0
}

/// Text from the network that is safe to print: a terminal acts on control characters.
fn printable(text: &str) -> String {
    text.chars().filter(|c| !c.is_control()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_this_machine_is_loopback() {
        for (host, yes) in [
            ("localhost:8000", true),
            ("127.0.0.1", true),
            ("127.9.9.9:1", true),
            ("[::1]:8000", true),
            ("0.0.0.0", false),
            ("[::]", false),
            ("10.0.0.1", false),
            ("localhost.example", false),
            ("127.0.0.1.example", false),
            // Some systems read these as 127.0.0.1, and others do not.
            ("2130706433", false),
            ("127.1", false),
        ] {
            let url = normalize(&format!("http://{host}")).unwrap();
            assert_eq!(is_loopback(&url), yes, "{host}");
        }
    }

    #[test]
    fn a_sum_may_be_off_by_the_rounding_of_its_values_and_no_more() {
        let accepts = |p: Vec<f64>| {
            let labels: Vec<String> = (0..p.len()).map(|i| format!("o{i:03}")).collect();
            let top = (0..p.len()).fold(0, |top, i| if p[i] > p[top] { i } else { top });
            let answer = Answer {
                qtype: "choice".into(),
                choice: Some(labels[top].clone()),
                score: None,
                noul: None,
                probabilities: Some(Entries(labels.iter().cloned().zip(p).collect())),
                abstain: None,
            };
            distribution(&Question::new_choice("?", labels), answer).is_ok()
        };
        let many = |first: f64, rest: f64| [vec![first], vec![rest; 76]].concat();
        assert!(accepts(vec![0.33, 0.33, 0.33]), "a third, in two decimals");
        assert!(accepts(vec![0.3333, 0.3333, 0.3333]));
        assert!(
            accepts(many(0.0162, 0.0129)),
            "77 options that sum to 0.9966"
        );
        assert!(accepts(vec![0.123456789, 0.876543211]));
        assert!(!accepts(vec![0.5, 0.48]));
        assert!(
            !accepts(vec![0.5001, 0.4970]),
            "four decimals sum closer than that"
        );
        assert!(!accepts(many(0.7, 0.0)), "77 zeros do not hide 0.3");
    }
}
