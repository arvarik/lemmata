//! Fine-tuning on EC2 in the user's own AWS account.
//!
//! Everything goes through the `aws` program, as argument lists and never as a shell command, so
//! the account, the credentials, and the region are the ones that the user's own environment gives.
//! The worker needs no inbound port: it reads its job from S3 and reports to S3.
//!
//! Three things bound the cost of a launch. The first command of the user data powers the instance
//! off at its time limit, and an instance that powers off is terminated. The budget ledger holds
//! the worst case of a launch before it happens. And `gc` finds instances past their limit by tag.

mod init;

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::budget::{
    BOOT_SECS, BUDGET_LEDGER_FILE, BudgetLedger, INFRA_OVERHEAD_HOURLY_USD, Reservation,
    ReservationState, worst_case,
};
use super::presign::{Credentials, object_url};
use super::worker::{self, Access, WorkerJob, check_name};
use super::{
    ActiveInstance, ComputeProvider, DispatchOpts, GcReport, JobHandle, JobHardwareSpec, JobState,
    JobTelemetryUpdate, ModelKind, PackMode, RemoteJobSpec, Secret, free_artifacts_dir, now_secs,
    sizing,
};
use crate::engine::dataset::{file_sha256_hex, sha256_hex};
use crate::engine::metrics::{format_utc_secs, unix_days};
use crate::ui::clean;

pub use init::{InitOptions, InitReport, trust_policy, worker_policy};

/// On-Demand prices in dollars per hour (Linux), as listed on 2026-12-23 for [`PRICED_REGIONS`].
/// They serve the estimate and the budget reservation. [`AwsOptions::hourly_usd`] replaces them.
const ON_DEMAND_USD: [(&str, f64); 9] = [
    ("g5.xlarge", 1.006),
    ("g5.2xlarge", 1.212),
    ("g5.12xlarge", 5.672),
    ("g6.xlarge", 0.8048),
    ("g6.2xlarge", 0.9776),
    ("g6.12xlarge", 4.6016),
    ("g6e.xlarge", 1.861),
    ("g6e.2xlarge", 2.2421),
    ("g6e.12xlarge", 10.4926),
];
const PRICED_REGIONS: [&str; 3] = ["us-east-1", "us-east-2", "us-west-2"];

/// Public names of Amazon's GPU images, best first. The newest image of a name is used.
const IMAGE_NAMES: [&str; 2] = [
    "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04) ????????",
    "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04) ????????",
];

const JOBS_TAG: &str = "lemmata-jobs";
const LAUNCH_TAG: &str = "lemmata-launch";
const EXPIRES_TAG: &str = "lemmata-expires";
const HOURLY_TAG: &str = "lemmata-hourly-usd";
const OWNER_TAG: &str = "LemmataOwner";

/// Hard subprocess timeout for normal `aws` metadata/control calls.
const DEFAULT_CLI_TIMEOUT: Duration = Duration::from_secs(60);
/// Hard subprocess timeout for large S3 file uploads and downloads.
const TRANSFER_CLI_TIMEOUT: Duration = Duration::from_secs(600);
/// Socket connect timeout passed to the `aws` CLI.
const CLI_CONNECT_TIMEOUT_SECS: u64 = 15;
/// Socket read timeout passed to the `aws` CLI.
const CLI_READ_TIMEOUT_SECS: u64 = 45;

/// Boot and shutdown may take an instance this long past its time limit.
const GRACE_SECS: u64 = 600;
/// EC2 may take this long to show a new instance to those who ask.
const VISIBLE_SECS: u64 = 300;
/// A worker that did not report for this long is silent. It normally reports every 15 seconds,
/// but not while it installs Python and the wheels.
const SILENT_SECS: u64 = 1800;

/// Why a job ended whose instance somebody terminated.
const SOMEBODY: &str = "somebody stopped the instance";

const PLUGIN_URL: &str = "https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html";

/// Where the provider gets its settings. `None` uses `providers.toml`, then the user's own AWS
/// environment.
#[derive(Debug, Clone, Default)]
pub struct AwsOptions {
    /// `--aws-profile`
    pub profile: Option<String>,
    /// `--aws-region`
    pub region: Option<String>,
    /// `--aws-s3-bucket`
    pub s3_bucket: Option<String>,
    /// `--aws-subnet`
    pub subnet: Option<String>,
    /// `--aws-sg`
    pub security_group: Option<String>,
    /// On-Demand prices per instance type, in place of the built-in table.
    pub hourly_usd: Vec<(String, f64)>,
    /// Default: `$XDG_CONFIG_HOME/lemmata/providers.toml`, else `~/.config/lemmata/providers.toml`.
    pub config_path: Option<PathBuf>,
    /// Default: `runs/.budget_reservations.json`.
    pub budget_ledger: Option<PathBuf>,
    /// Default: `aws` on `PATH`.
    pub aws_program: Option<PathBuf>,
    /// Default: `session-manager-plugin` on `PATH`.
    pub session_plugin: Option<PathBuf>,
    /// Hard wall-clock timeout for every `aws` subprocess call (default: 60s, 600s for transfers).
    pub cli_timeout: Option<Duration>,
    /// Override the random installation-scoped `LemmataOwner` tag (default: persisted in
    /// `installation_id` beside `providers.toml`).
    pub owner_id: Option<String>,
}

/// The `[aws]` table of `providers.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AwsConfig {
    pub region: Option<String>,
    pub s3_bucket: Option<String>,
    pub s3_prefix: String,
    /// The worker's instance profile, by name or ARN. Empty: the worker gets no AWS credentials,
    /// only signed URLs for the objects of its job.
    pub instance_profile: Option<String>,
    pub security_group_id: Option<String>,
    /// Empty: the public subnets of the security group's VPC.
    pub subnet_ids: Vec<String>,
    /// For a job whose model size is not known.
    pub default_instance_type: String,
    pub spot: bool,
    pub spot_fallback_on_demand: bool,
    pub max_hours_default: f64,
    /// How long `keep_warm` keeps a finished instance.
    pub idle_shutdown_mins: u64,
}

impl Default for AwsConfig {
    fn default() -> Self {
        Self {
            region: None,
            s3_bucket: None,
            s3_prefix: "lemmata".to_string(),
            instance_profile: None,
            security_group_id: None,
            subnet_ids: Vec::new(),
            default_instance_type: "g6.xlarge".to_string(),
            spot: true,
            spot_fallback_on_demand: true,
            max_hours_default: 4.0,
            idle_shutdown_mins: 10,
        }
    }
}

impl AwsConfig {
    /// Reads `providers.toml`: one `[aws]` table of `key = value` lines. A value is a string in
    /// double quotes, a number, `true`, `false`, or a one-line list of strings, which TOML writes
    /// as JSON does. Everything else is refused rather than guessed.
    pub fn parse(text: &str) -> Result<Self> {
        let mut table = serde_json::Map::new();
        let mut in_aws = false;
        for (n, line) in text.lines().enumerate() {
            let line = line.trim();
            let wrong = |why: &str| anyhow!("Line {}: {why}: `{line}`", n + 1);
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if line.starts_with('[') {
                if in_aws || line.split('#').next().map(str::trim) != Some("[aws]") {
                    return Err(wrong("only one [aws] table is allowed"));
                }
                in_aws = true;
                continue;
            }
            if !in_aws {
                return Err(wrong("a setting must be in the [aws] table"));
            }
            let (key, value) = line
                .split_once('=')
                .ok_or_else(|| wrong("expected `key = value`"))?;
            let mut values = serde_json::Deserializer::from_str(value).into_iter::<Value>();
            let parsed = match values.next() {
                Some(Ok(v)) if !v.is_null() && !v.is_object() => v,
                _ => {
                    return Err(wrong(
                        "a value is \"text\", a number, true, false, or [\"a\", \"b\"]",
                    ));
                }
            };
            let rest = value[values.byte_offset()..].trim();
            if !rest.is_empty() && !rest.starts_with('#') {
                return Err(wrong("unexpected text after the value"));
            }
            if table.insert(key.trim().to_string(), parsed).is_some() {
                return Err(wrong("this setting is there twice"));
            }
        }
        let config: Self = serde_json::from_value(Value::Object(table))?;
        config.check()?;
        Ok(config)
    }

    pub fn to_toml(&self) -> String {
        let mut out = String::from("[aws]\n");
        if let Ok(Value::Object(table)) = serde_json::to_value(self) {
            for (key, value) in table.iter().filter(|(_, v)| !v.is_null()) {
                out.push_str(&format!("{key} = {value}\n"));
            }
        }
        out
    }

    /// The values reach command lines, S3 keys, and the worker's script.
    fn check(&self) -> Result<()> {
        if let Some(r) = &self.region {
            check_region(r)?;
        }
        if let Some(b) = &self.s3_bucket {
            check_bucket(b)?;
        }
        worker::check_prefix(&self.s3_prefix)?;
        if let Some(p) = self.instance_profile.as_deref().filter(|p| !p.is_empty()) {
            check_name("instance profile", p, "+=,.@_:/-", 256)?;
        }
        if let Some(sg) = &self.security_group_id {
            check_id("security group", sg, "sg-")?;
        }
        for s in &self.subnet_ids {
            check_id("subnet", s, "subnet-")?;
        }
        check_instance_type(&self.default_instance_type)?;
        worker::ttl_mins(self.max_hours_default).context("max_hours_default")?;
        Ok(())
    }
}

fn check_region(region: &str) -> Result<()> {
    check_name("region", region, "-", 32)?;
    // Other partitions have other ARNs and hosts, and nobody has tried them.
    if ["cn-", "us-gov-", "us-iso", "eu-isoe-"]
        .iter()
        .any(|p| region.starts_with(p))
    {
        bail!("The AWS provider does not support the region {region}.");
    }
    Ok(())
}

fn check_bucket(bucket: &str) -> Result<()> {
    check_name("bucket", bucket, ".-", 63)?;
    if bucket.len() < 3 || bucket.chars().any(|c| c.is_ascii_uppercase()) {
        bail!("{bucket:?} is not a valid bucket name.");
    }
    Ok(())
}

fn check_id(what: &str, id: &str, prefix: &str) -> Result<()> {
    check_name(what, id, "-", 64)?;
    if !id.starts_with(prefix) {
        bail!("{id:?} is not a {what} id: it starts with `{prefix}`.");
    }
    Ok(())
}

fn check_instance_type(t: &str) -> Result<()> {
    check_name("instance type", t, ".-", 32)?;
    if !t.contains('.') {
        bail!("{t:?} is not an instance type, such as g6.xlarge.");
    }
    Ok(())
}

/// A failed call of the `aws` program.
#[derive(Debug)]
pub struct AwsError {
    /// AWS's error code, such as `AccessDenied`. `None` when AWS did not answer.
    pub code: Option<String>,
    message: String,
}

impl std::fmt::Display for AwsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)?;
        f.write_str(match self.code.as_deref() {
            Some(
                "ExpiredToken"
                | "ExpiredTokenException"
                | "RequestExpired"
                | "UnrecognizedClientException",
            ) => " Your AWS session ended. Sign in again (for example with `aws sso login`).",
            Some("VcpuLimitExceeded") => {
                " Ask for more vCPUs of \"Running On-Demand G and VT instances\" (L-DB2E81BA) in Service Quotas, or run fewer jobs at once."
            }
            Some("MaxSpotInstanceCountExceeded") => {
                " Ask for more vCPUs of \"All G and VT Spot Instance Requests\" (L-3819A6DF) in Service Quotas, run fewer jobs at once, or use --on-demand."
            }
            _ => "",
        })
    }
}

impl std::error::Error for AwsError {}

impl AwsError {
    fn is(&self, codes: &[&str]) -> bool {
        self.code.as_deref().is_some_and(|c| codes.contains(&c))
    }

    /// AWS did not say whether the request took effect.
    fn is_unclear(&self) -> bool {
        self.code.is_none()
            || self.is(&[
                "InternalError",
                "InternalFailure",
                "RequestLimitExceeded",
                "ServiceUnavailable",
                "Unavailable",
            ])
    }
}

/// The `aws` program with the user's profile and region.
#[derive(Debug, Clone)]
struct AwsCli {
    program: PathBuf,
    profile: Option<String>,
    region: Option<String>,
    /// Overrides both control and transfer timeouts when set (primarily for tests).
    timeout: Option<Duration>,
}

impl AwsCli {
    /// Runs `aws <args>` with the default control-plane timeout.
    fn run(&self, args: &[&str], stdin: &[u8]) -> Result<Vec<u8>, AwsError> {
        self.run_with_timeout(args, stdin, DEFAULT_CLI_TIMEOUT)
    }

    /// Runs `aws <args>` with `stdin` for a `-` or `file:///dev/stdin` argument, enforcing both
    /// AWS CLI socket timeouts and a hard subprocess deadline that terminates hung `aws` calls.
    fn run_with_timeout(
        &self,
        args: &[&str],
        stdin: &[u8],
        default_limit: Duration,
    ) -> Result<Vec<u8>, AwsError> {
        let limit = self.timeout.unwrap_or(default_limit);
        let limit_secs = limit.as_secs().max(1);
        let connect_timeout = CLI_CONNECT_TIMEOUT_SECS.min(limit_secs).to_string();
        let read_timeout = CLI_READ_TIMEOUT_SECS.min(limit_secs).to_string();
        // The operation, without the arguments: those can be long.
        let name = args.iter().take(2).copied().collect::<Vec<_>>().join(" ");
        let failed = |message: String| AwsError {
            code: None,
            message: format!("`aws {name}` failed: {message}"),
        };
        let mut cmd = Command::new(&self.program);
        cmd.args(args)
            .args(["--output", "json"])
            .args(["--cli-connect-timeout", &connect_timeout])
            .args(["--cli-read-timeout", &read_timeout]);
        if let Some(r) = &self.region {
            cmd.args(["--region", r]);
        }
        if let Some(p) = &self.profile {
            cmd.args(["--profile", p]);
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            // Own process group so a timeout kills both `aws` and any child helper it spawned.
            cmd.process_group(0);
        }
        let mut child = cmd
            .env("AWS_PAGER", "")
            // A user can change these two in their config: how errors look, and a prompt.
            .env("AWS_CLI_ERROR_FORMAT", "legacy")
            .env("AWS_CLI_AUTO_PROMPT", "off")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| {
                failed(format!(
                    "{} does not start ({e}). Install the AWS CLI: https://aws.amazon.com/cli/",
                    self.program.display()
                ))
            })?;
        // Drain stdout/stderr and write non-empty stdin on background threads so large pipes never
        // deadlock while we poll `try_wait` against the deadline.
        let stdin_pipe = child.stdin.take();
        let stdin_thread = if stdin.is_empty() {
            drop(stdin_pipe);
            None
        } else {
            let stdin_buf = stdin.to_vec();
            Some(std::thread::spawn(move || {
                if let Some(mut pipe) = stdin_pipe {
                    let _ = pipe.write_all(&stdin_buf);
                }
            }))
        };
        let stdout_pipe = child.stdout.take();
        let stdout_thread = std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut pipe) = stdout_pipe {
                let _ = pipe.read_to_end(&mut buf);
            }
            buf
        });
        let stderr_pipe = child.stderr.take();
        let stderr_thread = std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut pipe) = stderr_pipe {
                let _ = pipe.read_to_end(&mut buf);
            }
            buf
        });

        let deadline = Instant::now() + limit;
        let status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) => {
                    let now = Instant::now();
                    if now >= deadline {
                        kill_child_tree(&mut child);
                        let _ = child.wait();
                        if let Some(t) = stdin_thread {
                            let _ = t.join();
                        }
                        let _ = stdout_thread.join();
                        let _ = stderr_thread.join();
                        let secs = if limit >= Duration::from_secs(1) {
                            format!("{}s", limit.as_secs())
                        } else {
                            format!("{}ms", limit.as_millis())
                        };
                        return Err(AwsError {
                            code: None,
                            message: format!(
                                "`aws {name}` timed out after {secs} and was terminated. Check your network connection, AWS credentials, or region and try again."
                            ),
                        });
                    }
                    let pause =
                        Duration::from_millis(15).min(deadline.saturating_duration_since(now));
                    std::thread::sleep(pause);
                }
                Err(e) => {
                    kill_child_tree(&mut child);
                    let _ = child.wait();
                    if let Some(t) = stdin_thread {
                        let _ = t.join();
                    }
                    let _ = stdout_thread.join();
                    let _ = stderr_thread.join();
                    return Err(failed(e.to_string()));
                }
            }
        };
        if let Some(t) = stdin_thread {
            let _ = t.join();
        }
        let stdout = stdout_thread.join().unwrap_or_default();
        let stderr_bytes = stderr_thread.join().unwrap_or_default();
        if status.success() {
            return Ok(stdout);
        }
        let stderr = String::from_utf8_lossy(&stderr_bytes);
        let code = stderr
            .split_once("An error occurred (")
            .and_then(|(_, rest)| rest.split_once(')'))
            .map(|(code, _)| code.to_string());
        let text: String = stderr.trim().chars().take(2000).collect();
        Err(AwsError {
            code,
            ..failed(if text.is_empty() {
                status.to_string()
            } else {
                text
            })
        })
    }

    fn json(&self, args: &[&str]) -> Result<Value, AwsError> {
        self.json_with(args, &[])
    }

    /// The credentials that `aws` itself uses. No error holds any part of them: a failed call only
    /// reports its standard error, and they come on standard output.
    fn credentials(&self) -> Result<Credentials> {
        // `aws` prefers these variables too, but not over --profile.
        if self.profile.is_none()
            && let Some(id) = Secret::from_env("AWS_ACCESS_KEY_ID")
            && let Some(secret_key) = Secret::from_env("AWS_SECRET_ACCESS_KEY")
        {
            return Ok(Credentials {
                key_id: id.expose().to_string(),
                secret_key,
                session_token: Secret::from_env("AWS_SESSION_TOKEN"),
                expires_at: std::env::var("AWS_CREDENTIAL_EXPIRATION")
                    .ok()
                    .and_then(|t| parse_time(&t)),
            });
        }
        let v = self
            .json(&["configure", "export-credentials", "--format", "process"])
            .map_err(|e| match e.message.to_lowercase().contains("invalid choice") {
                true => anyhow!("A worker without a role needs version 2 of the AWS CLI, which has `aws configure export-credentials`. Install it: https://aws.amazon.com/cli/"),
                false => e.into(),
            })?;
        let secret = |name: &str| {
            Some(text(&v, name))
                .filter(|t| !t.is_empty())
                .map(Secret::new)
        };
        Ok(Credentials {
            key_id: text(&v, "/AccessKeyId"),
            secret_key: secret("/SecretAccessKey")
                .context("`aws configure export-credentials` returned no secret key.")?,
            session_token: secret("/SessionToken"),
            expires_at: parse_time(&text(&v, "/Expiration")),
        })
    }

    fn json_with(&self, args: &[&str], stdin: &[u8]) -> Result<Value, AwsError> {
        let out = self.run(args, stdin)?;
        if out.iter().all(u8::is_ascii_whitespace) {
            return Ok(Value::Null);
        }
        serde_json::from_slice(&out).map_err(|e| AwsError {
            code: None,
            message: format!("`aws {}` did not return JSON: {e}", args[..2].join(" ")),
        })
    }
}

/// `--filters` as JSON, which takes any text, also commas and spaces.
fn filters(list: &[(&str, &[&str])]) -> String {
    let list: Vec<Value> = list
        .iter()
        .map(|(name, values)| json!({"Name": name, "Values": values}))
        .collect();
    Value::from(list).to_string()
}

fn text(v: &Value, pointer: &str) -> String {
    v.pointer(pointer)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}

fn list<'a>(v: &'a Value, key: &str) -> &'a [Value] {
    v[key].as_array().map_or(&[], Vec::as_slice)
}

/// What EC2 says about one instance.
#[derive(Debug, Clone)]
struct Instance {
    id: String,
    instance_type: String,
    state: String,
    spot: bool,
    launched_at: u64,
    /// Why it changed its state, such as `Server.SpotInstanceTermination`.
    reason: String,
    ended_at: Option<u64>,
    has_role: bool,
    tags: BTreeMap<String, String>,
}

impl Instance {
    fn new(v: &Value) -> Self {
        Self {
            id: text(v, "/InstanceId"),
            instance_type: text(v, "/InstanceType"),
            state: text(v, "/State/Name"),
            spot: v["InstanceLifecycle"] == "spot",
            launched_at: parse_time(&text(v, "/LaunchTime")).unwrap_or_else(now_secs),
            reason: text(v, "/StateReason/Code"),
            ended_at: parse_time(&text(v, "/StateTransitionReason")),
            has_role: v["IamInstanceProfile"].is_object(),
            tags: list(v, "Tags")
                .iter()
                .map(|t| (text(t, "/Key"), clean(&text(t, "/Value"))))
                .collect(),
        }
    }

    fn tag(&self, key: &str) -> &str {
        self.tags.get(key).map_or("", String::as_str)
    }

    /// The only instances that lemmata may stop.
    fn is_managed(&self) -> bool {
        self.tag("ManagedBy") == "lemmata"
    }

    /// The installation-scoped owner id, when tagged.
    fn owner(&self) -> Option<&str> {
        let v = self.tag(OWNER_TAG);
        (!v.is_empty()).then_some(v)
    }

    /// The jobs it was started for. Empty for an instance that only carries the `ManagedBy` tag.
    fn job_ids(&self) -> Vec<String> {
        self.tag(JOBS_TAG)
            .split_whitespace()
            .map(str::to_string)
            .collect()
    }

    /// EC2 bills an instance until it starts to shut down.
    fn has_ended(&self) -> bool {
        matches!(self.state.as_str(), "shutting-down" | "terminated")
    }

    fn can_work(&self) -> bool {
        matches!(self.state.as_str(), "pending" | "running")
    }

    /// A person or a program terminated it, and neither Spot nor its own `shutdown`.
    fn was_stopped(&self) -> bool {
        self.reason.starts_with("Client.User")
    }

    fn was_taken_by_spot(&self) -> bool {
        self.reason.starts_with("Server.SpotInstance")
    }

    fn hourly_usd(&self) -> Option<f64> {
        self.tag(HOURLY_TAG)
            .parse()
            .ok()
            .filter(|p: &f64| p.is_finite() && *p > 0.0)
    }

    fn expires_at(&self) -> Option<u64> {
        self.tag(EXPIRES_TAG).parse().ok()
    }
}

/// The first `YYYY-MM-DD HH:MM:SS` in `text` (or with a `T`), as seconds since the epoch. It is in
/// UTC, as AWS gives it, unless an offset such as `-08:00` follows.
fn parse_time(text: &str) -> Option<u64> {
    let start = text.find(|c: char| c.is_ascii_digit())?;
    let t = text.get(start..start + 19)?;
    let n = |from: usize, to: usize| t.get(from..to)?.parse::<i64>().ok();
    let (y, m, d) = (n(0, 4)?, n(5, 7)?, n(8, 10)?);
    let (hour, min, sec) = (n(11, 13)?, n(14, 16)?, n(17, 19)?);
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    let rest = text[start + 19..].trim_start_matches(|c: char| c == '.' || c.is_ascii_digit());
    let offset = match rest.strip_prefix(['+', '-']) {
        Some(o) => {
            let digits: String = o.chars().filter(|c| *c != ':').take(4).collect();
            let hhmm: i64 = digits.parse().ok()?;
            let secs = hhmm / 100 * 3600 + hhmm % 100 * 60;
            if rest.starts_with('-') { -secs } else { secs }
        }
        None => 0,
    };
    let at = unix_days(y, m, d) * 86_400 + hour * 3600 + min * 60 + sec - offset;
    u64::try_from(at).ok()
}

/// 16 hexadecimal digits that no other call returns. They are not a secret.
fn unique_id() -> String {
    use std::hash::{BuildHasher, RandomState};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let time = std::time::SystemTime::now();
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!(
        "{:016x}",
        RandomState::new().hash_one((time, std::process::id(), seq))
    )
}

/// 16 random lowercase hex digits for the installation-scoped `LemmataOwner` tag. Never uses a
/// username, hostname, or AWS account id.
fn random_owner_id() -> String {
    #[cfg(unix)]
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        let mut bytes = [0u8; 8];
        if f.read_exact(&mut bytes).is_ok() {
            let mut out = String::with_capacity(16);
            for b in bytes {
                use std::fmt::Write as _;
                let _ = write!(&mut out, "{b:02x}");
            }
            return out;
        }
    }
    unique_id()
}

fn is_valid_owner_id(s: &str) -> bool {
    (8..=64).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// Loads the installation id beside `config_path`, or atomically generates and persists a new
/// random 16-hex-char id on first use under both a process mutex and an OS file lock so concurrent
/// fresh processes never overwrite each other's owner id.
fn load_or_create_owner_id(config_path: &Path) -> Result<String> {
    static LOCK: Mutex<()> = Mutex::new(());
    let dir = match config_path.parent() {
        Some(d) if !d.as_os_str().is_empty() => d,
        _ => Path::new("."),
    };
    let path = dir.join("installation_id");
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Ok(text) = std::fs::read_to_string(&path) {
        let id = text.trim();
        if is_valid_owner_id(id) {
            return Ok(id.to_string());
        }
    }
    std::fs::create_dir_all(dir).with_context(|| format!("Cannot create {}", dir.display()))?;
    let lock_path = dir.join(".installation_id.lock");
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&lock_path)
        .with_context(|| format!("Cannot open {}", lock_path.display()))?;
    lock.lock()
        .with_context(|| format!("Cannot lock {}", lock_path.display()))?;
    // Re-check after acquiring the cross-process lock.
    if let Ok(text) = std::fs::read_to_string(&path) {
        let id = text.trim();
        if is_valid_owner_id(id) {
            return Ok(id.to_string());
        }
    }
    let id = random_owner_id();
    crate::engine::cache::replace_file(&path, |out| {
        out.write_all(id.as_bytes())?;
        out.write_all(b"\n")?;
        Ok(())
    })?;
    Ok(id)
}

fn kill_child_tree(child: &mut std::process::Child) {
    #[cfg(unix)]
    {
        // SAFETY: `child` was spawned with `process_group(0)`, so its pid is its own process
        // group id; sending SIGKILL to `-pid` terminates the child and any subprocess it spawned.
        unsafe {
            libc::kill(-(child.id() as libc::pid_t), libc::SIGKILL);
        }
    }
    let _ = child.kill();
}

struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// What the worker last wrote to `live/status.json`.
#[derive(Debug, Clone, Deserialize)]
struct WorkerStatus {
    state: JobState,
    exit_code: Option<i32>,
    #[serde(default)]
    reason: String,
    updated_at: u64,
    #[serde(default)]
    artifact_parts: u32,
    #[serde(default)]
    artifact_sha256: String,
}

/// The account that the credentials belong to.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Identity {
    pub account: String,
    pub arn: String,
}

/// What `provider aws status` shows. An answer that AWS refused is `None`, with a warning.
#[derive(Debug, Clone, Serialize)]
pub struct AwsStatus {
    pub identity: Identity,
    pub region: String,
    pub bucket: Option<String>,
    pub instance_profile: Option<String>,
    /// vCPUs of G instances that may run at the same time.
    pub on_demand_vcpus: Option<f64>,
    pub spot_vcpus: Option<f64>,
    /// Lowest current Spot price per hour of each instance type.
    pub spot_usd: BTreeMap<String, f64>,
    pub session_manager_plugin: bool,
    pub warnings: Vec<String>,
}

/// How far a reader of a job's log is. Start with the default.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LogCursor {
    boot: usize,
    train: usize,
}

/// What a job wrote to its log since the last read.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LogChunk {
    pub text: String,
    /// The job ended, so nothing follows.
    pub ended: bool,
}

/// How `provider aws attach` reaches a job.
#[derive(Debug, Clone, PartialEq)]
pub enum Attach {
    /// Run this program with the terminal attached.
    Session { argv: Vec<String> },
    /// No session is possible: follow the log instead.
    LogOnly { reason: String },
}

#[derive(Debug, Clone, Copy)]
pub enum KillTarget<'a> {
    Job(&'a str),
    Instance(&'a str),
    /// Every instance that this installation started for a job.
    All,
    /// Every instance that any lemmata installation started for a job (`--all --all-owners`).
    AllOwners,
}

/// What `kill` stopped.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Stopped {
    /// `None` for a launch that has no instance, and only held its budget.
    pub instance_id: Option<String>,
    pub job_ids: Vec<String>,
    pub cost_usd: Option<f64>,
}

struct Subnet {
    id: String,
    zone: String,
    /// Why a worker there cannot reach S3 and Hugging Face.
    problem: Option<String>,
}

struct Image {
    id: String,
    /// `--block-device-mappings`
    disks: String,
}

/// One instance to start, with the jobs (by index) that it runs.
struct Launch {
    id: String,
    jobs: Vec<usize>,
    job_ids: Vec<String>,
    instance_type: String,
    on_demand_usd: f64,
}

/// What every launch of one `submit` shares.
struct Site<'a> {
    opts: &'a DispatchOpts,
    ttl_mins: u64,
    /// Without a role, these sign the worker's URLs.
    credentials: Option<Credentials>,
    spot: bool,
    image: Image,
    subnets: Vec<Subnet>,
}

/// One request for an instance.
struct Attempt<'a> {
    subnet: &'a Subnet,
    spot: bool,
    hourly_usd: f64,
    /// A repeated request with the same token cannot start a second instance.
    token: String,
}

struct LaunchError {
    error: AwsError,
    /// AWS did not answer clearly, and no instance was found, but one may still appear.
    may_run: bool,
}

/// The EC2 provider.
pub struct AwsProvider {
    config: AwsConfig,
    config_path: PathBuf,
    region: String,
    cli: AwsCli,
    session_plugin: PathBuf,
    hourly_usd: Vec<(String, f64)>,
    ledger: BudgetLedger,
    /// Installation-scoped random owner id (lazily persisted beside `providers.toml`).
    owner: OnceLock<String>,
    /// Byte offsets per job in `events.jsonl` that `poll_events` already returned.
    event_offsets: Mutex<HashMap<String, u64>>,
    /// Secret objects that this process deleted.
    swept: Mutex<HashSet<String>>,
}

impl AwsProvider {
    /// Reads the configuration. Makes no AWS request.
    pub fn open(opts: AwsOptions) -> Result<Self> {
        let path = match opts.config_path {
            Some(p) => p,
            None => default_config_path()?,
        };
        let mut config = match std::fs::read_to_string(&path) {
            Ok(text) => AwsConfig::parse(&text)
                .with_context(|| format!("{} is not valid", path.display()))?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => AwsConfig::default(),
            Err(e) => return Err(e).with_context(|| format!("Cannot read {}", path.display())),
        };
        config.region = opts.region.or(config.region);
        config.s3_bucket = opts.s3_bucket.or(config.s3_bucket);
        config.security_group_id = opts.security_group.or(config.security_group_id);
        if let Some(s) = opts.subnet {
            config.subnet_ids = vec![s];
        }
        config.check()?;
        for (t, usd) in &opts.hourly_usd {
            check_instance_type(t)?;
            if !usd.is_finite() || *usd <= 0.0 {
                bail!("{usd} is not a price per hour for {t}.");
            }
        }
        let mut cli = AwsCli {
            program: opts.aws_program.unwrap_or_else(|| "aws".into()),
            profile: opts.profile,
            region: None,
            timeout: opts.cli_timeout,
        };
        let env = |name| std::env::var(name).ok().filter(|v: &String| !v.is_empty());
        let region = config
            .region
            .clone()
            .or_else(|| env("AWS_REGION"))
            .or_else(|| env("AWS_DEFAULT_REGION"))
            .or_else(|| {
                let out = cli.run(&["configure", "get", "region"], &[]).ok()?;
                Some(String::from_utf8_lossy(&out).trim().to_string())
            })
            .filter(|r| !r.is_empty())
            .ok_or_else(|| {
                anyhow!(
                    "No AWS region is set. Pass --aws-region, set AWS_REGION, or write `region` in {}.",
                    path.display()
                )
            })?;
        check_region(&region)?;
        cli.region = Some(region.clone());
        let owner = OnceLock::new();
        if let Some(id) = opts.owner_id {
            if !is_valid_owner_id(&id) {
                bail!(
                    "Invalid owner id {id:?}: expected 8 to 64 alphanumeric, `-`, or `_` characters."
                );
            }
            let _ = owner.set(id);
        }
        Ok(Self {
            config,
            config_path: path,
            region,
            cli,
            session_plugin: opts
                .session_plugin
                .unwrap_or_else(|| "session-manager-plugin".into()),
            hourly_usd: opts.hourly_usd,
            ledger: BudgetLedger::new(
                opts.budget_ledger
                    .unwrap_or_else(|| BUDGET_LEDGER_FILE.into()),
            ),
            owner,
            event_offsets: Mutex::default(),
            swept: Mutex::default(),
        })
    }

    /// Random installation-scoped owner id used in `LemmataOwner` instance and volume tags.
    pub fn owner_id(&self) -> Result<String> {
        if let Some(id) = self.owner.get() {
            return Ok(id.clone());
        }
        let id = load_or_create_owner_id(&self.config_path)?;
        let _ = self.owner.set(id.clone());
        Ok(self.owner.get().cloned().unwrap_or(id))
    }

    /// Path where detached job metadata for `job_id` is stored beside `providers.toml`.
    pub fn detached_job_path(&self, job_id: &str) -> Result<PathBuf> {
        check_name("job id", job_id, "_.-", 64)?;
        let dir = match self.config_path.parent() {
            Some(d) if !d.as_os_str().is_empty() => d,
            _ => Path::new("."),
        };
        Ok(dir.join("jobs").join(format!("{job_id}.json")))
    }

    /// Chooses the instance type for `spec` and returns `(instance_type, one_line_rationale)`.
    pub fn explain_instance(&self, spec: &JobHardwareSpec) -> Result<(String, String)> {
        let (chosen, rationale) = sizing::explain_choice(spec, &self.config.default_instance_type)?;
        check_instance_type(&chosen)?;
        Ok((chosen, rationale))
    }

    pub fn config(&self) -> &AwsConfig {
        &self.config
    }

    pub fn region(&self) -> &str {
        &self.region
    }

    /// The budget ledger of this provider's launches.
    pub fn budget(&self) -> &BudgetLedger {
        &self.ledger
    }

    /// Asks AWS who the credentials belong to.
    pub fn identity(&self) -> Result<Identity> {
        let v = self.cli.json(&["sts", "get-caller-identity"]).context(
            "lemmata cannot use your AWS account. Check your credentials with `aws sts get-caller-identity`, or name a profile with --aws-profile",
        )?;
        Ok(Identity {
            account: text(&v, "/Account"),
            arn: text(&v, "/Arn"),
        })
    }

    /// Credentials whose URLs work for the next `secs` seconds. A URL never outlives the session that
    /// signed it.
    fn signing_credentials(&self, secs: u64) -> Result<Credentials> {
        let c = self.cli.credentials()?;
        let mins = |s: u64| s.div_ceil(60);
        match c.expires_at {
            Some(at) if at < now_secs() + secs => bail!(
                "Your AWS session ends in {} minutes, and a worker without a role needs it for {} minutes, which is its time limit and {} minutes more. Refresh the session (for example with `aws sso login`), or set a lower --max-hours.",
                mins(at.saturating_sub(now_secs())),
                mins(secs),
                mins(GRACE_SECS),
            ),
            None if c.session_token.is_some() => bail!(
                "Your AWS session does not say when it ends, and a worker without a role needs it until its time limit. Set AWS_CREDENTIAL_EXPIRATION to the end of the session, such as 2027-01-31T12:00:00Z, or use --aws-profile."
            ),
            _ => Ok(c),
        }
    }

    /// A signed URL only works in the region of its bucket.
    fn check_bucket_region(&self) -> Result<()> {
        let bucket = self.bucket()?;
        let answer = self
            .cli
            .json(&["s3api", "get-bucket-location", "--bucket", bucket]);
        let region = match answer.as_ref().map(|v| v.get("LocationConstraint")) {
            Ok(Some(Value::String(region))) => region.as_str(),
            Ok(Some(Value::Null)) => "us-east-1",
            // An account may refuse this question. Then the worker finds out.
            _ => return Ok(()),
        };
        if region != self.region {
            bail!(
                "The bucket {bucket} is in {region}, and workers without a role need a bucket in their own region, {}. Set another bucket or region.",
                self.region
            );
        }
        Ok(())
    }

    // ---- S3 -------------------------------------------------------------------------------------

    fn bucket(&self) -> Result<&str> {
        self.config.s3_bucket.as_deref().ok_or_else(|| {
            anyhow!(
                "No S3 bucket is set. Run `lemmata provider aws init`, or pass --aws-s3-bucket."
            )
        })
    }

    /// `<prefix>/<rest>`
    fn key(&self, rest: &str) -> String {
        format!("{}/{rest}", self.config.s3_prefix)
    }

    fn uri(&self, key: &str) -> Result<String> {
        Ok(format!("s3://{}/{key}", self.bucket()?))
    }

    /// Stores `body` without a copy on disk or in the process list. It is encrypted at rest.
    fn put_bytes(&self, key: &str, body: &[u8]) -> Result<()> {
        let uri = self.uri(key)?;
        self.cli.run(
            &[
                "s3",
                "cp",
                "-",
                &uri,
                "--only-show-errors",
                "--sse",
                "AES256",
            ],
            body,
        )?;
        Ok(())
    }

    fn put_file(&self, key: &str, path: &Path) -> Result<()> {
        let (from, uri) = (path.display().to_string(), self.uri(key)?);
        self.cli.run_with_timeout(
            &["s3", "cp", &from, &uri, "--only-show-errors"],
            &[],
            TRANSFER_CLI_TIMEOUT,
        )?;
        Ok(())
    }

    /// The object, or `None` when there is none.
    fn read_object(&self, key: &str) -> Result<Option<Vec<u8>>> {
        let uri = self.uri(key)?;
        match self
            .cli
            .run(&["s3", "cp", &uri, "-", "--only-show-errors"], &[])
        {
            Ok(body) => Ok(Some(body)),
            Err(e) if e.is(&["404", "NoSuchKey"]) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Reads only bytes from `offset` onward using `s3api get-object --range bytes=<offset>-`.
    /// Returns `Ok(None)` if the object does not exist yet, and `Ok(Some(Vec::new()))` when S3
    /// returns `416 InvalidRange` (unchanged length or empty object).
    fn read_object_range(&self, key: &str, offset: u64) -> Result<Option<Vec<u8>>> {
        let bucket = self.bucket()?;
        let range = format!("bytes={offset}-");
        let tmp = TempFile(std::env::temp_dir().join(format!(
            "lemmata-s3-{}-{}.part",
            std::process::id(),
            unique_id()
        )));
        let outfile = tmp.0.display().to_string();
        let meta = match self.cli.json(&[
            "s3api",
            "get-object",
            "--bucket",
            bucket,
            "--key",
            key,
            "--range",
            &range,
            &outfile,
        ]) {
            Ok(meta) => meta,
            Err(e) if e.is(&["404", "NoSuchKey"]) => return Ok(None),
            Err(e) if e.is(&["416", "InvalidRange"]) => return Ok(Some(Vec::new())),
            Err(e) => return Err(e.into()),
        };
        let bytes = std::fs::read(&tmp.0)
            .with_context(|| format!("Cannot read downloaded range for {key}"))?;
        // Per RFC 9110 §14.4 / S3 GetObject:
        // - HTTP 206 Partial Content carries `ContentRange: "bytes <start>-<end>/<total>"`.
        // - HTTP 200 OK (e.g. a proxy ignoring Range) omits `ContentRange` and sends from byte 0.
        let start = match meta["ContentRange"].as_str() {
            Some(cr) => parse_content_range_start(cr).with_context(|| {
                format!("Unexpected ContentRange {cr:?} when reading {key} from byte {offset}")
            })?,
            None => 0,
        };
        if start > offset {
            bail!(
                "S3 returned ContentRange starting at byte {start}, past requested offset {offset} for {key}."
            );
        }
        let skip = usize::try_from(offset - start)
            .unwrap_or(usize::MAX)
            .min(bytes.len());
        if skip > 0 {
            return Ok(Some(bytes[skip..].to_vec()));
        }
        Ok(Some(bytes))
    }

    fn remove(&self, key: &str) -> Result<()> {
        let uri = self.uri(key)?;
        self.cli
            .run(&["s3", "rm", &uri, "--only-show-errors"], &[])?;
        Ok(())
    }

    fn worker_status(&self, job_id: &str) -> Result<Option<WorkerStatus>> {
        let key = self.key(&format!("jobs/{job_id}/live/status.json"));
        let Some(body) = self.read_object(&key)? else {
            return Ok(None);
        };
        // A terminal shows the reason, and the error, which quotes what is not valid.
        let mut status: WorkerStatus = serde_json::from_slice(&body)
            .map_err(|e| anyhow!(clean(&e.to_string())))
            .with_context(|| format!("The status of job {job_id} is not valid"))?;
        status.reason = clean(&status.reason);
        Ok(Some(status))
    }

    /// Deletes what only the start of a launch needed and nobody else may read: the tokens, and the
    /// worker script, which may hold signed URLs. A worker with a role deletes its tokens itself,
    /// and this covers one that could not.
    fn sweep(&self, launch_id: &str, job_ids: &[String]) -> Result<()> {
        if launch_id.is_empty() {
            return Ok(());
        }
        let tokens = job_ids.iter().map(|id| self.token_key(id));
        for key in tokens.chain([self.script_key(launch_id)]) {
            if self.swept.lock().unwrap().contains(&key) {
                continue;
            }
            self.remove(&key).with_context(|| {
                format!("Delete the object {key} yourself, because it may hold a secret")
            })?;
            self.swept.lock().unwrap().insert(key);
        }
        Ok(())
    }

    fn script_key(&self, launch_id: &str) -> String {
        self.key(&format!("launches/{launch_id}/worker.sh"))
    }

    fn token_key(&self, job_id: &str) -> String {
        self.key(&format!("jobs/{job_id}/.hf_token.enc"))
    }

    fn boot_log_key(&self, launch_id: &str) -> String {
        self.key(&format!("launches/{launch_id}/boot.log"))
    }

    // ---- EC2 ------------------------------------------------------------------------------------

    fn describe(&self, by: &[(&str, &[&str])]) -> Result<Vec<Instance>, AwsError> {
        let out = self
            .cli
            .json(&["ec2", "describe-instances", "--filters", &filters(by)])?;
        Ok(list(&out, "Reservations")
            .iter()
            .flat_map(|r| list(r, "Instances"))
            .map(Instance::new)
            .collect())
    }

    fn managed(&self) -> Result<Vec<Instance>, AwsError> {
        self.describe(&[("tag:ManagedBy", &["lemmata"])])
    }

    /// Terminates instances. Nothing else does, and it checks the tag of each one itself.
    fn terminate(&self, instances: &[&Instance]) -> Result<()> {
        if let Some(i) = instances.iter().find(|i| !i.is_managed()) {
            bail!(
                "Instance {} does not have the tag ManagedBy=lemmata, so lemmata does not stop it.",
                i.id
            );
        }
        if instances.is_empty() {
            return Ok(());
        }
        let mut args = vec!["ec2", "terminate-instances", "--instance-ids"];
        args.extend(instances.iter().map(|i| i.id.as_str()));
        self.cli.json(&args)?;
        Ok(())
    }

    /// The On-Demand price of an instance type in the configured region.
    fn on_demand_usd(&self, instance_type: &str) -> Result<f64> {
        let given = self.hourly_usd.iter().find(|(t, _)| t == instance_type);
        if let Some((_, usd)) = given {
            return Ok(*usd);
        }
        ON_DEMAND_USD
            .iter()
            .find(|(t, _)| *t == instance_type)
            .filter(|_| PRICED_REGIONS.contains(&self.region.as_str()))
            .map(|(_, usd)| *usd)
            .ok_or_else(|| {
                anyhow!(
                    "The On-Demand price of {instance_type} in {} is not known, so its cost cannot be limited. Give it, for example --aws-hourly-usd {instance_type}=1.23. See https://aws.amazon.com/ec2/pricing/on-demand/",
                    self.region
                )
            })
    }

    /// Current Spot price per hour by availability zone. Zones without the type are absent.
    fn spot_usd(&self, instance_type: &str) -> Result<BTreeMap<String, f64>, AwsError> {
        let out = self.cli.json(&[
            "ec2",
            "describe-spot-price-history",
            "--instance-types",
            instance_type,
            "--product-descriptions",
            "Linux/UNIX",
            "--start-time",
            &format_utc_secs(now_secs()),
        ])?;
        let mut prices = BTreeMap::new();
        for p in list(&out, "SpotPriceHistory") {
            if let Ok(usd) = text(p, "/SpotPrice").parse::<f64>()
                && usd > 0.0
            {
                // More than one entry: a price change. Take the higher one.
                let old = prices.entry(text(p, "/AvailabilityZone")).or_insert(usd);
                *old = old.max(usd);
            }
        }
        Ok(prices)
    }

    /// The newest of Amazon's own GPU images, with a root volume that is deleted with the instance.
    fn image(&self) -> Result<Image> {
        let out = self.cli.json(&[
            "ec2",
            "describe-images",
            "--owners",
            "amazon",
            "--filters",
            &filters(&[
                ("name", &IMAGE_NAMES),
                ("state", &["available"]),
                ("architecture", &["x86_64"]),
            ]),
        ])?;
        let images = list(&out, "Images");
        let image = IMAGE_NAMES
            .iter()
            .find_map(|name| {
                let stem = name.trim_end_matches('?');
                images
                    .iter()
                    .filter(|i| text(i, "/Name").starts_with(stem))
                    .max_by_key(|i| text(i, "/CreationDate"))
            })
            .ok_or_else(|| {
                anyhow!(
                    "Amazon's GPU image was not found in {}. Looked for: {}",
                    self.region,
                    IMAGE_NAMES.join("; ")
                )
            })?;
        let root = text(image, "/RootDeviceName");
        let snapshot_gb = list(image, "BlockDeviceMappings")
            .iter()
            .find(|d| d["DeviceName"] == root.as_str())
            .and_then(|d| d.pointer("/Ebs/VolumeSize")?.as_u64())
            .unwrap_or(0);
        let disks = json!([{
            "DeviceName": root,
            "Ebs": {
                "VolumeSize": (snapshot_gb + 40).max(120),
                "VolumeType": "gp3",
                "DeleteOnTermination": true,
            },
        }]);
        Ok(Image {
            id: text(image, "/ImageId"),
            disks: disks.to_string(),
        })
    }

    fn security_group(&self) -> Result<&str> {
        self.config.security_group_id.as_deref().ok_or_else(|| {
            anyhow!("No security group is set. Run `lemmata provider aws init`, or pass --aws-sg.")
        })
    }

    /// Where a worker may start: the configured subnets, else the public ones of the security
    /// group's VPC. Each is checked for a way out to the internet.
    fn subnets(&self) -> Result<Vec<Subnet>> {
        let chosen = &self.config.subnet_ids;
        let out = if chosen.is_empty() {
            let sg = self.security_group()?;
            let group = self
                .cli
                .json(&["ec2", "describe-security-groups", "--group-ids", sg])?;
            let vpc = text(&group, "/SecurityGroups/0/VpcId");
            self.cli.json(&[
                "ec2",
                "describe-subnets",
                "--filters",
                &filters(&[
                    ("vpc-id", &[&vpc]),
                    ("map-public-ip-on-launch", &["true"]),
                    ("state", &["available"]),
                ]),
            ])?
        } else {
            let mut args = vec!["ec2", "describe-subnets", "--subnet-ids"];
            args.extend(chosen.iter().map(String::as_str));
            self.cli.json(&args)?
        };
        let found = list(&out, "Subnets");
        if found.is_empty() {
            bail!(
                "The security group's VPC has no public subnet. Set `subnet_ids` to a subnet with a route to the internet."
            );
        }
        let vpc = text(&found[0], "/VpcId");
        // An account may refuse this question. Then the launch finds out.
        let routes = self
            .cli
            .json(&[
                "ec2",
                "describe-route-tables",
                "--filters",
                &filters(&[("vpc-id", &[&vpc])]),
            ])
            .ok();
        Ok(found
            .iter()
            .map(|s| {
                let id = text(s, "/SubnetId");
                let public_ip = s["MapPublicIpOnLaunch"] == true;
                Subnet {
                    problem: routes
                        .as_ref()
                        .and_then(|r| no_way_out(&id, public_ip, list(r, "RouteTables"))),
                    zone: text(s, "/AvailabilityZone"),
                    id,
                }
            })
            .collect())
    }

    /// Everything about a submit that needs no AWS request: names, arguments, bundles, prices.
    fn plan(&self, jobs: &[RemoteJobSpec], pack: PackMode) -> Result<Vec<Launch>> {
        if jobs.is_empty() {
            bail!("There is no job to launch.");
        }
        for job in jobs {
            check_name("job name", &job.name, "_.-", 128)?;
            worker::check_train_args(&job.train_args)?;
            check_bundle(&job.bundle_tar)?;
            for earlier in &job.resume_from {
                check_name("job id", earlier, "_.-", 64)?;
            }
        }
        let types: Vec<String> = jobs
            .iter()
            .map(|j| self.instance_type(&j.hardware))
            .collect::<Result<_>>()?;
        let specs: Vec<&JobHardwareSpec> = jobs.iter().map(|j| &j.hardware).collect();
        sizing::pack_jobs(&specs, &types, pack)?
            .into_iter()
            .map(|group| {
                let single = &types[group[0]];
                let instance_type = match group.len() {
                    1 => single.clone(),
                    _ => sizing::box_for(single).unwrap_or(single).to_string(),
                };
                Ok(Launch {
                    id: format!("launch-{}", unique_id()),
                    job_ids: group
                        .iter()
                        .map(|&i| {
                            let name: String = jobs[i].name.chars().take(47).collect();
                            format!("{name}-{}", &unique_id()[..8])
                        })
                        .collect(),
                    jobs: group,
                    on_demand_usd: self.on_demand_usd(&instance_type)?,
                    instance_type,
                })
            })
            .collect()
    }

    fn instance_type(&self, spec: &JobHardwareSpec) -> Result<String> {
        let (t, _) = self.explain_instance(spec)?;
        Ok(t)
    }

    /// Stores the bundles and the worker script of a launch, and returns its user data.
    fn stage(&self, l: &Launch, jobs: &[RemoteJobSpec], site: &Site) -> Result<String> {
        let mut rows = Vec::new();
        let mut objects: Vec<(&str, String)> = Vec::new();
        for (slot, (&i, job_id)) in l.jobs.iter().zip(&l.job_ids).enumerate() {
            let job = &jobs[i];
            let key = |name: &str| self.key(&format!("jobs/{job_id}/{name}"));
            let bundle_key = key("bundle.tar.gz");
            self.put_file(&bundle_key, &job.bundle_tar)?;
            // A job that stopped before its own first checkpoint has none, but the one before may.
            let mut resume_key = None;
            let mut extra_resume_reads = Vec::new();
            for prev_id in &job.resume_from {
                let first_part = self.checkpoint_key(prev_id);
                if self.object_exists(&first_part)? {
                    resume_key = Some(first_part);
                    let meta_key = self.checkpoint_parts_key(prev_id);
                    if let Some(meta) = self.read_object(&meta_key)? {
                        extra_resume_reads.push(meta_key);
                        let parts = std::str::from_utf8(&meta)
                            .ok()
                            .and_then(|s| s.split_whitespace().next())
                            .and_then(|n| n.parse::<u32>().ok())
                            .unwrap_or(1)
                            .clamp(1, worker::MAX_CHECKPOINT_PARTS);
                        for part in 1..parts {
                            extra_resume_reads.push(self.checkpoint_part_key(prev_id, part));
                        }
                    }
                    break;
                }
            }
            let token_key = match &job.hf_token {
                Some(token) => {
                    let key = self.token_key(job_id);
                    self.put_bytes(&key, token.expose().as_bytes())?;
                    Some(key)
                }
                None => None,
            };
            let reads = [Some(bundle_key), resume_key.clone(), token_key.clone()];
            objects.extend(
                reads
                    .into_iter()
                    .flatten()
                    .chain(extra_resume_reads)
                    .map(|k| ("GET", k)),
            );
            let live = ["status.json", "events.jsonl", "train.log"];
            objects.extend(live.map(|name| ("PUT", key(&format!("live/{name}")))));
            objects.push(("PUT", self.checkpoint_parts_key(job_id)));
            objects.extend(
                (0..worker::MAX_CHECKPOINT_PARTS)
                    .map(|part| ("PUT", self.checkpoint_part_key(job_id, part))),
            );
            objects.extend(
                (0..worker::MAX_ARTIFACT_PARTS)
                    .map(|part| ("PUT", key(&format!("artifacts.tar.{part:02}")))),
            );
            rows.push(WorkerJob {
                job_id: job_id.clone(),
                gpu: (l.jobs.len() > 1).then_some(slot),
                bundle_sha256: file_sha256_hex(&job.bundle_tar)?,
                resume_key,
                token_key,
                train_args: job.train_args.clone(),
            });
        }
        let bucket = self.bucket()?;
        let links = |objects: &[(&str, String)]| match &site.credentials {
            Some(c) => objects
                .iter()
                .map(|(method, key)| {
                    let life = site.ttl_mins * 60 + GRACE_SECS;
                    let url = object_url(c, &self.region, bucket, method, key, now_secs(), life);
                    format!("{method} {key} {url}\n")
                })
                .collect(),
            None => String::new(),
        };
        let access = |links| match &site.credentials {
            Some(_) => Access::Links(links),
            None => Access::Role { bucket },
        };
        let keep_warm = if site.opts.keep_warm {
            self.config.idle_shutdown_mins
        } else {
            0
        };
        let for_jobs = links(&objects);
        let script =
            worker::worker_script(&self.config.s3_prefix, &rows, keep_warm, &access(&for_jobs))?;
        let (script_key, boot_log_key) = (self.script_key(&l.id), self.boot_log_key(&l.id));
        self.put_bytes(&script_key, script.as_bytes())?;
        // The user data can be read with ec2:DescribeInstanceAttribute, so it only holds the way to
        // the script, which is deleted at the first heartbeat.
        let for_boot = links(&[("GET", script_key.clone()), ("PUT", boot_log_key.clone())]);
        worker::user_data(
            site.ttl_mins,
            &self.region,
            &boot_log_key,
            &script_key,
            &sha256_hex(script.as_bytes()),
            &access(&for_boot),
        )
    }

    fn checkpoint_key(&self, job_id: &str) -> String {
        self.checkpoint_part_key(job_id, 0)
    }

    fn checkpoint_part_key(&self, job_id: &str, part: u32) -> String {
        self.key(&format!("checkpoints/{job_id}/last.tar.{part:02}"))
    }

    fn checkpoint_parts_key(&self, job_id: &str) -> String {
        self.key(&format!("checkpoints/{job_id}/last.parts"))
    }

    /// Whether a deleted object stays in the bucket as an old version. An account may refuse this
    /// question.
    fn is_versioned(&self) -> Result<bool> {
        let bucket = self.bucket()?;
        let ask = ["s3api", "get-bucket-versioning", "--bucket", bucket];
        Ok(self.cli.json(&ask)?["Status"] == "Enabled")
    }

    fn object_exists(&self, key: &str) -> Result<bool> {
        let bucket = self.bucket()?;
        match self
            .cli
            .json(&["s3api", "head-object", "--bucket", bucket, "--key", key])
        {
            Ok(_) => Ok(true),
            Err(e) if e.is(&["404", "NoSuchKey", "NotFound"]) => Ok(false),
            Err(e) => Err(e.into()),
        }
    }

    /// Starts one instance: Spot in the cheapest zone first, then the other zones. On-Demand only
    /// follows when Spot has no capacity or costs more than On-Demand.
    fn start(&self, l: &Launch, site: &Site, user_data: &str) -> Result<Instance, LaunchError> {
        let mut markets = Vec::new();
        if site.spot {
            // Without this answer, the On-Demand price stands in: Spot never costs more.
            markets.push(self.spot_usd(&l.instance_type).unwrap_or_default());
        }
        if !site.spot || self.config.spot_fallback_on_demand {
            markets.push(BTreeMap::new());
        }
        let mut last = None;
        for (m, spot_usd) in markets.iter().enumerate() {
            let spot = site.spot && m == 0;
            let mut subnets: Vec<&Subnet> = site
                .subnets
                .iter()
                .filter(|s| s.problem.is_none())
                .collect();
            let usd = |s: &Subnet| spot_usd.get(&s.zone).copied().unwrap_or(l.on_demand_usd);
            subnets.sort_by(|a, b| usd(a).total_cmp(&usd(b)));
            for (n, subnet) in subnets.iter().enumerate() {
                let attempt = Attempt {
                    subnet,
                    spot,
                    hourly_usd: usd(subnet),
                    token: format!("{}-{}{n}", l.id, if spot { "spot" } else { "od" }),
                };
                match self.run_instances(l, site, &attempt, user_data) {
                    Ok(i) => return Ok(i),
                    Err(e) if e.may_run => return Err(e),
                    Err(e) if e.error.is(&["SpotMaxPriceTooLow"]) => {
                        last = Some(e);
                        break;
                    }
                    // No room here, or this zone does not have the type: the next zone may.
                    Err(e)
                        if e.error.is(&[
                            "InsufficientInstanceCapacity",
                            "InsufficientFreeAddressesInSubnet",
                            "UnfulfillableCapacity",
                            "Unsupported",
                        ]) =>
                    {
                        last = Some(e);
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        Err(last.unwrap_or_else(|| LaunchError {
            error: AwsError {
                code: None,
                message: "No subnet is left to start an instance in.".to_string(),
            },
            may_run: false,
        }))
    }

    fn run_instances(
        &self,
        l: &Launch,
        site: &Site,
        request: &Attempt,
        user_data: &str,
    ) -> Result<Instance, LaunchError> {
        let refused = |message: String| LaunchError {
            error: AwsError {
                code: None,
                message,
            },
            may_run: false,
        };
        let group = self.security_group().map_err(|e| refused(e.to_string()))?;
        let owner = self.owner_id().map_err(|e| refused(e.to_string()))?;
        let expires = now_secs() + BOOT_SECS + site.ttl_mins * 60;
        let tags = json!([
            {"Key": "Name", "Value": format!("lemmata {}", l.job_ids[0])},
            {"Key": "ManagedBy", "Value": "lemmata"},
            {"Key": OWNER_TAG, "Value": owner},
            {"Key": JOBS_TAG, "Value": l.job_ids.join(" ")},
            {"Key": LAUNCH_TAG, "Value": l.id},
            {"Key": EXPIRES_TAG, "Value": expires.to_string()},
            {"Key": HOURLY_TAG, "Value": request.hourly_usd.to_string()},
        ]);
        let mut tagged = vec!["instance", "volume"];
        if request.spot {
            tagged.push("spot-instances-request");
        }
        let tags: Vec<Value> = tagged
            .iter()
            .map(|kind| json!({"ResourceType": kind, "Tags": tags}))
            .collect();
        let tags = Value::from(tags).to_string();
        // Spot never costs more than the price that the budget reserved.
        let market = json!({
            "MarketType": "spot",
            "SpotOptions": {
                "MaxPrice": l.on_demand_usd.to_string(),
                "SpotInstanceType": "one-time",
                "InstanceInterruptionBehavior": "terminate",
            },
        })
        .to_string();
        let profile = self.config.instance_profile.as_deref().unwrap_or_default();
        let role = match profile.starts_with("arn:") {
            true => format!("Arn={profile}"),
            false => format!("Name={profile}"),
        };
        let mut args = vec![
            "ec2",
            "run-instances",
            "--image-id",
            &site.image.id,
            "--instance-type",
            &l.instance_type,
            "--count",
            "1",
            "--client-token",
            &request.token,
            "--subnet-id",
            &request.subnet.id,
            "--security-group-ids",
            group,
            "--instance-initiated-shutdown-behavior",
            "terminate",
            "--metadata-options",
            "HttpTokens=required,HttpPutResponseHopLimit=1,HttpEndpoint=enabled",
            "--block-device-mappings",
            &site.image.disks,
            "--tag-specifications",
            &tags,
            "--user-data",
            "file:///dev/stdin",
        ];
        if !profile.is_empty() {
            args.extend(["--iam-instance-profile", &role]);
        }
        if request.spot {
            args.extend(["--instance-market-options", &market]);
        }
        let mut attempt = 1;
        loop {
            let error = match self.cli.json_with(&args, user_data.as_bytes()) {
                Ok(v) => {
                    let i = Instance::new(&v["Instances"][0]);
                    if !i.id.is_empty() {
                        return Ok(i);
                    }
                    AwsError {
                        code: None,
                        message: "`aws ec2 run-instances` did not name an instance".to_string(),
                    }
                }
                Err(e) => e,
            };
            // A new instance profile takes some seconds to reach EC2.
            let too_new = error.message.contains("Invalid IAM Instance Profile");
            if !error.is_unclear() && !(too_new && attempt < 8) {
                return Err(LaunchError {
                    error,
                    may_run: false,
                });
            }
            if attempt < 4 || too_new {
                attempt += 1;
                std::thread::sleep(site.opts.poll_every);
                continue;
            }
            // The request may have worked although no answer came: look for its token.
            return match self.describe(&[("client-token", &[&request.token])]) {
                Ok(found) if !found.is_empty() => Ok(found.into_iter().next().unwrap()),
                _ => Err(LaunchError {
                    error,
                    may_run: true,
                }),
            };
        }
    }

    /// Undoes a submit that failed half way, and says in the error what it did.
    fn roll_back(
        &self,
        error: anyhow::Error,
        launches: &[Launch],
        started: &[Instance],
        may_run: Option<&str>,
    ) -> anyhow::Error {
        let mut notes = Vec::new();
        for l in launches {
            let instance = started.iter().find(|i| i.tag(LAUNCH_TAG) == l.id);
            let closed = match instance {
                Some(i) => match self.terminate(&[i]) {
                    Ok(()) => {
                        notes.push(format!("Terminated {}, which this call had started.", i.id));
                        let secs = now_secs().saturating_sub(i.launched_at);
                        self.ledger.settle(&l.id, Some(secs)).map(|_| ())
                    }
                    Err(e) => {
                        notes.push(format!(
                            "{} STILL RUNS, because it could not be terminated ({e:#}). Stop it with `lemmata provider aws kill {}`.",
                            i.id, i.id
                        ));
                        Ok(())
                    }
                },
                None if may_run == Some(l.id.as_str()) => {
                    notes.push(format!(
                        "AWS gave no clear answer to {}, so an instance may still start. Its budget stays reserved. Check with `lemmata provider aws ls`.",
                        l.id
                    ));
                    Ok(())
                }
                None => self.ledger.release(&l.id),
            };
            if let Err(e) = closed {
                notes.push(format!("{e:#}"));
            }
            // The launch may have stored tokens and signed URLs.
            let jobs = l.job_ids.iter().map(|id| format!("jobs/{id}/"));
            for dir in jobs.chain([format!("launches/{}/", l.id)]) {
                if let Err(e) = self.remove_all(&dir) {
                    notes.push(format!(
                        "The files in {} are still in S3 ({e:#}).",
                        self.key(&dir)
                    ));
                }
            }
        }
        match notes.is_empty() {
            true => error,
            false => error.context(notes.join(" ")),
        }
    }

    /// Deletes every object under `<prefix>/<rest>`, which ends with a slash.
    fn remove_all(&self, rest: &str) -> Result<()> {
        let uri = self.uri(&self.key(rest))?;
        self.cli.run(
            &["s3", "rm", &uri, "--recursive", "--only-show-errors"],
            &[],
        )?;
        Ok(())
    }

    // ---- Budget ---------------------------------------------------------------------------------

    /// Closes the reservations of launches that ended, and finds the instances of launches whose
    /// record was lost in a crash.
    fn reconcile(&self) -> Result<()> {
        let mut open = self.ledger.reservations()?;
        open.retain(|r| r.is_open() && r.region == self.region);
        if open.is_empty() {
            return Ok(());
        }
        let instances = self.managed()?;
        for r in &open {
            let instance = instances.iter().find(|i| i.tag(LAUNCH_TAG) == r.id);
            if self.close(r, instance)? {
                self.sweep(&r.id, &r.job_ids)?;
            }
        }
        Ok(())
    }

    /// Settles one reservation if its launch is over. Without proof of the billed time, the amount
    /// stays reserved until the time limit has passed, and then it counts in full.
    fn close(&self, r: &Reservation, instance: Option<&Instance>) -> Result<bool> {
        let now = now_secs();
        let started = r.launched_at.unwrap_or(r.created_at);
        let limit = started + r.max_secs + GRACE_SECS;
        let Some(i) = instance else {
            if now <= limit {
                // EC2 forgets a terminated instance after about an hour, but its worker's last
                // report stays.
                if r.state != ReservationState::Launched {
                    return Ok(false);
                }
                return match self.last_report(&r.job_ids)? {
                    Some(at) => {
                        let secs = (at + GRACE_SECS / 2).min(now).saturating_sub(started);
                        self.ledger.settle(&r.id, Some(secs)).map(|_| true)
                    }
                    None => Ok(false),
                };
            }
            return self.give_up(r).map(|_| true);
        };
        if r.state != ReservationState::Launched {
            let usd = i.hourly_usd().unwrap_or(r.hourly_usd);
            // This only fails when another process closed the reservation, and then it stays so.
            let _ = self.ledger.launched(&r.id, &i.id, i.launched_at, usd);
        }
        if !i.has_ended() {
            return Ok(false);
        }
        let end = match i.ended_at {
            Some(at) => at,
            None => match self.last_report(&r.job_ids)? {
                Some(at) => (at + GRACE_SECS / 2).min(now),
                None => now,
            },
        };
        let secs = end.saturating_sub(i.launched_at);
        self.ledger.settle(&r.id, Some(secs)).map(|_| true)
    }

    /// Closes a launch without an instance, and returns what it counts: all that was reserved.
    fn give_up(&self, r: &Reservation) -> Result<f64> {
        match r.state {
            // AWS was never asked, and `begin_launch` refuses a released reservation.
            ReservationState::Reserved => self.ledger.release(&r.id).map(|()| 0.0),
            _ => self.ledger.settle(&r.id, None),
        }
    }

    /// Jobs of open launches that have the name of one of `jobs`, but reported their end. The others
    /// may still run: a process that dies before AWS answers its launch leaves no `remote_job.json`,
    /// but the reservation names the job.
    fn ended_jobs(&self, jobs: &[RemoteJobSpec]) -> Result<Vec<String>> {
        let mut ended = Vec::new();
        for r in self.ledger.reservations()?.iter().filter(|r| r.is_open()) {
            for (name, job_id) in r.names.iter().zip(&r.job_ids) {
                if jobs.iter().any(|j| j.name == *name)
                    && self
                        .worker_status(job_id)?
                        .is_some_and(|s| s.state.is_final())
                {
                    ended.push(job_id.clone());
                }
            }
        }
        Ok(ended)
    }

    /// When the last of `job_ids` ended, if every one of them reported its end.
    fn last_report(&self, job_ids: &[String]) -> Result<Option<u64>> {
        let mut last = None;
        for id in job_ids {
            match self.worker_status(id)? {
                Some(s) if s.state.is_final() => last = last.max(Some(s.updated_at)),
                _ => return Ok(None),
            }
        }
        Ok(last)
    }

    /// Terminates instances and settles their launches. An instance of another ledger has no
    /// reservation here, so its cost comes from its tags.
    fn stop(&self, instances: &[&Instance]) -> Result<Vec<Stopped>> {
        self.terminate(instances)?;
        let now = now_secs();
        let known = self.ledger.reservations()?;
        let stopped: Vec<Stopped> = instances
            .iter()
            .map(|i| {
                let secs = now.saturating_sub(i.launched_at);
                let launch = i.tag(LAUNCH_TAG);
                let cost_usd = if known.iter().any(|r| r.id == launch) {
                    Some(self.ledger.settle(launch, Some(secs))?)
                } else {
                    i.hourly_usd()
                        .map(|usd| (usd + INFRA_OVERHEAD_HOURLY_USD) * secs.max(60) as f64 / 3600.0)
                };
                Ok(Stopped {
                    instance_id: Some(i.id.clone()),
                    job_ids: i.job_ids(),
                    cost_usd,
                })
            })
            .collect::<Result<_>>()?;
        for i in instances {
            self.sweep(i.tag(LAUNCH_TAG), &i.job_ids())?;
        }
        Ok(stopped)
    }

    // ---- Commands -------------------------------------------------------------------------------

    /// The state of the setup: quotas, Spot prices, network, and the session plugin.
    pub fn status(&self) -> Result<AwsStatus> {
        let identity = self.identity()?;
        let mut warnings = Vec::new();
        let mut quota = |code: &str, name: &str| {
            let args = [
                "service-quotas",
                "get-service-quota",
                "--service-code",
                "ec2",
            ];
            match self
                .cli
                .json(&[&args[..], &["--quota-code", code]].concat())
            {
                Ok(v) => v.pointer("/Quota/Value").and_then(Value::as_f64),
                Err(e) => {
                    warnings.push(format!("The quota \"{name}\" is not known. {e}"));
                    None
                }
            }
        };
        let on_demand_vcpus = quota("L-DB2E81BA", "Running On-Demand G and VT instances");
        let spot_vcpus = quota("L-3819A6DF", "All G and VT Spot Instance Requests");
        for (vcpus, kind) in [(on_demand_vcpus, "On-Demand"), (spot_vcpus, "Spot")] {
            if vcpus.is_some_and(|v| v < 4.0) {
                warnings.push(format!(
                    "The {kind} quota for G instances is {} vCPUs, and a g6.xlarge needs 4. Ask for more in Service Quotas.",
                    vcpus.unwrap_or_default()
                ));
            }
        }
        let mut spot_usd = BTreeMap::new();
        for t in [
            "g5.xlarge",
            "g6.xlarge",
            "g6.12xlarge",
            "g6e.xlarge",
            "g6e.12xlarge",
        ] {
            match self.spot_usd(t) {
                Ok(zones) => {
                    if let Some(low) = zones.values().copied().reduce(f64::min) {
                        spot_usd.insert(t.to_string(), low);
                    }
                }
                Err(e) => warnings.push(e.to_string()),
            }
        }
        match self.bucket() {
            Ok(bucket) => match self.cli.json(&["s3api", "head-bucket", "--bucket", bucket]) {
                Ok(_) => warnings.extend(self.bucket_warnings()?),
                Err(e) => warnings.push(format!("The bucket {bucket} cannot be used. {e}")),
            },
            Err(e) => warnings.push(e.to_string()),
        }
        match self.subnets() {
            Ok(subnets) => warnings.extend(subnets.into_iter().filter_map(|s| s.problem)),
            Err(e) => warnings.push(format!("{e:#}")),
        }
        match self.config.instance_profile.as_deref() {
            Some("") => {
                let secs = (self.config.max_hours_default * 3600.0) as u64 + GRACE_SECS;
                let checks = [
                    self.check_bucket_region(),
                    self.signing_credentials(secs).map(|_| ()),
                ];
                warnings.extend(
                    checks
                        .into_iter()
                        .filter_map(|c| Some(format!("{:#}", c.err()?))),
                );
            }
            Some(_) => {}
            None => warnings.push("No worker role is set. Run `lemmata provider aws init`.".into()),
        }
        let session_manager_plugin = self.has_session_plugin();
        if !session_manager_plugin && self.config.instance_profile.as_deref() != Some("") {
            warnings.push(format!(
                "`session-manager-plugin` is not installed, so `attach` shows the log only. Install it: {PLUGIN_URL}"
            ));
        }
        Ok(AwsStatus {
            identity,
            region: self.region.clone(),
            bucket: self.config.s3_bucket.clone(),
            instance_profile: self.config.instance_profile.clone(),
            on_demand_vcpus,
            spot_vcpus,
            spot_usd,
            session_manager_plugin,
            warnings,
        })
    }

    fn has_session_plugin(&self) -> bool {
        Command::new(&self.session_plugin)
            .arg("--version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }

    /// What the job wrote to its log since `at`, which moves on. It comes from S3, so it works
    /// without a session, while the job runs and after it. Until the job trains, it is the log of
    /// the worker, which tells why a job never started.
    pub fn logs(&self, job_id: &str, at: &mut LogCursor) -> Result<LogChunk> {
        check_name("job id", job_id, "_.-", 64)?;
        let instances = self.managed()?;
        let instance = instances
            .iter()
            .find(|i| i.job_ids().iter().any(|id| id == job_id));
        // The state comes before the log: the end of the log is stored first.
        let status = self.worker_status(job_id)?;
        let ended =
            status.is_some_and(|s| s.state.is_final()) || !instance.is_some_and(Instance::can_work);

        let key = self.key(&format!("jobs/{job_id}/live/train.log"));
        let (body, start, seen) = match self.read_object(&key)? {
            Some(body) => {
                // Line 1 is the offset of the rest in the whole log.
                let line = body.iter().position(|b| *b == b'\n').unwrap_or(0);
                let start: usize = std::str::from_utf8(&body[..line])
                    .ok()
                    .and_then(|n| n.parse().ok())
                    .with_context(|| format!("The log of job {job_id} is not valid"))?;
                (body[line + 1..].to_vec(), start, &mut at.train)
            }
            None => {
                let launch = match instance {
                    Some(i) => Some(i.tag(LAUNCH_TAG).to_string()),
                    None => {
                        let known = self.ledger.reservations()?;
                        let of_job = |r: &Reservation| r.job_ids.iter().any(|id| id == job_id);
                        known.into_iter().find(of_job).map(|r| r.id)
                    }
                };
                let boot_log = launch.map(|id| self.read_object(&self.boot_log_key(&id)));
                let body = boot_log.transpose()?.flatten().unwrap_or_default();
                (body, 0, &mut at.boot)
            }
        };
        let mut new = body.get(seen.saturating_sub(start)..).unwrap_or_default();
        let mut until = start + body.len();
        // The end of a line that is still being written comes with the next chunk.
        if !ended {
            let whole = new.iter().rposition(|b| *b == b'\n').map_or(0, |at| at + 1);
            until -= new.len() - whole;
            new = &new[..whole];
        }
        *seen = until.max(*seen);
        let text = plain_lines(&String::from_utf8_lossy(new));
        Ok(LogChunk { text, ended })
    }

    /// How to open a shell on the job's instance.
    pub fn attach(&self, job_id: &str) -> Result<Attach> {
        check_name("job id", job_id, "_.-", 64)?;
        let instances = self.managed()?;
        let running = instances
            .iter()
            .find(|i| i.can_work() && i.job_ids().iter().any(|id| id == job_id));
        let Some(i) = running else {
            return Ok(Attach::LogOnly {
                reason: format!("No running instance has the job {job_id}."),
            });
        };
        if !i.has_role {
            return Ok(Attach::LogOnly {
                reason: "The worker has no role, so AWS cannot open a session to it.".to_string(),
            });
        }
        if !self.has_session_plugin() {
            return Ok(Attach::LogOnly {
                reason: format!(
                    "A session needs `session-manager-plugin`. Install it: {PLUGIN_URL}"
                ),
            });
        }
        let mut argv = vec![self.cli.program.display().to_string()];
        argv.extend(["ssm", "start-session", "--target", &i.id, "--region"].map(String::from));
        argv.push(self.region.clone());
        if let Some(p) = &self.cli.profile {
            argv.extend(["--profile".to_string(), p.clone()]);
        }
        Ok(Attach::Session { argv })
    }

    /// Terminates instances that lemmata started, and records what they cost.
    pub fn kill(&self, target: KillTarget) -> Result<Vec<Stopped>> {
        let found = match target {
            KillTarget::Instance(id) => {
                check_id("instance", id, "i-")?;
                self.describe(&[("instance-id", &[id])])?
            }
            _ => self.managed()?,
        };
        let mut chosen: Vec<&Instance> = found.iter().filter(|i| !i.has_ended()).collect();
        match target {
            KillTarget::Instance(id) if chosen.is_empty() => {
                bail!("No running instance has the id {id} in {}.", self.region)
            }
            KillTarget::Instance(_) => {}
            // An instance that only carries the ManagedBy tag may be somebody's own machine.
            KillTarget::All => {
                let owner = self.owner_id()?;
                chosen.retain(|i| !i.job_ids().is_empty() && i.owner() == Some(owner.as_str()));
            }
            KillTarget::AllOwners => chosen.retain(|i| !i.job_ids().is_empty()),
            KillTarget::Job(job_id) => {
                chosen.retain(|i| i.job_ids().iter().any(|id| id == job_id));
                let Some(i) = chosen.first() else {
                    return Ok(vec![self.forget(job_id)?]);
                };
                for other in i.job_ids().iter().filter(|id| *id != job_id) {
                    let status = self.worker_status(other)?;
                    if !status.is_some_and(|s| s.state.is_final()) {
                        bail!(
                            "Job {other} still runs on the same instance. To stop both, run `lemmata provider aws kill {}`.",
                            i.id
                        );
                    }
                }
            }
        }
        self.stop(&chosen)
    }

    /// Closes the launch of a job that has no instance: AWS never answered it, or EC2 forgot an
    /// instance that ended long ago. The job can be launched again then.
    fn forget(&self, job_id: &str) -> Result<Stopped> {
        self.reconcile()?;
        let region = &self.region;
        let all = self.ledger.reservations()?;
        let of_job = |r: &&Reservation| {
            r.is_open() && r.region == *region && r.job_ids.iter().any(|id| id == job_id)
        };
        let Some(r) = all.iter().find(of_job) else {
            bail!("No running instance has the job {job_id} in {region}.");
        };
        let age = now_secs().saturating_sub(r.created_at);
        if r.state != ReservationState::Reserved && age < VISIBLE_SECS {
            bail!(
                "No instance has the job {job_id} in {region} yet, but AWS was asked for one {age} seconds ago. Try again in {} minutes.",
                (VISIBLE_SECS - age).div_ceil(60)
            );
        }
        Ok(Stopped {
            instance_id: None,
            job_ids: r.job_ids.clone(),
            cost_usd: Some(self.give_up(r)?),
        })
    }

    /// [`ComputeProvider::gc`], which with `dry_run` only reports what it would terminate.
    /// Scopes to this installation's `LemmataOwner` tag by default; use [`Self::collect_owners`]
    /// with `all_owners = true` to include instances from other installations.
    pub fn collect(&self, older_than: Duration, dry_run: bool) -> Result<GcReport> {
        self.collect_owners(older_than, dry_run, false)
    }

    /// Garbage-collects expired or silent instances, optionally across all `LemmataOwner` tags.
    pub fn collect_owners(
        &self,
        older_than: Duration,
        dry_run: bool,
        all_owners: bool,
    ) -> Result<GcReport> {
        let now = now_secs();
        let owner = (!all_owners).then(|| self.owner_id()).transpose()?;
        let mut report = GcReport::default();
        let instances = self.managed()?;
        let mut doomed = Vec::new();
        for i in instances.iter().filter(|i| !i.has_ended()) {
            let jobs = i.job_ids();
            let age = now.saturating_sub(i.launched_at);
            let verdict = if jobs.is_empty() {
                Err("it was not started for a job. To stop it, name it: `kill <instance id>`")
            } else if let Some(ref my_owner) = owner
                && i.owner() != Some(my_owner.as_str())
            {
                match i.owner() {
                    Some(_) => {
                        Err("it belongs to another installation. Pass --all-owners to include it")
                    }
                    None => Err("it has no LemmataOwner tag. Pass --all-owners to include it"),
                }
            } else if i.expires_at().is_some_and(|at| now > at + GRACE_SECS) {
                Ok("it is past its time limit")
            } else if age <= older_than.as_secs() {
                Err("it is young, and within its time limit")
            } else {
                match self.silent_for(&jobs, now) {
                    // S3 did not answer: that says nothing about the worker.
                    None => Err("its heartbeat cannot be read, and it is within its time limit"),
                    Some(secs) if secs.min(age) > SILENT_SECS => Ok("its worker is silent"),
                    Some(_) => Err("its worker reports"),
                }
            };
            match verdict {
                Ok(why) => {
                    report.terminated.push((i.id.clone(), why.to_string()));
                    doomed.push(i);
                }
                Err(why) => report.kept.push((i.id.clone(), why.to_string())),
            }
        }
        if !dry_run {
            let open = || -> Result<usize> {
                Ok(self
                    .ledger
                    .reservations()?
                    .iter()
                    .filter(|r| r.is_open())
                    .count())
            };
            let before = open()?;
            self.stop(&doomed)?;
            self.reconcile()?;
            report.settled = before.saturating_sub(open()?);
        }
        Ok(report)
    }

    /// Seconds since the last report of any of `job_ids`: `u64::MAX` if none ever reported, `None`
    /// if that cannot be read.
    fn silent_for(&self, job_ids: &[String], now: u64) -> Option<u64> {
        let mut last = 0;
        for id in job_ids {
            if let Some(s) = self.worker_status(id).ok()? {
                last = last.max(s.updated_at);
            }
        }
        Some(if last == 0 {
            u64::MAX
        } else {
            now.saturating_sub(last)
        })
    }

    /// The update of one job, and the new byte offset in its `events.jsonl`.
    fn poll(
        &self,
        h: &JobHandle,
        instance: Option<&Instance>,
    ) -> Result<(JobTelemetryUpdate, u64)> {
        // The instance was read before the status: if it had ended by then, no later status comes.
        let status = self.worker_status(&h.job_id)?;
        let now = now_secs();
        let works = match instance {
            Some(i) => i.can_work(),
            // A new instance is not visible at once.
            None => now < h.launched_at + GRACE_SECS,
        };
        let non_empty = |s: &str| (!s.is_empty()).then(|| s.to_string());
        let (mut state, mut reason) = match &status {
            Some(s) if s.state.is_final() => (s.state, non_empty(&s.reason)),
            // Its own `shutdown` did not end it: it hangs, or never ran the user data. The caller
            // stops the instance of a job that has ended.
            _ if works && now > h.off_at() + GRACE_SECS => {
                (JobState::Interrupted, Some("time_limit".to_string()))
            }
            _ if works => match &status {
                Some(s) => (s.state, non_empty(&s.reason)),
                None => (JobState::Starting, None),
            },
            _ => self.why_gone(h, instance)?,
        };
        // `kill` ends a job just as Spot does, and a worker cannot tell them apart. While it installs
        // the software, both look like an error to it. EC2 knows.
        if let Some(told @ ("spot" | "worker_error")) = reason.as_deref() {
            let now = self.describe(&[("instance-id", &[&h.instance_id])])?;
            if told == "spot" && now.iter().any(Instance::was_stopped) {
                reason = Some(SOMEBODY.to_string());
            } else if now.iter().any(Instance::was_taken_by_spot) {
                (state, reason) = (JobState::Interrupted, Some("spot".to_string()));
            }
        }
        let mut events = Vec::new();
        let mut offset = self
            .event_offsets
            .lock()
            .unwrap()
            .get(&h.job_id)
            .copied()
            .unwrap_or(0);
        if status.is_some() {
            // The worker has read its secrets, for all of its jobs. If this fails, `cancel` tries
            // again and says so.
            let _ = self.sweep(&h.launch_id, std::slice::from_ref(&h.job_id));
            let key = self.key(&format!("jobs/{}/live/events.jsonl", h.job_id));
            let chunk = self.read_object_range(&key, offset)?.unwrap_or_default();
            // Advance only to the last complete `\n`-terminated line so neither a half-written
            // JSON line nor a split multi-byte UTF-8 sequence is ever consumed prematurely.
            let complete_len = chunk
                .iter()
                .rposition(|&b| b == b'\n')
                .map_or(0, |pos| pos + 1);
            events = chunk[..complete_len]
                .split_inclusive(|&b| b == b'\n')
                .map(|l| String::from_utf8_lossy(l).trim_end().to_string())
                .collect();
            offset += complete_len as u64;
        }
        let end = match (instance, &status) {
            (Some(i), _) if i.has_ended() => i.ended_at.unwrap_or(now),
            // It costs money until it ends, also past its time limit.
            (Some(_), _) => now,
            // EC2 forgets an ended instance after about an hour. The worker's last report stays.
            (None, Some(s)) if s.state.is_final() => s.updated_at + GRACE_SECS / 2,
            (None, _) => h.launched_at + h.max_secs + GRACE_SECS,
        };
        let uptime_secs = end.min(now).saturating_sub(h.launched_at);
        let hourly_usd =
            (h.hourly_usd + INFRA_OVERHEAD_HOURLY_USD) / h.jobs_on_instance.max(1) as f64;
        let update = JobTelemetryUpdate {
            name: h.name.clone(),
            job_id: h.job_id.clone(),
            state,
            reason,
            exit_code: status.as_ref().and_then(|s| s.exit_code),
            events,
            heartbeat_age_secs: status.map(|s| now.saturating_sub(s.updated_at)),
            uptime_secs,
            hourly_usd,
            cost_usd: hourly_usd * uptime_secs as f64 / 3600.0,
        };
        Ok((update, offset))
    }

    /// The instance ended and the job never said how.
    fn why_gone(
        &self,
        h: &JobHandle,
        instance: Option<&Instance>,
    ) -> Result<(JobState, Option<String>)> {
        let reason = instance.map_or("", |i| i.reason.as_str());
        if instance.is_some_and(Instance::was_taken_by_spot) {
            return Ok((JobState::Interrupted, Some("spot".to_string())));
        }
        if instance.is_some_and(Instance::was_stopped) {
            return Ok((JobState::Interrupted, Some(SOMEBODY.to_string())));
        }
        // Its own `shutdown` ended it, at its time limit or earlier. While it shuts down, EC2 does
        // not say since when.
        if let Some(i) = instance
            && reason == "Client.InstanceInitiatedShutdown"
            && i.ended_at.unwrap_or_else(now_secs) >= h.launched_at + h.max_secs
        {
            return Ok((JobState::Interrupted, Some("time_limit".to_string())));
        }
        let mut why = match reason {
            "" => "The instance is gone.".to_string(),
            _ => format!("The instance ended ({reason})."),
        };
        let log = self.read_object(&self.boot_log_key(&h.launch_id))?;
        let log = plain_lines(&String::from_utf8_lossy(&log.unwrap_or_default()));
        let lines: Vec<&str> = log.lines().collect();
        if !lines.is_empty() {
            let last = lines[lines.len().saturating_sub(5)..].join(" | ");
            why.push_str(&format!(" The worker's last lines: {last}"));
        }
        Ok((JobState::Lost, Some(why)))
    }
}

impl ComputeProvider for AwsProvider {
    fn name(&self) -> &'static str {
        "aws"
    }

    fn estimate_hourly_usd(&self, spec: &JobHardwareSpec) -> Result<f64> {
        self.on_demand_usd(&self.instance_type(spec)?)
    }

    fn submit(&self, jobs: &[RemoteJobSpec], opts: &DispatchOpts) -> Result<Vec<JobHandle>> {
        let ttl_mins = worker::ttl_mins(opts.max_hours.unwrap_or(self.config.max_hours_default))?;
        let launches = self.plan(jobs, opts.pack)?;
        self.bucket()?;
        self.security_group()?;
        let credentials = match self.config.instance_profile.as_deref() {
            Some("") => {
                self.check_bucket_region()?;
                Some(self.signing_credentials(ttl_mins * 60 + GRACE_SECS)?)
            }
            Some(_) => None,
            None => bail!(
                "No worker role is set. Run `lemmata provider aws init`. Workers can also run without a role: `lemmata provider aws init --no-role`."
            ),
        };
        if jobs.iter().any(|j| j.hf_token.is_some()) {
            let bucket = self.bucket()?;
            let versioned = self.is_versioned().with_context(|| {
                format!("The Hugging Face token is not sent, because AWS does not say whether the bucket {bucket} keeps old versions of deleted objects. Ask an administrator for the right s3:GetBucketVersioning, or use another bucket")
            })?;
            if versioned {
                bail!(
                    "The bucket {bucket} keeps old versions of deleted objects, so a Hugging Face token would stay in it. Use a bucket without versioning."
                );
            }
        }
        self.reconcile()?;
        let ended = self.ended_jobs(jobs)?;
        let can_go_on = |j: &RemoteJobSpec| j.hardware.kind != ModelKind::Decision;
        let site = Site {
            opts,
            ttl_mins,
            credentials,
            spot: opts
                .spot
                .unwrap_or(self.config.spot && jobs.iter().all(can_go_on)),
            image: self.image()?,
            subnets: self.subnets()?,
        };
        if site.subnets.iter().all(|s| s.problem.is_some()) {
            let problems: Vec<&str> = site
                .subnets
                .iter()
                .filter_map(|s| s.problem.as_deref())
                .collect();
            bail!("No subnet is usable. {}", problems.join(" "));
        }

        // Every launch is reserved before the first one starts, so a budget refuses all or none.
        for (n, l) in launches.iter().enumerate() {
            let mut worst = worst_case(
                l.id.clone(),
                opts,
                &self.region,
                l.job_ids.clone(),
                &l.instance_type,
                l.on_demand_usd,
                ttl_mins * 60,
            );
            worst.names = l.jobs.iter().map(|&i| jobs[i].name.clone()).collect();
            if let Err(e) = self
                .ledger
                .reserve_jobs(worst, opts.budget_usd, Some(&ended))
            {
                for l in &launches[..n] {
                    self.ledger.release(&l.id)?;
                }
                return Err(e);
            }
        }
        let mut started: Vec<Instance> = Vec::new();
        for l in &launches {
            let failed = |e, started: &[Instance]| self.roll_back(e, &launches, started, None);
            let user_data = self
                .stage(l, jobs, &site)
                .and_then(|u| self.ledger.begin_launch(&l.id).map(|()| u))
                .map_err(|e| failed(e, &started))?;
            match self.start(l, &site, &user_data) {
                Ok(i) => {
                    let usd = i.hourly_usd().unwrap_or(l.on_demand_usd);
                    let recorded = self.ledger.launched(&l.id, &i.id, i.launched_at, usd);
                    started.push(i);
                    recorded.map_err(|e| failed(e, &started))?;
                }
                Err(LaunchError { error, may_run }) => {
                    let may_run = may_run.then_some(l.id.as_str());
                    return Err(self.roll_back(error.into(), &launches, &started, may_run));
                }
            }
        }

        let mut handles: Vec<(usize, JobHandle)> = Vec::new();
        for (l, i) in launches.iter().zip(&started) {
            for (&job, job_id) in l.jobs.iter().zip(&l.job_ids) {
                handles.push((
                    job,
                    JobHandle {
                        name: jobs[job].name.clone(),
                        job_id: job_id.clone(),
                        launch_id: l.id.clone(),
                        instance_id: i.id.clone(),
                        instance_type: l.instance_type.clone(),
                        spot: i.spot,
                        hourly_usd: i.hourly_usd().unwrap_or(l.on_demand_usd),
                        jobs_on_instance: l.jobs.len(),
                        launched_at: i.launched_at,
                        max_secs: ttl_mins * 60,
                    },
                ));
            }
        }
        handles.sort_by_key(|(job, _)| *job);
        Ok(handles.into_iter().map(|(_, h)| h).collect())
    }

    fn poll_events(&self, handles: &[JobHandle]) -> Result<Vec<JobTelemetryUpdate>> {
        if handles.is_empty() {
            return Ok(Vec::new());
        }
        let mut ids: Vec<&str> = handles.iter().map(|h| h.instance_id.as_str()).collect();
        ids.sort_unstable();
        ids.dedup();
        let instances = self.describe(&[("instance-id", &ids)])?;
        let polled = std::thread::scope(|s| {
            let polls: Vec<_> = handles
                .iter()
                .map(|h| {
                    let instance = instances.iter().find(|i| i.id == h.instance_id);
                    s.spawn(move || self.poll(h, instance))
                })
                .collect();
            polls
                .into_iter()
                .map(|p| p.join().map_err(|_| anyhow!("A poll panicked"))?)
                .collect::<Result<Vec<_>>>()
        })?;
        // Only now: an error above drops every update, so the next poll returns the events again.
        let mut offsets = self.event_offsets.lock().unwrap();
        Ok(polled
            .into_iter()
            .map(|(update, offset)| {
                offsets.insert(update.job_id.clone(), offset);
                update
            })
            .collect())
    }

    fn fetch_artifacts(&self, handle: &JobHandle, local_out: &Path) -> Result<()> {
        let job_id = &handle.job_id;
        let status = self
            .worker_status(job_id)?
            .filter(|s| s.state == JobState::Completed && s.artifact_parts > 0)
            .with_context(|| format!("Job {job_id} has not stored any artifacts"))?;
        let target = free_artifacts_dir(local_out)?;
        std::fs::create_dir_all(local_out)?;
        // Nothing appears at `target` before all of it is there and has the right SHA-256.
        let partial = local_out.join(format!(".artifacts-{job_id}"));
        let _ = std::fs::remove_dir_all(&partial);
        std::fs::create_dir(&partial)?;
        let archive = partial.join("artifacts.tar");
        let mut whole = std::fs::File::create(&archive)?;
        for part in 0..status.artifact_parts {
            let uri = self.uri(&self.key(&format!("jobs/{job_id}/artifacts.tar.{part:02}")))?;
            let file = partial.join("part");
            let to = file.display().to_string();
            self.cli.run_with_timeout(
                &["s3", "cp", &uri, &to, "--only-show-errors"],
                &[],
                TRANSFER_CLI_TIMEOUT,
            )?;
            std::io::copy(&mut std::fs::File::open(&file)?, &mut whole)?;
            std::fs::remove_file(&file)?;
        }
        drop(whole);
        if file_sha256_hex(&archive)? != status.artifact_sha256 {
            bail!(
                "The artifacts of job {job_id} are not what the worker stored. Fetch them again."
            );
        }
        check_tar_names(&archive)?;
        let files = partial.join("files");
        std::fs::create_dir(&files)?;
        let unpacked = Command::new("tar")
            .arg("-xf")
            .arg(&archive)
            .arg("-C")
            .arg(&files)
            .status()
            .context("Cannot run `tar`")?;
        if !unpacked.success() {
            bail!("`tar` could not unpack the artifacts of job {job_id} ({unpacked}).");
        }
        // This replaces an empty directory, and fails on one with files.
        std::fs::rename(&files, &target)?;
        std::fs::remove_dir_all(&partial)?;
        Ok(())
    }

    fn cancel(&self, handle: &JobHandle) -> Result<()> {
        let id = handle.instance_id.as_str();
        let mut pauses = [1, 2, 4].into_iter();
        let found = loop {
            let found = self.describe(&[("instance-id", &[id])])?;
            // EC2 can need some seconds to show a new instance, and it would run on unseen.
            if !found.is_empty() || now_secs() > handle.launched_at + VISIBLE_SECS {
                break found;
            }
            let Some(secs) = pauses.next() else {
                bail!(
                    "EC2 does not show {id} yet. Stop it in a minute with `lemmata provider aws kill {}`.",
                    handle.job_id
                );
            };
            std::thread::sleep(Duration::from_secs(secs));
        };
        let running: Vec<&Instance> = found.iter().filter(|i| !i.has_ended()).collect();
        self.stop(&running)?;
        self.sweep(&handle.launch_id, std::slice::from_ref(&handle.job_id))?;
        self.reconcile()
    }

    fn list_active(&self) -> Result<Vec<ActiveInstance>> {
        let now = now_secs();
        Ok(self
            .managed()?
            .iter()
            .filter(|i| !i.has_ended())
            .map(|i| {
                let uptime_secs = now.saturating_sub(i.launched_at);
                ActiveInstance {
                    instance_id: i.id.clone(),
                    instance_type: i.instance_type.clone(),
                    state: i.state.clone(),
                    spot: i.spot,
                    job_ids: i.job_ids(),
                    launched_at: i.launched_at,
                    uptime_secs,
                    estimated_usd: i
                        .hourly_usd()
                        .map(|usd| (usd + INFRA_OVERHEAD_HOURLY_USD) * uptime_secs as f64 / 3600.0),
                    ttl_remaining_secs: i.expires_at().map(|at| at as i64 - now as i64),
                }
            })
            .collect())
    }

    fn gc(&self, older_than: Duration) -> Result<GcReport> {
        self.collect(older_than, false)
    }

    fn pack(&self, jobs: &[&JobHardwareSpec], mode: PackMode) -> Result<Vec<Vec<usize>>> {
        let types: Vec<String> = jobs
            .iter()
            .map(|j| self.instance_type(j))
            .collect::<Result<_>>()?;
        sizing::pack_jobs(jobs, &types, mode)
    }
}

/// Parses `<start>` from an S3 `ContentRange` header such as `"bytes 11-21/22"`.
fn parse_content_range_start(header: &str) -> Result<u64> {
    let rest = header
        .strip_prefix("bytes ")
        .ok_or_else(|| anyhow!("missing `bytes ` prefix"))?;
    let (start, _) = rest
        .split_once('-')
        .ok_or_else(|| anyhow!("missing `-` separator"))?;
    start
        .parse::<u64>()
        .map_err(|e| anyhow!("invalid start offset: {e}"))
}

/// `$XDG_CONFIG_HOME/lemmata/providers.toml`, else `~/.config/lemmata/providers.toml`.
fn default_config_path() -> Result<PathBuf> {
    let dir = |name| {
        std::env::var_os(name)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    let config = dir("XDG_CONFIG_HOME")
        .or_else(|| Some(dir("HOME")?.join(".config")))
        .context("Neither XDG_CONFIG_HOME nor HOME is set, so providers.toml has no place.")?;
    Ok(config.join("lemmata/providers.toml"))
}

/// Why a worker in subnet `id` cannot reach the internet, from the route tables of its VPC.
fn no_way_out(id: &str, public_ip: bool, tables: &[Value]) -> Option<String> {
    let has = |t: &Value, key: &str, value: Value| {
        list(t, "Associations").iter().any(|a| a[key] == value)
    };
    let table = tables
        .iter()
        .find(|t| has(t, "SubnetId", id.into()))
        .or_else(|| tables.iter().find(|t| has(t, "Main", true.into())))?;
    let way_out = list(table, "Routes")
        .iter()
        .find(|r| r["DestinationCidrBlock"] == "0.0.0.0/0" && r["State"] != "blackhole");
    match way_out {
        None => Some(format!(
            "Subnet {id} has no route to the internet, so a worker there cannot download the model or the wheels. Add a NAT gateway, or use a public subnet."
        )),
        Some(r) if !public_ip && text(r, "/GatewayId").starts_with("igw-") => Some(format!(
            "Subnet {id} routes to an internet gateway but gives no public address, so a worker there reaches nothing. Turn on its automatic public IPv4 address, or use another subnet."
        )),
        Some(_) => None,
    }
}

fn tar_names(archive: &Path) -> Result<Vec<String>> {
    let out = Command::new("tar")
        .arg("-tf")
        .arg(archive)
        .output()
        .context("Cannot run `tar`")?;
    if !out.status.success() {
        bail!(
            "{} is not a tar archive: {}",
            archive.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::to_string)
        .collect())
}

/// Refuses an archive that can reach a file outside the directory that it is unpacked into: with a
/// name, or with a link that somebody writes through later.
fn check_tar_names(archive: &Path) -> Result<()> {
    let outside = |n: &String| n.starts_with('/') || n.split('/').any(|part| part == "..");
    if let Some(n) = tar_names(archive)?.into_iter().find(outside) {
        bail!("The archive holds {n:?}, which points outside its directory.");
    }
    let list = Command::new("tar").arg("-tvf").arg(archive).output();
    let list = list.context("Cannot run `tar`")?;
    if !list.status.success() {
        bail!("`tar` could not list the archive ({}).", list.status);
    }
    // A line starts with the type of its entry: `-` is a file, and `d` a directory. The tar of
    // macOS also writes `-` for a hard link that has data, and then names its target.
    let is_plain = |line: &&str| line.starts_with(['-', 'd']) && !line.contains(" link to ");
    let text = String::from_utf8_lossy(&list.stdout);
    match text.lines().find(|line| !is_plain(line)) {
        Some(line) => bail!(
            "The archive holds {line:?}, and only files and directories are unpacked, because a link can lead outside. Let the trainer copy its files, and not link them."
        ),
        None => Ok(()),
    }
}

/// A log for a terminal: plain text, and only the last state of a line that a progress bar wrote.
fn plain_lines(log: &str) -> String {
    log.split_inclusive('\n')
        .map(|line| {
            let mut states = line.trim_end_matches('\n').rsplit('\r');
            let last = states.find(|s| !s.is_empty()).unwrap_or_default();
            let end = if line.ends_with('\n') { "\n" } else { "" };
            clean(last) + end
        })
        .collect()
}

/// A bundle must hold a training script and must not hold the test split.
fn check_bundle(tar: &Path) -> Result<()> {
    let names =
        tar_names(tar).with_context(|| format!("The bundle {} cannot be read", tar.display()))?;
    let scripts = ["bundle/train.py", "bundle/run_external.sh"];
    if !names.iter().any(|n| scripts.contains(&n.as_str())) {
        bail!(
            "{} is not a bundle from `lemmata finetune prepare`: it has no bundle/train.py.",
            tar.display()
        );
    }
    if names.iter().any(|n| n.contains("test.jsonl")) {
        bail!(
            "{} holds test.jsonl. The test split must never leave this machine.",
            tar.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_are_read_with_their_offset() {
        let at = 1_798_162_323;
        assert_eq!(format_utc_secs(at), "2026-12-25T01:32:03Z");
        for text in [
            "2026-12-25T01:32:03Z",
            "2026-12-25T01:32:03+00:00",
            "2026-12-25T01:32:03.123456+00:00",
            "2026-12-24T17:32:03-08:00",
            "2026-12-25T07:02:03+0530",
            "User initiated (2026-12-25 01:32:03 GMT)",
        ] {
            assert_eq!(parse_time(text), Some(at), "{text}");
        }
        for text in [
            "",
            "Server.SpotInstanceTermination",
            "2026-12-25",
            "4 instances",
        ] {
            assert_eq!(parse_time(text), None, "{text}");
        }
    }

    /// Compares a signed URL with one from the real `aws s3 presign`, which signs without a request
    /// to AWS. Run it where the AWS CLI has credentials:
    /// `LEMMATA_TEST_AWS_PRESIGN=1 cargo test --lib provider::aws::tests::a_link`
    #[test]
    fn a_link_equals_the_one_of_the_aws_cli() {
        if std::env::var_os("LEMMATA_TEST_AWS_PRESIGN").is_none() {
            eprintln!("skipped: LEMMATA_TEST_AWS_PRESIGN is not set");
            return;
        }
        let cli = AwsCli {
            program: "aws".into(),
            profile: None,
            region: Some("us-west-2".into()),
            timeout: None,
        };
        let uri = "s3://my-bucket/runs/jobs/a-1/bundle.tar.gz";
        let theirs = cli.run(&["s3", "presign", uri, "--expires-in", "600"], &[]);
        let theirs = String::from_utf8(theirs.unwrap()).unwrap();
        let split = |url: &str| -> (String, BTreeMap<String, String>) {
            let (place, query) = url.trim().split_once('?').unwrap();
            let pairs = query.split('&').filter_map(|p| p.split_once('='));
            let pairs = pairs.map(|(k, v)| (k.to_string(), v.to_string()));
            (place.to_string(), pairs.collect())
        };
        let theirs = split(&theirs);
        // `20130524T000000Z`
        let t = &theirs.1["X-Amz-Date"];
        let at = format!(
            "{}-{}-{} {}:{}:{}",
            &t[..4],
            &t[4..6],
            &t[6..8],
            &t[9..11],
            &t[11..13],
            &t[13..15]
        );
        let ours = object_url(
            &cli.credentials().unwrap(),
            "us-west-2",
            "my-bucket",
            "GET",
            "runs/jobs/a-1/bundle.tar.gz",
            parse_time(&at).unwrap(),
            600,
        );
        // The message must not show them: they hold a session token.
        assert!(split(&ours) == theirs, "the two URLs differ");
    }
}
