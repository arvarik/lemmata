//! End-to-end, parity, concurrency, and security tests for `lemmata serve`.

use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use lemmata::model::Checkpoint;
use lemmata::ui::html::script_sha256;

const BIN: &str = env!("CARGO_BIN_EXE_lemmata");
const BENCH_SCHEMA: &str = "schema/system1_benchmark_questions.json";
const BENCH_DATA: &str = "data/system1_golden_benchmark.jsonl";

struct RunningServer {
    child: Child,
    addr: String,
    stderr_buf: Arc<std::sync::Mutex<String>>,
    stdout_buf: Arc<std::sync::Mutex<String>>,
}

impl RunningServer {
    fn start(args: &[&str], env: &[(&str, &str)], remove_env: &[&str]) -> Self {
        let mut cmd = Command::new(BIN);
        cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
        for k in remove_env {
            cmd.env_remove(k);
        }
        for (k, v) in env {
            cmd.env(k, v);
        }
        let mut child = cmd.spawn().expect("failed to spawn lemmata serve");
        let stderr = child.stderr.take().expect("stderr piped");
        let stdout = child.stdout.take().expect("stdout piped");

        let stderr_buf = Arc::new(std::sync::Mutex::new(String::new()));
        let stdout_buf = Arc::new(std::sync::Mutex::new(String::new()));
        let (addr_tx, addr_rx) = std::sync::mpsc::channel::<String>();

        let sb = stderr_buf.clone();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stderr);
            let mut line = String::new();
            let mut sent = false;
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        if !sent && let Some(idx) = line.find("http://") {
                            let rest = &line[idx + "http://".len()..];
                            let host_port = rest
                                .split(|c: char| c.is_whitespace() || c == '/')
                                .next()
                                .unwrap_or_default()
                                .trim();
                            if host_port.contains(':') {
                                let _ = addr_tx.send(host_port.to_string());
                                sent = true;
                            }
                        }
                        if let Ok(mut g) = sb.lock() {
                            g.push_str(&line);
                        }
                    }
                }
            }
        });

        let ob = stdout_buf.clone();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut buf = String::new();
            let _ = reader.read_to_string(&mut buf);
            if let Ok(mut g) = ob.lock() {
                g.push_str(&buf);
            }
        });

        let addr = match addr_rx.recv_timeout(Duration::from_secs(30)) {
            Ok(a) => a,
            Err(_) => {
                let status = child.try_wait().ok().flatten();
                let _ = child.kill();
                let _ = child.wait();
                let err = stderr_buf.lock().map(|g| g.clone()).unwrap_or_default();
                let out = stdout_buf.lock().map(|g| g.clone()).unwrap_or_default();
                panic!(
                    "lemmata serve did not report listening address (status={status:?})\nstderr:\n{err}\nstdout:\n{out}"
                );
            }
        };

        // Wait until /healthz responds 200.
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Ok((status, _, _)) = raw_http(
                &addr,
                &format!("GET /healthz HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"),
            ) && status == 200
            {
                break;
            }
            if Instant::now() > deadline {
                let err = stderr_buf.lock().map(|g| g.clone()).unwrap_or_default();
                panic!("server at {addr} did not become healthy in time\nstderr:\n{err}");
            }
            std::thread::sleep(Duration::from_millis(25));
        }

        Self {
            child,
            addr,
            stderr_buf,
            stdout_buf,
        }
    }

    fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn stop_and_logs(mut self) -> (String, String) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        std::thread::sleep(Duration::from_millis(50));
        let out = self
            .stdout_buf
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        let err = self
            .stderr_buf
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        (out, err)
    }
}

impl Drop for RunningServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn raw_http(addr: &str, request: &str) -> std::io::Result<(u16, BTreeMap<String, String>, String)> {
    let mut stream = TcpStream::connect(addr)?;
    stream.set_read_timeout(Some(Duration::from_secs(15)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;
    stream.write_all(request.as_bytes())?;
    stream.flush()?;
    let mut resp = Vec::new();
    stream.read_to_end(&mut resp)?;
    parse_http_response(&resp)
}

fn parse_http_response(resp: &[u8]) -> std::io::Result<(u16, BTreeMap<String, String>, String)> {
    let text = String::from_utf8_lossy(resp);
    let (head, body) = text.split_once("\r\n\r\n").ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("incomplete HTTP response: {text:?}"),
        )
    })?;
    let mut lines = head.split("\r\n");
    let status_line = lines.next().unwrap_or_default();
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("bad status line: {status_line:?}"),
            )
        })?;
    let mut headers = BTreeMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    Ok((status, headers, body.to_string()))
}

fn post_json(
    addr: &str,
    path: &str,
    body: &str,
    extra_headers: &[(&str, &str)],
) -> std::io::Result<(u16, BTreeMap<String, String>, String)> {
    let mut req = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
        body.len()
    );
    for (k, v) in extra_headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("Connection: close\r\n\r\n");
    req.push_str(body);
    raw_http(addr, &req)
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "lemmata_serve_{tag}_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn assert_predictions_parity(local_path: &PathBuf, remote_path: &PathBuf, tol: f64) {
    let read_rows = |p: &PathBuf| -> Vec<Value> {
        std::fs::read_to_string(p)
            .unwrap()
            .lines()
            .skip(1) // header line
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str::<Value>(l).unwrap())
            .collect()
    };
    let local_rows = read_rows(local_path);
    let remote_rows = read_rows(remote_path);
    assert_eq!(local_rows.len(), remote_rows.len(), "row count mismatch");
    assert!(!local_rows.is_empty());

    for (l, r) in local_rows.iter().zip(remote_rows.iter()) {
        assert_eq!(l["id"], r["id"]);
        let la = l["answers"].as_object().unwrap();
        let ra = r["answers"].as_object().unwrap();
        assert_eq!(la.len(), ra.len());
        for (qid, lv) in la {
            let rv = ra.get(qid).unwrap_or_else(|| panic!("missing qid {qid}"));
            assert_eq!(
                lv["predicted"], rv["predicted"],
                "predicted mismatch on item {} qid {qid}",
                l["id"]
            );
            let lp = lv["probabilities"].as_object().unwrap();
            let rp = rv["probabilities"].as_object().unwrap();
            assert_eq!(lp.len(), rp.len(), "prob keys mismatch on {qid}");
            for (lbl, lprob) in lp {
                let a = lprob.as_f64().unwrap();
                let b = rp[lbl].as_f64().unwrap();
                assert!(
                    (a - b).abs() <= tol,
                    "probability parity failed on item {} qid {qid} label {lbl}: local={a} remote={b} diff={}",
                    l["id"],
                    (a - b).abs()
                );
            }
        }
    }
}

#[test]
fn non_loopback_bind_requires_api_key_in_env_and_refuses_bad_env_name() {
    // Non-loopback without LEMMATA_SERVE_API_KEY must fail cleanly at startup.
    let out = Command::new(BIN)
        .args([
            "--backend",
            "mock",
            "serve",
            "-c",
            "english",
            "--host",
            "0.0.0.0",
            "--port",
            "0",
        ])
        .env_remove("LEMMATA_SERVE_API_KEY")
        .output()
        .unwrap();
    assert!(
        !out.status.success(),
        "expected non-loopback without key to fail"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("LEMMATA_SERVE_API_KEY"),
        "expected error naming LEMMATA_SERVE_API_KEY, got: {stderr}"
    );

    // Custom --api-key-env missing from environment must also fail naming that env var.
    let out2 = Command::new(BIN)
        .args([
            "--backend",
            "mock",
            "serve",
            "-c",
            "english",
            "--bind",
            "0.0.0.0:0",
            "--api-key-env",
            "MY_SERVE_SECRET_KEY",
        ])
        .env_remove("MY_SERVE_SECRET_KEY")
        .output()
        .unwrap();
    assert!(!out2.status.success());
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(
        stderr2.contains("MY_SERVE_SECRET_KEY"),
        "expected error naming MY_SERVE_SECRET_KEY, got: {stderr2}"
    );

    // Passing a secret literal instead of an env var name to --api-key-env must be refused.
    let out3 = Command::new(BIN)
        .args([
            "--backend",
            "mock",
            "serve",
            "-c",
            "english",
            "--port",
            "0",
            "--api-key-env",
            "sk-not-an-env-var",
        ])
        .output()
        .unwrap();
    assert!(
        !out3.status.success(),
        "invalid env var name must be refused"
    );

    // Whitespace-only API key env var must fail closed even on loopback.
    let out3b = Command::new(BIN)
        .args([
            "--backend",
            "mock",
            "serve",
            "-c",
            "english",
            "--bind",
            "127.0.0.1:0",
        ])
        .env("LEMMATA_SERVE_API_KEY", "   \t ")
        .output()
        .unwrap();
    assert!(
        !out3b.status.success(),
        "whitespace-only LEMMATA_SERVE_API_KEY must fail closed"
    );

    // Explicitly passing a custom --api-key-env that is unset must fail closed even on loopback.
    let out3c = Command::new(BIN)
        .args([
            "--backend",
            "mock",
            "serve",
            "-c",
            "english",
            "--bind",
            "127.0.0.1:0",
            "--api-key-env",
            "EXPLICIT_UNSET_SERVE_KEY",
        ])
        .env_remove("EXPLICIT_UNSET_SERVE_KEY")
        .output()
        .unwrap();
    assert!(
        !out3c.status.success(),
        "unset explicit --api-key-env must fail closed"
    );
    assert!(
        String::from_utf8_lossy(&out3c.stderr).contains("EXPLICIT_UNSET_SERVE_KEY"),
        "expected error naming EXPLICIT_UNSET_SERVE_KEY"
    );

    // Refuses serving a remote URL (no accidental open proxy).
    let out4 = Command::new(BIN)
        .args([
            "--backend",
            "mock",
            "serve",
            "-c",
            "http://127.0.0.1:9999|english",
            "--port",
            "0",
        ])
        .output()
        .unwrap();
    assert!(
        !out4.status.success(),
        "remote URL checkpoint must be refused"
    );
}

#[test]
fn eval_over_serve_matches_local_eval_within_1e5_mock() {
    let dir = temp_dir("parity_mock");
    let local_preds = dir.join("local.jsonl");
    let remote_preds = dir.join("remote.jsonl");

    let srv = RunningServer::start(
        &[
            "--backend",
            "mock",
            "serve",
            "-c",
            "english",
            "--bind",
            "127.0.0.1:0",
            "-s",
            BENCH_SCHEMA,
        ],
        &[],
        &["LEMMATA_SERVE_API_KEY"],
    );

    // Local eval
    let local_out = Command::new(BIN)
        .args([
            "--backend",
            "mock",
            "eval",
            "-c",
            "english",
            "-f",
            BENCH_DATA,
            "-s",
            BENCH_SCHEMA,
            "--predictions-out",
            local_preds.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        local_out.status.success(),
        "local eval failed: {}",
        String::from_utf8_lossy(&local_out.stderr)
    );
    let local_json: Value = serde_json::from_slice(&local_out.stdout).unwrap();

    // Remote eval via `lemmata serve`
    let remote_spec = format!("{}|english", srv.url());
    let remote_out = Command::new(BIN)
        .args([
            "eval",
            "-c",
            &remote_spec,
            "-f",
            BENCH_DATA,
            "-s",
            BENCH_SCHEMA,
            "--predictions-out",
            remote_preds.to_str().unwrap(),
            "--json",
        ])
        .env_remove("LEMMATA_REMOTE_API_KEY")
        .output()
        .unwrap();
    assert!(
        remote_out.status.success(),
        "remote eval failed: {}",
        String::from_utf8_lossy(&remote_out.stderr)
    );
    let remote_json: Value = serde_json::from_slice(&remote_out.stdout).unwrap();

    assert_predictions_parity(&local_preds, &remote_preds, 1e-5);
    for metric in ["accuracy", "macro_f1", "nll", "ece", "brier_score"] {
        let a = local_json[metric].as_f64().unwrap();
        let b = remote_json[metric].as_f64().unwrap();
        assert!(
            (a - b).abs() <= 1e-5,
            "metric {metric} mismatch: local={a} remote={b}"
        );
    }

    // Also verify GET /healthz and default-schema POST /v1/systemone (state as object, no questions)
    let (status, headers, body) = raw_http(
        &srv.addr,
        &format!(
            "GET /healthz HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
            srv.addr
        ),
    )
    .unwrap();
    assert_eq!(status, 200);
    assert_eq!(
        headers.get("x-content-type-options").map(String::as_str),
        Some("nosniff")
    );
    let hz: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(hz["status"], "ok");
    assert!(hz["model"].as_str().is_some_and(|s| !s.is_empty()));

    let (status, _, body) = post_json(
        &srv.addr,
        "/v1/systemone",
        r#"{"state":{"text":"Our invoice was billed twice, please refund immediately."}}"#,
        &[],
    )
    .unwrap();
    assert_eq!(status, 200, "default-schema POST failed: {body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(reply["answers"]["department"]["choice"], "billing");
    assert!(reply["answers"]["urgency"]["score"].is_number());
    assert!(reply["answers"]["requires_escalation"]["noul"].is_number());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn eval_over_serve_matches_local_eval_within_1e5_native_when_weights_present() {
    if !Checkpoint::English
        .local_dir()
        .join("model.safetensors")
        .exists()
    {
        return;
    }

    let dir = temp_dir("parity_native");
    let subset = dir.join("subset.jsonl");
    let local_preds = dir.join("local.jsonl");
    let remote_preds = dir.join("remote.jsonl");
    let rows: String = std::fs::read_to_string(BENCH_DATA)
        .unwrap()
        .lines()
        .take(3)
        .map(|l| format!("{l}\n"))
        .collect();
    std::fs::write(&subset, rows).unwrap();

    let srv = RunningServer::start(
        &[
            "--backend",
            "native",
            "--device",
            "cpu",
            "serve",
            "-c",
            "english",
            "--bind",
            "127.0.0.1:0",
            "-s",
            BENCH_SCHEMA,
        ],
        &[],
        &["LEMMATA_SERVE_API_KEY"],
    );

    let local_out = Command::new(BIN)
        .args([
            "--backend",
            "native",
            "--device",
            "cpu",
            "eval",
            "-c",
            "english",
            "-f",
            subset.to_str().unwrap(),
            "-s",
            BENCH_SCHEMA,
            "--predictions-out",
            local_preds.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        local_out.status.success(),
        "local native eval failed: {}",
        String::from_utf8_lossy(&local_out.stderr)
    );

    let remote_spec = format!("{}|english", srv.url());
    let remote_out = Command::new(BIN)
        .args([
            "eval",
            "-c",
            &remote_spec,
            "-f",
            subset.to_str().unwrap(),
            "-s",
            BENCH_SCHEMA,
            "--predictions-out",
            remote_preds.to_str().unwrap(),
            "--json",
        ])
        .env_remove("LEMMATA_REMOTE_API_KEY")
        .output()
        .unwrap();
    assert!(
        remote_out.status.success(),
        "remote native eval failed: {}",
        String::from_utf8_lossy(&remote_out.stderr)
    );

    assert_predictions_parity(&local_preds, &remote_preds, 1e-5);
    let local_json: Value = serde_json::from_slice(&local_out.stdout).unwrap();
    let remote_json: Value = serde_json::from_slice(&remote_out.stdout).unwrap();
    for metric in ["accuracy", "macro_f1", "nll", "ece", "brier_score"] {
        let a = local_json[metric].as_f64().unwrap();
        let b = remote_json[metric].as_f64().unwrap();
        assert!(
            (a - b).abs() <= 1e-5,
            "native metric {metric} mismatch: local={a} remote={b}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn eight_concurrent_clients_succeed_and_cap_returns_503() {
    let srv = RunningServer::start(
        &[
            "--backend",
            "mock",
            "serve",
            "-c",
            "english",
            "--bind",
            "127.0.0.1:0",
            "--max-concurrency",
            "8",
            "-s",
            BENCH_SCHEMA,
        ],
        &[],
        &["LEMMATA_SERVE_API_KEY"],
    );

    let barrier = Arc::new(Barrier::new(8));
    let mut handles = Vec::new();
    for i in 0..8 {
        let addr = srv.addr.clone();
        let b = barrier.clone();
        handles.push(std::thread::spawn(move || {
            let payload = json!({
                "model": "english",
                "state": format!("Ticket #{i}: production API crash with 504 stack trace outage!"),
                "questions": {
                    "dept": {
                        "type": "choice",
                        "instructions": "Which department?",
                        "criteria": {"billing": "Money", "technical": "Crash", "sales": "Orders"}
                    }
                }
            })
            .to_string();
            b.wait();
            let (status, _, body) = post_json(&addr, "/v1/systemone", &payload, &[]).unwrap();
            assert_eq!(status, 200, "client {i} failed: {body}");
            let v: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(v["answers"]["dept"]["choice"], "technical");
            v["answers"]["dept"]["probabilities"]["technical"]
                .as_f64()
                .unwrap()
        }));
    }
    let probs: Vec<f64> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for p in &probs {
        assert!(
            (*p - probs[0]).abs() <= 1e-12,
            "concurrent mismatch: {probs:?}"
        );
    }
    drop(srv);

    // Concurrency cap = 2: holding 2 connections open makes a 3rd client receive 503 immediately.
    let cap_srv = RunningServer::start(
        &[
            "--backend",
            "mock",
            "serve",
            "-c",
            "english",
            "--bind",
            "127.0.0.1:0",
            "--max-concurrency",
            "2",
            "--timeout-secs",
            "15",
        ],
        &[],
        &["LEMMATA_SERVE_API_KEY"],
    );
    // Wait briefly so the startup /healthz worker thread releases its permit before saturating.
    std::thread::sleep(Duration::from_millis(50));
    let mut held = Vec::new();
    for _ in 0..2 {
        let mut s = TcpStream::connect(&cap_srv.addr).unwrap();
        s.write_all(b"GET /healthz HTTP/1.1\r\n").unwrap();
        s.flush().unwrap();
        held.push(s);
    }
    std::thread::sleep(Duration::from_millis(150));
    let (status, headers, _) = raw_http(
        &cap_srv.addr,
        &format!(
            "GET /healthz HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
            cap_srv.addr
        ),
    )
    .unwrap();
    assert_eq!(status, 503, "expected 503 when saturated");
    assert!(headers.contains_key("retry-after"));
    drop(held);
}

#[test]
fn security_refusals_timeouts_auth_and_private_logging() {
    let secret = "super-secret-serve-key-987654321";
    let srv = RunningServer::start(
        &[
            "--backend",
            "mock",
            "serve",
            "-c",
            "english",
            "--bind",
            "127.0.0.1:0",
            "--max-body-bytes",
            "2048",
            "--timeout-secs",
            "1",
            "--max-concurrency",
            "8",
            "-s",
            BENCH_SCHEMA,
        ],
        &[("LEMMATA_SERVE_API_KEY", secret)],
        &[],
    );
    let auth_hdr = format!("Bearer {secret}");
    let valid_body = r#"{"state":"CANARY_PRIVATE_INPUT_TEXT_77491 billing invoice refund"}"#;

    // 1. Missing / wrong / empty / extra-whitespace / bad-scheme API key -> 401
    let (status, _, _) = post_json(&srv.addr, "/v1/systemone", valid_body, &[]).unwrap();
    assert_eq!(status, 401);
    let extra_ws_auth = format!("Bearer {secret} extra");
    for bad_auth in [
        "Bearer CANARY_WRONG_KEY_55129",
        "Bearer ",
        "Bearer",
        extra_ws_auth.as_str(),
        "Basic dXNlcjpwYXNz",
    ] {
        let (status, _, _) = post_json(
            &srv.addr,
            "/v1/systemone",
            valid_body,
            &[("Authorization", bad_auth)],
        )
        .unwrap();
        assert_eq!(status, 401, "expected 401 for auth header");
    }

    // Valid Bearer key (case-insensitive scheme per RFC 9110/6750) -> 200
    for ok_auth in [
        format!("Bearer {secret}"),
        format!("bearer {secret}"),
        format!("BEARER   {secret}"),
    ] {
        let (status, _, body) = post_json(
            &srv.addr,
            "/v1/systemone",
            valid_body,
            &[("Authorization", &ok_auth)],
        )
        .unwrap();
        assert_eq!(status, 200, "valid authorized POST failed: {body}");
    }

    // 2. Host header DNS rebinding protection (malformed -> 400, valid-but-disallowed -> 403)
    let (status, _, _) = raw_http(
        &srv.addr,
        "GET /healthz HTTP/1.1\r\nConnection: close\r\n\r\n",
    )
    .unwrap();
    assert_eq!(status, 400, "missing Host must be 400");
    for malformed_host in [
        "[::1",
        "127.0.0.1:notaport",
        "127.0.0.1:99999",
        ":8080",
        "127.0.0.1:80:80",
        "::1:8080",
    ] {
        let (status, _, _) = raw_http(
            &srv.addr,
            &format!(
                "GET /healthz HTTP/1.1\r\nHost: {malformed_host}\r\nConnection: close\r\n\r\n"
            ),
        )
        .unwrap();
        assert_eq!(
            status, 400,
            "malformed Host '{malformed_host}' must be 400, not 403"
        );
    }
    let port = srv.addr.rsplit(':').next().unwrap();
    let v6_host = format!("[::1]:{port}");
    for disallowed_host in ["evil.example:8080", "127.0.0.1:9999", v6_host.as_str()] {
        let (status, _, _) = raw_http(
            &srv.addr,
            &format!(
                "GET /healthz HTTP/1.1\r\nHost: {disallowed_host}\r\nConnection: close\r\n\r\n"
            ),
        )
        .unwrap();
        assert_eq!(
            status, 403,
            "disallowed Host '{disallowed_host}' must be 403"
        );
    }
    let (status, _, _) = raw_http(
        &srv.addr,
        &format!("GET /healthz HTTP/1.1\r\nHost: localhost:{port}\r\nConnection: close\r\n\r\n"),
    )
    .unwrap();
    assert_eq!(status, 200, "localhost:<port> must be allowed");

    // 3. Cross-origin and Origin/Host-mismatch CSRF protection on POST /v1/systemone
    let mismatch_localhost = format!("http://localhost:{port}");
    let mismatch_ipv6 = format!("http://[::1]:{port}");
    for bad_origin in [
        "https://evil.example",
        "http://127.0.0.1:9999",
        "null",
        mismatch_localhost.as_str(),
        mismatch_ipv6.as_str(),
    ] {
        let (status, _, _) = post_json(
            &srv.addr,
            "/v1/systemone",
            valid_body,
            &[("Authorization", &auth_hdr), ("Origin", bad_origin)],
        )
        .unwrap();
        assert_eq!(
            status, 403,
            "cross-origin/mismatch {bad_origin} must be 403"
        );
    }
    let same_origin = format!("http://{}", srv.addr);
    let (status, _, _) = post_json(
        &srv.addr,
        "/v1/systemone",
        valid_body,
        &[("Authorization", &auth_hdr), ("Origin", &same_origin)],
    )
    .unwrap();
    assert_eq!(status, 200, "same-origin POST must succeed");

    // 4. Oversized body -> 413 (both real large body and huge Content-Length; 13 digits avoids hygiene 12-digit rule)
    let big = format!(r#"{{"state":"{}"}}"#, "a".repeat(3000));
    let (status, _, _) = post_json(
        &srv.addr,
        "/v1/systemone",
        &big,
        &[("Authorization", &auth_hdr)],
    )
    .unwrap();
    assert_eq!(status, 413, "oversized body must be 413");
    let (status, _, _) = raw_http(
        &srv.addr,
        &format!(
            "POST /v1/systemone HTTP/1.1\r\nHost: {}\r\nAuthorization: {auth_hdr}\r\nContent-Type: application/json\r\nContent-Length: 9999999999999\r\nConnection: close\r\n\r\n",
            srv.addr
        ),
    )
    .unwrap();
    assert_eq!(status, 413, "huge Content-Length must be 413 immediately");

    // 5. Too many headers -> 431
    let mut many_hdrs = format!("GET /healthz HTTP/1.1\r\nHost: {}\r\n", srv.addr);
    for i in 0..80 {
        many_hdrs.push_str(&format!("X-Pad-{i}: value\r\n"));
    }
    many_hdrs.push_str("Connection: close\r\n\r\n");
    let (status, _, _) = raw_http(&srv.addr, &many_hdrs).unwrap();
    assert_eq!(status, 431, "too many headers must be 431");

    // 6. Broken JSON / missing fields / invalid schema / template-expansion bomb -> 400
    let tpl_bomb = json!({
        "state": "hi",
        "questions": {
            "q": {
                "type": "choice",
                "instructions": "?",
                "criteria": ["a", "b"],
                "hypothesis_template": "{description}".repeat(10)
            }
        }
    })
    .to_string();
    let tpl_long = json!({
        "state": "hi",
        "questions": {
            "q": {
                "type": "choice",
                "instructions": "?",
                "criteria": ["a", "b"],
                "hypothesis_template": "x".repeat(1200)
            }
        }
    })
    .to_string();
    for bad_json in [
        "{CANARY_MALFORMED_TEXT_88213",
        r#"{"questions":{"q":{"type":"noul","instructions":"x"}}}"#,
        r#"{"state":123}"#,
        r#"{"state":"hi","questions":{}}"#,
        r#"{"state":"hi","questions":{"q":{"type":"choice","instructions":"?","criteria":["only_one"]}}}"#,
        tpl_bomb.as_str(),
        tpl_long.as_str(),
    ] {
        let (status, _, _) = post_json(
            &srv.addr,
            "/v1/systemone",
            bad_json,
            &[("Authorization", &auth_hdr)],
        )
        .unwrap();
        assert_eq!(status, 400, "bad body must be 400");
    }

    // 7. Wrong Content-Type -> 415, wrong method -> 405, unknown path -> 404
    let (status, _, _) = raw_http(
        &srv.addr,
        &format!(
            "POST /v1/systemone HTTP/1.1\r\nHost: {}\r\nAuthorization: {auth_hdr}\r\nContent-Type: text/plain\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}",
            srv.addr
        ),
    )
    .unwrap();
    assert_eq!(status, 415, "non-JSON Content-Type must be 415");
    let (status, headers, _) = raw_http(
        &srv.addr,
        &format!(
            "GET /v1/systemone HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
            srv.addr
        ),
    )
    .unwrap();
    assert_eq!(status, 405);
    assert_eq!(headers.get("allow").map(String::as_str), Some("POST"));
    let (status, _, _) = raw_http(
        &srv.addr,
        &format!(
            "GET /no-such-route HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
            srv.addr
        ),
    )
    .unwrap();
    assert_eq!(status, 404);

    // 8. Slowloris partial client times out (408) WITHOUT blocking other clients!
    let mut slow = TcpStream::connect(&srv.addr).unwrap();
    slow.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    slow.write_all(
        format!(
            "POST /v1/systemone HTTP/1.1\r\nHost: {}\r\nAuthorization: {auth_hdr}\r\nContent-Type: application/json\r\nContent-Length: 500\r\n\r\n{{\"state\":\"partial",
            srv.addr
        )
        .as_bytes(),
    )
    .unwrap();
    slow.flush().unwrap();

    // Immediately verify another client is NOT blocked by the slow client.
    let t0 = Instant::now();
    let (fast_status, _, _) = raw_http(
        &srv.addr,
        &format!(
            "GET /healthz HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
            srv.addr
        ),
    )
    .unwrap();
    assert_eq!(fast_status, 200);
    assert!(
        t0.elapsed() < Duration::from_millis(500),
        "slowloris blocked another client"
    );

    let mut slow_resp = Vec::new();
    let _ = slow.read_to_end(&mut slow_resp);
    assert!(
        !slow_resp.is_empty(),
        "stalled Slowloris client must receive an HTTP 408 response, not a silent drop"
    );
    let (slow_status, _, _) = parse_http_response(&slow_resp).unwrap();
    assert_eq!(slow_status, 408, "slowloris must get 408 Request Timeout");

    // 9. GET / HTML page: exact CSP SHA-256, security headers, zero secret leakage
    let (status, headers, html) = raw_http(
        &srv.addr,
        &format!(
            "GET / HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
            srv.addr
        ),
    )
    .unwrap();
    assert_eq!(status, 200);
    assert!(
        headers
            .get("content-type")
            .is_some_and(|v| v.contains("text/html"))
    );
    assert_eq!(
        headers.get("x-content-type-options").map(String::as_str),
        Some("nosniff")
    );
    assert_eq!(
        headers.get("x-frame-options").map(String::as_str),
        Some("DENY")
    );
    assert_eq!(
        headers.get("referrer-policy").map(String::as_str),
        Some("no-referrer")
    );
    assert_eq!(
        headers.get("cache-control").map(String::as_str),
        Some("no-store")
    );
    assert!(!html.contains(secret), "HTML page must never leak API key");
    assert_eq!(
        html.matches("<script>").count(),
        1,
        "exactly one constant <script>"
    );
    assert!(!html.contains("<script src"), "no external scripts");
    let script_start = html.find("<script>").unwrap() + "<script>".len();
    let script_end = html[script_start..].find("</script>").unwrap() + script_start;
    let script_body = &html[script_start..script_end];
    let expected_hash = format!("'sha256-{}'", script_sha256(script_body));
    let header_csp = headers.get("content-security-policy").expect("CSP header");
    assert!(
        header_csp.contains(&expected_hash) && header_csp.contains("connect-src 'self'"),
        "HTTP CSP mismatch: {header_csp}"
    );
    assert!(
        html.contains(&expected_hash) && html.contains("connect-src 'self'"),
        "HTML meta CSP mismatch"
    );

    // 10. Privacy: verify server stdout/stderr logs contain ZERO input texts and ZERO secrets!
    let (stdout, stderr) = srv.stop_and_logs();
    let logs = format!("{stdout}\n{stderr}");
    let bearer_secret = format!("Bearer {secret}");
    for forbidden in [
        secret,
        bearer_secret.as_str(),
        "CANARY_PRIVATE_INPUT_TEXT_77491",
        "CANARY_MALFORMED_TEXT_88213",
        "CANARY_WRONG_KEY_55129",
        "Authorization:",
    ] {
        assert!(
            !logs.contains(forbidden),
            "server logs leaked forbidden string '{forbidden}':\n{logs}"
        );
    }
}

#[test]
fn serve_html_escapes_hostile_text_and_pins_constant_script_sha256() {
    use lemmata::model::Question;
    use lemmata::server::html::{SERVE_SCRIPT, ServePageInfo, render_serve_page, serve_csp};

    let hostile_model = "evil\"><script>alert(1)</script>'&";
    let hostile_qid = "q\"><img src=x onerror=alert(2)>";
    let hostile_lbl = "<svg onload=alert(3)>\"'";
    let hostile_path = "/tmp/schema\"><script>alert(4)</script>.json";

    let mut questions = BTreeMap::new();
    questions.insert(
        hostile_qid.to_string(),
        Question::new_choice(
            "Choose <script>alert(5)</script>",
            vec![hostile_lbl.to_string(), "safe_label".to_string()],
        ),
    );

    let info = ServePageInfo {
        display_model: hostile_model.to_string(),
        model_id: hostile_model.to_string(),
        eval_model_arg: "english".to_string(),
        bind_display: "127.0.0.1:8080".to_string(),
        is_loopback: true,
        auth_required: true,
        api_key_env: "LEMMATA_SERVE_API_KEY".to_string(),
        max_body_bytes: 1_048_576,
        max_concurrency: 8,
        timeout_secs: 30,
        questions,
        schema_path: Some(hostile_path.to_string()),
        schema_sha256: Some("abc123".to_string()),
        custom_labels: false,
        default_labels: "a,b".to_string(),
        default_instruction: "Pick".to_string(),
    };

    let html = render_serve_page(&info);
    // Zero injected scripts or raw hostile tags.
    assert_eq!(html.matches("<script>").count(), 1);
    assert!(!html.contains("<script>alert("));
    assert!(!html.contains("<img src=x"));
    assert!(!html.contains("<svg onload="));
    assert!(!html.contains("innerHTML"));

    // Script body MUST remain byte-for-byte identical to SERVE_SCRIPT and match CSP hash.
    let s0 = html.find("<script>").unwrap() + "<script>".len();
    let s1 = html[s0..].find("</script>").unwrap() + s0;
    assert_eq!(&html[s0..s1], SERVE_SCRIPT);
    let expected_csp = serve_csp();
    assert!(expected_csp.contains(&format!("'sha256-{}'", script_sha256(SERVE_SCRIPT))));
    assert!(html.contains(&expected_csp));
}

#[test]
fn remote_client_with_api_key_allow_abstain_and_smuggling_checks() {
    use lemmata::model::Question;
    use lemmata::model::remote::{RemoteClient, RemoteOptions, RemoteSpec};

    let secret = "bearer-key-for-remote-client-test";
    let srv = RunningServer::start(
        &[
            "--backend",
            "mock",
            "serve",
            "-c",
            "english",
            "--bind",
            "127.0.0.1:0",
            "--timeout-secs",
            "1",
        ],
        &[("LEMMATA_SERVE_API_KEY", secret)],
        &[],
    );

    // RemoteClient with matching key succeeds on choice (with allow_abstain), score, and noul.
    let spec = RemoteSpec::parse(&format!("{}|english", srv.url()))
        .unwrap()
        .unwrap();
    let client = RemoteClient::connect_with_env(&spec, &RemoteOptions::default(), |k| {
        (k == "LEMMATA_REMOTE_API_KEY").then(|| secret.into())
    })
    .expect("RemoteClient must connect with matching Bearer key");

    let mut q_choice: Question = serde_json::from_value(json!({
        "type": "choice",
        "instructions": "Route ticket",
        "criteria": {"billing": "Money", "technical": "Crash"},
        "allow_abstain": true
    }))
    .unwrap();
    let questions = BTreeMap::from([
        ("dept".to_string(), q_choice.clone()),
        (
            "sev".to_string(),
            Question::new_score("Severity", vec!["low".into(), "med".into(), "high".into()]),
        ),
        ("urgent".to_string(), Question::new_noul("Is this urgent?")),
    ]);
    let reply = client
        .ask("Our invoice was charged twice, refund please!", &questions)
        .expect("RemoteClient ask with allow_abstain must pass strict check");
    // 3 options including auto-added `abstain`.
    assert_eq!(reply.probabilities["dept"].len(), 3);
    let sum: f64 = reply.probabilities["dept"].iter().sum();
    assert!((sum - 1.0).abs() <= 1e-12, "sum={sum}");
    assert_eq!(reply.probabilities["sev"].len(), 3);
    assert_eq!(reply.probabilities["urgent"].len(), 2);

    // Without key, RemoteClient is rejected with 401.
    let bad = RemoteClient::connect_with_env(&spec, &RemoteOptions::default(), |_| None);
    assert!(bad.is_err(), "RemoteClient without key must be refused");

    // Smuggling & duplicate Host checks.
    let (status, _, _) = raw_http(
        &srv.addr,
        &format!(
            "GET /healthz HTTP/1.1\r\nHost: {}\r\nHost: {}\r\nConnection: close\r\n\r\n",
            srv.addr, srv.addr
        ),
    )
    .unwrap();
    assert_eq!(status, 400, "duplicate Host must be 400");

    let (status, _, _) = raw_http(
        &srv.addr,
        &format!(
            "POST /v1/systemone HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {secret}\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\nConnection: close\r\n\r\n0\r\n\r\n",
            srv.addr
        ),
    )
    .unwrap();
    assert_eq!(status, 400, "TE+CL smuggling must be 400");

    // HEAD / and HEAD /healthz succeed with empty body and non-zero Content-Length.
    let (status, headers, body) = raw_http(
        &srv.addr,
        &format!(
            "HEAD / HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
            srv.addr
        ),
    )
    .unwrap();
    assert_eq!(status, 200);
    assert!(body.is_empty());
    assert!(
        headers
            .get("content-length")
            .and_then(|v| v.parse::<usize>().ok())
            .is_some_and(|n| n > 500)
    );

    // Drip-feeding Slowloris client (1 byte every 250ms) still hits total 1s deadline -> 408!
    // Check for the server's 408 response between drips so we read it cleanly before extra writes
    // can trigger a TCP RST on a half-closed socket.
    let mut drip = TcpStream::connect(&srv.addr).unwrap();
    drip.set_read_timeout(Some(Duration::from_millis(250)))
        .unwrap();
    drip.write_all(b"GET /healthz HTTP/1.1\r\n").unwrap();
    let _ = drip.flush();
    let mut resp = Vec::new();
    let mut buf = [0u8; 1024];
    for _ in 0..10 {
        match drip.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                resp.extend_from_slice(&buf[..n]);
                let _ = drip.set_read_timeout(Some(Duration::from_secs(2)));
                let _ = drip.read_to_end(&mut resp);
                break;
            }
            Err(_) => {
                // Read timed out (~250ms elapsed): send one more header byte to simulate Slowloris drip.
                if drip.write_all(b"X").is_err() {
                    let _ = drip.set_read_timeout(Some(Duration::from_secs(2)));
                    let _ = drip.read_to_end(&mut resp);
                    break;
                }
                let _ = drip.flush();
            }
        }
    }
    assert!(
        !resp.is_empty(),
        "drip-feeding Slowloris client must receive an explicit HTTP 408 response"
    );
    let (st, _, _) = parse_http_response(&resp).unwrap();
    assert_eq!(st, 408, "drip-feeding Slowloris must time out with 408");

    // IPv6 loopback bind: accepts [::1]:<port> AND expanded [0:0:0:0:0:0:0:1]:<port>, rejects IPv4 127.0.0.1!
    if std::net::TcpListener::bind("[::1]:0").is_ok() {
        let srv6 = RunningServer::start(
            &[
                "--backend",
                "mock",
                "serve",
                "-c",
                "english",
                "--bind",
                "[::1]:0",
            ],
            &[],
            &["LEMMATA_SERVE_API_KEY"],
        );
        let p6 = srv6.addr.rsplit(':').next().unwrap();
        let (st1, _, _) = raw_http(
            &srv6.addr,
            &format!("GET /healthz HTTP/1.1\r\nHost: [::1]:{p6}\r\nConnection: close\r\n\r\n"),
        )
        .unwrap();
        assert_eq!(st1, 200, "IPv6 [::1]:<port> must be allowed");
        let (st2, _, _) = raw_http(
            &srv6.addr,
            &format!(
                "GET /healthz HTTP/1.1\r\nHost: [0:0:0:0:0:0:0:1]:{p6}\r\nConnection: close\r\n\r\n"
            ),
        )
        .unwrap();
        assert_eq!(st2, 200, "expanded IPv6 loopback must normalize to [::1]");
        let (st3, _, _) = raw_http(
            &srv6.addr,
            &format!("GET /healthz HTTP/1.1\r\nHost: 127.0.0.1:{p6}\r\nConnection: close\r\n\r\n"),
        )
        .unwrap();
        assert_eq!(st3, 403, "IPv4 Host on IPv6-only bind must be 403");
    }

    // Also verify default inline question works when server started without --schema.
    q_choice.allow_abstain = false;
    let (status, _, body) = post_json(
        &srv.addr,
        "/v1/systemone",
        r#"{"state":"My credit card invoice was billed twice"}"#,
        &[("Authorization", &format!("Bearer {secret}"))],
    )
    .unwrap();
    assert_eq!(status, 200, "default inline question failed: {body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["answers"]["classification"]["choice"], "billing");
}

#[cfg(unix)]
#[test]
fn idle_serve_exits_cleanly_on_sigterm_and_emits_realistic_curl_next() {
    use std::io::{BufRead, BufReader};
    use std::process::Stdio;

    let mut child = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .env("NO_COLOR", "1")
        .env("LEMMATA_BACKEND", "mock")
        .env_remove("LEMMATA_SERVE_API_KEY")
        .args(["serve", "-c", "english", "--bind", "127.0.0.1:0"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn lemmata serve");

    let stderr = child.stderr.take().unwrap();
    let mut reader = BufReader::new(stderr);
    let mut banner = String::new();
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(10) {
        let mut line = String::new();
        let n = reader.read_line(&mut line).unwrap_or(0);
        if n == 0 {
            break;
        }
        banner.push_str(&line);
        if banner.contains("lemmata eval -c ") {
            break;
        }
    }
    assert!(
        banner.contains("My card was charged twice on my last invoice"),
        "serve Next: curl must use concrete sentence instead of \"...\":\n{banner}"
    );
    assert!(
        !banner.contains("\"text\":\"...\""),
        "serve Next: curl must not contain literal \"...\" placeholder:\n{banner}"
    );

    // Send SIGTERM while completely idle (zero client connections made).
    let pid = child.id() as libc::pid_t;
    let sig_t0 = Instant::now();
    // SAFETY: `pid` is our live child process.
    let rc = unsafe { libc::kill(pid, libc::SIGTERM) };
    assert_eq!(rc, 0, "kill(SIGTERM) failed");

    let mut exited = None;
    while sig_t0.elapsed() < Duration::from_secs(3) {
        if let Some(status) = child.try_wait().expect("try_wait") {
            exited = Some(status);
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    let status = match exited {
        Some(status) => status,
        None => {
            let _ = child.kill();
            let _ = child.wait();
            panic!(
                "idle lemmata serve hung for >3s after SIGTERM (elapsed {:?})",
                sig_t0.elapsed()
            );
        }
    };
    let _ = child.wait();
    assert!(
        status.success(),
        "idle lemmata serve must exit cleanly with status 0 on SIGTERM, got {status:?}"
    );
}
