//! `lemmata guide` as a user runs it: write the sample files, run local recipes end-to-end,
//! exercise the live `serve` recipe on a local ephemeral port, and strictly validate all cloud/GPU
//! recipe commands against the CLI parser.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

use clap::CommandFactory;
use lemmata::cli::Cli;

/// Runs one shell line in `dir`, with `lemmata` on the PATH and the mock backend.
fn shell(dir: &Path, line: &str) -> Output {
    let bin = Path::new(env!("CARGO_BIN_EXE_lemmata")).parent().unwrap();
    let path = std::env::var("PATH").unwrap_or_default();
    Command::new("sh")
        .args(["-c", line])
        .current_dir(dir)
        .env("PATH", format!("{}:{path}", bin.display()))
        .env("LEMMATA_BACKEND", "mock")
        .env("LEMMATA_MODELS_DIR", dir.join("models"))
        .env("LEMMATA_ATTEST_KEY", "guide-test-key")
        .env("NO_COLOR", "1")
        .output()
        .unwrap()
}

fn stdout(dir: &Path, line: &str) -> String {
    let out = shell(dir, line);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "`{line}` failed: {err}");
    String::from_utf8(out.stdout).unwrap()
}

fn shell_words(command: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut word = String::new();
    let mut quote = None;
    let mut started = false;
    for c in command.chars() {
        match (quote, c) {
            (Some(q), c) if c == q => quote = None,
            (Some(_), c) => word.push(c),
            (None, '"' | '\'') => {
                quote = Some(c);
                started = true;
            }
            (None, c) if c.is_whitespace() => {
                if started {
                    words.push(std::mem::take(&mut word));
                    started = false;
                }
            }
            (None, c) => {
                word.push(c);
                started = true;
            }
        }
    }
    if started {
        words.push(word);
    }
    words
}

/// Strictly validates a `lemmata ...` command against `Cli::command()` and rejects hidden aliases.
fn validate_lemmata_parse(command: &str) -> Result<(), String> {
    let cli = Cli::command();
    let words = shell_words(command);
    let matches = match cli.clone().try_get_matches_from(words) {
        Ok(m) => m,
        Err(e) => {
            // `attest verify` reads its secret key from `LEMMATA_ATTEST_KEY` (exported in step 4).
            if e.kind() == clap::error::ErrorKind::MissingRequiredArgument
                && e.to_string().contains("--secret-key")
            {
                return Ok(());
            }
            return Err(format!("parse error for `{command}`: {e}"));
        }
    };
    let (mut cmd, mut args) = (&cli, &matches);
    while let Some((name, below)) = args.subcommand() {
        let Some(sub) = cmd.find_subcommand(name) else {
            return Err(format!("unknown subcommand `{name}` in `{command}`"));
        };
        if sub.is_hide_set() {
            return Err(format!("hidden v0.1 alias `{name}` in `{command}`"));
        }
        (cmd, args) = (sub, below);
    }
    Ok(())
}

/// Recipes whose commands run offline on mock weights without cloud accounts, Python/GPU, or a
/// foreground server daemon.
fn should_execute_directly(slug: &str, step_index: usize) -> bool {
    match slug {
        "quickstart" | "data" | "arena" | "calibration" | "scaling" | "production" => true,
        // `finetune prepare` runs offline on the splits produced by `data`.
        "finetune" => step_index == 0,
        _ => false,
    }
}

fn http_get(addr: &str, path: &str) -> Option<String> {
    let mut stream = TcpStream::connect(addr).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let req = format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).ok()?;
    let mut resp = String::new();
    stream.read_to_string(&mut resp).ok()?;
    Some(resp)
}

fn http_post_json(addr: &str, path: &str, body: &str) -> Option<String> {
    let mut stream = TcpStream::connect(addr).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).ok()?;
    let mut resp = String::new();
    stream.read_to_string(&mut resp).ok()?;
    Some(resp)
}

#[test]
fn every_recipe_command_runs_on_the_sample_files() {
    let dir = std::env::temp_dir().join(format!("lemmata_guide_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    // `schema optimize` and `dataset verify` count tokens with the model's tokenizer.
    std::fs::create_dir_all(dir.join("models/laya")).unwrap();
    let tokenizer = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
        "decoder": null, "model": {"type": "WordLevel", "vocab": {"?": 0}, "unk_token": "?"},
    });
    std::fs::write(
        dir.join("models/laya/tokenizer.json"),
        tokenizer.to_string(),
    )
    .unwrap();

    stdout(&dir, "lemmata guide --samples .");
    let printed = stdout(&dir, "lemmata guide");
    let recipes: serde_json::Value =
        serde_json::from_str(&stdout(&dir, "lemmata guide --json")).unwrap();

    let mut slugs = Vec::new();
    let mut failures = Vec::new();
    for recipe in recipes.as_array().unwrap() {
        let slug = recipe["slug"].as_str().unwrap();
        slugs.push(slug);
        for (idx, step) in recipe["steps"].as_array().unwrap().iter().enumerate() {
            let command = step[1].as_str().unwrap();
            // A command that shares its line with other text cannot be copied.
            if !printed.lines().any(|line| line.trim() == command) {
                failures.push(format!("not printed on its own line: {command}"));
            }
            if command.starts_with("lemmata ")
                && let Err(e) = validate_lemmata_parse(command)
            {
                failures.push(e);
            }
            if should_execute_directly(slug, idx) {
                let out = shell(&dir, command);
                // `dataset verify` on the tiny 24-row sample genuinely flags small-sample cal/class
                // floors with exit 1; verify it ran the real preflight report cleanly.
                let expected_small_sample_gate = slug == "data"
                    && command.starts_with("lemmata dataset verify ")
                    && out.status.code() == Some(1)
                    && String::from_utf8_lossy(&out.stdout).contains("CAL_CONFORMAL_TRIVIAL_FLOOR");
                if !out.status.success() && !expected_small_sample_gate {
                    let err = String::from_utf8_lossy(&out.stderr);
                    failures.push(format!("exit {:?}: {command}\n{err}", out.status.code()));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));

    // Verify the `serve` recipe end-to-end against a real ephemeral `lemmata serve` process.
    struct ChildGuard(std::process::Child);
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    let probe_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = probe_listener.local_addr().unwrap().port();
    drop(probe_listener);
    let addr = format!("127.0.0.1:{port}");
    let _server = ChildGuard(
        Command::new(env!("CARGO_BIN_EXE_lemmata"))
            .current_dir(&dir)
            .env("LEMMATA_BACKEND", "mock")
            .env("LEMMATA_MODELS_DIR", dir.join("models"))
            .args([
                "serve",
                "-c",
                "english",
                "--schema",
                "schema/questions.json",
                "--port",
                &port.to_string(),
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn lemmata serve"),
    );

    let deadline = Instant::now() + Duration::from_secs(10);
    let mut health = None;
    while Instant::now() < deadline {
        if let Some(resp) = http_get(&addr, "/healthz")
            && resp.contains("200 OK")
        {
            health = Some(resp);
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let health = health.expect("lemmata serve did not become healthy on /healthz");
    assert!(health.contains("\"ok\""), "{health}");

    let reply = http_post_json(
        &addr,
        "/v1/systemone",
        r#"{"state":"My card was charged twice"}"#,
    )
    .expect("POST /v1/systemone failed");
    assert!(reply.contains("200 OK"), "{reply}");
    assert!(reply.contains("\"answers\""), "{reply}");

    let eval_cmd = format!(
        "lemmata eval -c 'http://{addr}|english' --file data/customer_support.jsonl --schema schema/questions.json"
    );
    let eval_out = shell(&dir, &eval_cmd);
    drop(_server);
    assert!(
        eval_out.status.success(),
        "`{eval_cmd}` failed: {}",
        String::from_utf8_lossy(&eval_out.stderr)
    );

    // `lemmata guide --help` names these topics. Each one selects its own recipe.
    let topics = [
        "quickstart",
        "data",
        "arena",
        "calibration",
        "scaling",
        "finetune",
        "aws",
        "climb",
        "serve",
        "production",
    ];
    assert_eq!(slugs, topics);
    for topic in topics {
        let one = stdout(&dir, &format!("lemmata guide {topic}"));
        assert_eq!(one.matches("[topic: ").count(), 1, "{topic}");
        assert!(one.contains(&format!("[topic: {topic}]")));
    }

    // A second `--samples` keeps a file that the user changed, and restores a missing one.
    let (edited, missing) = ("data/customer_support.jsonl", "schema/questions.json");
    std::fs::write(dir.join(edited), "mine").unwrap();
    std::fs::remove_file(dir.join(missing)).unwrap();
    stdout(&dir, "lemmata guide --samples .");
    assert_eq!(std::fs::read_to_string(dir.join(edited)).unwrap(), "mine");
    assert!(dir.join(missing).exists());
    std::fs::remove_dir_all(&dir).unwrap();
}
