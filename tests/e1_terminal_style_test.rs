//! Package E1 regression tests: unified terminal style (`crate::ui::term`),
//! zero emoji in user-facing output, `<= 80`-column frameless tables, grouped
//! warnings, `--json` stdout purity, and exact CSV-to-served-model `Next:` chain.

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use clap::CommandFactory;
use lemmata::cli::Cli;
use lemmata::ui::term::{ColorMode, display_width, render_next, shell_quote, strip_ansi};
use serde_json::Value;

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "lemmata-e1-{prefix}-{}-{nanos}-{seq}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_lemmata"))
}

fn contains_emoji(s: &str) -> bool {
    s.chars().any(is_emoji)
}

fn is_emoji(c: char) -> bool {
    let cp = c as u32;
    // Allowed UI symbols: ✓ (U+2713), ✗ (U+2717), ▸ (U+25B8), ▾ (U+25BE),
    // arrows →/←, bullets •/·, ellipsis …, math/dashes, progress blocks █/░,
    // and tree connectors (checked separately for tables).
    if matches!(
        c,
        '✓' | '✗'
            | '▸'
            | '▾'
            | '─'
            | '━'
            | '│'
            | '┌'
            | '┐'
            | '└'
            | '┘'
            | '├'
            | '┤'
            | '┬'
            | '┴'
            | '┼'
            | '═'
            | '╔'
            | '╗'
            | '╚'
            | '╝'
            | '╠'
            | '╣'
            | '╦'
            | '╩'
            | '╬'
            | '•'
            | '·'
            | '…'
            | '—'
            | '–'
            | '→'
            | '←'
            | '≥'
            | '≤'
            | '±'
            | '×'
            | '≈'
            | '≠'
            | '∞'
            | '█'
            | '░'
            | '●'
            | '○'
            | '■'
            | '□'
            | '▪'
            | '▫'
            | '◆'
            | '◇'
            | '▲'
            | '△'
            | '▼'
            | '▽'
            | '◄'
            | '►'
            | '★'
            | '☆'
    ) {
        return false;
    }
    matches!(
        cp,
        0x1F000..=0x1FAFF
            | 0x2139
            | 0x2300..=0x23FF
            | 0x2600..=0x27BF
            | 0x2B00..=0x2BFF
            | 0xFE0F
    )
}

fn has_box_drawing_or_rule(s: &str) -> bool {
    s.chars().any(|c| {
        matches!(
            c,
            '┌' | '┐'
                | '└'
                | '┘'
                | '├'
                | '┤'
                | '┬'
                | '┴'
                | '┼'
                | '│'
                | '═'
                | '╔'
                | '╗'
                | '╚'
                | '╝'
                | '╠'
                | '╣'
                | '╦'
                | '╩'
                | '╬'
                | '─'
                | '━'
        )
    }) || s.contains("+---")
        || s.contains("====")
}

fn has_ansi(s: &str) -> bool {
    s.contains('\x1b') || s.contains('\u{009b}')
}

fn run_cli(dir: &Path, args: &[&str]) -> (i32, String, String) {
    let out = Command::new(bin())
        .current_dir(dir)
        .env("NO_COLOR", "1")
        .env("LEMMATA_BACKEND", "mock")
        .env("LEMMATA_CACHE_DIR", dir.join(".cache"))
        .args(args)
        .output()
        .expect("run lemmata");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// Extracts full commands from any `Next:` footer block (joining ` \` line continuations).
fn extract_next_commands(output: &str) -> Vec<String> {
    let mut cmds = Vec::new();
    let lines: Vec<&str> = output.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        if lines[i].trim() == "Next:" {
            i += 1;
            let mut cur = String::new();
            while i < lines.len() {
                let raw = lines[i];
                if raw.trim().is_empty() || !raw.starts_with("  ") {
                    break;
                }
                let trimmed = raw.trim();
                if let Some(prefix) = trimmed.strip_suffix(" \\") {
                    if !cur.is_empty() {
                        cur.push(' ');
                    }
                    cur.push_str(prefix);
                } else {
                    if !cur.is_empty() {
                        cur.push(' ');
                    }
                    cur.push_str(trimmed);
                    cmds.push(std::mem::take(&mut cur));
                }
                i += 1;
            }
            if !cur.is_empty() {
                cmds.push(cur);
            }
        } else {
            i += 1;
        }
    }
    cmds
}

/// Splits a POSIX shell command into argv words (supporting single and double quotes).
fn split_posix_words(cmd: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut chars = cmd.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            ' ' | '\t' => {
                if in_token {
                    out.push(std::mem::take(&mut cur));
                    in_token = false;
                }
            }
            '\'' => {
                in_token = true;
                for sc in chars.by_ref() {
                    if sc == '\'' {
                        break;
                    }
                    cur.push(sc);
                }
            }
            '"' => {
                in_token = true;
                while let Some(dc) = chars.next() {
                    if dc == '"' {
                        break;
                    }
                    if dc == '\\' {
                        if let Some(next) = chars.next() {
                            cur.push(next);
                        }
                    } else {
                        cur.push(dc);
                    }
                }
            }
            '\\' => {
                in_token = true;
                if let Some(next) = chars.next() {
                    cur.push(next);
                }
            }
            _ => {
                in_token = true;
                cur.push(c);
            }
        }
    }
    if in_token {
        out.push(cur);
    }
    out
}

fn assert_next_commands_parse(context: &str, text: &str) {
    for cmd in extract_next_commands(text) {
        if !cmd.starts_with("lemmata ") {
            continue;
        }
        let argv = split_posix_words(&cmd);
        let parsed = Cli::command().try_get_matches_from(&argv);
        assert!(
            parsed.is_ok(),
            "{context}: emitted Next: command failed to parse with Cli:\n  cmd: {cmd}\n  argv: {argv:?}\n  err: {}",
            parsed.unwrap_err()
        );
    }
}

fn assert_clean_terminal_output(cmd: &str, stdout: &str, stderr: &str) {
    assert!(
        !contains_emoji(stdout),
        "{cmd}: emoji found in stdout:\n{stdout}"
    );
    assert!(
        !contains_emoji(stderr),
        "{cmd}: emoji found in stderr:\n{stderr}"
    );
    assert!(
        !has_ansi(stdout),
        "{cmd}: ANSI escape found in stdout under NO_COLOR=1:\n{stdout}"
    );
    assert!(
        !has_ansi(stderr),
        "{cmd}: ANSI escape found in stderr under NO_COLOR=1:\n{stderr}"
    );
    assert!(
        !has_box_drawing_or_rule(stdout),
        "{cmd}: box-drawing border or heavy rule found in stdout:\n{stdout}"
    );
    for (idx, line) in stdout.lines().enumerate() {
        let w = display_width(&strip_ansi(line));
        assert!(
            w <= 80,
            "{cmd}: stdout line {} exceeds 80 columns ({w} cols): {line:?}\nFULL:\n{stdout}",
            idx + 1
        );
    }
    assert_next_commands_parse(cmd, stdout);
    assert_next_commands_parse(cmd, stderr);
}

fn write_sample_csv(dir: &Path) {
    let mut csv = String::from("id,text,department,urgency,needs_human\n");
    let orgs = [
        "Northwind",
        "Apex",
        "Helios",
        "Cinder",
        "Meridian",
        "Kestrel",
        "Boreal",
        "Vanguard",
        "Solstice",
        "Redwood",
        "Pinnacle",
        "Harbor",
        "Summit",
        "Cascade",
        "Cobalt",
        "Aurelia",
        "Loomis",
        "Quarry",
        "Stratos",
        "Alder",
        "Cypress",
        "Falcon",
        "Granite",
        "Horizon",
    ];
    let topics = [
        (
            "billing",
            "0",
            "false",
            "invoice PDF receipt archive download",
        ),
        (
            "billing",
            "1",
            "true",
            "credit card duplicate statement charge",
        ),
        (
            "billing",
            "2",
            "true",
            "enterprise wire transfer urgent refund",
        ),
        (
            "technical",
            "0",
            "false",
            "GraphQL pagination cursor documentation",
        ),
        (
            "technical",
            "1",
            "true",
            "staging webhook delivery timeout retry",
        ),
        (
            "technical",
            "2",
            "true",
            "production API gateway 503 outage",
        ),
        (
            "sales",
            "0",
            "false",
            "nonprofit annual seat volume discount",
        ),
        (
            "sales",
            "1",
            "false",
            "fifty additional enterprise license quote",
        ),
        (
            "sales",
            "2",
            "true",
            "SOC2 security review questionnaire deadline",
        ),
    ];
    let details = [
        "from our Lisbon branch office",
        "for the quarterly finance audit",
        "affecting mobile checkout customers",
        "after migrating our SSO provider",
        "before the Friday board review",
        "on our European cluster region",
        "during scheduled database maintenance",
        "when onboarding twenty new analysts",
        "across three subsidiary workspaces",
        "following yesterday's certificate renewal",
    ];
    for i in 0..216 {
        let org = orgs[i % orgs.len()];
        let (dept, urg, human, topic) = topics[(i / 24) % topics.len()];
        let detail = details[(i * 7 + i / 9) % details.len()];
        // Include one NFD decomposed character in row 0 so `dataset doctor` finds a fixable issue.
        let prefix = if i == 0 { "Cafe\u{0301} " } else { "" };
        let text = format!("{prefix}{org} team reports {topic} {detail} (case {i}).");
        csv.push_str(&format!("t{i:03},\"{text}\",{dept},{urg},{human}\n"));
    }
    std::fs::write(dir.join("tickets.csv"), csv).unwrap();
}

/// Static scan: zero emoji and zero `comfy_table` imports remain in any E1-owned
/// source file under `src/` (excluding E2's files and unit test fixtures).
#[test]
fn static_scan_zero_emoji_and_zero_comfy_table_in_all_src() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let src_dir = manifest_dir.join("src");

    let mut stack = vec![src_dir];
    let mut emoji_hits = Vec::new();
    let mut comfy_hits = Vec::new();

    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                continue;
            }
            let rel = path
                .strip_prefix(manifest_dir)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            let text = std::fs::read_to_string(&path).unwrap();
            // Strip `#[cfg(test)]` tail so UTF-8 emoji unit-test fixtures (e.g. span.rs) stay valid.
            let prod_code = text.split("\n#[cfg(test)]").next().unwrap_or(&text);

            for (idx, line) in prod_code.lines().enumerate() {
                let trimmed = line.trim_start();
                if trimmed.starts_with("//") {
                    continue;
                }
                if rel != "src/ui/term.rs" && contains_emoji(line) {
                    emoji_hits.push(format!("{rel}:{}: {}", idx + 1, trimmed));
                }
                if line.contains("comfy_table") {
                    comfy_hits.push(format!("{rel}:{}: {}", idx + 1, trimmed));
                }
            }
        }
    }

    assert!(
        emoji_hits.is_empty(),
        "Found emoji in {} owned source line(s):\n{}",
        emoji_hits.len(),
        emoji_hits.join("\n")
    );
    assert!(
        comfy_hits.is_empty(),
        "Found comfy_table in {} owned source line(s):\n{}",
        comfy_hits.len(),
        comfy_hits.join("\n")
    );
}

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Full end-to-end CSV-to-served-model workflow chain:
/// `schema infer` -> `dataset import` -> `dataset doctor` -> `dataset split`
/// -> `dataset verify` -> `eval` -> `compare --paired` -> `defer fit` -> `serve`.
/// Every command uses frameless `<= 80`-col tables, zero emoji, zero ANSI under
/// `NO_COLOR=1`, and emits an exact copyable `Next:` command with real file names.
#[test]
fn csv_to_serve_next_chain_and_terminal_style() {
    let tmp = TempDir::new("chain");
    let dir = tmp.path();
    write_sample_csv(dir);

    // 1. schema infer
    let (code, out, err) = run_cli(
        dir,
        &[
            "schema",
            "infer",
            "--data",
            "tickets.csv",
            "--output",
            "schema.json",
        ],
    );
    assert_eq!(code, 0, "schema infer failed:\n{out}\n{err}");
    assert_clean_terminal_output("schema infer", &out, &err);
    assert!(
        out.contains("Next:")
            && out.contains("lemmata dataset import")
            && out.contains("--file tickets.csv")
            && out.contains("--schema schema.json")
            && out.contains("--output imported.jsonl"),
        "schema infer missing Next: import chain:\n{out}"
    );

    // 2. dataset import
    let (code, out, err) = run_cli(
        dir,
        &[
            "dataset",
            "import",
            "--file",
            "tickets.csv",
            "--schema",
            "schema.json",
            "--output",
            "imported.jsonl",
        ],
    );
    assert_eq!(code, 0, "dataset import failed:\n{out}\n{err}");
    assert_clean_terminal_output("dataset import", &out, &err);
    assert!(
        out.contains("Next:")
            && out.contains("lemmata dataset doctor")
            && out.contains("--file imported.jsonl")
            && out.contains("--schema schema.json")
            && out.contains("--fix")
            && out.contains("--out clean.jsonl"),
        "dataset import missing Next: doctor chain:\n{out}"
    );

    // 3a. dataset doctor (read-only check -> suggests --fix)
    let (code, out, err) = run_cli(
        dir,
        &[
            "dataset",
            "doctor",
            "--file",
            "imported.jsonl",
            "--schema",
            "schema.json",
        ],
    );
    assert_eq!(code, 0, "dataset doctor (check) failed:\n{out}\n{err}");
    assert_clean_terminal_output("dataset doctor (check)", &out, &err);
    assert!(
        out.contains("Next:")
            && out.contains("lemmata dataset doctor")
            && out.contains("--fix")
            && out.contains("--out clean.jsonl"),
        "dataset doctor (read-only) missing Next: --fix command:\n{out}"
    );

    // 3b. dataset doctor --fix -> suggests dataset split
    let (code, out, err) = run_cli(
        dir,
        &[
            "dataset",
            "doctor",
            "--file",
            "imported.jsonl",
            "--schema",
            "schema.json",
            "--fix",
            "--out",
            "clean.jsonl",
            "--html-out",
            "doctor.html",
        ],
    );
    assert_eq!(code, 0, "dataset doctor --fix failed:\n{out}\n{err}");
    assert_clean_terminal_output("dataset doctor --fix", &out, &err);
    assert!(
        out.contains("Next:")
            && out.contains("lemmata dataset split")
            && out.contains("--file clean.jsonl")
            && out.contains("--schema schema.json")
            && out.contains("--out-dir splits"),
        "dataset doctor --fix missing Next: split chain:\n{out}"
    );

    // 4. dataset split
    let (code, out, err) = run_cli(
        dir,
        &[
            "dataset",
            "split",
            "--file",
            "clean.jsonl",
            "--schema",
            "schema.json",
            "--out-dir",
            "splits",
        ],
    );
    assert_eq!(code, 0, "dataset split failed:\n{out}\n{err}");
    assert_clean_terminal_output("dataset split", &out, &err);
    assert!(
        out.contains("Next:")
            && out.contains("lemmata dataset verify")
            && out.contains("--split-dir splits")
            && out.contains("--schema schema.json"),
        "dataset split missing Next: verify chain:\n{out}"
    );

    // 5. dataset verify
    let (code, out, err) = run_cli(
        dir,
        &[
            "dataset",
            "verify",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "-c",
            "multilingual",
        ],
    );
    assert_eq!(code, 0, "dataset verify failed:\n{out}\n{err}");
    assert_clean_terminal_output("dataset verify", &out, &err);
    assert!(
        out.contains("Next:")
            && out.contains("lemmata finetune run")
            && out.contains("--split-dir splits")
            && out.contains("--schema schema.json")
            && out.contains("-c multilingual")
            && out.contains("--out runs/ft"),
        "dataset verify missing Next: finetune chain:\n{out}"
    );

    // 6. eval
    let (code, out, err) = run_cli(
        dir,
        &[
            "eval",
            "-c",
            "multilingual",
            "--file",
            "splits/test.jsonl",
            "--schema",
            "schema.json",
        ],
    );
    assert_eq!(code, 0, "eval failed:\n{out}\n{err}");
    assert_clean_terminal_output("eval", &out, &err);
    assert!(
        out.starts_with("✓ ") || out.starts_with("! "),
        "eval should lead with result headline:\n{out}"
    );
    assert!(
        out.contains("Next:")
            && out.contains("lemmata serve")
            && out.contains("-c multilingual")
            && out.contains("--schema schema.json"),
        "eval missing Next: serve chain:\n{out}"
    );

    // 7. compare --paired
    let (code, out, err) = run_cli(
        dir,
        &[
            "compare",
            "--paired",
            "--base",
            "english",
            "--candidate",
            "multilingual",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
        ],
    );
    assert_eq!(code, 0, "compare --paired failed:\n{out}\n{err}");
    assert_clean_terminal_output("compare --paired", &out, &err);
    assert!(
        out.contains("Next:"),
        "compare --paired missing Next: footer:\n{out}"
    );
    // Repeated per-question conformal reliability warnings must be grouped, not repeated 3x.
    let combined = format!("{out}\n{err}");
    let conformal_mentions = combined.matches("prediction sets").count()
        + combined.matches("Prediction sets").count()
        + combined.matches("conformal").count();
    assert!(
        conformal_mentions <= 1,
        "repeated conformal warnings should be collapsed into 1 grouped warning:\n{combined}"
    );

    // 8. defer fit (relaxed target so mock model certifies cleanly)
    let (code, out, err) = run_cli(
        dir,
        &[
            "defer",
            "fit",
            "-c",
            "multilingual",
            "--val-data",
            "splits/cal.jsonl",
            "--schema",
            "schema.json",
            "--target-accuracy",
            "0.05",
            "--export-policy",
            "policy.json",
        ],
    );
    assert_eq!(code, 0, "defer fit failed:\n{out}\n{err}");
    assert_clean_terminal_output("defer fit", &out, &err);
    assert!(
        out.contains("Next:")
            && out.contains("lemmata defer run")
            && out.contains("--policy policy.json"),
        "defer fit missing Next: defer run chain:\n{out}"
    );

    // 9. serve (bind ephemeral port 0, check startup banner & curl Next:, then stop)
    let mut child = ChildGuard(
        Command::new(bin())
            .current_dir(dir)
            .env("NO_COLOR", "1")
            .env("LEMMATA_BACKEND", "mock")
            .args([
                "serve",
                "-c",
                "multilingual",
                "--schema",
                "schema.json",
                "--port",
                "0",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn serve"),
    );
    let stderr_pipe = child.0.stderr.take().unwrap();
    let mut reader = BufReader::new(stderr_pipe);
    let mut banner = String::new();
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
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
    drop(child);
    assert!(
        !contains_emoji(&banner) && !has_ansi(&banner),
        "serve banner has emoji or ANSI:\n{banner}"
    );
    assert!(
        banner.contains("http://127.0.0.1:")
            && banner.contains("Next:")
            && banner.contains("curl -s 'http://127.0.0.1:")
            && banner.contains("/v1/systemone'"),
        "serve banner missing listening URL or quoted curl Next: command:\n{banner}"
    );
    assert_next_commands_parse("serve", &banner);
}

/// All other core commands follow the unified style (zero emoji, zero box borders,
/// `<= 80` cols, zero ANSI under `NO_COLOR=1`) and keep `--json` stdout 100 % valid JSON.
#[test]
fn remaining_commands_terminal_style_and_json_purity() {
    let tmp = TempDir::new("chain");
    let dir = tmp.path();
    write_sample_csv(dir);

    // Prepare schema + clean splits first.
    assert_eq!(
        run_cli(
            dir,
            &[
                "schema",
                "infer",
                "--data",
                "tickets.csv",
                "--output",
                "schema.json",
            ]
        )
        .0,
        0
    );
    assert_eq!(
        run_cli(
            dir,
            &[
                "dataset",
                "import",
                "--file",
                "tickets.csv",
                "--schema",
                "schema.json",
                "--output",
                "imported.jsonl",
            ]
        )
        .0,
        0
    );
    assert_eq!(
        run_cli(
            dir,
            &[
                "dataset",
                "split",
                "--file",
                "imported.jsonl",
                "--schema",
                "schema.json",
                "--out-dir",
                "splits",
            ]
        )
        .0,
        0
    );

    // Human-readable runs: zero emoji, zero box borders, <= 80 cols.
    let human_cmds: &[(&str, &[&str])] = &[
        (
            "schema validate",
            &["schema", "validate", "schema.json", "-c", "multilingual"],
        ),
        (
            "finetune prepare",
            &[
                "finetune",
                "prepare",
                "--split-dir",
                "splits",
                "--schema",
                "schema.json",
                "-c",
                "multilingual",
                "--out",
                "runs/ft",
            ],
        ),
        (
            "classify",
            &[
                "classify",
                "-c",
                "multilingual",
                "--schema",
                "schema.json",
                "Production API is down right now",
            ],
        ),
        (
            "explain",
            &[
                "explain",
                "-c",
                "multilingual",
                "--schema",
                "schema.json",
                "Production API is down right now",
            ],
        ),
        (
            "bench",
            &[
                "bench",
                "-c",
                "multilingual",
                "--file",
                "splits/test.jsonl",
                "--schema",
                "schema.json",
                "--iterations",
                "1",
                "--warmup",
                "0",
            ],
        ),
        (
            "calibrate",
            &[
                "calibrate",
                "-c",
                "multilingual",
                "--val-data",
                "splits/cal.jsonl",
                "--schema",
                "schema.json",
                "--min-bucket-samples",
                "2",
                "--export-config",
                "cal.json",
            ],
        ),
        (
            "conformal fit",
            &[
                "conformal",
                "fit",
                "-c",
                "multilingual",
                "--file",
                "splits/cal.jsonl",
                "--schema",
                "schema.json",
                "--output",
                "conf.json",
            ],
        ),
        (
            "conformal eval",
            &[
                "conformal",
                "eval",
                "-c",
                "multilingual",
                "--file",
                "splits/test.jsonl",
                "--profile",
                "conf.json",
            ],
        ),
        (
            "ood fit",
            &[
                "ood",
                "fit",
                "-c",
                "multilingual",
                "--file",
                "splits/train.jsonl",
                "--schema",
                "schema.json",
                "--question",
                "department",
                "--output",
                "ood.json",
            ],
        ),
        (
            "ood score",
            &[
                "ood",
                "score",
                "-c",
                "multilingual",
                "--file",
                "splits/test.jsonl",
                "--profile",
                "ood.json",
            ],
        ),
        ("cache stats", &["cache", "stats"]),
        ("gpu doctor", &["gpu", "doctor"]),
    ];

    for (name, args) in human_cmds {
        let (code, out, err) = run_cli(dir, args);
        assert_eq!(code, 0, "{name} failed:\n{out}\n{err}");
        assert_clean_terminal_output(name, &out, &err);
    }

    // Machine `--json` runs: stdout MUST be 100 % pure JSON (no Next:, no ANSI, no emoji).
    let json_cmds: &[(&str, &[&str])] = &[
        (
            "dataset import --json",
            &[
                "dataset",
                "import",
                "--file",
                "tickets.csv",
                "--schema",
                "schema.json",
                "--output",
                "imported2.jsonl",
                "--json",
            ],
        ),
        (
            "dataset doctor --json",
            &[
                "dataset",
                "doctor",
                "--file",
                "imported.jsonl",
                "--schema",
                "schema.json",
                "--json",
            ],
        ),
        (
            "dataset verify --json",
            &[
                "dataset",
                "verify",
                "--split-dir",
                "splits",
                "--schema",
                "schema.json",
                "--json",
            ],
        ),
        (
            "eval --json",
            &[
                "eval",
                "-c",
                "multilingual",
                "--file",
                "splits/test.jsonl",
                "--schema",
                "schema.json",
                "--json",
            ],
        ),
        (
            "compare --paired --json",
            &[
                "compare",
                "--paired",
                "--base",
                "english",
                "--candidate",
                "multilingual",
                "--split-dir",
                "splits",
                "--schema",
                "schema.json",
                "--json",
            ],
        ),
        (
            "defer fit --json",
            &[
                "defer",
                "fit",
                "-c",
                "multilingual",
                "--val-data",
                "splits/cal.jsonl",
                "--schema",
                "schema.json",
                "--target-accuracy",
                "0.05",
                "--json",
            ],
        ),
        (
            "bench --json",
            &[
                "bench",
                "-c",
                "multilingual",
                "--file",
                "splits/test.jsonl",
                "--schema",
                "schema.json",
                "--iterations",
                "1",
                "--warmup",
                "0",
                "--json",
            ],
        ),
        (
            "calibrate --json",
            &[
                "calibrate",
                "-c",
                "multilingual",
                "--val-data",
                "splits/cal.jsonl",
                "--schema",
                "schema.json",
                "--min-bucket-samples",
                "2",
                "--json",
            ],
        ),
        ("cache stats --json", &["cache", "stats", "--json"]),
        ("gpu doctor --json", &["gpu", "doctor", "--json"]),
        (
            "explain --json",
            &[
                "explain",
                "-c",
                "multilingual",
                "--schema",
                "schema.json",
                "Production API is down",
                "--json",
            ],
        ),
    ];

    for (name, args) in json_cmds {
        let (code, out, err) = run_cli(dir, args);
        assert_eq!(code, 0, "{name} failed:\n{out}\n{err}");
        assert!(
            !has_ansi(&out),
            "{name}: ANSI escape in JSON stdout:\n{out}"
        );
        assert!(
            !out.contains("Next:"),
            "{name}: Next: leaked into JSON stdout:\n{out}"
        );
        assert!(
            !contains_emoji(&err),
            "{name}: emoji found in stderr:\n{err}"
        );
        let parsed: Result<Value, _> = serde_json::from_str(&out);
        assert!(
            parsed.is_ok(),
            "{name}: stdout is not pure valid JSON ({:?}):\n{out}",
            parsed.err()
        );
    }

    // Extra coverage: attest verify (via classify --receipts), ensemble, and taxonomy validate/bench.
    let (code, _, err) = run_cli(
        dir,
        &[
            "classify",
            "-c",
            "multilingual",
            "--schema",
            "schema.json",
            "--file",
            "splits/test.jsonl",
            "--limit",
            "3",
            "--receipts",
            "receipts.jsonl",
            "--attest-key",
            "test-secret-key",
            "--format",
            "jsonl",
        ],
    );
    assert_eq!(code, 0, "classify --receipts failed:\n{err}");
    assert!(!contains_emoji(&err) && !has_ansi(&err), "{err}");

    let (code, out, err) = run_cli(
        dir,
        &[
            "attest",
            "verify",
            "--receipt-log",
            "receipts.jsonl",
            "--secret-key",
            "test-secret-key",
        ],
    );
    assert_eq!(code, 0, "attest verify failed:\n{out}\n{err}");
    assert_clean_terminal_output("attest verify", &out, &err);
    assert!(
        out.contains("VERIFIED"),
        "attest verify missing VERIFIED:\n{out}"
    );

    let (code, out, err) = run_cli(
        dir,
        &[
            "ensemble",
            "--checkpoints",
            "english,multilingual",
            "--schema",
            "schema.json",
            "--text",
            "Production API is down right now",
        ],
    );
    assert_eq!(code, 0, "ensemble failed:\n{out}\n{err}");
    assert_clean_terminal_output("ensemble", &out, &err);

    // Taxonomy validate & bench (using repo's taxonomy fixture).
    let tax_schema = Path::new(env!("CARGO_MANIFEST_DIR")).join("schema/taxonomy_example.json");
    if tax_schema.exists() {
        std::fs::copy(&tax_schema, dir.join("taxonomy.json")).unwrap();
        let (code, out, err) = run_cli(
            dir,
            &[
                "taxonomy",
                "validate",
                "--schema",
                "taxonomy.json",
                "-c",
                "multilingual",
            ],
        );
        assert_eq!(code, 0, "taxonomy validate failed:\n{out}\n{err}");
        assert_clean_terminal_output("taxonomy validate", &out, &err);
    }

    // Grouped conformal warning check: on a tiny cal split (10 items < 19),
    // compare --paired collapses all 3 per-question conformal notices into 1 grouped `!` line
    // on stderr (results stay on stdout), pointing to `--json` (not nonexistent `--verbose`).
    let small_cal: String = std::fs::read_to_string(dir.join("splits/cal.jsonl"))
        .unwrap()
        .lines()
        .take(10)
        .map(|l| format!("{l}\n"))
        .collect();
    std::fs::write(dir.join("small_cal.jsonl"), small_cal).unwrap();
    let (code, out, err) = run_cli(
        dir,
        &[
            "compare",
            "--paired",
            "--base",
            "english",
            "--candidate",
            "multilingual",
            "--file",
            "splits/test.jsonl",
            "--cal-file",
            "small_cal.jsonl",
            "--schema",
            "schema.json",
        ],
    );
    assert_eq!(code, 0, "compare small cal failed:\n{out}\n{err}");
    assert_clean_terminal_output("compare small cal", &out, &err);
    assert!(
        err.contains("Prediction sets of 3 questions are not reliable")
            && err.contains("--json")
            && !err.contains("--verbose"),
        "expected grouped 3-question conformal warning on stderr with --json hint:\nstderr:\n{err}\nstdout:\n{out}"
    );
    assert!(
        !out.contains("Prediction sets of 3 questions are not reliable"),
        "warning leaked to stdout instead of stderr:\n{out}"
    );
}

/// Every emitted `Next:` command parses cleanly with `Cli::command().try_get_matches_from`,
/// and hostile escape bytes cannot break out of POSIX single quotes.
#[test]
fn next_commands_parse_cleanly_and_quote_safely() {
    // 1. Escape byte before closing quote cannot break shell quoting after render_next.
    let raw = format!(
        "lemmata eval --file {} --schema {}",
        shell_quote("a\x1b"),
        shell_quote(";echo PWNED;#")
    );
    let rendered = render_next(&[&raw], ColorMode::Never);
    assert!(!rendered.contains('\x1b'), "{rendered}");
    assert!(
        rendered.contains("--file a --schema ';echo PWNED;#'"),
        "expected safe quoting after sanitization:\n{rendered}"
    );
    let parsed_cmds = extract_next_commands(&rendered);
    assert_eq!(parsed_cmds.len(), 1);
    let words = split_posix_words(&parsed_cmds[0]);
    assert_eq!(
        words,
        vec![
            "lemmata",
            "eval",
            "--file",
            "a",
            "--schema",
            ";echo PWNED;#"
        ]
    );

    let tmp = TempDir::new("nextparse");
    let dir = tmp.path();
    write_sample_csv(dir);
    assert_eq!(
        run_cli(
            dir,
            &[
                "schema",
                "infer",
                "--data",
                "tickets.csv",
                "--output",
                "schema.json",
            ]
        )
        .0,
        0
    );
    assert_eq!(
        run_cli(
            dir,
            &[
                "dataset",
                "import",
                "--file",
                "tickets.csv",
                "--schema",
                "schema.json",
                "--output",
                "imported.jsonl",
            ]
        )
        .0,
        0
    );
    assert_eq!(
        run_cli(
            dir,
            &[
                "dataset",
                "split",
                "--file",
                "imported.jsonl",
                "--schema",
                "schema.json",
                "--out-dir",
                "splits",
            ]
        )
        .0,
        0
    );

    // 2. classify with leading-dash inline text uses `--text=...` so it parses cleanly.
    let (code, out, err) = run_cli(
        dir,
        &[
            "classify",
            "-c",
            "multilingual",
            "--schema",
            "schema.json",
            "--",
            "-not-a-flag refund issue",
        ],
    );
    assert_eq!(code, 0, "classify leading dash failed:\n{out}\n{err}");
    assert_clean_terminal_output("classify leading dash", &out, &err);
    assert!(
        out.contains("lemmata explain") && out.contains("--text='-not-a-flag refund issue'"),
        "classify should emit `--text=...` for leading-dash inline text:\n{out}"
    );

    // 3. classify with --ensemble must NOT emit nonexistent `explain --ensemble`.
    let (code, _, err) = run_cli(
        dir,
        &[
            "ensemble",
            "--checkpoints",
            "english,multilingual",
            "--schema",
            "schema.json",
            "--text",
            "billing invoice",
            "--export-ensemble",
            "ens.json",
        ],
    );
    assert_eq!(code, 0, "ensemble export failed:\n{err}");
    let (code, out, err) = run_cli(
        dir,
        &[
            "classify",
            "--ensemble",
            "ens.json",
            "--schema",
            "schema.json",
            "--text",
            "billing invoice",
        ],
    );
    assert_eq!(code, 0, "classify --ensemble failed:\n{out}\n{err}");
    assert_clean_terminal_output("classify --ensemble", &out, &err);
    assert!(
        !out.contains("lemmata explain"),
        "classify --ensemble must not emit nonexistent `explain --ensemble`:\n{out}"
    );

    // 4. compare arena Next: passes real CLI checkpoint args and parses cleanly.
    let (code, out, err) = run_cli(
        dir,
        &[
            "compare",
            "--checkpoints",
            "english,multilingual",
            "--file",
            "splits/test.jsonl",
            "--schema",
            "schema.json",
        ],
    );
    assert_eq!(code, 0, "compare arena failed:\n{out}\n{err}");
    assert_clean_terminal_output("compare arena", &out, &err);
    assert!(
        out.contains("--base english --candidate multilingual"),
        "compare arena Next: must use CLI checkpoint args, not display_model_id:\n{out}"
    );

    // 5. teacher select Next: includes --teacher so `teacher label` parses cleanly.
    std::fs::write(
        dir.join("fresh_pool.jsonl"),
        "{\"id\":\"u1\",\"text\":\"brand new billing inquiry about invoice 999\"}\n\
         {\"id\":\"u2\",\"text\":\"fresh outage report for webhook retries\"}\n",
    )
    .unwrap();
    let (code, out, err) = run_cli(
        dir,
        &[
            "teacher",
            "select",
            "-c",
            "multilingual",
            "--unlabeled",
            "fresh_pool.jsonl",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "--max-queries",
            "2",
            "--output",
            "queue.jsonl",
        ],
    );
    assert_eq!(code, 0, "teacher select failed:\n{out}\n{err}");
    assert_clean_terminal_output("teacher select", &out, &err);
    assert!(
        out.contains("lemmata teacher label") && out.contains("--teacher "),
        "teacher select Next: must include --teacher:\n{out}"
    );

    // 6. taxonomy validate failure Next: includes `--schema` for `taxonomy show`.
    std::fs::write(
        dir.join("bad_tax.json"),
        r#"{"coarse":{"type":"choice","instructions":"x","criteria":["a"]},"branches":{"missing":{"type":"choice","instructions":"y","criteria":["b"]}}}"#,
    )
    .unwrap();
    let (code, out, err) = run_cli(
        dir,
        &[
            "taxonomy",
            "validate",
            "--schema",
            "bad_tax.json",
            "-c",
            "multilingual",
        ],
    );
    assert_ne!(code, 0, "expected bad taxonomy to fail");
    assert_next_commands_parse("taxonomy validate error", &err);
    assert!(
        err.contains("lemmata taxonomy show --schema bad_tax.json -c multilingual"),
        "taxonomy validate error Next: missing --schema:\nstdout:\n{out}\nstderr:\n{err}"
    );
}

/// Proof #4 & #5 regression: a 48-row CSV following ONLY `Next:` lines passes
/// `dataset doctor` -> `dataset split --no-cal` -> `dataset verify` with exit 0,
/// while an explicit 4-way split on 48 rows warns cleanly on stderr and `dataset verify`
/// gives the exact recovery command.
#[test]
fn small_dataset_48_row_next_chain_and_recovery_hints() {
    let tmp = TempDir::new("small48");
    let dir = tmp.path();

    let mut csv = String::from("id,text,department\n");
    let orgs = [
        "Northwind",
        "Apex",
        "Helios",
        "Cinder",
        "Meridian",
        "Kestrel",
        "Boreal",
        "Vanguard",
        "Solstice",
        "Redwood",
        "Pinnacle",
        "Harbor",
        "Summit",
        "Cascade",
        "Cobalt",
        "Aurelia",
    ];
    let topics = [
        ("billing", "duplicate credit card invoice charge refund"),
        ("technical", "production API gateway timeout 503 outage"),
        ("sales", "enterprise annual volume seat pricing quote"),
    ];
    let details = [
        "from our Lisbon branch office",
        "for the quarterly finance audit",
        "affecting mobile checkout customers",
        "after migrating our SSO provider",
        "before the Friday board review",
        "on our European cluster region",
        "during scheduled database maintenance",
        "when onboarding twenty new analysts",
    ];
    for i in 0..48 {
        let org = orgs[i % orgs.len()];
        let (dept, phrase) = topics[i % topics.len()];
        let detail = details[(i / 3 + i) % details.len()];
        let prefix = if i == 0 { "Cafe\u{0301} " } else { "" };
        csv.push_str(&format!(
            "s{i:02},\"{prefix}{org} team reports {phrase} {detail}.\",{dept}\n"
        ));
    }
    std::fs::write(dir.join("small.csv"), csv).unwrap();

    // 1. schema infer -> follow Next:
    let (code, out, err) = run_cli(
        dir,
        &[
            "schema",
            "infer",
            "--data",
            "small.csv",
            "--output",
            "schema.json",
        ],
    );
    assert_eq!(code, 0, "schema infer failed:\n{out}\n{err}");
    let next_import = extract_next_commands(&out)
        .into_iter()
        .find(|c| c.starts_with("lemmata dataset import "))
        .expect("missing Next: dataset import");
    let words = split_posix_words(&next_import);
    let args: Vec<&str> = words[1..].iter().map(String::as_str).collect();

    // 2. dataset import -> follow Next:
    let (code, out, err) = run_cli(dir, &args);
    assert_eq!(code, 0, "dataset import failed:\n{out}\n{err}");
    let next_doctor = extract_next_commands(&out)
        .into_iter()
        .find(|c| c.starts_with("lemmata dataset doctor "))
        .expect("missing Next: dataset doctor");
    let words = split_posix_words(&next_doctor);
    let args: Vec<&str> = words[1..].iter().map(String::as_str).collect();

    // 3. dataset doctor --fix -> Next: MUST include `--no-cal` for 48 rows (< 190)!
    let (code, out, err) = run_cli(dir, &args);
    assert_eq!(code, 0, "dataset doctor --fix failed:\n{out}\n{err}");
    assert_clean_terminal_output("dataset doctor 48 rows", &out, &err);
    let next_split = extract_next_commands(&out)
        .into_iter()
        .find(|c| c.starts_with("lemmata dataset split "))
        .expect("missing Next: dataset split");
    assert!(
        next_split.contains("--no-cal"),
        "48-row doctor Next: split must include --no-cal:\n{next_split}"
    );
    let words = split_posix_words(&next_split);
    let args: Vec<&str> = words[1..].iter().map(String::as_str).collect();

    // 4. dataset split --no-cal -> follow Next:
    let (code, out, err) = run_cli(dir, &args);
    assert_eq!(code, 0, "dataset split --no-cal failed:\n{out}\n{err}");
    assert_clean_terminal_output("dataset split 48 rows --no-cal", &out, &err);
    let next_verify = extract_next_commands(&out)
        .into_iter()
        .find(|c| c.starts_with("lemmata dataset verify "))
        .expect("missing Next: dataset verify");
    let words = split_posix_words(&next_verify);
    let args: Vec<&str> = words[1..].iter().map(String::as_str).collect();

    // 5. dataset verify -> MUST pass with exit 0!
    let (code, out, err) = run_cli(dir, &args);
    assert_eq!(
        code, 0,
        "48-row Next: chain failed at dataset verify:\nstdout:\n{out}\nstderr:\n{err}"
    );
    assert_clean_terminal_output("dataset verify 48 rows", &out, &err);

    // 6. Explicit 4-way split on 48 rows warns on stderr with exact recovery command,
    //    and dataset verify prints exact `rm -f ... && lemmata dataset split ... --no-cal` Fix hint.
    let (code, _out, split_err) = run_cli(
        dir,
        &[
            "dataset",
            "split",
            "--file",
            "clean.jsonl",
            "--schema",
            "schema.json",
            "--out-dir",
            "splits_4way",
        ],
    );
    assert_eq!(code, 0);
    assert!(
        split_err.contains("rm -f splits_4way/cal.jsonl && lemmata dataset split")
            && split_err.contains("--no-cal"),
        "expected small-cal stderr recovery warning:\n{split_err}"
    );

    let (code, ver_out, _ver_err) = run_cli(
        dir,
        &[
            "dataset",
            "verify",
            "--split-dir",
            "splits_4way",
            "--schema",
            "schema.json",
        ],
    );
    assert_ne!(code, 0, "4-way split on 48 rows must fail conformal floor");
    let joined = ver_out.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        joined.contains("CAL_CONFORMAL_TRIVIAL_FLOOR")
            && joined.contains("rm -f splits_4way/cal.jsonl &&")
            && joined.contains("--schema schema.json")
            && joined.contains("--out-dir splits_4way")
            && joined.contains("--no-cal"),
        "expected exact recovery Fix: command in verify output:\n{ver_out}"
    );
}

/// Proof #4 & #5 regressions: Next: lines, canonical slugs, mock: prefix, global help heading,
/// and CLI help polish.
#[test]
fn proof4_and_proof5_next_lines_help_and_mock_prefix_regressions() {
    let tmp = TempDir::new("p45");
    let dir = tmp.path();
    write_sample_csv(dir);

    // 1. classify inline --labels preserves --labels in Next: lemmata explain ...
    let (code, out, err) = run_cli(
        dir,
        &[
            "classify",
            "My card was charged twice",
            "--labels",
            "billing,technical,sales",
        ],
    );
    assert_eq!(code, 0, "classify inline failed:\n{out}\n{err}");
    assert_clean_terminal_output("classify inline labels", &out, &err);
    let explain_next = extract_next_commands(&out)
        .into_iter()
        .find(|c| c.starts_with("lemmata explain "))
        .expect("missing Next: explain");
    assert!(
        explain_next.contains("--labels billing,technical,sales"),
        "classify Next: explain must preserve --labels:\n{explain_next}"
    );

    // 2. guide quickstart suggests `guide data` and `guide finetune`, NOT `guide quickstart`.
    let (code, out, err) = run_cli(dir, &["guide", "quickstart"]);
    assert_eq!(code, 0, "guide quickstart failed:\n{out}\n{err}");
    let nexts = extract_next_commands(&out);
    assert!(
        nexts.iter().any(|c| c == "lemmata guide data")
            && nexts.iter().any(|c| c == "lemmata guide finetune")
            && !nexts.iter().any(|c| c == "lemmata guide quickstart"),
        "guide quickstart Next: wrong: {nexts:?}"
    );

    // 3. models list with an installed checkpoint suggests `classify`, NOT `models download`.
    let models_dir = dir.join("fake_models");
    let laya_dir = models_dir.join("laya");
    std::fs::create_dir_all(&laya_dir).unwrap();
    std::fs::write(laya_dir.join("config.json"), r#"{"model_type":"laya"}"#).unwrap();
    std::fs::write(laya_dir.join("model.safetensors"), b"\x02\0\0\0\0\0\0\0{}").unwrap();
    std::fs::write(laya_dir.join("tokenizer.json"), "{}").unwrap();
    std::fs::write(laya_dir.join("rl_agent_config.json"), "{}").unwrap();
    let out_m = Command::new(bin())
        .current_dir(dir)
        .env("NO_COLOR", "1")
        .env("LEMMATA_MODELS_DIR", &models_dir)
        .args(["models", "list"])
        .output()
        .unwrap();
    assert!(out_m.status.success());
    let models_stdout = String::from_utf8_lossy(&out_m.stdout);
    let models_nexts = extract_next_commands(&models_stdout);
    assert!(
        models_nexts
            .iter()
            .any(|c| c.starts_with("lemmata classify -c english")),
        "models list with installed english should suggest classify:\n{models_stdout}"
    );
    assert!(
        !models_nexts
            .iter()
            .any(|c| c.contains("lemmata models download")),
        "models list with installed english must not suggest downloading it again:\n{models_stdout}"
    );

    // 4. compare --paired under --backend mock preserves `mock:` on base_label & candidate_label.
    let (code, _, _) = run_cli(
        dir,
        &[
            "schema",
            "infer",
            "--data",
            "tickets.csv",
            "--output",
            "schema.json",
        ],
    );
    assert_eq!(code, 0);
    let (code, _, _) = run_cli(
        dir,
        &[
            "dataset",
            "split",
            "--file",
            "tickets.csv",
            "--schema",
            "schema.json",
            "--out-dir",
            "splits",
        ],
    );
    assert_eq!(code, 0);
    let (code, out, err) = run_cli(
        dir,
        &[
            "compare",
            "--paired",
            "--base",
            "english",
            "--candidate",
            "multilingual",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "--bootstrap-samples",
            "20",
            "--permutations",
            "20",
            "--json",
        ],
    );
    assert_eq!(code, 0, "compare --paired --json failed:\n{out}\n{err}");
    let rep: Value = serde_json::from_str(&out).unwrap();
    assert!(
        rep["base_label"].as_str().unwrap().starts_with("mock:")
            && rep["candidate_label"]
                .as_str()
                .unwrap()
                .starts_with("mock:"),
        "compare --paired under --backend mock must preserve mock: prefix: {rep}"
    );

    // 5. Global flags appear under `Global Options:` in subcommand `--help`; help polish checks.
    let help_cls = Command::new(bin())
        .env("NO_COLOR", "1")
        .args(["classify", "--help"])
        .output()
        .unwrap();
    let cls_help = String::from_utf8_lossy(&help_cls.stdout);
    let opts_idx = cls_help.find("Options:").expect("missing Options:");
    let global_idx = cls_help
        .find("Global Options:")
        .expect("missing Global Options:");
    let backend_idx = cls_help.find("--backend").expect("missing --backend");
    assert!(
        opts_idx < global_idx && global_idx < backend_idx,
        "subcommand Options must precede Global Options containing --backend:\n{cls_help}"
    );

    let help_top = Command::new(bin())
        .env("NO_COLOR", "1")
        .arg("--help")
        .output()
        .unwrap();
    let top_help = String::from_utf8_lossy(&help_top.stdout);
    assert!(
        top_help.contains("Infer, validate, and optimize question schemas"),
        "top-level schema about text mismatch:\n{top_help}"
    );

    let help_cal = Command::new(bin())
        .env("NO_COLOR", "1")
        .args(["calibrate", "--help"])
        .output()
        .unwrap();
    let cal_help = String::from_utf8_lossy(&help_cal.stdout);
    assert!(
        cal_help.contains("[alias: --file]"),
        "calibrate --val-data must expose visible_alias `--file`:\n{cal_help}"
    );

    let help_cmp = Command::new(bin())
        .env("NO_COLOR", "1")
        .args(["compare", "--help"])
        .output()
        .unwrap();
    let cmp_help = String::from_utf8_lossy(&help_cmp.stdout);
    assert!(
        cmp_help.contains("checkpoint slug"),
        "compare --candidate help must mention checkpoint slugs:\n{cmp_help}"
    );

    // 6. finetune verify maps internal manifest slug `laya-multi` to canonical `multilingual`
    //    (never undocumented `laya-multi` or `laya-en`).
    let art = dir.join("runs/ft_slug/artifacts");
    std::fs::create_dir_all(&art).unwrap();
    let schema_str = std::fs::read_to_string(dir.join("schema.json")).unwrap();
    let schema_qs: std::collections::BTreeMap<String, lemmata::model::Question> =
        serde_json::from_str(&schema_str).unwrap();
    let schema_sha = lemmata::engine::compute_schema_hash(&schema_qs);
    let adapter_bytes = {
        let mut v = Vec::with_capacity(10);
        v.extend_from_slice(&2u64.to_le_bytes());
        v.extend_from_slice(b"{}");
        v
    };
    std::fs::write(art.join("adapter_model.safetensors"), &adapter_bytes).unwrap();
    std::fs::write(
        art.join("adapter_config.json"),
        r#"{"peft_type":"LORA","r":8,"lora_alpha":16}"#,
    )
    .unwrap();
    lemmata::engine::TrainedInputsFilter::default()
        .write_to_file(&art.join("trained_inputs.sha256.bin"))
        .unwrap();
    let manifest = serde_json::json!({
        "manifest_version": lemmata::model::TRAINING_MANIFEST_VERSION,
        "run_id": "ft_slug_check",
        "status": "completed",
        "base_model": {
            "checkpoint_slug": "laya-multi",
            "repo_id": "convaiinnovations/laya-multilingual",
            "paradigm": "laya_joint_decision"
        },
        "schema": { "schema_sha256": schema_sha },
        "dataset_provenance": {
            "locked_test_guard": {
                "trained_inputs_filter_file": "trained_inputs.sha256.bin"
            }
        }
    });
    std::fs::write(
        art.join("training_manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
    let (code, ver_out, ver_err) = run_cli(
        dir,
        &[
            "finetune",
            "verify",
            "--artifact",
            "runs/ft_slug/artifacts",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
        ],
    );
    assert_eq!(
        code, 0,
        "finetune verify failed:\nstdout:\n{ver_out}\nstderr:\n{ver_err}"
    );
    assert_clean_terminal_output("finetune verify canonical slug", &ver_out, &ver_err);
    let ver_next = extract_next_commands(&ver_out);
    assert!(
        ver_next.iter().any(|c| c.contains("-c multilingual"))
            && ver_next.iter().any(|c| c.contains("--base multilingual")),
        "finetune verify Next: must map laya-multi -> multilingual:\n{ver_out}"
    );
    assert!(
        ver_next
            .iter()
            .all(|c| !c.contains("laya-multi") && !c.contains("laya-en")),
        "finetune verify Next: must never emit undocumented laya-multi/laya-en:\n{ver_next:?}"
    );
}
