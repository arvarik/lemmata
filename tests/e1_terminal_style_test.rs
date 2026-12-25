//! Package E1 regression tests: unified terminal style (`crate::ui::term`),
//! zero emoji in user-facing output, `<= 80`-column frameless tables, grouped
//! warnings, `--json` stdout purity, and exact CSV-to-served-model `Next:` chain.

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use lemmata::ui::term::{display_width, strip_ansi};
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
        // Single-line `!` warnings intentionally avoid mid-token wrapping so file paths
        // and diagnostics stay copyable; every table, headline, note, and Next: line fits <= 80.
        if line.starts_with("! ") {
            continue;
        }
        let w = display_width(&strip_ansi(line));
        assert!(
            w <= 80,
            "{cmd}: stdout line {} exceeds 80 columns ({w} cols): {line:?}\nFULL:\n{stdout}",
            idx + 1
        );
    }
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
fn static_scan_zero_emoji_and_zero_comfy_table_in_owned_src() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let src_dir = manifest_dir.join("src");

    let e2_excluded: &[&str] = &[
        "src/cli.rs",
        "src/main.rs",
        "src/engine/guide.rs",
        "src/commands/guide.rs",
        "src/ui/progress.rs",
        "src/commands/models.rs",
        "src/model/downloader.rs",
        "src/model/registry.rs",
        "src/commands/climb.rs",
        "src/engine/climb.rs",
        "src/engine/climb/bench.rs",
        "src/engine/climb/remote.rs",
    ];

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
            if e2_excluded.contains(&rel.as_str()) {
                continue;
            }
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
        if banner.contains("curl -s http://127.0.0.1:") {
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
            && banner.contains("curl -s http://127.0.0.1:")
            && banner.contains("/v1/systemone"),
        "serve banner missing listening URL or curl Next: command:\n{banner}"
    );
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
    // compare --paired collapses all 3 per-question conformal notices into 1 grouped `!` line.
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
        out.contains("Prediction sets of 3 questions are not reliable"),
        "expected grouped 3-question conformal warning:\n{out}"
    );
}
