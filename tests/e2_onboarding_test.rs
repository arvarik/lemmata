//! Integration tests for Package E2 ("The way in"):
//! - Grouped `lemmata --help` covering every visible subcommand exactly once (<= 80 cols)
//! - `lemmata guide` new recipes (data, finetune, aws, climb, serve) with zero emoji
//! - Missing-model non-TTY actionable error naming `lemmata models download <name>`
//! - `--progress plain` default without a terminal, explicit `--progress jsonl`, and `climb run --progress`
//! - Clean U3 zero-emoji `lemmata models list` (<= 80 cols, frameless)
//! - `docs/*.md` reference files exist and every documented `lemmata` command parses cleanly

use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Cursor, Write};
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use clap::CommandFactory;
use clap::error::{ContextKind, ContextValue, ErrorKind};
use lemmata::cli::Cli;
use lemmata::model::Checkpoint;
use lemmata::model::downloader::{
    argv_disables_prompt_for, can_prompt_download, checkpoint_approx_bytes, checkpoint_cli_name,
    interactive_download_allowed_for, missing_model_error, parse_download_confirmation,
    prompt_for_download,
};
use lemmata::model::native::Backend;
use lemmata::ui::progress::{Cost, Dashboard, Event, JobState, ProgressMode};
use lemmata::ui::term;
use serde_json::Value;

const FORBIDDEN_EMOJIS: &[&str] = &[
    "🛠", "📌", "💡", "✅", "❌", "⚠️", "⏭", "🏆", "🔒", "⬆", "✂", "⏸", "📒", "★", "📥", "⚡", "🔍",
    "🧠", "📝", "🔎", "ℹ", "⏹", "☁",
];

fn assert_no_emoji(label: &str, text: &str) {
    for e in FORBIDDEN_EMOJIS {
        assert!(
            !text.contains(e),
            "{label} must not contain emoji {e:?}:\n{text}"
        );
    }
}

fn assert_no_box_borders(label: &str, text: &str) {
    for ch in [
        '┌', '┐', '└', '┘', '├', '┤', '┬', '┴', '┼', '│', '─', '═', '━',
    ] {
        assert!(
            !text.contains(ch),
            "{label} must be frameless (found {ch:?}):\n{text}"
        );
    }
}

#[test]
fn grouped_help_lists_every_visible_command_exactly_once_and_hides_v01_aliases() {
    let bin = env!("CARGO_BIN_EXE_lemmata");
    let out = Command::new(bin)
        .env("NO_COLOR", "1")
        .arg("--help")
        .output()
        .expect("run lemmata --help");
    assert!(out.status.success());
    let help = String::from_utf8(out.stdout).unwrap();

    assert_no_emoji("lemmata --help", &help);
    assert_no_box_borders("lemmata --help", &help);

    let expected_groups = [
        "Run & serve",
        "Prepare data",
        "Train & tune",
        "Measure & decide",
        "Models & cloud",
        "Learn & shell",
    ];
    let mut last_pos = 0usize;
    for group in expected_groups {
        let needle = format!("\n{group}\n");
        let pos = help
            .find(&needle)
            .unwrap_or_else(|| panic!("missing group heading {group:?} in --help:\n{help}"));
        assert!(
            pos >= last_pos,
            "group {group:?} appeared out of order in --help:\n{help}"
        );
        last_pos = pos;
    }

    // Parse every command listed inside the 6 groups (stopping at `Options:` or `Next:`).
    let first_group_start = help.find("\nRun & serve\n").unwrap() + 1;
    let grouped_end = help[first_group_start..]
        .find("\nOptions:\n")
        .or_else(|| help[first_group_start..].find("\nNext:\n"))
        .map(|off| first_group_start + off)
        .unwrap_or(help.len());
    let grouped_section = &help[first_group_start..grouped_end];

    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for line in grouped_section.lines() {
        assert!(
            term::display_width(line) <= 80,
            "grouped --help line exceeds 80 columns ({}): {line:?}",
            term::display_width(line)
        );
        if let Some(rest) = line.strip_prefix("  ")
            && let Some(name) = rest.split_whitespace().next()
        {
            *counts.entry(name.to_string()).or_default() += 1;
        }
    }

    // Dynamically inspect Cli::command().get_subcommands().
    let cmd = Cli::command();
    let visible: BTreeSet<String> = cmd
        .get_subcommands()
        .filter(|sub| !sub.is_hide_set() && sub.get_name() != "help")
        .map(|sub| sub.get_name().to_string())
        .collect();
    assert_eq!(
        visible.len(),
        25,
        "expected 25 visible subcommands, got {}: {visible:?}",
        visible.len()
    );

    for name in &visible {
        assert_eq!(
            counts.get(name).copied().unwrap_or(0),
            1,
            "visible command `{name}` must appear in grouped --help exactly once; counts={counts:?}\nhelp:\n{help}"
        );
    }
    let listed: BTreeSet<String> = counts.keys().cloned().collect();
    assert_eq!(
        listed, visible,
        "grouped --help listed commands must exactly match visible subcommands"
    );

    // Zero hidden 0.1 aliases may appear as command entries in --help.
    for hidden in [
        "download",
        "test",
        "report",
        "info",
        "inspect",
        "experiment",
    ] {
        assert!(
            !counts.contains_key(hidden),
            "hidden 0.1 alias `{hidden}` must not appear in --help:\n{help}"
        );
        assert!(
            !help.contains(&format!("\n  {hidden} ")),
            "hidden 0.1 alias `{hidden}` leaked into --help:\n{help}"
        );
    }

    assert!(
        help.contains("\nNext:\n"),
        "lemmata --help must end with a Next: block:\n{help}"
    );
}

#[test]
fn guide_includes_all_v03_recipes_with_zero_emoji_and_no_v01_aliases() {
    let bin = env!("CARGO_BIN_EXE_lemmata");
    let out = Command::new(bin)
        .env("NO_COLOR", "1")
        .arg("guide")
        .output()
        .unwrap();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    assert_no_emoji("lemmata guide", &text);
    assert_no_box_borders("lemmata guide", &text);

    let json_out = Command::new(bin)
        .args(["guide", "--json"])
        .output()
        .unwrap();
    assert!(json_out.status.success());
    let recipes: Vec<Value> = serde_json::from_slice(&json_out.stdout).unwrap();
    let by_slug: BTreeMap<&str, &Value> = recipes
        .iter()
        .map(|r| (r["slug"].as_str().unwrap(), r))
        .collect();

    for required in [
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
    ] {
        assert!(
            by_slug.contains_key(required),
            "missing guide recipe `{required}`; found {:?}",
            by_slug.keys().collect::<Vec<_>>()
        );
    }

    let step_cmds = |slug: &str| -> String {
        by_slug[slug]["steps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s[1].as_str().unwrap())
            .collect::<Vec<_>>()
            .join("\n")
    };

    // Data preparation recipe
    let data = step_cmds("data");
    for needle in [
        "dataset import",
        "dataset doctor",
        "--fix",
        "--html-out",
        "dataset split",
        "dataset verify",
    ] {
        assert!(
            data.contains(needle),
            "data recipe missing {needle}:\n{data}"
        );
    }

    // Fine-tuning recipe
    let ft = step_cmds("finetune");
    for needle in [
        "finetune prepare",
        "finetune run",
        "--html-out",
        "finetune verify",
        "compare --paired",
    ] {
        assert!(
            ft.contains(needle),
            "finetune recipe missing {needle}:\n{ft}"
        );
    }

    // AWS cloud training recipe
    let aws = step_cmds("aws");
    for needle in [
        "provider aws init --dry-run",
        "finetune run --provider aws",
        "provider aws attach",
        "provider aws ls",
        "provider aws kill",
    ] {
        assert!(aws.contains(needle), "aws recipe missing {needle}:\n{aws}");
    }

    // Climb recipe
    let climb = step_cmds("climb");
    for needle in [
        "climb init",
        "climb run",
        "climb board",
        "--html-out",
        "climb finalize",
    ] {
        assert!(
            climb.contains(needle),
            "climb recipe missing {needle}:\n{climb}"
        );
    }

    // Serve recipe
    let serve = step_cmds("serve");
    for needle in [
        "lemmata serve",
        "/healthz",
        "/v1/systemone",
        "lemmata eval -c",
    ] {
        assert!(
            serve.contains(needle),
            "serve recipe missing {needle}:\n{serve}"
        );
    }

    // Zero deprecated 0.1 command names anywhere in guide commands.
    for recipe in &recipes {
        for step in recipe["steps"].as_array().unwrap() {
            let cmd = step[1].as_str().unwrap();
            for old in [
                "lemmata download ",
                "lemmata test ",
                "lemmata report ",
                "lemmata info ",
                "lemmata inspect ",
                "lemmata experiment ",
            ] {
                assert!(
                    !cmd.contains(old),
                    "guide command uses removed 0.1 alias {old:?}: {cmd}"
                );
            }
        }
    }

    // `--samples` output also has zero emoji.
    let dir = std::env::temp_dir().join(format!("lemmata_e2_samples_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let samples = Command::new(bin)
        .env("NO_COLOR", "1")
        .args(["guide", "--samples"])
        .arg(&dir)
        .output()
        .unwrap();
    assert!(samples.status.success());
    let samples_out = String::from_utf8(samples.stdout).unwrap();
    assert_no_emoji("lemmata guide --samples", &samples_out);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn missing_model_non_tty_reports_exact_download_command_cleanly() {
    let bin = env!("CARGO_BIN_EXE_lemmata");
    let dir = std::env::temp_dir().join(format!("lemmata_e2_missing_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let out = Command::new(bin)
        .env("NO_COLOR", "1")
        .env("LEMMATA_MODELS_DIR", &dir)
        .args([
            "--backend",
            "native",
            "classify",
            "I was charged twice",
            "-c",
            "multilingual",
            "--labels",
            "billing,technical",
        ])
        .output()
        .unwrap();

    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_no_emoji("missing model error", &stderr);
    assert!(
        stderr.contains("multilingual"),
        "expected model slug in error:\n{stderr}"
    );
    assert!(
        stderr.contains("lemmata models download multilingual"),
        "expected exact download command in error:\n{stderr}"
    );
    assert!(
        stderr.contains("Next:"),
        "expected actionable Next: section in error:\n{stderr}"
    );

    // Passing a PEFT `--adapter` when the built-in base weights are missing must also report
    // the exact download command instead of falling back to raw load_error.
    let adapter_dir = dir.join("peft_adapter");
    std::fs::create_dir_all(&adapter_dir).unwrap();
    std::fs::write(
        adapter_dir.join("adapter_config.json"),
        r#"{"peft_type":"LORA","r":8,"lora_alpha":16}"#,
    )
    .unwrap();
    let mut empty_st = Vec::with_capacity(10);
    empty_st.extend_from_slice(&2u64.to_le_bytes());
    empty_st.extend_from_slice(b"{}");
    std::fs::write(adapter_dir.join("adapter_model.safetensors"), &empty_st).unwrap();

    let adapter_out = Command::new(bin)
        .env("NO_COLOR", "1")
        .env("LEMMATA_MODELS_DIR", &dir)
        .args([
            "--backend",
            "native",
            "classify",
            "I was charged twice",
            "-c",
            "multilingual",
            "--adapter",
        ])
        .arg(&adapter_dir)
        .args(["--labels", "billing,technical"])
        .output()
        .unwrap();
    assert_eq!(adapter_out.status.code(), Some(1));
    let adapter_stderr = String::from_utf8_lossy(&adapter_out.stderr);
    assert_no_emoji("missing base model with --adapter error", &adapter_stderr);
    assert!(
        adapter_stderr.contains("lemmata models download multilingual"),
        "expected exact download command for missing base with --adapter:\n{adapter_stderr}"
    );
    assert!(
        adapter_stderr.contains("Next:"),
        "expected Next: section for missing base with --adapter:\n{adapter_stderr}"
    );

    // Read-only `models inspect` on an uninstalled `hf:` repo fails cleanly with the download
    // hint without prompting.
    let inspect_out = Command::new(bin)
        .env("NO_COLOR", "1")
        .env("LEMMATA_MODELS_DIR", &dir)
        .args(["models", "inspect", "hf:example/missing-repo"])
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(!inspect_out.status.success());
    let inspect_stderr = String::from_utf8_lossy(&inspect_out.stderr);
    assert!(
        inspect_stderr.contains("lemmata models download hf:example/missing-repo"),
        "expected download hint from models inspect:\n{inspect_stderr}"
    );
    assert!(
        !inspect_stderr.contains("Download now?"),
        "read-only models inspect must never prompt to download:\n{inspect_stderr}"
    );
}

#[test]
fn interactive_download_prompt_guards_and_parser_work_cleanly() {
    // Only interactive when stdin+stderr are TTYs and neither env nor argv suppresses prompts.
    assert!(can_prompt_download(true, true, false, false));
    assert!(!can_prompt_download(false, true, false, false));
    assert!(!can_prompt_download(true, false, false, false));
    assert!(!can_prompt_download(true, true, true, false));
    assert!(!can_prompt_download(true, true, false, true));

    // `--backend mock`, `--progress jsonl`, and case-insensitive `--format=JSON` disable prompts.
    assert!(!interactive_download_allowed_for(
        true,
        true,
        false,
        &["classify", "-c", "english"],
        Backend::Mock
    ));
    assert!(interactive_download_allowed_for(
        true,
        true,
        false,
        &["classify", "-c", "english"],
        Backend::Native
    ));
    assert!(interactive_download_allowed_for(
        true,
        true,
        false,
        &["classify", "-c", "english"],
        Backend::Auto
    ));
    for suppressed in [
        &["--json"][..],
        &["--quiet"][..],
        &["-q"][..],
        &["--format", "json"][..],
        &["--format", "JSONL"][..],
        &["--format=JSON"][..],
        &["--format=jsonl"][..],
        &["--progress", "jsonl"][..],
        &["--progress=jsonl"][..],
        &["--progress=JSONL"][..],
        &["--backend", "mock"][..],
        &["--backend=MOCK"][..],
    ] {
        assert!(
            argv_disables_prompt_for(suppressed),
            "expected prompt suppression for {suppressed:?}"
        );
        assert!(
            !interactive_download_allowed_for(true, true, false, suppressed, Backend::Native),
            "expected interactive_download_allowed_for=false for {suppressed:?}"
        );
    }
    for allowed in [
        &["classify", "-c", "english"][..],
        &["finetune", "run", "--progress", "plain"][..],
        &["eval", "--format=text"][..],
        &["--backend=native", "classify", "hi"][..],
    ] {
        assert!(
            !argv_disables_prompt_for(allowed),
            "unexpected prompt suppression for {allowed:?}"
        );
    }

    // Parser defaults safely to No.
    for yes in ["y", "Y", "yes", "YES", "  yes \n"] {
        assert!(parse_download_confirmation(yes), "expected yes for {yes:?}");
    }
    for no in ["", "\n", "n", "N", "no", "maybe", "yep", "1"] {
        assert!(!parse_download_confirmation(no), "expected no for {no:?}");
    }

    // Prompt text includes friendly slug and approximate size, and strips terminal escapes.
    let size = term::fmt_bytes(checkpoint_approx_bytes(Checkpoint::English).unwrap());
    let mut out = Vec::new();
    let mut yes_in = Cursor::new(b"y\n".as_slice());
    assert!(prompt_for_download(
        &mut yes_in,
        &mut out,
        checkpoint_cli_name(Checkpoint::English),
        Some(&size)
    ));
    let prompt_str = String::from_utf8(out).unwrap();
    assert_eq!(
        prompt_str,
        format!("Model 'english' (~{size}) is not downloaded yet. Download now? [y/N] ")
    );

    let mut out_sanitized = Vec::new();
    let mut no_in = Cursor::new(b"n\n".as_slice());
    assert!(!prompt_for_download(
        &mut no_in,
        &mut out_sanitized,
        "hf:org/\x1b[31mrepo",
        Some("10\x1b[2J MB")
    ));
    assert_eq!(
        String::from_utf8(out_sanitized).unwrap(),
        "Model 'hf:org/repo' (~10 MB) is not downloaded yet. Download now? [y/N] "
    );

    let mut out_no = Vec::new();
    let mut empty_in = Cursor::new(b"\n".as_slice());
    assert!(!prompt_for_download(
        &mut empty_in,
        &mut out_no,
        "multilingual",
        Some("614 MB")
    ));

    // Non-TTY error carries what, why, exact `lemmata models download <name>`, and zero emoji,
    // and never splits commands or hints across lines even when `$HOME` is very long.
    let long_path = Path::new(
        "/opt/dlami/nvme/very/long/home/directory/path/.cache/lemmata/models/hf/acme--never-downloaded/config.json",
    );
    let err = missing_model_error(
        "hf:acme/never-downloaded",
        long_path,
        true,
        "lemmata does not take the copy in models/hf/vllm-sr--d3-edge by this name: untrusted.",
    )
    .to_string();
    assert_no_emoji("missing_model_error", &err);
    assert!(err.contains("Model \"hf:acme/never-downloaded\" is not installed locally."));
    assert!(err.contains("Run `lemmata models download hf:acme/never-downloaded`"));
    assert!(err.contains("`--backend mock`"));
    assert!(err.contains("the copy in models/hf/vllm-sr--d3-edge by this name"));
    assert!(err.contains("Next:"));
}

#[derive(Clone, Default)]
struct PlainBuf(Arc<Mutex<Vec<u8>>>);

impl Write for PlainBuf {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().write(bytes)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn dashboard_plain_mode_formats_readable_lines_within_80_columns() {
    assert!(!ProgressMode::Auto.emits_jsonl());
    assert!(!ProgressMode::Tui.emits_jsonl());
    assert!(!ProgressMode::Plain.emits_jsonl());
    assert!(!ProgressMode::None.emits_jsonl());
    assert!(ProgressMode::Jsonl.emits_jsonl());

    let buf = PlainBuf::default();
    let mut dash = Dashboard::with_plain("finetune ft_v1", Box::new(buf.clone()));
    let start = Instant::now();
    dash.add_job("ft_long_candidate_name_with_extra_suffix", Some(0.50));
    dash.state(
        "ft_long_candidate_name_with_extra_suffix",
        JobState::Starting,
        "",
    );
    let ev_step = Event::parse(
        r#"{"event":"step","step":10,"total_steps":100,"train_loss":0.341,"tok_per_sec":18420,"elapsed_s":12.0,"eta_s":90.0}"#,
    )
    .unwrap();
    let ev_eval = Event::parse(
        r#"{"event":"eval","step":10,"val_acc":0.884,"val_macro_f1":0.874,"is_best":true}"#,
    )
    .unwrap();
    let ev_ckpt = Event::parse(r#"{"event":"checkpoint","step":10}"#).unwrap();
    let ev_oom =
        Event::parse(r#"{"event":"oom_backoff","step":11,"batch_size":4,"grad_accum":8}"#).unwrap();

    dash.event("ft_long_candidate_name_with_extra_suffix", &ev_step);
    dash.tick(start + Duration::from_secs(6));
    dash.event("ft_long_candidate_name_with_extra_suffix", &ev_eval);
    dash.event("ft_long_candidate_name_with_extra_suffix", &ev_ckpt);
    dash.event("ft_long_candidate_name_with_extra_suffix", &ev_oom);
    dash.cost(Cost {
        spent_usd: 0.42,
        hourly_usd: Some(0.81),
        budget_usd: Some(5.0),
    });
    dash.tick(start + Duration::from_secs(60));
    dash.log("trainer line\x1b[31mred\x1b[0m");
    dash.state(
        "ft_long_candidate_name_with_extra_suffix",
        JobState::Done,
        "",
    );
    drop(dash);

    let text = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
    assert_no_emoji("Dashboard::with_plain", &text);
    assert!(
        !text.contains('\x1b') && !text.contains('\r'),
        "plain mode must not emit ANSI escapes or CR:\n{text:?}"
    );
    assert!(text.contains("step 10/100"), "missing step line:\n{text}");
    assert!(
        text.contains("val F1 0.874 *"),
        "missing eval best star:\n{text}"
    );
    assert!(
        text.contains("checkpoint at step 10"),
        "missing checkpoint:\n{text}"
    );
    assert!(
        text.contains("OOM at step 11"),
        "missing OOM backoff:\n{text}"
    );
    assert!(text.contains("✓ ["), "missing done summary:\n{text}");
    for line in text.lines() {
        assert!(
            term::display_width(line) <= 80,
            "plain dashboard line exceeds 80 cols ({}): {line:?}",
            term::display_width(line)
        );
    }

    // Forwarded trainer errors and `EventKind::Failed` keep long file paths untruncated while
    // still stripping ANSI escapes and CRs.
    let err_buf = PlainBuf::default();
    let mut err_dash = Dashboard::with_plain("finetune err", Box::new(err_buf.clone()));
    let long_log = "Refusing /opt/dlami/nvme/tmp/lemmata_round_planted_12345/flywheel/round_1/tier2/checkpoints/last/trainer_state.pt: untrusted pickle unless you trust the source of the checkpoint.";
    err_dash.log(&format!("\x1b[31m{long_log}\x1b[0m"));
    let ev_fail = Event::parse(
        r#"{"event":"failed","step":3,"error":"Refusing /opt/dlami/nvme/tmp/checkpoints/last/trainer_state.pt: untrusted pickle"}"#,
    )
    .unwrap();
    err_dash.event("tier2", &ev_fail);
    err_dash.state(
        "tier2",
        JobState::Failed,
        "trainer failed on /opt/dlami/nvme/tmp/checkpoints/last/trainer_state.pt",
    );
    drop(err_dash);
    let err_text = String::from_utf8(err_buf.0.lock().unwrap().clone()).unwrap();
    assert!(!err_text.contains('\x1b') && !err_text.contains('\r'));
    assert!(
        err_text.contains(long_log),
        "long trainer stderr line must not be truncated:\n{err_text}"
    );
    assert!(
        err_text.contains("checkpoints/last/trainer_state.pt: untrusted pickle"),
        "failed event error must not be truncated:\n{err_text}"
    );
    assert!(
        err_text.contains("✗ [tier2] failed")
            && err_text.contains(
                "trainer failed on /opt/dlami/nvme/tmp/checkpoints/last/trainer_state.pt"
            ),
        "failed job summary must preserve full failure note:\n{err_text}"
    );
}

#[cfg(unix)]
#[test]
fn progress_plain_is_default_without_tty_and_climb_run_accepts_progress() {
    use std::os::unix::fs::PermissionsExt;

    // 1. CLI accepts --progress <auto|tui|plain|jsonl|none> on both finetune run and climb run.
    for mode in ["auto", "tui", "plain", "jsonl", "none"] {
        assert!(
            Cli::command()
                .try_get_matches_from(["lemmata", "climb", "run", "--progress", mode])
                .is_ok(),
            "climb run must accept --progress {mode}"
        );
        assert!(
            Cli::command()
                .try_get_matches_from([
                    "lemmata",
                    "finetune",
                    "run",
                    "--schema",
                    "schema/questions.json",
                    "--progress",
                    mode,
                ])
                .is_ok(),
            "finetune run must accept --progress {mode}"
        );
    }

    // 2. Non-TTY finetune run defaults to plain readable lines, while explicit `--progress jsonl`
    //    emits valid JSONL lines on stderr.
    let dir = std::env::temp_dir().join(format!("lemmata_e2_progress_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("bin")).unwrap();
    std::fs::create_dir_all(dir.join("splits")).unwrap();
    let uv = dir.join("bin/uv");
    std::fs::write(
        &uv,
        r#"#!/bin/sh
bundle=""
prev=""
for arg in "$@"; do
    if [ "$prev" = "--bundle-dir" ]; then
        bundle="$arg"
        break
    fi
    prev="$arg"
done
artifacts="$bundle/../artifacts"
mkdir -p "$artifacts"
echo '{"event":"step","step":7,"total_steps":60,"train_loss":0.421,"elapsed_s":3.0,"eta_s":22.0}' > "$artifacts/events.jsonl"
echo '{"event":"eval","step":7,"val_acc":0.812,"val_macro_f1":0.805,"is_best":true}' >> "$artifacts/events.jsonl"
exit 75
"#,
    )
    .unwrap();
    std::fs::set_permissions(&uv, std::fs::Permissions::from_mode(0o755)).unwrap();

    let schema = r#"{"sentiment":{"type":"choice","instructions":"Positive or negative?","criteria":{"negative":"bad","positive":"good"}}}"#;
    std::fs::write(dir.join("schema.json"), schema).unwrap();
    let mut rows = String::new();
    for i in 0..8 {
        let lbl = if i % 2 == 0 { "positive" } else { "negative" };
        rows.push_str(&format!(
            "{{\"id\":\"r{i}\",\"state\":\"sample text {i}\",\"ground_truth\":{{\"sentiment\":\"{lbl}\"}}}}\n"
        ));
    }
    for split in ["train.jsonl", "val.jsonl", "cal.jsonl"] {
        std::fs::write(dir.join("splits").join(split), &rows).unwrap();
    }

    let path = format!(
        "{}:{}",
        dir.join("bin").display(),
        std::env::var("PATH").unwrap_or_default()
    );
    let run = |out_name: &str, extra: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_lemmata"))
            .current_dir(&dir)
            .env("PATH", &path)
            .env("NO_COLOR", "1")
            .env("LEMMATA_MODELS_DIR", dir.join("models"))
            .env("LEMMATA_CACHE_DIR", dir.join("cache"))
            .args([
                "finetune",
                "run",
                "--split-dir",
                "splits",
                "--schema",
                "schema.json",
                "-c",
                "english",
                "--cpu",
                "--out",
            ])
            .arg(dir.join(out_name))
            .args(extra)
            .output()
            .unwrap()
    };

    // Default (auto) without TTY -> plain readable lines, zero ANSI, zero emoji, <= 80 cols.
    let out_auto = run("out_auto", &[]);
    assert_eq!(out_auto.status.code(), Some(75));
    let err_auto = String::from_utf8(out_auto.stderr).unwrap();
    assert_no_emoji("finetune auto plain stderr", &err_auto);
    assert!(
        !err_auto.contains('\x1b') && !err_auto.contains('\r'),
        "plain mode must not emit ANSI escapes or CR:\n{err_auto:?}"
    );
    assert!(
        err_auto.contains("step 7/60"),
        "non-TTY auto mode must print readable step progress:\n{err_auto}"
    );
    assert!(
        !err_auto.lines().any(|l| l.trim_start().starts_with('{')),
        "non-TTY auto mode must default to plain, not JSONL:\n{err_auto}"
    );
    for line in err_auto.lines() {
        assert!(
            term::display_width(line) <= 80,
            "plain progress line exceeds 80 cols ({}): {line:?}",
            term::display_width(line)
        );
    }

    // Explicit --progress plain behaves identically.
    let out_plain = run("out_plain", &["--progress", "plain"]);
    assert_eq!(out_plain.status.code(), Some(75));
    let err_plain = String::from_utf8(out_plain.stderr).unwrap();
    assert!(
        err_plain.contains("step 7/60"),
        "explicit --progress plain must print readable step progress:\n{err_plain}"
    );

    // Explicit --progress jsonl keeps every stderr line valid JSON.
    let out_jsonl = run("out_jsonl", &["--progress", "jsonl"]);
    assert_eq!(out_jsonl.status.code(), Some(75));
    let err_jsonl = String::from_utf8(out_jsonl.stderr).unwrap();
    let parsed: Vec<Value> = err_jsonl
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("bad JSONL ({e}): {l:?}")))
        .collect();
    assert!(
        parsed.iter().any(|v| v["event"] == "preview"),
        "jsonl mode must emit preview event:\n{err_jsonl}"
    );
    assert!(
        parsed.iter().any(|v| v["step"] == 7),
        "jsonl mode must emit step 7 event:\n{err_jsonl}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn models_list_uses_clean_frameless_u3_table_within_80_columns() {
    let bin = env!("CARGO_BIN_EXE_lemmata");
    let dir = std::env::temp_dir().join(format!("lemmata_e2_models_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let out = Command::new(bin)
        .env("NO_COLOR", "1")
        .env("LEMMATA_MODELS_DIR", &dir)
        .args(["models", "list"])
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    assert_no_emoji("lemmata models list", &text);
    assert_no_box_borders("lemmata models list", &text);
    assert!(
        text.starts_with("✓ "),
        "expected U3 pass headline in models list:\n{text}"
    );
    assert!(
        text.contains("\nNext:\n"),
        "expected Next: block in models list:\n{text}"
    );
    for line in text.lines() {
        assert!(
            term::display_width(line) <= 80,
            "models list line exceeds 80 columns ({}): {line:?}",
            term::display_width(line)
        );
    }
}

#[test]
fn docs_reference_files_exist_and_every_command_parses() {
    let docs_dir = Path::new("docs");
    let expected = [
        "models.md",
        "data-and-schemas.md",
        "evaluation-and-safety.md",
        "training-and-cloud.md",
    ];
    let mut commands = Vec::new();

    for file in expected {
        let path = docs_dir.join(file);
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("missing reference doc {}: {e}", path.display()));
        assert!(
            text.len() > 500,
            "reference doc {} is unexpectedly short",
            path.display()
        );
        let mut in_block = false;
        let mut pending = String::new();
        for line in text.lines() {
            if line.trim_start().starts_with("```") {
                in_block = !in_block;
                pending.clear();
            } else if in_block {
                pending.push_str(line.trim_end().trim_end_matches('\\'));
                pending.push(' ');
                if !line.trim_end().ends_with('\\') {
                    let full = std::mem::take(&mut pending).trim().to_string();
                    let full = full.replace(
                        "docker run --rm ghcr.io/arvarik/lemmata:latest ",
                        "lemmata ",
                    );
                    for part in std::iter::once(full.as_str())
                        .chain(full.split('|').skip(1).map(str::trim_start))
                    {
                        if part.starts_with("lemmata ") {
                            commands.push((file, part.to_string()));
                        }
                    }
                }
            } else {
                for inline in line.split('`').skip(1).step_by(2) {
                    if inline.starts_with("lemmata ") {
                        commands.push((file, format!("`{inline}`")));
                    }
                }
            }
        }
    }

    assert!(
        commands.len() >= 40,
        "expected >= 40 documented lemmata commands across docs/*.md, found {}",
        commands.len()
    );
    let failures: Vec<String> = commands
        .iter()
        .filter_map(|(file, cmd)| parse_doc_command(cmd).map(|err| format!("[{file}] {err}")))
        .collect();
    assert!(
        failures.is_empty(),
        "{} commands in docs/*.md failed to parse:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

fn split_doc_words(command: &str) -> Vec<String> {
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
    let end = words
        .iter()
        .position(|w| {
            w == "|" || w == "&&" || w == "#" || w.starts_with('>') || w.starts_with("2>")
        })
        .unwrap_or(words.len());
    words.truncate(end);
    words
}

fn parse_doc_command(command: &str) -> Option<String> {
    let cli = Cli::command();
    let words = split_doc_words(command.trim_matches('`'));
    let err = match cli.clone().try_get_matches_from(words) {
        Ok(matches) => {
            let (mut cmd, mut args) = (&cli, &matches);
            while let Some((name, below)) = args.subcommand() {
                (cmd, args) = (cmd.find_subcommand(name)?, below);
                if cmd.is_hide_set() {
                    return Some(format!("{command}\n    this command is hidden"));
                }
            }
            return None;
        }
        Err(err) => err,
    };
    let reason = err.to_string();
    let inline = command.starts_with('`');
    let passes = match err.kind() {
        ErrorKind::DisplayHelp | ErrorKind::DisplayVersion => true,
        ErrorKind::MissingRequiredArgument => inline || reason.contains("--secret-key"),
        ErrorKind::MissingSubcommand | ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand => {
            inline
        }
        ErrorKind::InvalidValue => {
            let no_value = ContextValue::String(String::new());
            inline && err.get(ContextKind::InvalidValue) == Some(&no_value)
        }
        _ => false,
    };
    (!passes).then(|| format!("{command}\n    {}", reason.lines().next().unwrap_or("")))
}
