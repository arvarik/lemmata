//! CLI compatibility, short names, and removal notices for v0.1/v0.2 commands and flags.

use std::path::{Path, PathBuf};
use std::process::Command;

const ROWS: &str = r#"{"id":"a","text":"You charged my card twice, please refund one","label":"billing"}
{"id":"b","text":"The app crashes when I open it","label":"technical"}
{"id":"c","text":"Счёт не оплачен","label":"billing"}
{"id":"d","text":"The login page shows an error 500","label":"billing"}
"#;

const SCHEMA: &str = r#"{"department":{"type":"choice","instructions":"Which team?","criteria":{"billing":"invoices, refunds","technical":"errors, crashes"}}}"#;

/// A directory with the files that the commands read.
fn workspace(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("lemmata_m1b_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let header = r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let mut weights = (header.len() as u64).to_le_bytes().to_vec();
    weights.extend(header.bytes().chain([0; 4]));
    std::fs::write(dir.join("one.safetensors"), weights).unwrap();
    for (file, text) in [
        ("rows.jsonl", ROWS),
        ("train.jsonl", ROWS),
        ("val.jsonl", ROWS),
        ("unlabelled.txt", "refund me"),
        ("q.json", SCHEMA),
    ] {
        std::fs::write(dir.join(file), text).unwrap();
    }
    assert_eq!(run(&dir, "guide --samples .").0, 0);
    dir
}

/// The exit code, the stdout, and the stderr of `lemmata <line>` in `dir`, on the mock backend.
fn run(dir: &Path, line: &str) -> (i32, String, String) {
    if let Some(file) = line.strip_prefix("cat ") {
        return (
            0,
            std::fs::read_to_string(dir.join(file)).unwrap(),
            String::new(),
        );
    }
    // A test can put a program of its own in `bin`.
    let path = std::env::var("PATH").unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .args(line.split_whitespace())
        .current_dir(dir)
        .env("PATH", format!("{}:{path}", dir.join("bin").display()))
        .env("LEMMATA_BACKEND", "mock")
        .env("LEMMATA_MODELS_DIR", "models")
        .env("LEMMATA_CACHE_DIR", dir.join("cache"))
        .output()
        .unwrap();
    let text = |bytes| String::from_utf8(bytes).unwrap();
    let code = out.status.code().unwrap();
    (code, text(out.stdout), text(out.stderr))
}

/// `--device auto` takes the CPU when no GPU opens. A build that could use one says so, because the
/// CPU is much slower.
#[test]
fn a_gpu_that_does_not_open_is_named() {
    let dir = workspace("device");
    let out = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .args(["models", "list", "--json", "--device", "auto"]) // it needs no model
        .current_dir(&dir)
        .env("LEMMATA_BACKEND", "native")
        .env("LEMMATA_MODELS_DIR", "models")
        .env("LEMMATA_CUDA_ORDINAL", "99")
        .output()
        .unwrap();
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(out.status.success(), "{err}");
    let json: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(json["device"].as_str().is_some(), "{json}");
    let could = candle_core::utils::cuda_is_available();
    assert_eq!(err.contains("runs on the CPU"), could, "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// `compare --paired` handles paired evaluation flags, and arena and paired flags do not mix.
#[test]
fn compare_paired_and_arena_flags_do_not_mix() {
    let dir = workspace("paired");
    let flags = "-b english -k multilingual deberta-v3 --test-file rows.jsonl --cal-data train.jsonl \
        -s q.json --calibration-mode both --bootstrap-samples 50 --permutations 50 --confidence 0.9 \
        --alpha 0.1 --target-accuracy 0.8 --system2-cost 0.02 --seed 7 --slice-by script --warmup 0 \
        -i 1 --min-eval-units 1 --allow-leakage --hypothesis-template {label}";
    let (code, stdout, stderr) = run(
        &dir,
        &format!("compare --paired {flags} --format json -o out.json"),
    );
    assert_eq!(code, 0, "{stderr}");
    let parsed: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(parsed.as_array().map(Vec::len), Some(2), "{parsed}");
    assert_eq!(parsed[0]["candidates_compared"], 2, "{parsed}");
    assert!(dir.join("out.json").exists());

    let (code, stdout, stderr) = run(
        &dir,
        &format!("compare --paired {flags} --format md --output out.md"),
    );
    assert_eq!(code, 0, "{stderr}");
    assert!(stdout.contains("Lemmata Paired Experiment"), "{stdout}");
    assert!(dir.join("out.md").exists());

    let (code, stdout, stderr) = run(
        &dir,
        &format!("compare --paired {flags} --json --multi-label"),
    );
    assert_eq!(code, 0, "{stderr}");
    let ml: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(ml.as_array().map(Vec::len), Some(2), "{ml}");
    assert_eq!(ml[0]["candidates_compared"], 2, "{ml}");

    // Missing split dir fails cleanly, and missing --candidate is a clap usage error.
    assert_eq!(
        run(
            &dir,
            "compare --paired --split-dir splits --candidate english --fail-on-regression",
        )
        .0,
        1
    );
    assert_eq!(run(&dir, "compare --paired --file rows.jsonl").0, 2);

    // The arena's own flags stay, and the two kinds of flags do not mix.
    let (code, arena, _) = run(&dir, "compare -c english -f rows.jsonl -s q.json --json");
    assert!(code == 0 && arena.contains("reference_model"), "{arena}");
    for mixed in [
        "compare --paired -k multilingual -c english -f rows.jsonl",
        "compare -k multilingual -f rows.jsonl",
        "compare --alpha 0.1 -f rows.jsonl",
    ] {
        let (code, _, stderr) = run(&dir, mixed);
        assert!(
            code == 2 && stderr.contains("--paired"),
            "{mixed}: {stderr}"
        );
    }
    // A gate or an output file that only --paired has is never dropped in silence.
    for mixed in [
        "compare -c english -f rows.jsonl --fail-on-regression",
        "compare --data-dir . --output x.json",
        "compare --top-disagreements 3 -f rows.jsonl --base english",
    ] {
        assert_eq!(run(&dir, mixed).0, 2, "{mixed}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `eval` has the text and the gates of `test`, and the formats, the file, and the timed passes of
/// `report`.
#[test]
fn eval_has_what_test_and_report_had() {
    let dir = workspace("eval");
    let eval = |flags: &str| run(&dir, &format!("eval -f rows.jsonl -s q.json {flags}"));
    let json = |text: &str| serde_json::from_str::<serde_json::Value>(text).unwrap();

    let (code, stdout, stderr) = eval("--json --slice-by script --output out/a.json");
    assert_eq!(code, 0, "{stderr}");
    let report = json(&stdout);
    assert_eq!(report["accuracy"], 0.75);
    assert_eq!(report["slices"].as_array().unwrap().len(), 2);
    assert!(report.get("speed").is_none());
    let file = std::fs::read_to_string(dir.join("out/a.json")).unwrap();
    assert_eq!(json(&file), report);

    // The timed passes add their sections, and leave the rest as it was.
    let (_, stdout, _) = eval("--format json --slice-by script -i 2");
    let timed = json(&stdout);
    assert_eq!(timed["accuracy"], 0.75);
    assert_eq!(timed["slices"], report["slices"]);
    let unjudged = format!("{ROWS}{}\n", r#"{"id":"e","text":"τιμολόγιο"}"#);
    std::fs::write(dir.join("unjudged.jsonl"), unjudged).unwrap();
    for timed in ["", "-i 1"] {
        let line = format!("eval -f unjudged.jsonl -s q.json --slice-by script --json {timed}");
        let report = json(&run(&dir, &line).1);
        let left_out = [&report["slices_left_out"], &report["slice_items_left_out"]];
        assert_eq!(left_out, [1, 1], "{timed}");
    }
    assert!(timed["speed"]["latency_p95_ms"].as_f64() > Some(0.0));
    assert!(timed["uncertainty"]["mean_entropy"].is_number());
    assert_eq!(timed["performance"]["total_items_processed"], 8);

    for (flags, first, speed) in [
        ("--format md", "## Evaluation of mock:", false),
        ("--format md --warmup 1", "## Evaluation of mock:", true),
        ("--format csv", "scope,name,label,metric,value,", false),
        (
            "--format compact",
            "mock:convaiinnovations/laya accuracy=0.7500 ",
            false,
        ),
        ("", "✓ 75.0 % right", false),
        ("--iterations 1", "✓ 75.0 % right", true),
    ] {
        let (code, stdout, stderr) = eval(flags);
        assert!(
            code == 0 && stdout.starts_with(first),
            "{flags}: {stdout}{stderr}"
        );
        assert_eq!(
            stdout.contains("Items per second"),
            speed,
            "{flags}: {stdout}"
        );
    }

    // A failed gate shows in every format, and the file is written before the command fails.
    for (format, gate) in [
        ("table", "FAIL"),
        ("md", "FAIL"),
        ("json", "\"failure\": \"acc"),
    ] {
        let (code, stdout, _) = eval(&format!("--format {format} --min-accuracy 0.9 -o g.md"));
        assert!(code == 1 && stdout.contains(gate), "{format}: {stdout}");
        let file = std::fs::read_to_string(dir.join("g.md")).unwrap();
        assert!(file.contains("## Gates") && file.contains("FAIL"), "{file}");
        std::fs::remove_file(dir.join("g.md")).unwrap();
    }
    assert_eq!(eval("--output page.html").0, 0);
    let page = std::fs::read_to_string(dir.join("page.html")).unwrap();
    assert!(page.contains("<svg"));

    // Without a gold label there is nothing to evaluate, but there is something to time.
    assert_eq!(run(&dir, "eval --text refund -s q.json").0, 1);
    assert_eq!(run(&dir, "eval --text refund -s q.json -i 1").0, 0);
    let (code, _, stderr) = eval("--json --format md");
    assert!(code == 2 && stderr.contains("--format"), "{stderr}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `finetune run --auto-eval` scores the new adapter with `eval`, and the run ledger gets the
/// numbers.
#[cfg(unix)]
#[test]
fn auto_eval_runs_eval_and_records_its_numbers() {
    use std::os::unix::fs::PermissionsExt;
    let dir = workspace("auto_eval");
    // A `uv` that leaves what train.py leaves.
    let uv = dir.join("bin/uv");
    std::fs::create_dir(dir.join("bin")).unwrap();
    let script = r#"#!/bin/sh
cd "$LEMMATA_STARTED_IN" && cd "$4/../artifacts" || exit 1
echo '{"manifest_version": "lemmata-ft-2026.1", "run_id": "fake", "status": "completed",
  "base_model": {"checkpoint_slug": "eurobert"}, "method": {"mode": "lora", "r": 16},
  "environment": {"gpu_name": "fake", "wall_time_secs": 5}}' > training_manifest.json
echo '{"peft_type": "LORA"}' > adapter_config.json
printf '\002\000\000\000\000\000\000\000{}' > adapter_model.safetensors
"#;
    std::fs::write(&uv, script).unwrap();
    std::fs::set_permissions(&uv, std::fs::Permissions::from_mode(0o755)).unwrap();

    let (code, stdout, stderr) = run(
        &dir,
        "finetune run --train train.jsonl --val val.jsonl --schema q.json -c eurobert --cpu \
         --out ft --auto-eval --ledger ledger.jsonl",
    );
    assert_eq!(code, 0, "{stdout}{stderr}");
    assert!(!stderr.contains("deprecated: "), "{stderr}");
    let json = |file: &str| {
        let text = std::fs::read_to_string(dir.join(file)).unwrap();
        serde_json::from_str::<serde_json::Value>(&text).unwrap()
    };
    let (report, record) = (json("ft/val_report.json"), json("ledger.jsonl"));
    assert_eq!(record["metrics"]["accuracy"], 0.75, "{record}");
    for name in ["accuracy", "macro_f1", "nll", "ece", "aurc"] {
        assert_eq!(record["metrics"][name], report[name], "{name}");
    }
    let p95 = &report["speed"]["latency_p95_ms"];
    assert!(p95.is_number() && record["metrics"]["p95_ms"] == *p95);
    assert!(record["cascade"]["cost_per_1k_correct_usd"].is_number());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn every_short_name_finds_its_command() {
    use clap::CommandFactory;
    let cli = lemmata::cli::Cli::command();
    for (alias, name) in [
        ("data", "dataset"),
        ("run", "classify"),
        ("predict", "classify"),
        ("infer", "classify"),
        ("ft", "finetune"),
        ("tune", "calibrate"),
        ("why", "explain"),
        ("cookbook", "guide"),
        ("howto", "guide"),
    ] {
        let command = cli.find_subcommand(alias).expect(alias);
        assert_eq!(command.get_name(), name, "{alias}");
    }
}

#[test]
fn a_removed_flag_names_its_replacement() {
    let dir = workspace("removed");
    for (line, replacement) in [
        ("classify --url http://localhost/", "--text"),
        ("classify -u http://localhost/", "--text"),
        (
            "run --taxonomy q.json --text refund",
            "'lemmata taxonomy run --schema",
        ),
        ("classify refund --beam 1", "'lemmata taxonomy run --schema"),
        ("classify refund --shortlist-k 8", "'lemmata taxonomy run'"),
        (
            "eval -f rows.jsonl --shortlist-k 8",
            "'lemmata taxonomy run'",
        ),
        (
            "compare --paired -k english --shortlist-k=8",
            "'lemmata taxonomy run'",
        ),
        ("calibrate --adaptive", "--fit-label-bias"),
        ("tune --adaptive-gamma 0.1", "--fit-label-bias"),
        ("models -c english", "'lemmata models inspect <model>'"),
        ("models --inventory", "'lemmata models list'"),
        ("models --local-dir laya", "'lemmata models inspect DIR'"),
    ] {
        let (code, stdout, stderr) = run(&dir, line);
        assert_eq!((code, stdout.as_str()), (2, ""), "{line}");
        assert!(
            stderr.starts_with("error: removed in v0.2: ") && stderr.contains(replacement),
            "{line}: {stderr}"
        );
    }
    // clap still answers for a flag that never was, or that another command has, and for a word that
    // is no subcommand.
    for line in [
        "classify --urls x",
        "taxonomy show -s q.json --beam 1",
        "classify refund learn --labels a,b",
    ] {
        let (code, _, stderr) = run(&dir, line);
        assert!(
            code == 2 && stderr.contains("unexpected argument"),
            "{line}: {stderr}"
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn v01_commands_removed_in_v03_name_their_replacements() {
    let dir = workspace("removed_v03");
    for (line, expected) in [
        (
            "download",
            "removed in v0.3: use 'lemmata models download <model>' (or 'lemmata models inspect <model>' instead of --verify-only)",
        ),
        (
            "download --all --verify-only",
            "removed in v0.3: use 'lemmata models download <model>' (or 'lemmata models inspect <model>' instead of --verify-only)",
        ),
        (
            "download --help",
            "removed in v0.3: use 'lemmata models download <model>' (or 'lemmata models inspect <model>' instead of --verify-only)",
        ),
        (
            "--backend mock download -c english",
            "removed in v0.3: use 'lemmata models download <model>' (or 'lemmata models inspect <model>' instead of --verify-only)",
        ),
        (
            "pull -m multilingual --verify-only",
            "removed in v0.3: use 'lemmata models download <model>' (or 'lemmata models inspect <model>' instead of --verify-only)",
        ),
        ("test", "removed in v0.3: use 'lemmata eval'"),
        (
            "test -f rows.jsonl -s q.json",
            "removed in v0.3: use 'lemmata eval'",
        ),
        ("test --help", "removed in v0.3: use 'lemmata eval'"),
        (
            "report -f rows.jsonl -s q.json",
            "removed in v0.3: use 'lemmata eval --iterations 3 --warmup 2'",
        ),
        (
            "report --iterations 1",
            "removed in v0.3: use 'lemmata eval --iterations 3 --warmup 2'",
        ),
        (
            "info",
            "removed in v0.3: use 'lemmata models list' or 'lemmata models inspect <model>'",
        ),
        (
            "info -m english",
            "removed in v0.3: use 'lemmata models list' or 'lemmata models inspect <model>'",
        ),
        (
            "info --inventory --json",
            "removed in v0.3: use 'lemmata models list' or 'lemmata models inspect <model>'",
        ),
        (
            "inspect",
            "removed in v0.3: use 'lemmata models inspect <model>'",
        ),
        (
            "inspect --file one.safetensors --json",
            "removed in v0.3: use 'lemmata models inspect <model>'",
        ),
        (
            "experiment --base english --file rows.jsonl",
            "removed in v0.3: use 'lemmata compare --paired'",
        ),
        (
            "ab -b english -k multilingual",
            "removed in v0.3: use 'lemmata compare --paired'",
        ),
        (
            "teacher refresh --split-dir . --schema q.json --out out/tier1",
            "removed in v0.3: use 'lemmata probe refresh'",
        ),
        (
            "teacher refresh --help",
            "removed in v0.3: use 'lemmata probe refresh'",
        ),
        (
            "conformal --file rows.jsonl --schema q.json --alpha 0.2 --qid department",
            "removed in v0.3: use 'lemmata conformal fit', then 'lemmata conformal eval' on other items",
        ),
        (
            "conformal -f rows.jsonl -s q.json",
            "removed in v0.3: use 'lemmata conformal fit', then 'lemmata conformal eval' on other items",
        ),
        (
            "conformal --data-dir .",
            "removed in v0.3: use 'lemmata conformal fit', then 'lemmata conformal eval' on other items",
        ),
        (
            "conformal --qid department",
            "removed in v0.3: use 'lemmata conformal fit', then 'lemmata conformal eval' on other items",
        ),
        (
            "conformal --alpha 0.1",
            "removed in v0.3: use 'lemmata conformal fit', then 'lemmata conformal eval' on other items",
        ),
        (
            "conformal -a 0.1",
            "removed in v0.3: use 'lemmata conformal fit', then 'lemmata conformal eval' on other items",
        ),
        (
            "conformal --schema q.json",
            "removed in v0.3: use 'lemmata conformal fit', then 'lemmata conformal eval' on other items",
        ),
        (
            "conformal -s q.json",
            "removed in v0.3: use 'lemmata conformal fit', then 'lemmata conformal eval' on other items",
        ),
        (
            "conformal -c english --alpha 0.1 --json -f rows.jsonl",
            "removed in v0.3: use 'lemmata conformal fit', then 'lemmata conformal eval' on other items",
        ),
        (
            "conformal --json --qid department --file rows.jsonl",
            "removed in v0.3: use 'lemmata conformal fit', then 'lemmata conformal eval' on other items",
        ),
    ] {
        let (code, stdout, stderr) = run(&dir, line);
        assert_eq!((code, stdout.as_str()), (2, ""), "{line}: {stderr}");
        assert_eq!(stderr.trim(), format!("error: {expected}"), "{line}");
    }

    // Subcommand-scoped invalid args/subcommands must not trigger unrelated v0.3 notices.
    for line in ["dataset test", "conformal fit --json"] {
        let (code, _, stderr) = run(&dir, line);
        assert_eq!(code, 2, "{line}: {stderr}");
        assert!(!stderr.contains("removed in v0.3"), "{line}: {stderr}");
    }

    // Modern aliases and positional words that collide with removed names keep working.
    assert_eq!(run(&dir, "models pull --help").0, 0);
    assert_eq!(
        run(&dir, "classify download --labels billing,technical").0,
        0
    );
    std::fs::remove_dir_all(&dir).unwrap();
}
