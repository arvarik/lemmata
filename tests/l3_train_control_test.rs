//! Integration tests for package L3 (Training control: ~20 validations on fixed val sample +
//! final on all of val, `--max-train-rows`, `--max-steps`, pre-launch preview + warnings,
//! real-speed ETA after 2 minutes, size-based default epochs with explanation, and `--batch-size auto`).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use indicatif::{ProgressDrawTarget, TermLike};
use lemmata::finetune::{
    MaxTrainRows, PreviewHardware, PreviewRequest, choose_epochs, estimate_training_preview,
    format_training_preview,
};
use lemmata::ui::progress::{Dashboard, Event, JobState};

const TRAIN_PY: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/src/finetune/templates/train.py"
);

#[cfg(unix)]
fn make_split_workspace(
    name: &str,
    n_train: usize,
    n_val: usize,
    n_cal: usize,
    n_test: usize,
    uv_body: &str,
) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;

    let dir = std::env::temp_dir().join(format!("lemmata_l3_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("bin")).unwrap();
    std::fs::create_dir_all(dir.join("splits")).unwrap();
    let uv = dir.join("bin/uv");
    std::fs::write(&uv, format!("#!/bin/sh\n{uv_body}")).unwrap();
    std::fs::set_permissions(&uv, std::fs::Permissions::from_mode(0o755)).unwrap();

    let schema = r#"{"sentiment": {"type": "choice", "instructions": "Is this review positive or negative?", "criteria": {"negative": "dissatisfied", "positive": "satisfied"}}}"#;
    std::fs::write(dir.join("schema.json"), schema).unwrap();

    let write_split = |fname: &str, prefix: &str, n: usize| {
        let mut buf = String::new();
        for i in 0..n {
            let label = if i % 2 == 0 { "positive" } else { "negative" };
            let text = if label == "positive" {
                format!("{prefix} row {i}: great quality and fast shipping, very happy with it")
            } else {
                format!("{prefix} row {i}: broken on arrival and terrible support, want refund")
            };
            buf.push_str(&format!(
                "{{\"id\":\"{prefix}_{i}\",\"state\":\"{text}\",\"ground_truth\":{{\"sentiment\":\"{label}\"}}}}\n"
            ));
        }
        std::fs::write(dir.join("splits").join(fname), buf).unwrap();
    };
    write_split("train.jsonl", "tr", n_train);
    write_split("val.jsonl", "va", n_val);
    write_split("cal.jsonl", "ca", n_cal);
    write_split("test.jsonl", "te", n_test);
    dir
}

#[cfg(unix)]
fn run_lemmata(dir: &Path, args: &[&str]) -> (bool, String, String) {
    let path = std::env::var("PATH").unwrap_or_default();
    let out = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .current_dir(dir)
        .env("PATH", format!("{}:{path}", dir.join("bin").display()))
        .env("LEMMATA_DEVICE", "cpu")
        .env("LEMMATA_MODELS_DIR", dir.join("models"))
        .env("LEMMATA_CACHE_DIR", dir.join("cache"))
        .env("NO_COLOR", "1")
        .args(args)
        .output()
        .unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn max_train_rows_parses_counts_and_percentages_and_refuses_bad_values() {
    assert_eq!(
        MaxTrainRows::parse("50000").unwrap(),
        MaxTrainRows::Count(50_000)
    );
    assert_eq!(MaxTrainRows::parse("1").unwrap(), MaxTrainRows::Count(1));
    assert_eq!(
        MaxTrainRows::parse("10%").unwrap(),
        MaxTrainRows::Percent(10.0)
    );
    assert_eq!(
        MaxTrainRows::parse("12.5%").unwrap(),
        MaxTrainRows::Percent(12.5)
    );
    assert_eq!(
        MaxTrainRows::parse("100%").unwrap(),
        MaxTrainRows::Percent(100.0)
    );
    assert_eq!(MaxTrainRows::Count(50).resolve(200), 50);
    assert_eq!(MaxTrainRows::Count(500).resolve(200), 200);
    assert_eq!(MaxTrainRows::Percent(10.0).resolve(200), 20);
    assert_eq!(MaxTrainRows::Percent(0.1).resolve(10), 1);

    for bad in [
        "", "0", "-5", "0%", "-10%", "100.1%", "150%", "abc", "NaN%", "inf%", "10%%",
    ] {
        assert!(
            MaxTrainRows::parse(bad).is_err(),
            "accepted invalid {bad:?}"
        );
    }
}

#[cfg(unix)]
#[test]
fn max_train_rows_shrinks_only_train_never_val_cal_or_test() {
    let dir = make_split_workspace("shrink", 100, 40, 30, 20, "exit 1\n");
    let count_lines = |p: PathBuf| -> usize {
        std::fs::read_to_string(p)
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .count()
    };

    // 20% of 100 train rows -> 20 train rows; val=40, cal=30, test untouched (20 on disk, absent in bundle).
    let (ok, out1, err1) = run_lemmata(
        &dir,
        &[
            "finetune",
            "prepare",
            "-c",
            "eurobert",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "--max-train-rows",
            "20%",
            "--seed",
            "42",
            "--out",
            "run_pct1",
        ],
    );
    assert!(ok, "stdout={out1}\nstderr={err1}");
    assert_eq!(
        count_lines(dir.join("run_pct1/bundle/data/train.jsonl")),
        20
    );
    assert_eq!(count_lines(dir.join("run_pct1/bundle/data/val.jsonl")), 40);
    assert_eq!(count_lines(dir.join("run_pct1/bundle/data/cal.jsonl")), 30);
    assert!(!dir.join("run_pct1/bundle/data/test.jsonl").exists());
    assert_eq!(count_lines(dir.join("splits/test.jsonl")), 20);

    // Deterministic with the same seed.
    let (ok2, _, err2) = run_lemmata(
        &dir,
        &[
            "finetune",
            "prepare",
            "-c",
            "eurobert",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "--max-train-rows",
            "20%",
            "--seed",
            "42",
            "--out",
            "run_pct2",
        ],
    );
    assert!(ok2, "{err2}");
    assert_eq!(
        std::fs::read_to_string(dir.join("run_pct1/bundle/data/train.jsonl")).unwrap(),
        std::fs::read_to_string(dir.join("run_pct2/bundle/data/train.jsonl")).unwrap()
    );

    // Different --max-train-rows count -> 15 rows and a distinct run_id; val/cal still full size.
    let (ok3, _, err3) = run_lemmata(
        &dir,
        &[
            "finetune",
            "prepare",
            "-c",
            "eurobert",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "--max-train-rows",
            "15",
            "--seed",
            "42",
            "--out",
            "run_cnt",
        ],
    );
    assert!(ok3, "{err3}");
    assert_eq!(count_lines(dir.join("run_cnt/bundle/data/train.jsonl")), 15);
    assert_eq!(count_lines(dir.join("run_cnt/bundle/data/val.jsonl")), 40);
    assert_eq!(count_lines(dir.join("run_cnt/bundle/data/cal.jsonl")), 30);

    let m_pct: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("run_pct1/bundle/bundle_manifest.json")).unwrap(),
    )
    .unwrap();
    let m_cnt: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("run_cnt/bundle/bundle_manifest.json")).unwrap(),
    )
    .unwrap();
    assert_ne!(m_pct["run_id"], m_cnt["run_id"]);
    assert_eq!(m_pct["hyperparameters"]["max_train_rows"], "20%");
    assert_eq!(m_cnt["hyperparameters"]["max_train_rows"], "15");
    assert_eq!(m_pct["hyperparameters"]["source_train_rows"], 100);

    std::fs::remove_dir_all(dir).unwrap();
}

#[cfg(unix)]
#[test]
fn batch_size_auto_max_steps_and_epoch_reason_reach_manifest_and_output() {
    let dir = make_split_workspace("controls", 40, 12, 8, 8, "exit 1\n");

    // Default prepare: batch_size is "auto", epochs chosen automatically and explained in output.
    let (ok, stdout, stderr) = run_lemmata(
        &dir,
        &[
            "finetune",
            "prepare",
            "-c",
            "eurobert",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "--out",
            "run_auto",
        ],
    );
    assert!(ok, "stdout={stdout}\nstderr={stderr}");
    assert!(
        stdout.contains("Epochs") && stdout.contains("--epochs"),
        "expected epoch explanation in prepare output:\n{stdout}"
    );
    let m_auto: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("run_auto/bundle/bundle_manifest.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(m_auto["hyperparameters"]["batch_size"], "auto");
    assert_eq!(m_auto["hyperparameters"]["batch_size_auto"], true);

    // Explicit --epochs, --batch-size, --grad-accum, --max-steps win and change run_id.
    let (ok_exp, stdout_exp, stderr_exp) = run_lemmata(
        &dir,
        &[
            "finetune",
            "prepare",
            "-c",
            "eurobert",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "--epochs",
            "3",
            "--batch-size",
            "4",
            "--grad-accum",
            "3",
            "--max-steps",
            "25",
            "--out",
            "run_exp",
        ],
    );
    assert!(ok_exp, "stdout={stdout_exp}\nstderr={stderr_exp}");
    assert!(
        stdout_exp.contains("3 (explicit --epochs)"),
        "expected explicit epoch reason:\n{stdout_exp}"
    );
    let m_exp: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("run_exp/bundle/bundle_manifest.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(m_exp["hyperparameters"]["epochs"], 3);
    assert_eq!(m_exp["hyperparameters"]["batch_size"], 4);
    assert_eq!(m_exp["hyperparameters"]["grad_accum"], 3);
    assert_eq!(m_exp["hyperparameters"]["max_steps"], 25);
    assert_ne!(m_auto["run_id"], m_exp["run_id"]);

    // Invalid --batch-size, --max-steps 0, --epochs 0 are refused cleanly.
    for bad in [
        &["--batch-size", "0"][..],
        &["--batch-size", "bogus"][..],
        &["--max-steps", "0"][..],
        &["--epochs", "0"][..],
    ] {
        let mut args = vec![
            "finetune",
            "prepare",
            "-c",
            "eurobert",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "--out",
            "run_bad",
        ];
        args.extend_from_slice(bad);
        let (ok_b, _, _) = run_lemmata(&dir, &args);
        assert!(!ok_b, "expected failure for {bad:?}");
    }

    // Size-based default epochs match empirical breakpoints, and explicit --epochs always wins.
    assert_eq!(choose_epochs(None, 300, false).unwrap().epochs, 4);
    assert_eq!(choose_epochs(None, 3_000, false).unwrap().epochs, 3);
    assert_eq!(choose_epochs(None, 30_000, false).unwrap().epochs, 2);
    assert_eq!(choose_epochs(None, 300_000, false).unwrap().epochs, 2);
    assert_eq!(choose_epochs(None, 2_088_205, false).unwrap().epochs, 1);
    assert_eq!(choose_epochs(None, 300, true).unwrap().epochs, 6);
    assert_eq!(choose_epochs(None, 3_000, true).unwrap().epochs, 4);
    assert_eq!(choose_epochs(None, 300_000, true).unwrap().epochs, 2);
    assert_eq!(choose_epochs(None, 2_088_205, true).unwrap().epochs, 1);

    let c_exp = choose_epochs(Some(7), 2_088_205, false).unwrap();
    assert_eq!(c_exp.epochs, 7);
    assert!(c_exp.explicit);
    assert!(c_exp.reason.contains("explicit"));
    assert!(choose_epochs(Some(0), 100, false).is_err());

    std::fs::remove_dir_all(dir).unwrap();
}

#[cfg(unix)]
#[test]
fn preview_prints_rows_tokens_steps_hours_cost_and_warns_when_limits_too_short() {
    let dir = make_split_workspace("preview", 60, 20, 10, 10, "exit 1\n");

    // Non-TTY `auto` (and explicit `--progress plain`) prints a readable plain preview on stderr.
    for extra in [&[][..], &["--progress", "plain"][..]] {
        let mut args = vec![
            "finetune",
            "run",
            "-c",
            "eurobert",
            "--cpu",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "--out",
            "run_prev_plain",
        ];
        args.extend_from_slice(extra);
        let (_ok, _stdout, stderr) = run_lemmata(&dir, &args);
        assert!(
            stderr.contains("Training preview") && stderr.contains("60"),
            "expected readable plain training preview on stderr ({extra:?}):\n{stderr}"
        );
        assert!(
            !stderr.lines().any(|l| l.trim_start().starts_with('{')),
            "plain/non-TTY auto must not emit JSONL preview:\n{stderr}"
        );
    }

    // Explicit `--progress jsonl` keeps EVERY stderr line valid JSON and emits a structured
    // `{"event":"preview", ...}` record before launching uv.
    {
        let args = vec![
            "finetune",
            "run",
            "-c",
            "eurobert",
            "--cpu",
            "--progress",
            "jsonl",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "--out",
            "run_prev",
        ];
        let (_ok, _stdout, stderr) = run_lemmata(&dir, &args);
        let json_lines: Vec<serde_json::Value> = stderr
            .lines()
            .filter(|l| !l.trim().is_empty())
            .filter(|l| !l.starts_with("Error:"))
            .map(|l| {
                serde_json::from_str(l)
                    .unwrap_or_else(|e| panic!("non-JSON stderr line in jsonl mode ({e}): {l:?}"))
            })
            .collect();
        let preview_ev = json_lines
            .iter()
            .find(|v| v["event"] == "preview")
            .unwrap_or_else(|| panic!("missing preview event on stderr:\n{stderr}"));
        assert_eq!(preview_ev["effective_train_rows"], 60);
        assert!(preview_ev["estimated_tokens"].as_u64().unwrap_or(0) > 0);
        assert!(preview_ev["planned_steps"].as_u64().unwrap_or(0) > 0);
        assert!(preview_ev["epochs"].as_u64().unwrap_or(0) >= 1);
        assert!(preview_ev["epochs_reason"].as_str().is_some());
        assert!(preview_ev["estimated_hours"].is_number());
        assert!(preview_ev["estimated_cost_usd"].is_number());
    }

    // `--progress none` suppresses preview output on stderr.
    let (_ok_none, _out_none, err_none) = run_lemmata(
        &dir,
        &[
            "finetune",
            "run",
            "-c",
            "eurobert",
            "--cpu",
            "--progress",
            "none",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "--out",
            "run_prev_none",
        ],
    );
    assert!(
        !err_none.contains("Training preview") && !err_none.contains("\"event\":\"preview\""),
        "expected preview suppressed under --progress none:\n{err_none}"
    );

    // Direct preview calibration check: 1 GB Shape A-like estimate + short max_hours / budget_usd warnings.
    let req = PreviewRequest {
        train_path: dir.join("splits/train.jsonl"),
        val_path: Some(dir.join("splits/val.jsonl")),
        schema_path: dir.join("schema.json"),
        checkpoint: "multilingual".to_string(),
        direct_head: false,
        method: "lora".to_string(),
        max_len: Some(512),
        chunk_strategy: lemmata::model::ChunkStrategy::TruncatePrefix,
        max_windows: 4,
        epochs: None,
        batch_size: None,
        grad_accum: None,
        max_train_rows: None,
        max_steps: None,
        eval_steps: None,
        val_sample_rows: Some(2048),
        smoke_test: false,
        hardware: PreviewHardware::AwsInstance {
            instance_type: "g6.xlarge".to_string(),
            hourly_usd: 0.805,
        },
        max_hours: Some(0.0001),
        budget_usd: Some(0.0001),
    };
    let preview = estimate_training_preview(&req).unwrap();
    assert_eq!(preview.effective_train_rows, 60);
    assert!(preview.estimated_tokens > 0);
    assert!(preview.planned_steps > 0);
    assert!(preview.estimated_secs > 0.0);
    assert!(
        preview.warnings.iter().any(|w| w.contains("--max-hours")),
        "expected --max-hours warning: {:?}",
        preview.warnings
    );
    assert!(
        preview.warnings.iter().any(|w| w.contains("--budget-usd")),
        "expected --budget-usd warning: {:?}",
        preview.warnings
    );
    let rendered = format_training_preview(&preview);
    for needle in [
        "Training preview",
        "Rows",
        "Epochs",
        "Tokens",
        "Steps",
        "Time",
        "Cost",
        "! ",
        "--max-hours",
        "--budget-usd",
    ] {
        assert!(
            rendered.contains(needle),
            "formatted preview missing {needle:?}:\n{rendered}"
        );
    }

    // Explicit eval_steps and non-plain-JSONL files (`.json`, `.csv`, `.jsonl.gz`) stream cleanly.
    let json_train = dir.join("train.json");
    let rows_json: Vec<serde_json::Value> = (0..12)
        .map(|i| {
            serde_json::json!({
                "id": format!("j_{i}"),
                "state": format!("json row {i} with sample text"),
                "ground_truth": {"sentiment": if i % 2 == 0 { "positive" } else { "negative" }}
            })
        })
        .collect();
    std::fs::write(
        &json_train,
        serde_json::to_string_pretty(&rows_json).unwrap(),
    )
    .unwrap();
    let req_json = PreviewRequest {
        train_path: json_train,
        val_path: None,
        eval_steps: Some(5),
        ..req.clone()
    };
    let prev_json = estimate_training_preview(&req_json).unwrap();
    assert_eq!(prev_json.effective_train_rows, 12);
    assert_eq!(prev_json.eval_every, 5);

    // `.csv` and `.jsonl.gz` both stream through `stream_raw_file_chunks` without loading whole files.
    let csv_train = dir.join("train.csv");
    let mut csv_buf = String::from("id,state,sentiment\n");
    for i in 0..14 {
        let lbl = if i % 2 == 0 { "positive" } else { "negative" };
        csv_buf.push_str(&format!("c_{i},\"csv review row {i} with text\",{lbl}\n"));
    }
    std::fs::write(&csv_train, csv_buf).unwrap();
    let prev_csv = estimate_training_preview(&PreviewRequest {
        train_path: csv_train,
        val_path: None,
        ..req.clone()
    })
    .unwrap();
    assert_eq!(prev_csv.effective_train_rows, 14);
    assert!(prev_csv.estimated_tokens > 0);

    let gz_train = dir.join("train.jsonl.gz");
    {
        use std::io::Write;
        let f = std::fs::File::create(&gz_train).unwrap();
        let mut enc = flate2::write::GzEncoder::new(f, flate2::Compression::fast());
        for i in 0..16 {
            let lbl = if i % 2 == 0 { "positive" } else { "negative" };
            writeln!(
                enc,
                "{{\"id\":\"g_{i}\",\"state\":\"gz review row {i} sample text\",\"ground_truth\":{{\"sentiment\":\"{lbl}\"}}}}"
            )
            .unwrap();
        }
        enc.finish().unwrap();
    }
    let prev_gz = estimate_training_preview(&PreviewRequest {
        train_path: gz_train.clone(),
        val_path: Some(gz_train),
        ..req
    })
    .unwrap();
    assert_eq!(prev_gz.effective_train_rows, 16);
    assert_eq!(prev_gz.val_rows, 16);
    assert!(prev_gz.estimated_tokens > 0);

    // External trainers refuse `--max-train-rows` and `--max-steps` explicitly instead of ignoring them.
    let ext_model = dir.join("models/hf/acme--custom-ext");
    std::fs::create_dir_all(&ext_model).unwrap();
    std::fs::write(ext_model.join("config.json"), r#"{"model_type":"qwen2"}"#).unwrap();
    for flag in [&["--max-train-rows", "10"][..], &["--max-steps", "5"][..]] {
        let mut args = vec![
            "finetune",
            "prepare",
            "-c",
            "hf:acme/custom-ext",
            "--trainer-cmd",
            "true",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "--out",
            "run_ext_bad",
        ];
        args.extend_from_slice(flag);
        let (ok_ext, _, err_ext) = run_lemmata(&dir, &args);
        assert!(
            !ok_ext && err_ext.contains("not supported for external trainers"),
            "expected refusal for external trainer with {flag:?}, stderr={err_ext}"
        );
    }

    std::fs::remove_dir_all(dir).unwrap();
}

/// Minimal in-memory terminal matching `tests/ui_progress_test.rs` to verify real-speed ETA after 2 min.
#[derive(Clone)]
struct CaptureTerm(Arc<Mutex<Vec<String>>>);

impl CaptureTerm {
    fn new() -> Self {
        Self(Arc::new(Mutex::new(Vec::new())))
    }
    fn snapshot(&self) -> String {
        self.0.lock().unwrap().join("\n")
    }
}

impl std::fmt::Debug for CaptureTerm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CaptureTerm")
    }
}

impl TermLike for CaptureTerm {
    fn width(&self) -> u16 {
        140
    }
    fn height(&self) -> u16 {
        24
    }
    fn move_cursor_up(&self, _: usize) -> std::io::Result<()> {
        Ok(())
    }
    fn move_cursor_down(&self, _: usize) -> std::io::Result<()> {
        Ok(())
    }
    fn move_cursor_right(&self, _: usize) -> std::io::Result<()> {
        Ok(())
    }
    fn move_cursor_left(&self, _: usize) -> std::io::Result<()> {
        Ok(())
    }
    fn write_line(&self, text: &str) -> std::io::Result<()> {
        self.0.lock().unwrap().push(text.to_string());
        Ok(())
    }
    fn write_str(&self, text: &str) -> std::io::Result<()> {
        self.0.lock().unwrap().push(text.to_string());
        Ok(())
    }
    fn clear_line(&self) -> std::io::Result<()> {
        Ok(())
    }
    fn flush(&self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn dashboard_updates_eta_from_real_measured_speed_after_two_minutes() {
    let term = CaptureTerm::new();
    let target = ProgressDrawTarget::term_like_with_hz(Box::new(term.clone()), 100);
    let mut dash = Dashboard::with_terminal(
        "finetune run",
        target,
        Box::new(|| (24, 140)),
        Box::new(Vec::new()),
    );
    let t0 = Instant::now();
    dash.add_job("ft_l3", None);
    dash.state("ft_l3", JobState::Running, "");

    // Step 10 at t=1s with wildly wrong naive initial ETA (9999s = 2h46m).
    let e1 = Event::parse(
        r#"{"event":"step","run_id":"ft_l3","step":10,"total_steps":1000,"elapsed_s":1.0,"eta_s":9999.0,"train_loss":0.5}"#,
    )
    .unwrap();
    dash.event("ft_l3", &e1);
    dash.tick(t0 + Duration::from_secs(1));

    // Step 100 at t=35s (post-warmup anchor captured at >=30s, still < 120s -> trainer's ETA still shown).
    dash.tick(t0 + Duration::from_secs(35));
    let e2 = Event::parse(
        r#"{"event":"step","run_id":"ft_l3","step":100,"total_steps":1000,"elapsed_s":35.0,"eta_s":9999.0,"train_loss":0.4}"#,
    )
    .unwrap();
    dash.event("ft_l3", &e2);
    dash.tick(t0 + Duration::from_secs(35));
    assert!(
        term.snapshot().contains("ETA 2:46:"),
        "expected initial ETA before 2 min:\n{}",
        term.snapshot()
    );

    // Step 500 at t=155s (>= 120s since first step): real post-warmup speed is (500-100)/(155-35) = 400/120 = 3.333 steps/s.
    // Remaining 500 steps -> 500 / (400/120) = 150s = 02:30 (overriding stale 9999s!), counting down to 02:25 after 5s.
    dash.tick(t0 + Duration::from_secs(155));
    term.0.lock().unwrap().clear();
    let e3 = Event::parse(
        r#"{"event":"step","run_id":"ft_l3","step":500,"total_steps":1000,"elapsed_s":155.0,"eta_s":9999.0,"train_loss":0.3}"#,
    )
    .unwrap();
    dash.event("ft_l3", &e3);
    dash.tick(t0 + Duration::from_secs(155));
    let out = term.snapshot();
    assert!(
        out.contains("ETA 02:30"),
        "expected real measured ETA 02:30 after 2 minutes, got:\n{out}"
    );
    term.0.lock().unwrap().clear();
    dash.tick(t0 + Duration::from_secs(160));
    let out5 = term.snapshot();
    assert!(
        out5.contains("ETA 02:25"),
        "expected real measured ETA to count down to 02:25 after 5s, got:\n{out5}"
    );

    // Resuming restarts `elapsed_s` near 0 in a fresh process: Dashboard detects the clock reset
    // and resets its speed anchors so the resumed run cleanly switches to real speed after 120s.
    dash.tick(t0 + Duration::from_secs(200));
    let e_res1 = Event::parse(
        r#"{"event":"step","run_id":"ft_l3","step":510,"total_steps":1000,"elapsed_s":2.0,"eta_s":400.0,"train_loss":0.28}"#,
    )
    .unwrap();
    dash.event("ft_l3", &e_res1);
    dash.tick(t0 + Duration::from_secs(202));
    dash.tick(t0 + Duration::from_secs(330));
    term.0.lock().unwrap().clear();
    let e_res2 = Event::parse(
        r#"{"event":"step","run_id":"ft_l3","step":760,"total_steps":1000,"elapsed_s":127.0,"eta_s":9999.0,"train_loss":0.25}"#,
    )
    .unwrap();
    dash.event("ft_l3", &e_res2);
    dash.tick(t0 + Duration::from_secs(330));
    // (760 - 510) / (127 - 2) = 250 / 125 = 2.0 steps/s -> 240 remaining steps = 120s = 02:00.
    assert!(
        term.snapshot().contains("ETA 02:00"),
        "expected resumed run measured ETA 02:00, got:\n{}",
        term.snapshot()
    );

    // Spot interruption + resume with cumulative monotonic `elapsed_s` (like `train.py --resume`):
    // `Dashboard::state(Interrupted / Resumed)` resets speed anchors so the new worker measures
    // its own speed cleanly rather than inheriting pre-interruption speed.
    dash.tick(t0 + Duration::from_secs(340));
    dash.state("ft_l3", JobState::Interrupted, "Spot reclaim");
    dash.state("ft_l3", JobState::Resumed, "replacement host");
    let e_spot1 = Event::parse(
        r#"{"event":"step","run_id":"ft_l3","step":770,"total_steps":1000,"elapsed_s":350.0,"eta_s":999.0,"train_loss":0.24}"#,
    )
    .unwrap();
    dash.event("ft_l3", &e_spot1);
    dash.tick(t0 + Duration::from_secs(350));
    // Immediately after resume (< 120s on new host), uses trainer's ETA (999s = 16:39), NOT old anchor.
    dash.tick(t0 + Duration::from_secs(360));
    term.0.lock().unwrap().clear();
    let e_spot_early = Event::parse(
        r#"{"event":"step","run_id":"ft_l3","step":780,"total_steps":1000,"elapsed_s":360.0,"eta_s":999.0,"train_loss":0.23}"#,
    )
    .unwrap();
    dash.event("ft_l3", &e_spot_early);
    dash.tick(t0 + Duration::from_secs(360));
    assert!(
        term.snapshot().contains("ETA 16:39"),
        "expected fresh post-resume estimate before 120s on new host, got:\n{}",
        term.snapshot()
    );
    // After 130s on the replacement host (elapsed_s 350 -> 480, steps 770 -> 900 = 1.0 step/s):
    // remaining 100 steps -> 100s = 01:40.
    dash.tick(t0 + Duration::from_secs(480));
    term.0.lock().unwrap().clear();
    let e_spot2 = Event::parse(
        r#"{"event":"step","run_id":"ft_l3","step":900,"total_steps":1000,"elapsed_s":480.0,"eta_s":999.0,"train_loss":0.20}"#,
    )
    .unwrap();
    dash.event("ft_l3", &e_spot2);
    dash.tick(t0 + Duration::from_secs(480));
    assert!(
        term.snapshot().contains("ETA 01:40"),
        "expected replacement host measured ETA 01:40 after 120s, got:\n{}",
        term.snapshot()
    );
}

#[test]
fn l3_train_py_control_self_test_passes() {
    let run = |flag: &str| {
        Command::new("uv")
            .args(["run", "--offline", "--script", TRAIN_PY, flag])
            .output()
    };
    if !run("--help").is_ok_and(|out| out.status.success()) {
        eprintln!("skipped: uv is absent, or has no cached packages for train.py");
        return;
    }
    let out = run("--self-test-control").unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && stdout.contains("Control self-test OK"),
        "stdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

#[cfg(unix)]
#[test]
fn local_preview_suppresses_cost_and_respects_cpu_and_empty_cuda_visible_devices() {
    let dir = make_split_workspace("cpu_env", 30, 10, 6, 6, "exit 1\n");

    // 1. Local CPU preview (via --cpu) suppresses AWS Cost line and reports CPU.
    let (_ok, stdout, stderr) = run_lemmata(
        &dir,
        &[
            "finetune",
            "run",
            "-c",
            "eurobert",
            "--cpu",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "--out",
            "run_cpu",
        ],
    );
    assert!(
        stderr.contains("Training preview") && stderr.contains("CPU"),
        "expected CPU training preview on stderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("  Cost "),
        "local run without --provider aws must suppress Cost line:\n{stderr}"
    );
    assert!(
        !stdout.contains("cu129") && !stdout.contains("cu126"),
        "CPU run must not pick CUDA PyTorch wheels:\n{stdout}"
    );

    // 2. CUDA_VISIBLE_DEVICES="" also forces CPU preview & CPU PyTorch wheels (even on a GPU host).
    let path = std::env::var("PATH").unwrap_or_default();
    let out = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .current_dir(&dir)
        .env("PATH", format!("{}:{path}", dir.join("bin").display()))
        .env_remove("LEMMATA_DEVICE")
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("LEMMATA_MODELS_DIR", dir.join("models"))
        .env("LEMMATA_CACHE_DIR", dir.join("cache"))
        .env("NO_COLOR", "1")
        .args([
            "finetune",
            "run",
            "-c",
            "eurobert",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "--out",
            "run_empty_cvd",
        ])
        .output()
        .unwrap();
    let cvd_out = String::from_utf8_lossy(&out.stdout);
    let cvd_err = String::from_utf8_lossy(&out.stderr);
    assert!(
        cvd_err.contains("Training preview") && cvd_err.contains("CPU"),
        "CUDA_VISIBLE_DEVICES=\"\" must report CPU in preview:\n{cvd_err}"
    );
    assert!(
        !cvd_err.contains("NVIDIA") && !cvd_err.contains("  Cost "),
        "CUDA_VISIBLE_DEVICES=\"\" must not report NVIDIA GPU or Cost:\n{cvd_err}"
    );
    assert!(
        !cvd_out.contains("cu129") && !cvd_out.contains("cu126"),
        "CUDA_VISIBLE_DEVICES=\"\" must not pick CUDA PyTorch wheels:\n{cvd_out}"
    );

    // 3. Plain-English CUDA fallback warning replaces raw DriverError(CUDA_ERROR_NO_DEVICE, ...).
    let raw_err = anyhow::anyhow!(
        "cannot use CUDA GPU 0: DriverError(CUDA_ERROR_NO_DEVICE, \"no CUDA-capable device is detected\")"
    );
    assert_eq!(
        lemmata::model::native::format_cuda_fallback_warning(&raw_err),
        "Running on CPU (no CUDA GPU detected)"
    );

    std::fs::remove_dir_all(dir).unwrap();
}
