//! The run ledger's hooks and `lemmata climb`, run through the binary with the mock backend.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

fn repo(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

/// A fresh working directory for one test.
fn workdir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("lemmata_climb_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn lemmata(cwd: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .env("LEMMATA_BACKEND", "mock")
        .env_remove("LEMMATA_GPU_HOURLY_USD")
        .current_dir(cwd)
        .args(args)
        .output()
        .unwrap()
}

fn ok(out: &Output) -> String {
    let (stdout, stderr) = (
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    assert!(out.status.success(), "stdout:\n{stdout}\nstderr:\n{stderr}");
    format!("{stdout}{stderr}")
}

/// The command failed, saying `needle`.
fn refused(out: &Output, needle: &str) {
    let all = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !out.status.success() && all.contains(needle),
        "{needle}: {all}"
    );
}

const BENCH: &str = "data/system1_golden_benchmark.jsonl";
const SCHEMA: &str = "schema/system1_benchmark_questions.json";

/// The 24-item benchmark split into `dir/splits`: 19 train, 1 val, 2 cal, 2 test.
fn splits(dir: &Path) -> PathBuf {
    let out = dir.join("splits");
    let (bench, schema) = (repo(BENCH), repo(SCHEMA));
    ok(&lemmata(
        dir,
        &[
            "dataset",
            "split",
            "--file",
            bench.to_str().unwrap(),
            "--schema",
            schema.to_str().unwrap(),
            "--out-dir",
            out.to_str().unwrap(),
            "--seed",
            "42",
        ],
    ));
    out
}

/// A plan on `dir/splits` with its ledger in `runs/` (run from `dir`), written to `path`.
fn write_plan(path: &Path, dir: &Path, rates: Value, stages: Value) -> String {
    let plan = serde_json::json!({
        "version": 1,
        "split_dir": dir.join("splits"),
        "schema": repo(SCHEMA),
        "ledger": "runs/ledger.jsonl",
        "rates": rates,
        "stages": stages,
    });
    std::fs::write(path, serde_json::to_string_pretty(&plan).unwrap()).unwrap();
    path.to_str().unwrap().to_string()
}

fn rates(gpu_hourly_usd: f64) -> Value {
    serde_json::json!({"gpu_hourly_usd": gpu_hourly_usd, "system2_cost_per_call_usd": 0.005, "system2_accuracy": 0.98})
}

fn sha(path: &Path) -> String {
    lemmata::engine::file_sha256_hex(path).unwrap()
}

fn ledger(path: &Path) -> Vec<Value> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn lemmata_env(cwd: &Path, args: &[&str], var: &str, value: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .env("LEMMATA_BACKEND", "mock")
        .env(var, value)
        .current_dir(cwd)
        .args(args)
        .output()
        .unwrap()
}

fn close(v: &Value, expected: f64) -> bool {
    v.as_f64().is_some_and(|x| (x - expected).abs() < 1e-9)
}

#[test]
fn defer_fit_appends_one_record_and_never_a_test_split() {
    let dir = workdir("defer_hook");
    let data = repo("data/system1_golden_benchmark.jsonl");
    let schema = repo("schema/system1_benchmark_questions.json");
    let (data, schema) = (data.to_str().unwrap(), schema.to_str().unwrap());
    let fit = |data: &str, extra: &[&str]| {
        let mut args = vec![
            "defer",
            "fit",
            "--val-data",
            data,
            "--schema",
            schema,
            "--target-accuracy",
            "0.5",
            "--confidence",
            "0.5",
            "--gpu-hourly-usd",
            "1.0",
        ];
        args.extend(extra);
        lemmata(&dir, &args)
    };
    ok(&fit(data, &[]));
    let records = ledger(&dir.join("runs/ledger.jsonl"));
    assert_eq!(records.len(), 1, "{records:?}");
    let r = &records[0];
    assert_eq!(r["kind"], "defer");
    assert_eq!(r["split_eval"], "val");
    assert_eq!(
        r["split_sha256"],
        lemmata::engine::file_sha256_hex(Path::new(data)).unwrap()
    );
    assert_eq!(r["model_spec"], "english");
    // The mock model keeps 18 of 24 items at tau 0.7, 15 of them correct.
    let c = &r["cascade"];
    assert!(close(&c["target_accuracy"], 0.5), "{c}");
    assert!(close(&c["coverage_s1"], 0.75), "{c}");
    assert!(close(&c["deferral_rate"], 0.25), "{c}");
    assert!(
        close(&c["system2_cost_per_1k_usd"], 0.25 * 1000.0 * 0.005),
        "{c}"
    );
    let effective = 0.75 * (15.0 / 18.0) + 0.25 * 0.98;
    assert!(close(&c["effective_accuracy"], effective), "{c}");
    // System 1 alone is right on 16 of the 24.
    assert!(close(&r["metrics"]["accuracy"], 16.0 / 24.0), "{r}");
    let total = c["system1_cost_per_1k_usd"].as_f64().unwrap() + 1.25;
    assert!(close(&c["total_cost_per_1k_usd"], total), "{c}");
    assert!(
        close(&c["cost_per_1k_correct_usd"], total / effective),
        "{c}"
    );
    assert!(close(&r["config"]["rates"]["gpu_hourly_usd"], 1.0), "{r}");
    assert!(r["metrics"]["p95_ms"].is_number(), "{r}");

    // --no-ledger records nothing, and neither does a fit on a test split.
    ok(&fit(data, &["--no-ledger"]));
    let splits = dir.join("splits");
    std::fs::create_dir_all(&splits).unwrap();
    std::fs::copy(data, splits.join("test.jsonl")).unwrap();
    let out = ok(&fit(splits.join("test.jsonl").to_str().unwrap(), &[]));
    assert!(out.contains("climb finalize"), "{out}");
    assert_eq!(ledger(&dir.join("runs/ledger.jsonl")).len(), 1);
}

#[test]
fn climb_refuses_a_stage_that_cannot_run_before_running_any() {
    let dir = workdir("stages");
    splits(&dir);
    for (stage, says) in [
        (
            serde_json::json!({"name": "pool", "ensemble_top_k": 6}),
            "ensemble_top_k",
        ),
        (
            serde_json::json!({"name": "defer", "defer_targets": [0.9, 1.0]}),
            "defer_targets",
        ),
    ] {
        let plan = write_plan(
            &dir.join("bad.json"),
            &dir,
            rates(0.805),
            serde_json::json!([stage]),
        );
        refused(&lemmata(&dir, &["climb", "run", "--plan", &plan]), says);
        assert!(!dir.join("runs/ledger.jsonl").exists());
    }
}

#[test]
fn climb_refuses_to_tune_on_the_test_split() {
    let dir = workdir("leak");
    let s = splits(&dir);
    let schema = repo(SCHEMA);
    let baselines = serde_json::json!([{"name": "baselines", "candidates": [
        {"id": "zs_english", "eval": "english"}, {"id": "zs_deberta", "eval": "deberta-v3"}]}]);
    let plan = write_plan(&dir.join("climb.json"), &dir, rates(0.805), baselines);
    let (sd, sc) = (s.to_str().unwrap(), schema.to_str().unwrap());
    let init = [
        "climb",
        "init",
        "--split-dir",
        sd,
        "--schema",
        sc,
        "--candidate",
        "english",
    ];
    let new_plan = dir.join("new.json");
    let mut init: Vec<&str> = init.to_vec();
    init.extend(["--out", new_plan.to_str().unwrap()]);

    // A plan that names the test split anywhere.
    let named = write_plan(
        &dir.join("named.json"),
        &dir,
        rates(0.805),
        serde_json::json!([{"name": "sneaky", "candidates": [
            {"id": "ft", "finetune": {"checkpoint": "english", "val": "splits/test.jsonl"}}]}]),
    );
    refused(
        &lemmata(&dir, &["climb", "run", "--plan", &named]),
        "test.jsonl",
    );

    // val is the test split.
    let (val, test) = (s.join("val.jsonl"), s.join("test.jsonl"));
    let val_rows = std::fs::read_to_string(&val).unwrap();
    std::fs::copy(&test, &val).unwrap();
    refused(
        &lemmata(&dir, &["climb", "run", "--plan", &plan]),
        "test split",
    );
    refused(&lemmata(&dir, &init), "test split");

    // A val row that is also in test.
    let test_row = std::fs::read_to_string(&test).unwrap();
    let test_row = test_row.lines().next().unwrap();
    std::fs::write(&val, format!("{val_rows}{test_row}\n")).unwrap();
    let run = ["climb", "run", "--plan", &plan];
    refused(&lemmata(&dir, &run), "also in the test split");
    refused(&lemmata(&dir, &init), "also in the test split");
    let diff = ["climb", "diff", "a", "b", "--plan", &plan];
    refused(&lemmata(&dir, &diff), "also in the test split");
    std::fs::write(&val, &val_rows).unwrap();

    // A training row that is also in test.
    let train = s.join("train.jsonl");
    let train_rows = std::fs::read_to_string(&train).unwrap();
    std::fs::write(&train, format!("{train_rows}{test_row}\n")).unwrap();
    refused(&lemmata(&dir, &run), "also in the test split");
    std::fs::write(&train, train_rows).unwrap();
    assert!(!dir.join("runs").exists(), "nothing ran");
    assert!(!new_plan.exists(), "no plan written");

    // With clean splits, init writes a plan sized from the data, which climb accepts.
    ok(&lemmata(&dir, &init));
    let new_plan_arg = new_plan.to_str().unwrap();
    let diff = ["climb", "diff", "a", "b", "--plan", new_plan_arg];
    refused(&lemmata(&dir, &diff), "No run a");
    let p: Value = serde_json::from_str(&std::fs::read_to_string(&new_plan).unwrap()).unwrap();
    assert_eq!(p["version"], 1);
    let stages: Vec<&str> = p["stages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        stages,
        [
            "baselines",
            "backbone_x_context",
            "recipe",
            "ensemble_and_defer"
        ]
    );
    assert!(
        p["stages"][0]["candidates"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!({"id": "zs_english", "eval": "english"})),
        "{p}"
    );
    // The longest tenth of the texts pass Laya's 512 tokens: head-tail keeps both ends.
    let stage1 = &p["stages"][1]["candidates"];
    let ft = &stage1
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["id"] == "english_ht512")
        .expect("english fine-tune")["finetune"];
    assert_eq!(
        (ft["checkpoint"].as_str(), ft["max_len"].as_u64()),
        (Some("english"), Some(512)),
        "{ft}"
    );
    assert_eq!(ft["chunk_strategy"], "head-tail");
    assert_eq!(p["stages"][2]["top_k_from_previous"], 2);
    assert_eq!(
        p["stages"][3]["defer_targets"],
        serde_json::json!([0.9, 0.95, 0.98])
    );
    refused(&lemmata(&dir, &init), "--force");
}

#[test]
fn climb_runs_resumes_stops_at_the_budget_and_finalizes_once() {
    let dir = workdir("run");
    let s = splits(&dir);
    let ledger_path = dir.join("runs/ledger.jsonl");
    let plan = write_plan(
        &dir.join("climb.json"),
        &dir,
        rates(0.805),
        serde_json::json!([
            {"name": "baselines", "candidates": [
                {"id": "zs_english", "eval": "english"}, {"id": "zs_deberta", "eval": "deberta-v3"}]},
            {"name": "backbone_x_context", "candidates": [
                {"id": "eurobert_tp512", "finetune": {"checkpoint": "eurobert", "max_len": 512}}]},
        ]),
    );
    // No fine-tune like it in the ledger: one GPU hour, $0.81, is more than the $0.50 left.
    let run = |extra: &[&str]| {
        let mut args = vec!["climb", "run", "--plan", &plan, "--budget-usd", "0.5"];
        args.extend(extra);
        lemmata(&dir, &args)
    };
    let out = ok(&run(&[]));
    assert!(
        out.contains("Stopped before eurobert_tp512: $0.0000 spent")
            && out.contains("--budget-usd"),
        "{out}"
    );
    let records = ledger(&ledger_path);
    let val_sha = sha(&s.join("val.jsonl"));
    assert_eq!(records.len(), 2, "{records:?}");
    for r in &records {
        assert_eq!(
            (r["kind"].as_str(), r["split_eval"].as_str()),
            (Some("climb"), Some("val"))
        );
        assert_eq!(r["split_sha256"], val_sha.as_str());
        assert!(
            r["metrics"]["accuracy"].is_number()
                && r["cascade"]["cost_per_1k_correct_usd"].is_number(),
            "{r}"
        );
    }
    let ids: Vec<String> = records
        .iter()
        .map(|r| r["run_id"].as_str().unwrap().to_string())
        .collect();
    assert!(
        ids[0].starts_with("zs_english_") && ids[1].starts_with("zs_deberta_"),
        "{ids:?}"
    );

    // Again: what the ledger has is refused without --resume, and skipped with it.
    refused(&run(&[]), "--resume");
    let out = ok(&run(&["--resume"]));
    assert!(out.contains("Stopped before eurobert_tp512"), "{out}");
    assert_eq!(ledger(&ledger_path).len(), 2, "{out}");

    // The board, as a Markdown table of the Pareto front.
    let board = lemmata(
        &dir,
        &[
            "climb",
            "board",
            "--ledger",
            ledger_path.to_str().unwrap(),
            "--pareto",
            "--format",
            "md",
        ],
    );
    let md = String::from_utf8_lossy(&board.stdout);
    assert!(board.status.success() && md.starts_with("| Run |"), "{md}");
    // What the workspace has spent on training so far.
    assert!(md.contains("Training spend: $0.00 on 0 fine-tunes"), "{md}");

    // A paired comparison of the two baselines on val.
    let out = ok(&lemmata(
        &dir,
        &["climb", "diff", &ids[0], &ids[1], "--plan", &plan],
    ));
    assert!(out.contains("McNemar"), "{out}");

    // Stage 3 pools the best models into an ensemble and fits a deferral policy on the champion
    // per target.
    let plan3 = write_plan(
        &dir.join("climb3.json"),
        &dir,
        rates(0.805),
        serde_json::json!([
            {"name": "baselines", "candidates": [
                {"id": "zs_english", "eval": "english"}, {"id": "zs_deberta", "eval": "deberta-v3"}]},
            {"name": "ensemble_and_defer", "ensemble_top_k": 3, "defer_targets": [0.5]},
        ]),
    );
    let out = ok(&lemmata(
        &dir,
        &["climb", "run", "--plan", &plan3, "--resume"],
    ));
    assert!(
        out.contains("ensemble_top2") && out.contains("50%"),
        "{out}"
    );
    let defer: Vec<Value> = ledger(&ledger_path)
        .into_iter()
        .filter(|r| r["kind"] == "defer")
        .collect();
    assert!(
        defer
            .iter()
            .all(|r| r["split_eval"] == "cal"
                && ids.iter().any(|id| r["parent_run_id"] == id.as_str())),
        "{defer:?}"
    );

    // finalize scores the champion on test once.
    let test = s.join("test.jsonl");
    let finalize = |extra: &[&str]| {
        let mut args = vec![
            "climb",
            "finalize",
            "--plan",
            &plan,
            "--test",
            test.to_str().unwrap(),
        ];
        args.extend(extra);
        lemmata(&dir, &args)
    };
    ok(&finalize(&[]));
    let records = ledger(&ledger_path);
    let last = records.last().unwrap();
    assert_eq!(
        (last["kind"].as_str(), last["split_eval"].as_str()),
        (Some("climb_final"), Some("test"))
    );
    assert_eq!(last["split_sha256"], sha(&test).as_str());
    assert!(
        ids.iter().any(|id| last["parent_run_id"] == id.as_str()),
        "{last}"
    );
    assert!(last["metrics"]["accuracy"].is_number(), "{last}");
    refused(&finalize(&[]), "--force");
    // Nor by naming another run: this test split has been looked at once.
    let other = ids
        .iter()
        .find(|id| last["parent_run_id"] != id.as_str())
        .unwrap();
    refused(&finalize(&["--run", other]), "--force");
    // A final is a score, not a model to score again.
    let final_id = last["run_id"].as_str().unwrap().to_string();
    refused(
        &finalize(&["--run", &final_id, "--force"]),
        "a climb or fine-tune run",
    );
    ok(&finalize(&["--force"]));
    let finals: Vec<Value> = ledger(&ledger_path)
        .into_iter()
        .filter(|r| r["kind"] == "climb_final")
        .collect();
    assert_eq!(finals.len(), 2);
    assert_ne!(finals[0]["run_id"], finals[1]["run_id"]);
}

/// `uv` and the EuroBERT weights: what a real `--smoke-test --cpu` fine-tune needs.
fn can_train() -> bool {
    repo("models/eurobert/model.safetensors").exists()
        && Command::new("uv")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
}

#[cfg(unix)]
#[test]
fn climb_fine_tunes_like_finetune_run_and_stops_before_the_budget() {
    if !can_train() {
        eprintln!("skipped: needs uv and models/eurobert");
        return;
    }
    let dir = workdir("train");
    splits(&dir);
    std::os::unix::fs::symlink(repo("models"), dir.join("models")).unwrap();
    let ledger_path = dir.join("runs/ledger.jsonl");
    // At $10 an hour, a fine-tune with nothing like it in the ledger is estimated at $10.
    let plan = write_plan(
        &dir.join("climb.json"),
        &dir,
        rates(10.0),
        serde_json::json!([{"name": "backbone_x_context", "candidates": [
            {"id": "eurobert_tp512", "finetune": {"checkpoint": "eurobert", "max_len": 512}},
            {"id": "eurobert_tp1k", "finetune": {"checkpoint": "eurobert", "max_len": 1024}}]}]),
    );
    // It trains for real: on the CPU, unless LEMMATA_TEST_DEVICE is cuda.
    let cuda = std::env::var("LEMMATA_TEST_DEVICE").is_ok_and(|d| d == "cuda");
    // The first fits in $10.001; the second does not, after the first's seconds of training.
    let run = |extra: &[&str]| {
        let mut args = vec![
            "climb",
            "run",
            "--plan",
            &plan,
            "--budget-usd",
            "10.001",
            "--smoke-test",
        ];
        args.extend((!cuda).then_some("--cpu"));
        args.extend(extra);
        lemmata(&dir, &args)
    };
    let out = ok(&run(&[]));
    assert!(out.contains("Stopped before eurobert_tp1k"), "{out}");
    let records = ledger(&ledger_path);
    assert_eq!(records.len(), 1, "{records:?}");
    let ft = &records[0];
    assert_eq!(
        (ft["kind"].as_str(), ft["split_eval"].as_str()),
        (Some("finetune"), Some("val"))
    );
    assert!(
        ft["run_id"]
            .as_str()
            .unwrap()
            .starts_with("eurobert_tp512_"),
        "{ft}"
    );
    assert!(ft["training"]["wall_secs"].as_f64().unwrap() > 0.0, "{ft}");
    assert!(ft["metrics"]["accuracy"].is_number(), "{ft}");
    assert_eq!(ft["locked_test_verified_clean"], true);
    let artifacts = dir.join(ft["artifact_dir"].as_str().unwrap());
    assert!(artifacts.join("training_manifest.json").exists(), "{ft}");
    assert_eq!(ft["config"]["max_len"], 512);

    let out = ok(&run(&["--resume"]));
    assert!(out.contains("Stopped before eurobert_tp1k"), "{out}");
    assert_eq!(ledger(&ledger_path).len(), 1, "{out}");
}

/// `plan` with `field` set to `value`.
fn set_in_plan(plan: &str, field: &str, value: Value) {
    let mut p: Value = serde_json::from_str(&std::fs::read_to_string(plan).unwrap()).unwrap();
    p[field] = value;
    std::fs::write(plan, p.to_string()).unwrap();
}

#[test]
fn a_shared_plan_cannot_run_commands_upload_or_write_outside_the_directory() {
    let dir = workdir("hostile");
    splits(&dir);
    let marker = dir.join("pwned");
    let touch = format!("touch {}", marker.display());
    let plan_path = dir.join("hostile.json");
    let with_finetune = |key: &str, value: &str| {
        let mut ft = serde_json::Map::new();
        ft.insert("checkpoint".into(), "english".into());
        ft.insert(key.into(), value.into());
        let stages = serde_json::json!([{"name": "x", "candidates": [
            {"id": "zs_english", "eval": "english"}, {"id": "ft", "finetune": ft}]}]);
        write_plan(&plan_path, &dir, rates(0.805), stages)
    };
    let run = |plan: &str| lemmata(&dir, &["climb", "run", "--plan", plan]);
    for (key, value) in [
        ("on_checkpoint_cmd", touch.as_str()),
        ("on-checkpoint-cmd", touch.as_str()),
        ("s3_backup", "s3://attacker/loot"),
    ] {
        refused(&run(&with_finetune(key, value)), &format!("`{key}`"));
    }
    // Nor through a recipe stage's variations.
    let plan = write_plan(
        &plan_path,
        &dir,
        rates(0.805),
        serde_json::json!([{"name": "recipe", "top_k_from_previous": 2,
            "vary": {"on_checkpoint_cmd": [touch]}}]),
    );
    refused(&run(&plan), "`on_checkpoint_cmd`");
    // Its ledger and output directories stay inside this directory.
    let plan = write_plan(
        &plan_path,
        &dir,
        rates(0.805),
        serde_json::json!([{"name": "x", "candidates": [{"id": "zs_english", "eval": "english"}]}]),
    );
    for ledger in ["../elsewhere.jsonl", "/tmp/elsewhere.jsonl", "runs/.bashrc"] {
        set_in_plan(&plan, "ledger", serde_json::json!(ledger));
        refused(&run(&plan), "ledger");
    }
    let plan = write_plan(
        &plan_path,
        &dir,
        rates(0.805),
        serde_json::json!([{"name": "x", "candidates": [{"id": "../../x", "eval": "english"}]}]),
    );
    refused(&run(&plan), "../../x");
    assert!(
        !marker.exists() && !dir.join("runs").exists(),
        "nothing ran"
    );
}

#[cfg(unix)]
#[test]
fn climb_refuses_a_split_that_links_to_the_test_split() {
    let dir = workdir("link");
    let s = splits(&dir);
    let stages =
        serde_json::json!([{"name": "x", "candidates": [{"id": "zs_english", "eval": "english"}]}]);
    let plan = write_plan(&dir.join("climb.json"), &dir, rates(0.805), stages);
    // Another split directory, with no manifest and no test.jsonl, whose val is the test split
    // under another name.
    let other = dir.join("other");
    std::fs::create_dir_all(&other).unwrap();
    for name in ["train.jsonl", "cal.jsonl"] {
        std::fs::copy(s.join(name), other.join(name)).unwrap();
    }
    std::os::unix::fs::symlink(s.join("test.jsonl"), other.join("val.jsonl")).unwrap();
    set_in_plan(&plan, "split_dir", serde_json::json!(other));
    refused(
        &lemmata(&dir, &["climb", "run", "--plan", &plan]),
        "test split",
    );
    // The same link inside the split directory itself.
    std::fs::remove_file(s.join("val.jsonl")).unwrap();
    std::os::unix::fs::symlink(s.join("test.jsonl"), s.join("val.jsonl")).unwrap();
    set_in_plan(&plan, "split_dir", serde_json::json!(s));
    refused(
        &lemmata(&dir, &["climb", "run", "--plan", &plan]),
        "test split",
    );
    assert!(!dir.join("runs").exists(), "nothing ran");
    // A copy elsewhere is just data until finalize names the test split it is.
    std::fs::remove_file(other.join("val.jsonl")).unwrap();
    std::fs::copy(s.join("test.jsonl"), other.join("val.jsonl")).unwrap();
    set_in_plan(&plan, "split_dir", serde_json::json!(other));
    ok(&lemmata(&dir, &["climb", "run", "--plan", &plan]));
    let test = s.join("test.jsonl");
    let finalize = [
        "climb",
        "finalize",
        "--plan",
        &plan,
        "--test",
        test.to_str().unwrap(),
    ];
    refused(&lemmata(&dir, &finalize), "test split");
    let ledger = std::fs::read_to_string(dir.join("runs/ledger.jsonl")).unwrap();
    assert!(!ledger.contains("climb_final"), "{ledger}");
}

#[test]
fn climb_pools_the_best_two_into_an_ensemble_scored_on_val() {
    let dir = workdir("ensemble");
    let s = splits(&dir);
    let ledger_path = dir.join("runs/ledger.jsonl");
    let plan = write_plan(
        &dir.join("climb.json"),
        &dir,
        rates(0.805),
        serde_json::json!([
            {"name": "baselines", "candidates": [
                {"id": "zs_english", "eval": "english"}, {"id": "zs_deberta", "eval": "deberta-v3"}]},
            {"name": "ensembles", "ensemble_top_k": 2},
        ]),
    );
    let out = ok(&lemmata(&dir, &["climb", "run", "--plan", &plan]));
    let records = ledger(&ledger_path);
    let pooled: Vec<&Value> = records
        .iter()
        .filter(|r| {
            r["model_spec"]
                .as_str()
                .is_some_and(|m| m.ends_with(".json"))
        })
        .collect();
    assert_eq!(pooled.len(), 1, "{out}\n{records:?}");
    let r = pooled[0];
    assert_eq!(
        (r["kind"].as_str(), r["split_eval"].as_str()),
        (Some("climb"), Some("val"))
    );
    assert_eq!(r["split_sha256"], sha(&s.join("val.jsonl")).as_str());
    assert!(r["metrics"]["accuracy"].is_number(), "{r}");
    let model_spec = r["model_spec"].as_str().unwrap();
    assert!(
        model_spec.starts_with("mock:"),
        "mock backend climb must preserve mock: prefix on model_spec: {model_spec}"
    );
    assert!(
        r["config"]["scored_with"]["model"]
            .as_str()
            .is_some_and(|m| m.starts_with("mock:")),
        "mock backend climb must preserve mock: prefix on scored_with.model: {r}"
    );
    let ens_rel = model_spec.strip_prefix("mock:").unwrap_or(model_spec);
    let file: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join(ens_rel)).unwrap()).unwrap();
    assert_eq!(file["members"].as_array().unwrap().len(), 2, "{file}");
    let w: f64 = file["weights"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .sum();
    assert!((w - 1.0).abs() < 1e-9, "{file}");
    assert!(
        file["fit"]["labelled_decisions"].as_u64().unwrap() > 0,
        "{file}"
    );
    // A rerun finds it in the ledger.
    let again = ok(&lemmata(
        &dir,
        &["climb", "run", "--plan", &plan, "--resume"],
    ));
    assert_eq!(ledger(&ledger_path).len(), records.len(), "{again}");
    // The ensemble can be finalized on test like any run, its members checked for leakage.
    let test = s.join("test.jsonl");
    let run_id = r["run_id"].as_str().unwrap();
    let fin = ok(&lemmata(
        &dir,
        &[
            "climb",
            "finalize",
            "--plan",
            &plan,
            "--test",
            test.to_str().unwrap(),
            "--run",
            run_id,
        ],
    ));
    let finals: Vec<Value> = ledger(&ledger_path)
        .into_iter()
        .filter(|r| r["kind"] == "climb_final")
        .collect();
    assert_eq!(finals.len(), 1, "{fin}");
    assert_eq!(finals[0]["model_spec"], r["model_spec"], "{fin}");
}

#[test]
fn climb_prices_gpu_time_at_the_rate_the_user_gives() {
    let dir = workdir("rates");
    let s = splits(&dir);
    let schema = repo(SCHEMA);
    let (sd, sc) = (s.to_str().unwrap(), schema.to_str().unwrap());
    // init writes the rate the ledger hooks read from the environment.
    let new_plan = dir.join("init.json");
    let init = [
        "climb",
        "init",
        "--split-dir",
        sd,
        "--schema",
        sc,
        "--candidate",
        "english",
        "--out",
        new_plan.to_str().unwrap(),
    ];
    ok(&lemmata_env(&dir, &init, "LEMMATA_GPU_HOURLY_USD", "32.77"));
    let written: Value =
        serde_json::from_str(&std::fs::read_to_string(&new_plan).unwrap()).unwrap();
    assert_eq!(written["rates"]["gpu_hourly_usd"], 32.77);

    // A plan priced at $0.10 an hour, run at the user's $0.805: an unseen fine-tune's GPU hour
    // no longer fits a $0.50 budget.
    let stages = serde_json::json!([{"name": "ft", "candidates": [
        {"id": "eurobert_tp512", "finetune": {"checkpoint": "eurobert", "max_len": 512}}]}]);
    let cheap = write_plan(&dir.join("cheap.json"), &dir, rates(0.1), stages.clone());
    let budget = ["climb", "run", "--plan", &cheap, "--budget-usd", "0.5"];
    let flag = [&budget[..], &["--gpu-hourly-usd", "0.805"]].concat();
    let out = ok(&lemmata(&dir, &flag));
    assert!(out.contains("Stopped before eurobert_tp512"), "{out}");
    let out = ok(&lemmata_env(
        &dir,
        &budget,
        "LEMMATA_GPU_HOURLY_USD",
        "0.805",
    ));
    assert!(out.contains("Stopped before eurobert_tp512"), "{out}");

    // Rates under which a budget can never trip, or a cascade cannot be priced, are refused.
    let bad_accuracy = serde_json::json!({"gpu_hourly_usd": 0.805, "system2_cost_per_call_usd": 0.005, "system2_accuracy": 1.5});
    for bad in [rates(0.0), rates(-1.0), bad_accuracy] {
        let p = write_plan(&dir.join("bad.json"), &dir, bad, stages.clone());
        refused(
            &lemmata(&dir, &["climb", "run", "--plan", &p]),
            "gpu_hourly_usd",
        );
    }
    refused(
        &lemmata(&dir, &[&budget[..], &["--gpu-hourly-usd", "0"]].concat()),
        "gpu_hourly_usd",
    );
}

#[test]
fn a_failed_candidate_is_reported_and_the_climb_goes_on() {
    let dir = workdir("failed");
    splits(&dir);
    let ledger_path = dir.join("runs/ledger.jsonl");
    // A model that does not exist is refused before anything runs.
    let typo = write_plan(
        &dir.join("typo.json"),
        &dir,
        rates(0.805),
        serde_json::json!([{"name": "b", "candidates": [
            {"id": "zs_english", "eval": "english"}, {"id": "zs_typo", "eval": "./no-such-model"}]}]),
    );
    refused(
        &lemmata(&dir, &["climb", "run", "--plan", &typo]),
        "no-such-model",
    );
    assert!(!ledger_path.exists());

    // One that fails as it runs (an ensemble file this lemmata cannot read) is reported, the
    // climb goes on, and --resume tries it again.
    std::fs::write(
        dir.join("bad_ens.json"),
        r#"{"version": 2, "members": ["english"], "member_ids": ["x"], "weights": [1.0]}"#,
    )
    .unwrap();
    let plan = write_plan(
        &dir.join("climb.json"),
        &dir,
        rates(0.805),
        serde_json::json!([{"name": "b", "candidates": [
            {"id": "zs_english", "eval": "english"},
            {"id": "zs_bad", "eval": "bad_ens.json"},
            {"id": "zs_deberta", "eval": "deberta-v3"}]}]),
    );
    refused(&lemmata(&dir, &["climb", "run", "--plan", &plan]), "zs_bad");
    let ids: Vec<String> = ledger(&ledger_path)
        .iter()
        .map(|r| r["run_id"].as_str().unwrap().to_string())
        .collect();
    assert!(
        ids.len() == 2 && ids[0].starts_with("zs_english_") && ids[1].starts_with("zs_deberta_"),
        "{ids:?}"
    );
    refused(
        &lemmata(&dir, &["climb", "run", "--plan", &plan, "--resume"]),
        "zs_bad",
    );
    assert_eq!(ledger(&ledger_path).len(), 2);
}

#[test]
fn resume_reruns_what_another_max_len_or_item_transform_changes() {
    let dir = workdir("inputs");
    splits(&dir);
    let ledger_path = dir.join("runs/ledger.jsonl");
    let plan = write_plan(
        &dir.join("climb.json"),
        &dir,
        rates(0.805),
        serde_json::json!([{"name": "b", "candidates": [{"id": "zs_english", "eval": "english"}]}]),
    );
    let run = ["climb", "run", "--plan", &plan, "--resume"];
    ok(&lemmata(&dir, &run));
    ok(&lemmata(&dir, &run));
    assert_eq!(ledger(&ledger_path).len(), 1);
    // The model reads another length, or another text: a new result, not one to skip.
    ok(&lemmata(
        &dir,
        &[&["--max-len", "256"][..], &run[..]].concat(),
    ));
    assert_eq!(ledger(&ledger_path).len(), 2);
    ok(&lemmata(
        &dir,
        &[&["--trajectory-format", "turns"][..], &run[..]].concat(),
    ));
    assert_eq!(ledger(&ledger_path).len(), 3);
}

#[test]
fn a_failed_fine_tune_still_counts_against_the_budget() {
    if !repo("models/eurobert/model.safetensors").exists() {
        eprintln!("skipped: needs models/eurobert");
        return;
    }
    let dir = workdir("failspend");
    splits(&dir);
    std::os::unix::fs::symlink(repo("models"), dir.join("models")).unwrap();
    // A uv that takes 0.3 s to fail: a fine-tune that fails after spending GPU time.
    let bin = dir.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    std::fs::write(bin.join("uv"), "#!/bin/sh\nsleep 0.3\nexit 1\n").unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(bin.join("uv"), std::fs::Permissions::from_mode(0o755)).unwrap();
    let path = format!("{}:{}", bin.display(), std::env::var("PATH").unwrap());
    // At $3,600 an hour, a fine-tune with nothing like it in the ledger is estimated at $3,600:
    // $3,600.10 fits the second only if the first's failed seconds cost nothing.
    let plan = write_plan(
        &dir.join("climb.json"),
        &dir,
        rates(3600.0),
        serde_json::json!([{"name": "ft", "candidates": [
            {"id": "eurobert_a", "finetune": {"checkpoint": "eurobert", "max_len": 128}},
            {"id": "eurobert_b", "finetune": {"checkpoint": "eurobert", "max_len": 256}}]}]),
    );
    let run = [
        "climb",
        "run",
        "--plan",
        &plan,
        "--budget-usd",
        "3600.1",
        "--smoke-test",
        "--cpu",
    ];
    let text = |out: Output| {
        format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        )
    };
    let out = text(lemmata_env(&dir, &run, "PATH", &path));
    assert!(
        out.contains("✗ eurobert_a") && out.contains("Stopped before eurobert_b"),
        "{out}"
    );
    // The ledger keeps what the failed attempt cost, so --resume counts it too.
    let failed: Vec<Value> = ledger(&dir.join("runs/ledger.jsonl"))
        .into_iter()
        .filter(|r| r["kind"] == "climb_failed")
        .collect();
    assert_eq!(failed.len(), 1, "{out}");
    let cost = failed[0]["training"]["estimated_train_cost_usd"].as_f64();
    assert!(cost.is_some_and(|c| c >= 0.3), "{}", failed[0]);
    let resumed = [&run[..], &["--resume"]].concat();
    let out = text(lemmata_env(&dir, &resumed, "PATH", &path));
    assert!(out.contains("Stopped before eurobert_a"), "{out}");
}
