//! v0.1.6 regressions: climb, the run ledger, and the decision cache, through the binary with the
//! mock backend. Fine-tunes run a fake `uv`, so nothing here needs weights or a network.

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use serde_json::{Value, json};

use super::tmp;

fn repo(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

fn command(dir: &Path, args: &[&str]) -> Command {
    // The test's own `uv` first, when it has one.
    let path = format!(
        "{}:{}",
        dir.join("bin").display(),
        std::env::var("PATH").unwrap_or_default()
    );
    let mut c = Command::new(env!("CARGO_BIN_EXE_lemmata"));
    c.env("LEMMATA_BACKEND", "mock")
        .env("LEMMATA_CACHE_DIR", dir.join("cache"))
        .env("PATH", path)
        .env_remove("LEMMATA_GPU_HOURLY_USD")
        .current_dir(dir)
        .args(args);
    c
}

fn run(dir: &Path, args: &[&str]) -> Output {
    command(dir, args).output().unwrap()
}

fn text(out: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

fn ok(out: &Output) -> String {
    assert!(out.status.success(), "{}", text(out));
    text(out)
}

/// The command failed, saying each of `needles`.
fn refused(out: &Output, needles: &[&str]) {
    let all = text(out);
    assert!(!out.status.success(), "not refused: {all}");
    for n in needles {
        assert!(all.contains(n), "no `{n}` in: {all}");
    }
}

fn stdout_json(out: &Output) -> Value {
    let text = String::from_utf8_lossy(&out.stdout);
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("not one JSON value ({e}): {text}"))
}

/// A working directory with the benchmark split four ways: 19 train, 1 val, 2 cal, 2 test.
fn workdir(name: &str) -> PathBuf {
    let dir = tmp(name);
    let data = repo("data/system1_golden_benchmark.jsonl");
    std::fs::copy(
        repo("schema/system1_benchmark_questions.json"),
        dir.join("schema.json"),
    )
    .unwrap();
    ok(&run(
        &dir,
        &[
            "dataset",
            "split",
            "--file",
            data.to_str().unwrap(),
            "--schema",
            "schema.json",
            "--out-dir",
            "splits",
            "--seed",
            "42",
        ],
    ));
    dir
}

/// `climb.json` in `dir`. At $3,600 an hour, a second of training costs a dollar.
fn plan(dir: &Path, stages: Value) {
    let plan = json!({
        "version": 1,
        "split_dir": "splits",
        "schema": "schema.json",
        "ledger": "runs/ledger.jsonl",
        "rates": {"gpu_hourly_usd": 3600.0, "system2_cost_per_call_usd": 0.005, "system2_accuracy": 0.98},
        "stages": stages,
    });
    std::fs::write(dir.join("climb.json"), plan.to_string()).unwrap();
}

fn ledger(dir: &Path) -> Vec<Value> {
    std::fs::read_to_string(dir.join("runs/ledger.jsonl"))
        .unwrap_or_default()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn of_kind(dir: &Path, kind: &str) -> Vec<Value> {
    ledger(dir)
        .into_iter()
        .filter(|r| r["kind"] == kind)
        .collect()
}

/// A ledger record `climb` could have written, scored on this plan's val split.
fn record(dir: &Path, kind: &str, id: &str, spec: &str, accuracy: f64, config: Value) -> Value {
    let val = lemmata::engine::file_sha256_hex(&dir.join("splits/val.jsonl")).unwrap();
    json!({
        "run_id": id, "timestamp_utc": "2026-12-01T00:00:00Z", "kind": kind, "model_spec": spec,
        "config": config, "split_eval": "val", "split_sha256": val,
        "metrics": {"accuracy": accuracy, "macro_f1": null, "nll": null, "ece": null, "aurc": null,
                    "p50_ms": 1.0, "p95_ms": 1.0},
    })
}

fn write_ledger(dir: &Path, records: &[Value]) {
    std::fs::create_dir_all(dir.join("runs")).unwrap();
    let lines: String = records.iter().map(|r| format!("{r}\n")).collect();
    std::fs::write(dir.join("runs/ledger.jsonl"), lines).unwrap();
}

/// A `uv` that trains nothing and leaves what train.py leaves. Each `uv run` takes the next line
/// of `attempts`: `interrupted <secs>` saves a checkpoint, writes the total seconds so far, and
/// exits 75; `completed <secs>` writes an artifact with that total; `failed` exits 1.
#[cfg(unix)]
fn fake_uv(dir: &Path, attempts: &[&str]) {
    use std::os::unix::fs::PermissionsExt;
    let bin = dir.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    std::fs::write(bin.join("attempts"), attempts.join("\n") + "\n").unwrap();
    let script = r#"#!/bin/sh
cd "$LEMMATA_STARTED_IN" || exit 1
here=$(dirname "$0"); bundle=$4; out=$(dirname "$bundle"); art="$out/artifacts"
echo "$@" >> "$here/calls"
set -- $(head -1 "$here/attempts"); sed -i.bak 1d "$here/attempts"
[ "$1" = failed ] && exit 1
mode=$(sed -n 's/.*"mode": *"\([a-z]*\)".*/\1/p' "$bundle/bundle_manifest.json" | head -1)
echo "{\"manifest_version\": \"lemmata-ft-2026.1\", \"run_id\": \"fake\", \"status\": \"$1\",
 \"base_model\": {\"checkpoint_slug\": \"eurobert\"}, \"method\": {\"mode\": \"$mode\", \"r\": 16},
 \"environment\": {\"gpu_name\": \"fake\", \"wall_time_secs\": $2}}" > "$art/training_manifest.json"
if [ "$1" = interrupted_resumable ]; then
  mkdir -p "$out/checkpoints/last"; : > "$out/checkpoints/last/trainer_state.pt"; exit 75
fi
weights=adapter_model; [ "$mode" = full ] && weights=model
printf '\002\000\000\000\000\000\000\000{}' > "$art/$weights.safetensors"
[ "$mode" = full ] || echo '{"peft_type": "LORA"}' > "$art/adapter_config.json"
"#;
    std::fs::write(bin.join("uv"), script).unwrap();
    std::fs::set_permissions(bin.join("uv"), std::fs::Permissions::from_mode(0o755)).unwrap();
}

/// A EuroBERT fine-tune candidate with `extra` settings.
fn eurobert(id: &str, extra: Value) -> Value {
    let mut ft = json!({"checkpoint": "eurobert", "max_len": 128});
    for (k, v) in extra.as_object().unwrap() {
        ft[k] = v.clone();
    }
    json!({"id": id, "finetune": ft})
}

// 2.1 ------------------------------------------------------------------------------------------

/// A full fine-tune leaves a whole model and no adapter: `eurobert+<artifacts>` could not load it,
/// so the candidate failed after its GPU time was spent.
#[cfg(unix)]
#[test]
fn a_full_fine_tune_is_scored_as_a_model_of_its_own() {
    let dir = workdir("climb_full");
    fake_uv(&dir, &["completed 5", "completed 5"]);
    plan(
        &dir,
        json!([{"name": "ft", "candidates": [
            {"id": "zs", "eval": "english"},
            eurobert("full", json!({"method": "full"})),
            eurobert("lora", json!({"method": "lora"}))]}]),
    );
    ok(&run(&dir, &["climb", "run"]));
    let tuned = of_kind(&dir, "finetune");
    assert_eq!(tuned.len(), 2, "{tuned:?}");
    for (r, prefix) in tuned
        .iter()
        .zip(["mock:runs/climb/full_", "mock:eurobert+runs/climb/lora_"])
    {
        let spec = r["model_spec"].as_str().unwrap();
        assert!(spec.starts_with(prefix), "{spec}");
        assert!(r["metrics"]["accuracy"].is_number(), "{r}");
    }
    // The spec in the ledger loads it again: finalize scores it on test like any run.
    let full = tuned[0]["run_id"].as_str().unwrap();
    let test = "splits/test.jsonl";
    ok(&run(
        &dir,
        &["climb", "finalize", "--test", test, "--run", full],
    ));
}

/// A candidate that cannot be trained or scored is refused as the plan loads, not at its turn,
/// after the stages before it have spent their GPU time.
#[test]
fn an_impossible_fine_tune_is_refused_before_anything_runs() {
    let dir = workdir("climb_impossible");
    let stages = |ft: Value| {
        json!([
            {"name": "baselines", "candidates": [{"id": "zs", "eval": "english"}]},
            {"name": "tune", "candidates": [{"id": "ft_bad", "finetune": ft}]}])
    };
    for (ft, says) in [
        // Laya has its own joint head.
        (
            json!({"checkpoint": "english", "direct_head": true}),
            "Laya",
        ),
        (
            json!({"checkpoint": "eurobert", "method": "loraa"}),
            "loraa",
        ),
        (json!({"checkpoint": "eurobret"}), "eurobret"),
        (json!({"checkpoint": "eurobert", "epochs": 0}), "--epochs"),
        (
            json!({"checkpoint": "eurobert", "max_len": 9000}),
            "--max-len",
        ),
        (json!({"checkpoint": "route"}), "route"),
    ] {
        plan(&dir, stages(ft));
        refused(&run(&dir, &["climb", "run"]), &["ft_bad", says]);
        assert!(!dir.join("runs").exists(), "something ran before {says}");
    }
    // `direct_head` is fine alone, and with EuroBERT. With the Laya fine-tune it may be merged
    // into, it is not, whichever of the two scores best.
    plan(
        &dir,
        json!([
            {"name": "baselines", "candidates": [{"id": "zs", "eval": "english"}]},
            {"name": "tune", "candidates": [
                eurobert("ft_eb", json!({})),
                {"id": "ft_laya", "finetune": {"checkpoint": "english"}}]},
            {"name": "recipe", "top_k_from_previous": 1,
             "vary": {"direct_head": [true], "rank": [8, 16]}}]),
    );
    refused(
        &run(&dir, &["climb", "run"]),
        &["recipe", "ft_laya_direct_head-true_rank-8", "Laya"],
    );
    assert!(!dir.join("runs").exists(), "something ran");
    // Every recipe is checked, so there is a limit to how many a plan can ask for.
    let many: Vec<u32> = (1..=1000).collect();
    plan(
        &dir,
        json!([
            {"name": "tune", "candidates": [eurobert("ft_eb", json!({}))]},
            {"name": "recipe", "top_k_from_previous": 1,
             "vary": {"rank": many, "epochs": many, "seed": many}}]),
    );
    refused(
        &run(&dir, &["climb", "run"]),
        &["recipe", "1000000000 different fine-tunes", "`vary`"],
    );
}

// 2.2 ------------------------------------------------------------------------------------------

/// Interrupted, resumed, interrupted, resumed, completed: every GPU second is billed once. An
/// interrupted attempt counts from the moment it stops, and the total train.py reports at the end
/// (which holds the attempts before) replaces those records instead of adding to them.
#[cfg(unix)]
#[test]
fn interrupted_gpu_time_counts_against_the_budget_exactly_once() {
    let dir = workdir("climb_interrupted");
    fake_uv(
        &dir,
        &[
            "interrupted_resumable 100",
            "interrupted_resumable 180",
            "completed 250",
        ],
    );
    plan(
        &dir,
        json!([{"name": "ft", "candidates": [
            eurobert("a", json!({})), eurobert("b", json!({"max_len": 256}))]}]),
    );
    let climb = |extra: &[&str]| run(&dir, &[&["climb", "run"][..], extra].concat());
    let spend = |usd: &str| {
        let board = ok(&run(&dir, &["climb", "board"]));
        assert!(
            board.contains(&format!("Training spend: ${usd} on ")),
            "{board}"
        );
    };
    assert_eq!(climb(&[]).status.code(), Some(75));
    let first = of_kind(&dir, "climb_interrupted");
    assert_eq!(first.len(), 1, "{:?}", ledger(&dir));
    assert_eq!(first[0]["training"]["wall_secs"], 100.0);
    assert_eq!(first[0]["training"]["estimated_train_cost_usd"], 100.0);
    spend("100.00");

    // `a` is estimated at an hour, $3,600, and its checkpoint holds 100 s of that: $3,500 left.
    // A dollar less than that does not resume it...
    let out = climb(&["--resume", "--budget-usd", "3599"]);
    let said = ok(&out);
    assert!(
        said.contains("Stopped before a: $100.0000 spent + $3500.0000 estimated"),
        "{said}"
    );
    // ...and nor does a budget its interrupted attempt has already spent.
    let said = ok(&climb(&["--resume", "--budget-usd", "99"]));
    assert!(said.contains("Stopped before a: $100.0000 spent"), "{said}");
    assert_eq!(ledger(&dir).len(), 1, "a stop records nothing");

    // The estimate itself does. Interrupted again at 180 s in all: 80 s more.
    assert_eq!(
        climb(&["--resume", "--budget-usd", "3600"]).status.code(),
        Some(75)
    );
    let secs: Vec<Value> = of_kind(&dir, "climb_interrupted")
        .iter()
        .map(|r| r["training"]["wall_secs"].clone())
        .collect();
    assert_eq!(secs, [json!(100.0), json!(80.0)]);
    spend("180.00");

    // Completed at 250 s in all. `b` finds $250 spent: not $70 (the last attempt), and not $430
    // (the total with the interrupted attempts again).
    let said = ok(&climb(&["--resume", "--budget-usd", "3849.99"]));
    assert!(
        said.contains("Stopped before b: $250.0000 spent + $3600.0000 estimated"),
        "{said}"
    );
    let done = of_kind(&dir, "finetune");
    assert_eq!(done.len(), 1);
    assert_eq!(done[0]["training"]["wall_secs"], 250.0);
    assert_eq!(done[0]["training"]["estimated_train_cost_usd"], 250.0);
    spend("250.00");
    // It never ranks, and the ledger keeps what happened.
    assert_eq!(of_kind(&dir, "climb_interrupted").len(), 2);
}

/// Without `--resume` (or without its checkpoint) train.py starts over, so its total leaves the
/// interrupted attempt out, and climb adds it. Prices follow each attempt's own rate.
#[cfg(unix)]
#[test]
fn training_that_starts_over_still_pays_for_the_interrupted_attempt() {
    let one = json!([{"name": "ft", "candidates": [eurobert("a", json!({}))]}]);
    let bill = |dir: &Path| {
        let t = of_kind(dir, "finetune")[0]["training"].clone();
        (
            t["wall_secs"].clone(),
            t["estimated_train_cost_usd"].clone(),
        )
    };
    for lose_the_checkpoint in [false, true] {
        let dir = workdir(&format!("climb_restart_{lose_the_checkpoint}"));
        fake_uv(&dir, &["interrupted_resumable 100", "completed 150"]);
        plan(&dir, one.clone());
        assert_eq!(run(&dir, &["climb", "run"]).status.code(), Some(75));
        let mut again = vec!["climb", "run", "--gpu-hourly-usd", "7200"];
        if lose_the_checkpoint {
            let ckpt = of_kind(&dir, "climb_interrupted")[0]["parent_run_id"].clone();
            let out = dir.join("runs/climb").join(ckpt.as_str().unwrap());
            std::fs::remove_dir_all(out.join("checkpoints")).unwrap();
            again.push("--resume");
        }
        ok(&run(&dir, &again));
        // 100 s at $1, then 150 s at $2.
        assert_eq!(bill(&dir), (json!(250.0), json!(400.0)));
    }
    // Interrupted at 100 s, started over and interrupted at 40 s, then resumed from there to
    // 100 s in all: 100 + 40 + 60.
    let dir = workdir("climb_restart_then_resume");
    fake_uv(
        &dir,
        &[
            "interrupted_resumable 100",
            "interrupted_resumable 40",
            "completed 100",
        ],
    );
    plan(&dir, one);
    for _ in 0..2 {
        assert_eq!(run(&dir, &["climb", "run"]).status.code(), Some(75));
    }
    ok(&run(&dir, &["climb", "run", "--resume"]));
    assert_eq!(bill(&dir), (json!(200.0), json!(200.0)));
}

/// An interrupted attempt whose manifest gives no time is billed by climb's own clock, not free.
#[cfg(unix)]
#[test]
fn an_interruption_without_a_time_is_billed_by_the_clock() {
    let dir = workdir("climb_no_time");
    fake_uv(&dir, &["interrupted_resumable", "completed 50"]);
    plan(
        &dir,
        json!([{"name": "ft", "candidates": [eurobert("a", json!({}))]}]),
    );
    assert_eq!(run(&dir, &["climb", "run"]).status.code(), Some(75));
    let first = of_kind(&dir, "climb_interrupted")[0]["training"]["wall_secs"].clone();
    let first = first.as_f64().unwrap();
    assert!(first > 0.0 && first < 60.0, "{first}");
    ok(&run(&dir, &["climb", "run", "--resume"]));
    let all = of_kind(&dir, "finetune")[0]["training"]["wall_secs"].clone();
    assert!(
        (all.as_f64().unwrap() - (first + 50.0)).abs() < 1e-6,
        "{all}"
    );
}

/// `--resume` goes back to the first failed candidate, and the budget counted only the runs up to
/// it: what the later ones had cost was forgotten.
#[cfg(unix)]
#[test]
fn resuming_an_early_candidate_counts_what_the_later_ones_spent() {
    let dir = workdir("climb_whole_plan");
    fake_uv(
        &dir,
        &["failed", "completed 500", "completed 700", "completed 1"],
    );
    plan(
        &dir,
        json!([
            {"name": "ft", "candidates": [
                eurobert("a", json!({})), eurobert("b", json!({"max_len": 256}))]},
            {"name": "recipe", "top_k_from_previous": 1, "vary": {"rank": [8]}}]),
    );
    refused(&run(&dir, &["climb", "run"]), &["1 step(s) failed", "a:"]);
    assert_eq!(of_kind(&dir, "finetune").len(), 2, "b, and b at rank 8");
    // $1,200 is spent, so an hour more ($3,600) passes $4,700, and fits $5,000.
    let said = ok(&run(
        &dir,
        &["climb", "run", "--resume", "--budget-usd", "4700"],
    ));
    assert!(said.contains("Stopped before a: $120"), "{said}");
    assert_eq!(of_kind(&dir, "finetune").len(), 2);
    ok(&run(
        &dir,
        &["climb", "run", "--resume", "--budget-usd", "5000"],
    ));
    assert_eq!(of_kind(&dir, "finetune").len(), 3);
}

// 2.4 ------------------------------------------------------------------------------------------

/// Runs that share a model each wrote the whole cache back, so the last one dropped what the
/// others had added.
#[test]
fn parallel_runs_all_keep_their_cached_decisions() {
    let dir = tmp("cache_parallel");
    std::fs::copy(repo("schema/questions.json"), dir.join("schema.json")).unwrap();
    let texts: Vec<String> = (0..12).map(|i| format!("invoice {i} is wrong")).collect();
    let classify = |text: &str| {
        let mut c = command(
            &dir,
            &[
                "classify",
                "--schema",
                "schema.json",
                "--cache",
                "--cache-stats",
                text,
            ],
        );
        c.stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap()
    };
    let children: Vec<_> = texts.iter().map(|t| classify(t)).collect();
    for c in children {
        ok(&c.wait_with_output().unwrap());
    }
    for t in &texts {
        let said = ok(&classify(t).wait_with_output().unwrap());
        assert!(said.contains("1 hits, 0 misses"), "`{t}` was lost: {said}");
    }
    let left: Vec<_> = std::fs::read_dir(dir.join("cache"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "tmp"))
        .collect();
    assert!(left.is_empty(), "{left:?}");
}

/// A cache only saves time. A file that does not parse stopped every later run.
#[test]
fn a_corrupt_cache_does_not_stop_a_run() {
    let dir = tmp("cache_corrupt");
    std::fs::copy(repo("schema/questions.json"), dir.join("schema.json")).unwrap();
    let args = [
        "classify",
        "--schema",
        "schema.json",
        "--cache",
        "--cache-stats",
        "--format",
        "json",
        "my invoice is wrong",
    ];
    let first = run(&dir, &args);
    ok(&first);
    let file = std::fs::read_dir(dir.join("cache"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.extension().is_some_and(|e| e == "json"))
        .unwrap();
    std::fs::write(&file, "{\"torn").unwrap();
    let out = run(&dir, &args);
    let said = ok(&out);
    assert!(said.contains("1 misses") && said.contains("! "), "{said}");
    let answers = |o: &Output| stdout_json(o)[0][1]["answers"].clone();
    assert_eq!(answers(&out), answers(&first));
    // The run replaced it.
    assert!(ok(&run(&dir, &args)).contains("1 hits"), "not saved again");
}

// Section 3 -------------------------------------------------------------------------------------

/// `latest.jsonl` and `backtest.jsonl` contain `test.jsonl`.
#[test]
fn a_file_name_that_only_ends_like_the_test_split_is_allowed() {
    let dir = workdir("climb_names");
    let stages = json!([{"name": "b", "candidates": [{"id": "zs", "eval": "english"}]}]);
    for name in ["latest", "backtest", "my-test", "contest"] {
        plan(&dir, stages.clone());
        let p = std::fs::read_to_string(dir.join("climb.json")).unwrap();
        let p = p.replace("runs/ledger.jsonl", &format!("runs/{name}.jsonl"));
        std::fs::write(dir.join("climb.json"), p).unwrap();
        ok(&run(&dir, &["climb", "run"]));
        assert!(dir.join(format!("runs/{name}.jsonl")).exists());
    }
}

/// Every way to spell the test split stays refused, links and other names for it included.
#[cfg(unix)]
#[test]
fn a_plan_cannot_name_the_test_split_by_another_spelling_or_a_link() {
    let dir = workdir("climb_spellings");
    let splits = dir.join("splits");
    std::fs::create_dir_all(dir.join("runs")).unwrap();
    std::os::unix::fs::symlink(splits.join("test.jsonl"), dir.join("runs/holdout.jsonl")).unwrap();
    std::os::unix::fs::symlink("holdout.jsonl", dir.join("runs/again.jsonl")).unwrap();
    std::fs::hard_link(splits.join("test.jsonl"), dir.join("runs/hard.jsonl")).unwrap();
    std::fs::copy(splits.join("test.jsonl"), dir.join("runs/copy.jsonl")).unwrap();
    let absolute = splits.join("test.jsonl");
    let before = std::fs::read_to_string(&absolute).unwrap();
    // The raw text of a JSON string: the last ones spell `t` as an escape, and `/` too.
    for spelling in [
        "splits/test.jsonl",
        "test.jsonl",
        "splits/TEST.JSONL",
        "splits/../splits/./test.jsonl",
        "splits//test.jsonl/",
        "splits\\\\test.jsonl",
        "eurobert+splits/test.jsonl",
        "--val=test.jsonl",
        "a.jsonl,splits/test.jsonl",
        absolute.to_str().unwrap(),
        "splits/\\u0074est.jsonl",
        "splits\\/te\\u0073t.jsonl",
        "runs/holdout.jsonl",
        "runs/../runs/again.jsonl",
        "runs/hard.jsonl",
        "runs/copy.jsonl",
    ] {
        // In a value, and in a key: a field this version does not read is still the plan's.
        for field in [
            format!("\"notes\": [\"{spelling}\"]"),
            format!("\"{spelling}\": 1"),
        ] {
            let stages = json!([{"name": "b", "candidates": [{"id": "zs", "eval": "english"}]}]);
            plan(&dir, stages);
            let p = std::fs::read_to_string(dir.join("climb.json")).unwrap();
            let p = p.replacen('{', &format!("{{{field}, "), 1);
            std::fs::write(dir.join("climb.json"), p).unwrap();
            refused(&run(&dir, &["climb", "run"]), &["test split"]);
        }
    }
    // Its ledger would append to the test split.
    for ledger in ["runs/holdout.jsonl", "splits/test.jsonl"] {
        plan(
            &dir,
            json!([{"name": "b", "candidates": [{"id": "zs", "eval": "english"}]}]),
        );
        let p = std::fs::read_to_string(dir.join("climb.json")).unwrap();
        let p = p.replace("runs/ledger.jsonl", ledger);
        std::fs::write(dir.join("climb.json"), p).unwrap();
        refused(&run(&dir, &["climb", "run"]), &["test split"]);
    }
    assert!(!dir.join("runs/ledger.jsonl").exists(), "something ran");
    let after = std::fs::read_to_string(&absolute).unwrap();
    assert_eq!(after, before, "the test split changed");
}

/// Without another run, `finalize` compared the champion with itself, and spent the test split on
/// a comparison that cannot say anything.
#[test]
fn finalize_needs_a_zero_shot_baseline_and_picks_the_best_one() {
    let dir = workdir("climb_baseline");
    plan(
        &dir,
        json!([
            {"name": "b", "candidates": [
                {"id": "weak", "eval": "english"}, {"id": "best", "eval": "deberta-v3"},
                {"id": "champ", "eval": "modernbert-nli"}]},
            {"name": "pool", "ensemble_top_k": 2}]),
    );
    ok(&run(&dir, &["climb", "run"]));
    let ran = ledger(&dir);
    // A run of that plan, at another val accuracy.
    let at = |id: &str, accuracy: f64| {
        let mut r = ran
            .iter()
            .find(|r| r["run_id"].as_str().unwrap().starts_with(id))
            .unwrap()
            .clone();
        r["metrics"]["accuracy"] = json!(accuracy);
        r
    };
    std::fs::create_dir_all(dir.join("tuned")).unwrap();
    std::fs::write(
        dir.join("tuned/training_manifest.json"),
        r#"{"manifest_version": "x", "run_id": "t", "status": "completed", "base_model": {"checkpoint_slug": "eurobert"}}"#,
    )
    .unwrap();
    let tuned = record(&dir, "climb", "tuned", "tuned", 0.93, json!({}));
    let (champ, pool) = (at("champ", 0.95), at("ensemble", 0.94));
    let finalize = || run(&dir, &["climb", "finalize", "--test", "splits/test.jsonl"]);
    // The champion alone, then with a pooled ensemble and a fine-tuned model: neither of those is
    // zero-shot.
    for others in [vec![], vec![pool.clone(), tuned.clone()]] {
        write_ledger(&dir, &[vec![champ.clone()], others].concat());
        refused(&finalize(), &["zero-shot", "champ", "--baseline"]);
        let finals = of_kind(&dir, "climb_final");
        assert!(finals.is_empty(), "the test split was spent: {finals:?}");
    }
    // Two zero-shot runs: the better one, though runs that are not zero-shot score higher.
    let best = at("best", 0.6);
    let all = [at("weak", 0.5), champ, pool, tuned, best.clone()];
    write_ledger(&dir, &all);
    ok(&finalize());
    let done = &of_kind(&dir, "climb_final")[0];
    assert_eq!(done["config"]["base"], best["run_id"]);
}

/// `climb finalize --baseline <run id>`.
#[test]
fn finalize_takes_the_baseline_it_is_given() {
    let dir = workdir("climb_baseline_flag");
    plan(
        &dir,
        json!([{"name": "b", "candidates": [{"id": "zs", "eval": "english"}]}]),
    );
    let rec =
        |id: &str, kind: &str, spec: &str, acc: f64| record(&dir, kind, id, spec, acc, json!({}));
    write_ledger(
        &dir,
        &[
            rec("champ", "climb", "modernbert-nli", 0.95),
            rec("weak", "climb", "english", 0.5),
            rec("best", "climb", "deberta-v3", 0.6),
            rec("probe", "probe", "english", 0.7),
        ],
    );
    let finalize = |baseline: &str| {
        let args = [
            "climb",
            "finalize",
            "--test",
            "splits/test.jsonl",
            "--baseline",
            baseline,
        ];
        run(&dir, &args)
    };
    refused(&finalize("champ"), &["champ", "itself"]);
    refused(&finalize("nope"), &["No run nope"]);
    refused(&finalize("probe"), &["probe record"]);
    assert!(
        of_kind(&dir, "climb_final").is_empty(),
        "the test split was spent"
    );
    ok(&finalize("weak"));
    assert_eq!(of_kind(&dir, "climb_final")[0]["config"]["base"], "weak");
}

/// Without a cal split, stage 3 fit ensemble weights and deferral thresholds on val, then
/// reported their score on the same rows.
#[test]
fn stage_3_is_refused_without_a_cal_split() {
    let dir = workdir("climb_no_cal");
    let baselines =
        json!([{"id": "zs_a", "eval": "english"}, {"id": "zs_b", "eval": "deberta-v3"}]);
    let stages = |last: Value| json!([{"name": "b", "candidates": baselines}, last]);
    let pool = json!({"name": "pool", "ensemble_top_k": 2});
    let defer = json!({"name": "defer", "defer_targets": [0.5]});
    std::fs::rename(dir.join("splits/cal.jsonl"), dir.join("cal.jsonl")).unwrap();
    for last in [&pool, &defer] {
        plan(&dir, stages(last.clone()));
        refused(
            &run(&dir, &["climb", "run"]),
            &[last["name"].as_str().unwrap(), "cal.jsonl"],
        );
        assert!(!dir.join("runs").exists(), "something ran");
    }
    // The stages before need no cal split, and neither does a starter plan.
    let init = [
        "climb",
        "init",
        "--split-dir",
        "splits",
        "--schema",
        "schema.json",
    ];
    let init = [&init[..], &["--candidate", "eurobert", "--force"]].concat();
    let said = ok(&run(&dir, &init));
    assert!(said.contains("cal.jsonl"), "{said}");
    let starter = std::fs::read_to_string(dir.join("climb.json")).unwrap();
    assert!(!starter.contains("ensemble_top_k") && !starter.contains("defer_targets"));
    plan(&dir, json!([{"name": "b", "candidates": baselines}]));
    ok(&run(&dir, &["climb", "run"]));

    // A record an older lemmata wrote that way (weights fit on val, scored on val) reads, but is
    // never the champion and never ranks.
    let mut records = ledger(&dir);
    std::fs::write(
        dir.join("runs/climb.json"),
        r#"{"version": 1, "members": ["english"], "member_ids": ["x"], "weights": [1.0]}"#,
    )
    .unwrap();
    records.push(record(
        &dir,
        "climb",
        "ens_on_val",
        "runs/climb.json",
        1.0,
        json!({"weights_fit_on": "val"}),
    ));
    write_ledger(&dir, &records);
    let board = stdout_json(&run(&dir, &["climb", "board", "--format", "json"]));
    let ids: Vec<&str> = board
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["run_id"].as_str().unwrap())
        .collect();
    assert_eq!((ids.len(), ids[2]), (3, "ens_on_val"), "{ids:?}");
    ok(&run(
        &dir,
        &["climb", "finalize", "--test", "splits/test.jsonl"],
    ));
    let parent = of_kind(&dir, "climb_final")[0]["parent_run_id"].clone();
    assert!(parent.as_str().unwrap().starts_with("zs_"), "{parent}");
}

/// An ensemble whose weights were fitted on val, given as a candidate, was scored on val and could
/// become the champion.
#[test]
fn an_ensemble_fitted_on_val_is_no_candidate() {
    let dir = workdir("climb_val_ensemble");
    let fit = [
        "ensemble",
        "-c",
        "english,multilingual",
        "-s",
        "schema.json",
        "--fit-weights",
        "splits/val.jsonl",
        "--export-ensemble",
        "val_ensemble.json",
        "--no-ledger",
    ];
    ok(&run(&dir, &fit));
    let candidates = json!([{"id": "e", "eval": "val_ensemble.json"}]);
    plan(&dir, json!([{"name": "b", "candidates": candidates}]));
    refused(&run(&dir, &["climb", "run"]), &["leaked data", "fit on"]);
    assert!(of_kind(&dir, "climb").is_empty(), "it was scored");
}

/// `--slice-by` printed a table after the JSON, so nothing could parse the output.
#[test]
fn board_json_holds_the_champions_slices() {
    let dir = workdir("climb_slices");
    plan(
        &dir,
        json!([{"name": "b", "candidates": [{"id": "zs", "eval": "english"}]}]),
    );
    ok(&run(&dir, &["climb", "run"]));
    let board = ["climb", "board", "--format", "json"];
    // Without --slice-by, still the array of records.
    let runs = stdout_json(&run(&dir, &board));
    let id = runs[0]["run_id"].clone();
    let sliced = stdout_json(&run(&dir, &[&board[..], &["--slice-by", "auto"]].concat()));
    assert_eq!(sliced["runs"], runs);
    let s = &sliced["champion_slices"];
    assert_eq!((&s["run_id"], &s["split"]), (&id, &json!("val")), "{s}");
    // The one val item answers three questions.
    assert_eq!(s["slices"][0]["sample_count"], 3, "{s}");
    assert!(s["slices"][0]["accuracy"].is_number(), "{s}");
}

/// A deferral policy's accuracy, with System 2 at an assumed 98%, replaced what System 1 scored,
/// so a cascade topped the board on answers nobody had checked.
#[test]
fn a_cascade_keeps_system_1s_accuracy_and_its_own() {
    let dir = workdir("climb_cascade");
    let data = repo("data/system1_golden_benchmark.jsonl");
    let fit = [
        "defer",
        "fit",
        "--val-data",
        data.to_str().unwrap(),
        "--schema",
        "schema.json",
        "--target-accuracy",
        "0.5",
        "--confidence",
        "0.5",
    ];
    ok(&run(&dir, &fit));
    let r = ledger(&dir).remove(0);
    let (acc, both) = (
        &r["metrics"]["accuracy"],
        &r["cascade"]["effective_accuracy"],
    );
    // The mock keeps 18 of 24 items, 15 of them right; the rest go to System 2.
    let expected = 0.75 * (15.0 / 18.0) + 0.25 * 0.98;
    assert!((both.as_f64().unwrap() - expected).abs() < 1e-9, "{r}");
    // Alone, it is right on 16 of the 24.
    assert!((acc.as_f64().unwrap() - 16.0 / 24.0).abs() < 1e-9, "{r}");
    // A v0.1.5 cascade, without the new field, ranks by the accuracy it recorded.
    let mut old = r.clone();
    old["run_id"] = json!("defer_v015");
    old["metrics"]["accuracy"] = both.clone();
    old["cascade"]
        .as_object_mut()
        .unwrap()
        .remove("effective_accuracy");
    let measured = record(&dir, "climb", "measured", "english", 0.75, json!({}));
    write_ledger(&dir, &[r, measured, old]);
    let ids = |extra: &[&str]| -> Vec<String> {
        let args = [&["climb", "board", "--format", "json"][..], extra].concat();
        let rows = stdout_json(&run(&dir, &args));
        let rows = rows.as_array().unwrap().clone();
        let id = |r: &Value| {
            r["run_id"]
                .as_str()
                .unwrap()
                .split('_')
                .next()
                .unwrap()
                .to_string()
        };
        rows.iter().map(id).collect()
    };
    assert_eq!(
        ids(&[]),
        ["measured", "defer", "defer"],
        "models first, then the policies with a System 2, each best first"
    );
    // On the front, both cascades stand at the accuracy their cost buys.
    assert_eq!(
        ids(&["--pareto"]).iter().filter(|i| *i == "defer").count(),
        2
    );
}
