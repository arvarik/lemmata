//! `lemmata climb` as a search: objectives and constraints, seeds, each run's own schema and
//! answers, and the rows held out to confirm the champion. Through the binary with the mock
//! backend. Fine-tunes run a fake `uv`, so nothing here needs weights or a network.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::{Value, json};

fn repo(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

/// `PATH` with the test's own `uv` first, when it has one.
fn path(dir: &Path) -> String {
    let rest = std::env::var("PATH").unwrap_or_default();
    format!("{}:{rest}", dir.join("bin").display())
}

fn run(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .env("LEMMATA_BACKEND", "mock")
        .env("LEMMATA_CACHE_DIR", dir.join("cache"))
        .env("PATH", path(dir))
        .env_remove("LEMMATA_GPU_HOURLY_USD")
        .env_remove("LEMMATA_MODELS_DIR")
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap()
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

fn lines(path: &Path) -> Vec<String> {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    text.lines().map(str::to_string).collect()
}

/// A working directory with the benchmark cut by hand: 4 rows each in train, cal, and test, and
/// 12 in val, where the first two are one leakage group.
fn workdir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("lemmata_m3_climb_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("splits")).unwrap();
    std::fs::copy(
        repo("schema/system1_benchmark_questions.json"),
        dir.join("schema.json"),
    )
    .unwrap();
    let mut rows: Vec<Value> = lines(&repo("data/system1_golden_benchmark.jsonl"))
        .iter()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(rows.len(), 24);
    for row in &mut rows[4..6] {
        row["metadata"] = json!({"leakage_group_id": "pair"});
    }
    for (split, range) in [
        ("train", 0..4),
        ("val", 4..16),
        ("cal", 16..20),
        ("test", 20..24),
    ] {
        let text: String = rows[range].iter().map(|r| format!("{r}\n")).collect();
        std::fs::write(dir.join(format!("splits/{split}.jsonl")), text).unwrap();
    }
    dir
}

/// `climb.json` in `dir` with `extra` fields.
fn plan(dir: &Path, extra: Value, stages: Value) {
    let mut plan = json!({
        "version": 1, "split_dir": "splits", "schema": "schema.json",
        "ledger": "runs/ledger.jsonl", "stages": stages,
    });
    for (k, v) in extra.as_object().unwrap() {
        plan[k] = v.clone();
    }
    std::fs::write(dir.join("climb.json"), plan.to_string()).unwrap();
}

fn eval(id: &str, spec: &str) -> Value {
    json!({"id": id, "eval": spec})
}

fn ledger(dir: &Path) -> Vec<Value> {
    lines(&dir.join("runs/ledger.jsonl"))
        .iter()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn of_kind(dir: &Path, kind: &str) -> Vec<Value> {
    let mut records = ledger(dir);
    records.retain(|r| r["kind"] == kind);
    records
}

fn id(r: &Value) -> &str {
    r["run_id"].as_str().unwrap()
}

/// The file with what the run `run` answered on the rows that `r` was scored on.
fn answers(dir: &Path, run: &str, r: &Value) -> PathBuf {
    let field = |name: &str| r[name].as_str().unwrap();
    let (split, sha) = (field("split_eval"), &field("split_sha256")[..12]);
    dir.join(format!("runs/climb/preds/{run}.{split}.{sha}.jsonl"))
}

/// The line of `climb run` about its champion.
fn closing(out: &str) -> &str {
    let mut lines = out.lines();
    lines.rfind(|l| l.contains("the best of")).expect(out)
}

/// A working directory with one question, `team`. The mock picks the option whose description has a
/// word of the row, else `north`. `val` lists a word, its right option, and the number of rows.
fn teams(name: &str, val: &[(&str, &str, usize)]) -> PathBuf {
    let dir = workdir(name);
    wording(&dir, "schema.json", "banana");
    let write = |split: &str, rows: &[(&str, &str, usize)]| {
        let mut text = String::new();
        for (word, gold, n) in rows {
            for i in 0..*n {
                let (id, state) = (format!("{split}_{word}_{i}"), format!("{word} {split} {i}"));
                let row = json!({"id": id, "text": state, "ground_truth": {"team": gold}});
                text += &format!("{row}\n");
            }
        }
        std::fs::write(dir.join(format!("splits/{split}.jsonl")), text).unwrap();
    };
    write("val", val);
    for split in ["train", "cal", "test"] {
        write(split, &[("apple", "north", 4), ("banana", "south", 4)]);
    }
    dir
}

/// The schema of [`teams`] in `file`, with other words for `south`.
fn wording(dir: &Path, file: &str, south: &str) {
    let options = json!({"north": "apple", "south": south});
    let team = json!({"type": "choice", "instructions": "Which team?", "criteria": options});
    std::fs::write(dir.join(file), json!({"team": team}).to_string()).unwrap();
}

/// What `-c` takes for a fine-tune that says it trained on the rows of `split`.
fn trained_on(dir: &Path, name: &str, split: &str) -> String {
    use lemmata::engine::dataset::{TrainedInputsFilter, read_dataset_items};
    let art = dir.join(name);
    std::fs::create_dir_all(&art).unwrap();
    let manifest = json!({"manifest_version": "lemmata-ft-2026.1", "run_id": name,
        "status": "completed", "base_model": {"checkpoint_slug": "eurobert"},
        "method": {"mode": "lora", "r": 16}});
    std::fs::write(art.join("training_manifest.json"), manifest.to_string()).unwrap();
    std::fs::write(art.join("adapter_config.json"), r#"{"peft_type": "LORA"}"#).unwrap();
    weights(&art, "{}");
    let questions = lemmata::load_questions_from_file(&dir.join("schema.json")).unwrap();
    let rows = dir.join(format!("splits/{split}.jsonl"));
    let rows = read_dataset_items(&rows, &questions).unwrap();
    let filter = TrainedInputsFilter::from_items(&rows);
    filter
        .write_to_file(&art.join("trained_inputs.sha256.bin"))
        .unwrap();
    format!("eurobert+{name}")
}

/// Adapter weights with this header and no tensor.
fn weights(art: &Path, header: &str) {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.as_bytes());
    std::fs::write(art.join("adapter_model.safetensors"), bytes).unwrap();
}

/// A `uv` that trains nothing and leaves the adapter and manifest that train.py leaves, after it
/// copied the bundle's val rows to `bin/val.<n>`. The manifest counts the seconds in `bin/wall`, or
/// 1. While `bin/fails` is there, the adapter is missing.
#[cfg(unix)]
fn fake_uv(dir: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let bin = dir.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let script = r#"#!/bin/sh
cd "$LEMMATA_STARTED_IN" || exit 1
here=$(dirname "$0"); bundle=$4; art="$(dirname "$bundle")/artifacts"
echo "$bundle" >> "$here/calls"
cp "$bundle/data/val.jsonl" "$here/val.$(wc -l < "$here/calls" | tr -d ' ')"
echo '{"manifest_version": "lemmata-ft-2026.1", "run_id": "fake", "status": "completed",
 "base_model": {"checkpoint_slug": "eurobert"}, "method": {"mode": "lora", "r": 16},
 "environment": {"gpu_name": "fake", "wall_time_secs": '"$(cat "$here/wall" 2>/dev/null || echo 1)"'}}' > "$art/training_manifest.json"
[ -e "$here/fails" ] && exit 0
printf '\002\000\000\000\000\000\000\000{}' > "$art/adapter_model.safetensors"
echo '{"peft_type": "LORA"}' > "$art/adapter_config.json"
"#;
    std::fs::write(bin.join("uv"), script).unwrap();
    std::fs::set_permissions(bin.join("uv"), std::fs::Permissions::from_mode(0o755)).unwrap();
}

fn eurobert(id: &str) -> Value {
    json!({"id": id, "finetune": {"checkpoint": "eurobert", "max_len": 128}})
}

// Objectives and constraints ---------------------------------------------------------------------

/// The plan's objective orders the board and picks the champion, and a run that breaks a
/// constraint is never the champion.
#[test]
fn the_objective_ranks_the_runs_and_a_constraint_rules_runs_out() {
    let dir = workdir("objective");
    let zero_shot = json!([{"name": "baselines", "candidates": [
        eval("en", "english"), eval("de", "deberta-v3"), eval("mu", "multilingual")]}]);
    plan(&dir, json!({"objective": "nll"}), zero_shot.clone());
    ok(&run(&dir, &["climb", "run"]));
    let nll = |r: &Value| r["metrics"]["nll"].as_f64().unwrap();
    let records = ledger(&dir);
    assert_eq!(records.len(), 3);
    for r in &records {
        // Measured by the evaluation engine: every metric that applies to these questions.
        for metric in ["weighted_f1", "score_mae", "pr_auc", "roc_auc", "aurc"] {
            assert!(r["metrics"][metric].is_number(), "{metric}: {r}");
        }
        assert!(
            r["metrics"]["micro_f1"].is_null(),
            "no multi-label question: {r}"
        );
    }
    let board = |args: &[&str]| -> Vec<String> {
        let args = [&["climb", "board", "--format", "json"], args].concat();
        let rows = stdout_json(&run(&dir, &args));
        let rows = rows.as_array().unwrap().iter();
        rows.map(|r| id(r).to_string()).collect()
    };
    let mut by_nll = records.clone();
    by_nll.sort_by(|a, b| nll(a).total_cmp(&nll(b)));
    let by_nll: Vec<String> = by_nll.iter().map(|r| id(r).to_string()).collect();
    assert_eq!(board(&[]), by_nll, "the lowest NLL first");
    assert_eq!(board(&["--sort", "accuracy"]).len(), 3);

    // Every run breaks this bound, so there is no champion to finalize.
    let extra = json!({"objective": "nll", "constraints": ["p95_ms<=0", "ece <= 1"]});
    plan(&dir, extra, zero_shot.clone());
    let finalize = ["climb", "finalize", "--test", "splits/test.jsonl"];
    refused(&run(&dir, &finalize), &["p95_ms<=0"]);
    assert_eq!(ledger(&dir).len(), 3);

    for (extra, says) in [
        (json!({"objective": "f1"}), "macro_f1"),
        (json!({"constraints": ["ece<0.1"]}), "p95_ms<=45"),
        (json!({"constraints": ["speed<=1"]}), "speed"),
        // Nothing here is multi-label, so no run would have a value to rank.
        (json!({"objective": "micro_f1"}), "multi-label"),
    ] {
        plan(&dir, extra, zero_shot.clone());
        refused(&run(&dir, &["climb", "run", "--resume"]), &[says]);
    }
    // A plan may carry notes. A misspelt field is a climb without its bound, so it is named.
    plan(&dir, json!({"constraint": ["ece<=0.1"]}), zero_shot.clone());
    let out = ok(&run(&dir, &["climb", "run", "--resume"]));
    assert!(out.contains("ignores them: constraint."), "{out}");

    ok(&run(
        &dir,
        &[
            "climb",
            "init",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "--candidate",
            "english",
            "--out",
            "new.json",
            "--objective",
            "macro_f1",
            "--constraint",
            "p95_ms<=45,ece<=0.04",
        ],
    ));
    let new: Value = serde_json::from_slice(&std::fs::read(dir.join("new.json")).unwrap()).unwrap();
    assert_eq!(new["objective"], "macro_f1");
    assert_eq!(new["constraints"], json!(["p95_ms<=45", "ece<=0.04"]));
}

// Each run's own schema and answers --------------------------------------------------------------

/// `diff` compares two runs from what they answered: it needs neither their models nor the plan's
/// schema as it is now.
#[test]
fn a_run_keeps_its_schema_and_its_answers() {
    let dir = workdir("own_schema");
    let stages = json!([{"name": "baselines", "candidates": [
        eval("en", "english"), eval("de", "deberta-v3")]}]);
    plan(&dir, json!({}), stages);
    ok(&run(&dir, &["climb", "run"]));
    let records = ledger(&dir);
    let schema = lemmata::load_questions_from_file(&dir.join("schema.json")).unwrap();
    for r in &records {
        let sha = r["schema_sha256"].as_str().unwrap();
        assert_eq!(
            r["schema_path"],
            format!("runs/climb/schemas/{}.json", &sha[..12])
        );
        let kept = dir.join(r["schema_path"].as_str().unwrap());
        let kept = lemmata::load_questions_from_file(&kept).unwrap();
        assert_eq!(json!(kept), json!(schema));
        let kept = lines(&answers(&dir, id(r), r));
        assert_eq!(kept.len(), 1 + 12, "a header and 12 items");
    }
    let (a, b) = (id(&records[0]), id(&records[1]));
    let diff = ["climb", "diff", a, b, "--format", "json"];
    let before = stdout_json(&run(&dir, &diff));
    let accuracy = &before["diff"]["primary"]["accuracy"];
    assert_eq!(
        accuracy["base"].as_f64().map(|v| (v * 36.0).round() / 36.0),
        records[0]["metrics"]["accuracy"]
            .as_f64()
            .map(|v| (v * 36.0).round() / 36.0)
    );

    // The models are gone, and the schema was reworded since.
    let text = std::fs::read_to_string(dir.join("runs/ledger.jsonl")).unwrap();
    let gone = text.replace(
        "\"model_spec\":\"mock:english\"",
        "\"model_spec\":\"mock:models/gone\"",
    );
    let gone = gone.replace(
        "\"model_spec\":\"mock:deberta-v3\"",
        "\"model_spec\":\"mock:models/gone2\"",
    );
    assert_ne!(text, gone);
    std::fs::write(dir.join("runs/ledger.jsonl"), gone).unwrap();
    let mut reworded = json!(schema);
    reworded["department"]["instructions"] = json!("Which team?");
    std::fs::write(dir.join("schema.json"), reworded.to_string()).unwrap();
    let after = stdout_json(&run(&dir, &diff));
    assert_eq!(after["diff"]["primary"], before["diff"]["primary"]);

    // An answer that was edited does not pass for the run's own.
    let kept = dir.join(records[0]["schema_path"].as_str().unwrap());
    std::fs::write(&kept, reworded.to_string()).unwrap();
    refused(&run(&dir, &diff), &["changed"]);

    // Without its schema, a run has no rank, and climb names the file.
    std::fs::remove_file(&kept).unwrap();
    let out = run(&dir, &["climb", "board", "--slice-by", "department"]);
    refused(&out, &["Cannot read the schema", "are not ranked"]);
}

/// Kept answers count only for the schema and the rows that they are about, in the rows' order.
/// Else the model answers again.
#[test]
fn kept_answers_to_something_else_are_not_used() {
    let dir = workdir("other_answers");
    let stages = json!([{"name": "b", "candidates": [
        eval("en", "english"), eval("de", "deberta-v3")]}]);
    plan(&dir, json!({}), stages);
    ok(&run(&dir, &["climb", "run"]));
    let records = ledger(&dir);
    let (a, b) = (id(&records[0]), id(&records[1]));
    let diff = || {
        let args = ["climb", "diff", a, b, "--format", "json"];
        stdout_json(&run(&dir, &args))["diff"]["primary"].clone()
    };
    let before = diff();
    let file = answers(&dir, a, &records[0]);
    let kept = lines(&file);
    let kept: Vec<Value> = kept
        .iter()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    for wrong in ["schema_sha256", "items_sha256", "ids"] {
        let mut now = kept.clone();
        if wrong == "ids" {
            now[1..].rotate_left(1);
        } else {
            // Each item gets the answers of the next one, so that a use of them shows.
            now[0][wrong] = json!("0".repeat(64));
            for row in 1..kept.len() {
                now[row]["answers"] = kept[1 + row % (kept.len() - 1)]["answers"].clone();
            }
        }
        let text: String = now.iter().map(|l| format!("{l}\n")).collect();
        std::fs::write(&file, text).unwrap();
        assert_eq!(diff(), before, "{wrong}");
    }
}

/// `diff` compares two runs on the rows that they were scored on, or not at all.
#[test]
fn runs_on_an_older_val_split_are_not_compared_on_the_new_one() {
    let dir = workdir("older_val");
    let stages = json!([{"name": "b", "candidates": [
        eval("en", "english"), eval("de", "deberta-v3")]}]);
    plan(&dir, json!({}), stages);
    ok(&run(&dir, &["climb", "run"]));
    let old = ledger(&dir);
    let file = answers(&dir, id(&old[0]), &old[0]);
    let before = lines(&file);
    let val = lines(&dir.join("splits/val.jsonl"));
    std::fs::write(dir.join("splits/val.jsonl"), val[1..].join("\n")).unwrap();
    let diff = |a: &Value, b: &Value| run(&dir, &["climb", "diff", id(a), id(b)]);
    refused(&diff(&old[0], &old[1]), &["was scored on other rows"]);
    ok(&run(&dir, &["climb", "run"]));
    let new = &ledger(&dir)[2..];
    ok(&diff(&new[0], &new[1]));
    refused(&diff(&old[0], &new[1]), &["was scored on other rows"]);
    assert_eq!(lines(&file), before);
}

/// Another `climb run` in the same directory would score each candidate again.
#[test]
fn a_second_climb_run_at_the_same_time_is_refused() {
    let dir = workdir("two_climbs");
    let stages = json!([{"name": "b", "candidates": [eval("en", "english")]}]);
    plan(&dir, json!({}), stages);
    std::fs::create_dir_all(dir.join("runs/climb")).unwrap();
    let other = std::fs::File::create(dir.join("runs/climb/.lock")).unwrap();
    other.lock().unwrap();
    let out = run(&dir, &["climb", "run"]);
    refused(&out, &["Another `lemmata climb run` works in runs/climb"]);
    assert!(ledger(&dir).is_empty());
    drop(other);
    ok(&run(&dir, &["climb", "run"]));
}

/// New weights at the path of an `eval` candidate are another model: a trial of its own, and the
/// score of the old one ships nothing.
#[test]
fn new_weights_at_an_eval_path_are_scored_again() {
    let dir = workdir("new_weights");
    let tuned = trained_on(&dir, "tuned", "train");
    let stages = json!([{"name": "b", "candidates": [
        eval("en", "english"), eval("tuned", &tuned)]}]);
    plan(&dir, json!({}), stages);
    ok(&run(&dir, &["climb", "run"]));
    // The best run by far.
    let mut records = ledger(&dir);
    records[1]["metrics"]["accuracy"] = json!(1.0);
    let text: String = records.iter().map(|r| format!("{r}\n")).collect();
    std::fs::write(dir.join("runs/ledger.jsonl"), text).unwrap();
    let old = id(&records[1]).to_string();
    let out = ok(&run(&dir, &["climb", "run", "--resume"]));
    assert!(closing(&out).contains(&old), "{out}");

    weights(&dir.join("tuned"), r#"{"__metadata__": {"version": "2"}}"#);
    let out = ok(&run(&dir, &["climb", "run", "--resume"]));
    assert!(!closing(&out).contains(&old), "{out}");
    let records = ledger(&dir);
    assert_eq!(records.len(), 3, "{out}");
    assert_eq!(records[2]["config"]["candidate"]["id"], "tuned");
    assert_eq!(records[2]["search_trials_count"], 3);
    ok(&run(&dir, &["climb", "run", "--resume"]));
    assert_eq!(ledger(&dir).len(), 3, "it is scored once");
    let test = "splits/test.jsonl";
    let finalize = ["climb", "finalize", "--test", test, "--run", &old];
    refused(&run(&dir, &finalize), &["changed since"]);

    // So are other weights of the members of an ensemble file.
    let fit = "ensemble --fit-weights splits/cal.jsonl -c english,multilingual -s schema.json \
               --export-ensemble both.json --no-ledger";
    ok(&run(&dir, &fit.split_whitespace().collect::<Vec<_>>()));
    let stages = json!([{"name": "b", "candidates": [eval("both", "both.json")]}]);
    plan(&dir, json!({"ledger": "runs/both.jsonl"}), stages);
    let runs = |weights: [f64; 2]| {
        let mut both: Value =
            serde_json::from_slice(&std::fs::read(dir.join("both.json")).unwrap()).unwrap();
        both["weights"] = json!(weights);
        std::fs::write(dir.join("both.json"), both.to_string()).unwrap();
        ok(&run(&dir, &["climb", "run", "--resume"]));
        lines(&dir.join("runs/both.jsonl")).len()
    };
    assert_eq!([runs([0.9, 0.1]), runs([0.9, 0.1])], [1, 1]);
    assert_eq!([runs([0.1, 0.9]), runs([0.1, 0.9])], [2, 2]);
}

/// New weights of a stock checkpoint make other models of it and of its fine-tunes. The record of a
/// download, which `lemmata models download` adds, does not, nor does a machine without them.
#[test]
fn a_run_belongs_to_the_weights_of_its_base() {
    use candle_core::{Device, Tensor};
    let dir = workdir("base_weights");
    let tuned = trained_on(&dir, "tuned", "train");
    let stages = json!([{"name": "b", "candidates": [
        eval("base", "eurobert"), eval("tuned", &tuned)]}]);
    plan(&dir, json!({}), stages);
    let base = dir.join("models/eurobert");
    std::fs::create_dir_all(&base).unwrap();
    std::fs::write(base.join("config.json"), "{}").unwrap();
    let (weights, record) = (
        base.join("model.safetensors"),
        base.join("lemmata_source.json"),
    );
    // All of these weights have one header, as a model and its retrained successor do.
    let runs = |value: f32, recorded: bool| {
        let tensor = Tensor::new(&[value], &Device::Cpu).unwrap();
        tensor.save_safetensors("x", &weights).unwrap();
        let _ = std::fs::remove_file(&record);
        if recorded {
            let sha = lemmata::engine::file_sha256_hex(&weights).unwrap();
            let source = json!({"schema_version": 1, "repo_id": "EuroBERT/EuroBERT-210m",
                "revision": "c".repeat(40), "downloaded_at_utc": "",
                "files": {"model.safetensors": sha}});
            std::fs::write(&record, source.to_string()).unwrap();
        }
        ok(&run(&dir, &["climb", "run", "--resume"]));
        ledger(&dir).len()
    };
    assert_eq!(runs(1.0, false), 2);
    assert_eq!(runs(1.0, true), 2, "the same weights");
    let champion = || {
        let args = "climb board --slice-by length --format json";
        let board = stdout_json(&run(&dir, &Vec::from_iter(args.split(' '))));
        board["champion_slices"]["run_id"].clone()
    };
    let here = champion();
    std::fs::remove_file(&weights).unwrap();
    assert_eq!(champion(), here);
    ok(&run(&dir, &["climb", "run", "--resume"]));
    assert_eq!(ledger(&dir).len(), 2, "not known to be others");
    assert_eq!(runs(2.0, true), 4, "both are other models now");
    assert_eq!(runs(2.0, false), 4, "and scored once");
}

/// What `-c` takes for a fine-tune on the rows of train that serves sets of labels.
fn trained_for_sets(dir: &Path) -> String {
    let tuned = trained_on(dir, "tuned", "train");
    let manifest = dir.join("tuned/training_manifest.json");
    let mut trained: Value = serde_json::from_slice(&std::fs::read(&manifest).unwrap()).unwrap();
    trained["hyperparameters"] = json!({"multi_label": true});
    std::fs::write(&manifest, trained.to_string()).unwrap();
    tuned
}

/// Where at least half of the gold labels are sets, a stock model is asked for sets too. Asked for
/// one label, it would lose to a fine-tune that serves sets by the form of its answers. Here both
/// answer the same. Where fewer are sets, one label is right more often.
#[test]
fn a_stock_model_is_asked_for_sets_when_the_gold_labels_are_sets() {
    // How many of 30 rows have one label, and how many the fine-tune and the stock model get right.
    // Without a row of one label in cal, a fit for one label has nothing to fit on.
    let cases = [
        (0, [30, 30]),
        (2, [28, 28]),
        (14, [16, 16]),
        (15, [15, 15]),
        (16, [14, 16]),
        (28, [2, 28]),
    ];
    for (single, right) in cases {
        let sets = single <= 15;
        let dir = teams(&format!("label_sets_{single}"), &[]);
        for split in ["train", "val", "cal", "test"] {
            let mut text = String::new();
            for i in 0..30 {
                let (id, state) = (format!("{split}_{i}"), format!("apple {split} {i}"));
                // Asked for a set, the mock serves both.
                let gold = match i < single {
                    true => json!("north"),
                    false => json!(["north", "south"]),
                };
                let row = json!({"id": id, "text": state, "ground_truth": {"team": gold}});
                text += &format!("{row}\n");
            }
            std::fs::write(dir.join(format!("splits/{split}.jsonl")), text).unwrap();
        }
        let tuned = trained_for_sets(&dir);

        let candidates = [eval("tuned", &tuned), eval("stock", "eurobert")];
        let stages = json!([{"name": "b", "candidates": candidates}]);
        plan(&dir, json!({}), stages.clone());
        let out = ok(&run(&dir, &["climb", "run"]));
        assert_eq!(out.contains("stock model is asked for sets"), sets, "{out}");
        assert!(
            !sets || closing(&out).contains("statistically tied"),
            "{out}"
        );
        // A report has 4 decimals.
        let is_right = |accuracy: &Value, right: i32| {
            (accuracy.as_f64().unwrap() - f64::from(right) / 30.0).abs() < 1e-4
        };
        let scored = |ledger: &str, line: usize, right: i32| {
            let r: Value = serde_json::from_str(&lines(&dir.join(ledger))[line]).unwrap();
            assert!(is_right(&r["metrics"]["accuracy"], right), "{r}");
        };
        scored("runs/ledger.jsonl", 0, right[0]);
        scored("runs/ledger.jsonl", 1, right[1]);
        let runs = ledger(&dir);
        let [run_id, stock] = [id(&runs[0]), id(&runs[1])];
        let diff = ["climb", "diff", stock, run_id, "--format", "json"];
        let test = "climb finalize --force --test splits/test.jsonl --format json";
        let mut finalize: Vec<&str> = test.split(' ').collect();
        finalize.extend(["--run", run_id, "--baseline", stock]);
        let compare =
            "compare --paired --base eurobert -f splits/val.jsonl -s schema.json --json -k";
        let mut compare: Vec<&str> = compare.split(' ').collect();
        compare.push(&tuned);
        let is_as_ranked = |args: &[&str], of: &str| {
            let report = stdout_json(&run(&dir, args));
            let accuracy = report.pointer(of).unwrap();
            assert!(
                is_right(&accuracy["base"], right[1]),
                "{args:?}: {accuracy}"
            );
            assert!(
                is_right(&accuracy["candidate"], right[0]),
                "{args:?}: {accuracy}"
            );
        };
        is_as_ranked(&diff, "/diff/primary/accuracy");
        is_as_ranked(&finalize, "/primary/accuracy");
        is_as_ranked(&compare, "/primary/accuracy");

        if !sets {
            // An answer of one label has a micro-F1 only on the rows of sets. So a plan that uses it
            // asks for sets, and scores the stock model again. The first run keeps its form.
            let bound = json!({"constraints": ["micro_f1>=0.1"], "ledger": "runs/bound.jsonl"});
            plan(&dir, bound, stages.clone());
            ok(&run(&dir, &["climb", "run"]));
            scored("runs/bound.jsonl", 1, right[0]);
            plan(&dir, json!({"objective": "micro_f1"}), stages);
            let out = ok(&run(&dir, &["climb", "run", "--resume"]));
            assert!(closing(&out).contains("statistically tied"), "{out}");
            let runs = ledger(&dir);
            let runs: Vec<&Value> = runs.iter().filter(|r| r["kind"] == "climb").collect();
            assert_eq!(runs.len(), 3, "{runs:?}");
            assert!(
                is_right(&runs[2]["metrics"]["accuracy"], right[0]),
                "{}",
                runs[2]
            );
            is_as_ranked(&finalize, "/primary/accuracy");
        }

        // An ensemble file cannot ask a model for sets. A fine-tune for one label serves one.
        let one_label = trained_on(&dir, "one_label", "train");
        let candidates = [eval("stock", "eurobert"), eval("one", &one_label)];
        let stages = json!([{"name": "b", "candidates": candidates},
            {"name": "e", "ensemble_top_k": 2}]);
        plan(&dir, json!({"ledger": "runs/stock.jsonl"}), stages);
        let out = ok(&run(&dir, &["climb", "run"]));
        assert_eq!(out.contains("no ensemble to pool"), sets, "{out}");
        scored("runs/stock.jsonl", 1, single);

        let init = "climb init --split-dir splits --schema schema.json --out new.json --candidate";
        let mut init: Vec<&str> = init.split(' ').collect();
        init.push("english");
        ok(&run(&dir, &init));
        let new: Value =
            serde_json::from_slice(&std::fs::read(dir.join("new.json")).unwrap()).unwrap();
        let tuned = &new["stages"][1]["candidates"][0]["finetune"];
        assert_eq!(tuned["multi_label"], true, "{new}");
    }
}

/// Where nearly every gold label is one label, a stock model is asked for one, by each command, and
/// also against a fine-tune that serves sets. Asked for sets, it would be wrong on all those rows.
#[test]
fn an_odd_gold_label_does_not_change_how_a_stock_model_is_asked() {
    for odd in [0, 1] {
        let dir = teams(&format!("odd_label_{odd}"), &[]);
        // In test they are more than 1 in 20. The climb asks as it did on val.
        let odd_in_test = 2 * odd;
        for (split, odd) in [
            ("train", odd),
            ("val", odd),
            ("cal", odd),
            ("test", odd_in_test),
        ] {
            let mut text = String::new();
            for i in 0..30 {
                let (id, state) = (format!("{split}_{i}"), format!("apple {split} {i}"));
                let gold = if i < odd { json!([]) } else { json!("north") };
                let row = json!({"id": id, "text": state, "ground_truth": {"team": gold}});
                text += &format!("{row}\n");
            }
            std::fs::write(dir.join(format!("splits/{split}.jsonl")), text).unwrap();
        }
        let tuned = trained_for_sets(&dir);
        let candidates = [eval("tuned", &tuned), eval("stock", "eurobert")];
        plan(
            &dir,
            json!({}),
            json!([{"name": "b", "candidates": candidates}]),
        );
        ok(&run(&dir, &["climb", "run"]));
        let runs = ledger(&dir);
        let is_right = |accuracy: &Value, odd: i32| {
            // A report has 4 decimals.
            (accuracy.as_f64().unwrap() - f64::from(30 - odd) / 30.0).abs() < 1e-4
        };
        assert!(
            is_right(&runs[1]["metrics"]["accuracy"], odd),
            "{}",
            runs[1]
        );

        let compare =
            "compare --paired --base eurobert -f splits/val.jsonl -s schema.json --json -k";
        let mut compare: Vec<&str> = compare.split(' ').collect();
        compare.push(&tuned);
        let finalize = "climb finalize --test splits/test.jsonl --format json --run";
        let mut finalize: Vec<&str> = finalize.split(' ').collect();
        finalize.extend([id(&runs[0]), "--baseline", id(&runs[1])]);
        for (args, odd) in [(compare, odd), (finalize, odd_in_test)] {
            let report = stdout_json(&run(&dir, &args));
            let accuracy = &report["primary"]["accuracy"];
            assert!(is_right(&accuracy["base"], odd), "{args:?}: {accuracy}");
        }

        let init = "climb init --split-dir splits --schema schema.json --out new.json --candidate";
        let mut init: Vec<&str> = init.split(' ').collect();
        init.push("english");
        ok(&run(&dir, &init));
        let new = std::fs::read_to_string(dir.join("new.json")).unwrap();
        assert!(
            new.contains("finetune") && !new.contains("multi_label"),
            "{new}"
        );
    }
}

/// A run is judged on test with the `--max-len` that it was ranked with.
#[test]
fn finalize_reads_as_much_of_each_text_as_the_climb_did() {
    let dir = workdir("finalize_max_len");
    let stages = json!([{"name": "b", "candidates": [
        eval("en", "english"), eval("mu", "multilingual")]}]);
    plan(&dir, json!({}), stages);
    ok(&run(&dir, &["--max-len", "64", "climb", "run"]));
    ok(&run(&dir, &["climb", "run", "--resume"]));
    let records = ledger(&dir);
    assert_eq!(records.len(), 4);
    let finalize = |run_id: &str, baseline: &str| {
        let args = "climb finalize --force --test splits/test.jsonl";
        let mut args: Vec<&str> = args.split_whitespace().collect();
        args.extend(["--run", run_id, "--baseline", baseline]);
        run(&dir, &args)
    };
    let out = ok(&finalize(id(&records[0]), id(&records[1])));
    assert!(out.contains("was scored with --max-len 64"), "{out}");
    let out = ok(&finalize(id(&records[2]), id(&records[3])));
    assert!(!out.contains("--max-len"), "{out}");
    let read = |r: &Value| r["config"]["scored_with"]["max_len"].clone();
    let finals: Vec<Value> = of_kind(&dir, "climb_final").iter().map(read).collect();
    assert_eq!(json!(finals), json!([64, null]));
    let mixed = finalize(id(&records[0]), id(&records[3]));
    refused(&mixed, &["--max-len 64", "no --max-len", "--baseline"]);
}

/// A plan that cannot do what it looks like says so before anything runs.
#[test]
fn a_plan_that_makes_no_sense_says_so() {
    let dir = workdir("no_sense");
    let en = eval("en", "english");
    let refine = |k: usize| {
        let refine = json!({"name": "r", "top_k_from_previous": k, "vary": {"rank": [8]}});
        json!([{"name": "b", "candidates": [en]}, refine])
    };
    for (stages, says) in [
        (json!([]), "runs nothing"),
        (json!([{"name": "b"}]), "runs nothing"),
        (refine(0), "top_k_from_previous must be 1 or more"),
    ] {
        plan(&dir, json!({}), stages);
        refused(&run(&dir, &["climb", "run"]), &[says]);
    }
    let twice = json!([{"name": "b", "candidates": [en, eval("again", "english")]}]);
    plan(&dir, json!({}), twice);
    let out = ok(&run(&dir, &["climb", "run"]));
    assert!(out.contains("again and en are one model"), "{out}");

    let val = dir.join("splits/val.jsonl");
    for (text, says) in [
        ("", "no rows"),
        ("{\"id\": \"a\", \"text\": \"b\"}\n", "has a label"),
    ] {
        std::fs::write(&val, text).unwrap();
        refused(&run(&dir, &["climb", "run"]), &[says]);
    }
}

/// Answers to other questions cannot be ranked against this plan's.
#[test]
fn a_run_that_answered_other_questions_is_not_ranked() {
    let dir = workdir("other_questions");
    let stages = json!([{"name": "baselines", "candidates": [eval("en", "english")]}]);
    plan(&dir, json!({}), stages.clone());
    ok(&run(&dir, &["climb", "run"]));
    let all = json!(lemmata::load_questions_from_file(&dir.join("schema.json")).unwrap());
    let mut fewer = all.clone();
    fewer.as_object_mut().unwrap().remove("urgency");
    std::fs::write(dir.join("schema.json"), fewer.to_string()).unwrap();
    let out = ok(&run(&dir, &["climb", "run"]));
    assert!(out.contains("the first champion"), "{out}");
    let records = ledger(&dir);
    assert_eq!(records.len(), 2);
    let ids = [id(&records[0]), id(&records[1])];
    refused(&run(&dir, &["climb", "diff", ids[0], ids[1]]), &["urgency"]);

    // Nor does it count among the models that the held-out rows judged.
    let stages = json!([{"name": "b", "candidates": [
        eval("en", "english"), eval("mu", "multilingual")]}]);
    let held_out = json!({"confirm_fraction": 0.5, "ledger": "runs/held_out.jsonl"});
    plan(&dir, held_out, stages);
    for questions in [all, fewer] {
        std::fs::write(dir.join("schema.json"), questions.to_string()).unwrap();
        let out = ok(&run(&dir, &["climb", "run"]));
        assert!(closing(&out).contains("for 2 trials"), "{out}");
    }
}

/// A run that an older lemmata scored without the plan's objective has no rank, and climb says so.
#[test]
fn a_run_without_the_objective_is_named() {
    let dir = workdir("no_objective");
    let stages = json!([{"name": "baselines", "candidates": [eval("en", "english")]}]);
    plan(&dir, json!({"objective": "aurc"}), stages);
    ok(&run(&dir, &["climb", "run"]));
    let resume = || ok(&run(&dir, &["climb", "run", "--resume"]));
    assert!(!resume().contains("is not ranked"));
    let mut old = ledger(&dir).remove(0);
    old["metrics"].as_object_mut().unwrap().remove("aurc");
    std::fs::write(dir.join("runs/ledger.jsonl"), format!("{old}\n")).unwrap();
    let out = resume();
    assert!(out.contains("has no aurc, so it is not ranked"), "{out}");
}

// Seeds ------------------------------------------------------------------------------------------

/// A stage's `seeds` train each recipe once per seed, and the board shows the recipe once.
#[cfg(unix)]
#[test]
fn seeds_train_a_recipe_once_each_and_rank_it_by_their_mean() {
    let dir = workdir("seeds");
    fake_uv(&dir);
    let stages = json!([
        {"name": "baselines", "candidates": [eval("en", "english")]},
        {"name": "backbones", "candidates": [eurobert("eu")], "seeds": [42, 137, 2026]},
        {"name": "recipe", "top_k_from_previous": 1, "vary": {"rank": [8]}}]);
    plan(&dir, json!({}), stages);
    ok(&run(&dir, &["climb", "run"]));
    let tuned = of_kind(&dir, "finetune");
    // 3 seeds, then the one recipe refined from them, not one for each seed.
    assert_eq!(tuned.len(), 4, "{tuned:?}");
    let seeds: Vec<&Value> = tuned.iter().map(|r| &r["config"]["seed"]).collect();
    assert_eq!(json!(seeds), json!([42, 137, 2026, null]));
    let manifest = |r: &Value| -> Value {
        let path = dir
            .join("runs/climb")
            .join(id(r))
            .join("bundle/bundle_manifest.json");
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    };
    for (r, seed) in tuned.iter().zip([42, 137, 2026]) {
        assert_eq!(manifest(r)["hyperparameters"]["seed"], seed);
        assert_eq!(r["config"]["recipe"], tuned[0]["config"]["recipe"]);
    }
    assert_eq!(manifest(&tuned[3])["method"]["r"], 8);

    let board = stdout_json(&run(&dir, &["climb", "board", "--format", "json"]));
    let rows: Vec<&Value> = board.as_array().unwrap().iter().collect();
    assert_eq!(
        rows.len(),
        3,
        "the baseline, the seeded recipe, and its refinement: {board}"
    );
    let folded = rows.iter().find(|r| r["seeds"].is_object()).unwrap();
    assert_eq!(folded["seeds"]["run_ids"].as_array().unwrap().len(), 3);
    assert_eq!(folded["seeds"]["metrics"]["accuracy"]["std"], 0.0);
    let table = ok(&run(&dir, &["climb", "board"]));
    assert!(table.contains("3 seeds") && table.contains('±'), "{table}");
    // Nothing trains twice.
    ok(&run(&dir, &["climb", "run", "--resume"]));
    assert_eq!(lines(&dir.join("bin/calls")).len(), 4);
}

#[cfg(unix)]
#[test]
fn multi_seed_stage_feeds_learning_curve_json_flags_and_plan_next_and_warns_on_empty_stage() {
    let dir = workdir("seeds_lc");
    fake_uv(&dir);
    let custom_plan = dir.join("custom_climb.json");
    let stages = json!([
        {"name": "baselines", "candidates": [eval("en", "english")]},
        {"name": "seeded_ft", "candidates": [eurobert("eu")], "seeds": [1, 2]},
        {"name": "learning_curve", "top_k_from_previous": 1, "learning_curve": [10.0, 30.0, 100.0]}
    ]);
    // Write custom_climb.json directly (not climb.json) so we also verify `--plan` on Next: lines.
    plan(&dir, json!({}), stages);
    std::fs::rename(dir.join("climb.json"), &custom_plan).unwrap();

    // 1. Run with `--smoke-test` AND `--plan custom_climb.json`:
    //    Multi-seed stage feeds `learning_curve` (2 new rows: 10% and 30%, since 100% equals parent),
    //    NOT silently skipped!
    let out = ok(&run(
        &dir,
        &[
            "climb",
            "run",
            "--plan",
            custom_plan.to_str().unwrap(),
            "--smoke-test",
        ],
    ));
    let tuned = of_kind(&dir, "finetune");
    assert_eq!(
        tuned.len(),
        4,
        "expected 2 seeds + 2 learning_curve points (10%, 30%), got {}:\n{tuned:?}",
        tuned.len()
    );
    assert!(
        tuned
            .iter()
            .any(|r| r["config"]["learning_curve_pct"] == json!(10.0))
            && tuned
                .iter()
                .any(|r| r["config"]["learning_curve_pct"] == json!(30.0)),
        "learning_curve stage after multi-seed stage was skipped: {tuned:?}"
    );
    // Next: lines preserve `--plan <custom_plan>` on both `climb board` and `climb finalize`.
    assert!(
        out.contains("lemmata climb board")
            && out.contains("lemmata climb finalize")
            && out.matches("--plan ").count() >= 2,
        "climb run Next: lines must include --plan for custom plan path:\n{out}"
    );

    // 2. Non-smoke-test run verifies `mock:` prefix in ledger + `--json` on board and finalize.
    let dir2 = workdir("seeds_lc_real");
    fake_uv(&dir2);
    let stages2 = json!([
        {"name": "baselines", "candidates": [eval("en", "english"), eval("deb", "deberta-v3")]},
        {"name": "seeded_ft", "candidates": [eurobert("eu")], "seeds": [1, 2]},
        {"name": "learning_curve", "top_k_from_previous": 1, "learning_curve": [10.0, 30.0, 100.0]}
    ]);
    plan(&dir2, json!({}), stages2);
    ok(&run(&dir2, &["climb", "run"]));
    let recs = ledger(&dir2);
    for r in &recs {
        assert!(
            r["model_spec"]
                .as_str()
                .is_some_and(|m| m.starts_with("mock:")),
            "mock backend climb must preserve mock: prefix in model_spec: {r}"
        );
        assert!(
            r["config"]["scored_with"]["model"]
                .as_str()
                .is_some_and(|m| m.starts_with("mock:")),
            "mock backend climb must preserve mock: prefix in scored_with.model: {r}"
        );
    }

    // `--json` works on both `climb board` and `climb finalize`.
    let board_out = run(&dir2, &["climb", "board", "--json"]);
    assert!(board_out.status.success(), "{}", text(&board_out));
    let board_json = stdout_json(&board_out);
    assert!(
        board_json.as_array().is_some_and(|a| !a.is_empty()),
        "climb board --json must return JSON array: {board_json}"
    );
    let test_path = dir2.join("splits/test.jsonl");
    let fin_out = run(
        &dir2,
        &[
            "climb",
            "finalize",
            "--test",
            test_path.to_str().unwrap(),
            "--json",
        ],
    );
    assert!(fin_out.status.success(), "{}", text(&fin_out));
    let fin_json = stdout_json(&fin_out);
    assert!(
        fin_json["verdict"].is_string() && fin_json["search_trials_count"].is_u64(),
        "climb finalize --json must return finalized report JSON: {fin_json}"
    );

    // 3. Stage resolving to 0 candidates emits a `!` warning to stderr instead of silently skipping.
    let dir3 = workdir("empty_stage_warn");
    let stages3 = json!([
        {"name": "baselines", "candidates": [eval("en", "english")]},
        {"name": "orphan_lc", "top_k_from_previous": 1, "learning_curve": [10.0, 30.0, 100.0]}
    ]);
    plan(&dir3, json!({}), stages3);
    let out3 = run(&dir3, &["climb", "run"]);
    assert!(out3.status.success());
    let stderr3 = String::from_utf8_lossy(&out3.stderr);
    assert!(
        stderr3.contains("Stage 'orphan_lc' resolved to 0 candidates"),
        "expected `!` warning on stderr for 0-candidate stage, got:\n{stderr3}"
    );
}

// The champion of many ---------------------------------------------------------------------------

const SEVEN: [&str; 7] = [
    "english",
    "multilingual",
    "typed-decisions",
    "modernbert-zeroshot",
    "deberta-v3",
    "modernbert-nli",
    "eurobert",
];

/// Without rows held out, the best of many runs is partly lucky: the climb counts its trials,
/// corrects for them, and says so.
#[test]
fn a_climb_of_many_trials_counts_them_and_warns() {
    let dir = workdir("trials");
    let candidates: Vec<Value> = SEVEN
        .iter()
        .map(|s| eval(&s.replace('-', "_"), s))
        .collect();
    plan(
        &dir,
        json!({}),
        json!([{"name": "baselines", "candidates": candidates[..5]}]),
    );
    let out = ok(&run(&dir, &["climb", "run"]));
    assert!(
        !out.contains("confirm_fraction"),
        "5 trials do not warn: {out}"
    );
    plan(
        &dir,
        json!({}),
        json!([{"name": "baselines", "candidates": candidates}]),
    );
    let out = ok(&run(&dir, &["climb", "run", "--resume"]));
    assert!(
        out.contains("7 runs") && out.contains("confirm_fraction"),
        "{out}"
    );
    let counts: Vec<Value> = ledger(&dir)
        .iter()
        .map(|r| r["search_trials_count"].clone())
        .collect();
    assert_eq!(json!(counts), json!([1, 2, 3, 4, 5, 6, 7]));
    // With 12 items and 7 trials, no difference is significant.
    assert!(
        out.contains("statistically tied") && !out.contains("significant win"),
        "{out}"
    );
    assert!(out.contains("11 units are too few for a win"), "{out}");
}

/// The best of 4 runs has 4 chances to look better than the stock model, so its p-value counts 4
/// times.
#[test]
fn a_win_is_corrected_for_the_number_of_trials() {
    let val = [("apple", "north", 42), ("cherry", "south", 6)];
    let dir = teams("multiplicity", &val);
    let mut candidates = vec![eval("en", "english")];
    let mut climb = |south: &[&str]| {
        for words in south {
            let id = words.replace(' ', "_");
            let file = format!("{id}.json");
            wording(&dir, &file, words);
            candidates.push(json!({"id": id, "eval": "english", "schema": file}));
        }
        let stages = json!([{"name": "b", "candidates": candidates}]);
        plan(&dir, json!({}), stages);
        let out = ok(&run(&dir, &["climb", "run", "--resume"]));
        closing(&out).to_string()
    };
    // Only these words get the 6 cherries right: p = 1/64 before the correction.
    let last = climb(&["banana cherry"]);
    let win = "significant win, p = 0.031 for 2 trials";
    assert!(last.contains(win), "{last}");
    let last = climb(&["banana lemon", "banana mango"]);
    assert!(last.contains("banana_cherry"), "{last}");
    let tied = "statistically tied, p = 0.062 for 4 trials";
    assert!(last.contains(tied), "{last}");
}

/// Each round of a climb puts its leaders before the same held-out rows, so every model that they
/// judged is a trial there, not only the leaders of now.
#[test]
fn the_held_out_rows_count_every_model_that_they_judged() {
    let fruits = ["cherry", "lemon", "mango", "olive", "peach"];
    let mut val = fruits.map(|f| (f, "south", 8)).to_vec();
    val.push(("apple", "north", 20));
    let dir = teams("looks", &val);
    let mut candidates = vec![eval("en", "english")];
    let climb = |candidates: &[Value], extra: &Value| {
        let stages = json!([{"name": "b", "candidates": candidates}]);
        plan(&dir, extra.clone(), stages);
        ok(&run(&dir, &["climb", "run", "--resume"]))
    };
    let held_out = json!({"confirm_fraction": 0.3});
    let mut out = String::new();
    for n in 1..=fruits.len() {
        // Better than all before it.
        let file = format!("w{n}.json");
        wording(&dir, &file, &fruits[..n].join(" "));
        candidates.push(json!({"id": format!("w{n}"), "eval": "english", "schema": file}));
        out = climb(&candidates, &held_out);
    }
    assert_eq!(of_kind(&dir, "climb_confirm").len(), 6);
    assert!(closing(&out).contains("for 6 trials"), "{out}");
    assert!(out.contains("ranked and trained none of them"), "{out}");
    // A climb that ranks on all of val sees them too.
    climb(&candidates, &json!({}));
    let out = climb(&candidates, &held_out);
    assert!(!out.contains("none of them"), "{out}");
    assert!(out.contains("may not be new"), "{out}");
}

/// Another `confirm_fraction` holds out rows that ranked runs before. They are not new, and each of
/// those runs counts as a look at them.
#[test]
fn another_confirm_fraction_does_not_make_rows_new() {
    let dir = teams(
        "another_cut",
        &[("apple", "north", 40), ("banana", "south", 20)],
    );
    let mut candidates = vec![eval("en", "english")];
    for (id, south) in [("w1", "cherry"), ("w2", "mango"), ("w3", "olive")] {
        let file = format!("{id}.json");
        wording(&dir, &file, south);
        candidates.push(json!({"id": id, "eval": "english", "schema": file}));
    }
    let climb = |fraction: f64| {
        let stages = json!([{"name": "b", "candidates": candidates}]);
        plan(&dir, json!({"confirm_fraction": fraction}), stages);
        ok(&run(&dir, &["climb", "run", "--resume"]))
    };
    let out = climb(0.3);
    assert!(out.contains("ranked and trained none of them"), "{out}");
    assert!(closing(&out).contains("for 3 trials"), "{out}");
    let out = climb(0.6);
    assert!(!out.contains("none of them"), "{out}");
    assert!(out.contains("may not be new"), "{out}");
    // The 4 that were ranked before, and the 3 leaders of now.
    assert!(closing(&out).contains("for 7 trials"), "{out}");
}

/// A stock model that breaks a constraint is on the held-out rows to compare with. It never ships,
/// also when it is the best there.
#[test]
fn a_stock_model_that_breaks_a_bound_is_not_the_champion() {
    let dir = teams(
        "held_out_bound",
        &[("apple", "north", 8), ("banana", "south", 8)],
    );
    let tuned = trained_on(&dir, "tuned", "train");
    let stages = json!([{"name": "b", "candidates": [
        eval("stock", "english"), eval("tuned", &tuned)]}]);
    plan(&dir, json!({"confirm_fraction": 0.5}), stages.clone());
    ok(&run(&dir, &["climb", "run"]));
    let mut records = ledger(&dir);
    assert_eq!(records.len(), 4, "both ranked, and both judged");
    for r in &mut records {
        let stock = r["model_spec"] == "mock:english";
        let (accuracy, p95) = if stock { (1.0, 1000.0) } else { (0.5, 10.0) };
        r["metrics"]["accuracy"] = json!(accuracy);
        r["metrics"]["p95_ms"] = json!(p95);
    }
    let text: String = records.iter().map(|r| format!("{r}\n")).collect();
    std::fs::write(dir.join("runs/ledger.jsonl"), text).unwrap();
    let bound = json!({"confirm_fraction": 0.5, "constraints": ["p95_ms<=45"]});
    plan(&dir, bound, stages);
    let out = ok(&run(&dir, &["climb", "run", "--resume"]));
    assert!(closing(&out).starts_with("✓ tuned_"), "{out}");
    let listed = out.lines().find(|l| l.contains("it ranked with 100.0%"));
    assert!(listed.unwrap().contains("breaks p95_ms<=45"), "{out}");
    assert_eq!(ledger(&dir).len(), 4);
}

/// The rows of a leakage group are alike, so all of them rank, or none does.
#[test]
fn whole_groups_are_held_out() {
    let dir = teams("groups", &[("apple", "north", 40)]);
    let val = dir.join("splits/val.jsonl");
    let mut text = String::new();
    for (i, line) in lines(&val).iter().enumerate() {
        let mut row: Value = serde_json::from_str(line).unwrap();
        row["metadata"] = json!({"leakage_group_id": format!("pair {}", i / 2)});
        text += &format!("{row}\n");
    }
    std::fs::write(&val, text).unwrap();
    let stages = json!([{"name": "b", "candidates": [eval("en", "english")]}]);
    plan(&dir, json!({"confirm_fraction": 0.5}), stages);
    ok(&run(&dir, &["climb", "run"]));
    let splits = std::fs::read_dir(dir.join("runs/climb/splits")).unwrap();
    let parts = splits.last().unwrap().unwrap().path();
    let groups = |name: &str| -> Vec<Value> {
        let rows = lines(&parts.join(name));
        let row = |l: &String| serde_json::from_str::<Value>(l).unwrap();
        let group = |l| row(l)["metadata"]["leakage_group_id"].clone();
        rows.iter().map(group).collect()
    };
    let (ranking, held_out) = (groups("val.jsonl"), groups("val_confirm.jsonl"));
    assert_eq!((ranking.len(), held_out.len()), (20, 20));
    assert!(!ranking.iter().any(|g| held_out.contains(g)), "{ranking:?}");
}

/// A model that trained on rows of val is refused, as by `eval`. With `--allow-leakage`, its record
/// and the verdict say so.
#[test]
fn a_model_that_trained_on_the_rows_that_judge_it_is_refused() {
    let dir = workdir("leaky_eval");
    let leaky = trained_on(&dir, "leaky", "val");
    let stages = json!([{"name": "b", "candidates": [
        eval("en", "english"), eval("leaky", &leaky)]}]);
    for extra in [json!({}), json!({"confirm_fraction": 0.5})] {
        plan(&dir, extra, stages.clone());
        let out = run(&dir, &["climb", "run"]);
        refused(&out, &["Refusing to evaluate", "--allow-leakage"]);
    }
    assert_eq!(of_kind(&dir, "climb").len(), 2, "only `en`");
    let args = ["climb", "run", "--resume", "--allow-leakage"];
    let out = ok(&run(&dir, &args));
    assert!(out.contains("LEAKAGE OVERRIDDEN"), "{out}");
    assert!(!out.contains("trained none of them"), "{out}");
    let leaky = of_kind(&dir, "climb").pop().unwrap();
    let why = &leaky["config"]["leakage_overridden"];
    for split in ["val", "val_confirm"] {
        assert!(why[split].is_array(), "{split}: {leaky}");
    }
}

/// Rows that judge the fine-tunes must not be in their training data. That shows before one is
/// trained.
#[cfg(unix)]
#[test]
fn a_climb_does_not_train_on_the_rows_that_judge_it() {
    let dir = workdir("leaky_train");
    fake_uv(&dir);
    let split = |name: &str| dir.join(format!("splits/{name}.jsonl"));
    let mut train = lines(&split("train"));
    train.push(lines(&split("val"))[3].clone());
    std::fs::write(split("train"), train.join("\n")).unwrap();
    let stages = json!([{"name": "b", "candidates": [eurobert("eu")]}]);
    plan(&dir, json!({}), stages);
    let out = run(&dir, &["climb", "run"]);
    refused(&out, &["1 rows of", "trains on", "--allow-leakage"]);
    assert!(!dir.join("bin/calls").exists(), "it was trained");
    ok(&run(&dir, &["climb", "run", "--allow-leakage"]));
    let tuned = of_kind(&dir, "finetune").remove(0);
    assert!(tuned["config"]["leakage_overridden"]["val"].is_array());

    // A row that is twice in val: train.py would pick its checkpoint on one, and the other would
    // judge it.
    let dir = workdir("twice_in_val");
    fake_uv(&dir);
    let val = dir.join("splits/val.jsonl");
    let mut rows = lines(&val);
    for i in 0..rows.len() {
        let mut twin: Value = serde_json::from_str(&rows[i]).unwrap();
        twin["id"] = json!(format!("twin_{i}"));
        twin["metadata"] = json!({"leakage_group_id": format!("twin {i}")});
        rows.push(twin.to_string());
    }
    std::fs::write(&val, rows.join("\n")).unwrap();
    let stages = json!([{"name": "b", "candidates": [eurobert("eu")]}]);
    plan(&dir, json!({"confirm_fraction": 0.5}), stages);
    let out = run(&dir, &["climb", "run"]);
    refused(&out, &["val_confirm.jsonl are also in", "trains on"]);
    assert!(!dir.join("bin/calls").exists(), "it was trained");
}

/// `confirm_fraction` keeps rows of val out of the ranking and out of training, and judges only
/// the leaders on them.
#[cfg(unix)]
#[test]
fn the_confirmation_rows_train_nothing_and_judge_only_the_leaders() {
    let dir = workdir("confirm");
    fake_uv(&dir);
    let mut candidates: Vec<Value> = SEVEN
        .iter()
        .map(|s| eval(&s.replace('-', "_"), s))
        .collect();
    candidates.push(eurobert("eu"));
    let stages = json!([{"name": "all", "candidates": candidates}]);
    plan(&dir, json!({"confirm_fraction": 0.5}), stages.clone());
    let out = ok(&run(&dir, &["climb", "run"]));
    assert!(!out.contains("Set \"confirm_fraction\""), "{out}");

    let ids_of = |rows: Vec<String>| -> Vec<String> {
        let row = |l: &String| serde_json::from_str::<Value>(l).unwrap();
        rows.iter()
            .map(|l| row(l)["id"].as_str().unwrap().to_string())
            .collect()
    };
    let val = ids_of(lines(&dir.join("splits/val.jsonl")));
    let trained = ids_of(lines(&dir.join("bin/val.1")));
    let held: Vec<&String> = val.iter().filter(|i| !trained.contains(i)).collect();
    // 11 groups: 5 or 6 are held out, whole.
    assert!((5..=7).contains(&held.len()), "{held:?}");
    assert_eq!(
        trained.contains(&val[0]),
        trained.contains(&val[1]),
        "a group stays together"
    );

    let ranked = ledger(&dir);
    let runs: Vec<&Value> = ranked.iter().filter(|r| r["split_eval"] == "val").collect();
    assert_eq!(runs.len(), 8);
    let select = lemmata::engine::file_sha256_hex(&dir.join("splits/val.jsonl")).unwrap();
    assert!(
        runs.iter().all(|r| r["split_sha256"] != select),
        "ranked on the rest of val only"
    );
    let confirmed = of_kind(&dir, "climb_confirm");
    // The 3 leaders, and the best stock model when it is not one of them.
    assert!((3..=4).contains(&confirmed.len()), "{confirmed:?}");
    for r in &confirmed {
        assert_eq!(r["split_eval"], "val_confirm");
        assert_eq!(r["search_trials_count"], 8);
        let kept = lines(&answers(&dir, r["parent_run_id"].as_str().unwrap(), r));
        assert_eq!(kept.len(), 1 + held.len());
    }
    // Another run confirms nothing again, and the champion is the best on the held-out rows.
    ok(&run(&dir, &["climb", "run", "--resume"]));
    assert_eq!(of_kind(&dir, "climb_confirm").len(), confirmed.len());
    ok(&run(
        &dir,
        &["climb", "finalize", "--test", "splits/test.jsonl"],
    ));
    let fin = &of_kind(&dir, "climb_final")[0];
    let accuracy = |r: &Value| r["metrics"]["accuracy"].as_f64().unwrap();
    let best = confirmed.iter().map(accuracy).fold(0.0, f64::max);
    let of = |run: &Value| {
        confirmed
            .iter()
            .find(|r| r["parent_run_id"] == *run)
            .unwrap()
    };
    assert_eq!(accuracy(of(&fin["parent_run_id"])), best);
    assert_eq!(fin["search_trials_count"], 8);

    // Too little to hold out, and a fraction that leaves nothing.
    for (fraction, says) in [(0.01, "confirm_fraction"), (1.0, "between 0 and 1")] {
        plan(&dir, json!({"confirm_fraction": fraction}), stages.clone());
        refused(&run(&dir, &["climb", "run", "--resume"]), &[says]);
    }
}

/// An ensemble whose weights were fitted on val, or on a file that holds its rows, would be judged
/// on what it was tuned to. With `confirm_fraction`, val is two files that no one fits on.
#[test]
fn an_ensemble_fitted_on_val_is_no_candidate() {
    let dir = workdir("val_ensemble");
    let fit = "ensemble --fit-weights splits/val.jsonl -c english,multilingual -s schema.json \
               --export-ensemble val_ensemble.json --no-ledger";
    ok(&run(&dir, &fit.split_whitespace().collect::<Vec<_>>()));
    let stages = json!([{"name": "b", "candidates": [eval("e", "val_ensemble.json")]}]);
    for extra in [json!({}), json!({"confirm_fraction": 0.5})] {
        plan(&dir, extra, stages.clone());
        refused(&run(&dir, &["climb", "run"]), &["leaked data"]);
        assert!(ledger(&dir).is_empty(), "it was scored");
    }
    // The test split is worse: the plan itself is refused.
    let fit = fit.replace("splits/val.jsonl", "splits/test.jsonl");
    ok(&run(&dir, &fit.split_whitespace().collect::<Vec<_>>()));
    let out = run(&dir, &["climb", "board", "--slice-by", "language"]);
    refused(&out, &["tuned on the test split"]);
}

/// `ensemble --fit-weights` records the log loss on the rows that the weights were fitted on. No
/// honest run can match it, so it has no rank.
#[test]
fn a_fit_on_its_own_rows_has_no_rank() {
    let dir = workdir("in_sample");
    let fit = "ensemble --fit-weights splits/val.jsonl -c english,multilingual -s schema.json \
               --export-ensemble val_ensemble.json";
    ok(&run(&dir, &fit.split_whitespace().collect::<Vec<_>>()));
    // Below any other: a rank by its value would put it first.
    let text = std::fs::read_to_string(dir.join("runs/ledger.jsonl")).unwrap();
    let mut fitted: Value = serde_json::from_str(text.trim()).unwrap();
    fitted["metrics"]["nll"] = json!(0.0001);
    std::fs::write(dir.join("runs/ledger.jsonl"), format!("{fitted}\n")).unwrap();
    plan(
        &dir,
        json!({"objective": "nll"}),
        json!([{"name": "b", "candidates": [eval("en", "english")]}]),
    );
    ok(&run(&dir, &["climb", "run"]));
    let kinds = |args: &[&str]| -> Vec<Value> {
        let args = [&["climb", "board", "--format", "json"][..], args].concat();
        let rows = stdout_json(&run(&dir, &args));
        let rows = rows.as_array().unwrap().iter();
        rows.map(|r| r["kind"].clone()).collect()
    };
    assert_eq!(kinds(&["--sort", "nll"]), ["climb", "ensemble"]);
    assert_eq!(kinds(&["--pareto"]), ["climb"]);
    let table = ok(&run(&dir, &["climb", "board"]));
    assert!(table.contains("in-sample"), "{table}");
}

/// The test score of the best of many says how many there were, in every format.
#[test]
fn finalize_says_how_many_runs_were_compared() {
    let dir = workdir("finalize_count");
    plan(
        &dir,
        json!({}),
        json!([{"name": "b", "candidates": [eval("en", "english"), eval("de", "deberta-v3"), eval("mu", "multilingual")]}]),
    );
    ok(&run(&dir, &["climb", "run"]));
    let finalize = |format: &str| {
        let args = [
            "climb",
            "finalize",
            "--force",
            "--format",
            format,
            "--test",
            "splits/test.jsonl",
        ];
        run(&dir, &args)
    };
    for format in ["table", "md"] {
        let out = ok(&finalize(format));
        assert!(
            out.contains("3 runs were compared on val"),
            "{format}: {out}"
        );
    }
    assert_eq!(stdout_json(&finalize("json"))["search_trials_count"], 3);
    assert_eq!(of_kind(&dir, "climb_final")[0]["search_trials_count"], 3);
}

/// The test rows in another file are the same test split, and it is spent.
#[test]
fn another_file_with_the_same_test_rows_is_not_a_new_test() {
    let dir = workdir("same_test");
    let candidates = [eval("en", "english"), eval("mu", "multilingual")];
    let stages = json!([{"name": "b", "candidates": candidates}]);
    plan(&dir, json!({}), stages);
    ok(&run(&dir, &["climb", "run"]));
    let finalize = || {
        let args = ["climb", "finalize", "--test", "splits/test.jsonl"];
        run(&dir, &args)
    };
    ok(&finalize());
    let test = dir.join("splits/test.jsonl");
    let mut rows = lines(&test);
    let write = |rows: &[String]| std::fs::write(&test, rows.join("\n") + "\n\n").unwrap();
    write(&rows);
    refused(&finalize(), &["already scored", "--force"]);
    rows.reverse();
    write(&rows);
    refused(&finalize(), &["already scored"]);
    assert_eq!(of_kind(&dir, "climb_final").len(), 1);
}

/// Neither side of `finalize` may have trained on the test rows.
#[test]
fn finalize_refuses_a_baseline_that_trained_on_the_test_split() {
    let dir = workdir("leaky_baseline");
    let leaky = trained_on(&dir, "leaky", "test");
    let stages = json!([{"name": "b", "candidates": [
        eval("en", "english"), eval("leaky", &leaky)]}]);
    plan(&dir, json!({}), stages);
    ok(&run(&dir, &["climb", "run"]));
    let records = ledger(&dir);
    let (en, leaky) = (id(&records[0]), id(&records[1]));
    for (run_id, baseline) in [(en, leaky), (leaky, en)] {
        let args = "climb finalize --test splits/test.jsonl";
        let mut args: Vec<&str> = args.split_whitespace().collect();
        args.extend(["--run", run_id, "--baseline", baseline]);
        refused(&run(&dir, &args), &["train/test data leakage"]);
    }
    assert!(of_kind(&dir, "climb_final").is_empty());
}

/// An edited plan has new runs, and what the old ones cost still counts.
#[cfg(unix)]
#[test]
fn an_edited_plan_spends_from_the_same_budget() {
    let dir = teams(
        "one_budget",
        &[("apple", "north", 4), ("banana", "south", 4)],
    );
    fake_uv(&dir);
    // One hour: 0.805 USD.
    std::fs::write(dir.join("bin/wall"), "3600").unwrap();
    let stages = json!([{"name": "b", "candidates": [eurobert("eu")]}]);
    plan(&dir, json!({}), stages);
    let climb = || ok(&run(&dir, &["climb", "run", "--budget-usd", "1.5"]));
    climb();
    wording(&dir, "schema.json", "banana or cherry");
    let out = climb();
    assert!(out.contains("would pass --budget-usd 1.5"), "{out}");
    assert_eq!(of_kind(&dir, "finetune").len(), 1);
}

/// Every GPU second is billed once, also when an attempt failed behind a checkpoint or a finished
/// training, and when a killed climb left no record of its attempt.
#[cfg(unix)]
#[test]
fn a_resumed_fine_tune_is_billed_for_new_seconds_only() {
    let dir = workdir("resume_bill");
    fake_uv(&dir);
    let stages = json!([{"name": "ft", "candidates": [eurobert("eu")]}]);
    plan(&dir, json!({}), stages);
    let wall = |secs: &str| std::fs::write(dir.join("bin/wall"), secs).unwrap();
    // In the ledger: one failed attempt, by climb's clock, which is longer than a millisecond.
    let failed_attempt = || {
        let _ = std::fs::remove_dir_all(dir.join("runs"));
        std::fs::write(dir.join("bin/fails"), "").unwrap();
        wall("0.001");
        refused(&run(&dir, &["climb", "run"]), &["adapter"]);
        std::fs::remove_file(dir.join("bin/fails")).unwrap();
        let failed = of_kind(&dir, "climb_failed").remove(0);
        assert!(
            failed["training"]["wall_secs"].as_f64().unwrap() > 0.001,
            "{failed}"
        );
        dir.join("runs/climb")
            .join(failed["parent_run_id"].as_str().unwrap())
    };
    let resumed = || {
        ok(&run(&dir, &["climb", "run", "--resume"]));
        let done = of_kind(&dir, "finetune").remove(0);
        done["training"]["wall_secs"].as_f64().unwrap()
    };
    let checkpoint = |run: &Path, secs: f64| {
        // It stopped in training: no finished run is there.
        std::fs::remove_file(run.join("artifacts/training_manifest.json")).unwrap();
        let last = run.join("checkpoints/last");
        std::fs::create_dir_all(&last).unwrap();
        std::fs::write(last.join("trainer_state.pt"), "").unwrap();
        let about = json!({"run_id": "fake", "step": 1, "total_steps": 2, "wall_time_secs": secs});
        std::fs::write(last.join("checkpoint.json"), about.to_string()).unwrap();
    };

    // Trained, and it failed after that: train.py has nothing left to do.
    failed_attempt();
    assert_eq!(resumed(), 0.0);

    // Failed behind a checkpoint: its seconds are in the failed attempt's record.
    let run_dir = failed_attempt();
    checkpoint(&run_dir, 0.001);
    wall("5");
    assert!((resumed() - 4.999).abs() < 1e-9, "{}", resumed());

    // Killed with climb itself behind a checkpoint: no record, so none of the seconds is billed.
    let run_dir = failed_attempt();
    checkpoint(&run_dir, 4.0);
    std::fs::remove_file(dir.join("runs/ledger.jsonl")).unwrap();
    wall("5");
    assert_eq!(resumed(), 5.0);
}

/// A run that is killed while it saves the decision cache leaves a temporary file, which stayed for
/// ever. A file that another run is writing now, under its lock, is left alone.
#[test]
fn the_cache_drops_the_temporary_files_of_killed_runs() {
    let dir = workdir("cache_tmp");
    let cache = dir.join("cache");
    std::fs::create_dir_all(&cache).unwrap();
    let file = |digit: &str, rest: &str| cache.join(format!("{}.json{rest}", digit.repeat(64)));
    let (killed, old, live) = (
        file("a", ".12-34.tmp"),
        file("b", ".tmp"),
        file("c", ".56-78.tmp"),
    );
    let note = cache.join("notes.tmp");
    let lock = std::fs::File::create(file("c", ".lock")).unwrap();
    lock.lock().unwrap();
    let classify = [
        "classify",
        "splits/cal.jsonl",
        "-s",
        "schema.json",
        "--cache",
    ];
    for command in [&classify[..], &["cache", "clear"]] {
        for f in [&killed, &old, &live, &note] {
            std::fs::write(f, "{").unwrap();
        }
        ok(&run(&dir, command));
        let left = [&killed, &old, &live, &note].map(|f| f.exists());
        assert_eq!(left, [false, false, true, true], "{command:?}");
    }
    drop(lock);
    let out = ok(&run(&dir, &["cache", "clear"]));
    assert!(!live.exists() && out.contains("Deleted 1 "), "{out}");
}

// Other words for the same questions ---------------------------------------------------------------

/// The schema in `dir`, but each department has the description of the next one.
fn mixed_up(dir: &Path) -> Value {
    let schema = std::fs::read(dir.join("schema.json")).unwrap();
    let mut schema: Value = serde_json::from_slice(&schema).unwrap();
    let options = schema["department"]["criteria"].as_object_mut().unwrap();
    let mut texts: Vec<Value> = options.values().cloned().collect();
    texts.rotate_left(1);
    let options = options.values_mut().zip(texts);
    options.for_each(|(option, text)| *option = text);
    schema
}

/// `run_paired` asks a model in its own words when it has some, and refuses options that it would
/// read at another position.
#[test]
fn an_experiment_asks_each_model_in_its_own_words() {
    use lemmata::engine::{
        ExperimentParticipant, LayaClassifier, PairedExperimentConfig, PairedExperimentRunner,
    };
    use lemmata::model::native::{Backend, set_backend};

    set_backend(Backend::Mock);
    let dir = workdir("own_words");
    let questions = lemmata::load_questions_from_file(&dir.join("schema.json")).unwrap();
    let val = dir.join("splits/val.jsonl");
    let items = lemmata::engine::dataset::read_dataset_items(&val, &questions).unwrap();
    let model = || LayaClassifier::with_checkpoint(lemmata::model::Checkpoint::English);
    let experiment = |words: Value| {
        let own = ExperimentParticipant::new("own", model());
        PairedExperimentRunner::run_paired(
            &PairedExperimentConfig {
                bootstrap_samples: 0,
                permutations: 0,
                ..PairedExperimentConfig::default()
            },
            &ExperimentParticipant::new("base", model()),
            &own.with_questions(serde_json::from_value(words).unwrap()),
            &items,
            None,
            &questions,
            None,
            None,
        )
    };
    let nll = |words: Value| experiment(words).unwrap().primary.nll.unwrap().delta;
    let schema = json!(questions);
    assert_eq!(nll(schema.clone()), 0.0);
    assert!(nll(mixed_up(&dir)) > 0.0);

    let mut order = schema;
    let options = order["department"]["criteria"].as_object_mut().unwrap();
    let billing = options.shift_remove("billing").unwrap();
    options.insert("billing".into(), billing);
    let e = experiment(order).err().unwrap().to_string();
    assert!(e.contains("`department`") && e.contains("order"), "{e}");
}

/// Each file in a stage's `schemas` runs the stage's models again, on other words for the same
/// questions. A run answers, trains with, and records its own, and an ensemble pools one wording.
#[cfg(unix)]
#[test]
fn a_stage_tries_other_words_for_the_questions() {
    let dir = workdir("wording");
    fake_uv(&dir);
    let schema: Value =
        serde_json::from_slice(&std::fs::read(dir.join("schema.json")).unwrap()).unwrap();
    let reworded = |words: &str| {
        let mut schema = schema.clone();
        schema["department"]["instructions"] = json!(words);
        std::fs::write(dir.join("short.json"), schema.to_string()).unwrap();
    };
    reworded("Who handles this?");
    let stages = json!([{"name": "words", "schemas": ["short.json"], "ensemble_top_k": 2,
        "candidates": [eval("en", "english"), eval("mu", "multilingual"), eurobert("eb")]}]);
    plan(&dir, json!({}), stages.clone());
    ok(&run(&dir, &["climb", "run"]));

    let asked = |r: &Value| -> String {
        let path = dir.join(r["schema_path"].as_str().unwrap());
        let own: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        own["department"]["instructions"]
            .as_str()
            .unwrap()
            .to_string()
    };
    let records = ledger(&dir);
    let (ensemble, singles) = records.split_last().unwrap();
    assert_eq!(singles.len(), 6, "each of the 3 models, in both wordings");
    for r in singles {
        let short = r["config"]["candidate"]["schema"] == "short.json";
        assert_eq!(id(r).contains("_schema-short_"), short, "{r}");
        assert_eq!(asked(r) == "Who handles this?", short, "{r}");
        if r["kind"] == "finetune" {
            let bundle = dir.join(format!("runs/climb/{}/bundle/schema.json", id(r)));
            let trained = std::fs::read_to_string(bundle).unwrap();
            assert_eq!(trained.contains("Who handles this?"), short);
        }
    }
    assert_eq!(ensemble["search_trials_count"], 7);
    let members = ensemble["config"]["ensemble_of"].as_array().unwrap();
    for member in members {
        let one = singles.iter().find(|r| r["run_id"] == *member).unwrap();
        assert_eq!(one["schema_sha256"], ensemble["schema_sha256"]);
    }
    // Two wordings are compared on what each one answered.
    let (a, b) = (id(&singles[0]), id(&singles[1]));
    ok(&run(&dir, &["climb", "diff", a, b]));

    // Other words in the file are other runs. Those with the plan's schema stay.
    reworded("Which team?");
    ok(&run(&dir, &["climb", "run", "--resume"]));
    let new = &ledger(&dir)[records.len()..];
    let new: Vec<&Value> = new
        .iter()
        .filter(|r| r["config"]["candidate"].is_object())
        .collect();
    assert_eq!(new.len(), 3);
    assert!(new.iter().all(|r| asked(r) == "Which team?"));

    // A schema that asks something else is refused before anything runs.
    let before = ledger(&dir).len();
    let mut other = schema.clone();
    other["department"]["criteria"]
        .as_object_mut()
        .unwrap()
        .shift_remove("account");
    let mut order = schema.clone();
    let labels = order["department"]["criteria"].as_object_mut().unwrap();
    let billing = labels.shift_remove("billing").unwrap();
    labels.insert("billing".into(), billing);
    for (schema, says) in [
        (&other, "`department` must have the type and the options"),
        (&order, "in the same order"),
        (&schema, "Leave it out"),
    ] {
        std::fs::write(dir.join("short.json"), schema.to_string()).unwrap();
        let out = run(&dir, &["climb", "run", "--resume"]);
        refused(&out, &["short.json", says]);
    }
    assert_eq!(ledger(&dir).len(), before);
}

/// `climb finalize` asks each model in the words that it was ranked with.
#[test]
fn finalize_asks_each_model_in_its_own_words() {
    let dir = workdir("finalize_words");
    std::fs::write(dir.join("mixed.json"), mixed_up(&dir).to_string()).unwrap();
    plan(
        &dir,
        json!({}),
        json!([{"name": "w", "candidates": [eval("en", "english")], "schemas": ["mixed.json"]}]),
    );
    ok(&run(&dir, &["climb", "run"]));
    let records = ledger(&dir);
    let args = [
        "climb",
        "finalize",
        "--format",
        "json",
        "--test",
        "splits/test.jsonl",
        "--run",
        id(&records[0]),
        "--baseline",
        id(&records[1]),
    ];
    // One model on both sides: only the words differ.
    let report = stdout_json(&run(&dir, &args));
    let nll = &report["primary"]["nll"];
    assert!(nll["base"].as_f64() > nll["candidate"].as_f64(), "{nll}");
}

// Rented machines --------------------------------------------------------------------------------

/// Climbs in this process, on a provider whose machines train nothing.
#[cfg(unix)]
mod rented {
    use std::cell::RefCell;
    use std::collections::{BTreeMap, VecDeque};
    use std::rc::Rc;
    use std::time::{Duration, UNIX_EPOCH};

    use anyhow::Result;
    use lemmata::cli::RemoteArgs;
    use lemmata::engine::climb::{self, ClimbOutcome, Prune, Remote, RunOptions};
    use lemmata::provider::{
        ActiveInstance, BudgetLedger, ComputeProvider, DispatchOpts, GcReport, JobHandle,
        JobHardwareSpec, JobState, JobTelemetryUpdate, PackMode, RemoteJobSpec, Reservation,
    };

    use super::*;

    /// A plan's paths are relative, so the test `name` runs again in a process of its own, in a
    /// working directory made for it. `true` is that process.
    fn in_own_directory(name: &str) -> bool {
        printed(name).is_none()
    }

    /// The same, with what that process prints. `None` is that process.
    fn printed(name: &str) -> Option<String> {
        if std::env::var_os("LEMMATA_TEST_CHILD").is_some() {
            return None;
        }
        let dir = workdir(name);
        let out = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &format!("rented::{name}"), "--nocapture"])
            .env("LEMMATA_TEST_CHILD", "1")
            .env("LEMMATA_BACKEND", "mock")
            .env("LEMMATA_CACHE_DIR", dir.join("cache"))
            .env("PATH", path(&dir))
            .current_dir(&dir)
            .output()
            .unwrap();
        assert!(ok(&out).contains("1 passed"), "{}", text(&out));
        Some(text(&out))
    }

    /// What a job says at one poll: its state, the reason, and its events.
    type Step = (JobState, Option<&'static str>, Vec<Value>);

    #[derive(Default)]
    struct World {
        /// What the next launches of a candidate say, poll by poll. Then, and without any, a job
        /// completes.
        plays: BTreeMap<&'static str, VecDeque<Vec<Step>>>,
        /// Each job by its id: what it still says, and how it ended.
        jobs: BTreeMap<String, (VecDeque<Step>, Option<Step>)>,
        /// The candidate of each launch, and the job that it goes on from, if any.
        launched: Vec<(String, Vec<String>)>,
        /// The most jobs that ran at the same time.
        most: usize,
        /// Whether the account refuses to stop a machine.
        cannot_stop: bool,
    }

    /// A machine costs 1 USD, and up to 4 before that is known.
    struct Fake {
        world: Rc<RefCell<World>>,
        budget: BudgetLedger,
    }

    impl ComputeProvider for Fake {
        fn name(&self) -> &'static str {
            "fake"
        }
        fn estimate_hourly_usd(&self, _: &JobHardwareSpec) -> Result<f64> {
            Ok(1.0)
        }
        fn submit(&self, jobs: &[RemoteJobSpec], opts: &DispatchOpts) -> Result<Vec<JobHandle>> {
            let mut w = self.world.borrow_mut();
            let first = w.launched.len();
            let launch = format!("launch-{first}");
            let ids: Vec<String> = (0..jobs.len())
                .map(|i| format!("job-{}", first + i))
                .collect();
            let names: Vec<&String> = jobs.iter().map(|j| &j.name).collect();
            // As the ledger's file has it, so that a new optional field changes nothing here.
            let held = serde_json::from_value(json!({
                "id": launch, "scope": opts.budget_scope, "region": "", "job_ids": ids,
                "names": names, "instance_type": "a machine", "reserved_usd": 4.0,
                "hourly_usd": 1.0, "max_secs": 4 * 3600, "created_at": 0, "state": "reserved",
            }))?;
            self.budget.reserve(held, opts.budget_usd)?;
            let mut handles = Vec::new();
            for (job, id) in jobs.iter().zip(&ids) {
                assert!(job.bundle_tar.exists());
                let plays = w.plays.iter_mut();
                let play = plays.filter(|(cand, _)| job.name.starts_with(*cand));
                let play = play.last().and_then(|(_, plays)| plays.pop_front());
                w.jobs
                    .insert(id.clone(), (play.unwrap_or_default().into(), None));
                let cand = job.name.rsplit_once('_').unwrap().0;
                let from = Vec::from_iter(job.resume_from.clone());
                w.launched.push((cand.to_string(), from));
                handles.push(JobHandle {
                    name: job.name.clone(),
                    job_id: id.clone(),
                    launch_id: launch.clone(),
                    instance_id: launch.clone(),
                    instance_type: "a machine".into(),
                    spot: false,
                    hourly_usd: 1.0,
                    jobs_on_instance: jobs.len(),
                    launched_at: UNIX_EPOCH.elapsed()?.as_secs(),
                    max_secs: 4 * 3600,
                });
            }
            Ok(handles)
        }
        fn poll_events(&self, handles: &[JobHandle]) -> Result<Vec<JobTelemetryUpdate>> {
            let mut w = self.world.borrow_mut();
            w.most = w.most.max(handles.len());
            let update = |h: &JobHandle| {
                let (steps, end) = w.jobs.get_mut(&h.job_id).unwrap();
                let step = end.clone().or_else(|| steps.pop_front());
                let step = step.unwrap_or((JobState::Completed, None, vec![]));
                if step.0.is_final() {
                    *end = Some((step.0, step.1, vec![]));
                }
                JobTelemetryUpdate {
                    name: h.name.clone(),
                    job_id: h.job_id.clone(),
                    state: step.0,
                    reason: step.1.map(String::from),
                    exit_code: None,
                    events: step.2.iter().map(Value::to_string).collect(),
                    heartbeat_age_secs: None,
                    uptime_secs: 3600,
                    hourly_usd: 1.0,
                    cost_usd: 1.0,
                }
            };
            Ok(handles.iter().map(update).collect())
        }
        fn fetch_artifacts(&self, _: &JobHandle, out: &Path) -> Result<()> {
            let art = out.join("artifacts");
            std::fs::create_dir_all(&art)?;
            let manifest = json!({"manifest_version": "lemmata-ft-2026.1", "run_id": "fake",
                "status": "completed", "base_model": {"checkpoint_slug": "eurobert"},
                "method": {"mode": "lora", "r": 16},
                "environment": {"gpu_name": "fake", "wall_time_secs": 60.0}});
            std::fs::write(art.join("training_manifest.json"), manifest.to_string())?;
            std::fs::write(art.join("adapter_config.json"), r#"{"peft_type": "LORA"}"#)?;
            std::fs::write(
                art.join("adapter_model.safetensors"),
                b"\x02\0\0\0\0\0\0\0{}",
            )?;
            Ok(())
        }
        fn cancel(&self, h: &JobHandle) -> Result<()> {
            anyhow::ensure!(!self.world.borrow().cannot_stop, "no permission");
            for (id, (_, end)) in &mut self.world.borrow_mut().jobs {
                if *id == h.job_id {
                    end.get_or_insert((JobState::Interrupted, Some("stopped"), vec![]));
                }
            }
            self.budget.settle(&h.launch_id, Some(3600)).map(drop)
        }
        fn list_active(&self) -> Result<Vec<ActiveInstance>> {
            Ok(vec![])
        }
        fn gc(&self, _: Duration) -> Result<GcReport> {
            unreachable!()
        }
        /// Two jobs share a machine when they are asked to.
        fn pack(&self, jobs: &[&JobHardwareSpec], mode: PackMode) -> Result<Vec<Vec<usize>>> {
            assert!(jobs.iter().all(|j| j.expected_minutes.is_some()));
            let all: Vec<usize> = (0..jobs.len()).collect();
            let size = if mode == PackMode::MultiGpu { 2 } else { 1 };
            Ok(all.chunks(size).map(<[usize]>::to_vec).collect())
        }
    }

    /// `climb run` on this host.
    fn options() -> RunOptions {
        RunOptions {
            plan: "climb.json".into(),
            budget_usd: None,
            max_hours: None,
            resume: false,
            cpu: false,
            smoke_test: false,
            gpu_hourly_usd: None,
            allow_leakage: false,
            learning_curve: false,
            remote: None,
        }
    }

    /// `climb run` with these machines, 2 at a time.
    fn climb(
        world: &Rc<RefCell<World>>,
        change: impl FnOnce(&mut RunOptions, &mut DispatchOpts, &mut Option<Prune>),
    ) -> Result<ClimbOutcome> {
        let budget = BudgetLedger::new("runs/.budget_reservations.json");
        let (world, mut prune) = (world.clone(), None);
        let mut dispatch = DispatchOpts {
            max_parallel: 2,
            poll_every: Duration::from_millis(1),
            ..DispatchOpts::default()
        };
        let mut opts = options();
        change(&mut opts, &mut dispatch, &mut prune);
        opts.remote = Some(Remote {
            provider: Box::new(Fake {
                world,
                budget: budget.clone(),
            }),
            budget,
            on: RemoteArgs::default(),
            dispatch,
            prune,
        });
        climb::run(&opts)
    }

    /// What all launches cost, by the budget ledger and by the run ledger. One whose machine may
    /// still run counts with the most that it can cost.
    fn spent() -> (f64, f64) {
        let budget = BudgetLedger::new("runs/.budget_reservations.json");
        let launches = budget.reservations().unwrap();
        let records = lemmata::engine::ledger::read(Path::new("runs/ledger.jsonl")).unwrap();
        let spend = lemmata::engine::ledger::training_spend(&records);
        let usd = spend.split_once('$').unwrap().1.split_once(' ').unwrap().0;
        let cost = |l: &Reservation| l.spent_usd.unwrap_or(l.reserved_usd);
        (launches.iter().map(cost).sum(), usd.parse().unwrap())
    }

    fn usd(r: &Value) -> f64 {
        r["training"]["estimated_train_cost_usd"].as_f64().unwrap()
    }

    /// The fine-tunes of a stage train at the same time, each launch is billed once, and a model
    /// that is there is never trained again.
    #[test]
    fn a_stage_trains_at_once() {
        if !in_own_directory("a_stage_trains_at_once") {
            return;
        }
        let (dir, world) = (Path::new("."), Rc::new(RefCell::new(World::default())));
        let stages = json!([
            {"name": "b", "candidates": [eurobert("a"), eurobert("b"), eurobert("c"), eurobert("a"), eval("en", "english")]},
            {"name": "next", "top_k_from_previous": 1, "vary": {"rank": [4, 8]}}]);
        plan(dir, json!({}), stages);
        let done = climb(&world, |_, d, _| d.pack = PackMode::MultiGpu).unwrap();
        assert!(matches!(done, ClimbOutcome::Done));
        assert_eq!(world.borrow().most, 2);
        assert_eq!(world.borrow().launched.len(), 5, "`a` is listed twice");
        assert_eq!(
            ledger(dir)[0]["kind"],
            "climb",
            "what is not trained comes first"
        );
        let tuned = of_kind(dir, "finetune");
        // a and b share a machine, c has its own, and the refinements share one again.
        let costs: Vec<f64> = tuned.iter().map(usd).collect();
        assert_eq!(costs, [0.5, 0.5, 1.0, 0.5, 0.5]);
        assert_eq!(spent(), (3.0, 3.0));
        for r in &tuned {
            assert_eq!(r["config"]["provider"], "fake");
            assert_eq!(r["config"]["jobs"].as_array().unwrap().len(), 1);
            assert_eq!(r["training"]["wall_secs"], 60.0);
        }

        // A climb that was killed before it scored c, whose model is there.
        let text = std::fs::read_to_string("runs/ledger.jsonl").unwrap();
        let kept = text.lines().filter(|l| !l.contains(id(&tuned[2])));
        let kept: String = kept.map(|l| format!("{l}\n")).collect();
        std::fs::write("runs/ledger.jsonl", kept).unwrap();
        climb(&world, |o, _, _| o.resume = true).unwrap();
        assert_eq!(world.borrow().launched.len(), 5, "nothing trains twice");
        let again = of_kind(dir, "finetune").pop().unwrap();
        assert_eq!((id(&again), usd(&again)), (id(&tuned[2]), 1.0));
        assert_eq!(spent(), (3.0, 3.0));
    }

    fn one(id: &str) -> Value {
        json!([{"name": "b", "candidates": [eurobert(id)]}])
    }

    /// Whatever ended the launches of a run, its record has the cost of them all, as the budget
    /// ledger has it.
    #[test]
    fn a_run_is_billed_for_all_its_launches() {
        if !in_own_directory("a_run_is_billed_for_all_its_launches") {
            return;
        }
        let (dir, world) = (Path::new("."), Rc::new(RefCell::new(World::default())));
        let ends = |state, why| [vec![(state, Some(why), vec![])]].into();
        world.borrow_mut().plays = BTreeMap::from([
            ("spot", ends(JobState::Interrupted, "spot")),
            ("warm", ends(JobState::Failed, "train_error")),
            ("then_warm", ends(JobState::Failed, "train_error")),
        ]);
        // Spot takes the first machine, the second one trains the model, and the climb is killed
        // before it can write a record.
        plan(dir, json!({}), one("spot"));
        climb(&world, |_, _, _| ()).unwrap();
        std::fs::remove_file("runs/ledger.jsonl").unwrap();
        climb(&world, |o, _, _| o.resume = true).unwrap();
        assert_eq!(world.borrow().launched.len(), 2, "nothing trains twice");
        assert_eq!(spent(), (2.0, 2.0));

        // The training fails on a machine that stays on for some minutes, and the next climb trains
        // it again. The budget holds the most that a machine can cost until it is off, and the
        // record has what the job cost.
        plan(dir, json!({}), one("warm"));
        let warm = || climb(&world, |o, d, _| (o.resume, d.keep_warm) = (true, true));
        assert!(warm().is_err());
        assert_eq!(spent(), (2.0 + 4.0, 2.0 + 1.0));
        warm().unwrap();
        assert_eq!(world.borrow().launched.len(), 4);
        assert_eq!(spent(), (2.0 + 8.0, 2.0 + 2.0));

        // Only the second machine stays on.
        plan(dir, json!({}), one("then_warm"));
        assert!(climb(&world, |_, _, _| ()).is_err());
        warm().unwrap();
        assert_eq!(spent(), (10.0 + 1.0 + 4.0, 4.0 + 1.0 + 1.0));
    }

    /// This host scores a model that a rented machine trained, for a climb that was killed before it
    /// could. The model keeps its price, and a budget on this host counts it.
    #[test]
    fn a_rented_model_keeps_its_price_on_this_host() {
        if !in_own_directory("a_rented_model_keeps_its_price_on_this_host") {
            return;
        }
        let (dir, world) = (Path::new("."), Rc::new(RefCell::new(World::default())));
        fake_uv(dir);
        plan(dir, json!({}), one("a"));
        climb(&world, |_, _, _| ()).unwrap();
        std::fs::remove_file("runs/ledger.jsonl").unwrap();
        let here = |budget_usd| {
            climb::run(&RunOptions {
                resume: true,
                budget_usd: Some(budget_usd),
                ..options()
            })
        };
        let ClimbOutcome::Stopped(why) = here(0.9).unwrap() else {
            panic!("the machine cost 1 USD")
        };
        assert!(why.contains("$1.0000 spent or reserved"), "{why}");
        assert!(ledger(dir).is_empty());
        assert!(matches!(here(1.5).unwrap(), ClimbOutcome::Done));
        let scored = &of_kind(dir, "finetune")[0];
        assert_eq!((usd(scored), spent()), (1.0, (1.0, 1.0)));
        assert_eq!(scored["config"]["jobs"], json!(["job-0"]));
        // Its record and the budget ledger both have the machine, which counts once.
        let both = json!([{"name": "b", "candidates": [eurobert("a"), eurobert("b")]}]);
        plan(dir, json!({}), both);
        assert!(matches!(here(1.5).unwrap(), ClimbOutcome::Done));
    }

    /// The training fails on a rented machine, and then this host trains the run, for a climb that is
    /// killed before the score. Both are billed.
    #[test]
    fn a_model_of_this_host_is_billed_beside_the_machines_that_failed() {
        if !in_own_directory("a_model_of_this_host_is_billed_beside_the_machines_that_failed") {
            return;
        }
        let (dir, world) = (Path::new("."), Rc::new(RefCell::new(World::default())));
        fake_uv(dir);
        std::fs::write("bin/wall", "7200").unwrap();
        plan(dir, json!({}), one("a"));
        let fails = [vec![(JobState::Failed, Some("train_error"), vec![])]];
        world.borrow_mut().plays = BTreeMap::from([("a", fails.into())]);
        assert!(climb(&world, |_, _, _| ()).is_err());
        let here = |budget_usd| {
            climb::run(&RunOptions {
                resume: true,
                budget_usd,
                gpu_hourly_usd: Some(1.0),
                ..options()
            })
        };
        here(None).unwrap();
        // As a climb leaves it that is killed before the score.
        let failed = format!("{}\n", ledger(dir)[0]);
        std::fs::write("runs/ledger.jsonl", failed).unwrap();
        here(None).unwrap();
        let scored = &of_kind(dir, "finetune")[0];
        assert_eq!((usd(scored), spent()), (2.0, (1.0, 1.0 + 2.0)));
        assert!(scored["config"]["jobs"].is_null(), "{scored}");
    }

    /// An edit of the plan makes new runs, and no new budget.
    #[test]
    fn an_edited_plan_rents_from_the_same_budget() {
        if !in_own_directory("an_edited_plan_rents_from_the_same_budget") {
            return;
        }
        let (dir, world) = (Path::new("."), Rc::new(RefCell::new(World::default())));
        plan(dir, json!({}), one("a"));
        let run = || climb(&world, |o, _, _| o.budget_usd = Some(4.5)).unwrap();
        assert!(matches!(run(), ClimbOutcome::Done));
        // The directory gets another name, and the ledger's path another spelling.
        let here = std::env::current_dir().unwrap();
        let moved = here.with_extension("moved");
        let _ = std::fs::remove_dir_all(&moved);
        std::fs::rename(&here, &moved).unwrap();
        std::env::set_current_dir(&moved).unwrap();
        plan(dir, json!({"ledger": "./runs/ledger.jsonl"}), one("a"));
        for words in ["Which team?", "Who?"] {
            let text = std::fs::read("schema.json").unwrap();
            let mut schema: Value = serde_json::from_slice(&text).unwrap();
            schema["department"]["instructions"] = json!(words);
            std::fs::write("schema.json", schema.to_string()).unwrap();
            assert!(matches!(run(), ClimbOutcome::Stopped(_)), "{words}");
        }
        assert_eq!(world.borrow().launched.len(), 1);
    }

    /// A machine that a killed climb left may still train a run, so this host does not.
    #[test]
    fn a_run_on_a_rented_machine_is_not_trained_here() {
        if !in_own_directory("a_run_on_a_rented_machine_is_not_trained_here") {
            return;
        }
        let (dir, world) = (Path::new("."), Rc::new(RefCell::new(World::default())));
        fake_uv(dir);
        plan(dir, json!({}), one("a"));
        climb(&world, |_, _, _| ()).unwrap();
        // As a climb leaves it that is killed while the machine trains.
        let out = Path::new("runs/climb").join(id(&of_kind(dir, "finetune")[0]));
        std::fs::remove_file("runs/ledger.jsonl").unwrap();
        std::fs::remove_dir_all(out.join("artifacts")).unwrap();
        let file = out.join("remote_job.json");
        let mut job: Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
        assert_eq!(job["stopped"], true);
        job["stopped"] = json!(false);
        std::fs::write(&file, job.to_string()).unwrap();
        let here = |resume| {
            climb::run(&RunOptions {
                resume,
                ..options()
            })
        };
        for resume in [false, true] {
            let e = here(resume).err().unwrap().to_string();
            assert!(e.contains("provider aws kill job-0"), "{e}");
        }
        // It may be any job.
        std::fs::write(&file, "{\"job_id\": ").unwrap();
        let e = here(true).err().unwrap().to_string();
        assert!(e.contains("cannot be read"), "{e}");
        // A climb that was killed during the launch left only its reservation.
        std::fs::remove_file(&file).unwrap();
        let launched_at = |secs: u64| {
            let budget = "runs/.budget_reservations.json";
            let mut all: Value = serde_json::from_slice(&std::fs::read(budget).unwrap()).unwrap();
            let launch = &mut all["reservations"][0];
            launch["state"] = json!("launching");
            launch["created_at"] = json!(secs);
            std::fs::write(budget, all.to_string()).unwrap();
        };
        launched_at(UNIX_EPOCH.elapsed().unwrap().as_secs());
        let e = here(true).err().unwrap().to_string();
        assert!(e.contains("provider aws kill job-0"), "{e}");
        assert!(ledger(dir).is_empty() && !Path::new("bin/calls").exists());
        launched_at(0);
        // Its time limit is over, so the machine is off.
        job["launched_at"] = json!(0);
        std::fs::write(&file, job.to_string()).unwrap();
        here(true).unwrap();
        assert_eq!(lines(Path::new("bin/calls")).len(), 1);
    }

    fn evals(epoch: f64, accuracy: f64) -> Vec<Value> {
        vec![
            json!({"event": "step", "step": 1, "epoch": epoch}),
            json!({"event": "eval", "step": 1, "val_acc": accuracy, "is_best": true}),
        ]
    }

    /// Plays the trials `good` and `bad`, and returns the rule that gives `bad` up.
    fn falls_behind(dir: &Path, world: &Rc<RefCell<World>>) -> Option<Prune> {
        let running = |events| (JobState::Running, None, events);
        world.borrow_mut().plays = BTreeMap::from([
            (
                "good",
                [vec![
                    running(evals(1.0, 0.9)),
                    running(vec![]),
                    running(vec![]),
                ]]
                .into(),
            ),
            // It would never end.
            (
                "bad",
                [vec![
                    running(evals(0.5, 0.1)),
                    running(evals(1.0, 0.7)),
                    running(vec![]),
                    (JobState::Failed, None, vec![]),
                ]]
                .into(),
            ),
        ]);
        let candidates = [eurobert("good"), eurobert("bad")];
        plan(
            dir,
            json!({}),
            json!([{"name": "b", "candidates": candidates}]),
        );
        Some(Prune {
            after_epoch: 1.0,
            margin: 0.1,
        })
    }

    /// A machine that climb cannot stop costs money, so climb says so, also for a trial that it gave
    /// up and for one that completed.
    #[test]
    fn a_machine_that_cannot_be_stopped_is_named() {
        if let Some(out) = printed("a_machine_that_cannot_be_stopped_is_named") {
            let named = out
                .lines()
                .filter(|l| l.contains("Its instance may still run"));
            let of = |id: &str| named.clone().any(|l| l.contains(&format!("{id}: ")));
            assert!(of("good") && of("bad"), "{out}");
            return;
        }
        let (dir, world) = (Path::new("."), Rc::new(RefCell::new(World::default())));
        world.borrow_mut().cannot_stop = true;
        let rule = falls_behind(dir, &world);
        climb(&world, |_, _, p| *p = rule).unwrap();
    }

    /// A trial that falls behind ends early. Its cost counts, and so does its look at val.
    #[test]
    fn a_trial_that_falls_behind_is_given_up() {
        if !in_own_directory("a_trial_that_falls_behind_is_given_up") {
            return;
        }
        let (dir, world) = (Path::new("."), Rc::new(RefCell::new(World::default())));
        let rule = falls_behind(dir, &world);
        let running = |events| (JobState::Running, None, events);
        climb(&world, |_, _, p| *p = rule).unwrap();
        let pruned = &of_kind(dir, "climb_pruned")[0];
        let why = pruned["config"]["pruned"].as_str().unwrap();
        assert!(why.contains("70.0%") && why.contains("90.0%"), "{why}");
        assert_eq!(usd(pruned), 1.0);
        let good = &of_kind(dir, "finetune")[0];
        assert_eq!(good["config"]["candidate"]["id"], "good");
        assert_eq!(good["search_trials_count"], 2);
        assert_eq!(spent(), (2.0, 2.0));

        // It stays given up, until a climb without the rule trains it to the end.
        climb(&world, |o, _, p| (o.resume, *p) = (true, rule)).unwrap();
        assert_eq!(world.borrow().launched.len(), 2);
        climb(&world, |o, _, _| o.resume = true).unwrap();
        let from = vec!["job-1".to_string()];
        assert_eq!(world.borrow().launched[2], ("bad".into(), from));
        assert_eq!(of_kind(dir, "finetune").len(), 2);
        assert_eq!(spent(), (3.0, 3.0));

        // A seed that falls behind trains on: a recipe ranks by the mean of all its seeds.
        world.borrow_mut().plays = BTreeMap::from([
            (
                "s_seed-1",
                [vec![
                    running(evals(1.0, 0.9)),
                    running(vec![]),
                    running(vec![]),
                ]]
                .into(),
            ),
            (
                "s_seed-2",
                [vec![running(evals(1.0, 0.1)), running(vec![])]].into(),
            ),
        ]);
        let mut seeds = one("s");
        seeds[0]["seeds"] = json!([1, 2]);
        plan(dir, json!({}), seeds);
        climb(&world, |_, _, p| *p = rule).unwrap();
        assert_eq!(of_kind(dir, "finetune").len(), 4);
        assert_eq!(of_kind(dir, "climb_pruned").len(), 1, "the one from before");

        // The training does not measure this objective.
        plan(dir, json!({"objective": "aurc"}), json!([]));
        let e = climb(&world, |_, _, p| *p = rule).err().unwrap();
        assert!(e.to_string().contains("objective is aurc"), "{e}");
    }

    /// An interrupted trial goes on from its checkpoint, and the budget counts every launch.
    #[test]
    fn a_climb_stops_at_its_limits_and_goes_on() {
        if !in_own_directory("a_climb_stops_at_its_limits_and_goes_on") {
            return;
        }
        let (dir, world) = (Path::new("."), Rc::new(RefCell::new(World::default())));
        plan(
            dir,
            json!({}),
            json!([{"name": "b", "candidates": [eurobert("slow"), eurobert("ok")]},
                   {"name": "next", "candidates": [eval("en", "english")]}]),
        );
        let stopped = |outcome: Result<ClimbOutcome>| match outcome.unwrap() {
            ClimbOutcome::Stopped(why) => why,
            _ => panic!("not stopped"),
        };
        let budget =
            |usd: f64| move |o: &mut RunOptions| (o.budget_usd, o.resume) = (Some(usd), true);
        let why = stopped(climb(&world, |o, _, _| budget(3.9)(o)));
        assert!(
            why.contains("Stopped before slow") && why.contains("$3.90"),
            "{why}"
        );
        assert!(world.borrow().launched.is_empty() && ledger(dir).is_empty());

        // The budget has room for one machine at a time, and `slow` meets its time limit.
        let limit = (JobState::Interrupted, Some("time_limit"), vec![]);
        world.borrow_mut().plays = BTreeMap::from([("slow", [vec![limit]].into())]);
        let outcome = climb(&world, |o, _, _| budget(5.0)(o)).unwrap();
        assert!(matches!(outcome, ClimbOutcome::Interrupted { .. }));
        assert_eq!(world.borrow().most, 1);
        let kinds = |dir| -> Vec<Value> { ledger(dir).iter().map(|r| r["kind"].clone()).collect() };
        assert_eq!(
            kinds(dir),
            ["climb_interrupted", "finetune"],
            "`ok` has its score"
        );
        assert_eq!(spent(), (2.0, 2.0));

        // What this host trained counts too, and the budget ledger does not know it.
        let mut here = of_kind(dir, "climb_interrupted").remove(0);
        here["kind"] = json!("climb_failed");
        here["config"] = json!({});
        here["training"]["estimated_train_cost_usd"] = json!(90.0);
        let before = std::fs::read_to_string("runs/ledger.jsonl").unwrap();
        std::fs::write("runs/ledger.jsonl", format!("{before}{here}\n")).unwrap();
        let why = stopped(climb(&world, |o, _, _| budget(95.0)(o)));
        assert!(why.contains("budget of $5.00"), "{why}");
        std::fs::write("runs/ledger.jsonl", before).unwrap();

        climb(&world, |o, _, _| budget(6.0)(o)).unwrap();
        // The newest checkpoint is the first one that the machine looks for.
        let (cand, from) = world.borrow().launched[2].clone();
        assert_eq!((cand.as_str(), from[0].as_str()), ("slow", "job-0"));
        let slow = of_kind(dir, "finetune").pop().unwrap();
        assert_eq!(usd(&slow), 2.0, "both of its machines");
        assert_eq!(spent(), (3.0, 3.0));
        assert_eq!(kinds(dir).last().unwrap(), "climb");
    }
}
