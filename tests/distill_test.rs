//! Teacher rows (`metadata.label_source`, `teacher_confidence`, `teacher_probs`) on their way
//! into a fine-tune: kept through `dataset import`, `dataset split`, and `finetune prepare`, out of
//! the encoder's text, hashed into `trained_inputs.sha256.bin`, refused in val, cal, and test, and
//! distilled by train.py. `LEMMATA_TRAIN_SMOKE=1` also runs `train.py --smoke-test --cpu` through
//! `uv` on the models in `models/`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use lemmata::datasource::{DataItem, DataSource, FileSource};
use lemmata::engine::TrainedInputsFilter;
use serde_json::{Value, json};

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "lemmata_distill_{tag}_{}_{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn lemmata(args: &[&str], cache: &Path) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_lemmata"));
    // On the CPU, unless LEMMATA_TEST_DEVICE names another device.
    match std::env::var("LEMMATA_TEST_DEVICE") {
        Ok(device) => command.env("LEMMATA_DEVICE", device),
        Err(_) => command
            .env("LEMMATA_DEVICE", "cpu")
            .env("CUDA_VISIBLE_DEVICES", ""),
    };
    command
        .env("LEMMATA_CACHE_DIR", cache)
        .args(args)
        .output()
        .unwrap()
}

fn ok(out: &Output) -> String {
    assert!(
        out.status.success(),
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn read_jsonl(path: &Path) -> Vec<Value> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn write_jsonl(path: &Path, rows: &[Value]) {
    let body: String = rows.iter().map(|r| format!("{r}\n")).collect();
    std::fs::write(path, body).unwrap();
}

/// One question of each type.
fn write_schema(dir: &Path) -> PathBuf {
    let path = dir.join("schema.json");
    let schema = json!({
        "dept": {"type": "choice", "instructions": "Which team handles this ticket?",
                 "criteria": {"billing": "invoices charges refunds", "technical": "crashes outages errors"}},
        "urgency": {"type": "score", "instructions": "How urgent is it?", "criteria": ["low", "mid", "high"]},
        "refund": {"type": "noul", "instructions": "The customer asks for a refund"}
    });
    std::fs::write(&path, schema.to_string()).unwrap();
    path
}

const SUBJECTS: [&str; 6] = [
    "Invoice",
    "Checkout",
    "Dashboard",
    "Payroll",
    "Gateway",
    "Scheduler",
];
const PROBLEMS: [&str; 5] = [
    "double charged my corporate card",
    "crashes whenever reports export",
    "shows stale currency conversions",
    "times out behind the proxy",
    "lost the refund confirmation email",
];

/// The model-visible text of row `i`: distinct words, so no two rows group as near-duplicates.
fn text(i: usize) -> String {
    format!(
        "{} {} ticket {}",
        SUBJECTS[i % SUBJECTS.len()],
        PROBLEMS[i / SUBJECTS.len() % PROBLEMS.len()],
        ["alpha", "bravo", "charlie", "delta", "echo"][i / 30 % 5]
    )
}

fn labels(i: usize) -> Value {
    json!({
        "dept": if i.is_multiple_of(2) { "billing" } else { "technical" },
        "urgency": i % 3,
        "refund": i.is_multiple_of(4),
    })
}

fn gold(i: usize) -> Value {
    json!({"id": format!("g{i}"), "state": text(i), "ground_truth": labels(i)})
}

/// A teacher row without probabilities: confidence-weighted hard labels.
fn hard_teacher(i: usize) -> Value {
    json!({"id": format!("h{i}"), "state": text(i), "ground_truth": labels(i), "metadata": {
        "label_source": "teacher:cmd:0123456789ab", "teacher_round": 1,
        "teacher_confidence": {"dept": 0.9, "urgency": 0.6, "refund": 0.8}}})
}

/// A teacher row with probabilities whose argmax is its hard label, in the `text` shape (no `state`).
fn soft_teacher(i: usize) -> Value {
    let gt = labels(i);
    let billing = if gt["dept"] == "billing" { 0.85 } else { 0.15 };
    let mut urgency = json!({"0": 0.1, "1": 0.1, "2": 0.1});
    urgency[gt["urgency"].to_string()] = json!(0.8);
    let refund = if gt["refund"] == true { 0.9 } else { 0.2 };
    json!({"id": format!("s{i}"), "text": text(i), "ground_truth": gt, "metadata": {
        "label_source": "teacher:vllm:qwen3-32b", "teacher_round": 1,
        "teacher_confidence": {"dept": 0.85, "urgency": 0.8, "refund": 0.9},
        "teacher_probs": {"dept": {"billing": billing, "technical": 1.0 - billing},
                          "urgency": urgency,
                          "refund": {"true": refund, "false": 1.0 - refund}}}})
}

/// The teacher fields of a row, as Interface 1 names them.
fn teacher_fields(row: &Value) -> Value {
    let m = &row["metadata"];
    json!([
        m["label_source"],
        m["teacher_round"],
        m["teacher_confidence"],
        m["teacher_probs"]
    ])
}

/// The row's model-visible text: its `state`, else its `text`.
fn state_of(row: &Value) -> Value {
    row.get("state").unwrap_or(&row["text"]).clone()
}

#[test]
fn train_py_distillation_self_test() {
    let out = Command::new("python3")
        .arg("src/finetune/templates/train.py")
        .arg("--self-test-distill")
        .output()
        .expect("python3 must be available");
    let stdout = ok(&out);
    assert!(stdout.contains("Distillation self-test OK"), "{stdout}");
    // With torch importable the loss checks run too; without it they are skipped.
    let torch = Command::new("python3")
        .args(["-c", "import torch"])
        .output()
        .is_ok_and(|o| o.status.success());
    assert_eq!(stdout.contains("(torch)"), torch, "{stdout}");
}

#[test]
fn teacher_fields_go_through_import_split_and_prepare_but_never_into_the_encoder_text() {
    let tmp = temp_dir("pipeline");
    let cache = tmp.join("cache");
    let schema = write_schema(&tmp);
    let mut raw: Vec<Value> = (0..24).map(gold).collect();
    raw.extend((24..27).map(hard_teacher));
    raw.extend((27..30).map(soft_teacher));
    let raw_path = tmp.join("raw.jsonl");
    write_jsonl(&raw_path, &raw);
    let teacher: Vec<&Value> = raw.iter().filter(|r| r.get("metadata").is_some()).collect();

    // Read as `finetune prepare --train` reads a file: metadata stays out of the state.
    for item in FileSource::new(&raw_path).read_items().unwrap() {
        let row = raw.iter().find(|r| r["id"] == item.id).unwrap();
        assert_eq!(
            item.state_text(),
            state_of(row).as_str().unwrap(),
            "{}",
            item.id
        );
        assert_eq!(
            item.metadata.get("teacher_probs"),
            row["metadata"].get("teacher_probs")
        );
    }

    // `dataset import`
    let canonical = tmp.join("canonical.jsonl");
    let s = schema.to_str().unwrap();
    ok(&lemmata(
        &[
            "dataset",
            "import",
            "--file",
            raw_path.to_str().unwrap(),
            "--schema",
            s,
            "--output",
            canonical.to_str().unwrap(),
        ],
        &cache,
    ));
    let imported = read_jsonl(&canonical);
    assert_eq!(imported.len(), raw.len());
    for row in &teacher {
        let got = imported.iter().find(|r| r["id"] == row["id"]).unwrap();
        assert_eq!(teacher_fields(got), teacher_fields(row), "{}", row["id"]);
        assert_eq!(got["state"], state_of(row), "{}", row["id"]);
    }

    // `dataset split`, keeping the teacher round together in one split (train).
    let splits = tmp.join("splits");
    ok(&lemmata(
        &[
            "dataset",
            "split",
            "--file",
            canonical.to_str().unwrap(),
            "--schema",
            s,
            "--out-dir",
            splits.to_str().unwrap(),
            "--group-col",
            "teacher_round",
            "--dedup-sim",
            "1.0",
        ],
        &cache,
    ));
    let train = read_jsonl(&splits.join("train.jsonl"));
    for row in &teacher {
        let got = train.iter().find(|r| r["id"] == row["id"]);
        let got = got.unwrap_or_else(|| panic!("{} is not in train.jsonl", row["id"]));
        assert_eq!(teacher_fields(got), teacher_fields(row), "{}", row["id"]);
    }

    // `finetune prepare` copies them into the bundle with the distillation settings.
    let run = tmp.join("run");
    ok(&lemmata(
        &[
            "finetune",
            "prepare",
            "--split-dir",
            splits.to_str().unwrap(),
            "--schema",
            s,
            "-c",
            "english",
            "--distill-alpha",
            "0.3",
            "--distill-temp",
            "3",
            "--teacher-weight",
            "0.6",
            "--out",
            run.to_str().unwrap(),
        ],
        &cache,
    ));
    let bundle = run.join("bundle");
    let manifest: Value = serde_json::from_str(
        &std::fs::read_to_string(bundle.join("bundle_manifest.json")).unwrap(),
    )
    .unwrap();
    let hp = &manifest["hyperparameters"];
    assert_eq!(
        [
            &hp["distill_alpha"],
            &hp["distill_temp"],
            &hp["teacher_weight"]
        ],
        [&json!(0.3), &json!(3.0), &json!(0.6)]
    );
    let bundled = read_jsonl(&bundle.join("data/train.jsonl"));
    for row in &teacher {
        let got = bundled.iter().find(|r| r["id"] == row["id"]).unwrap();
        assert_eq!(teacher_fields(got), teacher_fields(row), "{}", row["id"]);
    }

    // train.py validates the bundle and hashes the teacher rows' state alone, like every train row.
    let artifacts = run.join("artifacts");
    let out = Command::new("python3")
        .env("CUDA_VISIBLE_DEVICES", "")
        .arg(bundle.join("train.py"))
        .arg("--dry-validate")
        .arg("--bundle-dir")
        .arg(&bundle)
        .arg("--artifacts-dir")
        .arg(&artifacts)
        .output()
        .unwrap();
    ok(&out);
    let filter =
        TrainedInputsFilter::load_from_file(&artifacts.join("dry_run_inputs.sha256.bin")).unwrap();
    let state_only: Vec<DataItem> = teacher
        .iter()
        .map(|r| DataItem::new(r["id"].as_str().unwrap(), state_of(r), "x"))
        .collect();
    let hits = filter.check_overlap(&state_only);
    assert_eq!(hits.exact_overlap_ids.len(), teacher.len(), "{hits:?}");
    let _ = std::fs::remove_dir_all(&tmp);
}

/// A split directory with gold val, cal, and test rows, and `train` as given.
fn write_splits(dir: &Path, train: &[Value]) -> PathBuf {
    let splits = dir.join("splits");
    std::fs::create_dir_all(&splits).unwrap();
    write_jsonl(&splits.join("train.jsonl"), train);
    write_jsonl(
        &splits.join("val.jsonl"),
        &(40..44).map(gold).collect::<Vec<_>>(),
    );
    write_jsonl(
        &splits.join("cal.jsonl"),
        &(44..48).map(gold).collect::<Vec<_>>(),
    );
    write_jsonl(
        &splits.join("test.jsonl"),
        &(48..52).map(gold).collect::<Vec<_>>(),
    );
    splits
}

fn mixed_train() -> Vec<Value> {
    // Teacher rows first: a smoke test trains on the first examples.
    let mut rows: Vec<Value> = (0..3).map(soft_teacher).collect();
    rows.extend((3..6).map(hard_teacher));
    rows.extend((6..14).map(gold));
    rows
}

#[test]
fn prepare_refuses_bad_teacher_fields_and_teacher_rows_outside_train() {
    let tmp = temp_dir("refuse");
    let cache = tmp.join("cache");
    let schema = write_schema(&tmp);
    let prepare = |splits: &Path, extra: &[&str]| {
        let out = tmp.join("run");
        let mut args = vec![
            "finetune",
            "prepare",
            "--split-dir",
            splits.to_str().unwrap(),
            "--schema",
            schema.to_str().unwrap(),
            "-c",
            "english",
            "--out",
            out.to_str().unwrap(),
        ];
        args.extend(extra);
        let _ = std::fs::remove_dir_all(&out);
        let res = lemmata(&args, &cache);
        (res, out.join("bundle/bundle_manifest.json"))
    };
    let refused = |splits: &Path, extra: &[&str], needles: &[&str]| {
        let (out, manifest) = prepare(splits, extra);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "accepted: {needles:?}");
        for n in needles {
            assert!(stderr.contains(n), "{n}: {stderr}");
        }
        assert!(!manifest.exists());
    };

    // Gold, hard-teacher, and soft-teacher rows train; the defaults are recorded.
    let splits = write_splits(&tmp, &mixed_train());
    let (out, manifest) = prepare(&splits, &[]);
    ok(&out);
    let manifest: Value =
        serde_json::from_str(&std::fs::read_to_string(manifest).unwrap()).unwrap();
    let hp = &manifest["hyperparameters"];
    assert_eq!(
        [
            &hp["distill_alpha"],
            &hp["distill_temp"],
            &hp["teacher_weight"]
        ],
        [&json!(0.5), &json!(2.0), &json!(0.7)]
    );
    refused(&splits, &["--distill-alpha", "1.5"], &["--distill-alpha"]);
    refused(&splits, &["--distill-temp", "0"], &["--distill-temp"]);
    refused(&splits, &["--teacher-weight=-0.1"], &["--teacher-weight"]);

    // Teacher fields a fine-tune cannot use, each named with its row.
    let with_first_row = |change: &dyn Fn(&mut Value)| {
        let mut rows = mixed_train();
        change(&mut rows[0]);
        write_splits(&temp_dir("case"), &rows)
    };
    let bad = |change: &dyn Fn(&mut Value), needles: &[&str]| {
        let splits = with_first_row(change);
        refused(&splits, &[], needles);
        let _ = std::fs::remove_dir_all(splits.parent().unwrap());
    };
    bad(
        &|r| r["metadata"]["teacher_probs"]["dept"] = json!({"billing": 1.2, "technical": -0.2}),
        &["s0", "teacher_probs", "dept", "1.2"],
    );
    bad(
        &|r| r["metadata"]["teacher_probs"]["dept"] = json!({"billing": 0.5, "refunds": 0.5}),
        &["s0", "refunds", "dept"],
    );
    bad(
        &|r| r["metadata"]["teacher_probs"]["refund"] = json!({"true": 0.5, "false": 0.2}),
        &["s0", "refund", "sum"],
    );
    bad(
        &|r| r["metadata"]["teacher_probs"]["urgency"] = json!({"3": 1.0}),
        &["s0", "'3'", "urgency"],
    );
    bad(
        &|r| r["metadata"]["teacher_probs"]["mood"] = json!({"x": 1.0}),
        &["s0", "mood"],
    );
    bad(
        &|r| r["metadata"]["teacher_confidence"]["dept"] = json!(1.5),
        &["s0", "teacher_confidence", "1.5"],
    );
    // Multi-label choices have one probability per option, which need not sum to 1.
    let multi = |r: &mut Value| {
        r["ground_truth"]["dept"] = json!(["billing", "technical"]);
        r["metadata"]["teacher_probs"]["dept"] = json!({"billing": 0.9, "technical": 0.7});
    };
    bad(&multi, &["s0", "dept", "sum"]);
    let splits = with_first_row(&multi);
    ok(&prepare(&splits, &["--multi-label"]).0);
    let _ = std::fs::remove_dir_all(splits.parent().unwrap());

    // Val, cal, and test hold gold labels only: the teacher rows there are named.
    for split in ["val", "cal", "test"] {
        let dir = temp_dir(split);
        let splits = write_splits(&dir, &mixed_train());
        let path = splits.join(format!("{split}.jsonl"));
        let mut rows = read_jsonl(&path);
        rows.push(hard_teacher(60));
        rows.push(soft_teacher(61));
        write_jsonl(&path, &rows);
        refused(&splits, &[], &[&format!("{split}.jsonl"), "h60", "s61"]);
        let _ = std::fs::remove_dir_all(&dir);
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

/// `finetune run --smoke-test --cpu` on gold, hard-teacher, and soft-teacher rows, for a direct
/// classifier and a Laya joint decision head. Opt in with `LEMMATA_TRAIN_SMOKE=1`: it runs
/// `uv run train.py`, which downloads CPU PyTorch the first time.
#[test]
fn train_py_smoke_trains_on_gold_hard_and_soft_teacher_rows() {
    let models = ["models/eurobert", "models/laya/multilingual"];
    if std::env::var_os("LEMMATA_TRAIN_SMOKE").is_none()
        || models
            .iter()
            .any(|m| !Path::new(m).join("model.safetensors").exists())
    {
        eprintln!("skipping: set LEMMATA_TRAIN_SMOKE=1 with {models:?} installed");
        return;
    }
    let tmp = temp_dir("smoke");
    let cache = tmp.join("cache");
    let schema = write_schema(&tmp);
    let splits = write_splits(&tmp, &mixed_train());
    for (name, model) in [
        ("direct", &["-c", "eurobert", "--direct-head"][..]),
        ("laya", &["-c", "multilingual"][..]),
    ] {
        let run = tmp.join(name);
        let mut args = vec![
            "finetune",
            "run",
            "--split-dir",
            splits.to_str().unwrap(),
            "--schema",
            schema.to_str().unwrap(),
            "--smoke-test",
            "--distill-alpha",
            "0.4",
            "--out",
            run.to_str().unwrap(),
        ];
        args.extend(model);
        // On the CPU, unless LEMMATA_TEST_DEVICE is cuda.
        if std::env::var("LEMMATA_TEST_DEVICE").as_deref() != Ok("cuda") {
            args.extend(["--cpu", "--cuda", "cpu"]);
        }
        ok(&lemmata(&args, &cache));
        let manifest: Value = serde_json::from_str(
            &std::fs::read_to_string(run.join("artifacts/training_manifest.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            manifest["distillation"],
            json!({"alpha": 0.4, "temp": 2.0, "teacher_weight": 0.7,
                   "gold_rows": 8, "teacher_rows": 6, "teacher_soft_rows": 3}),
            "{name}"
        );
        // Every logged step trained on a finite loss.
        for rec in read_jsonl(&run.join("artifacts/metrics_history.jsonl")) {
            assert!(
                rec["train_loss"].as_f64().is_some_and(f64::is_finite),
                "{name}: {rec}"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&tmp);
}
