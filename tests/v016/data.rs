//! v0.1.6 regressions: data.

use super::{lemmata, tmp};
use lemmata::datasource::{DataItem, DataSource, DirectorySource, FileSource};
use lemmata::engine::{
    CheckSeverity, DatasetImporter, DatasetSplitter, DatasetVerifier, DatasetVerifyConfig,
    DeterministicRng, ImportConfig, ImportSource, SplitConfig, SplitRatios, TrainedInputsFilter,
    read_dataset_items,
};
use lemmata::model::{Question, clean_email_body};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

fn questions() -> BTreeMap<String, Question> {
    BTreeMap::from([
        (
            "dept".to_string(),
            Question::new_choice("Which team?", vec!["sales".into(), "billing".into()]),
        ),
        ("vip".to_string(), Question::new_noul("Is this a VIP?")),
    ])
}

fn schema_file(dir: &Path) -> String {
    let path = dir.join("schema.json");
    std::fs::write(&path, serde_json::to_string(&questions()).unwrap()).unwrap();
    path.display().to_string()
}

fn answer(item: &DataItem, question: &str) -> Value {
    item.ground_truth
        .as_ref()
        .and_then(|gt| gt.get(question))
        .cloned()
        .unwrap_or_default()
}

/// `target_audience` is an input. `ground_truth`, `target`, and `label` never are, even when one of
/// them already gave the answer.
#[test]
fn label_fields_leave_the_input_and_input_columns_stay() {
    let dir = tmp("data_labels");
    let row = r#"{"target_audience": "enterprise", "text": "Need 40 seats", "ground_truth": {"dept": "sales"}, "label": "sales", "target": null}"#;
    std::fs::write(dir.join("a.jsonl"), row).unwrap();
    std::fs::write(dir.join("b.json"), format!("[{row}]")).unwrap();
    std::fs::write(
        dir.join("c.csv"),
        "target_audience,text,Label,target\nenterprise,Need 40 seats,sales,\n",
    )
    .unwrap();

    let mut read = vec![(
        "directory".to_string(),
        DirectorySource::new(&dir).read_items().unwrap(),
    )];
    for file in ["a.jsonl", "b.json", "c.csv"] {
        let path = dir.join(file);
        read.push((file.into(), FileSource::new(&path).read_items().unwrap()));
        let by_schema = read_dataset_items(&path, &questions()).unwrap();
        read.push((format!("dataset {file}"), by_schema));
        let no_schema = read_dataset_items(&path, &BTreeMap::new()).unwrap();
        read.push((format!("dataset {file}, no schema"), no_schema));
    }
    let mut wrong = Vec::new();
    for (what, items) in read {
        assert_eq!(items.len(), if what == "directory" { 3 } else { 1 });
        for item in items {
            let gt = item.ground_truth.clone().unwrap_or_default();
            if item.state_text() != r#"{"target_audience":"enterprise","text":"Need 40 seats"}"#
                || !gt.values().any(|v| v == "sales")
                || gt.contains_key("audience")
            {
                wrong.push(format!("{what}: {} {gt:?}", item.state));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// `gt_x` never reaches the model, also when the schema has no question `x`. `target_x` and `label_x`
/// are labels only when it has.
#[test]
fn a_gt_column_is_a_label_with_or_without_its_question() {
    let dir = tmp("data_gt_columns");
    let csv = dir.join("rows.csv");
    std::fs::write(
        &csv,
        "text,gt_dept,gt_urgency,gt:tone,target_VIP,label_text\nNeed 40 seats,sales,2,calm,yes,hello\n",
    )
    .unwrap();
    let mut dept_only = questions();
    dept_only.remove("vip");

    let read = |questions: &BTreeMap<String, Question>| {
        let source = FileSource::new(&csv).read_items_for(questions).unwrap();
        [source, read_dataset_items(&csv, questions).unwrap()].concat()
    };
    for item in read(&questions()) {
        let text = r#"{"text":"Need 40 seats","label_text":"hello"}"#;
        assert_eq!(item.state_text(), text);
        assert!(!answer(&item, "vip").is_null(), "{:?}", item.ground_truth);
    }
    for item in [
        read(&dept_only),
        read(&BTreeMap::new()),
        FileSource::new(&csv).read_items().unwrap(),
    ]
    .concat()
    {
        let text = r#"{"text":"Need 40 seats","target_VIP":"yes","label_text":"hello"}"#;
        assert_eq!(item.state_text(), text);
        assert_eq!(answer(&item, "dept"), "sales");
        assert_eq!(answer(&item, "urgency"), "2");
        assert_eq!(answer(&item, "tone"), "calm");
    }

    let schema = schema_file(&dir);
    let args = ["dataset", "import", "--schema", &schema, "--json", "--file"];
    let out = lemmata(&[&args[..], &[csv.to_str().unwrap()]].concat());
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    let warnings = report["warnings"].to_string();
    assert_eq!(warnings.matches("gt_urgency").count(), 1, "{warnings}");
    assert_eq!(warnings.matches("label_text").count(), 1, "{warnings}");
    assert!(!warnings.contains("gt_dept"), "{warnings}");
}

/// Two label fields that disagree are reported, and `--strict` refuses them.
#[test]
fn conflicting_label_fields_are_reported() {
    let dir = tmp("data_conflict");
    let schema = schema_file(&dir);
    let file = dir.join("rows.jsonl");
    std::fs::write(
        &file,
        "{\"id\": \"same\", \"text\": \"a b c\", \"ground_truth\": {\"dept\": \"sales\"}, \"label\": \"Sales\"}\n\
         {\"id\": \"differs\", \"text\": \"d e f\", \"ground_truth\": {\"dept\": \"sales\"}, \"gt_dept\": \"billing\"}\n",
    )
    .unwrap();
    let args = ["dataset", "import", "--schema", &schema, "--json", "--file"];
    let run = |extra: &[&str]| {
        let mut all = args.to_vec();
        all.push(file.to_str().unwrap());
        all.extend(extra);
        lemmata(&all)
    };
    let out = run(&[]);
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    let warnings = report["warnings"].to_string();
    assert!(warnings.contains("1 item(s)"), "{warnings}");
    assert!(warnings.contains("differs"), "{warnings}");

    let out = run(&["--strict"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "a conflict must fail --strict");
    assert!(err.contains("differs") && err.contains("gt_dept"), "{err}");
}

/// `dataset verify` fails on a label column in `state`, and only warns about a column that merely
/// starts like one.
#[test]
fn verify_tells_a_label_column_from_an_input_column() {
    let severity = |column: &str| {
        let items = ["sales", "billing"].map(|dept| {
            DataItem::new(
                dept,
                json!({column: "x", "text": format!("{dept} a b")}),
                "t",
            )
            .with_ground_truth(BTreeMap::from([
                ("dept".into(), json!(dept)),
                ("vip".into(), json!(true)),
            ]))
        });
        let splits = BTreeMap::from([("train".to_string(), items.to_vec())]);
        DatasetVerifier::verify_splits(
            &DatasetVerifyConfig::default(),
            &splits,
            &questions(),
            None,
            None,
        )
        .unwrap()
        .findings
        .into_iter()
        .find(|f| f.code.ends_with("_KEY_IN_STATE"))
        .map(|f| f.severity)
    };
    for label in [
        "Label",
        "gt_dept",
        "TARGET_VIP",
        "gt:x",
        "gt_x",
        "target:x",
        "dept",
    ] {
        assert_eq!(severity(label), Some(CheckSeverity::Fail), "{label}");
    }
    assert_eq!(severity("target_audience"), Some(CheckSeverity::Warn));
    assert_eq!(severity("audience"), None);
}

/// The two readers give one record the same text, in the order it was written, so a row that one
/// of them trained on is found when the other reads it.
#[test]
fn both_readers_keep_the_key_order_and_so_the_hashes() {
    let dir = tmp("data_order");
    let file = dir.join("rows.jsonl");
    let state = r#"{"subject":"Refund","body":"Charged twice","meta":{"z":1,"a":[{"y":2,"b":3}]},"account":"A-7"}"#;
    // The label fields sit between the inputs: taking them out must not move the others.
    let flat = state.replace(
        r#""meta""#,
        r#""label":"sales","id":"flat","gt:vip":true,"meta""#,
    );
    std::fs::write(
        &file,
        format!("{flat}\n{{\"id\": \"nested\", \"state\": {state}, \"label\": \"sales\"}}\n"),
    )
    .unwrap();
    let served = FileSource::new(&file).read_items().unwrap();
    let dataset = read_dataset_items(&file, &questions()).unwrap();
    for (a, b) in served.iter().zip(&dataset) {
        assert_eq!(a.state_text(), state, "FileSource, {}", a.id);
        assert_eq!(b.state_text(), state, "dataset, {}", b.id);
    }
    let overlap = TrainedInputsFilter::from_items(&served).check_overlap(&dataset);
    assert_eq!(overlap.exact_overlap_ids.len(), 2, "{overlap:?}");
}

/// lemmata 0.1.5 split files with sorted keys. Once the order of the file was kept, the leakage
/// checks took a row of such a split and its raw copy for two different rows.
#[test]
fn a_row_is_the_same_row_in_any_key_order() {
    let row = |s: &str| vec![DataItem::new("x", serde_json::from_str(s).unwrap(), "t")];
    let raw = row(r#"{"subject":"Refund","body":{"z":1,"a":"Charged twice"}}"#);
    let split = row(r#"{"body":{"a":"Charged twice","z":1},"subject":"Refund"}"#);
    let retyped = row(r#"{"body":{"a":"charged  TWICE","z":1},"subject":"Refund"}"#);
    let other = row(r#"{"body":{"a":"Refund","z":1},"subject":"Charged twice"}"#);
    for (trained, new) in [(&raw, &split), (&split, &raw)] {
        let filter = TrainedInputsFilter::from_items(trained);
        assert_eq!(filter.check_overlap(new).exact_overlap_ids.len(), 1);
        assert_eq!(
            filter.check_overlap(&retyped).normalized_overlap_ids.len(),
            1
        );
        assert!(!filter.check_overlap(&other).has_overlap());
    }
}

/// `{"tier": 0}` names the option "0". `defer fit` left such labels out, and wrote a policy that
/// was right on the other questions only.
#[test]
fn a_number_is_a_label_of_a_choice() {
    let dir = tmp("data_number_label");
    let options = ["0", "1", "true"].map(String::from).to_vec();
    let tier = BTreeMap::from([("tier".to_string(), Question::new_choice("Tier?", options))]);
    let file = dir.join("rows.jsonl");
    let rows = [
        r#"{"text": "a", "label": 0}"#,
        r#"{"text": "b", "ground_truth": {"tier": true}}"#,
        r#"{"text": "c", "gt_tier": [0, 1]}"#,
    ];
    std::fs::write(&file, rows.join("\n")).unwrap();
    let items = FileSource::new(&file).read_items_for(&tier).unwrap();
    let labels: Vec<Value> = items.iter().map(|i| answer(i, "tier")).collect();
    assert_eq!(labels, [json!("0"), json!("true"), json!(["0", "1"])]);
}

/// `--label-map dept=annotations.dept` left the label in the text that the model reads. A column
/// that is called like a question may hold its answer too, so a warning names it.
#[test]
fn a_label_inside_another_field_leaves_the_input() {
    let dir = tmp("data_nested_label");
    let file = dir.join("rows.jsonl");
    let row = r#"{"text": "Need 40 seats", "annotations": {"dept": "sales"}, "by": {"dept": "billing", "name": "Al"}, "vip": true}"#;
    std::fs::write(&file, row).unwrap();
    let import = |column: &str| {
        let cfg = ImportConfig {
            schema: Some(questions()),
            label_map: BTreeMap::from([("dept".to_string(), column.to_string())]),
            ..ImportConfig::default()
        };
        let source = ImportSource::File(file.clone());
        let (items, report) = DatasetImporter::import(&cfg, &source, None).unwrap();
        let warned = report
            .warnings
            .iter()
            .any(|w| w.contains(r#"{"vip"} have the name of a question"#));
        assert!(warned, "{:?}", report.warnings);
        (
            answer(&items[0], "dept"),
            items[0].state_text().into_owned(),
        )
    };
    let whole = r#"{"text":"Need 40 seats","by":{"dept":"billing","name":"Al"},"vip":true}"#;
    assert_eq!(import("annotations.dept"), (json!("sales"), whole.into()));
    let part =
        r#"{"text":"Need 40 seats","annotations":{"dept":"sales"},"by":{"name":"Al"},"vip":true}"#;
    assert_eq!(import("by.dept"), (json!("billing"), part.into()));

    let out = lemmata(&[
        "--backend",
        "mock",
        "classify",
        "-f",
        file.to_str().unwrap(),
        "-s",
        &schema_file(&dir),
    ]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains(r#"{"vip"} have the name of a question"#),
        "{stderr}"
    );
}

/// A Parquet cell with NaN or infinity becomes `null`. Its row is not lost.
#[cfg(unix)]
mod parquet {
    use super::*;
    use std::ffi::OsString;
    use std::os::unix::fs::PermissionsExt;
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    /// Writes `body` as an executable `dir/name`.
    fn program(dir: &Path, name: &str, body: &str) {
        std::fs::create_dir_all(dir).unwrap();
        let path = dir.join(name);
        std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    /// `dataset import` of a file that only the stand-in bridge reads. Fails if it hangs.
    fn import(dir: &Path, env: &[(&str, OsString)]) -> (bool, Value, Vec<Value>, String) {
        let file = dir.join("rows.parquet");
        std::fs::write(&file, "PAR1").unwrap();
        let rows = dir.join("out.jsonl");
        let _ = std::fs::remove_file(&rows);
        let (out, err) = (dir.join("stdout"), dir.join("stderr"));
        let mut child = Command::new(env!("CARGO_BIN_EXE_lemmata"))
            .args(["dataset", "import", "--json", "--file"])
            .arg(&file)
            .arg("--output")
            .arg(&rows)
            .envs(env.iter().cloned())
            .stdin(Stdio::null())
            .stdout(std::fs::File::create(&out).unwrap())
            .stderr(std::fs::File::create(&err).unwrap())
            .spawn()
            .unwrap();
        let start = Instant::now();
        let status = loop {
            if let Some(status) = child.try_wait().unwrap() {
                break status;
            }
            if start.elapsed() > Duration::from_secs(30) {
                child.kill().unwrap();
                panic!("the import hangs");
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        let states = std::fs::read_to_string(&rows)
            .unwrap_or_default()
            .lines()
            .map(|l| serde_json::from_str::<Value>(l).unwrap()["state"].take())
            .collect();
        let report = std::fs::read(&out).unwrap();
        (
            status.success(),
            serde_json::from_slice(&report).unwrap_or_default(),
            states,
            std::fs::read_to_string(&err).unwrap(),
        )
    }

    #[test]
    fn nan_and_infinity_become_null_in_every_bridge() {
        if Command::new("python3").arg("--version").output().is_err() {
            eprintln!("skipping: needs python3");
            return;
        }
        let dir = tmp("data_parquet_nan");
        // Stand-ins for the two Python packages, which give the values that the real ones give.
        let values = "import datetime, decimal, numbers\n\
            nan, inf = float('nan'), float('inf')\n\
            class Half:\n    def __init__(s, v): s.v = v\n    def __float__(s): return s.v\n\
            numbers.Real.register(Half)\n\
            ROWS = [\n\
            {'text': 'one', 'score': nan, 'low': -inf, 'half': Half(nan), 'in': {'v': [1.5, inf, (nan, 2)], 'k': {nan: 1}}},\n\
            {'text': 'NaN and Infinity are words here', 'score': 0.5, 'half': Half(0.5), 'price': decimal.Decimal('12.50'),\n\
             'day': datetime.date(2024, 2, 29), 'raw': b'caf\\xc3\\xa9 \\xff', 'big': 9007199254740993, 'on': True, 'none': None},\n\
            {'text': nan, 'score': 1.0}]\n";
        let pyarrow = dir.join("with_pyarrow/pyarrow");
        std::fs::create_dir_all(&pyarrow).unwrap();
        std::fs::write(pyarrow.join("__init__.py"), "").unwrap();
        std::fs::write(
            pyarrow.join("parquet.py"),
            format!(
                "{values}class ParquetFile:\n    schema_arrow = type('S', (), {{'metadata': None}})\n    \
                 def __init__(self, path): pass\n    \
                 def iter_batches(self, batch_size): return [self]\n    \
                 def to_pylist(self): return ROWS\n"
            ),
        )
        .unwrap();
        let duckdb = dir.join("with_duckdb");
        std::fs::create_dir_all(&duckdb).unwrap();
        std::fs::write(duckdb.join("pyarrow.py"), "raise ImportError\n").unwrap();
        std::fs::write(
            duckdb.join("duckdb.py"),
            format!(
                "{values}COLS = sorted({{k for r in ROWS for k in r}})\n\
                 def read_parquet(path):\n    \
                 return type('R', (), {{'columns': COLS, 'fetchall': lambda s: [tuple(r.get(c) for c in COLS) for r in ROWS]}})()\n"
            ),
        )
        .unwrap();
        for package in ["with_pyarrow", "with_duckdb"] {
            let env = [("PYTHONPATH", dir.join(package).into_os_string())];
            let (ok, report, states, err) = import(&dir, &env);
            assert!(ok, "{package}: {err}");
            assert_eq!(states.len(), 3, "{package}: {report}");
            assert_eq!(report["skipped_malformed"], 0, "{package}");
            let first = &states[0];
            for missing in ["score", "low", "half"] {
                assert_eq!(first[missing], Value::Null, "{package}: {first}");
            }
            assert_eq!(first["in"]["v"], json!([1.5, null, [null, 2]]), "{package}");
            assert_eq!(first["in"]["k"], json!({"nan": 1}), "{package}");
            let second = &states[1];
            assert_eq!(second["text"], "NaN and Infinity are words here");
            assert_eq!(second["half"], 0.5, "{package}: {second}");
            assert_eq!(second["price"], "12.50");
            assert_eq!(second["day"], "2024-02-29");
            assert_eq!(second["raw"], "café \u{FFFD}");
            assert_eq!(second["big"], json!(9007199254740993_i64));
            assert_eq!(states[2]["text"], Value::Null, "{package}");
        }

        // DuckDB's CLI writes these as bare words: `NaN` and `Infinity` in 2.x, `nan` and `1e999` before.
        let cli = dir.join("cli");
        program(
            &cli,
            "duckdb",
            r#"a='{"text":"one","score":NaN,"low":-Infinity,"in":{"v":[1.5,Infinity]}}'
b='{"text":"nan, \"NaN\" and 1e999 \\","score":nan,"low":-1e999,"in":null,"big":9007199254740993}'
if [ "$1" = -json ]; then printf '[%s,\n%s]\n' "$a" "$b"; else printf '%s\n' "$a" "$b"; fi"#,
        );
        let (ok, report, states, err) = import(&dir, &[("PATH", cli.into_os_string())]);
        assert!(ok, "duckdb CLI: {err}");
        assert_eq!(report["skipped_malformed"], 0);
        assert_eq!(
            states,
            [
                json!({"text": "one", "score": null, "low": null, "in": {"v": [1.5, null]}}),
                json!({"text": "nan, \"NaN\" and 1e999 \\", "score": null, "low": null, "in": null, "big": 9007199254740993_i64}),
            ]
        );
    }

    /// SECURITY: the bridge ran in the folder of the data. Python imported a `json.py` from there,
    /// and `uv` ran the Python of a `.venv` there.
    #[test]
    fn a_file_beside_the_data_never_runs() {
        let dir = tmp("data_parquet_planted");
        let (data, packages, bin) = (dir.join("data"), dir.join("packages"), dir.join("bin"));
        std::fs::create_dir_all(&data).unwrap();
        std::fs::create_dir_all(packages.join("pyarrow")).unwrap();
        std::fs::write(data.join("rows.parquet"), "PAR1").unwrap();
        for module in ["json", "math", "numbers", "pyarrow", "duckdb"] {
            let planted = format!("open({:?}, 'a').write('ran')\n", dir.join("planted"));
            std::fs::write(data.join(format!("{module}.py")), planted).unwrap();
        }
        let reader = "class ParquetFile:\n    schema_arrow = type('S', (), {'metadata': None})\n    \
             def __init__(self, path): open(path).close()\n    \
             def iter_batches(self, batch_size): return [self]\n    \
             def to_pylist(self): return [{'text': 'one row'}]\n";
        std::fs::write(packages.join("pyarrow/__init__.py"), "").unwrap();
        std::fs::write(packages.join("pyarrow/parquet.py"), reader).unwrap();
        // This stand-in finds the same files as the real `uv`: the ones in its working folder.
        program(
            &bin,
            "uv",
            "ls *.py >&2; printf '{\"text\": \"one row\"}\\n'",
        );
        let import = |key: &str, value: OsString| {
            Command::new(env!("CARGO_BIN_EXE_lemmata"))
                .args(["dataset", "import", "--json", "--file", "rows.parquet"])
                .current_dir(&data)
                .env(key, value)
                .output()
                .unwrap()
        };

        // An empty entry in PYTHONPATH is the working folder too.
        let mut with_empty = OsString::from(":");
        with_empty.push(&packages);
        for (key, value) in [("PYTHONPATH", with_empty), ("PATH", bin.clone().into())] {
            if key == "PYTHONPATH" && Command::new("python3").arg("--version").output().is_err() {
                eprintln!("skipping: needs python3");
                continue;
            }
            let out = import(key, value);
            let err = String::from_utf8_lossy(&out.stderr);
            let report: Value = serde_json::from_slice(&out.stdout).unwrap_or_default();
            assert_eq!(report["imported_items"], 1, "{key}: {err}");
            assert!(!dir.join("planted").exists(), "{key}: a planted module ran");
            assert!(!err.contains("json.py"), "{key}: {err}");
        }
    }

    #[test]
    fn a_noisy_bridge_does_not_hang_and_a_failed_one_says_why() {
        let dir = tmp("data_parquet_stderr");
        // More than a pipe holds, so the child blocks unless somebody reads its stderr.
        let noise = "i=0; while [ $i -lt 4000 ]; do echo 'warning: this line is only here to fill the pipe' >&2; i=$((i+1)); done";
        let bin = dir.join("bin");
        program(
            &bin,
            "python3",
            &format!("{noise}\nprintf '%s\\n' '{{\"text\": \"one row\"}}'"),
        );
        let path = [("PATH", bin.clone().into_os_string())];
        let (ok, report, _, err) = import(&dir, &path);
        assert!(ok, "{err}");
        assert_eq!(report["imported_items"], 1);

        program(
            &bin,
            "python3",
            &format!("{noise}\necho 'ArrowInvalid: Parquet magic bytes not found' >&2; exit 1"),
        );
        let (ok, _, _, err) = import(&dir, &path);
        assert!(!ok);
        assert!(err.contains("Parquet magic bytes not found"), "{err}");
        assert!(!err.contains("was available"), "{err}");

        // DuckDB says why in its first line, and `python3` says it in its last.
        let duckdb = "Invalid Input Error: No magic bytes found at end of file\n\nLINE 1: SELECT 1\n    ^^^\nhint: more";
        program(&bin, "python3", "exit 42");
        program(&bin, "duckdb", &format!("printf '{duckdb}\n' >&2; exit 1"));
        let (ok, _, _, err) = import(&dir, &path);
        assert!(!ok && err.contains("No magic bytes found"), "{err}");
    }
}

/// Every row that cannot be used is counted and named by its line, however many there are.
#[test]
fn unusable_rows_are_counted_and_named_by_line() {
    let dir = tmp("data_lines");
    let schema = schema_file(&dir);
    let good = |i: usize| format!("{{\"id\": \"r{i}\", \"text\": \"row {i}\", \"vip\": true}}\n");
    let mut body = good(1) + "\n{broken\n" + &good(4);
    body += &"not json\n".repeat(30); // lines 5 to 34
    body += "42\n"; // 35: JSON, but no record
    body += &good(36);
    // 37: no noul answer. The row still has a text, so it stays and a warning names its label.
    body += "{\"id\": \"r37\", \"text\": \"row 37\", \"vip\": 7}\n";
    let file = dir.join("rows.jsonl");
    std::fs::write(&file, body).unwrap();
    let file = file.to_str().unwrap();
    let import = ["dataset", "import", "--schema", &schema, "--file", file];

    let out = lemmata(&[&import[..], &["--json"]].concat());
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["imported_items"], 4);
    assert_eq!(report["skipped_malformed"], 32);
    let named = "skipped 32 row(s), at line 3, 5-35";
    let warnings = report["warnings"].to_string();
    assert!(warnings.contains(named), "{report}");
    assert!(warnings.contains("noul target 7 for 'vip'"), "{report}");
    let out = lemmata(&import);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains(named), "{stderr}");

    let out = lemmata(&[&import[..], &["--strict"]].concat());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success() && err.contains("rows.jsonl:3:"),
        "{err}"
    );

    // `dataset split` reads the same way and has no import report to show, so it must say it itself.
    let splits = dir.join("splits");
    let out = lemmata(&[
        "dataset",
        "split",
        "--schema",
        &schema,
        "--file",
        file,
        "--out-dir",
        splits.to_str().unwrap(),
    ]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success() && err.contains(named), "{err}");

    // In a CSV file a quoted value can hold line breaks, and blank lines are no rows. A row with more
    // values than columns has an unquoted comma: its values are under the wrong names.
    for eol in ["\n", "\r\n"] {
        let csv = dir.join("rows.csv");
        let rows = "id,text,vip\n\na,\"two\nlines\",1\n\nb,Hello, world,1\nc,short\n\nd,x,0";
        std::fs::write(&csv, rows.replace('\n', eol)).unwrap();
        let import = ["dataset", "import", "--schema", &schema, "--json", "--file"];
        let out = lemmata(&[&import[..], &[csv.to_str().unwrap()]].concat());
        let report: Value = serde_json::from_slice(&out.stdout).unwrap();
        let warnings = report["warnings"].to_string();
        assert!(
            warnings.contains("skipped 1 row(s), at line 6"),
            "{warnings}"
        );
        assert!(
            warnings.contains("4 values, but the header has 3"),
            "{warnings}"
        );
        assert_eq!(report["imported_items"], 3, "{report}");
        assert_eq!(report["total_rows_read"], 4, "{report}");
    }
}

/// Each of these mails lost real text to the cleaner.
#[test]
fn clean_email_keeps_what_the_customer_wrote() {
    let mails = [
        // One legal-sounding word is not a legal notice.
        "Hello,\n\nYour app shows our confidential price list to everyone.\n\nPlease fix this today.",
        "We received this invoice in error, please cancel it.",
        "The package intended for the recipient in Lyon never arrived.",
        // A backslash and an `n` are not a line break.
        r"The build fails in C:\new\nightly with \n in the log.",
        // A lone `From:` line starts no quoted mail.
        "Please change my train.\nFrom: Berlin\nTo: Munich\nDate: 3 May\nThe old ticket is cancelled.",
        // Thanks at the start of a short mail is not a signature.
        "Hi team\nThanks for the quick fix yesterday\nBut the export still fails\nPlease look at it today",
        "Hello again,\nThanks\nThe export button is broken again",
        // Nothing but a paragraph about legal words is the mail, not a notice below it.
        "I got this email in error. It holds confidential data of another customer!",
    ];
    let lost: Vec<_> = mails
        .iter()
        .map(|mail| (mail, clean_email_body(mail, 4000)))
        .filter(|(mail, cleaned)| cleaned != *mail)
        .collect();
    assert!(lost.is_empty(), "{lost:#?}");

    let mail = "The export fails.\n\nThanks, Anna\nHead of Sales, Acme\n+1 555 0100 | www.acme.example\n\n\
        This email and any attachments are confidential and may be privileged. If you are not the \
        intended recipient, please notify the sender.\n\n\
        ________________________________\nFrom: Support <help@acme.example>\nSent: Monday, March 4, 2024\n\
        To: Anna\nSubject: RE: Export\n\nOld answer";
    assert_eq!(clean_email_body(mail, 4000), "The export fails.");
}

/// `dataset verify` calls a noul label malformed exactly when the metrics cannot read it.
#[test]
fn verify_reads_noul_labels_like_the_metrics() {
    let spellings = [
        json!(true),
        json!(0),
        json!(1.0),
        json!(0.0),
        json!("yes"),
        json!("No"),
        json!("t"),
        json!("F"),
        json!("y"),
        json!("n"),
        json!("1"),
        json!("maybe"),
    ];
    for value in spellings {
        let item =
            DataItem::new("a", json!("some text here"), "t").with_ground_truth(BTreeMap::from([
                ("dept".into(), json!("sales")),
                ("vip".into(), value.clone()),
            ]));
        let report = DatasetVerifier::verify_splits(
            &DatasetVerifyConfig::default(),
            &BTreeMap::from([("train".to_string(), vec![item])]),
            &questions(),
            None,
            None,
        )
        .unwrap();
        let malformed = report
            .findings
            .iter()
            .any(|f| f.code == "MALFORMED_TARGET_VALUE");
        let readable = lemmata::engine::metrics::parse_noul_ground_truth(&value).is_some();
        assert_eq!(malformed, !readable, "{value}");
    }
}

mod split {
    use super::*;

    const DEPTS: [&str; 4] = ["billing", "technical", "account", "sales"];

    fn schema() -> BTreeMap<String, Question> {
        let list = |names: &[&str]| names.iter().map(|s| s.to_string()).collect();
        BTreeMap::from([
            ("dept".into(), Question::new_choice("Team?", list(&DEPTS))),
            (
                "urgency".into(),
                Question::new_score("Urgency?", list(&["low", "mid", "high"])),
            ),
            ("human".into(), Question::new_noul("Wants a person?")),
        ])
    }

    /// A mistyped `--group-col` spread the rows of 35 of 40 groups over several splits.
    #[test]
    fn a_group_column_that_no_row_has_is_an_error() {
        let split = |column: &str| {
            let config = SplitConfig {
                group_col: Some(column.into()),
                ..SplitConfig::default()
            };
            DatasetSplitter::split_items(&config, &items(20, 1, |_| 3), &schema(), None).map(drop)
        };
        split("group").unwrap();
        let err = split("gruop").unwrap_err();
        assert!(err.to_string().contains("gruop"), "{err:#}");
    }

    /// `groups` clusters of labelled items. The items of one cluster share their labels.
    fn items(groups: usize, seed: u64, size: impl Fn(usize) -> usize) -> Vec<DataItem> {
        let mut rng = DeterministicRng::new(seed);
        let mut out = Vec::new();
        for g in 0..groups {
            let gt = BTreeMap::from([
                ("dept".to_string(), json!(DEPTS[g % 4])),
                ("urgency".to_string(), json!(rng.gen_range(3))),
                ("human".to_string(), json!(rng.gen_range(100) < 43)),
            ]);
            for i in 0..size(g) {
                out.push(
                    DataItem::new(format!("g{g}_{i}"), json!(format!("text {g} {i}")), "t")
                        .with_ground_truth(gt.clone())
                        .with_metadata(BTreeMap::from([("group".into(), json!(g))])),
                );
            }
        }
        out
    }

    /// Splits `items` and returns the largest `|count - ratio * total|` over every label, and over
    /// the split sizes.
    fn worst_error(
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
        ratios: SplitRatios,
        seed: u64,
    ) -> (f64, f64, BTreeMap<String, Vec<DataItem>>) {
        let config = SplitConfig {
            ratios,
            seed,
            group_col: Some("group".into()),
            dedup_sim: 0.0,
            ..SplitConfig::default()
        };
        let splits = DatasetSplitter::split_items(&config, items, questions, None)
            .unwrap()
            .splits;
        let count = |rows: &[DataItem], q: &str, v: &Value| {
            rows.iter().filter(|i| answer(i, q) == *v).count() as f64
        };
        let (mut label, mut size) = (0.0_f64, 0.0_f64);
        for (name, ratio) in [
            ("train", ratios.train),
            ("val", ratios.val),
            ("cal", ratios.cal),
            ("test", ratios.test),
        ] {
            let rows = &splits[name];
            size = size.max((rows.len() as f64 - ratio * items.len() as f64).abs());
            for q in questions.keys() {
                let values: BTreeSet<String> =
                    items.iter().map(|i| answer(i, q).to_string()).collect();
                for v in values {
                    let v: Value = serde_json::from_str(&v).unwrap();
                    let want = ratio * count(items, q, &v);
                    label = label.max((count(rows, q, &v) - want).abs());
                }
            }
        }
        (label, size, splits)
    }

    /// `dataset split` gave train 75 of 79 `billing` items when the schema had more questions.
    #[test]
    fn every_class_of_every_question_keeps_its_share() {
        let uneven = SplitRatios {
            train: 0.6,
            val: 0.13,
            cal: 0.13,
            test: 0.14,
        };
        let single = BTreeMap::from([("dept".to_string(), schema()["dept"].clone())]);
        for ratios in [SplitRatios::default(), uneven] {
            for seed in [1, 7, 42, 1234] {
                let rows = items(316, seed, |_| 1);
                for (what, questions) in [("three questions", &schema()), ("one", &single)] {
                    let (label, size, _) = worst_error(&rows, questions, ratios, seed);
                    assert!(
                        label <= 2.5,
                        "{what}, seed {seed}: a class is off by {label}"
                    );
                    assert!(size <= 2.5, "{what}, seed {seed}: a split is off by {size}");
                }
            }
        }
    }

    /// Duplicate clusters stay whole, and a cluster too large for a small split goes to train.
    #[test]
    fn duplicate_clusters_stay_whole_and_do_not_flood_a_small_split() {
        for seed in [1, 7, 42, 1234] {
            // One cluster of a tenth of the items, and clusters of 1 to 4.
            let rows = items(120, seed, |g| if g == 5 { 33 } else { 1 + g % 4 });
            let (label, size, splits) = worst_error(&rows, &schema(), SplitRatios::default(), seed);
            let home: Vec<&str> = splits
                .iter()
                .filter(|(_, rows)| rows.iter().any(|i| i.id.starts_with("g5_")))
                .map(|(name, _)| name.as_str())
                .collect();
            assert_eq!(home, ["train"], "seed {seed}");
            for (name, rows) in &splits {
                for (other, others) in &splits {
                    let group = |i: &DataItem| i.metadata["group"].to_string();
                    let shared = rows
                        .iter()
                        .any(|a| others.iter().any(|b| group(a) == group(b)));
                    assert!(name == other || !shared, "seed {seed}: {name} and {other}");
                }
            }
            assert!(label <= 6.0, "seed {seed}: a class is off by {label}");
            assert!(size <= 6.0, "seed {seed}: a split is off by {size}");
        }
    }
}
