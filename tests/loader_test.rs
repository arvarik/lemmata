//! Every command reads data through one reader, so a file gives all of them the same ids, texts,
//! and labels.

use lemmata::datasource::{DataItem, DataSource, DirectorySource, FileSource};
use lemmata::engine::dataset::DeterministicRng;
use lemmata::engine::{
    DatasetImporter, DatasetSplitter, ImportConfig, ImportSource, SchemaSynthesizer, SplitConfig,
    TrainedInputsFilter, read_dataset_items,
};
use lemmata::finetune::{CudaBackend, FinetuneMethod, PrepareOptions, prepare_bundle};
use lemmata::model::{Checkpoint, ChunkStrategy, HfRepo, ModelSpec, Question, clean_email_body};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

/// A new, empty directory for one test.
fn tmp(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("lemmata_loader_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Runs the built binary with `stdin`.
fn lemmata(args: &[&str], stdin: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .args(args)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // A command that stops before it reads closes the pipe.
    let _ = child.stdin.take().unwrap().write_all(stdin.as_bytes());
    child.wait_with_output().unwrap()
}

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

fn gzip(text: &[u8]) -> Vec<u8> {
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    gz.write_all(text).unwrap();
    gz.finish().unwrap()
}

fn zst(text: &[u8]) -> Vec<u8> {
    zstd::encode_all(text, 0).unwrap()
}

/// What the readers must agree on.
type Seen = (String, String, Value);

fn seen(items: &[DataItem]) -> Vec<Seen> {
    let of = |i: &DataItem| {
        let labels = serde_json::to_value(&i.ground_truth).unwrap();
        (i.id.clone(), i.state_text().into_owned(), labels)
    };
    items.iter().map(of).collect()
}

/// `path` as the commands that run a model read it, and as the `dataset` commands do.
fn both(path: &Path) -> [(&'static str, Vec<Seen>); 2] {
    let served = FileSource::new(path).read_items_for(&questions());
    let dataset = read_dataset_items(path, &questions());
    [
        ("FileSource", seen(&served.unwrap())),
        ("read_dataset_items", seen(&dataset.unwrap())),
    ]
}

/// Common tools write the same rows in these layouts. `finetune prepare` read its locked test file
/// with other rules than `dataset split`, and passed every training row in five of the six.
#[test]
fn forbid_test_finds_the_training_rows_in_every_csv_layout() {
    let dir = tmp("layouts");
    schema_file(&dir);
    std::fs::create_dir_all(dir.join("base/encoder")).unwrap();
    let laya = json!({"head_layers": 1, "max_len": 64, "head_max_len": 32});
    std::fs::write(dir.join("base/rl_agent_config.json"), laya.to_string()).unwrap();
    std::fs::write(dir.join("base/encoder/config.json"), "{}").unwrap();

    let mut passed = Vec::new();
    for (layout, header) in [
        ("plain", "id,text,gt_dept,gt_vip"),
        ("bare question names", "id,text,dept,vip"),
        ("pandas index", ",text,gt_dept,gt_vip"),
        ("upper-case id", "ID,text,gt_dept,gt_vip"),
        ("state column", "id,state,gt_dept,gt_vip"),
        ("two ids", "id,item_id,text,gt_dept,gt_vip"),
    ] {
        let mut rng = DeterministicRng::new(7);
        let mut word = || -> String {
            let letters = (0..6).map(|_| char::from(b'a' + rng.gen_range(26) as u8));
            letters.collect()
        };
        let mut csv = format!("{header}\n");
        for i in 0..40 {
            let second_id = if layout == "two ids" {
                format!("T-{i},")
            } else {
                String::new()
            };
            let text: Vec<String> = (0..12).map(|_| word()).collect();
            let label = [("sales", "yes"), ("billing", "no")][i % 2];
            csv += &format!(
                "{i},{second_id}{},{},{}\n",
                text.join(" "),
                label.0,
                label.1
            );
        }
        let raw = dir.join("raw.csv");
        std::fs::write(&raw, csv).unwrap();
        let splits = dir.join("splits");
        let config = SplitConfig::default();
        let manifest = DatasetSplitter::split_to_dir(&config, &raw, &questions(), &splits).unwrap();
        let trained = manifest.splits["train"].items + manifest.splits["val"].items;

        let refused = prepare_bundle(&PrepareOptions {
            split_dir: None,
            train_file: Some(splits.join("train.jsonl")),
            val_file: Some(splits.join("val.jsonl")),
            cal_file: None,
            forbid_test_file: Some(raw),
            schema_path: dir.join("schema.json"),
            model: ModelSpec {
                family: Checkpoint::English,
                model_dir: Some(dir.join("base")),
                adapter_dir: None,
                remote: None,
            },
            hf: HfRepo::parse("hf:acme/tiny").unwrap(),
            direct_head: false,
            method: FinetuneMethod::Lora,
            rank: 4,
            alpha: 8.0,
            use_rslora: true,
            lora_dropout: 0.05,
            unfreeze_laya_head: false,
            epochs: 1,
            lr: None,
            lr_head: None,
            batch_size: 4,
            grad_accum: 1,
            label_smoothing: 0.0,
            neftune_alpha: 0.0,
            rdrop_alpha: 0.0,
            multi_label: false,
            max_len: None,
            head_max_len: None,
            chunk_strategy: ChunkStrategy::TruncatePrefix,
            max_windows: 4,
            class_weights: "none".into(),
            focal_gamma: 0.0,
            grad_checkpointing: "auto".into(),
            distill_alpha: 0.5,
            distill_temp: 2.0,
            teacher_weight: 0.7,
            taxonomy_depth_weights: Vec::new(),
            cuda: CudaBackend::Cu126,
            seed: 42,
            create_tar: false,
            out_dir: dir.join("run"),
            train_args: Vec::new(),
        });
        match refused {
            Ok(_) => passed.push(format!("{layout}: {trained} training rows passed")),
            Err(e) if e.to_string().contains(&format!("{trained} exact")) => {}
            Err(e) => passed.push(format!("{layout}: {e:#}")),
        }
    }
    assert!(passed.is_empty(), "{passed:#?}");
}

/// The same two records in every format, compressed or not, from a file and from a directory.
#[test]
fn every_format_gives_every_reader_the_same_items() {
    let dir = tmp("formats");
    let rows = [
        json!({"ID": "a", "subject": "Refund", "body": "Charged\r\ntwice", "dept": "Sales", "gt_vip": "yes"}),
        json!({"ID": "b", "subject": "Seats", "body": "Need \u{feff}40", "dept": "billing", "gt_vip": ""}),
    ];
    let expected: Vec<Seen> = vec![
        (
            "a".into(),
            r#"{"subject":"Refund","body":"Charged\ntwice"}"#.into(),
            json!({"dept": "sales", "vip": true}),
        ),
        (
            "b".into(),
            r#"{"subject":"Seats","body":"Need 40"}"#.into(),
            json!({"dept": "billing"}),
        ),
    ];
    let lines = format!("{}\n\n{}\n", rows[0], rows[1]);
    let delimited = |d: &str| {
        let table = "\u{feff}ID,subject,body,dept,gt_vip\r\na,Refund,\"Charged\r\ntwice\",Sales,yes\r\nb,Seats,Need \u{feff}40,billing,\r\n";
        table.replace(',', d)
    };
    let files: [(&str, String); 7] = [
        ("rows.jsonl", format!("\u{feff}{lines}")),
        ("rows.ndjson", lines.clone()),
        // Many `.json` files hold one record per line.
        ("lines.json", lines.clone()),
        ("list.json", json!(rows).to_string()),
        (
            "wrapped.json",
            json!({"total": 2, "data": rows}).to_string(),
        ),
        ("rows.csv", delimited(",")),
        ("rows.tsv", delimited("\t")),
    ];
    let mut wrong = Vec::new();
    for (name, body) in &files {
        let packed = [
            (name.to_string(), body.clone().into_bytes()),
            (format!("{name}.gz"), gzip(body.as_bytes())),
            (format!("{name}.zst"), zst(body.as_bytes())),
        ];
        for (name, bytes) in packed {
            let folder = dir.join(format!("{name}.d"));
            std::fs::create_dir_all(&folder).unwrap();
            // Records of other commands beside the rows are no rows.
            std::fs::write(folder.join("dataset_manifest.json"), "{}").unwrap();
            std::fs::write(folder.join("x.rejected.jsonl"), r#"{"text": "no"}"#).unwrap();
            let path = folder.join(&name);
            std::fs::write(&path, bytes).unwrap();
            let questions = questions();
            let import = ImportSource::Directory {
                path: folder.clone(),
                recursive: true,
                extensions: None,
            };
            let config = ImportConfig {
                schema: Some(questions.clone()),
                ..ImportConfig::default()
            };
            for (reader, items) in [
                (
                    "FileSource",
                    FileSource::new(&path).read_items_for(&questions),
                ),
                ("read_dataset_items", read_dataset_items(&path, &questions)),
                (
                    "DirectorySource",
                    DirectorySource::new(&folder).read_items_for(&questions),
                ),
                (
                    "dataset import --dir",
                    DatasetImporter::import(&config, &import, None).map(|(items, _)| items),
                ),
            ] {
                match items {
                    Ok(items) if seen(&items) == expected => {}
                    Ok(items) => wrong.push(format!("{reader}, {name}: {:?}", seen(&items))),
                    Err(e) => wrong.push(format!("{reader}, {name}: {e:#}")),
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// One element that is no object made one item of the whole file, with the labels in its text.
#[test]
fn a_list_in_an_object_is_read_as_the_plain_list() {
    let path = tmp("wrapped").join("rows.json");
    let read = |text: &str| {
        std::fs::write(&path, text).unwrap();
        let source = ImportSource::File(path.clone());
        let config = ImportConfig {
            schema: Some(questions()),
            ..ImportConfig::default()
        };
        let (items, report) = DatasetImporter::import(&config, &source, None).unwrap();
        (seen(&items), report.skipped_malformed, report.warnings)
    };
    for last in ["null", r#""end of file""#] {
        let list = format!(r#"[{{"id": 1, "text": "one", "vip": true}}, {last}]"#);
        let plain = read(&list);
        assert_eq!(plain.0[0], ("1".into(), "one".into(), json!({"vip": true})));
        assert_eq!(plain.1, usize::from(last == "null"));
        for key in ["rows", "data"] {
            let wrapped = read(&format!(r#"{{"{key}": {list}}}"#));
            assert_eq!(wrapped, plain, "{key}, {last}");
        }
    }
}

/// Rows that are not tidy. The two readers must still agree, and nothing may vanish without a word.
#[test]
fn untidy_rows_read_the_same_everywhere_and_the_reader_says_what_it_did() {
    let dir = tmp("untidy");
    let schema = schema_file(&dir);
    // (file, its bytes, the items, what the commands must say)
    let cases: [(&str, Vec<u8>, Vec<Seen>, &str); 11] = [
        (
            "index.csv",
            b",text,gt_dept\n0,Need 40 seats,sales\n".to_vec(),
            vec![(
                "index:0".into(),
                "Need 40 seats".into(),
                json!({"dept": "sales"}),
            )],
            "column(s) 1 have no name",
        ),
        (
            "twice.jsonl",
            // The second `7` cannot get `7#1`: the file has a row of that name.
            b"{\"id\": 7, \"text\": \"a\"}\n{\"id\": \"7#1\", \"text\": \"b\"}\n{\"id\": 7, \"text\": \"c\"}".to_vec(),
            vec![
                ("7".into(), "a".into(), Value::Null),
                ("7#1".into(), "b".into(), Value::Null),
                ("7#2".into(), "c".into(), Value::Null),
            ],
            "1 row(s) had the id of an earlier row",
        ),
        (
            // Excel on Windows writes this encoding.
            "legacy.csv",
            b"id,text,gt_dept\n1,Caf\xe9 \x80 5,sales\n".to_vec(),
            vec![(
                "1".into(),
                "Caf\u{e9} \u{20ac} 5".into(),
                json!({"dept": "sales"}),
            )],
            "2 byte(s) are not UTF-8",
        ),
        (
            "short.csv",
            b"id,text,note\n1,one,x\n2,two\n".to_vec(),
            vec![
                (
                    "1".into(),
                    r#"{"text":"one","note":"x"}"#.into(),
                    Value::Null,
                ),
                ("2".into(), "two".into(), Value::Null),
            ],
            "1 row(s) have fewer values than the header, first at line 3",
        ),
        (
            // A label that nobody can read is no reason to lose the row.
            "label.jsonl",
            b"{\"id\": 1, \"text\": \"one\", \"vip\": 7}\n".to_vec(),
            vec![("1".into(), "one".into(), json!({"vip": 7}))],
            "'vip'",
        ),
        (
            // `items` is a field of this record, and not a list of records.
            "ticket.json",
            br#"{"text": "Refund it", "items": [{"sku": 1}, {"sku": 2}]}"#.to_vec(),
            vec![(
                "ticket".into(),
                r#"{"text":"Refund it","items":[{"sku":1},{"sku":2}]}"#.into(),
                Value::Null,
            )],
            "",
        ),
        (
            // Two columns of one name: a row holds one value per name.
            "columns.csv",
            b"id,text,text\n1,old,new\n".to_vec(),
            vec![("1".into(), "new".into(), Value::Null)],
            "column(s) 2 have no name, or the name of a later column",
        ),
        (
            // Excel in many countries. It was one column, with the label in the text.
            "semicolon.csv",
            b"id;text;gt_dept\n1;\"Need 40 seats; soon, please\";sales\n".to_vec(),
            vec![(
                "1".into(),
                "Need 40 seats; soon, please".into(),
                json!({"dept": "sales"}),
            )],
            "`;` separates them",
        ),
        (
            "rows.txt",
            b"{\"id\": 1, \"text\": \"one\"}\n{\"id\": 2, \"text\": \"two\"}\n".to_vec(),
            vec![
                ("1".into(), "one".into(), Value::Null),
                ("2".into(), "two".into(), Value::Null),
            ],
            "",
        ),
        (
            "note.txt",
            b"Need 40 seats\r\nsoon".to_vec(),
            vec![(
                "note".into(),
                r#"{"text":"Need 40 seats\nsoon","filename":"note.txt"}"#.into(),
                Value::Null,
            )],
            "",
        ),
        ("empty.csv", b"id,text\n".to_vec(), Vec::new(), "no rows"),
    ];
    let mut wrong = Vec::new();
    for (name, bytes, expected, message) in cases {
        let path = dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        for (reader, got) in both(&path) {
            if got != expected {
                wrong.push(format!("{reader}, {name}: {got:?}"));
            }
        }
        let file = path.to_str().unwrap();
        let out = lemmata(
            &["--backend", "mock", "classify", "-f", file, "-s", &schema],
            "",
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        if !stderr.contains(message) {
            wrong.push(format!("classify, {name}: no {message:?} in {stderr:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");

    // Windows-1252 would make nonsense of these.
    let utf16 = "\u{feff}id,text\n1,one\n".encode_utf16();
    let cyrillic = b"id,text\n1,\xcf\xf0\xe8\xe2\xe5\xf2\n";
    for (bytes, message) in [
        (utf16.flat_map(u16::to_le_bytes).collect(), "UTF-16"),
        (cyrillic.to_vec(), "does not look like Windows-1252"),
    ] {
        let path = dir.join("other.csv");
        std::fs::write(&path, bytes).unwrap();
        let error = read_dataset_items(&path, &questions()).unwrap_err();
        assert!(format!("{error:#}").contains(message), "{error:#}");
    }
}

/// A column that is called like a question holds its answers. No reader shows it to the model, and
/// one notice says so. Without a schema nobody can know, and it stays an input.
#[test]
fn a_column_called_like_a_question_is_a_label_in_every_reader() {
    let dir = tmp("bare");
    let schema = schema_file(&dir);
    let csv = dir.join("rows.csv");
    std::fs::write(&csv, "id,text,Dept\n1,one,Sales\n2,two,billing\n").unwrap();
    let expected: Vec<Seen> = vec![
        ("1".into(), "one".into(), json!({"dept": "sales"})),
        ("2".into(), "two".into(), json!({"dept": "billing"})),
    ];
    for (reader, got) in both(&csv) {
        assert_eq!(got, expected, "{reader}");
    }
    let file = csv.to_str().unwrap();
    let classify = ["--backend", "mock", "classify", "-s", &schema];
    for args in [&["-f", file][..], &["--stdin"]] {
        let row = r#"{"text": "one", "Dept": "sales"}"#;
        let out = lemmata(&[&classify[..], args].concat(), row);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            stderr
                .matches(r#"{"Dept"} have the name of a question"#)
                .count(),
            1,
            "{stderr}"
        );
    }
    let without = FileSource::new(&csv).read_items().unwrap();
    assert_eq!(without[0].state_text(), r#"{"text":"one","Dept":"Sales"}"#);
    // A cut JSON line is text, as any line that is no record, and lemmata says so.
    let out = lemmata(
        &[&classify[..], &["--stdin"]].concat(),
        "plain\n{\"text\": \"one\n",
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("stdin: 1 line(s) start with `{`"),
        "{stderr}"
    );
    assert!(stderr.contains("is line 2"), "{stderr}");

    // A question called `label`: its answers were also the answers of every question without one.
    std::fs::write(&csv, "id,text,label,vip\n1,one,yes,\n").unwrap();
    let vip = questions().remove("vip").unwrap();
    let asked = BTreeMap::from([("label".to_string(), vip.clone()), ("vip".to_string(), vip)]);
    let items = read_dataset_items(&csv, &asked).unwrap();
    assert_eq!(seen(&items)[0].2, json!({"label": true}));
}

/// `experiment` dropped the row of a label that nobody can read, and `test` only the label. So they
/// judged other answers of one file.
#[test]
fn a_label_that_nobody_can_read_leaves_the_metrics_and_its_row_stays() {
    let dir = tmp("unreadable");
    let schema = schema_file(&dir);
    let rows = (0..40).map(|i| {
        let vip = if i < 2 { json!(0.2) } else { json!(i % 2) };
        let dept = ["sales", "billing"][i % 2];
        let text = format!("Message number {i}");
        format!(
            "{}\n",
            json!({"id": i, "text": text, "dept": dept, "vip": vip})
        )
    });
    let file = dir.join("rows.jsonl");
    std::fs::write(&file, rows.collect::<String>()).unwrap();
    let read = ["-f", file.to_str().unwrap(), "-s", &schema];
    let judged = |command: &[&str]| -> Value {
        let mock = ["--backend", "mock"];
        let out = lemmata(&[&mock, command, &read, &["--json"]].concat(), "");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{command:?}: {stderr}");
        let named = stderr.matches("noul target 0.2 for 'vip'").count();
        assert!(
            named == 1 && stderr.contains("in 2 item(s)"),
            "{command:?}: {stderr}"
        );
        serde_json::from_slice(&out.stdout).unwrap()
    };
    let test = judged(&["eval"]);
    let experiment = judged(&[
        "compare",
        "--paired",
        "--base",
        "english",
        "--candidate",
        "multilingual",
    ]);
    let experiment = &experiment["primary"];
    // 40 answers about the team, and 38 about the VIP.
    assert_eq!(
        (&test["items"], &test["sample_count"]),
        (&json!(40), &json!(78))
    );
    assert_eq!(
        (&experiment["total_items"], &experiment["total_decisions"]),
        (&json!(40), &json!(78))
    );
    let out_dir = dir.join("splits");
    let split = ["dataset", "split", "--strict", "--out-dir"];
    let out = lemmata(
        &[&split[..], &[out_dir.to_str().unwrap()], &read].concat(),
        "",
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success() && stderr.contains("rows.jsonl:1: ") && !out_dir.exists(),
        "{stderr}"
    );
}

/// clap took the `-1` for a flag.
#[test]
fn import_moves_scores_that_count_from_1() {
    let dir = tmp("offset");
    let schema = json!({"stars": {"type": "score", "instructions": "How good?", "criteria": ["bad", "fair", "good"]}});
    let file = |name: &str| dir.join(name).display().to_string();
    std::fs::write(file("schema.json"), schema.to_string()).unwrap();
    std::fs::write(file("rows.csv"), "text,stars\nAwful,1\nGreat,3\n").unwrap();
    let (rows, schema, out) = (file("rows.csv"), file("schema.json"), file("out.jsonl"));
    let import = ["dataset", "import", "-f", &rows, "-s", &schema, "-o", &out];
    let run = lemmata(&[&import[..], &["--score-offset", "-1"]].concat(), "");
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "{stderr}");
    let written = std::fs::read_to_string(&out).unwrap();
    let stars: Vec<Value> = (written.lines())
        .map(|line| serde_json::from_str::<Value>(line).unwrap()["ground_truth"]["stars"].clone())
        .collect();
    assert_eq!(stars, [0, 2]);
}

/// What an import cannot keep, it names once, and not once per row or not at all.
#[test]
fn import_names_what_it_leaves_out_or_changes() {
    let dir = tmp("named");
    let data = dir.join("data");
    std::fs::create_dir_all(data.join("target")).unwrap();
    // Two ids that differ in the last digit, which a JSON number of this length does not keep.
    let rows = r#"{"id": 9400110200881234567890, "subject": "Late", "body": "Where is it?", "team": "a"}
{"id": 9400110200881234567899, "subject": "Lost", "body": "It is gone.", "team": "b"}
{"id": 18446744073709551615, "subject": "Thanks", "body": "It is here.", "team": "c"}
"#;
    std::fs::write(data.join("rows.jsonl"), rows).unwrap();
    std::fs::write(data.join("target/more.jsonl"), rows).unwrap();
    let (data, out) = (data.to_str().unwrap(), dir.join("out.jsonl"));
    let import = |args: &[&str]| {
        let output = ["dataset", "import", "--json", "-o", out.to_str().unwrap()];
        lemmata(&[&output, args].concat(), "")
    };
    for (args, state, named) in [
        (vec![], r#"{"subject":"Late","body":"#, vec![]),
        (
            vec!["--text-col", "body"],
            r#""Where is it?""#,
            vec!["subject", "team"],
        ),
        // The model reads the columns in the order of the flag.
        (
            vec!["--state-cols", "team,subject"],
            r#"{"team":"a","subject":"Late"}"#,
            vec!["body"],
        ),
    ] {
        let done = import(&[&["--dir", data], &args[..]].concat());
        let report: Value = serde_json::from_slice(&done.stdout).unwrap();
        let warnings: Vec<&str> = report["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| w.as_str().unwrap())
            .collect();
        let told = |words: &[&str]| {
            let all = |w: &&&str| words.iter().all(|word| w.contains(word));
            warnings.iter().filter(all).count()
        };
        assert_eq!(
            told(&["2 row(s), at line 1-2", "as text"]),
            1,
            "{warnings:#?}"
        );
        assert_eq!(told(&["data/target"]), 1, "{warnings:#?}");
        assert_eq!(
            told(&["left out"]),
            usize::from(!named.is_empty()),
            "{warnings:#?}"
        );
        assert_eq!(
            told(&[&["left out"], &named[..]].concat()),
            usize::from(!named.is_empty())
        );
        let first = std::fs::read_to_string(&out).unwrap();
        assert!(first.contains(&format!(r#""state":{state}"#)), "{first}");
    }

    // The doctor reads the rows itself.
    let schema = dir.join("schema.json");
    let team =
        r#"{"team": {"type": "choice", "instructions": "Whose?", "criteria": ["a", "b", "c"]}}"#;
    std::fs::write(&schema, team).unwrap();
    let rows = format!("{data}/rows.jsonl");
    let schema = schema.to_str().unwrap();
    let mut doctor = vec!["dataset", "doctor", "-f", &rows, "-s", schema];
    doctor.extend(["--report-dir", dir.to_str().unwrap()]);
    let checked = lemmata(&doctor, "");
    let shown = String::from_utf8_lossy(&checked.stderr);
    assert!(shown.contains("2 row(s), at line 1-2"), "{shown}");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let locked = Path::new(data).join("locked");
        std::fs::create_dir_all(&locked).unwrap();
        let mode = |mode| std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(mode));
        mode(0o000).unwrap();
        // The administrator can read every folder.
        if std::fs::read_dir(&locked).is_err() {
            let refused = import(&["--dir", data]);
            let err = String::from_utf8_lossy(&refused.stderr);
            assert!(
                !refused.status.success() && err.contains("data/locked"),
                "{err}"
            );
        }
        mode(0o755).unwrap();
    }
}

/// Each clean-up takes out what its flag names, and no text is lost to HTML that is none or broken.
#[test]
fn import_cleans_the_texts_as_its_flags_say() {
    let dir = tmp("clean");
    let mail = r#"<!DOCTYPE html><html><HEAD><title>Mail</title><style>p > a {}</style></HEAD>
<body><p>Hi&nbsp;Jo,</p>
  <p title="a > b">my order is <b>un</b>available &amp; 5 &lt; 6.<br>Caf&eacute; &#8217; &#146; &#x20AC;</p>
<table><tr><td>Order</td><td>123</td></tr>
<tr><td>Date</td><td>May</td></tr></table>
<script>if (a > b) {}</script><!-- x > y --></body></html>"#;
    let kept = "Hi Jo,\n\nmy order is unavailable & 5 < 6.\nCafé ’ ’ €\n\nOrder 123\nDate May";
    let no_html = "a < b,  List<String>, <jo@example.com>, <https://example.com/a>, AT&T; I <3 R&D";
    let notice = "This e\u{2011}mail is confidential and intended solely for the addressee.";
    let open_tags = "<b ".repeat(100_000).trim().to_string();
    for (flags, texts) in [
        (
            "--strip-html",
            vec![
                (mail, kept),
                (no_html, no_html),
                ("&amp;lt;b&amp;gt; &lt;b&gt;", "&lt;b&gt; <b>"),
                (
                    r#"<p>It shows <script> and <a href="x>nothing <b>more</b>"#,
                    "It shows\nand nothing more",
                ),
                // To look for the end of each of these tags again would take many minutes.
                (&*open_tags, &*open_tags),
            ],
        ),
        (
            "--strip-invisible",
            vec![(
                "pass\u{200B}word\u{7} 👩\u{200D}💻",
                "password 👩\u{200D}💻",
            )],
        ),
        (
            "--normalize-nfkc",
            vec![("ﬁle ＡＢＣ x² e\u{301}", "file ABC x2 é")],
        ),
        // The HTML goes first: after it come the characters that it hides, and no new tag.
        (
            "--normalize-nfkc --strip-invisible --strip-html",
            vec![("x&#8203;y ＜b＞", "xy <b>")],
        ),
        (
            "--normalize-nfkc --clean-email",
            vec![(&*format!("Please call me.\n\n{notice}"), "Please call me.")],
        ),
    ] {
        let (data, out) = (dir.join("in.jsonl"), dir.join("out.jsonl"));
        let row = |(i, (text, _)): (usize, &(&str, &str))| json!({"id": i, "text": text});
        let rows: Vec<String> = texts
            .iter()
            .enumerate()
            .map(|t| row(t).to_string())
            .collect();
        std::fs::write(&data, rows.join("\n")).unwrap();
        let mut args = vec!["dataset", "import", "-f", data.to_str().unwrap()];
        args.extend(["-o", out.to_str().unwrap()]);
        args.extend(flags.split(' '));
        let done = lemmata(&args, "");
        let err = String::from_utf8_lossy(&done.stderr);
        assert!(done.status.success(), "{flags}: {err}");
        let written = std::fs::read_to_string(&out).unwrap();
        for (line, (_, clean)) in written.lines().zip(&texts) {
            let item: Value = serde_json::from_str(line).unwrap();
            assert_eq!(item["state"], *clean, "{flags}");
        }
        assert_eq!(written.lines().count(), texts.len());
    }
}

/// `schema infer` had readers of its own. It asked about the fields of the input as well, and never
/// used a word of two letters.
/// A terminal obeys an escape sequence, also one that comes from an id or a label in a file.
#[test]
fn no_command_prints_an_escape_sequence_of_a_data_file() {
    let dir = tmp("escapes");
    let schema = schema_file(&dir);
    let (data, out) = (dir.join("data.jsonl"), dir.join("out.jsonl"));
    let codes = "\u{1b}[2J\u{9b}31m";
    let rows = [
        ("row-one", "Send the invoice.", "oops"),
        ("row-two", "Ten seats.", "sales"),
        ("row-three", "Ten seats.", "billing"),
        // The doctor reads this one as an option.
        ("row-four", "Pay by card.", "billing\u{9b}"),
    ];
    let rows = rows.map(|(id, text, dept)| {
        let (id, dept) = (
            format!("{id}{codes}"),
            dept.replace("oops", &format!("oops{codes}")),
        );
        format!(
            "{}\n",
            json!({"id": id, "text": text, "dept": dept, format!("x{codes}"): "y"})
        )
    });
    std::fs::write(&data, rows.concat()).unwrap();
    let (data, out) = (data.display().to_string(), out.display().to_string());
    let splits = dir.join("splits").display().to_string();
    let same_rows = ["-f", &data, "-s", &schema];
    for command in [
        vec!["dataset", "import", "--text-col", "text", "-o", &out],
        vec!["dataset", "doctor"],
        vec!["dataset", "split", "--out-dir", &splits],
        vec!["eval", "--backend", "mock"],
        vec!["classify", "--backend", "mock"],
        vec![
            "defer",
            "run",
            "--risk-threshold",
            "0.5",
            "--backend",
            "mock",
        ],
    ] {
        let said = lemmata(&[&command[..], &same_rows].concat(), "");
        let said = String::from_utf8([said.stdout, said.stderr].concat()).unwrap();
        let shown = ["oops", "row-one"].iter().any(|text| said.contains(text));
        assert!(shown, "{command:?}: {said}");
        assert!(
            !said.contains(['\u{1b}', '\u{9b}']),
            "{command:?}: {said:?}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn schema_infer_reads_what_the_loader_reads() {
    let dir = tmp("infer");
    let infer = |name: &str, bytes: &[u8]| {
        let file = dir.join(name);
        std::fs::write(&file, bytes).unwrap();
        SchemaSynthesizer::new(Checkpoint::English)
            .infer_from_file(&file)
            .unwrap()
    };
    let (mut table, mut lines) = ("text\tdept\tstars\n".to_string(), String::new());
    for i in 0..12 {
        let (text, dept) = [("The UI is slow", "Tech"), ("An invoice is wrong", "Money")][i % 2];
        table += &format!("{text} {i}\t{dept}\t{}\n", i % 3 + 1);
        let channel = ["mail", "chat"][i / 6];
        let state = json!({"text": format!("{text} {i}"), "channel": channel});
        lines += &format!(
            "{}\n",
            json!({"state": state, "ground_truth": {"dept": dept}})
        );
    }
    let found = infer("rows.tsv.gz", &gzip(table.as_bytes()));
    let of = |qid: &str| found.schema[qid].render_options();
    assert_eq!(found.schema.len(), 2, "{:?}", found.schema);
    assert!(of("dept")[1].starts_with("tech: ") && of("dept")[1].contains("ui"));
    assert_eq!(of("stars"), ["level 0: 1", "level 1: 2", "level 2: 3"]);
    assert_eq!(found.notes.len(), 1, "{:?}", found.notes);
    assert_eq!(found.examples["stars"]["2"][0], "The UI is slow 2");
    let found = infer("rows.jsonl", lines.as_bytes());
    assert_eq!(found.schema.keys().collect::<Vec<_>>(), ["dept"]);
}

/// Half an archive read as a short data set, or as one text of binary junk.
#[test]
fn a_cut_archive_is_an_error() {
    let dir = tmp("cut");
    let rows: String = (0..500)
        .map(|i| format!("{{\"id\": {i}, \"text\": \"row {}\"}}\n", i * i))
        .collect();
    let mut read = Vec::new();
    for (kind, whole) in [("gz", gzip(rows.as_bytes())), ("zst", zst(rows.as_bytes()))] {
        for length in [0, 5, whole.len() / 2, whole.len() - 1] {
            let folder = dir.join(format!("{kind}{length}"));
            std::fs::create_dir_all(&folder).unwrap();
            let path = folder.join(format!("rows.jsonl.{kind}"));
            std::fs::write(&path, &whole[..length]).unwrap();
            for (reader, items) in [
                ("FileSource", FileSource::new(&path).read_items()),
                (
                    "read_dataset_items",
                    read_dataset_items(&path, &questions()),
                ),
                (
                    "DirectorySource",
                    DirectorySource::new(&folder).read_items(),
                ),
            ] {
                match items {
                    Err(e) if format!("{e:#}").contains("cut off") => {}
                    Err(e) => read.push(format!("{reader}, {length} bytes of {kind}: {e:#}")),
                    Ok(items) => read.push(format!(
                        "{reader}, {length} bytes of {kind}: {} items",
                        items.len()
                    )),
                }
            }
        }
    }
    assert!(read.is_empty(), "{read:#?}");
}

/// A write that stops halfway must not leave a filter that misses trained rows.
#[test]
fn a_leakage_filter_is_replaced_whole() {
    let dir = tmp("filter");
    let path = dir.join("trained_inputs.sha256.bin");
    let items = [DataItem::new("a", json!("one"), "t")];
    TrainedInputsFilter::default().write_to_file(&path).unwrap();
    let old = std::fs::read(&path).unwrap();
    // The other name keeps the old file if the new one comes by a rename, and not by a rewrite.
    let other_name = dir.join("old.bin");
    std::fs::hard_link(&path, &other_name).unwrap();
    TrainedInputsFilter::from_items(&items)
        .write_to_file(&path)
        .unwrap();
    assert_eq!(std::fs::read(&other_name).unwrap(), old);
    let new = TrainedInputsFilter::load_from_file(&path).unwrap();
    assert!(new.check_overlap(&items).has_overlap());
    assert_eq!(
        std::fs::read_dir(&dir).unwrap().count(),
        2,
        "a temporary file is left"
    );
}

/// Rows that repeat each other stay in one split, so the other splits can get nothing.
#[test]
fn a_split_without_rows_is_told_and_strict_stops() {
    let dir = tmp("empty_split");
    let schema = schema_file(&dir);
    let row = |i| format!("{{\"id\": {i}, \"text\": \"I was charged twice for my last order\"}}\n");
    let file = dir.join("rows.jsonl");
    std::fs::write(&file, (0..30).map(row).collect::<String>()).unwrap();
    let out_dir = dir.join("splits");
    let split = [
        "dataset",
        "split",
        "-f",
        file.to_str().unwrap(),
        "-s",
        &schema,
        "--out-dir",
        out_dir.to_str().unwrap(),
    ];

    let out = lemmata(&[&split[..], &["--strict"]].concat(), "");
    let stderr = String::from_utf8_lossy(&out.stderr);
    let named = "val, cal, test: no rows";
    assert!(!out.status.success() && stderr.contains(named), "{stderr}");
    assert!(!out_dir.exists(), "--strict wrote a split");

    let out = lemmata(&split, "");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success() && stderr.contains(named), "{stderr}");

    // The commands that read a split say it too.
    let val = out_dir.join("val.jsonl");
    let val = val.to_str().unwrap();
    let out = lemmata(&["--backend", "mock", "eval", "-f", val, "-s", &schema], "");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("val.jsonl: no rows"), "{stderr}");
}

/// Text that no customer wrote stayed in the mail.
#[test]
fn clean_email_takes_out_the_common_notice_and_every_signature_below_its_mark() {
    for below in [
        "The information transmitted is intended only for the person or entity to which it is addressed and may contain confidential and/or privileged material.",
        "If you are not the intended recipient, please delete it. Any unauthorized copying is prohibited.",
        // The hyphen that does not break a line.
        "This e\u{2011}mail is confidential and intended solely for the addressee.",
        "--\nsent with love from the acme mail client\nAnna",
    ] {
        let mail = format!("Please cancel my plan now.\nIt is too expensive.\n\n{below}");
        let kept = "Please cancel my plan now.\nIt is too expensive.";
        assert_eq!(clean_email_body(&mail, 4000), kept);
    }
}
