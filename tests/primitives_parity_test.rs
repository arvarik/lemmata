//! `rank`, `span`, and `extract` must match PyTorch.
//!
//! `tests/fixtures/{rank,span,extract}_parity.json` come from `tests/fixtures/primitives_golden.py`,
//! which fine-tunes a tiny random model for each type with train.py. The fixtures hold the models, so
//! this test needs no weights in `models/`.

use std::path::Path;
use std::process::Command;

use lemmata::datasource::DataItem;
use lemmata::engine::primitives::span::{Unit, turn_logits};
use lemmata::engine::primitives::{Primitive, Schema};
use lemmata::engine::{ClassifierConfig, LayaClassifier, TrainedInputsFilter, compute_schema_hash};
use lemmata::model::ModelSpec;
use lemmata::model::native::{self, Backend, NativeModel, ScoreRequest};
use serde_json::{Value, json};

const FIXTURES: [(&str, &str); 3] = [
    ("rank", include_str!("fixtures/rank_parity.json")),
    ("span", include_str!("fixtures/span_parity.json")),
    ("extract", include_str!("fixtures/extract_parity.json")),
];

/// Write the files of a fixture's model into `dir`. The weights are in hex.
fn write_files(dir: &Path, files: &Value) {
    std::fs::create_dir_all(dir).unwrap();
    for (name, file) in files.as_object().unwrap() {
        let bytes = match file["hex"].as_str() {
            Some(hex) => (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                .collect(),
            None => file["text"].as_str().unwrap().as_bytes().to_vec(),
        };
        std::fs::write(dir.join(name), bytes).unwrap();
    }
}

/// Run `lemmata <command>` on the schema and the rows in `dir`: its standard output, or its error.
fn lemmata(dir: &Path, command: &str, more: &[&str]) -> Result<String, String> {
    let out = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .current_dir(dir)
        .args(command.split(' '))
        .args(["--schema", "schema.json", "--file", "rows.jsonl"])
        .args(more)
        .output()
        .unwrap();
    match out.status.success() {
        true => {
            let messages = String::from_utf8_lossy(&out.stderr);
            assert!(!messages.contains("rows.jsonl: "), "{messages}");
            Ok(String::from_utf8(out.stdout).unwrap())
        }
        false => Err(String::from_utf8_lossy(&out.stderr).into_owned()),
    }
}

/// `classify` and `eval` answer an `extract` question and a `choice` question in one call. What
/// cannot cover the new question says so, with its name.
fn commands_read_a_file_with_every_type(dir: &Path, schema: &Schema, items: &[DataItem]) {
    let rows: Vec<String> = items.iter().map(|i| json!(i).to_string()).collect();
    std::fs::write(dir.join("rows.jsonl"), rows.join("\n")).unwrap();
    let model = ["-c", "base", "--adapter", "artifacts"];

    let out = lemmata(
        dir,
        "classify",
        &[&model[..], &["--format", "jsonl"]].concat(),
    )
    .unwrap();
    let lines = out.lines().map(|line| serde_json::from_str(line).unwrap());
    let answers: Vec<Value> = lines.collect();
    assert_eq!(answers.len(), items.len());
    for (item, row) in items.iter().zip(&answers) {
        assert_eq!(row["id"], item.id);
        let record = row["answers"]["invoice"]["record"].as_object();
        assert_eq!(record.map(|r| r.len()), Some(4), "{row}");
        assert!(row["answers"]["team"]["choice"].is_string(), "{row}");
    }

    let out = lemmata(dir, "eval", &[&model[..], &["--json"]].concat()).unwrap();
    let report: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(report["sample_count"], items.len(), "{report}");
    let invoice = &report["primitives"]["invoice"];
    assert!(invoice["full_record_match"].is_f64(), "{report}");

    // A failed gate fails the command, and says which question it does not measure.
    let gate = [&model[..], &["--min-accuracy", "1.1"]].concat();
    let err = lemmata(dir, "eval", &gate).unwrap_err();
    assert!(err.contains("failed its gates"), "{err}");
    assert!(err.contains("and not: invoice"), "{err}");
    // So does a row that the model was trained on.
    let trained = TrainedInputsFilter::from_items(&items[..1]).to_bytes();
    std::fs::write(dir.join("artifacts/trained_inputs.sha256.bin"), trained).unwrap();
    let err = lemmata(dir, "eval", &model).unwrap_err();
    assert!(err.contains("LEAKAGE"), "{err}");
    lemmata(dir, "eval", &[&model[..], &["--allow-leakage"]].concat()).unwrap();

    let err = lemmata(dir, "compare", &[]).unwrap_err();
    assert!(err.contains("Question 'invoice'"), "{err}");
    // A server gets no request, and the Python code of a model's authors does not start.
    let config = r#"{"model_type": "vega-universal"}"#;
    std::fs::create_dir(dir.join("worker")).unwrap();
    std::fs::write(dir.join("worker/config.json"), config).unwrap();
    for (model, why) in [
        ("http://127.0.0.1:9|m", "is on a server"),
        ("./worker", "only the Python code of its authors"),
    ] {
        let err = lemmata(dir, "eval", &["-c", model]).unwrap_err();
        assert!(err.contains("Question 'invoice'"), "{err}");
        assert!(err.contains(why), "{err}");
    }
    for option in ["--cache", "--escalate-only", "--multi-label"] {
        let err = lemmata(dir, "classify", &[&model[..], &[option]].concat()).unwrap_err();
        let why = format!("{option} does not cover question 'invoice'");
        assert!(err.contains(&why), "{err}");
    }

    let out = lemmata(dir, "dataset split", &["--out-dir", "split", "--json"]).unwrap();
    let manifest: Value = serde_json::from_str(&out).unwrap();
    let digest = compute_schema_hash(&schema.entries);
    assert_eq!(manifest["schema_digest"], digest);
    let written = std::fs::read_to_string(dir.join("split/dataset_manifest.json")).unwrap();
    assert_eq!(serde_json::from_str::<Value>(&written).unwrap(), manifest);

    // An import moves the offsets with the text, but not past `--trajectory-format`.
    let labels = json!({"invoice": {"amount": {"start": 5, "end": 6}}});
    let row = json!({"id": "crlf", "state": "due\r\n7", "ground_truth": labels});
    std::fs::write(dir.join("rows.jsonl"), row.to_string()).unwrap();
    lemmata(dir, "dataset import", &["--output", "clean.jsonl"]).unwrap();
    let clean = std::fs::read_to_string(dir.join("clean.jsonl")).unwrap();
    let clean: Value = serde_json::from_str(&clean).unwrap();
    assert_eq!(clean["state"], "due\n7");
    let label = &clean["ground_truth"]["invoice"]["amount"];
    assert_eq!(*label, json!({"start": 4, "end": 5}));
    let turns = ["--output", "turns.jsonl", "--trajectory-format", "turns"];
    let err = lemmata(dir, "dataset import", &turns).unwrap_err();
    assert!(err.contains("row 'crlf'"), "{err}");
    assert!(!dir.join("turns.jsonl").exists());
}

#[test]
fn rank_span_and_extract_match_pytorch() {
    native::set_backend(Backend::Native);
    let root = std::env::temp_dir().join(format!("lemmata_primitives_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    for (name, fixture) in FIXTURES {
        let fixture: Value = serde_json::from_str(fixture).unwrap();
        let dir = root.join(name);
        let (base, artifacts) = (dir.join("base"), dir.join("artifacts"));
        write_files(&base, &fixture["base"]);
        write_files(&artifacts, &fixture["artifacts"]);
        std::fs::write(dir.join("schema.json"), fixture["schema"].to_string()).unwrap();
        let schema = Schema::load(&dir.join("schema.json")).unwrap();

        // `finetune prepare` gives train.py these heads and rows.
        schema.write_heads(&dir).unwrap();
        let heads = std::fs::read_to_string(dir.join("heads.json")).unwrap();
        let heads: Value = serde_json::from_str(&heads).unwrap();
        assert_eq!(heads, fixture["heads"], "{name}");
        let items: Vec<DataItem> = serde_json::from_value(fixture["rows"].clone()).unwrap();
        let rows = schema.training_rows(items.clone()).unwrap();
        let rows = serde_json::to_value(rows).unwrap();
        assert_eq!(rows, fixture["trained_rows"], "{name}");

        // The config takes the strategy from the training manifest.
        let spec = ModelSpec::resolve(base.to_str().unwrap(), Some(&artifacts)).unwrap();
        let config = ClassifierConfig::with_model_spec(&spec);
        let strategy = config.chunk_strategy;
        assert_eq!(strategy.to_string(), fixture["strategy"], "{name}");
        let loaded = native::shared_with_adapter(spec.family, &base, Some(&artifacts)).unwrap();
        let NativeModel::Direct(model) = &*loaded else {
            panic!("{name}: not a direct classifier");
        };
        let mut worst = 0.0f64;
        let mut unread = 0;
        for want in fixture["expected"].as_array().unwrap() {
            let (row, head) = (
                want["row"].as_str().unwrap(),
                want["head"].as_str().unwrap(),
            );
            let label = format!("{name}: {head} of {row}");
            let item = items.iter().find(|i| i.id == row).unwrap();
            let text = item.state_text();
            let got: Vec<f64> = match schema.heads.get(head) {
                None => {
                    let question = &schema.questions[head];
                    let request = ScoreRequest {
                        state: &text,
                        question,
                        question_id: Some(head),
                        options: &question.render_options(),
                        strategy,
                        hypothesis_template: None,
                        multi_label: false,
                    };
                    model.score_batch(&[request]).unwrap().remove(0).logits
                }
                Some(Primitive::Rank(q)) => {
                    let candidates = q.candidates(item).unwrap();
                    let texts: Vec<&str> = candidates.iter().map(|c| c.text.as_str()).collect();
                    let output = ["relevance".to_string()];
                    let ranked = model.rank(head, &output, &text, &texts, strategy);
                    ranked.unwrap().0
                }
                Some(Primitive::Span(q)) => {
                    let (tokens, _) = model.tokens(head, &q.options(), &text, strategy).unwrap();
                    let offsets: Vec<[usize; 2]> = tokens.iter().map(|t| t.span).collect();
                    assert_eq!(json!(offsets), want["offsets"], "{label}");
                    let read = tokens.iter().filter(|t| !t.logits.is_empty());
                    let gap = tokens.len() - read.clone().count();
                    assert_eq!(gap as u64, want["unread"], "{label}");
                    unread += gap;
                    match q.unit {
                        Unit::Token => read.flat_map(|t| &t.logits).map(|&z| z.into()).collect(),
                        Unit::Turn => {
                            let turns = item.evidence_units.iter();
                            let logits = turns.filter_map(|t| turn_logits(&tokens, t.char_span));
                            logits.flatten().collect()
                        }
                    }
                }
                Some(Primitive::Extract(_)) => panic!("{label}: an extract question has no head"),
            };
            let want: Vec<f64> = serde_json::from_value(want["logits"].clone()).unwrap();
            assert_eq!(got.len(), want.len(), "{label}");
            for (g, w) in got.iter().zip(&want) {
                worst = worst.max((g - w).abs());
            }
        }
        println!("{name}: the largest difference is {worst:e}, with {unread} unread tokens");
        assert!(worst < 1e-4, "{name}: {worst}");
        // The span model leaves out the middle of a long text.
        assert_eq!(unread > 0, name == "span", "{name}");

        // One call answers every question of the file, in the order of the items.
        let classifier = LayaClassifier::new(config);
        let results = schema.classify(&classifier, &items).unwrap();
        for (item, (id, result)) in items.iter().zip(&results) {
            assert_eq!(*id, item.id);
            assert!(result.answers.keys().eq(schema.entries.keys()), "{name}");
        }

        // A row without a label for a question, or candidates for it, is for another question. A
        // wrong label is counted, and not measured.
        let mut mixed = items.clone();
        mixed[0].ground_truth = None;
        mixed[0].metadata.clear();
        let ids = schema.entries.keys();
        mixed[1].ground_truth = Some(ids.map(|id| (id.clone(), json!(7))).collect());
        let results = schema.answer_labeled(&classifier, &mixed).unwrap();
        for (id, metrics) in schema.metrics(&mixed, &results) {
            assert_eq!(metrics["labeled"], items.len() - 2, "{id}: {metrics:?}");
            assert_eq!(metrics["invalid_labels"], 1, "{id}: {metrics:?}");
        }
        match name {
            "rank" => {
                let answers = schema.classify(&classifier, &items).unwrap();
                let answers = answers.iter().map(|(_, a)| json!(a));
                let ranked = |a: Value| {
                    a["answers"]["best_tool"]["ranking"]
                        .as_array()
                        .map(Vec::len)
                };
                assert_eq!(answers.map(ranked).max(), Some(Some(2)), "`top_k` is 2");
                for (command, option) in [
                    ("eval", ["--min-accuracy", "0.5"]),
                    ("eval", ["--temperature", "2"]),
                    ("classify", ["--escalate-threshold", "0.3"]),
                ] {
                    let err = lemmata(&dir, command, &option).unwrap_err();
                    assert!(err.contains("does not cover question 'best_tool'"), "{err}");
                }
            }
            "span" => {
                // The labels in another order would give each span the wrong one.
                let mut swapped = schema.clone();
                if let Some(Primitive::Span(q)) = swapped.heads.get_mut("names") {
                    q.labels.reverse();
                }
                let err = swapped.classify(&classifier, &items).unwrap_err();
                assert!(format!("{err:#}").contains("was trained for"), "{err:#}");
            }
            _ => commands_read_a_file_with_every_type(&dir, &schema, &items),
        }

        // A damaged weight gives an error, and no answer.
        if name != "extract" {
            let damaged = dir.join("damaged");
            write_files(&damaged, &fixture["artifacts"]);
            let path = damaged.join("direct_head.safetensors");
            let mut weights = std::fs::read(&path).unwrap();
            let last = weights.len() - 4;
            weights[last..].fill(0xFF); // a NaN
            std::fs::write(&path, weights).unwrap();
            let spec = ModelSpec::resolve(base.to_str().unwrap(), Some(&damaged)).unwrap();
            let classifier = LayaClassifier::new(ClassifierConfig::with_model_spec(&spec));
            let err = schema.classify(&classifier, &items).unwrap_err();
            assert!(format!("{err:#}").contains("NaN"), "{name}: {err:#}");
        }
    }
    let _ = std::fs::remove_dir_all(&root);
}
