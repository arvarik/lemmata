//! Taxonomies end to end: labels, evaluation, the dataset commands, and training.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

use lemmata::datasource::DataItem;
use lemmata::engine::eval::TaxonomyMetrics;
use lemmata::engine::{DecisionCache, EvalEngine, EvalOptions, HierarchicalRouter, LayaClassifier};
use lemmata::model::{
    Checkpoint, DecisionAnswer, DecisionResult, HierarchicalSchema, Question, QuestionType,
};
use serde_json::{Value, json};

const BANKING: &str = "schema/banking_hierarchy.json";

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("lemmata_m5_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_rows(path: &Path, rows: &[Value]) {
    let lines: Vec<String> = rows.iter().map(Value::to_string).collect();
    std::fs::write(path, lines.join("\n") + "\n").unwrap();
}

fn read_rows(path: &Path) -> Vec<Value> {
    let text = std::fs::read_to_string(path).unwrap();
    text.lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

/// Runs `lemmata` with the mock model: whether it succeeded, its stdout, and its stderr.
fn run(args: &[&str]) -> (bool, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .env("LEMMATA_BACKEND", "mock")
        .args(args)
        .output()
        .unwrap();
    let text = |bytes| String::from_utf8(bytes).unwrap();
    (out.status.success(), text(out.stdout), text(out.stderr))
}

/// The stdout of a command that must succeed.
fn lemmata(args: &[&str]) -> String {
    let (ok, out, err) = run(args);
    assert!(ok, "{args:?}: {err}");
    out
}

#[test]
fn a_label_column_never_reaches_the_model() {
    let dir = temp_dir("labels");
    let file = dir.join("rows.jsonl");
    let text = "my debit card was stolen";
    write_rows(
        &file,
        &[
            json!({"id": "a", "text": text, "target_coarse": "cards", "label_fine": "lost_or_stolen"}),
        ],
    );
    let file = file.to_str().unwrap();
    let out = lemmata(&[
        "taxonomy", "run", "-s", BANKING, "-f", file, "--format", "jsonl",
    ]);
    let row: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(row["input_text"], text);
}

#[test]
fn hierarchical_metrics_match_a_hand_computed_case() {
    let leaves: BTreeMap<String, Vec<String>> = ["a/x", "a/y", "b", "c/d/z"]
        .into_iter()
        .map(|leaf| {
            (
                leaf.to_string(),
                leaf.split('/').map(String::from).collect(),
            )
        })
        .collect();
    let question = Question::new_choice("Which topic?", leaves.keys().cloned().collect());
    let questions = BTreeMap::from([("taxonomy".to_string(), question)]);
    let (mut items, mut results) = (Vec::new(), Vec::new());
    for (i, (gold, predicted, score)) in [
        ("a/x", "a/x", 0.9),
        ("a/x", "a/y", 0.6),
        ("c/d/z", "a/y", 0.4),
        ("b", "c/d/z", 0.2),
    ]
    .into_iter()
    .enumerate()
    {
        let labels = BTreeMap::from([("taxonomy".to_string(), json!(gold))]);
        let item = DataItem::new(i.to_string(), json!(format!("text {i}")), "test");
        items.push(item.with_ground_truth(labels));
        let answer = DecisionAnswer {
            qtype: QuestionType::Choice,
            choice: Some(predicted.to_string()),
            selected_labels: None,
            score: None,
            noul: None,
            confidence: score,
            probabilities: leaves.keys().map(|l| (l.clone(), 0.25)).collect(),
            act_probability: None,
            logits: None,
            evidence: None,
            ..Default::default()
        };
        let result = DecisionResult {
            model: "m".into(),
            answers: BTreeMap::from([("taxonomy".to_string(), answer)]),
            input_tokens: 1,
            latency_ms: 1.0,
        };
        results.push((i.to_string(), result));
    }
    let classifier = LayaClassifier::with_checkpoint(Checkpoint::English);
    let evaluation = EvalEngine::new(&classifier, EvalOptions::default())
        .evaluate_results(&items, &questions, &results)
        .unwrap();
    let m = TaxonomyMetrics::measure(&evaluation.predictions, &leaves, 0.5).unwrap();

    // Labels in common: 2 + 1 + 0 + 0. Predicted: 2 + 2 + 2 + 3. Gold: 2 + 2 + 3 + 1.
    let close = |got: Option<f64>, want: f64| assert!((got.unwrap() - want).abs() < 1e-12);
    assert_eq!(m.items, 4);
    close(m.hierarchical_precision, 3.0 / 9.0);
    close(m.hierarchical_recall, 3.0 / 8.0);
    close(m.hierarchical_f1, 6.0 / 17.0);
    close(m.exact_match, 0.25);
    close(m.avg_path_score, 0.525);
    close(m.escalation_rate, 0.5);
    close(m.kept_accuracy, 0.5);
    let depths: Vec<_> = m
        .depths
        .iter()
        .map(|d| (d.depth, d.items, d.accuracy))
        .collect();
    assert_eq!(depths, [(1, 4, 0.5), (2, 3, 1.0 / 3.0), (3, 1, 0.0)]);
}

#[test]
fn taxonomy_eval_reads_paths_and_level_maps() {
    let dir = temp_dir("eval");
    let file = dir.join("gold.jsonl");
    let card = "My debit card was stolen while traveling in London, please cancel it immediately to prevent fraud.";
    let wire = "I sent an international wire transfer 3 days ago but the recipient says funds have not arrived yet.";
    let login = "I noticed an unauthorized login attempt from an unknown device in an unfamiliar country. My password might be compromised.";
    write_rows(
        &file,
        &[
            json!({"id": "path", "text": card, "label": "cards/lost_or_stolen"}),
            json!({"id": "map", "text": wire, "label": {"coarse": "transfers", "fine": "wire_delay"}}),
            json!({"id": "nodes", "text": wire, "ground_truth": {"coarse": "transfers", "transfers": "wire_delay"}}),
            json!({"id": "columns", "text": card, "target_coarse": "cards", "gt_fine": "lost_or_stolen"}),
            json!({"id": "leaf", "text": login, "label": "security"}),
            // Right down to depth 1 only.
            json!({"id": "near", "text": card, "label": "cards/pin_change"}),
            // These cannot be judged: no such path, a map that contradicts itself, and half a path.
            json!({"id": "typo", "text": card, "label": "cards/lost"}),
            json!({"id": "contradiction", "text": card, "label": {"coarse": "cards", "fine": "wire_delay"}}),
            json!({"id": "half", "text": card, "label": "cards"}),
            json!({"id": "none", "text": card}),
        ],
    );
    let file = file.to_str().unwrap();
    let out = lemmata(&["taxonomy", "eval", "-s", BANKING, "-f", file, "--json"]);
    let report: Value = serde_json::from_str(&out).unwrap();
    let paths = &report["taxonomy"];
    assert_eq!(paths["items"], 6, "{report:#}");
    assert_eq!(report["invalid_label_count"], 3, "{report:#}");
    assert_eq!(report["unlabelled"], 1);
    // 11 labels on the gold paths and on the predicted ones, and one of them differs.
    let f1 = paths["hierarchical_f1"].as_f64().unwrap();
    assert!((f1 - 10.0 / 11.0).abs() < 1e-12, "{paths:#}");
    assert_eq!(
        paths["depths"][0],
        json!({"depth": 1, "items": 6, "accuracy": 1.0})
    );
    assert_eq!(
        paths["depths"][1],
        json!({"depth": 2, "items": 5, "accuracy": 0.8})
    );
    assert_eq!(paths["exact_match"], report["accuracy"]);
    let table = lemmata(&["taxonomy", "eval", "-s", BANKING, "-f", file]);
    assert!(table.contains("Hierarchical F1"), "{table}");
}

#[test]
fn the_path_score_does_not_fall_with_depth() {
    let run = |flags: &[&str]| -> Value {
        let text = "My debit card was stolen while traveling in London";
        let mut args = vec![
            "taxonomy", "run", "-s", BANKING, "-t", text, "--format", "jsonl",
        ];
        args.extend(flags);
        serde_json::from_str(lemmata(&args).trim()).unwrap()
    };
    let of = |row: &Value, field: &str| row[field].as_f64().unwrap();
    let mean = run(&[]);
    assert_eq!(mean["path"].as_array().unwrap().len(), 2);
    let product = of(&mean, "compound_confidence");
    assert!(
        (of(&mean, "path_score") - product.sqrt()).abs() < 2e-4,
        "{mean}"
    );
    let raw = run(&["--raw-path-product"]);
    assert_eq!(of(&raw, "path_score"), product);
    // A threshold between the two escalates the item only with the old score.
    let between = ((product + of(&mean, "path_score")) / 2.0).to_string();
    let threshold = ["--path-threshold", between.as_str()];
    assert_eq!(run(&threshold)["escalated"], false);
    let old = [&threshold[..], &["--raw-path-product"]].concat();
    assert_eq!(run(&old)["escalated"], true);
}

#[test]
fn a_taxonomy_benchmark_warms_up_first() {
    let schema = HierarchicalSchema::load_from_file(BANKING).unwrap();
    let cache = Arc::new(Mutex::new(DecisionCache::in_memory()));
    let router =
        HierarchicalRouter::new(schema, LayaClassifier::with_checkpoint(Checkpoint::English))
            .with_cache(cache.clone());
    let items = [DataItem::new("1", json!("my card was stolen"), "test")];
    let result = router.benchmark(&items, 1).unwrap();
    assert_eq!(result.total_samples, 1);
    // An untimed pass has asked every question of the timed one.
    assert_eq!(result.avg_coarse_latency_ms, 0.0);
    assert!(cache.lock().unwrap().stats().hits > 0);
}

#[test]
fn an_import_gives_each_node_on_the_path_its_label() {
    let dir = temp_dir("import");
    let (raw, out) = (dir.join("raw.jsonl"), dir.join("items.jsonl"));
    write_rows(
        &raw,
        &[
            // `cards` is the name of a node, and here an input.
            json!({"id": "path", "text": "a", "label": "cards/lost_or_stolen", "cards": "visa"}),
            json!({"id": "columns", "text": "b", "coarse": "Transfers", "fine": "wire_delay"}),
            json!({"id": "map", "text": "c", "ground_truth": {"Coarse": "cards", "Fine": "pin_change"}}),
            // The row does not reach `transfers`, so that label teaches nothing.
            json!({"id": "wide", "text": "d", "gt_coarse": "cards", "gt_cards": "pin_change", "gt_transfers": "wire_delay"}),
            json!({"id": "leaf", "text": "e", "label": "security"}),
            json!({"id": "short", "text": "f", "label": "beneficiary"}),
            json!({"id": "typo", "text": "g", "label": "cards/lost"}),
        ],
    );
    let (raw, out) = (raw.to_str().unwrap(), out.to_str().unwrap());
    let import = ["dataset", "import", "-f", raw, "-s", BANKING, "-o", out];
    let (ok, report, err) = run(&import);
    assert!(ok, "{err}");
    assert!(
        err.contains("'typo': 'cards' has no option 'lost'"),
        "expected import warning on stderr:\nstdout:\n{report}\nstderr:\n{err}"
    );
    let rows = read_rows(Path::new(out));
    let labels: Vec<&Value> = rows.iter().map(|r| &r["ground_truth"]).collect();
    let pin = json!({"coarse": "cards", "cards": "pin_change"});
    assert_eq!(
        labels,
        [
            &json!({"coarse": "cards", "cards": "lost_or_stolen"}),
            &json!({"coarse": "transfers", "transfers": "wire_delay"}),
            &pin,
            &pin,
            &json!({"coarse": "security"}),
            &json!({"coarse": "transfers", "transfers": "beneficiary"}),
            &json!({"taxonomy": "cards/lost"}),
        ]
    );
    assert_eq!(rows[0]["state"], json!({"text": "a", "cards": "visa"}));
    assert_eq!(rows[1]["state"], "b");

    let (ok, _, err) = run(&[&import[..], &["--strict"]].concat());
    assert!(!ok && err.contains("'cards' has no option 'lost'"), "{err}");
}

#[test]
fn the_data_doctor_reads_the_labels_of_every_level() {
    let dir = temp_dir("doctor");
    let (raw, out) = (dir.join("raw.jsonl"), dir.join("clean.jsonl"));
    write_rows(
        &raw,
        &[
            json!({"id": "levels", "text": "a thief has my debit card", "coarse": "cards", "fine": "lost_or_stolen"}),
            json!({"id": "path", "text": "please give me a new pin", "label": "cards/pin_change"}),
            json!({"id": "typo", "text": "where is the money I sent", "label": "transfers/wire"}),
            json!({"id": "input", "text": "a second one", "cards": 2, "label": "cards"}),
        ],
    );
    let (raw, out) = (raw.to_str().unwrap(), out.to_str().unwrap());
    let (ok, report, err) = run(&[
        "dataset", "doctor", "-f", raw, "-s", BANKING, "--fix", "--out", out,
    ]);
    assert!(ok, "{err}");
    let rows = read_rows(Path::new(out));
    let of = |key: &str| -> Vec<Value> { rows.iter().map(|r| r[key].clone()).collect() };
    // A `fine` column in the state would show the model the answer.
    let states = [
        json!("a thief has my debit card"),
        json!("please give me a new pin"),
        json!("where is the money I sent"),
        json!({"text": "a second one", "cards": 2}),
    ];
    assert_eq!(of("state"), states);
    assert_eq!(
        of("ground_truth"),
        [
            json!({"coarse": "cards", "cards": "lost_or_stolen"}),
            json!({"coarse": "cards", "cards": "pin_change"}),
            json!({"taxonomy": "transfers/wire"}),
            json!({"coarse": "cards"}),
        ]
    );
    assert!(
        err.contains("no path through the taxonomy"),
        "expected unfixed taxonomy warning on stderr:\nstdout:\n{report}\nstderr:\n{err}"
    );
}

#[test]
fn every_label_of_a_row_counts_or_is_told() {
    let dir = temp_dir("mixed");
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (raw, tree, out) = (path("raw.jsonl"), path("tree.json"), path("out.jsonl"));
    let fixed = path("fixed.jsonl");
    let schema = r#"{
        "coarse": {"type": "choice", "instructions": "Topic?", "criteria": ["cards", "transfers", "other"]},
        "branches": {
            "cards": {"type": "choice", "instructions": "Which?", "criteria": ["lost", "none", "fee"]},
            "transfers": {"type": "choice", "instructions": "Which?", "criteria": ["late", "fee"]}
        }
    }"#;
    std::fs::write(&tree, schema).unwrap();
    // `none` is an option here, and no missing label. A teacher answers every node, which is no
    // contradiction. The last five rows contradict themselves, or do not say which node they mean.
    let rows = r#"{"text": "a thief", "coarse": "cards", "fine": "none"}
{"text": "my new pin", "coarse": "cards", "label": "lost"}
{"text": "send it", "gt_coarse": "cards", "label": "cards/lost"}
{"text": "this charge", "coarse": "cards", "fine": "lost", "label": "cards/lost"}
{"text": "why pay", "coarse": "transfers", "label": "fee"}
{"text": "the weather", "coarse": "other", "fine": "other"}
{"text": "where is it", "fine": "late"}
{"text": "how long", "label": "transfers/late", "ground_truth": {"coarse": "transfers"}}
{"text": "it is gone", "gt_coarse": "cards", "gt_cards": "lost"}
{"text": "ask her", "ground_truth": {"coarse": "cards", "cards": "fee", "transfers": "late"}}
{"text": "by mistake", "gt_coarse": "transfers", "gt_cards": "lost"}
{"text": "good day", "coarse": "other", "fine": "lost"}
{"text": "any news", "coarse": "cards", "label": "transfers/late"}
{"text": "so much", "ground_truth": {"fine": "fee"}}
{"text": "two topics", "coarse": ["cards"]}"#;
    std::fs::write(&raw, rows).unwrap();
    let labels = [
        json!({"coarse": "cards", "cards": "none"}),
        json!({"coarse": "cards", "cards": "lost"}),
        json!({"coarse": "cards", "cards": "lost"}),
        json!({"coarse": "cards", "cards": "lost"}),
        json!({"coarse": "transfers", "transfers": "fee"}),
        json!({"coarse": "other"}),
        json!({"coarse": "transfers", "transfers": "late"}),
        json!({"coarse": "transfers", "transfers": "late"}),
        json!({"coarse": "cards", "cards": "lost"}),
        json!({"coarse": "cards", "cards": "fee"}),
        json!({"coarse": "transfers"}),
        json!({"coarse": "other", "fine": "lost"}),
        json!({"coarse": "cards", "taxonomy": "transfers/late"}),
        json!({"fine": "fee"}),
        json!({"coarse": ["cards"]}),
    ];
    let written = |file: &str| -> Vec<Value> {
        let rows = read_rows(Path::new(file)).into_iter();
        rows.map(|mut r| r["ground_truth"].take()).collect()
    };

    let (ok, told, err) = run(&["dataset", "import", "-f", &raw, "-s", &tree, "-o", &out]);
    assert!(ok, "{err}");
    assert!(
        err.contains("5 item(s) with labels that disagree"),
        "expected import warning on stderr:\nstdout:\n{told}\nstderr:\n{err}"
    );
    assert_eq!(written(&out), labels);

    let doctor = [
        "dataset", "doctor", "-f", &raw, "-s", &tree, "--fix", "--out", &fixed,
    ];
    let (ok, told, err) = run(&doctor);
    assert!(ok, "{err}");
    assert!(
        err.contains("under 'fine'") && err.contains("under 'taxonomy'"),
        "expected doctor warnings on stderr:\nstdout:\n{told}\nstderr:\n{err}"
    );
    assert!(
        !told.contains("labels of no question") && !err.contains("labels of no question"),
        "stdout:\n{told}\nstderr:\n{err}"
    );
    assert_eq!(told.matches("LABEL_OFF_PATH").count(), 1, "{told}");
    assert_eq!(written(&fixed), labels);
}

/// A name that holds a colon is one name: `api:limits` has no branch when only `api:billing` has one.
#[test]
fn a_branch_belongs_to_one_option() {
    let dir = temp_dir("colon");
    let [tree, rows] = ["tree.json", "rows.jsonl"].map(|file| dir.join(file));
    let labels = [
        ("quota", "api:limits"),
        ("invoices money back", "api:billing/refund"),
        ("browser slow", "web/slow"),
    ];
    write_rows(
        &rows,
        &labels.map(|(text, label)| json!({"text": text, "label": label})),
    );
    let [tree, rows] = [&tree, &rows].map(|path| path.to_str().unwrap());
    let node =
        |options: Value| json!({"type": "choice", "instructions": "Which?", "criteria": options});
    let write = |key: &str| {
        let options = json!({"api:billing": "invoices", "api:limits": "quota", "web": "browser"});
        let schema = json!({"coarse": node(options), "branches": {
            (key): node(json!({"refund": "money back", "document": "a copy"})),
            "web: another description": node(json!(["slow", "down"])),
        }});
        std::fs::write(tree, schema.to_string()).unwrap();
    };
    for key in ["api:billing", "API:Billing", "api:billing: other words"] {
        write(key);
        let shown = lemmata(&["taxonomy", "show", "-s", tree]);
        assert!(shown.contains("Total Leaf Classes: 5"), "{key}: {shown}");
        let report = lemmata(&["taxonomy", "eval", "-s", tree, "-f", rows, "--json"]);
        let report: Value = serde_json::from_str(&report).unwrap();
        assert_eq!(report["taxonomy"]["exact_match"], 1.0, "{key}: {report}");
    }
    // Two options begin with `api`, so this key names neither.
    write("api");
    let (_, _, err) = run(&["taxonomy", "validate", "-s", tree]);
    assert!(
        err.contains("'api' does not match any coarse option"),
        "{err}"
    );
}

/// A file with one column for each question, as a flat schema takes it. One wrong value does not
/// make a column with labels an input.
#[test]
fn a_column_with_the_labels_of_a_node_never_reaches_the_model() {
    let dir = temp_dir("columns");
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let csv = path("rows.csv");
    let rows = "id,text,coarse,cards,transfers\n\
                a,a thief,cards,Lost_Or_Stolen,\n\
                b,any news,transfers,,wire_delay\n\
                c,who is there,security,,\n\
                d,how long,transfers,,wire_dely\n";
    std::fs::write(&csv, rows).unwrap();
    let (out, fixed) = (path("out.jsonl"), path("fixed.jsonl"));
    lemmata(&["dataset", "import", "-f", &csv, "-s", BANKING, "-o", &out]);
    lemmata(&[
        "dataset", "doctor", "-f", &csv, "-s", BANKING, "--fix", "--out", &fixed,
    ]);
    for (file, last) in [(out, "wire_dely"), (fixed, "wire_delay")] {
        let rows = read_rows(Path::new(&file)).into_iter();
        let read: Vec<Value> = rows
            .map(|r| json!([r["state"], r["ground_truth"]]))
            .collect();
        let expected = json!([
            ["a thief", {"coarse": "cards", "cards": "lost_or_stolen"}],
            ["any news", {"coarse": "transfers", "transfers": "wire_delay"}],
            ["who is there", {"coarse": "security"}],
            ["how long", {"coarse": "transfers", "transfers": last}],
        ]);
        assert_eq!(json!(read), expected, "{file}");
    }

    // A number of cards is no label. The user reads that the model sees it.
    let rows = "id,text,coarse,cards\na,a thief,cards,2\nb,any news,transfers,0\nc,hi,security,\n";
    std::fs::write(&csv, rows).unwrap();
    let out = path("inputs.jsonl");
    let (ok, told, err) = run(&["dataset", "import", "-f", &csv, "-s", BANKING, "-o", &out]);
    assert!(ok, "{err}");
    assert!(
        err.contains(r#"{"cards"} have the name of a question, but none of its options"#),
        "expected import warning on stderr:\nstdout:\n{told}\nstderr:\n{err}"
    );
    let first = read_rows(Path::new(&out)).remove(0);
    assert_eq!(first["state"], json!({"text": "a thief", "cards": "2"}));
    assert_eq!(first["ground_truth"], json!({"coarse": "cards"}));
    let (_, told, _) = run(&["dataset", "doctor", "-f", &csv, "-s", BANKING]);
    assert!(!told.contains("TARGET_KEY_IN_STATE"), "{told}");

    // `verify` finds the labels that another tool left in the text.
    let row = |id: &str, cards: &str| json!({"id": id, "state": {"text": id, "cards": cards}, "ground_truth": {"coarse": "cards"}});
    for (cards, leaks) in [("pin_change", true), ("2", false)] {
        write_rows(&dir.join("train.jsonl"), &[row("a thief", cards)]);
        write_rows(&dir.join("test.jsonl"), &[row("any news", cards)]);
        let split = dir.to_str().unwrap();
        let (_, told, _) = run(&["dataset", "verify", "--split-dir", split, "-s", BANKING]);
        assert_eq!(told.contains("TARGET_KEY_IN_STATE"), leaks, "{told}");
    }
}

/// The questions of a taxonomy as a flat map say nothing of its levels. `taxonomy` would read the
/// first one alone.
#[test]
fn no_command_takes_or_writes_a_taxonomy_as_one_level() {
    let dir = temp_dir("flat");
    let out = dir.join("out.json");
    let out = out.to_str().unwrap();
    let (ok, _, told) = run(&["schema", "optimize", "-s", BANKING, "-o", out]);
    assert!(!ok && told.contains("is a taxonomy"), "{told}");
    assert!(!Path::new(out).exists());

    let questions = lemmata::load_questions_from_file(Path::new(BANKING)).unwrap();
    std::fs::write(out, json!(questions).to_string()).unwrap();
    let (ok, _, told) = run(&["taxonomy", "run", "-s", out, "--text", "a thief"]);
    assert!(!ok && told.contains("`branches`"), "{told}");
    // The other commands read it as what it is, and say so: a flat schema can look like it.
    for (schema, says) in [(out, true), (BANKING, false)] {
        let (ok, _, told) = run(&["classify", "-s", schema, "--text", "a thief"]);
        assert!(ok, "{told}");
        assert_eq!(told.contains("is read as a taxonomy"), says, "{told}");
    }
    // Two ordinary questions, and one is called `coarse`.
    let flat = json!({"coarse": questions["cards"], "fine": questions["transfers"]});
    std::fs::write(out, flat.to_string()).unwrap();
    lemmata(&["taxonomy", "run", "-s", out, "--text", "a thief"]);
}

/// `rows` texts that share few words, each with `label`.
fn labelled(label: &str, rows: usize) -> impl Iterator<Item = Value> {
    let label = label.to_string();
    (0..rows).map(move |i| {
        let words = (0..12).map(|w| format!("{:x}", (i * 31 + w * 7 + 1) * (label.len() + w + 3)));
        let text = words.collect::<Vec<_>>().join(" ");
        json!({"id": format!("{label}-{i}"), "text": format!("{label} {text}"), "label": label})
    })
}

#[test]
fn a_split_keeps_the_leaves_in_proportion() {
    let dir = temp_dir("split");
    let (file, splits) = (dir.join("items.jsonl"), dir.join("splits"));
    let leaves = [
        ("cards/lost_or_stolen", 40),
        ("cards/pin_change", 20),
        ("cards/card_activation", 2),
        ("transfers/wire_delay", 30),
        ("transfers/transfer_limit", 10),
        ("security", 20),
    ];
    let rows: Vec<Value> = leaves.iter().flat_map(|(l, n)| labelled(l, *n)).collect();
    write_rows(&file, &rows);
    let (file, out) = (file.to_str().unwrap(), splits.to_str().unwrap());
    lemmata(&[
        "dataset",
        "split",
        "-f",
        file,
        "-s",
        BANKING,
        "-o",
        out,
        "--ratios",
        "0.6,0.2,0.2",
    ]);
    let share = |split: &str, node: &str, label: &str| {
        let rows = read_rows(&splits.join(format!("{split}.jsonl")));
        rows.iter()
            .filter(|r| r["ground_truth"][node] == label)
            .count()
    };
    for (split, ratio) in [("train", 0.6), ("val", 0.2), ("test", 0.2)] {
        for (leaf, rows) in leaves.iter().filter(|(_, rows)| *rows >= 10) {
            let (node, label) = leaf.split_once('/').unwrap_or(("coarse", leaf));
            let (got, want) = (share(split, node, label) as f64, ratio * *rows as f64);
            assert!(
                (got - want).abs() <= 1.0,
                "{split} {leaf}: {got}, not {want}"
            );
        }
        // The two rows of the rare leaf go where `cards` as a whole has room.
        let (got, want) = (share(split, "coarse", "cards") as f64, ratio * 62.0);
        assert!(
            (got - want).abs() <= 1.5,
            "{split} cards: {got}, not {want}"
        );
    }
    assert!(share("train", "cards", "card_activation") > 0);
}

#[test]
fn verify_expects_a_label_only_on_the_nodes_of_the_path() {
    let dir = temp_dir("verify");
    let file = dir.join("items.jsonl");
    let mut rows: Vec<Value> = [
        ("cards/lost_or_stolen", 20),
        ("cards/pin_change", 20),
        ("cards/card_activation", 20),
        ("transfers/wire_delay", 20),
        ("transfers/transfer_limit", 20),
        ("transfers/beneficiary", 20),
        ("security", 20),
    ]
    .iter()
    .flat_map(|(label, n)| labelled(label, *n))
    .collect();
    let partial = |rows: &[Value]| -> Vec<String> {
        write_rows(&file, rows);
        let path = file.to_str().unwrap();
        let out = lemmata(&["dataset", "verify", "-f", path, "-s", BANKING, "--json"]);
        let report: Value = serde_json::from_str(&out).unwrap();
        let findings = report["findings"].as_array().unwrap().iter();
        findings
            .filter(|f| f["code"] == "PARTIAL_GROUND_TRUTH")
            .map(|f| f["message"].as_str().unwrap().to_string())
            .collect()
    };
    assert_eq!(partial(&rows), Vec::<String>::new());
    // This label ends above its leaf.
    rows[0]["label"] = json!("cards");
    let found = partial(&rows);
    assert_eq!(found.len(), 1);
    assert!(
        found[0].contains("'cards' is labeled on 59/60 items"),
        "{found:?}"
    );
}

#[test]
fn a_training_row_weighs_the_same_at_every_depth() {
    let dir = temp_dir("prepare");
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let choice =
        |options: Value| json!({"type": "choice", "instructions": "?", "criteria": options});
    let deep =
        json!({"coarse": choice(json!(["d", "e"])), "branches": {"d": choice(json!(["y", "z"]))}});
    let tree = json!({
        "coarse": choice(json!(["a", "b", "c"])),
        "branches": {"a": choice(json!(["w", "x"])), "c": deep},
    });
    std::fs::write(path("tree.json"), tree.to_string()).unwrap();
    let flat = json!({"coarse": choice(json!(["a", "b", "c"]))});
    std::fs::write(path("flat.json"), flat.to_string()).unwrap();
    for split in ["train", "val", "test"] {
        let row = |label| json!({"text": format!("{split} {label}"), "label": label});
        let rows = ["b", "a/x", "c/d/z"].map(row);
        write_rows(&dir.join(split).with_extension("jsonl"), &rows);
    }
    std::fs::copy(path("train.jsonl"), path("leaked.jsonl")).unwrap();
    let prepare = |schema: &str, forbidden: &str, more: &[&str]| {
        let args = [
            ["-c", "eurobert"],
            ["--train", &path("train.jsonl")],
            ["--val", &path("val.jsonl")],
            ["--forbid-test", &path(forbidden)],
            ["--schema", &path(schema)],
            ["--out", &path("out")],
        ];
        run(&[&["finetune", "prepare"][..], args.as_flattened(), more].concat())
    };
    let bundle = |file: &str| dir.join("out/bundle").join(file);
    let trained = || -> Vec<(Value, Value)> {
        let rows = read_rows(&bundle("data/train.jsonl"));
        rows.iter()
            .map(|r| {
                (
                    r["ground_truth"].clone(),
                    r["metadata"]["taxonomy_weights"].clone(),
                )
            })
            .collect()
    };

    let (ok, _, err) = prepare("tree.json", "test.jsonl", &[]);
    assert!(ok, "{err}");
    // A node that a row does not reach has no label, so it gives no example.
    let labels = [
        json!({"coarse": "b"}),
        json!({"coarse": "a", "a": "x"}),
        json!({"coarse": "c", "c": "d", "c/d": "z"}),
    ];
    let third = 1.0 / 3.0;
    let shares = [
        json!({"coarse": 1.0}),
        json!({"coarse": 0.5, "a": 0.5}),
        json!({"coarse": third, "c": third, "c/d": third}),
    ];
    assert_eq!(
        trained(),
        labels.clone().into_iter().zip(shares).collect::<Vec<_>>()
    );
    let nodes: Value =
        serde_json::from_str(&std::fs::read_to_string(bundle("schema.json")).unwrap()).unwrap();
    assert_eq!(
        nodes.as_object().unwrap().keys().collect::<Vec<_>>(),
        ["a", "c", "c/d", "coarse"]
    );

    let (ok, _, err) = prepare(
        "tree.json",
        "test.jsonl",
        &["--taxonomy-depth-weights", "3,1"],
    );
    assert!(ok, "{err}");
    let weights = [
        json!({"coarse": 3.0}),
        json!({"coarse": 3.0, "a": 1.0}),
        json!({"coarse": 3.0, "c": 1.0, "c/d": 1.0}),
    ];
    assert_eq!(
        trained(),
        labels.into_iter().zip(weights).collect::<Vec<_>>()
    );

    for (schema, forbidden, weights, why) in [
        ("tree.json", "leaked.jsonl", "1", "collisions found"),
        ("tree.json", "test.jsonl", "0,0", "at least one above 0"),
        ("tree.json", "test.jsonl", "1,-1", "numbers from 0 up"),
        ("flat.json", "test.jsonl", "2", "needs a taxonomy"),
    ] {
        let (ok, _, err) = prepare(schema, forbidden, &["--taxonomy-depth-weights", weights]);
        assert!(
            !ok && err.contains(why),
            "{schema} {forbidden} {weights}: {err}"
        );
    }
}
