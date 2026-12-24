//! `dataset doctor`: the planted flaws that it finds and repairs, what it leaves alone, and what
//! it refuses to do.
//!
//! The tests with a real model need its weights in `models/`, so they skip on CI. The label-noise
//! test also needs a GPU: `LEMMATA_DEVICE=cuda` or `metal`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use lemmata::datasource::DataItem;
use lemmata::engine::dataset::{
    DatasetImporter, DeterministicRng, ImportConfig, ImportSource, compute_state_merkle_sha256,
    file_sha256_hex, read_dataset_items,
};
use lemmata::engine::doctor::{
    self, CONFLICTS_FILE, ConflictPolicy, DoctorOptions, DoctorReport, REPORT_FILE, SUSPECTS_FILE,
};
use lemmata::model::native::{Backend, native_available, runs_on_gpu, set_backend};
use lemmata::model::{Checkpoint, ChunkStrategy, ModelSpec, Question};
use serde_json::{Value, json};

/// A folder for one test, removed at its end.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let nanos = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        let name = format!("lemmata_doctor_{name}_{}_{nanos}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn write(&self, name: &str, bytes: impl AsRef<[u8]>) -> PathBuf {
        let path = self.0.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, bytes).unwrap();
        path
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn schema() -> BTreeMap<String, Question> {
    serde_json::from_value(json!({
        "department": {
            "type": "choice",
            "instructions": "Which team answers this ticket?",
            "criteria": {
                "billing": "invoices, charges, refunds",
                "technical": "errors, crashes, outages",
                "account": "login, profile, access",
            },
        },
        "urgency": {
            "type": "score",
            "instructions": "How urgent is this ticket?",
            "criteria": ["it can wait", "this week", "now"],
        },
        "needs_human": { "type": "noul", "instructions": "Does a person have to answer?" },
    }))
    .unwrap()
}

/// Options for `--fix` of `file` into `out/clean.jsonl`.
fn fix(dir: &Dir, file: &Path) -> DoctorOptions {
    DoctorOptions {
        fix: true,
        out: Some(dir.0.join("out/clean.jsonl")),
        ..DoctorOptions::new(file)
    }
}

fn run(opts: &DoctorOptions) -> (DoctorReport, Vec<Value>) {
    let report = doctor::run(opts, &schema()).unwrap();
    let rows = opts.out.as_ref().map(|out| lines(out)).unwrap_or_default();
    (report, rows)
}

fn lines(path: &Path) -> Vec<Value> {
    let text = fs::read_to_string(path).unwrap();
    text.lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn jsonl(rows: &[Value]) -> String {
    rows.iter().map(|row| format!("{row}\n")).collect()
}

fn refusal(opts: &DoctorOptions) -> String {
    format!("{:#}", doctor::run(opts, &schema()).unwrap_err())
}

/// Each repair as `row rule field`.
fn repairs(report: &DoctorReport) -> Vec<String> {
    report
        .repairs
        .iter()
        .map(|r| format!("{} {} {}", r.row, r.rule, r.field))
        .collect()
}

fn codes(report: &DoctorReport) -> BTreeSet<&str> {
    report.findings.iter().map(|f| f.code.as_str()).collect()
}

/// A second `--fix` on the output repairs nothing and writes the same bytes.
fn assert_stable(dir: &Dir, opts: &DoctorOptions) {
    let clean = opts.out.clone().unwrap();
    let again = DoctorOptions {
        out: Some(dir.0.join("again/clean.jsonl")),
        ..fix(dir, &clean)
    };
    let (report, _) = run(&again);
    assert_eq!(repairs(&report), Vec::<String>::new());
    assert_eq!(
        fs::read(&clean).unwrap(),
        fs::read(again.out.unwrap()).unwrap()
    );
}

#[test]
fn a_latin1_csv_is_repaired_and_every_change_is_in_the_report() {
    let dir = Dir::new("csv");
    let csv = "\
ticket,message,department,urgency,needs_human
a,Le café est payé deux fois sur ma facture de mars,Billing ,1,yes
b,The app crashes when I open the settings page,tecnical,3,no
c,I cannot log in since the reset of my password,ACCOUNT,2,no
d,The export stops at half of the file every time,technical,3,no
d,Please send me the invoice for the last quarter,billing,1,no
e,\"   \",billing,1,no
f,Where can I see the tax on my receipt for May,sales,2,NaN
g,My second factor code is not accepted any more,account,3,yes
h,My second factor code is not accepted any more,technical,3,yes
";
    let latin1: Vec<u8> = csv
        .chars()
        .map(|c| u8::try_from(u32::from(c)).unwrap())
        .collect();
    let file = dir.write("raw.csv", &latin1);
    let mut opts = fix(&dir, &file);
    opts.id_col = Some("ticket".into());
    let (report, rows) = run(&opts);

    // A CSV file has text only, so each "yes" and each "2" is an answer in another form.
    let (forms, others): (Vec<String>, Vec<String>) = repairs(&report)
        .into_iter()
        .partition(|r| r.contains("label_form"));
    assert_eq!(forms.len(), 17, "{forms:?}");
    assert_eq!(
        others,
        [
            "2 invalid_utf8 state.message",
            "6 duplicate_id id",
            "2 label_spelling ground_truth.department",
            "3 label_typo ground_truth.department",
            "4 label_spelling ground_truth.department",
            "8 label_placeholder ground_truth.needs_human",
            "2 score_offset ground_truth.urgency",
            "3 score_offset ground_truth.urgency",
            "4 score_offset ground_truth.urgency",
            "5 score_offset ground_truth.urgency",
            "6 score_offset ground_truth.urgency",
            "7 score_offset ground_truth.urgency",
            "8 score_offset ground_truth.urgency",
            "9 score_offset ground_truth.urgency",
            "10 score_offset ground_truth.urgency",
            "7 empty_state row",
            "9 conflict_moved row",
            "10 conflict_moved row",
        ]
    );
    let clean: Vec<(&str, &str, &Value)> = rows
        .iter()
        .map(|r| {
            let text = r["state"]["message"].as_str().or(r["state"].as_str());
            (r["id"].as_str().unwrap(), text.unwrap(), &r["ground_truth"])
        })
        .collect();
    let labels = |d: &str, u: u8, n: bool| json!({"department": d, "needs_human": n, "urgency": u});
    assert_eq!(
        clean,
        [
            (
                "a",
                "Le café est payé deux fois sur ma facture de mars",
                &labels("billing", 0, true)
            ),
            (
                "b",
                "The app crashes when I open the settings page",
                &labels("technical", 2, false)
            ),
            (
                "c",
                "I cannot log in since the reset of my password",
                &labels("account", 1, false)
            ),
            (
                "d",
                "The export stops at half of the file every time",
                &labels("technical", 2, false)
            ),
            (
                "d#1",
                "Please send me the invoice for the last quarter",
                &labels("billing", 0, false)
            ),
            // No option is close to `sales`, so it is reported and stays.
            (
                "f",
                "Where can I see the tax on my receipt for May",
                &json!({"department": "sales", "urgency": 1})
            ),
        ]
    );
    let unknown = report
        .findings
        .iter()
        .find(|f| f.code == "OOV_CHOICE_LABEL")
        .unwrap();
    assert!(
        unknown.message.contains("\"sales\" (1)") && !unknown.fixable,
        "{unknown:?}"
    );

    // The report says what each value was, and which files these are.
    let first = &report.repairs[0];
    assert_eq!(
        (&first.before, &first.after),
        (
            &json!("Le caf\u{FFFD} est pay\u{FFFD} deux fois sur ma facture de mars"),
            &json!("Le café est payé deux fois sur ma facture de mars"),
        )
    );
    let mapping = &report.label_mappings[1];
    assert_eq!(
        (&mapping.from, &mapping.to, mapping.rows),
        (&json!("tecnical"), &json!("technical"), 1)
    );
    let saved: Value =
        serde_json::from_slice(&fs::read(dir.0.join("out").join(REPORT_FILE)).unwrap()).unwrap();
    assert_eq!(saved, serde_json::to_value(&report).unwrap());
    assert_eq!(saved["input"]["sha256"], file_sha256_hex(&file).unwrap());
    assert_eq!(
        saved["output"]["sha256"],
        file_sha256_hex(opts.out.as_ref().unwrap()).unwrap()
    );
    assert_eq!(fs::read(&file).unwrap(), latin1, "the input changed");

    // A comma without quotes shifts the values, so the row goes. A missing last value is reported.
    let shifted = "\
text,department
It crashes, and then it is gone,technical

The invoice is wrong,billing
No label here
";
    let mut opts_shifted = fix(&dir, &dir.write("shifted.csv", shifted));
    opts_shifted.out = Some(dir.0.join("shifted/clean.jsonl"));
    let (uneven, left) = run(&opts_shifted);
    assert_eq!(repairs(&uneven), ["2 unreadable_row row"]);
    assert_eq!(
        uneven.repairs[0].before,
        "It crashes, and then it is gone,technical"
    );
    let short = |f: &&doctor::DoctorFinding| f.code == "RAGGED_ROW";
    let short = uneven.findings.iter().find(short).unwrap();
    assert_eq!((short.rows, &short.sample_ids[0][..]), (1, "line 5"));
    assert_eq!(left.len(), 2);

    // A row without the column that you name cannot be read, and the report says why.
    let named = "{\"id\":\"x\",\"body\":\"It is broken\"}\n{\"id\":\"y\",\"title\":\"Help\"}\n";
    let mut opts_named = fix(&dir, &dir.write("named.jsonl", named));
    opts_named.out = Some(dir.0.join("named/clean.jsonl"));
    opts_named.text_col = Some("body".into());
    let (report_named, left) = run(&opts_named);
    let lost = &report_named.repairs[0];
    let why = lost.reason.as_deref().unwrap_or_default();
    assert_eq!((lost.row, &lost.before["title"]), (2, &json!("Help")));
    assert!(why.contains("--text-col 'body' not found"), "{why}");
    assert_eq!((left.len(), &left[0]["state"]), (1, &json!("It is broken")));

    // A person decides about the conflict, so both rows are there in full.
    let conflicts = lines(&dir.0.join("out").join(CONFLICTS_FILE));
    let ids: Vec<&Value> = conflicts.iter().map(|c| &c["id"]).collect();
    assert_eq!(ids, ["g", "h"]);
    assert_eq!(
        conflicts[0]["metadata"]["conflict"]["labels"],
        json!({"department": ["account", "technical"]})
    );

    assert_stable(&dir, &opts);
    // Without --fix, the same findings are proposals, and nothing is written.
    let check = DoctorOptions {
        id_col: Some("ticket".into()),
        ..DoctorOptions::new(&file)
    };
    let (proposed, _) = run(&check);
    assert_eq!(repairs(&proposed), repairs(&report));
    assert_eq!(codes(&proposed), codes(&report));
    assert!(proposed.output.is_none() && proposed.findings.iter().all(|f| !f.fixed));
}

#[test]
fn a_jsonl_with_a_bom_accents_nan_and_a_leaky_column_is_repaired() {
    let dir = Dir::new("jsonl");
    let rows = [
        r#"{"id":"a","state":{"text":"Le café est payé deux fois","department":"billing"},"ground_truth":{"department":"billing","urgency":NaN}}"#,
        r#"{"id":"b","state":{"text":"L’application plante après la mise à jour","department":"technical"},"ground_truth":{"department":"technical","urgency":2}}"#,
        r#"{"id":"c","state":{"text":"Mon mot de passe\u200b ne marche plus\u0007 du tout","department":"account"},"ground_truth":{"department":"account","urgency":0}}"#,
        r#"{"id":"d","state":{"text":"broken","department":"account"},"ground_truth":{"#,
        r#"{"id":"e","state":{"text":"👩‍👩‍👧 naïve Zoë from Kraków, über-fast NaN","department":"account"},"ground_truth":{"department":"account","urgency":1}}"#,
    ];
    // Row a has a base letter plus a mark for each accent, and row b is UTF-8 read as Windows-1252.
    let accents = rows[0].replace('é', "e\u{301}");
    let mojibake = rows[1]
        .replace('’', "â€™")
        .replace('è', "Ã¨")
        .replace('à', "Ã\u{A0}");
    let text = format!(
        "\u{FEFF}{accents}\n{mojibake}\n{}\n{}\n{}\n",
        rows[2], rows[3], rows[4]
    );
    let file = dir.write("raw.jsonl", &text);
    let mut opts = fix(&dir, &file);

    let (report, _) = run(&opts);
    let expected = [
        "4 unreadable_row row",
        "1 nan ground_truth.urgency",
        "1 unicode_nfc state.text",
        "2 mojibake state.text",
        "3 invisible_characters state.text",
    ];
    let mut did = repairs(&report);
    did.sort();
    let mut wanted = expected.map(String::from).to_vec();
    wanted.sort();
    assert_eq!(did, wanted);
    assert!(codes(&report).is_superset(&BTreeSet::from(["UTF8_BOM", "TARGET_KEY_IN_STATE"])));
    let lost = report
        .repairs
        .iter()
        .find(|r| r.rule == "unreadable_row")
        .unwrap();
    assert_eq!(lost.before, rows[3]);

    // The leaky column goes only when asked, and it is moved, not lost.
    opts.drop_leaky_cols = true;
    let (report, clean) = run(&opts);
    let fixed = |code: &str| report.findings.iter().any(|f| f.code == code && f.fixed);
    assert!(fixed("UTF8_BOM") && fixed("TARGET_KEY_IN_STATE"));
    let texts: Vec<&Value> = clean.iter().map(|r| &r["state"]).collect();
    assert_eq!(
        texts,
        [
            &json!({"text": "Le café est payé deux fois"}),
            &json!({"text": "L’application plante après la mise à jour"}),
            &json!({"text": "Mon mot de passe ne marche plus du tout"}),
            &json!({"text": "👩‍👩‍👧 naïve Zoë from Kraków, über-fast NaN"}),
        ]
    );
    assert_eq!(clean[0]["ground_truth"], json!({"department": "billing"}));
    assert_eq!(clean[1]["metadata"], json!({"department": "technical"}));
    assert_stable(&dir, &opts);
}

#[test]
fn a_row_with_only_its_channel_left_is_empty_and_one_with_a_subject_is_not() {
    let dir = Dir::new("bare");
    let row = |i: usize, subject: &str, body: String| {
        let channel = if i.is_multiple_of(2) { "email" } else { "chat" };
        let state = json!({"subject": subject, "body": body, "channel": channel, "sent": format!("2026-01-{:02}T10:00", i + 1)});
        json!({"id": i.to_string(), "state": state, "ground_truth": {"needs_human": true}})
    };
    let body = |i| format!("Page {i} does not load since the last update");
    let mut rows: Vec<Value> = (0..20).map(|i| row(i, "", body(i))).collect();
    rows[3] = row(3, "", " ".into());
    rows[4] = row(4, "Refund please", String::new());
    let check = |rows: &[Value]| {
        let opts = fix(&dir, &dir.write("raw.jsonl", jsonl(rows)));
        let (report, _) = run(&opts);
        assert_stable(&dir, &opts);
        let bare = |f: &&doctor::DoctorFinding| f.code == "NO_TEXT_IN_TEXT_COLUMN";
        (
            repairs(&report),
            report.findings.iter().find(bare).map_or(0, |f| f.rows),
        )
    };
    assert_eq!(check(&rows), (vec!["4 empty_state row".to_string()], 1));
    // The body is optional here, so no row goes for the lack of one.
    for (i, row) in rows.iter_mut().enumerate().take(8) {
        row["state"]["body"] = if i % 2 == 0 { " " } else { "" }.into();
    }
    assert_eq!(check(&rows), (Vec::new(), 8));
}

#[test]
fn a_policy_decides_conflicts_only_where_it_can() {
    let row = |id: &str, text: &str, label: &str, day: Value| json!({"id": id, "state": text, "ground_truth": {"department": label}, "metadata": {"day": day}});
    let rows = [
        row(
            "a",
            "Why was I charged twice",
            "billing",
            json!("2026-01-03"),
        ),
        row(
            "b",
            "why was I charged  twice",
            "billing",
            json!("2026-01-01"),
        ),
        row(
            "c",
            "Why was I charged twice",
            "account",
            json!("2026-01-02"),
        ),
        row("d", "The app is down", "technical", json!("2026-01-02")),
        row("e", "The app is down", "account", json!("2026-01-05")),
        row(
            "f",
            "Please delete my profile",
            "account",
            json!("2026-01-01"),
        ),
    ];
    let clean = |policy: Option<ConflictPolicy>, time_col: Option<&str>| {
        let dir = Dir::new("policy");
        let mut opts = fix(&dir, &dir.write("raw.jsonl", jsonl(&rows)));
        opts.resolve_conflicts = policy;
        opts.time_col = time_col.map(String::from);
        let (_, rows) = run(&opts);
        assert_stable(&dir, &opts);
        let label = |r: &Value| {
            format!(
                "{}={}",
                r["id"].as_str().unwrap(),
                r["ground_truth"]["department"].as_str().unwrap()
            )
        };
        rows.iter().map(label).collect::<Vec<_>>().join(" ")
    };
    assert_eq!(clean(None, None), "f=account");
    assert_eq!(clean(Some(ConflictPolicy::Drop), None), "f=account");
    // One against one is a tie, so the policy does not decide it.
    assert_eq!(
        clean(Some(ConflictPolicy::Majority), None),
        "a=billing b=billing c=billing f=account"
    );
    let newest = Some(ConflictPolicy::Newest);
    assert_eq!(
        clean(newest, None),
        "a=account b=account c=account d=account e=account f=account"
    );
    assert_eq!(
        clean(newest, Some("day")),
        "a=billing b=billing c=billing d=account e=account f=account"
    );

    // Times compare as times, not as text. When one of them cannot be read, or only one names its
    // offset from UTC, nobody can tell which is the newest, and a person decides.
    for (old, new, decided) in [
        ("2026-01-02T01:00:00Z", "2026-01-01T23:00:00-08:00", true),
        ("2026-01-02T08:00:00", "2026-01-02 09:00:00", true),
        ("2026-01-02T08:00:00Z", "2026-01-02T08:00:00.5Z", true),
        ("2026-01-02T08:00:00", "2026-01-03T08:00:00Z", false),
        ("2026-01-02", "2026-01-03, in the morning", false),
    ] {
        for flip in [false, true] {
            let dir = Dir::new("times");
            let mut pair = [
                row("old", "The app is down", "technical", json!(old)),
                row("new", "The app is down", "account", json!(new)),
            ];
            if flip {
                pair.reverse();
            }
            let mut opts = fix(&dir, &dir.write("raw.jsonl", jsonl(&pair)));
            opts.resolve_conflicts = newest;
            opts.time_col = Some("day".into());
            let (_, left) = run(&opts);
            let labels: Vec<&Value> = left
                .iter()
                .map(|r| &r["ground_truth"]["department"])
                .collect();
            let expected = if decided { vec!["account"; 2] } else { vec![] };
            assert_eq!(labels, expected, "{old} and {new}");
        }
    }

    // One question without a winner is enough for the rows to wait for a person. When every row
    // waits, the output is empty.
    let dir = Dir::new("nothing_left");
    let mut waiting = rows[..3].to_vec();
    waiting[0]["ground_truth"]["needs_human"] = json!(true);
    waiting[2]["ground_truth"]["needs_human"] = json!(false);
    let mut opts = fix(&dir, &dir.write("raw.jsonl", jsonl(&waiting)));
    opts.resolve_conflicts = Some(ConflictPolicy::Majority);
    opts.compare_to = Some(dir.write("other.jsonl", jsonl(&rows)));
    let (report, left) = run(&opts);
    assert!(left.is_empty() && report.review_files[0].rows == 3);
    assert!(report.notes.iter().any(|n| n.contains("No row is left")));
}

#[test]
fn the_doctor_reads_what_dataset_import_reads() {
    let dir = Dir::new("loader");
    let rows = [
        json!({"id": 1, "text": "The app is down", "department": "technical", "gt_department": "account"}),
        json!({"id": 2, "text": "The app is down", "department": "technical"}),
        json!({"id": 3, "text": "Please delete my profile", "department": "account", "target_audience": "staff"}),
    ];
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    std::io::Write::write_all(&mut gz, jsonl(&rows).as_bytes()).unwrap();
    let raw = dir.write("raw.jsonl.gz", gz.finish().unwrap());
    let (report, left) = run(&fix(&dir, &raw));
    assert_eq!(report.input.sha256, file_sha256_hex(&raw).unwrap());
    let says = |text: &str| report.notes.iter().any(|note| note.contains(text));
    assert!(says(
        "`department` says \"technical\" for 'department', not \"account\""
    ));
    assert!(says("{\"target_audience\"} may be labels"));
    assert_eq!(left.len(), 1);

    // The files for a person beside the output are no rows of the data set.
    let source = ImportSource::Directory {
        path: dir.0.join("out"),
        recursive: true,
        extensions: None,
    };
    let (items, _) = DatasetImporter::import(&ImportConfig::default(), &source, None).unwrap();
    assert!(dir.0.join("out").join(CONFLICTS_FILE).exists());
    assert_eq!(items.len(), 1);
}

/// The doctor takes the rows, ids, texts, and labels that every other command takes from a file, and
/// it says what is left out.
#[test]
fn the_doctor_takes_the_rows_that_the_loader_takes() {
    let files = [
        // `items` belongs to this ticket, and is not a list of tickets.
        (
            "ticket.json",
            r#"{"id": "t1", "text": "The order is broken", "items": [{"sku": "1"}, {"sku": "2"}], "department": "technical"}"#,
            "",
        ),
        (
            "turns.jsonl",
            "[{\"role\": \"user\", \"content\": \"The app is down\"}]\n\n\"Only a text\"\n{\"text\": \"It crashes\", \"needs_human\": \"yes\"}\n",
            "",
        ),
        (
            "list.json",
            r#"[{"text": "The app is down"}, 7, {"text": "My login is locked"}]"#,
            "",
        ),
        (
            "columns.csv",
            "text,,department,department\nThe app is down,x,account,technical\n",
            "column(s) 2-3 have no name",
        ),
        (
            "wrapper.json",
            r#"{"rows": [{"text": "The app is down"}], "made_by": "an export"}"#,
            "made_by",
        ),
        ("note.txt", "The app is down\nsince this morning\n", ""),
    ];
    for (name, text, left_out) in files {
        let dir = Dir::new("rows");
        let file = dir.write(name, text);
        let opts = fix(&dir, &file);
        let (report, _) = run(&opts);
        let rows = |path: &Path| -> Vec<Value> {
            let items = read_dataset_items(path, &schema()).unwrap();
            let row = |i: &DataItem| json!([i.id, i.state, i.ground_truth]);
            items.iter().map(row).collect()
        };
        assert_eq!(rows(opts.out.as_ref().unwrap()), rows(&file), "{name}");
        let says = |note: &String| note.contains(left_out);
        assert!(report.notes.iter().any(says), "{name}: {:?}", report.notes);
        // What is no row is in the report.
        let lost = report.repairs.iter().filter(|r| r.rule == "unreadable_row");
        let lost: Vec<&Value> = lost.map(|r| &r.before).collect();
        let expected = if name == "list.json" {
            vec![json!(7)]
        } else {
            Vec::new()
        };
        assert_eq!(lost, expected.iter().collect::<Vec<_>>(), "{name}");
    }
}

#[test]
fn every_label_that_changes_is_in_the_report() {
    let dir = Dir::new("forms");
    let row = |id: &str, text: &str, labels: Value| json!({"id": id, "state": text, "ground_truth": labels});
    let rows = [
        row(
            "a",
            "The app crashes at start",
            json!({"department": ["technical", "technical"], "needs_human": "yes", "urgency": "2"}),
        ),
        row(
            "b",
            "Where is my refund",
            json!({"department": "billing", "needs_human": "n/a", "urgency": 0}),
        ),
        row(
            "c",
            "I cannot sign in",
            json!({"department": "account", "needs_human": false, "urgency": "NULL"}),
        ),
        // Nothing changes here: a `null` is no label.
        row(
            "d",
            "Please change my address",
            json!({"department": "account", "needs_human": null, "urgency": 1}),
        ),
    ];
    let opts = fix(&dir, &dir.write("raw.jsonl", jsonl(&rows)));
    let (report, clean) = run(&opts);
    let changes: Vec<Value> = report
        .repairs
        .iter()
        .map(|r| json!([r.id, r.rule, r.before, r.after]))
        .collect();
    assert_eq!(
        changes,
        [
            json!(["a", "label_form", ["technical", "technical"], ["technical"]]),
            json!(["a", "label_form", "yes", true]),
            json!(["a", "label_form", "2", 2]),
            json!(["b", "label_placeholder", "n/a", null]),
            json!(["c", "label_placeholder", "NULL", null]),
        ]
    );
    assert_eq!(
        clean[1]["ground_truth"],
        json!({"department": "billing", "urgency": 0})
    );
    assert_stable(&dir, &opts);
}

/// Two texts that differ in a number only can both be right, so they stay, and a person can
/// compare them.
#[test]
fn near_duplicates_with_different_labels_are_listed_and_kept() {
    let dir = Dir::new("near");
    let rows = [
        json!({"id": "a", "state": "Order 4711 arrived broken, please send a new one", "ground_truth": {"department": "billing"}}),
        json!({"id": "b", "state": "Order 4712 arrived broken, please send a new one", "ground_truth": {"department": "technical"}}),
        json!({"id": "c", "state": "I cannot sign in any more", "ground_truth": {"department": "account"}}),
    ];
    let opts = fix(&dir, &dir.write("raw.jsonl", jsonl(&rows)));
    let (report, clean) = run(&opts);
    let near = report
        .findings
        .iter()
        .find(|f| f.code == "NEAR_DUPLICATE_CONFLICT")
        .unwrap();
    assert_eq!(
        (near.rows, near.fixable, clean.len(), report.repairs.len()),
        (2, false, 3, 0)
    );
    let listed = lines(&dir.0.join("out").join(CONFLICTS_FILE));
    let status: Vec<&Value> = listed
        .iter()
        .map(|c| &c["metadata"]["conflict"]["status"])
        .collect();
    assert_eq!(status, ["kept", "kept"]);
}

#[test]
fn scores_move_only_with_proof_and_labels_only_to_one_close_option() {
    let dir = Dir::new("proof");
    let scored = |scores: &[Value]| {
        let row = |(i, score): (usize, &Value)| json!({"id": i.to_string(), "state": format!("Ticket text {}", "abcdefghijk".repeat(i + 1)), "ground_truth": {"urgency": score}});
        let rows: Vec<Value> = scores.iter().enumerate().map(row).collect();
        let (report, clean) = run(&fix(&dir, &dir.write("raw.jsonl", jsonl(&rows))));
        let labels: Vec<Value> = clean
            .iter()
            .map(|r| r["ground_truth"]["urgency"].clone())
            .collect();
        (
            labels,
            codes(&report)
                .into_iter()
                .map(String::from)
                .collect::<BTreeSet<_>>(),
        )
    };
    let n = |v: &[i64]| v.iter().map(|n| json!(n)).collect::<Vec<_>>();
    // 3 on levels 0 to 2, and no 0: the scores count from 1.
    let (labels, codes) = scored(&n(&[1, 2, 3, 3]));
    assert!(
        labels == n(&[0, 1, 2, 2]) && codes.contains("SCORE_ONE_INDEXED"),
        "{labels:?} {codes:?}"
    );
    // No 0 and no 3: both ways of counting fit.
    let (labels, codes) = scored(&n(&[1, 2, 2, 1]));
    assert!(
        labels == n(&[1, 2, 2, 1]) && codes.contains("SCORE_BASE_UNCLEAR"),
        "{labels:?} {codes:?}"
    );
    // One 3 in 51 rows can be a slip, so it proves nothing. In 50 rows, it is 2 % of them.
    let few = |rows: usize| [vec![1; rows - 1], vec![3]].concat();
    let (labels, codes) = scored(&n(&few(51)));
    assert!(
        labels == n(&few(51)) && codes.contains("SCORE_OUT_OF_RANGE"),
        "{labels:?} {codes:?}"
    );
    assert_eq!(scored(&n(&few(50))).0[49], 2);
    // A 0 says that the 3 is a mistake.
    let (labels, codes) = scored(&n(&[0, 2, 3, 1]));
    assert!(
        labels == n(&[0, 2, 3, 1]) && codes.contains("SCORE_OUT_OF_RANGE"),
        "{labels:?} {codes:?}"
    );
    // The name of a level is a score too.
    let (labels, _) = scored(&[json!(0), json!("This Week"), json!("2"), json!("nw")]);
    assert_eq!(labels, [json!(0), json!(1), json!(2), json!("nw")]);

    let questions: BTreeMap<String, Question> = serde_json::from_value(json!({
        "risk": {"type": "choice", "instructions": "?", "criteria": ["safe", "unsafe", "http_404", "http_500", "form", "from", "internal", "tier_1", "now"]},
    }))
    .unwrap();
    let cases = [
        ("Safe.", Some("safe")),
        ("UNSAFE", Some("unsafe")),
        ("http-404", Some("http_404")),
        ("unsafee", Some("unsafe")),
        // As close to `unsafe` as to `safe`, and to `form` as to `from`.
        ("nsafe", None),
        ("frm", None),
        // Close to one option only, but with another start, another number, or too few letters.
        ("external", None),
        ("tier_2", None),
        ("no", None),
        ("form", Some("form")),
    ];
    let rows: Vec<Value> = cases
        .iter()
        .enumerate()
        .map(|(i, (label, _))| {
            // An import without a schema names the label `default`.
            let key = if i == 0 { "default" } else { "risk" };
            json!({"id": i.to_string(), "state": "word ".repeat(i + 1), "ground_truth": {key: label}})
        })
        .collect();
    let mut opts = fix(&dir, &dir.write("labels.jsonl", jsonl(&rows)));
    opts.out = Some(dir.0.join("labels/clean.jsonl"));
    let report = doctor::run(&opts, &questions).unwrap();
    // `from` has no row, so a model never learns it.
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.code == "DEAD_SCHEMA_OPTION")
    );
    let clean = lines(opts.out.as_ref().unwrap());
    for ((label, option), row) in cases.iter().zip(&clean) {
        assert_eq!(
            row["ground_truth"]["risk"],
            option.unwrap_or(label),
            "label {label:?}"
        );
    }
    assert_eq!(clean.len(), cases.len());
}

/// The doctor names what it cannot repair, and leaves it in the output. The file is UTF-16 here,
/// which it reads. A text in an encoding that it does not know is refused.
#[test]
fn a_flaw_without_a_safe_repair_is_named_and_stays() {
    let dir = Dir::new("named");
    let rows = [
        json!({"id": "a", "state": "Where is my invoice", "ground_truth": {"department": "billing", "team": "x"}}),
        json!({"id": "b", "state": "The app crashes", "ground_truth": {"department": "legal"}}),
        json!({"id": "c", "state": "the app  crashes", "ground_truth": {"department": "legal"}}),
        json!({"id": "d", "state": "The caf\u{FFFD} is closed", "ground_truth": {"needs_human": "perhaps"}}),
    ];
    let text = format!("\u{FEFF}{}", jsonl(&rows));
    for bytes in [u16::to_le_bytes, u16::to_be_bytes] {
        let utf16: Vec<u8> = text.encode_utf16().flat_map(bytes).collect();
        let (report, left) = run(&fix(&dir, &dir.write("raw.jsonl", utf16)));
        for (code, rows, ids) in [
            ("UTF16", 0, ""),
            ("ORPHAN_GROUND_TRUTH_KEY", 1, "a"),
            ("OOV_CHOICE_LABEL", 2, "b c"),
            ("EXACT_DUPLICATES", 1, "c"),
            ("LOST_CHARACTERS", 1, "d"),
            ("MALFORMED_TARGET_VALUE", 1, "d"),
        ] {
            let found = report.findings.iter().find(|f| f.code == code);
            let found = found.map(|f| (f.rows, f.sample_ids.join(" ")));
            assert_eq!(found, Some((rows, ids.to_string())), "{code}");
        }
        assert_eq!(repairs(&report), Vec::<String>::new());
        for (row, raw) in left.iter().zip(&rows) {
            let same = |key: &str| row[key] == raw[key];
            assert!(same("state") && same("ground_truth"), "{row}");
        }
        assert_eq!(left.len(), rows.len());
    }
    let cyrillic = dir.write(
        "mail.csv",
        b"id,text\n1,\xcf\xf0\xe8\xe2\xe5\xf2 \xec\xe8\xf0\n",
    );
    assert!(refusal(&DoctorOptions::new(&cyrillic)).contains("does not look like Windows-1252"));
}

/// Each flaw of an agent trajectory is reported with its row, and `--fix` leaves the row alone. In a
/// sound run a tool can return nothing, a call can fail, and a call can be the last turn.
#[test]
fn trajectory_flaws_are_reported_and_a_sound_run_has_none() {
    let dir = Dir::new("trajectory");
    let say = |role: &str, text: &str| json!({"role": role, "content": text});
    let call = |id: &str, args: &str| {
        let function = json!({"name": "bash", "arguments": args});
        json!({"role": "assistant", "tool_calls": [{"id": id, "function": function}]})
    };
    let result =
        |id: &str, text: &str| json!({"role": "tool", "tool_call_id": id, "content": text});
    let failed = |id: &str| json!({"role": "tool", "tool_call_id": id, "content": "no such file", "is_error": true});
    let row = |id: &str, label: (&str, u8, bool), turns: Vec<Value>| {
        json!({
            "id": id, "messages": turns,
            "department": label.0, "urgency": label.1, "needs_human": label.2,
        })
    };
    let ls = r#"{"cmd": "ls"}"#;
    let mut step = call("c2", ls);
    step["observation"] = json!("a.txt");
    let ask = say("user", "The export stops at half of the file");
    let done = say("assistant", "It works again");

    let sound = [
        row(
            "openai",
            ("technical", 0, true),
            vec![
                ask.clone(),
                // Arguments can be empty, or no JSON, without a cut.
                call("c1", ""),
                result("c1", ""),
                call("c2", "{'cmd': 'ls'}"),
                result("c2", r#"<p class="truncated"> and list[is_truncated]"#),
                call("submit", ls),
            ],
        ),
        row(
            "anthropic",
            ("billing", 1, false),
            vec![
                say("user", "I was charged twice for March"),
                json!({"role": "assistant", "stop_reason": "tool_use", "content": [
                    {"type": "text", "text": "I look at the invoices"},
                    {"type": "tool_use", "id": "t1", "name": "invoices", "input": {"month": 3}},
                ]}),
                json!({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "two charges"},
                ]}),
                say("assistant", "You get one of them back"),
            ],
        ),
        row(
            "failed",
            ("account", 2, false),
            vec![
                say("user", "How do I change the email address of my login"),
                call("c1", ls),
                // Without an id, this belongs to the oldest call.
                json!({"role": "tool", "content": "no such file", "is_error": true}),
                json!({"role": "assistant", "content": "", "status": "failed"}),
                step,
                say("assistant", "Open your profile and choose Edit"),
            ],
        ),
    ];
    // Enough of each run that no label is rare, each with a number of its own.
    let sound = (0..60).map(|i| {
        let mut row = sound[i % 3].clone();
        row["id"] = json!(format!("{} {i}", row["id"].as_str().unwrap()));
        let first = &mut row["messages"][0]["content"];
        *first = json!(format!("{}, ticket {i}", first.as_str().unwrap()));
        row
    });
    let sound: Vec<Value> = sound.collect();
    let file = dir.write("sound.jsonl", jsonl(&sound));
    let (report, _) = run(&DoctorOptions::new(&file));
    assert_eq!(codes(&report), BTreeSet::new(), "{:?}", report.findings);
    let audit = report.trajectories.unwrap();
    let turns = (audit.turns_p50, audit.turns_p95, audit.turns_max);
    assert_eq!((audit.rows, audit.turns, turns), (60, 320, (6, 6, 6)));
    assert_eq!(audit.error_rate, 40.0 / 320.0);

    let label = ("technical", 0, true);
    let cut = json!({"role": "assistant", "content": "The cause is", "finish_reason": "length"});
    let note = result("c1", "a.txt\n[120 lines truncated]");
    let flawed = [
        row(
            "empty",
            label,
            vec![ask.clone(), say("assistant", " "), done.clone()],
        ),
        row("limit", label, vec![ask.clone(), cut]),
        row("note", label, vec![ask.clone(), call("c1", ls), note]),
        row(
            "args",
            label,
            vec![ask.clone(), call("c1", r#"{"cmd": "l"#), failed("c1")],
        ),
        row(
            "result",
            label,
            vec![ask.clone(), result("c7", "42 files"), done.clone()],
        ),
        row(
            "call",
            label,
            vec![ask.clone(), call("c1", ls), done.clone(), done.clone()],
        ),
        // A row can be the list of turns itself.
        json!([ask, call("c1", ls), done]),
    ];
    let (report, left) = run(&fix(&dir, &dir.write("flawed.jsonl", jsonl(&flawed))));
    let found = |code: &str| {
        let f = report.findings.iter().find(|f| f.code == code).unwrap();
        (f.rows, f.sample_ids.join(" "), f.fixable)
    };
    assert_eq!(found("EMPTY_TURN"), (1, "empty".into(), false));
    assert_eq!(found("CUT_TURN"), (3, "limit note args".into(), false));
    assert_eq!(
        found("TOOL_RESULT_WITHOUT_CALL"),
        (1, "result".into(), false)
    );
    assert_eq!(
        found("TOOL_CALL_WITHOUT_RESULT"),
        (2, "call flawed:6".into(), false)
    );
    for (row, raw) in left.iter().zip(&flawed) {
        let (state, turns) = (&row["state"], raw.get("messages").unwrap_or(raw));
        assert_eq!(state.get("messages").unwrap_or(state), turns);
    }
    assert_eq!(left.len(), flawed.len());
    // The numbers are in the JSON report too.
    let json: Value = serde_json::from_str(&doctor::format_json(&report).unwrap()).unwrap();
    let audit = &json["trajectories"];
    assert_eq!(audit["turns"], 21);
    assert_eq!(audit["turns_max"], 4);
    assert_eq!(audit["cut_turns"], 3);
    // Counted by hand: 14 of the 141 estimated tokens.
    assert_eq!(audit["tool_output_share"], 14.0 / 141.0);
}

#[test]
fn a_test_split_and_the_input_are_never_changed() {
    let dir = Dir::new("guards");
    let rows = [
        json!({"id": "a", "state": "The app crashes at start", "ground_truth": {"department": "tecnical"}}),
        json!({"id": "b", "state": "Please refund my last order", "ground_truth": {"department": "billing"}}),
    ];
    let file = dir.write("raw.jsonl", jsonl(&rows));

    type Change = fn(&mut DoctorOptions);
    let changes: [(Change, &str); 10] = [
        (|o| o.fix = true, "--fix needs --out"),
        (|o| o.out = Some("clean.jsonl".into()), "--out needs --fix"),
        (
            |o| o.resolve_conflicts = Some(ConflictPolicy::Drop),
            "--resolve-conflicts needs --fix",
        ),
        (
            |o| o.drop_leaky_cols = true,
            "--drop-leaky-cols needs --fix",
        ),
        (
            |o| o.time_col = Some("day".into()),
            "--time-col needs --resolve-conflicts newest",
        ),
        (
            |o| o.find_label_errors = true,
            "--find-label-errors needs a model",
        ),
        (
            |o| o.drop_label_errors = Some(0.3),
            "--drop-label-errors needs --find-label-errors",
        ),
        (|o| o.folds = 1, "--folds must be at least 2"),
        (|o| o.dedup_sim = 0.0, "--dedup-sim must be above 0"),
        (|o| o.group_col = Some("customer".into()), "has this column"),
    ];
    for (change, why) in changes {
        let mut opts = DoctorOptions::new(&file);
        change(&mut opts);
        assert!(refusal(&opts).contains(why), "{why}");
    }

    // The output is the input: the same path, another spelling of it, or a link to it.
    let mut outputs = vec![file.clone(), dir.0.join("out/../raw.jsonl")];
    fs::create_dir_all(dir.0.join("out")).unwrap();
    fs::hard_link(&file, dir.0.join("hard.jsonl")).unwrap();
    outputs.push(dir.0.join("hard.jsonl"));
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&file, dir.0.join("soft.jsonl")).unwrap();
        outputs.push(dir.0.join("soft.jsonl"));
    }
    for out in outputs {
        let opts = DoctorOptions {
            out: Some(out.clone()),
            ..fix(&dir, &file)
        };
        assert!(
            refusal(&opts).contains("which is the input"),
            "{}",
            out.display()
        );
    }
    // Nor does it write over any other file that it does not know, or that a person changed since.
    let to = |out: &str| DoctorOptions {
        out: Some(dir.0.join(out)),
        ..fix(&dir, &file)
    };
    assert!(refusal(&to("out/Conflicts.jsonl")).contains("for its review files"));
    assert!(refusal(&to("out/clean.csv")).contains("must end in .jsonl"));
    let mut opts = to("other.jsonl");
    opts.compare_to = Some(dir.write("other.jsonl", jsonl(&rows)));
    assert!(refusal(&opts).contains("which is the --compare-to file"));
    dir.write("report/doctor_report.json", "{}");
    assert!(refusal(&to("report/clean.jsonl")).contains("is not a report of the doctor"));
    dir.write("out/clean.jsonl", "my own work\n");
    assert!(refusal(&to("out/clean.jsonl")).contains("the doctor did not write it"));
    fs::remove_file(dir.0.join("out/clean.jsonl")).unwrap();
    run(&to("out/clean.jsonl"));
    assert!(refusal(&to("out/second.jsonl")).contains("records the repairs of"));
    dir.write("out/clean.jsonl", "my own work\n");
    assert!(refusal(&to("out/clean.jsonl")).contains("it changed since"));

    // A test split is known by its name, or by a manifest beside it or one folder below, which
    // lists its path, its SHA-256, or its texts. So a link, a copy, and new labels do not hide it.
    let texts = compute_state_merkle_sha256(&read_dataset_items(&file, &schema()).unwrap());
    let bytes = file_sha256_hex(&file).unwrap();
    let mut edited = rows.clone();
    edited[0]["ground_truth"]["department"] = json!("technical");
    let mut tests = vec![dir.write("named/test.jsonl", jsonl(&rows))];
    for (name, folder, listed, rows) in [
        (
            "path/train.jsonl",
            "path",
            json!({"file": "train.jsonl"}),
            &rows,
        ),
        (
            "bytes/copy.jsonl",
            "bytes/splits",
            json!({"sha256": bytes}),
            &rows,
        ),
        (
            "texts/edited.jsonl",
            "texts",
            json!({"state_merkle_sha256": texts}),
            &edited,
        ),
    ] {
        let manifest = json!({"splits": {"test": listed}});
        dir.write(
            &format!("{folder}/dataset_manifest.json"),
            manifest.to_string(),
        );
        tests.push(dir.write(name, jsonl(rows)));
    }
    #[cfg(unix)]
    for i in 0..2 {
        fs::create_dir_all(dir.0.join("links")).unwrap();
        let link = dir.0.join(format!("links/{i}.jsonl"));
        std::os::unix::fs::symlink(&tests[i], &link).unwrap();
        tests.push(link);
    }
    for test in tests {
        let before = fs::read(&test).unwrap();
        let mut opts = DoctorOptions {
            out: Some(dir.0.join("new/clean.jsonl")),
            ..fix(&dir, &test)
        };
        opts.allow_test_read_only = true;
        assert!(
            refusal(&opts).contains("is a test split"),
            "{}",
            test.display()
        );
        assert!(!dir.0.join("new").exists());
        // Without --fix, the flag allows a look at it.
        opts = DoctorOptions::new(&test);
        assert!(refusal(&opts).contains("--allow-test-read-only"));
        opts.allow_test_read_only = true;
        run(&opts);
        assert_eq!(fs::read(&test).unwrap(), before);
    }

    // The manifest can also lie beside the output, and one that cannot be read could list the file.
    let mut opts = fix(&dir, &dir.write("far/copy.jsonl", jsonl(&rows)));
    opts.out = Some(dir.0.join("bytes/splits/clean.jsonl"));
    assert!(refusal(&opts).contains("is a test split"));
    dir.write("far/dataset_manifest.json", r#"{"splits": {"#);
    assert!(refusal(&opts).contains("cannot tell whether"));

    // Suspect labels are dropped from a train split only, and questions need a terminal.
    let mut opts = fix(&dir, &dir.write("plain/data.jsonl", jsonl(&rows)));
    opts.model = Some(ModelSpec::from_checkpoint(Checkpoint::English));
    opts.find_label_errors = true;
    opts.drop_label_errors = Some(0.3);
    assert!(refusal(&opts).contains("not known as one"));
    let mut opts = fix(&dir, &dir.write("plain/data.jsonl", jsonl(&rows)));
    opts.interactive = true;
    // `cargo test` in a terminal passes that terminal on, and then there is nothing to refuse.
    if !std::io::IsTerminal::is_terminal(&std::io::stdin()) {
        assert!(refusal(&opts).contains("on a terminal"));
    }
}

/// `--fix` leaves a row without a finding as the importer reads it, byte for byte, whatever the
/// rows around it have. Its labels are those of the file.
#[test]
fn a_row_without_a_finding_never_changes() {
    let mut rng = DeterministicRng::new(7);
    let words = [
        "refund",
        "Zoë",
        "e\u{301}te\u{301}",
        "crash",
        "\u{200b}",
        "5€",
        "login",
        "naïve",
        "ÃƒÂ©",
        "日本",
        "🙂",
        "a\tb",
        "'NaN'",
    ];
    let labels = [
        json!("billing"),
        json!("Billing"),
        json!("acount"),
        json!("sales"),
        json!(null),
        json!("technical"),
    ];
    let scores = [
        json!(0),
        json!("1"),
        json!(2),
        json!("now"),
        json!(7),
        json!(1.5),
    ];
    let answers = [
        json!(true),
        json!("no"),
        json!(1),
        json!("maybe"),
        json!("1.0"),
    ];
    let mut untouched = 0;
    for round in 0..16 {
        let dir = Dir::new("property");
        let rows: Vec<Value> = (0..30)
            .map(|i| {
                let mut pick = |n: usize| rng.gen_range(n);
                let mut text = (0..pick(7))
                    .map(|_| words[pick(words.len())])
                    .collect::<Vec<_>>()
                    .join(" ");
                if pick(8) > 0 {
                    text = format!(
                        "{text} number {}",
                        ["one", "two", "three", "four", "five", "six"][pick(6)]
                    );
                }
                let state = if pick(2) == 0 {
                    json!(text)
                } else {
                    json!({"text": text, "lang": "en"})
                };
                json!({
                    "id": if pick(6) == 0 { "same".to_string() } else { format!("r{i}") },
                    "state": state,
                    "ground_truth": {
                        "department": labels[pick(labels.len())],
                        "needs_human": answers[pick(answers.len())],
                        "urgency": scores[pick(scores.len())],
                    },
                    "source_uri": "tickets",
                    "metadata": {"note": words[pick(words.len())], "number": pick(100)},
                })
            })
            .collect();
        let file = dir.write("raw.jsonl", jsonl(&rows));
        let mut opts = fix(&dir, &file);
        let policies = [
            None,
            Some(ConflictPolicy::Majority),
            Some(ConflictPolicy::Newest),
            Some(ConflictPolicy::Drop),
        ];
        opts.resolve_conflicts = policies[round % 4];
        let (report, _) = run(&opts);

        let changed: BTreeSet<&str> = report.repairs.iter().map(|r| r.id.as_str()).collect();
        let before: BTreeMap<String, String> = read_dataset_items(&file, &schema())
            .unwrap()
            .into_iter()
            .map(|i| (i.id.clone(), serde_json::to_string(&i).unwrap()))
            .collect();
        let clean = fs::read_to_string(opts.out.as_ref().unwrap()).unwrap();
        for line in clean.lines() {
            let item: DataItem = serde_json::from_str(line).unwrap();
            if !changed.contains(item.id.as_str()) {
                assert_eq!(
                    Some(&line.to_string()),
                    before.get(&item.id),
                    "round {round}"
                );
                if let Some(raw) = rows
                    .iter()
                    .find(|r| r["id"] == item.id && item.id != "same")
                {
                    let mut given = raw["ground_truth"].clone();
                    given
                        .as_object_mut()
                        .unwrap()
                        .retain(|_, label| !label.is_null());
                    assert_eq!(json!(item.ground_truth.unwrap_or_default()), given);
                    untouched += 1;
                }
            }
        }
        // No row vanishes without a word.
        let dropped = report.repairs.iter().filter(|r| r.field == "row").count();
        assert_eq!(clean.lines().count() + dropped, rows.len(), "round {round}");
        assert_stable(&dir, &opts);
    }
    assert!(untouched > 5, "{untouched}");
}

#[test]
fn drift_is_found_when_it_is_there_and_not_when_it_is_not() {
    let dir = Dir::new("drift");
    let mut rng = DeterministicRng::new(3);
    let mut file = |name: &str, billing: f64, words: &[&str], column: &str| {
        let rows: Vec<Value> = (0..400)
            .map(|i| {
                let length = 5 + rng.gen_range(10);
                let text: Vec<&str> = (0..length).map(|_| words[rng.gen_range(words.len())]).collect();
                let label = if rng.next_f64() < billing { "billing" } else { "account" };
                json!({"id": i.to_string(), "state": {column: text.join(" ")}, "ground_truth": {"department": label}})
            })
            .collect();
        dir.write(name, jsonl(&rows))
    };
    let words: Vec<&str> =
        "the invoice my login card please help with a refund for last month and password reset now"
            .split(' ')
            .collect();
    let new: Vec<&str> =
        "le compte est fermé depuis hier et la facture aussi merci de votre aide rapide"
            .split(' ')
            .collect();
    let reference = file("reference.jsonl", 0.5, &words, "text");
    let same = file("same.jsonl", 0.5, &words, "text");
    let other = file("other.jsonl", 0.8, &new, "message");
    let shifted = |other: &Path| -> Vec<String> {
        let opts = DoctorOptions {
            compare_to: Some(other.to_path_buf()),
            ..DoctorOptions::new(&reference)
        };
        let report = doctor::run(&opts, &schema()).unwrap();
        let warned = codes(&report).contains("DATA_DRIFT");
        let drift = report.drift.unwrap();
        assert_eq!(warned, drift.measures.iter().any(|m| m.shifted));
        assert!(
            drift
                .measures
                .iter()
                .all(|m| m.value.is_finite() && !m.meaning.is_empty())
        );
        drift
            .measures
            .into_iter()
            .filter(|m| m.shifted)
            .map(|m| m.name)
            .collect()
    };
    assert_eq!(shifted(&same), Vec::<String>::new());
    let found = shifted(&other);
    for name in [
        "labels.department.total_variation",
        "words.unknown_share",
        "columns.new",
        "columns.missing",
    ] {
        assert!(
            found.iter().any(|f| f == name),
            "{name} is not in {found:?}"
        );
    }
}

/// Support tickets in many wordings, with their true labels.
fn tickets(n: usize) -> Vec<Value> {
    let problems = [
        (
            "billing",
            [
                "I was charged twice for the same month",
                "The invoice shows a price that we never agreed to",
                "My refund has not arrived on the card",
                "The tax on the receipt is wrong",
                "You still bill us for seats that we removed",
                "The discount code was not applied to the total",
                "We were billed after we cancelled the plan",
                "I need a corrected invoice with our new VAT number",
            ],
        ),
        (
            "technical",
            [
                "The app crashes when I open the settings",
                "The export stops at half of the file",
                "The page stays white after the update",
                "The API answers every call with error 500",
                "Uploads fail for files above ten megabytes",
                "The sync between phone and laptop is broken",
                "The dashboard times out before it loads",
                "The plugin does not start on Windows",
            ],
        ),
        (
            "account",
            [
                "I forgot my password and the reset mail never comes",
                "Please change the email address of my login",
                "How do I add a colleague to our workspace",
                "I want to delete my profile and all its data",
                "My login is locked after three attempts",
                "Please make my manager the owner of the team",
                "I cannot verify my phone number at sign-in",
                "Please merge my two user profiles",
            ],
        ),
    ];
    let urgency = [
        [
            "There is no hurry at all.",
            "Whenever you have time.",
            "It is only a small thing.",
            "Just so that you know.",
        ],
        [
            "Please look at it this week.",
            "It slows us down a little.",
            "I would like an answer in a few days.",
            "It is annoying, but we can work.",
        ],
        [
            "Our whole company is blocked, help now!",
            "We lose money every minute!",
            "This is an emergency, call me at once!",
            "It must work within the hour!",
        ],
    ];
    let human = [
        [
            "An automatic answer is fine.",
            "A link to the help page is enough.",
            "The bot can answer this.",
        ],
        [
            "I want to talk to a real person.",
            "Do not send me the bot again.",
            "Please let a human call me.",
        ],
    ];
    let openers = [
        "Hello,",
        "Good morning,",
        "Hi team,",
        "Dear support,",
        "To whom it may concern:",
        "Hey,",
        "Greetings from Oslo,",
        "Hi, me again.",
    ];
    let details = [
        "I am on the yearly plan.",
        "It started after the holidays.",
        "My colleague Ana sees the same.",
        "I tried it on two computers.",
        "We are a school with 40 users.",
        "I already read your guide.",
        "It worked fine until Tuesday.",
        "This is for the Berlin office.",
        "I am new here.",
        "We signed up through a partner.",
    ];
    let mut rng = DeterministicRng::new(11);
    (0..n)
        .map(|i| {
            let mut pick = |n: usize| rng.gen_range(n);
            let (department, lines) = &problems[pick(3)];
            let (level, person) = (pick(3), pick(2));
            let text = [openers[pick(8)], lines[pick(8)], details[pick(10)], urgency[level][pick(4)], human[person][pick(3)]].join(" ");
            json!({"id": format!("t{i}"), "state": text, "ground_truth": {"department": department, "urgency": level, "needs_human": person == 1}})
        })
        .collect()
}

#[test]
fn truncation_is_measured_with_the_models_own_tokenizer() {
    if !native_available(Checkpoint::English) {
        eprintln!("skipping: english is not installed");
        return;
    }
    set_backend(Backend::Native);
    let dir = Dir::new("truncation");
    let long = "The same long report about the same old problem. ".repeat(300);
    let rows = [
        json!({"id": "a", "state": format!("{long}Refund me."), "ground_truth": {"department": "billing"}}),
        json!({"id": "b", "state": format!("{long}It crashes."), "ground_truth": {"department": "technical"}}),
        json!({"id": "c", "state": "I cannot sign in", "ground_truth": {"department": "account"}}),
    ];
    let check = |strategy| {
        let mut opts = DoctorOptions::new(dir.write("raw.jsonl", jsonl(&rows)));
        opts.model = Some(ModelSpec::from_checkpoint(Checkpoint::English));
        opts.chunk_strategy = Some(strategy);
        let (report, _) = run(&opts);
        let audit = report.truncation.clone().unwrap();
        let cut = audit.questions["department"].truncated_rows;
        let codes: Vec<String> = codes(&report)
            .iter()
            .filter(|c| c.contains("TRUNCATION"))
            .map(|c| c.to_string())
            .collect();
        (
            audit.text_tokens_max > 2700 && audit.max_len < 2700,
            cut,
            codes.join(" "),
        )
    };
    // The two reports differ only after the end of the window.
    let both = "STATE_TRUNCATION_DETECTED TRUNCATION_LABEL_COLLISION".to_string();
    assert_eq!(check(ChunkStrategy::TruncatePrefix), (true, 2, both));
    assert_eq!(
        check(ChunkStrategy::HeadTail),
        (true, 2, "STATE_TRUNCATION_DETECTED".to_string())
    );
    assert_eq!(
        check(ChunkStrategy::SlidingWindow),
        (true, 2, String::new())
    );
}

/// 15 % of the labels of each question are wrong. The doctor sees only the text and the labels.
#[test]
fn injected_label_noise_is_found_with_real_weights() {
    if !native_available(Checkpoint::English) {
        eprintln!("skipping: english is not installed");
        return;
    }
    set_backend(Backend::Native);
    if !runs_on_gpu() {
        // One of its three folds took more than 15 minutes of CPU time.
        eprintln!("skipping: set LEMMATA_DEVICE to cuda or metal, a CPU is too slow for this");
        return;
    }
    let dir = Dir::new("noise");
    let mut rows = tickets(120);
    let mut rng = DeterministicRng::new(5);
    let mut wrong: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
    let labels = [
        (
            "department",
            vec![json!("billing"), json!("technical"), json!("account")],
        ),
        ("urgency", vec![json!(0), json!(1), json!(2)]),
        ("needs_human", vec![json!(false), json!(true)]),
    ];
    for (qid, labels) in &labels {
        let mut order: Vec<usize> = (0..rows.len()).collect();
        rng.shuffle(&mut order);
        for &i in &order[..rows.len() * 15 / 100] {
            let label = &mut rows[i]["ground_truth"][*qid];
            let others: Vec<&Value> = labels.iter().filter(|l| *l != label).collect();
            *label = others[rng.gen_range(others.len())].clone();
            wrong.entry(qid).or_default().insert(format!("t{i}"));
        }
    }
    let file = dir.write("train.jsonl", jsonl(&rows));
    let mut opts = fix(&dir, &file);
    opts.model = Some(ModelSpec::from_checkpoint(Checkpoint::English));
    opts.find_label_errors = true;
    opts.folds = 3;
    opts.embedding_cache = Some(dir.0.join("embeddings.safetensors"));
    let (report, _) = run(&opts);

    // The lowest recall and precision: two rows under what the CUDA build measured on these rows,
    // which was 0.83 and 0.88, 0.44 and 1.00, 0.83 and 0.44.
    let floors = BTreeMap::from([
        ("department", (0.7, 0.75)),
        ("needs_human", (0.33, 0.75)),
        ("urgency", (0.7, 0.38)),
    ]);
    let found = report.label_errors.as_ref().unwrap();
    let mut too_low = Vec::new();
    for (qid, wrong) in &wrong {
        let suspects: Vec<&str> = found
            .suspects
            .iter()
            .filter(|s| s.question == *qid)
            .map(|s| s.id.as_str())
            .collect();
        let hits = suspects.iter().filter(|id| wrong.contains(**id)).count();
        let (recall, precision) = (
            hits as f64 / wrong.len() as f64,
            hits as f64 / suspects.len() as f64,
        );
        let q = found.questions.iter().find(|q| q.question == *qid).unwrap();
        println!(
            "{qid}: {} wrong, {} flagged, recall {recall:.3}, precision {precision:.3}, accuracy {}, estimated errors {}",
            wrong.len(),
            suspects.len(),
            q.accuracy,
            q.error_rate
        );
        let (lowest_recall, lowest_precision) = floors[qid];
        if recall < lowest_recall || precision < lowest_precision {
            too_low.push(format!(
                "{qid}: recall {recall:.3}, precision {precision:.3}"
            ));
        }
    }
    assert!(too_low.is_empty(), "{too_low:?}");
    let ranked = lines(&dir.0.join("out").join(SUSPECTS_FILE));
    let quality: Vec<f64> = ranked
        .iter()
        .map(|s| s["label_quality_score"].as_f64().unwrap())
        .collect();
    assert!(quality.is_sorted() && quality.len() == found.suspects.len());
}
