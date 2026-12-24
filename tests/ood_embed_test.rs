//! `lemmata ood fit`, `ood score`, and `teacher select --ood`, run through the binary.
//!
//! Every test runs with the mock backend. Those that `with_backends` drives run again with the real
//! weights when `models/laya` holds them, which CI does not.

use lemmata::model::Checkpoint;
use lemmata::model::native::native_available;
use serde_json::{Value, json};
use std::ops::{Range, RangeInclusive};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const SCHEMA: &str = r#"{
  "dept": {"type": "choice", "instructions": "Which team should answer this support ticket?",
           "criteria": {"billing": "charges, refunds, invoices", "technical": "errors and crashes",
                        "account": "sign-in and access rights", "sales": "plans, quotes, more seats"}},
  "urgent": {"type": "noul", "instructions": "Does the customer say that work has stopped?"}
}"#;

/// Text that reads like no support ticket.
const FOREIGN: [&str; 6] = [
    "Preheat the oven to 220C, then knead the dough with olive oil, rosemary and sea salt.",
    "fn main() { let x: Vec<u8> = vec![0xde, 0xad, 0xbe, 0xef]; println!(\"{:?}\", x); }",
    "1729 3141 2718 1618 6022 9109 6626 2998 1380 8314 5772 4669",
    "The glacier carved this valley during the last ice age and left a chain of small lakes.",
    "Let G be a finite group and H a normal subgroup. Then the quotient G/H is again a group.",
    "zxqw kljpoiu 9823412 @#$%^&*!@# kjashdkh qpwoeiruty",
];

/// 720 different support tickets in a fixed mixed order: an issue, how much it hurts, and a detail.
fn ticket(i: usize) -> (String, &'static str) {
    const ISSUES: [(&str, &str); 20] = [
        (
            "We were charged twice for the March subscription.",
            "billing",
        ),
        (
            "I cannot sign in since I changed my phone number.",
            "account",
        ),
        (
            "The checkout page throws error 502 when I pay.",
            "technical",
        ),
        ("We need fifteen more seats for the new team.", "sales"),
        ("The refund you promised never reached our bank.", "billing"),
        ("Please remove a former colleague's access.", "account"),
        ("The mobile app crashes when I open a report.", "technical"),
        ("Can you send a quote for the enterprise plan?", "sales"),
        ("The invoice lists 40 seats but we have 25.", "billing"),
        ("Two profiles exist for the same email address.", "account"),
        ("The export job hangs at 99 percent.", "technical"),
        ("Does the annual plan have a school discount?", "sales"),
        ("VAT was added although we are exempt.", "billing"),
        ("The reset link says it has expired every time.", "account"),
        ("Webhooks stopped arriving after the release.", "technical"),
        ("We would like to extend the trial.", "sales"),
        ("I need last year's receipts for our tax return.", "billing"),
        ("Nobody can change permissions any more.", "account"),
        ("Search returns results from deleted projects.", "technical"),
        ("Could we add the analytics module?", "sales"),
    ];
    const WEIGHT: [&str; 6] = [
        "There is no rush.",
        "We need this sorted by Friday.",
        "Our whole team is blocked right now.",
        "Two people are losing time over it.",
        "Just planning ahead for next quarter.",
        "Customers are calling us about it.",
    ];
    const DETAIL: [&str; 6] = [
        "We run a clinic with 48 staff.",
        "I manage the Leeds office.",
        "Our order number is 97728.",
        "I already checked the help pages.",
        "Please have a person call me.",
        "A reply by email is enough.",
    ];
    // 487 and 720 share no factor, so every combination comes once.
    let j = i * 487 % 720;
    let (issue, dept) = ISSUES[j % 20];
    let text = format!("{issue} {} {}", WEIGHT[j / 20 % 6], DETAIL[j / 120]);
    (text, dept)
}

struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("lemmata_{tag}_{}_{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("schema.json"), SCHEMA).unwrap();
        Self(dir)
    }

    fn path(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_string()
    }

    fn write(&self, name: &str, rows: &[Value]) -> String {
        let text: String = rows.iter().map(|r| format!("{r}\n")).collect();
        let path = self.path(name);
        std::fs::create_dir_all(Path::new(&path).parent().unwrap()).unwrap();
        std::fs::write(&path, text).unwrap();
        path
    }

    /// Tickets of `range` as in-distribution rows, labelled.
    fn tickets(&self, name: &str, range: Range<usize>) -> String {
        let rows: Vec<Value> = range
            .map(|i| {
                let (text, dept) = ticket(i);
                json!({"id": format!("t{i}"), "text": text, "ground_truth": {"dept": dept}})
            })
            .collect();
        self.write(name, &rows)
    }

    /// Tickets of `range` (ids `t...`) and the foreign texts (ids `x...`), without labels.
    fn pool(&self, name: &str, range: Range<usize>) -> String {
        let tickets = range.map(|i| json!({"id": format!("t{i}"), "text": ticket(i).0}));
        let foreign = FOREIGN.iter().enumerate();
        let foreign = foreign.map(|(i, text)| json!({"id": format!("x{i}"), "text": text}));
        self.write(name, &tickets.chain(foreign).collect::<Vec<_>>())
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn lemmata(backend: &str, args: &[&str]) -> Output {
    // Real weights run on the CPU, unless LEMMATA_TEST_DEVICE names another device.
    let device = std::env::var("LEMMATA_TEST_DEVICE").unwrap_or_else(|_| "cpu".into());
    Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .env("LEMMATA_BACKEND", backend)
        .env("LEMMATA_DEVICE", device)
        .env_remove("LEMMATA_TRAJECTORY_FORMAT")
        .env_remove("LEMMATA_PREPROCESSOR")
        .args(args)
        .output()
        .expect("failed to run lemmata")
}

fn ok(out: &Output) -> String {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn error(out: &Output) -> String {
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(!out.status.success(), "it was accepted: {err}");
    err
}

fn fit(backend: &str, dir: &Dir, file: &str, extra: &[&str]) -> Output {
    let (schema, out) = (dir.path("schema.json"), dir.path("ood.json"));
    let args = [
        "ood", "fit", "-f", file, "-s", &schema, "-c", "english", "-o", &out,
    ];
    lemmata(backend, &[&args[..], extra].concat())
}

/// The ids of the rows of `file` that the profile in `dir` flags.
fn flagged(backend: &str, dir: &Dir, file: &str) -> Vec<String> {
    let profile = dir.path("ood.json");
    let args = [
        "ood",
        "score",
        "--profile",
        &profile,
        "-f",
        file,
        "--format",
        "json",
    ];
    let out: Value = serde_json::from_str(&ok(&lemmata(backend, &args))).unwrap();
    let ids: Vec<String> = out["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["is_ood"] == true)
        .map(|e| e["item_id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(out["ood_count"], json!(ids.len()));
    ids
}

fn with_backends(test: impl Fn(&str)) {
    test("mock");
    if native_available(Checkpoint::English) {
        test("native");
    } else {
        eprintln!("models/laya is not installed: ran with the mock only");
    }
}

#[test]
fn fpr_holds_for_tickets_that_the_fit_did_not_see() {
    // The ranges hold 998 of 1000 samples of new tickets when the true rate is `fpr`.
    let check =
        |backend: &str, known: usize, new: usize, fpr: &str, range: RangeInclusive<usize>| {
            let dir = Dir::new("ood_fpr");
            let fitted = dir.tickets("known.jsonl", 0..known);
            ok(&fit(
                backend,
                &dir,
                &fitted,
                &["--question", "dept", "--fpr", fpr],
            ));
            let pool = dir.pool("new.jsonl", known..known + new);
            let (foreign, tickets): (Vec<_>, Vec<_>) = flagged(backend, &dir, &pool)
                .into_iter()
                .partition(|id| id.starts_with('x'));
            let found = format!("{backend} --fpr {fpr}: {tickets:?} of {new}, and {foreign:?}");
            eprintln!("{found}");
            assert!(range.contains(&tickets.len()), "{found}");
            assert!(foreign.len() >= FOREIGN.len() - 1, "{found}");
        };
    with_backends(|backend| {
        if backend == "mock" {
            check(backend, 160, 200, "0.05", 2..=20);
            check(backend, 160, 200, "0.10", 8..=34);
        } else {
            // Fewer items, because real weights are slow on a CPU.
            check(backend, 60, 60, "0.05", 0..=9);
        }
    });
}

#[test]
fn teacher_select_flags_the_rows_that_ood_score_flags() {
    with_backends(|backend| {
        let dir = Dir::new("ood_select");
        let known = dir.tickets("splits/train.jsonl", 0..40);
        ok(&fit(backend, &dir, &known, &["--question", "dept"]));
        let pool = dir.pool("pool.jsonl", 100..112);
        let mut expected = flagged(backend, &dir, &pool);
        expected.sort();
        assert!(expected.len() >= 4, "{backend}: {expected:?}");

        let (splits, profile) = (dir.path("splits"), dir.path("ood.json"));
        let queue = dir.path("queue.jsonl");
        let anomalies = |schema: &str| -> Vec<String> {
            let select = [
                "teacher",
                "select",
                "--unlabeled",
                &pool,
                "--split-dir",
                &splits,
                "--schema",
                schema,
                "--ood",
                &profile,
                "--near-dup-threshold",
                "1",
                "-o",
                &queue,
            ];
            ok(&lemmata(backend, &select));
            let mut ids: Vec<String> = std::fs::read_to_string(&queue)
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str::<Value>(line).unwrap())
                .filter(|row| {
                    row["escalation_reasons"]
                        .to_string()
                        .contains("ood_anomaly")
                })
                .map(|row| row["id"].as_str().unwrap().to_string())
                .collect();
            ids.sort();
            ids
        };
        assert_eq!(anomalies(&dir.path("schema.json")), expected, "{backend}");

        // The energy is that of the profile's question, whatever the schema asks under its name.
        let other = dir.path("other.json");
        let mut schema: Value = serde_json::from_str(SCHEMA).unwrap();
        schema["dept"]["criteria"] = json!({"billing": null, "sales": null});
        std::fs::write(&other, schema.to_string()).unwrap();
        assert_eq!(anomalies(&other), expected, "{backend}, another question");
    });
}

#[test]
fn a_profile_of_another_model_or_of_the_mock_is_refused() {
    let dir = Dir::new("ood_model");
    let known = dir.tickets("known.jsonl", 0..20);
    ok(&fit("mock", &dir, &known, &["--question", "dept"]));
    let profile = dir.path("ood.json");
    let args = ["ood", "score", "--profile", &profile, "-f", &known, "-c"];
    let err = error(&lemmata("mock", &[&args[..], &["multilingual"]].concat()));
    assert!(
        err.contains("was fitted with mock:convaiinnovations/laya, not"),
        "{err}"
    );
    // The weights are the same files, but the mock did not read them.
    let err = error(&lemmata("native", &[&args[..], &["english"]].concat()));
    assert!(err.contains("not convaiinnovations/laya:"), "{err}");
}

#[test]
fn too_few_items_for_the_rate_are_refused_with_the_rate_that_they_hold() {
    let dir = Dir::new("ood_few");
    let ten = dir.tickets("ten.jsonl", 0..10);
    let err = error(&fit("mock", &dir, &ten, &["--question", "dept"]));
    assert!(err.contains("at least 19 in-distribution items"), "{err}");
    assert!(err.contains("--fpr 0.091"), "{err}");
    ok(&fit(
        "mock",
        &dir,
        &ten,
        &["--question", "dept", "--fpr", "0.091"],
    ));
}

#[test]
fn every_spelling_of_a_yes_is_one_class() {
    let dir = Dir::new("ood_yes");
    let yes = [
        json!(true),
        json!(1),
        json!(1.0),
        json!("yes"),
        json!("True"),
        json!("1.0"),
    ];
    let rows: Vec<Value> = (0..40)
        .map(|i| {
            let label = if i % 2 == 0 {
                yes[i / 2 % yes.len()].clone()
            } else {
                json!("no")
            };
            json!({"id": i.to_string(), "text": ticket(i).0, "ground_truth": {"urgent": label}})
        })
        .collect();
    let rows = dir.write("rows.jsonl", &rows);
    let said = ok(&fit("mock", &dir, &rows, &["--question", "urgent"]));
    assert!(said.contains("(2 classes)"), "{said}");
}

#[test]
fn a_profile_from_0_1_5_says_to_fit_it_again() {
    let dir = Dir::new("ood_old");
    let new = dir.tickets("new.jsonl", 0..4);
    let old = dir.write(
        "old.json",
        &[json!({
            "energy_kind": "neg-logsumexp-raw-logits", "name": "tickets", "question_id": "dept",
            "target_classes": ["billing"], "centroids": {"billing": [0.6, 0.8]},
            "class_variances": {"billing": 0.4}, "mean_energy": -1.0, "std_energy": 0.5,
            "energy_threshold": 0.1, "distance_threshold": 1.6, "model": "convaiinnovations/laya",
            "fingerprint": "", "question": {"type": "choice", "instructions": "Which team?",
                                            "criteria": {"billing": null, "sales": null}}
        })],
    );
    let score = lemmata("mock", &["ood", "score", "--profile", &old, "-f", &new]);
    let split = dir.tickets("splits/train.jsonl", 10..12);
    let (splits, schema, queue) = (
        dir.path("splits"),
        dir.path("schema.json"),
        dir.path("queue.jsonl"),
    );
    let select = lemmata(
        "mock",
        &[
            "teacher",
            "select",
            "--unlabeled",
            &new,
            "--split-dir",
            &splits,
            "--schema",
            &schema,
            "--ood",
            &old,
            "-o",
            &queue,
        ],
    );
    for (command, out) in [("ood score", score), ("teacher select", select)] {
        let err = error(&out);
        assert!(
            err.contains("from an older lemmata") && err.contains("again with `lemmata ood fit`"),
            "{command}: {err}"
        );
    }
    assert!(Path::new(&split).exists() && !Path::new(&queue).exists());
}
