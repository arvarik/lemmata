//! `lemmata conformal fit`, `eval`, and `predict`, and the commands that read its profile, run
//! through the binary with the mock backend.

use lemmata::engine::{TrainedInputsFilter, compute_state_merkle_sha256, read_dataset_items};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::{Command, Output};

const LABELS: [&str; 4] = ["billing", "technical", "account", "sales"];

/// 48 different tickets with their departments.
fn ticket(i: usize) -> Value {
    const ISSUES: [(&str, &str); 8] = [
        ("We were charged twice for March.", "billing"),
        ("The checkout page throws error 502.", "technical"),
        ("I cannot sign in with my new phone.", "account"),
        ("We need fifteen more seats.", "sales"),
        ("The refund never reached our bank.", "billing"),
        ("The app crashes when I open a report.", "technical"),
        ("Please remove a former colleague.", "account"),
        ("Can you send a quote for the big plan?", "sales"),
    ];
    const MORE: [&str; 6] = [
        "There is no rush.",
        "The invoice is attached.",
        "Our whole team is blocked right now.",
        "I already read the help pages.",
        "Please call me about the payment.",
        "We may buy more next year.",
    ];
    let (issue, dept) = ISSUES[i % 8];
    json!({"id": format!("t{i}"), "text": format!("{issue} {}", MORE[i / 8]), "dept": dept})
}

/// A directory with a schema of two questions, 24 calibration items, and 24 test items. No item
/// has a label for `urgent`.
struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Self {
        let dir = format!("lemmata_conformal_{tag}_{}", std::process::id());
        let dir = Self(std::env::temp_dir().join(dir));
        let _ = std::fs::remove_dir_all(&dir.0);
        std::fs::create_dir_all(dir.0.join("splits")).unwrap();
        let schema = json!({
            "dept": {"type": "choice", "instructions": "Which team?",
                     "criteria": {"billing": "charges, refunds, invoices", "technical": "errors, crashes",
                                  "account": "sign-in, access", "sales": "plans, quotes, seats"}},
            "urgent": {"type": "noul", "instructions": "Has the customer's work stopped?"},
        });
        std::fs::write(dir.0.join("schema.json"), schema.to_string()).unwrap();
        dir.write("splits/cal.jsonl", (0..24).map(ticket));
        dir.write("test.jsonl", (24..48).map(ticket));
        dir
    }

    fn write(&self, name: &str, rows: impl Iterator<Item = Value>) {
        let text: String = rows.map(|row| format!("{row}\n")).collect();
        std::fs::write(self.0.join(name), text).unwrap();
    }

    fn read(&self, name: &str) -> Value {
        serde_json::from_slice(&std::fs::read(self.0.join(name)).unwrap()).unwrap()
    }

    fn run(&self, line: &str) -> Output {
        Command::new(env!("CARGO_BIN_EXE_lemmata"))
            .args(line.split_whitespace())
            .current_dir(&self.0)
            .env("LEMMATA_BACKEND", "mock")
            .env("LEMMATA_CACHE_DIR", self.0.join("cache"))
            .output()
            .unwrap()
    }

    /// The stdout and the stderr of a command that must work.
    fn ok(&self, line: &str) -> (String, String) {
        let out = self.run(line);
        let text = |bytes| String::from_utf8(bytes).unwrap();
        let (stdout, stderr) = (text(out.stdout), text(out.stderr));
        assert!(out.status.success(), "{line}: {stderr}");
        (stdout, stderr)
    }

    fn json(&self, line: &str) -> Value {
        serde_json::from_str(&self.ok(line).0).unwrap()
    }

    /// Check that the command stops, and says why.
    fn refused(&self, line: &str, why: &str) {
        let out = self.run(line);
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(!out.status.success(), "{line} was accepted: {stderr}");
        assert!(stderr.contains(why), "{line}: {stderr}");
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const FIT: &str = "conformal fit -f splits/cal.jsonl -s schema.json --alpha 0.2 -o conformal.json";
const EVAL: &str = "conformal eval --profile conformal.json --json -f";
const CLASSIFY: &str = "classify --conformal conformal.json -f test.jsonl -s";
const SELECT: &str = "teacher select --conformal conformal.json --unlabeled test.jsonl \
                      --split-dir splits --schema schema.json --output queue.jsonl";

/// One profile gives an item the same set in every command, and `eval` counts those sets.
#[test]
fn every_command_shows_the_set_that_the_profile_gives() {
    let dir = Dir::new("sets");
    let (_, stderr) = dir.ok(FIT);
    assert!(stderr.contains("usable label for 'urgent'"), "{stderr}");
    let profile = dir.read("conformal.json");
    assert_eq!(profile["labelled_items"], json!({"dept": 24}));
    let q_hat = profile["q_hat"]["dept"].as_f64().unwrap();
    assert!(0.0 < q_hat && q_hat < 1.0, "{q_hat}");

    let rows = dir.json("conformal predict --profile conformal.json -f test.jsonl --json");
    let sets: BTreeMap<&str, Vec<&str>> = rows
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let set = row["sets"]["dept"].as_array().unwrap().iter();
            let set = set.map(|label| label.as_str().unwrap()).collect();
            (row["id"].as_str().unwrap(), set)
        })
        .collect();
    let sizes: Vec<usize> = sets.values().map(Vec::len).collect();
    assert_eq!(sizes.len(), 24);
    assert!(
        sizes.contains(&1) && sizes.iter().any(|n| *n > 1),
        "{sizes:?}"
    );

    // `classify` gives the same sets, and its probabilities prove them: a label is in the set
    // when those before it weigh at most the quantile.
    for line in dir
        .ok(&format!("{CLASSIFY} schema.json --format jsonl"))
        .0
        .lines()
    {
        let row: Value = serde_json::from_str(line).unwrap();
        let answer = &row["answers"]["dept"];
        let p = |label: &str| answer["probabilities"][label].as_f64().unwrap();
        let sum: f64 = LABELS.iter().map(|label| p(label)).sum();
        let mut ranked = LABELS;
        ranked.sort_by(|a, b| p(b).total_cmp(&p(a)));
        let (mut set, mut before) = (Vec::new(), 0.0);
        for label in ranked {
            if before <= q_hat + 1e-9 {
                set.push(label);
            }
            before += p(label) / sum;
        }
        assert_eq!(answer["prediction_set"], json!(set), "{row}");
        assert_eq!(sets[row["id"].as_str().unwrap()], set, "{row}");
        assert_eq!(row["answers"]["urgent"].get("prediction_set"), None);
    }
    let (csv, _) = dir.ok(&format!("{CLASSIFY} schema.json --format csv"));
    assert!(
        csv.lines().next().unwrap().ends_with(",prediction_set"),
        "{csv}"
    );

    // `teacher select` flags the items whose set does not hold one label.
    dir.ok(SELECT);
    let queue = std::fs::read_to_string(dir.0.join("queue.jsonl")).unwrap();
    assert!(!queue.is_empty());
    for line in queue.lines() {
        let row: Value = serde_json::from_str(line).unwrap();
        let size = sets[row["id"].as_str().unwrap()].len();
        let flag = json!(format!("conformal_set_size={size}"));
        let reasons = row["escalation_reasons"].as_array().unwrap();
        assert_eq!(reasons.contains(&flag), size != 1, "{row}");
    }

    let report = dir.json(&format!("{EVAL} test.jsonl -s schema.json"));
    assert_eq!(report["target_coverage"], 0.8);
    let dept = &report["questions"]["dept"];
    let share = |n: usize| json!(n as f64 / 24.0);
    let covered = (24..48).map(ticket).filter(|row| {
        let label = row["dept"].as_str().unwrap();
        sets[row["id"].as_str().unwrap()].contains(&label)
    });
    assert_eq!(dept["coverage"], share(covered.count()));
    assert_eq!(dept["labelled_items"], 24);
    assert_eq!(dept["mean_set_size"], share(sizes.iter().sum()));
    let ones = sizes.iter().filter(|n| **n == 1).count();
    assert_eq!(dept["singleton_rate"], share(ones));
    assert_eq!(dept["below_target"], false, "{dept}");

    // Items whose labels do not mean what those of the calibration items mean.
    let moved = |mut row: Value| {
        let at = LABELS.iter().position(|label| row["dept"] == *label);
        row["dept"] = json!(LABELS[(at.unwrap() + 1) % 4]);
        row
    };
    dir.write("moved.jsonl", (24..48).map(ticket).map(moved));
    let report = dir.json(&format!("{EVAL} moved.jsonl"));
    let dept = &report["questions"]["dept"];
    assert_eq!(dept["below_target"], true, "{dept}");
}

/// The sets keep the promise of a profile only for the model of its fit, and only items that did
/// not set their size can show it.
#[test]
fn a_profile_refuses_its_own_items_and_another_model() {
    let dir = Dir::new("refused");
    dir.ok(FIT);
    let own = "24 of the 24 items in splits/cal.jsonl are calibration items";
    dir.refused(&format!("{EVAL} splits/cal.jsonl"), own);
    // One calibration item among the others, in capitals and with another id.
    let mut again = ticket(3);
    again["id"] = json!("again");
    again["text"] = json!(again["text"].as_str().unwrap().to_uppercase());
    dir.write("mixed.jsonl", (24..48).map(ticket).chain([again]));
    let mixed = format!("{EVAL} mixed.jsonl");
    dir.refused(&mixed, "1 of the 25 items in mixed.jsonl are calibration");
    let (_, stderr) = dir.ok(&format!("{mixed} --allow-leakage"));
    assert!(stderr.contains("LEAKAGE OVERRIDDEN"), "{stderr}");

    let other = "was fitted with mock:convaiinnovations/laya, not mock:";
    dir.refused(&format!("{EVAL} test.jsonl -c multilingual"), other);
    dir.refused(&format!("{SELECT} -c multilingual"), other);
    dir.refused(
        &format!("{CLASSIFY} schema.json --temperature 2"),
        "other settings",
    );
    let mut schema = dir.read("schema.json");
    schema["dept"]["criteria"]["sales"] = json!("new customers");
    std::fs::write(dir.0.join("new.json"), schema.to_string()).unwrap();
    dir.refused(&format!("{CLASSIFY} new.json"), "'dept' has changed");
    dir.refused(
        "conformal predict --profile schema.json -t hello",
        "schema.json is not a conformal profile",
    );
    // The reports of `conformal --json` in 0.1: for no question, and for one that nobody asks.
    let mut report = json!({"alpha": 0.1, "quantile_threshold": 0.9, "total_evaluated": 20});
    for share in [
        "target_coverage",
        "empirical_coverage",
        "singleton_rate",
        "multi_label_rate",
    ] {
        report[format!("{share}_pct")] = json!(90.0);
    }
    report["empty_set_rate_pct"] = json!(0.0);
    report["average_set_size"] = json!(1.0);
    let select = SELECT.replace("conformal.json", "old.json");
    let old = |reports: Value| std::fs::write(dir.0.join("old.json"), reports.to_string()).unwrap();
    old(json!({"dept": report}));
    dir.ok(&select);
    old(json!({"topic": report}));
    dir.refused(&select, "'topic', which is not a question");
    old(json!({}));
    dir.refused(&select, "old.json is empty");
}

/// Two wordings of one ticket say little more than one.
#[test]
fn the_calibration_items_of_a_group_count_once() {
    let dir = Dir::new("groups");
    let pairs = (0..24).map(|i| {
        let mut row = ticket(i);
        row["metadata"] = json!({"leakage_group_id": format!("case {}", i / 2)});
        row
    });
    dir.write("pairs.jsonl", pairs);
    // 24 items can show 95 %, and 12 cannot. Then each set holds every label.
    let fit = |file| format!("conformal fit -f {file} -s schema.json --alpha 0.05 -o out.json");
    dir.ok(&fit("splits/cal.jsonl"));
    assert!(dir.read("out.json")["q_hat"]["dept"].as_f64() < Some(1.0));
    let (_, stderr) = dir.ok(&fit("pairs.jsonl"));
    assert!(
        stderr.contains("24 labelled items in 12 groups"),
        "{stderr}"
    );
    assert_eq!(dir.read("out.json")["q_hat"]["dept"], 1.0);

    // The report of a comparison says so too, once for the two models.
    let compare = "compare --paired -b english --candidate multilingual -f test.jsonl -s schema.json \
                   --bootstrap-samples 100 --permutations 100 --json";
    let compare = |cal| dir.ok(&format!("{compare} --cal-file {cal}")).0;
    let count = |report: String| report.matches("24 labelled items in 12 groups").count();
    assert_eq!(count(compare("splits/cal.jsonl")), 0);
    assert_eq!(count(compare("pairs.jsonl")), 1);

    // `defer fit` counts each group once in its Clopper-Pearson bound, with no stale warning.
    let fit = |file| format!("defer fit -v {file} -s schema.json --target-accuracy 0.01 --json");
    let (cal_out, cal_err) = dir.ok(&fit("splits/cal.jsonl"));
    let (pairs_out, pairs_err) = dir.ok(&fit("pairs.jsonl"));
    assert!(!cal_err.contains("groups"), "{cal_err}");
    assert!(
        !pairs_err.contains("counts each item as independent"),
        "{pairs_err}"
    );
    let cal_fit: Value = serde_json::from_str(&cal_out).unwrap();
    let pairs_fit: Value = serde_json::from_str(&pairs_out).unwrap();
    assert_eq!(cal_fit.get("labelled_groups"), None);
    assert_eq!(pairs_fit["labelled_groups"], 12);
    // With 12 groups instead of 24 independent items, the certified lower bound is strictly lower.
    let cal_lb = cal_fit["points"].as_array().unwrap().last().unwrap()["accuracy_lower_bound"]
        .as_f64()
        .unwrap();
    let pairs_lb = pairs_fit["points"].as_array().unwrap().last().unwrap()["accuracy_lower_bound"]
        .as_f64()
        .unwrap();
    assert!(
        pairs_lb < cal_lb,
        "12 groups must yield a lower Clopper-Pearson bound than 24 independent items ({pairs_lb} vs {cal_lb})"
    );
}

/// A model is surer of its training items than of new ones. So sets that are fitted on them are too
/// small, a policy keeps wrong answers, temperatures are too low, and a weight is too high.
#[test]
fn no_fit_takes_the_items_that_the_model_was_trained_on() {
    let dir = Dir::new("trained");
    let questions = lemmata::load_questions_from_file(&dir.0.join("schema.json")).unwrap();
    // The filter holds the cal split too, as that of `finetune` does. Only the digests tell them apart.
    let mut filter = TrainedInputsFilter::default();
    let mut split = |name: &str| {
        let items = read_dataset_items(&dir.0.join(name), &questions).unwrap();
        filter.extend_from(&TrainedInputsFilter::from_items(&items));
        json!({"rows": items.len(), "state_merkle_sha256": compute_state_merkle_sha256(&items)})
    };
    dir.write("splits/train.jsonl", (24..47).map(ticket));
    let provenance =
        json!({"train": split("splits/train.jsonl"), "cal": split("splits/cal.jsonl")});
    let manifest = json!({
        "manifest_version": lemmata::model::TRAINING_MANIFEST_VERSION,
        "run_id": "r", "status": "completed",
        "base_model": {"checkpoint_slug": "english", "repo_id": "convaiinnovations/laya"},
        "method": {"mode": "full"}, "artifacts": {}, "dataset_provenance": provenance,
    });
    std::fs::create_dir_all(dir.0.join("tuned")).unwrap();
    for (name, value) in [
        ("rl_agent_config.json", json!({})),
        ("config.json", json!({"vocab_size": 1000})),
        ("training_manifest.json", manifest),
    ] {
        std::fs::write(dir.0.join("tuned").join(name), value.to_string()).unwrap();
    }
    let filter_file = dir.0.join("tuned/trained_inputs.sha256.bin");
    filter.write_to_file(&filter_file).unwrap();

    let fits = [
        FIT,
        "defer fit -v splits/cal.jsonl -s schema.json --target-accuracy 0.01",
        "calibrate -v splits/cal.jsonl -s schema.json",
        "ensemble --fit-weights splits/cal.jsonl -s schema.json -f test.jsonl",
        "ood fit -f splits/cal.jsonl -s schema.json --question dept -o ood.json",
    ];
    let fits = fits.map(|fit| {
        // An ensemble has two members or more.
        let other = if fit.starts_with("ensemble") {
            "multilingual,"
        } else {
            ""
        };
        let on_cal = format!("{fit} -c {other}tuned");
        let on = |file| on_cal.replace("splits/cal", file);
        (on("splits/train"), on("copy"), on_cal)
    });
    for (on_train, on_copy, on_cal) in &fits {
        dir.ok(on_cal);
        dir.refused(on_train, "23 of the 23 items in splits/train.jsonl");
        // A copy without one of the training rows, and with a new one.
        dir.write("copy.jsonl", (25..48).map(ticket));
        dir.refused(on_copy, "22 of the 23 items in copy.jsonl");
        let (_, stderr) = dir.ok(&format!("{on_copy} --allow-leakage"));
        assert!(stderr.contains("LEAKAGE OVERRIDDEN: 22 of"), "{stderr}");
        // A part of cal looks like training rows, and all of it with new items does not.
        dir.write("copy.jsonl", (0..23).map(ticket));
        dir.refused(on_copy, "its whole cal split");
        dir.write("copy.jsonl", (0..24).chain(47..48).map(ticket));
        dir.ok(on_copy);
    }

    // Artifacts without the filter still know the whole of train.
    std::fs::remove_file(&filter_file).unwrap();
    for (on_train, _, on_cal) in &fits {
        dir.refused(on_train, "23 of the 23 items");
        dir.ok(on_cal);
    }
}
