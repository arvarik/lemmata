//! A model that abstains, and how `defer` goes on from there.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use lemmata::datasource::DataItem;
use lemmata::engine::cascade::fit_samples;
use lemmata::engine::ledger::{LedgerRecord, Rates};
use lemmata::engine::{
    CascadeConfig, CascadeRouter, EvalEngine, EvalOptions, LayaClassifier, SystemTier,
};
use lemmata::model::{Checkpoint, DecisionAnswer, DecisionResult, Question};
use serde_json::{Value, json};

const OPTION: &str = "abstain: none of the other options fits, or the text does not say enough";

fn choice(criteria: Value) -> Value {
    json!({"type": "choice", "instructions": "Which team?", "criteria": criteria})
}

fn allowed(mut question: Value) -> Value {
    question["allow_abstain"] = json!(true);
    question
}

fn read(question: &Value) -> Question {
    serde_json::from_value(question.clone()).unwrap()
}

/// `label` with the probability `p`, and half of the rest for each other option.
fn answer(label: &str, p: f64) -> DecisionAnswer {
    let of = |l: &str| if l == label { p } else { (1.0 - p) / 2.0 };
    let options = ["billing", "technical", "abstain"];
    DecisionAnswer {
        choice: Some(label.into()),
        confidence: p,
        probabilities: options.map(|l| (l.to_string(), of(l))).into(),
        abstained: Some(label == "abstain"),
        ..Default::default()
    }
}

fn result(answer: DecisionAnswer) -> DecisionResult {
    DecisionResult {
        model: "m".into(),
        answers: BTreeMap::from([("team".to_string(), answer)]),
        input_tokens: 1,
        latency_ms: 1.0,
    }
}

#[test]
fn a_choice_gets_the_option_only_when_it_allows_to_abstain() {
    let map = choice(json!({"billing": "invoices", "technical": "bugs"}));
    let list = choice(json!(["billing", "technical"]));
    let own = choice(json!({"Abstain": "unclear", "billing": "invoices"}));
    for question in [&map, &list, &own] {
        assert_eq!(serde_json::to_value(read(question)).unwrap(), *question);
        // Reading what was written adds nothing.
        let written = serde_json::to_value(read(&allowed(question.clone()))).unwrap();
        assert_eq!(serde_json::to_value(read(&written)).unwrap(), written);
    }
    for question in [map, list] {
        let options = read(&allowed(question)).render_options();
        assert_eq!((options.len(), options[2].as_str()), (3, OPTION));
    }
    let own = read(&allowed(own)).render_options();
    assert_eq!(own, ["Abstain: unclear", "billing: invoices"]);
    let noul = allowed(json!({"type": "noul", "instructions": "Urgent?"}));
    assert_eq!(serde_json::to_value(read(&noul)).unwrap(), noul);
}

#[test]
fn abstentions_are_measured_apart_from_mistakes() {
    let question = read(&allowed(choice(json!(["billing", "technical"]))));
    let questions = BTreeMap::from([("team".to_string(), question)]);
    let (mut items, mut results) = (Vec::new(), Vec::new());
    for (i, (gold, label, p)) in [
        ("billing", "billing", 0.9),
        ("technical", "billing", 0.6),
        ("technical", "technical", 0.5),
        // Sure that it cannot say. As an ordinary answer, this is the most confident mistake.
        ("billing", "abstain", 0.95),
        ("abstain", "abstain", 0.7),
    ]
    .into_iter()
    .enumerate()
    {
        let item = DataItem::new(i.to_string(), json!(format!("text {i}")), "test");
        items.push(item.with_ground_truth([("team".to_string(), json!(gold))].into()));
        results.push((i.to_string(), result(answer(label, p))));
    }
    let classifier = LayaClassifier::with_checkpoint(Checkpoint::English);
    let measure = |questions: &BTreeMap<String, Question>, results: &[_]| {
        let engine = EvalEngine::new(&classifier, EvalOptions::default());
        let evaluation = engine.evaluate_results(&items, questions, results);
        evaluation.unwrap().report.overall
    };
    let m = measure(&questions, &results);
    let close = |got: Option<f64>, want: f64| assert!((got.unwrap() - want).abs() < 1e-12);
    close(m.accuracy, 3.0 / 5.0);
    close(m.abstain_rate, 2.0 / 5.0);
    close(m.decided_accuracy, 2.0 / 3.0);
    close(m.overall_selective_risk, 1.0 / 5.0);
    // Right, wrong, right, by confidence. In the best order the mistake is the last one.
    close(m.aurc, (0.0 + 1.0 / 2.0 + 1.0 / 3.0) / 3.0);
    close(m.excess_aurc, 1.0 / 6.0);

    // An option that is only called `abstain` is an answer as any other.
    let plain = choice(json!(["billing", "technical", "abstain"]));
    let questions = BTreeMap::from([("team".to_string(), read(&plain))]);
    for (_, result) in &mut results {
        result.answers.get_mut("team").unwrap().abstained = None;
    }
    let m = measure(&questions, &results);
    let json = serde_json::to_value(&m).unwrap();
    assert!(json.get("abstain_rate").is_none() && json.get("decided_accuracy").is_none());
    close(
        m.aurc,
        (1.0 + 1.0 / 2.0 + 1.0 / 3.0 + 2.0 / 4.0 + 2.0 / 5.0) / 5.0,
    );
}

#[test]
fn an_abstained_item_goes_to_system_2_before_the_threshold() {
    let router = CascadeRouter::new(CascadeConfig {
        risk_threshold: 1.0, // keeps every decided item
        ..Default::default()
    });
    let item = DataItem::new("i", json!("text"), "test");
    let kept = router.route_with_result(&item, result(answer("billing", 0.4)));
    assert_eq!(
        (kept.tier, kept.abstained),
        (SystemTier::System1Fast, false)
    );
    let declined = router.route_with_result(&item, result(answer("abstain", 0.99)));
    assert_eq!(declined.tier, SystemTier::System2Deliberative);
    assert_eq!((declined.risk, declined.abstained), (0.01, true));

    // 100 items: 10 abstentions, and of the 90 decided ones the 10 with a high risk are wrong.
    let mut samples = vec![(0.05, true); 80];
    samples.extend([(0.4, false); 10]);
    samples.extend([(f64::INFINITY, false); 10]);
    let fit = fit_samples(&samples, 0.9, 0.95, 0.01, "m");
    let close = |got: f64, want: f64| assert!((got - want).abs() < 1e-12, "{got}, not {want}");
    // The ledger compares this number with those of models that never abstain.
    assert_eq!(fit.accuracy, Some(0.8));
    let record = LedgerRecord::from_defer(&fit, "m", &Rates::default()).unwrap();
    let cascade = record.cascade.unwrap();
    close(cascade.abstain_rate, 0.1);
    let per_call = Rates::default().system2_cost_per_call_usd;
    close(cascade.system2_cost_per_1k_usd, 0.2 * 1000.0 * per_call);
    let policy = fit.policy.unwrap();
    close(policy.coverage, (1.0 - policy.abstain_rate) * 80.0 / 90.0);
    close(policy.abstain_rate, 0.1);
    close(policy.deferral_rate, 0.1);
    close(policy.kept_accuracy, 1.0);
    // System 2 reads the abstentions too.
    close(policy.deferral_cost_per_1000, 0.2 * 1000.0 * 0.01);
}

/// A new folder with these files.
fn folder(name: &str, files: &[(&str, String)]) -> PathBuf {
    let name = format!("lemmata_m5_abstain_{name}_{}", std::process::id());
    let dir = std::env::temp_dir().join(name);
    std::fs::create_dir_all(&dir).unwrap();
    for (file, text) in files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    dir
}

fn jsonl(rows: impl Iterator<Item = Value>) -> String {
    rows.map(|row| format!("{row}\n")).collect()
}

/// What a command that must succeed prints in `dir`, on stdout and on stderr.
fn lemmata(dir: &Path, args: &str) -> (String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .env("LEMMATA_BACKEND", "mock")
        .current_dir(dir)
        .args(args.split_whitespace())
        .output()
        .unwrap();
    let [stdout, stderr] = [out.stdout, out.stderr].map(|s| String::from_utf8(s).unwrap());
    assert!(out.status.success(), "{args}: {stderr}");
    (stdout, stderr)
}

fn lemmata_json(dir: &Path, args: &str) -> Value {
    serde_json::from_str(&lemmata(dir, args).0).unwrap()
}

#[test]
fn the_commands_report_abstentions_apart_from_deferrals() {
    let criteria = json!({"billing": "refunds and invoices", "technical": "crashes and errors"});
    let schema = json!({"team": allowed(choice(criteria))});
    let rows = (0..40).map(|i| match i % 4 {
        0 => json!({"id": i, "text": format!("{OPTION} {i}"), "label": "technical"}),
        _ => json!({"id": i, "text": format!("refunds and invoices {i}"), "label": "billing"}),
    });
    let dir = folder(
        "defer",
        &[
            ("schema.json", schema.to_string()),
            ("rows.jsonl", jsonl(rows)),
        ],
    );

    let (answers, _) = lemmata(&dir, "classify -s schema.json -f rows.jsonl --format jsonl");
    for (i, line) in answers.lines().enumerate() {
        let row: Value = serde_json::from_str(line).unwrap();
        let answer = &row["answers"]["team"];
        assert_eq!(answer["abstained"], i % 4 == 0, "{line}");
        assert_eq!(answer["abstain_prob"], answer["probabilities"]["abstain"]);
    }
    // An abstention needs a review, however sure of it the model is. An ensemble abstains too.
    let pool =
        "ensemble -s schema.json --checkpoints english,deberta-v3 --export-ensemble pool.json";
    lemmata(&dir, pool);
    for model in ["--escalate-only", "--ensemble pool.json"] {
        let review = format!("classify -s schema.json -f rows.jsonl --format jsonl {model}");
        let review = lemmata(&dir, &review).0;
        let abstained = review.matches(r#""abstained":true"#).count();
        assert_eq!(abstained, 10, "{review}");
    }

    let report = lemmata_json(&dir, "test -s schema.json -f rows.jsonl --json");
    assert_eq!(report["abstain_rate"], 0.25, "{report}");
    assert_eq!(report["decided_accuracy"], 1.0);
    assert_eq!(report["overall_selective_risk"], 0.0);
    // The share of the items that `--escalate-only` lists.
    assert_eq!(report["act_escalate_rate"], 0.25);

    let fit = "defer fit -s schema.json --val-data rows.jsonl --target-accuracy 0.5 --json \
               --export-policy policy.json";
    let policy = &lemmata_json(&dir, fit)["policy"];
    let shares = ["coverage", "abstain_rate", "deferral_rate", "kept_accuracy"];
    assert_eq!(
        shares.map(|s| policy[s].as_f64()),
        [0.75, 0.25, 0.0, 1.0].map(Some)
    );

    let run = "defer run -s schema.json -f rows.jsonl --policy policy.json";
    let decisions = lemmata_json(&dir, &format!("{run} --json"));
    for (i, decision) in decisions.as_array().unwrap().iter().enumerate() {
        let tier = ["system2_deliberative", "system1_fast"][usize::from(i % 4 != 0)];
        assert_eq!(decision["tier"], tier, "{decision}");
    }
    let (table, summary) = lemmata(&dir, run);
    assert_eq!(
        table.matches("🤷 ABSTAIN (System 2)").count(),
        10,
        "{table}"
    );
    for line in [
        "System 1 keeps 75.0% of the items. The model abstained on 25.0%. The threshold defers 0.0%.",
        "Accuracy of the kept items with a label: 100.0%",
    ] {
        assert!(summary.contains(line), "{summary}");
    }
}

/// The model answers the question of every node, also of those that an item does not reach. What it
/// says there decides nothing.
#[test]
fn only_the_nodes_on_the_path_of_an_item_defer_it() {
    let cards = choice(json!({"pin": "change the code", "stolen": "lost or stolen"}));
    let loans = choice(json!({"rate": "how much interest", "early": "pay back sooner"}));
    let tree = json!({
        "coarse": choice(json!({"cards": "debit card", "loans": "mortgage interest"})),
        "branches": {"cards": cards, "loans": allowed(loans)},
    });
    // Without its topic, each of these texts makes the question of the loans abstain.
    let rows = |from: usize| {
        (from..from + 40).map(|i| match i % 4 {
            0 => json!({"id": i, "text": format!("mortgage interest {i} {OPTION}"), "label": "loans/rate"}),
            _ => json!({"id": i, "text": format!("debit card lost or stolen {i} {OPTION}"), "label": "cards/stolen"}),
        })
    };
    let dir = folder(
        "path",
        &[
            ("tree.json", tree.to_string()),
            ("rows.jsonl", jsonl(rows(0))),
            ("train.jsonl", jsonl(rows(100))),
        ],
    );
    let from = "-s tree.json -f rows.jsonl";
    let listed = |out: &str| -> Vec<i64> {
        let rows = out
            .lines()
            .map(|l| serde_json::from_str::<Value>(l).unwrap());
        rows.map(|r| r["id"].as_str().unwrap().parse().unwrap())
            .collect()
    };
    let loans: Vec<i64> = (0..40).step_by(4).collect();

    let review = format!("classify {from} --format jsonl --escalate-only");
    assert_eq!(listed(&lemmata(&dir, &review).0), loans);

    let report = lemmata_json(&dir, &format!("taxonomy eval {from} --json"));
    assert_eq!(report["abstain_rate"], 0.25);
    let fit = "defer fit -s tree.json --val-data rows.jsonl --target-accuracy 0.5 --json \
               --export-policy policy.json";
    let policy = &lemmata_json(&dir, fit)["policy"];
    assert_eq!(
        [&policy["abstain_rate"], &policy["coverage"]],
        [&json!(0.25), &json!(0.75)]
    );
    let run = format!("defer run {from} --policy policy.json --json");
    for (i, decision) in lemmata_json(&dir, &run)
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        assert_eq!(decision["tier"] == "system1_fast", i % 4 != 0, "{decision}");
    }

    let select = "teacher select -s tree.json --unlabeled rows.jsonl --split-dir . --only-flagged \
                  --near-dup-threshold 1 --policy policy.json -o queue.jsonl";
    lemmata(&dir, select);
    let queue = std::fs::read_to_string(dir.join("queue.jsonl")).unwrap();
    let mut queued = listed(&queue);
    queued.sort();
    assert_eq!(queued, loans);
    assert_eq!(queue.matches(r#""abstained""#).count(), 10, "{queue}");
}

#[test]
fn a_path_that_ends_in_an_abstention_claims_the_labels_above_it() {
    let cards = choice(json!({"pin": "change the code", "stolen": "lost or stolen"}));
    let tree = json!({
        "coarse": choice(json!({"cards": "debit card", "loans": "mortgage interest"})),
        "branches": {"cards": allowed(cards)},
    });
    let texts = ["debit card lost or stolen", &format!("debit card {OPTION}")];
    let rows = texts.map(|text| json!({"text": text, "label": "cards/stolen"}));
    let dir = folder(
        "taxonomy",
        &[
            ("tree.json", tree.to_string()),
            ("rows.jsonl", jsonl(rows.into_iter())),
        ],
    );
    // No path score is below 0, so only the abstention escalates an item.
    let from = "-s tree.json -f rows.jsonl --path-threshold 0";
    let routed = lemmata(&dir, &format!("taxonomy run {from} --format jsonl")).0;
    let routed: Vec<Value> = routed
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(
        routed.iter().map(|r| &r["path"]).collect::<Vec<_>>(),
        [&json!(["cards", "stolen"]), &json!(["cards", "abstain"])]
    );
    assert_eq!(routed[0]["escalated"], false);
    assert_eq!(routed[1]["escalated"], true);
    assert_eq!(routed[1]["escalation_reason"], "The model abstained");

    let report = lemmata_json(&dir, &format!("taxonomy eval {from} --json"));
    assert_eq!(report["abstain_rate"], 0.5);
    let paths = &report["taxonomy"];
    for (metric, want) in [
        ("hierarchical_precision", 1.0),
        ("hierarchical_recall", 3.0 / 4.0),
        ("exact_match", 0.5),
        ("escalation_rate", 0.5),
        ("kept_accuracy", 1.0),
    ] {
        assert_eq!(paths[metric], want, "{metric}: {paths:#}");
    }
}
