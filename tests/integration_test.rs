use lemmata::benchmark::{BenchMode, BenchmarkRunner};
use lemmata::datasource::{DataItem, DataSource, MemorySource};
use lemmata::engine::{
    AttestationEngine, AttributionEngine, CalibratedAgentConfig, CalibrationLoss, CalibrationTuner,
    CascadeConfig, CascadeRouter, ClassifierConfig, ConformalEngine, ConsensusEngine,
    ConsensusStatus, DecisionCache, EvalEngine, EvalOptions, GuardAction, HierarchicalRouter,
    LayaClassifier, SchemaSynthesizer, StatsEngine, SystemStatsReport, SystemTier,
};
use lemmata::model::{Checkpoint, HierarchicalSchema, Question, QuestionType, inspect_safetensors};
use lemmata::resolve_data_source_filtered;
use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

#[test]
fn test_laya_question_schemas() {
    let q_choice = Question::new_choice(
        "Route this ticket to department",
        vec!["billing".into(), "technical".into(), "sales".into()],
    );
    assert_eq!(q_choice.qtype, QuestionType::Choice);
    assert_eq!(q_choice.render_options().len(), 3);

    let q_score = Question::new_score(
        "Rate urgency level",
        vec!["low".into(), "med".into(), "high".into()],
    );
    assert_eq!(q_score.qtype, QuestionType::Score);
    assert_eq!(q_score.render_options().len(), 3);

    let q_noul = Question::new_noul("Is customer churning?");
    assert_eq!(q_noul.qtype, QuestionType::Noul);
    assert_eq!(q_noul.render_options().len(), 2);
}

#[test]
fn test_schema_validation() {
    let q_valid = Question::new_choice("Department", vec!["billing".into(), "technical".into()]);
    let res = q_valid.validate("dept", 192);
    assert!(res.is_ok());

    let q_invalid = Question::new_choice("Single", vec!["only_one".into()]);
    let err = q_invalid.validate("single", 192);
    assert!(err.is_err());
}

#[test]
fn test_memory_source_and_classification() {
    let mut questions = BTreeMap::new();
    questions.insert(
        "dept".into(),
        Question::new_choice("Pick department", vec!["billing".into(), "sales".into()]),
    );
    questions.insert("churn".into(), Question::new_noul("Is churn likely?"));

    let items = vec![
        DataItem::new(
            "item_1",
            serde_json::json!({ "text": "Please refund my invoice payment billing charge" }),
            "test_mem",
        ),
        DataItem::new(
            "item_2",
            serde_json::json!({ "text": "I am canceling my plan and leaving sales contracts" }),
            "test_mem",
        ),
    ];

    let source = MemorySource::new("test", items);
    let read_items = source.read_items().unwrap();
    assert_eq!(read_items.len(), 2);

    let classifier = LayaClassifier::with_checkpoint(Checkpoint::English);
    let results = classifier.classify_batch(&read_items, &questions).unwrap();

    assert_eq!(results.len(), 2);
    let (id, res) = &results[0];
    assert_eq!(id, "item_1");
    assert!(res.answers.contains_key("dept"));
    assert!(res.answers.contains_key("churn"));
    assert_eq!(res.answers["dept"].choice.as_deref(), Some("billing"));
}

#[test]
fn test_evaluator_with_ground_truth() {
    let mut questions = BTreeMap::new();
    questions.insert(
        "department".into(),
        Question::new_choice(
            "Department triage",
            vec!["billing".into(), "technical".into()],
        ),
    );

    let mut gt1 = BTreeMap::new();
    gt1.insert(
        "department".into(),
        serde_json::Value::String("billing".into()),
    );

    let mut gt2 = BTreeMap::new();
    gt2.insert(
        "department".into(),
        serde_json::Value::String("technical".into()),
    );

    let items = vec![
        DataItem::new(
            "t1",
            serde_json::json!({ "text": "Invoice duplicate payment billing issue" }),
            "test",
        )
        .with_ground_truth(gt1),
        DataItem::new(
            "t2",
            serde_json::json!({ "text": "System error stack trace technical bug crash" }),
            "test",
        )
        .with_ground_truth(gt2),
    ];

    let classifier = LayaClassifier::with_checkpoint(Checkpoint::English);
    let engine = EvalEngine::new(&classifier, EvalOptions::default());
    let metrics = engine.evaluate(&items, &questions).unwrap().report.overall;

    assert_eq!(metrics.sample_count, 2);
    assert_eq!(metrics.accuracy, Some(1.0));
    assert!(metrics.ece.unwrap() >= 0.0);
    assert!(metrics.brier_score.unwrap() >= 0.0);
}

#[test]
fn test_benchmark_runner() {
    let items = vec![
        DataItem::new(
            "b1",
            serde_json::json!({ "text": "Fast path benchmark query 1" }),
            "test",
        ),
        DataItem::new(
            "b2",
            serde_json::json!({ "text": "Fast path benchmark query 2" }),
            "test",
        ),
    ];

    let mut questions = BTreeMap::new();
    questions.insert("q1".into(), Question::new_noul("Is active?"));

    let classifier = LayaClassifier::with_checkpoint(Checkpoint::Multilingual);
    let runner = || BenchmarkRunner::new(&classifier).with_warmup(1);
    for mode in [BenchMode::Sequential, BenchMode::Batched] {
        let report = runner().with_mode(mode).run(&items, &questions, 2).unwrap();
        // The warm-up and the first answer, which loads the weights, are not in the numbers.
        assert_eq!((report.total_items, report.total_questions), (4, 4));
        assert!(report.throughput_items_per_sec > 0.0);
        assert!(report.speed.latency_p50_ms >= 0.0);
        // Two iterations read every token twice, and the answers are those of the last one.
        let tokens: usize = report.answers.iter().map(|(_, r)| r.input_tokens).sum();
        assert_eq!((report.answers.len(), report.total_tokens), (2, 2 * tokens));

        let cold = runner().with_mode(mode).with_cold_load(true);
        let cold = cold.run(&items, &questions, 2).unwrap();
        assert_eq!((cold.total_items, cold.answers.len()), (5, 2));
        assert!(cold.speed.total_elapsed_secs * 1000.0 >= cold.cold_load_ms);
    }
}

#[test]
fn test_conformal_prediction_engine() {
    let mut questions: BTreeMap<String, Question> = BTreeMap::new();
    let q = Question::new_choice("Dept", vec!["billing".into(), "technical".into()]);
    questions.insert("dept".to_string(), q.clone());

    let mut gt1 = BTreeMap::new();
    gt1.insert("dept".into(), serde_json::Value::String("billing".into()));

    let items = vec![
        DataItem::new(
            "c1",
            serde_json::json!({ "text": "payment billing invoice" }),
            "test",
        )
        .with_ground_truth(gt1),
    ];

    let classifier = LayaClassifier::with_checkpoint(Checkpoint::English);
    let (report, prediction_items) =
        ConformalEngine::evaluate(&classifier, &items, "dept", &q, 0.10).unwrap();

    assert_eq!(report.total_evaluated, 1);
    assert!(!prediction_items.is_empty());
    assert!(!prediction_items[0].prediction_set.is_empty());
}

#[test]
fn test_attribution_explain_engine() {
    let q = Question::new_choice("Dept", vec!["billing".into(), "technical".into()]);
    let classifier = LayaClassifier::with_checkpoint(Checkpoint::English);
    let engine = AttributionEngine::new(&classifier);

    let report = engine
        .explain(
            "We need a refund on invoice charges",
            "dept",
            &q,
            "billing",
            "technical",
        )
        .unwrap();

    assert_eq!(report.target_choice, "billing");
    assert_eq!(report.contrast_choice, "technical");
    assert!(!report.attributions.is_empty());
}

#[test]
fn test_safetensors_inspector_on_local_weights() {
    let path = Path::new("models/laya/model.safetensors");
    if path.exists() {
        let rep = inspect_safetensors(path).unwrap();
        assert!(rep.total_tensors > 100);
        assert!(rep.total_parameters > 300_000_000);
        assert!(rep.is_laya_compatible);
        assert!(rep.has_act_head);
    }
}

#[test]
fn test_consensus_ensemble_engine() {
    let items = vec![
        DataItem::new(
            "ens_1",
            serde_json::json!({ "text": "Please refund duplicate invoice payment billing" }),
            "test",
        ),
        DataItem::new(
            "ens_2",
            serde_json::json!({ "text": "Production server outage crash error" }),
            "test",
        ),
    ];

    let mut questions = BTreeMap::new();
    questions.insert(
        "dept".into(),
        Question::new_choice("Department", vec!["billing".into(), "technical".into()]),
    );

    let engine = ConsensusEngine::new(vec![
        Checkpoint::English,
        Checkpoint::Multilingual,
        Checkpoint::TypedDecisions,
    ])
    .with_threshold(0.20);

    let results = engine.evaluate_batch(&items, &questions).unwrap();
    assert_eq!(results.len(), 2);

    for res in &results {
        assert!(res.questions.contains_key("dept"));
        let q_cons = &res.questions["dept"];
        assert!(q_cons.consensus_confidence > 0.0);
        assert_eq!(q_cons.checkpoint_votes.len(), 3);
        assert!(matches!(
            res.overall_status,
            ConsensusStatus::Agreed | ConsensusStatus::Disputed
        ));
    }
}

/// `--ensemble` scores with a pooled ensemble where one model scores: a pool of one is its
/// member, and a pool of several averages the members' probabilities by weight.
#[test]
fn ensemble_scores_where_one_model_does() {
    let items = vec![
        DataItem::new(
            "e1",
            serde_json::json!({ "text": "Please refund the duplicate invoice payment" }),
            "test",
        ),
        DataItem::new(
            "e2",
            serde_json::json!({ "text": "Production server outage, crash, cancel now" }),
            "test",
        ),
    ];
    let questions = BTreeMap::from([
        (
            "dept".to_string(),
            Question::new_choice(
                "Department",
                vec!["billing".into(), "technical".into(), "sales".into()],
            ),
        ),
        (
            "urgency".to_string(),
            Question::new_score(
                "Urgency",
                vec!["low".into(), "medium".into(), "high".into()],
            ),
        ),
        (
            "churn".to_string(),
            Question::new_noul("Is the customer about to cancel?"),
        ),
    ]);
    let members = [Checkpoint::English, Checkpoint::DebertaV3ZeroShot];
    let alone: Vec<_> = members
        .iter()
        .map(|&c| {
            LayaClassifier::with_checkpoint(c)
                .classify_batch(&items, &questions)
                .unwrap()
        })
        .collect();

    // A pool of one gives its member's answers exactly.
    let one = ConsensusEngine::new([Checkpoint::English])
        .with_weights(vec![1.0])
        .unwrap();
    let one = LayaClassifier::new(one.into_config());
    for ((_, pooled), (_, member)) in one
        .classify_batch(&items, &questions)
        .unwrap()
        .iter()
        .zip(&alone[0])
    {
        assert_eq!(
            serde_json::to_value(&pooled.answers).unwrap(),
            serde_json::to_value(&member.answers).unwrap()
        );
    }

    // A pool of two: the weighted mean of the members' probabilities, and the rest read off it.
    let engine = ConsensusEngine::new(members)
        .with_weights(vec![0.7, 0.3])
        .unwrap();
    let id = engine.id();
    assert!(
        id.starts_with("ensemble:") && id.len() == "ensemble:".len() + 12,
        "{id}"
    );
    let pooled = LayaClassifier::new(engine.into_config());
    let decisions = pooled.classify_batch(&items, &questions).unwrap();
    for (i, (item_id, dec)) in decisions.iter().enumerate() {
        assert_eq!(item_id, &items[i].id);
        assert_eq!(dec.model, format!("mock:{id}"));
        for (qid, ans) in &dec.answers {
            let mean = |label: &str| {
                0.7 * alone[0][i].1.answers[qid].probabilities[label]
                    + 0.3 * alone[1][i].1.answers[qid].probabilities[label]
            };
            for (label, &p) in &ans.probabilities {
                assert!(
                    (p - mean(label)).abs() < 1e-4,
                    "{qid}/{label}: {p} vs {}",
                    mean(label)
                );
            }
            let top = ans.probabilities.values().copied().fold(0.0, f64::max);
            match ans.qtype {
                QuestionType::Choice => {
                    assert_eq!(ans.probabilities[ans.choice.as_deref().unwrap()], top)
                }
                QuestionType::Score => {
                    let expected: f64 = (0..3).map(|l| l as f64 * mean(&l.to_string())).sum();
                    assert!((ans.score.unwrap() - expected).abs() < 1e-3);
                }
                QuestionType::Noul => assert_eq!(ans.noul, Some(ans.probabilities["true"])),
            }
        }
    }

    // The decision cache keys on the members and their weights.
    let with = |w: Vec<f64>| {
        let e = ConsensusEngine::new(members).with_weights(w).unwrap();
        lemmata::engine::fingerprint(&LayaClassifier::new(e.into_config())).unwrap()
    };
    assert_ne!(with(vec![0.7, 0.3]), with(vec![0.3, 0.7]));
}

/// A member's new calibration changes its probabilities, so the ensemble's cache key changes too.
#[test]
fn ensemble_cache_key_follows_member_calibration() {
    let dir = std::env::temp_dir().join(format!("lemmata_ens_cal_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("rl_agent_config.json"), "{}").unwrap();
    std::fs::write(dir.join("config.json"), r#"{"vocab_size": 1000}"#).unwrap();
    let key = || {
        let member = lemmata::model::ModelSpec::resolve(dir.to_str().unwrap(), None).unwrap();
        let engine = ConsensusEngine::new([member, Checkpoint::English.into()]);
        lemmata::engine::fingerprint(&LayaClassifier::new(engine.into_config())).unwrap()
    };
    let before = key();
    std::fs::write(
        dir.join("lemmata_calibration.json"),
        r#"{"checkpoint": "local", "temperature": 2.5, "temperature_by_options": {"choice:2": 2.5}}"#,
    )
    .unwrap();
    let after = key();
    let _ = std::fs::remove_dir_all(&dir);
    assert_ne!(before, after);
}

#[test]
fn test_schema_synthesizer_induction() {
    let synth = SchemaSynthesizer::new(Checkpoint::English).with_text_col("text");

    let csv_path = Path::new("data/feedback_dataset.csv");
    let result = synth.infer_from_file(csv_path).unwrap();

    assert!(result.total_questions >= 1);
    assert!(result.total_samples_analyzed > 0);

    // Verify questions fit within ModernBERT English 192 head budget
    for (qid, (tokens, budget)) in &result.token_budgets {
        assert!(
            *tokens <= *budget,
            "Question '{}' tokens ({}) exceeded budget ({})",
            qid,
            tokens,
            budget
        );
    }
}

#[test]
fn test_multi_label_classification() {
    let mut questions = BTreeMap::new();
    questions.insert(
        "tags".into(),
        Question::new_choice(
            "Select all relevant tags",
            vec![
                "billing".into(),
                "urgent".into(),
                "refund".into(),
                "sales".into(),
            ],
        ),
    );

    let item = DataItem::new(
        "multi_1",
        serde_json::json!({ "text": "Urgent immediate billing payment refund issue" }),
        "test",
    );

    let cfg = ClassifierConfig {
        checkpoint: Checkpoint::English,
        multi_label: true,
        multi_label_threshold: 0.35,
        ..Default::default()
    };
    let classifier = LayaClassifier::new(cfg);

    let res = classifier.classify(&item.state, &questions).unwrap();
    let ans = &res.answers["tags"];

    assert!(ans.selected_labels.is_some());
    let selected = ans.selected_labels.as_ref().unwrap();
    // At least billing and refund or urgent should be selected
    assert!(!selected.is_empty());
    assert!(selected.contains(&"billing".to_string()) || selected.contains(&"refund".to_string()));
}

#[test]
fn test_decision_cache_integration() {
    let mut questions = BTreeMap::new();
    questions.insert(
        "dept".into(),
        Question::new_choice("Department", vec!["billing".into(), "technical".into()]),
    );

    let classifier = LayaClassifier::with_checkpoint(Checkpoint::English);
    let mut cache = DecisionCache::in_memory();

    let original_text = "Please refund duplicate charge on invoice";
    let state = serde_json::Value::String(original_text.into());
    let schema_hash = "dept_schema";

    // 1. Initial lookup is a miss
    assert!(cache.lookup(original_text, schema_hash).is_none());

    // 2. Classify and insert into cache
    let decision = classifier.classify(&state, &questions).unwrap();
    cache.insert(original_text, schema_hash, &decision);

    // 3. The exact text hits and runs no model
    let hit = cache
        .lookup(original_text, schema_hash)
        .expect("exact cache hit");
    assert_eq!(hit.answers["dept"].choice, decision.answers["dept"].choice);
    assert_eq!(hit.latency_ms, 0.0);

    // 4. A paraphrase misses: the cache never guesses from similar text
    let paraphrased_text = "Can I get a refund for a duplicate invoice charge?";
    assert!(cache.lookup(paraphrased_text, schema_hash).is_none());

    assert_eq!(cache.stats().hits, 1);
    assert_eq!(cache.stats().misses, 2);
}

#[test]
fn test_cost_aware_cascade_pareto_tuning() {
    let mut questions = BTreeMap::new();
    questions.insert(
        "dept".into(),
        Question::new_choice("Department", vec!["billing".into(), "technical".into()]),
    );

    let items = vec![
        DataItem::new(
            "s1",
            serde_json::json!({ "text": "Invoice refund payment billing charge" }),
            "test",
        )
        .with_ground_truth(BTreeMap::from([(
            "dept".into(),
            serde_json::json!("billing"),
        )])),
        DataItem::new(
            "s2",
            serde_json::json!({ "text": "Server crash bug exception stack trace" }),
            "test",
        )
        .with_ground_truth(BTreeMap::from([(
            "default".into(),
            serde_json::json!("technical"),
        )])),
    ];

    let classifier = LayaClassifier::with_checkpoint(Checkpoint::English);
    let fit = CascadeRouter::fit(&items, &questions, &classifier, 0.95, 0.95, 0.005).unwrap();
    // Two labelled items cannot show 95% accuracy at 95% confidence.
    assert_eq!(fit.labelled_items, 2);
    assert!(fit.policy.is_none());
    assert!(fit.min_items_needed > 2);

    let router = CascadeRouter::new(CascadeConfig::default());
    let decision = router.route(&items[0], &questions, &classifier).unwrap();

    assert_eq!(decision.tier, SystemTier::System1Fast);
    assert_eq!(decision.cost_usd, 0.0);
    assert!(decision.risk < 0.45);
}

#[test]
fn test_cryptographic_attestation_and_merkle_chain() {
    let mut engine = AttestationEngine::new("enterprise_hmac_secret_2026");

    let item1 = DataItem::new(
        "item_1",
        serde_json::json!({ "text": "Urgent invoice refund" }),
        "test",
    );
    let item2 = DataItem::new(
        "item_2",
        serde_json::json!({ "text": "Account login compromise" }),
        "test",
    );

    let mut questions = BTreeMap::new();
    questions.insert(
        "dept".into(),
        Question::new_choice("Department", vec!["billing".into(), "technical".into()]),
    );
    let classifier = LayaClassifier::with_checkpoint(Checkpoint::English);
    let decision = classifier.classify(&item1.state, &questions).unwrap();

    let rec1 = engine
        .create_receipt(
            &item1,
            &decision,
            Some("RULE_REFUND"),
            GuardAction::Allow,
            "schema_v1",
        )
        .unwrap();

    let rec2 = engine
        .create_receipt(
            &item2,
            &decision,
            Some("RULE_SECURITY"),
            GuardAction::Escalate,
            "schema_v1",
        )
        .unwrap();

    assert_eq!(rec1.parent_hash, AttestationEngine::GENESIS_HASH);
    assert_eq!(rec2.parent_hash, rec1.receipt_digest);

    // Verify valid ledger
    let ledger = vec![rec1.clone(), rec2.clone()];
    let report = AttestationEngine::verify_ledger(&ledger, "enterprise_hmac_secret_2026");
    assert!(report.chain_intact);
    assert_eq!(report.valid_receipts, 2);
    assert_eq!(report.invalid_receipts, 0);

    // Verify tampered parent hash breaks chain
    let mut tampered_rec2 = rec2.clone();
    tampered_rec2.parent_hash = "corrupted_hash".to_string();
    let broken_report = AttestationEngine::verify_ledger(
        &[rec1.clone(), tampered_rec2],
        "enterprise_hmac_secret_2026",
    );
    assert!(!broken_report.chain_intact);

    // Verify tampered confidence breaks cryptographic digest verification
    let mut tampered_conf_rec = rec1.clone();
    tampered_conf_rec.confidences.insert("dept".into(), 0.01);
    let conf_report =
        AttestationEngine::verify_ledger(&[tampered_conf_rec], "enterprise_hmac_secret_2026");
    assert!(!conf_report.chain_intact && conf_report.invalid_receipts > 0);
}

/// It counted words, and gave each option the same share. It counts with the tokenizer of the model
/// now, and a short option leaves its room to a long one.
#[test]
fn schema_optimize_fits_a_question_into_the_head_budget_of_the_model() {
    let dir = std::env::temp_dir().join(format!("lemmata_optimize_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let model = dir.join("model");
    std::fs::create_dir_all(&model).unwrap();
    // Each word is a token, and so is each run of other signs.
    let tokenizer = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
        "decoder": null, "model": {"type": "WordLevel", "vocab": {"?": 0}, "unk_token": "?"},
    });
    std::fs::write(model.join("tokenizer.json"), tokenizer.to_string()).unwrap();
    let config = r#"{"max_len": 512, "head_max_len": 100}"#;
    std::fs::write(model.join("rl_agent_config.json"), config).unwrap();

    // 57 tokens for the instructions, 46 for billing, and 7 for each of the others: 17 too many.
    let instructions = format!("Which team?{}", " please".repeat(51));
    let billing = "invoices and refunds, a stolen card that was charged twice, late fees, \
        tax forms, currency exchange, the date of the next payment, or anything else that has to \
        do with this,\ngift cards bought online.";
    let kept = "invoices and refunds, a stolen card that was charged twice, late fees, \
        tax forms, currency exchange, gift cards bought online.";
    let names: BTreeMap<String, &str> = (0..25).map(|i| (format!("r{i}"), "a, b")).collect();
    let schema = serde_json::json!({
        "dept": {"type": "choice", "instructions": instructions, "criteria": {
            "technical": "errors and crashes.", "billing": billing, "sales": "prices and quotes.",
        }},
        // The model reads 49 tokens of the first option, so the second one keeps all of its own.
        "kind": {"type": "choice", "instructions": "Which kind?", "criteria": {
            "long": "word ".repeat(60).trim(), "fruit": "red apples, ".repeat(8).trim(),
        }},
        // No choice of clauses makes room for so many options.
        "reason": {"type": "choice", "instructions": "Why?", "criteria": names},
    });
    let (input, output) = (dir.join("schema.json"), dir.join("short.json"));
    std::fs::write(&input, schema.to_string()).unwrap();
    let optimize = |args: &[&str]| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_lemmata"));
        command.args(["schema", "optimize", "--diff", "--schema"]);
        command.arg(&input).arg("--output").arg(&output).args(args);
        command.env("LEMMATA_MODELS_DIR", dir.join("none"));
        let done = command.output().unwrap();
        let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).to_string();
        (
            done.status.success(),
            text(&done.stdout),
            text(&done.stderr),
        )
    };

    // Without the files of the model, nothing is counted.
    let (ok, _, err) = optimize(&["-c", "multilingual"]);
    assert!(!ok && err.contains("lemmata models download"), "{err}");
    assert!(!output.exists());
    // More than the model reads is no budget.
    let (ok, _, err) = optimize(&["-c", model.to_str().unwrap(), "--budget", "101"]);
    assert!(!ok && err.contains("100 tokens"), "{err}");

    let (ok, out, err) = optimize(&["-c", model.to_str().unwrap()]);
    assert!(ok, "{err}");
    assert!(
        out.contains("dept") && out.contains("117 tok") && out.contains("100 tok"),
        "{out}"
    );
    assert!(err.contains("'reason' takes"), "{err}");
    assert!(err.contains("The model cuts"), "{err}");
    assert!(err.contains("1 option(s) of 'kind'"), "{err}");
    let short = std::fs::read_to_string(&output).unwrap();
    let short: serde_json::Value = serde_json::from_str(&short).unwrap();
    let mut expected = schema.clone();
    expected["dept"]["criteria"]["billing"] = kept.into();
    for qid in ["dept", "kind", "reason"] {
        assert_eq!(short[qid]["criteria"], expected[qid]["criteria"], "{qid}");
    }

    // The 92 tokens of this question fit into the model, and only the budget is too small.
    let kind = serde_json::json!({"kind": schema["kind"]});
    std::fs::write(&input, kind.to_string()).unwrap();
    let (ok, _, err) = optimize(&["-c", model.to_str().unwrap(), "--budget", "20"]);
    assert!(ok && err.contains("takes 92 tokens"), "{err}");
    assert!(!err.contains("The model cuts"), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn test_filtered_data_source_and_temperature_config() {
    // Test filtered directory ingestion
    let source =
        resolve_data_source_filtered(Path::new("data"), None, false, None, Some("jsonl"), true)
            .unwrap();

    let items = source.read_items().unwrap();
    // customer_support.jsonl contains 6 items
    assert!(items.len() >= 6);

    // Test ClassifierConfig with custom temperature_by_options
    let mut cfg = ClassifierConfig::default();
    cfg.temperature_by_options.insert("choice:2".into(), 2.15);
    cfg.temperature_by_options.insert("choice:3-5".into(), 1.85);

    let classifier = LayaClassifier::new(cfg);
    assert_eq!(classifier.config().temperature_by_options["choice:2"], 2.15);
}

#[test]
fn test_hierarchical_schema_parsing_and_validation() {
    let schema_path = Path::new("schema/banking_hierarchy.json");
    let schema = HierarchicalSchema::load_from_file(schema_path).unwrap();

    assert_eq!(
        schema.coarse.instructions,
        "Determine the high-level banking domain"
    );
    assert_eq!(schema.branches.len(), 2);
    assert_eq!(schema.total_leaf_count(), 7);
    assert_eq!(schema.max_depth(), 2);

    // Validate token budget against ModernBERT (192) and mmBERT (256)
    let rep_192 = schema.validate(192).unwrap();
    assert!(rep_192.valid);
    assert!(rep_192.root_tokens < 192);
    assert!(rep_192.max_branch_tokens < 192);
    assert_eq!(rep_192.total_leaf_classes, 7);

    let tree_repr = schema.render_ascii_tree(192);
    assert!(tree_repr.contains("Root: Determine the high-level banking domain"));
    assert!(tree_repr.contains("cards:"));
    assert!(tree_repr.contains("transfers:"));
    assert!(tree_repr.contains("Total Leaf Classes: 7"));
}

#[test]
fn test_hierarchical_routing_execution() {
    let schema_path = Path::new("schema/banking_hierarchy.json");
    let schema = HierarchicalSchema::load_from_file(schema_path).unwrap();
    let classifier = LayaClassifier::with_checkpoint(Checkpoint::English);
    let router = HierarchicalRouter::new(schema, classifier)
        .with_beam(2)
        .with_path_threshold(0.10);

    // 1. Card stolen ticket -> cards -> lost_or_stolen
    let card_ticket = "My debit card was stolen while traveling in London, please cancel it immediately to prevent fraud.";
    let res_card = router.route_text(card_ticket, Some("t1".into())).unwrap();
    assert_eq!(res_card.path, vec!["cards", "lost_or_stolen"]);
    assert_eq!(res_card.formatted_path, "cards -> lost_or_stolen");
    assert_eq!(res_card.final_choice, "lost_or_stolen");
    assert_eq!(res_card.status, "COMPLETED");
    assert!(!res_card.escalated);
    assert_eq!(res_card.steps.len(), 2);
    assert!(res_card.compound_confidence > 0.0);

    // 2. Wire transfer ticket -> transfers -> wire_delay
    let transfer_ticket = "I sent an international wire transfer 3 days ago but the recipient says funds have not arrived yet.";
    let res_transfer = router
        .route_text(transfer_ticket, Some("t2".into()))
        .unwrap();
    assert_eq!(res_transfer.path, vec!["transfers", "wire_delay"]);
    assert_eq!(res_transfer.final_choice, "wire_delay");
    assert_eq!(res_transfer.status, "COMPLETED");

    // 3. Security ticket -> security (terminal leaf at root)
    let security_ticket = "I noticed an unauthorized login attempt from an unknown device in an unfamiliar country. My password might be compromised.";
    let res_sec = router
        .route_text(security_ticket, Some("t3".into()))
        .unwrap();
    assert_eq!(res_sec.path, vec!["security"]);
    assert_eq!(res_sec.final_choice, "security");
    assert_eq!(res_sec.steps.len(), 1);
    assert_eq!(res_sec.status, "COMPLETED");
}

#[test]
fn test_hierarchical_routing_coarse_escalation_gate() {
    let schema_path = Path::new("schema/banking_hierarchy.json");
    let schema = HierarchicalSchema::load_from_file(schema_path).unwrap();
    let classifier = LayaClassifier::with_checkpoint(Checkpoint::English);
    // A high path threshold (0.95) escalates ambiguous or out-of-domain inputs
    let router = HierarchicalRouter::new(schema, classifier).with_path_threshold(0.95);

    let irrelevant_ticket =
        "Can you tell me what the current weather forecast is for tomorrow morning?";
    let res = router
        .route_text(irrelevant_ticket, Some("t_irr".into()))
        .unwrap();

    assert!(res.escalated);
    assert_eq!(res.status, "ESCALATED");
    assert!(res.compound_confidence < 0.95);
    assert!(res.escalation_reason.is_some());
}

#[test]
fn test_hierarchical_batch_and_benchmark() {
    let schema_path = Path::new("schema/banking_hierarchy.json");
    let schema = HierarchicalSchema::load_from_file(schema_path).unwrap();
    let classifier = LayaClassifier::with_checkpoint(Checkpoint::English);
    let router = HierarchicalRouter::new(schema, classifier).with_path_threshold(0.40);

    let source = resolve_data_source_filtered(
        Path::new("data"),
        Some(Path::new("data/banking_tickets.jsonl")),
        false,
        None,
        None,
        true,
    )
    .unwrap();

    let items = source.read_items().unwrap();
    assert_eq!(items.len(), 8);

    let results = router.classify_items(&items).unwrap();
    assert_eq!(results.len(), 8);

    // Verify formatters
    let table = HierarchicalRouter::format_table(&results);
    assert!(table.contains("Input Snippet"));
    assert!(table.contains("Coarse Intent"));
    assert!(table.contains("Branch Intent"));

    let csv = HierarchicalRouter::format_csv(&results);
    assert!(csv.contains("coarse_intent,coarse_conf,fine_intent"));

    let jsonl = HierarchicalRouter::format_jsonl(&results).unwrap();
    assert_eq!(jsonl.lines().count(), 8);

    // Run benchmark
    let bench = router.benchmark(&items, 5).unwrap();
    assert_eq!(bench.total_samples, 40);
    assert!(bench.avg_total_latency_ms >= 0.0);
    assert!(bench.throughput_qps > 0.0);
}

#[test]
fn test_calibration_tuner_fit_and_metrics() {
    let source = resolve_data_source_filtered(
        Path::new("data"),
        Some(Path::new("data/customer_support.jsonl")),
        false,
        None,
        None,
        true,
    )
    .unwrap();

    let items = source.read_items().unwrap();
    let questions = lemmata::load_questions_from_file(Path::new("schema/questions.json")).unwrap();

    // The 18-row fixture is below the default 30-sample minimum, so opt in to fitting it.
    let tuner = CalibrationTuner::new(Checkpoint::English)
        .with_loss(CalibrationLoss::Nll)
        .with_bins(10)
        .with_min_bucket_samples(2);

    let (report, config) = tuner.fit(&items, &questions, "customer_support").unwrap();

    assert_eq!(report.dataset_name, "customer_support");
    assert_eq!(report.total_samples, 18);
    assert_eq!(report.buckets.len(), 3);

    // Each bucket must have improved ECE or maintained excellent calibration
    for b in &report.buckets {
        assert!(b.sample_count > 0);
        assert!(b.optimal_temperature > 0.0);
        let has_ece = !b.bucket.starts_with("score");
        assert_eq!(b.raw_ece.is_some(), has_ece, "{}", b.bucket);
        assert!(!has_ece || b.calibrated_ece.unwrap() <= b.raw_ece.unwrap() + 1e-4);
    }

    assert!(report.average_calibrated_ece.unwrap() < report.average_raw_ece.unwrap());
    assert!(report.overall_improvement_pct.unwrap() > 0.0);

    // Check rendered outputs
    let table = CalibrationTuner::format_table(&report, None);
    assert!(table.contains("Temperature calibration"), "{table}");
    assert!(table.contains("choice:3-5"));
    assert!(table.contains("noul:2"));
    assert!(table.contains("score:3-5"));

    let json_output = CalibrationTuner::format_json(&report).unwrap();
    assert!(json_output.contains("average_calibrated_ece"));

    // Check exported config fields
    assert_eq!(config.checkpoint, "convaiinnovations/laya");
    assert_eq!(config.loss_function, "nll");
    assert!(config.temperature_by_options.contains_key("choice:3-5"));
    assert!(config.temperature_by_options.contains_key("noul:2"));
    assert!(config.temperature_by_options.contains_key("score:3-5"));
    assert!(config.temperature_by_options.contains_key("choice:11+")); // filled default
}

#[test]
fn test_calibrated_config_roundtrip_and_losses() {
    let source = resolve_data_source_filtered(
        Path::new("data"),
        Some(Path::new("data/customer_support.jsonl")),
        false,
        None,
        None,
        true,
    )
    .unwrap();

    let items = source.read_items().unwrap();
    let questions = lemmata::load_questions_from_file(Path::new("schema/questions.json")).unwrap();

    // Test Brier Loss
    let tuner_brier = CalibrationTuner::new(Checkpoint::English)
        .with_loss(CalibrationLoss::Brier)
        .with_min_bucket_samples(2);
    let (report_brier, _) = tuner_brier
        .fit(&items, &questions, "customer_support")
        .unwrap();
    assert_eq!(report_brier.loss_function, CalibrationLoss::Brier);
    assert!(report_brier.average_calibrated_ece.unwrap() < report_brier.average_raw_ece.unwrap());

    // Test ECE Loss
    let tuner_ece = CalibrationTuner::new(Checkpoint::English)
        .with_loss(CalibrationLoss::Ece)
        .with_min_bucket_samples(2);
    let (report_ece, config_ece) = tuner_ece
        .fit(&items, &questions, "customer_support")
        .unwrap();
    assert_eq!(report_ece.loss_function, CalibrationLoss::Ece);
    assert!(report_ece.average_calibrated_ece.unwrap() < report_ece.average_raw_ece.unwrap());
    assert!(report_ece.average_calibrated_ece.unwrap() < 0.10);

    // Test JSON roundtrip of CalibratedAgentConfig
    let serialized = serde_json::to_string(&config_ece).unwrap();
    let deserialized: CalibratedAgentConfig = serde_json::from_str(&serialized).unwrap();
    assert_eq!(deserialized.checkpoint, config_ece.checkpoint);
    assert_eq!(deserialized.loss_function, "ece");
    assert_eq!(
        deserialized.temperature_by_options.len(),
        config_ece.temperature_by_options.len()
    );
}

#[test]
fn test_stats_engine_speed_performance_accuracy() {
    let source = lemmata::resolve_data_source(
        Path::new("data"),
        Some(Path::new("data/customer_support.jsonl")),
        false,
        None,
    )
    .unwrap();
    let items = source.read_items().unwrap();
    let questions = lemmata::load_questions_from_file(Path::new("schema/questions.json")).unwrap();
    let classifier = LayaClassifier::with_checkpoint(Checkpoint::English);

    let stats_engine = StatsEngine::new(classifier)
        .with_iterations(3)
        .with_warmup(2);

    let report: SystemStatsReport = stats_engine.evaluate(&items, &questions).unwrap();

    // 1. Metadata Verification
    assert_eq!(report.dataset_items, items.len());
    assert_eq!(report.benchmark_iterations, 3);
    assert_eq!(report.warmup_runs, 2);
    assert_eq!(report.questions.len(), questions.len());
    assert_eq!(report.head_budget, 192);

    // 2. Speed & Latency Verification
    assert!(report.speed.total_elapsed_secs > 0.0);
    assert!(report.speed.latency_avg_ms > 0.0);
    assert!(report.speed.latency_min_ms > 0.0);
    assert!(report.speed.latency_max_ms >= report.speed.latency_min_ms);
    assert!(report.speed.latency_p50_ms >= report.speed.latency_min_ms);
    assert!(report.speed.latency_p90_ms >= report.speed.latency_p50_ms - 1e-6);
    assert!(report.speed.latency_p95_ms >= report.speed.latency_p90_ms - 1e-6);
    assert!(report.speed.latency_p99_ms >= report.speed.latency_p95_ms - 1e-6);
    assert!(report.speed.latency_max_ms >= report.speed.latency_p99_ms - 1e-6);

    // 3. Performance & Throughput Verification
    assert!(report.performance.throughput_items_per_sec > 0.0);
    assert!(report.performance.throughput_decisions_per_sec > 0.0);
    assert_eq!(report.performance.total_items_processed, items.len() * 3);
    assert_eq!(
        report.performance.total_decisions_evaluated,
        items.len() * 3 * questions.len()
    );
    assert!(report.performance.avg_head_token_utilization_pct > 0.0);
    assert!(report.performance.avg_head_token_utilization_pct < 100.0);

    // 4. Accuracy & Calibration Verification
    assert!(report.accuracy.is_some());
    let acc = report.accuracy.as_ref().unwrap();
    assert!(acc.overall_accuracy >= 0.0 && acc.overall_accuracy <= 1.0);
    assert!(acc.soft_accuracy >= 0.0 && acc.soft_accuracy <= 1.0);
    let ece = acc.expected_calibration_error.unwrap();
    assert!((0.0..=1.0).contains(&ece));
    assert!(acc.brier_score.unwrap() >= 0.0);
    assert!(acc.labeled_sample_count > 0);

    // 5. Per-Question Breakdown Verification
    for (qid, q_stat) in &report.questions {
        assert!(questions.contains_key(qid));
        assert!(q_stat.evaluated_samples > 0);
        let u = &q_stat.uncertainty;
        for share in [u.mean_confidence, u.mean_top2_margin, u.mean_entropy] {
            assert!((0.0..=1.0).contains(&share));
        }
        assert!((0.0..=1.0).contains(&u.act_escalate_rate.unwrap()));
        assert!(q_stat.accuracy.is_some());
    }

    // 6. Formatters Verification
    let table_str = StatsEngine::format_table(&report);
    for title in [
        "All answers",
        "How sure the answers are",
        "Speed",
        "Items per second",
    ] {
        assert!(table_str.contains(title), "{title}: {table_str}");
    }

    let compact_str = StatsEngine::format_compact(&report);
    assert!(compact_str.contains("SPEED:"));
    assert!(compact_str.contains("PERF:"));
    assert!(compact_str.contains("ACC:"));

    let json_str = StatsEngine::format_json(&report).unwrap();
    let deserialized: SystemStatsReport = serde_json::from_str(&json_str).unwrap();
    assert_eq!(deserialized.checkpoint, report.checkpoint);

    let csv_str = StatsEngine::format_csv(&report).unwrap();
    assert!(csv_str.contains("latency_p50"));
    assert!(csv_str.contains("throughput_items"));
    assert!(csv_str.contains("overall_accuracy"));
}

#[test]
fn test_stats_engine_export_file() {
    let source = lemmata::resolve_data_source(
        Path::new("data"),
        Some(Path::new("data/customer_support.jsonl")),
        false,
        None,
    )
    .unwrap();
    let items = source.read_items().unwrap();
    let questions = lemmata::load_questions_from_file(Path::new("schema/questions.json")).unwrap();
    let classifier = LayaClassifier::with_checkpoint(Checkpoint::English);

    let stats_engine = StatsEngine::new(classifier)
        .with_iterations(2)
        .with_warmup(1);

    let report = stats_engine.evaluate(&items, &questions).unwrap();

    let tmp_dir = std::env::temp_dir();
    let pid = std::process::id();
    let json_path = tmp_dir.join(format!("lemmata_integration_stats_export_{pid}.json"));
    std::fs::write(&json_path, "the last report").unwrap();
    let last = std::fs::File::open(&json_path).unwrap();
    StatsEngine::export_report(&report, &json_path).unwrap();
    // The new report took the place of the last one in one step. A crash leaves one of the two.
    assert_eq!(std::io::read_to_string(last).unwrap(), "the last report");
    let json_content = std::fs::read_to_string(&json_path).unwrap();
    let decoded: SystemStatsReport = serde_json::from_str(&json_content).unwrap();
    assert_eq!(decoded.dataset_items, items.len());
    let _ = std::fs::remove_file(&json_path);

    let csv_path = tmp_dir.join(format!("lemmata_integration_stats_export_{pid}.csv"));
    let _ = std::fs::remove_file(&csv_path);
    StatsEngine::export_report(&report, &csv_path).unwrap();
    assert!(csv_path.exists());
    let csv_content = std::fs::read_to_string(&csv_path).unwrap();
    assert!(csv_content.contains("latency_p50"));
    let _ = std::fs::remove_file(&csv_path);
}

#[test]
fn test_schema_hash_isolation_and_exact_keys() {
    use lemmata::create_inline_question;
    use lemmata::engine::{DecisionCache, compute_schema_hash};

    let schema_support =
        create_inline_question("choice", "Department triage", "billing,sales,technical").unwrap();
    let schema_sentiment =
        create_inline_question("choice", "Sentiment analysis", "negative,positive,neutral")
            .unwrap();

    assert_eq!(schema_support.len(), 1);
    assert_eq!(schema_sentiment.len(), 1);

    let hash_support = compute_schema_hash(&schema_support);
    let hash_sentiment = compute_schema_hash(&schema_sentiment);

    assert_ne!(hash_support, hash_sentiment);

    let key_support = DecisionCache::key("hello world", &hash_support);
    let key_sentiment = DecisionCache::key("hello world", &hash_sentiment);

    assert_ne!(key_support, key_sentiment);
}

#[test]
fn test_shell_completions_generation() {
    let script = |shell: &str| {
        let output = Command::new(env!("CARGO_BIN_EXE_lemmata"))
            .args(["completions", shell])
            .output()
            .unwrap();
        assert!(output.status.success(), "{shell}");
        String::from_utf8(output.stdout).unwrap()
    };
    for shell in ["zsh", "fish", "powershell", "elvish"] {
        assert!(script(shell).contains("taxonomy"), "{shell}");
    }
    // Removed v0.1 command names are never offered in shell completions.
    let bash = script("bash");
    for (command, name, offered) in [
        ("lemmata", "eval", true),
        ("lemmata", "models", true),
        ("lemmata", "download", false),
        ("lemmata", "pull", false),
        ("lemmata", "experiment", false),
        ("lemmata__subcmd__teacher", "round", true),
        ("lemmata__subcmd__teacher", "refresh", false),
    ] {
        let entry = format!(" {command},{name})");
        assert_eq!(bash.contains(&entry), offered, "{entry}");
    }
}
