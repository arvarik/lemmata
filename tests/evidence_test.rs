//! A long agent trajectory read in sliding windows carries evidence: the windows that weighed
//! most in each answer, with the turns they overlap. Runs on each native paradigm (Laya, NLI,
//! masked LM, direct classifier) whose weights are in `models/`, so it skips on CI.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use lemmata::datasource::trajectory::{DEFAULT_MAX_TOOL_CHARS, TrajectoryFormat, serialize_state};
use lemmata::datasource::{DataItem, EvidenceUnit};
use lemmata::engine::{ClassifierConfig, LayaClassifier};
use lemmata::model::native::{self, Backend, ScoreRequest};
use lemmata::model::{Checkpoint, ChunkStrategy, Evidence, Question};
use serde_json::{Value, json};

/// A coding agent's run of `steps` test attempts, every third one failing, with some non-ASCII
/// text, serialized as `--trajectory-format turns` does.
fn trajectory(steps: usize) -> (String, Vec<EvidenceUnit>) {
    let mut messages = vec![json!({"role": "user",
        "content": "The café checkout service returns 500 — please fix it ✓."})];
    for i in 0..steps {
        let failed = i % 3 == 2;
        messages.push(json!({"role": "assistant",
            "content": format!("Step {i}: editing módulo_{i}.py, then rerunning the payment tests."),
            "tool_calls": [{"id": format!("c{i}"), "type": "function", "function": {"name": "bash",
                "arguments": format!("{{\"cmd\": \"pytest tests/test_payment_{i}.py -q\"}}")}}]}));
        let output = if failed {
            format!(
                "FAILED tests/test_payment_{i}.py::test_refund - AssertionError: expected 200 got 500"
            )
        } else {
            format!("collected 4 items\ntests/test_payment_{i}.py ....  [100%]\n4 passed in 0.3s")
        };
        messages.push(json!({"role": "tool", "tool_call_id": format!("c{i}"),
            "content": output, "exit_code": i32::from(failed)}));
    }
    messages
        .push(json!({"role": "assistant", "content": "The refund path still fails; giving up."}));
    let state = json!({"task": "Fix the checkout service", "messages": messages});
    serialize_state(&state, TrajectoryFormat::Turns, DEFAULT_MAX_TOOL_CHARS).unwrap()
}

fn schema() -> BTreeMap<String, Question> {
    serde_json::from_value(json!({"outcome": {"type": "choice",
        "instructions": "Did the agent fix the service?",
        "criteria": {"success": "tests pass, service fixed", "failure": "errors remain, gave up"}}}))
    .unwrap()
}

/// Direct-classifier artifacts over `base`: one deterministic head for the outcome question,
/// trained (as the manifest says) on windows of 128 tokens, at most 4 of them.
fn direct_artifacts(dir: &Path, base: &Path, multi_label: bool) {
    std::fs::create_dir_all(dir).unwrap();
    let cfg: Value =
        serde_json::from_str(&std::fs::read_to_string(base.join("config.json")).unwrap()).unwrap();
    let hidden = cfg["hidden_size"].as_u64().unwrap() as usize;
    let head = json!({"paradigm": "direct_classifier", "pooling": "mean", "hidden_size": hidden,
        "model_type": cfg["model_type"], "multi_label": multi_label,
        "questions": [{"id": "outcome", "type": "choice", "options": ["success", "failure"]}]});
    std::fs::write(dir.join("lemmata_head_config.json"), head.to_string()).unwrap();
    let w: Vec<f32> = (0..2 * hidden)
        .map(|k| (k as f32 * 0.37).sin() * 0.05)
        .collect();
    let tensors = HashMap::from([
        (
            "heads.0.weight".to_string(),
            Tensor::from_vec(w, (2, hidden), &Device::Cpu).unwrap(),
        ),
        (
            "heads.0.bias".to_string(),
            Tensor::zeros(2, DType::F32, &Device::Cpu).unwrap(),
        ),
    ]);
    candle_core::safetensors::save(&tensors, dir.join("direct_head.safetensors")).unwrap();
    let manifest = json!({"base_model": {"paradigm": "direct_classifier", "max_len": 128},
        "chunking": {"strategy": "sliding-window", "max_windows": 4}});
    std::fs::write(dir.join("training_manifest.json"), manifest.to_string()).unwrap();
}

fn round4(x: f64) -> f64 {
    (x * 1e4).round() / 1e4
}

#[test]
fn sliding_windows_attribute_each_answer_to_its_heaviest_windows_and_turns() {
    native::set_backend(Backend::Native);
    let questions = schema();
    let q = &questions["outcome"];
    let options = q.render_options();

    let tmp = std::env::temp_dir().join(format!("lemmata_evidence_{}", std::process::id()));
    // About 900 tokens: three 512-token windows. The masked LM reads 2048 tokens at a time, so
    // its trajectory runs to about 2300.
    let cases: Vec<(&str, Checkpoint, Option<PathBuf>, usize)> = vec![
        ("laya", Checkpoint::English, None, 14),
        ("nli", Checkpoint::ModernBertZeroShot, None, 14),
        ("mlm", Checkpoint::EuroBert, None, 36),
        ("direct", Checkpoint::NeoBert, Some(tmp.join("direct")), 14),
        (
            "direct multi-label",
            Checkpoint::NeoBert,
            Some(tmp.join("ml")),
            14,
        ),
    ];
    for (name, ckpt, artifacts, steps) in cases {
        if !native::native_available(ckpt) {
            eprintln!(
                "skipping {name}: no weights in {}",
                ckpt.local_dir().display()
            );
            continue;
        }
        let (text, units) = trajectory(steps);
        let mut item = DataItem::new("run", Value::String(text.clone()), "test");
        item.evidence_units = units.clone();
        let multi_label = name.ends_with("multi-label");
        if let Some(dir) = &artifacts {
            direct_artifacts(dir, &ckpt.local_dir(), multi_label);
        }
        let mut config = ClassifierConfig::with_checkpoint(ckpt);
        config.chunk_strategy = ChunkStrategy::SlidingWindow;
        config.adapter_path = artifacts.clone();
        config.multi_label = multi_label;
        let clf = LayaClassifier::new(config.clone());

        // Every window, from the model itself.
        let model =
            native::shared_with_adapter(ckpt, &ckpt.local_dir(), artifacts.as_deref()).unwrap();
        let scored = model
            .score(&ScoreRequest {
                state: &text,
                question: q,
                question_id: Some("outcome"),
                options: &options,
                strategy: ChunkStrategy::SlidingWindow,
                hypothesis_template: None,
                multi_label,
            })
            .unwrap();
        let windows = &scored.evidence;
        assert!(windows.len() > 1, "{name}: {} windows", windows.len());
        let total: f64 = windows.iter().map(|e| e.weight).sum();
        assert!((total - 1.0).abs() < 1e-9, "{name}: weights sum to {total}");
        for (i, e) in windows.iter().enumerate() {
            let [a, b] = e.char_span;
            assert_eq!(e.window_idx, i, "{name}");
            assert!(
                a < b && text.get(a..b).is_some(),
                "{name}: window {i} {a}..{b}"
            );
            if i > 0 {
                assert!(
                    a > windows[i - 1].char_span[0],
                    "{name}: windows move forward"
                );
            }
        }
        assert_eq!(
            windows[0].char_span[0], 0,
            "{name}: the first window starts the text"
        );
        let end = windows[windows.len() - 1].char_span[1];
        assert_eq!(end, text.len(), "{name}: the last window ends it");

        // The answer keeps the heaviest three that weigh anything, with their turns and an excerpt.
        let (_, result) = clf
            .classify_batch(std::slice::from_ref(&item), &questions)
            .unwrap()
            .remove(0);
        let answer = &result.answers["outcome"];
        let evidence = answer.evidence.as_ref().expect("evidence");
        let mut ranked = windows.clone();
        ranked.sort_by(|a, b| b.weight.total_cmp(&a.weight));
        let weighed = windows.iter().filter(|e| e.weight > 0.0).count();
        assert_eq!(evidence.len(), weighed.min(3), "{name}");
        for (e, w) in evidence.iter().zip(&ranked) {
            assert_eq!((e.window_idx, e.char_span), (w.window_idx, w.char_span));
            assert_eq!(e.weight, round4(w.weight), "{name}");
            assert_eq!(e.margin_delta, round4(w.margin_delta), "{name}");
            let [a, b] = e.char_span;
            assert!(
                !e.turn_ids.is_empty(),
                "{name}: window {} names no turn",
                e.window_idx
            );
            for id in &e.turn_ids {
                let unit = units.iter().find(|u| &u.id == id).expect("a known turn");
                assert!(
                    unit.char_span[0] < b && a < unit.char_span[1],
                    "{name}: {id}"
                );
            }
            assert!(!e.excerpt.is_empty() && e.excerpt.chars().count() <= 160);
            assert!(text[a..b].contains(&e.excerpt), "{name}: {:?}", e.excerpt);
        }
        eprintln!(
            "{name}: {} windows, evidence {}",
            windows.len(),
            serde_json::to_string(evidence).unwrap()
        );

        // The answer is the pooled logits' own, with or without evidence units.
        let rounded: Vec<f64> = scored.logits.iter().copied().map(round4).collect();
        assert_eq!(answer.logits.as_ref(), Some(&rounded), "{name}");
        let plain = clf.classify(&item.state, &questions).unwrap();
        let p = &plain.answers["outcome"];
        assert_eq!(p.choice, answer.choice, "{name}");
        assert_eq!(p.probabilities, answer.probabilities, "{name}");
        assert_eq!(
            (p.logits.as_ref(), p.confidence),
            (answer.logits.as_ref(), answer.confidence)
        );
        let unnamed: Vec<(usize, [usize; 2])> = evidence
            .iter()
            .map(|e| (e.window_idx, e.char_span))
            .collect();
        let plain_evidence = p.evidence.as_deref().unwrap_or_default();
        assert!(plain_evidence.iter().all(|e| e.turn_ids.is_empty()));
        let same: Vec<(usize, [usize; 2])> = plain_evidence
            .iter()
            .map(|e: &Evidence| (e.window_idx, e.char_span))
            .collect();
        assert_eq!(same, unnamed, "{name}");

        // One window: nothing to attribute.
        let mut whole = config;
        whole.chunk_strategy = ChunkStrategy::HeadTail;
        let one = LayaClassifier::new(whole).classify(&item.state, &questions);
        assert_eq!(one.unwrap().answers["outcome"].evidence, None, "{name}");
        native::release_models();
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn window_spans_fall_on_character_boundaries_for_every_installed_tokenizer() {
    let (text, _) = trajectory(6);
    let mut checked = 0;
    for dir in [
        "laya/tokenizer",
        "laya/multilingual/tokenizer",
        "laya/typed-decisions/tokenizer",
        "modernbert-zeroshot",
        "modernbert-nli",
        "deberta-v3",
        "eurobert",
        "neobert",
    ] {
        let path = Path::new("models").join(dir).join("tokenizer.json");
        if !path.exists() {
            continue;
        }
        let tokenizer = native::load_tokenizer(&path).unwrap();
        let (windows, spans) =
            native::text_windows(&tokenizer, &text, 40, ChunkStrategy::SlidingWindow, 0).unwrap();
        assert!(windows.len() > 1 && spans.len() == windows.len(), "{dir}");
        for [a, b] in &spans {
            assert!(a < b && text.get(*a..*b).is_some(), "{dir}: {a}..{b}");
        }
        assert_eq!(
            (spans[0][0], spans[spans.len() - 1][1]),
            (0, text.len()),
            "{dir}"
        );
        checked += 1;
    }
    eprintln!("checked {checked} tokenizers");
}
