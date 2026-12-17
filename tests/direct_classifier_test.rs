//! Direct-classifier inference must match PyTorch.
//!
//! `tests/fixtures/direct_golden.json` comes from `tests/fixtures/direct_golden.py`. The heads
//! and the LoRA adapter come from closed-form formulas that both sides compute, because weight
//! files are git-ignored. The test needs the weights in `models/`, so it skips on CI.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use candle_core::{Device, Tensor};
use lemmata::model::native::{self, ScoreRequest};
use lemmata::model::{Checkpoint, ChunkStrategy, Question};
use serde_json::{Value, json};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "lemmata_direct_{}_{}",
        tag.replace('+', "_"),
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn save(tensors: HashMap<String, Tensor>, path: PathBuf) {
    candle_core::safetensors::save(&tensors, path).unwrap();
}

/// What train.py writes for a direct classifier: the head config and weights, the training
/// manifest, and the LoRA adapter when the case has one.
fn write_artifacts(dir: &Path, golden: &Value, model: &Value) {
    let questions = &golden["questions"];
    let hidden = model["hidden_size"].as_u64().unwrap() as usize;
    let head_config = json!({
        "paradigm": "direct_classifier", "pooling": "mean", "hidden_size": hidden,
        "model_type": model["model_type"], "multi_label": false, "schema_sha256": "",
        "questions": questions,
    });
    std::fs::write(
        dir.join("lemmata_head_config.json"),
        head_config.to_string(),
    )
    .unwrap();
    let mut heads = HashMap::new();
    for (q, spec) in questions.as_array().unwrap().iter().enumerate() {
        let n = spec["options"].as_array().unwrap().len();
        let q = q as f64;
        let w: Vec<f32> = (0..n)
            .flat_map(|j| {
                (0..hidden).map(move |k| {
                    (0.02 * (0.37 * k as f64 + 1.3 * j as f64 + 0.7 * q + 0.1).sin()) as f32
                })
            })
            .collect();
        let b: Vec<f32> = (0..n)
            .map(|j| (0.05 * (0.9 * j as f64 + 0.4 * q).cos()) as f32)
            .collect();
        heads.insert(
            format!("heads.{q}.weight"),
            Tensor::from_vec(w, (n, hidden), &Device::Cpu).unwrap(),
        );
        heads.insert(
            format!("heads.{q}.bias"),
            Tensor::from_vec(b, n, &Device::Cpu).unwrap(),
        );
    }
    save(heads, dir.join("direct_head.safetensors"));
    let manifest = json!({
        "base_model": {"paradigm": "direct_classifier", "max_len": golden["max_len"]},
        "chunking": {"strategy": "sliding-window", "max_windows": golden["max_windows"]},
    });
    std::fs::write(dir.join("training_manifest.json"), manifest.to_string()).unwrap();
    if let Some(lora) = model.get("lora") {
        let config = lora["adapter_config"].to_string();
        std::fs::write(dir.join("adapter_config.json"), config).unwrap();
        let mut tensors = HashMap::new();
        for (n, t) in lora["tensors"].as_array().unwrap().iter().enumerate() {
            let shape: Vec<usize> = serde_json::from_value(t["shape"].clone()).unwrap();
            let values: Vec<f32> = (0..shape.iter().product::<usize>())
                .map(|i| (0.05 * (0.37 * i as f64 + 0.11 * n as f64 + 0.2).sin()) as f32)
                .collect();
            let key = t["key"].as_str().unwrap().to_string();
            tensors.insert(key, Tensor::from_vec(values, shape, &Device::Cpu).unwrap());
        }
        save(tensors, dir.join("adapter_model.safetensors"));
    }
}

#[test]
fn direct_classifier_matches_pytorch() {
    let golden: Value = serde_json::from_str(include_str!("fixtures/direct_golden.json")).unwrap();
    let schema: Vec<(String, Question)> = golden["schema"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(id, q)| (id.clone(), serde_json::from_value(q.clone()).unwrap()))
        .collect();
    let options: Vec<Vec<String>> = schema.iter().map(|(_, q)| q.render_options()).collect();
    // The heads' option lists are lemmata's own rendering of the schema, in schema order.
    for ((id, opts), spec) in schema
        .iter()
        .map(|(id, _)| id)
        .zip(&options)
        .zip(golden["questions"].as_array().unwrap())
    {
        assert_eq!(spec["id"], id.as_str());
        assert_eq!(spec["options"], json!(opts));
    }

    let mut checked_requests = false;
    for (name, model) in golden["models"].as_object().unwrap() {
        let base = Path::new("models").join(model["dir"].as_str().unwrap());
        if !base.join("model.safetensors").exists() {
            eprintln!("skipping {name}: no weights in {}", base.display());
            continue;
        }
        let artifacts = temp_dir(name);
        write_artifacts(&artifacts, &golden, model);
        // The head config routes to the direct classifier whatever the checkpoint's own paradigm.
        let ckpt: Checkpoint = model["checkpoint"].as_str().unwrap().parse().unwrap();
        let loaded = native::shared_with_adapter(ckpt, &base, Some(&artifacts)).unwrap();
        let tokenizer = native::load_tokenizer(&base.join("tokenizer.json")).unwrap();

        let mut max_diff = 0.0f64;
        let results = model["results"].as_array().unwrap();
        for (case, result) in golden["cases"].as_array().unwrap().iter().zip(results) {
            let label = format!("{name}/{}", case["name"].as_str().unwrap());
            let state = case["state"].as_str().unwrap();
            let ids: Vec<u32> = serde_json::from_value(result["ids"].clone()).unwrap();
            let encoding = tokenizer.encode(state, false).unwrap();
            assert_eq!(encoding.get_ids(), ids.as_slice(), "{label}: token ids");

            let strategy: ChunkStrategy = case["strategy"].as_str().unwrap().parse().unwrap();
            let reqs: Vec<ScoreRequest> = schema
                .iter()
                .zip(&options)
                .map(|((id, q), opts)| ScoreRequest {
                    state,
                    question: q,
                    question_id: Some(id),
                    options: opts,
                    strategy,
                    hypothesis_template: None,
                    multi_label: false,
                })
                .collect();
            let scored = loaded.score_batch(&reqs).unwrap();
            // One encoder pass per text: the first question carries the windows' tokens.
            let tokens = result["tokens"].as_u64().unwrap() as usize;
            assert_eq!(scored[0].input_tokens, tokens, "{label}: input tokens");
            assert!(scored[1..].iter().all(|s| s.input_tokens == 0), "{label}");
            for ((id, _), s) in schema.iter().zip(&scored) {
                let want: Vec<f64> = serde_json::from_value(result["logits"][id].clone()).unwrap();
                assert_eq!(s.logits.len(), want.len(), "{label}/{id}");
                for (got, want_z) in s.logits.iter().zip(&want) {
                    max_diff = max_diff.max((got - want_z).abs());
                }
                assert!(
                    s.logits
                        .iter()
                        .zip(&want)
                        .all(|(g, w)| (g - w).abs() < 1e-4),
                    "{label}/{id}: {:?} != {want:?}",
                    s.logits
                );
            }

            if !checked_requests {
                checked_requests = true;
                check_request_shapes(&loaded, &reqs, &scored);
            }
        }
        eprintln!("{name}: max logit difference {max_diff:.2e}");
        native::release_models();
        let _ = std::fs::remove_dir_all(&artifacts);
    }
}

/// The classifier's other request shapes: a question passed without its id, a shortlist that
/// keeps some options in another order, and an option the heads never saw.
fn check_request_shapes(
    model: &native::NativeModel,
    reqs: &[ScoreRequest],
    scored: &[native::Scored],
) {
    for (req, want) in reqs.iter().zip(scored) {
        let by_content = model
            .score(&ScoreRequest {
                question_id: None,
                ..*req
            })
            .unwrap();
        assert_eq!(by_content.logits, want.logits, "a question without its id");
    }
    let intent = &reqs[0];
    let shortlist = vec![intent.options[2].clone(), intent.options[0].clone()];
    let got = model
        .score(&ScoreRequest {
            options: &shortlist,
            ..*intent
        })
        .unwrap();
    assert_eq!(got.logits, vec![scored[0].logits[2], scored[0].logits[0]]);
    let unknown = vec!["sales".to_string()];
    let err = model
        .score(&ScoreRequest {
            options: &unknown,
            ..*intent
        })
        .err()
        .expect("an option the heads never saw")
        .to_string();
    assert!(err.contains("'sales' is not one of the options"), "{err}");
}
