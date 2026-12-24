//! The BERT family (`src/model/bert.rs`) must match transformers.
//!
//! `tests/fixtures/bert_golden.json` and `bert_tiny.safetensors` come from
//! `tests/fixtures/bert_golden.py`. The tiny models are in the repository, so they run everywhere.
//! The published checkpoints are read from `models/hf`, and each one that is absent is skipped.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use lemmata::model::bert::{Bert, BertClassifier};
use lemmata::model::direct::DirectModel;
use lemmata::model::native::{NliModel, ScoreRequest, device, load_tokenizer};
use lemmata::model::safetensors::weights_file;
use lemmata::model::{
    Checkpoint, ChunkStrategy, Question, detect_checkpoint_family, inspect_model_directory,
    is_base_encoder, merge_adapter_to_dir,
};
use serde_json::{Value, json};

type Weights = HashMap<String, Tensor>;

/// For the tiny models. Rounding moves their results by less than 1e-5, and each mistake that this
/// file looks for, such as the other GELU, by more than 3e-4.
const TOLERANCE: f32 = 5e-5;

fn golden() -> Value {
    serde_json::from_str(include_str!("fixtures/bert_golden.json")).unwrap()
}

/// One tiny model: its config, its tensors, and a padded batch with the reference results.
struct Tiny {
    name: String,
    cfg: Value,
    weights: Weights,
    ids: Tensor,
    mask: Tensor,
    types: Tensor,
    logits: Vec<Vec<f32>>,
    mean: Vec<Vec<f32>>,
}

fn tiny_models(device: &Device) -> Vec<Tiny> {
    let file = include_bytes!("fixtures/bert_tiny.safetensors");
    let all = candle_core::safetensors::load_buffer(file, &Device::Cpu).unwrap();
    let golden = golden();
    let models = golden["tiny"].as_object().unwrap().iter();
    models
        .map(|(name, case)| Tiny {
            name: name.clone(),
            cfg: case["config"].clone(),
            weights: all
                .iter()
                .filter_map(|(k, t)| {
                    let key = k.strip_prefix(name.as_str())?.strip_prefix('/')?;
                    Some((key.to_string(), t.clone()))
                })
                .collect(),
            ids: Tensor::new(rows::<u32>(&case["ids"]), device).unwrap(),
            mask: Tensor::new(rows::<u32>(&case["mask"]), device).unwrap(),
            types: Tensor::new(rows::<u32>(&case["types"]), device).unwrap(),
            logits: rows(&case["logits"]),
            mean: rows(&case["mean"]),
        })
        .collect()
}

impl Tiny {
    /// RoBERTa and XLM-R frame a pair with other tokens.
    fn is_roberta(&self) -> bool {
        self.cfg["type_vocab_size"] == 1
    }

    fn load(&self, weights: &Weights, dtype: DType) -> anyhow::Result<BertClassifier> {
        let vb = VarBuilder::from_tensors(weights.clone(), dtype, self.ids.device());
        BertClassifier::load(&self.cfg, 3, vb)
    }
}

fn rows<T: serde::de::DeserializeOwned>(v: &Value) -> Vec<Vec<T>> {
    serde_json::from_value(v.clone()).unwrap()
}

/// Mean hidden state over each row's real tokens, which is how lemmata pools an embedding.
fn mean(h: &Tensor, mask: &Tensor) -> Tensor {
    let m = mask.to_dtype(h.dtype()).unwrap().unsqueeze(2).unwrap();
    let sum = h.broadcast_mul(&m).unwrap().sum(1).unwrap();
    sum.broadcast_div(&m.sum(1).unwrap()).unwrap()
}

/// Largest difference between `got` (rows, n) and `want`, which may hold only the first values
/// of a row. NaN counts as infinite.
fn max_diff(got: &Tensor, want: &[Vec<f32>]) -> f32 {
    let got = got.to_dtype(DType::F32).unwrap().to_vec2::<f32>().unwrap();
    assert_eq!(got.len(), want.len());
    let pairs = got.iter().zip(want).flat_map(|(g, w)| {
        assert!(!w.is_empty() && g.len() >= w.len());
        g.iter().zip(w)
    });
    pairs.fold(0.0, |max, (g, w)| {
        let d = (g - w).abs();
        if d.is_nan() {
            f32::INFINITY
        } else {
            max.max(d)
        }
    })
}

/// The only test here that uses the GPU. Every test runs on its own thread, and NVIDIA's driver can
/// hang at the exit of a thread that used CUDA when other threads used it too.
#[test]
fn models_match_transformers() {
    let device = device().unwrap();
    for m in tiny_models(&device) {
        tiny_model_matches(&m);
        tiny_directory_loads(&m);
    }
    for case in golden()["real"].as_array().unwrap() {
        published_checkpoint_matches(case, &device);
    }
}

fn tiny_model_matches(m: &Tiny) {
    let name = &m.name;
    let model = m.load(&m.weights, DType::F32).unwrap();
    // RoBERTa, XLM-R and DistilBERT must ignore the token types.
    let (mask, types) = (Some(&m.mask), Some(&m.types));
    let logits = model.forward(&m.ids, mask, types).unwrap();
    let h = model.encoder.forward(&m.ids, mask, types).unwrap();
    let mut diff = max_diff(&logits, &m.logits).max(max_diff(&mean(&h, &m.mask), &m.mean));

    // Each row alone, without padding or a mask, gives the same answer. The last row fills the
    // position table.
    let lengths = m.mask.sum(1).unwrap().to_vec1::<u32>().unwrap();
    assert_eq!(lengths, [5, 11, 16]);
    for (i, &n) in lengths.iter().enumerate() {
        let row = |t: &Tensor| t.narrow(0, i, 1).unwrap().narrow(1, 0, n as usize).unwrap();
        let (ids, types) = (row(&m.ids), row(&m.types));
        let logits = model.forward(&ids, None, Some(&types)).unwrap();
        let h = model.encoder.forward(&ids, None, Some(&types)).unwrap();
        diff = diff
            .max(max_diff(&logits, &m.logits[i..=i]))
            .max(max_diff(&h.mean(1).unwrap(), &m.mean[i..=i]));
    }
    eprintln!("{name}: max difference {diff:.2e}");
    assert!(diff < TOLERANCE, "{name}: {diff}");

    // One token more is an error, and the model must give it before the lookup: on a GPU, a lookup
    // past the table also breaks every later call of the process.
    let ids = Tensor::full(5u32, (1, 17), m.ids.device()).unwrap();
    let e = model.forward(&ids, None, None).unwrap_err().to_string();
    assert!(e.contains("reads 1 to 16 tokens, got 17"), "{name}: {e}");

    // The padding bias is built in F32: in half precision it is 0 times infinity, which is NaN.
    // On macOS, candle's CPU matrix multiply is Accelerate's, which has no half precision.
    if cfg!(not(target_os = "macos")) || !m.ids.device().is_cpu() {
        let half = m.load(&m.weights, DType::F16).unwrap();
        let diff = max_diff(&half.forward(&m.ids, mask, types).unwrap(), &m.logits);
        assert!(diff < 0.05, "{name} in half precision: {diff}");
    }
}

/// The tiny model as a downloaded directory. Its tokenizer_config.json names no special token, as
/// bert-base-uncased's does not. Also gives the id of `cls`.
fn tiny_directory(m: &Tiny, weights: &Weights, test: &str) -> (PathBuf, u32) {
    let dir = format!("lemmata_bert_{test}_{}_{}", m.name, std::process::id());
    let dir = std::env::temp_dir().join(dir);
    std::fs::create_dir_all(&dir).unwrap();
    let write =
        |file: &str, json: &Value| std::fs::write(dir.join(file), json.to_string()).unwrap();
    let mut cfg = m.cfg.clone();
    cfg["id2label"] = json!({"0": "contradiction", "1": "entailment", "2": "neutral"});
    write("config.json", &cfg);
    candle_core::safetensors::save(weights, dir.join("model.safetensors")).unwrap();
    // `sep` is a word of the vocabulary too, so a text can hold one.
    let (cls, mut frame) = if m.is_roberta() {
        (
            0,
            json!({"type": "RobertaProcessing", "trim_offsets": true, "add_prefix_space": false}),
        )
    } else {
        (1, json!({"type": "BertProcessing"}))
    };
    frame["cls"] = json!(["cls", cls]);
    frame["sep"] = json!(["sep", 2]);
    let mut words: HashMap<String, u32> = (3..41).map(|i| (format!("w{i}"), i)).collect();
    words.extend([("cls".to_string(), cls), ("sep".to_string(), 2)]);
    write(
        "tokenizer.json",
        &json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": {"type": "WhitespaceSplit"}, "decoder": null,
            "post_processor": frame,
            "model": {"type": "WordLevel", "vocab": words, "unk_token": "w3"},
        }),
    );
    write("tokenizer_config.json", &json!({"model_max_length": 512}));
    (dir, cls)
}

/// The directory through the loaders that classify with it.
fn tiny_directory_loads(m: &Tiny) {
    let (dir, cls) = tiny_directory(m, &m.weights, "loads");
    let write =
        |file: &str, json: &Value| std::fs::write(dir.join(file), json.to_string()).unwrap();
    let cfg = std::fs::read(dir.join("config.json")).unwrap();
    let cfg: Value = serde_json::from_slice(&cfg).unwrap();

    let name = &m.name;
    assert_eq!(
        detect_checkpoint_family(&dir).unwrap(),
        Checkpoint::MiniLmNli,
        "{name}"
    );
    let spec = inspect_model_directory(&dir).unwrap();
    let shape = (
        spec.hidden_size,
        spec.num_hidden_layers,
        spec.num_attention_heads,
        spec.max_position_embeddings,
    );
    assert_eq!(shape, (16, 2, 2, 16), "{name}");

    // A pair, framed as the family frames one, with the hypothesis as the second text.
    let nli = NliModel::load(&dir).unwrap();
    let pair = nli.pair_ids("w5 sep w6", "w7 w8").unwrap();
    let (want, second) = if m.is_roberta() {
        (vec![cls, 5, 2, 6, 2, 2, 7, 8, 2], 6)
    } else {
        (vec![cls, 5, 2, 6, 2, 7, 8, 2], 5)
    };
    assert_eq!(pair, want, "{name}");
    let types: Vec<u32> = (0..pair.len()).map(|i| u32::from(i >= second)).collect();
    let row = |v: &[u32]| {
        Tensor::new(v, m.ids.device())
            .unwrap()
            .unsqueeze(0)
            .unwrap()
    };
    let model = m.load(&m.weights, DType::F32).unwrap();
    let want = model
        .forward(&row(&pair), None, Some(&row(&types)))
        .unwrap();
    // A longer pair fills the position table, so the first one is padded.
    let full = nli.pair_ids(&"w9 ".repeat(40), "w7 w8").unwrap();
    assert_eq!(full.len(), 16, "{name}");
    let got = nli.forward_batch(&[pair.clone(), full]).unwrap();
    let narrow = |logits: &[f64]| vec![logits.iter().map(|&z| z as f32).collect()];
    let diff = max_diff(&want, &narrow(&got[0]));
    assert!(diff < TOLERANCE, "{name}, pair: {diff}");
    // The tokenizer has a word more than the model. On a GPU, looking it up breaks the process.
    let past = nli.pair_ids("w40", "w7").unwrap();
    let e = nli.forward(&past).unwrap_err().to_string();
    assert!(e.contains("id 40") && e.contains("below 40"), "{name}: {e}");

    // A classifier for another task names the way to use its encoder.
    let mut sentiment = cfg.clone();
    sentiment["id2label"] = json!({"0": "negative", "1": "neutral", "2": "positive"});
    write("config.json", &sentiment);
    let e = NliModel::load(&dir).err().unwrap().to_string();
    assert!(e.contains("--direct-head"), "{name}: {e}");
    // A label with a number that the model gives no logit for is refused.
    let mut gap = cfg.clone();
    gap["id2label"] = json!({"0": "contradiction", "2": "neutral", "9": "entailment"});
    write("config.json", &gap);
    let e = NliModel::load(&dir).err().unwrap().to_string();
    assert!(e.contains("'entailment' the number 9"), "{name}: {e}");
    write("config.json", &cfg);

    // A type past the table is refused too. BERT and ELECTRA read the type of a second text.
    if matches!(m.cfg["model_type"].as_str(), Some("bert" | "electra")) {
        let mut one_type = cfg.clone();
        one_type["type_vocab_size"] = json!(1);
        write("config.json", &one_type);
        let e = NliModel::load(&dir).err().unwrap().to_string();
        assert!(e.contains("types below 1"), "{name}: {e}");
        write("config.json", &cfg);
    }

    // A LoRA adapter under PEFT's names, live and merged into a directory of its own, gives the
    // model that holds the same change in its weights.
    let key = |test: &dyn Fn(&str) -> bool| m.weights.keys().find(|k| test(k)).unwrap().clone();
    let query = key(&|k| {
        k.contains("layer.0.") && (k.ends_with("query.weight") || k.ends_with("q_lin.weight"))
    });
    let head = key(&|k| ["classifier.weight", "classifier.out_proj.weight"].contains(&k));
    let ramp = |rows: usize, cols: usize| {
        let steps = Tensor::arange(0f32, (rows * cols) as f32, &Device::Cpu).unwrap();
        let steps = steps.affine(0.02, -0.3).unwrap();
        steps.reshape((rows, cols)).unwrap()
    };
    let (a, b, new_head) = (ramp(2, 16), ramp(16, 2), ramp(3, 16));
    let change = (b.matmul(&a).unwrap() * 2.0).unwrap(); // lora_alpha / r
    let mut tuned = m.weights.clone();
    tuned.insert(query.clone(), (&m.weights[&query] + change).unwrap());
    tuned.insert(head.clone(), new_head.clone());
    let layer = query.strip_suffix(".weight").unwrap();
    let adapter = HashMap::from([
        (format!("base_model.model.{layer}.lora_A.weight"), a),
        (format!("base_model.model.{layer}.lora_B.weight"), b),
        (format!("base_model.model.{head}"), new_head),
    ]);
    let (live, merged) = (dir.join("adapter"), dir.join("merged"));
    std::fs::create_dir_all(&live).unwrap();
    candle_core::safetensors::save(&adapter, live.join("adapter_model.safetensors")).unwrap();
    write(
        "adapter/adapter_config.json",
        &json!({"peft_type": "LORA", "r": 2, "lora_alpha": 4}),
    );
    merge_adapter_to_dir(&dir, &live, &merged, true).unwrap();
    let tuned = m.load(&tuned, DType::F32).unwrap();
    let want = tuned
        .forward(&row(&pair), None, Some(&row(&types)))
        .unwrap();
    for nli in [
        NliModel::load_with_adapter(&dir, Some(&live)),
        NliModel::load(&merged),
    ] {
        let diff = max_diff(&want, &narrow(&nli.unwrap().forward(&pair).unwrap()));
        assert!(diff < TOLERANCE, "{name}, adapter: {diff}");
    }

    // A direct classifier on the bare encoder, whose directory is a base without a head.
    let bare = m.weights.iter().filter(|(k, _)| !k.contains("classifier"));
    let bare: Weights = bare.map(|(k, t)| (k.clone(), t.clone())).collect();
    assert!(!is_base_encoder(&dir), "{name}");
    candle_core::safetensors::save(&bare, dir.join("model.safetensors")).unwrap();
    assert!(is_base_encoder(&dir), "{name}");
    write(
        "lemmata_head_config.json",
        &json!({"paradigm": "direct_classifier", "pooling": "mean", "hidden_size": 16,
            "model_type": m.cfg["model_type"],
            "questions": [{"id": "q", "type": "noul", "options": ["false", "true"]}]}),
    );
    // The two logits are the first two values of the pooled text.
    let eye = Tensor::eye(16, DType::F32, &Device::Cpu).unwrap();
    let zeros = Tensor::zeros(2, DType::F32, &Device::Cpu).unwrap();
    let head = HashMap::from([
        ("heads.0.weight", eye.narrow(0, 0, 2).unwrap()),
        ("heads.0.bias", zeros),
    ]);
    candle_core::safetensors::save(&head, dir.join("direct_head.safetensors")).unwrap();
    let direct = DirectModel::load(&dir, &dir).unwrap();
    let question = Question::new_noul("Is it?");
    let options = question.render_options();
    let reqs = ["w5 w6", "w5 w6 w7 w8"].map(|state| ScoreRequest {
        state,
        question: &question,
        question_id: None,
        options: &options,
        strategy: ChunkStrategy::TruncatePrefix,
        hypothesis_template: None,
        multi_label: false,
    });
    let texts: [&[u32]; 2] = [&[cls, 5, 6, 2], &[cls, 5, 6, 7, 8, 2]];
    for (scored, ids) in direct.score_batch(&reqs).unwrap().iter().zip(texts) {
        let h = model.encoder.forward(&row(ids), None, None).unwrap();
        let diff = max_diff(&h.mean(1).unwrap(), &narrow(&scored.logits));
        assert!(diff < TOLERANCE, "{name}, direct: {diff}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Each case alone, then the short cases as one padded batch.
fn published_checkpoint_matches(model: &Value, device: &Device) {
    let repo = model["repo"].as_str().unwrap();
    let dir = Path::new("models/hf").join(repo.replace('/', "--"));
    if !dir.join("model.safetensors").exists() {
        eprintln!("skipping {repo}: no weights in {}", dir.display());
        return;
    }
    let cfg = std::fs::read(dir.join("config.json")).unwrap();
    let cfg: Value = serde_json::from_slice(&cfg).unwrap();
    let file = weights_file(&dir).unwrap();
    // SAFETY: the file is memory-mapped read-only and is not modified while the test runs.
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[file], DType::F32, device) }.unwrap();
    let cases = model["cases"].as_array().unwrap();
    // A base encoder has no trained head, so the reference has no logits for it.
    let labels = cases[0]["logits"].as_array().map(Vec::len);
    let head = labels.map(|n| BertClassifier::load(&cfg, n, vb.clone()).unwrap());
    let bare = head.is_none().then(|| Bert::load(&cfg, vb).unwrap());
    let encoder = head.as_ref().map(|h| &h.encoder).or(bare.as_ref()).unwrap();
    let pad = cfg["pad_token_id"].as_u64().unwrap() as u32;

    // The 512-token case runs alone only: padding the others to it adds time and no coverage.
    let short: Vec<&Value> = cases.iter().filter(|c| c["name"] != "limit").collect();
    assert_eq!(short.len() + 1, cases.len());
    let mut diff = 0.0f32;
    for batch in cases.iter().map(|c| vec![c]).chain([short]) {
        let column = |key: &str| json!(batch.iter().map(|c| &c[key]).collect::<Vec<_>>());
        let (mut ids, mut types) = (rows::<u32>(&column("ids")), rows::<u32>(&column("types")));
        let len = ids.iter().map(Vec::len).max().unwrap();
        let mut mask = vec![vec![1u32; len]; ids.len()];
        for ((ids, types), mask) in ids.iter_mut().zip(&mut types).zip(&mut mask) {
            mask[ids.len()..].fill(0);
            ids.resize(len, pad);
            types.resize(len, 0);
        }
        let [ids, types, mask] = [ids, types, mask].map(|t| Tensor::new(t, device).unwrap());
        if let Some(head) = &head {
            let logits = head.forward(&ids, Some(&mask), Some(&types)).unwrap();
            diff = diff.max(max_diff(&logits, &rows(&column("logits"))));
        }
        // A classifier's logits come through the same encoder, so its embeddings need one batch.
        if head.is_none() || batch.len() > 1 {
            let h = encoder.forward(&ids, Some(&mask), Some(&types)).unwrap();
            diff = diff.max(max_diff(&mean(&h, &mask), &rows(&column("mean"))));
        }
    }
    eprintln!("{repo}: max difference {diff:.2e}");
    // A probability moves by less than its logits do.
    assert!(diff < 1e-4, "{repo}: {diff}");

    // The reference ids and token types are what lemmata's tokenizer gives.
    if dir.join("tokenizer.json").exists() {
        let tokenizer = load_tokenizer(&dir.join("tokenizer.json")).unwrap();
        for case in cases {
            let Ok(text) = serde_json::from_value::<Vec<String>>(case["text"].clone()) else {
                continue; // the 512-token case: transformers cut its text to fit
            };
            let encoded = match text.as_slice() {
                [a, b] => tokenizer.encode((a.as_str(), b.as_str()), true),
                _ => tokenizer.encode(text[0].as_str(), true),
            };
            let encoded = encoded.unwrap();
            assert_eq!(json!(encoded.get_ids()), case["ids"], "{repo}: {text:?}");
            let types = json!(encoded.get_type_ids());
            assert_eq!(types, case["types"], "{repo}: {text:?}");
        }
        // So are the pairs and the scores of the NLI model that loads from the directory.
        let labels = cfg["id2label"].to_string().to_lowercase();
        if head.is_some() && labels.contains("entail") {
            let nli = NliModel::load(&dir).unwrap();
            let case = cases.iter().find(|c| c["name"] == "pair").unwrap();
            let [text, hypothesis] = [0, 1].map(|i| case["text"][i].as_str().unwrap());
            let ids = nli.pair_ids(text, hypothesis).unwrap();
            assert_eq!(json!(ids), case["ids"], "{repo}");
            let got = nli.forward(&ids).unwrap();
            for (got, want) in got.iter().zip(case["logits"].as_array().unwrap()) {
                let diff = (got - want.as_f64().unwrap()).abs();
                assert!(diff < 1e-4, "{repo}: {got} != {want}");
            }
        }
    }
}

/// The path of `taxonomy run` is the one that the answers of `classify` lead to, node by node, and
/// it ends in an abstention where the model picks that option.
#[test]
fn a_taxonomy_and_the_option_to_abstain_work() {
    let models = tiny_models(&Device::Cpu);
    let m = models.iter().find(|m| m.cfg["model_type"] == "bert");
    let (dir, _) = tiny_directory(m.unwrap(), &m.unwrap().weights, "taxonomy");
    // With its own text, the option to abstain fits into the 16 tokens of this model.
    let node = |a: &str, b: &str| {
        json!({"type": "choice", "instructions": "w7", "allow_abstain": true,
            "criteria": {(a): a, (b): b, "abstain": "w12"}, "hypothesis_template": "{}"})
    };
    let tree = json!({"coarse": node("w8", "w9"),
        "branches": {"w8": node("w10", "w11"), "w9": node("w13", "w14")}});
    std::fs::write(dir.join("tree.json"), tree.to_string()).unwrap();
    let rows = (3..39).map(|i| json!({"text": format!("w{i} w{}", i + 1)}).to_string() + "\n");
    std::fs::write(dir.join("rows.jsonl"), rows.collect::<String>()).unwrap();
    let run = |args: &str| -> Vec<Value> {
        let done = Command::new(env!("CARGO_BIN_EXE_lemmata"))
            .args(args.split(' '))
            .args(["-s", "tree.json", "-f", "rows.jsonl", "-c", "."])
            .args(["--format", "jsonl"])
            .current_dir(&dir)
            .env("LEMMATA_CACHE_DIR", dir.join("cache"))
            .output()
            .unwrap();
        let [out, err] = [done.stdout, done.stderr].map(|b| String::from_utf8(b).unwrap());
        assert!(done.status.success(), "{args}: {err}");
        out.lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    };
    let flat = run("classify");
    let routed = run("taxonomy run --beam 1 --path-threshold 0");
    assert_eq!((flat.len(), routed.len()), (36, 36));
    let mut abstentions = 0;
    for (flat, routed) in flat.iter().zip(&routed) {
        let mut path = vec![];
        let mut answer = &flat["answers"]["coarse"];
        loop {
            let choice = answer["choice"].as_str().unwrap();
            path.push(choice);
            assert_eq!(answer["abstained"] == true, choice == "abstain", "{flat}");
            assert_eq!(answer["abstain_prob"], answer["probabilities"]["abstain"]);
            match &flat["answers"][choice] {
                Value::Null => break,
                next => answer = next,
            }
        }
        assert_eq!(routed["path"], json!(path), "{flat} {routed}");
        let abstained = path.last() == Some(&"abstain");
        assert_eq!(routed["escalated"], abstained, "{routed}");
        abstentions += usize::from(abstained);
    }
    assert!((1..36).contains(&abstentions), "{abstentions}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A score that is not a number is an error of its item, and no answer. The items beside it keep
/// theirs. Each command runs in a process of its own, so this test does not use the GPU itself.
#[test]
fn a_score_that_is_not_a_number_is_no_answer() {
    let models = tiny_models(&Device::Cpu);
    let m = models.iter().find(|m| m.cfg["model_type"] == "bert");
    let m = m.unwrap();
    // One word breaks the model.
    let is_table = |k: &&String| k.ends_with("word_embeddings.weight");
    let table = m.weights.keys().find(is_table).unwrap();
    let mut words = m.weights[table].to_vec2::<f32>().unwrap();
    words[9].fill(f32::NAN);
    let mut weights = m.weights.clone();
    weights.insert(table.clone(), Tensor::new(words, &Device::Cpu).unwrap());
    let (dir, _) = tiny_directory(m, &weights, "nan");
    let schema = json!({"q": {"type": "noul", "instructions": "w7 w8"}});
    std::fs::write(dir.join("schema.json"), schema.to_string()).unwrap();
    let items = [("a", "w5 w6"), ("b", "w5 w9"), ("c", "w6")]
        .map(|(id, text)| json!({"id": id, "state": text, "ground_truth": {"q": true}}));
    let items = items.map(|item| item.to_string() + "\n").concat();
    std::fs::write(dir.join("items.jsonl"), items).unwrap();

    let run = |args: &str| {
        let done = Command::new(env!("CARGO_BIN_EXE_lemmata"))
            .args(args.split(' '))
            .args(["-c", ".", "--file", "items.jsonl"])
            .current_dir(&dir)
            .env("LEMMATA_CACHE_DIR", dir.join("cache"))
            .output()
            .unwrap();
        let [out, err] = [done.stdout, done.stderr].map(|b| String::from_utf8(b).unwrap());
        assert_eq!(done.status.code(), Some(1), "{args}: {out}{err}");
        (out, err)
    };
    let (out, err) = run("classify --schema schema.json --format jsonl");
    let ids: Vec<Value> = out
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap()["id"].clone())
        .collect();
    assert_eq!(ids, ["a", "c"], "{out}{err}");
    for part in ["1 of 3 items have no answer", "Item 'b'", "is not a number"] {
        assert!(err.contains(part), "{part}: {err}");
    }
    let (_, err) = run("eval --schema schema.json");
    assert!(
        err.contains("Item 'b'") && err.contains("is not a number"),
        "{err}"
    );

    // A model that does not load stops the command once, and not at each item.
    let config = dir.join("config.json");
    let mut cfg: Value = serde_json::from_slice(&std::fs::read(&config).unwrap()).unwrap();
    cfg["num_attention_heads"] = json!(3);
    std::fs::write(&config, cfg.to_string()).unwrap();
    let (_, err) = run("eval --schema schema.json");
    assert!(
        err.contains("Failed to load") && !err.contains("Item '"),
        "{err}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A saved encoder has bare names and often no pooler, and old checkpoints call the weight and
/// bias of a layer norm gamma and beta.
#[test]
fn every_tensor_naming_loads_the_same_model() {
    for m in tiny_models(&Device::Cpu) {
        let bare = m.weights.iter().filter_map(|(k, t)| {
            let (root, name) = k.split_once('.')?;
            let head = root.contains("classifier") || name.starts_with("pooler.");
            (!head).then(|| (name.to_string(), t.clone()))
        });
        let vb = VarBuilder::from_tensors(bare.collect(), DType::F32, &Device::Cpu);
        let model = Bert::load(&m.cfg, vb).unwrap();
        let h = model.forward(&m.ids, Some(&m.mask), Some(&m.types));
        let diff = max_diff(&mean(&h.unwrap(), &m.mask), &m.mean);
        assert!(diff < TOLERANCE, "{}, bare names: {diff}", m.name);

        let old = m.weights.iter().map(|(k, t)| {
            let k = k.replace("LayerNorm.weight", "LayerNorm.gamma");
            (k.replace("LayerNorm.bias", "LayerNorm.beta"), t.clone())
        });
        let model = m.load(&old.collect(), DType::F32).unwrap();
        let logits = model.forward(&m.ids, Some(&m.mask), Some(&m.types));
        let diff = max_diff(&logits.unwrap(), &m.logits);
        assert!(diff < TOLERANCE, "{}, gamma and beta: {diff}", m.name);
    }
}

/// No tensor of a checkpoint may be skipped or made up: each one that is missing or has another
/// shape stops the load, and the error names it.
#[test]
fn a_missing_or_misshaped_tensor_is_named() {
    for m in tiny_models(&Device::Cpu) {
        let error = |weights: &Weights, key: &str| match m.load(weights, DType::F32) {
            Ok(_) => panic!("{} loads without a good {key}", m.name),
            Err(e) => format!("{e:#}"),
        };
        for key in m.weights.keys() {
            let mut broken = m.weights.clone();
            let t = broken.remove(key).unwrap();
            let e = error(&broken, key);
            // The family prefix is found from the word embeddings, so theirs is not in the error.
            let named = match key.split_once('.').unwrap().1 {
                bare @ "embeddings.word_embeddings.weight" => bare,
                _ => key,
            };
            assert!(e.contains(named), "{} without {key}: {e}", m.name);

            broken.insert(key.clone(), Tensor::cat(&[&t, &t], 0).unwrap());
            let e = error(&broken, key);
            let named = e.contains("shape mismatch") && e.contains(key.as_str());
            assert!(named, "{} with a longer {key}: {e}", m.name);
        }
    }
}

/// These settings change the result, so a model that sets one is refused, not run without it.
#[test]
fn a_config_this_encoder_cannot_run_is_refused() {
    for (key, value) in [
        ("model_type", json!("mpnet")),
        ("num_attention_heads", json!(3)),
        ("position_embedding_type", json!("relative_key")),
        ("is_decoder", json!(true)),
        ("hidden_act", json!("gelu_10")),
    ] {
        let mut m = tiny_models(&Device::Cpu).remove(0);
        let named = value.as_str().unwrap_or(key).to_string();
        m.cfg[key] = value;
        let e = m.load(&m.weights, DType::F32).err().expect(key);
        assert!(format!("{e:#}").contains(&named), "{key}: {e:#}");
    }
}

#[test]
fn a_checkpoint_with_only_a_pickle_is_refused_with_a_fix() {
    let dir = std::env::temp_dir().join(format!("lemmata_bert_pickle_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let error = || weights_file(&dir).unwrap_err().to_string();
    assert!(error().ends_with("has no model.safetensors"), "{}", error());
    std::fs::write(dir.join("pytorch_model.bin"), "a pickle").unwrap();
    for part in ["never opens", "--revision refs/pr/", "save_pretrained"] {
        assert!(error().contains(part), "{}", error());
    }
    let weights = dir.join("model.safetensors");
    std::fs::write(&weights, "").unwrap();
    assert_eq!(weights_file(&dir).unwrap(), weights);
    std::fs::remove_dir_all(&dir).unwrap();
}
