//! v0.1.6 regressions: model.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;

use candle_core::{DType, Device, Tensor};
use lemmata::finetune::{
    CudaBackend, FinetuneMethod, PrepareOptions, VerifyArtifactOptions, check_training_setup,
    guard_eval_against_training_leakage, merge_finetuned_adapter, prepare_bundle, verify_artifact,
};
use lemmata::model::native::{self, LayaModel, ScoreRequest};
use lemmata::model::{
    Checkpoint, ChunkStrategy, Downloader, HfCli, HfRepo, ModelSpec, Question, QuestionType,
    TRAINING_MANIFEST_VERSION, safetensors_header_sha256, sha256_file,
};
use serde_json::{Value, json};

fn write_json(path: PathBuf, value: &Value) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, value.to_string()).unwrap();
}

/// A safetensors file that names these tensors and holds no data: enough for header reads.
fn header_only(path: &Path, names: &[&str]) {
    let entry = json!({"dtype": "F32", "shape": [0], "data_offsets": [0, 0]});
    let header: serde_json::Map<String, Value> = names
        .iter()
        .map(|n| (n.to_string(), entry.clone()))
        .collect();
    let header = Value::Object(header).to_string();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.as_bytes());
    std::fs::write(path, bytes).unwrap();
}

/// A finished run's `training_manifest.json` on the base `(slug, repo id, header digest)`.
fn manifest(mode: &str, base: (&str, &str, Option<&str>)) -> Value {
    json!({
        "manifest_version": TRAINING_MANIFEST_VERSION, "run_id": "ft_x", "status": "completed",
        "base_model": {"checkpoint_slug": base.0, "repo_id": base.1,
            "paradigm": "laya_joint_decision", "remote_base_header_sha256": base.2},
        "method": {"mode": mode},
        "artifacts": {},
    })
}

const ENGLISH: (&str, &str, Option<&str>) = ("english", "convaiinnovations/laya", None);

fn add_adapter_files(dir: &Path) {
    let cfg = json!({"peft_type": "LORA", "r": 2, "lora_alpha": 4.0});
    write_json(dir.join("adapter_config.json"), &cfg);
    let key = "base_model.model.encoder.layers.0.attn.Wo";
    header_only(
        &dir.join("adapter_model.safetensors"),
        &[
            &format!("{key}.lora_A.weight"),
            &format!("{key}.lora_B.weight"),
        ],
    );
}

/// A one-layer Laya checkpoint that the real loader runs, with weights set by `seed`.
fn tiny_laya(dir: &Path, seed: usize) {
    let (d, ff, vocab) = (64, 128, 32);
    write_json(
        dir.join("rl_agent_config.json"),
        &json!({"head_layers": 1, "max_len": 64, "head_max_len": 32}),
    );
    write_json(
        dir.join("encoder/config.json"),
        &json!({"model_type": "modernbert", "vocab_size": vocab, "hidden_size": d,
            "num_hidden_layers": 1, "num_attention_heads": 1, "intermediate_size": ff,
            "max_position_embeddings": 64, "layer_norm_eps": 1e-5, "pad_token_id": 0,
            "global_attn_every_n_layers": 1, "global_rope_theta": 10000.0,
            "local_attention": 16, "local_rope_theta": 10000.0}),
    );
    write_json(
        dir.join("tokenizer/tokenizer_config.json"),
        &json!({"cls_token": "[CLS]", "sep_token": "[SEP]", "mask_token": "[MASK]",
            "pad_token": "[PAD]"}),
    );
    let special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"].map(String::from);
    let words: serde_json::Map<String, Value> = special
        .into_iter()
        .chain((5..vocab).map(|i| format!("w{i}")))
        .enumerate()
        .map(|(i, w)| (w, json!(i)))
        .collect();
    write_json(
        dir.join("tokenizer/tokenizer.json"),
        &json!({"version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": null, "decoder": null,
            "model": {"type": "WordLevel", "vocab": words, "unk_token": "[UNK]"}}),
    );
    let shapes = [
        ("encoder.embeddings.tok_embeddings.weight", vec![vocab, d]),
        ("encoder.embeddings.norm.weight", vec![d]),
        ("encoder.layers.0.attn.Wqkv.weight", vec![3 * d, d]),
        ("encoder.layers.0.attn.Wo.weight", vec![d, d]),
        ("encoder.layers.0.mlp_norm.weight", vec![d]),
        ("encoder.layers.0.mlp.Wi.weight", vec![2 * ff, d]),
        ("encoder.layers.0.mlp.Wo.weight", vec![d, ff]),
        ("encoder.final_norm.weight", vec![d]),
        ("type_emb.weight", vec![3, d]),
        ("head.layers.0.norm1.weight", vec![d]),
        ("head.layers.0.norm1.bias", vec![d]),
        ("head.layers.0.self_attn.in_proj_weight", vec![3 * d, d]),
        ("head.layers.0.self_attn.in_proj_bias", vec![3 * d]),
        ("head.layers.0.self_attn.out_proj.weight", vec![d, d]),
        ("head.layers.0.self_attn.out_proj.bias", vec![d]),
        ("head.layers.0.norm2.weight", vec![d]),
        ("head.layers.0.norm2.bias", vec![d]),
        ("head.layers.0.linear1.weight", vec![4 * d, d]),
        ("head.layers.0.linear1.bias", vec![4 * d]),
        ("head.layers.0.linear2.weight", vec![d, 4 * d]),
        ("head.layers.0.linear2.bias", vec![d]),
        ("scorer.0.weight", vec![d]),
        ("scorer.0.bias", vec![d]),
        ("scorer.1.weight", vec![d, d]),
        ("scorer.1.bias", vec![d]),
        ("scorer.3.weight", vec![1, d]),
        ("scorer.3.bias", vec![1]),
    ];
    let tensors: HashMap<String, Tensor> = shapes
        .into_iter()
        .enumerate()
        .map(|(t, (name, shape))| {
            let value = |i: usize| match shape.len() {
                2 => (((i * 31 + (t + seed) * 17) % 97) as f32 - 48.0) * 0.01,
                _ if name.ends_with("bias") => 0.0,
                _ => 1.0,
            };
            let data: Vec<f32> = (0..shape.iter().product()).map(value).collect();
            let tensor = Tensor::from_vec(data, shape, &Device::Cpu).unwrap();
            (name.to_string(), tensor)
        })
        .collect();
    candle_core::safetensors::save(&tensors, dir.join("model.safetensors")).unwrap();
}

/// `spec`'s logits for `options` from the real loader.
fn logits(spec: &ModelSpec, state: &str, options: &[String]) -> Vec<f64> {
    let question = Question::new_choice("w5", options.to_vec());
    let model = native::shared_with_adapter(
        spec.family,
        &spec.base_weights_dir(),
        spec.adapter_dir.as_deref(),
    )
    .unwrap();
    let req = ScoreRequest {
        state,
        question: &question,
        question_id: None,
        options,
        strategy: ChunkStrategy::TruncatePrefix,
        hypothesis_template: None,
        multi_label: false,
    };
    model.score(&req).unwrap().logits
}

fn verify_errors(artifact_dir: &Path, base_dir: Option<&Path>) -> Vec<String> {
    let opts = VerifyArtifactOptions {
        artifact_dir: artifact_dir.to_path_buf(),
        split_dir: None,
        test_file: None,
        schema_path: None,
        base_dir: base_dir.map(Path::to_path_buf),
    };
    verify_artifact(&opts).unwrap().errors
}

// 1.1: an older run's weights beside a new run's manifest were served as the new run.
#[test]
fn weights_the_manifest_does_not_describe_are_refused() {
    let tmp = super::tmp("stale");
    // A full fine-tune exported over an adapter run, and an adapter run over a full fine-tune.
    let [full, lora] = ["full", "lora"].map(|mode| {
        let dir = tmp.join(mode);
        write_json(dir.join("training_manifest.json"), &manifest(mode, ENGLISH));
        add_adapter_files(&dir);
        header_only(&dir.join("model.safetensors"), &["scorer.1.weight"]);
        dir
    });
    for dir in [&full, &lora] {
        let arg = dir.to_str().unwrap();
        for spec in [
            ModelSpec::resolve(arg, None),
            ModelSpec::resolve("english", Some(dir)),
        ] {
            let err = format!("{:#}", spec.expect_err(arg));
            assert!(err.contains("older run"), "{err}");
        }
        let errors = verify_errors(dir, None);
        assert!(errors.iter().any(|e| e.contains("older run")), "{errors:?}");
    }

    // `--merge-full` records the merged weights that it leaves beside the adapter, and loads.
    let mut m = manifest("lora", ENGLISH);
    m["artifacts"] = json!({
        "merged_safetensors_header_sha256":
            safetensors_header_sha256(&lora.join("model.safetensors")).unwrap(),
        "adapter_safetensors_sha256":
            sha256_file(&lora.join("adapter_model.safetensors")).unwrap(),
    });
    write_json(lora.join("training_manifest.json"), &m);
    ModelSpec::resolve(lora.to_str().unwrap(), None).unwrap();
    ModelSpec::resolve("english", Some(&lora)).unwrap();
    assert_eq!(verify_errors(&lora, None), [""; 0]);
    let _ = std::fs::remove_dir_all(&tmp);
}

// 1.8: checkpoints that share a backbone loaded each other's adapters, and answered garbage.
#[test]
fn an_adapter_loads_only_on_the_base_it_was_trained_on() {
    let tmp = super::tmp("wrong_base");
    let (a, b, adapter) = (tmp.join("a"), tmp.join("b"), tmp.join("adapter"));
    for (dir, tensor) in [(&a, "scorer.1.weight"), (&b, "scorer.1.bias")] {
        write_json(dir.join("rl_agent_config.json"), &json!({}));
        write_json(dir.join("encoder/config.json"), &json!({"vocab_size": 32}));
        header_only(&dir.join("model.safetensors"), &[tensor]);
    }
    let header = safetensors_header_sha256(&a.join("model.safetensors")).unwrap();
    add_adapter_files(&adapter);
    let trained_on = |base| {
        write_json(
            adapter.join("training_manifest.json"),
            &manifest("lora", base),
        )
    };

    // By the header of the weights: a directory has no name to compare.
    trained_on((ENGLISH.0, ENGLISH.1, Some(&header)));
    ModelSpec::resolve(a.to_str().unwrap(), Some(&adapter)).unwrap();
    let err = ModelSpec::resolve(b.to_str().unwrap(), Some(&adapter)).unwrap_err();
    assert!(err.to_string().contains("trained on"), "{err:#}");

    // By name: these two share ModernBERT-large, and may not be downloaded here.
    trained_on(ENGLISH);
    let err = ModelSpec::resolve("typed-decisions", Some(&adapter)).unwrap_err();
    assert!(err.to_string().contains("pass -c english"), "{err:#}");

    // A damaged manifest names no base. It turned the check off.
    std::fs::write(adapter.join("training_manifest.json"), "{\"run_id\": ").unwrap();
    let err = ModelSpec::resolve("typed-decisions", Some(&adapter)).unwrap_err();
    assert!(err.to_string().contains("damaged"), "{err:#}");
    let _ = std::fs::remove_dir_all(&tmp);
}

// 2.1: a full fine-tune's artifacts are a complete model, but `<base>+<artifacts>`, with which
// climb scores a candidate, looked for an adapter in them.
#[test]
fn a_full_fine_tune_is_scored_from_its_own_weights() {
    let tmp = super::tmp("full_run");
    let run = tmp.join("run");
    let artifacts = run.join("artifacts");
    tiny_laya(&artifacts, 1);
    let header = safetensors_header_sha256(&artifacts.join("model.safetensors")).unwrap();
    // Trained on a base with another header, which the artifacts do not need.
    let base_header = "0".repeat(64);
    let mut m = manifest("full", (ENGLISH.0, ENGLISH.1, Some(&base_header)));
    m["artifacts"]["merged_safetensors_header_sha256"] = json!(header);
    write_json(artifacts.join("training_manifest.json"), &m);

    let options = ["w6".to_string(), "w7".to_string()];
    let want = LayaModel::load(&artifacts)
        .unwrap()
        .option_logits("w8 w9", QuestionType::Choice, "w5", &options)
        .unwrap();
    let inline = format!("english+{}", artifacts.display());
    for spec in [
        ModelSpec::resolve(artifacts.to_str().unwrap(), None),
        ModelSpec::resolve(&inline, None),
        ModelSpec::resolve("english", Some(&artifacts)),
        ModelSpec::resolve("english", Some(&run)),
    ] {
        let spec = spec.unwrap();
        assert_eq!(logits(&spec, "w8 w9", &options), want);
        // `test` and `experiment` run this guard first.
        guard_eval_against_training_leakage(
            &spec,
            None,
            &[],
            &BTreeMap::<String, ()>::new(),
            false,
        )
        .unwrap();
    }
    let err = ModelSpec::resolve("multilingual", Some(&artifacts)).unwrap_err();
    assert!(err.to_string().contains("trained on"), "{err:#}");
    let _ = std::fs::remove_dir_all(&tmp);
}

// 1.9 #1: the merged directory's manifest still named the adapter file, so `finetune verify`,
// `test`, and `experiment` refused the merged model.
#[test]
fn a_merged_model_passes_verification_and_keeps_its_whole_manifest() {
    let tmp = super::tmp("merge_verify");
    let (base, adapter, merged) = (tmp.join("base"), tmp.join("adapter"), tmp.join("merged"));
    tiny_laya(&base, 0);
    let header = safetensors_header_sha256(&base.join("model.safetensors")).unwrap();
    let cfg = json!({"peft_type": "LORA", "r": 1, "lora_alpha": 1.0});
    write_json(adapter.join("adapter_config.json"), &cfg);
    let key = "base_model.model.encoder.layers.0.attn.Wo";
    let ones = |shape: (usize, usize)| Tensor::ones(shape, DType::F32, &Device::Cpu).unwrap();
    let tensors = HashMap::from([
        (format!("{key}.lora_A.weight"), ones((1, 64))),
        (format!("{key}.lora_B.weight"), ones((64, 1))),
    ]);
    let weights = adapter.join("adapter_model.safetensors");
    candle_core::safetensors::save(&tensors, &weights).unwrap();
    let mut m = manifest("lora", (ENGLISH.0, ENGLISH.1, Some(&header)));
    m["artifacts"]["adapter_safetensors_sha256"] = json!(sha256_file(&weights).unwrap());
    // Two fields that lemmata's manifest struct does not have.
    m["preprocessor"] = json!(null);
    m["attempts"] = json!([{"wall_secs": 9}]);
    write_json(adapter.join("training_manifest.json"), &m);

    let report =
        merge_finetuned_adapter(&adapter, Some(base.to_str().unwrap()), &merged, false).unwrap();
    let copied = std::fs::read_to_string(merged.join("training_manifest.json")).unwrap();
    let copied: Value = serde_json::from_str(&copied).unwrap();
    assert_eq!(copied["attempts"], m["attempts"], "{copied}");
    assert!(copied.get("preprocessor").is_some(), "{copied}");
    assert_eq!(
        copied["artifacts"]["merged_safetensors_header_sha256"],
        report.merged_header_sha256.as_str()
    );
    assert_eq!(verify_errors(&merged, Some(&base)), [""; 0]);

    let options = ["w6".to_string(), "w7".to_string()];
    let live = ModelSpec::resolve(base.to_str().unwrap(), Some(&adapter)).unwrap();
    let want = logits(&live, "w8 w9", &options);
    let stock = ModelSpec::resolve(base.to_str().unwrap(), None).unwrap();
    assert_ne!(want, logits(&stock, "w8 w9", &options));
    for spec in [
        ModelSpec::resolve(merged.to_str().unwrap(), None),
        ModelSpec::resolve("english", Some(&merged)),
    ] {
        let spec = spec.unwrap();
        for (got, want) in logits(&spec, "w8 w9", &options).iter().zip(&want) {
            assert!((got - want).abs() < 1e-5, "{got} != {want}");
        }
        guard_eval_against_training_leakage(
            &spec,
            None,
            &[],
            &BTreeMap::<String, ()>::new(),
            false,
        )
        .unwrap();
    }

    // Writing into the base or the adapter would destroy it, even with --force.
    for out in [&base, &adapter] {
        let err = merge_finetuned_adapter(&adapter, base.to_str(), out, true).unwrap_err();
        assert!(err.to_string().contains("Cannot merge into"), "{err:#}");
    }
    let err = merge_finetuned_adapter(&merged, None, &tmp.join("again"), false).unwrap_err();
    assert!(err.to_string().contains("nothing to merge"), "{err:#}");
    let _ = std::fs::remove_dir_all(&tmp);
}

/// `finetune prepare` options over `tmp`'s files, for the tiny base in `tmp/base`.
fn prepare_options(tmp: &Path) -> PrepareOptions {
    PrepareOptions {
        split_dir: None,
        train_file: Some(tmp.join("train.jsonl")),
        val_file: Some(tmp.join("val.jsonl")),
        cal_file: None,
        forbid_test_file: None,
        schema_path: tmp.join("schema.json"),
        model: ModelSpec {
            family: Checkpoint::English,
            model_dir: Some(tmp.join("base")),
            adapter_dir: None,
            remote: None,
        },
        hf: HfRepo::parse("hf:acme/tiny").unwrap(),
        direct_head: false,
        method: FinetuneMethod::Lora,
        rank: 4,
        alpha: 8.0,
        use_rslora: true,
        lora_dropout: 0.05,
        unfreeze_laya_head: false,
        epochs: 1,
        lr: None,
        lr_head: None,
        train_args: vec![],
        batch_size: 4,
        grad_accum: 1,
        label_smoothing: 0.0,
        neftune_alpha: 0.0,
        rdrop_alpha: 0.0,
        multi_label: false,
        max_len: Some(48),
        head_max_len: Some(32),
        chunk_strategy: ChunkStrategy::TruncatePrefix,
        max_windows: 4,
        class_weights: "none".into(),
        focal_gamma: 0.0,
        grad_checkpointing: "auto".into(),
        distill_alpha: 0.5,
        distill_temp: 1.0,
        teacher_weight: 0.7,
        taxonomy_depth_weights: vec![],
        cuda: CudaBackend::Cpu,
        seed: 7,
        create_tar: false,
        out_dir: tmp.join("run"),
    }
}

// 1.9 #6: a row without an envelope went into the bundle as it was, so train.py read one field of
// it, or none, and hashed another text than lemmata did.
#[test]
fn prepare_writes_the_rows_lemmata_read() {
    let tmp = super::tmp("canonical");
    tiny_laya(&tmp.join("base"), 0);
    let schema = json!({"dept": {"type": "choice", "instructions": "w5",
        "criteria": ["billing", "tech"]}});
    write_json(tmp.join("schema.json"), &schema);
    // Several fields and no `state`; and an envelope with teacher fields.
    let rows = [
        r#"{"id": "a", "subject": "Invoice", "body": "charged twice", "label": {"dept": "billing"}}"#,
        r#"{"id": "b", "state": {"subject": "Crash", "n": 1.50}, "ground_truth": {"dept": "tech"}, "metadata": {"label_source": "teacher:mock:m", "teacher_probs": {"dept": {"billing": 0.25, "tech": 0.75}}, "teacher_confidence": {"dept": 0.75}}}"#,
    ];
    std::fs::write(tmp.join("train.jsonl"), rows.join("\n")).unwrap();
    let gold = r#"{"id":"v","state":"w8 w9","ground_truth":{"dept":"billing"},"source_uri":"v"}"#;
    std::fs::write(tmp.join("val.jsonl"), format!("{gold}\n")).unwrap();
    let opts = prepare_options(&tmp);
    let report = prepare_bundle(&opts).unwrap();

    let read = |name: &str| std::fs::read_to_string(report.bundle_dir.join(name)).unwrap();
    let train: Vec<Value> = read("data/train.jsonl")
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!((train.len(), report.train_rows), (2, 2));
    let state = json!({"subject": "Invoice", "body": "charged twice"});
    assert_eq!(train[0]["state"], state, "{}", train[0]);
    assert_eq!(train[0]["ground_truth"]["dept"], "billing");
    let sent: Value = serde_json::from_str(rows[1]).unwrap();
    assert_eq!(train[1]["metadata"], sent["metadata"]);
    // A canonical row keeps its bytes, so its run id and file hash stay as they were.
    assert_eq!(read("data/val.jsonl"), format!("{gold}\n"));

    // train.py refuses the bundle when a file's or its texts' digest is not the manifest's.
    let out = Command::new("python3")
        .arg(report.bundle_dir.join("train.py"))
        .args(["--dry-validate", "--artifacts-dir"])
        .arg(tmp.join("run/artifacts"))
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    // `trained_inputs.sha256.bin` says that a fine-tune owns the models beside it. After a dry run
    // that wrote it, training deleted the user's own model there.
    let dry_run = tmp.join("run/artifacts/dry_run_inputs.sha256.bin");
    assert!(dry_run.exists() && !dry_run.with_file_name("trained_inputs.sha256.bin").exists());
    let bundle: Value = serde_json::from_str(&read("bundle_manifest.json")).unwrap();
    let split = &bundle["splits"]["train"];
    assert_eq!(split["rows"], 2);
    let sha = sha256_file(&report.bundle_dir.join("data/train.jsonl")).unwrap();
    assert_eq!(split["file_sha256"], sha);

    // train.py stopped at a malformed line. Leaving the row out here would hide it.
    let cut = format!("{}\n{{\"id\": \"c\"", rows[0]);
    std::fs::write(tmp.join("train.jsonl"), cut).unwrap();
    let err = prepare_bundle(&opts).unwrap_err();
    assert!(err.to_string().contains("train.jsonl"), "{err:#}");
    let _ = std::fs::remove_dir_all(&tmp);
}

// 1.6: the bundle kept the labels as they were in the file, and train.py has its own rules: 0.8 was
// a yes, "y" was nothing, and so was a label without a name beside a second question.
#[test]
fn prepare_writes_the_labels_that_the_metrics_read() {
    let tmp = super::tmp("labels");
    tiny_laya(&tmp.join("base"), 0);
    let schema = json!({
        "tier": {"type": "choice", "instructions": "w5", "criteria": ["0", "1", "gold"]},
        "vip": {"type": "noul", "instructions": "w6"},
    });
    write_json(tmp.join("schema.json"), &schema);
    let (given, want): (Vec<Value>, Vec<Value>) = [
        (
            json!({"tier": 0, "vip": "y"}),
            json!({"tier": "0", "vip": true}),
        ),
        (
            json!({"tier": 1, "vip": 0.0}),
            json!({"tier": "1", "vip": false}),
        ),
        (
            json!({"tier": ["1"], "vip": "F"}),
            json!({"tier": "1", "vip": false}),
        ),
        (json!({"tier": "0", "vip": 0.8}), json!({"tier": "0"})),
        (json!("gold"), json!({"tier": "gold"})),
        (json!({"tier": ["0", "1"], "vip": 1}), json!({"vip": true})),
    ]
    .into_iter()
    .unzip();
    let rows = |name: &str| -> String {
        let row = |(i, l): (usize, &Value)| json!({"id": format!("{name}{i}"), "text": format!("{name} w{i}"), "label": l});
        given
            .iter()
            .enumerate()
            .map(|r| format!("{}\n", row(r)))
            .collect()
    };
    for name in ["train", "val"] {
        std::fs::write(tmp.join(format!("{name}.jsonl")), rows(name)).unwrap();
    }
    let report = prepare_bundle(&prepare_options(&tmp)).unwrap();
    for name in ["train", "val"] {
        let path = report.bundle_dir.join(format!("data/{name}.jsonl"));
        let read: Vec<Value> = std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str::<Value>(l).unwrap()["ground_truth"].clone())
            .collect();
        assert_eq!(read, want, "{name}");
        let told = format!("{name}.jsonl: left out 2 label(s)");
        let warned = report.warnings.iter().find(|w| w.contains(&told));
        assert!(
            warned.is_some_and(|w| w.contains("0.8 for 'vip'")),
            "{:?}",
            report.warnings
        );
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

// 2.1: a fine-tune that cannot train, or cannot be served, failed only after train.py had started.
#[test]
fn a_setup_that_cannot_train_is_refused_before_any_data_is_read() {
    let tmp = super::tmp("setup");
    tiny_laya(&tmp.join("base"), 0);
    let schema = json!({"dept": {"type": "choice", "instructions": "w5", "criteria": ["a", "b"]}});
    write_json(tmp.join("schema.json"), &schema);
    // A sentiment classifier: a sequence-classification head, and no entailment label.
    let labels = json!({"model_type": "modernbert", "id2label": {"0": "SAFE", "1": "INJECTION"}});
    write_json(tmp.join("classifier/config.json"), &labels);
    header_only(
        &tmp.join("classifier/model.safetensors"),
        &["classifier.weight"],
    );
    let classifier = ModelSpec {
        family: Checkpoint::ModernBertZeroShot,
        model_dir: Some(tmp.join("classifier")),
        adapter_dir: None,
        remote: None,
    };

    // The files these options name for train and val do not exist.
    let opts = prepare_options(&tmp);
    let check = |change: &dyn Fn(&mut PrepareOptions)| {
        let mut o = opts.clone();
        change(&mut o);
        check_training_setup(&o)
            .map(drop)
            .map_err(|e| e.to_string())
    };
    for method in [
        FinetuneMethod::Lora,
        FinetuneMethod::Dora,
        FinetuneMethod::Full,
    ] {
        check(&|o| o.method = method).unwrap();
    }
    let on_classifier = |o: &mut PrepareOptions, direct_head: bool| {
        (o.model, o.direct_head, o.head_max_len) = (classifier.clone(), direct_head, None);
    };
    check(&|o| on_classifier(o, true)).unwrap();
    let refused = |needle: &str, change: &dyn Fn(&mut PrepareOptions)| {
        let err = check(change).expect_err(needle);
        assert!(err.contains(needle), "{needle}: {err}");
    };
    refused("Pass --direct-head", &|o| on_classifier(o, false));
    refused("-c neobert", &|o| o.model.family = Checkpoint::NeoBert);
    refused("Laya", &|o| o.direct_head = true);
    refused("--lr", &|o| o.lr = Some(f64::NAN));
    refused("--alpha", &|o| o.alpha = 0.0);
    refused("--lora-dropout", &|o| o.lora_dropout = 1.5);
    refused("--label-smoothing", &|o| o.label_smoothing = -0.1);
    refused("--rdrop-alpha", &|o| o.rdrop_alpha = f64::INFINITY);
    let _ = std::fs::remove_dir_all(&tmp);
}

// Section 3: options longer than a round's budget left no finalist, and every logit was infinite.
#[test]
fn options_too_long_for_a_round_still_get_finite_scores() {
    let tmp = super::tmp("tournament");
    tiny_laya(&tmp, 0);
    // A round holds head_max_len - 16 = 16 tokens, and each option takes 21.
    let options: Vec<String> = (0..3)
        .map(|o| {
            let words: Vec<String> = (0..20)
                .map(|i| format!("w{}", 6 + (o * 7 + i) % 26))
                .collect();
            words.join(" ")
        })
        .collect();
    let spec = ModelSpec {
        family: Checkpoint::English,
        model_dir: Some(tmp.clone()),
        adapter_dir: None,
        remote: None,
    };
    let got = logits(&spec, "w8 w9", &options);
    assert!(got.iter().all(|z| z.is_finite()), "{got:?}");
    // As upstream and train.py: all in one prefix, each option cut to the same length.
    let want = LayaModel::load(&tmp)
        .unwrap()
        .option_logits("w8 w9", QuestionType::Choice, "w5", &options)
        .unwrap();
    assert_eq!(got, want);
    let _ = std::fs::remove_dir_all(&tmp);
}

// Section 3: when the question and its options filled the window, the model scored an empty text.
#[test]
fn a_prompt_that_leaves_no_room_for_the_text_is_an_error() {
    let tmp = super::tmp("no_room");
    tiny_laya(&tmp, 0);
    let tokenizer = native::load_tokenizer(&tmp.join("tokenizer/tokenizer.json")).unwrap();
    let windows = |text: &str, room: usize| {
        native::text_windows(&tokenizer, text, room, ChunkStrategy::SlidingWindow, 0)
    };
    let err = windows("w8 w9", 0).unwrap_err().to_string();
    assert!(err.contains("no room"), "{err}");
    assert!(err.contains("--max-len"), "{err}");
    assert_eq!(windows("w8 w9", 1).unwrap().0.len(), 2);
    // An empty text is what the caller asked for.
    assert_eq!(windows("", 0).unwrap().0, [[0u32; 0]]);
    let _ = std::fs::remove_dir_all(&tmp);
}

// Section 3: a folder that holds only `multilingual/` was reported as an installed `english`.
#[test]
fn a_missing_checkpoint_is_not_verified_by_a_subfolder() {
    let tmp = super::tmp("verify_english");
    for file in [
        "rl_agent_config.json",
        "model.safetensors",
        "tokenizer/tokenizer.json",
        "encoder/config.json",
    ] {
        write_json(tmp.join("multilingual").join(file), &json!({}));
    }
    let dl = Downloader {
        cli: HfCli::named("hf"),
    };
    let ready = |ckpt| dl.verify_checkpoint(ckpt, Some(&tmp)).unwrap().is_valid;
    assert!(ready(Checkpoint::Multilingual));
    assert!(!ready(Checkpoint::English));
    assert!(!ready(Checkpoint::AutoRoute));
    let _ = std::fs::remove_dir_all(&tmp);
}

// Section 3: `models list` includes `hf:` downloads.
#[test]
fn the_inventory_lists_hf_downloads() {
    let tmp = super::tmp("inventory");
    // Its config.json names the model it was tuned from.
    write_json(
        tmp.join("models/hf/acme--enc/config.json"),
        &json!({"model_type": "modernbert", "_name_or_path": "other/parent"}),
    );
    let out = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .args(["models", "list", "--json"])
        .current_dir(&tmp)
        // Without the models of the user who runs this test.
        .env("HOME", &tmp)
        .env_remove("XDG_CACHE_HOME")
        .env_remove("LEMMATA_MODELS_DIR")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let list: Value = serde_json::from_slice(&out.stdout).unwrap();
    let found = list["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["model"] == "hf:acme/enc")
        .unwrap_or_else(|| panic!("hf:acme/enc missing from {list}"));
    assert_eq!(found["repo_id"], "acme/enc", "{found}");
    let _ = std::fs::remove_dir_all(&tmp);
}

// 1.9 #9: a retrain in place kept the fingerprint, so files fitted on the old model still loaded.
#[test]
fn the_fingerprint_covers_the_training_manifest() {
    let tmp = super::tmp("fingerprint");
    add_adapter_files(&tmp);
    write_json(
        tmp.join("training_manifest.json"),
        &manifest("lora", ENGLISH),
    );
    let spec = ModelSpec {
        family: Checkpoint::English,
        model_dir: Some(PathBuf::from("no/such/base")),
        adapter_dir: Some(tmp.clone()),
        remote: None,
    };
    let first = spec.portable_fingerprint().unwrap();
    assert!(first.starts_with("v2:"), "{first}");
    // What lemmata 0.1.5 recorded for these files: a fingerprint, and a model id. Both still match.
    for recorded in [
        "cfa5cd3e5f43a2d2e1bd5499ea0037d6b4ab74c68f5e71d1940cfb4cca400840",
        "convaiinnovations/laya+ft:ft_x@cfa5cd3e5f43",
        &first,
        &spec.display_model_id(),
    ] {
        assert!(spec.is_recorded_as(recorded).unwrap(), "{recorded}");
    }
    assert!(!spec.is_recorded_as(&"0".repeat(64)).unwrap());

    // `calibrate --persist-to-model` replaces the profile that training fitted. A probe reads
    // embeddings, and stays valid. A policy weighs calibrated probabilities, and does not.
    let [old, new] = ["a", "b"].map(|digit| {
        let mut calibrated = manifest("lora", ENGLISH);
        calibrated["artifacts"]["calibration_sha256"] = json!(digit.repeat(64));
        write_json(tmp.join("training_manifest.json"), &calibrated);
        (
            spec.portable_fingerprint().unwrap(),
            spec.display_model_id(),
        )
    });
    assert_eq!(old.0, new.0);
    assert_ne!(old.1, new.1);
    assert!(spec.is_recorded_as(&old.0).unwrap());
    assert!(!spec.is_recorded_as(&old.1).unwrap());

    let mut retrained = manifest("lora", ENGLISH);
    retrained["results"] = json!({"best_step": 9});
    write_json(tmp.join("training_manifest.json"), &retrained);
    assert!(!spec.is_recorded_as(&first).unwrap());
    let _ = std::fs::remove_dir_all(&tmp);
}
