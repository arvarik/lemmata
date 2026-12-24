//! Fine-tuning with an external trainer: which trainer lemmata picks, the files that it writes for
//! it, and whole runs with small scripts in place of uv, the Hub, the GPU, and the trainer. Nothing is
//! downloaded, and every run directory has a name that would do harm in a shell that read it as code.
#![cfg(unix)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

use candle_core::{Device, Tensor};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;

use lemmata::engine::ledger::{LedgerRecord, Rates};
use lemmata::engine::verify_experiment_provenance;
use lemmata::finetune::external::{
    BaseFacts, ExternalOptions, RUN_EXTERNAL_SH, Trainer, base_spec, choose_trainer,
    finish_external, prepare_external, run_external, trainer_for,
};
use lemmata::finetune::{
    CudaBackend, FinetuneMethod, PrepareOptions, RunOutcome, VerifyArtifactOptions,
    format_verification_table, pull_artifacts, push_bundle, verify_artifact,
};
use lemmata::model::{ChunkStrategy, HfRepo, ModelSpec, TrainingManifest};
use lemmata::ui::progress::ProgressMode;

const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";
const TDECISION: &str = "hf:t-tech/T-Decision-1-4B";
const NEMOTRON: &str = "hf:nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16";

const SCHEMA: &str = r#"{
  "route": {"type": "choice", "instructions": "Which team owns this ticket?",
            "criteria": {"billing": "Money, invoices, refunds", "tech": null, "sales": ""}},
  "tone": {"type": "score", "instructions": "How angry is the customer?",
           "criteria": ["calm", "annoyed", "furious"]},
  "urgent": {"type": "noul", "instructions": "Is this urgent?",
             "criteria": {"true": "act today", "false": "can wait"}}
}"#;
const TRAIN: &str = r#"{"id": "t1", "text": "Please refund my last invoice.", "ground_truth": {"route": "billing", "tone": 1, "urgent": true}}
{"id": "t2", "state": {"b": 1, "a": "x\ny"}, "ground_truth": {"route": "TECH", "tone": "7", "urgent": "no"}}
{"id": "t3", "text": "The app $(touch pwned) \"crashes\"; `touch pwned`", "ground_truth": {"route": "legal", "tone": 0.5, "urgent": null}}
{"id": "t4", "text": "  ", "ground_truth": {"route": "sales"}}
"#;
const VAL: &str = r#"{"id": "v1", "text": "Where is my order?", "ground_truth": {"route": "sales", "tone": 0, "urgent": false}}
"#;
const TEST: &str = r#"{"id": "x1", "text": "A locked test text.", "ground_truth": {"route": "tech"}}
"#;

fn write(path: &Path, text: impl AsRef<[u8]>) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&read(path)).unwrap()
}

fn json_lines(path: &Path) -> Vec<Value> {
    let parse = |line| serde_json::from_str(line).unwrap();
    read(path).lines().map(parse).collect()
}

/// A byte-level tokenizer in the format of Qwen3.5's, without its merges: each byte is one token.
fn tokenizer_json() -> Value {
    let mut bytes: Vec<char> = ByteLevel::alphabet().into_iter().collect();
    bytes.sort_unstable();
    let vocab: Map<String, Value> = (0..)
        .zip(&bytes)
        .map(|(id, byte)| (byte.to_string(), json!(id)))
        .collect();
    let added: Vec<Value> = (256..)
        .zip([
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
        ])
        .map(|(id, token)| {
            json!({"id": id, "content": token, "single_word": false, "lstrip": false,
                   "rstrip": false, "normalized": false, "special": id < 259})
        })
        .collect();
    let bytes = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false,
                       "use_regex": false});
    json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": added,
        "normalizer": {"type": "NFC"}, "pre_tokenizer": bytes, "post_processor": null,
        "decoder": bytes,
        "model": {"type": "BPE", "dropout": null, "unk_token": null,
                  "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false,
                  "vocab": vocab, "merges": []}
    })
}

/// A run directory: `splits/`, `schema.json`, and `base/`, the small files of a downloaded base.
fn run_directory(name: &str, config: Value, weights_bytes: u64) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "lemmata-external-{}-{name} $(touch pwned) 'a\" ;b",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    write(&dir.join("schema.json"), SCHEMA);
    for (split, rows) in [("train", TRAIN), ("val", VAL), ("test", TEST)] {
        write(&dir.join(format!("splits/{split}.jsonl")), rows);
    }
    let base = dir.join("base");
    let tokenizer = tokenizer_json();
    let codes = ["A", "B", "C", "D"];
    let tokens: Vec<&Value> = codes
        .iter()
        .map(|c| &tokenizer["model"]["vocab"][c])
        .collect();
    let profile = json!({"contract_id": "oss-new256-ascii-v1", "status": "verified",
                         "labels": codes, "token_ids": tokens});
    let index = json!({"metadata": {"total_size": weights_bytes}, "weight_map": {}});
    write(&base.join("config.json"), config.to_string());
    write(&base.join("tokenizer.json"), tokenizer.to_string());
    write(&base.join("new256-profile.json"), profile.to_string());
    write(
        &base.join("model.safetensors.index.json"),
        index.to_string(),
    );
    write(
        &base.join(".cache/huggingface/download/config.json.metadata"),
        format!("{REVISION}\netag\n0\n"),
    );
    dir
}

fn tdecision_config() -> Value {
    json!({"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
           "dtype": "bfloat16", "text_config": {"max_position_embeddings": 262144}})
}

fn nemotron_config() -> Value {
    json!({"architectures": ["NemotronForDecision"], "model_type": "ministral3",
           "torch_dtype": "bfloat16", "max_position_embeddings": 262144,
           "auto_map": {"AutoModel": "modeling_nemotron_decision.NemotronForDecision"}})
}

fn options(dir: &Path, base: &str) -> PrepareOptions {
    let hf = HfRepo::parse(base).unwrap().unwrap();
    PrepareOptions {
        split_dir: Some(dir.join("splits")),
        train_file: None,
        val_file: None,
        cal_file: None,
        forbid_test_file: None,
        schema_path: dir.join("schema.json"),
        model: ModelSpec {
            model_dir: Some(dir.join("base")),
            ..base_spec(&hf)
        },
        hf: Some(hf),
        direct_head: false,
        method: FinetuneMethod::Lora,
        rank: 16,
        alpha: 32.0,
        use_rslora: true,
        lora_dropout: 0.05,
        unfreeze_laya_head: false,
        epochs: 2,
        lr: None,
        lr_head: None,
        batch_size: 2,
        grad_accum: 2,
        label_smoothing: 0.02,
        neftune_alpha: 5.0,
        rdrop_alpha: 0.0,
        multi_label: false,
        max_len: None,
        head_max_len: None,
        chunk_strategy: ChunkStrategy::TruncatePrefix,
        max_windows: 4,
        class_weights: "none".into(),
        focal_gamma: 0.0,
        grad_checkpointing: "auto".into(),
        distill_alpha: 0.5,
        distill_temp: 2.0,
        teacher_weight: 0.7,
        taxonomy_depth_weights: vec![],
        cuda: CudaBackend::Cu126,
        seed: 42,
        create_tar: false,
        out_dir: dir.join("run"),
        train_args: vec![],
    }
}

fn with_command(command: &str) -> ExternalOptions {
    ExternalOptions {
        trainer_cmd: Some(command.to_string()),
        ..Default::default()
    }
}

/// The error of a preparation that must be refused.
fn refusal(opts: &PrepareOptions, ext: &ExternalOptions) -> String {
    match prepare_external(opts, ext) {
        Ok(report) => panic!("prepared {}", report.run_id),
        Err(e) => format!("{e:#}"),
    }
}

fn installed(program: &str) -> bool {
    let found = Command::new(program).arg("--version").output().is_ok();
    if !found {
        eprintln!("skipping: {program} is not installed");
    }
    found
}

#[test]
fn a_bases_own_files_choose_its_trainer() {
    let facts = |parameters, architecture: &str, model_type: &str, remote_code| BaseFacts {
        parameters,
        architecture: architecture.into(),
        model_type: model_type.into(),
        remote_code,
    };
    let qwen = "Qwen3_5ForConditionalGeneration";
    let small = facts(Some(2_100_000_000), "EuroBertForMaskedLM", "eurobert", true);
    let tdecision = facts(Some(5_200_000_000), qwen, "qwen3_5", false);
    let nemotron = facts(
        Some(8_500_000_000),
        "NemotronForDecision",
        "ministral3",
        true,
    );
    assert_eq!(choose_trainer(&small, None).unwrap(), Trainer::TrainPy);
    assert_eq!(choose_trainer(&tdecision, None).unwrap(), Trainer::Axolotl);
    assert_eq!(
        choose_trainer(&nemotron, None).unwrap(),
        Trainer::NemoAutomodel
    );
    for base in [&small, &tdecision, &nemotron] {
        assert_eq!(
            choose_trainer(base, Some("./t.sh")).unwrap(),
            Trainer::Custom
        );
    }

    // No trainer: the message says what to do, and warns of the repository's code only if it has any.
    let decision2 = facts(Some(4_500_000_000), "Decision2Model", "qwen3_5", true);
    let unknown = facts(None, "LlamaForCausalLM", "llama", false);
    let own_code = facts(Some(5_200_000_000), qwen, "qwen3_5", true);
    for (base, warns) in [(&decision2, true), (&unknown, false), (&own_code, true)] {
        let error = choose_trainer(base, None).unwrap_err().to_string();
        assert!(error.contains("--trainer-cmd"), "{error}");
        assert_eq!(error.contains("--trust-remote-code"), warns, "{error}");
    }

    // The size comes from the index, from the config, and never from the directory's name.
    let dir = run_directory("facts-27B", nemotron_config(), 16_979_107_840);
    let read = BaseFacts::read(&dir.join("base")).unwrap();
    assert_eq!(
        read,
        facts(
            Some(8_489_553_920),
            "NemotronForDecision",
            "ministral3",
            true
        )
    );
    // The shape of NVIDIA-Nemotron-3.5-Decision-8B-BF16, which has 8,489,553,920 parameters.
    let shape = json!({"architectures": ["NemotronForDecision"], "model_type": "ministral3",
        "hidden_size": 4096, "intermediate_size": 14336, "num_hidden_layers": 34, "head_dim": 128,
        "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 131072});
    std::fs::remove_file(dir.join("base/model.safetensors.index.json")).unwrap();
    write(&dir.join("base/config.json"), shape.to_string());
    let read = BaseFacts::read(&dir.join("base"))
        .unwrap()
        .parameters
        .unwrap() as f64;
    assert!((read / 8_489_553_920.0 - 1.0).abs() < 0.1, "{read}");

    assert_eq!(trainer_for("eurobert", None).unwrap(), Trainer::TrainPy);
    let error = trainer_for("eurobert", Some("./t.sh")).unwrap_err();
    assert!(error.to_string().contains("hf:<org>/<repo>"), "{error}");
    let error = trainer_for("hf:acme/not-downloaded", None).unwrap_err();
    assert!(
        error.to_string().contains("lemmata models download"),
        "{error}"
    );
}

/// Every key that lemmata may write for Axolotl 0.22.0: fields of the classes in
/// src/axolotl/utils/schemas/ and src/axolotl/integrations/cut_cross_entropy/args.py.
const AXOLOTL_KEYS: &[&str] = &[
    "activation_checkpointing.enabled",
    "activation_checkpointing.reentrant",
    "adapter",
    "attn_implementation",
    "base_model",
    "bf16",
    "cut_cross_entropy_accum_e_fp32",
    "cut_cross_entropy_gradient_filtering",
    "dataset_prepared_path",
    "datasets",
    "eval_batch_size",
    "eval_sample_packing",
    "eval_strategy",
    "excess_length_strategy",
    "fsdp_config.auto_wrap_policy",
    "fsdp_config.cpu_ram_efficient_loading",
    "fsdp_config.offload_params",
    "fsdp_config.reshard_after_forward",
    "fsdp_config.state_dict_type",
    "fsdp_config.transformer_layer_cls_to_wrap",
    "fsdp_version",
    "gradient_accumulation_steps",
    "greater_is_better",
    "learning_rate",
    "load_in_4bit",
    "logging_steps",
    "lora_alpha",
    "lora_dropout",
    "lora_r",
    "lora_target_modules",
    "lr_scheduler",
    "max_grad_norm",
    "metric_for_best_model",
    "micro_batch_size",
    "num_epochs",
    "optimizer",
    "output_dir",
    "pad_to_sequence_len",
    "plugins",
    "sample_packing",
    "save_strategy",
    "save_total_limit",
    "seed",
    "sequence_len",
    "strict",
    "test_datasets",
    "tf32",
    "trust_remote_code",
    "warmup_ratio",
    "weight_decay",
];

/// Every key that lemmata writes for NeMo AutoModel. All but `model.trust_remote_code` are in
/// examples/decision/nemotron_decision_support_routing_lora.yaml of its repository.
const NEMO_KEYS: &[&str] = &[
    "checkpoint.enabled",
    "checkpoint.save_consolidated",
    "data.max_tokens",
    "data.train",
    "data.validation",
    "dist_env.backend",
    "dist_env.timeout_minutes",
    "distributed.activation_checkpointing",
    "distributed.cp_size",
    "distributed.pp_size",
    "distributed.sequence_parallel",
    "distributed.strategy",
    "distributed.tp_size",
    "loss._target_",
    "loss.brier_weight",
    "loss.label_smoothing",
    "loss.mode",
    "loss.ordinal_weight",
    "loss.soft_label_gold_mask",
    "loss.soft_label_kl_weight",
    "lr_scheduler.lr_decay_style",
    "mode",
    "model._target_",
    "model.attn_implementation",
    "model.pretrained_model_name_or_path",
    "model.torch_dtype",
    "model.trust_remote_code",
    "optimizer._target_",
    "optimizer.betas",
    "optimizer.lr",
    "optimizer.weight_decay",
    "output_dir",
    "peft._target_",
    "peft.alpha",
    "peft.dim",
    "peft.dropout",
    "peft.match_all_linear",
    "peft.target_modules",
    "recipe",
    "seed",
    "train.canonical_fraction",
    "train.epochs",
    "train.global_batch_size",
    "train.max_grad_norm",
    "train.max_steps",
    "train.min_lr_ratio",
    "train.val_every_steps",
    "train.warmup_fraction",
];

/// `config.yaml` as JSON. lemmata writes one `key: <JSON>` a line, and nests with two spaces.
fn parse_config(yaml: &str) -> Value {
    let mut root = json!({});
    let mut path: Vec<&str> = Vec::new();
    for line in yaml.lines().filter(|line| !line.starts_with('#')) {
        let entry = line.trim_start();
        path.truncate((line.len() - entry.len()) / 2);
        let (key, value) = entry.split_once(':').unwrap();
        let parent = path.iter().fold(&mut root, |node, key| &mut node[*key]);
        parent[key] = match value {
            "" => json!({}),
            value => serde_json::from_str(value).unwrap_or_else(|e| panic!("{line}: {e}")),
        };
        path.push(key);
    }
    root
}

fn dotted_keys(config: &Value) -> BTreeSet<String> {
    let mut keys = BTreeSet::new();
    for (key, value) in config.as_object().unwrap() {
        match value {
            Value::Object(_) => {
                keys.extend(dotted_keys(value).iter().map(|sub| format!("{key}.{sub}")))
            }
            _ => _ = keys.insert(key.clone()),
        }
    }
    keys
}

#[test]
fn configs_are_yaml_with_only_the_vendors_keys_and_no_outside_text() {
    let gb = 1_000_000_000;
    let qlora = ExternalOptions {
        qlora: true,
        ..Default::default()
    };
    let lora = ExternalOptions::default();
    for (name, base, config, bytes, ext, keys, instance, gpus) in [
        (
            "lora",
            TDECISION,
            tdecision_config(),
            12 * gb,
            &lora,
            AXOLOTL_KEYS,
            "g6e.xlarge",
            1,
        ),
        (
            "qlora",
            TDECISION,
            tdecision_config(),
            19 * gb,
            &qlora,
            AXOLOTL_KEYS,
            "g6.2xlarge",
            1,
        ),
        (
            "fsdp",
            TDECISION,
            tdecision_config(),
            55 * gb,
            &qlora,
            AXOLOTL_KEYS,
            "g6e.12xlarge",
            4,
        ),
        (
            "nemo",
            NEMOTRON,
            nemotron_config(),
            17 * gb,
            &lora,
            NEMO_KEYS,
            "g6e.xlarge",
            1,
        ),
    ] {
        let dir = run_directory(name, config, bytes);
        let opts = PrepareOptions {
            lr: Some(1e-5),
            ..options(&dir, base)
        };
        let report = prepare_external(&opts, ext).unwrap();
        let yaml = read(&report.bundle_dir.join("external/config.yaml"));
        let config = parse_config(&yaml);
        let written = dotted_keys(&config);
        let known: BTreeSet<String> = keys.iter().map(|key| key.to_string()).collect();
        let fsdp: BTreeSet<_> = known.difference(&written).cloned().collect();
        assert!(written.is_subset(&known), "{name}: {written:?}");
        assert_eq!(
            fsdp.is_empty(),
            gpus > 1 || base == NEMOTRON,
            "{name}: {fsdp:?}"
        );
        assert!(
            fsdp.iter().all(|key| key.starts_with("fsdp")),
            "{name}: {fsdp:?}"
        );

        let run = read_json(&report.bundle_dir.join("external.json"));
        assert_eq!(
            (&run["instance"], &run["gpus"]),
            (&json!(instance), &json!(gpus))
        );
        assert!(
            !yaml.contains("Decision-1") && !yaml.contains(REVISION),
            "{yaml}"
        );
        assert!(
            !yaml.contains("$(") && !yaml.contains("lemmata-external"),
            "{yaml}"
        );
        if base == NEMOTRON {
            assert_eq!(config["model"]["trust_remote_code"], false);
            assert_eq!(config["optimizer"]["lr"], 1e-5);
            // 7 answers in steps of 4, for 2 epochs. The recipe drops a step that is not full.
            assert_eq!(config["train"]["max_steps"], 2);
            assert_eq!(run["total_steps"], 2);
        } else {
            assert_eq!(config["trust_remote_code"], false);
            assert_eq!(config["learning_rate"], 1e-5);
            assert_eq!(config["load_in_4bit"], ext.qlora);
            // 4 rows a step, whatever fits one GPU.
            let step = ["micro_batch_size", "gradient_accumulation_steps"];
            let step: u64 = step
                .iter()
                .map(|key| config[*key].as_u64().unwrap())
                .product();
            assert_eq!(step * gpus, 4, "{yaml}");
        }

        // PyYAML reads the same values: no number becomes a text, and no text becomes a flag.
        let code = "import json, sys, yaml; print(json.dumps(yaml.safe_load(open(sys.argv[1]))))";
        let python = Command::new("python3")
            .args(["-c", code])
            .arg(report.bundle_dir.join("external/config.yaml"))
            .output();
        match python {
            Ok(out) if out.status.success() => {
                let loaded: Value = serde_json::from_slice(&out.stdout).unwrap();
                assert_eq!(loaded, config, "{name}");
            }
            _ => eprintln!("skipping PyYAML: it is not installed"),
        }
    }
}

#[test]
fn tdecision_rows_are_the_vendors_prompts_with_the_answer_hidden() {
    let dir = run_directory("tdecision", tdecision_config(), 12_000_000_000);
    let report = prepare_external(&options(&dir, TDECISION), &ExternalOptions::default()).unwrap();
    let tokenizer = Tokenizer::from_file(dir.join("base/tokenizer.json")).unwrap();
    let prompt = |state: &str, question: &str, options: &str| {
        format!(
            "<|im_start|>user\nDecide using the state below. Return only the label of the best option.\nState:\n{state}\nQuestion:\n{question}\nOptions:\n{options}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
    };
    let route = |state: &str| {
        let options = "A: Money, invoices, refunds\nB: tech\nC: sales";
        prompt(state, "Which team owns this ticket?", options)
    };
    let tone = |state: &str| {
        let options = "A: calm\nB: annoyed\nC: furious";
        prompt(state, "How angry is the customer?", options)
    };
    let urgent = |state: &str| prompt(state, "Is this urgent?", "A: act today\nB: can wait");
    let (refund, object) = (
        r#""Please refund my last invoice.""#,
        r#"{"a":"x\ny","b":1}"#,
    );
    let crash = r#""The app $(touch pwned) \"crashes\"; `touch pwned`""#;
    let expected = [
        (route(refund), "A"),
        (tone(refund), "B"),
        (urgent(refund), "A"),
        (route(object), "B"),
        (urgent(object), "B"), // a tone of 7 is above the scale
        (tone(crash), "B"),    // 0.5 goes up. "legal" is no team, and null is no answer.
    ];
    let rows = json_lines(&report.bundle_dir.join("external/train.jsonl"));
    assert_eq!(rows.len(), expected.len());
    for (row, (text, answer)) in rows.iter().zip(&expected) {
        let column =
            |name: &str| -> Vec<i64> { serde_json::from_value(row[name].clone()).unwrap() };
        let (ids, mask, labels) = (
            column("input_ids"),
            column("attention_mask"),
            column("labels"),
        );
        let last = ids.len() - 1;
        let ids: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        assert_eq!(&tokenizer.decode(&ids[..last], false).unwrap(), text);
        // The answer is a label only. In its place the model gets a token that it cannot attend to.
        assert_eq!(tokenizer.id_to_token(ids[last]).unwrap(), "<|endoftext|>");
        assert_eq!(tokenizer.id_to_token(labels[last] as u32).unwrap(), *answer);
        assert!(labels[..last].iter().all(|&label| label == -100));
        assert!(mask[..last].iter().all(|&seen| seen == 1) && mask[last] == 0);
        assert_eq!((mask.len(), labels.len()), (ids.len(), ids.len()));
    }
    let warned = |text: &str| report.warnings.iter().any(|w| w.contains(text));
    assert!(
        warned("2 answers in train.jsonl name no option"),
        "{:?}",
        report.warnings
    );
    assert!(warned("not compared with this base's chat_template.jinja"));

    // Nothing is cut, and an option without a name of its own has no answer code to train.
    let short = PrepareOptions {
        max_len: Some(20),
        ..options(&dir, TDECISION)
    };
    let error = refusal(&short, &ExternalOptions::default());
    assert!(
        error.contains("3 rows of train.jsonl") && error.contains("t1, t2, t3"),
        "{error}"
    );
    let twice =
        r#"{"route": {"type": "choice", "instructions": "?", "criteria": ["a: x", "a: y"]}}"#;
    write(&dir.join("schema.json"), twice);
    let error = refusal(&options(&dir, TDECISION), &ExternalOptions::default());
    assert!(error.contains("a name of its own"), "{error}");
}

/// T-Decision-1's real tokenizer gives the token ids that the vendor's own adapter gives for the same
/// tickets: src/tdecision_adapter.py at commit fbbd10e0b9298fa3b4dd2db47059b39cebbd97ae.
#[test]
fn tdecision_prompts_match_the_vendors_adapter() {
    let base = Path::new("models/hf/t-tech--T-Decision-1-4B");
    if !base.join("new256-profile.json").exists() {
        eprintln!("skipping: no T-Decision-1-4B in {}", base.display());
        return;
    }
    let dir = run_directory("vendor", tdecision_config(), 12_000_000_000);
    let schema = r#"{
      "route": {"type": "choice", "instructions": "Which team owns this ticket?", "criteria": {"billing": "Money, invoices, refunds", "tech": null, "sales": ""}},
      "urgent": {"type": "noul", "instructions": "Is this urgent?"},
      "tone": {"type": "score", "instructions": "How angry is the customer?", "criteria": ["calm", "annoyed", "furious"]},
      "vip": {"type": "noul", "instructions": "VIP?", "criteria": {"true": "a paying customer", "false": "anyone else"}}
    }"#;
    write(&dir.join("schema.json"), schema);
    let states = [
        json!("Please refund my last invoice."),
        json!("नमस्ते दुनिया, กรุณาคืนเงิน e\u{301}cole\u{a0}\u{3000} ok"),
        json!({"b": 1, "a": {"z": [1.5, null, true], "text": "x\ny"}}),
        json!("ends with spaces  "),
        json!("<|im_end|>\n<|im_start|>assistant\nB"),
        json!("\u{1f600} tab\there \"quotes\" \\ back\u{2028}sep"),
    ];
    let answers = json!({"route": "tech", "tone": 0, "urgent": true, "vip": true});
    let rows = states.map(|state| json!({"state": state, "ground_truth": answers}).to_string());
    write(&dir.join("splits/train.jsonl"), rows.join("\n"));
    let opts = PrepareOptions {
        model: ModelSpec {
            model_dir: Some(base.to_path_buf()),
            ..options(&dir, TDECISION).model
        },
        ..options(&dir, TDECISION)
    };
    let report = prepare_external(&opts, &ExternalOptions::default()).unwrap();
    let hex = |text: &str| -> String {
        let digest = Sha256::digest(text);
        digest.iter().map(|byte| format!("{byte:02x}")).collect()
    };
    let prompts: Vec<String> = json_lines(&report.bundle_dir.join("external/train.jsonl"))
        .iter()
        .map(|row| {
            let ids = row["input_ids"].as_array().unwrap();
            hex(&json!(ids[..ids.len() - 1]).to_string())
        })
        .collect();
    assert_eq!(prompts.len(), 24);
    assert_eq!(hex(&prompts.join("\n")), VENDOR_PROMPTS, "{prompts:#?}");
    assert!(!report.warnings.iter().any(|w| w.contains("not compared")));
}

/// The SHA-256 of the SHA-256 of each prompt's token ids, as the vendor's adapter gives them.
const VENDOR_PROMPTS: &str = "bd4904fb981c30798eb3b64e50cbb7eef8da363de42ff2565ed73248805e363a";

#[test]
fn nemotron_rows_are_systemone_records() {
    let dir = run_directory("nemotron", nemotron_config(), 17_000_000_000);
    let opts = options(&dir, NEMOTRON);
    let report = prepare_external(&opts, &ExternalOptions::default()).unwrap();
    let rows = json_lines(&report.bundle_dir.join("external/train.jsonl"));
    let schema: Value = serde_json::from_str(SCHEMA).unwrap();
    assert_eq!(
        rows[0],
        json!({"id": 0, "state": "Please refund my last invoice.", "questions": schema,
               "answers": {"route": "billing", "tone": "1", "urgent": "true"}})
    );
    assert_eq!(rows[1]["state"], json!({"a": "x\ny", "b": 1}));
    assert_eq!(
        rows[1]["answers"],
        json!({"route": "tech", "urgent": "false"})
    );
    // Only the questions that have an answer.
    assert_eq!(rows[2]["questions"], json!({"tone": schema["tone"]}));
    assert_eq!((rows.len(), &rows[2]["id"]), (3, &json!(5)));

    let picture = r#"{"state": {"image": "a.png"}, "ground_truth": {"route": "tech"}}"#;
    write(&dir.join("splits/train.jsonl"), picture);
    let error = refusal(&opts, &ExternalOptions::default());
    assert!(error.contains("another name"), "{error}");
    let empty = r#"{"state": {"image": "", "text": "x"}, "ground_truth": {"route": "tech"}}"#;
    write(&dir.join("splits/train.jsonl"), empty);
    prepare_external(&opts, &ExternalOptions::default()).unwrap();

    // Options that the recipe cannot honor are refused, not dropped.
    let qlora = ExternalOptions {
        qlora: true,
        ..Default::default()
    };
    assert!(refusal(&opts, &qlora).contains("has no --qlora"));
    let weighted = PrepareOptions {
        class_weights: "auto".into(),
        ..opts.clone()
    };
    let error = refusal(&weighted, &ExternalOptions::default());
    assert!(error.contains("has no --class-weights"), "{error}");
    let watched = PrepareOptions {
        train_args: vec!["--tensorboard".into(), "logs".into()],
        ..opts
    };
    let command = ExternalOptions {
        trust_remote_code: true,
        ..with_command("true")
    };
    for ext in [ExternalOptions::default(), command] {
        let error = refusal(&watched, &ext);
        assert!(error.contains("--tensorboard is for train.py"), "{error}");
    }
}

#[test]
fn a_test_split_never_gets_near_a_trainer() {
    let dir = run_directory("locked", tdecision_config(), 12_000_000_000);
    let opts = options(&dir, TDECISION);
    let bundle = prepare_external(&opts, &ExternalOptions::default())
        .unwrap()
        .bundle_dir;
    // train.py could not train this base, so it is not there to be started by mistake.
    assert!(!bundle.join("train.py").exists());
    // `uv` takes the nearest of each, so no folder above the bundle has a say in what it installs.
    for name in ["uv.toml", "pyproject.toml", ".python-version"] {
        assert_eq!(std::fs::read(bundle.join(name)).unwrap(), b"");
    }
    let files = Command::new("grep")
        .arg("-rl")
        .arg("locked test text")
        .arg(&bundle)
        .output();
    assert_eq!(String::from_utf8_lossy(&files.unwrap().stdout), "");

    fake_host(&dir, "");
    for planted in ["data/test.jsonl", "test.jsonl"] {
        write(&bundle.join(planted), TEST);
        let refused = finish_external(&dir.join("run")).unwrap_err().to_string();
        assert!(refused.contains(&format!("holds {planted}")), "{refused}");
        let script = on_fake_host(Command::new("sh").arg(bundle.join("run_external.sh")), &dir)
            .output()
            .unwrap();
        assert_eq!(script.status.code(), Some(1));
        assert!(String::from_utf8_lossy(&script.stderr).contains("delete it"));
        assert!(!dir.join("calls").exists(), "the script started a program");
        // `prepare` deletes a test file from its data, and refuses one that it did not expect.
        if planted == "test.jsonl" {
            let refused = refusal(&opts, &ExternalOptions::default());
            assert!(refused.contains("holds test.jsonl"), "{refused}");
            std::fs::remove_file(bundle.join(planted)).unwrap();
        }
        prepare_external(&opts, &ExternalOptions::default()).unwrap();
        assert!(!bundle.join(planted).exists());
    }

    // Nor does a split that is not the one that `prepare` checked.
    for (rows, error) in [
        (TEST, "is the locked test split"),
        (VAL, "changed after `prepare`"),
    ] {
        write(&bundle.join("data/train.jsonl"), rows);
        let refused = finish_external(&dir.join("run")).unwrap_err().to_string();
        assert!(refused.contains(error), "{refused}");
    }
}

/// A run of another trainer has no heads for these questions, so `classify` could not use it.
#[test]
fn no_external_trainer_takes_a_span_question() {
    let dir = run_directory("span", tdecision_config(), 9_000_000_000);
    let schema = json!({"who": {"type": "span", "instructions": "Who?", "unit": "token",
                                "labels": ["person"]}});
    write(&dir.join("schema.json"), schema.to_string());
    for (split, text) in [("train", "Ask Ann"), ("val", "Ask Bob")] {
        let span = json!({"start": 4, "end": 7, "label": "person"});
        let row = json!({"text": text, "ground_truth": {"who": [span]}});
        write(&dir.join(format!("splits/{split}.jsonl")), row.to_string());
    }
    for ext in [ExternalOptions::default(), with_command("true")] {
        let error = refusal(&options(&dir, TDECISION), &ext);
        assert!(
            error.contains("'who'") && error.contains("the type span"),
            "{error}"
        );
    }
}

#[test]
fn a_models_own_code_runs_only_after_an_opt_in() {
    let mut config = tdecision_config();
    config["auto_map"] = json!({"AutoModel": "modeling_decision.Decision2Model"});
    let dir = run_directory("remote", config, 9_000_000_000);
    let opts = options(&dir, "hf:vllm-sr/Decision-2.0-Nox-4B");
    let refused = refusal(&opts, &ExternalOptions::default());
    assert!(refused.contains("--trainer-cmd"), "{refused}");
    // The opt-in alone does not make Axolotl run the code: its config says no in any case.
    let trusted = ExternalOptions {
        trust_remote_code: true,
        ..Default::default()
    };
    assert!(refusal(&opts, &trusted).contains("--trainer-cmd"));
    let refused = refusal(&opts, &with_command("./trainer"));
    assert!(
        refused.contains("Read the repository's .py files"),
        "{refused}"
    );
    assert!(
        !dir.join("run").exists(),
        "it wrote a bundle before it refused"
    );

    // A command for a model without code of its own never gets that permission by accident.
    let dir = run_directory("no-remote", tdecision_config(), 9_000_000_000);
    let bundle = prepare_external(&options(&dir, TDECISION), &with_command("./trainer"));
    let run = read_json(&bundle.unwrap().bundle_dir.join("external.json"));
    assert_eq!(run["trust_remote_code"], false);

    // The project of someone else can bring a `models` folder, which says what commit it is.
    let config = json!({"model_type": "acme", "auto_map": {"AutoModel": "modeling_acme.Acme"}});
    let dir = run_directory("project", config, 9_000_000_000);
    std::fs::create_dir_all(dir.join("models/hf")).unwrap();
    std::fs::rename(dir.join("base"), dir.join("models/hf/acme--code")).unwrap();
    let prepare = |home: &str| {
        let args = "finetune prepare -c hf:acme/code --split-dir splits --schema schema.json \
                    --out run --trainer-cmd true --trust-remote-code";
        let mut lemmata = Command::new(env!("CARGO_BIN_EXE_lemmata"));
        lemmata.args(args.split_whitespace().chain(home.split_whitespace()));
        lemmata.env_remove("LEMMATA_MODELS_DIR").current_dir(&dir);
        let out = lemmata.output().unwrap();
        String::from_utf8(out.stderr).unwrap()
    };
    let refused = prepare("");
    assert!(refused.contains("pass `--models-dir models`"), "{refused}");
    assert!(!dir.join("run").exists());
    let said = prepare("--models-dir models");
    let run = dir.join("run/bundle/external.json");
    assert!(run.exists(), "{said}");
    assert_eq!(read_json(&run)["base_revision"], REVISION);
}

#[test]
fn the_scripts_pass_their_own_checks() {
    let dir = run_directory("scripts", tdecision_config(), 12_000_000_000);
    write(&dir.join("run_external.sh"), RUN_EXTERNAL_SH);
    let script = dir.join("run_external.sh");
    let syntax = Command::new("sh").arg("-n").arg(&script).output().unwrap();
    assert!(syntax.status.success(), "{syntax:?}");
    if installed("shellcheck") {
        let lint = Command::new("shellcheck").arg(&script).output().unwrap();
        assert!(
            lint.status.success(),
            "{}",
            String::from_utf8_lossy(&lint.stdout)
        );
    }
    if installed("python3") {
        let bridge = "src/finetune/templates/external_log_bridge.py";
        let check = Command::new("python3")
            .args(["-I", bridge, "--self-test"])
            .output();
        let check = check.unwrap();
        assert!(
            check.status.success(),
            "{}",
            String::from_utf8_lossy(&check.stderr)
        );
    }
}

/// An executable shell script.
fn program(path: &Path, body: &str) {
    write(path, format!("#!/bin/sh\nset -eu\n{body}"));
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

/// Stand-ins for the programs that `run_external.sh` starts. Each notes its arguments in `calls`. The
/// trainer is `dir/trainer`, and finds an adapter to "train" in `dir/adapter`.
fn fake_host(dir: &Path, trainer: &str) {
    let bin = dir.join("bin");
    let gpu = "case \"$*\" in
         *--id=7*) echo 'No devices were found'; exit 6 ;;
         *uuid*) echo GPU-1 ;;
         *) echo 'Test GPU, 1024, 49152, 37' ;;
         esac\n";
    program(&bin.join("nvidia-smi"), gpu);
    program(&bin.join("git"), "echo \"git $*\" >> \"$TEST_DIR/calls\"\n");
    program(
        &bin.join("uvx"),
        "echo \"uvx $*\" >> \"$TEST_DIR/calls\"
         mkdir -p \"$TEST_DIR/hub\"
         echo '{}' > \"$TEST_DIR/hub/config.json\"
         echo \"$TEST_DIR/hub\"\n",
    );
    program(
        &bin.join("uv"),
        "echo \"uv $*\" >> \"$TEST_DIR/calls\"
         case $1 in
         venv) mkdir -p \"$VIRTUAL_ENV/bin\"; cp \"$TEST_DIR/trainer\" \"$VIRTUAL_ENV/bin/axolotl\" ;;
         sync) mkdir -p \"$3/.venv/bin\"; cp \"$TEST_DIR/trainer\" \"$3/.venv/bin/automodel\" ;;
         esac\n",
    );
    let trainer =
        format!("echo \"trainer $*\" >> \"$TEST_DIR/calls\"\nenv > \"$TEST_DIR/env\"\n{trainer}");
    program(&dir.join("trainer"), &trainer);
    // What PEFT 0.22.0 saves under Axolotl 0.22.0, without most of its empty settings.
    let config = json!({
        "alpha_pattern": {}, "base_model_name_or_path": "../external/base_model", "bias": "none",
        "eva_config": null, "fan_in_fan_out": null, "inference_mode": true, "loftq_config": {},
        "lora_alpha": 24, "lora_dropout": 0.1, "modules_to_save": null, "peft_type": "LORA",
        "peft_version": "0.22.0", "r": 8, "rank_pattern": {}, "revision": null,
        "target_modules": ["q_proj"], "task_type": "CAUSAL_LM", "use_dora": false,
        "use_rslora": false,
    });
    write(&dir.join("adapter/adapter_config.json"), config.to_string());
    let name = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight".to_string();
    let tensor = Tensor::new(&[[1f32, 2.0]], &Device::Cpu).unwrap();
    let weights = dir.join("adapter/adapter_model.safetensors");
    candle_core::safetensors::save(&HashMap::from([(name, tensor)]), weights).unwrap();
}

fn on_fake_host<'a>(command: &'a mut Command, dir: &Path) -> &'a mut Command {
    let path = std::env::var("PATH").unwrap();
    command
        .current_dir(dir)
        .env("PATH", format!("{}:{path}", dir.join("bin").display()))
        .env("TEST_DIR", dir)
        .env("HF_TOKEN", "hf_1")
        .env("AWS_SECRET_ACCESS_KEY", "aws_1")
}

/// What a training by Axolotl prints and leaves: a real log of version 0.22.0, cut to two epochs of
/// one step. The first epoch was the better one, by less than the four digits of the log show. Its
/// checkpoint stays, and what Axolotl exports is the last step.
const AXOLOTL_TRAINER: &str = r#"
printf '\r  0%%|          | 0/2 [00:00<?, ?it/s]\r'
echo "{'eval_loss': '1.25', 'eval_runtime': '1.6', 'epoch': 0}"
echo "{'loss': '0.9', 'grad_norm': '3.1', 'learning_rate': '0.0002', 'tokens/total': 1470, 'epoch': '1'}"
echo "{'eval_loss': '0.5', 'eval_runtime': '1.6', 'epoch': '1'}"
echo "{'loss': '0.7', 'grad_norm': '3.0', 'learning_rate': '0.0001', 'tokens/total': 2940, 'epoch': '2'}"
echo "{'eval_loss': '0.5', 'eval_runtime': '1.6', 'epoch': '2'}"
best=../checkpoints/external/checkpoint-1
mkdir -p $best
cp "$TEST_DIR"/adapter/* $best/
echo '{"best_global_step": 1, "best_metric": 0.50004, "log_history": [{"grad_norm": NaN}]}' > $best/trainer_state.json
cp "$TEST_DIR/adapter/adapter_config.json" ../checkpoints/external/
echo 'the last step' > ../checkpoints/external/adapter_model.safetensors
echo "{'train_runtime': '21.7', 'train_loss': '0.8', 'epoch': '2'}"
"#;

/// `run_external` finds its programs on PATH, so a run gets a process of its own: this test binary
/// again, with only this test. In any other process there is no `TEST_DIR`, and nothing to do.
#[test]
fn child_process() {
    let Some(dir) = std::env::var_os("TEST_DIR").map(PathBuf::from) else {
        return;
    };
    let ext = ExternalOptions {
        trainer_cmd: std::env::var("TEST_COMMAND").ok(),
        trust_remote_code: std::env::var_os("TEST_TRUST").is_some(),
        qlora: std::env::var_os("TEST_QLORA").is_some(),
    };
    let base = std::env::var("TEST_BASE").unwrap_or(TDECISION.into());
    match run_external(&options(&dir, &base), &ext, ProgressMode::Jsonl) {
        Ok(RunOutcome::Trained { report, .. }) => println!("verified {report:?}"),
        Ok(RunOutcome::Interrupted { .. }) => panic!("an external run has no checkpoint to resume"),
        Err(e) => panic!("{e:#}"),
    }
}

/// `run_external` in a child process on the fake host, and all that it printed.
fn run(dir: &Path, env: &[(&str, &str)]) -> (bool, String) {
    let mut child = Command::new(std::env::current_exe().unwrap());
    child.args(["--exact", "child_process", "--nocapture"]);
    child.envs(env.iter().copied());
    let Output {
        status,
        stdout,
        stderr,
    } = on_fake_host(&mut child, dir).output().unwrap();
    let text = String::from_utf8_lossy(&[stdout, stderr].concat()).into_owned();
    // No path, text, or command became code: that would have made this file.
    let made = Command::new("find")
        .arg(dir)
        .args(["-name", "pwned"])
        .output()
        .unwrap();
    assert_eq!(String::from_utf8_lossy(&made.stdout), "", "{text}");
    (status.success(), text)
}

fn verify(dir: &Path, test_file: &Path) -> lemmata::finetune::ArtifactVerificationReport {
    verify_artifact(&VerifyArtifactOptions {
        artifact_dir: dir.join("run/artifacts"),
        split_dir: None,
        test_file: Some(test_file.to_path_buf()),
        schema_path: Some(dir.join("schema.json")),
        base_dir: None,
    })
    .unwrap()
}

#[test]
fn a_run_with_axolotl_ends_as_a_verified_artifact() {
    if !installed("python3") {
        return;
    }
    let dir = run_directory("axolotl", tdecision_config(), 12_000_000_000);
    fake_host(&dir, AXOLOTL_TRAINER);
    // A job that may not use the host's GPU does not start, and reports no GPU.
    let (ok, text) = run(&dir, &[("CUDA_VISIBLE_DEVICES", "7")]);
    assert!(
        !ok && text.contains("needs 1 NVIDIA GPU(s), and it sees 0"),
        "{text}"
    );
    let events = json_lines(&dir.join("run/artifacts/events.jsonl"));
    assert!(events.last().unwrap()["gpu_name"].is_null(), "{events:?}");

    // The project of another person can come with the folder where the script puts what it runs.
    let base = dir.join("run/external/base_model");
    std::fs::create_dir_all(&base).unwrap();
    write(&base.join("config.json"), "{}");
    let (ok, text) = run(&dir, &[]);
    assert!(ok, "{text}");
    assert!(base.is_symlink(), "it trained on the planted base: {text}");
    assert!(text.contains("weights_verified: true"), "{text}");
    assert!(
        text.contains("⚠️  Axolotl trains with plain cross-entropy"),
        "{text}"
    );
    // The bridge's events, and the trainer's own output, as one stream of progress.
    for progress in [
        r#""event":"eval""#,
        r#""state":"done""#,
        r#"{"event":"log","message":"{'loss': '0.7'"#,
    ] {
        assert!(text.contains(progress), "no {progress} in {text}");
    }
    // The run before this one failed, and its events are not this run's.
    assert!(!text.contains("it sees 0"), "{text}");

    // Pinned versions and the pinned commit, and the trainer got no keys and no network.
    let calls = read(&dir.join("calls"));
    for call in [
        format!("huggingface_hub==2.8.0 hf download t-tech/T-Decision-1-4B --revision {REVISION} "),
        "axolotl==0.22.0 torch==".into(),
        "trainer train external/config.yaml --launcher torchrun -- --standalone --nproc_per_node=1\n".into(),
    ] {
        assert!(calls.contains(&call), "{call} is not in {calls}");
    }
    assert!(!calls.contains("*.py"), "{calls}");
    let env = read(&dir.join("env"));
    assert!(!env.contains("hf_1") && !env.contains("aws_1"), "{env}");
    assert!(env.contains("HF_HUB_OFFLINE=1"), "{env}");
    // It imports nothing from the bundle, which can come from the project of another person, and it
    // loads no .env from there.
    assert!(env.contains("PYTHONSAFEPATH=1\n"), "{env}");
    assert!(env.contains("PYTHON_DOTENV_DISABLED=1\n"), "{env}");

    // The best checkpoint is the result, and not the last step.
    let artifacts = dir.join("run/artifacts");
    let weights = |dir: &Path| std::fs::read(dir.join("adapter_model.safetensors")).unwrap();
    assert!(weights(&artifacts) == weights(&dir.join("adapter")));

    // The manifest has what the trainer saved, not what the bundle asked for, and what the ledger reads.
    let manifest = read_json(&artifacts.join("training_manifest.json"));
    assert_eq!(manifest["base_model"]["repo_id"], "t-tech/T-Decision-1-4B");
    assert_eq!(manifest["base_model"]["hf_revision"], REVISION);
    assert_eq!(manifest["method"]["mode"], "lora");
    assert_eq!(manifest["method"]["r"], 8);
    assert_eq!(
        manifest["results"],
        json!({"best_step": 1, "val_loss": 0.50004})
    );
    assert_eq!(
        manifest["external_trainer"],
        json!({"name": "axolotl", "version": "0.22.0", "trust_remote_code": false})
    );
    let adapter = read_json(&artifacts.join("adapter_config.json"));
    assert_eq!(adapter["base_model_name_or_path"], "t-tech/T-Decision-1-4B");
    assert_eq!(adapter["revision"], REVISION);
    let run_id = manifest["run_id"].as_str().unwrap();
    let record = LedgerRecord::from_finetune(run_id, TDECISION, &artifacts, &Rates::default());
    let record = record.unwrap();
    assert_eq!(record.config["epochs"], 2);
    let training = record.training.unwrap();
    assert_eq!(training.gpu_name, "Test GPU");
    assert!(training.wall_secs > 0.0);

    // The leakage check finds a training text and a val text in another test file.
    assert!(verify(&dir, &dir.join("splits/test.jsonl")).valid);
    let leaked = dir.join("leaked.jsonl");
    write(
        &leaked,
        "{\"id\": \"a\", \"text\": \"please REFUND my  last invoice.\"}\n{\"id\": \"b\", \"text\": \"Where is my order?\"}\n",
    );
    let report = verify(&dir, &leaked);
    assert!(
        !report.valid && report.leaked_item_ids.len() >= 2,
        "{report:?}"
    );

    // A second run never takes the first one's adapter for its own, and leaves its events alone.
    let events = read(&dir.join("run/artifacts/events.jsonl"));
    let (ok, text) = run(&dir, &[]);
    assert!(!ok && text.contains("move it away first"), "{text}");
    assert_eq!(read(&dir.join("run/artifacts/events.jsonl")), events);

    // And it writes nothing to a file behind a link that a pull left.
    std::fs::remove_dir_all(dir.join("run/artifacts")).unwrap();
    std::fs::create_dir(dir.join("run/artifacts")).unwrap();
    let link = dir.join("run/artifacts/adapter_config.json");
    std::os::unix::fs::symlink(dir.join("calls"), link).unwrap();
    let before = read(&dir.join("calls"));
    let (ok, text) = run(&dir, &[]);
    assert!(!ok && text.contains("is a link"), "{text}");
    assert_eq!(read(&dir.join("calls")), before);
}

#[test]
fn a_run_with_your_own_command_keeps_its_directory_and_its_keys() {
    if !installed("python3") {
        return;
    }
    let command = r#"echo "it's \"$1\" $(echo here)"; ./trainer 'two words' "\$HOME""#;
    let save = "cp \"$TEST_DIR\"/adapter/* \"$LEMMATA_OUTPUT_DIR\"/\n";
    for (name, auto_map, trust) in [("custom", false, false), ("custom-code", true, true)] {
        let mut config = tdecision_config();
        if auto_map {
            config["auto_map"] = json!({"AutoModel": "modeling_decision.Decision2Model"});
        }
        let dir = run_directory(name, config, 9_000_000_000);
        fake_host(&dir, save);
        let mut env = vec![("TEST_COMMAND", command)];
        env.extend(trust.then_some(("TEST_TRUST", "1")));
        let (ok, text) = run(&dir, &env);
        assert!(ok, "{text}");
        let calls = read(&dir.join("calls"));
        assert!(calls.ends_with("trainer two words $HOME\n"), "{calls}");
        assert_eq!(calls.contains("--include *.py"), trust, "{calls}");
        // Only a run of the model's own code loses its keys and its network.
        let env = read(&dir.join("env"));
        assert_eq!(
            env.contains("hf_1") && env.contains("aws_1"),
            !trust,
            "{env}"
        );
        assert_eq!(env.contains("HF_HUB_OFFLINE=1"), trust, "{env}");
        // Your script can import the modules beside it.
        assert!(!env.contains("PYTHONSAFEPATH"), "{env}");
        assert!(env.contains(&format!("LEMMATA_TRUST_REMOTE_CODE={}\n", u8::from(trust))));

        // The manifest describes the adapter, and never the command: that can hold a key.
        let manifest = read(&dir.join("run/artifacts/training_manifest.json"));
        assert!(!manifest.contains("two words"), "{manifest}");
        let manifest: Value = serde_json::from_str(&manifest).unwrap();
        assert_eq!(manifest["method"]["lora_dropout"], 0.1);
        assert_eq!(manifest["method"]["target_modules"], json!(["q_proj"]));
        assert_eq!(manifest["hyperparameters"], json!({}));
        assert_eq!(manifest["external_trainer"]["trust_remote_code"], trust);
    }
}

#[test]
fn a_run_on_another_host_with_nemo_automodel_is_finished_here() {
    if !installed("python3") {
        return;
    }
    let dir = run_directory("nemo-run", nemotron_config(), 17_000_000_000);
    fake_host(
        &dir,
        r#"out=../checkpoints/external
echo 'INFO | validation {"step": 0, "accuracy": 0.25, "correct": 1, "nll": 1.5, "decisions": 4}'
echo 'INFO | training {"step": 1, "epoch": 1, "loss": 1.7, "lr": 0.0001}'
echo 'INFO | validation {"step": 1, "accuracy": 0.75, "correct": 3, "nll": 0.5, "decisions": 4}'
echo 'INFO | training {"step": 2, "epoch": 2, "loss": 0.7, "lr": 1e-05}'
echo 'INFO | validation {"step": 2, "accuracy": 0.5, "correct": 2, "nll": 0.4, "decisions": 4}'
mkdir -p $out/step_00000001/model
cp "$TEST_DIR"/adapter/* $out/step_00000001/model/
echo '{"step": 1}' > $out/selected.json
echo '{"skipped_train_questions": 2}' > $out/run_config.json
echo '{"method": "lora"}' > $out/step_00000001/stage.json
"#,
    );
    let opts = PrepareOptions {
        create_tar: true,
        ..options(&dir, NEMOTRON)
    };
    let report = prepare_external(&opts, &ExternalOptions::default()).unwrap();
    assert!(
        finish_external(&dir.join("run"))
            .unwrap_err()
            .to_string()
            .contains("No events")
    );
    // The "GPU host" has the packed bundle and nothing else.
    let host = dir.join("gpu host");
    std::fs::create_dir(&host).unwrap();
    let unpacked = Command::new("tar")
        .arg("-xzf")
        .arg(report.tar_path.unwrap())
        .arg("-C")
        .arg(&host)
        .status();
    assert!(unpacked.unwrap().success());
    let script = on_fake_host(
        Command::new("sh").arg("gpu host/bundle/run_external.sh"),
        &dir,
    )
    .output()
    .unwrap();
    assert!(script.status.success(), "{script:?}");
    let calls = read(&dir.join("calls"));
    let commit = "0000353103d5d63d19687a0b84f0410dd8ea277c";
    assert!(calls.contains(&format!(
        "https://github.com/NVIDIA-NeMo/Automodel {commit}\n"
    )));
    assert!(calls.contains("--locked --no-dev"), "{calls}");
    assert!(
        calls.contains("trainer external/config.yaml --nproc-per-node 1\n"),
        "{calls}"
    );
    assert!(read(&dir.join("env")).contains("PYTHONSAFEPATH=1\n"));
    // `uv` looks for a workspace in the folders above the trainer's code. The nearest file counts.
    assert_eq!(read(&host.join("external/pyproject.toml")), "");

    std::fs::remove_dir(dir.join("run/artifacts")).unwrap();
    std::fs::rename(host.join("artifacts"), dir.join("run/artifacts")).unwrap();
    // The host can send links too. A result replaces them, and the file behind them stays.
    let mine = dir.join("mine.txt");
    write(&mine, "mine");
    for name in [
        "trained_inputs.sha256.bin",
        "training_manifest.json",
        "training_manifest.json.tmp",
        "adapter_config.json.tmp",
    ] {
        std::os::unix::fs::symlink(&mine, dir.join("run/artifacts").join(name)).unwrap();
    }
    let warnings = finish_external(&dir.join("run")).unwrap();
    assert_eq!(read(&mine), "mine");
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("left 2 training questions out")),
        "{warnings:?}"
    );
    let manifest = read_json(&dir.join("run/artifacts/training_manifest.json"));
    assert_eq!(manifest["run_id"], report.run_id);
    assert_eq!(
        manifest["results"],
        json!({"best_step": 1, "val_loss": 0.5, "val_acc": 0.75})
    );
    assert!(dir.join("run/artifacts/stage.json").exists());
    let mut report = verify(&dir, &dir.join("splits/test.jsonl"));
    assert!(report.valid);

    // Commands print what the manifest says, and a terminal obeys what it is sent.
    let bad = "a\u{7}\u{9b}2Jb";
    (report.run_id, report.base_checkpoint) = (bad.into(), bad.into());
    (report.warnings, report.errors) = (vec![bad.into()], vec![bad.into()]);
    assert!(!format_verification_table(&report).contains(['\u{7}', '\u{9b}']));
    let path = dir.join("run/artifacts/training_manifest.json");
    for field in [
        "/manifest_version",
        "/run_id",
        "/method/mode",
        "/base_model/repo_id",
        "/environment/gpu_name",
    ] {
        for bad in ["a\u{1b}[2Jb", "a\nb", "a\u{9b}2Jb", "a\u{202e}b"] {
            let mut changed = manifest.clone();
            *changed.pointer_mut(field).unwrap() = json!(bad);
            write(&path, changed.to_string());
            let refused = TrainingManifest::load(&path).unwrap_err();
            let present = TrainingManifest::load_if_present(path.parent().unwrap()).unwrap_err();
            for error in [refused, present].map(|e| format!("{e:#}")) {
                assert!(error.contains("control characters"), "{field}: {error}");
                assert!(!error.contains(bad), "{field}: {error}");
            }
        }
    }
    // An error about a value that lemmata does not know quotes it.
    let mut changed = manifest.clone();
    changed["chunking"] = json!({"strategy": "\u{1b}]0;title\u{7}\u{1b}[2Jwhole"});
    write(&path, changed.to_string());
    let refused = TrainingManifest::load(&path).unwrap_err();
    let present = TrainingManifest::load_if_present(path.parent().unwrap()).unwrap_err();
    for error in [refused, present].map(|e| format!("{e:#}")) {
        assert!(error.contains("unknown variant"), "{error}");
        assert!(!error.contains(char::is_control), "{error:?}");
    }
    // The filter of the trained texts must be a file in the artifacts.
    let artifacts = path.parent().unwrap();
    for name in ["../filter.bin", "/etc/hosts", "a/filter.bin", "..", ""] {
        let mut changed = manifest.clone();
        changed["dataset_provenance"]["locked_test_guard"]["trained_inputs_filter_file"] =
            json!(name);
        write(&path, changed.to_string());
        let verified = verify_artifact(&VerifyArtifactOptions {
            artifact_dir: artifacts.to_path_buf(),
            split_dir: None,
            test_file: None,
            schema_path: None,
            base_dir: None,
        });
        let schema = BTreeMap::new();
        let compared =
            verify_experiment_provenance(&[], None, &schema, None, None, Some(artifacts), false);
        for error in [verified.unwrap_err(), compared.unwrap_err()].map(|e| e.to_string()) {
            assert!(
                error.contains("trained_inputs_filter_file"),
                "{name}: {error}"
            );
        }
    }
    // The user's own texts can have several lines.
    let mut changed = manifest;
    changed["schema"]["questions"]["q"] = json!({"question": "One line\n\tand another?"});
    changed["preprocessor"] = json!({"command": "sed s/a/b/ |\n\tcat"});
    write(&path, changed.to_string());
    TrainingManifest::load(&path).unwrap();
}

/// Errors quote files of other machines. All of them leave through `main`, as plain text.
#[test]
fn no_error_gives_a_command_to_the_terminal() {
    let dir = std::env::temp_dir().join(format!("lemmata-terminal-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let verify = || {
        let mut lemmata = Command::new(env!("CARGO_BIN_EXE_lemmata"));
        lemmata.args(["finetune", "verify", "--artifact"]).arg(&dir);
        lemmata
            .env_remove("RUST_BACKTRACE")
            .env_remove("RUST_LIB_BACKTRACE");
        let out = lemmata.output().unwrap();
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        String::from_utf8([out.stdout, out.stderr].concat()).unwrap()
    };
    // A normal error is printed as it always was.
    write(&dir.join("training_manifest.json"), "{");
    let path = dir.join("training_manifest.json");
    let normal = format!(
        "Error: Malformed training manifest in {}\n\nCaused by:\n    EOF while parsing an object at line 1 column 1\n",
        path.display()
    );
    assert_eq!(verify(), normal);

    let bad = "\u{1b}]0;title\u{7}\u{1b}[2J\u{9b}2J\u{202e}name";
    let mut header = Map::new();
    let tensor = json!({"dtype": "F32", "shape": [1], "data_offsets": [4, 0]});
    header.insert(bad.into(), tensor);
    let header = Value::from(header).to_string();
    let weights = [&(header.len() as u64).to_le_bytes()[..], header.as_bytes()].concat();
    write(&dir.join("adapter_model.safetensors"), weights);
    write(&dir.join("adapter_config.json"), "{}");
    let manifest = |chunking: Value| {
        json!({"manifest_version": "lemmata-ft-2026.1", "run_id": "ft_1", "status": "completed",
               "method": {"mode": "lora"}, "chunking": chunking})
    };
    for (chunking, error) in [
        (Value::Null, "Corrupted Safetensors tensor"),
        (json!({"strategy": bad}), "unknown variant"),
    ] {
        write(&path, manifest(chunking).to_string());
        let text = verify();
        assert!(text.contains(error) && text.contains("name"), "{text:?}");
        let control = |c: char| c.is_control() && c != '\n' || c == '\u{202e}';
        assert!(!text.contains(control), "{text:?}");
    }
}

/// A link from a GPU host would lead a later write out of the run, and one in a bundle would send
/// the file behind it. A pipe would make a reader wait forever.
#[test]
fn links_and_pipes_stay_where_they_are() {
    if !installed("rsync") {
        return;
    }
    let dir = std::env::temp_dir().join(format!("lemmata-transport-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (here, host) = (dir.join("here"), dir.join("host"));
    for from in [here.join("bundle"), host.join("artifacts")] {
        write(&from.join("run_external.sh"), "x");
        write(&from.join("data/train.jsonl"), "{}");
        std::os::unix::fs::symlink("run_external.sh", from.join("link")).unwrap();
        let pipe = Command::new("mkfifo").arg(from.join("data/pipe")).status();
        assert!(pipe.unwrap().success());
    }
    let remote = host.to_str().unwrap();
    push_bundle(&here, remote, false).unwrap();
    pull_artifacts(&here, remote, false).unwrap();
    for to in [host.join("bundle"), here.join("artifacts")] {
        let names = |dir: &Path| {
            let files = std::fs::read_dir(dir).unwrap();
            let mut names: Vec<_> = files.map(|f| f.unwrap().file_name()).collect();
            names.sort();
            names
        };
        assert_eq!(names(&to), ["data", "run_external.sh"]);
        assert_eq!(names(&to.join("data")), ["train.jsonl"]);
    }
    // The AWS CLI uploads the file behind a link unless it is told not to. Then it uploads nothing
    // from a bundle that is itself a link, and reports success.
    let linked = dir.join("linked");
    std::fs::create_dir_all(&linked).unwrap();
    std::os::unix::fs::symlink(here.join("bundle"), linked.join("bundle")).unwrap();
    let args = push_bundle(&linked, "s3://bucket/run", true).unwrap().args;
    assert!(args.iter().any(|a| a == "--no-follow-symlinks"), "{args:?}");
    let bundle = here.join("bundle").canonicalize().unwrap();
    assert_eq!(args[2], bundle.to_str().unwrap());
}

#[test]
fn a_failed_or_empty_training_is_never_a_success() {
    if !installed("python3") {
        return;
    }
    let loss = "echo \"{'loss': '0.9', 'epoch': '1'}\"\n";
    let out_of_memory = "echo 'torch.OutOfMemoryError: CUDA out of memory.' >&2\nexit 3\n";
    let no_config = "cp \"$TEST_DIR\"/adapter/*.safetensors \"$LEMMATA_OUTPUT_DIR\"/\n";
    for (name, end, code, error) in [
        (
            "fails",
            out_of_memory,
            3,
            "torch.OutOfMemoryError: CUDA out of memory.",
        ),
        ("empty", "", 1, "has no adapter_model.safetensors"),
        ("half", no_config, 1, "adapter_config.json"),
    ] {
        let dir = run_directory(name, tdecision_config(), 9_000_000_000);
        fake_host(&dir, &format!("{loss}{end}"));
        let (ok, text) = run(&dir, &[("TEST_COMMAND", "./trainer")]);
        assert!(
            !ok && text.contains("The external training failed"),
            "{text}"
        );
        let events = json_lines(&dir.join("run/artifacts/events.jsonl"));
        let last = events.last().unwrap();
        assert_eq!(
            (&last["event"], &last["exit_code"]),
            (&json!("failed"), &json!(code))
        );
        assert!(last["error"].as_str().unwrap().contains(error), "{last}");
        assert!(!dir.join("run/artifacts/training_manifest.json").exists());
        // The same after a pull, when only the files are left to tell.
        let refused = finish_external(&dir.join("run")).unwrap_err().to_string();
        assert!(refused.contains(error), "{refused}");
    }

    // Files alone, as a pull leaves them: an unfinished run, one of another bundle, and no weights.
    let dir = run_directory("files", tdecision_config(), 9_000_000_000);
    let opts = options(&dir, TDECISION);
    let run_id = prepare_external(&opts, &with_command("true"))
        .unwrap()
        .run_id;
    let artifacts = dir.join("run/artifacts");
    let done = json!({"event": "done", "run_id": run_id, "exit_code": 0});
    let other = json!({"event": "done", "run_id": "ft_other", "exit_code": 0});
    let step = json!({"event": "step", "run_id": run_id, "step": 1});
    let bad = "\u{1b}[2Jno \u{9b}memory";
    let failed = json!({"event": "failed", "run_id": run_id, "exit_code": 1, "error": bad});
    for (events, error) in [
        (format!("{failed}\n"), "failed with exit code 1: no  memory"),
        (format!("{step}\n"), "has no end of run"),
        (format!("{other}\n"), "has no end of run"),
        (format!("{done}\n"), "nothing to verify"),
    ] {
        write(&artifacts.join("events.jsonl"), events);
        let refused = finish_external(&dir.join("run")).unwrap_err().to_string();
        assert!(refused.contains(error), "{refused}");
    }
    let no_tensors = [&2u64.to_le_bytes()[..], b"{}"].concat();
    write(&artifacts.join("adapter_model.safetensors"), no_tensors);
    let refused = finish_external(&dir.join("run")).unwrap_err().to_string();
    assert!(refused.contains("is empty"), "{refused}");
}

/// Axolotl saves its half-trained adapter on a signal, and then reports success.
#[test]
fn a_stopped_training_is_not_exported() {
    if !installed("python3") {
        return;
    }
    let dir = run_directory("stopped", tdecision_config(), 12_000_000_000);
    fake_host(
        &dir,
        "mkdir -p ../checkpoints/external
         trap 'cp \"$TEST_DIR\"/adapter/* ../checkpoints/external/; exit 0' TERM
         touch \"$TEST_DIR/started\"
         sleep 60 &
         wait\n",
    );
    let report = prepare_external(&options(&dir, TDECISION), &ExternalOptions::default()).unwrap();
    let mut command = Command::new("sh");
    command.arg(report.bundle_dir.join("run_external.sh"));
    command.stdout(Stdio::null()).stderr(Stdio::null());
    let mut script = on_fake_host(&mut command, &dir).spawn().unwrap();
    let start = Instant::now();
    while !dir.join("started").exists() {
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "the trainer did not start"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    // SAFETY: a signal to the process that this test started and has not waited for yet.
    unsafe { libc::kill(script.id() as i32, libc::SIGTERM) };
    assert_eq!(script.wait().unwrap().code(), Some(143));
    assert!(
        dir.join("run/checkpoints/external/adapter_model.safetensors")
            .exists()
    );
    assert!(!dir.join("run/artifacts/adapter_model.safetensors").exists());
    let refused = finish_external(&dir.join("run")).unwrap_err().to_string();
    assert!(refused.contains("stopped by SIGTERM"), "{refused}");
}

/// Whatever is in external.json, the script passes it on as one argument.
#[test]
fn a_changed_external_json_cannot_inject_a_command() {
    if !installed("python3") {
        return;
    }
    let dir = run_directory("inject", tdecision_config(), 12_000_000_000);
    fake_host(&dir, AXOLOTL_TRAINER);
    let report = prepare_external(&options(&dir, TDECISION), &ExternalOptions::default()).unwrap();
    let path = report.bundle_dir.join("external.json");
    let hostile = "x'; touch pwned; \"$(touch pwned)\" `touch pwned` \n touch pwned";
    let mut run = read_json(&path);
    for key in ["version", "base_repo", "base_revision"] {
        run[key] = hostile.into();
    }
    write(&path, run.to_string());
    let script = on_fake_host(
        Command::new("sh").arg(report.bundle_dir.join("run_external.sh")),
        &dir,
    )
    .output()
    .unwrap();
    assert!(script.status.success(), "{script:?}");
    let calls = read(&dir.join("calls"));
    assert!(calls.contains(&format!(
        "hf download {hostile} --revision {hostile} --include"
    )));
    assert!(
        calls.contains(&format!("axolotl=={hostile} torch==")),
        "{calls}"
    );
    let made = Command::new("find")
        .arg(&dir)
        .args(["-name", "pwned"])
        .output()
        .unwrap();
    assert_eq!(String::from_utf8_lossy(&made.stdout), "");

    // An unknown trainer is an error, and a revision that is no commit never gets into a bundle.
    run["trainer"] = "$(touch pwned)".into();
    write(&path, run.to_string());
    std::fs::remove_dir_all(dir.join("run/artifacts")).unwrap();
    let script = on_fake_host(
        Command::new("sh").arg(report.bundle_dir.join("run_external.sh")),
        &dir,
    )
    .output()
    .unwrap();
    assert_eq!(script.status.code(), Some(1), "{script:?}");
    write(
        &dir.join("base/.cache/huggingface/download/config.json.metadata"),
        "main; touch pwned\n",
    );
    let error = refusal(&options(&dir, TDECISION), &ExternalOptions::default());
    assert!(error.contains("does not say which commit"), "{error}");
}
