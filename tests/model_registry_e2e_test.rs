use lemmata::model::registry::{
    compute_dir_size_bytes, inspect_model_directory, print_models_inventory, scan_registered_models,
};
use lemmata::model::{HeadParadigm, detect_checkpoint_family};
use std::path::Path;

fn write_minimal_safetensors(path: &Path, header_json: &str) {
    let header_bytes = header_json.as_bytes();
    let len_bytes = (header_bytes.len() as u64).to_le_bytes();
    let mut buf = Vec::with_capacity(8 + header_bytes.len());
    buf.extend_from_slice(&len_bytes);
    buf.extend_from_slice(header_bytes);
    std::fs::write(path, buf).expect("failed to write minimal safetensors");
}

#[test]
fn test_scan_all_seven_local_models_and_verify_paradigms() {
    let models_root = std::env::var_os("LEMMATA_MODELS_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| Path::new("models").to_path_buf());
    if !models_root.join("laya/config.json").exists() {
        eprintln!("Skipping local models scan on CI runner without downloaded weights");
        return;
    }
    let specs = scan_registered_models();
    // The seven below. `models/hf/` can hold any number of others.
    assert!(specs.len() >= 7, "found only {}", specs.len());

    print_models_inventory(&specs);

    // 1. Laya English (JointSinglePass)
    let laya_en = inspect_model_directory(&models_root.join("laya")).unwrap();
    assert_eq!(laya_en.model_id, "convaiinnovations/laya");
    assert_eq!(laya_en.detected_paradigm, HeadParadigm::JointSinglePass);
    assert_eq!(laya_en.max_position_embeddings, 8192);
    assert!(laya_en.total_parameters > 350_000_000);
    assert!(laya_en.disk_usage_bytes > 800_000_000);
    assert!(laya_en.is_valid);

    // 2. Laya Multilingual / mmBERT-base (JointSinglePass)
    let laya_multi = inspect_model_directory(&models_root.join("laya/multilingual")).unwrap();
    assert_eq!(laya_multi.model_id, "convaiinnovations/laya-multilingual");
    assert_eq!(laya_multi.detected_paradigm, HeadParadigm::JointSinglePass);
    assert_eq!(laya_multi.max_position_embeddings, 8192);
    assert_eq!(laya_multi.vocab_size, 256_000);
    assert!(laya_multi.total_parameters > 300_000_000);
    assert!(laya_multi.disk_usage_bytes > 600_000_000);
    assert!(laya_multi.is_valid);

    // 3. Laya Typed-Decisions (JointSinglePass)
    let laya_typed = inspect_model_directory(&models_root.join("laya/typed-decisions")).unwrap();
    assert_eq!(
        laya_typed.model_id,
        "convaiinnovations/laya-typed-decisions"
    );
    assert_eq!(laya_typed.detected_paradigm, HeadParadigm::JointSinglePass);
    assert_eq!(laya_typed.max_position_embeddings, 8192);
    assert!(laya_typed.total_parameters > 350_000_000);
    assert!(laya_typed.disk_usage_bytes > 800_000_000);
    assert!(laya_typed.is_valid);

    // Ensure non-recursive compute_dir_size_bytes on models/laya does not double-count subdirectories
    assert!(
        laya_en.disk_usage_bytes < 1_000_000_000,
        "models/laya disk_usage_bytes ({}) should not include multilingual + typed-decisions",
        laya_en.disk_usage_bytes
    );

    // 4. ModernBERT-large-zeroshot-v2.0 (PairwiseNliCrossEncoder)
    let modernbert = inspect_model_directory(&models_root.join("modernbert-zeroshot")).unwrap();
    assert_eq!(
        modernbert.model_id,
        "MoritzLaurer/ModernBERT-large-zeroshot-v2.0"
    );
    assert_eq!(modernbert.model_type, "modernbert");
    assert_eq!(
        modernbert.detected_paradigm,
        HeadParadigm::PairwiseNliCrossEncoder
    );
    assert_eq!(modernbert.max_position_embeddings, 8192);
    assert!(modernbert.total_parameters > 350_000_000);
    assert!(modernbert.disk_usage_bytes > 700_000_000);
    assert!(modernbert.is_valid);

    // 5. DeBERTa-v3-large-zeroshot-v2.0 (PairwiseNliCrossEncoder)
    let deberta = inspect_model_directory(&models_root.join("deberta-v3")).unwrap();
    assert_eq!(
        deberta.model_id,
        "MoritzLaurer/deberta-v3-large-zeroshot-v2.0"
    );
    assert_eq!(deberta.model_type, "deberta-v2");
    assert_eq!(
        deberta.detected_paradigm,
        HeadParadigm::PairwiseNliCrossEncoder
    );
    assert_eq!(deberta.max_position_embeddings, 512);
    assert!(deberta.total_parameters > 400_000_000);
    assert!(deberta.disk_usage_bytes > 800_000_000);
    assert!(deberta.is_valid);

    // 6. EuroBERT-210m (GenerativeMlmVerbalizer)
    let eurobert = inspect_model_directory(&models_root.join("eurobert")).unwrap();
    assert_eq!(eurobert.model_id, "EuroBERT/EuroBERT-210m");
    assert_eq!(eurobert.model_type, "eurobert");
    assert_eq!(
        eurobert.detected_paradigm,
        HeadParadigm::GenerativeMlmVerbalizer
    );
    assert_eq!(eurobert.max_position_embeddings, 8192);
    assert!(eurobert.total_parameters > 200_000_000);
    assert!(eurobert.disk_usage_bytes > 800_000_000);
    assert!(eurobert.is_valid);

    // 7. NeoBERT (GenerativeMlmVerbalizer)
    let neobert = inspect_model_directory(&models_root.join("neobert")).unwrap();
    assert_eq!(neobert.model_id, "chandar-lab/NeoBERT");
    assert_eq!(neobert.model_type, "neobert");
    assert_eq!(
        neobert.detected_paradigm,
        HeadParadigm::GenerativeMlmVerbalizer
    );
    assert_eq!(neobert.max_position_embeddings, 4096);
    assert!(neobert.total_parameters > 200_000_000);
    assert!(neobert.disk_usage_bytes > 900_000_000);
    assert!(neobert.is_valid);
}

#[test]
fn test_synthetic_custom_directory_and_an_unsupported_type() {
    let temp_dir = std::env::temp_dir().join(format!("lemmata_custom_dir_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp_dir);
    std::fs::create_dir_all(&temp_dir).unwrap();

    let config_json = r#"{
  "_name_or_path": "example/mmbert-base-nli",
  "architectures": ["ModernBertForSequenceClassification"],
  "model_type": "modernbert",
  "hidden_size": 768,
  "num_hidden_layers": 22,
  "num_attention_heads": 12,
  "max_position_embeddings": 8192,
  "vocab_size": 256000
}"#;
    std::fs::write(temp_dir.join("config.json"), config_json).unwrap();
    let safetensors_header = r#"{"model.embeddings.tok_embeddings.weight":{"dtype":"BF16","shape":[256000,768],"data_offsets":[0,0]},"classifier.weight":{"dtype":"BF16","shape":[2,768],"data_offsets":[0,0]}}"#;
    write_minimal_safetensors(&temp_dir.join("model.safetensors"), safetensors_header);

    let spec = inspect_model_directory(&temp_dir).unwrap();
    assert_eq!(spec.model_id, "example/mmbert-base-nli");
    assert_eq!(spec.model_type, "modernbert");
    assert_eq!(
        spec.detected_paradigm,
        HeadParadigm::PairwiseNliCrossEncoder
    );
    assert_eq!(spec.max_position_embeddings, 8192);
    assert_eq!(spec.hidden_size, 768);
    assert_eq!(spec.num_hidden_layers, 22);
    assert_eq!(spec.num_attention_heads, 12);
    assert_eq!(spec.vocab_size, 256000);
    assert_eq!(spec.total_parameters, 256_000 * 768 + 2 * 768);
    assert_eq!(spec.disk_usage_bytes, compute_dir_size_bytes(&temp_dir));
    assert!(spec.disk_usage_bytes > 0);
    assert!(spec.is_valid);

    // No loader reads a GLiClass model. Its scorer tensor made it a Laya checkpoint, so the error
    // told the user to download Laya.
    let config_json = r#"{"model_type": "GLiClass", "architectures": ["GLiClassModel"]}"#;
    std::fs::write(temp_dir.join("config.json"), config_json).unwrap();
    let safetensors_header =
        r#"{"mask_scorer.weight":{"dtype":"BF16","shape":[768,768],"data_offsets":[0,0]}}"#;
    write_minimal_safetensors(&temp_dir.join("model.safetensors"), safetensors_header);
    let err = detect_checkpoint_family(&temp_dir).unwrap_err().to_string();
    assert!(err.contains("Unsupported model_type 'GLiClass'"), "{err}");

    let _ = std::fs::remove_dir_all(&temp_dir);
}

// Laya's Hub repo ships a stub root config.json; the encoder's fields live in encoder/config.json.
#[test]
fn test_stub_root_config_falls_back_to_encoder_config() {
    let temp_dir = std::env::temp_dir().join(format!("lemmata_stub_root_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp_dir);
    std::fs::create_dir_all(temp_dir.join("encoder")).unwrap();
    std::fs::write(
        temp_dir.join("config.json"),
        r#"{"model_type": "laya", "architectures": ["LayaTypedDecisions"]}"#,
    )
    .unwrap();
    std::fs::write(
        temp_dir.join("encoder/config.json"),
        r#"{"model_type": "modernbert", "hidden_size": 1024, "num_hidden_layers": 28,
            "num_attention_heads": 16, "max_position_embeddings": 8192, "vocab_size": 50368}"#,
    )
    .unwrap();

    let spec = inspect_model_directory(&temp_dir).unwrap();
    assert_eq!(spec.model_type, "laya");
    assert_eq!(spec.detected_paradigm, HeadParadigm::JointSinglePass);
    assert_eq!(spec.max_position_embeddings, 8192);
    assert_eq!(spec.hidden_size, 1024);
    assert_eq!(spec.num_hidden_layers, 28);
    assert_eq!(spec.vocab_size, 50368);

    let _ = std::fs::remove_dir_all(&temp_dir);
}
