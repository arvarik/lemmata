use std::path::Path;

use lemmata::datasource::{DataSource, FileSource};
use lemmata::engine::classifier::{ClassifierConfig, LayaClassifier};
use lemmata::engine::model_calibration::{
    MODEL_CALIBRATION_FILENAME, apply_persisted_calibration, calibrate_and_persist_checkpoints,
    calibration_path_for, load_checkpoint_calibration_from, save_checkpoint_calibration_at,
};
use lemmata::load_questions_from_file;
use lemmata::model::Checkpoint;

#[test]
fn test_calibration_path_for_heterogeneous_checkpoints() {
    assert_eq!(
        calibration_path_for(Checkpoint::DebertaV3ZeroShot),
        Path::new("models/deberta-v3/lemmata_calibration.json")
    );
    assert_eq!(
        calibration_path_for(Checkpoint::ModernBertZeroShot),
        Path::new("models/modernbert-zeroshot/lemmata_calibration.json")
    );
    assert_eq!(
        calibration_path_for(Checkpoint::EuroBert),
        Path::new("models/eurobert/lemmata_calibration.json")
    );
    assert_eq!(
        calibration_path_for(Checkpoint::NeoBert),
        Path::new("models/neobert/lemmata_calibration.json")
    );
}

#[test]
fn test_calibrate_and_persist_checkpoints_e2e() {
    let items = FileSource::new(Path::new("data/system1_golden_benchmark.jsonl"))
        .read_items()
        .expect("Failed to read golden benchmark items");
    let questions = load_questions_from_file(Path::new("schema/system1_benchmark_questions.json"))
        .expect("Failed to load benchmark questions");

    let checkpoints = [
        Checkpoint::DebertaV3ZeroShot,
        Checkpoint::ModernBertZeroShot,
        Checkpoint::EuroBert,
        Checkpoint::NeoBert,
    ];

    let temp_dir =
        std::env::temp_dir().join(format!("lemmata_model_cal_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp_dir);

    let reports =
        // The 24-row benchmark is below the default sample minimum, so opt in to fitting it.
        calibrate_and_persist_checkpoints(&checkpoints, &items, &questions, 2, Some(&temp_dir))
            .expect("calibrate_and_persist_checkpoints failed");

    assert_eq!(reports.len(), 4);

    for ckpt in checkpoints {
        let report = reports
            .get(ckpt.repo_id())
            .unwrap_or_else(|| panic!("Missing calibration report for {}", ckpt.repo_id()));

        let (raw_ece, cal_ece) = (report.average_raw_ece, report.average_calibrated_ece);
        assert!(
            cal_ece.unwrap() <= raw_ece.unwrap() + 1e-9,
            "Expected non-increasing average ECE for {}: raw={raw_ece:?}, cal={cal_ece:?}",
            ckpt.repo_id(),
        );

        for bucket in &report.buckets {
            let (raw_ece, cal_ece) = (bucket.raw_ece, bucket.calibrated_ece);
            assert!(
                cal_ece.unwrap_or(0.0) <= raw_ece.unwrap_or(0.0) + 1e-9,
                "Expected non-increasing bucket ECE for {} [{}]: raw={raw_ece:?}, cal={cal_ece:?}",
                ckpt.repo_id(),
                bucket.bucket,
            );
            assert!(
                bucket.calibrated_nll <= bucket.raw_nll + 1e-9,
                "Expected non-increasing bucket NLL for {} [{}]: raw={:.4}, cal={:.4}",
                ckpt.repo_id(),
                bucket.bucket,
                bucket.raw_nll,
                bucket.calibrated_nll
            );
        }

        let ckpt_dir = temp_dir.join(ckpt.short_name());
        let expected_file = ckpt_dir.join(MODEL_CALIBRATION_FILENAME);
        assert!(
            expected_file.exists(),
            "Expected persisted calibration file at {}",
            expected_file.display()
        );

        let mut loaded = load_checkpoint_calibration_from(&ckpt_dir)
            .expect("Failed to roundtrip load persisted calibration");
        assert_eq!(loaded.checkpoint, ckpt.repo_id());

        // Also verify cost_weights and temperature propagation through save/load/apply
        loaded.temperature = 1.15;
        loaded.cost_weights.insert("security".to_string(), 3.0);
        let saved_path = save_checkpoint_calibration_at(&ckpt_dir, &loaded)
            .expect("save_checkpoint_calibration_at failed");
        assert_eq!(saved_path, expected_file);

        let reloaded = load_checkpoint_calibration_from(&ckpt_dir)
            .expect("Failed to reload updated calibration");

        let mut config = ClassifierConfig::with_checkpoint(ckpt);
        apply_persisted_calibration(&mut config, &reloaded);

        assert!((config.temperature - 1.15).abs() < 1e-9);
        assert_eq!(config.cost_weights.get("security"), Some(&3.0));
        for (bucket_key, &temp_val) in &reloaded.temperature_by_options {
            assert_eq!(
                config.temperature_by_options.get(bucket_key).copied(),
                Some(temp_val)
            );
        }

        // Verify calibrated classifier runs end-to-end
        let classifier = LayaClassifier::new(config);
        let decision = classifier
            .classify(&items[0].state, &questions)
            .expect("Classification with persisted calibration failed");
        assert_eq!(decision.answers.len(), questions.len());
    }

    let _ = std::fs::remove_dir_all(&temp_dir);
}

/// `calibrate --adaptive` of v0.1 added a Q-ATS profile to its file, and nothing applies it now. The
/// file must still give its temperatures, and the user must read why the confidences changed.
#[test]
fn a_v0_1_file_with_a_qats_profile_loads_and_says_that_the_profile_is_ignored() {
    let dir = std::env::temp_dir().join(format!("lemmata_old_qats_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let model = dir.join("models/deberta-v3");
    std::fs::create_dir_all(&model).unwrap();
    let old = r#"{
        "checkpoint": "MoritzLaurer/deberta-v3-large-zeroshot-v2.0",
        "temperature": 1.0,
        "temperature_by_options": {"choice:2": 3.5},
        "loss_function": "nll",
        "metadata": {"dataset": "val", "samples_evaluated": 72, "raw_mean_ece": 0.09,
            "calibrated_mean_ece": 0.05, "improvement_pct": 44.4, "calibrated_at": "2026-08-01T00:00:00Z"},
        "qats": {"enabled": true, "gamma": 0.3, "mean_distance": 0.617, "std_distance": 0.222,
            "class_centroids": {"department:billing": [0.09, 0.02, 0.02]}}
    }"#;
    std::fs::write(dir.join("old.json"), old).unwrap();

    let classify = |config: &str| {
        let args = "--backend mock classify --text refund --labels billing,technical --format json -c deberta-v3";
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_lemmata"))
            .current_dir(&dir)
            .args(args.split(' ').chain(config.split_whitespace()))
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{stderr}");
        let json: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        let answer = &json[0][1]["answers"]["classification"];
        (answer["confidence"].as_f64().unwrap(), stderr)
    };
    let (without, _) = classify("");
    let exported = classify("--config old.json");
    std::fs::write(model.join(MODEL_CALIBRATION_FILENAME), old).unwrap();
    let persisted = classify("");

    for (file, (confidence, stderr)) in [
        ("old.json", exported),
        (MODEL_CALIBRATION_FILENAME, persisted),
    ] {
        assert!(confidence < without, "{file}: its temperature must apply");
        let notes: Vec<&str> = stderr.lines().filter(|l| l.contains("Q-ATS")).collect();
        assert!(
            notes.len() == 1 && notes[0].contains(file) && notes[0].contains("lemmata calibrate"),
            "{file}: {stderr}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
