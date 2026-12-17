//! `--max-len`, else a fine-tuned model's trained length, else the default sets how many tokens a
//! window reads. Needs the EuroBERT weights in `models/eurobert`, and skips without them.

#![cfg(unix)]

use std::path::{Path, PathBuf};

use lemmata::model::native::{self, Backend, ScoreRequest, set_backend, set_max_len};
use lemmata::model::{Checkpoint, ChunkStrategy, Question};

/// `--max-len` is process-wide, so the tests here take turns.
static MAX_LEN_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Tokens the model read for one truncated question. One forward pass per label length, each as
/// long as the window allows, so this is proportional to the window length.
fn tokens_read(dir: &Path, state: &str) -> f64 {
    tokens_read_with(Checkpoint::EuroBert, dir, state).unwrap()
}

fn tokens_read_with(family: Checkpoint, dir: &Path, state: &str) -> anyhow::Result<f64> {
    let options = vec!["billing".to_string(), "technical".to_string()];
    let q = Question::new_choice("Which department?", options.clone());
    let model = native::shared_with_adapter(family, dir, None)?;
    let scored = model.score(&ScoreRequest {
        state,
        question: &q,
        question_id: None,
        options: &options,
        strategy: ChunkStrategy::TruncatePrefix,
        hypothesis_template: None,
        multi_label: false,
    })?;
    Ok(scored.input_tokens as f64)
}

/// A copy of `models/eurobert` made of links, plus `manifest` as its training manifest. Models are
/// cached by directory, so each length needs its own copy.
fn linked_copy(name: &str, manifest: Option<&str>) -> PathBuf {
    linked_copy_of("models/eurobert", name, manifest)
}

fn linked_copy_of(src: &str, name: &str, manifest: Option<&str>) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("lemmata-max-len-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for entry in std::fs::read_dir(src).unwrap() {
        let path = entry.unwrap().path().canonicalize().unwrap();
        std::os::unix::fs::symlink(&path, dir.join(path.file_name().unwrap())).unwrap();
    }
    if let Some(m) = manifest {
        std::fs::write(dir.join("training_manifest.json"), m).unwrap();
    }
    dir
}

#[test]
fn the_window_length_is_max_len_then_the_trained_length_then_the_default() {
    if !Path::new("models/eurobert/model.safetensors").exists() {
        eprintln!("skipping: models/eurobert is not installed");
        return;
    }
    let _turn = MAX_LEN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    set_backend(Backend::Native);
    let state = "The invoice was charged twice and the refund has not arrived yet. ".repeat(700);

    let default = tokens_read(Path::new("models/eurobert"), &state); // 2048 per pass
    let trained = tokens_read(
        &linked_copy(
            "trained",
            Some(
                r#"{"manifest_version": "1", "run_id": "t", "status": "completed", "base_model": {"max_len": 1024}}"#,
            ),
        ),
        &state,
    );
    set_max_len(Some(4096));
    let asked = tokens_read(&linked_copy("asked", None), &state);
    set_max_len(None);

    assert!(
        (default / trained - 2.0).abs() < 0.02,
        "{default} vs {trained}"
    );
    assert!((asked / default - 2.0).abs() < 0.02, "{asked} vs {default}");
}

#[test]
fn deberta_reads_at_most_its_position_table() {
    if !Path::new("models/deberta-v3/model.safetensors").exists() {
        eprintln!("skipping: models/deberta-v3 is not installed");
        return;
    }
    let _turn = MAX_LEN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    set_backend(Backend::Native);
    let state = "The invoice was charged twice and the refund has not arrived yet. ".repeat(200);
    let dir = Path::new("models/deberta-v3");
    let default = tokens_read_with(Checkpoint::DebertaV3ZeroShot, dir, &state).unwrap();
    // More than the 512 positions candle's DeBERTa holds: clamped with a warning, not a crash.
    set_max_len(Some(1024));
    let copy = linked_copy_of("models/deberta-v3", "deberta", None);
    let asked = tokens_read_with(Checkpoint::DebertaV3ZeroShot, &copy, &state);
    set_max_len(None);
    assert_eq!(asked.unwrap(), default);
}
