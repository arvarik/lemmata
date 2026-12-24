use anyhow::{Context, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::datasource::DataItem;
use crate::engine::calibrate::{CalibratedAgentConfig, CalibrationReport, CalibrationTuner};
use crate::engine::classifier::ClassifierConfig;
use crate::model::{Checkpoint, Question};

/// Canonical filename for per-checkpoint persisted calibration profiles.
pub const MODEL_CALIBRATION_FILENAME: &str = "lemmata_calibration.json";

/// Return the default local calibration file path `<ckpt.local_dir()>/lemmata_calibration.json`.
pub fn calibration_path_for(ckpt: Checkpoint) -> PathBuf {
    ckpt.local_dir().join(MODEL_CALIBRATION_FILENAME)
}

/// Persist a calibrated configuration to the checkpoint's default local directory.
pub fn save_checkpoint_calibration(
    ckpt: Checkpoint,
    cfg: &CalibratedAgentConfig,
) -> Result<PathBuf> {
    save_checkpoint_calibration_at(&ckpt.local_dir(), cfg)
}

/// Persist a calibrated configuration into `<dir>/lemmata_calibration.json`.
pub fn save_checkpoint_calibration_at(dir: &Path, cfg: &CalibratedAgentConfig) -> Result<PathBuf> {
    std::fs::create_dir_all(dir)
        .with_context(|| format!("Failed to create calibration directory: {}", dir.display()))?;
    let path = dir.join(MODEL_CALIBRATION_FILENAME);
    if path.is_dir() {
        // v0.1.5 made this path a directory with the profile inside.
        let aside = dir.join(format!("{MODEL_CALIBRATION_FILENAME}.v0.1.5"));
        std::fs::rename(&path, &aside).with_context(|| {
            format!(
                "{} is a directory, and it cannot be moved to {}. Move it, then calibrate again",
                path.display(),
                aside.display()
            )
        })?;
        eprintln!(
            "⚠️  {} was a directory, a v0.1.5 bug. Moved it to {}",
            path.display(),
            aside.display()
        );
    }
    let payload = serde_json::to_string_pretty(cfg)
        .context("Failed to serialize CalibratedAgentConfig to JSON")?;
    std::fs::write(&path, payload)
        .with_context(|| format!("Failed to write calibration file: {}", path.display()))?;
    record_calibration_sha256(dir, &path)?;
    Ok(path)
}

/// When training calibrated the model, `training_manifest.json` holds the profile's SHA-256, and
/// every command that scores with the model checks it. Record the profile that replaced it.
fn record_calibration_sha256(dir: &Path, profile: &Path) -> Result<()> {
    let path = dir.join("training_manifest.json");
    let Ok(text) = std::fs::read_to_string(&path) else {
        return Ok(());
    };
    let manifest: serde_json::Value = serde_json::from_str(&text)
        .with_context(|| format!("Malformed training manifest in {}", path.display()))?;
    let Some(recorded) = manifest
        .pointer("/artifacts/calibration_sha256")
        .and_then(serde_json::Value::as_str)
        .filter(|sha| !sha.is_empty())
    else {
        return Ok(());
    };
    // Every other byte stays: the fingerprint that probes record covers them.
    let text = text.replace(recorded, &crate::engine::file_sha256_hex(profile)?);
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, text)
        .and_then(|()| std::fs::rename(&tmp, &path))
        .with_context(|| format!("Failed to write {}", path.display()))?;
    eprintln!(
        "⚠️  Replaced the profile that training fitted, and its SHA-256 in {}",
        path.display()
    );
    Ok(())
}

/// Load a persisted calibration configuration from the checkpoint's default local directory, if present.
pub fn load_checkpoint_calibration(ckpt: Checkpoint) -> Option<CalibratedAgentConfig> {
    load_checkpoint_calibration_from(&ckpt.local_dir())
}

/// Load a persisted calibration configuration from `<dir>/lemmata_calibration.json` (or directly if `dir` is a JSON file).
pub fn load_checkpoint_calibration_from(dir: &Path) -> Option<CalibratedAgentConfig> {
    let mut path = if dir.is_file() {
        dir.to_path_buf()
    } else {
        dir.join(MODEL_CALIBRATION_FILENAME)
    };
    if path.is_dir() {
        // v0.1.5 saved an adapter's profile one directory too deep.
        path.push(MODEL_CALIBRATION_FILENAME);
    }
    let content = std::fs::read_to_string(&path).ok()?;
    serde_json::from_str(&content)
        .and_then(|profile| {
            warn_qats_ignored(&path, &profile);
            serde_json::from_value(profile)
        })
        .inspect_err(|e| {
            eprintln!(
                "⚠️  {} is not a calibration profile ({e}), so the model runs without it. Fit it again with `lemmata calibrate --persist-to-model`.",
                path.display()
            )
        })
        .ok()
}

/// `calibrate --adaptive` of v0.1 saved a Q-ATS profile with the temperatures. Nothing applies it
/// now, so the confidences differ from v0.1. Says so once per file.
pub fn warn_qats_ignored(path: &Path, config: &serde_json::Value) {
    static WARNED: Mutex<BTreeSet<PathBuf>> = Mutex::new(BTreeSet::new());
    let has_qats = ["qats", "qats_profile"]
        .iter()
        .any(|key| config.get(key).is_some_and(|q| !q.is_null()));
    if has_qats && WARNED.lock().is_ok_and(|mut w| w.insert(path.into())) {
        eprintln!(
            "⚠️  {} holds a Q-ATS profile, which lemmata no longer applies (`calibrate --adaptive` was removed). Its temperatures and cost weights still apply. Fit it again with `lemmata calibrate`.",
            path.display()
        );
    }
}

/// Apply a persisted `CalibratedAgentConfig` onto a `ClassifierConfig`.
pub fn apply_persisted_calibration(config: &mut ClassifierConfig, cal: &CalibratedAgentConfig) {
    config.temperature = cal.temperature;
    config.temperature_by_options.extend(
        cal.temperature_by_options
            .iter()
            .map(|(k, &v)| (k.clone(), v)),
    );
    config
        .cost_weights
        .extend(cal.cost_weights.iter().map(|(k, &v)| (k.clone(), v)));
}

/// Fit post-hoc temperature scaling for each checkpoint and persist `lemmata_calibration.json`.
pub fn calibrate_and_persist_checkpoints(
    checkpoints: &[Checkpoint],
    items: &[DataItem],
    questions: &BTreeMap<String, Question>,
    min_bucket_samples: usize,
    base_dir: Option<&Path>,
) -> Result<BTreeMap<String, CalibrationReport>> {
    let mut reports = BTreeMap::new();
    for &ckpt in checkpoints {
        let (report, cfg) = CalibrationTuner::new(ckpt)
            .with_min_bucket_samples(min_bucket_samples)
            .fit(items, questions, "golden_benchmark")?;
        let target_dir = match base_dir {
            Some(base) => base.join(ckpt.short_name()),
            None => ckpt.local_dir(),
        };
        save_checkpoint_calibration_at(&target_dir, &cfg)?;
        reports.insert(ckpt.repo_id().to_string(), report);
    }
    Ok(reports)
}
