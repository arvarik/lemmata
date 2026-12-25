use anyhow::{Context, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::datasource::DataItem;
use crate::engine::cache::replace_file;
use crate::engine::calibrate::{CalibratedAgentConfig, CalibrationReport, CalibrationTuner};
use crate::engine::classifier::ClassifierConfig;
use crate::model::{Checkpoint, ModelSpec, Question, home, sha256_file};
use crate::ui::clean;

/// Canonical filename for per-checkpoint persisted calibration profiles.
pub const MODEL_CALIBRATION_FILENAME: &str = "lemmata_calibration.json";

/// Return the default local calibration file path `<ckpt.local_dir()>/lemmata_calibration.json`.
pub fn calibration_path_for(ckpt: Checkpoint) -> PathBuf {
    ckpt.local_dir().join(MODEL_CALIBRATION_FILENAME)
}

/// Persist a calibrated configuration of a stock checkpoint (see [`save_model_calibration`]).
pub fn save_checkpoint_calibration(
    ckpt: Checkpoint,
    cfg: &CalibratedAgentConfig,
) -> Result<PathBuf> {
    save_model_calibration(&ckpt.into(), cfg)
}

/// Persist the calibration of `spec` beside the model. When its directory is read-only, or in the
/// Hugging Face cache, the profile goes to the user's own calibration store, for this model only.
/// Returns the file.
pub fn save_model_calibration(spec: &ModelSpec, cfg: &CalibratedAgentConfig) -> Result<PathBuf> {
    save_with_store(calibration_store().as_deref(), spec, cfg)
}

/// The calibration of `spec`: the user's own from the calibration store, else the one beside the
/// model.
pub fn load_model_calibration(spec: &ModelSpec) -> Option<CalibratedAgentConfig> {
    load_with_store(calibration_store().as_deref(), spec)
}

/// `$XDG_CONFIG_HOME/lemmata/calibrations`, else `~/.config/lemmata/calibrations`.
fn calibration_store() -> Option<PathBuf> {
    let dir = |name: &str| {
        std::env::var_os(name)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    let config = dir("XDG_CONFIG_HOME").or_else(|| Some(dir("HOME")?.join(".config")))?;
    Some(config.join("lemmata").join("calibrations"))
}

fn save_with_store(
    store: Option<&Path>,
    spec: &ModelSpec,
    cfg: &CalibratedAgentConfig,
) -> Result<PathBuf> {
    let dir = spec.active_config_dir();
    // Looked up first: a new profile beside the model can change its manifest and fingerprint.
    let older = store.map_or(Ok(None), |store| stored_profile(store, spec))?;
    let why = if home::in_hf_cache(&dir) {
        "is in the Hugging Face cache, which other projects share"
    } else {
        match save_checkpoint_calibration_at(&dir, cfg) {
            Ok(path) => {
                // It would win over the new one.
                if let Some(older) = older {
                    std::fs::remove_file(&older)
                        .with_context(|| format!("Failed to delete {}", older.display()))?;
                }
                return Ok(path);
            }
            Err(e) if is_read_only(&e) => "is read-only",
            Err(e) => return Err(e),
        }
    };
    let dir = dir.display();
    let store = store.with_context(|| {
        format!("{dir} {why}, and without HOME or XDG_CONFIG_HOME there is no other place for its calibration. Save it with --export-config")
    })?;
    std::fs::create_dir_all(store)
        .with_context(|| format!("Failed to create {}", store.display()))?;
    let path = store.join(store_name(spec)?);
    replace_text(&path, &serde_json::to_string_pretty(cfg)?)?;
    crate::ui::warn(&format!(
        "{dir} {why}, so the profile is in your calibration store, for this model only"
    ));
    Ok(path)
}

fn load_with_store(store: Option<&Path>, spec: &ModelSpec) -> Option<CalibratedAgentConfig> {
    let stored = store.and_then(|store| stored_profile(store, spec).ok().flatten());
    load_checkpoint_calibration_from(&stored.unwrap_or_else(|| spec.active_config_dir()))
}

/// The file of `spec` in the store, when it has one.
fn stored_profile(store: &Path, spec: &ModelSpec) -> Result<Option<PathBuf>> {
    let names: Vec<String> = std::fs::read_dir(store)
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    if names.is_empty() {
        return Ok(None);
    }
    // ponytail: a model with a profile here has its weights read once more at each load, 1 to 4
    // seconds. Keep the digest in the process if one command ever loads a model many times.
    let shape = shape_id(spec)?;
    if !names.iter().any(|name| name.starts_with(&shape)) {
        return Ok(None);
    }
    let name = store_name(spec)?;
    Ok(names.contains(&name).then(|| store.join(name)))
}

/// The model's fingerprint, as a file name. Of the base weights it covers only the header.
fn shape_id(spec: &ModelSpec) -> Result<String> {
    Ok(spec.shape_fingerprint()?.replace(':', "-"))
}

/// The name of the file of `spec` in the store. Two models of one shape have one fingerprint, so
/// the name also has a digest of all their weights: a profile must never reach another model.
fn store_name(spec: &ModelSpec) -> Result<String> {
    let mut digests = String::new();
    let base = spec.base_weights_dir();
    for dir in [Some(&base), spec.adapter_dir.as_ref()]
        .into_iter()
        .flatten()
    {
        let mut weights: Vec<PathBuf> = std::fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|e| e == "safetensors"))
            .collect();
        weights.sort();
        for file in weights {
            digests += &sha256_file(&file)?;
        }
    }
    let weights = crate::engine::sha256_hex(digests.as_bytes());
    Ok(format!("{}-{weights}.json", shape_id(spec)?))
}

/// Whether a write failed because the directory does not take writes.
fn is_read_only(error: &anyhow::Error) -> bool {
    use std::io::ErrorKind::{PermissionDenied, ReadOnlyFilesystem};
    error
        .chain()
        .filter_map(|cause| cause.downcast_ref::<std::io::Error>())
        .any(|cause| matches!(cause.kind(), PermissionDenied | ReadOnlyFilesystem))
}

/// Replace `path` with a new file. Writing into the old one would also change the file of another
/// directory that is linked to it.
fn replace_text(path: &Path, text: &str) -> Result<()> {
    replace_file(path, |out| Ok(out.write_all(text.as_bytes())?))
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
        crate::ui::warn(&format!(
            "{} was a directory, a v0.1.5 bug. Moved it to {}",
            path.display(),
            aside.display()
        ));
    }
    let payload = serde_json::to_string_pretty(cfg)
        .context("Failed to serialize CalibratedAgentConfig to JSON")?;
    replace_text(&path, &payload)?;
    if record_calibration_sha256(dir)? {
        crate::ui::warn(&format!(
            "Replaced the profile that training fitted, and its SHA-256 in {}",
            dir.join("training_manifest.json").display()
        ));
    }
    Ok(path)
}

/// When training calibrated the model, `training_manifest.json` holds the profile's SHA-256, and
/// every command that scores with the model checks it. Record the profile that is in `dir` now.
/// Returns whether the manifest changed.
pub(crate) fn record_calibration_sha256(dir: &Path) -> Result<bool> {
    let path = dir.join("training_manifest.json");
    let profile = dir.join(MODEL_CALIBRATION_FILENAME);
    let Ok(text) = std::fs::read_to_string(&path) else {
        return Ok(false);
    };
    if !profile.is_file() {
        return Ok(false);
    }
    let actual = crate::engine::file_sha256_hex(&profile)?;
    let manifest: serde_json::Value = serde_json::from_str(&text)
        .with_context(|| format!("Malformed training manifest in {}", path.display()))?;
    let Some(recorded) = manifest
        .pointer("/artifacts/calibration_sha256")
        .and_then(serde_json::Value::as_str)
        .filter(|sha| !sha.is_empty() && *sha != actual)
    else {
        return Ok(false);
    };
    // Every other byte stays: the fingerprint that probes record covers them.
    replace_text(&path, &text.replace(recorded, &actual))?;
    Ok(true)
}

/// The persisted calibration of a stock checkpoint, if any (see [`load_model_calibration`]).
pub fn load_checkpoint_calibration(ckpt: Checkpoint) -> Option<CalibratedAgentConfig> {
    load_model_calibration(&ckpt.into())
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
            crate::ui::warn(&format!(
                "{} is not a calibration profile ({}), so the model runs without it. Fit it again with `lemmata calibrate --persist-to-model`.",
                path.display(),
                clean(&e.to_string())
            ))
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
        crate::ui::warn(&format!(
            "{} holds a Q-ATS profile, which lemmata no longer applies (`calibrate --adaptive` was removed). Its temperatures and cost weights still apply. Fit it again with `lemmata calibrate`.",
            path.display()
        ));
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
        match base_dir {
            Some(base) => save_checkpoint_calibration_at(&base.join(ckpt.short_name()), &cfg)?,
            None => save_checkpoint_calibration(ckpt, &cfg)?,
        };
        reports.insert(ckpt.repo_id().to_string(), report);
    }
    Ok(reports)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    /// A model with one byte of weights, so every model has the same header and fingerprint.
    fn model(dir: PathBuf, weight: u8) -> ModelSpec {
        let header = br#"{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.push(weight);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
        ModelSpec {
            family: Checkpoint::English,
            model_dir: Some(dir),
            adapter_dir: None,
            remote: None,
        }
    }

    fn profile(temperature: f64) -> CalibratedAgentConfig {
        let metadata = serde_json::json!({"dataset": "d", "samples_evaluated": 1,
            "raw_mean_ece": 0.1, "calibrated_mean_ece": 0.1, "improvement_pct": 0.0,
            "calibrated_at": ""});
        serde_json::from_value(
            serde_json::json!({"checkpoint": "c", "temperature": temperature,
            "temperature_by_options": {}, "loss_function": "nll", "metadata": metadata}),
        )
        .unwrap()
    }

    #[test]
    fn a_profile_that_the_model_directory_refuses_stays_with_its_model() {
        let root = std::env::temp_dir().join(format!("lemmata_store_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let store = root.join("config/calibrations");
        let save = |spec: &ModelSpec, t: f64| save_with_store(Some(&store), spec, &profile(t));
        let load = |spec: &ModelSpec| load_with_store(Some(&store), spec).map(|c| c.temperature);

        // The Hugging Face cache takes writes, and must not get any.
        let snapshot = root.join("models--acme--enc/snapshots/0");
        let cached = model(snapshot.clone(), 9);
        assert!(save(&cached, 9.0).unwrap().starts_with(&store));
        assert_eq!(std::fs::read_dir(&snapshot).unwrap().count(), 1);
        assert_eq!(load(&cached), Some(9.0));

        let (a, b) = (model(root.join("a"), 1), model(root.join("b"), 2));
        let fingerprint = |spec: &ModelSpec| spec.portable_fingerprint().unwrap();
        assert_eq!(fingerprint(&a), fingerprint(&b));
        let lock = |mode| {
            std::fs::set_permissions(root.join("a"), PermissionsExt::from_mode(mode)).unwrap()
        };
        lock(0o555);
        if std::fs::write(root.join("a/probe"), "").is_ok() {
            eprintln!("skipping: this user can write into a read-only directory");
            return;
        }
        assert!(save(&a, 2.0).unwrap().starts_with(&store));
        assert_eq!((load(&a), load(&b)), (Some(2.0), None));
        // Other weights in the same place are another model.
        model(root.join("a"), 3);
        assert_eq!(load(&a), None);
        model(root.join("a"), 1);
        assert_eq!(load(&a), Some(2.0));
        let err = save_with_store(None, &a, &profile(2.0)).unwrap_err();
        assert!(err.to_string().contains("read-only"), "{err:#}");

        // A profile beside the model replaces the one in the store.
        lock(0o755);
        let beside = root.join("a").join(MODEL_CALIBRATION_FILENAME);
        assert_eq!(save(&a, 3.0).unwrap(), beside);
        assert_eq!(load(&a), Some(3.0));
        assert_eq!(std::fs::read_dir(&store).unwrap().count(), 1);
        let _ = std::fs::remove_dir_all(&root);
    }
}
