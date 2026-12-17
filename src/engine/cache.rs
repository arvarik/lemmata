//! Exact decision cache, saved on disk between runs.
//!
//! A decision is reused only for the same input text, the same questions, and the same model
//! fingerprint, so a cache hit returns the decision that the model would return.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use crate::datasource::DataItem;
use crate::engine::attest::to_hex;
use crate::engine::classifier::LayaClassifier;
use crate::model::{Checkpoint, DecisionResult, Question};

/// Lookups and insertions in one run.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub insertions: u64,
}

impl CacheStats {
    pub fn total_lookups(&self) -> u64 {
        self.hits + self.misses
    }

    pub fn hit_rate(&self) -> f64 {
        match self.total_lookups() {
            0 => 0.0,
            total => self.hits as f64 / total as f64,
        }
    }
}

/// Decisions for one model fingerprint, keyed by the exact input text and questions.
pub struct DecisionCache {
    path: Option<PathBuf>,
    entries: HashMap<String, DecisionResult>,
    dirty: bool,
    stats: CacheStats,
}

impl DecisionCache {
    /// A cache that lives only in memory, for one run.
    pub fn in_memory() -> Self {
        Self {
            path: None,
            entries: HashMap::new(),
            dirty: false,
            stats: CacheStats::default(),
        }
    }

    /// Open the saved cache for `classifier`. A missing file gives an empty cache.
    pub fn open(classifier: &LayaClassifier) -> Result<Self> {
        let path = cache_dir().join(format!("{}.json", fingerprint(classifier)?));
        let entries = match std::fs::read(&path) {
            Ok(bytes) => serde_json::from_slice(&bytes).with_context(|| {
                format!(
                    "Corrupt cache file {}. Run `lemmata cache clear`.",
                    path.display()
                )
            })?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => HashMap::new(),
            Err(e) => return Err(e).with_context(|| format!("Failed to read {}", path.display())),
        };
        Ok(Self {
            path: Some(path),
            entries,
            dirty: false,
            stats: CacheStats::default(),
        })
    }

    /// The key for `text` under the questions with hash `schema_hash`. The text is not normalized:
    /// the models are case-sensitive, so "REFUND" and "refund" can get different decisions.
    pub fn key(text: &str, schema_hash: &str) -> String {
        to_hex(&Sha256::digest(format!("{schema_hash}\n{text}").as_bytes()))
    }

    /// The text a decision about `item` is cached under: its state text, then its evidence units
    /// when it has any, because the decision's evidence names their turns.
    pub fn item_text(item: &DataItem) -> String {
        let text = item.state_text();
        if item.evidence_units.is_empty() {
            return text.into_owned();
        }
        let units = serde_json::to_string(&item.evidence_units).unwrap_or_default();
        format!("{text}\0{units}")
    }

    pub fn lookup(&mut self, text: &str, schema_hash: &str) -> Option<DecisionResult> {
        match self.entries.get(&Self::key(text, schema_hash)) {
            Some(result) => {
                self.stats.hits += 1;
                let mut result = result.clone();
                // A hit runs no model.
                result.latency_ms = 0.0;
                Some(result)
            }
            None => {
                self.stats.misses += 1;
                None
            }
        }
    }

    pub fn insert(&mut self, text: &str, schema_hash: &str, result: &DecisionResult) {
        self.entries
            .insert(Self::key(text, schema_hash), result.clone());
        self.stats.insertions += 1;
        self.dirty = true;
    }

    /// Write new decisions to disk. A temporary file and a rename keep the old file intact if
    /// the write fails.
    pub fn save(&self) -> Result<()> {
        let Some(path) = self.path.as_ref().filter(|_| self.dirty) else {
            return Ok(());
        };
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec(&self.entries)?)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn stats(&self) -> &CacheStats {
        &self.stats
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// `$LEMMATA_CACHE_DIR`, else `$XDG_CACHE_HOME/lemmata`, else `~/.cache/lemmata`.
pub fn cache_dir() -> PathBuf {
    let var = |name: &str| {
        std::env::var_os(name)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    var("LEMMATA_CACHE_DIR")
        .or_else(|| var("XDG_CACHE_HOME").map(|d| d.join("lemmata")))
        .or_else(|| var("HOME").map(|d| d.join(".cache").join("lemmata")))
        .unwrap_or_else(|| PathBuf::from(".lemmata-cache"))
}

/// Changes whenever cached decisions change shape, so no cache serves an older one: 2 added
/// `evidence`.
const CACHE_FORMAT: u32 = 2;

/// A SHA-256 over everything that changes a decision: the lemmata version and cache format, the
/// backend, the device, the model settings (saved calibration included), the probe, the base
/// Safetensors header fingerprint, any active PEFT adapter config + weights SHA-256, and any
/// `--trajectory-format` / `--preprocessor` (the latter can change evidence units alone).
pub fn fingerprint(classifier: &LayaClassifier) -> Result<String> {
    use crate::model::{native, safetensors_header_sha256, sha256_file};
    let cfg = classifier.config();
    let mut h = Sha256::new();
    h.update(format!(
        "{}|format={CACHE_FORMAT}",
        env!("CARGO_PKG_VERSION")
    ));
    if let Some(record) = crate::datasource::trajectory::item_transform().record() {
        h.update(serde_json::to_vec(&record)?);
    }
    // CPU, Metal, and CUDA kernels round differently, so each device keeps its own entries.
    h.update(format!(
        "{:?}|device={}|max_len={:?}",
        native::backend(),
        native::device_label(),
        native::max_len_override()
    ));
    h.update(serde_json::to_vec(cfg)?);
    // A pool's decisions change with any member's settings or calibration, and with its weights.
    if let Some(ensemble) = &cfg.ensemble {
        for (member, w) in ensemble.member_classifiers().iter().zip(ensemble.weights()) {
            h.update(format!("|member:{}|w={w}", fingerprint(member)?));
        }
    }
    if let Some(probe) = &cfg.probe {
        h.update(serde_json::to_vec(probe.as_ref())?);
    }
    let checkpoints = match cfg.checkpoint {
        Checkpoint::AutoRoute => Checkpoint::downloadable_checkpoints().to_vec(),
        c => vec![c],
    };
    for ckpt in checkpoints {
        if ckpt == Checkpoint::AutoRoute {
            continue;
        }
        let file = match &cfg.local_weights_path {
            Some(path) if ckpt == cfg.checkpoint => path.clone(),
            _ => ckpt.local_dir().join("model.safetensors"),
        };
        if let Ok(hdr_sha) = safetensors_header_sha256(&file) {
            h.update(format!("{}|hdr={hdr_sha}", file.display()));
        } else if let Ok(meta) = std::fs::metadata(&file) {
            h.update(format!(
                "{}|{}|{:?}",
                file.display(),
                meta.len(),
                meta.modified().ok()
            ));
        }
        if let Some(parent) = file.parent() {
            hash_run_files(&mut h, parent);
            let cal_file =
                parent.join(crate::engine::model_calibration::MODEL_CALIBRATION_FILENAME);
            if let Ok(cal_bytes) = std::fs::read(&cal_file) {
                h.update(&cal_bytes);
            }
        }
    }
    if let Some(adir) = &cfg.adapter_path {
        if let Ok(cfg_bytes) = std::fs::read(adir.join("adapter_config.json")) {
            h.update(b"|adapter_cfg:");
            h.update(&cfg_bytes);
        }
        if let Ok(st_sha) = sha256_file(&adir.join("adapter_model.safetensors")) {
            h.update(format!("|adapter_st:{st_sha}"));
        }
        hash_run_files(&mut h, adir);
        let cal_file = adir.join(crate::engine::model_calibration::MODEL_CALIBRATION_FILENAME);
        if let Ok(cal_bytes) = std::fs::read(&cal_file) {
            h.update(b"|adapter_cal:");
            h.update(&cal_bytes);
        }
    }
    Ok(to_hex(&h.finalize()))
}

/// A direct classifier's heads, and the run (its length and windows, and the digests of full
/// fine-tuned weights): a model retrained in place keeps its weights' header, not these.
fn hash_run_files(h: &mut Sha256, dir: &Path) {
    for file in [
        "direct_head.safetensors",
        "lemmata_head_config.json",
        "training_manifest.json",
    ] {
        if let Ok(sha) = crate::model::sha256_file(&dir.join(file)) {
            h.update(format!("|{file}:{sha}"));
        }
    }
}

/// One saved cache file: its model fingerprint, decision count, and size in bytes.
#[derive(Debug, Clone, Serialize)]
pub struct CacheFileSummary {
    pub fingerprint: String,
    pub entries: usize,
    pub bytes: u64,
}

/// The cache files in `dir`, largest first.
pub fn cache_summary(dir: &Path) -> Result<Vec<CacheFileSummary>> {
    let mut files = Vec::new();
    for path in cache_files(dir)? {
        let bytes = std::fs::metadata(&path)?.len();
        let entries: HashMap<String, serde_json::Value> =
            serde_json::from_slice(&std::fs::read(&path)?).unwrap_or_default();
        let fingerprint = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        files.push(CacheFileSummary {
            fingerprint,
            entries: entries.len(),
            bytes,
        });
    }
    files.sort_by_key(|f| std::cmp::Reverse(f.bytes));
    Ok(files)
}

/// Delete the cache files in `dir` and return how many were deleted. Other files stay.
pub fn clear_cache(dir: &Path) -> Result<usize> {
    let files = cache_files(dir)?;
    for path in &files {
        std::fs::remove_file(path)?;
    }
    Ok(files.len())
}

/// Files named `<64 hex digits>.json`: the only files that lemmata writes in the cache folder.
fn cache_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let read = match std::fs::read_dir(dir) {
        Ok(read) => read,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e.into()),
    };
    let mut files = Vec::new();
    for entry in read {
        let path = entry?.path();
        let is_cache_file = path.extension().is_some_and(|e| e == "json")
            && path.file_stem().is_some_and(|s| {
                s.len() == 64 && s.to_string_lossy().chars().all(|c| c.is_ascii_hexdigit())
            });
        if is_cache_file {
            files.push(path);
        }
    }
    Ok(files)
}

/// A SHA-256 over the full question schema, stable across runs and Rust versions.
pub fn compute_schema_hash(questions: &BTreeMap<String, Question>) -> String {
    to_hex(&Sha256::digest(
        serde_json::to_vec(questions).unwrap_or_default(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{DecisionAnswer, QuestionType};

    fn decision(choice: &str) -> DecisionResult {
        let mut answers = BTreeMap::new();
        answers.insert(
            "q".to_string(),
            DecisionAnswer {
                qtype: QuestionType::Choice,
                choice: Some(choice.to_string()),
                selected_labels: None,
                score: None,
                noul: None,
                confidence: 0.9,
                probabilities: BTreeMap::new(),
                act_probability: None,
                logits: None,
                evidence: None,
            },
        );
        DecisionResult {
            model: "mock:english".to_string(),
            answers,
            input_tokens: 3,
            latency_ms: 12.0,
        }
    }

    #[test]
    fn hits_only_the_exact_text_and_schema() {
        let mut cache = DecisionCache::in_memory();
        cache.insert("refund me", "s1", &decision("billing"));
        let hit = cache
            .lookup("refund me", "s1")
            .expect("same text and schema hit");
        assert_eq!(hit.answers["q"].choice.as_deref(), Some("billing"));
        assert_eq!(hit.latency_ms, 0.0);
        assert!(cache.lookup("Refund me", "s1").is_none(), "case matters");
        assert!(cache.lookup("refund me ", "s1").is_none(), "spaces matter");
        assert!(
            cache.lookup("refund me", "s2").is_none(),
            "schemas are separate"
        );
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.stats().misses, 3);
    }

    #[test]
    fn an_items_key_holds_its_evidence_units() {
        use crate::datasource::EvidenceUnit;
        let mut item = DataItem::new("a", serde_json::json!("[T01 USER] hi"), "test");
        assert_eq!(DecisionCache::item_text(&item), "[T01 USER] hi");
        let turn = |end| EvidenceUnit {
            id: "T01".into(),
            label: None,
            error: false,
            char_span: [0, end],
        };
        item.evidence_units = vec![turn(13)];
        let whole = DecisionCache::item_text(&item);
        item.evidence_units = vec![turn(4)];
        // Other units name other turns in the evidence, so the same text misses.
        assert_ne!(DecisionCache::item_text(&item), whole);
    }

    #[test]
    fn saves_reloads_and_clears() {
        let dir = std::env::temp_dir().join(format!("lemmata_cache_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join(format!("{}.json", "a".repeat(64)));
        let mut cache = DecisionCache {
            path: Some(path.clone()),
            ..DecisionCache::in_memory()
        };
        cache.insert("refund me", "s1", &decision("billing"));
        cache.save().unwrap();

        let reloaded: HashMap<String, DecisionResult> =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(reloaded.len(), 1);
        std::fs::write(dir.join("notes.txt"), "keep me").unwrap();
        let summary = cache_summary(&dir).unwrap();
        assert_eq!(summary.len(), 1);
        assert_eq!(summary[0].entries, 1);
        assert_eq!(clear_cache(&dir).unwrap(), 1);
        assert!(
            dir.join("notes.txt").exists(),
            "clear only deletes cache files"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
