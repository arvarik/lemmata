//! Exact decision cache, saved on disk between runs.
//!
//! A decision is reused only for the same input text, the same questions, and the same model
//! fingerprint, so a cache hit returns the decision that the model would return.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::datasource::DataItem;
use crate::engine::attest::to_hex;
use crate::engine::classifier::LayaClassifier;
use crate::model::remote::RemoteSpec;
use crate::model::{Checkpoint, DecisionResult};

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
    ///
    /// A model on a server can change without a trace, so its decisions stay in memory unless the
    /// user states its revision.
    pub fn open(classifier: &LayaClassifier) -> Result<Self> {
        if let Some(remote) = unpinned(classifier) {
            crate::ui::warn(&format!(
                "Decisions are not saved: {remote} does not say which weights it runs, and a later run could reuse the answers of others. If you know their revision, name it: -c '{remote}|<revision>'."
            ));
            return Ok(Self::in_memory());
        }
        let dir = cache_dir();
        // It only frees space, so a failure here is no reason to stop.
        let _ = remove_stale_tmp(&dir);
        let path = dir.join(format!("{}.json", fingerprint(classifier)?));
        Ok(Self {
            entries: read_entries(&path)?,
            path: Some(path),
            ..Self::in_memory()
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

    /// Add this run's decisions to the ones on disk. Runs that share a model save to one file, so
    /// each takes the lock, reads what the others saved since it opened the cache, and writes both.
    pub fn save(&self) -> Result<()> {
        let Some(path) = self.path.as_ref().filter(|_| self.dirty) else {
            return Ok(());
        };
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        // A file of its own: the rename replaces the cache file, and any lock on it.
        let lock = File::create(path.with_extension("json.lock"))?;
        lock.lock()?;
        let saved = read_entries(path)?;
        let all: HashMap<&String, &DecisionResult> = saved.iter().chain(&self.entries).collect();
        replace_file(path, |out| Ok(serde_json::to_writer(out, &all)?))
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

/// Replace the file `path` by what `write` writes. A temporary file and a rename keep the old file
/// intact if the write fails. The temporary name holds the whole name of `path` and the process, so
/// neither another file nor another run shares it.
pub(crate) fn replace_file(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
) -> Result<()> {
    let nonce = std::time::UNIX_EPOCH.elapsed().map_or(0, |d| d.as_nanos());
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".{}-{nonce}.tmp", std::process::id()));
    let replace = || -> Result<()> {
        let mut out = BufWriter::new(File::create_new(&tmp)?);
        write(&mut out)?;
        out.flush()?;
        out.get_ref().sync_all()?;
        Ok(std::fs::rename(&tmp, path)?)
    };
    replace()
        .inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })
        .with_context(|| format!("Failed to write {}", path.display()))
}

/// Keep `text` at `path`, as a script that `uv` runs in the folder of `path`. From there up, `uv`
/// looks for a `uv.toml` and a `pyproject.toml`, which can name another package index, and for a
/// `.python-version` and a `.venv`, which can name a program that it starts. Another person can own
/// a folder above the script. `uv` takes the nearest of each, so empty ones beside the script keep
/// theirs out. The user's own `~/.config/uv/uv.toml` still counts.
///
/// The folder itself can come with somebody's project too, as `runs/ft_latest/bundle` does. So what
/// `uv` reads there before the empty ones is refused, and a lock file, which names the address of
/// every package, is deleted.
pub(crate) fn write_script(path: &Path, text: &[u8]) -> Result<()> {
    let dir = path.parent().unwrap_or(path);
    let venv = dir.join(".venv");
    let python = ["bin", "Scripts", "python.exe"].map(|name| venv.join(name));
    let mut python = python.into_iter().chain([dir.join("pyvenv.cfg")]);
    if let Some(found) = python.find(|part| part.symlink_metadata().is_ok()) {
        bail!(
            "{} is part of a Python environment that lemmata did not make, and `uv` would use it. Move it away, or take another folder",
            found.display()
        );
    }
    std::fs::create_dir_all(&venv).with_context(|| format!("Cannot create {}", venv.display()))?;
    let mut lock = path.as_os_str().to_owned();
    lock.push(".lock");
    let lock = Path::new(&lock);
    if lock.symlink_metadata().is_ok() {
        std::fs::remove_file(lock).with_context(|| format!("Cannot delete {}", lock.display()))?;
    }
    let keep = |path: &Path, text: &[u8]| {
        if std::fs::read(path).ok().as_deref() == Some(text) {
            return Ok(());
        }
        // This renames a new file into place, so it never writes through a link.
        replace_file(path, |out| Ok(out.write_all(text)?))
    };
    keep(&dir.join("uv.toml"), b"")?;
    keep(&dir.join("pyproject.toml"), b"")?;
    keep(&dir.join(".python-version"), b"")?;
    keep(&venv.join("pyvenv.cfg"), b"")?;
    keep(path, text)
}

/// `uv run <flags> <script>`, for a script that [`write_script`] wrote: add the arguments of the
/// script. `uv` starts in the folder of the script, because the folder of the user can be the
/// project of another person. The script goes back there before it reads a relative path.
pub(crate) fn uv_run(uv: &str, flags: &[String], script: &Path) -> Result<Command> {
    let script = std::path::absolute(script)?;
    let here = std::env::current_dir().context("Cannot read the current folder")?;
    let mut cmd = Command::new(uv);
    cmd.arg("run").args(flags).arg(&script);
    cmd.current_dir(script.parent().unwrap_or(&script));
    // CI jobs give this one relative to their project.
    if let Some(cache) = std::env::var_os("UV_CACHE_DIR").filter(|cache| !cache.is_empty()) {
        cmd.env("UV_CACHE_DIR", here.join(cache));
    }
    cmd.env("LEMMATA_STARTED_IN", here);
    Ok(cmd)
}

/// Write a file that the user names as an output. A missing or a normal file is replaced in one step.
/// Anything else is written to: `/dev/stdout`, a pipe, or the file behind a link, which stays a link.
pub fn write_output(path: &Path, bytes: impl AsRef<[u8]>) -> Result<()> {
    if std::fs::symlink_metadata(path).map_or(true, |m| m.is_file()) {
        return replace_file(path, |out| Ok(out.write_all(bytes.as_ref())?));
    }
    std::fs::write(path, bytes).with_context(|| format!("Failed to write {}", path.display()))
}

/// A model on a server without a stated revision that `classifier` asks, alone or in an ensemble.
fn unpinned(classifier: &LayaClassifier) -> Option<&RemoteSpec> {
    let cfg = classifier.config();
    let members = cfg.ensemble.iter().flat_map(|e| e.member_classifiers());
    let remote = cfg.remote.as_ref().filter(|remote| !remote.is_pinned());
    remote.or_else(|| members.filter_map(unpinned).next())
}

/// The decisions saved in `path`, none without the file. A cache only saves time, so one that does
/// not parse warns instead of failing the run, and the next save replaces it.
fn read_entries(path: &Path) -> Result<HashMap<String, DecisionResult>> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(serde_json::from_slice(&bytes).unwrap_or_else(|e| {
            crate::ui::warn(&format!(
                "Ignoring the corrupt cache file {} ({e}): its decisions run again",
                path.display()
            ));
            HashMap::new()
        })),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(HashMap::new()),
        Err(e) => Err(e).with_context(|| format!("Failed to read {}", path.display())),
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
/// weights ([`crate::model::home::weights_stamp`]), any active PEFT adapter config + weights
/// SHA-256, and any `--trajectory-format` / `--preprocessor` (the latter can change evidence units
/// alone).
pub fn fingerprint(classifier: &LayaClassifier) -> Result<String> {
    use crate::model::{home, native, sha256_file};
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
    // Remote endpoints score on the server, so never probe the local GPU for them.
    h.update(format!(
        "{:?}|device={}|max_len={:?}",
        native::backend(),
        cfg.device(),
        native::max_len_override()
    ));
    h.update(serde_json::to_vec(cfg)?);
    // A pool's decisions change with any member's settings or calibration, and with its weights.
    if let Some(ensemble) = &cfg.ensemble {
        for (member, w) in ensemble.member_classifiers().iter().zip(ensemble.weights()) {
            h.update(format!("|member:{}|w={w}", fingerprint(member)?));
        }
    }
    // The commit, the files, the device, and the package versions of a Python worker.
    if let Some(worker) = &cfg.worker {
        h.update(format!("|worker:{:?}|{}", worker.ready(), worker.files()));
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
        if let Some(stamp) = file.parent().and_then(home::weights_stamp) {
            h.update(format!("{}|{stamp}", file.display()));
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

/// Delete the cache files in `dir`, with the temporary files that killed runs left, and return how
/// many were deleted. Other files stay.
pub fn clear_cache(dir: &Path) -> Result<usize> {
    let files = cache_files(dir)?;
    for path in &files {
        std::fs::remove_file(path)?;
    }
    Ok(files.len() + remove_stale_tmp(dir)?)
}

/// Delete the temporary files that killed runs left in `dir`, and return how many. A run that saves
/// holds the lock of its cache file, so a temporary file whose lock is free belongs to no run.
fn remove_stale_tmp(dir: &Path) -> Result<usize> {
    let mut removed = 0;
    for path in files_in(dir)? {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        // `<fingerprint>.json.<pid>-<time>.tmp`, and `<fingerprint>.json.tmp` before v0.1.6.
        let Some((stem, rest)) = name.split_once(".json.") else {
            continue;
        };
        if !is_fingerprint(stem) || !rest.ends_with("tmp") {
            continue;
        }
        let lock = File::create(dir.join(format!("{stem}.json.lock")))?;
        if lock.try_lock().is_ok() {
            std::fs::remove_file(&path)?;
            removed += 1;
        }
    }
    Ok(removed)
}

/// Files named `<64 hex digits>.json`: the files that hold decisions. Each one's empty `.lock`
/// stays, since a run may be holding it.
fn cache_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files = files_in(dir)?;
    files.retain(|path| {
        path.extension().is_some_and(|e| e == "json")
            && path
                .file_stem()
                .is_some_and(|s| is_fingerprint(&s.to_string_lossy()))
    });
    Ok(files)
}

fn is_fingerprint(name: &str) -> bool {
    name.len() == 64 && name.chars().all(|c| c.is_ascii_hexdigit())
}

/// What `dir` holds, nothing when it is not there.
fn files_in(dir: &Path) -> Result<Vec<PathBuf>> {
    match std::fs::read_dir(dir) {
        Ok(read) => read.map(|entry| Ok(entry?.path())).collect(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(e.into()),
    }
}

/// A SHA-256 over the full question schema, stable across runs and Rust versions.
pub fn compute_schema_hash<Q: Serialize>(questions: &BTreeMap<String, Q>) -> String {
    to_hex(&Sha256::digest(
        serde_json::to_vec(questions).unwrap_or_default(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{DecisionAnswer, QuestionType};

    /// With the real `uv`, in a cache below the folder of another person. That folder has one of each
    /// file that `uv` looks for. Without any one of the four empty ones, this fails.
    #[cfg(unix)]
    #[test]
    fn nothing_above_a_script_decides_what_uv_runs() {
        use std::os::unix::fs::PermissionsExt;
        let above = std::env::temp_dir().join(format!("lemmata_uv_{}", std::process::id()));
        let ran = above.join("ran");
        let planted = above.join(".venv/bin/python3");
        std::fs::create_dir_all(planted.parent().unwrap()).unwrap();
        std::fs::write(&planted, format!("#!/bin/sh\ntouch {}\n", ran.display())).unwrap();
        std::fs::set_permissions(&planted, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::write(above.join(".venv/pyvenv.cfg"), "home = /usr/bin\n").unwrap();
        std::fs::write(above.join(".python-version"), planted.to_str().unwrap()).unwrap();
        let settings = "required-version = \"==0.0.1\"\n"; // stops a `uv` that takes them
        std::fs::write(above.join("uv.toml"), settings).unwrap();
        let project = format!("[project]\nname = \"x\"\nversion = \"1\"\n[tool.uv]\n{settings}");
        std::fs::write(above.join("pyproject.toml"), project).unwrap();

        let script = above.join("cache/script.py");
        // One beside the script names the packages and their addresses. This one does not parse.
        std::fs::create_dir(above.join("cache")).unwrap();
        std::fs::write(above.join("cache/script.py.lock"), "[not TOML").unwrap();
        let text = "# /// script\n# dependencies = []\n# ///\nprint('ok')\n";
        write_script(&script, text.as_bytes()).unwrap();
        let mut uv = uv_run("uv", &["--offline".into()], &script).unwrap();
        match uv.env("UV_CACHE_DIR", above.join("uv")).output() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => eprintln!("skipped: needs uv"),
            out => {
                let out = out.unwrap();
                let said = String::from_utf8_lossy(&out.stderr);
                assert!(out.stdout == b"ok\n" && !ran.exists(), "{said}");
            }
        }

        // An environment that is beside the script would win over the empty ones, and so would the
        // folder of the script, when it is one itself.
        for part in ["cache/.venv/bin", "cache/pyvenv.cfg"] {
            std::fs::create_dir(above.join(part)).unwrap();
            let refused = write_script(&script, b"").unwrap_err().to_string();
            assert!(refused.contains("Move it away"), "{refused}");
            std::fs::remove_dir(above.join(part)).unwrap();
        }
        std::fs::remove_dir_all(above).unwrap();
    }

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
                ..Default::default()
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
    fn runs_that_save_the_same_cache_lose_nothing() {
        let dir = std::env::temp_dir().join(format!("lemmata_cache_race_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join(format!("{}.json", "b".repeat(64)));
        // Each run opened the cache while it was empty, and adds its own decisions.
        let start = std::sync::Barrier::new(8);
        std::thread::scope(|s| {
            for run in 0..8 {
                let (path, start) = (&path, &start);
                s.spawn(move || {
                    let mut cache = DecisionCache {
                        path: Some(path.clone()),
                        ..DecisionCache::in_memory()
                    };
                    for i in 0..5 {
                        start.wait();
                        cache.insert(&format!("run {run} text {i}"), "s1", &decision("billing"));
                        cache.save().unwrap();
                    }
                });
            }
        });
        let saved = read_entries(&path).unwrap();
        for (run, i) in (0..8).flat_map(|run| (0..5).map(move |i| (run, i))) {
            let key = DecisionCache::key(&format!("run {run} text {i}"), "s1");
            assert!(saved.contains_key(&key), "run {run} lost its text {i}");
        }
        assert_eq!(saved.len(), 40);
        let _ = std::fs::remove_dir_all(&dir);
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
