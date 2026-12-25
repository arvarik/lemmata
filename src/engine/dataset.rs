//! Dataset lifecycle management: canonical ingestion (`import`), deterministic leakage-safe
//! multi-split partitioning (`split`), and 5-stage ground-truth & tokenizer preflight (`verify`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Cursor, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, anyhow, bail};
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use unicode_normalization::UnicodeNormalization;

use crate::datasource::DataItem;
use crate::datasource::file::{
    Column, LabelNotes, classify_column, find_question, label_columns, merge_labels,
};
use crate::datasource::trajectory::{
    ItemTransform, PreprocessorRecord, held_rewrite, item_transform,
};
use crate::engine::attest::to_hex;
use crate::engine::cache::{compute_schema_hash, replace_file};
use crate::engine::calibrate::DEFAULT_MIN_BUCKET_SAMPLES;
use crate::engine::cascade::RISK_GRID;
use crate::engine::conformal::min_calibration_items;
use crate::engine::doctor::{
    CONFLICTS_FILE, REPORT_FILE, SUSPECTS_FILE, drop_invisible, same_file,
};
use crate::engine::hierarchical::{expected_labels, is_taxonomy, label_nodes, node_columns};
use crate::engine::metrics::{
    fnv1a64, format_utc_iso8601, parse_noul_ground_truth, parse_time_ms,
    resolve_ground_truth_for_question,
};
use crate::engine::primitives::offsets::{Cleaned, counts_bytes, validate_span_offsets};
use crate::engine::primitives::{is_stand_in, keeps_text};
use crate::engine::probe::choice_labels;
use crate::model::{
    Checkpoint, ChunkStrategy, Question, QuestionType, clean_email_body, estimate_tokens,
};
use crate::ui::{clean, warn};

/// Schema version recorded in `dataset_manifest.json`.
pub const DATASET_MANIFEST_VERSION: &str = "lemmata-dataset-v1";

/// 8-byte header magic for dual exact+normalized `trained_inputs.sha256.bin` filters.
pub const TRAINED_FILTER_MAGIC: &[u8; 8] = b"LMFT1\0\0\0";

/// Upstream Laya per-option token cap (`src/model/native.rs`).
const MAX_LAYA_OPTION_TOKENS: usize = 48;

/// MinHash signature length (number of deterministic 64-bit permutations).
const MINHASH_NUM_PERM: usize = 128;
/// Number of LSH bands over the 128 permutations (`16 * 8 = 128`).
pub(crate) const LSH_BANDS: usize = 16;
/// Rows per LSH band.
const LSH_ROWS_PER_BAND: usize = 8;
/// Rows processed per streaming parallel batch.
pub(crate) const STREAM_BATCH_ROWS: usize = 4096;
/// Maximum raw bytes buffered in one streaming batch (~8 MiB keeps memory flat on long rows).
pub(crate) const STREAM_BATCH_BYTES: usize = 8 << 20;

// ============================================================================
// Progress Bars, Hashing Writer & Seekable Temp Staging File
// ============================================================================

/// Live progress bar with ETA on stderr; hidden automatically when stderr is not a terminal.
pub(crate) fn data_progress(total: Option<u64>, label: &str) -> ProgressBar {
    if !std::io::stderr().is_terminal() {
        return ProgressBar::hidden();
    }
    let pb = match total {
        Some(len) => ProgressBar::new(len),
        None => ProgressBar::new_spinner(),
    };
    pb.set_draw_target(ProgressDrawTarget::stderr_with_hz(4));
    let tmpl = if total.is_some() {
        "{prefix} [{bar:28}] {pos}/{len} ({per_sec}) ETA {eta}"
    } else {
        "{spinner} {prefix} {pos} ({per_sec}) elapsed {elapsed}"
    };
    if let Ok(style) = ProgressStyle::with_template(tmpl) {
        pb.set_style(style.progress_chars("=> "));
    }
    pb.set_prefix(label.to_string());
    pb
}

/// Byte-based progress bar with throughput and ETA for streaming file readers.
pub(crate) fn bytes_progress(total_bytes: u64, label: &str) -> ProgressBar {
    if !std::io::stderr().is_terminal() || total_bytes == 0 {
        return ProgressBar::hidden();
    }
    let pb = ProgressBar::new(total_bytes);
    pb.set_draw_target(ProgressDrawTarget::stderr_with_hz(4));
    if let Ok(style) = ProgressStyle::with_template(
        "{prefix} [{bar:28}] {bytes}/{total_bytes} ({bytes_per_sec}) ETA {eta}",
    ) {
        pb.set_style(style.progress_chars("=> "));
    }
    pb.set_prefix(label.to_string());
    pb
}

/// Wraps any `Write` and computes a streaming SHA-256 digest of everything written through it.
pub(crate) struct HashingWriter<W: Write> {
    inner: W,
    hasher: Sha256,
}

impl<W: Write> HashingWriter<W> {
    pub(crate) fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
        }
    }

    pub(crate) fn finish_hex(mut self) -> Result<String> {
        self.inner.flush()?;
        Ok(to_hex(&self.hasher.finalize()))
    }
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Temporary seekable file holding canonicalized JSONL lines during multi-pass streaming
/// (`split`, `verify`, `doctor`). Deleted automatically on drop.
pub(crate) struct StagingFile {
    path: PathBuf,
    writer: Option<BufWriter<File>>,
    #[cfg(unix)]
    reader: Option<File>,
    #[cfg(not(unix))]
    reader: Option<Mutex<File>>,
    offset: u64,
}

impl StagingFile {
    pub(crate) fn create_in(dir: &Path, tag: &str) -> Result<Self> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = if dir.is_dir() {
            dir.to_path_buf()
        } else {
            std::env::temp_dir()
        };
        let pid = std::process::id();
        let nanos = std::time::UNIX_EPOCH.elapsed().map_or(0, |d| d.as_nanos());
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let name = format!(".lemmata-{tag}-{pid}-{nanos}-{seq}.stage.tmp");
        let candidate = dir.join(&name);
        let (path, file) = match File::create_new(&candidate) {
            Ok(f) => (candidate, f),
            Err(_) => {
                let fallback = std::env::temp_dir().join(&name);
                let f = File::create_new(&fallback).with_context(|| {
                    format!("Failed to create staging file {}", fallback.display())
                })?;
                (fallback, f)
            }
        };
        Ok(Self {
            path,
            writer: Some(BufWriter::with_capacity(256 * 1024, file)),
            reader: None,
            offset: 0,
        })
    }

    pub(crate) fn append_line(&mut self, json_without_newline: &[u8]) -> Result<(u64, u32)> {
        let len = u32::try_from(json_without_newline.len())
            .map_err(|_| anyhow!("Row exceeds maximum single-row size (4 GiB)"))?;
        let start = self.offset;
        let w = self
            .writer
            .as_mut()
            .ok_or_else(|| anyhow!("StagingFile already finalized for reading"))?;
        w.write_all(json_without_newline)?;
        w.write_all(b"\n")?;
        self.offset += u64::from(len) + 1;
        Ok((start, len))
    }

    pub(crate) fn finish_writing(&mut self) -> Result<()> {
        if let Some(mut w) = self.writer.take() {
            w.flush()?;
        }
        if self.reader.is_none() {
            let f = File::open(&self.path).with_context(|| {
                format!("Failed to reopen staging file {}", self.path.display())
            })?;
            #[cfg(unix)]
            {
                self.reader = Some(f);
            }
            #[cfg(not(unix))]
            {
                self.reader = Some(Mutex::new(f));
            }
        }
        Ok(())
    }

    pub(crate) fn read_slice(&self, offset: u64, len: u32) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; len as usize];
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            let f = self
                .reader
                .as_ref()
                .ok_or_else(|| anyhow!("StagingFile not finalized for reading"))?;
            f.read_exact_at(&mut buf, offset)?;
        }
        #[cfg(not(unix))]
        {
            use std::io::{Seek, SeekFrom};
            let lock = self
                .reader
                .as_ref()
                .ok_or_else(|| anyhow!("StagingFile not finalized for reading"))?;
            let mut f = lock.lock().unwrap_or_else(|e| e.into_inner());
            f.seek(SeekFrom::Start(offset))?;
            f.read_exact(&mut buf)?;
        }
        Ok(buf)
    }

    pub(crate) fn read_item(&self, offset: u64, len: u32) -> Result<DataItem> {
        let bytes = self.read_slice(offset, len)?;
        Ok(serde_json::from_slice(&bytes)?)
    }

    pub(crate) fn open_seq_reader(&self) -> Result<BufReader<File>> {
        let f = File::open(&self.path)
            .with_context(|| format!("Failed to open staging file {}", self.path.display()))?;
        Ok(BufReader::with_capacity(256 * 1024, f))
    }
}

impl Drop for StagingFile {
    fn drop(&mut self) {
        self.writer.take();
        self.reader.take();
        let _ = std::fs::remove_file(&self.path);
    }
}

// ============================================================================
// Deterministic PRNG (`SplitMix64` + `Xoshiro256**`)
// ============================================================================

/// Fast 64-bit SplitMix64 generator used to expand a single 64-bit seed into
/// `Xoshiro256**` state or universal hash coefficients.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Platform-independent `Xoshiro256**` deterministic pseudo-random generator.
#[derive(Debug, Clone)]
pub struct DeterministicRng {
    s: [u64; 4],
}

impl DeterministicRng {
    pub fn new(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        Self {
            s: [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()],
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform float in `[0.0, 1.0)` with 53 bits of precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Unbiased uniform integer in `0..upper` via Lemire's rejection method.
    pub fn gen_range(&mut self, upper: usize) -> usize {
        assert!(upper > 0, "upper bound must be > 0");
        let bound = upper as u64;
        if bound.is_power_of_two() {
            return (self.next_u64() & (bound - 1)) as usize;
        }
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let r = self.next_u64();
            let prod = (r as u128) * (bound as u128);
            let low = prod as u64;
            if low >= threshold {
                return (prod >> 64) as usize;
            }
        }
    }

    /// Deterministic Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }
}

// ============================================================================
// Shared Hashing, State Normalization & Binary Overlap Filter
// ============================================================================

/// Compute lowercase hex SHA-256 digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    to_hex(&Sha256::digest(bytes))
}

#[inline]
pub(crate) fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

#[inline]
pub(crate) fn sha256_128(bytes: &[u8]) -> [u8; 16] {
    let full = Sha256::digest(bytes);
    let mut out = [0u8; 16];
    out.copy_from_slice(&full[..16]);
    out
}

/// Order-invariant SHA-256 over raw 32-byte digests, producing the exact same result as sorting
/// lowercase hex strings, joining with `"\n"`, and hashing.
pub(crate) fn merkle_hex_from_digests(mut digests: Vec<[u8; 32]>) -> String {
    digests.par_sort_unstable();
    let mut hasher = Sha256::new();
    let mut hex_buf = [0u8; 64];
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for (idx, d) in digests.iter().enumerate() {
        if idx > 0 {
            hasher.update(b"\n");
        }
        for (i, &b) in d.iter().enumerate() {
            hex_buf[i * 2] = HEX[(b >> 4) as usize];
            hex_buf[i * 2 + 1] = HEX[(b & 0x0f) as usize];
        }
        hasher.update(hex_buf);
    }
    to_hex(&hasher.finalize())
}

/// The first `n` characters of a digest, for a message. A digest from a file can be any text.
pub(crate) fn short_digest(digest: &str, n: usize) -> String {
    digest.chars().take(n).collect()
}

/// Stream a file from disk and return its lowercase hex SHA-256 digest.
pub fn file_sha256_hex(path: &Path) -> Result<String> {
    let mut file =
        File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65_536];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(to_hex(&hasher.finalize()))
}

/// Return the first 8 bytes of `SHA-256(bytes)` decoded as a little-endian `u64`.
///
/// Equivalent in Python:
/// `int.from_bytes(hashlib.sha256(b).digest()[:8], "little")`
pub fn sha256_u64_prefix(bytes: &[u8]) -> u64 {
    let digest = Sha256::digest(bytes);
    let mut arr = [0u8; 8];
    arr.copy_from_slice(&digest[..8]);
    u64::from_le_bytes(arr)
}

/// Canonical whitespace-and-case state normalization shared across `dataset split`,
/// `finetune prepare`, `train.py`, `finetune verify`, and `paired_eval`.
///
/// Strips UTF-8 BOM (`\u{FEFF}`) and NULs, lowercases Unicode characters, and collapses
/// runs of Unicode whitespace into single ASCII spaces.
///
/// Exact 1-line Python equivalent:
/// `" ".join(text.replace("\ufeff", "").replace("\x00", "").lower().split())`
pub fn normalize_state_for_leakage(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut need_space = false;
    if text.is_ascii() {
        for &b in text.as_bytes() {
            if b == 0 {
                continue;
            }
            if b.is_ascii_whitespace() {
                if !out.is_empty() {
                    need_space = true;
                }
                continue;
            }
            if need_space {
                out.push(' ');
                need_space = false;
            }
            out.push(b.to_ascii_lowercase() as char);
        }
        return out;
    }
    for ch in text.chars() {
        if ch == '\u{FEFF}' || ch == '\0' {
            continue;
        }
        if ch.is_whitespace() {
            if !out.is_empty() {
                need_space = true;
            }
            continue;
        }
        if ch.is_ascii() {
            if need_space {
                out.push(' ');
                need_space = false;
            }
            out.push(ch.to_ascii_lowercase());
        } else {
            for lower in ch.to_lowercase() {
                if lower.is_whitespace() {
                    if !out.is_empty() {
                        need_space = true;
                    }
                } else {
                    if need_space {
                        out.push(' ');
                        need_space = false;
                    }
                    out.push(lower);
                }
            }
        }
    }
    out
}

/// Stronger template-masking normalization for Stage 2 split grouping: masks URLs, emails,
/// hex/UUID identifiers, and digit runs (`#INV-9921` -> `<num>`) so boilerplate retry
/// tickets and system logs differing only in numbers/timestamps group into the same split.
pub fn normalize_template_for_grouping(text: &str) -> String {
    let base = normalize_state_for_leakage(text);
    normalize_template_from_normalized(&base)
}

pub(crate) fn normalize_template_from_normalized(base: &str) -> String {
    let mut out = String::with_capacity(base.len());
    let mut last_was_num = false;
    let mut chars_buf: Vec<char> = Vec::new();
    let mut sub = String::new();

    let push_piece = |piece: &str, out: &mut String, last_was_num: &mut bool| {
        if piece == "<num>" {
            if *last_was_num {
                return;
            }
            *last_was_num = true;
        } else {
            *last_was_num = false;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(piece);
    };

    for raw_tok in base.split_whitespace() {
        let tok = raw_tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '@' && c != ':');
        if tok.is_empty() {
            continue;
        }
        if tok.starts_with("http://") || tok.starts_with("https://") || tok.starts_with("www.") {
            push_piece("<url>", &mut out, &mut last_was_num);
            continue;
        }
        if tok.contains('@')
            && let Some((lhs, rhs)) = tok.split_once('@')
            && !lhs.is_empty()
            && rhs.contains('.')
        {
            push_piece("<email>", &mut out, &mut last_was_num);
            continue;
        }
        let has_digit = tok.bytes().any(|b| b.is_ascii_digit());
        if !has_digit && tok.chars().all(char::is_alphanumeric) {
            push_piece(tok, &mut out, &mut last_was_num);
            continue;
        }
        let all_hex_or_sep = has_digit
            && tok.len() >= 8
            && tok
                .bytes()
                .all(|b| b.is_ascii_hexdigit() || b == b'-' || b == b'_');
        if all_hex_or_sep {
            push_piece("<id>", &mut out, &mut last_was_num);
            continue;
        }
        // Replace contiguous numeric/currency/date/version runs (`$1,250.00`, `inv-9921`) -> `inv <num>`
        chars_buf.clear();
        chars_buf.extend(tok.chars());
        sub.clear();
        let mut in_digits = false;
        for (idx, &ch) in chars_buf.iter().enumerate() {
            let next_is_digit = chars_buf.get(idx + 1).is_some_and(|c| c.is_ascii_digit());
            if ch.is_ascii_digit() {
                if !in_digits {
                    if !sub.ends_with(' ') && !sub.is_empty() {
                        sub.push(' ');
                    }
                    sub.push_str("<num> ");
                    in_digits = true;
                }
            } else if in_digits && matches!(ch, ',' | '.' | ':' | '/' | '-') && next_is_digit {
                // Keep thousand-grouped / decimal / date / time spans inside the active `<num>` token
            } else {
                in_digits = false;
                if ch.is_alphanumeric() {
                    sub.push(ch);
                } else {
                    sub.push(' ');
                }
            }
        }
        for piece in sub.split_whitespace() {
            push_piece(piece, &mut out, &mut last_was_num);
        }
    }
    out
}

/// Compute a canonical per-item raw 32-byte SHA-256 over `(id, state_text, ground_truth)`.
pub(crate) fn compute_item_digest_bytes(item: &DataItem) -> [u8; 32] {
    let state_txt = item.state_text();
    let state_sha = sha256_hex(state_txt.as_bytes());
    let gt_bytes = serde_json::to_vec(&item.ground_truth).unwrap_or_default();
    let gt_sha = sha256_hex(&gt_bytes);
    let mut h = Sha256::new();
    h.update(item.id.as_bytes());
    h.update([0x1f]);
    h.update(state_sha.as_bytes());
    h.update([0x1f]);
    h.update(gt_sha.as_bytes());
    h.finalize().into()
}

/// Compute a canonical per-item SHA-256 over `(id, state_text, ground_truth)`.
pub fn compute_item_digest(item: &DataItem) -> String {
    to_hex(&compute_item_digest_bytes(item))
}

/// Order-invariant SHA-256 digest of a slice of `DataItem`s (invariant to line shuffling).
pub fn compute_item_set_digest(items: &[DataItem]) -> String {
    let digests: Vec<[u8; 32]> = items.par_iter().map(compute_item_digest_bytes).collect();
    merkle_hex_from_digests(digests)
}

/// Order-invariant Merkle-style SHA-256 over exact model-visible `state_text()` values.
pub fn compute_state_merkle_sha256(items: &[DataItem]) -> String {
    let hashes: Vec<[u8; 32]> = items
        .par_iter()
        .map(|it| sha256_bytes(it.state_text().as_bytes()))
        .collect();
    merkle_hex_from_digests(hashes)
}

/// Overlap result from probing test items against a `TrainedInputsFilter`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LeakageOverlapReport {
    pub exact_overlap_ids: Vec<String>,
    pub normalized_overlap_ids: Vec<String>,
}

impl LeakageOverlapReport {
    pub fn has_overlap(&self) -> bool {
        !self.exact_overlap_ids.is_empty() || !self.normalized_overlap_ids.is_empty()
    }

    pub fn total_overlapping_items(&self) -> usize {
        let mut unique: BTreeSet<&str> = BTreeSet::new();
        for id in &self.exact_overlap_ids {
            unique.insert(id.as_str());
        }
        for id in &self.normalized_overlap_ids {
            unique.insert(id.as_str());
        }
        unique.len()
    }
}

/// The texts by which a leakage check knows `item`: the one the model reads, and for a row with
/// several fields also the one with sorted keys. lemmata 0.1.5 sorted the keys of the files it
/// split, so a row and its raw copy can differ in nothing but their order.
pub fn leakage_texts(item: &DataItem) -> Vec<String> {
    let text = item.state_text().into_owned();
    let sorted = crate::finetune::canonical_sorted_json_value(&item.state);
    let sorted = crate::datasource::traits::state_to_text(&sorted).into_owned();
    if sorted == text {
        vec![text]
    } else {
        vec![text, sorted]
    }
}

/// Compact sorted `u64` SHA-256 prefix set for `<1 ms` row-level train/val/cal vs test
/// leakage detection (`trained_inputs.sha256.bin`).
///
/// Supports both:
/// 1. Dual headered layout: `b"LMFT1\0\0\0" || exact_len_u64_le || norm_len_u64_le || exact_u64s || norm_u64s`
/// 2. Flat raw layout: sorted `[u64_le; N]` containing exact and/or normalized prefixes.
#[derive(Debug, Clone, Default)]
pub struct TrainedInputsFilter {
    pub exact_prefixes: Vec<u64>,
    pub normalized_prefixes: Vec<u64>,
}

impl TrainedInputsFilter {
    pub fn from_items(items: &[DataItem]) -> Self {
        let mut exact = Vec::with_capacity(items.len());
        let mut norm = Vec::with_capacity(items.len());
        for raw in items.iter().flat_map(leakage_texts) {
            exact.push(sha256_u64_prefix(raw.as_bytes()));
            let n = normalize_state_for_leakage(&raw);
            if !n.is_empty() {
                norm.push(sha256_u64_prefix(n.as_bytes()));
            }
        }
        exact.sort_unstable();
        exact.dedup();
        norm.sort_unstable();
        norm.dedup();
        Self {
            exact_prefixes: exact,
            normalized_prefixes: norm,
        }
    }

    /// Add the hashes of `other`, keeping both lists sorted and unique.
    pub fn extend_from(&mut self, other: &Self) {
        for (hashes, more) in [
            (&mut self.exact_prefixes, &other.exact_prefixes),
            (&mut self.normalized_prefixes, &other.normalized_prefixes),
        ] {
            hashes.extend(more);
            hashes.sort_unstable();
            hashes.dedup();
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let total_bytes = 24 + 8 * (self.exact_prefixes.len() + self.normalized_prefixes.len());
        let mut out = Vec::with_capacity(total_bytes);
        out.extend_from_slice(TRAINED_FILTER_MAGIC);
        out.extend_from_slice(&(self.exact_prefixes.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.normalized_prefixes.len() as u64).to_le_bytes());
        for &v in &self.exact_prefixes {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.normalized_prefixes {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() >= 24 && (&bytes[..8] == TRAINED_FILTER_MAGIC || &bytes[..8] == b"LMFTFLT1")
        {
            let exact_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
            let norm_len = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
            let expected = 24usize
                .checked_add(
                    exact_len
                        .checked_add(norm_len)
                        .and_then(|n| n.checked_mul(8))
                        .ok_or_else(|| anyhow!("trained_inputs.sha256.bin length overflow"))?,
                )
                .ok_or_else(|| anyhow!("trained_inputs.sha256.bin header overflow"))?;
            if bytes.len() != expected {
                bail!(
                    "Malformed trained_inputs.sha256.bin: expected {} bytes from header, got {}",
                    expected,
                    bytes.len()
                );
            }
            let mut exact = Vec::with_capacity(exact_len);
            let mut offset = 24;
            for _ in 0..exact_len {
                exact.push(u64::from_le_bytes(
                    bytes[offset..offset + 8].try_into().unwrap(),
                ));
                offset += 8;
            }
            let mut norm = Vec::with_capacity(norm_len);
            for _ in 0..norm_len {
                norm.push(u64::from_le_bytes(
                    bytes[offset..offset + 8].try_into().unwrap(),
                ));
                offset += 8;
            }
            exact.sort_unstable();
            norm.sort_unstable();
            return Ok(Self {
                exact_prefixes: exact,
                normalized_prefixes: norm,
            });
        }

        // The old format has no header. A file cut to 0, 8, or 16 bytes is not one: it would read as
        // a filter that knows no trained row, and the leakage check would pass.
        if bytes.is_empty()
            || bytes.starts_with(TRAINED_FILTER_MAGIC)
            || bytes.starts_with(b"LMFTFLT1")
            || !bytes.len().is_multiple_of(8)
        {
            bail!(
                "Malformed trained_inputs.sha256.bin: {} bytes is not a whole file",
                bytes.len()
            );
        }
        let mut hashes = Vec::with_capacity(bytes.len() / 8);
        for &chunk in bytes.as_chunks::<8>().0 {
            hashes.push(u64::from_le_bytes(chunk));
        }
        hashes.sort_unstable();
        hashes.dedup();
        Ok(Self {
            exact_prefixes: hashes.clone(),
            normalized_prefixes: hashes,
        })
    }

    pub fn write_to_file(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        // Half a filter would miss the rows of its other half.
        replace_file(path, |out| Ok(out.write_all(&self.to_bytes())?))
    }

    pub fn load_from_file(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("Failed to read filter {}", path.display()))?;
        Self::from_bytes(&bytes).with_context(|| format!("Invalid filter {}", path.display()))
    }

    pub fn check_overlap(&self, test_items: &[DataItem]) -> LeakageOverlapReport {
        let mut report = LeakageOverlapReport::default();
        for item in test_items {
            let texts = leakage_texts(item);
            let known = |set: &[u64], text: &str| {
                set.binary_search(&sha256_u64_prefix(text.as_bytes()))
                    .is_ok()
            };
            if texts.iter().any(|t| known(&self.exact_prefixes, t)) {
                report.exact_overlap_ids.push(item.id.clone());
                continue;
            }
            let normalized = texts.iter().map(|t| normalize_state_for_leakage(t));
            if normalized
                .filter(|n| !n.is_empty())
                .any(|n| known(&self.normalized_prefixes, &n))
            {
                report.normalized_overlap_ids.push(item.id.clone());
            }
        }
        report
    }
}

// ============================================================================
// Canonical Dataset File I/O
// ============================================================================

/// Writes to `path` atomically via `replace_file` for missing or regular files, or directly
/// through `File::create` for symlinks and special files (`/dev/null`, `/dev/stdout`, FIFOs) so
/// symlinks are preserved and device/pipe outputs succeed.
pub(crate) fn write_file_atomic_or_direct<F>(path: &Path, write: F) -> Result<()>
where
    F: FnOnce(&mut BufWriter<File>) -> Result<()>,
{
    let atomic = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta.is_file(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
        Err(_) => false,
    };
    if atomic {
        replace_file(path, write)
    } else {
        let file =
            File::create(path).with_context(|| format!("Failed to open {}", path.display()))?;
        let mut writer = BufWriter::new(file);
        write(&mut writer)?;
        writer.flush()?;
        Ok(())
    }
}

/// Write canonical `DataItem` records as deterministic newline-delimited JSON atomically
/// (temporary file + sync + rename for regular files; direct write for symlinks/devices).
pub fn write_dataset_jsonl(path: &Path, items: &[DataItem]) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    write_file_atomic_or_direct(path, |writer| {
        for item in items {
            serde_json::to_writer(&mut *writer, item)?;
            writer.write_all(b"\n")?;
        }
        Ok(())
    })
}

/// The items of a data file in any format that `dataset import` reads. `questions` tells the labels
/// from the inputs.
pub fn read_dataset_items(
    path: &Path,
    questions: &BTreeMap<String, Question>,
) -> Result<Vec<DataItem>> {
    read_dataset_items_with(path, questions, None)
}

/// [`read_dataset_items`] with `transform` in place of `--trajectory-format`/`--preprocessor`.
pub fn read_dataset_items_with(
    path: &Path,
    questions: &BTreeMap<String, Question>,
    transform: Option<ItemTransform>,
) -> Result<Vec<DataItem>> {
    let cfg = ImportConfig::reading(Some(questions));
    let source = ImportSource::File(path.to_path_buf());
    let transform = transform.as_ref().unwrap_or_else(|| item_transform());
    let (items, report) = DatasetImporter::import_with(&cfg, &source, None, transform)?;
    report.warn();
    Ok(items)
}

// ============================================================================
// Section 1: Dataset Import & Canonicalization (`DatasetImporter`)
// ============================================================================

/// Input data origin for `lemmata dataset import`.
#[derive(Debug, Clone)]
pub enum ImportSource {
    File(PathBuf),
    Directory {
        path: PathBuf,
        recursive: bool,
        extensions: Option<Vec<String>>,
    },
    HuggingFace {
        repo_id: String,
        subset: Option<String>,
        split: Option<String>,
        revision: Option<String>,
        cache_dir: Option<PathBuf>,
        dry_run: bool,
    },
}

/// Configuration for `lemmata dataset import`.
#[derive(Debug, Clone, Default)]
pub struct ImportConfig {
    pub schema: Option<BTreeMap<String, Question>>,
    pub id_col: Option<String>,
    pub text_col: Option<String>,
    pub state_cols: Vec<String>,
    pub meta_cols: Vec<String>,
    /// Explicit mapping `question_id -> source_column_name`.
    pub label_map: BTreeMap<String, String>,
    /// Explicit value remapping `question_id -> (lowercase_raw_value -> canonical_value)`.
    pub value_map: BTreeMap<String, BTreeMap<String, String>>,
    /// Map integer `ClassLabel` indices (`0..K-1`) to schema choice option keys in schema order.
    pub int_labels_from_schema: bool,
    /// Additive integer/float offset applied to `score` ground-truth targets (e.g. `-1` for `1..5 -> 0..4`).
    pub score_offset: i64,
    /// Delimiter splitting string multi-label targets into JSON arrays (e.g. `';'` or `'|'`).
    pub multi_label_sep: Option<char>,
    /// Normalize line endings, strip BOM/NULs, and compose common decomposed accents.
    pub normalize_nfc: bool,
    /// Compatibility composition too (NFKC), which writes full-width letters and ligatures plainly.
    pub normalize_nfkc: bool,
    /// Take out zero-width and control characters.
    pub strip_invisible: bool,
    /// Turn HTML into text.
    pub strip_html: bool,
    /// Strip quoted email reply headers, `>` quote lines, signatures, and legal disclaimers.
    pub clean_email: bool,
    /// Drop records whose model-visible `state` is blank.
    pub drop_empty: bool,
    /// Fail immediately on malformed rows, duplicate IDs, or out-of-domain schema targets.
    pub strict: bool,
}

impl ImportConfig {
    /// For a command that only reads data: the schema tells the labels from the inputs.
    pub(crate) fn reading(questions: Option<&BTreeMap<String, Question>>) -> Self {
        Self {
            schema: questions.filter(|q| !q.is_empty()).cloned(),
            ..Self::default()
        }
    }
}

/// Per-split summary emitted in `ImportReport::split_outputs` when `--hf` keeps official splits
/// separate instead of merging them into one file.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SplitImportSummary {
    pub output_path: Option<String>,
    pub output_sha256: Option<String>,
    pub item_set_digest: String,
    pub items: usize,
}

/// Summary report emitted by `DatasetImporter::import`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ImportReport {
    pub source_description: String,
    pub output_path: Option<String>,
    pub output_sha256: Option<String>,
    pub item_set_digest: String,
    pub total_rows_read: usize,
    pub imported_items: usize,
    pub labeled_items: usize,
    pub dropped_empty: usize,
    pub skipped_malformed: usize,
    pub deduplicated_ids: usize,
    pub dry_run_command: Option<String>,
    pub warnings: Vec<String>,
    /// Per-split output summaries when `--hf` yields multiple official splits (`train`, `val`, `test`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub split_outputs: BTreeMap<String, SplitImportSummary>,
    /// `--trajectory-format` / `--preprocessor` applied to the items (`null` if neither).
    pub preprocessor: Option<PreprocessorRecord>,
    /// Labels whose byte offsets do not fit the cleaned text. A command must not write these.
    #[serde(skip)]
    pub(crate) wrong_offsets: Vec<String>,
}

impl ImportReport {
    /// For a command that writes the items.
    fn refuse_wrong_offsets(&self) -> Result<()> {
        match self.wrong_offsets.first() {
            Some(first) => bail!("{first} ({} such label(s))", self.wrong_offsets.len()),
            None => Ok(()),
        }
    }

    /// For a command that shows no report.
    pub(crate) fn warn(&self) {
        for warning in &self.warnings {
            warn(warning);
        }
    }
}

/// Parse repeatable `KEY=VALUE` CLI flags (e.g., `--label-map department=category`).
pub fn parse_key_val_pairs(specs: &[String]) -> Result<BTreeMap<String, String>> {
    let mut map = BTreeMap::new();
    for raw in specs {
        let Some((k, v)) = raw.split_once('=') else {
            bail!("Invalid mapping '{raw}'. Expected format: <question_id>=<column_name>");
        };
        let k = k.trim();
        let v = v.trim();
        if k.is_empty() || v.is_empty() {
            bail!("Invalid mapping '{raw}': key and column name must be non-empty");
        }
        map.insert(k.to_string(), v.to_string());
    }
    Ok(map)
}

/// Parse repeatable `QID:RAW=CANONICAL` CLI flags (e.g., `--value-map department:fin=billing`).
pub fn parse_value_map_specs(
    specs: &[String],
) -> Result<BTreeMap<String, BTreeMap<String, String>>> {
    let mut out: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    for raw in specs {
        let Some((lhs, canon)) = raw.split_once('=') else {
            bail!("Invalid --value-map '{raw}'. Expected format: <question_id>:<raw>=<canonical>");
        };
        let Some((qid, raw_val)) = lhs.split_once(':') else {
            bail!("Invalid --value-map '{raw}'. Expected '<question_id>:<raw>=<canonical>'");
        };
        let qid = qid.trim();
        let raw_val = raw_val.trim().to_lowercase();
        let canon = canon.trim();
        if qid.is_empty() || raw_val.is_empty() || canon.is_empty() {
            bail!("Invalid --value-map '{raw}': components must be non-empty");
        }
        out.entry(qid.to_string())
            .or_default()
            .insert(raw_val, canon.to_string());
    }
    Ok(out)
}

/// Sanitizes an arbitrary remote split name into a safe single-component ASCII filename stem
/// (`[a-z0-9_-]`), preventing path traversal or directory escape.
fn sanitize_hf_split_name(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut last_sep = false;
    for ch in raw.trim().chars() {
        let lc = ch.to_ascii_lowercase();
        if lc.is_ascii_alphanumeric() || lc == '-' {
            out.push(lc);
            last_sep = false;
        } else if !last_sep {
            out.push('_');
            last_sep = true;
        }
    }
    let trimmed = out.trim_matches(|c| c == '_' || c == '-');
    if trimmed.is_empty() || trimmed == "." || trimmed == ".." {
        "split".to_string()
    } else {
        trimmed.to_string()
    }
}

fn canonical_hf_split_name(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "validation" | "val" | "dev" => "val".to_string(),
        "train" => "train".to_string(),
        "test" => "test".to_string(),
        "cal" => "cal".to_string(),
        other => sanitize_hf_split_name(other),
    }
}

/// Output file path for an individual official HF split when multiple splits are present.
fn hf_split_output_path(base: &Path, split: &str) -> (PathBuf, bool) {
    let safe_split = sanitize_hf_split_name(split);
    let ext = base
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    let is_jsonl_file = !base.is_dir() && matches!(ext.as_deref(), Some("jsonl" | "ndjson"));
    if is_jsonl_file {
        let stem = base.file_stem().and_then(|s| s.to_str()).unwrap_or("data");
        let ext = base.extension().and_then(|s| s.to_str()).unwrap_or("jsonl");
        (
            base.with_file_name(format!("{stem}.{safe_split}.{ext}")),
            true,
        )
    } else {
        (base.join(format!("{safe_split}.jsonl")), false)
    }
}

pub struct DatasetImporter;

impl DatasetImporter {
    /// Import and canonicalize records from `source` according to `config`, optionally writing
    /// canonical JSONL to `output_path`.
    pub fn import(
        config: &ImportConfig,
        source: &ImportSource,
        output_path: Option<&Path>,
    ) -> Result<(Vec<DataItem>, ImportReport)> {
        Self::import_with(config, source, output_path, item_transform())
    }

    /// Stream-import records from `source` without holding all `DataItem`s in memory.
    pub fn import_streaming(
        config: &ImportConfig,
        source: &ImportSource,
        output_path: Option<&Path>,
    ) -> Result<ImportReport> {
        let (_, report) = Self::import_impl(config, source, output_path, item_transform(), false)?;
        Ok(report)
    }

    /// [`Self::import`] with `transform` in place of `--trajectory-format`/`--preprocessor`.
    pub fn import_with(
        config: &ImportConfig,
        source: &ImportSource,
        output_path: Option<&Path>,
        transform: &ItemTransform,
    ) -> Result<(Vec<DataItem>, ImportReport)> {
        Self::import_impl(config, source, output_path, transform, true)
    }

    fn import_impl(
        config: &ImportConfig,
        source: &ImportSource,
        output_path: Option<&Path>,
        transform: &ItemTransform,
        collect_items: bool,
    ) -> Result<(Vec<DataItem>, ImportReport)> {
        let mut report = ImportReport::default();
        let mut hf_class_labels: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let is_hf = matches!(source, ImportSource::HuggingFace { .. });

        // A Hub file goes by the name of its split, and any other by its own.
        let files: Vec<(PathBuf, Option<String>)> = match source {
            ImportSource::File(p) => {
                report.source_description = p.display().to_string();
                vec![(p.clone(), None)]
            }
            ImportSource::Directory {
                path,
                recursive,
                extensions,
            } => {
                if !path.exists() || !path.is_dir() {
                    bail!("Input directory does not exist: {}", path.display());
                }
                report.source_description = path.display().to_string();
                let rows = ROW_EXTENSIONS.map(String::from);
                let allowed = extensions.as_deref().unwrap_or(&rows);
                let files = collect_sorted_files(path, *recursive, allowed, &mut report.warnings)?;
                files.into_iter().map(|f| (f, None)).collect()
            }
            ImportSource::HuggingFace {
                repo_id,
                subset,
                split,
                revision,
                cache_dir,
                dry_run,
            } => {
                report.source_description = format!("hf://datasets/{repo_id}");
                let (files, class_map, dry_cmd) = download_hf_dataset(
                    repo_id,
                    subset.as_deref(),
                    split.as_deref(),
                    revision.as_deref(),
                    cache_dir.as_deref(),
                    *dry_run,
                    &mut report.warnings,
                )?;
                if let Some(cmd_str) = dry_cmd {
                    report.dry_run_command = Some(cmd_str);
                    return Ok((Vec::new(), report));
                }
                hf_class_labels = class_map;
                files
            }
        };

        // Check whether `--hf` returned multiple distinct official splits (`train`, `val`, `test`).
        let mut hf_groups: BTreeMap<String, Vec<(PathBuf, String)>> = BTreeMap::new();
        if is_hf {
            for (path, split) in &files {
                let raw_tag = split.as_deref().unwrap_or("train");
                let canon = canonical_hf_split_name(raw_tag);
                hf_groups
                    .entry(canon)
                    .or_default()
                    .push((path.clone(), raw_tag.to_string()));
            }
        }
        if is_hf && hf_groups.len() > 1 {
            return Self::import_hf_splits(
                config,
                &hf_groups,
                hf_class_labels,
                report,
                output_path,
                transform,
                collect_items,
            );
        }

        if let Some(out) = output_path.filter(|out| out.is_file())
            && files.iter().any(|(file, _)| same_file(file, out))
        {
            bail!(
                "--output would replace {}, which this import reads. Choose another path.",
                out.display()
            );
        }

        let effective_transform = match source {
            ImportSource::File(path) => transform.for_file(path)?,
            _ => transform.clone(),
        };

        let mut loader = Loader::new(config, files.len() > 1);
        loader.class_labels = hf_class_labels;
        loader.report = report;

        let mut all_items = Vec::new();
        let mut all_digests: Vec<[u8; 32]> = Vec::new();
        let mut imported_count = 0usize;

        let mut write_stream =
            |writer: &mut Option<HashingWriter<&mut BufWriter<File>>>| -> Result<()> {
                for (path, split) in &files {
                    let (stem, uri, place) = match split {
                        Some(split) => (
                            split.clone(),
                            format!("{}/{split}", loader.report.source_description),
                            path.display().to_string(),
                        ),
                        None => {
                            let (name, _) = unpacked(path);
                            let stem = name
                                .file_stem()
                                .and_then(|s| s.to_str())
                                .unwrap_or("item")
                                .to_string();
                            let place = path.display().to_string();
                            (stem, place.clone(), place)
                        }
                    };
                    loader.stream_file(path, &stem, &uri, &place, &mut |batch| {
                        let batch = effective_transform.apply(batch)?;
                        let batch_digests: Vec<[u8; 32]> =
                            batch.par_iter().map(compute_item_digest_bytes).collect();
                        imported_count += batch.len();
                        all_digests.extend(batch_digests);
                        if let Some(hw) = writer.as_mut() {
                            let serialized: Vec<Vec<u8>> = batch
                                .par_iter()
                                .map(|it| -> Result<Vec<u8>> {
                                    let mut buf = serde_json::to_vec(it)?;
                                    buf.push(b'\n');
                                    Ok(buf)
                                })
                                .collect::<Result<_>>()?;
                            for line in serialized {
                                hw.write_all(&line)?;
                            }
                        }
                        if collect_items {
                            all_items.extend(batch);
                        }
                        Ok(())
                    })?;
                }
                if writer.is_some() {
                    loader.report.refuse_wrong_offsets()?;
                }
                Ok(())
            };

        let mut out_sha = None;
        if let Some(out) = output_path {
            if let Some(parent) = out.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            let write_res = write_file_atomic_or_direct(out, |buf_writer| {
                let mut hw = Some(HashingWriter::new(buf_writer));
                write_stream(&mut hw)?;
                out_sha = Some(hw.take().unwrap().finish_hex()?);
                Ok(())
            });
            loader.report.refuse_wrong_offsets()?;
            write_res?;
        } else {
            let mut none_writer = None;
            write_stream(&mut none_writer)?;
        }

        let mut report = loader.report;
        report.preprocessor = transform.record();
        report.imported_items = imported_count;
        report.item_set_digest = merkle_hex_from_digests(all_digests);
        if let Some(out) = output_path {
            report.output_path = Some(out.display().to_string());
            report.output_sha256 = out_sha;
        }
        Ok((all_items, report))
    }

    /// Imports multi-split Hugging Face datasets into separate per-split files instead of merging
    /// official `train`/`val`/`test` splits together.
    fn import_hf_splits(
        config: &ImportConfig,
        hf_groups: &BTreeMap<String, Vec<(PathBuf, String)>>,
        hf_class_labels: ClassLabelMap,
        mut report: ImportReport,
        output_path: Option<&Path>,
        transform: &ItemTransform,
        collect_items: bool,
    ) -> Result<(Vec<DataItem>, ImportReport)> {
        let mut all_items = Vec::new();
        let mut all_digests: Vec<[u8; 32]> = Vec::new();
        let mut total_imported = 0usize;
        let mut wrote_sibling_files = false;
        let mut written_paths = Vec::new();
        let mut split_names = Vec::new();

        for (canon_split, split_files) in hf_groups {
            split_names.push(canon_split.clone());
            let split_out = output_path.map(|base| {
                let (p, sibling) = hf_split_output_path(base, canon_split);
                if sibling {
                    wrote_sibling_files = true;
                }
                p
            });
            if let Some(ref out) = split_out
                && out.is_file()
                && split_files.iter().any(|(file, _)| same_file(file, out))
            {
                bail!(
                    "--output would replace {}, which this import reads. Choose another path.",
                    out.display()
                );
            }

            let mut loader = Loader::new(config, true);
            loader.class_labels = hf_class_labels.clone();
            loader.report.source_description = report.source_description.clone();
            let mut split_digests: Vec<[u8; 32]> = Vec::new();
            let mut split_count = 0usize;

            let mut run_split =
                |writer: &mut Option<HashingWriter<&mut BufWriter<File>>>| -> Result<()> {
                    for (path, raw_tag) in split_files {
                        let uri = format!("{}/{raw_tag}", report.source_description);
                        let place = path.display().to_string();
                        loader.stream_file(path, raw_tag, &uri, &place, &mut |batch| {
                            let batch = transform.apply(batch)?;
                            let digests: Vec<[u8; 32]> =
                                batch.par_iter().map(compute_item_digest_bytes).collect();
                            split_count += batch.len();
                            split_digests.extend(digests);
                            if let Some(hw) = writer.as_mut() {
                                let serialized: Vec<Vec<u8>> = batch
                                    .par_iter()
                                    .map(|it| -> Result<Vec<u8>> {
                                        let mut buf = serde_json::to_vec(it)?;
                                        buf.push(b'\n');
                                        Ok(buf)
                                    })
                                    .collect::<Result<_>>()?;
                                for line in serialized {
                                    hw.write_all(&line)?;
                                }
                            }
                            if collect_items {
                                all_items.extend(batch);
                            }
                            Ok(())
                        })?;
                    }
                    if writer.is_some() {
                        loader.report.refuse_wrong_offsets()?;
                    }
                    Ok(())
                };

            let mut split_sha = None;
            if let Some(ref out) = split_out {
                if let Some(parent) = out.parent()
                    && !parent.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(parent)?;
                }
                let write_res = write_file_atomic_or_direct(out, |buf_writer| {
                    let mut hw = Some(HashingWriter::new(buf_writer));
                    run_split(&mut hw)?;
                    split_sha = Some(hw.take().unwrap().finish_hex()?);
                    Ok(())
                });
                loader.report.refuse_wrong_offsets()?;
                write_res?;
                written_paths.push(out.display().to_string());
            } else {
                let mut none_writer = None;
                run_split(&mut none_writer)?;
            }

            report.total_rows_read += loader.report.total_rows_read;
            report.labeled_items += loader.report.labeled_items;
            report.dropped_empty += loader.report.dropped_empty;
            report.skipped_malformed += loader.report.skipped_malformed;
            report.deduplicated_ids += loader.report.deduplicated_ids;
            report.warnings.extend(loader.report.warnings);
            report.wrong_offsets.extend(loader.report.wrong_offsets);

            total_imported += split_count;
            all_digests.extend_from_slice(&split_digests);
            report.split_outputs.insert(
                canon_split.clone(),
                SplitImportSummary {
                    output_path: split_out.as_ref().map(|p| p.display().to_string()),
                    output_sha256: split_sha,
                    item_set_digest: merkle_hex_from_digests(split_digests),
                    items: split_count,
                },
            );
        }

        report.preprocessor = transform.record();
        report.imported_items = total_imported;
        report.item_set_digest = merkle_hex_from_digests(all_digests);
        if let Some(out) = output_path {
            if wrote_sibling_files {
                report.warnings.push(format!(
                    "Kept official Hugging Face splits separate ({}) instead of merging into {}: wrote {}",
                    split_names.join(", "),
                    out.display(),
                    written_paths.join(", ")
                ));
            } else {
                report.output_path = Some(out.display().to_string());
            }
        }
        Ok((all_items, report))
    }

    fn build_import_table(report: &ImportReport) -> (crate::ui::term::Report, Vec<String>) {
        use crate::ui::term::{self, Column, Report, Table, Verdict};

        let mut table = Table::new([Column::left("Field"), Column::left("Value")]);
        table.row(["Source", &report.source_description]);
        if let Some(cmd) = &report.dry_run_command {
            table.row(["Dry-run command", cmd]);
            return (
                Report::status(Verdict::Pass, "Dataset import (dry run).").table(table),
                Vec::new(),
            );
        }
        table.row(["Rows read", &term::fmt_count(report.total_rows_read as u64)]);
        table.row([
            "Imported items",
            &term::fmt_count(report.imported_items as u64),
        ]);
        table.row([
            "Labeled items",
            &term::fmt_count(report.labeled_items as u64),
        ]);
        if report.dropped_empty > 0 {
            table.row([
                "Dropped empty",
                &term::fmt_count(report.dropped_empty as u64),
            ]);
        }
        if report.skipped_malformed > 0 {
            table.row([
                "Skipped malformed",
                &term::fmt_count(report.skipped_malformed as u64),
            ]);
        }
        if report.deduplicated_ids > 0 {
            table.row([
                "Re-keyed duplicates",
                &term::fmt_count(report.deduplicated_ids as u64),
            ]);
        }
        let digest_short: String = report.item_set_digest.chars().take(16).collect();
        table.row(["Digest", &digest_short]);
        if !report.split_outputs.is_empty() {
            for (split, info) in &report.split_outputs {
                let target = info.output_path.as_deref().unwrap_or("(in-memory)");
                table.row([
                    format!("Split ({split})"),
                    format!("{} items -> {target}", term::fmt_count(info.items as u64)),
                ]);
            }
        } else if let Some(out) = &report.output_path {
            table.row(["Output", out]);
        }

        let headline = match &report.output_path {
            Some(out) => format!(
                "Imported {} items ({} labeled) -> {out}.",
                term::fmt_count(report.imported_items as u64),
                term::fmt_count(report.labeled_items as u64)
            ),
            None => format!(
                "Imported {} items ({} labeled).",
                term::fmt_count(report.imported_items as u64),
                term::fmt_count(report.labeled_items as u64)
            ),
        };
        let rep = Report::status(Verdict::Pass, headline).table(table);
        let mut seen = BTreeSet::new();
        let mut warnings = Vec::new();
        for w in &report.warnings {
            let cleaned = clean(w);
            if seen.insert(cleaned.clone()) {
                warnings.push(cleaned);
            }
        }
        (rep, warnings)
    }

    pub fn format_table(report: &ImportReport) -> String {
        let (rep, warnings) = Self::build_import_table(report);
        let color = crate::ui::term::ColorMode::for_stdout();
        let mut out = rep.render(color);
        if !warnings.is_empty() {
            out.push('\n');
            for w in warnings {
                out.push_str(&crate::ui::term::warn(&w, color));
                out.push('\n');
            }
        }
        out
    }

    /// Prints results to `stdout` and deduplicated warnings to `stderr`.
    pub fn print_table(report: &ImportReport) -> std::io::Result<()> {
        let (rep, warnings) = Self::build_import_table(report);
        rep.print()?;
        for w in warnings {
            crate::ui::term::eprint_warn(&w);
        }
        Ok(())
    }
}

/// Turns the rows of files, or the lines of stdin, into items. Every command reads its data through
/// this, so a file gives all of them the same ids, texts, and labels.
pub(crate) struct Loader<'a> {
    config: &'a ImportConfig,
    /// Then a bare number names a row only together with its file.
    several_files: bool,
    /// Names for the classes of a file that does not name its own.
    class_labels: ClassLabelMap,
    seen_ids: HashSet<Box<str>>,
    dup_counts: HashMap<Box<str>, usize>,
    pub(crate) report: ImportReport,
}

impl<'a> Loader<'a> {
    pub(crate) fn new(config: &'a ImportConfig, several_files: bool) -> Self {
        Self {
            config,
            several_files,
            class_labels: BTreeMap::new(),
            seen_ids: HashSet::new(),
            dup_counts: HashMap::new(),
            report: ImportReport::default(),
        }
    }

    /// The items of the file at `path`.
    pub(crate) fn read_file(&mut self, path: &Path) -> Result<Vec<DataItem>> {
        let (name, _) = unpacked(path);
        let stem = name.file_stem().and_then(|s| s.to_str()).unwrap_or("item");
        let place = path.display().to_string();
        let mut items = Vec::new();
        self.stream_file(path, stem, &place, &place, &mut |batch| {
            items.extend(batch);
            Ok(())
        })?;
        Ok(items)
    }

    /// Streams `path` in parallel batches, passing each canonicalized batch to `on_batch`.
    pub(crate) fn stream_file(
        &mut self,
        path: &Path,
        stem: &str,
        uri: &str,
        place: &str,
        on_batch: &mut dyn FnMut(Vec<DataItem>) -> Result<()>,
    ) -> Result<Option<String>> {
        self.stream_file_inner(path, stem, uri, place, false, on_batch)
    }

    pub(crate) fn stream_file_with_sha(
        &mut self,
        path: &Path,
        stem: &str,
        uri: &str,
        place: &str,
        on_batch: &mut dyn FnMut(Vec<DataItem>) -> Result<()>,
    ) -> Result<Option<String>> {
        self.stream_file_inner(path, stem, uri, place, true, on_batch)
    }

    fn stream_file_inner(
        &mut self,
        path: &Path,
        stem: &str,
        uri: &str,
        place: &str,
        hash_raw: bool,
        on_batch: &mut dyn FnMut(Vec<DataItem>) -> Result<()>,
    ) -> Result<Option<String>> {
        let config = self.config;
        let prefix = self.several_files.then_some(stem);
        let mut total_in_file = 0usize;
        let mut skipped: Vec<usize> = Vec::new();
        let mut reasons: Vec<String> = Vec::new();
        let mut renamed = 0usize;
        let mut merged_notes = LabelNotes::default();
        let mut nodes_resolved = !config.schema.as_ref().is_some_and(is_taxonomy);
        let base_class_labels = self.class_labels.clone();

        let meta = stream_raw_file_chunks(
            path,
            config.strict,
            &|json| serde_json::from_str(json),
            hash_raw,
            Some("Reading"),
            &mut |chunk| {
                let mut class_labels = base_class_labels.clone();
                class_labels.extend(chunk.class_labels);
                if !nodes_resolved {
                    let records = chunk.rows.iter().filter_map(|(_, r)| r.as_ref().ok());
                    merged_notes.nodes = columns_of_nodes(records, config, &class_labels);
                    nodes_resolved = true;
                }
                let row_base = chunk.row_offset;
                let unnamed = chunk.unnamed;

                // Step 1 (sequential, lightweight): extract id/labels/state with one shared
                // `LabelNotes` so every file-level column/conflict warning stays exact.
                let mut extracted = Vec::with_capacity(chunk.rows.len());
                for (local_i, (line, record)) in chunk.rows.into_iter().enumerate() {
                    total_in_file += 1;
                    self.report.total_rows_read += 1;
                    let row = row_base + local_i;
                    let default_id = match unnamed {
                        RowName::Line => format!("{stem}:{}", line - 1),
                        RowName::Row => format!("{stem}:{row}"),
                        RowName::File => stem.to_string(),
                    };
                    match record.map_err(anyhow::Error::msg).and_then(|record| {
                        extract_record(
                            record,
                            &default_id,
                            prefix,
                            uri,
                            config,
                            &class_labels,
                            &mut merged_notes,
                        )
                    }) {
                        Ok(rec) => extracted.push((line, rec)),
                        Err(e) => {
                            let reason = format!("{place}:{line}: {e:#}");
                            if config.strict {
                                bail!("{reason}");
                            }
                            if reasons.len() < 5 {
                                reasons.push(reason);
                            }
                            skipped.push(line);
                        }
                    }
                }

                // Step 2 (parallel across all cores): sanitize text, adjust/validate span offsets,
                // and check blank states.
                let finalized: Vec<(usize, Result<FinalizedRecord>)> = extracted
                    .into_par_iter()
                    .map(|(line, rec)| (line, finalize_extracted_record(rec, config)))
                    .collect();

                // Step 3 (sequential): merge notes, deduplicate IDs in deterministic input order.
                let mut batch_items = Vec::with_capacity(finalized.len());
                for (line, result) in finalized {
                    match result {
                        Ok(fin) => {
                            merged_notes.wrong_offsets.extend(fin.wrong_offsets);
                            for bad in fin.bad_labels {
                                merged_notes.add_bad_label(bad);
                            }
                            let Some(mut item) = fin.item else {
                                self.report.dropped_empty += 1;
                                continue;
                            };
                            let id = item.id.clone();
                            while self.seen_ids.contains(item.id.as_str()) {
                                if config.strict {
                                    bail!("Duplicate item id '{id}' encountered in {place}");
                                }
                                let count = self
                                    .dup_counts
                                    .entry(id.clone().into_boxed_str())
                                    .or_default();
                                *count += 1;
                                item.id = format!("{id}#{count}");
                            }
                            renamed += usize::from(item.id != id);
                            self.seen_ids.insert(item.id.clone().into_boxed_str());
                            if item.ground_truth.as_ref().is_some_and(|gt| !gt.is_empty()) {
                                self.report.labeled_items += 1;
                            }
                            batch_items.push(item);
                        }
                        Err(e) => {
                            let reason = format!("{place}:{line}: {e:#}");
                            if config.strict {
                                bail!("{reason}");
                            }
                            if reasons.len() < 5 {
                                reasons.push(reason);
                            }
                            skipped.push(line);
                        }
                    }
                }
                if !batch_items.is_empty() {
                    on_batch(batch_items)?;
                }
                Ok(())
            },
        )?;

        if total_in_file == 0 {
            self.report.warnings.push(format!("{place}: no rows"));
        }
        self.report.skipped_malformed += skipped.len();
        if !skipped.is_empty() {
            self.report.warnings.push(format!(
                "{place}: skipped {} row(s), at line {}",
                skipped.len(),
                line_ranges(&skipped)
            ));
            self.report.warnings.append(&mut reasons);
        }
        self.report.warnings.extend(merged_notes.warnings(place));
        let wrong = merged_notes
            .wrong_offsets
            .iter()
            .map(|w| format!("{place}, {w}"));
        self.report.wrong_offsets.extend(wrong);
        let of_file = meta.warnings.iter().map(|w| format!("{place}: {w}"));
        self.report.warnings.extend(of_file);
        if renamed > 0 {
            self.report.deduplicated_ids += renamed;
            self.report.warnings.push(format!(
                "{place}: {renamed} row(s) had the id of an earlier row, and got `#1`, `#2`, and so on after it"
            ));
        }
        Ok(meta.raw_sha256)
    }

    /// The items of `file`. `stem` names the rows that have no id, `uri` is where the items come
    /// from, and `place` is what a message calls the file.
    pub(crate) fn add(
        &mut self,
        file: RawFile,
        stem: &str,
        uri: &str,
        place: &str,
    ) -> Result<Vec<DataItem>> {
        let (config, report) = (self.config, &mut self.report);
        if file.rows.is_empty() {
            report.warnings.push(format!("{place}: no rows"));
        }
        // Another file can number the same classes in another order.
        let mut class_labels = self.class_labels.clone();
        class_labels.extend(file.class_labels);
        let prefix = self.several_files.then_some(stem);
        let records = file.rows.iter().filter_map(|(_, row)| row.as_ref().ok());
        let mut notes = LabelNotes::default();
        notes.nodes = columns_of_nodes(records, config, &class_labels);
        let mut skipped: Vec<usize> = Vec::new();
        let mut reasons: Vec<String> = Vec::new();
        let mut renamed = 0;
        let mut items = Vec::with_capacity(file.rows.len());
        for (row, (line, record)) in file.rows.into_iter().enumerate() {
            report.total_rows_read += 1;
            let default_id = match file.unnamed {
                RowName::Line => format!("{stem}:{}", line - 1),
                RowName::Row => format!("{stem}:{row}"),
                RowName::File => stem.to_string(),
            };
            let result = record.map_err(anyhow::Error::msg).and_then(|record| {
                canonicalize_record(
                    record,
                    &default_id,
                    prefix,
                    uri,
                    config,
                    &class_labels,
                    &mut notes,
                )
            });
            match result {
                Ok(Some(mut item)) => {
                    let id = item.id.clone();
                    while self.seen_ids.contains(item.id.as_str()) {
                        if config.strict {
                            bail!("Duplicate item id '{id}' encountered in {place}");
                        }
                        let count = self
                            .dup_counts
                            .entry(id.clone().into_boxed_str())
                            .or_default();
                        *count += 1;
                        item.id = format!("{id}#{count}");
                    }
                    renamed += usize::from(item.id != id);
                    self.seen_ids.insert(item.id.clone().into_boxed_str());
                    if item.ground_truth.as_ref().is_some_and(|gt| !gt.is_empty()) {
                        report.labeled_items += 1;
                    }
                    items.push(item);
                }
                Ok(None) => report.dropped_empty += 1,
                Err(e) => {
                    let reason = format!("{place}:{line}: {e:#}");
                    if config.strict {
                        bail!("{reason}");
                    }
                    if reasons.len() < 5 {
                        reasons.push(reason);
                    }
                    skipped.push(line);
                }
            }
        }
        report.skipped_malformed += skipped.len();
        if !skipped.is_empty() {
            report.warnings.push(format!(
                "{place}: skipped {} row(s), at line {}",
                skipped.len(),
                line_ranges(&skipped)
            ));
            report.warnings.append(&mut reasons);
        }
        report.warnings.extend(notes.warnings(place));
        let wrong = notes.wrong_offsets.iter().map(|w| format!("{place}, {w}"));
        report.wrong_offsets.extend(wrong);
        let of_file = file.warnings.iter().map(|w| format!("{place}: {w}"));
        report.warnings.extend(of_file);
        if renamed > 0 {
            report.deduplicated_ids += renamed;
            report.warnings.push(format!(
                "{place}: {renamed} row(s) had the id of an earlier row, and got `#1`, `#2`, and so on after it"
            ));
        }
        Ok(items)
    }
}

/// Whether `value` holds a whole number that has no place in 64 bits, so JSON gave its nearest `f64`.
fn is_rounded(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Number(n) => {
            n.is_f64() && n.as_f64().is_some_and(|n| n.abs() >= i64::MAX as f64)
        }
        serde_json::Value::Array(list) => list.iter().any(is_rounded),
        serde_json::Value::Object(map) => map.values().any(is_rounded),
        _ => false,
    }
}

/// The formats that hold rows. Each but Parquet can also end in `.gz` or `.zst`.
pub(crate) const ROW_EXTENSIONS: [&str; 7] =
    ["jsonl", "ndjson", "json", "csv", "tsv", "parquet", "pq"];

/// The data files under `dir` with one of these extensions, sorted by name. What lemmata writes
/// beside the rows of a data set is left out. So is a `target` folder, which holds the output of a
/// build, and `warnings` gets its name.
pub(crate) fn collect_sorted_files(
    dir: &Path,
    recursive: bool,
    allowed_exts: &[String],
    warnings: &mut Vec<String>,
) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    let mut builds = Vec::new();
    // The last path is the next one to read.
    let mut paths = vec![dir.to_path_buf()];
    while let Some(path) = paths.pop() {
        let unreadable = || format!("Cannot read {}", path.display());
        let kind = match std::fs::metadata(&path) {
            // A link to nothing.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            kind => kind.with_context(unreadable)?,
        };
        if kind.is_file() && has_extension(&path, allowed_exts) {
            out.push(path);
            continue;
        }
        if !kind.is_dir() || (!recursive && path != dir) {
            continue;
        }
        let entries = std::fs::read_dir(&path).and_then(Iterator::collect);
        let mut entries: Vec<std::fs::DirEntry> = entries.with_context(unreadable)?;
        entries.sort_by_key(|e| std::cmp::Reverse(e.file_name()));
        for entry in entries {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            let path = entry.path();
            if name == "target" && path.is_dir() {
                builds.extend(recursive.then(|| path.display().to_string()));
            } else if !(name.starts_with('.')
                || name == "dataset_manifest.json"
                || name.ends_with(".rejected.jsonl")
                || [REPORT_FILE, CONFLICTS_FILE, SUSPECTS_FILE].contains(&&*name))
            {
                paths.push(path);
            }
        }
    }
    if !builds.is_empty() {
        warnings.push(format!(
            "{} not read: a folder named `target` is taken for the output of a build. If it holds data, give it another name",
            builds.join(", ")
        ));
    }
    Ok(out)
}

/// Whether the name of `path` ends in one of `extensions`, with or without `.gz` or `.zst` after it.
fn has_extension(path: &Path, extensions: &[String]) -> bool {
    [path, &unpacked(path).0].iter().any(|path| {
        let name = path.to_string_lossy().to_lowercase();
        let mut extensions = extensions.iter();
        extensions.any(|ext| name.ends_with(&format!(".{}", ext.to_lowercase())))
    })
}

type ClassLabelMap = BTreeMap<String, Vec<String>>;
type HfDownloadResult = (
    Vec<(PathBuf, Option<String>)>,
    ClassLabelMap,
    Option<String>,
);

fn download_hf_dataset(
    repo_id: &str,
    subset: Option<&str>,
    split: Option<&str>,
    revision: Option<&str>,
    cache_dir: Option<&Path>,
    dry_run: bool,
    warnings: &mut Vec<String>,
) -> Result<HfDownloadResult> {
    let sanitized = repo_id.replace(['/', '\\', ':'], "__");
    let target_dir = match cache_dir {
        Some(d) => d.join(&sanitized),
        None => crate::engine::cache::cache_dir()
            .join("hf_datasets")
            .join(&sanitized),
    };
    let effective_rev = revision.unwrap_or("refs/convert/parquet");
    let include_glob = match (subset, split) {
        (Some(sub), Some(sp)) if !sp.eq_ignore_ascii_case("all") => {
            Some(format!("{sub}/{sp}/*.parquet"))
        }
        (Some(sub), _) => Some(format!("{sub}/**/*.parquet")),
        (None, Some(sp)) if !sp.eq_ignore_ascii_case("all") => Some(format!("*{sp}*")),
        _ => None,
    };

    if dry_run {
        let bin =
            crate::model::HfCli::detect().map_or_else(|_| "hf".to_string(), |c| c.to_string());
        let mut cmd = format!(
            "{bin} download {repo_id} --repo-type dataset --revision {effective_rev} --local-dir {}",
            target_dir.display()
        );
        if let Some(inc) = &include_glob {
            cmd.push_str(&format!(" --include \"{inc}\""));
        }
        return Ok((Vec::new(), BTreeMap::new(), Some(cmd)));
    }

    let cli = crate::model::HfCli::detect()?;
    std::fs::create_dir_all(&target_dir)?;

    let run_dl = |rev: &str, inc: Option<&str>| -> bool {
        let mut cmd = cli.command();
        cmd.args([
            "download",
            repo_id,
            "--repo-type",
            "dataset",
            "--revision",
            rev,
            "--local-dir",
            &target_dir.display().to_string(),
        ]);
        if let Some(pattern) = inc {
            cmd.args(["--include", pattern]);
        }
        cmd.status().is_ok_and(|s| s.success())
    };

    let ok = if let Some(explicit_rev) = revision {
        run_dl(explicit_rev, include_glob.as_deref())
    } else if run_dl("refs/convert/parquet", include_glob.as_deref()) {
        true
    } else {
        warnings.push(format!(
            "Parquet branch `refs/convert/parquet` unavailable for {repo_id}; falling back to `main`"
        ));
        let fallback_inc = split
            .filter(|s| !s.eq_ignore_ascii_case("all"))
            .map(|s| format!("*{s}*"));
        run_dl("main", fallback_inc.as_deref())
    };

    if !ok {
        bail!("Failed to download Hugging Face dataset '{repo_id}' via `{cli} download`");
    }

    let class_labels = extract_hf_dataset_infos_labels(&target_dir);
    let all_files = collect_sorted_files(
        &target_dir,
        true,
        &ROW_EXTENSIONS.map(String::from),
        warnings,
    )?;
    let filtered: Vec<(PathBuf, Option<String>)> = all_files
        .into_iter()
        .filter(|p| {
            let fname = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_lowercase();
            fname != "dataset_infos.json" && fname != "dataset_info.json"
        })
        .filter(|p| {
            let rel = p
                .strip_prefix(&target_dir)
                .unwrap_or(p)
                .to_string_lossy()
                .to_lowercase();
            let sub_ok = subset.is_none_or(|sub| rel.contains(&sub.to_lowercase()));
            let split_ok = split
                .filter(|s| !s.eq_ignore_ascii_case("all"))
                .is_none_or(|sp| rel.contains(&sp.to_lowercase()));
            sub_ok && split_ok
        })
        .map(|p| {
            let prefix = infer_split_tag_from_path(&p);
            (p, prefix)
        })
        .collect();

    if filtered.is_empty() {
        bail!(
            "Downloaded '{repo_id}' into {}, but no matching data files were found",
            target_dir.display()
        );
    }

    Ok((filtered, class_labels, None))
}

fn infer_split_tag_from_path(path: &Path) -> Option<String> {
    for comp in path.components().rev() {
        let s = comp.as_os_str().to_string_lossy().to_lowercase();
        for known in ["train", "validation", "val", "dev", "test", "cal"] {
            if s == known
                || s.starts_with(&format!("{known}-"))
                || s.starts_with(&format!("{known}_"))
            {
                return Some(known.to_string());
            }
        }
    }
    path.file_stem()
        .and_then(|s| s.to_str())
        .map(|s| s.to_string())
}

fn extract_hf_dataset_infos_labels(dir: &Path) -> BTreeMap<String, Vec<String>> {
    let mut out = BTreeMap::new();
    for candidate in ["dataset_infos.json", "dataset_info.json"] {
        let p = dir.join(candidate);
        if let Ok(text) = std::fs::read_to_string(&p)
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&text)
        {
            collect_class_label_names(&val, &mut out);
        }
    }
    out
}

fn collect_class_label_names(val: &serde_json::Value, out: &mut BTreeMap<String, Vec<String>>) {
    if let serde_json::Value::Object(map) = val {
        for (k, v) in map {
            if let serde_json::Value::Object(inner) = v
                && inner.get("_type").and_then(|t| t.as_str()) == Some("ClassLabel")
                && let Some(serde_json::Value::Array(names)) = inner.get("names")
            {
                let labels: Vec<String> = names
                    .iter()
                    .filter_map(|n| n.as_str().map(|s| s.to_string()))
                    .collect();
                if !labels.is_empty() {
                    out.insert(k.clone(), labels);
                }
            }
            collect_class_label_names(v, out);
        }
    }
}

pub(crate) type RawRecord = serde_json::Map<String, serde_json::Value>;
/// A row's line in its file (its number, in a Parquet file or a JSON array), and its record or the
/// reason why it has none. No reader drops a row by itself: the loader counts and names them.
type RawRow = (usize, Result<RawRecord, String>);

/// A file as it was read.
#[derive(Default)]
pub(crate) struct RawFile {
    pub(crate) rows: Vec<RawRow>,
    pub(crate) class_labels: ClassLabelMap,
    unnamed: RowName,
    /// The lines of the rows that have fewer values than the header.
    pub(crate) short_rows: Vec<usize>,
    /// What the reader left out or changed.
    warnings: Vec<String>,
}

impl RawFile {
    fn warn_of_rounded_numbers(mut self) -> Self {
        let rows = self.rows.iter();
        let rounded = rows.filter(|(_, r)| r.as_ref().is_ok_and(|r| r.values().any(is_rounded)));
        let rounded: Vec<usize> = rounded.map(|(line, _)| *line).collect();
        if !rounded.is_empty() {
            self.warnings.push(format!(
                "{} row(s), at line {}, have a whole number of 20 digits or more. Only its first 16 or so are kept, and two ids can become the same. Write such numbers as text, in quotes",
                rounded.len(),
                line_ranges(&rounded)
            ));
        }
        self
    }
}

/// What a row without an id is called, after the name of its file.
#[derive(Default, Clone, Copy)]
pub(crate) enum RowName {
    /// By its line, or its place in a list.
    #[default]
    Line,
    /// By its place among the rows. A quoted CSV value can hold line breaks.
    Row,
    /// By the file alone, which is one document.
    File,
}

/// Reads a file by its extension, without `.gz` or `.zst`, via the streaming chunk reader.
fn read_raw_file(path: &Path, strict: bool) -> Result<RawFile> {
    let mut rows = Vec::new();
    let mut class_labels = ClassLabelMap::new();
    let mut unnamed = RowName::Line;
    let meta = stream_raw_file_chunks(
        path,
        strict,
        &|json| serde_json::from_str(json),
        false,
        None,
        &mut |chunk| {
            unnamed = chunk.unnamed;
            class_labels.extend(chunk.class_labels);
            rows.extend(chunk.rows);
            Ok(())
        },
    )?;
    Ok(RawFile {
        rows,
        class_labels,
        unnamed,
        short_rows: meta.short_rows,
        warnings: meta.warnings,
    })
}

/// One streamed chunk of parsed records from [`stream_raw_file_chunks`].
pub(crate) struct RawChunk {
    pub(crate) rows: Vec<RawRow>,
    pub(crate) row_offset: usize,
    pub(crate) class_labels: ClassLabelMap,
    pub(crate) unnamed: RowName,
}

/// File-level summary emitted after streaming all chunks of a file.
pub(crate) struct StreamMeta {
    pub(crate) short_rows: Vec<usize>,
    pub(crate) warnings: Vec<String>,
    pub(crate) raw_sha256: Option<String>,
}

/// Reads one JSON value. `dataset doctor` has its own, which takes a bare `NaN`.
type ParseJson<'a> = &'a (dyn Fn(&str) -> serde_json::Result<serde_json::Value> + Sync);

/// Detects `,` vs `;` for a CSV sample, handling headers that mix `;` and `,`
/// (e.g. `id;text;team,notes`) without misdetecting valid RFC-4180 comma CSVs that contain
/// quoted semicolons. When `is_truncated` is true, trims any partial trailing line so a mid-row
/// 64 KiB boundary cannot distort row-consistency scores.
pub(crate) fn detect_csv_delimiter(
    sample: &[u8],
    is_truncated: bool,
) -> (u8, Option<&'static str>) {
    let trimmed = if is_truncated {
        match sample.iter().rposition(|&b| b == b'\n') {
            Some(pos) => &sample[..=pos],
            None => sample,
        }
    } else {
        sample
    };
    let count_unbalanced = |fields: &csv::ByteRecord| -> usize {
        fields
            .iter()
            .filter(|f| f.iter().filter(|&&b| b == b'"').count() % 2 == 1)
            .count()
    };
    let probe = |delimiter: u8| -> (usize, usize, usize, usize, usize) {
        let mut rdr = csv::ReaderBuilder::new()
            .delimiter(delimiter)
            .flexible(true)
            .from_reader(trimmed);
        let Ok(hdr) = rdr.byte_headers() else {
            return (0, 0, 0, 0, 0);
        };
        let header_cols = hdr.len();
        if header_cols <= 1 {
            return (header_cols, 0, 0, 0, 0);
        }
        let hdr_unbalanced = count_unbalanced(hdr);
        let mut row_unbalanced = 0usize;
        let mut consistent = 0usize;
        let mut total = 0usize;
        for rec in rdr.byte_records().take(20).flatten() {
            if rec.iter().all(|f| f.iter().all(u8::is_ascii_whitespace)) {
                continue;
            }
            total += 1;
            row_unbalanced += count_unbalanced(&rec);
            if rec.len() == header_cols {
                consistent += 1;
            }
        }
        (
            header_cols,
            consistent,
            total,
            hdr_unbalanced,
            row_unbalanced,
        )
    };
    let (comma_cols, comma_ok, comma_total, comma_hdr_unbal, comma_row_unbal) = probe(b',');
    let (semi_cols, semi_ok, semi_total, semi_hdr_unbal, semi_row_unbal) = probe(b';');

    if comma_cols == 1 && semi_cols > 1 {
        return (
            b';',
            Some("the header has `;` and no `,` between its columns, so `;` separates them"),
        );
    }
    if semi_cols > 1 {
        let comma_unbal = comma_hdr_unbal + comma_row_unbal;
        let semi_unbal = semi_hdr_unbal + semi_row_unbal;
        let semi_more_consistent = if semi_total > 0 && comma_total > 0 {
            semi_ok * comma_total > comma_ok * semi_total
        } else {
            semi_ok > comma_ok
        };
        let same_consistency = if semi_total > 0 && comma_total > 0 {
            semi_ok * comma_total == comma_ok * semi_total
        } else {
            semi_ok == comma_ok
        };
        if comma_cols > 1
            && comma_ok == comma_total
            && comma_unbal == 0
            && (semi_hdr_unbal > 0 || (semi_unbal > 0 && !semi_more_consistent))
        {
            return (b',', None);
        }
        let pick_semi = if semi_total > 0 || comma_total > 0 {
            (semi_hdr_unbal == 0 && semi_more_consistent)
                || (semi_unbal < comma_unbal && (semi_more_consistent || same_consistency))
                || (semi_unbal <= comma_unbal
                    && (semi_more_consistent || (same_consistency && semi_cols > comma_cols)))
        } else {
            semi_hdr_unbal <= comma_hdr_unbal && semi_cols > comma_cols
        };
        if pick_semi {
            return (
                b';',
                Some("the header and rows fit `;` better than `,`, so `;` separates them"),
            );
        }
    }
    (b',', None)
}

/// Streams a data file chunk-by-chunk (`.jsonl`, `.ndjson`, `.csv`, `.tsv`, `.parquet`, `.json`,
/// `.txt`, with optional `.gz`/`.zst`) without loading the whole file into memory.
pub(crate) fn stream_raw_file_chunks(
    path: &Path,
    strict: bool,
    parse: ParseJson,
    hash_raw: bool,
    progress_label: Option<&str>,
    on_chunk: &mut dyn FnMut(RawChunk) -> Result<()>,
) -> Result<StreamMeta> {
    if !path.exists() {
        bail!("Input file does not exist: {}", path.display());
    }
    let (name, packing) = unpacked(path);
    let format = name.extension().unwrap_or_default();
    let format = format.to_string_lossy().to_ascii_lowercase();
    let mut run = || -> Result<StreamMeta> {
        let file_len = std::fs::metadata(path)?.len();
        if packing.is_none() && file_len == 0 {
            let raw_sha256 = hash_raw.then(|| sha256_hex(b""));
            return Ok(StreamMeta {
                short_rows: Vec::new(),
                warnings: Vec::new(),
                raw_sha256,
            });
        }
        if matches!(format.as_str(), "parquet" | "pq") {
            if packing.is_some() {
                bail!("a Parquet file is compressed inside. Expand this one first");
            }
            let raw_sha256 = if hash_raw {
                Some(file_sha256_hex(path)?)
            } else {
                None
            };
            let mut meta = stream_parquet_chunks(path, on_chunk)?;
            meta.raw_sha256 = raw_sha256;
            return Ok(meta);
        }

        let pb = progress_label.map(|lbl| bytes_progress(file_len, lbl));
        let (mut reader, raw_hasher) = open_data_stream(path, packing, hash_raw, pb.clone())?;

        // Peek up to 64 KiB to inspect BOM, encoding header, CSV delimiter, or JSONL-in-.json.
        let mut head = Vec::with_capacity(64 * 1024);
        let mut tmp = [0u8; 8192];
        while head.len() < 64 * 1024 {
            let n = reader.read(&mut tmp)?;
            if n == 0 {
                break;
            }
            head.extend_from_slice(&tmp[..n]);
        }
        if head.starts_with(b"\xFF\xFE") || head.starts_with(b"\xFE\xFF") {
            bail!("the text is UTF-16. Convert it first: `iconv -f UTF-16 -t UTF-8`");
        }
        let start_at = if head.starts_with(b"\xEF\xBB\xBF") {
            3
        } else {
            0
        };
        let head_slice = &head[start_at..];

        let looks_like_jsonl = |sample: &[u8]| -> bool {
            let text = String::from_utf8_lossy(sample);
            let mut non_empty = text.lines().filter(|l| !l.trim().is_empty());
            let Some(first) = non_empty.next() else {
                return false;
            };
            let Some(_) = non_empty.next() else {
                return false;
            };
            parse(first).is_ok_and(|row| row.is_object())
        };

        let meta = match format.as_str() {
            "jsonl" | "ndjson" => {
                let chained =
                    BufReader::with_capacity(256 * 1024, Cursor::new(head_slice).chain(reader));
                stream_jsonl_chunks(chained, parse, on_chunk)?
            }
            "csv" => {
                let is_truncated = head.len() >= 64 * 1024;
                let (delimiter, delim_warn) = detect_csv_delimiter(head_slice, is_truncated);
                let chained = Cursor::new(head_slice).chain(reader);
                let mut m = stream_delimited_chunks(chained, delimiter, strict, on_chunk)?;
                if let Some(note) = delim_warn {
                    m.warnings.push(note.to_string());
                }
                m
            }
            "tsv" => {
                let chained = Cursor::new(head_slice).chain(reader);
                stream_delimited_chunks(chained, b'\t', strict, on_chunk)?
            }
            _ if looks_like_jsonl(head_slice) => {
                let chained =
                    BufReader::with_capacity(256 * 1024, Cursor::new(head_slice).chain(reader));
                stream_jsonl_chunks(chained, parse, on_chunk)?
            }
            _ => {
                // Single JSON array/object or plain text document: cap buffered read at 2 GiB so
                // a compressed archive cannot exhaust RAM.
                let mut bytes = head_slice.to_vec();
                let remaining_cap = MAX_BUFFERED_ARCHIVE_BYTES.saturating_sub(bytes.len() as u64);
                reader
                    .take(remaining_cap.saturating_add(1))
                    .read_to_end(&mut bytes)?;
                if bytes.len() as u64 > MAX_BUFFERED_ARCHIVE_BYTES {
                    bail!(
                        "the archive holds more than {MAX_BUFFERED_ARCHIVE_BYTES} bytes. If you trust it, expand it yourself first"
                    );
                }
                let (text, odd_bytes) = decode(bytes)?;
                let text = text.strip_prefix('\u{FEFF}').unwrap_or(&text);
                let mut file = read_text_rows(text, &name, strict, parse)?;
                if odd_bytes > 0 {
                    file.warnings.push(format!(
                        "{odd_bytes} byte(s) are not UTF-8, and were read as Windows-1252. If the text looks wrong, convert the file first, for example with `iconv`"
                    ));
                }
                let RawFile {
                    rows,
                    class_labels,
                    unnamed,
                    short_rows,
                    warnings,
                } = file;
                if !rows.is_empty() {
                    on_chunk(RawChunk {
                        rows,
                        row_offset: 0,
                        class_labels,
                        unnamed,
                    })?;
                }
                StreamMeta {
                    short_rows,
                    warnings,
                    raw_sha256: None,
                }
            }
        };

        if let Some(pb) = pb {
            pb.finish_and_clear();
        }
        let raw_sha256 = raw_hasher.map(|h| {
            let guard = h.lock().unwrap_or_else(|e| e.into_inner());
            to_hex(&guard.clone().finalize())
        });
        Ok(StreamMeta { raw_sha256, ..meta })
    };
    run().with_context(|| format!("Failed to parse data file: {}", path.display()))
}

/// Decodes one line/record of raw bytes as UTF-8, falling back to Windows-1252 while returning
/// `(decoded, odd_bytes, run_bytes)` matching whole-file `decode`.
pub(crate) fn decode_chunk_bytes(bytes: &[u8]) -> (std::borrow::Cow<'_, str>, usize, usize) {
    if let Ok(s) = std::str::from_utf8(bytes) {
        return (std::borrow::Cow::Borrowed(s), 0, 0);
    }
    let mut text = String::with_capacity(bytes.len());
    let (mut odd, mut run, mut in_runs) = (0usize, 0usize, 0usize);
    for chunk in bytes.utf8_chunks() {
        text.push_str(chunk.valid());
        if !chunk.valid().is_empty() {
            run = 0;
        }
        for &byte in chunk.invalid() {
            text.push(match byte {
                0x80..=0x9F => CP1252[usize::from(byte - 0x80)],
                _ => char::from(byte),
            });
            odd += 1;
            run += 1;
            in_runs += [0, 0, 0, 3, 1][usize::min(run, 4)];
        }
    }
    (std::borrow::Cow::Owned(text), odd, in_runs)
}

fn stream_jsonl_chunks(
    mut reader: impl BufRead,
    parse: ParseJson,
    on_chunk: &mut dyn FnMut(RawChunk) -> Result<()>,
) -> Result<StreamMeta> {
    let mut raw_batch: Vec<(usize, Vec<u8>)> = Vec::with_capacity(STREAM_BATCH_ROWS);
    let mut batch_bytes = 0usize;
    let mut line_no = 0usize;
    let mut row_offset = 0usize;
    let mut total_odd = 0usize;
    let mut total_in_runs = 0usize;
    let mut rounded_lines: Vec<usize> = Vec::new();
    let mut buf = Vec::with_capacity(4096);

    let mut flush_batch = |raw_batch: &mut Vec<(usize, Vec<u8>)>,
                           batch_bytes: &mut usize,
                           row_offset: &mut usize,
                           total_odd: &mut usize,
                           total_in_runs: &mut usize,
                           rounded_lines: &mut Vec<usize>|
     -> Result<()> {
        if raw_batch.is_empty() {
            return Ok(());
        }
        type ParsedJsonlRow = (usize, Result<RawRecord, String>, usize, usize, bool);
        let parsed: Vec<ParsedJsonlRow> = raw_batch
            .par_iter()
            .map(|(line_idx, raw)| {
                let (decoded, odd, in_runs) = decode_chunk_bytes(raw);
                let trimmed = decoded.trim_end_matches(['\r', '\n']);
                let row = parse(trimmed)
                    .map_err(|e| format!("invalid JSON ({e})"))
                    .and_then(json_record);
                let rounded = row.as_ref().is_ok_and(|r| r.values().any(is_rounded));
                (*line_idx, row, odd, in_runs, rounded)
            })
            .collect();

        let mut rows = Vec::with_capacity(parsed.len());
        for (line_idx, row, odd, in_runs, rounded) in parsed {
            *total_odd += odd;
            *total_in_runs += in_runs;
            if rounded {
                rounded_lines.push(line_idx);
            }
            rows.push((line_idx, row));
        }
        if *total_odd > 1024 && *total_in_runs * 2 > *total_odd {
            bail!(
                "the text is not UTF-8, and it does not look like Windows-1252 either. Convert it first: `iconv -f <its encoding> -t UTF-8`"
            );
        }
        let n = rows.len();
        on_chunk(RawChunk {
            rows,
            row_offset: *row_offset,
            class_labels: BTreeMap::new(),
            unnamed: RowName::Line,
        })?;
        *row_offset += n;
        raw_batch.clear();
        *batch_bytes = 0;
        Ok(())
    };

    loop {
        buf.clear();
        let n = reader.read_until(b'\n', &mut buf)?;
        if n == 0 {
            break;
        }
        line_no += 1;
        if buf.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        batch_bytes += buf.len();
        raw_batch.push((line_no, std::mem::take(&mut buf)));
        if raw_batch.len() >= STREAM_BATCH_ROWS || batch_bytes >= STREAM_BATCH_BYTES {
            flush_batch(
                &mut raw_batch,
                &mut batch_bytes,
                &mut row_offset,
                &mut total_odd,
                &mut total_in_runs,
                &mut rounded_lines,
            )?;
        }
    }
    flush_batch(
        &mut raw_batch,
        &mut batch_bytes,
        &mut row_offset,
        &mut total_odd,
        &mut total_in_runs,
        &mut rounded_lines,
    )?;

    if total_odd > 0 && total_in_runs * 2 > total_odd {
        bail!(
            "the text is not UTF-8, and it does not look like Windows-1252 either. Convert it first: `iconv -f <its encoding> -t UTF-8`"
        );
    }
    let mut warnings = Vec::new();
    if !rounded_lines.is_empty() {
        warnings.push(format!(
            "{} row(s), at line {}, have a whole number of 20 digits or more. Only its first 16 or so are kept, and two ids can become the same. Write such numbers as text, in quotes",
            rounded_lines.len(),
            line_ranges(&rounded_lines)
        ));
    }
    if total_odd > 0 {
        warnings.push(format!(
            "{total_odd} byte(s) are not UTF-8, and were read as Windows-1252. If the text looks wrong, convert the file first, for example with `iconv`"
        ));
    }
    Ok(StreamMeta {
        short_rows: Vec::new(),
        warnings,
        raw_sha256: None,
    })
}

type CsvBlankRuns = Arc<Mutex<std::collections::VecDeque<(u64, Vec<u8>)>>>;

struct CsvBlankTracker<R: Read> {
    inner: R,
    pos: u64,
    cur_start: u64,
    cur_bytes: Vec<u8>,
    runs: CsvBlankRuns,
}

impl<R: Read> CsvBlankTracker<R> {
    fn new(inner: R) -> (Self, CsvBlankRuns) {
        let runs = Arc::new(Mutex::new(std::collections::VecDeque::new()));
        (
            Self {
                inner,
                pos: 0,
                cur_start: 0,
                cur_bytes: Vec::new(),
                runs: runs.clone(),
            },
            runs,
        )
    }

    fn flush_cur(&mut self) {
        if !self.cur_bytes.is_empty() {
            let bytes = std::mem::take(&mut self.cur_bytes);
            if bytes.len() > 1 || bytes[0] == b'\r' {
                self.runs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push_back((self.cur_start, bytes));
            }
        }
    }
}

impl<R: Read> Read for CsvBlankTracker<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n == 0 {
            self.flush_cur();
            return Ok(0);
        }
        for &b in &buf[..n] {
            if b == b'\r' || b == b'\n' {
                if self.cur_bytes.is_empty() {
                    self.cur_start = self.pos;
                }
                self.cur_bytes.push(b);
            } else if !self.cur_bytes.is_empty() {
                self.flush_cur();
            }
            self.pos += 1;
        }
        Ok(n)
    }
}

fn stream_delimited_chunks(
    reader: impl Read,
    delimiter: u8,
    strict: bool,
    on_chunk: &mut dyn FnMut(RawChunk) -> Result<()>,
) -> Result<StreamMeta> {
    let (tracked_reader, blank_runs) = CsvBlankTracker::new(reader);
    let mut rdr = csv::ReaderBuilder::new()
        .delimiter(delimiter)
        .flexible(true)
        .from_reader(tracked_reader);

    let mut total_odd = 0usize;
    let mut total_in_runs = 0usize;
    let raw_headers = rdr.byte_headers().context("the header cannot be read")?;
    let mut headers = Vec::with_capacity(raw_headers.len());
    for h in raw_headers.iter() {
        let (decoded, odd, in_runs) = decode_chunk_bytes(h);
        total_odd += odd;
        total_in_runs += in_runs;
        headers.push(decoded.trim().to_string());
    }

    let unread = |i: usize| headers[i].is_empty() || headers[i + 1..].contains(&headers[i]);
    let unread: Vec<bool> = (0..headers.len()).map(unread).collect();
    let mut lost: BTreeSet<usize> = BTreeSet::new();
    let mut short: Vec<usize> = Vec::new();
    let mut batch: Vec<RawRow> = Vec::with_capacity(STREAM_BATCH_ROWS);
    let mut batch_bytes = 0usize;
    let mut row_offset = 0usize;

    for rec_res in rdr.byte_records() {
        let start = match &rec_res {
            Ok(rec) => rec.position(),
            Err(e) => e.position(),
        };
        let line = start.map_or(0, |p| {
            let byte_off = p.byte();
            let extra = {
                let mut runs = blank_runs.lock().unwrap_or_else(|e| e.into_inner());
                while runs
                    .front()
                    .is_some_and(|(s, bytes)| s + bytes.len() as u64 <= byte_off)
                {
                    runs.pop_front();
                }
                runs.front()
                    .filter(|(s, bytes)| *s <= byte_off && byte_off < *s + bytes.len() as u64)
                    .map_or(0, |(s, bytes)| {
                        bytes[(byte_off - *s) as usize..]
                            .iter()
                            .filter(|&&b| b == b'\n')
                            .count()
                    })
            };
            p.line() as usize + extra
        });
        let row = match rec_res {
            Ok(rec) => {
                let mut fields: Vec<String> = Vec::with_capacity(rec.len());
                for f in rec.iter() {
                    batch_bytes += f.len();
                    let (decoded, odd, in_runs) = decode_chunk_bytes(f);
                    total_odd += odd;
                    total_in_runs += in_runs;
                    fields.push(decoded.into_owned());
                }
                if fields
                    .iter()
                    .skip(headers.len())
                    .any(|v| !v.trim().is_empty())
                    || (strict && fields.len() != headers.len())
                {
                    Err(format!(
                        "{} values, but the header has {} columns",
                        fields.len(),
                        headers.len()
                    ))
                } else {
                    if fields.len() < headers.len() {
                        short.push(line);
                    }
                    let mut record = RawRecord::new();
                    for (i, (name, value)) in headers.iter().zip(fields).enumerate() {
                        if !unread[i] {
                            record.insert(name.clone(), value.into());
                        } else if !value.trim().is_empty() {
                            lost.insert(i + 1);
                        }
                    }
                    Ok(record)
                }
            }
            Err(e) => Err(format!("malformed row ({e})")),
        };
        batch.push((line, row));
        if batch.len() >= STREAM_BATCH_ROWS || batch_bytes >= STREAM_BATCH_BYTES {
            let n = batch.len();
            on_chunk(RawChunk {
                rows: std::mem::take(&mut batch),
                row_offset,
                class_labels: BTreeMap::new(),
                unnamed: RowName::Row,
            })?;
            row_offset += n;
            batch_bytes = 0;
        }
    }
    if !batch.is_empty() {
        on_chunk(RawChunk {
            rows: batch,
            row_offset,
            class_labels: BTreeMap::new(),
            unnamed: RowName::Row,
        })?;
    }

    if total_odd > 0 && total_in_runs * 2 > total_odd {
        bail!(
            "the text is not UTF-8, and it does not look like Windows-1252 either. Convert it first: `iconv -f <its encoding> -t UTF-8`"
        );
    }
    let mut warnings = Vec::new();
    if !lost.is_empty() {
        let lost: Vec<usize> = lost.into_iter().collect();
        warnings.push(format!(
            "column(s) {} have no name, or the name of a later column, and are not read",
            line_ranges(&lost)
        ));
    }
    if let Some(first) = short.first() {
        warnings.push(format!(
            "{} row(s) have fewer values than the header, first at line {first}",
            short.len()
        ));
    }
    if total_odd > 0 {
        warnings.push(format!(
            "{total_odd} byte(s) are not UTF-8, and were read as Windows-1252. If the text looks wrong, convert the file first, for example with `iconv`"
        ));
    }
    Ok(StreamMeta {
        short_rows: short,
        warnings,
        raw_sha256: None,
    })
}

/// The rows of a text, by the extension of `name`, which has no `.gz` or `.zst`.
pub(crate) fn read_text_rows(
    text: &str,
    name: &Path,
    strict: bool,
    parse: ParseJson,
) -> Result<RawFile> {
    let format = name.extension().unwrap_or_default();
    let format = format.to_string_lossy().to_ascii_lowercase();
    let has_rows = || {
        let first = text.lines().find(|line| !line.trim().is_empty());
        first.is_some_and(|line| parse(line).is_ok_and(|row| row.is_object()))
    };
    let file = match format.as_str() {
        "csv" => {
            let (delimiter, delim_warn) = detect_csv_delimiter(text.as_bytes(), false);
            let mut file = read_delimited_rows(text, delimiter, strict)?;
            if let Some(note) = delim_warn {
                file.warnings.push(note.to_string());
            }
            file
        }
        "tsv" => read_delimited_rows(text, b'\t', strict)?,
        "jsonl" | "ndjson" => read_jsonl_rows(text, parse),
        "txt" | "md" | "text" if !has_rows() => read_document(text, name),
        // Many `.json` files hold one record per line, and a file of any other name can too.
        _ => match read_json_rows(text, parse) {
            Ok(file) => file,
            Err(_) if has_rows() => read_jsonl_rows(text, parse),
            Err(e) if format == "json" || text.trim_start().starts_with('{') => return Err(e),
            Err(_) => read_document(text, name),
        },
    };
    Ok(file.warn_of_rounded_numbers())
}

/// The rows of a data file, or of the data files in a directory, as they are written: without a
/// schema, nothing says which columns are labels. A number that stands for a named class gets the
/// name.
pub(crate) fn read_raw_rows(path: &Path) -> Result<Vec<RawRecord>> {
    let mut warnings = Vec::new();
    let files = if path.is_dir() {
        collect_sorted_files(path, true, &ROW_EXTENSIONS.map(String::from), &mut warnings)?
    } else {
        vec![path.to_path_buf()]
    };
    for warning in warnings {
        warn(&warning);
    }
    let mut rows = Vec::new();
    for path in files {
        let file = read_raw_file(&path, false)?;
        let mut warnings = file.warnings;
        let (mut skipped, mut first) = (Vec::new(), None);
        for (line, row) in file.rows {
            let mut row = match row {
                Ok(row) => row,
                Err(why) => {
                    skipped.push(line);
                    first.get_or_insert(why);
                    continue;
                }
            };
            for (column, names) in &file.class_labels {
                if let Some(value) = row.get_mut(column)
                    && let Some(name) = value.as_u64().and_then(|i| names.get(i as usize))
                {
                    *value = name.clone().into();
                }
            }
            rows.push(row);
        }
        if let Some(why) = first {
            let (n, lines) = (skipped.len(), line_ranges(&skipped));
            warnings.push(format!(
                "skipped {n} row(s), at line {lines}. The first: {why}"
            ));
        }
        for warning in warnings {
            warn(&format!("{}: {warning}", path.display()));
        }
    }
    Ok(rows)
}

/// `path` without `.gz` or `.zst`, and which of them it has.
pub(crate) fn unpacked(path: &Path) -> (PathBuf, Option<&'static str>) {
    let ext = path.extension().unwrap_or_default();
    match ["gz", "zst"]
        .into_iter()
        .find(|p| ext.eq_ignore_ascii_case(p))
    {
        Some(packing) => (path.with_extension(""), Some(packing)),
        None => (path.to_path_buf(), None),
    }
}

/// Hard streaming cap on expanded bytes from compressed archives (16 GiB).
const MAX_EXPANDED_BYTES: u64 = 16 << 30;
/// Hard cap on buffered in-memory reads of compressed archives (2 GiB, matching pre-streaming cap).
pub(crate) const MAX_BUFFERED_ARCHIVE_BYTES: u64 = 2 << 30;
/// Above this expanded size (64 MiB), check the compression ratio to catch decompression bombs.
const RATIO_CHECK_MIN_BYTES: u64 = 64 << 20;
/// Maximum allowed expanded / compressed ratio once above `RATIO_CHECK_MIN_BYTES`.
const MAX_EXPANSION_RATIO: u64 = 100;

/// Wraps a raw file `Read` to update an `indicatif` progress bar and optional SHA-256 hasher as
/// bytes flow through the stream.
struct TrackingReader<R: Read> {
    inner: R,
    hasher: Option<Arc<Mutex<Sha256>>>,
    progress: Option<ProgressBar>,
    pending_ticks: u64,
}

impl<R: Read> Read for TrackingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n > 0 {
            if let Some(ref h) = self.hasher {
                let mut guard = h.lock().unwrap_or_else(|e| e.into_inner());
                guard.update(&buf[..n]);
            }
            if let Some(ref pb) = self.progress {
                self.pending_ticks += n as u64;
                if self.pending_ticks >= 512 * 1024 {
                    pb.inc(self.pending_ticks);
                    self.pending_ticks = 0;
                }
            }
        } else if self.pending_ticks > 0
            && let Some(ref pb) = self.progress
        {
            pb.inc(self.pending_ticks);
            self.pending_ticks = 0;
        }
        Ok(n)
    }
}

/// Streaming decompression-bomb guard wrapping `.gz`/`.zst` (or raw) streams. Enforces both a hard
/// byte cap and an expansion-ratio check without buffering the archive in memory.
pub(crate) struct SafeArchiveReader<R: Read> {
    inner: R,
    compressed_size: u64,
    expanded: u64,
    hard_limit: u64,
    is_compressed: bool,
}

impl<R: Read> SafeArchiveReader<R> {
    fn new(inner: R, compressed_size: u64, hard_limit: u64, is_compressed: bool) -> Self {
        Self {
            inner,
            compressed_size,
            expanded: 0,
            hard_limit,
            is_compressed,
        }
    }
}

impl<R: Read> Read for SafeArchiveReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.is_compressed && self.compressed_size == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "the archive is cut off or damaged (empty archive). Copy or download it again",
            ));
        }
        let n = self.inner.read(buf).map_err(|e| {
            if self.is_compressed {
                std::io::Error::new(
                    e.kind(),
                    format!("the archive is cut off or damaged ({e}). Copy or download it again"),
                )
            } else {
                e
            }
        })?;
        self.expanded = self.expanded.saturating_add(n as u64);
        if self.expanded > self.hard_limit {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "the archive holds more than {} bytes. If you trust it, expand it yourself first",
                    self.hard_limit
                ),
            ));
        }
        if self.is_compressed && self.expanded >= RATIO_CHECK_MIN_BYTES {
            let ratio_limit = self
                .compressed_size
                .saturating_mul(MAX_EXPANSION_RATIO)
                .max(RATIO_CHECK_MIN_BYTES);
            if self.expanded > ratio_limit {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "the archive expands past {MAX_EXPANSION_RATIO}x its compressed size ({} bytes -> >{} bytes, possible decompression bomb). If you trust it, expand it yourself first",
                        self.compressed_size, ratio_limit
                    ),
                ));
            }
        }
        Ok(n)
    }
}

pub(crate) type SharedSha256 = Arc<Mutex<Sha256>>;
pub(crate) type DataStream = (Box<dyn Read>, Option<SharedSha256>);

/// Opens `path` as a streaming reader (decompressed transparently when `.gz`/`.zst`) with
/// decompression-bomb protection (`MAX_EXPANDED_BYTES` = 16 GiB), optional raw-file SHA-256
/// hashing, and optional progress tracking.
pub(crate) fn open_data_stream(
    path: &Path,
    packing: Option<&str>,
    hash_raw: bool,
    progress: Option<ProgressBar>,
) -> Result<DataStream> {
    open_data_stream_with_limit(path, packing, hash_raw, progress, MAX_EXPANDED_BYTES)
}

/// Like [`open_data_stream`], with an explicit hard expanded-byte limit (e.g.
/// [`MAX_BUFFERED_ARCHIVE_BYTES`] = 2 GiB for callers that buffer the full payload in memory).
pub(crate) fn open_data_stream_with_limit(
    path: &Path,
    packing: Option<&str>,
    hash_raw: bool,
    progress: Option<ProgressBar>,
    hard_limit: u64,
) -> Result<DataStream> {
    let file = File::open(path)?;
    let compressed_size = file.metadata()?.len();
    if packing.is_some() && compressed_size == 0 {
        bail!("the archive is cut off or damaged (empty archive). Copy or download it again");
    }
    let hasher = hash_raw.then(|| Arc::new(Mutex::new(Sha256::new())));
    let tracked = TrackingReader {
        inner: file,
        hasher: hasher.clone(),
        progress,
        pending_ticks: 0,
    };
    let reader: Box<dyn Read> = match packing {
        None => Box::new(tracked),
        Some("gz") => Box::new(SafeArchiveReader::new(
            flate2::read::MultiGzDecoder::new(tracked),
            compressed_size,
            hard_limit,
            true,
        )),
        Some(_) => Box::new(SafeArchiveReader::new(
            zstd::Decoder::new(tracked)?,
            compressed_size,
            hard_limit,
            true,
        )),
    };
    Ok((reader, hasher))
}

/// All that an archive holds, up to `limit` bytes. One that ends too early is an error, not a
/// short data set.
#[cfg(test)]
fn expand(archive: impl Read, limit: u64) -> Result<Vec<u8>> {
    let mut reader = SafeArchiveReader::new(archive, 0, limit, false);
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes)?;
    Ok(bytes)
}

/// What Windows-1252 has at 0x80 to 0x9F. The rest of it is Latin-1. The five free places keep their
/// control characters, as in browsers.
const CP1252: [char; 32] = [
    '€', '\u{81}', '‚', 'ƒ', '„', '…', '†', '‡', 'ˆ', '‰', 'Š', '‹', 'Œ', '\u{8D}', 'Ž', '\u{8F}',
    '\u{90}', '‘', '’', '“', '”', '•', '–', '—', '˜', '™', 'š', '›', 'œ', '\u{9D}', 'ž', 'Ÿ',
];

/// `bytes` as text, and how many of them are not UTF-8. Those are read as Windows-1252, which
/// spreadsheets still write.
fn decode(bytes: Vec<u8>) -> Result<(String, usize)> {
    if bytes.starts_with(b"\xFF\xFE") || bytes.starts_with(b"\xFE\xFF") {
        bail!("the text is UTF-16. Convert it first: `iconv -f UTF-16 -t UTF-8`");
    }
    let bytes = match String::from_utf8(bytes) {
        Ok(text) => return Ok((text, 0)),
        Err(e) => e.into_bytes(),
    };
    let mut text = String::with_capacity(bytes.len());
    let (mut odd, mut run, mut in_runs) = (0, 0, 0);
    for chunk in bytes.utf8_chunks() {
        text.push_str(chunk.valid());
        if !chunk.valid().is_empty() {
            run = 0;
        }
        for &byte in chunk.invalid() {
            text.push(match byte {
                0x80..=0x9F => CP1252[usize::from(byte - 0x80)],
                _ => char::from(byte),
            });
            odd += 1;
            run += 1;
            // The third byte of a run counts for the two before it as well.
            in_runs += [0, 0, 0, 3, 1][usize::min(run, 4)];
        }
    }
    // Western text has such a letter here and there. In Cyrillic, Greek, or Asian text every letter
    // is one, and Windows-1252 would make nonsense of them.
    if in_runs * 2 > odd {
        bail!(
            "the text is not UTF-8, and it does not look like Windows-1252 either. Convert it first: `iconv -f <its encoding> -t UTF-8`"
        );
    }
    Ok((text, odd))
}

/// `[3, 5, 6, 7]` as `3, 5-7`, cut short after 20 ranges.
fn line_ranges(lines: &[usize]) -> String {
    let ranges: Vec<&[usize]> = lines.chunk_by(|a, b| a + 1 == *b).collect();
    let shown = &ranges[..ranges.len().min(20)];
    let mut out: Vec<String> = shown
        .iter()
        .map(|range| match range {
            [first, .., last] => format!("{first}-{last}"),
            one => format!("{}", one[0]),
        })
        .collect();
    let rest = lines.len() - shown.iter().map(|r| r.len()).sum::<usize>();
    if rest > 0 {
        out.push(format!("and {rest} more"));
    }
    out.join(", ")
}

fn read_delimited_rows(text: &str, delimiter: u8, strict: bool) -> Result<RawFile> {
    let body = text.as_bytes();
    let mut rdr = csv::ReaderBuilder::new()
        .delimiter(delimiter)
        .flexible(true)
        .from_reader(body);

    let headers: Vec<String> = rdr
        .headers()
        .context("the header cannot be read")?
        .iter()
        .map(|h| h.trim().to_string())
        .collect();

    // A row holds one value per name.
    let unread = |i: usize| headers[i].is_empty() || headers[i + 1..].contains(&headers[i]);
    let unread: Vec<bool> = (0..headers.len()).map(unread).collect();
    let mut lost: BTreeSet<usize> = BTreeSet::new();
    let mut short: Vec<usize> = Vec::new();
    let mut rows = Vec::new();
    for rec_res in rdr.records() {
        let start = match &rec_res {
            Ok(rec) => rec.position(),
            Err(e) => e.position(),
        };
        // A record's position is that of the blank lines before it.
        let line = start.map_or(0, |p| {
            let before = body[p.byte() as usize..].iter();
            let blank = before.take_while(|b| matches!(b, b'\r' | b'\n'));
            p.line() as usize + blank.filter(|b| **b == b'\n').count()
        });
        let row = match rec_res {
            // A row with more values than columns has an unquoted delimiter, and its values are
            // under the wrong names. One with fewer values only lacks its last ones.
            Ok(rec)
                if rec.iter().skip(headers.len()).any(|v| !v.trim().is_empty())
                    || (strict && rec.len() != headers.len()) =>
            {
                Err(format!(
                    "{} values, but the header has {} columns",
                    rec.len(),
                    headers.len()
                ))
            }
            Ok(rec) => {
                if rec.len() < headers.len() {
                    short.push(line);
                }
                let mut record = RawRecord::new();
                for (i, (name, value)) in headers.iter().zip(rec.iter()).enumerate() {
                    if !unread[i] {
                        record.insert(name.clone(), value.into());
                    } else if !value.trim().is_empty() {
                        lost.insert(i + 1);
                    }
                }
                Ok(record)
            }
            Err(e) => Err(format!("malformed row ({e})")),
        };
        rows.push((line, row));
    }
    let mut warnings = Vec::new();
    if !lost.is_empty() {
        let lost: Vec<usize> = lost.into_iter().collect();
        warnings.push(format!(
            "column(s) {} have no name, or the name of a later column, and are not read",
            line_ranges(&lost)
        ));
    }
    if let Some(first) = short.first() {
        warnings.push(format!(
            "{} row(s) have fewer values than the header, first at line {first}",
            short.len()
        ));
    }
    Ok(RawFile {
        rows,
        unnamed: RowName::Row,
        short_rows: short,
        warnings,
        ..RawFile::default()
    })
}

/// A JSON value as a row: an object with its fields, or a bare text or conversation.
pub(crate) fn json_record(value: serde_json::Value) -> Result<RawRecord, String> {
    let field = match value {
        serde_json::Value::Object(record) => return Ok(record),
        serde_json::Value::String(_) => "text",
        serde_json::Value::Array(_) => "state",
        _ => return Err("not a JSON object".to_string()),
    };
    Ok([(field.to_string(), value)].into_iter().collect())
}

fn read_jsonl_rows(text: &str, parse: ParseJson) -> RawFile {
    let lines = text.lines().enumerate();
    let rows = lines.filter(|(_, line)| !line.trim().is_empty());
    let rows = rows.map(|(idx, line)| {
        let row = parse(line)
            .map_err(|e| format!("invalid JSON ({e})"))
            .and_then(json_record);
        (idx + 1, row)
    });
    RawFile {
        rows: rows.collect(),
        ..RawFile::default()
    }
}

/// A list of records, one record, or an object such as `{"rows": [...]}` that wraps the list.
fn read_json_rows(text: &str, parse: ParseJson) -> Result<RawFile> {
    let mut file = RawFile::default();
    let elements = match parse(text).context("malformed JSON")? {
        serde_json::Value::Array(arr) => arr,
        serde_json::Value::Object(mut map) => {
            // A ticket can have `items` too. An object with a field of an item is one.
            let is_item = ["id", "item_id", "text", "state"]
                .iter()
                .any(|field| map.contains_key(*field));
            let wrapped = ["rows", "data", "items", "records"]
                .into_iter()
                .filter(|_| !is_item)
                .find(|key| {
                    // One `null` among the rows must not make one item of the whole file, with the
                    // labels in its text.
                    map.get(*key)
                        .and_then(|v| v.as_array())
                        .is_some_and(|arr| arr.is_empty() || arr.iter().any(|v| v.is_object()))
                });
            match wrapped.and_then(|key| Some((key, map.shift_remove(key)?))) {
                Some((key, serde_json::Value::Array(arr))) => {
                    if !map.is_empty() {
                        let others: Vec<&String> = map.keys().collect();
                        file.warnings.push(format!(
                            "read the rows in `{key}`, and not the other fields {others:?}"
                        ));
                    }
                    arr
                }
                _ => {
                    file.unnamed = RowName::File;
                    vec![serde_json::Value::Object(map)]
                }
            }
        }
        _ => bail!("the JSON must be an object or a list of objects"),
    };
    let elements = elements.into_iter().enumerate();
    file.rows = elements.map(|(i, v)| (i + 1, json_record(v))).collect();
    Ok(file)
}

/// A text file is one item. `name` is its name without `.gz` or `.zst`.
fn read_document(text: &str, name: &Path) -> RawFile {
    let filename = name.file_name().and_then(|s| s.to_str()).unwrap_or("item");
    let record = [("text", text), ("filename", filename)];
    let record = record.into_iter().map(|(k, v)| (k.to_string(), v.into()));
    RawFile {
        rows: vec![(1, Ok(record.collect()))],
        unnamed: RowName::File,
        ..RawFile::default()
    }
}

/// Stream-convert a `.parquet` file to JSONL records via `python3` (`pyarrow`/`duckdb`),
/// `duckdb` CLI, or `uv run --no-project --with pyarrow`, keeping `Cargo.toml` free of `arrow` bloat.
pub(crate) fn read_parquet_rows(path: &Path) -> Result<RawFile> {
    let mut rows = Vec::new();
    let mut class_labels = BTreeMap::new();
    let meta = stream_parquet_chunks(path, &mut |chunk| {
        class_labels.extend(chunk.class_labels);
        rows.extend(chunk.rows);
        Ok(())
    })?;
    Ok(RawFile {
        rows,
        class_labels,
        short_rows: meta.short_rows,
        warnings: meta.warnings,
        ..RawFile::default()
    })
}

pub(crate) fn stream_parquet_chunks(
    path: &Path,
    on_chunk: &mut dyn FnMut(RawChunk) -> Result<()>,
) -> Result<StreamMeta> {
    const PY_SCRIPT: &str = r#"
import sys
sys.path[:] = [p for p in sys.path if p]  # not the working folder
import json, math, numbers
path = sys.argv[1]
meta_labels = {}

def clean(v):
    # JSON has no NaN and no infinity. A half float may be numpy's, which `json` cannot write.
    if isinstance(v, numbers.Real) and not isinstance(v, numbers.Integral):
        return float(v) if math.isfinite(v) else None
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    return v

def emit(row):
    print(json.dumps(clean(row), default=str, allow_nan=False))

try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None
if pq:
    pf = pq.ParquetFile(path)
    md = pf.schema_arrow.metadata or {}
    if b"huggingface" in md:
        hf = json.loads(md[b"huggingface"].decode("utf-8", "ignore"))
        feats = hf.get("info", {}).get("features", {})
        for k, v in feats.items():
            if isinstance(v, dict) and v.get("_type") == "ClassLabel" and "names" in v:
                meta_labels[k] = v["names"]
    print("__LEMMATA_HF_META__" + json.dumps(meta_labels), flush=True)
    for batch in pf.iter_batches(batch_size=2048):
        for row in batch.to_pylist():
            emit(row)
    sys.exit(0)
try:
    import duckdb
except ImportError:
    sys.exit(42)
print("__LEMMATA_HF_META__{}", flush=True)
rel = duckdb.read_parquet(path)
cols = rel.columns
for row in rel.fetchall():
    emit(dict(zip(cols, row)))
"#;

    let file = std::path::absolute(path)?.display().to_string();
    let sql = format!(
        "SELECT * FROM read_parquet('{}');",
        file.replace('\'', "''")
    );
    let uv = ["run", "--no-project", "--with", "pyarrow", "python3"];
    let python = ["-c", PY_SCRIPT, &file];
    // What is installed comes first: only `uv` may need the network, and it never touches conda base.
    let bridges = [
        ("python3", python.to_vec()),
        ("duckdb", vec!["-jsonlines", "-c", &sql]),
        ("uv", [&uv[..], &python[..]].concat()),
    ];
    let mut errors = Vec::new();
    for (bin, args) in &bridges {
        match run_parquet_bridge_streaming(bin, args, on_chunk) {
            Ok(Some(meta)) => return Ok(meta),
            Ok(None) => {}
            Err(e) => errors.push(format!("`{bin}`: {e:#}")),
        }
    }
    if errors.is_empty() {
        bail!(
            "Cannot read Parquet file '{file}': no Parquet bridge (`uv`, `duckdb`, or `python3` with `pyarrow`) was available. Install `uv` (`https://astral.sh/uv`) or `duckdb`, or export the dataset as `.jsonl`/`.csv`."
        );
    }
    bail!("Cannot read Parquet file '{file}'. {}", errors.join(". "))
}

/// Streams the rows that `bin` prints, one JSON object per line, in chunks. `None` means that
/// `bin` is not installed, or has no package that reads Parquet.
fn run_parquet_bridge_streaming(
    bin: &str,
    args: &[&str],
    on_chunk: &mut dyn FnMut(RawChunk) -> Result<()>,
) -> Result<Option<StreamMeta>> {
    let mut child = match Command::new(bin)
        .args(args)
        // Not in the folder of the data: Python imports a `json.py` from its working folder, and
        // `uv` takes a `.venv`, a `.python-version`, and the package index of a `uv.toml` from there.
        .current_dir("/")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        spawned => spawned?,
    };
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("missing stdout pipe"))?;
    let mut stderr = child
        .stderr
        .take()
        .ok_or_else(|| anyhow!("missing stderr pipe"))?;
    // On its own thread: a child that fills a pipe nobody reads never ends.
    let messages = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = stderr.read_to_end(&mut bytes);
        bytes
    });

    let mut class_labels = BTreeMap::new();
    let mut raw_lines: Vec<(usize, String)> = Vec::with_capacity(STREAM_BATCH_ROWS);
    let mut batch_bytes = 0usize;
    let mut row_num = 0usize;
    let mut row_offset = 0usize;
    let mut rounded_lines = Vec::new();
    let mut callback_err: Option<anyhow::Error> = None;

    let flush_batch = |raw_lines: &mut Vec<(usize, String)>,
                       batch_bytes: &mut usize,
                       row_offset: &mut usize,
                       rounded_lines: &mut Vec<usize>,
                       class_labels: &ClassLabelMap,
                       on_chunk: &mut dyn FnMut(RawChunk) -> Result<()>|
     -> Result<()> {
        if raw_lines.is_empty() {
            return Ok(());
        }
        let parsed: Vec<(usize, Result<RawRecord, String>, bool)> = raw_lines
            .par_iter()
            .map(|(idx, line)| {
                let row = serde_json::from_str(line)
                    .or_else(|e| serde_json::from_str(&null_non_finite(line)).map_err(|_| e))
                    .map_err(|e| format!("invalid JSON from `{bin}` ({e})"))
                    .and_then(json_record);
                let rounded = row.as_ref().is_ok_and(|r| r.values().any(is_rounded));
                (*idx, row, rounded)
            })
            .collect();
        let mut rows = Vec::with_capacity(parsed.len());
        for (idx, row, rounded) in parsed {
            if rounded {
                rounded_lines.push(idx);
            }
            rows.push((idx, row));
        }
        let n = rows.len();
        on_chunk(RawChunk {
            rows,
            row_offset: *row_offset,
            class_labels: class_labels.clone(),
            unnamed: RowName::Line,
        })?;
        *row_offset += n;
        raw_lines.clear();
        *batch_bytes = 0;
        Ok(())
    };

    for line_res in BufReader::with_capacity(256 * 1024, stdout).lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("__LEMMATA_HF_META__") {
            if let Ok(map) = serde_json::from_str::<BTreeMap<String, Vec<String>>>(rest) {
                class_labels = map;
            }
            continue;
        }
        row_num += 1;
        batch_bytes += trimmed.len();
        raw_lines.push((row_num, trimmed.to_string()));
        if (raw_lines.len() >= STREAM_BATCH_ROWS || batch_bytes >= STREAM_BATCH_BYTES)
            && let Err(e) = flush_batch(
                &mut raw_lines,
                &mut batch_bytes,
                &mut row_offset,
                &mut rounded_lines,
                &class_labels,
                on_chunk,
            )
        {
            callback_err = Some(e);
            let _ = child.kill();
            break;
        }
    }
    if callback_err.is_none()
        && let Err(e) = flush_batch(
            &mut raw_lines,
            &mut batch_bytes,
            &mut row_offset,
            &mut rounded_lines,
            &class_labels,
            on_chunk,
        )
    {
        callback_err = Some(e);
    }

    let status = child.wait()?;
    let messages = messages.join().unwrap_or_default();
    if let Some(e) = callback_err {
        return Err(e);
    }
    if status.code() == Some(42) {
        return Ok(None);
    }
    if !status.success() {
        // Python says why in its last line, and DuckDB in the first of its last four.
        let text = String::from_utf8_lossy(&messages);
        let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
        let last = lines[lines.len().saturating_sub(5)..].join(" ");
        bail!("{status}: {last}");
    }
    let mut warnings = Vec::new();
    if !rounded_lines.is_empty() {
        warnings.push(format!(
            "{} row(s), at line {}, have a whole number of 20 digits or more. Only its first 16 or so are kept, and two ids can become the same. Write such numbers as text, in quotes",
            rounded_lines.len(),
            line_ranges(&rounded_lines)
        ));
    }
    Ok(Some(StreamMeta {
        short_rows: Vec::new(),
        warnings,
        raw_sha256: None,
    }))
}

/// DuckDB's CLI writes NaN and infinity as bare words (`NaN`, `-Infinity`, `1e999`), which are no
/// JSON. This turns them into `null`, and leaves the text inside strings alone.
fn null_non_finite(json: &str) -> String {
    let mut out = String::with_capacity(json.len());
    let mut word = String::new();
    let (mut in_string, mut escaped) = (false, false);
    for c in json.chars() {
        if !in_string && (c.is_ascii_alphanumeric() || "+-.".contains(c)) {
            word.push(c);
            continue;
        }
        if !word.is_empty() {
            let finite = word.parse::<f64>().map_or(true, f64::is_finite);
            out.push_str(if finite { &word } else { "null" });
            word.clear();
        }
        out.push(c);
        if in_string {
            in_string = escaped || c != '"';
            escaped = !escaped && c == '\\';
        } else {
            in_string = c == '"';
        }
    }
    out + &word
}

fn value_to_id_string(v: &serde_json::Value) -> Option<String> {
    match v {
        serde_json::Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
        serde_json::Value::Number(n) => Some(n.to_string()),
        serde_json::Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

/// The HTML tags that are part of a line. A cell of a table is one too.
const INLINE_TAGS: &str = "a abbr acronym b bdi bdo big cite code data del dfn em font i ins kbd \
    label mark nobr q rp rt ruby s samp small span strike strong sub sup td th time tt u var wbr";
/// The HTML tags that end a line, or a paragraph.
const BLOCK_TAGS: &str = "address area article aside audio base blockquote body br button canvas \
    caption center col colgroup dd details dialog div dl dt embed fieldset figcaption figure \
    footer form frame frameset h1 h2 h3 h4 h5 h6 head header hr html iframe img input legend li \
    link main map menu meta nav noscript object ol optgroup option p param picture pre script \
    section select source style summary svg table tbody template textarea tfoot thead title tr \
    ul video";

/// The name of the HTML tag that `html` begins with, and its length. A comment has no name. `None`
/// if the `<` begins nothing that HTML has. `html` is in lower case. `absent` has the marks that the
/// rest of the text does not have: to look for one again at each tag would take minutes in a long
/// text of tags that nothing closes.
fn html_tag<'a>(html: &'a str, absent: &mut Vec<&'static str>) -> Option<(&'a str, usize)> {
    const HIDDEN: [(&str, &str); 4] = [
        ("head", "</head>"),
        ("script", "</script>"),
        ("style", "</style>"),
        ("svg", "</svg>"),
    ];
    let mut after = |from: usize, mark: &'static str| {
        if absent.contains(&mark) {
            return None;
        }
        let at = html[from..].find(mark);
        if at.is_none() {
            absent.push(mark);
        }
        Some(from + at? + mark.len())
    };
    if html.starts_with("<!--") {
        return Some(("", after(4, "-->")?));
    }
    if html.starts_with("<!") || html.starts_with("<?") {
        return Some(("", after(2, ">")?));
    }
    let start = if html.starts_with("</") { 2 } else { 1 };
    let name_len = html[start..].find(|c: char| !c.is_ascii_alphanumeric() && c != ':')?;
    let (name, rest) = html[start..].split_at(name_len);
    let known = match name.split_once(':') {
        // Word writes `<o:p>`. An address such as `<https://example.com>` is text.
        Some((prefix, name)) => !prefix.is_empty() && !name.is_empty(),
        None => [INLINE_TAGS, BLOCK_TAGS]
            .iter()
            .any(|tags| tags.split(' ').any(|t| t == name)),
    };
    if !known || !rest.starts_with(|c: char| c.is_whitespace() || c == '/' || c == '>') {
        return None;
    }
    let first = after(0, ">")?;
    // A `>` in a quoted value does not end the tag, and a quote begins a value only after `=`.
    let (mut quote, mut last) = (None, ' ');
    let end = html.char_indices().find(|&(_, c)| {
        match quote {
            Some(q) if q == c => quote = None,
            None if c == '>' => return true,
            None if last == '=' && (c == '"' || c == '\'') => quote = Some(c),
            _ => {}
        }
        if !c.is_whitespace() {
            last = c;
        }
        false
    });
    // A quote that nothing closes is a mistake in the HTML.
    let end = end.map_or(first, |(i, _)| i + 1);
    // These hold no text. Without the end tag, nothing says where they stop.
    let mut hidden = HIDDEN.iter().filter(|(tag, _)| start == 1 && *tag == name);
    let end_tag = hidden.next().and_then(|(_, end_tag)| after(end, end_tag));
    Some((name, end_tag.unwrap_or(end)))
}

/// The character of the HTML entity `&name;`.
fn html_entity(name: &str) -> Option<char> {
    /// U+00A0 to U+00FF.
    const LATIN_1: &str = "nbsp iexcl cent pound curren yen brvbar sect uml copy ordf laquo not \
        shy reg macr deg plusmn sup2 sup3 acute micro para middot cedil sup1 ordm raquo frac14 \
        frac12 frac34 iquest Agrave Aacute Acirc Atilde Auml Aring AElig Ccedil Egrave Eacute \
        Ecirc Euml Igrave Iacute Icirc Iuml ETH Ntilde Ograve Oacute Ocirc Otilde Ouml times \
        Oslash Ugrave Uacute Ucirc Uuml Yacute THORN szlig agrave aacute acirc atilde auml aring \
        aelig ccedil egrave eacute ecirc euml igrave iacute icirc iuml eth ntilde ograve oacute \
        ocirc otilde ouml divide oslash ugrave uacute ucirc uuml yacute thorn yuml";
    /// Each character is before its name.
    const OTHERS: &str = "&amp <lt >gt \"quot 'apos ŒOElig œoelig ŠScaron šscaron ŸYuml ˆcirc \
        ˜tilde –ndash —mdash ‘lsquo ’rsquo ‚sbquo “ldquo ”rdquo „bdquo †dagger ‡Dagger •bull \
        …hellip ‰permil ′prime ″Prime ‹lsaquo ›rsaquo €euro ™trade ←larr ↑uarr →rarr ↓darr \
        −minus ≠ne ≤le ≥ge ∞infin ≈asymp \u{2002}ensp \u{2003}emsp \u{2009}thinsp \u{200C}zwnj \
        \u{200D}zwj \u{200E}lrm \u{200F}rlm";
    if let Some(number) = name.strip_prefix('#') {
        let code = match number.strip_prefix(['x', 'X']) {
            Some(hex) => u32::from_str_radix(hex, 16).ok()?,
            None => number.parse().ok()?,
        };
        // Old mail programs wrote the bytes of Windows-1252 here, and browsers read them so.
        return match code {
            0x80..=0x9F => Some(CP1252[code as usize - 0x80]),
            _ => char::from_u32(code),
        };
    }
    let latin_1 = LATIN_1.split(' ').zip('\u{A0}'..='\u{FF}');
    let others = OTHERS.split(' ').filter_map(|entry| {
        let c = entry.chars().next()?;
        Some((&entry[c.len_utf8()..], c))
    });
    let mut all = others.chain(latin_1);
    all.find(|(known, _)| *known == name).map(|(_, c)| c)
}

/// The text of an HTML page or mail, in its lines and paragraphs. A `<` or `&` that begins nothing
/// that HTML has stays, as in `a < b`, `List<String>`, and `<jo@example.com>`.
fn html_to_text(html: &str) -> String {
    let lower = html.to_ascii_lowercase();
    let mut text = String::with_capacity(html.len());
    let (mut from, mut found, mut absent) = (0, false, Vec::new());
    while let Some(at) = html[from..].find('<').map(|i| from + i) {
        text.push_str(&html[from..at]);
        let Some((tag, len)) = html_tag(&lower[at..], &mut absent) else {
            text.push('<');
            from = at + 1;
            continue;
        };
        (from, found) = (at + len, true);
        if BLOCK_TAGS.split(' ').any(|t| t == tag) {
            let words = text.trim_end().len();
            let line_ends = text[words..].matches('\n').count();
            let wanted = match tag {
                "br" => line_ends + 1,
                "blockquote" | "dl" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "hr" | "ol"
                | "p" | "pre" | "table" | "ul" => 2,
                _ => line_ends.max(1),
            };
            // Spaces mean nothing at the end and at the start of a line, and two empty lines are one.
            text.truncate(words);
            text.extend(std::iter::repeat_n('\n', wanted.min(2)));
            from = html.len() - html[from..].trim_start().len();
        } else if tag == "td" || tag == "th" {
            text.push(' ');
        }
    }
    text.push_str(&html[from..]);

    let mut parts = text.split('&');
    let mut decoded = parts.next().unwrap_or_default().to_string();
    for part in parts {
        let entity = part.split_once(';');
        if let Some((c, rest)) = entity.and_then(|(name, rest)| Some((html_entity(name)?, rest))) {
            found = true;
            decoded.push(c);
            decoded.push_str(rest);
        } else {
            decoded.push('&');
            decoded.push_str(part);
        }
    }
    if !found {
        return html.to_string();
    }
    let words = |line: &str| line.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut lines: Vec<String> = decoded.lines().map(words).collect();
    lines.dedup_by(|a, b| a.is_empty() && b.is_empty());
    lines.join("\n").trim().to_string()
}

/// `raw` as the flags of an import want it. HTML is the first, because it can hide the line ends and
/// the characters that the others look for.
fn sanitize_string(raw: &str, config: &ImportConfig) -> String {
    let html = config.strip_html.then(|| html_to_text(raw));
    let mut s = html
        .as_deref()
        .unwrap_or(raw)
        .replace("\u{FEFF}", "")
        .replace('\0', "")
        .replace("\r\n", "\n")
        .replace('\r', "\n");
    if config.strip_invisible {
        s = drop_invisible(&s).unwrap_or(s);
    }
    if config.normalize_nfkc {
        s = s.nfkc().collect();
    } else if config.normalize_nfc {
        s = s.nfc().collect();
    }
    if config.clean_email {
        s = clean_email_body(&s, 32_768);
    }
    s
}

fn sanitize_json_value(v: serde_json::Value, config: &ImportConfig) -> serde_json::Value {
    match v {
        serde_json::Value::String(s) => serde_json::Value::String(sanitize_string(&s, config)),
        // In the order of the file: the model reads the keys in this order, and hashes depend on it.
        serde_json::Value::Object(map) => serde_json::Value::Object(
            map.into_iter()
                .map(|(k, x)| (k, sanitize_json_value(x, config)))
                .collect(),
        ),
        serde_json::Value::Array(arr) => serde_json::Value::Array(
            arr.into_iter()
                .map(|x| sanitize_json_value(x, config))
                .collect(),
        ),
        other => other,
    }
}

fn lookup_nested<'a>(
    map: &'a serde_json::Map<String, serde_json::Value>,
    col_spec: &str,
) -> Option<&'a serde_json::Value> {
    if let Some(v) = map.get(col_spec) {
        return Some(v);
    }
    let mut cur: &serde_json::Value = return_nested_step(map, col_spec)?;
    for part in col_spec.split('.').skip(1) {
        cur = cur.as_object()?.get(part)?;
    }
    Some(cur)
}

/// Takes the nested column `a.b` out of `map`, or a label in it would stay in the model's text. A
/// plain column is left out by its name.
fn remove_nested(map: &mut serde_json::Map<String, serde_json::Value>, col_spec: &str) {
    if map.contains_key(col_spec) {
        return;
    }
    let Some((head, rest)) = col_spec.split_once('.') else {
        return;
    };
    let Some(serde_json::Value::Object(inner)) = map.get_mut(head) else {
        return;
    };
    if inner.shift_remove(rest).is_none() {
        remove_nested(inner, rest);
    }
    if inner.is_empty() {
        map.shift_remove(head);
    }
}

fn return_nested_step<'a>(
    map: &'a serde_json::Map<String, serde_json::Value>,
    col_spec: &str,
) -> Option<&'a serde_json::Value> {
    let first = col_spec.split('.').next()?;
    map.get(first)
}

fn match_schema_qid(raw_qid: &str, schema: Option<&BTreeMap<String, Question>>) -> String {
    if let Some(questions) = schema {
        if questions.contains_key(raw_qid) {
            return raw_qid.to_string();
        }
        if let Some(found) = questions.keys().find(|k| k.eq_ignore_ascii_case(raw_qid)) {
            return found.clone();
        }
    }
    raw_qid.to_string()
}

fn is_nullish_str(s: &str) -> bool {
    let t = s.trim();
    t.is_empty()
        || t.eq_ignore_ascii_case("null")
        || t.eq_ignore_ascii_case("none")
        || t.eq_ignore_ascii_case("nan")
        || t.eq_ignore_ascii_case("n/a")
}

/// [`canonicalize_gt_value`]. A label that nobody can read stays as it is, and a warning names it: a
/// command that needs no labels can still use the row, and the others check them.
fn read_label(
    qid: &str,
    src_col: &str,
    raw_val: serde_json::Value,
    config: &ImportConfig,
    hf_class_labels: &ClassLabelMap,
    notes: &mut LabelNotes,
) -> Result<Option<serde_json::Value>> {
    let written = raw_val.clone();
    match canonicalize_gt_value(qid, Some(src_col), raw_val, config, hf_class_labels, notes) {
        Err(e) if !config.strict => {
            notes.add_bad_label(format!("{e:#}"));
            Ok(Some(written))
        }
        read => read,
    }
}

fn canonicalize_gt_value(
    qid: &str,
    src_col_hint: Option<&str>,
    raw_val: serde_json::Value,
    config: &ImportConfig,
    hf_class_labels: &BTreeMap<String, Vec<String>>,
    notes: &mut LabelNotes,
) -> Result<Option<serde_json::Value>> {
    if raw_val.is_null() {
        return Ok(None);
    }
    let vmap = config.value_map.get(qid);
    let question = config.schema.as_ref().and_then(|s| s.get(qid));
    if question.is_some_and(is_stand_in) {
        return Ok(Some(raw_val));
    }
    // "none" or "n/a" marks a missing label, unless the question has an option by that name. A label
    // under `default`, or under a level of a taxonomy, can be for each question.
    if let serde_json::Value::String(ref s) = raw_val
        && is_nullish_str(s)
        && !(config.schema.iter().flatten())
            .filter(|(id, _)| *id == qid || qid == "default" || question.is_none())
            .flat_map(|(_, q)| q.render_options())
            .any(|o| {
                let key = o.split(':').next().unwrap_or(&o);
                key.trim().eq_ignore_ascii_case(s.trim())
            })
    {
        return Ok(None);
    }

    let hf_names = src_col_hint
        .and_then(|c| hf_class_labels.get(c))
        .or_else(|| hf_class_labels.get(qid));

    let Some(q) = question else {
        // Schema-less canonicalization: still apply value_map, multi_label_sep, and HF ClassLabel names
        if let Some(sep) = config.multi_label_sep
            && let serde_json::Value::String(s) = &raw_val
        {
            let parts: Vec<serde_json::Value> = s
                .split(sep)
                .map(|p| p.trim())
                .filter(|p| !p.is_empty())
                .map(|p| {
                    let mapped = vmap
                        .and_then(|m| m.get(&p.to_lowercase()))
                        .cloned()
                        .unwrap_or_else(|| p.to_string());
                    serde_json::Value::String(mapped)
                })
                .collect();
            return Ok(Some(serde_json::Value::Array(parts)));
        }
        if let Some(names) = hf_names
            && let Some(idx) = raw_val
                .as_u64()
                .or_else(|| raw_val.as_str().and_then(|s| s.trim().parse::<u64>().ok()))
            && let Some(name) = names.get(idx as usize)
        {
            let mapped = vmap
                .and_then(|m| m.get(&name.to_lowercase()))
                .cloned()
                .unwrap_or_else(|| name.clone());
            return Ok(Some(serde_json::Value::String(mapped)));
        }
        if let serde_json::Value::String(s) = &raw_val
            && let Some(mapped) = vmap.and_then(|m| m.get(&s.trim().to_lowercase()))
        {
            return Ok(Some(serde_json::Value::String(mapped.clone())));
        }
        return Ok(Some(raw_val));
    };

    match q.qtype {
        QuestionType::Choice => {
            let schema_keys = choice_labels(q);
            let mut map_single_choice = |val: &serde_json::Value| -> Result<String> {
                // 1. Check integer ClassLabel mapping first
                if let Some(idx) = val.as_u64().or_else(|| {
                    val.as_str().and_then(|s| {
                        let t = s.trim();
                        (!schema_keys.iter().any(|k| k.eq_ignore_ascii_case(t)))
                            .then(|| t.parse::<u64>().ok())
                            .flatten()
                    })
                }) {
                    if let Some(names) = hf_names
                        && let Some(lbl) = names.get(idx as usize)
                    {
                        let after_vmap = vmap
                            .and_then(|m| m.get(&lbl.to_lowercase()))
                            .map(String::as_str)
                            .unwrap_or(lbl.as_str());
                        if let Some(canon) = schema_keys
                            .iter()
                            .find(|k| k.eq_ignore_ascii_case(after_vmap))
                        {
                            return Ok(canon.clone());
                        }
                        return Ok(after_vmap.to_string());
                    }
                    if config.int_labels_from_schema {
                        if let Some(canon) = schema_keys.get(idx as usize) {
                            return Ok(canon.clone());
                        }
                        bail!(
                            "Integer label index {idx} out of bounds for question '{qid}' ({} options)",
                            schema_keys.len()
                        );
                    }
                }

                let raw_s = match val {
                    serde_json::Value::String(s) => s.trim().to_string(),
                    other => other.to_string(),
                };
                let mapped = vmap
                    .and_then(|m| m.get(&raw_s.to_lowercase()))
                    .cloned()
                    .unwrap_or(raw_s);
                if let Some(canon) = schema_keys.iter().find(|k| k.eq_ignore_ascii_case(&mapped)) {
                    return Ok(canon.clone());
                }
                // A question that only gives its name has no options, and takes every label.
                if schema_keys.is_empty() {
                    return Ok(mapped);
                }
                if config.strict {
                    bail!(
                        "Label '{}' for question '{}' is not in schema options {:?}",
                        mapped,
                        qid,
                        schema_keys
                    );
                }
                notes.add_bad_label(format!(
                    "Question '{qid}': ground-truth label '{mapped}' not in schema options {:?}",
                    schema_keys
                ));
                Ok(mapped)
            };

            if let serde_json::Value::Array(arr) = &raw_val {
                let mut out_arr = Vec::new();
                let mut seen = BTreeSet::new();
                for elem in arr {
                    let c = map_single_choice(elem)?;
                    if seen.insert(c.to_lowercase()) {
                        out_arr.push(serde_json::Value::String(c));
                    }
                }
                return Ok(Some(serde_json::Value::Array(out_arr)));
            }
            if let Some(sep) = config.multi_label_sep
                && let serde_json::Value::String(s) = &raw_val
            {
                let mut out_arr = Vec::new();
                let mut seen = BTreeSet::new();
                for piece in s.split(sep).map(str::trim).filter(|p| !p.is_empty()) {
                    let c = map_single_choice(&serde_json::Value::String(piece.to_string()))?;
                    if seen.insert(c.to_lowercase()) {
                        out_arr.push(serde_json::Value::String(c));
                    }
                }
                return Ok(Some(serde_json::Value::Array(out_arr)));
            }
            let canon = map_single_choice(&raw_val)?;
            Ok(Some(serde_json::Value::String(canon)))
        }
        QuestionType::Score => {
            let raw_str = raw_val.as_str().map(|s| s.trim().to_lowercase());
            let mapped_val = if let Some(ref rs) = raw_str
                && let Some(m) = vmap.and_then(|vm| vm.get(rs))
            {
                m.parse::<f64>()
                    .map_err(|_| anyhow!("Mapped score '{m}' for '{qid}' is not numeric"))?
            } else if let Some(n) = raw_val.as_f64() {
                n
            } else if let Some(ref rs) = raw_str {
                rs.parse::<f64>().map_err(|_| {
                    anyhow!("Score value '{rs}' for question '{qid}' is not a valid number")
                })?
            } else {
                bail!("Score value '{raw_val}' for question '{qid}' must be numeric");
            };

            let shifted = mapped_val + (config.score_offset as f64);
            let max_level = q.render_options().len().saturating_sub(1) as f64;
            if config.strict && (shifted < -1e-9 || shifted > max_level + 1e-9) {
                bail!(
                    "Score {shifted} for question '{qid}' is outside rubric bounds [0, {max_level}]"
                );
            }
            if (shifted - shifted.round()).abs() < 1e-9 {
                Ok(Some(serde_json::json!(shifted.round() as i64)))
            } else {
                let num = serde_json::Number::from_f64(shifted)
                    .ok_or_else(|| anyhow!("Non-finite score for '{qid}'"))?;
                Ok(Some(serde_json::Value::Number(num)))
            }
        }
        QuestionType::Noul => {
            let raw_s = match &raw_val {
                serde_json::Value::Bool(_) => return Ok(Some(raw_val)),
                serde_json::Value::String(s) => s.trim().to_lowercase(),
                serde_json::Value::Number(n) => n.to_string(),
                other => bail!("Invalid noul target '{other}' for '{qid}'"),
            };
            let mapped = vmap.and_then(|m| m.get(&raw_s));
            if mapped.is_none()
                && let Some(n) = raw_val.as_f64()
                && n != 0.0
                && n != 1.0
            {
                bail!("Invalid numeric noul target {n} for '{qid}' (expected 0 or 1)");
            }
            let value = match mapped {
                Some(m) => serde_json::Value::String(m.to_lowercase()),
                None if raw_val.is_number() => raw_val,
                None => serde_json::Value::String(raw_s),
            };
            match parse_noul_ground_truth(&value) {
                Some(b) => Ok(Some(serde_json::Value::Bool(b))),
                None => bail!("Question '{qid}': unrecognized boolean target {value}"),
            }
        }
    }
}

/// [`node_columns`] of `rows`, by what [`canonicalize_gt_value`] reads as a label.
fn columns_of_nodes<'a>(
    rows: impl Iterator<Item = &'a RawRecord>,
    config: &'a ImportConfig,
    class_labels: &ClassLabelMap,
) -> BTreeMap<String, (String, Option<bool>)> {
    let Some(questions) = &config.schema else {
        return BTreeMap::new();
    };
    let strict = ImportConfig {
        strict: true,
        ..config.clone()
    };
    node_columns(rows, questions, |id, column, value| {
        let (value, notes) = (value.clone(), &mut LabelNotes::default());
        canonicalize_gt_value(id, Some(column), value, &strict, class_labels, notes).is_ok()
    })
}

struct ExtractedRecord {
    id: String,
    final_uri: String,
    gt_map: BTreeMap<String, serde_json::Value>,
    metadata: BTreeMap<String, serde_json::Value>,
    evidence_units: Vec<crate::datasource::EvidenceUnit>,
    raw_state: serde_json::Value,
    keeps_text: bool,
}

struct FinalizedRecord {
    item: Option<DataItem>,
    wrong_offsets: Vec<String>,
    bad_labels: Vec<String>,
}

fn canonicalize_record(
    map: RawRecord,
    default_id: &str,
    split_prefix: Option<&str>,
    source_uri: &str,
    config: &ImportConfig,
    hf_class_labels: &BTreeMap<String, Vec<String>>,
    notes: &mut LabelNotes,
) -> Result<Option<DataItem>> {
    let extracted = extract_record(
        map,
        default_id,
        split_prefix,
        source_uri,
        config,
        hf_class_labels,
        notes,
    )?;
    let fin = finalize_extracted_record(extracted, config)?;
    notes.wrong_offsets.extend(fin.wrong_offsets);
    for bad in fin.bad_labels {
        notes.add_bad_label(bad);
    }
    Ok(fin.item)
}

fn extract_record(
    mut map: RawRecord,
    default_id: &str,
    split_prefix: Option<&str>,
    source_uri: &str,
    config: &ImportConfig,
    hf_class_labels: &BTreeMap<String, Vec<String>>,
    notes: &mut LabelNotes,
) -> Result<ExtractedRecord> {
    let mut consumed_cols: HashSet<String> = HashSet::new();

    // 1. Resolve ID. The model never reads one: with it, a row and its copy would be two texts.
    let state_or_meta = |col: &str| {
        config.text_col.as_deref() == Some(col)
            || config.state_cols.iter().any(|c| c == col)
            || config.meta_cols.iter().any(|c| c == col)
    };
    let is_id = |col: &&String| {
        let id = col.eq_ignore_ascii_case("id") || col.eq_ignore_ascii_case("item_id");
        id && !state_or_meta(col)
    };
    let mut id_cols: Vec<String> = map.keys().filter(is_id).cloned().collect();
    // `id` before `item_id`, and each before its other spellings.
    id_cols.sort_by_key(|col| (col.len(), col != "id" && col != "item_id"));
    if let Some(id_col) = &config.id_col {
        id_cols.retain(|col| col != id_col);
        id_cols.insert(0, id_col.clone());
    }
    let candidates = config.id_col.as_ref().map_or(id_cols.len(), |_| 1);
    let id_in = |col: &String| value_to_id_string(lookup_nested(&map, col)?);
    let named_by = (0..candidates).find(|i| id_in(&id_cols[*i]).is_some());
    let resolved_id = named_by.and_then(|i| id_in(&id_cols[i]));
    consumed_cols.extend(id_cols.iter().cloned());
    if let Some(i) = named_by {
        id_cols.remove(i);
    }
    let id = match (resolved_id, split_prefix) {
        (Some(raw_id), Some(pref))
            if raw_id.chars().all(|c| c.is_ascii_digit()) && !raw_id.starts_with(pref) =>
        {
            format!("{pref}:{raw_id}")
        }
        (Some(raw_id), _) => raw_id,
        (None, _) => default_id.to_string(),
    };

    // Preserve existing `source_uri` if re-importing a canonical DataItem
    let final_uri = map
        .get("source_uri")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| source_uri.to_string());
    consumed_cols.insert("source_uri".to_string());

    // 2. Resolve Ground Truth
    let mut gt_map: BTreeMap<String, serde_json::Value> = BTreeMap::new();

    // 2a. Explicit `--label-map qid=src_col`
    for (raw_qid, src_col) in &config.label_map {
        consumed_cols.insert(src_col.clone());
        let qid = match_schema_qid(raw_qid, config.schema.as_ref());
        if let Some(val) = lookup_nested(&map, src_col).cloned()
            && let Some(canon) = read_label(&qid, src_col, val, config, hf_class_labels, notes)?
        {
            gt_map.insert(qid, canon);
        }
    }

    for src_col in config.label_map.values() {
        remove_nested(&mut map, src_col);
    }

    // 2b. The fields and columns that are labels by their name, unless the user gave them another use
    let schema = config.schema.as_ref();
    let beside_state =
        config.text_col.is_some() || !config.state_cols.is_empty() || map.contains_key("state");
    let taken = |col: &str| state_or_meta(col) || consumed_cols.contains(col);
    let columns = label_columns(&map, schema, beside_state, taken, notes);
    consumed_cols.extend(columns.iter().map(|(col, _)| col.clone()));
    let nodes = notes.nodes.clone();
    let mut convert = |qid: &str, col: &str, val: serde_json::Value| {
        read_label(qid, col, val, config, hf_class_labels, notes)
    };
    let mut against = merge_labels(&mut gt_map, &map, &columns, schema, &mut convert)?;

    // 2c. Columns that are called like a question, unless `--label-map` says which ones are labels
    if config.label_map.is_empty() {
        let mut bare: Vec<(String, Option<String>)> = Vec::new();
        let mut others = Vec::new();
        for col in map.keys() {
            let reserved = ["text", "state", "metadata", "evidence_units"].contains(&col.as_str());
            let node = nodes.get(col).map(|(id, labels)| (id.as_str(), *labels));
            if let Some((_, Some(false))) = node {
                others.push(col.clone());
            } else if let Some(qid) = find_question(col, schema).or(node.map(|(id, _)| id))
                && !reserved
                && !state_or_meta(col)
                && !consumed_cols.contains(col)
                // Beside `state` it cannot leak. If its question has an answer, it goes to `metadata`.
                && !(beside_state && gt_map.contains_key(qid))
            {
                bare.push((col.clone(), Some(qid.to_string())));
            }
        }
        consumed_cols.extend(bare.iter().map(|(col, _)| col.clone()));
        against.extend(merge_labels(
            &mut gt_map,
            &map,
            &bare,
            schema,
            &mut convert,
        )?);
        notes.answers.extend(bare.into_iter().map(|(col, _)| col));
        if !beside_state {
            let shown = |c: &String| !consumed_cols.contains(c) && !state_or_meta(c);
            notes.others.extend(others.into_iter().filter(shown));
        }
    } else {
        // The user chose the columns, so another one may disagree.
        against.clear();
        if !beside_state {
            let shown = |c: &&String| !consumed_cols.contains(*c) && !state_or_meta(c);
            let called_like_a_question =
                |c: &&String| nodes.contains_key(*c) || find_question(c, schema).is_some();
            let named = map.keys().filter(shown).filter(called_like_a_question);
            notes.named.extend(named.cloned());
        }
    }
    against.extend(schema.and_then(|s| label_nodes(&mut gt_map, s).err()));
    if config.strict && !against.is_empty() {
        bail!(
            "Item '{id}' has labels that disagree: {}",
            against.join(", ")
        );
    }
    notes.add_conflict(&id, &against);

    // 3. Resolve `metadata` (strictly kept out of model-visible `state`)
    let mut metadata: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    // `shift_remove` keeps the order of the other fields, which is the order the model reads.
    if map.get("metadata").is_some_and(|m| m.is_object())
        && let Some(serde_json::Value::Object(existing_meta)) = map.shift_remove("metadata")
    {
        metadata.extend(existing_meta);
    }
    for meta_col in &config.meta_cols {
        consumed_cols.insert(meta_col.clone());
        if let Some(val) = lookup_nested(&map, meta_col).cloned()
            && !val.is_null()
        {
            metadata.insert(meta_col.clone(), val);
        }
        remove_nested(&mut map, meta_col);
    }

    for other_id in id_cols {
        if let Some(v) = map.get(&other_id)
            && value_to_id_string(v).is_some()
        {
            metadata.entry(other_id).or_insert(v.clone());
        }
    }

    // 4. Resolve model-visible `state`
    if config.text_col.is_some() || !config.state_cols.is_empty() {
        let read = |col: &str| {
            let mut named = config.text_col.iter().chain(&config.state_cols);
            named.any(|c| c == col || c.starts_with(&format!("{col}.")))
        };
        for col in map.keys() {
            if !consumed_cols.contains(col) && !notes.left_out.contains(col) && !read(col) {
                notes.left_out.insert(col.clone());
            }
        }
    }
    let mut evidence_units: Vec<crate::datasource::EvidenceUnit> = Vec::new();
    let raw_state = if let Some(text_col) = &config.text_col {
        let v = lookup_nested(&map, text_col).cloned().ok_or_else(|| {
            anyhow!(
                "Configured --text-col '{text_col}' not found in record keys {:?}",
                map.keys().collect::<Vec<_>>()
            )
        })?;
        match v {
            serde_json::Value::String(s) => serde_json::Value::String(s),
            serde_json::Value::Null => serde_json::Value::String(String::new()),
            other => serde_json::Value::String(other.to_string()),
        }
    } else if !config.state_cols.is_empty() {
        let mut st_obj = serde_json::Map::new();
        for col in &config.state_cols {
            let v = lookup_nested(&map, col).cloned().ok_or_else(|| {
                anyhow!(
                    "Configured state column '{col}' not found in record keys {:?}",
                    map.keys().collect::<Vec<_>>()
                )
            })?;
            st_obj.insert(col.clone(), v);
        }
        serde_json::Value::Object(st_obj)
    } else if let Some(explicit_state) = map.remove("state") {
        // Evidence spans index this state's text: they stay with the item, not in `metadata`.
        if let Some(v) = map.remove("evidence_units") {
            evidence_units = serde_json::from_value(v).unwrap_or_default();
        }
        // Any remaining unconsumed columns when `state` was explicit go into `metadata` so they never vanish or leak
        for (k, v) in map {
            if !consumed_cols.contains(&k) && !v.is_null() {
                metadata.entry(k).or_insert(v);
            }
        }
        explicit_state
    } else {
        map.retain(|k, _| !consumed_cols.contains(k));
        match map.get("text") {
            Some(serde_json::Value::String(s)) if map.len() == 1 => {
                serde_json::Value::String(s.clone())
            }
            _ => serde_json::Value::Object(map),
        }
    };

    Ok(ExtractedRecord {
        id,
        final_uri,
        gt_map,
        metadata,
        evidence_units,
        raw_state,
        keeps_text: schema.into_iter().flatten().any(|(_, q)| keeps_text(q)),
    })
}

fn finalize_extracted_record(
    mut rec: ExtractedRecord,
    config: &ImportConfig,
) -> Result<FinalizedRecord> {
    let mut wrong_offsets = Vec::new();
    let mut bad_labels = Vec::new();
    let mut clean_state = rec.raw_state;
    if !rec.keeps_text {
        let clean = |s: &str| sanitize_string(s, config);
        let counted = counts_bytes(Some(&rec.gt_map), &rec.evidence_units);
        let raw_state = counted.then(|| clean_state.clone());
        clean_state = sanitize_json_value(clean_state, config);
        if let Some(raw_state) = raw_state.filter(|raw| *raw != clean_state) {
            let turns = rec.evidence_units.len();
            let texts = Cleaned::new(&raw_state, &clean_state, &clean);
            if let Err(e) = texts.move_offsets(Some(&mut rec.gt_map), &mut rec.evidence_units) {
                wrong_offsets.push(format!("row '{}': {e}", rec.id));
            }
            if rec.evidence_units.len() < turns {
                bad_labels.push("the cleaning changed a turn, so the turns are left out".into());
            }
        }
        // Validate span byte offsets against the final text even when cleaning left text unchanged.
        for problem in validate_span_offsets(&clean_state, &rec.gt_map) {
            if config.strict {
                bail!("Row '{}': {problem}", rec.id);
            }
            bad_labels.push(problem);
        }
    }
    let is_blank = match &clean_state {
        serde_json::Value::String(s) => s.trim().is_empty(),
        serde_json::Value::Null => true,
        serde_json::Value::Object(m) => {
            m.is_empty()
                || m.values().all(|v| match v {
                    serde_json::Value::String(s) => s.trim().is_empty(),
                    serde_json::Value::Null => true,
                    _ => false,
                })
        }
        _ => false,
    };

    if is_blank {
        if config.drop_empty {
            return Ok(FinalizedRecord {
                item: None,
                wrong_offsets,
                bad_labels,
            });
        }
        if config.strict {
            bail!("Record '{}' has an empty model-visible state", rec.id);
        }
    }

    let mut item = DataItem::new(rec.id, clean_state, rec.final_uri);
    if !rec.gt_map.is_empty() {
        item = item.with_ground_truth(rec.gt_map);
    }
    if !rec.metadata.is_empty() {
        item = item.with_metadata(rec.metadata);
    }
    item.evidence_units = rec.evidence_units;
    Ok(FinalizedRecord {
        item: Some(item),
        wrong_offsets,
        bad_labels,
    })
}

// ============================================================================
// Section 2: Deterministic Leakage-Safe Partitioning (`DatasetSplitter`)
// ============================================================================

/// Target proportions across `train`, `val`, `cal`, and `test`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SplitRatios {
    pub train: f64,
    pub val: f64,
    pub cal: f64,
    pub test: f64,
}

impl Default for SplitRatios {
    fn default() -> Self {
        Self {
            train: 0.70,
            val: 0.10,
            cal: 0.10,
            test: 0.10,
        }
    }
}

impl SplitRatios {
    /// Standard 3-way `80/10/0/10` ratios when `--no-cal` is requested.
    pub fn three_way_no_cal() -> Self {
        Self {
            train: 0.80,
            val: 0.10,
            cal: 0.0,
            test: 0.10,
        }
    }

    /// Parse `"0.70,0.10,0.10,0.10"` (4-way) or `"0.80,0.10,0.10"` (3-way `train,val,test`).
    pub fn from_csv_str(spec: &str) -> Result<Self> {
        let parts: Vec<f64> = spec
            .split(',')
            .map(|s| {
                s.trim()
                    .parse::<f64>()
                    .map_err(|_| anyhow!("Invalid numeric split ratio in '{spec}'"))
            })
            .collect::<Result<_>>()?;
        let raw = match parts.as_slice() {
            [tr, va, ca, te] => Self {
                train: *tr,
                val: *va,
                cal: *ca,
                test: *te,
            },
            [tr, va, te] => Self {
                train: *tr,
                val: *va,
                cal: 0.0,
                test: *te,
            },
            _ => bail!(
                "Expected 4 ratios `train,val,cal,test` (or 3 ratios `train,val,test`), got '{spec}'"
            ),
        };
        raw.validated()
    }

    pub fn validated(self) -> Result<Self> {
        for (name, r) in [
            ("train", self.train),
            ("val", self.val),
            ("cal", self.cal),
            ("test", self.test),
        ] {
            if !r.is_finite() || r < 0.0 {
                bail!("Split ratio '{name}' must be non-negative and finite (got {r})");
            }
        }
        if self.train <= 0.0 || self.test <= 0.0 {
            bail!("Both `train` and `test` split ratios must be strictly positive");
        }
        let sum = self.train + self.val + self.cal + self.test;
        if (sum - 1.0).abs() > 1e-3 {
            bail!("Split ratios must sum to 1.0 (got {sum:.4})");
        }
        Ok(Self {
            train: self.train / sum,
            val: self.val / sum,
            cal: self.cal / sum,
            test: self.test / sum,
        })
    }
}

/// How exact duplicates should be handled prior to split partitioning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DedupAction {
    /// Keep all items, locking exact/template/MinHash near-duplicate clusters into the same split.
    #[default]
    Group,
    /// Drop exact `(normalized_state, ground_truth)` duplicates before grouping & splitting.
    DropExact,
}

impl std::str::FromStr for DedupAction {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "group" | "cluster" => Ok(Self::Group),
            "drop-exact" | "drop_exact" | "drop" => Ok(Self::DropExact),
            other => bail!("Invalid dedup action '{other}'. Options: group, drop-exact"),
        }
    }
}

/// Configuration for `DatasetSplitter`.
#[derive(Debug, Clone)]
pub struct SplitConfig {
    pub ratios: SplitRatios,
    pub seed: u64,
    pub group_col: Option<String>,
    /// Split by the time in this metadata or state column, and not by the labels.
    pub time_col: Option<String>,
    /// MinHash Jaccard threshold in `(0.0, 1.0]` for near-duplicate clustering (default `0.85`).
    pub dedup_sim: f64,
    pub dedup_action: DedupAction,
    /// Fail at a row or label that cannot be read, and at a split without rows.
    pub strict: bool,
}

impl Default for SplitConfig {
    fn default() -> Self {
        Self {
            ratios: SplitRatios::default(),
            seed: 42,
            group_col: None,
            time_col: None,
            dedup_sim: 0.85,
            dedup_action: DedupAction::Group,
            strict: false,
        }
    }
}

/// Per-split digest & item count entry in `dataset_manifest.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitFileMeta {
    pub file: String,
    pub sha256: String,
    pub item_set_digest: String,
    pub state_merkle_sha256: String,
    pub items: usize,
    pub groups: usize,
}

/// Deduplication & leakage-cluster diagnostics in `dataset_manifest.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DedupSummary {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group_col: Option<String>,
    pub threshold: f64,
    pub action: DedupAction,
    pub dropped_exact_duplicates: usize,
    pub clusters_found: usize,
    pub grouped_items: usize,
    pub max_cluster_size: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// Where `--time-col` cut the data.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TimeCuts {
    pub column: String,
    /// The time at which `val`, `cal`, and `test` start, as a row of the data writes it.
    pub starts: BTreeMap<String, serde_json::Value>,
}

/// Cryptographic provenance and support manifest written alongside `{train,val,cal,test}.jsonl`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetManifest {
    pub manifest_version: String,
    pub split_id: String,
    pub created_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_sha256: Option<String>,
    pub source_item_set_digest: String,
    pub schema_digest: String,
    pub seed: u64,
    pub ratios: SplitRatios,
    pub dedup: DedupSummary,
    pub splits: BTreeMap<String, SplitFileMeta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_cuts: Option<TimeCuts>,
    /// `question_id -> label -> split_name -> support_count`
    pub per_question_support: BTreeMap<String, BTreeMap<String, BTreeMap<String, usize>>>,
    /// `--trajectory-format` / `--preprocessor` that produced the split files (`null` if neither).
    #[serde(default)]
    pub preprocessor: Option<PreprocessorRecord>,
}

/// In-memory result returned by `DatasetSplitter::split_items`.
#[derive(Debug, Clone)]
pub struct SplitOutput {
    pub splits: BTreeMap<String, Vec<DataItem>>,
    pub manifest: DatasetManifest,
}

/// 128-permutation MinHash + `16 x 8` Banded LSH engine for $O(N)$ near-duplicate detection.
///
/// Strings with fewer than 4 whitespace-delimited words return `None` for signatures so tiny
/// generic utterances (`"Thanks"`, `"Help me"`) never form giant false-positive LSH hubs.
pub struct MinHashIndex {
    a: [u64; MINHASH_NUM_PERM],
    b: [u64; MINHASH_NUM_PERM],
}

impl MinHashIndex {
    pub fn new(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed ^ 0x4D49_4E48_4153_4831);
        let mut a = [0u64; MINHASH_NUM_PERM];
        let mut b = [0u64; MINHASH_NUM_PERM];
        for k in 0..MINHASH_NUM_PERM {
            a[k] = sm.next_u64() | 1; // odd multiplier in Z_{2^64}
            b[k] = sm.next_u64();
        }
        Self { a, b }
    }

    /// Compute 128-permutation MinHash over character 5-grams of `normalized_text`.
    /// Returns `None` if `normalized_text` has fewer than 4 words.
    pub fn signature(&self, normalized_text: &str) -> Option<[u64; MINHASH_NUM_PERM]> {
        if normalized_text.split_whitespace().take(4).count() < 4 {
            return None;
        }
        let mut shingle_hashes = Vec::new();
        if normalized_text.is_ascii() {
            let bytes = normalized_text.as_bytes();
            if bytes.len() <= 5 {
                shingle_hashes.push(fnv1a64(bytes));
            } else {
                shingle_hashes.reserve(bytes.len() - 4);
                for win in bytes.windows(5) {
                    shingle_hashes.push(fnv1a64(win));
                }
                shingle_hashes.sort_unstable();
                shingle_hashes.dedup();
            }
        } else {
            let mut starts: Vec<usize> = normalized_text.char_indices().map(|(i, _)| i).collect();
            let char_count = starts.len();
            if char_count <= 5 {
                shingle_hashes.push(fnv1a64(normalized_text.as_bytes()));
            } else {
                starts.push(normalized_text.len());
                shingle_hashes.reserve(char_count - 4);
                let bytes = normalized_text.as_bytes();
                for i in 0..=char_count - 5 {
                    shingle_hashes.push(fnv1a64(&bytes[starts[i]..starts[i + 5]]));
                }
                shingle_hashes.sort_unstable();
                shingle_hashes.dedup();
            }
        }
        if shingle_hashes.is_empty() {
            return None;
        }

        let mut sig = [u64::MAX; MINHASH_NUM_PERM];
        let a = &self.a;
        let b = &self.b;
        for &sh in &shingle_hashes {
            for k in 0..MINHASH_NUM_PERM {
                let h = a[k].wrapping_mul(sh).wrapping_add(b[k]);
                if h < sig[k] {
                    sig[k] = h;
                }
            }
        }
        Some(sig)
    }

    /// Compute only the 16 compact 64-bit LSH band hashes, discarding the 1 KiB signature.
    pub(crate) fn band_hashes(&self, normalized_text: &str) -> Option<[u64; LSH_BANDS]> {
        let sig = self.signature(normalized_text)?;
        let mut out = [0u64; LSH_BANDS];
        for (b, slot) in out.iter_mut().enumerate() {
            *slot = Self::band_hash(&sig, b);
        }
        Some(out)
    }

    #[inline]
    pub fn jaccard_estimate(a: &[u64; MINHASH_NUM_PERM], b: &[u64; MINHASH_NUM_PERM]) -> f64 {
        let matches = a.iter().zip(b.iter()).filter(|(x, y)| x == y).count();
        matches as f64 / MINHASH_NUM_PERM as f64
    }

    pub fn band_hash(sig: &[u64; MINHASH_NUM_PERM], band: usize) -> u64 {
        let start = band * LSH_ROWS_PER_BAND;
        let mut bytes = [0u8; LSH_ROWS_PER_BAND * 8];
        for r in 0..LSH_ROWS_PER_BAND {
            let le = sig[start + r].to_le_bytes();
            bytes[r * 8..(r + 1) * 8].copy_from_slice(&le);
        }
        fnv1a64(&bytes)
    }
}

pub(crate) struct DisjointSet {
    parent: Vec<u32>,
    rank: Vec<u8>,
}

impl DisjointSet {
    pub(crate) fn new(n: usize) -> Self {
        Self {
            parent: (0..n as u32).collect(),
            rank: vec![0; n],
        }
    }

    pub(crate) fn find(&mut self, mut x: usize) -> usize {
        let mut cur = x as u32;
        while self.parent[cur as usize] != cur {
            let p = self.parent[cur as usize];
            let gp = self.parent[p as usize];
            self.parent[cur as usize] = gp;
            cur = gp;
        }
        x = cur as usize;
        x
    }

    pub(crate) fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        if self.rank[ra] < self.rank[rb] {
            self.parent[ra] = rb as u32;
        } else if self.rank[ra] > self.rank[rb] {
            self.parent[rb] = ra as u32;
        } else {
            self.parent[rb] = ra as u32;
            self.rank[ra] = self.rank[ra].saturating_add(1);
        }
    }
}

/// Band-by-band LSH near-duplicate union using only compact `[u64; 16]` band hashes in RAM and
/// recomputing 1 KiB MinHash signatures on demand for LSH candidate pairs only.
///
/// Produces the exact same connected components as building all 16 band buckets in a `BTreeMap`
/// and scanning each bucket's 64-item forward window.
pub(crate) fn run_lsh_union<F>(
    bands: &[[u64; LSH_BANDS]],
    has_sig: &[u8],
    uf: &mut DisjointSet,
    mh: &MinHashIndex,
    dedup_sim: f64,
    fetch_norm_text: F,
    progress_label: Option<&str>,
) -> Result<()>
where
    F: Fn(usize) -> Result<String> + Sync,
{
    const MAX_SIG_CACHE: usize = 150_000;
    const PAIR_BATCH: usize = 100_000;

    let n = bands.len();
    let pb = progress_label.map(|lbl| data_progress(Some(LSH_BANDS as u64), lbl));
    let mut entries: Vec<(u64, u32)> = Vec::with_capacity(n);
    let mut sig_cache: HashMap<u32, [u64; MINHASH_NUM_PERM]> = HashMap::new();

    for b in 0..LSH_BANDS {
        entries.clear();
        for (idx, (row_bands, &sig)) in bands.iter().zip(has_sig.iter()).enumerate() {
            if sig != 0 {
                entries.push((row_bands[b], idx as u32));
            }
        }
        entries.par_sort_unstable();

        let mut candidates: Vec<(u32, u32)> = Vec::new();
        let mut start = 0usize;
        while start < entries.len() {
            let h = entries[start].0;
            let mut end = start + 1;
            while end < entries.len() && entries[end].0 == h {
                end += 1;
            }
            let run_len = end - start;
            if run_len >= 2 {
                for pos in 0..run_len {
                    let i = entries[start + pos].1;
                    let window_end = (pos + 64).min(run_len);
                    for k in pos + 1..window_end {
                        let j = entries[start + k].1;
                        if uf.find(i as usize) != uf.find(j as usize) {
                            candidates.push((i, j));
                        }
                    }
                }
            }
            start = end;
        }

        for pair_chunk in candidates.chunks(PAIR_BATCH) {
            let mut missing: Vec<u32> = Vec::new();
            for &(i, j) in pair_chunk {
                if !sig_cache.contains_key(&i) {
                    missing.push(i);
                }
                if !sig_cache.contains_key(&j) {
                    missing.push(j);
                }
            }
            missing.sort_unstable();
            missing.dedup();

            if sig_cache.len() + missing.len() > MAX_SIG_CACHE {
                sig_cache.clear();
                missing.clear();
                for &(i, j) in pair_chunk {
                    missing.push(i);
                    missing.push(j);
                }
                missing.sort_unstable();
                missing.dedup();
            }

            if !missing.is_empty() {
                let computed: Vec<(u32, Option<[u64; MINHASH_NUM_PERM]>)> = missing
                    .par_iter()
                    .map(|&idx| -> Result<_> {
                        let norm = fetch_norm_text(idx as usize)?;
                        Ok((idx, mh.signature(&norm)))
                    })
                    .collect::<Result<_>>()?;
                for (idx, sig) in computed {
                    if let Some(s) = sig {
                        sig_cache.insert(idx, s);
                    }
                }
            }

            let matched: Vec<(u32, u32)> = pair_chunk
                .par_iter()
                .filter_map(|&(i, j)| {
                    let sig_i = sig_cache.get(&i)?;
                    let sig_j = sig_cache.get(&j)?;
                    (MinHashIndex::jaccard_estimate(sig_i, sig_j) >= dedup_sim).then_some((i, j))
                })
                .collect();

            for (i, j) in matched {
                uf.union(i as usize, j as usize);
            }
        }

        if let Some(ref pb) = pb {
            pb.inc(1);
        }
    }
    if let Some(pb) = pb {
        pb.finish_and_clear();
    }
    Ok(())
}

/// Computes leakage clusters (explicit `group_col` + template SHA-256 + MinHash LSH) directly on
/// `items`, numbered by first-seen row (`0, 1, ...`). Shared by `dataset doctor` so it never has
/// to run a full `DatasetSplitter::split_items` just to obtain cluster IDs.
pub(crate) fn compute_leakage_clusters(
    items: &[DataItem],
    group_col: Option<&str>,
    dedup_sim: f64,
    seed: u64,
) -> Result<Vec<usize>> {
    let n = items.len();
    if n < 2 {
        return Ok(vec![0; n]);
    }
    let mut uf = DisjointSet::new(n);

    if let Some(gcol) = group_col {
        let mut by_group: HashMap<String, usize> = HashMap::new();
        for (idx, item) in items.iter().enumerate() {
            let val = item
                .metadata
                .get(gcol)
                .or_else(|| item.state.as_object().and_then(|o| o.get(gcol)));
            if let Some(gv) = val.and_then(value_to_id_string) {
                if let Some(&first_idx) = by_group.get(&gv) {
                    uf.union(first_idx, idx);
                } else {
                    by_group.insert(gv, idx);
                }
            }
        }
    }

    let use_lsh = dedup_sim > 0.0 && dedup_sim < 1.0;
    let mh = use_lsh.then(|| MinHashIndex::new(seed));

    if dedup_sim > 0.0 {
        let per_row: Vec<(Option<[u8; 32]>, [u64; LSH_BANDS], u8)> = items
            .par_iter()
            .map(|it| {
                let norm = normalize_state_for_leakage(&it.state_text());
                let tmpl = normalize_template_from_normalized(&norm);
                let tmpl_hash = (!tmpl.is_empty()).then(|| sha256_bytes(tmpl.as_bytes()));
                let (bh, has) = match &mh {
                    Some(m) => match m.band_hashes(&norm) {
                        Some(h) => (h, 1u8),
                        None => ([0u64; LSH_BANDS], 0u8),
                    },
                    None => ([0u64; LSH_BANDS], 0u8),
                };
                (tmpl_hash, bh, has)
            })
            .collect();

        let mut by_template: HashMap<[u8; 32], u32> = HashMap::with_capacity(n);
        let mut bands = if use_lsh {
            Vec::with_capacity(n)
        } else {
            Vec::new()
        };
        let mut has_sig = if use_lsh {
            Vec::with_capacity(n)
        } else {
            Vec::new()
        };
        for (idx, (tmpl_h, bh, has)) in per_row.into_iter().enumerate() {
            if let Some(h) = tmpl_h {
                if let Some(&first) = by_template.get(&h) {
                    uf.union(first as usize, idx);
                } else {
                    by_template.insert(h, idx as u32);
                }
            }
            if use_lsh {
                bands.push(bh);
                has_sig.push(has);
            }
        }
        drop(by_template);

        if let Some(ref m) = mh {
            run_lsh_union(
                &bands,
                &has_sig,
                &mut uf,
                m,
                dedup_sim,
                |idx| Ok(normalize_state_for_leakage(&items[idx].state_text())),
                None,
            )?;
        }
    }

    let mut numbers: HashMap<usize, usize> = HashMap::new();
    let mut cluster = Vec::with_capacity(n);
    for idx in 0..n {
        let root = uf.find(idx);
        let next = numbers.len();
        cluster.push(*numbers.entry(root).or_insert(next));
    }
    Ok(cluster)
}

/// Compact group unit for stratification without per-group heap allocations.
struct CompactGroup {
    det_hash: u64,
    member_start: u32,
    member_len: u32,
    count_start: u32,
    count_len: u32,
}

impl CompactGroup {
    #[inline]
    fn group_id(&self) -> String {
        format!("grp_{:012x}", self.det_hash & 0xFFFF_FFFF_FFFF)
    }
}

struct SplitPlan {
    active_splits: Vec<(&'static str, f64, usize)>,
    /// Per split (in `BTreeMap` alphabetical order): `(item_idx, optional_group_id_for_tag)`.
    split_assignments: BTreeMap<String, Vec<(u32, Option<String>)>>,
    split_group_counts: BTreeMap<String, usize>,
    clusters_found: usize,
    grouped_items: usize,
    max_cluster_size: usize,
    dedup_warnings: Vec<String>,
    time_cuts: Option<TimeCuts>,
    /// Per split (by split_idx) -> counts per stratum (for fast `per_question_support`).
    split_stratum_counts: Vec<Vec<usize>>,
}

type SplitTimeInfo<'a> = (
    &'a str,
    &'a [Option<(i64, bool)>],
    &'a [Option<serde_json::Value>],
);

/// Shared deterministic group-formation, stratification / time-cut assignment, and shuffling logic
/// used by both streaming `split_to_dir` and in-memory `split_items`.
#[allow(clippy::too_many_arguments)]
fn build_split_plan(
    n: usize,
    uf: &mut DisjointSet,
    row_ids: &[Box<str>],
    strata_data: &[u32],
    strata_offsets: &[u32],
    num_strata: usize,
    time_info: Option<SplitTimeInfo<'_>>,
    config: &SplitConfig,
    ratios: SplitRatios,
) -> Result<SplitPlan> {
    // Materialize atomic leakage groups in ascending root order using flat CSR arrays.
    let mut roots = vec![0u32; n];
    let mut root_to_comp: BTreeMap<u32, u32> = BTreeMap::new();
    let mut comp_sizes: Vec<u32> = Vec::new();
    for (idx, root_slot) in roots.iter_mut().enumerate() {
        let r = uf.find(idx) as u32;
        *root_slot = r;
        let next_c = comp_sizes.len() as u32;
        let cid = *root_to_comp.entry(r).or_insert_with(|| {
            comp_sizes.push(0);
            next_c
        });
        comp_sizes[cid as usize] += 1;
    }

    let num_comps = comp_sizes.len();
    let mut comp_starts = vec![0u32; num_comps + 1];
    for c in 0..num_comps {
        comp_starts[c + 1] = comp_starts[c] + comp_sizes[c];
    }
    let mut write_pos = comp_starts[..num_comps].to_vec();
    let mut comp_members = vec![0u32; n];
    for (idx, &r) in roots.iter().enumerate() {
        let cid = root_to_comp[&r] as usize;
        let pos = write_pos[cid] as usize;
        comp_members[pos] = idx as u32;
        write_pos[cid] += 1;
    }
    drop(roots);
    drop(root_to_comp);
    drop(write_pos);

    let mut clusters_found = 0usize;
    let mut grouped_items = 0usize;
    let mut max_cluster_size = 0usize;
    for &sz in &comp_sizes {
        let sz = sz as usize;
        max_cluster_size = max_cluster_size.max(sz);
        if sz > 1 {
            clusters_found += 1;
            grouped_items += sz;
        }
    }
    let mut dedup_warnings = Vec::new();
    if max_cluster_size > (n / 20).max(5) {
        dedup_warnings.push(format!(
            "Largest near-duplicate/entity group spans {max_cluster_size} items ({:.1}% of dataset)",
            (max_cluster_size as f64 / n as f64) * 100.0
        ));
    }

    // Build compact groups + flat CSR counts (zero per-group BTreeMap heap allocations!).
    let mut group_counts_data: Vec<(u32, u32)> = Vec::with_capacity(strata_data.len());
    let mut groups: Vec<CompactGroup> = Vec::with_capacity(num_comps);
    let mut scratch_counts: Vec<u32> = Vec::new();

    for c in 0..num_comps {
        let m_start = comp_starts[c];
        let m_end = comp_starts[c + 1];
        let members = &comp_members[m_start as usize..m_end as usize];
        let min_id = members
            .iter()
            .map(|&i| row_ids[i as usize].as_ref())
            .min()
            .unwrap_or("");
        let mut seed_buf = Vec::with_capacity(8 + min_id.len());
        seed_buf.extend_from_slice(&config.seed.to_le_bytes());
        seed_buf.extend_from_slice(min_id.as_bytes());
        let det_hash = sha256_u64_prefix(&seed_buf);

        let c_start = group_counts_data.len() as u32;
        if members.len() == 1 {
            let i = members[0] as usize;
            let s0 = strata_offsets[i] as usize;
            let s1 = strata_offsets[i + 1] as usize;
            for &s_idx in &strata_data[s0..s1] {
                group_counts_data.push((s_idx, 1));
            }
        } else {
            scratch_counts.clear();
            for &i in members {
                let s0 = strata_offsets[i as usize] as usize;
                let s1 = strata_offsets[i as usize + 1] as usize;
                scratch_counts.extend_from_slice(&strata_data[s0..s1]);
            }
            scratch_counts.sort_unstable();
            let mut p = 0;
            while p < scratch_counts.len() {
                let s_idx = scratch_counts[p];
                let mut q = p + 1;
                while q < scratch_counts.len() && scratch_counts[q] == s_idx {
                    q += 1;
                }
                group_counts_data.push((s_idx, (q - p) as u32));
                p = q;
            }
        }
        let c_len = group_counts_data.len() as u32 - c_start;
        groups.push(CompactGroup {
            det_hash,
            member_start: m_start,
            member_len: m_end - m_start,
            count_start: c_start,
            count_len: c_len,
        });
    }

    // Sort deterministically: `group_id` is a monotone function of `det_hash`, so stable sort on
    // `det_hash` produces the exact same order as `groups.sort_by_key(|g| (g.det_hash, g.group_id))`.
    groups.sort_by_key(|g| g.det_hash);

    let mut active_splits: Vec<(&'static str, f64, usize)> = vec![("train", ratios.train, 0)];
    if ratios.val > 0.0 {
        active_splits.push(("val", ratios.val, 3));
    }
    if ratios.cal > 0.0 {
        active_splits.push(("cal", ratios.cal, 2));
    }
    active_splits.push(("test", ratios.test, 1));
    let num_splits = active_splits.len();
    let train_split_idx = 0usize;
    let test_split_idx = active_splits
        .iter()
        .position(|(name, _, _)| *name == "test")
        .unwrap_or(num_splits - 1);

    let desired_items: Vec<f64> = active_splits
        .iter()
        .map(|(_, r, _)| *r * n as f64)
        .collect();
    let mut total_per_stratum = vec![0usize; num_strata];
    let mut groups_per_stratum = vec![0usize; num_strata];
    for g in &groups {
        let cs = &group_counts_data[g.count_start as usize..(g.count_start + g.count_len) as usize];
        for &(l, c) in cs {
            total_per_stratum[l as usize] += c as usize;
            groups_per_stratum[l as usize] += 1;
        }
    }

    let mut assigned_split: Vec<Option<usize>> = vec![None; groups.len()];
    let mut assigned_items = vec![0usize; num_splits];
    let mut assigned_stratum = vec![vec![0usize; num_strata]; num_splits];

    let mut order: Vec<(usize, usize)> = Vec::new();
    for (gi, g) in groups.iter().enumerate() {
        let cs = &group_counts_data[g.count_start as usize..(g.count_start + g.count_len) as usize];
        if let Some(rarest_l) = cs
            .iter()
            .map(|&(l, _)| l as usize)
            .min_by_key(|&l| (total_per_stratum[l], l))
        {
            order.push((gi, rarest_l));
        }
    }
    order.par_sort_unstable_by_key(|&(gi, l)| {
        (
            std::cmp::Reverse(groups[gi].member_len),
            total_per_stratum[l],
            l,
            gi,
        )
    });

    let mut time_cuts = None;
    if let Some((column, times, raw_vals)) = time_info {
        let group_slices: Vec<&[u32]> = groups
            .iter()
            .map(|g| {
                &comp_members[g.member_start as usize..(g.member_start + g.member_len) as usize]
            })
            .collect();
        let (by_time, cuts) = split_by_time_compact(
            column,
            row_ids,
            times,
            raw_vals,
            &group_slices,
            &active_splits,
            &mut dedup_warnings,
        )?;
        assigned_split = by_time;
        time_cuts = Some(cuts);
        order.clear();
    }

    // 3-pass chi-square stratified group assignment.
    for _ in 0..3 {
        for &(gi, rarest_l) in &order {
            let g = &groups[gi];
            let w = g.member_len as usize;
            let cs =
                &group_counts_data[g.count_start as usize..(g.count_start + g.count_len) as usize];
            if let Some(s) = assigned_split[gi].take() {
                assigned_items[s] -= w;
                for &(l, c) in cs {
                    assigned_stratum[s][l as usize] -= c as usize;
                }
            }

            let chosen_s = if assigned_stratum[train_split_idx][rarest_l] == 0 {
                train_split_idx
            } else if groups_per_stratum[rarest_l] < num_splits
                && assigned_stratum[test_split_idx][rarest_l] == 0
            {
                test_split_idx
            } else {
                let growth = |s: usize| -> f64 {
                    let grow = |add: usize, missing: f64, want: f64| {
                        add as f64 * (add as f64 - 2.0 * missing) / want
                    };
                    let labels: f64 = cs
                        .iter()
                        .map(|&(l, c)| {
                            let want = active_splits[s].1 * total_per_stratum[l as usize] as f64;
                            grow(
                                c as usize,
                                want - assigned_stratum[s][l as usize] as f64,
                                want,
                            )
                        })
                        .sum();
                    let missing = desired_items[s] - assigned_items[s] as f64;
                    labels + grow(w, missing, desired_items[s])
                };
                (0..num_splits)
                    .min_by(|&sa, &sb| {
                        growth(sa)
                            .total_cmp(&growth(sb))
                            .then_with(|| active_splits[sa].2.cmp(&active_splits[sb].2))
                    })
                    .unwrap_or(train_split_idx)
            };

            assigned_split[gi] = Some(chosen_s);
            assigned_items[chosen_s] += w;
            for &(l, c) in cs {
                assigned_stratum[chosen_s][l as usize] += c as usize;
            }
        }
    }

    // Assign unlabeled groups proportionally to remaining deficits.
    let mut unlabeled_groups: Vec<usize> = (0..groups.len())
        .filter(|&gi| assigned_split[gi].is_none())
        .collect();
    unlabeled_groups.sort_by_key(|&gi| {
        (
            std::cmp::Reverse(groups[gi].member_len),
            groups[gi].det_hash,
        )
    });
    for gi in unlabeled_groups {
        let w = groups[gi].member_len as usize;
        let chosen_s = (0..num_splits)
            .max_by(|&sa, &sb| {
                let rem_a =
                    (desired_items[sa] - assigned_items[sa] as f64) / desired_items[sa].max(1.0);
                let rem_b =
                    (desired_items[sb] - assigned_items[sb] as f64) / desired_items[sb].max(1.0);
                rem_a
                    .total_cmp(&rem_b)
                    .then_with(|| active_splits[sb].2.cmp(&active_splits[sa].2))
            })
            .unwrap_or(train_split_idx);
        assigned_split[gi] = Some(chosen_s);
        assigned_items[chosen_s] += w;
    }

    // Guarantee non-empty train and test when n >= num_splits.
    if time_cuts.is_none()
        && assigned_items[test_split_idx] == 0
        && let Some(donor_gi) = (0..groups.len())
            .filter(|&gi| assigned_split[gi] == Some(train_split_idx))
            .min_by_key(|&gi| (groups[gi].member_len, groups[gi].det_hash))
        && assigned_items[train_split_idx] > groups[donor_gi].member_len as usize
    {
        let w = groups[donor_gi].member_len as usize;
        let cs = &group_counts_data[groups[donor_gi].count_start as usize
            ..(groups[donor_gi].count_start + groups[donor_gi].count_len) as usize];
        assigned_split[donor_gi] = Some(test_split_idx);
        assigned_items[train_split_idx] -= w;
        assigned_items[test_split_idx] += w;
        for &(l, c) in cs {
            assigned_stratum[train_split_idx][l as usize] -= c as usize;
            assigned_stratum[test_split_idx][l as usize] += c as usize;
        }
    }

    // Recompute exact split_stratum_counts when time_cuts was used (since chi2 loop was skipped).
    if time_cuts.is_some() {
        for slot in &mut assigned_stratum {
            slot.fill(0);
        }
        for (gi, g) in groups.iter().enumerate() {
            let s = assigned_split[gi].unwrap_or(train_split_idx);
            let cs =
                &group_counts_data[g.count_start as usize..(g.count_start + g.count_len) as usize];
            for &(l, c) in cs {
                assigned_stratum[s][l as usize] += c as usize;
            }
        }
    }

    // Build per-split shuffled index lists (in `BTreeMap` alphabetical key order, matching `main`!).
    let mut split_assignments: BTreeMap<String, Vec<(u32, Option<String>)>> = BTreeMap::new();
    let mut split_group_counts: BTreeMap<String, usize> = BTreeMap::new();
    for (name, _, _) in &active_splits {
        split_assignments.insert((*name).to_string(), Vec::new());
        split_group_counts.insert((*name).to_string(), 0);
    }

    for (gi, g) in groups.iter().enumerate() {
        let s_idx = assigned_split[gi].unwrap_or(train_split_idx);
        let s_name = active_splits[s_idx].0;
        *split_group_counts.entry(s_name.to_string()).or_insert(0) += 1;
        let record_group_tag = g.member_len > 1 || config.group_col.is_some();
        let tag = record_group_tag.then(|| g.group_id());
        let bucket = split_assignments.get_mut(s_name).unwrap();
        let members =
            &comp_members[g.member_start as usize..(g.member_start + g.member_len) as usize];
        for &item_idx in members {
            bucket.push((item_idx, tag.clone()));
        }
    }

    let empty: Vec<&str> = active_splits
        .iter()
        .map(|(name, _, _)| *name)
        .filter(|name| split_assignments[*name].is_empty())
        .collect();
    if !empty.is_empty() {
        let same_time = match time_cuts {
            Some(_) => ". Rows of one time stay in one split too",
            None => "",
        };
        let problem = format!(
            "{}: no rows. Rows that repeat each other stay in one split, and these {n} rows are only {} group(s){same_time}. Add other rows, change `--ratios`, or raise `--dedup-sim`",
            empty.join(", "),
            groups.len()
        );
        if config.strict {
            bail!("{problem}");
        }
        dedup_warnings.push(problem);
    }

    let mut rng = DeterministicRng::new(config.seed ^ 0x5350_4C49_545F_5348);
    for vec in split_assignments.values_mut() {
        rng.shuffle(vec);
    }

    Ok(SplitPlan {
        active_splits,
        split_assignments,
        split_group_counts,
        clusters_found,
        grouped_items,
        max_cluster_size,
        dedup_warnings,
        time_cuts,
        split_stratum_counts: assigned_stratum,
    })
}

pub struct DatasetSplitter;

impl DatasetSplitter {
    /// Partition `input_path` into leakage-free, group-aware stratified splits and write them
    /// atomically to `out_dir`, streaming row-by-row with compact per-row metadata and band hashes.
    pub fn split_to_dir(
        config: &SplitConfig,
        input_path: &Path,
        questions: &BTreeMap<String, Question>,
        out_dir: &Path,
    ) -> Result<DatasetManifest> {
        let replaced = |name| same_file(&out_dir.join(format!("{name}.jsonl")), input_path);
        if ["train", "val", "cal", "test"].iter().any(replaced) {
            bail!(
                "--out-dir would replace {}, which --file reads. Choose another directory.",
                input_path.display()
            );
        }
        let ratios = config.ratios.validated()?;
        let reading = ImportConfig {
            strict: config.strict,
            ..ImportConfig::reading(Some(questions))
        };
        let transform = item_transform().for_file(input_path)?;

        // Stage canonicalized JSONL lines in `out_dir.parent()` (if existing) or temp dir so we
        // never create `out_dir` before input validation succeeds.
        let stage_dir = out_dir
            .parent()
            .filter(|p| !p.as_os_str().is_empty() && p.is_dir())
            .unwrap_or_else(|| Path::new("."));
        let mut stage = StagingFile::create_in(stage_dir, "split")?;

        let (name, _) = unpacked(input_path);
        let stem = name
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("item")
            .to_string();
        let place = input_path.display().to_string();

        let use_lsh = config.dedup_sim > 0.0 && config.dedup_sim < 1.0;
        let mh = use_lsh.then(|| MinHashIndex::new(config.seed));

        // Compact per-row state accumulated during Pass 1.
        let mut raw_item_digests: Vec<[u8; 32]> = Vec::new();
        let mut seen_exact: HashSet<[u8; 32]> = HashSet::new();
        let mut dropped_exact_duplicates = 0usize;

        let mut row_spans: Vec<(u64, u32)> = Vec::new();
        let mut row_ids: Vec<Box<str>> = Vec::new();
        let mut item_digests: Vec<[u8; 32]> = Vec::new();
        let mut state_hashes: Vec<[u8; 32]> = Vec::new();
        let mut strata_key_to_idx: BTreeMap<(String, String), u32> = BTreeMap::new();
        let mut strata_keys: Vec<(String, String)> = Vec::new();
        let mut strata_data: Vec<u32> = Vec::new();
        let mut strata_offsets: Vec<u32> = vec![0];
        let mut had_dup_array_label = false;

        let mut uf_edges: Vec<(u32, u32)> = Vec::new();
        let mut by_group: HashMap<String, u32> = HashMap::new();
        let mut saw_group_col = false;
        let mut by_template: HashMap<[u8; 32], u32> = HashMap::new();
        let mut bands: Vec<[u64; LSH_BANDS]> = Vec::new();
        let mut has_sig: Vec<u8> = Vec::new();
        let mut time_parsed: Vec<Option<(i64, bool)>> = Vec::new();
        let mut time_raw: Vec<Option<serde_json::Value>> = Vec::new();

        let mut loader = Loader::new(&reading, false);
        let src_sha =
            loader.stream_file_with_sha(input_path, &stem, &place, &place, &mut |batch| {
                let batch = transform.apply(batch)?;
                // Parallel per-batch hashing, serialization, template masking, and LSH band hashes.
                struct BatchPrecomp {
                    item_digest: [u8; 32],
                    state_hash: [u8; 32],
                    exact_key: Option<[u8; 32]>,
                    tmpl_hash: Option<[u8; 32]>,
                    band_hashes: [u64; LSH_BANDS],
                    has_sig: u8,
                    json_line: Vec<u8>,
                }
                let precomp: Vec<BatchPrecomp> = batch
                    .par_iter()
                    .map(|item| -> Result<BatchPrecomp> {
                        let state_txt = item.state_text();
                        let state_hash = sha256_bytes(state_txt.as_bytes());
                        let gt_bytes = serde_json::to_vec(&item.ground_truth).unwrap_or_default();
                        let state_hex = to_hex(&state_hash);
                        let gt_hex = sha256_hex(&gt_bytes);
                        let mut ih = Sha256::new();
                        ih.update(item.id.as_bytes());
                        ih.update([0x1f]);
                        ih.update(state_hex.as_bytes());
                        ih.update([0x1f]);
                        ih.update(gt_hex.as_bytes());
                        let item_digest: [u8; 32] = ih.finalize().into();

                        let need_norm =
                            config.dedup_action == DedupAction::DropExact || config.dedup_sim > 0.0;
                        let norm = need_norm.then(|| normalize_state_for_leakage(&state_txt));

                        let exact_key = if config.dedup_action == DedupAction::DropExact {
                            let mut eh = Sha256::new();
                            eh.update(norm.as_deref().unwrap_or_default().as_bytes());
                            eh.update([0x1f]);
                            eh.update(&gt_bytes);
                            Some(eh.finalize().into())
                        } else {
                            None
                        };

                        let tmpl_hash = if config.dedup_sim > 0.0 {
                            let tmpl = normalize_template_from_normalized(
                                norm.as_deref().unwrap_or_default(),
                            );
                            (!tmpl.is_empty()).then(|| sha256_bytes(tmpl.as_bytes()))
                        } else {
                            None
                        };

                        let (band_hashes, has_sig) = match &mh {
                            Some(m) => match m.band_hashes(norm.as_deref().unwrap_or_default()) {
                                Some(h) => (h, 1u8),
                                None => ([0u64; LSH_BANDS], 0u8),
                            },
                            None => ([0u64; LSH_BANDS], 0u8),
                        };

                        let json_line = serde_json::to_vec(item)?;
                        Ok(BatchPrecomp {
                            item_digest,
                            state_hash,
                            exact_key,
                            tmpl_hash,
                            band_hashes,
                            has_sig,
                            json_line,
                        })
                    })
                    .collect::<Result<_>>()?;

                for (item, pc) in batch.into_iter().zip(precomp) {
                    raw_item_digests.push(pc.item_digest);
                    if let Some(ek) = pc.exact_key
                        && !seen_exact.insert(ek)
                    {
                        dropped_exact_duplicates += 1;
                        continue;
                    }

                    let idx = row_spans.len() as u32;
                    let span = stage.append_line(&pc.json_line)?;
                    row_spans.push(span);
                    row_ids.push(item.id.clone().into_boxed_str());
                    item_digests.push(pc.item_digest);
                    state_hashes.push(pc.state_hash);

                    // Extract stratification indicators in exact input order so stratum IDs match `main`.
                    let mut tags: Vec<u32> = Vec::new();
                    if questions.is_empty() {
                        if let Some(gt) = &item.ground_truth {
                            for (k, v) in gt {
                                for lbl in extract_canonical_labels_from_value(v, None) {
                                    let key = (k.clone(), lbl);
                                    let next = strata_keys.len() as u32;
                                    let s_idx = *strata_key_to_idx
                                        .entry(key.clone())
                                        .or_insert_with(|| {
                                            strata_keys.push(key);
                                            next
                                        });
                                    tags.push(s_idx);
                                }
                            }
                        }
                    } else {
                        for (qid, q) in questions {
                            if let Some(val) = resolve_ground_truth_for_question(
                                item.ground_truth.as_ref(),
                                qid,
                                q,
                                questions.len(),
                            ) {
                                let raw_lbls = extract_canonical_labels_from_value(val, Some(q));
                                let before_len = tags.len();
                                for lbl in raw_lbls {
                                    let key = (qid.clone(), lbl);
                                    let next = strata_keys.len() as u32;
                                    let s_idx = *strata_key_to_idx
                                        .entry(key.clone())
                                        .or_insert_with(|| {
                                            strata_keys.push(key);
                                            next
                                        });
                                    tags.push(s_idx);
                                }
                                if tags.len() - before_len > 1 {
                                    let slice = &tags[before_len..];
                                    let mut uniq = slice.to_vec();
                                    uniq.sort_unstable();
                                    uniq.dedup();
                                    if uniq.len() < slice.len() {
                                        had_dup_array_label = true;
                                    }
                                }
                            }
                        }
                    }
                    tags.sort_unstable();
                    tags.dedup();
                    strata_data.extend_from_slice(&tags);
                    strata_offsets.push(strata_data.len() as u32);

                    // Stage 1: explicit `--group-col`
                    if let Some(ref gcol) = config.group_col {
                        if item.metadata.contains_key(gcol) || item.state.get(gcol).is_some() {
                            saw_group_col = true;
                        }
                        let val = item
                            .metadata
                            .get(gcol)
                            .or_else(|| item.state.as_object().and_then(|o| o.get(gcol)));
                        if let Some(gv) = val.and_then(value_to_id_string) {
                            if let Some(&first_idx) = by_group.get(&gv) {
                                uf_edges.push((first_idx, idx));
                            } else {
                                by_group.insert(gv, idx);
                            }
                        }
                    }

                    // Stage 2: template hash
                    if let Some(th) = pc.tmpl_hash {
                        if let Some(&first_idx) = by_template.get(&th) {
                            uf_edges.push((first_idx, idx));
                        } else {
                            by_template.insert(th, idx);
                        }
                    }

                    // Stage 3: compact band hashes
                    if use_lsh {
                        bands.push(pc.band_hashes);
                        has_sig.push(pc.has_sig);
                    }

                    // Optional `--time-col`
                    if let Some(ref tcol) = config.time_col {
                        let tv = time_value(&item, tcol);
                        time_parsed.push(tv.and_then(parse_time_ms));
                        time_raw.push(tv.cloned());
                    }
                }
                Ok(())
            })?;

        loader.report.warn();
        loader.report.refuse_wrong_offsets()?;
        stage.finish_writing()?;
        drop(seen_exact);
        drop(by_group);
        drop(by_template);

        let raw_count = raw_item_digests.len();
        if raw_count < 2 {
            bail!(
                "Dataset must contain at least 2 items to split (got {})",
                raw_count
            );
        }
        let source_item_set_digest = merkle_hex_from_digests(raw_item_digests);

        let n = row_spans.len();
        if n < 2 {
            bail!("Fewer than 2 unique items remain after exact deduplication");
        }
        if let Some(ref gcol) = config.group_col
            && !saw_group_col
        {
            bail!(
                "No row has the --group-col '{gcol}', so nothing would keep the rows of one group in one split"
            );
        }

        let mut uf = DisjointSet::new(n);
        for (a, b) in uf_edges {
            uf.union(a as usize, b as usize);
        }

        // Stage 3: Band-by-band LSH, recomputing 1 KiB MinHash signatures only for candidate pairs.
        if let Some(ref m) = mh {
            run_lsh_union(
                &bands,
                &has_sig,
                &mut uf,
                m,
                config.dedup_sim,
                |idx| {
                    let (off, len) = row_spans[idx];
                    let item = stage.read_item(off, len)?;
                    Ok(normalize_state_for_leakage(&item.state_text()))
                },
                Some("LSH dedup"),
            )?;
        }
        drop(bands);
        drop(has_sig);

        let time_info = config
            .time_col
            .as_deref()
            .map(|c| (c, time_parsed.as_slice(), time_raw.as_slice()));
        let plan = build_split_plan(
            n,
            &mut uf,
            &row_ids,
            &strata_data,
            &strata_offsets,
            strata_keys.len(),
            time_info,
            config,
            ratios,
        )?;
        drop(uf);
        drop(row_ids);
        drop(strata_data);
        drop(strata_offsets);
        drop(time_parsed);
        drop(time_raw);

        // Guard against stale unused split files in `out_dir`.
        let old = ["train", "val", "cal", "test"].iter().find(|name| {
            !plan.split_assignments.contains_key(**name)
                && out_dir.join(format!("{name}.jsonl")).exists()
        });
        if let Some(name) = old {
            bail!(
                "{} is already there, and this split has no `{name}`. Later commands would read it as a part of this split, and its rows can be in `train` or `test` too. Delete it, or choose another --out-dir.",
                out_dir.join(format!("{name}.jsonl")).display()
            );
        }
        for warning in &plan.dedup_warnings {
            warn(warning);
        }

        std::fs::create_dir_all(out_dir)
            .with_context(|| format!("Failed to create split dir {}", out_dir.display()))?;

        // Pass 2: Stream-write each split atomically via `replace_file` + `HashingWriter`.
        let write_pb = data_progress(Some(n as u64), "Writing splits");
        let mut splits_meta = BTreeMap::new();
        let mut per_question_support: BTreeMap<String, BTreeMap<String, BTreeMap<String, usize>>> =
            BTreeMap::new();
        for (qid, q) in questions {
            let q_entry = per_question_support.entry(qid.clone()).or_default();
            let expected_keys: Vec<String> = match q.qtype {
                QuestionType::Choice => choice_labels(q)
                    .into_iter()
                    .map(|s| s.to_lowercase())
                    .collect(),
                QuestionType::Score => (0..q.render_options().len())
                    .map(|i| i.to_string())
                    .collect(),
                QuestionType::Noul => vec!["false".to_string(), "true".to_string()],
            };
            for key in expected_keys {
                let split_counts = q_entry.entry(key).or_default();
                for s_name in plan.split_assignments.keys() {
                    split_counts.insert(s_name.clone(), 0);
                }
            }
        }
        if !had_dup_array_label {
            for (s_idx, (s_name, _, _)) in plan.active_splits.iter().enumerate() {
                for (stratum_idx, &cnt) in plan.split_stratum_counts[s_idx].iter().enumerate() {
                    if cnt > 0 {
                        let (ref qid, ref lbl) = strata_keys[stratum_idx];
                        if questions.contains_key(qid) {
                            *per_question_support
                                .entry(qid.clone())
                                .or_default()
                                .entry(lbl.clone())
                                .or_default()
                                .entry((*s_name).to_string())
                                .or_insert(0) += cnt;
                        }
                    }
                }
            }
        }

        for (split_name, assigned) in &plan.split_assignments {
            let fname = format!("{split_name}.jsonl");
            let fpath = out_dir.join(&fname);
            let mut split_sha = String::new();
            write_file_atomic_or_direct(&fpath, |buf_writer| {
                let mut hw = HashingWriter::new(buf_writer);
                for chunk in assigned.chunks(STREAM_BATCH_ROWS) {
                    let lines: Vec<Vec<u8>> = chunk
                        .par_iter()
                        .map(|(item_idx, maybe_tag)| -> Result<Vec<u8>> {
                            let (off, len) = row_spans[*item_idx as usize];
                            let raw = stage.read_slice(off, len)?;
                            if let Some(tag) = maybe_tag {
                                let mut item: DataItem = serde_json::from_slice(&raw)?;
                                item.metadata.insert(
                                    "leakage_group_id".to_string(),
                                    serde_json::Value::String(tag.clone()),
                                );
                                let mut out = serde_json::to_vec(&item)?;
                                out.push(b'\n');
                                Ok(out)
                            } else {
                                let mut out = Vec::with_capacity(raw.len() + 1);
                                out.extend_from_slice(&raw);
                                out.push(b'\n');
                                Ok(out)
                            }
                        })
                        .collect::<Result<_>>()?;
                    for line in &lines {
                        if had_dup_array_label {
                            let item: DataItem = serde_json::from_slice(line)?;
                            for (qid, q) in questions {
                                if let Some(val) = resolve_ground_truth_for_question(
                                    item.ground_truth.as_ref(),
                                    qid,
                                    q,
                                    questions.len(),
                                ) {
                                    for lbl in extract_canonical_labels_from_value(val, Some(q)) {
                                        *per_question_support
                                            .entry(qid.clone())
                                            .or_default()
                                            .entry(lbl)
                                            .or_default()
                                            .entry(split_name.clone())
                                            .or_insert(0) += 1;
                                    }
                                }
                            }
                        }
                        hw.write_all(line)?;
                    }
                    write_pb.inc(chunk.len() as u64);
                }
                split_sha = hw.finish_hex()?;
                Ok(())
            })?;

            let s_item_digests: Vec<[u8; 32]> = assigned
                .iter()
                .map(|&(idx, _)| item_digests[idx as usize])
                .collect();
            let s_state_hashes: Vec<[u8; 32]> = assigned
                .iter()
                .map(|&(idx, _)| state_hashes[idx as usize])
                .collect();

            splits_meta.insert(
                split_name.clone(),
                SplitFileMeta {
                    file: fname,
                    sha256: split_sha,
                    item_set_digest: merkle_hex_from_digests(s_item_digests),
                    state_merkle_sha256: merkle_hex_from_digests(s_state_hashes),
                    items: assigned.len(),
                    groups: plan
                        .split_group_counts
                        .get(split_name)
                        .copied()
                        .unwrap_or(0),
                },
            );
        }
        write_pb.finish_and_clear();

        let schema_digest = compute_schema_hash(questions);
        let method = match &config.time_col {
            Some(column) => format!("time:{column}"),
            None => "chi2".to_string(),
        };
        let split_id_seed = format!(
            "{source_item_set_digest}|{schema_digest}|{}|{:?}|{method}",
            config.seed, ratios
        );
        let split_id = format!("sp_{}", &sha256_hex(split_id_seed.as_bytes())[..12]);
        let held = held_rewrite(input_path).ok().flatten();

        let manifest = DatasetManifest {
            manifest_version: DATASET_MANIFEST_VERSION.to_string(),
            split_id,
            created_at: format_utc_iso8601(),
            source_sha256: src_sha,
            source_item_set_digest,
            schema_digest,
            seed: config.seed,
            ratios,
            dedup: DedupSummary {
                group_col: config.group_col.clone(),
                threshold: config.dedup_sim,
                action: config.dedup_action,
                dropped_exact_duplicates,
                clusters_found: plan.clusters_found,
                grouped_items: plan.grouped_items,
                max_cluster_size: plan.max_cluster_size,
                warnings: plan.dedup_warnings,
            },
            splits: splits_meta,
            time_cuts: plan.time_cuts,
            per_question_support,
            preprocessor: held.or_else(|| item_transform().record()),
        };

        let manifest_path = out_dir.join("dataset_manifest.json");
        write_file_atomic_or_direct(&manifest_path, |out| {
            Ok(serde_json::to_writer_pretty(out, &manifest)?)
        })?;
        Ok(manifest)
    }

    /// Partition in-memory `items` deterministically into `train` / `val` / (`cal`) / `test`.
    pub fn split_items(
        config: &SplitConfig,
        raw_items: &[DataItem],
        questions: &BTreeMap<String, Question>,
        source_sha256: Option<String>,
    ) -> Result<SplitOutput> {
        let ratios = config.ratios.validated()?;
        if raw_items.len() < 2 {
            bail!(
                "Dataset must contain at least 2 items to split (got {})",
                raw_items.len()
            );
        }

        let source_item_set_digest = compute_item_set_digest(raw_items);

        // Optional Stage 0: Drop exact `(normalized_state, canonical_gt)` duplicates
        let mut dropped_exact_duplicates = 0usize;
        let kept_indices: Vec<usize> = if config.dedup_action == DedupAction::DropExact {
            let keys: Vec<[u8; 32]> = raw_items
                .par_iter()
                .map(|item| {
                    let norm = normalize_state_for_leakage(&item.state_text());
                    let gt_bytes = serde_json::to_vec(&item.ground_truth).unwrap_or_default();
                    let mut h = Sha256::new();
                    h.update(norm.as_bytes());
                    h.update([0x1f]);
                    h.update(&gt_bytes);
                    h.finalize().into()
                })
                .collect();
            let mut seen_exact = HashSet::with_capacity(raw_items.len());
            let mut kept = Vec::with_capacity(raw_items.len());
            for (i, k) in keys.into_iter().enumerate() {
                if seen_exact.insert(k) {
                    kept.push(i);
                } else {
                    dropped_exact_duplicates += 1;
                }
            }
            kept
        } else {
            (0..raw_items.len()).collect()
        };

        let n = kept_indices.len();
        if n < 2 {
            bail!("Fewer than 2 unique items remain after exact deduplication");
        }
        let item_at = |idx: usize| &raw_items[kept_indices[idx]];

        let mut uf = DisjointSet::new(n);

        // Stage 1: Explicit `--group-col` grouping
        if let Some(gcol) = &config.group_col {
            let mut by_group: HashMap<String, usize> = HashMap::new();
            let has = |i: &DataItem| i.metadata.contains_key(gcol) || i.state.get(gcol).is_some();
            if !(0..n).any(|idx| has(item_at(idx))) {
                bail!(
                    "No row has the --group-col '{gcol}', so nothing would keep the rows of one group in one split"
                );
            }
            for idx in 0..n {
                let item = item_at(idx);
                let val = item
                    .metadata
                    .get(gcol)
                    .or_else(|| item.state.as_object().and_then(|o| o.get(gcol)));
                if let Some(gv) = val.and_then(value_to_id_string) {
                    if let Some(&first_idx) = by_group.get(&gv) {
                        uf.union(first_idx, idx);
                    } else {
                        by_group.insert(gv, idx);
                    }
                }
            }
        }

        // Stage 2 & Stage 3 in parallel: template SHA-256 + compact band hashes
        let use_lsh = config.dedup_sim > 0.0 && config.dedup_sim < 1.0;
        let mh = use_lsh.then(|| MinHashIndex::new(config.seed));
        if config.dedup_sim > 0.0 {
            let per_row: Vec<(Option<[u8; 32]>, [u64; LSH_BANDS], u8)> = kept_indices
                .par_iter()
                .map(|&ri| {
                    let norm = normalize_state_for_leakage(&raw_items[ri].state_text());
                    let tmpl = normalize_template_from_normalized(&norm);
                    let tmpl_h = (!tmpl.is_empty()).then(|| sha256_bytes(tmpl.as_bytes()));
                    let (bh, has) = match &mh {
                        Some(m) => match m.band_hashes(&norm) {
                            Some(h) => (h, 1u8),
                            None => ([0u64; LSH_BANDS], 0u8),
                        },
                        None => ([0u64; LSH_BANDS], 0u8),
                    };
                    (tmpl_h, bh, has)
                })
                .collect();

            let mut by_template: HashMap<[u8; 32], usize> = HashMap::with_capacity(n);
            let mut bands = if use_lsh {
                Vec::with_capacity(n)
            } else {
                Vec::new()
            };
            let mut has_sig = if use_lsh {
                Vec::with_capacity(n)
            } else {
                Vec::new()
            };
            for (idx, (tmpl_h, bh, has)) in per_row.into_iter().enumerate() {
                if let Some(h) = tmpl_h {
                    if let Some(&first_idx) = by_template.get(&h) {
                        uf.union(first_idx, idx);
                    } else {
                        by_template.insert(h, idx);
                    }
                }
                if use_lsh {
                    bands.push(bh);
                    has_sig.push(has);
                }
            }
            drop(by_template);

            if let Some(ref m) = mh {
                run_lsh_union(
                    &bands,
                    &has_sig,
                    &mut uf,
                    m,
                    config.dedup_sim,
                    |idx| Ok(normalize_state_for_leakage(&item_at(idx).state_text())),
                    None,
                )?;
            }
        }

        // Build stratification indicators in flat CSR form.
        let mut key_to_idx: BTreeMap<(String, String), u32> = BTreeMap::new();
        let mut strata_data: Vec<u32> = Vec::with_capacity(n);
        let mut strata_offsets: Vec<u32> = Vec::with_capacity(n + 1);
        strata_offsets.push(0);
        for idx in 0..n {
            let item = item_at(idx);
            let mut tags = Vec::new();
            if questions.is_empty() {
                if let Some(gt) = &item.ground_truth {
                    for (k, v) in gt {
                        for lbl in extract_canonical_labels_from_value(v, None) {
                            let next = key_to_idx.len() as u32;
                            tags.push(*key_to_idx.entry((k.clone(), lbl)).or_insert(next));
                        }
                    }
                }
            } else {
                for (qid, q) in questions {
                    if let Some(val) = resolve_ground_truth_for_question(
                        item.ground_truth.as_ref(),
                        qid,
                        q,
                        questions.len(),
                    ) {
                        for lbl in extract_canonical_labels_from_value(val, Some(q)) {
                            let next = key_to_idx.len() as u32;
                            tags.push(*key_to_idx.entry((qid.clone(), lbl)).or_insert(next));
                        }
                    }
                }
            }
            tags.sort_unstable();
            tags.dedup();
            strata_data.extend_from_slice(&tags);
            strata_offsets.push(strata_data.len() as u32);
        }
        let num_strata = key_to_idx.len();

        let row_ids: Vec<Box<str>> = (0..n)
            .map(|idx| item_at(idx).id.clone().into_boxed_str())
            .collect();
        let (time_parsed, time_raw) = if let Some(ref col) = config.time_col {
            let parsed: Vec<Option<(i64, bool)>> = (0..n)
                .map(|idx| time_value(item_at(idx), col).and_then(parse_time_ms))
                .collect();
            let raw: Vec<Option<serde_json::Value>> = (0..n)
                .map(|idx| time_value(item_at(idx), col).cloned())
                .collect();
            (parsed, raw)
        } else {
            (Vec::new(), Vec::new())
        };
        let time_info = config
            .time_col
            .as_deref()
            .map(|c| (c, time_parsed.as_slice(), time_raw.as_slice()));

        let plan = build_split_plan(
            n,
            &mut uf,
            &row_ids,
            &strata_data,
            &strata_offsets,
            num_strata,
            time_info,
            config,
            ratios,
        )?;

        let mut split_items_map: BTreeMap<String, Vec<DataItem>> = BTreeMap::new();
        for (s_name, assigned) in &plan.split_assignments {
            let mut bucket = Vec::with_capacity(assigned.len());
            for (idx, maybe_tag) in assigned {
                let mut item = item_at(*idx as usize).clone();
                if let Some(tag) = maybe_tag {
                    item.metadata.insert(
                        "leakage_group_id".to_string(),
                        serde_json::Value::String(tag.clone()),
                    );
                }
                bucket.push(item);
            }
            split_items_map.insert(s_name.clone(), bucket);
        }

        // Compute per-split metadata and per-question support matrix
        let mut splits_meta = BTreeMap::new();
        for (name, _, _) in &plan.active_splits {
            let s_items = &split_items_map[*name];
            let mut hasher = Sha256::new();
            for item in s_items {
                let line = serde_json::to_vec(item)?;
                hasher.update(&line);
                hasher.update(b"\n");
            }
            splits_meta.insert(
                (*name).to_string(),
                SplitFileMeta {
                    file: format!("{name}.jsonl"),
                    sha256: to_hex(&hasher.finalize()),
                    item_set_digest: compute_item_set_digest(s_items),
                    state_merkle_sha256: compute_state_merkle_sha256(s_items),
                    items: s_items.len(),
                    groups: plan.split_group_counts.get(*name).copied().unwrap_or(0),
                },
            );
        }

        let mut per_question_support: BTreeMap<String, BTreeMap<String, BTreeMap<String, usize>>> =
            BTreeMap::new();
        for (qid, q) in questions {
            let q_entry = per_question_support.entry(qid.clone()).or_default();
            let expected_keys: Vec<String> = match q.qtype {
                QuestionType::Choice => choice_labels(q)
                    .into_iter()
                    .map(|s| s.to_lowercase())
                    .collect(),
                QuestionType::Score => (0..q.render_options().len())
                    .map(|i| i.to_string())
                    .collect(),
                QuestionType::Noul => vec!["false".to_string(), "true".to_string()],
            };
            for key in expected_keys {
                let split_counts = q_entry.entry(key).or_default();
                for s_name in split_items_map.keys() {
                    split_counts.insert(s_name.clone(), 0);
                }
            }
            for (s_name, s_items) in &split_items_map {
                for item in s_items {
                    if let Some(val) = resolve_ground_truth_for_question(
                        item.ground_truth.as_ref(),
                        qid,
                        q,
                        questions.len(),
                    ) {
                        for lbl in extract_canonical_labels_from_value(val, Some(q)) {
                            *q_entry
                                .entry(lbl)
                                .or_default()
                                .entry(s_name.clone())
                                .or_insert(0) += 1;
                        }
                    }
                }
            }
        }
        let schema_digest = compute_schema_hash(questions);
        // `chi2` names the way groups are assigned: change it when the same seed gives other files.
        let method = match &config.time_col {
            Some(column) => format!("time:{column}"),
            None => "chi2".to_string(),
        };
        let split_id_seed = format!(
            "{source_item_set_digest}|{schema_digest}|{}|{:?}|{method}",
            config.seed, ratios
        );
        let split_id = format!("sp_{}", &sha256_hex(split_id_seed.as_bytes())[..12]);

        let manifest = DatasetManifest {
            manifest_version: DATASET_MANIFEST_VERSION.to_string(),
            split_id,
            created_at: format_utc_iso8601(),
            source_sha256,
            source_item_set_digest,
            schema_digest,
            seed: config.seed,
            ratios,
            dedup: DedupSummary {
                group_col: config.group_col.clone(),
                threshold: config.dedup_sim,
                action: config.dedup_action,
                dropped_exact_duplicates,
                clusters_found: plan.clusters_found,
                grouped_items: plan.grouped_items,
                max_cluster_size: plan.max_cluster_size,
                warnings: plan.dedup_warnings,
            },
            splits: splits_meta,
            time_cuts: plan.time_cuts,
            per_question_support,
            preprocessor: None,
        };

        Ok(SplitOutput {
            splits: split_items_map,
            manifest,
        })
    }

    pub fn format_table(manifest: &DatasetManifest) -> String {
        use crate::ui::term::{self, ColorMode, Column, Report, Table, Verdict};

        let total_items: usize = ["train", "val", "cal", "test"]
            .iter()
            .filter_map(|name| manifest.splits.get(*name))
            .map(|m| m.items)
            .sum();
        let file_count = ["train", "val", "cal", "test"]
            .iter()
            .filter(|name| manifest.splits.contains_key(**name))
            .count();

        let mut table = Table::new([
            Column::left("Split"),
            Column::left("File"),
            Column::right("Items"),
            Column::right("Groups"),
            Column::right("Share"),
        ]);
        for name in ["train", "val", "cal", "test"] {
            if let Some(meta) = manifest.splits.get(name) {
                let share = if total_items > 0 {
                    meta.items as f64 / total_items as f64
                } else {
                    0.0
                };
                table.row([
                    name.to_string(),
                    meta.file.clone(),
                    term::fmt_count(meta.items as u64),
                    term::fmt_count(meta.groups as u64),
                    term::fmt_pct(share),
                ]);
            }
        }

        let mut report = Report::status(
            Verdict::Pass,
            format!(
                "Split {} rows into {file_count} leakage-safe files (seed {}).",
                term::fmt_count(total_items as u64),
                manifest.seed
            ),
        )
        .table(table)
        .note(format!(
            "Grouped {} near-duplicate clusters ({} items, max cluster {}).",
            term::fmt_count(manifest.dedup.clusters_found as u64),
            term::fmt_count(manifest.dedup.grouped_items as u64),
            manifest.dedup.max_cluster_size
        ));

        if let Some(cuts) = &manifest.time_cuts {
            let starts: String = ["val", "cal", "test"]
                .into_iter()
                .filter_map(|name| Some(format!(", {name} from {}", cuts.starts.get(name)?)))
                .collect();
            report = report.note(format!("Split by `{}`: train first{starts}.", cuts.column));
        }

        report.render(ColorMode::for_stdout())
    }
}

fn time_value<'i>(item: &'i DataItem, column: &str) -> Option<&'i serde_json::Value> {
    let value = item.metadata.get(column);
    value.or_else(|| item.state.get(column))
}

/// Gives each group a split by the time of its latest row, so that no split holds a row from after
/// the start of the next one. Rows of one time stay together, because nothing says which of them
/// came first.
fn split_by_time_compact(
    column: &str,
    row_ids: &[Box<str>],
    times: &[Option<(i64, bool)>],
    raw_values: &[Option<serde_json::Value>],
    groups: &[&[u32]],
    splits: &[(&'static str, f64, usize)],
    warnings: &mut Vec<String>,
) -> Result<(Vec<Option<usize>>, TimeCuts)> {
    let n = row_ids.len();
    let row = |i: usize| {
        let value = raw_values[i]
            .as_ref()
            .map_or("none".to_string(), ToString::to_string);
        format!("row '{}' has {value}", row_ids[i])
    };
    if let Some(first) = times.iter().position(Option::is_none) {
        bail!(
            "{} of {} rows have no readable time in --time-col '{column}': {}. Such a row could be from after a cut, so give it a time or take it out. A time is RFC 3339, `YYYY-MM-DD`, or Unix seconds or milliseconds",
            times.iter().filter(|t| t.is_none()).count(),
            n,
            row(first)
        );
    }
    let first = |offset: bool| times.iter().position(|t| t.is_some_and(|t| t.1 == offset));
    if let (Some(with), Some(without)) = (first(true), first(false)) {
        bail!(
            "--time-col '{column}' mixes times with and without an offset, so nothing says which is earlier: {}, and {}. Write all of them in one way",
            row(with),
            row(without)
        );
    }
    let latest = |g: usize| {
        groups[g]
            .iter()
            .copied()
            .max_by_key(|&i| times[i as usize])
            .map(|i| i as usize)
    };
    let latest: Vec<usize> = (0..groups.len()).filter_map(latest).collect();
    let at = |g: usize| times[latest[g]];
    let mut order: Vec<usize> = (0..groups.len()).collect();
    order.sort_by_key(|&g| at(g));

    let mut assigned = vec![None; groups.len()];
    let mut starts = BTreeMap::new();
    let mut crossing = vec![0; splits.len()];
    let (mut before, mut last, mut start) = (0, 0, None);
    for same_time in order.chunk_by(|&a, &b| at(a) == at(b)) {
        let rows: usize = same_time.iter().map(|&g| groups[g].len()).sum();
        // The split that the middle one of these rows falls into. The earliest rows are for train
        // and the latest for test, however many they are.
        let middle = (before as f64 + rows as f64 / 2.0) / n as f64;
        let mut share = 0.0;
        let by_share = splits.iter().position(|(_, ratio, _)| {
            share += ratio;
            middle < share
        });
        let split = match before {
            0 => 0,
            _ if before + rows == n => splits.len() - 1,
            _ => by_share.unwrap_or(splits.len() - 1),
        };
        before += rows;
        if split != last {
            (last, start) = (split, at(same_time[0]));
            let value = raw_values[latest[same_time[0]]].clone();
            starts.insert(splits[split].0.to_string(), value.unwrap_or_default());
        }
        for &g in same_time {
            assigned[g] = Some(split);
            crossing[split] += usize::from(groups[g].iter().any(|&i| times[i as usize] < start));
        }
    }
    if crossing.iter().any(|&groups| groups > 0) {
        let went = splits
            .iter()
            .zip(&crossing)
            .filter(|(_, groups)| **groups > 0);
        let went: Vec<String> = went.map(|((name, ..), n)| format!("{name} {n}")).collect();
        warnings.push(format!(
            "{} group(s) have rows on both sides of a time cut. Each is whole in the split of its latest row, so that no split holds a row from after the start of the next one: {}",
            crossing.iter().sum::<usize>(),
            went.join(", ")
        ));
    }
    let column = column.to_string();
    Ok((assigned, TimeCuts { column, starts }))
}

fn extract_canonical_labels_from_value(
    val: &serde_json::Value,
    question: Option<&Question>,
) -> Vec<String> {
    match question.map(|q| q.qtype) {
        Some(QuestionType::Choice) => match val {
            serde_json::Value::Array(arr) => {
                if arr.is_empty() {
                    vec!["__empty__".to_string()]
                } else {
                    arr.iter()
                        .filter_map(|x| x.as_str().map(|s| s.trim().to_lowercase()))
                        .filter(|s| !s.is_empty())
                        .collect()
                }
            }
            serde_json::Value::String(s) if !s.trim().is_empty() => {
                vec![s.trim().to_lowercase()]
            }
            _ => Vec::new(),
        },
        Some(QuestionType::Score) => val
            .as_f64()
            .or_else(|| val.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
            .map(|n| vec![format!("{}", n.round() as i64)])
            .unwrap_or_default(),
        Some(QuestionType::Noul) => {
            let b = parse_noul_ground_truth(val);
            b.map(|v| vec![v.to_string()]).unwrap_or_default()
        }
        None => match val {
            serde_json::Value::Array(arr) => arr
                .iter()
                .filter_map(value_to_id_string)
                .map(|s| s.to_lowercase())
                .collect(),
            other => value_to_id_string(other)
                .map(|s| vec![s.to_lowercase()])
                .unwrap_or_default(),
        },
    }
}

// ============================================================================
// Section 3: 5-Stage Ground-Truth & Split Preflight (`DatasetVerifier`)
// ============================================================================

/// Preflight finding severity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum CheckSeverity {
    Pass,
    Warn,
    Fail,
}

/// One diagnostic preflight check outcome.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreflightFinding {
    pub stage: String,
    pub code: String,
    pub severity: CheckSeverity,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remediation: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sample_ids: Vec<String>,
}

/// Per-question ground-truth balance & ceiling metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuestionPreflightStats {
    pub question_id: String,
    pub question_type: String,
    pub labeled_count: usize,
    pub imbalance_ratio: f64,
    pub normalized_entropy: f64,
    pub empirical_bayes_ceiling: f64,
    pub per_split_class_support: BTreeMap<String, BTreeMap<String, usize>>,
}

/// Checkpoint tokenizer and context-budget diagnostics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizerAuditStats {
    pub checkpoint: String,
    pub tokenizer_mode: String,
    pub max_len: usize,
    pub head_max_len: usize,
    pub per_question_prefix_tokens: BTreeMap<String, usize>,
    pub per_question_state_room: BTreeMap<String, usize>,
    pub min_state_room: usize,
    pub state_tokens_p50: usize,
    pub state_tokens_p90: usize,
    pub state_tokens_p95: usize,
    pub state_tokens_p99: usize,
    pub state_tokens_max: usize,
    pub truncated_items: usize,
    pub truncated_pct: f64,
    pub truncation_label_collisions: usize,
}

/// Configuration for `DatasetVerifier`.
#[derive(Debug, Clone)]
pub struct DatasetVerifyConfig {
    pub checkpoint: Checkpoint,
    pub chunk_strategy: ChunkStrategy,
    pub multi_label: bool,
    pub alpha: f64,
    pub target_accuracy: f64,
    pub defer_confidence: f64,
    pub dedup_sim: f64,
    pub allow_partial_gt: bool,
    pub require_tokenizer: bool,
    pub strict: bool,
}

impl Default for DatasetVerifyConfig {
    fn default() -> Self {
        Self {
            checkpoint: Checkpoint::English,
            chunk_strategy: ChunkStrategy::TruncatePrefix,
            multi_label: false,
            alpha: 0.05,
            target_accuracy: 0.95,
            defer_confidence: 0.95,
            dedup_sim: 0.85,
            allow_partial_gt: false,
            require_tokenizer: false,
            strict: false,
        }
    }
}

/// Complete 5-stage preflight verification report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetVerifyReport {
    pub ready: bool,
    pub strict: bool,
    pub fail_count: usize,
    pub warn_count: usize,
    pub split_item_counts: BTreeMap<String, usize>,
    pub questions: BTreeMap<String, QuestionPreflightStats>,
    pub tokenizer: TokenizerAuditStats,
    pub findings: Vec<PreflightFinding>,
}

/// Compact arena storing item IDs contiguously with zero per-row heap allocations.
#[derive(Default)]
struct IdArena {
    bytes: Vec<u8>,
}

#[derive(Clone, Copy)]
struct IdSpan {
    off: u64,
    len: u32,
}

impl IdArena {
    fn push(&mut self, s: &str) -> IdSpan {
        let off = self.bytes.len() as u64;
        self.bytes.extend_from_slice(s.as_bytes());
        IdSpan {
            off,
            len: s.len() as u32,
        }
    }

    fn get(&self, span: IdSpan) -> &str {
        let start = span.off as usize;
        let end = start + span.len as usize;
        std::str::from_utf8(&self.bytes[start..end]).unwrap_or("")
    }
}

/// Compact tally of ground-truth labels observed for one normalized state hash.
struct NormLabelEntry {
    first_lbl: u32,
    first_count: u32,
    first_id: IdSpan,
    extra: Option<BTreeMap<u32, (u32, IdSpan)>>,
}

impl NormLabelEntry {
    fn new(lbl: u32, id: IdSpan) -> Self {
        Self {
            first_lbl: lbl,
            first_count: 1,
            first_id: id,
            extra: None,
        }
    }

    fn add(&mut self, lbl: u32, id: IdSpan) {
        if lbl == self.first_lbl {
            self.first_count = self.first_count.saturating_add(1);
        } else {
            let map = self.extra.get_or_insert_with(BTreeMap::new);
            map.entry(lbl)
                .and_modify(|(c, _)| *c = c.saturating_add(1))
                .or_insert((1, id));
        }
    }
}

/// Compact visible-window bucket for truncation-induced label collision checks.
struct VisBucket {
    first_full: u64,
    first_gt: u64,
    first_id: IdSpan,
    second_id: Option<IdSpan>,
    diff_full: bool,
    diff_gt: bool,
}

/// Streaming contingency table for Stage 2 structured-state NMI leakage checks.
const MAX_NMI_DISTINCT_X: usize = 4096;

#[derive(Default)]
struct FieldNmiAcc {
    n: usize,
    exact_label_matches: usize,
    cx: HashMap<Box<str>, u32>,
    cy: HashMap<u32, u32>,
    cxy: HashMap<(Box<str>, u32), u32>,
    y_intern: HashMap<String, u32>,
    overflowed: bool,
}

impl FieldNmiAcc {
    fn push(&mut self, x: &str, y: &str) {
        self.n += 1;
        if x.trim().eq_ignore_ascii_case(y) {
            self.exact_label_matches += 1;
        }
        let next_y = self.y_intern.len() as u32;
        let yi = if let Some(&id) = self.y_intern.get(y) {
            id
        } else {
            self.y_intern.insert(y.to_string(), next_y);
            next_y
        };
        *self.cy.entry(yi).or_insert(0) += 1;
        if self.overflowed {
            return;
        }
        if let Some(cnt) = self.cx.get_mut(x) {
            *cnt += 1;
        } else if self.cx.len() >= MAX_NMI_DISTINCT_X {
            self.overflowed = true;
            self.cx.clear();
            self.cx.shrink_to_fit();
            self.cxy.clear();
            self.cxy.shrink_to_fit();
            return;
        } else {
            self.cx.insert(x.into(), 1);
        }
        if let Some(cnt) = self.cxy.get_mut(&(x.into(), yi)) {
            *cnt += 1;
        } else {
            self.cxy.insert((x.into(), yi), 1);
        }
    }

    fn nmi(&self) -> f64 {
        if self.overflowed || self.n == 0 || self.cx.len() < 2 || self.cy.len() < 2 {
            return 0.0;
        }
        let n = self.n as f64;
        let hx: f64 = -self
            .cx
            .values()
            .map(|&c| {
                let p = c as f64 / n;
                p * p.ln()
            })
            .sum::<f64>();
        let hy: f64 = -self
            .cy
            .values()
            .map(|&c| {
                let p = c as f64 / n;
                p * p.ln()
            })
            .sum::<f64>();
        if hx + hy < 1e-12 {
            return 0.0;
        }
        let mut mi = 0.0;
        for ((x, y), &joint_c) in &self.cxy {
            let pxy = joint_c as f64 / n;
            let px = self.cx[x.as_ref()] as f64 / n;
            let py = self.cy[y] as f64 / n;
            mi += pxy * (pxy / (px * py)).ln();
        }
        ((2.0 * mi) / (hx + hy)).clamp(0.0, 1.0)
    }
}

struct QuestionVerifyState {
    qid: String,
    q: Question,
    valid_choices: Vec<String>,
    valid_lower: HashSet<String>,
    num_score_levels: usize,
    all_items_total: usize,
    labeled_total: usize,
    oov_samples: Vec<String>,
    malformed_samples: Vec<String>,
    score_min: f64,
    score_max: f64,
    score_out_of_range_ids: Vec<String>,
    label_intern: HashMap<String, u32>,
    label_names: Vec<String>,
    norm_state_labels: HashMap<[u8; 16], NormLabelEntry>,
    support: BTreeMap<String, BTreeMap<String, usize>>,
}

impl QuestionVerifyState {
    fn new(qid: &str, q: &Question, split_names: &[String]) -> Self {
        let valid_choices = choice_labels(q);
        let valid_lower: HashSet<String> = valid_choices.iter().map(|s| s.to_lowercase()).collect();
        let num_score_levels = q.render_options().len();
        let mut support: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
        let expected_keys: Vec<String> = match q.qtype {
            QuestionType::Choice => valid_choices.iter().map(|s| s.to_lowercase()).collect(),
            QuestionType::Score => (0..num_score_levels).map(|i| i.to_string()).collect(),
            QuestionType::Noul => vec!["false".to_string(), "true".to_string()],
        };
        for key in expected_keys {
            let split_counts = support.entry(key).or_default();
            for s_name in split_names {
                split_counts.insert(s_name.clone(), 0);
            }
        }
        Self {
            qid: qid.to_string(),
            q: q.clone(),
            valid_choices,
            valid_lower,
            num_score_levels,
            all_items_total: 0,
            labeled_total: 0,
            oov_samples: Vec::new(),
            malformed_samples: Vec::new(),
            score_min: f64::INFINITY,
            score_max: f64::NEG_INFINITY,
            score_out_of_range_ids: Vec::new(),
            label_intern: HashMap::new(),
            label_names: Vec::new(),
            norm_state_labels: HashMap::new(),
            support,
        }
    }

    fn intern_label(&mut self, lbl: &str) -> u32 {
        if let Some(&id) = self.label_intern.get(lbl) {
            id
        } else {
            let id = self.label_names.len() as u32;
            self.label_names.push(lbl.to_string());
            self.label_intern.insert(lbl.to_string(), id);
            id
        }
    }
}

struct TimeCutAuditState {
    column: String,
    starts: BTreeMap<String, (i64, bool)>,
    on_time_groups: HashSet<Box<str>>,
    early_candidates: Vec<(String, Box<str>)>,
    wrong_count: usize,
    wrong_by_split: [Vec<String>; 4],
}

impl TimeCutAuditState {
    const NEVER: (i64, bool) = (i64::MIN, false);
    const ORDER: [&'static str; 4] = ["train", "val", "cal", "test"];

    fn new(cuts: &TimeCuts) -> Self {
        let mut starts = BTreeMap::new();
        for (name, val) in &cuts.starts {
            starts.insert(name.clone(), parse_time_ms(val).unwrap_or(Self::NEVER));
        }
        Self {
            column: cuts.column.clone(),
            starts,
            on_time_groups: HashSet::new(),
            early_candidates: Vec::new(),
            wrong_count: 0,
            wrong_by_split: Default::default(),
        }
    }

    fn slot_for(split_name: &str) -> usize {
        Self::ORDER
            .iter()
            .position(|&n| n == split_name)
            .unwrap_or(3)
    }

    fn bounds_for(&self, split_name: &str) -> ((i64, bool), Option<(i64, bool)>) {
        let from = self.starts.get(split_name).copied().unwrap_or(Self::NEVER);
        let until = Self::ORDER
            .iter()
            .position(|&n| n == split_name)
            .and_then(|pos| {
                Self::ORDER[pos + 1..]
                    .iter()
                    .find_map(|next| self.starts.get(*next).copied())
            });
        (from, until)
    }

    fn push_wrong(&mut self, split_name: &str, label: String) {
        self.wrong_count += 1;
        let slot = &mut self.wrong_by_split[Self::slot_for(split_name)];
        if slot.len() < 5 {
            slot.push(label);
        }
    }

    fn observe_item(
        &mut self,
        split_name: &str,
        item: &DataItem,
        from: (i64, bool),
        until: Option<(i64, bool)>,
    ) {
        let time = time_value(item, &self.column).and_then(parse_time_ms);
        let in_time = time.is_some_and(|t| from <= t && until.is_none_or(|u| t < u));
        let group = item.metadata.get("leakage_group_id").map(|v| v.to_string());
        if in_time {
            if let Some(g) = group {
                self.on_time_groups.insert(g.into_boxed_str());
            }
            return;
        }
        let early = time.is_some_and(|t| t < from);
        if early && let Some(g) = group {
            self.early_candidates
                .push((format!("{split_name}:{}", item.id), g.into_boxed_str()));
            return;
        }
        self.push_wrong(split_name, format!("{split_name}:{}", item.id));
    }

    fn finish_split(&mut self) {
        let pending = std::mem::take(&mut self.early_candidates);
        for (label, g) in pending {
            if !self.on_time_groups.contains(&g) {
                let split_name = label.split(':').next().unwrap_or("test").to_string();
                self.push_wrong(&split_name, label);
            }
        }
        self.on_time_groups.clear();
    }

    fn samples(self) -> Vec<String> {
        self.wrong_by_split.into_iter().flatten().take(5).collect()
    }
}

fn encode_verify_tokens(tokenizer: Option<&tokenizers::Tokenizer>, text: &str) -> Result<Vec<u32>> {
    if let Some(tok) = tokenizer {
        Ok(tok
            .encode(text, false)
            .map_err(|e| anyhow!(e))?
            .get_ids()
            .to_vec())
    } else {
        let mut ids = Vec::new();
        for word in text.split_whitespace() {
            let h = fnv1a64(word.as_bytes()) as u32;
            ids.push(h);
            if word.len() > 6 {
                ids.push(h.wrapping_add(1));
            }
        }
        if !text.is_ascii() {
            for ch in text.chars() {
                if ch as u32 > 0x024F && !ch.is_whitespace() {
                    ids.push(ch as u32);
                }
            }
        }
        if ids.is_empty() && !text.trim().is_empty() {
            ids.push(fnv1a64(text.as_bytes()) as u32);
        }
        Ok(ids)
    }
}

struct LshVerifyMeta {
    split_idx: u8,
    id_span: IdSpan,
    stage_off: u64,
    stage_len: u32,
}

/// Streaming, parallel 5-stage dataset preflight verifier. Used by `DatasetVerifier::verify_dir`,
/// `verify_file`, `verify_splits`, `verify_slice`, and streaming `dataset doctor`.
pub(crate) struct VerifyStream {
    config: DatasetVerifyConfig,
    questions: BTreeMap<String, Question>,
    split_names: Vec<String>,
    split_dir: Option<PathBuf>,
    track_cross_split: bool,
    tokenizer: Option<tokenizers::Tokenizer>,
    tokenizer_mode: String,
    max_len: usize,
    head_max_len: usize,
    per_question_prefix_tokens: BTreeMap<String, usize>,
    per_question_state_room: BTreeMap<String, usize>,
    min_state_room: usize,
    stage4_option_findings: Vec<PreflightFinding>,
    dummy_cls: crate::engine::LayaClassifier,

    id_arena: IdArena,
    split_counts: Vec<usize>,
    current_split_idx: Option<usize>,
    current_split_ids: HashSet<[u8; 16]>,
    dup_ids_per_split: Vec<Vec<String>>,
    blank_ids_per_split: Vec<Vec<String>>,
    orphan_keys: BTreeSet<String>,
    q_states: Vec<QuestionVerifyState>,
    cal_bucket_counts: BTreeMap<String, usize>,

    // Stage 2 structured-state leakage
    suspect_key_hits: BTreeSet<String>,
    label_like_keys: BTreeSet<String>,
    node_col_status: BTreeMap<String, Option<bool>>,
    field_non_null_counts: BTreeMap<String, usize>,
    field_nmi: BTreeMap<(String, String), FieldNmiAcc>,

    // Stage 4 tokenization & truncation collisions
    lengths: Vec<u32>,
    truncated_items: usize,
    truncated_sample_ids: Vec<String>,
    visible_buckets: HashMap<[u8; 16], VisBucket>,

    // Stage 5 cross-split & time-cut audit
    time_audit: Option<TimeCutAuditState>,
    global_ids: HashMap<[u8; 16], u8>,
    id_leaks: Vec<String>,
    seen_exact: HashMap<[u8; 16], (u8, IdSpan)>,
    exact_leaks: Vec<String>,
    seen_norm: HashMap<[u8; 16], (u8, IdSpan)>,
    norm_leaks: Vec<String>,
    mh: Option<MinHashIndex>,
    lsh_bands: Vec<[u64; LSH_BANDS]>,
    lsh_meta: Vec<LshVerifyMeta>,
    lsh_staging: Option<StagingFile>,
    lsh_in_memory_refs: Vec<(usize, usize)>,
}

impl VerifyStream {
    pub(crate) fn new(
        config: &DatasetVerifyConfig,
        questions: &BTreeMap<String, Question>,
        split_names: Vec<String>,
        time_cuts: Option<&TimeCuts>,
        lsh_stage_dir: Option<&Path>,
    ) -> Result<Self> {
        if questions.is_empty() {
            bail!("Question schema cannot be empty for dataset verification");
        }
        let ckpt = config.checkpoint;
        let dir = ckpt.local_dir();
        let tok_path = [
            dir.join("tokenizer/tokenizer.json"),
            dir.join("tokenizer.json"),
        ]
        .into_iter()
        .find(|p| p.exists());

        let tokenizer = match tok_path {
            Some(ref p) => Some(crate::model::native::load_tokenizer(p)?),
            None => {
                if config.require_tokenizer {
                    bail!(
                        "Tokenizer required (`--require-tokenizer`), but no tokenizer.json found in {}",
                        dir.display()
                    );
                }
                None
            }
        };

        let (max_len, head_max_len) = resolve_ckpt_token_limits(ckpt, &dir);
        let tokenizer_mode = if tokenizer.is_some() {
            "checkpoint_tokenizer".to_string()
        } else {
            "heuristic_estimate".to_string()
        };

        let is_laya =
            Checkpoint::laya_checkpoints().contains(&ckpt) || ckpt == Checkpoint::AutoRoute;
        let mut per_question_prefix_tokens = BTreeMap::new();
        let mut per_question_state_room = BTreeMap::new();
        let mut stage4_option_findings = Vec::new();

        for (qid, q) in questions {
            let options = q.render_options();
            let qname = match q.qtype {
                QuestionType::Choice => "choice",
                QuestionType::Score => "score",
                QuestionType::Noul => "noul",
            };
            if is_laya {
                let head_ids = encode_verify_tokens(
                    tokenizer.as_ref(),
                    &format!("{qname} question: {}", q.instructions),
                )?;
                let mut opt_lens = Vec::with_capacity(options.len());
                let mut clipped_opts = Vec::new();
                for opt in &options {
                    let raw_len = if tokenizer.is_some() {
                        encode_verify_tokens(tokenizer.as_ref(), &format!(" {opt}"))?.len()
                    } else {
                        estimate_tokens(opt)
                    };
                    if raw_len > MAX_LAYA_OPTION_TOKENS {
                        clipped_opts.push(opt.split(':').next().unwrap_or(opt).trim().to_string());
                    }
                    opt_lens.push(1 + raw_len.min(MAX_LAYA_OPTION_TOKENS));
                }
                if !clipped_opts.is_empty() {
                    stage4_option_findings.push(PreflightFinding {
                        stage: "tokenizer_and_truncation".into(),
                        code: "OPTION_EXCEEDS_48_TOKENS".into(),
                        severity: CheckSeverity::Warn,
                        message: format!(
                            "Question '{qid}' has options exceeding Laya's 48-token per-option cap: {:?}",
                            clipped_opts
                        ),
                        remediation: Some(
                            "Run `lemmata schema optimize` to compact verbose option criteria".into(),
                        ),
                        sample_ids: vec![],
                    });
                }
                let total_opt_tokens: usize = opt_lens.iter().sum();
                if total_opt_tokens + 16 > head_max_len {
                    stage4_option_findings.push(PreflightFinding {
                        stage: "tokenizer_and_truncation".into(),
                        code: "HEAD_BUDGET_TOURNAMENT_FALLBACK".into(),
                        severity: CheckSeverity::Warn,
                        message: format!(
                            "Question '{qid}' options ({total_opt_tokens} tokens + 16 header > {head_max_len} budget) trigger multi-round tournament scoring"
                        ),
                        remediation: Some(
                            "Run `lemmata schema optimize` or switch to an NLI checkpoint for >20 options"
                                .into(),
                        ),
                        sample_ids: vec![],
                    });
                }
                let avail_for_head = head_max_len.saturating_sub(total_opt_tokens).max(8);
                let head_len = head_ids.len().min(avail_for_head);
                let prefix_len = 1 + head_len + 1 + total_opt_tokens + 1;
                let state_room = max_len.saturating_sub(prefix_len + 1);
                per_question_prefix_tokens.insert(qid.clone(), prefix_len);
                per_question_state_room.insert(qid.clone(), state_room);
            } else {
                let max_hyp = options
                    .iter()
                    .map(|o| {
                        encode_verify_tokens(tokenizer.as_ref(), o)
                            .map(|v| v.len())
                            .unwrap_or(12)
                    })
                    .max()
                    .unwrap_or(12);
                let prefix_len = max_hyp + 3;
                let state_room = max_len.saturating_sub(prefix_len);
                per_question_prefix_tokens.insert(qid.clone(), prefix_len);
                per_question_state_room.insert(qid.clone(), state_room);
            }
        }

        let min_state_room = per_question_state_room
            .values()
            .copied()
            .min()
            .unwrap_or(max_len.saturating_sub(32))
            .max(1);

        let num_splits = split_names.len();
        let track_cross_split = num_splits > 1;
        let use_lsh = track_cross_split && config.dedup_sim > 0.0 && config.dedup_sim <= 1.0;
        let lsh_staging = if use_lsh && let Some(dir) = lsh_stage_dir {
            Some(StagingFile::create_in(dir, "verify")?)
        } else {
            None
        };

        let q_states = questions
            .iter()
            .map(|(qid, q)| QuestionVerifyState::new(qid, q, &split_names))
            .collect();

        Ok(Self {
            config: config.clone(),
            questions: questions.clone(),
            split_names,
            split_dir: lsh_stage_dir.map(Path::to_path_buf),
            track_cross_split,
            tokenizer,
            tokenizer_mode,
            max_len,
            head_max_len,
            per_question_prefix_tokens,
            per_question_state_room,
            min_state_room,
            stage4_option_findings,
            dummy_cls: crate::engine::LayaClassifier::with_checkpoint(ckpt),
            id_arena: IdArena::default(),
            split_counts: vec![0; num_splits],
            current_split_idx: None,
            current_split_ids: HashSet::new(),
            dup_ids_per_split: vec![Vec::new(); num_splits],
            blank_ids_per_split: vec![Vec::new(); num_splits],
            orphan_keys: BTreeSet::new(),
            q_states,
            cal_bucket_counts: BTreeMap::new(),
            suspect_key_hits: BTreeSet::new(),
            label_like_keys: BTreeSet::new(),
            node_col_status: BTreeMap::new(),
            field_non_null_counts: BTreeMap::new(),
            field_nmi: BTreeMap::new(),
            lengths: Vec::new(),
            truncated_items: 0,
            truncated_sample_ids: Vec::new(),
            visible_buckets: HashMap::new(),
            time_audit: time_cuts.map(TimeCutAuditState::new),
            global_ids: HashMap::new(),
            id_leaks: Vec::new(),
            seen_exact: HashMap::new(),
            exact_leaks: Vec::new(),
            seen_norm: HashMap::new(),
            norm_leaks: Vec::new(),
            mh: use_lsh.then(|| MinHashIndex::new(42)),
            lsh_bands: Vec::new(),
            lsh_meta: Vec::new(),
            lsh_staging,
            lsh_in_memory_refs: Vec::new(),
        })
    }

    pub(crate) fn begin_split(&mut self, split_idx: usize) {
        if self.current_split_idx != Some(split_idx) {
            if self.current_split_idx.is_some()
                && let Some(ref mut ta) = self.time_audit
            {
                ta.finish_split();
            }
            self.current_split_ids.clear();
            self.current_split_idx = Some(split_idx);
        }
    }

    pub(crate) fn push_batch(
        &mut self,
        split_idx: usize,
        items: &[DataItem],
        base_item_offset: usize,
    ) -> Result<()> {
        self.begin_split(split_idx);
        if items.is_empty() {
            return Ok(());
        }
        let split_name = self.split_names[split_idx].clone();
        let is_cal = split_name == "cal";
        let track_cross = self.track_cross_split;
        let min_room = self.min_state_room;
        let strategy = self.config.chunk_strategy;
        let tok_ref = self.tokenizer.as_ref();
        let mh_ref = self.mh.as_ref();
        let need_staging_norm = self.lsh_staging.is_some();

        // Parallel per-row CPU work: normalization, hashes, tokenization, state_windows, MinHash bands.
        struct RowFeatures {
            id_hash: [u8; 16],
            is_blank: bool,
            norm_hash: [u8; 16],
            norm_u64: u64,
            gt_u64: u64,
            tok_len: usize,
            vis_digest: [u8; 16],
            exact_hash: [u8; 16],
            tmpl_hash: Option<[u8; 16]>,
            band_hashes: Option<[u64; LSH_BANDS]>,
            norm_for_stage: Option<String>,
        }

        let feats: Vec<RowFeatures> = items
            .par_iter()
            .map(|item| -> Result<RowFeatures> {
                let id_hash = sha256_128(item.id.as_bytes());
                let state_str = item.state_text();
                let is_blank = state_str.trim().is_empty();
                let norm = normalize_state_for_leakage(&state_str);
                let norm_hash = sha256_128(norm.as_bytes());
                let norm_u64 = fnv1a64(norm.as_bytes());
                let gt_bytes = serde_json::to_vec(&item.ground_truth).unwrap_or_default();
                let gt_u64 = fnv1a64(&gt_bytes);

                let ids = encode_verify_tokens(tok_ref, &state_str)?;
                let tok_len = if tok_ref.is_some() {
                    ids.len()
                } else {
                    estimate_tokens(&state_str).max(ids.len())
                };
                let windows = crate::model::native::state_windows(&ids, min_room, strategy);
                let mut vis_hasher = Sha256::new();
                for w in &windows {
                    for &tok in w {
                        vis_hasher.update(tok.to_le_bytes());
                    }
                    vis_hasher.update([0xff, 0x00, 0xff, 0x00]);
                }
                let vis_full: [u8; 32] = vis_hasher.finalize().into();
                let mut vis_digest = [0u8; 16];
                vis_digest.copy_from_slice(&vis_full[..16]);

                let exact_hash = if track_cross {
                    sha256_128(state_str.as_bytes())
                } else {
                    [0u8; 16]
                };
                let tmpl_hash = if track_cross {
                    let tmpl = normalize_template_from_normalized(&norm);
                    (!tmpl.is_empty()).then(|| sha256_128(tmpl.as_bytes()))
                } else {
                    None
                };
                let band_hashes = mh_ref.and_then(|m| m.band_hashes(&norm));
                let norm_for_stage = (need_staging_norm && band_hashes.is_some()).then_some(norm);

                Ok(RowFeatures {
                    id_hash,
                    is_blank,
                    norm_hash,
                    norm_u64,
                    gt_u64,
                    tok_len,
                    vis_digest,
                    exact_hash,
                    tmpl_hash,
                    band_hashes,
                    norm_for_stage,
                })
            })
            .collect::<Result<_>>()?;

        // Taxonomy node columns (only when schema is a taxonomy and states are objects).
        let cfg_reading = ImportConfig::reading(Some(&self.questions));
        let obj_states = items.iter().filter_map(|it| it.state.as_object());
        for (col, (_, labels)) in columns_of_nodes(obj_states, &cfg_reading, &BTreeMap::new()) {
            let entry = self.node_col_status.entry(col).or_insert(None);
            if labels == Some(true) {
                *entry = Some(true);
            } else if entry.is_none() {
                *entry = labels;
            }
        }

        // Expected labels per question for this batch (handles taxonomy paths cleanly).
        for qs in &mut self.q_states {
            qs.all_items_total += expected_labels(&qs.qid, items.iter(), &self.questions);
        }

        let time_bounds = self
            .time_audit
            .as_ref()
            .map(|ta| ta.bounds_for(&split_name));

        let num_questions = self.questions.len();
        self.split_counts[split_idx] += items.len();
        self.lengths.reserve(items.len());

        for (local_i, (item, feat)) in items.iter().zip(feats).enumerate() {
            let id_span = self.id_arena.push(&item.id);

            // Stage 1: per-split IDs & blank state
            if !self.current_split_ids.insert(feat.id_hash)
                && self.dup_ids_per_split[split_idx].len() < 5
            {
                self.dup_ids_per_split[split_idx].push(item.id.clone());
            }
            if feat.is_blank && self.blank_ids_per_split[split_idx].len() < 5 {
                self.blank_ids_per_split[split_idx].push(item.id.clone());
            }

            // Stage 1: orphan GT keys
            if let Some(gt) = &item.ground_truth {
                for k in gt.keys() {
                    if k != "default" && !self.questions.keys().any(|qk| qk.eq_ignore_ascii_case(k))
                    {
                        self.orphan_keys.insert(k.clone());
                    }
                }
            }

            // Stage 1 + 3: per-question label validation, support, and Bayes ceiling
            for qs in &mut self.q_states {
                let Some(tv) = resolve_ground_truth_for_question(
                    item.ground_truth.as_ref(),
                    &qs.qid,
                    &qs.q,
                    num_questions,
                ) else {
                    continue;
                };
                qs.labeled_total += 1;

                for lbl in extract_canonical_labels_from_value(tv, Some(&qs.q)) {
                    *qs.support
                        .entry(lbl)
                        .or_default()
                        .entry(split_name.clone())
                        .or_insert(0) += 1;
                }

                if is_cal {
                    let bkey = self
                        .dummy_cls
                        .get_temperature_bucket(qs.q.qtype, qs.q.render_options().len().max(2));
                    *self.cal_bucket_counts.entry(bkey).or_insert(0) += 1;
                }

                let canonical_repr = match qs.q.qtype {
                    QuestionType::Choice => match tv {
                        serde_json::Value::String(s) => {
                            let lower = s.trim().to_lowercase();
                            if !qs.valid_lower.contains(&lower) {
                                if qs.oov_samples.len() < 5 {
                                    qs.oov_samples.push(format!("{}:'{}'", item.id, s));
                                }
                                None
                            } else {
                                Some(lower)
                            }
                        }
                        serde_json::Value::Array(arr) => {
                            if !self.config.multi_label && qs.malformed_samples.len() < 5 {
                                qs.malformed_samples
                                    .push(format!("{}:array_without_multi_label", item.id));
                            }
                            let mut elems = Vec::new();
                            for el in arr {
                                if let Some(s) = el.as_str() {
                                    let lower = s.trim().to_lowercase();
                                    if !qs.valid_lower.contains(&lower) {
                                        if qs.oov_samples.len() < 5 {
                                            qs.oov_samples.push(format!("{}:'{}'", item.id, s));
                                        }
                                    } else {
                                        elems.push(lower);
                                    }
                                } else if qs.malformed_samples.len() < 5 {
                                    qs.malformed_samples.push(item.id.clone());
                                }
                            }
                            elems.sort();
                            elems.dedup();
                            (!elems.is_empty()).then(|| elems.join("|"))
                        }
                        _ => {
                            if qs.malformed_samples.len() < 5 {
                                qs.malformed_samples.push(item.id.clone());
                            }
                            None
                        }
                    },
                    QuestionType::Score => {
                        let parsed = tv
                            .as_f64()
                            .or_else(|| tv.as_str().and_then(|s| s.trim().parse::<f64>().ok()));
                        if let Some(v) = parsed
                            && v.is_finite()
                        {
                            qs.score_min = qs.score_min.min(v);
                            qs.score_max = qs.score_max.max(v);
                            if (v < -1e-9
                                || v > (qs.num_score_levels.saturating_sub(1) as f64) + 1e-9)
                                && qs.score_out_of_range_ids.len() < 5
                            {
                                qs.score_out_of_range_ids.push(format!("{}:{v}", item.id));
                            }
                            Some(format!("{}", v.round() as i64))
                        } else {
                            if qs.malformed_samples.len() < 5 {
                                qs.malformed_samples.push(item.id.clone());
                            }
                            None
                        }
                    }
                    QuestionType::Noul => {
                        if let Some(bv) = parse_noul_ground_truth(tv) {
                            Some(bv.to_string())
                        } else {
                            if qs.malformed_samples.len() < 5 {
                                qs.malformed_samples.push(item.id.clone());
                            }
                            None
                        }
                    }
                };

                if !feat.is_blank
                    && let Some(c_lbl) = canonical_repr
                {
                    let lbl_id = qs.intern_label(&c_lbl);
                    qs.norm_state_labels
                        .entry(feat.norm_hash)
                        .and_modify(|e| e.add(lbl_id, id_span))
                        .or_insert_with(|| NormLabelEntry::new(lbl_id, id_span));
                }
            }

            // Stage 2: structured state keys & NMI contingency tables
            if let Some(obj) = item.state.as_object() {
                for (k, v) in obj {
                    match classify_column(k, Some(&self.questions)) {
                        Column::Input if find_question(k, Some(&self.questions)).is_none() => {}
                        Column::Input | Column::LabelField | Column::LabelOf(_) => {
                            self.suspect_key_hits.insert(k.clone());
                        }
                        Column::MaybeLabelOf(_) => {
                            self.label_like_keys.insert(k.clone());
                        }
                    }
                    if let Some(s) = value_to_id_string(v) {
                        *self.field_non_null_counts.entry(k.clone()).or_insert(0) += 1;
                        for (qid, q) in &self.questions {
                            if let Some(tv) = resolve_ground_truth_for_question(
                                item.ground_truth.as_ref(),
                                qid,
                                q,
                                num_questions,
                            ) && let Some(lbl) = extract_canonical_labels_from_value(tv, Some(q))
                                .into_iter()
                                .next()
                            {
                                self.field_nmi
                                    .entry((k.clone(), qid.clone()))
                                    .or_default()
                                    .push(&s, &lbl);
                            }
                        }
                    }
                }
            }

            // Stage 4: token lengths & truncation collision buckets
            self.lengths.push(feat.tok_len as u32);
            if feat.tok_len > min_room {
                self.truncated_items += 1;
                if self.truncated_sample_ids.len() < 5 {
                    self.truncated_sample_ids
                        .push(format!("{}({}t)", item.id, feat.tok_len));
                }
            }
            self.visible_buckets
                .entry(feat.vis_digest)
                .and_modify(|b| {
                    if b.second_id.is_none() {
                        b.second_id = Some(id_span);
                    }
                    if feat.norm_u64 != b.first_full {
                        b.diff_full = true;
                    }
                    if feat.gt_u64 != b.first_gt {
                        b.diff_gt = true;
                    }
                })
                .or_insert(VisBucket {
                    first_full: feat.norm_u64,
                    first_gt: feat.gt_u64,
                    first_id: id_span,
                    second_id: None,
                    diff_full: false,
                    diff_gt: false,
                });

            // Stage 5: time-cut audit & cross-split leakage
            if let (Some(ta), Some((from, until))) = (self.time_audit.as_mut(), time_bounds) {
                ta.observe_item(&split_name, item, from, until);
            }

            if track_cross {
                let s_u8 = split_idx as u8;
                if let Some(&prev_s) = self.global_ids.get(&feat.id_hash) {
                    if prev_s != s_u8 && self.id_leaks.len() < 5 {
                        self.id_leaks.push(format!(
                            "{}({}<->{split_name})",
                            item.id, self.split_names[prev_s as usize]
                        ));
                    }
                } else {
                    self.global_ids.insert(feat.id_hash, s_u8);
                }

                if let Some(&(prev_s, prev_span)) = self.seen_exact.get(&feat.exact_hash) {
                    if prev_s != s_u8 && self.exact_leaks.len() < 5 {
                        self.exact_leaks.push(format!(
                            "{}:{}<->{split_name}:{}",
                            self.split_names[prev_s as usize],
                            self.id_arena.get(prev_span),
                            item.id
                        ));
                    }
                } else {
                    self.seen_exact.insert(feat.exact_hash, (s_u8, id_span));
                }

                if let Some(tm_h) = feat.tmpl_hash {
                    if let Some(&(prev_s, prev_span)) = self.seen_norm.get(&tm_h) {
                        if prev_s != s_u8 && self.norm_leaks.len() < 5 {
                            self.norm_leaks.push(format!(
                                "{}:{}<->{split_name}:{}",
                                self.split_names[prev_s as usize],
                                self.id_arena.get(prev_span),
                                item.id
                            ));
                        }
                    } else {
                        self.seen_norm.insert(tm_h, (s_u8, id_span));
                    }
                }

                if let Some(bh) = feat.band_hashes {
                    let (stage_off, stage_len) = if let (Some(stg), Some(norm)) =
                        (self.lsh_staging.as_mut(), feat.norm_for_stage.as_deref())
                    {
                        stg.append_line(norm.as_bytes())?
                    } else {
                        (0, 0)
                    };
                    self.lsh_bands.push(bh);
                    self.lsh_meta.push(LshVerifyMeta {
                        split_idx: s_u8,
                        id_span,
                        stage_off,
                        stage_len,
                    });
                    if self.lsh_staging.is_none() {
                        self.lsh_in_memory_refs
                            .push((split_idx, base_item_offset + local_i));
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn finish(
        mut self,
        manifest_mismatches: Vec<PreflightFinding>,
        in_memory_norm_lookup: Option<&(dyn Fn(usize, usize) -> String + Sync)>,
    ) -> Result<DatasetVerifyReport> {
        if let Some(ref mut ta) = self.time_audit {
            ta.finish_split();
        }
        self.current_split_ids.clear();

        let mut findings = Vec::new();
        let split_item_counts: BTreeMap<String, usize> = self
            .split_names
            .iter()
            .zip(&self.split_counts)
            .map(|(k, &v)| (k.clone(), v))
            .collect();

        let is_multi_split = split_item_counts.contains_key("train") || split_item_counts.len() > 1;
        let primary_train_key = if split_item_counts.contains_key("train") {
            "train"
        } else {
            self.split_names
                .first()
                .map(String::as_str)
                .unwrap_or("dataset")
        };

        // Stage 1: per-split checks
        for (si, s_name) in self.split_names.iter().enumerate() {
            if self.split_counts[si] == 0 {
                findings.push(PreflightFinding {
                    stage: "schema_bijection".into(),
                    code: "EMPTY_SPLIT".into(),
                    severity: CheckSeverity::Fail,
                    message: format!("Split '{s_name}' contains 0 items"),
                    remediation: Some("Increase dataset size or adjust --ratios".into()),
                    sample_ids: vec![],
                });
            }
            if !self.dup_ids_per_split[si].is_empty() {
                findings.push(PreflightFinding {
                    stage: "schema_bijection".into(),
                    code: "DUPLICATE_ITEM_IDS".into(),
                    severity: CheckSeverity::Fail,
                    message: format!("Split '{s_name}' has duplicate item IDs"),
                    remediation: Some(
                        "Run `lemmata dataset import` to canonicalize unique IDs".into(),
                    ),
                    sample_ids: std::mem::take(&mut self.dup_ids_per_split[si]),
                });
            }
            if !self.blank_ids_per_split[si].is_empty() {
                findings.push(PreflightFinding {
                    stage: "schema_bijection".into(),
                    code: "EMPTY_STATE_TEXT".into(),
                    severity: CheckSeverity::Fail,
                    message: format!(
                        "Split '{s_name}' contains items with blank model-visible state"
                    ),
                    remediation: Some("Re-import with `--drop-empty`".into()),
                    sample_ids: std::mem::take(&mut self.blank_ids_per_split[si]),
                });
            }
        }

        if !self.orphan_keys.is_empty() {
            findings.push(PreflightFinding {
                stage: "schema_bijection".into(),
                code: "ORPHAN_GROUND_TRUTH_KEY".into(),
                severity: CheckSeverity::Warn,
                message: format!(
                    "Ground-truth contains keys absent from schema: {:?}",
                    self.orphan_keys
                ),
                remediation: Some("Map target keys with `--label-map <qid>=<col>`".into()),
                sample_ids: vec![],
            });
        }

        let mut q_stats_map = BTreeMap::new();
        for qs in self.q_states {
            let qid = qs.qid;
            if qs.labeled_total == 0 {
                findings.push(PreflightFinding {
                    stage: "schema_bijection".into(),
                    code: "NO_GROUND_TRUTH_FOR_QUESTION".into(),
                    severity: CheckSeverity::Fail,
                    message: format!("Question '{qid}' has 0 matched ground-truth labels"),
                    remediation: Some(format!(
                        "Provide `ground_truth.{qid}` or `--label-map {qid}=<col>`"
                    )),
                    sample_ids: vec![],
                });
            } else if !self.config.allow_partial_gt && qs.labeled_total < qs.all_items_total {
                findings.push(PreflightFinding {
                    stage: "schema_bijection".into(),
                    code: "PARTIAL_GROUND_TRUTH".into(),
                    severity: CheckSeverity::Warn,
                    message: format!(
                        "Question '{qid}' is labeled on {}/{} items ({:.1}%)",
                        qs.labeled_total,
                        qs.all_items_total,
                        (qs.labeled_total as f64 / qs.all_items_total.max(1) as f64) * 100.0
                    ),
                    remediation: Some(
                        "Pass `--allow-partial-gt` if unlabeled rows are expected".into(),
                    ),
                    sample_ids: vec![],
                });
            }

            if !qs.oov_samples.is_empty() {
                findings.push(PreflightFinding {
                    stage: "schema_bijection".into(),
                    code: "OOV_CHOICE_LABEL".into(),
                    severity: CheckSeverity::Fail,
                    message: format!(
                        "Question '{qid}' has ground-truth labels absent from schema options {:?}",
                        qs.valid_choices
                    ),
                    remediation: Some("Use `--value-map` or update schema criteria keys".into()),
                    sample_ids: qs.oov_samples,
                });
            }
            if !qs.malformed_samples.is_empty() {
                findings.push(PreflightFinding {
                    stage: "schema_bijection".into(),
                    code: "MALFORMED_TARGET_VALUE".into(),
                    severity: CheckSeverity::Fail,
                    message: format!(
                        "Question '{qid}' has malformed or incompatible target values"
                    ),
                    remediation: Some(
                        "Run `lemmata dataset import --strict` to normalize types".into(),
                    ),
                    sample_ids: qs.malformed_samples,
                });
            }
            if !qs.score_out_of_range_ids.is_empty() {
                let is_one_indexed = (qs.score_min - 1.0).abs() < 1e-9
                    && (qs.score_max - qs.num_score_levels as f64).abs() < 1e-9;
                let (code, hint) = if is_one_indexed {
                    (
                        "SCORE_ONE_INDEXED",
                        format!(
                            "Scores span 1..={} for a {}-level rubric (expected 0..={}). Re-import with `--score-offset -1`.",
                            qs.num_score_levels,
                            qs.num_score_levels,
                            qs.num_score_levels.saturating_sub(1)
                        ),
                    )
                } else {
                    (
                        "SCORE_OUT_OF_RANGE",
                        format!(
                            "Ensure score targets fall within 0..={}",
                            qs.num_score_levels.saturating_sub(1)
                        ),
                    )
                };
                findings.push(PreflightFinding {
                    stage: "schema_bijection".into(),
                    code: code.into(),
                    severity: CheckSeverity::Fail,
                    message: format!(
                        "Score question '{qid}' has targets outside [0, {}] (observed min={}, max={})",
                        qs.num_score_levels.saturating_sub(1),
                        qs.score_min,
                        qs.score_max
                    ),
                    remediation: Some(hint),
                    sample_ids: qs.score_out_of_range_ids,
                });
            }

            let mut max_consistent = 0usize;
            let mut total_grouped = 0usize;
            let mut conflict_ids = Vec::new();
            for entry in qs.norm_state_labels.values() {
                let mut sum_here = entry.first_count as usize;
                let mut best_here = entry.first_count as usize;
                if let Some(ref extra) = entry.extra {
                    for &(c, _) in extra.values() {
                        let c = c as usize;
                        sum_here += c;
                        best_here = best_here.max(c);
                    }
                    if conflict_ids.len() < 6 {
                        conflict_ids.push(self.id_arena.get(entry.first_id).to_string());
                        for &(_, id_span) in extra.values() {
                            conflict_ids.push(self.id_arena.get(id_span).to_string());
                        }
                    }
                }
                total_grouped += sum_here;
                max_consistent += best_here;
            }
            let empirical_bayes_ceiling = if total_grouped > 0 {
                max_consistent as f64 / total_grouped as f64
            } else {
                1.0
            };
            if !conflict_ids.is_empty() {
                findings.push(PreflightFinding {
                    stage: "schema_bijection".into(),
                    code: "CONFLICTING_DUPLICATE_LABELS".into(),
                    severity: CheckSeverity::Warn,
                    message: format!(
                        "Question '{qid}' has identical normalized states with conflicting ground-truth labels (empirical Bayes accuracy ceiling: {:.2}%)",
                        empirical_bayes_ceiling * 100.0
                    ),
                    remediation: Some(
                        "Audit contradictory annotations on identical text inputs".into(),
                    ),
                    sample_ids: conflict_ids,
                });
            }

            let q_sup = qs.support;
            let mut class_totals = Vec::new();
            let mut dead_options = Vec::new();
            let mut unseen_eval = Vec::new();
            for (lbl, by_split) in &q_sup {
                let train_cnt = by_split.get(primary_train_key).copied().unwrap_or(0);
                let all_cnt: usize = by_split.values().sum();
                if all_cnt > 0 {
                    class_totals.push(all_cnt);
                }
                if train_cnt == 0 {
                    if is_multi_split && all_cnt > 0 {
                        unseen_eval.push(lbl.clone());
                    } else {
                        dead_options.push(lbl.clone());
                    }
                }
            }

            if !unseen_eval.is_empty() {
                findings.push(PreflightFinding {
                    stage: "schema_bijection".into(),
                    code: "UNSEEN_EVAL_CLASS".into(),
                    severity: CheckSeverity::Fail,
                    message: format!(
                        "Question '{qid}' has classes in val/cal/test with 0 training examples: {:?}",
                        unseen_eval
                    ),
                    remediation: Some(
                        "Re-partition with `lemmata dataset split` (train-first floor)".into(),
                    ),
                    sample_ids: vec![],
                });
            }
            if !dead_options.is_empty() {
                findings.push(PreflightFinding {
                    stage: "schema_bijection".into(),
                    code: "DEAD_SCHEMA_OPTION".into(),
                    severity: CheckSeverity::Warn,
                    message: format!(
                        "Question '{qid}' defines schema options with 0 training occurrences: {:?}",
                        dead_options
                    ),
                    remediation: Some(
                        "Collect training examples for dead options or prune unused options before fine-tuning".into(),
                    ),
                    sample_ids: vec![],
                });
            }

            let (imbalance_ratio, normalized_entropy) =
                compute_imbalance_and_entropy(&class_totals, q_sup.len().max(2));

            for (lbl, by_split) in &q_sup {
                let all_cnt: usize = by_split.values().sum();
                if all_cnt == 0 {
                    continue;
                }
                let tr = by_split.get(primary_train_key).copied().unwrap_or(0);
                if tr > 0 && tr < 2 {
                    findings.push(PreflightFinding {
                        stage: "support_and_imbalance".into(),
                        code: "TRAIN_CLASS_UNDER_2".into(),
                        severity: CheckSeverity::Fail,
                        message: format!(
                            "Question '{qid}' class '{lbl}' has only {tr} example in '{primary_train_key}' (minimum 2)"
                        ),
                        remediation: Some(
                            "Add examples or merge ultra-rare label into `other`".into(),
                        ),
                        sample_ids: vec![],
                    });
                } else if (2..20).contains(&tr) {
                    findings.push(PreflightFinding {
                        stage: "support_and_imbalance".into(),
                        code: "TRAIN_CLASS_LOW_SUPPORT".into(),
                        severity: CheckSeverity::Warn,
                        message: format!(
                            "Question '{qid}' class '{lbl}' has low training support ({tr} < 20)"
                        ),
                        remediation: Some(
                            "Consider LoRA/probe or data augmentation for rare classes".into(),
                        ),
                        sample_ids: vec![],
                    });
                }
                if let Some(&va) = by_split.get("val")
                    && va < 5
                {
                    findings.push(PreflightFinding {
                        stage: "support_and_imbalance".into(),
                        code: "VAL_CLASS_LOW_SUPPORT".into(),
                        severity: CheckSeverity::Warn,
                        message: format!(
                            "Question '{qid}' class '{lbl}' has only {va} validation items (< 5)"
                        ),
                        remediation: Some(
                            "Early stopping macro-F1 may have high variance on this class".into(),
                        ),
                        sample_ids: vec![],
                    });
                }
            }

            if imbalance_ratio > 50.0 {
                findings.push(PreflightFinding {
                    stage: "support_and_imbalance".into(),
                    code: "SEVERE_CLASS_IMBALANCE".into(),
                    severity: CheckSeverity::Warn,
                    message: format!(
                        "Question '{qid}' exhibits severe class imbalance (IR = {imbalance_ratio:.1}:1, H_norm = {normalized_entropy:.3})"
                    ),
                    remediation: Some(
                        "Enable class-weighted loss during fine-tuning and gate on Macro-F1".into(),
                    ),
                    sample_ids: vec![],
                });
            } else if imbalance_ratio > 10.0 || normalized_entropy < 0.35 {
                findings.push(PreflightFinding {
                    stage: "support_and_imbalance".into(),
                    code: "MODERATE_CLASS_IMBALANCE".into(),
                    severity: CheckSeverity::Warn,
                    message: format!(
                        "Question '{qid}' is imbalanced (IR = {imbalance_ratio:.1}:1, H_norm = {normalized_entropy:.3})"
                    ),
                    remediation: Some("Monitor per-label F1 deltas alongside accuracy".into()),
                    sample_ids: vec![],
                });
            }

            q_stats_map.insert(
                qid.clone(),
                QuestionPreflightStats {
                    question_id: qid,
                    question_type: match qs.q.qtype {
                        QuestionType::Choice => "choice",
                        QuestionType::Score => "score",
                        QuestionType::Noul => "noul",
                    }
                    .to_string(),
                    labeled_count: qs.labeled_total,
                    imbalance_ratio: (imbalance_ratio * 100.0).round() / 100.0,
                    normalized_entropy: (normalized_entropy * 10000.0).round() / 10000.0,
                    empirical_bayes_ceiling: (empirical_bayes_ceiling * 10000.0).round() / 10000.0,
                    per_split_class_support: q_sup,
                },
            );
        }

        // Calibration floors
        if let Some(&n_cal) = split_item_counts.get("cal") {
            let min_conformal = min_calibration_items(self.config.alpha.clamp(1e-4, 0.5));
            if n_cal < min_conformal {
                let sdir = self
                    .split_dir
                    .as_deref()
                    .map(crate::ui::term::shell_path)
                    .unwrap_or_else(|| "splits".to_string());
                let cal_file = self
                    .split_dir
                    .as_deref()
                    .map(|d| crate::ui::term::shell_path(&d.join("cal.jsonl")))
                    .unwrap_or_else(|| "splits/cal.jsonl".to_string());
                findings.push(PreflightFinding {
                    stage: "support_and_imbalance".into(),
                    code: "CAL_CONFORMAL_TRIVIAL_FLOOR".into(),
                    severity: CheckSeverity::Fail,
                    message: format!(
                        "Calibration split has {n_cal} items, below conformal floor {min_conformal} for alpha={:.3} (quantile q_hat degenerates to 1.0)",
                        self.config.alpha
                    ),
                    remediation: Some(format!(
                        "rm -f {cal_file} && lemmata dataset split --file <clean.jsonl> --schema <schema> --out-dir {sdir} --no-cal"
                    )),
                    sample_ids: vec![],
                });
            } else if n_cal < 100 {
                findings.push(PreflightFinding {
                    stage: "support_and_imbalance".into(),
                    code: "CAL_CONFORMAL_HIGH_VARIANCE".into(),
                    severity: CheckSeverity::Warn,
                    message: format!(
                        "Calibration split has {n_cal} items (< 100 recommended for tight conformal coverage concentration)"
                    ),
                    remediation: None,
                    sample_ids: vec![],
                });
            }

            let alpha_bonf =
                (1.0 - self.config.defer_confidence.clamp(0.01, 0.9999)) / RISK_GRID.len() as f64;
            let min_defer = (alpha_bonf.ln() / self.config.target_accuracy.clamp(0.01, 0.9999).ln())
                .ceil() as usize;
            if n_cal < min_defer {
                findings.push(PreflightFinding {
                    stage: "support_and_imbalance".into(),
                    code: "CAL_DEFER_UNCERTIFIABLE".into(),
                    severity: CheckSeverity::Warn,
                    message: format!(
                        "Calibration split ({n_cal} items) is below `lemmata defer fit` certification floor ({min_defer} items at {:.0}% target acc / {:.0}% confidence)",
                        self.config.target_accuracy * 100.0,
                        self.config.defer_confidence * 100.0
                    ),
                    remediation: Some(
                        "Allocate >= 120 items to `cal` if certifying System 1 -> System 2 deferral thresholds".into(),
                    ),
                    sample_ids: vec![],
                });
            }

            for (bkey, bcnt) in self.cal_bucket_counts {
                if bcnt < DEFAULT_MIN_BUCKET_SAMPLES {
                    findings.push(PreflightFinding {
                        stage: "support_and_imbalance".into(),
                        code: "CAL_BUCKET_UNDER_30".into(),
                        severity: CheckSeverity::Warn,
                        message: format!(
                            "Calibration bucket '{bkey}' has {bcnt} labeled decisions (< {DEFAULT_MIN_BUCKET_SAMPLES} minimum for temperature fitting)"
                        ),
                        remediation: Some(
                            "Bucket will retain prior temperature during `lemmata calibrate`"
                                .into(),
                        ),
                        sample_ids: vec![],
                    });
                }
            }
        }

        // Stage 2: Structured State -> Target Mutual Information Leakage
        for (col, labels) in self.node_col_status {
            if labels == Some(true) {
                self.suspect_key_hits.insert(col);
            }
        }
        if !self.suspect_key_hits.is_empty() {
            findings.push(PreflightFinding {
                stage: "feature_leakage".into(),
                code: "TARGET_KEY_IN_STATE".into(),
                severity: CheckSeverity::Fail,
                message: format!(
                    "Model-visible `state` contains target-named keys: {:?}",
                    self.suspect_key_hits
                ),
                remediation: Some(
                    "Re-import with explicit `--text-col` / `--state-cols` or `--label-map` so labels do not leak into `state`".into(),
                ),
                sample_ids: vec![],
            });
        }
        if !self.label_like_keys.is_empty() {
            findings.push(PreflightFinding {
                stage: "feature_leakage".into(),
                code: "LABEL_LIKE_KEY_IN_STATE".into(),
                severity: CheckSeverity::Warn,
                message: format!(
                    "Model-visible `state` contains keys that may be labels of an unknown question: {:?}",
                    self.label_like_keys
                ),
                remediation: Some(
                    "Nothing to do if they are inputs. If one is a label, re-import with `--label-map <question>=<column>`".into(),
                ),
                sample_ids: vec![],
            });
        }
        for ((field_name, qid), acc) in &self.field_nmi {
            if self
                .field_non_null_counts
                .get(field_name)
                .copied()
                .unwrap_or(0)
                < 10
                || acc.n < 10
                || acc.cy.len() < 2
            {
                continue;
            }
            let exact_match_rate = acc.exact_label_matches as f64 / acc.n as f64;
            if acc.overflowed {
                if exact_match_rate > 0.90 {
                    findings.push(PreflightFinding {
                        stage: "feature_leakage".into(),
                        code: "HIGH_STATE_TARGET_NMI".into(),
                        severity: CheckSeverity::Warn,
                        message: format!(
                            "Structured state field '{field_name}' has near-deterministic correlation with '{qid}' (NMI=1.000, exact_match={:.1}%)",
                            exact_match_rate * 100.0
                        ),
                        remediation: Some(format!(
                            "Verify '{field_name}' is genuinely available at production inference time; otherwise move to `--meta-cols {field_name}`"
                        )),
                        sample_ids: vec![],
                    });
                }
                continue;
            }
            let unique_x = acc.cx.len();
            let unique_y = acc.cy.len();
            if unique_x < 2 {
                continue;
            }
            if unique_x > (unique_y * 3).max(acc.n / 2) && exact_match_rate < 0.80 {
                continue;
            }
            let nmi = acc.nmi();
            if nmi > 0.95 || exact_match_rate > 0.90 {
                findings.push(PreflightFinding {
                    stage: "feature_leakage".into(),
                    code: "HIGH_STATE_TARGET_NMI".into(),
                    severity: CheckSeverity::Warn,
                    message: format!(
                        "Structured state field '{field_name}' has near-deterministic correlation with '{qid}' (NMI={nmi:.3}, exact_match={:.1}%)",
                        exact_match_rate * 100.0
                    ),
                    remediation: Some(format!(
                        "Verify '{field_name}' is genuinely available at production inference time; otherwise move to `--meta-cols {field_name}`"
                    )),
                    sample_ids: vec![],
                });
            }
        }

        // Stage 4: Tokenizer & Truncation Collisions
        findings.extend(self.stage4_option_findings);
        let mut truncation_label_collisions = 0usize;
        let mut collision_ids = Vec::new();
        for b in self.visible_buckets.values() {
            if b.diff_full && b.diff_gt {
                truncation_label_collisions += 1;
                if collision_ids.len() < 6 {
                    collision_ids.push(self.id_arena.get(b.first_id).to_string());
                    if let Some(sec) = b.second_id {
                        collision_ids.push(self.id_arena.get(sec).to_string());
                    }
                }
            }
        }
        drop(self.visible_buckets);

        self.lengths.par_sort_unstable();
        let total_items = self.lengths.len();
        let pct_idx = |p: f64| -> usize {
            if self.lengths.is_empty() {
                return 0;
            }
            let idx = ((self.lengths.len() - 1) as f64 * p).round() as usize;
            self.lengths[idx.min(self.lengths.len() - 1)] as usize
        };
        let truncated_pct = if total_items == 0 {
            0.0
        } else {
            (self.truncated_items as f64 / total_items as f64) * 100.0
        };
        if self.truncated_items > 0 && self.config.chunk_strategy == ChunkStrategy::TruncatePrefix {
            findings.push(PreflightFinding {
                stage: "tokenizer_and_truncation".into(),
                code: "STATE_TRUNCATION_DETECTED".into(),
                severity: CheckSeverity::Warn,
                message: format!(
                    "{}/{total_items} items ({truncated_pct:.1}%) exceed checkpoint state_room ({} tokens after prefix, max_len={}) under `truncate-prefix`",
                    self.truncated_items, self.min_state_room, self.max_len
                ),
                remediation: Some(
                    "Use `--chunk-strategy head-tail` or `sliding-window` so tail incidents are not clipped".into(),
                ),
                sample_ids: self.truncated_sample_ids,
            });
        }
        if truncation_label_collisions > 0 {
            findings.push(PreflightFinding {
                stage: "tokenizer_and_truncation".into(),
                code: "TRUNCATION_LABEL_COLLISION".into(),
                severity: CheckSeverity::Fail,
                message: format!(
                    "{truncation_label_collisions} group(s) of distinct inputs collapse to identical visible tokens within {} state_room while carrying opposing ground-truth labels",
                    self.min_state_room
                ),
                remediation: Some(
                    "Switch to `--chunk-strategy head-tail` / `sliding-window` or a longer-context checkpoint (`multilingual` / `typed-decisions` / `neobert`)".into(),
                ),
                sample_ids: collision_ids,
            });
        }

        let tokenizer_stats = TokenizerAuditStats {
            checkpoint: self.config.checkpoint.repo_id().to_string(),
            tokenizer_mode: self.tokenizer_mode,
            max_len: self.max_len,
            head_max_len: self.head_max_len,
            per_question_prefix_tokens: self.per_question_prefix_tokens,
            per_question_state_room: self.per_question_state_room,
            min_state_room: self.min_state_room,
            state_tokens_p50: pct_idx(0.50),
            state_tokens_p90: pct_idx(0.90),
            state_tokens_p95: pct_idx(0.95),
            state_tokens_p99: pct_idx(0.99),
            state_tokens_max: self.lengths.last().copied().unwrap_or(0) as usize,
            truncated_items: self.truncated_items,
            truncated_pct: (truncated_pct * 100.0).round() / 100.0,
            truncation_label_collisions,
        };

        // Stage 5: Manifest digests, time cuts, and cross-split contamination
        findings.extend(manifest_mismatches);

        if let Some(ta) = self.time_audit
            && ta.wrong_count > 0
        {
            let column = ta.column.clone();
            let wrong_count = ta.wrong_count;
            findings.push(PreflightFinding {
                stage: "cross_split_leakage".into(),
                code: "TIME_CUT_CROSSED".into(),
                severity: CheckSeverity::Fail,
                message: format!(
                    "{wrong_count} row(s) are on the wrong side of a time cut in dataset_manifest.json, or have no readable time in '{column}'"
                ),
                remediation: Some(format!("Re-run `lemmata dataset split --time-col {column}`")),
                sample_ids: ta.samples(),
            });
        }

        if self.track_cross_split {
            if !self.id_leaks.is_empty() {
                findings.push(PreflightFinding {
                    stage: "cross_split_leakage".into(),
                    code: "CROSS_SPLIT_ID_OVERLAP".into(),
                    severity: CheckSeverity::Fail,
                    message: "Identical item IDs appear in multiple splits".into(),
                    remediation: Some("Re-partition dataset using `lemmata dataset split`".into()),
                    sample_ids: self.id_leaks,
                });
            }
            if !self.exact_leaks.is_empty() {
                findings.push(PreflightFinding {
                    stage: "cross_split_leakage".into(),
                    code: "CROSS_SPLIT_EXACT_LEAKAGE".into(),
                    severity: CheckSeverity::Fail,
                    message: "Exact duplicate state texts straddle multiple splits".into(),
                    remediation: Some(
                        "Re-run `lemmata dataset split` so duplicate clusters stay in one split"
                            .into(),
                    ),
                    sample_ids: self.exact_leaks,
                });
            }
            if !self.norm_leaks.is_empty() {
                findings.push(PreflightFinding {
                    stage: "cross_split_leakage".into(),
                    code: "CROSS_SPLIT_NORMALIZED_LEAKAGE".into(),
                    severity: CheckSeverity::Fail,
                    message: "Normalized template duplicates (differing only in numbers/emails/URLs/casing) straddle splits".into(),
                    remediation: Some(
                        "Re-run `lemmata dataset split` to group template variants together".into(),
                    ),
                    sample_ids: self.norm_leaks,
                });
            }
            drop(self.global_ids);
            drop(self.seen_exact);
            drop(self.seen_norm);

            // Band-by-band cross-split MinHash LSH with on-demand signature recomputation.
            if let Some(ref mh) = self.mh
                && self.lsh_bands.len() >= 2
            {
                if let Some(ref mut stg) = self.lsh_staging {
                    stg.finish_writing()?;
                }
                let m = self.lsh_bands.len();
                let mut entries: Vec<(u64, u32)> = Vec::with_capacity(m);
                let mut seen_pair: HashSet<(u32, u32)> = HashSet::new();
                let mut sig_cache: HashMap<u32, [u64; MINHASH_NUM_PERM]> = HashMap::new();
                let mut near_leaks: Vec<String> = Vec::new();
                let pb = (m >= 100_000).then(|| {
                    data_progress(
                        Some(LSH_BANDS as u64),
                        "Checking cross-split near-duplicates",
                    )
                });

                for b in 0..LSH_BANDS {
                    if near_leaks.len() >= 5 {
                        break;
                    }
                    entries.clear();
                    for (idx, bh) in self.lsh_bands.iter().enumerate() {
                        entries.push((bh[b], idx as u32));
                    }
                    entries.par_sort_unstable();

                    let mut candidates: Vec<(u32, u32)> = Vec::new();
                    let mut p = 0usize;
                    while p < entries.len() {
                        let h = entries[p].0;
                        let mut q = p + 1;
                        while q < entries.len() && entries[q].0 == h {
                            q += 1;
                        }
                        if q - p >= 2 {
                            for pos in p..q {
                                let i = entries[pos].1;
                                let sa = self.lsh_meta[i as usize].split_idx;
                                let win_end = (pos + 64).min(q);
                                for &(_, j) in &entries[pos + 1..win_end] {
                                    if sa == self.lsh_meta[j as usize].split_idx {
                                        continue;
                                    }
                                    let key = if i < j { (i, j) } else { (j, i) };
                                    if seen_pair.insert(key) {
                                        candidates.push(key);
                                    }
                                }
                            }
                        }
                        p = q;
                    }

                    const PAIR_CHUNK: usize = 32_768;
                    const MAX_SIG_CACHE: usize = 150_000;
                    for pair_chunk in candidates.chunks(PAIR_CHUNK) {
                        if near_leaks.len() >= 5 {
                            break;
                        }
                        if sig_cache.len() > MAX_SIG_CACHE {
                            sig_cache.clear();
                        }
                        let mut missing: Vec<u32> = Vec::new();
                        for &(i, j) in pair_chunk {
                            if !sig_cache.contains_key(&i) {
                                missing.push(i);
                            }
                            if !sig_cache.contains_key(&j) {
                                missing.push(j);
                            }
                        }
                        missing.sort_unstable();
                        missing.dedup();
                        if !missing.is_empty() {
                            let stg_ref = self.lsh_staging.as_ref();
                            let meta_ref = &self.lsh_meta;
                            let mem_refs = &self.lsh_in_memory_refs;
                            let computed: Vec<(u32, Option<[u64; MINHASH_NUM_PERM]>)> = missing
                                .par_iter()
                                .map(|&idx| -> Result<_> {
                                    let norm = if let Some(stg) = stg_ref {
                                        let mt = &meta_ref[idx as usize];
                                        let raw = stg.read_slice(mt.stage_off, mt.stage_len)?;
                                        String::from_utf8(raw).unwrap_or_default()
                                    } else if let Some(lookup) = in_memory_norm_lookup {
                                        let (si, ii) = mem_refs[idx as usize];
                                        lookup(si, ii)
                                    } else {
                                        String::new()
                                    };
                                    Ok((idx, mh.signature(&norm)))
                                })
                                .collect::<Result<_>>()?;
                            for (idx, sig) in computed {
                                if let Some(s) = sig {
                                    sig_cache.insert(idx, s);
                                }
                            }
                        }
                        for &(i, j) in pair_chunk {
                            if near_leaks.len() >= 5 {
                                break;
                            }
                            if let (Some(siga), Some(sigb)) = (sig_cache.get(&i), sig_cache.get(&j))
                            {
                                let sim = MinHashIndex::jaccard_estimate(siga, sigb);
                                if sim >= self.config.dedup_sim {
                                    let ma = &self.lsh_meta[i as usize];
                                    let mb = &self.lsh_meta[j as usize];
                                    let sa = &self.split_names[ma.split_idx as usize];
                                    let sb = &self.split_names[mb.split_idx as usize];
                                    let ida = self.id_arena.get(ma.id_span);
                                    let idb = self.id_arena.get(mb.id_span);
                                    near_leaks.push(format!("{sa}:{ida}<->{sb}:{idb}(J={sim:.2})"));
                                }
                            }
                        }
                    }

                    if let Some(ref pb) = pb {
                        pb.inc(1);
                    }
                }
                if let Some(pb) = pb {
                    pb.finish_and_clear();
                }

                if !near_leaks.is_empty() {
                    findings.push(PreflightFinding {
                        stage: "cross_split_leakage".into(),
                        code: "CROSS_SPLIT_NEAR_DUPLICATE_LEAKAGE".into(),
                        severity: CheckSeverity::Fail,
                        message: format!(
                            "Near-duplicate texts (MinHash Jaccard >= {:.2}) straddle splits",
                            self.config.dedup_sim
                        ),
                        remediation: Some(format!(
                            "Re-run `lemmata dataset split --dedup-sim {:.2}`",
                            self.config.dedup_sim
                        )),
                        sample_ids: near_leaks,
                    });
                }
            }
        }

        let fail_count = findings
            .iter()
            .filter(|f| f.severity == CheckSeverity::Fail)
            .count();
        let warn_count = findings
            .iter()
            .filter(|f| f.severity == CheckSeverity::Warn)
            .count();
        let ready = fail_count == 0 && (!self.config.strict || warn_count == 0);

        Ok(DatasetVerifyReport {
            ready,
            strict: self.config.strict,
            fail_count,
            warn_count,
            split_item_counts,
            questions: q_stats_map,
            tokenizer: tokenizer_stats,
            findings,
        })
    }
}

pub struct DatasetVerifier;

impl DatasetVerifier {
    /// Verify a split directory (`{train,val,cal,test}.jsonl` + optional `dataset_manifest.json`)
    /// by streaming each split file row-by-row with parallel chunk verification.
    pub fn verify_dir(
        config: &DatasetVerifyConfig,
        split_dir: &Path,
        questions: &BTreeMap<String, Question>,
    ) -> Result<DatasetVerifyReport> {
        if !split_dir.exists() || !split_dir.is_dir() {
            bail!("Split directory does not exist: {}", split_dir.display());
        }
        let manifest_path = split_dir.join("dataset_manifest.json");
        let manifest: Option<DatasetManifest> = if manifest_path.exists() {
            Some(serde_json::from_reader(File::open(&manifest_path)?)?)
        } else {
            None
        };

        let mut split_files: BTreeMap<String, PathBuf> = BTreeMap::new();
        for name in ["train", "val", "cal", "test"] {
            let p = split_dir.join(format!("{name}.jsonl"));
            if p.exists() {
                split_files.insert(name.to_string(), p);
            }
        }
        if split_files.is_empty() {
            bail!(
                "No `{{train,val,cal,test}}.jsonl` split files found in {}",
                split_dir.display()
            );
        }

        let split_names: Vec<String> = split_files.keys().cloned().collect();
        let mut acc = VerifyStream::new(
            config,
            questions,
            split_names.clone(),
            manifest.as_ref().and_then(|m| m.time_cuts.as_ref()),
            Some(split_dir),
        )?;
        let import_cfg = ImportConfig::reading(Some(questions));
        let transform = item_transform();
        let mut streamed_shas: HashMap<String, String> = HashMap::new();

        for (split_idx, name) in split_names.iter().enumerate() {
            let p = &split_files[name];
            let effective_transform = transform.for_file(p)?;
            acc.begin_split(split_idx);
            let mut loader = Loader::new(&import_cfg, false);
            let stem = unpacked(p)
                .0
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("split")
                .to_string();
            let place = p.display().to_string();
            let mut row_base = 0usize;
            let raw_sha = loader.stream_file_with_sha(p, &stem, &place, &place, &mut |chunk| {
                let items = effective_transform.apply(chunk)?;
                let n = items.len();
                acc.push_batch(split_idx, &items, row_base)?;
                row_base += n;
                Ok(())
            })?;
            loader.report.warn();
            if let (Some(sha), Some(file_name)) = (raw_sha, p.file_name().and_then(|s| s.to_str()))
            {
                streamed_shas.insert(file_name.to_string(), sha);
            }
        }

        let mut manifest_mismatches = Vec::new();
        if let Some(man) = manifest.as_ref() {
            for meta in man.splits.values() {
                let actual = if let Some(sha) = streamed_shas.get(&meta.file) {
                    Some(sha.clone())
                } else {
                    let p = split_dir.join(&meta.file);
                    p.exists().then(|| file_sha256_hex(&p).ok()).flatten()
                };
                if let Some(actual_sha) = actual
                    && actual_sha != meta.sha256
                {
                    manifest_mismatches.push(PreflightFinding {
                        stage: "cross_split_leakage".into(),
                        code: "MANIFEST_DIGEST_MISMATCH".into(),
                        severity: CheckSeverity::Fail,
                        message: format!(
                            "Split file '{}' SHA-256 differs from dataset_manifest.json (expected {}..., got {}...)",
                            meta.file,
                            short_digest(&meta.sha256, 12),
                            short_digest(&actual_sha, 12)
                        ),
                        remediation: Some(
                            "Re-run `lemmata dataset split` instead of editing split files in place"
                                .into(),
                        ),
                        sample_ids: vec![],
                    });
                }
            }
        }

        acc.finish(manifest_mismatches, None)
    }

    /// Verify a single dataset file before splitting or evaluation by streaming row-by-row.
    pub fn verify_file(
        config: &DatasetVerifyConfig,
        file_path: &Path,
        questions: &BTreeMap<String, Question>,
    ) -> Result<DatasetVerifyReport> {
        let mut acc =
            VerifyStream::new(config, questions, vec!["dataset".to_string()], None, None)?;
        let import_cfg = ImportConfig::reading(Some(questions));
        let transform = item_transform().for_file(file_path)?;
        let stem = unpacked(file_path)
            .0
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("dataset")
            .to_string();
        let place = file_path.display().to_string();
        let mut loader = Loader::new(&import_cfg, false);
        let mut row_base = 0usize;
        loader.stream_file(file_path, &stem, &place, &place, &mut |chunk| {
            let items = transform.apply(chunk)?;
            let n = items.len();
            acc.push_batch(0, &items, row_base)?;
            row_base += n;
            Ok(())
        })?;
        loader.report.warn();
        acc.finish(Vec::new(), None)
    }

    /// Verify a single in-memory slice without cloning items.
    pub(crate) fn verify_slice(
        config: &DatasetVerifyConfig,
        split_name: &str,
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
    ) -> Result<DatasetVerifyReport> {
        let mut acc =
            VerifyStream::new(config, questions, vec![split_name.to_string()], None, None)?;
        for (chunk_i, chunk) in items.chunks(STREAM_BATCH_ROWS).enumerate() {
            acc.push_batch(0, chunk, chunk_i * STREAM_BATCH_ROWS)?;
        }
        acc.finish(Vec::new(), None)
    }

    /// Run all 5 preflight verification stages on in-memory named splits.
    pub fn verify_splits(
        config: &DatasetVerifyConfig,
        splits: &BTreeMap<String, Vec<DataItem>>,
        questions: &BTreeMap<String, Question>,
        manifest: Option<&DatasetManifest>,
        split_dir: Option<&Path>,
    ) -> Result<DatasetVerifyReport> {
        let split_names: Vec<String> = splits.keys().cloned().collect();
        let split_slices: Vec<&[DataItem]> = splits.values().map(Vec::as_slice).collect();
        let mut acc = VerifyStream::new(
            config,
            questions,
            split_names,
            manifest.and_then(|m| m.time_cuts.as_ref()),
            None,
        )?;
        for (split_idx, slice) in split_slices.iter().enumerate() {
            acc.begin_split(split_idx);
            for (chunk_i, chunk) in slice.chunks(STREAM_BATCH_ROWS).enumerate() {
                acc.push_batch(split_idx, chunk, chunk_i * STREAM_BATCH_ROWS)?;
            }
        }

        let mut manifest_mismatches = Vec::new();
        if let (Some(man), Some(dir)) = (manifest, split_dir) {
            for meta in man.splits.values() {
                let p = dir.join(&meta.file);
                if p.exists()
                    && let Ok(actual_sha) = file_sha256_hex(&p)
                    && actual_sha != meta.sha256
                {
                    manifest_mismatches.push(PreflightFinding {
                        stage: "cross_split_leakage".into(),
                        code: "MANIFEST_DIGEST_MISMATCH".into(),
                        severity: CheckSeverity::Fail,
                        message: format!(
                            "Split file '{}' SHA-256 differs from dataset_manifest.json (expected {}..., got {}...)",
                            meta.file,
                            short_digest(&meta.sha256, 12),
                            short_digest(&actual_sha, 12)
                        ),
                        remediation: Some(
                            "Re-run `lemmata dataset split` instead of editing split files in place"
                                .into(),
                        ),
                        sample_ids: vec![],
                    });
                }
            }
        }

        let lookup = |si: usize, ii: usize| -> String {
            normalize_state_for_leakage(&split_slices[si][ii].state_text())
        };
        acc.finish(manifest_mismatches, Some(&lookup))
    }

    fn build_verify_report(report: &DatasetVerifyReport) -> crate::ui::term::Report {
        use crate::ui::term::{self, Column, Report, Table, Verdict, WarningBag};

        let (verdict, tag) = if report.ready {
            (Verdict::Pass, "READY")
        } else {
            (Verdict::Fail, "FAILED PREFLIGHT")
        };

        let max_rows = report
            .questions
            .values()
            .map(|q| q.labeled_count)
            .max()
            .unwrap_or(0);

        let mut q_table = Table::new([
            Column::left("Question"),
            Column::left("Type"),
            Column::right("Rows"),
            Column::right("Imbalance"),
            Column::right("Entropy"),
            Column::right("Room"),
            Column::right("Bayes"),
        ]);
        for (qid, qs) in &report.questions {
            let room = report
                .tokenizer
                .per_question_state_room
                .get(qid)
                .copied()
                .unwrap_or(report.tokenizer.min_state_room);
            q_table.row([
                qid.clone(),
                qs.question_type.clone(),
                term::fmt_count(qs.labeled_count as u64),
                format!("{:.1}:1", qs.imbalance_ratio),
                term::fmt_score(qs.normalized_entropy),
                format!("{room} tok"),
                term::fmt_pct(qs.empirical_bayes_ceiling),
            ]);
        }

        let t = &report.tokenizer;
        let tok_note = format!(
            "State tokens (max_len {}, {}): p50 {}, p95 {}, max {}, {} truncated ({:.1} %), {} collisions.",
            t.max_len,
            t.tokenizer_mode,
            t.state_tokens_p50,
            t.state_tokens_p95,
            t.state_tokens_max,
            t.truncated_items,
            t.truncated_pct,
            t.truncation_label_collisions
        );

        let mut warnings = WarningBag::new();
        let mut fail_notes = Vec::new();
        for f in &report.findings {
            let mut detail = clean(&f.message);
            if !f.sample_ids.is_empty() {
                let ids = clean(&f.sample_ids.join(", "));
                detail.push_str(&format!(" [samples: {ids}]"));
            }
            if let Some(rem) = &f.remediation {
                detail.push_str(&format!(" Fix: {}", clean(rem)));
            }
            match f.severity {
                CheckSeverity::Fail => {
                    fail_notes.push(format!("{} [{}] {detail}", term::FAIL, f.code));
                }
                CheckSeverity::Warn => {
                    let tpl = match f.code.as_str() {
                        "TRAIN_CLASS_LOW_SUPPORT" => {
                            "{n} classes have low training support (< 20)."
                        }
                        "VAL_CLASS_LOW_SUPPORT" => "{n} classes have low validation support (< 5).",
                        "CAL_BUCKET_UNDER_30" => {
                            "{n} calibration buckets have < 30 labeled decisions (will keep prior temp)."
                        }
                        "MODERATE_CLASS_IMBALANCE" | "SEVERE_CLASS_IMBALANCE" => {
                            "{n} questions show class imbalance."
                        }
                        _ => "",
                    };
                    if !tpl.is_empty() {
                        warnings.push_group(&f.code, tpl, detail);
                    } else {
                        warnings.push(detail);
                    }
                }
                CheckSeverity::Pass => {}
            }
        }

        let mut rep = Report::verdict(
            verdict,
            tag,
            format!(
                "{} rows across {} questions verified ({} fails, {} warnings).",
                term::fmt_count(max_rows as u64),
                report.questions.len(),
                report.fail_count,
                report.warn_count
            ),
        );
        if !q_table.is_empty() {
            rep = rep.table(q_table);
        }
        rep = rep.note(tok_note);
        for note in fail_notes {
            rep = rep.note(note);
        }
        if report.findings.is_empty() {
            rep = rep.note("All 5 preflight stages passed with zero warnings.");
        }
        rep.warnings(warnings)
    }

    pub fn format_table(report: &DatasetVerifyReport) -> String {
        Self::build_verify_report(report).render(crate::ui::term::ColorMode::for_stdout())
    }

    /// Prints results to `stdout` and grouped warnings to `stderr`.
    pub fn print_table(report: &DatasetVerifyReport) -> std::io::Result<()> {
        Self::build_verify_report(report).print()
    }

    pub fn format_json(report: &DatasetVerifyReport) -> Result<String> {
        Ok(serde_json::to_string_pretty(report)?)
    }
}

fn compute_imbalance_and_entropy(counts: &[usize], num_classes: usize) -> (f64, f64) {
    if counts.is_empty() {
        return (1.0, 0.0);
    }
    let max_c = *counts.iter().max().unwrap_or(&1) as f64;
    let min_c = (*counts.iter().min().unwrap_or(&1)).max(1) as f64;
    let ir = max_c / min_c;
    let total: f64 = counts.iter().sum::<usize>().max(1) as f64;
    let ent: f64 = -counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / total;
            p * p.ln()
        })
        .sum::<f64>();
    let denom = (num_classes.max(2) as f64).ln();
    (ir, (ent / denom).clamp(0.0, 1.0))
}

pub(super) fn resolve_ckpt_token_limits(ckpt: Checkpoint, dir: &Path) -> (usize, usize) {
    let agent_cfg_path = dir.join("rl_agent_config.json");
    if let Ok(text) = std::fs::read_to_string(&agent_cfg_path)
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&text)
    {
        let m = val
            .get("max_len")
            .and_then(|v| v.as_u64())
            .map(|x| x as usize)
            .unwrap_or_else(|| ckpt.context_window());
        let h = val
            .get("head_max_len")
            .and_then(|v| v.as_u64())
            .map(|x| x as usize)
            .unwrap_or_else(|| ckpt.head_budget());
        return (m, h);
    }
    // Both NLI zero-shot checkpoints were trained at 512 tokens (`DEFAULT_NLI_MAX_LEN` in `native.rs`)
    let max_len = match ckpt {
        Checkpoint::ModernBertZeroShot | Checkpoint::DebertaV3ZeroShot => 512,
        other => other.context_window(),
    };
    (max_len, ckpt.head_budget())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small archive can expand to more than the memory holds.
    #[test]
    fn an_archive_expands_only_up_to_its_limit() {
        let archive = |bytes| std::io::repeat(b' ').take(bytes);
        assert_eq!(expand(archive(10), 10).unwrap().len(), 10);
        let error = expand(archive(11), 10).unwrap_err().to_string();
        assert!(error.contains("more than 10 bytes"), "{error}");
    }

    /// The names of the first Parquet file in a directory were used for the labels of all, and the
    /// names of the column `label` for every column of numbers.
    #[test]
    fn class_names_are_for_one_column_of_one_file() {
        let config = ImportConfig::default();
        let mut loader = Loader::new(&config, true);
        for names in [["neg", "pos"], ["pos", "neg"]] {
            let row = json_record(serde_json::json!({"text": "x", "label": 1, "gt_stars": 1}));
            let file = RawFile {
                rows: vec![(1, row)],
                class_labels: [("label".into(), names.map(String::from).to_vec())].into(),
                ..RawFile::default()
            };
            let items = loader.add(file, "a", "a", "a").unwrap();
            let labels = items[0].ground_truth.as_ref().unwrap();
            assert_eq!(labels["default"], names[1]);
            assert_eq!(labels["stars"], 1);
        }
    }

    #[test]
    fn hf_split_name_sanitization_prevents_path_traversal() {
        let base_dir = Path::new("/tmp/lemmata_hf_out");
        let base_file = Path::new("/tmp/lemmata_hf_out/data.jsonl");
        for (raw, expected) in [
            ("train", "train"),
            ("validation", "val"),
            ("../../etc/passwd", "etc_passwd"),
            ("foo/bar\\baz", "foo_bar_baz"),
            ("..", "split"),
            (".", "split"),
            ("///", "split"),
            ("dev.v2", "dev_v2"),
        ] {
            let canon = canonical_hf_split_name(raw);
            assert_eq!(canon, expected, "raw={raw}");
            let (dir_p, _) = hf_split_output_path(base_dir, raw);
            assert_eq!(dir_p.parent(), Some(base_dir), "escaped dir for {raw}");
            assert!(!dir_p.to_string_lossy().contains(".."), "{dir_p:?}");
            let (file_p, sibling) = hf_split_output_path(base_file, raw);
            assert!(sibling);
            assert_eq!(
                file_p.parent(),
                base_file.parent(),
                "escaped file for {raw}"
            );
            assert!(!file_p.to_string_lossy().contains(".."), "{file_p:?}");
        }
    }

    #[test]
    fn detect_csv_delimiter_handles_quoted_semicolons_and_truncated_tail() {
        // Valid RFC-4180 comma CSV with quoted semicolons must stay comma-delimited.
        let quoted_semi = b"id,\"a;b;c;d\"\n1,\"hello;world;foo;bar\"\n2,\"foo;bar;baz;qux\"\n";
        assert_eq!(detect_csv_delimiter(quoted_semi, false).0, b',');

        // Header-only comma CSV with quoted semicolons must also stay comma-delimited.
        let hdr_only = b"id,\"notes;a;b\"";
        assert_eq!(detect_csv_delimiter(hdr_only, false).0, b',');

        // Mixed `;` and `,` header (`id;text;team,notes`) still picks `;`.
        let mixed = b"id;text;team,notes\n1;billing issue;billing\n2;server down;technical\n";
        assert_eq!(detect_csv_delimiter(mixed, false).0, b';');

        // Truncated 64 KiB peek cut mid-row must ignore the incomplete final line.
        let truncated = b"id;text;team,notes\n1;hello;billing\n2;partial_cut_with,commas,only";
        assert_eq!(detect_csv_delimiter(truncated, true).0, b';');

        // Valid semicolon CSVs containing escaped literal quotes (e.g. `24"" monitor`) must stay `;`.
        let semi_escaped_quote = b"id;title;label\n1;\"24\"\" monitor\";tech\n";
        assert_eq!(detect_csv_delimiter(semi_escaped_quote, false).0, b';');

        let mixed_escaped_quote =
            b"id;text;team,notes\n1;\"24\"\" monitor\";billing\n2;hello, world;tech\n";
        assert_eq!(detect_csv_delimiter(mixed_escaped_quote, false).0, b';');

        // Single-column quoted header with semicolons stays `,`.
        let single_quoted = b"\"a;b;c\"\n\"1;2;3\"\n";
        assert_eq!(detect_csv_delimiter(single_quoted, false).0, b',');

        // Comma CSV with unquoted `;` in header and multiline quoted field stays `,`.
        let multiline_comma = b"id,team;notes\n1,\"line1;\nline2;x\"\n";
        assert_eq!(detect_csv_delimiter(multiline_comma, false).0, b',');
    }

    #[test]
    fn buffered_archive_cap_stays_at_2_gib() {
        assert_eq!(MAX_BUFFERED_ARCHIVE_BYTES, 2u64 << 30);
    }
}
