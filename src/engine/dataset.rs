//! Dataset lifecycle management: canonical ingestion (`import`), deterministic leakage-safe
//! multi-split partitioning (`split`), and 5-stage ground-truth & tokenizer preflight (`verify`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, anyhow, bail};
use comfy_table::{Cell, Color, ContentArrangement, Table};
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
use crate::engine::hierarchical::{expected_labels, label_nodes, node_columns};
use crate::engine::metrics::{
    fnv1a64, format_utc_iso8601, parse_noul_ground_truth, parse_time_ms,
    resolve_ground_truth_for_question,
};
use crate::engine::primitives::offsets::{Cleaned, counts_bytes};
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
const LSH_BANDS: usize = 16;
/// Rows per LSH band.
const LSH_ROWS_PER_BAND: usize = 8;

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
    let mut cleaned = String::with_capacity(text.len());
    for ch in text.chars() {
        if ch == '\u{FEFF}' || ch == '\0' {
            continue;
        }
        for lower in ch.to_lowercase() {
            cleaned.push(lower);
        }
    }
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Stronger template-masking normalization for Stage 2 split grouping: masks URLs, emails,
/// hex/UUID identifiers, and digit runs (`#INV-9921` -> `<num>`) so boilerplate retry
/// tickets and system logs differing only in numbers/timestamps group into the same split.
pub fn normalize_template_for_grouping(text: &str) -> String {
    let base = normalize_state_for_leakage(text);
    let mut masked_tokens = Vec::new();
    for raw_tok in base.split_whitespace() {
        let tok = raw_tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '@' && c != ':');
        if tok.is_empty() {
            continue;
        }
        if tok.starts_with("http://") || tok.starts_with("https://") || tok.starts_with("www.") {
            masked_tokens.push("<url>".to_string());
            continue;
        }
        if tok.contains('@')
            && let Some((lhs, rhs)) = tok.split_once('@')
            && !lhs.is_empty()
            && rhs.contains('.')
        {
            masked_tokens.push("<email>".to_string());
            continue;
        }
        let has_digit = tok.chars().any(|c| c.is_ascii_digit());
        let all_hex_or_sep = tok
            .chars()
            .all(|c| c.is_ascii_hexdigit() || c == '-' || c == '_');
        if has_digit && all_hex_or_sep && tok.len() >= 8 {
            masked_tokens.push("<id>".to_string());
            continue;
        }
        // Replace contiguous numeric/currency/date/version runs (`$1,250.00`, `inv-9921`) -> `inv <num>`
        let chars: Vec<char> = tok.chars().collect();
        let mut sub = String::new();
        let mut in_digits = false;
        for (idx, &ch) in chars.iter().enumerate() {
            let next_is_digit = chars.get(idx + 1).is_some_and(|c| c.is_ascii_digit());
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
            if piece == "<num>" && masked_tokens.last().map(String::as_str) == Some("<num>") {
                continue;
            }
            masked_tokens.push(piece.to_string());
        }
    }
    masked_tokens.join(" ")
}

/// Compute a canonical per-item SHA-256 over `(id, state_text, ground_truth)`.
pub fn compute_item_digest(item: &DataItem) -> String {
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
    to_hex(&h.finalize())
}

/// Order-invariant SHA-256 digest of a slice of `DataItem`s (invariant to line shuffling).
pub fn compute_item_set_digest(items: &[DataItem]) -> String {
    let mut digests: Vec<String> = items.iter().map(compute_item_digest).collect();
    digests.sort_unstable();
    sha256_hex(digests.join("\n").as_bytes())
}

/// Order-invariant Merkle-style SHA-256 over exact model-visible `state_text()` values.
pub fn compute_state_merkle_sha256(items: &[DataItem]) -> String {
    let mut hashes: Vec<String> = items
        .iter()
        .map(|it| sha256_hex(it.state_text().as_bytes()))
        .collect();
    hashes.sort_unstable();
    sha256_hex(hashes.join("\n").as_bytes())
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

/// Write canonical `DataItem` records as deterministic newline-delimited JSON.
pub fn write_dataset_jsonl(path: &Path, items: &[DataItem]) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let file = File::create(path)
        .with_context(|| format!("Failed to create dataset file {}", path.display()))?;
    let mut writer = BufWriter::new(file);
    for item in items {
        serde_json::to_writer(&mut writer, item)?;
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    Ok(())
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

    /// [`Self::import`] with `transform` in place of `--trajectory-format`/`--preprocessor`.
    pub fn import_with(
        config: &ImportConfig,
        source: &ImportSource,
        output_path: Option<&Path>,
        transform: &ItemTransform,
    ) -> Result<(Vec<DataItem>, ImportReport)> {
        let mut report = ImportReport::default();
        let mut hf_class_labels: BTreeMap<String, Vec<String>> = BTreeMap::new();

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

        if let Some(out) = output_path.filter(|out| out.is_file())
            && files.iter().any(|(file, _)| same_file(file, out))
        {
            bail!(
                "--output would replace {}, which this import reads. Choose another path.",
                out.display()
            );
        }

        let mut loader = Loader::new(config, files.len() > 1);
        loader.class_labels = hf_class_labels;
        loader.report = report;
        let mut items = Vec::new();
        for (path, split) in &files {
            items.extend(match split {
                Some(split) => {
                    let uri = format!("{}/{split}", loader.report.source_description);
                    let file = read_raw_file(path, config.strict)?;
                    loader.add(file, split, &uri, &path.display().to_string())?
                }
                None => loader.read_file(path)?,
            });
        }
        let mut report = loader.report;

        // Every dataset read (`import`, `split`, `experiment`, `verify`) sees the served text.
        let items = match source {
            ImportSource::File(path) => transform.for_file(path)?.apply(items)?,
            _ => transform.apply(items)?,
        };
        report.preprocessor = transform.record();
        report.imported_items = items.len();
        report.item_set_digest = compute_item_set_digest(&items);

        if let Some(out) = output_path {
            report.refuse_wrong_offsets()?;
            write_dataset_jsonl(out, &items)?;
            report.output_path = Some(out.display().to_string());
            report.output_sha256 = Some(file_sha256_hex(out)?);
        }

        Ok((items, report))
    }

    pub fn format_table(report: &ImportReport) -> String {
        let mut table = Table::new();
        table
            .load_style(comfy_table::presets::UTF8_FULL)
            .set_content_arrangement(ContentArrangement::Dynamic)
            .set_header(vec![
                Cell::new("Import Metric").fg(Color::Cyan),
                Cell::new("Value").fg(Color::Green),
            ]);
        table.add_row(vec!["Source", &report.source_description]);
        if let Some(cmd) = &report.dry_run_command {
            table.add_row(vec!["Dry-Run Command", cmd]);
            return format!("\n📥 Dataset Import (Dry Run)\n{table}\n");
        }
        table.add_row(vec!["Rows Read", &report.total_rows_read.to_string()]);
        table.add_row(vec![
            "Canonical Items Imported",
            &report.imported_items.to_string(),
        ]);
        table.add_row(vec!["Labeled Items", &report.labeled_items.to_string()]);
        if report.dropped_empty > 0 {
            table.add_row(vec![
                "Dropped Empty States",
                &report.dropped_empty.to_string(),
            ]);
        }
        if report.skipped_malformed > 0 {
            table.add_row(vec![
                "Skipped Malformed Rows",
                &report.skipped_malformed.to_string(),
            ]);
        }
        if report.deduplicated_ids > 0 {
            table.add_row(vec![
                "Re-keyed Duplicate IDs",
                &report.deduplicated_ids.to_string(),
            ]);
        }
        table.add_row(vec!["Item-Set Digest", &report.item_set_digest]);
        if let Some(out) = &report.output_path {
            table.add_row(vec!["Output File", out]);
        }
        let mut out = format!("\n📥 Lemmata Dataset Import Summary\n{table}\n");
        if !report.warnings.is_empty() {
            out.push_str("\nWarnings:\n");
            for w in &report.warnings {
                out.push_str(&format!("  ⚠️  {}\n", clean(w)));
            }
        }
        out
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
    seen_ids: HashMap<String, usize>,
    pub(crate) report: ImportReport,
}

impl<'a> Loader<'a> {
    pub(crate) fn new(config: &'a ImportConfig, several_files: bool) -> Self {
        Self {
            config,
            several_files,
            class_labels: BTreeMap::new(),
            seen_ids: HashMap::new(),
            report: ImportReport::default(),
        }
    }

    /// The items of the file at `path`.
    pub(crate) fn read_file(&mut self, path: &Path) -> Result<Vec<DataItem>> {
        let file = read_raw_file(path, self.config.strict)?;
        let (name, _) = unpacked(path);
        let stem = name.file_stem().and_then(|s| s.to_str()).unwrap_or("item");
        let place = path.display().to_string();
        self.add(file, stem, &place, &place)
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
                    while self.seen_ids.contains_key(&item.id) {
                        if config.strict {
                            bail!("Duplicate item id '{id}' encountered in {place}");
                        }
                        let count = self.seen_ids.entry(id.clone()).or_default();
                        *count += 1;
                        item.id = format!("{id}#{count}");
                    }
                    renamed += usize::from(item.id != id);
                    self.seen_ids.insert(item.id.clone(), 0);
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
enum RowName {
    /// By its line, or its place in a list.
    #[default]
    Line,
    /// By its place among the rows. A quoted CSV value can hold line breaks.
    Row,
    /// By the file alone, which is one document.
    File,
}

/// Reads a file by its extension, without `.gz` or `.zst`.
fn read_raw_file(path: &Path, strict: bool) -> Result<RawFile> {
    if !path.exists() {
        bail!("Input file does not exist: {}", path.display());
    }
    let (name, packing) = unpacked(path);
    let format = name.extension().unwrap_or_default();
    let format = format.to_string_lossy().to_ascii_lowercase();
    let read = || {
        if packing.is_none() && std::fs::metadata(path)?.len() == 0 {
            return Ok(RawFile::default());
        }
        if matches!(format.as_str(), "parquet" | "pq") {
            if packing.is_some() {
                bail!("a Parquet file is compressed inside. Expand this one first");
            }
            return read_parquet_rows(path);
        }
        let (text, odd_bytes) = decode(read_bytes(path, packing)?)?;
        let text = text.strip_prefix('\u{FEFF}').unwrap_or(&text);
        let mut file = read_text_rows(text, &name, strict, &|json| serde_json::from_str(json))?;
        if odd_bytes > 0 {
            file.warnings.push(format!(
                "{odd_bytes} byte(s) are not UTF-8, and were read as Windows-1252. If the text looks wrong, convert the file first, for example with `iconv`"
            ));
        }
        Ok(file)
    };
    read().with_context(|| format!("Failed to parse data file: {}", path.display()))
}

/// Reads one JSON value. `dataset doctor` has its own, which takes a bare `NaN`.
type ParseJson<'a> = &'a dyn Fn(&str) -> serde_json::Result<serde_json::Value>;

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
            // Excel writes `;` between the columns where the comma is the decimal sign.
            let columns = |delimiter| {
                let mut reader = csv::ReaderBuilder::new();
                let mut reader = reader.delimiter(delimiter).from_reader(text.as_bytes());
                reader.headers().map_or(0, |header| header.len())
            };
            let semicolon = columns(b',') == 1 && columns(b';') > 1;
            let delimiter = if semicolon { b';' } else { b',' };
            let mut file = read_delimited_rows(text, delimiter, strict)?;
            if semicolon {
                let note =
                    "the header has `;` and no `,` between its columns, so `;` separates them";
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

/// A few kilobytes can expand to more than the memory holds.
const MAX_EXPANDED_BYTES: u64 = 2 << 30;

pub(crate) fn read_bytes(path: &Path, packing: Option<&str>) -> Result<Vec<u8>> {
    match packing {
        None => Ok(std::fs::read(path)?),
        Some("gz") => expand(
            flate2::read::MultiGzDecoder::new(File::open(path)?),
            MAX_EXPANDED_BYTES,
        ),
        Some(_) => expand(zstd::Decoder::new(File::open(path)?)?, MAX_EXPANDED_BYTES),
    }
}

/// All that an archive holds. One that ends too early is an error, not a short data set.
fn expand(archive: impl Read, limit: u64) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    archive
        .take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| {
            anyhow!("the archive is cut off or damaged ({e}). Copy or download it again")
        })?;
    if bytes.len() as u64 > limit {
        bail!(
            "the archive holds more than {limit} bytes. If you trust it, expand it yourself first"
        );
    }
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
        match run_parquet_bridge(bin, args) {
            Ok(Some(parsed)) => return Ok(parsed),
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

/// Reads the rows that `bin` prints, one JSON object per line. `None` means that `bin` is not
/// installed, or has no package that reads Parquet.
fn run_parquet_bridge(bin: &str, args: &[&str]) -> Result<Option<RawFile>> {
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
    let mut rows = Vec::new();
    let mut class_labels = BTreeMap::new();
    for line_res in BufReader::new(stdout).lines() {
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
        let row = serde_json::from_str(trimmed)
            .or_else(|e| serde_json::from_str(&null_non_finite(trimmed)).map_err(|_| e))
            .map_err(|e| format!("invalid JSON from `{bin}` ({e})"))
            .and_then(json_record);
        rows.push((rows.len() + 1, row));
    }
    let status = child.wait()?;
    let messages = messages.join().unwrap_or_default();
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
    let file = RawFile {
        rows,
        class_labels,
        ..RawFile::default()
    };
    Ok(Some(file.warn_of_rounded_numbers()))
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

fn canonicalize_record(
    mut map: RawRecord,
    default_id: &str,
    split_prefix: Option<&str>,
    source_uri: &str,
    config: &ImportConfig,
    hf_class_labels: &BTreeMap<String, Vec<String>>,
    notes: &mut LabelNotes,
) -> Result<Option<DataItem>> {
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

    let mut clean_state = raw_state;
    if !schema.into_iter().flatten().any(|(_, q)| keeps_text(q)) {
        let clean = |s: &str| sanitize_string(s, config);
        let counted = counts_bytes(Some(&gt_map), &evidence_units);
        let raw_state = counted.then(|| clean_state.clone());
        clean_state = sanitize_json_value(clean_state, config);
        if let Some(raw_state) = raw_state.filter(|raw| *raw != clean_state) {
            let turns = evidence_units.len();
            let texts = Cleaned::new(&raw_state, &clean_state, &clean);
            if let Err(e) = texts.move_offsets(Some(&mut gt_map), &mut evidence_units) {
                notes.wrong_offsets.push(format!("row '{id}': {e}"));
            }
            if evidence_units.len() < turns {
                notes
                    .add_bad_label("the cleaning changed a turn, so the turns are left out".into());
            }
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
            return Ok(None);
        }
        if config.strict {
            bail!("Record '{id}' has an empty model-visible state");
        }
    }

    let mut item = DataItem::new(id, clean_state, final_uri);
    if !gt_map.is_empty() {
        item = item.with_ground_truth(gt_map);
    }
    if !metadata.is_empty() {
        item = item.with_metadata(metadata);
    }
    item.evidence_units = evidence_units;
    Ok(Some(item))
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
    coeffs: [(u64, u64); MINHASH_NUM_PERM],
}

impl MinHashIndex {
    pub fn new(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed ^ 0x4D49_4E48_4153_4831);
        let mut coeffs = [(0u64, 0u64); MINHASH_NUM_PERM];
        for pair in &mut coeffs {
            pair.0 = sm.next_u64() | 1; // odd multiplier in Z_{2^64}
            pair.1 = sm.next_u64();
        }
        Self { coeffs }
    }

    /// Compute 128-permutation MinHash over character 5-grams of `normalized_text`.
    /// Returns `None` if `normalized_text` has fewer than 4 words.
    pub fn signature(&self, normalized_text: &str) -> Option<[u64; MINHASH_NUM_PERM]> {
        if normalized_text.split_whitespace().count() < 4 {
            return None;
        }
        let chars: Vec<char> = normalized_text.chars().collect();
        let mut shingle_hashes = Vec::new();
        if chars.len() <= 5 {
            shingle_hashes.push(fnv1a64(normalized_text.as_bytes()));
        } else {
            let mut buf = String::with_capacity(20);
            for win in chars.windows(5) {
                buf.clear();
                for &c in win {
                    buf.push(c);
                }
                shingle_hashes.push(fnv1a64(buf.as_bytes()));
            }
            shingle_hashes.sort_unstable();
            shingle_hashes.dedup();
        }
        if shingle_hashes.is_empty() {
            return None;
        }

        let mut sig = [u64::MAX; MINHASH_NUM_PERM];
        for &sh in &shingle_hashes {
            for (k, &(a, b)) in self.coeffs.iter().enumerate() {
                let h = a.wrapping_mul(sh).wrapping_add(b);
                if h < sig[k] {
                    sig[k] = h;
                }
            }
        }
        Some(sig)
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

struct DisjointSet {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        if self.rank[ra] < self.rank[rb] {
            self.parent[ra] = rb;
        } else if self.rank[ra] > self.rank[rb] {
            self.parent[rb] = ra;
        } else {
            self.parent[rb] = ra;
            self.rank[ra] = self.rank[ra].saturating_add(1);
        }
    }
}

pub struct DatasetSplitter;

impl DatasetSplitter {
    /// Partition `items` into leakage-free, group-aware stratified splits and write them to `out_dir`.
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
        let reading = ImportConfig {
            strict: config.strict,
            ..ImportConfig::reading(Some(questions))
        };
        let source = ImportSource::File(input_path.to_path_buf());
        let (items, report) = DatasetImporter::import(&reading, &source, None)?;
        report.warn();
        report.refuse_wrong_offsets()?;
        let src_sha = file_sha256_hex(input_path).ok();
        let mut output = Self::split_items(config, &items, questions, src_sha)?;
        // The `cal.jsonl` of an earlier split can hold rows of the new `train.jsonl`.
        let old = ["train", "val", "cal", "test"].iter().find(|name| {
            !output.splits.contains_key(**name) && out_dir.join(format!("{name}.jsonl")).exists()
        });
        if let Some(name) = old {
            bail!(
                "{} is already there, and this split has no `{name}`. Later commands would read it as a part of this split, and its rows can be in `train` or `test` too. Delete it, or choose another --out-dir.",
                out_dir.join(format!("{name}.jsonl")).display()
            );
        }
        for warning in &output.manifest.dedup.warnings {
            warn(warning);
        }
        // Split again without the flag, a split file still holds its preprocessor's output.
        let held = held_rewrite(input_path).ok().flatten();
        output.manifest.preprocessor = held.or_else(|| item_transform().record());
        std::fs::create_dir_all(out_dir)
            .with_context(|| format!("Failed to create split dir {}", out_dir.display()))?;

        for (split_name, split_items) in &output.splits {
            let fname = format!("{split_name}.jsonl");
            let fpath = out_dir.join(&fname);
            write_dataset_jsonl(&fpath, split_items)?;
            let f_sha = file_sha256_hex(&fpath)?;
            if let Some(meta) = output.manifest.splits.get_mut(split_name) {
                meta.sha256 = f_sha;
            }
        }

        let manifest_path = out_dir.join("dataset_manifest.json");
        serde_json::to_writer_pretty(File::create(&manifest_path)?, &output.manifest)?;
        Ok(output.manifest)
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
        let items: Vec<DataItem> = if config.dedup_action == DedupAction::DropExact {
            let mut seen_exact = HashSet::new();
            let mut kept = Vec::with_capacity(raw_items.len());
            for item in raw_items {
                let norm = normalize_state_for_leakage(&item.state_text());
                let gt_bytes = serde_json::to_vec(&item.ground_truth).unwrap_or_default();
                let key = (norm, gt_bytes);
                if seen_exact.insert(key) {
                    kept.push(item.clone());
                } else {
                    dropped_exact_duplicates += 1;
                }
            }
            kept
        } else {
            raw_items.to_vec()
        };

        let n = items.len();
        if n < 2 {
            bail!("Fewer than 2 unique items remain after exact deduplication");
        }

        let mut uf = DisjointSet::new(n);

        // Stage 1: Explicit `--group-col` grouping (checks `metadata` first, then structured `state`)
        if let Some(gcol) = &config.group_col {
            let mut by_group: BTreeMap<String, usize> = BTreeMap::new();
            let has = |i: &DataItem| i.metadata.contains_key(gcol) || i.state.get(gcol).is_some();
            if !items.iter().any(has) {
                bail!(
                    "No row has the --group-col '{gcol}', so nothing would keep the rows of one group in one split"
                );
            }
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

        // Stage 2: Normalized Template SHA-256 grouping (masks emails/URLs/UUIDs/digit runs)
        if config.dedup_sim > 0.0 {
            let mut by_template: HashMap<String, usize> = HashMap::with_capacity(n);
            for (idx, item) in items.iter().enumerate() {
                let tmpl = normalize_template_for_grouping(&item.state_text());
                if !tmpl.is_empty() {
                    let digest = sha256_hex(tmpl.as_bytes());
                    if let Some(&first_idx) = by_template.get(&digest) {
                        uf.union(first_idx, idx);
                    } else {
                        by_template.insert(digest, idx);
                    }
                }
            }
        }

        // Stage 3: 128-hash MinHash + 16x8 Banded LSH near-duplicate clustering (skips <4-word texts)
        if config.dedup_sim > 0.0 && config.dedup_sim < 1.0 {
            let mh = MinHashIndex::new(config.seed);
            let sigs: Vec<Option<[u64; MINHASH_NUM_PERM]>> = items
                .iter()
                .map(|it| mh.signature(&normalize_state_for_leakage(&it.state_text())))
                .collect();

            let mut buckets: BTreeMap<(usize, u64), Vec<usize>> = BTreeMap::new();
            for (idx, maybe_sig) in sigs.iter().enumerate() {
                if let Some(sig) = maybe_sig {
                    for b in 0..LSH_BANDS {
                        buckets
                            .entry((b, MinHashIndex::band_hash(sig, b)))
                            .or_default()
                            .push(idx);
                    }
                }
            }

            for members in buckets.values() {
                if members.len() < 2 {
                    continue;
                }
                for (pos, &i) in members.iter().enumerate() {
                    let Some(sig_i) = &sigs[i] else { continue };
                    // Bound per-member window in huge buckets to stay strictly O(N)
                    let window_end = (pos + 64).min(members.len());
                    for &j in &members[pos + 1..window_end] {
                        if uf.find(i) == uf.find(j) {
                            continue;
                        }
                        if let Some(sig_j) = &sigs[j]
                            && MinHashIndex::jaccard_estimate(sig_i, sig_j) >= config.dedup_sim
                        {
                            uf.union(i, j);
                        }
                    }
                }
            }
        }

        // Materialize atomic leakage groups
        let mut comp_map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for idx in 0..n {
            comp_map.entry(uf.find(idx)).or_default().push(idx);
        }

        let mut clusters_found = 0usize;
        let mut grouped_items = 0usize;
        let mut max_cluster_size = 0usize;
        for members in comp_map.values() {
            max_cluster_size = max_cluster_size.max(members.len());
            if members.len() > 1 {
                clusters_found += 1;
                grouped_items += members.len();
            }
        }
        let mut dedup_warnings = Vec::new();
        if max_cluster_size > (n / 20).max(5) {
            dedup_warnings.push(format!(
                "Largest near-duplicate/entity group spans {max_cluster_size} items ({:.1}% of dataset)",
                (max_cluster_size as f64 / n as f64) * 100.0
            ));
        }

        // Build multi-question / multi-label binary stratification indicators
        let (item_strata, num_strata) = extract_stratification_indicators(&items, questions);

        struct GroupUnit {
            group_id: String,
            det_hash: u64,
            member_indices: Vec<usize>,
            counts: BTreeMap<usize, usize>,
        }

        let mut groups: Vec<GroupUnit> = comp_map
            .into_values()
            .map(|members| {
                let min_id = members
                    .iter()
                    .map(|&i| items[i].id.as_str())
                    .min()
                    .unwrap_or("");
                let mut seed_buf = Vec::with_capacity(8 + min_id.len());
                seed_buf.extend_from_slice(&config.seed.to_le_bytes());
                seed_buf.extend_from_slice(min_id.as_bytes());
                let det_hash = sha256_u64_prefix(&seed_buf);
                let group_id = format!("grp_{:012x}", det_hash & 0xFFFF_FFFF_FFFF);
                let mut counts = BTreeMap::new();
                for &i in &members {
                    for &s_idx in &item_strata[i] {
                        *counts.entry(s_idx).or_insert(0) += 1;
                    }
                }
                GroupUnit {
                    group_id,
                    det_hash,
                    member_indices: members,
                    counts,
                }
            })
            .collect();

        // Sort deterministically so group indices are 100% platform-invariant
        groups.sort_by_key(|g| (g.det_hash, g.group_id.clone()));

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
            for (&l, &c) in &g.counts {
                total_per_stratum[l] += c;
                groups_per_stratum[l] += 1;
            }
        }

        let mut assigned_split: Vec<Option<usize>> = vec![None; groups.len()];
        let mut assigned_items = vec![0usize; num_splits];
        let mut assigned_stratum = vec![vec![0usize; num_strata]; num_splits];

        // Every labelled group with its rarest label. The largest clusters come first, while each
        // split has room to make up for them, then the rarest labels, then the seeded hash order.
        let mut order: Vec<(usize, usize)> = Vec::new();
        for (gi, g) in groups.iter().enumerate() {
            let labels = g.counts.keys().copied();
            if let Some(rarest_l) = labels.min_by_key(|&l| (total_per_stratum[l], l)) {
                order.push((gi, rarest_l));
            }
        }
        order.sort_by_key(|&(gi, l)| {
            let size = groups[gi].member_indices.len();
            (std::cmp::Reverse(size), total_per_stratum[l], l)
        });
        let mut time_cuts = None;
        if let Some(column) = &config.time_col {
            let members: Vec<&[usize]> = groups.iter().map(|g| &g.member_indices[..]).collect();
            let warnings = &mut dedup_warnings;
            let (by_time, cuts) =
                split_by_time(column, &items, &members, &active_splits, warnings)?;
            assigned_split = by_time;
            time_cuts = Some(cuts);
            order.clear(); // The time decides, and not the labels.
        }
        // The first pass places every group. The others take each one out and put it where it fits
        // best among all the rest, which evens out what the large clusters left behind.
        for _ in 0..3 {
            for &(gi, rarest_l) in &order {
                let g = &groups[gi];
                let w = g.member_indices.len();
                if let Some(s) = assigned_split[gi].take() {
                    assigned_items[s] -= w;
                    for (&l, &c) in &g.counts {
                        assigned_stratum[s][l] -= c;
                    }
                }

                // Rare-class train-first floor: never allow a class to land in eval with 0 in train!
                let chosen_s = if assigned_stratum[train_split_idx][rarest_l] == 0 {
                    train_split_idx
                } else if groups_per_stratum[rarest_l] < num_splits
                    && assigned_stratum[test_split_idx][rarest_l] == 0
                {
                    test_split_idx
                } else {
                    // The split where the group adds the least to the chi-square error,
                    // `sum((got - want)^2 / want)` over its labels and its items. A plain sum of what a
                    // split still wants lets train win on the other questions' labels long after it has
                    // its share of this one. The square keeps a large cluster out of a small split.
                    let growth = |s: usize| -> f64 {
                        let grow = |add: usize, missing: f64, want: f64| {
                            add as f64 * (add as f64 - 2.0 * missing) / want
                        };
                        let labels = g.counts.iter().map(|(&l, &c)| {
                            let want = active_splits[s].1 * total_per_stratum[l] as f64;
                            grow(c, want - assigned_stratum[s][l] as f64, want)
                        });
                        let missing = desired_items[s] - assigned_items[s] as f64;
                        labels.sum::<f64>() + grow(w, missing, desired_items[s])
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
                for (&l, &c) in &g.counts {
                    assigned_stratum[chosen_s][l] += c;
                }
            }
        }

        // Assign any completely unlabeled groups proportionally to remaining split deficits
        let mut unlabeled_groups: Vec<usize> = (0..groups.len())
            .filter(|&gi| assigned_split[gi].is_none())
            .collect();
        unlabeled_groups.sort_by_key(|&gi| {
            (
                std::cmp::Reverse(groups[gi].member_indices.len()),
                groups[gi].det_hash,
            )
        });
        for gi in unlabeled_groups {
            let w = groups[gi].member_indices.len();
            let chosen_s = (0..num_splits)
                .max_by(|&sa, &sb| {
                    let rem_a = (desired_items[sa] - assigned_items[sa] as f64)
                        / desired_items[sa].max(1.0);
                    let rem_b = (desired_items[sb] - assigned_items[sb] as f64)
                        / desired_items[sb].max(1.0);
                    rem_a
                        .total_cmp(&rem_b)
                        .then_with(|| active_splits[sb].2.cmp(&active_splits[sa].2))
                })
                .unwrap_or(train_split_idx);
            assigned_split[gi] = Some(chosen_s);
            assigned_items[chosen_s] += w;
        }

        // Guarantee non-empty train and test when n >= num_splits
        if time_cuts.is_none()
            && assigned_items[test_split_idx] == 0
            && let Some(donor_gi) = (0..groups.len())
                .filter(|&gi| assigned_split[gi] == Some(train_split_idx))
                .min_by_key(|&gi| (groups[gi].member_indices.len(), groups[gi].det_hash))
            && assigned_items[train_split_idx] > groups[donor_gi].member_indices.len()
        {
            let w = groups[donor_gi].member_indices.len();
            assigned_split[donor_gi] = Some(test_split_idx);
            assigned_items[train_split_idx] -= w;
            assigned_items[test_split_idx] += w;
        }

        // Build per-split item vectors (deterministically shuffled by `--seed` within each split)
        let mut split_items_map: BTreeMap<String, Vec<DataItem>> = BTreeMap::new();
        let mut split_group_counts: BTreeMap<String, usize> = BTreeMap::new();
        for (name, _, _) in &active_splits {
            split_items_map.insert((*name).to_string(), Vec::new());
            split_group_counts.insert((*name).to_string(), 0);
        }

        for (gi, g) in groups.iter().enumerate() {
            let s_idx = assigned_split[gi].unwrap_or(train_split_idx);
            let s_name = active_splits[s_idx].0;
            *split_group_counts.entry(s_name.to_string()).or_insert(0) += 1;
            let record_group_tag = g.member_indices.len() > 1 || config.group_col.is_some();
            let bucket = split_items_map.get_mut(s_name).unwrap();
            for &item_idx in &g.member_indices {
                let mut item = items[item_idx].clone();
                if record_group_tag {
                    item.metadata.insert(
                        "leakage_group_id".to_string(),
                        serde_json::Value::String(g.group_id.clone()),
                    );
                }
                bucket.push(item);
            }
        }

        let empty: Vec<&str> = active_splits
            .iter()
            .map(|(name, _, _)| *name)
            .filter(|name| split_items_map[*name].is_empty())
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
        for vec in split_items_map.values_mut() {
            rng.shuffle(vec);
        }

        // Compute per-split metadata and per-question support matrix
        let mut splits_meta = BTreeMap::new();
        for (name, _, _) in &active_splits {
            let s_items = &split_items_map[*name];
            let jsonl_bytes = serialize_items_jsonl_bytes(s_items)?;
            splits_meta.insert(
                (*name).to_string(),
                SplitFileMeta {
                    file: format!("{name}.jsonl"),
                    sha256: sha256_hex(&jsonl_bytes),
                    item_set_digest: compute_item_set_digest(s_items),
                    state_merkle_sha256: compute_state_merkle_sha256(s_items),
                    items: s_items.len(),
                    groups: split_group_counts.get(*name).copied().unwrap_or(0),
                },
            );
        }

        let per_question_support = compute_per_question_support(&split_items_map, questions);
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
                clusters_found,
                grouped_items,
                max_cluster_size,
                warnings: dedup_warnings,
            },
            splits: splits_meta,
            time_cuts,
            per_question_support,
            preprocessor: None,
        };

        Ok(SplitOutput {
            splits: split_items_map,
            manifest,
        })
    }

    pub fn format_table(manifest: &DatasetManifest) -> String {
        let mut table = Table::new();
        table
            .load_style(comfy_table::presets::UTF8_FULL)
            .set_content_arrangement(ContentArrangement::Dynamic)
            .set_header(vec![
                Cell::new("Split").fg(Color::Cyan),
                Cell::new("File").fg(Color::White),
                Cell::new("Items").fg(Color::Green),
                Cell::new("Groups").fg(Color::Yellow),
                Cell::new("Item-Set SHA-256 Prefix").fg(Color::DarkGrey),
            ]);
        for name in ["train", "val", "cal", "test"] {
            if let Some(meta) = manifest.splits.get(name) {
                table.add_row(vec![
                    name.to_string(),
                    meta.file.clone(),
                    meta.items.to_string(),
                    meta.groups.to_string(),
                    meta.item_set_digest.chars().take(16).collect(),
                ]);
            }
        }
        let cuts = manifest.time_cuts.as_ref().map_or(String::new(), |cuts| {
            let start = |name: &str| Some(format!(", {name} from {}", cuts.starts.get(name)?));
            let starts: String = ["val", "cal", "test"]
                .into_iter()
                .filter_map(start)
                .collect();
            format!("Split by `{}`: train first{starts}\n", cuts.column)
        });
        format!(
            "\n✂️  Dataset Split Manifest ({}, seed={})\nNear-duplicate clusters grouped: {} ({} items, max cluster={})\n{cuts}{table}\n",
            manifest.split_id,
            manifest.seed,
            manifest.dedup.clusters_found,
            manifest.dedup.grouped_items,
            manifest.dedup.max_cluster_size
        )
    }
}

fn time_value<'i>(item: &'i DataItem, column: &str) -> Option<&'i serde_json::Value> {
    let value = item.metadata.get(column);
    value.or_else(|| item.state.get(column))
}

/// Gives each group a split by the time of its latest row, so that no split holds a row from after
/// the start of the next one. Rows of one time stay together, because nothing says which of them
/// came first.
fn split_by_time(
    column: &str,
    items: &[DataItem],
    groups: &[&[usize]],
    splits: &[(&'static str, f64, usize)],
    warnings: &mut Vec<String>,
) -> Result<(Vec<Option<usize>>, TimeCuts)> {
    let time = |item: &DataItem| time_value(item, column).and_then(parse_time_ms);
    let times: Vec<Option<(i64, bool)>> = items.iter().map(time).collect();
    let row = |i: usize| {
        let value = time_value(&items[i], column);
        let value = value.map_or("none".to_string(), ToString::to_string);
        format!("row '{}' has {value}", items[i].id)
    };
    if let Some(first) = times.iter().position(Option::is_none) {
        bail!(
            "{} of {} rows have no readable time in --time-col '{column}': {}. Such a row could be from after a cut, so give it a time or take it out. A time is RFC 3339, `YYYY-MM-DD`, or Unix seconds or milliseconds",
            times.iter().filter(|t| t.is_none()).count(),
            items.len(),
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
    let latest = |g: usize| groups[g].iter().copied().max_by_key(|&i| times[i]);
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
        let middle = (before as f64 + rows as f64 / 2.0) / items.len() as f64;
        let mut share = 0.0;
        let by_share = splits.iter().position(|(_, ratio, _)| {
            share += ratio;
            middle < share
        });
        let split = match before {
            0 => 0,
            _ if before + rows == items.len() => splits.len() - 1,
            _ => by_share.unwrap_or(splits.len() - 1),
        };
        before += rows;
        if split != last {
            (last, start) = (split, at(same_time[0]));
            let value = time_value(&items[latest[same_time[0]]], column).cloned();
            starts.insert(splits[split].0.to_string(), value.unwrap_or_default());
        }
        for &g in same_time {
            assigned[g] = Some(split);
            crossing[split] += usize::from(groups[g].iter().any(|&i| times[i] < start));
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

/// The rows on the wrong side of a time cut. A row from before the start of its split is there only
/// for a later row of its group.
fn audit_time_cuts(
    cuts: &TimeCuts,
    splits: &BTreeMap<String, Vec<DataItem>>,
    findings: &mut Vec<PreflightFinding>,
) {
    const NEVER: (i64, bool) = (i64::MIN, false);
    // A start that cannot be read lets no row of the split before it pass.
    let start = |name: &str| Some(parse_time_ms(cuts.starts.get(name)?).unwrap_or(NEVER));
    let time = |row: &DataItem| time_value(row, &cuts.column).and_then(parse_time_ms);
    let group = |row: &DataItem| Some(row.metadata.get("leakage_group_id")?.to_string());
    let names = ["train", "val", "cal", "test"];
    let mut wrong = Vec::new();
    for (i, name) in names.into_iter().enumerate() {
        let rows = splits.get(name).map_or(&[][..], Vec::as_slice);
        let from = start(name).unwrap_or(NEVER);
        let until = names[i + 1..].iter().find_map(|next| start(next));
        let in_time = |row: &DataItem| {
            time(row).is_some_and(|t| from <= t && until.is_none_or(|until| t < until))
        };
        let on_time = rows.iter().filter(|row| in_time(row));
        let groups: HashSet<String> = on_time.filter_map(group).collect();
        let is_wrong = |row: &&DataItem| {
            let early = time(row).is_some_and(|t| t < from);
            !in_time(row) && !(early && group(row).is_some_and(|g| groups.contains(&g)))
        };
        wrong.extend(
            rows.iter()
                .filter(is_wrong)
                .map(|row| format!("{name}:{}", row.id)),
        );
    }
    if !wrong.is_empty() {
        findings.push(PreflightFinding {
            stage: "cross_split_leakage".into(),
            code: "TIME_CUT_CROSSED".into(),
            severity: CheckSeverity::Fail,
            message: format!(
                "{} row(s) are on the wrong side of a time cut in dataset_manifest.json, or have no readable time in '{}'",
                wrong.len(),
                cuts.column
            ),
            remediation: Some(format!(
                "Re-run `lemmata dataset split --time-col {}`",
                cuts.column
            )),
            sample_ids: wrong.into_iter().take(5).collect(),
        });
    }
}

fn serialize_items_jsonl_bytes(items: &[DataItem]) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    for item in items {
        serde_json::to_writer(&mut buf, item)?;
        buf.push(b'\n');
    }
    Ok(buf)
}

fn extract_stratification_indicators(
    items: &[DataItem],
    questions: &BTreeMap<String, Question>,
) -> (Vec<Vec<usize>>, usize) {
    let mut key_to_idx: BTreeMap<(String, String), usize> = BTreeMap::new();
    let mut per_item: Vec<Vec<usize>> = Vec::with_capacity(items.len());

    let mut intern = |q: &str, lbl: String| -> usize {
        let next = key_to_idx.len();
        *key_to_idx.entry((q.to_string(), lbl)).or_insert(next)
    };

    for item in items {
        let mut tags = Vec::new();
        if questions.is_empty() {
            if let Some(gt) = &item.ground_truth {
                for (k, v) in gt {
                    for lbl in extract_canonical_labels_from_value(v, None) {
                        tags.push(intern(k, lbl));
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
                        tags.push(intern(qid, lbl));
                    }
                }
            }
        }
        tags.sort_unstable();
        tags.dedup();
        per_item.push(tags);
    }
    (per_item, key_to_idx.len())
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

fn compute_per_question_support(
    splits: &BTreeMap<String, Vec<DataItem>>,
    questions: &BTreeMap<String, Question>,
) -> BTreeMap<String, BTreeMap<String, BTreeMap<String, usize>>> {
    let mut out: BTreeMap<String, BTreeMap<String, BTreeMap<String, usize>>> = BTreeMap::new();
    for (qid, q) in questions {
        let q_entry = out.entry(qid.clone()).or_default();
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
            for s_name in splits.keys() {
                split_counts.insert(s_name.clone(), 0);
            }
        }
        for (s_name, items) in splits {
            for item in items {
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
    out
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

pub struct DatasetVerifier;

impl DatasetVerifier {
    /// Verify a split directory (`{train,val,cal,test}.jsonl` + optional `dataset_manifest.json`).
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

        let mut splits = BTreeMap::new();
        for name in ["train", "val", "cal", "test"] {
            let p = split_dir.join(format!("{name}.jsonl"));
            if p.exists() {
                splits.insert(name.to_string(), read_dataset_items(&p, questions)?);
            }
        }
        if splits.is_empty() {
            bail!(
                "No `{{train,val,cal,test}}.jsonl` split files found in {}",
                split_dir.display()
            );
        }
        Self::verify_splits(
            config,
            &splits,
            questions,
            manifest.as_ref(),
            Some(split_dir),
        )
    }

    /// Verify a single dataset file before splitting or evaluation.
    pub fn verify_file(
        config: &DatasetVerifyConfig,
        file_path: &Path,
        questions: &BTreeMap<String, Question>,
    ) -> Result<DatasetVerifyReport> {
        let items = read_dataset_items(file_path, questions)?;
        let mut splits = BTreeMap::new();
        splits.insert("dataset".to_string(), items);
        Self::verify_splits(config, &splits, questions, None, None)
    }

    /// Run all 5 preflight verification stages on in-memory named splits.
    pub fn verify_splits(
        config: &DatasetVerifyConfig,
        splits: &BTreeMap<String, Vec<DataItem>>,
        questions: &BTreeMap<String, Question>,
        manifest: Option<&DatasetManifest>,
        split_dir: Option<&Path>,
    ) -> Result<DatasetVerifyReport> {
        if questions.is_empty() {
            bail!("Question schema cannot be empty for dataset verification");
        }

        let mut findings = Vec::new();
        let split_item_counts: BTreeMap<String, usize> =
            splits.iter().map(|(k, v)| (k.clone(), v.len())).collect();

        let is_multi_split = splits.contains_key("train") || splits.len() > 1;
        let primary_train_key = if splits.contains_key("train") {
            "train"
        } else {
            splits
                .keys()
                .next()
                .map(String::as_str)
                .unwrap_or("dataset")
        };

        // --------------------------------------------------------------------
        // Stage 1: Schema <-> Label Bijection, Noise & Empirical Bayes Ceiling
        // --------------------------------------------------------------------
        for (s_name, s_items) in splits {
            if s_items.is_empty() {
                findings.push(PreflightFinding {
                    stage: "schema_bijection".into(),
                    code: "EMPTY_SPLIT".into(),
                    severity: CheckSeverity::Fail,
                    message: format!("Split '{s_name}' contains 0 items"),
                    remediation: Some("Increase dataset size or adjust --ratios".into()),
                    sample_ids: vec![],
                });
            }
            let mut seen_ids = HashSet::new();
            let mut dup_ids = Vec::new();
            let mut blank_ids = Vec::new();
            for item in s_items {
                if !seen_ids.insert(item.id.as_str()) && dup_ids.len() < 5 {
                    dup_ids.push(item.id.clone());
                }
                if item.state_text().trim().is_empty() && blank_ids.len() < 5 {
                    blank_ids.push(item.id.clone());
                }
            }
            if !dup_ids.is_empty() {
                findings.push(PreflightFinding {
                    stage: "schema_bijection".into(),
                    code: "DUPLICATE_ITEM_IDS".into(),
                    severity: CheckSeverity::Fail,
                    message: format!("Split '{s_name}' has duplicate item IDs"),
                    remediation: Some(
                        "Run `lemmata dataset import` to canonicalize unique IDs".into(),
                    ),
                    sample_ids: dup_ids,
                });
            }
            if !blank_ids.is_empty() {
                findings.push(PreflightFinding {
                    stage: "schema_bijection".into(),
                    code: "EMPTY_STATE_TEXT".into(),
                    severity: CheckSeverity::Fail,
                    message: format!(
                        "Split '{s_name}' contains items with blank model-visible state"
                    ),
                    remediation: Some("Re-import with `--drop-empty`".into()),
                    sample_ids: blank_ids,
                });
            }
        }

        // Orphan ground-truth keys check
        let mut orphan_keys: BTreeSet<String> = BTreeSet::new();
        for s_items in splits.values() {
            for item in s_items {
                if let Some(gt) = &item.ground_truth {
                    for k in gt.keys() {
                        if k != "default" && !questions.keys().any(|qk| qk.eq_ignore_ascii_case(k))
                        {
                            orphan_keys.insert(k.clone());
                        }
                    }
                }
            }
        }
        if !orphan_keys.is_empty() {
            findings.push(PreflightFinding {
                stage: "schema_bijection".into(),
                code: "ORPHAN_GROUND_TRUTH_KEY".into(),
                severity: CheckSeverity::Warn,
                message: format!(
                    "Ground-truth contains keys absent from schema: {:?}",
                    orphan_keys
                ),
                remediation: Some("Map target keys with `--label-map <qid>=<col>`".into()),
                sample_ids: vec![],
            });
        }

        let support_map = compute_per_question_support(splits, questions);
        let mut q_stats_map = BTreeMap::new();

        for (qid, q) in questions {
            let valid_choices: Vec<String> = choice_labels(q);
            let valid_lower: HashSet<String> =
                valid_choices.iter().map(|s| s.to_lowercase()).collect();
            let num_score_levels = q.render_options().len();

            let items = splits.values().flatten();
            let all_items_total = expected_labels(qid, items, questions);
            let mut labeled_total = 0usize;
            let mut oov_samples = Vec::new();
            let mut malformed_samples = Vec::new();
            let mut score_min = f64::INFINITY;
            let mut score_max = f64::NEG_INFINITY;
            let mut score_out_of_range_ids = Vec::new();
            let mut norm_state_labels: HashMap<String, BTreeMap<String, Vec<String>>> =
                HashMap::new();

            for s_items in splits.values() {
                for item in s_items {
                    let Some(tv) = resolve_ground_truth_for_question(
                        item.ground_truth.as_ref(),
                        qid,
                        q,
                        questions.len(),
                    ) else {
                        continue;
                    };
                    labeled_total += 1;

                    let canonical_repr = match q.qtype {
                        QuestionType::Choice => match tv {
                            serde_json::Value::String(s) => {
                                let lower = s.trim().to_lowercase();
                                if !valid_lower.contains(&lower) {
                                    if oov_samples.len() < 5 {
                                        oov_samples.push(format!("{}:'{}'", item.id, s));
                                    }
                                    None
                                } else {
                                    Some(lower)
                                }
                            }
                            serde_json::Value::Array(arr) => {
                                if !config.multi_label && malformed_samples.len() < 5 {
                                    malformed_samples
                                        .push(format!("{}:array_without_multi_label", item.id));
                                }
                                let mut elems = Vec::new();
                                for el in arr {
                                    if let Some(s) = el.as_str() {
                                        let lower = s.trim().to_lowercase();
                                        if !valid_lower.contains(&lower) {
                                            if oov_samples.len() < 5 {
                                                oov_samples.push(format!("{}:'{}'", item.id, s));
                                            }
                                        } else {
                                            elems.push(lower);
                                        }
                                    } else if malformed_samples.len() < 5 {
                                        malformed_samples.push(item.id.clone());
                                    }
                                }
                                elems.sort();
                                elems.dedup();
                                (!elems.is_empty()).then(|| elems.join("|"))
                            }
                            _ => {
                                if malformed_samples.len() < 5 {
                                    malformed_samples.push(item.id.clone());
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
                                score_min = score_min.min(v);
                                score_max = score_max.max(v);
                                if (v < -1e-9
                                    || v > (num_score_levels.saturating_sub(1) as f64) + 1e-9)
                                    && score_out_of_range_ids.len() < 5
                                {
                                    score_out_of_range_ids.push(format!("{}:{v}", item.id));
                                }
                                Some(format!("{}", v.round() as i64))
                            } else {
                                if malformed_samples.len() < 5 {
                                    malformed_samples.push(item.id.clone());
                                }
                                None
                            }
                        }
                        QuestionType::Noul => {
                            if let Some(bv) = parse_noul_ground_truth(tv) {
                                Some(bv.to_string())
                            } else {
                                if malformed_samples.len() < 5 {
                                    malformed_samples.push(item.id.clone());
                                }
                                None
                            }
                        }
                    };

                    if let Some(c_lbl) = canonical_repr {
                        let norm_st = normalize_state_for_leakage(&item.state_text());
                        if !norm_st.is_empty() {
                            norm_state_labels
                                .entry(norm_st)
                                .or_default()
                                .entry(c_lbl)
                                .or_default()
                                .push(item.id.clone());
                        }
                    }
                }
            }

            if labeled_total == 0 {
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
            } else if !config.allow_partial_gt && labeled_total < all_items_total {
                findings.push(PreflightFinding {
                    stage: "schema_bijection".into(),
                    code: "PARTIAL_GROUND_TRUTH".into(),
                    severity: CheckSeverity::Warn,
                    message: format!(
                        "Question '{qid}' is labeled on {labeled_total}/{all_items_total} items ({:.1}%)",
                        (labeled_total as f64 / all_items_total.max(1) as f64) * 100.0
                    ),
                    remediation: Some("Pass `--allow-partial-gt` if unlabeled rows are expected".into()),
                    sample_ids: vec![],
                });
            }

            if !oov_samples.is_empty() {
                findings.push(PreflightFinding {
                    stage: "schema_bijection".into(),
                    code: "OOV_CHOICE_LABEL".into(),
                    severity: CheckSeverity::Fail,
                    message: format!(
                        "Question '{qid}' has ground-truth labels absent from schema options {:?}",
                        valid_choices
                    ),
                    remediation: Some("Use `--value-map` or update schema criteria keys".into()),
                    sample_ids: oov_samples,
                });
            }
            if !malformed_samples.is_empty() {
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
                    sample_ids: malformed_samples,
                });
            }
            if !score_out_of_range_ids.is_empty() {
                let is_one_indexed = (score_min - 1.0).abs() < 1e-9
                    && (score_max - num_score_levels as f64).abs() < 1e-9;
                let (code, hint) = if is_one_indexed {
                    (
                        "SCORE_ONE_INDEXED",
                        format!(
                            "Scores span 1..={num_score_levels} for a {num_score_levels}-level rubric (expected 0..={}). Re-import with `--score-offset -1`.",
                            num_score_levels.saturating_sub(1)
                        ),
                    )
                } else {
                    (
                        "SCORE_OUT_OF_RANGE",
                        format!(
                            "Ensure score targets fall within 0..={}",
                            num_score_levels.saturating_sub(1)
                        ),
                    )
                };
                findings.push(PreflightFinding {
                    stage: "schema_bijection".into(),
                    code: code.into(),
                    severity: CheckSeverity::Fail,
                    message: format!(
                        "Score question '{qid}' has targets outside [0, {}] (observed min={score_min}, max={score_max})",
                        num_score_levels.saturating_sub(1)
                    ),
                    remediation: Some(hint),
                    sample_ids: score_out_of_range_ids,
                });
            }

            // Conflicting duplicate labels & Empirical Bayes Ceiling
            let mut max_consistent = 0usize;
            let mut total_grouped = 0usize;
            let mut conflict_ids = Vec::new();
            for by_lbl in norm_state_labels.values() {
                let sum_here: usize = by_lbl.values().map(Vec::len).sum();
                let best_here: usize = by_lbl.values().map(Vec::len).max().unwrap_or(0);
                total_grouped += sum_here;
                max_consistent += best_here;
                if by_lbl.len() > 1 && conflict_ids.len() < 6 {
                    for ids in by_lbl.values() {
                        if let Some(first) = ids.first() {
                            conflict_ids.push(first.clone());
                        }
                    }
                }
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
                    remediation: Some("Audit contradictory annotations on identical text inputs".into()),
                    sample_ids: conflict_ids,
                });
            }

            // Dead schema options & unseen eval classes + imbalance metrics
            let q_sup = support_map.get(qid).cloned().unwrap_or_default();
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
                    remediation: Some("Re-partition with `lemmata dataset split` (train-first floor)".into()),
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

            // ----------------------------------------------------------------
            // Stage 3 (per-question part): Support Floors & Imbalance Warnings
            // ----------------------------------------------------------------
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
                        remediation: Some("Add examples or merge ultra-rare label into `other`".into()),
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
                    remediation: Some("Enable class-weighted loss during fine-tuning and gate on Macro-F1".into()),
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
                    question_id: qid.clone(),
                    question_type: match q.qtype {
                        QuestionType::Choice => "choice",
                        QuestionType::Score => "score",
                        QuestionType::Noul => "noul",
                    }
                    .to_string(),
                    labeled_count: labeled_total,
                    imbalance_ratio: (imbalance_ratio * 100.0).round() / 100.0,
                    normalized_entropy: (normalized_entropy * 10000.0).round() / 10000.0,
                    empirical_bayes_ceiling: (empirical_bayes_ceiling * 10000.0).round() / 10000.0,
                    per_split_class_support: q_sup,
                },
            );
        }

        // Calibration split exact downstream engine minimums (`calibrate`, `conformal`, `defer`)
        if let Some(cal_items) = splits.get("cal") {
            let n_cal = cal_items.len();
            let min_conformal = min_calibration_items(config.alpha.clamp(1e-4, 0.5));
            if n_cal < min_conformal {
                findings.push(PreflightFinding {
                    stage: "support_and_imbalance".into(),
                    code: "CAL_CONFORMAL_TRIVIAL_FLOOR".into(),
                    severity: CheckSeverity::Fail,
                    message: format!(
                        "Calibration split has {n_cal} items, below conformal floor {min_conformal} for alpha={:.3} (quantile q_hat degenerates to 1.0)",
                        config.alpha
                    ),
                    remediation: Some("Increase `cal` split ratio or use 3-way `--no-cal`".into()),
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
                (1.0 - config.defer_confidence.clamp(0.01, 0.9999)) / RISK_GRID.len() as f64;
            let min_defer =
                (alpha_bonf.ln() / config.target_accuracy.clamp(0.01, 0.9999).ln()).ceil() as usize;
            if n_cal < min_defer {
                findings.push(PreflightFinding {
                    stage: "support_and_imbalance".into(),
                    code: "CAL_DEFER_UNCERTIFIABLE".into(),
                    severity: CheckSeverity::Warn,
                    message: format!(
                        "Calibration split ({n_cal} items) is below `lemmata defer fit` certification floor ({min_defer} items at {:.0}% target acc / {:.0}% confidence)",
                        config.target_accuracy * 100.0,
                        config.defer_confidence * 100.0
                    ),
                    remediation: Some(
                        "Allocate >= 120 items to `cal` if certifying System 1 -> System 2 deferral thresholds".into(),
                    ),
                    sample_ids: vec![],
                });
            }

            let dummy_cls = crate::engine::LayaClassifier::with_checkpoint(config.checkpoint);
            let mut bucket_counts: BTreeMap<String, usize> = BTreeMap::new();
            for item in cal_items {
                for (qid, q) in questions {
                    if resolve_ground_truth_for_question(
                        item.ground_truth.as_ref(),
                        qid,
                        q,
                        questions.len(),
                    )
                    .is_some()
                    {
                        let bkey = dummy_cls
                            .get_temperature_bucket(q.qtype, q.render_options().len().max(2));
                        *bucket_counts.entry(bkey).or_insert(0) += 1;
                    }
                }
            }
            for (bkey, bcnt) in bucket_counts {
                if bcnt < DEFAULT_MIN_BUCKET_SAMPLES {
                    findings.push(PreflightFinding {
                        stage: "support_and_imbalance".into(),
                        code: "CAL_BUCKET_UNDER_30".into(),
                        severity: CheckSeverity::Warn,
                        message: format!(
                            "Calibration bucket '{bkey}' has {bcnt} labeled decisions (< {DEFAULT_MIN_BUCKET_SAMPLES} minimum for temperature fitting)"
                        ),
                        remediation: Some("Bucket will retain prior temperature during `lemmata calibrate`".into()),
                        sample_ids: vec![],
                    });
                }
            }
        }

        // --------------------------------------------------------------------
        // Stage 2: Structured State -> Target Mutual Information Leakage Audit
        // --------------------------------------------------------------------
        audit_structured_state_leakage(splits, questions, &mut findings);

        // --------------------------------------------------------------------
        // Stage 4: Checkpoint Tokenizer, Head Budget & Truncation Collision Audit
        // --------------------------------------------------------------------
        let tokenizer_stats =
            audit_tokenizer_and_truncation(config, splits, questions, &mut findings)?;

        // --------------------------------------------------------------------
        // Stage 5: Cross-Split Contamination & Manifest Integrity Audit
        // --------------------------------------------------------------------
        if let (Some(man), Some(dir)) = (manifest, split_dir) {
            for meta in man.splits.values() {
                let p = dir.join(&meta.file);
                if p.exists()
                    && let Ok(actual_sha) = file_sha256_hex(&p)
                    && actual_sha != meta.sha256
                {
                    findings.push(PreflightFinding {
                        stage: "cross_split_leakage".into(),
                        code: "MANIFEST_DIGEST_MISMATCH".into(),
                        severity: CheckSeverity::Fail,
                        message: format!(
                            "Split file '{}' SHA-256 differs from dataset_manifest.json (expected {}..., got {}...)",
                            meta.file,
                            short_digest(&meta.sha256, 12),
                            short_digest(&actual_sha, 12)
                        ),
                        remediation: Some("Re-run `lemmata dataset split` instead of editing split files in place".into()),
                        sample_ids: vec![],
                    });
                }
            }
        }

        if let Some(cuts) = manifest.and_then(|m| m.time_cuts.as_ref()) {
            audit_time_cuts(cuts, splits, &mut findings);
        }

        if splits.len() > 1 {
            audit_cross_split_leakage(splits, config.dedup_sim, &mut findings);
        }

        let fail_count = findings
            .iter()
            .filter(|f| f.severity == CheckSeverity::Fail)
            .count();
        let warn_count = findings
            .iter()
            .filter(|f| f.severity == CheckSeverity::Warn)
            .count();
        let ready = fail_count == 0 && (!config.strict || warn_count == 0);

        Ok(DatasetVerifyReport {
            ready,
            strict: config.strict,
            fail_count,
            warn_count,
            split_item_counts,
            questions: q_stats_map,
            tokenizer: tokenizer_stats,
            findings,
        })
    }

    pub fn format_table(report: &DatasetVerifyReport) -> String {
        let badge = if report.ready {
            "✅ READY"
        } else {
            "❌ FAILED PREFLIGHT"
        };
        let mut out = format!(
            "\n🛡️  Lemmata Dataset Preflight Verification — {badge} (Fails: {}, Warnings: {})\n",
            report.fail_count, report.warn_count
        );

        let mut q_table = Table::new();
        q_table
            .load_style(comfy_table::presets::UTF8_FULL)
            .set_content_arrangement(ContentArrangement::Dynamic)
            .set_header(vec![
                Cell::new("Question").fg(Color::Cyan),
                Cell::new("Type").fg(Color::White),
                Cell::new("Labeled").fg(Color::Green),
                Cell::new("Imbalance (IR)").fg(Color::Yellow),
                Cell::new("Entropy H~").fg(Color::White),
                Cell::new("Bayes Ceiling").fg(Color::Magenta),
                Cell::new("State Room").fg(Color::Blue),
            ]);
        for (qid, qs) in &report.questions {
            let room = report
                .tokenizer
                .per_question_state_room
                .get(qid)
                .copied()
                .unwrap_or(report.tokenizer.min_state_room);
            q_table.add_row(vec![
                qid.clone(),
                qs.question_type.clone(),
                qs.labeled_count.to_string(),
                format!("{:.1}:1", qs.imbalance_ratio),
                format!("{:.3}", qs.normalized_entropy),
                format!("{:.2}%", qs.empirical_bayes_ceiling * 100.0),
                format!("{room} tok"),
            ]);
        }
        out.push_str(&q_table.to_string());
        out.push('\n');

        let t = &report.tokenizer;
        out.push_str(&format!(
            "\n📏 Tokenizer Audit ({} via `{}`): max_len={}, head_budget={}, min_state_room={}\n   State tokens p50={} | p90={} | p95={} | p99={} | max={} | truncated={} ({:.1}%) | collisions={}\n",
            t.checkpoint,
            t.tokenizer_mode,
            t.max_len,
            t.head_max_len,
            t.min_state_room,
            t.state_tokens_p50,
            t.state_tokens_p90,
            t.state_tokens_p95,
            t.state_tokens_p99,
            t.state_tokens_max,
            t.truncated_items,
            t.truncated_pct,
            t.truncation_label_collisions
        ));

        if report.findings.is_empty() {
            out.push_str("\n✨ All 5 preflight stages passed with zero warnings.\n");
        } else {
            let mut f_table = Table::new();
            f_table
                .load_style(comfy_table::presets::UTF8_FULL)
                .set_content_arrangement(ContentArrangement::Dynamic)
                .set_header(vec![
                    Cell::new("Severity").fg(Color::Cyan),
                    Cell::new("Stage / Code").fg(Color::White),
                    Cell::new("Finding & Remediation").fg(Color::Yellow),
                ]);
            for f in &report.findings {
                let sev_cell = match f.severity {
                    CheckSeverity::Fail => Cell::new("FAIL").fg(Color::Red),
                    CheckSeverity::Warn => Cell::new("WARN").fg(Color::Yellow),
                    CheckSeverity::Pass => Cell::new("PASS").fg(Color::Green),
                };
                let mut detail = clean(&f.message);
                if !f.sample_ids.is_empty() {
                    let ids = clean(&f.sample_ids.join(", "));
                    detail.push_str(&format!(" [samples: {ids}]"));
                }
                if let Some(rem) = &f.remediation {
                    detail.push_str(&format!("\n→ Fix: {rem}"));
                }
                f_table.add_row(vec![
                    sev_cell,
                    Cell::new(format!("{}\n{}", f.stage, f.code)),
                    Cell::new(detail),
                ]);
            }
            out.push('\n');
            out.push_str(&f_table.to_string());
            out.push('\n');
        }
        out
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

fn audit_structured_state_leakage(
    splits: &BTreeMap<String, Vec<DataItem>>,
    questions: &BTreeMap<String, Question>,
    findings: &mut Vec<PreflightFinding>,
) {
    let all_items: Vec<&DataItem> = splits.values().flat_map(|v| v.iter()).collect();
    let mut suspect_key_hits: BTreeSet<String> = BTreeSet::new();
    let mut label_like_keys: BTreeSet<String> = BTreeSet::new();
    let mut field_values: BTreeMap<String, Vec<(usize, String)>> = BTreeMap::new();

    for (idx, item) in all_items.iter().enumerate() {
        let Some(obj) = item.state.as_object() else {
            continue;
        };
        for (k, v) in obj {
            match classify_column(k, Some(questions)) {
                Column::Input if find_question(k, Some(questions)).is_none() => {}
                Column::Input | Column::LabelField | Column::LabelOf(_) => {
                    suspect_key_hits.insert(k.clone());
                }
                Column::MaybeLabelOf(_) => {
                    label_like_keys.insert(k.clone());
                }
            }
            if let Some(s) = value_to_id_string(v) {
                field_values.entry(k.clone()).or_default().push((idx, s));
            }
        }
    }

    let states = all_items.iter().filter_map(|item| item.state.as_object());
    let config = ImportConfig::reading(Some(questions));
    let nodes = columns_of_nodes(states, &config, &BTreeMap::new()).into_iter();
    let labels = nodes.filter(|(_, (_, labels))| *labels == Some(true));
    suspect_key_hits.extend(labels.map(|(k, _)| k));

    if !suspect_key_hits.is_empty() {
        findings.push(PreflightFinding {
            stage: "feature_leakage".into(),
            code: "TARGET_KEY_IN_STATE".into(),
            severity: CheckSeverity::Fail,
            message: format!(
                "Model-visible `state` contains target-named keys: {:?}",
                suspect_key_hits
            ),
            remediation: Some(
                "Re-import with explicit `--text-col` / `--state-cols` or `--label-map` so labels do not leak into `state`".into(),
            ),
            sample_ids: vec![],
        });
    }

    if !label_like_keys.is_empty() {
        findings.push(PreflightFinding {
            stage: "feature_leakage".into(),
            code: "LABEL_LIKE_KEY_IN_STATE".into(),
            severity: CheckSeverity::Warn,
            message: format!(
                "Model-visible `state` contains keys that may be labels of an unknown question: {label_like_keys:?}"
            ),
            remediation: Some(
                "Nothing to do if they are inputs. If one is a label, re-import with `--label-map <question>=<column>`".into(),
            ),
            sample_ids: vec![],
        });
    }

    // NMI check for categorical/discrete structured state fields against each question's ground truth
    for (field_name, indexed_vals) in &field_values {
        if indexed_vals.len() < 10 {
            continue;
        }
        for (qid, q) in questions {
            let mut pairs: Vec<(&str, String)> = Vec::new();
            let mut exact_label_matches = 0usize;
            for (item_idx, fval) in indexed_vals {
                let item = all_items[*item_idx];
                if let Some(tv) = resolve_ground_truth_for_question(
                    item.ground_truth.as_ref(),
                    qid,
                    q,
                    questions.len(),
                ) && let Some(lbl) = extract_canonical_labels_from_value(tv, Some(q))
                    .into_iter()
                    .next()
                {
                    if fval.trim().eq_ignore_ascii_case(&lbl) {
                        exact_label_matches += 1;
                    }
                    pairs.push((fval.as_str(), lbl));
                }
            }
            if pairs.len() < 10 {
                continue;
            }
            let n = pairs.len();
            let unique_x: HashSet<&str> = pairs.iter().map(|(x, _)| *x).collect();
            let unique_y: HashSet<&str> = pairs.iter().map(|(_, y)| y.as_str()).collect();
            if unique_x.len() < 2 || unique_y.len() < 2 {
                continue;
            }
            let exact_match_rate = exact_label_matches as f64 / n as f64;
            // Skip high-cardinality unique ID/free-text fields unless they literally match label strings
            if unique_x.len() > (unique_y.len() * 3).max(n / 2) && exact_match_rate < 0.80 {
                continue;
            }
            let nmi = normalized_mutual_information(&pairs);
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
    }
}

fn normalized_mutual_information(pairs: &[(&str, String)]) -> f64 {
    let n = pairs.len() as f64;
    let mut cx: BTreeMap<&str, usize> = BTreeMap::new();
    let mut cy: BTreeMap<&str, usize> = BTreeMap::new();
    let mut cxy: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    for (x, y) in pairs {
        *cx.entry(*x).or_insert(0) += 1;
        *cy.entry(y.as_str()).or_insert(0) += 1;
        *cxy.entry((*x, y.as_str())).or_insert(0) += 1;
    }
    let hx: f64 = -cx
        .values()
        .map(|&c| {
            let p = c as f64 / n;
            p * p.ln()
        })
        .sum::<f64>();
    let hy: f64 = -cy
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
    for (&(x, y), &joint_c) in &cxy {
        let pxy = joint_c as f64 / n;
        let px = cx[x] as f64 / n;
        let py = cy[y] as f64 / n;
        mi += pxy * (pxy / (px * py)).ln();
    }
    ((2.0 * mi) / (hx + hy)).clamp(0.0, 1.0)
}

fn audit_tokenizer_and_truncation(
    config: &DatasetVerifyConfig,
    splits: &BTreeMap<String, Vec<DataItem>>,
    questions: &BTreeMap<String, Question>,
    findings: &mut Vec<PreflightFinding>,
) -> Result<TokenizerAuditStats> {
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

    let count_tokens = |text: &str| -> Result<Vec<u32>> {
        if let Some(tok) = &tokenizer {
            Ok(tok
                .encode(text, false)
                .map_err(|e| anyhow!(e))?
                .get_ids()
                .to_vec())
        } else {
            // Deterministic pseudo-token sequence matching `estimate_tokens` length for collision checks
            let mut ids = Vec::new();
            for word in text.split_whitespace() {
                let h = fnv1a64(word.as_bytes()) as u32;
                ids.push(h);
                if word.len() > 6 {
                    ids.push(h.wrapping_add(1));
                }
            }
            for ch in text.chars() {
                if ch as u32 > 0x024F && !ch.is_whitespace() {
                    ids.push(ch as u32);
                }
            }
            if ids.is_empty() && !text.trim().is_empty() {
                ids.push(fnv1a64(text.as_bytes()) as u32);
            }
            Ok(ids)
        }
    };

    let is_laya = Checkpoint::laya_checkpoints().contains(&ckpt) || ckpt == Checkpoint::AutoRoute;
    let mut per_question_prefix_tokens = BTreeMap::new();
    let mut per_question_state_room = BTreeMap::new();

    for (qid, q) in questions {
        let options = q.render_options();
        let qname = match q.qtype {
            QuestionType::Choice => "choice",
            QuestionType::Score => "score",
            QuestionType::Noul => "noul",
        };
        if is_laya {
            let head_ids = count_tokens(&format!("{qname} question: {}", q.instructions))?;
            let mut opt_lens = Vec::with_capacity(options.len());
            let mut clipped_opts = Vec::new();
            for opt in &options {
                let raw_len = if tokenizer.is_some() {
                    count_tokens(&format!(" {opt}"))?.len()
                } else {
                    estimate_tokens(opt)
                };
                if raw_len > MAX_LAYA_OPTION_TOKENS {
                    clipped_opts.push(opt.split(':').next().unwrap_or(opt).trim().to_string());
                }
                opt_lens.push(1 + raw_len.min(MAX_LAYA_OPTION_TOKENS));
            }
            if !clipped_opts.is_empty() {
                findings.push(PreflightFinding {
                    stage: "tokenizer_and_truncation".into(),
                    code: "OPTION_EXCEEDS_48_TOKENS".into(),
                    severity: CheckSeverity::Warn,
                    message: format!(
                        "Question '{qid}' has options exceeding Laya's 48-token per-option cap: {:?}",
                        clipped_opts
                    ),
                    remediation: Some("Run `lemmata schema optimize` to compact verbose option criteria".into()),
                    sample_ids: vec![],
                });
            }
            let total_opt_tokens: usize = opt_lens.iter().sum();
            if total_opt_tokens + 16 > head_max_len {
                findings.push(PreflightFinding {
                    stage: "tokenizer_and_truncation".into(),
                    code: "HEAD_BUDGET_TOURNAMENT_FALLBACK".into(),
                    severity: CheckSeverity::Warn,
                    message: format!(
                        "Question '{qid}' options ({total_opt_tokens} tokens + 16 header > {head_max_len} budget) trigger multi-round tournament scoring"
                    ),
                    remediation: Some(
                        "Run `lemmata schema optimize` or switch to an NLI checkpoint for >20 options".into(),
                    ),
                    sample_ids: vec![],
                });
            }
            let avail_for_head = head_max_len.saturating_sub(total_opt_tokens).max(8);
            let head_len = head_ids.len().min(avail_for_head);
            // `[CLS]` + head + `[SEP]` + options + `[SEP]`
            let prefix_len = 1 + head_len + 1 + total_opt_tokens + 1;
            let state_room = max_len.saturating_sub(prefix_len + 1);
            per_question_prefix_tokens.insert(qid.clone(), prefix_len);
            per_question_state_room.insert(qid.clone(), state_room);
        } else {
            // NLI / MLM: `[CLS] premise [SEP] hypothesis [SEP]`
            let max_hyp = options
                .iter()
                .map(|o| count_tokens(o).map(|v| v.len()).unwrap_or(12))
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

    let all_items: Vec<&DataItem> = splits.values().flat_map(|v| v.iter()).collect();
    let mut lengths = Vec::with_capacity(all_items.len());
    let mut truncated_items = 0usize;
    let mut truncated_sample_ids = Vec::new();

    // Map `visible_window_digest -> (full_state_norm_set, canonical_gt_map, sample_id)`
    let mut visible_buckets: HashMap<String, Vec<(String, String, String)>> = HashMap::new();

    for item in &all_items {
        let state_str = item.state_text();
        let ids = count_tokens(&state_str)?;
        let len = if tokenizer.is_some() {
            ids.len()
        } else {
            estimate_tokens(&state_str).max(ids.len())
        };
        lengths.push(len);

        if len > min_state_room {
            truncated_items += 1;
            if truncated_sample_ids.len() < 5 {
                truncated_sample_ids.push(format!("{}({len}t)", item.id));
            }
        }

        let windows =
            crate::model::native::state_windows(&ids, min_state_room, config.chunk_strategy);
        let mut vis_hasher = Sha256::new();
        for w in &windows {
            for &tok in w {
                vis_hasher.update(tok.to_le_bytes());
            }
            vis_hasher.update([0xff, 0x00, 0xff, 0x00]);
        }
        let vis_digest = to_hex(&vis_hasher.finalize());
        let full_norm = normalize_state_for_leakage(&state_str);
        let gt_canon = serde_json::to_string(&item.ground_truth).unwrap_or_default();
        visible_buckets
            .entry(vis_digest)
            .or_default()
            .push((full_norm, gt_canon, item.id.clone()));
    }

    let mut truncation_label_collisions = 0usize;
    let mut collision_ids = Vec::new();
    for group in visible_buckets.values() {
        if group.len() < 2 {
            continue;
        }
        let distinct_full: HashSet<&str> = group.iter().map(|(f, _, _)| f.as_str()).collect();
        let distinct_gt: HashSet<&str> = group.iter().map(|(_, g, _)| g.as_str()).collect();
        // Collision specifically induced by truncation/chunking: full texts differed, yet visible
        // truncated windows are identical and carry opposing labels!
        if distinct_full.len() > 1 && distinct_gt.len() > 1 {
            truncation_label_collisions += 1;
            if collision_ids.len() < 6 {
                for (_, _, id) in group.iter().take(2) {
                    collision_ids.push(id.clone());
                }
            }
        }
    }

    lengths.sort_unstable();
    let pct_idx = |p: f64| -> usize {
        if lengths.is_empty() {
            return 0;
        }
        let idx = ((lengths.len() - 1) as f64 * p).round() as usize;
        lengths[idx.min(lengths.len() - 1)]
    };

    let truncated_pct = if all_items.is_empty() {
        0.0
    } else {
        (truncated_items as f64 / all_items.len() as f64) * 100.0
    };

    if truncated_items > 0 && config.chunk_strategy == ChunkStrategy::TruncatePrefix {
        findings.push(PreflightFinding {
            stage: "tokenizer_and_truncation".into(),
            code: "STATE_TRUNCATION_DETECTED".into(),
            severity: CheckSeverity::Warn,
            message: format!(
                "{truncated_items}/{} items ({truncated_pct:.1}%) exceed checkpoint state_room ({min_state_room} tokens after prefix, max_len={max_len}) under `truncate-prefix`",
                all_items.len()
            ),
            remediation: Some(
                "Use `--chunk-strategy head-tail` or `sliding-window` so tail incidents are not clipped".into(),
            ),
            sample_ids: truncated_sample_ids,
        });
    }

    if truncation_label_collisions > 0 {
        findings.push(PreflightFinding {
            stage: "tokenizer_and_truncation".into(),
            code: "TRUNCATION_LABEL_COLLISION".into(),
            severity: CheckSeverity::Fail,
            message: format!(
                "{truncation_label_collisions} group(s) of distinct inputs collapse to identical visible tokens within {min_state_room} state_room while carrying opposing ground-truth labels"
            ),
            remediation: Some(
                "Switch to `--chunk-strategy head-tail` / `sliding-window` or a longer-context checkpoint (`multilingual` / `typed-decisions` / `neobert`)".into(),
            ),
            sample_ids: collision_ids,
        });
    }

    Ok(TokenizerAuditStats {
        checkpoint: ckpt.repo_id().to_string(),
        tokenizer_mode,
        max_len,
        head_max_len,
        per_question_prefix_tokens,
        per_question_state_room,
        min_state_room,
        state_tokens_p50: pct_idx(0.50),
        state_tokens_p90: pct_idx(0.90),
        state_tokens_p95: pct_idx(0.95),
        state_tokens_p99: pct_idx(0.99),
        state_tokens_max: lengths.last().copied().unwrap_or(0),
        truncated_items,
        truncated_pct: (truncated_pct * 100.0).round() / 100.0,
        truncation_label_collisions,
    })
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

fn audit_cross_split_leakage(
    splits: &BTreeMap<String, Vec<DataItem>>,
    dedup_sim: f64,
    findings: &mut Vec<PreflightFinding>,
) {
    let split_names: Vec<&String> = splits.keys().collect();
    let mut id_leaks = Vec::new();
    let mut exact_leaks = Vec::new();
    let mut norm_leaks = Vec::new();

    // Map hashes to `(first_split, first_item_id)`
    let mut seen_ids: HashMap<&str, (&str, &str)> = HashMap::new();
    let mut seen_exact: HashMap<String, (&str, &str)> = HashMap::new();
    let mut seen_norm: HashMap<String, (&str, &str)> = HashMap::new();

    for s_name in &split_names {
        for item in &splits[*s_name] {
            if let Some(&(prev_s, _)) = seen_ids.get(item.id.as_str()) {
                if prev_s != s_name.as_str() && id_leaks.len() < 5 {
                    id_leaks.push(format!("{}({prev_s}<->{s_name})", item.id));
                }
            } else {
                seen_ids.insert(item.id.as_str(), (s_name.as_str(), item.id.as_str()));
            }

            let raw = item.state_text();
            let ex_h = sha256_hex(raw.as_bytes());
            if let Some(&(prev_s, prev_id)) = seen_exact.get(&ex_h) {
                if prev_s != s_name.as_str() && exact_leaks.len() < 5 {
                    exact_leaks.push(format!("{prev_s}:{prev_id}<->{s_name}:{}", item.id));
                }
            } else {
                seen_exact.insert(ex_h, (s_name.as_str(), item.id.as_str()));
            }

            let tmpl = normalize_template_for_grouping(&raw);
            if !tmpl.is_empty() {
                let tm_h = sha256_hex(tmpl.as_bytes());
                if let Some(&(prev_s, prev_id)) = seen_norm.get(&tm_h) {
                    if prev_s != s_name.as_str() && norm_leaks.len() < 5 {
                        norm_leaks.push(format!("{prev_s}:{prev_id}<->{s_name}:{}", item.id));
                    }
                } else {
                    seen_norm.insert(tm_h, (s_name.as_str(), item.id.as_str()));
                }
            }
        }
    }

    if !id_leaks.is_empty() {
        findings.push(PreflightFinding {
            stage: "cross_split_leakage".into(),
            code: "CROSS_SPLIT_ID_OVERLAP".into(),
            severity: CheckSeverity::Fail,
            message: "Identical item IDs appear in multiple splits".into(),
            remediation: Some("Re-partition dataset using `lemmata dataset split`".into()),
            sample_ids: id_leaks,
        });
    }
    if !exact_leaks.is_empty() {
        findings.push(PreflightFinding {
            stage: "cross_split_leakage".into(),
            code: "CROSS_SPLIT_EXACT_LEAKAGE".into(),
            severity: CheckSeverity::Fail,
            message: "Exact duplicate state texts straddle multiple splits".into(),
            remediation: Some(
                "Re-run `lemmata dataset split` so duplicate clusters stay in one split".into(),
            ),
            sample_ids: exact_leaks,
        });
    }
    if !norm_leaks.is_empty() {
        findings.push(PreflightFinding {
            stage: "cross_split_leakage".into(),
            code: "CROSS_SPLIT_NORMALIZED_LEAKAGE".into(),
            severity: CheckSeverity::Fail,
            message: "Normalized template duplicates (differing only in numbers/emails/URLs/casing) straddle splits".into(),
            remediation: Some("Re-run `lemmata dataset split` to group template variants together".into()),
            sample_ids: norm_leaks,
        });
    }

    if dedup_sim > 0.0 && dedup_sim <= 1.0 {
        let mh = MinHashIndex::new(42);
        let mut all_sigs: Vec<(&str, &str, [u64; MINHASH_NUM_PERM])> = Vec::new();
        for s_name in &split_names {
            for item in &splits[*s_name] {
                if let Some(sig) = mh.signature(&normalize_state_for_leakage(&item.state_text())) {
                    all_sigs.push((s_name.as_str(), item.id.as_str(), sig));
                }
            }
        }
        let mut buckets: BTreeMap<(usize, u64), Vec<usize>> = BTreeMap::new();
        for (idx, (_, _, sig)) in all_sigs.iter().enumerate() {
            for b in 0..LSH_BANDS {
                buckets
                    .entry((b, MinHashIndex::band_hash(sig, b)))
                    .or_default()
                    .push(idx);
            }
        }
        let mut seen_pair = HashSet::new();
        let mut near_leaks = Vec::new();
        for members in buckets.values() {
            if members.len() < 2 {
                continue;
            }
            for (pos, &i) in members.iter().enumerate() {
                let window_end = (pos + 64).min(members.len());
                for &j in &members[pos + 1..window_end] {
                    let (sa, ida, ref siga) = all_sigs[i];
                    let (sb, idb, ref sigb) = all_sigs[j];
                    if sa == sb {
                        continue;
                    }
                    let pair_key = if i < j { (i, j) } else { (j, i) };
                    if !seen_pair.insert(pair_key) {
                        continue;
                    }
                    let sim = MinHashIndex::jaccard_estimate(siga, sigb);
                    if sim >= dedup_sim && near_leaks.len() < 5 {
                        near_leaks.push(format!("{sa}:{ida}<->{sb}:{idb}(J={sim:.2})"));
                    }
                }
            }
        }
        if !near_leaks.is_empty() {
            findings.push(PreflightFinding {
                stage: "cross_split_leakage".into(),
                code: "CROSS_SPLIT_NEAR_DUPLICATE_LEAKAGE".into(),
                severity: CheckSeverity::Fail,
                message: format!(
                    "Near-duplicate texts (MinHash Jaccard >= {dedup_sim:.2}) straddle splits"
                ),
                remediation: Some(format!(
                    "Re-run `lemmata dataset split --dedup-sim {dedup_sim:.2}`"
                )),
                sample_ids: near_leaks,
            });
        }
    }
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
}
