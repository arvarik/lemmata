//! `lemmata dataset doctor`: finds what is wrong with a labelled data set, and repairs what has
//! one safe answer.
//!
//! The input file is never changed. `--fix` writes a new file, and `doctor_report.json` records
//! each repair with its row, its rule, and the value before and after. What needs a judgement
//! (one text with two labels, a label that no option is close to) is reported, not guessed.

mod drift;
pub mod html;
mod label_errors;
mod trajectory;

pub use drift::{DriftMeasure, DriftReport};
pub use label_errors::{LabelErrorReport, QuestionLabelErrors, SuspectedLabel};
pub use trajectory::TrajectoryAudit;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use rayon::prelude::*;
use serde::Serialize;
use serde_json::{Map, Value, json};
use unicode_normalization::{UnicodeNormalization, char::is_combining_mark, is_nfc};

use super::dataset::{
    CheckSeverity, DatasetVerifier, DatasetVerifyConfig, DisjointSet, HashingWriter, ImportConfig,
    LSH_BANDS, Loader, MAX_BUFFERED_ARCHIVE_BYTES, MinHashIndex, RawFile, STREAM_BATCH_BYTES,
    STREAM_BATCH_ROWS, StagingFile, VerifyStream, bytes_progress, compute_leakage_clusters,
    file_sha256_hex, merkle_hex_from_digests, normalize_state_for_leakage,
    normalize_template_from_normalized, open_data_stream, open_data_stream_with_limit,
    read_parquet_rows, read_text_rows, run_lsh_union, sha256_128, sha256_bytes, unpacked,
    write_file_atomic_or_direct,
};
use super::hierarchical::{is_path_label, is_taxonomy, label_names, label_nodes, node_columns};
use super::metrics::{fnv1a64, parse_time_ms};
use super::primitives::offsets::{Cleaned, counts_bytes};
use super::probe::choice_labels;
use crate::datasource::DataItem;
use crate::datasource::trajectory::prepare_file_items;
use crate::model::native::{self, NativeModel};
use crate::model::{
    Checkpoint, ChunkStrategy, ModelSpec, Question, QuestionType, estimate_tokens,
    render_nli_hypothesis,
};
use crate::ui::clean;

/// Format of `doctor_report.json`.
pub const REPORT_KIND: &str = "lemmata-doctor-report-v1";
pub const REPORT_FILE: &str = "doctor_report.json";
/// Rows whose text has several labels, for a person to decide.
pub const CONFLICTS_FILE: &str = "conflicts.jsonl";
/// Rows whose label a cross-validated probe contradicts, most suspect first.
pub const SUSPECTS_FILE: &str = "suspected_mislabels.jsonl";

type Questions = BTreeMap<String, Question>;
/// Where `--interactive` reads the answers and prints the questions.
type Terminal<'a> = (&'a mut dyn BufRead, &'a mut dyn Write);

/// What to do with rows that have the same text and different labels.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConflictPolicy {
    /// Give every row the most frequent label. A tie goes to conflicts.jsonl
    Majority,
    /// Drop the rows
    Drop,
    /// Give every row the label of the newest row: by `--time-col`, else the last in the file
    Newest,
}

/// What `dataset doctor` does. Each field has the name of its CLI flag.
#[derive(Debug, Clone)]
pub struct DoctorOptions {
    pub file: PathBuf,
    /// The columns of a raw file, as for `dataset import`.
    pub id_col: Option<String>,
    pub text_col: Option<String>,
    pub state_cols: Vec<String>,
    pub meta_cols: Vec<String>,
    /// `question_id -> column`.
    pub label_map: BTreeMap<String, String>,
    pub fix: bool,
    pub out: Option<PathBuf>,
    /// Folder of the report and the review files. Default: the folder of `out`, else the current one.
    pub report_dir: Option<PathBuf>,
    pub allow_test_read_only: bool,
    pub resolve_conflicts: Option<ConflictPolicy>,
    pub time_col: Option<String>,
    pub drop_leaky_cols: bool,
    pub interactive: bool,
    /// The model for the truncation audit, the label errors, and the embedding drift.
    pub model: Option<ModelSpec>,
    /// `None` uses the model's own strategy.
    pub chunk_strategy: Option<ChunkStrategy>,
    pub find_label_errors: bool,
    pub folds: usize,
    pub group_col: Option<String>,
    pub dedup_sim: f64,
    pub seed: u64,
    /// Drop the labels whose quality score is below this, and a row that has no other label.
    pub drop_label_errors: Option<f64>,
    pub embedding_cache: Option<PathBuf>,
    pub compare_to: Option<PathBuf>,
}

impl DoctorOptions {
    /// A check of `file` that writes nothing, with the CLI's defaults.
    pub fn new(file: impl Into<PathBuf>) -> Self {
        Self {
            file: file.into(),
            id_col: None,
            text_col: None,
            state_cols: Vec::new(),
            meta_cols: Vec::new(),
            label_map: BTreeMap::new(),
            fix: false,
            out: None,
            report_dir: None,
            allow_test_read_only: false,
            resolve_conflicts: None,
            time_col: None,
            drop_leaky_cols: false,
            interactive: false,
            model: None,
            chunk_strategy: None,
            find_label_errors: false,
            folds: 5,
            group_col: None,
            dedup_sim: 0.85,
            seed: 42,
            drop_label_errors: None,
            embedding_cache: None,
            compare_to: None,
        }
    }
}

/// A file the doctor read or wrote.
#[derive(Debug, Clone, Serialize)]
pub struct FileRecord {
    pub path: String,
    pub sha256: String,
    pub rows: usize,
}

/// One change of one row.
#[derive(Debug, Clone, Serialize)]
pub struct Repair {
    /// The row's place in the input: its line in a JSONL or CSV file, else its number from 1.
    pub row: usize,
    pub id: String,
    pub rule: String,
    /// What changed, such as `state.text` or `ground_truth.urgency`. `row` for a whole row.
    pub field: String,
    /// The old value. Long text is cut to the first difference, and a character that cannot be
    /// seen is written as `\u{200b}`. A dropped row is here in full.
    pub before: Value,
    /// The new value. `null` when the value or the row was taken out.
    pub after: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// A label that was written in another way than the option it means.
#[derive(Debug, Clone, Serialize)]
pub struct LabelMapping {
    pub question: String,
    pub from: Value,
    pub to: Value,
    pub rule: String,
    pub rows: usize,
}

/// One kind of flaw in the data set.
#[derive(Debug, Clone, Serialize)]
pub struct DoctorFinding {
    pub code: String,
    pub severity: CheckSeverity,
    /// Rows with this flaw. 0 when it is about the file or the schema.
    pub rows: usize,
    pub message: String,
    /// What `--fix` does about it when `fixable`, else what you can do.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remedy: Option<String>,
    pub fixable: bool,
    /// Whether the output file has the repair.
    pub fixed: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub sample_ids: Vec<String>,
}

/// The tokens a question leaves for the text, and the rows whose text is longer.
#[derive(Debug, Clone, Serialize)]
pub struct TextRoom {
    pub tokens: usize,
    pub truncated_rows: usize,
    pub truncated_share: f64,
}

/// How much of the text the model reads, counted with its own tokenizer and window.
#[derive(Debug, Clone, Serialize)]
pub struct TruncationAudit {
    pub model: String,
    pub max_len: usize,
    pub chunk_strategy: ChunkStrategy,
    pub text_tokens_p50: usize,
    pub text_tokens_p95: usize,
    pub text_tokens_max: usize,
    pub questions: BTreeMap<String, TextRoom>,
    /// Groups of different texts that the model reads as the same and that have different labels.
    pub label_collisions: usize,
}

/// One bin of a text-length distribution histogram.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct LengthBin {
    pub low: usize,
    pub high: usize,
    pub count: usize,
}

/// Summary statistics and histogram bins of text lengths across surviving rows.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct TextLengthSummary {
    /// `"tokens"` when counted with a model tokenizer, otherwise `"estimated_tokens"`.
    pub unit: String,
    pub rows: usize,
    pub min: usize,
    pub p50: usize,
    pub p95: usize,
    pub max: usize,
    /// Model context window limit when a checkpoint was given.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_limit: Option<usize>,
    /// Tightest per-question token room inside `model_limit`, when audited.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tightest_room: Option<usize>,
    pub bins: Vec<LengthBin>,
}

/// Optional per-split label counts loaded from a matching `dataset_manifest.json` or
/// `--compare-to`.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct SplitLabelSummary {
    /// Column headings in order (e.g. `["Train", "Val", "Cal", "Test"]` or `["Input", "Compare"]`).
    pub split_names: Vec<String>,
    /// `question -> label -> counts` aligned with `split_names`.
    pub per_question: BTreeMap<String, BTreeMap<String, Vec<usize>>>,
    /// Optional note from the split manifest (such as calibration items/groups).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Everything `dataset doctor` found and did: the contents of `doctor_report.json`.
#[derive(Debug, Clone, Serialize)]
pub struct DoctorReport {
    pub kind: String,
    pub input: FileRecord,
    /// The clean file. `None` without `--fix`: the repairs are then proposals.
    pub output: Option<FileRecord>,
    /// `conflicts.jsonl` and `suspected_mislabels.jsonl`, when they were written.
    pub review_files: Vec<FileRecord>,
    pub findings: Vec<DoctorFinding>,
    pub label_mappings: Vec<LabelMapping>,
    pub repairs: Vec<Repair>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub truncation: Option<TruncationAudit>,
    /// `None` when no row holds an agent trajectory.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trajectories: Option<TrajectoryAudit>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label_errors: Option<LabelErrorReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drift: Option<DriftReport>,
    /// What was not checked, and why, and which columns the loader is not sure about.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    /// Exact repair count across all rows when streaming capped `repairs` at 50,000.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_repairs: Option<usize>,
    /// Per-question label counts across surviving rows (`question -> label -> rows`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub label_counts: BTreeMap<String, BTreeMap<String, usize>>,
    /// Per-split label counts when a nearby `dataset_manifest.json` matches or `--compare-to` ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_labels: Option<SplitLabelSummary>,
    /// Lightweight text-length summary and histogram bins across surviving rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_lengths: Option<TextLengthSummary>,
}

impl DoctorReport {
    /// Total repairs recorded or counted across all rows.
    pub fn total_repairs(&self) -> usize {
        self.total_repairs.unwrap_or(self.repairs.len())
    }
}

/// A repair rule, its finding's code and severity, the flaw, and what `--fix` does.
type Rule = (
    &'static str,
    &'static str,
    CheckSeverity,
    &'static str,
    &'static str,
);

use CheckSeverity::{Fail, Pass, Warn};
#[rustfmt::skip]
const RULES: [Rule; 23] = [
    ("invalid_utf8", "INVALID_UTF8", Fail, "bytes are not UTF-8", "read them as Windows-1252, which includes Latin-1"),
    ("nan", "NAN_IN_JSON", Fail, "the JSON has a bare NaN or Infinity, which JSON forbids", "read it as a missing value"),
    ("unreadable_row", "UNREADABLE_ROW", Fail, "the row cannot be read", "leave it out"),
    ("mojibake", "MOJIBAKE", Warn, "UTF-8 text was read as Windows-1252 ('Ã©' for 'é')", "decode it"),
    ("invisible_characters", "INVISIBLE_CHARACTERS", Warn, "the text has zero-width or control characters", "remove them"),
    ("unicode_nfc", "UNICODE_NOT_NFC", Warn, "the text has letters written as a base letter plus a mark", "compose them (NFC)"),
    ("empty_state", "EMPTY_STATE_TEXT", Fail, "the row has no text for the model", "drop the row"),
    ("duplicate_id", "DUPLICATE_ITEM_IDS", Fail, "an earlier row has the same id", "add #1, #2, ... to the id"),
    ("label_spelling", "LABEL_SPELLING", Fail, "the label differs from an option only in case, spaces, or punctuation", "use the option"),
    ("label_typo", "LABEL_TYPO", Fail, "the label is within two edits of one option only", "use that option"),
    ("label_form", "LABEL_FORM", Pass, "the label is an answer in another form, such as \"yes\" for true or \"2\" for 2", "write it as `dataset import` does"),
    ("label_placeholder", "LABEL_PLACEHOLDER", Pass, "a text such as `n/a` or `NULL` stands for no label", "remove it"),
    ("label_off_path", "LABEL_OFF_PATH", Warn, "the item does not reach this question of the taxonomy, because its other labels lead elsewhere", "remove it. If this label is the right one, correct the others"),
    ("score_offset", "SCORE_ONE_INDEXED", Fail, "the scores count from 1, and lemmata counts levels from 0", "subtract 1"),
    ("leaky_column", "TARGET_KEY_IN_STATE", Fail, "a column of the model's text gives the label away", "move it to `metadata`, which the model does not read"),
    ("conflict_moved", "CONFLICTING_DUPLICATE_LABELS", Warn, "the same text has different labels", "move the rows to conflicts.jsonl"),
    ("conflict_majority", "CONFLICTING_DUPLICATE_LABELS", Warn, "the same text has different labels", "use the most frequent label"),
    ("conflict_newest", "CONFLICTING_DUPLICATE_LABELS", Warn, "the same text has different labels", "use the newest label"),
    ("conflict_dropped", "CONFLICTING_DUPLICATE_LABELS", Warn, "the same text has different labels", "drop the rows"),
    ("conflict_answered", "CONFLICTING_DUPLICATE_LABELS", Warn, "the same text has different labels", "use the label you chose"),
    ("label_error_accepted", "SUSPECTED_MISLABEL", Warn, "the label is probably wrong", "use the label you accepted"),
    ("label_error_dropped", "SUSPECTED_MISLABEL", Warn, "the label is probably wrong", "drop the label, and the row when it has no other one"),
    ("label_key", "LABEL_WITHOUT_QUESTION", Warn, "the label names no question", "name it after the schema's only question"),
];

/// One row of the data set.
struct Row {
    /// See [`Repair::row`].
    row: usize,
    item: DataItem,
}

impl Row {
    /// Its text as it is now, when labels or turns have byte offsets into it.
    fn counted_state(&self) -> Option<Value> {
        let counted = counts_bytes(self.item.ground_truth.as_ref(), &self.item.evidence_units);
        counted.then(|| self.item.state.clone())
    }

    /// Moves these offsets from the text of `old` to the text now. `clean` changed the strings in it.
    fn move_offsets(&mut self, old: Option<Value>, clean: &dyn Fn(&str) -> String) -> Result<()> {
        let item = &mut self.item;
        let Some(old) = old.filter(|old| *old != item.state) else {
            return Ok(());
        };
        Cleaned::new(&old, &item.state, clean)
            .move_offsets(item.ground_truth.as_mut(), &mut item.evidence_units)
            .map_err(|e| anyhow!("Row {}, '{}': {e}", self.row, item.id))
    }
}

/// The rows of one file, and what was found and changed in them so far.
struct Doctor<'a> {
    opts: &'a DoctorOptions,
    questions: &'a Questions,
    rows: Vec<Row>,
    repairs: Vec<Repair>,
    findings: Vec<DoctorFinding>,
    /// The contents of `conflicts.jsonl`.
    conflicts: Vec<DataItem>,
    /// What the loader says about the columns.
    notes: Vec<String>,
}

/// Checks `opts.file` against `questions`. With `opts.fix`, also writes the repaired rows to
/// `opts.out`.
pub fn run(opts: &DoctorOptions, questions: &Questions) -> Result<DoctorReport> {
    if !opts.interactive {
        return examine(opts, questions, None);
    }
    if !std::io::stdin().is_terminal() {
        bail!(
            "--interactive asks its questions on a terminal, and standard input is not one. Run the command in a terminal, or decide with --resolve-conflicts and --drop-label-errors."
        );
    }
    let (mut input, mut output) = (std::io::stdin().lock(), std::io::stderr());
    examine(opts, questions, Some((&mut input, &mut output)))
}

fn examine(
    opts: &DoctorOptions,
    questions: &Questions,
    mut terminal: Option<Terminal>,
) -> Result<DoctorReport> {
    check_options(opts, questions)?;
    if terminal.is_none() && should_stream_doctor(opts) {
        return examine_streaming(opts, questions);
    }
    examine_in_memory(opts, questions, &mut terminal)
}

fn examine_in_memory(
    opts: &DoctorOptions,
    questions: &Questions,
    terminal: &mut Option<Terminal>,
) -> Result<DoctorReport> {
    let mut doctor = Doctor::new(opts, questions);
    let input = doctor.read(&opts.file)?;
    for (option, column) in [
        ("--group-col", &opts.group_col),
        ("--time-col", &opts.time_col),
    ] {
        if let Some(column) = column
            && !doctor
                .rows
                .iter()
                .any(|r| column_value(&r.item, column).is_some())
        {
            bail!(
                "{option} {column}: no row of {} has this column. Name it in --meta-cols if the file is raw.",
                opts.file.display()
            );
        }
    }
    let split = split_of(opts, &input.sha256, !doctor.rows.is_empty(), || {
        let hashes: Vec<[u8; 32]> = doctor
            .rows
            .par_iter()
            .map(|r| sha256_bytes(r.item.state_text().as_bytes()))
            .collect();
        merkle_hex_from_digests(hashes)
    })?;
    check_split(opts, split.as_ref())?;
    let writes = opts.fix || opts.find_label_errors || opts.report_dir.is_some();
    if writes {
        check_outputs(opts)?;
    }

    doctor.repair(terminal)?;
    let mut label_errors = None;
    if opts.find_label_errors {
        let mut found = label_errors::find(&doctor.items(&opts.file)?, questions, opts)?;
        doctor.judge_suspects(&mut found.suspects, terminal)?;
        // An accepted label can contradict another row with the same text.
        doctor.repair(terminal)?;
        label_errors = Some(found);
    }

    let mut notes = std::mem::take(&mut doctor.notes);
    let items = doctor.items(&opts.file)?;
    let (truncation, text_lengths) = match &opts.model {
        Some(spec) => match audit_truncation(spec, &items, questions, opts.chunk_strategy)? {
            Ok((audit, lengths)) => (Some(audit), lengths),
            Err(why) => {
                notes.push(why);
                (
                    None,
                    estimate_length_summary(&items, Some(spec.family.context_window())),
                )
            }
        },
        None => {
            notes.push("The truncation audit needs a model: name it with --checkpoint.".into());
            (None, estimate_length_summary(&items, None))
        }
    };
    let mut label_counts: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    for item in &items {
        record_item_labels(&mut label_counts, item, questions);
    }
    doctor.check(&items, truncation.as_ref())?;
    let trajectories = trajectory::audit(&doctor.rows, opts.model.as_ref())?;
    let trajectories = trajectories.map(|(audit, findings)| {
        doctor.findings.extend(findings);
        audit
    });
    let mut compare_split_labels: Option<SplitLabelSummary> = None;
    let drift = match &opts.compare_to {
        Some(path) if items.is_empty() => {
            notes.push(format!(
                "No row is left to compare with {}.",
                path.display()
            ));
            None
        }
        Some(path) => {
            let mut other = Doctor::new(opts, questions);
            let other_file = other.read(path)?;
            other.fix_values()?;
            let other_items = other.items(path)?;
            let mut other_counts: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
            for item in &other_items {
                record_item_labels(&mut other_counts, item, questions);
            }
            compare_split_labels = build_compare_split_labels(
                &opts.file,
                path,
                &label_counts,
                &other_counts,
                questions,
            );
            let mut report = drift::compare(&items, other_file, &other_items, questions, opts)?;
            let unreadable = other.repairs.iter().filter(|r| r.rule == "unreadable_row");
            let unreadable = unreadable.count();
            if unreadable > 0 {
                let what = format!("{unreadable} rows of {}", path.display());
                let note = format!("{what} cannot be read, so they were not compared.");
                report.notes.push(note);
            }
            let of_file = |note| format!("{}: {note}", path.display());
            report.notes.extend(other.notes.into_iter().map(of_file));
            doctor.findings.extend(report.findings());
            Some(report)
        }
        None => None,
    };

    let mut findings = findings_of(&doctor.repairs);
    findings.append(&mut doctor.findings);
    for f in &mut findings {
        f.fixed = f.fixable && opts.fix;
    }
    findings.sort_by_key(|f| std::cmp::Reverse(f.severity));
    let mut report = DoctorReport {
        kind: REPORT_KIND.into(),
        input,
        output: None,
        review_files: Vec::new(),
        findings,
        label_mappings: label_mappings(&doctor.repairs),
        repairs: std::mem::take(&mut doctor.repairs),
        truncation,
        trajectories,
        label_errors,
        drift,
        notes,
        total_repairs: None,
        label_counts,
        split_labels: compare_split_labels,
        text_lengths,
    };
    if writes {
        write_files(&doctor, &mut report)?;
    } else if report.split_labels.is_none() {
        report.split_labels = load_manifest_split_labels(opts, &report.input.sha256, None);
    }
    Ok(report)
}

// ---------------------------------------------------------------------------------------------
// Guards: what the doctor refuses to do
// ---------------------------------------------------------------------------------------------

fn check_options(opts: &DoctorOptions, questions: &Questions) -> Result<()> {
    if questions.is_empty() {
        bail!("The schema has no questions, so there are no labels to check.");
    }
    let newest = opts.resolve_conflicts == Some(ConflictPolicy::Newest);
    for (given, flag, has, needs) in [
        (
            opts.fix,
            "--fix",
            opts.out.is_some(),
            "--out <clean.jsonl>, because it never changes the input file",
        ),
        (
            opts.out.is_some(),
            "--out",
            opts.fix,
            "--fix. Without it the doctor only reports",
        ),
        (
            opts.resolve_conflicts.is_some(),
            "--resolve-conflicts",
            opts.fix,
            "--fix and --out",
        ),
        (
            opts.drop_leaky_cols,
            "--drop-leaky-cols",
            opts.fix,
            "--fix and --out",
        ),
        (
            opts.interactive,
            "--interactive",
            opts.fix,
            "--fix and --out, to save your answers",
        ),
        (
            opts.time_col.is_some(),
            "--time-col",
            newest,
            "--resolve-conflicts newest",
        ),
        (
            opts.find_label_errors,
            "--find-label-errors",
            opts.model.is_some(),
            "a model. Name it with --checkpoint",
        ),
        (
            opts.drop_label_errors.is_some(),
            "--drop-label-errors",
            opts.fix && opts.find_label_errors,
            "--find-label-errors, --fix, and --out",
        ),
    ] {
        if given && !has {
            bail!("{flag} needs {needs}.");
        }
    }
    if opts.folds < 2 {
        bail!("--folds must be at least 2, not {}.", opts.folds);
    }
    if !(opts.dedup_sim > 0.0 && opts.dedup_sim <= 1.0) {
        bail!(
            "--dedup-sim must be above 0 and at most 1, not {}.",
            opts.dedup_sim
        );
    }
    if let Some(t) = opts.drop_label_errors
        && !(0.0..=1.0).contains(&t)
    {
        bail!("--drop-label-errors must be between 0 and 1, not {t}.");
    }
    Ok(())
}

/// Whether two paths name one file: the same path, a symbolic link, or a hard link.
pub(crate) fn same_file(a: &Path, b: &Path) -> bool {
    let (Ok(a), Ok(b)) = (a.canonicalize(), b.canonicalize()) else {
        return false;
    };
    #[cfg(unix)]
    if let (Ok(a), Ok(b)) = (a.metadata(), b.metadata()) {
        use std::os::unix::fs::MetadataExt;
        return (a.dev(), a.ino()) == (b.dev(), b.ino());
    }
    a == b
}

/// The folder of `path`, `.` for a bare file name.
fn folder(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

/// Collects nearby `dataset_manifest.json` paths (beside input, output, current dir, and one
/// level below).
fn nearby_manifests(opts: &DoctorOptions, real: &Path) -> Vec<(PathBuf, PathBuf)> {
    let mut folders = BTreeSet::from([
        folder(&opts.file).to_path_buf(),
        folder(real).to_path_buf(),
        ".".into(),
    ]);
    folders.extend(opts.out.as_deref().map(|out| folder(out).to_path_buf()));
    for dir in folders.clone() {
        let below = std::fs::read_dir(&dir).into_iter().flatten().flatten();
        folders.extend(below.map(|e| e.path()).filter(|p| p.is_dir()));
    }
    folders
        .into_iter()
        .filter_map(|dir| {
            let path = dir.join("dataset_manifest.json");
            path.is_file().then_some((dir, path))
        })
        .collect()
}

/// Which split the input is, and how it was recognised: by its name, or by a
/// `dataset_manifest.json` that lists it by path, by SHA-256, or by its texts. The manifests
/// beside the input, the output, and in the current folder count, and those one folder below:
/// a copy of `splits/test.jsonl` usually lies next to `splits`. Test wins over every other match.
fn split_of(
    opts: &DoctorOptions,
    sha: &str,
    has_items: bool,
    compute_merkle: impl FnOnce() -> String,
) -> Result<Option<(String, String)>> {
    let mut found: Vec<(String, String)> = Vec::new();
    let real = opts.file.canonicalize()?;
    for path in [&opts.file, &real] {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let stem = name.split('.').next().unwrap_or_default().to_lowercase();
        if ["train", "val", "cal", "test"].contains(&stem.as_str()) {
            found.push((stem, format!("the file is named {name}")));
        }
    }
    let manifests = nearby_manifests(opts, &real);
    let mut merkle_cache: Option<String> = None;
    let mut merkle_fn = Some(compute_merkle);
    for (dir, path) in manifests {
        let manifest: Value = std::fs::read(&path)
            .map_err(anyhow::Error::from)
            .and_then(|b| Ok(serde_json::from_slice(&b)?))
            .with_context(|| {
                format!(
                    "Cannot read {}, so the doctor cannot tell whether {} is a test split",
                    path.display(),
                    opts.file.display()
                )
            })?;
        for (name, split) in manifest["splits"].as_object().into_iter().flatten() {
            let file = split["file"].as_str().unwrap_or_default();
            let how = if !file.is_empty() && same_file(&dir.join(file), &opts.file) {
                "by its path"
            } else if split["sha256"] == sha {
                "by its SHA-256"
            } else if has_items && split["state_merkle_sha256"].is_string() {
                let texts = merkle_cache
                    .get_or_insert_with(|| merkle_fn.take().map_or_else(String::new, |f| f()));
                if split["state_merkle_sha256"] == texts.as_str() {
                    "by its texts"
                } else {
                    continue;
                }
            } else {
                continue;
            };
            found.push((name.clone(), format!("{} lists it {how}", path.display())));
        }
    }
    found.sort_by_key(|(name, _)| name != "test");
    Ok(found.into_iter().next())
}

fn check_split(opts: &DoctorOptions, split: Option<&(String, String)>) -> Result<()> {
    let file = opts.file.display();
    if let Some((name, why)) = split
        && name == "test"
    {
        if opts.fix {
            bail!(
                "{file} is a test split: {why}. --fix never changes a test split, because its scores would then measure the doctor's guesses. To correct its labels, let a person label it again, then make a new manifest with `lemmata dataset split`. To check it without a change, replace --fix and --out by --allow-test-read-only."
            );
        }
        if !opts.allow_test_read_only {
            bail!(
                "{file} is a test split: {why}. To check it without a change, add --allow-test-read-only."
            );
        }
    }
    if opts.drop_label_errors.is_some() && split.is_none_or(|(name, _)| name != "train") {
        bail!(
            "--drop-label-errors drops labels of a train split only, and {file} is not known as one. Run `lemmata dataset split` first and give its train.jsonl."
        );
    }
    Ok(())
}

fn report_dir(opts: &DoctorOptions) -> PathBuf {
    match (&opts.report_dir, &opts.out) {
        (Some(dir), _) => dir.clone(),
        (None, Some(out)) => folder(out).to_path_buf(),
        (None, None) => ".".into(),
    }
}

/// Refuses to write over the input, over a file that the doctor did not write, and over one that
/// changed since: `conflicts.jsonl` can hold a person's decisions.
fn check_outputs(opts: &DoctorOptions) -> Result<()> {
    let dir = report_dir(opts);
    let report_path = dir.join(REPORT_FILE);
    let review = [dir.join(CONFLICTS_FILE), dir.join(SUSPECTS_FILE)];
    if let Some(out) = &opts.out {
        let ext = out
            .extension()
            .unwrap_or_default()
            .to_string_lossy()
            .to_lowercase();
        if ext != "jsonl" && ext != "ndjson" {
            bail!(
                "--out {} must end in .jsonl, the format it is written in.",
                out.display()
            );
        }
        let name = out.file_name().unwrap_or_default().to_string_lossy();
        if [CONFLICTS_FILE, SUSPECTS_FILE].contains(&name.to_lowercase().as_str()) {
            bail!(
                "--out {} has a name that the doctor uses for its review files. Choose another one.",
                out.display()
            );
        }
    }
    let targets: Vec<&PathBuf> = review.iter().chain(&opts.out).collect();
    for (file, name) in [
        (Some(&opts.file), "the input"),
        (opts.compare_to.as_ref(), "the --compare-to file"),
    ] {
        if let Some(target) = targets
            .iter()
            .chain([&&report_path])
            .find(|t| file.is_some_and(|f| same_file(t, f)))
        {
            bail!(
                "The doctor would write {}, which is {name}. It never changes that file. Choose another --out or --report-dir.",
                target.display()
            );
        }
    }

    let mut previous = Value::Null;
    if report_path.exists() {
        previous = serde_json::from_slice(&std::fs::read(&report_path)?).unwrap_or_default();
        if previous["kind"] != REPORT_KIND {
            bail!(
                "{} is not a report of the doctor. Move it, or choose another --report-dir.",
                report_path.display()
            );
        }
        let old = Path::new(previous["output"]["path"].as_str().unwrap_or_default());
        if old.exists() && !opts.out.as_ref().is_some_and(|out| same_file(old, out)) {
            bail!(
                "{} records the repairs of {}. Choose another --report-dir to keep it.",
                report_path.display(),
                old.display()
            );
        }
    }
    let written = previous["review_files"]
        .as_array()
        .into_iter()
        .flatten()
        .chain([&previous["output"]]);
    let written: Vec<&str> = written.filter_map(|f| f["sha256"].as_str()).collect();
    for target in targets {
        if target.exists() && !written.contains(&file_sha256_hex(target)?.as_str()) {
            bail!(
                "{} exists, and the doctor did not write it, or it changed since. Move it, or choose another name or --report-dir.",
                target.display()
            );
        }
    }
    Ok(())
}

/// Streams a JSONL file atomically for regular/missing files (or directly for symlinks/devices)
/// via `write_file_atomic_or_direct` + `HashingWriter`.
fn write_jsonl_atomic<T: Serialize>(
    path: &Path,
    rows: impl Iterator<Item = T>,
) -> Result<FileRecord> {
    std::fs::create_dir_all(folder(path))?;
    let mut sha = String::new();
    let mut count = 0usize;
    write_file_atomic_or_direct(path, |buf_writer| {
        let mut hw = HashingWriter::new(buf_writer);
        for row in rows {
            serde_json::to_writer(&mut hw, &row)?;
            hw.write_all(b"\n")?;
            count += 1;
        }
        sha = hw.finish_hex()?;
        Ok(())
    })
    .with_context(|| format!("Failed to write {}", path.display()))?;
    Ok(FileRecord {
        path: path.display().to_string(),
        sha256: sha,
        rows: count,
    })
}

/// Writes `doctor_report.json` atomically for regular/missing files (or directly for symlinks/devices).
fn write_report_atomic(path: &Path, report: &DoctorReport) -> Result<()> {
    std::fs::create_dir_all(folder(path))?;
    let bytes = serde_json::to_vec_pretty(report)?;
    write_file_atomic_or_direct(path, |buf_writer| Ok(buf_writer.write_all(&bytes)?))
        .with_context(|| format!("Failed to write {}", path.display()))
}

/// Writes every output file atomically via `replace_file` (`create_new` temp + `sync_all` +
/// rename) while streaming JSONL directly through `HashingWriter`.
fn write_files(doctor: &Doctor, report: &mut DoctorReport) -> Result<()> {
    let dir = report_dir(doctor.opts);
    let conflicts = dir.join(CONFLICTS_FILE);
    // An older run's file must not outlive its conflicts.
    if !doctor.conflicts.is_empty() || conflicts.exists() {
        let rec = write_jsonl_atomic(&conflicts, doctor.conflicts.iter())?;
        report.review_files.push(rec);
    }
    if let Some(errors) = &report.label_errors {
        let path = dir.join(SUSPECTS_FILE);
        let rec = write_jsonl_atomic(&path, errors.suspects.iter())?;
        report.review_files.push(rec);
    }
    if let Some(out) = &doctor.opts.out {
        let rec = write_jsonl_atomic(out, doctor.rows.iter().map(|r| &r.item))?;
        report.output = Some(rec);
    }
    if report.split_labels.is_none() {
        report.split_labels = load_manifest_split_labels(
            doctor.opts,
            &report.input.sha256,
            report.output.as_ref().map(|o| o.sha256.as_str()),
        );
    }
    write_report_atomic(&dir.join(REPORT_FILE), report)
}

// ---------------------------------------------------------------------------------------------
// Reading: every row and every value of the file, exactly as it is
// ---------------------------------------------------------------------------------------------

/// Stands before each character that was read from a byte that is not valid UTF-8, so that the
/// row and the field that hold it can be named. Unicode reserves it for uses like this one.
const MARK: char = '\u{FDD0}';
/// Starts the text that stands for a bare NaN or Infinity.
const NAN_MARK: char = '\u{FDD1}';
/// Starts the text that stands for a value while the loader sorts the columns.
const HIDDEN: char = '\u{E000}';
/// The metadata key that carries a record's number through the loader.
const NUMBER: &str = "\u{E000}record";

/// The values of a file, while texts such as `\u{E000}17` stand for them. Equal values of one
/// record share a stand-in, so that the loader sees which labels only repeat each other.
#[derive(Default)]
struct Hidden {
    values: Vec<Value>,
    /// Where the values of the current record start.
    record: usize,
}

impl Hidden {
    /// Puts a stand-in for each value inside `v`, a list being one value. Null and blank text
    /// stay: the loader takes them for missing values.
    fn hide(&mut self, v: Value) -> Value {
        match v {
            Value::Object(map) => map
                .into_iter()
                .map(|(k, v)| (k.replace(MARK, ""), self.hide(v)))
                .collect(),
            Value::Null => Value::Null,
            Value::String(s) if s.trim().is_empty() => Value::String(s),
            value => {
                let known = self.values[self.record..].iter().position(|v| *v == value);
                let place = known.map_or(self.values.len(), |i| self.record + i);
                if known.is_none() {
                    self.values.push(value);
                }
                Value::String(format!("{HIDDEN}{place}"))
            }
        }
    }

    /// The reverse of [`Self::hide`].
    fn show(&self, v: Value) -> Value {
        match v {
            Value::Object(map) => map.into_iter().map(|(k, v)| (k, self.show(v))).collect(),
            Value::String(s) => {
                let number = s.strip_prefix(HIDDEN).and_then(|n| n.parse::<usize>().ok());
                match number.and_then(|n| self.values.get(n)) {
                    Some(value) => value.clone(),
                    // The loader turned an object into its JSON text.
                    None if s.contains(HIDDEN) => {
                        serde_json::from_str(&s).map_or(Value::String(s), |v| self.show(v))
                    }
                    None => Value::String(s),
                }
            }
            other => other,
        }
    }

    /// A message of the loader, with the values in place of their stand-ins.
    fn show_in(&self, message: &str) -> String {
        let mut parts = message.split(HIDDEN);
        let mut out = parts.next().unwrap_or_default().to_string();
        for part in parts {
            let end = part
                .find(|c: char| !c.is_ascii_digit())
                .unwrap_or(part.len());
            let number = part[..end].parse::<usize>().ok();
            let _ = match number.and_then(|n| self.values.get(n)) {
                Some(Value::String(s)) => write!(out, "{}", s.replace(MARK, "")),
                Some(v) => write!(out, "{v}"),
                None => write!(out, "{}", &part[..end]),
            };
            out.push_str(&part[end..]);
        }
        out
    }
}

/// The file's text. A byte that is not valid UTF-8 is read as Windows-1252, after a [`MARK`].
fn decode(bytes: &[u8], path: &Path, findings: &mut Vec<DoctorFinding>) -> Result<String> {
    let mut encoding = |code: &str, what: &str| {
        findings.push(DoctorFinding {
            fixable: true,
            ..finding(
                code,
                Warn,
                0,
                format!("The file {what}"),
                "write the output as UTF-8 without a byte order mark",
                Vec::new(),
            )
        });
    };
    for (mark, unit) in [
        ([0xFF, 0xFE], u16::from_le_bytes as fn([u8; 2]) -> u16),
        ([0xFE, 0xFF], u16::from_be_bytes),
    ] {
        if let Some(body) = bytes.strip_prefix(&mark) {
            encoding("UTF16", "is UTF-16, which `dataset import` cannot read");
            let (units, rest) = body.as_chunks::<2>();
            let text: Result<String, _> =
                char::decode_utf16(units.iter().map(|b| unit(*b))).collect();
            return text
                .ok()
                .filter(|_| rest.is_empty())
                .with_context(|| format!("{} starts as UTF-16 and is not", path.display()));
        }
    }
    let body = match bytes.strip_prefix(b"\xEF\xBB\xBF") {
        Some(body) => {
            encoding(
                "UTF8_BOM",
                "starts with a byte order mark, which many tools read as text",
            );
            body
        }
        None => bytes,
    };

    let legacy = body.utf8_chunks().all(|c| c.valid().is_ascii());
    let mut text = String::with_capacity(body.len());
    let (mut run, mut marked, mut in_runs) = (0, 0, 0);
    for chunk in body.utf8_chunks() {
        text.push_str(chunk.valid());
        if !chunk.valid().is_empty() {
            run = 0;
        }
        if !legacy && chunk.invalid().len() > 1 {
            // In a UTF-8 file, this is a character that was cut in the middle.
            text.extend([MARK, char::REPLACEMENT_CHARACTER]);
            continue;
        }
        for &byte in chunk.invalid() {
            text.extend([MARK, from_cp1252(byte)]);
            marked += 1;
            run += 1;
            // The third byte of a run counts for the two before it as well.
            in_runs += [0, 0, 0, 3, 1][usize::min(run, 4)];
        }
    }
    // Western text has an accented letter here and there. In Cyrillic, Greek, or Asian text every
    // letter is such a byte, and Windows-1252 would make nonsense of them.
    if in_runs * 2 > marked {
        bail!(
            "{} is not UTF-8, and it does not look like Windows-1252 or Latin-1 either. Convert it first, for example with `iconv -f <its encoding> -t UTF-8`.",
            path.display()
        );
    }
    Ok(text)
}

/// The characters that Windows-1252 has at 0x80 to 0x9F. The five free places keep their control
/// characters, as in browsers.
const CP1252: [char; 32] = [
    '€', '\u{81}', '‚', 'ƒ', '„', '…', '†', '‡', 'ˆ', '‰', 'Š', '‹', 'Œ', '\u{8D}', 'Ž', '\u{8F}',
    '\u{90}', '‘', '’', '“', '”', '•', '–', '—', '˜', '™', 'š', '›', 'œ', '\u{9D}', 'ž', 'Ÿ',
];

fn from_cp1252(byte: u8) -> char {
    match byte {
        0x80..=0x9F => CP1252[usize::from(byte - 0x80)],
        _ => char::from(byte),
    }
}

fn to_cp1252(c: char) -> Option<u8> {
    let place = CP1252.iter().position(|&x| x == c);
    place
        .map(|i| 0x80 + i as u8)
        .or_else(|| u8::try_from(u32::from(c)).ok())
}

/// Parses JSON in which Python may have written NaN, Infinity, or -Infinity: each of them
/// becomes a text that starts with [`NAN_MARK`].
fn parse_json(text: &str) -> serde_json::Result<Value> {
    serde_json::from_str(text).or_else(|error| {
        let mut marked = String::with_capacity(text.len());
        let (mut in_text, mut escaped) = (false, false);
        let mut rest = text;
        while let Some(c) = rest.chars().next() {
            let word = ["NaN", "Infinity", "-Infinity"]
                .into_iter()
                .find(|w| !in_text && rest.starts_with(w));
            if let Some(word) = word {
                let _ = write!(marked, "\"{NAN_MARK}{word}\"");
                rest = &rest[word.len()..];
                continue;
            }
            in_text ^= c == '"' && !escaped;
            escaped = c == '\\' && !escaped;
            marked.push(c);
            rest = &rest[c.len_utf8()..];
        }
        serde_json::from_str(&marked).map_err(|_| error)
    })
}

/// Calls `f` with the name and the value of each text inside `v`.
fn each_text(v: &mut Value, name: &str, f: &mut dyn FnMut(&str, &mut Value)) {
    match v {
        Value::String(_) => f(name, v),
        Value::Array(list) => {
            for (i, x) in list.iter_mut().enumerate() {
                each_text(x, &format!("{name}[{i}]"), f);
            }
        }
        Value::Object(map) => {
            for (k, x) in map.iter_mut() {
                each_text(x, &format!("{name}.{k}"), f);
            }
        }
        _ => {}
    }
}

impl<'a> Doctor<'a> {
    fn new(opts: &'a DoctorOptions, questions: &'a Questions) -> Self {
        Self {
            opts,
            questions,
            rows: Vec::new(),
            repairs: Vec::new(),
            findings: Vec::new(),
            conflicts: Vec::new(),
            notes: Vec::new(),
        }
    }

    /// The rows of `path` as the models read them, after `--trajectory-format` and
    /// `--preprocessor`.
    fn items(&self, path: &Path) -> Result<Vec<DataItem>> {
        prepare_file_items(path, self.rows.iter().map(|r| r.item.clone()).collect())
    }

    /// Reads `path` into `self.rows`. The loader decides which column is what, but it also trims
    /// labels, renames ids, and drops what no format allows. So it only gets stand-ins for the
    /// values, and each value then comes back as it is in the file.
    fn read(&mut self, path: &Path) -> Result<FileRecord> {
        let mut file = FileRecord {
            path: path.display().to_string(),
            sha256: file_sha256_hex(path)
                .with_context(|| format!("Failed to read the data set {}", path.display()))?,
            rows: 0,
        };
        let (name, packing) = unpacked(path);
        let stem = name.file_stem().unwrap_or_default().to_string_lossy();
        let ext = name.extension().unwrap_or_default().to_string_lossy();
        let mut text = String::new();
        let raw = if matches!(ext.to_lowercase().as_str(), "parquet" | "pq") {
            let mut raw = read_parquet_rows(path)?;
            // A Hugging Face column of class labels holds numbers, and the file has their names.
            for (column, names) in std::mem::take(&mut raw.class_labels) {
                for row in raw.rows.iter_mut().filter_map(|(_, row)| row.as_mut().ok()) {
                    let number = row.get(&column).and_then(Value::as_u64);
                    if let Some(name) = number.and_then(|n| names.get(n as usize)) {
                        row[&column] = name.clone().into();
                    }
                }
            }
            raw
        } else {
            let (mut reader, _) = open_data_stream_with_limit(
                path,
                packing,
                false,
                None,
                MAX_BUFFERED_ARCHIVE_BYTES,
            )?;
            let mut bytes = Vec::new();
            reader
                .read_to_end(&mut bytes)
                .with_context(|| format!("Failed to read the data set {}", path.display()))?;
            text = decode(&bytes, path, &mut self.findings)?;
            read_text_rows(&text, &name, false, &parse_json)
                .with_context(|| format!("Failed to read the data set {}", path.display()))?
        };
        let marked = text.contains(MARK);
        file.rows = raw.rows.len();
        if !raw.short_rows.is_empty() {
            self.findings.push(finding(
                "RAGGED_ROW",
                Warn,
                raw.short_rows.len(),
                "Rows have fewer values than the header has columns, so the last ones are missing"
                    .into(),
                "check that no value is under the wrong name, and export the file again",
                first_five(raw.short_rows.iter().map(|line| format!("line {line}"))),
            ));
        }
        self.sort_columns(raw, &text, &stem, path)?;
        if marked && !self.repairs.iter().any(|r| r.rule == "invalid_utf8") {
            self.findings.push(DoctorFinding {
                fixable: true,
                ..finding(
                    "INVALID_UTF8",
                    Warn,
                    0,
                    "Column names are not UTF-8".into(),
                    "read them as Windows-1252, which includes Latin-1",
                    Vec::new(),
                )
            });
        }
        if self.rows.is_empty() {
            let why = self.repairs.iter().find_map(|r| r.reason.as_deref());
            bail!(
                "{} has no row that can be read{}.",
                path.display(),
                why.map(|w| format!(": {w}")).unwrap_or_default()
            );
        }
        Ok(file)
    }

    /// Sorts the columns of `file` into id, text, labels, and metadata, as the loader does. `text`
    /// is the whole file, to show a row that cannot be read. `stem` names the rows without an id.
    fn sort_columns(
        &mut self,
        mut file: RawFile,
        text: &str,
        stem: &str,
        path: &Path,
    ) -> Result<()> {
        let unreadable = |row: usize, id: &str, before: Value, reason: String| Repair {
            reason: Some(reason),
            ..Repair::new(row, id, "unreadable_row", "row", before, Value::Null)
        };
        let rows = std::mem::take(&mut file.rows);
        let records = rows.iter().filter_map(|(_, row)| row.as_ref().ok());
        let inputs = self.inputs_named_like_nodes(records);
        let mut names = label_names(self.questions);
        names.retain(|name| !inputs.values().any(|node| node == name));
        // What the file has where a row cannot be read: an element of its list, or its lines.
        let places: Vec<usize> = rows.iter().map(|(place, _)| *place).collect();
        let broken = rows.iter().any(|(_, row)| row.is_err());
        let list = match broken.then(|| parse_json(text)) {
            Some(Ok(Value::Array(list))) if list.len() == rows.len() => list,
            _ => Vec::new(),
        };
        let lines: Vec<&str> = text.lines().collect();
        let in_file = |n: usize| -> Value {
            let from = places[n].saturating_sub(1);
            if let Some(element) = list.get(from) {
                return element.clone();
            }
            let next = places.get(n + 1).map(|place| place.saturating_sub(1));
            let row = lines.get(from..next.unwrap_or(lines.len()));
            let row = row.unwrap_or_default().join("\n");
            row.trim().replace(MARK, "").into()
        };
        let mut hidden = Hidden::default();
        let mut sent: Vec<(usize, Map<String, Value>)> = Vec::new();
        for (n, (row, record)) in rows.into_iter().enumerate() {
            let map = match record {
                Ok(map) => map,
                Err(reason) => {
                    self.repairs
                        .push(unreadable(row, "", in_file(n), reason.clone()));
                    file.rows.push((row, Err(reason)));
                    continue;
                }
            };
            hidden.record = hidden.values.len();
            let mut record: Map<String, Value> = map
                .into_iter()
                .map(|(k, v)| match k.as_str() {
                    // The loader reads these two itself.
                    "evidence_units" | "source_uri" => (k, v),
                    _ => (k.replace(MARK, ""), hidden.hide(v)),
                })
                .collect();
            let metadata = record.entry("metadata").or_insert(Value::Null);
            if !metadata.is_object() {
                // Only an object can carry the number. A text goes inside one.
                let value = metadata.take();
                *metadata = match value {
                    Value::Null => json!({}),
                    value => json!({ "metadata": value }),
                };
            }
            metadata[NUMBER] = json!(sent.len());
            file.rows.push((row, Ok(record.clone())));
            sent.push((row, record));
        }

        // It keeps each label as it is, because these questions have no options to match.
        let open = |name| (name, Question::new_choice("", Vec::new()));
        let config = ImportConfig {
            schema: Some(names.into_iter().map(open).collect()),
            id_col: self.opts.id_col.clone(),
            text_col: self.opts.text_col.clone(),
            state_cols: self.opts.state_cols.clone(),
            meta_cols: self.opts.meta_cols.clone(),
            label_map: self.opts.label_map.clone(),
            ..ImportConfig::default()
        };
        let place = path.display().to_string();
        let mut loader = Loader::new(&config, false);
        let items = loader.add(file, stem, &place, &place)?;
        // Why it refused a row, for the first few of them. The other messages are about columns.
        let mut refused: BTreeMap<usize, String> = BTreeMap::new();
        for warning in &loader.report.warnings {
            let text = hidden.show_in(warning.strip_prefix(&place).unwrap_or(warning));
            let text = text.trim_start_matches([':', ' ']);
            let (line, why) = text.split_once(": ").unwrap_or_default();
            if let Ok(line) = line.parse() {
                refused.insert(line, why.to_string());
            } else if !text.starts_with("skipped ")
                && !text.contains("fewer values than the header")
            {
                // The findings name those two.
                self.notes.push(text.replace(MARK, ""));
            }
        }

        let mut read = vec![false; sent.len()];
        for mut item in items {
            let number = item.metadata.remove(NUMBER).and_then(|n| n.as_u64());
            let number = number.context("The loader lost the number of a record")? as usize;
            read[number] = true;
            let row = sent[number].0;
            item.state = hidden.show(item.state);
            if self.opts.text_col.is_some() && !item.state.is_string() {
                // As the loader does with a text column that holds something else.
                item.state = match &item.state {
                    Value::Null => "".into(),
                    other => other.to_string().into(),
                };
            }
            for v in item
                .ground_truth
                .iter_mut()
                .flat_map(|gt| gt.values_mut())
                .chain(item.metadata.values_mut())
            {
                *v = hidden.show(v.take());
            }

            let mut id = hidden.show(item.id.into());
            let mut found = Vec::new();
            let mut clean = |field: &str, value: &mut Value| {
                let Value::String(text) = value else { return };
                if let Some(word) = text.strip_prefix(NAN_MARK) {
                    found.push(("nan", field.to_string(), Value::from(word), Value::Null));
                    *value = Value::Null;
                } else if text.contains(MARK) {
                    let after = text.replace(MARK, "");
                    let mut lost = false;
                    // In the report, the old text shows each of these characters as lost.
                    let before: String = text
                        .chars()
                        .filter_map(|c| match (c, std::mem::replace(&mut lost, c == MARK)) {
                            (MARK, _) => None,
                            (_, true) => Some(char::REPLACEMENT_CHARACTER),
                            (c, false) => Some(c),
                        })
                        .collect();
                    let (before, shown) = difference(&before, &after);
                    found.push(("invalid_utf8", field.to_string(), before, shown));
                    *text = after;
                }
            };
            each_text(&mut id, "id", &mut clean);
            each_text(&mut item.state, "state", &mut clean);
            for (qid, label) in item.ground_truth.iter_mut().flatten() {
                each_text(label, &format!("ground_truth.{qid}"), &mut clean);
            }
            for (key, value) in &mut item.metadata {
                each_text(value, &format!("metadata.{key}"), &mut clean);
            }
            item.id = match id {
                Value::String(s) if !s.trim().is_empty() => s.trim().to_string(),
                Value::Number(n) => n.to_string(),
                Value::Bool(b) => b.to_string(),
                _ => format!("{stem}:{number}"),
            };
            for (rule, field, before, after) in found {
                self.repairs
                    .push(Repair::new(row, &item.id, rule, &field, before, after));
            }
            self.rows.push(Row { row, item });
        }
        for (number, (row, record)) in sent.into_iter().enumerate() {
            if !read[number] {
                let why = refused.get(&row).map_or(
                    "the loader refused it: a column that --text-col or --state-cols names is not there",
                    |why| why,
                );
                let mut record = Value::Object(record);
                if let Some(metadata) = record["metadata"].as_object_mut() {
                    metadata.remove(NUMBER);
                }
                let id = format!("{stem}:{number}");
                self.repairs
                    .push(unreadable(row, &id, hidden.show(record), why.to_string()));
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Text repairs
// ---------------------------------------------------------------------------------------------

/// The text rules, in order: each returns the repaired text, or `None` if there is nothing to do.
type TextRule = (&'static str, fn(&str) -> Option<String>);
const TEXT_RULES: [TextRule; 3] = [
    ("mojibake", fix_mojibake),
    ("invisible_characters", drop_invisible),
    ("unicode_nfc", |s| {
        (!s.is_ascii() && !is_nfc(s)).then(|| s.nfc().collect())
    }),
];

/// Decodes the lines of `text` that are UTF-8 read as Windows-1252, such as `cafÃ©`.
fn fix_mojibake(text: &str) -> Option<String> {
    if text.is_ascii() {
        return None;
    }
    let mut changed = false;
    let lines: Vec<String> = text
        .split('\n')
        .map(|line| match decode_mojibake(line) {
            Some(fixed) => {
                changed = true;
                fixed
            }
            None => line.to_string(),
        })
        .collect();
    changed.then(|| lines.join("\n"))
}

/// `line` decoded, if every non-ASCII character of it that Windows-1252 has is part of a valid
/// UTF-8 sequence, and the sequences are ones that real text does not have by chance. One
/// correct `é` in the line is enough to leave it alone.
fn decode_mojibake(line: &str) -> Option<String> {
    let mut out = String::with_capacity(line.len());
    let mut points = 0;
    let mut bytes = Vec::new();
    // The NUL at the end closes the last run of non-ASCII characters.
    for c in line.chars().chain(['\0']) {
        if let Some(byte) = to_cp1252(c).filter(|b| !b.is_ascii()) {
            bytes.push(byte);
            continue;
        }
        for decoded in std::str::from_utf8(&bytes).ok()?.chars() {
            let last =
                char::from_u32(u32::from(decoded) & 0x3F | 0x80).map(|c| from_cp1252(c as u8));
            points += match decoded {
                // Control characters and phonetic letters: this was no UTF-8.
                '\u{80}'..='\u{9F}' | '\u{180}'..='\u{2AF}' => return None,
                // `Ã` before a dash or a closing quote can be a real end of a word.
                '\u{C0}'..='\u{DF}' if last.is_some_and(|c| "…‘’“”•–—›".contains(c)) => {
                    0
                }
                // Accented letters and signs, typographic punctuation, and emoji.
                '\u{A0}'..='\u{FF}' | '\u{2010}'..='\u{2122}' | '\u{FFFD}' | '\u{10000}'.. => 2,
                _ => 1,
            };
            out.push(decoded);
        }
        bytes.clear();
        out.push(c);
    }
    out.pop();
    (points >= 2).then_some(out)
}

/// Characters that no reader sees and that change the tokens: zero-width ones, soft hyphens,
/// control characters except tab and line ends, and the ones Unicode reserves.
fn is_invisible(c: char) -> bool {
    matches!(
        c,
        '\u{200B}' | '\u{2060}' | '\u{FEFF}' | '\u{AD}' | '\u{FDD0}'..='\u{FDEF}'
    ) || (c.is_control() && !matches!(c, '\t' | '\n' | '\r'))
        || u32::from(c) & 0xFFFE == 0xFFFE
        || is_joiner(c)
        || is_direction_mark(c)
}

/// The zero-width joiner and non-joiner, which emoji and some scripts need.
fn is_joiner(c: char) -> bool {
    matches!(c, '\u{200C}' | '\u{200D}')
}

/// Marks of the writing direction, which text with right-to-left letters needs.
fn is_direction_mark(c: char) -> bool {
    matches!(c, '\u{61C}' | '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}')
}

/// The length of the terminal code that `chars` begins with, such as the colour `ESC [ 3 1 m`.
/// The output of a tool often has them, and without its first character the rest would be noise.
fn terminal_code(chars: &[char]) -> Option<usize> {
    let code = chars.strip_prefix(&['\u{1B}', '['])?;
    let last = code.iter().position(|c| !(' '..='?').contains(c))?;
    ('@'..='~').contains(&code[last]).then_some(last + 3)
}

pub(crate) fn drop_invisible(text: &str) -> Option<String> {
    if text.is_ascii() {
        if !text
            .bytes()
            .any(|b| (b < 0x20 && !matches!(b, b'\t' | b'\n' | b'\r')) || b == 0x7F)
        {
            return None;
        }
    } else if !text.chars().any(is_invisible) {
        return None;
    }
    let right_to_left = text.chars().any(|c| {
        matches!(c, '\u{590}'..='\u{8FF}' | '\u{FB1D}'..='\u{FDFF}' | '\u{FE70}'..='\u{FEFC}')
            && !is_direction_mark(c)
            && !is_invisible(c)
    });
    let chars: Vec<char> = text.chars().collect();
    let in_script = |i: Option<usize>| i.and_then(|i| chars.get(i)).is_some_and(|c| !c.is_ascii());
    let mut out = String::with_capacity(text.len());
    let mut code_end = 0;
    for (i, &c) in chars.iter().enumerate() {
        if let Some(length) = terminal_code(&chars[i..]) {
            code_end = i + length;
        }
        if i < code_end {
            continue;
        }
        if is_joiner(c) {
            if in_script(i.checked_sub(1)) && in_script(Some(i + 1)) {
                out.push(c);
            }
        } else if is_direction_mark(c) {
            if right_to_left {
                out.push(c);
            }
        } else if matches!(c, '\u{B}' | '\u{C}' | '\u{85}') {
            out.push('\n'); // line ends of other systems
        } else if !is_invisible(c) {
            out.push(c);
        }
    }
    (out != text).then_some(out)
}

/// Whether there is nothing in `v` for a model to read.
fn blank(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::String(s) => s.trim().is_empty(),
        Value::Array(list) => list.iter().all(blank),
        Value::Object(map) => map.values().all(blank),
        _ => false,
    }
}

/// The parts of two texts around their first difference, for the report.
fn difference(before: &str, after: &str) -> (Value, Value) {
    let same = before
        .chars()
        .zip(after.chars())
        .take_while(|(a, b)| a == b)
        .count();
    let start = same.saturating_sub(20);
    let part = |s: &str| {
        let mut out = String::from(if start > 0 { "…" } else { "" });
        for c in s.chars().skip(start).take(60) {
            if is_invisible(c) || is_combining_mark(c) {
                out.extend(c.escape_unicode());
            } else {
                out.push(c);
            }
        }
        if s.chars().nth(start + 60).is_some() {
            out.push('…');
        }
        Value::from(out)
    };
    (part(before), part(after))
}

// ---------------------------------------------------------------------------------------------
// Labels
// ---------------------------------------------------------------------------------------------

/// What a raw label means for its question.
enum Label {
    /// No label, such as `null` or `n/a`.
    Missing,
    /// A label, as lemmata stores it: `yes` is `true`, and `"2"` is 2.
    Known(Value),
    /// The option that the label means, and the rule that found it.
    Repaired(Value, &'static str),
    Unknown,
}

/// Reads one label. `Known` and `Missing` agree with what `dataset import` makes of it.
fn read_label(q: &Question, raw: &Value) -> Label {
    let options = choice_labels(q);
    if let Value::String(s) = raw {
        let word = s.trim().to_lowercase();
        if matches!(word.as_str(), "" | "null" | "none" | "nan" | "n/a")
            && !options.iter().any(|o| o.to_lowercase() == word)
        {
            return Label::Missing;
        }
    }
    match (q.qtype, raw) {
        (_, Value::Null) => Label::Missing,
        (QuestionType::Choice, Value::Array(list)) => {
            let (mut labels, mut repair) = (Vec::new(), None);
            for raw in list {
                let label = match read_label(q, raw) {
                    Label::Missing => continue,
                    Label::Known(v) => v,
                    Label::Repaired(v, rule) => {
                        repair = Some(rule);
                        v
                    }
                    Label::Unknown => return Label::Unknown,
                };
                if label.is_array() {
                    return Label::Unknown;
                }
                if !labels.contains(&label) {
                    labels.push(label);
                }
            }
            match repair {
                Some(rule) => Label::Repaired(labels.into(), rule),
                None => Label::Known(labels.into()),
            }
        }
        (QuestionType::Choice, Value::String(s)) if options.contains(s) => {
            Label::Known(raw.clone())
        }
        (QuestionType::Choice, Value::String(s)) => match nearest(s, &options) {
            Some((i, rule)) => Label::Repaired(options[i].clone().into(), rule),
            None => Label::Unknown,
        },
        (QuestionType::Choice, Value::Number(_) | Value::Bool(_)) => {
            let label = raw.to_string();
            if options.contains(&label) {
                Label::Known(label.into())
            } else {
                Label::Unknown
            }
        }
        (QuestionType::Score, Value::Number(_) | Value::String(_)) => {
            let text = raw.as_str().map(str::trim);
            let number = raw
                .as_f64()
                .or_else(|| text?.parse().ok())
                .filter(|n| n.is_finite());
            if let Some(n) = number {
                return Label::Known(if n.fract() == 0.0 {
                    json!(n as i64)
                } else {
                    json!(n)
                });
            }
            // The name of a level in place of its number.
            let names: Vec<String> = match &q.criteria {
                Some(Value::Array(levels)) => levels
                    .iter()
                    .map(|l| l.as_str().unwrap_or_default().to_string())
                    .collect(),
                _ => Vec::new(),
            };
            match nearest(text.unwrap_or_default(), &names) {
                Some((level, rule)) => Label::Repaired(json!(level), rule),
                None => Label::Unknown,
            }
        }
        (QuestionType::Noul, Value::Bool(_)) => Label::Known(raw.clone()),
        (QuestionType::Noul, Value::Number(n)) => match (n.as_i64(), n.as_f64()) {
            (Some(n @ (0 | 1)), _) => Label::Known((n == 1).into()),
            (_, Some(n)) if n == 0.0 || n == 1.0 => {
                Label::Repaired((n == 1.0).into(), "label_spelling")
            }
            _ => Label::Unknown,
        },
        (QuestionType::Noul, Value::String(s)) => match s.trim().to_lowercase().as_str() {
            "true" | "yes" | "1" | "t" | "y" => Label::Known(true.into()),
            "false" | "no" | "0" | "f" | "n" => Label::Known(false.into()),
            "1.0" => Label::Repaired(true.into(), "label_spelling"),
            "0.0" => Label::Repaired(false.into(), "label_spelling"),
            word => match nearest(word, &["false", "no", "true", "yes"].map(String::from)) {
                Some((i, rule)) => Label::Repaired((i >= 2).into(), rule),
                None => Label::Unknown,
            },
        },
        _ => Label::Unknown,
    }
}

/// Letters and digits only, in lower case and in one Unicode form.
fn fold(s: &str) -> String {
    s.nfkc()
        .flat_map(char::to_lowercase)
        .filter(|c| c.is_alphanumeric())
        .collect()
}

/// The one option that `label` means, and the rule: the same text apart from case, spaces, and
/// punctuation, else a typo of it.
///
/// A typo is at most two edits, and fewer than half of the letters. The first letter and the
/// digits must match: `unsafe` is no typo of `safe`, nor `external` of `internal`, nor
/// `http_500` of `http_404`.
fn nearest(label: &str, options: &[String]) -> Option<(usize, &'static str)> {
    let only = |mut places: Vec<usize>| (places.len() == 1).then(|| places.remove(0));
    let all = || options.iter().enumerate();
    let same = all().filter(|(_, o)| o.trim().to_lowercase() == label.trim().to_lowercase());
    if let Some(i) = only(same.map(|(i, _)| i).collect()) {
        return Some((i, "label_spelling"));
    }
    let word = fold(label);
    if word.is_empty() {
        return None;
    }
    let folded: Vec<String> = options.iter().map(|o| fold(o)).collect();
    let same: Vec<usize> = all()
        .filter(|&(i, _)| folded[i] == word)
        .map(|(i, _)| i)
        .collect();
    if !same.is_empty() {
        return only(same).map(|i| (i, "label_spelling"));
    }
    let close = all().filter(|&(i, _)| edit_distance(&word, &folded[i]) <= 2);
    let i = only(close.map(|(i, _)| i).collect())?;
    let option = &folded[i];
    let digits = |s: &str| s.chars().filter(|c| c.is_numeric()).collect::<String>();
    (2 * edit_distance(&word, option) < word.chars().count()
        && word.chars().next() == option.chars().next()
        && digits(&word) == digits(option))
    .then_some((i, "label_typo"))
}

/// Levenshtein distance: the insertions, deletions, and replacements between two texts.
fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.chars().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let replace = diagonal + usize::from(x != *y);
            diagonal = row[j + 1];
            row[j + 1] = replace.min(row[j] + 1).min(diagonal + 1);
        }
    }
    row[b.len()]
}

/// `item`'s label for `qid` if it is a valid one, as text that is equal for equal labels.
fn label_key(item: &DataItem, qid: &str, q: &Question) -> Option<String> {
    let raw = item.ground_truth.as_ref()?.get(qid)?;
    let Label::Known(value) = read_label(q, raw) else {
        return None;
    };
    Some(match value {
        Value::String(s) => s,
        Value::Array(list) => {
            let labels: BTreeSet<String> = list.iter().map(Value::to_string).collect();
            labels.into_iter().collect::<Vec<_>>().join(" + ")
        }
        other => other.to_string(),
    })
}

/// A column of the metadata, or of a structured text, where the splitter looks for groups too.
fn column_value<'i>(item: &'i DataItem, column: &str) -> Option<&'i Value> {
    let value = item.metadata.get(column).or_else(|| item.state.get(column));
    value.filter(|v| !v.is_null())
}

/// The cluster of each item. Texts that are equal once numbers and addresses are masked, near
/// duplicates, and rows with the same value in `group_col` share one. Uses the same clustering
/// algorithm as `dataset split`, without running full stratification or cloning items.
fn clusters(
    items: &[DataItem],
    group_col: Option<&str>,
    _questions: &Questions,
    opts: &DoctorOptions,
) -> Result<Vec<usize>> {
    compute_leakage_clusters(items, group_col, opts.dedup_sim, opts.seed)
}

// ---------------------------------------------------------------------------------------------
// Row repairs
// ---------------------------------------------------------------------------------------------

impl Repair {
    fn new(row: usize, id: &str, rule: &str, field: &str, before: Value, after: Value) -> Self {
        Self {
            row,
            id: id.to_string(),
            rule: rule.to_string(),
            field: field.to_string(),
            before,
            after,
            reason: None,
        }
    }

    /// A whole row taken out. The report keeps it in full.
    fn dropped(row: &Row, rule: &str) -> Self {
        let item = json!(row.item);
        Self::new(row.row, &row.item.id, rule, "row", item, Value::Null)
    }
}

/// What to do with a group of rows that have the same text and several labels for a question.
enum Verdict {
    Use(Value, &'static str),
    Drop,
    /// Nobody can tell: a person must look at `conflicts.jsonl`.
    Move,
}

impl Doctor<'_> {
    /// Repairs until a pass changes nothing, so that a second run on the output has nothing left
    /// to do.
    fn repair(&mut self, terminal: &mut Option<Terminal>) -> Result<()> {
        loop {
            let before = self.repairs.len();
            self.fix_values()?;
            self.drop_empty();
            if self.opts.drop_leaky_cols {
                self.move_leaky_columns()?;
            }
            self.resolve_conflicts(terminal)?;
            if self.repairs.len() == before {
                return Ok(());
            }
        }
    }

    /// The repairs that need no other row to agree: ids, text, and the form of the labels.
    fn fix_values(&mut self) -> Result<()> {
        self.fix_ids();
        self.fix_text()?;
        self.fix_labels();
        self.fix_score_base();
        Ok(())
    }

    fn fix_ids(&mut self) {
        let Self { rows, repairs, .. } = self;
        let mut used: HashSet<String> = rows.iter().map(|r| r.item.id.clone()).collect();
        let mut seen = HashSet::new();
        let mut last: HashMap<String, usize> = HashMap::new();
        for r in rows {
            let old = r.item.id.clone();
            if seen.insert(old.clone()) {
                continue;
            }
            let n = last.entry(old.clone()).or_default();
            let new = loop {
                *n += 1;
                let id = format!("{old}#{n}");
                if used.insert(id.clone()) {
                    break id;
                }
            };
            repairs.push(Repair::new(
                r.row,
                &new,
                "duplicate_id",
                "id",
                old.into(),
                new.clone().into(),
            ));
            r.item.id = new;
        }
    }

    fn fix_text(&mut self) -> Result<()> {
        let next = |text: &str| {
            TEXT_RULES
                .iter()
                .find_map(|(rule, fix)| Some((*rule, fix(text)?)))
        };
        let clean = |text: &str| {
            let mut text = text.to_string();
            while let Some((_, after)) = next(&text) {
                text = after;
            }
            text
        };
        let Self { rows, repairs, .. } = self;
        for r in rows {
            let (row, old) = (r.row, r.counted_state());
            let DataItem { id, state, .. } = &mut r.item;
            each_text(state, "state", &mut |field, value| {
                let Value::String(text) = value else { return };
                while let Some((rule, after)) = next(text) {
                    let (before, shown) = difference(text, &after);
                    repairs.push(Repair::new(row, id, rule, field, before, shown));
                    *text = after;
                }
            });
            r.move_offsets(old, &clean)?;
        }
        Ok(())
    }

    fn fix_labels(&mut self) {
        let Self {
            rows,
            repairs,
            questions,
            ..
        } = self;
        for Row { row, item } in rows {
            let Some(labels) = item.ground_truth.as_mut() else {
                continue;
            };
            for (qid, q) in *questions {
                // An import without a schema calls the one label `default`.
                if questions.len() == 1
                    && !labels.contains_key(qid)
                    && let Some(label) = labels.remove("default")
                {
                    let field = format!("ground_truth.{qid}");
                    repairs.push(Repair::new(
                        *row,
                        &item.id,
                        "label_key",
                        &field,
                        "default".into(),
                        json!(qid),
                    ));
                    labels.insert(qid.clone(), label);
                }
                let Some(raw) = labels.get(qid) else { continue };
                let (rule, after) = match read_label(q, raw) {
                    Label::Missing => ("label_placeholder", Value::Null),
                    Label::Known(v) => ("label_form", v),
                    Label::Repaired(v, rule) => (rule, v),
                    Label::Unknown => continue,
                };
                let before = match &after {
                    Value::Null => labels.remove(qid),
                    label => labels.insert(qid.clone(), label.clone()),
                };
                let before = before.unwrap_or_default();
                if before != after {
                    let field = format!("ground_truth.{qid}");
                    repairs.push(Repair::new(*row, &item.id, rule, &field, before, after));
                }
            }
            let given = labels.clone();
            // `check_labels` reports the labels that this leaves, because they fit no path.
            if label_nodes(labels, questions).is_err() {
                for (qid, label) in given {
                    if questions.contains_key(&qid) && !labels.contains_key(&qid) {
                        let field = format!("ground_truth.{qid}");
                        let rule = "label_off_path";
                        repairs.push(Repair::new(
                            *row,
                            &item.id,
                            rule,
                            &field,
                            label,
                            Value::Null,
                        ));
                    }
                }
            }
            if labels.is_empty() {
                item.ground_truth = None;
            }
        }
    }

    /// The numeric labels of a score question.
    fn scores(&self, qid: &str) -> Vec<(usize, f64)> {
        let score = |r: &Row| r.item.ground_truth.as_ref()?.get(qid)?.as_f64();
        let rows = self.rows.iter().enumerate();
        rows.filter_map(|(i, r)| Some((i, score(r)?))).collect()
    }

    /// Scores that count from 1 go down by 1, with proof only: every label is in 1..=N on N
    /// levels, and N, which cannot count from 0, is there more often than a slip would put it.
    fn fix_score_base(&mut self) {
        for (qid, q) in self
            .questions
            .iter()
            .filter(|(_, q)| q.qtype == QuestionType::Score)
        {
            let levels = q.render_options().len() as f64;
            let scores = self.scores(qid);
            let top = scores.iter().filter(|(_, v)| *v == levels).count();
            let in_range = scores.iter().all(|(_, v)| (1.0..=levels).contains(v));
            if top * 50 < scores.len() || !in_range {
                continue;
            }
            for (i, v) in scores {
                let Row { row, item } = &mut self.rows[i];
                let shifted = if v.fract() == 0.0 {
                    json!(v as i64 - 1)
                } else {
                    json!(v - 1.0)
                };
                let field = format!("ground_truth.{qid}");
                if let Some(label) = item.ground_truth.as_mut().and_then(|gt| gt.get_mut(qid)) {
                    let before = std::mem::replace(label, shifted.clone());
                    self.repairs.push(Repair::new(
                        *row,
                        &item.id,
                        "score_offset",
                        &field,
                        before,
                        shifted,
                    ));
                }
            }
        }
    }

    /// Takes out the rows at these places, each by its rule.
    fn drop_rows(&mut self, out: &BTreeMap<usize, &str>) {
        let Self { rows, repairs, .. } = self;
        let mut i = 0;
        rows.retain(|r| {
            let rule = out.get(&i);
            i += 1;
            repairs.extend(rule.map(|rule| Repair::dropped(r, rule)));
            rule.is_none()
        });
    }

    /// Drops the rows without text: every value is blank, or the only values left are ones such
    /// as a channel and a language. If more than a tenth of the rows are like that, their text is
    /// optional, and they stay.
    fn drop_empty(&mut self) {
        let blank_rows = self.rows.iter().enumerate();
        let blank_rows = blank_rows.filter(|(_, r)| blank(&r.item.state));
        let mut out: BTreeMap<usize, &str> = blank_rows.map(|(i, _)| (i, "empty_state")).collect();
        let (_, no_prose) = self.without_prose();
        let bare = no_prose.iter().filter(|(_, words)| !words);
        let bare: Vec<usize> = bare.map(|&(i, _)| i).collect();
        if bare.len() <= usize::max(2, self.rows.len() / 10) {
            out.extend(bare.into_iter().map(|i| (i, "empty_state")));
        }
        self.drop_rows(&out);
    }

    /// The columns that hold text rather than categories, and the rows that have a value in none
    /// of them, each with whether it has words of its own elsewhere, such as in a subject line.
    fn without_prose(&self) -> (Vec<String>, Vec<(usize, bool)>) {
        let states = || {
            let rows = self.rows.iter().enumerate();
            rows.filter_map(|(i, r)| Some((i, r.item.state.as_object()?)))
        };
        let mut columns: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
        for (key, value) in states().flat_map(|(_, state)| state) {
            if let Some(text) = value.as_str().filter(|s| !s.trim().is_empty()) {
                let (rows, tokens) = columns.entry(key).or_default();
                *rows += 1;
                *tokens += estimate_tokens(text);
            }
        }
        // About four words or more in the mean.
        columns.retain(|_, (rows, tokens)| *tokens >= 6 * *rows);
        if columns.is_empty() {
            return Default::default();
        }
        let mut rows_with: HashMap<(&str, String), usize> = HashMap::new();
        for (key, value) in states().flat_map(|(_, state)| state) {
            if !columns.contains_key(key.as_str()) {
                *rows_with.entry((key, value.to_string())).or_default() += 1;
            }
        }
        // No other row has it, and it is not a number, an id, or a time.
        let own_words = |(key, value): (&String, &Value)| {
            let words = match value {
                Value::String(s) => {
                    let digit = |c: char| c.is_ascii_digit();
                    let id_or_time = s.is_ascii() && !s.trim().contains(' ') && s.contains(digit);
                    s.contains(char::is_alphabetic) && !id_or_time
                }
                Value::Array(_) | Value::Object(_) => !blank(value),
                _ => false,
            };
            words && rows_with.get(&(key.as_str(), value.to_string())) == Some(&1)
        };
        let rows = states()
            .filter(|(_, state)| {
                !state.values().all(blank)
                    && columns.keys().all(|key| state.get(*key).is_none_or(blank))
            })
            .map(|(i, state)| (i, state.iter().any(own_words)))
            .collect();
        (columns.into_keys().map(String::from).collect(), rows)
    }

    /// The columns with the name of a taxonomy's node and none of its labels, such as a number of
    /// `cards`, each with that node.
    fn inputs_named_like_nodes<'m>(
        &self,
        rows: impl Iterator<Item = &'m Map<String, Value>>,
    ) -> BTreeMap<String, String> {
        let columns = node_columns(rows, self.questions, |id, _, value| {
            !matches!(read_label(&self.questions[id], value), Label::Unknown)
        });
        let columns = columns.into_iter();
        let inputs = columns.filter(|(_, (_, labels))| *labels == Some(false));
        inputs.map(|(column, (node, _))| (column, node)).collect()
    }

    /// The columns of the model's text that are named like a label.
    fn label_columns(&self) -> BTreeMap<String, Vec<&str>> {
        let states = self.rows.iter().filter_map(|r| r.item.state.as_object());
        let inputs = self.inputs_named_like_nodes(states);
        let names_label = |key: &str| {
            if inputs.contains_key(key) {
                return false;
            }
            let key = key.to_lowercase();
            let prefixes = ["gt_", "gt:", "label_", "label:", "target_", "target:"];
            let bare = prefixes
                .iter()
                .find_map(|p| key.strip_prefix(p))
                .unwrap_or(&key);
            matches!(key.as_str(), "label" | "target" | "ground_truth")
                || self.questions.keys().any(|qid| qid.to_lowercase() == bare)
        };
        let mut found: BTreeMap<String, Vec<&str>> = BTreeMap::new();
        for item in self.rows.iter().map(|r| &r.item) {
            for key in item.state.as_object().into_iter().flat_map(Map::keys) {
                if names_label(key) {
                    found.entry(key.clone()).or_default().push(&item.id);
                }
            }
        }
        found
    }

    /// `--drop-leaky-cols`: moves the columns that are named like a label, or that predict one
    /// almost perfectly, to the metadata.
    fn move_leaky_columns(&mut self) -> Result<()> {
        let mut leaky: BTreeSet<String> = self.label_columns().into_keys().collect();
        let leaks = |findings: Vec<DoctorFinding>| {
            findings.iter().any(|f| f.code == "HIGH_STATE_TARGET_NMI")
        };
        let items: Vec<DataItem> = self.rows.iter().map(|r| r.item.clone()).collect();
        if leaks(self.verify(&items)?) {
            let states = items.iter().filter_map(|i| i.state.as_object());
            let columns: BTreeSet<String> = states.flat_map(Map::keys).cloned().collect();
            for column in columns.difference(&leaky.clone()) {
                // One column at a time tells which one it is.
                let mut alone = items.clone();
                for item in &mut alone {
                    item.state = json!({ column: item.state.get(column) });
                }
                if leaks(self.verify(&alone)?) {
                    leaky.insert(column.clone());
                }
            }
        }
        for r in &mut self.rows {
            let old = r.counted_state();
            let Row { row, item } = r;
            for column in &leaky {
                let state = item.state.as_object_mut();
                let Some(value) = state.and_then(|s| s.shift_remove(column)) else {
                    continue;
                };
                let field = format!("state.{column}");
                let taken = item.metadata.contains_key(column);
                let key = if taken { field.clone() } else { column.clone() };
                item.metadata.insert(key, value.clone());
                self.repairs.push(Repair::new(
                    *row,
                    &item.id,
                    "leaky_column",
                    &field,
                    value,
                    Value::Null,
                ));
            }
            r.move_offsets(old, &|text| text.to_string())?;
        }
        Ok(())
    }

    /// Rows with the same text and different labels: the policy decides, or a person does.
    fn resolve_conflicts(&mut self, terminal: &mut Option<Terminal>) -> Result<()> {
        let mut by_text: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (i, r) in self.rows.iter().enumerate() {
            by_text
                .entry(normalize_state_for_leakage(&r.item.state_text()))
                .or_default()
                .push(i);
        }
        let mut groups: Vec<Vec<usize>> = by_text.into_values().filter(|g| g.len() > 1).collect();
        groups.sort();
        let mut out: BTreeMap<usize, &str> = BTreeMap::new();
        for group in groups {
            let disputed = self.disputed(&group);
            if disputed.is_empty() {
                continue;
            }
            let mut verdicts = Vec::new();
            for (qid, labels) in &disputed {
                verdicts.push((qid, self.judge(qid, labels, terminal)?));
            }
            if verdicts.iter().any(|(_, v)| matches!(v, Verdict::Drop)) {
                out.extend(group.iter().map(|&i| (i, "conflict_dropped")));
            } else if verdicts.iter().any(|(_, v)| matches!(v, Verdict::Move)) {
                self.review(&group, &disputed, "exact", "moved");
                out.extend(group.iter().map(|&i| (i, "conflict_moved")));
            } else {
                for (qid, verdict) in verdicts {
                    let Verdict::Use(value, rule) = verdict else {
                        continue;
                    };
                    for &i in disputed[qid].values().flatten() {
                        let Row { row, item } = &mut self.rows[i];
                        let Some(label) = item.ground_truth.as_mut().and_then(|gt| gt.get_mut(qid))
                        else {
                            continue;
                        };
                        if *label != value {
                            let before = std::mem::replace(label, value.clone());
                            let field = format!("ground_truth.{qid}");
                            self.repairs.push(Repair::new(
                                *row,
                                &item.id,
                                rule,
                                &field,
                                before,
                                value.clone(),
                            ));
                        }
                    }
                }
            }
        }
        self.drop_rows(&out);
        Ok(())
    }

    /// Per question, the different labels that the rows of a group have, with the rows of each.
    fn disputed(&self, group: &[usize]) -> BTreeMap<String, BTreeMap<String, Vec<usize>>> {
        let mut disputed = BTreeMap::new();
        for (qid, q) in self.questions {
            let mut labels: BTreeMap<String, Vec<usize>> = BTreeMap::new();
            for &i in group {
                if let Some(label) = label_key(&self.rows[i].item, qid, q) {
                    labels.entry(label).or_default().push(i);
                }
            }
            if labels.len() > 1 {
                disputed.insert(qid.clone(), labels);
            }
        }
        disputed
    }

    /// Adds the rows of a group to `conflicts.jsonl`, each with what it contradicts.
    fn review(
        &mut self,
        group: &[usize],
        disputed: &BTreeMap<String, BTreeMap<String, Vec<usize>>>,
        kind: &str,
        status: &str,
    ) {
        let last = self
            .conflicts
            .last()
            .and_then(|c| c.metadata["conflict"]["group"].as_u64());
        let labels: BTreeMap<&String, Vec<&String>> = disputed
            .iter()
            .map(|(qid, labels)| (qid, labels.keys().collect()))
            .collect();
        for &i in group {
            let mut item = self.rows[i].item.clone();
            let conflict = json!({
                "group": last.unwrap_or(0) + 1,
                "duplicates": kind,
                "labels": labels,
                "status": status,
            });
            item.metadata.insert("conflict".into(), conflict);
            self.conflicts.push(item);
        }
    }

    /// Decides one question of a group of rows with the same text.
    fn judge(
        &self,
        qid: &str,
        labels: &BTreeMap<String, Vec<usize>>,
        terminal: &mut Option<Terminal>,
    ) -> Result<Verdict> {
        // The first row with the label at place `n` holds its value.
        let label = |n: usize| {
            let row = labels.values().nth(n).and_then(|rows| rows.first());
            let labels = row.and_then(|&i| self.rows[i].item.ground_truth.as_ref());
            labels
                .and_then(|gt| gt.get(qid))
                .cloned()
                .unwrap_or_default()
        };
        if let Some((input, output)) = terminal {
            let text = labels
                .values()
                .flatten()
                .next()
                .map(|&i| self.rows[i].item.preview_text(300));
            writeln!(
                output,
                "\nOne text has {} labels for '{qid}':\n  {}",
                labels.len(),
                clean(&text.unwrap_or_default())
            )?;
            for (n, (label, rows)) in labels.iter().enumerate() {
                let ids: Vec<&str> = rows
                    .iter()
                    .map(|&i| self.rows[i].item.id.as_str())
                    .collect();
                let (label, ids) = (clean(label), clean(&ids.join(", ")));
                writeln!(output, "  {}) {label}  ({ids})", n + 1)?;
            }
            let numbers = (1..=labels.len()).map(|n| n.to_string());
            let valid: Vec<String> = numbers.chain(["d".into(), "s".into()]).collect();
            let prompt = format!(
                "[1-{}] use that label, [d]rop the rows, [s]kip to conflicts.jsonl:",
                labels.len()
            );
            return Ok(match ask(input, output, &prompt, &valid)?.as_deref() {
                Some("d") => Verdict::Drop,
                None | Some("s") => Verdict::Move,
                Some(n) => Verdict::Use(label(n.parse::<usize>()? - 1), "conflict_answered"),
            });
        }
        let (rule, ranks): (_, Option<Vec<i64>>) = match self.opts.resolve_conflicts {
            None => return Ok(Verdict::Move),
            Some(ConflictPolicy::Drop) => return Ok(Verdict::Drop),
            Some(ConflictPolicy::Majority) => {
                let count = |rows: &Vec<usize>| Some(rows.len() as i64);
                ("conflict_majority", labels.values().map(count).collect())
            }
            Some(ConflictPolicy::Newest) => {
                let time = |&i: &usize| match &self.opts.time_col {
                    Some(column) => {
                        column_value(&self.rows[i].item, column).and_then(parse_time_ms)
                    }
                    None => Some((i as i64, true)),
                };
                let times: Option<Vec<(i64, bool)>> = labels.values().flatten().map(time).collect();
                let kinds: BTreeSet<bool> = times.iter().flatten().map(|t| t.1).collect();
                let newest = |rows: &Vec<usize>| Some(rows.iter().filter_map(time).max()?.0);
                let ranks: Option<Vec<i64>> = labels.values().map(newest).collect();
                // A row without a time could be the newest one. So could one whose time does not
                // name its offset from UTC, beside one that does. Then nobody can tell.
                let ranks = ranks.filter(|_| kinds.len() == 1);
                ("conflict_newest", ranks)
            }
        };
        let ranks = ranks.unwrap_or_default();
        // The label above all others. A tie has none.
        let best =
            (0..ranks.len()).find(|&n| (0..ranks.len()).all(|m| m == n || ranks[n] > ranks[m]));
        Ok(best.map_or(Verdict::Move, |n| Verdict::Use(label(n), rule)))
    }

    /// The suspects that `--drop-label-errors` drops, and the ones a person judges.
    fn judge_suspects(
        &mut self,
        suspects: &mut [SuspectedLabel],
        terminal: &mut Option<Terminal>,
    ) -> Result<()> {
        let total = suspects.len();
        for (n, suspect) in suspects.iter_mut().enumerate() {
            let Some(at) = self.rows.iter().position(|r| r.item.id == suspect.id) else {
                continue;
            };
            let below = self
                .opts
                .drop_label_errors
                .is_some_and(|t| suspect.label_quality_score < t);
            let answer = match terminal {
                _ if below => Some("d".to_string()),
                Some((input, output)) => {
                    writeln!(
                        output,
                        "\nSuspect {} of {total}: {}, question '{}'\n  {}\n  given: {} (p={:.2}), suggested: {} (p={:.2})",
                        n + 1,
                        clean(&suspect.id),
                        suspect.question,
                        clean(&self.rows[at].item.preview_text(300)),
                        suspect.given_label,
                        suspect.self_confidence,
                        suspect.suggested_label,
                        suspect.suggested_prob,
                    )?;
                    let valid = ["k", "a", "d", "s"].map(String::from);
                    ask(
                        input,
                        output,
                        "[k]eep / [a]ccept suggested / [d]rop / [s]kip:",
                        &valid,
                    )?
                }
                None => None,
            };
            let decision = match answer.as_deref() {
                Some("k") => "kept",
                Some("a") => "accepted",
                Some("d") => "dropped",
                _ => continue,
            };
            suspect.decision = Some(decision.into());
            if decision == "kept" {
                continue;
            }
            let Row { row, item } = &mut self.rows[at];
            let labels = item.ground_truth.get_or_insert_default();
            let mut others = labels.keys().filter(|qid| **qid != suspect.question);
            let (rule, before, after) = if decision == "accepted" {
                let label = suspect.suggested_value.clone();
                let before = labels.insert(suspect.question.clone(), label.clone());
                ("label_error_accepted", before, label)
            } else if others.any(|qid| self.questions.contains_key(qid)) {
                // The answers to the other questions can still be right.
                let before = labels.remove(&suspect.question);
                ("label_error_dropped", before, Value::Null)
            } else {
                let row = self.rows.remove(at);
                self.repairs
                    .push(Repair::dropped(&row, "label_error_dropped"));
                continue;
            };
            let field = format!("ground_truth.{}", suspect.question);
            let before = before.unwrap_or_default();
            self.repairs
                .push(Repair::new(*row, &item.id, rule, &field, before, after));
        }
        Ok(())
    }
}

/// Asks until the answer is one of `valid`. `None` when the input ends.
fn ask(
    input: &mut dyn BufRead,
    output: &mut dyn Write,
    prompt: &str,
    valid: &[String],
) -> Result<Option<String>> {
    loop {
        write!(output, "{prompt} ")?;
        output.flush()?;
        let mut line = String::new();
        if input.read_line(&mut line)? == 0 {
            return Ok(None);
        }
        let answer = line.trim().to_lowercase();
        if valid.contains(&answer) {
            return Ok(Some(answer));
        }
        writeln!(output, "Please answer {}.", valid.join(", "))?;
    }
}

// ---------------------------------------------------------------------------------------------
// Findings
// ---------------------------------------------------------------------------------------------

/// A flaw that `--fix` leaves for you.
fn finding<'r>(
    code: &str,
    severity: CheckSeverity,
    rows: usize,
    message: String,
    remedy: impl Into<Option<&'r str>>,
    sample_ids: Vec<String>,
) -> DoctorFinding {
    DoctorFinding {
        code: code.into(),
        severity,
        rows,
        message,
        remedy: remedy.into().map(String::from),
        fixable: false,
        fixed: false,
        sample_ids,
    }
}

fn first_five<S: ToString>(ids: impl IntoIterator<Item = S>) -> Vec<String> {
    ids.into_iter().take(5).map(|id| id.to_string()).collect()
}

/// One finding per rule, and per question for the rules about labels.
fn findings_of(repairs: &[Repair]) -> Vec<DoctorFinding> {
    let mut found = Vec::new();
    for (rule, code, severity, flaw, repair) in RULES {
        let mut by_question: BTreeMap<Option<&str>, Vec<&Repair>> = BTreeMap::new();
        for r in repairs.iter().filter(|r| r.rule == rule) {
            let question = r
                .field
                .strip_prefix("ground_truth.")
                .filter(|_| rule.contains("label") || rule.contains("score"));
            by_question.entry(question).or_default().push(r);
        }
        for (question, repairs) in by_question {
            let rows: BTreeSet<usize> = repairs.iter().map(|r| r.row).collect();
            let ids = repairs.iter().map(|r| {
                if r.id.is_empty() {
                    format!("row {}", r.row)
                } else {
                    r.id.clone()
                }
            });
            let about = question
                .map(|q| format!("Question '{q}': "))
                .unwrap_or_default();
            let why = repairs.iter().find_map(|r| r.reason.as_ref());
            let why = why.map(|w| format!(" ({w})")).unwrap_or_default();
            found.push(DoctorFinding {
                fixable: true,
                ..finding(
                    code,
                    severity,
                    rows.len(),
                    format!("{about}{flaw}{why}"),
                    repair,
                    first_five(ids),
                )
            });
        }
    }
    found
}

fn label_mappings(repairs: &[Repair]) -> Vec<LabelMapping> {
    let mut mappings: Vec<LabelMapping> = Vec::new();
    for r in repairs
        .iter()
        .filter(|r| r.rule == "label_spelling" || r.rule == "label_typo")
    {
        let question = r.field.trim_start_matches("ground_truth.");
        match mappings
            .iter_mut()
            .find(|m| m.question == question && m.from == r.before)
        {
            Some(m) => m.rows += 1,
            None => mappings.push(LabelMapping {
                question: question.into(),
                from: r.before.clone(),
                to: r.after.clone(),
                rule: r.rule.clone(),
                rows: 1,
            }),
        }
    }
    mappings
}

impl Doctor<'_> {
    /// `dataset verify`'s findings about `items`, without the ones the doctor makes itself.
    fn verify(&self, items: &[DataItem]) -> Result<Vec<DoctorFinding>> {
        let lists = |i: &DataItem| {
            i.ground_truth
                .iter()
                .flat_map(|gt| gt.values())
                .any(Value::is_array)
        };
        let config = DatasetVerifyConfig {
            checkpoint: self
                .opts
                .model
                .as_ref()
                .map_or(Checkpoint::English, |m| m.family),
            chunk_strategy: self.opts.chunk_strategy.unwrap_or_default(),
            multi_label: items.iter().any(lists),
            dedup_sim: self.opts.dedup_sim,
            ..DatasetVerifyConfig::default()
        };
        let report = DatasetVerifier::verify_slice(&config, "dataset", items, self.questions)?;
        let own = [
            "DUPLICATE_ITEM_IDS",
            "EMPTY_STATE_TEXT",
            "ORPHAN_GROUND_TRUTH_KEY",
            "OOV_CHOICE_LABEL",
            "MALFORMED_TARGET_VALUE",
            "SCORE_ONE_INDEXED",
            "SCORE_OUT_OF_RANGE",
            "CONFLICTING_DUPLICATE_LABELS",
            "TARGET_KEY_IN_STATE",
        ];
        let others = report
            .findings
            .into_iter()
            .filter(|f| !own.contains(&f.code.as_str()));
        Ok(others
            .map(|f| {
                finding(
                    &f.code,
                    f.severity,
                    0,
                    f.message,
                    f.remediation.as_deref(),
                    f.sample_ids,
                )
            })
            .collect())
    }

    /// What is left to report about the repaired rows. `items` are the rows as the models read
    /// them.
    fn check(&mut self, items: &[DataItem], truncation: Option<&TruncationAudit>) -> Result<()> {
        let mut found = Vec::new();
        self.check_labels(&mut found);
        if !self.opts.drop_leaky_cols {
            for (column, ids) in self.label_columns() {
                found.push(finding(
                    "TARGET_KEY_IN_STATE",
                    Fail,
                    ids.len(),
                    format!("The model reads the column '{column}', which is named like a label"),
                    "`--fix --drop-leaky-cols` moves it to `metadata`, which the model does not read",
                    first_five(ids),
                ));
            }
        }

        let lost = self
            .rows
            .iter()
            .filter(|r| r.item.state_text().contains(char::REPLACEMENT_CHARACTER));
        let lost: Vec<&str> = lost.map(|r| r.item.id.as_str()).collect();
        if !lost.is_empty() {
            found.push(finding(
                "LOST_CHARACTERS",
                Warn,
                lost.len(),
                "The text has U+FFFD characters: another program lost what was there".into(),
                "export these rows again from their source",
                first_five(lost),
            ));
        }

        let (columns, bare) = self.without_prose();
        if !bare.is_empty() {
            let ids = bare.iter().map(|&(i, _)| self.rows[i].item.id.as_str());
            found.push(finding(
                "NO_TEXT_IN_TEXT_COLUMN",
                Warn,
                bare.len(),
                format!(
                    "Rows have only short values, and nothing in {}, where other rows have their text",
                    columns.join(", ")
                ),
                "keep them if that text is optional, else drop them",
                first_five(ids),
            ));
        }

        let mut texts = HashSet::new();
        let copies = self
            .rows
            .iter()
            .filter(|r| !texts.insert(normalize_state_for_leakage(&r.item.state_text())));
        let copies: Vec<&str> = copies.map(|r| r.item.id.as_str()).collect();
        if !copies.is_empty() {
            found.push(finding(
                "EXACT_DUPLICATES",
                Warn,
                copies.len(),
                "Rows repeat the text of an earlier row, with the same labels".into(),
                "`dataset split` keeps them in one split, and its `--dedup-action drop-exact` drops them",
                first_five(copies),
            ));
        }

        let mut near: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, cluster) in clusters(items, None, self.questions, self.opts)?
            .into_iter()
            .enumerate()
        {
            near.entry(cluster).or_default().push(i);
        }
        let mut ids = Vec::new();
        for group in near.into_values().filter(|g| g.len() > 1) {
            let disputed = self.disputed(&group);
            if !disputed.is_empty() {
                ids.extend(group.iter().map(|&i| self.rows[i].item.id.clone()));
                self.review(&group, &disputed, "near", "kept");
            }
        }
        if !ids.is_empty() {
            found.push(finding(
                "NEAR_DUPLICATE_CONFLICT",
                Warn,
                ids.len(),
                "Almost the same text has different labels. It can be right, so the rows stay"
                    .into(),
                "compare them: `--fix` or `--report-dir` lists them in conflicts.jsonl, with the status `kept`",
                first_five(ids),
            ));
        }

        let audited = ["STATE_TRUNCATION_DETECTED", "TRUNCATION_LABEL_COLLISION"];
        let verified = self.verify(items)?.into_iter();
        // Without a model, its token counts are about a model that you may not use.
        let no_model = self.opts.model.is_none();
        let budget = [
            "OPTION_EXCEEDS_48_TOKENS",
            "HEAD_BUDGET_TOURNAMENT_FALLBACK",
        ];
        found.extend(verified.filter(|f| {
            let code = f.code.as_str();
            !(audited.contains(&code) && (no_model || truncation.is_some()))
                && !(budget.contains(&code) && no_model)
        }));
        found.extend(truncation.into_iter().flat_map(|t| t.findings(items.len())));
        self.findings.append(&mut found);
        Ok(())
    }

    /// Labels that no rule could repair.
    fn check_labels(&self, found: &mut Vec<DoctorFinding>) {
        let mut orphans: BTreeMap<&String, Vec<&str>> = BTreeMap::new();
        for item in self.rows.iter().map(|r| &r.item) {
            for key in item.ground_truth.iter().flat_map(|gt| gt.keys()) {
                if !self.questions.contains_key(key) {
                    orphans.entry(key).or_default().push(&item.id);
                }
            }
        }
        let qids: Vec<String> = self.questions.keys().cloned().collect();
        for (key, ids) in orphans {
            let near = nearest(key, &qids).map(|(i, _)| qids[i].as_str());
            let (message, remedy) = if is_path_label(key, self.questions) {
                (
                    format!("The labels under '{key}' are no path through the taxonomy"),
                    "write each one as a path of options (`cards/lost_or_stolen`), or as one label per level"
                        .to_string(),
                )
            } else if key == "default" {
                (
                    "The `label` column does not say which question it answers".to_string(),
                    "name it: `--label-map <question>=label`".to_string(),
                )
            } else {
                (
                    format!("The schema has no question '{key}', but rows have a label for it"),
                    format!(
                        "map the column to a question with `--label-map {}=<column>`, or add the question to the schema",
                        near.unwrap_or("<question>")
                    ),
                )
            };
            found.push(finding(
                "ORPHAN_GROUND_TRUTH_KEY",
                Warn,
                ids.len(),
                message,
                remedy.as_str(),
                first_five(ids),
            ));
        }

        for (qid, q) in self.questions {
            let mut unknown: BTreeMap<String, usize> = BTreeMap::new();
            let mut ids = Vec::new();
            for item in self.rows.iter().map(|r| &r.item) {
                let label = item.ground_truth.as_ref().and_then(|gt| gt.get(qid));
                if let Some(label) = label.filter(|l| matches!(read_label(q, l), Label::Unknown)) {
                    *unknown.entry(label.to_string()).or_default() += 1;
                    ids.push(&item.id);
                }
            }
            if !unknown.is_empty() {
                let numbers = q.qtype == QuestionType::Choice
                    && unknown
                        .keys()
                        .all(|l| l.trim_matches('"').trim().parse::<usize>().is_ok());
                let mut labels: Vec<(String, usize)> = unknown.into_iter().collect();
                labels.sort_by_key(|(_, rows)| std::cmp::Reverse(*rows));
                let more = labels.len().saturating_sub(8);
                let labels: Vec<String> = labels
                    .into_iter()
                    .take(8)
                    .map(|(l, rows)| format!("{l} ({rows})"))
                    .collect();
                let more = if more > 0 {
                    format!(", and {more} more")
                } else {
                    String::new()
                };
                let (code, remedy) = match q.qtype {
                    QuestionType::Choice if numbers => (
                        "OOV_CHOICE_LABEL",
                        format!(
                            "if they number the options from 0, run `lemmata dataset import --int-labels-from-schema`. Else map each one: `--value-map {qid}:<label>=<option>`"
                        ),
                    ),
                    QuestionType::Choice => (
                        "OOV_CHOICE_LABEL",
                        format!(
                            "map each one with `lemmata dataset import --value-map {qid}:<label>=<option>`, or add it to the schema"
                        ),
                    ),
                    _ => (
                        "MALFORMED_TARGET_VALUE",
                        format!(
                            "correct them, or map each one with `lemmata dataset import --value-map {qid}:<label>=<value>`. Other commands skip such rows"
                        ),
                    ),
                };
                found.push(finding(
                    code,
                    Fail,
                    ids.len(),
                    format!(
                        "Question '{qid}': labels are not options and not close to one: {}{more}",
                        labels.join(", ")
                    ),
                    remedy.as_str(),
                    first_five(ids),
                ));
            }

            if q.qtype != QuestionType::Score {
                continue;
            }
            let levels = q.render_options().len() as f64;
            let scores = self.scores(qid);
            let outside: Vec<&str> = scores
                .iter()
                .filter(|(_, v)| !(0.0..=levels - 1.0).contains(v))
                .map(|(i, _)| self.rows[*i].item.id.as_str())
                .collect();
            let no_zero = !scores.is_empty() && scores.iter().all(|(_, v)| *v >= 1.0);
            let from_one =
                "if the scores count from 1, run `lemmata dataset import --score-offset -1`";
            if !outside.is_empty() {
                let why = if no_zero {
                    ""
                } else {
                    ", and level 0 is in use"
                };
                found.push(finding(
                    "SCORE_OUT_OF_RANGE",
                    Fail,
                    outside.len(),
                    format!(
                        "Question '{qid}': scores are outside 0..={}{why}",
                        levels - 1.0
                    ),
                    no_zero.then_some(from_one).or(Some("correct them")),
                    first_five(outside),
                ));
            } else if no_zero {
                found.push(finding("SCORE_BASE_UNCLEAR", Warn, scores.len(), format!("Question '{qid}': no row has level 0, and none has {levels}, so the scores may count from 0 or from 1"), from_one, Vec::new()));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Truncation
// ---------------------------------------------------------------------------------------------

/// Counts the tokens of every text with the model's tokenizer, and compares them with the room
/// that each question leaves in the model's window. The inner `Err` says why it cannot.
fn audit_truncation(
    spec: &ModelSpec,
    items: &[DataItem],
    questions: &Questions,
    strategy: Option<ChunkStrategy>,
) -> Result<Result<(TruncationAudit, Option<TextLengthSummary>), String>> {
    let name = spec.display_model_id();
    if spec.family == Checkpoint::AutoRoute {
        return Ok(Err("route picks a model for each text, so its truncation is not checked. Name one model with --checkpoint.".into()));
    }
    let dir = spec.base_weights_dir();
    if !native::uses_native(spec.family, &dir) {
        return Ok(Err(format!(
            "The truncation audit needs the weights of {name}, and they are not installed. Token counts are estimates. Run `lemmata models download {}`.",
            spec.family
        )));
    }
    let model = native::shared_with_adapter(spec.family, &dir, spec.adapter_dir.as_deref())?;
    let tokenizer = tokenizer(spec)?.context("The model has no tokenizer.json")?;
    let encode = |text: &str| -> Result<Vec<u32>> {
        let encoding = tokenizer
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!(e))?;
        Ok(encoding.get_ids().to_vec())
    };
    let tokens: Vec<Vec<u32>> = {
        use rayon::prelude::*;
        items
            .par_iter()
            .map(|item| encode(&item.state_text()))
            .collect::<Result<_>>()?
    };
    let strategy =
        strategy.unwrap_or_else(|| super::ClassifierConfig::with_model_spec(spec).chunk_strategy);

    let mut rooms = BTreeMap::new();
    let mut label_collisions = 0;
    for (qid, q) in questions {
        let room = model
            .max_len()
            .saturating_sub(prompt_tokens(&model, q, &encode)?);
        let cut = tokens.iter().filter(|t| t.len() > room).count();
        // What the model reads -> the labels, and the full texts, that it stands for.
        let mut seen: HashMap<_, (BTreeSet<String>, BTreeSet<&Vec<u32>>)> = HashMap::new();
        if cut > 0 {
            for (item, tokens) in items.iter().zip(&tokens) {
                if let Some(label) = label_key(item, qid, q) {
                    let (labels, texts) = seen
                        .entry(native::state_windows(tokens, room, strategy))
                        .or_default();
                    labels.insert(label);
                    texts.insert(tokens);
                }
            }
        }
        label_collisions += seen
            .values()
            .filter(|(labels, texts)| labels.len() > 1 && texts.len() > 1)
            .count();
        rooms.insert(
            qid.clone(),
            TextRoom {
                tokens: room,
                truncated_rows: cut,
                truncated_share: cut as f64 / items.len().max(1) as f64,
            },
        );
    }
    let mut lengths: Vec<usize> = tokens.iter().map(Vec::len).collect();
    lengths.sort_unstable();
    let tightest = rooms.values().map(|r| r.tokens).min();
    let summary = build_length_summary(&lengths, "tokens", Some(model.max_len()), tightest);
    let audit = TruncationAudit {
        model: name,
        max_len: model.max_len(),
        chunk_strategy: strategy,
        text_tokens_p50: percentile(&lengths, 0.5),
        text_tokens_p95: percentile(&lengths, 0.95),
        text_tokens_max: percentile(&lengths, 1.0),
        questions: rooms,
        label_collisions,
    };
    Ok(Ok((audit, summary)))
}

fn record_item_labels(
    counts: &mut BTreeMap<String, BTreeMap<String, usize>>,
    item: &DataItem,
    questions: &Questions,
) {
    for (qid, q) in questions {
        if let Some(label) = label_key(item, qid, q) {
            let entry = counts.entry(qid.clone()).or_default();
            for part in label.split(" + ") {
                let clean_part = part.trim_matches('"');
                *entry.entry(clean_part.to_string()).or_default() += 1;
            }
        }
    }
}

fn build_length_summary(
    sorted: &[usize],
    unit: &str,
    model_limit: Option<usize>,
    tightest_room: Option<usize>,
) -> Option<TextLengthSummary> {
    if sorted.is_empty() {
        return None;
    }
    let min = sorted[0];
    let max = *sorted.last().unwrap();
    let p50 = percentile(sorted, 0.5);
    let p95 = percentile(sorted, 0.95);
    let domain_max = model_limit.unwrap_or(0).max(max).max(1);
    let bin_width = domain_max.div_ceil(64).max(1);
    let mut bins: Vec<LengthBin> = Vec::new();
    for &len in sorted {
        let low = (len / bin_width) * bin_width;
        let high = (low + bin_width).max(low + 1);
        if let Some(last) = bins.last_mut()
            && last.low == low
            && last.high == high
        {
            last.count += 1;
        } else {
            bins.push(LengthBin {
                low,
                high,
                count: 1,
            });
        }
    }
    Some(TextLengthSummary {
        unit: unit.to_string(),
        rows: sorted.len(),
        min,
        p50,
        p95,
        max,
        model_limit,
        tightest_room,
        bins,
    })
}

fn build_length_summary_u32(
    sorted: &[u32],
    unit: &str,
    model_limit: Option<usize>,
    tightest_room: Option<usize>,
) -> Option<TextLengthSummary> {
    if sorted.is_empty() {
        return None;
    }
    let pct = |share: f64| -> usize {
        let at = (sorted.len().saturating_sub(1) as f64 * share).round() as usize;
        sorted.get(at).copied().unwrap_or(0) as usize
    };
    let min = sorted[0] as usize;
    let max = *sorted.last().unwrap() as usize;
    let p50 = pct(0.5);
    let p95 = pct(0.95);
    let domain_max = model_limit.unwrap_or(0).max(max).max(1);
    let bin_width = domain_max.div_ceil(64).max(1);
    let mut bins: Vec<LengthBin> = Vec::new();
    for &len_u32 in sorted {
        let len = len_u32 as usize;
        let low = (len / bin_width) * bin_width;
        let high = (low + bin_width).max(low + 1);
        if let Some(last) = bins.last_mut()
            && last.low == low
            && last.high == high
        {
            last.count += 1;
        } else {
            bins.push(LengthBin {
                low,
                high,
                count: 1,
            });
        }
    }
    Some(TextLengthSummary {
        unit: unit.to_string(),
        rows: sorted.len(),
        min,
        p50,
        p95,
        max,
        model_limit,
        tightest_room,
        bins,
    })
}

fn estimate_length_summary(
    items: &[DataItem],
    model_limit: Option<usize>,
) -> Option<TextLengthSummary> {
    if items.is_empty() {
        return None;
    }
    let mut lengths: Vec<usize> = items
        .par_iter()
        .map(|item| estimate_tokens(&item.state_text()))
        .collect();
    lengths.par_sort_unstable();
    build_length_summary(&lengths, "estimated_tokens", model_limit, None)
}

fn build_compare_split_labels(
    input_path: &Path,
    other_path: &Path,
    input_counts: &BTreeMap<String, BTreeMap<String, usize>>,
    other_counts: &BTreeMap<String, BTreeMap<String, usize>>,
    questions: &Questions,
) -> Option<SplitLabelSummary> {
    let mut per_question: BTreeMap<String, BTreeMap<String, Vec<usize>>> = BTreeMap::new();
    for qid in questions.keys() {
        let a = input_counts.get(qid);
        let b = other_counts.get(qid);
        let labels: BTreeSet<&String> = a
            .into_iter()
            .flat_map(BTreeMap::keys)
            .chain(b.into_iter().flat_map(BTreeMap::keys))
            .collect();
        if labels.is_empty() {
            continue;
        }
        let mut qmap = BTreeMap::new();
        for lbl in labels {
            let ca = a.and_then(|m| m.get(lbl)).copied().unwrap_or(0);
            let cb = b.and_then(|m| m.get(lbl)).copied().unwrap_or(0);
            qmap.insert(lbl.clone(), vec![ca, cb]);
        }
        per_question.insert(qid.clone(), qmap);
    }
    if per_question.is_empty() {
        return None;
    }
    let a_name = input_path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "Input".into());
    let b_name = other_path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "Compare".into());
    let split_names = if a_name == b_name {
        vec!["Input".into(), "Compare".into()]
    } else {
        vec![a_name, b_name]
    };
    Some(SplitLabelSummary {
        split_names,
        per_question,
        note: None,
    })
}

fn load_manifest_split_labels(
    opts: &DoctorOptions,
    input_sha: &str,
    output_sha: Option<&str>,
) -> Option<SplitLabelSummary> {
    let real = opts.file.canonicalize().ok()?;
    for (dir, path) in nearby_manifests(opts, &real) {
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        let Ok(manifest) = serde_json::from_slice::<Value>(&bytes) else {
            continue;
        };
        let src_sha = manifest["source_sha256"].as_str().unwrap_or_default();
        let matches_source =
            !src_sha.is_empty() && (src_sha == input_sha || output_sha == Some(src_sha));
        let mut matched_split: Option<String> = None;
        if let Some(splits) = manifest["splits"].as_object() {
            for (name, sp) in splits {
                let file = sp["file"].as_str().unwrap_or_default();
                let sp_sha = sp["sha256"].as_str().unwrap_or_default();
                if (!file.is_empty() && same_file(&dir.join(file), &opts.file))
                    || (!sp_sha.is_empty() && sp_sha == input_sha)
                {
                    matched_split = Some(name.clone());
                    break;
                }
            }
        }
        if !matches_source && matched_split.is_none() {
            continue;
        }
        let Some(pqs) = manifest["per_question_support"].as_object() else {
            continue;
        };
        let order = [
            ("train", "Train"),
            ("val", "Val"),
            ("cal", "Cal"),
            ("test", "Test"),
        ];
        let present: Vec<(&str, &str)> = order
            .into_iter()
            .filter(|(k, _)| {
                manifest["splits"]
                    .as_object()
                    .is_some_and(|s| s.contains_key(*k))
            })
            .collect();
        if present.len() < 2 {
            continue;
        }
        let mut per_question: BTreeMap<String, BTreeMap<String, Vec<usize>>> = BTreeMap::new();
        for (qid, lbls_val) in pqs {
            let Some(lbls) = lbls_val.as_object() else {
                continue;
            };
            let mut qmap = BTreeMap::new();
            for (lbl, sp_counts) in lbls {
                let counts: Vec<usize> = present
                    .iter()
                    .map(|(k, _)| sp_counts.get(*k).and_then(Value::as_u64).unwrap_or(0) as usize)
                    .collect();
                qmap.insert(lbl.clone(), counts);
            }
            if !qmap.is_empty() {
                per_question.insert(qid.clone(), qmap);
            }
        }
        if per_question.is_empty() {
            continue;
        }
        let mut note_parts = Vec::new();
        if let Some(cal) = manifest["splits"].get("cal")
            && let Some(items) = cal["items"].as_u64()
        {
            let groups = cal["groups"].as_u64();
            match groups {
                Some(g) => note_parts.push(format!(
                    "Calibration split has {items} rows across {g} distinct groups (related rows stay together in one split)."
                )),
                None => note_parts.push(format!("Calibration split has {items} rows.")),
            }
        }
        if let Some(ref sp_name) = matched_split {
            note_parts.push(format!(
                "Split counts come from {}; this run checked the {sp_name} split.",
                path.display()
            ));
        }
        let note = (!note_parts.is_empty()).then(|| note_parts.join(" "));
        return Some(SplitLabelSummary {
            split_names: present
                .iter()
                .map(|(_, disp)| (*disp).to_string())
                .collect(),
            per_question,
            note,
        });
    }
    None
}

fn percentile(sorted: &[usize], share: f64) -> usize {
    let at = (sorted.len().saturating_sub(1) as f64 * share).round() as usize;
    sorted.get(at).copied().unwrap_or(0)
}

/// The model's tokenizer, if its files are installed.
pub(crate) fn tokenizer(spec: &ModelSpec) -> Result<Option<tokenizers::Tokenizer>> {
    let dir = spec.base_weights_dir();
    let files = [
        dir.join("tokenizer/tokenizer.json"),
        dir.join("tokenizer.json"),
    ];
    files
        .iter()
        .find(|p| p.exists())
        .map(|p| native::load_tokenizer(p))
        .transpose()
}

/// The tokens of a question's prompt around the text.
fn prompt_tokens(
    model: &NativeModel,
    q: &Question,
    encode: &impl Fn(&str) -> Result<Vec<u32>>,
) -> Result<usize> {
    let options = q.render_options();
    Ok(match model {
        NativeModel::Laya(m) => m
            .build_sequence("", q.qtype, &q.instructions, &options)?
            .0
            .len(),
        NativeModel::Nli(m) => {
            let hypotheses = if q.qtype == QuestionType::Noul && q.noul_descriptions().is_none() {
                vec![q.instructions.clone()]
            } else {
                options
                    .iter()
                    .map(|o| render_nli_hypothesis(q, o, None))
                    .collect()
            };
            let lengths: Vec<usize> = hypotheses
                .iter()
                .map(|h| Ok(m.pair_ids("", h)?.len()))
                .collect::<Result<_>>()?;
            lengths.into_iter().max().unwrap_or(0)
        }
        // The question, at most 8 label tokens, and the special tokens and full stop around them.
        NativeModel::Mlm(_) => {
            encode(&format!("\nQuestion: {}\nAnswer:", q.instructions.trim()))?.len() + 12
        }
        NativeModel::Direct(_) => 2,
    })
}

impl TruncationAudit {
    fn findings(&self, rows: usize) -> Vec<DoctorFinding> {
        let mut found = Vec::new();
        let lost = match self.chunk_strategy {
            ChunkStrategy::TruncatePrefix => "the end of these texts",
            ChunkStrategy::HeadTail => "the middle of these texts",
            ChunkStrategy::SlidingWindow => "",
        };
        let worst = self
            .questions
            .iter()
            .max_by_key(|(_, room)| room.truncated_rows);
        if let Some((qid, room)) =
            worst.filter(|(_, room)| room.truncated_rows > 0 && !lost.is_empty())
        {
            found.push(finding(
                "STATE_TRUNCATION_DETECTED",
                Warn,
                room.truncated_rows,
                format!(
                    "{} does not read {lost}: they are longer than the {} tokens that question '{qid}' leaves of its {} ({:.1}% of {rows} rows, longest {} tokens)",
                    self.model, room.tokens, self.max_len, 100.0 * room.truncated_share, self.text_tokens_max
                ),
                "`--chunk-strategy sliding-window` reads all of a text in several windows, `head-tail` keeps its start and end, and `--max-len` makes the window longer where the model allows it",
                Vec::new(),
            ));
        }
        if self.label_collisions > 0 {
            found.push(finding(
                "TRUNCATION_LABEL_COLLISION",
                Fail,
                0,
                format!("{} groups of different texts look the same to {} once they are cut, and have different labels", self.label_collisions, self.model),
                "use `--chunk-strategy sliding-window` or `head-tail`, or a longer `--max-len`",
                Vec::new(),
            ));
        }
        found
    }
}

// ---------------------------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------------------------

pub fn format_json(report: &DoctorReport) -> Result<String> {
    Ok(serde_json::to_string_pretty(report)?)
}

/// The report for a terminal: findings, label mappings, suspects, drift, and the files.
fn build_table_parts(report: &DoctorReport) -> (crate::ui::term::Report, Vec<String>) {
    use crate::ui::term::{self, Cell, Column, Report, Table, Verdict, WarningBag};

    const SUSPECTS_SHOWN: usize = 10;
    let count = |s: CheckSeverity| report.findings.iter().filter(|f| f.severity == s).count();
    let fails = count(Fail);
    let warns = count(Warn);
    let suspects_count = report.label_errors.as_ref().map_or(0, |e| e.suspects.len());

    let (verdict, tag, headline) = if let Some(o) = &report.output {
        let mut parts = vec![format!(
            "{} repairs",
            term::fmt_count(report.repairs.len() as u64)
        )];
        if suspects_count > 0 {
            parts.push(format!(
                "{} suspects",
                term::fmt_count(suspects_count as u64)
            ));
        }
        (
            if fails == 0 {
                Verdict::Pass
            } else {
                Verdict::Warn
            },
            if fails == 0 { "READY" } else { "REVIEW" },
            format!(
                "Cleaned {} rows into {} usable rows ({}).",
                term::fmt_count(report.input.rows as u64),
                term::fmt_count(o.rows as u64),
                parts.join(", ")
            ),
        )
    } else if fails > 0 {
        (
            Verdict::Fail,
            "FIX NEEDED",
            format!(
                "{} rows checked ({fails} fails, {warns} warnings).",
                term::fmt_count(report.input.rows as u64)
            ),
        )
    } else if warns > 0 || !report.repairs.is_empty() {
        (
            Verdict::Warn,
            "CHECK",
            format!(
                "{} rows checked ({warns} warnings, {} fixable).",
                term::fmt_count(report.input.rows as u64),
                term::fmt_count(report.repairs.len() as u64)
            ),
        )
    } else {
        (
            Verdict::Pass,
            "READY",
            format!(
                "{} rows checked: nothing to repair.",
                term::fmt_count(report.input.rows as u64)
            ),
        )
    };

    let mut rep = Report::verdict(verdict, tag, headline);

    if !report.findings.is_empty() {
        let mut t = Table::new([
            Column::left("Finding"),
            Column::right("Rows"),
            Column::left("Status"),
            Column::left("Action"),
        ]);
        for f in &report.findings {
            let status = if f.fixed {
                Cell::status(Verdict::Pass, "fixed")
            } else if f.severity == Fail {
                Cell::status(Verdict::Fail, if f.fixable { "fix" } else { "fail" })
            } else if f.severity == Warn {
                Cell::status(Verdict::Warn, if f.fixable { "fix" } else { "check" })
            } else {
                Cell::status(Verdict::Pass, "pass")
            };
            let rows = if f.rows > 0 {
                term::fmt_count(f.rows as u64)
            } else {
                term::DASH.into()
            };
            let action = f
                .remedy
                .as_deref()
                .map(clean)
                .unwrap_or_else(|| clean(&f.message));
            t.row([
                Cell::text(clean(&f.code)),
                Cell::text(rows),
                status,
                Cell::text(action),
            ]);
        }
        rep = rep.table(t);
    }

    if !report.label_mappings.is_empty() {
        let mut t = Table::new([
            Column::left("Question"),
            Column::left("Label"),
            Column::left("Option"),
            Column::left("Rule"),
            Column::right("Rows"),
        ]);
        for m in &report.label_mappings {
            t.row([
                m.question.clone(),
                clean(&m.from.to_string()),
                m.to.to_string(),
                m.rule.clone(),
                term::fmt_count(m.rows as u64),
            ]);
        }
        rep = rep.table(t);
    }

    if let Some(a) = &report.truncation {
        let trunc_total: usize = a.questions.values().map(|r| r.truncated_rows).sum();
        let min_room = a
            .questions
            .values()
            .map(|r| r.tokens)
            .min()
            .unwrap_or(a.max_len);
        rep = rep.note(format!(
            "Text lengths ({}): median {}, p95 {}, max {} tokens (limit {}, {} truncated).",
            a.model, a.text_tokens_p50, a.text_tokens_p95, a.text_tokens_max, min_room, trunc_total
        ));
    }

    if let Some(a) = &report.trajectories {
        rep = rep.note(format!(
            "{} agent trajectories: turns p50 {}, p95 {}, max {}; tool output {:.1} %, turn errors {:.1} %.",
            term::fmt_count(a.rows as u64),
            a.turns_p50,
            a.turns_p95,
            a.turns_max,
            100.0 * a.tool_output_share,
            100.0 * a.error_rate
        ));
    }

    if let Some(e) = &report.label_errors {
        let mut t = Table::new([
            Column::left("Question"),
            Column::right("Rows"),
            Column::right("Clusters"),
            Column::right("OOF Acc"),
            Column::right("Err Rate"),
            Column::right("Suspects"),
        ]);
        for q in &e.questions {
            t.row([
                q.question.clone(),
                term::fmt_count(q.rows as u64),
                term::fmt_count(q.clusters as u64),
                term::fmt_pct(q.accuracy),
                term::fmt_pct(q.error_rate),
                term::fmt_count(q.suspects as u64),
            ]);
        }
        rep = rep.table(t);
        if let Some(note) = &e.sample_note {
            rep = rep.note(clean(note));
        }
        for note in e.questions.iter().flat_map(|q| &q.notes) {
            rep = rep.note(clean(note));
        }
        if !e.suspects.is_empty() {
            let mut st = Table::new([
                Column::left("Row"),
                Column::left("Question"),
                Column::left("Given"),
                Column::left("Suggested"),
                Column::right("Qual"),
            ]);
            for s in e.suspects.iter().take(SUSPECTS_SHOWN) {
                st.row([
                    clean(&s.id),
                    s.question.clone(),
                    s.given_label.clone(),
                    s.suggested_label.clone(),
                    format!("{:.2}", s.label_quality_score),
                ]);
            }
            let suspects_path = report
                .review_files
                .iter()
                .find(|f| f.path.ends_with(SUSPECTS_FILE))
                .map_or(SUSPECTS_FILE, |f| f.path.as_str());
            rep = rep.table(st).note(format!(
                "Showing top {} of {} suspect labels (full list in {suspects_path}).",
                e.suspects.len().min(SUSPECTS_SHOWN),
                term::fmt_count(e.suspects.len() as u64)
            ));
        }
    }

    if let Some(d) = &report.drift {
        let mut t = Table::new([
            Column::left("Measure"),
            Column::right("Value"),
            Column::right("p"),
            Column::left("Shift"),
            Column::left("Meaning"),
        ]);
        for m in &d.measures {
            t.row([
                Cell::text(clean(&m.name)),
                Cell::text(term::fmt_score(m.value)),
                Cell::text(
                    m.p_value
                        .map_or_else(|| term::DASH.into(), term::fmt_p_value),
                ),
                if m.shifted {
                    Cell::status(Verdict::Fail, "yes")
                } else {
                    Cell::status(Verdict::Pass, "no")
                },
                Cell::text(clean(&m.meaning)),
            ]);
        }
        rep = rep.table(t).note(format!(
            "Drift from {} ({} rows) to {} ({} rows).",
            report.input.path,
            term::fmt_count(d.reference_rows as u64),
            d.other.path,
            term::fmt_count(d.other.rows as u64)
        ));
        for note in &d.notes {
            rep = rep.note(clean(note));
        }
    }

    let mut warnings = WarningBag::new();
    for note in &report.notes {
        warnings.push(clean(note));
    }

    match &report.output {
        Some(o) => {
            rep = rep.note(format!(
                "Wrote {} rows to {} ({} repairs).",
                term::fmt_count(o.rows as u64),
                o.path,
                term::fmt_count(report.repairs.len() as u64)
            ));
        }
        None if !report.repairs.is_empty() => {
            rep = rep.note(format!(
                "Nothing was changed. Re-run with --fix --out clean.jsonl to apply {} repairs.",
                term::fmt_count(report.repairs.len() as u64)
            ));
        }
        None => {}
    }
    for file in &report.review_files {
        rep = rep.note(format!(
            "{} rows to review written to {}.",
            term::fmt_count(file.rows as u64),
            file.path
        ));
    }

    let mut detail_lines = Vec::new();
    for f in &report.findings {
        if f.fixed || matches!(f.severity, CheckSeverity::Pass) {
            continue;
        }
        let mut detail = clean(&f.message);
        if !f.sample_ids.is_empty() {
            let _ = write!(detail, " [{}]", clean(&f.sample_ids.join(", ")));
        }
        if !detail.is_empty() && !detail_lines.contains(&detail) {
            detail_lines.push(detail);
        }
    }
    (rep.warnings(warnings), detail_lines)
}

/// The report for a terminal: findings, label mappings, suspects, drift, and the files.
pub fn format_table(report: &DoctorReport) -> String {
    let (rep, detail_lines) = build_table_parts(report);
    let color = crate::ui::term::ColorMode::for_stdout();
    let mut out = rep.render(color);
    if !detail_lines.is_empty() {
        out.push('\n');
        for d in detail_lines {
            out.push_str(&crate::ui::term::warn(&d, color));
            out.push('\n');
        }
    }
    out
}

/// Prints results to `stdout` and unfixed warning details to `stderr`.
pub fn print_table(report: &DoctorReport) -> std::io::Result<()> {
    let (rep, detail_lines) = build_table_parts(report);
    rep.print()?;
    for d in detail_lines {
        crate::ui::term::eprint_warn(&d);
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Streaming & Parallel Doctor for Large Datasets (>16 MiB / compressed archives)
// ---------------------------------------------------------------------------------------------

const STREAM_DOCTOR_MIN_BYTES: u64 = 16 << 20;
const STREAM_DOCTOR_MIN_COMPRESSED_BYTES: u64 = 2 << 20;
const MAX_STORED_REPAIRS: usize = 50_000;

fn should_stream_doctor(opts: &DoctorOptions) -> bool {
    if opts.interactive || opts.compare_to.is_some() || opts.drop_leaky_cols {
        return false;
    }
    let (name, packing) = unpacked(&opts.file);
    let ext = name
        .extension()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase();
    if !matches!(ext.as_str(), "jsonl" | "ndjson") {
        return false;
    }
    let Ok(meta) = std::fs::metadata(&opts.file) else {
        return false;
    };
    let len = meta.len();
    len >= STREAM_DOCTOR_MIN_BYTES
        || (packing.is_some() && len >= STREAM_DOCTOR_MIN_COMPRESSED_BYTES)
}

#[derive(Default)]
struct DocIdArena {
    bytes: Vec<u8>,
}

#[derive(Clone, Copy)]
struct DocIdSpan {
    off: u64,
    len: u32,
}

impl DocIdArena {
    fn push(&mut self, s: &str) -> DocIdSpan {
        let off = self.bytes.len() as u64;
        self.bytes.extend_from_slice(s.as_bytes());
        DocIdSpan {
            off,
            len: s.len() as u32,
        }
    }

    fn get(&self, span: DocIdSpan) -> &str {
        let start = span.off as usize;
        let end = start + span.len as usize;
        std::str::from_utf8(&self.bytes[start..end]).unwrap_or("")
    }
}

#[derive(Default)]
struct RepairBucket {
    row_count: usize,
    last_row: usize,
    /// Exact row deduplication for rules that may visit rows non-monotonically or across multiple
    /// questions (e.g. `conflict_majority`, `conflict_newest`, `label_error_*`, `duplicate_id`).
    seen_rows: Option<HashSet<usize>>,
    sample_ids: Vec<String>,
    first_reason: Option<String>,
}

#[derive(Default)]
struct RepairCollector {
    buckets: BTreeMap<(String, Option<String>), RepairBucket>,
    mappings: BTreeMap<(String, String), LabelMapping>,
    repairs: Vec<Repair>,
    total_repairs: usize,
}

impl RepairCollector {
    fn push(&mut self, r: Repair) {
        self.total_repairs += 1;
        let question = r
            .field
            .strip_prefix("ground_truth.")
            .filter(|_| r.rule.contains("label") || r.rule.contains("score"))
            .map(String::from);
        let needs_set = r.rule.starts_with("conflict_")
            || r.rule.starts_with("label_error_")
            || r.rule == "duplicate_id";
        let bucket = self
            .buckets
            .entry((r.rule.clone(), question.clone()))
            .or_default();
        let is_new_row = if needs_set {
            bucket
                .seen_rows
                .get_or_insert_with(HashSet::new)
                .insert(r.row)
        } else {
            bucket.row_count == 0 || bucket.last_row != r.row
        };
        if is_new_row {
            bucket.row_count += 1;
            bucket.last_row = r.row;
            if bucket.sample_ids.len() < 5 {
                let sample = if r.id.is_empty() {
                    format!("row {}", r.row)
                } else {
                    r.id.clone()
                };
                bucket.sample_ids.push(sample);
            }
        }
        if bucket.first_reason.is_none() && r.reason.is_some() {
            bucket.first_reason = r.reason.clone();
        }
        if r.rule == "label_spelling" || r.rule == "label_typo" {
            let q = r.field.trim_start_matches("ground_truth.").to_string();
            let from_key = r.before.to_string();
            self.mappings
                .entry((q.clone(), from_key))
                .and_modify(|m| m.rows += 1)
                .or_insert_with(|| LabelMapping {
                    question: q,
                    from: r.before.clone(),
                    to: r.after.clone(),
                    rule: r.rule.clone(),
                    rows: 1,
                });
        }
        if self.repairs.len() < MAX_STORED_REPAIRS {
            self.repairs.push(r);
        }
    }

    fn record_extra_score_offset_rows(&mut self, qid: &str, extra_count: usize) {
        if extra_count == 0 {
            return;
        }
        self.total_repairs += extra_count;
        let bucket = self
            .buckets
            .entry(("score_offset".to_string(), Some(qid.to_string())))
            .or_default();
        bucket.row_count += extra_count;
    }

    fn has_rule(&self, rule: &str) -> bool {
        self.buckets.keys().any(|(r, _)| r == rule)
    }

    fn to_findings(&self) -> Vec<DoctorFinding> {
        let mut found = Vec::new();
        for (rule, code, severity, flaw, repair) in RULES {
            for ((r_name, question), bucket) in &self.buckets {
                if r_name != rule {
                    continue;
                }
                let about = question
                    .as_deref()
                    .map(|q| format!("Question '{q}': "))
                    .unwrap_or_default();
                let why = bucket
                    .first_reason
                    .as_deref()
                    .map(|w| format!(" ({w})"))
                    .unwrap_or_default();
                found.push(DoctorFinding {
                    fixable: true,
                    ..finding(
                        code,
                        severity,
                        bucket.row_count,
                        format!("{about}{flaw}{why}"),
                        repair,
                        bucket.sample_ids.clone(),
                    )
                });
            }
        }
        found
    }

    fn label_mappings(&self) -> Vec<LabelMapping> {
        self.mappings.values().cloned().collect()
    }
}

/// Decodes one raw JSONL line with the exact `MARK`/CP1252 logic of [`decode`].
fn decode_line_bytes(raw: &[u8]) -> (String, bool, usize, usize) {
    let trimmed = raw
        .strip_suffix(b"\n")
        .unwrap_or(raw)
        .strip_suffix(b"\r")
        .unwrap_or(raw.strip_suffix(b"\n").unwrap_or(raw));
    if let Ok(valid) = std::str::from_utf8(trimmed) {
        return (valid.to_string(), !valid.is_ascii(), 0, 0);
    }
    let has_non_ascii_valid = trimmed.utf8_chunks().any(|c| !c.valid().is_ascii());
    let mut text = String::with_capacity(trimmed.len() + 8);
    let (mut run, mut marked, mut in_runs) = (0usize, 0usize, 0usize);
    for chunk in trimmed.utf8_chunks() {
        text.push_str(chunk.valid());
        if !chunk.valid().is_empty() {
            run = 0;
        }
        if has_non_ascii_valid && chunk.invalid().len() > 1 {
            text.extend([MARK, char::REPLACEMENT_CHARACTER]);
            continue;
        }
        for &byte in chunk.invalid() {
            text.extend([MARK, from_cp1252(byte)]);
            marked += 1;
            run += 1;
            in_runs += [0, 0, 0, 3, 1][usize::min(run, 4)];
        }
    }
    (text, has_non_ascii_valid, marked, in_runs)
}

struct CleanedStreamRow {
    row_num: usize,
    id: String,
    id_hash: [u8; 16],
    norm_hash: [u8; 16],
    tmpl_hash: Option<[u8; 16]>,
    band_hashes: [u64; LSH_BANDS],
    has_sig: u8,
    has_multi_label: bool,
    state_sha256: Option<[u8; 32]>,
    serialized: Vec<u8>,
    known_labels: Vec<Option<String>>,
    score_vals: Vec<(usize, f64, Value)>,
    has_group_col: bool,
    time_val: Option<(i64, bool)>,
    has_time_col: bool,
}

struct SubchunkResult {
    rows: Vec<CleanedStreamRow>,
    repairs: Vec<Repair>,
    notes: Vec<String>,
    marked: usize,
    in_runs: usize,
    any_marked: bool,
}

#[allow(clippy::too_many_arguments)]
fn process_stream_subchunk(
    lines: &[(usize, Vec<u8>, usize)],
    opts: &DoctorOptions,
    questions: &Questions,
    q_list: &[(String, Question)],
    open_cfg: &ImportConfig,
    stem: &str,
    place: &str,
    mh: Option<&MinHashIndex>,
    need_state_sha: bool,
) -> Result<SubchunkResult> {
    let mut marked = 0usize;
    let mut in_runs = 0usize;
    let mut any_marked = false;
    let mut repairs = Vec::new();
    let mut notes = Vec::new();

    let unreadable = |row: usize, id: &str, before: Value, reason: String| Repair {
        reason: Some(reason),
        ..Repair::new(row, id, "unreadable_row", "row", before, Value::Null)
    };

    type RawParsedRow = (usize, Result<Map<String, Value>, String>);
    let mut raw_rows: Vec<RawParsedRow> = Vec::with_capacity(lines.len());
    let mut hidden = Hidden::default();
    let mut sent: Vec<(usize, usize, Map<String, Value>)> = Vec::with_capacity(lines.len());

    for (line_num, raw_bytes, base_valid_idx) in lines {
        let (line_text, _, m, r) = decode_line_bytes(raw_bytes);
        marked += m;
        in_runs += r;
        if line_text.contains(MARK) {
            any_marked = true;
        }
        let parsed = match parse_json(&line_text) {
            Ok(Value::Object(map)) => Ok(map),
            Ok(other) => Err(format!(
                "expected a JSON object, got {}",
                match other {
                    Value::Null => "null",
                    Value::Bool(_) => "a boolean",
                    Value::Number(_) => "a number",
                    Value::String(_) => "a string",
                    Value::Array(_) => "a list",
                    Value::Object(_) => "an object",
                }
            )),
            Err(e) => Err(format!("not valid JSON ({e})")),
        };
        match parsed {
            Ok(map) => {
                hidden.record = hidden.values.len();
                let mut record: Map<String, Value> = map
                    .into_iter()
                    .map(|(k, v)| match k.as_str() {
                        "evidence_units" | "source_uri" => (k, v),
                        _ => (k.replace(MARK, ""), hidden.hide(v)),
                    })
                    .collect();
                let metadata = record.entry("metadata").or_insert(Value::Null);
                if !metadata.is_object() {
                    let value = metadata.take();
                    *metadata = match value {
                        Value::Null => json!({}),
                        value => json!({ "metadata": value }),
                    };
                }
                let local_num = sent.len();
                metadata[NUMBER] = json!(local_num);
                raw_rows.push((*line_num, Ok(record.clone())));
                sent.push((*line_num, *base_valid_idx, record));
            }
            Err(reason) => {
                repairs.push(unreadable(
                    *line_num,
                    "",
                    line_text.trim().replace(MARK, "").into(),
                    reason.clone(),
                ));
                raw_rows.push((*line_num, Err(reason)));
            }
        }
    }

    let mut raw_file = RawFile::default();
    raw_file.rows = raw_rows;
    let mut loader = Loader::new(open_cfg, false);
    let items = loader.add(raw_file, stem, place, place)?;

    let mut refused: BTreeMap<usize, String> = BTreeMap::new();
    for warning in &loader.report.warnings {
        let text = hidden.show_in(warning.strip_prefix(place).unwrap_or(warning));
        let text = text.trim_start_matches([':', ' ']);
        let (line, why) = text.split_once(": ").unwrap_or_default();
        if let Ok(line) = line.parse() {
            refused.insert(line, why.to_string());
        } else if !text.starts_with("skipped ") && !text.contains("fewer values than the header") {
            notes.push(text.replace(MARK, ""));
        }
    }

    let next_text = |text: &str| {
        TEXT_RULES
            .iter()
            .find_map(|(rule, fix)| Some((*rule, fix(text)?)))
    };
    let clean_text = |text: &str| {
        let mut text = text.to_string();
        while let Some((_, after)) = next_text(&text) {
            text = after;
        }
        text
    };

    let mut read_flags = vec![false; sent.len()];
    let mut out_rows = Vec::with_capacity(items.len());
    let num_q = q_list.len();

    for mut item in items {
        let number = item
            .metadata
            .remove(NUMBER)
            .and_then(|n| n.as_u64())
            .context("The loader lost the number of a record")? as usize;
        read_flags[number] = true;
        let (row_num, global_row_idx, _) = sent[number];

        item.state = hidden.show(item.state);
        if opts.text_col.is_some() && !item.state.is_string() {
            item.state = match &item.state {
                Value::Null => "".into(),
                other => other.to_string().into(),
            };
        }
        for v in item
            .ground_truth
            .iter_mut()
            .flat_map(|gt| gt.values_mut())
            .chain(item.metadata.values_mut())
        {
            *v = hidden.show(v.take());
        }

        let mut id_val = hidden.show(item.id.into());
        let mut found = Vec::new();
        let mut clean_marks = |field: &str, value: &mut Value| {
            let Value::String(text) = value else { return };
            if let Some(word) = text.strip_prefix(NAN_MARK) {
                found.push(("nan", field.to_string(), Value::from(word), Value::Null));
                *value = Value::Null;
            } else if text.contains(MARK) {
                let after = text.replace(MARK, "");
                let mut lost = false;
                let before: String = text
                    .chars()
                    .filter_map(|c| match (c, std::mem::replace(&mut lost, c == MARK)) {
                        (MARK, _) => None,
                        (_, true) => Some(char::REPLACEMENT_CHARACTER),
                        (c, false) => Some(c),
                    })
                    .collect();
                let (before, shown) = difference(&before, &after);
                found.push(("invalid_utf8", field.to_string(), before, shown));
                *text = after;
            }
        };
        each_text(&mut id_val, "id", &mut clean_marks);
        each_text(&mut item.state, "state", &mut clean_marks);
        for (qid, label) in item.ground_truth.iter_mut().flatten() {
            each_text(label, &format!("ground_truth.{qid}"), &mut clean_marks);
        }
        for (key, value) in &mut item.metadata {
            each_text(value, &format!("metadata.{key}"), &mut clean_marks);
        }
        item.id = match id_val {
            Value::String(s) if !s.trim().is_empty() => s.trim().to_string(),
            Value::Number(n) => n.to_string(),
            Value::Bool(b) => b.to_string(),
            _ => format!("{stem}:{global_row_idx}"),
        };
        for (rule, field, before, after) in found {
            repairs.push(Repair::new(row_num, &item.id, rule, &field, before, after));
        }

        // Per-row text repairs (mojibake, invisible, NFC) + span offset adjustment.
        let mut row_wrap = Row { row: row_num, item };
        let old_state = row_wrap.counted_state();
        {
            let DataItem { id, state, .. } = &mut row_wrap.item;
            each_text(state, "state", &mut |field, value| {
                let Value::String(text) = value else { return };
                while let Some((rule, after)) = next_text(text) {
                    let (before, shown) = difference(text, &after);
                    repairs.push(Repair::new(row_num, id, rule, field, before, shown));
                    *text = after;
                }
            });
        }
        row_wrap.move_offsets(old_state, &clean_text)?;
        let mut item = row_wrap.item;

        // Per-row label repairs (single-question `default`, placeholders, spelling/typo, taxonomy).
        if let Some(labels) = item.ground_truth.as_mut() {
            for (qid, q) in q_list {
                if num_q == 1
                    && !labels.contains_key(qid)
                    && let Some(label) = labels.remove("default")
                {
                    let field = format!("ground_truth.{qid}");
                    repairs.push(Repair::new(
                        row_num,
                        &item.id,
                        "label_key",
                        &field,
                        "default".into(),
                        json!(qid),
                    ));
                    labels.insert(qid.clone(), label);
                }
                let Some(raw) = labels.get(qid) else { continue };
                let (rule, after) = match read_label(q, raw) {
                    Label::Missing => ("label_placeholder", Value::Null),
                    Label::Known(v) => ("label_form", v),
                    Label::Repaired(v, rule) => (rule, v),
                    Label::Unknown => continue,
                };
                let before = match &after {
                    Value::Null => labels.remove(qid),
                    label => labels.insert(qid.clone(), label.clone()),
                };
                let before = before.unwrap_or_default();
                if before != after {
                    let field = format!("ground_truth.{qid}");
                    repairs.push(Repair::new(row_num, &item.id, rule, &field, before, after));
                }
            }
            if is_taxonomy(questions) {
                let given = labels.clone();
                if label_nodes(labels, questions).is_err() {
                    for (qid, label) in given {
                        if questions.contains_key(&qid) && !labels.contains_key(&qid) {
                            let field = format!("ground_truth.{qid}");
                            repairs.push(Repair::new(
                                row_num,
                                &item.id,
                                "label_off_path",
                                &field,
                                label,
                                Value::Null,
                            ));
                        }
                    }
                }
            }
            if labels.is_empty() {
                item.ground_truth = None;
            }
        }

        // Drop blank state rows immediately.
        if blank(&item.state) {
            repairs.push(Repair::dropped(&Row { row: row_num, item }, "empty_state"));
            continue;
        }

        // Collect compact per-row features for global checks.
        let state_text = item.state_text();
        let state_sha256 = need_state_sha.then(|| sha256_bytes(state_text.as_bytes()));
        let norm = normalize_state_for_leakage(&state_text);
        let norm_hash = sha256_128(norm.as_bytes());
        let tmpl = normalize_template_from_normalized(&norm);
        let tmpl_hash = (!tmpl.is_empty()).then(|| sha256_128(tmpl.as_bytes()));
        let (band_hashes, has_sig) = match mh.and_then(|m| m.band_hashes(&norm)) {
            Some(bh) => (bh, 1u8),
            None => ([0u64; LSH_BANDS], 0u8),
        };
        let id_hash = sha256_128(item.id.as_bytes());

        let has_multi_label = item
            .ground_truth
            .iter()
            .flat_map(|gt| gt.values())
            .any(Value::is_array);

        let mut known_labels = Vec::with_capacity(num_q);
        let mut score_vals = Vec::new();
        for (qi, (qid, q)) in q_list.iter().enumerate() {
            known_labels.push(label_key(&item, qid, q));
            if q.qtype == QuestionType::Score
                && let Some(raw) = item.ground_truth.as_ref().and_then(|gt| gt.get(qid))
                && let Some(v) = raw.as_f64()
            {
                score_vals.push((qi, v, raw.clone()));
            }
        }

        let has_group_col = opts
            .group_col
            .as_deref()
            .is_some_and(|c| column_value(&item, c).is_some());
        let (has_time_col, time_val) = match opts.time_col.as_deref() {
            Some(c) => match column_value(&item, c) {
                Some(v) => (true, parse_time_ms(v)),
                None => (false, None),
            },
            None => (false, None),
        };

        let serialized = serde_json::to_vec(&item)?;
        out_rows.push(CleanedStreamRow {
            row_num,
            id: item.id,
            id_hash,
            norm_hash,
            tmpl_hash,
            band_hashes,
            has_sig,
            has_multi_label,
            state_sha256,
            serialized,
            known_labels,
            score_vals,
            has_group_col,
            time_val,
            has_time_col,
        });
    }

    for (local_num, (row_num, global_row_idx, record)) in sent.into_iter().enumerate() {
        if !read_flags[local_num] {
            let why = refused.get(&row_num).map_or(
                "the loader refused it: a column that --text-col or --state-cols names is not there",
                |w| w.as_str(),
            );
            let mut record = Value::Object(record);
            if let Some(metadata) = record["metadata"].as_object_mut() {
                metadata.remove(NUMBER);
            }
            let id = format!("{stem}:{global_row_idx}");
            repairs.push(unreadable(
                row_num,
                &id,
                hidden.show(record),
                why.to_string(),
            ));
        }
    }

    Ok(SubchunkResult {
        rows: out_rows,
        repairs,
        notes,
        marked,
        in_runs,
        any_marked,
    })
}

/// Streaming truncation audit for large files (tokenizes batches in parallel, retains only `u32`
/// lengths and compact 40-byte collision buckets instead of full `Vec<Vec<u32>>`).
struct StreamingTruncation {
    model_name: String,
    max_len: usize,
    strategy: ChunkStrategy,
    tokenizer: tokenizers::Tokenizer,
    rooms: Vec<(String, Question, usize)>,
    lengths: Vec<u32>,
    truncated_rows: Vec<usize>,
    buckets: Vec<HashMap<[u8; 16], (u64, u64, u8)>>,
}

impl StreamingTruncation {
    fn try_new(
        spec: &ModelSpec,
        questions: &Questions,
        strategy: Option<ChunkStrategy>,
    ) -> Result<Result<Self, String>> {
        let name = spec.display_model_id();
        if spec.family == Checkpoint::AutoRoute {
            return Ok(Err("route picks a model for each text, so its truncation is not checked. Name one model with --checkpoint.".into()));
        }
        let dir = spec.base_weights_dir();
        if !native::uses_native(spec.family, &dir) {
            return Ok(Err(format!(
                "The truncation audit needs the weights of {name}, and they are not installed. Token counts are estimates. Run `lemmata models download {}`.",
                spec.family
            )));
        }
        let model = native::shared_with_adapter(spec.family, &dir, spec.adapter_dir.as_deref())?;
        let tok = tokenizer(spec)?.context("The model has no tokenizer.json")?;
        let encode = |text: &str| -> Result<Vec<u32>> {
            Ok(tok
                .encode(text, false)
                .map_err(|e| anyhow!(e))?
                .get_ids()
                .to_vec())
        };
        let strategy = strategy
            .unwrap_or_else(|| super::ClassifierConfig::with_model_spec(spec).chunk_strategy);
        let mut rooms = Vec::with_capacity(questions.len());
        for (qid, q) in questions {
            let room = model
                .max_len()
                .saturating_sub(prompt_tokens(&model, q, &encode)?);
            rooms.push((qid.clone(), q.clone(), room));
        }
        let nq = rooms.len();
        Ok(Ok(Self {
            model_name: name,
            max_len: model.max_len(),
            strategy,
            tokenizer: tok,
            rooms,
            lengths: Vec::new(),
            truncated_rows: vec![0; nq],
            buckets: (0..nq).map(|_| HashMap::new()).collect(),
        }))
    }

    fn push_batch(&mut self, items: &[DataItem]) -> Result<()> {
        let tok = &self.tokenizer;
        let rooms = &self.rooms;
        let strategy = self.strategy;

        type RowTokResult = (u32, Vec<(bool, Option<([u8; 16], u64, u64)>)>);
        let per_row: Vec<RowTokResult> = items
            .par_iter()
            .map(|item| -> Result<RowTokResult> {
                let ids: Vec<u32> = tok
                    .encode(item.state_text().as_ref(), false)
                    .map_err(|e| anyhow!(e))?
                    .get_ids()
                    .to_vec();
                let len = ids.len() as u32;
                let mut full_hash = 0u64;
                let mut per_q = Vec::with_capacity(rooms.len());
                for (qid, q, room) in rooms {
                    let cut = ids.len() > *room;
                    let collision_entry = if let Some(lbl) = label_key(item, qid, q) {
                        if full_hash == 0 && !ids.is_empty() {
                            let bytes: Vec<u8> = ids.iter().flat_map(|t| t.to_le_bytes()).collect();
                            full_hash = fnv1a64(&bytes);
                        }
                        let windows = native::state_windows(&ids, *room, strategy);
                        let mut h = sha2::Sha256::new();
                        use sha2::Digest;
                        for w in &windows {
                            for &t in w {
                                h.update(t.to_le_bytes());
                            }
                            h.update([0xff, 0x00, 0xff, 0x00]);
                        }
                        let full: [u8; 32] = h.finalize().into();
                        let mut key = [0u8; 16];
                        key.copy_from_slice(&full[..16]);
                        Some((key, full_hash, fnv1a64(lbl.as_bytes())))
                    } else {
                        None
                    };
                    per_q.push((cut, collision_entry));
                }
                Ok((len, per_q))
            })
            .collect::<Result<_>>()?;

        self.lengths.reserve(per_row.len());
        for (len, per_q) in per_row {
            self.lengths.push(len);
            for (qi, (cut, entry)) in per_q.into_iter().enumerate() {
                if cut {
                    self.truncated_rows[qi] += 1;
                }
                if let Some((vis_key, fh, lh)) = entry {
                    self.buckets[qi]
                        .entry(vis_key)
                        .and_modify(|(first_f, first_l, flags)| {
                            if fh != *first_f {
                                *flags |= 1;
                            }
                            if lh != *first_l {
                                *flags |= 2;
                            }
                        })
                        .or_insert((fh, lh, 0));
                }
            }
        }
        Ok(())
    }

    fn finish(mut self) -> (TruncationAudit, Option<TextLengthSummary>) {
        let total = self.lengths.len().max(1);
        let mut rooms_out = BTreeMap::new();
        let mut label_collisions = 0usize;
        for (qi, (qid, _, room)) in self.rooms.into_iter().enumerate() {
            let cut = self.truncated_rows[qi];
            if cut > 0 {
                label_collisions += self.buckets[qi]
                    .values()
                    .filter(|(_, _, flags)| *flags == 3)
                    .count();
            }
            rooms_out.insert(
                qid,
                TextRoom {
                    tokens: room,
                    truncated_rows: cut,
                    truncated_share: cut as f64 / total as f64,
                },
            );
        }
        self.lengths.par_sort_unstable();
        let pct = |share: f64| -> usize {
            let at = (self.lengths.len().saturating_sub(1) as f64 * share).round() as usize;
            self.lengths.get(at).copied().unwrap_or(0) as usize
        };
        let tightest = rooms_out.values().map(|r| r.tokens).min();
        let summary =
            build_length_summary_u32(&self.lengths, "tokens", Some(self.max_len), tightest);
        let audit = TruncationAudit {
            model: self.model_name,
            max_len: self.max_len,
            chunk_strategy: self.strategy,
            text_tokens_p50: pct(0.5),
            text_tokens_p95: pct(0.95),
            text_tokens_max: pct(1.0),
            questions: rooms_out,
            label_collisions,
        };
        (audit, summary)
    }
}

/// Disk-backed streaming & parallel doctor for large JSONL/NDJSON files (and `.gz`/`.zst`
/// archives). Keeps peak RSS well under 6 GB and wall time well under 5 min on 1 GB datasets.
fn examine_streaming(opts: &DoctorOptions, questions: &Questions) -> Result<DoctorReport> {
    let (name, packing) = unpacked(&opts.file);
    let stem = name
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string();
    let place = opts.file.display().to_string();
    let real = opts.file.canonicalize()?;
    let need_state_sha = !nearby_manifests(opts, &real).is_empty();

    // Early filename/manifest-path check so a test split is refused before streaming 1 GB.
    let early_split = split_of(opts, "", false, String::new)?;
    if let Some((ref sname, _)) = early_split
        && sname == "test"
    {
        check_split(opts, early_split.as_ref())?;
    }

    let file_bytes = std::fs::metadata(&opts.file)?.len();
    let pb = bytes_progress(file_bytes, "Doctor pass 1");
    let (mut raw_stream, sha_hasher) =
        open_data_stream(&opts.file, packing, true, Some(pb.clone()))?;

    // Peek up to 3 bytes for BOM / UTF-16 detection.
    let mut prefix = [0u8; 3];
    let mut prefix_len = 0usize;
    while prefix_len < 3 {
        let n = raw_stream.read(&mut prefix[prefix_len..])?;
        if n == 0 {
            break;
        }
        prefix_len += n;
    }
    if prefix_len >= 2 && (prefix[..2] == [0xFF, 0xFE] || prefix[..2] == [0xFE, 0xFF]) {
        pb.finish_and_clear();
        let mut no_term = None;
        return examine_in_memory(opts, questions, &mut no_term);
    }

    let mut extra_findings: Vec<DoctorFinding> = Vec::new();
    let leftover = if prefix_len == 3 && prefix == [0xEF, 0xBB, 0xBF] {
        extra_findings.push(DoctorFinding {
            fixable: true,
            ..finding(
                "UTF8_BOM",
                Warn,
                0,
                "The file starts with a byte order mark, which many tools read as text".into(),
                "write the output as UTF-8 without a byte order mark",
                Vec::new(),
            )
        });
        &prefix[0..0]
    } else {
        &prefix[..prefix_len]
    };

    let chained = std::io::Cursor::new(leftover.to_vec()).chain(raw_stream);
    let mut reader = BufReader::with_capacity(256 * 1024, chained);

    let q_list: Vec<(String, Question)> = questions
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let num_q = q_list.len();
    let base_label_names = label_names(questions);
    let build_open_cfg = |excluded_nodes: &BTreeMap<String, String>| -> ImportConfig {
        let open = |nm: String| (nm, Question::new_choice("", Vec::new()));
        let mut names = base_label_names.clone();
        names.retain(|nm| !excluded_nodes.values().any(|node| node == nm));
        ImportConfig {
            schema: Some(names.into_iter().map(open).collect()),
            id_col: opts.id_col.clone(),
            text_col: opts.text_col.clone(),
            state_cols: opts.state_cols.clone(),
            meta_cols: opts.meta_cols.clone(),
            label_map: opts.label_map.clone(),
            ..ImportConfig::default()
        }
    };
    let mut open_cfg = build_open_cfg(&BTreeMap::new());
    let mut taxonomy_nodes_checked = !is_taxonomy(questions);

    let use_lsh = opts.dedup_sim > 0.0 && opts.dedup_sim < 1.0;
    let mh = use_lsh.then(|| MinHashIndex::new(opts.seed));

    let stage_dir = opts
        .out
        .as_deref()
        .map(folder)
        .filter(|p| p.is_dir())
        .unwrap_or_else(|| folder(&opts.file));
    let mut staging = StagingFile::create_in(stage_dir, "doctor")?;

    let mut id_arena = DocIdArena::default();
    let mut row_nums: Vec<u32> = Vec::new();
    let mut stage_offs: Vec<u64> = Vec::new();
    let mut stage_lens: Vec<u32> = Vec::new();
    let mut id_spans: Vec<DocIdSpan> = Vec::new();
    let mut norm_hashes: Vec<[u8; 16]> = Vec::new();
    let mut tmpl_hashes: Vec<Option<[u8; 16]>> = Vec::new();
    let mut bands: Vec<[u64; LSH_BANDS]> = Vec::new();
    let mut has_sig: Vec<u8> = Vec::new();
    let mut state_shas: Vec<[u8; 32]> = Vec::new();
    let mut time_vals: Vec<Option<(i64, bool)>> = Vec::new();

    // Compact per-question interned label IDs (`u16::MAX` = None).
    let mut label_interns: Vec<HashMap<String, u16>> = (0..num_q).map(|_| HashMap::new()).collect();
    let mut compact_labels: Vec<u16> = Vec::new();

    // Score-base tracking per question (`repair_samples` capped at `MAX_STORED_REPAIRS` so
    // `doctor_report.json` gets real `score_offset` `Repair` entries when 1-indexed scores shift).
    struct ScoreAcc {
        count: usize,
        top: usize,
        all_in_1_to_levels: bool,
        repair_samples: Vec<(usize, usize, Value, f64)>,
    }
    let mut score_accs: Vec<ScoreAcc> = (0..num_q)
        .map(|_| ScoreAcc {
            count: 0,
            top: 0,
            all_in_1_to_levels: true,
            repair_samples: Vec::new(),
        })
        .collect();

    let mut seen_id_hashes: HashSet<[u8; 16]> = HashSet::new();
    let mut dup_id_indices: Vec<usize> = Vec::new();
    let mut repairs = RepairCollector::default();
    let mut notes_set: BTreeSet<String> = BTreeSet::new();
    let mut notes: Vec<String> = Vec::new();

    let mut any_multi_label = false;
    let mut group_col_seen = false;
    let mut time_col_seen = false;
    let mut total_input_rows = 0usize;
    let mut total_valid_before_drop = 0usize;
    let mut total_marked = 0usize;
    let mut total_in_runs = 0usize;
    let mut any_marked = false;

    let mut line_buf: Vec<u8> = Vec::new();
    let mut line_num = 0usize;
    let mut batch: Vec<(usize, Vec<u8>, usize)> = Vec::with_capacity(STREAM_BATCH_ROWS);
    let mut batch_bytes = 0usize;

    loop {
        line_buf.clear();
        let n = reader.read_until(b'\n', &mut line_buf)?;
        let eof = n == 0;
        if !eof {
            line_num += 1;
            if !line_buf.iter().all(|b| b.is_ascii_whitespace()) {
                total_input_rows += 1;
                batch_bytes += line_buf.len();
                batch.push((
                    line_num,
                    std::mem::take(&mut line_buf),
                    total_valid_before_drop,
                ));
                total_valid_before_drop += 1;
            }
        }

        if (!batch.is_empty()
            && (batch.len() >= STREAM_BATCH_ROWS || batch_bytes >= STREAM_BATCH_BYTES))
            || (eof && !batch.is_empty())
        {
            if !taxonomy_nodes_checked {
                let sample_maps: Vec<Map<String, Value>> = batch
                    .iter()
                    .filter_map(|(_, raw, _)| {
                        let (txt, _, _, _) = decode_line_bytes(raw);
                        match parse_json(&txt).ok()? {
                            Value::Object(map) => Some(map),
                            _ => None,
                        }
                    })
                    .collect();
                let node_cols = node_columns(sample_maps.iter(), questions, |id, _, value| {
                    !matches!(read_label(&questions[id], value), Label::Unknown)
                });
                let inputs: BTreeMap<String, String> = node_cols
                    .into_iter()
                    .filter(|(_, (_, labels))| *labels == Some(false))
                    .map(|(col, (node, _))| (col, node))
                    .collect();
                if !inputs.is_empty() {
                    open_cfg = build_open_cfg(&inputs);
                }
                taxonomy_nodes_checked = true;
            }
            const SUBCHUNK: usize = 256;
            let sub_results: Vec<SubchunkResult> = batch
                .par_chunks(SUBCHUNK)
                .map(|slice| {
                    process_stream_subchunk(
                        slice,
                        opts,
                        questions,
                        &q_list,
                        &open_cfg,
                        &stem,
                        &place,
                        mh.as_ref(),
                        need_state_sha,
                    )
                })
                .collect::<Result<_>>()?;

            for sub in sub_results {
                total_marked += sub.marked;
                total_in_runs += sub.in_runs;
                any_marked |= sub.any_marked;
                for r in sub.repairs {
                    repairs.push(r);
                }
                for note in sub.notes {
                    if notes_set.insert(note.clone()) {
                        notes.push(note);
                    }
                }
                for row in sub.rows {
                    let idx = row_nums.len();
                    let (off, len) = staging.append_line(&row.serialized)?;
                    let id_span = id_arena.push(&row.id);
                    if !seen_id_hashes.insert(row.id_hash) {
                        dup_id_indices.push(idx);
                    }
                    row_nums.push(row.row_num as u32);
                    stage_offs.push(off);
                    stage_lens.push(len);
                    id_spans.push(id_span);
                    norm_hashes.push(row.norm_hash);
                    tmpl_hashes.push(row.tmpl_hash);
                    if use_lsh {
                        bands.push(row.band_hashes);
                        has_sig.push(row.has_sig);
                    }
                    if let Some(sha) = row.state_sha256 {
                        state_shas.push(sha);
                    }
                    if opts.time_col.is_some() {
                        time_vals.push(row.time_val);
                    }
                    if row.has_group_col {
                        group_col_seen = true;
                    }
                    if row.has_time_col {
                        time_col_seen = true;
                    }
                    any_multi_label |= row.has_multi_label;
                    for (qi, opt_lbl) in row.known_labels.into_iter().enumerate() {
                        let code = match opt_lbl {
                            Some(lbl) => {
                                let intern = &mut label_interns[qi];
                                if let Some(&c) = intern.get(&lbl) {
                                    c
                                } else {
                                    let next = (intern.len().min(u16::MAX as usize - 1)) as u16;
                                    intern.insert(lbl, next);
                                    next
                                }
                            }
                            None => u16::MAX,
                        };
                        compact_labels.push(code);
                    }
                    for (qi, v, raw_val) in row.score_vals {
                        let levels = q_list[qi].1.render_options().len() as f64;
                        let acc = &mut score_accs[qi];
                        acc.count += 1;
                        if acc.repair_samples.len() < MAX_STORED_REPAIRS {
                            acc.repair_samples.push((idx, row.row_num, raw_val, v));
                        }
                        if v == levels {
                            acc.top += 1;
                        }
                        if !(1.0..=levels).contains(&v) {
                            acc.all_in_1_to_levels = false;
                        }
                    }
                }
            }
            batch.clear();
            batch_bytes = 0;
        }
        if eof {
            break;
        }
    }
    pb.finish_and_clear();
    drop(reader);

    let input_sha256 = sha_hasher
        .map(|h| {
            use sha2::Digest;
            let guard = h.lock().unwrap_or_else(|e| e.into_inner());
            crate::engine::attest::to_hex(&guard.clone().finalize())
        })
        .unwrap_or_default();

    if total_in_runs * 2 > total_marked {
        bail!(
            "{} is not UTF-8, and it does not look like Windows-1252 or Latin-1 either. Convert it first, for example with `iconv -f <its encoding> -t UTF-8`.",
            opts.file.display()
        );
    }
    if any_marked && !repairs.has_rule("invalid_utf8") {
        extra_findings.push(DoctorFinding {
            fixable: true,
            ..finding(
                "INVALID_UTF8",
                Warn,
                0,
                "Column names are not UTF-8".into(),
                "read them as Windows-1252, which includes Latin-1",
                Vec::new(),
            )
        });
    }

    let n = row_nums.len();
    if n == 0 {
        let why = repairs.repairs.iter().find_map(|r| r.reason.as_deref());
        bail!(
            "{} has no row that can be read{}.",
            opts.file.display(),
            why.map(|w| format!(": {w}")).unwrap_or_default()
        );
    }
    if let Some(col) = &opts.group_col
        && !group_col_seen
    {
        bail!(
            "--group-col {col}: no row of {} has this column. Name it in --meta-cols if the file is raw.",
            opts.file.display()
        );
    }
    if let Some(col) = &opts.time_col
        && !time_col_seen
    {
        bail!(
            "--time-col {col}: no row of {} has this column. Name it in --meta-cols if the file is raw.",
            opts.file.display()
        );
    }

    staging.finish_writing()?;

    // Full manifest split_of + guards before writing any output files.
    let split = split_of(opts, &input_sha256, n > 0, || {
        merkle_hex_from_digests(std::mem::take(&mut state_shas))
    })?;
    drop(state_shas);
    check_split(opts, split.as_ref())?;
    let writes = opts.fix || opts.find_label_errors || opts.report_dir.is_some();
    if writes {
        check_outputs(opts)?;
    }

    // 1. Global duplicate ID resolution (`fix_ids`).
    let mut id_overrides: HashMap<usize, String> = HashMap::new();
    let mut last_dup_n: HashMap<String, usize> = HashMap::new();
    for idx in dup_id_indices {
        let old = id_arena.get(id_spans[idx]).to_string();
        let counter = last_dup_n.entry(old.clone()).or_default();
        let new_id = loop {
            *counter += 1;
            let cand = format!("{old}#{counter}");
            if seen_id_hashes.insert(sha256_128(cand.as_bytes())) {
                break cand;
            }
        };
        repairs.push(Repair::new(
            row_nums[idx] as usize,
            &new_id,
            "duplicate_id",
            "id",
            old.into(),
            new_id.clone().into(),
        ));
        id_overrides.insert(idx, new_id);
    }
    drop(seen_id_hashes);
    drop(last_dup_n);

    // 2. Global 1-indexed score detection (`fix_score_base`).
    let mut score_shifted_questions: HashSet<String> = HashSet::new();
    for (qi, (qid, q)) in q_list.iter().enumerate() {
        if q.qtype != QuestionType::Score {
            continue;
        }
        let acc = &mut score_accs[qi];
        if acc.count > 0 && acc.top * 50 >= acc.count && acc.all_in_1_to_levels {
            score_shifted_questions.insert(qid.clone());
            // Shift `label_interns[qi]` keys by -1 so `compact_labels` codes match shifted values
            // during Step 3 conflict resolution and Step 5 near-duplicate conflict checks.
            let mut shifted_intern = HashMap::with_capacity(label_interns[qi].len());
            for (k, code) in label_interns[qi].drain() {
                let new_k = match k.parse::<f64>() {
                    Ok(v) if v.fract() == 0.0 => (v as i64 - 1).to_string(),
                    Ok(v) => (v - 1.0).to_string(),
                    Err(_) => k,
                };
                shifted_intern.insert(new_k, code);
            }
            label_interns[qi] = shifted_intern;

            let samples = std::mem::take(&mut acc.repair_samples);
            let pushed = samples.len();
            let field = format!("ground_truth.{qid}");
            for (idx, row_num, before, v) in samples {
                let shifted = if v.fract() == 0.0 {
                    json!(v as i64 - 1)
                } else {
                    json!(v - 1.0)
                };
                let id = id_overrides
                    .get(&idx)
                    .cloned()
                    .unwrap_or_else(|| id_arena.get(id_spans[idx]).to_string());
                repairs.push(Repair::new(
                    row_num,
                    &id,
                    "score_offset",
                    &field,
                    before,
                    shifted,
                ));
            }
            repairs.record_extra_score_offset_rows(qid, acc.count.saturating_sub(pushed));
        }
    }
    drop(score_accs);

    let load_repaired_item = |idx: usize,
                              id_ovr: &HashMap<usize, String>,
                              score_shift: &HashSet<String>,
                              lbl_ovr: &HashMap<(usize, String), Option<Value>>|
     -> Result<DataItem> {
        let mut item = staging.read_item(stage_offs[idx], stage_lens[idx])?;
        if let Some(new_id) = id_ovr.get(&idx) {
            item.id = new_id.clone();
        }
        if !score_shift.is_empty()
            && let Some(gt) = item.ground_truth.as_mut()
        {
            for qid in score_shift {
                if let Some(val) = gt.get_mut(qid)
                    && let Some(v) = val.as_f64()
                {
                    *val = if v.fract() == 0.0 {
                        json!(v as i64 - 1)
                    } else {
                        json!(v - 1.0)
                    };
                }
            }
        }
        if !lbl_ovr.is_empty()
            && let Some(gt) = item.ground_truth.as_mut()
        {
            for (qid, _) in &q_list {
                if let Some(ovr) = lbl_ovr.get(&(idx, qid.clone())) {
                    match ovr {
                        Some(v) => {
                            gt.insert(qid.clone(), v.clone());
                        }
                        None => {
                            gt.remove(qid);
                        }
                    }
                }
            }
            if gt.is_empty() {
                item.ground_truth = None;
            }
        }
        Ok(item)
    };

    let row_id_of = |idx: usize, id_ovr: &HashMap<usize, String>| -> String {
        id_ovr
            .get(&idx)
            .cloned()
            .unwrap_or_else(|| id_arena.get(id_spans[idx]).to_string())
    };

    let has_disagreement =
        |group: &[usize], dropped: &HashSet<usize>, labels_flat: &[u16]| -> bool {
            for qi in 0..num_q {
                let mut first: Option<u16> = None;
                for &idx in group {
                    if dropped.contains(&idx) {
                        continue;
                    }
                    let c = labels_flat[idx * num_q + qi];
                    if c == u16::MAX {
                        continue;
                    }
                    match first {
                        None => first = Some(c),
                        Some(prev) if prev != c => return true,
                        _ => {}
                    }
                }
            }
            false
        };

    // 3. Exact duplicate detection & exact conflict resolution (`by_norm`).
    let mut dropped_rows: HashSet<usize> = HashSet::new();
    let mut label_overrides: HashMap<(usize, String), Option<Value>> = HashMap::new();
    let mut conflicts: Vec<DataItem> = Vec::new();

    {
        let mut by_norm: Vec<([u8; 16], u32)> = norm_hashes
            .into_iter()
            .enumerate()
            .map(|(i, h)| (h, i as u32))
            .collect();
        by_norm.par_sort_unstable();

        let mut conflict_groups: Vec<Vec<usize>> = Vec::new();
        let mut p = 0usize;
        while p < by_norm.len() {
            let h = by_norm[p].0;
            let mut q = p + 1;
            while q < by_norm.len() && by_norm[q].0 == h {
                q += 1;
            }
            if q - p > 1 {
                let grp: Vec<usize> = by_norm[p..q].iter().map(|&(_, idx)| idx as usize).collect();
                if has_disagreement(&grp, &dropped_rows, &compact_labels) {
                    conflict_groups.push(grp);
                }
            }
            p = q;
        }
        drop(by_norm);

        // Sort conflict groups by first row index for deterministic conflict numbering.
        conflict_groups.sort();
        for grp in conflict_groups {
            let loaded: Vec<DataItem> = grp
                .iter()
                .map(|&idx| {
                    load_repaired_item(
                        idx,
                        &id_overrides,
                        &score_shifted_questions,
                        &label_overrides,
                    )
                })
                .collect::<Result<_>>()?;
            let mut disputed: BTreeMap<String, BTreeMap<String, Vec<usize>>> = BTreeMap::new();
            for (qid, q) in &q_list {
                let mut by_lbl: BTreeMap<String, Vec<usize>> = BTreeMap::new();
                for (pos, item) in loaded.iter().enumerate() {
                    if let Some(lbl) = label_key(item, qid, q) {
                        by_lbl.entry(lbl).or_default().push(pos);
                    }
                }
                if by_lbl.len() > 1 {
                    disputed.insert(qid.clone(), by_lbl);
                }
            }
            if disputed.is_empty() {
                continue;
            }

            let mut verdicts = Vec::new();
            for (qid, by_lbl) in &disputed {
                let pick_value = |n_idx: usize| -> Value {
                    by_lbl
                        .values()
                        .nth(n_idx)
                        .and_then(|rows| rows.first())
                        .and_then(|&pos| loaded[pos].ground_truth.as_ref())
                        .and_then(|gt| gt.get(qid))
                        .cloned()
                        .unwrap_or_default()
                };
                let verdict = match opts.resolve_conflicts {
                    None => Verdict::Move,
                    Some(ConflictPolicy::Drop) => Verdict::Drop,
                    Some(ConflictPolicy::Majority) => {
                        let ranks: Vec<i64> = by_lbl.values().map(|v| v.len() as i64).collect();
                        let best = (0..ranks.len())
                            .find(|&a| (0..ranks.len()).all(|b| b == a || ranks[a] > ranks[b]));
                        best.map_or(Verdict::Move, |a| {
                            Verdict::Use(pick_value(a), "conflict_majority")
                        })
                    }
                    Some(ConflictPolicy::Newest) => {
                        let time_of = |&pos: &usize| -> Option<(i64, bool)> {
                            if opts.time_col.is_some() {
                                time_vals[grp[pos]]
                            } else {
                                Some((grp[pos] as i64, true))
                            }
                        };
                        let times: Option<Vec<(i64, bool)>> =
                            by_lbl.values().flatten().map(time_of).collect();
                        let kinds: BTreeSet<bool> = times.iter().flatten().map(|t| t.1).collect();
                        let ranks: Option<Vec<i64>> = by_lbl
                            .values()
                            .map(|rows| Some(rows.iter().filter_map(time_of).max()?.0))
                            .collect();
                        let ranks = ranks.filter(|_| kinds.len() == 1).unwrap_or_default();
                        let best = (0..ranks.len())
                            .find(|&a| (0..ranks.len()).all(|b| b == a || ranks[a] > ranks[b]));
                        best.map_or(Verdict::Move, |a| {
                            Verdict::Use(pick_value(a), "conflict_newest")
                        })
                    }
                };
                verdicts.push((qid, verdict));
            }

            if verdicts.iter().any(|(_, v)| matches!(v, Verdict::Drop)) {
                for (pos, &idx) in grp.iter().enumerate() {
                    dropped_rows.insert(idx);
                    repairs.push(Repair::dropped(
                        &Row {
                            row: row_nums[idx] as usize,
                            item: loaded[pos].clone(),
                        },
                        "conflict_dropped",
                    ));
                }
            } else if verdicts.iter().any(|(_, v)| matches!(v, Verdict::Move)) {
                let last_g = conflicts
                    .last()
                    .and_then(|c| c.metadata["conflict"]["group"].as_u64())
                    .unwrap_or(0);
                let labels_summary: BTreeMap<&String, Vec<&String>> = disputed
                    .iter()
                    .map(|(qid, m)| (qid, m.keys().collect()))
                    .collect();
                for (pos, &idx) in grp.iter().enumerate() {
                    let mut c_item = loaded[pos].clone();
                    c_item.metadata.insert(
                        "conflict".into(),
                        json!({
                            "group": last_g + 1,
                            "duplicates": "exact",
                            "labels": labels_summary,
                            "status": "moved",
                        }),
                    );
                    conflicts.push(c_item);
                    dropped_rows.insert(idx);
                    repairs.push(Repair::dropped(
                        &Row {
                            row: row_nums[idx] as usize,
                            item: loaded[pos].clone(),
                        },
                        "conflict_moved",
                    ));
                }
            } else {
                for (qid, verdict) in verdicts {
                    let Verdict::Use(value, rule) = verdict else {
                        continue;
                    };
                    let qi = q_list.iter().position(|(id, _)| id == qid).unwrap();
                    let new_lbl_code = {
                        let mut dummy = DataItem::new("", Value::Null, "");
                        dummy.ground_truth = Some(BTreeMap::from([(qid.clone(), value.clone())]));
                        match label_key(&dummy, qid, &q_list[qi].1) {
                            Some(k) => {
                                let intern = &mut label_interns[qi];
                                if let Some(&c) = intern.get(&k) {
                                    c
                                } else {
                                    let next = (intern.len().min(u16::MAX as usize - 1)) as u16;
                                    intern.insert(k, next);
                                    next
                                }
                            }
                            None => u16::MAX,
                        }
                    };
                    for &pos in disputed[qid].values().flatten() {
                        let idx = grp[pos];
                        let before = loaded[pos]
                            .ground_truth
                            .as_ref()
                            .and_then(|gt| gt.get(qid))
                            .cloned();
                        if let Some(before) = before
                            && before != value
                        {
                            label_overrides.insert((idx, qid.clone()), Some(value.clone()));
                            compact_labels[idx * num_q + qi] = new_lbl_code;
                            repairs.push(Repair::new(
                                row_nums[idx] as usize,
                                &loaded[pos].id,
                                rule,
                                &format!("ground_truth.{qid}"),
                                before,
                                value.clone(),
                            ));
                        }
                    }
                }
            }
        }
    }
    drop(time_vals);

    // 4. Optional `--find-label-errors` (deterministically sampled to 100,000 rows if larger).
    let mut label_errors = None;
    if opts.find_label_errors {
        let surviving: Vec<usize> = (0..n).filter(|i| !dropped_rows.contains(i)).collect();
        let chosen_positions = label_errors::sample_indices(
            surviving.len(),
            label_errors::MAX_LABEL_ERROR_ROWS,
            opts.seed,
        );
        let sampled_items: Vec<DataItem> = chosen_positions
            .into_iter()
            .map(|p| {
                let idx = surviving[p];
                load_repaired_item(
                    idx,
                    &id_overrides,
                    &score_shifted_questions,
                    &label_overrides,
                )
            })
            .collect::<Result<_>>()?;
        let prepared = prepare_file_items(&opts.file, sampled_items)?;
        let mut found = label_errors::find_sampled(&prepared, surviving.len(), questions, opts)?;

        if let Some(thresh) = opts.drop_label_errors {
            let mut id_to_idx: HashMap<String, usize> = HashMap::new();
            for s in &found.suspects {
                if s.label_quality_score < thresh {
                    id_to_idx.insert(s.id.clone(), usize::MAX);
                }
            }
            if !id_to_idx.is_empty() {
                for &idx in &surviving {
                    let id = row_id_of(idx, &id_overrides);
                    if let Some(slot) = id_to_idx.get_mut(&id) {
                        *slot = idx;
                    }
                }
                for suspect in &mut found.suspects {
                    if suspect.label_quality_score >= thresh {
                        continue;
                    }
                    let Some(&idx) = id_to_idx.get(&suspect.id).filter(|&&i| i != usize::MAX)
                    else {
                        continue;
                    };
                    if dropped_rows.contains(&idx) {
                        continue;
                    }
                    suspect.decision = Some("dropped".into());
                    let item = load_repaired_item(
                        idx,
                        &id_overrides,
                        &score_shifted_questions,
                        &label_overrides,
                    )?;
                    let other_q = item
                        .ground_truth
                        .as_ref()
                        .into_iter()
                        .flat_map(|gt| gt.keys())
                        .any(|qid| qid != &suspect.question && questions.contains_key(qid));
                    if other_q {
                        let before = item
                            .ground_truth
                            .as_ref()
                            .and_then(|gt| gt.get(&suspect.question))
                            .cloned()
                            .unwrap_or_default();
                        label_overrides.insert((idx, suspect.question.clone()), None);
                        if let Some(qi) = q_list.iter().position(|(id, _)| id == &suspect.question)
                        {
                            compact_labels[idx * num_q + qi] = u16::MAX;
                        }
                        repairs.push(Repair::new(
                            row_nums[idx] as usize,
                            &item.id,
                            "label_error_dropped",
                            &format!("ground_truth.{}", suspect.question),
                            before,
                            Value::Null,
                        ));
                    } else {
                        dropped_rows.insert(idx);
                        repairs.push(Repair::dropped(
                            &Row {
                                row: row_nums[idx] as usize,
                                item,
                            },
                            "label_error_dropped",
                        ));
                    }
                }
            }
        }
        label_errors = Some(found);
    }

    // 5. Near-duplicate conflict check (`NEAR_DUPLICATE_CONFLICT`) via template hash + disk-backed LSH.
    let mut near_conflict_count = 0usize;
    let mut near_conflict_samples: Vec<String> = Vec::new();
    if opts.dedup_sim > 0.0 {
        let mut uf = DisjointSet::new(n);
        let mut by_tmpl: Vec<([u8; 16], u32)> = tmpl_hashes
            .into_iter()
            .enumerate()
            .filter_map(|(i, opt)| (!dropped_rows.contains(&i)).then_some((opt?, i as u32)))
            .collect();
        by_tmpl.par_sort_unstable();
        let mut p = 0usize;
        while p < by_tmpl.len() {
            let h = by_tmpl[p].0;
            let first = by_tmpl[p].1 as usize;
            let mut q = p + 1;
            while q < by_tmpl.len() && by_tmpl[q].0 == h {
                uf.union(first, by_tmpl[q].1 as usize);
                q += 1;
            }
            p = q;
        }
        drop(by_tmpl);

        if let Some(ref m) = mh {
            for &idx in &dropped_rows {
                has_sig[idx] = 0;
            }
            let stg_ref = &staging;
            let offs_ref = &stage_offs;
            let lens_ref = &stage_lens;
            run_lsh_union(
                &bands,
                &has_sig,
                &mut uf,
                m,
                opts.dedup_sim,
                |idx| {
                    let item = stg_ref.read_item(offs_ref[idx], lens_ref[idx])?;
                    Ok(normalize_state_for_leakage(&item.state_text()))
                },
                Some("Doctor near-dup LSH"),
            )?;
            drop(bands);
            drop(has_sig);
        }

        let mut roots: Vec<(u32, u32)> = (0..n)
            .filter(|i| !dropped_rows.contains(i))
            .map(|i| (uf.find(i) as u32, i as u32))
            .collect();
        roots.par_sort_unstable();

        let mut p = 0usize;
        while p < roots.len() {
            let r = roots[p].0;
            let mut q = p + 1;
            while q < roots.len() && roots[q].0 == r {
                q += 1;
            }
            if q - p > 1 {
                let grp: Vec<usize> = roots[p..q].iter().map(|&(_, idx)| idx as usize).collect();
                if has_disagreement(&grp, &dropped_rows, &compact_labels) {
                    let loaded: Vec<DataItem> = grp
                        .iter()
                        .map(|&idx| {
                            load_repaired_item(
                                idx,
                                &id_overrides,
                                &score_shifted_questions,
                                &label_overrides,
                            )
                        })
                        .collect::<Result<_>>()?;
                    let mut disputed: BTreeMap<String, Vec<String>> = BTreeMap::new();
                    for (qid, q) in &q_list {
                        let lbls: BTreeSet<String> = loaded
                            .iter()
                            .filter_map(|it| label_key(it, qid, q))
                            .collect();
                        if lbls.len() > 1 {
                            disputed.insert(qid.clone(), lbls.into_iter().collect());
                        }
                    }
                    if !disputed.is_empty() {
                        let last_g = conflicts
                            .last()
                            .and_then(|c| c.metadata["conflict"]["group"].as_u64())
                            .unwrap_or(0);
                        near_conflict_count += loaded.len();
                        for mut item in loaded {
                            if near_conflict_samples.len() < 5 {
                                near_conflict_samples.push(item.id.clone());
                            }
                            item.metadata.insert(
                                "conflict".into(),
                                json!({
                                    "group": last_g + 1,
                                    "duplicates": "near",
                                    "labels": disputed,
                                    "status": "kept",
                                }),
                            );
                            conflicts.push(item);
                        }
                    }
                }
            }
            p = q;
        }
    } else {
        drop(tmpl_hashes);
        drop(bands);
        drop(has_sig);
    }
    drop(compact_labels);
    drop(label_interns);
    drop(stage_offs);
    drop(stage_lens);
    drop(row_nums);
    drop(id_spans);
    drop(id_arena);

    // 6. Pass 2: Sequential stream over `StagingFile` -> post-drop finding checks + atomic
    //    `--fix` write + VerifyStream + StreamingTruncation + TrajectoryAccumulator.
    let verify_cfg = DatasetVerifyConfig {
        checkpoint: opts
            .model
            .as_ref()
            .map_or(Checkpoint::English, |m| m.family),
        chunk_strategy: opts.chunk_strategy.unwrap_or_default(),
        multi_label: any_multi_label,
        dedup_sim: opts.dedup_sim,
        ..DatasetVerifyConfig::default()
    };
    let mut verify_stream = VerifyStream::new(
        &verify_cfg,
        questions,
        vec!["dataset".to_string()],
        None,
        None,
    )?;
    let mut trunc_acc = match &opts.model {
        Some(spec) => match StreamingTruncation::try_new(spec, questions, opts.chunk_strategy)? {
            Ok(acc) => Some(acc),
            Err(why) => {
                notes.push(why);
                None
            }
        },
        None => {
            notes.push("The truncation audit needs a model: name it with --checkpoint.".into());
            None
        }
    };
    let mut traj_acc = trajectory::TrajectoryAccumulator::new(opts.model.as_ref())?;

    // Post-drop finding accumulators (computed ONLY over surviving repaired items in Pass 2).
    struct PostScoreAcc {
        count: usize,
        outside_count: usize,
        outside_samples: Vec<String>,
        all_ge_one: bool,
    }
    let mut post_score_accs: Vec<PostScoreAcc> = (0..num_q)
        .map(|_| PostScoreAcc {
            count: 0,
            outside_count: 0,
            outside_samples: Vec::new(),
            all_ge_one: true,
        })
        .collect();
    let mut unknown_label_counts: Vec<BTreeMap<String, usize>> =
        (0..num_q).map(|_| BTreeMap::new()).collect();
    let mut unknown_label_rows: Vec<(usize, Vec<String>)> = vec![(0, Vec::new()); num_q];
    let mut orphan_counts: BTreeMap<String, (usize, Vec<String>)> = BTreeMap::new();
    let mut leaky_col_counts: BTreeMap<String, (usize, Vec<String>)> = BTreeMap::new();
    let mut post_node_status: BTreeMap<String, Option<bool>> = BTreeMap::new();
    let mut lost_char_count = 0usize;
    let mut lost_char_samples: Vec<String> = Vec::new();
    let mut seen_post_norm: HashSet<[u8; 16]> = HashSet::new();
    let mut exact_dup_count = 0usize;
    let mut exact_dup_samples: Vec<String> = Vec::new();
    let mut label_counts: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    let mut est_lengths: Vec<u32> = Vec::new();
    let collect_est_lengths = trunc_acc.is_none();

    let mut run_pass2 = |mut out_writer: Option<
        &mut HashingWriter<&mut std::io::BufWriter<std::fs::File>>,
    >|
     -> Result<usize> {
        let mut seq = staging.open_seq_reader()?;
        let mut line = String::new();
        let mut batch_items: Vec<DataItem> = Vec::with_capacity(STREAM_BATCH_ROWS);
        let mut batch_bytes = 0usize;
        let mut kept_rows = 0usize;
        let pb2 = super::dataset::data_progress(Some(n as u64), "Doctor pass 2");

        let mut flush_batch = |items: &mut Vec<DataItem>,
                               writer: &mut Option<
            &mut HashingWriter<&mut std::io::BufWriter<std::fs::File>>,
        >|
         -> Result<()> {
            if items.is_empty() {
                return Ok(());
            }
            if is_taxonomy(questions) {
                let obj_states = items.iter().filter_map(|it| it.state.as_object());
                for (col, (_, labels)) in node_columns(obj_states, questions, |id, _, val| {
                    !matches!(read_label(&questions[id], val), Label::Unknown)
                }) {
                    let slot = post_node_status.entry(col).or_insert(None);
                    if labels == Some(true) {
                        *slot = Some(true);
                    } else if slot.is_none() {
                        *slot = labels;
                    }
                }
            }
            // Post-drop checks computed in parallel for state text hashes & replacement chars.
            let batch_norm: Vec<([u8; 16], bool)> = items
                .par_iter()
                .map(|it| {
                    let st = it.state_text();
                    let h = sha256_128(normalize_state_for_leakage(&st).as_bytes());
                    (h, st.contains(char::REPLACEMENT_CHARACTER))
                })
                .collect();
            for (item, (nh, has_repl)) in items.iter().zip(batch_norm) {
                record_item_labels(&mut label_counts, item, questions);
                if !seen_post_norm.insert(nh) {
                    exact_dup_count += 1;
                    if exact_dup_samples.len() < 5 {
                        exact_dup_samples.push(item.id.clone());
                    }
                }
                if has_repl {
                    lost_char_count += 1;
                    if lost_char_samples.len() < 5 {
                        lost_char_samples.push(item.id.clone());
                    }
                }
                if let Some(gt) = &item.ground_truth {
                    for k in gt.keys() {
                        if !questions.contains_key(k) {
                            let e = orphan_counts.entry(k.clone()).or_insert((0, Vec::new()));
                            e.0 += 1;
                            if e.1.len() < 5 {
                                e.1.push(item.id.clone());
                            }
                        }
                    }
                }
                if let Some(obj) = item.state.as_object() {
                    for key in obj.keys() {
                        let lower = key.to_lowercase();
                        let prefixes = ["gt_", "gt:", "label_", "label:", "target_", "target:"];
                        let bare = prefixes
                            .iter()
                            .find_map(|p| lower.strip_prefix(p))
                            .unwrap_or(&lower);
                        if matches!(lower.as_str(), "label" | "target" | "ground_truth")
                            || questions.keys().any(|qid| qid.to_lowercase() == bare)
                        {
                            let e = leaky_col_counts
                                .entry(key.clone())
                                .or_insert((0, Vec::new()));
                            e.0 += 1;
                            if e.1.len() < 5 {
                                e.1.push(item.id.clone());
                            }
                        }
                    }
                }
                for (qi, (qid, q)) in q_list.iter().enumerate() {
                    let Some(raw) = item.ground_truth.as_ref().and_then(|gt| gt.get(qid)) else {
                        continue;
                    };
                    if matches!(read_label(q, raw), Label::Unknown) {
                        *unknown_label_counts[qi].entry(raw.to_string()).or_default() += 1;
                        unknown_label_rows[qi].0 += 1;
                        if unknown_label_rows[qi].1.len() < 5 {
                            unknown_label_rows[qi].1.push(item.id.clone());
                        }
                    }
                    if q.qtype == QuestionType::Score
                        && let Some(v) = raw.as_f64()
                    {
                        let levels = q.render_options().len() as f64;
                        let acc = &mut post_score_accs[qi];
                        acc.count += 1;
                        if v < 1.0 {
                            acc.all_ge_one = false;
                        }
                        if !(0.0..=levels - 1.0).contains(&v) {
                            acc.outside_count += 1;
                            if acc.outside_samples.len() < 5 {
                                acc.outside_samples.push(item.id.clone());
                            }
                        }
                    }
                }
            }
            if let Some(hw) = writer.as_deref_mut() {
                let encoded: Vec<Vec<u8>> = items
                    .par_iter()
                    .map(|it| -> Result<Vec<u8>> {
                        let mut v = serde_json::to_vec(it)?;
                        v.push(b'\n');
                        Ok(v)
                    })
                    .collect::<Result<_>>()?;
                for bytes in encoded {
                    hw.write_all(&bytes)?;
                }
            }
            let base = kept_rows;
            kept_rows += items.len();
            let raw_batch = std::mem::take(items);
            traj_acc.push_batch(&raw_batch)?;
            let prepared = prepare_file_items(&opts.file, raw_batch)?;
            verify_stream.push_batch(0, &prepared, base)?;
            if let Some(ref mut ta) = trunc_acc {
                ta.push_batch(&prepared)?;
            } else if collect_est_lengths {
                let batch_est: Vec<u32> = prepared
                    .par_iter()
                    .map(|it| estimate_tokens(&it.state_text()) as u32)
                    .collect();
                est_lengths.extend(batch_est);
            }
            Ok(())
        };

        for idx in 0..n {
            line.clear();
            let bytes_read = seq.read_line(&mut line)?;
            if bytes_read == 0 {
                break;
            }
            if dropped_rows.contains(&idx) {
                continue;
            }
            let mut item: DataItem = serde_json::from_str(&line)?;
            if let Some(new_id) = id_overrides.get(&idx) {
                item.id = new_id.clone();
            }
            if !score_shifted_questions.is_empty()
                && let Some(gt) = item.ground_truth.as_mut()
            {
                for qid in &score_shifted_questions {
                    if let Some(val) = gt.get_mut(qid)
                        && let Some(v) = val.as_f64()
                    {
                        *val = if v.fract() == 0.0 {
                            json!(v as i64 - 1)
                        } else {
                            json!(v - 1.0)
                        };
                    }
                }
            }
            if !label_overrides.is_empty()
                && let Some(gt) = item.ground_truth.as_mut()
            {
                for (qid, _) in &q_list {
                    if let Some(ovr) = label_overrides.get(&(idx, qid.clone())) {
                        match ovr {
                            Some(v) => {
                                gt.insert(qid.clone(), v.clone());
                            }
                            None => {
                                gt.remove(qid);
                            }
                        }
                    }
                }
                if gt.is_empty() {
                    item.ground_truth = None;
                }
            }
            batch_bytes += bytes_read;
            batch_items.push(item);
            if batch_items.len() >= STREAM_BATCH_ROWS || batch_bytes >= STREAM_BATCH_BYTES {
                pb2.inc(batch_items.len() as u64);
                flush_batch(&mut batch_items, &mut out_writer)?;
                batch_bytes = 0;
            }
        }
        if !batch_items.is_empty() {
            pb2.inc(batch_items.len() as u64);
            flush_batch(&mut batch_items, &mut out_writer)?;
        }
        pb2.finish_and_clear();
        Ok(kept_rows)
    };

    let mut output_record = None;
    let kept_rows = if let Some(out) = &opts.out {
        std::fs::create_dir_all(folder(out))?;
        let mut sha = String::new();
        let mut rows_written = 0usize;
        write_file_atomic_or_direct(out, |buf_writer| {
            let mut hw = HashingWriter::new(buf_writer);
            rows_written = run_pass2(Some(&mut hw))?;
            sha = hw.finish_hex()?;
            Ok(())
        })
        .with_context(|| format!("Failed to write {}", out.display()))?;
        output_record = Some(FileRecord {
            path: out.display().to_string(),
            sha256: sha,
            rows: rows_written,
        });
        rows_written
    } else {
        run_pass2(None)?
    };
    drop(staging);
    drop(seen_post_norm);

    // Exclude taxonomy non-label input columns named like nodes from `TARGET_KEY_IN_STATE`.
    for (col, status) in post_node_status {
        if status == Some(false) {
            leaky_col_counts.remove(&col);
        }
    }

    let verify_report = verify_stream.finish(Vec::new(), None)?;
    let (truncation, text_lengths) = match trunc_acc.map(StreamingTruncation::finish) {
        Some((audit, summary)) => (Some(audit), summary),
        None => {
            est_lengths.par_sort_unstable();
            let model_limit = opts.model.as_ref().map(|spec| spec.family.context_window());
            (
                None,
                build_length_summary_u32(&est_lengths, "estimated_tokens", model_limit, None),
            )
        }
    };
    drop(est_lengths);
    let trajectories = traj_acc.finish().map(|(audit, traj_findings)| {
        extra_findings.extend(traj_findings);
        audit
    });

    // Assemble findings matching in-memory doctor.
    let mut findings = repairs.to_findings();
    findings.append(&mut extra_findings);

    // Orphan GT keys
    let qids: Vec<String> = questions.keys().cloned().collect();
    for (key, (cnt, samples)) in orphan_counts {
        let near = nearest(&key, &qids).map(|(i, _)| qids[i].as_str());
        let (message, remedy) = if is_path_label(&key, questions) {
            (
                format!("The labels under '{key}' are no path through the taxonomy"),
                "write each one as a path of options (`cards/lost_or_stolen`), or as one label per level"
                    .to_string(),
            )
        } else if key == "default" {
            (
                "The `label` column does not say which question it answers".to_string(),
                "name it: `--label-map <question>=label`".to_string(),
            )
        } else {
            (
                format!("The schema has no question '{key}', but rows have a label for it"),
                format!(
                    "map the column to a question with `--label-map {}=<column>`, or add the question to the schema",
                    near.unwrap_or("<question>")
                ),
            )
        };
        findings.push(finding(
            "ORPHAN_GROUND_TRUTH_KEY",
            Warn,
            cnt,
            message,
            remedy.as_str(),
            samples,
        ));
    }

    // Unknown & score out-of-range labels
    for (qi, (qid, q)) in q_list.iter().enumerate() {
        let unknown = &unknown_label_counts[qi];
        if !unknown.is_empty() {
            let numbers = q.qtype == QuestionType::Choice
                && unknown
                    .keys()
                    .all(|l| l.trim_matches('"').trim().parse::<usize>().is_ok());
            let mut labels_sorted: Vec<(&String, &usize)> = unknown.iter().collect();
            labels_sorted.sort_by_key(|(_, rows)| std::cmp::Reverse(**rows));
            let more = labels_sorted.len().saturating_sub(8);
            let shown: Vec<String> = labels_sorted
                .into_iter()
                .take(8)
                .map(|(l, rows)| format!("{l} ({rows})"))
                .collect();
            let more_txt = if more > 0 {
                format!(", and {more} more")
            } else {
                String::new()
            };
            let (code, remedy) = match q.qtype {
                QuestionType::Choice if numbers => (
                    "OOV_CHOICE_LABEL",
                    format!(
                        "if they number the options from 0, run `lemmata dataset import --int-labels-from-schema`. Else map each one: `--value-map {qid}:<label>=<option>`"
                    ),
                ),
                QuestionType::Choice => (
                    "OOV_CHOICE_LABEL",
                    format!(
                        "map each one with `lemmata dataset import --value-map {qid}:<label>=<option>`, or add it to the schema"
                    ),
                ),
                _ => (
                    "MALFORMED_TARGET_VALUE",
                    format!(
                        "correct them, or map each one with `lemmata dataset import --value-map {qid}:<label>=<value>`. Other commands skip such rows"
                    ),
                ),
            };
            findings.push(finding(
                code,
                Fail,
                unknown_label_rows[qi].0,
                format!(
                    "Question '{qid}': labels are not options and not close to one: {}{more_txt}",
                    shown.join(", ")
                ),
                remedy.as_str(),
                unknown_label_rows[qi].1.clone(),
            ));
        }

        if q.qtype == QuestionType::Score {
            let levels = q.render_options().len() as f64;
            let acc = &post_score_accs[qi];
            let no_zero = acc.count > 0 && acc.all_ge_one;
            let from_one =
                "if the scores count from 1, run `lemmata dataset import --score-offset -1`";
            if acc.outside_count > 0 {
                let why = if no_zero {
                    ""
                } else {
                    ", and level 0 is in use"
                };
                findings.push(finding(
                    "SCORE_OUT_OF_RANGE",
                    Fail,
                    acc.outside_count,
                    format!(
                        "Question '{qid}': scores are outside 0..={}{why}",
                        levels - 1.0
                    ),
                    no_zero.then_some(from_one).or(Some("correct them")),
                    acc.outside_samples.clone(),
                ));
            } else if no_zero {
                findings.push(finding(
                    "SCORE_BASE_UNCLEAR",
                    Warn,
                    acc.count,
                    format!(
                        "Question '{qid}': no row has level 0, and none has {levels}, so the scores may count from 0 or from 1"
                    ),
                    from_one,
                    Vec::new(),
                ));
            }
        }
    }

    for (column, (cnt, samples)) in leaky_col_counts {
        findings.push(finding(
            "TARGET_KEY_IN_STATE",
            Fail,
            cnt,
            format!("The model reads the column '{column}', which is named like a label"),
            "`--fix --drop-leaky-cols` moves it to `metadata`, which the model does not read",
            samples,
        ));
    }
    if lost_char_count > 0 {
        findings.push(finding(
            "LOST_CHARACTERS",
            Warn,
            lost_char_count,
            "The text has U+FFFD characters: another program lost what was there".into(),
            "export these rows again from their source",
            lost_char_samples,
        ));
    }
    if exact_dup_count > 0 {
        findings.push(finding(
            "EXACT_DUPLICATES",
            Warn,
            exact_dup_count,
            "Rows repeat the text of an earlier row, with the same labels".into(),
            "`dataset split` keeps them in one split, and its `--dedup-action drop-exact` drops them",
            exact_dup_samples,
        ));
    }
    if near_conflict_count > 0 {
        findings.push(finding(
            "NEAR_DUPLICATE_CONFLICT",
            Warn,
            near_conflict_count,
            "Almost the same text has different labels. It can be right, so the rows stay".into(),
            "compare them: `--fix` or `--report-dir` lists them in conflicts.jsonl, with the status `kept`",
            near_conflict_samples,
        ));
    }

    let own = [
        "DUPLICATE_ITEM_IDS",
        "EMPTY_STATE_TEXT",
        "ORPHAN_GROUND_TRUTH_KEY",
        "OOV_CHOICE_LABEL",
        "MALFORMED_TARGET_VALUE",
        "SCORE_ONE_INDEXED",
        "SCORE_OUT_OF_RANGE",
        "CONFLICTING_DUPLICATE_LABELS",
        "TARGET_KEY_IN_STATE",
    ];
    let audited = ["STATE_TRUNCATION_DETECTED", "TRUNCATION_LABEL_COLLISION"];
    let budget = [
        "OPTION_EXCEEDS_48_TOKENS",
        "HEAD_BUDGET_TOURNAMENT_FALLBACK",
    ];
    let no_model = opts.model.is_none();
    for f in verify_report.findings {
        let code = f.code.as_str();
        if own.contains(&code)
            || (audited.contains(&code) && (no_model || truncation.is_some()))
            || (budget.contains(&code) && no_model)
        {
            continue;
        }
        findings.push(finding(
            &f.code,
            f.severity,
            0,
            f.message,
            f.remediation.as_deref(),
            f.sample_ids,
        ));
    }
    findings.extend(truncation.iter().flat_map(|t| t.findings(kept_rows)));

    for f in &mut findings {
        f.fixed = f.fixable && opts.fix;
    }
    findings.sort_by_key(|f| std::cmp::Reverse(f.severity));

    if repairs.total_repairs > repairs.repairs.len() {
        notes.push(format!(
            "Recorded first {} of {} total repairs in doctor_report.json (finding counts reflect all rows).",
            repairs.repairs.len(),
            repairs.total_repairs
        ));
    }

    let total_repairs =
        (repairs.total_repairs > repairs.repairs.len()).then_some(repairs.total_repairs);
    let split_labels = load_manifest_split_labels(
        opts,
        &input_sha256,
        output_record.as_ref().map(|o| o.sha256.as_str()),
    );

    let mut report = DoctorReport {
        kind: REPORT_KIND.into(),
        input: FileRecord {
            path: opts.file.display().to_string(),
            sha256: input_sha256,
            rows: total_input_rows,
        },
        output: output_record,
        review_files: Vec::new(),
        findings,
        label_mappings: repairs.label_mappings(),
        repairs: repairs.repairs,
        truncation,
        trajectories,
        label_errors,
        drift: None,
        notes,
        total_repairs,
        label_counts,
        split_labels,
        text_lengths,
    };

    if writes {
        let dir = report_dir(opts);
        let conflicts_path = dir.join(CONFLICTS_FILE);
        if !conflicts.is_empty() || conflicts_path.exists() {
            let rec = write_jsonl_atomic(&conflicts_path, conflicts.iter())?;
            report.review_files.push(rec);
        }
        if let Some(errors) = &report.label_errors {
            let path = dir.join(SUSPECTS_FILE);
            let rec = write_jsonl_atomic(&path, errors.suspects.iter())?;
            report.review_files.push(rec);
        }
        write_report_atomic(&dir.join(REPORT_FILE), &report)?;
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn questions() -> Questions {
        BTreeMap::from([(
            "team".into(),
            Question::new_choice("?", vec!["billing".into(), "technical".into()]),
        )])
    }

    fn row(row: usize, text: &str, label: &str) -> Row {
        let mut item = DataItem::new(format!("r{row}"), text.into(), "");
        item.ground_truth = Some(BTreeMap::from([("team".into(), label.into())]));
        Row { row, item }
    }

    fn labels(doctor: &Doctor) -> Vec<String> {
        let label = |r: &Row| {
            format!(
                "{} {}",
                r.item.id,
                label_key(&r.item, "team", &doctor.questions["team"]).unwrap()
            )
        };
        doctor.rows.iter().map(label).collect()
    }

    #[test]
    fn clusters_are_numbered_by_their_first_row() {
        let words = "apple river stone cloud lamp horse paper glass wheel bread salt cabin";
        let customer = |(i, word)| {
            let mut item = row(i, word, "billing").item;
            item.metadata.insert("customer".into(), json!(i % 5));
            item
        };
        let items: Vec<DataItem> = words.split(' ').enumerate().map(customer).collect();
        let opts = DoctorOptions::new("train.jsonl");
        let found = clusters(&items, Some("customer"), &questions(), &opts).unwrap();
        assert_eq!(found, [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1]);
    }

    /// `--interactive` without a terminal: the answers come from a text.
    #[test]
    fn a_person_decides_and_the_end_of_the_input_changes_nothing() {
        let (opts, questions) = (DoctorOptions::new("raw.jsonl"), questions());
        let decide = |answers: &str| {
            let mut doctor = Doctor::new(&opts, &questions);
            doctor.rows = vec![
                row(1, "charged twice", "billing"),
                row(2, "charged twice", "technical"),
                row(3, "it is down", "billing"),
                row(4, "it is down", "technical"),
                row(5, "no conflict here", "billing"),
            ];
            let (mut input, mut output) = (answers.as_bytes(), Vec::new());
            doctor
                .resolve_conflicts(&mut Some((&mut input, &mut output)))
                .unwrap();
            (
                labels(&doctor),
                doctor.conflicts.len(),
                String::from_utf8(output).unwrap(),
            )
        };
        let (rows, moved, asked) = decide("x\n2\nd\n");
        assert_eq!(
            (rows, moved),
            (
                vec![
                    "r1 technical".into(),
                    "r2 technical".into(),
                    "r5 billing".into()
                ],
                0
            )
        );
        assert!(
            asked.contains("charged twice") && asked.contains("Please answer 1, 2, d, s."),
            "{asked}"
        );
        assert_eq!(decide("1\n").0, ["r1 billing", "r2 billing", "r5 billing"]);
        assert_eq!(decide("1\n").1, 2);
        assert_eq!(decide("").0, ["r5 billing"]);
    }

    #[test]
    fn suspects_are_dropped_below_the_threshold_and_judged_above_it() {
        let suspect = |id: &str, quality: f64| SuspectedLabel {
            id: id.into(),
            question: "team".into(),
            text: String::new(),
            given_label: "billing".into(),
            suggested_label: "technical".into(),
            self_confidence: 0.1,
            suggested_prob: 0.9,
            normalized_margin: -0.8,
            entropy: 0.5,
            label_quality_score: quality,
            decision: None,
            suggested_value: "technical".into(),
        };
        let questions = questions();
        let opts = DoctorOptions {
            drop_label_errors: Some(0.2),
            ..DoctorOptions::new("train.jsonl")
        };
        let decide = |answers: Option<&str>| {
            let mut doctor = Doctor::new(&opts, &questions);
            doctor.rows = (1..=5).map(|i| row(i, "text", "billing")).collect();
            let mut suspects = [
                ("r1", 0.1),
                ("r2", 0.2),
                ("r3", 0.3),
                ("r4", 0.4),
                ("r5", 0.5),
            ]
            .map(|(id, q)| suspect(id, q));
            let (mut input, mut output) = (answers.unwrap_or_default().as_bytes(), Vec::new());
            let mut terminal: Option<Terminal> = Some((&mut input, &mut output));
            if answers.is_none() {
                terminal = None;
            }
            doctor.judge_suspects(&mut suspects, &mut terminal).unwrap();
            (
                labels(&doctor),
                suspects.map(|s| s.decision.unwrap_or_default()),
            )
        };
        let (rows, decisions) = decide(None);
        assert_eq!(
            rows,
            ["r2 billing", "r3 billing", "r4 billing", "r5 billing"]
        );
        assert_eq!(decisions, ["dropped", "", "", "", ""]);
        let (rows, decisions) = decide(Some("k\na\nd\n"));
        assert_eq!(rows, ["r2 billing", "r3 technical", "r5 billing"]);
        assert_eq!(decisions, ["dropped", "kept", "accepted", "dropped", ""]);

        // The right answer to another question stays.
        let mut questions = questions.clone();
        questions.insert("vip".into(), questions["team"].clone());
        let mut doctor = Doctor::new(&opts, &questions);
        doctor.rows = vec![row(1, "text", "billing")];
        let labels = doctor.rows[0].item.ground_truth.as_mut().unwrap();
        labels.insert("vip".into(), "billing".into());
        doctor
            .judge_suspects(&mut [suspect("r1", 0.1)], &mut None)
            .unwrap();
        let left = json!(doctor.rows[0].item.ground_truth);
        assert_eq!(left, json!({"vip": "billing"}));
        let repair = &doctor.repairs[0];
        let change = (&repair.field[..], &repair.before, &repair.after);
        assert_eq!(
            change,
            ("ground_truth.team", &json!("billing"), &Value::Null)
        );
    }

    #[test]
    fn mojibake_is_decoded_and_real_text_is_not() {
        for (broken, text) in [
            ("cafÃ©", "café"),
            ("Itâ€™s 5â‚¬", "It’s 5€"),
            ("Ã\u{A0} bientÃ´t", "à bientôt"),
            ("ðŸ™‚", "🙂"),
        ] {
            assert_eq!(fix_mojibake(broken).as_deref(), Some(text));
            assert_eq!(fix_mojibake(text), None);
        }
        for text in [
            "Ã é",
            "SÃO PAULO",
            "«Ça», dit-il — à demain…",
            "£5 ± 1°",
            "Â",
            "naïve Zoë",
        ] {
            assert_eq!(fix_mojibake(text), None, "{text}");
        }
    }

    /// Persian needs the joiners, and text from right to left needs the marks of its direction. In
    /// other text nobody sees them.
    #[test]
    fn invisible_characters_stay_where_the_text_needs_them() {
        for (text, clean) in [
            ("\u{645}\u{6CC}\u{200C}\u{62E}\u{648} C#\u{200F}.", None),
            ("pass\u{200C}word \u{200E}1\u{AD}2", Some("password 12")),
            ("page 1\u{C}page 2", Some("page 1\npage 2")),
            (
                "\u{1B}[1;31mFAILED\u{1B}[0m test_a\u{1B}[",
                Some("FAILED test_a["),
            ),
        ] {
            assert_eq!(drop_invisible(text).as_deref(), clean, "{text:?}");
        }
    }

    #[test]
    fn streaming_doctor_matches_in_memory_doctor_on_messy_jsonl() {
        let dir = std::env::temp_dir().join(format!(
            "lemmata_stream_doc_test_{}_{}",
            std::process::id(),
            std::time::UNIX_EPOCH.elapsed().map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let input = dir.join("messy.jsonl");
        let mut bytes = Vec::from(&b"\xEF\xBB\xBF"[..]);
        let lines = [
            r#"{"id":"a1","text":"cafÃ© order issue with double charge","team":"Billing"}"#,
            r#"{"id":"a1","text":"broken\u200b login screen on ios app","team":"technicall"}"#,
            r#"{"id":"a3","text":"   ","team":"billing"}"#,
            r#"{"id":"a4","text":"exact duplicate text with same label","team":"billing"}"#,
            r#"{"id":"a5","text":"exact duplicate text with same label","team":"billing"}"#,
            r#"{"id":"a6","text":"conflicting exact text here","team":"billing"}"#,
            r#"{"id":"a7","text":"conflicting exact text here","team":"technical"}"#,
            r#"{"id":"a8","text":"near duplicate payment issue ticket 1001 failed","team":"billing"}"#,
            r#"{"id":"a9","text":"near duplicate payment issue ticket 1002 failed","team":"technical"}"#,
        ];
        for l in lines {
            bytes.extend_from_slice(l.as_bytes());
            bytes.push(b'\n');
        }
        std::fs::write(&input, bytes).unwrap();

        let out_mem = dir.join("mem_out.jsonl");
        let dir_mem = dir.join("mem_rep");
        let mut opts_mem = DoctorOptions::new(&input);
        opts_mem.fix = true;
        opts_mem.out = Some(out_mem.clone());
        opts_mem.report_dir = Some(dir_mem);
        let mut no_term = None;
        let rep_mem = examine_in_memory(&opts_mem, &questions(), &mut no_term).unwrap();

        let out_str = dir.join("str_out.jsonl");
        let dir_str = dir.join("str_rep");
        let mut opts_str = DoctorOptions::new(&input);
        opts_str.fix = true;
        opts_str.out = Some(out_str.clone());
        opts_str.report_dir = Some(dir_str);
        let rep_str = examine_streaming(&opts_str, &questions()).unwrap();

        assert_eq!(rep_mem.input.rows, rep_str.input.rows);
        assert_eq!(rep_mem.input.sha256, rep_str.input.sha256);
        assert_eq!(
            rep_mem.output.as_ref().unwrap().rows,
            rep_str.output.as_ref().unwrap().rows
        );
        assert_eq!(
            std::fs::read_to_string(&out_mem).unwrap(),
            std::fs::read_to_string(&out_str).unwrap(),
            "streaming doctor output JSONL must match in-memory doctor byte-for-byte"
        );
        let codes = |r: &DoctorReport| -> BTreeSet<(String, usize)> {
            r.findings
                .iter()
                .map(|f| (f.code.clone(), f.rows))
                .collect()
        };
        assert_eq!(codes(&rep_mem), codes(&rep_str));
        assert_eq!(rep_mem.label_counts, rep_str.label_counts);
        assert_eq!(rep_mem.text_lengths, rep_str.text_lengths);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn streaming_doctor_handles_one_indexed_scores_multi_question_conflicts_dropped_findings_and_taxonomy()
     {
        let dir = std::env::temp_dir().join(format!(
            "lemmata_stream_doc_edge_{}_{}",
            std::process::id(),
            std::time::UNIX_EPOCH.elapsed().map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. 1-indexed scores (1..=3 on 3-level rubric), multi-question exact conflicts resolved
        //    by majority, near-duplicate conflict on shifted score, plus a tied exact-conflict pair
        //    moved/dropped whose bad fields (U+FFFD, orphan GT key, OOV label, leaky col) must NOT
        //    pollute post-drop findings.
        let mut qs = Questions::new();
        qs.insert(
            "team".into(),
            Question::new_choice("?", vec!["billing".into(), "technical".into()]),
        );
        qs.insert(
            "urgency".into(),
            Question::new_score("?", vec!["low".into(), "med".into(), "high".into()]),
        );
        let input = dir.join("edge.jsonl");
        let lines = [
            // Majority conflict on BOTH `team` and `urgency` (2 vs 1): 1 row repaired across 2 questions!
            r#"{"id":"m1","text":"duplicate login error on mobile app today","team":"billing","urgency":1}"#,
            r#"{"id":"m2","text":"duplicate login error on mobile app today","team":"billing","urgency":1}"#,
            r#"{"id":"m3","text":"duplicate login error on mobile app today","team":"technical","urgency":3}"#,
            // Near-duplicate of m1..m3 (only ticket number differs), with urgency=3 (shifted 2 vs shifted 0) -> NEAR_DUPLICATE_CONFLICT!
            r#"{"id":"n1","text":"duplicate login error on mobile app today 999","team":"billing","urgency":3}"#,
            // Tied exact conflict (1 vs 1) -> moved/dropped! Has U+FFFD, orphan GT, OOV label, leaky state col.
            r#"{"id":"d1","state":{"text":"tied conflict bad row \uFFFD here","target":"leak"},"ground_truth":{"team":"billing","urgency":2,"bogus":"x"}}"#,
            r#"{"id":"d2","state":{"text":"tied conflict bad row \uFFFD here","target":"leak"},"ground_truth":{"team":"technical","urgency":2,"bogus":"x"}}"#,
            // Extra clean row with level 3 so 1-indexed score detection triggers cleanly.
            r#"{"id":"c1","text":"completely distinct clean ticket about refund","team":"billing","urgency":3}"#,
        ];
        std::fs::write(&input, lines.join("\n") + "\n").unwrap();

        let out_mem = dir.join("mem.jsonl");
        let mut opts_mem = DoctorOptions::new(&input);
        opts_mem.fix = true;
        opts_mem.resolve_conflicts = Some(ConflictPolicy::Majority);
        opts_mem.out = Some(out_mem.clone());
        opts_mem.report_dir = Some(dir.join("mem_rep"));
        let mut no_term = None;
        let rep_mem = examine_in_memory(&opts_mem, &qs, &mut no_term).unwrap();

        let out_str = dir.join("str.jsonl");
        let mut opts_str = DoctorOptions::new(&input);
        opts_str.fix = true;
        opts_str.resolve_conflicts = Some(ConflictPolicy::Majority);
        opts_str.out = Some(out_str.clone());
        opts_str.report_dir = Some(dir.join("str_rep"));
        let rep_str = examine_streaming(&opts_str, &qs).unwrap();

        assert_eq!(
            std::fs::read_to_string(&out_mem).unwrap(),
            std::fs::read_to_string(&out_str).unwrap(),
            "streaming doctor output JSONL must match in-memory on 1-indexed scores + multi-q conflicts"
        );
        // `score_offset` repairs must be populated in `report.repairs` (not empty) and formatted cleanly.
        assert!(
            rep_str.repairs.iter().any(|r| r.rule == "score_offset"),
            "score_offset repairs missing from streaming report"
        );
        assert!(
            !format_table(&rep_str).contains("0 repairs"),
            "format_table must not print 0 repairs"
        );
        // Multi-question `conflict_majority` must count row `m3` once, with zero duplicate sample_ids.
        let mem_conf = rep_mem
            .findings
            .iter()
            .find(|f| f.code == "CONFLICTING_DUPLICATE_LABELS" && f.rows == 1);
        let str_conf = rep_str
            .findings
            .iter()
            .find(|f| f.code == "CONFLICTING_DUPLICATE_LABELS" && f.rows == 1);
        assert!(mem_conf.is_some() && str_conf.is_some());
        assert_eq!(str_conf.unwrap().sample_ids, vec!["m3".to_string()]);
        // Near-duplicate conflict on shifted urgency score must match in-memory!
        let mem_near = rep_mem
            .findings
            .iter()
            .find(|f| f.code == "NEAR_DUPLICATE_CONFLICT")
            .map(|f| f.rows);
        let str_near = rep_str
            .findings
            .iter()
            .find(|f| f.code == "NEAR_DUPLICATE_CONFLICT")
            .map(|f| f.rows);
        assert_eq!(mem_near, str_near);
        assert!(
            str_near.unwrap_or(0) >= 2,
            "expected NEAR_DUPLICATE_CONFLICT"
        );
        // Findings from dropped tied rows (`d1`/`d2`) must NOT appear in surviving findings!
        for dropped_code in [
            "LOST_CHARACTERS",
            "ORPHAN_GROUND_TRUTH_KEY",
            "TARGET_KEY_IN_STATE",
        ] {
            assert!(
                !rep_str.findings.iter().any(|f| f.code == dropped_code),
                "dropped row leaked finding {dropped_code}: {:?}",
                rep_str.findings
            );
        }

        // 2. Taxonomy with a non-label numeric input column named like a taxonomy node (`cards`).
        let tree: crate::model::HierarchicalSchema = serde_json::from_value(json!({
            "coarse": {"type": "choice", "instructions": "?", "criteria": ["cards", "wires"]},
            "branches": {
                "cards": {"type": "choice", "instructions": "?", "criteria": ["lost", "pin"]}
            }
        }))
        .unwrap();
        let tax_qs = tree.node_questions().unwrap();
        let tax_in = dir.join("tax.jsonl");
        let tax_lines = [
            r#"{"id":"t1","text":"lost my debit card","cards":3,"coarse":"cards","fine":"lost"}"#,
            r#"{"id":"t2","text":"forgot my atm pin","cards":1,"coarse":"cards","fine":"pin"}"#,
        ];
        std::fs::write(&tax_in, tax_lines.join("\n") + "\n").unwrap();

        let tax_out_mem = dir.join("tax_mem.jsonl");
        let mut tax_opts_mem = DoctorOptions::new(&tax_in);
        tax_opts_mem.fix = true;
        tax_opts_mem.out = Some(tax_out_mem.clone());
        tax_opts_mem.report_dir = Some(dir.join("tax_mem_rep"));
        let tax_rep_mem = examine_in_memory(&tax_opts_mem, &tax_qs, &mut no_term).unwrap();

        let tax_out_str = dir.join("tax_str.jsonl");
        let mut tax_opts_str = DoctorOptions::new(&tax_in);
        tax_opts_str.fix = true;
        tax_opts_str.out = Some(tax_out_str.clone());
        tax_opts_str.report_dir = Some(dir.join("tax_str_rep"));
        let tax_rep_str = examine_streaming(&tax_opts_str, &tax_qs).unwrap();

        assert_eq!(
            std::fs::read_to_string(&tax_out_mem).unwrap(),
            std::fs::read_to_string(&tax_out_str).unwrap(),
            "taxonomy input column named like node must be handled identically in streaming mode"
        );
        assert!(
            !tax_rep_str
                .findings
                .iter()
                .any(|f| f.code == "TARGET_KEY_IN_STATE"),
            "non-label taxonomy node column falsely flagged as TARGET_KEY_IN_STATE: {:?}",
            tax_rep_str.findings
        );
        assert_eq!(
            tax_rep_mem
                .findings
                .iter()
                .map(|f| (&f.code, f.rows))
                .collect::<BTreeSet<_>>(),
            tax_rep_str
                .findings
                .iter()
                .map(|f| (&f.code, f.rows))
                .collect::<BTreeSet<_>>()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
