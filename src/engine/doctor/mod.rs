//! `lemmata dataset doctor`: finds what is wrong with a labelled data set, and repairs what has
//! one safe answer.
//!
//! The input file is never changed. `--fix` writes a new file, and `doctor_report.json` records
//! each repair with its row, its rule, and the value before and after. What needs a judgement
//! (one text with two labels, a label that no option is close to) is reported, not guessed.

mod drift;
mod label_errors;
mod trajectory;

pub use drift::{DriftMeasure, DriftReport};
pub use label_errors::{LabelErrorReport, QuestionLabelErrors, SuspectedLabel};
pub use trajectory::TrajectoryAudit;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use comfy_table::{Cell, Color, ContentArrangement, Table};
use serde::Serialize;
use serde_json::{Map, Value, json};
use unicode_normalization::{UnicodeNormalization, char::is_combining_mark, is_nfc};

use super::dataset::{
    CheckSeverity, DatasetSplitter, DatasetVerifier, DatasetVerifyConfig, ImportConfig, Loader,
    RawFile, SplitConfig, compute_state_merkle_sha256, file_sha256_hex,
    normalize_state_for_leakage, read_bytes, read_parquet_rows, read_text_rows, sha256_hex,
    unpacked,
};
use super::hierarchical::{is_path_label, label_names, label_nodes, node_columns};
use super::metrics::parse_time_ms;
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
    let split = split_of(opts, &input.sha256, &doctor.rows)?;
    check_split(opts, split.as_ref())?;
    let writes = opts.fix || opts.find_label_errors || opts.report_dir.is_some();
    if writes {
        check_outputs(opts)?;
    }

    doctor.repair(&mut terminal)?;
    let mut label_errors = None;
    if opts.find_label_errors {
        let mut found = label_errors::find(&doctor.items(&opts.file)?, questions, opts)?;
        doctor.judge_suspects(&mut found.suspects, &mut terminal)?;
        // An accepted label can contradict another row with the same text.
        doctor.repair(&mut terminal)?;
        label_errors = Some(found);
    }

    let mut notes = std::mem::take(&mut doctor.notes);
    let items = doctor.items(&opts.file)?;
    let truncation = match &opts.model {
        Some(spec) => match audit_truncation(spec, &items, questions, opts.chunk_strategy)? {
            Ok(audit) => Some(audit),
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
    doctor.check(&items, truncation.as_ref())?;
    let trajectories = trajectory::audit(&doctor.rows, opts.model.as_ref())?;
    let trajectories = trajectories.map(|(audit, findings)| {
        doctor.findings.extend(findings);
        audit
    });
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
            let mut report =
                drift::compare(&items, other_file, &other.items(path)?, questions, opts)?;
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
    };
    if writes {
        write_files(&doctor, &mut report)?;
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

/// Which split the input is, and how it was recognised: by its name, or by a
/// `dataset_manifest.json` that lists it by path, by SHA-256, or by its texts. The manifests
/// beside the input, the output, and in the current folder count, and those one folder below:
/// a copy of `splits/test.jsonl` usually lies next to `splits`. Test wins over every other match.
fn split_of(opts: &DoctorOptions, sha: &str, rows: &[Row]) -> Result<Option<(String, String)>> {
    let mut found: Vec<(String, String)> = Vec::new();
    let real = opts.file.canonicalize()?;
    for path in [&opts.file, &real] {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let stem = name.split('.').next().unwrap_or_default().to_lowercase();
        if ["train", "val", "cal", "test"].contains(&stem.as_str()) {
            found.push((stem, format!("the file is named {name}")));
        }
    }
    let items: Vec<DataItem> = rows.iter().map(|r| r.item.clone()).collect();
    let texts = compute_state_merkle_sha256(&items);
    let mut folders = BTreeSet::from([
        folder(&opts.file).to_path_buf(),
        folder(&real).into(),
        ".".into(),
    ]);
    folders.extend(opts.out.as_deref().map(|out| folder(out).to_path_buf()));
    for dir in folders.clone() {
        let below = std::fs::read_dir(&dir).into_iter().flatten().flatten();
        folders.extend(below.map(|e| e.path()).filter(|p| p.is_dir()));
    }
    for dir in folders {
        let path = dir.join("dataset_manifest.json");
        if !path.is_file() {
            continue;
        }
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
            } else if !items.is_empty() && split["state_merkle_sha256"] == texts.as_str() {
                "by its texts"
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
        if target.exists() && !written.contains(&sha256_hex(&std::fs::read(target)?).as_str()) {
            bail!(
                "{} exists, and the doctor did not write it, or it changed since. Move it, or choose another name or --report-dir.",
                target.display()
            );
        }
    }
    Ok(())
}

/// Writes every file under a temporary name first, then renames them, so that a failure leaves
/// neither a half-written file nor a clean file without its report.
fn write_files(doctor: &Doctor, report: &mut DoctorReport) -> Result<()> {
    fn jsonl<T: Serialize>(rows: impl Iterator<Item = T>) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        for row in rows {
            serde_json::to_writer(&mut out, &row)?;
            out.push(b'\n');
        }
        Ok(out)
    }
    let record = |path: &Path, bytes: &[u8], rows: usize| FileRecord {
        path: path.display().to_string(),
        sha256: sha256_hex(bytes),
        rows,
    };
    let dir = report_dir(doctor.opts);
    let mut files: Vec<(PathBuf, Vec<u8>)> = Vec::new();
    let conflicts = dir.join(CONFLICTS_FILE);
    // An older run's file must not outlive its conflicts.
    if !doctor.conflicts.is_empty() || conflicts.exists() {
        let bytes = jsonl(doctor.conflicts.iter())?;
        report
            .review_files
            .push(record(&conflicts, &bytes, doctor.conflicts.len()));
        files.push((conflicts, bytes));
    }
    if let Some(errors) = &report.label_errors {
        let path = dir.join(SUSPECTS_FILE);
        let bytes = jsonl(errors.suspects.iter())?;
        report
            .review_files
            .push(record(&path, &bytes, errors.suspects.len()));
        files.push((path, bytes));
    }
    if let Some(out) = &doctor.opts.out {
        let bytes = jsonl(doctor.rows.iter().map(|r| &r.item))?;
        report.output = Some(record(out, &bytes, doctor.rows.len()));
        files.push((out.clone(), bytes));
    }
    files.push((dir.join(REPORT_FILE), serde_json::to_vec_pretty(&report)?));

    let temporary = |path: &Path| {
        let mut name = path.file_name().unwrap_or_default().to_os_string();
        name.push(format!(".{}.tmp", std::process::id()));
        path.with_file_name(name)
    };
    let write = || -> Result<()> {
        for (path, bytes) in &files {
            std::fs::create_dir_all(folder(path))?;
            std::fs::write(temporary(path), bytes)
                .with_context(|| format!("Failed to write {}", path.display()))?;
        }
        for (path, _) in &files {
            std::fs::rename(temporary(path), path)
                .with_context(|| format!("Failed to write {}", path.display()))?;
        }
        Ok(())
    };
    let written = write();
    if written.is_err() {
        for (path, _) in &files {
            let _ = std::fs::remove_file(temporary(path));
        }
    }
    written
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
            text = decode(&read_bytes(path, packing)?, path, &mut self.findings)?;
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
    ("unicode_nfc", |s| (!is_nfc(s)).then(|| s.nfc().collect())),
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
    if !text.chars().any(is_invisible) {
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
/// duplicates, and rows with the same value in `group_col` share one. The splitter finds them,
/// so that folds and conflicts agree with `dataset split`.
fn clusters(
    items: &[DataItem],
    group_col: Option<&str>,
    questions: &Questions,
    opts: &DoctorOptions,
) -> Result<Vec<usize>> {
    const TAG: &str = "leakage_group_id";
    if items.len() < 2 {
        return Ok(vec![0; items.len()]);
    }
    let copies: Vec<DataItem> = items
        .iter()
        .enumerate()
        .map(|(i, item)| {
            let mut copy = DataItem::new(i.to_string(), item.state.clone(), "");
            copy.ground_truth = item.ground_truth.clone();
            // The splitter tags every row when it groups by a column, so each row gets a value:
            // its group, or one that no other row has.
            let group = group_col.and_then(|column| column_value(item, column));
            let own = || format!("{HIDDEN}{i}").into();
            let group = group.cloned().unwrap_or_else(own);
            copy.metadata.insert(TAG.into(), group);
            copy
        })
        .collect();
    let config = SplitConfig {
        group_col: Some(TAG.into()),
        dedup_sim: opts.dedup_sim,
        seed: opts.seed,
        ..SplitConfig::default()
    };
    let split = DatasetSplitter::split_items(&config, &copies, questions, None)?;
    let mut tags = vec![None; items.len()];
    for item in split.splits.values().flatten() {
        tags[item.id.parse::<usize>()?] = item.metadata.get(TAG).and_then(Value::as_str);
    }
    // Numbered by their first row: the folds of the label check follow these numbers, and must not
    // change with the order in which the splitter returns the rows.
    let mut numbers = HashMap::new();
    let mut cluster = Vec::with_capacity(items.len());
    for tag in tags {
        let next = numbers.len();
        let tag = tag.context("The splitter left a row without a group")?;
        cluster.push(*numbers.entry(tag).or_insert(next));
    }
    Ok(cluster)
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
        let splits = BTreeMap::from([("dataset".to_string(), items.to_vec())]);
        let report = DatasetVerifier::verify_splits(&config, &splits, self.questions, None, None)?;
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
) -> Result<Result<TruncationAudit, String>> {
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
    Ok(Ok(TruncationAudit {
        model: name,
        max_len: model.max_len(),
        chunk_strategy: strategy,
        text_tokens_p50: percentile(&lengths, 0.5),
        text_tokens_p95: percentile(&lengths, 0.95),
        text_tokens_max: percentile(&lengths, 1.0),
        questions: rooms,
        label_collisions,
    }))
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

fn table(header: &[&str]) -> Table {
    let mut table = Table::new();
    table
        .load_style(comfy_table::presets::UTF8_FULL)
        .set_content_arrangement(ContentArrangement::Dynamic)
        .set_header(header.iter().map(|h| Cell::new(h).fg(Color::Cyan)));
    table
}

/// The report for a terminal: findings, label mappings, suspects, drift, and the files.
pub fn format_table(report: &DoctorReport) -> String {
    const SUSPECTS_SHOWN: usize = 10;
    let count = |s: CheckSeverity| report.findings.iter().filter(|f| f.severity == s).count();
    let mut out = format!(
        "\n🩺 Lemmata Data Doctor: {}, {} rows (failures: {}, warnings: {})\n",
        report.input.path,
        report.input.rows,
        count(Fail),
        count(Warn)
    );
    if report.findings.is_empty() {
        out.push_str("\n✨ Nothing to repair and nothing to report.\n");
    } else {
        let mut t = table(&["Severity", "Finding", "Rows", "What, and what to do"]);
        for f in &report.findings {
            let severity = match f.severity {
                Fail => Cell::new("FAIL").fg(Color::Red),
                Warn => Cell::new("WARN").fg(Color::Yellow),
                Pass => Cell::new("PASS").fg(Color::Green),
            };
            let mut what = clean(&f.message);
            if !f.sample_ids.is_empty() {
                let _ = write!(what, " [{}]", clean(&f.sample_ids.join(", ")));
            }
            if let Some(remedy) = &f.remedy {
                let how = match (f.fixed, f.fixable) {
                    (true, _) => "✓ Fixed",
                    (false, true) => "→ With --fix",
                    (false, false) => "→ To do",
                };
                let _ = write!(what, "\n{how}: {}", clean(remedy));
            }
            let rows = if f.rows > 0 {
                f.rows.to_string()
            } else {
                "-".into()
            };
            t.add_row(vec![
                severity,
                Cell::new(&f.code),
                Cell::new(rows),
                Cell::new(what),
            ]);
        }
        let _ = writeln!(out, "\n{t}");
    }
    if !report.label_mappings.is_empty() {
        let mut t = table(&["Question", "Label", "Option", "Rule", "Rows"]);
        for m in &report.label_mappings {
            t.add_row(vec![
                m.question.clone(),
                clean(&m.from.to_string()),
                m.to.to_string(),
                m.rule.clone(),
                m.rows.to_string(),
            ]);
        }
        let _ = writeln!(out, "\n🏷️  Labels read as an option\n{t}");
    }
    if let Some(a) = &report.truncation {
        let rooms: Vec<String> = a
            .questions
            .iter()
            .map(|(qid, r)| format!("{qid}: {} tokens, {} rows cut", r.tokens, r.truncated_rows))
            .collect();
        let _ = writeln!(
            out,
            "\n📏 {} reads {} tokens ({}). Text tokens: p50={}, p95={}, max={}. Room for the text: {}",
            a.model,
            a.max_len,
            a.chunk_strategy,
            a.text_tokens_p50,
            a.text_tokens_p95,
            a.text_tokens_max,
            rooms.join("; ")
        );
    }
    if let Some(a) = &report.trajectories {
        let _ = writeln!(
            out,
            "\n🧭 {} rows are agent trajectories. Turns per row: p50={}, p95={}, max={}. Tool output is {:.1}% of the tokens, and {:.1}% of the turns have an error",
            a.rows,
            a.turns_p50,
            a.turns_p95,
            a.turns_max,
            100.0 * a.tool_output_share,
            100.0 * a.error_rate
        );
    }
    if let Some(e) = &report.label_errors {
        let mut t = table(&[
            "Question",
            "Rows",
            "Clusters",
            "Out-of-fold accuracy",
            "Estimated label errors",
            "Suspects",
        ]);
        for q in &e.questions {
            t.add_row(vec![
                q.question.clone(),
                q.rows.to_string(),
                q.clusters.to_string(),
                format!("{:.1}%", 100.0 * q.accuracy),
                format!("{:.1}%", 100.0 * q.error_rate),
                q.suspects.to_string(),
            ]);
        }
        let _ = writeln!(
            out,
            "\n🔎 Label errors, by a probe on {} that never saw a row's near duplicates ({} folds)\n{t}",
            e.model, e.folds
        );
        for note in e.questions.iter().flat_map(|q| &q.notes) {
            let _ = writeln!(out, "  • {}", clean(note));
        }
        if !e.suspects.is_empty() {
            let mut t = table(&["Row", "Question", "Given", "Suggested", "Quality", "Text"]);
            for s in e.suspects.iter().take(SUSPECTS_SHOWN) {
                t.add_row(vec![
                    clean(&s.id),
                    s.question.clone(),
                    format!("{} ({:.2})", s.given_label, s.self_confidence),
                    format!("{} ({:.2})", s.suggested_label, s.suggested_prob),
                    format!("{:.2}", s.label_quality_score),
                    clean(&s.text).chars().take(120).collect(),
                ]);
            }
            let _ = writeln!(
                out,
                "\nMost suspect first, {} of {}:\n{t}",
                e.suspects.len().min(SUSPECTS_SHOWN),
                e.suspects.len()
            );
        }
    }
    if let Some(d) = &report.drift {
        let mut t = table(&["Measure", "Value", "p", "Shift", "What it means"]);
        for m in &d.measures {
            t.add_row(vec![
                Cell::new(clean(&m.name)),
                Cell::new(format!("{:.3}", m.value)),
                Cell::new(m.p_value.map_or("-".into(), |p| format!("{p:.3}"))),
                if m.shifted {
                    Cell::new("YES").fg(Color::Red)
                } else {
                    Cell::new("no").fg(Color::Green)
                },
                Cell::new(clean(&m.meaning)),
            ]);
        }
        let _ = writeln!(
            out,
            "\n📈 Drift from {} ({} rows) to {} ({} rows)\n{t}",
            report.input.path, d.reference_rows, d.other.path, d.other.rows
        );
        for note in &d.notes {
            let _ = writeln!(out, "  • {}", clean(note));
        }
    }
    for note in &report.notes {
        let _ = writeln!(out, "\nℹ️  {}", clean(note));
    }
    match &report.output {
        Some(o) => {
            let _ = writeln!(
                out,
                "\n✅ {} repairs. {} rows are in {}",
                report.repairs.len(),
                o.rows,
                o.path
            );
        }
        None if !report.repairs.is_empty() => {
            let _ = writeln!(
                out,
                "\nNothing was changed. `--fix --out <clean.jsonl>` makes these {} repairs.",
                report.repairs.len()
            );
        }
        None => {}
    }
    for file in &report.review_files {
        let _ = writeln!(out, "📝 {} rows to look at are in {}", file.rows, file.path);
    }
    out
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
}
