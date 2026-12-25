//! `dataset doctor` standalone offline HTML page, built on [`crate::ui::html`].
//!
//! Zero custom CSS, zero JavaScript, zero external requests, strict [`crate::ui::html::CSP_STATIC`],
//! and every untrusted dataset/schema/model string passed through [`crate::ui::html::escape`] /
//! [`crate::ui::html::ident`] / [`crate::ui::html::bdi`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use serde_json::Value;

use super::{
    DoctorFinding, DoctorReport, Questions, RULES, Repair, SplitLabelSummary, TextLengthSummary,
};
use crate::engine::dataset::{CheckSeverity, normalize_state_for_leakage};
use crate::model::QuestionType;
use crate::ui::html::{
    DASH, ExampleRow, HistogramBin, LegendKind, Page, TableCol, TableRow, Tone, TrackBaseStyle,
    TrackCell, TrackLegendItem, TrackRow, TrackScale, data_table, escape, example_list,
    examples_omitted_note, figure, fmt_count, fmt_p_value, fmt_pct, fmt_pts_delta, fmt_score,
    histogram_chart, ident, kv_table, metric_glossary, track_legend, track_svg, track_table,
};

/// Maximum suspicious-label rows embedded when `--html-examples` is enabled.
const MAX_SUSPECT_EXAMPLES: usize = 500;
/// Number of top suspicious-label rows shown visibly before folding the rest into `<details>`.
const VISIBLE_SUSPECT_EXAMPLES: usize = 6;
/// Maximum character count per embedded user text row so 500 examples stay well under 2 MB.
const MAX_EXAMPLE_TEXT_CHARS: usize = 420;
/// Maximum repair log entries embedded inside folded `All numbers` when `--html-examples` is on.
const MAX_FOLDED_REPAIRS: usize = 100;
/// Questions with more than this many labels show top 5 + rarest 5 visibly and fold all N labels.
const HIGH_CARDINALITY_LABELS: usize = 10;
/// Maximum findings rows in the visible lead table before folding extras into `All numbers`.
const MAX_VISIBLE_FINDINGS: usize = 12;

/// Rendering context for [`render`].
#[derive(Debug, Clone, Default)]
pub struct DoctorHtmlOptions {
    /// Embed user row text (concrete text repair diffs and suspicious-label texts).
    /// Off by default so the HTML file can be shared safely without user data.
    pub include_examples: bool,
    /// Path to the schema file, for header kicker, fingerprints, and `Next:` command.
    pub schema_path: Option<PathBuf>,
    /// Optional SHA-256 hex digest of the schema file.
    pub schema_sha256: Option<String>,
    /// Optional loaded schema questions (for readable score-level labels such as `0 (none)`).
    pub questions: Option<Questions>,
    /// Sampling / dedup seed used for the run.
    pub seed: Option<u64>,
    /// MinHash near-duplicate similarity threshold used for the run.
    pub dedup_sim: Option<f64>,
    /// Optional `--report-dir` path.
    pub report_dir: Option<PathBuf>,
}

/// Renders a [`DoctorReport`] as one standalone offline HTML page using [`crate::ui::html`] ONLY.
pub fn render(report: &DoctorReport, opts: &DoctorHtmlOptions) -> String {
    let input_name = basename(&report.input.path);
    let schema_name = opts
        .schema_path
        .as_deref()
        .map(|p| basename(&p.display().to_string()).to_string());
    let kicker_left = match (&report.output, &schema_name) {
        (Some(out), Some(s)) => format!("{input_name} → {} · {s}", basename(&out.path)),
        (Some(out), None) => format!("{input_name} → {}", basename(&out.path)),
        (None, Some(s)) => format!("{input_name} · {s}"),
        (None, None) => input_name.to_string(),
    };
    let mut kicker_right = match &report.output {
        Some(out) => format!(
            "dataset doctor · {} rows in, {} out",
            fmt_count(report.input.rows as u64),
            fmt_count(out.rows as u64)
        ),
        None => format!(
            "dataset doctor · {} rows",
            fmt_count(report.input.rows as u64)
        ),
    };
    if let Some(drift) = &report.drift {
        let _ = write!(kicker_right, " · vs {}", basename(&drift.other.path));
    }

    let (tone, verdict_word, headline) = build_verdict(report);
    let lead_note = build_lead_note(report, opts);

    let mut page = Page::new(
        format!("Dataset doctor: {input_name} | lemmata"),
        kicker_left,
        kicker_right,
        headline,
    )
    .verdict(tone, verdict_word);
    if !lead_note.is_empty() {
        page = page.lead_note(lead_note);
    }

    // Section 1: Findings and repairs (plus one before/after example per repair rule)
    let findings_html = build_findings_section(report, opts);
    page = page.section("findings", "Findings and repairs", findings_html);

    // Section 2: Labels per split / Label distribution
    let (labels_heading, labels_html) = build_labels_section(report, opts);
    if !labels_html.is_empty() {
        page = page.section("labels", labels_heading, labels_html);
    }

    // Section 3: Text lengths against model limit
    if let Some(tl) = &report.text_lengths {
        let (len_heading, len_html) = build_lengths_section(report, tl);
        page = page.section("lengths", len_heading, len_html);
    }

    // Section 4: Suspicious labels (when --find-label-errors ran)
    let mut folded_suspects: Option<(String, String)> = None;
    if let Some(le) = &report.label_errors {
        let (suspects_html, more_details) = build_suspects_section(le, opts);
        page = page.section("suspects", "Suspicious labels", suspects_html);
        folded_suspects = more_details;
    }

    // Section 5: Agent trajectories (when present)
    if let Some(traj) = &report.trajectories {
        let traj_html = build_trajectories_section(traj);
        page = page.section("trajectories", "Agent trajectories", traj_html);
    }

    // Section 6: Dataset drift (when --compare-to ran)
    if let Some(drift) = &report.drift {
        let drift_html = build_drift_section(report, drift);
        page = page.section("drift", "Dataset drift", drift_html);
    }

    // Folded <details>: remaining suspicious labels (when >6), All numbers, Settings & fingerprints
    if let Some((summary, body)) = folded_suspects {
        page = page.details(summary, body);
    }
    let all_numbers = build_all_numbers_details(report, opts);
    if !all_numbers.is_empty() {
        page = page.details("All numbers", all_numbers);
    }

    // Folded <details>: Settings and fingerprints
    let fingerprints = build_fingerprints_details(report, opts);
    if !fingerprints.is_empty() {
        page = page.details("Settings and fingerprints", fingerprints);
    }

    // Footer: exact Next: command with real file paths
    for cmd in build_next_commands(report, opts) {
        page = page.next_cmd(cmd);
    }

    page.render()
}

fn basename(path: &str) -> &str {
    Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(path)
}

fn short_model_name(model: &str) -> &str {
    model.rsplit('/').next().unwrap_or(model)
}

fn checkpoint_cli_arg(model: &str) -> &str {
    match model {
        "convaiinnovations/laya" => "english",
        "convaiinnovations/laya-multilingual" => "multilingual",
        "convaiinnovations/laya-typed-decisions" => "typed-decisions",
        other => other,
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    let mut chars = s.chars();
    for _ in 0..max_chars {
        match chars.next() {
            Some(c) => out.push(c),
            None => return out,
        }
    }
    if chars.next().is_some() {
        while out.ends_with(' ') {
            out.pop();
        }
        out.push('…');
    }
    out
}

fn plural(n: usize, singular: &str, plural: &str) -> String {
    format!(
        "{} {}",
        fmt_count(n as u64),
        if n == 1 { singular } else { plural }
    )
}

fn shell_arg(path: &str) -> String {
    if path.is_empty()
        || path
            .chars()
            .any(|c| c.is_whitespace() || matches!(c, '\'' | '"' | '$' | '`' | '\\' | ';' | '&'))
    {
        format!("'{}'", path.replace('\'', "'\\''"))
    } else {
        path.to_string()
    }
}

fn build_verdict(report: &DoctorReport) -> (Tone, &'static str, String) {
    let in_rows = report.input.rows;
    let out_rows = report.output.as_ref().map(|o| o.rows);
    let total_repairs = report.total_repairs();
    let unfixed_fails = report
        .findings
        .iter()
        .filter(|f| f.severity == CheckSeverity::Fail && !f.fixed)
        .count();
    let unfixable_fails = report
        .findings
        .iter()
        .filter(|f| f.severity == CheckSeverity::Fail && !f.fixable)
        .count();
    let unfixed_warns = report
        .findings
        .iter()
        .filter(|f| f.severity == CheckSeverity::Warn && !f.fixed)
        .count();
    let suspects = report
        .label_errors
        .as_ref()
        .map_or(0, |le| le.suspects.len());
    let suspect_tail = if suspects > 0 {
        format!(
            " and {} to review",
            plural(suspects, "suspicious label", "suspicious labels")
        )
    } else {
        String::new()
    };

    if in_rows == 0 {
        return (
            Tone::Bad,
            "Not ready to train.",
            "The input dataset has 0 usable rows.".to_string(),
        );
    }
    if out_rows == Some(0) {
        return (
            Tone::Bad,
            "Not ready to train.",
            format!(
                "All {} were removed or moved to conflicts, leaving 0 clean rows.",
                plural(in_rows, "row", "rows")
            ),
        );
    }
    if unfixable_fails > 0 {
        let extra = match out_rows {
            Some(out) if total_repairs > 0 => format!(
                " Applied {} and wrote {}, but manual fixes are still required.",
                plural(total_repairs, "repair", "repairs"),
                plural(out, "row", "rows")
            ),
            _ => String::new(),
        };
        return (
            Tone::Bad,
            "Fix before training.",
            format!(
                "Found {} across {} that cannot be repaired automatically.{extra}",
                plural(unfixable_fails, "blocking failure", "blocking failures"),
                plural(in_rows, "row", "rows")
            ),
        );
    }
    if unfixed_fails > 0 {
        return (
            Tone::Warn,
            "Needs repair.",
            format!(
                "Found {} ({}) across {}; re-run with --fix --out to write clean data{suspect_tail}.",
                plural(total_repairs, "repairable issue", "repairable issues"),
                plural(unfixed_fails, "blocking check", "blocking checks"),
                plural(in_rows, "row", "rows")
            ),
        );
    }
    if let Some(out) = out_rows
        && total_repairs > 0
    {
        return (
            Tone::Good,
            "Ready to train.",
            format!(
                "Applied {} across {}, leaving {} clean rows{suspect_tail}.",
                plural(total_repairs, "repair", "repairs"),
                plural(in_rows, "row", "rows"),
                fmt_count(out as u64)
            ),
        );
    }
    if total_repairs > 0 {
        return (
            Tone::Warn,
            "Repairs available.",
            format!(
                "Found {} across {}; re-run with --fix --out to apply them{suspect_tail}.",
                plural(total_repairs, "repairable change", "repairable changes"),
                plural(in_rows, "row", "rows")
            ),
        );
    }
    if unfixed_warns > 0 {
        let drifted = report
            .drift
            .as_ref()
            .is_some_and(|d| d.measures.iter().any(|m| m.shifted));
        let word = if drifted {
            "Dataset drifted."
        } else {
            "Review warnings."
        };
        return (
            Tone::Warn,
            word,
            format!(
                "Checked {} with 0 blocking failures and {}{suspect_tail}.",
                plural(in_rows, "row", "rows"),
                plural(unfixed_warns, "warning", "warnings")
            ),
        );
    }
    if suspects > 0 {
        return (
            Tone::Good,
            "Ready to train.",
            format!(
                "Checked {} with 0 structural issues and {} to review.",
                plural(in_rows, "row", "rows"),
                plural(suspects, "suspicious label", "suspicious labels")
            ),
        );
    }
    (
        Tone::Good,
        "Ready to train.",
        format!(
            "Checked {} with 0 data issues found.",
            plural(in_rows, "row", "rows")
        ),
    )
}

fn has_user_text_content(report: &DoctorReport) -> bool {
    let has_text_repair = report.repairs.iter().any(|r| !is_label_only_repair(r));
    let has_suspects = report
        .label_errors
        .as_ref()
        .is_some_and(|le| !le.suspects.is_empty());
    has_text_repair || has_suspects
}

fn build_lead_note(report: &DoctorReport, opts: &DoctorHtmlOptions) -> String {
    let mut parts = Vec::new();
    if !report.review_files.is_empty() {
        let names: Vec<String> = report
            .review_files
            .iter()
            .map(|f| format!("{} ({})", basename(&f.path), plural(f.rows, "row", "rows")))
            .collect();
        parts.push(format!("Review files written: {}.", names.join(", ")));
    }
    if opts.include_examples && has_user_text_content(report) {
        parts.push(format!(
            "Row text examples below are included from {} (--html-examples); omit --html-examples to share without user data.",
            basename(&report.input.path)
        ));
    }
    parts.join(" ")
}

fn is_label_only_repair(r: &Repair) -> bool {
    if r.field == "row" {
        return false;
    }
    matches!(
        r.rule.as_str(),
        "label_spelling"
            | "label_typo"
            | "label_form"
            | "label_placeholder"
            | "label_off_path"
            | "label_key"
            | "score_offset"
            | "conflict_majority"
            | "conflict_newest"
            | "conflict_answered"
            | "label_error_accepted"
            | "label_error_dropped"
    )
}

fn finding_title(f: &DoctorFinding) -> String {
    let base = match f.code.as_str() {
        "INVALID_UTF8" => "Invalid UTF-8 bytes",
        "UTF8_BOM" => "UTF-8 byte order mark",
        "UTF16" => "UTF-16 encoding",
        "NAN_IN_JSON" => "Bare NaN / Infinity in JSON",
        "UNREADABLE_ROW" => "Unreadable rows",
        "RAGGED_ROW" => "Ragged CSV rows",
        "MOJIBAKE" => "Mojibake encoding",
        "INVISIBLE_CHARACTERS" => "Invisible characters",
        "UNICODE_NOT_NFC" => "Decomposed Unicode (NFD)",
        "LOST_CHARACTERS" => "Replacement characters (U+FFFD)",
        "EMPTY_STATE_TEXT" => "Empty text",
        "NO_TEXT_IN_TEXT_COLUMN" => "Missing prose in text column",
        "DUPLICATE_ITEM_IDS" => "Duplicate item IDs",
        "LABEL_SPELLING" => "Label spelling variants",
        "LABEL_TYPO" => "Label typos",
        "LABEL_FORM" => "Label format normalization",
        "LABEL_PLACEHOLDER" => "Placeholder labels",
        "LABEL_OFF_PATH" => "Off-path taxonomy labels",
        "LABEL_WITHOUT_QUESTION" => "Unnamed label column",
        "SCORE_ONE_INDEXED" => "One-indexed scores",
        "SCORE_OUT_OF_RANGE" => "Out-of-range scores",
        "SCORE_BASE_UNCLEAR" => "Unclear score starting level",
        "TARGET_KEY_IN_STATE" => "Leaky label column in text",
        "LABEL_LIKE_KEY_IN_STATE" => {
            if let Some(key) = extract_quoted_set_key(&f.message) {
                return format!("Extra input key ({key})");
            }
            "Extra input key"
        }
        "HIGH_STATE_TARGET_NMI" => "High text-to-label leakage",
        "CONFLICTING_DUPLICATE_LABELS" => "Conflicting duplicate labels",
        "EXACT_DUPLICATES" => "Exact duplicates",
        "NEAR_DUPLICATE_CONFLICT" => "Near-duplicate label conflict",
        "ORPHAN_GROUND_TRUTH_KEY" => "Extra label key",
        "OOV_CHOICE_LABEL" => "Unknown choice labels",
        "MALFORMED_TARGET_VALUE" => "Malformed target labels",
        "SUSPECTED_MISLABEL" => "Suspected label errors",
        "STATE_TRUNCATION_DETECTED" => "Texts exceed model window",
        "TRUNCATION_LABEL_COLLISION" => "Truncation label collisions",
        "DATA_DRIFT" => "Dataset drift",
        "EMPTY_TURN" => "Empty trajectory turns",
        "CUT_TURN" => "Truncated trajectory turns",
        "TOOL_RESULT_WITHOUT_CALL" => "Tool results without call",
        "TOOL_CALL_WITHOUT_RESULT" => "Tool calls without result",
        "TRAIN_CLASS_UNDER_2" => "Class has fewer than 2 rows",
        "TRAIN_CLASS_LOW_SUPPORT" => "Low class support",
        "DEAD_SCHEMA_OPTION" => "Unused schema options",
        "UNSEEN_EVAL_CLASS" => "Eval class missing from train",
        "CAL_CONFORMAL_TRIVIAL_FLOOR" => "Calibration split below conformal floor",
        "CAL_DEFER_UNCERTIFIABLE" => "Calibration split below defer floor",
        other => return humanize_code(other),
    };
    if let Some(q) = extract_finding_question(&f.message) {
        format!("{base} ({q})")
    } else {
        base.to_string()
    }
}

fn humanize_code(code: &str) -> String {
    let mut out = String::new();
    for (i, word) in code.split('_').filter(|w| !w.is_empty()).enumerate() {
        if i > 0 {
            out.push(' ');
        }
        let mut chars = word.chars();
        if let Some(first) = chars.next() {
            if i == 0 {
                out.extend(first.to_uppercase());
            } else {
                out.extend(first.to_lowercase());
            }
            for c in chars {
                out.extend(c.to_lowercase());
            }
        }
    }
    if out.is_empty() {
        code.to_string()
    } else {
        out
    }
}

fn extract_finding_question(msg: &str) -> Option<&str> {
    let rest = msg.strip_prefix("Question '")?;
    let end = rest.find('\'')?;
    Some(&rest[..end])
}

fn extract_quoted_set_key(msg: &str) -> Option<&str> {
    let start = msg.find("{\"")?;
    let rest = &msg[start + 2..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

fn strip_markdown_ticks(s: &str) -> String {
    s.replace('`', "")
}

fn finding_action(f: &DoctorFinding, report: &DoctorReport) -> String {
    if matches!(f.code.as_str(), "LABEL_TYPO" | "LABEL_SPELLING") {
        let rule = if f.code == "LABEL_TYPO" {
            "label_typo"
        } else {
            "label_spelling"
        };
        let q = extract_finding_question(&f.message);
        let mapped: Vec<String> = report
            .label_mappings
            .iter()
            .filter(|m| m.rule == rule && q.is_none_or(|qid| m.question == qid))
            .take(4)
            .map(|m| {
                format!(
                    "{} → {} ({})",
                    format_json_scalar(&m.from),
                    format_json_scalar(&m.to),
                    fmt_count(m.rows as u64)
                )
            })
            .collect();
        if !mapped.is_empty() {
            let verb = if f.fixed { "Mapped" } else { "Will map" };
            return format!("{verb} {}", mapped.join(", "));
        }
    }
    if f.fixed {
        let fixed_copy = match f.code.as_str() {
            "UNICODE_NOT_NFC" => Some("Composed accents to standard NFC form"),
            "EMPTY_STATE_TEXT" => Some("Dropped blank or whitespace-only rows"),
            "CONFLICTING_DUPLICATE_LABELS" => {
                if report.repairs.iter().any(|r| r.rule == "conflict_moved") {
                    Some("Moved conflicting duplicate rows to conflicts.jsonl")
                } else {
                    None
                }
            }
            "MOJIBAKE" => Some("Decoded UTF-8 mojibake sequences"),
            "INVISIBLE_CHARACTERS" => Some("Removed zero-width and control characters"),
            "DUPLICATE_ITEM_IDS" => Some("Appended #1, #2, ... suffixes to duplicate IDs"),
            "SCORE_ONE_INDEXED" => Some("Shifted 1-indexed scores down by 1"),
            "TARGET_KEY_IN_STATE" => Some("Moved leaky label column from state to metadata"),
            _ => None,
        };
        if let Some(copy) = fixed_copy {
            return copy.to_string();
        }
    }
    if f.code == "LABEL_LIKE_KEY_IN_STATE"
        && let Some(remedy) = &f.remedy
    {
        return strip_markdown_ticks(remedy);
    }
    if f.code == "EXACT_DUPLICATES"
        && let Some(remedy) = &f.remedy
    {
        return format!("Kept ({})", strip_markdown_ticks(remedy));
    }
    let raw = match (f.fixed, &f.remedy) {
        (true, Some(r)) => capitalize_first(r),
        (false, Some(r)) => format!("{} — {}", f.message, r),
        (_, None) => f.message.clone(),
    };
    strip_markdown_ticks(&raw)
}

fn capitalize_first(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
        None => String::new(),
    }
}

fn finding_status(f: &DoctorFinding) -> (&'static str, &'static str) {
    if f.fixed {
        ("✓ Fixed", "status-col good")
    } else if f.fixable {
        match f.severity {
            CheckSeverity::Fail => ("✗ Fixable", "status-col bad"),
            CheckSeverity::Warn => ("! Fixable", "status-col warn"),
            CheckSeverity::Pass => ("! Available", "status-col warn"),
        }
    } else {
        match f.severity {
            CheckSeverity::Fail => ("✗ Blocking", "status-col bad"),
            CheckSeverity::Warn
                if matches!(
                    f.code.as_str(),
                    "EXACT_DUPLICATES" | "NEAR_DUPLICATE_CONFLICT"
                ) =>
            {
                ("! Kept", "status-col warn")
            }
            CheckSeverity::Warn => ("! Check", "status-col warn"),
            CheckSeverity::Pass => ("✓ Info", "status-col good"),
        }
    }
}

fn build_findings_section(report: &DoctorReport, opts: &DoctorHtmlOptions) -> String {
    let mut out = String::new();
    if report.findings.is_empty() {
        let _ = writeln!(
            out,
            "<p><span class=\"good\">✓ No issues found.</span> All {} passed structural, encoding, and label checks.</p>",
            plural(report.input.rows, "row", "rows")
        );
    } else {
        let action_head = if report.output.is_some() {
            "Action taken"
        } else {
            "Detail and next action"
        };
        let cols = [
            TableCol::text("Finding"),
            TableCol::num("Rows"),
            TableCol::text(action_head),
            TableCol::text("Status"),
        ];
        // Collapse repeated findings sharing `(code, title, fixed, severity)` (e.g. 77 per-class
        // low-support warnings) into one concise grouped row while keeping every row in All numbers.
        let mut grouped: Vec<(&DoctorFinding, usize, usize)> = Vec::new();
        for f in &report.findings {
            let title = finding_title(f);
            if let Some(slot) = grouped.iter_mut().find(|(rep, _, _)| {
                rep.code == f.code
                    && rep.fixed == f.fixed
                    && rep.severity == f.severity
                    && finding_title(rep) == title
            }) {
                slot.1 += 1;
                slot.2 += f.rows;
            } else {
                grouped.push((f, 1, f.rows));
            }
        }
        let shown = grouped.len().min(MAX_VISIBLE_FINDINGS);
        let rows: Vec<TableRow> = grouped
            .iter()
            .take(shown)
            .map(|&(f, count, total_rows)| {
                let row_cnt = if total_rows > 0 {
                    fmt_count(total_rows as u64)
                } else if count > 1 {
                    format!("{} classes", fmt_count(count as u64))
                } else {
                    DASH.to_string()
                };
                let action = if count > 1 {
                    let tail = f
                        .remedy
                        .as_deref()
                        .map(|r| format!(" — {}", strip_markdown_ticks(r)))
                        .unwrap_or_default();
                    format!(
                        "{} classes flagged (all listed in All numbers){tail}",
                        fmt_count(count as u64)
                    )
                } else {
                    finding_action(f, report)
                };
                let (status_txt, status_cls) = finding_status(f);
                TableRow::new(vec![
                    finding_title(f),
                    row_cnt,
                    action,
                    status_txt.to_string(),
                ])
                .with_cell_classes(vec!["", "", "action-col", status_cls])
            })
            .collect();
        out.push_str(&data_table(
            "Dataset findings and repairs",
            &cols,
            &rows,
            true,
        ));
        if grouped.len() > shown {
            let _ = writeln!(
                out,
                "<p class=\"note\">Showing {} of {} finding groups; all {} findings are in All numbers.</p>",
                fmt_count(shown as u64),
                fmt_count(grouped.len() as u64),
                fmt_count(report.findings.len() as u64)
            );
        }
    }

    if !report.repairs.is_empty() {
        out.push_str(&build_before_after_examples(report, opts));
    }
    out
}

fn rule_display_name(rule: &str) -> &'static str {
    match rule {
        "invalid_utf8" => "Invalid UTF-8",
        "nan" => "Bare NaN / Infinity",
        "unreadable_row" => "Unreadable row",
        "mojibake" => "Mojibake decoded",
        "invisible_characters" => "Invisible chars stripped",
        "unicode_nfc" => "Unicode NFC",
        "empty_state" => "Empty text dropped",
        "duplicate_id" => "Duplicate ID renamed",
        "label_spelling" => "Label spelling",
        "label_typo" => "Label typo",
        "label_form" => "Label format",
        "label_placeholder" => "Placeholder removed",
        "label_off_path" => "Off-path label removed",
        "score_offset" => "Score offset (-1)",
        "leaky_column" => "Leaky column moved",
        "conflict_moved" => "Conflict moved",
        "conflict_majority" => "Conflict (majority)",
        "conflict_newest" => "Conflict (newest)",
        "conflict_dropped" => "Conflict dropped",
        "conflict_answered" => "Conflict resolved",
        "label_error_accepted" => "Label error accepted",
        "label_error_dropped" => "Label error dropped",
        "label_key" => "Label key named",
        _ => "Repair",
    }
}

fn format_json_scalar(v: &Value) -> String {
    match v {
        Value::Null => "(removed)".to_string(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn extract_row_preview(before: &Value) -> Option<String> {
    let state = before.get("state")?;
    let text = match state {
        Value::String(s) => s.clone(),
        Value::Object(map) => {
            if let Some(s) = map.get("text").and_then(Value::as_str) {
                s.to_string()
            } else {
                map.values()
                    .filter_map(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .collect::<Vec<_>>()
                    .join(" ")
            }
        }
        other => other.to_string(),
    };
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(truncate_chars(trimmed, 140))
    }
}

fn conflict_pair_details(sample: &Repair, all_repairs: &[Repair]) -> (String, String) {
    let preview = extract_row_preview(&sample.before);
    let norm = preview.as_deref().map(normalize_state_for_leakage);
    let mut ids = Vec::new();
    let mut per_q: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    if let Some(ref key) = norm {
        for r in all_repairs.iter().filter(|r| r.rule == sample.rule) {
            if let Some(p) = extract_row_preview(&r.before)
                && normalize_state_for_leakage(&p) == *key
            {
                if !r.id.is_empty() && !ids.contains(&r.id) && ids.len() < 3 {
                    ids.push(r.id.clone());
                }
                if let Some(gt) = r.before.get("ground_truth").and_then(Value::as_object) {
                    for (q, v) in gt {
                        per_q
                            .entry(q.clone())
                            .or_default()
                            .insert(format_json_scalar(v));
                    }
                }
            }
        }
    }
    let id_label = if ids.is_empty() {
        sample.id.clone()
    } else {
        ids.join(" & ")
    };
    let disputed_notes: Vec<String> = per_q
        .into_iter()
        .filter(|(_, vals)| vals.len() > 1)
        .take(2)
        .map(|(q, vals)| {
            let shown: Vec<String> = vals
                .into_iter()
                .take(4)
                .map(|l| format!("<code>{}</code>", ident(&l)))
                .collect();
            format!("{}: {}", ident(&q), shown.join(" vs "))
        })
        .collect();
    let label_note = if !disputed_notes.is_empty() {
        format!(" ({})", disputed_notes.join("; "))
    } else {
        String::new()
    };
    let before_html = match preview {
        Some(p) => format!("\"<bdi dir=\"auto\">{}</bdi>\"{label_note}", escape(&p)),
        None => format!("Duplicate conflicting rows{label_note}"),
    };
    (id_label, before_html)
}

fn synthetic_before_after(rule: &str) -> (&'static str, &'static str) {
    match rule {
        "unicode_nfc" => (
            "Decomposed accents (NFD, e.g. e + \\u{301})",
            "Composed standard Unicode (NFC, e.g. é)",
        ),
        "mojibake" => (
            "UTF-8 bytes misread as Windows-1252 (e.g. cafÃ©)",
            "Decoded UTF-8 text (e.g. café)",
        ),
        "invisible_characters" => (
            "Zero-width or control characters in text (e.g. \\u{200b})",
            "Invisible characters removed",
        ),
        "invalid_utf8" => (
            "Non-UTF-8 byte sequence (e.g. 0xE9)",
            "Decoded as Windows-1252 / UTF-8",
        ),
        "nan" => ("Bare NaN or Infinity token in JSON", "JSON null"),
        "duplicate_id" => ("Repeated record ID", "Suffixed record ID (#1, #2, ...)"),
        "empty_state" => ("Row with blank or whitespace-only text", "Row dropped"),
        "unreadable_row" => ("Malformed or unparseable row", "Row omitted"),
        "leaky_column" => ("Label-named column inside state", "Moved to metadata"),
        "conflict_moved" => (
            "Identical text with conflicting labels",
            "Moved conflicting rows to conflicts.jsonl",
        ),
        "conflict_dropped" => (
            "Identical text with conflicting labels",
            "Conflicting rows dropped",
        ),
        "label_error_dropped" => ("Row with dropped suspect label", "Row dropped"),
        _ => ("Original row value", "Normalized value"),
    }
}

fn build_before_after_examples(report: &DoctorReport, opts: &DoctorHtmlOptions) -> String {
    // Pick one representative repair per distinct rule in canonical RULES order.
    let mut rule_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for r in &report.repairs {
        *rule_counts.entry(r.rule.as_str()).or_default() += 1;
    }
    let mut ordered_rules: Vec<&str> = Vec::new();
    for (rule, _, _, _, _) in RULES {
        if rule_counts.contains_key(rule) && !ordered_rules.contains(&rule) {
            ordered_rules.push(rule);
        }
    }
    for r in &report.repairs {
        if !ordered_rules.contains(&r.rule.as_str()) {
            ordered_rules.push(r.rule.as_str());
        }
    }
    if ordered_rules.is_empty() {
        return String::new();
    }

    let mut out = String::from("<h3>Before and after examples</h3>\n");
    let has_text_repair = ordered_rules.iter().take(10).any(|rule| {
        report
            .repairs
            .iter()
            .find(|r| r.rule == *rule)
            .is_some_and(|r| !is_label_only_repair(r))
    });
    let has_suspects = report
        .label_errors
        .as_ref()
        .is_some_and(|le| !le.suspects.is_empty());
    if !opts.include_examples && has_text_repair && !has_suspects {
        out.push_str(&examples_omitted_note("concrete row text diffs", None));
    }
    out.push_str("<ul class=\"diff-list\">\n");
    let dropped_ids: BTreeSet<&str> = report
        .repairs
        .iter()
        .filter(|r| r.field == "row" && !r.id.is_empty())
        .map(|r| r.id.as_str())
        .collect();
    for rule in ordered_rules.into_iter().take(10) {
        let sample = report
            .repairs
            .iter()
            .find(|r| r.rule == rule && (r.field == "row" || !dropped_ids.contains(r.id.as_str())))
            .or_else(|| report.repairs.iter().find(|r| r.rule == rule));
        let Some(sample) = sample else {
            continue;
        };
        let count = rule_counts.get(rule).copied().unwrap_or(1);
        let title = rule_display_name(rule);
        let label_only = is_label_only_repair(sample);

        let (sub_field, before_html, after_html) = if opts.include_examples {
            match rule {
                "conflict_moved" => {
                    let (ids, before_h) = conflict_pair_details(sample, &report.repairs);
                    (
                        ids,
                        before_h,
                        "Moved conflicting rows to <code>conflicts.jsonl</code>".to_string(),
                    )
                }
                "conflict_dropped" => {
                    let (ids, before_h) = conflict_pair_details(sample, &report.repairs);
                    (ids, before_h, "Dropped conflicting rows".to_string())
                }
                "empty_state" => (
                    sample.id.clone(),
                    "Whitespace-only or blank text".to_string(),
                    "Dropped row".to_string(),
                ),
                "unreadable_row" => (
                    format!("row {}", sample.row),
                    format!(
                        "<code dir=\"auto\">{}</code>",
                        escape(&truncate_chars(&format_json_scalar(&sample.before), 120))
                    ),
                    "Omitted row".to_string(),
                ),
                "label_error_dropped" if sample.field == "row" => (
                    sample.id.clone(),
                    match extract_row_preview(&sample.before) {
                        Some(p) => format!("\"<bdi dir=\"auto\">{}</bdi>\"", escape(&p)),
                        None => "Row with dropped suspect label".to_string(),
                    },
                    "Dropped row".to_string(),
                ),
                _ => {
                    let field_clean = sample
                        .field
                        .strip_prefix("ground_truth.")
                        .unwrap_or(&sample.field);
                    let sub = if sample.id.is_empty() {
                        format!("row {} · {field_clean}", sample.row)
                    } else {
                        format!("{} · {field_clean}", sample.id)
                    };
                    let before_txt = truncate_chars(&format_json_scalar(&sample.before), 140);
                    let after_txt = if rule == "leaky_column" {
                        format!("Moved to metadata (from {field_clean})")
                    } else {
                        truncate_chars(&format_json_scalar(&sample.after), 140)
                    };
                    (
                        sub,
                        format!("<code dir=\"auto\">{}</code>", ident(&before_txt)),
                        format!("<code dir=\"auto\">{}</code>", ident(&after_txt)),
                    )
                }
            }
        } else if label_only {
            let field_clean = sample
                .field
                .strip_prefix("ground_truth.")
                .unwrap_or(&sample.field);
            let sub = format!("{field_clean} · {}", plural(count, "repair", "repairs"));
            let before_txt = truncate_chars(&format_json_scalar(&sample.before), 80);
            let after_txt = truncate_chars(&format_json_scalar(&sample.after), 80);
            (
                sub,
                format!("<code>{}</code>", ident(&before_txt)),
                format!("<code>{}</code>", ident(&after_txt)),
            )
        } else {
            let (b_syn, a_syn) = synthetic_before_after(rule);
            (plural(count, "row", "rows"), escape(b_syn), escape(a_syn))
        };

        // Strict color discipline: `.diff-after` is ink-colored bold, NEVER `.good`/green.
        let _ = writeln!(
            out,
            "<li class=\"diff-item\">\
             <div class=\"diff-rule\">{}<span class=\"diff-field\">{}</span></div>\
             <div class=\"diff-pair\">\
             <div class=\"diff-line\"><span class=\"diff-tag\">before</span><span class=\"diff-before\">{before_html}</span></div>\
             <div class=\"diff-line\"><span class=\"diff-tag\">after</span><span class=\"diff-after\">{after_html}</span></div>\
             </div></li>",
            escape(title),
            ident(&sub_field)
        );
    }
    out.push_str("</ul>\n");
    out
}

fn format_label_display(qid: &str, label: &str, opts: &DoctorHtmlOptions) -> String {
    if let Some(q) = opts.questions.as_ref().and_then(|qs| qs.get(qid))
        && q.qtype == QuestionType::Score
        && let Ok(idx) = label.parse::<usize>()
        && let Some(Value::Array(levels)) = &q.criteria
        && let Some(name) = levels.get(idx).and_then(Value::as_str)
    {
        return format!("{qid} · {label} ({})", truncate_chars(name, 24));
    }
    format!("{qid} · {label}")
}

fn imbalance_note(
    counts: &BTreeMap<String, BTreeMap<String, usize>>,
    high_card_questions: &[(&str, usize)],
) -> String {
    let mut ratios: Vec<f64> = Vec::new();
    for map in counts.values() {
        let non_zero: Vec<usize> = map.values().copied().filter(|&c| c > 0).collect();
        if non_zero.len() >= 2 {
            let min = *non_zero.iter().min().unwrap_or(&1) as f64;
            let max = *non_zero.iter().max().unwrap_or(&1) as f64;
            ratios.push(max / min.max(1.0));
        }
    }
    let mut parts = Vec::new();
    if ratios.len() == 1 {
        parts.push(format!("Class imbalance ratio is {:.1}:1.", ratios[0]));
    } else if ratios.len() > 1 {
        let lo = ratios.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = ratios.iter().copied().fold(0.0_f64, f64::max);
        parts.push(format!(
            "Class imbalance ratios across {} questions range from {lo:.1}:1 to {hi:.1}:1.",
            ratios.len()
        ));
    } else if counts.values().any(|m| !m.is_empty()) {
        parts.push("Single populated label per question.".to_string());
    }
    if !high_card_questions.is_empty() {
        let desc: Vec<String> = high_card_questions
            .iter()
            .map(|(q, n)| format!("{q} ({} labels)", fmt_count(*n as u64)))
            .collect();
        parts.push(format!(
            "High-cardinality {}: showing the 5 most common and 5 rarest below; all labels are in All numbers.",
            desc.join(", ")
        ));
    }
    parts.join(" ")
}

/// Orders labels numerically when every label is an integer score (`0, 1, 2`), else by count
/// descending (tie-breaking alphabetically).
fn sort_labels(entries: &mut [(&str, usize)]) {
    let all_numeric = !entries.is_empty() && entries.iter().all(|(l, _)| l.parse::<i64>().is_ok());
    if all_numeric {
        entries.sort_by_key(|(l, _)| l.parse::<i64>().unwrap_or(0));
    } else {
        entries.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    }
}

/// Selects all labels when `<= 10`, otherwise the top 5 most common + 5 rarest (deduplicated).
fn select_visible_labels<'a>(entries: &[(&'a str, usize)]) -> Vec<(&'a str, usize)> {
    if entries.len() <= HIGH_CARDINALITY_LABELS {
        return entries.to_vec();
    }
    let mut out: Vec<(&str, usize)> = entries.iter().take(5).copied().collect();
    let tail_start = entries.len().saturating_sub(5);
    for &item in &entries[tail_start..] {
        if !out.iter().any(|(l, _)| *l == item.0) {
            out.push(item);
        }
    }
    out
}

fn build_labels_section(report: &DoctorReport, opts: &DoctorHtmlOptions) -> (&'static str, String) {
    if let Some(splits) = &report.split_labels
        && splits.split_names.len() >= 2
        && !splits.per_question.is_empty()
    {
        if report.drift.is_some() && splits.split_names.len() == 2 {
            return (
                "Label distribution comparison",
                build_compare_labels_table(splits, opts),
            );
        }
        return (
            "Labels per split",
            build_manifest_splits_table(splits, opts),
        );
    }

    if report.label_counts.is_empty() {
        return ("Label distribution", String::new());
    }

    let mut high_card: Vec<(&str, usize)> = Vec::new();
    let mut rows = Vec::new();
    for (qid, map) in &report.label_counts {
        let total: usize = map.values().sum();
        if total == 0 {
            continue;
        }
        let mut sorted: Vec<(&str, usize)> = map.iter().map(|(l, &c)| (l.as_str(), c)).collect();
        sort_labels(&mut sorted);
        if sorted.len() > HIGH_CARDINALITY_LABELS {
            high_card.push((qid.as_str(), sorted.len()));
        }
        for (lbl, cnt) in select_visible_labels(&sorted) {
            let share = cnt as f64 / total as f64;
            let disp = format_label_display(qid, lbl, opts);
            let share_str = fmt_pct(share);
            let rows_str = plural(cnt, "row", "rows");
            rows.push(TrackRow {
                label: disp.clone(),
                value: Some(share),
                interval: None,
                base: None,
                is_summary: false,
                selected: true,
                value_text: share_str.clone(),
                extra_cells: vec![TrackCell::num(rows_str, "support-cell")],
                aria_label: format!(
                    "{disp}: {} of {} rows, {share_str}.",
                    fmt_count(cnt as u64),
                    fmt_count(total as u64)
                ),
            });
        }
    }
    if rows.is_empty() {
        return ("Label distribution", String::new());
    }
    let mut out = String::new();
    let note = imbalance_note(&report.label_counts, &high_card);
    if !note.is_empty() {
        let _ = writeln!(out, "<p class=\"note\">{}</p>", escape(&note));
    }
    out.push_str(&track_table(
        "Question · label",
        TrackScale::Percent,
        TrackBaseStyle::None,
        Some("Share"),
        &[("Rows", true)],
        &rows,
    ));
    ("Label distribution", out)
}

fn build_compare_labels_table(splits: &SplitLabelSummary, opts: &DoctorHtmlOptions) -> String {
    let mut totals_a: BTreeMap<&str, usize> = BTreeMap::new();
    let mut totals_b: BTreeMap<&str, usize> = BTreeMap::new();
    let mut combined_counts: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    let mut high_card: Vec<(&str, usize)> = Vec::new();

    for (qid, map) in &splits.per_question {
        let ta: usize = map.values().map(|v| v.first().copied().unwrap_or(0)).sum();
        let tb: usize = map.values().map(|v| v.get(1).copied().unwrap_or(0)).sum();
        totals_a.insert(qid.as_str(), ta);
        totals_b.insert(qid.as_str(), tb);
        let qmap = combined_counts.entry(qid.clone()).or_default();
        for (lbl, counts) in map {
            qmap.insert(lbl.clone(), counts.iter().sum());
        }
        if map.len() > HIGH_CARDINALITY_LABELS {
            high_card.push((qid.as_str(), map.len()));
        }
    }

    let mut rows = Vec::new();
    for (qid, map) in &splits.per_question {
        let ta = totals_a.get(qid.as_str()).copied().unwrap_or(0).max(1);
        let tb = totals_b.get(qid.as_str()).copied().unwrap_or(0).max(1);
        let mut sorted: Vec<(&str, usize)> = map
            .iter()
            .map(|(l, v)| (l.as_str(), v.iter().sum()))
            .collect();
        sorted.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        for (lbl, _) in select_visible_labels(&sorted) {
            let counts = &map[lbl];
            let ca = counts.first().copied().unwrap_or(0);
            let cb = counts.get(1).copied().unwrap_or(0);
            let sa = ca as f64 / ta as f64;
            let sb = cb as f64 / tb as f64;
            let disp = format_label_display(qid, lbl, opts);
            let delta = fmt_pts_delta(sb - sa);
            rows.push(TrackRow {
                label: disp.clone(),
                value: Some(sb),
                interval: None,
                base: Some(sa),
                is_summary: false,
                selected: true,
                value_text: fmt_pct(sb),
                extra_cells: vec![
                    TrackCell::num(fmt_pct(sa), "base-cell"),
                    TrackCell::num(fmt_pct(sb), "new-cell"),
                    TrackCell::num(delta.clone(), "delta-cell"),
                    TrackCell::num(
                        format!("{} → {}", fmt_count(ca as u64), fmt_count(cb as u64)),
                        "support-cell",
                    ),
                ],
                aria_label: format!(
                    "{disp}: input {} ({ca} rows) to compared {} ({cb} rows), change {delta}.",
                    fmt_pct(sa),
                    fmt_pct(sb)
                ),
            });
        }
    }
    if rows.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    let note = imbalance_note(&combined_counts, &high_card);
    if !note.is_empty() {
        let _ = writeln!(out, "<p class=\"note\">{}</p>", escape(&note));
    }
    out.push_str(&track_legend(&[
        TrackLegendItem::new(LegendKind::BaseRing, &splits.split_names[0]),
        TrackLegendItem::new(LegendKind::NewDot, &splits.split_names[1]),
    ]));
    out.push_str(&track_table(
        "Question · label",
        TrackScale::Percent,
        TrackBaseStyle::Ring,
        None,
        &[
            (&splits.split_names[0], true),
            (&splits.split_names[1], true),
            ("Change", true),
            ("Rows", true),
        ],
        &rows,
    ));
    out
}

fn build_manifest_splits_table(splits: &SplitLabelSummary, opts: &DoctorHtmlOptions) -> String {
    let mut combined_counts: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    let mut high_card: Vec<(&str, usize)> = Vec::new();
    for (qid, map) in &splits.per_question {
        let qmap = combined_counts.entry(qid.clone()).or_default();
        for (lbl, counts) in map {
            qmap.insert(lbl.clone(), counts.iter().sum());
        }
        if map.len() > HIGH_CARDINALITY_LABELS {
            high_card.push((qid.as_str(), map.len()));
        }
    }

    let mut out = String::new();
    let mut note_parts = Vec::new();
    let imb = imbalance_note(&combined_counts, &high_card);
    if !imb.is_empty() {
        note_parts.push(imb);
    }
    if let Some(ref extra) = splits.note {
        note_parts.push(extra.clone());
    }
    if !note_parts.is_empty() {
        let _ = writeln!(
            out,
            "<p class=\"note\">{}</p>",
            escape(&note_parts.join(" "))
        );
    }

    out.push_str(
        "<div class=\"track-axis-mobile\" aria-hidden=\"true\">\
         <span>0 %</span><span>25</span><span>50</span><span>75</span><span>100 %</span></div>\n",
    );
    out.push_str(
        "<div class=\"scroll\" tabindex=\"0\" role=\"region\" aria-label=\"Label counts across splits\">\n\
         <table class=\"stack-table\">\n<thead>\n<tr>\
         <th scope=\"col\">Question · label</th>\
         <th scope=\"col\" class=\"track-col\">\
         <div class=\"scale-head\" aria-hidden=\"true\">\
         <span>0 %</span><span class=\"mid-tick\">25</span><span>50</span><span class=\"mid-tick\">75</span><span>100 %</span>\
         </div></th>",
    );
    for sp in &splits.split_names {
        let _ = write!(out, "<th scope=\"col\" class=\"num\">{}</th>", escape(sp));
    }
    out.push_str("<th scope=\"col\" class=\"num\">Total</th></tr>\n</thead>\n<tbody>\n");

    for (qid, map) in &splits.per_question {
        let q_total: usize = map.values().map(|v| v.iter().sum::<usize>()).sum();
        if q_total == 0 {
            continue;
        }
        let mut sorted: Vec<(&str, usize)> = map
            .iter()
            .map(|(l, v)| (l.as_str(), v.iter().sum()))
            .collect();
        sort_labels(&mut sorted);
        for (lbl, row_total) in select_visible_labels(&sorted) {
            let counts = &map[lbl];
            let share = row_total as f64 / q_total as f64;
            let disp = format_label_display(qid, lbl, opts);
            let aria = format!(
                "{disp}: {} of {} rows, {}.",
                fmt_count(row_total as u64),
                fmt_count(q_total as u64),
                fmt_pct(share)
            );
            let _ = write!(
                out,
                "<tr><th scope=\"row\">{}</th><td class=\"track-col\">{}</td>",
                ident(&disp),
                track_svg(TrackBaseStyle::None, Some(share), None, None, true, &aria)
            );
            for (sp, &c) in splits.split_names.iter().zip(counts) {
                let _ = write!(
                    out,
                    "<td class=\"num\" data-label=\"{}\">{}</td>",
                    escape(sp),
                    fmt_count(c as u64)
                );
            }
            let _ = writeln!(
                out,
                "<td class=\"num\" data-label=\"Total\">{}</td></tr>",
                fmt_count(row_total as u64)
            );
        }
    }
    out.push_str("</tbody>\n</table>\n</div>\n");
    out
}

fn build_lengths_section(report: &DoctorReport, tl: &TextLengthSummary) -> (&'static str, String) {
    let heading = if tl.model_limit.is_some() {
        "Text lengths against model limit"
    } else {
        "Text lengths"
    };
    let unit_word = if tl.unit == "tokens" {
        "tokens"
    } else {
        "estimated tokens"
    };
    let axis_unit = if tl.unit == "tokens" {
        "tokens"
    } else {
        "est. tokens"
    };

    let mut out = String::new();
    let lead = if let Some(trunc) = &report.truncation {
        let model = short_model_name(&trunc.model);
        let worst = trunc.questions.iter().min_by_key(|(_, room)| room.tokens);
        let max_cut = trunc
            .questions
            .values()
            .map(|r| r.truncated_rows)
            .max()
            .unwrap_or(0);
        let col_tail = if trunc.label_collisions > 0 {
            format!(
                " {} label collision group(s) after truncation.",
                fmt_count(trunc.label_collisions as u64)
            )
        } else {
            String::new()
        };
        match worst {
            Some((qid, room)) if max_cut == 0 => format!(
                "Every row fits inside {model}'s {}-token window (0 truncated; tightest prompt '{qid}' leaves {} tokens).",
                fmt_count(trunc.max_len as u64),
                fmt_count(room.tokens as u64)
            ),
            Some((qid, room)) => format!(
                "{} of {} rows ({}) exceed '{qid}'s {}-token room inside {model}'s {}-token window ({}).{col_tail}",
                fmt_count(max_cut as u64),
                fmt_count(tl.rows as u64),
                fmt_pct(max_cut as f64 / tl.rows.max(1) as f64),
                fmt_count(room.tokens as u64),
                fmt_count(trunc.max_len as u64),
                trunc.chunk_strategy
            ),
            None => format!(
                "Measured against {model}'s {}-token window.",
                fmt_count(trunc.max_len as u64)
            ),
        }
    } else if let Some(limit) = tl.model_limit {
        format!(
            "Estimated token lengths against a {}-token context window (model tokenizer weights were not installed locally).",
            fmt_count(limit as u64)
        )
    } else {
        format!(
            "Estimated token lengths across {}. Pass --checkpoint to check exact tokenizer counts against a model limit.",
            plural(tl.rows, "row", "rows")
        )
    };
    let _ = writeln!(out, "<p class=\"note\">{}</p>", escape(&lead));

    let bins: Vec<HistogramBin> = tl
        .bins
        .iter()
        .map(|b| HistogramBin {
            low: b.low as f64,
            high: b.high as f64,
            count: b.count,
        })
        .collect();
    let domain_max = tl.model_limit.unwrap_or(0).max(tl.max).max(1) as f64;
    let limit_val = tl.tightest_room.or(tl.model_limit).map(|v| v as f64);
    let limit_x = limit_val.map(|v| (v, "model limit"));

    // Only place inline summary text inside the SVG when all bars stay in the left 10 % of the
    // chart and the vertical limit line sits far right — preventing any text-over-bar overlap.
    let inline_fits = (tl.max as f64 / domain_max) <= 0.10
        && limit_val.is_none_or(|lx| lx / domain_max >= 0.65)
        && tl.min < tl.max;
    let (lead_stat, sub_stat) = if tl.min == tl.max {
        (
            format!("{} {unit_word}", fmt_count(tl.min as u64)),
            plural(tl.rows, "row", "rows"),
        )
    } else {
        (
            format!(
                "{} to {} {unit_word}",
                fmt_count(tl.min as u64),
                fmt_count(tl.max as u64)
            ),
            format!(
                "median {}, p95 {}",
                fmt_count(tl.p50 as u64),
                fmt_count(tl.p95 as u64)
            ),
        )
    };
    let summary_arg = inline_fits.then_some((lead_stat.as_str(), sub_stat.as_str()));
    let limit_desc = match limit_val {
        Some(v) => format!(", model limit at {} tokens", fmt_count(v as u64)),
        None => String::new(),
    };
    let aria = format!(
        "Text lengths across {} rows range from {} to {} {unit_word} (median {}, p95 {}){limit_desc}.",
        fmt_count(tl.rows as u64),
        fmt_count(tl.min as u64),
        fmt_count(tl.max as u64),
        fmt_count(tl.p50 as u64),
        fmt_count(tl.p95 as u64),
    );
    let svg = histogram_chart(&bins, domain_max, limit_x, axis_unit, summary_arg, &aria);

    // Avoid duplicating stats between chart inline summary and figcaption!
    let (cap_lead, cap_rest) = if let Some(trunc) = &report.truncation {
        let model = short_model_name(&trunc.model);
        let worst_q = trunc
            .questions
            .iter()
            .min_by_key(|(_, r)| r.tokens)
            .map(|(q, _)| q.as_str());
        let other_rooms: Vec<String> = trunc
            .questions
            .iter()
            .filter(|(q, _)| Some(q.as_str()) != worst_q)
            .take(4)
            .map(|(q, r)| format!("{} tokens for {q}", fmt_count(r.tokens as u64)))
            .collect();
        let room_note = if other_rooms.is_empty() {
            String::new()
        } else {
            format!("Prompt overhead leaves {}.", other_rooms.join(" and "))
        };
        if inline_fits {
            (format!("Tokenized with {model}."), room_note)
        } else {
            let tail = if room_note.is_empty() {
                format!("Tokenized with {model}.")
            } else {
                format!("Tokenized with {model}. {room_note}")
            };
            (format!("{lead_stat} ({sub_stat})."), tail)
        }
    } else if inline_fits {
        (
            "Heuristic token estimate".to_string(),
            "(~4 characters per token).".to_string(),
        )
    } else {
        (
            format!("{lead_stat} ({sub_stat})."),
            "Heuristic token estimate (~4 characters per token).".to_string(),
        )
    };

    let fig = figure(&svg, &cap_lead, &cap_rest);
    let _ = writeln!(out, "<div class=\"len-fig\">\n{fig}</div>");
    (heading, out)
}

/// Formats a suspicious-label item's text cleanly: extracts natural prose from structured JSON
/// state objects (`{"text": "...", ...}`) and inserts soft break opportunities (`\u{200B}`) inside
/// ultra-long unbroken tokens so 390 px mobile viewports never overflow horizontally.
fn format_suspect_text(raw: &str) -> String {
    let trimmed = raw.trim();
    let readable = if trimmed.starts_with('{')
        && let Ok(Value::Object(map)) = serde_json::from_str::<Value>(trimmed)
    {
        if let Some(primary) = map
            .get("text")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        {
            primary.to_string()
        } else {
            let joined: Vec<String> = map
                .iter()
                .filter_map(|(k, v)| match v {
                    Value::String(s) if !s.trim().is_empty() => Some(format!("{k}: {s}")),
                    Value::Number(_) | Value::Bool(_) => Some(format!("{k}: {v}")),
                    _ => None,
                })
                .collect();
            if joined.is_empty() {
                raw.to_string()
            } else {
                joined.join(" · ")
            }
        }
    } else {
        raw.to_string()
    };
    let capped = truncate_chars(&readable, MAX_EXAMPLE_TEXT_CHARS);
    soft_break_long_tokens(&capped)
}

/// Inserts zero-width space (`\u{200B}`) inside non-whitespace tokens longer than 24 characters
/// so CSS Grid `1fr` mobile columns wrap cleanly without pushing viewport width past 390 px.
fn soft_break_long_tokens(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut run = 0usize;
    for ch in s.chars() {
        if ch.is_whitespace() {
            run = 0;
            out.push(ch);
            continue;
        }
        out.push(ch);
        run += 1;
        if run >= 24 || (run >= 12 && matches!(ch, '_' | '/' | '-' | ':' | ',' | ';')) {
            out.push('\u{200B}');
            run = 0;
        }
    }
    out
}

fn build_suspects_section(
    le: &super::LabelErrorReport,
    opts: &DoctorHtmlOptions,
) -> (String, Option<(String, String)>) {
    let mut out = String::new();
    let total = le.suspects.len();
    let mut note_parts = Vec::new();

    if total > 0 {
        let per_q: Vec<String> = le
            .questions
            .iter()
            .filter(|q| q.suspects > 0)
            .map(|q| format!("{} {}", fmt_count(q.suspects as u64), q.question))
            .collect();
        if per_q.is_empty() {
            note_parts.push(format!(
                "Flagged {} across {} folds.",
                plural(total, "row", "rows"),
                le.folds
            ));
        } else {
            note_parts.push(format!(
                "Flagged {} across {} ({}).",
                plural(total, "row", "rows"),
                plural(per_q.len(), "question", "questions"),
                per_q.join(", ")
            ));
        }
    }
    if let (Some(sampled), Some(total_rows)) = (le.sampled_rows, le.total_rows) {
        let seed_part = le
            .sample_seed
            .map(|s| format!(" (seed {s})"))
            .unwrap_or_default();
        note_parts.push(format!(
            "Checked a deterministic sample of {} of {} rows{seed_part}.",
            fmt_count(sampled as u64),
            fmt_count(total_rows as u64)
        ));
    }
    let low_agree: Vec<String> = le
        .questions
        .iter()
        .filter(|q| q.rows > 0 && q.accuracy < 0.8)
        .map(|q| {
            format!(
                "{} on {}",
                fmt_pct(q.accuracy).replace(' ', "\u{00A0}"),
                q.question
            )
        })
        .collect();
    if !low_agree.is_empty() {
        note_parts.push(format!(
            "Out-of-fold probe agreement is {}; review the lowest quality scores first.",
            low_agree.join(" and ")
        ));
    }
    if let Some(gloss) = metric_glossary("Quality score") {
        note_parts.push(format!("Quality score: {gloss}"));
    }
    if !note_parts.is_empty() {
        let _ = writeln!(
            out,
            "<p class=\"note\">{}</p>",
            escape(&note_parts.join(" "))
        );
    }

    if total == 0 {
        let _ = writeln!(
            out,
            "<p><span class=\"good\">✓ No suspicious labels flagged.</span> Out-of-fold probes on {} agreed with the dataset labels across {} folds.</p>",
            ident(short_model_name(&le.model)),
            le.folds
        );
        return (out, None);
    }

    if !opts.include_examples {
        out.push_str(&examples_omitted_note(
            &format!("the {} suspicious label rows", fmt_count(total as u64)),
            None,
        ));
        return (out, None);
    }

    let shown = total.min(MAX_SUSPECT_EXAMPLES);
    if shown < total {
        let _ = writeln!(
            out,
            "<p class=\"note\">Showing {} of {} suspicious labels ({} omitted).</p>",
            fmt_count(shown as u64),
            fmt_count(total as u64),
            fmt_count((total - shown) as u64)
        );
    }
    let rows: Vec<ExampleRow> = le
        .suspects
        .iter()
        .take(shown)
        .map(|s| {
            let mut meta = vec![
                ("given: ".to_string(), Some(s.given_label.clone())),
                (
                    "proposed: ".to_string(),
                    Some(format!(
                        "{} ({})",
                        s.suggested_label,
                        fmt_pct(s.suggested_prob).replace(' ', "\u{00A0}")
                    )),
                ),
                (
                    "quality score ".to_string(),
                    Some(fmt_score(s.label_quality_score)),
                ),
            ];
            if let Some(dec) = &s.decision {
                meta.push(("decision: ".to_string(), Some(dec.clone())));
            }
            ExampleRow {
                id: None,
                question: s.question.clone(),
                badge: Some((s.id.clone(), None)),
                data_kind: None,
                text: format_suspect_text(&s.text),
                meta_segments: meta,
            }
        })
        .collect();
    let visible = rows.len().min(VISIBLE_SUSPECT_EXAMPLES);
    out.push_str(&example_list(&rows[..visible]));
    let more = if rows.len() > visible {
        let rest = rows.len() - visible;
        let _ = writeln!(
            out,
            "<p class=\"note\">Showing the {} most suspicious rows above; {} more are folded below.</p>",
            fmt_count(visible as u64),
            fmt_count(rest as u64)
        );
        Some((
            format!("More suspicious labels ({} more)", fmt_count(rest as u64)),
            example_list(&rows[visible..]),
        ))
    } else {
        None
    };
    (out, more)
}

fn build_trajectories_section(traj: &super::TrajectoryAudit) -> String {
    let cols = [
        TableCol::text("Metric"),
        TableCol::num("Value"),
        TableCol::text("Status"),
    ];
    let flaw_status = |n: usize| {
        if n > 0 {
            ("! Review", "status-col warn")
        } else {
            ("✓ Clean", "status-col good")
        }
    };
    let (e_txt, e_cls) = flaw_status(traj.empty_turns);
    let (c_txt, c_cls) = flaw_status(traj.cut_turns);
    let (r_txt, r_cls) = flaw_status(traj.results_without_call);
    let (u_txt, u_cls) = flaw_status(traj.calls_without_result);
    let rows = vec![
        TableRow::new(vec![
            "Trajectory rows".into(),
            fmt_count(traj.rows as u64),
            "✓ Audited".into(),
        ])
        .with_cell_classes(vec!["", "", "status-col good"]),
        TableRow::new(vec![
            "Turns (total / p50 / p95 / max)".into(),
            format!(
                "{} ({} / {} / {})",
                fmt_count(traj.turns as u64),
                fmt_count(traj.turns_p50 as u64),
                fmt_count(traj.turns_p95 as u64),
                fmt_count(traj.turns_max as u64)
            ),
            DASH.into(),
        ]),
        TableRow::new(vec![
            "Tool output token share".into(),
            fmt_pct(traj.tool_output_share),
            DASH.into(),
        ]),
        TableRow::new(vec![
            "Turn error rate".into(),
            fmt_pct(traj.error_rate),
            DASH.into(),
        ]),
        TableRow::new(vec![
            "Empty turns".into(),
            fmt_count(traj.empty_turns as u64),
            e_txt.into(),
        ])
        .with_cell_classes(vec!["", "", e_cls]),
        TableRow::new(vec![
            "Cut turns".into(),
            fmt_count(traj.cut_turns as u64),
            c_txt.into(),
        ])
        .with_cell_classes(vec!["", "", c_cls]),
        TableRow::new(vec![
            "Tool results without call".into(),
            fmt_count(traj.results_without_call as u64),
            r_txt.into(),
        ])
        .with_cell_classes(vec!["", "", r_cls]),
        TableRow::new(vec![
            "Tool calls without result".into(),
            fmt_count(traj.calls_without_result as u64),
            u_txt.into(),
        ])
        .with_cell_classes(vec!["", "", u_cls]),
    ];
    data_table("Agent trajectory health summary", &cols, &rows, true)
}

fn build_drift_section(report: &DoctorReport, drift: &super::DriftReport) -> String {
    let mut out = String::new();
    let mut note_parts = vec![format!(
        "Comparing {} ({}) against {} ({}).",
        basename(&report.input.path),
        plural(drift.reference_rows, "row", "rows"),
        basename(&drift.other.path),
        plural(drift.other.rows, "row", "rows")
    )];
    if !drift.new_columns.is_empty() {
        note_parts.push(format!("New columns: {}.", drift.new_columns.join(", ")));
    }
    if !drift.missing_columns.is_empty() {
        note_parts.push(format!(
            "Missing columns: {}.",
            drift.missing_columns.join(", ")
        ));
    }
    let _ = writeln!(
        out,
        "<p class=\"note\">{}</p>",
        escape(&note_parts.join(" "))
    );

    let cols = [
        TableCol::text("Measure"),
        TableCol::num("Value"),
        TableCol::num("p"),
        TableCol::text("Status"),
    ];
    let rows: Vec<TableRow> = drift
        .measures
        .iter()
        .map(|m| {
            let val_str = if m.name.starts_with("columns.") {
                fmt_count(m.value.max(0.0).round() as u64)
            } else {
                fmt_score(m.value)
            };
            let p_str = m.p_value.map_or_else(|| DASH.to_string(), fmt_p_value);
            let (st_txt, st_cls) = if m.shifted {
                ("! Shifted", "status-col warn")
            } else {
                ("✓ Stable", "status-col good")
            };
            TableRow::new(vec![m.name.clone(), val_str, p_str, st_txt.to_string()])
                .with_description(m.meaning.clone())
                .with_cell_classes(vec!["", "", "", st_cls])
        })
        .collect();
    out.push_str(&data_table("Dataset drift measures", &cols, &rows, true));
    out
}

fn build_all_numbers_details(report: &DoctorReport, opts: &DoctorHtmlOptions) -> String {
    let mut out = String::new();

    // 1. Complete findings table (with machine codes)
    if !report.findings.is_empty() {
        out.push_str("<h3>All findings</h3>\n");
        let cols = if opts.include_examples {
            vec![
                TableCol::text("Code"),
                TableCol::text("Severity"),
                TableCol::num("Rows"),
                TableCol::text("Status"),
                TableCol::text("Sample IDs"),
            ]
        } else {
            vec![
                TableCol::text("Code"),
                TableCol::text("Severity"),
                TableCol::num("Rows"),
                TableCol::text("Status"),
            ]
        };
        let rows: Vec<TableRow> = report
            .findings
            .iter()
            .map(|f| {
                let sev = match f.severity {
                    CheckSeverity::Fail => "FAIL",
                    CheckSeverity::Warn => "WARN",
                    CheckSeverity::Pass => "PASS",
                };
                let (st_txt, st_cls) = finding_status(f);
                let cnt = if f.rows > 0 {
                    fmt_count(f.rows as u64)
                } else {
                    DASH.to_string()
                };
                let mut cells = vec![f.code.clone(), sev.to_string(), cnt, st_txt.to_string()];
                let mut classes = vec!["", "", "", st_cls];
                if opts.include_examples {
                    let ids = if f.sample_ids.is_empty() {
                        DASH.to_string()
                    } else {
                        f.sample_ids.join(", ")
                    };
                    cells.push(ids);
                    classes.push("");
                }
                TableRow::new(cells).with_cell_classes(classes)
            })
            .collect();
        out.push_str(&data_table("All doctor findings", &cols, &rows, true));
    }

    // 2. Complete label counts (crucial when >10 labels were truncated in the main view)
    if !report.label_counts.is_empty() {
        out.push_str("<h3>All label counts</h3>\n");
        let cols = [
            TableCol::text("Question"),
            TableCol::text("Label"),
            TableCol::num("Rows"),
            TableCol::num("Share"),
        ];
        let mut rows = Vec::new();
        for (qid, map) in &report.label_counts {
            let total: usize = map.values().sum();
            let mut sorted: Vec<(&String, &usize)> = map.iter().collect();
            sorted.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
            for (lbl, &cnt) in sorted {
                let share = if total > 0 {
                    cnt as f64 / total as f64
                } else {
                    0.0
                };
                rows.push(TableRow::new(vec![
                    qid.clone(),
                    lbl.clone(),
                    fmt_count(cnt as u64),
                    fmt_pct(share),
                ]));
            }
        }
        out.push_str(&data_table("Complete label counts", &cols, &rows, true));
    }

    // 3. Label-error probe agreement per question
    if let Some(le) = &report.label_errors
        && !le.questions.is_empty()
    {
        out.push_str("<h3>Probe agreement per question</h3>\n");
        let cols = [
            TableCol::text("Question"),
            TableCol::num("Rows"),
            TableCol::num("Clusters"),
            TableCol::num("Probe agreement"),
            TableCol::num("Est. noise"),
            TableCol::num("Suspects"),
        ];
        let rows: Vec<TableRow> = le
            .questions
            .iter()
            .map(|q| {
                TableRow::new(vec![
                    q.question.clone(),
                    fmt_count(q.rows as u64),
                    fmt_count(q.clusters as u64),
                    fmt_pct(q.accuracy),
                    fmt_pct(q.error_rate),
                    fmt_count(q.suspects as u64),
                ])
            })
            .collect();
        out.push_str(&data_table("Label error probe summary", &cols, &rows, true));
    }

    // 4. Truncation token room per question
    if let Some(trunc) = &report.truncation
        && !trunc.questions.is_empty()
    {
        out.push_str("<h3>Token room per question</h3>\n");
        let cols = [
            TableCol::text("Question"),
            TableCol::num("Token room"),
            TableCol::num("Truncated rows"),
            TableCol::num("Truncated share"),
        ];
        let rows: Vec<TableRow> = trunc
            .questions
            .iter()
            .map(|(qid, room)| {
                TableRow::new(vec![
                    qid.clone(),
                    fmt_count(room.tokens as u64),
                    fmt_count(room.truncated_rows as u64),
                    fmt_pct(room.truncated_share),
                ])
            })
            .collect();
        out.push_str(&data_table("Token room per question", &cols, &rows, true));
    }

    // 5. Label mappings
    if !report.label_mappings.is_empty() {
        out.push_str("<h3>Label mappings</h3>\n");
        let cols = [
            TableCol::text("Question"),
            TableCol::text("From"),
            TableCol::text("To"),
            TableCol::text("Rule"),
            TableCol::num("Rows"),
        ];
        let rows: Vec<TableRow> = report
            .label_mappings
            .iter()
            .map(|m| {
                TableRow::new(vec![
                    m.question.clone(),
                    format_json_scalar(&m.from),
                    format_json_scalar(&m.to),
                    m.rule.clone(),
                    fmt_count(m.rows as u64),
                ])
            })
            .collect();
        out.push_str(&data_table("Label mappings", &cols, &rows, true));
    }

    // 6. Repair log (full row log capped at 100 ONLY when --html-examples is on; rule counts otherwise)
    if !report.repairs.is_empty() {
        if opts.include_examples {
            out.push_str("<h3>Repair log</h3>\n");
            let total = report.total_repairs();
            let shown = report.repairs.len().min(MAX_FOLDED_REPAIRS);
            if total > shown {
                let _ = writeln!(
                    out,
                    "<p class=\"note\">Showing first {} of {} repairs.</p>",
                    fmt_count(shown as u64),
                    fmt_count(total as u64)
                );
            }
            out.push_str(
                "<div class=\"scroll\" tabindex=\"0\" role=\"region\" aria-label=\"Repair log\">\n\
                 <table class=\"stack-table\">\n<thead>\n<tr>\
                 <th scope=\"col\" class=\"num\">Row</th>\
                 <th scope=\"col\">ID</th>\
                 <th scope=\"col\">Rule</th>\
                 <th scope=\"col\">Field</th>\
                 <th scope=\"col\">Before</th>\
                 <th scope=\"col\">After</th>\
                 </tr>\n</thead>\n<tbody>\n",
            );
            for r in report.repairs.iter().take(shown) {
                let before = if r.field == "row" {
                    extract_row_preview(&r.before)
                        .map(|p| truncate_chars(&p, 60))
                        .unwrap_or_else(|| "(blank row)".to_string())
                } else {
                    truncate_chars(&format_json_scalar(&r.before), 60)
                };
                let after = truncate_chars(&format_json_scalar(&r.after), 60);
                let id_str = if r.id.is_empty() { DASH } else { r.id.as_str() };
                let _ = writeln!(
                    out,
                    "<tr>\
                     <th scope=\"row\" class=\"num\">{}</th>\
                     <td data-label=\"ID\">{}</td>\
                     <td data-label=\"Rule\">{}</td>\
                     <td data-label=\"Field\">{}</td>\
                     <td data-label=\"Before\"><bdi dir=\"auto\">{}</bdi></td>\
                     <td data-label=\"After\"><bdi dir=\"auto\">{}</bdi></td>\
                     </tr>",
                    fmt_count(r.row as u64),
                    ident(id_str),
                    ident(&r.rule),
                    ident(&r.field),
                    ident(&before),
                    ident(&after),
                );
            }
            out.push_str("</tbody>\n</table>\n</div>\n");
        } else {
            out.push_str("<h3>Repairs by rule</h3>\n");
            let mut by_rule: BTreeMap<&str, usize> = BTreeMap::new();
            for r in &report.repairs {
                *by_rule.entry(r.rule.as_str()).or_default() += 1;
            }
            let cols = [TableCol::text("Rule"), TableCol::num("Repairs")];
            let rows: Vec<TableRow> = by_rule
                .into_iter()
                .map(|(rule, count)| TableRow::new(vec![rule.to_string(), fmt_count(count as u64)]))
                .collect();
            out.push_str(&data_table("Repairs by rule", &cols, &rows, true));
        }
    }

    out
}

fn build_fingerprints_details(report: &DoctorReport, opts: &DoctorHtmlOptions) -> String {
    let mut kv: Vec<(String, String, bool)> = Vec::new();
    kv.push(("Report format".into(), report.kind.clone(), true));
    kv.push((
        "Input file".into(),
        format!(
            "{} ({}, SHA-256 {})",
            report.input.path,
            plural(report.input.rows, "row", "rows"),
            report.input.sha256
        ),
        true,
    ));
    if let Some(out) = &report.output {
        kv.push((
            "Clean output".into(),
            format!(
                "{} ({}, SHA-256 {})",
                out.path,
                plural(out.rows, "row", "rows"),
                out.sha256
            ),
            true,
        ));
    }
    for rf in &report.review_files {
        kv.push((
            format!("Review file ({})", basename(&rf.path)),
            format!(
                "{} ({}, SHA-256 {})",
                rf.path,
                plural(rf.rows, "row", "rows"),
                rf.sha256
            ),
            true,
        ));
    }
    if let Some(schema) = &opts.schema_path {
        let val = match &opts.schema_sha256 {
            Some(sha) => format!("{} (SHA-256 {sha})", schema.display()),
            None => schema.display().to_string(),
        };
        kv.push(("Schema".into(), val, true));
    }
    if let Some(trunc) = &report.truncation {
        kv.push((
            "Truncation model".into(),
            format!(
                "{} ({}, max_len {})",
                trunc.model, trunc.chunk_strategy, trunc.max_len
            ),
            true,
        ));
    }
    if let Some(le) = &report.label_errors {
        let sample_info = match (le.sampled_rows, le.total_rows, le.sample_seed) {
            (Some(s), Some(t), Some(seed)) => {
                format!(
                    ", sampled {} of {} rows, seed {seed}",
                    fmt_count(s as u64),
                    fmt_count(t as u64)
                )
            }
            _ => String::new(),
        };
        kv.push((
            "Label-error probe".into(),
            format!(
                "{} ({} folds, fingerprint {}{sample_info})",
                le.model, le.folds, le.fingerprint
            ),
            true,
        ));
    }
    if let Some(drift) = &report.drift {
        kv.push((
            "Compared dataset".into(),
            format!(
                "{} ({}, SHA-256 {})",
                drift.other.path,
                plural(drift.other.rows, "row", "rows"),
                drift.other.sha256
            ),
            true,
        ));
    }
    if let Some(dir) = &opts.report_dir {
        kv.push(("Report directory".into(), dir.display().to_string(), true));
    }
    let mut param_parts = Vec::new();
    if let Some(seed) = opts.seed {
        param_parts.push(format!("seed {seed}"));
    }
    if let Some(sim) = opts.dedup_sim {
        param_parts.push(format!("dedup_sim {sim:.2}"));
    }
    if !param_parts.is_empty() {
        kv.push(("Parameters".into(), param_parts.join(", "), true));
    }
    let mut out = kv_table(&kv);
    if !report.notes.is_empty() {
        out.push_str("<h3>Notes</h3>\n");
        for note in &report.notes {
            let _ = writeln!(out, "<p class=\"note\">{}</p>", escape(note));
        }
    }
    out
}

fn build_next_commands(report: &DoctorReport, opts: &DoctorHtmlOptions) -> Vec<String> {
    let schema = opts
        .schema_path
        .as_deref()
        .map(|p| shell_arg(&p.display().to_string()))
        .unwrap_or_else(|| "schema.json".to_string());
    let input = shell_arg(&report.input.path);

    let unfixable_fails = report
        .findings
        .iter()
        .filter(|f| f.severity == CheckSeverity::Fail && !f.fixable)
        .count();
    let has_leaky = report
        .findings
        .iter()
        .any(|f| f.code == "TARGET_KEY_IN_STATE" && !f.fixed);
    let total_repairs = report.total_repairs();

    if has_leaky {
        return vec![format!(
            "lemmata dataset doctor --file {input} --schema {schema} --fix --drop-leaky-cols --out clean.jsonl"
        )];
    }
    if unfixable_fails > 0 {
        return vec![format!(
            "lemmata dataset import --file {input} --schema {schema} --output clean.jsonl"
        )];
    }
    if report.output.is_none() && total_repairs > 0 {
        return vec![format!(
            "lemmata dataset doctor --file {input} --schema {schema} --fix --out clean.jsonl"
        )];
    }
    let target = report
        .output
        .as_ref()
        .map(|o| o.path.as_str())
        .unwrap_or(report.input.path.as_str());
    let target_rows = report.output.as_ref().map_or(report.input.rows, |o| o.rows);
    if target_rows == 0 {
        return Vec::new();
    }

    // If inspecting a split file inside an existing split directory, suggest `finetune run`.
    let target_path = Path::new(target);
    let stem = target_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if matches!(stem.as_str(), "train" | "val" | "cal")
        && report.split_labels.is_some()
        && let Some(parent) = target_path.parent().filter(|p| !p.as_os_str().is_empty())
    {
        let model = report
            .truncation
            .as_ref()
            .map(|t| checkpoint_cli_arg(&t.model))
            .unwrap_or("multilingual");
        return vec![format!(
            "lemmata finetune run --split-dir {} --schema {schema} -c {} --out runs/ft",
            shell_arg(&parent.display().to_string()),
            shell_arg(model)
        )];
    }

    vec![format!(
        "lemmata dataset split --file {} --schema {schema} --out-dir splits",
        shell_arg(target)
    )]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::doctor::{
        FileRecord, LabelErrorReport, QuestionLabelErrors, REPORT_KIND, SuspectedLabel,
    };
    use serde_json::json;

    #[test]
    fn suspicious_labels_500_cap_sampling_disclosure_and_size_under_2mb() {
        let long_text =
            "Long customer support ticket describing recurring invoice and API webhook issues. "
                .repeat(25);
        let arabic = "تم خصم مبلغ مكرر من الفاتورة رقم 98412 ولم يصل الاسترداد بعد.";
        let hostile = "\"><script>alert(1)</script><img src=x onerror=alert(2)> \u{202e}";
        let suspects: Vec<SuspectedLabel> = (0..1000)
            .map(|i| SuspectedLabel {
                id: format!("S{i:04}"),
                question: "department".into(),
                text: if i == 0 {
                    format!("{arabic} {hostile}")
                } else {
                    format!("Row {i}: {long_text}")
                },
                given_label: "sales".into(),
                suggested_label: "billing".into(),
                self_confidence: 0.02 + (i as f64) * 0.0001,
                suggested_prob: 0.96,
                normalized_margin: -0.94,
                entropy: 0.15,
                label_quality_score: 0.01 + (i as f64) * 0.0005,
                decision: None,
                suggested_value: json!("billing"),
            })
            .collect();
        let report = DoctorReport {
            kind: REPORT_KIND.into(),
            input: FileRecord {
                path: "huge.jsonl".into(),
                sha256: "a".repeat(64),
                rows: 150_000,
            },
            output: None,
            review_files: Vec::new(),
            findings: Vec::new(),
            label_mappings: Vec::new(),
            repairs: Vec::new(),
            truncation: None,
            trajectories: None,
            label_errors: Some(LabelErrorReport {
                model: "convaiinnovations/laya-multilingual".into(),
                fingerprint: "deadbeef12345678".into(),
                folds: 5,
                embedding_cache: "/tmp/cache.safetensors".into(),
                total_rows: Some(150_000),
                sampled_rows: Some(100_000),
                sample_seed: Some(42),
                sample_note: Some("Dataset has 150000 rows (> 100000).".into()),
                questions: vec![QuestionLabelErrors {
                    question: "department".into(),
                    rows: 100_000,
                    clusters: 98_500,
                    accuracy: 0.892,
                    error_rate: 0.041,
                    thresholds: BTreeMap::new(),
                    joint: BTreeMap::new(),
                    suspects: 1000,
                    notes: Vec::new(),
                }],
                suspects,
            }),
            drift: None,
            notes: Vec::new(),
            total_repairs: None,
            label_counts: BTreeMap::from([(
                "department".into(),
                BTreeMap::from([("billing".into(), 75_000), ("sales".into(), 75_000)]),
            )]),
            split_labels: None,
            text_lengths: None,
        };

        // Without `--html-examples`: zero suspect texts, discloses sampling + omission + quality score.
        let html_off = render(&report, &DoctorHtmlOptions::default());
        assert!(!html_off.contains("<script"));
        assert!(!html_off.contains("Long customer support ticket"));
        assert!(!html_off.contains(arabic));
        assert!(html_off.contains("100,000"));
        assert!(html_off.contains("150,000"));
        assert!(html_off.contains("seed 42"));
        assert!(html_off.contains("--html-examples"));
        assert!(html_off.contains("0 is likely wrong, 1 is clean"));

        // With `--html-examples`: capped at 500 rows, explicit omission count, escaped hostile + RTL, < 2 MB.
        let html_on = render(
            &report,
            &DoctorHtmlOptions {
                include_examples: true,
                ..DoctorHtmlOptions::default()
            },
        );
        assert!(!html_on.contains("<script"));
        assert!(!html_on.contains('\u{202e}'));
        assert!(html_on.contains(arabic));
        assert!(html_on.contains("dir=\"auto\""));
        assert_eq!(html_on.matches("<li class=\"example-row\"").count(), 500);
        assert!(html_on.contains("Showing 500 of 1,000 suspicious labels (500 omitted)"));
        assert!(html_on.contains("S0000"));
        assert!(!html_on.contains("S0500"));
        assert!(
            html_on.len() < 2 * 1024 * 1024,
            "HTML size {} bytes exceeded 2 MB limit",
            html_on.len()
        );
    }

    #[test]
    fn suspect_text_extracts_json_prose_and_soft_breaks_long_tokens() {
        let structured = r#"{"text":"Duplicate invoice charge on account 42.","target_audience":"clinic","channel":"web"}"#;
        assert_eq!(
            format_suspect_text(structured),
            "Duplicate invoice charge on account 42."
        );
        let unbroken = "a".repeat(60);
        let broken = format_suspect_text(&unbroken);
        assert!(broken.contains('\u{200B}'), "expected soft break: {broken}");
    }
}
