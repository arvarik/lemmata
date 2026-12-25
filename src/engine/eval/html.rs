//! Evaluation report as one standalone offline HTML page, built on [`crate::ui::html`].
//!
//! Zero JavaScript, zero external requests, strict Content Security Policy, and all untrusted
//! model/label/dataset strings passed through [`crate::ui::html::escape`].

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::Path;

use anyhow::Result;

use super::Evaluation;
use super::judge::QuestionJudge;
use super::predictions::JudgedAnswer;
use super::report::{
    CoverageLevel, Curve, EvalReport, Metrics, OperatingPoint, QuestionReport, ReliabilityBin,
    Thresholds,
};
use crate::datasource::DataItem;
use crate::ui::html::{
    self, ChartUnit, ConfusionMatrix, CoveragePoint, ExampleRow, LegendKind, LineChart, LineSeries,
    MetricItem, MixupPair, Page, ReliabilityBinPoint, TableCol, TableRow, TrackBaseStyle,
    TrackCell, TrackLegendItem, TrackRow, TrackScale, anchor_id, confusion_matrix, data_table,
    escape, example_list, examples_included_note, examples_omitted_note, figure, fmt_count, fmt_ms,
    fmt_pct, fmt_pct_interval, fmt_pct_opt, fmt_ratio_of_100, fmt_score, fmt_score_opt, ident,
    kv_table, line_chart, metric_strip, reliability_chart, selective_accuracy_chart,
    top_mixup_pairs, track_legend, track_table,
};

/// Questions with at most this many labels show a full `N x N` mix-up matrix; higher-cardinality
/// questions show top mix-up pairs, hardest labels, and a folded full label list.
const MAX_MATRIX_LABELS: usize = 10;

/// Maximum number of wrong-answer rows embedded on the page when `--html-examples` is passed.
const MAX_WRONG_EXAMPLES: usize = 500;

/// Top wrong-answer rows shown outside `<details>` so the 3-question `eval` page stays compact
/// (`<= 1,800 px` at 1280 px with folded sections closed).
const VISIBLE_WRONG_EXAMPLES: usize = 4;

/// Character cap per displayed user-text excerpt in folded `<details>` rows so even 500 hostile
/// rows stay well under 2 MB.
const MAX_EXAMPLE_CHARS: usize = 360;

/// Word-boundary character cap for the 4 visible wrong-answer rows so long multilingual tickets
/// stay at 2 lines and the 3-question `eval` page stays comfortably under 1,800 px.
const VISIBLE_EXAMPLE_CHARS: usize = 135;

impl Evaluation {
    /// Renders the evaluation report as a standalone offline HTML page with user row text omitted
    /// by default (privacy-safe).
    pub fn to_html(&self) -> Result<String> {
        self.to_html_with_examples(None, None, None, None)
    }

    /// Renders the evaluation report as a standalone offline HTML page.
    ///
    /// Pass `items = Some(...)` only when `--html-examples` is enabled: wrong answers are sorted
    /// most-confident mistakes first, capped at 500 rows (top 4 visible, up to 496 folded), and
    /// mix-up matrix cells link directly to their matching wrong answers. When `items` is `None`,
    /// zero user input texts are embedded and a privacy note explains `--html-examples`.
    pub fn to_html_with_examples(
        &self,
        items: Option<&[DataItem]>,
        source_label: Option<&str>,
        rerun_cmd: Option<&str>,
        next_cmd: Option<&str>,
    ) -> Result<String> {
        let report = &self.report;
        let display_model = short_model_name(&report.model);
        let item_word = if report.items == 1 { "item" } else { "items" };
        let ans_word = if report.overall.sample_count == 1 {
            "answer"
        } else {
            "answers"
        };
        let grp_word = if report.clusters == 1 {
            "group"
        } else {
            "groups"
        };
        let counts_text = format!(
            "{} {item_word}, {} {ans_word}, {} {grp_word}",
            fmt_count(report.items as u64),
            fmt_count(report.overall.sample_count as u64),
            fmt_count(report.clusters as u64)
        );
        let kicker_right = match source_label {
            Some(src) if !src.is_empty() => format!("eval · {src} ({counts_text})"),
            _ => format!("eval · {counts_text}"),
        };
        let answer_noun = split_answer_noun(source_label);
        let headline = match (report.overall.accuracy, &report.latency) {
            (Some(acc), Some(lat)) if lat.p50_ms.is_finite() => format!(
                "Right on {} {answer_noun}, at {} per item.",
                fmt_ratio_of_100(acc),
                nbsp_ms(lat.p50_ms)
            ),
            (Some(acc), _) => format!("Right on {} {answer_noun}.", fmt_ratio_of_100(acc)),
            (None, _) => "No judged answers on this split.".to_string(),
        };

        let mut page = Page::new(
            format!("Evaluation: {display_model} | lemmata"),
            &display_model,
            kicker_right,
            headline,
        )
        .compact(true);

        if let Some(warning) = report.label_warning() {
            page = page.hint(format!("! {warning}"));
        } else if report.unanswered > 0 {
            page = page.hint(format!(
                "! The model left {} questions without an answer; metrics leave them out.",
                fmt_count(report.unanswered as u64)
            ));
        }
        if report.unlabelled > 0 {
            page = page.lead_note(format!(
                "{} answers had no gold label and were excluded from metrics.",
                fmt_count(report.unlabelled as u64)
            ));
        }

        let (judged, _) = self.predictions.judged()?;
        let judges = self.predictions.judges();
        let wrong_total = judged.iter().filter(|a| !a.judged.correct).count();
        let include_examples = items.is_some();

        let single_question = report.questions.len() == 1;
        let (example_rows, assigned_anchors) = match items {
            Some(items_slice) if wrong_total > 0 => collect_wrong_examples(
                &self.predictions,
                &judged,
                &judges,
                items_slice,
                single_question,
            ),
            _ => (Vec::new(), HashSet::new()),
        };

        // Section 1: Unified accuracy track table + plain-language 5-metric glossary strip
        let lead = build_lead_section(report);
        page = page.section_sr_heading("questions", "Accuracy by question", lead);

        // Section 2: Mix-ups (<= 10 labels -> heat matrices; > 10 labels -> top pairs + hardest)
        let mixups = build_mixups_section(report, include_examples, &assigned_anchors);
        if !mixups.is_empty() {
            page = page.section("mixups", "Mix-ups", mixups);
        }

        // Section 3: Confidence & deferral side-by-side charts
        let calibration = build_calibration_section(report);
        if !calibration.is_empty() {
            page = page.section("calibration", "Confidence and deferral", calibration);
        }

        // Section 4: Wrong answers (top 4 visible when --html-examples; privacy disclosure otherwise)
        let mut folded_wrong: Option<(String, String)> = None;
        if report.overall.sample_count > 0 {
            let wrong_html = if wrong_total == 0 {
                format!(
                    "<p><span class=\"good\">✓ No wrong answers on this split.</span> \
                     All {} {item_word} ({} {ans_word}) matched the ground-truth labels.</p>\n",
                    fmt_count(report.items as u64),
                    fmt_count(report.overall.sample_count as u64)
                )
            } else if !include_examples {
                examples_omitted_note("wrong answers", rerun_cmd)
            } else {
                let shown_total = example_rows.len();
                let visible_n = shown_total.min(VISIBLE_WRONG_EXAMPLES);
                let folded_n = shown_total.saturating_sub(visible_n);
                let omitted = wrong_total.saturating_sub(shown_total);
                let source_name = source_label.unwrap_or("evaluated items");
                let mut html_out =
                    examples_included_note(source_name, shown_total, wrong_total, "wrong answers");
                let visible_rows: Vec<ExampleRow> = example_rows[..visible_n]
                    .iter()
                    .map(|row| {
                        let mut compact = row.clone();
                        compact.text = truncate_words(&row.text, VISIBLE_EXAMPLE_CHARS);
                        compact
                    })
                    .collect();
                html_out.push_str(&example_list(&visible_rows));
                if folded_n > 0 {
                    let summary = if omitted > 0 {
                        format!(
                            "Remaining {} wrong answers ({} omitted)",
                            fmt_count(folded_n as u64),
                            fmt_count(omitted as u64)
                        )
                    } else {
                        let wrong_word = if folded_n == 1 {
                            "wrong answer"
                        } else {
                            "wrong answers"
                        };
                        format!("Remaining {} {wrong_word}", fmt_count(folded_n as u64))
                    };
                    let mut body = example_list(&example_rows[visible_n..]);
                    if omitted > 0 {
                        let _ = writeln!(
                            body,
                            "<p class=\"note\">Showing the {} most confident mistakes out of {} wrong answers ({} lower-confidence omitted).</p>",
                            fmt_count(shown_total as u64),
                            fmt_count(wrong_total as u64),
                            fmt_count(omitted as u64)
                        );
                    }
                    folded_wrong = Some((summary, body));
                }
                html_out
            };
            page = page.section("wrong", "Wrong answers", wrong_html);
        }

        // Folded <details>: remaining wrong answers (if > 4), All numbers, Settings and fingerprints
        if let Some((summary, body)) = folded_wrong {
            page = page.details(summary, body);
        }
        let all_numbers = build_all_numbers_details(report, &judged);
        if !all_numbers.is_empty() {
            page = page.details("All numbers", all_numbers);
        }
        page = page.details(
            "Settings and fingerprints",
            build_fingerprints_details(report),
        );

        if let Some(cmd) = next_cmd {
            page = page.next_cmd(cmd);
        }

        Ok(page.render())
    }
}

/// Non-breaking percentage for wrapping prose/captions/metadata (`79.4\u{00A0}%`).
fn nbsp_pct(share: f64) -> String {
    fmt_pct(share).replace(" %", "\u{00A0}%")
}

/// Non-breaking millisecond latency with thousands grouping from 1,000 ms up (`3,349.1\u{00A0}ms`).
fn nbsp_ms(ms: f64) -> String {
    if !ms.is_finite() {
        return html::DASH.to_string();
    }
    let clean = if ms.abs() < 0.05 { 0.0 } else { ms };
    if clean.abs() >= 1000.0 {
        let sign = if clean < 0.0 { "-" } else { "" };
        let tenths = (clean.abs() * 10.0).round() as u64;
        format!("{sign}{}.{}\u{00A0}ms", fmt_count(tenths / 10), tenths % 10)
    } else {
        fmt_ms(clean).replace(" ms", "\u{00A0}ms")
    }
}

/// Returns `"test answers"` when evaluating a `test.*` split, otherwise `"answers"`.
fn split_answer_noun(source_label: Option<&str>) -> &'static str {
    let Some(src) = source_label else {
        return "answers";
    };
    let stem = Path::new(src)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    if stem.eq_ignore_ascii_case("test") {
        "test answers"
    } else {
        "answers"
    }
}

/// Extracts human-readable item text for example rows, unwrapping `{"text": "..."}` even when
/// additional metadata fields sit alongside `"text"` in `item.state`.
fn display_item_text(item: &DataItem) -> String {
    let raw = item
        .state
        .as_object()
        .and_then(|map| map.get("text"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty());
    let text = match raw {
        Some(s) => s.to_string(),
        None => item.state_text().into_owned(),
    };
    truncate_chars(&text, MAX_EXAMPLE_CHARS)
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut iter = s.chars();
    let head: String = iter.by_ref().take(max_chars).collect();
    if iter.next().is_some() {
        let trimmed = head.trim_end().trim_end_matches(['.', '…']);
        format!("{trimmed}…")
    } else {
        head
    }
}

fn truncate_words(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let head: String = s.chars().take(max_chars).collect();
    let cut = head
        .rfind(char::is_whitespace)
        .filter(|&pos| pos >= head.len() / 2)
        .map_or(head.as_str(), |pos| head[..pos].trim_end())
        .trim_end_matches(['.', '…']);
    format!("{cut}…")
}

struct WrongAnswerRecord {
    question_id: String,
    item_id: String,
    text: String,
    truth_label: String,
    pred_label: String,
    confidence: f64,
    pair_anchor: Option<String>,
}

fn format_label_set(indices: &[usize], labels: &[String]) -> String {
    if indices.is_empty() {
        return "(none)".to_string();
    }
    indices
        .iter()
        .filter_map(|&i| labels.get(i).map(String::as_str))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Collects wrong answers across all judged predictions, sorted most-confident mistakes first and
/// capped at [`MAX_WRONG_EXAMPLES`], assigning one unique `#err-...` anchor to the first (most
/// confident) occurrence of each `(question, truth, predicted)` mix-up pair.
fn collect_wrong_examples(
    predictions: &super::predictions::Predictions,
    judged: &[JudgedAnswer<'_>],
    judges: &BTreeMap<&str, QuestionJudge>,
    items: &[DataItem],
    single_question: bool,
) -> (Vec<ExampleRow>, HashSet<String>) {
    let mut by_id: Option<HashMap<&str, &DataItem>> = None;
    let mut wrong: Vec<WrongAnswerRecord> = Vec::new();

    for ans in judged {
        if ans.judged.correct {
            continue;
        }
        let pred_row = &predictions.rows[ans.row];
        let item = items
            .get(ans.row)
            .filter(|it| it.id == pred_row.id)
            .or_else(|| {
                let map = by_id
                    .get_or_insert_with(|| items.iter().map(|it| (it.id.as_str(), it)).collect());
                map.get(pred_row.id.as_str()).copied()
            });
        let text = item.map(display_item_text).unwrap_or_default();

        let labels = judges
            .get(ans.question_id)
            .map(|j| j.labels())
            .unwrap_or(&[]);
        let single_pair = !ans.judged.multi_label
            && ans.judged.gold.len() == 1
            && ans.judged.predicted.len() == 1;
        let truth_label = format_label_set(&ans.judged.gold, labels);
        let pred_label = format_label_set(&ans.judged.predicted, labels);
        let pair_anchor =
            single_pair.then(|| anchor_id("err", &[ans.question_id, &truth_label, &pred_label]));

        wrong.push(WrongAnswerRecord {
            question_id: ans.question_id.to_string(),
            item_id: pred_row.id.clone(),
            text,
            truth_label,
            pred_label,
            confidence: ans.judged.confidence,
            pair_anchor,
        });
    }

    // Most confident mistakes first, with deterministic tie-breaking.
    wrong.sort_by(|a, b| {
        b.confidence
            .total_cmp(&a.confidence)
            .then_with(|| a.question_id.cmp(&b.question_id))
            .then_with(|| a.item_id.cmp(&b.item_id))
    });
    wrong.truncate(MAX_WRONG_EXAMPLES);

    // Avoid squeezing long question names (> 24 chars) or single-question names into the narrow
    // left column: place concise `item <id>` in the left column instead.
    let use_item_in_left =
        single_question || wrong.iter().any(|w| w.question_id.chars().count() > 24);

    let mut assigned = HashSet::new();
    let rows = wrong
        .into_iter()
        .map(|w| {
            let id = w
                .pair_anchor
                .filter(|anchor| assigned.insert(anchor.clone()));
            let pred_with_conf = format!("{} ({})", w.pred_label, nbsp_pct(w.confidence));
            let (left_label, meta_segments) = if use_item_in_left {
                let mut meta = Vec::new();
                if !single_question {
                    meta.push(("question: ".to_string(), Some(w.question_id)));
                }
                meta.push(("right: ".to_string(), Some(w.truth_label)));
                meta.push(("predicted: ".to_string(), Some(pred_with_conf)));
                (format!("item {}", w.item_id), meta)
            } else {
                (
                    w.question_id,
                    vec![
                        ("right: ".to_string(), Some(w.truth_label)),
                        ("predicted: ".to_string(), Some(pred_with_conf)),
                        ("item ".to_string(), Some(w.item_id)),
                    ],
                )
            };
            ExampleRow {
                id,
                question: left_label,
                badge: None,
                data_kind: None,
                text: w.text,
                meta_segments,
            }
        })
        .collect();
    (rows, assigned)
}

/// Strips raw adapter/provenance suffixes (`+ft:...`, `@v2:...`) and org prefixes for the quiet
/// page kicker while keeping the full identifier in `Settings and fingerprints`.
fn short_model_name(model: &str) -> String {
    if let Some(rest) = model.strip_prefix("mock:") {
        return format!("mock:{}", short_model_name(rest));
    }
    if let Some((base, _)) = model.split_once("+ft:") {
        let base = base.split_once('@').map_or(base, |(b, _)| b);
        let short = base.rsplit('/').next().unwrap_or(base);
        format!("{short} (fine-tuned)")
    } else if let Some((base, _)) = model.split_once('@') {
        base.rsplit('/').next().unwrap_or(base).to_string()
    } else if let Some(short) = model.strip_prefix("convaiinnovations/") {
        short.to_string()
    } else {
        model.to_string()
    }
}

fn majority_baseline(q: &QuestionReport) -> Option<f64> {
    if q.metrics.sample_count == 0 {
        return None;
    }
    let max_support = q.labels.iter().map(|l| l.support).max()?;
    if max_support == 0 {
        return None;
    }
    Some(max_support as f64 / q.metrics.sample_count as f64)
}

fn overall_majority_baseline(report: &EvalReport) -> Option<f64> {
    let mut num = 0usize;
    let mut den = 0usize;
    for q in report.questions.values() {
        if let Some(max_s) = q.labels.iter().map(|l| l.support).max()
            && q.metrics.sample_count > 0
            && max_s > 0
        {
            num += max_s;
            den += q.metrics.sample_count;
        }
    }
    (den > 0).then_some(num as f64 / den as f64)
}

fn format_ci(m: &Metrics) -> (Option<[f64; 2]>, String) {
    let ci = m.accuracy_ci95.or(m.accuracy_wilson95);
    let text = ci.map_or_else(
        || html::DASH.to_string(),
        |[lo, hi]| fmt_pct_interval(lo, hi),
    );
    (ci, text)
}

fn build_lead_section(report: &EvalReport) -> String {
    let mut out = String::new();
    let has_majority = overall_majority_baseline(report).is_some();
    let mut legend = Vec::new();
    if has_majority {
        legend.push(TrackLegendItem::new(
            LegendKind::BaseTick,
            "always the most common label",
        ));
    }
    legend.push(TrackLegendItem::new(
        LegendKind::NewDotInterval,
        "model accuracy and 95\u{00A0}% interval",
    ));
    out.push_str(&track_legend(&legend));

    let mut rows = Vec::new();
    let single_question = report.questions.len() == 1;
    if !single_question {
        let overall_base = overall_majority_baseline(report);
        let (overall_ci, overall_ci_str) = format_ci(&report.overall);
        rows.push(TrackRow {
            label: "All answers".to_string(),
            value: report.overall.accuracy,
            interval: overall_ci,
            base: overall_base,
            is_summary: true,
            selected: true,
            value_text: fmt_pct_opt(report.overall.accuracy),
            extra_cells: vec![TrackCell::num(overall_ci_str.clone(), "ci-cell")],
            aria_label: format!(
                "All answers: {} accuracy, 95 percent interval {}, most common label baseline {}.",
                fmt_pct_opt(report.overall.accuracy),
                overall_ci_str,
                fmt_pct_opt(overall_base)
            ),
        });
    }

    let mut questions: Vec<(&String, &QuestionReport)> = report.questions.iter().collect();
    questions.sort_by(|a, b| {
        b.1.metrics
            .accuracy
            .unwrap_or(-1.0)
            .total_cmp(&a.1.metrics.accuracy.unwrap_or(-1.0))
            .then_with(|| a.0.cmp(b.0))
    });
    for (qid, q) in questions {
        let base = majority_baseline(q);
        let (ci, ci_str) = format_ci(&q.metrics);
        rows.push(TrackRow {
            label: qid.clone(),
            value: q.metrics.accuracy,
            interval: ci,
            base,
            is_summary: single_question,
            selected: true,
            value_text: fmt_pct_opt(q.metrics.accuracy),
            extra_cells: vec![TrackCell::num(ci_str.clone(), "ci-cell")],
            aria_label: format!(
                "{qid}: {} accuracy, 95 percent interval {}, most common label baseline {}.",
                fmt_pct_opt(q.metrics.accuracy),
                ci_str,
                fmt_pct_opt(base)
            ),
        });
    }

    let base_style = if has_majority {
        TrackBaseStyle::Tick
    } else {
        TrackBaseStyle::None
    };
    out.push_str(&track_table(
        "Question",
        TrackScale::Percent,
        base_style,
        Some("Accuracy"),
        &[("95\u{00A0}% interval", true)],
        &rows,
    ));

    let m = &report.overall;
    let strip_items = vec![
        MetricItem::new("Macro-F1", fmt_score_opt(m.macro_f1)),
        MetricItem::new("ECE", fmt_score_opt(m.ece)),
        MetricItem::new("NLL", fmt_score_opt(m.nll)),
        MetricItem::new("Brier", fmt_score_opt(m.brier_score)),
        MetricItem::new("AURC", fmt_score_opt(m.aurc)),
    ];
    out.push_str(&metric_strip(&strip_items));
    out
}

fn all_off_diagonal_cells_have_targets(
    qid: &str,
    labels: &[String],
    counts: &[Vec<usize>],
    assigned_anchors: &HashSet<String>,
) -> bool {
    let mut has_off_diag = false;
    for (r, truth) in labels.iter().enumerate() {
        for (c, pred) in labels.iter().enumerate() {
            if r != c
                && counts
                    .get(r)
                    .and_then(|row| row.get(c))
                    .copied()
                    .unwrap_or(0)
                    > 0
            {
                has_off_diag = true;
                if !assigned_anchors.contains(&anchor_id("err", &[qid, truth, pred])) {
                    return false;
                }
            }
        }
    }
    has_off_diag
}

fn matrix_has_off_diagonal_errors(counts: &[Vec<usize>]) -> bool {
    counts.iter().enumerate().any(|(r, row)| {
        row.iter()
            .enumerate()
            .any(|(c, &count)| r != c && count > 0)
    })
}

fn build_mixups_section(
    report: &EvalReport,
    include_examples: bool,
    assigned_anchors: &HashSet<String>,
) -> String {
    let mut matrices = Vec::new();
    let mut high_card = String::new();

    for (qid, q) in &report.questions {
        if q.metrics.sample_count == 0 {
            continue;
        }
        if let Some(counts) = &q.confusion
            && q.labels.len() <= MAX_MATRIX_LABELS
            && counts.len() == q.labels.len()
        {
            let labels: Vec<String> = q.labels.iter().map(|l| l.label.clone()).collect();
            let link_question = if include_examples
                && all_off_diagonal_cells_have_targets(qid, &labels, counts, assigned_anchors)
            {
                Some(qid.clone())
            } else {
                None
            };
            matrices.push(ConfusionMatrix {
                title: qid.clone(),
                labels,
                counts: counts.clone(),
                link_question,
            });
        } else if q.labels.len() > MAX_MATRIX_LABELS {
            let _ = writeln!(high_card, "<h3>{}</h3>", ident(qid));
            let _ = writeln!(
                high_card,
                "<p class=\"note\">{} labels: showing the top mix-up pairs and lowest-F1 labels instead of an N×N matrix.</p>",
                fmt_count(q.labels.len() as u64)
            );
            if !q.confused_pairs.is_empty() {
                let pairs: Vec<MixupPair> = q
                    .confused_pairs
                    .iter()
                    .take(10)
                    .map(|p| {
                        let support = q
                            .labels
                            .iter()
                            .find(|l| l.label == p.truth)
                            .map_or(0, |l| l.support);
                        let href_id = if include_examples {
                            let id = anchor_id("err", &[qid, &p.truth, &p.predicted]);
                            assigned_anchors.contains(&id).then_some(id)
                        } else {
                            None
                        };
                        MixupPair {
                            truth: p.truth.clone(),
                            predicted: p.predicted.clone(),
                            count: p.count,
                            share_of_truth: if support > 0 {
                                p.count as f64 / support as f64
                            } else {
                                0.0
                            },
                            href_id,
                        }
                    })
                    .collect();
                high_card.push_str(&top_mixup_pairs(
                    &pairs,
                    &format!("Top mix-up pairs for {qid}"),
                ));
            }
            let mut hardest: Vec<_> = q.labels.iter().filter(|l| l.support > 0).collect();
            hardest.sort_by(|a, b| {
                a.f1.unwrap_or(1.0)
                    .total_cmp(&b.f1.unwrap_or(1.0))
                    .then_with(|| a.label.cmp(&b.label))
            });
            hardest.truncate(5);
            if !hardest.is_empty() {
                high_card.push_str("<h3>Hardest labels (lowest F1)</h3>\n");
                let track_rows: Vec<TrackRow> = hardest
                    .iter()
                    .map(|l| {
                        let f1_str = fmt_score_opt(l.f1);
                        let sup_word = if l.support == 1 { "item" } else { "items" };
                        let sup_str = format!("{} {sup_word}", fmt_count(l.support as u64));
                        TrackRow {
                            label: l.label.clone(),
                            value: l.f1,
                            interval: None,
                            base: None,
                            is_summary: false,
                            selected: true,
                            value_text: f1_str.clone(),
                            extra_cells: vec![TrackCell::num(sup_str, "support-cell")],
                            aria_label: format!(
                                "{}: F1 {f1_str} across {} {sup_word}.",
                                l.label, l.support
                            ),
                        }
                    })
                    .collect();
                high_card.push_str(&track_table(
                    "Label",
                    TrackScale::Unit,
                    TrackBaseStyle::None,
                    Some("F1"),
                    &[("Support", true)],
                    &track_rows,
                ));
            }
        }
    }

    if matrices.is_empty() && high_card.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    if !matrices.is_empty() {
        let matrices_linked = matrices.iter().any(|m| m.link_question.is_some());
        let matrices_have_errors = matrices
            .iter()
            .any(|m| matrix_has_off_diagonal_errors(&m.counts));
        if matrices_linked {
            out.push_str(
                "<p class=\"note\">Rows are right labels, columns are predicted. Select a count to jump.</p>\n",
            );
        } else if !include_examples && matrices_have_errors {
            out.push_str(
                "<p class=\"note\">Rows are right labels, columns are predicted. Add <code>--html-examples</code> to link.</p>\n",
            );
        } else {
            out.push_str("<p class=\"note\">Rows are right labels, columns are predicted.</p>\n");
        }
        out.push_str("<div class=\"mixups-grid\">\n");
        for m in &matrices {
            out.push_str(&confusion_matrix(m));
        }
        out.push_str("</div>\n");
    }
    out.push_str(&high_card);
    out
}

fn build_calibration_section(report: &EvalReport) -> String {
    let mut figs = Vec::new();
    let has_rel = report.reliability.iter().any(|b| b.count > 0);
    if has_rel {
        let bins: Vec<ReliabilityBinPoint> = report
            .reliability
            .iter()
            .map(|b: &ReliabilityBin| ReliabilityBinPoint {
                low: b.low,
                high: b.high,
                count: b.count,
                mean_confidence: b.mean_confidence,
                accuracy: b.accuracy,
            })
            .collect();
        let top_note = report
            .reliability
            .iter()
            .filter(|b| b.count > 0 && b.low.is_finite() && b.high.is_finite())
            .max_by_key(|b| b.count)
            .map(|b| {
                format!(
                    "Dots on the dashed line are well calibrated; grey bars show answers per bin ({} in {:.0}–{:.0}\u{00A0}%).",
                    fmt_count(b.count as u64),
                    b.low.clamp(0.0, 1.0) * 100.0,
                    b.high.clamp(0.0, 1.0) * 100.0
                )
            })
            .unwrap_or_else(|| {
                "Dots on the dashed line are well calibrated; grey bars show answers per bin."
                    .to_string()
            });
        figs.push(figure(
            &reliability_chart(&bins),
            "Confidence against truth.",
            &top_note,
        ));
    }
    if !report.risk_coverage.is_empty() {
        let pts: Vec<CoveragePoint> = report
            .risk_coverage
            .iter()
            .map(|l: &CoverageLevel| CoveragePoint {
                coverage: l.coverage,
                accuracy: l.accuracy,
                lower_bound: None,
                min_probability: Some(l.min_probability),
                count: l.count,
                chosen: false,
            })
            .collect();
        let aria = build_coverage_aria(&report.risk_coverage);
        let caption_rest = report
            .risk_coverage
            .iter()
            .find(|l| (l.coverage - 0.8).abs() < 0.06)
            .or_else(|| report.risk_coverage.first())
            .map(|l| {
                format!(
                    "Keeping the {} most confident answers gives {} accuracy (confidence at least {}).",
                    nbsp_pct(l.coverage),
                    nbsp_pct(l.accuracy),
                    nbsp_pct(l.min_probability)
                )
            })
            .unwrap_or_default();
        figs.push(figure(
            &selective_accuracy_chart(&pts, None, 0.0, &aria),
            "Accuracy when answering alone.",
            &caption_rest,
        ));
    }
    if figs.is_empty() {
        return String::new();
    }
    if figs.len() == 2 {
        format!("<div class=\"charts-2\">\n{}{}</div>\n", figs[0], figs[1])
    } else {
        figs.concat()
    }
}

fn build_coverage_aria(levels: &[CoverageLevel]) -> String {
    let mut parts = Vec::new();
    for l in levels {
        parts.push(format!(
            "{} at {} kept",
            fmt_pct(l.accuracy),
            fmt_pct(l.coverage)
        ));
    }
    format!(
        "Accuracy of kept answers against share answered alone: {}.",
        parts.join(", ")
    )
}

fn build_all_numbers_details(report: &EvalReport, judged: &[JudgedAnswer<'_>]) -> String {
    let mut out = String::new();

    // Per-question full metrics table
    if report.overall.sample_count > 0 || !report.questions.is_empty() {
        let has_mae = report.overall.score_mae.is_some()
            || report
                .questions
                .values()
                .any(|q| q.metrics.score_mae.is_some());
        let mut cols = vec![
            TableCol::text("Question"),
            TableCol::num("Judged"),
            TableCol::num("Accuracy"),
            TableCol::num("Wilson 95 %"),
            TableCol::num("Macro-F1"),
            TableCol::num("NLL"),
            TableCol::num("Brier"),
            TableCol::num("ECE"),
            TableCol::num("AURC"),
        ];
        if has_mae {
            cols.push(TableCol::num("Score MAE"));
        }
        let make_row = |name: &str, m: &Metrics, summary: bool| {
            let mut cells = vec![
                name.to_string(),
                fmt_count(m.sample_count as u64),
                fmt_pct_opt(m.accuracy),
                m.accuracy_wilson95.map_or_else(
                    || html::DASH.to_string(),
                    |[lo, hi]| fmt_pct_interval(lo, hi),
                ),
                fmt_score_opt(m.macro_f1),
                fmt_score_opt(m.nll),
                fmt_score_opt(m.brier_score),
                fmt_score_opt(m.ece),
                fmt_score_opt(m.aurc),
            ];
            if has_mae {
                cells.push(fmt_score_opt(m.score_mae));
            }
            let r = TableRow::new(cells);
            if summary { r.summary() } else { r }
        };
        let single_question = report.questions.len() == 1;
        let mut rows = Vec::new();
        if !single_question {
            rows.push(make_row("all", &report.overall, true));
        }
        for (qid, q) in &report.questions {
            rows.push(make_row(qid, &q.metrics, single_question));
        }
        out.push_str("<h3>Per-question metrics</h3>\n");
        out.push_str(&data_table(
            "Full per-question metrics",
            &cols,
            &rows,
            false,
        ));
    }

    // Per-label precision, recall, F1
    let single_question = report.questions.len() == 1;
    let mut label_rows = Vec::new();
    for (qid, q) in &report.questions {
        for l in &q.labels {
            let label_cell = if single_question {
                l.label.clone()
            } else {
                format!("{qid} · {}", l.label)
            };
            label_rows.push(TableRow::new(vec![
                label_cell,
                fmt_count(l.support as u64),
                fmt_pct_opt(l.precision),
                fmt_pct_opt(l.recall),
                fmt_score_opt(l.f1),
            ]));
        }
    }
    if !label_rows.is_empty() {
        out.push_str("<h3>Per-label precision, recall, and F1</h3>\n");
        let label_head = if single_question {
            "Label"
        } else {
            "Question · label"
        };
        let cols = [
            TableCol::text(label_head),
            TableCol::num("Support"),
            TableCol::num("Precision"),
            TableCol::num("Recall"),
            TableCol::num("F1"),
        ];
        out.push_str(&data_table("Per-label metrics", &cols, &label_rows, false));
    }

    // Slices table when slice_by is enabled
    if !report.slices.is_empty() {
        out.push_str("<h3>Slices</h3>\n");
        let cols = [
            TableCol::text("Slice"),
            TableCol::num("Judged"),
            TableCol::num("Accuracy"),
            TableCol::num("Macro-F1"),
            TableCol::num("NLL"),
            TableCol::num("ECE"),
        ];
        let rows: Vec<TableRow> = report
            .slices
            .iter()
            .map(|s| {
                TableRow::new(vec![
                    s.slice.clone(),
                    fmt_count(s.metrics.sample_count as u64),
                    fmt_pct_opt(s.metrics.accuracy),
                    fmt_score_opt(s.metrics.macro_f1),
                    fmt_score_opt(s.metrics.nll),
                    fmt_score_opt(s.metrics.ece),
                ])
            })
            .collect();
        out.push_str(&data_table("Slice metrics", &cols, &rows, false));
    }

    // Binary noul thresholds + ROC / Precision-Recall charts
    for (qid, q) in &report.questions {
        let Some(thresholds) = &q.thresholds else {
            continue;
        };
        let curve = Curve::new(judged.iter().filter(|a| a.question_id == qid))
            .filter(Curve::has_both_classes);
        let Some(curve) = curve else {
            continue;
        };
        let _ = writeln!(out, "<h3>Binary thresholds ({})</h3>", ident(qid));
        out.push_str(&threshold_charts(&curve, &q.metrics));
        out.push_str(&threshold_table(qid, thresholds));
    }

    // Latency & escalation footer note
    if let (Some(mean), Some(l)) = (report.avg_latency_ms, &report.latency) {
        let esc = report
            .act_escalate_rate
            .map(|r| format!(", escalated answers {}", nbsp_pct(r)))
            .unwrap_or_default();
        let _ = writeln!(
            out,
            "<p class=\"note\">Latency per item: p50 {}, p90 {}, p95 {}, p99 {} (mean {}{esc}).</p>",
            escape(&nbsp_ms(l.p50_ms)),
            escape(&nbsp_ms(l.p90_ms)),
            escape(&nbsp_ms(l.p95_ms)),
            escape(&nbsp_ms(l.p99_ms)),
            escape(&nbsp_ms(mean))
        );
    }

    out
}

fn threshold_charts(curve: &Curve, metrics: &Metrics) -> String {
    let (negatives, positives) = (curve.negatives as f64, curve.positives as f64);
    let mut roc_pts = vec![(0.0, 0.0)];
    let mut pr_pts = Vec::new();
    for ([_, right_before], [wrong, right]) in curve.steps() {
        roc_pts.push((wrong / negatives, right / positives));
        let precision = right / (wrong + right);
        pr_pts.push((right_before / positives, precision));
        pr_pts.push((right / positives, precision));
    }
    let share = positives / (negatives + positives);

    let roc_svg = line_chart(&LineChart {
        x_title: "False positive rate".to_string(),
        y_title: "True positive rate".to_string(),
        x_unit: ChartUnit::Percent,
        y_unit: ChartUnit::Percent,
        x_bounds: Some((0.0, 1.0)),
        y_bounds: Some((0.0, 1.0)),
        series: vec![
            LineSeries {
                name: "Chance".to_string(),
                points: vec![(0.0, 0.0), (1.0, 1.0)],
                highlight: false,
                dashed: true,
                show_dots: false,
            },
            LineSeries {
                name: "ROC".to_string(),
                points: roc_pts,
                highlight: true,
                dashed: false,
                show_dots: false,
            },
        ],
        aria_label: format!(
            "ROC curve with area {}, comparing true positive rate against false positive rate.",
            fmt_score_opt(metrics.roc_auc)
        ),
        ..LineChart::default()
    })
    .unwrap_or_default();

    let pr_svg = line_chart(&LineChart {
        x_title: "Recall".to_string(),
        y_title: "Precision".to_string(),
        x_unit: ChartUnit::Percent,
        y_unit: ChartUnit::Percent,
        x_bounds: Some((0.0, 1.0)),
        y_bounds: Some((0.0, 1.0)),
        series: vec![
            LineSeries {
                name: "Base rate".to_string(),
                points: vec![(0.0, share), (1.0, share)],
                highlight: false,
                dashed: true,
                show_dots: false,
            },
            LineSeries {
                name: "PR".to_string(),
                points: pr_pts,
                highlight: true,
                dashed: false,
                show_dots: false,
            },
        ],
        aria_label: format!(
            "Precision-recall curve with area {} against positive base rate {}.",
            fmt_score_opt(metrics.pr_auc),
            fmt_pct(share)
        ),
        ..LineChart::default()
    })
    .unwrap_or_default();

    let roc_cap = "The dashed line is chance.";
    let pr_cap = format!(
        "The dashed line is the share of true answers ({}).",
        nbsp_pct(share)
    );
    format!(
        "<div class=\"charts-2\">\n{}{}</div>\n",
        figure(
            &roc_svg,
            &format!("ROC curve, area {}.", fmt_score_opt(metrics.roc_auc)),
            roc_cap
        ),
        figure(
            &pr_svg,
            &format!(
                "Precision-recall curve, area {}.",
                fmt_score_opt(metrics.pr_auc)
            ),
            &pr_cap
        )
    )
}

fn threshold_table(qid: &str, t: &Thresholds) -> String {
    let row = |name: &str, p: &OperatingPoint| {
        TableRow::new(vec![
            name.to_string(),
            fmt_score(p.threshold),
            fmt_pct_opt(p.precision),
            fmt_pct_opt(p.recall),
            fmt_score_opt(p.f1),
            fmt_score(p.cost),
        ])
    };
    let mut rows = vec![row("used by the model", &t.at_half)];
    if let Some(best) = &t.best_f1 {
        rows.push(row("best F1", best));
    }
    rows.push(row("lowest cost", &t.lowest_cost));
    let cols = [
        TableCol::text("Threshold"),
        TableCol::num("True from"),
        TableCol::num("Precision"),
        TableCol::num("Recall"),
        TableCol::num("F1"),
        TableCol::num("Mean cost"),
    ];
    let tbl = data_table(&format!("Thresholds of {qid}"), &cols, &rows, false);
    let note = format!(
        "<p class=\"note\">A wrong true costs {}, and a missed true costs {}.</p>\n",
        escape(&fmt_score(t.false_positive_cost)),
        escape(&fmt_score(t.false_negative_cost))
    );
    format!("{tbl}{note}")
}

fn build_fingerprints_details(report: &EvalReport) -> String {
    let mut rows = vec![
        ("Model".to_string(), report.model.clone(), true),
        (
            "Model fingerprint".to_string(),
            report.model_fingerprint.clone(),
            true,
        ),
        (
            "Schema SHA-256".to_string(),
            report.schema_sha256.clone(),
            true,
        ),
    ];
    if let Some(sha) = &report.data_sha256 {
        rows.push(("Data file SHA-256".to_string(), sha.clone(), true));
    }
    rows.push((
        "Items SHA-256".to_string(),
        report.items_sha256.clone(),
        true,
    ));
    let grp_word = if report.clusters == 1 {
        "independent group"
    } else {
        "independent groups"
    };
    rows.push((
        "Bootstrap".to_string(),
        format!(
            "{} resamples over {} {grp_word}, seed {}",
            fmt_count(report.bootstrap_samples as u64),
            fmt_count(report.clusters as u64),
            report.bootstrap_seed
        ),
        false,
    ));
    kv_table(&rows)
}
