//! Standalone offline HTML report page for `lemmata compare --paired` and `lemmata compare`
//! (Model Arena), built exclusively on [`crate::ui::html`].
//!
//! Zero custom CSS, zero JavaScript, zero external URLs, strict [`crate::ui::html::CSP_STATIC`],
//! pure-CSS `:has()` radio filtering for changed answers, RTL `dir="auto"` / `<bdi>` isolation,
//! and every untrusted model, label, question, path, and user text routed through
//! [`crate::ui::html::escape`] / [`crate::ui::html::ident`] / [`crate::ui::html::prose`].

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use crate::engine::ConsensusEngine;
use crate::engine::experiment::{ModelArenaEntry, ModelArenaReport};
use crate::engine::metrics::{format_utc_iso8601, label_warning};
use crate::engine::paired_eval::{
    CalibrationMode, ChangedAnswer, ExperimentVerdict, FlipKind, LabelDeltaRow,
    MAX_HTML_CHANGED_ANSWERS, MetricDeltaCi, PairedComparisonSummary, PairedExperimentReport,
    PairedLatencyStats, SelectiveRiskSummary,
};
use crate::ui::html::{
    ChartUnit, DASH, ExampleRow, FilterOption, LegendKind, LineChart, LineSeries, Page, TableCol,
    TableRow, Tone, TrackBaseStyle, TrackCell, TrackLegendItem, TrackRow, TrackScale, anchor_id,
    data_table, escape, example_list, examples_included_note, examples_omitted_note_nowrap, figure,
    filter_bar, fmt_cost_per_1k, fmt_count, fmt_ms, fmt_p_value, fmt_pct, fmt_pct_opt,
    fmt_pts_delta, fmt_pts_interval, fmt_ratio_of_100, fmt_score, fmt_score_delta,
    fmt_score_interval, fmt_score_opt, ident, kv_table, line_chart, metric_glossary, prose,
    track_legend, track_table,
};

/// Soft ceiling below the 2 MB hard cap so worst-case HTML-entity expansion stays safely under 2 MB.
const MAX_PAGE_BYTES: usize = 1_850_000;

/// Rendering context for [`render_paired_html`] and [`render_paired_reports_html`].
#[derive(Debug, Clone, Default)]
pub struct CompareHtmlOptions {
    /// Embed changed-answer user row texts (`--html-examples`). Off by default for privacy.
    pub include_examples: bool,
    /// Display path of the test split (e.g. `splits/test.jsonl`).
    pub test_path: Option<PathBuf>,
    /// Display path of the calibration split (e.g. `splits/cal.jsonl`).
    pub cal_path: Option<PathBuf>,
    /// Number of items in the calibration split, when calibrated.
    pub cal_items: Option<usize>,
    /// Display path of the schema file.
    pub schema_path: Option<PathBuf>,
    /// Base CLI argument as passed or inferred (for `Next:` and rerun commands).
    pub base_arg: Option<String>,
    /// Candidate CLI argument(s) as passed (for `Next:` and rerun commands).
    pub candidate_args: Vec<String>,
    /// Pre-resolved serving/eval CLI flags per candidate (e.g. `-c multilingual --adapter dir` or `--ensemble ens.json`).
    pub candidate_serve_flags: Vec<String>,
    /// `--split-dir` argument if passed.
    pub split_dir: Option<PathBuf>,
    /// Paired experiment settings recorded in `Settings and fingerprints`.
    pub calibration_mode: Option<CalibrationMode>,
    pub bootstrap_samples: Option<usize>,
    pub permutations: Option<usize>,
    pub alpha: Option<f64>,
    pub seed: Option<u64>,
    pub target_accuracy: Option<f64>,
    pub system2_cost: Option<f64>,
    /// Target HTML file path (for exact `--html-examples` rerun hints).
    pub html_out_path: Option<PathBuf>,
    /// Exact CLI invocation recorded in `Settings and fingerprints`.
    pub command_line: Option<String>,
}

/// Rendering context for [`render_arena_html`].
#[derive(Debug, Clone, Default)]
pub struct ArenaHtmlOptions {
    /// Display path or name of the evaluated dataset.
    pub source_label: Option<String>,
    /// Explicit `--file` dataset path when passed (omitted when scoring `--data-dir`).
    pub file_path: Option<PathBuf>,
    /// Explicit `--data-dir` path when `--file` was not passed.
    pub data_dir: Option<PathBuf>,
    /// Original `--checkpoints` CLI argument (for exact `--html-examples` rerun commands).
    pub checkpoints_arg: Option<String>,
    /// Display path of the schema file.
    pub schema_path: Option<PathBuf>,
    /// Whether `--html-examples` was enabled.
    pub include_examples: bool,
    /// Target HTML file path.
    pub html_out_path: Option<PathBuf>,
}

/// Renders one or more paired comparison reports as a single standalone offline HTML page.
pub fn render_paired_reports_html(
    reports: &[PairedExperimentReport],
    opts: &CompareHtmlOptions,
) -> String {
    match reports {
        [] => Page::new(
            "Compare | lemmata",
            "compare --paired",
            "",
            "No paired comparison results to display.",
        )
        .render(),
        [single] => render_paired_html(single, opts),
        many => render_multi_candidate_html(many, opts),
    }
}

/// Renders a single `PairedExperimentReport` as a standalone offline HTML page matching the
/// approved `compare.html` design specification.
pub fn render_paired_html(report: &PairedExperimentReport, opts: &CompareHtmlOptions) -> String {
    let max_rows = report.primary.changed_answers.len();
    let html = render_paired_with_row_cap(report, opts, max_rows);
    if html.len() <= MAX_PAGE_BYTES || !opts.include_examples || max_rows == 0 {
        return html;
    }
    // Dynamically shrink embedded changed-answer rows if extreme entity expansion approaches 2 MB,
    // keeping the reported omission count exact.
    let mut cap = max_rows / 2;
    while cap > 0 {
        let shrunk = render_paired_with_row_cap(report, opts, cap);
        if shrunk.len() <= MAX_PAGE_BYTES {
            return shrunk;
        }
        cap /= 2;
    }
    render_paired_with_row_cap(report, opts, 0)
}

fn render_paired_with_row_cap(
    report: &PairedExperimentReport,
    opts: &CompareHtmlOptions,
    row_cap: usize,
) -> String {
    let p = &report.primary;
    let base_short = short_model_name(&report.base_label);
    let cand_short = short_model_name(&report.candidate_label);
    let kicker_left = pair_display_name(&report.base_label, &report.candidate_label);
    let kicker_right = build_kicker_right(report, opts);
    let title = format!("Compare: {cand_short} vs {base_short} | lemmata");

    let (tone, verdict_word, headline) = build_headline(report, opts);
    let mut page = Page::new(title, kicker_left, kicker_right, headline)
        .verdict(tone, verdict_word)
        .nowrap_next_flags(true);

    if report.provenance.leakage_overridden {
        page = page.hint(
            "! Train/test leakage was overridden with --allow-leakage; results are not valid for promotion.",
        );
    }

    let lead_note = build_lead_note(report, opts);
    if !lead_note.is_empty() {
        page = page.lead_note(lead_note);
    }

    // Section 1: Main accuracy comparison track table + flip counts + grouped warnings (above fold)
    let lead_html = build_accuracy_section(report, opts);
    page = page.section_sr_heading("accuracy", "Accuracy comparison by question", lead_html);

    // Section 2: Quality & probability metrics (Macro-F1, NLL, Brier, ECE, AURC, Score MAE, p)
    let quality_html = build_quality_metrics_section(report);
    if !quality_html.is_empty() {
        page = page.section("metrics", "Other quality metrics", quality_html);
    }

    // Section 3: Base (grey) vs New (blue) calibration & selective accuracy charts
    if let Some((chart_heading, charts_html)) = build_calibration_charts_section(p) {
        page = page.section("calibration", chart_heading, charts_html);
    }

    // Section 4: Changed answers with pure-CSS `:has()` radio filter (`Broken` / `Fixed` / `All`)
    let changes_html = build_changes_section(report, opts, "Changed answers", "chg", row_cap);
    page = page.raw_section(changes_html);

    // Folded `<details>`: All numbers + Settings and fingerprints
    let all_numbers = build_all_numbers_details(report, opts);
    if !all_numbers.is_empty() {
        page = page.details("All numbers", all_numbers);
    }
    let settings = build_settings_details(report, opts);
    if !settings.is_empty() {
        page = page.details("Settings and fingerprints", settings);
    }

    // `Next:` footer with real paths
    for cmd in build_next_commands(report, opts) {
        page = page.next_cmd(cmd);
    }

    page.render()
}

fn render_multi_candidate_html(
    reports: &[PairedExperimentReport],
    opts: &CompareHtmlOptions,
) -> String {
    let best_idx = best_candidate_index(reports);
    let max_rows = reports[best_idx].primary.changed_answers.len();
    let html = render_multi_candidate_with_row_cap(reports, opts, best_idx, max_rows);
    if html.len() <= MAX_PAGE_BYTES || !opts.include_examples || max_rows == 0 {
        return html;
    }
    let mut cap = max_rows / 2;
    while cap > 0 {
        let shrunk = render_multi_candidate_with_row_cap(reports, opts, best_idx, cap);
        if shrunk.len() <= MAX_PAGE_BYTES {
            return shrunk;
        }
        cap /= 2;
    }
    render_multi_candidate_with_row_cap(reports, opts, best_idx, 0)
}

fn render_multi_candidate_with_row_cap(
    reports: &[PairedExperimentReport],
    opts: &CompareHtmlOptions,
    best_idx: usize,
    row_cap: usize,
) -> String {
    let base_label = &reports[0].base_label;
    let base_short = short_model_name(base_label);
    let promoted_count = reports
        .iter()
        .filter(|r| {
            matches!(
                r.verdict,
                ExperimentVerdict::Promote | ExperimentVerdict::PromoteWithCalibration
            )
        })
        .count();
    let best = &reports[best_idx];
    let best_short = short_model_name(&best.candidate_label);

    let (tone, verdict_word, headline) = match best.verdict {
        ExperimentVerdict::Promote => (
            Tone::Good,
            "Promote.",
            format!(
                "{best_short} leads {k} candidates ({promoted_count} promoted). It answers {} {} right, up from {}.",
                fmt_ratio_of_100(best.primary.accuracy.candidate),
                split_question_noun(opts.test_path.as_deref()),
                ratio_100_num(best.primary.accuracy.base),
                k = reports.len()
            ),
        ),
        ExperimentVerdict::PromoteWithCalibration => (
            Tone::Warn,
            "Promote with calibration.",
            format!(
                "{best_short} leads {} candidates ({promoted_count} promoted with calibration) at {} {} right.",
                reports.len(),
                fmt_ratio_of_100(best.primary.accuracy.candidate),
                split_question_noun(opts.test_path.as_deref()),
            ),
        ),
        ExperimentVerdict::Inconclusive => (
            Tone::Warn,
            "Hold.",
            format!(
                "None of the {} candidates beat {base_short} significantly (best: {best_short} at {}).",
                reports.len(),
                nbsp_pct(best.primary.accuracy.candidate),
            ),
        ),
        ExperimentVerdict::Regressed => (
            Tone::Bad,
            "Regress.",
            format!(
                "All {} candidates regressed against {base_short}; keep the base model.",
                reports.len()
            ),
        ),
    };

    let kicker_left = format!("{} candidates vs {base_short}", reports.len());
    let kicker_right = build_kicker_right(best, opts);
    let title = format!(
        "Compare: {} candidates vs {base_short} | lemmata",
        reports.len()
    );
    let mut page = Page::new(title, kicker_left, kicker_right, headline)
        .verdict(tone, verdict_word)
        .nowrap_next_flags(true);

    if reports.iter().any(|r| r.provenance.leakage_overridden) {
        page = page.hint(
            "! Train/test leakage was overridden with --allow-leakage; results are not valid for promotion.",
        );
    }

    let base_context = build_lead_note_core(best, opts, false);
    let multi_note = format!(
        "{base_context} All {} candidates were evaluated on the same split with Holm-Bonferroni adjustment across candidates.",
        reports.len()
    );
    page = page.lead_note(multi_note);

    // Lead unified track table across all candidates (uses exact 4 compare columns so 390px grid stacks cleanly)
    let ci_lbl = ci_percent_label(best.confidence);
    let mut lead = String::new();
    lead.push_str(&track_legend(&[
        TrackLegendItem::new(LegendKind::BaseRing, "base model"),
        TrackLegendItem::new(
            LegendKind::NewDotInterval,
            format!("best candidate and {ci_lbl} interval"),
        ),
    ]));
    let mut rows = Vec::with_capacity(reports.len());
    for (idx, r) in reports.iter().enumerate() {
        let m = &r.primary.accuracy;
        let name = short_model_name(&r.candidate_label);
        let verdict_text = short_verdict_label(r.verdict);
        let row_label = format!("{name} ({verdict_text})");
        rows.push(TrackRow {
            label: row_label,
            value: finite_opt(m.candidate),
            interval: metric_track_interval(m),
            base: finite_opt(m.base),
            is_summary: idx == best_idx,
            selected: idx == best_idx,
            value_text: fmt_pct(m.candidate),
            extra_cells: vec![
                TrackCell::num(fmt_pct(m.base), "base-cell"),
                TrackCell::num(fmt_pct(m.candidate), "new-cell"),
                TrackCell::num(fmt_pts_delta(m.delta), "delta-cell"),
                TrackCell::num(fmt_pts_interval(m.ci_low, m.ci_high), "ci-cell"),
            ],
            aria_label: format!(
                "{name} ({verdict_text}): base {}, new {}, change {}, {ci_lbl} interval {}.",
                fmt_pct(m.base),
                fmt_pct(m.candidate),
                fmt_pts_delta(m.delta),
                fmt_pts_interval(m.ci_low, m.ci_high),
            ),
        });
    }
    let ci_col = format!("{ci_lbl} interval");
    lead.push_str(&track_table(
        "Candidate",
        TrackScale::Percent,
        TrackBaseStyle::Ring,
        None,
        &[
            ("Base", true),
            ("New", true),
            ("Change", true),
            (&ci_col, true),
        ],
        &rows,
    ));
    let mut seen_warnings = Vec::new();
    for r in reports {
        for w in group_warnings(r, opts) {
            if !seen_warnings.contains(&w) {
                let _ = writeln!(lead, "<p class=\"warn-line\">! {}</p>", prose(&w));
                seen_warnings.push(w);
            }
        }
    }
    page = page.section_sr_heading("candidates", "Accuracy by candidate", lead);

    // Detailed section for the leading candidate
    let quality = build_quality_metrics_section(best);
    if !quality.is_empty() {
        page = page.section(
            "lead-metrics",
            format!("Other quality metrics ({best_short})"),
            quality,
        );
    }
    if let Some((chart_heading, charts)) = build_calibration_charts_section(&best.primary) {
        page = page.section(
            "lead-calibration",
            format!("{chart_heading} ({best_short})"),
            charts,
        );
    }
    page = page.raw_section(build_changes_section(
        best,
        opts,
        &format!("Changed answers ({best_short})"),
        "chg",
        row_cap,
    ));

    // Folded per-candidate details
    let mut all_numbers = String::new();
    for (idx, r) in reports.iter().enumerate() {
        let name = short_model_name(&r.candidate_label);
        let _ = writeln!(
            all_numbers,
            "<h3>Candidate {}: {} ({})</h3>",
            idx + 1,
            ident(&name),
            escape(short_verdict_label(r.verdict))
        );
        all_numbers.push_str(&build_all_numbers_details(r, opts));
    }
    if !all_numbers.is_empty() {
        page = page.details("All numbers", all_numbers);
    }
    let mut settings = String::new();
    for (idx, r) in reports.iter().enumerate() {
        let name = short_model_name(&r.candidate_label);
        let _ = writeln!(settings, "<h3>Candidate {}: {}</h3>", idx + 1, ident(&name));
        settings.push_str(&build_settings_details(r, opts));
    }
    if !settings.is_empty() {
        page = page.details("Settings and fingerprints", settings);
    }

    let mut best_opts = opts.clone();
    if let Some(arg) = opts.candidate_args.get(best_idx) {
        best_opts.candidate_args = vec![arg.clone()];
    }
    if let Some(flags) = opts.candidate_serve_flags.get(best_idx) {
        best_opts.candidate_serve_flags = vec![flags.clone()];
    } else {
        best_opts.candidate_serve_flags.clear();
    }
    for cmd in build_next_commands(best, &best_opts) {
        page = page.next_cmd(cmd);
    }
    page.render()
}

/// Renders a non-paired `lemmata compare` Model Arena report as a standalone offline HTML page.
pub fn render_arena_html(report: &ModelArenaReport, opts: &ArenaHtmlOptions) -> String {
    let max_rows = report.top_disagreements.len().min(MAX_HTML_CHANGED_ANSWERS);
    let html = render_arena_with_row_cap(report, opts, max_rows);
    if html.len() <= MAX_PAGE_BYTES || !opts.include_examples || max_rows == 0 {
        return html;
    }
    let mut cap = max_rows / 2;
    while cap > 0 {
        let shrunk = render_arena_with_row_cap(report, opts, cap);
        if shrunk.len() <= MAX_PAGE_BYTES {
            return shrunk;
        }
        cap /= 2;
    }
    render_arena_with_row_cap(report, opts, 0)
}

fn render_arena_with_row_cap(
    report: &ModelArenaReport,
    opts: &ArenaHtmlOptions,
    disagreement_cap: usize,
) -> String {
    let n_models = report.models.len();
    let best_idx = report
        .models
        .iter()
        .enumerate()
        .filter_map(|(i, m)| m.accuracy.filter(|v| v.is_finite()).map(|a| (i, a)))
        .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(i, _)| i);
    let fastest_idx = report
        .models
        .iter()
        .enumerate()
        .filter(|(_, m)| m.avg_latency_ms.is_finite() && m.avg_latency_ms > 0.0)
        .min_by(|a, b| a.1.avg_latency_ms.total_cmp(&b.1.avg_latency_ms))
        .map(|(i, _)| i);

    let ref_short = short_model_name(&report.reference_model);
    let item_noun = plural(report.sample_count, "item", "items");
    let kicker_left = format!("Model arena ({})", plural(n_models, "model", "models"));
    let source_display = opts
        .file_path
        .as_deref()
        .map(display_rel_path)
        .or_else(|| {
            opts.source_label
                .as_deref()
                .filter(|s| !s.is_empty())
                .map(|s| display_rel_path(Path::new(s)))
        })
        .or_else(|| opts.data_dir.as_deref().map(display_rel_path));
    let date = format_iso_date(&format_utc_iso8601());
    let kicker_right = match (source_display.as_deref(), date.is_empty()) {
        (Some(src), false) => format!("compare · {src} ({item_noun}) · {date}"),
        (Some(src), true) => format!("compare · {src} ({item_noun})"),
        (None, false) => format!("compare · {item_noun} · {date}"),
        (None, true) => format!("compare · {item_noun}"),
    };

    let (title, headline) = if let Some(idx) = best_idx {
        let best = &report.models[idx];
        let best_short = short_model_name(&best.checkpoint);
        let acc = best.accuracy.unwrap_or(0.0);
        let vs_ref = if idx > 0
            && let Some(r_acc) = report
                .models
                .first()
                .and_then(|m| m.accuracy)
                .filter(|v| v.is_finite())
        {
            format!(" ({} for {ref_short})", ratio_100_num(r_acc))
        } else {
            String::new()
        };
        (
            format!("Compare: {best_short} leads arena | lemmata"),
            format!(
                "{best_short} leads at {} answers right{vs_ref}.",
                fmt_ratio_of_100(acc),
            ),
        )
    } else if let Some(idx) = fastest_idx {
        let fast = &report.models[idx];
        let fast_short = short_model_name(&fast.checkpoint);
        (
            format!("Compare: {} models | lemmata", n_models),
            format!(
                "Compared {} across {item_noun}; fastest is {fast_short}.",
                plural(n_models, "model", "models"),
            ),
        )
    } else {
        (
            "Compare: model arena | lemmata".to_string(),
            format!(
                "Compared {} across {item_noun}.",
                plural(n_models, "model", "models")
            ),
        )
    };

    let mut page = Page::new(title, kicker_left, kicker_right, headline).nowrap_next_flags(true);
    page = page.lead_note(format!(
        "Reference model: {ref_short}. McNemar p-values are Holm-adjusted across models against the reference."
    ));

    // Section 1: Unified accuracy track table
    let ref_acc = report
        .models
        .first()
        .and_then(|m| m.accuracy)
        .filter(|v| v.is_finite());
    let has_any_acc = report
        .models
        .iter()
        .any(|m| m.accuracy.is_some_and(f64::is_finite));
    if has_any_acc {
        let mut lead = String::new();
        let mut legend = Vec::new();
        if ref_acc.is_some() {
            legend.push(TrackLegendItem::new(
                LegendKind::BaseRing,
                "reference model",
            ));
        }
        legend.push(TrackLegendItem::new(LegendKind::NewDot, "top model"));
        lead.push_str(&track_legend(&legend));

        let mut order: Vec<usize> = (0..report.models.len()).collect();
        order.sort_by(|&a, &b| {
            let fa = report.models[a].accuracy.filter(|v| v.is_finite());
            let fb = report.models[b].accuracy.filter(|v| v.is_finite());
            match (fb, fa) {
                (Some(vb), Some(va)) => vb.total_cmp(&va).then_with(|| a.cmp(&b)),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => a.cmp(&b),
            }
        });

        let rows: Vec<TrackRow> = order
            .iter()
            .map(|&idx| {
                let m = &report.models[idx];
                let name = short_model_name(&m.checkpoint);
                let acc = m.accuracy.filter(|v| v.is_finite());
                let is_best = best_idx == Some(idx);
                // Render the reference model row with the legend's hollow grey ring (`base`)
                // instead of a solid grey dot (`value`) when it is not the top model.
                let (row_val, row_base) = if idx == 0 && !is_best {
                    (None, acc)
                } else {
                    (acc, (idx > 0).then_some(ref_acc).flatten())
                };
                TrackRow {
                    label: name.clone(),
                    value: row_val,
                    interval: None,
                    base: row_base,
                    is_summary: is_best,
                    selected: is_best,
                    value_text: fmt_pct_opt(acc),
                    extra_cells: Vec::new(),
                    aria_label: format!(
                        "{name}: accuracy {}, reference model accuracy {}, latency {}.",
                        fmt_pct_opt(acc),
                        fmt_pct_opt(ref_acc),
                        nbsp_ms(m.avg_latency_ms)
                    ),
                }
            })
            .collect();
        lead.push_str(&track_table(
            "Model",
            TrackScale::Percent,
            if ref_acc.is_some() {
                TrackBaseStyle::Ring
            } else {
                TrackBaseStyle::None
            },
            Some("Accuracy"),
            &[],
            &rows,
        ));
        page = page.section_sr_heading("arena-acc", "Accuracy by model", lead);
    }

    // Section 2: Quality, agreement & latency table (each number once, mobile-stackable)
    let cols = [
        TableCol::text("Model"),
        TableCol::num("vs Ref"),
        TableCol::num("ECE"),
        TableCol::num("Brier"),
        TableCol::num("Agree"),
        TableCol::num("Kappa"),
        TableCol::num("p (Holm)"),
        TableCol::num("Latency"),
    ];
    let rows: Vec<TableRow> = report
        .models
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let acc = m.accuracy.filter(|v| v.is_finite());
            let vs_ref = match (i == 0, acc, ref_acc) {
                (true, _, _) => "ref".to_string(),
                (false, Some(a), Some(r)) => fmt_pts_delta(a - r),
                _ => DASH.to_string(),
            };
            let p_str = match m.mcnemar_p_holm {
                Some(p) => fmt_p_value(p),
                None => DASH.to_string(),
            };
            let row = TableRow::new(vec![
                short_model_name(&m.checkpoint),
                vs_ref,
                fmt_score_opt(m.ece),
                fmt_score_opt(m.brier_score),
                fmt_pct_opt(m.agreement_with_ref),
                fmt_score_opt(m.cohens_kappa),
                p_str,
                nbsp_ms(m.avg_latency_ms),
            ])
            .with_description(&m.backbone);
            if best_idx == Some(i) {
                row.summary()
            } else {
                row
            }
        })
        .collect();
    let mut metrics_html = data_table("Model arena comparison metrics", &cols, &rows, true);
    metrics_html.push_str(
        "<p class=\"lead-note\">ECE: how far confidence is from truth (0 is perfect). \
         Brier: mean squared probability error (0 is perfect). \
         Kappa: agreement beyond chance with the reference (1 is identical). \
         p (Holm): chance of seeing a difference this large vs the reference by luck alone, \
         adjusted across models (lower is stronger evidence).</p>\n",
    );
    page = page.section(
        "arena-metrics",
        "Agreement, calibration, and speed",
        metrics_html,
    );

    // Optional Section 3: Slices
    if let Some(matrix) = &report.slice_matrix
        && !matrix.slices.is_empty()
        && !matrix.rows.is_empty()
    {
        let mut cols = vec![TableCol::text("Model")];
        for s in &matrix.slices {
            cols.push(TableCol::num(s));
        }
        cols.push(TableCol::num("Overall"));
        let rows: Vec<TableRow> = matrix
            .rows
            .iter()
            .map(|r| {
                let mut cells = vec![short_model_name(&r.checkpoint)];
                for s in &matrix.slices {
                    cells.push(fmt_pct_opt(r.slice_accuracies.get(s).copied()));
                }
                cells.push(fmt_pct_opt(r.overall_accuracy));
                TableRow::new(cells)
            })
            .collect();
        page = page.section(
            "arena-slices",
            "Accuracy by slice",
            data_table("Arena slice accuracies", &cols, &rows, true),
        );
    }

    // Section 4: Top model disagreements (capped <= 500 and < 2 MB)
    if !report.top_disagreements.is_empty() {
        let total_disagreements = report.top_disagreements.len();
        let body = if opts.include_examples {
            let shown = disagreement_cap.min(total_disagreements);
            let d_cols = [
                TableCol::text("Item : question"),
                TableCol::num("Spread"),
                TableCol::text("Predictions"),
            ];
            let d_rows: Vec<TableRow> = report
                .top_disagreements
                .iter()
                .take(shown)
                .map(|d| {
                    let preds = d
                        .predictions
                        .iter()
                        .map(|(k, v)| format!("{} = {}", short_model_name(k), display_label(v)))
                        .collect::<Vec<_>>()
                        .join(" · ");
                    TableRow::new(vec![
                        d.item_question.clone(),
                        fmt_score(d.confidence_spread),
                        preds,
                    ])
                })
                .collect();
            let mut html = examples_included_note(
                source_display.as_deref().unwrap_or("input items"),
                shown,
                total_disagreements,
                "disagreements",
            );
            if !d_rows.is_empty() {
                html.push_str(&data_table(
                    "Top model disagreements",
                    &d_cols,
                    &d_rows,
                    true,
                ));
            }
            html
        } else {
            let mut html = format!(
                "<p class=\"note\">Found {} top model {} across evaluated items.</p>\n",
                fmt_count(total_disagreements as u64),
                if total_disagreements == 1 {
                    "disagreement"
                } else {
                    "disagreements"
                }
            );
            let rerun = build_arena_rerun_with_examples_cmd(report, opts);
            html.push_str(&examples_omitted_note_nowrap(
                "item disagreements",
                rerun.as_deref(),
            ));
            html
        };
        page = page.section("disagreements", "Top model disagreements", body);
    }

    // Folded details: All numbers + Settings
    let full_cols = [
        TableCol::text("Model"),
        TableCol::text("Params"),
        TableCol::num("Cold load"),
        TableCol::num("Latency"),
        TableCol::num("McNemar χ²"),
        TableCol::num("p (raw)"),
        TableCol::num("p (Holm)"),
    ];
    let full_rows: Vec<TableRow> = report
        .models
        .iter()
        .map(|m: &ModelArenaEntry| {
            TableRow::new(vec![
                short_model_name(&m.checkpoint),
                m.params.clone(),
                nbsp_ms(m.cold_load_ms),
                nbsp_ms(m.avg_latency_ms),
                fmt_score(m.mcnemar_chi2),
                m.mcnemar_p.map_or_else(|| DASH.to_string(), fmt_p_value),
                m.mcnemar_p_holm
                    .map_or_else(|| DASH.to_string(), fmt_p_value),
            ])
        })
        .collect();
    page = page.details(
        "All numbers",
        data_table(
            "Full arena latency and McNemar statistics",
            &full_cols,
            &full_rows,
            false,
        ),
    );

    let mut kv = vec![
        (
            "Reference model".to_string(),
            report.reference_model.clone(),
            true,
        ),
        (
            "Items scored".to_string(),
            fmt_count(report.sample_count as u64),
            false,
        ),
    ];
    for (idx, m) in report.models.iter().enumerate() {
        kv.push((format!("Model {}", idx + 1), m.checkpoint.clone(), true));
    }
    page = page.details("Settings and fingerprints", kv_table(&kv));

    // Next: promote into paired test between reference and best challenger
    if let Some(best_i) = best_idx.filter(|&i| i > 0)
        && let Some(best) = report.models.get(best_i)
    {
        let mut cmd = format!(
            "lemmata compare --paired --base {} --candidate {}",
            shell_arg(checkpoint_cli_arg(&report.reference_model)),
            shell_arg(checkpoint_cli_arg(&best.checkpoint)),
        );
        if let Some(fp) = &opts.file_path {
            let _ = write!(cmd, " --file {}", shell_arg(&fp.display().to_string()));
        }
        if let Some(schema) = &opts.schema_path {
            let _ = write!(
                cmd,
                " --schema {}",
                shell_arg(&schema.display().to_string())
            );
        }
        cmd.push_str(" --html-out compare.html");
        page = page.next_cmd(cmd);
    }

    page.render()
}

fn build_arena_rerun_with_examples_cmd(
    report: &ModelArenaReport,
    opts: &ArenaHtmlOptions,
) -> Option<String> {
    let html_path = opts.html_out_path.as_deref()?;
    let mut parts = vec!["lemmata".to_string(), "compare".to_string()];
    let checkpoints = opts
        .checkpoints_arg
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| {
            report
                .models
                .iter()
                .map(|m| checkpoint_cli_arg(&m.checkpoint))
                .collect::<Vec<_>>()
                .join(",")
        });
    if !checkpoints.is_empty() {
        parts.push("--checkpoints".to_string());
        parts.push(shell_arg(&checkpoints));
    }
    if let Some(fp) = &opts.file_path {
        parts.push("--file".to_string());
        parts.push(shell_arg(&fp.display().to_string()));
    } else if let Some(dd) = &opts.data_dir {
        parts.push("--data-dir".to_string());
        parts.push(shell_arg(&dd.display().to_string()));
    }
    if let Some(sp) = &opts.schema_path {
        parts.push("--schema".to_string());
        parts.push(shell_arg(&sp.display().to_string()));
    }
    parts.push("--html-out".to_string());
    parts.push(shell_arg(&html_path.display().to_string()));
    parts.push("--html-examples".to_string());
    Some(parts.join(" "))
}

// ============================================================================
// Header, Headline, and Methodological Context
// ============================================================================

fn build_kicker_right(report: &PairedExperimentReport, opts: &CompareHtmlOptions) -> String {
    let p = &report.primary;
    let split = match opts.test_path.as_deref() {
        Some(path) => {
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            if stem.eq_ignore_ascii_case("test") {
                "test split".to_string()
            } else {
                basename(&path.display().to_string()).to_string()
            }
        }
        None => "test split".to_string(),
    };
    let counts = format!(
        "{}, {}, {}",
        plural(p.total_items, "item", "items"),
        plural(p.total_decisions, "answer", "answers"),
        plural(p.total_groups, "group", "groups")
    );
    let date = format_iso_date(&report.created_at);
    if date.is_empty() {
        format!("compare --paired · {split} ({counts})")
    } else {
        format!("compare --paired · {split} ({counts}) · {date}")
    }
}

fn build_headline(
    report: &PairedExperimentReport,
    opts: &CompareHtmlOptions,
) -> (Tone, &'static str, String) {
    let p = &report.primary;
    let noun = split_question_noun(opts.test_path.as_deref());
    let cand_acc = p.accuracy.candidate;
    let base_acc = p.accuracy.base;
    let finite = cand_acc.is_finite() && base_acc.is_finite();
    let cand_100 = (cand_acc.clamp(0.0, 1.0) * 100.0).round() as u32;
    let base_100 = (base_acc.clamp(0.0, 1.0) * 100.0).round() as u32;

    match report.verdict {
        ExperimentVerdict::Promote => {
            let body = if !finite {
                "Use the new model. It passed the promotion gate across quality metrics."
                    .to_string()
            } else if cand_100 != base_100 {
                format!(
                    "Use the new model. It answers {cand_100} of 100 {noun} right, up from {base_100}."
                )
            } else {
                format!(
                    "Use the new model. Both answer {cand_100} of 100 {noun} right, with higher overall quality."
                )
            };
            (Tone::Good, "Promote.", body)
        }
        ExperimentVerdict::PromoteWithCalibration => {
            let body = if !finite {
                "Calibrate the new model before serving; quality improved but probabilities need calibration."
                    .to_string()
            } else if cand_100 != base_100 {
                format!(
                    "Calibrate the new model before serving. It answers {cand_100} of 100 {noun} right, up from {base_100}."
                )
            } else {
                format!(
                    "Calibrate the new model before serving. Both answer {cand_100} of 100 {noun} right, with better calibrated quality."
                )
            };
            (Tone::Warn, "Promote with calibration.", body)
        }
        ExperimentVerdict::Regressed => {
            let body = if !finite {
                "Keep the base model. The new model regressed on evaluation metrics.".to_string()
            } else if cand_100 < base_100 {
                format!(
                    "Keep the base model. The new model drops to {cand_100} of 100 {noun} right, down from {base_100}."
                )
            } else {
                format!(
                    "Keep the base model. The new model regressed on quality metrics ({cand_100} vs {base_100} of 100 {noun} right)."
                )
            };
            (Tone::Bad, "Regress.", body)
        }
        ExperimentVerdict::Inconclusive => {
            let body = if !finite {
                "Keep the base model. No statistically significant difference was found."
                    .to_string()
            } else if p.overall_mcnemar.discordant_pairs == 0 {
                format!(
                    "Keep the base model. Both models answer {cand_100} of 100 {noun} right with 0 changed answers."
                )
            } else if report
                .verdict_reasons
                .iter()
                .any(|r| r.contains("insufficient statistical power"))
            {
                let unit_word = if p.total_groups < p.total_items {
                    if p.evaluated_units == 1 {
                        "group is"
                    } else {
                        "groups are"
                    }
                } else if p.evaluated_units == 1 {
                    "item is"
                } else {
                    "items are"
                };
                format!(
                    "Keep the base model for now. New model answers {cand_100} vs {base_100} of 100 {noun} right, and {} {unit_word} too few to decide.",
                    fmt_count(p.evaluated_units as u64)
                )
            } else {
                format!(
                    "Keep the base model. New model answers {cand_100} of 100 {noun} right vs {base_100} for the base, within statistical noise."
                )
            };
            (Tone::Warn, "Hold.", body)
        }
    }
}

fn build_lead_note(report: &PairedExperimentReport, opts: &CompareHtmlOptions) -> String {
    build_lead_note_core(report, opts, true)
}

fn build_lead_note_core(
    report: &PairedExperimentReport,
    opts: &CompareHtmlOptions,
    include_multi_clause: bool,
) -> String {
    let mut parts = Vec::new();
    let test_disp = opts
        .test_path
        .as_deref()
        .map(display_rel_path)
        .unwrap_or_else(|| "the test split".to_string());

    if report.active_regime == "calibrated" {
        match (opts.cal_path.as_deref(), opts.cal_items) {
            (Some(cp), Some(n)) => parts.push(format!(
                "Both models were calibrated on {} ({}) before comparing on {test_disp}.",
                display_rel_path(cp),
                plural(n, "item", "items")
            )),
            (Some(cp), None) => parts.push(format!(
                "Both models were calibrated on {} before comparing on {test_disp}.",
                display_rel_path(cp)
            )),
            (None, _) => parts.push(format!(
                "Both models were calibrated before comparing on {test_disp}."
            )),
        }
    } else {
        parts.push(format!(
            "Compared raw (uncalibrated) predictions on {test_disp}."
        ));
    }

    if report.provenance.verified && !report.provenance.leakage_detected {
        parts.push("Provenance verified: 0 test rows appeared in training data.".to_string());
    }
    if include_multi_clause && report.candidates_compared > 1 {
        parts.push(format!(
            "One of {} candidates (promotion p-values are Holm-adjusted across all {}).",
            report.candidates_compared, report.candidates_compared
        ));
    }
    parts.join(" ")
}

// ============================================================================
// Section 1: Main Comparison Track Table + Flip Summary + Grouped Warnings
// ============================================================================

fn build_accuracy_section(report: &PairedExperimentReport, opts: &CompareHtmlOptions) -> String {
    let p = &report.primary;
    let ci_lbl = ci_percent_label(report.confidence);
    let mut out = String::new();

    out.push_str(&track_legend(&[
        TrackLegendItem::new(LegendKind::BaseRing, "base model"),
        TrackLegendItem::new(
            LegendKind::NewDotInterval,
            format!("new model and {ci_lbl} interval"),
        ),
    ]));

    let single_question = p.questions.len() == 1;
    let mut rows = Vec::with_capacity(p.questions.len() + usize::from(!single_question));
    if !single_question {
        rows.push(build_accuracy_track_row(
            "All answers",
            &p.accuracy,
            &ci_lbl,
            true,
        ));
    }

    let mut q_order: Vec<(&String, &MetricDeltaCi)> = p
        .questions
        .iter()
        .map(|(qid, qr)| (qid, &qr.accuracy))
        .collect();
    q_order.sort_by(|a, b| {
        let fa = finite_opt(a.1.candidate);
        let fb = finite_opt(b.1.candidate);
        match (fb, fa) {
            (Some(vb), Some(va)) => vb.total_cmp(&va).then_with(|| a.0.cmp(b.0)),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => a.0.cmp(b.0),
        }
    });
    for (qid, m) in q_order {
        rows.push(build_accuracy_track_row(qid, m, &ci_lbl, single_question));
    }

    let ci_col = format!("{ci_lbl} interval");
    out.push_str(&track_table(
        "Question",
        TrackScale::Percent,
        TrackBaseStyle::Ring,
        None,
        &[
            ("Base", true),
            ("New", true),
            ("Change", true),
            (&ci_col, true),
        ],
        &rows,
    ));

    // Flip counts line (semantic colors strictly paired with words, neutral when 0)
    let mc = &p.overall_mcnemar;
    let fixed_cls = if mc.n01_fixed > 0 {
        " class=\"good\""
    } else {
        ""
    };
    let broken_cls = if mc.n10_broken > 0 {
        " class=\"bad\""
    } else {
        ""
    };
    let _ = writeln!(
        out,
        "<div class=\"flip-line\">\n\
         <span{fixed_cls}><strong>{}</strong> fixed</span>\n\
         <span{broken_cls}><strong>{}</strong> broken</span>\n\
         <span><strong>{}</strong> right in both</span>\n\
         <span><strong>{}</strong> wrong in both</span>\n\
         </div>",
        fmt_count(mc.n01_fixed as u64),
        fmt_count(mc.n10_broken as u64),
        fmt_count(mc.n11_both_correct as u64),
        fmt_count(mc.n00_both_wrong as u64),
    );

    // Whole-item exact-match & latency quiet summary line
    let mut sub_parts = Vec::new();
    if p.questions.len() > 1 {
        let im = &p.item_exact_match_mcnemar;
        sub_parts.push(format!(
            "Whole items (all {} answers right): {} fixed, {} broken, {} right in both, {} wrong in both.",
            fmt_count(p.questions.len() as u64),
            fmt_count(im.n01_fixed as u64),
            fmt_count(im.n10_broken as u64),
            fmt_count(im.n11_both_correct as u64),
            fmt_count(im.n00_both_wrong as u64),
        ));
    }
    if let Some(lat) = &report.latency
        && lat.base_p50_ms.is_finite()
        && lat.candidate_p50_ms.is_finite()
    {
        let speedup = if lat.speedup_ratio.is_finite() {
            format!(" ({:.2}×)", lat.speedup_ratio)
        } else {
            String::new()
        };
        sub_parts.push(format!(
            "Latency p50: {} base, {} new{speedup}.",
            nbsp_ms(lat.base_p50_ms),
            nbsp_ms(lat.candidate_p50_ms)
        ));
    }
    if !sub_parts.is_empty() {
        let _ = writeln!(
            out,
            "<p class=\"lead-note\">{}</p>",
            prose(&sub_parts.join(" "))
        );
    }

    // Grouped warnings (conformal floor + invalid labels + other provenance warnings)
    for w in group_warnings(report, opts) {
        let _ = writeln!(out, "<p class=\"warn-line\">! {}</p>", prose(&w));
    }

    out
}

fn build_accuracy_track_row(
    label: &str,
    m: &MetricDeltaCi,
    ci_lbl: &str,
    is_summary: bool,
) -> TrackRow {
    let base_str = fmt_pct(m.base);
    let new_str = fmt_pct(m.candidate);
    let delta_str = fmt_pts_delta(m.delta);
    let ci_str = fmt_pts_interval(m.ci_low, m.ci_high);
    TrackRow {
        label: label.to_string(),
        value: finite_opt(m.candidate),
        interval: metric_track_interval(m),
        base: finite_opt(m.base),
        is_summary,
        selected: true,
        value_text: new_str.clone(),
        extra_cells: vec![
            TrackCell::num(base_str.clone(), "base-cell"),
            TrackCell::num(new_str.clone(), "new-cell"),
            TrackCell::num(delta_str.clone(), "delta-cell"),
            TrackCell::num(ci_str.clone(), "ci-cell"),
        ],
        aria_label: format!(
            "{label}: base {base_str}, new {new_str}, change {delta_str}, {ci_lbl} interval {ci_str}."
        ),
    }
}

fn metric_track_interval(m: &MetricDeltaCi) -> Option<[f64; 2]> {
    if m.base.is_finite() && m.ci_low.is_finite() && m.ci_high.is_finite() {
        let lo = (m.base + m.ci_low).clamp(0.0, 1.0);
        let hi = (m.base + m.ci_high).clamp(0.0, 1.0);
        Some([lo.min(hi), lo.max(hi)])
    } else {
        None
    }
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct ConformalFloorWarning {
    count: String,
    unit: &'static str,
    needed: String,
    alpha: String,
}

/// Collapses repeated conformal-group floor warnings into one clean line while keeping distinct
/// warnings intact.
fn group_warnings(report: &PairedExperimentReport, opts: &CompareHtmlOptions) -> Vec<String> {
    let mut conformal_groups: BTreeMap<ConformalFloorWarning, usize> = BTreeMap::new();
    let mut others: Vec<String> = Vec::new();
    let cal_name = opts
        .cal_path
        .as_deref()
        .map(display_rel_path)
        .unwrap_or_else(|| "the calibration split".to_string());

    for w in &report.provenance.warnings {
        if w.starts_with("LEAKAGE OVERRIDDEN:") {
            // Already surfaced prominently as a top hint line.
            continue;
        }
        if let Some(parsed) = parse_conformal_warning(w) {
            *conformal_groups.entry(parsed).or_insert(0) += 1;
        } else {
            let cleaned = strip_main_body_hashes(w);
            if !others.contains(&cleaned) {
                others.push(cleaned);
            }
        }
    }

    let mut out = Vec::new();
    for (
        ConformalFloorWarning {
            count: cal_count,
            unit,
            needed,
            alpha: alpha_str,
        },
        q_count,
    ) in conformal_groups
    {
        let cov = alpha_str
            .parse::<f64>()
            .ok()
            .filter(|a| a.is_finite() && *a > 0.0 && *a < 1.0)
            .map(|a| format!("{:.0}\u{00A0}%", (1.0 - a) * 100.0))
            .unwrap_or_else(|| "target".to_string());
        let subject = if q_count == 1 {
            "Prediction sets of 1 question are".to_string()
        } else {
            format!(
                "Prediction sets of {} questions are",
                fmt_count(q_count as u64)
            )
        };
        out.push(format!(
            "{subject} not reliable: {cal_name} has {cal_count} {unit}, and {needed} are needed for {cov} coverage."
        ));
    }
    if let Some(lbl_warn) = label_warning(&report.primary.invalid_labels) {
        out.push(lbl_warn);
    }
    out.extend(others);
    out
}

/// Parses grouped and ungrouped conformal floor warnings emitted by `conformal::too_few_groups`:
/// - `"Conformal sets: in the calibration data, '<q>' has <N> labelled items in <G> groups (`leakage_group_id`), and alpha <A> takes at least <M>."`
/// - `"Conformal sets: in the calibration data, '<q>' has <N> labelled items, and alpha <A> takes at least <M>."`
fn parse_conformal_warning(w: &str) -> Option<ConformalFloorWarning> {
    if !w.starts_with("Conformal sets:") {
        return None;
    }
    let after_has = w.rsplit_once("' has ")?.1;
    let (before_alpha, after_alpha) = after_has.split_once(", and alpha ")?;
    let (count, unit) = if let Some((_, after_in)) = before_alpha.split_once(" labelled items in ")
    {
        let groups = after_in.split(" groups").next()?.trim();
        (groups, "groups")
    } else {
        let items = before_alpha.strip_suffix(" labelled items")?;
        (items.trim(), "labelled items")
    };
    if count.is_empty() || !count.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let alpha = after_alpha.split_whitespace().next()?;
    let after_least = after_alpha.split_once("takes at least ")?.1;
    let needed: String = after_least
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    if needed.is_empty() {
        return None;
    }
    Some(ConformalFloorWarning {
        count: count.to_string(),
        unit,
        needed,
        alpha: alpha.to_string(),
    })
}

// ============================================================================
// Section 2: Quality & Probability Metrics Table
// ============================================================================

fn build_quality_metrics_section(report: &PairedExperimentReport) -> String {
    let p = &report.primary;
    let ci_lbl = ci_percent_label(report.confidence);
    let ci_col = format!("{ci_lbl} interval");

    let cols = [
        TableCol::text("Metric"),
        TableCol::num("Base"),
        TableCol::num("New"),
        TableCol::num("Change"),
        TableCol::num(&ci_col),
        TableCol::num("p"),
    ];

    let mut rows = Vec::new();
    let push_metric =
        |rows: &mut Vec<TableRow>, name: &str, m: &MetricDeltaCi, fallback_desc: &str| {
            let desc = metric_glossary(name).unwrap_or(fallback_desc);
            rows.push(
                TableRow::new(vec![
                    name.to_string(),
                    fmt_score(m.base),
                    fmt_score(m.candidate),
                    fmt_score_delta(m.delta),
                    fmt_score_interval(m.ci_low, m.ci_high),
                    fmt_p_value(m.p_perm),
                ])
                .with_description(desc),
            );
        };

    if let Some(m) = &p.macro_f1 {
        push_metric(
            &mut rows,
            "Macro-F1",
            m,
            "Equal-weight precision-recall score across labels. 1 is perfect.",
        );
    }
    if let Some(m) = &p.multi_label_f1 {
        push_metric(
            &mut rows,
            "Multi-Label F1",
            m,
            "Micro-averaged F1 across multi-label decisions. 1 is perfect.",
        );
    }
    if let Some(m) = &p.nll {
        push_metric(
            &mut rows,
            "NLL",
            m,
            "Log loss on predicted probabilities. Lower is better.",
        );
    }
    if let Some(m) = &p.brier {
        push_metric(
            &mut rows,
            "Brier",
            m,
            "Mean squared probability error. 0 is perfect.",
        );
    }
    if let Some(m) = &p.ece {
        push_metric(
            &mut rows,
            "ECE",
            m,
            "How far confidence is from truth. 0 is perfect.",
        );
    }
    push_metric(
        &mut rows,
        "AURC",
        &p.aurc,
        "Error area when deferring unsure answers. Lower is better.",
    );
    if let Some(m) = &p.score_mae {
        push_metric(
            &mut rows,
            "Score MAE",
            m,
            "Average distance from the true score. 0 is perfect.",
        );
    }

    if rows.is_empty() {
        return String::new();
    }
    let mut out = data_table("Secondary quality metrics", &cols, &rows, true);
    let p_desc = metric_glossary("p").unwrap_or(
        "Chance of seeing a change this large if both models were equal (lower is stronger evidence).",
    );
    let _ = writeln!(out, "<p class=\"lead-note\">p: {}</p>", escape(p_desc));
    out
}

// ============================================================================
// Section 3: Base (Grey) vs New (Blue) Calibration & Selective Accuracy Charts
// ============================================================================

fn build_calibration_charts_section(p: &PairedComparisonSummary) -> Option<(&'static str, String)> {
    let mut figs = Vec::new();
    let mut has_cal = false;
    let mut has_defer = false;

    // Chart 1: Base (grey) vs New (blue) reliability curve against perfect diagonal
    let base_rel: Vec<(f64, f64)> = p
        .curves
        .base_reliability
        .iter()
        .filter(|(c, a, _)| c.is_finite() && a.is_finite())
        .map(|&(c, a, _)| (c.clamp(0.0, 1.0), a.clamp(0.0, 1.0)))
        .collect();
    let cand_rel: Vec<(f64, f64)> = p
        .curves
        .candidate_reliability
        .iter()
        .filter(|(c, a, _)| c.is_finite() && a.is_finite())
        .map(|&(c, a, _)| (c.clamp(0.0, 1.0), a.clamp(0.0, 1.0)))
        .collect();

    if !base_rel.is_empty() || !cand_rel.is_empty() {
        let mut series = vec![LineSeries {
            name: "Perfect".to_string(),
            points: vec![(0.0, 0.0), (1.0, 1.0)],
            highlight: false,
            dashed: true,
            show_dots: false,
        }];
        if !base_rel.is_empty() {
            series.push(LineSeries {
                name: "Base".to_string(),
                points: base_rel.clone(),
                highlight: false,
                dashed: false,
                show_dots: true,
            });
        }
        if !cand_rel.is_empty() {
            series.push(LineSeries {
                name: "New".to_string(),
                points: cand_rel.clone(),
                highlight: true,
                dashed: false,
                show_dots: true,
            });
        }
        let aria = format!(
            "Calibration comparison plotting confidence against true accuracy across {} base bins and {} new model bins against the dashed perfect-calibration diagonal.",
            base_rel.len(),
            cand_rel.len()
        );
        if let Some(svg) = line_chart(&LineChart {
            x_title: "Predicted confidence".to_string(),
            y_title: "Accuracy".to_string(),
            x_unit: ChartUnit::Percent,
            y_unit: ChartUnit::Percent,
            x_bounds: Some((0.0, 1.0)),
            y_bounds: Some((0.0, 1.0)),
            series,
            width: 460.0,
            height: 222.0,
            aria_label: aria,
            ..LineChart::default()
        }) {
            has_cal = true;
            figs.push(figure(
                &svg,
                "Confidence against truth.",
                "Closer to the dashed diagonal means predicted probabilities match true accuracy.",
            ));
        }
    }

    // Chart 2: Base (grey) vs New (blue) selective accuracy curve
    let base_cov: Vec<(f64, f64)> = p
        .curves
        .base_risk_coverage
        .iter()
        .filter(|(c, a, _)| c.is_finite() && a.is_finite())
        .map(|&(c, a, _)| (c.clamp(0.0, 1.0), a.clamp(0.0, 1.0)))
        .collect();
    let cand_cov: Vec<(f64, f64)> = p
        .curves
        .candidate_risk_coverage
        .iter()
        .filter(|(c, a, _)| c.is_finite() && a.is_finite())
        .map(|&(c, a, _)| (c.clamp(0.0, 1.0), a.clamp(0.0, 1.0)))
        .collect();

    if base_cov.len() >= 2 || cand_cov.len() >= 2 {
        let mut series = Vec::new();
        if base_cov.len() >= 2 {
            series.push(LineSeries {
                name: "Base".to_string(),
                points: base_cov.clone(),
                highlight: false,
                dashed: false,
                show_dots: true,
            });
        }
        if cand_cov.len() >= 2 {
            series.push(LineSeries {
                name: "New".to_string(),
                points: cand_cov.clone(),
                highlight: true,
                dashed: false,
                show_dots: true,
            });
        }
        let aria = format!(
            "Selective accuracy comparison plotting accuracy of kept answers against share answered alone for base ({} points) and new model ({} points).",
            base_cov.len(),
            cand_cov.len()
        );
        if let Some(svg) = line_chart(&LineChart {
            x_title: "Share answered alone".to_string(),
            y_title: "Accuracy".to_string(),
            x_unit: ChartUnit::Percent,
            y_unit: ChartUnit::Percent,
            x_bounds: Some((0.0, 1.0)),
            y_bounds: Some((0.0, 1.0)),
            series,
            width: 460.0,
            height: 222.0,
            aria_label: aria,
            ..LineChart::default()
        }) {
            has_defer = true;
            figs.push(figure(
                &svg,
                "Accuracy when answering alone.",
                "Higher curves keep more answers right when deferring the least confident predictions.",
            ));
        }
    }

    let heading = match (has_cal, has_defer) {
        (true, true) => "Confidence and deferral",
        (true, false) => "Confidence",
        (false, true) => "Deferral",
        (false, false) => return None,
    };
    let html = match figs.len() {
        0 => return None,
        1 => format!("<div class=\"chart-solo\">\n{}</div>\n", figs[0]),
        _ => format!("<div class=\"charts-2\">\n{}{}</div>\n", figs[0], figs[1]),
    };
    Some((heading, html))
}

// ============================================================================
// Section 4: Changed Answers with Pure-CSS `:has()` Radio Filter
// ============================================================================

fn build_changes_section(
    report: &PairedExperimentReport,
    opts: &CompareHtmlOptions,
    heading: &str,
    radio_group: &str,
    row_cap: usize,
) -> String {
    let p = &report.primary;
    let mc = &p.overall_mcnemar;
    let broken_total = mc.n10_broken;
    let fixed_total = mc.n01_fixed;
    let changed_total = p.changed_answers_total.max(broken_total + fixed_total);
    let sid = anchor_id("sec", &["changes", radio_group]);

    let mut out = format!("<section class=\"changes\" aria-labelledby=\"{sid}\">\n");

    if changed_total == 0 {
        let _ = writeln!(out, "<h2 id=\"{sid}\">{}</h2>", escape(heading));
        out.push_str("<p>No answers changed between the base and new models.</p>\n");
        out.push_str("</section>\n");
        return out;
    }

    if !opts.include_examples {
        let _ = writeln!(out, "<h2 id=\"{sid}\">{}</h2>", escape(heading));
        let rerun = build_rerun_with_examples_cmd(report, opts);
        out.push_str(&examples_omitted_note_nowrap(
            "changed answers",
            rerun.as_deref(),
        ));
        out.push_str("</section>\n");
        return out;
    }

    let kept = select_capped_rows(&p.changed_answers, row_cap);
    let broken_shown = kept.iter().filter(|r| r.broken).count();
    let fixed_shown = kept.iter().filter(|r| !r.broken).count();
    let shown_total = kept.len();

    // Header row with pure-CSS `:has()` filter bar when both Broken and Fixed exist
    out.push_str("<div class=\"section-head\">\n");
    let _ = writeln!(out, "<h2 id=\"{sid}\">{}</h2>", escape(heading));
    if broken_total > 0 && fixed_total > 0 && broken_shown > 0 && fixed_shown > 0 {
        let options = [
            FilterOption {
                value: "broken".to_string(),
                label: format!("Broken ({})", fmt_count(broken_total as u64)),
                checked: true,
            },
            FilterOption {
                value: "fixed".to_string(),
                label: format!("Fixed ({})", fmt_count(fixed_total as u64)),
                checked: false,
            },
            FilterOption {
                value: "all".to_string(),
                label: format!("All ({})", fmt_count(changed_total as u64)),
                checked: false,
            },
        ];
        out.push_str(&filter_bar("Filter changed answers", radio_group, &options));
        out.push('\n');
    }
    out.push_str("</div>\n");

    let source_name = opts
        .test_path
        .as_deref()
        .map(display_rel_path)
        .unwrap_or_else(|| "test items".to_string());
    out.push_str(&examples_included_note(
        &source_name,
        shown_total,
        changed_total,
        "changed answers",
    ));

    if kept.is_empty() {
        out.push_str(
            "<p class=\"note\">Row texts were not retained in this serialized report; re-run with \
             <code>--html-examples</code> to embed changed answers.</p>\n",
        );
        out.push_str("</section>\n");
        return out;
    }

    let example_rows: Vec<ExampleRow> = kept
        .iter()
        .map(|row| {
            let (kind_str, kind_tone, kind_attr) = if row.broken {
                ("broken", Tone::Bad, "broken")
            } else {
                ("fixed", Tone::Good, "fixed")
            };
            let truth_lbl = display_label(&row.truth);
            let base_lbl = display_label(&row.base_pred);
            let cand_lbl = display_label(&row.candidate_pred);
            let base_str = format!("base: {base_lbl} ({})", fmt_pct(row.base_prob));
            let new_str = format!("{cand_lbl} ({})", fmt_pct(row.candidate_prob));
            let meta = vec![
                ("right: ".to_string(), Some(truth_lbl.to_string())),
                (base_str, None),
                ("new: ".to_string(), Some(new_str)),
                (format!("item {}", row.item_id), None),
            ];
            ExampleRow {
                id: None,
                question: row.question_id.clone(),
                badge: Some((kind_str.to_string(), Some(kind_tone))),
                data_kind: Some(kind_attr.to_string()),
                text: row.text.clone(),
                meta_segments: meta,
            }
        })
        .collect();
    out.push_str(&example_list(&example_rows));

    if broken_shown < broken_total {
        let _ = writeln!(
            out,
            "<p class=\"note\">Showing {} most confident broken answers of {} ({} omitted).</p>",
            fmt_count(broken_shown as u64),
            fmt_count(broken_total as u64),
            fmt_count((broken_total - broken_shown) as u64),
        );
    }
    if fixed_shown < fixed_total {
        let limit_reason = if shown_total >= MAX_HTML_CHANGED_ANSWERS {
            "to stay within the 500-row limit"
        } else {
            "to stay within the 2 MB page limit"
        };
        let _ = writeln!(
            out,
            "<p class=\"note fixed-tail-note\">Showing {} of {} fixed answers ({} omitted {limit_reason}).</p>",
            fmt_count(fixed_shown as u64),
            fmt_count(fixed_total as u64),
            fmt_count((fixed_total - fixed_shown) as u64),
        );
    }

    out.push_str("</section>\n");
    out
}

/// Keeps regressions prioritized while preserving non-empty `Fixed` visibility when downsizing.
fn select_capped_rows(rows: &[ChangedAnswer], cap: usize) -> Vec<&ChangedAnswer> {
    if rows.len() <= cap {
        return rows.iter().collect();
    }
    if cap == 0 {
        return Vec::new();
    }
    let broken: Vec<&ChangedAnswer> = rows.iter().filter(|r| r.broken).collect();
    let fixed: Vec<&ChangedAnswer> = rows.iter().filter(|r| !r.broken).collect();
    let max_fixed = if broken.is_empty() {
        cap
    } else {
        cap.saturating_sub(1)
    };
    let keep_fixed = if fixed.is_empty() || max_fixed == 0 {
        0
    } else if broken.len() <= cap.saturating_sub(cap / 5) {
        (cap - broken.len()).min(fixed.len()).min(max_fixed)
    } else {
        fixed.len().min((cap / 5).max(1)).min(max_fixed)
    };
    let keep_broken = (cap - keep_fixed).min(broken.len());
    broken
        .into_iter()
        .take(keep_broken)
        .chain(fixed.into_iter().take(keep_fixed))
        .collect()
}

// ============================================================================
// Folded Details: All Numbers & Settings / Fingerprints
// ============================================================================

fn build_all_numbers_details(report: &PairedExperimentReport, opts: &CompareHtmlOptions) -> String {
    let p = &report.primary;
    let ci_lbl = ci_percent_label(report.confidence);
    let mut out = String::new();

    // 1. Per-question full summary (McNemar mid-p / Holm, NLL, Macro-F1, Fixed, Broken)
    if !p.questions.is_empty() {
        out.push_str("<h3>Per-question metrics</h3>\n");
        let cols = [
            TableCol::text("Question"),
            TableCol::num("Judged"),
            TableCol::num("Base Acc"),
            TableCol::num("New Acc"),
            TableCol::num("Change"),
            TableCol::num("McNemar p (Holm)"),
            TableCol::num("ΔNLL"),
            TableCol::num("Fixed"),
            TableCol::num("Broken"),
        ];
        let rows: Vec<TableRow> = p
            .questions
            .iter()
            .map(|(qid, qr)| {
                let p_holm = qr.mcnemar.p_mid_holm.unwrap_or(qr.mcnemar.p_mid);
                let nll_delta = qr
                    .nll
                    .as_ref()
                    .map_or_else(|| DASH.to_string(), |m| fmt_score_delta(m.delta));
                TableRow::new(vec![
                    qid.clone(),
                    fmt_count(qr.evaluated_samples as u64),
                    fmt_pct(qr.accuracy.base),
                    fmt_pct(qr.accuracy.candidate),
                    fmt_pts_delta(qr.accuracy.delta),
                    fmt_p_value(p_holm),
                    nll_delta,
                    fmt_count(qr.mcnemar.n01_fixed as u64),
                    fmt_count(qr.mcnemar.n10_broken as u64),
                ])
            })
            .collect();
        out.push_str(&data_table(
            "Full per-question comparison",
            &cols,
            &rows,
            false,
        ));
    }

    // 2. Per-label F1 comparison for every question that has per-label rows
    let ci_col = format!("{ci_lbl} interval");
    for (qid, qr) in &p.questions {
        if qr.labels.is_empty() {
            continue;
        }
        let mut sorted: Vec<&LabelDeltaRow> = qr.labels.iter().collect();
        sorted.sort_by(|a, b| {
            let fa = finite_opt(a.delta_f1);
            let fb = finite_opt(b.delta_f1);
            match (fb, fa) {
                (Some(vb), Some(va)) => vb.total_cmp(&va).then_with(|| a.label.cmp(&b.label)),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => a.label.cmp(&b.label),
            }
        });
        let _ = writeln!(out, "<h3>Per-label F1 ({})</h3>", ident(qid));
        let cols = [
            TableCol::text("Label"),
            TableCol::num("Support"),
            TableCol::num("Base F1"),
            TableCol::num("New F1"),
            TableCol::num("Change"),
            TableCol::num(&ci_col),
            TableCol::num("Fixed"),
            TableCol::num("Broken"),
        ];
        let rows: Vec<TableRow> = sorted
            .into_iter()
            .map(|l| {
                TableRow::new(vec![
                    l.label.clone(),
                    fmt_count(l.support as u64),
                    fmt_score(l.base_f1),
                    fmt_score(l.candidate_f1),
                    fmt_score_delta(l.delta_f1),
                    fmt_score_interval(l.ci_low, l.ci_high),
                    fmt_count(l.fixed_count as u64),
                    fmt_count(l.broken_count as u64),
                ])
            })
            .collect();
        out.push_str(&data_table(
            &format!("{qid} per-label F1 comparison"),
            &cols,
            &rows,
            false,
        ));
    }

    // 3. Top prediction transitions (aggregate label counts, zero user text)
    let mut trans_rows = Vec::new();
    for (qid, qr) in &p.questions {
        for t in &qr.top_transitions {
            let kind = match t.kind {
                FlipKind::Fixed => "fixed",
                FlipKind::Broken => "broken",
                FlipKind::ShiftedError => "shifted error",
            };
            trans_rows.push(TableRow::new(vec![
                qid.clone(),
                display_label(&t.truth).to_string(),
                display_label(&t.base_pred).to_string(),
                display_label(&t.candidate_pred).to_string(),
                kind.to_string(),
                fmt_count(t.count as u64),
            ]));
        }
    }
    if !trans_rows.is_empty() {
        out.push_str("<h3>Top prediction transitions</h3>\n");
        let cols = [
            TableCol::text("Question"),
            TableCol::text("Right"),
            TableCol::text("Base"),
            TableCol::text("New"),
            TableCol::text("Kind"),
            TableCol::num("Count"),
        ];
        out.push_str(&data_table(
            "Top prediction transitions",
            &cols,
            &trans_rows,
            false,
        ));
    }

    // 4. Additional probability / statistical metrics (Weighted-F1, ACE, Excess-AURC, Score RPS, McNemar)
    let mut extra_rows = Vec::new();
    let add_opt = |rows: &mut Vec<TableRow>, name: &str, m: &Option<MetricDeltaCi>| {
        if let Some(m) = m {
            rows.push(TableRow::new(vec![
                name.to_string(),
                fmt_score(m.base),
                fmt_score(m.candidate),
                fmt_score_delta(m.delta),
                fmt_score_interval(m.ci_low, m.ci_high),
                fmt_p_value(m.p_perm),
            ]));
        }
    };
    add_opt(&mut extra_rows, "Weighted-F1", &p.weighted_f1);
    add_opt(&mut extra_rows, "Adaptive ECE (ACE)", &p.ace);
    extra_rows.push(TableRow::new(vec![
        "Excess-AURC".to_string(),
        fmt_score(p.e_aurc.base),
        fmt_score(p.e_aurc.candidate),
        fmt_score_delta(p.e_aurc.delta),
        fmt_score_interval(p.e_aurc.ci_low, p.e_aurc.ci_high),
        fmt_p_value(p.e_aurc.p_perm),
    ]));
    add_opt(&mut extra_rows, "Ordinal Score RPS", &p.score_rps);
    if !extra_rows.is_empty() {
        out.push_str("<h3>Additional quality metrics</h3>\n");
        let cols = [
            TableCol::text("Metric"),
            TableCol::num("Base"),
            TableCol::num("New"),
            TableCol::num("Change"),
            TableCol::num(&ci_col),
            TableCol::num("p"),
        ];
        out.push_str(&data_table(
            "Additional paired quality metrics",
            &cols,
            &extra_rows,
            false,
        ));
    }

    // McNemar exact + mid-p summary
    let mc = &p.overall_mcnemar;
    let or_str = if mc.haldane_anscombe_or.is_finite() {
        format!("{:.2}×", mc.haldane_anscombe_or)
    } else {
        DASH.to_string()
    };
    let _ = writeln!(
        out,
        "<p class=\"note\">McNemar test (overall): {}, {}, Haldane-Anscombe win/loss odds ratio = {or_str} ({} discordant pairs).</p>",
        escape(&fmt_p_clause("exact p", mc.p_exact)),
        escape(&fmt_p_clause("Lancaster mid-p", mc.p_mid)),
        fmt_count(mc.discordant_pairs as u64),
    );

    // 5. Selective risk & deferral comparison when calibrated
    if let Some(sr) = &p.selective_risk {
        out.push_str(&build_selective_risk_table(sr, &ci_col));
    }

    // 6. Diagnostic slices (`--slice-by`)
    if !p.slices.is_empty() {
        out.push_str("<h3>Diagnostic slices</h3>\n");
        let cols = [
            TableCol::text("Slice"),
            TableCol::num("Answers"),
            TableCol::num("Base Acc"),
            TableCol::num("New Acc"),
            TableCol::num("Change"),
            TableCol::num("ΔNLL"),
            TableCol::num("Fixed"),
            TableCol::num("Broken"),
        ];
        let rows: Vec<TableRow> = p
            .slices
            .iter()
            .map(|s| {
                TableRow::new(vec![
                    s.slice.clone(),
                    fmt_count(s.samples as u64),
                    fmt_pct(s.base_accuracy),
                    fmt_pct(s.candidate_accuracy),
                    fmt_pts_delta(s.delta_accuracy),
                    s.delta_nll
                        .map_or_else(|| DASH.to_string(), fmt_score_delta),
                    fmt_count(s.fixed as u64),
                    fmt_count(s.broken as u64),
                ])
            })
            .collect();
        out.push_str(&data_table("Diagnostic slices", &cols, &rows, false));
    }

    // 7. Uncalibrated (raw) comparison when both raw & calibrated ran
    if report.active_regime == "calibrated"
        && let Some(raw) = &report.raw_comparison
    {
        let cal_name = opts
            .cal_path
            .as_deref()
            .map(display_rel_path)
            .unwrap_or_else(|| "the calibration split".to_string());
        out.push_str("<h3>Uncalibrated (raw) comparison</h3>\n");
        let mut summary = format!(
            "Without calibration on {cal_name}: accuracy {} base to {} new ({}, {ci_lbl} interval {})",
            nbsp_pct(raw.accuracy.base),
            nbsp_pct(raw.accuracy.candidate),
            fmt_pts_delta(raw.accuracy.delta),
            fmt_pts_interval(raw.accuracy.ci_low, raw.accuracy.ci_high),
        );
        if let Some(m) = &raw.macro_f1 {
            let _ = write!(
                summary,
                "; Macro-F1 {} to {}",
                fmt_score(m.base),
                fmt_score(m.candidate)
            );
        }
        if let Some(m) = &raw.nll {
            let _ = write!(
                summary,
                "; NLL {} to {}",
                fmt_score(m.base),
                fmt_score(m.candidate)
            );
        }
        if let Some(m) = &raw.ece {
            let _ = write!(
                summary,
                "; ECE {} to {}",
                fmt_score(m.base),
                fmt_score(m.candidate)
            );
        }
        summary.push('.');
        let _ = writeln!(out, "<p class=\"note\">{}</p>", prose(&summary));
    }

    // 8. Fitted temperatures on cal split
    if !p.base_fitted_temperatures.is_empty() || !p.candidate_fitted_temperatures.is_empty() {
        let heading = match opts.cal_path.as_deref() {
            Some(cp) => format!("Fitted temperatures on {}", display_rel_path(cp)),
            None => "Fitted temperatures".to_string(),
        };
        let _ = writeln!(out, "<h3>{}</h3>", ident(&heading));
        let fmt_temps = |map: &BTreeMap<String, f64>| -> String {
            map.iter()
                .map(|(k, &v)| format!("{k} {}", fmt_score(v)))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let mut parts = Vec::new();
        if !p.base_fitted_temperatures.is_empty() {
            parts.push(format!("Base: {}.", fmt_temps(&p.base_fitted_temperatures)));
        }
        if !p.candidate_fitted_temperatures.is_empty() {
            parts.push(format!(
                "New: {}.",
                fmt_temps(&p.candidate_fitted_temperatures)
            ));
        }
        let _ = writeln!(out, "<p class=\"note\">{}</p>", prose(&parts.join(" ")));
    }

    // 9. Latency & throughput detail
    if let Some(lat) = &report.latency {
        out.push_str(&build_latency_table(lat));
    }

    out
}

fn build_selective_risk_table(sr: &SelectiveRiskSummary, ci_col: &str) -> String {
    let mut out = String::from("<h3>Selective risk and deferral</h3>\n");
    let cols = [
        TableCol::text("Metric"),
        TableCol::num("Base"),
        TableCol::num("New"),
        TableCol::num("Change"),
        TableCol::num(ci_col),
    ];
    let mut rows = vec![
        TableRow::new(vec![
            format!(
                "Defer System 1 coverage (target {})",
                nbsp_pct(sr.target_accuracy)
            ),
            fmt_pct(sr.defer_coverage.base),
            fmt_pct(sr.defer_coverage.candidate),
            fmt_pts_delta(sr.defer_coverage.delta),
            fmt_pts_interval(sr.defer_coverage.ci_low, sr.defer_coverage.ci_high),
        ]),
        TableRow::new(vec![
            "Defer kept accuracy".to_string(),
            fmt_pct_opt(sr.base_defer_kept_accuracy),
            fmt_pct_opt(sr.candidate_defer_kept_accuracy),
            DASH.to_string(),
            DASH.to_string(),
        ]),
        TableRow::new(vec![
            "S2 / 1k".to_string(),
            fmt_cost_per_1k(sr.base_defer_cost_per_1000),
            fmt_cost_per_1k(sr.candidate_defer_cost_per_1000),
            DASH.to_string(),
            DASH.to_string(),
        ])
        .with_description("Expected fallback cost per 1,000 items."),
    ];
    if let Some(size) = &sr.conformal_set_size {
        rows.push(TableRow::new(vec![
            "Conformal set size".to_string(),
            fmt_score(size.base),
            fmt_score(size.candidate),
            fmt_score_delta(size.delta),
            fmt_score_interval(size.ci_low, size.ci_high),
        ]));
    }
    if let Some(rate) = &sr.conformal_singleton_rate {
        rows.push(TableRow::new(vec![
            "Conformal singleton rate".to_string(),
            fmt_pct(rate.base),
            fmt_pct(rate.candidate),
            fmt_pts_delta(rate.delta),
            fmt_pts_interval(rate.ci_low, rate.ci_high),
        ]));
    }
    out.push_str(&data_table(
        "Selective risk and deferral comparison",
        &cols,
        &rows,
        false,
    ));
    out
}

fn build_latency_table(lat: &PairedLatencyStats) -> String {
    let mut out = String::from("<h3>Latency and throughput (ABBA interleaved)</h3>\n");
    let cols = [
        TableCol::text("Measure"),
        TableCol::num("Base"),
        TableCol::num("New"),
    ];
    let fmt_ips = |ips: f64| {
        if ips.is_finite() {
            format!("{ips:.1} items/s")
        } else {
            DASH.to_string()
        }
    };
    let rows = vec![
        TableRow::new(vec![
            "p50 per item".to_string(),
            nbsp_ms(lat.base_p50_ms),
            nbsp_ms(lat.candidate_p50_ms),
        ]),
        TableRow::new(vec![
            "p95 per item".to_string(),
            nbsp_ms(lat.base_p95_ms),
            nbsp_ms(lat.candidate_p95_ms),
        ]),
        TableRow::new(vec![
            "p99 per item".to_string(),
            nbsp_ms(lat.base_p99_ms),
            nbsp_ms(lat.candidate_p99_ms),
        ]),
        TableRow::new(vec![
            "Throughput".to_string(),
            fmt_ips(lat.base_items_per_sec),
            fmt_ips(lat.candidate_items_per_sec),
        ]),
    ];
    out.push_str(&data_table(
        "Paired latency comparison",
        &cols,
        &rows,
        false,
    ));
    let _ = writeln!(
        out,
        "<p class=\"note\">Warmup passes: {}. Timing iterations: {}. Speedup (base p50 / new p50): {}.</p>",
        fmt_count(lat.warmup_runs as u64),
        fmt_count(lat.timing_iterations as u64),
        if lat.speedup_ratio.is_finite() {
            format!("{:.2}×", lat.speedup_ratio)
        } else {
            DASH.to_string()
        }
    );
    out
}

fn build_settings_details(report: &PairedExperimentReport, opts: &CompareHtmlOptions) -> String {
    let p = &report.primary;
    let mut rows = vec![
        ("Base model".to_string(), report.base_label.clone(), true),
        (
            "Candidate model".to_string(),
            report.candidate_label.clone(),
            true,
        ),
        (
            "Active regime".to_string(),
            report.active_regime.clone(),
            false,
        ),
    ];
    if let Some(mode) = opts.calibration_mode {
        let mode_str = match mode {
            CalibrationMode::Raw => "raw",
            CalibrationMode::Calibrated => "calibrated",
            CalibrationMode::Both => "both",
        };
        rows.push((
            "Calibration protocol".to_string(),
            mode_str.to_string(),
            false,
        ));
    }
    if let Some(run_id) = &report.provenance.run_id {
        rows.push(("Run ID".to_string(), run_id.clone(), true));
    }
    if let Some(split_id) = &report.provenance.split_id {
        rows.push(("Split ID".to_string(), split_id.clone(), true));
    }
    if let Some(sha) = &report.provenance.test_file_sha256 {
        rows.push(("Test file SHA-256".to_string(), sha.clone(), true));
    }
    if !report.provenance.test_item_set_digest.is_empty() {
        rows.push((
            "Test item-set digest".to_string(),
            report.provenance.test_item_set_digest.clone(),
            true,
        ));
    }
    if !report.provenance.test_state_merkle_sha256.is_empty() {
        rows.push((
            "Test Merkle SHA-256".to_string(),
            report.provenance.test_state_merkle_sha256.clone(),
            true,
        ));
    }
    let ci_method_disp = match p.accuracy.ci_method.as_str() {
        "bca" => "BCa",
        other => other,
    };
    let mut stats_parts = Vec::new();
    if let Some(bs) = opts.bootstrap_samples {
        stats_parts.push(format!(
            "{} {ci_method_disp} resamples",
            fmt_count(bs as u64),
        ));
    } else {
        stats_parts.push(format!("{ci_method_disp} intervals"));
    }
    if let Some(perms) = opts.permutations {
        stats_parts.push(format!(
            "{} sign-flip permutations",
            fmt_count(perms as u64)
        ));
    }
    if let Some(alpha) = opts.alpha.filter(|a| a.is_finite()) {
        stats_parts.push(format!("alpha {alpha}"));
    }
    if let Some(seed) = opts.seed {
        stats_parts.push(format!("seed {seed}"));
    }
    stats_parts.push(format!(
        "{} independent {}",
        fmt_count(p.evaluated_units as u64),
        if p.total_groups < p.total_items {
            if p.evaluated_units == 1 {
                "group"
            } else {
                "groups"
            }
        } else if p.evaluated_units == 1 {
            "item"
        } else {
            "items"
        }
    ));
    rows.push((
        "Statistical test".to_string(),
        stats_parts.join(", "),
        false,
    ));

    let mut defer_parts = Vec::new();
    if let Some(target) = opts.target_accuracy.filter(|v| v.is_finite()) {
        defer_parts.push(format!("target accuracy {}", nbsp_pct(target)));
    }
    if let Some(cost) = opts.system2_cost.filter(|v| v.is_finite()) {
        defer_parts.push(format!("System 2 cost ${cost:.4}/item"));
    }
    if !defer_parts.is_empty() {
        rows.push((
            "Deferral settings".to_string(),
            defer_parts.join(", "),
            false,
        ));
    }

    if !report.verdict_reasons.is_empty() {
        let gate = report
            .verdict_reasons
            .iter()
            .map(|r| r.replace(" -> ", " → "))
            .collect::<Vec<_>>()
            .join("; ");
        rows.push(("Verdict gate".to_string(), gate, false));
    }
    let provenance_hashes: Vec<&str> = report
        .provenance
        .warnings
        .iter()
        .filter(|w| !w.starts_with("LEAKAGE OVERRIDDEN:") && parse_conformal_warning(w).is_none())
        .filter(|w| strip_main_body_hashes(w) != w.as_str())
        .map(String::as_str)
        .collect();
    if !provenance_hashes.is_empty() {
        rows.push((
            "Provenance details".to_string(),
            provenance_hashes.join("; "),
            false,
        ));
    }

    let mut out = kv_table(&rows);
    if let Some(cmd) = &opts.command_line
        && !cmd.is_empty()
    {
        let cmd_row = format!(
            "<tr><td>Command</td><td><code>{}</code></td></tr>\n",
            format_cmd_nowrap_flags_html(cmd)
        );
        if let Some(pos) = out.rfind("</tbody>") {
            out.insert_str(pos, &cmd_row);
        } else {
            out = format!("<table class=\"kv\">\n<tbody>\n{cmd_row}</tbody>\n</table>\n");
        }
    }
    out
}

// ============================================================================
// Next-Step & Rerun Commands
// ============================================================================

fn build_rerun_with_examples_cmd(
    report: &PairedExperimentReport,
    opts: &CompareHtmlOptions,
) -> Option<String> {
    let html_path = opts.html_out_path.as_deref()?;
    let mut parts = vec![
        "lemmata".to_string(),
        "compare".to_string(),
        "--paired".to_string(),
    ];
    let base_arg = opts
        .base_arg
        .as_deref()
        .unwrap_or_else(|| checkpoint_cli_arg(&report.base_label));
    parts.push("--base".to_string());
    parts.push(shell_arg(base_arg));

    if opts.candidate_args.is_empty() {
        parts.push("--candidate".to_string());
        parts.push(shell_arg(checkpoint_cli_arg(&report.candidate_label)));
    } else {
        for cand in &opts.candidate_args {
            parts.push("--candidate".to_string());
            parts.push(shell_arg(cand));
        }
    }

    if let Some(sd) = &opts.split_dir {
        parts.push("--split-dir".to_string());
        parts.push(shell_arg(&sd.display().to_string()));
    } else if let Some(tp) = &opts.test_path {
        parts.push("--file".to_string());
        parts.push(shell_arg(&tp.display().to_string()));
        if let Some(cp) = &opts.cal_path {
            parts.push("--cal-file".to_string());
            parts.push(shell_arg(&cp.display().to_string()));
        }
    }
    if let Some(sp) = &opts.schema_path {
        parts.push("--schema".to_string());
        parts.push(shell_arg(&sp.display().to_string()));
    }
    if let Some(mode) = opts.calibration_mode {
        match mode {
            CalibrationMode::Raw => {
                parts.push("--calibration-mode".to_string());
                parts.push("raw".to_string());
            }
            CalibrationMode::Calibrated => {
                parts.push("--calibration-mode".to_string());
                parts.push("calibrated".to_string());
            }
            CalibrationMode::Both => {}
        }
    }
    if report.provenance.leakage_overridden {
        parts.push("--allow-leakage".to_string());
    }
    parts.push("--html-out".to_string());
    parts.push(shell_arg(&html_path.display().to_string()));
    parts.push("--html-examples".to_string());
    Some(parts.join(" "))
}

fn candidate_model_flags(report: &PairedExperimentReport, opts: &CompareHtmlOptions) -> String {
    if let Some(resolved) = opts.candidate_serve_flags.first()
        && !resolved.is_empty()
    {
        return resolved.clone();
    }
    if let Some(cand_raw) = opts.candidate_args.first() {
        let cand = cand_raw.trim();
        let p = Path::new(cand);
        if ConsensusEngine::is_ensemble_file(p)
            || report.candidate_label.starts_with("ensemble:")
            || cand.ends_with(".ensemble.json")
        {
            return format!("--ensemble {}", shell_arg(cand));
        }
        if cand.starts_with("http://")
            || cand.starts_with("https://")
            || cand.starts_with("hf:")
            || cand.contains('+')
        {
            return format!("-c {}", shell_arg(cand));
        }
        let nested = p.join("artifacts");
        let is_adapter_dir = (p.join("adapter_config.json").exists()
            && !p.join("model.safetensors").exists())
            || (nested.join("adapter_config.json").exists()
                && !nested.join("model.safetensors").exists());
        let is_full_model_dir =
            p.join("model.safetensors").exists() || nested.join("model.safetensors").exists();
        if is_full_model_dir {
            return format!("-c {}", shell_arg(cand));
        }
        if is_adapter_dir || report.candidate_label.contains("+ft:") {
            let cand_base = checkpoint_cli_arg(&report.candidate_label);
            let adapter_arg = if nested.join("adapter_config.json").exists()
                && !p.join("adapter_config.json").exists()
            {
                nested.display().to_string()
            } else {
                cand.to_string()
            };
            return format!(
                "-c {} --adapter {}",
                shell_arg(cand_base),
                shell_arg(&adapter_arg)
            );
        }
        return format!("-c {}", shell_arg(cand));
    }
    format!(
        "-c {}",
        shell_arg(checkpoint_cli_arg(&report.candidate_label))
    )
}

fn build_next_commands(report: &PairedExperimentReport, opts: &CompareHtmlOptions) -> Vec<String> {
    let model_flags = candidate_model_flags(report, opts);
    let schema_flag = opts
        .schema_path
        .as_deref()
        .map(|p| format!(" --schema {}", shell_arg(&p.display().to_string())))
        .unwrap_or_default();
    let cal_path = opts
        .cal_path
        .as_deref()
        .map(|p| p.display().to_string())
        .or_else(|| {
            opts.split_dir
                .as_deref()
                .map(|d| d.join("cal.jsonl").display().to_string())
        });
    let test_path = opts
        .test_path
        .as_deref()
        .map(|p| p.display().to_string())
        .or_else(|| {
            opts.split_dir
                .as_deref()
                .map(|d| d.join("test.jsonl").display().to_string())
        });

    let mut cmds = Vec::new();
    match report.verdict {
        ExperimentVerdict::Promote => {
            cmds.push(format!("lemmata serve {model_flags}{schema_flag}"));
            if opts.schema_path.is_some()
                && let Some(cal) = cal_path
            {
                cmds.push(format!(
                    "lemmata defer fit {model_flags} --val-data {}{schema_flag} --html-out defer.html",
                    shell_arg(&cal)
                ));
            }
        }
        ExperimentVerdict::PromoteWithCalibration => {
            let cal_file = cal_path
                .or(test_path)
                .unwrap_or_else(|| "splits/cal.jsonl".to_string());
            cmds.push(format!(
                "lemmata calibrate {model_flags} --file {}{schema_flag}",
                shell_arg(&cal_file)
            ));
            cmds.push(format!("lemmata serve {model_flags}{schema_flag}"));
        }
        ExperimentVerdict::Regressed => {
            if let Some(tp) = test_path {
                cmds.push(format!(
                    "lemmata eval {model_flags} --file {}{schema_flag} --html-out eval.html --html-examples",
                    shell_arg(&tp)
                ));
            } else {
                cmds.push(format!(
                    "lemmata eval {model_flags}{schema_flag} --html-out eval.html --html-examples"
                ));
            }
        }
        ExperimentVerdict::Inconclusive => {
            if let Some(tp) = test_path {
                cmds.push(format!(
                    "lemmata eval {model_flags} --file {}{schema_flag} --html-out eval.html --html-examples",
                    shell_arg(&tp)
                ));
            } else {
                cmds.push("lemmata climb board --html-out climb.html".to_string());
            }
        }
    }
    cmds
}

// ============================================================================
// Formatting Helpers
// ============================================================================

fn finite_opt(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

fn nbsp_pct(share: f64) -> String {
    fmt_pct(share).replace(" %", "\u{00A0}%")
}

fn nbsp_ms(ms: f64) -> String {
    if !ms.is_finite() {
        return DASH.to_string();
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

fn ratio_100_num(share: f64) -> String {
    if !share.is_finite() {
        return DASH.to_string();
    }
    format!("{}", (share.clamp(0.0, 1.0) * 100.0).round() as u32)
}

fn ci_percent_label(confidence: f64) -> String {
    if !confidence.is_finite() || confidence <= 0.0 || confidence >= 1.0 {
        return "95\u{00A0}%".to_string();
    }
    let pct = (confidence * 10_000.0).round() / 100.0;
    if (pct - pct.round()).abs() < 1e-6 {
        format!("{:.0}\u{00A0}%", pct.round())
    } else {
        format!("{pct:.1}\u{00A0}%")
    }
}

fn short_verdict_label(v: ExperimentVerdict) -> &'static str {
    match v {
        ExperimentVerdict::Promote => "Promote",
        ExperimentVerdict::PromoteWithCalibration => "Promote (cal)",
        ExperimentVerdict::Inconclusive => "Hold",
        ExperimentVerdict::Regressed => "Regress",
    }
}

fn best_candidate_index(reports: &[PairedExperimentReport]) -> usize {
    let rank = |v: ExperimentVerdict| -> u8 {
        match v {
            ExperimentVerdict::Promote => 3,
            ExperimentVerdict::PromoteWithCalibration => 2,
            ExperimentVerdict::Inconclusive => 1,
            ExperimentVerdict::Regressed => 0,
        }
    };
    reports
        .iter()
        .enumerate()
        .max_by(|(ia, a), (ib, b)| {
            rank(a.verdict)
                .cmp(&rank(b.verdict))
                .then_with(|| {
                    let fa = finite_opt(a.primary.accuracy.candidate).unwrap_or(-1.0);
                    let fb = finite_opt(b.primary.accuracy.candidate).unwrap_or(-1.0);
                    fa.total_cmp(&fb)
                })
                .then_with(|| ib.cmp(ia))
        })
        .map_or(0, |(i, _)| i)
}

fn format_cmd_nowrap_flags_html(cmd: &str) -> String {
    let mut out = String::with_capacity(cmd.len() + 32);
    for (idx, tok) in cmd.split(' ').enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        if tok.starts_with('-') && tok.len() <= 20 && tok.len() >= 2 {
            let _ = write!(out, "<span class=\"nw\">{}</span>", escape(tok));
        } else {
            out.push_str(&escape(tok));
        }
    }
    out
}

/// Removes trailing parenthesized raw hex digest clauses (e.g. `(0a1a12dc9361 vs 876ef468a71e)`)
/// from main-body provenance warning lines so raw hashes stay inside closed `Settings and fingerprints`.
fn strip_main_body_hashes(w: &str) -> String {
    let trimmed = w.trim();
    let without_dot = trimmed.strip_suffix('.').unwrap_or(trimmed);
    if let Some(body) = without_dot.strip_suffix(')')
        && let Some((head, paren)) = body.rsplit_once(" (")
    {
        let mut saw_hex = false;
        let all_hash_tokens = paren.split_whitespace().all(|tok| {
            let clean_tok = tok.trim_matches(|c: char| matches!(c, ',' | ';' | ':'));
            if clean_tok.eq_ignore_ascii_case("vs") {
                return true;
            }
            let is_hex = clean_tok.len() >= 8 && clean_tok.bytes().all(|b| b.is_ascii_hexdigit());
            if is_hex {
                saw_hex = true;
            }
            is_hex
        });
        if saw_hex && all_hash_tokens {
            let clean_head = head.trim_end();
            if clean_head.ends_with('.') {
                return clean_head.to_string();
            }
            return format!("{clean_head}.");
        }
    }
    w.to_string()
}

fn display_label(label: &str) -> &str {
    if label.trim().is_empty() {
        "(none)"
    } else {
        label
    }
}

fn fmt_p_clause(label: &str, p: f64) -> String {
    let val = fmt_p_value(p);
    if val.starts_with('<') {
        format!("{label} {val}")
    } else {
        format!("{label} = {val}")
    }
}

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
    } else if let Some((org, repo)) = model.split_once('/')
        && !org.is_empty()
        && !repo.is_empty()
        && !repo.contains('/')
        && org
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        repo.to_string()
    } else {
        model.to_string()
    }
}

fn pair_display_name(base_label: &str, candidate_label: &str) -> String {
    let base_short = short_model_name(base_label);
    let cand_short = short_model_name(candidate_label);
    if let Some(stripped) = cand_short.strip_suffix(" (fine-tuned)")
        && stripped == base_short
    {
        return format!("{base_short}, fine-tuned vs base");
    }
    format!("{cand_short} vs {base_short}")
}

fn checkpoint_cli_arg(model: &str) -> &str {
    let stripped = model.strip_prefix("mock:").unwrap_or(model);
    let base = stripped.split_once("+ft:").map_or(stripped, |(b, _)| b);
    let raw = base.split_once('@').map_or(base, |(b, _)| b);
    match raw {
        "convaiinnovations/laya" => "english",
        "convaiinnovations/laya-multilingual" => "multilingual",
        "convaiinnovations/laya-typed-decisions" => "typed-decisions",
        "convaiinnovations/laya-router" => "route",
        "cross-encoder/nli-MiniLM2-L6-H768" => "minilm-nli",
        "MoritzLaurer/ModernBERT-large-zeroshot-v2.0" => "modernbert-zeroshot",
        "MoritzLaurer/deberta-v3-large-zeroshot-v2.0" => "deberta-v3",
        "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli" => "deberta-v3",
        "EuroBERT/EuroBERT-210m" => "eurobert",
        "chandar-lab/NeoBERT" => "neobert",
        "tasksource/ModernBERT-large-nli" => "modernbert-nli",
        other => other,
    }
}

fn split_question_noun(test_path: Option<&Path>) -> &'static str {
    let Some(p) = test_path else {
        return "questions";
    };
    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    if stem.eq_ignore_ascii_case("test") {
        "test questions"
    } else {
        "questions"
    }
}

fn basename(path: &str) -> &str {
    Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(path)
}

fn display_rel_path(path: &Path) -> String {
    let comps: Vec<String> = path
        .components()
        .filter_map(|c| c.as_os_str().to_str().map(String::from))
        .collect();
    if comps.len() >= 2 && path.is_absolute() {
        format!("{}/{}", comps[comps.len() - 2], comps[comps.len() - 1])
    } else {
        path.display().to_string()
    }
}

fn plural(n: usize, singular: &str, plural: &str) -> String {
    format!(
        "{} {}",
        fmt_count(n as u64),
        if n == 1 { singular } else { plural }
    )
}

fn shell_arg(s: &str) -> String {
    if !s.is_empty()
        && s.chars().all(|c| {
            c.is_ascii_alphanumeric() || matches!(c, '/' | '.' | '-' | '_' | ':' | '=' | ',')
        })
    {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

/// Formats an ISO-8601 UTC timestamp (`2026-12-24T14:33:35Z`) as `"24 Dec 2026"`.
fn format_iso_date(iso: &str) -> String {
    let date_part = iso.split('T').next().unwrap_or(iso);
    let mut parts = date_part.split('-');
    let (Some(y), Some(m), Some(d)) = (parts.next(), parts.next(), parts.next()) else {
        return String::new();
    };
    let Ok(day) = d.parse::<u32>() else {
        return String::new();
    };
    let month = match m {
        "01" => "Jan",
        "02" => "Feb",
        "03" => "Mar",
        "04" => "Apr",
        "05" => "May",
        "06" => "Jun",
        "07" => "Jul",
        "08" => "Aug",
        "09" => "Sep",
        "10" => "Oct",
        "11" => "Nov",
        "12" => "Dec",
        _ => return String::new(),
    };
    if y.len() == 4 && y.chars().all(|c| c.is_ascii_digit()) {
        format!("{day} {month} {y}")
    } else {
        String::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_change(id: &str, broken: bool) -> ChangedAnswer {
        ChangedAnswer {
            item_id: id.to_string(),
            question_id: "q".to_string(),
            text: "t".to_string(),
            truth: "a".to_string(),
            base_pred: "a".to_string(),
            base_prob: 0.6,
            candidate_pred: "b".to_string(),
            candidate_prob: 0.8,
            broken,
        }
    }

    #[test]
    fn select_capped_rows_at_cap_one_keeps_regression_first() {
        let rows = vec![mk_change("b1", true), mk_change("f1", false)];
        let kept = select_capped_rows(&rows, 1);
        assert_eq!(kept.len(), 1);
        assert!(kept[0].broken, "cap == 1 must retain a broken regression");
        assert!(select_capped_rows(&rows, 0).is_empty());
    }

    #[test]
    fn checkpoint_cli_arg_strips_mock_ft_and_fingerprint() {
        assert_eq!(
            checkpoint_cli_arg("convaiinnovations/laya-multilingual+ft:ft_run_42"),
            "multilingual"
        );
        assert_eq!(
            checkpoint_cli_arg("convaiinnovations/laya-multilingual+ft:ft_run_42@v2:deadbeef"),
            "multilingual"
        );
        assert_eq!(checkpoint_cli_arg("mock:convaiinnovations/laya"), "english");
        assert_eq!(
            checkpoint_cli_arg("EuroBERT/EuroBERT-210m@v2:abc"),
            "eurobert"
        );
    }
}
