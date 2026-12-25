//! `lemmata climb board` as one standalone offline HTML page, built exclusively on
//! [`crate::ui::html`].
//!
//! Zero custom CSS, zero JavaScript, zero external URLs, strict Content Security Policy, and all
//! untrusted run IDs, model names, paths, and optional user rows escaped through
//! [`crate::ui::html::escape`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Component, Path, PathBuf};

use serde_json::Value;

use crate::engine::climb::{ChampionSlices, ClimbPlan};
use crate::engine::dataset::file_sha256_hex;
use crate::engine::ledger::{self, Constraint, LedgerRecord, Metric, Rates};
use crate::ui::clean;
use crate::ui::html::{
    self, ChartUnit, ExampleRow, LegendKind, LineChart, LineSeries, Page, TableCol, TableRow, Tone,
    TrackBaseStyle, TrackLegendItem, data_table, details_block, escape, example_list,
    examples_included_note, figure, fmt_cost_per_1k, fmt_cost_usd, fmt_count, fmt_ms, fmt_pct,
    fmt_pct_opt, fmt_pts_delta, fmt_ratio_of_100, fmt_score, fmt_score_opt, fmt_secs, ident,
    kv_table, line_chart, metric_glossary, prose, track_legend, track_svg,
};
use crate::ui::progress::{Event, EventKind};

/// Maximum number of user-row mistakes embedded when `--html-examples` is enabled.
const MAX_EXAMPLES: usize = 500;
/// Maximum snippet characters per embedded user row so 500 rows stay well under 2 MB.
const MAX_EXAMPLE_CHARS: usize = 320;
/// Maximum points plotted in the scatter chart so very large ledgers stay legible.
const MAX_SCATTER_POINTS: usize = 48;
/// Maximum grey validation curves plotted alongside the winning blue curve.
const MAX_GREY_CURVES: usize = 12;
/// Maximum number of run fingerprint entries in `Settings and fingerprints` so huge ledgers
/// remain well below the 2 MB page limit.
const MAX_FINGERPRINT_RUNS: usize = 160;

/// Inputs for rendering the `lemmata climb board` HTML page.
pub struct ClimbBoardHtmlOptions<'a> {
    /// Every record read from the ledger (used for exact training spend, individual seed dots,
    /// and excluded/failed attempts in folded details).
    pub all_records: &'a [LedgerRecord],
    /// Exact rows produced by [`ledger::board_rows`] so every number matches `climb board --json`.
    pub board_rows: &'a [LedgerRecord],
    /// Active ranking metric (`--sort` or the plan's objective).
    pub sort: Metric,
    /// Active plan constraints (such as `p95_ms<=45`).
    pub constraints: &'a [Constraint],
    /// Whether `--pareto` filtering was requested.
    pub pareto_only: bool,
    /// Path to the ledger file (for header metadata, artifact lookup, and `Next:` commands).
    pub ledger_path: &'a Path,
    /// Optional path to the climb plan file.
    pub plan_path: Option<&'a Path>,
    /// Loaded climb plan when available on disk.
    pub plan: Option<&'a ClimbPlan>,
    /// Optional slice breakdown for the champion when `--slice-by` was passed.
    pub champion_slices: Option<&'a ChampionSlices>,
    /// Whether `--html-examples` was enabled (off by default for privacy).
    pub include_examples: bool,
}

/// Renders the `lemmata climb board` standalone offline HTML page.
pub fn render_board_html(opts: &ClimbBoardHtmlOptions<'_>) -> String {
    let short_names = short_display_names(opts.board_rows);
    let ranked_indices: Vec<usize> = opts
        .board_rows
        .iter()
        .enumerate()
        .filter(|(_, r)| is_ranked_model(r, opts.sort))
        .map(|(i, _)| i)
        .collect();
    let best_idx = ranked_indices
        .iter()
        .copied()
        .find(|&i| opts.board_rows[i].breaks.is_empty());
    let best_unconstrained_idx = ranked_indices.first().copied();
    let best = best_idx.map(|i| &opts.board_rows[i]);
    let baseline_idx = find_baseline(opts.board_rows, &ranked_indices, best_idx);
    let baseline = baseline_idx.map(|i| &opts.board_rows[i]);
    let baseline_name = baseline_idx.map(|i| short_names[i].as_str());

    let title = match best_idx {
        Some(i) => format!("Climb board: {} | lemmata", short_names[i]),
        None => "Climb board | lemmata".to_string(),
    };
    let kicker_left = match (opts.plan_path, opts.plan) {
        (Some(p), Some(_)) => format!("{} · {}", display_path(p), display_path(opts.ledger_path)),
        _ => display_path(opts.ledger_path),
    };
    let kicker_right = build_kicker_right(opts, best);

    let (verdict_tone, verdict_word, headline) = build_headline(
        opts,
        &short_names,
        &ranked_indices,
        best_idx,
        best_unconstrained_idx,
    );

    let mut page =
        Page::new(title, kicker_left, kicker_right, headline).verdict(verdict_tone, verdict_word);

    // Multi-val-file warning hint
    let val_files = ledger::val_files(opts.board_rows);
    if val_files > 1 {
        page = page.hint(format!(
            "! These runs were scored on {val_files} different validation files; compare only runs from the same split."
        ));
    }

    let lead_note = build_lead_note(
        opts,
        &short_names,
        best_idx,
        best_unconstrained_idx,
        baseline_idx,
    );
    if !lead_note.is_empty() {
        page = page.lead_note(lead_note);
    }

    // Section 1: Accuracy against speed (Pareto scatter) & Validation curves
    let pareto_fig = build_pareto_scatter(
        opts.board_rows,
        &ranked_indices,
        &short_names,
        best_idx,
        baseline_idx,
    );
    let val_curves_fig = build_validation_curves(opts, &ranked_indices, &short_names, best_idx);
    match (pareto_fig, val_curves_fig) {
        (Some(p), Some(v)) => {
            page = page.section(
                "pareto",
                "Accuracy against speed and training steps",
                format!("<div class=\"charts-2\">\n{p}{v}</div>\n"),
            );
        }
        (Some(p), None) => {
            page = page.section(
                "pareto",
                "Accuracy against speed",
                format!("<div class=\"chart-solo\">\n{p}</div>\n"),
            );
        }
        (None, Some(v)) => {
            page = page.section(
                "curves",
                "Validation curves",
                format!("<div class=\"chart-solo\">\n{v}</div>\n"),
            );
        }
        (None, None) => {}
    }

    // Section 2: Seed spread strip & Learning curve over training rows
    let seed_spread = build_seed_spread(opts, &short_names, baseline, baseline_name);
    let seed_shown_idx = seed_spread.as_ref().map(|(i, _)| *i);
    let seed_block = seed_spread.map(|(_, html)| html);
    let lc_fig = build_learning_curve(opts, &ranked_indices, baseline, baseline_name);
    match (seed_block, lc_fig) {
        (Some(s), Some(lc)) => {
            page = page.section(
                "seeds",
                "Seed spread and learning curve",
                format!("<div class=\"charts-2\">\n{s}{lc}</div>\n"),
            );
        }
        (Some(s), None) => {
            page = page.section(
                "seeds",
                "Seed spread",
                format!("<div class=\"chart-solo\">\n{s}</div>\n"),
            );
        }
        (None, Some(lc)) => {
            page = page.section(
                "learning-curve",
                "Learning curve",
                format!("<div class=\"chart-solo\">\n{lc}</div>\n"),
            );
        }
        (None, None) => {}
    }

    // Optional Section 2b: Frozen-embedding probe screening (before GPU fine-tuning)
    let probe_html =
        build_probe_screening_section(opts, &ranked_indices, &short_names, baseline, baseline_name);
    if !probe_html.is_empty() {
        page = page.section("probes", "Frozen-embedding probe screening", probe_html);
    }

    // Optional Section 2c: Named training data variants (shared val/cal/test)
    let variants_html =
        build_data_variants_section(opts, &ranked_indices, &short_names, baseline, baseline_name);
    if !variants_html.is_empty() {
        page = page.section("data-variants", "Data variants", variants_html);
    }

    // Section 3: Frameless runs table (+ separate defer policies table if present)
    let runs_html = build_runs_section(opts, &short_names, best_idx, seed_shown_idx);
    if !runs_html.is_empty() {
        page = page.section("runs", "Runs", runs_html);
    }

    // Optional Section 4: Champion slices (`--slice-by`)
    if let Some(slices) = opts.champion_slices {
        let slices_html = build_slices_section(slices);
        if !slices_html.is_empty() {
            page = page.section("slices", "Champion by slice", slices_html);
        }
    }

    // Optional Section 5: Champion validation mistakes (ONLY when `--html-examples` is enabled)
    if opts.include_examples
        && let Some(champ) = best
    {
        let champ_name = best_idx.map_or(champ.run_id.as_str(), |i| short_names[i].as_str());
        let examples_html = build_examples_section(opts, champ, champ_name);
        if !examples_html.is_empty() {
            page = page.section("examples", "Champion mistakes on val", examples_html);
        }
    }

    // Folded `<details>`: All numbers + Settings and fingerprints
    let all_numbers_html = build_all_numbers_details(opts, &short_names);
    if !all_numbers_html.is_empty() {
        page = page.details("All numbers", all_numbers_html);
    }
    let settings_html = build_settings_details(opts, &short_names);
    if !settings_html.is_empty() {
        page = page.details("Settings and fingerprints", settings_html);
    }

    // `Next:` footer with exact real CLI command(s)
    for cmd in build_next_commands(opts, best, baseline) {
        page = page.next_cmd(cmd);
    }

    page.render()
}

// ============================================================================
// Classification, path guards, and human-readable names
// ============================================================================

/// Returns true only if `s` is a single safe normal path component with no separators or `..`.
fn is_safe_path_component(s: &str) -> bool {
    if s.is_empty() || s == "." || s == ".." || s.contains(['/', '\\', '\0']) {
        return false;
    }
    matches!(
        Path::new(s).components().collect::<Vec<_>>().as_slice(),
        [Component::Normal(_)]
    )
}

fn is_cascade(r: &LedgerRecord) -> bool {
    r.kind == "defer"
        || r.cascade
            .as_ref()
            .and_then(|c| c.effective_accuracy)
            .is_some()
}

fn is_held_out(r: &LedgerRecord) -> bool {
    matches!(r.split_eval.as_str(), "test" | "val_confirm")
}

fn is_in_sample(r: &LedgerRecord) -> bool {
    r.kind == "ensemble" || r.config["weights_fit_on"] == "val"
}

fn is_failed_attempt(r: &LedgerRecord) -> bool {
    matches!(
        r.kind.as_str(),
        "climb_failed" | "climb_interrupted" | "climb_pruned"
    )
}

/// Only scored `val` model runs (matching `ledger::board_rows`'s constraint-check scope) can win.
fn is_ranked_model(r: &LedgerRecord, sort: Metric) -> bool {
    r.split_eval == "val"
        && !is_cascade(r)
        && !is_held_out(r)
        && !is_in_sample(r)
        && !is_failed_attempt(r)
        && (Metric::Accuracy.of(r).is_some_and(f64::is_finite)
            || sort.of(r).is_some_and(f64::is_finite))
}

fn is_stock_baseline(r: &LedgerRecord) -> bool {
    if r.kind == "base" || r.kind == "stock" {
        return true;
    }
    if r.kind == "climb" && r.config["ensemble_of"].is_null() && r.artifact_dir.is_none() {
        return true;
    }
    r.config["candidate"]["eval"].is_string() && r.artifact_dir.is_none() && r.training.is_none()
}

/// Extracts the base model identifier from a run's `model_spec` or `config` so fine-tunes match
/// their own stock baseline rather than an unrelated zero-shot encoder.
fn base_checkpoint_hint(r: &LedgerRecord) -> Option<String> {
    if let Some(cp) = r.config["candidate"]["finetune"]["checkpoint"]
        .as_str()
        .filter(|s| !s.is_empty())
    {
        return Some(cp.to_ascii_lowercase());
    }
    if let Some((base, _)) = r
        .model_spec
        .strip_prefix("mock:")
        .unwrap_or(&r.model_spec)
        .split_once('+')
        && !base.is_empty()
    {
        return Some(base.to_ascii_lowercase());
    }
    None
}

fn find_baseline(
    rows: &[LedgerRecord],
    ranked: &[usize],
    best_idx: Option<usize>,
) -> Option<usize> {
    let best_sha = best_idx.map(|i| rows[i].split_sha256.as_str());
    let best_base = best_idx.and_then(|i| base_checkpoint_hint(&rows[i]));
    let is_candidate = |i: usize| Some(i) != best_idx && is_stock_baseline(&rows[i]);
    let on_same_split =
        |i: usize| best_sha.is_none_or(|sha| sha.is_empty() || rows[i].split_sha256 == sha);

    if let Some(base_hint) = &best_base
        && let Some(found) = ranked.iter().copied().find(|&i| {
            let raw_spec = rows[i]
                .model_spec
                .strip_prefix("mock:")
                .unwrap_or(&rows[i].model_spec);
            is_candidate(i) && on_same_split(i) && raw_spec.to_ascii_lowercase() == *base_hint
        })
    {
        return Some(found);
    }
    if let Some(found) = ranked.iter().copied().find(|&i| {
        is_candidate(i)
            && on_same_split(i)
            && matches!(
                rows[i].config["candidate"]["id"].as_str(),
                Some("stock" | "base")
            )
    }) {
        return Some(found);
    }
    ranked
        .iter()
        .copied()
        .find(|&i| is_candidate(i) && on_same_split(i))
        .or_else(|| ranked.iter().copied().find(|&i| is_candidate(i)))
}

/// Strips trailing 12-hex content-id hash (or `ft_*_<8 hex>`) to make a human-readable short name.
fn strip_run_hash(run_id: &str) -> &str {
    if let Some((prefix, suffix)) = run_id.rsplit_once('_')
        && !prefix.is_empty()
        && suffix.chars().all(|c| c.is_ascii_hexdigit())
        && (suffix.len() == 12 || (prefix.starts_with("ft_") && suffix.len() == 8))
    {
        return prefix;
    }
    run_id
}

fn base_short_name(r: &LedgerRecord) -> String {
    if r.kind == "climb_final" {
        let base = r
            .parent_run_id
            .as_deref()
            .map(strip_run_hash)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| strip_run_hash(&r.run_id));
        return format!("{base} (test)");
    }
    if let Some(cand_id) = r.config["candidate"]["id"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return cand_id.to_string();
    }
    strip_run_hash(&r.run_id).to_string()
}

/// Builds short, hash-free, unique display names for every row in `rows`.
fn short_display_names(rows: &[LedgerRecord]) -> Vec<String> {
    let bases: Vec<String> = rows.iter().map(base_short_name).collect();
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for b in &bases {
        *counts.entry(b.as_str()).or_default() += 1;
    }
    let mut first_pass: Vec<String> = bases
        .iter()
        .zip(rows)
        .map(|(b, r)| {
            if counts.get(b.as_str()).copied().unwrap_or(0) > 1
                && !matches!(r.split_eval.as_str(), "val" | "" | "-")
                && !b.ends_with(&format!("({})", r.split_eval))
            {
                format!("{b} ({})", r.split_eval)
            } else {
                b.clone()
            }
        })
        .collect();

    let mut dup_counts: BTreeMap<String, usize> = BTreeMap::new();
    for name in &first_pass {
        *dup_counts.entry(name.clone()).or_default() += 1;
    }
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    for name in &mut first_pass {
        if dup_counts.get(name).copied().unwrap_or(0) > 1 {
            let n = seen.entry(name.clone()).or_default();
            *n += 1;
            if *n > 1 {
                let _ = write!(name, " #{n}");
            }
        }
    }
    first_pass
}

/// Human-readable kind label for the main Runs table (raw `r.kind` stays in folded `All numbers`).
fn display_kind(r: &LedgerRecord) -> String {
    match r.kind.as_str() {
        "climb" if is_stock_baseline(r) => "stock".to_string(),
        "climb" => "eval".to_string(),
        "climb_final" => "test eval".to_string(),
        "climb_confirm" => "confirm".to_string(),
        "teacher_refresh" => "refresh".to_string(),
        "teacher_round" => "teacher".to_string(),
        "teacher_label" => "label".to_string(),
        other => other.replace('_', " "),
    }
}

/// Formats a constraint string (`p95_ms<=45`) cleanly with spaces and units (`p95 <= 45 ms`).
fn format_constraint_human(raw: &str) -> String {
    let (op, parts) = if let Some(p) = raw.split_once("<=") {
        ("<=", p)
    } else if let Some(p) = raw.split_once(">=") {
        (">=", p)
    } else {
        return raw.to_string();
    };
    let (name, bound_str) = (parts.0.trim(), parts.1.trim());
    let Ok(bound) = bound_str.parse::<f64>() else {
        return raw.to_string();
    };
    if !bound.is_finite() {
        return raw.to_string();
    }
    let fmt_clean = |v: f64| {
        if (v - v.round()).abs() < 1e-6 {
            format!("{:.0}", v.round())
        } else {
            format!("{v:.3}")
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_string()
        }
    };
    match name {
        "p95_ms" | "p95-ms" => format!("p95 {op} {} ms", fmt_clean(bound)),
        "p50_ms" | "p50-ms" => format!("p50 {op} {} ms", fmt_clean(bound)),
        "accuracy" => format!("accuracy {op} {}", fmt_pct(bound)),
        "worst_slice_acc" | "worst-slice-acc" => format!("worst slice acc {op} {}", fmt_pct(bound)),
        "macro_f1" | "macro-f1" => format!("Macro-F1 {op} {}", fmt_clean(bound)),
        "worst_slice_f1" | "worst-slice-f1" => format!("worst slice F1 {op} {}", fmt_clean(bound)),
        "ece" => format!("ECE {op} {}", fmt_clean(bound)),
        "nll" => format!("NLL {op} {}", fmt_clean(bound)),
        "aurc" => format!("AURC {op} {}", fmt_clean(bound)),
        "cost_per_1k_correct" | "cost-per-1k-correct" => {
            format!("Cost / 1k {op} {}", fmt_cost_per_1k(bound))
        }
        _ => format!("{} {op} {}", name.replace('_', " "), fmt_clean(bound)),
    }
}

fn display_path(path: &Path) -> String {
    let s = path.to_string_lossy();
    if s.is_empty() {
        ".".to_string()
    } else {
        s.into_owned()
    }
}

fn format_date_short(records: &[LedgerRecord]) -> Option<String> {
    let ts = records
        .iter()
        .map(|r| r.timestamp_utc.as_str())
        .filter(|s| s.len() >= 10)
        .max()?;
    let year: u32 = ts.get(0..4)?.parse().ok()?;
    let month: usize = ts.get(5..7)?.parse().ok()?;
    let day: u32 = ts.get(8..10)?.parse().ok()?;
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let mon = *MONTHS.get(month.checked_sub(1)?)?;
    Some(format!("{day} {mon} {year}"))
}

// ============================================================================
// Header, headline, and lead note
// ============================================================================

fn build_kicker_right(opts: &ClimbBoardHtmlOptions<'_>, best: Option<&LedgerRecord>) -> String {
    let mut parts = vec!["climb board".to_string()];
    if let Some((items, answers)) = best.and_then(|b| val_split_counts(opts, b)) {
        parts.push(format!(
            "val split ({} items, {} answers)",
            fmt_count(items as u64),
            fmt_count(answers as u64)
        ));
    } else if !opts.board_rows.is_empty() {
        let n = opts.board_rows.len();
        let all_val = opts.board_rows.iter().all(|r| r.split_eval == "val");
        if all_val {
            parts.push(format!(
                "val split ({} run{})",
                fmt_count(n as u64),
                if n == 1 { "" } else { "s" }
            ));
        } else {
            parts.push(format!(
                "{} run{}",
                fmt_count(n as u64),
                if n == 1 { "" } else { "s" }
            ));
        }
    }
    if let Some(date) =
        format_date_short(opts.board_rows).or_else(|| format_date_short(opts.all_records))
    {
        parts.push(date);
    }
    parts.join(" · ")
}

fn build_headline(
    opts: &ClimbBoardHtmlOptions<'_>,
    short_names: &[String],
    ranked_indices: &[usize],
    best_idx: Option<usize>,
    best_unconstrained_idx: Option<usize>,
) -> (Tone, String, String) {
    if let Some(i) = best_idx {
        let best = &opts.board_rows[i];
        let name = &short_names[i];
        let verdict = format!("Best: {name}.");
        let acc = Metric::Accuracy
            .of(best)
            .filter(|v| v.is_finite() && (0.0..=1.0).contains(v));
        let p95 = Metric::P95Ms
            .of(best)
            .filter(|v| v.is_finite() && *v >= 0.0);
        let train_usd = best
            .training
            .as_ref()
            .map(|t| t.estimated_train_cost_usd)
            .filter(|v| v.is_finite() && *v > 0.0);
        let cost_1k = Metric::CostPer1kCorrect
            .of(best)
            .filter(|v| v.is_finite() && *v >= 0.0);
        let seed_note = best
            .seeds
            .as_ref()
            .filter(|s| s.run_ids.len() > 1)
            .map(|s| format!(" across {} seeds", s.run_ids.len()))
            .unwrap_or_default();

        let mut sentence = if opts.sort == Metric::Accuracy {
            match acc {
                Some(a) => format!(
                    "It answers {} validation questions right{seed_note}",
                    fmt_ratio_of_100(a)
                ),
                None => format!("It ranks first on validation{seed_note}"),
            }
        } else {
            let lead_val = opts
                .sort
                .of(best)
                .filter(|v| v.is_finite())
                .map(|v| format_metric_main(opts.sort, v));
            match (lead_val, acc) {
                (Some(val), Some(a)) => format!(
                    "It leads on {} at {val} ({} right){seed_note}",
                    metric_display_name(opts.sort),
                    fmt_ratio_of_100(a)
                ),
                (Some(val), None) => format!(
                    "It leads on {} at {val}{seed_note}",
                    metric_display_name(opts.sort)
                ),
                (None, Some(a)) => format!(
                    "It answers {} validation questions right{seed_note}",
                    fmt_ratio_of_100(a)
                ),
                (None, None) => format!("It ranks first on validation{seed_note}"),
            }
        };

        // Use rounded whole-ms summary in the headline so the exact decimal appears once in Runs.
        if let Some(ms) = p95 {
            if ms < 1.0 {
                sentence.push_str(" at under 1 ms per row");
            } else {
                let _ = write!(sentence, " at {:.0} ms per row", ms.round());
            }
        }
        if let Some(usd) = train_usd {
            if usd < 0.01 {
                sentence.push_str(", for less than a cent of training");
            }
        } else if let Some(c1k) = cost_1k
            && c1k < 0.01
        {
            sentence.push_str(", for less than a cent per 1,000 right answers");
        }
        sentence.push('.');
        return (Tone::Good, verdict, sentence);
    }

    // Handle both normal and `--pareto` boards where every scored val run broke constraints.
    if !opts.constraints.is_empty() {
        let broken_n = if !ranked_indices.is_empty() {
            ranked_indices.len()
        } else if opts.pareto_only {
            opts.all_records
                .iter()
                .filter(|r| is_ranked_model(r, opts.sort))
                .count()
        } else {
            0
        };
        if broken_n > 0 {
            let c_list: Vec<String> = opts
                .constraints
                .iter()
                .map(|c| format_constraint_human(&c.to_string()))
                .collect();
            let subject = if broken_n == 1 {
                "The 1 scored run".to_string()
            } else {
                format!("All {broken_n} scored runs")
            };
            let sentence = match best_unconstrained_idx {
                Some(i) => format!(
                    "{subject} broke the plan constraints ({}). Highest unconstrained: {}.",
                    c_list.join(", "),
                    short_names[i]
                ),
                None => format!(
                    "{subject} broke the plan constraints ({}).",
                    c_list.join(", ")
                ),
            };
            return (
                Tone::Warn,
                "No run meets constraints.".to_string(),
                sentence,
            );
        }
    }

    (
        Tone::Warn,
        "No scored runs yet.".to_string(),
        "The ledger has no scored validation runs to rank yet.".to_string(),
    )
}

fn build_lead_note(
    opts: &ClimbBoardHtmlOptions<'_>,
    short_names: &[String],
    best_idx: Option<usize>,
    best_unconstrained_idx: Option<usize>,
    baseline_idx: Option<usize>,
) -> String {
    let mut parts = Vec::new();
    let (ft_runs, spent_usd) = billed_spend(opts.all_records);
    if ft_runs > 0 {
        parts.push(format!(
            "Total training spend: {} across {} fine-tune{}.",
            fmt_cost_usd(spent_usd),
            fmt_count(ft_runs as u64),
            if ft_runs == 1 { "" } else { "s" }
        ));
    }

    if opts.pareto_only {
        parts.push("Showing Pareto-optimal feasible runs only (--pareto).".to_string());
    }

    let broken_count = opts
        .board_rows
        .iter()
        .filter(|r| !r.breaks.is_empty())
        .count();
    if broken_count > 0 && best_idx.is_some() {
        parts.push(format!(
            "{} run{} broke plan constraints and could not win.",
            fmt_count(broken_count as u64),
            if broken_count == 1 { "" } else { "s" }
        ));
    } else if best_idx.is_none()
        && broken_count > 1
        && let Some(i) = best_unconstrained_idx
    {
        let r = &opts.board_rows[i];
        if !r.breaks.is_empty() {
            let formatted: Vec<String> = r
                .breaks
                .iter()
                .map(|b| format_constraint_human(b))
                .collect();
            parts.push(format!(
                "{} broke {}.",
                short_names[i],
                formatted.join(", ")
            ));
        }
    }

    // Locked test result: avoid repeating exact test accuracy when the test row is in Runs below.
    if let Some(i) = best_idx {
        let best = &opts.board_rows[i];
        let best_name = &short_names[i];
        let in_board = opts.board_rows.iter().any(|r| {
            r.kind == "climb_final" && r.parent_run_id.as_deref() == Some(best.run_id.as_str())
        });
        let final_rec = opts
            .board_rows
            .iter()
            .chain(opts.all_records.iter())
            .rev()
            .find(|r| {
                r.kind == "climb_final" && r.parent_run_id.as_deref() == Some(best.run_id.as_str())
            });
        if let Some(fin) = final_rec {
            let base_lbl = fin.config["base"]
                .as_str()
                .map(|rid| {
                    opts.board_rows
                        .iter()
                        .position(|r| r.run_id == rid)
                        .map_or_else(
                            || strip_run_hash(rid).to_string(),
                            |pos| short_names[pos].clone(),
                        )
                })
                .or_else(|| baseline_idx.map(|bi| short_names[bi].clone()))
                .unwrap_or_else(|| "baseline".to_string());
            let delta = fin.config["accuracy_delta"]
                .as_f64()
                .filter(|v| v.is_finite());
            match (in_board, delta, fin.metrics.accuracy.filter(|v| v.is_finite())) {
                (true, Some(d), _) => parts.push(format!(
                    "On the locked test split, {best_name} improves by {} over {base_lbl} (test row below).",
                    fmt_pts_delta(d)
                )),
                (false, Some(d), Some(acc)) => parts.push(format!(
                    "On the locked test split, {best_name} reaches {} ({} over {base_lbl}).",
                    fmt_pct(acc),
                    fmt_pts_delta(d)
                )),
                (false, None, Some(acc)) => parts.push(format!(
                    "On the locked test split, {best_name} reaches {}.",
                    fmt_pct(acc)
                )),
                _ => {}
            }
        }
    }

    parts.join(" ")
}

fn billed_spend(records: &[LedgerRecord]) -> (usize, f64) {
    let runs: BTreeSet<&str> = ledger::billed(records)
        .map(LedgerRecord::trained_run)
        .collect();
    let spent = ledger::billed(records)
        .filter_map(|r| r.training.as_ref())
        .map(|t| t.estimated_train_cost_usd)
        .filter(|v| v.is_finite())
        .fold(0.0, |acc, x| acc + x);
    (runs.len(), spent)
}

// ============================================================================
// Pareto scatter chart (collision-free two-colour SVG using `ui::html` classes)
// ============================================================================

fn has_rtl(s: &str) -> bool {
    s.chars().any(|c| {
        matches!(
            c,
            '\u{0590}'..='\u{08FF}' | '\u{FB1D}'..='\u{FDFF}' | '\u{FE70}'..='\u{FEFF}'
        )
    })
}

/// Escapes an identifier with `<wbr/>` break hints via [`html::ident`] and isolates RTL segments
/// in `<bdi>` so mixed RTL+ASCII names never scramble.
fn ident_bidi(s: &str) -> String {
    if !has_rtl(s) {
        return ident(s);
    }
    if let Some((head, tail)) = s.rsplit_once('_')
        && has_rtl(head)
        && !tail.is_empty()
        && tail.bytes().all(|b| b.is_ascii_alphanumeric())
    {
        return format!("<bdi>{}</bdi>_<wbr/>{}", ident(head), ident(tail));
    }
    format!("<bdi>{}</bdi>", ident(s))
}

fn svg_char_w(c: char) -> f64 {
    match c {
        '\u{200e}' | '\u{200f}' => 0.0,
        '\u{1100}'.. => 12.5,
        c if c.is_uppercase() => 8.2,
        _ => 6.8,
    }
}

fn svg_text_w(s: &str) -> f64 {
    s.chars().map(svg_char_w).sum()
}

fn fit_svg_label(s: &str, max_px: f64) -> String {
    let cleaned = clean(s);
    if max_px <= 14.0 || cleaned.is_empty() {
        return String::new();
    }
    if svg_text_w(&cleaned) <= max_px {
        return cleaned;
    }
    let budget = (max_px - svg_char_w('…')).max(0.0);
    let mut out = String::new();
    let mut used = 0.0;
    for ch in cleaned.chars() {
        let cw = svg_char_w(ch);
        if used + cw > budget {
            break;
        }
        out.push(ch);
        used += cw;
    }
    while out.ends_with(' ') {
        out.pop();
    }
    if out.is_empty() {
        return String::new();
    }
    out.push('…');
    if has_rtl(&out) {
        out.push('\u{200f}');
    }
    out
}

fn boxes_overlap(a: [f64; 4], list: &[[f64; 4]]) -> bool {
    list.iter()
        .any(|b| a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3])
}

/// Computes nice ascending tick values from `0.0` covering `max_val` for a non-negative axis.
fn nice_ticks_from_zero(max_val: f64, target_intervals: usize) -> (Vec<f64>, f64) {
    let hi = if max_val.is_finite() && max_val > 0.0 {
        max_val
    } else {
        1.0
    };
    let rough = hi / (target_intervals.max(2) as f64);
    let power = 10f64.powf(rough.log10().floor());
    let step = [1.0, 2.0, 2.5, 5.0]
        .into_iter()
        .map(|m| m * power)
        .find(|s| *s >= rough * 0.999)
        .unwrap_or(10.0 * power);
    let count = ((hi / step - 1e-6).ceil().max(1.0) as u32).min(8);
    let ticks: Vec<f64> = (0..=count).map(|i| f64::from(i) * step).collect();
    let top = *ticks.last().unwrap_or(&hi);
    (ticks, top)
}

fn format_ms_tick(v: f64, step: f64, is_end: bool) -> String {
    let decimals = (-step.log10() - 1e-9).ceil().max(0.0) as usize;
    let num = if decimals == 0 {
        fmt_count(v.round().max(0.0) as u64)
    } else {
        format!("{v:.decimals$}")
    };
    if is_end { format!("{num} ms") } else { num }
}

fn build_pareto_scatter(
    rows: &[LedgerRecord],
    ranked_indices: &[usize],
    short_names: &[String],
    best_idx: Option<usize>,
    baseline_idx: Option<usize>,
) -> Option<String> {
    let mut plotted: Vec<(usize, f64, f64)> = ranked_indices
        .iter()
        .copied()
        .filter_map(|i| {
            let x = Metric::P95Ms
                .of(&rows[i])
                .filter(|v| v.is_finite() && *v >= 0.0)?;
            let y = Metric::Accuracy
                .of(&rows[i])
                .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))?;
            Some((i, x, y))
        })
        .collect();
    if plotted.is_empty() {
        return None;
    }

    // 2D upper-left Pareto frontier over feasible runs (lower p95_ms, higher accuracy).
    let mut feasible: Vec<(usize, f64, f64)> = plotted
        .iter()
        .copied()
        .filter(|(i, _, _)| rows[*i].breaks.is_empty())
        .collect();
    feasible.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.2.total_cmp(&a.2)));
    let mut frontier_indices: Vec<usize> = Vec::new();
    let mut frontier_pts: Vec<(f64, f64)> = Vec::new();
    let mut best_y = f64::NEG_INFINITY;
    for (i, x, y) in feasible {
        if y > best_y + 1e-9 {
            best_y = y;
            frontier_indices.push(i);
            frontier_pts.push((x, y));
        }
    }

    if plotted.len() > MAX_SCATTER_POINTS {
        let must_keep: BTreeSet<usize> = best_idx
            .into_iter()
            .chain(baseline_idx)
            .chain(frontier_indices.iter().copied())
            .collect();
        let mut kept: Vec<(usize, f64, f64)> = plotted
            .iter()
            .copied()
            .filter(|(i, _, _)| must_keep.contains(i))
            .collect();
        for item in &plotted {
            if kept.len() >= MAX_SCATTER_POINTS {
                break;
            }
            if !must_keep.contains(&item.0) {
                kept.push(*item);
            }
        }
        plotted = kept;
    }

    let frontier_set: BTreeSet<usize> = frontier_indices.iter().copied().collect();
    let is_lc_subrun = |i: usize| rows[i].config["learning_curve"].as_bool().unwrap_or(false);

    // Label priority order: winning blue dot, baseline ring, other Pareto points, other
    // non-learning-curve points, then isolated learning-curve sub-runs last.
    let mut ordered: Vec<(usize, f64, f64)> = Vec::with_capacity(plotted.len());
    let mut take_matching = |pred: &dyn Fn(usize) -> bool| {
        let mut rest = Vec::with_capacity(plotted.len());
        for item in plotted.drain(..) {
            if pred(item.0) {
                ordered.push(item);
            } else {
                rest.push(item);
            }
        }
        plotted = rest;
    };
    take_matching(&|i| Some(i) == best_idx);
    take_matching(&|i| Some(i) == baseline_idx);
    take_matching(&|i| frontier_set.contains(&i));
    take_matching(&|i| !is_lc_subrun(i));
    ordered.extend(plotted);

    let (width, height, left, right, top, bottom) = (400.0_f64, 222.0, 52.0, 384.0, 26.0, 176.0);
    let max_x = ordered
        .iter()
        .map(|&(_, x, _)| x)
        .fold(0.0_f64, f64::max)
        .max(1.0);
    let (x_ticks, x_hi) = nice_ticks_from_zero(max_x, 3);
    let x_step = if x_ticks.len() >= 2 {
        x_ticks[1] - x_ticks[0]
    } else {
        1.0
    };
    let to_x = |x: f64| left + (x / x_hi).clamp(0.0, 1.0) * (right - left);
    let to_y = |y: f64| bottom - y.clamp(0.0, 1.0) * (bottom - top);

    let aria_parts: Vec<String> = ordered
        .iter()
        .take(8)
        .map(|&(i, x, y)| format!("{} reaches {} at {}", short_names[i], fmt_pct(y), fmt_ms(x)))
        .collect();
    let aria_label = format!(
        "Accuracy against p95 latency per row across {} runs: {}.",
        ordered.len(),
        aria_parts.join("; ")
    );

    let mut svg = format!(
        "<svg class=\"chart\" viewBox=\"0 0 {width:.0} {height:.0}\" role=\"img\" aria-label=\"{}\">\n",
        escape(&aria_label)
    );
    let mut grid_ys: Vec<f64> = Vec::with_capacity(5);
    for (idx, lbl) in ["0 %", "25", "50", "75", "100 %"].iter().enumerate() {
        let py = to_y(idx as f64 * 0.25);
        grid_ys.push(py);
        let cls = if idx == 0 { "axis-line" } else { "grid-line" };
        let _ = writeln!(
            svg,
            "<line x1=\"{left:.1}\" y1=\"{py:.1}\" x2=\"{right:.1}\" y2=\"{py:.1}\" class=\"{cls}\"/>"
        );
        let _ = writeln!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"12\" text-anchor=\"end\">{lbl}</text>",
            left - 8.0,
            py + 4.0
        );
    }

    let xn = x_ticks.len();
    let last_lbl = x_ticks
        .last()
        .map(|&v| format_ms_tick(v, x_step, true))
        .unwrap_or_default();
    let last_tick_left = right - svg_text_w(&last_lbl);
    let mut last_x_end = -1e9_f64;
    for (idx, &v) in x_ticks.iter().enumerate() {
        let px = to_x(v);
        let lbl = format_ms_tick(v, x_step, idx == 0 || idx + 1 == xn);
        let w = svg_text_w(&lbl);
        let (anchor, lx, rx) = if idx == 0 {
            ("start", px, px + w)
        } else if idx + 1 == xn {
            ("end", px - w, px)
        } else {
            ("middle", px - w / 2.0, px + w / 2.0)
        };
        let fits = if idx == 0 {
            rx <= right
        } else if idx + 1 == xn {
            lx >= left && lx > last_x_end + 8.0
        } else {
            lx > last_x_end + 10.0 && rx < last_tick_left - 10.0
        };
        if fits {
            let _ = writeln!(
                svg,
                "<text x=\"{px:.1}\" y=\"{:.1}\" font-size=\"12\" text-anchor=\"{anchor}\">{}</text>",
                bottom + 20.0,
                escape(&lbl)
            );
            last_x_end = rx;
        }
    }
    let _ = writeln!(
        svg,
        "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"12\" text-anchor=\"middle\">p95 latency per row</text>",
        (left + right) / 2.0,
        height - 6.0
    );

    let frontier_px: Vec<(f64, f64)> = frontier_pts
        .iter()
        .map(|&(x, y)| (to_x(x), to_y(y)))
        .collect();
    if frontier_px.len() >= 2 {
        let pts: Vec<String> = frontier_px
            .iter()
            .map(|(px, py)| format!("{px:.1},{py:.1}"))
            .collect();
        let _ = writeln!(
            svg,
            "<polyline class=\"pareto-line\" points=\"{}\"/>",
            pts.join(" ")
        );
    }

    // Paint grey dots and baseline ring first, then winning blue dot LAST so blue always sits on top.
    let mut dot_coords: Vec<(usize, f64, f64, f64)> = Vec::with_capacity(ordered.len());
    let mut dot_boxes: Vec<[f64; 4]> = Vec::with_capacity(ordered.len());
    for &(i, x, y) in ordered
        .iter()
        .filter(|&&(i, _, _)| Some(i) != best_idx)
        .chain(ordered.iter().filter(|&&(i, _, _)| Some(i) == best_idx))
    {
        let (px, py) = (to_x(x), to_y(y));
        let (cls, r) = if Some(i) == best_idx {
            ("dot-new", 5.5_f64)
        } else if Some(i) == baseline_idx {
            ("ring-base", 5.0_f64)
        } else {
            ("dot-base", 4.5_f64)
        };
        let tip = format!("{}: {} at {}", short_names[i], fmt_pct(y), fmt_ms(x));
        let _ = writeln!(
            svg,
            "<circle cx=\"{px:.1}\" cy=\"{py:.1}\" r=\"{r:.1}\" class=\"{cls}\"><title>{}</title></circle>",
            escape(&tip)
        );
        dot_coords.push((i, px, py, r));
        dot_boxes.push([px - r - 2.5, py - r - 2.5, px + r + 2.5, py + r + 2.5]);
    }

    let hits_frontier = |area: [f64; 4]| -> bool {
        frontier_px.windows(2).any(|seg| {
            let ((x1, y1), (x2, y2)) = (seg[0], seg[1]);
            (0..=32).any(|k| {
                let t = f64::from(k) / 32.0;
                let x = x1 + (x2 - x1) * t;
                let y = y1 + (y2 - y1) * t;
                x >= area[0] - 3.0 && x <= area[2] + 3.0 && y >= area[1] - 3.0 && y <= area[3] + 3.0
            })
        })
    };

    // Place clean, strictly adjacent labels in priority order. Never cross the Pareto line and
    // never let a label drift away from its own dot to sit beside a neighbor.
    let mut text_taken: Vec<[f64; 4]> = Vec::new();
    for &(i, x, y) in &ordered {
        let is_key = Some(i) == best_idx || Some(i) == baseline_idx || frontier_set.contains(&i);
        let (px, py) = (to_x(x), to_y(y));
        let r = if Some(i) == best_idx {
            5.5_f64
        } else if Some(i) == baseline_idx {
            5.0_f64
        } else {
            4.5_f64
        };
        // Skip dominated learning-curve sub-runs unless widely isolated from all other dots
        // (they remain visible as dots with hover tooltips and have their own Learning Curve chart).
        if !is_key && is_lc_subrun(i) {
            let min_dist = dot_coords
                .iter()
                .filter(|&&(j, _, _, _)| j != i)
                .map(|&(_, ox, oy, _)| {
                    let (dx, dy) = (px - ox, py - oy);
                    (dx * dx + dy * dy).sqrt()
                })
                .fold(f64::INFINITY, f64::min);
            if min_dist < 28.0 {
                continue;
            }
        }

        let lbl_cls = if Some(i) == best_idx {
            " class=\"lbl-ink\""
        } else {
            ""
        };
        let widths: &[f64] = if is_key {
            &[138.0, 108.0, 84.0]
        } else {
            &[124.0, 96.0]
        };
        let mut chosen: Option<(f64, f64, &'static str, [f64; 4], String)> = None;
        for &max_px in widths {
            let fitted = fit_svg_label(&short_names[i], max_px);
            if fitted.is_empty() {
                continue;
            }
            let w = svg_text_w(&fitted);
            // Strictly adjacent positions around `(px, py)` so every label belongs unambiguously
            // to its own dot. Keep right-aligned above/below fallbacks for points near edges.
            let mut candidates: Vec<(f64, f64, &'static str, f64, f64)> = vec![
                // Directly above (centered, right-anchored for right-edge points, left-anchored for left-edge)
                (px, py - r - 6.0, "middle", px - w / 2.0, px + w / 2.0),
                (
                    (px + r).min(right - 2.0),
                    py - r - 6.0,
                    "end",
                    (px + r).min(right - 2.0) - w,
                    (px + r).min(right - 2.0),
                ),
                (
                    (px - r).max(left + 2.0),
                    py - r - 6.0,
                    "start",
                    (px - r).max(left + 2.0),
                    (px - r).max(left + 2.0) + w,
                ),
                // Upper-left / upper-right (clears incoming lower-left Pareto segments cleanly)
                (
                    px - r - 6.0,
                    py - 2.0,
                    "end",
                    px - r - 6.0 - w,
                    px - r - 6.0,
                ),
                (
                    px + r + 6.0,
                    py - 2.0,
                    "start",
                    px + r + 6.0,
                    px + r + 6.0 + w,
                ),
                // Direct left / right
                (
                    px - r - 6.0,
                    py + 4.0,
                    "end",
                    px - r - 6.0 - w,
                    px - r - 6.0,
                ),
                (
                    px + r + 6.0,
                    py + 4.0,
                    "start",
                    px + r + 6.0,
                    px + r + 6.0 + w,
                ),
                // Directly below (centered, left/right edge variants)
                (px, py + r + 14.0, "middle", px - w / 2.0, px + w / 2.0),
                (
                    (px - r).max(left + 2.0),
                    py + r + 14.0,
                    "start",
                    (px - r).max(left + 2.0),
                    (px - r).max(left + 2.0) + w,
                ),
                (
                    (px + r).min(right - 2.0),
                    py + r + 14.0,
                    "end",
                    (px + r).min(right - 2.0) - w,
                    (px + r).min(right - 2.0),
                ),
            ];
            if is_key {
                // Slightly wider diagonal offsets for key/Pareto points when stacked tightly.
                candidates.extend([
                    (
                        px - r - 8.0,
                        py - r - 2.0,
                        "end",
                        px - r - 8.0 - w,
                        px - r - 8.0,
                    ),
                    (
                        px + r + 8.0,
                        py - r - 2.0,
                        "start",
                        px + r + 8.0,
                        px + r + 8.0 + w,
                    ),
                    (
                        px + r + 8.0,
                        py + r + 10.0,
                        "start",
                        px + r + 8.0,
                        px + r + 8.0 + w,
                    ),
                ]);
            }

            let mut best_slot: Option<(i32, f64, f64, &'static str, [f64; 4])> = None;
            for (rank_idx, &(tx, ty, anchor, lx, rx)) in candidates.iter().enumerate() {
                if lx < left + 2.0 || rx > right - 2.0 || ty < top + 9.0 || ty > bottom - 3.0 {
                    continue;
                }
                let raw_box = [lx, ty - 10.0, rx, ty + 2.0];
                let lbl_box = [lx - 3.5, ty - 12.0, rx + 3.5, ty + 4.5];
                if boxes_overlap(raw_box, &dot_boxes)
                    || boxes_overlap(lbl_box, &text_taken)
                    || hits_frontier(raw_box)
                {
                    continue;
                }
                // For dominated non-key dots, ensure the label is closer to its own dot than to
                // any other dot so it is never visually misattributed to a neighbor.
                if !is_key {
                    let cx = (lx + rx) * 0.5;
                    let cy = ty - 4.0;
                    let (dx, dy) = (cx - px, cy - py);
                    let own_d = (dx * dx + dy * dy).sqrt();
                    let nearer_other = dot_coords.iter().any(|&(j, ox, oy, _)| {
                        if j == i {
                            return false;
                        }
                        let (odx, ody) = (cx - ox, cy - oy);
                        (odx * odx + ody * ody).sqrt() + 2.0 < own_d
                    });
                    if nearer_other {
                        continue;
                    }
                }
                // Mild preference against sitting squarely on an interior horizontal gridline.
                let on_grid = grid_ys
                    .iter()
                    .skip(1)
                    .take(3)
                    .any(|&gy| gy >= ty - 9.0 && gy <= ty + 1.0);
                let score = (rank_idx as i32) + if on_grid { 4 } else { 0 };
                if best_slot.as_ref().is_none_or(|b| score < b.0) {
                    best_slot = Some((score, tx, ty, anchor, lbl_box));
                }
            }
            if let Some((_, tx, ty, anchor, lbl_box)) = best_slot {
                chosen = Some((tx, ty, anchor, lbl_box, fitted));
                break;
            }
        }
        if let Some((tx, ty, anchor, lbl_box, fitted)) = chosen {
            let _ = writeln!(
                svg,
                "<text x=\"{tx:.1}\" y=\"{ty:.1}\" font-size=\"12\" text-anchor=\"{anchor}\"{lbl_cls}>{}</text>",
                escape(&fitted)
            );
            text_taken.push(lbl_box);
        }
    }
    svg.push_str("</svg>");

    let has_broken = ordered.iter().any(|(i, _, _)| !rows[*i].breaks.is_empty());
    let mut cap_rest = if frontier_indices.len() >= 2 {
        let fastest = frontier_indices[0];
        let accurate = *frontier_indices.last().unwrap();
        format!(
            "Dashed blue line marks the Pareto frontier: {} when low latency matters, {} for highest accuracy.",
            short_names[fastest], short_names[accurate]
        )
    } else if let Some(&only) = frontier_indices.first() {
        format!(
            "{} leads on both accuracy and latency among feasible runs.",
            short_names[only]
        )
    } else {
        "All plotted runs broke plan constraints and appear in grey.".to_string()
    };
    if has_broken && !frontier_indices.is_empty() {
        cap_rest.push_str(" Constraint-breaking and dominated runs appear in grey.");
    }
    Some(figure(&svg, "Accuracy against time per row.", &cap_rest))
}

// ============================================================================
// Validation curves (`html::line_chart`) from run artifacts
// ============================================================================

fn resolve_artifact_dir(
    r: &LedgerRecord,
    ledger_path: &Path,
    plan_path: Option<&Path>,
) -> Option<PathBuf> {
    let ledger_dir = ledger_path.parent().filter(|p| !p.as_os_str().is_empty());
    let ledger_root = ledger_dir
        .and_then(|d| d.parent())
        .filter(|p| !p.as_os_str().is_empty());
    let plan_dir = plan_path
        .and_then(Path::parent)
        .filter(|p| !p.as_os_str().is_empty());

    let mut candidates = Vec::new();
    if let Some(art) = &r.artifact_dir {
        let has_parent_dir = art.components().any(|c| matches!(c, Component::ParentDir));
        if !has_parent_dir {
            candidates.push(art.clone());
            if art.is_relative() {
                if let Some(d) = plan_dir {
                    candidates.push(d.join(art));
                }
                if let Some(d) = ledger_dir {
                    candidates.push(d.join(art));
                }
                if let Some(d) = ledger_root {
                    candidates.push(d.join(art));
                }
            }
        }
    }
    if let Some(d) = ledger_dir
        && is_safe_path_component(&r.run_id)
    {
        candidates.push(d.join("climb").join(&r.run_id).join("artifacts"));
    }
    candidates.into_iter().find(|p| p.is_dir())
}

fn read_validation_curve(artifact_dir: &Path) -> Option<Vec<(f64, f64)>> {
    let mut by_step: BTreeMap<u64, f64> = BTreeMap::new();

    if let Ok(text) = std::fs::read_to_string(artifact_dir.join("training_manifest.json"))
        && let Ok(v) = serde_json::from_str::<Value>(&text)
        && let Some(acc) = v["results"]["val_pre_train"]["accuracy"].as_f64()
        && acc.is_finite()
        && (0.0..=1.0).contains(&acc)
    {
        by_step.insert(0, acc);
    }

    if let Ok(text) = std::fs::read_to_string(artifact_dir.join("metrics_history.jsonl")) {
        for line in text.lines() {
            let Ok(v) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            let Some(step) = v["step"].as_u64() else {
                continue;
            };
            let Some(acc) = v["val_accuracy"]
                .as_f64()
                .or_else(|| v["val_acc"].as_f64())
                .filter(|x| x.is_finite() && (0.0..=1.0).contains(x))
            else {
                continue;
            };
            by_step.insert(step, acc);
        }
    }

    if let Ok(text) = std::fs::read_to_string(artifact_dir.join("events.jsonl")) {
        for line in text.lines() {
            let Some(ev) = Event::parse(line) else {
                continue;
            };
            if ev.kind == EventKind::Eval
                && let (Some(step), Some(acc)) = (ev.step, ev.val_acc)
                && acc.is_finite()
                && (0.0..=1.0).contains(&acc)
            {
                by_step.entry(step).or_insert(acc);
            }
        }
    }

    if by_step.len() < 2 {
        return None;
    }
    Some(by_step.into_iter().map(|(s, a)| (s as f64, a)).collect())
}

fn build_validation_curves(
    opts: &ClimbBoardHtmlOptions<'_>,
    ranked_indices: &[usize],
    short_names: &[String],
    best_idx: Option<usize>,
) -> Option<String> {
    let mut curves: Vec<(usize, Vec<(f64, f64)>)> = Vec::new();
    for &i in ranked_indices {
        let r = &opts.board_rows[i];
        let Some(art) = resolve_artifact_dir(r, opts.ledger_path, opts.plan_path) else {
            continue;
        };
        if let Some(pts) = read_validation_curve(&art) {
            curves.push((i, pts));
        }
    }
    if curves.is_empty() {
        return None;
    }

    let mut grey_curves: Vec<(usize, Vec<(f64, f64)>)> = Vec::new();
    let mut best_curve: Option<(usize, Vec<(f64, f64)>)> = None;
    for item in curves {
        if Some(item.0) == best_idx {
            best_curve = Some(item);
        } else if grey_curves.len() < MAX_GREY_CURVES {
            grey_curves.push(item);
        }
    }

    let total_curves = grey_curves.len() + usize::from(best_curve.is_some());
    let max_step = grey_curves
        .iter()
        .chain(best_curve.iter())
        .flat_map(|(_, pts)| pts.iter().map(|p| p.0))
        .fold(1.0_f64, f64::max);

    // Put the legend cleanly in the caption/legend rather than right-margin SVG labels so the
    // plot fills the exact same `400 x 222` frame as the Pareto scatter with zero leader lines.
    let mut series: Vec<LineSeries> = Vec::with_capacity(total_curves);
    for (_, pts) in &grey_curves {
        series.push(LineSeries {
            name: String::new(),
            points: pts.clone(),
            highlight: false,
            dashed: false,
            show_dots: false,
        });
    }
    if let Some((_, pts)) = &best_curve {
        series.push(LineSeries {
            name: String::new(),
            points: pts.clone(),
            highlight: true,
            dashed: false,
            show_dots: false,
        });
    }

    let aria_label = match &best_curve {
        Some((i, pts)) => {
            let first = pts[0];
            let last = *pts.last().unwrap();
            format!(
                "Validation accuracy across training steps for {} run(s): {} in blue moves from {} at step {} to {} at step {}.",
                total_curves,
                short_names[*i],
                fmt_pct(first.1),
                fmt_count(first.0.round() as u64),
                fmt_pct(last.1),
                fmt_count(last.0.round() as u64),
            )
        }
        None => format!(
            "Validation accuracy across training steps for {} fine-tune run(s).",
            total_curves
        ),
    };

    let svg = line_chart(&LineChart {
        x_title: "Training step".to_string(),
        y_title: String::new(),
        x_unit: ChartUnit::Count,
        y_unit: ChartUnit::Percent,
        x_bounds: Some((0.0, max_step)),
        y_bounds: Some((0.0, 1.0)),
        series,
        width: 400.0,
        height: 222.0,
        aria_label,
        ..LineChart::default()
    })?;

    let mut legend_items = Vec::new();
    if let Some((i, _)) = &best_curve {
        legend_items.push(TrackLegendItem::new(
            LegendKind::ValLine,
            short_names[*i].clone(),
        ));
    }
    if !grey_curves.is_empty() {
        let lbl = if grey_curves.len() == 1 {
            short_names[grey_curves[0].0].clone()
        } else {
            format!("other runs ({})", grey_curves.len())
        };
        legend_items.push(TrackLegendItem::new(LegendKind::TrainLine, lbl));
    }
    let legend_html = if legend_items.len() > 1 {
        track_legend(&legend_items)
    } else {
        String::new()
    };

    let caption_rest = match (&best_curve, grey_curves.len()) {
        (Some((i, _)), 0) => format!(
            "{} validation accuracy over training steps.",
            short_names[*i]
        ),
        (Some((i, _)), g) => format!(
            "Best candidate ({}) in blue; {} other fine-tune{} in grey.",
            short_names[*i],
            g,
            if g == 1 { "" } else { "s" }
        ),
        (None, g) => format!(
            "{g} fine-tune validation curve{} in grey.",
            if g == 1 { "" } else { "s" }
        ),
    };
    Some(format!(
        "<figure>\n{svg}\n{legend_html}<figcaption><strong>Validation curves.</strong> {}</figcaption>\n</figure>\n",
        prose(&caption_rest)
    ))
}

// ============================================================================
// Seed spread strip (multi-seed recipes)
// ============================================================================

fn build_seed_spread(
    opts: &ClimbBoardHtmlOptions<'_>,
    short_names: &[String],
    baseline: Option<&LedgerRecord>,
    baseline_name: Option<&str>,
) -> Option<(usize, String)> {
    let (idx, row) = opts
        .board_rows
        .iter()
        .enumerate()
        .find(|(_, r)| {
            r.breaks.is_empty() && r.seeds.as_ref().is_some_and(|s| s.run_ids.len() >= 2)
        })
        .or_else(|| {
            opts.board_rows
                .iter()
                .enumerate()
                .find(|(_, r)| r.seeds.as_ref().is_some_and(|s| s.run_ids.len() >= 2))
        })?;

    let seeds = row.seeds.as_ref()?;
    let stats = seeds.metrics.get(&Metric::Accuracy)?;
    if !stats.mean.is_finite() || !stats.std.is_finite() {
        return None;
    }

    // Match individual seed records on `(run_id, split_sha256)` first, then fallback to `run_id`.
    let mut dots: Vec<(String, f64)> = Vec::new();
    for rid in &seeds.run_ids {
        let rec = opts
            .all_records
            .iter()
            .rev()
            .find(|r| r.run_id == *rid && r.split_sha256 == row.split_sha256)
            .or_else(|| opts.all_records.iter().rev().find(|r| r.run_id == *rid));
        if let Some(rec) = rec
            && let Some(acc) = Metric::Accuracy.of_run(rec).filter(|v| v.is_finite())
        {
            let label = rec.config["seed"]
                .as_u64()
                .map(|s| format!("seed {s}"))
                .unwrap_or_else(|| strip_run_hash(rid).to_string());
            dots.push((label, acc.clamp(0.0, 1.0)));
        }
    }
    dots.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    let base_acc = baseline
        .and_then(|b| Metric::Accuracy.of(b))
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 1.0));
    let mean = stats.mean.clamp(0.0, 1.0);
    let sd_pts = stats.std * 100.0;
    let n = seeds.run_ids.len();
    let short = &short_names[idx];

    // Use `400 x 98` viewBox with `12 px` text so mobile 390 px stays >= 10.7 px and dots read cleanly.
    let to_x = |v: f64| 16.0 + v.clamp(0.0, 1.0) * 368.0;
    let mean_x = to_x(mean);
    let (span_lo, span_hi) = if !dots.is_empty() {
        (dots[0].1, dots[dots.len() - 1].1)
    } else {
        (
            (mean - stats.std).clamp(0.0, 1.0),
            (mean + stats.std).clamp(0.0, 1.0),
        )
    };

    let aria_dots: String = dots
        .iter()
        .map(|(lbl, v)| format!("{lbl} {}", fmt_pct(*v)))
        .collect::<Vec<_>>()
        .join(", ");
    let aria_label = format!(
        "Validation accuracy across {n} seeds for {short}: mean {} with standard deviation {:.1} percentage points{}.",
        fmt_pct(mean),
        sd_pts,
        if aria_dots.is_empty() {
            String::new()
        } else {
            format!(" ({aria_dots})")
        }
    );

    let mut svg = format!(
        "<svg class=\"chart\" viewBox=\"0 0 400 98\" role=\"img\" aria-label=\"{}\">\n",
        escape(&aria_label)
    );
    for gx in [16, 108, 200, 292, 384] {
        let _ = writeln!(
            svg,
            "<line x1=\"{gx}\" y1=\"24\" x2=\"{gx}\" y2=\"66\" class=\"grid-line\"/>"
        );
    }
    svg.push_str("<line x1=\"16\" y1=\"45\" x2=\"384\" y2=\"45\" class=\"axis-line\"/>\n");

    let mean_lbl = format!("mean {}", fmt_pct(mean));
    let (mx, m_anchor, m_box) = place_strip_label(mean_x, &mean_lbl);

    if let Some(ba) = base_acc {
        let bx = to_x(ba);
        let base_lbl = fit_short_label(baseline_name.unwrap_or("base"), 16);
        let _ = writeln!(
            svg,
            "<circle cx=\"{bx:.1}\" cy=\"45\" r=\"4.5\" class=\"ring-base\"><title>{}: {}</title></circle>",
            escape(&base_lbl),
            escape(&fmt_pct(ba))
        );
        let (blx, b_anchor, b_box) = place_strip_label(bx, &base_lbl);
        let collides = b_box[0] < m_box[1] + 8.0 && m_box[0] < b_box[1] + 8.0;
        let by = if collides { 70.0 } else { 17.0 };
        let _ = writeln!(
            svg,
            "<text x=\"{blx:.1}\" y=\"{by:.0}\" font-size=\"12\" text-anchor=\"{b_anchor}\">{}</text>",
            escape(&base_lbl)
        );
    }

    let _ = writeln!(
        svg,
        "<line x1=\"{:.1}\" y1=\"45\" x2=\"{:.1}\" y2=\"45\" class=\"series-new\"/>",
        to_x(span_lo),
        to_x(span_hi)
    );
    let _ = writeln!(
        svg,
        "<line x1=\"{mean_x:.1}\" y1=\"30\" x2=\"{mean_x:.1}\" y2=\"60\" class=\"series-new\"/>"
    );
    for (lbl, v) in &dots {
        let cx = to_x(*v);
        let tip = format!("{lbl}: {}", fmt_pct(*v));
        let _ = writeln!(
            svg,
            "<circle cx=\"{cx:.1}\" cy=\"45\" r=\"4\" class=\"dot-new\"><title>{}</title></circle>",
            escape(&tip)
        );
    }
    if dots.is_empty() {
        let _ = writeln!(
            svg,
            "<circle cx=\"{mean_x:.1}\" cy=\"45\" r=\"4\" class=\"dot-new\"><title>{}</title></circle>",
            escape(&mean_lbl)
        );
    }
    let _ = writeln!(
        svg,
        "<text x=\"{mx:.1}\" y=\"17\" font-size=\"12\" class=\"lbl-ink\" text-anchor=\"{m_anchor}\">{}</text>",
        escape(&mean_lbl)
    );
    for (gx, anchor, lbl) in [
        (16, "start", "0 %"),
        (108, "middle", "25"),
        (200, "middle", "50"),
        (292, "middle", "75"),
        (384, "end", "100 %"),
    ] {
        let _ = writeln!(
            svg,
            "<text x=\"{gx}\" y=\"86\" font-size=\"12\" text-anchor=\"{anchor}\">{lbl}</text>"
        );
    }
    svg.push_str("</svg>");

    // Do not repeat `mean XX.X %` here — the chart header right below displays it.
    let range_text = if dots.len() >= 2 {
        format!(
            "Range across {n} seeds: {} to {} (sd {:.1} pts).",
            fmt_pct(dots[0].1),
            fmt_pct(dots[dots.len() - 1].1),
            sd_pts
        )
    } else {
        format!("Spread across {n} seeds: sd {:.1} pts.", sd_pts)
    };
    let cap_rest = if !dots.is_empty() {
        let order: Vec<&str> = dots.iter().map(|(l, _)| l.as_str()).collect();
        format!(
            "{} from left to right; vertical tick marks the mean.",
            order.join(", ")
        )
    } else {
        "Vertical tick marks the mean across seeds.".to_string()
    };

    let mut out = String::from("<div class=\"seed-box\">\n");
    let _ = writeln!(
        out,
        "<h3>{} seeds for {}</h3>",
        fmt_count(n as u64),
        ident_bidi(short)
    );
    let _ = writeln!(
        out,
        "<p class=\"note\">{} Standard deviation (sd): typical spread of one seed around the mean (lower means more repeatable runs).</p>",
        prose(&range_text)
    );
    out.push_str(&figure(&svg, "One dot per seed.", &cap_rest));
    out.push_str("</div>\n");
    Some((idx, out))
}

fn fit_short_label(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let taken: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{taken}…")
    } else {
        taken
    }
}

/// Computes `(x, text-anchor, [left, right])` inside `[16, 384]` for a seed-strip top/bottom label.
fn place_strip_label(cx: f64, text: &str) -> (f64, &'static str, [f64; 2]) {
    let w = (text.chars().count() as f64) * 7.5;
    let half = w * 0.5;
    if cx - half < 16.0 {
        (16.0, "start", [16.0, 16.0 + w])
    } else if cx + half > 384.0 {
        (384.0, "end", [384.0 - w, 384.0])
    } else {
        (cx, "middle", [cx - half, cx + half])
    }
}

// ============================================================================
// Learning curve over training rows (`html::line_chart`)
// ============================================================================

fn extract_train_rows(
    r: &LedgerRecord,
    ledger_path: &Path,
    plan_path: Option<&Path>,
) -> Option<u64> {
    if let Some(n) = r.config["train_rows"].as_u64().filter(|&n| n > 0) {
        return Some(n);
    }
    if let Some(art) = resolve_artifact_dir(r, ledger_path, plan_path)
        && let Ok(text) = std::fs::read_to_string(art.join("training_manifest.json"))
        && let Ok(v) = serde_json::from_str::<Value>(&text)
        && let Some(n) = v["dataset_provenance"]["train"]["rows"]
            .as_u64()
            .filter(|&n| n > 0)
    {
        return Some(n);
    }
    if let Some(n) = r.config["max_train_rows"].as_u64().filter(|&n| n > 0) {
        return Some(n);
    }
    if let Some(n) = r.config["candidate"]["finetune"]["max_train_rows"]
        .as_u64()
        .filter(|&n| n > 0)
    {
        return Some(n);
    }
    let gold = r.config["gold_rows"].as_u64().unwrap_or(0);
    let teacher = r.config["teacher_rows"].as_u64().unwrap_or(0);
    let total = gold.saturating_add(teacher);
    (total > 0).then_some(total)
}

fn extract_train_fraction(r: &LedgerRecord, train_rows: Option<u64>) -> Option<f64> {
    if let Some(f) = r.config["train_fraction"]
        .as_f64()
        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0 + 1e-9)
    {
        return Some(f.clamp(0.0, 1.0));
    }
    if let Some(pct) = r.config["learning_curve_pct"]
        .as_f64()
        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 100.0)
    {
        return Some(pct / 100.0);
    }
    if let Some(raw) = r.config["candidate"]["finetune"]["max_train_rows"]
        .as_str()
        .and_then(|s| s.trim().strip_suffix('%'))
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 100.0)
    {
        return Some(raw / 100.0);
    }
    if let (Some(rows), Some(src)) = (
        train_rows,
        r.config["source_train_rows"].as_u64().filter(|&n| n > 0),
    ) && rows <= src
    {
        return Some(rows as f64 / src as f64);
    }
    None
}

fn fmt_share_pct(frac: f64) -> String {
    let pct = frac * 100.0;
    if (pct - pct.round()).abs() < 0.05 {
        format!("{:.0} %", pct.round())
    } else {
        format!("{pct:.1} %")
    }
}

fn build_learning_curve(
    opts: &ClimbBoardHtmlOptions<'_>,
    ranked_indices: &[usize],
    baseline: Option<&LedgerRecord>,
    baseline_name: Option<&str>,
) -> Option<String> {
    type RowMap = BTreeMap<u64, (f64, Option<f64>)>;

    let collect_by_variant =
        |feasible_only: bool, finetune_only: bool| -> BTreeMap<String, RowMap> {
            let mut by_variant: BTreeMap<String, RowMap> = BTreeMap::new();
            for &i in ranked_indices {
                let r = &opts.board_rows[i];
                if feasible_only && !r.breaks.is_empty() {
                    continue;
                }
                if finetune_only && r.kind != "finetune" {
                    continue;
                }
                let Some(rows) = extract_train_rows(r, opts.ledger_path, opts.plan_path) else {
                    continue;
                };
                let Some(acc) = Metric::Accuracy
                    .of(r)
                    .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
                else {
                    continue;
                };
                let frac = extract_train_fraction(r, Some(rows));
                let variant = r.config["data_variant"].as_str().unwrap_or("").to_string();
                by_variant
                    .entry(variant)
                    .or_default()
                    .entry(rows)
                    .and_modify(|prev| {
                        if acc > prev.0 {
                            *prev = (acc, frac);
                        }
                    })
                    .or_insert((acc, frac));
            }
            by_variant
        };

    // Only build a learning curve when at least one variant group (including `""` for runs without
    // a named data_variant) has >= 2 distinct training row counts. Never blend single-point runs
    // from unrelated data variants into a fake learning curve.
    let pick_multi = |feasible: bool, ft_only: bool| -> Vec<(String, RowMap)> {
        collect_by_variant(feasible, ft_only)
            .into_iter()
            .filter(|(_, m)| m.len() >= 2)
            .collect()
    };
    let mut curves = pick_multi(true, true);
    if curves.is_empty() {
        curves = pick_multi(true, false);
    }
    if curves.is_empty() {
        curves = pick_multi(false, false);
    }
    if curves.is_empty() {
        return None;
    }

    // Order so the curve with highest peak accuracy is last (highlighted in blue).
    curves.sort_by(|a, b| {
        let peak = |m: &RowMap| {
            m.values()
                .map(|(acc, _)| *acc)
                .fold(f64::NEG_INFINITY, f64::max)
        };
        peak(&a.1)
            .total_cmp(&peak(&b.1))
            .then_with(|| a.0.cmp(&b.0))
    });

    let base_acc = baseline
        .and_then(|b| Metric::Accuracy.of(b))
        .filter(|v| v.is_finite() && (0.0..=1.0).contains(v));

    let best_curve_idx = curves.len() - 1;
    let max_rows = curves
        .iter()
        .filter_map(|(_, m)| m.keys().last().copied())
        .max()
        .unwrap_or(1);

    let (best_variant, best_by_rows) = &curves[best_curve_idx];
    let aria_steps: Vec<String> = best_by_rows
        .iter()
        .map(|(&rows, &(acc, frac))| match frac {
            Some(f) => format!(
                "{} rows ({}) reaches {}",
                fmt_count(rows),
                fmt_share_pct(f),
                fmt_pct(acc)
            ),
            None => format!("{} rows reaches {}", fmt_count(rows), fmt_pct(acc)),
        })
        .collect();
    let aria_label = format!(
        "Learning curve over training rows{}: {}.",
        if best_variant.is_empty() {
            String::new()
        } else {
            format!(" ({best_variant})")
        },
        aria_steps.join("; ")
    );

    let (width, height, left, right, top, bottom) = (400.0_f64, 204.0, 50.0, 384.0, 26.0, 158.0);
    let to_x =
        |rows: f64| left + (rows / (max_rows as f64).max(1.0)).clamp(0.0, 1.0) * (right - left);
    let to_y = |acc: f64| bottom - acc.clamp(0.0, 1.0) * (bottom - top);

    let mut svg = format!(
        "<svg class=\"chart\" viewBox=\"0 0 {width:.0} {height:.0}\" role=\"img\" aria-label=\"{}\">\n",
        escape(&aria_label)
    );
    let mut taken: Vec<[f64; 4]> = Vec::new();
    for (idx, lbl) in ["0 %", "25", "50", "75", "100 %"].iter().enumerate() {
        let py = to_y(idx as f64 * 0.25);
        let cls = if idx == 0 { "axis-line" } else { "grid-line" };
        let _ = writeln!(
            svg,
            "<line x1=\"{left:.1}\" y1=\"{py:.1}\" x2=\"{right:.1}\" y2=\"{py:.1}\" class=\"{cls}\"/>"
        );
        let _ = writeln!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"12\" class=\"e\">{lbl}</text>",
            left - 8.0,
            py + 4.0
        );
    }

    let intervals = max_rows.clamp(1, 4) as u32;
    let mut x_vals: Vec<u64> = (0..=intervals)
        .map(|i| {
            if i == 0 {
                0
            } else if i == intervals {
                max_rows
            } else {
                ((max_rows as f64) * (f64::from(i) / f64::from(intervals))).round() as u64
            }
        })
        .collect();
    x_vals.dedup();
    let xn = x_vals.len();
    let last_x_lbl = fmt_count(*x_vals.last().unwrap_or(&max_rows));
    let last_x_left = right - svg_text_w(&last_x_lbl);
    let mut last_end = -1e9_f64;
    for (idx, &v) in x_vals.iter().enumerate() {
        let px = to_x(v as f64);
        let lbl = fmt_count(v);
        let w = svg_text_w(&lbl);
        let (tx, cls, lx, rx) = if idx == 0 {
            (px, "", px, px + w)
        } else if idx + 1 == xn {
            (right, " class=\"e\"", right - w, right)
        } else {
            (px, " class=\"m\"", px - w / 2.0, px + w / 2.0)
        };
        let fits = if idx == 0 {
            rx <= right
        } else if idx + 1 == xn {
            lx >= left && lx > last_end + 8.0
        } else {
            lx > last_end + 10.0 && rx < last_x_left - 10.0
        };
        if fits {
            let _ = writeln!(
                svg,
                "<text x=\"{tx:.1}\" y=\"{:.1}\" font-size=\"12\"{cls}>{}</text>",
                bottom + 18.0,
                escape(&lbl)
            );
            last_end = rx;
        }
    }
    let _ = writeln!(
        svg,
        "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"12\" class=\"m\">Training rows</text>",
        (left + right) / 2.0,
        bottom + 38.0
    );

    if let Some(ba) = base_acc {
        let py = to_y(ba);
        let _ = writeln!(
            svg,
            "<line x1=\"{left:.1}\" y1=\"{py:.1}\" x2=\"{right:.1}\" y2=\"{py:.1}\" class=\"ref-line\"/>"
        );
        let base_lbl = fit_svg_label(baseline_name.unwrap_or("base"), 120.0);
        if !base_lbl.is_empty() {
            let w = svg_text_w(&base_lbl);
            let ly = if py - 6.0 >= top + 12.0 {
                py - 6.0
            } else {
                py + 14.0
            };
            let _ = writeln!(
                svg,
                "<text x=\"{:.1}\" y=\"{ly:.1}\" font-size=\"12\" class=\"e\">{}</text>",
                right - 4.0,
                escape(&base_lbl)
            );
            taken.push([right - 6.0 - w, ly - 11.0, right - 2.0, ly + 3.0]);
        }
    }

    // Draw grey curves first, then highlighted blue curve on top.
    let mut dot_boxes: Vec<[f64; 4]> = Vec::new();
    let mut best_dots: Vec<(f64, f64, Option<f64>)> = Vec::new();
    let mut tooltips: Vec<(f64, String)> = Vec::new();
    for (idx, (_variant, by_rows)) in curves.iter().enumerate() {
        let highlight = idx == best_curve_idx;
        let line_cls = if highlight {
            "series-new"
        } else {
            "series-base"
        };
        let dot_cls = if highlight { "dot-new" } else { "dot-base" };
        let mut pts: Vec<(f64, f64, bool, Option<f64>)> = Vec::with_capacity(by_rows.len() + 1);
        if let Some(ba) = base_acc {
            pts.push((to_x(0.0), to_y(ba), true, None));
            if highlight {
                tooltips.push((to_x(0.0), format!("0 rows (base): {}", fmt_pct(ba))));
            }
        }
        for (&rows, &(acc, frac)) in by_rows {
            let (px, py) = (to_x(rows as f64), to_y(acc));
            pts.push((px, py, false, frac));
            if highlight {
                best_dots.push((px, py, frac));
                let lbl = match frac {
                    Some(f) => format!(
                        "{} rows ({}): {}",
                        fmt_count(rows),
                        fmt_share_pct(f),
                        fmt_pct(acc)
                    ),
                    None => format!("{} rows: {}", fmt_count(rows), fmt_pct(acc)),
                };
                tooltips.push((px, lbl));
            }
        }
        let mut d = String::new();
        for (i, &(px, py, _, _)) in pts.iter().enumerate() {
            let cmd = if i == 0 { 'M' } else { 'L' };
            let _ = write!(d, "{cmd}{px:.1} {py:.1}");
        }
        if !d.is_empty() {
            let _ = writeln!(svg, "<path class=\"{line_cls}\" d=\"{d}\"/>");
        }
        for &(px, py, is_origin, _) in &pts {
            if is_origin {
                continue;
            }
            let _ = writeln!(
                svg,
                "<circle cx=\"{px:.1}\" cy=\"{py:.1}\" r=\"3.5\" class=\"{dot_cls}\"/>"
            );
            dot_boxes.push([px - 5.5, py - 5.5, px + 5.5, py + 5.5]);
        }
    }
    // Paint the 0-row stock origin point as a hollow grey ring matching `stock` everywhere else.
    if let Some(ba) = base_acc {
        let (ox, oy) = (to_x(0.0), to_y(ba));
        let _ = writeln!(
            svg,
            "<circle cx=\"{ox:.1}\" cy=\"{oy:.1}\" r=\"4.5\" class=\"ring-base\"/>"
        );
        dot_boxes.push([ox - 6.5, oy - 6.5, ox + 6.5, oy + 6.5]);
    }

    // Annotate share labels (e.g. `10 %`, `30 %`, `100 %`) near the best curve dots when clear.
    for &(px, py, frac) in &best_dots {
        let Some(f) = frac else { continue };
        let lbl = fmt_share_pct(f);
        let w = svg_text_w(&lbl);
        let candidates = [
            (px, py - 9.0, "m", px - w / 2.0, px + w / 2.0),
            (
                px.min(right - 2.0),
                py - 9.0,
                "e",
                px.min(right - 2.0) - w,
                px.min(right - 2.0),
            ),
            (px + 7.0, py + 4.0, "", px + 7.0, px + 7.0 + w),
            (px, py + 17.0, "m", px - w / 2.0, px + w / 2.0),
            (
                px.min(right - 2.0),
                py + 17.0,
                "e",
                px.min(right - 2.0) - w,
                px.min(right - 2.0),
            ),
        ];
        for (tx, ty, cls, lx, rx) in candidates {
            if lx < left + 2.0 || rx > right - 2.0 || ty < top + 10.0 || ty > bottom - 3.0 {
                continue;
            }
            let b = [lx - 2.5, ty - 11.0, rx + 2.5, ty + 3.0];
            if !boxes_overlap(b, &dot_boxes) && !boxes_overlap(b, &taken) {
                let cls_attr = if cls.is_empty() {
                    String::new()
                } else {
                    format!(" class=\"{cls}\"")
                };
                let _ = writeln!(
                    svg,
                    "<text x=\"{tx:.1}\" y=\"{ty:.1}\" font-size=\"11\"{cls_attr}>{}</text>",
                    escape(&lbl)
                );
                taken.push(b);
                break;
            }
        }
    }

    if !tooltips.is_empty() {
        let mut edges = vec![left];
        edges.extend(tooltips.windows(2).map(|w| (w[0].0 + w[1].0) / 2.0));
        edges.push(right);
        for ((_, tip), edge) in tooltips.iter().zip(edges.windows(2)) {
            let w = edge[1] - edge[0];
            if w > 0.5 {
                let _ = writeln!(
                    svg,
                    "<rect class=\"hover-band\" x=\"{:.1}\" y=\"{top:.1}\" width=\"{w:.1}\" height=\"{:.1}\"><title>{}</title></rect>",
                    edge[0],
                    bottom - top,
                    escape(tip)
                );
            }
        }
    }
    svg.push_str("</svg>");

    let legend_html = if curves.len() > 1 {
        let best_lbl = if best_variant.is_empty() {
            "best variant".to_string()
        } else {
            best_variant.clone()
        };
        let other_lbl = if curves.len() == 2 && !curves[0].0.is_empty() {
            curves[0].0.clone()
        } else {
            format!("other variants ({})", curves.len() - 1)
        };
        track_legend(&[
            TrackLegendItem::new(LegendKind::ValLine, best_lbl),
            TrackLegendItem::new(LegendKind::TrainLine, other_lbl),
        ])
    } else {
        String::new()
    };

    // Concise caption: states row counts, shares, and marginal slope without duplicating the exact
    // accuracies already printed in `Runs` and `Seed spread`.
    let entries: Vec<(u64, f64, Option<f64>)> =
        best_by_rows.iter().map(|(&r, &(a, f))| (r, a, f)).collect();
    let (prev_rows, prev_acc, _) = entries[entries.len() - 2];
    let (end_rows, max_acc, _) = entries[entries.len() - 1];
    let gain = max_acc - prev_acc;
    let shares_known = entries.iter().all(|(_, _, f)| f.is_some());
    let scope_desc = if shares_known {
        let shares: Vec<String> = entries
            .iter()
            .filter_map(|(_, _, f)| f.map(fmt_share_pct))
            .collect();
        let counts: Vec<String> = entries.iter().map(|(r, _, _)| fmt_count(*r)).collect();
        if best_variant.is_empty() {
            format!(
                "Trained at {} of training rows ({} rows).",
                shares.join(", "),
                counts.join(", ")
            )
        } else {
            format!(
                "Trained at {} of {best_variant} rows ({} rows).",
                shares.join(", "),
                counts.join(", ")
            )
        }
    } else {
        let counts: Vec<String> = entries.iter().map(|(r, _, _)| fmt_count(*r)).collect();
        format!("Evaluated at {} training rows.", counts.join(", "))
    };
    let trend = if gain >= 0.03 {
        format!(
            "Still rising ({} from {} to {} rows), so more labelled rows are likely to help.",
            fmt_pts_delta(gain),
            fmt_count(prev_rows),
            fmt_count(end_rows)
        )
    } else {
        format!(
            "Flattening ({} from {} to {} rows), suggesting diminishing returns from more rows alone.",
            fmt_pts_delta(gain),
            fmt_count(prev_rows),
            fmt_count(end_rows)
        )
    };
    let cap_rest = format!("{scope_desc} {trend}");
    Some(format!(
        "<figure>\n{svg}\n{legend_html}<figcaption><strong>Learning curve over row counts.</strong> {}</figcaption>\n</figure>\n",
        prose(&cap_rest)
    ))
}

// ============================================================================
// Frozen-embedding probe screening & named data variants (`track_svg` + `.stack-table`)
// ============================================================================

fn build_probe_screening_section(
    opts: &ClimbBoardHtmlOptions<'_>,
    ranked_indices: &[usize],
    short_names: &[String],
    baseline: Option<&LedgerRecord>,
    baseline_name: Option<&str>,
) -> String {
    let probes: Vec<usize> = ranked_indices
        .iter()
        .copied()
        .filter(|&i| opts.board_rows[i].kind == "probe")
        .collect();
    if probes.is_empty() {
        return String::new();
    }

    let best_probe_idx = probes
        .iter()
        .copied()
        .find(|&i| opts.board_rows[i].breaks.is_empty())
        .unwrap_or(probes[0]);
    let base_acc = baseline
        .and_then(|b| Metric::Accuracy.of(b))
        .filter(|v| v.is_finite() && (0.0..=1.0).contains(v));
    let best_ft_idx = ranked_indices
        .iter()
        .copied()
        .find(|&i| opts.board_rows[i].kind == "finetune" && opts.board_rows[i].breaks.is_empty());

    let mut out = String::new();
    let wrap_keep = probes.len() <= 8;
    if wrap_keep {
        out.push_str("<div class=\"matrix-wrap\">\n");
    }
    if let Some(p_acc) = Metric::Accuracy
        .of(&opts.board_rows[best_probe_idx])
        .filter(|v| v.is_finite())
    {
        let p_html = ident_bidi(&short_names[best_probe_idx]);
        let summary_html = match best_ft_idx.and_then(|fi| {
            Some((
                ident_bidi(&short_names[fi]),
                Metric::Accuracy
                    .of(&opts.board_rows[fi])
                    .filter(|v| v.is_finite())?,
            ))
        }) {
            Some((ft_html, ft_acc)) => {
                let delta = p_acc - ft_acc;
                if delta >= -1e-4 {
                    format!(
                        "Linear probes fit on frozen embeddings with $0 GPU training spend; {p_html} matches or beats the best fine-tune ({ft_html})."
                    )
                } else {
                    format!(
                        "Linear probes fit on frozen embeddings with $0 GPU training spend; best probe ({p_html}) is {} vs best fine-tune ({ft_html}).",
                        prose(&fmt_pts_delta(delta))
                    )
                }
            }
            None => format!(
                "Linear probes fit on frozen embeddings with $0 GPU training spend; {p_html} leads on validation data."
            ),
        };
        let _ = writeln!(out, "<p class=\"note\">{summary_html}</p>");
    }

    let mut legend_items = Vec::new();
    if base_acc.is_some() {
        legend_items.push(TrackLegendItem::new(
            LegendKind::BaseRing,
            baseline_name.unwrap_or("stock"),
        ));
    }
    legend_items.push(TrackLegendItem::new(LegendKind::NewDot, "best probe"));
    out.push_str(&track_legend(&legend_items));

    let show_delta = base_acc.is_some();
    let show_mode = probes.iter().any(|&i| {
        opts.board_rows[i].config["probe"]["mode"]
            .as_str()
            .is_some_and(|s| !s.is_empty())
    });
    let show_fit = probes.iter().any(|&i| {
        opts.board_rows[i].config["probe"]["fit_secs"]
            .as_f64()
            .is_some_and(|v| v.is_finite() && v >= 0.0)
    });

    out.push_str(
        "<div class=\"track-axis-mobile\" aria-hidden=\"true\">\
         <span>0 %</span><span>25</span><span>50</span><span>75</span><span>100 %</span></div>\n",
    );
    out.push_str("<div class=\"scroll\" tabindex=\"0\" role=\"region\" aria-label=\"Frozen-embedding probe screening\">\n");
    out.push_str("<table class=\"stack-table\">\n<thead>\n<tr>");
    out.push_str("<th scope=\"col\">Probe</th>");
    if show_mode {
        out.push_str("<th scope=\"col\">Mode</th>");
    }
    out.push_str(
        "<th scope=\"col\" class=\"track-col\">\
         <div class=\"scale-head\" aria-hidden=\"true\">\
         <span>0 %</span><span class=\"mid-tick\">25</span><span>50</span>\
         <span class=\"mid-tick\">75</span><span>100 %</span></div></th>",
    );
    if show_delta {
        out.push_str("<th scope=\"col\" class=\"num\">vs stock</th>");
    }
    if show_fit {
        out.push_str("<th scope=\"col\" class=\"num\">Fit</th>");
    }
    out.push_str("</tr>\n</thead>\n<tbody>\n");

    for &i in &probes {
        let r = &opts.board_rows[i];
        let acc = Metric::Accuracy.of(r).filter(|v| v.is_finite());
        let selected = i == best_probe_idx;
        let tr_cls = if selected {
            " class=\"summary-row\""
        } else {
            ""
        };
        let aria = match (acc, base_acc) {
            (Some(a), Some(b)) => format!(
                "{}: {} validation accuracy compared with {} stock baseline.",
                short_names[i],
                fmt_pct(a),
                fmt_pct(b)
            ),
            (Some(a), None) => format!(
                "{}: {} validation accuracy on frozen embeddings.",
                short_names[i],
                fmt_pct(a)
            ),
            _ => format!("{}: frozen-embedding probe run.", short_names[i]),
        };
        let base_style = if base_acc.is_some() {
            TrackBaseStyle::Ring
        } else {
            TrackBaseStyle::None
        };
        let track = track_svg(base_style, acc, None, base_acc, selected, &aria);
        let _ = write!(
            out,
            "<tr{tr_cls}><th scope=\"row\">{}</th>",
            ident_bidi(&short_names[i])
        );
        if show_mode {
            let mode = r.config["probe"]["mode"]
                .as_str()
                .filter(|s| !s.is_empty())
                .unwrap_or(html::DASH);
            let _ = write!(out, "<td data-label=\"Mode\">{}</td>", escape(mode));
        }
        let _ = write!(out, "<td class=\"track-col\">{track}</td>");
        if show_delta {
            let delta = match (acc, base_acc) {
                (Some(a), Some(b)) => fmt_pts_delta(a - b),
                _ => html::DASH.to_string(),
            };
            let _ = write!(
                out,
                "<td class=\"num\" data-label=\"vs stock\">{}</td>",
                escape(&delta)
            );
        }
        if show_fit {
            let fit = r.config["probe"]["fit_secs"]
                .as_f64()
                .filter(|v| v.is_finite() && *v >= 0.0)
                .map_or_else(|| html::DASH.to_string(), fmt_secs);
            let _ = write!(
                out,
                "<td class=\"num\" data-label=\"Fit\">{}</td>",
                escape(&fit)
            );
        }
        out.push_str("</tr>\n");
    }
    out.push_str("</tbody>\n</table>\n</div>\n");
    let mut glossary_parts = Vec::new();
    if show_mode {
        glossary_parts.push(
            "Mode: plain fits a linear head on frozen embeddings alone; residual adds a linear correction on top of zero-shot scores; stacked combines embeddings with zero-shot scores.",
        );
    }
    if show_fit {
        glossary_parts.push("Fit: CPU wall time to fit the probe.");
    }
    if !glossary_parts.is_empty() {
        let _ = writeln!(
            out,
            "<p class=\"note\">{}</p>",
            prose(&glossary_parts.join(" "))
        );
    }
    if wrap_keep {
        out.push_str("</div>\n");
    }
    out
}

fn build_data_variants_section(
    opts: &ClimbBoardHtmlOptions<'_>,
    ranked_indices: &[usize],
    short_names: &[String],
    baseline: Option<&LedgerRecord>,
    baseline_name: Option<&str>,
) -> String {
    let mut by_variant: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for &i in ranked_indices {
        let r = &opts.board_rows[i];
        if let Some(v) = r.config["data_variant"].as_str().filter(|s| !s.is_empty()) {
            by_variant.entry(v).or_default().push(i);
        }
    }
    if by_variant.is_empty() {
        return String::new();
    }

    let mut groups: Vec<(&str, usize, usize)> = by_variant
        .into_iter()
        .filter_map(|(v, idxs)| {
            let best = idxs
                .iter()
                .copied()
                .find(|&i| opts.board_rows[i].breaks.is_empty())
                .or_else(|| idxs.first().copied())?;
            Some((v, best, idxs.len()))
        })
        .collect();
    groups.sort_by(|a, b| {
        let gain = |i: usize| {
            opts.sort
                .of(&opts.board_rows[i])
                .filter(|v| v.is_finite())
                .map_or(f64::NEG_INFINITY, |v| opts.sort.gain(v))
        };
        gain(b.1).total_cmp(&gain(a.1)).then_with(|| a.0.cmp(b.0))
    });

    // Prefer `"raw"` variant as the reference ring when >= 2 variants exist, else stock baseline.
    let (ref_acc, ref_label, ref_is_variant) = if groups.len() >= 2
        && let Some((_, raw_idx, _)) = groups.iter().find(|(v, _, _)| *v == "raw")
        && let Some(acc) = Metric::Accuracy
            .of(&opts.board_rows[*raw_idx])
            .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
    {
        (Some(acc), "raw", true)
    } else {
        let acc = baseline
            .and_then(|b| Metric::Accuracy.of(b))
            .filter(|v| v.is_finite() && (0.0..=1.0).contains(v));
        (acc, baseline_name.unwrap_or("stock"), false)
    };

    let mut out = String::new();
    let wrap_keep = groups.len() <= 8;
    if wrap_keep {
        out.push_str("<div class=\"matrix-wrap\">\n");
    }
    out.push_str(
        "<p class=\"note\">All named data variants share identical val, cal, and test splits so scores compare training data cleanly.</p>\n",
    );

    let mut legend_items = Vec::new();
    if ref_acc.is_some() {
        legend_items.push(TrackLegendItem::new(LegendKind::BaseRing, ref_label));
    }
    legend_items.push(TrackLegendItem::new(LegendKind::NewDot, "best variant"));
    out.push_str(&track_legend(&legend_items));

    let show_delta = ref_acc.is_some();
    let delta_head = format!("vs {ref_label}");
    out.push_str(
        "<div class=\"track-axis-mobile\" aria-hidden=\"true\">\
         <span>0 %</span><span>25</span><span>50</span><span>75</span><span>100 %</span></div>\n",
    );
    out.push_str("<div class=\"scroll\" tabindex=\"0\" role=\"region\" aria-label=\"Named data variants\">\n");
    out.push_str("<table class=\"stack-table\">\n<thead>\n<tr>");
    out.push_str("<th scope=\"col\">Variant</th>");
    out.push_str("<th scope=\"col\">Best run</th>");
    out.push_str(
        "<th scope=\"col\" class=\"track-col\">\
         <div class=\"scale-head\" aria-hidden=\"true\">\
         <span>0 %</span><span class=\"mid-tick\">25</span><span>50</span>\
         <span class=\"mid-tick\">75</span><span>100 %</span></div></th>",
    );
    if show_delta {
        let _ = write!(
            out,
            "<th scope=\"col\" class=\"num\">{}</th>",
            escape(&delta_head)
        );
    }
    out.push_str("<th scope=\"col\" class=\"num\">Runs</th>");
    out.push_str("</tr>\n</thead>\n<tbody>\n");

    for (pos, &(variant, best_i, count)) in groups.iter().enumerate() {
        let acc = Metric::Accuracy
            .of(&opts.board_rows[best_i])
            .filter(|v| v.is_finite());
        let selected = pos == 0;
        let tr_cls = if selected {
            " class=\"summary-row\""
        } else {
            ""
        };
        let aria = match (acc, ref_acc) {
            (Some(a), Some(b)) => format!(
                "Data variant {variant} (best run {}): {} accuracy compared with {} {ref_label}.",
                short_names[best_i],
                fmt_pct(a),
                fmt_pct(b)
            ),
            (Some(a), None) => format!(
                "Data variant {variant} (best run {}): {} validation accuracy.",
                short_names[best_i],
                fmt_pct(a)
            ),
            _ => format!("Data variant {variant}: {} run(s).", count),
        };
        let is_ref_row = ref_is_variant && variant == ref_label && ref_acc.is_some();
        let (track_val, track_base, base_style) = if is_ref_row && selected {
            // When the reference variant itself wins, show the blue winning dot so the legend
            // (`● best variant`) is visibly represented.
            (acc, None, TrackBaseStyle::None)
        } else if is_ref_row {
            // Draw an unselected reference variant as the clean hollow ring matching the legend.
            (None, acc, TrackBaseStyle::Ring)
        } else if ref_acc.is_some() {
            (acc, ref_acc, TrackBaseStyle::Ring)
        } else {
            (acc, None, TrackBaseStyle::None)
        };
        let track = track_svg(base_style, track_val, None, track_base, selected, &aria);
        let _ = write!(
            out,
            "<tr{tr_cls}><th scope=\"row\">{}</th>",
            ident_bidi(variant)
        );
        let _ = write!(
            out,
            "<td data-label=\"Best run\">{}</td>",
            ident_bidi(&short_names[best_i])
        );
        let _ = write!(out, "<td class=\"track-col\">{track}</td>");
        if show_delta {
            let delta = match (acc, ref_acc) {
                (Some(a), Some(b)) => {
                    if is_ref_row {
                        html::DASH.to_string()
                    } else {
                        fmt_pts_delta(a - b)
                    }
                }
                _ => html::DASH.to_string(),
            };
            let _ = write!(
                out,
                "<td class=\"num\" data-label=\"{}\">{}</td>",
                escape(&delta_head),
                escape(&delta)
            );
        }
        let _ = write!(
            out,
            "<td class=\"num\" data-label=\"Runs\">{}</td>",
            escape(&fmt_count(count as u64))
        );
        out.push_str("</tr>\n");
    }
    out.push_str("</tbody>\n</table>\n</div>\n");
    if wrap_keep {
        out.push_str("</div>\n");
    }
    out
}

// ============================================================================
// Frameless Runs table (+ defer policies)
// ============================================================================

fn extra_sort_metric(sort: Metric) -> Option<Metric> {
    let standard = [
        Metric::Accuracy,
        Metric::MacroF1,
        Metric::Nll,
        Metric::Ece,
        Metric::P95Ms,
        Metric::CostPer1kCorrect,
    ];
    (!standard.contains(&sort)).then_some(sort)
}

fn metric_display_name(m: Metric) -> &'static str {
    match m {
        Metric::Accuracy => "Accuracy",
        Metric::MacroF1 => "Macro-F1",
        Metric::WeightedF1 => "Weighted-F1",
        Metric::MicroF1 => "Micro-F1",
        Metric::Nll => "NLL",
        Metric::Ece => "ECE",
        Metric::Aurc => "AURC",
        Metric::PrAuc => "PR-AUC",
        Metric::RocAuc => "ROC-AUC",
        Metric::ScoreMae => "Score MAE",
        Metric::WorstSliceAcc => "Worst slice acc",
        Metric::WorstSliceF1 => "Worst slice F1",
        Metric::CostPer1kCorrect => "Cost / 1k",
        Metric::P50Ms => "p50",
        Metric::P95Ms => "p95",
    }
}

fn format_metric_main(m: Metric, v: f64) -> String {
    match m {
        Metric::Accuracy | Metric::WorstSliceAcc => fmt_pct(v),
        Metric::P50Ms | Metric::P95Ms => fmt_ms(v),
        Metric::CostPer1kCorrect => fmt_cost_per_1k(v),
        _ => fmt_score(v),
    }
}

fn format_metric_full(m: Metric, v: f64) -> String {
    if !v.is_finite() {
        return html::DASH.to_string();
    }
    match m {
        Metric::Accuracy | Metric::WorstSliceAcc => format!("{:.2} %", v * 100.0),
        Metric::P50Ms | Metric::P95Ms => format!("{v:.2} ms"),
        Metric::CostPer1kCorrect => format!("${v:.4}"),
        _ => format!("{v:.4}"),
    }
}

fn format_metric_full_with_sd(r: &LedgerRecord, m: Metric) -> String {
    let Some(val) = m.of(r).filter(|v| v.is_finite()) else {
        return html::DASH.to_string();
    };
    let Some(ms) = r.seeds.as_ref().and_then(|s| s.metrics.get(&m)) else {
        return format_metric_full(m, val);
    };
    if !ms.std.is_finite() {
        return format_metric_full(m, val);
    }
    match m {
        Metric::Accuracy | Metric::WorstSliceAcc => {
            format!("{:.2} ± {:.2} %", val * 100.0, ms.std * 100.0)
        }
        Metric::P50Ms | Metric::P95Ms => format!("{val:.2} ± {:.2} ms", ms.std),
        Metric::CostPer1kCorrect => format!("${val:.4} ± ${:.4}", ms.std),
        _ => format!("{val:.4} ± {:.4}", ms.std),
    }
}

fn build_runs_section(
    opts: &ClimbBoardHtmlOptions<'_>,
    short_names: &[String],
    best_idx: Option<usize>,
    seed_shown_idx: Option<usize>,
) -> String {
    if opts.board_rows.is_empty() {
        return String::new();
    }
    let mut model_indices = Vec::new();
    let mut cascade_indices = Vec::new();
    for (i, r) in opts.board_rows.iter().enumerate() {
        if is_cascade(r) {
            cascade_indices.push(i);
        } else {
            model_indices.push(i);
        }
    }

    let mut out = String::new();

    if !model_indices.is_empty() {
        let extra = extra_sort_metric(opts.sort);
        // Drop redundant `Split` column when every model row is on `val` (already in the header).
        let show_split = model_indices
            .iter()
            .any(|&i| opts.board_rows[i].split_eval != "val" || is_in_sample(&opts.board_rows[i]));
        // Drop all-`100.0 %` `Coverage` column from the models table; keep it when partial coverage exists.
        let show_main_coverage = model_indices.iter().any(|&i| {
            opts.board_rows[i]
                .cascade
                .as_ref()
                .is_some_and(|c| c.coverage_s1.is_finite() && c.coverage_s1 < 1.0 - 1e-9)
        });

        let mut cols = vec![TableCol::text("Run"), TableCol::text("Kind")];
        if show_split {
            cols.push(TableCol::text("Split"));
        }
        if let Some(m) = extra {
            cols.push(TableCol::num(metric_display_name(m)));
        }
        cols.extend([
            TableCol::num("Accuracy"),
            TableCol::num("Macro-F1"),
            TableCol::num("NLL"),
            TableCol::num("ECE"),
            TableCol::num("p95"),
            TableCol::num("Cost / 1k"),
        ]);
        if show_main_coverage {
            cols.push(TableCol::num("Coverage"));
        }
        cols.push(TableCol::num("Train"));

        let rows: Vec<TableRow> = model_indices
            .iter()
            .map(|&i| {
                let r = &opts.board_rows[i];
                let mut cells = vec![short_names[i].clone(), display_kind(r)];
                if show_split {
                    let split = if is_in_sample(r) {
                        format!("{} (in-sample)", r.split_eval)
                    } else {
                        r.split_eval.clone()
                    };
                    cells.push(split);
                }
                if let Some(m) = extra {
                    cells.push(
                        m.of(r)
                            .filter(|v| v.is_finite())
                            .map_or_else(|| html::DASH.to_string(), |v| format_metric_main(m, v)),
                    );
                }
                cells.extend([
                    fmt_pct_opt(Metric::Accuracy.of(r)),
                    fmt_score_opt(Metric::MacroF1.of(r)),
                    fmt_score_opt(Metric::Nll.of(r)),
                    fmt_score_opt(Metric::Ece.of(r)),
                    Metric::P95Ms
                        .of(r)
                        .map_or_else(|| html::DASH.to_string(), fmt_ms),
                    Metric::CostPer1kCorrect
                        .of(r)
                        .map_or_else(|| html::DASH.to_string(), fmt_cost_per_1k),
                ]);
                if show_main_coverage {
                    cells.push(
                        r.cascade
                            .as_ref()
                            .map(|c| c.coverage_s1)
                            .map_or_else(|| html::DASH.to_string(), fmt_pct),
                    );
                }
                cells.push(
                    r.training
                        .as_ref()
                        .map(|t| t.estimated_train_cost_usd)
                        .map_or_else(|| html::DASH.to_string(), fmt_cost_usd),
                );

                let mut desc_parts = Vec::new();
                if let Some(variant) = r.config["data_variant"].as_str().filter(|s| !s.is_empty()) {
                    desc_parts.push(format!("data: {variant}"));
                }
                let tr_rows = extract_train_rows(r, opts.ledger_path, opts.plan_path);
                let tr_frac = extract_train_fraction(r, tr_rows);
                if let Some(frac) = tr_frac
                    && (frac < 0.999 || r.config["learning_curve"].as_bool() == Some(true))
                {
                    match tr_rows {
                        Some(n) => desc_parts.push(format!(
                            "{} ({} rows)",
                            fmt_share_pct(frac),
                            fmt_count(n)
                        )),
                        None => desc_parts.push(fmt_share_pct(frac)),
                    }
                }
                let trained = r.seeds.as_ref().map_or(1, |s| s.run_ids.len());
                match r.config["seeds"].as_u64() {
                    Some(planned) if planned > trained as u64 => {
                        desc_parts.push(format!("{trained} of {planned} seeds"));
                    }
                    _ if trained > 1 => {
                        // Avoid duplicating `sd` when already displayed in the Seed spread section.
                        if seed_shown_idx == Some(i) {
                            desc_parts.push(format!("{trained} seeds"));
                        } else {
                            let sd = r
                                .seeds
                                .as_ref()
                                .and_then(|s| s.metrics.get(&Metric::Accuracy))
                                .filter(|ms| ms.std.is_finite())
                                .map(|ms| format!(" · sd {:.1} pts", ms.std * 100.0))
                                .unwrap_or_default();
                            desc_parts.push(format!("{trained} seeds{sd}"));
                        }
                    }
                    _ => {}
                }
                if !r.breaks.is_empty() {
                    let formatted: Vec<String> = r
                        .breaks
                        .iter()
                        .map(|b| format_constraint_human(b))
                        .collect();
                    desc_parts.push(format!("breaks {}", formatted.join(", ")));
                }
                let mut tr = TableRow::new(cells);
                if !desc_parts.is_empty() {
                    tr = tr.with_description(desc_parts.join(" · "));
                }
                if Some(i) == best_idx {
                    tr = tr.summary();
                }
                tr
            })
            .collect();

        out.push_str(&data_table("Climb runs", &cols, &rows, true));

        let mut glossary = format!(
            "Macro-F1: {} NLL: {} ECE: {} Cost / 1k: {}",
            metric_glossary("Macro-F1")
                .unwrap_or("Equal-weight precision-recall score across labels. 1 is perfect."),
            metric_glossary("NLL")
                .unwrap_or("Log loss on predicted probabilities. Lower is better."),
            metric_glossary("ECE").unwrap_or("How far confidence is from truth. 0 is perfect."),
            metric_glossary("Cost / 1k").unwrap_or("Serving cost per 1,000 right answers."),
        );
        if show_main_coverage {
            glossary.push_str(" Coverage: share of items answered without abstaining.");
        }
        let _ = writeln!(out, "<p class=\"lead-note\">{}</p>", prose(&glossary));
    }

    if !cascade_indices.is_empty() {
        out.push_str("<h3>System 1 with System 2 (defer policies)</h3>\n");
        let cols = [
            TableCol::text("Run"),
            TableCol::text("Split"),
            TableCol::num("Target"),
            TableCol::num("Coverage"),
            TableCol::num("With S2"),
            TableCol::num("Cost / 1k"),
        ];
        let rows: Vec<TableRow> = cascade_indices
            .iter()
            .map(|&i| {
                let r = &opts.board_rows[i];
                let c = r.cascade.as_ref();
                let target = c
                    .map(|c| c.target_accuracy)
                    .filter(|&v| v.is_finite() && v > 0.0)
                    .map_or_else(|| html::DASH.to_string(), fmt_pct);
                let cov = c
                    .map(|c| c.coverage_s1)
                    .map_or_else(|| html::DASH.to_string(), fmt_pct);
                let eff = c
                    .and_then(|c| c.effective_accuracy)
                    .map_or_else(|| html::DASH.to_string(), fmt_pct);
                let cost = Metric::CostPer1kCorrect
                    .of(r)
                    .map_or_else(|| html::DASH.to_string(), fmt_cost_per_1k);
                let mut tr = TableRow::new(vec![
                    short_names[i].clone(),
                    r.split_eval.clone(),
                    target,
                    cov,
                    eff,
                    cost,
                ]);
                if !r.breaks.is_empty() {
                    let formatted: Vec<String> = r
                        .breaks
                        .iter()
                        .map(|b| format_constraint_human(b))
                        .collect();
                    tr = tr.with_description(format!("breaks {}", formatted.join(", ")));
                }
                tr
            })
            .collect();
        out.push_str(&data_table(
            "System 1 with System 2 policies",
            &cols,
            &rows,
            true,
        ));
        let s2_acc = opts
            .plan
            .map(|p| p.rates.system2_accuracy)
            .or_else(|| {
                opts.board_rows
                    .iter()
                    .find_map(|r| serde_json::from_value::<Rates>(r.config["rates"].clone()).ok())
                    .map(|r| r.system2_accuracy)
            })
            .unwrap_or_else(|| Rates::default().system2_accuracy);
        let defer_note = format!(
            "System 1 is the fast local model; System 2 is the fallback model for unsure items. \
             Coverage: share answered by System 1 alone. With S2: combined accuracy assuming System 2 reaches {} on deferred items.",
            fmt_pct(s2_acc)
        );
        let _ = writeln!(out, "<p class=\"lead-note\">{}</p>", prose(&defer_note));
    }

    out
}

// ============================================================================
// Optional champion slices (`--slice-by`)
// ============================================================================

fn build_slices_section(slices: &ChampionSlices) -> String {
    if slices.slices.is_empty() {
        return String::new();
    }
    let cols = [
        TableCol::text("Slice"),
        TableCol::num("Accuracy"),
        TableCol::num("Answers"),
        TableCol::num("ECE"),
        TableCol::num("Confidence"),
    ];
    let rows: Vec<TableRow> = slices
        .slices
        .iter()
        .map(|s| {
            TableRow::new(vec![
                s.slice.clone(),
                fmt_pct(s.accuracy),
                fmt_count(s.sample_count as u64),
                fmt_score_opt(s.ece),
                fmt_pct(s.avg_confidence),
            ])
        })
        .collect();
    let mut out = format!(
        "<p class=\"note\">Champion {} on {} split.</p>\n",
        ident(strip_run_hash(&slices.run_id)),
        escape(slices.split)
    );
    out.push_str(&data_table("Champion by slice", &cols, &rows, true));
    out
}

// ============================================================================
// Optional `--html-examples` (champion validation mistakes, privacy-safe opt-in)
// ============================================================================

fn preds_file_for(opts: &ClimbBoardHtmlOptions<'_>, champ: &LedgerRecord) -> Option<PathBuf> {
    if !is_safe_path_component(&champ.run_id) || !is_safe_path_component(&champ.split_eval) {
        return None;
    }
    let sha12 = champ
        .split_sha256
        .get(..12)
        .filter(|s| s.bytes().all(|b| b.is_ascii_hexdigit()))?;
    let file = format!("{}.{}.{sha12}.jsonl", champ.run_id, champ.split_eval);
    let ledger_dir = opts
        .ledger_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let p = ledger_dir.join("climb").join("preds").join(file);
    p.is_file().then_some(p)
}

fn val_split_counts(
    opts: &ClimbBoardHtmlOptions<'_>,
    champ: &LedgerRecord,
) -> Option<(usize, usize)> {
    let path = preds_file_for(opts, champ)?;
    let mut reader = BufReader::new(File::open(path).ok()?);
    let mut first = String::new();
    if reader.read_line(&mut first).ok()? == 0 {
        return None;
    }
    let v: Value = serde_json::from_str(&first).ok()?;
    let items = v["items"].as_u64()? as usize;
    let questions = v["questions"].as_object()?.len();
    (items > 0 && questions > 0).then_some((items, items * questions))
}

fn resolve_val_dataset_path(opts: &ClimbBoardHtmlOptions<'_>) -> Option<PathBuf> {
    let plan = opts.plan?;
    let rel = plan.split_dir.join("val.jsonl");
    if rel.is_file() {
        return Some(rel);
    }
    if let Some(plan_dir) = opts.plan_path.and_then(Path::parent) {
        let p = plan_dir.join(&rel);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Some(root) = opts
        .ledger_path
        .parent()
        .and_then(Path::parent)
        .filter(|p| !p.as_os_str().is_empty())
    {
        let p = root.join(&rel);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn truncate_snippet(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let taken: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{taken}…")
    } else {
        taken
    }
}

fn build_examples_section(
    opts: &ClimbBoardHtmlOptions<'_>,
    champ: &LedgerRecord,
    champ_name: &str,
) -> String {
    let Some(preds_path) = preds_file_for(opts, champ) else {
        return format!(
            "<p class=\"note\">No cached validation predictions were found beside this ledger for {}.</p>\n",
            ident(champ_name)
        );
    };
    let Some(val_path) = resolve_val_dataset_path(opts) else {
        return "<p class=\"note\">No validation split file was found from the plan to display row text.</p>\n"
            .to_string();
    };

    // Load `id -> text` from val.jsonl, supporting top-level `text`, string `state`,
    // and canonical `dataset split` `state.text` before falling back to object JSON.
    let mut texts: BTreeMap<String, String> = BTreeMap::new();
    if let Ok(raw) = std::fs::read_to_string(&val_path) {
        for line in raw.lines() {
            let Ok(v) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            let Some(id) = v["id"].as_str() else {
                continue;
            };
            let body = v["text"]
                .as_str()
                .or_else(|| v["state"].as_str())
                .or_else(|| v["state"]["text"].as_str())
                .map(str::to_string)
                .or_else(|| {
                    v.get("state")
                        .filter(|s| s.is_object())
                        .map(Value::to_string)
                });
            if let Some(text) = body {
                texts.insert(id.to_string(), text);
            }
        }
    }

    struct Mistake {
        confidence: f64,
        item_id: String,
        question: String,
        gold: String,
        predicted: String,
    }
    let mut mistakes: Vec<Mistake> = Vec::new();
    if let Ok(raw) = std::fs::read_to_string(&preds_path) {
        for line in raw.lines().skip(1) {
            let Ok(v) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            let Some(item_id) = v["id"].as_str() else {
                continue;
            };
            let Some(answers) = v["answers"].as_object() else {
                continue;
            };
            for (qid, ans) in answers {
                if ans["correct"].as_bool() == Some(false) {
                    let conf = ans["confidence"]
                        .as_f64()
                        .filter(|c| c.is_finite())
                        .unwrap_or(0.0);
                    let gold = json_scalar_display(&ans["gold"]);
                    let pred = json_scalar_display(&ans["predicted"]);
                    mistakes.push(Mistake {
                        confidence: conf,
                        item_id: item_id.to_string(),
                        question: qid.clone(),
                        gold,
                        predicted: pred,
                    });
                }
            }
        }
    }

    let total = mistakes.len();
    if total == 0 {
        return format!(
            "<p><span class=\"good\">✓ No wrong validation answers</span> for {}.</p>\n",
            ident(champ_name)
        );
    }

    mistakes.sort_by(|a, b| {
        b.confidence
            .total_cmp(&a.confidence)
            .then_with(|| a.item_id.cmp(&b.item_id))
            .then_with(|| a.question.cmp(&b.question))
    });
    let shown = total.min(MAX_EXAMPLES);
    let rows: Vec<ExampleRow> = mistakes
        .into_iter()
        .take(shown)
        .map(|m| {
            let body = texts
                .get(&m.item_id)
                .map(|t| truncate_snippet(t, MAX_EXAMPLE_CHARS))
                .unwrap_or_else(|| format!("(item {} text unavailable)", m.item_id));
            ExampleRow {
                id: None,
                question: m.question,
                badge: Some((m.item_id, None)),
                data_kind: None,
                text: body,
                meta_segments: vec![
                    ("right: ".to_string(), Some(m.gold)),
                    (
                        format!("{champ_name}: "),
                        Some(format!("{} ({})", m.predicted, fmt_pct(m.confidence))),
                    ),
                ],
            }
        })
        .collect();

    let mut out = examples_included_note(&display_path(&val_path), shown, total, "wrong answers");
    const VISIBLE_MISTAKES: usize = 4;
    if rows.len() <= VISIBLE_MISTAKES {
        out.push_str(&example_list(&rows));
    } else {
        out.push_str(&example_list(&rows[..VISIBLE_MISTAKES]));
        let rest = &rows[VISIBLE_MISTAKES..];
        let summary = format!(
            "Remaining {} mistake{}",
            fmt_count(rest.len() as u64),
            if rest.len() == 1 { "" } else { "s" }
        );
        out.push_str(&details_block(&summary, &example_list(rest)));
    }
    out
}

fn json_scalar_display(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::Null => html::DASH.to_string(),
        other => other.to_string(),
    }
}

// ============================================================================
// Folded `<details>`: All numbers & Settings and fingerprints
// ============================================================================

fn build_all_numbers_details(opts: &ClimbBoardHtmlOptions<'_>, short_names: &[String]) -> String {
    let mut out = String::new();

    if !opts.board_rows.is_empty() {
        let has_score_mae = opts
            .board_rows
            .iter()
            .any(|r| Metric::ScoreMae.of(r).is_some());
        let has_worst_slice = opts
            .board_rows
            .iter()
            .any(|r| Metric::WorstSliceAcc.of(r).is_some());
        let has_variant = opts.board_rows.iter().any(|r| {
            r.config["data_variant"]
                .as_str()
                .is_some_and(|s| !s.is_empty())
        });
        let has_train_rows = opts
            .board_rows
            .iter()
            .any(|r| extract_train_rows(r, opts.ledger_path, opts.plan_path).is_some());

        let mut q_cols = vec![
            TableCol::text("Run ID"),
            TableCol::text("Kind"),
            TableCol::text("Split"),
        ];
        if has_variant {
            q_cols.push(TableCol::text("Variant"));
        }
        if has_train_rows {
            q_cols.push(TableCol::num("Train rows"));
        }
        q_cols.extend([
            TableCol::num("Accuracy"),
            TableCol::num("Macro-F1"),
            TableCol::num("NLL"),
            TableCol::num("ECE"),
            TableCol::num("AURC"),
        ]);
        if has_score_mae {
            q_cols.push(TableCol::num("Score MAE"));
        }
        if has_worst_slice {
            q_cols.push(TableCol::num("Worst slice"));
        }

        let q_rows: Vec<TableRow> = opts
            .board_rows
            .iter()
            .map(|r| {
                let mut cells = vec![r.run_id.clone(), r.kind.clone(), r.split_eval.clone()];
                if has_variant {
                    cells.push(
                        r.config["data_variant"]
                            .as_str()
                            .filter(|s| !s.is_empty())
                            .unwrap_or(html::DASH)
                            .to_string(),
                    );
                }
                if has_train_rows {
                    let tr = extract_train_rows(r, opts.ledger_path, opts.plan_path);
                    let frac = extract_train_fraction(r, tr);
                    let cell = match (tr, frac) {
                        (Some(n), Some(f)) => {
                            format!("{} ({})", fmt_count(n), fmt_share_pct(f))
                        }
                        (Some(n), None) => fmt_count(n),
                        _ => html::DASH.to_string(),
                    };
                    cells.push(cell);
                }
                cells.extend([
                    format_metric_full_with_sd(r, Metric::Accuracy),
                    format_metric_full_with_sd(r, Metric::MacroF1),
                    format_metric_full_with_sd(r, Metric::Nll),
                    format_metric_full_with_sd(r, Metric::Ece),
                    format_metric_full_with_sd(r, Metric::Aurc),
                ]);
                if has_score_mae {
                    cells.push(format_metric_full_with_sd(r, Metric::ScoreMae));
                }
                if has_worst_slice {
                    cells.push(format_metric_full_with_sd(r, Metric::WorstSliceAcc));
                }
                TableRow::new(cells)
            })
            .collect();
        out.push_str("<h3>Full-precision metrics</h3>\n");
        out.push_str(&data_table(
            "Full-precision quality metrics",
            &q_cols,
            &q_rows,
            false,
        ));

        let c_cols = [
            TableCol::text("Run ID"),
            TableCol::num("p50"),
            TableCol::num("p95"),
            TableCol::num("S1 / 1k"),
            TableCol::num("Cost / 1k"),
            TableCol::num("Coverage"),
            TableCol::num("With S2"),
            TableCol::num("Train time"),
            TableCol::num("Train cost"),
        ];
        let c_rows: Vec<TableRow> = opts
            .board_rows
            .iter()
            .map(|r| {
                let p50 = format_metric_full_with_sd(r, Metric::P50Ms);
                let p95 = format_metric_full_with_sd(r, Metric::P95Ms);
                let s1 = r
                    .cascade
                    .as_ref()
                    .map(|c| c.system1_cost_per_1k_usd)
                    .filter(|v| v.is_finite())
                    .map_or_else(|| html::DASH.to_string(), |v| format!("${v:.4}"));
                let c1k = format_metric_full_with_sd(r, Metric::CostPer1kCorrect);
                let cov = r
                    .cascade
                    .as_ref()
                    .map(|c| c.coverage_s1)
                    .filter(|v| v.is_finite())
                    .map_or_else(|| html::DASH.to_string(), |v| format!("{:.2} %", v * 100.0));
                let s2 = r
                    .cascade
                    .as_ref()
                    .and_then(|c| c.effective_accuracy)
                    .filter(|v| v.is_finite())
                    .map_or_else(|| html::DASH.to_string(), |v| format!("{:.2} %", v * 100.0));
                let secs = r
                    .training
                    .as_ref()
                    .map(|t| t.wall_secs)
                    .map_or_else(|| html::DASH.to_string(), fmt_secs);
                let train_usd = r
                    .training
                    .as_ref()
                    .map(|t| t.estimated_train_cost_usd)
                    .filter(|v| v.is_finite())
                    .map_or_else(|| html::DASH.to_string(), |v| format!("${v:.4}"));
                TableRow::new(vec![
                    r.run_id.clone(),
                    p50,
                    p95,
                    s1,
                    c1k,
                    cov,
                    s2,
                    secs,
                    train_usd,
                ])
            })
            .collect();
        out.push_str("<h3>Latency, serving cost, and training</h3>\n");
        out.push_str(&data_table(
            "Latency and cost details",
            &c_cols,
            &c_rows,
            false,
        ));
    }

    // Individual seed runs when multi-seed recipes exist
    let seed_rows: Vec<TableRow> = opts
        .board_rows
        .iter()
        .enumerate()
        .filter_map(|(idx, r)| Some((idx, r, r.seeds.as_ref()?)))
        .flat_map(|(idx, parent, seeds)| {
            let recipe = short_names[idx].clone();
            let split_sha = parent.split_sha256.clone();
            seeds.run_ids.iter().filter_map(move |rid| {
                let rec = opts
                    .all_records
                    .iter()
                    .rev()
                    .find(|x| x.run_id == *rid && x.split_sha256 == split_sha)
                    .or_else(|| opts.all_records.iter().rev().find(|x| x.run_id == *rid))?;
                let seed_str = rec.config["seed"]
                    .as_u64()
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| html::DASH.to_string());
                Some(TableRow::new(vec![
                    recipe.clone(),
                    seed_str,
                    rec.run_id.clone(),
                    Metric::Accuracy.of_run(rec).map_or_else(
                        || html::DASH.to_string(),
                        |v| format_metric_full(Metric::Accuracy, v),
                    ),
                    Metric::MacroF1.of_run(rec).map_or_else(
                        || html::DASH.to_string(),
                        |v| format_metric_full(Metric::MacroF1, v),
                    ),
                    Metric::Nll.of_run(rec).map_or_else(
                        || html::DASH.to_string(),
                        |v| format_metric_full(Metric::Nll, v),
                    ),
                    Metric::P95Ms.of_run(rec).map_or_else(
                        || html::DASH.to_string(),
                        |v| format_metric_full(Metric::P95Ms, v),
                    ),
                ]))
            })
        })
        .collect();
    if !seed_rows.is_empty() {
        out.push_str("<h3>Individual seed runs</h3>\n");
        let cols = [
            TableCol::text("Recipe"),
            TableCol::num("Seed"),
            TableCol::text("Run ID"),
            TableCol::num("Accuracy"),
            TableCol::num("Macro-F1"),
            TableCol::num("NLL"),
            TableCol::num("p95"),
        ];
        out.push_str(&data_table(
            "Individual seed runs",
            &cols,
            &seed_rows,
            false,
        ));
    }

    // Constraints, infeasible runs, and failed/interrupted/pruned/excluded attempts
    let mut excl_rows: Vec<TableRow> = Vec::new();
    for r in opts.board_rows {
        if !r.breaks.is_empty() {
            excl_rows.push(TableRow::new(vec![
                r.run_id.clone(),
                r.kind.clone(),
                format!("breaks {}", r.breaks.join(", ")),
                r.training
                    .as_ref()
                    .map(|t| t.estimated_train_cost_usd)
                    .map_or_else(|| html::DASH.to_string(), fmt_cost_usd),
            ]));
        }
    }
    let board_ids: BTreeSet<&str> = opts.board_rows.iter().map(|r| r.run_id.as_str()).collect();
    for r in opts.all_records {
        if is_failed_attempt(r) {
            let reason = r.config["error"]
                .as_str()
                .map(|e| truncate_snippet(e, 140))
                .unwrap_or_else(|| r.kind.clone());
            excl_rows.push(TableRow::new(vec![
                r.run_id.clone(),
                r.kind.clone(),
                reason,
                r.training
                    .as_ref()
                    .map(|t| t.estimated_train_cost_usd)
                    .map_or_else(|| html::DASH.to_string(), fmt_cost_usd),
            ]));
        } else if opts.pareto_only
            && !board_ids.contains(r.run_id.as_str())
            && !is_held_out(r)
            && r.config["recipe"].is_null()
        {
            let reason = if is_in_sample(r) {
                "in-sample (excluded by --pareto)".to_string()
            } else if r.split_eval == "val" && !is_cascade(r) {
                let broken: Vec<String> = opts
                    .constraints
                    .iter()
                    .filter(|c| !c.holds(r))
                    .map(Constraint::to_string)
                    .collect();
                if !broken.is_empty() {
                    format!("breaks {}", broken.join(", "))
                } else {
                    "dominated on Pareto frontier".to_string()
                }
            } else {
                "dominated on Pareto frontier".to_string()
            };
            excl_rows.push(TableRow::new(vec![
                r.run_id.clone(),
                r.kind.clone(),
                reason,
                r.training
                    .as_ref()
                    .map(|t| t.estimated_train_cost_usd)
                    .map_or_else(|| html::DASH.to_string(), fmt_cost_usd),
            ]));
        }
    }

    if !opts.constraints.is_empty() || !excl_rows.is_empty() {
        out.push_str("<h3>Constraints and excluded runs</h3>\n");
        if !opts.constraints.is_empty() {
            let list: Vec<String> = opts.constraints.iter().map(Constraint::to_string).collect();
            let _ = writeln!(
                out,
                "<p class=\"note\">Active constraints: <code>{}</code></p>",
                escape(&list.join(", "))
            );
        }
        if excl_rows.is_empty() {
            out.push_str(
                "<p class=\"note\">All scored runs satisfied every active constraint.</p>\n",
            );
        } else {
            let cols = [
                TableCol::text("Run ID"),
                TableCol::text("Kind"),
                TableCol::text("Reason"),
                TableCol::num("Train"),
            ];
            out.push_str(&data_table(
                "Infeasible and excluded runs",
                &cols,
                &excl_rows,
                false,
            ));
        }
    }

    out
}

fn build_settings_details(opts: &ClimbBoardHtmlOptions<'_>, short_names: &[String]) -> String {
    let mut kv: Vec<(String, String, bool)> = Vec::new();
    let objective_text = match opts.plan {
        Some(p) if p.objective != opts.sort => {
            format!(
                "{} (sorted by {}, plan objective {})",
                opts.sort, opts.sort, p.objective
            )
        }
        _ => opts.sort.to_string(),
    };
    kv.push(("Objective".to_string(), objective_text, false));

    if !opts.constraints.is_empty() {
        let list: Vec<String> = opts.constraints.iter().map(Constraint::to_string).collect();
        kv.push(("Constraints".to_string(), list.join(", "), true));
    }
    if opts.pareto_only {
        kv.push((
            "Filter".to_string(),
            "Pareto frontier only (--pareto)".to_string(),
            false,
        ));
    }

    let rates = opts
        .plan
        .map(|p| p.rates)
        .or_else(|| {
            opts.board_rows
                .iter()
                .find_map(|r| serde_json::from_value::<Rates>(r.config["rates"].clone()).ok())
        })
        .unwrap_or_default();
    kv.push((
        "Cost rates".to_string(),
        format!(
            "GPU ${:.3} / hour, System 2 ${:.3} / call ({} assumed accuracy)",
            rates.gpu_hourly_usd,
            rates.system2_cost_per_call_usd,
            fmt_pct(rates.system2_accuracy)
        ),
        false,
    ));

    if let (Some(p), Some(_)) = (opts.plan_path, opts.plan) {
        kv.push(("Plan file".to_string(), display_path(p), true));
        if let Ok(sha) = file_sha256_hex(p) {
            kv.push(("Plan SHA-256".to_string(), sha, true));
        }
    }
    kv.push((
        "Ledger file".to_string(),
        display_path(opts.ledger_path),
        true,
    ));
    if let Ok(sha) = file_sha256_hex(opts.ledger_path) {
        kv.push(("Ledger SHA-256".to_string(), sha, true));
    }

    let mut split_shas: BTreeSet<(&str, &str)> = BTreeSet::new();
    let mut schema_shas: BTreeSet<&str> = BTreeSet::new();
    for r in opts.board_rows {
        if !r.split_sha256.is_empty() {
            split_shas.insert((r.split_eval.as_str(), r.split_sha256.as_str()));
        }
        if let Some(s) = r.schema_sha256.as_deref().filter(|s| !s.is_empty()) {
            schema_shas.insert(s);
        }
    }
    for (split, sha) in split_shas {
        kv.push((format!("{split} split SHA-256"), sha.to_string(), true));
    }
    for (i, sha) in schema_shas.into_iter().enumerate() {
        let key = if i == 0 {
            "Schema SHA-256".to_string()
        } else {
            format!("Schema SHA-256 (#{})", i + 1)
        };
        kv.push((key, sha.to_string(), true));
    }

    if let Some(plan) = opts.plan {
        for (name, path) in &plan.data_variants {
            let mut val = display_path(path);
            let file_for_sha = if path.is_dir() {
                path.join("train.jsonl")
            } else {
                path.clone()
            };
            if let Ok(sha) = file_sha256_hex(&file_for_sha) {
                let _ = write!(val, " · SHA-256 {sha}");
            }
            kv.push((format!("Data variant: {name}"), val, true));
        }
    }

    for (i, r) in opts
        .board_rows
        .iter()
        .take(MAX_FINGERPRINT_RUNS)
        .enumerate()
    {
        let mut details = vec![r.run_id.clone()];
        if !r.model_spec.is_empty() {
            details.push(r.model_spec.clone());
        }
        if let Some(v) = r.config["data_variant"].as_str().filter(|s| !s.is_empty()) {
            details.push(format!("data_variant {v}"));
        }
        if let Some(tr) = extract_train_rows(r, opts.ledger_path, opts.plan_path) {
            match extract_train_fraction(r, Some(tr)) {
                Some(f) => details.push(format!("{} rows ({})", fmt_count(tr), fmt_share_pct(f))),
                None => details.push(format!("{} rows", fmt_count(tr))),
            }
        }
        if let Some(mode) = r.config["probe"]["mode"].as_str().filter(|s| !s.is_empty()) {
            details.push(format!("probe {mode}"));
        }
        if let Some(m) = r.config["method"].as_str() {
            let rank = r.config["rank"]
                .as_u64()
                .map(|rk| format!(" rank {rk}"))
                .unwrap_or_default();
            details.push(format!("{m}{rank}"));
        }
        if let Some(lr) = r.config["lr"].as_f64().filter(|v| v.is_finite()) {
            details.push(format!("lr {lr}"));
        }
        if let Some(ml) = r.config["max_len"].as_u64() {
            details.push(format!("max_len {ml}"));
        }
        if let Some(ep) = r.config["epochs"].as_u64() {
            details.push(format!("{ep} epochs"));
        }
        kv.push((short_names[i].clone(), details.join(" · "), true));
    }
    if opts.board_rows.len() > MAX_FINGERPRINT_RUNS {
        kv.push((
            "Additional runs".to_string(),
            format!(
                "{} more runs in {}",
                fmt_count((opts.board_rows.len() - MAX_FINGERPRINT_RUNS) as u64),
                display_path(opts.ledger_path)
            ),
            false,
        ));
    }

    kv_table(&kv)
}

// ============================================================================
// `Next:` exact real commands
// ============================================================================

fn shell_quote(s: &str) -> String {
    if !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_./:=+-".contains(&b))
    {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

fn build_next_commands(
    opts: &ClimbBoardHtmlOptions<'_>,
    best: Option<&LedgerRecord>,
    baseline: Option<&LedgerRecord>,
) -> Vec<String> {
    let mut cmds = Vec::new();
    let plan_arg = opts.plan_path.map(|p| shell_quote(&display_path(p)));
    let ledger_arg = shell_quote(&display_path(opts.ledger_path));

    if let Some(champ) = best {
        let test_path = opts
            .plan
            .map(|p| p.split_dir.join("test.jsonl"))
            .unwrap_or_else(|| PathBuf::from("splits/test.jsonl"));
        let test_arg = shell_quote(&display_path(&test_path));

        let already_finalized = opts.all_records.iter().any(|r| {
            r.kind == "climb_final" && r.parent_run_id.as_deref() == Some(champ.run_id.as_str())
        });

        if let Some(plan_q) = &plan_arg
            && opts.plan.is_some()
        {
            if !already_finalized {
                cmds.push(format!(
                    "lemmata climb finalize --plan {plan_q} --test {test_arg}"
                ));
            }
            if let Some(base) = baseline
                && base.run_id != champ.run_id
            {
                cmds.push(format!(
                    "lemmata climb diff {} {} --plan {plan_q}",
                    shell_quote(&base.run_id),
                    shell_quote(&champ.run_id)
                ));
            }
        } else {
            let split_arg = opts
                .plan
                .map(|p| shell_quote(&display_path(&p.split_dir)))
                .unwrap_or_else(|| "splits".to_string());
            let cand_arg = champ
                .artifact_dir
                .as_deref()
                .map(|p| shell_quote(&display_path(p)))
                .unwrap_or_else(|| {
                    shell_quote(
                        champ
                            .model_spec
                            .strip_prefix("mock:")
                            .unwrap_or(&champ.model_spec),
                    )
                });
            let mut cmd =
                format!("lemmata compare --paired --candidate {cand_arg} --split-dir {split_arg}");
            if let Some(base) = baseline {
                let _ = write!(
                    cmd,
                    " --base {}",
                    shell_quote(
                        base.model_spec
                            .strip_prefix("mock:")
                            .unwrap_or(&base.model_spec)
                    )
                );
            }
            if let Some(schema) = opts
                .plan
                .map(|p| p.schema.as_path())
                .or(champ.schema_path.as_deref())
            {
                let _ = write!(cmd, " --schema {}", shell_quote(&display_path(schema)));
            }
            cmds.push(cmd);
        }
    } else if opts.board_rows.is_empty() && !(opts.pareto_only && !opts.constraints.is_empty()) {
        if let Some(plan_q) = &plan_arg
            && opts.plan.is_some()
        {
            cmds.push(format!("lemmata climb run --plan {plan_q} --budget-usd 10"));
        } else {
            cmds.push(
                "lemmata climb init --split-dir splits --schema schema/questions.json".to_string(),
            );
        }
    } else if let Some(plan_q) = &plan_arg
        && opts.plan.is_some()
    {
        cmds.push(format!(
            "lemmata climb run --plan {plan_q} --resume --budget-usd 10"
        ));
    } else {
        cmds.push(format!("lemmata climb board --ledger {ledger_arg}"));
    }

    cmds
}
