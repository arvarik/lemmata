//! `lemmata climb board` as one standalone offline HTML page, built exclusively on
//! [`crate::ui::html`].
//!
//! Zero custom CSS, zero JavaScript, zero external URLs, strict Content Security Policy, and all
//! untrusted run IDs, model names, paths, and optional user rows escaped through
//! [`crate::ui::html::escape`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::engine::climb::{ChampionSlices, ClimbPlan};
use crate::engine::dataset::file_sha256_hex;
use crate::engine::ledger::{self, Constraint, LedgerRecord, Metric, Rates};
use crate::ui::html::{
    self, ChartUnit, ExampleRow, LineChart, LineSeries, Page, PointStyle, ScatterChart,
    ScatterPoint, TableCol, TableRow, Tone, TrackBaseStyle, TrackCell, TrackRow, TrackScale,
    data_table, escape, example_list, examples_included_note, figure, fmt_cost_per_1k,
    fmt_cost_usd, fmt_count, fmt_ms, fmt_pct, fmt_pct_opt, fmt_pts_delta, fmt_ratio_of_100,
    fmt_score, fmt_score_opt, fmt_secs, ident, kv_table, line_chart, metric_glossary,
    scatter_chart, track_table,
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

    // Multi-val-file warning or constraint hint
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
                format!("<div class=\"curve-fig\">\n{p}</div>\n"),
            );
        }
        (None, Some(v)) => {
            page = page.section(
                "curves",
                "Validation curves",
                format!("<div class=\"curve-fig\">\n{v}</div>\n"),
            );
        }
        (None, None) => {}
    }

    // Section 2: Seed spread strip & Learning curve over training rows
    let seed_block = build_seed_spread(opts, &short_names, baseline);
    let lc_fig = build_learning_curve(opts, &ranked_indices, baseline);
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
                format!("<div class=\"curve-fig\">\n{s}</div>\n"),
            );
        }
        (None, Some(lc)) => {
            page = page.section(
                "learning-curve",
                "Learning curve",
                format!("<div class=\"curve-fig\">\n{lc}</div>\n"),
            );
        }
        (None, None) => {}
    }

    // Section 3: Frameless runs table (+ separate defer policies table if present)
    let runs_html = build_runs_section(opts, &short_names, best_idx);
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
// Classification & short readable names
// ============================================================================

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

fn is_ranked_model(r: &LedgerRecord, sort: Metric) -> bool {
    !is_cascade(r)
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
    if let Some((base, _)) = r.model_spec.split_once('+')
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

    // 1. Prefer a stock run on the same split whose model matches the champion's base checkpoint.
    if let Some(base_hint) = &best_base
        && let Some(found) = ranked.iter().copied().find(|&i| {
            is_candidate(i)
                && on_same_split(i)
                && rows[i].model_spec.to_ascii_lowercase() == *base_hint
        })
    {
        return Some(found);
    }
    // 2. Otherwise prefer a stock run on the same split explicitly named `stock` or `base`.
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
    // 3. Otherwise the highest-ranked stock run on the same split, then any stock run.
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
        parts.push(format!(
            "{} run{}",
            fmt_count(n as u64),
            if n == 1 { "" } else { "s" }
        ));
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
        let acc = Metric::Accuracy.of(best).filter(|v| v.is_finite());
        let p95 = Metric::P95Ms.of(best).filter(|v| v.is_finite());
        let train_usd = best
            .training
            .as_ref()
            .map(|t| t.estimated_train_cost_usd)
            .filter(|v| v.is_finite() && *v > 0.0);
        let cost_1k = Metric::CostPer1kCorrect.of(best).filter(|v| v.is_finite());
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

        if let Some(ms) = p95 {
            let _ = write!(sentence, " at {} per row", fmt_ms(ms));
        }
        if let Some(usd) = train_usd {
            if usd < 0.01 {
                sentence.push_str(", for less than a cent of training");
            } else {
                let _ = write!(sentence, ", for {} of training", fmt_cost_usd(usd));
            }
        } else if let Some(c1k) = cost_1k {
            let _ = write!(
                sentence,
                ", at {} per 1,000 right answers",
                fmt_cost_per_1k(c1k)
            );
        }
        sentence.push('.');
        return (Tone::Good, verdict, sentence);
    }

    if !ranked_indices.is_empty() && !opts.constraints.is_empty() {
        let c_list: Vec<String> = opts.constraints.iter().map(Constraint::to_string).collect();
        let n = ranked_indices.len();
        let sentence = match best_unconstrained_idx {
            Some(i) => format!(
                "All {n} scored run{} broke the plan constraints ({}). Highest unconstrained: {}.",
                if n == 1 { "" } else { "s" },
                c_list.join(", "),
                short_names[i]
            ),
            None => format!(
                "All {n} scored run{} broke the plan constraints ({}).",
                if n == 1 { "" } else { "s" },
                c_list.join(", ")
            ),
        };
        return (
            Tone::Warn,
            "No run meets constraints.".to_string(),
            sentence,
        );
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
        && let Some(i) = best_unconstrained_idx
    {
        let r = &opts.board_rows[i];
        if !r.breaks.is_empty() {
            parts.push(format!("{} broke {}.", short_names[i], r.breaks.join(", ")));
        }
    }

    // Locked test result for the champion if present
    if let Some(i) = best_idx {
        let best = &opts.board_rows[i];
        let best_name = &short_names[i];
        let final_rec = opts
            .board_rows
            .iter()
            .chain(opts.all_records.iter())
            .rev()
            .find(|r| {
                r.kind == "climb_final" && r.parent_run_id.as_deref() == Some(best.run_id.as_str())
            });
        if let Some(fin) = final_rec
            && let Some(test_acc) = fin.metrics.accuracy.filter(|v| v.is_finite())
        {
            let delta_part = fin.config["accuracy_delta"]
                .as_f64()
                .filter(|v| v.is_finite())
                .map(|d| {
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
                    format!(" ({} over {base_lbl})", fmt_pts_delta(d))
                })
                .unwrap_or_default();
            parts.push(format!(
                "On the locked test split, {best_name} reaches {}{delta_part}.",
                fmt_pct(test_acc)
            ));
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
// Pareto scatter chart (`html::scatter_chart`)
// ============================================================================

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

    // Keep best run first so it always claims the clearest non-overlapping text label slot;
    // cap plotted runs on huge ledgers while always keeping best, baseline, and frontier.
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

    let x_max = plotted.iter().map(|&(_, x, _)| x).fold(1.0_f64, f64::max);
    let frontier_set: BTreeSet<usize> = frontier_indices.iter().copied().collect();

    // Order priority: best run first, then Pareto frontier, then baseline, then remaining runs.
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
    take_matching(&|i| frontier_set.contains(&i));
    take_matching(&|i| Some(i) == baseline_idx);
    ordered.extend(plotted);

    // Keep text labels clear on crowded stacks of dominated grey runs at the same latency:
    // best, frontier, and baseline runs are always labelled; an interior dominated dot sandwiched
    // directly under another labelled non-best dot skips its visible text so labels stay ordered.
    let mut labelled_non_best: Vec<(f64, f64)> = Vec::new();
    let points: Vec<ScatterPoint> = ordered
        .iter()
        .map(|&(i, x, y)| {
            let is_special =
                Some(i) == best_idx || Some(i) == baseline_idx || frontier_set.contains(&i);
            let crowded = !is_special
                && ordered.len() > 5
                && labelled_non_best
                    .iter()
                    .any(|&(lx, ly)| (x - lx).abs() < x_max * 0.12 && (y - ly).abs() < 0.085);
            let label = if crowded {
                String::new()
            } else {
                if Some(i) != best_idx {
                    labelled_non_best.push((x, y));
                }
                short_names[i].clone()
            };
            let style = if Some(i) == best_idx {
                PointStyle::New
            } else if Some(i) == baseline_idx {
                PointStyle::BaseRing
            } else {
                PointStyle::BaseDot
            };
            ScatterPoint { label, x, y, style }
        })
        .collect();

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

    let svg = scatter_chart(&ScatterChart {
        x_title: "p95 latency per row".to_string(),
        y_title: String::new(),
        x_unit: ChartUnit::Number,
        y_unit: ChartUnit::Percent,
        x_suffix: "ms".to_string(),
        y_bounds: Some((0.0, 1.0)),
        points,
        pareto_frontier: frontier_pts.clone(),
        aria_label,
    })?;

    let has_broken = ordered.iter().any(|(i, _, _)| !rows[*i].breaks.is_empty());
    let mut cap_rest = if frontier_indices.len() >= 2 {
        let fastest = frontier_indices[0];
        let accurate = *frontier_indices.last().unwrap();
        format!(
            "Dashed blue line marks the Pareto frontier: {} ({}) when low latency matters, {} ({}) for highest accuracy.",
            short_names[fastest],
            fmt_ms(frontier_pts[0].0),
            short_names[accurate],
            fmt_pct(frontier_pts.last().unwrap().1)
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
    if let Some(d) = ledger_dir {
        candidates.push(d.join("climb").join(&r.run_id).join("artifacts"));
    }
    candidates.into_iter().find(|p| p.is_dir())
}

fn read_validation_curve(artifact_dir: &Path) -> Option<Vec<(f64, f64)>> {
    let mut by_step: BTreeMap<u64, f64> = BTreeMap::new();

    // Optional step 0 from `training_manifest.json` (`results.val_pre_train.accuracy`)
    if let Ok(text) = std::fs::read_to_string(artifact_dir.join("training_manifest.json"))
        && let Ok(v) = serde_json::from_str::<Value>(&text)
        && let Some(acc) = v["results"]["val_pre_train"]["accuracy"].as_f64()
        && acc.is_finite()
        && (0.0..=1.0).contains(&acc)
    {
        by_step.insert(0, acc);
    }

    // Primary: `metrics_history.jsonl`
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

    // Fallback / step-0 fill: `events.jsonl`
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

    // Keep the winning run (highlighted in blue) + up to MAX_GREY_CURVES other fine-tunes.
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
    let label_all = total_curves <= 4;
    let mut series: Vec<LineSeries> = Vec::with_capacity(total_curves);

    // Label either every grey run (when <= 4 total) or a single "other runs" label so the
    // right-margin never crowds.
    for (pos, (i, pts)) in grey_curves.iter().enumerate() {
        let name = if label_all {
            short_names[*i].clone()
        } else if pos == 0 {
            "other runs".to_string()
        } else {
            String::new()
        };
        series.push(LineSeries {
            name,
            points: pts.clone(),
            highlight: false,
            dashed: false,
            show_dots: false,
        });
    }
    if let Some((i, pts)) = &best_curve {
        series.push(LineSeries {
            name: short_names[*i].clone(),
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
        x_bounds: None,
        y_bounds: Some((0.0, 1.0)),
        series,
        width: 460.0,
        height: 222.0,
        aria_label,
        ..LineChart::default()
    })?;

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
    Some(figure(&svg, "Validation curves.", &caption_rest))
}

// ============================================================================
// Seed spread strip (multi-seed recipes)
// ============================================================================

fn build_seed_spread(
    opts: &ClimbBoardHtmlOptions<'_>,
    short_names: &[String],
    baseline: Option<&LedgerRecord>,
) -> Option<String> {
    // Pick the highest-ranked multi-seed folded row (preferring a feasible one).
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

    // Collect individual seed scores from `all_records` (latest record per run_id).
    let mut dots: Vec<(String, f64)> = Vec::new();
    for rid in &seeds.run_ids {
        if let Some(rec) = opts.all_records.iter().rev().find(|r| r.run_id == *rid)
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

    let to_x = |v: f64| 16.0 + v.clamp(0.0, 1.0) * 428.0;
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
        "<svg class=\"chart\" viewBox=\"0 0 460 98\" role=\"img\" aria-label=\"{}\">\n",
        escape(&aria_label)
    );
    for gx in [16, 123, 230, 337, 444] {
        let _ = writeln!(
            svg,
            "<line x1=\"{gx}\" y1=\"24\" x2=\"{gx}\" y2=\"66\" class=\"grid-line\"/>"
        );
    }
    svg.push_str("<line x1=\"16\" y1=\"45\" x2=\"444\" y2=\"45\" class=\"axis-line\"/>\n");

    // Place mean label strictly inside [16, 444]
    let mean_lbl = format!("mean {}", fmt_pct(mean));
    let (mx, m_anchor, m_box) = place_strip_label(mean_x, &mean_lbl);

    if let Some(ba) = base_acc {
        let bx = to_x(ba);
        let _ = writeln!(
            svg,
            "<circle cx=\"{bx:.1}\" cy=\"45\" r=\"5\" class=\"ring-base\"><title>base: {}</title></circle>",
            escape(&fmt_pct(ba))
        );
        let base_lbl = format!("base {}", fmt_pct(ba));
        let (blx, b_anchor, b_box) = place_strip_label(bx, &base_lbl);
        let collides = b_box[0] < m_box[1] + 8.0 && m_box[0] < b_box[1] + 8.0;
        let by = if collides { 70.0 } else { 17.0 };
        let _ = writeln!(
            svg,
            "<text x=\"{blx:.1}\" y=\"{by:.0}\" font-size=\"13\" text-anchor=\"{b_anchor}\">{}</text>",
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
            "<circle cx=\"{cx:.1}\" cy=\"45\" r=\"4.5\" class=\"dot-new\"><title>{}</title></circle>",
            escape(&tip)
        );
    }
    if dots.is_empty() {
        let _ = writeln!(
            svg,
            "<circle cx=\"{mean_x:.1}\" cy=\"45\" r=\"4.5\" class=\"dot-new\"><title>{}</title></circle>",
            escape(&mean_lbl)
        );
    }
    let _ = writeln!(
        svg,
        "<text x=\"{mx:.1}\" y=\"17\" font-size=\"13\" class=\"lbl-ink\" text-anchor=\"{m_anchor}\">{}</text>",
        escape(&mean_lbl)
    );
    for (gx, anchor, lbl) in [
        (16, "start", "0 %"),
        (123, "middle", "25"),
        (230, "middle", "50"),
        (337, "middle", "75"),
        (444, "end", "100 %"),
    ] {
        let _ = writeln!(
            svg,
            "<text x=\"{gx}\" y=\"86\" font-size=\"13\" text-anchor=\"{anchor}\">{lbl}</text>"
        );
    }
    svg.push_str("</svg>");

    let range_text = if dots.len() >= 2 {
        format!(
            "Seeds range from {} to {} (mean {}, sd {:.1} pts).",
            fmt_pct(dots[0].1),
            fmt_pct(dots[dots.len() - 1].1),
            fmt_pct(mean),
            sd_pts
        )
    } else {
        format!(
            "Mean {} with sd {:.1} pts across {n} seeds.",
            fmt_pct(mean),
            sd_pts
        )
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
        ident(short)
    );
    let _ = writeln!(
        out,
        "<p class=\"note\">{} Standard deviation (sd): typical spread of one seed around the mean (lower means more repeatable runs).</p>",
        escape(&range_text)
    );
    out.push_str(&figure(&svg, "One dot per seed.", &cap_rest));
    out.push_str("</div>\n");
    Some(out)
}

/// Computes `(x, text-anchor, [left, right])` inside `[16, 444]` for a seed-strip top/bottom label.
fn place_strip_label(cx: f64, text: &str) -> (f64, &'static str, [f64; 2]) {
    let w = (text.chars().count() as f64) * 7.8;
    let half = w * 0.5;
    if cx - half < 16.0 {
        (16.0, "start", [16.0, 16.0 + w])
    } else if cx + half > 444.0 {
        (444.0, "end", [444.0 - w, 444.0])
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

fn build_learning_curve(
    opts: &ClimbBoardHtmlOptions<'_>,
    ranked_indices: &[usize],
    baseline: Option<&LedgerRecord>,
) -> Option<String> {
    let mut best_by_rows: BTreeMap<u64, f64> = BTreeMap::new();
    for &i in ranked_indices {
        let r = &opts.board_rows[i];
        let Some(rows) = extract_train_rows(r, opts.ledger_path, opts.plan_path) else {
            continue;
        };
        let Some(acc) = Metric::Accuracy
            .of(r)
            .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
        else {
            continue;
        };
        best_by_rows
            .entry(rows)
            .and_modify(|prev| {
                if acc > *prev {
                    *prev = acc;
                }
            })
            .or_insert(acc);
    }
    if best_by_rows.len() < 2 {
        return None;
    }

    let base_acc = baseline
        .and_then(|b| Metric::Accuracy.of(b))
        .filter(|v| v.is_finite() && (0.0..=1.0).contains(v));

    let mut points: Vec<(f64, f64)> = Vec::with_capacity(best_by_rows.len() + 1);
    let mut tooltips: Vec<(f64, String)> = Vec::with_capacity(best_by_rows.len() + 1);
    if let Some(ba) = base_acc {
        points.push((0.0, ba));
        tooltips.push((0.0, format!("0 rows (base): {}", fmt_pct(ba))));
    }
    for (&rows, &acc) in &best_by_rows {
        points.push((rows as f64, acc));
        tooltips.push((
            rows as f64,
            format!("{} rows: {}", fmt_count(rows), fmt_pct(acc)),
        ));
    }

    let aria_steps: Vec<String> = best_by_rows
        .iter()
        .map(|(&rows, &acc)| format!("{} rows reaches {}", fmt_count(rows), fmt_pct(acc)))
        .collect();
    let aria_label = format!(
        "Learning curve over training rows: {}.",
        aria_steps.join("; ")
    );

    let svg = line_chart(&LineChart {
        x_title: "Training rows".to_string(),
        y_title: String::new(),
        x_unit: ChartUnit::Count,
        y_unit: ChartUnit::Percent,
        x_bounds: None,
        y_bounds: Some((0.0, 1.0)),
        series: vec![LineSeries {
            name: "best".to_string(),
            points,
            highlight: true,
            dashed: false,
            show_dots: true,
        }],
        h_marker: base_acc.map(|ba| (ba, format!("base {}", fmt_pct(ba)))),
        tooltips,
        width: 460.0,
        height: 204.0,
        aria_label,
        ..LineChart::default()
    })?;

    let entries: Vec<(u64, f64)> = best_by_rows.into_iter().collect();
    let (prev_rows, prev_acc) = entries[entries.len() - 2];
    let (max_rows, max_acc) = entries[entries.len() - 1];
    let gain = max_acc - prev_acc;
    let cap_rest = if gain >= 0.03 {
        format!(
            "Rising from {} at {} rows to {} at {} rows, so more labelled rows are still likely to help.",
            fmt_pct(prev_acc),
            fmt_count(prev_rows),
            fmt_pct(max_acc),
            fmt_count(max_rows)
        )
    } else {
        format!(
            "Best accuracy moves from {} at {} rows to {} at {} rows.",
            fmt_pct(prev_acc),
            fmt_count(prev_rows),
            fmt_pct(max_acc),
            fmt_count(max_rows)
        )
    };
    Some(figure(&svg, "Learning curve over row counts.", &cap_rest))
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

fn build_runs_section(
    opts: &ClimbBoardHtmlOptions<'_>,
    short_names: &[String],
    best_idx: Option<usize>,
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
        let mut cols = vec![
            TableCol::text("Run"),
            TableCol::text("Kind"),
            TableCol::text("Split"),
        ];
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
            TableCol::num("Coverage"),
            TableCol::num("Train"),
        ]);

        let rows: Vec<TableRow> = model_indices
            .iter()
            .map(|&i| {
                let r = &opts.board_rows[i];
                let split = if is_in_sample(r) {
                    format!("{} (in-sample)", r.split_eval)
                } else {
                    r.split_eval.clone()
                };
                let mut cells = vec![short_names[i].clone(), r.kind.clone(), split];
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
                    r.cascade
                        .as_ref()
                        .map(|c| c.coverage_s1)
                        .map_or_else(|| html::DASH.to_string(), fmt_pct),
                    r.training
                        .as_ref()
                        .map(|t| t.estimated_train_cost_usd)
                        .map_or_else(|| html::DASH.to_string(), fmt_cost_usd),
                ]);

                let mut desc_parts = Vec::new();
                let trained = r.seeds.as_ref().map_or(1, |s| s.run_ids.len());
                match r.config["seeds"].as_u64() {
                    Some(planned) if planned > trained as u64 => {
                        desc_parts.push(format!("{trained} of {planned} seeds"));
                    }
                    _ if trained > 1 => {
                        let sd = r
                            .seeds
                            .as_ref()
                            .and_then(|s| s.metrics.get(&Metric::Accuracy))
                            .filter(|ms| ms.std.is_finite())
                            .map(|ms| format!(" · sd {:.1} pts", ms.std * 100.0))
                            .unwrap_or_default();
                        desc_parts.push(format!("{trained} seeds{sd}"));
                    }
                    _ => {}
                }
                if !r.breaks.is_empty() {
                    desc_parts.push(format!("breaks {}", r.breaks.join(", ")));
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
    }

    if !cascade_indices.is_empty() {
        out.push_str("<h3>System 1 with System 2 (defer policies)</h3>\n");
        let cols = [
            TableCol::text("Run"),
            TableCol::text("Split"),
            TableCol::num("Target"),
            TableCol::num("Coverage"),
            TableCol::num("With S2"),
            TableCol::num("S1 Acc"),
            TableCol::num("p95"),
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
                let s1_acc = fmt_pct_opt(Metric::Accuracy.of(r));
                let p95 = Metric::P95Ms
                    .of(r)
                    .map_or_else(|| html::DASH.to_string(), fmt_ms);
                let cost = Metric::CostPer1kCorrect
                    .of(r)
                    .map_or_else(|| html::DASH.to_string(), fmt_cost_per_1k);
                let mut tr = TableRow::new(vec![
                    short_names[i].clone(),
                    r.split_eval.clone(),
                    target,
                    cov,
                    eff,
                    s1_acc,
                    p95,
                    cost,
                ]);
                if !r.breaks.is_empty() {
                    tr = tr.with_description(format!("breaks {}", r.breaks.join(", ")));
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
    }

    let glossary = format!(
        "Macro-F1: {} NLL: {} ECE: {} Cost / 1k: {} Coverage: share of items answered by System 1 alone.",
        metric_glossary("Macro-F1")
            .unwrap_or("Equal-weight precision-recall score across labels. 1 is perfect."),
        metric_glossary("NLL").unwrap_or("Log loss on predicted probabilities. Lower is better."),
        metric_glossary("ECE").unwrap_or("How far confidence is from truth. 0 is perfect."),
        metric_glossary("Cost / 1k").unwrap_or("Serving cost per 1,000 right answers."),
    );
    let _ = writeln!(out, "<p class=\"lead-note\">{}</p>", escape(&glossary));
    out
}

// ============================================================================
// Optional champion slices (`--slice-by`)
// ============================================================================

fn build_slices_section(slices: &ChampionSlices) -> String {
    if slices.slices.is_empty() {
        return String::new();
    }
    let rows: Vec<TrackRow> = slices
        .slices
        .iter()
        .map(|s| {
            let acc_str = fmt_pct(s.accuracy);
            let ece_str = fmt_score_opt(s.ece);
            let n_str = fmt_count(s.sample_count as u64);
            TrackRow {
                label: s.slice.clone(),
                value: Some(s.accuracy),
                interval: None,
                base: None,
                is_summary: false,
                selected: true,
                value_text: acc_str.clone(),
                extra_cells: vec![
                    TrackCell::num(n_str.clone(), "support-cell"),
                    TrackCell::num(ece_str.clone(), "ci-cell"),
                ],
                aria_label: format!(
                    "Slice {}: accuracy {acc_str} across {n_str} judged answers, ECE {ece_str}.",
                    s.slice
                ),
            }
        })
        .collect();
    let mut out = format!(
        "<p class=\"note\">Champion {} on {} split.</p>\n",
        ident(strip_run_hash(&slices.run_id)),
        escape(slices.split)
    );
    out.push_str(&track_table(
        "Slice",
        TrackScale::Percent,
        TrackBaseStyle::None,
        Some("Accuracy"),
        &[("Answers", true), ("ECE", true)],
        &rows,
    ));
    out
}

// ============================================================================
// Optional `--html-examples` (champion validation mistakes, privacy-safe opt-in)
// ============================================================================

fn preds_file_for(opts: &ClimbBoardHtmlOptions<'_>, champ: &LedgerRecord) -> Option<PathBuf> {
    if champ.split_sha256.len() < 12 {
        return None;
    }
    let sha12 = &champ.split_sha256[..12];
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
    let text = std::fs::read_to_string(path).ok()?;
    let first = text.lines().next()?;
    let v: Value = serde_json::from_str(first).ok()?;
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

    // Load `id -> text` from val.jsonl.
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

    // Collect every wrong answer from the champion's predictions JSONL.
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
    out.push_str(&example_list(&rows));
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
        // Table 1: Full-precision quality metrics (compact column count for clean print)
        let has_score_mae = opts
            .board_rows
            .iter()
            .any(|r| Metric::ScoreMae.of(r).is_some());
        let has_worst_slice = opts
            .board_rows
            .iter()
            .any(|r| Metric::WorstSliceAcc.of(r).is_some());

        let mut q_cols = vec![
            TableCol::text("Run ID"),
            TableCol::text("Split"),
            TableCol::num("Accuracy"),
            TableCol::num("Macro-F1"),
            TableCol::num("NLL"),
            TableCol::num("ECE"),
            TableCol::num("AURC"),
        ];
        if has_score_mae {
            q_cols.push(TableCol::num("Score MAE"));
        }
        if has_worst_slice {
            q_cols.push(TableCol::num("Worst slice"));
        }

        let fmt_with_seed_sd = |r: &LedgerRecord, m: Metric| -> String {
            let Some(val) = m.of(r).filter(|v| v.is_finite()) else {
                return html::DASH.to_string();
            };
            let base = format_metric_full(m, val);
            if let Some(ms) = r.seeds.as_ref().and_then(|s| s.metrics.get(&m))
                && ms.std.is_finite()
            {
                let sd = match m {
                    Metric::Accuracy | Metric::WorstSliceAcc => format!("{:.2}", ms.std * 100.0),
                    _ => format!("{:.4}", ms.std),
                };
                format!("{base} ± {sd}")
            } else {
                base
            }
        };

        let q_rows: Vec<TableRow> = opts
            .board_rows
            .iter()
            .map(|r| {
                let mut cells = vec![
                    r.run_id.clone(),
                    r.split_eval.clone(),
                    fmt_with_seed_sd(r, Metric::Accuracy),
                    fmt_with_seed_sd(r, Metric::MacroF1),
                    fmt_with_seed_sd(r, Metric::Nll),
                    fmt_with_seed_sd(r, Metric::Ece),
                    fmt_with_seed_sd(r, Metric::Aurc),
                ];
                if has_score_mae {
                    cells.push(fmt_with_seed_sd(r, Metric::ScoreMae));
                }
                if has_worst_slice {
                    cells.push(fmt_with_seed_sd(r, Metric::WorstSliceAcc));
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

        // Table 2: Latency, cost, coverage, and training duration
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
                let p50 = Metric::P50Ms.of(r).map_or_else(
                    || html::DASH.to_string(),
                    |v| format_metric_full(Metric::P50Ms, v),
                );
                let p95 = Metric::P95Ms.of(r).map_or_else(
                    || html::DASH.to_string(),
                    |v| format_metric_full(Metric::P95Ms, v),
                );
                let s1 = r
                    .cascade
                    .as_ref()
                    .map(|c| c.system1_cost_per_1k_usd)
                    .filter(|v| v.is_finite())
                    .map_or_else(|| html::DASH.to_string(), |v| format!("${v:.4}"));
                let c1k = Metric::CostPer1kCorrect.of(r).map_or_else(
                    || html::DASH.to_string(),
                    |v| format_metric_full(Metric::CostPer1kCorrect, v),
                );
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
        .filter_map(|(idx, r)| Some((idx, r.seeds.as_ref()?)))
        .flat_map(|(idx, seeds)| {
            let recipe = short_names[idx].clone();
            seeds.run_ids.iter().filter_map(move |rid| {
                let rec = opts.all_records.iter().rev().find(|x| x.run_id == *rid)?;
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
            let broken: Vec<String> = opts
                .constraints
                .iter()
                .filter(|c| !c.holds(r))
                .map(Constraint::to_string)
                .collect();
            let reason = if !broken.is_empty() {
                format!("breaks {}", broken.join(", "))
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

    // Cost rates from plan, or first record's config.rates, or defaults.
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

    // Unique split & schema SHA-256 hashes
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

    // Per-run full IDs, model specs, and hyperparameters (capped cleanly on massive ledgers)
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
            // Standalone ledger without a climb plan: suggest `compare --paired` with real paths.
            let split_arg = opts
                .plan
                .map(|p| shell_quote(&display_path(&p.split_dir)))
                .unwrap_or_else(|| "splits".to_string());
            let cand_arg = champ
                .artifact_dir
                .as_deref()
                .map(|p| shell_quote(&display_path(p)))
                .unwrap_or_else(|| shell_quote(&champ.model_spec));
            let mut cmd =
                format!("lemmata compare --paired --candidate {cand_arg} --split-dir {split_arg}");
            if let Some(base) = baseline {
                let _ = write!(cmd, " --base {}", shell_quote(&base.model_spec));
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
    } else if opts.board_rows.is_empty() {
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
        cmds.push(format!(
            "lemmata climb board --ledger {ledger_arg} --pareto"
        ));
    }

    cmds
}
