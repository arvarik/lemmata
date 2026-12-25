//! The report of a training run, as one standalone offline HTML file and as Markdown.
//!
//! Built exclusively on [`crate::ui::html`]: zero custom CSS, zero JavaScript, strict
//! [`crate::ui::html::CSP_STATIC`], and zero network requests. Every untrusted string (model name,
//! question name, file path, hardware name, setting) goes through [`html::escape`] / [`html::ident`]
//! / [`html::prose`] (or `md` for Markdown).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde_json::Value;

use super::html::{
    self, ChartUnit, LegendKind, LineChart, LineSeries, MetricItem, Page, ProportionRow, TableCol,
    TableRow, Tone, TrackBaseStyle, TrackCell, TrackLegendItem, TrackRow, TrackScale, data_table,
    details_block, escape, fmt_cost_usd, fmt_count, fmt_pct, fmt_pct_opt, fmt_pts_delta,
    fmt_ratio_of_100, fmt_score, fmt_score_delta, fmt_score_opt, fmt_secs, ident, kv_table,
    line_chart, metric_glossary, metric_strip, proportion_bars, thin_points, track_legend,
    track_table,
};
use super::progress::{ActivitySecs, Event, EventKind, EventTail, QuestionMetrics};
use super::{clean, clock};
use crate::engine::cache::replace_file;
use crate::model::TrainingManifest;

/// How many points of a line have a hover tooltip and a row in the legacy Markdown table.
const ROWS: usize = 24;

/// Maximum per-question small-multiple panels shown directly above the fold; any remaining
/// questions are always included in the folded `All validation steps` per-question table.
const MAX_VISIBLE_MULTIPLES: usize = 9;

/// Optional command-line context used to render real file paths in the `Next:` footer and lead note.
#[derive(Debug, Clone, Default)]
pub struct ReportContext {
    pub checkpoint: String,
    pub schema: PathBuf,
    pub split_dir: Option<PathBuf>,
    pub val: Option<PathBuf>,
    pub artifacts: PathBuf,
}

/// Writes `training_report.html` and `training_report.md` atomically beside `artifacts`, from the
/// manifest and the events that a finished training left in there. Returns the path of the HTML
/// file.
pub fn write_training_report(artifacts: &Path, cost_usd: Option<f64>) -> Result<PathBuf> {
    write_training_report_with_options(artifacts, cost_usd, None, None)
}

/// Writes `training_report.html` and `training_report.md` atomically beside `artifacts`, and when
/// `html_out` is given, also writes the standalone HTML atomically to `html_out`. Returns `html_out`
/// if provided, else `<out>/training_report.html`.
pub fn write_training_report_with_options(
    artifacts: &Path,
    cost_usd: Option<f64>,
    html_out: Option<&Path>,
    ctx: Option<&ReportContext>,
) -> Result<PathBuf> {
    let page = TrainingPage::read(artifacts, cost_usd, ctx)?;
    let html_text = page.to_html();
    let md_text = page.legacy_report.to_markdown();

    let default_html = artifacts.with_file_name("training_report.html");
    let markdown = default_html.with_extension("md");
    for (path, text) in [(&default_html, &html_text), (&markdown, &md_text)] {
        replace_file(path, |out| {
            out.write_all(text.as_bytes())?;
            Ok(())
        })
        .with_context(|| format!("Cannot write {}", path.display()))?;
    }

    if let Some(dest) = html_out {
        if dest != default_html {
            if let Some(parent) = dest.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)
                    .with_context(|| format!("Cannot create {}", parent.display()))?;
            }
            replace_file(dest, |out| {
                out.write_all(html_text.as_bytes())?;
                Ok(())
            })
            .with_context(|| format!("Cannot write {}", dest.display()))?;
        }
        return Ok(dest.to_path_buf());
    }
    Ok(default_html)
}

// ============================================================================
// Public legacy `Report` API (kept intact for existing tests and Markdown export)
// ============================================================================

/// An empty part is left out.
#[derive(Debug, Clone, Default)]
pub struct Report {
    pub title: String,
    pub metrics: Vec<Metric>,
    /// The events of the run, for its loss and validation curves.
    pub events: Vec<Event>,
    /// Model, data hashes, settings, hardware, time, and cost, by name.
    pub facts: Vec<(String, String)>,
}

/// A validation metric of the trained model.
#[derive(Debug, Clone, Default)]
pub struct Metric {
    pub name: String,
    pub unit: Unit,
    pub value: f64,
    /// What it was before training.
    pub before: Option<f64>,
    pub lower_is_better: bool,
}

/// How a number is written.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Unit {
    /// `0.842`
    #[default]
    Number,
    /// A fraction of 1, as `84.2 %` (HTML) or `84.2%` (Markdown)
    Share,
    /// `1,204`
    Count,
}

type Point = (f64, f64);

impl Report {
    fn from_manifest(run: &TrainingManifest, events: Vec<Event>, cost_usd: Option<f64>) -> Self {
        let number = |when: &str, key: &str| run.results.get(when)?.get(key)?.as_f64();
        let metrics = [
            ("Accuracy", "accuracy", Unit::Share, false),
            ("Macro-F1", "macro_f1", Unit::Share, false),
            ("Loss", "nll", Unit::Number, true),
            ("NLL", "true_nll", Unit::Number, true),
            ("ECE", "ece", Unit::Number, true),
        ];
        let metric = |(name, key, unit, lower_is_better): (&str, &str, Unit, bool)| {
            Some(Metric {
                name: name.to_string(),
                unit,
                value: number("val_best_raw", key)?,
                before: number("val_pre_train", key),
                lower_is_better,
            })
        };

        let text = |v: &Value| match v {
            Value::Null => None,
            Value::String(s) => Some(s.clone()),
            v => Some(v.to_string()),
        };
        let result = |key: &str| run.results.get(key).and_then(text);
        let (base, data, method) = (&run.base_model, &run.dataset_provenance, &run.method);
        let split = |rows: usize, sha256: &str| {
            format!("{} rows, SHA-256 {sha256}", fmt_count(rows as u64))
        };
        let (val, cal) = (data.val.as_ref(), data.cal.as_ref());
        let secs = run.environment.get("wall_time_secs");
        let facts = [
            ("Base model", Some(base.repo_id.clone())),
            ("Revision", base.hf_revision.clone()),
            (
                "Method",
                Some(match method.r {
                    Some(rank) => format!("{}, rank {rank}", method.mode),
                    None => method.mode.clone(),
                }),
            ),
            ("Longest input", base.max_len.map(|n| format!("{n} tokens"))),
            (
                "Training data",
                Some(split(data.train.rows, &data.train.file_sha256)),
            ),
            (
                "Validation data",
                val.map(|s| split(s.rows, &s.file_sha256)),
            ),
            (
                "Calibration data",
                cal.map(|s| split(s.rows, &s.file_sha256)),
            ),
            (
                "Schema",
                Some(format!("SHA-256 {}", run.schema.schema_sha256)),
            ),
            (
                "Best step",
                result("best_step")
                    .zip(result("last_step"))
                    .map(|(best, last)| format!("{best} of {last}")),
            ),
            ("Diverged", result("diverged")),
            ("Hardware", run.environment.get("gpu_name").and_then(text)),
            ("Training time", secs.and_then(Value::as_f64).map(clock)),
            ("Estimated cost", cost_usd.map(fmt_cost_usd)),
            (
                "Prepared by",
                Some(format!("lemmata {}", run.created_by_lemmata_version)),
            ),
        ];
        let settings = run.hyperparameters.iter();
        let settings = settings.map(|(name, value)| (name.as_str(), text(value)));
        let fact = |(name, value): (&str, Option<String>)| Some((name.to_string(), value?));
        Self {
            title: format!("Training report: {}", run.run_id),
            metrics: metrics.into_iter().filter_map(metric).collect(),
            events,
            facts: facts.into_iter().chain(settings).filter_map(fact).collect(),
        }
    }

    fn fact_value(&self, key: &str) -> Option<&str> {
        self.facts
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    /// One standalone offline HTML file using [`crate::ui::html`].
    pub fn to_html(&self) -> String {
        let kicker_left = self
            .fact_value("Base model")
            .unwrap_or("lemmata training")
            .to_string();
        let mut right_parts = vec!["training".to_string()];
        if let Some(hw) = self.fact_value("Hardware") {
            right_parts.push(hw.to_string());
        }
        if let Some(t) = self.fact_value("Training time") {
            right_parts.push(t.to_string());
        }
        let kicker_right = right_parts.join(" · ");

        let mut page = Page::new(&self.title, kicker_left, kicker_right, &self.title);
        if !self.metrics.is_empty() {
            page = page.lead_note(
                "Training chose its best step on this data, so these numbers flatter the model. \
                 Data that it has never seen is the real check.",
            );
        }

        // Curves above the fold
        let chart_blocks: Vec<Block> = [self.loss(), self.quality()]
            .into_iter()
            .flatten()
            .collect();
        if !chart_blocks.is_empty() {
            let figures: String = chart_blocks.iter().map(Block::figure_html).collect();
            let body = if chart_blocks.len() > 1 {
                format!("<div class=\"charts-2\">\n{figures}</div>\n")
            } else {
                figures
            };
            page = page.section_sr_heading("curves", "Training curves", body);
        }

        if let Some(summary) = self.summary_html() {
            page = page.section("validation", "On the validation data", summary);
        }

        if !self.facts.is_empty() {
            let kv_rows: Vec<(String, String, bool)> = self
                .facts
                .iter()
                .map(|(k, v)| {
                    let is_code = matches!(k.as_str(), "Base model" | "Revision" | "Schema")
                        || v.contains("SHA-256");
                    (k.clone(), v.clone(), is_code)
                })
                .collect();
            page = page.details("About this run", kv_table(&kv_rows));
        }

        page.render()
    }

    /// The same report without the charts, for a pull request or a model card.
    pub fn to_markdown(&self) -> String {
        let mut out = format!("# {}\n", md(&self.title));
        out.extend(self.blocks().iter().map(Block::markdown));
        out
    }

    fn blocks(&self) -> Vec<Block> {
        let facts = self.facts.iter();
        let facts = facts.map(|(name, value)| vec![Some(name.clone()), Some(value.clone())]);
        let facts = table("About this run", 2, &["Fact", "Value"], facts.collect());
        let blocks = [self.summary(), self.loss(), self.quality(), facts];
        blocks.into_iter().flatten().collect()
    }

    fn summary_html(&self) -> Option<String> {
        if self.metrics.is_empty() {
            return None;
        }
        let has_before = self.metrics.iter().any(|m| m.before.is_some());
        let has_change = self
            .metrics
            .iter()
            .any(|m| m.before.is_some_and(|b| (m.value - b).is_finite()));
        let mut cols = vec![TableCol::text("Metric"), TableCol::num("Trained")];
        if has_before {
            cols.push(TableCol::num("Before training"));
        }
        if has_change {
            cols.push(TableCol::num("Change"));
        }
        let rows: Vec<TableRow> = self
            .metrics
            .iter()
            .map(|m| {
                let mut cells = vec![m.name.clone(), m.unit.html_text(m.value)];
                if has_before {
                    cells.push(
                        m.before
                            .map_or_else(|| html::DASH.to_string(), |b| m.unit.html_text(b)),
                    );
                }
                if has_change {
                    let delta = m
                        .before
                        .map(|b| m.value - b)
                        .filter(|d| d.is_finite())
                        .map_or_else(|| html::DASH.to_string(), |d| m.unit.html_delta(d));
                    cells.push(delta);
                }
                let mut row = TableRow::new(cells);
                if let Some(desc) = metric_glossary(&m.name) {
                    row = row.with_description(desc);
                }
                row
            })
            .collect();
        Some(data_table("Validation metrics", &cols, &rows, true))
    }

    fn summary(&self) -> Option<Block> {
        let row = |m: &Metric| {
            let delta = m.before.map(|b| m.value - b).filter(|d| d.is_finite());
            let change = delta.map(|delta| {
                let text = match m.unit {
                    Unit::Share => Unit::Share.md_text(delta).replace('%', " pts"),
                    unit => unit.md_text(delta),
                };
                if !text.contains(|c| ('1'..='9').contains(&c)) {
                    return "the same".to_string();
                }
                let better = (delta < 0.0) == m.lower_is_better;
                let sign = if delta > 0.0 { "+" } else { "" };
                format!("{sign}{text}, {}", if better { "better" } else { "worse" })
            });
            vec![
                Some(m.name.clone()),
                Some(m.unit.md_text(m.value)),
                m.before.map(|b| m.unit.md_text(b)),
                change,
            ]
        };
        let head = ["Metric", "Trained", "Before training", "Change"];
        let rows = self.metrics.iter().map(row).collect();
        let mut block = table("On the validation data", 1, &head, rows)?;
        block.note = "Training chose its best step on this data, so these numbers flatter the \
                      model. Data that it has never seen is the real check."
            .to_string();
        Some(block)
    }

    /// The numbers of one field over the steps.
    fn curve(&self, kind: EventKind, field: fn(&Event) -> Option<f64>) -> Vec<Point> {
        let events = self.events.iter().filter(|e| e.kind == kind);
        // A run that went on from a checkpoint did some steps twice. The last time counts.
        let steps: BTreeMap<u64, f64> = events.filter_map(|e| Some((e.step?, field(e)?))).collect();
        steps
            .into_iter()
            .map(|(step, y)| (step as f64, y))
            .collect()
    }

    fn loss(&self) -> Option<Block> {
        let lines = vec![
            (
                "Training",
                self.curve(EventKind::Step, |e| e.train_loss),
                false,
                false,
            ),
            (
                "Validation",
                self.curve(EventKind::Eval, |e| e.val_loss),
                true,
                false,
            ),
            (
                "Validation NLL",
                self.curve(EventKind::Eval, |e| e.val_true_nll),
                true,
                true,
            ),
        ];
        self.chart("Loss during training", ("Loss", Unit::Number), lines)
    }

    fn quality(&self) -> Option<Block> {
        let lines = vec![
            (
                "Accuracy",
                self.curve(EventKind::Eval, |e| e.val_acc),
                true,
                false,
            ),
            (
                "Macro-F1",
                self.curve(EventKind::Eval, |e| e.val_macro_f1),
                false,
                false,
            ),
        ];
        let y = ("Accuracy and macro-F1", Unit::Share);
        self.chart("Validation quality during training", y, lines)
    }

    fn chart(
        &self,
        title: &'static str,
        (y_label, y_unit): (&'static str, Unit),
        raw_lines: Vec<(&'static str, Vec<Point>, bool, bool)>,
    ) -> Option<Block> {
        let lines: Vec<_> = raw_lines
            .into_iter()
            .filter(|(_, pts, _, _)| !pts.is_empty())
            .collect();
        if lines.is_empty() {
            return None;
        }
        let best = self
            .events
            .iter()
            .rev()
            .find(|e| e.is_best == Some(true))
            .and_then(|e| e.step)
            .map(|step| step as f64);

        let some = lines.iter().flat_map(|(_, pts, _, _)| sample(pts, ROWS));
        let mut steps: Vec<f64> = some.map(|p| p.0).collect();
        steps.sort_by(f64::total_cmp);
        steps.dedup();

        let (mut md_rows, mut html_rows, mut tips) = (Vec::new(), Vec::new(), Vec::new());
        for step in steps {
            let step_str = Unit::Count.md_text(step);
            let mut md_row = vec![step_str.clone()];
            let mut html_row = vec![step_str.clone()];
            let mut tip = Vec::new();
            for (name, points, _, _) in &lines {
                let y = points.iter().rfind(|p| p.0 == step).map(|p| p.1);
                let md_val = y.map_or_else(|| html::DASH.to_string(), |v| y_unit.md_text(v));
                let html_val = y.map_or_else(|| html::DASH.to_string(), |v| y_unit.html_text(v));
                if y.is_some() {
                    tip.push(format!("{name} {html_val}"));
                }
                md_row.push(md_val);
                html_row.push(html_val);
            }
            tips.push((step, format!("Step {step_str}: {}", tip.join(", "))));
            md_rows.push(md_row);
            html_rows.push(html_row);
        }

        let non_finite = lines
            .iter()
            .flat_map(|(_, pts, _, _)| pts.iter())
            .filter(|p| !(p.1.is_finite() && p.1.abs() < 1e100))
            .count();
        let note = match non_finite {
            0 => String::new(),
            1 => "One value is not a finite number.".to_string(),
            n => format!("{n} values are not finite numbers."),
        };

        let mut words = format!("{title}. {y_label} by training step.");
        for (name, points, _, _) in &lines {
            let (first, last) = (points[0], points[points.len() - 1]);
            words += &format!(
                " {name}: {} at step {}, {} at step {}.",
                y_unit.html_text(first.1),
                Unit::Count.md_text(first.0),
                y_unit.html_text(last.1),
                Unit::Count.md_text(last.0)
            );
        }
        if let Some(b) = best {
            words += &format!(
                " The best validation was at step {}.",
                Unit::Count.md_text(b)
            );
        }

        let series: Vec<LineSeries> = lines
            .iter()
            .map(|(name, points, highlight, dashed)| LineSeries {
                name: (*name).to_string(),
                points: points.clone(),
                highlight: *highlight,
                dashed: *dashed,
                show_dots: false,
            })
            .collect();
        let chart = LineChart {
            x_title: "Training step".to_string(),
            y_title: y_label.to_string(),
            x_unit: ChartUnit::Count,
            y_unit: match y_unit {
                Unit::Share => ChartUnit::Percent,
                Unit::Number => ChartUnit::Number,
                Unit::Count => ChartUnit::Count,
            },
            series,
            v_marker: best.map(|b| (b, format!("best, step {}", Unit::Count.md_text(b)))),
            tooltips: tips,
            width: 520.0,
            height: 288.0,
            aria_label: words,
            ..LineChart::default()
        };
        let svg = line_chart(&chart).unwrap_or_default();
        let names = lines.iter().map(|(name, ..)| (*name).to_string());
        Some(Block {
            title: title.to_string(),
            note,
            chart: svg,
            head: ["Step".to_string()].into_iter().chain(names).collect(),
            names: 0,
            rows: md_rows,
            html_rows,
        })
    }
}

// ============================================================================
// P5 U1 Training HTML Page (`design/training.html`)
// ============================================================================

struct TrainingPage {
    manifest: TrainingManifest,
    raw_manifest: Value,
    events: Vec<Event>,
    cost_usd: Option<f64>,
    ctx: Option<ReportContext>,
    legacy_report: Report,
}

impl TrainingPage {
    fn read(artifacts: &Path, cost_usd: Option<f64>, ctx: Option<&ReportContext>) -> Result<Self> {
        let manifest = TrainingManifest::load(artifacts)?;
        let raw_manifest = std::fs::read_to_string(artifacts.join("training_manifest.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(&s).ok())
            .unwrap_or(Value::Null);
        let path = artifacts.join("events.jsonl");
        let events = EventTail::new(&path)
            .read()
            .with_context(|| format!("Cannot read {}", path.display()))?;
        let legacy_report = Report::from_manifest(&manifest, events.clone(), cost_usd);
        Ok(Self {
            manifest,
            raw_manifest,
            events,
            cost_usd,
            ctx: ctx.cloned(),
            legacy_report,
        })
    }

    fn trained_as_flag(&self, key: &str) -> Option<&Value> {
        self.raw_manifest.get("trained_as")?.get("flags")?.get(key)
    }

    fn is_smoke_test(&self) -> bool {
        self.manifest
            .hyperparameters
            .get("smoke_test")
            .and_then(Value::as_bool)
            .or_else(|| self.trained_as_flag("smoke_test").and_then(Value::as_bool))
            .unwrap_or(false)
    }

    fn max_steps_limit(&self) -> Option<u64> {
        self.manifest
            .hyperparameters
            .get("max_steps")
            .and_then(Value::as_u64)
            .or_else(|| self.trained_as_flag("max_steps").and_then(Value::as_u64))
    }

    fn interruption_reason(&self) -> Option<String> {
        self.raw_manifest
            .get("interruption_reason")
            .and_then(Value::as_str)
            .map(clean)
            .filter(|s| !s.is_empty())
    }

    fn res_u64(&self, key: &str) -> Option<u64> {
        self.manifest.results.get(key)?.as_u64()
    }

    fn res_f64(&self, when: &str, key: &str) -> Option<f64> {
        self.manifest
            .results
            .get(when)?
            .get(key)?
            .as_f64()
            .filter(|v| v.is_finite())
    }

    fn env_str(&self, key: &str) -> Option<String> {
        self.manifest
            .environment
            .get(key)?
            .as_str()
            .map(clean)
            .filter(|s| !s.is_empty())
    }

    fn env_f64(&self, key: &str) -> Option<f64> {
        self.manifest
            .environment
            .get(key)?
            .as_f64()
            .filter(|v| v.is_finite())
    }

    fn env_u64(&self, key: &str) -> Option<u64> {
        self.manifest.environment.get(key)?.as_u64()
    }

    fn hp_str(&self, key: &str) -> Option<String> {
        match self.manifest.hyperparameters.get(key)? {
            Value::Null => None,
            Value::String(s) => Some(clean(s)),
            v => Some(v.to_string()),
        }
    }

    fn parse_pq_map(val: Option<&Value>) -> BTreeMap<String, QuestionMetrics> {
        let mut out = BTreeMap::new();
        let Some(obj) = val.and_then(Value::as_object) else {
            return out;
        };
        for (qid, entry) in obj {
            let Some(m) = entry.as_object() else { continue };
            let f = |k: &str| m.get(k).and_then(Value::as_f64).filter(|v| v.is_finite());
            out.insert(
                clean(qid),
                QuestionMetrics {
                    loss: f("loss"),
                    true_nll: f("true_nll"),
                    accuracy: f("accuracy"),
                    macro_f1: f("macro_f1"),
                    ece: f("ece"),
                    n: m.get("n").and_then(Value::as_u64),
                },
            );
        }
        out
    }

    fn activity_secs(&self) -> Option<ActivitySecs> {
        if let Some(obj) = self
            .manifest
            .environment
            .get("activity_secs")
            .and_then(Value::as_object)
        {
            let get = |k: &str| {
                obj.get(k)
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .unwrap_or(0.0)
            };
            let act = ActivitySecs {
                forward_backward: get("forward_backward"),
                load_setup: get("load_setup"),
                batching_tokens: get("batching_tokens"),
                validation: get("validation"),
                checkpoints: get("checkpoints"),
            };
            if act.total() > 0.0 {
                return Some(act);
            }
        }
        self.events
            .iter()
            .rev()
            .find_map(|e| e.activity_secs.clone())
            .filter(|a| a.total() > 0.0)
    }

    fn gpu_util_series(&self) -> Vec<(f64, f64)> {
        let mut by_step: BTreeMap<u64, f64> = BTreeMap::new();
        for ev in &self.events {
            if ev.kind == EventKind::Step
                && let (Some(step), Some(u)) = (ev.step, ev.gpu_util_pct)
                && u.is_finite()
                && (0.0..=100.0).contains(&u)
            {
                by_step.insert(step, u);
            }
        }
        by_step.into_iter().map(|(s, u)| (s as f64, u)).collect()
    }

    fn median_gpu_util(&self, series: &[(f64, f64)]) -> Option<f64> {
        if let Some(m) = self.env_f64("median_gpu_util_pct")
            && (0.0..=100.0).contains(&m)
        {
            return Some(m);
        }
        median_slice(&series.iter().map(|p| p.1).collect::<Vec<_>>())
    }

    fn median_tok_per_sec(&self) -> Option<f64> {
        if let Some(t) = self.env_f64("median_tok_per_sec")
            && t > 0.0
        {
            return Some(t);
        }
        let samples: Vec<f64> = self
            .events
            .iter()
            .filter(|e| e.kind == EventKind::Step)
            .filter_map(|e| e.tok_per_sec)
            .filter(|v| v.is_finite() && *v > 0.0)
            .collect();
        median_slice(&samples)
    }

    fn peak_vram_gb(&self) -> Option<(f64, f64)> {
        let total = self.env_f64("vram_gb").or_else(|| {
            self.events
                .iter()
                .rev()
                .find_map(|e| e.gpu_vram_total_gb)
                .filter(|v| v.is_finite() && *v > 0.0)
        })?;
        if total <= 0.0 {
            return None;
        }
        let used = self.env_f64("peak_vram_gb").or_else(|| {
            self.events
                .iter()
                .filter_map(|e| e.gpu_vram_gb)
                .filter(|v| v.is_finite() && *v >= 0.0)
                .reduce(f64::max)
        })?;
        Some((used.min(total), total))
    }

    fn shown_cost_usd(&self) -> Option<f64> {
        if self
            .env_str("gpu_name")
            .is_some_and(|g| g.eq_ignore_ascii_case("cpu"))
        {
            return None;
        }
        self.cost_usd.filter(|c| c.is_finite() && *c > 0.0)
    }

    fn display_model_name(&self) -> String {
        let raw = clean(&self.manifest.base_model.repo_id);
        let short = raw.rsplit('/').next().unwrap_or(&raw);
        if short.is_empty() {
            clean(&self.manifest.run_id)
        } else {
            short.to_string()
        }
    }

    fn method_label(&self) -> String {
        let mode = match self.manifest.method.mode.to_ascii_lowercase().as_str() {
            "lora" => "LoRA".to_string(),
            "dora" => "DoRA".to_string(),
            "full" => "full fine-tune".to_string(),
            other => clean(other),
        };
        match self.manifest.method.r {
            Some(r) => format!("{mode} rank {r}"),
            None => mode,
        }
    }

    /// Collect all questions observed across manifest and eval events, in deterministic order.
    fn question_names(&self) -> Vec<String> {
        let mut names = BTreeMap::<String, ()>::new();
        for q in Self::parse_pq_map(self.manifest.results.get("val_best_per_question")).into_keys()
        {
            names.insert(q, ());
        }
        for q in
            Self::parse_pq_map(self.manifest.results.get("val_pre_train_per_question")).into_keys()
        {
            names.insert(q, ());
        }
        for ev in &self.events {
            if let Some(pq) = &ev.per_question {
                for q in pq.keys() {
                    names.insert(q.clone(), ());
                }
            }
        }
        names.into_keys().collect()
    }

    fn to_html(&self) -> String {
        let model_short = self.display_model_name();
        let method_lbl = self.method_label();
        let hw = self.env_str("gpu_name");
        let kicker_left = match &hw {
            Some(g) => format!("{model_short}, {method_lbl} · {g}"),
            None => format!("{model_short}, {method_lbl}"),
        };

        let train_rows = self.manifest.dataset_provenance.train.rows;
        let val_rows = self
            .res_u64("val_total_rows")
            .map(|n| n as usize)
            .or_else(|| {
                self.manifest
                    .dataset_provenance
                    .val
                    .as_ref()
                    .map(|v| v.rows)
            });
        let mut right_parts = vec!["training".to_string()];
        let split_part = match val_rows {
            Some(v) => format!(
                "{} train rows, {} val rows",
                fmt_count(train_rows as u64),
                fmt_count(v as u64)
            ),
            None => format!("{} train rows", fmt_count(train_rows as u64)),
        };
        right_parts.push(split_part);
        let kicker_right = right_parts.join(" · ");

        let title = format!("Training run: {model_short} ({method_lbl}) | lemmata");

        let best_step = self.res_u64("best_step").unwrap_or_else(|| {
            self.events
                .iter()
                .rev()
                .find(|e| e.is_best == Some(true))
                .and_then(|e| e.step)
                .unwrap_or(0)
        });
        let last_step = self.res_u64("last_step").unwrap_or_else(|| {
            self.events
                .iter()
                .filter_map(|e| e.step)
                .max()
                .unwrap_or(best_step)
        });
        let wall_secs = self.env_f64("wall_time_secs");
        let status_lc = self.manifest.status.to_ascii_lowercase();
        let is_interrupted = status_lc.starts_with("interrupted");
        let is_failed = status_lc.starts_with("failed");
        let interruption_reason = self.interruption_reason();
        let diverged = self
            .manifest
            .results
            .get("diverged")
            .and_then(Value::as_str)
            .map(clean)
            .filter(|s| !s.is_empty());
        let early_stopped = self
            .manifest
            .results
            .get("early_stopped")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let max_steps_hit = self.max_steps_limit().is_some_and(|ms| last_step >= ms);

        let before_acc = self.res_f64("val_pre_train", "accuracy");
        let best_acc = self.res_f64("val_best_raw", "accuracy");

        let (tone, verdict_word) = if is_failed {
            (Tone::Bad, "Failed.")
        } else if is_interrupted {
            (Tone::Warn, "Interrupted.")
        } else if diverged.is_some() {
            (Tone::Bad, "Diverged.")
        } else if best_step == 0 && last_step > 0 {
            (Tone::Warn, "No improvement.")
        } else if before_acc.zip(best_acc).is_some_and(|(b, a)| a < b - 0.005) {
            (Tone::Warn, "Lower validation accuracy.")
        } else if max_steps_hit && !early_stopped {
            (Tone::Warn, "Reached step limit.")
        } else {
            (Tone::Good, "Converged cleanly.")
        };

        let acc_phrase = match (before_acc, best_acc) {
            (Some(b), Some(a)) => {
                let b_r = (b.clamp(0.0, 1.0) * 100.0).round() as u32;
                let a_r = (a.clamp(0.0, 1.0) * 100.0).round() as u32;
                if a_r > b_r {
                    format!("Validation accuracy climbed from {b_r} to {a_r} of 100")
                } else if a_r < b_r {
                    format!("Validation accuracy moved from {b_r} to {a_r} of 100")
                } else {
                    format!("Validation accuracy stayed at {}", fmt_ratio_of_100(a))
                }
            }
            (None, Some(a)) => format!("Validation accuracy reached {}", fmt_ratio_of_100(a)),
            _ if is_failed => "Training failed before finishing".to_string(),
            _ if is_interrupted => "Training stopped before finishing".to_string(),
            _ => "Training finished".to_string(),
        };
        let step_phrase = if last_step > 0 {
            if is_interrupted || is_failed {
                format!(" at step {}", fmt_count(last_step))
            } else {
                format!(
                    " at best step {} of {}",
                    fmt_count(best_step),
                    fmt_count(last_step)
                )
            }
        } else {
            String::new()
        };
        let wall_nb = wall_secs.map(|s| fmt_secs(s).replace(' ', "\u{00a0}"));
        let time_cost_phrase = match (wall_nb, self.shown_cost_usd()) {
            (Some(s), Some(c)) => format!(", in {s} ({})", fmt_cost_usd(c)),
            (Some(s), None) => format!(", in {s}"),
            (None, Some(c)) => format!(" ({})", fmt_cost_usd(c)),
            (None, None) => String::new(),
        };
        let headline = format!("{acc_phrase}{step_phrase}{time_cost_phrase}.");

        let mut page = Page::new(title, kicker_left, kicker_right, headline)
            .verdict(tone, verdict_word)
            .nowrap_next_flags(true);

        let gpu_series = self.gpu_util_series();
        let med_gpu = self.median_gpu_util(&gpu_series);
        let activity = self.activity_secs();

        if let Some(reason) = &diverged {
            page = page.hint(format!("! {reason}"));
        } else if let Some(reason) = &interruption_reason
            && is_interrupted
        {
            page = page.hint(format!("! {reason}"));
        } else if !is_interrupted
            && !is_failed
            && let Some(hint) = self.build_hint(
                hw.as_deref(),
                med_gpu,
                activity.as_ref(),
                best_step,
                last_step,
            )
        {
            page = page.hint(hint);
        }

        // Lead methodological note
        let val_name = self
            .ctx
            .as_ref()
            .and_then(|c| c.val.as_ref())
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "val.jsonl".to_string());
        let test_name = self
            .ctx
            .as_ref()
            .and_then(|c| c.split_dir.as_ref())
            .map(|d| d.join("test.jsonl").display().to_string())
            .unwrap_or_else(|| "test.jsonl".to_string());
        let mut lead = if is_interrupted {
            "Training stopped before exporting a final adapter. Re-run with --resume to continue from the last checkpoint."
                .to_string()
        } else if is_failed {
            "Training did not complete, so no final adapter was exported.".to_string()
        } else {
            format!(
                "Training picked step {} on {val_name}, so these validation numbers flatter the model. \
                 Evaluate on {test_name} for the real check.",
                fmt_count(best_step)
            )
        };
        if !is_interrupted
            && !is_failed
            && let (Some(ev_r), Some(tot_r)) = (
                self.res_u64("val_eval_rows"),
                self.res_u64("val_total_rows"),
            )
            && ev_r < tot_r
        {
            let _ = write!(
                lead,
                " Mid-run checks used a fixed sample of {} val rows; the final evaluation scored all {} rows.",
                fmt_count(ev_r),
                fmt_count(tot_r)
            );
        }
        page = page.lead_note(lead);

        // Section 1: Per-question small multiples (or unified P5-style overall curves on legacy runs)
        let questions = self.question_names();
        if !questions.is_empty() {
            if let Some(sec_html) =
                self.render_per_question_curves(&questions, best_step, last_step)
            {
                page = page.section("curves", "Loss and accuracy by question", sec_html);
            }
        } else if let Some(sec_html) = self.render_overall_curves(best_step, last_step) {
            page = page.section_sr_heading("curves", "Training curves", sec_html);
        }

        // Section 2: Hardware and where time went (when GPU telemetry or activity breakdown exists)
        if let Some(hw_html) = self.render_hardware_and_time(
            hw.as_deref(),
            &gpu_series,
            med_gpu,
            activity.as_ref(),
            wall_secs,
            last_step,
            early_stopped,
        ) {
            page = page.section("hw", "Hardware and where time went", hw_html);
        }

        // Section 3: Validation summary track + 4-item glossary metric strip
        if let Some(val_html) = self.render_validation_summary(&questions, best_step) {
            let heading = format!(
                "Validation summary (step 0 to best step {})",
                fmt_count(best_step)
            );
            page = page.section("val", heading, val_html);
        }

        // Folded 1: All validation steps (+ per-question table when available)
        if let Some(steps_html) = self.render_all_validation_steps(&questions, best_step) {
            page = page.details("All validation steps", steps_html);
        }

        // Folded 2: Settings and fingerprints
        let kv_html = self.render_settings_and_fingerprints();
        if !kv_html.is_empty() {
            page = page.details("Settings and fingerprints", kv_html);
        }

        // Next: copyable commands with real file paths
        for cmd in self.next_commands() {
            page = page.next_cmd(cmd);
        }

        page.render()
    }

    fn build_hint(
        &self,
        hw: Option<&str>,
        med_gpu: Option<f64>,
        activity: Option<&ActivitySecs>,
        best_step: u64,
        last_step: u64,
    ) -> Option<String> {
        if self.is_smoke_test() || last_step < 4 {
            return None;
        }
        let is_gpu = hw.is_some_and(|g| !g.eq_ignore_ascii_case("cpu"));
        if is_gpu
            && let Some(u) = med_gpu
            && u < 70.0
        {
            let gpu = hw.unwrap_or("GPU");
            return Some(format!(
                "! Most of the {gpu} sat idle during training (median {:.0} % load). Try a larger --batch-size to train faster.",
                u
            ));
        }
        if let Some(act) = activity {
            let tot = act.total();
            let overhead = act.load_setup + act.batching_tokens;
            if tot >= 30.0 && overhead / tot > 0.25 {
                let pct = ((overhead / tot) * 100.0).round() as u64;
                return Some(format!(
                    "! Setup and batching took {pct} % of wall time. Keeping splits on local SSD or increasing --batch-size can reduce overhead."
                ));
            }
        }
        let best_loss = self.res_f64("val_best_raw", "nll");
        let last_eval_loss = self
            .events
            .iter()
            .rev()
            .find(|e| e.kind == EventKind::Eval && e.val_scope.as_deref() != Some("full"))
            .and_then(|e| e.val_loss)
            .filter(|v| v.is_finite());
        if last_step > best_step
            && let (Some(bl), Some(ll)) = (best_loss, last_eval_loss)
            && bl > 0.0
            && ll > bl * 1.15
        {
            return Some(format!(
                "! Validation loss rose after best step {}. Fewer --epochs or lower --patience can save training time.",
                fmt_count(best_step)
            ));
        }
        None
    }

    fn render_per_question_curves(
        &self,
        questions: &[String],
        best_step: u64,
        last_step: u64,
    ) -> Option<String> {
        // Build per-question time series from events (using the last attempt at any repeated step).
        let mut train_overall: BTreeMap<u64, f64> = BTreeMap::new();
        let mut train_per_q: BTreeMap<String, BTreeMap<u64, f64>> = BTreeMap::new();
        let mut val_loss_per_q: BTreeMap<String, BTreeMap<u64, f64>> = BTreeMap::new();
        let mut val_acc_per_q: BTreeMap<String, BTreeMap<u64, f64>> = BTreeMap::new();

        for ev in &self.events {
            let Some(step) = ev.step else { continue };
            if ev.kind == EventKind::Step {
                if let Some(tl) = ev.train_loss.filter(|v| v.is_finite() && *v >= 0.0) {
                    train_overall.insert(step, tl);
                }
                if let Some(tq) = &ev.train_loss_per_question {
                    for (qid, &loss) in tq {
                        if loss.is_finite() && loss >= 0.0 {
                            train_per_q
                                .entry(qid.clone())
                                .or_default()
                                .insert(step, loss);
                        }
                    }
                }
            } else if ev.kind == EventKind::Eval
                && ev.val_scope.as_deref() != Some("full")
                && let Some(pq) = &ev.per_question
            {
                for (qid, qm) in pq {
                    if let Some(l) = qm.loss.filter(|v| v.is_finite() && *v >= 0.0) {
                        val_loss_per_q
                            .entry(qid.clone())
                            .or_default()
                            .insert(step, l);
                    }
                    if let Some(a) = qm.accuracy.filter(|v| v.is_finite()) {
                        val_acc_per_q
                            .entry(qid.clone())
                            .or_default()
                            .insert(step, a.clamp(0.0, 1.0));
                    }
                }
            }
        }

        // Seed from manifest if `events.jsonl` was truncated or minimal (e.g., 1-step smoke).
        let pre_pq = Self::parse_pq_map(self.manifest.results.get("val_pre_train_per_question"));
        let best_pq = Self::parse_pq_map(self.manifest.results.get("val_best_per_question"));
        for q in questions {
            if let Some(qm) = pre_pq.get(q) {
                if let Some(l) = qm.loss.filter(|v| v.is_finite() && *v >= 0.0) {
                    val_loss_per_q
                        .entry(q.clone())
                        .or_default()
                        .entry(0)
                        .or_insert(l);
                }
                if let Some(a) = qm.accuracy.filter(|v| v.is_finite()) {
                    val_acc_per_q
                        .entry(q.clone())
                        .or_default()
                        .entry(0)
                        .or_insert(a.clamp(0.0, 1.0));
                }
            }
            if let Some(qm) = best_pq.get(q) {
                if let Some(l) = qm.loss.filter(|v| v.is_finite() && *v >= 0.0) {
                    val_loss_per_q
                        .entry(q.clone())
                        .or_default()
                        .entry(best_step)
                        .or_insert(l);
                }
                if let Some(a) = qm.accuracy.filter(|v| v.is_finite()) {
                    val_acc_per_q
                        .entry(q.clone())
                        .or_default()
                        .entry(best_step)
                        .or_insert(a.clamp(0.0, 1.0));
                }
            }
        }

        let visible: Vec<&String> = questions.iter().take(MAX_VISIBLE_MULTIPLES).collect();
        let has_any = visible.iter().any(|q| {
            !val_loss_per_q.get(*q).is_none_or(BTreeMap::is_empty)
                || !val_acc_per_q.get(*q).is_none_or(BTreeMap::is_empty)
        });
        if !has_any {
            return None;
        }

        // Unified Loss Y-axis scale across ALL panels so small multiples are directly comparable.
        let max_loss = visible
            .iter()
            .flat_map(|q| {
                let vl = val_loss_per_q
                    .get(*q)
                    .into_iter()
                    .flat_map(|m| m.values().copied());
                let tl_map = train_per_q.get(*q).unwrap_or(&train_overall);
                vl.chain(tl_map.values().copied())
            })
            .filter(|v| v.is_finite() && *v < 1e6)
            .fold(0.5_f64, f64::max);
        let loss_ymax = nice_loss_ceiling(max_loss);

        let max_step = visible
            .iter()
            .flat_map(|q| {
                val_loss_per_q
                    .get(*q)
                    .into_iter()
                    .flat_map(|m| m.keys().copied())
                    .chain(
                        val_acc_per_q
                            .get(*q)
                            .into_iter()
                            .flat_map(|m| m.keys().copied()),
                    )
            })
            .chain(train_overall.keys().copied())
            .chain([best_step, last_step])
            .max()
            .unwrap_or(0);

        let mut out = track_legend(&[
            TrackLegendItem::new(LegendKind::TrainLine, "train loss"),
            TrackLegendItem::new(LegendKind::ValLine, "validation (loss / accuracy)"),
            TrackLegendItem::new(
                LegendKind::BestStep,
                format!("best step {}", fmt_count(best_step)),
            ),
        ]);

        // For 1 question, lay out Loss and Val accuracy side-by-side (2 columns) to avoid a blank right half.
        if visible.len() == 1 {
            let q = visible[0];
            let t_pts: Vec<(f64, f64)> = train_per_q
                .get(q)
                .filter(|m| !m.is_empty())
                .unwrap_or(&train_overall)
                .iter()
                .map(|(&s, &v)| (s as f64, v))
                .collect();
            let vl_pts: Vec<(f64, f64)> = val_loss_per_q
                .get(q)
                .into_iter()
                .flat_map(|m| m.iter().map(|(&s, &v)| (s as f64, v)))
                .collect();
            let va_pts: Vec<(f64, f64)> = val_acc_per_q
                .get(q)
                .into_iter()
                .flat_map(|m| m.iter().map(|(&s, &v)| (s as f64, v)))
                .collect();
            let best_q = best_pq.get(q);
            let _ = writeln!(out, "<h3>{}</h3>", ident(q));
            let loss_svg = single_panel_loss_svg(
                q,
                &t_pts,
                &vl_pts,
                &[],
                best_step,
                max_step,
                loss_ymax,
                best_q.and_then(|m| m.loss),
            );
            let has_acc = !va_pts.is_empty() || best_q.and_then(|m| m.accuracy).is_some();
            if has_acc {
                let acc_svg = single_panel_acc_svg(
                    q,
                    &va_pts,
                    best_step,
                    max_step,
                    best_q.and_then(|m| m.accuracy),
                );
                let _ = writeln!(
                    out,
                    "<div class=\"charts-2 curves-2\">\n<figure>\n{loss_svg}\n</figure>\n<figure>\n{acc_svg}\n</figure>\n</div>"
                );
            } else {
                let _ = writeln!(
                    out,
                    "<div class=\"chart-solo\">\n<figure>\n{loss_svg}\n</figure>\n</div>"
                );
            }
            return Some(out);
        }

        let grid_cls = match visible.len() {
            2 => "charts-2 curves-2",
            _ => "multiples-3",
        };
        let _ = writeln!(out, "<div class=\"{grid_cls}\">");
        for q in &visible {
            let t_pts: Vec<(f64, f64)> = train_per_q
                .get(*q)
                .filter(|m| !m.is_empty())
                .unwrap_or(&train_overall)
                .iter()
                .map(|(&s, &v)| (s as f64, v))
                .collect();
            let vl_pts: Vec<(f64, f64)> = val_loss_per_q
                .get(*q)
                .into_iter()
                .flat_map(|m| m.iter().map(|(&s, &v)| (s as f64, v)))
                .collect();
            let va_pts: Vec<(f64, f64)> = val_acc_per_q
                .get(*q)
                .into_iter()
                .flat_map(|m| m.iter().map(|(&s, &v)| (s as f64, v)))
                .collect();
            let best_q = best_pq.get(*q);
            let svg = per_question_svg(
                q, &t_pts, &vl_pts, &va_pts, best_step, max_step, loss_ymax, best_q,
            );
            let _ = writeln!(
                out,
                "<div>\n<h3>{}</h3>\n<figure>\n{svg}\n</figure>\n</div>",
                ident(q)
            );
        }
        out.push_str("</div>\n");
        if questions.len() > MAX_VISIBLE_MULTIPLES {
            let _ = writeln!(
                out,
                "<p class=\"note\">Showing {} of {} questions above. All {} questions are in All validation steps below.</p>",
                MAX_VISIBLE_MULTIPLES,
                questions.len(),
                questions.len()
            );
        }
        Some(out)
    }

    /// Unified P5-style overall Loss and Val accuracy charts for legacy `events.jsonl` runs that
    /// lack `per_question` metrics (zero overlapping labels, tight x-axis, no redundant tables).
    fn render_overall_curves(&self, best_step: u64, last_step: u64) -> Option<String> {
        let mut train_loss: BTreeMap<u64, f64> = BTreeMap::new();
        let mut val_loss: BTreeMap<u64, f64> = BTreeMap::new();
        let mut val_nll: BTreeMap<u64, f64> = BTreeMap::new();
        let mut val_acc: BTreeMap<u64, f64> = BTreeMap::new();

        for ev in &self.events {
            let Some(step) = ev.step else { continue };
            match ev.kind {
                EventKind::Step => {
                    if let Some(l) = ev.train_loss.filter(|v| v.is_finite() && *v >= 0.0) {
                        train_loss.insert(step, l);
                    }
                }
                EventKind::Eval if ev.val_scope.as_deref() != Some("full") => {
                    if let Some(l) = ev.val_loss.filter(|v| v.is_finite() && *v >= 0.0) {
                        val_loss.insert(step, l);
                    }
                    if let Some(n) = ev.val_true_nll.filter(|v| v.is_finite() && *v >= 0.0) {
                        val_nll.insert(step, n);
                    }
                    if let Some(a) = ev.val_acc.filter(|v| v.is_finite()) {
                        val_acc.insert(step, a.clamp(0.0, 1.0));
                    }
                }
                _ => {}
            }
        }

        let has_loss = !train_loss.is_empty() || !val_loss.is_empty() || !val_nll.is_empty();
        let has_acc = !val_acc.is_empty();
        if !has_loss && !has_acc {
            return None;
        }

        let show_nll = !val_nll.is_empty()
            && val_nll
                .iter()
                .any(|(s, n)| val_loss.get(s).is_none_or(|l| (*n - *l).abs() > 1e-4));

        let max_step = train_loss
            .keys()
            .chain(val_loss.keys())
            .chain(val_nll.keys())
            .chain(val_acc.keys())
            .copied()
            .chain([best_step, last_step])
            .max()
            .unwrap_or(0);

        let max_loss = train_loss
            .values()
            .chain(val_loss.values())
            .chain(if show_nll {
                val_nll.values()
            } else {
                Default::default()
            })
            .copied()
            .filter(|v| v.is_finite() && *v < 1e6)
            .fold(0.5_f64, f64::max);
        let loss_ymax = nice_loss_ceiling(max_loss);

        let mut leg = Vec::new();
        if !train_loss.is_empty() {
            leg.push(TrackLegendItem::new(LegendKind::TrainLine, "train loss"));
        }
        if !val_loss.is_empty() || has_acc {
            leg.push(TrackLegendItem::new(
                LegendKind::ValLine,
                "validation (loss / accuracy)",
            ));
        }
        if show_nll {
            leg.push(TrackLegendItem::new(
                LegendKind::BoundLine,
                "validation NLL",
            ));
        }
        leg.push(TrackLegendItem::new(
            LegendKind::BestStep,
            format!("best step {}", fmt_count(best_step)),
        ));
        let mut out = track_legend(&leg);

        let t_pts: Vec<(f64, f64)> = train_loss.iter().map(|(&s, &v)| (s as f64, v)).collect();
        let vl_pts: Vec<(f64, f64)> = val_loss.iter().map(|(&s, &v)| (s as f64, v)).collect();
        let vn_pts: Vec<(f64, f64)> = if show_nll {
            val_nll.iter().map(|(&s, &v)| (s as f64, v)).collect()
        } else {
            Vec::new()
        };
        let va_pts: Vec<(f64, f64)> = val_acc.iter().map(|(&s, &v)| (s as f64, v)).collect();

        let mut figs = Vec::new();
        if has_loss {
            let svg = single_panel_loss_svg(
                "Overall",
                &t_pts,
                &vl_pts,
                &vn_pts,
                best_step,
                max_step,
                loss_ymax,
                self.res_f64("val_best_raw", "nll"),
            );
            figs.push(format!(
                "<figure>\n{svg}\n<figcaption><strong>Loss during training</strong></figcaption>\n</figure>\n"
            ));
        }
        if has_acc {
            let svg = single_panel_acc_svg(
                "Overall",
                &va_pts,
                best_step,
                max_step,
                self.res_f64("val_best_raw", "accuracy"),
            );
            figs.push(format!(
                "<figure>\n{svg}\n<figcaption><strong>Validation accuracy during training</strong></figcaption>\n</figure>\n"
            ));
        }
        if figs.len() > 1 {
            let _ = writeln!(
                out,
                "<div class=\"charts-2 curves-2\">\n{}</div>",
                figs.concat()
            );
        } else {
            let _ = writeln!(out, "<div class=\"chart-solo\">\n{}</div>", figs.concat());
        }
        Some(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_hardware_and_time(
        &self,
        hw: Option<&str>,
        gpu_series: &[(f64, f64)],
        med_gpu: Option<f64>,
        activity: Option<&ActivitySecs>,
        wall_secs: Option<f64>,
        last_step: u64,
        early_stopped: bool,
    ) -> Option<String> {
        let peak_vram = self.peak_vram_gb();
        let med_tps = self.median_tok_per_sec();
        let rss_gb = self.env_f64("peak_host_rss_gb");

        let has_gpu_panel = !gpu_series.is_empty() || peak_vram.is_some();
        let has_time_panel = activity.is_some();
        if !has_gpu_panel && !has_time_panel {
            return None;
        }

        let left_panel = if has_gpu_panel {
            let gpu_name = hw.unwrap_or("GPU");
            let svg = gpu_load_and_memory_svg(gpu_name, gpu_series, med_gpu, peak_vram, last_step);
            let mut cap_parts = Vec::new();
            if let Some(tps) = med_tps {
                cap_parts.push(format!(
                    "Median throughput {} tok/s on {gpu_name}",
                    fmt_count(tps.round() as u64)
                ));
            } else {
                cap_parts.push(format!("Trained on {gpu_name}"));
            }
            if let Some((used, total)) = peak_vram {
                let free = (total - used).max(0.0);
                cap_parts.push(format!("{free:.1} GB of VRAM stays unused"));
            }
            if let Some(rss) = rss_gb {
                cap_parts.push(format!("peak host RAM {rss:.1} GB"));
            }
            Some(format!(
                "<figure>\n{svg}\n<figcaption><strong>GPU load and memory.</strong> {}.</figcaption>\n</figure>\n",
                escape(&cap_parts.join("; "))
            ))
        } else {
            None
        };

        let right_panel = if let Some(act) = activity {
            let total = act.total().max(1e-6);
            let shown_wall = wall_secs.unwrap_or(total);
            let eval_passes = self.env_u64("eval_passes").unwrap_or_else(|| {
                self.events
                    .iter()
                    .filter(|e| e.kind == EventKind::Eval)
                    .count() as u64
            });
            let val_label = if eval_passes > 0 {
                format!("Validation ({} passes)", fmt_count(eval_passes))
            } else {
                "Validation".to_string()
            };
            let buckets = [
                ("Forward & backward".to_string(), act.forward_backward, true),
                ("Model load & setup".to_string(), act.load_setup, false),
                (
                    "CPU batching & tokens".to_string(),
                    act.batching_tokens,
                    false,
                ),
                (val_label, act.validation, false),
                ("Checkpoints & export".to_string(), act.checkpoints, false),
            ];
            let rows: Vec<ProportionRow> = buckets
                .into_iter()
                .map(|(label, secs, highlight)| {
                    let s = if secs.is_finite() && secs > 0.0 {
                        secs
                    } else {
                        0.0
                    };
                    let share = (s / total).clamp(0.0, 1.0);
                    let pct = (share * 100.0).round() as u64;
                    let val_text = format!("{} ({pct} %)", fmt_secs(s));
                    let aria = format!(
                        "{label}: {}, {pct} percent of active training time.",
                        fmt_secs(s)
                    );
                    ProportionRow {
                        label,
                        share,
                        value_text: val_text,
                        highlight,
                        aria_label: aria,
                    }
                })
                .collect();

            let mut note = String::new();
            if early_stopped {
                let pat = self.res_u64("patience").unwrap_or(3);
                let bad = self.res_u64("bad_evals").unwrap_or(pat);
                note = format!(
                    "Early stopping triggered at step {} after {} evaluations without improving validation loss (patience {}).",
                    fmt_count(last_step),
                    fmt_count(bad),
                    fmt_count(pat)
                );
            } else if last_step > 0 {
                let step_word = if last_step == 1 { "step" } else { "steps" };
                let mut extra = vec![format!(
                    "Completed {} optimizer {step_word}.",
                    fmt_count(last_step)
                )];
                if !has_gpu_panel {
                    if let Some(tps) = med_tps {
                        extra.push(format!(
                            "Median speed {} tok/s.",
                            fmt_count(tps.round() as u64)
                        ));
                    }
                    if let Some(rss) = rss_gb {
                        extra.push(format!("Peak host RAM {rss:.1} GB."));
                    }
                }
                note = extra.join(" ");
            }
            let note_html = if note.is_empty() {
                String::new()
            } else {
                format!("<p class=\"note\">{}</p>\n", escape(&note))
            };
            let panel_cls = if has_gpu_panel {
                "time-panel"
            } else {
                "time-panel time-panel-solo"
            };
            Some(format!(
                "<div class=\"{panel_cls}\">\n<h3>Where the {} went</h3>\n{}{note_html}</div>\n",
                escape(&fmt_secs(shown_wall)),
                proportion_bars(&rows)
            ))
        } else {
            None
        };

        match (left_panel, right_panel) {
            (Some(l), Some(r)) => Some(format!("<div class=\"charts-2\">\n{l}{r}</div>\n")),
            (Some(l), None) => Some(format!("<div class=\"chart-solo\">\n{l}</div>\n")),
            (None, Some(r)) => Some(r),
            (None, None) => None,
        }
    }

    fn render_validation_summary(&self, questions: &[String], best_step: u64) -> Option<String> {
        let before_acc = self.res_f64("val_pre_train", "accuracy");
        let best_acc = self.res_f64("val_best_raw", "accuracy");
        let before_f1 = self.res_f64("val_pre_train", "macro_f1");
        let best_f1 = self.res_f64("val_best_raw", "macro_f1");
        let before_loss = self.res_f64("val_pre_train", "nll");
        let best_loss = self.res_f64("val_best_raw", "nll");
        let before_nll = self.res_f64("val_pre_train", "true_nll");
        let best_nll = self.res_f64("val_best_raw", "true_nll");
        let before_ece = self.res_f64("val_pre_train", "ece");
        let best_ece = self.res_f64("val_best_raw", "ece");

        if best_acc.is_none()
            && best_f1.is_none()
            && best_loss.is_none()
            && best_nll.is_none()
            && best_ece.is_none()
        {
            return None;
        }

        let mut out = String::new();
        if best_acc.is_some() {
            out.push_str("<div class=\"training-track\">\n");
            out.push_str(&track_legend(&[
                TrackLegendItem::new(LegendKind::BaseRing, "before training (step 0)"),
                TrackLegendItem::new(
                    LegendKind::NewDot,
                    format!("best checkpoint (step {})", fmt_count(best_step)),
                ),
            ]));
            let mut rows = Vec::new();
            let overall_delta = before_acc.zip(best_acc).map(|(b, a)| a - b);
            rows.push(TrackRow {
                label: "All answers (val)".to_string(),
                value: best_acc,
                interval: None,
                base: before_acc,
                is_summary: true,
                selected: true,
                value_text: fmt_pct_opt(best_acc),
                extra_cells: vec![
                    TrackCell::num(fmt_pct_opt(before_acc), "base-cell").with_data_label("Before"),
                    TrackCell::num(fmt_pct_opt(best_acc), "new-cell").with_data_label("Best"),
                    TrackCell::num(
                        overall_delta.map_or_else(|| html::DASH.to_string(), fmt_pts_delta),
                        "delta-cell",
                    ),
                ],
                aria_label: format!(
                    "All validation answers: {} before training to {} at step {}.",
                    fmt_pct_opt(before_acc),
                    fmt_pct_opt(best_acc),
                    fmt_count(best_step)
                ),
            });

            if questions.len() >= 2 {
                let pre_pq =
                    Self::parse_pq_map(self.manifest.results.get("val_pre_train_per_question"));
                let best_pq =
                    Self::parse_pq_map(self.manifest.results.get("val_best_per_question"));
                for q in questions {
                    let b_a = pre_pq.get(q).and_then(|m| m.accuracy);
                    let a_a = best_pq.get(q).and_then(|m| m.accuracy);
                    if a_a.is_none() {
                        continue;
                    }
                    let d = b_a.zip(a_a).map(|(b, a)| a - b);
                    rows.push(TrackRow {
                        label: q.clone(),
                        value: a_a,
                        interval: None,
                        base: b_a,
                        is_summary: false,
                        selected: true,
                        value_text: fmt_pct_opt(a_a),
                        extra_cells: vec![
                            TrackCell::num(fmt_pct_opt(b_a), "base-cell").with_data_label("Before"),
                            TrackCell::num(fmt_pct_opt(a_a), "new-cell").with_data_label("Best"),
                            TrackCell::num(
                                d.map_or_else(|| html::DASH.to_string(), fmt_pts_delta),
                                "delta-cell",
                            ),
                        ],
                        aria_label: format!(
                            "{q}: {} before training to {} at step {}.",
                            fmt_pct_opt(b_a),
                            fmt_pct_opt(a_a),
                            fmt_count(best_step)
                        ),
                    });
                }
            }
            out.push_str(&track_table(
                "Split",
                TrackScale::Percent,
                TrackBaseStyle::Ring,
                None,
                &[("Before", true), ("Best", true), ("Change", true)],
                &rows,
            ));
            out.push_str("</div>\n");
        }

        let mut strip = Vec::new();
        let mut push_metric = |name: &str, best: Option<f64>, before: Option<f64>, desc: &str| {
            if let Some(v) = best {
                let mut item = MetricItem::new(name, fmt_score(v)).with_description(desc);
                if best_step > 0
                    && let Some(b) = before
                    && (v - b).abs() >= 5e-4
                {
                    item = item.with_sub_note(format!("from {}", fmt_score(b)));
                }
                strip.push(item);
            }
        };
        push_metric(
            "Macro-F1",
            best_f1,
            before_f1,
            metric_glossary("Macro-F1")
                .unwrap_or("Equal-weight precision-recall score across labels. 1 is perfect."),
        );
        push_metric(
            "Validation loss",
            best_loss,
            before_loss,
            "Training objective on val (stopping target). Lower is better.",
        );
        push_metric(
            "Validation NLL",
            best_nll,
            before_nll,
            "Log loss on true labels. Lower is better.",
        );
        push_metric(
            "Validation ECE",
            best_ece,
            before_ece,
            "How far confidence is from truth. 0 is perfect.",
        );
        if !strip.is_empty() {
            out.push_str(&metric_strip(&strip));
        }

        (!out.is_empty()).then_some(out)
    }

    fn render_all_validation_steps(&self, questions: &[String], best_step: u64) -> Option<String> {
        let mut train_by_step: BTreeMap<u64, f64> = BTreeMap::new();
        let mut eval_by_step: BTreeMap<u64, &Event> = BTreeMap::new();
        let mut full_eval: Option<&Event> = None;

        for ev in &self.events {
            let Some(step) = ev.step else { continue };
            match ev.kind {
                EventKind::Step => {
                    if let Some(tl) = ev.train_loss.filter(|v| v.is_finite()) {
                        train_by_step.insert(step, tl);
                    }
                }
                EventKind::Eval => {
                    if ev.val_scope.as_deref() == Some("full") {
                        full_eval = Some(ev);
                    } else {
                        eval_by_step.insert(step, ev);
                    }
                }
                _ => {}
            }
        }

        let mut out = String::new();
        if !eval_by_step.is_empty() {
            let cols = vec![
                TableCol::num("Step"),
                TableCol::num("Train loss"),
                TableCol::num("Val loss"),
                TableCol::num("Val NLL"),
                TableCol::num("Val acc"),
                TableCol::num("Macro-F1"),
                TableCol::num("ECE"),
            ];
            let mut rows = Vec::new();
            for (step, ev) in &eval_by_step {
                let is_best = *step == best_step;
                let step_label = if is_best {
                    format!("{} (best)", fmt_count(*step))
                } else {
                    fmt_count(*step)
                };
                let tr = if *step == 0 {
                    html::DASH.to_string()
                } else {
                    train_by_step
                        .range(..=*step)
                        .next_back()
                        .map_or_else(|| html::DASH.to_string(), |(_, &v)| fmt_score(v))
                };
                let mut row = TableRow::new(vec![
                    step_label,
                    tr,
                    fmt_score_opt(ev.val_loss),
                    fmt_score_opt(ev.val_true_nll),
                    fmt_pct_opt(ev.val_acc),
                    fmt_score_opt(ev.val_macro_f1),
                    fmt_score_opt(ev.val_ece),
                ]);
                if is_best {
                    row = row.summary();
                }
                rows.push(row);
            }
            if let Some(fev) = full_eval {
                rows.push(
                    TableRow::new(vec![
                        format!("{} (full val)", fmt_count(best_step)),
                        html::DASH.to_string(),
                        fmt_score_opt(fev.val_loss),
                        fmt_score_opt(fev.val_true_nll),
                        fmt_pct_opt(fev.val_acc),
                        fmt_score_opt(fev.val_macro_f1),
                        fmt_score_opt(fev.val_ece),
                    ])
                    .summary(),
                );
            }
            out.push_str(&data_table(
                "Validation metrics by step",
                &cols,
                &rows,
                false,
            ));
        }

        // Full per-question table at best step (covers all questions even when > MAX_VISIBLE_MULTIPLES)
        let pre_pq = Self::parse_pq_map(self.manifest.results.get("val_pre_train_per_question"));
        let best_pq = Self::parse_pq_map(self.manifest.results.get("val_best_per_question"));
        if !questions.is_empty() && !best_pq.is_empty() {
            let cols = vec![
                TableCol::text("Question"),
                TableCol::num("Count"),
                TableCol::num("Before acc"),
                TableCol::num("Best acc"),
                TableCol::num("Change"),
                TableCol::num("Val loss"),
                TableCol::num("Macro-F1"),
                TableCol::num("ECE"),
            ];
            let mut rows = Vec::new();
            for q in questions {
                let Some(bm) = best_pq.get(q) else { continue };
                let pm = pre_pq.get(q);
                let b_acc = pm.and_then(|m| m.accuracy);
                let delta = b_acc.zip(bm.accuracy).map(|(b, a)| a - b);
                rows.push(TableRow::new(vec![
                    q.clone(),
                    bm.n.map_or_else(|| html::DASH.to_string(), fmt_count),
                    fmt_pct_opt(b_acc),
                    fmt_pct_opt(bm.accuracy),
                    delta.map_or_else(|| html::DASH.to_string(), fmt_pts_delta),
                    fmt_score_opt(bm.loss),
                    fmt_score_opt(bm.macro_f1),
                    fmt_score_opt(bm.ece),
                ]));
            }
            if !rows.is_empty() {
                let _ = writeln!(
                    out,
                    "<h3>Per-question validation metrics (best step {})</h3>",
                    fmt_count(best_step)
                );
                out.push_str(&data_table(
                    "Per-question validation metrics",
                    &cols,
                    &rows,
                    false,
                ));
            }
        }

        (!out.is_empty()).then_some(out)
    }

    fn render_settings_and_fingerprints(&self) -> String {
        let m = &self.manifest;
        let mut rows: Vec<(String, String, bool)> = Vec::new();

        rows.push(("Run ID".to_string(), m.run_id.clone(), true));

        let base_val = match &m.base_model.hf_revision {
            Some(rev) if !rev.is_empty() => format!("{} (revision {rev})", m.base_model.repo_id),
            _ => m.base_model.repo_id.clone(),
        };
        rows.push(("Base model".to_string(), base_val, true));

        let mut method_parts = vec![self.method_label()];
        if let Some(a) = m.method.lora_alpha {
            method_parts.push(format!("alpha {a}"));
        }
        if m.method.use_rslora {
            method_parts.push("rsLoRA".to_string());
        }
        if m.method.lora_dropout > 0.0 && m.method.lora_dropout.is_finite() {
            method_parts.push(format!("dropout {}", m.method.lora_dropout));
        }
        rows.push(("Method".to_string(), method_parts.join(", "), false));

        // Batch & precision
        let mut bp = Vec::new();
        if let Some(bs) = self.hp_str("batch_size") {
            bp.push(format!("batch_size {bs}"));
        }
        if let Some(ga) = self.hp_str("grad_accum") {
            bp.push(format!("grad_accum {ga}"));
        }
        if let Some(eff) = self.hp_str("effective_batch_size") {
            bp.push(format!("effective {eff}"));
        }
        if let Some(p) = self.hp_str("precision") {
            bp.push(p);
        }
        if let Some(a) = self.hp_str("attn_implementation") {
            bp.push(a);
        }
        if let Some(ml) = m.base_model.max_len {
            bp.push(format!("max_len {ml}"));
        }
        if !bp.is_empty() {
            rows.push(("Batch & precision".to_string(), bp.join(", "), false));
        }

        // Optimizer & schedule
        let mut opt = Vec::new();
        for (k, lbl) in [
            ("lr_lora", "lr_lora"),
            ("lr_head", "lr_head"),
            ("weight_decay", "weight_decay"),
            ("warmup_ratio", "warmup"),
            ("epochs", "epochs"),
            ("max_steps", "max_steps"),
            ("max_train_rows", "max_train_rows"),
            ("seed", "seed"),
        ] {
            if let Some(v) = self.hp_str(k) {
                opt.push(format!("{lbl} {v}"));
            }
        }
        if !opt.is_empty() {
            rows.push(("Optimizer & schedule".to_string(), opt.join(", "), false));
        }

        // Regularization
        let mut reg = Vec::new();
        for (k, lbl) in [
            ("label_smoothing", "label_smoothing"),
            ("neftune_alpha", "neftune_alpha"),
            ("class_weights", "class_weights"),
            ("focal_gamma", "focal_gamma"),
        ] {
            if let Some(v) = self.hp_str(k) {
                reg.push(format!("{lbl} {v}"));
            }
        }
        if !reg.is_empty() {
            rows.push(("Regularization".to_string(), reg.join(", "), false));
        }

        // Calibration temperatures
        if let Some(cal) = m.results.get("cal_post_temp").and_then(Value::as_object) {
            let mut parts = Vec::new();
            if let Some(temps) = cal
                .get("fitted_temperatures")
                .or_else(|| cal.get("temperatures"))
                .and_then(Value::as_object)
            {
                for (b, t) in temps {
                    if let Some(v) = t.as_f64().filter(|v| v.is_finite()) {
                        parts.push(format!("{b} {v:.3}"));
                    }
                }
            }
            if let Some(ece) = cal
                .get("ece")
                .or_else(|| cal.get("ece_after"))
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite())
            {
                parts.push(format!("post-temp cal ECE {ece:.3}"));
            }
            if !parts.is_empty() {
                rows.push(("Cal temperatures".to_string(), parts.join(", "), false));
            }
        }

        // Provenance hashes
        rows.push((
            "Train split SHA-256".to_string(),
            m.dataset_provenance.train.file_sha256.clone(),
            true,
        ));
        if let Some(v) = &m.dataset_provenance.val {
            rows.push(("Val split SHA-256".to_string(), v.file_sha256.clone(), true));
        }
        if let Some(c) = &m.dataset_provenance.cal {
            rows.push(("Cal split SHA-256".to_string(), c.file_sha256.clone(), true));
        }
        rows.push((
            "Schema SHA-256".to_string(),
            m.schema.schema_sha256.clone(),
            true,
        ));
        if let Some(sha) = &m.artifacts.adapter_safetensors_sha256 {
            rows.push(("Adapter SHA-256".to_string(), sha.clone(), true));
        } else if let Some(sha) = &m.artifacts.merged_safetensors_header_sha256 {
            rows.push(("Merged weights SHA-256".to_string(), sha.clone(), true));
        }

        // Environment summary
        let mut env_parts = Vec::new();
        if let Some(gpu) = self.env_str("gpu_name") {
            match self.env_f64("vram_gb").filter(|v| *v > 0.0) {
                Some(gb) => env_parts.push(format!("{gpu} ({gb:.1} GB)")),
                None => env_parts.push(gpu),
            }
        }
        if let Some(tv) = self.env_str("torch_version") {
            env_parts.push(format!("PyTorch {tv}"));
        }
        if let Some(rss) = self.env_f64("peak_host_rss_gb") {
            env_parts.push(format!("peak RAM {rss:.1} GB"));
        }
        env_parts.push(format!("lemmata {}", m.created_by_lemmata_version));
        if let Some(c) = self.shown_cost_usd() {
            env_parts.push(format!("est. cost {}", fmt_cost_usd(c)));
        }
        rows.push(("Environment".to_string(), env_parts.join(", "), false));

        kv_table(&rows)
    }

    fn next_commands(&self) -> Vec<String> {
        let Some(ctx) = &self.ctx else {
            return Vec::new();
        };
        let ckpt = clean(&ctx.checkpoint);
        let art = ctx.artifacts.display();
        let schema = ctx.schema.display();
        let test_path = ctx
            .split_dir
            .as_ref()
            .map(|d| d.join("test.jsonl").display().to_string())
            .unwrap_or_else(|| "test.jsonl".to_string());
        let mut cmds = vec![format!(
            "lemmata eval -c {ckpt} --adapter {art} --file {test_path} --schema {schema} --html-out eval.html"
        )];
        if let Some(dir) = &ctx.split_dir {
            cmds.push(format!(
                "lemmata compare --paired --base {ckpt} --candidate {art} --split-dir {} --schema {schema} --html-out compare.html",
                dir.display()
            ));
        }
        cmds
    }
}

// ============================================================================
// P5 Custom Inline SVGs (100% strict XML + allowlisted attributes + viewBox-safe)
// ============================================================================

fn nice_loss_ceiling(max_val: f64) -> f64 {
    let v = if max_val.is_finite() && max_val > 0.0 {
        max_val * 1.12
    } else {
        2.0
    };
    let steps = [0.2, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0];
    for s in steps {
        if v <= s {
            return s;
        }
    }
    (v / 2.0).ceil() * 2.0
}

fn median_slice(vals: &[f64]) -> Option<f64> {
    let mut finite: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return None;
    }
    finite.sort_by(f64::total_cmp);
    let mid = finite.len() / 2;
    Some(if finite.len() % 2 == 1 {
        finite[mid]
    } else {
        0.5 * (finite[mid - 1] + finite[mid])
    })
}

fn svg_text_w_est(s: &str) -> f64 {
    s.chars()
        .map(|c| match c {
            '\u{1100}'.. => 12.0,
            'A'..='Z' => 7.5,
            _ => 5.5,
        })
        .sum()
}

fn fmt_loss_tick(v: f64) -> String {
    if !v.is_finite() {
        return "0.0".to_string();
    }
    let a = v.abs();
    if a >= 1_000_000.0 {
        format!("{:.0}M", v / 1_000_000.0)
    } else if a >= 10_000.0 {
        format!("{:.0}k", v / 1_000.0)
    } else if a >= 1_000.0 {
        format!("{:.1}k", v / 1_000.0)
    } else if a >= 100.0 {
        format!("{v:.0}")
    } else {
        format!("{v:.1}")
    }
}

fn emit_step_x_axis(out: &mut String, left: f64, right: f64, y: f64, font_size: u8, max_step: u64) {
    if max_step == 0 {
        let _ = writeln!(
            out,
            "<text x=\"{:.1}\" y=\"{y:.0}\" font-size=\"{font_size}\" text-anchor=\"middle\">step 0</text>",
            (left + right) * 0.5
        );
        return;
    }
    let end_lbl = if max_step == 1 {
        "1 step".to_string()
    } else {
        format!("{} steps", fmt_count(max_step))
    };
    let _ = writeln!(
        out,
        "<text x=\"{left:.0}\" y=\"{y:.0}\" font-size=\"{font_size}\" text-anchor=\"start\">0</text>"
    );
    if max_step >= 2 {
        let mid_lbl = fmt_count(max_step / 2);
        let mid_x = (left + right) * 0.5;
        let mid_w = svg_text_w_est(&mid_lbl);
        let end_w = svg_text_w_est(&end_lbl);
        if mid_x - mid_w * 0.5 > left + 16.0 && mid_x + mid_w * 0.5 < right - end_w - 8.0 {
            let _ = writeln!(
                out,
                "<text x=\"{mid_x:.1}\" y=\"{y:.0}\" font-size=\"{font_size}\" text-anchor=\"middle\">{}</text>",
                escape(&mid_lbl)
            );
        }
    }
    let _ = writeln!(
        out,
        "<text x=\"{right:.0}\" y=\"{y:.0}\" font-size=\"{font_size}\" text-anchor=\"end\">{}</text>",
        escape(&end_lbl)
    );
}

/// Renders one `viewBox="0 0 460 176"` Loss chart (used for 1-question side-by-side layout and
/// legacy overall training runs).
#[allow(clippy::too_many_arguments)]
fn single_panel_loss_svg(
    label: &str,
    train_pts: &[(f64, f64)],
    val_loss_pts: &[(f64, f64)],
    val_nll_pts: &[(f64, f64)],
    best_step: u64,
    max_step: u64,
    loss_ymax: f64,
    fallback_best_loss: Option<f64>,
) -> String {
    let left = 48.0_f64;
    let right = 446.0_f64;
    let top = 26.0_f64;
    let bot = 148.0_f64;
    let mid = (top + bot) * 0.5;
    let max_s = max_step.max(1) as f64;
    let single_step = max_step == 0;
    let to_x = |s: f64| -> f64 {
        if single_step {
            (left + right) * 0.5
        } else {
            left + (s.clamp(0.0, max_s) / max_s) * (right - left)
        }
    };
    let to_y = |v: f64| -> f64 { bot - (v.clamp(0.0, loss_ymax) / loss_ymax) * (bot - top) };

    let best_x = to_x(best_step as f64);
    let first_vl = val_loss_pts.first().map(|p| p.1);
    let dot_vl = val_loss_pts
        .iter()
        .find(|p| p.0 == best_step as f64)
        .map(|p| p.1)
        .or(fallback_best_loss)
        .or_else(|| val_loss_pts.last().map(|p| p.1));

    let aria = format!(
        "{label} loss over steps 0 to {}: validation loss {} to {} at best step {}.",
        fmt_count(max_step),
        fmt_score_opt(first_vl),
        fmt_score_opt(dot_vl),
        fmt_count(best_step),
    );
    let mut out = format!(
        "<svg class=\"chart\" viewBox=\"0 0 460 176\" role=\"img\" aria-label=\"{}\">\n",
        escape(&aria)
    );
    let _ = writeln!(
        out,
        "<text x=\"{left:.0}\" y=\"14\" font-size=\"13\">Loss (0 to {})</text>",
        fmt_loss_tick(loss_ymax)
    );
    let _ = writeln!(
        out,
        "<text x=\"{right:.0}\" y=\"14\" font-size=\"13\" text-anchor=\"end\">best {}</text>",
        escape(&fmt_count(best_step))
    );
    let _ = writeln!(
        out,
        "<line x1=\"{left:.0}\" y1=\"{bot:.0}\" x2=\"{right:.0}\" y2=\"{bot:.0}\" class=\"axis-line\"/>"
    );
    let _ = writeln!(
        out,
        "<line x1=\"{left:.0}\" y1=\"{mid:.0}\" x2=\"{right:.0}\" y2=\"{mid:.0}\" class=\"grid-line\"/>"
    );
    let _ = writeln!(
        out,
        "<line x1=\"{left:.0}\" y1=\"{top:.0}\" x2=\"{right:.0}\" y2=\"{top:.0}\" class=\"grid-line\"/>"
    );
    let _ = writeln!(
        out,
        "<text x=\"40\" y=\"{:.0}\" font-size=\"13\" text-anchor=\"end\">0.0</text>",
        bot + 4.0
    );
    let _ = writeln!(
        out,
        "<text x=\"40\" y=\"{:.0}\" font-size=\"13\" text-anchor=\"end\">{}</text>",
        mid + 4.0,
        fmt_loss_tick(loss_ymax * 0.5)
    );
    let _ = writeln!(
        out,
        "<text x=\"40\" y=\"{:.0}\" font-size=\"13\" text-anchor=\"end\">{}</text>",
        top + 4.0,
        fmt_loss_tick(loss_ymax)
    );
    let _ = writeln!(
        out,
        "<line x1=\"{best_x:.1}\" y1=\"{top:.0}\" x2=\"{best_x:.1}\" y2=\"{bot:.0}\" class=\"ref-line\"/>"
    );

    let t_thin = thin_points(train_pts);
    emit_series(&mut out, &t_thin, "series-base", "dot-base", to_x, to_y);
    if !val_nll_pts.is_empty() {
        let vn_thin = thin_points(val_nll_pts);
        emit_series(&mut out, &vn_thin, "bound-new", "dot-new", to_x, to_y);
    }
    let vl_thin = thin_points(val_loss_pts);
    emit_series(&mut out, &vl_thin, "series-new", "dot-new", to_x, to_y);
    if let Some(bvl) = dot_vl.filter(|v| v.is_finite())
        && !val_loss_pts.is_empty()
    {
        let _ = writeln!(
            out,
            "<circle cx=\"{best_x:.1}\" cy=\"{:.1}\" r=\"3.5\" class=\"dot-new\"/>",
            to_y(bvl)
        );
    }
    emit_step_x_axis(&mut out, left, right, 166.0, 13, max_step);
    out.push_str("</svg>");
    out
}

/// Renders one `viewBox="0 0 460 176"` Val accuracy chart (used for 1-question side-by-side layout
/// and legacy overall training runs).
fn single_panel_acc_svg(
    label: &str,
    val_acc_pts: &[(f64, f64)],
    best_step: u64,
    max_step: u64,
    fallback_best_acc: Option<f64>,
) -> String {
    let left = 48.0_f64;
    let right = 446.0_f64;
    let top = 26.0_f64;
    let bot = 148.0_f64;
    let mid = (top + bot) * 0.5;
    let max_s = max_step.max(1) as f64;
    let single_step = max_step == 0;
    let to_x = |s: f64| -> f64 {
        if single_step {
            (left + right) * 0.5
        } else {
            left + (s.clamp(0.0, max_s) / max_s) * (right - left)
        }
    };
    let to_y = |v: f64| -> f64 { bot - v.clamp(0.0, 1.0) * (bot - top) };

    let best_x = to_x(best_step as f64);
    let first_va = val_acc_pts.first().map(|p| p.1);
    let dot_va = val_acc_pts
        .iter()
        .find(|p| p.0 == best_step as f64)
        .map(|p| p.1)
        .or(fallback_best_acc)
        .or_else(|| val_acc_pts.last().map(|p| p.1));

    let aria = format!(
        "{label} validation accuracy over steps 0 to {}: {} to {} at best step {}.",
        fmt_count(max_step),
        fmt_pct_opt(first_va),
        fmt_pct_opt(dot_va),
        fmt_count(best_step),
    );
    let mut out = format!(
        "<svg class=\"chart\" viewBox=\"0 0 460 176\" role=\"img\" aria-label=\"{}\">\n",
        escape(&aria)
    );
    let _ = writeln!(
        out,
        "<text x=\"{left:.0}\" y=\"14\" font-size=\"13\">Val accuracy (0 to 100 %)</text>"
    );
    let _ = writeln!(
        out,
        "<text x=\"{right:.0}\" y=\"14\" font-size=\"13\" text-anchor=\"end\">best {}</text>",
        escape(&fmt_count(best_step))
    );
    let _ = writeln!(
        out,
        "<line x1=\"{left:.0}\" y1=\"{bot:.0}\" x2=\"{right:.0}\" y2=\"{bot:.0}\" class=\"axis-line\"/>"
    );
    let _ = writeln!(
        out,
        "<line x1=\"{left:.0}\" y1=\"{mid:.0}\" x2=\"{right:.0}\" y2=\"{mid:.0}\" class=\"grid-line\"/>"
    );
    let _ = writeln!(
        out,
        "<line x1=\"{left:.0}\" y1=\"{top:.0}\" x2=\"{right:.0}\" y2=\"{top:.0}\" class=\"grid-line\"/>"
    );
    let _ = writeln!(
        out,
        "<text x=\"40\" y=\"{:.0}\" font-size=\"13\" text-anchor=\"end\">0 %</text>",
        bot + 4.0
    );
    let _ = writeln!(
        out,
        "<text x=\"40\" y=\"{:.0}\" font-size=\"13\" text-anchor=\"end\">50</text>",
        mid + 4.0
    );
    let _ = writeln!(
        out,
        "<text x=\"40\" y=\"{:.0}\" font-size=\"13\" text-anchor=\"end\">100 %</text>",
        top + 4.0
    );
    let _ = writeln!(
        out,
        "<line x1=\"{best_x:.1}\" y1=\"{top:.0}\" x2=\"{best_x:.1}\" y2=\"{bot:.0}\" class=\"ref-line\"/>"
    );

    let va_thin = thin_points(val_acc_pts);
    emit_series(&mut out, &va_thin, "series-new", "dot-new", to_x, to_y);
    if let Some(bva) = dot_va.filter(|v| v.is_finite()) {
        let _ = writeln!(
            out,
            "<circle cx=\"{best_x:.1}\" cy=\"{:.1}\" r=\"3.5\" class=\"dot-new\"/>",
            to_y(bva)
        );
    }
    emit_step_x_axis(&mut out, left, right, 166.0, 13, max_step);
    out.push_str("</svg>");
    out
}

/// Renders one `viewBox="0 0 320 256"` stacked Loss + Val accuracy small-multiple SVG (or a
/// compact `viewBox="0 0 320 140"` loss-only SVG for primitive `rank`/`span` questions), with
/// guaranteed in-bounds coordinates and zero text collisions.
#[allow(clippy::too_many_arguments)]
fn per_question_svg(
    qid: &str,
    train_pts: &[(f64, f64)],
    val_loss_pts: &[(f64, f64)],
    val_acc_pts: &[(f64, f64)],
    best_step: u64,
    max_step: u64,
    loss_ymax: f64,
    best_q: Option<&QuestionMetrics>,
) -> String {
    let left = 44.0_f64;
    let right = 304.0_f64;
    let span_x = right - left;
    let max_s = max_step.max(1) as f64;
    let single_step = max_step == 0;
    let to_x = |s: f64| -> f64 {
        if single_step {
            (left + right) * 0.5
        } else {
            left + (s.clamp(0.0, max_s) / max_s) * span_x
        }
    };

    // Top panel: Loss (`y: 24..110`)
    let loss_top = 24.0_f64;
    let loss_bot = 110.0_f64;
    let loss_mid = (loss_top + loss_bot) * 0.5;
    let to_y_loss = |v: f64| -> f64 {
        loss_bot - (v.clamp(0.0, loss_ymax) / loss_ymax) * (loss_bot - loss_top)
    };

    // Bottom panel: Val accuracy (`y: 150..228`) — omitted for primitive (`rank`/`span`) questions.
    let acc_top = 150.0_f64;
    let acc_bot = 228.0_f64;
    let acc_mid = (acc_top + acc_bot) * 0.5;
    let to_y_acc = |v: f64| -> f64 { acc_bot - v.clamp(0.0, 1.0) * (acc_bot - acc_top) };

    let best_x = to_x(best_step as f64);
    let first_vl = val_loss_pts.first().map(|p| p.1);
    // Anchor the best-step dot to the curve's own point at `best_step` first so sampled mid-run
    // curves never show a detached dot when `val_eval_store != val_store`.
    let best_vl = val_loss_pts
        .iter()
        .find(|p| p.0 == best_step as f64)
        .map(|p| p.1)
        .or_else(|| best_q.and_then(|m| m.loss))
        .or_else(|| val_loss_pts.last().map(|p| p.1));
    let first_va = val_acc_pts.first().map(|p| p.1);
    let best_va = val_acc_pts
        .iter()
        .find(|p| p.0 == best_step as f64)
        .map(|p| p.1)
        .or_else(|| best_q.and_then(|m| m.accuracy))
        .or_else(|| val_acc_pts.last().map(|p| p.1));
    let has_acc = !val_acc_pts.is_empty() || best_va.is_some();

    let aria = if has_acc {
        format!(
            "{qid} loss and validation accuracy over steps 0 to {}: validation loss {} to {} at best step {}; accuracy {} to {}.",
            fmt_count(max_step),
            fmt_score_opt(first_vl),
            fmt_score_opt(best_vl),
            fmt_count(best_step),
            fmt_pct_opt(first_va),
            fmt_pct_opt(best_va)
        )
    } else {
        format!(
            "{qid} loss over steps 0 to {}: validation loss {} to {} at best step {}.",
            fmt_count(max_step),
            fmt_score_opt(first_vl),
            fmt_score_opt(best_vl),
            fmt_count(best_step),
        )
    };

    let height = if has_acc { 256 } else { 140 };
    let mut out = format!(
        "<svg class=\"chart\" viewBox=\"0 0 320 {height}\" role=\"img\" aria-label=\"{}\">\n",
        escape(&aria)
    );

    // Top panel axes & ticks
    let _ = writeln!(
        out,
        "<text x=\"{left:.0}\" y=\"13\" font-size=\"12\">Loss (0 to {})</text>",
        fmt_loss_tick(loss_ymax)
    );
    let _ = writeln!(
        out,
        "<text x=\"{right:.0}\" y=\"13\" font-size=\"11\" text-anchor=\"end\">best {}</text>",
        escape(&fmt_count(best_step))
    );
    let _ = writeln!(
        out,
        "<line x1=\"{left:.0}\" y1=\"{loss_bot:.0}\" x2=\"{right:.0}\" y2=\"{loss_bot:.0}\" class=\"axis-line\"/>"
    );
    let _ = writeln!(
        out,
        "<line x1=\"{left:.0}\" y1=\"{loss_mid:.0}\" x2=\"{right:.0}\" y2=\"{loss_mid:.0}\" class=\"grid-line\"/>"
    );
    let _ = writeln!(
        out,
        "<line x1=\"{left:.0}\" y1=\"{loss_top:.0}\" x2=\"{right:.0}\" y2=\"{loss_top:.0}\" class=\"grid-line\"/>"
    );
    let _ = writeln!(
        out,
        "<text x=\"38\" y=\"{:.0}\" font-size=\"11\" text-anchor=\"end\">0.0</text>",
        loss_bot + 4.0
    );
    let _ = writeln!(
        out,
        "<text x=\"38\" y=\"{:.0}\" font-size=\"11\" text-anchor=\"end\">{}</text>",
        loss_mid + 4.0,
        fmt_loss_tick(loss_ymax * 0.5)
    );
    let _ = writeln!(
        out,
        "<text x=\"38\" y=\"{:.0}\" font-size=\"11\" text-anchor=\"end\">{}</text>",
        loss_top + 4.0,
        fmt_loss_tick(loss_ymax)
    );

    // Vertical best-step marker in Loss panel
    let _ = writeln!(
        out,
        "<line x1=\"{best_x:.1}\" y1=\"{loss_top:.0}\" x2=\"{best_x:.1}\" y2=\"{loss_bot:.0}\" class=\"ref-line\"/>"
    );

    // Train loss polyline (grey)
    let t_thin = thin_points(train_pts);
    emit_series(
        &mut out,
        &t_thin,
        "series-base",
        "dot-base",
        to_x,
        to_y_loss,
    );

    // Validation loss polyline (blue)
    let vl_thin = thin_points(val_loss_pts);
    emit_series(&mut out, &vl_thin, "series-new", "dot-new", to_x, to_y_loss);

    // Best-step dot in Loss panel
    if let Some(bvl) = best_vl.filter(|v| v.is_finite()) {
        let _ = writeln!(
            out,
            "<circle cx=\"{best_x:.1}\" cy=\"{:.1}\" r=\"3.5\" class=\"dot-new\"/>",
            to_y_loss(bvl)
        );
    }

    if has_acc {
        // Bottom panel: Val accuracy (exact `%` appears once in Validation summary below)
        let _ = writeln!(
            out,
            "<text x=\"{left:.0}\" y=\"139\" font-size=\"12\">Val accuracy (0 to 100 %)</text>"
        );
        let _ = writeln!(
            out,
            "<line x1=\"{left:.0}\" y1=\"{acc_bot:.0}\" x2=\"{right:.0}\" y2=\"{acc_bot:.0}\" class=\"axis-line\"/>"
        );
        let _ = writeln!(
            out,
            "<line x1=\"{left:.0}\" y1=\"{acc_mid:.0}\" x2=\"{right:.0}\" y2=\"{acc_mid:.0}\" class=\"grid-line\"/>"
        );
        let _ = writeln!(
            out,
            "<line x1=\"{left:.0}\" y1=\"{acc_top:.0}\" x2=\"{right:.0}\" y2=\"{acc_top:.0}\" class=\"grid-line\"/>"
        );
        let _ = writeln!(
            out,
            "<text x=\"38\" y=\"{:.0}\" font-size=\"11\" text-anchor=\"end\">0 %</text>",
            acc_bot + 4.0
        );
        let _ = writeln!(
            out,
            "<text x=\"38\" y=\"{:.0}\" font-size=\"11\" text-anchor=\"end\">50</text>",
            acc_mid + 4.0
        );
        let _ = writeln!(
            out,
            "<text x=\"38\" y=\"{:.0}\" font-size=\"11\" text-anchor=\"end\">100</text>",
            acc_top + 4.0
        );
        let _ = writeln!(
            out,
            "<line x1=\"{best_x:.1}\" y1=\"{acc_top:.0}\" x2=\"{best_x:.1}\" y2=\"{acc_bot:.0}\" class=\"ref-line\"/>"
        );

        let va_thin = thin_points(val_acc_pts);
        emit_series(&mut out, &va_thin, "series-new", "dot-new", to_x, to_y_acc);

        if let Some(bva) = best_va.filter(|v| v.is_finite()) {
            let by = to_y_acc(bva);
            let _ = writeln!(
                out,
                "<circle cx=\"{best_x:.1}\" cy=\"{by:.1}\" r=\"3.5\" class=\"dot-new\"/>"
            );
        }
        emit_step_x_axis(&mut out, left, right, 246.0, 11, max_step);
    } else {
        emit_step_x_axis(&mut out, left, right, 130.0, 11, max_step);
    }

    out.push_str("</svg>");
    out
}

/// Emits a `<polyline>` (or `<circle>` when only 1 finite point exists) for a data series.
fn emit_series(
    out: &mut String,
    pts: &[(f64, f64)],
    line_cls: &str,
    dot_cls: &str,
    to_x: impl Fn(f64) -> f64,
    to_y: impl Fn(f64) -> f64,
) {
    let finite: Vec<(f64, f64)> = pts
        .iter()
        .copied()
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .collect();
    if finite.is_empty() {
        return;
    }
    if finite.len() == 1 {
        let (x, y) = finite[0];
        let _ = writeln!(
            out,
            "<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"3\" class=\"{dot_cls}\"/>",
            to_x(x),
            to_y(y)
        );
        return;
    }
    let mut coords = String::new();
    for (idx, (x, y)) in finite.iter().enumerate() {
        if idx > 0 {
            coords.push(' ');
        }
        let _ = write!(coords, "{:.1},{:.1}", to_x(*x), to_y(*y));
    }
    let _ = writeln!(out, "<polyline class=\"{line_cls}\" points=\"{coords}\"/>");
}

/// Renders the `viewBox="0 0 460 216"` GPU load (%) line + GPU memory bar SVG matching
/// `design/training.html`.
fn gpu_load_and_memory_svg(
    gpu_name: &str,
    gpu_series: &[(f64, f64)],
    med_gpu: Option<f64>,
    peak_vram: Option<(f64, f64)>,
    last_step: u64,
) -> String {
    let left = 48.0_f64;
    let right = 446.0_f64;
    let span_x = right - left;
    let top = 24.0_f64;
    let bot = 140.0_f64;
    let mid_y = (top + bot) * 0.5;
    let max_step = gpu_series
        .iter()
        .map(|p| p.0 as u64)
        .chain([last_step])
        .max()
        .unwrap_or(1)
        .max(1);
    let max_s = max_step as f64;

    let to_x = |s: f64| left + (s.clamp(0.0, max_s) / max_s) * span_x;
    let to_y = |u: f64| bot - (u.clamp(0.0, 100.0) / 100.0) * (bot - top);

    let step_unit = if max_step == 1 { "step" } else { "steps" };
    let mut aria = format!(
        "{gpu_name} GPU telemetry across {} {step_unit}",
        fmt_count(max_step)
    );
    if let Some(m) = med_gpu {
        let _ = write!(aria, ": median GPU load {m:.0} percent");
    }
    if let Some((used, total)) = peak_vram {
        let pct = if total > 0.0 {
            (used / total * 100.0).clamp(0.0, 100.0)
        } else {
            0.0
        };
        let _ = write!(
            aria,
            "; peak GPU memory {used:.1} of {total:.1} GB ({pct:.1} percent)"
        );
    }
    aria.push('.');

    let height = if !gpu_series.is_empty() && peak_vram.is_some() {
        216
    } else if !gpu_series.is_empty() {
        172
    } else {
        54
    };

    let mut out = format!(
        "<svg class=\"chart\" viewBox=\"0 0 460 {height}\" role=\"img\" aria-label=\"{}\">\n",
        escape(&aria)
    );

    if !gpu_series.is_empty() {
        let _ = writeln!(
            out,
            "<text x=\"{left:.0}\" y=\"13\" font-size=\"13\">GPU load (%) across steps</text>"
        );
        let _ = writeln!(
            out,
            "<line x1=\"{left:.0}\" y1=\"{bot:.0}\" x2=\"{right:.0}\" y2=\"{bot:.0}\" class=\"axis-line\"/>"
        );
        let _ = writeln!(
            out,
            "<line x1=\"{left:.0}\" y1=\"{mid_y:.0}\" x2=\"{right:.0}\" y2=\"{mid_y:.0}\" class=\"grid-line\"/>"
        );
        let _ = writeln!(
            out,
            "<line x1=\"{left:.0}\" y1=\"{top:.0}\" x2=\"{right:.0}\" y2=\"{top:.0}\" class=\"grid-line\"/>"
        );
        let _ = writeln!(
            out,
            "<text x=\"40\" y=\"{:.0}\" font-size=\"13\" text-anchor=\"end\">0 %</text>",
            bot + 4.0
        );
        let _ = writeln!(
            out,
            "<text x=\"40\" y=\"{:.0}\" font-size=\"13\" text-anchor=\"end\">50</text>",
            mid_y + 4.0
        );
        let _ = writeln!(
            out,
            "<text x=\"40\" y=\"{:.0}\" font-size=\"13\" text-anchor=\"end\">100 %</text>",
            top + 4.0
        );

        if let Some(m) = med_gpu {
            let my = to_y(m);
            let _ = writeln!(
                out,
                "<line x1=\"{left:.0}\" y1=\"{my:.1}\" x2=\"{right:.0}\" y2=\"{my:.1}\" class=\"ref-line\"/>"
            );
            let _ = writeln!(
                out,
                "<text x=\"{right:.0}\" y=\"13\" font-size=\"13\" text-anchor=\"end\">median {m:.0} %</text>"
            );
        }

        let thinned = thin_points(gpu_series);
        emit_series(&mut out, &thinned, "series-new", "dot-new", to_x, to_y);

        let end_lbl = if max_step == 1 {
            "1 step".to_string()
        } else {
            format!("{} steps", fmt_count(max_step))
        };
        let _ = writeln!(
            out,
            "<text x=\"{left:.0}\" y=\"158\" font-size=\"13\" text-anchor=\"start\">0</text>"
        );
        if max_step >= 2 {
            let mid_x = (left + right) * 0.5;
            let _ = writeln!(
                out,
                "<text x=\"{mid_x:.0}\" y=\"158\" font-size=\"13\" text-anchor=\"middle\">{}</text>",
                escape(&fmt_count(max_step / 2))
            );
        }
        let _ = writeln!(
            out,
            "<text x=\"{right:.0}\" y=\"158\" font-size=\"13\" text-anchor=\"end\">{}</text>",
            escape(&end_lbl)
        );
    }

    if let Some((used, total)) = peak_vram {
        let pct = if total > 0.0 {
            (used / total * 100.0).clamp(0.0, 100.0)
        } else {
            0.0
        };
        let fill_w = (pct / 100.0) * span_x;
        let lbl_y = if gpu_series.is_empty() { 18.0 } else { 186.0 };
        let bar_y = lbl_y + 10.0;
        let _ = writeln!(
            out,
            "<text x=\"{left:.0}\" y=\"{lbl_y:.0}\" font-size=\"13\">GPU memory: {used:.1} of {total:.1} GB ({pct:.1} %)</text>"
        );
        let _ = writeln!(
            out,
            "<rect x=\"{left:.0}\" y=\"{bar_y:.0}\" width=\"{span_x:.0}\" height=\"10\" rx=\"1\" class=\"bar-track-bg\"/>"
        );
        let _ = writeln!(
            out,
            "<rect x=\"{left:.0}\" y=\"{bar_y:.0}\" width=\"{fill_w:.1}\" height=\"10\" rx=\"1\" class=\"bar-new\"/>"
        );
    }

    out.push_str("</svg>");
    out
}

// ============================================================================
// Shared block representation for Markdown and legacy chart figures
// ============================================================================

#[derive(Default)]
struct Block {
    title: String,
    note: String,
    chart: String,
    head: Vec<String>,
    names: usize,
    rows: Vec<Vec<String>>,
    html_rows: Vec<Vec<String>>,
}

fn table(
    title: &str,
    names: usize,
    head: &[&str],
    rows: Vec<Vec<Option<String>>>,
) -> Option<Block> {
    let used = |c: &usize| rows.iter().any(|row| row[*c].is_some());
    let used: Vec<usize> = (0..head.len()).filter(used).collect();
    let cell = |row: &[Option<String>], c: &usize| {
        row[*c].clone().unwrap_or_else(|| html::DASH.to_string())
    };
    (!rows.is_empty()).then(|| {
        let built: Vec<Vec<String>> = rows
            .iter()
            .map(|row| used.iter().map(|c| cell(row, c)).collect())
            .collect();
        Block {
            title: title.to_string(),
            head: used.iter().map(|c| head[*c].to_string()).collect(),
            names,
            html_rows: built.clone(),
            rows: built,
            ..Block::default()
        }
    })
}

impl Block {
    fn figure_html(&self) -> String {
        let title = escape(&self.title);
        let note = match self.note.as_str() {
            "" => String::new(),
            note => format!("<p class=\"note\">{}</p>\n", escape(note)),
        };
        let cols: Vec<TableCol> = self
            .head
            .iter()
            .enumerate()
            .map(|(i, h)| {
                if i < self.names {
                    TableCol::text(h)
                } else {
                    TableCol::num(h)
                }
            })
            .collect();
        let rows: Vec<TableRow> = self.html_rows.iter().cloned().map(TableRow::new).collect();
        let tbl = data_table(&self.title, &cols, &rows, false);
        let folded = details_block("The numbers", &tbl);
        format!(
            "<figure>\n<figcaption><strong>{title}</strong></figcaption>\n\
             {}\n{note}{folded}</figure>\n",
            self.chart
        )
    }

    fn markdown(&self) -> String {
        let mut out = format!("\n## {}\n\n", md(&self.title));
        if !self.note.is_empty() {
            out += &format!("{}\n\n", md(&self.note));
        }
        // A table splits its cells at every bare `|`, also in code.
        let line = |cells: Vec<String>| {
            let cells: Vec<String> = cells.iter().map(|c| c.replace('|', "\\|")).collect();
            format!("| {} |\n", cells.join(" | "))
        };
        out += &line(self.head.clone());
        let align = |c| if c < self.names { "---" } else { "---:" }.to_string();
        out += &line((0..self.head.len()).map(align).collect());
        for row in &self.rows {
            let cell = |(c, text): (usize, &String)| match c < self.names {
                true => md(text),
                false => text.clone(),
            };
            out += &line(row.iter().enumerate().map(cell).collect());
        }
        out
    }
}

/// `s` as text for a Markdown heading, line, or table cell. Text with a character that could mean
/// something there becomes code, in which nothing does: no HTML, no link, and no `@mention`.
fn md(s: &str) -> String {
    let s = clean(s);
    let letter = |c: Option<char>| c.is_some_and(char::is_alphanumeric);
    let digit = |c: Option<char>| c.is_some_and(|c| c.is_ascii_digit());
    let mut before = None;
    let mut chars = s.chars().peekable();
    let mut plain = !s.is_empty() && s.trim() == s && !s.contains("www.");
    while let Some(c) = chars.next() {
        let after = chars.peek().copied();
        plain &= match c {
            // Emphasis at the edge of a word, and a path only inside one.
            '_' | '/' => letter(before) && letter(after),
            // Part of a link or of an emoji's name, unless as here: or as in 12:31.
            ':' => after == Some(' ') || (digit(before) && digit(after)),
            // Two make a formula.
            '$' => digit(after) && s.matches('$').count() == 1,
            // A list at the start of a line.
            '-' | '+' => before.is_some(),
            c => c.is_alphanumeric() || !c.is_ascii() || " .,;?!%()='\"".contains(c),
        };
        before = Some(c);
    }
    if plain {
        return s;
    }
    // The fence is longer than any run of backticks inside.
    let run = s.split(|c| c != '`').map(str::len).max().unwrap_or(0);
    let fence = "`".repeat(run + 1);
    format!("{fence} {s} {fence}")
}

/// At most `max` of `items`, evenly spread, with the first and the last.
fn sample<T: Copy>(items: &[T], max: usize) -> Vec<T> {
    match items.len() <= max {
        true => items.to_vec(),
        false => (0..max)
            .map(|i| items[i * (items.len() - 1) / (max - 1)])
            .collect(),
    }
}

impl Unit {
    fn html_text(self, v: f64) -> String {
        match self {
            Self::Share => fmt_pct(v),
            Self::Number => fmt_score(v),
            Self::Count => {
                if !v.is_finite() {
                    html::DASH.to_string()
                } else if v < 0.0 {
                    format!("-{}", fmt_count(v.abs().round() as u64))
                } else {
                    fmt_count(v.round() as u64)
                }
            }
        }
    }

    fn html_delta(self, delta: f64) -> String {
        match self {
            Self::Share => fmt_pts_delta(delta),
            Self::Number => fmt_score_delta(delta),
            Self::Count => {
                if !delta.is_finite() {
                    html::DASH.to_string()
                } else if delta > 0.5 {
                    format!("+{}", fmt_count(delta.round() as u64))
                } else if delta < -0.5 {
                    format!("-{}", fmt_count(delta.abs().round() as u64))
                } else {
                    "0".to_string()
                }
            }
        }
    }

    fn md_text(self, v: f64) -> String {
        let decimals = match self {
            Self::Number => 3,
            Self::Share => 1,
            Self::Count => 0,
        };
        let v = if self == Self::Share { v * 100.0 } else { v };
        if !v.is_finite() {
            return v.to_string().replace("inf", "∞");
        }
        let mut text = format!("{:.decimals$}", v.abs());
        if v.abs() >= 1e9 {
            text = format!("{:.4e}", v.abs());
            let (digits, power) = text.split_once('e').unwrap_or((&text, "0"));
            let digits = digits.trim_end_matches('0').trim_end_matches('.');
            text = format!("{digits}e{power}");
        } else {
            let whole = text.find('.').unwrap_or(text.len());
            for at in (1..whole).rev().filter(|at| (whole - at) % 3 == 0) {
                text.insert(at, ',');
            }
        }
        let negative = v < 0.0 && text.contains(|c| ('1'..='9').contains(&c));
        let sign = if negative { "-" } else { "" };
        let end = if self == Self::Share { "%" } else { "" };
        format!("{sign}{text}{end}")
    }
}
