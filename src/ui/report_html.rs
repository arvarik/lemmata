//! The report of a training run, as one HTML file and as Markdown.
//!
//! The HTML file is built on [`crate::ui::html`], opens offline, and asks the network for nothing.
//! Under each inline SVG chart is a folded table with the numbers. The Markdown file has the same
//! tables and no charts. How good a model is on a dataset is on another page, which
//! `engine::eval` writes.
//!
//! All text in a report counts as untrusted, because file names and model names come from other
//! people: [`html::escape`] and `md` are its only ways into a document.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde_json::Value;

use super::html::{
    self, ChartUnit, LineChart, LineSeries, Page, TableCol, TableRow, data_table, details_block,
    escape, fmt_count, fmt_pct, fmt_pts_delta, fmt_score, fmt_score_delta, kv_table, line_chart,
    metric_glossary,
};
use super::progress::{Event, EventKind, EventTail};
use super::{clean, clock};
use crate::engine::cache::replace_file;
use crate::model::TrainingManifest;

/// How many points of a line have a hover tooltip and a row in the table.
const ROWS: usize = 24;

/// Writes `training_report.html` and `training_report.md` atomically beside `artifacts`, from the
/// manifest and the events that a finished training left in there. Returns the path of the HTML
/// file.
pub fn write_training_report(artifacts: &Path, cost_usd: Option<f64>) -> Result<PathBuf> {
    let report = Report::read(artifacts, cost_usd)?;
    let html = artifacts.with_file_name("training_report.html");
    let markdown = html.with_extension("md");
    for (path, text) in [(&html, report.to_html()), (&markdown, report.to_markdown())] {
        replace_file(path, |out| {
            out.write_all(text.as_bytes())?;
            Ok(())
        })
        .with_context(|| format!("Cannot write {}", path.display()))?;
    }
    Ok(html)
}

// ============================================================================
// What a report holds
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
    fn read(artifacts: &Path, cost_usd: Option<f64>) -> Result<Self> {
        let run = TrainingManifest::load(artifacts)?;
        let path = artifacts.join("events.jsonl");
        let events = EventTail::new(&path).read();
        let events = events.with_context(|| format!("Cannot read {}", path.display()))?;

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
            ("Estimated cost", cost_usd.map(|usd| format!("${usd:.2}"))),
            (
                "Prepared by",
                Some(format!("lemmata {}", run.created_by_lemmata_version)),
            ),
        ];
        let settings = run.hyperparameters.iter();
        let settings = settings.map(|(name, value)| (name.as_str(), text(value)));
        let fact = |(name, value): (&str, Option<String>)| Some((name.to_string(), value?));
        Ok(Self {
            title: format!("Training report: {}", run.run_id),
            metrics: metrics.into_iter().filter_map(metric).collect(),
            events,
            facts: facts.into_iter().chain(settings).filter_map(fact).collect(),
        })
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

        // Curves above the fold (matching U1 training layout)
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

        // Validation summary table with in-place plain-language metric explanations
        if let Some(summary) = self.summary_html() {
            page = page.section("validation", "On the validation data", summary);
        }

        // Run facts & settings folded at the end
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
// Shared block representation for Markdown and chart figures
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
