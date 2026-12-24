//! The report of a training run, as one HTML file and as Markdown.
//!
//! The HTML file opens offline and asks the network for nothing. Its charts are inline SVG that
//! this module draws, and it has no scripts. Under each chart is a table with the numbers. The
//! Markdown file has the same tables and no charts. How good a model is on a dataset is on another
//! page, which `engine::eval` writes.
//!
//! All text in a report counts as untrusted, because file names and model names come from other
//! people: `esc` and `md` are its only ways into a document.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde_json::Value;

use super::progress::{Event, EventKind, EventTail};
use super::{clean, clock};
use crate::model::TrainingManifest;

/// Writes `training_report.html` and `training_report.md` beside `artifacts`, from the manifest
/// and the events that a finished training left in there. Returns the path of the HTML file.
pub fn write_training_report(artifacts: &Path, cost_usd: Option<f64>) -> Result<PathBuf> {
    let report = Report::read(artifacts, cost_usd)?;
    let html = artifacts.with_file_name("training_report.html");
    let markdown = html.with_extension("md");
    for (path, text) in [(&html, report.to_html()), (&markdown, report.to_markdown())] {
        std::fs::write(path, text).with_context(|| format!("Cannot write {}", path.display()))?;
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
    /// A fraction of 1, as `84.2%`
    Share,
    /// `1,204`
    Count,
}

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
            format!("{} rows, SHA-256 {sha256}", Unit::Count.text(rows as f64))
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

    /// One HTML file without any other file.
    pub fn to_html(&self) -> String {
        let title = esc(&self.title);
        let body: String = self.blocks().iter().map(Block::html).collect();
        format!(
            "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\"/>\n\
             <meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; \
             style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'\"/>\n\
             <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"/>\n\
             <title>{title}</title>\n<style>{STYLE}</style>\n</head>\n\
             <body>\n<main>\n<h1>{title}</h1>\n<div class=\"cards\">\n{body}</div>\n</main>\n\
             </body>\n</html>\n"
        )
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

    fn summary(&self) -> Option<Block> {
        let row = |m: &Metric| {
            let delta = m.before.map(|b| m.value - b).filter(|d| d.is_finite());
            let change = delta.map(|delta| {
                let text = match m.unit {
                    Unit::Share => Unit::Share.text(delta).replace('%', " pts"),
                    unit => unit.text(delta),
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
                Some(m.unit.text(m.value)),
                m.before.map(|b| m.unit.text(b)),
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
            ("Training", self.curve(EventKind::Step, |e| e.train_loss)),
            ("Validation", self.curve(EventKind::Eval, |e| e.val_loss)),
            (
                "Validation NLL",
                self.curve(EventKind::Eval, |e| e.val_true_nll),
            ),
        ];
        self.chart("Loss during training", ("Loss", Unit::Number), lines)
    }

    fn quality(&self) -> Option<Block> {
        let lines = vec![
            ("Accuracy", self.curve(EventKind::Eval, |e| e.val_acc)),
            ("Macro-F1", self.curve(EventKind::Eval, |e| e.val_macro_f1)),
        ];
        let y = ("Accuracy and macro-F1", Unit::Share);
        self.chart("Validation quality during training", y, lines)
    }

    fn chart(
        &self,
        title: &'static str,
        y: (&'static str, Unit),
        lines: Vec<(&'static str, Vec<Point>)>,
    ) -> Option<Block> {
        let best = self.events.iter().rev().find(|e| e.is_best == Some(true));
        let best = best.and_then(|e| e.step).map(|step| step as f64);
        let chart = Chart {
            title,
            y,
            lines,
            best,
        };
        chart.block()
    }
}

// ============================================================================
// The two formats
// ============================================================================

/// A piece of a report: a table, and in HTML the chart of its numbers.
#[derive(Default)]
struct Block {
    title: String,
    /// What a reader needs to know to read it.
    note: String,
    /// An `<svg>`, or nothing.
    chart: String,
    head: Vec<String>,
    /// How many columns hold names. The others hold numbers.
    names: usize,
    rows: Vec<Vec<String>>,
}

/// A block without a chart. A column without any value is left out.
fn table(
    title: &str,
    names: usize,
    head: &[&str],
    rows: Vec<Vec<Option<String>>>,
) -> Option<Block> {
    let used = |c: &usize| rows.iter().any(|row| row[*c].is_some());
    let used: Vec<usize> = (0..head.len()).filter(used).collect();
    let cell = |row: &[Option<String>], c: &usize| row[*c].clone().unwrap_or("–".to_string());
    (!rows.is_empty()).then(|| Block {
        title: title.to_string(),
        head: used.iter().map(|c| head[*c].to_string()).collect(),
        names,
        rows: rows
            .iter()
            .map(|row| used.iter().map(|c| cell(row, c)).collect())
            .collect(),
        ..Block::default()
    })
}

impl Block {
    fn html(&self) -> String {
        let (title, chart) = (esc(&self.title), &self.chart);
        let note = match self.note.as_str() {
            "" => String::new(),
            note => format!("<p>{}</p>\n", esc(note)),
        };
        let cells = |row: &[String], tag: &str| -> String {
            let cell = |(i, text): (usize, &String)| {
                let class = if i < self.names { " class=\"t\"" } else { "" };
                // A long name breaks at an underscore first.
                let text = esc(text).replace('_', "_<wbr/>");
                format!("<{tag}{class}>{text}</{tag}>")
            };
            let cells: String = row.iter().enumerate().map(cell).collect();
            format!("<tr>{cells}</tr>\n")
        };
        let rows: String = self.rows.iter().map(|row| cells(row, "td")).collect();
        let table = format!(
            "<div class=\"scroll\"><table>\n<thead>{}</thead>\n<tbody>\n{rows}</tbody>\n</table></div>\n",
            cells(&self.head, "th")
        );
        if chart.is_empty() {
            return format!("<section>\n<h2>{title}</h2>\n{note}{table}</section>\n");
        }
        format!(
            "<figure>\n<figcaption>{title}</figcaption>\n<div class=\"scroll\">{chart}</div>\n{note}\
             <details><summary>The numbers</summary>\n{table}</details>\n</figure>\n"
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

/// `s` as text for HTML and SVG, in an element or in a quoted attribute.
fn esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in clean(s).chars() {
        match c {
            '&' => out += "&amp;",
            '<' => out += "&lt;",
            '>' => out += "&gt;",
            '"' => out += "&quot;",
            '\'' => out += "&#39;",
            // Two characters that no XML document may hold.
            '\u{fffe}' | '\u{ffff}' => out.push('\u{fffd}'),
            c => out.push(c),
        }
    }
    out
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

impl Unit {
    fn text(self, v: f64) -> String {
        let decimals = match self {
            Self::Number => 3,
            Self::Share => 1,
            Self::Count => 0,
        };
        self.with_decimals(v, decimals)
    }

    fn with_decimals(self, v: f64, decimals: usize) -> String {
        let v = if self == Self::Share { v * 100.0 } else { v };
        if !v.is_finite() {
            return v.to_string().replace("inf", "∞");
        }
        let mut text = format!("{:.decimals$}", v.abs());
        if v.abs() >= 1e9 || (decimals > 6 && v != 0.0) {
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
        // A value that rounds to zero has no sign.
        let negative = v < 0.0 && text.contains(|c| ('1'..='9').contains(&c));
        let sign = if negative { "-" } else { "" };
        let end = if self == Self::Share { "%" } else { "" };
        format!("{sign}{text}{end}")
    }
}

// ============================================================================
// Drawing
// ============================================================================

/// The width of a chart in SVG units. One is a CSS pixel, or less in a narrow window.
const WIDTH: f64 = 520.0;
/// The left edge, the top, and the bottom of a plot. Its axes' numbers and names go around it. Long
/// numbers move the left edge.
const LEFT: f64 = 60.0;
const TOP: f64 = 24.0;
const BOTTOM: f64 = 240.0;
/// How many points of a line have a tooltip and a row in the table.
const ROWS: usize = 24;

type Point = (f64, f64);

/// Whether a number has a place on an axis.
fn drawable(v: f64) -> bool {
    v.abs() < 1e100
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

/// About how wide `s` is in the 12-pixel font of the charts. The font is the reader's, so this goes
/// by a wide one.
fn text_width(s: &str) -> f64 {
    let width = |c: char| match c {
        '\u{1100}'.. => 12.5,
        c if c.is_uppercase() => 8.6,
        _ => 7.0,
    };
    s.chars().map(width).sum()
}

/// Adds text to a picture. The class `e` puts its end at the point, and `m` its middle.
fn text(out: &mut String, (x, y): Point, class: &str, text: &str) {
    if text.is_empty() {
        return;
    }
    *out += &format!(
        "<text x=\"{x:.1}\" y=\"{y:.1}\" class=\"{class}\">{}</text>\n",
        esc(text)
    );
}

/// An axis: its round numbers, the first and the last of them at its ends, and where the ends are in
/// the picture.
struct Axis {
    title: &'static str,
    ticks: Vec<(f64, String)>,
    from: f64,
    to: f64,
}

impl Axis {
    /// Between round numbers around `values`. None when none of the values has a place.
    fn around((title, unit): (&'static str, Unit), values: &[f64]) -> Option<Self> {
        let values = values.iter().copied().filter(|v| drawable(*v));
        let (lo, hi) = values.fold(None, |range, v| match range {
            None => Some((v, v)),
            Some((lo, hi)) => Some((v.min(lo), v.max(hi))),
        })?;
        let size = lo.abs().max(hi.abs());
        // Values that differ by less than the report's numbers show are one flat line.
        let pad = match hi - lo > (size * 1e-3).max(1e-90) {
            true => 0.0,
            false if unit == Unit::Count || size < 1e-90 => (size * 1e-3).max(1.0),
            false => size * 0.1,
        };
        let (mut a, mut b) = (lo - pad, hi + pad);
        if unit == Unit::Share && lo >= 0.0 && hi <= 1.0 {
            (a, b) = (a.max(0.0), b.min(1.0));
        }
        let rough = (b - a) / 5.0;
        let power = 10f64.powf(rough.log10().floor());
        let round = [1.0, 2.0, 5.0].map(|m| m * power);
        let mut step = round
            .into_iter()
            .find(|s| *s >= rough * 0.999)
            .unwrap_or(10.0 * power);
        if unit == Unit::Count {
            step = step.max(1.0);
        }
        let (first, last) = ((a / step + 1e-6).floor(), (b / step - 1e-6).ceil());
        let ticks = (0..=(last - first) as u32).map(|i| (first + f64::from(i)) * step);
        Some(Self {
            title,
            ticks: ticks.map(|v| (v, tick(v, unit, step))).collect(),
            from: 0.0,
            to: 0.0,
        })
    }

    /// Where `v` is. A value past an end is at that end.
    fn at(&self, v: f64) -> f64 {
        let (lo, hi) = (self.ticks[0].0, self.ticks[self.ticks.len() - 1].0);
        self.from + ((v - lo) / (hi - lo)).clamp(0.0, 1.0) * (self.to - self.from)
    }
}

/// A number on an axis, with as many decimals as the `step` between them.
fn tick(v: f64, unit: Unit, step: f64) -> String {
    let shown = if unit == Unit::Share {
        step * 100.0
    } else {
        step
    };
    let mut decimals = (-shown.log10() - 1e-9).ceil().max(0.0) as usize;
    // `2e6` is short enough for the vertical axis, and `0` beside `2e-9`.
    if v.abs() >= 1e6 {
        decimals = 7;
    } else if v == 0.0 && decimals > 6 {
        decimals = 0;
    }
    unit.with_decimals(v, decimals)
}

/// A picture with two axes, in which values have a place.
struct Plot {
    x: Axis,
    y: Axis,
    out: String,
    /// The areas that no name may cover: left, top, right, bottom.
    taken: Vec<[f64; 4]>,
}

impl Plot {
    fn new(mut x: Axis, mut y: Axis, left: f64, right: f64) -> Self {
        (x.from, x.to, y.from, y.to) = (left, right, BOTTOM, TOP);
        let mut out = String::new();
        for (v, label) in &y.ticks {
            let at = y.at(*v);
            out += &format!("<path class=\"g\" d=\"M{left:.1} {at:.1}H{right:.1}\"/>\n");
            text(&mut out, (left - 8.0, at + 4.0), "e", label);
        }
        for (v, label) in &x.ticks {
            text(&mut out, (x.at(*v), BOTTOM + 18.0), "m", label);
        }
        out += &format!("<path class=\"a\" d=\"M{left:.1} {BOTTOM}H{right:.1}\"/>\n");
        let middle = (left + right) / 2.0;
        text(&mut out, (left - 8.0, TOP - 11.0), "", y.title);
        text(&mut out, (middle, BOTTOM + 37.0), "m", x.title);
        let taken = Vec::new();
        Self { x, y, out, taken }
    }

    fn at(&self, (x, y): Point) -> Point {
        (self.x.at(x), self.y.at(y))
    }

    /// Keeps names away from the stretch between two points of the picture.
    fn take(&mut self, (x1, y1): Point, (x2, y2): Point) {
        let steps = ((x2 - x1).abs().max((y2 - y1).abs()) / 6.0).ceil().max(1.0);
        for i in 0..=steps as u32 {
            let t = f64::from(i) / steps;
            let (x, y) = (x1 + t * (x2 - x1), y1 + t * (y2 - y1));
            self.taken.push([x - 3.0, y - 3.0, x + 3.0, y + 3.0]);
        }
    }

    /// A line with a gap where a point has no place. A few points show as dots too.
    fn line(&mut self, points: &[Point], class: &str) {
        let mut path = String::new();
        let mut dots = Vec::new();
        for part in points.split(|p| !drawable(p.1)) {
            let part: Vec<Point> = part.iter().map(|p| self.at(*p)).collect();
            for (i, (x, y)) in part.iter().enumerate() {
                path += &format!("{}{x:.1} {y:.1}", if i == 0 { 'M' } else { 'L' });
            }
            for pair in part.windows(2) {
                self.take(pair[0], pair[1]);
            }
            if points.len() <= ROWS || part.len() == 1 {
                dots.extend(part);
            }
        }
        self.out += &format!("<path class=\"l {class}\" d=\"{path}\"/>\n");
        for at in dots {
            self.dot(at, class);
        }
    }

    fn dot(&mut self, (x, y): Point, class: &str) {
        self.out += &format!("<circle class=\"d {class}\" cx=\"{x:.1}\" cy=\"{y:.1}\" r=\"5\"/>\n");
    }

    /// Writes `name` at the first of `spots` where it covers nothing. A spot is the middle height
    /// of a text, and its left end, or with the class `e` its right end. Without such a spot, the
    /// name is left to the tooltips and the table.
    fn name(&mut self, name: &str, spots: impl IntoIterator<Item = (Point, &'static str)>) {
        let width = text_width(name);
        let area = |((x, y), class): (Point, &str)| {
            let left = if class == "e" { x - width } else { x };
            [left - 2.0, y - 7.0, left + width + 2.0, y + 7.0]
        };
        let free = |spot: &(Point, &str)| {
            let a = area(*spot);
            let covers = |b: &[f64; 4]| a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];
            a[0] >= self.x.from && a[2] <= WIDTH && !self.taken.iter().any(covers)
        };
        if let Some(((x, y), class)) = spots.into_iter().find(free) {
            self.taken.push(area(((x, y), class)));
            text(&mut self.out, (x, y + 4.0), &format!("o {class}"), name);
        }
    }

    /// Tooltips on upright strips, one around each value of the horizontal axis.
    fn tips(&mut self, tips: &[(f64, String)]) {
        // The strips meet halfway between two values.
        let at: Vec<f64> = tips.iter().map(|(x, _)| self.x.at(*x)).collect();
        let mut edges = vec![self.x.from];
        edges.extend(at.windows(2).map(|pair| (pair[0] + pair[1]) / 2.0));
        edges.push(self.x.to);
        for ((_, tip), edge) in tips.iter().zip(edges.windows(2)) {
            let (left, width) = (edge[0], edge[1] - edge[0]);
            if width > 0.5 {
                self.out += &format!(
                    "<rect class=\"h\" x=\"{left:.1}\" y=\"{TOP}\" width=\"{width:.1}\" \
                     height=\"{:.1}\"><title>{}</title></rect>\n",
                    BOTTOM - TOP,
                    esc(tip)
                );
            }
        }
    }
}

/// A chart of lines over the training steps.
struct Chart {
    title: &'static str,
    /// What the vertical axis shows.
    y: (&'static str, Unit),
    /// At most three, with their names.
    lines: Vec<(&'static str, Vec<Point>)>,
    /// The step of the best validation.
    best: Option<f64>,
}

impl Chart {
    /// The lines that have points, each with the colour of its place in the list.
    fn lines(&self) -> Vec<(&'static str, &[Point], &'static str)> {
        let lines = self.lines.iter().zip(["c1", "c2", "c3"]);
        let lines = lines.map(|((name, points), class)| (*name, points.as_slice(), class));
        lines.filter(|(_, points, _)| !points.is_empty()).collect()
    }

    /// The chart with its table: a row for some points of each line.
    fn block(&self) -> Option<Block> {
        let lines = self.lines();
        let some = lines.iter().flat_map(|(_, points, _)| sample(points, ROWS));
        let mut steps: Vec<f64> = some.map(|p| p.0).collect();
        steps.sort_by(f64::total_cmp);
        steps.dedup();
        let (mut rows, mut tips) = (Vec::new(), Vec::new());
        for step in steps {
            let (mut row, mut tip) = (vec![Unit::Count.text(step)], Vec::new());
            for (name, points, _) in &lines {
                let y = points.iter().rfind(|p| p.0 == step);
                let y = y.map(|p| self.y.1.text(p.1));
                tip.extend(y.as_ref().map(|y| format!("{name} {y}")));
                row.push(y.unwrap_or("–".to_string()));
            }
            tips.push((step, format!("Step {}: {}", row[0], tip.join(", "))));
            rows.push(row);
        }
        let ys = lines.iter().flat_map(|(_, points, _)| *points);
        let note = match ys.filter(|p| !drawable(p.1)).count() {
            0 => String::new(),
            1 => "One value is not a finite number.".to_string(),
            n => format!("{n} values are not finite numbers."),
        };
        let names = lines.iter().map(|(name, ..)| name.to_string());
        (!rows.is_empty()).then(|| Block {
            title: self.title.to_string(),
            note,
            chart: self.svg(&tips).unwrap_or_default(),
            head: ["Step".to_string()].into_iter().chain(names).collect(),
            names: 0,
            rows,
        })
    }

    /// The picture, or None when nothing in it can be drawn.
    fn svg(&self, tips: &[(f64, String)]) -> Option<String> {
        let lines = self.lines();
        let points = lines.iter().flat_map(|(_, points, _)| *points);
        let drawn = points.filter(|p| drawable(p.1)).copied();
        let (mut xs, ys): (Vec<f64>, Vec<f64>) = drawn.unzip();
        let y = Axis::around(self.y, &ys)?;
        xs.extend(self.best);
        let x = Axis::around(("Training step", Unit::Count), &xs)?;
        let numbers = y.ticks.iter().map(|(_, label)| text_width(label) + 16.0);
        let left = numbers.fold(LEFT, f64::max);
        let names = lines.iter().map(|(name, ..)| text_width(name));
        let right = WIDTH - 24.0 - names.fold(0.0, f64::max);
        let mut plot = Plot::new(x, y, left, right);
        if let Some(best) = self.best {
            let x = plot.x.at(best);
            plot.out += &format!("<path class=\"r\" d=\"M{x:.1} {BOTTOM}V{TOP}\"/>\n");
            plot.take((x, BOTTOM), (x, TOP));
        }
        for (_, points, class) in &lines {
            plot.line(&thin(points), class);
        }
        plot.tips(tips);

        let ends = lines.iter().filter_map(|(name, points, class)| {
            let last = points.iter().rfind(|p| drawable(p.1))?;
            Some((plot.at(*last), *name, *class))
        });
        let mut ends: Vec<(Point, &str, &str)> = ends.collect();
        ends.sort_by(|a, b| a.0.1.total_cmp(&b.0.1));
        // Below each other in the order of the lines, and all of them above the axis.
        let (left, mut above) = (plot.x.to + 20.0, 0.0);
        for (i, (end, name, class)) in ends.iter().enumerate() {
            let lowest = BOTTOM - 15.0 * (ends.len() - 1 - i) as f64;
            let y = end.1.max(above + 15.0).min(lowest);
            above = y;
            if left - end.0 > 40.0 || (y - end.1).abs() > 4.0 {
                let (x1, y1, x2) = (end.0 + 5.0, end.1, left - 8.0);
                plot.out +=
                    &format!("<path class=\"lead\" d=\"M{x1:.1} {y1:.1}L{x2:.1} {y:.1}\"/>\n");
            }
            plot.dot((left - 8.0, y), class);
            plot.name(name, [((left, y), "")]);
        }
        if let Some(best) = self.best {
            let x = plot.x.at(best);
            // From the top down, on both sides of the line.
            let spots = (1..20).flat_map(|i| {
                let y = TOP + (BOTTOM - TOP) * f64::from(i) / 20.0;
                [((x + 8.0, y), ""), ((x - 8.0, y), "e")]
            });
            plot.name(&format!("best, step {}", Unit::Count.text(best)), spots);
        }
        Some(format!(
            "<svg viewBox=\"0 0 {WIDTH} {0}\" width=\"{WIDTH}\" role=\"img\" aria-label=\"{1}\">\n{2}</svg>",
            BOTTOM + 48.0,
            esc(&self.words()),
            plot.out
        ))
    }

    /// What the chart shows, for somebody who cannot see it.
    fn words(&self) -> String {
        let (what, unit) = self.y;
        let mut words = format!("{}. {what} by training step.", self.title);
        for (name, points, _) in self.lines() {
            let at =
                |(step, y): Point| format!("{} at step {}", unit.text(y), Unit::Count.text(step));
            let (first, last) = (points[0], points[points.len() - 1]);
            words += &format!(" {name}: {}, {}.", at(first), at(last));
        }
        if let Some(best) = self.best {
            words += &format!(
                " The best validation was at step {}.",
                Unit::Count.text(best)
            );
        }
        words
    }
}

/// A long line in at most 1,000 points: the lowest and the highest of each stretch, so that its
/// peaks still show.
fn thin(points: &[Point]) -> Vec<Point> {
    if points.len() <= 1000 {
        return points.to_vec();
    }
    let ends = |part: &[Point]| {
        let by = |a: &usize, b: &usize| part[*a].1.total_cmp(&part[*b].1);
        let low = (0..part.len()).min_by(by).unwrap_or(0);
        let high = (0..part.len()).max_by(by).unwrap_or(0);
        [part[low.min(high)], part[low.max(high)]]
    };
    points
        .chunks(points.len().div_ceil(500))
        .flat_map(ends)
        .collect()
}

/// The colours are from a checked palette: in both modes the three lines differ for every kind of
/// colour vision. Paper always gets the light mode.
const STYLE: &str = r#"
:root{color-scheme:light;--page:#f9f9f9;--card:#ffffff;--ink:#191919;--soft:#666666;--grid:#e7e7e7;--axis:#c2c2c2;--c1:#257de0;--c2:#f47230;--c3:#00b894}
@media screen and (prefers-color-scheme:dark){:root{color-scheme:dark;--page:#0b0b0b;--card:#191919;--ink:#efefef;--soft:#9c9c9c;--grid:#303030;--axis:#474747;--c1:#338ced;--c2:#e76624;--c3:#00a888}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:76rem;margin:0 auto;padding:1.5rem}
h1{font-size:1.6rem;margin:0 0 1rem;overflow-wrap:anywhere}
h2,figcaption{font-size:1rem;font-weight:600;margin:0 0 .75rem}
p{color:var(--soft);font-size:.85rem;margin:.5rem 0}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,30rem),1fr));gap:1rem}
section,figure{background:var(--card);border:1px solid var(--grid);border-radius:8px;padding:1rem;margin:0;min-width:0}
section{grid-column:1/-1}
.scroll{overflow-x:auto}
table{border-collapse:collapse;font-size:.85rem;font-variant-numeric:tabular-nums}
th,td{padding:.3rem .75rem;border-bottom:1px solid var(--grid);text-align:right;vertical-align:top;white-space:nowrap}
th{color:var(--soft);font-weight:500}
.t{text-align:left;white-space:normal;overflow-wrap:anywhere;min-width:8rem;max-width:60rem}
summary{cursor:pointer;color:var(--soft);font-size:.85rem}
svg{display:block;max-width:100%;min-width:29rem;height:auto;font-size:12px}
text{fill:var(--soft);font-variant-numeric:tabular-nums}
.e{text-anchor:end}.m{text-anchor:middle}
.o{fill:var(--ink);paint-order:stroke;stroke:var(--card);stroke-width:4px;stroke-linejoin:round}
.g{stroke:var(--grid)}.a{stroke:var(--axis)}.lead{stroke:var(--soft)}
.r{stroke:var(--soft);stroke-width:1.5;stroke-dasharray:6 4}
.l{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.l.c1{stroke:var(--c1)}.l.c2{stroke:var(--c2)}.l.c3{stroke:var(--c3)}
.d{stroke:var(--card);stroke-width:2}
.d.c1{fill:var(--c1)}.d.c2{fill:var(--c2)}.d.c3{fill:var(--c3)}
.h{fill:transparent}.h:hover{fill:var(--soft);fill-opacity:.15}
@media print{body{background:none;font-size:12px}main{padding:0}.cards{display:block}section,figure{break-inside:avoid;margin-bottom:1rem}h2,figcaption{break-after:avoid}tr{break-inside:avoid}details:not([open]){display:none}}
"#;
