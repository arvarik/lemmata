//! A report as one HTML page: the tables of the text report, with charts as inline SVG. The page
//! has no script and loads nothing, so it opens offline.

use std::collections::HashMap;

use anyhow::Result;

use super::Evaluation;
use super::render::{COVERAGE_TITLE, RELIABILITY_TITLE, Section, number, thresholds_title};
use super::report::{CoverageLevel, Curve, Interval, Metrics, ReliabilityBin, Thresholds};

/// Size of a chart, and the space around its plot for the ticks and the axis titles.
const WIDTH: f64 = 380.0;
const HEIGHT: f64 = 290.0;
const LEFT: f64 = 56.0;
const RIGHT: f64 = 16.0;
const TOP: f64 = 12.0;
const BOTTOM: f64 = 44.0;

const STYLE: &str = "
:root { color-scheme: light dark; --page: #f9f9f9; --surface: #ffffff; --ink: #191919;
  --muted: #666666; --grid: #e7e7e7; --axis: #c2c2c2; --series: #257de0; }
@media (prefers-color-scheme: dark) { :root { --page: #0b0b0b; --surface: #191919;
  --ink: #efefef; --muted: #9c9c9c; --grid: #303030; --axis: #474747; --series: #338ced; } }
body { margin: 0 auto; max-width: 1100px; padding: 24px 16px; background: var(--page);
  color: var(--ink); font: 14px/1.5 system-ui, -apple-system, 'Segoe UI', sans-serif; }
h1 { font-size: 22px; overflow-wrap: anywhere; }
h2 { font-size: 16px; margin: 0 0 8px; overflow-wrap: anywhere; }
section, .tile { background: var(--surface); border: 1px solid var(--grid); border-radius: 8px; }
section { padding: 16px; margin: 16px 0; }
.tiles, .row { display: flex; flex-wrap: wrap; gap: 16px 32px; }
.tiles { gap: 16px; }
.tile { flex: 1 1 140px; padding: 12px 16px; }
.tile b { display: block; font-size: 26px; font-weight: 600; }
.tile, small, figcaption, li { color: var(--muted); }
.tile b, figcaption b { color: var(--ink); }
ul { margin: 0 0 12px; padding-left: 18px; }
figure { flex: 0 1 380px; margin: 0; }
figcaption ul { list-style: none; margin: 4px 0 0; padding: 0; }
li svg { width: 24px; height: 24px; vertical-align: middle; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; font-variant-numeric: tabular-nums; }
th { color: var(--muted); font-weight: 500; }
th, td { padding: 5px 10px; text-align: right; border-bottom: 1px solid var(--grid); }
th:first-child, td:first-child { text-align: left; }
.heat { text-align: center; border: 2px solid var(--surface);
  background: color-mix(in srgb, var(--series) calc(var(--share) * 75%), transparent); }
svg { width: 100%; height: auto; }
svg text { fill: var(--muted); font-size: 11px; }
.grid { stroke: var(--grid); }
.axis { stroke: var(--axis); }
.reference { stroke: var(--muted); stroke-width: 1.5; stroke-dasharray: 6 4; fill: none; }
.line { stroke: var(--series); stroke-width: 2; stroke-linejoin: round; stroke-linecap: round;
  fill: none; }
.area { fill: var(--series); fill-opacity: 0.1; }
.bar { fill: var(--series); }
.dot { fill: var(--series); stroke: var(--surface); stroke-width: 2; }
.point { fill: var(--ink); stroke: var(--surface); stroke-width: 2; }
.ring { fill: transparent; stroke: var(--ink); stroke-width: 1.5; }
";

impl Evaluation {
    /// The report as a web page, with charts of the calibration, the risk, and the thresholds.
    pub fn to_html(&self) -> Result<String> {
        let report = &self.report;
        let mut charts = HashMap::from([
            (
                RELIABILITY_TITLE.to_string(),
                reliability_chart(&report.reliability),
            ),
            (
                COVERAGE_TITLE.to_string(),
                risk_chart(&report.risk_coverage),
            ),
        ]);
        let (judged, _) = self.predictions.judged()?;
        for (qid, question) in &report.questions {
            let curve = Curve::new(judged.iter().filter(|a| a.question_id == qid));
            // Without both classes, the rates of the curves have nothing to divide by.
            let curve = curve.filter(Curve::has_both_classes);
            if let Some((curve, thresholds)) = curve.zip(question.thresholds.as_ref()) {
                let html = threshold_charts(&curve, thresholds, &question.metrics);
                charts.insert(thresholds_title(qid), html);
            }
        }

        let mut sections = report.sections();
        let title = escape(&sections[0].title);
        let notes = notes_html(&std::mem::take(&mut sections[0].notes));
        sections[0].title = "Accuracy".to_string();
        let sections: String = sections
            .iter()
            .map(|s| {
                let chart = charts.get(&s.title).map_or("", String::as_str);
                format!(
                    "<section><h2>{}</h2>{}<div class=\"row\">{chart}{}</div></section>\n",
                    escape(&s.title),
                    notes_html(&s.notes),
                    table_html(s)
                )
            })
            .collect();
        Ok(format!(
            "<!DOCTYPE html>
<html lang=\"en\">
<head>
<meta charset=\"utf-8\">
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'\">
<title>{title}</title>
<style>{STYLE}</style>
</head>
<body>
<h1>{title}</h1>
{notes}
<div class=\"tiles\">{}</div>
{sections}</body>
</html>
",
            tiles(&report.overall)
        ))
    }
}

/// Labels, ids, and model names come from the user's files, so all text goes through here.
fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

fn tiles(m: &Metrics) -> String {
    let tile = |(name, value, interval): (&str, Option<f64>, Option<Interval>)| {
        let interval = interval.map_or(String::new(), |[low, high]| {
            format!("<small>95%: {low:.4} to {high:.4}</small>")
        });
        format!(
            "<div class=\"tile\">{name}<b>{}</b>{interval}</div>",
            number(value)
        )
    };
    [
        ("Accuracy", m.accuracy, m.accuracy_ci95),
        ("Macro-F1", m.macro_f1, m.macro_f1_ci95),
        ("NLL", m.nll, m.nll_ci95),
        ("ECE", m.ece, None),
        ("AURC", m.aurc, None),
    ]
    .map(tile)
    .concat()
}

fn notes_html(notes: &[String]) -> String {
    let notes: String = notes
        .iter()
        .map(|note| format!("<li>{}</li>", escape(note)))
        .collect();
    match notes.is_empty() {
        true => notes,
        false => format!("<ul>{notes}</ul>"),
    }
}

fn table_html(section: &Section) -> String {
    let row = |cells: String| format!("<tr>{cells}</tr>");
    let header = section.header.iter();
    let header = header.map(|h| format!("<th>{}</th>", escape(h))).collect();
    let rows: String = section
        .rows
        .iter()
        .map(|cells| {
            // The counts of the confusion matrix are darker the larger their share of the row is.
            let count = |cell: &String| cell.parse().unwrap_or(0.0);
            let matrix = section.matrix_from.unwrap_or(cells.len());
            let sum: f64 = cells[matrix..].iter().map(count).sum();
            let cell = |(i, cell): (usize, &String)| match i >= matrix {
                true => format!(
                    "<td class=\"heat\" style=\"--share: {:.3}\">{cell}</td>",
                    count(cell) / f64::max(sum, 1.0)
                ),
                false => format!("<td>{}</td>", escape(cell)),
            };
            row(cells.iter().enumerate().map(cell).collect())
        })
        .collect();
    format!(
        "<div class=\"scroll\"><table><thead>{}</thead><tbody>{rows}</tbody></table></div>",
        row(header)
    )
}

/// A plot with x from 0 to 1 and y from 0 to `top`.
struct Plot {
    top: f64,
    marks: String,
}

impl Plot {
    /// `x_title` and `y_title` name the axes.
    fn new(top: f64, x_title: &str, y_title: &str) -> Self {
        let mut plot = Self {
            top,
            marks: String::new(),
        };
        let [left, bottom] = plot.at([0.0, 0.0]);
        let right = plot.at([1.0, 0.0])[0];
        for i in 0..=5 {
            let share = f64::from(i) / 5.0;
            let [x, y] = plot.at([share, share * top]);
            let class = if i == 0 { "axis" } else { "grid" };
            let decimals = if top < 0.5 { 2 } else { 1 };
            plot.marks += &format!(
                "<line class=\"{class}\" x1=\"{left}\" x2=\"{right}\" y1=\"{y:.1}\" y2=\"{y:.1}\"/>\
                 <text x=\"{x:.1}\" y=\"{:.1}\" text-anchor=\"middle\">{share:.1}</text>\
                 <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\">{:.decimals$}</text>",
                bottom + 16.0,
                left - 14.0,
                y + 4.0,
                share * top
            );
        }
        let middle = (left + right) / 2.0;
        plot.marks += &format!(
            "<text x=\"{middle}\" y=\"{:.1}\" text-anchor=\"middle\">{x_title}</text>\
             <text transform=\"translate(12 {:.1}) rotate(-90)\" text-anchor=\"middle\">{y_title}</text>",
            bottom + 34.0,
            (bottom + TOP) / 2.0
        );
        plot
    }

    fn at(&self, [x, y]: [f64; 2]) -> [f64; 2] {
        [
            LEFT + x * (WIDTH - LEFT - RIGHT),
            TOP + (1.0 - y / self.top) * (HEIGHT - TOP - BOTTOM),
        ]
    }

    /// A line through `points`. It leaves out a point that is too close to the one before to see.
    fn line(&mut self, class: &str, points: &[[f64; 2]]) {
        let mut kept: Vec<[f64; 2]> = Vec::new();
        for (i, point) in points.iter().enumerate() {
            let [x, y] = self.at(*point);
            let far = kept
                .last()
                .is_none_or(|l| (l[0] - x).abs().max((l[1] - y).abs()) > 0.3);
            if far || i + 1 == points.len() {
                kept.push([x, y]);
            }
        }
        let points: Vec<String> = kept.iter().map(|[x, y]| format!("{x:.1},{y:.1}")).collect();
        self.marks += &format!(
            "<polyline class=\"{class}\" points=\"{}\"/>",
            points.join(" ")
        );
    }

    /// The line of the data, and the area under it.
    fn curve(&mut self, points: &[[f64; 2]]) {
        let (Some(first), Some(last)) = (points.first(), points.last()) else {
            return;
        };
        let mut area = points.to_vec();
        area.extend([[last[0], 0.0], [first[0], 0.0]]);
        self.line("area", &area);
        self.line("line", points);
    }

    /// A circle that shows `tip` under the pointer.
    fn circle(&mut self, class: &str, radius: f64, point: [f64; 2], tip: &str) {
        let [x, y] = self.at(point);
        self.marks += &format!(
            "<circle class=\"{class}\" cx=\"{x:.1}\" cy=\"{y:.1}\" r=\"{radius}\"><title>{}</title></circle>",
            escape(tip)
        );
    }

    /// `name` is the accessible name of the chart, and `caption` is HTML.
    fn figure(&self, name: &str, caption: &str) -> String {
        format!(
            "<figure><svg viewBox=\"0 0 {WIDTH} {HEIGHT}\" role=\"img\" aria-label=\"{name}\">{}</svg>\
             <figcaption>{caption}</figcaption></figure>",
            self.marks
        )
    }
}

fn reliability_chart(bins: &[ReliabilityBin]) -> String {
    let mut plot = Plot::new(1.0, "Confidence", "Accuracy");
    plot.line("reference", &[[0.0, 0.0], [1.0, 1.0]]);
    let mut counts = String::new();
    let most = bins.iter().map(|b| b.count).max().unwrap_or(0).max(1);
    let filled = || {
        bins.iter()
            .filter_map(|b| Some((b, b.mean_confidence?, b.accuracy?)))
    };
    for (_, confidence, accuracy) in filled() {
        plot.line("line", &[[confidence, confidence], [confidence, accuracy]]);
    }
    for (bin, confidence, accuracy) in filled() {
        let tip = format!(
            "{} answers: mean confidence {confidence:.4}, accuracy {accuracy:.4}",
            bin.count
        );
        plot.circle("dot", 5.0, [confidence, accuracy], &tip);
        let height = (60.0 * bin.count as f64 / most as f64).max(1.0);
        let x = plot.at([(bin.low + bin.high) / 2.0, 0.0])[0] - 12.0;
        let radius = height.min(4.0);
        counts += &format!(
            "<path class=\"bar\" d=\"M{x:.1} 80v{:.1}q0 -{radius:.1} {radius:.1} -{radius:.1}h{:.1}\
             q{radius:.1} 0 {radius:.1} {radius:.1}v{:.1}z\"><title>{} answers from {:.1} to {:.1}</title></path>\
             <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\">{}</text>",
            radius - height,
            24.0 - 2.0 * radius,
            height - radius,
            bin.count,
            bin.low,
            bin.high,
            x + 12.0,
            76.0 - height,
            bin.count
        );
    }
    let [left, right] = [plot.at([0.0; 2])[0], plot.at([1.0, 0.0])[0]];
    let caption = format!(
        "<b>Accuracy against confidence.</b> A dot on the dashed line is calibrated. Below it, the \
         model is too confident.<svg viewBox=\"0 0 {WIDTH} 100\" role=\"img\" \
         aria-label=\"Answers in each confidence bin\">{counts}<line class=\"axis\" x1=\"{left}\" \
         x2=\"{right}\" y1=\"80\" y2=\"80\"/><text x=\"{left}\" y=\"96\" text-anchor=\"middle\">0.0</text>\
         <text x=\"{right}\" y=\"96\" text-anchor=\"middle\">1.0</text></svg>\
         <b>Answers in each confidence bin</b>"
    );
    plot.figure("Reliability diagram", &caption)
}

fn risk_chart(levels: &[CoverageLevel]) -> String {
    let risk: Vec<[f64; 2]> = levels
        .iter()
        .map(|l| [l.coverage, 1.0 - l.accuracy])
        .collect();
    let highest = risk.iter().map(|p| p[1]).fold(0.0, f64::max);
    let tops = [0.05, 0.1, 0.2, 0.5, 1.0];
    let top = tops.into_iter().find(|t| highest <= *t).unwrap_or(1.0);
    let mut plot = Plot::new(top, "Share of the answers that is kept", "Error rate");
    plot.curve(&risk);
    for (level, point) in levels.iter().zip(&risk) {
        let tip = format!(
            "The {} most confident answers: error rate {:.4}, lowest probability {:.4}",
            level.count, point[1], level.min_probability
        );
        plot.circle("dot", 5.0, *point, &tip);
    }
    let caption = "<b>Error rate of the most confident answers.</b> Lower is better.";
    plot.figure("Risk-coverage curve", caption)
}

/// The ROC curve and the precision-recall curve of a `noul` question, with its thresholds.
fn threshold_charts(curve: &Curve, thresholds: &Thresholds, metrics: &Metrics) -> String {
    let (negatives, positives) = (curve.negatives as f64, curve.positives as f64);
    let mut roc = Plot::new(1.0, "False positive rate", "True positive rate (recall)");
    roc.line("reference", &[[0.0, 0.0], [1.0, 1.0]]);
    let mut rates = vec![[0.0, 0.0]];
    let mut precisions = Vec::new();
    for ([_, right_before], [wrong, right]) in curve.steps() {
        rates.push([wrong / negatives, right / positives]);
        let precision = right / (wrong + right);
        precisions.push([right_before / positives, precision]);
        precisions.push([right / positives, precision]);
    }
    roc.curve(&rates);
    let share = positives / (negatives + positives);
    let mut pr = Plot::new(1.0, "Recall", "Precision");
    pr.line("reference", &[[0.0, share], [1.0, share]]);
    pr.curve(&precisions);

    // Thresholds can fall on one point, so their marks fit around each other.
    let points = [
        ("used by the model", Some(&thresholds.at_half), "point", 4.0),
        ("best F1", thresholds.best_f1.as_ref(), "ring", 8.0),
        ("lowest cost", Some(&thresholds.lowest_cost), "ring", 11.0),
    ];
    let mut legend = String::new();
    // The largest first, so that every mark can have the pointer.
    for (name, point, class, radius) in points.into_iter().rev() {
        let Some(point) = point else { continue };
        let from = point.threshold;
        let (wrong, right) = curve.at(from);
        let tip = format!("{name}: true from {from:.4}");
        roc.circle(
            class,
            radius,
            [wrong as f64 / negatives, right as f64 / positives],
            &tip,
        );
        if let Some((precision, recall)) = point.precision.zip(point.recall) {
            pr.circle(class, radius, [recall, precision], &tip);
        }
        legend.insert_str(
            0,
            &format!(
                "<li><svg viewBox=\"0 0 24 24\" aria-hidden=\"true\"><circle class=\"{class}\" cx=\"12\" \
                 cy=\"12\" r=\"{radius}\"/></svg> {tip}</li>"
            ),
        );
    }
    let roc = roc.figure(
        "ROC curve",
        &format!(
            "<b>ROC curve, area {}.</b> The dashed line is chance.<ul>{legend}</ul>",
            number(metrics.roc_auc)
        ),
    );
    let pr = pr.figure(
        "Precision-recall curve",
        &format!(
            "<b>Precision-recall curve, area {}.</b> The dashed line is the share of true answers, {share:.4}.",
            number(metrics.pr_auc)
        ),
    );
    roc + &pr
}
