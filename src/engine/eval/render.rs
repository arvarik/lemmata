//! A report as text. The terminal tables and the Markdown draw the same sections.

use anyhow::Result;

use super::predictions::InvalidLabel;
use super::report::{EvalReport, Interval, Metrics, OperatingPoint, QuestionReport};
use crate::engine::slicing::SliceBy;
use crate::ui::clean;
use crate::ui::term::{self, Cell, ColorMode, Column, Report, Table, Verdict};

/// A question with more labels than this shows its most frequent mistakes, not its confusion
/// matrix.
const MAX_MATRIX_LABELS: usize = 15;

/// Labels that such a question shows, the lowest F1 first.
const MAX_LABEL_ROWS: usize = 10;

/// The sections that the HTML page adds a chart to.
pub(super) const RELIABILITY_TITLE: &str = "Reliability";
pub(super) const COVERAGE_TITLE: &str = "Accuracy of the most confident answers";
pub(super) fn thresholds_title(qid: &str) -> String {
    format!("Thresholds of {qid}")
}

/// A title, lines of text, and a table.
pub(crate) struct Section {
    pub title: String,
    pub notes: Vec<String>,
    pub header: Vec<String>,
    pub rows: Vec<Vec<String>>,
}

impl Section {
    pub fn new(title: impl Into<String>, header: &[&str], rows: Vec<Vec<String>>) -> Self {
        Self {
            title: title.into(),
            notes: Vec::new(),
            header: header.iter().map(|h| h.to_string()).collect(),
            rows,
        }
    }

    /// Leave out those of `columns` in which nothing applies.
    fn without_empty(mut self, columns: &[&str]) -> Self {
        let is_empty = |i: usize| self.rows.iter().all(|row| row[i] == "N/A");
        let header = self.header.iter().enumerate();
        let keep: Vec<bool> = header
            .map(|(i, name)| !columns.contains(&name.as_str()) || !is_empty(i))
            .collect();
        for row in self.rows.iter_mut().chain([&mut self.header]) {
            let mut kept = keep.iter();
            row.retain(|_| kept.next() == Some(&true));
        }
        self
    }

    pub fn to_table(&self) -> String {
        let color = ColorMode::for_stdout();
        let mut sections = Vec::new();
        let title = term::sanitize(&self.title);
        if !title.trim().is_empty() {
            sections.push(title.trim().to_string());
        }
        if !self.notes.is_empty() {
            let notes: Vec<String> = self
                .notes
                .iter()
                .map(|n| format!("  {}", term::sanitize(n).trim()))
                .collect();
            sections.push(notes.join("\n"));
        }
        if !self.rows.is_empty() {
            let cols: Vec<Column> = self
                .header
                .iter()
                .enumerate()
                .map(|(i, h)| {
                    if i == 0 {
                        Column::left(h)
                    } else if self
                        .rows
                        .iter()
                        .all(|r| r.get(i).is_none_or(|c| is_numeric_cell(c)))
                    {
                        Column::right(h)
                    } else {
                        Column::left(h)
                    }
                })
                .collect();
            let mut table = Table::new(cols);
            for row in &self.rows {
                let cells: Vec<Cell> = row
                    .iter()
                    .map(|val| match val.as_str() {
                        "FAIL" => Cell::fail("FAIL"),
                        "pass" => Cell::pass("pass"),
                        _ => Cell::text(val),
                    })
                    .collect();
                table.row(cells);
            }
            sections.push(table.render(color));
        }
        let mut out = sections.join("\n");
        out.push('\n');
        out
    }

    pub fn to_markdown(&self) -> String {
        let cell = |text: &String| text.replace('|', "\\|").replace(['\n', '\r'], " ");
        let mut text = format!("## {}\n\n", cell(&self.title));
        for note in &self.notes {
            text += &format!("- {}\n", cell(note));
        }
        if !self.notes.is_empty() {
            text += "\n";
        }
        if !self.rows.is_empty() {
            let head: Vec<String> = self.header.iter().map(cell).collect();
            text += &format!("| {} |\n", head.join(" | "));
            let sep: Vec<&str> = self.header.iter().map(|_| "---").collect();
            text += &format!("| {} |\n", sep.join(" | "));
            for row in &self.rows {
                let vals: Vec<String> = row.iter().map(cell).collect();
                text += &format!("| {} |\n", vals.join(" | "));
            }
            text += "\n";
        }
        text
    }
}

fn is_numeric_cell(s: &str) -> bool {
    let t = s.trim();
    t.is_empty()
        || t == "-"
        || t == "N/A"
        || t.starts_with(|c: char| c.is_ascii_digit() || matches!(c, '+' | '-' | '$' | '<' | '['))
}

pub(crate) fn number(value: Option<f64>) -> String {
    value.map_or("N/A".to_string(), |v| format!("{v:.4}"))
}

/// Every metric under its JSON name, with its interval.
fn values(m: &Metrics) -> [(&'static str, Option<f64>, Option<Interval>); 19] {
    [
        ("sample_count", Some(m.sample_count as f64), None),
        ("accuracy", m.accuracy, m.accuracy_ci95),
        ("accuracy_wilson95", m.accuracy, m.accuracy_wilson95),
        ("macro_f1", m.macro_f1, m.macro_f1_ci95),
        ("weighted_f1", m.weighted_f1, m.weighted_f1_ci95),
        ("micro_f1", m.micro_f1, None),
        ("exact_match", m.exact_match, None),
        ("soft_accuracy", m.soft_accuracy, None),
        ("score_mae", m.score_mae, None),
        ("nll", m.nll, m.nll_ci95),
        ("brier_score", m.brier_score, None),
        ("ece", m.ece, None),
        ("ace", m.ace, None),
        ("mce", m.mce, None),
        ("avg_confidence", m.avg_confidence, None),
        ("aurc", m.aurc, None),
        ("excess_aurc", m.excess_aurc, None),
        ("roc_auc", m.roc_auc, None),
        ("pr_auc", m.pr_auc, None),
    ]
}

fn estimate(value: Option<f64>, interval: Option<Interval>) -> String {
    match interval {
        Some([low, high]) => format!("{} [{low:.4}, {high:.4}]", number(value)),
        None => number(value),
    }
}

impl EvalReport {
    /// The stdout-only terminal report (omitting warnings sent to stderr),
    /// matching `design/cli/eval.txt`.
    pub fn to_table_stdout(&self) -> String {
        let m = &self.overall;
        let model_short = self.model.rsplit('/').next().unwrap_or(&self.model);
        let lat_part = self
            .avg_latency_ms
            .map(|ms| format!(", {}/item", term::fmt_ms(ms)))
            .unwrap_or_default();

        let (verdict, headline) = if m.sample_count == 0 {
            (
                Verdict::Warn,
                format!("0 judged answers  {model_short}{lat_part}"),
            )
        } else if let Some(acc) = m.accuracy {
            let right = (acc * m.sample_count as f64).round() as u64;
            (
                Verdict::Pass,
                format!(
                    "{} right ({} of {} answers)  {model_short}{lat_part}",
                    term::fmt_pct(acc),
                    term::fmt_count(right),
                    term::fmt_count(m.sample_count as u64)
                ),
            )
        } else {
            (
                Verdict::Pass,
                format!(
                    "{} judged answers  {model_short}{lat_part}",
                    term::fmt_count(m.sample_count as u64)
                ),
            )
        };

        let mut table = Table::new([
            Column::left("Question"),
            Column::right("Accuracy"),
            Column::right("95 % interval"),
            Column::right("Macro-F1"),
            Column::right("NLL"),
            Column::right("ECE"),
        ]);

        let fmt_ci = |metrics: &Metrics| -> String {
            match metrics.accuracy_ci95.or(metrics.accuracy_wilson95) {
                Some([lo, hi]) => term::fmt_pct_interval(lo, hi),
                None => term::DASH.into(),
            }
        };

        table.row([
            "All answers".to_string(),
            term::fmt_pct_opt(m.accuracy),
            fmt_ci(m),
            term::fmt_score_opt(m.macro_f1),
            term::fmt_score_opt(m.nll),
            term::fmt_score_opt(m.ece),
        ]);

        let mut q_rows: Vec<(&String, &QuestionReport)> = self.questions.iter().collect();
        q_rows.sort_by(|a, b| {
            b.1.metrics
                .accuracy
                .unwrap_or(-1.0)
                .total_cmp(&a.1.metrics.accuracy.unwrap_or(-1.0))
                .then_with(|| a.0.cmp(b.0))
        });
        for (qid, qr) in &q_rows {
            let qm = &qr.metrics;
            table.row([
                (*qid).clone(),
                term::fmt_pct_opt(qm.accuracy),
                fmt_ci(qm),
                term::fmt_score_opt(qm.macro_f1),
                term::fmt_score_opt(qm.nll),
                term::fmt_score_opt(qm.ece),
            ]);
        }

        let mut rep = Report::status(verdict, headline).table(table);

        if let Some(by) = &self.slice_by
            && !self.slices.is_empty()
        {
            let by_label = match by {
                SliceBy::AutoPrefix => "Slice",
                SliceBy::Script => "Script",
                SliceBy::LengthBucket => "Length",
                SliceBy::Field(key) => key.as_str(),
            };
            let mut s_tbl = Table::new([
                Column::left(by_label),
                Column::right("Answers"),
                Column::right("Accuracy"),
                Column::right("Macro-F1"),
                Column::right("NLL"),
                Column::right("ECE"),
            ]);
            for s in &self.slices {
                s_tbl.row([
                    s.slice.clone(),
                    term::fmt_count(s.metrics.sample_count as u64),
                    term::fmt_pct_opt(s.metrics.accuracy),
                    term::fmt_score_opt(s.metrics.macro_f1),
                    term::fmt_score_opt(s.metrics.nll),
                    term::fmt_score_opt(s.metrics.ece),
                ]);
            }
            rep = rep.table(s_tbl);
            if let (Some(n @ 1..), Some(items)) = (self.slices_left_out, self.slice_items_left_out)
            {
                rep = rep.note(format!(
                    "Slices without a judged answer are left out: {n}, with {items} of {} items.",
                    self.items
                ));
            }
        }

        // Concise summary line matching design/cli/eval.txt.
        let mut summary = format!(
            "{} items, {} groups, {} unlabelled.",
            term::fmt_count(self.items as u64),
            term::fmt_count(self.clusters as u64),
            term::fmt_count(self.unlabelled as u64)
        );
        let mut extras = Vec::new();
        if let Some(brier) = m.brier_score {
            extras.push(format!("Brier {}", term::fmt_score(brier)));
        }
        if let Some(aurc) = m.aurc {
            extras.push(format!("AURC {}", term::fmt_score(aurc)));
        }
        if let Some(mae) = m.score_mae {
            extras.push(format!("Score MAE {}", term::fmt_score(mae)));
        }
        if !extras.is_empty() {
            summary.push(' ');
            summary.push_str(&extras.join(", "));
            summary.push('.');
        }
        rep = rep.note(summary);

        // Top mix-ups across questions.
        let mut mixups: Vec<(usize, String)> = Vec::new();
        for (qid, qr) in &self.questions {
            for p in &qr.confused_pairs {
                let text = if self.questions.len() > 1 {
                    format!("{qid} {} -> {} ({})", p.truth, p.predicted, p.count)
                } else {
                    format!("{} -> {} ({})", p.truth, p.predicted, p.count)
                };
                mixups.push((p.count, text));
            }
        }
        mixups.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        if !mixups.is_empty() {
            let top: Vec<String> = mixups.into_iter().take(4).map(|(_, s)| s).collect();
            rep = rep.note(format!("Top mix-ups: {}.", top.join(", ")));
        }

        if self.unanswered > 0 {
            rep = rep.note(format!(
                "The model left {} questions without an answer. The metrics leave them out.",
                self.unanswered
            ));
        }
        if let Some(rate) = self.act_escalate_rate {
            rep = rep.note(format!("Escalated answers: {}.", term::fmt_pct(rate)));
        }

        rep.render(ColorMode::for_stdout())
    }

    /// Renders the terminal table including any invalid-label warning (for callers
    /// that capture the whole report as one string, such as unit tests).
    pub fn to_table(&self) -> String {
        let mut out = self.to_table_stdout();
        if let Some(w) = self.label_warning() {
            out.push('\n');
            out.push_str(&term::warn(&w, ColorMode::for_stdout()));
            out.push('\n');
        }
        out
    }

    pub fn to_markdown(&self) -> String {
        self.sections().iter().map(Section::to_markdown).collect()
    }

    /// The report with every number and curve.
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// One line per metric of all answers, of each question, slice, and label. A metric that does
    /// not apply has an empty value.
    pub fn to_csv(&self) -> Result<String> {
        let mut csv = csv::Writer::from_writer(Vec::new());
        csv.write_record([
            "scope",
            "name",
            "label",
            "metric",
            "value",
            "ci95_low",
            "ci95_high",
        ])?;
        let mut line = |scope, name: &str, label: &str, metric, value: Option<f64>, ci| {
            let text = |v: Option<f64>| v.map(|v| v.to_string()).unwrap_or_default();
            let ci: Option<Interval> = ci;
            csv.write_record([
                scope,
                name,
                label,
                metric,
                &text(value),
                &text(ci.map(|c| c[0])),
                &text(ci.map(|c| c[1])),
            ])
        };
        let overall = ("overall", "all", &self.overall);
        let questions = self.questions.iter();
        let questions = questions.map(|(qid, q)| ("question", qid.as_str(), &q.metrics));
        let slices = self.slices.iter();
        let slices = slices.map(|s| ("slice", s.slice.as_str(), &s.metrics));
        for (scope, name, metrics) in [overall].into_iter().chain(questions).chain(slices) {
            for (metric, value, ci) in values(metrics) {
                line(scope, name, "", metric, value, ci)?;
            }
        }
        for (qid, question) in &self.questions {
            for l in &question.labels {
                for (metric, value) in [
                    ("support", Some(l.support as f64)),
                    ("predicted", Some(l.predicted as f64)),
                    ("correct", Some(l.correct as f64)),
                    ("precision", l.precision),
                    ("recall", l.recall),
                    ("f1", l.f1),
                ] {
                    line("label", qid, &l.label, metric, value, None)?;
                }
            }
        }
        for (metric, value) in [
            ("act_escalate_rate", self.act_escalate_rate),
            ("avg_latency_ms", self.avg_latency_ms),
            ("p50_ms", self.latency.as_ref().map(|l| l.p50_ms)),
            ("p95_ms", self.latency.as_ref().map(|l| l.p95_ms)),
            ("p99_ms", self.latency.as_ref().map(|l| l.p99_ms)),
        ] {
            line("overall", "all", "", metric, value, None)?;
        }
        Ok(String::from_utf8(csv.into_inner()?)?)
    }

    /// The gold labels that the schema does not have, in one sentence. The metrics leave out their
    /// answers. `None` when the schema has them all.
    pub fn label_warning(&self) -> Option<String> {
        let labels = self.invalid_labels.iter();
        let listed: Vec<String> = labels.map(InvalidLabel::to_string).collect();
        let more = match self.invalid_label_count > listed.len() {
            true => "The first are: ",
            false => "",
        };
        (!listed.is_empty()).then(|| {
            clean(&format!(
                "{} gold labels are not in the schema, and their answers are not judged. {more}{}.",
                self.invalid_label_count,
                listed.join("; ")
            ))
        })
    }

    pub(super) fn sections(&self) -> Vec<Section> {
        let questions = self.questions.iter();
        let questions = questions.map(|(qid, q)| (qid.as_str(), &q.metrics));
        let groups: Vec<_> = [("all", &self.overall)]
            .into_iter()
            .chain(questions)
            .collect();
        let slices: Vec<_> = self
            .slices
            .iter()
            .map(|s| (s.slice.as_str(), &s.metrics))
            .collect();

        let mut accuracy = accuracy_table(format!("Evaluation of {}", self.model), &groups);
        accuracy.notes = self.notes();
        let mut sections = vec![accuracy, probability_table("Probabilities".into(), &groups)];
        if let Some(by) = &self.slice_by {
            let by = match by {
                SliceBy::AutoPrefix => "id prefix".to_string(),
                SliceBy::Script => "script".to_string(),
                SliceBy::LengthBucket => "length".to_string(),
                SliceBy::Field(key) => key.clone(),
            };
            let mut accuracy = accuracy_table(format!("Slices by {by}"), &slices);
            if let (Some(n @ 1..), Some(items)) = (self.slices_left_out, self.slice_items_left_out)
            {
                accuracy.notes = vec![format!(
                    "Slices without a judged answer are left out: {n}, with {items} of {} items.",
                    self.items
                )];
            }
            sections.push(accuracy);
            sections.push(probability_table(format!("Probabilities by {by}"), &slices));
        }
        for (qid, question) in &self.questions {
            question_sections(qid, question, &mut sections);
        }
        sections.push(Section::new(
            RELIABILITY_TITLE,
            &[
                "Confidence",
                "Answers",
                "Mean confidence",
                "Accuracy",
                "Gap",
            ],
            self.reliability
                .iter()
                .filter(|bin| bin.count > 0)
                .map(|bin| {
                    vec![
                        format!("{:.1} to {:.1}", bin.low, bin.high),
                        bin.count.to_string(),
                        number(bin.mean_confidence),
                        number(bin.accuracy),
                        bin.gap.map_or("N/A".to_string(), |g| format!("{g:+.4}")),
                    ]
                })
                .collect(),
        ));
        sections.push(Section::new(
            COVERAGE_TITLE,
            &["Coverage", "Answers", "Lowest probability", "Accuracy"],
            self.risk_coverage
                .iter()
                .map(|level| {
                    vec![
                        format!("{:.0}%", level.coverage * 100.0),
                        level.count.to_string(),
                        number(Some(level.min_probability)),
                        number(Some(level.accuracy)),
                    ]
                })
                .collect(),
        ));
        sections.retain(|s| !s.rows.is_empty());
        sections
    }

    fn notes(&self) -> Vec<String> {
        let mut notes = vec![format!(
            "{} items, {} judged answers, {} without a gold label.",
            self.items, self.overall.sample_count, self.unlabelled
        )];
        if self.unanswered > 0 {
            notes.push(format!(
                "The model left {} questions without an answer. The metrics leave them out.",
                self.unanswered
            ));
        }
        notes.extend(self.label_warning());
        if self.bootstrap_samples > 0 && self.clusters > 1 {
            notes.push(format!(
                "Intervals are 95% intervals from {} resamples of {} groups of items.",
                self.bootstrap_samples, self.clusters
            ));
        }
        if let (Some(mean), Some(l)) = (self.avg_latency_ms, &self.latency) {
            notes.push(format!(
                "Latency per item: mean {mean:.2} ms, p50 {:.2}, p95 {:.2}, p99 {:.2}.",
                l.p50_ms, l.p95_ms, l.p99_ms
            ));
        }
        if let Some(rate) = self.act_escalate_rate {
            notes.push(format!("Escalated answers: {:.1}%.", rate * 100.0));
        }
        notes
    }
}

fn accuracy_table(title: String, groups: &[(&str, &Metrics)]) -> Section {
    let row = |(name, m): &(&str, &Metrics)| {
        vec![
            name.to_string(),
            m.sample_count.to_string(),
            estimate(m.accuracy, m.accuracy_ci95),
            m.accuracy_wilson95
                .map_or("N/A".to_string(), |[low, high]| {
                    format!("[{low:.4}, {high:.4}]")
                }),
            estimate(m.macro_f1, m.macro_f1_ci95),
            number(m.weighted_f1),
            number(m.micro_f1),
            number(m.exact_match),
            number(m.soft_accuracy),
            number(m.score_mae),
            number(m.abstain_rate),
            number(m.decided_accuracy),
            number(m.overall_selective_risk),
            number(m.unbound_rate),
        ]
    };
    let header = [
        "Answers to",
        "Judged",
        "Accuracy",
        "Wilson 95%",
        "Macro-F1",
        "Weighted F1",
        "Micro-F1",
        "Exact match",
        "Soft accuracy",
        "Score MAE",
        "Abstain rate",
        "Decided accuracy",
        "Overall selective risk",
        "Unbound rate",
    ];
    Section::new(title, &header, groups.iter().map(row).collect()).without_empty(&[
        "Micro-F1",
        "Exact match",
        "Score MAE",
        "Abstain rate",
        "Decided accuracy",
        "Overall selective risk",
        "Unbound rate",
    ])
}

fn probability_table(title: String, groups: &[(&str, &Metrics)]) -> Section {
    let row = |(name, m): &(&str, &Metrics)| {
        vec![
            name.to_string(),
            estimate(m.nll, m.nll_ci95),
            number(m.brier_score),
            number(m.ece),
            number(m.ace),
            number(m.mce),
            number(m.avg_confidence),
            number(m.aurc),
            number(m.excess_aurc),
            number(m.roc_auc),
            number(m.pr_auc),
        ]
    };
    let header = [
        "Answers to",
        "NLL",
        "Brier",
        "ECE",
        "ACE",
        "MCE",
        "Confidence",
        "AURC",
        "Excess AURC",
        "ROC-AUC",
        "PR-AUC",
    ];
    Section::new(title, &header, groups.iter().map(row).collect())
        .without_empty(&["ROC-AUC", "PR-AUC"])
}

/// The labels of a question with their confusion matrix, or its most frequent mistakes, and its
/// thresholds.
fn question_sections(qid: &str, question: &QuestionReport, sections: &mut Vec<Section>) {
    if question.metrics.sample_count == 0 {
        return;
    }
    let matrix = question
        .confusion
        .as_ref()
        .filter(|m| m.len() <= MAX_MATRIX_LABELS);
    let mut header = vec!["Gold label", "Answers", "Precision", "Recall", "F1"];
    let predicted: Vec<String> = question
        .labels
        .iter()
        .map(|l| format!("Predicted {}", l.label))
        .collect();
    if matrix.is_some() {
        header.extend(predicted.iter().map(String::as_str));
    }
    let mut labels: Vec<_> = question.labels.iter().enumerate().collect();
    let mut title = format!("Labels of {qid}");
    if labels.len() > MAX_MATRIX_LABELS {
        labels.retain(|(_, l)| l.support > 0);
        labels
            .sort_by(|(_, a), (_, b)| a.f1.partial_cmp(&b.f1).unwrap_or(std::cmp::Ordering::Equal));
        labels.truncate(MAX_LABEL_ROWS);
        title = format!("Labels of {qid} with the lowest F1");
    }
    let rows = labels.iter().map(|(i, l)| {
        let mut row = vec![
            l.label.clone(),
            l.support.to_string(),
            number(l.precision),
            number(l.recall),
            number(l.f1),
        ];
        row.extend(
            matrix
                .iter()
                .flat_map(|m| m[*i].iter().map(usize::to_string)),
        );
        row
    });
    let section = Section::new(title, &header, rows.collect());
    sections.push(section);

    if matrix.is_none() {
        sections.push(Section::new(
            format!("Most frequent mistakes of {qid}"),
            &["Gold label", "Predicted", "Answers"],
            question
                .confused_pairs
                .iter()
                .map(|p| vec![p.truth.clone(), p.predicted.clone(), p.count.to_string()])
                .collect(),
        ));
    }
    if let Some(t) = &question.thresholds {
        let row = |name: &str, point: &OperatingPoint| {
            vec![
                name.to_string(),
                number(Some(point.threshold)),
                number(point.precision),
                number(point.recall),
                number(point.f1),
                number(Some(point.cost)),
            ]
        };
        let mut rows = vec![row("used by the model", &t.at_half)];
        rows.extend(t.best_f1.as_ref().map(|p| row("best F1", p)));
        rows.push(row("lowest cost", &t.lowest_cost));
        let mut section = Section::new(
            thresholds_title(qid),
            &[
                "Threshold",
                "true from",
                "Precision",
                "Recall",
                "F1",
                "Mean cost",
            ],
            rows,
        );
        section.notes.push(format!(
            "A wrong true costs {}, and a missed true costs {}.",
            t.false_positive_cost, t.false_negative_cost
        ));
        sections.push(section);
    }
}
