//! Unified HTML page kit (`crate::ui::html`) and training report (`crate::ui::report_html`).
//!
//! Every rendered report page goes through `check`, which parses it strictly as XML against an
//! explicit tag and attribute allowlist, verifies CSP, bans external URLs and scripts, and checks
//! that every SVG chart keeps all coordinates and text labels inside its viewBox without overlap.

use lemmata::ui::html::*;
use lemmata::ui::progress::Event;
use lemmata::ui::report_html::*;

/// What a file name, model name, label, or user text may try, and what a reader has to see.
const HOSTILE: &str = "\"><script>alert(1)</script><img src=x onerror=alert(2)> \
    \" onmouseover=\"x javascript:alert(1) 'y' &lt; </title></style></svg> \
    | ``code` @someone [a](http://example.com) \x1b[31m\u{202e}\u{0}\u{fffe}\n# x";
const SHOWN: &str = "\"><script>alert(1)</script><img src=x onerror=alert(2)> \
    \" onmouseover=\"x javascript:alert(1) 'y' &lt; </title></style></svg> \
    | ``code` @someone [a](http://example.com)   \u{fffd} # x";

/// Strict allowlist of HTML5 + SVG tags permitted in zero-JS report pages (notice: NO `<script>`,
/// `<iframe>`, `<object>`, `<embed>`, `<link>`, `<img>`, `<form>`).
const TAGS: &str = "html head meta title style body header main footer h1 h2 h3 p div span \
    strong code pre bdi a section figure figcaption details summary ol ul li table thead tbody \
    tr th td wbr fieldset legend label input svg path polyline line circle rect text title";
/// Strict allowlist of HTML5 + SVG attributes (notice: NO `on*`, NO `src`, NO `srcdoc`, NO `action`).
const ATTRIBUTES: &str = "lang charset http-equiv content name class id dir tabindex role \
    aria-label aria-labelledby aria-hidden scope data-label data-kind href style type value \
    checked viewBox width height rx d points x1 y1 x2 y2 cx cy r x y font-size text-anchor";

#[derive(Debug)]
struct Element {
    tag: String,
    attributes: Vec<(String, String)>,
    /// Its own text, without that of the elements in it.
    text: String,
    parent: Option<usize>,
}

impl Element {
    fn get(&self, name: &str) -> &str {
        let found = self.attributes.iter().find(|(key, _)| key == name);
        found.map_or("", |(_, value)| value)
    }

    /// The numbers in an attribute, such as a path, polyline, or viewBox.
    fn numbers(&self, name: &str) -> Vec<f64> {
        let words = self.get(name).split(|c: char| " ,MLHV".contains(c));
        let words = words.filter(|w| !w.is_empty());
        let number = |w: &str| {
            w.parse()
                .unwrap_or_else(|_| panic!("{name} has {w} in {self:?}"))
        };
        words.map(number).collect()
    }
}

/// The text behind the 5 XML entities.
fn plain(s: &str) -> String {
    let mut parts = s.split('&');
    let mut out = parts.next().unwrap().to_string();
    for part in parts {
        let (name, rest) = part.split_once(';').expect("an entity after &");
        let names = ["amp", "lt", "gt", "quot", "#39"];
        let i = names.iter().position(|n| *n == name);
        out.push(['&', '<', '>', '"', '\''][i.expect(name)]);
        out += rest;
    }
    out
}

/// Every tag is closed in order, every attribute value is quoted and allowlisted, and nothing
/// active can slip into the document.
fn parse(html: &str) -> Vec<Element> {
    assert!(
        html.chars().all(|c| c == '\n' || !c.is_control()),
        "control char leaked into HTML"
    );
    let mut rest = html.strip_prefix("<!DOCTYPE html>\n").expect("a doctype");
    let (mut out, mut open): (Vec<Element>, Vec<usize>) = Default::default();
    while let Some((text, tag)) = rest.split_once('<') {
        match open.last() {
            Some(&i) => out[i].text += &plain(text),
            None => assert_eq!(text, ""),
        }
        let (tag, after) = tag.split_once('>').expect("the end of a tag");
        rest = after;
        if let Some(tag) = tag.strip_prefix('/') {
            assert_eq!(out[open.pop().expect(tag)].tag, tag);
            continue;
        }
        let (tag, empty) = tag
            .strip_suffix('/')
            .map_or((tag, false), |tag| (tag, true));
        let (tag, mut values) = tag.split_once(' ').unwrap_or((tag, ""));
        assert!(TAGS.split(' ').any(|t| t == tag), "disallowed tag <{tag}>");
        let mut attributes = Vec::new();
        while !values.is_empty() {
            let (name, value) = values.split_once("=\"").expect("a quoted value");
            let (value, after) = value.split_once('"').expect("the end of a value");
            let name = name.trim_start().to_string();
            assert!(
                ATTRIBUTES.split(' ').any(|a| a == name),
                "disallowed attribute {name} in <{tag}>"
            );
            assert!(
                attributes.iter().all(|(other, _)| *other != name),
                "duplicate attribute {name}"
            );
            let decoded = plain(value);
            // Extra safety invariants on href and inline style attributes:
            if name == "href" {
                assert!(
                    decoded.starts_with('#')
                        && decoded[1..]
                            .chars()
                            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'),
                    "unsafe href: {decoded}"
                );
            }
            if name == "style" {
                let share = decoded
                    .strip_prefix("--share:")
                    .unwrap_or_else(|| panic!("disallowed inline style: {decoded}"));
                let v: f64 = share
                    .parse()
                    .unwrap_or_else(|_| panic!("non-numeric --share: {share}"));
                assert!((0.0..=1.0).contains(&v), "out-of-range --share: {v}");
            }
            attributes.push((name, decoded));
            values = after;
        }
        out.push(Element {
            tag: tag.to_string(),
            attributes,
            text: String::new(),
            parent: open.last().copied(),
        });
        if !empty {
            open.push(out.len() - 1);
        }
    }
    assert_eq!((rest, open.len()), ("\n", 0));
    out
}

/// Narrow estimate of text width so clear overlaps and viewBox overflows fail immediately.
fn width(s: &str) -> f64 {
    let width = |c: char| match c {
        '\u{1100}'.. => 12.0,
        'A'..='Z' => 7.5,
        _ => 5.5,
    };
    s.chars().map(width).sum()
}

/// Parses and validates a complete zero-JS HTML report page: strict XML allowlist, strict CSP,
/// zero `<script>`, zero external CSS/URL fetches, and SVG geometry/text bounds checks.
fn check(html: &str) -> Vec<Element> {
    assert!(!html.contains("<script"), "unexpected <script>");
    let page = parse(html);
    let style = page.iter().find(|e| e.tag == "style").unwrap();
    for forbidden in [
        "url(",
        "@import",
        "@font-face",
        "box-shadow",
        "linear-gradient",
        "radial-gradient",
    ] {
        assert!(
            !style.text.contains(forbidden),
            "forbidden CSS token {forbidden}"
        );
    }
    let policy = |e: &Element| e.get("content") == CSP_STATIC;
    assert!(page.iter().any(policy), "missing exact CSP_STATIC meta");

    for (i, svg) in page.iter().enumerate().filter(|(_, e)| e.tag == "svg") {
        let decorative = svg.get("aria-hidden") == "true"
            || page
                .get(svg.parent.unwrap_or(usize::MAX))
                .is_some_and(|p| p.get("aria-hidden") == "true")
            || svg.get("viewBox") == "0 0 22 12";
        if !decorative {
            assert_eq!(svg.get("role"), "img", "{svg:?}");
            assert!(
                svg.get("aria-label").len() >= 25,
                "short aria-label: {svg:?}"
            );
        }
        let size = svg.numbers("viewBox");
        assert_eq!(size.len(), 4, "bad viewBox: {svg:?}");
        let inside = |v: f64, end: f64| (-0.1..=end + 0.1).contains(&v);
        let mut texts: Vec<[f64; 4]> = Vec::new();
        for e in page.iter().filter(|e| e.parent == Some(i)) {
            for name in ["x", "x1", "x2", "cx", "width"] {
                assert!(e.numbers(name).iter().all(|x| inside(*x, size[2])), "{e:?}");
            }
            for name in ["y", "y1", "y2", "cy", "height"] {
                assert!(e.numbers(name).iter().all(|y| inside(*y, size[3])), "{e:?}");
            }
            let longest = size[2].max(size[3]);
            assert!(e.numbers("d").iter().all(|v| inside(*v, longest)), "{e:?}");
            assert!(
                e.numbers("points").iter().all(|v| inside(*v, longest)),
                "{e:?}"
            );
            if e.tag != "text" {
                continue;
            }
            let (x, y, w) = (e.numbers("x")[0], e.numbers("y")[0], width(&e.text));
            let class = |c: &str| e.get("class").split(' ').any(|other| other == c);
            let anchor = e.get("text-anchor");
            let left = if class("e") || anchor == "end" {
                x - w
            } else if class("m") || anchor == "middle" {
                x - w / 2.0
            } else {
                x
            };
            assert!(
                inside(left, size[2]) && inside(left + w, size[2]),
                "cut: {e:?} (left={left}, right={}, width={})",
                left + w,
                size[2]
            );
            let covers = |other: &[f64; 4]| {
                left < other[2] && other[0] < left + w && y - 9.0 < other[3] && other[1] < y
            };
            assert!(!texts.iter().any(covers), "covers another text: {e:?}");
            texts.push([left, y - 9.0, left + w, y]);
        }
    }
    page
}

/// A report with every part and `n` of everything. All of its text is `name`, and number `i` in a
/// list is `value(i)`.
fn report(name: &str, n: usize, value: impl Fn(usize) -> f64) -> Report {
    let text = || name.to_string();
    let event = |kind: &str| Event::parse(&format!(r#"{{"event":"{kind}"}}"#)).unwrap();
    let mut events = Vec::new();
    for i in 0..n {
        let (step, v) = (Some(10 * i as u64), Some(value(i)));
        events.push(Event {
            step,
            train_loss: v,
            ..event("step")
        });
        events.push(Event {
            step,
            val_loss: v,
            val_true_nll: v,
            val_acc: v,
            val_macro_f1: v,
            is_best: Some(i == 1),
            ..event("eval")
        });
    }
    let metric = |i| Metric {
        name: text(),
        unit: [Unit::Number, Unit::Share, Unit::Count][i % 3],
        value: value(i),
        before: Some(value(0)),
        lower_is_better: false,
    };
    Report {
        title: text(),
        metrics: (0..n).map(metric).collect(),
        events,
        facts: vec![(text(), text())],
    }
}

/// The visible section, figure, and folded-details titles on a page.
fn titles(page: &[Element]) -> String {
    let mut out = Vec::new();
    for (i, e) in page.iter().enumerate() {
        if e.tag == "h2" && e.get("class") != "sr-only" {
            out.push(e.text.as_str());
        } else if e.tag == "figcaption" {
            if let Some(strong) = page
                .iter()
                .find(|c| c.parent == Some(i) && c.tag == "strong")
            {
                out.push(strong.text.as_str());
            } else {
                out.push(e.text.as_str());
            }
        } else if e.tag == "summary" && e.text != "The numbers" {
            out.push(e.text.as_str());
        }
    }
    out.join("|")
}

#[test]
fn every_chart_names_its_axes_and_lines() {
    let charts = [
        "Loss during training|Training step|Loss|Training|Validation|Validation NLL|best, step 10",
        "Validation quality during training|Training step|Accuracy and macro-F1|Accuracy|Macro-F1|\
         best, step 10",
    ];
    let page = check(&report("a", 4, |i| 0.2 + 0.2 * i as f64).to_html());
    let figcaptions: Vec<_> = page
        .iter()
        .enumerate()
        .filter(|(_, e)| e.tag == "figcaption")
        .map(|(i, _)| {
            page.iter()
                .find(|c| c.parent == Some(i) && c.tag == "strong")
                .unwrap()
        })
        .collect();
    let pictures: Vec<_> = page
        .iter()
        .enumerate()
        .filter(|(_, e)| e.tag == "svg")
        .collect();
    assert_eq!(figcaptions.len(), charts.len());
    assert_eq!(pictures.len(), charts.len());
    for ((title, (svg, _)), chart) in figcaptions.iter().zip(pictures).zip(charts) {
        let (expected, names) = chart.split_once('|').unwrap();
        assert_eq!(title.text, expected);
        for name in names.split('|') {
            let named = |e: &Element| e.parent == Some(svg) && e.text == name;
            assert!(page.iter().any(named), "{expected} without {name}");
        }
    }
}

#[test]
fn hostile_text_stays_text() {
    let report = report(HOSTILE, 3, |i| 0.2 + 0.2 * i as f64);
    let page = check(&report.to_html());
    for tag in ["title", "h1", "td"] {
        assert!(
            page.iter().any(|e| e.tag == tag && e.text == SHOWN),
            "<{tag}> did not preserve escaped hostile text"
        );
    }

    for line in report.to_markdown().lines() {
        let (mut rest, mut left) = (line, String::new());
        while let Some(start) = rest.find('`') {
            left += &rest[..start];
            let run = rest[start..].chars().take_while(|c| *c == '`').count();
            let (mut end, mut last) = (start + run, 0);
            while last != run {
                end += last;
                end += rest[end..].find('`').expect("the end of a code span");
                last = rest[end..].chars().take_while(|c| *c == '`').count();
            }
            rest = &rest[end + run..];
        }
        left += rest;
        assert!(!left.contains(['<', '@', '[', '\\']), "{line}");
        let pipes = line.replace("\\|", "").matches('|').count();
        assert!(
            !line.starts_with('|') || pipes == left.matches('|').count(),
            "{line}"
        );
    }
}

#[test]
fn every_html_kit_component_handles_hostile_text_and_non_finite_floats() {
    let bad_vals = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0, 0.794, 1.5];

    // 1. Track table (both Percent and Unit scales, Ring and Tick baselines)
    let legend = track_legend(&[
        TrackLegendItem::new(LegendKind::BaseRing, HOSTILE),
        TrackLegendItem::new(LegendKind::BaseTick, "majority"),
        TrackLegendItem::new(LegendKind::NewDotInterval, "model 95 % CI"),
        TrackLegendItem::new(LegendKind::TrainLine, "train"),
        TrackLegendItem::new(LegendKind::ValLine, "val"),
        TrackLegendItem::new(LegendKind::BestStep, "best"),
        TrackLegendItem::new(LegendKind::BoundLine, "lower bound"),
        TrackLegendItem::new(LegendKind::RefLine, "promise"),
    ]);
    let pct_rows = vec![
        TrackRow {
            label: HOSTILE.to_string(),
            value: Some(0.794),
            interval: Some([0.722, 0.858]),
            base: Some(0.450),
            is_summary: true,
            selected: true,
            value_text: fmt_pct(0.794),
            extra_cells: vec![
                TrackCell::num(fmt_pct(0.450), "base-cell").with_data_label("Base"),
                TrackCell::num(fmt_pts_delta(0.344), "delta-cell"),
                TrackCell::num(fmt_pct_interval(0.722, 0.858), "ci-cell"),
            ],
            aria_label: format!("Hostile track row {HOSTILE} with 79.4 percent accuracy."),
        },
        TrackRow {
            label: "nan_row_with_very_long_identifier_that_should_wrap_cleanly".to_string(),
            value: Some(f64::NAN),
            interval: Some([f64::NEG_INFINITY, f64::INFINITY]),
            base: Some(f64::NAN),
            is_summary: false,
            selected: false,
            value_text: fmt_pct(f64::NAN),
            extra_cells: vec![
                TrackCell::num(fmt_pct(f64::INFINITY), "base-cell"),
                TrackCell::num(fmt_pts_delta(f64::NAN), "delta-cell"),
                TrackCell::num(fmt_pct_interval(f64::NAN, 1.0), "ci-cell"),
            ],
            aria_label: "Non-finite track row safely omits marks without invalid SVG.".to_string(),
        },
    ];
    let pct_track = track_table(
        HOSTILE,
        TrackScale::Percent,
        TrackBaseStyle::Ring,
        Some("New"),
        &[("Base", true), ("Change", true), ("95 % interval", true)],
        &pct_rows,
    );
    let unit_track = track_table(
        "Label",
        TrackScale::Unit,
        TrackBaseStyle::Tick,
        Some("F1"),
        &[("Support", true)],
        &[TrackRow {
            label: "card_payment_wrong_exchange_rate".to_string(),
            value: Some(0.775),
            interval: None,
            base: Some(0.35),
            is_summary: false,
            selected: true,
            value_text: fmt_score(0.775),
            extra_cells: vec![TrackCell::num("40 items", "support-cell")],
            aria_label: "card_payment_wrong_exchange_rate: F1 0.775 across 40 items.".to_string(),
        }],
    );
    assert!(
        unit_track.contains("0.0") && unit_track.contains("0.25") && unit_track.contains("1.0")
    );

    // 2. Metric strip (glossary + hostile custom item)
    let strip = metric_strip(&[
        MetricItem::new("Macro-F1", fmt_score(0.790)).with_sub_note("from 0.423"),
        MetricItem::new("ECE", fmt_score(0.039)),
        MetricItem::new("NLL", fmt_score(0.456)),
        MetricItem::new("Brier", fmt_score(0.246)),
        MetricItem::new(HOSTILE, fmt_score(f64::NAN)).with_description(HOSTILE),
    ]);
    assert!(strip.contains("Equal-weight precision-recall score across labels. 1 is perfect."));

    // 3. Confusion matrix + high-cardinality top mix-up pairs (hostile labels -> safe `#err-...`)
    let matrix = confusion_matrix(&ConfusionMatrix {
        title: HOSTILE.to_string(),
        labels: vec![HOSTILE.to_string(), "javascript:alert(1)".to_string()],
        counts: vec![vec![14, 3], vec![2, 12]],
        link_question: Some(HOSTILE.to_string()),
    });
    let pairs = top_mixup_pairs(
        &[MixupPair {
            truth: HOSTILE.to_string(),
            predicted: "javascript:alert(1)".to_string(),
            count: 9,
            share_of_truth: 0.225,
            href_id: Some(anchor_id("err", &[HOSTILE, "pred"])),
        }],
        HOSTILE,
    );

    // 4. SVG charts: line_chart (hostile + NaN viewBox), scatter/Pareto (finite hostile + y_title),
    // reliability (NaN low/high with finite conf/acc), selective accuracy (hostile + NaN promise/y_min),
    // proportion bars, histogram (hostile + small lx + NaN/Inf/1e300 max_x).
    let line_hostile = line_chart(&LineChart {
        x_title: HOSTILE.to_string(),
        y_title: HOSTILE.to_string(),
        x_unit: ChartUnit::Count,
        y_unit: ChartUnit::Number,
        series: vec![
            LineSeries {
                name: HOSTILE.to_string(),
                points: vec![(0.0, 1.5), (10.0, 0.8), (20.0, 0.4)],
                highlight: false,
                dashed: false,
                show_dots: false,
            },
            LineSeries {
                name: "very_long_candidate_run_name_lora_r16_lr3e4_alpha32_seed42".to_string(),
                points: vec![(0.0, 1.6), (10.0, 0.5), (20.0, 0.3)],
                highlight: true,
                dashed: false,
                show_dots: false,
            },
        ],
        v_marker: Some((10.0, HOSTILE.to_string())),
        h_marker: Some((0.5, HOSTILE.to_string())),
        tooltips: vec![(0.0, HOSTILE.to_string()), (10.0, HOSTILE.to_string())],
        width: 460.0,
        height: 222.0,
        aria_label: format!("Hostile line chart {HOSTILE}."),
        ..LineChart::default()
    })
    .unwrap();
    let line_nan_dims = line_chart(&LineChart {
        x_title: "Step".to_string(),
        y_title: "Loss".to_string(),
        series: vec![LineSeries {
            name: "Chance".to_string(),
            points: vec![(0.0, 0.0), (10.0, 1.0)],
            highlight: false,
            dashed: true,
            show_dots: false,
        }],
        width: f64::NAN,
        height: f64::INFINITY,
        aria_label: "Line chart with non-finite width and height falls back to default viewBox."
            .to_string(),
        ..LineChart::default()
    })
    .unwrap();
    // Dashed reference line with show_dots=false emits no circles and uses a matching dashed line swatch.
    assert_eq!(line_nan_dims.matches("<circle ").count(), 0);
    assert!(line_nan_dims.contains("class=\"ref-line\"><title>Chance</title></line>"));
    assert!(line_nan_dims.contains("viewBox=\"0 0 460 222\""));

    let scatter = scatter_chart(&ScatterChart {
        x_title: HOSTILE.to_string(),
        y_title: HOSTILE.to_string(),
        x_unit: ChartUnit::Number,
        y_unit: ChartUnit::Percent,
        x_suffix: HOSTILE.to_string(),
        y_bounds: Some((0.0, 1.0)),
        points: vec![
            ScatterPoint {
                label: HOSTILE.to_string(),
                x: 29.3,
                y: 0.407,
                style: PointStyle::BaseRing,
            },
            ScatterPoint {
                label: "roberta-ft".to_string(),
                x: 5.3,
                y: 0.693,
                style: PointStyle::BaseDot,
            },
            ScatterPoint {
                label: "best_run".to_string(),
                x: 30.0,
                y: 0.813,
                style: PointStyle::New,
            },
            ScatterPoint {
                label: "dropped_nan".to_string(),
                x: f64::NAN,
                y: f64::INFINITY,
                style: PointStyle::BaseDot,
            },
        ],
        pareto_frontier: vec![(5.3, 0.693), (30.0, 0.813), (f64::NAN, 0.5)],
        aria_label: format!("Pareto frontier {HOSTILE} across candidate runs."),
    })
    .unwrap();
    let scatter_wide_y = scatter_chart(&ScatterChart {
        x_title: "Latency".to_string(),
        y_title: "Throughput (tok/s)".to_string(),
        x_unit: ChartUnit::Number,
        y_unit: ChartUnit::Number,
        x_suffix: "ms".to_string(),
        y_bounds: None,
        points: vec![
            ScatterPoint {
                label: "small".to_string(),
                x: 10.0,
                y: 1e9,
                style: PointStyle::BaseDot,
            },
            ScatterPoint {
                label: "big".to_string(),
                x: 25.0,
                y: 2.5e9,
                style: PointStyle::New,
            },
        ],
        pareto_frontier: vec![],
        aria_label: "Wide Y-axis scatter chart verifies dynamic left margin and y_title."
            .to_string(),
    })
    .unwrap();
    assert!(scatter_wide_y.contains("Throughput (tok/s)"));

    let rel = reliability_chart(&[
        ReliabilityBinPoint {
            low: 0.0,
            high: 0.5,
            count: 5,
            mean_confidence: Some(0.35),
            accuracy: Some(0.40),
        },
        ReliabilityBinPoint {
            low: f64::NAN,
            high: f64::INFINITY,
            count: 20,
            mean_confidence: Some(0.75),
            accuracy: Some(0.80),
        },
        ReliabilityBinPoint {
            low: 0.5,
            high: 1.0,
            count: 75,
            mean_confidence: Some(0.95),
            accuracy: Some(0.93),
        },
        ReliabilityBinPoint {
            low: 0.9,
            high: 1.0,
            count: 2,
            mean_confidence: Some(f64::NAN),
            accuracy: Some(f64::INFINITY),
        },
    ]);

    let sel = selective_accuracy_chart(
        &[
            CoveragePoint {
                coverage: 0.5,
                accuracy: 0.96,
                lower_bound: Some(0.84),
                min_probability: Some(0.90),
                count: 24,
                chosen: false,
            },
            CoveragePoint {
                coverage: 1.0,
                accuracy: 0.98,
                lower_bound: Some(0.85),
                min_probability: Some(0.50),
                count: 47,
                chosen: true,
            },
            CoveragePoint {
                coverage: f64::NAN,
                accuracy: f64::INFINITY,
                lower_bound: None,
                min_probability: None,
                count: 0,
                chosen: false,
            },
        ],
        Some(0.80),
        0.50,
        "Accuracy of kept items against share answered alone with 80 percent promise line.",
    );
    let sel_hostile = selective_accuracy_chart(
        &[CoveragePoint {
            coverage: 0.8,
            accuracy: 0.9,
            lower_bound: Some(f64::NAN),
            min_probability: Some(f64::INFINITY),
            count: 10,
            chosen: false,
        }],
        Some(f64::NAN),
        f64::INFINITY,
        &format!("Hostile selective chart {HOSTILE}."),
    );

    let props = proportion_bars(&[
        ProportionRow {
            label: HOSTILE.to_string(),
            share: 0.523,
            value_text: "18.4 s (52 %)".to_string(),
            highlight: true,
            aria_label: "Forward and backward pass: 18.4 seconds, 52 percent of wall time."
                .to_string(),
        },
        ProportionRow {
            label: "non-finite".to_string(),
            share: f64::NAN,
            value_text: DASH.to_string(),
            highlight: false,
            aria_label: "Non-finite share safely clamped to zero width bar.".to_string(),
        },
    ]);

    let hist = histogram_chart(
        &[
            HistogramBin {
                low: 45.0,
                high: 60.0,
                count: 100,
            },
            HistogramBin {
                low: 60.0,
                high: 78.0,
                count: 215,
            },
            HistogramBin {
                low: f64::NAN,
                high: 90.0,
                count: 5,
            },
        ],
        1024.0,
        Some((5.0, HOSTILE)),
        HOSTILE,
        Some((HOSTILE, HOSTILE)),
        &format!("Hostile histogram {HOSTILE} with small limit_x."),
    );
    let hist_extreme = format!(
        "{}{}{}",
        histogram_chart(
            &[HistogramBin {
                low: 1e299,
                high: 5e299,
                count: 10,
            }],
            1e300,
            Some((f64::NAN, "ignored")),
            "tokens",
            Some(("huge range", "no u64 saturation")),
            "Histogram with 1e300 domain avoids u64 saturation on axis ticks.",
        ),
        histogram_chart(
            &[],
            f64::NAN,
            Some((f64::INFINITY, "ignored")),
            "tokens",
            None,
            "Histogram with non-finite max_x safely falls back to unit domain.",
        ),
        histogram_chart(
            &[],
            f64::INFINITY,
            None,
            "tokens",
            None,
            "Histogram with Inf max_x safely falls back to unit domain.",
        ),
    );
    assert!(!hist_extreme.contains("18,446,744,073,709,551,615"));

    // 5. Filterable example list, disclosure banners, tables, kv, multiline, bdi, csp_meta
    let filter = filter_bar(
        HOSTILE,
        HOSTILE,
        &[
            FilterOption {
                value: HOSTILE.to_string(),
                label: HOSTILE.to_string(),
                checked: true,
            },
            FilterOption {
                value: "fixed".to_string(),
                label: "Fixed (1)".to_string(),
                checked: false,
            },
        ],
    );
    let examples = example_list(&[
        ExampleRow {
            id: Some(anchor_id("err", &[HOSTILE, "truth", "pred"])),
            question: HOSTILE.to_string(),
            badge: Some(("broken".to_string(), Some(Tone::Bad))),
            data_kind: Some("broken".to_string()),
            text: HOSTILE.to_string(),
            meta_segments: vec![
                ("right: ".to_string(), Some(HOSTILE.to_string())),
                ("item ".to_string(), Some("T0114".to_string())),
            ],
        },
        ExampleRow {
            id: None,
            question: "department".to_string(),
            badge: Some(("fixed".to_string(), Some(Tone::Good))),
            data_kind: Some("fixed".to_string()),
            text: "تم خصم الفاتورة مرتين هذا الشهر".to_string(),
            meta_segments: vec![("right: ".to_string(), Some("billing".to_string()))],
        },
    ]);
    let banners = format!(
        "{}{}{}<pre class=\"code-block\"><code>{}</code></pre>",
        examples_omitted_note("wrong answers", Some(HOSTILE)),
        examples_included_note(HOSTILE, 500, 1420, "wrong answers"),
        user_text_p("note", HOSTILE),
        multiline(&format!("line 1\n{HOSTILE}\nline 3"))
    );
    let tbl = data_table(
        HOSTILE,
        &[TableCol::text(HOSTILE), TableCol::num("p")],
        &[
            TableRow::new(vec![HOSTILE.to_string(), fmt_p_value(0.0002)])
                .summary()
                .with_description(HOSTILE)
                .with_cell_classes(vec!["", "num"]),
        ],
        true,
    );
    let kv = kv_table(&[(HOSTILE.to_string(), HOSTILE.to_string(), true)]);
    let hostile_csp_tag = csp_meta(HOSTILE);
    assert!(
        !hostile_csp_tag.contains("<script")
            && !hostile_csp_tag.contains("onmouseover=\"x")
            && hostile_csp_tag.starts_with("<meta http-equiv=\"Content-Security-Policy\"")
    );

    // Assemble everything inside a single Page and run strict XML + attribute + SVG validation
    let html = Page::new(HOSTILE, HOSTILE, HOSTILE, HOSTILE)
        .verdict(Tone::Good, HOSTILE)
        .hint(HOSTILE)
        .lead_note(HOSTILE)
        .compact(true)
        .section_sr_heading(
            HOSTILE,
            HOSTILE,
            format!("{legend}{pct_track}{unit_track}{strip}"),
        )
        .section(HOSTILE, HOSTILE, format!("{matrix}{pairs}"))
        .section(
            "charts",
            "Charts",
            format!(
                "{}{}{}{}{}{}{}{}{}{}",
                figure(&line_hostile, "Line hostile.", HOSTILE),
                figure(&line_nan_dims, "Line fallback.", "Non-finite dims."),
                figure(&scatter, "Pareto.", HOSTILE),
                figure(&scatter_wide_y, "Wide Y.", "Dynamic margin."),
                figure(&rel, "Reliability.", "Calibrated."),
                figure(&sel, "Deferral.", "80 % promise."),
                figure(&sel_hostile, "Deferral hostile.", "Non-finite promise."),
                props,
                figure(&hist, "Lengths.", "0 truncated."),
                hist_extreme
            ),
        )
        .raw_section(format!(
            "<section class=\"changes\"><div class=\"section-head\"><h2>Changes</h2>{filter}</div>\
             {banners}{examples}</section>\n"
        ))
        .section("table", "Table", tbl)
        .details(
            HOSTILE,
            format!("{kv}<p>{} {}</p>\n", bdi(HOSTILE), bdi_ltr(HOSTILE)),
        )
        .next_cmd(HOSTILE)
        .render();

    let parsed = check(&html);
    assert!(
        parsed
            .iter()
            .any(|e| e.tag == "p" && e.get("dir") == "auto")
    );
    assert!(
        parsed
            .iter()
            .any(|e| e.tag == "bdi" && e.get("dir") == "ltr")
    );
    assert!(!html.contains("NaN"), "NaN leaked into rendered HTML");
    assert!(
        !html.contains("javascript:alert(1)\""),
        "unquoted javascript href"
    );

    // Verify all formatters handle every edge value without panicking or emitting NaN/inf
    for v in bad_vals {
        for formatted in [
            fmt_pct(v),
            fmt_pct_opt(Some(v)),
            fmt_pct_interval(v, v),
            fmt_pts_delta(v),
            fmt_pts_interval(v, v),
            fmt_score(v),
            fmt_score_opt(Some(v)),
            fmt_score_delta(v),
            fmt_score_interval(v, v),
            fmt_p_value(v),
            fmt_ms(v),
            fmt_secs(v),
            fmt_cost_usd(v),
            fmt_cost_per_1k(v),
            fmt_ratio_of_100(v),
        ] {
            assert!(!formatted.contains("NaN"), "{formatted} for {v}");
            assert!(!formatted.contains("inf"), "{formatted} for {v}");
        }
    }
}

#[test]
fn number_formatters_and_csp_script_hash_match_spec() {
    assert_eq!(fmt_pct(0.794), "79.4 %");
    assert_eq!(fmt_pct(-0.0), "0.0 %");
    assert_eq!(fmt_pct_interval(0.722, 0.858), "72.2 to 85.8 %");
    assert_eq!(fmt_pts_delta(0.344), "+34.4 pts");
    assert_eq!(fmt_pts_delta(-0.012), "-1.2 pts");
    assert_eq!(fmt_pts_interval(0.247, 0.459), "+24.7 to +45.9 pts");
    assert_eq!(fmt_score(0.790), "0.790");
    assert_eq!(fmt_score_delta(-0.550), "-0.550");
    assert_eq!(fmt_score_delta(0.428), "+0.428");
    assert_eq!(fmt_p_value(0.0002), "< 0.001");
    assert_eq!(fmt_p_value(0.184), "0.184");
    assert_eq!(fmt_ms(28.14), "28.1 ms");
    assert_eq!(fmt_secs(35.2), "35.2 s");
    assert_eq!(fmt_secs(751.2), "12:31");
    assert_eq!(fmt_cost_usd(0.006), "$0.006");
    assert_eq!(fmt_cost_usd(0.01), "$0.01");
    assert_eq!(fmt_cost_usd(0.168), "$0.17");
    assert_eq!(fmt_cost_per_1k(0.0078), "0.78 ¢");
    assert_eq!(fmt_cost_per_1k(0.64), "$0.64");
    assert_eq!(fmt_count(1024), "1,024");
    assert_eq!(fmt_count(11095), "11,095");
    assert_eq!(fmt_bytes(614 * 1024 * 1024), "614 MB");
    assert_eq!(fmt_bytes(1_610_612_736), "1.5 GB");
    assert_eq!(fmt_ratio_of_100(0.794), "79 of 100");

    // Constant-script SHA-256 CSP variant for `lemmata serve`
    const SCRIPT: &str = "console.log('ok');";
    let digest = script_sha256(SCRIPT);
    assert_eq!(digest.len(), 44);
    assert!(digest.ends_with('='));
    let csp = csp_for_script(SCRIPT);
    assert!(csp.contains(&format!("script-src 'sha256-{digest}'")));
    assert!(csp.contains("connect-src 'self'"));
    assert!(!csp.contains("unsafe-inline'; script-src 'unsafe-inline'"));
    let serve_html = Page::new("Serve", "model", "serve", "Answer.")
        .constant_script(SCRIPT)
        .render();
    assert!(serve_html.contains(&format!("script-src 'sha256-{digest}'")));
    assert!(serve_html.contains(&format!("<script>{SCRIPT}</script>")));

    // Long identifier wrapping inserts <wbr/> after _ without 1-char orphans
    let wrapped = ident("card_payment_wrong_exchange_rate");
    assert_eq!(
        wrapped,
        "card_<wbr/>payment_<wbr/>wrong_<wbr/>exchange_<wbr/>rate"
    );
    let long_model = ident("organization-with-a-very-long-namespace/multilingual-v2");
    assert!(long_model.contains("/<wbr/>"));
}

#[test]
fn odd_numbers_and_sizes_give_a_readable_page() {
    let numbers = "NaN inf -inf 0 0.5 -0.3 1e300 1e12 1e-300".split(' ');
    let numbers: Vec<f64> = numbers.map(|v| v.parse().unwrap()).collect();
    for n in [0, 1, 2, 40, 100] {
        for &v in &numbers {
            let page = check(&report("a", n, |_| v).to_html());
            let drawn = n > 0 && v.is_finite() && v.abs() < 1e100;
            for name in "Training|Validation|Validation NLL|Accuracy|Macro-F1".split('|') {
                let named = page.iter().any(|e| e.tag == "text" && e.text == name);
                assert_eq!(named, drawn, "{name} with {n} times {v}");
            }
        }
        check(&report("a", n, |i| if i % 7 < 2 { f64::NAN } else { i as f64 }).to_html());
        check(&report("a", n, |i| 0.3 + 1e-9 * i as f64).to_html());
        check(&report("a", n, |i| 1e-60 * i as f64).to_html());
        check(&report("a", n, |i| if i == 1 { 1e9 } else { 1e-6 }).to_html());
    }
    let mut large = report("a", 1, |_| 0.5);
    for event in &mut large.events {
        event.step = Some(u64::MAX);
    }
    check(&large.to_html());
}

#[test]
fn a_report_shows_only_what_it_has() {
    let all = report("a", 3, |i| 0.2 + 0.2 * i as f64);
    type Part = (fn(&mut Report, Report), &'static str);
    let parts: [Part; 4] = [
        (|_, _| {}, ""),
        (|r, all| r.metrics = all.metrics, "On the validation data"),
        (
            |r, all| r.events = all.events[..1].to_vec(),
            "Loss during training",
        ),
        (|r, all| r.facts = all.facts, "About this run"),
    ];
    for (set, expected) in parts {
        let mut report = Report::default();
        set(&mut report, all.clone());
        assert_eq!(titles(&check(&report.to_html())), expected);
        let tables = report.to_markdown().matches("\n## ").count();
        assert_eq!(tables, usize::from(!expected.is_empty()));
    }
}

#[test]
fn a_training_leaves_its_report_beside_its_artifacts_atomically() {
    let dir = std::env::temp_dir().join(format!("lemmata_report_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let artifacts = dir.join("artifacts");
    std::fs::create_dir_all(&artifacts).unwrap();
    assert!(write_training_report(&artifacts, None).is_err());
    let manifest = r#"{
        "manifest_version": "1", "run_id": "ft_1", "status": "completed",
        "created_by_lemmata_version": "0.2.0",
        "base_model": {"repo_id": "org/model", "hf_revision": null, "max_len": 512},
        "schema": {"schema_sha256": "5c"},
        "dataset_provenance": {
            "train": {"rows": 4212, "file_sha256": "9c"}, "val": {"rows": 500, "file_sha256": "a7"}},
        "method": {"mode": "dora", "r": 16},
        "hyperparameters": {"epochs": 3, "class_weights": null, "run": "http://a.b", "tag": "_x_"},
        "results": {
            "best_step": 20, "last_step": 30, "diverged": null,
            "val_pre_train": {"nll": 0.5, "accuracy": 0.842, "ece": 0.04},
            "val_best_raw": {"nll": 0.25, "accuracy": 0.884, "ece": 0.05, "macro_f1": 0.861}},
        "environment": {"gpu_name": "A GPU", "wall_time_secs": 751.2}
    }"#;
    std::fs::write(artifacts.join("training_manifest.json"), manifest).unwrap();
    let events = r#"{"event":"step","step":10,"train_loss":0.9}
{"event":"step","step":20,"train_loss":0.5}
{"event":"step","step":20,"train_loss":0.25}
"#;
    std::fs::write(artifacts.join("events.jsonl"), events).unwrap();

    let html = write_training_report(&artifacts, Some(0.168)).unwrap();
    assert_eq!(html, dir.join("training_report.html"));
    // Atomic rename leaves zero `.tmp` files beside outputs.
    for entry in std::fs::read_dir(&dir).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().to_string();
        assert!(!name.ends_with(".tmp"), "stray temp file {name}");
    }
    let page = check(&std::fs::read_to_string(&html).unwrap());
    assert_eq!(
        titles(&page),
        "Loss during training|Validation summary (step 0 to best step 20)|Settings and fingerprints"
    );
    let markdown = std::fs::read_to_string(dir.join("training_report.md")).unwrap();
    let expected = "\
# Training report: ft_1

## On the validation data

Training chose its best step on this data, so these numbers flatter the model. Data that it has \
never seen is the real check.

| Metric | Trained | Before training | Change |
| --- | ---: | ---: | ---: |
| Accuracy | 88.4% | 84.2% | +4.2 pts, better |
| Macro-F1 | 86.1% | – | – |
| Loss | 0.250 | 0.500 | -0.250, better |
| ECE | 0.050 | 0.040 | +0.010, worse |

## Loss during training

| Step | Training |
| ---: | ---: |
| 10 | 0.900 |
| 20 | 0.250 |

## About this run

| Fact | Value |
| --- | --- |
| Base model | org/model |
| Method | dora, rank 16 |
| Longest input | 512 tokens |
| Training data | 4,212 rows, SHA-256 9c |
| Validation data | 500 rows, SHA-256 a7 |
| Schema | SHA-256 5c |
| Best step | 20 of 30 |
| Hardware | A GPU |
| Training time | 12:31 |
| Estimated cost | $0.17 |
| Prepared by | lemmata 0.2.0 |
| epochs | 3 |
| run | ` http://a.b ` |
| tag | ` _x_ ` |
";
    assert_eq!(markdown, expected);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_long_run_keeps_its_peaks() {
    let mut report = Report::default();
    for step in 1..=5000 {
        let mut event = Event::parse(r#"{"event":"step"}"#).unwrap();
        event.step = Some(step);
        event.train_loss = Some(if step == 3210 { 9.0 } else { 1.0 });
        report.events.push(event);
    }
    let page = check(&report.to_html());
    let curve = page
        .iter()
        .find(|e| e.get("class") == "series-base")
        .unwrap();
    let ys: Vec<f64> = curve.numbers("d").into_iter().skip(1).step_by(2).collect();
    assert!(ys.len() <= 1000, "{}", ys.len());
    assert!(ys.iter().any(|y| *y < ys[0] - 100.0), "no peak");
    let table = report.to_markdown();
    let rows: Vec<&str> = table.lines().filter(|l| l.starts_with("| ")).collect();
    assert_eq!(rows.len(), 2 + 24);
    assert_eq!((rows[2], rows[25]), ("| 1 | 1.000 |", "| 5,000 | 1.000 |"));
}

/// Every text colour needs >= 4.5:1 contrast and every graphic mark >= 3.0:1 against `--page` in
/// both light and dark modes (WCAG 2.2 AA).
#[test]
fn text_has_contrast_in_both_modes() {
    let light_block = &STYLE[..STYLE.find("@media (prefers-color-scheme: dark)").unwrap()];
    let dark_block = &STYLE[STYLE.find("@media (prefers-color-scheme: dark)").unwrap()..];
    let parse_colour = |block: &str, name: &str| {
        let needle = format!("--{name}: #");
        let at = block
            .find(&needle)
            .unwrap_or_else(|| panic!("missing {needle}"))
            + needle.len();
        let part = |i: usize| u8::from_str_radix(&block[at + i..at + i + 2], 16).unwrap();
        [0, 2, 4].map(|i| f64::from(part(i)) / 255.0)
    };
    let lum = |c: [f64; 3]| {
        let [r, g, b] = c.map(|v| match v <= 0.04045 {
            true => v / 12.92,
            false => ((v + 0.055) / 1.055).powf(2.4),
        });
        0.2126 * r + 0.7152 * g + 0.0722 * b + 0.05
    };
    for (mode, block) in [("light", light_block), ("dark", dark_block)] {
        let page_lum = lum(parse_colour(block, "page"));
        for text_token in ["ink", "muted", "link", "good", "bad", "warn"] {
            let fg = lum(parse_colour(block, text_token));
            let ratio = fg.max(page_lum) / fg.min(page_lum);
            assert!(
                ratio >= 4.5,
                "{mode} --{text_token} contrast {ratio:.2} < 4.5"
            );
        }
        for mark_token in ["base", "new"] {
            let fg = lum(parse_colour(block, mark_token));
            let ratio = fg.max(page_lum) / fg.min(page_lum);
            assert!(
                ratio >= 3.0,
                "{mode} --{mark_token} contrast {ratio:.2} < 3.0"
            );
        }
    }
}
