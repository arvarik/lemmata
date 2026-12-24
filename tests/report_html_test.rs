//! The report of a training run. Every page here goes through `check`, which reads it as strictly as
//! XML and looks at each chart.

use lemmata::ui::progress::Event;
use lemmata::ui::report_html::*;

/// What a file name or a model name may try, and what a reader has to see.
const HOSTILE: &str = "\"><script>alert(1)</script><img src=x onerror=alert(2)> 'y' &lt; </title>\
    </style></svg> | ``code` @someone [a](http://example.com) \x1b[31m\u{202e}\u{0}\u{fffe}\n# x";
const SHOWN: &str = "\"><script>alert(1)</script><img src=x onerror=alert(2)> 'y' &lt; </title>\
    </style></svg> | ``code` @someone [a](http://example.com)   \u{fffd} # x";

const TAGS: &str = "html head meta title style body main h1 h2 p div section figure figcaption \
    details summary table thead tbody tr th td wbr svg path circle rect text";
const ATTRIBUTES: &str = "lang charset http-equiv content name class viewBox width height role \
    aria-label d cx cy r x y";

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

    /// The numbers in an attribute, such as a path.
    fn numbers(&self, name: &str) -> Vec<f64> {
        let words = self.get(name).split(|c: char| " MLHV".contains(c));
        let words = words.filter(|w| !w.is_empty());
        let number = |w: &str| {
            w.parse()
                .unwrap_or_else(|_| panic!("{name} has {w} in {self:?}"))
        };
        words.map(number).collect()
    }
}

/// The text behind the entities.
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

/// Every tag is closed in order, every value is quoted, and nothing else is in the page.
fn parse(html: &str) -> Vec<Element> {
    assert!(html.chars().all(|c| c == '\n' || !c.is_control()));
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
        assert!(TAGS.split(' ').any(|t| t == tag), "<{tag}>");
        let mut attributes = Vec::new();
        while !values.is_empty() {
            let (name, value) = values.split_once("=\"").expect("a quoted value");
            let (value, after) = value.split_once('"').expect("the end of a value");
            let name = name.trim_start().to_string();
            assert!(
                ATTRIBUTES.split(' ').any(|a| a == name),
                "{name} in <{tag}>"
            );
            assert!(
                attributes.iter().all(|(other, _)| *other != name),
                "two {name}"
            );
            attributes.push((name, plain(value)));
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

/// A narrow estimate of a text's width, so that only a clear overlap counts.
fn width(s: &str) -> f64 {
    let width = |c: char| match c {
        '\u{1100}'.. => 12.0,
        'A'..='Z' => 7.5,
        _ => 5.5,
    };
    s.chars().map(width).sum()
}

/// The elements of a page that is well formed and needs no other file, with charts in which
/// everything has a place, no text is cut, and no text covers another.
fn check(html: &str) -> Vec<Element> {
    let page = parse(html);
    let style = page.iter().find(|e| e.tag == "style").unwrap();
    assert!(
        !["url(", "@import", "@font-face"]
            .iter()
            .any(|s| style.text.contains(s))
    );
    let policy = |e: &Element| e.get("content").starts_with("default-src 'none'");
    assert!(page.iter().any(policy));

    for (i, svg) in page.iter().enumerate().filter(|(_, e)| e.tag == "svg") {
        assert_eq!(svg.get("role"), "img");
        assert!(svg.get("aria-label").len() > 40, "{svg:?}");
        let size = svg.numbers("viewBox");
        let inside = |v: f64, end: f64| (-0.1..=end + 0.1).contains(&v);
        let mut texts: Vec<[f64; 4]> = Vec::new();
        let mut numbers: Vec<(&str, &str, &str)> = Vec::new();
        for e in page.iter().filter(|e| e.parent == Some(i)) {
            for name in ["x", "cx", "width"] {
                assert!(e.numbers(name).iter().all(|x| inside(*x, size[2])), "{e:?}");
            }
            for name in ["y", "cy", "height"] {
                assert!(e.numbers(name).iter().all(|y| inside(*y, size[3])), "{e:?}");
            }
            let longest = size[2].max(size[3]);
            assert!(e.numbers("d").iter().all(|v| inside(*v, longest)), "{e:?}");
            if e.tag != "text" {
                continue;
            }
            let (x, y, width) = (e.numbers("x")[0], e.numbers("y")[0], width(&e.text));
            let class = |c: &str| e.get("class").split(' ').any(|other| other == c);
            let left = match (class("e"), class("m")) {
                (true, _) => x - width,
                (_, true) => x - width / 2.0,
                _ => x,
            };
            assert!(
                inside(left, size[2]) && inside(left + width, size[2]),
                "cut: {e:?}"
            );
            let covers = |other: &[f64; 4]| {
                left < other[2] && other[0] < left + width && y - 9.0 < other[3] && other[1] < y
            };
            assert!(!texts.iter().any(covers), "covers another text: {e:?}");
            texts.push([left, y - 9.0, left + width, y]);
            // The numbers of an axis are in one column or in one row.
            let number = match e.get("class") {
                "e" => ("e", e.get("x"), &*e.text),
                class => (class, e.get("y"), &*e.text),
            };
            assert!(!numbers.contains(&number), "twice on an axis: {e:?}");
            numbers.push(number);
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

/// The titles of the tables and charts on a page.
fn titles(page: &[Element]) -> String {
    let titles = page
        .iter()
        .filter(|e| e.tag == "h2" || e.tag == "figcaption");
    titles.map(|e| &*e.text).collect::<Vec<_>>().join("|")
}

#[test]
fn every_chart_names_its_axes_and_lines() {
    let charts = [
        "Loss during training|Training step|Loss|Training|Validation|Validation NLL|best, step 10",
        "Validation quality during training|Training step|Accuracy and macro-F1|Accuracy|Macro-F1|\
         best, step 10",
    ];
    let page = check(&report("a", 4, |i| 0.2 + 0.2 * i as f64).to_html());
    let figures = page.iter().filter(|e| e.tag == "figcaption");
    let pictures = page.iter().enumerate().filter(|(_, e)| e.tag == "svg");
    let figures: Vec<_> = figures.zip(pictures).collect();
    assert_eq!(figures.len(), charts.len());
    for ((title, (svg, _)), chart) in figures.iter().zip(charts) {
        let (expected, names) = chart.split_once('|').unwrap();
        assert_eq!(title.text, expected);
        for name in names.split('|') {
            let named = |e: &Element| e.parent == Some(*svg) && e.text == name;
            assert!(page.iter().any(named), "{expected} without {name}");
        }
    }
}

#[test]
fn hostile_text_stays_text() {
    let report = report(HOSTILE, 3, |i| 0.2 + 0.2 * i as f64);
    // `check` lets no other tag and no other attribute through.
    let page = check(&report.to_html());
    for tag in ["title", "h1", "td"] {
        assert!(
            page.iter().any(|e| e.tag == tag && e.text == SHOWN),
            "<{tag}>"
        );
    }

    for line in report.to_markdown().lines() {
        // A code span ends at the next run of as many backticks. What is left has to be harmless.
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
fn odd_numbers_and_sizes_give_a_readable_page() {
    let numbers = "NaN inf -inf 0 0.5 -0.3 1e300 1e12 1e-300".split(' ');
    let numbers: Vec<f64> = numbers.map(|v| v.parse().unwrap()).collect();
    for n in [0, 1, 2, 40, 100] {
        for &v in &numbers {
            let page = check(&report("a", n, |_| v).to_html());
            // Every line has its name, also when all of them end in the same place.
            let drawn = n > 0 && v.abs() < 1e100;
            for name in "Training|Validation|Validation NLL|Accuracy|Macro-F1".split('|') {
                let named = page.iter().any(|e| e.tag == "text" && e.text == name);
                assert_eq!(named, drawn, "{name} with {n} times {v}");
            }
        }
        // Gaps in every line, almost equal values, and one value far from the others.
        check(&report("a", n, |i| if i % 7 < 2 { f64::NAN } else { i as f64 }).to_html());
        check(&report("a", n, |i| 0.3 + 1e-9 * i as f64).to_html());
        check(&report("a", n, |i| 1e-60 * i as f64).to_html());
        check(&report("a", n, |i| if i == 1 { 1e9 } else { 1e-6 }).to_html());
    }
    // A step so large that adding one does not change it.
    let mut large = report("a", 1, |_| 0.5);
    for event in &mut large.events {
        event.step = Some(u64::MAX);
    }
    check(&large.to_html());
}

#[test]
fn a_report_shows_only_what_it_has() {
    let all = report("a", 3, |i| 0.2 + 0.2 * i as f64);
    /// Fills one part of an empty report, and the titles that this gives.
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
fn a_training_leaves_its_report_beside_its_artifacts() {
    let dir = std::env::temp_dir().join(format!("lemmata_report_{}", std::process::id()));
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
    // The run was interrupted after step 20, and went on from step 10.
    let events = r#"{"event":"step","step":10,"train_loss":0.9}
{"event":"step","step":20,"train_loss":0.5}
{"event":"step","step":20,"train_loss":0.25}
"#;
    std::fs::write(artifacts.join("events.jsonl"), events).unwrap();

    let html = write_training_report(&artifacts, Some(0.168)).unwrap();
    assert_eq!(html, dir.join("training_report.html"));
    let page = check(&std::fs::read_to_string(&html).unwrap());
    assert_eq!(
        titles(&page),
        "On the validation data|Loss during training|About this run"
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
    let curve = page.iter().find(|e| e.get("class") == "l c1").unwrap();
    let ys: Vec<f64> = curve.numbers("d").into_iter().skip(1).step_by(2).collect();
    assert!(ys.len() <= 1000, "{}", ys.len());
    assert!(ys.iter().any(|y| *y < ys[0] - 100.0), "no peak");
    let table = report.to_markdown();
    let rows: Vec<&str> = table.lines().filter(|l| l.starts_with("| ")).collect();
    assert_eq!(rows.len(), 2 + 24);
    assert_eq!((rows[2], rows[25]), ("| 1 | 1.000 |", "| 5,000 | 1.000 |"));
}

/// Text needs a contrast of 4.5 on whatever is behind it, in the light and in the dark colours.
#[test]
fn text_has_contrast_in_both_modes() {
    let html = Report::default().to_html();
    for mode in ["color-scheme:light;", "color-scheme:dark;"] {
        let style = &html[html.find(mode).unwrap()..];
        let colour = |name: &str| {
            let at = style.find(&format!("--{name}:#")).unwrap() + name.len() + 4;
            let part = |i: usize| u8::from_str_radix(&style[at + i..at + i + 2], 16).unwrap();
            [0, 2, 4].map(|i| f64::from(part(i)) / 255.0)
        };
        let light = |c: [f64; 3]| {
            let [r, g, b] = c.map(|v| match v <= 0.04045 {
                true => v / 12.92,
                false => ((v + 0.055) / 1.055).powf(2.4),
            });
            0.2126 * r + 0.7152 * g + 0.0722 * b + 0.05
        };
        let readable = |text: &str, behind: [f64; 3]| {
            let (a, b) = (light(colour(text)), light(behind));
            assert!(a.max(b) / a.min(b) >= 4.5, "{mode} {text} on {behind:?}");
        };
        for text in ["ink", "soft"] {
            readable(text, colour("page"));
            readable(text, colour("card"));
        }
    }
}
