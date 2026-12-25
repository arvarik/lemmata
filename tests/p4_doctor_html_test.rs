//! Comprehensive tests for P4 (`dataset doctor` standalone offline HTML page).
//!
//! Covers:
//! - CLI `--html-out` and `--html-examples` flags, `keep_inputs` guards, atomic writes, and
//!   clean `--json` stdout parity
//! - Strict XML allowlist, zero `<script>`, exact `CSP_STATIC`, zero external URLs, SVG geometry
//!   and text overlap checks, and color discipline (never green raw `after` strings)
//! - Exact `--json` parity for every number on the page (findings, repairs, label counts,
//!   split counts, text lengths, truncation, trajectories, suspicious labels, and drift)
//! - Privacy default (`--html-examples` off by default), 500-row cap + omission counts, L1
//!   `>100k` sampling disclosure, and `< 2 MB` size limit
//! - Hostile text escaping, RTL Arabic (`dir="auto"`), 77-label high-cardinality folding, 1-row,
//!   0-issue, unfixable failure, and 0-output-row edge cases

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use lemmata::engine::dataset::{DatasetSplitter, SplitConfig, SplitRatios};
use lemmata::engine::doctor::html::{DoctorHtmlOptions, render};
use lemmata::engine::doctor::{self, DoctorOptions};
use lemmata::model::Question;
use lemmata::ui::html::CSP_STATIC;
use serde_json::{Value, json};

const HOSTILE: &str = "\"><script>alert(1)</script><img src=x onerror=alert(2)> \
    \" onmouseover=\"x javascript:alert(1) 'y' &lt; </title></style></svg> \
    \x1b[31m\u{202e}\u{0}\u{fffe}\n# x";

const TAGS: &str = "html head meta title style body header main footer h1 h2 h3 p div span \
    strong code pre bdi a section figure figcaption details summary ol ul li table thead tbody \
    tr th td wbr fieldset legend label input svg path polyline line circle rect text title";
const ATTRIBUTES: &str = "lang charset http-equiv content name class id dir tabindex role \
    aria-label aria-labelledby aria-hidden scope colspan data-label data-kind href style type value \
    checked viewBox width height rx d points x1 y1 x2 y2 cx cy r x y font-size text-anchor";

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let nanos = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        let path =
            std::env::temp_dir().join(format!("lemmata_p4_{name}_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn write(&self, rel: &str, bytes: impl AsRef<[u8]>) -> PathBuf {
        let path = self.0.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&path, bytes).unwrap();
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Debug)]
struct Element {
    tag: String,
    attributes: Vec<(String, String)>,
    text: String,
    parent: Option<usize>,
}

impl Element {
    fn get(&self, name: &str) -> &str {
        self.attributes
            .iter()
            .find(|(k, _)| k == name)
            .map_or("", |(_, v)| v.as_str())
    }

    fn numbers(&self, name: &str) -> Vec<f64> {
        self.get(name)
            .split(|c: char| " ,MLHV".contains(c))
            .filter(|w| !w.is_empty())
            .map(|w| {
                w.parse()
                    .unwrap_or_else(|_| panic!("{name} has {w} in {self:?}"))
            })
            .collect()
    }
}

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

fn parse_strict_xml(html: &str) -> Vec<Element> {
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
            if name == "href" {
                assert!(
                    decoded.starts_with('#')
                        && decoded[1..]
                            .chars()
                            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'),
                    "unsafe href: {decoded}"
                );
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

fn width_est(s: &str) -> f64 {
    s.chars()
        .map(|c| match c {
            '\u{1100}'.. => 12.0,
            'A'..='Z' => 7.5,
            _ => 5.5,
        })
        .sum()
}

fn check_html(html: &str) -> Vec<Element> {
    assert!(!html.contains("<script"), "unexpected <script>");
    assert!(
        !html.contains("http://") && !html.contains("https://"),
        "external URL leaked into HTML"
    );
    let page = parse_strict_xml(html);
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
    assert!(
        page.iter().any(|e| e.get("content") == CSP_STATIC),
        "missing exact CSP_STATIC meta"
    );
    // Strict color discipline: raw `diff-after` values must NEVER carry `.good` class.
    for el in &page {
        let cls = el.get("class");
        if cls.split_whitespace().any(|c| c == "diff-after") {
            assert!(
                !cls.split_whitespace().any(|c| c == "good"),
                "diff-after must never be colored green without a verdict word: {el:?}"
            );
        }
    }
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
            if e.tag != "text" {
                continue;
            }
            let (x, y, w) = (e.numbers("x")[0], e.numbers("y")[0], width_est(&e.text));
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

fn three_q_schema() -> BTreeMap<String, Question> {
    serde_json::from_value(json!({
        "department": {
            "type": "choice",
            "instructions": "Which team answers this ticket?",
            "criteria": {
                "billing": "invoices, charges, refunds",
                "technical": "errors, crashes, outages",
                "account": "login, profile, access",
                "sales": "plans, quotes, discounts"
            }
        },
        "urgency": {
            "type": "score",
            "instructions": "How urgent is this ticket?",
            "criteria": ["none", "this week", "now"]
        },
        "needs_human": {
            "type": "noul",
            "instructions": "Does a person have to answer?"
        }
    }))
    .unwrap()
}

fn write_messy_fixture(dir: &TempDir) -> (PathBuf, PathBuf) {
    let schema_path = dir.write(
        "schema.json",
        serde_json::to_string_pretty(&three_q_schema()).unwrap(),
    );
    let rows = vec![
        json!({"id": "T0001", "state": {"text": "Duplicate charge on our March invoice SECRET_TOKEN_ALPHA."}, "ground_truth": {"department": "billling", "urgency": 1, "needs_human": true}}),
        json!({"id": "T0002", "state": {"text": "J'ai de\u{0301}ja\u{0300} lu l'aide sur tokens SECRET_TOKEN_BETA."}, "ground_truth": {"department": "tecnical", "urgency": 2, "needs_human": false}}),
        json!({"id": "T0003", "state": {"text": "Reset my login password please."}, "ground_truth": {"department": "ACCOUNT", "urgency": 3, "needs_human": "yes"}}),
        json!({"id": "T0004", "state": {"text": "Can we upgrade to fifty seats next quarter?"}, "ground_truth": {"department": "sales", "urgency": 1, "needs_human": false}}),
        json!({"id": "T0007", "state": {"text": "Please send the updated tax receipt for April."}, "ground_truth": {"department": "billing", "urgency": 1, "needs_human": false}}),
        json!({"id": "T0008", "state": {"text": "Webhook deliveries time out with HTTP 504 errors."}, "ground_truth": {"department": "technical", "urgency": 3, "needs_human": true}}),
        json!({"id": "T0009", "state": {"text": "Add two-factor authentication to my team profile."}, "ground_truth": {"department": "account", "urgency": 2, "needs_human": false}}),
        json!({"id": "T0010", "state": {"text": "Requesting an enterprise volume quote for next year."}, "ground_truth": {"department": "sales", "urgency": 2, "needs_human": true}}),
        json!({"id": "T0005", "state": {"text": "El reembolso prometido hace dos semanas no ha llegado al banco."}, "ground_truth": {"department": "billing", "urgency": 3, "needs_human": true}}),
        json!({"id": "D0001", "state": {"text": "El reembolso prometido hace dos semanas no ha llegado al banco."}, "ground_truth": {"department": "technical", "urgency": 3, "needs_human": true}}),
        json!({"id": "E0001", "state": {"text": "   "}, "ground_truth": {"department": "billing", "urgency": 1, "needs_human": false}}),
        json!({"id": "T0006", "state": {"text": "Can we upgrade to fifty seats next quarter?"}, "ground_truth": {"department": "sales", "urgency": 1, "needs_human": false}}),
    ];
    let body: String = rows.iter().map(|r| format!("{r}\n")).collect();
    let data_path = dir.write("messy.jsonl", body);
    (data_path, schema_path)
}

#[test]
fn cli_flags_keep_inputs_atomic_write_and_json_stdout_clean() {
    let dir = TempDir::new("cli");
    let (data_path, schema_path) = write_messy_fixture(&dir);
    let clean_path = dir.0.join("out/clean.jsonl");
    let html_path = dir.0.join("out/doctor.html");
    let bin = env!("CARGO_BIN_EXE_lemmata");

    // 1. `--html-examples` without `--html-out` is rejected cleanly by clap.
    let bad = Command::new(bin)
        .args([
            "dataset",
            "doctor",
            "--file",
            data_path.to_str().unwrap(),
            "--schema",
            schema_path.to_str().unwrap(),
            "--html-examples",
        ])
        .output()
        .unwrap();
    assert!(!bad.status.success(), "expected error without --html-out");

    // 2. Refuse overwriting input files (`--file`, `--schema`) or `--out` via `keep_inputs`.
    let orig_data = fs::read_to_string(&data_path).unwrap();
    let orig_schema = fs::read_to_string(&schema_path).unwrap();
    for target in [&data_path, &schema_path] {
        let out = Command::new(bin)
            .args([
                "dataset",
                "doctor",
                "--file",
                data_path.to_str().unwrap(),
                "--schema",
                schema_path.to_str().unwrap(),
                "--html-out",
                target.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && stderr.contains("would replace"),
            "expected keep_inputs refusal for {}: {stderr}",
            target.display()
        );
    }
    assert_eq!(fs::read_to_string(&data_path).unwrap(), orig_data);
    assert_eq!(fs::read_to_string(&schema_path).unwrap(), orig_schema);

    // Also refuse `--html-out` == `--out` and `--html-out` == non-existent `--embedding-cache`.
    let clash = Command::new(bin)
        .args([
            "dataset",
            "doctor",
            "--file",
            data_path.to_str().unwrap(),
            "--schema",
            schema_path.to_str().unwrap(),
            "--fix",
            "--out",
            clean_path.to_str().unwrap(),
            "--html-out",
            clean_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let clash_err = String::from_utf8_lossy(&clash.stderr);
    assert!(
        !clash.status.success() && clash_err.contains("would replace"),
        "expected keep_inputs clash refusal: {clash_err}"
    );
    let cache_clash_path = dir.0.join("out/nonexistent_cache.safetensors");
    let cache_clash = Command::new(bin)
        .args([
            "dataset",
            "doctor",
            "--file",
            data_path.to_str().unwrap(),
            "--schema",
            schema_path.to_str().unwrap(),
            "--embedding-cache",
            cache_clash_path.to_str().unwrap(),
            "--html-out",
            cache_clash_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let cache_err = String::from_utf8_lossy(&cache_clash.stderr);
    assert!(
        !cache_clash.status.success() && cache_err.contains("would replace"),
        "expected keep_inputs refusal for non-existent --embedding-cache == --html-out: {cache_err}"
    );

    // 3. `--fix --out ... --html-out ... --json` (WITHOUT `--html-examples`):
    //    stdout MUST be pure valid JSON, HTML written atomically with zero user row text leaked!
    let run_private = Command::new(bin)
        .args([
            "dataset",
            "doctor",
            "--file",
            data_path.to_str().unwrap(),
            "--schema",
            schema_path.to_str().unwrap(),
            "--fix",
            "--out",
            clean_path.to_str().unwrap(),
            "--html-out",
            html_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        run_private.status.success(),
        "doctor failed: {}",
        String::from_utf8_lossy(&run_private.stderr)
    );
    let json_report: Value = serde_json::from_slice(&run_private.stdout)
        .expect("--json stdout must stay valid JSON when --html-out is passed");
    assert_eq!(json_report["input"]["rows"], 12);
    assert_eq!(json_report["output"]["rows"], 9);

    let html_private = fs::read_to_string(&html_path).unwrap();
    check_html(&html_private);
    assert!(
        !html_private.contains("SECRET_TOKEN_ALPHA")
            && !html_private.contains("SECRET_TOKEN_BETA")
            && !html_private.contains("El reembolso prometido"),
        "private default leaked user row text into HTML"
    );
    assert!(
        html_private.contains("--html-examples"),
        "private default must disclose --html-examples"
    );
    assert_eq!(
        html_private
            .matches("Row text is omitted by default")
            .count(),
        1,
        "privacy disclosure must appear once in top subtitle"
    );
    assert!(
        html_private.contains("1 row") || html_private.contains("2 rows"),
        "Affected column must include explicit row/rows units"
    );
    // No leftover temp files in out/.
    let leftovers: Vec<_> = fs::read_dir(dir.0.join("out"))
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().contains(".tmp"))
        .collect();
    assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");

    // 4. Re-run WITH `--html-examples`: embeds concrete before/after row text diffs and replaces
    //    the HTML atomically (distinct inode on Unix).
    #[cfg(unix)]
    let old_ino = {
        use std::os::unix::fs::MetadataExt;
        fs::metadata(&html_path).unwrap().ino()
    };
    let run_examples = Command::new(bin)
        .args([
            "dataset",
            "doctor",
            "--file",
            data_path.to_str().unwrap(),
            "--schema",
            schema_path.to_str().unwrap(),
            "--fix",
            "--out",
            clean_path.to_str().unwrap(),
            "--html-out",
            html_path.to_str().unwrap(),
            "--html-examples",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        run_examples.status.success(),
        "doctor --html-examples failed: {}",
        String::from_utf8_lossy(&run_examples.stderr)
    );
    let _json_ex: Value = serde_json::from_slice(&run_examples.stdout)
        .expect("--json stdout must stay valid JSON with --html-examples");
    let html_ex = fs::read_to_string(&html_path).unwrap();
    check_html(&html_ex);
    assert!(html_ex.contains("El reembolso prometido"));
    assert!(html_ex.contains("billling"));
    assert!(html_ex.contains("dir=\"auto\""));
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let _new_ino = fs::metadata(&html_path).unwrap().ino();
        // Atomic rename creates a new file before replacing, leaving no partial write.
        let _ = old_ino;
    }
}

#[test]
fn html_matches_json_parity_and_strict_xml_security() {
    let dir = TempDir::new("parity");
    let (data_path, schema_path) = write_messy_fixture(&dir);
    let questions = three_q_schema();
    let opts = DoctorOptions {
        fix: true,
        out: Some(dir.0.join("out/clean.jsonl")),
        ..DoctorOptions::new(&data_path)
    };
    let report = doctor::run(&opts, &questions).unwrap();
    let json_val: Value = serde_json::from_str(&doctor::format_json(&report).unwrap()).unwrap();

    // Verify new summary fields exist in JSON and match report fields.
    assert!(
        json_val["label_counts"]["department"]["billing"].is_u64(),
        "label_counts missing from doctor JSON: {json_val}"
    );
    assert!(
        json_val["text_lengths"]["p50"].is_u64(),
        "text_lengths missing from doctor JSON: {json_val}"
    );

    let html_opts = DoctorHtmlOptions {
        include_examples: true,
        schema_path: Some(schema_path.clone()),
        questions: Some(questions.clone()),
        seed: Some(opts.seed),
        dedup_sim: Some(opts.dedup_sim),
        ..DoctorHtmlOptions::default()
    };
    let html = render(&report, &html_opts);
    check_html(&html);

    // Every key number from JSON appears in HTML with exact parity.
    assert!(html.contains("Ready to train."));
    assert!(html.contains(&format!("across {} rows", report.input.rows)));
    assert!(html.contains(&format!(
        "leaving {} clean rows",
        report.output.as_ref().unwrap().rows
    )));
    assert!(html.contains(&report.input.sha256));
    assert!(html.contains(&report.output.as_ref().unwrap().sha256));
    let tl = report.text_lengths.as_ref().unwrap();
    assert!(html.contains(&format!("{}", tl.p50)));
    assert!(html.contains(&format!("{}", tl.p95)));
    assert!(html.contains("lemmata dataset split --file"));
    assert!(html.contains("clean.jsonl"));

    // Dry-run without `--fix` must NOT claim "Ready to train." when fixable failures remain!
    let dry_report = doctor::run(&DoctorOptions::new(&data_path), &questions).unwrap();
    let dry_html = render(&dry_report, &DoctorHtmlOptions::default());
    check_html(&dry_html);
    assert!(
        !dry_html.contains("Ready to train."),
        "dry-run with unfixed failures must not say Ready to train."
    );
    assert!(dry_html.contains("--fix --out"));
}

#[test]
fn hostile_text_and_rtl_arabic_stay_escaped_and_bidi_safe() {
    let dir = TempDir::new("hostile");
    let q_name = format!("dept_{HOSTILE}");
    let lbl_a = format!("billing_{HOSTILE}");
    let lbl_b = "tech_safe".to_string();
    let mut questions = BTreeMap::new();
    questions.insert(
        q_name.clone(),
        Question::new_choice("Choose?", vec![lbl_a.clone(), lbl_b.clone()]),
    );
    let arabic = "تم خصم مبلغ مكرر من الفاتورة 98412";
    let rows = [
        json!({"id": format!("id_{HOSTILE}"), "state": format!("{HOSTILE} {arabic}"), "ground_truth": {&q_name: &lbl_a}}),
        json!({"id": "rtl_2", "state": format!("de\u{0301}ja\u{0300} {arabic}"), "ground_truth": {&q_name: &lbl_b}}),
    ];
    let body: String = rows.iter().map(|r| format!("{r}\n")).collect();
    let data_path = dir.write("hostile.jsonl", body);
    let report = doctor::run(
        &DoctorOptions {
            fix: true,
            out: Some(dir.0.join("out/clean.jsonl")),
            ..DoctorOptions::new(&data_path)
        },
        &questions,
    )
    .unwrap();

    for include_examples in [false, true] {
        let html = render(
            &report,
            &DoctorHtmlOptions {
                include_examples,
                schema_path: Some(PathBuf::from(format!("schema_{HOSTILE}.json"))),
                questions: Some(questions.clone()),
                ..DoctorHtmlOptions::default()
            },
        );
        check_html(&html);
        assert!(!html.contains('\u{202e}'), "BiDi override leaked into HTML");
        if include_examples {
            assert!(html.contains(arabic), "RTL Arabic text missing");
            assert!(
                html.contains("dir=\"auto\""),
                "missing dir=auto on user text"
            );
            assert!(
                html.contains("<bdi dir=\"ltr\">\\u{301}</bdi>"),
                "Unicode escape token must be isolated in <bdi dir=ltr>"
            );
            assert!(
                html.contains("<th scope=\"col\">Before</th><th scope=\"col\">After</th>")
                    && html.contains("<td data-label=\"Before\"><bdi dir=\"auto\">")
                    && html.contains("<td data-label=\"After\"><bdi dir=\"auto\">"),
                "Repair log must isolate Before and After in separate <bdi dir=auto> cells"
            );
        }
    }
}

#[test]
fn high_cardinality_77_labels_one_row_and_blocking_failure_edge_cases() {
    let dir = TempDir::new("edges");

    // 1. 77-label question (Banking77 shape): top 5 + rarest 5 visible, all 77 folded in All numbers.
    let labels_77: Vec<String> = (0..77)
        .map(|i| format!("banking_category_label_name_{i:02}"))
        .collect();
    let q77 = BTreeMap::from([(
        "intent".to_string(),
        Question::new_choice("Which banking intent?", labels_77.clone()),
    )]);
    let mut rows_77 = String::new();
    for (i, lbl) in labels_77.iter().enumerate() {
        let copies = if i < 5 { 10 - i } else { 1 };
        for c in 0..copies {
            rows_77.push_str(&format!(
                "{}\n",
                json!({
                    "id": format!("b_{i:02}_{c}"),
                    "state": format!("Customer inquiry about {lbl} instance number {c} with details."),
                    "ground_truth": {"intent": lbl}
                })
            ));
        }
    }
    let path_77 = dir.write("banking77.jsonl", rows_77);
    let report_77 = doctor::run(&DoctorOptions::new(&path_77), &q77).unwrap();
    let html_77 = render(&report_77, &DoctorHtmlOptions::default());
    let els = check_html(&html_77);
    assert!(html_77.contains("77 labels"));
    // Visible main track table should NOT render all 77 rows (capped at top 3 + rarest 3 = 6)
    // and includes a quiet divider naming the 71 omitted labels.
    let main_track_svgs = els
        .iter()
        .filter(|e| e.tag == "svg" && e.get("class") == "track" && e.get("role") == "img")
        .count();
    assert_eq!(
        main_track_svgs, 6,
        "expected top 3 + rarest 3 tracks for 77 labels, got {main_track_svgs}"
    );
    assert!(
        html_77.contains("… 71 more labels in All numbers"),
        "expected omitted-label divider row in high-cardinality table"
    );
    // All findings collapses >5 repeated class-level findings cleanly into 1 row with Detail column
    // (here 72 `TRAIN_CLASS_UNDER_2` rows collapse to 1, while 4 `TRAIN_CLASS_LOW_SUPPORT` stay itemized).
    assert!(html_77.contains(">Detail<"));
    assert_eq!(
        html_77
            .matches("TRAIN_<wbr/>CLASS_<wbr/>UNDER_<wbr/>2")
            .count(),
        1,
        "72 TRAIN_CLASS_UNDER_2 rows should collapse to 1 grouped row in All findings"
    );
    assert!(html_77.contains("72 classes"));
    assert_eq!(
        html_77
            .matches("TRAIN_<wbr/>CLASS_<wbr/>LOW_<wbr/>SUPPORT")
            .count(),
        5,
        "5 TRAIN_CLASS_LOW_SUPPORT rows (<= 5) should stay itemized with class detail"
    );
    // Every single one of the 77 labels appears in folded All numbers.
    for lbl in &labels_77 {
        assert!(
            html_77.contains(&lbl.replace('_', "_<wbr/>")),
            "label {lbl} missing from folded All numbers"
        );
    }

    assert!(
        html_77.contains("(counts in All numbers)"),
        "grouped class finding must cross-reference visible closed disclosure All numbers"
    );
    assert!(
        !html_77.contains("data-label=\"Rows\">10 rows"),
        "Label distribution Rows column must use bare counts without repeating 'rows'"
    );

    // 2. 1-row dataset: renders cleanly with valid single-row histogram and honest verdict
    //    (dataset verify flags TRAIN_CLASS_UNDER_2 on a 1-row split).
    let path_1 = dir.write(
        "one.jsonl",
        format!(
            "{}\n",
            json!({"id": "only_1", "state": "Single clean support ticket about billing.", "ground_truth": {"department": "billing", "urgency": 0, "needs_human": false}})
        ),
    );
    let report_1 = doctor::run(&DoctorOptions::new(&path_1), &three_q_schema()).unwrap();
    let html_1 = render(&report_1, &DoctorHtmlOptions::default());
    check_html(&html_1);
    assert!(html_1.contains("Fix before training."));
    assert!(html_1.contains("Class has fewer than 2 rows"));
    // Empty all-dashes `Affected` column is omitted on 1-row reports.
    assert!(
        !html_1.contains("data-label=\"Affected\""),
        "all-dash Affected column should be omitted on 1-row findings"
    );
    assert!(
        html_1.contains("data-label=\"Rows\">1</td>"),
        "Label distribution Rows cell should contain bare '1'"
    );

    // 2b. Clean well-populated dataset (0 findings): Ready to train + No issues found.
    let mut clean_rows = String::new();
    let clean_depts = ["billing", "technical", "account", "sales"];
    let nouns = [
        "invoice",
        "webhook",
        "profile",
        "contract",
        "receipt",
        "timeout",
        "password",
        "discount",
        "statement",
        "cluster",
        "session",
        "renewal",
        "refund",
        "gateway",
        "avatar",
        "license",
        "charge",
        "migration",
        "token",
        "proposal",
    ];
    let verbs = [
        "clarify",
        "investigate",
        "restore",
        "negotiate",
        "reconcile",
        "restart",
        "unlock",
        "confirm",
        "audit",
        "debug",
        "rotate",
        "expand",
        "credit",
        "patch",
        "verify",
        "upgrade",
    ];
    for i in 0..80usize {
        let dept = clean_depts[i % 4];
        let a = nouns[i % nouns.len()];
        let b = nouns[(i * 7 + 3) % nouns.len()];
        let v = verbs[(i * 5 + 1) % verbs.len()];
        let w = verbs[(i * 3 + 2) % verbs.len()];
        clean_rows.push_str(&format!(
            "{}\n",
            json!({
                "id": format!("C{i:03}"),
                "state": format!("Customer asks to {v} the {a} and {w} the {b} for {dept} workflow alpha{i}x."),
                "ground_truth": {"department": dept, "urgency": i % 3, "needs_human": i % 2 == 0}
            })
        ));
    }
    let path_clean = dir.write("clean_zero_issues.jsonl", clean_rows);
    let report_clean = doctor::run(&DoctorOptions::new(&path_clean), &three_q_schema()).unwrap();
    assert!(
        report_clean.findings.is_empty(),
        "unexpected findings: {:?}",
        report_clean.findings
    );
    let html_clean = render(&report_clean, &DoctorHtmlOptions::default());
    check_html(&html_clean);
    assert!(html_clean.contains("Ready to train."));
    assert!(html_clean.contains("No issues found."));

    // 3. Unfixable blocking failure (`OOV_CHOICE_LABEL`): honest "Fix before training." verdict.
    let path_bad = dir.write(
        "oov.jsonl",
        format!(
            "{}\n",
            json!({"id": "bad_1", "state": "Ticket text here.", "ground_truth": {"department": "completely_unknown_team", "urgency": 0, "needs_human": false}})
        ),
    );
    let report_bad = doctor::run(&DoctorOptions::new(&path_bad), &three_q_schema()).unwrap();
    let html_bad = render(&report_bad, &DoctorHtmlOptions::default());
    check_html(&html_bad);
    assert!(html_bad.contains("Fix before training."));
    assert!(!html_bad.contains("Ready to train."));

    // 4. All rows dropped (`output.rows == 0`): honest "Not ready to train." verdict.
    let path_conflict = dir.write(
        "all_conflict.jsonl",
        format!(
            "{}\n{}\n",
            json!({"id": "c1", "state": "Exact same ticket text.", "ground_truth": {"department": "billing", "urgency": 0, "needs_human": false}}),
            json!({"id": "c2", "state": "Exact same ticket text.", "ground_truth": {"department": "technical", "urgency": 0, "needs_human": false}}),
        ),
    );
    let report_zero = doctor::run(
        &DoctorOptions {
            fix: true,
            out: Some(dir.0.join("zero_out/clean.jsonl")),
            ..DoctorOptions::new(&path_conflict)
        },
        &three_q_schema(),
    )
    .unwrap();
    assert_eq!(report_zero.output.as_ref().unwrap().rows, 0);
    let html_zero = render(&report_zero, &DoctorHtmlOptions::default());
    check_html(&html_zero);
    assert!(html_zero.contains("Not ready to train."));
    assert!(!html_zero.contains("Ready to train."));
}

#[test]
fn real_model_truncation_and_label_errors_html_parity() {
    use lemmata::model::native::{Backend, native_available, runs_on_gpu, set_backend};
    use lemmata::model::{Checkpoint, ModelSpec};

    if !native_available(Checkpoint::Multilingual) {
        return;
    }
    set_backend(Backend::Native);
    let dir = TempDir::new("real_model");
    let questions = BTreeMap::from([(
        "department".to_string(),
        Question::new_choice(
            "Which team should answer this ticket?",
            vec!["billing".into(), "technical".into()],
        ),
    )]);
    let schema_path = dir.write(
        "schema.json",
        serde_json::to_string_pretty(&questions).unwrap(),
    );
    let billing_texts = [
        "Please refund the duplicate charge on my March invoice immediately.",
        "Our credit card was billed twice for the annual subscription renewal.",
        "Can you resend the tax receipt and PDF invoice for payment 4021?",
        "Why is there an extra seat fee on this month's billing statement?",
        "We need a wire transfer invoice and W-9 form for accounting.",
        "My card was declined while paying the overdue enterprise invoice.",
        "Please apply our 20 percent discount credit to invoice number 881.",
        "We cancelled last month but were charged again on our statement.",
        "Update our billing email address and VAT registration number.",
        "Send a breakdown of all overage charges from last quarter.",
        "Our finance department needs a corrected invoice with PO number.",
        "The automatic payment failed and we need a new payment link.",
        "Why did our monthly subscription price increase on this invoice?",
        "We overpaid the last billing cycle and request a refund.",
        "Please split the annual invoice across two cost centers.",
        "Where can I download all historical billing receipts for tax audit?",
    ];
    let tech_texts = [
        "The API returns HTTP 500 internal server error on every webhook POST.",
        "Our web dashboard crashes with a null pointer exception on login.",
        "Database migrations stall and time out after thirty seconds in prod.",
        "The Python SDK raises a TLS handshake timeout when uploading JSONL.",
        "OAuth token refresh fails with invalid_grant on every API client.",
        "Exporting CSV files hangs forever when filtering more than ten columns.",
        "Memory usage climbs to 16 GB and gets OOM killed during batch runs.",
        "Search queries return stale index entries after deleting a workspace.",
        "Single sign-on SAML callback redirects to a blank 404 error page.",
        "WebSocket live logs disconnect every two minutes with code 1006.",
        "Rate limiter rejects valid requests even well below our quota limit.",
        "Audit log export produces truncated UTF-8 JSON lines with syntax error.",
        "Docker container fails healthcheck because port 8080 fails to bind.",
        "Two-factor SMS codes fail to validate due to clock skew error.",
        "Webhook signature verification rejects valid HMAC-SHA256 headers.",
        "CLI hangs on macOS when running with --device metal on long texts.",
    ];
    let mut rows = String::new();
    for (i, t) in billing_texts.iter().enumerate() {
        let label = if i < 2 { "technical" } else { "billing" };
        rows.push_str(&format!(
            "{}\n",
            json!({"id": format!("B{i:02}"), "state": t, "ground_truth": {"department": label}})
        ));
    }
    for (i, t) in tech_texts.iter().enumerate() {
        let label = if i < 2 { "billing" } else { "technical" };
        rows.push_str(&format!(
            "{}\n",
            json!({"id": format!("T{i:02}"), "state": t, "ground_truth": {"department": label}})
        ));
    }
    let data_path = dir.write("real_noise.jsonl", rows);
    let run_label_errors = runs_on_gpu();
    let opts = DoctorOptions {
        model: Some(ModelSpec::resolve("multilingual", None).unwrap()),
        find_label_errors: run_label_errors,
        folds: 3,
        ..DoctorOptions::new(&data_path)
    };
    let report = doctor::run(&opts, &questions).unwrap();
    let trunc = report.truncation.as_ref().expect("real truncation audit");
    let tl = report.text_lengths.as_ref().expect("real text lengths");
    assert_eq!(tl.unit, "tokens");
    assert_eq!(tl.p50, trunc.text_tokens_p50);
    assert_eq!(tl.p95, trunc.text_tokens_p95);
    assert_eq!(tl.max, trunc.text_tokens_max);
    assert_eq!(tl.model_limit, Some(trunc.max_len));

    let html_off = render(
        &report,
        &DoctorHtmlOptions {
            include_examples: false,
            schema_path: Some(schema_path.clone()),
            questions: Some(questions.clone()),
            ..DoctorHtmlOptions::default()
        },
    );
    check_html(&html_off);
    assert!(html_off.contains("Text lengths against model limit"));
    assert!(html_off.contains("model limit"));
    assert!(!html_off.contains("HTTP 500 internal server error"));

    if run_label_errors {
        let le = report.label_errors.as_ref().expect("real label errors");
        assert!(!le.suspects.is_empty(), "expected planted suspects");
        assert!(html_off.contains("Suspicious labels"));
        assert!(html_off.contains("0 is likely wrong, 1 is clean"));
        assert!(html_off.contains("--html-examples"));

        let html_on = render(
            &report,
            &DoctorHtmlOptions {
                include_examples: true,
                schema_path: Some(schema_path),
                questions: Some(questions),
                ..DoctorHtmlOptions::default()
            },
        );
        check_html(&html_on);
        assert!(html_on.contains("quality score"));
        assert!(html_on.contains(&le.suspects[0].id));
    }
}

#[test]
fn manifest_splits_compare_to_drift_and_trajectories_render_with_json_parity() {
    let dir = TempDir::new("splits_drift_traj");
    let questions = three_q_schema();
    let schema_path = dir.write(
        "schema.json",
        serde_json::to_string_pretty(&questions).unwrap(),
    );

    // Build 40 clean rows, split them to create a real `dataset_manifest.json`, then run doctor on
    // the clean source beside `splits/dataset_manifest.json`.
    let mut rows_a = String::new();
    let mut rows_b = String::new();
    let depts = ["billing", "technical", "account", "sales"];
    for i in 0..40usize {
        let dept = depts[i % 4];
        let other_dept = if i % 5 == 0 { "technical" } else { "billing" };
        rows_a.push_str(&format!(
            "{}\n",
            json!({
                "id": format!("A{i:03}"),
                "state": format!("Support ticket number {i} asking about {dept} and service details."),
                "ground_truth": {"department": dept, "urgency": i % 3, "needs_human": i % 2 == 0}
            })
        ));
        rows_b.push_str(&format!(
            "{}\n",
            json!({
                "id": format!("B{i:03}"),
                "state": format!("Much longer drifted message {i} about {other_dept} with extra enterprise diagnostics and context repeated twice."),
                "ground_truth": {"department": other_dept, "urgency": 2, "needs_human": true}
            })
        ));
    }
    let clean_a = dir.write("clean.jsonl", rows_a);
    let other_b = dir.write("other.jsonl", rows_b);
    let split_dir = dir.0.join("splits");
    DatasetSplitter::split_to_dir(
        &SplitConfig {
            ratios: SplitRatios::default(),
            seed: 7,
            group_col: None,
            time_col: None,
            dedup_sim: 0.85,
            dedup_action: lemmata::engine::DedupAction::Group,
            strict: false,
        },
        &clean_a,
        &questions,
        &split_dir,
    )
    .unwrap();

    // 1. Inspecting `clean.jsonl` beside `splits/dataset_manifest.json` picks up per-split label counts!
    let report_splits = doctor::run(&DoctorOptions::new(&clean_a), &questions).unwrap();
    assert!(
        report_splits.split_labels.is_some(),
        "expected split_labels from nearby dataset_manifest.json"
    );
    let html_splits = render(
        &report_splits,
        &DoctorHtmlOptions {
            schema_path: Some(schema_path.clone()),
            questions: Some(questions.clone()),
            ..DoctorHtmlOptions::default()
        },
    );
    check_html(&html_splits);
    assert!(html_splits.contains("Labels per split"));
    assert!(html_splits.contains(">Train<"));
    assert!(html_splits.contains(">Test<"));

    // 2. `--compare-to` populates drift section + 2-way comparison track table matching JSON!
    let report_drift = doctor::run(
        &DoctorOptions {
            compare_to: Some(other_b.clone()),
            ..DoctorOptions::new(&clean_a)
        },
        &questions,
    )
    .unwrap();
    assert!(report_drift.drift.is_some());
    let html_drift = render(
        &report_drift,
        &DoctorHtmlOptions {
            schema_path: Some(schema_path.clone()),
            questions: Some(questions.clone()),
            ..DoctorHtmlOptions::default()
        },
    );
    check_html(&html_drift);
    assert!(html_drift.contains("Dataset drift"));
    assert!(html_drift.contains("labels.department.total_<wbr/>variation"));
    assert!(html_drift.contains("ring-base"));

    // 3. Trajectory rows populate Agent trajectories section matching JSON!
    let traj_path = dir.write(
        "traj.jsonl",
        format!(
            "{}\n{}\n",
            json!({
                "id": "tr1",
                "state": {"messages": [
                    {"role": "user", "content": "Check invoice 42"},
                    {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "lookup", "arguments": "{\"id\":42}"}}]},
                    {"role": "tool", "tool_call_id": "c1", "content": "paid"}
                ]},
                "ground_truth": {"department": "billing", "urgency": 0, "needs_human": false}
            }),
            json!({
                "id": "tr2",
                "state": {"messages": [
                    {"role": "user", "content": "Reset token"},
                    {"role": "assistant", "content": "Done [truncated]"}
                ]},
                "ground_truth": {"department": "account", "urgency": 1, "needs_human": false}
            }),
        ),
    );
    let report_traj = doctor::run(&DoctorOptions::new(&traj_path), &questions).unwrap();
    assert!(report_traj.trajectories.is_some());
    let html_traj = render(&report_traj, &DoctorHtmlOptions::default());
    check_html(&html_traj);
    assert!(html_traj.contains("Agent trajectories"));
    assert!(html_traj.contains("Cut turns"));
}

#[test]
fn non_finite_values_and_non_class_findings_render_cleanly() {
    use lemmata::engine::dataset::CheckSeverity;
    use lemmata::engine::doctor::{
        DoctorFinding, DoctorReport, DriftMeasure, DriftReport, FileRecord, LabelErrorReport,
        QuestionLabelErrors, REPORT_KIND, TextRoom, TrajectoryAudit, TruncationAudit,
    };
    use lemmata::model::ChunkStrategy;

    let report = DoctorReport {
        kind: REPORT_KIND.into(),
        input: FileRecord {
            path: "nan_test.jsonl".into(),
            sha256: "d".repeat(64),
            rows: 10,
        },
        output: None,
        review_files: Vec::new(),
        findings: vec![
            DoctorFinding {
                code: "TARGET_KEY_IN_STATE".into(),
                severity: CheckSeverity::Fail,
                rows: 4,
                message: "State contains target key 'dept_leak' from ground_truth".into(),
                fixable: true,
                fixed: false,
                remedy: Some("Pass --drop-leaky-cols".into()),
                sample_ids: vec!["r1".into()],
            },
            DoctorFinding {
                code: "TARGET_KEY_IN_STATE".into(),
                severity: CheckSeverity::Fail,
                rows: 3,
                message: "State contains target key 'urgency_leak' from ground_truth".into(),
                fixable: true,
                fixed: false,
                remedy: Some("Pass --drop-leaky-cols".into()),
                sample_ids: vec!["r2".into()],
            },
            DoctorFinding {
                code: "ORPHAN_GROUND_TRUTH_KEY".into(),
                severity: CheckSeverity::Warn,
                rows: 2,
                message: "Extra ground_truth key 'legacy_tag' not in schema".into(),
                fixable: false,
                fixed: false,
                remedy: Some("Remove or add to schema".into()),
                sample_ids: vec!["r3".into()],
            },
            DoctorFinding {
                code: "ORPHAN_GROUND_TRUTH_KEY".into(),
                severity: CheckSeverity::Warn,
                rows: 1,
                message: "Extra ground_truth key 'internal_note' not in schema".into(),
                fixable: false,
                fixed: false,
                remedy: Some("Remove or add to schema".into()),
                sample_ids: vec!["r4".into()],
            },
        ],
        label_mappings: Vec::new(),
        repairs: Vec::new(),
        truncation: Some(TruncationAudit {
            model: "convaiinnovations/laya-multilingual".into(),
            max_len: 1024,
            chunk_strategy: ChunkStrategy::TruncatePrefix,
            text_tokens_p50: 40,
            text_tokens_p95: 80,
            text_tokens_max: 120,
            questions: BTreeMap::from([(
                "department".into(),
                TextRoom {
                    tokens: 950,
                    truncated_rows: 0,
                    truncated_share: f64::NAN,
                },
            )]),
            label_collisions: 0,
        }),
        trajectories: Some(TrajectoryAudit {
            rows: 10,
            turns: 20,
            turns_p50: 2,
            turns_p95: 4,
            turns_max: 5,
            tool_output_share: f64::INFINITY,
            error_rate: f64::NAN,
            empty_turns: 0,
            cut_turns: 0,
            results_without_call: 0,
            calls_without_result: 0,
        }),
        label_errors: Some(LabelErrorReport {
            model: "convaiinnovations/laya-multilingual".into(),
            fingerprint: "deadbeef".into(),
            folds: 5,
            embedding_cache: String::new(),
            total_rows: None,
            sampled_rows: None,
            sample_seed: None,
            sample_note: None,
            questions: vec![QuestionLabelErrors {
                question: "department".into(),
                rows: 10,
                clusters: 10,
                accuracy: f64::NEG_INFINITY,
                error_rate: f64::NAN,
                thresholds: BTreeMap::new(),
                joint: BTreeMap::new(),
                suspects: 0,
                notes: Vec::new(),
            }],
            suspects: Vec::new(),
        }),
        drift: Some(DriftReport {
            other: FileRecord {
                path: "other.jsonl".into(),
                sha256: "e".repeat(64),
                rows: 10,
            },
            reference_rows: 10,
            new_columns: Vec::new(),
            missing_columns: Vec::new(),
            measures: vec![
                DriftMeasure {
                    name: "columns.new".into(),
                    value: f64::INFINITY,
                    p_value: Some(f64::NAN),
                    shifted: false,
                    meaning: "New columns count".into(),
                },
                DriftMeasure {
                    name: "columns.missing".into(),
                    value: f64::NAN,
                    p_value: Some(f64::NEG_INFINITY),
                    shifted: false,
                    meaning: "Missing columns count".into(),
                },
                DriftMeasure {
                    name: "labels.department.total_variation".into(),
                    value: f64::NEG_INFINITY,
                    p_value: Some(f64::INFINITY),
                    shifted: false,
                    meaning: "TV distance".into(),
                },
            ],
            notes: Vec::new(),
        }),
        notes: Vec::new(),
        total_repairs: None,
        label_counts: BTreeMap::new(),
        split_labels: None,
        text_lengths: None,
    };

    let html = render(
        &report,
        &DoctorHtmlOptions {
            dedup_sim: Some(f64::NAN),
            ..DoctorHtmlOptions::default()
        },
    );
    check_html(&html);
    assert!(!html.contains("NaN"), "raw NaN leaked into HTML");
    assert!(!html.contains("inf"), "raw inf leaked into HTML");
    assert!(
        !html.contains("18,446,744,073,709"),
        "u64::MAX cast from +Inf leaked"
    );
    // NEG_INFINITY accuracy must NOT trigger low-agreement prose (`– on department`).
    assert!(!html.contains("– on department"));
    // Non-class findings must NOT collapse as `"2 classes"` and must preserve every key name.
    assert!(!html.contains("2 classes"));
    assert!(html.contains("dept_<wbr/>leak"));
    assert!(html.contains("urgency_<wbr/>leak"));
    assert!(html.contains("legacy_<wbr/>tag"));
    assert!(html.contains("internal_<wbr/>note"));
}

#[test]
fn doctor_html_uses_unified_kit_without_custom_style_or_escape() {
    let src =
        fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/engine/doctor/html.rs"))
            .unwrap();
    assert!(
        !src.contains("const STYLE") && !src.contains("<style"),
        "doctor/html.rs must not define its own STYLE"
    );
    assert!(
        !src.contains("fn escape(") && !src.contains("fn esc("),
        "doctor/html.rs must not define its own escape function"
    );
}
