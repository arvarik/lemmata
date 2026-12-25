//! Acceptance, parity, edge-case, security, and size tests for P2 (`compare` standalone offline
//! HTML report page):
//! - `lemmata compare --paired ... --html-out <FILE> [--html-examples]`
//! - `lemmata compare ... --html-out <FILE> [--html-examples]` (Model Arena)

use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::process::{Command, Output};

use clap::Parser;
use lemmata::cli::{Cli, Commands, CompareCommand};
use lemmata::datasource::DataItem;
use lemmata::engine::compare_html::{
    ArenaHtmlOptions, CompareHtmlOptions, render_arena_html, render_paired_html,
    render_paired_reports_html,
};
use lemmata::engine::paired_eval::{ChangedAnswer, MAX_HTML_CHANGED_ANSWERS};
use lemmata::engine::{
    CalibrationMode, ClassifierConfig, ExperimentVerdict, ModelArenaEntry, ModelArenaReport,
    PairedExperimentConfig, PairedExperimentReport, PairedExperimentRunner,
};
use lemmata::model::{Checkpoint, DecisionResult, Question};
use lemmata::ui::html::{
    CSP_STATIC, fmt_count, fmt_ms, fmt_p_value, fmt_pct, fmt_pts_delta, fmt_pts_interval,
    fmt_score, fmt_score_delta, fmt_score_interval,
};
use serde_json::{Value, json};

#[path = "common/served.rs"]
mod served;
use served::serve;

const HOSTILE: &str = "\"><script>alert(1)</script><img src=x onerror=alert(2)> \
    \" onmouseover=\"x javascript:alert(1) 'y' &lt; </title></style></svg> \
    \x1b[31m\u{202e}\u{0}\u{fffe}\n# x";

/// Strict allowlist of HTML5 + SVG tags permitted in zero-JS report pages.
const TAGS: &str = "html head meta title style body header main footer h1 h2 h3 p div span \
    strong code pre bdi a section figure figcaption details summary ol ul li table thead tbody \
    tr th td wbr fieldset legend label input svg path polyline line circle rect text title";
/// Strict allowlist of HTML5 + SVG attributes (NO `on*`, NO `src`, NO `srcdoc`, NO `action`).
const ATTRIBUTES: &str = "lang charset http-equiv content name class id dir tabindex role \
    aria-label aria-labelledby aria-hidden scope data-label data-kind href style type value \
    checked viewBox width height rx d points x1 y1 x2 y2 cx cy r x y font-size text-anchor";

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
        let i = names.iter().position(|n| *n == name).expect(name);
        out.push(['&', '<', '>', '"', '\''][i]);
        out += rest;
    }
    out
}

/// Strictly parses a standalone zero-JS HTML report page as XML, checking tag/attribute allowlists,
/// unique IDs, resolved `#anchor` links, strict CSP, zero external URLs, zero control/BiDi chars,
/// SVG geometry bounds, and `< 2 MB` size limit.
fn validate_page(html: &str) -> Vec<Element> {
    assert!(
        html.len() < 2 * 1024 * 1024,
        "HTML page exceeds 2 MB: {} bytes",
        html.len()
    );
    assert!(!html.contains("<script"), "unexpected <script>");
    assert!(
        html.chars().all(|c| c == '\n' || !c.is_control()),
        "control char leaked into HTML"
    );
    for bidi in [
        '\u{202a}', '\u{202b}', '\u{202c}', '\u{202d}', '\u{202e}', '\u{2066}', '\u{2067}',
        '\u{2068}', '\u{2069}',
    ] {
        assert!(!html.contains(bidi), "BiDi override char leaked into HTML");
    }
    let mut rest = html.strip_prefix("<!DOCTYPE html>\n").expect("a doctype");
    let (mut out, mut open): (Vec<Element>, Vec<usize>) = Default::default();
    let mut ids = HashSet::new();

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
            if name == "id" {
                assert!(ids.insert(decoded.clone()), "duplicate HTML id: {decoded}");
            }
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

    let style = out.iter().find(|e| e.tag == "style").expect("style tag");
    for forbidden in [
        "url(",
        "@import",
        "@font-face",
        "http://",
        "https://",
        "box-shadow",
        "gradient(",
    ] {
        assert!(
            !style.text.contains(forbidden),
            "forbidden CSS token {forbidden}"
        );
    }
    assert!(
        out.iter().any(|e| e.get("content") == CSP_STATIC),
        "missing exact CSP_STATIC"
    );

    // Every internal fragment link resolves to an existing element ID on the page.
    for e in &out {
        if e.tag == "a" {
            let href = e.get("href");
            if let Some(target) = href.strip_prefix('#') {
                assert!(
                    ids.contains(target),
                    "dangling anchor link href=\"{href}\" (no matching id on page)"
                );
            }
        }
    }

    // SVG viewBox and accessibility checks.
    for (i, svg) in out.iter().enumerate().filter(|(_, e)| e.tag == "svg") {
        let decorative = svg.get("aria-hidden") == "true"
            || out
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
        for e in out.iter().filter(|e| e.parent == Some(i)) {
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
        }
    }

    // Never apply semantic red/green classes onto bare numeric delta cells.
    for e in &out {
        if e.tag == "td" && e.get("class").contains("delta-cell") {
            let cls = e.get("class");
            assert!(
                !cls.split_whitespace().any(|c| c == "good" || c == "bad"),
                "numeric delta-cell must stay neutral, got class={cls}"
            );
        }
    }

    out
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "lemmata_p2_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn write(&self, rel: &str, content: &str) -> PathBuf {
        let p = self.0.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(&p, content).unwrap();
        p
    }

    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_lemmata"))
            .args(args)
            .env("NO_COLOR", "1")
            .output()
            .expect("spawn lemmata binary")
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn plain_cfg() -> ClassifierConfig {
    let mut cfg = ClassifierConfig::with_checkpoint(Checkpoint::Multilingual);
    cfg.temperature = 1.0;
    cfg.temperature_by_options.clear();
    cfg
}

fn three_questions() -> BTreeMap<String, Question> {
    BTreeMap::from([
        (
            "department".to_string(),
            Question::new_choice(
                "Which team?",
                vec![
                    "billing".into(),
                    "technical".into(),
                    "account".into(),
                    "sales".into(),
                ],
            ),
        ),
        (
            "needs_human".to_string(),
            Question::new_noul("Does the customer ask for a human?"),
        ),
        (
            "urgency".to_string(),
            Question::new_score(
                "How urgent?",
                vec!["none".into(), "this week".into(), "now".into()],
            ),
        ),
    ])
}

/// Builds a deterministic paired experiment with `n` items, controlled base/candidate accuracy,
/// optional calibration split, and distinct user text containing `canary`.
fn build_synthetic_paired(
    n: usize,
    mode: CalibrationMode,
    canary: &str,
    base_right_fn: impl Fn(usize, usize) -> bool,
    cand_right_fn: impl Fn(usize, usize) -> bool,
) -> (PairedExperimentReport, Vec<DataItem>) {
    build_synthetic_paired_sharp(n, mode, canary, 1.4, 2.2, base_right_fn, cand_right_fn)
}

fn build_synthetic_paired_sharp(
    n: usize,
    mode: CalibrationMode,
    canary: &str,
    base_sharp: f64,
    cand_sharp: f64,
    base_right_fn: impl Fn(usize, usize) -> bool,
    cand_right_fn: impl Fn(usize, usize) -> bool,
) -> (PairedExperimentReport, Vec<DataItem>) {
    let questions = three_questions();
    let cfg = plain_cfg();
    let depts = ["billing", "technical", "account", "sales"];

    let make_items = |count: usize, prefix: &str| -> Vec<DataItem> {
        (0..count)
            .map(|i| {
                let d_idx = i % 4;
                let h_val = i % 2 == 0;
                let u_idx = i % 3;
                DataItem::new(
                    format!("{prefix}{i:04}"),
                    json!({"text": format!("{canary} ticket number {i} about {}", depts[d_idx])}),
                    "test",
                )
                .with_ground_truth(BTreeMap::from([
                    ("department".to_string(), json!(depts[d_idx])),
                    ("needs_human".to_string(), json!(h_val)),
                    ("urgency".to_string(), json!(u_idx)),
                ]))
            })
            .collect()
    };

    let make_results = |items: &[DataItem], right_fn: &dyn Fn(usize, usize) -> bool, sharp: f64| {
        items
            .iter()
            .enumerate()
            .map(|(i, item)| {
                let d_idx = i % 4;
                let h_idx = usize::from(i % 2 == 0);
                let u_idx = i % 3;
                let logits_for = |n_opt: usize, truth: usize, ok: bool| -> Vec<f64> {
                    let pick = if ok { truth } else { (truth + 1) % n_opt };
                    (0..n_opt)
                        .map(|k| if k == pick { sharp } else { -0.5 })
                        .collect()
                };
                let mut answers = BTreeMap::new();
                for (q_idx, (qid, q)) in questions.iter().enumerate() {
                    let (n_opt, truth) = match qid.as_str() {
                        "department" => (4, d_idx),
                        "needs_human" => (2, h_idx),
                        _ => (3, u_idx),
                    };
                    let z = logits_for(n_opt, truth, right_fn(i, q_idx));
                    answers.insert(qid.clone(), serve(&cfg, qid, q, &z, 1.0));
                }
                (
                    item.id.clone(),
                    DecisionResult {
                        model: "m".into(),
                        answers,
                        input_tokens: 16,
                        latency_ms: 12.5,
                    },
                )
            })
            .collect::<Vec<_>>()
    };

    let test_items = make_items(n, "T");
    let base_res = make_results(&test_items, &base_right_fn, base_sharp);
    let cand_res = make_results(&test_items, &cand_right_fn, cand_sharp);

    let cal_items = make_items(36, "C");
    let base_cal = make_results(&cal_items, &base_right_fn, base_sharp);
    let cand_cal = make_results(&cal_items, &cand_right_fn, cand_sharp);

    let exp_cfg = PairedExperimentConfig {
        calibration_mode: mode,
        bootstrap_samples: 200,
        permutations: 500,
        seed: 42,
        ..Default::default()
    };

    let cal_bundle = (mode != CalibrationMode::Raw).then_some((
        cal_items.as_slice(),
        base_cal.as_slice(),
        cand_cal.as_slice(),
    ));

    let report = PairedExperimentRunner::evaluate_precomputed_pair(
        &exp_cfg,
        "convaiinnovations/laya-multilingual",
        "convaiinnovations/laya-multilingual+ft:ft_laya_multi_34329045@v2:d10f83432740",
        &cfg,
        &cfg,
        &base_res,
        &cand_res,
        &test_items,
        cal_bundle,
        &questions,
    )
    .expect("evaluate precomputed pair");

    (report, test_items)
}

#[test]
fn cli_parses_html_out_and_requires_html_out_for_html_examples() {
    // Paired mode: --html-out alone
    let cli = Cli::try_parse_from([
        "lemmata",
        "compare",
        "--paired",
        "--candidate",
        "english",
        "--file",
        "test.jsonl",
        "--html-out",
        "compare.html",
    ])
    .expect("paired --html-out should parse");
    match cli.command {
        Commands::Compare(CompareCommand::Paired(args)) => {
            assert_eq!(args.html_out, Some(PathBuf::from("compare.html")));
            assert!(!args.html_examples);
        }
        other => panic!("expected CompareCommand::Paired, got {other:?}"),
    }

    // Paired mode: --html-out + --html-examples
    let cli = Cli::try_parse_from([
        "lemmata",
        "compare",
        "--paired",
        "--candidate",
        "english",
        "--file",
        "test.jsonl",
        "--html-out",
        "compare.html",
        "--html-examples",
    ])
    .expect("paired --html-out --html-examples should parse");
    match cli.command {
        Commands::Compare(CompareCommand::Paired(args)) => {
            assert_eq!(args.html_out, Some(PathBuf::from("compare.html")));
            assert!(args.html_examples);
        }
        other => panic!("expected CompareCommand::Paired, got {other:?}"),
    }

    // Paired mode: --html-examples WITHOUT --html-out must fail
    let err = Cli::try_parse_from([
        "lemmata",
        "compare",
        "--paired",
        "--candidate",
        "english",
        "--file",
        "test.jsonl",
        "--html-examples",
    ])
    .expect_err("--html-examples must require --html-out in paired mode");
    assert!(
        err.to_string().contains("--html-out"),
        "expected error mentioning --html-out, got: {err}"
    );

    // Arena mode: --html-out and --html-examples
    let cli = Cli::try_parse_from([
        "lemmata",
        "compare",
        "-c",
        "english,multilingual",
        "--file",
        "test.jsonl",
        "--html-out",
        "arena.html",
        "--html-examples",
    ])
    .expect("arena --html-out --html-examples should parse");
    match cli.command {
        Commands::Compare(CompareCommand::Arena(args)) => {
            assert_eq!(args.html_out, Some(PathBuf::from("arena.html")));
            assert!(args.html_examples);
        }
        other => panic!("expected CompareCommand::Arena, got {other:?}"),
    }

    // Arena mode: --html-examples WITHOUT --html-out must fail
    let err = Cli::try_parse_from([
        "lemmata",
        "compare",
        "-c",
        "english,multilingual",
        "--file",
        "test.jsonl",
        "--html-examples",
    ])
    .expect_err("--html-examples must require --html-out in arena mode");
    assert!(
        err.to_string().contains("--html-out"),
        "expected error mentioning --html-out, got: {err}"
    );
}

#[test]
fn paired_html_matches_json_parity_privacy_and_css_filter() {
    let canary = "SECRET_CUSTOMER_CANARY_98765";
    // Base gets 50% right; candidate fixes many and breaks 3 so both Broken and Fixed exist.
    let (report, _) = build_synthetic_paired(
        30,
        CalibrationMode::Both,
        canary,
        |i, q| (i + q) % 2 == 0,
        |i, q| !(i < 3 && q == 0) && (i >= 3 || (i + q) % 2 == 0),
    );
    assert_eq!(report.verdict, ExperimentVerdict::Promote);
    assert!(report.primary.overall_mcnemar.n01_fixed > 0);
    assert!(report.primary.overall_mcnemar.n10_broken > 0);

    let json_val: Value = serde_json::to_value(&report).expect("serialize report");

    let base_opts = CompareHtmlOptions {
        include_examples: false,
        test_path: Some(PathBuf::from("splits/test.jsonl")),
        cal_path: Some(PathBuf::from("splits/cal.jsonl")),
        cal_items: Some(36),
        schema_path: Some(PathBuf::from("schema.json")),
        base_arg: Some("multilingual".to_string()),
        candidate_args: vec!["runs/ft/artifacts".to_string()],
        calibration_mode: Some(CalibrationMode::Both),
        bootstrap_samples: Some(200),
        permutations: Some(500),
        alpha: Some(0.05),
        seed: Some(42),
        html_out_path: Some(PathBuf::from("compare.html")),
        ..Default::default()
    };

    // 1. Default privacy mode (include_examples = false): ZERO canary text anywhere
    let html_private = render_paired_html(&report, &base_opts);
    let elems_priv = validate_page(&html_private);
    assert!(
        !html_private.contains(canary),
        "private HTML must never embed user row text"
    );
    assert!(
        html_private.contains("Row text is omitted by default"),
        "private HTML must include privacy disclosure"
    );
    assert!(
        html_private.contains("--html-examples"),
        "private HTML must explain --html-examples"
    );
    // Should still show exact Broken and Fixed counts
    let p = &report.primary;
    assert!(html_private.contains(&format!(
        "<strong>{}</strong> fixed",
        fmt_count(p.overall_mcnemar.n01_fixed as u64)
    )));
    assert!(html_private.contains(&format!(
        "<strong>{}</strong> broken",
        fmt_count(p.overall_mcnemar.n10_broken as u64)
    )));
    // Verdict word with good class
    assert!(
        elems_priv
            .iter()
            .any(|e| e.tag == "span" && e.get("class") == "good" && e.text.contains("Promote.")),
        "expected green Promote. verdict word"
    );

    // 2. Examples mode (include_examples = true): pure-CSS :has() filter + dir="auto" + all changed rows
    let mut ex_opts = base_opts.clone();
    ex_opts.include_examples = true;
    let html_ex = render_paired_html(&report, &ex_opts);
    let elems_ex = validate_page(&html_ex);
    assert!(
        html_ex.contains(canary),
        "examples HTML must include changed user row text"
    );
    assert!(
        html_ex.contains("Includes row text from"),
        "examples HTML must include one-line disclosure reminder"
    );

    // Radio filter controls for broken / fixed / all
    let radios: Vec<&Element> = elems_ex
        .iter()
        .filter(|e| e.tag == "input" && e.get("type") == "radio" && e.get("name") == "chg")
        .collect();
    assert_eq!(radios.len(), 3, "expected 3 pure-CSS radio filter options");
    assert_eq!(radios[0].get("value"), "broken");
    assert_eq!(radios[1].get("value"), "fixed");
    assert_eq!(radios[2].get("value"), "all");
    assert!(
        radios[0].attributes.iter().any(|(k, _)| k == "checked"),
        "broken filter must be checked by default when regressions exist"
    );

    // Verify exact row counts for broken and fixed match McNemar
    let broken_rows = elems_ex
        .iter()
        .filter(|e| e.tag == "li" && e.get("data-kind") == "broken")
        .count();
    let fixed_rows = elems_ex
        .iter()
        .filter(|e| e.tag == "li" && e.get("data-kind") == "fixed")
        .count();
    assert_eq!(broken_rows, p.overall_mcnemar.n10_broken);
    assert_eq!(fixed_rows, p.overall_mcnemar.n01_fixed);
    // Every user text paragraph carries dir="auto"
    let text_ps: Vec<&Element> = elems_ex
        .iter()
        .filter(|e| e.tag == "p" && e.get("class") == "example-text")
        .collect();
    assert_eq!(text_ps.len(), broken_rows + fixed_rows);
    assert!(text_ps.iter().all(|p| p.get("dir") == "auto"));

    // Calibration SVG chart present (Base grey vs New blue)
    assert!(
        elems_ex
            .iter()
            .any(|e| e.tag == "svg" && e.get("class") == "chart"),
        "expected inline calibration/selective SVG chart"
    );

    // 3. Exact --json parity for EVERY headline, track, quality metric, flip count, and fingerprint
    let check_contains = |needle: &str, label: &str| {
        assert!(
            html_ex.contains(needle),
            "HTML missing JSON value for {label}: expected `{needle}`"
        );
    };
    let acc = &json_val["primary"]["accuracy"];
    check_contains(&fmt_pct(acc["base"].as_f64().unwrap()), "acc.base");
    check_contains(
        &fmt_pct(acc["candidate"].as_f64().unwrap()),
        "acc.candidate",
    );
    check_contains(&fmt_pts_delta(acc["delta"].as_f64().unwrap()), "acc.delta");
    check_contains(
        &fmt_pts_interval(
            acc["ci_low"].as_f64().unwrap(),
            acc["ci_high"].as_f64().unwrap(),
        ),
        "acc.ci",
    );
    for (qid, q) in json_val["primary"]["questions"].as_object().unwrap() {
        let qa = &q["accuracy"];
        check_contains(
            &fmt_pct(qa["base"].as_f64().unwrap()),
            &format!("{qid}.base"),
        );
        check_contains(
            &fmt_pct(qa["candidate"].as_f64().unwrap()),
            &format!("{qid}.candidate"),
        );
        check_contains(
            &fmt_pts_delta(qa["delta"].as_f64().unwrap()),
            &format!("{qid}.delta"),
        );
    }
    for key in ["macro_f1", "nll", "brier", "ece", "aurc", "score_mae"] {
        let m = &json_val["primary"][key];
        if m.is_object() {
            check_contains(
                &fmt_score(m["base"].as_f64().unwrap()),
                &format!("{key}.base"),
            );
            check_contains(
                &fmt_score(m["candidate"].as_f64().unwrap()),
                &format!("{key}.candidate"),
            );
            check_contains(
                &fmt_score_delta(m["delta"].as_f64().unwrap()),
                &format!("{key}.delta"),
            );
            check_contains(
                &fmt_score_interval(
                    m["ci_low"].as_f64().unwrap(),
                    m["ci_high"].as_f64().unwrap(),
                ),
                &format!("{key}.ci"),
            );
            check_contains(
                &fmt_p_value(m["p_perm"].as_f64().unwrap()),
                &format!("{key}.p"),
            );
        }
    }
    check_contains(
        json_val["provenance"]["test_state_merkle_sha256"]
            .as_str()
            .unwrap(),
        "merkle sha",
    );
    check_contains("Next:", "next footer");
    check_contains("lemmata serve", "next serve command");
}

#[test]
fn edge_cases_zero_changes_all_fixed_all_broken_1_row_77_labels_rtl_hostile_nan() {
    // 1. 0 changed answers (identical models -> Hold.)
    let (tie, _) = build_synthetic_paired_sharp(
        25,
        CalibrationMode::Raw,
        "tie text",
        1.4,
        1.4,
        |i, q| (i + q) % 2 == 0,
        |i, q| (i + q) % 2 == 0,
    );
    assert_eq!(tie.verdict, ExperimentVerdict::Inconclusive);
    assert_eq!(tie.primary.overall_mcnemar.discordant_pairs, 0);
    let html_tie = render_paired_html(
        &tie,
        &CompareHtmlOptions {
            include_examples: true,
            ..Default::default()
        },
    );
    validate_page(&html_tie);
    assert!(html_tie.contains("Hold."));
    assert!(html_tie.contains("No answers changed"));

    // 2. 100% fixed (0 broken)
    let (all_fixed, _) = build_synthetic_paired(
        25,
        CalibrationMode::Raw,
        "fixed text",
        |_, _| false,
        |_, _| true,
    );
    assert_eq!(all_fixed.primary.overall_mcnemar.n10_broken, 0);
    assert!(all_fixed.primary.overall_mcnemar.n01_fixed > 0);
    let html_fixed = render_paired_html(
        &all_fixed,
        &CompareHtmlOptions {
            include_examples: true,
            ..Default::default()
        },
    );
    let elems_fixed = validate_page(&html_fixed);
    assert_eq!(
        elems_fixed
            .iter()
            .filter(|e| e.tag == "li" && e.get("data-kind") == "fixed")
            .count(),
        all_fixed.primary.overall_mcnemar.n01_fixed
    );

    // 3. 100% broken (0 fixed -> Regress.)
    let (all_broken, _) = build_synthetic_paired(
        25,
        CalibrationMode::Raw,
        "broken text",
        |_, _| true,
        |_, _| false,
    );
    assert_eq!(all_broken.verdict, ExperimentVerdict::Regressed);
    assert_eq!(all_broken.primary.overall_mcnemar.n01_fixed, 0);
    let html_broken = render_paired_html(
        &all_broken,
        &CompareHtmlOptions {
            include_examples: true,
            ..Default::default()
        },
    );
    let elems_broken = validate_page(&html_broken);
    assert!(html_broken.contains("Regress."));
    assert_eq!(
        elems_broken
            .iter()
            .filter(|e| e.tag == "li" && e.get("data-kind") == "broken")
            .count(),
        all_broken.primary.overall_mcnemar.n10_broken
    );

    // 4. 1 row, 1 question, 77 labels, long names, RTL Arabic, and hostile XSS
    let labels_77: Vec<String> = (0..77)
        .map(|i| match i {
            0 => "بطاقة_الدفع_المتأخرة".to_string(),
            1 => format!("label_one_{HOSTILE}"),
            _ => format!("banking_category_long_identifier_{i:02}"),
        })
        .collect();
    let long_qid = "customer_support_intent_classification_primary_route_question";
    let questions = BTreeMap::from([(
        long_qid.to_string(),
        Question::new_choice("Classify banking intent", labels_77.clone()),
    )]);
    let cfg = plain_cfg();
    let item = DataItem::new(
        format!("RTL-01-{HOSTILE}"),
        json!({"text": format!("مرحبا، بطاقتي لا تعمل في المتجر منذ الأمس! order #99412 {HOSTILE}")}),
        "test",
    )
    .with_ground_truth(BTreeMap::from([(
        long_qid.to_string(),
        json!(labels_77[0]),
    )]));
    let z_base: Vec<f64> = (0..77).map(|i| if i == 1 { 2.0 } else { -1.0 }).collect();
    let z_cand: Vec<f64> = (0..77).map(|i| if i == 0 { 2.5 } else { -1.0 }).collect();
    let base_res = vec![(
        item.id.clone(),
        DecisionResult {
            model: "m".into(),
            answers: BTreeMap::from([(
                long_qid.to_string(),
                serve(&cfg, long_qid, &questions[long_qid], &z_base, 1.0),
            )]),
            input_tokens: 12,
            latency_ms: 10.0,
        },
    )];
    let cand_res = vec![(
        item.id.clone(),
        DecisionResult {
            model: "m".into(),
            answers: BTreeMap::from([(
                long_qid.to_string(),
                serve(&cfg, long_qid, &questions[long_qid], &z_cand, 1.0),
            )]),
            input_tokens: 12,
            latency_ms: 11.0,
        },
    )];
    let exp_cfg = PairedExperimentConfig {
        calibration_mode: CalibrationMode::Raw,
        bootstrap_samples: 50,
        permutations: 50,
        ..Default::default()
    };
    let mut edge_report = PairedExperimentRunner::evaluate_precomputed_pair(
        &exp_cfg,
        format!("org/very-long-baseline-model-checkpoint-name-for-edge-testing-{HOSTILE}"),
        format!("org/very-long-candidate-fine-tuned-adapter-checkpoint-name-{HOSTILE}"),
        &cfg,
        &cfg,
        &base_res,
        &cand_res,
        &[item],
        None,
        &questions,
    )
    .expect("1-row 77-label paired eval");
    // Inject NaN / ±Inf to verify graceful formatting and zero SVG NaN coordinates
    edge_report.primary.ece = Some(lemmata::engine::MetricDeltaCi {
        base: f64::NAN,
        candidate: f64::INFINITY,
        delta: f64::NEG_INFINITY,
        ci_low: f64::NAN,
        ci_high: f64::INFINITY,
        ci_method: "bca".into(),
        p_perm: f64::NAN,
        higher_is_better: false,
        units: 1,
    });
    let html_edge = render_paired_html(
        &edge_report,
        &CompareHtmlOptions {
            include_examples: true,
            test_path: Some(PathBuf::from(format!("splits/{HOSTILE}.jsonl"))),
            ..Default::default()
        },
    );
    let elems_edge = validate_page(&html_edge);
    assert!(
        html_edge.contains("مرحبا"),
        "Arabic user text should be preserved safely"
    );
    assert!(
        elems_edge
            .iter()
            .any(|e| e.tag == "p" && e.get("class") == "example-text" && e.get("dir") == "auto")
    );
    assert!(
        !html_edge.contains("<th scope=\"row\">All answers</th>"),
        "single-question compare should omit redundant All answers row"
    );
    assert!(
        !html_edge.contains("NaN") && !html_edge.contains("inf"),
        "non-finite values must never render as NaN/inf"
    );
}

#[test]
fn caps_changed_answers_at_500_rows_and_stays_under_2_mb() {
    let (mut report, _) = build_synthetic_paired(
        25,
        CalibrationMode::Raw,
        "base",
        |i, q| (i + q) % 2 == 0,
        |i, q| (i + q) % 2 == 1,
    );
    // Simulate 650 changed answers (60 broken + 590 fixed) capped at 500
    report.primary.overall_mcnemar.n10_broken = 60;
    report.primary.overall_mcnemar.n01_fixed = 590;
    report.primary.changed_answers_total = 650;
    report.primary.changed_answers = (0..MAX_HTML_CHANGED_ANSWERS)
        .map(|i| ChangedAnswer {
            item_id: format!("T{i:04}"),
            question_id: "department".to_string(),
            text: format!("Row {i}: {}", "hostile <script> & text ".repeat(12)),
            truth: "billing".to_string(),
            base_pred: if i < 60 { "billing" } else { "sales" }.to_string(),
            base_prob: 0.55,
            candidate_pred: if i < 60 { "sales" } else { "billing" }.to_string(),
            candidate_prob: 0.91,
            broken: i < 60,
        })
        .collect();

    let html = render_paired_html(
        &report,
        &CompareHtmlOptions {
            include_examples: true,
            test_path: Some(PathBuf::from("splits/test.jsonl")),
            ..Default::default()
        },
    );
    let elems = validate_page(&html);
    let rendered_rows = elems
        .iter()
        .filter(|e| e.tag == "li" && e.get("class").contains("example-row"))
        .count();
    assert_eq!(rendered_rows, 500);
    assert!(
        html.contains("Showing 500 of 650 changed answers (150 omitted)."),
        "expected explicit omission count in HTML"
    );
}

#[test]
fn multi_candidate_paired_and_arena_html_render_cleanly() {
    let (r1, _) = build_synthetic_paired(
        24,
        CalibrationMode::Raw,
        "cand1",
        |i, _| i % 2 == 0,
        |i, _| i % 4 != 0,
    );
    let (mut r2, _) = build_synthetic_paired(
        24,
        CalibrationMode::Raw,
        "cand2",
        |i, _| i % 2 == 0,
        |i, _| i % 2 == 0,
    );
    r2.candidate_label = "convaiinnovations/laya-multilingual+ft:ft_second@v2:deadbeef".to_string();
    let multi_html = render_paired_reports_html(
        &[r1, r2],
        &CompareHtmlOptions {
            include_examples: false,
            test_path: Some(PathBuf::from("splits/test.jsonl")),
            ..Default::default()
        },
    );
    validate_page(&multi_html);
    assert!(multi_html.contains("2 candidates"));

    let arena = ModelArenaReport {
        reference_model: "convaiinnovations/laya".to_string(),
        sample_count: 50,
        models: vec![
            ModelArenaEntry {
                checkpoint: "convaiinnovations/laya".to_string(),
                backbone: "ModernBERT-base".to_string(),
                params: "149M".to_string(),
                accuracy: Some(0.64),
                ece: Some(0.112),
                brier_score: Some(0.321),
                avg_latency_ms: 18.4,
                cold_load_ms: 310.0,
                speedup_vs_ref: 1.0,
                agreement_with_ref: Some(1.0),
                cohens_kappa: Some(1.0),
                mcnemar_chi2: 0.0,
                mcnemar_p: None,
                mcnemar_p_holm: None,
                significant_diff: false,
            },
            ModelArenaEntry {
                checkpoint: "convaiinnovations/laya-multilingual".to_string(),
                backbone: "mDeBERTa-v3".to_string(),
                params: "278M".to_string(),
                accuracy: Some(0.78),
                ece: Some(0.054),
                brier_score: Some(0.214),
                avg_latency_ms: 27.6,
                cold_load_ms: 420.0,
                speedup_vs_ref: 0.67,
                agreement_with_ref: Some(0.74),
                cohens_kappa: Some(0.61),
                mcnemar_chi2: 5.4,
                mcnemar_p: Some(0.012),
                mcnemar_p_holm: Some(0.012),
                significant_diff: true,
            },
        ],
        top_disagreements: Vec::new(),
        slice_matrix: None,
    };
    let arena_html = render_arena_html(
        &arena,
        &ArenaHtmlOptions {
            source_label: Some("splits/test.jsonl".to_string()),
            schema_path: Some(PathBuf::from("schema.json")),
            include_examples: false,
            html_out_path: Some(PathBuf::from("arena.html")),
        },
    );
    validate_page(&arena_html);
    assert!(arena_html.contains(&fmt_pct(0.78)));
    assert!(arena_html.contains(&fmt_pct(0.64)));
    assert!(arena_html.contains(&fmt_ms(27.6)));
    assert!(arena_html.contains("Next:"));
}

#[test]
fn cli_e2e_paired_and_arena_html_out_guards_and_pure_json() {
    let tmp = TempDir::new("cli_e2e");
    let schema = tmp.write(
        "schema.json",
        r#"{
          "topic": {
            "type": "choice",
            "instructions": "Which topic?",
            "criteria": {"billing": "money", "technical": "bugs"}
          }
        }"#,
    );
    let mut rows = String::new();
    for i in 0..24 {
        let label = if i % 2 == 0 { "billing" } else { "technical" };
        rows.push_str(&format!(
            "{{\"id\":\"item_{i}\",\"state\":{{\"text\":\"CANARY_E2E_TEXT item {i} about {label}\"}},\"ground_truth\":{{\"topic\":\"{label}\"}}}}\n"
        ));
    }
    let test_file = tmp.write("test.jsonl", &rows);
    let out_dir = tmp.0.join("existing_dir");
    std::fs::create_dir_all(&out_dir).unwrap();

    // 1. Reject existing directory upfront
    let bad_dir = tmp.run(&[
        "--backend",
        "mock",
        "compare",
        "--paired",
        "--base",
        "english",
        "--candidate",
        "multilingual",
        "--file",
        test_file.to_str().unwrap(),
        "--schema",
        schema.to_str().unwrap(),
        "--bootstrap-samples",
        "20",
        "--permutations",
        "20",
        "--html-out",
        out_dir.to_str().unwrap(),
    ]);
    assert!(!bad_dir.status.success(), "directory --html-out must fail");
    let stderr = String::from_utf8_lossy(&bad_dir.stderr);
    assert!(stderr.contains("directory"), "stderr: {stderr}");

    // 2. Reject clobbering input test file upfront
    let bad_clobber = tmp.run(&[
        "--backend",
        "mock",
        "compare",
        "--paired",
        "--base",
        "english",
        "--candidate",
        "multilingual",
        "--file",
        test_file.to_str().unwrap(),
        "--schema",
        schema.to_str().unwrap(),
        "--html-out",
        test_file.to_str().unwrap(),
    ]);
    assert!(
        !bad_clobber.status.success(),
        "clobbering input file must fail"
    );
    assert_eq!(std::fs::read_to_string(&test_file).unwrap(), rows);

    // 3. Reject clobbering --output with --html-out
    let same_out = tmp.0.join("same.out");
    let bad_same = tmp.run(&[
        "--backend",
        "mock",
        "compare",
        "--paired",
        "--base",
        "english",
        "--candidate",
        "multilingual",
        "--file",
        test_file.to_str().unwrap(),
        "--schema",
        schema.to_str().unwrap(),
        "--output",
        same_out.to_str().unwrap(),
        "--html-out",
        same_out.to_str().unwrap(),
    ]);
    assert!(
        !bad_same.status.success(),
        "--html-out == --output must fail"
    );

    // 4. Valid paired run with --json + --html-out (pure JSON stdout, privacy-safe HTML)
    let html_path = tmp.0.join("nested/compare.html");
    let ok = tmp.run(&[
        "--backend",
        "mock",
        "compare",
        "--paired",
        "--base",
        "english",
        "--candidate",
        "multilingual",
        "--file",
        test_file.to_str().unwrap(),
        "--schema",
        schema.to_str().unwrap(),
        "--bootstrap-samples",
        "40",
        "--permutations",
        "40",
        "--json",
        "--html-out",
        html_path.to_str().unwrap(),
    ]);
    assert!(
        ok.status.success(),
        "paired --json --html-out failed: {}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let parsed: Value =
        serde_json::from_slice(&ok.stdout).expect("--json stdout must be 100% pure JSON");
    assert!(parsed.get("verdict").is_some());
    let html = std::fs::read_to_string(&html_path).expect("html file written");
    validate_page(&html);
    assert!(
        !html.contains("CANARY_E2E_TEXT"),
        "default --html-out must omit user row text"
    );

    // 5. Valid arena run with --json + --html-out (and reject dir in arena mode)
    let arena_dir_err = tmp.run(&[
        "--backend",
        "mock",
        "compare",
        "-c",
        "english,multilingual",
        "--file",
        test_file.to_str().unwrap(),
        "--schema",
        schema.to_str().unwrap(),
        "--html-out",
        out_dir.to_str().unwrap(),
    ]);
    assert!(
        !arena_dir_err.status.success(),
        "arena directory --html-out must fail"
    );

    let arena_html = tmp.0.join("arena.html");
    let arena_ok = tmp.run(&[
        "--backend",
        "mock",
        "compare",
        "-c",
        "english,multilingual",
        "--file",
        test_file.to_str().unwrap(),
        "--schema",
        schema.to_str().unwrap(),
        "--json",
        "--html-out",
        arena_html.to_str().unwrap(),
    ]);
    assert!(
        arena_ok.status.success(),
        "arena --json --html-out failed: {}",
        String::from_utf8_lossy(&arena_ok.stderr)
    );
    let arena_json: Value =
        serde_json::from_slice(&arena_ok.stdout).expect("arena --json stdout must be pure JSON");
    assert!(arena_json.get("models").is_some());
    let arena_text = std::fs::read_to_string(&arena_html).expect("arena html written");
    validate_page(&arena_text);

    // 6. Atomic overwrite: running again over existing HTML replaces cleanly with no .tmp files
    let ok2 = tmp.run(&[
        "--backend",
        "mock",
        "compare",
        "--paired",
        "--base",
        "english",
        "--candidate",
        "multilingual",
        "--file",
        test_file.to_str().unwrap(),
        "--schema",
        schema.to_str().unwrap(),
        "--bootstrap-samples",
        "20",
        "--permutations",
        "20",
        "--html-out",
        html_path.to_str().unwrap(),
        "--html-examples",
    ]);
    assert!(ok2.status.success());
    let entries: Vec<String> = std::fs::read_dir(html_path.parent().unwrap())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        entries,
        vec!["compare.html".to_string()],
        "atomic replace must leave no stray temp files: {entries:?}"
    );
}

#[test]
fn grouped_conformal_warnings_and_all_verdicts_and_calibration_modes() {
    // PromoteWithCalibration + grouped conformal warnings (3 identical warnings -> 1 clean line)
    let (mut report, _) = build_synthetic_paired(
        30,
        CalibrationMode::Calibrated,
        "PROMOTE_CAL_CANARY",
        |i, q| (i + q) % 2 == 0,
        |_, _| true,
    );
    report.verdict = ExperimentVerdict::PromoteWithCalibration;
    report.provenance.warnings = vec![
        "Conformal sets: in the calibration data, 'department' has 47 labelled items in 16 groups (`leakage_group_id`), and alpha 0.05 takes at least 19. Each of its sets holds every label.".to_string(),
        "Conformal sets: in the calibration data, 'needs_human' has 47 labelled items in 16 groups (`leakage_group_id`), and alpha 0.05 takes at least 19. Each of its sets holds every label.".to_string(),
        "Conformal sets: in the calibration data, 'urgency' has 47 labelled items in 16 groups (`leakage_group_id`), and alpha 0.05 takes at least 19. Each of its sets holds every label.".to_string(),
    ];
    let html = render_paired_html(
        &report,
        &CompareHtmlOptions {
            include_examples: false,
            test_path: Some(PathBuf::from("splits/test.jsonl")),
            cal_path: Some(PathBuf::from("splits/cal.jsonl")),
            cal_items: Some(47),
            schema_path: Some(PathBuf::from("schema.json")),
            calibration_mode: Some(CalibrationMode::Calibrated),
            ..Default::default()
        },
    );
    let elems = validate_page(&html);
    assert!(
        elems.iter().any(|e| {
            e.tag == "span"
                && e.get("class") == "warn"
                && e.text.contains("Promote with calibration.")
        }),
        "expected warn Promote with calibration. verdict"
    );
    assert!(
        html.contains("Prediction sets of 3 questions are not reliable"),
        "3 identical conformal warnings should collapse into 1 grouped warning"
    );
    assert_eq!(
        elems
            .iter()
            .filter(|e| e.tag == "p" && e.get("class") == "warn-line")
            .count(),
        1,
        "expected exactly 1 grouped warn-line"
    );
    assert!(
        html.contains("lemmata calibrate"),
        "PromoteWithCalibration next step should suggest lemmata calibrate"
    );
    assert!(
        !html.contains("Uncalibrated (raw) comparison"),
        "CalibrationMode::Calibrated has no raw_comparison section"
    );
    assert!(
        !html.contains("PROMOTE_CAL_CANARY"),
        "private mode must omit user text even from top_regressions"
    );
}
