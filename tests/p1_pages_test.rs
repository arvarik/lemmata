//! Acceptance, parity, security, and size tests for P1 HTML pages:
//! - `lemmata eval --html-out <FILE> [--html-examples]` (and `--output *.html`)
//! - `lemmata defer fit --html-out <FILE> [--html-examples]`

use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::process::{Command, Output};

use clap::Parser;
use lemmata::cli::Cli;
use lemmata::datasource::DataItem;
use lemmata::engine::cascade::{
    DeferHtmlContext, DeferredExample, RISK_GRID, fit_grouped_samples, fit_samples,
    render_defer_html,
};
use lemmata::engine::{EvalEngine, EvalOptions, LayaClassifier};
use lemmata::model::{Checkpoint, DecisionAnswer, DecisionResult, Question, QuestionType};
use lemmata::ui::html::{
    CSP_STATIC, fmt_cost_usd, fmt_count, fmt_pct, fmt_pct_opt, fmt_score, fmt_score_opt,
};
use serde_json::{Value, json};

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
/// unique IDs, resolved `#anchor` links, strict CSP, zero external URLs, and SVG geometry bounds.
fn validate_page(html: &str) -> Vec<Element> {
    assert!(!html.contains("<script"), "unexpected <script>");
    assert!(
        html.chars().all(|c| c == '\n' || !c.is_control()),
        "control char leaked into HTML"
    );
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

    // Exact CSP and clean CSS (zero external URLs or boxes/gradients).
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
    out
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "lemmata_p1_{tag}_{}_{}",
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
            .current_dir(&self.0)
            .env("LEMMATA_BACKEND", "mock")
            .env("LEMMATA_CACHE_DIR", self.0.join("cache"))
            .output()
            .unwrap()
    }

    fn assert_no_tmp_files(&self) {
        for entry in std::fs::read_dir(&self.0).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            assert!(!name.contains(".tmp"), "stray temp file left: {name}");
        }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn choice_answer(probs: &[(&str, f64)]) -> DecisionAnswer {
    let probabilities: BTreeMap<String, f64> =
        probs.iter().map(|(l, p)| ((*l).to_string(), *p)).collect();
    let best = probs
        .iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .expect("at least one label");
    DecisionAnswer {
        qtype: QuestionType::Choice,
        choice: Some(best.0.to_string()),
        selected_labels: None,
        score: None,
        noul: None,
        confidence: best.1,
        act_probability: None,
        probabilities,
        abstained: None,
        abstain_prob: None,
        unbound: None,
        logits: None,
        evidence: None,
    }
}

type ProbSlice<'a> = &'a [(&'a str, f64)];
type ChoiceCase<'a> = (&'a str, &'a str, &'a str, ProbSlice<'a>);
type OwnedChoiceCase = (String, String, &'static str, Vec<(&'static str, f64)>);

fn make_choice_eval(
    question_id: &str,
    labels: &[&str],
    cases: &[ChoiceCase<'_>],
) -> (lemmata::engine::Evaluation, Vec<DataItem>) {
    let questions = BTreeMap::from([(
        question_id.to_string(),
        Question::new_choice(
            "Pick one.",
            labels.iter().map(|s| (*s).to_string()).collect(),
        ),
    )]);
    let mut items = Vec::with_capacity(cases.len());
    let mut results = Vec::with_capacity(cases.len());
    for (id, text, gold, probs) in cases {
        let item = DataItem::new(*id, json!({"text": text}), "splits/test.jsonl")
            .with_ground_truth(BTreeMap::from([(question_id.to_string(), json!(gold))]));
        let res = DecisionResult {
            model: "convaiinnovations/laya-multilingual+ft:ft_test@v2:abc123".to_string(),
            answers: BTreeMap::from([(question_id.to_string(), choice_answer(probs))]),
            input_tokens: 42,
            latency_ms: 28.1,
        };
        items.push(item);
        results.push(((*id).to_string(), res));
    }
    let classifier = LayaClassifier::with_checkpoint(Checkpoint::Multilingual);
    let engine = EvalEngine::new(
        &classifier,
        EvalOptions {
            bootstrap_samples: 0,
            ..EvalOptions::default()
        },
    );
    let evaluation = engine
        .evaluate_results(&items, &questions, &results)
        .unwrap();
    (evaluation, items)
}

#[test]
fn eval_cli_html_out_privacy_default_examples_and_json_parity() {
    let dir = TempDir::new("eval_cli");
    let schema = json!({
        "department": {
            "type": "choice",
            "instructions": "Which team should handle this?",
            "criteria": {
                "billing": "invoices, charges, refunds",
                "technical": "errors, outages, crashes",
                "sales": "quotes, plans, seats"
            }
        },
        "needs_human": {
            "type": "noul",
            "instructions": "Does the customer ask for a person?"
        }
    });
    dir.write("schema.json", &schema.to_string());

    let mut rows = String::new();
    let texts = [
        (
            "SECRET_TICKET_ALPHA invoice double charge billing refund",
            "billing",
            false,
        ),
        (
            "SECRET_TICKET_BETA outage server crash 502 error technical",
            "technical",
            true,
        ),
        (
            "SECRET_TICKET_GAMMA quote pricing seats sales enterprise",
            "sales",
            false,
        ),
        (
            "SECRET_TICKET_DELTA billing charge refund actually sales label",
            "sales",
            true,
        ),
        (
            "SECRET_TICKET_EPSILON crash error outage actually billing label",
            "billing",
            false,
        ),
        (
            "SECRET_TICKET_ZETA quotes plans seats actually technical label",
            "technical",
            true,
        ),
    ];
    for (i, (text, dept, human)) in texts.iter().enumerate() {
        let row = json!({
            "id": format!("T{:04}", i + 1),
            "state": {"text": text, "channel": "email"},
            "ground_truth": {"department": dept, "needs_human": human}
        });
        rows.push_str(&row.to_string());
        rows.push('\n');
    }
    dir.write("splits/test.jsonl", &rows);

    // 1. Default run (NO --html-examples) with --json AND --html-out:
    //    stdout must be clean JSON only; HTML must omit ALL user texts and keep mix-ups unlinked.
    let out = dir.run(&[
        "eval",
        "-c",
        "english",
        "-f",
        "splits/test.jsonl",
        "-s",
        "schema.json",
        "--json",
        "--html-out",
        "eval_private.html",
    ]);
    assert!(
        out.status.success(),
        "eval --html-out failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json_report: Value =
        serde_json::from_slice(&out.stdout).expect("stdout must be pure valid JSON");
    dir.assert_no_tmp_files();

    let private_html = std::fs::read_to_string(dir.0.join("eval_private.html")).unwrap();
    let elems = validate_page(&private_html);
    for (text, _, _) in &texts {
        let token = text.split_whitespace().next().unwrap();
        assert!(
            !private_html.contains(token),
            "user text {token} leaked when --html-examples was NOT passed!"
        );
    }
    assert!(
        private_html.contains("--html-examples"),
        "privacy note must name --html-examples"
    );
    assert!(
        !private_html.contains("href=\"#err-"),
        "mix-up cells must stay unlinked when --html-examples is omitted"
    );
    assert!(
        elems.iter().any(|e| e.tag == "footer"),
        "eval page must end with Next: footer"
    );
    // Every emitted command (Next: and --html-examples rerun) must parse with clap.
    for cmd_el in elems
        .iter()
        .filter(|e| e.tag == "code" && e.get("class") == "cmd")
    {
        let argv: Vec<&str> = cmd_el.text.split_whitespace().collect();
        Cli::try_parse_from(&argv).unwrap_or_else(|e| {
            panic!(
                "emitted eval command failed to parse: `{}`\n{e}",
                cmd_el.text
            )
        });
    }

    // JSON parity checks on overall & per-question metrics.
    let acc = json_report["accuracy"].as_f64().unwrap();
    assert!(private_html.contains(&fmt_pct(acc)), "accuracy mismatch");
    assert!(
        private_html.contains(&fmt_score_opt(json_report["macro_f1"].as_f64())),
        "macro_f1 mismatch"
    );
    assert!(
        private_html.contains(&fmt_score_opt(json_report["nll"].as_f64())),
        "nll mismatch"
    );
    assert!(
        private_html.contains(&fmt_score_opt(json_report["brier_score"].as_f64())),
        "brier mismatch"
    );
    assert!(
        private_html.contains(&fmt_score_opt(json_report["aurc"].as_f64())),
        "aurc mismatch"
    );
    for (qid, q) in json_report["questions"].as_object().unwrap() {
        assert!(
            private_html.contains(&fmt_pct_opt(q["accuracy"].as_f64())),
            "question {qid} accuracy mismatch"
        );
        assert!(
            private_html.contains(&fmt_score_opt(q["macro_f1"].as_f64())),
            "question {qid} macro_f1 mismatch"
        );
    }

    // 2. Run WITH --html-examples AND --output legacy.html to verify both flags work through the
    //    same renderer and embed wrong answers + mix-up links.
    let out2 = dir.run(&[
        "eval",
        "-c",
        "english",
        "-f",
        "splits/test.jsonl",
        "-s",
        "schema.json",
        "--html-out",
        "eval_examples.html",
        "--output",
        "legacy.html",
        "--html-examples",
    ]);
    assert!(
        out2.status.success(),
        "eval --html-examples failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    dir.assert_no_tmp_files();
    let ex_html = std::fs::read_to_string(dir.0.join("eval_examples.html")).unwrap();
    let legacy_html = std::fs::read_to_string(dir.0.join("legacy.html")).unwrap();
    let ex_elems = validate_page(&ex_html);
    validate_page(&legacy_html);

    assert!(
        ex_html.contains("Includes row text from"),
        "missing --html-examples inclusion banner"
    );
    assert!(
        ex_html.contains("SECRET_TICKET_"),
        "expected wrong-answer row text when --html-examples is enabled"
    );
    assert!(
        ex_html.contains("href=\"#err-"),
        "mix-up cells must link to #err-... when --html-examples is enabled"
    );
    // Every wrong-answer text paragraph must carry dir="auto".
    assert!(
        ex_elems
            .iter()
            .any(|e| e.tag == "p" && e.get("class") == "example-text" && e.get("dir") == "auto"),
        "wrong-answer text must carry dir=\"auto\""
    );
    assert!(
        legacy_html.contains("SECRET_TICKET_"),
        "--output *.html must go through the same P1 renderer with --html-examples"
    );
}

#[test]
fn eval_wrong_answers_sorted_most_confident_first_capped_at_500_and_under_2mb() {
    let labels = ["billing", "technical", "account", "sales"];
    let long_pad = "x".repeat(1500);
    let mut owned_cases: Vec<OwnedChoiceCase> = Vec::new();
    // 620 wrong answers with distinct confidences from 0.501 to 0.996 (plus 20 right answers).
    for i in 0..640usize {
        let id = format!("T{i:04}");
        let truth = labels[i % 4];
        if i < 20 {
            let text = format!("RIGHT_ITEM_{i} {long_pad}");
            let probs = labels
                .iter()
                .map(|&l| (l, if l == truth { 0.94 } else { 0.02 }))
                .collect();
            owned_cases.push((id, text, truth, probs));
        } else {
            let idx = i - 20;
            let pred = labels[(i + 1) % 4];
            let conf = 0.501 + (idx as f64 / 620.0) * 0.495;
            let rem = (1.0 - conf) / 3.0;
            let text = format!("WRONG_RANK_{idx:04} {long_pad}");
            let probs = labels
                .iter()
                .map(|&l| (l, if l == pred { conf } else { rem }))
                .collect();
            owned_cases.push((id, text, truth, probs));
        }
    }
    let refs: Vec<ChoiceCase<'_>> = owned_cases
        .iter()
        .map(|(id, t, g, p)| (id.as_str(), t.as_str(), *g, p.as_slice()))
        .collect();
    let (eval, items) = make_choice_eval("department", &labels, &refs);

    let html = eval
        .to_html_with_examples(
            Some(&items),
            Some("splits/test.jsonl"),
            None,
            Some("lemmata compare --paired --base multilingual --candidate runs/ft --file splits/test.jsonl --schema schema.json --html-out compare.html"),
        )
        .unwrap();

    // Must stay well under 2 MB even with 500 wrong answers from 1.5 KB texts!
    assert!(
        html.len() < 1_000_000,
        "500-row eval HTML too large: {} bytes",
        html.len()
    );
    let elems = validate_page(&html);

    // Exactly 500 wrong-answer rows total (4 visible + 496 folded).
    let wrong_rows: Vec<&Element> = elems
        .iter()
        .filter(|e| e.tag == "li" && e.get("class") == "example-row")
        .collect();
    assert_eq!(
        wrong_rows.len(),
        500,
        "must cap embedded wrong answers at 500"
    );

    // Must explicitly state how many were omitted (620 - 500 = 120).
    assert!(
        html.contains("500 of 620") && html.contains("120 omitted"),
        "must state exact omitted wrong-answer count"
    );

    // Most-confident mistake (idx 619, conf ~0.995) appears FIRST; lowest-confidence (idx 0..119) omitted.
    let first_text = elems
        .iter()
        .find(|e| e.tag == "p" && e.get("class") == "example-text")
        .unwrap();
    assert!(
        first_text.text.starts_with("WRONG_RANK_0619 "),
        "first mistake must be highest confidence, got: {}",
        first_text.text
    );
    assert!(
        !html.contains("WRONG_RANK_0000 "),
        "lowest-confidence mistake past cap 500 must be omitted"
    );
    assert!(
        !html.contains("RIGHT_ITEM_"),
        "correct answers must not appear in wrong-answer list"
    );

    // Verify top 4 are outside <details> and remaining 496 are inside <details>.
    let visible_list_pos = html
        .find("<section aria-labelledby=\"sec-wrong\">")
        .unwrap();
    let folded_pos = html.find("<div class=\"folded\">").unwrap();
    let visible_slice = &html[visible_list_pos..folded_pos];
    let visible_count = visible_slice.matches("<li class=\"example-row\"").count();
    assert_eq!(
        visible_count, 4,
        "only top 4 wrong answers should be visible outside <details>"
    );
    let folded_count = html[folded_pos..]
        .matches("<li class=\"example-row\"")
        .count();
    assert_eq!(
        folded_count, 496,
        "remaining 496 wrong answers must be folded inside <details>"
    );
}

#[test]
fn eval_handles_zero_wrong_answers_high_cardinality_and_hostile_rtl_text() {
    // 1. Zero wrong answers -> positive green state, even with --html-examples.
    let labels = ["billing", "sales"];
    let perfect_cases: Vec<ChoiceCase<'_>> = vec![
        (
            "T1",
            "Invoice refund",
            "billing",
            &[("billing", 0.95), ("sales", 0.05)],
        ),
        (
            "T2",
            "Pricing quote",
            "sales",
            &[("billing", 0.10), ("sales", 0.90)],
        ),
    ];
    let (perfect_eval, perfect_items) = make_choice_eval("department", &labels, &perfect_cases);
    let perfect_html = perfect_eval
        .to_html_with_examples(Some(&perfect_items), Some("splits/test.jsonl"), None, None)
        .unwrap();
    validate_page(&perfect_html);
    assert!(perfect_html.contains("No wrong answers on this split."));
    assert!(perfect_html.contains("class=\"good\""));
    assert!(!perfect_html.contains("Invoice refund"));
    // 0-error matrix must not tell users to click links or add --html-examples to link.
    assert!(!perfect_html.contains("Select a count to jump."));
    assert!(!perfect_html.contains("Add <code>--html-examples</code> to link."));
    // Single-question eval must omit duplicate `All answers` row.
    assert!(!perfect_html.contains(">All answers<"));

    // 2. Hostile + RTL Arabic text in wrong answers -> strictly escaped, dir="auto", safe links.
    let hostile_labels = [HOSTILE, "billing"];
    let rtl_text = format!("تم خصم الفاتورة مرتين {HOSTILE}");
    let hostile_cases: Vec<ChoiceCase<'_>> = vec![(
        HOSTILE,
        &rtl_text,
        HOSTILE,
        &[(HOSTILE, 0.15), ("billing", 0.85)],
    )];
    let (hostile_eval, hostile_items) = make_choice_eval(HOSTILE, &hostile_labels, &hostile_cases);
    let hostile_html = hostile_eval
        .to_html_with_examples(Some(&hostile_items), Some(HOSTILE), None, Some(HOSTILE))
        .unwrap();
    let elems = validate_page(&hostile_html);
    assert!(hostile_html.contains("تم خصم الفاتورة مرتين"));
    assert!(
        elems
            .iter()
            .any(|e| e.tag == "a" && e.get("href").starts_with("#err-")),
        "hostile mix-up cell must still produce a valid safe #err-... link"
    );

    // 3. > 10 labels -> top_mixup_pairs with working #err-... links + 0.0..1.0 hardest-labels track.
    let many_labels: Vec<String> = (0..12).map(|i| format!("intent_label_{i:02}")).collect();
    let many_refs: Vec<&str> = many_labels.iter().map(String::as_str).collect();
    let mut probs_storage: Vec<Vec<(&str, f64)>> = Vec::new();
    let mut text_storage: Vec<(String, String, &str)> = Vec::new();
    for i in 0..12 {
        let pred_idx = (i + 1) % 12;
        probs_storage.push(
            many_refs
                .iter()
                .enumerate()
                .map(|(j, &l)| (l, if j == pred_idx { 0.89 } else { 0.01 }))
                .collect(),
        );
        text_storage.push((
            format!("B{i:02}"),
            format!("Banking query {i}"),
            many_refs[i],
        ));
    }
    let many_cases: Vec<ChoiceCase<'_>> = text_storage
        .iter()
        .zip(&probs_storage)
        .map(|((id, txt, g), p)| (id.as_str(), txt.as_str(), *g, p.as_slice()))
        .collect();
    let (many_eval, many_items) = make_choice_eval("intent", &many_refs, &many_cases);
    let many_html = many_eval
        .to_html_with_examples(Some(&many_items), Some("banking.jsonl"), None, None)
        .unwrap();
    validate_page(&many_html);
    assert!(many_html.contains("Hardest labels (lowest F1)"));
    assert!(many_html.contains("0.25") && many_html.contains("0.75"));
    assert!(many_html.contains("href=\"#err-"));
    assert!(!many_html.contains("<table class=\"matrix\">"));
}

#[test]
fn defer_fit_cli_certified_uncertified_json_parity_and_examples() {
    let dir = TempDir::new("defer_cli");
    let schema = json!({
        "department": {
            "type": "choice",
            "instructions": "Which team?",
            "criteria": {
                "billing": "invoices, charges, refunds, payments",
                "technical": "errors, outages, crashes, bugs"
            }
        }
    });
    dir.write("schema.json", &schema.to_string());

    // 40 calibration items with varied keyword strength so mock risk spans multiple thresholds
    // (some confident/correct, some medium confidence, some ambiguous/wrong).
    let mut rows = String::new();
    for i in 0..40usize {
        let (text, dept) = match i % 4 {
            0 => (
                format!("DEFER_SECRET_{i:02} invoice refund charge payment billing billing"),
                "billing",
            ),
            1 => (
                format!("DEFER_SECRET_{i:02} error outage crash bug technical technical"),
                "technical",
            ),
            2 => (
                format!("DEFER_SECRET_{i:02} invoice question about service"),
                "billing",
            ),
            _ => (
                format!("DEFER_SECRET_{i:02} error billing crash invoice"),
                "technical",
            ),
        };
        let row = json!({
            "id": format!("C{i:03}"),
            "state": {"text": text},
            "ground_truth": {"department": dept}
        });
        rows.push_str(&row.to_string());
        rows.push('\n');
    }
    dir.write("splits/cal.jsonl", &rows);

    // 1. Certified fit with --json + --html-out (NO --html-examples)
    let out = dir.run(&[
        "defer",
        "fit",
        "-c",
        "english",
        "-v",
        "splits/cal.jsonl",
        "-s",
        "schema.json",
        "--target-accuracy",
        "0.20",
        "--confidence",
        "0.95",
        "--export-policy",
        "policy.json",
        "--json",
        "--html-out",
        "defer_cert.html",
        "--no-ledger",
    ]);
    assert!(
        out.status.success(),
        "defer fit failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let fit_json: Value =
        serde_json::from_slice(&out.stdout).expect("defer fit --json stdout must be pure JSON");
    dir.assert_no_tmp_files();

    let cert_html = std::fs::read_to_string(dir.0.join("defer_cert.html")).unwrap();
    let elems = validate_page(&cert_html);

    assert!(cert_html.contains("Certified.") || cert_html.contains("Certified at full coverage."));
    // Raw provenance hash (`@v2:...`) must stay folded in Settings and fingerprints, never in header.
    let header_end = cert_html.find("</header>").unwrap();
    assert!(
        !cert_html[..header_end].contains("@v2:"),
        "raw provenance id must stay in Settings and fingerprints, not header"
    );
    assert!(cert_html.contains("class=\"good\""));
    assert!(cert_html.contains("class=\"ref-line\""));
    assert!(cert_html.contains("class=\"halo-new\""));
    assert!(cert_html.contains("class=\"bound-new\""));
    assert!(cert_html.contains("Risk limit"));
    assert!(cert_html.contains("S2 / 1k"));
    assert!(cert_html.contains("Maximum predicted error allowed before deferring."));
    assert!(cert_html.contains("Expected fallback cost per 1,000 items"));
    assert!(cert_html.contains("lemmata defer run "));
    assert!(cert_html.contains("policy.json"));
    assert!(
        !cert_html.contains("DEFER_SECRET_"),
        "user text leaked without --html-examples"
    );

    // Chosen policy row uses dot-new; alternative operating points must use grey dot-base, NEVER dot-new.
    let key_points_start = cert_html
        .find("aria-label=\"Operating points table\"")
        .expect("Key operating points table");
    let key_points_end = cert_html[key_points_start..].find("</table>").unwrap() + key_points_start;
    let key_points_tbody = cert_html[key_points_start..key_points_end]
        .split("<tbody>")
        .nth(1)
        .expect("tbody in Operating points table");
    assert_eq!(
        key_points_tbody.matches("class=\"dot-new\"").count(),
        1,
        "only the chosen operating point may be blue (dot-new)"
    );
    assert!(
        key_points_tbody.matches("class=\"dot-base\"").count() >= 1,
        "alternative operating points must use grey dot-base"
    );

    // Bonferroni alpha belongs in Settings and fingerprints, NOT as a 4-decimal in the main body.
    let folded_idx = cert_html.find("<div class=\"folded\">").unwrap();
    assert!(
        !cert_html[..folded_idx].contains("0.0025"),
        "Bonferroni alpha must be folded in Settings and fingerprints, not main body"
    );
    assert!(cert_html[folded_idx..].contains("0.0025"));

    // JSON parity across all 20 thresholds + chosen policy.
    let points = fit_json["points"].as_array().unwrap();
    assert_eq!(points.len(), RISK_GRID.len());
    for pt in points {
        assert!(cert_html.contains(&fmt_score(pt["threshold"].as_f64().unwrap())));
        assert!(cert_html.contains(&fmt_pct(pt["coverage"].as_f64().unwrap())));
        assert!(cert_html.contains(&fmt_pct(pt["accuracy_lower_bound"].as_f64().unwrap())));
        assert!(cert_html.contains(&fmt_cost_usd(
            pt["deferral_cost_per_1000"].as_f64().unwrap()
        )));
        assert!(cert_html.contains(&fmt_count(pt["kept"].as_u64().unwrap())));
    }
    let pol = &fit_json["policy"];
    assert!(cert_html.contains(&fmt_pct(pol["kept_accuracy"].as_f64().unwrap())));
    assert!(cert_html.contains(&fmt_pct(pol["accuracy_lower_bound"].as_f64().unwrap())));
    assert!(elems.iter().any(|e| e.tag == "footer"));
    for cmd_el in elems
        .iter()
        .filter(|e| e.tag == "code" && e.get("class") == "cmd")
    {
        let argv: Vec<&str> = cmd_el.text.split_whitespace().collect();
        Cli::try_parse_from(&argv).unwrap_or_else(|e| {
            panic!(
                "emitted defer command failed to parse: `{}`\n{e}",
                cmd_el.text
            )
        });
    }

    // Refuse overwriting an input file with --html-out.
    let overwrite = dir.run(&[
        "defer",
        "fit",
        "-c",
        "english",
        "-v",
        "splits/cal.jsonl",
        "-s",
        "schema.json",
        "--html-out",
        "splits/cal.jsonl",
        "--no-ledger",
    ]);
    assert!(
        !overwrite.status.success(),
        "--html-out must refuse to overwrite --val-data"
    );
    assert!(
        String::from_utf8_lossy(&overwrite.stderr).contains("would replace"),
        "expected input-overwrite error"
    );

    // 2. Uncertified fit (--target-accuracy 0.999) exits non-zero, yet STILL writes honest HTML!
    let out_uncert = dir.run(&[
        "defer",
        "fit",
        "-c",
        "english",
        "-v",
        "splits/cal.jsonl",
        "-s",
        "schema.json",
        "--target-accuracy",
        "0.999",
        "--confidence",
        "0.95",
        "--html-out",
        "defer_uncert.html",
        "--html-examples",
        "--no-ledger",
    ]);
    assert!(
        !out_uncert.status.success(),
        "expected uncertified fit to exit non-zero"
    );
    dir.assert_no_tmp_files();
    let uncert_html = std::fs::read_to_string(dir.0.join("defer_uncert.html")).unwrap();
    validate_page(&uncert_html);
    assert!(uncert_html.contains("No threshold certified."));
    assert!(uncert_html.contains("class=\"bad\""));
    assert!(
        uncert_html.contains("--target-accuracy ")
            && !uncert_html.contains("--target-accuracy 0.999"),
        "uncertified Next: command must suggest a strictly lower --target-accuracy"
    );
    assert!(
        uncert_html.contains("DEFER_SECRET_"),
        "uncertified fit with --html-examples should show deferred examples"
    );
    let u_start = uncert_html
        .find("aria-label=\"Operating points table\"")
        .unwrap();
    let u_end = uncert_html[u_start..].find("</table>").unwrap() + u_start;
    assert_eq!(
        uncert_html[u_start..u_end]
            .matches("class=\"dot-new\"")
            .count(),
        0,
        "uncertified operating points table must not mark any row blue (dot-new)"
    );
}

#[test]
fn defer_html_handles_abstain_groups_hostile_text_and_500_row_cap() {
    // Grouped samples with abstentions (infinite risk), partial coverage, and > 500 deferred items.
    let mut samples: Vec<(usize, f64, bool)> = Vec::new();
    for g in 0..300usize {
        samples.push((g, 0.02, true));
        samples.push((g, 0.03, true));
    }
    for g in 300..580usize {
        // High-risk items that will be deferred.
        samples.push((g, 0.65, false));
        samples.push((g, 0.70, false));
    }
    for g in 580..600usize {
        // Abstained items (infinite risk).
        samples.push((g, f64::INFINITY, false));
    }
    let fit = fit_grouped_samples(&samples, 0.90, 0.95, 0.005, "convaiinnovations/laya+ft:abc");
    assert!(fit.policy.is_some());
    assert!(fit.abstain_rate > 0.0);
    assert_eq!(fit.labelled_groups, Some(600));

    let long_pad = "z".repeat(1200);
    let mut examples: Vec<DeferredExample> = Vec::new();
    for i in 0..580usize {
        examples.push(DeferredExample {
            item_id: format!("D{i:04}"),
            text: if i == 0 {
                format!("ARABIC_AND_HOSTILE تم الرفض {HOSTILE}")
            } else {
                format!("DEFERRED_ROW_{i:04} {long_pad}")
            },
            risk: if i < 20 {
                f64::INFINITY
            } else {
                0.55 + (i as f64 / 1000.0)
            },
            abstained: i < 20,
            correct: false,
            reason: if i == 0 {
                HOSTILE.to_string()
            } else {
                "department: billing 35.0 %".to_string()
            },
        });
    }
    let ctx = DeferHtmlContext {
        checkpoint: format!("convaiinnovations/laya-multilingual+ft:{HOSTILE}"),
        questions: vec!["department".to_string(), HOSTILE.to_string()],
        val_data: "splits/cal.jsonl".to_string(),
        val_data_sha256: Some("deadbeef".repeat(8)),
        target_accuracy: 0.90,
        confidence: 0.95,
        system2_cost: 0.005,
        include_examples: true,
        deferred_examples: examples,
        rerun_cmd: None,
        next_cmd: Some(
            "lemmata defer run -c multilingual --policy policy.json -f splits/test.jsonl -s schema.json"
                .to_string(),
        ),
    };
    let html = render_defer_html(&fit, &ctx);
    assert!(
        html.len() < 1_000_000,
        "500-row defer HTML too large: {} bytes",
        html.len()
    );
    let elems = validate_page(&html);

    let row_count = elems
        .iter()
        .filter(|e| e.tag == "li" && e.get("class") == "example-row")
        .count();
    assert_eq!(row_count, 500, "deferred examples must be capped at 500");
    assert!(
        html.contains("500 of 580") && html.contains("80 omitted"),
        "must state exact omitted deferred count"
    );
    assert!(html.contains("ARABIC_AND_HOSTILE تم الرفض"));
    assert!(html.contains(&fmt_pct(fit.abstain_rate).replace(" %", "\u{00A0}%")));
    assert!(html.contains("600 groups"));

    // Also test a small all-abstained edge case (0 kept items across all thresholds).
    let empty_fit = fit_samples(&[(f64::INFINITY, false); 5], 0.90, 0.95, 0.005, "english");
    let empty_ctx = DeferHtmlContext {
        checkpoint: "english".to_string(),
        questions: vec!["dept".to_string()],
        val_data: "cal.jsonl".to_string(),
        val_data_sha256: None,
        target_accuracy: 0.90,
        confidence: 0.95,
        system2_cost: 0.005,
        include_examples: false,
        deferred_examples: Vec::new(),
        rerun_cmd: Some(
            "lemmata defer fit -c english -v cal.jsonl -s schema.json --html-out defer.html --html-examples"
                .to_string(),
        ),
        next_cmd: None,
    };
    let empty_html = render_defer_html(&empty_fit, &empty_ctx);
    validate_page(&empty_html);
    assert!(empty_html.contains("No threshold certified."));
}

#[test]
fn defer_large_split_near_full_coverage_nan_guards_and_boundary_cli_targets() {
    // 1. 2,499/2,500 kept (coverage 0.9996, 1 deferred item) must NOT claim full coverage or
    //    "No items deferred", and must preserve the --html-examples rerun command.
    let mut samples = vec![(0.05, true); 2499];
    samples.push((0.95, false));
    let fit = fit_samples(&samples, 0.9975, 0.95, 0.005, "english");
    let pol = fit.policy.as_ref().expect("2499/2500 certifies at 0.9975");
    assert!(pol.coverage > 0.9995 && pol.coverage < 1.0);
    let ctx = DeferHtmlContext {
        checkpoint: "english".to_string(),
        questions: vec!["dept".to_string()],
        val_data: "splits/cal.jsonl".to_string(),
        val_data_sha256: None,
        target_accuracy: 0.9975,
        confidence: 0.95,
        system2_cost: 0.005,
        include_examples: false,
        deferred_examples: Vec::new(),
        rerun_cmd: Some(
            "lemmata defer fit -c english --val-data splits/cal.jsonl --schema schema.json --html-out defer.html --html-examples"
                .to_string(),
        ),
        next_cmd: None,
    };
    let html = render_defer_html(&fit, &ctx);
    validate_page(&html);
    assert!(
        !html.contains("Certified at full coverage."),
        "2499/2500 kept must not claim full coverage"
    );
    assert!(
        !html.contains("No items deferred"),
        "2499/2500 kept must not claim no items deferred"
    );
    assert!(
        html.contains("&lt;\u{00A0}0.1\u{00A0}%"),
        "tiny non-zero deferral rate must render as < 0.1 %"
    );
    assert!(html.contains("--html-examples"));

    // 2. Non-finite floats (NaN/Inf) and tiny alpha (< 1e-4) in render_defer_html & eval HTML.
    let mut nan_fit = fit.clone();
    nan_fit.alpha = f64::NAN;
    nan_fit.abstain_rate = f64::INFINITY;
    if let Some(p) = nan_fit.points.first_mut() {
        p.coverage = f64::NAN;
        p.kept_accuracy = Some(f64::INFINITY);
        p.accuracy_lower_bound = f64::NAN;
        p.deferral_cost_per_1000 = f64::INFINITY;
    }
    let nan_ctx = DeferHtmlContext {
        target_accuracy: f64::NAN,
        confidence: f64::INFINITY,
        system2_cost: f64::NAN,
        ..ctx.clone()
    };
    let nan_html = render_defer_html(&nan_fit, &nan_ctx);
    validate_page(&nan_html);
    assert!(!nan_html.contains("NaN") && !nan_html.contains("inf"));

    let mut tiny_alpha_fit = fit.clone();
    tiny_alpha_fit.alpha = 5e-6;
    let tiny_html = render_defer_html(&tiny_alpha_fit, &ctx);
    validate_page(&tiny_html);
    assert!(
        tiny_html.contains("5.00e-6") && !tiny_html.contains("alpha 0.0000"),
        "tiny alpha must not round to 0.0000"
    );

    let labels = ["billing", "sales"];
    let cases: Vec<ChoiceCase<'_>> = vec![(
        "T1",
        "Invoice refund",
        "billing",
        &[("billing", 0.2), ("sales", 0.8)],
    )];
    let (mut eval, items) = make_choice_eval("department", &labels, &cases);
    if let Some(bin) = eval.report.reliability.first_mut() {
        bin.count = 10;
        bin.low = f64::NAN;
        bin.high = f64::INFINITY;
        bin.mean_confidence = Some(f64::NAN);
        bin.accuracy = Some(f64::INFINITY);
    }
    if let Some(lat) = eval.report.latency.as_mut() {
        lat.p50_ms = f64::NAN;
    }
    let eval_nan_html = eval
        .to_html_with_examples(Some(&items), Some("splits/test.jsonl"), None, None)
        .unwrap();
    validate_page(&eval_nan_html);
    assert!(!eval_nan_html.contains("NaN") && !eval_nan_html.contains("inf"));

    // 3. Boundary CLI targets: 0.9995 stays valid (not rounded to 1.000) and 0.08 suggests < 0.08.
    let dir = TempDir::new("defer_boundary");
    let schema = json!({
        "department": {
            "type": "choice",
            "instructions": "Which team?",
            "criteria": {"billing": "invoices", "technical": "errors"}
        }
    });
    dir.write("schema.json", &schema.to_string());
    dir.write(
        "cal.jsonl",
        "{\"id\":\"C1\",\"state\":{\"text\":\"invoice\"},\"ground_truth\":{\"department\":\"billing\"}}\n\
         {\"id\":\"C2\",\"state\":{\"text\":\"error\"},\"ground_truth\":{\"department\":\"technical\"}}\n",
    );

    let out_hi = dir.run(&[
        "defer",
        "fit",
        "-c",
        "english",
        "-v",
        "cal.jsonl",
        "-s",
        "schema.json",
        "--target-accuracy",
        "0.9995",
        "--confidence",
        "0.9995",
        "--html-out",
        "hi.html",
        "--no-ledger",
    ]);
    assert!(!out_hi.status.success());
    let hi_html = std::fs::read_to_string(dir.0.join("hi.html")).unwrap();
    validate_page(&hi_html);
    assert!(
        hi_html.contains("--target-accuracy 0.9995") && hi_html.contains("--confidence 0.9995"),
        "rerun command must not round 0.9995 to invalid 1.000"
    );

    let out_lo = dir.run(&[
        "defer",
        "fit",
        "-c",
        "english",
        "-v",
        "cal.jsonl",
        "-s",
        "schema.json",
        "--target-accuracy",
        "0.08",
        "--confidence",
        "0.95",
        "--html-out",
        "lo.html",
        "--no-ledger",
    ]);
    assert!(!out_lo.status.success());
    let lo_html = std::fs::read_to_string(dir.0.join("lo.html")).unwrap();
    let elems = validate_page(&lo_html);
    let next_cmd = elems
        .iter()
        .rfind(|e| e.tag == "code" && e.get("class") == "cmd")
        .unwrap();
    let suggested: f64 = next_cmd
        .text
        .split_whitespace()
        .skip_while(|&tok| tok != "--target-accuracy")
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    assert!(
        suggested > 0.0 && suggested < 0.08,
        "uncertified Next: at target 0.08 must suggest 0 < target < 0.08, got {suggested}"
    );

    // 4. Quarter-tick exact formatting (`0.0, 0.25, 0.5, 0.75, 1.0`), aligned 460x216 charts on
    //    defer, no complement duplication in partial-coverage certified headline, and 1-question
    //    `All numbers` deduplication without `Used threshold` caption echo.
    let partial_samples: Vec<(f64, bool)> = (0..100)
        .map(|i| {
            let risk = (i as f64 + 0.5) / 100.0;
            (risk, i < 85)
        })
        .collect();
    let partial_fit = fit_samples(&partial_samples, 0.70, 0.95, 0.005, "english");
    assert!(partial_fit.policy.is_some());
    let partial_html = render_defer_html(&partial_fit, &ctx);
    validate_page(&partial_html);
    for tick in [">0.0<", ">0.25<", ">0.5<", ">0.75<", ">1.0<"] {
        assert!(
            partial_html.contains(tick),
            "defer risk-limit axis must emit exact quarter tick {tick}"
        );
    }
    assert!(
        !partial_html.contains(">0.2<") && !partial_html.contains(">0.8<"),
        "defer risk-limit axis must not misround 0.25/0.75 to 0.2/0.8"
    );
    assert!(
        partial_html.contains("Share answered alone") && partial_html.contains("Risk limit"),
        "both paired defer charts must carry X-axis titles"
    );
    assert!(
        partial_html.matches("viewBox=\"0 0 460 216\"").count() == 2,
        "paired defer charts must share identical 460x216 geometry"
    );
    assert!(
        !partial_html.contains("and defers "),
        "partial-coverage certified headline must not duplicate the complement"
    );
    assert!(
        partial_html.contains(".example-row:last-child { border-bottom: 0; }"),
        "stylesheet must collapse the double hairline before <details>"
    );

    let (one_q_eval, _) = make_choice_eval(
        "only_question",
        &["alpha", "beta"],
        &[
            (
                "Q1",
                "Alpha text",
                "alpha",
                &[("alpha", 0.95), ("beta", 0.05)],
            ),
            (
                "Q2",
                "Beta text",
                "beta",
                &[("alpha", 0.08), ("beta", 0.92)],
            ),
        ],
    );
    let one_q_html = one_q_eval
        .to_html_with_examples(None, Some("cal.jsonl"), None, None)
        .unwrap();
    validate_page(&one_q_html);
    assert!(
        !one_q_html.contains(">all<") && !one_q_html.contains("only_question · alpha"),
        "1-question All numbers must omit duplicate `all` row and repeated question prefix"
    );
    assert!(
        !one_q_html.contains("Used threshold "),
        "Binary thresholds ROC caption must not duplicate the thresholds table"
    );

    // 5. Paired eval chart 0..100 % gridlines share identical top=14/bottom=173, track scale
    //    headers anchor at exact 2.5/26.25/50/73.75/97.5 % tick coordinates, print summary
    //    specificity matches compact pages, and numeric predictions parenthesize confidence.
    assert!(
        one_q_html.contains("viewBox=\"0 0 460 230\"")
            && one_q_html.contains("viewBox=\"0 0 460 198\""),
        "reliability_chart (460x230) and selective_accuracy_chart (460x198) must align 0..100 %"
    );
    assert!(
        one_q_html.contains("left: 26.25%; transform: translateX(-50%);")
            && one_q_html.contains("left: 50%; transform: translateX(-50%);")
            && one_q_html.contains("left: 73.75%; transform: translateX(-50%);"),
        "track scale headers must anchor directly on SVG tick coordinates"
    );
    assert!(
        one_q_html.contains("summary, body.compact summary {"),
        "print summary padding must match across compact and non-compact pages"
    );
    let long_sentence = format!(
        "This ticket ends cleanly right at the cutoff sentence in Nantes. {}",
        "extra words ".repeat(20)
    );
    let (num_eval, num_items) = make_choice_eval(
        "urgency",
        &["0", "1", "2"],
        &[(
            "N1",
            &long_sentence,
            "2",
            &[("0", 0.05), ("1", 0.672), ("2", 0.278)],
        )],
    );
    let num_html = num_eval
        .to_html_with_examples(Some(&num_items), Some("cal.jsonl"), None, None)
        .unwrap();
    validate_page(&num_html);
    assert!(
        num_html.contains("1 (67.2\u{00A0}%)"),
        "numeric prediction must separate label and confidence cleanly"
    );
    assert!(
        !num_html.contains(".…") && !num_html.contains("...."),
        "truncation must not emit double-period ellipsis"
    );
}

#[test]
fn p1_renderers_reuse_unified_html_kit_exclusively() {
    for path in ["src/engine/eval/html.rs", "src/engine/cascade.rs"] {
        let src = std::fs::read_to_string(path).unwrap();
        assert!(
            !src.contains("const STYLE") && !src.contains("<style>"),
            "{path} must not define its own CSS/STYLE"
        );
        assert!(
            !src.contains("fn escape(") && !src.contains("fn esc("),
            "{path} must not define a second escape function"
        );
    }
}
