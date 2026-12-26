//! Tests for `lemmata climb board --html-out` (P3).
//!
//! Validates CLI wiring, exact `--json` parity, Pareto scatter, validation curves,
//! multi-seed spread strip, learning curve over training rows, frameless runs table,
//! folded `<details>`, real `Next:` commands, privacy-safe `--html-examples`,
//! strict CSP/XML/SVG/hostile-text security, atomic writes, and `< 2 MB` size limit.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use clap::Parser as _;
use lemmata::cli::Cli;
use lemmata::engine::climb::{ChampionSlices, ClimbPlan};
use lemmata::engine::climb_html::{ClimbBoardHtmlOptions, render_board_html};
use lemmata::engine::ledger::{
    self, Constraint, LedgerCascade, LedgerMetrics, LedgerRecord, LedgerTraining, Metric, Rates,
};
use lemmata::engine::slicing::SliceMetricEntry;
use lemmata::ui::html::CSP_STATIC;
use serde_json::{Value, json};

const HOSTILE: &str = "\"><script>alert(1)</script><img src=x onerror=alert(2)> \
    \" onmouseover=\"x javascript:alert(1) 'y' &lt; </title></style></svg> \
    \x1b[31m\u{202e}\u{0}\u{fffe}\n# x";

/// Strict allowlist of HTML5 + SVG tags permitted in zero-JS static report pages.
const TAGS: &str = "html head meta title style body header main footer h1 h2 h3 p div span \
    strong code pre bdi a section figure figcaption details summary ol ul li table thead tbody \
    tr th td wbr fieldset legend label input svg path polyline line circle rect text title";
/// Strict allowlist of HTML5 + SVG attributes (zero `on*`, zero `src`, zero arbitrary `style`).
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

fn text_width(s: &str) -> f64 {
    s.chars()
        .map(|c| match c {
            '\u{1100}'.. => 12.0,
            'A'..='Z' => 7.5,
            _ => 5.5,
        })
        .sum()
}

fn check_html_security_and_svg(html: &str) -> Vec<Element> {
    assert!(!html.contains("<script"), "unexpected <script>");
    assert!(
        !html.contains("http://") && !html.contains("https://"),
        "unexpected external URL in static HTML"
    );
    let page = parse_strict_xml(html);
    let style = page.iter().find(|e| e.tag == "style").expect("style tag");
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
    // Only one <style> block (from crate::ui::html::STYLE).
    assert_eq!(
        page.iter().filter(|e| e.tag == "style").count(),
        1,
        "must have exactly one STYLE block"
    );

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
            for attr in ["d", "points"] {
                for pair in e.numbers(attr).chunks(2) {
                    assert!(
                        inside(pair[0], size[2]) && inside(pair[1], size[3]),
                        "{e:?}"
                    );
                }
            }
            if e.tag == "text" {
                let x = e.numbers("x")[0];
                let y = e.numbers("y")[0];
                let w = text_width(&e.text);
                let anchor = e.get("text-anchor");
                let cls = e.get("class");
                let lx = if anchor == "end" || cls.split(' ').any(|c| c == "e") {
                    x - w
                } else if anchor == "middle" || cls.split(' ').any(|c| c == "m") {
                    x - w / 2.0
                } else {
                    x
                };
                let area = [lx, y - 9.0, lx + w, y + 1.0];
                assert!(
                    area[0] >= -2.0 && area[2] <= size[2] + 2.0,
                    "SVG text overflows viewBox width {}: {:?} (area={area:?})",
                    size[2],
                    e.text
                );
                for other in &texts {
                    let overlap = area[0] < other[2]
                        && other[0] < area[2]
                        && area[1] < other[3]
                        && other[1] < area[3];
                    assert!(
                        !overlap,
                        "overlapping SVG text {:?} ({area:?}) vs {other:?} in svg {}",
                        e.text,
                        svg.get("aria-label")
                    );
                }
                texts.push(area);
            }
        }
    }
    page
}

fn workdir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("lemmata_p3_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn lemmata_cmd(cwd: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .env("LEMMATA_BACKEND", "mock")
        .env_remove("LEMMATA_GPU_HOURLY_USD")
        .current_dir(cwd)
        .args(args)
        .output()
        .unwrap()
}

fn ok(out: &Output) -> (String, String) {
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "stdout:\n{stdout}\nstderr:\n{stderr}");
    (stdout, stderr)
}

/// Builds a fixture record with `[accuracy, macro_f1, nll, ece, p95_ms, cost_per_1k_correct]`.
fn make_record(
    kind: &str,
    run_id: &str,
    cand_id: &str,
    scores: [f64; 6],
    train_usd: Option<f64>,
) -> LedgerRecord {
    let [acc, f1, nll, ece, p95, cost_1k] = scores;
    let mut r = LedgerRecord::new(kind, run_id, "multilingual");
    r.timestamp_utc = "2026-12-24T15:11:02Z".to_string();
    r.split_eval = "val".to_string();
    r.split_sha256 = "9987e2fb1e59cefd74c3ac19b5c920b5fd763331ae461942c38b162cc00245a4".to_string();
    r.schema_sha256 =
        Some("876ef468a71e70f5fb44e69752eeba3703c75b7a94a39af00ce902aaf89cad40".to_string());
    r.metrics = LedgerMetrics {
        accuracy: Some(acc),
        macro_f1: Some(f1),
        nll: Some(nll),
        ece: Some(ece),
        aurc: Some(0.045),
        p50_ms: Some(p95 * 0.9),
        p95_ms: Some(p95),
        ..LedgerMetrics::default()
    };
    r.cascade = Some(LedgerCascade {
        target_accuracy: 0.0,
        coverage_s1: 1.0,
        abstain_rate: 0.0,
        deferral_rate: 0.0,
        effective_accuracy: None,
        system1_cost_per_1k_usd: cost_1k * acc,
        system2_cost_per_1k_usd: 0.0,
        total_cost_per_1k_usd: cost_1k * acc,
        cost_per_1k_correct_usd: cost_1k,
    });
    if let Some(usd) = train_usd {
        r.training = Some(LedgerTraining {
            gpu_name: "NVIDIA L4".to_string(),
            wall_secs: 36.0,
            estimated_train_cost_usd: usd,
        });
    }
    r.config = json!({
        "candidate": { "id": cand_id },
        "rates": Rates::default(),
    });
    r
}

fn write_artifact_curve(dir: &Path, steps: &[(u64, f64)], train_rows: usize, pre_acc: f64) {
    std::fs::create_dir_all(dir).unwrap();
    let hist: String = steps
        .iter()
        .map(|(s, acc)| {
            json!({
                "step": s,
                "epoch": (*s as f64) / 16.0,
                "train_loss": 0.5,
                "val_nll": 0.4,
                "val_accuracy": acc,
                "val_macro_f1": acc - 0.01,
                "val_ece": 0.06,
            })
            .to_string()
                + "\n"
        })
        .collect();
    std::fs::write(dir.join("metrics_history.jsonl"), hist).unwrap();
    let manifest = json!({
        "run_id": "ft_test_12345678",
        "dataset_provenance": {
            "train": { "rows": train_rows, "file_sha256": "aaa" }
        },
        "results": {
            "val_pre_train": { "accuracy": pre_acc }
        }
    });
    std::fs::write(dir.join("training_manifest.json"), manifest.to_string()).unwrap();
}

/// Contains any 4-decimal float (like `0.7937` or `$0.0078`) in plain visible text.
fn has_four_decimal_number(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b'.' && i > 0 && bytes[i - 1].is_ascii_digit() {
            let mut d = 0;
            while i + 1 + d < bytes.len() && bytes[i + 1 + d].is_ascii_digit() {
                d += 1;
            }
            if d >= 4 {
                let start = i.saturating_sub(4);
                let end = (i + 1 + d).min(bytes.len());
                return Some(text[start..end].to_string());
            }
        }
    }
    None
}

#[test]
fn cli_climb_board_html_out_and_json_parity() {
    let dir = workdir("cli_parity");
    let ledger_path = dir.join("runs/climb.jsonl");
    let plan_path = dir.join("climb.json");
    let html_path = dir.join("reports/board.html");

    let plan = json!({
        "version": 1,
        "split_dir": "splits",
        "schema": "schema.json",
        "ledger": "runs/climb.jsonl",
        "rates": Rates::default(),
        "objective": "accuracy",
        "constraints": ["p95_ms<=45"],
        "stages": []
    });
    std::fs::write(&plan_path, serde_json::to_string_pretty(&plan).unwrap()).unwrap();

    let best_art = dir.join("runs/climb/lora_r8_lr3e4_848ee85b567e/artifacts");
    let second_art = dir.join("runs/climb/lora_r16_4f4ef0d309a5/artifacts");
    write_artifact_curve(
        &best_art,
        &[
            (8, 0.488),
            (16, 0.691),
            (32, 0.756),
            (48, 0.797),
            (64, 0.813),
        ],
        164,
        0.407,
    );
    write_artifact_curve(
        &second_art,
        &[
            (8, 0.455),
            (16, 0.634),
            (32, 0.707),
            (48, 0.764),
            (64, 0.780),
        ],
        164,
        0.407,
    );

    let mut stock = make_record(
        "climb",
        "stock_8f2ec09ab05a",
        "stock",
        [0.407, 0.358, 1.046, 0.099, 29.3, 0.0154],
        None,
    );
    stock.config["candidate"]["eval"] = json!("multilingual");

    let mut fast = make_record(
        "finetune",
        "roberta_ft_112233445566",
        "roberta-ft",
        [0.693, 0.684, 0.739, 0.099, 5.3, 0.0017],
        Some(0.020),
    );
    fast.model_spec = "roberta+runs/roberta/artifacts".to_string();

    let mut r16 = make_record(
        "finetune",
        "lora_r16_4f4ef0d309a5",
        "lora_r16",
        [0.780, 0.780, 0.463, 0.083, 30.1, 0.0082],
        Some(0.006),
    );
    r16.artifact_dir = Some(PathBuf::from("runs/climb/lora_r16_4f4ef0d309a5/artifacts"));

    let mut best = make_record(
        "finetune",
        "lora_r8_lr3e4_848ee85b567e",
        "lora_r8_lr3e4",
        [0.813, 0.814, 0.381, 0.085, 30.0, 0.0078],
        Some(0.006),
    );
    best.artifact_dir = Some(PathBuf::from(
        "runs/climb/lora_r8_lr3e4_848ee85b567e/artifacts",
    ));
    best.config["method"] = json!("lora");
    best.config["rank"] = json!(8);
    best.config["lr"] = json!(0.0003);

    // Constraint-breaking run (p95 = 62.0 > 45) has higher accuracy, must NOT win!
    let mut slow = make_record(
        "finetune",
        "huge_slow_aabbccddeeff",
        "huge_slow",
        [0.860, 0.855, 0.310, 0.050, 62.0, 0.0210],
        Some(0.120),
    );
    slow.model_spec = "big+runs/big/artifacts".to_string();

    let mut defer = make_record(
        "defer",
        "defer95_998877665544",
        "defer95",
        [0.813, 0.814, 0.381, 0.085, 30.0, 0.920],
        None,
    );
    defer.split_eval = "cal".to_string();
    defer.cascade.as_mut().unwrap().target_accuracy = 0.95;
    defer.cascade.as_mut().unwrap().coverage_s1 = 0.812;
    defer.cascade.as_mut().unwrap().deferral_rate = 0.188;
    defer.cascade.as_mut().unwrap().effective_accuracy = Some(0.956);

    for rec in [&stock, &fast, &r16, &best, &slow, &defer] {
        ledger::append(&ledger_path, rec).unwrap();
    }

    // Compare `--format json` with and without `--html-out`.
    let (json_only, _) = ok(&lemmata_cmd(
        &dir,
        &[
            "climb",
            "board",
            "--ledger",
            ledger_path.to_str().unwrap(),
            "--plan",
            plan_path.to_str().unwrap(),
            "--format",
            "json",
        ],
    ));
    let (json_with_html, stderr_with_html) = ok(&lemmata_cmd(
        &dir,
        &[
            "climb",
            "board",
            "--ledger",
            ledger_path.to_str().unwrap(),
            "--plan",
            plan_path.to_str().unwrap(),
            "--format",
            "json",
            "--html-out",
            html_path.to_str().unwrap(),
        ],
    ));
    assert_eq!(
        json_only, json_with_html,
        "--html-out must not break --json stdout"
    );
    assert!(
        stderr_with_html.contains("board.html"),
        "expected confirmation on stderr, got: {stderr_with_html}"
    );
    let json_rows: Vec<Value> = serde_json::from_str(&json_with_html).unwrap();
    assert_eq!(json_rows.len(), 6);

    let html = std::fs::read_to_string(&html_path).unwrap();
    let elems = check_html_security_and_svg(&html);

    let (main_part, folded_part) = html
        .split_once("<div class=\"folded\">")
        .expect("folded details wrapper");

    // Headline must pick best FEASIBLE run (`lora_r8_lr3e4`), NOT constraint-breaking `huge_slow`!
    assert!(
        main_part.contains("Best: lora_r8_lr3e4."),
        "wrong winner in headline: {main_part}"
    );
    assert!(
        main_part.contains("81 of 100"),
        "missing plain-language accuracy"
    );
    assert!(
        main_part.contains("at <span class=\"nu\">30 ms</span> per row"),
        "missing rounded latency bound in nowrap span in headline"
    );

    // Pareto scatter + Validation curves both rendered as SVG charts.
    let chart_svgs: Vec<&Element> = elems
        .iter()
        .filter(|e| e.tag == "svg" && e.get("class") == "chart")
        .collect();
    assert!(
        chart_svgs.len() >= 2,
        "expected Pareto scatter + validation curves SVGs, got {}",
        chart_svgs.len()
    );
    assert!(
        main_part.contains("pareto-line"),
        "missing Pareto frontier polyline"
    );
    assert!(
        main_part.contains("Validation curves") || main_part.contains("Training step"),
        "missing validation curves chart"
    );

    // Exact parity with `--json` formatted values in main runs table & defer table.
    for expected in [
        "81.3 %",
        "0.814",
        "0.381",
        "0.085",
        "30.0 ms",
        "0.78 ¢",
        "$0.006",
        "78.0 %",
        "0.780",
        "0.463",
        "0.083",
        "30.1 ms",
        "0.82 ¢",
        "69.3 %",
        "0.684",
        "0.739",
        "0.099",
        "5.3 ms",
        "0.17 ¢",
        "$0.02",
        "40.7 %",
        "0.358",
        "1.046",
        "29.3 ms",
        "1.54 ¢",
        "81.2 %",
        "95.6 %",
        "$0.92",
        "breaks p95 &lt;= 45 ms",
    ] {
        assert!(
            main_part.contains(expected),
            "missing JSON-parity value `{expected}` in main HTML"
        );
    }

    // In-place plain-language metric & System 1/2 explanations.
    assert!(main_part.contains("Cost / 1k:"));
    assert!(main_part.contains("Macro-F1:"));
    assert!(main_part.contains("ECE:"));
    assert!(main_part.contains("NLL:"));
    assert!(
        main_part.contains("System 1 is the fast local model; System 2 is the fallback model"),
        "missing System 1 / System 2 plain-language explanation"
    );

    // Zero duplicate units in table headers (no `p95 ms`, no `$/1k`, no `Train $`).
    assert!(!main_part.contains(">p95 ms<"));
    assert!(!main_part.contains(">$/1k"));
    assert!(!main_part.contains(">Train $<"));

    // Zero raw 12-hex content hashes or 64-hex SHA-256 hashes in main view!
    assert!(
        !main_part.contains("848ee85b567e"),
        "raw run_id hash leaked to main view"
    );
    assert!(
        !main_part.contains("4f4ef0d309a5"),
        "raw run_id hash leaked to main view"
    );
    assert!(
        !main_part.contains("9987e2fb1e59cefd"),
        "raw SHA-256 leaked to main view"
    );

    // Zero 4-decimal numbers in main view visible text!
    let main_visible: String = elems
        .iter()
        .filter(|e| !matches!(e.tag.as_str(), "style" | "title" | "meta"))
        .map(|e| e.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    let main_only_visible = main_visible
        .split("All numbers")
        .next()
        .unwrap_or(&main_visible);
    assert_eq!(
        has_four_decimal_number(main_only_visible),
        None,
        "4-decimal number leaked into main view: {main_only_visible}"
    );

    // Folded `<details>` has `All numbers` (full precision + broken constraint) and `Settings and fingerprints` (full IDs + hashes).
    assert!(folded_part.contains("<summary>All numbers</summary>"));
    assert!(folded_part.contains("<summary>Settings and fingerprints</summary>"));
    assert!(folded_part.contains("lora_r8_lr3e4_848ee85b567e"));
    assert!(
        folded_part.contains("9987e2fb1e59cefd74c3ac19b5c920b5fd763331ae461942c38b162cc00245a4")
    );
    assert!(folded_part.contains("p95_ms&lt;=45"));

    // Exact real `Next:` command (must parse cleanly with `lemmata`'s real CLI parser!).
    assert!(html.contains("<footer class=\"next-step\">"));
    assert!(
        html.contains("lemmata climb finalize --plan"),
        "expected real climb finalize command in Next footer"
    );
    assert!(
        !html.contains("climb finalize --ledger"),
        "climb finalize does not accept --ledger!"
    );
    let next_cmds: Vec<&str> = elems
        .iter()
        .filter(|e| e.tag == "code" && e.get("class") == "cmd")
        .map(|e| e.text.as_str())
        .collect();
    assert!(!next_cmds.is_empty(), "expected at least one Next: command");
    for cmd in next_cmds {
        let argv: Vec<&str> = cmd.split_whitespace().collect();
        Cli::try_parse_from(&argv)
            .unwrap_or_else(|e| panic!("Next command failed CLI parse `{cmd}`: {e}"));
    }

    // Also verify `--pareto` + non-default `--sort macro-f1` mode renders cleanly and folds excluded runs.
    let pareto_html_path = dir.join("reports/pareto.html");
    let (p_json, _) = ok(&lemmata_cmd(
        &dir,
        &[
            "climb",
            "board",
            "--ledger",
            ledger_path.to_str().unwrap(),
            "--plan",
            plan_path.to_str().unwrap(),
            "--pareto",
            "--sort",
            "macro-f1",
            "--format",
            "json",
            "--html-out",
            pareto_html_path.to_str().unwrap(),
        ],
    ));
    let p_rows: Vec<Value> = serde_json::from_str(&p_json).unwrap();
    assert!(!p_rows.is_empty());
    let pareto_html = std::fs::read_to_string(&pareto_html_path).unwrap();
    check_html_security_and_svg(&pareto_html);
    assert!(pareto_html.contains("Showing Pareto-optimal feasible runs only (--pareto)."));
    assert!(pareto_html.contains("It leads on Macro-F1 at 0.814"));
    assert!(
        pareto_html.contains("dominated on Pareto frontier")
            || pareto_html.contains("breaks p95_ms&lt;=45")
    );
}

#[test]
fn multi_seed_strip_and_learning_curve_render_cleanly() {
    let dir = workdir("seeds_and_lc");
    let ledger_path = dir.join("runs/climb.jsonl");
    let mut all = Vec::new();

    // Stock baseline
    let mut stock = make_record(
        "climb",
        "stock_000000000001",
        "stock",
        [0.487, 0.423, 1.100, 0.299, 27.8, 0.015],
        None,
    );
    stock.config["candidate"]["eval"] = json!("multilingual");
    all.push(stock);

    // 5-seed recipe (`lora_r8`): 78.3, 82.5, 84.1, 87.8, 89.4 -> mean 84.42%, sd ~4.39 pts
    for (seed, acc) in [
        (1u64, 0.878),
        (2, 0.894),
        (3, 0.825),
        (4, 0.783),
        (5, 0.841),
    ] {
        let mut r = make_record(
            "finetune",
            &format!("lora_r8_seed-{seed}_00000000000{seed}"),
            "lora_r8",
            [acc, acc - 0.005, 0.39, 0.06, 28.3, 0.008],
            Some(0.006),
        );
        r.config["recipe"] = json!("recipe_lora_r8");
        r.config["seed"] = json!(seed);
        r.config["seeds"] = json!(5);
        r.config["train_rows"] = json!(164);
        all.push(r);
    }

    // Learning curve runs: 10% (16 rows) and 30% (49 rows)
    for (rows, acc, slug) in [(16u64, 0.585, "lc10"), (49, 0.715, "lc30")] {
        let mut r = make_record(
            "finetune",
            &format!("{slug}_abcdef123456"),
            slug,
            [acc, acc - 0.01, 0.65, 0.08, 28.5, 0.010],
            Some(0.003),
        );
        r.config["train_rows"] = json!(rows);
        all.push(r);
    }

    let board = ledger::board_rows(all.clone(), Metric::Accuracy, &[], false);
    let html = render_board_html(&ClimbBoardHtmlOptions {
        all_records: &all,
        board_rows: &board,
        sort: Metric::Accuracy,
        constraints: &[],
        pareto_only: false,
        ledger_path: &ledger_path,
        plan_path: None,
        plan: None,
        champion_slices: None,
        include_examples: false,
    });
    check_html_security_and_svg(&html);

    // Seed spread section: 5 seeds, exact mean 84.4 %, sd 4.4 pts, plain explanation of sd.
    assert!(html.contains("84.4 %"), "missing exact 5-seed mean 84.4 %");
    assert!(html.contains("4.4 pts"), "missing exact 5-seed sd 4.4 pts");
    assert!(
        html.contains("Standard deviation") || html.contains("standard deviation"),
        "missing plain-language explanation of sd"
    );
    // All 5 seed dots in SVG (<title> per seed)
    for seed in 1..=5 {
        assert!(
            html.contains(&format!("seed {seed}")),
            "missing seed {seed} marker in seed spread SVG"
        );
    }
    // Folded All numbers formats spread WITH unit (`84.42 ± 4.40 %`).
    assert!(
        html.contains("84.42 ± 4.40 %"),
        "expected unit on seed spread in All numbers"
    );
    // Learning curve over distinct row counts (16, 49, 164)
    assert!(
        html.contains("Training rows") && html.contains("Learning curve"),
        "missing learning curve over training rows"
    );
}

#[test]
fn empty_ledger_and_all_constraints_broken_and_stock_only() {
    let dir = workdir("edge_states");
    let ledger_path = dir.join("runs/climb.jsonl");

    // 1. Empty ledger (0 runs)
    let empty_html = render_board_html(&ClimbBoardHtmlOptions {
        all_records: &[],
        board_rows: &[],
        sort: Metric::Accuracy,
        constraints: &[],
        pareto_only: false,
        ledger_path: &ledger_path,
        plan_path: None,
        plan: None,
        champion_slices: None,
        include_examples: false,
    });
    check_html_security_and_svg(&empty_html);
    assert!(empty_html.contains("No scored runs yet."));
    assert!(!empty_html.contains("Best:"));

    // 2. All runs broke constraints
    let r1 = make_record(
        "finetune",
        "slow_a_111111111111",
        "slow_a",
        [0.88, 0.87, 0.30, 0.04, 55.0, 0.012],
        Some(0.02),
    );
    let constraints: Vec<Constraint> = vec!["p95_ms<=20".parse().unwrap()];
    let board = ledger::board_rows(vec![r1.clone()], Metric::Accuracy, &constraints, false);
    let broken_html = render_board_html(&ClimbBoardHtmlOptions {
        all_records: std::slice::from_ref(&r1),
        board_rows: &board,
        sort: Metric::Accuracy,
        constraints: &constraints,
        pareto_only: false,
        ledger_path: &ledger_path,
        plan_path: None,
        plan: None,
        champion_slices: None,
        include_examples: false,
    });
    check_html_security_and_svg(&broken_html);
    assert!(broken_html.contains("No run meets constraints."));
    assert!(!broken_html.contains("Best: slow_a"));

    // 2b. All runs broke constraints WITH `--pareto` (board_rows becomes empty!)
    let pareto_empty = ledger::board_rows(vec![r1.clone()], Metric::Accuracy, &constraints, true);
    assert!(pareto_empty.is_empty());
    let pareto_broken_html = render_board_html(&ClimbBoardHtmlOptions {
        all_records: &[r1],
        board_rows: &pareto_empty,
        sort: Metric::Accuracy,
        constraints: &constraints,
        pareto_only: true,
        ledger_path: &ledger_path,
        plan_path: None,
        plan: None,
        champion_slices: None,
        include_examples: false,
    });
    check_html_security_and_svg(&pareto_broken_html);
    assert!(
        pareto_broken_html.contains("No run meets constraints."),
        "all-constrained --pareto must say 'No run meets constraints.': {pareto_broken_html}"
    );

    // 3. Stock-only climb (no step curves, no seeds, no learning curve) + multi-val-files warning
    let mut s1 = make_record(
        "climb",
        "zs_a_111111111111",
        "zs_a",
        [0.52, 0.48, 0.95, 0.12, 18.0, 0.011],
        None,
    );
    s1.split_sha256 = "aaaa".repeat(16);
    let mut s2 = make_record(
        "climb",
        "zs_b_222222222222",
        "zs_b",
        [0.44, 0.40, 1.15, 0.18, 10.0, 0.008],
        None,
    );
    s2.split_sha256 = "bbbb".repeat(16);
    let all = vec![s1, s2];
    let board = ledger::board_rows(all.clone(), Metric::Accuracy, &[], false);
    let stock_html = render_board_html(&ClimbBoardHtmlOptions {
        all_records: &all,
        board_rows: &board,
        sort: Metric::Accuracy,
        constraints: &[],
        pareto_only: false,
        ledger_path: &ledger_path,
        plan_path: None,
        plan: None,
        champion_slices: None,
        include_examples: false,
    });
    check_html_security_and_svg(&stock_html);
    assert!(stock_html.contains("Best: zs_a."));
    assert!(
        stock_html.contains("2 different validation files"),
        "expected multi-val-files warning hint"
    );
    assert!(
        !stock_html.contains("Validation curves"),
        "stock-only climb should omit validation curves cleanly"
    );
}

#[test]
fn html_examples_privacy_default_and_opt_in_cap_and_rtl() {
    let dir = workdir("examples_privacy");
    let splits_dir = dir.join("splits");
    let preds_dir = dir.join("runs/climb/preds");
    std::fs::create_dir_all(&splits_dir).unwrap();
    std::fs::create_dir_all(&preds_dir).unwrap();

    let val_path = splits_dir.join("val.jsonl");
    let mut val_lines = String::new();
    let mut pred_lines = String::new();
    pred_lines.push_str(
        &json!({
            "kind": "lemmata_predictions",
            "version": 1,
            "items": 510,
            "questions": {"department": {"type": "choice"}}
        })
        .to_string(),
    );
    pred_lines.push('\n');

    for i in 0..510usize {
        let text = if i == 0 {
            format!("SECRET_RTL_TICKET مرحبا بالعالم {HOSTILE}")
        } else {
            format!("SECRET_USER_ROW_{i} confidential ticket body")
        };
        val_lines.push_str(
            &json!({"id": format!("T{i:04}"), "text": text, "ground_truth": {"department": "billing"}})
                .to_string(),
        );
        val_lines.push('\n');
        let conf = 0.50 + 0.49 * ((510 - i) as f64 / 510.0);
        pred_lines.push_str(
            &json!({
                "id": format!("T{i:04}"),
                "answers": {
                    "department": {
                        "gold": "billing",
                        "predicted": "technical",
                        "correct": false,
                        "confidence": conf
                    }
                }
            })
            .to_string(),
        );
        pred_lines.push('\n');
    }
    std::fs::write(&val_path, &val_lines).unwrap();
    let val_sha = lemmata::engine::file_sha256_hex(&val_path).unwrap();
    let run_id = "champ_abcdef123456";
    std::fs::write(
        preds_dir.join(format!("{run_id}.val.{}.jsonl", &val_sha[..12])),
        &pred_lines,
    )
    .unwrap();

    let mut champ = make_record(
        "finetune",
        run_id,
        "champ",
        [0.75, 0.74, 0.50, 0.09, 25.0, 0.01],
        Some(0.01),
    );
    champ.split_sha256 = val_sha;
    let ledger_path = dir.join("runs/climb.jsonl");
    ledger::append(&ledger_path, &champ).unwrap();

    let plan_path = dir.join("climb.json");
    let plan_json = json!({
        "version": 1,
        "split_dir": splits_dir,
        "schema": dir.join("schema.json"),
        "ledger": "runs/climb.jsonl",
        "stages": []
    });
    let plan: ClimbPlan = serde_json::from_value(plan_json).unwrap();
    let all = vec![champ.clone()];
    let board = ledger::board_rows(all.clone(), Metric::Accuracy, &[], false);

    // Privacy default: `--html-examples` is false -> ZERO user texts in HTML!
    let private_html = render_board_html(&ClimbBoardHtmlOptions {
        all_records: &all,
        board_rows: &board,
        sort: Metric::Accuracy,
        constraints: &[],
        pareto_only: false,
        ledger_path: &ledger_path,
        plan_path: Some(&plan_path),
        plan: Some(&plan),
        champion_slices: None,
        include_examples: false,
    });
    check_html_security_and_svg(&private_html);
    assert!(
        !private_html.contains("SECRET_RTL_TICKET") && !private_html.contains("SECRET_USER_ROW_"),
        "user row text leaked when --html-examples was false!"
    );

    // Opt-in: `--html-examples` is true -> capped at 500, most confident first, dir="auto", escaped!
    let examples_html = render_board_html(&ClimbBoardHtmlOptions {
        all_records: &all,
        board_rows: &board,
        sort: Metric::Accuracy,
        constraints: &[],
        pareto_only: false,
        ledger_path: &ledger_path,
        plan_path: Some(&plan_path),
        plan: Some(&plan),
        champion_slices: None,
        include_examples: true,
    });
    check_html_security_and_svg(&examples_html);
    assert!(examples_html.contains("Includes row text from"));
    assert!(examples_html.contains("Showing 500 of 510"));
    assert!(examples_html.contains("10 omitted"));
    assert!(examples_html.contains("SECRET_RTL_TICKET"));
    assert!(examples_html.contains("dir=\"auto\""));
    assert!(
        !examples_html.contains("SECRET_USER_ROW_509"),
        "lowest-confidence 510th mistake should be omitted beyond 500-row cap"
    );
    // 3. Also test canonical `dataset split` `state.text` (nested object) extraction + RTL!
    let split_row_val = json!({
        "id": "T0000",
        "state": {"text": "مرحبا بالعالم canonical_state_text", "channel": "email"},
        "ground_truth": {"department": "billing"}
    });
    std::fs::write(&val_path, format!("{split_row_val}\n")).unwrap();
    let nested_html = render_board_html(&ClimbBoardHtmlOptions {
        all_records: &all,
        board_rows: &board,
        sort: Metric::Accuracy,
        constraints: &[],
        pareto_only: false,
        ledger_path: &ledger_path,
        plan_path: Some(&plan_path),
        plan: Some(&plan),
        champion_slices: None,
        include_examples: true,
    });
    check_html_security_and_svg(&nested_html);
    assert!(
        nested_html.contains("مرحبا بالعالم canonical_state_text"),
        "missing nested state.text extraction"
    );
    assert!(
        !nested_html.contains("&quot;channel&quot;:&quot;email&quot;"),
        "nested state.text should not dump raw JSON state object"
    );
}

#[test]
fn non_ascii_sha_path_traversal_slices_and_plan_overwrite_guards() {
    let dir = workdir("review_guards");
    let ledger_path = dir.join("runs/climb.jsonl");
    let plan_path = dir.join("climb.json");
    std::fs::write(
        &plan_path,
        json!({
            "version": 1,
            "split_dir": "splits",
            "schema": "schema.json",
            "ledger": "runs/climb.jsonl",
            "stages": []
        })
        .to_string(),
    )
    .unwrap();

    // 1. Multi-byte UTF-8 split_sha256 spanning byte 12 + path-traversal run_id + negative floats
    let mut bad = make_record(
        "finetune",
        "../../etc/passwd",
        "safe_cand",
        [0.80, 0.78, 0.40, 0.05, -5.0, -1.0],
        None,
    );
    bad.split_sha256 = "aééééééééé".to_string();
    bad.artifact_dir = Some(PathBuf::from("../../etc"));

    // Non-val `cal` record must not win validation headline, and in-sample record gets proper pareto reason
    let mut cal_only = make_record(
        "finetune",
        "cal_only_111111111111",
        "cal_only",
        [0.99, 0.99, 0.05, 0.01, 5.0, 0.001],
        None,
    );
    cal_only.split_eval = "cal".to_string();
    let mut in_samp = make_record(
        "ensemble",
        "ens_val_222222222222",
        "ens_val",
        [0.95, 0.94, 0.15, 0.02, 12.0, 0.01],
        None,
    );
    in_samp.config["weights_fit_on"] = json!("val");

    let slices = ChampionSlices {
        run_id: "safe_cand_112233445566".to_string(),
        split: "val",
        slices: vec![
            SliceMetricEntry {
                slice: "short (<=128t)".to_string(),
                sample_count: 30,
                accuracy: 0.85,
                ece: Some(0.042),
                avg_confidence: 0.88,
            },
            SliceMetricEntry {
                slice: "long (>128t)".to_string(),
                sample_count: 11,
                accuracy: 0.72,
                ece: Some(0.095),
                avg_confidence: 0.81,
            },
        ],
    };

    let all = vec![bad.clone(), cal_only.clone(), in_samp.clone()];
    let board = vec![bad.clone(), cal_only];
    let html = render_board_html(&ClimbBoardHtmlOptions {
        all_records: &all,
        board_rows: &board,
        sort: Metric::Accuracy,
        constraints: &[],
        pareto_only: true,
        ledger_path: &ledger_path,
        plan_path: Some(&plan_path),
        plan: None,
        champion_slices: Some(&slices),
        include_examples: true,
    });
    check_html_security_and_svg(&html);
    assert!(html.contains("Best: safe_cand."));
    assert!(!html.contains("Best: cal_only"));
    assert!(
        !html.contains("at – per"),
        "negative latency/cost leaked dash into headline: {html}"
    );
    assert!(
        html.contains("in-sample (excluded by --pareto)"),
        "expected explicit in-sample exclusion reason"
    );
    // Slices section uses clean stack-table (no overlapping .ci-cell '95 % interval' bug).
    assert!(html.contains("Champion by slice"));
    assert!(html.contains("data-label=\"ECE\">0.042"));
    assert!(html.contains("data-label=\"Answers\">30"));
    assert!(!html.contains("class=\"num ci-cell\""));

    // 2. CLI refuses `--html-out == --plan` via keep_inputs without clobbering `climb.json`!
    ledger::append(&ledger_path, &bad).unwrap();
    let before_plan = std::fs::read_to_string(&plan_path).unwrap();
    let refuse = lemmata_cmd(
        &dir,
        &[
            "climb",
            "board",
            "--ledger",
            ledger_path.to_str().unwrap(),
            "--plan",
            plan_path.to_str().unwrap(),
            "--html-out",
            plan_path.to_str().unwrap(),
        ],
    );
    assert!(
        !refuse.status.success(),
        "expected refusal when --html-out == --plan"
    );
    assert_eq!(
        std::fs::read_to_string(&plan_path).unwrap(),
        before_plan,
        "climb.json must remain untouched on refusal"
    );
}

#[test]
fn hostile_text_and_non_finite_floats_stay_safe() {
    let mut r = make_record(
        "finetune",
        &format!("bad_{HOSTILE}"),
        HOSTILE,
        [
            0.75,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            20.0,
            f64::NAN,
        ],
        Some(f64::INFINITY),
    );
    r.model_spec = HOSTILE.to_string();
    r.split_eval = "val".to_string();
    r.breaks = vec![format!("p95_ms<=10 {HOSTILE}")];
    let mut good = make_record(
        "climb",
        "good_1234567890ab",
        "good_model",
        [0.65, 0.60, 0.80, 0.09, 15.0, 0.01],
        None,
    );
    good.config["candidate"]["eval"] = json!("english");

    let all = vec![r.clone(), good.clone()];
    let board = vec![r, good];
    let hostile_path = PathBuf::from(format!("runs/{HOSTILE}.jsonl"));
    let html = render_board_html(&ClimbBoardHtmlOptions {
        all_records: &all,
        board_rows: &board,
        sort: Metric::Accuracy,
        constraints: &[],
        pareto_only: false,
        ledger_path: &hostile_path,
        plan_path: Some(&hostile_path),
        plan: None,
        champion_slices: None,
        include_examples: false,
    });
    let elems = check_html_security_and_svg(&html);
    assert!(!html.contains("<script"));
    assert!(!html.contains("<img"));
    assert!(
        elems
            .iter()
            .all(|e| e.attributes.iter().all(|(k, _)| !k.starts_with("on"))),
        "event handler attribute leaked into HTML"
    );
    assert!(!html.contains('\u{202e}'));
    assert!(!html.contains('\x1b'));
}

#[test]
fn atomic_write_refuses_input_overwrite_and_large_ledger_under_2mb() {
    let dir = workdir("atomic_and_size");
    let ledger_path = dir.join("runs/climb.jsonl");
    let html_path = dir.join("board.html");

    // 150 runs to verify size budget stays well under 2 MB.
    for i in 0..150usize {
        let r = make_record(
            "finetune",
            &format!("run_{i:03}_aabbccddeeff"),
            &format!("run_{i:03}"),
            [
                0.50 + (i as f64) * 0.002,
                0.48 + (i as f64) * 0.002,
                0.90 - (i as f64) * 0.003,
                0.12 - (i as f64) * 0.0005,
                5.0 + (i as f64) * 0.4,
                0.005 + (i as f64) * 0.0002,
            ],
            Some(0.01),
        );
        ledger::append(&ledger_path, &r).unwrap();
    }

    // Refuses overwriting --ledger!
    let refuse_out = lemmata_cmd(
        &dir,
        &[
            "climb",
            "board",
            "--ledger",
            ledger_path.to_str().unwrap(),
            "--html-out",
            ledger_path.to_str().unwrap(),
        ],
    );
    assert!(
        !refuse_out.status.success(),
        "expected refusal when --html-out == --ledger"
    );

    // Pre-existing file replaced atomically with zero leftover `.tmp` files.
    std::fs::write(&html_path, "old content").unwrap();
    #[cfg(unix)]
    let old_ino = std::os::unix::fs::MetadataExt::ino(&std::fs::metadata(&html_path).unwrap());

    ok(&lemmata_cmd(
        &dir,
        &[
            "climb",
            "board",
            "--ledger",
            ledger_path.to_str().unwrap(),
            "--html-out",
            html_path.to_str().unwrap(),
        ],
    ));

    #[cfg(unix)]
    {
        let new_ino = std::os::unix::fs::MetadataExt::ino(&std::fs::metadata(&html_path).unwrap());
        assert_ne!(old_ino, new_ino, "expected atomic rename replacing inode");
    }
    let tmp_files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(tmp_files.is_empty(), "leftover .tmp files: {tmp_files:?}");

    let html = std::fs::read_to_string(&html_path).unwrap();
    assert!(
        html.len() < 2 * 1024 * 1024,
        "150-run board exceeded 2 MB: {} bytes",
        html.len()
    );
    check_html_security_and_svg(&html);
}

#[test]
fn stress_long_rtl_scatter_labels_prose_wrapping_and_shared_kit_polish() {
    use lemmata::ui::html::{
        CoveragePoint, TrackBaseStyle, TrackRow, TrackScale, selective_accuracy_chart, track_table,
    };

    let dir = workdir("stress_r3");
    let ledger_path = dir.join("runs/climb.jsonl");
    let plan_path = dir.join("climb.json");
    let splits_dir = dir.join("splits");
    std::fs::create_dir_all(&splits_dir).unwrap();
    let val_path = splits_dir.join("val.jsonl");
    std::fs::write(
        &val_path,
        "{\"id\":\"T-EN-002\",\"state\":{\"text\":\"Webhook 502 error\"},\"ground_truth\":{\"department\":\"technical\"}}\n",
    )
    .unwrap();
    let val_sha = lemmata::engine::dataset::file_sha256_hex(&val_path).unwrap();

    let long_best_cand = "lora_multilingual_r16_lr3e4_headtail_4096_classweights_auto_seed42";
    let long_best_id = format!("{long_best_cand}_112233445566");
    let rtl_cand = "تصنيف_التذاكر_العربية_لورا";
    let rtl_id = format!("{rtl_cand}_9988aabb5544");
    let long_base_cand = "deberta_v3_zeroshot_baseline_extended_context_window_512_tokens_v2";
    let long_base_id = format!("{long_base_cand}_aabbccddeeff");

    let art = dir.join("runs/climb").join(&long_best_id).join("artifacts");
    write_artifact_curve(
        &art,
        &[(8, 0.51), (16, 0.68), (24, 0.76), (32, 0.82)],
        164,
        0.407,
    );

    let preds_dir = dir.join("runs/climb/preds");
    std::fs::create_dir_all(&preds_dir).unwrap();
    let preds_file = preds_dir.join(format!("{long_best_id}.val.{}.jsonl", &val_sha[..12]));
    std::fs::write(
        &preds_file,
        concat!(
            "{\"kind\":\"lemmata_predictions\",\"version\":1,\"items\":1,\"questions\":{\"department\":{\"type\":\"choice\"}}}\n",
            "{\"id\":\"T-EN-002\",\"answers\":{\"department\":{\"gold\":\"technical\",\"predicted\":\"billing\",\"correct\":false,\"confidence\":0.78}}}\n"
        ),
    )
    .unwrap();

    let mut r_best = make_record(
        "finetune",
        &long_best_id,
        long_best_cand,
        [0.824, 0.819, 0.392, 0.068, 31.4, 0.0085],
        Some(0.012),
    );
    r_best.split_sha256 = val_sha.clone();
    r_best.artifact_dir = Some(art);

    let mut r_rtl = make_record(
        "finetune",
        &rtl_id,
        rtl_cand,
        [0.761, 0.752, 0.488, 0.089, 24.2, 0.0072],
        Some(0.009),
    );
    r_rtl.split_sha256 = val_sha.clone();

    let mut r_base = make_record(
        "climb",
        &long_base_id,
        long_base_cand,
        [0.435, 0.391, 1.112, 0.145, 29.6, 0.0151],
        None,
    );
    r_base.split_sha256 = val_sha;

    let plan: ClimbPlan = serde_json::from_value(serde_json::json!({
        "version": 1,
        "split_dir": splits_dir.to_str().unwrap(),
        "schema": "schema.json",
        "ledger": "runs/climb.jsonl",
        "stages": []
    }))
    .unwrap();

    let all = vec![r_best, r_rtl, r_base];
    let board = ledger::board_rows(all.clone(), Metric::Accuracy, &[], false);
    let html = render_board_html(&ClimbBoardHtmlOptions {
        all_records: &all,
        board_rows: &board,
        sort: Metric::Accuracy,
        constraints: &[],
        pareto_only: false,
        ledger_path: &ledger_path,
        plan_path: Some(&plan_path),
        plan: Some(&plan),
        champion_slices: None,
        include_examples: true,
    });
    check_html_security_and_svg(&html);

    let (main_part, _) = html
        .split_once("<div class=\"folded\">")
        .expect("folded details");

    // 1. All 3 scatter dots including the Arabic RTL Pareto run MUST have visible SVG <text> labels.
    let scatter_svg = main_part
        .split("<svg ")
        .nth(1)
        .and_then(|s| s.split("</svg>").next())
        .expect("scatter svg");
    assert!(
        scatter_svg.contains("lora_multilingual"),
        "missing best dot label in scatter SVG"
    );
    assert!(
        scatter_svg.contains("تصنيف_التذاكر") && scatter_svg.contains("…\u{200f}"),
        "missing Arabic RTL Pareto dot label with RLM ellipsis in scatter SVG: {scatter_svg}"
    );
    assert!(
        html.contains("<bdi>تصنيف_<wbr/>التذاكر_<wbr/>العربية_<wbr/>لورا</bdi>_<wbr/>9988aabb5544"),
        "expected isolated <bdi> around Arabic run ID before ASCII hash suffix"
    );
    assert!(
        scatter_svg.contains("deberta_v3"),
        "missing baseline dot label in scatter SVG"
    );

    // 2. Long underscore names get <wbr/> in headline, captions, and mistakes meta.
    assert!(
        main_part.contains("headtail_<wbr/>4096_<wbr/>classweights"),
        "expected <wbr/> break hints on 64-char run name"
    );

    // 3. Percentages in example meta stay bound in nowrap span so `%` never detaches.
    assert!(
        main_part.contains("<span class=\"nu\">(78.0 %)</span>"),
        "expected nowrap unit binding on (78.0 %)"
    );

    // 4. Single-series validation curve omits redundant track-legend.
    assert!(
        !main_part.contains("class=\"track-legend\""),
        "single-series validation curve should omit redundant legend"
    );

    // 5. Shared kit: track_table uses fixed-size HTML .scale-head (not shrinking SVG ticks).
    let tt = track_table(
        "Question",
        TrackScale::Percent,
        TrackBaseStyle::Tick,
        Some("Accuracy"),
        &[],
        &[TrackRow {
            label: "department".to_string(),
            value: Some(0.8),
            interval: None,
            base: Some(0.4),
            is_summary: false,
            selected: true,
            value_text: "80.0 %".to_string(),
            extra_cells: vec![],
            aria_label: "department 80 percent".to_string(),
        }],
    );
    assert!(tt.contains("<div class=\"scale-head\""));
    assert!(tt.contains("<span class=\"mid-tick\">25</span>"));
    assert!(!tt.contains("viewBox=\"0 0 320 14\""));

    // 6. Shared kit: selective_accuracy_chart avoids placing `promise` on top of steep curve dots.
    let sel = selective_accuracy_chart(
        &[
            CoveragePoint {
                coverage: 0.04,
                accuracy: 1.0,
                lower_bound: Some(0.45),
                min_probability: Some(0.95),
                count: 2,
                chosen: false,
            },
            CoveragePoint {
                coverage: 0.25,
                accuracy: 0.92,
                lower_bound: Some(0.60),
                min_probability: Some(0.85),
                count: 12,
                chosen: false,
            },
            CoveragePoint {
                coverage: 1.0,
                accuracy: 0.72,
                lower_bound: Some(0.55),
                min_probability: Some(0.40),
                count: 47,
                chosen: false,
            },
        ],
        Some(0.95),
        0.50,
        "Steep uncertified deferral curve with 95 percent promise line.",
    );
    assert!(sel.contains("viewBox=\"0 0 460 198\""));
    // Curve crosses left near 95 %, so `promise` must NOT be placed on top of the curve at left+8 (`x="56.0"`).
    assert!(
        !sel.contains("x=\"56.0\""),
        "promise label should avoid colliding with left-side curve: {sel}"
    );
}

#[test]
fn climb_html_folds_mistakes_after_four_and_omits_duplicate_accuracy_columns() {
    let dir = workdir("proof6_html");
    let ledger_path = dir.join("runs/climb.jsonl");
    let plan_path = dir.join("climb.json");
    let splits_dir = dir.join("splits");
    std::fs::create_dir_all(&splits_dir).unwrap();
    let val_path = splits_dir.join("val.jsonl");
    let mut val_lines = String::new();
    let mut pred_lines = String::from(
        "{\"kind\":\"lemmata_predictions\",\"version\":1,\"items\":7,\"questions\":{\"department\":{\"type\":\"choice\"}}}\n",
    );
    for i in 0..7 {
        val_lines.push_str(&format!(
            "{{\"id\":\"item_{i}\",\"state\":{{\"text\":\"Ticket body number {i}\"}},\"ground_truth\":{{\"department\":\"technical\"}}}}\n"
        ));
        pred_lines.push_str(&format!(
            "{{\"id\":\"item_{i}\",\"answers\":{{\"department\":{{\"gold\":\"technical\",\"predicted\":\"billing\",\"correct\":false,\"confidence\":0.{}5}}}}}}\n",
            9 - i
        ));
    }
    std::fs::write(&val_path, val_lines).unwrap();
    let val_sha = lemmata::engine::dataset::file_sha256_hex(&val_path).unwrap();

    let champ_id = "ft_trimmed_112233445566";
    let preds_dir = dir.join("runs/climb/preds");
    std::fs::create_dir_all(&preds_dir).unwrap();
    std::fs::write(
        preds_dir.join(format!("{champ_id}.val.{}.jsonl", &val_sha[..12])),
        pred_lines,
    )
    .unwrap();

    let mut r_champ = make_record(
        "finetune",
        champ_id,
        "ft_trimmed",
        [0.82, 0.81, 0.40, 0.05, 25.0, 0.01],
        Some(0.01),
    );
    r_champ.split_sha256 = val_sha.clone();
    r_champ.config["data_variant"] = serde_json::json!("trimmed");

    let mut r_raw = make_record(
        "finetune",
        "ft_raw_223344556677",
        "ft_raw",
        [0.74, 0.73, 0.55, 0.08, 25.0, 0.01],
        Some(0.01),
    );
    r_raw.split_sha256 = val_sha.clone();
    r_raw.config["data_variant"] = serde_json::json!("raw");

    let mut r_probe = make_record(
        "probe",
        "probe_en_334455667788",
        "probe_en",
        [0.62, 0.61, 0.71, 0.09, 20.0, 0.0],
        None,
    );
    r_probe.split_sha256 = val_sha.clone();
    r_probe.config["probe"] = serde_json::json!({"mode": "plain", "fit_secs": 1.2});

    let mut r_base = make_record(
        "climb",
        "stock_en_445566778899",
        "stock_en",
        [0.45, 0.41, 1.05, 0.14, 22.0, 0.0],
        None,
    );
    r_base.split_sha256 = val_sha;

    let plan: ClimbPlan = serde_json::from_value(serde_json::json!({
        "version": 1,
        "split_dir": splits_dir.to_str().unwrap(),
        "schema": "schema.json",
        "ledger": "runs/climb.jsonl",
        "stages": []
    }))
    .unwrap();

    let all = vec![r_champ, r_raw, r_probe, r_base];
    let board = ledger::board_rows(all.clone(), Metric::Accuracy, &[], false);
    let html = render_board_html(&ClimbBoardHtmlOptions {
        all_records: &all,
        board_rows: &board,
        sort: Metric::Accuracy,
        constraints: &[],
        pareto_only: false,
        ledger_path: &ledger_path,
        plan_path: Some(&plan_path),
        plan: Some(&plan),
        champion_slices: None,
        include_examples: true,
    });
    check_html_security_and_svg(&html);

    // 1. Champion mistakes fold after the first 4 rows inside <details><summary>Remaining 3 mistakes</summary>.
    assert!(
        html.contains("<summary>Remaining 3 mistakes</summary>"),
        "expected folded Remaining 3 mistakes details block"
    );

    // 2. Probe screening and Data variants sub-tables omit duplicate Accuracy column.
    let probe_sec = html
        .split("aria-label=\"Frozen-embedding probe screening\"")
        .nth(1)
        .and_then(|s| s.split("</table>").next())
        .expect("probe screening table");
    assert!(
        !probe_sec.contains(">Accuracy<") && !probe_sec.contains("data-label=\"Accuracy\""),
        "probe screening sub-table must omit duplicate Accuracy column:\n{probe_sec}"
    );
    let var_sec = html
        .split("aria-label=\"Named data variants\"")
        .nth(1)
        .and_then(|s| s.split("</table>").next())
        .expect("data variants table");
    assert!(
        !var_sec.contains(">Accuracy<") && !var_sec.contains("data-label=\"Accuracy\""),
        "data variants sub-table must omit duplicate Accuracy column:\n{var_sec}"
    );
}
