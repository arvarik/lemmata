//! Package B1 tests: `climb` probe stage, named data variants, 10/30/100% learning curve,
//! AWS/remote pass-through, and `climb board` (terminal, `--json`, `--html-out`) parity.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::rc::Rc;
use std::time::Duration;

use anyhow::Result;
use clap::Parser as _;
use lemmata::cli::{Cli, RemoteArgs};
use lemmata::engine::climb::{self, ClimbOutcome, ClimbPlan, Prune, Remote, RunOptions};
use lemmata::engine::climb_html::{ClimbBoardHtmlOptions, render_board_html};
use lemmata::engine::dataset::file_sha256_hex;
use lemmata::engine::ledger::{
    self, LedgerCascade, LedgerMetrics, LedgerRecord, LedgerTraining, Metric, Rates,
};
use lemmata::engine::probe::ProbeBundle;
use lemmata::model::Checkpoint;
use lemmata::model::native::native_available;
use lemmata::provider::{
    ActiveInstance, BudgetLedger, ComputeProvider, DispatchOpts, GcReport, JobHandle,
    JobHardwareSpec, JobState, JobTelemetryUpdate, RemoteJobSpec,
};
use lemmata::ui::html::CSP_STATIC;
use serde_json::{Value, json};

const HOSTILE: &str = "\"><script>alert(1)</script><img src=x onerror=alert(2)> \
    \" onmouseover=\"x javascript:alert(1) 'y' &lt; </title></style></svg> \
    \x1b[31m\u{202e}\u{0}\u{fffe}\n# x";

const TAGS: &str = "html head meta title style body header main footer h1 h2 h3 p div span \
    strong code pre bdi a section figure figcaption details summary ol ul li table thead tbody \
    tr th td wbr fieldset legend label input svg path polyline line circle rect text title";
const ATTRIBUTES: &str = "lang charset http-equiv content name class id dir tabindex role \
    aria-label aria-labelledby aria-hidden scope data-label data-kind href style type value \
    checked viewBox width height rx d points x1 y1 x2 y2 cx cy r x y font-size text-anchor";

fn path_with_bin(dir: &Path) -> String {
    let rest = std::env::var("PATH").unwrap_or_default();
    format!("{}:{rest}", dir.join("bin").display())
}

fn run_bin(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .env("LEMMATA_BACKEND", "mock")
        .env("LEMMATA_CACHE_DIR", dir.join("cache"))
        .env("PATH", path_with_bin(dir))
        .env_remove("LEMMATA_GPU_HOURLY_USD")
        .env_remove("LEMMATA_MODELS_DIR")
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap()
}

fn run_bin_native(dir: &Path, args: &[&str]) -> Output {
    let models_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_lemmata"));
    cmd.env("LEMMATA_BACKEND", "native")
        .env("LEMMATA_CACHE_DIR", dir.join("cache"))
        .env("PATH", path_with_bin(dir))
        .env_remove("LEMMATA_GPU_HOURLY_USD")
        .current_dir(dir)
        .args(args);
    if models_dir.is_dir() {
        cmd.env("LEMMATA_MODELS_DIR", models_dir);
    }
    cmd.output().unwrap()
}

fn text(out: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

fn ok(out: &Output) -> (String, String) {
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "stdout:\n{stdout}\nstderr:\n{stderr}");
    (stdout, stderr)
}

fn refused(out: &Output, needles: &[&str]) {
    let all = text(out);
    assert!(!out.status.success(), "not refused: {all}");
    for n in needles {
        assert!(all.contains(n), "missing `{n}` in:\n{all}");
    }
}

fn stdout_json(out: &Output) -> Value {
    let (stdout, _) = ok(out);
    serde_json::from_str(&stdout).unwrap_or_else(|e| panic!("not valid JSON ({e}): {stdout}"))
}

fn lines(path: &Path) -> Vec<String> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .map(str::to_string)
        .collect()
}

fn ledger_records(dir: &Path) -> Vec<Value> {
    lines(&dir.join("runs/ledger.jsonl"))
        .iter()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

/// Builds a synthetic single-question dataset with disjoint train/val/cal/test splits:
/// 20 train rows (so 10% = 2, 30% = 6, 100% = 20), 12 val rows, 8 cal rows, 8 test rows.
fn synthetic_workdir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("lemmata_b1_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("splits")).unwrap();
    let schema = json!({
        "topic": {
            "type": "choice",
            "instructions": "Classify the support ticket topic.",
            "criteria": {
                "billing": "invoice refund card charge subscription payment receipt",
                "technical": "crash api error timeout bug exception database freeze"
            }
        }
    });
    std::fs::write(dir.join("schema.json"), schema.to_string()).unwrap();

    let billing_texts = [
        "Double charge on our monthly subscription invoice needs a refund",
        "Receipt missing for corporate card payment on annual billing plan",
        "Credit card declined during renewal yet charge appeared on statement",
        "Billing portal shows wrong seat count on enterprise invoice",
        "Requesting pro-rated refund after downgrading team subscription",
        "Need updated VAT invoice for last quarter payment receipt",
        "Unexpected renewal fee billed to expired debit card",
        "Billing cycle reset changed our monthly invoice due date",
        "Duplicate payment deducted for order invoice number",
        "Cannot download PDF receipt from billing history page",
    ];
    let tech_texts = [
        "Application crash with null pointer exception after login screen",
        "REST API returns HTTP 500 timeout on orders webhook endpoint",
        "Database connection pool exhausted causing dashboard freeze",
        "Mobile client throws fatal runtime error during sync export",
        "Search query API latency spikes and drops socket connections",
        "Background worker crashes with out of memory exception on batch",
        "SSL handshake error breaks webhook delivery from production server",
        "Export job hangs until gateway timeout error occurs",
        "UI freezes whenever loading large chart dataset in browser",
        "Authentication middleware rejects valid token with 502 error",
    ];

    let write_split = |split: &str, count_per_class: usize, offset: usize| {
        let mut out = String::new();
        for i in 0..count_per_class {
            let b_id = format!("{split}_b_{}", offset + i);
            let b_text = format!(
                "{} ref_{split}_b_{}",
                billing_texts[i % billing_texts.len()],
                offset + i
            );
            out += &format!(
                "{}\n",
                json!({"id": b_id, "text": b_text, "ground_truth": {"topic": "billing"}})
            );
            let t_id = format!("{split}_t_{}", offset + i);
            let t_text = format!(
                "{} ref_{split}_t_{}",
                tech_texts[i % tech_texts.len()],
                offset + i
            );
            out += &format!(
                "{}\n",
                json!({"id": t_id, "text": t_text, "ground_truth": {"topic": "technical"}})
            );
        }
        std::fs::write(dir.join(format!("splits/{split}.jsonl")), out).unwrap();
    };
    write_split("train", 10, 100);
    write_split("val", 6, 200);
    write_split("cal", 4, 300);
    write_split("test", 4, 400);
    dir
}

/// Writes `climb.json` in `dir`.
fn write_plan(dir: &Path, extra: Value, stages: Value) {
    let mut plan = json!({
        "version": 1,
        "split_dir": "splits",
        "schema": "schema.json",
        "ledger": "runs/ledger.jsonl",
        "stages": stages,
    });
    for (k, v) in extra.as_object().unwrap() {
        plan[k] = v.clone();
    }
    std::fs::write(dir.join("climb.json"), plan.to_string()).unwrap();
}

/// Fake `uv` that records each prepared bundle path and copies its `data/train.jsonl`,
/// `data/val.jsonl`, and `bundle_manifest.json` to `bin/run.<n>.*`, then emits a valid adapter.
#[cfg(unix)]
fn fake_uv(dir: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let bin = dir.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let script = r#"#!/bin/sh
cd "$LEMMATA_STARTED_IN" || exit 1
here=$(dirname "$0"); bundle=$4; art="$(dirname "$bundle")/artifacts"
echo "$bundle" >> "$here/calls"
n=$(wc -l < "$here/calls" | tr -d ' ')
cp "$bundle/data/train.jsonl" "$here/train.$n.jsonl"
cp "$bundle/data/val.jsonl" "$here/val.$n.jsonl"
cp "$bundle/bundle_manifest.json" "$here/manifest.$n.json"
if [ -f "$bundle/data/cal.jsonl" ]; then
  cp "$bundle/data/cal.jsonl" "$here/cal.$n.jsonl"
fi
ckpt=$(sed -n 's/.*"checkpoint_slug": *"\([^"]*\)".*/\1/p' "$bundle/bundle_manifest.json" | head -1)
[ -z "$ckpt" ] && ckpt="eurobert"
rows=$(wc -l < "$bundle/data/train.jsonl" | tr -d ' ')
echo '{"manifest_version": "lemmata-ft-2026.1", "run_id": "fake_'"$n"'", "status": "completed",
 "base_model": {"checkpoint_slug": "'"$ckpt"'", "max_len": 128},
 "method": {"mode": "lora", "r": 8},
 "dataset_provenance": {"train": {"rows": '"$rows"'}},
 "environment": {"gpu_name": "fake", "wall_time_secs": 2.0}}' > "$art/training_manifest.json"
printf '\002\000\000\000\000\000\000\000{}' > "$art/adapter_model.safetensors"
echo '{"peft_type": "LORA"}' > "$art/adapter_config.json"
"#;
    std::fs::write(bin.join("uv"), script).unwrap();
    std::fs::set_permissions(bin.join("uv"), std::fs::Permissions::from_mode(0o755)).unwrap();
}

// ============================================================================
// Strict XML + SVG security checker (matching p3_climb_html_test.rs)
// ============================================================================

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
    assert!(
        html.len() < 2 * 1024 * 1024,
        "HTML exceeds 2 MB: {}",
        html.len()
    );
    let page = parse_strict_xml(html);
    assert_eq!(
        page.iter().filter(|e| e.tag == "style").count(),
        1,
        "must use single shared STYLE"
    );
    assert!(
        page.iter().any(|e| e.get("content") == CSP_STATIC),
        "missing exact CSP_STATIC"
    );
    for (i, svg) in page.iter().enumerate().filter(|(_, e)| e.tag == "svg") {
        let decorative = svg.get("aria-hidden") == "true"
            || page
                .get(svg.parent.unwrap_or(usize::MAX))
                .is_some_and(|p| p.get("aria-hidden") == "true")
            || svg.get("viewBox") == "0 0 22 12";
        if !decorative {
            assert_eq!(svg.get("role"), "img", "{svg:?}");
            assert!(svg.get("aria-label").len() >= 25, "{svg:?}");
        }
        let size = svg.numbers("viewBox");
        assert_eq!(size.len(), 4);
        let inside = |v: f64, end: f64| (-0.1..=end + 0.1).contains(&v);
        let mut texts: Vec<[f64; 4]> = Vec::new();
        for e in page.iter().filter(|e| e.parent == Some(i)) {
            for name in ["x", "x1", "x2", "cx", "width"] {
                assert!(e.numbers(name).iter().all(|x| inside(*x, size[2])), "{e:?}");
            }
            for name in ["y", "y1", "y2", "cy", "height"] {
                assert!(e.numbers(name).iter().all(|y| inside(*y, size[3])), "{e:?}");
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
                for other in &texts {
                    let overlap = area[0] < other[2]
                        && other[0] < area[2]
                        && area[1] < other[3]
                        && other[1] < area[3];
                    assert!(
                        !overlap,
                        "overlapping SVG text {:?} vs {other:?} in svg {}",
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

fn make_record(
    kind: &str,
    run_id: &str,
    cand_id: &str,
    model_spec: &str,
    scores: [f64; 6],
    train_usd: Option<f64>,
) -> LedgerRecord {
    let [acc, f1, nll, ece, p95, cost_1k] = scores;
    let mut r = LedgerRecord::new(kind, run_id, model_spec);
    r.timestamp_utc = "2026-12-25T10:00:00Z".to_string();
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
            wall_secs: 24.0,
            estimated_train_cost_usd: usd,
        });
    }
    r.config = json!({
        "candidate": { "id": cand_id },
        "rates": Rates::default(),
    });
    r
}

// ============================================================================
// 1. Probe stage validation, leakage checks, and real-weights execution
// ============================================================================

#[test]
fn probe_plan_validates_candidates_promotion_and_zero_leakage() {
    let dir = synthetic_workdir("probe_validate");

    // 1. Valid probe shorthand and options parse cleanly, and probe->finetune promotion checks
    //    resulting fine-tunes upfront (refusing `direct_head: true` on `english` before anything runs!).
    write_plan(
        &dir,
        json!({}),
        json!([
            {
                "name": "probe",
                "candidates": [
                    {"id": "probe_eb", "probe": "eurobert"},
                    {"id": "probe_en", "probe": {"checkpoint": "english", "chunk_strategy": "head-tail", "teacher_weight": 0.6}}
                ]
            },
            {
                "name": "finetune_top",
                "top_k_from_previous": 1,
                "finetune_defaults": {"direct_head": true, "max_len": 128}
            }
        ]),
    );
    refused(&run_bin(&dir, &["climb", "run"]), &["Laya"]);
    assert!(!dir.join("runs").exists(), "must refuse before running");

    // 2. Candidate with BOTH `probe` and `eval` is refused.
    write_plan(
        &dir,
        json!({}),
        json!([{
            "name": "bad",
            "candidates": [{"id": "both", "eval": "english", "probe": "eurobert"}]
        }]),
    );
    refused(&run_bin(&dir, &["climb", "run"]), &["both"]);

    // 3. `probe` on `route` or invalid `teacher_weight` is refused.
    write_plan(
        &dir,
        json!({}),
        json!([{
            "name": "bad_route",
            "candidates": [{"id": "p_route", "probe": "route"}]
        }]),
    );
    refused(&run_bin(&dir, &["climb", "run"]), &["route"]);

    write_plan(
        &dir,
        json!({}),
        json!([{
            "name": "bad_tw",
            "candidates": [{"id": "p_tw", "probe": {"checkpoint": "eurobert", "teacher_weight": 1.5}}]
        }]),
    );
    refused(&run_bin(&dir, &["climb", "run"]), &["teacher_weight"]);

    // 4. `probe` plan refuses when train overlaps with test (zero leakage!).
    let leaked_test = std::fs::read_to_string(dir.join("splits/test.jsonl")).unwrap();
    let orig_train = std::fs::read_to_string(dir.join("splits/train.jsonl")).unwrap();
    std::fs::write(
        dir.join("splits/train.jsonl"),
        format!("{orig_train}{leaked_test}"),
    )
    .unwrap();
    write_plan(
        &dir,
        json!({}),
        json!([{"name": "probe", "candidates": [{"id": "p_en", "probe": "english"}]}]),
    );
    refused(&run_bin(&dir, &["climb", "run"]), &["test split"]);
}

/// Fake `uv` for native-mode probe->finetune promotion: emits a full-model artifact by symlinking
/// the real base model files so native Candle can actually score Stage 2 on `val`.
#[cfg(unix)]
fn fake_uv_native(dir: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let bin = dir.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let script = r#"#!/bin/sh
cd "$LEMMATA_STARTED_IN" || exit 1
here=$(dirname "$0"); bundle=$4; art="$(dirname "$bundle")/artifacts"
echo "$bundle" >> "$here/calls"
n=$(wc -l < "$here/calls" | tr -d ' ')
ckpt=$(sed -n 's/.*"checkpoint_slug": *"\([^"]*\)".*/\1/p' "$bundle/bundle_manifest.json" | head -1)
case "$ckpt" in
  laya_en|laya-en|english) sub="laya" ;;
  laya_multi|laya-multi|multilingual) sub="laya-multilingual" ;;
  minilm*) sub="minilm-nli" ;;
  *) sub="$ckpt" ;;
esac
rows=$(wc -l < "$bundle/data/train.jsonl" | tr -d ' ')
for f in "$LEMMATA_MODELS_DIR/$sub"/*; do
  [ -e "$f" ] && ln -sf "$f" "$art/$(basename "$f")"
done
echo '{"manifest_version": "lemmata-ft-2026.1", "run_id": "fake_native_'"$n"'", "status": "completed",
 "base_model": {"checkpoint_slug": "'"$ckpt"'", "max_len": 128},
 "method": {"mode": "full", "r": 0},
 "dataset_provenance": {"train": {"rows": '"$rows"'}},
 "environment": {"gpu_name": "fake", "wall_time_secs": 2.0}}' > "$art/training_manifest.json"
"#;
    std::fs::write(bin.join("uv"), script).unwrap();
    std::fs::set_permissions(bin.join("uv"), std::fs::Permissions::from_mode(0o755)).unwrap();
}

/// Real-weights probe screening stage -> top-1 promotion to fine-tuning.
/// Skips cleanly when `models/` lacks built-in weights (CI); runs for real on the build box.
#[cfg(unix)]
#[test]
fn probe_stage_runs_on_real_weights_records_ledger_and_screens_top_k() {
    if !native_available(Checkpoint::English) || !native_available(Checkpoint::MiniLmNli) {
        eprintln!("skipping real-weights probe climb test: english or minilm-nli not installed");
        return;
    }
    let dir = synthetic_workdir("probe_real");
    fake_uv_native(&dir);
    let test_sha_before = file_sha256_hex(&dir.join("splits/test.jsonl")).unwrap();

    write_plan(
        &dir,
        json!({}),
        json!([
            {
                "name": "probe_screen",
                "candidates": [
                    {"id": "probe_en", "probe": "english"},
                    {"id": "probe_minilm", "probe": {"checkpoint": "minilm-nli", "chunk_strategy": "truncate-prefix"}}
                ]
            },
            {
                "name": "finetune_winner",
                "top_k_from_previous": 1,
                "finetune_defaults": {"method": "full", "max_len": 128}
            }
        ]),
    );
    let (stdout, _) = ok(&run_bin_native(&dir, &["climb", "run"]));
    assert!(stdout.contains("probe_screen"), "{stdout}");

    // Test split was never modified or scored during probe/selection.
    assert_eq!(
        file_sha256_hex(&dir.join("splits/test.jsonl")).unwrap(),
        test_sha_before
    );

    let recs = ledger_records(&dir);
    let probes: Vec<&Value> = recs.iter().filter(|r| r["kind"] == "probe").collect();
    let fts: Vec<&Value> = recs.iter().filter(|r| r["kind"] == "finetune").collect();
    assert_eq!(probes.len(), 2, "expected 2 probe ledger rows: {recs:?}");
    assert_eq!(
        fts.len(),
        1,
        "top_k_from_previous=1 must fine-tune ONLY the winning probe backbone: {recs:?}"
    );
    assert!(
        recs.iter().all(|r| r["split_eval"] == "val"),
        "test must never be scored in climb run: {recs:?}"
    );

    for p in &probes {
        assert!(p["metrics"]["accuracy"].is_number(), "missing acc: {p}");
        assert!(p["metrics"]["macro_f1"].is_number(), "missing f1: {p}");
        assert!(p["metrics"]["ece"].is_number(), "missing ece: {p}");
        assert!(p["metrics"]["p95_ms"].is_number(), "missing p95_ms: {p}");
        assert!(p["training"].is_null(), "probes cost $0 GPU training: {p}");
        let bundle_rel = p["config"]["probe_bundle"]
            .as_str()
            .expect("probe_bundle path in config");
        let bundle = ProbeBundle::load(&dir.join(bundle_rel)).expect("valid atomic probe bundle");
        assert!(bundle.probes.contains_key("topic"));
        assert!(p["config"]["probe"]["fit_secs"].is_number());
    }

    // Winning fine-tune parent MUST be the top-ranked probe!
    let mut ranked_probes = probes.clone();
    ranked_probes.sort_by(|a, b| {
        b["metrics"]["accuracy"]
            .as_f64()
            .unwrap()
            .total_cmp(&a["metrics"]["accuracy"].as_f64().unwrap())
    });
    let best_probe = ranked_probes[0];
    assert_eq!(
        fts[0]["parent_run_id"], best_probe["run_id"],
        "fine-tune must descend from winning probe"
    );
    assert_eq!(
        fts[0]["config"]["candidate"]["finetune"]["checkpoint"],
        best_probe["model_spec"]
    );

    // Resume skips all 3 runs without re-fitting or re-training!
    let calls_before = lines(&dir.join("bin/calls")).len();
    assert_eq!(calls_before, 1);
    let (resume_out, _) = ok(&run_bin_native(&dir, &["climb", "run", "--resume"]));
    assert!(resume_out.contains("already in the ledger"), "{resume_out}");
    assert_eq!(lines(&dir.join("bin/calls")).len(), 1);

    // Terminal `climb board` surfaces probe screening cleanly.
    let (board_txt, _) = ok(&run_bin_native(&dir, &["climb", "board"]));
    assert!(board_txt.contains("probe"), "{board_txt}");
}

// ============================================================================
// 2. Named data variants at the plan level
// ============================================================================

#[cfg(unix)]
#[test]
fn named_data_variants_share_val_cal_test_enforce_leakage_and_record_ledger() {
    let dir = synthetic_workdir("variants");
    fake_uv(&dir);
    std::fs::create_dir_all(dir.join("variants")).unwrap();

    // Variant 1: raw (= splits/train.jsonl)
    // Variant 2: cleaned (16 rows, disjoint from val/cal/test)
    let raw_lines = lines(&dir.join("splits/train.jsonl"));
    std::fs::write(
        dir.join("variants/train_cleaned.jsonl"),
        raw_lines[..16].join("\n") + "\n",
    )
    .unwrap();
    // Variant 3: teacher-labelled (12 rows with teacher metadata, disjoint from val/cal/test)
    let teacher_lines: Vec<String> = raw_lines[..12]
        .iter()
        .map(|l| {
            let mut v: Value = serde_json::from_str(l).unwrap();
            v["metadata"] =
                json!({"label_source": "teacher:mock:v1", "teacher_confidence": {"topic": 0.9}});
            v.to_string()
        })
        .collect();
    std::fs::write(
        dir.join("variants/train_teacher.jsonl"),
        teacher_lines.join("\n") + "\n",
    )
    .unwrap();

    // 1. Reject undeclared data_variant on candidate or stage.
    write_plan(
        &dir,
        json!({"data_variants": {"raw": "splits/train.jsonl"}}),
        json!([{
            "name": "ft",
            "candidates": [{
                "id": "eb_clean",
                "finetune": {"checkpoint": "eurobert", "max_len": 128},
                "data_variant": "cleaned"
            }]
        }]),
    );
    refused(&run_bin(&dir, &["climb", "run"]), &["cleaned"]);

    // 2. Reject data_variant on eval candidate.
    write_plan(
        &dir,
        json!({"data_variants": {"raw": "splits/train.jsonl"}}),
        json!([{
            "name": "zs",
            "candidates": [{"id": "en", "eval": "english", "data_variant": "raw"}]
        }]),
    );
    refused(&run_bin(&dir, &["climb", "run"]), &["data_variant"]);

    // 3. Reject variant directory whose val.jsonl differs from plan.split_dir/val.jsonl!
    let bad_vdir = dir.join("variants/bad_dir");
    std::fs::create_dir_all(&bad_vdir).unwrap();
    std::fs::copy(dir.join("splits/train.jsonl"), bad_vdir.join("train.jsonl")).unwrap();
    std::fs::write(
        bad_vdir.join("val.jsonl"),
        format!("{}\n", json!({"id": "other", "text": "different val row", "ground_truth": {"topic": "billing"}})),
    )
    .unwrap();
    write_plan(
        &dir,
        json!({"data_variants": {"bad": "variants/bad_dir"}}),
        json!([{
            "name": "ft",
            "candidates": [{
                "id": "eb_bad",
                "finetune": {"checkpoint": "eurobert", "max_len": 128},
                "data_variant": "bad"
            }]
        }]),
    );
    refused(&run_bin(&dir, &["climb", "run"]), &["val.jsonl"]);

    // 4. Reject variant file that leaks a test.jsonl row!
    let leaked = dir.join("variants/train_leaked.jsonl");
    let test_row = lines(&dir.join("splits/test.jsonl"))[0].clone();
    std::fs::write(&leaked, format!("{}\n{test_row}\n", raw_lines.join("\n"))).unwrap();
    write_plan(
        &dir,
        json!({"data_variants": {"leaked": "variants/train_leaked.jsonl"}}),
        json!([{
            "name": "ft",
            "candidates": [{
                "id": "eb_leak",
                "finetune": {"checkpoint": "eurobert", "max_len": 128},
                "data_variant": "leaked"
            }]
        }]),
    );
    refused(&run_bin(&dir, &["climb", "run"]), &["test split"]);

    // 5. Run stage expanding across all 3 valid variants — verify each bundle trains on its OWN
    //    variant rows while sharing IDENTICAL val.jsonl and cal.jsonl SHA-256!
    write_plan(
        &dir,
        json!({
            "data_variants": {
                "raw": "splits/train.jsonl",
                "cleaned": "variants/train_cleaned.jsonl",
                "teacher-labelled": "variants/train_teacher.jsonl"
            }
        }),
        json!([{
            "name": "compare_variants",
            "candidates": [{"id": "eb", "finetune": {"checkpoint": "eurobert", "max_len": 128}}],
            "data_variants": ["raw", "cleaned", "teacher-labelled"]
        }]),
    );
    ok(&run_bin(&dir, &["climb", "run"]));

    let recs = ledger_records(&dir);
    assert_eq!(recs.len(), 3, "expected 3 variant runs: {recs:?}");

    let val_sha_expected = file_sha256_hex(&dir.join("splits/val.jsonl")).unwrap();

    let mut seen_variants = BTreeMap::new();
    let bundle_val_sha_1 = file_sha256_hex(&dir.join("bin/val.1.jsonl")).unwrap();
    let bundle_cal_sha_1 = file_sha256_hex(&dir.join("bin/cal.1.jsonl")).unwrap();
    let test_sha_expected = file_sha256_hex(&dir.join("splits/test.jsonl")).unwrap();
    for (idx, r) in recs.iter().enumerate() {
        let variant = r["config"]["data_variant"]
            .as_str()
            .expect("data_variant in ledger config");
        let rows = r["config"]["train_rows"].as_u64().expect("train_rows");
        seen_variants.insert(variant.to_string(), rows);
        assert_eq!(r["split_sha256"], val_sha_expected);
        // Verify fake_uv bundle copies received identical val & cal across all variants
        // and recorded identical split hashes + expected_test_file_sha256 in bundle_manifest.json!
        let n = idx + 1;
        assert_eq!(
            file_sha256_hex(&dir.join(format!("bin/val.{n}.jsonl"))).unwrap(),
            bundle_val_sha_1
        );
        assert_eq!(
            file_sha256_hex(&dir.join(format!("bin/cal.{n}.jsonl"))).unwrap(),
            bundle_cal_sha_1
        );
        assert_eq!(lines(&dir.join(format!("bin/val.{n}.jsonl"))).len(), 12);
        assert_eq!(lines(&dir.join(format!("bin/cal.{n}.jsonl"))).len(), 8);
        let manifest: Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join(format!("bin/manifest.{n}.json"))).unwrap(),
        )
        .unwrap();
        assert_eq!(manifest["splits"]["val"]["file_sha256"], bundle_val_sha_1);
        assert_eq!(manifest["splits"]["cal"]["file_sha256"], bundle_cal_sha_1);
        assert_eq!(manifest["expected_test_file_sha256"], test_sha_expected);
    }
    assert_eq!(seen_variants.get("raw"), Some(&20));
    assert_eq!(seen_variants.get("cleaned"), Some(&16));
    assert_eq!(seen_variants.get("teacher-labelled"), Some(&12));

    // Verify `climb board` (table + json) surfaces all 3 variants cleanly.
    let (table_out, _) = ok(&run_bin(&dir, &["climb", "board"]));
    for v in ["raw", "cleaned", "teacher-labelled"] {
        assert!(
            table_out.contains(v),
            "missing variant `{v}` in:\n{table_out}"
        );
    }
    let json_rows = stdout_json(&run_bin(&dir, &["climb", "board", "--format", "json"]));
    assert_eq!(json_rows.as_array().unwrap().len(), 3);

    // Verify `climb init --probe --data-variant ... --learning-curve` scaffolds valid JSON plan!
    ok(&run_bin(
        &dir,
        &[
            "climb",
            "init",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "--candidate",
            "eurobert",
            "--probe",
            "--data-variant",
            "raw=splits/train.jsonl",
            "--data-variant",
            "cleaned=variants/train_cleaned.jsonl",
            "--learning-curve",
            "--out",
            "scaffold.json",
        ],
    ));
    let scaffold: ClimbPlan =
        serde_json::from_str(&std::fs::read_to_string(dir.join("scaffold.json")).unwrap()).unwrap();
    assert_eq!(scaffold.data_variants.len(), 2);
    assert!(
        scaffold
            .stages
            .iter()
            .any(|s| s.candidates.iter().any(|c| c.probe.is_some()))
    );
    assert!(scaffold.stages.iter().any(|s| !s.learning_curve.is_empty()));
}

// ============================================================================
// 3. Learning curve (10%, 30%, 100%) locally and via --provider aws
// ============================================================================

#[cfg(unix)]
#[test]
fn learning_curve_10_30_100_trains_deterministic_fractions_and_keeps_splits_unchanged() {
    let dir = synthetic_workdir("lc_local");
    fake_uv(&dir);
    let test_sha = file_sha256_hex(&dir.join("splits/test.jsonl")).unwrap();

    // Stage 1 trains full candidate; Stage 2 runs learning curve [10, 30, 100] on top-1!
    // Expect: Stage 1 trains 100% (20 rows); Stage 2 trains ONLY 10% (2 rows) and 30% (6 rows),
    // skipping redundant retraining of 100%!
    write_plan(
        &dir,
        json!({}),
        json!([
            {
                "name": "full",
                "candidates": [{"id": "eb", "finetune": {"checkpoint": "eurobert", "max_len": 128}}]
            },
            {
                "name": "learning_curve",
                "top_k_from_previous": 1,
                "learning_curve": [10, 30, 100]
            }
        ]),
    );
    ok(&run_bin(&dir, &["climb", "run"]));

    // Exactly 3 fake_uv training calls (100% in stage 1, then 10% and 30% in stage 2 — no duplicate 100%!).
    assert_eq!(lines(&dir.join("bin/calls")).len(), 3);
    assert_eq!(lines(&dir.join("bin/train.1.jsonl")).len(), 20);
    assert_eq!(lines(&dir.join("bin/train.2.jsonl")).len(), 2);
    assert_eq!(lines(&dir.join("bin/train.3.jsonl")).len(), 6);

    // Verify bundle manifests forwarded `--max-train-rows` cleanly.
    let m2: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("bin/manifest.2.json")).unwrap())
            .unwrap();
    let m3: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("bin/manifest.3.json")).unwrap())
            .unwrap();
    assert_eq!(m2["hyperparameters"]["max_train_rows"], "10%");
    assert_eq!(m3["hyperparameters"]["max_train_rows"], "30%");

    // Verify val, cal, and test were NEVER shrunk or touched across 10%, 30%, 100%!
    let bundle_val_sha_1 = file_sha256_hex(&dir.join("bin/val.1.jsonl")).unwrap();
    let bundle_cal_sha_1 = file_sha256_hex(&dir.join("bin/cal.1.jsonl")).unwrap();
    for n in 1..=3 {
        assert_eq!(
            file_sha256_hex(&dir.join(format!("bin/val.{n}.jsonl"))).unwrap(),
            bundle_val_sha_1
        );
        assert_eq!(
            file_sha256_hex(&dir.join(format!("bin/cal.{n}.jsonl"))).unwrap(),
            bundle_cal_sha_1
        );
        assert_eq!(lines(&dir.join(format!("bin/val.{n}.jsonl"))).len(), 12);
        assert_eq!(lines(&dir.join(format!("bin/cal.{n}.jsonl"))).len(), 8);
        let m: Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join(format!("bin/manifest.{n}.json"))).unwrap(),
        )
        .unwrap();
        assert_eq!(m["splits"]["val"]["file_sha256"], bundle_val_sha_1);
        assert_eq!(m["splits"]["cal"]["file_sha256"], bundle_cal_sha_1);
        assert_eq!(m["expected_test_file_sha256"], test_sha);
    }
    assert_eq!(
        file_sha256_hex(&dir.join("splits/test.jsonl")).unwrap(),
        test_sha
    );

    let recs = ledger_records(&dir);
    assert_eq!(recs.len(), 3, "{recs:?}");
    let mut fracs: Vec<(u64, u64)> = recs
        .iter()
        .map(|r| {
            let pct = (r["config"]["train_fraction"].as_f64().unwrap() * 100.0).round() as u64;
            let rows = r["config"]["train_rows"].as_u64().unwrap();
            assert_eq!(r["config"]["source_train_rows"], 20);
            (pct, rows)
        })
        .collect();
    fracs.sort();
    assert_eq!(fracs, [(10, 2), (30, 6), (100, 20)]);

    // Terminal `climb board` surfaces the 10%, 30%, 100% learning curve!
    let (board_out, _) = ok(&run_bin(&dir, &["climb", "board"]));
    assert!(
        board_out.contains("Learning curve")
            && board_out.contains("10%")
            && board_out.contains("30%"),
        "{board_out}"
    );
}

#[cfg(unix)]
#[test]
fn cli_learning_curve_flag_on_climb_run_appends_10_30_100_curve() {
    let dir = synthetic_workdir("lc_cli_flag");
    fake_uv(&dir);
    // Plan has NO learning_curve stage — `--learning-curve` on `climb run` adds it!
    write_plan(
        &dir,
        json!({}),
        json!([{
            "name": "tune",
            "candidates": [{"id": "eb", "finetune": {"checkpoint": "eurobert", "max_len": 128}}]
        }]),
    );
    ok(&run_bin(&dir, &["climb", "run", "--learning-curve"]));
    let recs = ledger_records(&dir);
    assert_eq!(recs.len(), 3, "expected 100%, 10%, 30%: {recs:?}");
    let mut rows: Vec<u64> = recs
        .iter()
        .map(|r| r["config"]["train_rows"].as_u64().unwrap())
        .collect();
    rows.sort();
    assert_eq!(rows, [2, 6, 20]);
}

/// Mock provider verifying `--provider aws` forwards `--max-train-rows` (10%, 30%, 100%)
/// and `data_variants` into remote bundles with distinct job fingerprints and disables pruning
/// on learning-curve stages.
#[test]
fn learning_curve_and_variants_pass_through_remote_provider() {
    // Run inside a dedicated child process? No, use a temp dir + mutex-safe child or direct check:
    // Keep it isolated by testing in its own temp dir via a dedicated subprocess OR using current_dir
    // only when invoked directly via env gate (matching m3_climb_test.rs's `in_own_directory` pattern).
    const FLAG: &str = "LEMMATA_B1_REMOTE_CHILD";
    if std::env::var_os(FLAG).is_none() {
        let dir = synthetic_workdir("remote_lc");
        let exe = std::env::current_exe().unwrap();
        let out = Command::new(exe)
            .env(FLAG, "1")
            .env("LEMMATA_BACKEND", "mock")
            .env("LEMMATA_CACHE_DIR", dir.join("cache"))
            .current_dir(&dir)
            .args([
                "--exact",
                "learning_curve_and_variants_pass_through_remote_provider",
                "--nocapture",
            ])
            .output()
            .unwrap();
        ok(&out);
        return;
    }

    #[derive(Default)]
    struct Captured {
        bundles: Vec<(String, Option<String>, usize, usize)>,
        fingerprints: Vec<String>,
    }

    struct CaptureProvider {
        state: Rc<RefCell<Captured>>,
        budget: BudgetLedger,
    }

    impl ComputeProvider for CaptureProvider {
        fn name(&self) -> &'static str {
            "aws"
        }
        fn estimate_hourly_usd(&self, _: &JobHardwareSpec) -> Result<f64> {
            Ok(0.805)
        }
        fn submit(&self, jobs: &[RemoteJobSpec], opts: &DispatchOpts) -> Result<Vec<JobHandle>> {
            let mut st = self.state.borrow_mut();
            let first = st.bundles.len();
            let launch_id = format!("launch-{first}");
            let job_ids: Vec<String> = (0..jobs.len())
                .map(|i| format!("job-{}", first + i))
                .collect();
            let names: Vec<String> = jobs.iter().map(|s| s.name.clone()).collect();
            let held = serde_json::from_value(json!({
                "id": launch_id,
                "scope": opts.budget_scope,
                "region": "",
                "job_ids": job_ids,
                "names": names,
                "instance_type": "g6.xlarge",
                "reserved_usd": 1.0,
                "hourly_usd": 0.805,
                "max_secs": 3600,
                "created_at": 0,
                "state": "reserved",
            }))?;
            self.budget.reserve(held, opts.budget_usd)?;
            let mut handles = Vec::new();
            for (s, id) in jobs.iter().zip(&job_ids) {
                let bundle_dir = s.bundle_tar.parent().unwrap().join("bundle");
                let manifest: Value = serde_json::from_str(
                    &std::fs::read_to_string(bundle_dir.join("bundle_manifest.json")).unwrap(),
                )
                .unwrap();
                let max_rows = manifest["hyperparameters"]["max_train_rows"]
                    .as_str()
                    .map(str::to_string);
                let train_n = lines(&bundle_dir.join("data/train.jsonl")).len();
                let val_n = lines(&bundle_dir.join("data/val.jsonl")).len();
                st.bundles.push((s.name.clone(), max_rows, train_n, val_n));
                st.fingerprints.push(s.bundle_tar.display().to_string());
                handles.push(JobHandle {
                    name: s.name.clone(),
                    job_id: id.clone(),
                    launch_id: launch_id.clone(),
                    instance_id: launch_id.clone(),
                    instance_type: "g6.xlarge".into(),
                    spot: true,
                    hourly_usd: 0.805,
                    jobs_on_instance: jobs.len(),
                    launched_at: 0,
                    max_secs: 3600,
                });
            }
            Ok(handles)
        }
        fn poll_events(&self, handles: &[JobHandle]) -> Result<Vec<JobTelemetryUpdate>> {
            Ok(handles
                .iter()
                .map(|h| JobTelemetryUpdate {
                    name: h.name.clone(),
                    job_id: h.job_id.clone(),
                    state: JobState::Completed,
                    reason: None,
                    exit_code: Some(0),
                    events: vec![],
                    heartbeat_age_secs: None,
                    uptime_secs: 60,
                    hourly_usd: 0.805,
                    cost_usd: 0.02,
                })
                .collect())
        }
        fn fetch_artifacts(&self, h: &JobHandle, out: &Path) -> Result<()> {
            let art = out.join("artifacts");
            std::fs::create_dir_all(&art)?;
            let bundle_dir = out.join("bundle");
            let rows = lines(&bundle_dir.join("data/train.jsonl")).len();
            let manifest = json!({
                "manifest_version": "lemmata-ft-2026.1",
                "run_id": "remote_fake",
                "status": "completed",
                "base_model": {"checkpoint_slug": "eurobert", "max_len": 128},
                "method": {"mode": "lora", "r": 8},
                "dataset_provenance": {"train": {"rows": rows}},
                "environment": {"gpu_name": "NVIDIA L4", "wall_time_secs": 60.0}
            });
            std::fs::write(art.join("training_manifest.json"), manifest.to_string())?;
            let mut bytes = 2u64.to_le_bytes().to_vec();
            bytes.extend_from_slice(b"{}");
            std::fs::write(art.join("adapter_model.safetensors"), bytes)?;
            std::fs::write(art.join("adapter_config.json"), r#"{"peft_type": "LORA"}"#)?;
            let _ = self.budget.settle(&h.launch_id, Some(60));
            Ok(())
        }
        fn cancel(&self, h: &JobHandle) -> Result<()> {
            self.budget.settle(&h.launch_id, Some(60)).map(drop)
        }
        fn list_active(&self) -> Result<Vec<ActiveInstance>> {
            Ok(vec![])
        }
        fn gc(&self, _: Duration) -> Result<GcReport> {
            unreachable!()
        }
    }

    let dir = Path::new(".");
    let raw_lines = lines(&dir.join("splits/train.jsonl"));
    std::fs::create_dir_all(dir.join("variants")).unwrap();
    std::fs::write(
        dir.join("variants/cleaned.jsonl"),
        raw_lines[..10].join("\n") + "\n",
    )
    .unwrap();

    write_plan(
        dir,
        json!({"data_variants": {"cleaned": "variants/cleaned.jsonl"}}),
        json!([{
            "name": "lc_remote",
            "candidates": [{
                "id": "eb_clean",
                "finetune": {"checkpoint": "eurobert", "max_len": 128},
                "data_variant": "cleaned"
            }],
            "learning_curve": [10, 30, 100]
        }]),
    );

    let captured = Rc::new(RefCell::new(Captured::default()));
    let budget = BudgetLedger::new("runs/.budget_reservations.json");
    let opts = RunOptions {
        plan: "climb.json".into(),
        budget_usd: None,
        max_hours: None,
        resume: false,
        cpu: false,
        smoke_test: false,
        gpu_hourly_usd: None,
        allow_leakage: false,
        learning_curve: false,
        remote: Some(Remote {
            provider: Box::new(CaptureProvider {
                state: captured.clone(),
                budget: budget.clone(),
            }),
            budget,
            on: RemoteArgs::default(),
            dispatch: DispatchOpts {
                max_parallel: 3,
                poll_every: Duration::from_millis(1),
                ..DispatchOpts::default()
            },
            // Even when pruning is enabled, learning_curve stages must NOT prune 10%/30% runs!
            prune: Some(Prune {
                after_epoch: 1.0,
                margin: 0.01,
            }),
        }),
    };
    let outcome = climb::run(&opts).unwrap();
    assert!(matches!(outcome, ClimbOutcome::Done));

    let st = captured.borrow();
    assert_eq!(
        st.bundles.len(),
        3,
        "expected 3 remote jobs: {:?}",
        st.bundles
    );
    let mut got: Vec<(Option<String>, usize, usize)> = st
        .bundles
        .iter()
        .map(|(_, m, tr, vl)| (m.clone(), *tr, *vl))
        .collect();
    got.sort_by_key(|(_, tr, _)| *tr);
    // `cleaned` has 10 rows -> 10% = 1, 30% = 3, 100% = 10; val ALWAYS stays 12!
    assert_eq!(
        got,
        [
            (Some("10%".into()), 1, 12),
            (Some("30%".into()), 3, 12),
            (None, 10, 12),
        ]
    );

    let recs = ledger_records(dir);
    assert_eq!(recs.len(), 3);
    assert!(
        recs.iter()
            .all(|r| r["config"]["data_variant"] == "cleaned")
    );
}

// ============================================================================
// 4. `climb board --html-out` rendering + `--json` parity + security
// ============================================================================

#[test]
fn climb_board_html_renders_probe_variants_learning_curve_with_json_parity() {
    let dir = synthetic_workdir("html_b1");
    let ledger_path = dir.join("runs/climb.jsonl");
    let plan_path = dir.join("climb.json");
    let html_path = dir.join("reports/b1_board.html");

    let plan = json!({
        "version": 1,
        "split_dir": "splits",
        "schema": "schema.json",
        "ledger": "runs/climb.jsonl",
        "rates": Rates::default(),
        "objective": "accuracy",
        "data_variants": {
            "raw": "splits/train.jsonl",
            "cleaned": "variants/train_cleaned.jsonl",
            "teacher-labelled": "variants/train_teacher.jsonl"
        },
        "stages": []
    });
    std::fs::write(&plan_path, serde_json::to_string_pretty(&plan).unwrap()).unwrap();

    // 1. Stock baseline
    let mut stock = make_record(
        "climb",
        "stock_a1b2c3d4e501",
        "stock",
        "multilingual",
        [0.440, 0.390, 1.120, 0.245, 29.0, 0.015],
        None,
    );
    stock.config["candidate"]["eval"] = json!("multilingual");

    // 2. Frozen-embedding probes (two backbones, $0 GPU spend)
    let mut probe_eb = make_record(
        "probe",
        "probe_eurobert_a1b2c3d4e502",
        "probe_eurobert",
        "eurobert",
        [0.725, 0.718, 0.540, 0.068, 12.4, 0.004],
        None,
    );
    probe_eb.config["probe"] = json!({
        "checkpoint": "eurobert",
        "fit_secs": 1.8,
        "gold_rows": 164,
        "teacher_rows": 0,
        "mode": "plain"
    });
    probe_eb.config["data_variant"] = json!("raw");
    probe_eb.config["train_rows"] = json!(164);

    let mut probe_en = make_record(
        "probe",
        "probe_english_a1b2c3d4e503",
        "probe_english",
        "english",
        [0.650, 0.635, 0.690, 0.091, 28.5, 0.010],
        None,
    );
    probe_en.config["probe"] = json!({
        "checkpoint": "english",
        "fit_secs": 2.3,
        "gold_rows": 164,
        "teacher_rows": 0,
        "mode": "residual"
    });
    probe_en.config["data_variant"] = json!("raw");
    probe_en.config["train_rows"] = json!(164);

    // 3. Fine-tunes across 3 named data variants (raw, cleaned, teacher-labelled)
    let mut ft_raw = make_record(
        "finetune",
        "eb_raw_a1b2c3d4e504",
        "eb_raw",
        "eurobert+runs/climb/eb_raw/artifacts",
        [0.780, 0.774, 0.455, 0.072, 13.1, 0.0038],
        Some(0.006),
    );
    ft_raw.config["data_variant"] = json!("raw");
    ft_raw.config["train_rows"] = json!(164);
    ft_raw.config["source_train_rows"] = json!(164);
    ft_raw.config["train_fraction"] = json!(1.0);

    let mut ft_cleaned = make_record(
        "finetune",
        "eb_cleaned_a1b2c3d4e505",
        "eb_cleaned",
        "eurobert+runs/climb/eb_cleaned/artifacts",
        [0.825, 0.821, 0.372, 0.051, 13.0, 0.0035],
        Some(0.006),
    );
    ft_cleaned.config["data_variant"] = json!("cleaned");
    ft_cleaned.config["train_rows"] = json!(152);
    ft_cleaned.config["source_train_rows"] = json!(152);
    ft_cleaned.config["train_fraction"] = json!(1.0);

    let mut ft_teacher = make_record(
        "finetune",
        "eb_teacher_a1b2c3d4e506",
        "eb_teacher",
        "eurobert+runs/climb/eb_teacher/artifacts",
        [0.860, 0.856, 0.312, 0.041, 13.2, 0.0034],
        Some(0.008),
    );
    ft_teacher.config["data_variant"] = json!("teacher-labelled");
    ft_teacher.config["train_rows"] = json!(320);
    ft_teacher.config["source_train_rows"] = json!(320);
    ft_teacher.config["train_fraction"] = json!(1.0);

    // 4. Learning curve runs (10%, 30%, 100%) on `teacher-labelled`
    let mut lc10 = make_record(
        "finetune",
        "eb_teacher_rows-10pct_a1b2c3d4e507",
        "eb_teacher_rows-10pct",
        "eurobert+runs/climb/lc10/artifacts",
        [0.610, 0.601, 0.720, 0.095, 13.1, 0.0049],
        Some(0.002),
    );
    lc10.config["data_variant"] = json!("teacher-labelled");
    lc10.config["train_rows"] = json!(32);
    lc10.config["source_train_rows"] = json!(320);
    lc10.config["train_fraction"] = json!(0.10);
    lc10.config["learning_curve"] = json!(true);

    let mut lc30 = make_record(
        "finetune",
        "eb_teacher_rows-30pct_a1b2c3d4e508",
        "eb_teacher_rows-30pct",
        "eurobert+runs/climb/lc30/artifacts",
        [0.765, 0.759, 0.490, 0.064, 13.1, 0.0040],
        Some(0.004),
    );
    lc30.config["data_variant"] = json!("teacher-labelled");
    lc30.config["train_rows"] = json!(96);
    lc30.config["source_train_rows"] = json!(320);
    lc30.config["train_fraction"] = json!(0.30);
    lc30.config["learning_curve"] = json!(true);

    for r in [
        &stock,
        &probe_eb,
        &probe_en,
        &ft_raw,
        &ft_cleaned,
        &ft_teacher,
        &lc10,
        &lc30,
    ] {
        ledger::append(&ledger_path, r).unwrap();
    }

    let (json_only, _) = ok(&run_bin(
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
    let (json_with_html, _) = ok(&run_bin(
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
    assert_eq!(json_only, json_with_html, "exact --json parity required");

    let html = std::fs::read_to_string(&html_path).unwrap();
    let elems = check_html_security_and_svg(&html);

    let (main_part, folded_part) = html
        .split_once("<div class=\"folded\">")
        .expect("folded details");

    // Headline picks best overall (`eb_teacher`)
    assert!(main_part.contains("Best: eb_teacher."), "{main_part}");

    // Probe screening section present with frozen-embedding comparison, Mode before track,
    // plain-English glossary, and no duplicate accuracy in subtitle prose.
    assert!(
        main_part.contains("Frozen-embedding probe"),
        "missing probe screening section in HTML"
    );
    assert!(main_part.contains("probe_eurobert") && main_part.contains("72.5 %"));
    assert!(main_part.contains("probe_english") && main_part.contains("65.0 %"));
    assert!(
        main_part.contains("Mode: plain fits a linear head on frozen embeddings alone"),
        "missing plain-English Mode glossary"
    );
    assert!(
        main_part.contains("Fit: CPU wall time to fit the probe."),
        "missing plain-English Fit glossary"
    );
    let probe_sec = main_part
        .split("<h2 id=\"sec-probes\">")
        .nth(1)
        .and_then(|s| s.split("</section>").next())
        .expect("probe section");
    let mode_th = probe_sec.find("<th scope=\"col\">Mode</th>").unwrap();
    let track_th = probe_sec
        .find("<th scope=\"col\" class=\"track-col\">")
        .unwrap();
    assert!(
        mode_th < track_th,
        "Mode column should appear before track-col so numeric vs stock does not abut text Mode"
    );
    let probe_note = probe_sec
        .split("<p class=\"note\">")
        .nth(1)
        .and_then(|s| s.split("</p>").next())
        .expect("probe note");
    assert!(
        !probe_note.contains("72.5"),
        "probe subtitle should not repeat Row 1 accuracy (72.5 %): {probe_note}"
    );

    // Named data variants section present with all 3 variants + shared-split note
    assert!(
        main_part.contains("Data variants"),
        "missing Data variants section in HTML"
    );
    for v in ["raw", "cleaned", "teacher-labelled"] {
        assert!(main_part.contains(v), "missing variant {v} in HTML");
    }
    assert!(
        main_part.contains("identical val") || main_part.contains("same val"),
        "missing shared split assurance note"
    );

    // Learning curve chart present with 10%, 30%, 100% row counts (32, 96, 320) and hollow stock ring
    assert!(main_part.contains("Learning curve"));
    assert!(
        main_part.contains("32 rows")
            && main_part.contains("96 rows")
            && main_part.contains("320 rows"),
        "learning curve missing row counts 32 / 96 / 320"
    );
    assert!(
        main_part.contains("10 %") && main_part.contains("30 %") && main_part.contains("100 %"),
        "learning curve missing 10% / 30% / 100% labels"
    );
    let lc_sec = main_part
        .split("Learning curve over row counts.")
        .next()
        .and_then(|s| s.rsplit("<figure>").next())
        .expect("learning curve figure");
    assert!(
        lc_sec.contains("class=\"ring-base\""),
        "learning curve 0-row stock origin should be a hollow grey ring: {lc_sec}"
    );

    // Zero 4-decimal numbers or raw hashes in main view!
    assert!(!main_part.contains("a1b2c3d4e506"));
    let main_visible: String = elems
        .iter()
        .filter(|e| !matches!(e.tag.as_str(), "style" | "title" | "meta"))
        .map(|e| e.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    let main_only = main_visible
        .split("All numbers")
        .next()
        .unwrap_or(&main_visible);
    assert_eq!(
        has_four_decimal_number(main_only),
        None,
        "4-decimal leaked to main view: {main_only}"
    );

    // Folded details record data variants & full IDs
    assert!(folded_part.contains("eb_teacher_a1b2c3d4e506"));
    assert!(folded_part.contains("teacher-labelled"));

    // All `Next:` commands parse cleanly with the real CLI parser!
    for cmd in elems
        .iter()
        .filter(|e| e.tag == "code" && e.get("class") == "cmd")
        .map(|e| e.text.as_str())
    {
        let argv: Vec<&str> = cmd.split_whitespace().collect();
        Cli::try_parse_from(&argv).unwrap_or_else(|e| panic!("invalid Next command `{cmd}`: {e}"));
    }

    // Hostile XSS/RTL variant names and probe IDs stay strictly escaped!
    let mut hostile_probe = probe_eb.clone();
    hostile_probe.run_id = format!("p_{HOSTILE}");
    hostile_probe.config["candidate"]["id"] = json!(HOSTILE);
    hostile_probe.config["data_variant"] = json!(HOSTILE);
    hostile_probe.config["probe"]["mode"] = json!(HOSTILE);
    let board = ledger::board_rows(vec![hostile_probe.clone()], Metric::Accuracy, &[], false);
    let hostile_html = render_board_html(&ClimbBoardHtmlOptions {
        all_records: &[hostile_probe],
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
    check_html_security_and_svg(&hostile_html);
}

#[test]
fn probe_winner_survives_confirm_fraction_and_finalize() {
    if !native_available(Checkpoint::MiniLmNli) {
        return;
    }
    let dir = synthetic_workdir("probe_confirm");
    let splits = dir.join("splits");
    let schema = dir.join("schema.json");
    let plan_path = dir.join("confirm_probe.json");
    let ledger_path = dir.join("runs/confirm_probe.jsonl");
    let plan = json!({
        "version": 1,
        "split_dir": splits,
        "schema": schema,
        "ledger": "runs/confirm_probe.jsonl",
        "objective": "accuracy",
        "confirm_fraction": 0.3,
        "stages": [
            {
                "name": "probe_only",
                "candidates": [
                    {"id": "stock_minilm", "eval": "minilm-nli"},
                    {"id": "probe_minilm", "probe": "minilm-nli"}
                ]
            }
        ]
    });
    std::fs::write(&plan_path, serde_json::to_string_pretty(&plan).unwrap()).unwrap();

    let (stdout, stderr) = ok(&run_bin_native(
        &dir,
        &["climb", "run", "--plan", plan_path.to_str().unwrap()],
    ));
    assert!(
        stdout.contains("Every stage ran"),
        "confirm_fraction probe run failed:\nstdout={stdout}\nstderr={stderr}"
    );
    let records = ledger::read(&ledger_path).unwrap();
    let probe_rec = records
        .iter()
        .find(|r| r.kind == "probe")
        .expect("probe record");
    let stock_rec = records
        .iter()
        .find(|r| r.kind == "climb")
        .expect("stock baseline record");
    assert!(
        probe_rec.locked_test_verified_clean,
        "locked_test_verified_clean should be true when split_dir/test.jsonl exists"
    );
    let confirm_rec = records
        .iter()
        .find(|r| {
            r.kind == "climb_confirm" && r.parent_run_id.as_deref() == Some(&probe_rec.run_id)
        })
        .expect("confirm_fraction must produce a climb_confirm record for the probe");
    assert!(
        confirm_rec.config["probe_bundle"].is_string(),
        "climb_confirm must preserve probe_bundle so fingerprint/scoring uses the probe"
    );

    let (fin_out, fin_err) = ok(&run_bin_native(
        &dir,
        &[
            "climb",
            "finalize",
            "--plan",
            plan_path.to_str().unwrap(),
            "--test",
            splits.join("test.jsonl").to_str().unwrap(),
            "--run",
            &probe_rec.run_id,
            "--baseline",
            &stock_rec.run_id,
            "--format",
            "json",
        ],
    ));
    let fin_json: Value = serde_json::from_str(&fin_out)
        .unwrap_or_else(|e| panic!("finalize JSON invalid: {e}\n{fin_out}\n{fin_err}"));
    assert!(fin_json["search_trials_count"].as_u64().unwrap_or(0) >= 1);

    // Also verify locked_test_verified_clean is false when split_dir has no test.jsonl.
    let d2 = synthetic_workdir("probe_notest");
    let sp2 = d2.join("splits");
    std::fs::remove_file(sp2.join("test.jsonl")).unwrap();
    let p2 = d2.join("no_test.json");
    let l2 = d2.join("runs/no_test.jsonl");
    std::fs::write(
        &p2,
        serde_json::to_string_pretty(&json!({
            "version": 1,
            "split_dir": sp2,
            "schema": d2.join("schema.json"),
            "ledger": "runs/no_test.jsonl",
            "objective": "accuracy",
            "stages": [{"name": "p", "candidates": [{"id": "probe_minilm", "probe": "minilm-nli"}]}]
        }))
        .unwrap(),
    )
    .unwrap();
    ok(&run_bin_native(
        &d2,
        &["climb", "run", "--plan", p2.to_str().unwrap()],
    ));
    let recs2 = ledger::read(&l2).unwrap();
    let p_rec2 = recs2
        .iter()
        .find(|r| r.kind == "probe")
        .expect("probe record");
    assert!(
        !p_rec2.locked_test_verified_clean,
        "locked_test_verified_clean must be false when test.jsonl is absent"
    );
}

#[test]
fn data_variants_enforce_cal_val_leakage_and_reject_unsafe_names() {
    let dir = synthetic_workdir("var_sec");
    let splits = dir.join("splits");
    let schema = dir.join("schema.json");

    // 1. Unsafe variant names (`.`, `..`, `.hidden`, `a..b`, `../x`) rejected by ClimbPlan::load
    let ok_variant = dir.join("ok_train.jsonl");
    std::fs::copy(splits.join("train.jsonl"), &ok_variant).unwrap();
    for bad in [".", "..", ".hidden", "a..b", "../escape"] {
        let bad_plan = dir.join(format!("bad_var_{}.json", bad.replace(['.', '/'], "_")));
        std::fs::write(
            &bad_plan,
            serde_json::to_string_pretty(&json!({
                "version": 1,
                "split_dir": splits,
                "schema": schema,
                "ledger": "runs/l.jsonl",
                "data_variants": { bad: ok_variant },
                "stages": []
            }))
            .unwrap(),
        )
        .unwrap();
        let err = ClimbPlan::load(&bad_plan).unwrap_err();
        assert!(
            format!("{err:#}").contains("Data variant name"),
            "expected unsafe variant name error for `{bad}`, got: {err:#}"
        );
    }

    // 2. Unsafe candidate id `..` / `.bad` rejected by ClimbPlan::load
    for bad_id in [".", "..", ".lead", "a..b"] {
        let bad_plan = dir.join(format!("bad_cid_{}.json", bad_id.replace('.', "_")));
        std::fs::write(
            &bad_plan,
            serde_json::to_string_pretty(&json!({
                "version": 1,
                "split_dir": splits,
                "schema": schema,
                "ledger": "runs/l.jsonl",
                "stages": [{"name": "s", "candidates": [{"id": bad_id, "eval": "english"}]}]
            }))
            .unwrap(),
        )
        .unwrap();
        let err = ClimbPlan::load(&bad_plan).unwrap_err();
        assert!(
            format!("{err:#}").contains("Candidate id"),
            "expected unsafe candidate id error for `{bad_id}`, got: {err:#}"
        );
    }

    // 3. CLI `--data-variant` rejects malformed, empty, duplicate, and traversal names
    let ok_path = ok_variant.to_str().unwrap();
    let bad_flags = [
        "noequals".to_string(),
        "=path.jsonl".to_string(),
        "raw=".to_string(),
        format!("..={ok_path}"),
        format!("../x={ok_path}"),
    ];
    for bad_flag in &bad_flags {
        let out = run_bin(
            &dir,
            &[
                "climb",
                "init",
                "--split-dir",
                splits.to_str().unwrap(),
                "--schema",
                schema.to_str().unwrap(),
                "--out",
                dir.join("cli_bad.json").to_str().unwrap(),
                "--data-variant",
                bad_flag,
            ],
        );
        assert!(
            !out.status.success(),
            "expected CLI failure for --data-variant `{bad_flag}`"
        );
    }
    let dup_out = run_bin(
        &dir,
        &[
            "climb",
            "init",
            "--split-dir",
            splits.to_str().unwrap(),
            "--schema",
            schema.to_str().unwrap(),
            "--out",
            dir.join("cli_dup.json").to_str().unwrap(),
            "--data-variant",
            &format!("raw={ok_path}"),
            "--data-variant",
            &format!("raw={ok_path}"),
        ],
    );
    assert!(
        !dup_out.status.success(),
        "expected CLI failure for duplicate --data-variant name"
    );

    // 4. Variant leaking 1 row from cal.jsonl is refused without --allow-leakage
    let cal_leak = dir.join("cal_leak.jsonl");
    let train_txt = std::fs::read_to_string(splits.join("train.jsonl")).unwrap();
    let cal_first = std::fs::read_to_string(splits.join("cal.jsonl"))
        .unwrap()
        .lines()
        .next()
        .unwrap()
        .to_string();
    std::fs::write(&cal_leak, format!("{train_txt}{cal_first}\n")).unwrap();
    let cal_plan = dir.join("cal_leak_plan.json");
    std::fs::write(
        &cal_plan,
        serde_json::to_string_pretty(&json!({
            "version": 1,
            "split_dir": splits,
            "schema": schema,
            "ledger": "runs/cal_leak_ledger.jsonl",
            "data_variants": { "cal_dirty": cal_leak },
            "stages": [
                {"name": "p", "candidates": [{"id": "probe_dirty", "probe": "minilm-nli", "data_variant": "cal_dirty"}]}
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    let cal_res = run_bin(
        &dir,
        &["climb", "run", "--plan", cal_plan.to_str().unwrap()],
    );
    assert!(
        !cal_res.status.success(),
        "cal.jsonl row leakage in data_variant must be refused"
    );
    let cal_err = String::from_utf8_lossy(&cal_res.stderr);
    assert!(
        cal_err.contains("cal.jsonl") && cal_err.contains("cal_dirty"),
        "expected cal.jsonl leakage diagnostic, got: {cal_err}"
    );

    // 5. Variant leaking 1 row from val.jsonl is refused without --allow-leakage
    let val_leak = dir.join("val_leak.jsonl");
    let val_first = std::fs::read_to_string(splits.join("val.jsonl"))
        .unwrap()
        .lines()
        .next()
        .unwrap()
        .to_string();
    std::fs::write(&val_leak, format!("{train_txt}{val_first}\n")).unwrap();
    let val_plan = dir.join("val_leak_plan.json");
    std::fs::write(
        &val_plan,
        serde_json::to_string_pretty(&json!({
            "version": 1,
            "split_dir": splits,
            "schema": schema,
            "ledger": "runs/val_leak_ledger.jsonl",
            "data_variants": { "val_dirty": val_leak },
            "stages": [
                {"name": "p", "candidates": [{"id": "probe_val_dirty", "probe": "minilm-nli", "data_variant": "val_dirty"}]}
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    let val_res = run_bin(
        &dir,
        &["climb", "run", "--plan", val_plan.to_str().unwrap()],
    );
    assert!(
        !val_res.status.success(),
        "val.jsonl row leakage in data_variant must be refused"
    );
    let val_err = String::from_utf8_lossy(&val_res.stderr);
    assert!(
        val_err.contains("val.jsonl"),
        "expected val.jsonl leakage diagnostic, got: {val_err}"
    );
}

#[test]
fn probe_only_learning_curve_and_tiny_split_graceful_failure() {
    if !native_available(Checkpoint::MiniLmNli) {
        return;
    }
    let dir = synthetic_workdir("probe_lc_tiny");
    // 20 train rows: 10% -> 2 rows (< 10 minimum for probe fit -> fails gracefully per candidate),
    // 30% -> 6 rows (< 10 minimum -> fails gracefully), while 100% (parent) already succeeded!
    // Also place a trailing eval-only stage to verify `--learning-curve` inserts right after the
    // trainable probe stage (not after the trailing eval-only stage).
    let splits = dir.join("splits");
    let schema = dir.join("schema.json");
    let plan_path = dir.join("probe_lc_tiny.json");
    let ledger_path = dir.join("runs/probe_lc_tiny.jsonl");
    let html_path = dir.join("probe_lc_tiny.html");
    std::fs::write(
        &plan_path,
        serde_json::to_string_pretty(&json!({
            "version": 1,
            "split_dir": splits,
            "schema": schema,
            "ledger": "runs/probe_lc_tiny.jsonl",
            "objective": "accuracy",
            "stages": [
                {
                    "name": "probe_screen",
                    "candidates": [{"id": "probe_minilm", "probe": "minilm-nli"}]
                },
                {
                    "name": "trailing_eval",
                    "candidates": [{"id": "stock_minilm", "eval": "minilm-nli"}]
                }
            ]
        }))
        .unwrap(),
    )
    .unwrap();

    // Run with --learning-curve: 10% and 30% fail gracefully (tiny split < 10 probe rows),
    // zero GPU fine-tunes are spawned, and the 100% probe + trailing eval succeed cleanly.
    let out = run_bin_native(
        &dir,
        &[
            "climb",
            "run",
            "--plan",
            plan_path.to_str().unwrap(),
            "--learning-curve",
        ],
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "tiny 10%/30% probe failures should be reported at end of run"
    );
    assert!(
        stderr.contains("rows-10pct"),
        "expected per-candidate failure for tiny 10% probe: {stderr}"
    );
    let records = ledger::read(&ledger_path).unwrap();
    assert!(
        records.iter().all(|r| r.kind != "finetune"),
        "probe-only --learning-curve must NOT promote into GPU fine-tunes: {records:?}"
    );
    assert!(
        records.iter().any(|r| r.kind == "probe"),
        "100% parent probe should still be recorded"
    );
    assert!(
        records.iter().any(|r| r.kind == "climb"),
        "trailing eval stage should still complete after per-candidate curve failures"
    );

    // `climb board` and `--html-out` render cleanly without crashing!
    let (board_out, _) = ok(&run_bin(
        &dir,
        &[
            "climb",
            "board",
            "--ledger",
            ledger_path.to_str().unwrap(),
            "--plan",
            plan_path.to_str().unwrap(),
            "--html-out",
            html_path.to_str().unwrap(),
        ],
    ));
    assert!(board_out.contains("Probe screening"));
    let html = std::fs::read_to_string(&html_path).unwrap();
    check_html_security_and_svg(&html);
}

#[test]
fn board_no_fake_learning_curve_and_variant_edge_cases() {
    let dir = synthetic_workdir("board_edge");
    let ledger_path = dir.join("runs/variants_only.jsonl");
    let html_path = dir.join("variants_only.html");

    // 1. Three named data variants with 1 run each and DIFFERENT row counts (20, 16, 12):
    //    must NOT blend them into a bogus learning curve in HTML or terminal!
    let mut r_raw = make_record(
        "finetune",
        "eb_raw_b1c2d3e4f501",
        "eb_raw",
        "eurobert+a",
        [0.860, 0.855, 0.310, 0.040, 12.5, 0.0033],
        Some(0.006),
    );
    r_raw.config["data_variant"] = json!("raw");
    r_raw.config["train_rows"] = json!(20);
    r_raw.config["train_fraction"] = json!(1.0);

    let mut r_clean = make_record(
        "finetune",
        "eb_clean_b1c2d3e4f502",
        "eb_cleaned",
        "eurobert+b",
        [0.810, 0.802, 0.390, 0.055, 12.6, 0.0035],
        Some(0.006),
    );
    r_clean.config["data_variant"] = json!("cleaned");
    r_clean.config["train_rows"] = json!(16);
    r_clean.config["train_fraction"] = json!(1.0);

    let mut r_rtl = make_record(
        "finetune",
        "eb_rtl_b1c2d3e4f503",
        "توجيه_الفواتير_العاجلة_run",
        "eurobert+c",
        [0.790, 0.785, 0.420, 0.060, 12.7, 0.0036],
        Some(0.006),
    );
    r_rtl.config["data_variant"] = json!("البيانات_المنقحة");
    r_rtl.config["train_rows"] = json!(12);
    r_rtl.config["train_fraction"] = json!(1.0);

    for r in [&r_raw, &r_clean, &r_rtl] {
        ledger::append(&ledger_path, r).unwrap();
    }

    let (term_out, _) = ok(&run_bin(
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
    assert!(
        !term_out.contains("Learning curve"),
        "single-point variants must not blend into a fake terminal Learning curve:\n{term_out}"
    );
    let html = std::fs::read_to_string(&html_path).unwrap();
    check_html_security_and_svg(&html);
    assert!(
        !html.contains("Learning curve over row counts"),
        "single-point variants must not blend into a fake HTML Learning curve"
    );
    // When `raw` itself wins, its row must render a blue dot (`class="dot-new"`)!
    let dv_sec = html
        .split("Named data variants")
        .nth(1)
        .and_then(|s| s.split("</section>").next())
        .expect("Data variants section");
    assert!(
        dv_sec.contains("class=\"dot-new\""),
        "when `raw` wins, Data variants table must still render a blue winning dot:\n{dv_sec}"
    );
    // RTL variant & run names wrapped in `<bdi>` with `<wbr/>` after underscores
    assert!(
        dv_sec.contains("<bdi>البيانات_<wbr/>المنقحة</bdi>"),
        "RTL data variant should be isolated with <bdi>: {dv_sec}"
    );
    assert!(
        dv_sec.contains("<bdi>توجيه_<wbr/>الفواتير_<wbr/>العاجلة</bdi>_<wbr/>run"),
        "mixed RTL+ASCII run name should isolate RTL segment in <bdi>: {dv_sec}"
    );

    // 2. Variant literally named `"stock"` + NaN sort metric on another variant:
    let stock_base = make_record(
        "climb",
        "stock_b1c2d3e4f510",
        "stock",
        "multilingual",
        [0.500, 0.480, 0.900, 0.180, 25.0, 0.010],
        None,
    );
    let mut var_stock = make_record(
        "finetune",
        "ft_stock_var_b1c2d3e4f511",
        "ft_stock_var",
        "eurobert+s",
        [0.750, 0.740, 0.450, 0.060, 12.5, 0.004],
        Some(0.005),
    );
    var_stock.config["data_variant"] = json!("stock");

    let mut var_nan = make_record(
        "finetune",
        "ft_nan_b1c2d3e4f512",
        "ft_nan",
        "eurobert+n",
        [0.600, 0.590, 0.650, 0.090, 12.8, 0.005],
        Some(0.005),
    );
    var_nan.config["data_variant"] = json!("nan_variant");
    var_nan.metrics.accuracy = Some(0.600);
    var_nan.metrics.macro_f1 = Some(f64::NAN);

    let rows = vec![var_stock.clone(), var_nan.clone(), stock_base.clone()];
    let rendered = render_board_html(&ClimbBoardHtmlOptions {
        all_records: &rows,
        board_rows: &rows,
        sort: Metric::MacroF1,
        constraints: &[],
        pareto_only: false,
        ledger_path: &ledger_path,
        plan_path: None,
        plan: None,
        champion_slices: None,
        include_examples: false,
    });
    check_html_security_and_svg(&rendered);
    let dv2 = rendered
        .split("Named data variants")
        .nth(1)
        .and_then(|s| s.split("</section>").next())
        .expect("Data variants section 2");
    // `stock` variant should rank BEFORE `nan_variant` and show `+25.0 pts` vs baseline (NOT `–`).
    let pos_stock = dv2.find(">stock<").expect("stock variant row");
    let pos_nan = dv2.find("nan_<wbr/>variant").expect("nan variant row");
    assert!(
        pos_stock < pos_nan,
        "NaN sort metric must not sort above finite variant:\n{dv2}"
    );
    assert!(
        dv2.contains("+25.0 pts"),
        "variant named `stock` compared with stock baseline must show +25.0 pts delta:\n{dv2}"
    );
}
