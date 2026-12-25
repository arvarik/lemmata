//! Integration tests for Package P5: per-question metrics & activity timings in `train.py`,
//! live dashboard rendering (`src/ui/progress.rs`), and the U1 Training HTML report
//! (`src/ui/report_html.rs` + `finetune run --html-out`).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use indicatif::{ProgressDrawTarget, TermLike};
use lemmata::ui::html::CSP_STATIC;
use lemmata::ui::progress::{ActivitySecs, Dashboard, Event, JobState, QuestionMetrics};
use lemmata::ui::report_html::{ReportContext, write_training_report_with_options};

const TRAIN_PY: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/src/finetune/templates/train.py"
);

const HOSTILE: &str = "\"><script>alert(1)</script><img src=x onerror=alert(2)> \
    </title></style></svg> \x1b[31m\u{202e}";

#[derive(Clone)]
struct CaptureTerm(Arc<Mutex<Vec<String>>>);

impl CaptureTerm {
    fn new() -> Self {
        Self(Arc::new(Mutex::new(Vec::new())))
    }
    fn snapshot(&self) -> String {
        self.0.lock().unwrap().join("\n")
    }
}

impl std::fmt::Debug for CaptureTerm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CaptureTerm")
    }
}

impl TermLike for CaptureTerm {
    fn width(&self) -> u16 {
        80
    }
    fn height(&self) -> u16 {
        24
    }
    fn move_cursor_up(&self, _: usize) -> std::io::Result<()> {
        Ok(())
    }
    fn move_cursor_down(&self, _: usize) -> std::io::Result<()> {
        Ok(())
    }
    fn move_cursor_right(&self, _: usize) -> std::io::Result<()> {
        Ok(())
    }
    fn move_cursor_left(&self, _: usize) -> std::io::Result<()> {
        Ok(())
    }
    fn write_line(&self, text: &str) -> std::io::Result<()> {
        self.0.lock().unwrap().push(text.to_string());
        Ok(())
    }
    fn write_str(&self, text: &str) -> std::io::Result<()> {
        self.0.lock().unwrap().push(text.to_string());
        Ok(())
    }
    fn clear_line(&self) -> std::io::Result<()> {
        Ok(())
    }
    fn flush(&self) -> std::io::Result<()> {
        Ok(())
    }
}

fn make_rich_artifacts(dir: &Path, questions: &[&str], gpu_util_median: f64) -> PathBuf {
    let artifacts = dir.join("artifacts");
    std::fs::create_dir_all(&artifacts).unwrap();

    let mut pre_pq = serde_json::Map::new();
    let mut best_pq = serde_json::Map::new();
    for (idx, q) in questions.iter().enumerate() {
        let base_acc = 0.34 + 0.12 * (idx % 3) as f64;
        let best_acc = (base_acc + 0.35).min(0.96);
        let base_loss = 1.60 - 0.25 * (idx % 3) as f64;
        let best_loss = (0.44 - 0.10 * (idx % 3) as f64).max(0.11);
        pre_pq.insert(
            (*q).to_string(),
            serde_json::json!({
                "loss": base_loss,
                "true_nll": base_loss + 0.12,
                "accuracy": base_acc,
                "macro_f1": base_acc - 0.02,
                "ece": 0.24,
                "n": 41
            }),
        );
        best_pq.insert(
            (*q).to_string(),
            serde_json::json!({
                "loss": best_loss,
                "true_nll": best_loss + 0.06,
                "accuracy": best_acc,
                "macro_f1": best_acc - 0.01,
                "ece": 0.065,
                "n": 41
            }),
        );
    }

    let manifest = serde_json::json!({
        "manifest_version": "1",
        "run_id": "ft_laya_multi_p5test01",
        "status": "completed",
        "created_by_lemmata_version": "0.3.0",
        "base_model": {
            "checkpoint_slug": "multilingual",
            "repo_id": "convaiinnovations/laya-multilingual",
            "hf_revision": "d271d5625fc09acfb6e28398584275fdbec9134f",
            "max_len": 1024
        },
        "schema": {"schema_sha256": "5c1234abcd"},
        "dataset_provenance": {
            "train": {"rows": 164, "file_sha256": "13e0d55a54214546451914099df401447c3d8abaf6f1fc1045c51907e5f97bf8"},
            "val": {"rows": 41, "file_sha256": "9987e2fb1e59cefd74c3ac19b5c920b5fd763331ae461942c38b162cc00245a4"}
        },
        "method": {
            "mode": "lora",
            "r": 16,
            "lora_alpha": 32,
            "use_rslora": true,
            "lora_dropout": 0.05
        },
        "hyperparameters": {
            "epochs": 8,
            "batch_size": 16,
            "grad_accum": 2,
            "effective_batch_size": 32,
            "precision": "bf16",
            "attn_implementation": "sdpa",
            "lr_lora": 0.00015,
            "lr_head": 0.0001,
            "weight_decay": 0.01,
            "warmup_ratio": 0.08,
            "seed": 42,
            "label_smoothing": 0.02,
            "neftune_alpha": 5.0,
            "class_weights": "none",
            "focal_gamma": 0.0
        },
        "results": {
            "best_step": 40,
            "last_step": 64,
            "total_steps_planned": 64,
            "early_stopped": true,
            "patience": 3,
            "bad_evals": 3,
            "diverged": null,
            "val_eval_rows": 41,
            "val_total_rows": 41,
            "val_pre_train": {"nll": 1.297, "true_nll": 1.609, "accuracy": 0.423, "macro_f1": 0.394, "ece": 0.333},
            "val_best_raw": {"nll": 0.321, "true_nll": 0.468, "accuracy": 0.764, "macro_f1": 0.758, "ece": 0.069},
            "val_pre_train_per_question": pre_pq,
            "val_best_per_question": best_pq,
            "cal_post_temp": {
                "fitted_temperatures": {"choice:3-5": 1.246, "noul:2": 0.575},
                "ece": 0.072
            }
        },
        "environment": {
            "gpu_name": "NVIDIA L4",
            "vram_gb": 22.1,
            "torch_version": "2.6.0+cu126",
            "wall_time_secs": 35.2,
            "eval_passes": 9,
            "median_gpu_util_pct": gpu_util_median,
            "peak_gpu_util_pct": (gpu_util_median + 20.0).min(100.0),
            "peak_vram_gb": 2.04,
            "median_tok_per_sec": 11095.0,
            "peak_host_rss_gb": 1.85,
            "activity_secs": {
                "forward_backward": 18.4,
                "load_setup": 8.5,
                "batching_tokens": 4.0,
                "validation": 2.8,
                "checkpoints": 1.5
            }
        },
        "artifacts": {
            "adapter_safetensors_sha256": "2ad66aea270407890b7fd1aacf55b5884ee36949a648de1248bada9cac780b6e"
        }
    });
    std::fs::write(
        artifacts.join("training_manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let mut ev_lines = String::new();
    // Step 0 eval
    ev_lines.push_str(
        &serde_json::json!({
            "event": "eval",
            "run_id": "ft_laya_multi_p5test01",
            "step": 0,
            "elapsed_s": 8.8,
            "val_loss": 1.297,
            "val_true_nll": 1.609,
            "val_acc": 0.423,
            "val_macro_f1": 0.394,
            "val_ece": 0.333,
            "is_best": true,
            "bad_evals": 0,
            "patience": 3,
            "per_question": pre_pq
        })
        .to_string(),
    );
    ev_lines.push('\n');

    for k in 1..=8u64 {
        let step = k * 8;
        let frac = (k as f64 / 5.0).min(1.0);
        let mut tq = serde_json::Map::new();
        let mut pq = serde_json::Map::new();
        for (idx, q) in questions.iter().enumerate() {
            let base_acc = 0.34 + 0.12 * (idx % 3) as f64;
            let best_acc = (base_acc + 0.35).min(0.96);
            let acc = base_acc + (best_acc - base_acc) * frac;
            let base_loss = 1.60 - 0.25 * (idx % 3) as f64;
            let best_loss = (0.44 - 0.10 * (idx % 3) as f64).max(0.11);
            let loss = base_loss + (best_loss - base_loss) * frac + if k > 5 { 0.04 } else { 0.0 };
            tq.insert((*q).to_string(), serde_json::json!((loss * 0.85).max(0.05)));
            pq.insert(
                (*q).to_string(),
                serde_json::json!({
                    "loss": loss,
                    "true_nll": loss + 0.06,
                    "accuracy": acc,
                    "macro_f1": (acc - 0.01).max(0.0),
                    "ece": 0.07,
                    "n": 41
                }),
            );
        }
        let tr_loss = (1.35 * (1.0 - 0.85 * (k as f64 / 8.0))).max(0.09);
        let util = (gpu_util_median + ((k as i64 % 3) - 1) as f64 * 8.0).clamp(5.0, 99.0);
        ev_lines.push_str(
            &serde_json::json!({
                "event": "step",
                "run_id": "ft_laya_multi_p5test01",
                "step": step,
                "total_steps": 64,
                "elapsed_s": 8.8 + k as f64 * 3.2,
                "train_loss": tr_loss,
                "tok_per_sec": 11095.0,
                "gpu_vram_gb": 2.04,
                "gpu_vram_total_gb": 22.1,
                "gpu_util_pct": util,
                "train_loss_per_question": tq,
                "activity_secs": {
                    "forward_backward": 2.3 * k as f64,
                    "load_setup": 8.5,
                    "batching_tokens": 0.5 * k as f64,
                    "validation": 0.35 * k as f64,
                    "checkpoints": 0.18 * k as f64
                }
            })
            .to_string(),
        );
        ev_lines.push('\n');

        let val_loss = if k == 5 {
            0.321
        } else if k < 5 {
            1.297 - 0.19 * k as f64
        } else {
            0.355
        };
        let val_acc = 0.423 + (0.764 - 0.423) * frac;
        ev_lines.push_str(
            &serde_json::json!({
                "event": "eval",
                "run_id": "ft_laya_multi_p5test01",
                "step": step,
                "elapsed_s": 9.0 + k as f64 * 3.2,
                "val_loss": val_loss,
                "val_true_nll": val_loss + 0.15,
                "val_acc": val_acc,
                "val_macro_f1": val_acc - 0.006,
                "val_ece": 0.069,
                "is_best": k <= 5,
                "bad_evals": k.saturating_sub(5),
                "patience": 3,
                "per_question": pq
            })
            .to_string(),
        );
        ev_lines.push('\n');
    }

    std::fs::write(artifacts.join("events.jsonl"), ev_lines).unwrap();
    artifacts
}

#[test]
fn event_parse_reads_per_question_and_activity_secs_with_legacy_fallback() {
    let rich = Event::parse(
        r#"{"event":"eval","run_id":"r1","step":40,"val_loss":0.318,"val_acc":0.764,"per_question":{"department":{"loss":0.438,"true_nll":0.501,"accuracy":0.707,"macro_f1":0.695,"ece":0.06,"n":41},"needs_human":{"loss":0.114,"accuracy":0.951,"n":41}},"activity_secs":{"forward_backward":18.4,"load_setup":8.5,"batching_tokens":4.0,"validation":2.8,"checkpoints":1.5}}"#,
    )
    .expect("parse rich eval event");
    let pq = rich.per_question.as_ref().expect("per_question");
    assert_eq!(pq.len(), 2);
    assert_eq!(pq["department"].accuracy, Some(0.707));
    assert_eq!(pq["department"].loss, Some(0.438));
    assert_eq!(pq["department"].n, Some(41));
    assert_eq!(pq["needs_human"].accuracy, Some(0.951));
    let act: &ActivitySecs = rich.activity_secs.as_ref().expect("activity_secs");
    assert!((act.forward_backward - 18.4).abs() < 1e-6);
    assert!((act.total() - 35.2).abs() < 1e-6);

    // Legacy event lacking both fields still parses cleanly with `None`.
    let legacy = Event::parse(r#"{"event":"eval","step":10,"val_loss":0.5,"val_acc":0.7}"#)
        .expect("parse legacy event");
    assert!(legacy.per_question.is_none());
    assert!(legacy.activity_secs.is_none());

    // Ensure QuestionMetrics & ActivitySecs handle NaN from Python gracefully.
    let with_nan = Event::parse(
        r#"{"event":"eval","step":10,"per_question":{"q":{"loss":NaN,"accuracy":0.5,"n":10}}}"#,
    )
    .expect("parse python NaN event");
    let q: &QuestionMetrics = &with_nan.per_question.unwrap()["q"];
    assert_eq!(q.accuracy, Some(0.5));
    assert!(q.loss.is_none_or(|v| v.is_nan()));
}

#[test]
fn dashboard_displays_compact_per_question_and_activity_lines_within_80_cols() {
    let term = CaptureTerm::new();
    let target = ProgressDrawTarget::term_like_with_hz(Box::new(term.clone()), 100);
    let mut dash = Dashboard::with_terminal(
        "finetune run",
        target,
        Box::new(|| (24, 80)),
        Box::new(Vec::new()),
    );
    let t0 = Instant::now();
    dash.add_job("ft_p5", None);
    dash.state("ft_p5", JobState::Running, "");

    let step_ev = Event::parse(
        r#"{"event":"step","run_id":"ft_p5","step":32,"total_steps":64,"elapsed_s":20.0,"train_loss":0.25,"tok_per_sec":11095,"activity_secs":{"forward_backward":10.4,"load_setup":4.8,"batching_tokens":2.2,"validation":1.6,"checkpoints":1.0}}"#,
    )
    .unwrap();
    let eval_ev = Event::parse(
        r#"{"event":"eval","run_id":"ft_p5","step":32,"val_loss":0.318,"val_acc":0.764,"val_macro_f1":0.758,"is_best":true,"per_question":{"department":{"loss":0.438,"accuracy":0.707,"n":41},"needs_human":{"loss":0.114,"accuracy":0.951,"n":41},"urgency":{"loss":0.402,"accuracy":0.634,"n":41}}}"#,
    )
    .unwrap();
    dash.event("ft_p5", &step_ev);
    dash.event("ft_p5", &eval_ev);
    dash.tick(t0 + Duration::from_secs(20));

    let out = term.snapshot();
    assert!(
        out.contains("department") && out.contains("70.7%"),
        "expected per-question accuracy on live dashboard:\n{out}"
    );
    assert!(
        out.contains("train") && out.contains("52%"),
        "expected activity timing shares on live dashboard:\n{out}"
    );
    for line in out.lines() {
        assert!(
            line.chars().count() <= 80,
            "dashboard line exceeded 80 cols ({} chars): {line:?}",
            line.chars().count()
        );
    }

    // Rev-P5 #6: leading question with NaN metrics must not emit `"  val: | q2"`, and fresher
    // Eval/Done `activity_secs` must supersede stale Step timings.
    let term2 = CaptureTerm::new();
    let target2 = ProgressDrawTarget::term_like_with_hz(Box::new(term2.clone()), 100);
    let mut dash2 = Dashboard::with_terminal(
        "finetune run",
        target2,
        Box::new(|| (24, 80)),
        Box::new(Vec::new()),
    );
    dash2.add_job("ft_edge", None);
    dash2.state("ft_edge", JobState::Running, "");
    dash2.event(
        "ft_edge",
        &Event::parse(
            r#"{"event":"step","run_id":"ft_edge","step":10,"total_steps":20,"elapsed_s":10.0,"train_loss":0.4,"activity_secs":{"forward_backward":9.0,"load_setup":1.0,"batching_tokens":0.0,"validation":0.0,"checkpoints":0.0}}"#,
        )
        .unwrap(),
    );
    dash2.event(
        "ft_edge",
        &Event::parse(
            r#"{"event":"eval","run_id":"ft_edge","step":10,"val_loss":0.3,"val_acc":0.8,"is_best":true,"per_question":{"a_nan":{"loss":NaN,"n":10},"z_ok":{"loss":0.25,"accuracy":0.8,"n":10}},"activity_secs":{"forward_backward":9.0,"load_setup":1.0,"batching_tokens":0.0,"validation":10.0,"checkpoints":0.0}}"#,
        )
        .unwrap(),
    );
    dash2.tick(t0 + Duration::from_secs(25));
    let out2 = term2.snapshot();
    assert!(
        !out2.contains("val: |"),
        "skipped NaN first question must not leave leading pipe:\n{out2}"
    );
    assert!(
        out2.contains("val: z_ok 80.0%") && out2.contains("val 50%"),
        "expected fresh Eval activity_secs (val 50%) and clean z_ok:\n{out2}"
    );
}

const TAGS: &str = "html head meta title style body header main footer h1 h2 h3 p div span \
    strong code pre bdi a section figure figcaption details summary ol ul li table thead tbody \
    tr th td wbr fieldset legend label input svg path polyline line circle rect text title";
const ATTRIBUTES: &str = "lang charset http-equiv content name class id dir tabindex role \
    aria-label aria-labelledby aria-hidden scope data-label data-kind href style type value \
    checked viewBox width height rx d points x1 y1 x2 y2 cx cy r x y font-size text-anchor";

/// Strict XML + allowlist + CSP + SVG viewBox bounds & zero text overlap check for P5 pages.
fn check_html_strict(html: &str) {
    assert!(!html.contains("<script"), "unexpected <script>");
    assert!(html.contains(CSP_STATIC), "missing CSP_STATIC");
    assert!(
        html.chars().all(|c| c == '\n' || !c.is_control()),
        "control char leaked into HTML"
    );
    let mut rest = html.strip_prefix("<!DOCTYPE html>\n").expect("doctype");
    #[derive(Debug)]
    struct El {
        tag: String,
        attrs: Vec<(String, String)>,
        text: String,
        parent: Option<usize>,
    }
    impl El {
        fn get(&self, name: &str) -> &str {
            self.attrs
                .iter()
                .find(|(k, _)| k == name)
                .map_or("", |(_, v)| v.as_str())
        }
        fn nums(&self, name: &str) -> Vec<f64> {
            self.get(name)
                .split(|c: char| " ,MLHV".contains(c))
                .filter(|w| !w.is_empty())
                .map(|w| {
                    w.parse::<f64>()
                        .unwrap_or_else(|_| panic!("bad {name}={w}"))
                })
                .collect()
        }
    }
    let plain = |s: &str| -> String {
        let mut parts = s.split('&');
        let mut out = parts.next().unwrap().to_string();
        for part in parts {
            let (name, tail) = part.split_once(';').expect("entity");
            let idx = ["amp", "lt", "gt", "quot", "#39"]
                .iter()
                .position(|n| *n == name)
                .unwrap_or_else(|| panic!("unknown entity &{name};"));
            out.push(['&', '<', '>', '"', '\''][idx]);
            out += tail;
        }
        out
    };
    let mut out: Vec<El> = Vec::new();
    let mut open: Vec<usize> = Vec::new();
    while let Some((text, tag)) = rest.split_once('<') {
        if let Some(&i) = open.last() {
            out[i].text += &plain(text);
        } else {
            assert_eq!(text, "");
        }
        let (tag, after) = tag.split_once('>').expect("tag end");
        rest = after;
        if let Some(tag) = tag.strip_prefix('/') {
            assert_eq!(out[open.pop().expect(tag)].tag, tag);
            continue;
        }
        let (tag, empty) = tag.strip_suffix('/').map_or((tag, false), |t| (t, true));
        let (tag, mut vals) = tag.split_once(' ').unwrap_or((tag, ""));
        assert!(TAGS.split(' ').any(|t| t == tag), "disallowed tag <{tag}>");
        let mut attrs = Vec::new();
        while !vals.is_empty() {
            let (name, val) = vals.split_once("=\"").expect("quoted attr");
            let (val, after) = val.split_once('"').expect("attr end");
            let name = name.trim_start().to_string();
            assert!(
                ATTRIBUTES.split(' ').any(|a| a == name),
                "disallowed attribute {name} in <{tag}>"
            );
            attrs.push((name, plain(val)));
            vals = after;
        }
        out.push(El {
            tag: tag.to_string(),
            attrs,
            text: String::new(),
            parent: open.last().copied(),
        });
        if !empty {
            open.push(out.len() - 1);
        }
    }
    assert_eq!((rest, open.len()), ("\n", 0));

    let width = |s: &str| -> f64 {
        s.chars()
            .map(|c| match c {
                '\u{1100}'.. => 12.0,
                'A'..='Z' => 7.5,
                _ => 5.5,
            })
            .sum()
    };
    let inside = |v: f64, end: f64| (-0.1..=end + 0.1).contains(&v);
    for (i, svg) in out.iter().enumerate().filter(|(_, e)| e.tag == "svg") {
        let dec = svg.get("aria-hidden") == "true"
            || out
                .get(svg.parent.unwrap_or(usize::MAX))
                .is_some_and(|p| p.get("aria-hidden") == "true")
            || svg.get("viewBox") == "0 0 22 12";
        if !dec {
            assert_eq!(svg.get("role"), "img", "{svg:?}");
            assert!(
                svg.get("aria-label").len() >= 25,
                "short aria-label: {svg:?}"
            );
        }
        let vb = svg.nums("viewBox");
        assert_eq!(vb.len(), 4);
        let mut texts: Vec<[f64; 4]> = Vec::new();
        for e in out.iter().filter(|e| e.parent == Some(i)) {
            for attr in ["x", "x1", "x2", "cx", "width"] {
                assert!(e.nums(attr).iter().all(|v| inside(*v, vb[2])), "{e:?}");
            }
            for attr in ["y", "y1", "y2", "cy", "height"] {
                assert!(e.nums(attr).iter().all(|v| inside(*v, vb[3])), "{e:?}");
            }
            let longest = vb[2].max(vb[3]);
            assert!(
                e.nums("points").iter().all(|v| inside(*v, longest)),
                "{e:?}"
            );
            if e.tag != "text" {
                continue;
            }
            let (x, y, w) = (e.nums("x")[0], e.nums("y")[0], width(&e.text));
            let anchor = e.get("text-anchor");
            let left = if anchor == "end" || e.get("class").split(' ').any(|c| c == "e") {
                x - w
            } else if anchor == "middle" || e.get("class").split(' ').any(|c| c == "m") {
                x - w / 2.0
            } else {
                x
            };
            assert!(
                inside(left, vb[2]) && inside(left + w, vb[2]),
                "SVG text clipped: {e:?} (left={left}, right={}, vb_w={})",
                left + w,
                vb[2]
            );
            let covers =
                |o: &[f64; 4]| left < o[2] && o[0] < left + w && y - 9.0 < o[3] && o[1] < y;
            assert!(!texts.iter().any(covers), "SVG text overlap: {e:?}");
            texts.push([left, y - 9.0, left + w, y]);
        }
    }
}

#[test]
fn training_html_matches_u1_layout_json_parity_and_handles_edge_cases() {
    let root = std::env::temp_dir().join(format!("lemmata_p5_html_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);

    // 1. Rich 3-question run with idle GPU (< 70%) -> small multiples + GPU hint + time bars + Next:
    let d3 = root.join("three_q");
    let art3 = make_rich_artifacts(&d3, &["department", "needs_human", "urgency"], 52.0);
    let explicit_html = root.join("custom_out/my_training.html");
    let ctx = ReportContext {
        checkpoint: "multilingual".to_string(),
        schema: PathBuf::from("schema.json"),
        split_dir: Some(PathBuf::from("splits")),
        val: Some(PathBuf::from("splits/val.jsonl")),
        artifacts: art3.clone(),
    };
    let written =
        write_training_report_with_options(&art3, Some(0.01), Some(&explicit_html), Some(&ctx))
            .unwrap();
    assert_eq!(written, explicit_html);
    assert!(explicit_html.exists());
    assert!(d3.join("training_report.html").exists());
    let html3 = std::fs::read_to_string(&explicit_html).unwrap();
    check_html_strict(&html3);
    assert!(html3.len() < 2 * 1024 * 1024, "HTML exceeded 2 MB");
    for needle in [
        "Converged cleanly.",
        "42 to 76 of 100",
        "best step 40 of 64",
        "--batch-size",
        "Loss and accuracy by question",
        "department",
        "needs_human",
        "urgency",
        "Hardware and where time went",
        "Where the 35.2 s went",
        "Forward &amp; backward",
        "Validation summary",
        "All validation steps",
        "Settings and fingerprints",
        "Cal temperatures",
        "choice:3-5 1.246",
        "post-temp cal ECE 0.072",
        "Equal-weight precision-recall score across labels. 1 is perfect.",
        "76.4 %",
        "42.3 %",
        "+34.1 pts",
        "0.758",
        "0.321",
        "0.468",
        "0.069",
        "lemmata eval",
        "--adapter",
        "lemmata compare",
    ] {
        assert!(
            html3.contains(needle),
            "3-q training HTML missing {needle:?}"
        );
    }
    assert!(
        !html3.contains("Equal-weight average F1"),
        "circular Macro-F1 copy must not appear"
    );
    assert!(
        html3.contains("35.2\u{00a0}s"),
        "headline duration must bind value and unit with non-breaking space"
    );

    // 2. 1-question edge case + hostile XSS + RTL Arabic name (side-by-side 2-col Loss & Acc, zero XSS)
    let d1 = root.join("one_q_hostile");
    let art1 = make_rich_artifacts(&d1, &[&format!("قسم_الفواتير {HOSTILE}")], 91.0);
    let ctx_1q_no_split = ReportContext {
        checkpoint: "multilingual".to_string(),
        schema: PathBuf::from("schema.json"),
        split_dir: None,
        val: Some(PathBuf::from("custom_val.jsonl")),
        artifacts: art1.clone(),
    };
    let p1 = write_training_report_with_options(&art1, Some(0.02), None, Some(&ctx_1q_no_split))
        .unwrap();
    let html1 = std::fs::read_to_string(&p1).unwrap();
    check_html_strict(&html1);
    assert!(!html1.contains("<script>alert(1)"), "raw XSS leaked!");
    assert!(
        !html1.contains("Most of the NVIDIA L4 sat idle"),
        "false idle hint at 91% GPU!"
    );
    assert!(html1.contains("قسم_"), "RTL Arabic question missing");
    assert!(
        html1.contains("charts-2 curves-2"),
        "1-question report must lay out Loss and Val accuracy side-by-side"
    );
    assert!(
        !html1.contains("--file</span> custom_val.jsonl")
            && !html1.contains("--file custom_val.jsonl"),
        "Next: must never recommend evaluating on the val file it just warned against"
    );

    // 3. Many questions (> MAX_VISIBLE_MULTIPLES = 9) -> caps visible multiples, lists all 11 in folded table
    let d11 = root.join("eleven_q");
    let q11: Vec<&str> = vec![
        "q01", "q02", "q03", "q04", "q05", "q06", "q07", "q08", "q09", "q10", "q11",
    ];
    let art11 = make_rich_artifacts(&d11, &q11, 88.0);
    let p11 = write_training_report_with_options(&art11, Some(0.05), None, None).unwrap();
    let html11 = std::fs::read_to_string(&p11).unwrap();
    check_html_strict(&html11);
    assert!(html11.contains("Showing 9 of 11 questions"));
    assert!(html11.contains("q11"));

    // 4. 1-step smoke test edge case + NaN/Inf resilience + best_step == 0 no `from X` self-repetition
    let d_smoke = root.join("smoke_one_step");
    let art_smoke = d_smoke.join("artifacts");
    std::fs::create_dir_all(&art_smoke).unwrap();
    std::fs::write(
        art_smoke.join("training_manifest.json"),
        r#"{
            "manifest_version":"1","run_id":"ft_smoke","status":"completed",
            "created_by_lemmata_version":"0.3.0",
            "trained_as":{"flags":{"smoke_test":true,"max_steps":1}},
            "base_model":{"checkpoint_slug":"english","repo_id":"org/english","max_len":512},
            "schema":{"schema_sha256":"abc"},
            "dataset_provenance":{"train":{"rows":8,"file_sha256":"11"},"val":{"rows":4,"file_sha256":"22"}},
            "method":{"mode":"lora","r":8},
            "hyperparameters":{"epochs":1,"batch_size":4,"grad_accum":1},
            "results":{"best_step":0,"last_step":1,"val_pre_train":{"nll":0.7,"accuracy":0.75,"macro_f1":0.74,"ece":0.08},"val_best_raw":{"nll":0.7,"accuracy":0.75,"macro_f1":0.74,"ece":0.08},"val_best_per_question":{"sentiment":{"loss":0.7,"accuracy":0.75,"macro_f1":0.74,"ece":0.08,"n":4}}},
            "environment":{"gpu_name":"CPU","wall_time_secs":1.2,"activity_secs":{"forward_backward":0.6,"load_setup":0.4,"batching_tokens":0.1,"validation":0.05,"checkpoints":0.05}}
        }"#,
    )
    .unwrap();
    std::fs::write(
        art_smoke.join("events.jsonl"),
        "{\"event\":\"step\",\"step\":1,\"total_steps\":1,\"train_loss\":NaN}\n\
         {\"event\":\"eval\",\"step\":1,\"val_loss\":0.9,\"val_acc\":0.75,\"is_best\":false,\"per_question\":{\"sentiment\":{\"loss\":0.9,\"accuracy\":0.75,\"n\":4}}}\n",
    )
    .unwrap();
    let p_smoke = write_training_report_with_options(&art_smoke, Some(0.01), None, None).unwrap();
    let html_smoke = std::fs::read_to_string(&p_smoke).unwrap();
    check_html_strict(&html_smoke);
    assert!(!html_smoke.contains("NaN") && html_smoke.contains("75.0 %"));
    assert!(
        html_smoke.contains(">1 step<") && html_smoke.contains("Completed 1 optimizer step."),
        "expected singular 1 step grammar"
    );
    assert!(
        !html_smoke.contains("$0.01"),
        "CPU run must not display a bogus GPU cloud dollar estimate"
    );
    assert!(
        !html_smoke.contains("from 0.740") && !html_smoke.contains("Fewer --epochs"),
        "best_step == 0 smoke test must omit self-repeating `from X` and `--epochs` hint"
    );

    // 5. Legacy events.jsonl without `per_question`, `activity_secs`, or `gpu_util_pct`
    let d_leg = root.join("legacy");
    let art_leg = d_leg.join("artifacts");
    std::fs::create_dir_all(&art_leg).unwrap();
    std::fs::write(
        art_leg.join("training_manifest.json"),
        r#"{
            "manifest_version":"1","run_id":"ft_legacy","status":"completed",
            "created_by_lemmata_version":"0.2.0",
            "base_model":{"checkpoint_slug":"english","repo_id":"org/english","max_len":512},
            "schema":{"schema_sha256":"abc"},
            "dataset_provenance":{"train":{"rows":40,"file_sha256":"11"},"val":{"rows":10,"file_sha256":"22"}},
            "method":{"mode":"lora","r":16},
            "hyperparameters":{"epochs":3,"batch_size":8,"grad_accum":2},
            "results":{"best_step":6,"last_step":10,"val_pre_train":{"nll":0.9,"accuracy":0.5,"macro_f1":0.48,"ece":0.12},"val_best_raw":{"nll":0.45,"accuracy":0.8,"macro_f1":0.79,"ece":0.06}},
            "environment":{"gpu_name":"CPU","wall_time_secs":12.4}
        }"#,
    )
    .unwrap();
    std::fs::write(
        art_leg.join("events.jsonl"),
        "{\"event\":\"step\",\"step\":3,\"train_loss\":0.7}\n\
         {\"event\":\"eval\",\"step\":6,\"val_loss\":0.45,\"val_true_nll\":0.52,\"val_acc\":0.8,\"is_best\":true}\n\
         {\"event\":\"step\",\"step\":10,\"train_loss\":0.4}\n",
    )
    .unwrap();
    let p_leg = write_training_report_with_options(&art_leg, Some(0.03), None, None).unwrap();
    let html_leg = std::fs::read_to_string(&p_leg).unwrap();
    check_html_strict(&html_leg);
    assert!(html_leg.contains("Loss during training"));
    assert!(html_leg.contains("80.0 %"));
    assert!(
        !html_leg.contains("The numbers"),
        "unified legacy report must not duplicate validation steps in `The numbers` disclosures"
    );

    // 6. Interrupted, diverged, high-loss-spike, and primitive (`rank`/`span`) edge cases (rev-p5 #4 & #7)
    let d_int = root.join("interrupted");
    let art_int = d_int.join("artifacts");
    std::fs::create_dir_all(&art_int).unwrap();
    std::fs::write(
        art_int.join("training_manifest.json"),
        r#"{
            "manifest_version":"1","run_id":"ft_int","status":"interrupted_resumable",
            "interruption_reason":"spot termination notice received",
            "created_by_lemmata_version":"0.3.0",
            "base_model":{"checkpoint_slug":"english","repo_id":"org/english","max_len":512},
            "schema":{"schema_sha256":"abc"},
            "dataset_provenance":{"train":{"rows":40,"file_sha256":"11"},"val":{"rows":10,"file_sha256":"22"}},
            "method":{"mode":"lora","r":16},
            "results":{},
            "environment":{"gpu_name":"NVIDIA L4","wall_time_secs":18.5}
        }"#,
    )
    .unwrap();
    std::fs::write(
        art_int.join("events.jsonl"),
        "{\"event\":\"step\",\"step\":12,\"train_loss\":0.7}\n",
    )
    .unwrap();
    let p_int = write_training_report_with_options(&art_int, None, None, None).unwrap();
    let html_int = std::fs::read_to_string(&p_int).unwrap();
    check_html_strict(&html_int);
    assert!(
        html_int.contains("Interrupted.")
            && html_int.contains("spot termination notice received")
            && !html_int.contains("Converged cleanly."),
        "interrupted run must render warn Interrupted verdict with reason"
    );

    let d_div = root.join("diverged_and_primitive");
    let art_div = d_div.join("artifacts");
    std::fs::create_dir_all(&art_div).unwrap();
    std::fs::write(
        art_div.join("training_manifest.json"),
        r#"{
            "manifest_version":"1","run_id":"ft_div","status":"completed",
            "created_by_lemmata_version":"0.3.0",
            "base_model":{"checkpoint_slug":"english","repo_id":"org/english","max_len":512},
            "schema":{"schema_sha256":"abc"},
            "dataset_provenance":{"train":{"rows":40,"file_sha256":"11"},"val":{"rows":10,"file_sha256":"22"}},
            "method":{"mode":"lora","r":16},
            "results":{
                "best_step":4,"last_step":8,
                "diverged":"The model's logits are NaN or infinite after 8 steps.",
                "val_pre_train":{"nll":2.0,"accuracy":0.5,"macro_f1":0.5,"ece":0.1},
                "val_best_raw":{"nll":1.2,"accuracy":0.7,"macro_f1":0.7,"ece":0.08},
                "val_best_per_question":{
                    "q_spike":{"loss":1.2,"accuracy":0.7,"n":10},
                    "q_rank":{"loss":0.55,"n":10}
                }
            },
            "environment":{"gpu_name":"NVIDIA L4","wall_time_secs":15.0}
        }"#,
    )
    .unwrap();
    std::fs::write(
        art_div.join("events.jsonl"),
        "{\"event\":\"step\",\"step\":4,\"train_loss\":25000.0}\n\
         {\"event\":\"eval\",\"step\":0,\"val_loss\":2.0,\"val_acc\":0.5,\"per_question\":{\"q_spike\":{\"loss\":2.0,\"accuracy\":0.5,\"n\":10},\"q_rank\":{\"loss\":0.8,\"n\":10}}}\n\
         {\"event\":\"eval\",\"step\":4,\"val_loss\":1.2,\"val_acc\":0.7,\"is_best\":true,\"per_question\":{\"q_spike\":{\"loss\":1.2,\"accuracy\":0.7,\"n\":10},\"q_rank\":{\"loss\":0.55,\"n\":10}}}\n",
    )
    .unwrap();
    let p_div = write_training_report_with_options(&art_div, None, None, None).unwrap();
    let html_div = std::fs::read_to_string(&p_div).unwrap();
    check_html_strict(&html_div);
    assert!(
        html_div.contains("Diverged.")
            && html_div.contains("logits are NaN or infinite")
            && html_div.contains("viewBox=\"0 0 320 140\""),
        "diverged + primitive + high-loss spike must pass strict SVG bounds and emit loss-only primitive chart"
    );

    // 7. CLI `--html-out` help, path-clash protection, directory refusal, and `--detach` refusal (rev-p5 #2 & #3)
    let help = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .args(["finetune", "run", "--help"])
        .output()
        .unwrap();
    let help_out = String::from_utf8_lossy(&help.stdout);
    assert!(
        help.status.success() && help_out.contains("--html-out"),
        "finetune run --help missing --html-out:\n{help_out}"
    );

    let guard_schema = root.join("guard_schema.json");
    std::fs::write(&guard_schema, "{}").unwrap();
    let guard_dir = root.join("guard_dir");
    std::fs::create_dir_all(&guard_dir).unwrap();
    let guard_out = root.join("guard_out");

    let clash_schema = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .args([
            "finetune",
            "run",
            "--schema",
            guard_schema.to_str().unwrap(),
            "--out",
            guard_out.to_str().unwrap(),
            "--html-out",
            guard_schema.to_str().unwrap(),
            "--no-ledger",
        ])
        .output()
        .unwrap();
    assert!(
        !clash_schema.status.success()
            && String::from_utf8_lossy(&clash_schema.stderr).contains("would replace"),
        "expected keep_inputs clash refusal on --html-out == --schema: {:?}",
        String::from_utf8_lossy(&clash_schema.stderr)
    );

    let clash_dir = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .args([
            "finetune",
            "run",
            "--schema",
            guard_schema.to_str().unwrap(),
            "--out",
            guard_out.to_str().unwrap(),
            "--html-out",
            guard_dir.to_str().unwrap(),
            "--no-ledger",
        ])
        .output()
        .unwrap();
    assert!(
        !clash_dir.status.success()
            && String::from_utf8_lossy(&clash_dir.stderr).contains("is a directory"),
        "expected directory refusal on --html-out <dir>: {:?}",
        String::from_utf8_lossy(&clash_dir.stderr)
    );

    let detach_clash = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .args([
            "finetune",
            "run",
            "--provider",
            "aws",
            "--detach",
            "--schema",
            guard_schema.to_str().unwrap(),
            "--out",
            guard_out.to_str().unwrap(),
            "--html-out",
            root.join("detached.html").to_str().unwrap(),
            "--no-ledger",
        ])
        .output()
        .unwrap();
    assert!(
        !detach_clash.status.success()
            && String::from_utf8_lossy(&detach_clash.stderr)
                .contains("cannot be combined with --detach"),
        "expected upfront refusal on --detach --html-out: {:?}",
        String::from_utf8_lossy(&detach_clash.stderr)
    );

    // Rev-P5 R2 #1: an existing `--ledger` file must NOT self-collide when `--html-out` is a
    // distinct file, while `--html-out == --ledger` and `--html-out == --metrics-out` MUST fail.
    let existing_ledger = root.join("existing_ledger.jsonl");
    std::fs::write(&existing_ledger, "").unwrap();
    let clash_ledger = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .args([
            "finetune",
            "run",
            "--schema",
            guard_schema.to_str().unwrap(),
            "--out",
            guard_out.to_str().unwrap(),
            "--ledger",
            existing_ledger.to_str().unwrap(),
            "--html-out",
            existing_ledger.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        !clash_ledger.status.success()
            && String::from_utf8_lossy(&clash_ledger.stderr).contains("would replace"),
        "expected clash refusal on --html-out == --ledger: {:?}",
        String::from_utf8_lossy(&clash_ledger.stderr)
    );

    let ok_distinct_ledger = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .args([
            "finetune",
            "run",
            "--schema",
            guard_schema.to_str().unwrap(),
            "--out",
            guard_out.to_str().unwrap(),
            "--ledger",
            existing_ledger.to_str().unwrap(),
            "--html-out",
            root.join("distinct_report.html").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let distinct_err = String::from_utf8_lossy(&ok_distinct_ledger.stderr);
    assert!(
        !distinct_err.contains("would replace"),
        "existing --ledger must not self-collide when --html-out is distinct:\n{distinct_err}"
    );

    let metrics_path = root.join("train_metrics.json");
    let clash_metrics = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .args([
            "finetune",
            "run",
            "--schema",
            guard_schema.to_str().unwrap(),
            "--out",
            guard_out.to_str().unwrap(),
            "--metrics-out",
            metrics_path.to_str().unwrap(),
            "--html-out",
            metrics_path.to_str().unwrap(),
            "--no-ledger",
        ])
        .output()
        .unwrap();
    assert!(
        !clash_metrics.status.success()
            && String::from_utf8_lossy(&clash_metrics.stderr).contains("would replace"),
        "expected clash refusal on --html-out == --metrics-out: {:?}",
        String::from_utf8_lossy(&clash_metrics.stderr)
    );

    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn p5_train_py_metrics_and_activity_self_test_passes() {
    let run = |flag: &str| {
        Command::new("uv")
            .args(["run", "--offline", "--script", TRAIN_PY, flag])
            .output()
    };
    if !run("--help").is_ok_and(|out| out.status.success()) {
        eprintln!("skipped: uv is absent, or has no cached packages for train.py");
        return;
    }
    let out = run("--self-test-metrics").unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && stdout.contains("Metrics self-test OK"),
        "stdout:\n{stdout}\nstderr:\n{stderr}"
    );
}
