//! The recipes that `lemmata guide` prints, and the sample files that they read.

use anyhow::Result;
use serde::Serialize;
use std::path::{Path, PathBuf};

use crate::ui::term::{self, ColorMode, Tone};

/// One workflow. Its commands run in order, in a directory with `SAMPLE_FILES`.
#[derive(Debug, Clone, Serialize)]
pub struct WorkflowRecipe {
    pub slug: &'static str,
    pub title: &'static str,
    pub goal: &'static str,
    /// What each step does, and its command.
    pub steps: Vec<(&'static str, &'static str)>,
    pub pro_tip: &'static str,
}

/// The recipes of `lemmata guide`. `tests/guide_e2e_test.rs` validates every command in them.
pub fn build_workflow_recipes() -> Vec<WorkflowRecipe> {
    vec![
        WorkflowRecipe {
            slug: "quickstart",
            title: "1. Zero-to-One Classification & Contrastive Explainability",
            goal: "Classify inline text or a JSONL file and see which tokens drove the decision.",
            steps: vec![
                (
                    "Classify and explain inline text (auto-detects top-1 vs top-2 labels)",
                    r#"lemmata explain "There was no outage. My card was charged twice." --labels "billing,technical,security""#,
                ),
                (
                    "Run a multi-question schema (choice + score + noul) on a file",
                    "lemmata classify --file data/customer_support.jsonl --schema schema/questions.json",
                ),
                (
                    "Auto-route heterogeneous multilingual and long-context items",
                    "lemmata classify --model auto-best --chunk-strategy head-tail --file data/customer_support.jsonl --schema schema/questions.json",
                ),
            ],
            pro_tip: r#"NLI models (deberta-v3, modernbert-zeroshot) also take your own wording: --hypothesis-template "The user needs help with {label}: {description}". Compare both with `lemmata eval`."#,
        },
        WorkflowRecipe {
            slug: "data",
            title: "2. Data Preparation, Doctor & Leakage-Safe Splits",
            goal: "Import raw data, repair encoding and label typos with an HTML audit, create leakage-safe splits, and run preflight verification.",
            steps: vec![
                (
                    "Canonicalize a dataset against a schema (also supports CSV, TSV, Parquet, .gz/.zst, and --hf)",
                    "lemmata dataset import --file data/system1_golden_benchmark.jsonl --schema schema/system1_benchmark_questions.json --output runs/canonical.jsonl",
                ),
                (
                    "Audit and safely repair text/label flaws, writing an offline HTML report",
                    "lemmata dataset doctor --file runs/canonical.jsonl --schema schema/system1_benchmark_questions.json --fix --out runs/clean.jsonl --html-out runs/doctor.html",
                ),
                (
                    "Create deterministic 70/10/10/10 leakage-safe splits and dataset_manifest.json",
                    "lemmata dataset split --file runs/clean.jsonl --schema schema/system1_benchmark_questions.json --out-dir runs/splits --seed 42",
                ),
                (
                    "Run 5-stage preflight verification (the 24-row sample triggers small-sample cal/rare-class gates as expected)",
                    "lemmata dataset verify --split-dir runs/splits --schema schema/system1_benchmark_questions.json -c english",
                ),
            ],
            pro_tip: "Add `--find-label-errors` to `lemmata dataset doctor` to rank suspicious labels with cross-validated probes, and add `--html-examples` only when you want row texts embedded in the HTML page.",
        },
        WorkflowRecipe {
            slug: "arena",
            title: "3. Model Arena Benchmarking & Diagnostic Slicing",
            goal: "Compare System 1 checkpoints head-to-head and inspect per-slice strengths (negation, multilingual, long-context).",
            steps: vec![
                (
                    "Check local checkpoint inventory and installed weights",
                    "lemmata models list",
                ),
                (
                    "Run the System 1 Arena with disaggregated slice matrix",
                    "lemmata compare --file data/system1_golden_benchmark.jsonl --schema schema/system1_benchmark_questions.json --slice-by auto",
                ),
                (
                    "Evaluate a single model disaggregated by token length",
                    "lemmata eval --model deberta-v3 --chunk-strategy head-tail --file data/system1_golden_benchmark.jsonl --schema schema/system1_benchmark_questions.json --slice-by length",
                ),
            ],
            pro_tip: "Do not rely on aggregate accuracy alone: pass `--slice-by auto` to inspect the Checkpoint x Slice matrix before choosing a production model.",
        },
        WorkflowRecipe {
            slug: "calibration",
            title: "4. Temperature Calibration & Conformal Sets",
            goal: "Correct overconfident probabilities and build label sets that hold the right label at least 95% of the time.",
            steps: vec![
                (
                    "Fit temperatures on labelled data you will not test on (sample has 24 answers per type, below the default minimum of 30)",
                    "lemmata calibrate --model deberta-v3 --file data/system1_golden_benchmark.jsonl --schema schema/system1_benchmark_questions.json --min-bucket-samples 20 --export runs/calibration.json",
                ),
                (
                    "Evaluate other data with those calibrated temperatures",
                    "lemmata eval --model deberta-v3 --config runs/calibration.json --file data/customer_support.jsonl --schema schema/questions.json",
                ),
                (
                    "Fit conformal thresholds for 95% label-set coverage (alpha 0.05)",
                    "lemmata conformal fit --file data/system1_golden_benchmark.jsonl --schema schema/system1_benchmark_questions.json --alpha 0.05 --output runs/conformal.json",
                ),
                (
                    "Predict label sets for new items (single-label sets can auto-execute; multi-label sets escalate)",
                    "lemmata conformal predict --profile runs/conformal.json --file data/customer_support.jsonl",
                ),
                (
                    "Write an offline HTML evaluation report with calibration and selective accuracy charts",
                    "lemmata eval --file data/system1_golden_benchmark.jsonl --schema schema/system1_benchmark_questions.json --html-out runs/report.html",
                ),
            ],
            pro_tip: "`lemmata calibrate --persist-to-model` writes `lemmata_calibration.json` into the model folder so later `classify`, `eval`, and `compare` runs apply temperatures without `--config`.",
        },
        WorkflowRecipe {
            slug: "scaling",
            title: "5. Scaling to Many Labels & Long Documents",
            goal: "Fit a large schema into the model's option budget and keep what the end of a long document says.",
            steps: vec![
                (
                    "Trim option descriptions to fit a 64-token budget (english allows 192, multilingual 256)",
                    "lemmata schema optimize --schema schema/system1_benchmark_questions.json --budget 64 --diff",
                ),
                (
                    "Read long documents in overlapping windows and check accuracy on the `long` slice",
                    "lemmata eval --model deberta-v3 --chunk-strategy sliding-window --file data/system1_golden_benchmark.jsonl --schema schema/system1_benchmark_questions.json --slice-by auto",
                ),
                (
                    "Classify against a coarse-to-fine label taxonomy",
                    "lemmata taxonomy run --schema schema/banking_hierarchy.json --file data/banking_tickets.jsonl",
                ),
            ],
            pro_tip: "With more than 20 labels, `--model auto-best` selects an installed NLI model. On Banking77 (77 labels) it scored 71% vs 58% for `english`.",
        },
        WorkflowRecipe {
            slug: "finetune",
            title: "6. Fine-Tuning, Verification & Paired Comparison",
            goal: "Prepare a leakage-safe training bundle, fine-tune a PEFT adapter locally with an HTML report, verify it, and test whether to promote it.",
            steps: vec![
                (
                    "Prepare a self-bootstrapping PEP 723 training bundle (test.jsonl is never copied)",
                    "lemmata finetune prepare --split-dir runs/splits --schema schema/system1_benchmark_questions.json -c english --method lora --out runs/ft_v1",
                ),
                (
                    "Train locally with auto-fitted batch size and emit an offline HTML training report",
                    "lemmata finetune run --split-dir runs/splits --schema schema/system1_benchmark_questions.json -c english --out runs/ft_v1 --html-out runs/ft_v1/training.html",
                ),
                (
                    "Run 5-layer integrity, schema, and zero-leakage verification on the adapter",
                    "lemmata finetune verify --artifact runs/ft_v1/artifacts --split-dir runs/splits --schema schema/system1_benchmark_questions.json",
                ),
                (
                    "Run a paired significance test against the base model on the locked test split",
                    "lemmata compare --paired --base english --candidate runs/ft_v1/artifacts --split-dir runs/splits --schema schema/system1_benchmark_questions.json --html-out runs/ft_v1/compare.html",
                ),
            ],
            pro_tip: "Pass `--max-train-rows 20%` or `--max-steps 200` for fast iteration, and `--resume` to continue cleanly after any interruption.",
        },
        WorkflowRecipe {
            slug: "aws",
            title: "7. Cloud GPU Fine-Tuning on AWS",
            goal: "Provision a minimal AWS GPU worker setup, launch a budgeted detached training run, re-attach for progress, and manage instances.",
            steps: vec![
                (
                    "Preview the S3 bucket, security group, and IAM role without creating anything",
                    "lemmata provider aws init --dry-run",
                ),
                (
                    "Launch a budgeted, time-capped detached training run on an EC2 GPU instance",
                    "lemmata finetune run --provider aws --split-dir runs/splits --schema schema/system1_benchmark_questions.json -c multilingual --out runs/ft_aws --budget-usd 5 --max-hours 1 --detach",
                ),
                (
                    "Re-attach later to stream progress, recover from Spot interruptions, and download verified artifacts",
                    "lemmata provider aws attach job-1234",
                ),
                (
                    "List active GPU instances, spend so far, and remaining time limits",
                    "lemmata provider aws ls",
                ),
                (
                    "Terminate a specific job early if needed",
                    "lemmata provider aws kill job-1234",
                ),
            ],
            pro_tip: "If your AWS session cannot create IAM roles, run `lemmata provider aws init --no-role --bucket my-lemmata-runs`. Use `lemmata provider aws gc --older-than 6h` to clean up expired instances.",
        },
        WorkflowRecipe {
            slug: "climb",
            title: "8. Hill-Climbing Models & Recipes on Val",
            goal: "Screen backbones with frozen-embedding probes, hill-climb fine-tunes on val within a budget, inspect the Pareto board, and finalize once on test.",
            steps: vec![
                (
                    "Write a starter climb plan with frozen-embedding probe screening and a 10/30/100% learning curve",
                    "lemmata climb init --split-dir runs/splits --schema schema/system1_benchmark_questions.json --probe --learning-curve",
                ),
                (
                    "Run the plan within explicit dollar and wall-clock caps with readable progress lines",
                    "lemmata climb run --plan climb.json --budget-usd 10 --max-hours 2 --progress plain",
                ),
                (
                    "Inspect the Pareto frontier and render a standalone offline HTML board",
                    "lemmata climb board --ledger runs/ledger.jsonl --pareto --html-out runs/climb_board.html",
                ),
                (
                    "Score the val champion against the baseline on the locked test split once",
                    "lemmata climb finalize --test runs/splits/test.jsonl",
                ),
            ],
            pro_tip: "Add `--data-variant cleaned=data/clean.jsonl` to `climb init` to compare cleaned or teacher-augmented training sets on identical val, cal, and test splits.",
        },
        WorkflowRecipe {
            slug: "serve",
            title: "9. Serving a Model Over HTTP",
            goal: "Serve a local or fine-tuned model over HTTP (/v1/systemone, /healthz, and /) and score against it with curl or lemmata eval.",
            steps: vec![
                (
                    "Start the local System One HTTP server on loopback (127.0.0.1:8080)",
                    "lemmata serve -c english --schema schema/questions.json --port 8080",
                ),
                (
                    "Check liveness and loaded model metadata",
                    "curl -s http://127.0.0.1:8080/healthz",
                ),
                (
                    "Send a System One classification request (uses the server's default --schema)",
                    r#"curl -s -X POST http://127.0.0.1:8080/v1/systemone -H 'Content-Type: application/json' -d '{"state":"My card was charged twice"}'"#,
                ),
                (
                    "Evaluate the running HTTP server with lemmata eval",
                    "lemmata eval -c 'http://127.0.0.1:8080|english' --file data/customer_support.jsonl --schema schema/questions.json",
                ),
            ],
            pro_tip: "Open `http://127.0.0.1:8080/` in a browser for the offline try-it page. Binding a non-loopback `--host` requires a Bearer key in `LEMMATA_SERVE_API_KEY`.",
        },
        WorkflowRecipe {
            slug: "production",
            title: "10. Production: Deferral, Ensembles & Signed Receipts",
            goal: "Defer uncertain items to System 2, pool diverse models, and sign every decision into a verifiable hash chain.",
            steps: vec![
                (
                    "Fit a certified deferral threshold on labelled data (24 sample items can only certify a low target; 95% needs at least 117)",
                    "lemmata defer fit --model typed-decisions --val-data data/system1_golden_benchmark.jsonl --schema schema/system1_benchmark_questions.json --target-accuracy 0.30 --export-policy runs/policy.json --html-out runs/defer.html",
                ),
                (
                    "Mark each new item as kept by System 1 or deferred to System 2",
                    "lemmata defer run --model typed-decisions --file data/customer_support.jsonl --schema schema/questions.json --policy runs/policy.json",
                ),
                (
                    "Pool three diverse models and flag items where they disagree",
                    "lemmata ensemble --checkpoints english,deberta-v3,modernbert-zeroshot --file data/customer_support.jsonl --schema schema/questions.json",
                ),
                (
                    r#"Sign every decision into a hash-chained receipt log (first: export LEMMATA_ATTEST_KEY="$(openssl rand -hex 32)")"#,
                    "lemmata classify --file data/customer_support.jsonl --schema schema/questions.json --receipts logs/receipts.jsonl",
                ),
                (
                    "Verify receipt signatures and hash-chain integrity",
                    "lemmata attest verify --receipts logs/receipts.jsonl",
                ),
            ],
            pro_tip: "Use `lemmata ensemble` on high-stakes decisions: high mutual information flags items where different model families disagree so you can defer them.",
        },
    ]
}

/// Print the recipes whose slug, title, or goal contains `topic`, or all of them. Each command is
/// on its own line so it can be copied directly.
pub fn print_workflow_guide(topic: Option<&str>) {
    let color = ColorMode::for_stdout();
    let recipes = build_workflow_recipes();
    let needle = topic.unwrap_or_default().trim().to_ascii_lowercase();
    let matched: Vec<_> = recipes
        .iter()
        .filter(|r| {
            needle.is_empty()
                || needle == "all"
                || [r.slug, r.title, r.goal]
                    .iter()
                    .any(|text| text.to_ascii_lowercase().contains(&needle))
        })
        .collect();

    if matched.is_empty() {
        let slugs: Vec<_> = recipes.iter().map(|r| r.slug).collect();
        println!(
            "{}",
            term::warn(
                &format!(
                    "No workflow recipe matched '{}'. Available topics: {}",
                    topic.unwrap_or_default(),
                    slugs.join(", ")
                ),
                color
            )
        );
        println!(
            "\n{}",
            term::render_next(&["lemmata guide", "lemmata guide quickstart"], color)
        );
        return;
    }

    let heading = match topic.filter(|t| !t.trim().is_empty() && !t.eq_ignore_ascii_case("all")) {
        Some(t) => format!(
            "Workflow guide ({} recipe{} matching '{}').",
            matched.len(),
            if matched.len() == 1 { "" } else { "s" },
            t.trim()
        ),
        None => format!("Workflow guide ({} copy-pasteable recipes).", matched.len()),
    };
    println!("{}", term::pass(&heading, color));
    println!("  Sample files: `lemmata guide --samples .` writes data/ and schema/ here.");
    println!(
        "  Weights: `lemmata models download english` (or pass `--backend mock` to try offline)."
    );

    for r in &matched {
        println!(
            "\n{}  {}",
            r.title,
            term::paint(&format!("[topic: {}]", r.slug), Tone::Dim, color)
        );
        println!("  Goal: {}", r.goal);
        for (i, (action, command)) in r.steps.iter().enumerate() {
            println!("\n  {}. {action}\n     {command}", i + 1);
        }
        println!("\n  Note: {}", r.pro_tip);
    }

    let next_cmds = if matched.len() == 1 && matched[0].slug == "quickstart" {
        ["lemmata guide data", "lemmata guide finetune"]
    } else {
        ["lemmata guide --samples .", "lemmata guide quickstart"]
    };
    println!("\n{}", term::render_next(&next_cmds, color));
}

/// The sample data and schemas that the recipes and the README use. They are embedded, so
/// `lemmata guide --samples <dir>` works after `cargo install`.
pub const SAMPLE_FILES: &[(&str, &str)] = &[
    (
        "data/banking_tickets.jsonl",
        include_str!("../../data/banking_tickets.jsonl"),
    ),
    (
        "data/customer_support.jsonl",
        include_str!("../../data/customer_support.jsonl"),
    ),
    (
        "data/feedback_dataset.csv",
        include_str!("../../data/feedback_dataset.csv"),
    ),
    (
        "data/system1_golden_benchmark.jsonl",
        include_str!("../../data/system1_golden_benchmark.jsonl"),
    ),
    (
        "schema/banking_hierarchy.json",
        include_str!("../../schema/banking_hierarchy.json"),
    ),
    (
        "schema/questions.json",
        include_str!("../../schema/questions.json"),
    ),
    (
        "schema/system1_benchmark_questions.json",
        include_str!("../../schema/system1_benchmark_questions.json"),
    ),
];

/// Write `SAMPLE_FILES` under `dir`. A file that already exists stays as it is. Returns the
/// written paths and the kept paths.
pub fn write_sample_files(dir: &Path) -> Result<(Vec<PathBuf>, Vec<PathBuf>)> {
    let (mut written, mut kept) = (Vec::new(), Vec::new());
    for (rel, content) in SAMPLE_FILES {
        let path = dir.join(rel);
        if path.exists() {
            kept.push(path);
            continue;
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&path, content)?;
        written.push(path);
    }
    Ok((written, kept))
}
