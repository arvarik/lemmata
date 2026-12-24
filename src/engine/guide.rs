//! The recipes that `lemmata guide` prints, and the sample files that they read.

use anyhow::Result;
use serde::Serialize;
use std::path::{Path, PathBuf};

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

/// The recipes of `lemmata guide`. `tests/guide_e2e_test.rs` runs every command in them.
pub fn build_workflow_recipes() -> Vec<WorkflowRecipe> {
    vec![
        WorkflowRecipe {
            slug: "quickstart",
            title: "1. Zero-to-One Classification & Contrastive Explainability",
            goal: "Classify inline text or a JSONL file and see exactly which tokens drove the decision.",
            steps: vec![
                (
                    "Classify & explain inline text (auto-detects top-1 vs top-2 labels)",
                    r#"lemmata explain "There was no outage. My card was charged twice." --labels "billing,technical,security""#,
                ),
                (
                    "Run a multi-question schema (Choice + Score + Noul) on a file",
                    "lemmata classify --file data/customer_support.jsonl --schema schema/questions.json",
                ),
                (
                    "Auto-route heterogeneous multilingual & long-context items",
                    "lemmata classify --model auto-best --chunk-strategy head-tail --file data/customer_support.jsonl --schema schema/questions.json",
                ),
            ],
            pro_tip: r#"NLI models (deberta-v3, modernbert-zeroshot) also take your own wording: --hypothesis-template "The user needs help with {label}: {description}". It can raise or lower accuracy, so compare both with `lemmata eval`."#,
        },
        WorkflowRecipe {
            slug: "arena",
            title: "2. Model Arena Benchmarking & Diagnostic Slicing",
            goal: "Compare all System 1 checkpoints head-to-head and uncover per-slice strengths (negation, multilingual, long-context).",
            steps: vec![
                (
                    "Check local checkpoint inventory and head paradigms",
                    "lemmata models list",
                ),
                (
                    "Run the full System 1 Arena with disaggregated slice matrix",
                    "lemmata compare --file data/system1_golden_benchmark.jsonl --schema schema/system1_benchmark_questions.json --slice-by auto",
                ),
                (
                    "Evaluate a single model disaggregated by token length",
                    "lemmata eval --model deberta-v3 --chunk-strategy head-tail --file data/system1_golden_benchmark.jsonl --schema schema/system1_benchmark_questions.json --slice-by length",
                ),
            ],
            pro_tip: "Never rely on aggregate accuracy alone! Always pass --slice-by auto to see the Checkpoint x Slice matrix before choosing a production model.",
        },
        WorkflowRecipe {
            slug: "calibration",
            title: "3. Temperature Calibration & Conformal Sets",
            goal: "Correct overconfident probabilities, and get label sets that hold the right label at least 95% of the time.",
            steps: vec![
                (
                    "Fit temperatures on labelled data that you will not test on (the sample has 24 answers per question type, below the default minimum of 30)",
                    "lemmata calibrate --model deberta-v3 --file data/system1_golden_benchmark.jsonl --schema schema/system1_benchmark_questions.json --min-bucket-samples 20 --export runs/calibration.json",
                ),
                (
                    "Test other data with those temperatures",
                    "lemmata eval --model deberta-v3 --config runs/calibration.json --file data/customer_support.jsonl --schema schema/questions.json",
                ),
                (
                    "Find how large the label sets must be to hold the right label for 95% of new items (alpha 0.05)",
                    "lemmata conformal fit --file data/system1_golden_benchmark.jsonl --schema schema/system1_benchmark_questions.json --alpha 0.05 --output runs/conformal.json",
                ),
                (
                    "Show the label set of each new item. One label can run, several need a person",
                    "lemmata conformal predict --profile runs/conformal.json --file data/customer_support.jsonl",
                ),
                (
                    "Write a web page with charts of the calibration (ECE and Brier score)",
                    "lemmata eval --file data/system1_golden_benchmark.jsonl --schema schema/system1_benchmark_questions.json --output runs/report.html",
                ),
            ],
            pro_tip: "`lemmata calibrate --persist-to-model` writes `lemmata_calibration.json` to the model folder. Every later `classify`, `eval`, and `compare` run of that model then uses the temperatures without --config.",
        },
        WorkflowRecipe {
            slug: "scaling",
            title: "4. Scaling to Many Labels & Long Documents",
            goal: "Fit a large schema into the model's option budget, and keep what the end of a long document says.",
            steps: vec![
                (
                    "Cut option descriptions to fit a 64-token budget (english allows 192, multilingual 256)",
                    "lemmata schema optimize --schema schema/system1_benchmark_questions.json --budget 64 --diff",
                ),
                (
                    "Read long documents in overlapping windows, and check the accuracy on the `long` slice",
                    "lemmata eval --model deberta-v3 --chunk-strategy sliding-window --file data/system1_golden_benchmark.jsonl --schema schema/system1_benchmark_questions.json --slice-by auto",
                ),
                (
                    "Classify against a coarse-to-fine label taxonomy",
                    "lemmata taxonomy run --schema schema/banking_hierarchy.json --file data/banking_tickets.jsonl",
                ),
            ],
            pro_tip: "With more than 20 labels, --model auto-best picks an NLI model when one is installed. On Banking77 (77 labels) it scored 71%, against 58% for english.",
        },
        WorkflowRecipe {
            slug: "production",
            title: "5. Production: Deferral, Ensembles & Signed Receipts",
            goal: "Defer uncertain items to System 2, pool diverse models, and sign every decision.",
            steps: vec![
                (
                    "Fit a deferral threshold on labelled data (the 24 sample items can only show a low target: 95% needs at least 117)",
                    "lemmata defer fit --model typed-decisions --val-data data/system1_golden_benchmark.jsonl --schema schema/system1_benchmark_questions.json --target-accuracy 0.30 --export-policy runs/policy.json",
                ),
                (
                    "Mark each new item as kept or deferred",
                    "lemmata defer run --model typed-decisions --file data/customer_support.jsonl --schema schema/questions.json --policy runs/policy.json",
                ),
                (
                    "Pool three diverse models and flag the items where they disagree",
                    "lemmata ensemble --checkpoints english,deberta-v3,modernbert-zeroshot --file data/customer_support.jsonl --schema schema/questions.json",
                ),
                (
                    r#"Sign every decision into a hash-chained receipt log (first: export LEMMATA_ATTEST_KEY="$(openssl rand -hex 32)")"#,
                    "lemmata classify --file data/customer_support.jsonl --schema schema/questions.json --receipts logs/receipts.jsonl",
                ),
                (
                    "Verify the receipt signatures and the hash chain",
                    "lemmata attest verify --receipts logs/receipts.jsonl",
                ),
            ],
            pro_tip: "Use `lemmata ensemble` on high-stakes decisions: when the disagreement is high, models from different paradigms disagree, so defer those items to a person or a larger model.",
        },
    ]
}

/// Print the recipes whose slug, title, or goal contains `topic`, or all of them. Each command is
/// on its own line, so it can be copied.
pub fn print_workflow_guide(topic: Option<&str>) {
    let recipes = build_workflow_recipes();
    let needle = topic.unwrap_or_default().trim().to_ascii_lowercase();
    let matched: Vec<_> = recipes
        .iter()
        .filter(|r| {
            needle == "all"
                || [r.slug, r.title, r.goal]
                    .iter()
                    .any(|text| text.to_ascii_lowercase().contains(&needle))
        })
        .collect();

    println!("🛠️  LEMMATA PRACTICAL WORKFLOW GUIDE — Copy-Pasteable Recipes");
    println!("══════════════════════════════════════════════════════════════════════════");
    println!(
        "The recipes read sample files from data/ and schema/. Run `lemmata guide --samples .` to write them here."
    );
    println!(
        "They need model weights, such as `lemmata models download english`. Without weights, add `--backend mock` for simulated answers."
    );
    if matched.is_empty() {
        let slugs: Vec<_> = recipes.iter().map(|r| r.slug).collect();
        println!(
            "\nNo workflow recipe matched '{}'. Available topics: {}",
            topic.unwrap_or_default(),
            slugs.join(", ")
        );
    }
    for r in matched {
        println!("\n📌 {}  [topic: {}]", r.title, r.slug);
        println!("   Goal: {}", r.goal);
        for (i, (action, command)) in r.steps.iter().enumerate() {
            println!("\n   {}. {action}\n      {command}", i + 1);
        }
        println!("\n   💡 {}", r.pro_tip);
    }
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
