use clap::{Args, Parser, Subcommand, ValueEnum};
use std::path::PathBuf;

use crate::benchmark::BenchMode;

mod models;
mod provider;
mod serve;
pub use models::*;
pub use provider::*;
pub use serve::*;

/// Grouped top-level `--help` listing covering every visible subcommand in 6 task-oriented
/// sections (`<= 80` columns, frameless, zero emoji). `clap` 4.6 does not support grouping
/// subcommands natively, so `tests/e2_onboarding_test.rs` checks dynamically against
/// `Cli::command().get_subcommands()` that every visible command appears here exactly once.
pub const TOP_LEVEL_HELP_TEMPLATE: &str = "\
{about}

{usage-heading} {usage}

Run & serve
  classify     Classify text, files, or stdin against a schema (alias: run)
  serve        Serve a local or fine-tuned model over HTTP (/v1/systemone, /)
  explain      Show which tokens drove a decision (alias: why)
  taxonomy     Classify coarse-to-fine label hierarchies
  ensemble     Pool several models and show where they disagree

Prepare data
  dataset      Import, clean (doctor), split, and verify datasets (alias: data)
  schema       Validate and lint question schemas against token budgets
  teacher      Select uncertain rows and label them with a teacher LLM

Train & tune
  finetune     Fine-tune locally or on AWS, verify, and merge (alias: ft)
  climb        Hill-climb candidates on val and score the winner once on test
  probe        Fit fast linear probes on frozen embeddings
  calibrate    Fit temperature calibration per question bucket (alias: tune)

Measure & decide
  eval         Measure accuracy, calibration, and CI gates on labelled data
  compare      Compare models side by side or with paired significance tests
  bench        Measure single-item latency and batched throughput
  defer        Fit and run certified System 1 / System 2 deferral policies
  conformal    Build prediction sets with coverage guarantees
  ood          Flag inputs unlike the data a model was checked on

Models & cloud
  models       Find, download, inspect, import, and publish models
  gpu          Check and set up an NVIDIA GPU host for fine-tuning
  provider     Configure cloud GPU accounts and manage running jobs
  cache        Show or clear the saved decision cache
  attest       Verify signed, hash-chained decision receipts

Learn & shell
  guide        End-to-end recipes and sample data (aliases: cookbook, howto)
  completions  Generate shell completions for bash, zsh, fish, elvish, pwsh

Options:
{options}

Next:
  lemmata guide quickstart
  lemmata guide --samples .
  (run any command with --help for its flags and examples)
";

#[derive(Parser, Debug)]
#[command(
    name = "lemmata",
    about = "Run, measure, and fine-tune small decision models locally or on rented GPUs.",
    version,
    author,
    max_term_width = 80,
    help_template = TOP_LEVEL_HELP_TEMPLATE,
    mut_subcommands(finite_floats)
)]
pub struct Cli {
    /// Inference backend. `native` runs real weights and fails when a checkpoint has none
    #[arg(
        long,
        global = true,
        value_enum,
        env = "LEMMATA_BACKEND",
        default_value_t = Backend::Native
    )]
    pub backend: Backend,

    /// Device for native models. `auto` uses a GPU when one is present: Metal, then CUDA. Typed for a
    /// command that trains, such as `finetune run`, it is also the device to train on
    #[arg(
        long,
        global = true,
        value_enum,
        env = "LEMMATA_DEVICE",
        default_value_t = DeviceChoice::Auto
    )]
    pub device: DeviceChoice,

    /// Allow a model to run the Python code that it needs: its own (vllm-sr Decision and d3, NVIDIA
    /// Nemotron Decision) or a package of its authors (vega-U). That code can do everything that you
    /// can do on this machine, so read it first. SECURITY.md says how to allow one exact commit
    #[arg(long, global = true)]
    pub trust_remote_code: bool,

    /// Items a GPU scores in one batch (CUDA or Metal; the CPU runs items in parallel instead).
    /// Measure before raising it: on Apple Metal, 16 ran slower than 1. Each item's `latency_ms`
    /// is its share of its batch
    #[arg(
        long,
        global = true,
        env = "LEMMATA_GPU_BATCH",
        default_value_t = crate::model::native::DEFAULT_BATCH_SIZE as u32,
        value_parser = clap::value_parser!(u32).range(1..=4096)
    )]
    pub gpu_batch: u32,

    /// Tokens the model reads per window, up to 8192 and the model's own limit. Overrides a
    /// fine-tuned model's trained length and the defaults (512 for NLI, 2048 for masked LMs).
    /// With `finetune prepare` or `finetune run`, the length to train at
    #[arg(
        long,
        global = true,
        env = "LEMMATA_MAX_LEN",
        value_parser = clap::value_parser!(u32).range(16..=8192)
    )]
    pub max_len: Option<u32>,

    /// Render agent-trajectory states (`messages`, `turns`, `steps`, or `trajectory` arrays)
    /// as indexed turns, `[T01 USER] ...`, wherever items load. Off by default
    #[arg(long, global = true, value_enum, env = "LEMMATA_TRAJECTORY_FORMAT")]
    pub trajectory_format: Option<crate::datasource::trajectory::TrajectoryFormat>,

    /// Characters kept from each tool output with --trajectory-format, head and tail (0 keeps all)
    #[arg(
        long,
        global = true,
        env = "LEMMATA_MAX_TOOL_CHARS",
        default_value_t = crate::datasource::trajectory::DEFAULT_MAX_TOOL_CHARS
    )]
    pub max_tool_chars: usize,

    /// Shell command that rewrites items wherever they load, after --trajectory-format: DataItem
    /// JSONL on stdin, the same items in the same order on stdout (only `state` and
    /// `evidence_units` may change). Its SHA-256 goes into manifests and the cache fingerprint. The
    /// files of a split made with it hold its output, so they are read as they are
    #[arg(long, global = true, env = "LEMMATA_PREPROCESSOR")]
    pub preprocessor: Option<String>,

    /// Load an adapter on a base it was not trained on, with a warning instead of an error
    #[arg(long, global = true)]
    pub allow_base_mismatch: bool,

    /// Directory of downloaded checkpoints, for reading and for new downloads. Default:
    /// $LEMMATA_MODELS_DIR, else ./models for a checkpoint that is already there, else
    /// ~/.cache/lemmata/models ($XDG_CACHE_HOME/lemmata/models), where new downloads go
    #[arg(long, global = true, value_name = "DIR")]
    pub models_dir: Option<PathBuf>,

    /// Requests at the same time to a model on a server, which `-c 'https://host|model'` or
    /// `-c 'https://host|model|revision'` names. LEMMATA_REMOTE_API_KEY holds its API key
    #[arg(
        long,
        global = true,
        env = "LEMMATA_REMOTE_CONCURRENCY",
        default_value_t = 4,
        value_parser = clap::value_parser!(u32).range(1..=256)
    )]
    pub remote_concurrency: u32,

    /// Seconds for one request to a server, from the connection to the end of the reply
    #[arg(
        long,
        global = true,
        env = "LEMMATA_REMOTE_TIMEOUT",
        default_value_t = 120,
        value_parser = clap::value_parser!(u64).range(1..=3600)
    )]
    pub remote_timeout: u64,

    /// Allow http:// to a server on another machine. Every network on the way can read the texts
    /// and the API key
    #[arg(long, global = true)]
    pub remote_allow_http: bool,

    /// Allow a climb plan, its ledger, or an ensemble file to name a server, which gets the texts
    /// and the API key
    #[arg(long, global = true)]
    pub remote_allow_in_files: bool,

    #[command(subcommand)]
    pub command: Commands,
}

pub use crate::model::native::{Backend, DeviceChoice};

/// Refuses `nan` and `inf` on a float flag. Rust parses both, and a NaN limit such as
/// `--min-accuracy nan` or `--budget-usd nan` passes every check that it should fail.
pub(crate) fn finite_float(arg: clap::Arg) -> clap::Arg {
    if arg.get_value_parser().type_id() != std::any::TypeId::of::<f64>() {
        return arg;
    }
    arg.value_parser(|s: &str| match s.parse::<f64>() {
        Ok(v) if v.is_finite() => Ok(v),
        _ => Err("expected a finite number"),
    })
}

fn finite_floats(command: clap::Command) -> clap::Command {
    command
        .mut_args(finite_float)
        .mut_subcommands(finite_floats)
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// The name of `models download` in 0.1. v0.3 removes it
    #[command(hide = true, alias = "pull")]
    Download(DownloadArgs),

    /// Serve a local or fine-tuned model over HTTP (`POST /v1/systemone`, `GET /healthz`, and interactive `/`)
    #[command(
        after_help = "Examples:\n  lemmata serve -c english --schema schema/questions.json --port 8080\n  lemmata serve -c multilingual --adapter runs/ft/artifacts --schema schema.json --port 8080\n  lemmata eval -c 'http://127.0.0.1:8080|english' --file data/customer_support.jsonl --schema schema/questions.json"
    )]
    Serve(ServeArgs),

    /// Classify data ingested from data/ folder, files, stdin, or inline text
    #[command(
        visible_alias = "run",
        alias = "predict",
        alias = "infer",
        after_help = "Examples:\n  lemmata classify \"I was charged twice\" --labels billing,technical,sales\n  lemmata classify --file data/customer_support.jsonl --schema schema/questions.json --format jsonl\n  lemmata classify -c deberta-v3 --file data/customer_support.jsonl --schema schema/questions.json --cache"
    )]
    Classify(ClassifyArgs),

    /// Evaluate a model on labelled data: accuracy, calibration, and gates for CI
    #[command(
        after_help = "Examples:\n  lemmata eval --file data/system1_golden_benchmark.jsonl --schema schema/system1_benchmark_questions.json\n  lemmata eval -c deberta-v3 --file data/system1_golden_benchmark.jsonl --schema schema/system1_benchmark_questions.json --output report.html\n  lemmata eval --file data/system1_golden_benchmark.jsonl --schema schema/system1_benchmark_questions.json --predictions-out runs/preds.jsonl --min-macro-f1 0.7 --max-ece 0.2"
    )]
    Eval(EvalArgs),

    /// The name of `eval` in 0.1. v0.3 removes it
    #[command(hide = true)]
    Test(EvalArgs),

    /// `eval` with timed passes and the formats of 0.1. v0.3 removes it
    #[command(
        hide = true,
        mut_arg("schema", |arg| arg.required(true)),
        mut_arg("iterations", |arg| arg.default_value("3")),
        mut_arg("warmup", |arg| arg.default_value("2"))
    )]
    Report(EvalArgs),

    /// Time a model: the latency of one request, or the throughput of a batch, with its memory
    #[command(
        after_help = "Examples:\n  lemmata bench --file data/customer_support.jsonl --schema schema/questions.json\n  lemmata --gpu-batch 16 bench --mode batched --file data/customer_support.jsonl --schema schema/questions.json --json"
    )]
    Bench(BenchArgs),

    /// `models list` and `models info` in 0.1. v0.3 removes it
    #[command(hide = true)]
    Info(InfoArgs),

    /// Find, download, import, inspect, and publish models
    #[command(
        after_help = "Examples:\n  lemmata models\n  lemmata models search toxicity\n  lemmata models info hf:answerdotai/ModernBERT-base\n  lemmata models download multilingual\n  lemmata models push runs/ft_v1/artifacts --repo my-org/my-model"
    )]
    Models(ModelsArgs),

    /// The name of `models inspect` in 0.1. v0.3 removes it
    #[command(hide = true)]
    Inspect(InspectArgs),

    /// Explain decisions via contrastive token leave-one-out margin ablation
    #[command(visible_alias = "why")]
    Explain(ExplainArgs),

    /// Give each item the set of labels that holds the right one with a chosen probability
    #[command(
        mut_args(|arg| arg.hide(true)),
        after_help = "Examples:\n  lemmata conformal fit --file data/system1_golden_benchmark.jsonl --schema schema/system1_benchmark_questions.json --alpha 0.1 --output runs/conformal.json\n  lemmata conformal predict --profile runs/conformal.json --text \"My card was charged twice\"\n  lemmata conformal eval --profile runs/conformal.json --file splits/test.jsonl\n  lemmata classify --conformal runs/conformal.json --file data/customer_support.jsonl --schema schema/system1_benchmark_questions.json"
    )]
    Conformal(ConformalArgs),

    /// Validate and lint question schemas against Laya head token budgets
    Schema(SchemaArgs),

    /// Pool several checkpoints into one ensemble and show where they disagree
    #[command(
        after_help = "Examples:\n  lemmata ensemble --file data/customer_support.jsonl --schema schema/questions.json\n  lemmata ensemble --checkpoints english,deberta-v3 --file data/customer_support.jsonl --schema schema/questions.json --fit-weights data/system1_golden_benchmark.jsonl"
    )]
    Ensemble(EnsembleArgs),

    /// Show or clear the saved decision cache that `--cache` reads and writes
    #[command(
        after_help = "Examples:\n  lemmata classify --file data/customer_support.jsonl --schema schema/questions.json --cache\n  lemmata cache stats\n  lemmata cache clear"
    )]
    Cache(CacheArgs),

    /// Decide which items to defer to a larger model or a person (a System 1 / System 2 cascade)
    #[command(
        after_help = "Examples:\n  lemmata defer fit -c typed-decisions --val-data data/system1_golden_benchmark.jsonl --schema schema/system1_benchmark_questions.json --target-accuracy 0.30 --export-policy policy.json\n  lemmata defer run -c typed-decisions --file data/customer_support.jsonl --schema schema/questions.json --policy policy.json"
    )]
    Defer(DeferArgs),

    /// Verify signed, hash-chained decision receipts
    #[command(
        after_help = "Examples:\n  lemmata classify --file data/customer_support.jsonl --schema schema/questions.json --receipts logs/receipts.jsonl\n  lemmata attest verify --receipts logs/receipts.jsonl"
    )]
    Attest(AttestArgs),

    /// Classify against a label taxonomy: a coarse label first, then a fine label
    #[command(
        after_help = "Examples:\n  lemmata taxonomy show --schema schema/banking_hierarchy.json\n  lemmata taxonomy run --schema schema/banking_hierarchy.json --file data/banking_tickets.jsonl --beam 2"
    )]
    Taxonomy(TaxonomyArgs),

    /// Automatically tune and calibrate temperature parameters per question bucket
    #[command(
        visible_alias = "tune",
        after_help = "Examples:\n  lemmata calibrate -c deberta-v3 --file data/system1_golden_benchmark.jsonl --schema schema/system1_benchmark_questions.json --min-bucket-samples 20 --persist-to-model"
    )]
    Calibrate(CalibrateArgs),

    /// Fit supervised linear probes on labelled data
    #[command(
        after_help = "Examples:\n  lemmata probe fit -c eurobert --data data/train.jsonl --schema schema/topics.json --output probes/eurobert-topics.json\n  lemmata classify -c eurobert --probe probes/eurobert-topics.json --file data/test.jsonl --schema schema/topics.json\n  lemmata probe refresh --split-dir splits/ --schema schema/topics.json --teacher-data teacher/round1.jsonl --embedding-cache runs/embeddings.safetensors --out runs/tier1"
    )]
    Probe(ProbeArgs),

    /// Flag items unlike the data a model was checked on (out-of-distribution detection)
    #[command(
        after_help = "Examples:\n  lemmata ood fit -f data/system1_golden_benchmark.jsonl -s schema/system1_benchmark_questions.json --question department -o runs/ood.json\n  lemmata ood score --profile runs/ood.json -f data/customer_support.jsonl"
    )]
    Ood(OodArgs),

    /// Compare models side by side, or with --paired test candidates against a base
    #[command(
        alias = "arena",
        after_help = "Examples:\n  lemmata compare --file data/system1_golden_benchmark.jsonl --schema schema/system1_benchmark_questions.json\n  lemmata compare -c english,english+runs/ft_v1/artifacts --file splits/test.jsonl --schema schema/questions.json\n  lemmata compare --paired --base english --candidate runs/ft_v1/artifacts --split-dir splits --schema schema/questions.json\n  lemmata compare --paired --candidate runs/ft_v1/artifacts --file splits/test.jsonl --cal-file splits/cal.jsonl --schema schema/questions.json --format md"
    )]
    Compare(CompareCommand),

    /// Canonicalize datasets, create leakage-safe splits, and run 5-stage preflight verification
    #[command(
        visible_alias = "data",
        after_help = "Examples:\n  lemmata dataset import --file raw/tickets.csv --schema schema/questions.json --output data/canonical.jsonl\n  lemmata dataset split --file data/canonical.jsonl --schema schema/questions.json --out-dir splits\n  lemmata dataset verify --split-dir splits --schema schema/questions.json"
    )]
    Dataset(DatasetArgs),

    /// Generate external-GPU fine-tuning bundles, verify PEFT artifacts, merge weights, and sync runs
    #[command(
        visible_alias = "ft",
        after_help = "Examples:\n  lemmata finetune prepare --split-dir splits --schema schema/questions.json -c english --method lora --out runs/ft_v1\n  lemmata finetune push --run runs/ft_v1 --remote ubuntu@gpu-box:~/ft/ft_v1 --dry-run\n  lemmata finetune verify --artifact runs/ft_v1/artifacts --split-dir splits\n  lemmata finetune merge --adapter runs/ft_v1/artifacts --output models/laya-ft"
    )]
    Finetune(FinetuneArgs),

    /// Check an NVIDIA GPU host, and set it up for fine-tuning
    #[command(
        after_help = "Examples:\n  lemmata gpu doctor\n  lemmata gpu setup --dry-run\n  lemmata gpu setup --nvme-dir /opt/dlami/nvme"
    )]
    Gpu(GpuArgs),

    /// Train on rented GPUs: set up a cloud account, and watch or stop the machines that lemmata starts there
    #[command(
        after_help = "Examples:\n  lemmata provider aws init --dry-run\n  lemmata provider aws init --bucket my-lemmata-runs\n  lemmata finetune run --provider aws --split-dir splits --schema schema/questions.json -c multilingual --out runs/ft_aws --budget-usd 5 --max-hours 1\n  lemmata provider aws ls\n  lemmata provider aws kill --all"
    )]
    Provider(ProviderArgs),

    /// The name of `compare --paired` in 0.1. v0.3 removes it
    #[command(hide = true, alias = "ab")]
    Experiment(ExperimentArgs),

    /// Pick the unlabeled items System 1 is least sure of, and label them with a teacher LLM
    #[command(
        after_help = "Examples:\n  lemmata teacher select --unlabeled pool.jsonl --split-dir splits --schema schema/questions.json -c english --max-queries 250 --output runs/teacher/r1_queue.jsonl\n  lemmata teacher label --queue runs/teacher/r1_queue.jsonl --schema schema/questions.json --teacher anthropic:claude-opus-5-6 --max-teacher-usd 5 --audit-val splits/val.jsonl --output runs/teacher/r1_labeled.jsonl\n  lemmata teacher label --queue runs/teacher/r1_queue.jsonl --schema schema/questions.json --teacher-cmd \"python3 my_teacher.py\" --output runs/teacher/r1_labeled.jsonl"
    )]
    Teacher(TeacherArgs),
    /// Hill-climb on the val split: run a plan of candidates, rank them, and score the winner on test once
    #[command(
        after_help = "Examples:\n  lemmata climb init --split-dir splits --schema schema/questions.json\n  lemmata climb run --plan climb.json --budget-usd 10 --max-hours 2\n  lemmata climb run --provider aws --max-parallel 4 --budget-usd 10 --max-hours 2\n  lemmata climb board --pareto --format md\n  lemmata climb diff <run_a> <run_b>\n  lemmata climb finalize --test splits/test.jsonl"
    )]
    Climb(ClimbArgs),

    /// Practical end-to-end CLI workflow recipes and quickstart cookbook
    #[command(
        visible_alias = "cookbook",
        visible_alias = "howto",
        alias = "cheatsheet"
    )]
    Guide(GuideArgs),

    /// Generate shell auto-completions for bash, elvish, fish, powershell, or zsh
    Completions(CompletionsArgs),
}

#[derive(Args, Debug)]
pub struct CompletionsArgs {
    /// Target shell to generate completions for
    #[arg(value_enum)]
    pub shell: clap_complete::Shell,
}

/// Where a successful run is recorded (`runs/ledger.jsonl`), and the GPU price for its costs.
#[derive(Args, Debug, Clone)]
pub struct LedgerArgs {
    /// Run ledger that a successful run appends one JSON line to
    #[arg(long, default_value = crate::engine::ledger::LEDGER_FILE)]
    pub ledger: PathBuf,

    /// Do not record this run in the ledger
    #[arg(long, conflicts_with = "ledger")]
    pub no_ledger: bool,

    /// GPU price in USD per hour, for the ledger's cost columns (default: AWS g6.xlarge on demand)
    #[arg(long, env = "LEMMATA_GPU_HOURLY_USD", default_value_t = crate::engine::ledger::DEFAULT_GPU_HOURLY_USD)]
    pub gpu_hourly_usd: f64,
}

#[derive(Args, Debug)]
pub struct DownloadArgs {
    /// Model checkpoint (english, multilingual, typed-decisions, route, modernbert-zeroshot, modernbert-nli, deberta-v3, eurobert, neobert, minilm-nli)
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,

    /// Download or verify all 8 local System 1 checkpoints
    #[arg(long)]
    pub all: bool,

    /// Destination directory for model weights. The default is the checkpoint's own directory (see --models-dir)
    #[arg(short, long)]
    pub target_dir: Option<PathBuf>,

    /// List the files and their sizes, and download nothing
    #[arg(long)]
    pub dry_run: bool,

    /// Only verify existing local model files
    #[arg(long)]
    pub verify_only: bool,
}

#[derive(Args, Debug)]
pub struct ClassifyArgs {
    /// Inline text snippet to classify (positional shortcut for --text)
    #[arg(value_name = "TEXT", conflicts_with_all = ["text", "file", "stdin"])]
    pub positional_text: Option<String>,

    /// Directory to ingest data from (default: data)
    #[arg(long, default_value = "data")]
    pub data_dir: PathBuf,

    /// Specific file to ingest (JSON, JSONL, CSV, TXT)
    #[arg(short, long, conflicts_with_all = ["stdin", "text"])]
    pub file: Option<PathBuf>,

    /// Read data streamed from standard input
    #[arg(long, conflicts_with = "text")]
    pub stdin: bool,

    /// Classify inline text snippet directly from command line
    #[arg(short, long)]
    pub text: Option<String>,

    /// Path to a JSON schema file defining questions (Laya format)
    #[arg(short, long)]
    pub schema: Option<PathBuf>,

    /// Inline question type: choice, score, or noul
    #[arg(long, default_value = "choice")]
    pub qtype: String,

    /// Inline question instructions
    #[arg(
        short,
        long,
        default_value = "Classify the topic or sentiment of this text"
    )]
    pub instruction: String,

    /// Comma-separated labels for choice question (e.g. "billing,technical,sales,other")
    #[arg(short, long, default_value = "billing,technical,sales,other")]
    pub labels: String,

    /// Model checkpoint slug or local checkpoint directory (english, multilingual, typed-decisions, route, modernbert-zeroshot, modernbert-nli, deberta-v3, eurobert, neobert, minilm-nli, `<DIR>`, or `'https://host|model'` for a model on a server)
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,

    /// Path to a fine-tuned PEFT adapter directory (`adapter_config.json` + `adapter_model.safetensors`) folded at load time
    #[arg(long, value_name = "DIR")]
    pub adapter: Option<PathBuf>,

    /// Score with an ensemble file from `lemmata ensemble --export-ensemble`, in place of -c and
    /// --adapter. Its members are served as they were trained
    #[arg(long, value_name = "FILE", conflicts_with_all = ["checkpoint", "adapter", "probe", "config", "temperature", "chunk_strategy", "hypothesis_template", "multi_label", "multi_label_threshold"])]
    pub ensemble: Option<PathBuf>,

    /// Temperature scaling factor
    #[arg(long, default_value_t = 1.0)]
    pub temperature: f64,

    /// Output presentation format (table, json, pretty, compact, csv, jsonl)
    #[arg(long, default_value = "table")]
    pub format: OutputFormat,

    /// Write output to specified file instead of stdout
    #[arg(short, long)]
    pub output: Option<PathBuf>,

    /// Filter output to only include decisions flagged for supervisor escalation
    #[arg(long)]
    pub escalate_only: bool,

    /// Limit maximum number of ingested items
    #[arg(short = 'n', long)]
    pub limit: Option<usize>,

    /// Enable multi-label classification using independent sigmoid scoring (on by itself for a
    /// model fine-tuned multi-label)
    #[arg(long)]
    pub multi_label: bool,

    /// Multi-label decision threshold for sigmoid probabilities
    #[arg(long, default_value_t = 0.40)]
    pub multi_label_threshold: f64,

    /// Path to custom JSON model/agent config (e.g. rl_agent_config.json with temperature buckets)
    #[arg(long)]
    pub config: Option<PathBuf>,

    /// Supervisor escalation probability threshold (default: 0.50)
    #[arg(long, default_value_t = 0.50)]
    pub escalate_threshold: f64,

    /// Reuse saved decisions for inputs seen before with the same model and settings (see `lemmata cache`)
    #[arg(long)]
    pub cache: bool,

    /// Print the cache hit and miss counts for this run
    #[arg(long, requires = "cache")]
    pub cache_stats: bool,

    /// Append one signed, hash-chained receipt per decision to this JSONL file. Check it with `lemmata attest verify`
    #[arg(long)]
    pub receipts: Option<PathBuf>,

    /// HMAC-SHA256 key that signs the receipts. Prefer the LEMMATA_ATTEST_KEY environment variable: a key on the command line stays in shell history
    #[arg(long, env = "LEMMATA_ATTEST_KEY", hide_env_values = true)]
    pub attest_key: Option<String>,

    /// Comma-separated file extensions to ingest from directory (e.g. "json,jsonl,csv")
    #[arg(long)]
    pub extensions: Option<String>,

    /// Do not recursively traverse subdirectories
    #[arg(long)]
    pub no_recursive: bool,

    /// Custom NLI hypothesis or MLM verbalizer template (e.g. "This support ticket is about {label}.")
    #[arg(long)]
    pub hypothesis_template: Option<String>,

    /// Long text: auto (the strategy a fine-tuned model was trained with, else truncate-prefix),
    /// truncate-prefix, head-tail, or sliding-window
    #[arg(long, default_value = "auto")]
    pub chunk_strategy: String,

    /// Probe or probe bundle from `lemmata probe fit` or `probe refresh`. Each probe replaces
    /// zero-shot scoring for its question
    #[arg(long)]
    pub probe: Option<PathBuf>,

    /// Profile from `lemmata conformal fit`: adds to each answer the set of labels that holds the
    /// right one with the profile's probability
    #[arg(long, value_name = "FILE")]
    pub conformal: Option<PathBuf>,
}

/// `lemmata compare` ranks several models, or with --paired tests candidates against one base.
#[derive(Debug)]
pub enum CompareCommand {
    Arena(CompareArgs),
    Paired(ExperimentArgs),
}

impl clap::FromArgMatches for CompareCommand {
    fn from_arg_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        if matches.get_flag("paired") {
            ExperimentArgs::from_arg_matches(matches).map(Self::Paired)
        } else {
            CompareArgs::from_arg_matches(matches).map(Self::Arena)
        }
    }

    fn update_from_arg_matches(&mut self, matches: &clap::ArgMatches) -> Result<(), clap::Error> {
        *self = Self::from_arg_matches(matches)?;
        Ok(())
    }
}

impl Args for CompareCommand {
    /// The flags of both. Those that only `ExperimentArgs` has need --paired.
    fn augment_args(cmd: clap::Command) -> clap::Command {
        let paired = clap::Arg::new("paired")
            .long("paired")
            .action(clap::ArgAction::SetTrue)
            .help("Test each --candidate against --base on the same items: accuracy change with its interval, McNemar test, calibration, latency, and a verdict");
        let mut cmd = CompareArgs::augment_args(cmd).arg(paired);
        let experiment = ExperimentArgs::augment_args(clap::Command::new("paired"));
        for arg in experiment.get_arguments() {
            if cmd.get_arguments().any(|a| a.get_id() == arg.get_id()) {
                continue;
            }
            let needed = arg.is_required_set();
            // clap skips `requires` when a flag is given that conflicts with --paired.
            let arg = arg
                .clone()
                .required(false)
                .requires("paired")
                .conflicts_with_all(["checkpoints", "data_dir", "top_disagreements"]);
            let arg = arg.help_heading("With --paired");
            cmd = cmd.arg(match needed {
                true => arg.required_if_eq("paired", "true"),
                false => arg,
            });
        }
        cmd
    }

    fn augment_args_for_update(cmd: clap::Command) -> clap::Command {
        Self::augment_args(cmd)
    }
}

#[derive(Args, Debug)]
pub struct CompareArgs {
    /// Comma-separated list of System 1 checkpoints to compare (default: all)
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "models",
        visible_alias = "model",
        default_value = "all",
        conflicts_with = "paired"
    )]
    pub checkpoints: String,

    /// Directory to ingest data from (default: data)
    #[arg(long, default_value = "data", conflicts_with = "paired")]
    pub data_dir: PathBuf,

    /// Specific file to evaluate
    #[arg(short, long, visible_aliases = ["test-data", "test-file"])]
    pub file: Option<PathBuf>,

    /// Path to questions schema JSON file
    #[arg(short, long)]
    pub schema: Option<PathBuf>,

    /// Number of top model disagreement examples to highlight
    #[arg(long, default_value_t = 5, conflicts_with = "paired")]
    pub top_disagreements: usize,

    /// Disaggregate accuracy by diagnostic slice (auto, prefix, script, length, or `field:<name>`)
    #[arg(long)]
    pub slice_by: Option<String>,

    /// Custom NLI hypothesis or MLM verbalizer template (e.g. "This support ticket is about {label}.")
    #[arg(long)]
    pub hypothesis_template: Option<String>,

    /// Long text: auto (the strategy a fine-tuned model was trained with, else truncate-prefix),
    /// truncate-prefix, head-tail, or sliding-window
    #[arg(long, default_value = "auto")]
    pub chunk_strategy: String,

    /// Print the report as JSON
    #[arg(long)]
    pub json: bool,

    /// Write the comparison as one standalone offline HTML page
    #[arg(long, value_name = "FILE")]
    pub html_out: Option<PathBuf>,

    /// Include user row text (changed answers) in the HTML report (off by default so reports are
    /// safe to share)
    #[arg(long, requires = "html_out")]
    pub html_examples: bool,
}

#[derive(Args, Debug)]
pub struct EvalArgs {
    /// Directory to read labelled data from
    #[arg(long, default_value = "data")]
    pub data_dir: PathBuf,

    /// Labelled file to evaluate: its rows have a `ground_truth` or a `label` field
    #[arg(short, long)]
    pub file: Option<PathBuf>,

    /// Read the rows from standard input
    #[arg(long)]
    pub stdin: bool,

    /// One inline text. It has no label, so --iterations can only time it
    #[arg(short, long)]
    pub text: Option<String>,

    /// Path to questions schema JSON file
    #[arg(short, long)]
    pub schema: Option<PathBuf>,

    /// Model checkpoint slug or local checkpoint directory (english, multilingual, typed-decisions, route, modernbert-zeroshot, modernbert-nli, deberta-v3, eurobert, neobert, minilm-nli, `<DIR>`, or `'https://host|model'` for a model on a server)
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,

    /// Path to a fine-tuned PEFT adapter directory (`adapter_config.json` + `adapter_model.safetensors`) folded at load time
    #[arg(long, value_name = "DIR")]
    pub adapter: Option<PathBuf>,

    /// Score with an ensemble file from `lemmata ensemble --export-ensemble`, in place of -c and
    /// --adapter. Its members are served as they were trained
    #[arg(long, value_name = "FILE", conflicts_with_all = ["checkpoint", "adapter", "probe", "config", "temperature", "chunk_strategy", "hypothesis_template"])]
    pub ensemble: Option<PathBuf>,

    /// Temperature scaling factor during evaluation
    #[arg(long)]
    pub temperature: Option<f64>,

    /// Path to custom JSON model/agent config (e.g. calibrated config with temperature & cost_weights)
    #[arg(long)]
    pub config: Option<PathBuf>,

    /// Probe or probe bundle from `lemmata probe fit` or `probe refresh`. Each probe replaces
    /// zero-shot scoring for its question
    #[arg(long)]
    pub probe: Option<PathBuf>,

    /// Custom NLI hypothesis or MLM verbalizer template (e.g. "This support ticket is about {label}.")
    #[arg(long)]
    pub hypothesis_template: Option<String>,

    /// Long text: auto (the strategy a fine-tuned model was trained with, else truncate-prefix),
    /// truncate-prefix, head-tail, or sliding-window
    #[arg(long, default_value = "auto")]
    pub chunk_strategy: String,

    /// An answer counts as escalated when its escalation probability is at least this
    #[arg(long, default_value_t = 0.50)]
    pub escalate_threshold: f64,

    /// Also measure each slice of the items (auto, prefix, script, length, or `field:<name>`)
    #[arg(long)]
    pub slice_by: Option<String>,

    /// Minimum required accuracy (exits with error if accuracy falls below this threshold, e.g. 0.85)
    #[arg(long, visible_alias = "fail-under")]
    pub min_accuracy: Option<f64>,

    /// Minimum required macro-F1, the mean over the questions
    #[arg(long)]
    pub min_macro_f1: Option<f64>,

    /// Maximum allowed Expected Calibration Error (ECE) before failing CI
    #[arg(long)]
    pub max_ece: Option<f64>,

    /// Maximum allowed mean negative log-likelihood (NLL, in nats) before failing CI
    #[arg(long)]
    pub max_nll: Option<f64>,

    /// Path to baseline evaluation metrics JSON to compare against for CI regression gating
    #[arg(long)]
    pub baseline: Option<PathBuf>,

    /// Save current evaluation metrics JSON to a baseline file
    #[arg(long)]
    pub save_baseline: Option<PathBuf>,

    /// How far accuracy and macro-F1 may fall below --baseline before failing CI (default: 0.0).
    /// ECE may rise by as much, and always by 0.02
    #[arg(long, default_value_t = 0.0)]
    pub max_regression: f64,

    /// Time this many passes over the items. The table, Markdown, and JSON then also have the speed,
    /// and how sure the answers are. Without it, one pass evaluates all items as fast as it can
    #[arg(short, long, value_name = "N")]
    pub iterations: Option<usize>,

    /// Passes before the timed ones
    #[arg(short, long, value_name = "N")]
    pub warmup: Option<usize>,

    /// What to print
    #[arg(long, value_enum, default_value_t = ReportFormat::Table)]
    pub format: ReportFormat,

    /// The same as --format json
    #[arg(long, conflicts_with = "format")]
    pub json: bool,

    /// Also write the evaluation to this file: .csv, .md, .html (a web page with charts, which
    /// opens offline), or JSON for any other extension
    #[arg(short, long)]
    pub output: Option<PathBuf>,

    /// Write the evaluation as one web page with charts, which opens offline
    #[arg(long, value_name = "FILE")]
    pub html_out: Option<PathBuf>,

    /// Include user row text (wrong answers) in the HTML report (off by default so reports are
    /// safe to share)
    #[arg(long)]
    pub html_examples: bool,

    /// Write every answer to this JSONL file, with its label and probabilities
    #[arg(long, value_name = "FILE")]
    pub predictions_out: Option<PathBuf>,

    /// Comma-separated file extensions to ingest from directory
    #[arg(long)]
    pub extensions: Option<String>,

    /// Do not recursively traverse subdirectories
    #[arg(long)]
    pub no_recursive: bool,

    /// Override hard failure when evaluating a fine-tuned adapter on items that overlap with its training split
    #[arg(long)]
    pub allow_leakage: bool,
}

#[derive(Args, Debug)]
pub struct BenchArgs {
    /// Directory to ingest data from (default: data)
    #[arg(long, default_value = "data")]
    pub data_dir: PathBuf,

    /// Specific file to benchmark
    #[arg(short, long)]
    pub file: Option<PathBuf>,

    /// Path to questions schema JSON file
    #[arg(short, long)]
    pub schema: Option<PathBuf>,

    /// What to time: one item at a time, for the latency of a request, or all items at once, for
    /// the throughput. On a GPU, --gpu-batch sets how many items one forward pass scores
    #[arg(long, value_enum, default_value = "sequential")]
    pub mode: BenchMode,

    /// Number of benchmark passes over the dataset
    #[arg(short, long, default_value_t = 10)]
    pub iterations: usize,

    /// Number of warmup passes before recording metrics
    #[arg(short, long, default_value_t = 3)]
    pub warmup: usize,

    /// Model checkpoint (english, multilingual, typed-decisions, auto-best, modernbert-zeroshot, deberta-v3, eurobert, neobert, minilm-nli)
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,

    /// Score with an ensemble file from `lemmata ensemble --export-ensemble`, in place of -c and
    /// --adapter. Its members are served as they were trained
    #[arg(long, value_name = "FILE", conflicts_with_all = ["checkpoint", "adapter", "probe", "config"])]
    pub ensemble: Option<PathBuf>,

    /// Probe or probe bundle from `lemmata probe fit` or `probe refresh`. Each probe replaces
    /// zero-shot scoring for its question
    #[arg(long)]
    pub probe: Option<PathBuf>,

    /// Path to custom JSON model/agent config (e.g. calibrated config with temperature & cost_weights)
    #[arg(long)]
    pub config: Option<PathBuf>,

    /// Count the first answer, which loads the weights, in the latencies and the throughput. The
    /// output shows its time in any case
    #[arg(long)]
    pub include_cold_load: bool,

    /// Output benchmark metrics as JSON
    #[arg(long)]
    pub json: bool,

    /// Comma-separated file extensions to ingest from directory
    #[arg(long)]
    pub extensions: Option<String>,

    /// Do not recursively traverse subdirectories
    #[arg(long)]
    pub no_recursive: bool,

    /// Path to a fine-tuned PEFT adapter directory folded at load time
    #[arg(long, value_name = "DIR")]
    pub adapter: Option<PathBuf>,
}

#[derive(Args, Debug)]
pub struct InfoArgs {
    /// Model checkpoint (all, english, multilingual, typed-decisions, auto-best, modernbert-zeroshot, deberta-v3, eurobert, neobert, minilm-nli)
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "all"
    )]
    pub checkpoint: String,

    /// Check this directory for downloaded checkpoints. The default is each checkpoint's own directory (see --models-dir)
    #[arg(long)]
    pub local_dir: Option<PathBuf>,

    /// Scan and display live disk & architecture inventory across all local checkpoints (and custom HF directories)
    #[arg(long)]
    pub inventory: bool,

    /// Inspect a specific local Hugging Face checkpoint directory (config.json + model.safetensors)
    #[arg(long)]
    pub inspect_dir: Option<PathBuf>,

    /// Output model specifications as JSON
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct InspectArgs {
    /// Path to model.safetensors file or model directory to inspect (default: the one of `english`)
    #[arg(short, long)]
    pub file: Option<PathBuf>,

    /// Model checkpoint (english, multilingual, typed-decisions, auto-best, modernbert-zeroshot, deberta-v3, eurobert, neobert, minilm-nli)
    #[arg(short, long, short_alias = 'm', visible_alias = "model")]
    pub checkpoint: Option<String>,

    /// Output report as JSON
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct ExplainArgs {
    /// Text to explain (can also be passed as a positional argument)
    #[arg(short, long)]
    pub text: Option<String>,

    /// Inline text to explain (positional)
    #[arg(value_name = "TEXT")]
    pub input_text: Option<String>,

    /// Path to questions schema JSON file
    #[arg(short, long)]
    pub schema: Option<PathBuf>,

    /// Comma-separated labels for an inline question, used when no --schema is given
    #[arg(short, long, default_value = "billing,technical,sales,other")]
    pub labels: String,

    /// Specific question ID to explain
    #[arg(long)]
    pub qid: Option<String>,

    /// Target winning choice to explain (auto-detected top-1 prediction if omitted)
    #[arg(long)]
    pub target: Option<String>,

    /// Contrast runner-up choice (auto-detected top-2 prediction if omitted)
    #[arg(long)]
    pub contrast: Option<String>,

    /// Model checkpoint (english, multilingual, typed-decisions, auto-best, modernbert-zeroshot, deberta-v3, eurobert, neobert, minilm-nli)
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,

    /// Output explanation report as JSON
    #[arg(long)]
    pub json: bool,

    /// Path to a fine-tuned PEFT adapter directory folded at load time
    #[arg(long, value_name = "DIR")]
    pub adapter: Option<PathBuf>,
}

#[derive(Args, Debug)]
#[command(args_conflicts_with_subcommands = true)]
pub struct ConformalArgs {
    #[command(subcommand)]
    pub action: Option<ConformalCommands>,

    #[command(flatten)]
    pub one_file: ConformalOneFileArgs,
}

#[derive(Subcommand, Debug)]
pub enum ConformalCommands {
    /// Find how large the sets must be, on labelled items that the model was not trained on
    Fit(ConformalFitArgs),

    /// Measure the coverage and the size of the sets on other labelled items
    Eval(ConformalEvalArgs),

    /// Show the set of labels for each item
    Predict(ConformalPredictArgs),
}

/// The model of a conformal profile. It must be the same one in each command.
#[derive(Args, Debug)]
pub struct ConformalModelArgs {
    /// Model checkpoint (english, multilingual, typed-decisions, auto-best, modernbert-zeroshot, deberta-v3, eurobert, neobert, minilm-nli)
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,

    /// Path to a fine-tuned PEFT adapter directory folded at load time
    #[arg(long, value_name = "DIR")]
    pub adapter: Option<PathBuf>,

    /// Score with an ensemble file from `lemmata ensemble --export-ensemble`, in place of -c and
    /// --adapter. Its members are served as they were trained
    #[arg(long, value_name = "FILE", conflicts_with_all = ["checkpoint", "adapter", "probe"])]
    pub ensemble: Option<PathBuf>,

    /// Probe or probe bundle from `lemmata probe fit` or `probe refresh`. Each probe replaces
    /// zero-shot scoring for its question
    #[arg(long, value_name = "FILE")]
    pub probe: Option<PathBuf>,
}

#[derive(Args, Debug)]
pub struct ConformalFitArgs {
    /// Labelled items that the model was not trained on, such as `cal.jsonl` of `dataset split`
    #[arg(short, long, visible_alias = "cal")]
    pub file: PathBuf,

    /// Question schema
    #[arg(short, long)]
    pub schema: PathBuf,

    /// Share of new items whose set may miss the right label: 0.05 gives sets that hold it for 95%.
    /// An alpha takes at least 1/alpha - 1 labelled items: 19 for 0.05, 99 for 0.01. Items with the
    /// same `leakage_group_id` count once
    #[arg(short, long, default_value_t = 0.05)]
    pub alpha: f64,

    /// File to write the profile to
    #[arg(short, long, visible_alias = "out")]
    pub output: PathBuf,

    /// Fit on items that the model was trained on. Only for debugging: the sets are too small for new
    /// items
    #[arg(long)]
    pub allow_leakage: bool,

    #[command(flatten)]
    pub model: ConformalModelArgs,
}

#[derive(Args, Debug)]
pub struct ConformalEvalArgs {
    /// Profile from `lemmata conformal fit`
    #[arg(long, value_name = "FILE")]
    pub profile: PathBuf,

    /// Labelled items other than the calibration items, such as `test.jsonl` of `dataset split`
    #[arg(short, long)]
    pub file: PathBuf,

    /// Question schema (default: the one in the profile)
    #[arg(short, long)]
    pub schema: Option<PathBuf>,

    /// Score items that the profile was fitted on or the model was trained on. Only for debugging:
    /// their coverage says little about new items
    #[arg(long)]
    pub allow_leakage: bool,

    /// Output the report as JSON
    #[arg(long)]
    pub json: bool,

    #[command(flatten)]
    pub model: ConformalModelArgs,
}

#[derive(Args, Debug)]
pub struct ConformalPredictArgs {
    /// Profile from `lemmata conformal fit`
    #[arg(long, value_name = "FILE")]
    pub profile: PathBuf,

    /// Items, labelled or not
    #[arg(short, long, conflicts_with = "text", required_unless_present = "text")]
    pub file: Option<PathBuf>,

    /// Inline text snippet
    #[arg(short, long)]
    pub text: Option<String>,

    /// Question schema (default: the one in the profile)
    #[arg(short, long)]
    pub schema: Option<PathBuf>,

    /// Write the sets to this JSONL file, one item per line, and print no table
    #[arg(short, long)]
    pub output: Option<PathBuf>,

    /// Output the sets as JSON
    #[arg(long, conflicts_with = "output")]
    pub json: bool,

    #[command(flatten)]
    pub model: ConformalModelArgs,
}

/// The flags of 0.1, which fits and measures the sets of one question on the same items. v0.3
/// removes them.
#[derive(Args, Debug)]
pub struct ConformalOneFileArgs {
    #[arg(long, default_value = "data")]
    pub data_dir: PathBuf,

    #[arg(short, long)]
    pub file: Option<PathBuf>,

    #[arg(short, long)]
    pub schema: Option<PathBuf>,

    #[arg(short, long, default_value_t = 0.05)]
    pub alpha: f64,

    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,

    #[arg(long)]
    pub qid: Option<String>,

    #[arg(long)]
    pub json: bool,

    #[arg(long, value_name = "DIR")]
    pub adapter: Option<PathBuf>,
}

#[derive(Args, Debug)]
pub struct SchemaArgs {
    #[command(subcommand)]
    pub action: SchemaCommands,
}

#[derive(Subcommand, Debug)]
pub enum SchemaCommands {
    /// Validate question schema criteria and verify token budget limits
    Validate(SchemaValidateArgs),

    /// Automatically infer questions and synthesize criteria from raw data
    Infer(SchemaInferArgs),

    /// Shorten the descriptions of options until a model reads each question in one pass
    Optimize(SchemaOptimizeArgs),
}

#[derive(Args, Debug)]
pub struct SchemaValidateArgs {
    /// Path to schema JSON file to validate
    pub schema: PathBuf,

    /// Model checkpoint (english, multilingual, typed-decisions, auto-best, modernbert-zeroshot, deberta-v3, eurobert, neobert, minilm-nli)
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,
}

#[derive(Args, Debug)]
pub struct SchemaInferArgs {
    /// Data file, in any format that `dataset import` reads, or a directory of them
    #[arg(short, long)]
    pub data: PathBuf,

    /// Name of column containing input text (auto-detected if omitted)
    #[arg(long)]
    pub text_col: Option<String>,

    /// Comma-separated target column names to infer questions for (auto-detected if omitted)
    #[arg(long)]
    pub target_cols: Option<String>,

    /// Model checkpoint (english, multilingual, typed-decisions, auto-best, modernbert-zeroshot, deberta-v3, eurobert, neobert, minilm-nli)
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,

    /// Output file path to save inferred schema JSON
    #[arg(short, long)]
    pub output: Option<PathBuf>,

    /// Let a language model write the instructions and the criteria: `<provider>:<model>`, with
    /// bedrock, anthropic, openai, or gemini. It gets up to 5 texts of each option, so these leave
    /// your machine
    #[arg(long, value_name = "PROVIDER:MODEL")]
    pub llm: Option<String>,

    /// The most that --llm may cost, in US dollars: no request starts that could pass it
    #[arg(long, value_name = "USD", requires = "llm")]
    pub max_llm_usd: Option<f64>,

    /// Price override: USD per million input tokens
    #[arg(long, requires = "llm")]
    pub price_in_per_mtok: Option<f64>,

    /// Price override: USD per million output tokens
    #[arg(long, requires = "llm")]
    pub price_out_per_mtok: Option<f64>,

    /// Prices for more models, or other ones than the list prices: a JSON object of
    /// `{"<model>": [input, output]}` in USD per million tokens
    #[arg(long, value_name = "FILE", requires = "llm")]
    pub prices_file: Option<PathBuf>,
}

#[derive(Args, Debug)]
pub struct EnsembleArgs {
    /// Comma-separated models: checkpoints, `hf:<org>/<repo>`, local dirs, or base+adapter
    /// (`deberta-v3+runs/ft1/artifacts`). Default: the installed ones of english, deberta-v3, and
    /// modernbert-zeroshot, one per model family
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "models",
        visible_alias = "model"
    )]
    pub checkpoints: Option<String>,

    /// Comma-separated member weights (e.g. "0.4,0.3,0.3"). Default: equal weights
    #[arg(short, long, conflicts_with = "fit_weights")]
    pub weights: Option<String>,

    /// Fit the member weights on this labelled file (lowest log loss of the true label), print them, and use them
    #[arg(long, value_name = "LABELLED_FILE")]
    pub fit_weights: Option<PathBuf>,

    /// Fit the weights on items that a member was trained on. Only for debugging: its weight is too
    /// high for new items
    #[arg(long, requires = "fit_weights")]
    pub allow_leakage: bool,

    /// Write the members and their weights (fitted, given, or equal) to this ensemble file, which
    /// `--ensemble` and `compare --paired --candidate` take. Without --file, --stdin, or --text,
    /// lemmata writes it and stops
    #[arg(long, value_name = "FILE")]
    pub export_ensemble: Option<PathBuf>,

    /// Flag a question as disputed when the members' disagreement (mutual information, in nats) exceeds this value
    #[arg(long, default_value_t = 0.15)]
    pub disagreement_threshold: f64,

    /// Directory to ingest data from (default: data)
    #[arg(long, default_value = "data")]
    pub data_dir: PathBuf,

    /// Specific file to ingest
    #[arg(short, long)]
    pub file: Option<PathBuf>,

    /// Read data streamed from standard input
    #[arg(long)]
    pub stdin: bool,

    /// Classify inline text snippet directly from command line
    #[arg(short, long)]
    pub text: Option<String>,

    /// Path to questions schema JSON file
    #[arg(short, long)]
    pub schema: Option<PathBuf>,

    /// Optional path to save consensus output to file
    #[arg(short, long)]
    pub output: Option<PathBuf>,

    /// Output presentation format (table, json, pretty, compact)
    #[arg(long, default_value = "table")]
    pub format: OutputFormat,

    /// Output report as JSON
    #[arg(long)]
    pub json: bool,

    #[command(flatten)]
    pub ledger: LedgerArgs,
}

#[derive(Args, Debug)]
pub struct CacheArgs {
    #[command(subcommand)]
    pub action: CacheCommands,
}

#[derive(Subcommand, Debug)]
pub enum CacheCommands {
    /// Show the saved cache files: one per model fingerprint, with decision counts and sizes
    Stats {
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },

    /// Delete every saved cache file
    Clear,
}

#[derive(Args, Debug)]
pub struct DeferArgs {
    #[command(subcommand)]
    pub action: DeferCommands,
}

#[derive(Subcommand, Debug)]
pub enum DeferCommands {
    /// Choose the loosest risk threshold whose kept items reach a target accuracy with a stated confidence
    Fit(DeferFitArgs),

    /// Keep or defer each item, with a threshold from `defer fit`
    Run(DeferRunArgs),
}

#[derive(Args, Debug)]
pub struct DeferFitArgs {
    /// Labelled validation data (JSON, JSONL, or CSV with ground truth), not the data you test on
    #[arg(short, long, visible_alias = "eval-data", visible_alias = "file")]
    pub val_data: PathBuf,

    /// Path to questions schema JSON file
    #[arg(short, long)]
    pub schema: PathBuf,

    /// Accuracy that the kept items must reach (e.g. 0.95 for 95%)
    #[arg(long, visible_alias = "target-acc", default_value_t = 0.95)]
    pub target_accuracy: f64,

    /// Probability that the kept items reach the target accuracy on new data from the same source
    #[arg(long, default_value_t = 0.95)]
    pub confidence: f64,

    /// System 2 cost per deferred item in USD, for the cost column
    #[arg(long, default_value_t = 0.005)]
    pub system2_cost: f64,

    /// Model checkpoint (english, multilingual, typed-decisions, auto-best, modernbert-zeroshot, deberta-v3, eurobert, neobert, minilm-nli)
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,

    /// Write the chosen threshold to this JSON file, for `defer run --policy`
    #[arg(long)]
    pub export_policy: Option<PathBuf>,

    /// Probe or probe bundle from `lemmata probe fit` or `probe refresh`. Each probe replaces
    /// zero-shot scoring for its question
    #[arg(long, conflicts_with = "ensemble")]
    pub probe: Option<PathBuf>,

    /// Fit on items that the model was trained on. Only for debugging: the bound does not hold for
    /// new items
    #[arg(long)]
    pub allow_leakage: bool,

    /// Output the fit as JSON
    #[arg(long)]
    pub json: bool,

    /// Write the deferral fit report as one standalone offline HTML page
    #[arg(long, value_name = "FILE")]
    pub html_out: Option<PathBuf>,

    /// Include user row text (deferred items) in the HTML report (off by default so reports are
    /// safe to share)
    #[arg(long)]
    pub html_examples: bool,

    /// Path to a fine-tuned PEFT adapter directory folded at load time
    #[arg(long, value_name = "DIR")]
    pub adapter: Option<PathBuf>,

    /// Score with an ensemble file from `lemmata ensemble --export-ensemble`, in place of -c and
    /// --adapter. Its members are served as they were trained
    #[arg(long, value_name = "FILE", conflicts_with_all = ["checkpoint", "adapter"])]
    pub ensemble: Option<PathBuf>,

    #[command(flatten)]
    pub ledger: LedgerArgs,
}

#[derive(Args, Debug)]
pub struct DeferRunArgs {
    /// Specific file to route
    #[arg(short, long, visible_alias = "data")]
    pub file: Option<PathBuf>,

    /// Inline text snippet
    #[arg(short, long)]
    pub text: Option<String>,

    /// Path to questions schema JSON file
    #[arg(short, long)]
    pub schema: Option<PathBuf>,

    /// Model checkpoint (english, multilingual, typed-decisions, auto-best, modernbert-zeroshot, deberta-v3, eurobert, neobert, minilm-nli)
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,

    /// Keep an item when its risk (1 minus its least certain top probability) is at or below this value
    #[arg(short, long, visible_alias = "threshold", conflicts_with = "policy")]
    pub risk_threshold: Option<f64>,

    /// A policy file from `defer fit --export-policy`, instead of --risk-threshold
    #[arg(long)]
    pub policy: Option<PathBuf>,

    /// Probe or probe bundle from `lemmata probe fit` or `probe refresh`. Each probe replaces
    /// zero-shot scoring for its question
    #[arg(long, conflicts_with = "ensemble")]
    pub probe: Option<PathBuf>,

    /// System 2 cost per deferred item in USD
    #[arg(long, default_value_t = 0.005)]
    pub system2_cost: f64,

    /// Output presentation format
    #[arg(long, default_value = "table")]
    pub format: OutputFormat,

    /// Output decisions as JSON
    #[arg(long)]
    pub json: bool,

    /// Path to a fine-tuned PEFT adapter directory folded at load time
    #[arg(long, value_name = "DIR")]
    pub adapter: Option<PathBuf>,

    /// Score with an ensemble file from `lemmata ensemble --export-ensemble`, in place of -c and
    /// --adapter. Its members are served as they were trained
    #[arg(long, value_name = "FILE", conflicts_with_all = ["checkpoint", "adapter"])]
    pub ensemble: Option<PathBuf>,
}

#[derive(Args, Debug)]
pub struct AttestArgs {
    #[command(subcommand)]
    pub action: AttestCommands,
}

#[derive(Subcommand, Debug)]
pub enum AttestCommands {
    /// Verify receipt digests, HMAC-SHA256 signatures, and hash chain links in a receipts log
    Verify(AttestVerifyArgs),
}

#[derive(Args, Debug)]
pub struct AttestVerifyArgs {
    /// Path to decision receipts JSONL log
    #[arg(
        short,
        long,
        visible_alias = "receipts",
        default_value = "logs/receipts.jsonl"
    )]
    pub receipt_log: PathBuf,

    /// HMAC-SHA256 key that signed the receipts. Prefer the LEMMATA_ATTEST_KEY environment variable: a key on the command line stays in shell history
    #[arg(
        short,
        long,
        visible_alias = "attest-key",
        env = "LEMMATA_ATTEST_KEY",
        hide_env_values = true
    )]
    pub secret_key: String,

    /// Output verification report as JSON
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct SchemaOptimizeArgs {
    /// Path to schema JSON file to optimize
    #[arg(short, long)]
    pub schema: PathBuf,

    /// Model that will read the schema (english, multilingual, typed-decisions, `hf:<org>/<repo>`,
    /// or `<DIR>`). Its tokenizer counts the tokens, so it must be downloaded
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,

    /// Tokens for the instructions and all options of a question (default: all that the model
    /// reads, 192 for english and 256 for multilingual)
    #[arg(short, long)]
    pub budget: Option<usize>,

    /// Output path to save optimized schema JSON
    #[arg(short, long)]
    pub output: Option<PathBuf>,

    /// Show detailed clause diff
    #[arg(long)]
    pub diff: bool,
}

#[derive(Args, Debug)]
pub struct TaxonomyArgs {
    #[command(subcommand)]
    pub command: TaxonomyCommands,
}

#[derive(Subcommand, Debug)]
pub enum TaxonomyCommands {
    /// Classify inputs through a hierarchical coarse-to-fine decision tree
    Run(TaxonomyRunArgs),
    /// Print a taxonomy schema as a tree
    Show(TaxonomyShowArgs),
    /// Validate token budgets across all coarse and fine hierarchical nodes
    Validate(TaxonomyValidateArgs),
    /// Measure a labelled file: hierarchical F1, whole paths, and accuracy at each depth
    Eval(TaxonomyEvalArgs),
    /// Benchmark hierarchical coarse vs fine latency and throughput
    Bench(TaxonomyBenchArgs),
}

#[derive(Args, Debug)]
pub struct TaxonomyRunArgs {
    /// Path to the taxonomy schema JSON file
    #[arg(short, long)]
    pub schema: PathBuf,

    /// Specific file to ingest (JSON, JSONL, CSV, TXT)
    #[arg(short, long)]
    pub file: Option<PathBuf>,

    /// Directory to ingest data from (default: data)
    #[arg(long, default_value = "data")]
    pub data_dir: PathBuf,

    /// Classify inline text snippet directly from command line
    #[arg(short, long)]
    pub text: Option<String>,

    /// Escalate an item when the score of its best path is below this value. The score is the
    /// geometric mean of the probabilities on the path
    #[arg(long, default_value_t = 0.50)]
    pub path_threshold: f64,

    /// Score a path by the product of its probabilities, which falls with the depth of the path
    #[arg(long)]
    pub raw_path_product: bool,

    /// How many top options to follow at each level (1 is greedy top-down)
    #[arg(long, default_value_t = 2)]
    pub beam: usize,

    /// Output presentation format (table, json, csv, jsonl)
    #[arg(long, default_value = "table")]
    pub format: OutputFormat,

    /// Write output to specified file instead of stdout
    #[arg(short, long)]
    pub output: Option<PathBuf>,

    /// Reuse saved decisions for inputs seen before with the same model and settings (see `lemmata cache`)
    #[arg(long)]
    pub cache: bool,

    /// Filter output to only include decisions flagged for escalation
    #[arg(long)]
    pub escalate_only: bool,

    /// Model checkpoint (english, multilingual, typed-decisions, auto-best, modernbert-zeroshot, deberta-v3, eurobert, neobert, minilm-nli)
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,

    /// Path to a fine-tuned PEFT adapter directory folded at load time
    #[arg(long, value_name = "DIR")]
    pub adapter: Option<PathBuf>,
}

#[derive(Args, Debug)]
pub struct TaxonomyShowArgs {
    /// Path to the taxonomy schema JSON file
    #[arg(short, long)]
    pub schema: PathBuf,

    /// Model checkpoint (english, multilingual, typed-decisions, auto-best, modernbert-zeroshot, deberta-v3, eurobert, neobert, minilm-nli)
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,
}

#[derive(Args, Debug)]
pub struct TaxonomyValidateArgs {
    /// Path to the taxonomy schema JSON file
    #[arg(short, long)]
    pub schema: PathBuf,

    /// Model checkpoint (english, multilingual, typed-decisions, auto-best, modernbert-zeroshot, deberta-v3, eurobert, neobert, minilm-nli)
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,
}

#[derive(Args, Debug)]
pub struct TaxonomyEvalArgs {
    /// Path to the taxonomy schema JSON file
    #[arg(short, long)]
    pub schema: PathBuf,

    /// Labelled file. A label is a path (`cards/lost_or_stolen`), or one label per level
    /// (`{"coarse": "cards", "fine": "lost_or_stolen"}`)
    #[arg(short, long)]
    pub file: PathBuf,

    /// Escalate an item when the score of its best path is below this value. The score is the
    /// geometric mean of the probabilities on the path
    #[arg(long, default_value_t = 0.50)]
    pub path_threshold: f64,

    /// Score a path by the product of its probabilities, which falls with the depth of the path
    #[arg(long)]
    pub raw_path_product: bool,

    /// How many top options to follow at each level (1 is greedy top-down)
    #[arg(long, default_value_t = 2)]
    pub beam: usize,

    /// Print the evaluation as JSON instead of tables
    #[arg(long)]
    pub json: bool,

    /// Model checkpoint (english, multilingual, typed-decisions, auto-best, modernbert-zeroshot, deberta-v3, eurobert, neobert)
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,

    /// Path to a fine-tuned PEFT adapter directory folded at load time
    #[arg(long, value_name = "DIR")]
    pub adapter: Option<PathBuf>,

    /// Evaluate even when the data overlaps with the adapter's training data
    #[arg(long)]
    pub allow_leakage: bool,
}

#[derive(Args, Debug)]
pub struct TaxonomyBenchArgs {
    /// Path to the taxonomy schema JSON file
    #[arg(short, long)]
    pub schema: PathBuf,

    /// Specific file to ingest
    #[arg(short, long)]
    pub file: Option<PathBuf>,

    /// Directory to ingest data from (default: data)
    #[arg(long, default_value = "data")]
    pub data_dir: PathBuf,

    /// Number of benchmark iterations
    #[arg(short, long, default_value_t = 20)]
    pub iterations: usize,

    /// Escalate an item when the score of its best path is below this value. The score is the
    /// geometric mean of the probabilities on the path
    #[arg(long, default_value_t = 0.50)]
    pub path_threshold: f64,

    /// Score a path by the product of its probabilities, which falls with the depth of the path
    #[arg(long)]
    pub raw_path_product: bool,

    /// How many top options to follow at each level (1 is greedy top-down)
    #[arg(long, default_value_t = 2)]
    pub beam: usize,

    /// Output results as JSON
    #[arg(long)]
    pub json: bool,

    /// Model checkpoint (english, multilingual, typed-decisions, auto-best, modernbert-zeroshot, deberta-v3, eurobert, neobert, minilm-nli)
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,

    /// Path to a fine-tuned PEFT adapter directory folded at load time
    #[arg(long, value_name = "DIR")]
    pub adapter: Option<PathBuf>,
}

#[derive(Args, Debug)]
pub struct CalibrateArgs {
    /// Path to labeled validation dataset (JSON, JSONL, CSV with ground truth)
    #[arg(short = 'v', long, alias = "file")]
    pub val_data: Option<PathBuf>,

    /// Directory to ingest validation data from (default: data)
    #[arg(long, default_value = "data")]
    pub data_dir: PathBuf,

    /// Path to question schema JSON file
    #[arg(short, long)]
    pub schema: Option<PathBuf>,

    /// Loss function to minimize during calibration: nll, brier, or ece (default: nll)
    #[arg(long, default_value = "nll")]
    pub loss: String,

    /// Number of confidence bins for Expected Calibration Error (ECE) calculation
    #[arg(long, default_value_t = 10)]
    pub bins: usize,

    /// Minimum labeled samples per bucket before lemmata fits its temperature
    #[arg(long, default_value_t = crate::engine::calibrate::DEFAULT_MIN_BUCKET_SAMPLES)]
    pub min_bucket_samples: usize,

    /// Also fit a bias per choice label on the labelled data and export it as cost weights.
    /// It removes a model's preference for some labels. Fit on data you will not test on
    #[arg(long)]
    pub fit_label_bias: bool,

    /// Model checkpoint (english, multilingual, typed-decisions, auto-best, modernbert-zeroshot, deberta-v3, eurobert, neobert, minilm-nli)
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,

    /// Export calibrated configuration to specified JSON file (e.g. config/laya_calibrated.json)
    #[arg(short = 'e', long, alias = "output", visible_alias = "export")]
    pub export_config: Option<PathBuf>,

    /// Persist the calibrated profile for auto-loading: in the model's directory, or in ~/.config/lemmata/calibrations when that one is read-only
    #[arg(long)]
    pub persist_to_model: bool,

    /// Asymmetric class cost weights (e.g. "billing=5.0,security=10.0" or path to JSON file)
    #[arg(long, visible_alias = "cost-matrix")]
    pub cost_weights: Option<String>,

    /// Fit on items that the model was trained on. Only for debugging: the temperatures are too low
    /// for new items
    #[arg(long)]
    pub allow_leakage: bool,

    /// Output report format (table, json, pretty)
    #[arg(long, default_value = "table")]
    pub format: OutputFormat,

    /// Output calibration report as JSON
    #[arg(long)]
    pub json: bool,

    /// Path to a fine-tuned PEFT adapter directory folded at load time
    #[arg(long, value_name = "DIR")]
    pub adapter: Option<PathBuf>,

    /// Long text: auto (the strategy a fine-tuned model was trained with, else truncate-prefix),
    /// truncate-prefix, head-tail, or sliding-window
    #[arg(long, default_value = "auto")]
    pub chunk_strategy: String,
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputFormat {
    Table,
    Json,
    Pretty,
    Compact,
    Csv,
    Jsonl,
}

/// Output formats for `lemmata eval`.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReportFormat {
    Table,
    /// Every number and curve
    Json,
    /// One line with the main metrics, for a log
    Compact,
    /// One line per metric
    Csv,
    /// Markdown, for a PR description or a model card
    Md,
}

#[derive(Args, Debug)]
pub struct GuideArgs {
    /// Optional workflow recipe slug (`quickstart`, `data`, `arena`, `calibration`, `scaling`,
    /// `finetune`, `aws`, `climb`, `serve`, `production`)
    #[arg(value_name = "RECIPE")]
    pub topic: Option<String>,

    /// Output workflow recipes as structured JSON
    #[arg(long)]
    pub json: bool,

    /// Write the sample data and schemas that the recipes use into DIR/data and DIR/schema. Existing files stay
    #[arg(long, value_name = "DIR")]
    pub samples: Option<PathBuf>,
}

#[derive(Args, Debug)]
pub struct ProbeArgs {
    #[command(subcommand)]
    pub action: ProbeCommands,
}

#[derive(Subcommand, Debug)]
pub enum ProbeCommands {
    /// Fit a probe for each choice, noul, and score question on labelled items, saved as one bundle
    Fit(ProbeFitArgs),

    /// Refit the bundle on gold and teacher rows, and promote it only if val does not get worse
    Refresh(ProbeRefreshArgs),
}

#[derive(Args, Debug)]
pub struct ProbeFitArgs {
    /// Labelled training data (JSON, JSONL, or CSV with ground truth). Do not test on it
    #[arg(short, long)]
    pub data: PathBuf,

    /// Question schema
    #[arg(short, long)]
    pub schema: PathBuf,

    /// Question to probe; repeat for several (default: every question a probe can learn)
    #[arg(short, long)]
    pub question: Vec<String>,

    /// Weight of a teacher-labelled row, times its teacher confidence (gold rows weigh 1)
    #[arg(long, default_value_t = 0.7)]
    pub teacher_weight: f64,

    /// Embeddings file kept between fits, so a refit embeds only new items
    #[arg(long, value_name = "PATH")]
    pub embedding_cache: Option<PathBuf>,

    /// Checkpoint whose embeddings the probe reads
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,

    /// Long text: auto (the strategy a fine-tuned model was trained with, else truncate-prefix),
    /// truncate-prefix, head-tail, or sliding-window
    #[arg(long, default_value = "auto")]
    pub chunk_strategy: String,

    /// File to write the probe bundle to
    #[arg(short, long)]
    pub output: PathBuf,

    /// Path to a fine-tuned PEFT adapter directory folded at load time
    #[arg(long, value_name = "DIR")]
    pub adapter: Option<PathBuf>,

    #[command(flatten)]
    pub ledger: LedgerArgs,
}

#[derive(Args, Debug)]
pub struct ProbeRefreshArgs {
    /// Folder with train.jsonl, cal.jsonl, and val.jsonl (from `lemmata dataset split`). Cal and
    /// val must hold human labels only
    #[arg(long, value_name = "DIR")]
    pub split_dir: PathBuf,

    /// Question schema
    #[arg(short, long)]
    pub schema: PathBuf,

    /// Teacher-labelled rows to train on beside train.jsonl; repeat for several files
    #[arg(long, value_name = "FILE")]
    pub teacher_data: Vec<PathBuf>,

    /// Weight of a teacher-labelled row, times its teacher confidence (gold rows weigh 1)
    #[arg(long, default_value_t = 0.7)]
    pub teacher_weight: f64,

    /// Embeddings file kept between refreshes, so each embeds only new items
    #[arg(long, value_name = "PATH")]
    pub embedding_cache: Option<PathBuf>,

    /// Question to refit; repeat for several (default: every question a probe can learn)
    #[arg(short, long)]
    pub question: Vec<String>,

    /// Checkpoint whose embeddings the probes read
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,

    /// Path to a fine-tuned PEFT adapter directory folded at load time
    #[arg(long, value_name = "DIR")]
    pub adapter: Option<PathBuf>,

    /// Long text: auto (the strategy a fine-tuned model was trained with, else truncate-prefix),
    /// truncate-prefix, head-tail, or sliding-window
    #[arg(long, default_value = "auto")]
    pub chunk_strategy: String,

    /// Also fit a deferral policy on cal for this accuracy on the kept items (as `defer fit`)
    #[arg(long)]
    pub target_accuracy: Option<f64>,

    /// Probability that the kept items reach --target-accuracy
    #[arg(long, default_value_t = 0.95)]
    pub confidence: f64,

    /// Largest drop in val accuracy that still promotes the refit bundle
    #[arg(long, default_value_t = 0.0)]
    pub max_val_acc_drop: f64,

    /// Largest rise in val NLL that still promotes the refit bundle
    #[arg(long, default_value_t = 0.0)]
    pub max_val_nll_rise: f64,

    /// Folder for probe_bundle.json, defer_policy.json, and refresh_report.json. The bundle
    /// already there is the one to beat
    #[arg(long, value_name = "DIR")]
    pub out: PathBuf,

    /// Output the report as JSON
    #[arg(long)]
    pub json: bool,

    #[command(flatten)]
    pub ledger: LedgerArgs,
}

#[derive(Args, Debug)]
pub struct OodArgs {
    #[command(subcommand)]
    pub action: OodCommands,
}

#[derive(Subcommand, Debug)]
pub enum OodCommands {
    /// Fit an OOD profile on in-distribution items
    Fit(OodFitArgs),

    /// Score items against a profile from `ood fit`
    Score(OodScoreArgs),
}

#[derive(Args, Debug)]
pub struct OodFitArgs {
    /// In-distribution items (JSON, JSONL, or CSV), labelled or not
    #[arg(short, long, visible_alias = "data")]
    pub file: PathBuf,

    /// Question schema
    #[arg(short, long)]
    pub schema: PathBuf,

    /// Question whose logits give the energy and whose labels name the classes (default: the
    /// schema's only question)
    #[arg(short, long)]
    pub question: Option<String>,

    /// Share of new in-distribution items that may be flagged. A rate takes at least 1/rate - 1
    /// items: 19 for 0.05, 99 for 0.01. Items with the same `leakage_group_id` count once
    #[arg(long, default_value_t = 0.05)]
    pub fpr: f64,

    /// Checkpoint whose logits and embeddings the profile reads
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,

    /// Path to a fine-tuned PEFT adapter directory folded at load time
    #[arg(long, value_name = "DIR")]
    pub adapter: Option<PathBuf>,

    /// File to write the profile to
    #[arg(short, long)]
    pub output: PathBuf,

    /// Fit on items that the model was trained on. Only for debugging: the profile flags too many
    /// new items
    #[arg(long)]
    pub allow_leakage: bool,
}

#[derive(Args, Debug)]
pub struct OodScoreArgs {
    /// Profile from `lemmata ood fit`
    #[arg(long)]
    pub profile: PathBuf,

    /// Items to score (JSON, JSONL, or CSV)
    #[arg(short, long, visible_alias = "data")]
    pub file: PathBuf,

    /// Checkpoint the profile was fitted with
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,

    /// Path to a fine-tuned PEFT adapter directory folded at load time
    #[arg(long, value_name = "DIR")]
    pub adapter: Option<PathBuf>,

    /// Also write one evaluation per line to this JSONL file
    #[arg(short, long)]
    pub output: Option<PathBuf>,

    /// table or json
    #[arg(long, default_value = "table", value_parser = ["table", "json"])]
    pub format: String,
}

// ============================================================================
// Dataset Lifecycle Commands (`lemmata dataset` / `lemmata data`)
// ============================================================================

#[derive(Args, Debug)]
pub struct DatasetArgs {
    #[command(subcommand)]
    pub action: DatasetCommands,
}

#[derive(Subcommand, Debug)]
pub enum DatasetCommands {
    /// Import and canonicalize CSV, TSV, JSON/JSONL, Parquet, directory, or Hugging Face Hub datasets
    Import(Box<DatasetImportArgs>),

    /// Partition canonical JSONL into deterministic, leakage-safe train/val/cal/test splits
    Split(DatasetSplitArgs),

    /// Run 5-stage preflight verification (schema bijection, MinHash leakage, sample floors, tokenizer budgets)
    Verify(DatasetVerifyArgs),

    /// Find and repair flaws: encodings, label typos, scores from 1, conflicts, label errors, drift
    Doctor(Box<DatasetDoctorArgs>),
}

#[derive(Args, Debug)]
pub struct DatasetImportArgs {
    /// Input file path (.jsonl, .json, .csv, .tsv, .parquet)
    #[arg(short, long, conflicts_with_all = ["dir", "hf"])]
    pub file: Option<PathBuf>,

    /// Input directory containing dataset files
    #[arg(long, conflicts_with_all = ["file", "hf"])]
    pub dir: Option<PathBuf>,

    /// Hugging Face Hub dataset repository ID (e.g. `PolyAI/banking77`)
    #[arg(long, value_name = "REPO_ID", conflicts_with_all = ["file", "dir"])]
    pub hf: Option<String>,

    /// Hugging Face dataset subset/configuration name
    #[arg(long)]
    pub subset: Option<String>,

    /// Hugging Face dataset split name (e.g. `train`, `test`)
    #[arg(long)]
    pub split: Option<String>,

    /// Hugging Face Git revision or commit SHA
    #[arg(long)]
    pub revision: Option<String>,

    /// Cache directory for downloaded Hugging Face Parquet shards
    #[arg(long)]
    pub cache_dir: Option<PathBuf>,

    /// Print the Hugging Face download command without fetching remote files
    #[arg(long)]
    pub dry_run: bool,

    /// Output canonical `.jsonl` file path
    #[arg(short, long)]
    pub output: Option<PathBuf>,

    /// Optional question schema JSON file for label domain & integer ClassLabel validation
    #[arg(short, long)]
    pub schema: Option<PathBuf>,

    /// Explicit record ID column name
    #[arg(long)]
    pub id_col: Option<String>,

    /// Explicit model-visible text column name
    #[arg(long)]
    pub text_col: Option<String>,

    /// Comma-separated structured state column names, in the order that the model reads them
    #[arg(long)]
    pub state_cols: Option<String>,

    /// Comma-separated non-model metadata column names (excluded from encoder input text)
    #[arg(long)]
    pub meta_cols: Option<String>,

    /// Repeatable `<question_id>=<source_column>` ground-truth column mapping
    #[arg(long, value_name = "QID=COL")]
    pub label_map: Vec<String>,

    /// Repeatable `<question_id>:<raw>=<canonical>` label value remapping
    #[arg(long, value_name = "QID:RAW=CANON")]
    pub value_map: Vec<String>,

    /// Map integer ClassLabel indices (`0..K-1`) to schema choice keys in schema order
    #[arg(long)]
    pub int_labels_from_schema: bool,

    /// Additive offset applied to numeric `score` targets (e.g. `-1` for `1..5 -> 0..4`)
    #[arg(long, default_value_t = 0, allow_negative_numbers = true)]
    pub score_offset: i64,

    /// Delimiter character splitting string multi-label targets into arrays (e.g. `;` or `|`)
    #[arg(long)]
    pub multi_label_sep: Option<char>,

    /// Write every text in Unicode NFC, so an accent is one character and not two
    #[arg(long)]
    pub normalize_nfc: bool,

    /// Write every text in Unicode NFKC: as `--normalize-nfc`, and full-width letters, ligatures,
    /// and other special forms as plain letters. It also turns `x²` into `x2`
    #[arg(long)]
    pub normalize_nfkc: bool,

    /// Take out zero-width and control characters, as `dataset doctor --fix` does
    #[arg(long)]
    pub strip_invisible: bool,

    /// Turn HTML into text: tags, comments, styles, and scripts go, and `&amp;` becomes `&`. Blocks
    /// and `<br>` end a line
    #[arg(long)]
    pub strip_html: bool,

    /// Strip quoted email reply headers, `>` quote lines, and legal disclaimers
    #[arg(long)]
    pub clean_email: bool,

    /// Drop records whose model-visible state is blank
    #[arg(long)]
    pub drop_empty: bool,

    /// Fail immediately on malformed rows, duplicate IDs, or out-of-domain schema labels
    #[arg(long)]
    pub strict: bool,

    /// Comma-separated file extensions when importing from `--dir`
    #[arg(long)]
    pub extensions: Option<String>,

    /// Do not recursively traverse subdirectories when importing from `--dir`
    #[arg(long)]
    pub no_recursive: bool,

    /// Emit import summary report as JSON
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct DatasetSplitArgs {
    /// Input dataset file (.jsonl, .json, .csv, .tsv, .parquet)
    #[arg(short, long, visible_alias = "data", visible_alias = "input")]
    pub file: PathBuf,

    /// Question schema JSON file used for multi-label iterative stratification
    #[arg(short, long)]
    pub schema: PathBuf,

    /// Output split directory where `{train,val,cal,test}.jsonl` and `dataset_manifest.json` are written
    #[arg(
        short,
        long,
        visible_alias = "output",
        visible_alias = "out",
        default_value = "splits"
    )]
    pub out_dir: PathBuf,

    /// Comma-separated split ratios `train,val,cal,test` (or 3-way `train,val,test`)
    #[arg(long, default_value = "0.70,0.10,0.10,0.10")]
    pub ratios: String,

    /// Omit the `cal.jsonl` split (`0.80,0.10,0.0,0.10` when `--ratios` is at default)
    #[arg(long)]
    pub no_cal: bool,

    /// Fail at a row or label that cannot be read, and at a split without rows, instead of warning
    #[arg(long)]
    pub strict: bool,

    /// Deterministic PRNG seed for Xoshiro256** and MinHash LSH permutations
    #[arg(long, default_value_t = 42)]
    pub seed: u64,

    /// Metadata or state column locking records (e.g. `customer_id`, `thread_id`) into the same split
    #[arg(long)]
    pub group_col: Option<String>,

    /// Split by the time in this metadata or state column, and not by the labels: train gets the
    /// earliest rows, then come val and cal, and test gets the latest.
    ///
    /// A time is RFC 3339, `YYYY-MM-DD`, or Unix seconds or milliseconds, and in UTC if it has no
    /// offset. Near duplicates and rows of one `--group-col` value stay together, in the split of the
    /// latest one, and a warning counts the groups that cross a cut. A row without a readable time is
    /// an error, because it could be from after the cut. So is a mix of times with and without an
    /// offset
    #[arg(long, value_name = "COLUMN")]
    pub time_col: Option<String>,

    /// MinHash 5-gram Jaccard similarity threshold in `(0.0, 1.0]` for near-duplicate grouping
    #[arg(long, default_value_t = 0.85)]
    pub dedup_sim: f64,

    /// Exact duplicate handling before splitting: `group` or `drop-exact`
    #[arg(long, default_value = "group")]
    pub dedup_action: String,

    /// Emit `dataset_manifest.json` summary as JSON to stdout
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct DatasetVerifyArgs {
    /// Split directory containing `{train,val,cal,test}.jsonl` and optional `dataset_manifest.json`
    #[arg(long, visible_alias = "dir", conflicts_with = "file")]
    pub split_dir: Option<PathBuf>,

    /// Single dataset file to verify prior to splitting
    #[arg(short, long, visible_alias = "data", conflicts_with = "split_dir")]
    pub file: Option<PathBuf>,

    /// Question schema JSON file
    #[arg(short, long)]
    pub schema: PathBuf,

    /// Target checkpoint for context-window and head-budget preflight checks
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,

    /// Long text: auto (the strategy a fine-tuned model was trained with, else truncate-prefix),
    /// truncate-prefix, head-tail, or sliding-window
    #[arg(long, default_value = "auto")]
    pub chunk_strategy: String,

    /// Validate ground-truth targets under multi-label semantics
    #[arg(long)]
    pub multi_label: bool,

    /// Target conformal error rate `alpha` for calibration sample-size checks
    #[arg(long, default_value_t = 0.05)]
    pub alpha: f64,

    /// Target deferral accuracy for calibration sample-size checks
    #[arg(long, default_value_t = 0.95)]
    pub target_accuracy: f64,

    /// Deferral certification confidence level
    #[arg(long, default_value_t = 0.95)]
    pub confidence: f64,

    /// Cross-split MinHash Jaccard similarity threshold
    #[arg(long, default_value_t = 0.85)]
    pub dedup_sim: f64,

    /// Allow unlabeled or partially labeled items without failing Stage 1
    #[arg(long)]
    pub allow_partial_gt: bool,

    /// Require local Hugging Face `tokenizer.json` instead of heuristic token estimation
    #[arg(long)]
    pub require_tokenizer: bool,

    /// Treat preflight warnings as hard failures
    #[arg(long)]
    pub strict: bool,

    /// Emit preflight verification report as JSON
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct DatasetDoctorArgs {
    /// Data set to check (.jsonl, .json, .csv, .tsv, .parquet). It is never changed
    #[arg(short, long, visible_alias = "data")]
    pub file: PathBuf,

    /// Question schema JSON file
    #[arg(short, long)]
    pub schema: PathBuf,

    /// Record ID column of a raw file
    #[arg(long)]
    pub id_col: Option<String>,

    /// Text column of a raw file
    #[arg(long)]
    pub text_col: Option<String>,

    /// Comma-separated structured state columns of a raw file
    #[arg(long)]
    pub state_cols: Option<String>,

    /// Comma-separated columns that the model must not read
    #[arg(long)]
    pub meta_cols: Option<String>,

    /// Repeatable `<question_id>=<source_column>` label column mapping
    #[arg(long, value_name = "QID=COL")]
    pub label_map: Vec<String>,

    /// Write a repaired copy to `--out`. Each change is in `doctor_report.json`
    #[arg(long)]
    pub fix: bool,

    /// The repaired `.jsonl` file
    #[arg(short, long, visible_alias = "output")]
    pub out: Option<PathBuf>,

    /// Folder of `doctor_report.json`, `conflicts.jsonl`, and `suspected_mislabels.jsonl`
    /// (default: the folder of `--out`, else the current one)
    #[arg(long)]
    pub report_dir: Option<PathBuf>,

    /// Check a test split without a change. `--fix` never works on one. The doctor knows a test
    /// split by its name or by the `dataset_manifest.json` beside it. It does not recognize a
    /// renamed copy with a line added or removed
    #[arg(long)]
    pub allow_test_read_only: bool,

    /// Rows with the same text and different labels (default: move them to `conflicts.jsonl`)
    #[arg(long, value_enum)]
    pub resolve_conflicts: Option<crate::engine::doctor::ConflictPolicy>,

    /// Column with the time of each row, for `--resolve-conflicts newest`: RFC 3339, `YYYY-MM-DD`, or
    /// Unix seconds or milliseconds. Rows whose times cannot be compared go to `conflicts.jsonl`
    #[arg(long)]
    pub time_col: Option<String>,

    /// Move the columns that give a label away from the text to the metadata
    #[arg(long)]
    pub drop_leaky_cols: bool,

    /// Ask in the terminal about each conflict and each suspected label error
    #[arg(long)]
    pub interactive: bool,

    /// Model for the truncation audit, the label errors, and the embedding drift
    #[arg(short, long, short_alias = 'm', visible_alias = "model")]
    pub checkpoint: Option<String>,

    /// Long text: auto, truncate-prefix, head-tail, or sliding-window
    #[arg(long, default_value = "auto")]
    pub chunk_strategy: String,

    /// Find wrong labels with cross-validated probes on the model's embeddings
    #[arg(long)]
    pub find_label_errors: bool,

    /// Cross-validation folds of `--find-label-errors`
    #[arg(long, default_value_t = 5)]
    pub folds: usize,

    /// Column whose rows stay in one fold, such as `customer_id`
    #[arg(long)]
    pub group_col: Option<String>,

    /// MinHash similarity from which two texts are near duplicates
    #[arg(long, default_value_t = 0.85)]
    pub dedup_sim: f64,

    /// Seed for the clusters and the permutation tests
    #[arg(long, default_value_t = 42)]
    pub seed: u64,

    /// Drop the suspect labels of a train split whose quality score (0 to 1) is below this. A row
    /// without another label goes too
    #[arg(long, value_name = "SCORE")]
    pub drop_label_errors: Option<f64>,

    /// Embedding cache file (default: in lemmata's cache folder)
    #[arg(long)]
    pub embedding_cache: Option<PathBuf>,

    /// Another data set, to report its drift from `--file`
    #[arg(long, value_name = "FILE")]
    pub compare_to: Option<PathBuf>,

    /// Write the report as one standalone offline HTML page
    #[arg(long, value_name = "FILE")]
    pub html_out: Option<PathBuf>,

    /// Include user row text (before/after text repair diffs and suspicious labels) in
    /// `--html-out` (omitted by default so the page is safe to share)
    #[arg(long, requires = "html_out")]
    pub html_examples: bool,

    /// Print the report as JSON
    #[arg(long)]
    pub json: bool,
}

// ============================================================================
// GPU Host Commands (`lemmata gpu`)
// ============================================================================

#[derive(Args, Debug)]
pub struct GpuArgs {
    #[command(subcommand)]
    pub action: GpuCommands,
}

#[derive(Subcommand, Debug)]
pub enum GpuCommands {
    /// Report the GPUs, the driver, lemmata's CUDA support, uv, the Hugging Face CLI, disks, and the EC2 instance
    Doctor {
        /// Print the report as JSON
        #[arg(long)]
        json: bool,
    },
    /// Install uv, put the caches on instance storage, and check that lemmata and PyTorch use the GPU
    Setup {
        /// Instance storage for the caches (default: the first of /opt/dlami/nvme, /mnt/nvme, /scratch, and /mnt mounted apart from /)
        #[arg(long)]
        nvme_dir: Option<PathBuf>,
        /// Skip installing train.py's Python packages and the PyTorch GPU check
        #[arg(long)]
        no_warm_uv: bool,
        /// Print the steps without running them
        #[arg(long)]
        dry_run: bool,
    },
}

// ============================================================================
// External-GPU Fine-Tuning Commands (`lemmata finetune` / `lemmata ft`)
// ============================================================================

#[derive(Args, Debug)]
pub struct FinetuneArgs {
    #[command(subcommand)]
    pub action: FinetuneCommands,
}

#[derive(Subcommand, Debug)]
pub enum FinetuneCommands {
    /// Validate splits & schema locally and generate a self-bootstrapping PEP 723 `uv run` GPU bundle
    #[command(visible_alias = "bundle")]
    Prepare(Box<FinetunePrepareArgs>),

    /// Prepare a bundle, train it with `uv run train.py` on this host's GPU, and verify the result
    #[command(
        after_help = "Examples:\n  lemmata finetune run --split-dir splits --schema schema/questions.json -c typed-decisions --out runs/ft_v1\n  lemmata finetune run --split-dir splits --schema schema/questions.json -c english --out runs/ft_v1 --resume"
    )]
    Run(Box<FinetuneRunArgs>),

    /// Run 5-layer local integrity & zero-leakage verification on a pulled fine-tuning artifact
    Verify(FinetuneVerifyArgs),

    /// Merge a PEFT LoRA/DoRA adapter into a standalone local Safetensors checkpoint in Rust
    Merge(FinetuneMergeArgs),

    /// Push a lightweight fine-tuning bundle (`bundle/`) to an SSH host or S3 URI
    Push(FinetuneSyncArgs),

    /// Pull adapter weights, calibration, and manifests back from an SSH host or S3 URI
    Pull(FinetuneSyncArgs),
}

#[derive(Args, Debug)]
pub struct FinetuneRunArgs {
    #[command(flatten)]
    pub prepare: FinetunePrepareArgs,

    /// Resume from the last checkpoint in `<out>/checkpoints`
    #[arg(long)]
    pub resume: bool,

    /// Train 3 steps on a tiny slice to check the pipeline
    #[arg(long)]
    pub smoke_test: bool,

    /// Train on the CPU even when a GPU is present: the same as `--device cpu`
    #[arg(long)]
    pub cpu: bool,

    /// Also write the merged full weights (`model.safetensors`)
    #[arg(long)]
    pub merge_full: bool,

    /// Validate every N steps (default: ~20 evenly spaced validations across planned steps)
    #[arg(long)]
    pub eval_steps: Option<usize>,

    /// Fixed seeded validation sample size for mid-run validations (default: 2048; 0 = all of val;
    /// the final evaluation of the best checkpoint always runs on all of val)
    #[arg(long, value_name = "N")]
    pub val_sample_rows: Option<usize>,

    /// Stop after this many validations without improvement (default: train.py's, 3). New heads
    /// (`--direct-head`) count them from a third of the steps on
    #[arg(long)]
    pub patience: Option<usize>,

    /// Shell command train.py runs after saving each resumable checkpoint (default: none). Training
    /// waits for it
    #[arg(long)]
    pub on_checkpoint_cmd: Option<String>,

    /// How to show the progress of the training on stderr
    #[arg(long, value_enum, default_value_t)]
    pub progress: crate::ui::progress::ProgressMode,

    /// After verification, evaluate the fine-tuned model on `val.jsonl`
    #[arg(long)]
    pub auto_eval: bool,

    /// Write a standalone offline HTML training report to this file
    #[arg(long, value_name = "FILE")]
    pub html_out: Option<PathBuf>,

    /// Copy checkpoints and artifacts to this S3 prefix with the AWS CLI (`s3://bucket/run`)
    #[arg(long)]
    pub s3_backup: Option<String>,

    #[command(flatten)]
    pub remote: FinetuneRemoteArgs,

    #[command(flatten)]
    pub ledger: LedgerArgs,
}

#[derive(Args, Debug)]
pub struct FinetunePrepareArgs {
    /// Split directory containing `train.jsonl`, `val.jsonl`, optional `cal.jsonl`, and locked `test.jsonl`
    #[arg(long, visible_alias = "splits")]
    pub split_dir: Option<PathBuf>,

    /// Explicit training split JSONL/CSV file (when not using `--split-dir`)
    #[arg(long)]
    pub train: Option<PathBuf>,

    /// Explicit validation split JSONL/CSV file (when not using `--split-dir`)
    #[arg(long)]
    pub val: Option<PathBuf>,

    /// Optional post-training temperature calibration split file
    #[arg(long)]
    pub cal: Option<PathBuf>,

    /// Locked evaluation test split file to guard against overlap (NEVER copied into `bundle/`)
    #[arg(long)]
    pub forbid_test: Option<PathBuf>,

    /// Question schema JSON file
    #[arg(short, long)]
    pub schema: PathBuf,

    /// Base checkpoint to fine-tune (`english`, `multilingual`, `typed-decisions`, `modernbert-zeroshot`, `modernbert-nli`, `deberta-v3`, `eurobert`, `neobert`, `minilm-nli`), or a downloaded `hf:<org>/<repo>`
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,

    /// Train one linear head per question on the encoder's pooled output instead of the base's
    /// own head (NLI or MLM). Any non-Laya backbone; automatic for a base encoder without a task head.
    /// Rank, span, and extract questions need it
    #[arg(long)]
    pub direct_head: bool,

    /// Laya only: tokens for the question-and-options head input (default: the checkpoint's head budget)
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=8192))]
    pub head_max_len: Option<u32>,

    /// How a training text longer than `--max-len` is cut: truncate-prefix, head-tail, or
    /// sliding-window (direct heads read up to `--max-windows` windows)
    #[arg(long, default_value = "truncate-prefix")]
    pub chunk_strategy: crate::model::ChunkStrategy,

    /// Windows per text with `--chunk-strategy sliding-window`
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u32).range(1..=64))]
    pub max_windows: u32,

    /// Per-option loss weights: `auto` (inverse frequency in train.jsonl), `none`, or a JSON file
    /// or inline JSON object `{"question_id": {"option": weight}}`
    #[arg(long, default_value = "none")]
    pub class_weights: String,

    /// Focal-loss gamma (0 = plain cross-entropy)
    #[arg(long, default_value_t = 0.0)]
    pub focal_gamma: f64,

    /// Gradient checkpointing: `auto` (on for long `--max-len`), `on`, or `off`
    #[arg(long, default_value = "auto", value_parser = ["auto", "on", "off"])]
    pub grad_checkpointing: String,

    /// On rows with teacher probabilities, the weight of the task loss against the teacher's
    /// soft targets (0 to 1; the rest is `T^2 * KL(teacher || student)` at `--distill-temp`)
    #[arg(long, default_value_t = 0.5)]
    pub distill_alpha: f64,

    /// Distillation temperature `T` (> 0)
    #[arg(long, default_value_t = 2.0)]
    pub distill_temp: f64,

    /// Loss weight of a teacher-labelled row, times its `teacher_confidence` (0 to 1; gold rows weigh 1)
    #[arg(long, default_value_t = 0.7)]
    pub teacher_weight: f64,

    /// With a taxonomy as the schema: the loss weight of a label at each depth, the first question
    /// first (`2,1`; the last number holds for every deeper label). Without it, the labels of a row
    /// share a weight of 1, so that a deep path does not count more than a shallow one
    #[arg(long, value_name = "W,...", value_delimiter = ',')]
    pub taxonomy_depth_weights: Vec<f64>,

    /// Fine-tuning adaptation strategy: `lora` (rsLoRA), `dora`, or `full`
    #[arg(long, default_value = "lora")]
    pub method: String,

    /// LoRA / DoRA rank `r`
    #[arg(short = 'r', long, default_value_t = 16)]
    pub rank: usize,

    /// LoRA / DoRA scaling numerator `lora_alpha`
    #[arg(long, default_value_t = 32.0)]
    pub alpha: f64,

    /// Disable rank-stabilized scaling (`alpha / sqrt(r)`) and use classic `alpha / r`
    #[arg(long)]
    pub no_rslora: bool,

    /// LoRA dropout probability
    #[arg(long, default_value_t = 0.05)]
    pub lora_dropout: f64,

    /// Fully unfreeze Laya's `head.layers.*` (`in_proj_weight`) via `modules_to_save` alongside `type_emb` + `scorer`
    #[arg(long)]
    pub unfreeze_laya_head: bool,

    /// Number of training epochs (default: automatic by training row count; pass --epochs to override)
    #[arg(long)]
    pub epochs: Option<usize>,

    /// Explicit encoder learning rate override (defaults to family-tuned 2026 recipe)
    #[arg(long)]
    pub lr: Option<f64>,

    /// Learning rate of the decision heads (default: 1e-4, and 1e-3 for the new heads of
    /// `--direct-head`, times what `--lr` multiplies the encoder's default by)
    #[arg(long)]
    pub lr_head: Option<f64>,

    /// Per-device micro-batch size (positive integer, or `auto` to auto-fit to GPU; default: `auto`)
    #[arg(long, value_name = "N|auto")]
    pub batch_size: Option<String>,

    /// Gradient accumulation steps (default: automatic with `--batch-size auto`, else `2`)
    #[arg(long)]
    pub grad_accum: Option<usize>,

    /// Cap training rows by count (`50000`) or percentage (`10%`); deterministic seeded sample;
    /// val, cal, and test splits never shrink
    #[arg(long, value_name = "N|P%")]
    pub max_train_rows: Option<String>,

    /// Stop training after at most this many optimizer steps (part of run identity for --resume)
    #[arg(long, value_name = "N")]
    pub max_steps: Option<usize>,

    /// Mild cross-entropy label smoothing (`0.0` to disable; Keep small to avoid post-hoc ECE inflation).
    /// It changes the loss of choice, score, and noul questions only
    #[arg(long, default_value_t = 0.02)]
    pub label_smoothing: f64,

    /// NEFTune uniform embedding noise `alpha` (`0.0` to disable)
    #[arg(long, default_value_t = 5.0)]
    pub neftune_alpha: f64,

    /// Optional R-Drop symmetric KL regularization weight (`0.0` disabled; e.g. `0.5` for `<2k` rows)
    #[arg(long, default_value_t = 0.0)]
    pub rdrop_alpha: f64,

    /// Train `choice` questions with independent `BCEWithLogitsLoss` for multi-label classification
    #[arg(long)]
    pub multi_label: bool,

    /// PyTorch wheel index target written into PEP 723 metadata (`cu126`, `cu129`, or `cpu`; `cu128` selects `cu129`).
    /// Default: `cu126`; `finetune run` picks it from the GPU it finds
    #[arg(long)]
    pub cuda: Option<String>,

    /// Random seed for reproducible training
    #[arg(long, default_value_t = 42)]
    pub seed: u64,

    /// Also emit a single-file `<out>/bundle.tar.gz` archive
    #[arg(long)]
    pub tar: bool,

    /// Train with this shell command in place of `train.py`, Axolotl, or NVIDIA NeMo AutoModel. It
    /// reads `$LEMMATA_BUNDLE_DIR` and `$LEMMATA_BASE_DIR`, and saves a PEFT adapter or a
    /// `model.safetensors` in `$LEMMATA_OUTPUT_DIR`
    #[arg(long, value_name = "COMMAND")]
    pub trainer_cmd: Option<String>,

    /// Train a T-Decision-1 base on 4-bit weights (QLoRA), which needs less GPU memory
    #[arg(long)]
    pub qlora: bool,

    /// Let `--trainer-cmd` run the Python code in the base's own repository
    #[arg(long, requires = "trainer_cmd")]
    pub trust_remote_code: bool,

    /// Output run directory where `bundle/` is created
    #[arg(
        short,
        long,
        visible_alias = "out-dir",
        visible_alias = "output",
        default_value = "runs/ft_latest"
    )]
    pub out: PathBuf,

    #[command(flatten)]
    pub trainer: TrainerArgs,

    /// Emit bundle summary as JSON
    #[arg(long)]
    pub json: bool,
}

/// Flags of train.py that change how a run is saved and watched, and not the model. `finetune
/// prepare` writes them into the bundle's command, and `finetune run` passes them on.
#[derive(Args, Debug, Clone)]
pub struct TrainerArgs {
    /// Save a checkpoint at least every N minutes, so that `--resume` can go on after a crash
    /// (default: 10; 0 turns the timer off)
    #[arg(long, value_name = "N")]
    pub save_every_mins: Option<f64>,

    /// Also save a checkpoint after a validation, unless saving would take over a tenth of the time
    /// (default: true)
    #[arg(long, value_name = "BOOL", num_args = 0..=1, default_missing_value = "true")]
    pub save_every_eval: Option<bool>,

    /// Also write the final metrics as JSON to this file (default: none). Not with a cloud provider
    #[arg(long, value_name = "PATH")]
    pub metrics_out: Option<PathBuf>,

    /// Also log the metrics for TensorBoard in this directory (default: none). Not with a cloud
    /// provider
    #[arg(long, value_name = "LOGDIR")]
    pub tensorboard: Option<PathBuf>,

    /// Also send the metrics and the training settings, but no texts and no labels, to Weights &
    /// Biases, with `WANDB_API_KEY` (default: none). Not with a cloud provider
    #[arg(long, value_name = "PROJECT[/RUN]")]
    pub wandb: Option<String>,
}

#[derive(Args, Debug)]
pub struct FinetuneVerifyArgs {
    /// Pulled fine-tuning `artifacts/` directory (containing `training_manifest.json` & `adapter_model.safetensors`)
    #[arg(long, visible_alias = "adapter", visible_alias = "dir")]
    pub artifact: PathBuf,

    /// Optional local split directory to cross-verify `train`/`val`/`cal` digests and `test.jsonl` zero-leakage
    #[arg(long, visible_alias = "splits")]
    pub split_dir: Option<PathBuf>,

    /// Explicit evaluation test file to check against `trained_inputs.sha256.bin`
    #[arg(short = 'f', long, visible_alias = "file")]
    pub test_file: Option<PathBuf>,

    /// Optional question schema JSON file to verify `schema_sha256` parity
    #[arg(short, long)]
    pub schema: Option<PathBuf>,

    /// Optional local base checkpoint directory to verify Safetensors header SHA-256 parity
    #[arg(long)]
    pub base_dir: Option<PathBuf>,

    /// Downgrade train/test overlap from hard error to warning
    #[arg(long)]
    pub allow_leakage: bool,

    /// Emit verification report as JSON
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct FinetuneMergeArgs {
    /// Fine-tuned PEFT adapter directory (`adapter_config.json` + `adapter_model.safetensors`)
    #[arg(long, visible_alias = "artifact")]
    pub adapter: PathBuf,

    /// Optional base checkpoint slug or local directory (auto-inferred from adapter metadata if omitted)
    #[arg(short, long, short_alias = 'm', visible_alias = "model")]
    pub checkpoint: Option<String>,

    /// Destination directory for standalone merged `model.safetensors` + configs + tokenizer
    #[arg(short, long, visible_alias = "out-dir", visible_alias = "out")]
    pub output: PathBuf,

    /// Overwrite destination directory if `model.safetensors` already exists
    #[arg(long)]
    pub force: bool,

    /// Upcast merged Safetensors weights to F32 instead of preserving base precision
    #[arg(long)]
    pub f32: bool,

    /// Emit merge report as JSON
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct FinetuneSyncArgs {
    /// Local fine-tuning run directory (containing `bundle/` and `artifacts/`)
    #[arg(long, visible_alias = "dir")]
    pub run: PathBuf,

    /// Remote SSH destination (`user@host:~/path`) or S3 URI (`s3://bucket/prefix`)
    #[arg(long)]
    pub remote: String,

    /// Print the `rsync` or `aws s3 sync` command without executing it
    #[arg(long)]
    pub dry_run: bool,
}

// ============================================================================
// Paired Model Experimentation (`lemmata compare --paired`)
// ============================================================================

#[derive(Args, Debug)]
pub struct ClimbArgs {
    #[command(subcommand)]
    pub action: ClimbCommands,
}

#[derive(Subcommand, Debug)]
pub enum ClimbCommands {
    /// Write a starter plan: the installed encoders, sized to the data's token lengths and the GPU
    Init {
        /// Split directory from `lemmata dataset split`
        #[arg(long, visible_alias = "splits")]
        split_dir: PathBuf,
        /// Question schema
        #[arg(short, long)]
        schema: PathBuf,
        /// Plan file to write
        #[arg(long, default_value = "climb.json")]
        out: PathBuf,
        /// Another encoder to fine-tune: a checkpoint, `hf:<org>/<repo>`, or a model directory (repeatable)
        #[arg(long = "candidate", value_name = "SPEC")]
        candidates: Vec<String>,
        /// Overwrite an existing plan
        #[arg(long)]
        force: bool,
        /// GPU price in USD per hour that the plan prices training at (default: AWS g6.xlarge on demand)
        #[arg(long, env = "LEMMATA_GPU_HOURLY_USD", value_name = "USD")]
        gpu_hourly_usd: Option<f64>,
        /// What ranks the runs on val
        #[arg(long, value_enum, default_value = "accuracy")]
        objective: crate::engine::ledger::Metric,
        /// Bounds that the champion keeps, as `p95_ms<=45,ece<=0.04`
        #[arg(long = "constraint", value_name = "BOUND", value_delimiter = ',')]
        constraints: Vec<crate::engine::ledger::Constraint>,
        /// Include a frozen-embedding probe screening stage before fine-tuning
        #[arg(long)]
        probe: bool,
        /// Named training data variant (`NAME=PATH`, repeatable); all variants share `split_dir`'s val, cal, and test splits
        #[arg(long = "data-variant", value_name = "NAME=PATH")]
        data_variants: Vec<String>,
        /// Include a 10% / 30% / 100% learning curve stage over training rows
        #[arg(long)]
        learning_curve: bool,
    },
    /// Run the plan's stages, recording each candidate in the ledger
    Run {
        /// Plan from `climb init`
        #[arg(long, default_value = "climb.json")]
        plan: PathBuf,
        /// Stop before a fine-tune whose estimated cost would take the training spend past this. All
        /// climbs with the plan's ledger share it, also after an edit of the plan. With --provider, a
        /// machine counts at its longest possible life until it has stopped
        #[arg(long, value_name = "USD")]
        budget_usd: Option<f64>,
        /// Stop before a candidate that would run past this many hours. With --provider, the
        /// machines stop then too, and --resume goes on from their checkpoints
        #[arg(long, value_name = "HOURS")]
        max_hours: Option<f64>,
        /// Skip the candidates already in the ledger, and continue interrupted training
        #[arg(long)]
        resume: bool,
        /// Train on the CPU (train.py `--cpu`)
        #[arg(long, conflicts_with = "provider")]
        cpu: bool,
        /// A few training steps per fine-tune, to check the pipeline (train.py `--smoke-test`)
        #[arg(long)]
        smoke_test: bool,
        /// GPU price in USD per hour, in place of the plan's, for costs and --budget-usd
        #[arg(long, env = "LEMMATA_GPU_HOURLY_USD", value_name = "USD")]
        gpu_hourly_usd: Option<f64>,
        /// Score a model that trained on rows of val, which judge it here. Its record says so. Without
        /// this flag, climb refuses it
        #[arg(long)]
        allow_leakage: bool,
        /// Run a 10% / 30% / 100% learning curve on the selected candidate using `--max-train-rows`
        #[arg(long)]
        learning_curve: bool,
        /// How to show training progress on stderr (default: live bars on a terminal, plain lines otherwise)
        #[arg(long, value_enum, default_value_t)]
        progress: crate::ui::progress::ProgressMode,
        #[command(flatten)]
        on: Box<RemoteArgs>,
        /// With --provider: the most fine-tunes of a stage that train at the same time
        #[arg(long, requires = "provider", default_value_t = 4, value_name = "N", value_parser = clap::value_parser!(u32).range(1..=64))]
        max_parallel: u32,
        /// With --provider: `multi-gpu` puts up to 4 fine-tunes on one machine, `per-job` gives each
        /// its own, and `auto` shares a machine between 3 or more that are alike
        #[arg(
            long,
            requires = "provider",
            default_value = "auto",
            value_name = "MODE"
        )]
        pack: crate::provider::PackMode,
        /// With --provider: give up a fine-tune that is behind the best of its stage after this many
        /// epochs, by more than --prune-margin. Off by default: on a small val split, one eval says little
        #[arg(long, requires = "provider", value_name = "EPOCHS")]
        prune_after_epoch: Option<f64>,
        /// How far behind, in the objective's own unit: 0.05 is 5 points of accuracy
        #[arg(
            long,
            requires = "prune_after_epoch",
            default_value_t = 0.05,
            value_name = "MARGIN"
        )]
        prune_margin: f64,
    },
    /// Leaderboard of the ledger's runs
    Board {
        /// Run ledger
        #[arg(long, default_value = crate::engine::ledger::LEDGER_FILE)]
        ledger: PathBuf,
        /// Order by this metric, best first (default: the plan's objective, else accuracy)
        #[arg(long, value_enum)]
        sort: Option<crate::engine::ledger::Metric>,
        /// Of the runs that keep the plan's constraints, only those that no other beats on that metric, cost per 1k correct, and p95 latency at once
        #[arg(long)]
        pareto: bool,
        /// Output format
        #[arg(long, value_enum, default_value = "table")]
        format: ExperimentFormat,
        /// Also break the val champion's results down by this (`auto`, `script`, `length`, or an item field)
        #[arg(long, value_name = "FIELD")]
        slice_by: Option<String>,
        /// Plan whose objective orders the board and whose val split `--slice-by` uses
        #[arg(long, default_value = "climb.json")]
        plan: PathBuf,
        /// Write the board as one standalone offline HTML page
        #[arg(long, value_name = "FILE")]
        html_out: Option<PathBuf>,
        /// Include user data rows (champion val mistakes) in the HTML page (off by default)
        #[arg(long)]
        html_examples: bool,
    },
    /// Paired comparison of two runs on the val split: flips, McNemar, bootstrap CIs
    Diff {
        /// Base run id from the ledger
        run_a: String,
        /// Candidate run id from the ledger
        run_b: String,
        /// Plan whose splits and ledger to use
        #[arg(long, default_value = "climb.json")]
        plan: PathBuf,
        /// Output format
        #[arg(long, value_enum, default_value = "table")]
        format: ExperimentFormat,
    },
    /// Score the champion (or `--run`) on the test split, once, and record it
    Finalize {
        /// The locked test split
        #[arg(long)]
        test: PathBuf,
        /// Run id to score instead of the val champion
        #[arg(long, conflicts_with = "champion")]
        run: Option<String>,
        /// Score the run with the best val accuracy (the default)
        #[arg(long)]
        champion: bool,
        /// Run id to compare with instead of the best zero-shot run on val
        #[arg(long)]
        baseline: Option<String>,
        /// Plan whose splits and ledger to use
        #[arg(long, default_value = "climb.json")]
        plan: PathBuf,
        /// Score test again for a run already finalized on it
        #[arg(long)]
        force: bool,
        /// Output format
        #[arg(long, value_enum, default_value = "table")]
        format: ExperimentFormat,
    },
}

#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExperimentFormat {
    Table,
    Json,
    #[value(alias = "markdown")]
    Md,
}

#[derive(Args, Debug)]
pub struct ExperimentArgs {
    /// Base model checkpoint slug, local checkpoint dir, or `base+adapter` spec (auto-inferred from `--candidate` if omitted)
    #[arg(short, long)]
    pub base: Option<String>,

    /// Candidate model(s): PEFT adapter dir (`runs/ft1/artifacts`), run dir (`runs/ft1`), `base+adapter`, or local checkpoint dir
    #[arg(
        short = 'k',
        long,
        visible_alias = "adapter",
        required = true,
        num_args = 1..
    )]
    pub candidate: Vec<String>,

    /// Split directory convenience flag (auto-resolves `<DIR>/test.jsonl`, `<DIR>/cal.jsonl`, and `<DIR>/dataset_manifest.json`)
    #[arg(long, visible_alias = "splits")]
    pub split_dir: Option<PathBuf>,

    /// Locked test split file (`.jsonl`, `.json`, `.csv`, `.parquet`)
    #[arg(short, long, visible_alias = "test-data", visible_alias = "test-file")]
    pub file: Option<PathBuf>,

    /// Disjoint calibration split file for fair post-hoc temperature, conformal, and deferral fitting
    #[arg(long, visible_alias = "cal-data")]
    pub cal_file: Option<PathBuf>,

    /// Explicit `dataset_manifest.json` path for cryptographic split verification
    #[arg(long)]
    pub dataset_manifest: Option<PathBuf>,

    /// Question schema JSON file
    #[arg(short, long)]
    pub schema: Option<PathBuf>,

    /// Calibration evaluation protocol: `raw`, `calibrated`, or `both` (default: `both`)
    #[arg(long, default_value = "both")]
    pub calibration_mode: String,

    /// Number of paired cluster-bootstrap resamples for 95% BCa confidence intervals
    #[arg(long, default_value_t = 2000)]
    pub bootstrap_samples: usize,

    /// Number of paired sign-flip permutations for exact Phipson-Smyth p-values
    #[arg(long, default_value_t = 5000)]
    pub permutations: usize,

    /// Confidence level for bootstrap CIs and deferral bounds
    #[arg(long, default_value_t = 0.95)]
    pub confidence: f64,

    /// Significance threshold `alpha` for hypothesis tests and conformal sets
    #[arg(long, default_value_t = 0.05)]
    pub alpha: f64,

    /// Target accuracy for System 1 / System 2 deferral coverage comparison
    #[arg(long, default_value_t = 0.95)]
    pub target_accuracy: f64,

    /// System 2 fallback cost per deferred item in USD
    #[arg(long, default_value_t = 0.005)]
    pub system2_cost: f64,

    /// Deterministic PRNG seed for bootstrap and permutation resamples
    #[arg(long, default_value_t = 42)]
    pub seed: u64,

    /// Disaggregate paired accuracy deltas by diagnostic slice (`auto`, `prefix`, `script`, `length`, or `field:<name>`)
    #[arg(long)]
    pub slice_by: Option<String>,

    /// Warmup passes before ABBA interleaved latency timing
    #[arg(long, default_value_t = 1)]
    pub warmup: usize,

    /// ABBA interleaved timing passes over `test`
    #[arg(short, long, default_value_t = 1)]
    pub iterations: usize,

    /// Long text: auto (the strategy a fine-tuned model was trained with, else truncate-prefix),
    /// truncate-prefix, head-tail, or sliding-window
    #[arg(long, default_value = "auto")]
    pub chunk_strategy: String,

    /// Custom NLI hypothesis or MLM verbalizer template
    #[arg(long)]
    pub hypothesis_template: Option<String>,

    /// Enable multi-label sigmoid scoring for both models (on by itself for a model that was
    /// fine-tuned multi-label, and for a stock model against it when at least half of the gold
    /// labels are sets)
    #[arg(long)]
    pub multi_label: bool,

    /// Multi-label sigmoid probability threshold
    #[arg(long, default_value_t = 0.40)]
    pub multi_label_threshold: f64,

    /// Override hard failure when train/val/cal leakage is detected in `test`
    #[arg(long)]
    pub allow_leakage: bool,

    /// Fewest labelled test items (or leakage groups, when the split has them) a promotion can rest on
    #[arg(long, default_value_t = crate::engine::paired_eval::MIN_PROMOTE_UNITS)]
    pub min_eval_units: usize,

    /// Promote a candidate whose NLL is lower but whose answers are no better
    #[arg(long)]
    pub allow_calibration_only_promote: bool,

    /// Exit with non-zero status if any candidate receives a `REGRESSED` verdict
    #[arg(long)]
    pub fail_on_regression: bool,

    /// Output format (`table`, `md`, or `json`)
    #[arg(long, value_enum, default_value_t = ExperimentFormat::Table)]
    pub format: ExperimentFormat,

    /// Export paired experiment report to file (`.md` for Markdown, `.json` for JSON)
    #[arg(short, long)]
    pub output: Option<PathBuf>,

    /// Emit paired experiment report as JSON to stdout
    #[arg(long)]
    pub json: bool,

    /// Write the paired comparison as one standalone offline HTML page
    #[arg(long, value_name = "FILE")]
    pub html_out: Option<PathBuf>,

    /// Include user row text (changed answers) in the HTML report (off by default so reports are
    /// safe to share)
    #[arg(long, requires = "html_out")]
    pub html_examples: bool,
}

// ============================================================================
// Teacher LLM loop (`lemmata teacher`)
// ============================================================================

#[derive(Args, Debug)]
pub struct TeacherArgs {
    #[command(subcommand)]
    pub action: TeacherCommands,
}

#[derive(Subcommand, Debug)]
pub enum TeacherCommands {
    /// Rank unlabeled items by System 1 uncertainty and write the queue for `teacher label`
    Select(TeacherSelectArgs),
    /// Label a queue with a teacher LLM or command, and keep only the answers that pass the gate
    Label(TeacherLabelArgs),
    /// The name of `probe refresh` in 0.1. v0.3 removes it
    #[command(hide = true)]
    Refresh(ProbeRefreshArgs),
    /// The flywheel: rounds of select, label, merge, Tier 1 refresh and/or Tier 2 distillation,
    /// each promoted only if val does not get worse, recorded in the ledger
    Round(Box<TeacherRoundArgs>),
}

/// What a `teacher round` retrains.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Tier {
    /// Refit the probes on the frozen encoder (seconds)
    #[value(name = "1")]
    #[serde(rename = "1")]
    One,
    /// Fine-tune with distillation through `finetune run`
    #[value(name = "2")]
    #[serde(rename = "2")]
    Two,
    /// Tier 1, then Tier 2
    #[serde(rename = "both")]
    Both,
}

#[derive(Args, Debug)]
pub struct TeacherRoundArgs {
    /// Unlabeled items each round selects from
    #[arg(long)]
    pub unlabeled: PathBuf,

    /// Split directory of `lemmata dataset split`: gold train.jsonl, val.jsonl, and cal.jsonl.
    /// Rows in any split, test.jsonl included, are never queued, and test.jsonl is never read
    /// for training or scoring
    #[arg(long)]
    pub split_dir: PathBuf,

    /// Question schema
    #[arg(short, long)]
    pub schema: PathBuf,

    /// The starting System 1 checkpoint, which Tier 2 fine-tunes
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,

    /// A fine-tuned PEFT adapter for the starting system. Tier 2 trains a new one on the base
    /// with the settings it records: base, chunking, max length, and head settings
    #[arg(long, value_name = "DIR")]
    pub adapter: Option<PathBuf>,

    #[command(flatten)]
    pub who: TeacherChoice,

    /// 1: refit the probes; 2: fine-tune with distillation; both: 1, then 2
    #[arg(long, value_enum, default_value = "1")]
    pub tier: Tier,

    /// Rounds to run. A rerun skips the rounds already complete
    #[arg(long, default_value_t = 1)]
    pub rounds: u32,

    /// Items queued for the teacher per round
    #[arg(long)]
    pub max_queries_per_round: Option<usize>,

    /// Queue only the items that a signal flags, and not the surest ones up to
    /// --max-queries-per-round
    #[arg(long)]
    pub only_flagged: bool,

    /// Selection: a `conformal fit` profile of the starting model (see `teacher select`)
    #[arg(long, value_name = "FILE")]
    pub conformal: Option<PathBuf>,

    /// Selection: comma-separated models, or an ensemble file (see `teacher select`)
    #[arg(long)]
    pub ensemble: Option<String>,

    /// Selection: an OOD profile of the starting model (see `teacher select`)
    #[arg(long, value_name = "FILE")]
    pub ood: Option<PathBuf>,

    /// The most the teacher may cost over all rounds, in US dollars. `--teacher` starts no request
    /// that could pass it. A `--teacher-cmd` is stopped once the cost it reports passes it
    #[arg(long, value_name = "USD")]
    pub max_teacher_usd: Option<f64>,

    /// Largest drop in val accuracy that still promotes a candidate
    #[arg(long, default_value_t = 0.0)]
    pub max_val_acc_drop: f64,

    /// Largest rise in val NLL that still promotes a candidate
    #[arg(long, default_value_t = 0.0)]
    pub max_val_nll_rise: f64,

    /// Where the teacher's val audits are kept (default: `audit/` in --out)
    #[arg(long, value_name = "DIR")]
    pub audit_cache_dir: Option<PathBuf>,

    /// Ask again for the items that the teacher refused for good, or that no try could answer: in a
    /// round that did not finish, and in a new round (--rounds) those of the finished ones
    #[arg(long)]
    pub retry_errors: bool,

    /// Reject answers below this confidence
    #[arg(long, default_value_t = 0.0)]
    pub min_teacher_confidence: f64,

    /// Refit the deferral policy on cal at this accuracy each round, for the coverage and
    /// deferral columns and the next round's selection
    #[arg(long)]
    pub target_accuracy: Option<f64>,

    /// Audit the teacher on this many gold val rows before it labels (run once, then cached)
    #[arg(long)]
    pub audit_val_sample: Option<usize>,

    /// Refuse a teacher whose audit accuracy is below this
    #[arg(long, requires = "audit_val_sample")]
    pub min_teacher_val_acc: Option<f64>,

    /// Tier 2: weight of the hard-label loss against the KL to `teacher_probs`
    #[arg(long, default_value_t = 0.5)]
    pub distill_alpha: f64,

    /// Tier 2: distillation temperature
    #[arg(long, default_value_t = 2.0)]
    pub distill_temp: f64,

    /// Weight of a teacher row (times its confidence) against 1 for a gold row, in both tiers
    #[arg(long, default_value_t = 0.7)]
    pub teacher_weight: f64,

    /// Tier 2: train 3 steps on 16 examples, to check the pipeline
    #[arg(long)]
    pub smoke_test: bool,

    /// Tier 2: train on the CPU, with CPU PyTorch wheels
    #[arg(long)]
    pub cpu: bool,

    /// Tier 2: how a text longer than the max length is cut: truncate-prefix, head-tail, or
    /// sliding-window (default: what `--adapter` was trained with, else truncate-prefix)
    #[arg(long)]
    pub chunk_strategy: Option<crate::model::ChunkStrategy>,

    /// Tier 2: windows per text with `--chunk-strategy sliding-window` (default: what
    /// `--adapter` was trained with, else 4)
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=64))]
    pub max_windows: Option<u32>,

    /// Tier 2: number of training epochs (default: fine-tuning's default)
    #[arg(long)]
    pub epochs: Option<usize>,

    /// Tier 2: LoRA / DoRA rank `r` (default: fine-tuning's default)
    #[arg(long, visible_alias = "rank")]
    pub lora_rank: Option<usize>,

    /// Tier 2: encoder learning rate override (default: family-tuned recipe)
    #[arg(long)]
    pub lr: Option<f64>,

    /// Tier 2: decision head learning rate override
    #[arg(long)]
    pub lr_head: Option<f64>,

    /// How to show Tier 2 training progress on stderr
    #[arg(long, value_enum, default_value_t)]
    pub progress: crate::ui::progress::ProgressMode,

    /// Selection: prefer varied rows across distinct topics and leakage groups before repeating
    /// similar cases (enabled by default; disable with --no-diverse)
    #[arg(long, conflicts_with = "no_diverse")]
    pub diverse: bool,

    /// Selection: disable diversity-aware selection and rank purely by uncertainty/signals
    #[arg(long)]
    pub no_diverse: bool,

    /// Selection: similarity threshold (0 to 1) at or above which a row is deferred so distinct
    /// cases are labelled first
    #[arg(long, default_value_t = crate::teacher::select::DEFAULT_MAX_SIMILARITY)]
    pub max_similarity: f64,

    /// Flywheel directory: `round_<k>/` per round, with the round's progress in `round.json`
    #[arg(long)]
    pub out: PathBuf,

    #[command(flatten)]
    pub remote: FinetuneRemoteArgs,

    #[command(flatten)]
    pub ledger: LedgerArgs,
}

#[derive(Args, Debug)]
pub struct TeacherSelectArgs {
    /// Unlabeled items (JSONL, JSON, CSV, or Parquet)
    #[arg(long)]
    pub unlabeled: PathBuf,

    /// Split directory of `lemmata dataset split`: rows already in train, val, cal, or test are
    /// never queued
    #[arg(long)]
    pub split_dir: PathBuf,

    /// Question schema
    #[arg(short, long)]
    pub schema: PathBuf,

    /// System 1 checkpoint whose probabilities rank the items
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,

    /// Path to a fine-tuned PEFT adapter directory folded at load time
    #[arg(long, value_name = "DIR")]
    pub adapter: Option<PathBuf>,

    /// Deferral policy from `defer fit --export-policy`: its threshold flags `defer_risk`
    /// (default 0.45)
    #[arg(long)]
    pub policy: Option<PathBuf>,

    /// Profile from `lemmata conformal fit`: flags items whose prediction set for a question holds
    /// more than one label, or none
    #[arg(long, value_name = "FILE")]
    pub conformal: Option<PathBuf>,

    /// Comma-separated models, or an ensemble file (`ensemble --export-ensemble`), whose
    /// disagreement (mutual information) flags an item
    #[arg(long)]
    pub ensemble: Option<String>,

    /// OOD profile JSON: flags out-of-distribution items
    #[arg(long)]
    pub ood: Option<PathBuf>,

    /// Probe bundle that answers its questions in place of the checkpoint's own head
    #[arg(long, value_name = "FILE")]
    pub probe: Option<PathBuf>,

    /// An earlier queue whose items are not queued again. Repeat for several
    #[arg(long, value_name = "FILE")]
    pub exclude: Vec<PathBuf>,

    /// Queue only the items that a signal flags, and not the surest ones up to --max-queries
    #[arg(long)]
    pub only_flagged: bool,

    /// Queue at most this many items
    #[arg(long, visible_alias = "limit")]
    pub max_queries: Option<usize>,

    /// Estimated Jaccard similarity at or above which an item is a near-duplicate of a
    /// higher-ranked one and is dropped
    #[arg(long, default_value_t = crate::teacher::select::NEAR_DUP_THRESHOLD)]
    pub near_dup_threshold: f64,

    /// Prefer varied rows across distinct topics and leakage groups before repeating similar cases
    /// (enabled by default; disable with --no-diverse)
    #[arg(long, conflicts_with = "no_diverse")]
    pub diverse: bool,

    /// Disable diversity-aware selection and rank purely by uncertainty/signals
    #[arg(long)]
    pub no_diverse: bool,

    /// Similarity threshold (0 to 1) at or above which an item is deferred in diversity-aware
    /// selection so distinct cases are picked first
    #[arg(long, default_value_t = crate::teacher::select::DEFAULT_MAX_SIMILARITY)]
    pub max_similarity: f64,

    /// Queue file (JSONL); its summary goes next to it as `<name>.summary.json`
    #[arg(short, long)]
    pub output: PathBuf,
}

/// Who answers the queue (`teacher label`, `teacher round`).
#[derive(Args, Debug)]
#[command(group(clap::ArgGroup::new("who").required(true).args(["teacher", "teacher_cmd"])))]
pub struct TeacherChoice {
    /// `<provider>:<model>` run by the embedded teacher.py: `bedrock:<model-id>`,
    /// `anthropic:<model>`, `openai:<model>`, `gemini:<model>`, `vllm:<base-url>|<model>`,
    /// `openai-compat:<base-url>|<model>`, or `mock:<first|last|keyword>[,p=P][,cost=USD]`
    #[arg(long)]
    pub teacher: Option<String>,

    /// Any command that reads queue lines on stdin and writes answer lines on stdout (run with
    /// `sh -c`)
    #[arg(long, value_name = "CMD")]
    pub teacher_cmd: Option<String>,

    /// Ask the teacher this many times per item: the votes become `teacher_probs`
    #[arg(long, default_value_t = 1, requires = "teacher")]
    pub teacher_samples: u32,

    /// Price override: USD per million input tokens
    #[arg(long, requires = "teacher")]
    pub price_in_per_mtok: Option<f64>,

    /// Price override: USD per million output tokens
    #[arg(long, requires = "teacher")]
    pub price_out_per_mtok: Option<f64>,

    /// Prices for more models, or other ones than the list prices: a JSON object of
    /// `{"<model>": [input, output]}` in USD per million tokens
    #[arg(long, value_name = "FILE", requires = "teacher")]
    pub prices_file: Option<PathBuf>,

    /// Requests in flight at a time. A rate limit or an outage lowers it for a while
    #[arg(long, value_name = "N", default_value_t = 8, requires = "teacher", value_parser = clap::value_parser!(u32).range(1..=256))]
    pub concurrency: u32,
}

impl TeacherChoice {
    pub fn teacher(&self) -> crate::teacher::label::Teacher {
        use crate::teacher::label::Teacher;
        match (&self.teacher, &self.teacher_cmd) {
            (Some(spec), _) => Teacher::Provider {
                spec: spec.clone(),
                samples: self.teacher_samples,
                concurrency: self.concurrency,
                price_in_per_mtok: self.price_in_per_mtok,
                price_out_per_mtok: self.price_out_per_mtok,
                prices_file: self.prices_file.clone(),
            },
            (None, Some(cmd)) => Teacher::Cmd(cmd.clone()),
            (None, None) => unreachable!("clap requires --teacher or --teacher-cmd"),
        }
    }
}

#[derive(Args, Debug)]
pub struct TeacherLabelArgs {
    /// Queue from `teacher select`
    #[arg(long)]
    pub queue: PathBuf,

    /// Question schema the answers are checked against
    #[arg(short, long)]
    pub schema: PathBuf,

    #[command(flatten)]
    pub who: TeacherChoice,

    /// The most the teacher may cost, in US dollars, over every attempt at this --output.
    /// `--teacher` starts no request that could pass it. A `--teacher-cmd` is stopped once the cost
    /// it reports passes it, and must report one
    #[arg(long, value_name = "USD")]
    pub max_teacher_usd: Option<f64>,

    /// Where val audits are kept, so the same teacher and sample are not paid for twice
    #[arg(long, value_name = "DIR", default_value = "runs/teacher/audit")]
    pub audit_cache_dir: PathBuf,

    /// Ask again for the items that the teacher refused for good, or that no try could answer
    #[arg(long)]
    pub retry_errors: bool,

    /// Reject answers below this confidence (`teacher_confidence`, or the top of `teacher_probs`)
    #[arg(long, default_value_t = 0.0)]
    pub min_teacher_confidence: f64,

    /// Gold val rows: the teacher labels a stratified sample of them first, for accuracy and
    /// Cohen's kappa, and queue items that repeat a val row are never sent
    #[arg(long, value_name = "FILE")]
    pub audit_val: Option<PathBuf>,

    /// Rows in the val audit sample
    #[arg(long, default_value_t = 30)]
    pub audit_val_sample: usize,

    /// Stop before labelling when the teacher's val accuracy is below this
    #[arg(long, requires = "audit_val")]
    pub min_teacher_val_acc: Option<f64>,

    /// Round number written to each row's `metadata.teacher_round`
    #[arg(long, default_value_t = 1)]
    pub round: u32,

    /// Labelled rows (JSONL). `<name>.rejected.jsonl`, `<name>.summary.json`, and
    /// `<name>.answers.jsonl` (every answer as it arrived, which a rerun reuses for an unchanged
    /// item) go next to it
    #[arg(short, long)]
    pub output: PathBuf,

    #[command(flatten)]
    pub ledger: LedgerArgs,
}
