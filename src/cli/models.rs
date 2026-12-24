//! The arguments of `lemmata models`.

use clap::{Args, Subcommand};
use std::path::PathBuf;

#[derive(Args, Debug)]
pub struct ModelsArgs {
    /// Write JSON to stdout
    #[arg(long, global = true)]
    pub json: bool,

    /// `list` when none is given
    #[command(subcommand)]
    pub command: Option<ModelsCommand>,
}

#[derive(Subcommand, Debug)]
pub enum ModelsCommand {
    /// Show the recommended models, and which models are installed
    List,

    /// Search the Hugging Face Hub for decision models, classifiers, and encoders
    Search(ModelsSearchArgs),

    /// Download a model. The files are pinned to one commit, checked, and resumed after a stop
    #[command(visible_alias = "pull")]
    Download(ModelsDownloadArgs),

    /// Copy a model that is on this computer already: from a folder, or from the Hugging Face cache
    Import(ModelsImportArgs),

    /// Show what the Hub says about a model, and whether lemmata runs it. Downloads nothing
    Info(ModelsInfoArgs),

    /// Show the family, head, size, and length limit of a local model, and the commands it works with
    Inspect(ModelsInspectArgs),

    /// Publish a fine-tuned model on the Hub. Shows what it would send, unless you pass --yes
    Push(ModelsPushArgs),
}

#[derive(Args, Debug)]
pub struct ModelsSearchArgs {
    /// Words to look for. Without them, the most downloaded models
    #[arg(value_name = "QUERY", default_value = "", hide_default_value = true)]
    pub query: String,

    /// Hub tag that a model must have. Repeat it to ask for several at once (default: any of
    /// decision-model, zero-shot-classification, text-classification, and fill-mask)
    #[arg(long = "tag", value_name = "TAG")]
    pub tags: Vec<String>,

    /// Most results to show
    #[arg(long, default_value_t = 20, value_parser = clap::value_parser!(u16).range(1..=100))]
    pub limit: u16,
}

#[derive(Args, Debug)]
pub struct ModelsDownloadArgs {
    /// Checkpoint name (such as `multilingual`) or `hf:<org>/<repo>`
    #[arg(value_name = "MODEL", required_unless_present_any = ["all", "checkpoint"])]
    pub model: Option<String>,

    /// The same as MODEL
    #[arg(
        short,
        long,
        value_name = "MODEL",
        conflicts_with = "model",
        hide = true
    )]
    pub checkpoint: Option<String>,

    /// Download the 8 built-in checkpoints
    #[arg(long, conflicts_with_all = ["model", "checkpoint", "revision", "subfolder", "target_dir"])]
    pub all: bool,

    /// Branch, tag, or commit
    #[arg(long, default_value = "main")]
    pub revision: String,

    /// Folder of the repo that holds the model
    #[arg(long, default_value = "", hide_default_value = true)]
    pub subfolder: String,

    /// Download into this directory, instead of the model directory where `-c` finds it
    #[arg(short, long)]
    pub target_dir: Option<PathBuf>,

    /// Also download a model that lemmata cannot run, for another program
    #[arg(long)]
    pub raw: bool,

    /// Show the files and their sizes, and download nothing
    #[arg(long)]
    pub dry_run: bool,

    /// Download with the Hugging Face CLI (`hf`), which must be installed
    #[arg(long, conflicts_with_all = ["revision", "subfolder", "raw"])]
    pub via_hf_cli: bool,
}

#[derive(Args, Debug)]
pub struct ModelsImportArgs {
    /// A folder, or a checkpoint name or `hf:<org>/<repo>` to take from the Hugging Face cache
    #[arg(value_name = "SOURCE")]
    pub source: String,

    /// The model that the folder holds: a checkpoint name or `hf:<org>/<repo>`. Needed when the
    /// folder does not say where it came from
    #[arg(long = "as", value_name = "MODEL")]
    pub as_model: Option<String>,

    /// For a folder that does not say it, the 40-character commit that its files came from. For the
    /// Hugging Face cache, a branch, tag, or commit (default: main)
    #[arg(long)]
    pub revision: Option<String>,
}

#[derive(Args, Debug)]
pub struct ModelsInfoArgs {
    /// Checkpoint name or `hf:<org>/<repo>`
    #[arg(value_name = "MODEL", required_unless_present = "checkpoint")]
    pub model: Option<String>,

    /// The same as MODEL
    #[arg(
        short,
        long,
        value_name = "MODEL",
        conflicts_with = "model",
        hide = true
    )]
    pub checkpoint: Option<String>,

    /// Branch, tag, or commit
    #[arg(long, default_value = "main")]
    pub revision: String,

    /// Folder of the repo that holds the model
    #[arg(long, default_value = "", hide_default_value = true)]
    pub subfolder: String,
}

#[derive(Args, Debug)]
pub struct ModelsInspectArgs {
    /// Checkpoint name, `hf:<org>/<repo>`, or the folder of a model or a fine-tune
    #[arg(value_name = "MODEL", required_unless_present = "checkpoint")]
    pub model: Option<String>,

    /// The same as MODEL
    #[arg(
        short,
        long,
        value_name = "MODEL",
        conflicts_with = "model",
        hide = true
    )]
    pub checkpoint: Option<String>,
}

#[derive(Args, Debug)]
pub struct ModelsPushArgs {
    /// Folder of the fine-tuned model, such as runs/ft_v1/artifacts
    #[arg(value_name = "FOLDER")]
    pub folder: PathBuf,

    /// Hub repo, as `<org>/<name>`. It is created when it does not exist
    #[arg(long, value_name = "ORG/NAME")]
    pub repo: String,

    /// Schema file of the run. The model answers only the questions that it was trained on, so
    /// others need this file to use it. It is published as schema.json
    #[arg(long, value_name = "FILE")]
    pub schema: Option<PathBuf>,

    /// Create the repo as public, or publish to one that is public. Without it, a new repo is
    /// private, and one that is public is refused
    #[arg(long)]
    pub public: bool,

    /// Send the files. Without it, push only shows what it would send
    #[arg(long)]
    pub yes: bool,

    /// Show what would be sent, and send nothing (the default)
    #[arg(long, conflicts_with = "yes")]
    pub dry_run: bool,
}
