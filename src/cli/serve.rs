//! The arguments of `lemmata serve`.

use clap::Args;
use std::path::PathBuf;

#[derive(Args, Debug)]
pub struct ServeArgs {
    /// Model checkpoint slug, `hf:<org>/<repo>`, or local checkpoint directory (english,
    /// multilingual, typed-decisions, route, modernbert-zeroshot, modernbert-nli, deberta-v3,
    /// eurobert, neobert, minilm-nli, or `<DIR>`)
    #[arg(
        short,
        long,
        short_alias = 'm',
        visible_alias = "model",
        default_value = "english"
    )]
    pub checkpoint: String,

    /// Path to a fine-tuned PEFT adapter directory (`adapter_config.json` +
    /// `adapter_model.safetensors`) folded at load time
    #[arg(long, value_name = "DIR")]
    pub adapter: Option<PathBuf>,

    /// Serve an ensemble file from `lemmata ensemble --export-ensemble`, in place of -c and
    /// --adapter
    #[arg(
        long,
        value_name = "FILE",
        conflicts_with_all = [
            "checkpoint",
            "adapter",
            "probe",
            "config",
            "temperature",
            "chunk_strategy",
            "hypothesis_template"
        ]
    )]
    pub ensemble: Option<PathBuf>,

    /// Probe or probe bundle from `lemmata probe fit` or `probe refresh`. Each probe replaces
    /// zero-shot scoring for its question
    #[arg(long, value_name = "FILE")]
    pub probe: Option<PathBuf>,

    /// Path to a calibrated JSON config (`lemmata_calibration.json` or `rl_agent_config.json`)
    #[arg(long, value_name = "FILE")]
    pub config: Option<PathBuf>,

    /// Temperature scaling factor
    #[arg(long, default_value_t = 1.0)]
    pub temperature: f64,

    /// Long text: auto (the strategy a fine-tuned model was trained with, else truncate-prefix),
    /// truncate-prefix, head-tail, or sliding-window
    #[arg(long, default_value = "auto")]
    pub chunk_strategy: String,

    /// Custom NLI hypothesis or MLM verbalizer template (e.g. "This ticket is about {label}.")
    #[arg(long)]
    pub hypothesis_template: Option<String>,

    /// Optional default question schema JSON file used by `/` and when a request omits `questions`
    #[arg(short, long, value_name = "FILE")]
    pub schema: Option<PathBuf>,

    /// Comma-separated default choice labels for `/` when --schema is not given
    #[arg(short, long, default_value = "billing,technical,sales,other")]
    pub labels: String,

    /// Default choice question instruction for `/` when --schema is not given
    #[arg(
        short,
        long,
        default_value = "Classify the topic or category of this text"
    )]
    pub instruction: String,

    /// Host or IP address to bind (default: 127.0.0.1). Non-loopback binds require an API key in
    /// the environment variable named by --api-key-env
    #[arg(long, default_value = "127.0.0.1", conflicts_with = "bind")]
    pub host: String,

    /// TCP port to listen on (0 picks an ephemeral port)
    #[arg(long, default_value_t = 8080, conflicts_with = "bind")]
    pub port: u16,

    /// Combined HOST:PORT bind address (e.g. 127.0.0.1:8080 or 127.0.0.1:0)
    #[arg(long, value_name = "ADDR", conflicts_with_all = ["host", "port"])]
    pub bind: Option<String>,

    /// Environment variable NAME holding the Bearer API key (never pass the key itself as a flag).
    /// Required when binding any non-loopback address; also enforced on loopback if set
    #[arg(long, value_name = "ENV_VAR", default_value = "LEMMATA_SERVE_API_KEY")]
    pub api_key_env: String,

    /// Additional allowed Host header values (for reverse proxies or custom hostnames)
    #[arg(long = "allow-host", value_name = "HOST[:PORT]")]
    pub allow_hosts: Vec<String>,

    /// Maximum number of concurrent HTTP connections (excess requests receive 503)
    #[arg(
        long,
        default_value_t = 8,
        value_parser = clap::value_parser!(u32).range(1..=128)
    )]
    pub max_concurrency: u32,

    /// Maximum HTTP request body size in bytes (excess bodies receive 413)
    #[arg(
        long,
        default_value_t = 1_048_576,
        value_parser = clap::value_parser!(u64).range(1024..=16_777_216)
    )]
    pub max_body_bytes: u64,

    /// Request read and write deadline in seconds (slow clients receive 408)
    #[arg(
        long,
        default_value_t = 30,
        value_parser = clap::value_parser!(u64).range(1..=600)
    )]
    pub timeout_secs: u64,
}
