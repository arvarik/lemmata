use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fmt;

use super::schema::{DecisionAnswer, DecisionResult, Question};

/// Available System 1 decision model checkpoints and comparison baselines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Checkpoint {
    /// ModernBERT-large backbone (421M params, 512 context). Root repo checkpoint.
    /// Best for English text classification, email triage, and guardrails.
    #[serde(rename = "convaiinnovations/laya")]
    English,

    /// mmBERT-base backbone (322M params, 1024 up to 8k context).
    /// Supports 100+ languages, ~2.2x faster inference.
    #[serde(rename = "convaiinnovations/laya-multilingual")]
    Multilingual,

    /// ModernBERT-large backbone (421M params, 1024 context).
    /// Specialized and fine-tuned for typed-decisions enterprise workflows.
    #[serde(rename = "convaiinnovations/laya-typed-decisions")]
    TypedDecisions,

    /// Laya `<0.5ms` script-aware router that inspects Unicode blocks to route
    /// non-Latin/multilingual inputs to `Multilingual` and ASCII/English to `English`.
    #[serde(rename = "convaiinnovations/laya-router")]
    AutoRoute,

    /// ModernBERT-large Zero-Shot v2.0 NLI cross-encoder (395M params, 8192 context).
    #[serde(rename = "MoritzLaurer/ModernBERT-large-zeroshot-v2.0")]
    ModernBertZeroShot,

    /// DeBERTa-v3-large Zero-Shot v2.0 NLI cross-encoder (435M params, 512 context).
    #[serde(rename = "MoritzLaurer/deberta-v3-large-zeroshot-v2.0")]
    DebertaV3ZeroShot,

    /// EuroBERT-210m multilingual bidirectional Llama-style encoder (210M params, 8192 context).
    #[serde(rename = "EuroBERT/EuroBERT-210m")]
    EuroBert,

    /// NeoBERT next-gen SwiGLU + RoPE representation encoder (250M params, 4096 context).
    #[serde(rename = "chandar-lab/NeoBERT")]
    NeoBert,

    /// Zero-shot NLI encoder baseline for System 1 comparison.
    #[serde(rename = "tasksource/ModernBERT-large-nli")]
    ModernBertNli,

    /// MiniLMv2-L6 NLI cross-encoder, a small RoBERTa (82M params, 512 context), and the family
    /// of every BERT, RoBERTa, XLM-R, ELECTRA and DistilBERT model: one module runs them all.
    #[serde(rename = "cross-encoder/nli-MiniLM2-L6-H768")]
    MiniLmNli,

    /// A model on a server, which `ModelSpec::remote` names. It has no weights here, so a command
    /// that needs them fails instead of using another model's.
    #[serde(rename = "remote")]
    Remote,
}

impl Checkpoint {
    pub fn repo_id(&self) -> &'static str {
        match self {
            Self::English => "convaiinnovations/laya",
            Self::Multilingual => "convaiinnovations/laya-multilingual",
            Self::TypedDecisions => "convaiinnovations/laya-typed-decisions",
            Self::AutoRoute => "convaiinnovations/laya-router",
            Self::ModernBertZeroShot => "MoritzLaurer/ModernBERT-large-zeroshot-v2.0",
            Self::DebertaV3ZeroShot => "MoritzLaurer/deberta-v3-large-zeroshot-v2.0",
            Self::EuroBert => "EuroBERT/EuroBERT-210m",
            Self::NeoBert => "chandar-lab/NeoBERT",
            Self::ModernBertNli => "tasksource/ModernBERT-large-nli",
            Self::MiniLmNli => "cross-encoder/nli-MiniLM2-L6-H768",
            Self::Remote => "remote",
        }
    }

    pub fn short_name(&self) -> &'static str {
        match self {
            Self::English => "laya-en",
            Self::Multilingual => "laya-multi",
            Self::TypedDecisions => "laya-typed",
            Self::AutoRoute => "laya-route",
            Self::ModernBertZeroShot => "modernbert-zs",
            Self::DebertaV3ZeroShot => "deberta-v3-zs",
            Self::EuroBert => "eurobert-210m",
            Self::NeoBert => "neobert-250m",
            Self::ModernBertNli => "modernbert-nli",
            Self::MiniLmNli => "minilm-nli",
            Self::Remote => "remote",
        }
    }

    pub fn backbone(&self) -> &'static str {
        match self {
            Self::English | Self::TypedDecisions => "ModernBERT-large",
            Self::Multilingual => "mmBERT-base",
            Self::AutoRoute => "ModernBERT-large + mmBERT-base",
            Self::ModernBertZeroShot | Self::ModernBertNli => "ModernBERT-large (NLI)",
            Self::DebertaV3ZeroShot => "DeBERTa-v3-large (NLI)",
            Self::EuroBert => "EuroBERT-210m (RoPE/SwiGLU)",
            Self::NeoBert => "NeoBERT-250M (RoPE/SwiGLU)",
            Self::MiniLmNli => "MiniLMv2-L6 (NLI)",
            Self::Remote => "on a server",
        }
    }

    pub fn param_count(&self) -> &'static str {
        match self {
            Self::English | Self::TypedDecisions => "421M",
            Self::Multilingual => "322M",
            Self::AutoRoute => "421M/322M",
            Self::ModernBertZeroShot | Self::ModernBertNli => "395M",
            Self::DebertaV3ZeroShot => "435M",
            Self::EuroBert => "210M",
            Self::NeoBert => "250M",
            Self::MiniLmNli => "82M",
            Self::Remote => "?",
        }
    }

    pub fn context_window(&self) -> usize {
        match self {
            Self::English | Self::ModernBertNli | Self::DebertaV3ZeroShot | Self::MiniLmNli => 512,
            Self::Multilingual | Self::TypedDecisions | Self::AutoRoute => 1024,
            Self::NeoBert => 4096,
            Self::ModernBertZeroShot | Self::EuroBert | Self::Remote => 8192,
        }
    }

    /// `model_type` in the checkpoint's config.json (Laya's root config.json says `laya`). A
    /// directory's family is detected from it, so the two agree for every model lemmata loads,
    /// except in the `MiniLmNli` family, which holds five types.
    pub fn model_type(&self) -> &'static str {
        match self {
            Self::English | Self::Multilingual | Self::TypedDecisions | Self::AutoRoute => "laya",
            Self::ModernBertZeroShot | Self::ModernBertNli => "modernbert",
            Self::DebertaV3ZeroShot => "deberta-v2",
            Self::EuroBert => "eurobert",
            Self::NeoBert => "neobert",
            Self::MiniLmNli => "roberta",
            Self::Remote => "remote",
        }
    }

    pub fn head_budget(&self) -> usize {
        match self {
            Self::English => 192,
            Self::Multilingual
            | Self::TypedDecisions
            | Self::AutoRoute
            | Self::DebertaV3ZeroShot
            | Self::EuroBert
            | Self::NeoBert
            | Self::MiniLmNli
            | Self::Remote => 256,
            Self::ModernBertZeroShot => 512,
            Self::ModernBertNli => 128,
        }
    }

    pub fn local_subdir(&self) -> &'static str {
        match self {
            Self::Multilingual => "multilingual",
            Self::TypedDecisions => "typed-decisions",
            _ => "",
        }
    }

    /// Where a model home keeps this checkpoint. Not a folder of its Hub repo.
    pub fn home_subdir(&self) -> &'static str {
        match self {
            Self::English | Self::AutoRoute => "laya",
            Self::Multilingual => "laya/multilingual",
            Self::TypedDecisions => "laya/typed-decisions",
            Self::ModernBertZeroShot => "modernbert-zeroshot",
            Self::ModernBertNli => "modernbert-nli",
            Self::DebertaV3ZeroShot => "deberta-v3",
            Self::EuroBert => "eurobert",
            Self::NeoBert => "neobert",
            Self::MiniLmNli => "minilm-nli",
            // It has no files. The path is absolute, so that no folder of a model home, with its
            // calibration or training manifest, is taken for the one of a server's model.
            Self::Remote => "/nonexistent",
        }
    }

    /// The directory with this checkpoint's weights and configs, or where a download puts them
    /// (see [`super::home::checkpoint_dir`]).
    pub fn local_dir(&self) -> std::path::PathBuf {
        super::home::checkpoint_dir(self.home_subdir())
    }

    /// Per-qtype temperatures `[choice, score, noul]` from `rl_agent_config.json` or model profile.
    pub fn default_temperatures(&self) -> [f64; 3] {
        match self {
            Self::English | Self::AutoRoute => {
                [1.6369030475616455, 1.2514300346374512, 1.983399510383606]
            }
            Self::Multilingual => [1.0, 1.0, 1.0],
            Self::TypedDecisions => [1.0148024559020996, 1.0374259948730469, 1.0575125217437744],
            // No fitted temperatures exist for the NLI and MLM baselines. T = 1 matches the
            // transformers zero-shot pipeline and leaves MLM log-probabilities unscaled.
            Self::ModernBertZeroShot
            | Self::DebertaV3ZeroShot
            | Self::ModernBertNli
            | Self::EuroBert
            | Self::NeoBert
            | Self::MiniLmNli
            | Self::Remote => [1.0, 1.0, 1.0],
        }
    }

    /// Per-option-cardinality temperature buckets from `rl_agent_config.json`.
    pub fn default_temperature_by_options(&self) -> HashMap<String, f64> {
        match self {
            Self::English | Self::TypedDecisions | Self::AutoRoute => HashMap::from([
                ("choice:2".into(), 1.9063563346862793),
                ("choice:3-5".into(), 1.7601518630981445),
                ("choice:6-10".into(), 1.0000158548355103),
                ("choice:11+".into(), 0.10058280825614929),
                ("score:3-5".into(), 1.2514300346374512),
                ("noul:2".into(), 1.983399510383606),
            ]),
            Self::Multilingual
            | Self::ModernBertNli
            | Self::ModernBertZeroShot
            | Self::DebertaV3ZeroShot
            | Self::EuroBert
            | Self::NeoBert
            | Self::MiniLmNli
            | Self::Remote => HashMap::new(),
        }
    }

    /// Sub-0.5ms Unicode block & lexical inspector routing non-Latin/multilingual text to `Multilingual`
    /// and English/ASCII text to `English`.
    pub fn detect_script_route(text: &str) -> (Checkpoint, &'static str) {
        let mut ext_latin = 0usize;
        let mut alpha = 0usize;
        for ch in text.chars() {
            let u = ch as u32;
            match u {
                0x4E00..=0x9FFF | 0x3400..=0x4DBF => return (Self::Multilingual, "cjk"),
                0x3040..=0x30FF => return (Self::Multilingual, "hiragana_katakana"),
                0xAC00..=0xD7AF | 0x1100..=0x11FF => return (Self::Multilingual, "hangul"),
                0x0900..=0x097F => return (Self::Multilingual, "devanagari"),
                0x0600..=0x06FF => return (Self::Multilingual, "arabic"),
                0x0400..=0x04FF => return (Self::Multilingual, "cyrillic"),
                0x1780..=0x17FF => return (Self::Multilingual, "khmer"),
                0x0E00..=0x0E7F => return (Self::Multilingual, "thai"),
                0x0590..=0x05FF => return (Self::Multilingual, "hebrew"),
                0x0370..=0x03FF => return (Self::Multilingual, "greek"),
                0x00C0..=0x024F | 0x1E00..=0x1EFF => {
                    ext_latin += 1;
                    alpha += 1;
                }
                _ if ch.is_ascii_alphabetic() => alpha += 1,
                _ => {}
            }
        }
        if ext_latin >= 2 || (alpha > 0 && (ext_latin as f64 / alpha as f64) > 0.03) {
            return (Self::Multilingual, "latin_extended");
        }
        let lower = text.to_lowercase();
        let eu_markers = [
            "reembolso",
            "factura",
            "necesito",
            "gracias",
            "remboursement",
            "facture",
            "bonjour",
            "merci",
            "rechnung",
            "fehler",
            "bitte",
            "absturz",
        ];
        if eu_markers.iter().filter(|&&m| lower.contains(m)).count() >= 2 {
            return (Self::Multilingual, "latin_extended");
        }
        (Self::English, "ascii_latin")
    }

    pub fn laya_checkpoints() -> &'static [Checkpoint] {
        &[Self::English, Self::Multilingual, Self::TypedDecisions]
    }

    /// All concrete downloadable checkpoints (excluding the virtual `AutoRoute` dispatcher).
    pub fn downloadable_checkpoints() -> &'static [Checkpoint] {
        &[
            Self::English,
            Self::Multilingual,
            Self::TypedDecisions,
            Self::ModernBertZeroShot,
            Self::DebertaV3ZeroShot,
            Self::ModernBertNli,
            Self::EuroBert,
            Self::NeoBert,
            Self::MiniLmNli,
        ]
    }

    pub fn all() -> &'static [Checkpoint] {
        &[
            Self::English,
            Self::Multilingual,
            Self::TypedDecisions,
            Self::AutoRoute,
            Self::ModernBertZeroShot,
            Self::DebertaV3ZeroShot,
            Self::EuroBert,
            Self::NeoBert,
            Self::ModernBertNli,
            Self::MiniLmNli,
        ]
    }
}

impl fmt::Display for Checkpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.repo_id())
    }
}

impl std::str::FromStr for Checkpoint {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().trim() {
            "english" | "laya" | "laya-en" | "convaiinnovations/laya" | "default" => {
                Ok(Self::English)
            }
            "multilingual"
            | "multi"
            | "laya-multi"
            | "laya-multilingual"
            | "convaiinnovations/laya-multilingual" => Ok(Self::Multilingual),
            "typed-decisions"
            | "typed"
            | "laya-typed"
            | "laya-typed-decisions"
            | "convaiinnovations/laya-typed-decisions" => Ok(Self::TypedDecisions),
            "route"
            | "auto"
            | "auto-route"
            | "auto-best"
            | "autobest"
            | "meta-router"
            | "meta_router"
            | "router"
            | "laya-route"
            | "laya-router"
            | "convaiinnovations/laya-router" => Ok(Self::AutoRoute),
            "modernbert-zeroshot"
            | "modernbert-zs"
            | "modernbert"
            | "modernbert-large-zeroshot"
            | "moritzlaurer/modernbert-large-zeroshot-v2.0" => Ok(Self::ModernBertZeroShot),
            "deberta-v3"
            | "deberta"
            | "deberta-zs"
            | "deberta-v3-zs"
            | "deberta-zeroshot"
            | "deberta-v3-zeroshot"
            | "moritzlaurer/deberta-v3-large-zeroshot-v2.0" => Ok(Self::DebertaV3ZeroShot),
            "eurobert" | "eurobert-210m" | "eurobert/eurobert-210m" => Ok(Self::EuroBert),
            "neobert" | "neobert-250m" | "chandar-lab/neobert" => Ok(Self::NeoBert),
            "modernbert-nli"
            | "nli"
            | "modernbert-large-nli"
            | "tasksource/modernbert-large-nli" => Ok(Self::ModernBertNli),
            "minilm-nli" | "cross-encoder/nli-minilm2-l6-h768" => Ok(Self::MiniLmNli),
            other => Err(format!(
                "Unknown checkpoint '{}'. Options: english, multilingual, typed-decisions, route, modernbert-zeroshot, deberta-v3, eurobert, neobert, modernbert-nli, minilm-nli",
                other
            )),
        }
    }
}

/// Pluggable trait for System 1 non-autoregressive decision models.
pub trait DecisionModel: Send + Sync {
    fn model_id(&self) -> &str;
    fn checkpoint(&self) -> Checkpoint;
    fn classify(
        &self,
        state: &serde_json::Value,
        questions: &BTreeMap<String, Question>,
    ) -> anyhow::Result<DecisionResult>;

    fn classify_single(
        &self,
        state_text: &str,
        question: &Question,
    ) -> anyhow::Result<DecisionAnswer> {
        let mut map = BTreeMap::new();
        map.insert("single".to_string(), question.clone());
        let mut res = self.classify(&serde_json::Value::String(state_text.to_string()), &map)?;
        res.answers
            .remove("single")
            .ok_or_else(|| anyhow::anyhow!("Failed to extract decision answer"))
    }
}

#[cfg(test)]
mod tests {
    use super::Checkpoint;

    // Manifests and ledgers record `short_name`, and `-c` refused some of them.
    #[test]
    fn every_name_of_a_checkpoint_selects_it() {
        for ckpt in Checkpoint::all() {
            for name in [ckpt.short_name(), ckpt.repo_id()] {
                assert_eq!(name.parse(), Ok(*ckpt), "{name}");
            }
        }
    }
}
