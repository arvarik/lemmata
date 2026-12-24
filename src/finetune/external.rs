//! Fine-tuning bases that `train.py` cannot train, decision models of 4B to 27B parameters, with
//! Axolotl, NVIDIA NeMo AutoModel, or a command of your own.
//!
//! [`prepare_external`] writes a bundle as `prepare_bundle` does, but with `run_external.sh`, the
//! trainer's config, and rows in the trainer's format in place of `train.py`. The GPU host runs that
//! script and needs no lemmata. [`finish_external`] then makes what the script left in `artifacts/`
//! an artifact that `verify_artifact` checks like one of `train.py`'s, with the same leakage filter.
//!
//! Three rules hold here:
//! - A bundle with a test split is refused. Only `prepare_bundle` reads the locked test file, on
//!   your machine, for its leakage check.
//! - Text from your data, your command line, or the model repository is never part of a shell script
//!   or of a trainer's config.
//! - Code from a model repository runs only with `trust_remote_code`, and only under a trainer
//!   command of your own. `train.py` and both configs never run it.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;

use super::{
    BundleManifest, FinetuneMethod, PrepareOptions, PrepareReport, RunOutcome,
    canonical_json_string, dir_files_bytes_recursive, is_teacher_row, pack_bundle, position_limit,
    prepare_bundle, signals, verify_run, watch,
};
use crate::datasource::DataItem;
use crate::engine::eval::QuestionJudge;
use crate::engine::metrics::{
    parse_noul_ground_truth, parse_score_ground_truth, resolve_ground_truth_for_question,
};
use crate::engine::{TrainedInputsFilter, cache::replace_file};
use crate::model::adapter::AdapterConfig;
use crate::model::native::load_tokenizer;
use crate::model::{
    Checkpoint, HfRepo, ModelSpec, Question, QuestionType, TRAINING_MANIFEST_VERSION,
    TrainingManifest, home, inspect_safetensors, safetensors_header_sha256, sha256_file,
};
use crate::ui::clean;
use crate::ui::progress::{Dashboard, EventTail, JobState, ProgressMode};

/// Runs the trainer on the GPU host, and writes `artifacts/events.jsonl` from its log.
pub const LOG_BRIDGE_PY: &str = include_str!("templates/external_log_bridge.py");

/// `train.py` trains the bases below this size.
const TRAIN_PY_LIMIT: u64 = 3_000_000_000;

/// <https://github.com/axolotl-ai-cloud/axolotl/releases/tag/v0.22.0>
const AXOLOTL_VERSION: &str = "0.22.0";

/// <https://github.com/NVIDIA-NeMo/Automodel>, its main branch on 2026-12-23. The Nemotron Decision
/// recipe is not in a release yet: the last one, 0.7.0, does not have it.
const NEMO_COMMIT: &str = "0000353103d5d63d19687a0b84f0410dd8ea277c";

/// The attention and MLP layers, as in NVIDIA's recipe. Axolotl's Qwen3.5 examples train the same
/// ones without `gate_proj`.
const LORA_TARGETS: [&str; 7] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
];

/// What trains a base.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Trainer {
    /// lemmata's own `train.py`.
    TrainPy,
    /// Axolotl, for T-Decision-1.
    Axolotl,
    /// NVIDIA NeMo AutoModel, for Nemotron 3.5 Decision.
    NemoAutomodel,
    /// The user's `--trainer-cmd`.
    Custom,
}

impl Trainer {
    pub fn name(self) -> &'static str {
        match self {
            Self::TrainPy => "train.py",
            Self::Axolotl => "Axolotl",
            Self::NemoAutomodel => "NVIDIA NeMo AutoModel",
            Self::Custom => "your --trainer-cmd",
        }
    }
}

/// What decides the trainer: facts from a base's own files, never its name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BaseFacts {
    /// `None` when neither the weight files nor the config say.
    pub parameters: Option<u64>,
    /// `architectures[0]` of `config.json`.
    pub architecture: String,
    pub model_type: String,
    /// The repository has Python code of its own (`auto_map`) that loading the model would run.
    pub remote_code: bool,
}

impl BaseFacts {
    /// Read `config.json` in `dir`, and what the safetensors index or a single weight file says of
    /// the weights. A sharded base does not need its weights here.
    pub fn read(dir: &Path) -> Result<Self> {
        Self::from_files(
            |name| read_json(&dir.join(name)),
            || {
                let weights = inspect_safetensors(&dir.join("model.safetensors")).ok()?;
                Some(weights.total_parameters as f64)
            },
        )
    }

    /// The same for a base that is not in a directory: `file` reads one of its JSON files, and
    /// `weights` counts the parameters of a single weight file.
    pub fn from_files(
        file: impl Fn(&str) -> Result<Value>,
        weights: impl Fn() -> Option<f64>,
    ) -> Result<Self> {
        let config = file("config.json")?;
        let text = match &config["text_config"] {
            Value::Object(_) => &config["text_config"],
            _ => &config,
        };
        let tokenizer = file("tokenizer_config.json").unwrap_or_default();
        let index = file("model.safetensors.index.json").unwrap_or_default();
        let index = &index["metadata"];
        let bytes_each = [&config["dtype"], &config["torch_dtype"], &text["dtype"]]
            .into_iter()
            .find_map(|dtype| match dtype.as_str()? {
                "bfloat16" | "float16" => Some(2.0),
                "float32" => Some(4.0),
                _ => None,
            });
        let parameters = index["total_parameters"]
            .as_f64()
            .or_else(|| Some(index["total_size"].as_f64()? / bytes_each?))
            .or_else(weights)
            .or_else(|| parameters_from_shape(text));
        let string = |v: &Value| v.as_str().unwrap_or_default().to_string();
        Ok(Self {
            parameters: parameters.map(|n| n as u64),
            architecture: string(&config["architectures"][0]),
            model_type: string(&config["model_type"]),
            remote_code: !config["auto_map"].is_null() || !tokenizer["auto_map"].is_null(),
        })
    }
}

/// The embedding, attention, and gated MLP weights of a transformer with this config. The rest
/// (norms, biases, a vision tower) is small next to them.
fn parameters_from_shape(config: &Value) -> Option<f64> {
    let get = |key: &str| config[key].as_f64();
    let hidden = get("hidden_size")?;
    let heads = get("num_attention_heads")?;
    let head = get("head_dim").unwrap_or(hidden / heads);
    let kv_heads = get("num_key_value_heads").unwrap_or(heads);
    let attention = 2.0 * hidden * head * (heads + kv_heads);
    let mlp = 3.0 * hidden * get("intermediate_size")?;
    Some(get("vocab_size")? * hidden + get("num_hidden_layers")? * (attention + mlp))
}

/// Which trainer trains `base`. A `--trainer-cmd` always wins.
pub fn choose_trainer(base: &BaseFacts, trainer_cmd: Option<&str>) -> Result<Trainer> {
    if trainer_cmd.is_some() {
        return Ok(Trainer::Custom);
    }
    match (base.parameters, base.architecture.as_str()) {
        (Some(n), _) if n < TRAIN_PY_LIMIT => return Ok(Trainer::TrainPy),
        // NeMo AutoModel has its own class for this model, so the repository's code is not needed.
        (Some(_), "NemotronForDecision") if base.model_type == "ministral3" => {
            return Ok(Trainer::NemoAutomodel);
        }
        (Some(_), "Qwen3_5ForConditionalGeneration")
            if base.model_type == "qwen3_5" && !base.remote_code =>
        {
            return Ok(Trainer::Axolotl);
        }
        _ => {}
    }
    let size = match base.parameters {
        Some(n) => format!("{:.1}B parameters", n as f64 / 1e9),
        None => "a size that its files do not say".to_string(),
    };
    let code = if base.remote_code {
        " This model also needs Python code from its own repository, which lemmata never runs by itself: read that code first, and add --trust-remote-code if you trust it."
    } else {
        ""
    };
    bail!(
        "No trainer for this base: {} ({}) with {size}. train.py trains bases below {}B parameters, Axolotl trains T-Decision-1, and NeMo AutoModel trains Nemotron 3.5 Decision. Give a trainer of your own with --trainer-cmd.{code}",
        base.architecture,
        base.model_type,
        TRAIN_PY_LIMIT / 1_000_000_000
    )
}

/// [`choose_trainer`] for a `--checkpoint` argument. An `hf:` base must be downloaded first. Of a
/// sharded one, only the config and the tokenizer are needed here.
pub fn trainer_for(checkpoint: &str, trainer_cmd: Option<&str>) -> Result<Trainer> {
    let Some(hf) = HfRepo::parse(checkpoint)? else {
        if trainer_cmd.is_some() {
            bail!("--trainer-cmd needs a base named hf:<org>/<repo>, not '{checkpoint}'");
        }
        return Ok(Trainer::TrainPy);
    };
    let dir = hf.local_dir();
    if !dir.join("config.json").exists() {
        hf.verify_download(&dir)?; // its error says how to download the base
    }
    choose_trainer(&BaseFacts::read(&dir)?, trainer_cmd)
}

/// [`PrepareOptions::model`] for a base that lemmata cannot run itself. `prepare_bundle` wants a
/// family, so this names one, and [`prepare_external`] replaces all that comes from it.
pub fn base_spec(hf: &HfRepo) -> ModelSpec {
    ModelSpec {
        model_dir: Some(hf.local_dir()),
        ..Checkpoint::EuroBert.into()
    }
}

/// The options that only an external trainer has.
#[derive(Debug, Clone, Default)]
pub struct ExternalOptions {
    /// `--trainer-cmd`: a shell command that trains, in place of Axolotl or NeMo AutoModel.
    pub trainer_cmd: Option<String>,
    /// `--qlora`: train on 4-bit base weights.
    pub qlora: bool,
    /// `--trust-remote-code`: the trainer command may run the model repository's Python code.
    pub trust_remote_code: bool,
}

/// `external.json`: what `run_external.sh`, the log bridge, and [`finish_external`] read.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalRun {
    pub run_id: String,
    pub trainer: Trainer,
    /// Axolotl's release, or NeMo AutoModel's commit.
    pub version: Option<String>,
    pub trainer_cmd: Option<String>,
    pub trust_remote_code: bool,
    pub base_repo: String,
    /// The commit that the GPU host downloads.
    pub base_revision: String,
    /// The GPUs that the config is written for, and an AWS instance type that has them.
    pub gpus: Option<usize>,
    pub instance: Option<String>,
    /// What the log bridge knows of the steps before the trainer prints it.
    pub total_steps: Option<u64>,
    pub logging_steps: Option<u64>,
}

/// Write the bundle for an external trainer: `prepare_bundle` with all its checks, and then the
/// trainer's files in place of `train.py`. `opts.model` comes from [`base_spec`].
pub fn prepare_external(opts: &PrepareOptions, ext: &ExternalOptions) -> Result<PrepareReport> {
    let hf = opts
        .hf
        .as_ref()
        .ok_or_else(|| anyhow!("An external trainer needs a base named hf:<org>/<repo>"))?;
    let base_dir = opts.model.base_weights_dir();
    let base = BaseFacts::read(&base_dir)?;
    let trainer = choose_trainer(&base, ext.trainer_cmd.as_deref())?;
    if trainer == Trainer::TrainPy {
        bail!("{hf} is small enough for train.py, so it needs no external trainer");
    }
    if base.remote_code && trainer == Trainer::Custom && !ext.trust_remote_code {
        bail!(
            "{hf} has Python code in its own repository (`auto_map` in its config). A trainer that loads this model runs that code, and the code can do all that you can do on the GPU host. Read the repository's .py files, and pass --trust-remote-code if you trust them. Then train on a host that holds no cloud credentials and no other data."
        );
    }
    // The record in that folder names the commit, and the Hub also serves the commits of pull
    // requests, which everyone can open.
    if ext.trust_remote_code && trainer == Trainer::Custom && home::is_unnamed(&base_dir) {
        bail!(
            "The GPU host would run the Python code of {hf} at the commit that {} names, and the current folder can be the project of someone else. If you trust that copy, pass `--models-dir models`. If not, pass `--models-dir` with the folder of your own copy.",
            base_dir.display()
        );
    }
    check_options(opts, ext, trainer)?;

    let max_len = opts
        .max_len
        .unwrap_or_else(|| position_limit(&base_dir).unwrap_or(8192).min(8192));
    let mut report = prepare_bundle(&PrepareOptions {
        direct_head: true,
        max_len: Some(max_len),
        create_tar: false, // most files of this bundle come below
        ..opts.clone()
    })?;
    // The option-head budget is the one of `base_spec`'s family. These models have none.
    report.warnings.retain(|w| !w.contains("head budget"));
    let bundle = report.bundle_dir.clone();
    // These go before anything here can fail, so that nobody starts the wrong trainer.
    std::fs::remove_file(bundle.join("train.py"))?;
    clear(&bundle)?;
    let rows_dir = bundle.join("external");
    let mut manifest = open_bundle(&bundle)?;
    let Some(revision) = manifest.base_model["hf_revision"].as_str() else {
        bail!(
            "{} does not say which commit of {hf} it holds, and the GPU host must train the same one. Run `lemmata models download {hf}` again.",
            base_dir.display()
        );
    };

    let mut run = ExternalRun {
        run_id: String::new(),
        trainer,
        version: match trainer {
            Trainer::Axolotl => Some(AXOLOTL_VERSION.to_string()),
            Trainer::NemoAutomodel => Some(NEMO_COMMIT.to_string()),
            _ => None,
        },
        trainer_cmd: ext.trainer_cmd.clone(),
        trust_remote_code: ext.trust_remote_code && trainer == Trainer::Custom,
        base_repo: hf.repo_id(),
        base_revision: revision.to_string(),
        gpus: None,
        instance: None,
        total_steps: None,
        logging_steps: None,
    };
    let questions = crate::load_questions_from_file(&bundle.join("schema.json")).context(
        "Only train.py trains rank, span, and extract questions, and this base has another trainer",
    )?;
    if trainer == Trainer::Custom {
        // These are defaults of `base_spec`'s family, and your command has its own.
        manifest.method["target_modules"] = json!([]);
        manifest.method["modules_to_save"] = json!([]);
        manifest.hyperparameters["lr_lora"] = json!(opts.lr);
        manifest.hyperparameters["lr_head"] = json!(opts.lr_head);
    } else {
        std::fs::create_dir_all(&rows_dir)?;
        let tokenizer = load_tokenizer(&base_dir.join("tokenizer.json"))?;
        let tdecision = match trainer {
            Trainer::Axolotl => Some(TDecision::load(
                &base_dir,
                &tokenizer,
                &mut report.warnings,
            )?),
            _ => None,
        };
        let mut rows = |split| {
            let tdecision = tdecision.as_ref();
            let rows = convert(&bundle, split, &questions, &tokenizer, tdecision, max_len)?;
            report.warnings.extend(rows.warnings(split, trainer));
            anyhow::Ok(rows)
        };
        let (train, val) = (rows("train")?, rows("val")?);
        let longest = train.longest.max(val.longest);
        let parameters = base.parameters.unwrap_or(u64::MAX);
        let host = host_for(parameters, trainer, ext.qlora, longest)?;
        let recipe = match trainer {
            Trainer::Axolotl => axolotl_recipe(opts, ext.qlora, max_len, &host, longest),
            _ => nemo_recipe(opts, max_len, train.decisions),
        };
        std::fs::write(
            rows_dir.join("config.yaml"),
            format!(
                "# lemmata wrote this for {} {}. Every value is a fixed name or a number.\n{}",
                trainer.name(),
                run.version.as_deref().unwrap_or_default(),
                to_yaml(&recipe.config)
            ),
        )?;
        report.warnings.push(recipe.note.to_string());
        run.gpus = Some(host.gpus);
        run.instance = Some(host.instance.to_string());
        run.total_steps = recipe.config["train"]["max_steps"].as_u64();
        run.logging_steps = recipe.config["logging_steps"].as_u64();
        manifest.hyperparameters = json!({
            "seed": opts.seed,
            "epochs": opts.epochs,
            "batch_size": recipe.batch_size,
            "grad_accum": recipe.grad_accum,
            "lr_lora": recipe.lr,
            "weight_decay": 0.0,
            "warmup_ratio": recipe.warmup_ratio,
            "label_smoothing": recipe.label_smoothing,
            "class_weights": "none",
        });
        manifest.method = json!({
            "mode": if ext.qlora { "qlora" } else { "lora" },
            "peft_type": "LORA",
            "r": opts.rank,
            "lora_alpha": opts.alpha,
            "use_rslora": false,
            "use_dora": false,
            "lora_dropout": opts.lora_dropout,
            "target_modules": LORA_TARGETS,
            "modules_to_save": [],
        });
    }
    manifest.chunking = Value::Null; // these trainers read each text whole
    manifest.base_model["paradigm"] = "external".into();
    manifest.base_model["model_type"] = base.model_type.into();
    manifest.base_model["local_base_header_sha256"] = Value::Null;
    manifest.base_model["head_max_len"] = Value::Null;

    // Two runs that differ in the data, the schema, or a setting never share an id.
    let digest = Sha256::digest(canonical_json_string(&json!([run, manifest]))?);
    let hex: String = digest.iter().take(4).map(|b| format!("{b:02x}")).collect();
    let name = report
        .run_id
        .rsplit_once('_')
        .map_or("ft", |(name, _)| name);
    run.run_id = format!("{name}_{hex}");
    manifest.run_id = run.run_id.clone();

    write_json(&bundle.join("bundle_manifest.json"), &manifest)?;
    write_json(&bundle.join("external.json"), &run)?;
    std::fs::write(bundle.join("RUN.md"), run_md(&run))?;
    std::fs::write(bundle.join("external_log_bridge.py"), LOG_BRIDGE_PY)?;
    std::fs::write(bundle.join("run_external.sh"), RUN_EXTERNAL_SH)?;
    report.run_id = run.run_id;
    report.paradigm = "external".to_string();
    report.method = manifest.method["mode"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    report.bundle_bytes = dir_files_bytes_recursive(&bundle);
    if opts.create_tar {
        report.tar_path = Some(pack_bundle(&report.out_dir)?);
    }
    Ok(report)
}

/// Delete the files that only an external trainer's bundle has. A bundle directory can be used again.
pub(super) fn clear(bundle: &Path) -> Result<()> {
    for file in ["run_external.sh", "external.json", "external_log_bridge.py"] {
        if bundle.join(file).exists() {
            std::fs::remove_file(bundle.join(file))?;
        }
    }
    let rows = bundle.join("external");
    if rows.exists() {
        std::fs::remove_dir_all(rows)?;
    }
    Ok(())
}

/// Refuse what the external trainer has no equivalent of, before any work.
fn check_options(opts: &PrepareOptions, ext: &ExternalOptions, trainer: Trainer) -> Result<()> {
    let name = trainer.name();
    if let Some(flag) = opts.train_args.first() {
        bail!("{flag} is for train.py, and an external trainer trains this base. Leave it out.");
    }
    if trainer == Trainer::Custom {
        if ext.qlora {
            bail!("--qlora is for Axolotl: your --trainer-cmd decides how it loads the base");
        }
        return Ok(()); // the command finds the other options in bundle_manifest.json
    }
    let class_weights = !opts.class_weights.trim().eq_ignore_ascii_case("none");
    let not_lora = opts.method != FinetuneMethod::Lora;
    for (used, option) in [
        (not_lora, "--method dora or full"),
        (ext.qlora && trainer != Trainer::Axolotl, "--qlora"),
        (opts.lr_head.is_some(), "--lr-head"),
        (opts.multi_label, "--multi-label"),
        (class_weights, "--class-weights"),
        (
            !opts.taxonomy_depth_weights.is_empty(),
            "--taxonomy-depth-weights",
        ),
        (opts.focal_gamma > 0.0, "--focal-gamma"),
        (opts.rdrop_alpha > 0.0, "--rdrop-alpha"),
        (opts.grad_checkpointing == "off", "--grad-checkpointing off"),
    ] {
        if used {
            bail!(
                "{name} trains this base, and lemmata's config for it has no {option}. Leave the option out, or give a trainer of your own with --trainer-cmd."
            );
        }
    }
    if opts.alpha.fract() != 0.0 || !(1.0..=1e6).contains(&opts.alpha) {
        bail!(
            "{name} takes a whole number for --alpha, not {}",
            opts.alpha
        );
    }
    if opts.lr.is_some_and(|lr| !(lr.is_finite() && lr > 0.0)) {
        bail!("--lr must be > 0");
    }
    if !(0.0..1.0).contains(&opts.lora_dropout) || !(0.0..1.0).contains(&opts.label_smoothing) {
        bail!("--lora-dropout and --label-smoothing must be at least 0 and below 1");
    }
    if opts.seed > u64::from(u32::MAX) {
        bail!("{name} takes a --seed of at most {}", u32::MAX);
    }
    Ok(())
}

/// The bundle's manifest, once its files are the ones that `prepare` wrote and none is a test split.
fn open_bundle(bundle: &Path) -> Result<BundleManifest> {
    for test in ["data/test.jsonl", "test.jsonl"] {
        if bundle.join(test).exists() {
            bail!(
                "{} holds {test}, and a test split must never be near training. Delete it, and prepare the bundle again.",
                bundle.display()
            );
        }
    }
    let path = bundle.join("bundle_manifest.json");
    let manifest: BundleManifest = serde_json::from_value(read_json(&path)?)
        .with_context(|| format!("{} is not a bundle manifest", path.display()))?;
    for (split, entry) in &manifest.splits {
        if !matches!(split.as_str(), "train" | "val" | "cal") {
            bail!(
                "{} names a '{split}' split: only train, val, and cal are for training",
                path.display()
            );
        }
        let sha256 = sha256_file(&split_path(bundle, split))?;
        if Some(&sha256) == manifest.expected_test_file_sha256.as_ref() {
            bail!("data/{split}.jsonl is the locked test split, so nothing may train on it");
        }
        if sha256 != entry.file_sha256 {
            bail!("data/{split}.jsonl changed after `prepare` wrote it: prepare the bundle again");
        }
    }
    Ok(manifest)
}

fn split_path(bundle: &Path, split: &str) -> PathBuf {
    bundle.join("data").join(format!("{split}.jsonl"))
}

/// Call `each` on every row of a split, one at a time: a split can be larger than the memory.
fn for_each_row(path: &Path, mut each: impl FnMut(DataItem) -> Result<()>) -> Result<()> {
    let file = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
    for (n, line) in BufReader::new(file).lines().enumerate() {
        let item = serde_json::from_str(&line?)
            .with_context(|| format!("{}: line {} is not a row", path.display(), n + 1))?;
        each(item)?;
    }
    Ok(())
}

/// What [`convert`] wrote for one split.
#[derive(Default)]
struct Converted {
    /// Questions with an answer. One epoch reads each once.
    decisions: usize,
    /// The tokens of the longest prompt. For NeMo AutoModel, of the longest text alone.
    longest: usize,
    /// Answers that name no option of their question. `train.py` leaves them out too.
    unusable: usize,
    teacher_rows: usize,
}

impl Converted {
    fn warnings(&self, split: &str, trainer: Trainer) -> Vec<String> {
        let mut out = Vec::new();
        if self.unusable > 0 {
            out.push(format!(
                "{} answers in {split}.jsonl name no option of their question, so they are not trained on",
                self.unusable
            ));
        }
        if self.teacher_rows > 0 {
            out.push(format!(
                "{} teacher-labelled rows count as much as gold rows: {} has no --teacher-weight and no distillation",
                self.teacher_rows,
                trainer.name()
            ));
        }
        out
    }
}

/// Write the labelled rows of `split` in the trainer's format to `external/<split>.jsonl`: token
/// rows for Axolotl (`tdecision`), or SystemOne records for NeMo AutoModel.
fn convert(
    bundle: &Path,
    split: &str,
    questions: &BTreeMap<String, Question>,
    tokenizer: &Tokenizer,
    tdecision: Option<&TDecision>,
    max_len: usize,
) -> Result<Converted> {
    let most = tdecision.map_or(256, |t| t.codes.len());
    let mut asked = BTreeMap::new();
    for (qid, q) in questions {
        let criteria = vendor_criteria(q);
        let options = vendor_options(q.qtype, &criteria);
        // Fewer options than lemmata has: two had one name, and labels would point at the wrong one.
        let named = options.len() == q.render_options().len()
            && options.iter().all(|(id, _)| !id.is_empty());
        if !named || !(2..=most).contains(&options.len()) {
            bail!(
                "Question '{qid}' needs 2 to {most} options, each with a name of its own, to train this base"
            );
        }
        asked.insert(qid.as_str(), (q, criteria, options));
    }

    let mut done = Converted::default();
    let mut too_long: Vec<String> = Vec::new();
    let path = bundle.join("external").join(format!("{split}.jsonl"));
    let mut out = BufWriter::new(File::create(&path)?);
    for_each_row(&split_path(bundle, split), |item| {
        if item.state_text().trim().is_empty() {
            return Ok(()); // train.py leaves these out too
        }
        // The text itself, not the wrapper of a plain text row.
        let state = match &item.state {
            Value::Object(map) if map.len() == 1 => match map.get("text") {
                Some(text @ Value::String(_)) => text,
                _ => &item.state,
            },
            state => state,
        };
        let mut answers = Vec::new();
        for (qid, (q, _, options)) in &asked {
            let truth = item.ground_truth.as_ref();
            let truth = resolve_ground_truth_for_question(truth, qid, q, asked.len());
            let Some(truth) = truth.filter(|t| !t.is_null()) else {
                continue;
            };
            match answer_index(q, options, truth) {
                Some(index) => answers.push((*qid, index)),
                None => done.unusable += 1,
            }
        }
        if answers.is_empty() {
            return Ok(());
        }

        let mut tokens = 0;
        if let Some(tdecision) = tdecision {
            for (qid, index) in &answers {
                let (q, _, options) = &asked[qid];
                let prompt = tdecision.prompt(state, &q.instructions, options)?;
                let prompt = encode(tokenizer, &prompt)?;
                tokens = tokens.max(prompt.len() + 1);
                writeln!(out, "{}", tdecision.row(prompt, *index))?;
            }
        } else {
            // The recipe leaves out a row with a picture, and tells one by this field. Python reads
            // the empty values as "no picture".
            let empty = [
                json!(null),
                json!(false),
                json!(0),
                json!(""),
                json!([]),
                json!({}),
            ];
            if state
                .get("image")
                .is_some_and(|image| !empty.contains(image))
            {
                bail!(
                    "{split}.jsonl, row {}: NeMo AutoModel takes the `image` field of a state for a picture, and leaves the row out. Give the field another name.",
                    item.id
                );
            }
            // The recipe counts the whole prompt, which is a little longer than its text. It leaves
            // out the few rows that only this misses, and `finish_external` reports them.
            tokens = encode(tokenizer, &canonical_json_string(state)?)?.len();
            let mut row = json!({
                // The recipe refuses a repeated id, and data can have one: this number is unique.
                "id": done.decisions,
                "state": state,
                "questions": {},
                "answers": {},
            });
            for (qid, index) in &answers {
                let (q, criteria, options) = &asked[qid];
                row["questions"][qid] =
                    json!({"type": q.qtype, "instructions": q.instructions, "criteria": criteria});
                row["answers"][qid] = options[*index].0.as_str().into();
            }
            writeln!(out, "{row}")?;
        }
        done.decisions += answers.len();
        done.longest = done.longest.max(tokens);
        done.teacher_rows += usize::from(is_teacher_row(&item));
        if tokens > max_len {
            too_long.push(item.id);
        }
        Ok(())
    })?;
    out.flush()?;
    if !too_long.is_empty() {
        bail!(
            "{} rows of {split}.jsonl have more than {max_len} tokens ({}{}). A cut prompt would lose its question, so nothing is cut: shorten these texts (--max-tool-chars does it for agent trajectories), take them out of the split, or raise --max-len (8192 at most).",
            too_long.len(),
            too_long[..too_long.len().min(5)].join(", "),
            if too_long.len() > 5 { ", ..." } else { "" }
        );
    }
    if done.decisions == 0 {
        bail!(
            "{split}.jsonl has no answer to a question of the schema, so there is nothing to train on"
        );
    }
    Ok(done)
}

/// A question's criteria as both vendors define them: an object for a choice, a list for a score,
/// and for a noul null or an object with `false` and `true`. lemmata's schema also takes a list of
/// `"key: description"` for a choice or a noul, and a score without levels.
fn vendor_criteria(q: &Question) -> Value {
    match (q.qtype, &q.criteria) {
        (QuestionType::Choice, Some(Value::Array(options))) => options
            .iter()
            .filter_map(Value::as_str)
            .map(|option| match option.split_once(':') {
                Some((id, meaning)) => (id.trim().to_string(), meaning.trim().into()),
                None => (option.trim().to_string(), Value::Null),
            })
            .collect::<Map<_, _>>()
            .into(),
        (QuestionType::Score, criteria) if !matches!(criteria, Some(Value::Array(_))) => {
            q.render_options().into()
        }
        (QuestionType::Noul, Some(Value::Object(given))) => given
            .iter()
            .filter(|(id, _)| matches!(id.as_str(), "false" | "true"))
            .map(|(id, meaning)| (id.clone(), meaning.clone()))
            .collect::<Map<_, _>>()
            .into(),
        (QuestionType::Noul, Some(_)) => q
            .noul_descriptions()
            .into_iter()
            .flat_map(|(no, yes)| [("false", no), ("true", yes)])
            .filter(|(_, meaning)| !meaning.is_empty())
            .map(|(id, meaning)| (id.to_string(), meaning.into()))
            .collect::<Map<_, _>>()
            .into(),
        (_, criteria) => criteria.clone().unwrap_or_default(),
    }
}

/// Each option's id, and the text that stands for it in the prompt. This is `_options` of
/// T-Decision-1's adapter (see [`TDecision::prompt`]), and NVIDIA's ids are the same.
fn vendor_options(qtype: QuestionType, criteria: &Value) -> Vec<(String, String)> {
    let mut options: Vec<(String, Value)> = match criteria {
        Value::Object(map) => map.iter().map(|(id, v)| (id.clone(), v.clone())).collect(),
        Value::Array(levels) => (0..)
            .map(|i: usize| i.to_string())
            .zip(levels.clone())
            .collect(),
        _ => Vec::new(),
    };
    if qtype == QuestionType::Noul {
        for (id, meaning) in [("false", "False"), ("true", "True")] {
            if options.iter().all(|(given, _)| given != id) {
                options.push((id.to_string(), meaning.into()));
            }
        }
    }
    options
        .into_iter()
        .map(|(id, meaning)| {
            let text = match meaning {
                Value::Null => id.clone(),
                Value::String(s) if s.is_empty() => id.clone(),
                Value::String(s) => s,
                other => canonical_json_string(&other).unwrap_or_default(),
            };
            (id, text)
        })
        .collect()
}

/// The option that `truth` names, as an index into `options`. It is read as `train.py` reads it.
fn answer_index(q: &Question, options: &[(String, String)], truth: &Value) -> Option<usize> {
    match q.qtype {
        QuestionType::Choice => {
            let judge = QuestionJudge::new("", q, &BTreeMap::new());
            match truth {
                Value::String(s) => judge.find(s),
                other => judge.find(&other.to_string()),
            }
        }
        QuestionType::Noul => {
            let id = parse_noul_ground_truth(truth)?.to_string();
            options.iter().position(|(option, _)| *option == id)
        }
        QuestionType::Score => {
            // Halves go up, and a level that the scale does not have is a mistake.
            let level = parse_score_ground_truth(truth)? + 0.5;
            (level > 0.0 && level < options.len() as f64).then_some(level as usize)
        }
    }
}

fn encode(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    let encoding = tokenizer.encode(text, false).map_err(|e| anyhow!(e))?;
    Ok(encoding.get_ids().to_vec())
}

/// T-Decision-1's prompt and answer codes.
struct TDecision {
    /// The code of the first option, of the second, and so on, each with its token.
    codes: Vec<(String, u32)>,
    placeholder: u32,
}

/// What follows your text in a T-Decision-1 prompt: its chat template with thinking off.
const TDECISION_PROMPT_END: &str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

/// SHA-256 of the chat_template.jinja files that [`TDecision::prompt`] was compared with:
/// T-Decision-1-4B and -9B, and T-Decision-1-27B.
const TDECISION_TEMPLATES: [&str; 2] = [
    "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
    "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375",
];

impl TDecision {
    fn load(base_dir: &Path, tokenizer: &Tokenizer, warnings: &mut Vec<String>) -> Result<Self> {
        let path = base_dir.join("new256-profile.json");
        if !path.exists() {
            bail!(
                "{} is missing. Of the Qwen3.5 models, only T-Decision-1 has it, and only T-Decision-1 is a decision model. If this is one, run `lemmata models download` for it again. If not, use hf:t-tech/T-Decision-1-4B, or give a trainer of your own with --trainer-cmd.",
                path.display()
            );
        }
        let profile = read_json(&path)?;
        if profile["contract_id"] != "oss-new256-ascii-v1" || profile["status"] != "verified" {
            bail!(
                "{} is not the list of answer codes that lemmata knows (oss-new256-ascii-v1, verified)",
                path.display()
            );
        }
        let labels: Vec<String> = serde_json::from_value(profile["labels"].clone())?;
        let tokens: Vec<u32> = serde_json::from_value(profile["token_ids"].clone())?;
        let template = sha256_file(&base_dir.join("chat_template.jinja")).unwrap_or_default();
        if !TDECISION_TEMPLATES.contains(&template.as_str()) {
            warnings.push("lemmata writes T-Decision-1's prompt itself, and it was not compared with this base's chat_template.jinja. Before you train, compare the first row of external/train.jsonl with the prompt on the model card.".to_string());
        }
        let this = Self {
            codes: labels.into_iter().zip(tokens).collect(),
            placeholder: tokenizer
                .token_to_id("<|endoftext|>")
                .context("tokenizer.json has no <|endoftext|> token: it is not Qwen3.5's")?,
        };
        // The answer is the one token after the prompt, so each code must be that token there.
        let prompt = encode(tokenizer, TDECISION_PROMPT_END)?;
        for (code, token) in &this.codes {
            let answered = encode(tokenizer, &format!("{TDECISION_PROMPT_END}{code}"))?;
            if answered.split_last() != Some((token, prompt.as_slice())) {
                bail!(
                    "{} and tokenizer.json disagree: the code {code} is not the token {token}",
                    path.display()
                );
            }
        }
        Ok(this)
    }

    /// The prompt that `_plan` builds in the adapter that serves these models, src/tdecision_adapter.py:
    /// <https://huggingface.co/t-tech/T-Decision-1-4B/blob/fbbd10e0b9298fa3b4dd2db47059b39cebbd97ae/src/tdecision_adapter.py>
    fn prompt(
        &self,
        state: &Value,
        instructions: &str,
        options: &[(String, String)],
    ) -> Result<String> {
        // json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(",", ":")). Only very
        // small and very large floats differ: Python writes 1e-07 where Rust writes 1e-7.
        let state = canonical_json_string(state)?;
        let mut text = format!(
            "Decide using the state below. Return only the label of the best option.\nState:\n{state}\nQuestion:\n{instructions}\nOptions:"
        );
        for ((_, meaning), (code, _)) in options.iter().zip(&self.codes) {
            text += &format!("\n{code}: {meaning}");
        }
        // The template trims with Python's strip(), for which \x1c to \x1f are spaces too.
        let text =
            text.trim_end_matches(|c: char| c.is_whitespace() || matches!(c, '\x1c'..='\x1f'));
        Ok(format!("<|im_start|>user\n{text}{TDECISION_PROMPT_END}"))
    }

    /// The row that trains the answer after `prompt`, in Axolotl's format for tokenized data:
    /// <https://github.com/axolotl-ai-cloud/axolotl/blob/v0.22.0/docs/dataset-formats/tokenized.qmd>
    ///
    /// The model reads in both directions (`is_causal: false`). If the row ended with the answer
    /// itself, the model would see it there, and would learn to copy it. So the row ends with a
    /// placeholder that the attention mask hides, and only that position's label is the answer.
    fn row(&self, prompt: Vec<u32>, answer: usize) -> Value {
        let mut attention_mask = vec![1; prompt.len()];
        let mut labels = vec![-100; prompt.len()];
        let mut input_ids = prompt;
        input_ids.push(self.placeholder);
        attention_mask.push(0);
        labels.push(i64::from(self.codes[answer].1));
        json!({"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels})
    }
}

/// A GPU host for one run.
struct Host {
    instance: &'static str,
    gpus: usize,
    /// Tokens that one GPU reads in one pass, padding included.
    tokens: usize,
}

/// The smallest AWS host for a base of this size, when its longest prompt has `longest` tokens.
///
/// ponytail: estimated from the weights and from what gradient checkpointing keeps (layers x hidden
/// size x 2 bytes a token), not measured. A low `tokens` costs only time. Raise it when
/// `gpu_vram_gb` in the events.jsonl of a real run shows free memory.
fn host_for(parameters: u64, trainer: Trainer, qlora: bool, longest: usize) -> Result<Host> {
    let (instance, gpus, tokens) = match parameters {
        // 1 x L4, 24 GB
        0..12_000_000_000 if qlora && longest <= 4096 => ("g6.2xlarge", 1, 4096),
        // 1 x L40S, 48 GB
        0..12_000_000_000 => ("g6e.xlarge", 1, 8192),
        // 4 x L40S, 192 GB, with the weights spread over them (FSDP)
        12_000_000_000..35_000_000_000 if trainer == Trainer::Axolotl => ("g6e.12xlarge", 4, 8192),
        _ => bail!(
            "lemmata has no GPU plan for {} and a base of {:.0}B parameters. Give a trainer of your own with --trainer-cmd.",
            trainer.name(),
            parameters as f64 / 1e9
        ),
    };
    Ok(Host {
        instance,
        gpus,
        tokens,
    })
}

/// A trainer's config, and what the manifest records of it.
struct Recipe {
    config: Value,
    /// Rows per GPU and pass for Axolotl, and per optimizer step for NeMo AutoModel.
    batch_size: usize,
    grad_accum: usize,
    lr: f64,
    warmup_ratio: f64,
    label_smoothing: f64,
    /// Which of lemmata's defaults do not apply.
    note: &'static str,
}

/// Axolotl 0.22.0. Every key is a field of its config schema,
/// <https://github.com/axolotl-ai-cloud/axolotl/tree/v0.22.0/src/axolotl/utils/schemas>.
/// The LoRA, QLoRA, FSDP, and plugin values are those of
/// <https://github.com/axolotl-ai-cloud/axolotl/blob/v0.22.0/examples/qwen3.5/27b-qlora-fsdp.yaml>,
/// without its sample packing: packed rows would lose the attention mask that hides the answer.
/// `load_best_model_at_end` is not here, because Axolotl drops it without a word when it saves once per
/// epoch. `run_external.sh` takes the best checkpoint itself.
fn axolotl_recipe(
    opts: &PrepareOptions,
    qlora: bool,
    max_len: usize,
    host: &Host,
    longest: usize,
) -> Recipe {
    let rows_per_step = opts.batch_size * opts.grad_accum;
    let most = opts.batch_size.min(rows_per_step.div_ceil(host.gpus));
    let batch_size = (host.tokens / longest.max(1)).clamp(1, most);
    let grad_accum = rows_per_step.div_ceil(batch_size * host.gpus);
    let (lr, warmup_ratio) = (opts.lr.unwrap_or(2e-4), 0.1);
    let mut config = json!({
        "base_model": "../external/base_model",
        "trust_remote_code": false,
        "strict": false,
        "datasets": [{"path": "external/train.jsonl", "ds_type": "json", "type": null}],
        "test_datasets": [{"path": "external/val.jsonl", "ds_type": "json", "type": null, "split": "train"}],
        "dataset_prepared_path": "../checkpoints/external/prepared",
        "output_dir": "../checkpoints/external",
        "sequence_len": max_len,
        "excess_length_strategy": "raise",
        "sample_packing": false,
        "eval_sample_packing": false,
        "pad_to_sequence_len": false,
        "adapter": if qlora { "qlora" } else { "lora" },
        "load_in_4bit": qlora,
        "lora_r": opts.rank,
        "lora_alpha": opts.alpha as u64,
        "lora_dropout": opts.lora_dropout,
        "lora_target_modules": LORA_TARGETS,
        "num_epochs": opts.epochs,
        "micro_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "eval_batch_size": batch_size,
        "optimizer": "adamw_torch",
        "learning_rate": lr,
        "lr_scheduler": "cosine",
        "warmup_ratio": warmup_ratio,
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "bf16": true,
        "tf32": true,
        "attn_implementation": "sdpa",
        "activation_checkpointing": {"enabled": true, "reentrant": false},
        "logging_steps": 1,
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "save_total_limit": 1,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": false,
        "seed": opts.seed,
    });
    // The loss without a row's whole table of logits, which takes 11 GB for 4,096 tokens of this
    // vocabulary. The two options turn off approximations of the gradient:
    // https://github.com/axolotl-ai-cloud/axolotl/blob/v0.22.0/src/axolotl/integrations/cut_cross_entropy/args.py
    config["plugins"] = json!(["axolotl.integrations.cut_cross_entropy.CutCrossEntropyPlugin"]);
    config["cut_cross_entropy_accum_e_fp32"] = true.into();
    config["cut_cross_entropy_gradient_filtering"] = false.into();
    if host.gpus > 1 {
        config["fsdp_version"] = 2.into();
        config["fsdp_config"] = json!({
            "offload_params": false,
            "cpu_ram_efficient_loading": false,
            "auto_wrap_policy": "TRANSFORMER_BASED_WRAP",
            "transformer_layer_cls_to_wrap": "Qwen3_5DecoderLayer",
            "state_dict_type": "FULL_STATE_DICT",
            "reshard_after_forward": true,
        });
    }
    Recipe {
        config,
        batch_size,
        grad_accum,
        lr,
        warmup_ratio,
        label_smoothing: 0.0,
        note: "Axolotl trains with plain cross-entropy and classic LoRA scaling (alpha / rank): --label-smoothing, --neftune-alpha, and rsLoRA do not apply",
    }
}

/// NVIDIA NeMo AutoModel at [`NEMO_COMMIT`], on one GPU. Every key is in its own example for this
/// model, <https://github.com/NVIDIA-NeMo/Automodel/blob/0000353103d5d63d19687a0b84f0410dd8ea277c/examples/decision/nemotron_decision_support_routing_lora.yaml>,
/// but for `model.trust_remote_code`, which nemo_automodel/recipes/decision/train_nemotron_decision.py
/// reads.
/// Its loader expands `$NAME` and evaluates strings as Python literals: one more reason that no
/// text from outside may be in this file.
fn nemo_recipe(opts: &PrepareOptions, max_len: usize, decisions: usize) -> Recipe {
    // The recipe refuses a step larger than the data.
    let batch_size = (opts.batch_size * opts.grad_accum).min(decisions);
    let steps_per_epoch = decisions / batch_size;
    let (lr, warmup_ratio) = (opts.lr.unwrap_or(1e-4), 0.05);
    let config = json!({
        "recipe": "nemo_automodel.recipes.decision.train_nemotron_decision.TrainNemotronDecisionRecipe",
        "mode": "train",
        "seed": opts.seed,
        "output_dir": "../checkpoints/external",
        "dist_env": {"backend": "nccl", "timeout_minutes": 60},
        "model": {
            "_target_": "nemo_automodel.NeMoAutoModelForCausalLM.from_pretrained",
            "pretrained_model_name_or_path": "../external/base_model",
            "torch_dtype": "bfloat16",
            "attn_implementation": "sdpa",
            // Without this key, NeMo AutoModel runs the code of any `nvidia/` repository.
            "trust_remote_code": false,
        },
        "peft": {
            "_target_": "nemo_automodel.components._peft.lora.PeftConfig",
            "match_all_linear": false,
            "target_modules": LORA_TARGETS.map(|layer| format!("*.{layer}")),
            "dim": opts.rank,
            "alpha": opts.alpha as u64,
            "dropout": opts.lora_dropout,
        },
        "distributed": {
            "strategy": "fsdp2",
            "tp_size": 1,
            "cp_size": 1,
            "pp_size": 1,
            "sequence_parallel": false,
            "activation_checkpointing": true,
        },
        "optimizer": {
            "_target_": "torch.optim.AdamW",
            "lr": lr,
            "betas": [0.9, 0.95],
            "weight_decay": 0.0,
        },
        "lr_scheduler": {"lr_decay_style": "cosine"},
        "checkpoint": {"enabled": true, "save_consolidated": false},
        "data": {
            "train": "external/train.jsonl",
            "validation": "external/val.jsonl",
            "max_tokens": max_len,
        },
        "train": {
            "global_batch_size": batch_size,
            "epochs": opts.epochs,
            "max_steps": steps_per_epoch * opts.epochs,
            "warmup_fraction": warmup_ratio,
            "min_lr_ratio": 0.1,
            "canonical_fraction": 0.5,
            "max_grad_norm": 1.0,
            "val_every_steps": steps_per_epoch,
        },
        "loss": {
            "_target_": "nemo_automodel.components.loss.decision.DecisionLossConfig",
            "mode": "sft",
            "label_smoothing": opts.label_smoothing,
            "brier_weight": 0.0,
            "ordinal_weight": 0.0,
            "soft_label_kl_weight": 0.0,
            "soft_label_gold_mask": false,
        },
    });
    Recipe {
        config,
        batch_size,
        grad_accum: 1,
        lr,
        warmup_ratio,
        label_smoothing: opts.label_smoothing,
        note: "NeMo AutoModel trains with classic LoRA scaling (alpha / rank): --neftune-alpha and rsLoRA do not apply",
    }
}

/// `config` as YAML. Each scalar is in its JSON form, which YAML reads the same, but for floats:
/// YAML 1.1 reads `1e-5` as text, so they have a decimal point and no exponent.
fn to_yaml(config: &Value) -> String {
    fn block(out: &mut String, value: &Value, indent: usize) {
        for (key, value) in value.as_object().into_iter().flatten() {
            *out += &format!("{:indent$}{key}:", "");
            match value {
                Value::Object(_) => {
                    out.push('\n');
                    block(out, value, indent + 2);
                }
                Value::Number(n) if n.is_f64() => {
                    let n = n.as_f64().unwrap_or_default().to_string();
                    let point = if n.contains('.') { "" } else { ".0" };
                    *out += &format!(" {n}{point}\n");
                }
                other => *out += &format!(" {other}\n"),
            }
        }
    }
    let mut out = String::new();
    block(&mut out, config, 0);
    out
}

fn run_md(run: &ExternalRun) -> String {
    let host = match (&run.instance, run.gpus) {
        (Some(instance), Some(gpus)) => format!("{gpus} NVIDIA GPU(s), such as an AWS {instance}"),
        _ => "what your trainer needs".to_string(),
    };
    let (git, next) = match run.trainer {
        Trainer::NemoAutomodel => (
            " git,",
            "\nlemmata checks this result, but it cannot run this model yet. NVIDIA's export script \
             merges the adapter into the base. On the GPU host, in `DIR`:\n\n\
             ```\nmkdir -p stage/model\ncp artifacts/stage.json stage/\n\
             cp artifacts/adapter_* stage/model/\n\
             external/automodel/.venv/bin/python \
             external/automodel/examples/decision/export_nemotron_decision.py \
             --base external/base_model --stage stage --output exported\n```\n",
        ),
        Trainer::Axolotl => (
            "",
            "\nlemmata checks this result, but it cannot run this model yet. The artifacts are a \
             PEFT adapter.\n",
        ),
        _ => ("", ""),
    };
    format!(
        "# Fine-tuning bundle `{}`, for an external trainer\n\n\
         - Base: `{}` at commit `{}`\n\
         - Trainer: {} {}\n\
         - Host: Linux with python3,{git} uv, and {host}\n\
         - `test.jsonl` is never in this bundle, and `run_external.sh` refuses to start beside one\n\n\
         1. Send the bundle: `lemmata finetune push --run RUN_DIR --remote HOST:DIR`\n\
         2. On the GPU host, in tmux or a job: `sh DIR/bundle/run_external.sh`. It downloads the base, \
         trains, and leaves the result in `DIR/artifacts`. `DIR/artifacts/events.jsonl` shows the \
         progress. If it stops, start it again: it trains from the beginning.\n\
         3. Get the result: `lemmata finetune pull --run RUN_DIR --remote HOST:DIR`\n\
         4. Check it: `lemmata finetune verify --artifact RUN_DIR/artifacts --test-file test.jsonl`\n{next}",
        run.run_id,
        run.base_repo,
        run.base_revision,
        run.trainer.name(),
        run.version.as_deref().unwrap_or_default(),
    )
}

/// The same text in every bundle. It reads `external.json`, so no value is ever part of the script.
///
/// Sources: docs/installation.qmd and docs/cli.qmd of Axolotl 0.22.0,
/// docs/guides/decision/nemotron-3-5-decision.mdx of NeMo AutoModel at the pinned commit, and
/// `hf download --help` of huggingface_hub 2.8.0. Axolotl does not install torchvision, which
/// Qwen3.5's processor imports. `--exclude-newer` pins what these packages do not pin themselves, and
/// NeMo AutoModel has a lock file for that.
pub const RUN_EXTERNAL_SH: &str = r#"#!/bin/sh
# Trains this bundle with an external trainer, on a Linux host with NVIDIA GPUs:
#     sh run_external.sh [--emit-events]
# It is the same in every bundle, and reads all settings from external.json.
set -eu
start=$PWD
CDPATH='' cd -- "$(dirname -- "$0")"
run=$(cd .. && pwd)

say() {
    echo "run_external.sh: $*"
}
fail() {
    say "Error: $*" >&2
    exit 1
}
setting() {
    python3 -I -c 'import json, sys
value = json.load(open("external.json", encoding="utf-8"))[sys.argv[1]]
print("" if value is None else int(value) if isinstance(value, bool) else value)' "$1"
}

command -v python3 >/dev/null || fail "python3 is not installed"
if [ -e data/test.jsonl ] || [ -e test.jsonl ]; then
    fail "test.jsonl must never be on a training host: delete it"
fi

# Start again under the log bridge. It writes events.jsonl, and it passes signals on.
if [ -z "${LEMMATA_STARTED_IN:-}" ]; then
    for file in training_manifest.json adapter_model.safetensors model.safetensors; do
        [ ! -e "$run/artifacts/$file" ] ||
            fail "$run/artifacts holds the result of an earlier run: move it away first"
    done
    for file in "$run/artifacts"/*; do
        [ ! -L "$file" ] ||
            fail "$file is a link, and the result would go to the file behind it: remove it first"
    done
    mkdir -p "$run/artifacts"
    export LEMMATA_STARTED_IN="$start"
    exec python3 -I external_log_bridge.py --config external.json \
        --events "$run/artifacts/events.jsonl" "$@" -- sh ./run_external.sh
fi

# A signal reaches the trainer too, and Axolotl then saves what it has and reports success. These run
# once it has ended, so a training that was cut short is never exported.
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

trainer=$(setting trainer)
version=$(setting version)
repo=$(setting base_repo)
revision=$(setting base_revision)
gpus=$(setting gpus)
remote_code=$(setting trust_remote_code)
out=$run/checkpoints/external
newest=2026-12-24T00:00:00Z

if [ -n "$gpus" ]; then
    # Jobs that share a host each see some of its GPUs.
    found=$(nvidia-smi --query-gpu=uuid --format=csv,noheader \
        ${CUDA_VISIBLE_DEVICES:+"--id=$CUDA_VISIBLE_DEVICES"} 2>/dev/null | grep -c '^GPU-') || found=0
    if [ "$found" -lt "$gpus" ]; then
        fail "this run needs $gpus NVIDIA GPU(s), and it sees $found. An AWS $(setting instance) has them."
    fi
fi
command -v uv >/dev/null ||
    fail "uv is not installed: curl -LsSf https://astral.sh/uv/install.sh | sh"

# The base at its pinned commit. Its Python files come only with --trust-remote-code.
say "downloading $repo at $revision"
# Another person's project can come with this folder, and what is in it would run. An earlier start
# made it too, and nothing in it is needed again: uv and Hugging Face keep the downloads.
if [ -e "$run/external" ] || [ -L "$run/external" ]; then
    old=$run/external.$(date +%s)
    mv "$run/external" "$old"
    say "moved the old $run/external to $old. Nothing uses it there, so you can delete it."
fi
mkdir -p "$run/external" "$run/checkpoints"
set -- --include '*.safetensors' --include '*.json' --include '*.jinja' --include '*.txt' \
    --include '*.model'
if [ "$remote_code" = 1 ]; then
    set -- "$@" --include '*.py'
fi
base=$(uvx --python 3.12 --exclude-newer "$newest" --from huggingface_hub==2.8.0 \
    hf download "$repo" --revision "$revision" "$@" --quiet)
[ -e "$base/config.json" ] || fail "the download of $repo has no config.json"
ln -sfn "$base" "$run/external/base_model"

# The trainer needs no keys, so it gets none. Offline, nothing can fetch code that is not pinned:
# Axolotl would load a compiled kernel from the Hub, and model code can name another repository.
# Your own command keeps both, unless it runs model code.
if [ "$trainer" != custom ] || [ "$remote_code" = 1 ]; then
    for name in $(env | sed -n 's/^\([A-Za-z_][A-Za-z0-9_]*\)=.*/\1/p' |
        grep -iE '^AWS_|KEY$|TOKEN$|SECRET|PASSWORD|CREDENTIAL|^SSH_AUTH_SOCK$'); do
        unset "$name"
    done
    export HF_HUB_OFFLINE=1
fi

# An earlier try can have checkpoints worth keeping.
if [ -e "$out" ]; then
    mv "$out" "$out.$(date +%s)"
fi

case $trainer in
axolotl)
    say "installing Axolotl $version"
    export VIRTUAL_ENV="$run/external/venv" UV_TORCH_BACKEND="${UV_TORCH_BACKEND:-auto}"
    uv venv --python 3.12 --allow-existing "$VIRTUAL_ENV"
    uv pip install --exclude-newer "$newest" \
        "axolotl==$version" torch==2.13.0 torchvision==0.28.0
    export PATH="$VIRTUAL_ENV/bin:$PATH" AXOLOTL_DO_NOT_TRACK=1 DO_NOT_TRACK=1
    # It starts `python -m`, which imports from the current folder first. That is this bundle, and
    # a json.py in it can come from the project of another person. So can a .env in a folder above
    # the environment, which Axolotl loads: with your keys, or with a PYTHONPATH.
    export PYTHONSAFEPATH=1 PYTHON_DOTENV_DISABLED=1
    axolotl train external/config.yaml --launcher torchrun -- --standalone --nproc_per_node="$gpus"
    # Its own export holds the last step. The checkpoint that stays has the lowest loss on val.
    set -- "$out"/checkpoint-*
    [ $# = 1 ] || fail "$out has $# checkpoints, and only the best one should be left"
    out=$1
    # Python writes NaN for a loss that is not a number, and that is not JSON.
    python3 -I -c 'import json, sys
state = json.load(open(sys.argv[1], encoding="utf-8"), parse_constant=lambda _: None)
print(json.dumps(state))' "$out/trainer_state.json" >"$run/artifacts/trainer_state.json"
    ;;
nemo_automodel)
    say "installing NVIDIA NeMo AutoModel at $version"
    code=$run/external/automodel
    # The nearest one counts, so no pyproject.toml above takes this project into its uv workspace.
    : >"$run/external/pyproject.toml"
    git init -q "$code"
    git -C "$code" fetch -q --depth 1 https://github.com/NVIDIA-NeMo/Automodel "$version"
    git -C "$code" checkout -q --detach "$version"
    uv sync --project "$code" --locked --no-dev
    export PYTHONSAFEPATH=1 # as for Axolotl
    "$code/.venv/bin/automodel" external/config.yaml --nproc-per-node "$gpus"
    # The recipe names the checkpoint that did best on val. NVIDIA's export script reads stage.json.
    step=$(python3 -I -c 'import json, sys
print("step_%08d" % json.load(open(sys.argv[1], encoding="utf-8"))["step"])' "$out/selected.json")
    cp "$out/run_config.json" "$out/$step/stage.json" "$run/artifacts/"
    out=$out/$step/model
    ;;
custom)
    mkdir -p "$out"
    export LEMMATA_BUNDLE_DIR="$run/bundle" LEMMATA_BASE_DIR="$run/external/base_model"
    export LEMMATA_OUTPUT_DIR="$out" LEMMATA_TRUST_REMOTE_CODE="$remote_code"
    command=$(setting trainer_cmd)
    (cd -- "$LEMMATA_STARTED_IN" && sh -c "$command")
    ;;
*) fail "external.json names no trainer that this script knows: $trainer" ;;
esac

if [ -e "$out/adapter_model.safetensors" ]; then
    cp "$out/adapter_config.json" "$out/adapter_model.safetensors" "$run/artifacts/"
elif [ "$trainer" = custom ] && [ -e "$out/model.safetensors" ]; then
    for file in "$out"/*.json "$out"/*.jinja "$out/model.safetensors"; do
        [ ! -e "$file" ] || cp "$file" "$run/artifacts/"
    done
else
    fail "the trainer reported success, but $out has no adapter_model.safetensors"
fi
say "the result is in $run/artifacts"
"#;

/// `finetune run` for an external trainer: prepare the bundle, run it on this host, and verify the
/// artifact. The progress and the trainer's output go to stderr.
pub fn run_external(
    prepare: &PrepareOptions,
    ext: &ExternalOptions,
    progress: ProgressMode,
) -> Result<RunOutcome> {
    // Free again before the bridge starts, which takes it for the whole training.
    let lock = super::lock_artifacts(&prepare.out_dir)?;
    let prepared = prepare_external(prepare, ext)?;
    drop(lock);
    for warning in &prepared.warnings {
        println!("⚠️  {warning}");
    }
    let run_dir = std::path::absolute(&prepared.out_dir)?;
    // The events of an earlier run are read now, and never shown as this one's.
    let mut events = EventTail::new(run_dir.join("artifacts/events.jsonl"));
    let _ = events.read();
    let mut child = Command::new("sh")
        .arg(run_dir.join("bundle/run_external.sh"))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("Cannot run `sh`")?;
    signals::forward_to(child.id());
    let id = &prepared.run_id;
    let mut dash = Dashboard::new(progress, "finetune run");
    let note = "downloads the base and installs the trainer";
    dash.state(id, JobState::Starting, note);
    let status = watch(&mut child, &mut events, &mut dash, id);
    signals::restore();
    let status = status.context("Waiting for run_external.sh failed")?;
    let state = match status.success() {
        true => JobState::Done,
        false => JobState::Failed,
    };
    dash.state(id, state, "");
    drop(dash); // takes the bars away before anything else is printed
    if !status.success() {
        bail!(
            "The external training failed ({status}). Its output is above. Its checkpoints, if any, are in {}.",
            run_dir.join("checkpoints/external").display()
        );
    }
    for warning in finish_external(&run_dir)? {
        println!("⚠️  {warning}");
    }
    verify_run(prepare)
}

/// Turn what `run_external.sh` left in `<run_dir>/artifacts` into an artifact of lemmata's: write
/// `trained_inputs.sha256.bin`, and `training_manifest.json` with all that `verify_artifact` and
/// the run ledger read. For a run on another host, call it after `pull`. Returns what a person
/// should know before they use the result.
pub fn finish_external(run_dir: &Path) -> Result<Vec<String>> {
    let (bundle, artifacts) = (run_dir.join("bundle"), run_dir.join("artifacts"));
    let manifest = open_bundle(&bundle)?;
    let run: ExternalRun = serde_json::from_value(read_json(&bundle.join("external.json"))?)
        .context("external.json is not from this version of lemmata")?;
    if run.run_id != manifest.run_id {
        bail!("external.json and bundle_manifest.json are from two runs: prepare the bundle again");
    }
    let custom = run.trainer == Trainer::Custom;
    let events = read_events(&artifacts.join("events.jsonl"), &run.run_id)?;
    let end = events.last().unwrap_or(&Value::Null);
    match end["event"].as_str() {
        Some("done") => {}
        Some("failed") => bail!(
            "Run {} failed with exit code {}: {}",
            run.run_id,
            clean(&end["exit_code"].to_string()),
            clean(end["error"].as_str().unwrap_or("no message"))
        ),
        _ => bail!(
            "{} has no end of run {}: it still trains, or its host stopped. Let `sh run_external.sh` in the bundle end on the GPU host, then run `lemmata finetune pull` again.",
            artifacts.join("events.jsonl").display(),
            run.run_id
        ),
    }
    let mut warnings = training_warnings(&events);

    let mut method = manifest.method.clone();
    let mut digests = json!({});
    let adapter = artifacts.join("adapter_model.safetensors");
    let weights = artifacts.join("model.safetensors");
    if adapter.exists() {
        let tensors = inspect_safetensors(&adapter)?;
        if tensors.total_parameters == 0 {
            bail!(
                "{} is empty: the trainer saved no weights",
                adapter.display()
            );
        }
        let path = artifacts.join("adapter_config.json");
        let mut config = read_json(&path)?;
        let settings = config
            .as_object_mut()
            .with_context(|| format!("{} is not a PEFT config", path.display()))?;
        // The trainer names a path on the GPU host here, and PEFT loads the base that this names.
        settings.insert("base_model_name_or_path".into(), json!(run.base_repo));
        settings.insert("revision".into(), json!(run.base_revision));
        write_json(&path, &config)?;
        // What the trainer saved counts, not what the bundle asked for.
        let config = AdapterConfig::load(&artifacts)?;
        method["r"] = config.r.into();
        method["lora_alpha"] = config.lora_alpha.into();
        method["use_rslora"] = config.use_rslora.into();
        method["use_dora"] = config.is_dora().into();
        if custom {
            method["mode"] = if config.is_dora() { "dora" } else { "lora" }.into();
            method["lora_dropout"] = config.lora_dropout.into();
            method["modules_to_save"] = json!(config.modules_to_save.unwrap_or_default());
            if let Some(targets @ Value::Array(_)) = config.target_modules {
                method["target_modules"] = targets;
            }
        }
        digests["adapter_safetensors_sha256"] = sha256_file(&adapter)?.into();
        digests["adapter_bytes"] = tensors.file_size_bytes.into();
    } else if custom && weights.exists() {
        method = json!({"mode": "full"});
        digests["merged_safetensors_header_sha256"] = safetensors_header_sha256(&weights)?.into();
    } else {
        bail!(
            "{} has no adapter_model.safetensors, so there is nothing to verify. Look at the output of run_external.sh on the GPU host.",
            artifacts.display()
        );
    }

    // The same filter as train.py's, over every text that the training or its selection could read.
    let mut filter = TrainedInputsFilter::default();
    for split in manifest.splits.keys() {
        for_each_row(&split_path(&bundle, split), |item| {
            let one = TrainedInputsFilter::from_items(std::slice::from_ref(&item));
            filter.exact_prefixes.extend(one.exact_prefixes);
            filter.normalized_prefixes.extend(one.normalized_prefixes);
            Ok(())
        })?;
    }
    filter.extend_from(&TrainedInputsFilter::default()); // sorts them, and leaves each once
    // The files here can come from another host, so a write replaces one and never follows a link.
    replace_file(&artifacts.join("trained_inputs.sha256.bin"), |out| {
        Ok(out.write_all(&filter.to_bytes())?)
    })?;

    if run.trainer == Trainer::NemoAutomodel {
        let skipped = &read_json(&artifacts.join("run_config.json"))?["skipped_train_questions"];
        if skipped.as_u64() != Some(0) {
            warnings.push(format!(
                "NeMo AutoModel left {} training questions out: their prompts have more than --max-len tokens",
                clean(&skipped.to_string())
            ));
        }
    }
    let results = if run.trainer == Trainer::Axolotl {
        // Its log rounds a loss to four digits, and two epochs can look equal there.
        let state = read_json(&artifacts.join("trainer_state.json"))?;
        json!({"best_step": state["best_global_step"], "val_loss": state["best_metric"]})
    } else if let Some(e) = events.iter().rfind(|e| e["is_best"] == true) {
        json!({"best_step": e["step"], "val_loss": e["val_loss"], "val_acc": e["val_acc"]})
    } else {
        json!({})
    };
    let training_manifest = json!({
        "manifest_version": TRAINING_MANIFEST_VERSION,
        "run_id": run.run_id,
        "status": "completed",
        "created_by_lemmata_version": env!("CARGO_PKG_VERSION"),
        "base_model": manifest.base_model,
        "schema": manifest.schema,
        "dataset_provenance": {
            "split_id": manifest.split_id,
            "train": manifest.splits.get("train").context("The bundle has no train split")?,
            "val": manifest.splits.get("val"),
            "cal": manifest.splits.get("cal"),
            "locked_test_guard": {
                "expected_test_file_sha256": manifest.expected_test_file_sha256,
                "trained_inputs_filter_file": "trained_inputs.sha256.bin",
                "trained_unique_exact_hashes": filter.exact_prefixes.len(),
                "trained_unique_norm_hashes": filter.normalized_prefixes.len(),
            },
        },
        "method": method,
        // Only your command knows which of the bundle's options it used.
        "hyperparameters": if custom { json!({}) } else { manifest.hyperparameters },
        "preprocessor": manifest.preprocessor,
        "results": results,
        "environment": {
            "gpu_name": end["gpu_name"],
            "gpu_count": end["gpu_count"],
            "vram_gb": end["gpu_vram_total_gb"],
            "wall_time_secs": end["elapsed_s"],
        },
        "artifacts": digests,
        // Not the command itself: it can hold a key, and people publish their artifacts.
        "external_trainer": {
            "name": run.trainer,
            "version": run.version,
            "trust_remote_code": run.trust_remote_code,
        },
    });
    TrainingManifest::from_json(training_manifest.clone())
        .context("The files of the trainer do not make a valid training manifest")?;
    write_json(
        &artifacts.join("training_manifest.json"),
        &training_manifest,
    )?;
    Ok(warnings)
}

/// The log bridge's events of this run.
fn read_events(path: &Path, run_id: &str) -> Result<Vec<Value>> {
    let text = std::fs::read_to_string(path).with_context(|| {
        format!(
            "No events in {}. Run `sh run_external.sh` in the bundle on the GPU host, then `lemmata finetune pull`.",
            path.display()
        )
    })?;
    Ok(text
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .filter(|event| event["run_id"] == run_id)
        .collect())
}

/// Signs, in the events of a training that ended well, that its result is not worth using.
fn training_warnings(events: &[Value]) -> Vec<String> {
    let mut warnings = Vec::new();
    let of = |kind: &'static str| events.iter().filter(move |e| e["event"] == kind);
    if of("step")
        .next_back()
        .is_some_and(|e| e["train_loss"].is_null())
    {
        warnings.push("The training diverged: its last loss is not a number. Lower --lr.".into());
    }
    let best = of("eval").rfind(|e| e["is_best"] == true);
    if of("eval").count() > 1 && best.is_none_or(|e| e["step"] == 0) {
        warnings.push(
            "The training did not help: no result on val was better than the one before the first step"
                .into(),
        );
    }
    warnings
}

fn read_json(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("Malformed JSON in {}", path.display()))
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let text = serde_json::to_string_pretty(value)? + "\n";
    replace_file(path, |out| Ok(out.write_all(text.as_bytes())?))
}
