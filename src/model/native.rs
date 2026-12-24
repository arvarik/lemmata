//! Native inference on CPU with candle.
//!
//! - Laya: the ModernBERT/mmBERT encoder plus the Laya decision head, ported from the reference
//!   code that ships with each checkpoint (`rl_agent_api.py` and `rl_common.py`).
//! - NLI zero-shot cross-encoders: ModernBERT, DeBERTa-v3 and BERT-family sequence classifiers.
//!
//! `tests/native_parity_test.rs` compares both with the Python reference code.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{Embedding, LayerNorm, Linear, VarBuilder};
use candle_transformers::models::debertav2::{
    Config as DebertaConfig, DebertaV2ContextPooler, DebertaV2Model,
};
use candle_transformers::models::modernbert::{Config as EncoderConfig, ModernBert};
use tokenizers::Tokenizer;

use super::bert::{self, BertClassifier};
use super::chunking::{window_evidence, window_weights};
use super::safetensors::weights_file;
use super::{Checkpoint, ChunkStrategy, Evidence, Question, QuestionType, pool_window_logits};

/// Upstream `build_sequence` keeps at most this many tokens per option text.
pub(crate) const MAX_OPTION_TOKENS: usize = 48;
/// Both NLI fine-tunes were trained at 512 tokens (`model_max_length` in tokenizer_config.json).
/// `--max-len` or a fine-tuned length goes past it.
const DEFAULT_NLI_MAX_LEN: usize = 512;

/// Where option logits come from.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    /// Keyword-rule simulator for tests and demos. It runs no model
    Mock = 0,
    /// Real weights for each checkpoint that has them, the labelled mock for the rest
    Auto = 1,
    /// Real weights only. Fails for a checkpoint without weights or native support
    Native = 2,
}

/// Where native models run.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceChoice {
    /// The Metal GPU (macOS), else an NVIDIA GPU (CUDA build), else the CPU
    Auto,
    /// The CPU
    Cpu,
    /// The Metal GPU, also named `mps`. Fails when none is present
    #[value(alias = "mps")]
    Metal,
    /// An NVIDIA GPU (`LEMMATA_CUDA_ORDINAL` picks one, default 0). Needs the CUDA build
    Cuda,
}

/// What to say when this build has no CUDA support. The CUDA build exists for x86_64 Linux only.
pub const NO_CUDA: &str = if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
    "this lemmata build has no CUDA support. Install the CUDA build with: curl -fsSL https://raw.githubusercontent.com/arvarik/lemmata/main/install.sh | LEMMATA_CUDA=1 sh"
} else {
    "this lemmata build has no CUDA support; the CUDA build is for x86_64 Linux only"
};

fn cuda_device() -> Result<Device> {
    if !candle_core::utils::cuda_is_available() {
        bail!("{NO_CUDA}");
    }
    let ordinal = match std::env::var("LEMMATA_CUDA_ORDINAL") {
        Ok(v) => v
            .trim()
            .parse()
            .with_context(|| format!("LEMMATA_CUDA_ORDINAL={v} is not a GPU index"))?,
        Err(_) => 0,
    };
    Device::new_cuda(ordinal).with_context(|| format!("cannot use CUDA GPU {ordinal}"))
}

/// Whether the driver had no GPU memory left for the model or a batch.
fn is_gpu_full(e: &anyhow::Error) -> bool {
    // CUDA_ERROR_OUT_OF_MEMORY, or Metal's kIOGPUCommandBufferCallbackErrorOutOfMemory.
    e.chain()
        .filter_map(|cause| cause.downcast_ref::<candle_core::Error>())
        .any(|cause| {
            let text = cause.to_string().replace('_', "").to_lowercase();
            text.contains("outofmemory")
        })
}

/// Adds what to do when the GPU is full, which the driver's error does not say.
pub fn explain_full_gpu(e: anyhow::Error) -> anyhow::Error {
    if !is_gpu_full(&e) {
        return e;
    }
    e.context("The GPU has no memory left. Stop the other programs that use it, give --gpu-batch a smaller number, or run on the CPU with --device cpu")
}

static BACKEND: AtomicU8 = AtomicU8::new(Backend::Mock as u8);
static DEVICE_CHOICE: OnceLock<DeviceChoice> = OnceLock::new();
static DEVICE: OnceLock<Device> = OnceLock::new();

/// Choose the device before the first model loads. Later calls have no effect.
pub fn set_device(choice: DeviceChoice) {
    let _ = DEVICE_CHOICE.set(choice);
}

/// The device every native model loads onto.
pub fn device() -> Result<Device> {
    if let Some(d) = DEVICE.get() {
        return Ok(d.clone());
    }
    let metal = || Device::new_metal(0).map_err(|e| anyhow!("no Metal GPU: {e}"));
    // The CLI sets the choice. Library callers can set LEMMATA_DEVICE, and otherwise get the CPU.
    let from_env = || {
        let value = std::env::var("LEMMATA_DEVICE").ok()?;
        <DeviceChoice as clap::ValueEnum>::from_str(&value, true).ok()
    };
    let choice = DEVICE_CHOICE.get().copied().or_else(from_env);
    let device = match choice.unwrap_or(DeviceChoice::Cpu) {
        DeviceChoice::Cpu => Device::Cpu,
        DeviceChoice::Metal => metal()?,
        DeviceChoice::Cuda => cuda_device()?,
        DeviceChoice::Auto => metal().or_else(|_| cuda_device()).unwrap_or_else(|e| {
            // A CUDA build whose GPU does not open, for example because it is full.
            if candle_core::utils::cuda_is_available() {
                eprintln!("⚠️  lemmata runs on the CPU, which is much slower: {e:#}");
            }
            Device::Cpu
        }),
    };
    Ok(DEVICE.get_or_init(|| device).clone())
}

/// The device native models run on, for output: `CUDA:0`, `Metal`, or `CPU`.
pub fn device_label() -> String {
    use candle_core::DeviceLocation;
    if backend() == Backend::Mock {
        return "none (mock backend)".into();
    }
    match device().map(|d| d.location()) {
        Ok(DeviceLocation::Cuda { gpu_id }) => format!("CUDA:{gpu_id}"),
        Ok(DeviceLocation::Metal { .. }) => "Metal".into(),
        Ok(DeviceLocation::Cpu) => "CPU".into(),
        Err(e) => format!("unavailable ({e:#})"),
    }
}

static BATCH_SIZE: AtomicUsize = AtomicUsize::new(DEFAULT_BATCH_SIZE);
/// One item at a time: on Apple Metal, batches of 16 ran 18-22% slower than single items.
pub const DEFAULT_BATCH_SIZE: usize = 1;

/// How many items a GPU scores in one batch (`--gpu-batch`). The CPU scores items in parallel.
pub fn set_batch_size(n: usize) {
    BATCH_SIZE.store(n.max(1), Ordering::Relaxed);
}

pub fn batch_size() -> usize {
    BATCH_SIZE.load(Ordering::Relaxed)
}

static MAX_LEN: AtomicUsize = AtomicUsize::new(0);

/// Tokens every model reads per window (`--max-len`), over trained lengths and defaults.
pub fn set_max_len(n: Option<usize>) {
    MAX_LEN.store(n.unwrap_or(0), Ordering::Relaxed);
}

pub fn max_len_override() -> Option<usize> {
    Some(MAX_LEN.load(Ordering::Relaxed)).filter(|&n| n > 0)
}

/// Tokens per window: `--max-len`, else the length the model was fine-tuned at, else `default`,
/// and never more than `limit`, the positions the model can read.
pub(super) fn window_len(
    asked: Option<usize>,
    trained: Option<usize>,
    default: usize,
    limit: usize,
) -> usize {
    if let Some(n) = asked.filter(|&n| n > limit) {
        eprintln!("⚠️  --max-len {n} is past this model's {limit} positions; it reads {limit}");
    }
    asked.or(trained).unwrap_or(default).min(limit)
}

/// The sliding-window cap a model was fine-tuned with (0: none).
fn trained_max_windows(manifest: Option<&super::adapter::TrainingManifest>) -> usize {
    manifest
        .and_then(|m| m.chunking.as_ref())
        .map_or(0, |c| c.max_windows)
}

/// The most tokens the model that `cfg`, its config.json, describes can read at once.
pub(crate) fn position_limit(cfg: &serde_json::Value) -> Option<usize> {
    // DeBERTa without absolute positions could read further, but candle's DeBERTa cuts its
    // position-id table, which holds `max_position_embeddings` entries, to the input length.
    let rows = ["max_position_embeddings", "max_length"]
        .iter()
        .find_map(|k| cfg.get(*k)?.as_u64())?;
    // RoBERTa and XLM-R count positions from the padding id, so rows 0 to that id hold no
    // token's position: 514 rows read 512 tokens.
    let unused = match cfg.get("model_type").and_then(|v| v.as_str()) {
        Some("roberta" | "xlm-roberta") => cfg
            .get("pad_token_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(1)
            .saturating_add(1),
        _ => 0,
    };
    Some(rows.saturating_sub(unused) as usize)
}

/// Padded tokens one forward pass may hold. Larger batches run in several passes, so memory
/// grows with this budget rather than with the batch size.
const MAX_PASS_TOKENS: usize = 16 * 1024;

/// `run` over `seqs` in groups that keep `count x longest` under MAX_PASS_TOKENS. Groups are
/// cut from the sequences sorted by length, so a pass pads little. Results keep input order.
pub(super) fn in_passes<S: Clone, R>(
    seqs: &[S],
    len: impl Fn(&S) -> usize,
    mut run: impl FnMut(&[S]) -> Result<Vec<R>>,
) -> Result<Vec<R>> {
    let mut order: Vec<usize> = (0..seqs.len()).collect();
    order.sort_by_key(|&i| len(&seqs[i]));
    let mut out: Vec<Option<R>> = (0..seqs.len()).map(|_| None).collect();
    let mut start = 0;
    while start < order.len() {
        let mut end = start + 1;
        // Sorted ascending, so the sequence being added is the longest of its pass.
        while end < order.len() && (end - start + 1) * len(&seqs[order[end]]) <= MAX_PASS_TOKENS {
            end += 1;
        }
        let pass: Vec<S> = order[start..end].iter().map(|&i| seqs[i].clone()).collect();
        for (&i, r) in order[start..end].iter().zip(run(&pass)?) {
            out[i] = Some(r);
        }
        start = end;
    }
    out.into_iter()
        .map(|r| r.ok_or_else(|| anyhow!("a forward pass returned fewer rows than sequences")))
        .collect()
}
type ModelCacheKey = (PathBuf, Option<PathBuf>);
static MODELS: OnceLock<Mutex<HashMap<ModelCacheKey, Arc<NativeModel>>>> = OnceLock::new();

pub fn set_backend(backend: Backend) {
    BACKEND.store(backend as u8, Ordering::Relaxed);
}

pub fn backend() -> Backend {
    match BACKEND.load(Ordering::Relaxed) {
        1 => Backend::Auto,
        2 => Backend::Native,
        _ => Backend::Mock,
    }
}

/// Checkpoints lemmata can run natively.
pub fn has_native_impl(ckpt: Checkpoint) -> bool {
    matches!(
        ckpt,
        Checkpoint::English
            | Checkpoint::Multilingual
            | Checkpoint::TypedDecisions
            | Checkpoint::ModernBertZeroShot
            | Checkpoint::ModernBertNli
            | Checkpoint::DebertaV3ZeroShot
            | Checkpoint::EuroBert
            | Checkpoint::NeoBert
            | Checkpoint::MiniLmNli
    )
}

/// True when the weights for `ckpt` are in its default directory.
pub fn weights_present(ckpt: Checkpoint) -> bool {
    ckpt.local_dir().join("model.safetensors").exists()
}

/// True when `ckpt` can run natively from its default directory.
pub fn native_available(ckpt: Checkpoint) -> bool {
    has_native_impl(ckpt) && weights_present(ckpt)
}

/// Whether scoring for `ckpt` (weights in `dir`) runs the real model under the active backend.
pub fn uses_native(ckpt: Checkpoint, dir: &Path) -> bool {
    // The mock's answers must never pass for a server's.
    if ckpt == Checkpoint::Remote {
        return true;
    }
    match backend() {
        Backend::Mock => false,
        Backend::Native => true,
        Backend::Auto => has_native_impl(ckpt) && dir.join("model.safetensors").exists(),
    }
}

/// Under `auto`, say once per checkpoint that its decisions are simulated.
pub(crate) fn warn_simulated(ckpt: Checkpoint, dir: &Path) {
    static WARNED: OnceLock<Mutex<HashSet<Checkpoint>>> = OnceLock::new();
    if backend() != Backend::Auto {
        return;
    }
    let first = WARNED
        .get_or_init(Default::default)
        .lock()
        .is_ok_and(|mut w| w.insert(ckpt));
    if first {
        let why = if has_native_impl(ckpt) {
            format!("no weights in {}", dir.display())
        } else {
            "lemmata has no native implementation for it".to_string()
        };
        eprintln!(
            "⚠️  {ckpt}: {why}. Its decisions are simulated by the keyword mock (model id mock:{ckpt})."
        );
    }
}

/// True when native models run on a GPU, where classify calls from many threads only queue.
pub fn runs_on_gpu() -> bool {
    backend() != Backend::Mock && device().is_ok_and(|d| d.is_metal() || d.is_cuda())
}

/// Map `f` over `items`: in parallel on the CPU, in order on a GPU.
pub fn map_items<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync + Send) -> Vec<R> {
    use rayon::prelude::*;
    if runs_on_gpu() {
        items.iter().map(f).collect()
    } else {
        items.par_iter().map(f).collect()
    }
}

/// Checkpoints that commands such as `compare all` run under the active backend.
pub fn runnable_checkpoints() -> Vec<Checkpoint> {
    if backend() == Backend::Mock {
        return Checkpoint::all().to_vec();
    }
    let mut ready: Vec<Checkpoint> = Checkpoint::all()
        .iter()
        .copied()
        .filter(|&c| native_available(c))
        .collect();
    if ready
        .iter()
        .any(|c| Checkpoint::laya_checkpoints().contains(c))
    {
        ready.push(Checkpoint::AutoRoute);
    }
    if ready.is_empty() {
        // Nothing is installed: `auto` simulates everything, `native` reports the missing weights.
        return Checkpoint::all().to_vec();
    }
    ready
}

fn open_model_vb(
    dir: &Path,
    adapter_dir: Option<&Path>,
    device: &Device,
) -> Result<(
    VarBuilder<'static>,
    Option<Arc<super::adapter::PeftBackend>>,
)> {
    let st_path = weights_file(dir)?;
    if let Some(adir) = adapter_dir {
        let peft = Arc::new(super::adapter::PeftBackend::open(&st_path, adir)?);
        let vb = peft.into_var_builder(DType::F32, device);
        Ok((vb, Some(peft)))
    } else {
        // SAFETY: the file is memory-mapped read-only and is not modified while lemmata runs.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[st_path], DType::F32, device)? };
        Ok((vb, None))
    }
}

/// Load the model in `dir` once per process and share it across threads.
pub fn shared(ckpt: Checkpoint, dir: &Path) -> Result<Arc<NativeModel>> {
    shared_with_adapter(ckpt, dir, None)
}

/// What did not load, and what to do about it.
fn load_error(
    e: anyhow::Error,
    ckpt: Checkpoint,
    dir: &Path,
    adapter_dir: Option<&Path>,
) -> anyhow::Error {
    let what = match adapter_dir {
        Some(adir) => format!(
            "Failed to load {} with adapter {}",
            dir.display(),
            adir.display()
        ),
        // `ckpt` is only the family of another directory's model. And when the GPU is full, the
        // files are there, so a download does not help.
        None if dir != ckpt.local_dir() || is_gpu_full(&e) => {
            format!("Failed to load {}", dir.display())
        }
        None => format!(
            "Failed to load {ckpt} from {}. Run `lemmata models download {ckpt}` first, or pass `--backend mock` to simulate it.",
            dir.display()
        ),
    };
    e.context(what)
}

/// Load the model in `dir` (optionally with a PEFT `adapter_dir` merged in F32 at load time)
/// once per `(dir, adapter_dir)` pair and share it across threads.
pub fn shared_with_adapter(
    ckpt: Checkpoint,
    dir: &Path,
    adapter_dir: Option<&Path>,
) -> Result<Arc<NativeModel>> {
    if !has_native_impl(ckpt) {
        bail!(
            "lemmata has no native inference for {ckpt}. Run with --backend auto or mock to simulate it."
        );
    }
    let key = (dir.to_path_buf(), adapter_dir.map(Path::to_path_buf));
    // ponytail: one lock covers loading, so a second checkpoint waits while the first loads.
    let mut models = MODELS
        .get_or_init(Default::default)
        .lock()
        .map_err(|_| anyhow!("native model cache lock poisoned"))?;
    if let Some(m) = models.get(&key) {
        return Ok(m.clone());
    }
    let started = Instant::now();
    // A direct classifier brings its own heads, so it runs on any base encoder. A full
    // fine-tune's artifacts hold the encoder and its config, so they can stand in for `dir`.
    let direct = adapter_dir.or(Some(dir));
    let model = if let Some(adir) = direct.filter(|a| super::direct::is_direct_classifier(a)) {
        super::direct::DirectModel::load(dir, adir).map(|m| NativeModel::Direct(Box::new(m)))
    } else {
        match ckpt {
            Checkpoint::English | Checkpoint::Multilingual | Checkpoint::TypedDecisions => {
                LayaModel::load_with_adapter(dir, adapter_dir)
                    .map(|m| NativeModel::Laya(Box::new(m)))
            }
            Checkpoint::EuroBert | Checkpoint::NeoBert => {
                MlmModel::load_with_adapter(ckpt, dir, adapter_dir)
                    .map(|m| NativeModel::Mlm(Box::new(m)))
            }
            Checkpoint::Remote => Err(anyhow!(
                "this needs the weights, and the model is on a server. Use a local model"
            )),
            _ => {
                NliModel::load_with_adapter(dir, adapter_dir).map(|m| NativeModel::Nli(Box::new(m)))
            }
        }
    }
    .map_err(|e| load_error(e, ckpt, dir, adapter_dir))?;
    match adapter_dir {
        Some(adir) => eprintln!(
            "🔧 Loaded {} + adapter {} in {:.0} ms",
            dir.display(),
            adir.display(),
            started.elapsed().as_secs_f64() * 1000.0
        ),
        None => eprintln!(
            "🔧 Loaded {} in {:.0} ms",
            dir.display(),
            started.elapsed().as_secs_f64() * 1000.0
        ),
    }
    let model = Arc::new(model);
    models.insert(key, model.clone());
    Ok(model)
}

/// Drop every cached model. Callers that use one checkpoint at a time call this between
/// checkpoints, so memory holds one model instead of all of them.
pub fn release_models() {
    if let Some(models) = MODELS.get()
        && let Ok(mut models) = models.lock()
    {
        models.clear();
    }
}

/// One scoring call: a state text, a question, and its rendered options.
pub struct ScoreRequest<'a> {
    pub state: &'a str,
    pub question: &'a Question,
    /// The question's id in the schema, when the caller knows it. A direct classifier picks the
    /// question's head by it.
    pub question_id: Option<&'a str>,
    pub options: &'a [String],
    pub strategy: ChunkStrategy,
    pub hypothesis_template: Option<&'a str>,
    pub multi_label: bool,
}

/// Raw (pre-temperature) logit per option, and the real number of tokens the model read.
pub struct Scored {
    pub logits: Vec<f64>,
    pub input_tokens: usize,
    /// Each window's evidence, in window order, when the state was read in several windows.
    pub evidence: Vec<Evidence>,
}

/// A loaded native model.
pub enum NativeModel {
    Laya(Box<LayaModel>),
    Nli(Box<NliModel>),
    Mlm(Box<MlmModel>),
    /// A fine-tuned encoder with one linear head per question (`direct_classifier`).
    Direct(Box<super::direct::DirectModel>),
}

impl NativeModel {
    pub fn score(&self, req: &ScoreRequest) -> Result<Scored> {
        Ok(self.score_batch(std::slice::from_ref(req))?.remove(0))
    }

    /// Mean-pooled final hidden states of the encoder for `text`, for linear probes. Long text
    /// is split with `strategy` like scoring, and the window embeddings are averaged.
    pub fn embed(&self, text: &str, strategy: ChunkStrategy) -> Result<Vec<f32>> {
        let windows: Vec<Vec<f32>> = match self {
            Self::Laya(m) => {
                let ids = m.encode(&text.replace(&m.mask_token, " "))?;
                state_windows_capped(&ids, m.max_len.saturating_sub(2), strategy, m.max_windows)
                    .iter()
                    .map(|w| mean_hidden(&m.encoder, &m.device, &framed(m.cls_id, w, m.sep_id)))
                    .collect::<Result<_>>()?
            }
            Self::Nli(m) => {
                let ids = m.encode(text)?;
                state_windows_capped(&ids, m.max_len.saturating_sub(2), strategy, m.max_windows)
                    .iter()
                    .map(|w| m.mean_hidden(&framed(m.frame.first, w, m.frame.last)))
                    .collect::<Result<_>>()?
            }
            Self::Mlm(m) => {
                let ids = m.encode(text)?;
                let room = m.max_len.saturating_sub(m.prefix.len() + m.suffix.len());
                state_windows_capped(&ids, room, strategy, m.max_windows)
                    .iter()
                    .map(|w| {
                        m.encoder
                            .mean_hidden(&[&m.prefix[..], w, &m.suffix[..]].concat())
                    })
                    .collect::<Result<_>>()?
            }
            Self::Direct(m) => m.window_embeddings(text, strategy)?,
        };
        let n = windows.len().max(1) as f32;
        let mut mean = vec![0.0; windows.first().map_or(0, Vec::len)];
        for w in &windows {
            for (m, v) in mean.iter_mut().zip(w) {
                *m += v / n;
            }
        }
        if !mean.iter().all(|v| v.is_finite()) {
            bail!(
                "The model computed an embedding that is not a number. Its weights or its config.json are damaged: download it again, or train it again."
            );
        }
        Ok(mean)
    }

    /// Tokens per window: `--max-len`, else the fine-tuned length, else the model's default.
    pub fn max_len(&self) -> usize {
        match self {
            Self::Laya(m) => m.max_len,
            Self::Nli(m) => m.max_len,
            Self::Mlm(m) => m.max_len,
            Self::Direct(m) => m.max_len(),
        }
    }

    /// Score several questions about the same text. Laya runs them all in one forward pass.
    pub fn score_batch(&self, reqs: &[ScoreRequest]) -> Result<Vec<Scored>> {
        match self {
            Self::Laya(m) => m.score_batch(reqs),
            Self::Nli(m) => m.score_batch(reqs),
            Self::Mlm(m) => reqs.iter().map(|r| m.score(r)).collect(),
            Self::Direct(m) => m.score_batch(reqs),
        }
    }
}

/// Split the state tokens into the windows the model reads, each at most `room` tokens.
///
/// Head+tail keeps the first quarter and the last three quarters of the budget, as in
/// Sun et al. 2019 (128 + 382 of 510). Sliding windows overlap by a third and are pooled.
pub fn state_windows(state: &[u32], room: usize, strategy: ChunkStrategy) -> Vec<Vec<u32>> {
    state_windows_capped(state, room, strategy, 0)
}

/// [`state_windows`] with at most `max_windows` sliding windows (0: no limit). When more are
/// needed, `max_windows` windows are spread evenly from the start to the end, so the head and
/// the tail are always kept. `train.py` slices with the same rules; the
/// `tests/fixtures/chunking_parity.json` fixture holds both to them.
pub fn state_windows_capped<T: Clone>(
    state: &[T],
    room: usize,
    strategy: ChunkStrategy,
    max_windows: usize,
) -> Vec<Vec<T>> {
    let n = state.len();
    if n <= room || room == 0 {
        return vec![state[..n.min(room)].to_vec()];
    }
    match strategy {
        ChunkStrategy::TruncatePrefix => vec![state[..room].to_vec()],
        ChunkStrategy::HeadTail => {
            let head = room / 4;
            vec![[&state[..head], &state[n - (room - head)..]].concat()]
        }
        ChunkStrategy::SlidingWindow => {
            let step = (room * 2 / 3).max(1);
            let mut starts = vec![0];
            while starts[starts.len() - 1] + room < n {
                starts.push(starts[starts.len() - 1] + step);
            }
            if max_windows > 0 && starts.len() > max_windows {
                let last = n - room;
                starts = (0..max_windows)
                    .map(|i| i * last / (max_windows - 1).max(1))
                    .collect();
            }
            starts
                .into_iter()
                .map(|s| state[s..(s + room).min(n)].to_vec())
                .collect()
        }
    }
}

/// A text's token windows and, when there are several, each window's byte span `[start, end)` in
/// the text.
pub type Windows = (Vec<Vec<u32>>, Vec<[usize; 2]>);

/// `text`'s tokens cut into windows by [`state_windows_capped`] and, when there are several, each
/// window's byte span `[start, end)` in `text`, from the offsets of the same encoding. No room for
/// a text that has tokens is an error: the model would answer about an empty one.
pub fn text_windows(
    tokenizer: &Tokenizer,
    text: &str,
    room: usize,
    strategy: ChunkStrategy,
    max_windows: usize,
) -> Result<Windows> {
    let enc = tokenizer.encode(text, false).map_err(|e| anyhow!(e))?;
    if room == 0 && !enc.is_empty() {
        bail!(
            "The question, its options, and its hypothesis or prompt fill the model's whole window, so there is no room for the text. Shorten them, or raise --max-len if the model reads more tokens."
        );
    }
    let windows = state_windows_capped(enc.get_ids(), room, strategy, max_windows);
    let spans = if windows.len() > 1 {
        // Only sliding windows come several at a time, each one run of consecutive tokens.
        state_windows_capped(enc.get_offsets(), room, strategy, max_windows)
            .iter()
            .map(|w| [w.first().map_or(0, |o| o.0), w.last().map_or(0, |o| o.1)])
            .collect()
    } else {
        Vec::new()
    };
    Ok((windows, spans))
}

/// Byte offsets into `text.replace(token, " ")` moved back onto `text`: each replaced token before
/// an offset is `token.len() - 1` bytes longer than the space that stood in for it.
fn unreplace_offsets(text: &str, token: &str, offsets: &mut [usize]) {
    let grow = token.len().saturating_sub(1);
    // Where each space landed in the replaced text.
    let spaces: Vec<usize> = text
        .match_indices(token)
        .enumerate()
        .map(|(i, (at, _))| at - i * grow)
        .collect();
    for o in offsets {
        *o += grow * spaces.partition_point(|&s| s < *o);
    }
}

pub(super) fn framed(first: u32, body: &[u32], last: u32) -> Vec<u32> {
    let mut ids = Vec::with_capacity(body.len() + 2);
    ids.push(first);
    ids.extend_from_slice(body);
    ids.push(last);
    ids
}

/// `seqs` padded to the longest one, (batch, seq), and their attention mask (F32, 1 on real
/// tokens). `vocab` is the number of tokens in the model's table: an id past it is an error, because
/// on a GPU that lookup breaks every later call of the process.
pub(super) fn padded(seqs: &[Vec<u32>], vocab: usize, device: &Device) -> Result<(Tensor, Tensor)> {
    if let Some(id) = seqs.iter().flatten().find(|&&id| id as usize >= vocab) {
        bail!(
            "tokenizer.json has a token with id {id}, but the model reads ids below {vocab}. They are not from the same model: download it again."
        );
    }
    let len = seqs.iter().map(Vec::len).max().unwrap_or(0);
    let mut ids = Vec::with_capacity(seqs.len() * len);
    let mut mask = Vec::with_capacity(seqs.len() * len);
    for seq in seqs {
        ids.extend_from_slice(seq);
        // The mask hides the padding from attention and from the pooling, so its id is moot.
        ids.extend(std::iter::repeat_n(0, len - seq.len()));
        mask.extend((0..len).map(|i| if i < seq.len() { 1f32 } else { 0f32 }));
    }
    let shape = (seqs.len(), len);
    Ok((
        Tensor::from_vec(ids, shape, device)?,
        Tensor::from_vec(mask, shape, device)?,
    ))
}

/// The special tokens around two texts, `first text between.. second last`, and the second text's
/// token type.
pub(super) struct PairFrame {
    pub(super) first: u32,
    pub(super) between: Vec<u32>,
    pub(super) last: u32,
    second_type: u32,
}

impl PairFrame {
    /// The frame that `tokenizer` itself puts around two texts. RoBERTa's has two separators
    /// between them, and transformers names some tokenizers' special tokens in code, so their
    /// tokenizer_config.json does not.
    pub(super) fn of(tokenizer: &Tokenizer) -> Result<Self> {
        let pair = tokenizer.encode(("a", "b"), true).map_err(|e| anyhow!(e))?;
        let special: Vec<usize> = (0..pair.len())
            .filter(|&i| pair.get_special_tokens_mask()[i] == 1)
            .collect();
        let ids = pair.get_ids();
        match special[..] {
            [0, ref between @ .., last] if last + 1 == ids.len() && !between.is_empty() => {
                Ok(Self {
                    first: ids[0],
                    between: between.iter().map(|&i| ids[i]).collect(),
                    last: ids[last],
                    second_type: pair.get_type_ids()[last],
                })
            }
            _ => {
                bail!("tokenizer.json puts no special tokens before, between, and after two texts")
            }
        }
    }
}

/// Mean over tokens of a ModernBERT encoder's final hidden states for one unpadded sequence.
fn mean_hidden(encoder: &ModernBert, device: &Device, ids: &[u32]) -> Result<Vec<f32>> {
    let input = Tensor::new(ids, device)?.unsqueeze(0)?;
    let mask = Tensor::ones((1, ids.len()), DType::F32, device)?;
    Ok(encoder
        .forward(&input, &mask)?
        .squeeze(0)?
        .mean(0)?
        .to_vec1::<f32>()?)
}

/// One request's scores: its windows' option logits pooled by [`pool_window_logits`], with each
/// window's evidence when there are several. `spans` are the windows' byte spans in the state.
pub(super) fn pooled(per_window: &[Vec<f64>], spans: &[[usize; 2]], input_tokens: usize) -> Scored {
    let logits = pool_window_logits(per_window);
    let evidence = window_evidence(per_window, spans, &window_weights(per_window), &logits);
    Scored {
        logits,
        input_tokens,
        evidence,
    }
}

/// One pre-norm `nn.TransformerEncoderLayer` (ReLU feed-forward) of the decision head.
struct HeadLayer {
    norm1: LayerNorm,
    in_proj: Linear,
    out_proj: Linear,
    norm2: LayerNorm,
    linear1: Linear,
    linear2: Linear,
    n_heads: usize,
}

impl HeadLayer {
    fn load(vb: VarBuilder, d: usize) -> candle_core::Result<Self> {
        let attn = vb.pp("self_attn");
        Ok(Self {
            norm1: candle_nn::layer_norm(d, 1e-5, vb.pp("norm1"))?,
            in_proj: Linear::new(
                attn.get((3 * d, d), "in_proj_weight")?,
                Some(attn.get(3 * d, "in_proj_bias")?),
            ),
            out_proj: candle_nn::linear(d, d, attn.pp("out_proj"))?,
            norm2: candle_nn::layer_norm(d, 1e-5, vb.pp("norm2"))?,
            linear1: candle_nn::linear(d, 4 * d, vb.pp("linear1"))?,
            linear2: candle_nn::linear(4 * d, d, vb.pp("linear2"))?,
            n_heads: (d / 64).max(1),
        })
    }

    /// `x` is (batch, seq, d). `key_bias` is (batch, 1, 1, seq): 0 for real tokens and a large
    /// negative value for padding, so no query attends to padding.
    fn forward(&self, x: &Tensor, key_bias: &Tensor) -> candle_core::Result<Tensor> {
        let (b, t, d) = x.dims3()?;
        let hd = d / self.n_heads;
        let qkv = x
            .apply(&self.norm1)?
            .apply(&self.in_proj)?
            .reshape((b, t, 3, self.n_heads, hd))?
            .permute((2, 0, 3, 1, 4))?;
        let q = qkv.get(0)?.contiguous()?;
        let k = qkv.get(1)?.contiguous()?;
        let v = qkv.get(2)?.contiguous()?;
        let att = (q.matmul(&k.t()?)? / (hd as f64).sqrt())?.broadcast_add(key_bias)?;
        let att = candle_nn::ops::softmax_last_dim(&att)?;
        let ctx = att.matmul(&v)?.transpose(1, 2)?.reshape((b, t, d))?;
        let x = (x + ctx.apply(&self.out_proj)?)?;
        let ff = x
            .apply(&self.norm2)?
            .apply(&self.linear1)?
            .relu()?
            .apply(&self.linear2)?;
        x + ff
    }
}

/// A loaded Laya checkpoint.
pub struct LayaModel {
    tokenizer: Tokenizer,
    encoder: ModernBert,
    head: Vec<HeadLayer>,
    type_emb: Embedding,
    scorer_norm: LayerNorm,
    scorer_hidden: Linear,
    scorer_out: Linear,
    max_len: usize,
    head_max_len: usize,
    /// Sliding windows per text the model was fine-tuned with (0: no limit).
    max_windows: usize,
    cls_id: u32,
    sep_id: u32,
    mask_id: u32,
    pad_id: u32,
    mask_token: String,
    device: Device,
}

/// Load a tokenizer with its padding and truncation turned off. lemmata builds and cuts every
/// sequence itself, and some tokenizer.json files pad each encoding to a fixed length.
pub fn load_tokenizer(path: &Path) -> Result<Tokenizer> {
    let mut tokenizer = Tokenizer::from_file(path).map_err(|e| anyhow!(e))?;
    tokenizer.with_padding(None);
    tokenizer.with_truncation(None).map_err(|e| anyhow!(e))?;
    Ok(tokenizer)
}

pub(super) fn read_json(path: &Path) -> Result<serde_json::Value> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("Malformed JSON in {}", path.display()))
}

pub(super) fn json_usize(v: &serde_json::Value, key: &str) -> Result<usize> {
    v.get(key)
        .and_then(|x| x.as_u64())
        .map(|x| x as usize)
        .ok_or_else(|| anyhow!("missing integer field '{key}'"))
}

/// Map a transformers ModernBERT config (v4 or v5 rope keys) to candle's config.
pub(super) fn encoder_config(raw: &serde_json::Value) -> Result<EncoderConfig> {
    let rope = |kind: &str, legacy: &str, default: f64| {
        raw.pointer(&format!("/rope_parameters/{kind}/rope_theta"))
            .or_else(|| raw.get(legacy))
            .and_then(|v| v.as_f64())
            .unwrap_or(default)
    };
    let mut cfg = raw.clone();
    cfg["global_rope_theta"] = rope("full_attention", "global_rope_theta", 160_000.0).into();
    cfg["local_rope_theta"] = rope("sliding_attention", "local_rope_theta", 10_000.0).into();
    if let Some(obj) = cfg.as_object_mut() {
        // The decision head replaces the MLM classifier, so drop the classifier fields.
        obj.retain(|k, _| !k.starts_with("classifier_") && k != "id2label" && k != "label2id");
    }
    Ok(serde_json::from_value(cfg)?)
}

impl LayaModel {
    /// Load a checkpoint directory laid out like `convaiinnovations/laya`.
    pub fn load(dir: &Path) -> Result<Self> {
        Self::load_with_adapter(dir, None)
    }

    /// Load a Laya checkpoint directory (supporting both nested `encoder/`/`tokenizer/` and flat
    /// layouts) with an optional PEFT `adapter_dir`.
    pub fn load_with_adapter(dir: &Path, adapter_dir: Option<&Path>) -> Result<Self> {
        let agent_cfg_path = adapter_dir
            .map(|a| a.join("rl_agent_config.json"))
            .filter(|p| p.exists())
            .unwrap_or_else(|| dir.join("rl_agent_config.json"));
        let agent_cfg = read_json(&agent_cfg_path)?;
        let enc_cfg_path = if dir.join("encoder/config.json").exists() {
            dir.join("encoder/config.json")
        } else {
            dir.join("config.json")
        };
        let enc_raw = read_json(&enc_cfg_path)?;
        let tok_cfg_path = if dir.join("tokenizer/tokenizer_config.json").exists() {
            dir.join("tokenizer/tokenizer_config.json")
        } else {
            dir.join("tokenizer_config.json")
        };
        let tok_cfg = read_json(&tok_cfg_path)?;
        let enc_cfg = encoder_config(&enc_raw)?;
        let d = enc_cfg.hidden_size;

        let tok_path = if dir.join("tokenizer/tokenizer.json").exists() {
            dir.join("tokenizer/tokenizer.json")
        } else {
            dir.join("tokenizer.json")
        };
        let tokenizer = load_tokenizer(&tok_path)?;
        let special = |key: &str| -> Result<(String, u32)> {
            let tok = tok_cfg
                .get(key)
                .and_then(|v| v.as_str().or_else(|| v.get("content")?.as_str()))
                .ok_or_else(|| anyhow!("tokenizer_config.json has no {key}"))?;
            let id = tokenizer
                .token_to_id(tok)
                .ok_or_else(|| anyhow!("{key} '{tok}' is not in the vocabulary"))?;
            Ok((tok.to_string(), id))
        };
        let (_, cls_id) = special("cls_token")?;
        let (_, sep_id) = special("sep_token")?;
        let (mask_token, mask_id) = special("mask_token")?;
        let (_, pad_id) = special("pad_token")?;

        let device = device()?;
        let (vb, peft) = open_model_vb(dir, adapter_dir, &device)?;
        // candle names the encoder weights `model.*`. Laya stores them as `encoder.*`.
        let encoder = ModernBert::load(
            vb.clone()
                .rename_f(|name| name.replacen("model.", "encoder.", 1)),
            &enc_cfg,
        )?;
        let head = (0..json_usize(&agent_cfg, "head_layers")?)
            .map(|i| HeadLayer::load(vb.pp(format!("head.layers.{i}")), d))
            .collect::<candle_core::Result<Vec<_>>>()?;
        let type_emb = candle_nn::embedding(3, d, vb.pp("type_emb"))?;
        let scorer_norm = candle_nn::layer_norm(d, 1e-5, vb.pp("scorer.0"))?;
        let scorer_hidden = candle_nn::linear(d, d, vb.pp("scorer.1"))?;
        let scorer_out = candle_nn::linear(d, 1, vb.pp("scorer.3"))?;

        if let Some(p) = peft {
            p.verify_all_consumed()?;
        }

        let manifest = adapter_dir
            .and_then(super::adapter::TrainingManifest::load_opt)
            .or_else(|| super::adapter::TrainingManifest::load_opt(dir));
        let default = json_usize(&agent_cfg, "max_len")?;
        let max_len = window_len(
            max_len_override(),
            manifest.as_ref().and_then(|m| m.base_model.max_len),
            default,
            position_limit(&enc_raw).unwrap_or(default),
        );
        let max_windows = trained_max_windows(manifest.as_ref());
        let head_max_len = manifest
            .as_ref()
            .and_then(|m| m.base_model.head_max_len)
            .unwrap_or(json_usize(&agent_cfg, "head_max_len")?);

        Ok(Self {
            tokenizer,
            encoder,
            head,
            type_emb,
            scorer_norm,
            scorer_hidden,
            scorer_out,
            max_len,
            head_max_len,
            max_windows,
            cls_id,
            sep_id,
            mask_id,
            pad_id,
            mask_token,
            device,
        })
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow!(e))?
            .get_ids()
            .to_vec())
    }

    /// The state's windows, read with each mask token replaced by a space (Laya would take it for
    /// an option marker), and their byte spans in `state` itself.
    fn windows(&self, state: &str, room: usize, strategy: ChunkStrategy) -> Result<Windows> {
        let mask = self.mask_token.as_str();
        let replaced = state.replace(mask, " ");
        let (windows, mut spans) =
            text_windows(&self.tokenizer, &replaced, room, strategy, self.max_windows)?;
        unreplace_offsets(state, mask, spans.as_flattened_mut());
        Ok((windows, spans))
    }

    /// `[CLS] <type> question: <instructions> [SEP] [MASK] opt0 [MASK] opt1 ... [SEP]`, the part
    /// before the state. Returns the token IDs and the position of each option's `[MASK]` marker.
    fn build_prefix(
        &self,
        qtype: QuestionType,
        instructions: &str,
        options: &[String],
    ) -> Result<(Vec<u32>, Vec<usize>)> {
        let mask = self.mask_token.as_str();
        let qname = match qtype {
            QuestionType::Choice => "choice",
            QuestionType::Score => "score",
            QuestionType::Noul => "noul",
        };
        let head_ids = self.encode(&format!(
            "{qname} question: {}",
            instructions.replace(mask, " ")
        ))?;
        let mut opt_ids = options
            .iter()
            .map(|o| {
                let text = self.encode(&format!(" {}", o.replace(mask, " ")))?;
                let mut ids = vec![self.mask_id];
                ids.extend(text.into_iter().take(MAX_OPTION_TOKENS));
                Ok(ids)
            })
            .collect::<Result<Vec<_>>>()?;

        let used = |o: &[Vec<u32>]| o.iter().map(Vec::len).sum::<usize>() as i64;
        let mut opt_budget = self.head_max_len as i64 - used(&opt_ids);
        if opt_budget < 16 {
            // Too many or too long options: shrink every option text evenly.
            let per = (self.head_max_len.saturating_sub(16) / opt_ids.len().max(1)).max(4);
            opt_ids.iter_mut().for_each(|o| o.truncate(per));
            opt_budget = self.head_max_len as i64 - used(&opt_ids);
        }
        let head_len = head_ids.len().min(opt_budget.max(8) as usize);

        let mut ids = vec![self.cls_id];
        ids.extend_from_slice(&head_ids[..head_len]);
        ids.push(self.sep_id);
        let mut markers = Vec::with_capacity(opt_ids.len());
        for o in &opt_ids {
            markers.push(ids.len());
            ids.extend_from_slice(o);
        }
        ids.push(self.sep_id);
        Ok((ids, markers))
    }

    /// Tokens left for the state after the prefix and the final `[SEP]`.
    fn state_room(&self, prefix_len: usize) -> usize {
        self.max_len.saturating_sub(prefix_len + 1)
    }

    fn with_state(
        &self,
        prefix: &[u32],
        markers: &[usize],
        state: &[u32],
    ) -> (Vec<u32>, Vec<usize>) {
        let mut ids = prefix.to_vec();
        ids.extend_from_slice(state);
        ids.push(self.sep_id);
        ids.truncate(self.max_len);
        let markers = markers
            .iter()
            .copied()
            .filter(|&m| m < self.max_len)
            .collect();
        (ids, markers)
    }

    /// Upstream `build_sequence`: the prefix, then the state cut to fit, then `[SEP]`.
    pub fn build_sequence(
        &self,
        state: &str,
        qtype: QuestionType,
        instructions: &str,
        options: &[String],
    ) -> Result<(Vec<u32>, Vec<usize>)> {
        let (prefix, markers) = self.build_prefix(qtype, instructions, options)?;
        let state_ids = self.encode(&state.replace(&self.mask_token, " "))?;
        let room = self.state_room(prefix.len());
        Ok(self.with_state(&prefix, &markers, &state_ids[..state_ids.len().min(room)]))
    }

    /// Raw (pre-temperature) logit per option, in `options` order, for a truncated state.
    pub fn option_logits(
        &self,
        state: &str,
        qtype: QuestionType,
        instructions: &str,
        options: &[String],
    ) -> Result<Vec<f64>> {
        let (ids, markers) = self.build_sequence(state, qtype, instructions, options)?;
        Ok(self.forward_batch(&[(ids, markers, qtype)])?.remove(0))
    }

    /// Every question's windows go into one padded forward pass, then each question pools its
    /// own windows.
    fn score_batch(&self, reqs: &[ScoreRequest]) -> Result<Vec<Scored>> {
        let mut out: Vec<Option<Scored>> = (0..reqs.len()).map(|_| None).collect();
        let mut fitting = Vec::new();
        for (i, req) in reqs.iter().enumerate() {
            let lens = self.option_lengths(req.options)?;
            if lens.iter().sum::<usize>() + 16 > self.head_max_len {
                out[i] = Some(self.score_tournament(req, &lens)?);
            } else {
                fitting.push(i);
            }
        }
        let fitted = self.score_fitting(&fitting.iter().map(|&i| &reqs[i]).collect::<Vec<_>>())?;
        for (i, scored) in fitting.into_iter().zip(fitted) {
            out[i] = Some(scored);
        }
        Ok(out.into_iter().flatten().collect())
    }

    /// Tokens each option takes in the prefix: its `[MASK]` marker plus up to 48 text tokens.
    fn option_lengths(&self, options: &[String]) -> Result<Vec<usize>> {
        options
            .iter()
            .map(|o| {
                let text = self.encode(&format!(" {}", o.replace(&self.mask_token, " ")))?;
                Ok(1 + text.len().min(MAX_OPTION_TOKENS))
            })
            .collect()
    }

    /// Upstream shrinks every option evenly when the options overflow `head_max_len`, which cuts
    /// Banking77's 77 labels to 2 tokens each. Instead, score groups that fit, then score the
    /// leaders together. Eliminated options keep their first-round order, below every finalist.
    fn score_tournament(&self, req: &ScoreRequest, lens: &[usize]) -> Result<Scored> {
        let budget = self.head_max_len.saturating_sub(16);
        // An option longer than a round would play every round alone, and none could be a
        // finalist. Cut all of them evenly instead, as upstream and train.py do.
        if lens.iter().any(|&l| l > budget) {
            return Ok(self.score_fitting(&[req])?.remove(0));
        }
        let fits = |idx: &[usize]| idx.iter().map(|&i| lens[i]).sum::<usize>() <= budget;
        let mut groups: Vec<Vec<usize>> = vec![Vec::new()];
        for i in 0..lens.len() {
            let mut candidate = groups.last().cloned().unwrap_or_default();
            candidate.push(i);
            if fits(&candidate) || groups.last().is_some_and(Vec::is_empty) {
                *groups.last_mut().unwrap() = candidate;
            } else {
                groups.push(vec![i]);
            }
        }
        // Avoid a solo 1-option trailing group when the previous group has room to share one option,
        // so Laya's cross-option self-attention always compares at least two options per round.
        if groups.len() >= 2 && groups.last().is_some_and(|g| g.len() == 1) {
            let prev_idx = groups.len() - 2;
            if groups[prev_idx].len() >= 3
                && let Some(&moved) = groups[prev_idx].last()
            {
                let mut new_last = vec![moved];
                new_last.extend_from_slice(&groups[prev_idx + 1]);
                if fits(&new_last) {
                    groups[prev_idx].pop();
                    groups[prev_idx + 1] = new_last;
                }
            }
        }
        let round = |group: &[usize]| -> Vec<String> {
            group.iter().map(|&i| req.options[i].clone()).collect()
        };

        let group_options: Vec<Vec<String>> = groups.iter().map(|g| round(g)).collect();
        let first: Vec<ScoreRequest> = group_options
            .iter()
            .map(|options| ScoreRequest { options, ..*req })
            .collect();
        let mut r1 = vec![f64::NEG_INFINITY; lens.len()];
        let mut input_tokens = 0;
        for (group, scored) in groups
            .iter()
            .zip(self.score_fitting(&first.iter().collect::<Vec<_>>())?)
        {
            input_tokens += scored.input_tokens;
            // Mean-center each round-1 group's logits so cross-group finalist ranking is invariant
            // to group-size baseline shifts.
            let mean = if scored.logits.is_empty() {
                0.0
            } else {
                scored.logits.iter().sum::<f64>() / scored.logits.len() as f64
            };
            for (&i, z) in group.iter().zip(scored.logits) {
                r1[i] = z - mean;
            }
        }

        // Finalists: the best first-round options that fit in one prefix, in their original order.
        let mut ranked: Vec<usize> = (0..lens.len()).collect();
        ranked.sort_by(|&a, &b| r1[b].total_cmp(&r1[a]));
        let mut finalists = Vec::new();
        for &i in &ranked {
            let mut next = finalists.clone();
            next.push(i);
            if !fits(&next) {
                continue;
            }
            finalists = next;
        }
        finalists.sort_unstable();
        let final_options = round(&finalists);
        let last = ScoreRequest {
            options: &final_options,
            ..*req
        };
        let scored = self.score_fitting(&[&last])?.remove(0);
        input_tokens += scored.input_tokens;

        let mut logits = r1.clone();
        let lowest_final = scored.logits.iter().copied().fold(f64::INFINITY, f64::min);
        let best_out = (0..lens.len())
            .filter(|i| !finalists.contains(i))
            .map(|i| r1[i])
            .fold(f64::NEG_INFINITY, f64::max);
        let offset = if best_out.is_finite() {
            best_out - lowest_final + 5.0
        } else {
            0.0
        };
        for z in logits.iter_mut() {
            *z -= offset;
        }
        for (&i, z) in finalists.iter().zip(scored.logits) {
            logits[i] = z;
        }
        // The winner is a finalist, so the final round's windows hold the evidence.
        Ok(Scored {
            logits,
            input_tokens,
            evidence: scored.evidence,
        })
    }

    /// Requests whose options fit in the prefix: every window of every request in one pass.
    fn score_fitting(&self, reqs: &[&ScoreRequest]) -> Result<Vec<Scored>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        let mut seqs = Vec::new();
        let mut owner = Vec::new();
        let mut spans = Vec::with_capacity(reqs.len());
        for (i, req) in reqs.iter().enumerate() {
            let q = req.question;
            let (prefix, markers) = self.build_prefix(q.qtype, &q.instructions, req.options)?;
            let (windows, window_spans) =
                self.windows(req.state, self.state_room(prefix.len()), req.strategy)?;
            spans.push(window_spans);
            for window in windows {
                let (ids, m) = self.with_state(&prefix, &markers, &window);
                if m.len() != req.options.len() {
                    bail!(
                        "{} options do not fit in head_max_len={} tokens",
                        req.options.len(),
                        self.head_max_len
                    );
                }
                seqs.push((ids, m, q.qtype));
                owner.push(i);
            }
        }
        let tokens: Vec<usize> = seqs.iter().map(|(ids, _, _)| ids.len()).collect();
        let mut per_req: Vec<(Vec<Vec<f64>>, usize)> = vec![(Vec::new(), 0); reqs.len()];
        // All windows of all questions go through `forward_batch`, whose passes are cut by length
        // under MAX_PASS_TOKENS.
        for ((logits, i), n) in self
            .forward_batch(&seqs)?
            .into_iter()
            .zip(owner)
            .zip(tokens)
        {
            per_req[i].0.push(logits);
            per_req[i].1 += n;
        }
        Ok(per_req
            .into_iter()
            .zip(spans)
            .map(|((windows, input_tokens), spans)| pooled(&windows, &spans, input_tokens))
            .collect())
    }

    /// Raw option logits for several `(ids, markers, qtype)` sequences, in padded passes.
    fn forward_batch(
        &self,
        seqs: &[(Vec<u32>, Vec<usize>, QuestionType)],
    ) -> Result<Vec<Vec<f64>>> {
        in_passes(seqs, |s| s.0.len(), |chunk| self.forward_pass(chunk))
    }

    fn forward_pass(&self, seqs: &[(Vec<u32>, Vec<usize>, QuestionType)]) -> Result<Vec<Vec<f64>>> {
        let dev = &self.device;
        let (b, t) = (
            seqs.len(),
            seqs.iter().map(|s| s.0.len()).max().unwrap_or(0),
        );
        let mut ids = Vec::with_capacity(b * t);
        let mut mask = Vec::with_capacity(b * t);
        for (seq, _, _) in seqs {
            ids.extend_from_slice(seq);
            ids.extend(std::iter::repeat_n(self.pad_id, t - seq.len()));
            mask.extend((0..t).map(|i| if i < seq.len() { 1f32 } else { 0f32 }));
        }
        let input = Tensor::from_vec(ids, (b, t), dev)?;
        let mask = Tensor::from_vec(mask, (b, t), dev)?;
        // Upstream QTYPES order: choice = 0, score = 1, noul = 2.
        let qtypes = Tensor::new(seqs.iter().map(|s| s.2 as u32).collect::<Vec<_>>(), dev)?;
        let key_bias = ((mask.ones_like()? - &mask)? * -1e9)?.reshape((b, 1, 1, t))?;

        let mut h = self.encoder.forward(&input, &mask)?;
        h = h.broadcast_add(&self.type_emb.forward(&qtypes)?.unsqueeze(1)?)?;
        for layer in &self.head {
            h = layer.forward(&h, &key_bias)?;
        }
        // Gather every marker row from the flattened batch, then split per sequence.
        let rows: Vec<u32> = seqs
            .iter()
            .enumerate()
            .flat_map(|(i, s)| s.1.iter().map(move |&m| (i * t + m) as u32))
            .collect();
        let d = h.dim(2)?;
        let flat = h.reshape((b * t, d))?;
        let logits = flat
            .index_select(&Tensor::new(rows, dev)?, 0)?
            .apply(&self.scorer_norm)?
            .apply(&self.scorer_hidden)?
            .gelu_erf()?
            .apply(&self.scorer_out)?
            .squeeze(1)?
            .to_vec1::<f32>()?;
        let mut out = Vec::with_capacity(b);
        let mut at = 0;
        for (_, markers, _) in seqs {
            out.push(
                logits[at..at + markers.len()]
                    .iter()
                    .map(|&z| f64::from(z))
                    .collect(),
            );
            at += markers.len();
        }
        Ok(out)
    }
}

enum NliBackbone {
    /// `ModernBertForSequenceClassification`, rebuilt here: candle's version returns softmax
    /// output and drops its config when `label2id` holds integers.
    ModernBert {
        encoder: ModernBert,
        dense: Linear,
        norm: LayerNorm,
        classifier: Linear,
        mean_pool: bool,
    },
    /// `DebertaV2ForSequenceClassification` in parts, so probes can read the hidden states.
    Deberta {
        encoder: Box<DebertaV2Model>,
        pooler: Box<DebertaV2ContextPooler>,
        classifier: Linear,
    },
    Bert(Box<BertClassifier>),
}

/// A zero-shot NLI cross-encoder: scores (text, hypothesis) pairs as entailment.
pub struct NliModel {
    tokenizer: Tokenizer,
    backbone: NliBackbone,
    entail: usize,
    not_entail: usize,
    frame: PairFrame,
    vocab: usize,
    max_len: usize,
    max_windows: usize,
    device: Device,
}

impl NliModel {
    /// Load a Hugging Face `*ForSequenceClassification` NLI directory (ModernBERT, DeBERTa-v2/v3, or
    /// the BERT family).
    pub fn load(dir: &Path) -> Result<Self> {
        Self::load_with_adapter(dir, None)
    }

    /// Load a `*ForSequenceClassification` NLI directory with an optional PEFT `adapter_dir`.
    pub fn load_with_adapter(dir: &Path, adapter_dir: Option<&Path>) -> Result<Self> {
        let cfg_path = adapter_dir
            .map(|a| a.join("config.json"))
            .filter(|p| p.exists())
            .unwrap_or_else(|| dir.join("config.json"));
        let cfg = read_json(&cfg_path)?;
        let tok_cfg = read_json(&dir.join("tokenizer_config.json"))?;
        let tokenizer = load_tokenizer(&dir.join("tokenizer.json"))?;
        let special = |key: &str| -> Result<u32> {
            let tok = tok_cfg
                .get(key)
                .and_then(|v| v.as_str().or_else(|| v.get("content")?.as_str()))
                .ok_or_else(|| anyhow!("tokenizer_config.json has no {key}"))?;
            tokenizer
                .token_to_id(tok)
                .ok_or_else(|| anyhow!("{key} '{tok}' is not in the vocabulary"))
        };

        let labels: Vec<(usize, String)> = cfg
            .get("id2label")
            .and_then(|v| v.as_object())
            .ok_or_else(|| anyhow!("config.json has no id2label"))?
            .iter()
            .filter_map(|(k, v)| Some((k.parse().ok()?, v.as_str()?.to_lowercase())))
            .collect();
        if let Some((i, label)) = labels.iter().find(|(i, _)| *i >= labels.len()) {
            bail!(
                "id2label in config.json gives '{label}' the number {i}, but it has only {} labels, which count from 0. Correct it, or download the model again.",
                labels.len()
            );
        }
        let find =
            |pred: &dyn Fn(&str) -> bool| labels.iter().find(|(_, l)| pred(l)).map(|(i, _)| *i);
        let entail = find(&|l| l.starts_with("entail")).ok_or_else(|| {
            anyhow!(
                "id2label in config.json names no entailment label, so this classifier is not an NLI head. `lemmata finetune run --direct-head` trains a new head per question on its encoder."
            )
        })?;
        let not_entail = find(&|l| l.starts_with("contra") || l.starts_with("not"))
            .or_else(|| labels.iter().map(|(i, _)| *i).find(|&i| i != entail))
            .ok_or_else(|| anyhow!("id2label needs a second label"))?;

        let model_type = cfg.get("model_type").and_then(|v| v.as_str());
        let frame = if model_type.is_some_and(|t| bert::MODEL_TYPES.contains(&t)) {
            PairFrame::of(&tokenizer)?
        } else {
            PairFrame {
                first: special("cls_token")?,
                between: vec![special("sep_token")?],
                last: special("sep_token")?,
                second_type: 0,
            }
        };
        // BERT and ELECTRA look the type up in a table, and a GPU breaks on a lookup past it too.
        let types = json_usize(&cfg, "type_vocab_size").unwrap_or(2);
        if matches!(model_type, Some("bert" | "electra")) && frame.second_type as usize >= types {
            bail!(
                "tokenizer.json gives the second of two texts type {}, but the model reads types below {types}. They are not from the same model: download it again.",
                frame.second_type
            );
        }

        let device = device()?;
        let (vb, peft) = open_model_vb(dir, adapter_dir, &device)?;
        let backbone = match model_type {
            Some("modernbert") => {
                let enc_cfg = encoder_config(&cfg)?;
                let d = enc_cfg.hidden_size;
                let eps = cfg.get("norm_eps").and_then(|v| v.as_f64()).unwrap_or(1e-5);
                NliBackbone::ModernBert {
                    encoder: ModernBert::load(vb.clone(), &enc_cfg)?,
                    dense: candle_nn::linear_no_bias(d, d, vb.pp("head.dense"))?,
                    norm: candle_nn::layer_norm_no_bias(d, eps, vb.pp("head.norm"))?,
                    classifier: candle_nn::linear(d, labels.len(), vb.pp("classifier"))?,
                    mean_pool: cfg.get("classifier_pooling").and_then(|v| v.as_str())
                        == Some("mean"),
                }
            }
            Some("deberta-v2") => {
                let deb_cfg: DebertaConfig = serde_json::from_value(cfg.clone())?;
                let pooler = DebertaV2ContextPooler::load(vb.pp("deberta"), &deb_cfg)?;
                let classifier =
                    candle_nn::linear(pooler.output_dim()?, labels.len(), vb.pp("classifier"))?;
                NliBackbone::Deberta {
                    encoder: Box::new(DebertaV2Model::load(vb.pp("deberta"), &deb_cfg)?),
                    pooler: Box::new(pooler),
                    classifier,
                }
            }
            Some(family) if bert::MODEL_TYPES.contains(&family) => NliBackbone::Bert(Box::new(
                BertClassifier::load(&cfg, labels.len(), vb.clone())?,
            )),
            other => bail!("unsupported NLI model_type {other:?}"),
        };

        if let Some(p) = peft {
            p.verify_all_consumed()?;
        }

        let manifest = adapter_dir
            .and_then(super::adapter::TrainingManifest::load_opt)
            .or_else(|| super::adapter::TrainingManifest::load_opt(dir));
        let default = tok_cfg
            .get("model_max_length")
            .and_then(|v| v.as_u64())
            .map_or(DEFAULT_NLI_MAX_LEN, |n| {
                (n as usize).min(DEFAULT_NLI_MAX_LEN)
            });
        let max_len = window_len(
            max_len_override(),
            manifest.as_ref().and_then(|m| m.base_model.max_len),
            default,
            position_limit(&cfg).unwrap_or(default),
        );

        Ok(Self {
            backbone,
            entail,
            not_entail,
            frame,
            vocab: json_usize(&cfg, "vocab_size")?,
            max_len,
            max_windows: trained_max_windows(manifest.as_ref()),
            tokenizer,
            device,
        })
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow!(e))?
            .get_ids()
            .to_vec())
    }

    /// `[CLS] text [SEP] hypothesis [SEP]`, or RoBERTa's `<s> text </s></s> hypothesis </s>`, with
    /// only the text cut to fit (`only_first`).
    pub fn pair_ids(&self, text: &str, hypothesis: &str) -> Result<Vec<u32>> {
        let hyp = self.encode(hypothesis)?;
        let text = self.encode(text)?;
        let room = self.room(hyp.len());
        Ok(self.join(&text[..text.len().min(room)], &hyp))
    }

    /// Tokens left for the text beside a hypothesis of `hyp` tokens.
    fn room(&self, hyp: usize) -> usize {
        self.max_len
            .saturating_sub(hyp + 2 + self.frame.between.len())
    }

    fn join(&self, text: &[u32], hyp: &[u32]) -> Vec<u32> {
        let f = &self.frame;
        [&[f.first], text, &f.between, hyp, &[f.last]].concat()
    }

    /// The token types of padded pairs, which BERT and ELECTRA read: 0 up to the hypothesis.
    fn token_types(&self, seqs: &[Vec<u32>], len: usize) -> Result<Tensor> {
        let types: Vec<u32> = seqs
            .iter()
            .flat_map(|seq| {
                // The text can hold separators of its own, so take the last one before the end.
                // ponytail: one in a hypothesis moves the boundary. Pass the boundary along with
                // the ids if schemas ever hold a separator's text.
                let body = &seq[..seq.len().saturating_sub(1)];
                let end = body.iter().rposition(|&id| id == self.frame.last);
                (0..len).map(move |i| match end {
                    Some(end) if i > end => self.frame.second_type,
                    _ => 0,
                })
            })
            .collect();
        Ok(Tensor::from_vec(types, (seqs.len(), len), &self.device)?)
    }

    /// Mean over tokens of the encoder's final hidden states for one unpadded sequence.
    fn mean_hidden(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let (input, mask) = padded(&[ids.to_vec()], self.vocab, &self.device)?;
        let h = match &self.backbone {
            NliBackbone::ModernBert { encoder, .. } => encoder.forward(&input, &mask)?,
            NliBackbone::Deberta { encoder, .. } => encoder.forward(&input, None, None)?,
            NliBackbone::Bert(m) => m.encoder.forward(&input, None, None)?,
        };
        Ok(h.squeeze(0)?.mean(0)?.to_vec1::<f32>()?)
    }

    /// Raw classifier logits for one encoded pair, in `id2label` order.
    pub fn forward(&self, ids: &[u32]) -> Result<Vec<f64>> {
        let mut rows = self.forward_batch(&[ids.to_vec()])?;
        Ok(rows.remove(0))
    }

    /// Raw classifier logits for several encoded pairs, in padded passes. The attention mask and
    /// the pooling ignore the padding.
    pub fn forward_batch(&self, seqs: &[Vec<u32>]) -> Result<Vec<Vec<f64>>> {
        in_passes(seqs, Vec::len, |chunk| self.forward_pass(chunk))
    }

    fn forward_pass(&self, seqs: &[Vec<u32>]) -> Result<Vec<Vec<f64>>> {
        let (input, mask) = padded(seqs, self.vocab, &self.device)?;
        let logits = match &self.backbone {
            NliBackbone::ModernBert {
                encoder,
                dense,
                norm,
                classifier,
                mean_pool,
            } => {
                let h = encoder.forward(&input, &mask)?;
                let pooled = if *mean_pool {
                    let m = mask.unsqueeze(2)?;
                    h.broadcast_mul(&m)?.sum(1)?.broadcast_div(&m.sum(1)?)?
                } else {
                    h.get_on_dim(1, 0)?.contiguous()?
                };
                pooled
                    .apply(dense)?
                    .gelu_erf()?
                    .apply(norm)?
                    .apply(classifier)?
            }
            NliBackbone::Deberta {
                encoder,
                pooler,
                classifier,
            } => {
                let h = encoder.forward(&input, None, Some(mask.to_dtype(DType::I64)?))?;
                pooler.forward(&h)?.apply(classifier)?
            }
            NliBackbone::Bert(m) => {
                let types = self.token_types(seqs, input.dim(1)?)?;
                m.forward(&input, Some(&mask), Some(&types))?
            }
        };
        Ok(logits
            .to_vec2::<f32>()?
            .into_iter()
            .map(|row| row.into_iter().map(f64::from).collect())
            .collect())
    }

    /// Choice and score options get one hypothesis each, scored by the entailment logit, which
    /// the zero-shot pipeline softmaxes across labels. A `noul` question is one hypothesis (its
    /// statement) scored as [not entailment, entailment]. Multi-label choice uses entailment minus
    /// not-entailment, so a sigmoid gives the pipeline's per-label probability.
    /// Scores several requests. On a GPU every option pair of every window of every request goes
    /// into one batched forward call; on the CPU each window is its own call (see `nli_calls`).
    fn score_batch(&self, reqs: &[ScoreRequest]) -> Result<Vec<Scored>> {
        let mut pairs = Vec::new();
        // Per request: its windows, its hypotheses, and whether it is a single-statement `noul`.
        let mut shapes = Vec::with_capacity(reqs.len());
        for req in reqs {
            let q = req.question;
            // A `noul` question with false/true descriptions scores them as two competing
            // hypotheses, like a choice. Without descriptions, its statement is the one hypothesis.
            let noul_pair = q.qtype == QuestionType::Noul && q.noul_descriptions().is_some();
            let single = q.qtype == QuestionType::Noul && !noul_pair;
            let hypotheses: Vec<String> = if single {
                vec![q.instructions.clone()]
            } else if noul_pair {
                req.options
                    .iter()
                    .map(|o| {
                        let desc = o.split_once(':').map_or(o.as_str(), |(_, d)| d).trim();
                        format!("{}.", desc.trim_end_matches('.'))
                    })
                    .collect()
            } else {
                req.options
                    .iter()
                    .map(|o| hypothesis(q, o, req.hypothesis_template))
                    .collect()
            };
            let hyp_ids = hypotheses
                .iter()
                .map(|h| self.encode(h))
                .collect::<Result<Vec<_>>>()?;
            let longest = hyp_ids.iter().map(Vec::len).max().unwrap_or(0);
            let room = self.room(longest);
            let (windows, spans) = text_windows(
                &self.tokenizer,
                req.state,
                room,
                req.strategy,
                self.max_windows,
            )?;
            for window in &windows {
                pairs.extend(hyp_ids.iter().map(|h| self.join(window, h)));
            }
            // train.py fine-tunes only choice questions as multi-label.
            let multi_label = req.multi_label && q.qtype == QuestionType::Choice;
            shapes.push((windows.len(), hyp_ids.len(), single, multi_label, spans));
        }
        let wh: Vec<(usize, usize)> = shapes.iter().map(|&(w, h, ..)| (w, h)).collect();
        let mut rows = Vec::with_capacity(pairs.len());
        for call in nli_calls(&wh, runs_on_gpu()) {
            rows.extend(self.forward_batch(&pairs[call])?);
        }
        let mut rows = rows.into_iter().zip(pairs.iter().map(Vec::len));
        let mut out = Vec::with_capacity(reqs.len());
        for (windows, hyps, single, multi_label, spans) in shapes {
            let mut input_tokens = 0;
            let mut per_window = Vec::with_capacity(windows);
            for _ in 0..windows {
                let mut scores = Vec::with_capacity(hyps);
                for (z, len) in rows.by_ref().take(hyps) {
                    input_tokens += len;
                    let (ent, not) = (z[self.entail], z[self.not_entail]);
                    if single {
                        // Marginalize all non-entailment classes (`contradiction + neutral` on
                        // 3-class NLI heads; identical to `not` on 2-class zero-shot heads).
                        scores.extend([non_entail_lse(&z, self.entail), ent]);
                    } else if multi_label {
                        scores.push(ent - not);
                    } else {
                        scores.push(ent);
                    }
                }
                per_window.push(scores);
            }
            out.push(pooled(&per_window, &spans, input_tokens));
        }
        Ok(out)
    }
}

/// The slices of the NLI pairs (laid out request by request, window by window) that each forward
/// call gets: all of them on a GPU, where `in_passes` sizes the passes; one window's hypotheses at
/// a time on the CPU, where rayon already scores many items at once and bigger calls only
/// multiply memory.
fn nli_calls(windows_and_hyps: &[(usize, usize)], gpu: bool) -> Vec<std::ops::Range<usize>> {
    let total = windows_and_hyps.iter().map(|&(w, h)| w * h).sum();
    if gpu {
        return std::iter::once(0..total).collect();
    }
    let mut calls = Vec::new();
    let mut at = 0;
    for &(windows, hyps) in windows_and_hyps {
        for _ in 0..windows {
            calls.push(at..at + hyps);
            at += hyps;
        }
    }
    calls
}

/// Longest label, in tokens, that the masked-LM scorer fills in.
const MAX_LABEL_TOKENS: usize = 8;
/// Masked-LM default context; `--max-len` or a fine-tuned length goes past it. candle builds the
/// full attention matrix, which needs gigabytes at 8k.
const MLM_MAX_LEN: usize = 2048;

enum MlmEncoder {
    EuroBert(super::eurobert::EuroBertMlm),
    NeoBert(super::neobert::NeoBertMlm),
}

impl MlmEncoder {
    fn logits_at(&self, ids: &[u32], positions: &[usize]) -> Result<Vec<Vec<f32>>> {
        match self {
            Self::EuroBert(m) => m.mlm_logits_at(ids, positions),
            Self::NeoBert(m) => m.mlm_logits_at(ids, positions),
        }
    }

    fn mean_hidden(&self, ids: &[u32]) -> Result<Vec<f32>> {
        match self {
            Self::EuroBert(m) => m.mean_hidden(ids),
            Self::NeoBert(m) => m.mean_hidden(ids),
        }
    }
}

/// A pretrained masked-LM encoder used as a zero-shot classifier through label words (PET cloze
/// scoring, Schick & Schütze 2021): the label's tokens fill masks after the question.
pub struct MlmModel {
    tokenizer: Tokenizer,
    encoder: MlmEncoder,
    mask_id: u32,
    /// Special tokens the tokenizer puts around a single sequence, e.g. [CLS] ... [SEP].
    prefix: Vec<u32>,
    suffix: Vec<u32>,
    max_len: usize,
    max_windows: usize,
    /// Content-free label scores per (question, labels), for contextual calibration.
    priors: Mutex<HashMap<String, Vec<f64>>>,
}

impl MlmModel {
    pub fn load(ckpt: Checkpoint, dir: &Path) -> Result<Self> {
        Self::load_with_adapter(ckpt, dir, None)
    }

    pub fn load_with_adapter(
        ckpt: Checkpoint,
        dir: &Path,
        adapter_dir: Option<&Path>,
    ) -> Result<Self> {
        let tokenizer = load_tokenizer(&dir.join("tokenizer.json"))?;
        let cfg = read_json(&dir.join("config.json"))?;
        let mask_token = read_json(&dir.join("tokenizer_config.json"))?
            .get("mask_token")
            .and_then(|v| {
                v.as_str()
                    .map(str::to_string)
                    .or_else(|| v.get("content")?.as_str().map(str::to_string))
            })
            .ok_or_else(|| anyhow!("tokenizer_config.json has no mask_token"))?;
        let mask_id = tokenizer
            .token_to_id(&mask_token)
            .ok_or_else(|| anyhow!("mask token '{mask_token}' is not in the vocabulary"))?;

        // Find the special tokens around one sequence by encoding a probe with and without them.
        let with = tokenizer.encode("probe", true).map_err(|e| anyhow!(e))?;
        let bare = tokenizer.encode("probe", false).map_err(|e| anyhow!(e))?;
        let (with, bare) = (with.get_ids(), bare.get_ids());
        let start = with
            .windows(bare.len())
            .position(|w| w == bare)
            .ok_or_else(|| anyhow!("cannot locate the text inside a special-token encoding"))?;

        let device = device()?;
        let (vb, peft) = open_model_vb(dir, adapter_dir, &device)?;
        let encoder = match ckpt {
            Checkpoint::EuroBert => {
                MlmEncoder::EuroBert(super::eurobert::EuroBertMlm::load_with_vb(dir, vb, device)?)
            }
            Checkpoint::NeoBert => {
                MlmEncoder::NeoBert(super::neobert::NeoBertMlm::load_with_vb(dir, vb, device)?)
            }
            other => bail!("{other} is not a masked-LM checkpoint"),
        };
        if let Some(p) = peft {
            p.verify_all_consumed()?;
        }
        let positions = position_limit(&cfg).unwrap_or(512);
        let manifest = adapter_dir
            .and_then(super::adapter::TrainingManifest::load_opt)
            .or_else(|| super::adapter::TrainingManifest::load_opt(dir));
        Ok(Self {
            prefix: with[..start].to_vec(),
            suffix: with[start + bare.len()..].to_vec(),
            max_len: window_len(
                max_len_override(),
                manifest.as_ref().and_then(|m| m.base_model.max_len),
                positions.min(MLM_MAX_LEN),
                positions,
            ),
            max_windows: trained_max_windows(manifest.as_ref()),
            priors: Mutex::default(),
            tokenizer,
            encoder,
            mask_id,
        })
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow!(e))?
            .get_ids()
            .to_vec())
    }

    /// The words that stand for each option: the choice label, the score level's description,
    /// or "no" / "yes" for a `noul` statement.
    fn label_words(q: &Question, options: &[String]) -> Vec<String> {
        use super::render_nli_hypothesis as render;
        if q.qtype == QuestionType::Noul {
            return vec!["no".into(), "yes".into()];
        }
        options
            .iter()
            .map(|o| {
                level_description(q, o)
                    .unwrap_or_else(|| render(q, o, Some("{label}")).replace('_', " "))
            })
            .collect()
    }

    /// Log-probability of each label (the sum over its tokens), with one mask per token after
    /// `question`. Returns the scores and the number of tokens the model read.
    fn label_log_probs(
        &self,
        context: &[u32],
        question: &[u32],
        end: &[u32],
        labels: &[Vec<u32>],
    ) -> Result<(Vec<f64>, usize)> {
        let mut scores = vec![0.0; labels.len()];
        let mut tokens = 0;
        // One forward pass per distinct label length, with that many masks.
        let mut lengths: Vec<usize> = labels.iter().map(Vec::len).collect();
        lengths.sort_unstable();
        lengths.dedup();
        for n in lengths {
            let mut ids = self.prefix.clone();
            ids.extend_from_slice(context);
            ids.extend_from_slice(question);
            let first_mask = ids.len();
            ids.extend(std::iter::repeat_n(self.mask_id, n));
            ids.extend_from_slice(end);
            ids.extend_from_slice(&self.suffix);
            tokens += ids.len();
            let positions: Vec<usize> = (first_mask..first_mask + n).collect();
            let log_probs: Vec<Vec<f64>> = self
                .encoder
                .logits_at(&ids, &positions)?
                .iter()
                .map(|row| log_softmax(row))
                .collect();
            for (score, label) in scores.iter_mut().zip(labels) {
                if label.len() == n {
                    *score = label
                        .iter()
                        .zip(&log_probs)
                        .map(|(&t, row)| row[t as usize])
                        .sum::<f64>();
                }
            }
        }
        Ok((scores, tokens))
    }

    /// Each option's score is the log-probability of its label after the question, minus the same
    /// score for the content-free input "N/A" (contextual calibration, Zhao et al. 2021): the
    /// pointwise mutual information between label and text. The subtraction removes the label
    /// words' prior, which otherwise makes common words such as "other" win. Summing over tokens
    /// (not averaging) keeps multi-token labels comparable: an easy token such as "/" in
    /// "Sci/Tech" scores about the same with and without the text, so it cancels.
    fn score(&self, req: &ScoreRequest) -> Result<Scored> {
        let q = req.question;
        let words = Self::label_words(q, req.options);
        let ins = q.instructions.trim();
        let custom_tpl = req
            .hypothesis_template
            .or(q.hypothesis_template.as_deref())
            .filter(|s| !s.trim().is_empty());
        let (question_str, end_str) = if let Some(tpl) = custom_tpl {
            split_mlm_template(tpl, ins)
        } else if q.qtype == QuestionType::Noul && ins.ends_with('?') {
            (format!("\nQuestion: {ins}\nAnswer:"), ".".to_string())
        } else if q.qtype == QuestionType::Noul {
            (
                format!("\nStatement: {ins}\nIs the statement true? Answer:"),
                ".".to_string(),
            )
        } else {
            // No options list: with one, the model copies the only option that fits the number of
            // masks (for example the 3-token "Sci/Tech"), whatever the text says.
            (format!("\nQuestion: {ins}\nAnswer:"), ".".to_string())
        };
        let question = self.encode(&question_str)?;
        let end = self.encode(&end_str)?;
        let labels = words
            .iter()
            .map(|w| {
                let mut ids = self.encode(&format!(" {w}"))?;
                ids.truncate(MAX_LABEL_TOKENS);
                if ids.is_empty() {
                    bail!("option label '{w}' has no tokens");
                }
                Ok(ids)
            })
            .collect::<Result<Vec<_>>>()?;

        let key = format!("{question:?}{end:?}{labels:?}");
        let cached = self.priors.lock().ok().and_then(|p| p.get(&key).cloned());
        let prior = match cached {
            Some(prior) => prior,
            None => {
                let (prior, _) =
                    self.label_log_probs(&self.encode("N/A")?, &question, &end, &labels)?;
                if let Ok(mut priors) = self.priors.lock() {
                    priors.insert(key, prior.clone());
                }
                prior
            }
        };

        let longest = labels.iter().map(Vec::len).max().unwrap_or(1);
        let overhead = self.prefix.len() + question.len() + longest + end.len() + self.suffix.len();
        let room = self.max_len.saturating_sub(overhead);
        let (windows, spans) = text_windows(
            &self.tokenizer,
            req.state,
            room,
            req.strategy,
            self.max_windows,
        )?;
        let mut input_tokens = 0;
        let mut per_window = Vec::new();
        for window in windows {
            let (lp, tokens) = self.label_log_probs(&window, &question, &end, &labels)?;
            input_tokens += tokens;
            per_window.push(lp.iter().zip(&prior).map(|(l, p)| l - p).collect());
        }
        Ok(pooled(&per_window, &spans, input_tokens))
    }
}

/// Log-sum-exp of all NLI head logits except `entail`.
///
/// For 2-class heads (`[not_entail, entail]`), this equals `z[not_entail]` identically.
/// For 3-class heads (`[contradiction, neutral, entailment]`), `softmax([non_entail_lse, ent])[1]`
/// equals the exact 3-way `P(entailment)`.
fn non_entail_lse(z: &[f64], entail: usize) -> f64 {
    let mut max_other = f64::NEG_INFINITY;
    let mut count = 0usize;
    for (idx, &val) in z.iter().enumerate() {
        if idx != entail {
            if val > max_other {
                max_other = val;
            }
            count += 1;
        }
    }
    if count == 0 || !max_other.is_finite() {
        return max_other;
    }
    if count == 1 {
        return max_other;
    }
    let sum_exp: f64 = z
        .iter()
        .enumerate()
        .filter(|&(idx, _)| idx != entail)
        .map(|(_, &val)| (val - max_other).exp())
        .sum();
    max_other + sum_exp.ln()
}

/// Split a custom MLM verbalizer template around `{label}`, `[MASK]`, or `{}` into `(prefix, suffix)`.
fn split_mlm_template(tpl: &str, instructions: &str) -> (String, String) {
    let expanded = tpl.replace("{description}", instructions);
    for marker in ["{label}", "[MASK]", "<mask>", "{}"] {
        if let Some((before, after)) = expanded.split_once(marker) {
            let prefix = format!("\n{}", before.trim_end());
            let suffix = if after.is_empty() {
                ".".to_string()
            } else {
                after.to_string()
            };
            return (prefix, suffix);
        }
    }
    (format!("\n{}", expanded.trim_end()), ".".to_string())
}

fn log_softmax(row: &[f32]) -> Vec<f64> {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = max
        + row
            .iter()
            .map(|&z| (z as f64 - max).exp())
            .sum::<f64>()
            .ln();
    row.iter().map(|&z| z as f64 - lse).collect()
}

/// A score level's own description, without the "level N:" and "N:" prefixes that schemas add.
fn level_description(q: &Question, option: &str) -> Option<String> {
    if q.qtype != QuestionType::Score {
        return None;
    }
    let desc = option.split_once(':')?.1.trim();
    let desc = match desc.split_once(':') {
        Some((n, rest)) if n.trim().chars().all(|c| c.is_ascii_digit()) => rest.trim(),
        _ => desc,
    };
    (!desc.is_empty()).then(|| desc.trim_end_matches('.').to_string())
}

/// The question's or the caller's template when one is set. Otherwise "This text is about
/// {label}.", with the option's description in parentheses when it has one. A score level is
/// "This text is about {description}.".
fn hypothesis(q: &Question, option: &str, template: Option<&str>) -> String {
    use super::render_nli_hypothesis as render;
    if template.is_some() || q.hypothesis_template.is_some() {
        return render(q, option, template);
    }
    if let Some(desc) = level_description(q, option) {
        return format!("This text is about {desc}.");
    }
    let raw = render(q, option, Some("{label}"));
    // Underscored labels such as `activate_my_card` read better as words.
    let label = raw.replace('_', " ");
    let desc = render(q, option, Some("{description}"));
    // The renderer falls back to the instructions (or the label) when the option has no description.
    if desc == raw || desc == q.instructions.trim() {
        format!("This text is about {label}.")
    } else {
        format!("This text is about {label} ({desc}).")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_without_the_cuda_build_says_how_to_get_it() {
        if candle_core::utils::cuda_is_available() {
            return; // The CUDA build: CI checks it reaches the driver.
        }
        let err = cuda_device().unwrap_err().to_string();
        assert!(err.contains("no CUDA support"), "{err}");
        // Only x86_64 Linux has a CUDA build to install.
        if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            assert!(err.contains("LEMMATA_CUDA=1"), "{err}");
        } else {
            assert!(err.contains("x86_64 Linux only"), "{err}");
        }
    }

    #[test]
    fn a_full_gpu_is_no_reason_to_download_the_model() {
        let english = Checkpoint::English;
        let said = |driver: &str| {
            let e = candle_core::Error::Cuda(driver.into()).bt();
            let e = load_error(e.into(), english, &english.local_dir(), None);
            format!("{:#}", explain_full_gpu(e))
        };
        let full = said("DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")");
        assert!(full.starts_with("The GPU has no memory left."), "{full}");
        for part in ["--gpu-batch", "--device cpu", "Failed to load "] {
            assert!(full.contains(part), "{full}");
        }
        assert!(!full.contains("download"), "{full}");
        let other = said("DriverError(CUDA_ERROR_INVALID_DEVICE, \"invalid device ordinal\")");
        assert!(!other.contains("no memory"), "{other}");
        let download = format!("`lemmata models download {english}`");
        assert!(other.contains(&download), "{other}");
    }

    #[test]
    fn window_len_takes_max_len_then_the_trained_length_then_the_default() {
        // (--max-len, trained, default, limit) -> tokens per window
        assert_eq!(window_len(None, None, 512, 8192), 512);
        assert_eq!(window_len(None, Some(4096), 512, 8192), 4096);
        assert_eq!(window_len(Some(1024), Some(4096), 512, 8192), 1024);
        // Never past the model's positions.
        assert_eq!(window_len(Some(8192), None, 512, 4096), 4096);
        assert_eq!(window_len(None, Some(8192), 2048, 4096), 4096);
    }

    #[test]
    fn a_model_reads_at_most_its_position_table() {
        let deberta =
            serde_json::json!({"max_position_embeddings": 512, "position_biased_input": false});
        assert_eq!(position_limit(&deberta), Some(512));
        assert_eq!(
            position_limit(&serde_json::json!({"max_position_embeddings": 8192})),
            Some(8192)
        );
        assert_eq!(
            position_limit(&serde_json::json!({"max_length": 4096})),
            Some(4096)
        );
        assert_eq!(position_limit(&serde_json::json!({})), None);
        // RoBERTa numbers positions from the padding id (1 by default) + 1.
        let mut roberta =
            serde_json::json!({"model_type": "roberta", "max_position_embeddings": 514});
        assert_eq!(position_limit(&roberta), Some(512));
        roberta["pad_token_id"] = u64::MAX.into();
        assert_eq!(position_limit(&roberta), Some(0));
    }

    #[test]
    fn nli_on_the_cpu_forwards_one_window_at_a_time() {
        // Two requests: 2 windows of 3 hypotheses, then 1 window of 2.
        let shapes = [(2, 3), (1, 2)];
        assert_eq!(nli_calls(&shapes, false), vec![0..3, 3..6, 6..8]);
        let gpu = nli_calls(&shapes, true);
        assert_eq!((gpu.len(), gpu[0].clone()), (1, 0..8));
    }

    #[test]
    fn passes_keep_order_and_stay_under_the_token_budget() {
        // Lengths 1..=600 tokens: short ones share passes, and every pass fits the budget.
        let seqs: Vec<usize> = (1..=600).rev().collect();
        let mut passes = Vec::new();
        let out = in_passes(
            &seqs,
            |&l| l,
            |chunk| {
                passes.push(chunk.to_vec());
                Ok(chunk.to_vec())
            },
        )
        .unwrap();
        assert_eq!(out, seqs, "results come back in input order");
        assert!(passes.len() > 1, "a large batch runs in several passes");
        for p in &passes {
            let longest = p.iter().copied().max().unwrap();
            assert!(p.len() == 1 || p.len() * longest <= MAX_PASS_TOKENS);
        }
        // One sequence longer than the budget still runs, alone.
        let huge = [MAX_PASS_TOKENS * 2, 10];
        let runs = std::cell::Cell::new(0);
        in_passes(
            &huge,
            |&l| l,
            |c| {
                runs.set(runs.get() + 1);
                Ok(c.to_vec())
            },
        )
        .unwrap();
        assert_eq!(runs.get(), 2);
        assert!(
            in_passes(&[] as &[usize], |&l| l, |c| Ok(c.to_vec()))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn state_windows_follow_the_strategy() {
        let ids: Vec<u32> = (0..20).collect();
        assert_eq!(
            state_windows(&ids, 30, ChunkStrategy::HeadTail),
            vec![ids.clone()]
        );
        assert_eq!(
            state_windows(&ids, 8, ChunkStrategy::TruncatePrefix),
            vec![(0..8).collect::<Vec<_>>()]
        );
        // Head+tail: the first quarter of the budget, then the end of the text.
        assert_eq!(
            state_windows(&ids, 8, ChunkStrategy::HeadTail),
            vec![vec![0, 1, 14, 15, 16, 17, 18, 19]]
        );
        // Sliding windows: step 5 (two thirds of 8), and the last window reaches the end.
        let windows = state_windows(&ids, 8, ChunkStrategy::SlidingWindow);
        assert_eq!(windows.first().unwrap(), &(0..8).collect::<Vec<_>>());
        assert_eq!(windows.last().unwrap().last(), Some(&19));
        assert!(windows.iter().all(|w| w.len() <= 8));
    }

    #[test]
    fn window_spans_come_from_the_tokens_offsets() {
        let vocab: serde_json::Map<String, serde_json::Value> = ["[UNK]", "w4", "w5", "w6"]
            .iter()
            .chain(&["w7", "w8", "w9", "w10"])
            .enumerate()
            .map(|(i, w)| (w.to_string(), serde_json::json!(i)))
            .collect();
        let tokenizer = Tokenizer::from_bytes(
            serde_json::json!({
                "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
                "normalizer": null, "pre_tokenizer": {"type": "WhitespaceSplit"},
                "post_processor": null, "decoder": null,
                "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"},
            })
            .to_string(),
        )
        .unwrap();
        let text = "w4 w5  w6 w7\nw8 w9 w10";
        let spans = |max_windows| {
            let (windows, spans) = text_windows(
                &tokenizer,
                text,
                3,
                ChunkStrategy::SlidingWindow,
                max_windows,
            )
            .unwrap();
            assert_eq!(windows.len(), spans.len());
            spans.iter().map(|&[a, b]| &text[a..b]).collect::<Vec<_>>()
        };
        // Three tokens a window, two apart: each span runs from its first token to its last.
        assert_eq!(spans(0), ["w4 w5  w6", "w6 w7\nw8", "w8 w9 w10"]);
        assert_eq!(spans(2), ["w4 w5  w6", "w8 w9 w10"]);
        // One window carries no spans.
        let (windows, spans) =
            text_windows(&tokenizer, text, 9, ChunkStrategy::SlidingWindow, 0).unwrap();
        assert_eq!(
            (windows, spans.len()),
            (vec![(1..8).collect::<Vec<u32>>()], 0)
        );
    }

    #[test]
    fn offsets_after_the_mask_replacement_map_back_to_the_original_text() {
        let text = "a [MASK] b [MASK] c";
        let replaced = text.replace("[MASK]", " ");
        let at = |s: &str, c: char| s.find(c).unwrap();
        // The words, and both sides of the first replaced space.
        let mut offsets = [at(&replaced, 'b'), at(&replaced, 'c'), 2, 3];
        unreplace_offsets(text, "[MASK]", &mut offsets);
        assert_eq!(offsets, [at(text, 'b'), at(text, 'c'), 2, 8]);
        let mut same = [0, 3, 5];
        unreplace_offsets("a b c", "[MASK]", &mut same);
        assert_eq!(same, [0, 3, 5]);
    }

    #[test]
    fn three_class_nli_bare_noul_preserves_neutral_mass() {
        // [contradiction = -3.0, neutral = 5.0, entailment = -1.0]
        let z = [-3.0_f64, 5.0, -1.0];
        let not_ent = non_entail_lse(&z, 2);
        let ent = z[2];
        let max_s = not_ent.max(ent);
        let p_ent = (ent - max_s).exp() / ((not_ent - max_s).exp() + (ent - max_s).exp());
        let denom_3way = (-3.0_f64).exp() + 5.0_f64.exp() + (-1.0_f64).exp();
        let exact_p_ent = (-1.0_f64).exp() / denom_3way;
        assert!((p_ent - exact_p_ent).abs() < 1e-12);
        assert!(p_ent < 0.01);

        // 2-class head is bit-for-bit identical to z[not_entail]
        let z2 = [1.25_f64, -0.75];
        assert_eq!(non_entail_lse(&z2, 1), 1.25);
    }

    #[test]
    fn mlm_template_splits_cleanly() {
        let (p1, s1) = split_mlm_template("This ticket is about {label}!", "Dept");
        assert_eq!(p1, "\nThis ticket is about");
        assert_eq!(s1, "!");

        let (p2, s2) = split_mlm_template("Category: [MASK]", "Dept");
        assert_eq!(p2, "\nCategory:");
        assert_eq!(s2, ".");
    }
}
