//! Native inference for `direct_classifier` fine-tunes: a base encoder, the mean of its last
//! hidden states over each window's tokens, and one linear head per question (Interface 4 of the
//! Phase 3 design). `train.py` writes the artifacts:
//!
//! - `lemmata_head_config.json`: the paradigm, the encoder type, and each question's options in
//!   head order.
//! - `direct_head.safetensors`: F32 `heads.{i}.weight` (options x hidden) and `heads.{i}.bias`.
//! - The encoder weights, when training changed them: a PEFT adapter over the bare encoder
//!   (`adapter_config.json` + `adapter_model.safetensors`), or a full fine-tune
//!   (`model.safetensors`).
//!
//! `tests/direct_classifier_test.rs` compares the logits with PyTorch.

use std::cell::LazyCell;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, anyhow, bail};
use candle_core::{DType, Device, Tensor};
use candle_nn::{Linear, VarBuilder};
use candle_transformers::models::debertav2::{Config as DebertaConfig, DebertaV2Model};
use candle_transformers::models::modernbert::ModernBert;
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;

use super::adapter::PeftBackend;
use super::bert::{self, Bert};
use super::chunking::window_evidence;
use super::eurobert::EuroBert;
use super::native::{
    PairFrame, ScoreRequest, Scored, Windows, device, encoder_config, framed, in_passes,
    json_usize, load_tokenizer, padded, pooled, read_json, text_windows,
};
use super::neobert::NeoBert;
use super::safetensors::{inspect_safetensors, weights_file};
use super::{ChunkStrategy, Question, QuestionType};
use crate::engine::eval::QuestionJudge;

/// The head configuration in a direct classifier's artifacts directory.
pub const HEAD_CONFIG: &str = "lemmata_head_config.json";
/// The head weights in a direct classifier's artifacts directory.
pub const HEAD_WEIGHTS: &str = "direct_head.safetensors";
/// Texts whose window logits stay cached, so scoring one question at a time reads a text once.
const CACHED_TEXTS: usize = 64;

/// True when `dir` holds direct-classifier artifacts.
pub fn is_direct_classifier(dir: &Path) -> bool {
    read_json(&dir.join(HEAD_CONFIG)).is_ok_and(|c| c["paradigm"] == "direct_classifier")
}

/// Tokens per window, the framing tokens included: the length training used
/// (`base_model.max_len` in `training_manifest.json`), else the encoder's own limit
/// (`max_position_embeddings`, or NeoBERT's `max_length`) capped at 512.
pub fn direct_max_len(manifest: Option<&Value>, config: &Value) -> usize {
    let trained = manifest
        .and_then(|m| m.pointer("/base_model/max_len"))
        .and_then(Value::as_u64)
        .map(|n| n as usize);
    let limit = super::native::position_limit(config).unwrap_or(512);
    super::native::window_len(
        super::native::max_len_override(),
        trained,
        limit.min(512),
        limit,
    )
}

#[derive(Deserialize)]
struct HeadConfig {
    paradigm: String,
    pooling: String,
    hidden_size: usize,
    model_type: String,
    #[serde(default)]
    multi_label: bool,
    questions: Vec<HeadQuestion>,
}

#[derive(Deserialize)]
struct HeadQuestion {
    id: String,
    #[serde(rename = "type")]
    qtype: QuestionType,
    options: Vec<String>,
}

/// One question's head: its options, and where its logits start among all the heads' logits.
struct Head {
    id: String,
    qtype: QuestionType,
    options: Vec<String>,
    offset: usize,
}

/// Every head's logits for each window of one text, the tokens those windows hold, and their byte
/// spans in the text when there are several.
struct TextLogits {
    windows: Vec<Vec<f32>>,
    tokens: usize,
    spans: Vec<[usize; 2]>,
}

/// SHA-256 of a text and the strategy that cut it into windows.
type TextKey = [u8; 32];

fn text_key(state: &str, strategy: ChunkStrategy) -> TextKey {
    let mut h = Sha256::new();
    h.update([strategy as u8]);
    h.update(state.as_bytes());
    h.finalize().into()
}

enum Encoder {
    ModernBert(ModernBert),
    Deberta(Box<DebertaV2Model>),
    EuroBert(EuroBert),
    NeoBert(NeoBert),
    Bert(Bert),
}

impl Encoder {
    /// Last hidden states (batch, seq, hidden) of padded `ids`. `mask` (F32) is 1 on real tokens.
    fn forward(&self, ids: &Tensor, mask: &Tensor) -> Result<Tensor> {
        Ok(match self {
            Self::ModernBert(m) => m.forward(ids, mask)?,
            Self::Deberta(m) => m.forward(ids, None, Some(mask.to_dtype(DType::I64)?))?,
            Self::EuroBert(m) => m.forward(ids, Some(mask))?,
            Self::NeoBert(m) => m.forward(ids, Some(mask))?,
            Self::Bert(m) => m.forward(ids, Some(mask), None)?,
        })
    }
}

/// A loaded direct classifier.
pub struct DirectModel {
    tokenizer: Tokenizer,
    encoder: Encoder,
    /// Every question's head stacked into one layer: (all options) x hidden.
    heads: Linear,
    questions: Vec<Head>,
    /// Each window is `[first] + window + [last]`: the tokenizer's cls token, else its bos
    /// token, then its sep token, else its eos token. EuroBERT, for one, defines only bos and eos.
    first: u32,
    last: u32,
    vocab: usize,
    max_len: usize,
    /// Most sliding windows per text (0: no limit), as in training.
    max_windows: usize,
    /// The choice heads were trained multi-label, so their windows pool by maximum.
    multi_label: bool,
    device: Device,
    // ponytail: the last 64 texts, oldest first, scanned linearly. Enough for one item's
    // questions per thread; index it if callers interleave more texts.
    cache: Mutex<VecDeque<(TextKey, Arc<TextLogits>)>>,
}

impl DirectModel {
    /// Load the base encoder in `base_dir` (config.json, model.safetensors, tokenizer.json,
    /// tokenizer_config.json) with the direct-classifier artifacts in `artifacts_dir`.
    pub fn load(base_dir: &Path, artifacts_dir: &Path) -> Result<Self> {
        let head_path = artifacts_dir.join(HEAD_CONFIG);
        let head_cfg: HeadConfig = serde_json::from_value(read_json(&head_path)?)
            .with_context(|| format!("Malformed head config in {}", head_path.display()))?;
        if head_cfg.paradigm != "direct_classifier" || head_cfg.pooling != "mean" {
            bail!(
                "{} describes a {} head with {} pooling. lemmata runs direct_classifier heads with mean pooling",
                head_path.display(),
                head_cfg.paradigm,
                head_cfg.pooling
            );
        }
        let cfg = read_json(&base_dir.join("config.json"))?;
        let model_type = cfg
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        if model_type != head_cfg.model_type {
            bail!(
                "The direct classifier in {} was trained on a {} encoder, but {} holds a {model_type} model",
                artifacts_dir.display(),
                head_cfg.model_type,
                base_dir.display()
            );
        }
        // DistilBERT calls it `dim`.
        let hidden = cfg.get("hidden_size").or_else(|| cfg.get("dim"));
        let hidden = hidden.and_then(Value::as_u64).unwrap_or(0) as usize;
        if hidden != head_cfg.hidden_size {
            bail!(
                "The heads in {} read {}-dimensional states, but the encoder in {} has hidden_size {hidden}",
                artifacts_dir.display(),
                head_cfg.hidden_size,
                base_dir.display()
            );
        }
        let embeddings = embeddings_tensor(model_type)?;

        let tokenizer = load_tokenizer(&base_dir.join("tokenizer.json"))?;
        let tok_cfg = read_json(&base_dir.join("tokenizer_config.json"))?;
        let special = |keys: [&str; 2], framed: fn(PairFrame) -> u32| -> Result<u32> {
            let tok = keys.iter().find_map(|k| {
                let v = tok_cfg.get(*k)?;
                v.as_str().or_else(|| v.get("content")?.as_str())
            });
            let Some(tok) = tok else {
                return PairFrame::of(&tokenizer).map(framed).with_context(|| {
                    format!(
                        "tokenizer_config.json defines neither {} nor {}",
                        keys[0], keys[1]
                    )
                });
            };
            tokenizer
                .token_to_id(tok)
                .ok_or_else(|| anyhow!("'{tok}' is not in the vocabulary"))
        };
        let first = special(["cls_token", "bos_token"], |f| f.first)?;
        let last = special(["sep_token", "eos_token"], |f| f.last)?;

        let device = device()?;
        let (vb, peft) = encoder_weights(base_dir, artifacts_dir, embeddings, &device)?;
        let encoder = match model_type {
            // candle names ModernBERT's tensors `model.*`.
            "modernbert" => Encoder::ModernBert(ModernBert::load(
                vb.rename_f(|n| n.strip_prefix("model.").unwrap_or(n).to_string()),
                &encoder_config(&cfg)?,
            )?),
            "deberta-v2" => {
                let deb_cfg: DebertaConfig = serde_json::from_value(cfg.clone())?;
                Encoder::Deberta(Box::new(DebertaV2Model::load(vb, &deb_cfg)?))
            }
            "eurobert" => Encoder::EuroBert(EuroBert::load_with_vb(base_dir, vb, device.clone())?),
            family if bert::MODEL_TYPES.contains(&family) => Encoder::Bert(Bert::load(&cfg, vb)?),
            _ => Encoder::NeoBert(NeoBert::load_with_vb(base_dir, vb, device.clone())?),
        };
        if let Some(p) = peft {
            p.verify_all_consumed()?;
        }

        let weights_path = artifacts_dir.join(HEAD_WEIGHTS);
        // SAFETY: the file is memory-mapped read-only and is not modified while lemmata runs.
        let hvb =
            unsafe { VarBuilder::from_mmaped_safetensors(&[&weights_path], DType::F32, &device)? };
        let mismatch = || format!("{} does not match {HEAD_CONFIG}", weights_path.display());
        let (mut weights, mut biases) = (Vec::new(), Vec::new());
        let mut questions = Vec::with_capacity(head_cfg.questions.len());
        let mut offset = 0;
        for (i, q) in head_cfg.questions.into_iter().enumerate() {
            let n = q.options.len();
            weights.push(
                hvb.get((n, hidden), &format!("heads.{i}.weight"))
                    .with_context(mismatch)?,
            );
            biases.push(
                hvb.get(n, &format!("heads.{i}.bias"))
                    .with_context(mismatch)?,
            );
            questions.push(Head {
                id: q.id,
                qtype: q.qtype,
                options: q.options,
                offset,
            });
            offset += n;
        }
        if questions.is_empty() {
            bail!("{} lists no questions", head_path.display());
        }

        let manifest_path = artifacts_dir.join("training_manifest.json");
        let manifest = manifest_path
            .exists()
            .then(|| read_json(&manifest_path))
            .transpose()?;
        let max_windows = manifest
            .as_ref()
            .and_then(|m| m.pointer("/chunking/max_windows"))
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;

        Ok(Self {
            tokenizer,
            encoder,
            heads: Linear::new(Tensor::cat(&weights, 0)?, Some(Tensor::cat(&biases, 0)?)),
            questions,
            first,
            last,
            vocab: json_usize(&cfg, "vocab_size")?,
            max_len: direct_max_len(manifest.as_ref(), &cfg),
            max_windows,
            multi_label: head_cfg.multi_label,
            device,
            cache: Mutex::default(),
        })
    }

    /// Score several requests. Each distinct text goes through the encoder once, however many
    /// questions ask about it: one window per pass on the CPU, padded passes on a GPU.
    pub fn score_batch(&self, reqs: &[ScoreRequest]) -> Result<Vec<Scored>> {
        let keys: Vec<TextKey> = reqs.iter().map(|r| text_key(r.state, r.strategy)).collect();
        let mut texts: HashMap<TextKey, Arc<TextLogits>> = HashMap::new();
        let mut fresh: Vec<(TextKey, Windows)> = Vec::new();
        let mut seen = HashSet::new();
        for (req, &key) in reqs.iter().zip(&keys) {
            if !seen.insert(key) {
                continue;
            }
            match self.recall(&key) {
                Some(text) => {
                    texts.insert(key, text);
                }
                None => fresh.push((key, self.windows(req.state, req.strategy)?)),
            }
        }
        let seqs: Vec<Vec<u32>> = fresh
            .iter()
            .flat_map(|(_, (w, _))| w.iter().cloned())
            .collect();
        let mut rows = self.forward(&seqs)?.into_iter();
        for (key, (windows, spans)) in fresh {
            let text = Arc::new(TextLogits {
                windows: rows.by_ref().take(windows.len()).collect(),
                tokens: windows.iter().map(Vec::len).sum(),
                spans,
            });
            self.remember(key, text.clone());
            texts.insert(key, text);
        }
        // The first question about a text carries its tokens, so each text counts once.
        let mut counted = HashSet::new();
        reqs.iter()
            .zip(keys)
            .map(|(req, key)| {
                let text = &texts[&key];
                let tokens = if counted.insert(key) { text.tokens } else { 0 };
                self.answer(req, text, tokens)
            })
            .collect()
    }

    /// Tokens per window.
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    /// The pooled encoder output of each window of `text`, for linear probes.
    pub fn window_embeddings(&self, text: &str, strategy: ChunkStrategy) -> Result<Vec<Vec<f32>>> {
        self.windows(text, strategy)?
            .0
            .iter()
            .map(|w| {
                Ok(self
                    .pooled(std::slice::from_ref(w))?
                    .squeeze(0)?
                    .to_vec1::<f32>()?)
            })
            .collect()
    }

    /// One request's logits: its head's options in `req.options` order (a caller may pass a
    /// subset), pooled over the windows like the other native models. A multi-label head's
    /// choice questions keep each option's highest window logit instead.
    fn answer(&self, req: &ScoreRequest, text: &TextLogits, input_tokens: usize) -> Result<Scored> {
        let head = self.head_for(req)?;
        let columns = columns(head, req.question, req.options)?;
        let per_window: Vec<Vec<f64>> = text
            .windows
            .iter()
            .map(|w| columns.iter().map(|&c| f64::from(w[c])).collect())
            .collect();
        if !(self.multi_label && head.qtype == QuestionType::Choice) {
            return Ok(pooled(&per_window, &text.spans, input_tokens));
        }
        let logits = max_pool(&per_window);
        let weights = max_pool_weights(&per_window);
        let evidence = window_evidence(&per_window, &text.spans, &weights, &logits);
        Ok(Scored {
            logits,
            input_tokens,
            evidence,
        })
    }

    /// The head for `req`'s question: by id when the head config knows the id, else the one
    /// head of the question's type whose options match all of the question's.
    fn head_for(&self, req: &ScoreRequest) -> Result<&Head> {
        if let Some(head) = req
            .question_id
            .and_then(|id| self.questions.iter().find(|h| h.id == id))
        {
            return Ok(head);
        }
        let q = req.question;
        let options = q.render_options();
        let mut found = self.questions.iter().filter(|h| {
            h.qtype == q.qtype
                && h.options.len() == options.len()
                && columns(h, q, &options).is_ok()
        });
        match (found.next(), found.next()) {
            (Some(head), None) => Ok(head),
            (Some(a), Some(b)) => bail!(
                "Questions '{}' and '{}' of this direct classifier have the same options, so a question passed without its id matches both",
                a.id,
                b.id
            ),
            (None, _) => bail!(
                "This direct classifier has no head for the {:?} question {:?} with options {options:?}. It was trained on questions {}. Classify with the schema it was fine-tuned on.",
                req.question.qtype,
                req.question.instructions,
                self.questions
                    .iter()
                    .map(|h| h.id.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }

    /// `state`'s token windows (Interface 3, room = max_len - 2), each framed `[first] w [last]`,
    /// and their byte spans in `state` when there are several.
    fn windows(&self, state: &str, strategy: ChunkStrategy) -> Result<Windows> {
        let room = self.max_len.saturating_sub(2);
        let (windows, spans) =
            text_windows(&self.tokenizer, state, room, strategy, self.max_windows)?;
        let windows = windows
            .iter()
            .map(|w| framed(self.first, w, self.last))
            .collect();
        Ok((windows, spans))
    }

    /// Every head's logits for each framed window.
    fn forward(&self, seqs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        if self.device.is_cpu() {
            // One window per pass: padding would only add work, and memory holds one window.
            seqs.iter()
                .map(|s| Ok(self.forward_pass(std::slice::from_ref(s))?.remove(0)))
                .collect()
        } else {
            in_passes(seqs, Vec::len, |pass| self.forward_pass(pass))
        }
    }

    fn forward_pass(&self, seqs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        Ok(self.pooled(seqs)?.apply(&self.heads)?.to_vec2::<f32>()?)
    }

    /// Mean of the last hidden states over each sequence's real tokens, (batch, hidden).
    fn pooled(&self, seqs: &[Vec<u32>]) -> Result<Tensor> {
        let (ids, mask) = padded(seqs, self.vocab, &self.device)?;
        let h = self.encoder.forward(&ids, &mask)?;
        let m = mask.unsqueeze(2)?;
        Ok(h.broadcast_mul(&m)?.sum(1)?.broadcast_div(&m.sum(1)?)?)
    }

    fn recall(&self, key: &TextKey) -> Option<Arc<TextLogits>> {
        let cache = self.cache.lock().ok()?;
        cache.iter().find(|(k, _)| k == key).map(|(_, t)| t.clone())
    }

    fn remember(&self, key: TextKey, text: Arc<TextLogits>) {
        if let Ok(mut cache) = self.cache.lock() {
            if cache.len() == CACHED_TEXTS {
                cache.pop_front();
            }
            cache.push_back((key, text));
        }
    }
}

/// The encoder's weights under their bare names (`layers.0…`): the base checkpoint's, with the
/// artifacts' PEFT adapter folded in, or the artifacts' full fine-tune in their place. A file
/// may hold the names bare or under one prefix (`model.`, `deberta.`), found from where its
/// `embeddings` tensor sits.
fn encoder_weights(
    base_dir: &Path,
    artifacts_dir: &Path,
    embeddings: &str,
    device: &Device,
) -> Result<(VarBuilder<'static>, Option<Arc<PeftBackend>>)> {
    if artifacts_dir.join("adapter_config.json").exists() {
        let base = weights_file(base_dir)?;
        let prefix = tensor_prefix(&base, embeddings)?;
        let peft = Arc::new(PeftBackend::open_under(&base, artifacts_dir, &prefix)?);
        return Ok((peft.into_var_builder(DType::F32, device), Some(peft)));
    }
    let tuned = artifacts_dir.join("model.safetensors");
    let file = if tuned.exists() {
        tuned
    } else {
        weights_file(base_dir)?
    };
    let prefix = tensor_prefix(&file, embeddings)?;
    // SAFETY: the file is memory-mapped read-only and is not modified while lemmata runs.
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[&file], DType::F32, device)? };
    Ok((vb.rename_f(move |name| format!("{prefix}{name}")), None))
}

/// The bare name of the token embeddings in an encoder of this type.
fn embeddings_tensor(model_type: &str) -> Result<&'static str> {
    Ok(match model_type {
        "modernbert" => "embeddings.tok_embeddings.weight",
        "deberta-v2" => "embeddings.word_embeddings.weight",
        "eurobert" => "embed_tokens.weight",
        "neobert" => "encoder.weight",
        family if bert::MODEL_TYPES.contains(&family) => "embeddings.word_embeddings.weight",
        other => bail!(
            "Direct classifiers run on modernbert, deberta-v2, eurobert, neobert, {} encoders, not {other}",
            bert::MODEL_TYPES.join(", ")
        ),
    })
}

/// The prefix under which `base_dir`'s model.safetensors keeps the encoder that a direct
/// classifier's adapter was trained on.
pub(super) fn encoder_prefix(base_dir: &Path) -> Result<String> {
    let cfg = read_json(&base_dir.join("config.json"))?;
    let model_type = cfg["model_type"].as_str().unwrap_or("unknown");
    tensor_prefix(
        &base_dir.join("model.safetensors"),
        embeddings_tensor(model_type)?,
    )
}

/// The prefix of the encoder's tensor names in `file`: empty when they are bare, else what comes
/// before the `embeddings` tensor's bare name, such as `model.`.
fn tensor_prefix(file: &Path, embeddings: &str) -> Result<String> {
    inspect_safetensors(file)?
        .tensor_shapes
        .into_keys()
        .filter_map(|name| {
            name.strip_suffix(embeddings)
                .filter(|p| p.is_empty() || p.ends_with('.'))
                .map(str::to_string)
        })
        .min_by_key(String::len)
        .ok_or_else(|| {
            anyhow!(
                "{} has no {embeddings} tensor, so it holds no encoder of this type",
                file.display()
            )
        })
}

/// The head columns that score `options`, which come from `q.render_options()` (for a
/// choice, some of them may be left out, in any order). A choice option matches the head option with
/// the same text, else the only one with its key, so a head saved with bare keys or with
/// since-edited descriptions still reads. A score or noul option is its position in
/// `q.render_options()`: only the position names the level or the answer.
fn columns(head: &Head, q: &Question, options: &[String]) -> Result<Vec<usize>> {
    let rendered = q.render_options();
    if q.qtype != QuestionType::Choice && head.options.len() != rendered.len() {
        bail!(
            "The direct-classifier head for '{}' has {} options, but this {:?} question has {}. Classify with the schema it was fine-tuned on.",
            head.id,
            head.options.len(),
            q.qtype,
            rendered.len()
        );
    }
    // The option of `q` that each head option names. `api:limits` can be a key, and `api` another
    // one, so the longest part that ends at a colon counts.
    let named = LazyCell::new(|| {
        let judge = QuestionJudge::new(&head.id, q, &BTreeMap::new());
        let option = |h: &String| {
            let mut ends = h.rmatch_indices(':').map(|(end, _)| end);
            judge
                .find(h)
                .or_else(|| ends.find_map(|end| judge.find(&h[..end])))
        };
        head.options.iter().map(option).collect::<Vec<_>>()
    });
    options
        .iter()
        .map(|o| {
            let position = |list: &[String]| list.iter().position(|other| other == o);
            let j = if q.qtype == QuestionType::Choice {
                position(&head.options).or_else(|| {
                    let option = position(&rendered);
                    let mut same = (0..named.len()).filter(|&j| option.is_some() && named[j] == option);
                    same.next().filter(|_| same.next().is_none())
                })
            } else {
                position(&rendered)
            };
            j.map(|j| head.offset + j).ok_or_else(|| {
                anyhow!(
                    "Option '{o}' is not one of the options the direct-classifier head for '{}' was trained on: {:?}",
                    head.id,
                    head.options
                )
            })
        })
        .collect()
}

/// Multi-label window pooling: each option keeps its highest logit over the windows.
fn max_pool(per_window: &[Vec<f64>]) -> Vec<f64> {
    let mut out = per_window.first().cloned().unwrap_or_default();
    for w in per_window.iter().skip(1) {
        for (o, z) in out.iter_mut().zip(w) {
            *o = o.max(*z);
        }
    }
    out
}

/// Each window's weight under [`max_pool`]: how many options take their highest logit from it (on
/// a tie, from the first of the tied windows).
fn max_pool_weights(per_window: &[Vec<f64>]) -> Vec<f64> {
    let mut weights = vec![0.0; per_window.len()];
    for j in 0..per_window.first().map_or(0, Vec::len) {
        let top = (1..per_window.len()).fold(0, |b, w| {
            if per_window[w][j] > per_window[b][j] {
                w
            } else {
                b
            }
        });
        weights[top] += 1.0;
    }
    weights
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::path::PathBuf;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("lemmata_direct_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn save(tensors: &HashMap<String, Tensor>, path: PathBuf) {
        candle_core::safetensors::save(tensors, path).unwrap();
    }

    /// A two-layer EuroBERT stored like the real checkpoint (under `model.`), with a word-level
    /// tokenizer that, like EuroBERT's, defines bos and eos but no cls or sep.
    fn tiny_eurobert(dir: &Path) -> HashMap<String, Tensor> {
        std::fs::create_dir_all(dir).unwrap();
        let (d, ff, vocab) = (16usize, 32usize, 24usize);
        let config = json!({
            "model_type": "eurobert", "vocab_size": vocab, "hidden_size": d,
            "intermediate_size": ff, "num_hidden_layers": 2, "num_attention_heads": 2,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "hidden_act": "silu",
            "max_position_embeddings": 64,
        });
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        let mut words: serde_json::Map<String, Value> = ["<pad>", "<s>", "</s>", "<unk>"]
            .iter()
            .enumerate()
            .map(|(i, w)| (w.to_string(), json!(i)))
            .collect();
        words.extend((4..vocab).map(|i| (format!("w{i}"), json!(i))));
        let tokenizer = json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": null, "decoder": null,
            "model": {"type": "WordLevel", "vocab": words, "unk_token": "<unk>"},
        });
        std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
        let tok_cfg = json!({"bos_token": "<s>", "eos_token": "</s>", "pad_token": "<pad>"});
        std::fs::write(dir.join("tokenizer_config.json"), tok_cfg.to_string()).unwrap();

        let mut seed = 0;
        let mut det = |shape: (usize, usize)| {
            seed += 1;
            let n = shape.0 * shape.1;
            let v = (0..n).map(|i| (((i * 31 + seed * 17) % 97) as f32 - 48.0) * 0.01);
            Tensor::from_vec(v.collect(), shape, &Device::Cpu).unwrap()
        };
        let mut t = HashMap::new();
        t.insert("model.embed_tokens.weight".to_string(), det((vocab, d)));
        for l in 0..2 {
            let p = format!("model.layers.{l}");
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                t.insert(format!("{p}.self_attn.{proj}.weight"), det((d, d)));
            }
            t.insert(format!("{p}.mlp.gate_proj.weight"), det((ff, d)));
            t.insert(format!("{p}.mlp.up_proj.weight"), det((ff, d)));
            t.insert(format!("{p}.mlp.down_proj.weight"), det((d, ff)));
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                let ones = Tensor::ones(d, DType::F32, &Device::Cpu).unwrap();
                t.insert(format!("{p}.{norm}.weight"), ones);
            }
        }
        t.insert(
            "model.norm.weight".to_string(),
            Tensor::ones(d, DType::F32, &Device::Cpu).unwrap(),
        );
        save(&t, dir.join("model.safetensors"));
        t
    }

    /// Head files for `questions` (the head config's list) over `base_dir`'s encoder.
    fn write_heads(dir: &Path, base_dir: &Path, questions: &Value, multi_label: bool) {
        std::fs::create_dir_all(dir).unwrap();
        let cfg = read_json(&base_dir.join("config.json")).unwrap();
        let hidden = cfg["hidden_size"].as_u64().unwrap() as usize;
        let head = json!({
            "paradigm": "direct_classifier", "pooling": "mean", "hidden_size": hidden,
            "model_type": cfg["model_type"], "multi_label": multi_label, "questions": questions,
        });
        std::fs::write(dir.join(HEAD_CONFIG), head.to_string()).unwrap();
        let mut weights = HashMap::new();
        for (i, q) in questions.as_array().unwrap().iter().enumerate() {
            let n = q["options"].as_array().unwrap().len();
            let w = (0..n * hidden)
                .map(|k| (k as f32 * 0.37 + i as f32).sin() * 0.1)
                .collect();
            let w = Tensor::from_vec(w, (n, hidden), &Device::Cpu).unwrap();
            let b = Tensor::zeros(n, DType::F32, &Device::Cpu).unwrap();
            weights.insert(format!("heads.{i}.weight"), w);
            weights.insert(format!("heads.{i}.bias"), b);
        }
        save(&weights, dir.join(HEAD_WEIGHTS));
    }

    fn one_choice() -> Value {
        json!([{"id": "q", "type": "choice", "options": ["a", "b", "c"]}])
    }

    fn logits(model: &DirectModel, state: &str) -> Vec<f64> {
        let question = Question::new_choice("q", vec!["a".into(), "b".into(), "c".into()]);
        let options = question.render_options();
        let req = ScoreRequest {
            state,
            question: &question,
            question_id: None,
            options: &options,
            strategy: ChunkStrategy::SlidingWindow,
            hypothesis_template: None,
            multi_label: false,
        };
        model.score_batch(&[req]).unwrap().remove(0).logits
    }

    #[test]
    fn a_full_fine_tune_replaces_the_base_weights_under_bare_or_prefixed_names() {
        let tmp = temp_dir("full_ft");
        let base = tmp.join("base");
        let weights = tiny_eurobert(&base);
        // Shift every weight, then store the fine-tune bare (as AutoModel names it) and prefixed.
        let tuned: HashMap<String, Tensor> = weights
            .iter()
            .map(|(k, t)| (k.clone(), (t + 0.05).unwrap()))
            .collect();
        let bare: HashMap<String, Tensor> = tuned
            .iter()
            .map(|(k, t)| (k.strip_prefix("model.").unwrap().to_string(), t.clone()))
            .collect();
        let dirs = ["plain", "bare", "prefixed"].map(|d| tmp.join(d));
        for dir in &dirs {
            write_heads(dir, &base, &one_choice(), false);
        }
        save(&bare, dirs[1].join("model.safetensors"));
        save(&tuned, dirs[2].join("model.safetensors"));

        let state = "w4 w9 w13 w5 w21 w7";
        let [plain, bare, prefixed] =
            dirs.map(|d| logits(&DirectModel::load(&base, &d).unwrap(), state));
        assert_ne!(plain, bare, "the fine-tune's weights are read");
        for (b, p) in bare.iter().zip(&prefixed) {
            assert!((b - p).abs() < 1e-6, "{bare:?} != {prefixed:?}");
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    // `finetune merge` read the encoder's tensors under the base file's `model.` names, which a
    // direct adapter does not use, and left the heads out of the merged directory.
    #[test]
    fn a_merged_direct_classifier_answers_like_its_base_and_adapter() {
        let tmp = temp_dir("merge");
        let (base, adapter) = (tmp.join("base"), tmp.join("adapter"));
        tiny_eurobert(&base);
        write_heads(&adapter, &base, &one_choice(), false);
        let key = "base_model.model.layers.1.self_attn.q_proj";
        let half = |shape: (usize, usize)| {
            (Tensor::ones(shape, DType::F32, &Device::Cpu).unwrap() * 0.5).unwrap()
        };
        let lora = HashMap::from([
            (format!("{key}.lora_A.weight"), half((2, 16))),
            (format!("{key}.lora_B.weight"), half((16, 2))),
        ]);
        save(&lora, adapter.join("adapter_model.safetensors"));
        let text = |v: Value| v.to_string();
        let cfg = text(json!({"peft_type": "LORA", "r": 2, "lora_alpha": 4.0}));
        std::fs::write(adapter.join("adapter_config.json"), cfg).unwrap();
        // Six tokens a window, so the merged model must cut the text as training did.
        let manifest = text(json!({
            "manifest_version": "1", "run_id": "ft_x", "status": "completed",
            "base_model": {"checkpoint_slug": "eurobert", "max_len": 6},
            "method": {"mode": "lora"}, "chunking": {"strategy": "sliding-window", "max_windows": 2},
        }));
        std::fs::write(adapter.join("training_manifest.json"), manifest).unwrap();
        std::fs::write(adapter.join("lemmata_calibration.json"), "{}").unwrap();

        let state = "w4 w9 w13 w5 w21 w7 w8 w6 w11 w17 w12 w20";
        let want = logits(&DirectModel::load(&base, &adapter).unwrap(), state);
        let stock = tmp.join("stock");
        write_heads(&stock, &base, &one_choice(), false);
        assert_ne!(
            want,
            logits(&DirectModel::load(&base, &stock).unwrap(), state)
        );

        let merged = tmp.join("merged");
        crate::model::merge_adapter_to_dir(&base, &adapter, &merged, false).unwrap();
        let spec = crate::model::ModelSpec::resolve(merged.to_str().unwrap(), None).unwrap();
        assert_eq!(spec.base_weights_dir(), merged);
        let got = logits(&DirectModel::load(&merged, &merged).unwrap(), state);
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-5, "{got:?} != {want:?}");
        }
        assert!(merged.join("lemmata_calibration.json").exists());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn padded_batches_match_one_window_at_a_time() {
        // A GPU runs windows of different lengths in one padded pass; the CPU runs one at a
        // time. The masks must keep padding out of attention and out of the mean.
        let tmp = temp_dir("padding");
        let tiny = tmp.join("tiny");
        tiny_eurobert(&tiny);
        let mut bases = vec![tiny];
        for name in ["eurobert", "neobert", "modernbert-nli", "deberta-v3"] {
            let dir = Path::new("models").join(name);
            if dir.join("model.safetensors").exists() {
                bases.push(dir);
            }
        }
        for (i, base) in bases.iter().enumerate() {
            let heads = tmp.join(format!("heads{i}"));
            write_heads(&heads, base, &one_choice(), false);
            let model = DirectModel::load(base, &heads).unwrap();
            let window = |text| {
                model
                    .windows(text, ChunkStrategy::TruncatePrefix)
                    .unwrap()
                    .0
                    .remove(0)
            };
            let seqs = [window("w4 w5"), window("w6 w7 w8 w9 w10 w11 w12 w13 w14")];
            assert!(seqs[0].len() < seqs[1].len());
            let together = model.pooled(&seqs).unwrap().to_vec2::<f32>().unwrap();
            for (row, seq) in together.iter().zip(&seqs) {
                let alone = model.pooled(std::slice::from_ref(seq)).unwrap();
                let alone = alone.to_vec2::<f32>().unwrap().remove(0);
                let diff = row
                    .iter()
                    .zip(&alone)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f32::max);
                // Padding changes the matmul shapes, so rounding differs: NeoBERT's 28 layers
                // drift by ~1e-5 of the row's largest value. Unmasked padding shifts it by ~1.
                let scale = alone.iter().fold(1f32, |m, v| m.max(v.abs()));
                assert!(
                    diff < 1e-4 * scale,
                    "{}: padded row differs by {diff} (scale {scale})",
                    base.display()
                );
            }
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn options_map_to_head_columns_by_key_or_position() {
        let tmp = temp_dir("columns");
        let base = tmp.join("base");
        tiny_eurobert(&base);
        let question = |q: Value| -> Question { serde_json::from_value(q).unwrap() };
        let churn = question(
            json!({"type": "noul", "instructions": "The customer may leave.",
            "criteria": ["false: stays", "true: leaves"]}),
        );
        let dept = question(json!({"type": "choice", "instructions": "Which team?",
            "criteria": {"billing": "invoices", "technical": "bugs", "other": null}}));
        let urgency = question(json!({"type": "score", "instructions": "How urgent?",
            "criteria": ["calm", "busy", "on fire"]}));
        // Heads in id order, with options worded unlike the questions' rendering: bare or
        // re-described choice keys, score levels by number, noul answers bare. Columns: churn
        // 0-1, dept 2-4, escalate 5-6, urgency 7-9.
        let heads = json!([
            {"id": "churn", "type": "noul", "options": ["false", "true"]},
            {"id": "dept", "type": "choice", "options": ["billing", "technical", "other: anything else"]},
            {"id": "escalate", "type": "noul", "options": ["false", "true"]},
            {"id": "urgency", "type": "score", "options": ["0", "1", "2"]},
        ]);
        let text = "w4 w5 w6 w7 w8 w9 w10 w11 w12 w13";
        let strategy = ChunkStrategy::SlidingWindow;
        for multi_label in [false, true] {
            let dir = tmp.join(format!("heads_{multi_label}"));
            write_heads(&dir, &base, &heads, multi_label);
            // Six tokens a window, so the text takes several.
            let manifest = json!({"base_model": {"max_len": 6}});
            std::fs::write(dir.join("training_manifest.json"), manifest.to_string()).unwrap();
            let model = DirectModel::load(&base, &dir).unwrap();
            let raw = model
                .forward(&model.windows(text, strategy).unwrap().0)
                .unwrap();
            assert!(raw.len() > 1, "{} windows", raw.len());
            let pooled = |columns: &[usize], max: bool| {
                let per_window: Vec<Vec<f64>> = raw
                    .iter()
                    .map(|w| columns.iter().map(|&c| f64::from(w[c])).collect())
                    .collect();
                if max {
                    max_pool(&per_window)
                } else {
                    crate::model::pool_window_logits(&per_window)
                }
            };
            let score = |id: Option<&str>, q: &Question, options: &[String]| {
                let req = ScoreRequest {
                    state: text,
                    question: q,
                    question_id: id,
                    options,
                    strategy,
                    hypothesis_template: None,
                    multi_label: false,
                };
                model.score_batch(&[req]).map(|mut s| s.remove(0).logits)
            };
            let all = |q: &Question| q.render_options();

            // Score and noul read by position and pool like single-label heads; a multi-label
            // head's choice questions keep each option's highest window logit.
            assert_ne!(pooled(&[7, 8, 9], true), pooled(&[7, 8, 9], false));
            let got = score(Some("urgency"), &urgency, &all(&urgency)).unwrap();
            assert_eq!(got, pooled(&[7, 8, 9], false));
            let got = score(Some("dept"), &dept, &all(&dept)).unwrap();
            assert_eq!(got, pooled(&[2, 3, 4], multi_label));
            let shortlist = ["other".to_string(), "billing: invoices".to_string()];
            let got = score(Some("dept"), &dept, &shortlist).unwrap();
            assert_eq!(got, pooled(&[4, 2], multi_label));
            // Two noul questions share their options, so the id tells their heads apart.
            let got = score(Some("churn"), &churn, &all(&churn)).unwrap();
            assert_eq!(got, pooled(&[0, 1], false));
            let got = score(Some("escalate"), &churn, &all(&churn)).unwrap();
            assert_eq!(got, pooled(&[5, 6], false));
            let err = score(None, &churn, &all(&churn)).unwrap_err().to_string();
            assert!(err.contains("have the same options"), "{err}");
            // Without an id, a question whose type and options fit one head gets that head.
            let got = score(None, &urgency, &all(&urgency)).unwrap();
            assert_eq!(got, pooled(&[7, 8, 9], false));

            let err = score(Some("dept"), &dept, &["sales".to_string()]).unwrap_err();
            assert!(
                err.to_string()
                    .contains("'sales' is not one of the options"),
                "{err}"
            );
            let four = question(json!({"type": "score", "instructions": "How urgent?",
                "criteria": ["calm", "busy", "urgent", "on fire"]}));
            let err = score(Some("urgency"), &four, &all(&four)).unwrap_err();
            assert!(err.to_string().contains("has 3 options"), "{err}");
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn an_edited_description_keeps_the_column_of_its_key() {
        let read = |trained: [&str; 2], criteria: Value| {
            let head = Head {
                id: "team".into(),
                qtype: QuestionType::Choice,
                options: trained.map(String::from).to_vec(),
                offset: 0,
            };
            let q = json!({"type": "choice", "instructions": "Team?", "criteria": criteria});
            let q: Question = serde_json::from_value(q).unwrap();
            columns(&head, &q, &q.render_options()).ok()
        };
        // Both keys begin with `api`, and both options read the head of the first one.
        let trained = ["api:billing: Invoices", "api:limits: Quotas"];
        let edited = json!({"api:limits": "Quotas and rates", "api:billing": "Refunds too"});
        assert_eq!(read(trained, edited), Some(vec![1, 0]));
        // One key is the start of the other one.
        let edited = json!({"api:limits": "Quotas and rates", "api": "All else"});
        assert_eq!(
            read(["api:limits: Quotas", "api: Rest"], edited),
            Some(vec![0, 1])
        );
        // `--labels "billing: refunds,sales"` gives keys that hold their description.
        let inline = json!({"billing: refunds": null, "sales": null});
        assert_eq!(
            read(["sales: Orders", "billing: Invoices"], inline),
            Some(vec![1, 0])
        );
        // `api` could be either of them.
        assert_eq!(
            read(trained, json!({"api": "All of it", "sales": null})),
            None
        );
    }

    #[test]
    fn multi_label_windows_keep_each_options_highest_logit() {
        let windows = vec![
            vec![0.5, -2.0, 1.0],
            vec![3.0, -4.0, 0.0],
            vec![-1.0, -1.0, 0.5],
        ];
        assert_eq!(max_pool(&windows), vec![3.0, -1.0, 1.0]);
        assert_eq!(max_pool(&windows[..1]), windows[0]);
    }

    #[test]
    fn multi_label_windows_weigh_by_the_highest_logits_they_supply() {
        let windows = vec![
            vec![3.0, 0.0, 1.0],
            vec![1.0, 2.0, 1.0],
            vec![0.0, 1.0, -1.0],
        ];
        // Option 0 peaks in window 0, option 1 in window 1, and option 2 in both: the first counts.
        assert_eq!(max_pool_weights(&windows), vec![2.0, 1.0, 0.0]);
    }

    #[test]
    fn max_len_prefers_training_then_the_encoders_capped_limit() {
        let cfg = serde_json::json!({"max_position_embeddings": 8192});
        let manifest = serde_json::json!({"base_model": {"max_len": 2048}});
        assert_eq!(direct_max_len(Some(&manifest), &cfg), 2048);
        assert_eq!(direct_max_len(None, &cfg), 512);
        assert_eq!(
            direct_max_len(None, &serde_json::json!({"max_length": 128})),
            128
        );
        assert_eq!(
            direct_max_len(Some(&serde_json::json!({})), &serde_json::json!({})),
            512
        );
    }
}
