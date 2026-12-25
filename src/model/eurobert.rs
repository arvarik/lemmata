//! EuroBERT masked-LM inference on CPU with candle, ported from `modeling_eurobert.py`, the
//! reference code that ships with `EuroBERT/EuroBERT-210m`.
//!
//! EuroBERT is a Llama-style encoder: pre-norm RMSNorm layers, half-split RoPE, a SwiGLU MLP, and
//! bidirectional attention with no causal mask. The masked-LM head is one linear layer.
//!
//! `tests/eurobert_parity_test.rs` compares it with transformers.

use std::path::Path;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{Embedding, Linear, RmsNorm, VarBuilder};
use candle_nn::{ops::softmax_last_dim, rotary_emb::rope};
use candle_transformers::utils::repeat_kv;
use serde::Deserialize;

/// The `config.json` fields the encoder reads. Optional fields default as in
/// `configuration_eurobert.py`.
#[derive(Deserialize)]
struct Config {
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: Option<usize>,
    head_dim: Option<usize>,
    rms_norm_eps: f64,
    rope_theta: f64,
    rope_scaling: Option<serde_json::Value>,
    hidden_act: String,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    mlp_bias: bool,
}

/// One `EuroBertDecoderLayer`: RMSNorm, attention, residual, then RMSNorm, SwiGLU MLP, residual.
struct Layer {
    input_norm: RmsNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    post_norm: RmsNorm,
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
}

impl Layer {
    fn load(vb: VarBuilder, cfg: &Config, n_kv_heads: usize, head_dim: usize) -> Result<Self> {
        let (d, ff) = (cfg.hidden_size, cfg.intermediate_size);
        let q_out = cfg.num_attention_heads * head_dim;
        let kv_out = n_kv_heads * head_dim;
        let attn = vb.pp("self_attn");
        let mlp = vb.pp("mlp");
        let linear = |i, o, bias, vb| candle_nn::linear_b(i, o, bias, vb);
        Ok(Self {
            input_norm: candle_nn::rms_norm(d, cfg.rms_norm_eps, vb.pp("input_layernorm"))?,
            q_proj: linear(d, q_out, cfg.attention_bias, attn.pp("q_proj"))?,
            k_proj: linear(d, kv_out, cfg.attention_bias, attn.pp("k_proj"))?,
            v_proj: linear(d, kv_out, cfg.attention_bias, attn.pp("v_proj"))?,
            o_proj: linear(q_out, d, cfg.attention_bias, attn.pp("o_proj"))?,
            post_norm: candle_nn::rms_norm(d, cfg.rms_norm_eps, vb.pp("post_attention_layernorm"))?,
            gate_proj: linear(d, ff, cfg.mlp_bias, mlp.pp("gate_proj"))?,
            up_proj: linear(d, ff, cfg.mlp_bias, mlp.pp("up_proj"))?,
            down_proj: linear(ff, d, cfg.mlp_bias, mlp.pp("down_proj"))?,
            n_heads: cfg.num_attention_heads,
            n_kv_heads,
            head_dim,
        })
    }

    /// `x` is (batch, seq, d). `cos` and `sin` are (seq, head_dim / 2). `key_bias` is
    /// (batch, 1, 1, seq): 0 for real tokens, a large negative value for padding.
    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        key_bias: Option<&Tensor>,
    ) -> candle_core::Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let h = x.apply(&self.input_norm)?;
        let heads = |proj: &Linear, n: usize| -> candle_core::Result<Tensor> {
            h.apply(proj)?
                .reshape((b, t, n, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        let q = rope(&heads(&self.q_proj, self.n_heads)?, cos, sin)?;
        let k = rope(&heads(&self.k_proj, self.n_kv_heads)?, cos, sin)?;
        let v = heads(&self.v_proj, self.n_kv_heads)?;
        let groups = self.n_heads / self.n_kv_heads;
        let k = repeat_kv(k, groups)?;
        let v = repeat_kv(v, groups)?;
        // Bidirectional: every token attends to every real token.
        let mut att = (q.matmul(&k.t()?)? * (self.head_dim as f64).powf(-0.5))?;
        if let Some(bias) = key_bias {
            att = att.broadcast_add(bias)?;
        }
        let ctx = softmax_last_dim(&att)?
            .matmul(&v)?
            .transpose(1, 2)?
            .reshape((b, t, self.n_heads * self.head_dim))?;
        let x = (x + ctx.apply(&self.o_proj)?)?;
        let h = x.apply(&self.post_norm)?;
        let ff = (h.apply(&self.gate_proj)?.silu()? * h.apply(&self.up_proj)?)?;
        x + ff.apply(&self.down_proj)?
    }
}

/// Read and check `dir/config.json`.
fn read_config(dir: &Path) -> Result<Config> {
    let path = dir.join("config.json");
    let text = std::fs::read_to_string(&path)
        .with_context(|| format!("Failed to read {}", path.display()))?;
    let cfg: Config = serde_json::from_str(&text)
        .with_context(|| format!("Malformed EuroBERT config in {}", path.display()))?;
    if cfg.hidden_act != "silu" {
        bail!("unsupported hidden_act '{}', expected silu", cfg.hidden_act);
    }
    // ponytail: default RoPE only. Port the rope_scaling variants if a checkpoint sets one.
    if cfg.rope_scaling.is_some() {
        bail!("rope_scaling is not supported");
    }
    Ok(cfg)
}

/// The bare EuroBERT encoder (`EuroBertModel`): token embeddings, the layers, and the final norm.
pub struct EuroBert {
    embed_tokens: Embedding,
    layers: Vec<Layer>,
    norm: RmsNorm,
    head_dim: usize,
    rope_theta: f64,
    rope_cache: std::sync::Mutex<Option<(usize, Tensor, Tensor)>>,
    device: Device,
}

impl EuroBert {
    /// Load the encoder described by `dir/config.json` from `vb`, which holds the encoder's bare
    /// tensor names (`embed_tokens.weight`, `layers.0.…`, `norm.weight`).
    pub fn load_with_vb(dir: &Path, vb: VarBuilder<'_>, device: Device) -> Result<Self> {
        Self::new(&read_config(dir)?, vb, device)
    }

    fn new(cfg: &Config, vb: VarBuilder<'_>, device: Device) -> Result<Self> {
        let n_kv_heads = cfg.num_key_value_heads.unwrap_or(cfg.num_attention_heads);
        let head_dim = cfg
            .head_dim
            .unwrap_or(cfg.hidden_size / cfg.num_attention_heads);
        if n_kv_heads == 0 || !cfg.num_attention_heads.is_multiple_of(n_kv_heads) {
            bail!(
                "num_attention_heads={} is not a multiple of num_key_value_heads={n_kv_heads}",
                cfg.num_attention_heads
            );
        }
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| Layer::load(vb.pp(format!("layers.{i}")), cfg, n_kv_heads, head_dim))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            embed_tokens: candle_nn::embedding(
                cfg.vocab_size,
                cfg.hidden_size,
                vb.pp("embed_tokens"),
            )?,
            layers,
            norm: candle_nn::rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm"))?,
            head_dim,
            rope_theta: cfg.rope_theta,
            rope_cache: std::sync::Mutex::new(None),
            device,
        })
    }

    /// `EuroBertRotaryEmbedding` for positions `0..seq`: (seq, head_dim / 2) cos and sin tables,
    /// computed in f32 like the reference and cached up to the longest sequence seen so far.
    fn rope_tables(&self, seq: usize, dtype: DType) -> candle_core::Result<(Tensor, Tensor)> {
        if let Ok(guard) = self.rope_cache.lock()
            && let Some((cap, cos, sin)) = guard.as_ref()
            && *cap >= seq
            && cos.dtype() == dtype
        {
            return Ok((cos.narrow(0, 0, seq)?, sin.narrow(0, 0, seq)?));
        }
        let cap = seq.max(512);
        let half = self.head_dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0 / (self.rope_theta as f32).powf((2 * i) as f32 / self.head_dim as f32))
            .collect();
        let angles: Vec<f32> = (0..cap)
            .flat_map(|p| inv_freq.iter().map(move |f| p as f32 * f))
            .collect();
        let angles = Tensor::from_vec(angles, (cap, half), &self.device)?;
        let cos = angles.cos()?.to_dtype(dtype)?;
        let sin = angles.sin()?.to_dtype(dtype)?;
        let out = (cos.narrow(0, 0, seq)?, sin.narrow(0, 0, seq)?);
        if let Ok(mut guard) = self.rope_cache.lock() {
            *guard = Some((cap, cos, sin));
        }
        Ok(out)
    }

    /// Final normalized hidden states, (batch, seq, hidden), for `ids` (batch, seq). `mask`
    /// (batch, seq, F32) is 1 for real tokens and 0 for padding, which no token attends to.
    pub fn forward(&self, ids: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let _f32 = super::native::cuda_f32_guard();
        self.forward_unpinned(ids, mask)
    }

    pub(super) fn forward_unpinned(&self, ids: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let (b, t) = ids.dims2()?;
        if t == 0 {
            bail!("EuroBERT needs at least one token");
        }
        let mut h = self.embed_tokens.forward(ids)?;
        let dtype = h.dtype();
        let (cos, sin) = self.rope_tables(t, dtype)?;
        let key_bias = mask
            .map(|m| m.to_dtype(dtype)?.affine(1e9, -1e9)?.reshape((b, 1, 1, t)))
            .transpose()?;
        for layer in &self.layers {
            h = layer.forward(&h, &cos, &sin, key_bias.as_ref())?;
        }
        Ok(self.norm.forward(&h)?)
    }
}

/// EuroBERT masked-LM (Llama-style bidirectional encoder), ported from modeling_eurobert.py.
pub struct EuroBertMlm {
    model: EuroBert,
    lm_head: Linear,
}

impl EuroBertMlm {
    /// Load `dir` (config.json + model.safetensors), F32 on CPU.
    pub fn load(dir: &Path) -> Result<Self> {
        let device = crate::model::native::device()?;
        // SAFETY: the file is memory-mapped read-only and is not modified while lemmata runs.
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(
                &[dir.join("model.safetensors")],
                DType::F32,
                &device,
            )?
        };
        Self::load_with_vb(dir, vb, device)
    }

    /// Load `EuroBertMlm` from `dir/config.json` using a caller-supplied `VarBuilder` (e.g. `PeftBackend`).
    pub fn load_with_vb(dir: &Path, vb: VarBuilder<'_>, device: Device) -> Result<Self> {
        let cfg = read_config(dir)?;
        Ok(Self {
            model: EuroBert::new(&cfg, vb.pp("model"), device)?,
            // `nn.Linear(hidden, vocab, config.mlp_bias)`, untied from the embeddings.
            lm_head: candle_nn::linear_b(
                cfg.hidden_size,
                cfg.vocab_size,
                cfg.mlp_bias,
                vb.pp("lm_head"),
            )?,
        })
    }

    /// Final normalized hidden states, (seq, hidden), for one unpadded sequence.
    fn hidden(&self, ids: &[u32]) -> Result<Tensor> {
        let input = Tensor::new(ids, &self.model.device)?.unsqueeze(0)?;
        Ok(self.model.forward(&input, None)?.squeeze(0)?)
    }

    /// Masked-LM logits for one unpadded sequence of token ids, at `positions` only.
    /// Returns one vocab-sized row per position, in the order given.
    pub fn mlm_logits_at(&self, ids: &[u32], positions: &[usize]) -> Result<Vec<Vec<f32>>> {
        if ids.is_empty() {
            bail!("EuroBERT needs at least one token");
        }
        if let Some(&p) = positions.iter().find(|&&p| p >= ids.len()) {
            bail!("position {p} is outside the {}-token sequence", ids.len());
        }
        if positions.is_empty() {
            return Ok(Vec::new());
        }
        let idx = Tensor::new(
            positions.iter().map(|&p| p as u32).collect::<Vec<_>>(),
            &self.model.device,
        )?;
        let _f32 = super::native::cuda_f32_guard();
        let input = Tensor::new(ids, &self.model.device)?.unsqueeze(0)?;
        // The vocabulary is 128256 tokens, so the head reads only the requested rows.
        let logits = self
            .model
            .forward_unpinned(&input, None)?
            .squeeze(0)?
            .index_select(&idx, 0)?
            .apply(&self.lm_head)?
            .to_dtype(DType::F32)?;
        Ok(logits.to_vec2::<f32>()?)
    }

    /// Masked-LM logits for a padded batch of sequences, gathering only `positions[i]` per sequence.
    pub fn mlm_logits_at_batch(
        &self,
        seqs: &[Vec<u32>],
        positions: &[Vec<usize>],
    ) -> Result<Vec<Vec<Vec<f32>>>> {
        if seqs.len() != positions.len() {
            bail!(
                "expected one position list per sequence ({} vs {})",
                seqs.len(),
                positions.len()
            );
        }
        if seqs.is_empty() {
            return Ok(Vec::new());
        }
        let _f32 = super::native::cuda_f32_guard();
        let vocab = self.model.embed_tokens.embeddings().dim(0)?;
        let (input, mask) = super::native::padded(seqs, vocab, &self.model.device)?;
        let (b, t) = input.dims2()?;
        let has_padding = seqs.iter().any(|s| s.len() < t);
        let h = self
            .model
            .forward_unpinned(&input, has_padding.then_some(&mask))?;
        let d = h.dim(2)?;
        let mut rows = Vec::new();
        for (i, (seq, pos)) in seqs.iter().zip(positions).enumerate() {
            for &p in pos {
                if p >= seq.len() {
                    bail!("position {p} is outside the {}-token sequence", seq.len());
                }
                rows.push((i * t + p) as u32);
            }
        }
        if rows.is_empty() {
            return Ok(vec![Vec::new(); b]);
        }
        let idx = Tensor::new(rows, &self.model.device)?;
        let logits = h
            .reshape((b * t, d))?
            .index_select(&idx, 0)?
            .apply(&self.lm_head)?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        let mut out = Vec::with_capacity(b);
        let mut at = 0;
        for pos in positions {
            out.push(logits[at..at + pos.len()].to_vec());
            at += pos.len();
        }
        Ok(out)
    }

    /// Mean of the final normalized hidden states over all tokens, for linear probes.
    pub fn mean_hidden(&self, ids: &[u32]) -> Result<Vec<f32>> {
        Ok(self
            .hidden(ids)?
            .mean(0)?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?)
    }
}
