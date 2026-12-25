//! NeoBERT masked-LM inference on CPU with candle, ported from the reference code that ships
//! with `chandar-lab/NeoBERT` (`model.py` and `rotary.py`).
//!
//! `tests/neobert_parity_test.rs` compares it with the Python reference code.

use std::path::Path;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{Embedding, Linear, RmsNorm, VarBuilder};

/// `precompute_freqs_cis` default. config.json has no rope theta.
const ROPE_THETA: f32 = 10_000.0;

/// The `NeoBERTConfig` fields the forward pass reads.
#[derive(serde::Deserialize)]
struct Config {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    intermediate_size: usize,
    norm_eps: f64,
    vocab_size: usize,
    max_length: usize,
}

/// One pre-norm `EncoderBlock`: x + attn(attention_norm(x)), then x + ffn(ffn_norm(x)).
struct Block {
    attention_norm: RmsNorm,
    qkv: Linear,
    wo: Linear,
    ffn_norm: RmsNorm,
    /// xformers `SwiGLU` packs w1 (gate) over w2 (up) in one `w12` matrix.
    w12: Linear,
    w3: Linear,
    n_heads: usize,
}

impl Block {
    fn load(vb: VarBuilder, cfg: &Config) -> candle_core::Result<Self> {
        let d = cfg.hidden_size;
        // EncoderBlock: int(2 * intermediate_size / 3), rounded up to a multiple of 8.
        let ffn = (2 * cfg.intermediate_size / 3).div_ceil(8) * 8;
        Ok(Self {
            attention_norm: candle_nn::rms_norm(d, cfg.norm_eps, vb.pp("attention_norm"))?,
            qkv: candle_nn::linear_no_bias(d, 3 * d, vb.pp("qkv"))?,
            wo: candle_nn::linear_no_bias(d, d, vb.pp("wo"))?,
            ffn_norm: candle_nn::rms_norm(d, cfg.norm_eps, vb.pp("ffn_norm"))?,
            w12: candle_nn::linear_no_bias(d, 2 * ffn, vb.pp("ffn.w12"))?,
            w3: candle_nn::linear_no_bias(ffn, d, vb.pp("ffn.w3"))?,
            n_heads: cfg.num_attention_heads,
        })
    }

    /// `x` is (batch, seq, d). `key_bias` is (batch, 1, 1, seq): 0 for real tokens, a large
    /// negative value for padding.
    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        key_bias: Option<&Tensor>,
    ) -> candle_core::Result<Tensor> {
        let (b, t, d) = x.dims3()?;
        let hd = d / self.n_heads;
        // `qkv(x).view(b, t, heads, 3 * hd).chunk(3)`: each head's q, k and v sit side by side,
        // not all queries, then all keys, then all values.
        let qkv = x
            .apply(&self.attention_norm)?
            .apply(&self.qkv)?
            .reshape((b, t, self.n_heads, 3, hd))?
            .permute((3, 0, 2, 1, 4))?;
        // `rotary.py` rotates (x[2i], x[2i+1]) as one complex number, which is `rope_i`.
        let q = candle_nn::rotary_emb::rope_i(&qkv.get(0)?.contiguous()?, cos, sin)?;
        let k = candle_nn::rotary_emb::rope_i(&qkv.get(1)?.contiguous()?, cos, sin)?;
        let v = qkv.get(2)?.contiguous()?;
        let mut att = (q.matmul(&k.t()?)? / (hd as f64).sqrt())?;
        if let Some(bias) = key_bias {
            att = att.broadcast_add(bias)?;
        }
        let att = candle_nn::ops::softmax_last_dim(&att)?;
        let ctx = att.matmul(&v)?.transpose(1, 2)?.reshape((b, t, d))?;
        let x = (x + ctx.apply(&self.wo)?)?;
        // SwiGLU: w3(silu(x w1) * (x w2)).
        let ff = candle_nn::ops::swiglu(&x.apply(&self.ffn_norm)?.apply(&self.w12)?)?;
        x + ff.apply(&self.w3)?
    }
}

/// Read `dir/config.json`.
fn read_config(dir: &Path) -> Result<Config> {
    let path = dir.join("config.json");
    let text = std::fs::read_to_string(&path)
        .with_context(|| format!("Failed to read {}", path.display()))?;
    serde_json::from_str(&text)
        .with_context(|| format!("Malformed NeoBERT config in {}", path.display()))
}

/// The bare NeoBERT encoder (`NeoBERT` in model.py): embeddings, blocks, and the final RMSNorm.
pub struct NeoBert {
    embed: Embedding,
    blocks: Vec<Block>,
    layer_norm: RmsNorm,
    /// RoPE tables for positions 0..max_length, (max_length, head_dim / 2), like `freqs_cis`.
    cos: Tensor,
    sin: Tensor,
    device: Device,
}

impl NeoBert {
    /// Load the encoder described by `dir/config.json` from `vb`, which holds the encoder's bare
    /// tensor names (`encoder.weight`, `transformer_encoder.0.…`, `layer_norm.weight`).
    pub fn load_with_vb(dir: &Path, vb: VarBuilder<'_>, device: Device) -> Result<Self> {
        Self::new(&read_config(dir)?, vb, device)
    }

    fn new(cfg: &Config, vb: VarBuilder<'_>, device: Device) -> Result<Self> {
        let blocks = (0..cfg.num_hidden_layers)
            .map(|i| Block::load(vb.pp(format!("transformer_encoder.{i}")), cfg))
            .collect::<candle_core::Result<Vec<_>>>()?;

        // precompute_freqs_cis, in f32 as torch computes it: angle = pos / theta^(2i / head_dim).
        let head_dim = cfg.hidden_size / cfg.num_attention_heads;
        let half = head_dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0 / ROPE_THETA.powf((2 * i) as f32 / head_dim as f32))
            .collect();
        let angles: Vec<f32> = (0..cfg.max_length)
            .flat_map(|p| inv_freq.iter().map(move |f| p as f32 * f))
            .collect();
        let angles = Tensor::from_vec(angles, (cfg.max_length, half), &device)?;
        let dtype = vb.dtype();

        Ok(Self {
            embed: candle_nn::embedding(cfg.vocab_size, cfg.hidden_size, vb.pp("encoder"))?,
            blocks,
            layer_norm: candle_nn::rms_norm(cfg.hidden_size, cfg.norm_eps, vb.pp("layer_norm"))?,
            cos: angles.cos()?.to_dtype(dtype)?,
            sin: angles.sin()?.to_dtype(dtype)?,
            device,
        })
    }

    /// Final normalized hidden states, (batch, seq, hidden), for `ids` (batch, seq). `mask`
    /// (batch, seq, F32) is 1 for real tokens and 0 for padding, which no token attends to.
    pub fn forward(&self, ids: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let _f32 = super::native::cuda_f32_guard();
        self.forward_unpinned(ids, mask)
    }

    pub(super) fn forward_unpinned(&self, ids: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let (b, t) = ids.dims2()?;
        let max_len = self.cos.dim(0)?;
        if t == 0 || t > max_len {
            bail!("NeoBERT reads 1 to {max_len} tokens, got {t}");
        }
        let cos = self.cos.narrow(0, 0, t)?;
        let sin = self.sin.narrow(0, 0, t)?;
        let mut x = self.embed.forward(ids)?;
        let dtype = x.dtype();
        let key_bias = mask
            .map(|m| m.to_dtype(dtype)?.affine(1e9, -1e9)?.reshape((b, 1, 1, t)))
            .transpose()?;
        for block in &self.blocks {
            x = block.forward(&x, &cos, &sin, key_bias.as_ref())?;
        }
        Ok(x.apply(&self.layer_norm)?)
    }
}

/// NeoBERT masked-LM (pre-RMSNorm, SwiGLU, RoPE), ported from model.py.
pub struct NeoBertMlm {
    model: NeoBert,
    decoder: Linear,
}

impl NeoBertMlm {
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

    /// Load `NeoBertMlm` from `dir/config.json` using a caller-supplied `VarBuilder` (e.g. `PeftBackend`).
    pub fn load_with_vb(dir: &Path, vb: VarBuilder<'_>, device: Device) -> Result<Self> {
        let cfg = read_config(dir)?;
        Ok(Self {
            model: NeoBert::new(&cfg, vb.pp("model"), device)?,
            decoder: candle_nn::linear(cfg.hidden_size, cfg.vocab_size, vb.pp("decoder"))?,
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
        if let Some(p) = positions.iter().find(|&&p| p >= ids.len()) {
            bail!("position {p} is outside the {}-token sequence", ids.len());
        }
        if positions.is_empty() {
            return Ok(Vec::new());
        }
        // The decoder acts per token, so only the requested rows need it.
        let rows = positions.iter().map(|&p| p as u32).collect::<Vec<_>>();
        let _f32 = super::native::cuda_f32_guard();
        let input = Tensor::new(ids, &self.model.device)?.unsqueeze(0)?;
        let logits = self
            .model
            .forward_unpinned(&input, None)?
            .squeeze(0)?
            .index_select(&Tensor::new(rows, &self.model.device)?, 0)?
            .apply(&self.decoder)?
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
        let vocab = self.model.embed.embeddings().dim(0)?;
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
            .apply(&self.decoder)?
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
