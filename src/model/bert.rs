//! The BERT family on candle: `bert`, `roberta`, `xlm-roberta`, `electra` and `distilbert`, with
//! their `*ForSequenceClassification` heads, ported from Hugging Face transformers.
//!
//! All five are one encoder: a table of absolute positions, and layers that normalize after each
//! residual. They differ in tensor names, in how they number positions, in token types and in the
//! head, so one module reads them all.
//!
//! candle-transformers has three of these models, but they do not match the checkpoints. Its
//! `bert` numbers RoBERTa's positions from 0 and has no ELECTRA projection. Its `distilbert`
//! applies the tanh GELU where the reference applies the exact one. None of them refuses a
//! sequence longer than the position table, and on a GPU a lookup past the end of a table also
//! breaks every later call of the process.
//!
//! `tests/bert_parity_test.rs` compares this module with transformers.

use anyhow::{Context, Result, bail};
use candle_core::{DType, Module, Tensor};
use candle_nn::{Activation, Embedding, LayerNorm, Linear, VarBuilder, ops::softmax_last_dim};
use serde::Deserialize;
use serde_json::Value;

use super::native::position_limit;

/// The `model_type`s in config.json that this module loads.
pub const MODEL_TYPES: [&str; 5] = ["bert", "roberta", "xlm-roberta", "electra", "distilbert"];

/// The `config.json` fields the encoder reads, with DistilBERT's names as aliases. Fields that a
/// file may leave out default as in transformers' config classes.
#[derive(Deserialize)]
struct Config {
    model_type: String,
    vocab_size: usize,
    #[serde(alias = "dim")]
    hidden_size: usize,
    #[serde(alias = "n_layers")]
    num_hidden_layers: usize,
    #[serde(alias = "n_heads")]
    num_attention_heads: usize,
    #[serde(alias = "hidden_dim")]
    intermediate_size: usize,
    #[serde(default, alias = "activation")]
    hidden_act: Activation,
    max_position_embeddings: usize,
    type_vocab_size: Option<usize>,
    layer_norm_eps: Option<f64>,
    /// ELECTRA only: the width of the embeddings, which `embeddings_project` maps to `hidden_size`.
    embedding_size: Option<usize>,
    pad_token_id: Option<u32>,
    position_embedding_type: Option<String>,
    #[serde(default)]
    is_decoder: bool,
}

/// A layer's tensors: query, key, value, output and its norm, then the two feed-forward layers and
/// their norm.
const LAYER_NAMES: [&str; 8] = [
    "attention.self.query",
    "attention.self.key",
    "attention.self.value",
    "attention.output.dense",
    "attention.output.LayerNorm",
    "intermediate.dense",
    "output.dense",
    "output.LayerNorm",
];
const DISTILBERT_LAYER_NAMES: [&str; 8] = [
    "attention.q_lin",
    "attention.k_lin",
    "attention.v_lin",
    "attention.out_lin",
    "sa_layer_norm",
    "ffn.lin1",
    "ffn.lin2",
    "output_layer_norm",
];

/// One post-norm layer: norm(x + attention(x)), then norm(h + feed_forward(h)).
struct Layer {
    query: Linear,
    key: Linear,
    value: Linear,
    out: Linear,
    attention_norm: LayerNorm,
    up: Linear,
    down: Linear,
    output_norm: LayerNorm,
    act: Activation,
    n_heads: usize,
}

impl Layer {
    fn load(vb: VarBuilder, names: [&str; 8], cfg: &Config, eps: f64) -> Result<Self> {
        let (d, ff) = (cfg.hidden_size, cfg.intermediate_size);
        let [
            query,
            key,
            value,
            out,
            attention_norm,
            up,
            down,
            output_norm,
        ] = names.map(|name| vb.pp(name));
        Ok(Self {
            query: candle_nn::linear(d, d, query)?,
            key: candle_nn::linear(d, d, key)?,
            value: candle_nn::linear(d, d, value)?,
            out: candle_nn::linear(d, d, out)?,
            attention_norm: candle_nn::layer_norm(d, eps, attention_norm)?,
            up: candle_nn::linear(d, ff, up)?,
            down: candle_nn::linear(ff, d, down)?,
            output_norm: candle_nn::layer_norm(d, eps, output_norm)?,
            act: cfg.hidden_act,
            n_heads: cfg.num_attention_heads,
        })
    }

    /// `x` is (batch, seq, d). `key_bias` is (batch, 1, 1, seq): 0 for real tokens, a large
    /// negative value for padding.
    fn forward(&self, x: &Tensor, key_bias: Option<&Tensor>) -> candle_core::Result<Tensor> {
        let (b, t, d) = x.dims3()?;
        let head_dim = d / self.n_heads;
        let heads = |proj: &Linear| -> candle_core::Result<Tensor> {
            x.apply(proj)?
                .reshape((b, t, self.n_heads, head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        let (q, k, v) = (heads(&self.query)?, heads(&self.key)?, heads(&self.value)?);
        let mut att = (q.matmul(&k.t()?)? / (head_dim as f64).sqrt())?;
        if let Some(bias) = key_bias {
            att = att.broadcast_add(bias)?;
        }
        let ctx = softmax_last_dim(&att)?
            .matmul(&v)?
            .transpose(1, 2)?
            .reshape((b, t, d))?;
        let h = (x + ctx.apply(&self.out)?)?.apply(&self.attention_norm)?;
        let ff = h.apply(&self.up)?.apply(&self.act)?.apply(&self.down)?;
        (h + ff)?.apply(&self.output_norm)
    }
}

/// The bare encoder: `BertModel`, `RobertaModel`, `XLMRobertaModel`, `ElectraModel` or
/// `DistilBertModel` without the pooler, which many checkpoints do not have.
pub struct Bert {
    model_type: String,
    hidden: usize,
    words: Embedding,
    positions: Embedding,
    types: Option<Embedding>,
    norm: LayerNorm,
    project: Option<Linear>,
    layers: Vec<Layer>,
    /// RoBERTa and XLM-R: the padding id, which their positions count from.
    pad: Option<u32>,
    max_tokens: usize,
}

impl Bert {
    /// Load the encoder that `cfg`, the parsed `config.json`, describes. `vb` holds its tensors
    /// bare, as a saved encoder does, or under the family's prefix (`bert.`), as a saved task
    /// model does.
    pub fn load(cfg: &Value, vb: VarBuilder) -> Result<Self> {
        let max_tokens = position_limit(cfg).unwrap_or(0);
        let cfg = Config::deserialize(cfg).context("Malformed BERT-family config.json")?;
        let prefix = match cfg.model_type.as_str() {
            "roberta" | "xlm-roberta" => "roberta",
            family @ ("bert" | "electra" | "distilbert") => family,
            other => bail!(
                "model_type '{other}' is not a bert, roberta, xlm-roberta, electra or distilbert model"
            ),
        };
        let d = cfg.hidden_size;
        if cfg.num_attention_heads == 0 || !d.is_multiple_of(cfg.num_attention_heads) {
            bail!(
                "hidden_size {d} is not a multiple of num_attention_heads {}",
                cfg.num_attention_heads
            );
        }
        // Both change the attention, so ignoring them would give wrong answers without an error.
        if let Some(kind) = cfg.position_embedding_type.as_deref()
            && kind != "absolute"
        {
            bail!("position_embedding_type '{kind}' is not supported, expected absolute");
        }
        if cfg.is_decoder {
            bail!("is_decoder is set, and lemmata runs encoders only");
        }

        let vb = if vb.contains_tensor(&format!("{prefix}.embeddings.word_embeddings.weight")) {
            vb.pp(prefix)
        } else {
            vb
        };
        let distilbert = prefix == "distilbert";
        let (layers, names) = if distilbert {
            (vb.pp("transformer.layer"), DISTILBERT_LAYER_NAMES)
        } else {
            (vb.pp("encoder.layer"), LAYER_NAMES)
        };
        let eps = cfg.layer_norm_eps.unwrap_or(1e-12);
        let e = cfg.embedding_size.unwrap_or(d);
        let embeddings = vb.pp("embeddings");
        let table = |rows, name| candle_nn::embedding(rows, e, embeddings.pp(name));
        let pad = (prefix == "roberta").then(|| cfg.pad_token_id.unwrap_or(1));
        Ok(Self {
            hidden: d,
            words: table(cfg.vocab_size, "word_embeddings")?,
            positions: table(cfg.max_position_embeddings, "position_embeddings")?,
            types: (!distilbert)
                .then(|| table(cfg.type_vocab_size.unwrap_or(2), "token_type_embeddings"))
                .transpose()?,
            norm: candle_nn::layer_norm(e, eps, embeddings.pp("LayerNorm"))?,
            project: (e != d)
                .then(|| candle_nn::linear(e, d, vb.pp("embeddings_project")))
                .transpose()?,
            layers: (0..cfg.num_hidden_layers)
                .map(|i| Layer::load(layers.pp(i), names, &cfg, eps))
                .collect::<Result<_>>()?,
            max_tokens,
            pad,
            model_type: cfg.model_type,
        })
    }

    /// Last hidden states, (batch, seq, hidden), for `ids` (batch, seq). `mask` (batch, seq) is 1
    /// for real tokens and 0 for padding, which no token attends to. `types` (batch, seq) is 1 for
    /// the second text of a pair and 0 elsewhere. Only BERT and ELECTRA read it: the others do not
    /// tell the two texts apart.
    pub fn forward(
        &self,
        ids: &Tensor,
        mask: Option<&Tensor>,
        types: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, t) = ids.dims2()?;
        // On a GPU, a lookup past the position table also breaks every later call of the process.
        if t == 0 || t > self.max_tokens {
            bail!(
                "this {} model reads 1 to {} tokens, got {t}",
                self.model_type,
                self.max_tokens
            );
        }
        let mut x = self.words.forward(ids)?;
        if let Some(table) = &self.types {
            x = match types.filter(|_| self.pad.is_none()) {
                Some(types) => (x + table.forward(types)?)?,
                None => x.broadcast_add(&table.embeddings().narrow(0, 0, 1)?)?,
            };
        }
        let positions = match self.pad {
            // `create_position_ids_from_input_ids`: tokens count up from pad + 1, and a padding
            // token, also one inside the text, keeps position `pad` and is not counted.
            Some(pad) => {
                let real = ids.ne(pad)?.to_dtype(DType::F32)?;
                let rows = ((real.cumsum(1)? * real)? + f64::from(pad))?;
                self.positions.forward(&rows.to_dtype(DType::U32)?)?
            }
            None => self.positions.embeddings().narrow(0, 0, t)?,
        };
        x = x.broadcast_add(&positions)?.apply(&self.norm)?;
        if let Some(project) = &self.project {
            x = x.apply(project)?;
        }
        // Built in F32: -1e9 is minus infinity in half precision, and 0 times that is NaN.
        let key_bias = mask
            .map(|m| {
                m.to_dtype(DType::F32)?
                    .affine(1e9, -1e9)?
                    .to_dtype(x.dtype())?
                    .reshape((b, 1, 1, t))
            })
            .transpose()?;
        for layer in &self.layers {
            x = layer.forward(&x, key_bias.as_ref())?;
        }
        Ok(x)
    }
}

/// A `*ForSequenceClassification` model: the encoder, and a two-layer head on the first token.
pub struct BertClassifier {
    pub encoder: Bert,
    dense: Linear,
    act: fn(&Tensor) -> candle_core::Result<Tensor>,
    out: Linear,
}

impl BertClassifier {
    /// Load the model that `cfg`, the parsed `config.json`, describes, with `labels` outputs.
    pub fn load(cfg: &Value, labels: usize, vb: VarBuilder) -> Result<Self> {
        let encoder = Bert::load(cfg, vb.clone())?;
        let (dense, act, out): (_, fn(&Tensor) -> _, _) = match encoder.model_type.as_str() {
            "bert" => ("bert.pooler.dense", Tensor::tanh, "classifier"),
            "distilbert" => ("pre_classifier", Tensor::relu, "classifier"),
            "electra" => ("classifier.dense", Tensor::gelu_erf, "classifier.out_proj"),
            _ => ("classifier.dense", Tensor::tanh, "classifier.out_proj"),
        };
        let d = encoder.hidden;
        Ok(Self {
            dense: candle_nn::linear(d, d, vb.pp(dense))?,
            act,
            out: candle_nn::linear(d, labels, vb.pp(out))?,
            encoder,
        })
    }

    /// Raw logits, (batch, labels). The arguments are those of [`Bert::forward`].
    pub fn forward(
        &self,
        ids: &Tensor,
        mask: Option<&Tensor>,
        types: Option<&Tensor>,
    ) -> Result<Tensor> {
        let h = self.encoder.forward(ids, mask, types)?;
        // CUDA multiplies contiguous rows only.
        let first = h.get_on_dim(1, 0)?.contiguous()?;
        Ok((self.act)(&first.apply(&self.dense)?)?.apply(&self.out)?)
    }
}
