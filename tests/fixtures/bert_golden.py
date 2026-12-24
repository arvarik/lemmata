# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = [
#   "torch>=2.4",
#   "transformers>=5,<6",
#   "safetensors",
# ]
# ///
"""Write bert_golden.json and bert_tiny.safetensors: reference logits and mean-pooled hidden
states for lemmata's BERT family (src/model/bert.rs), from transformers in fp32 on the CPU.
tests/bert_parity_test.rs compares lemmata with them.

"tiny" holds one 2-layer classifier of each family with seeded random weights. The weights are
in bert_tiny.safetensors as <model>/<tensor name>, so these cases need no download. Embeddings
are small (std 0.02), so the layer norm epsilon shows, and the other weights are large (std 0.5),
so the two GELU variants differ.

"real" holds published checkpoints, read from <models>/<org>--<repo>. `lemmata download -c
hf:<org>/<repo>` puts them there. A checkpoint without a classification head has no logits.
google/electra-base-discriminator has its model.safetensors on refs/pr/6 only.

Usage:
    uv run tests/fixtures/bert_golden.py models/hf tests/fixtures
"""
import json
import os
import sys

import torch
from safetensors.torch import save_file
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BertConfig,
    DistilBertConfig,
    ElectraConfig,
    RobertaConfig,
    XLMRobertaConfig,
)

models_dir, out_dir = sys.argv[1], sys.argv[2]
LIMIT = 16  # tokens every tiny model reads

shape = dict(vocab_size=40, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32, num_labels=3)
# RoBERTa and XLM-R number positions from pad_token_id + 1, so 16 tokens need 18 rows.
roberta = dict(shape, max_position_embeddings=LIMIT + 2, type_vocab_size=1, layer_norm_eps=1e-5, pad_token_id=1)
TINY = {
    "bert": BertConfig(**shape, max_position_embeddings=LIMIT),
    "roberta": RobertaConfig(**roberta),
    "xlm-roberta": XLMRobertaConfig(**roberta),
    "electra": ElectraConfig(**shape, max_position_embeddings=LIMIT, embedding_size=16),
    # Narrow embeddings, as in ELECTRA small, and the tanh GELU in the layers. The head keeps the exact GELU.
    "electra-projected": ElectraConfig(**shape, max_position_embeddings=LIMIT, embedding_size=8, hidden_act="gelu_new"),
    "distilbert": DistilBertConfig(
        vocab_size=40, dim=16, n_layers=2, n_heads=2, hidden_dim=32, max_position_embeddings=LIMIT, num_labels=3
    ),
}

REAL = [  # (repo, revision)
    ("google-bert/bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594"),
    ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"),
    ("MoritzLaurer/xtremedistil-l6-h256-mnli-fever-anli-ling-binary", "7ea7a471b9ce304035457d285bcf78f6317a4343"),
    ("FacebookAI/roberta-base", "e2da8e2f811d1448a5b465c236feacd80ffbac7b"),
    ("cross-encoder/nli-MiniLM2-L6-H768", "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d"),
    ("MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli", "0a71e92a985b6e1ad1828cf67ce9c459639c1dca"),
    ("google/electra-base-discriminator", "64af00dc502aa4d31c72bb68492ca95f3c671be1"),
    ("cross-encoder/ms-marco-electra-base", "8b9301757513f8a695920c334c3a9f365ebeb357"),
    ("alexandrainst/scandi-nli-small", "5c7d1eec144f2342823d829693d19cf5230b32a9"),
    ("distilbert/distilbert-base-uncased", "12040accade4e8a0f71eabdb258fecc2e7e948be"),
    ("typeform/distilbert-base-uncased-mnli", "cfa538a0fddbbd978fefe8966c1aeff7ad409c90"),
]
TEXTS = [  # (case, text, second text)
    ("short", "Refund me.", None),
    ("pair", "I was charged twice for my subscription this month.", "The customer wants a refund."),
    ("multilingual", "Ich wurde zweimal belastet. 请退款。 Спасибо, José!", "Dies ist eine Rechnungsfrage."),
    # A padding token inside the text is a real token, but RoBERTa does not count its position.
    ("pad_in_text", "The template left <pad> and [PAD] in the reply.", None),
    ("limit", " ".join(["The parcel arrived late and the box was open."] * 80), "The delivery went wrong."),
]


def digits(tensor, n):
    return [[float(f"{v:.{n}g}") for v in row] for row in tensor.tolist()]


@torch.no_grad()
def run(model, ids, mask=None, types=None):
    """The model's logits (None for a bare encoder) and its mean hidden state over real tokens."""
    kwargs = {"input_ids": ids, "attention_mask": torch.ones_like(ids) if mask is None else mask}
    if types is not None:
        kwargs["token_type_ids"] = types
    out = model(**kwargs, output_hidden_states=True)
    m = kwargs["attention_mask"].unsqueeze(2)
    return out.get("logits"), (out.hidden_states[-1] * m).sum(1) / m.sum(1)


def tiny(name, cfg, gen):
    model = AutoModelForSequenceClassification.from_config(cfg).eval()
    with torch.no_grad():
        for key, p in model.named_parameters():
            norm = "LayerNorm" in key or "layer_norm" in key
            if norm:
                p.normal_(1.0 if key.endswith("weight") else 0.0, 0.2, generator=gen)
            else:
                p.normal_(0.0, 0.02 if ".embeddings." in key else 0.5, generator=gen)
    lengths = [5, 11, LIMIT]
    ids = torch.randint(3, cfg.vocab_size, (len(lengths), LIMIT), generator=gen)
    mask = torch.tensor([[int(i < n) for i in range(LIMIT)] for n in lengths])
    ids[mask == 0] = cfg.pad_token_id
    ids[1, 4] = cfg.pad_token_id  # inside the text
    types = torch.tensor([[int(n // 2 <= i < n) for i in range(LIMIT)] for n in lengths])
    paired = cfg.model_type in ("bert", "electra")
    logits, mean = run(model, ids, mask, types if paired else None)
    # The limit is the model's own: PyTorch cannot read one token more.
    try:
        run(model, torch.full((1, LIMIT + 1), 5))
        raise SystemExit(f"{name}: transformers read {LIMIT + 1} tokens")
    except (IndexError, RuntimeError):
        pass
    weights = {f"{name}/{k}": v.contiguous().clone() for k, v in model.state_dict().items()}
    return weights, {
        "config": json.loads(cfg.to_json_string()),
        "ids": ids.tolist(),
        "mask": mask.tolist(),
        "types": types.tolist(),
        "logits": digits(logits, 9),
        "mean": digits(mean, 9),
    }


def real(repo, revision):
    path = os.path.join(models_dir, repo.replace("/", "--"))
    cfg = AutoConfig.from_pretrained(path)
    classifier = cfg.architectures[0].endswith("ForSequenceClassification")
    auto = AutoModelForSequenceClassification if classifier else AutoModel
    model, info = auto.from_pretrained(path, dtype=torch.float32, output_loading_info=True)
    model.eval()
    # A missing weight is random. Only a bare encoder's pooler may be, because nothing here reads it.
    missing = [k for k in info["missing_keys"] if classifier or not k.startswith("pooler.")]
    assert not missing, f"{repo}: {missing}"
    tok = AutoTokenizer.from_pretrained(path)
    cases = []
    for case, text, second in TEXTS:
        enc = tok(text, second, truncation="only_first" if second else True, max_length=512, return_token_type_ids=True)
        ids, types = enc["input_ids"], enc["token_type_ids"]
        assert case != "limit" or len(ids) == 512, f"{repo}: {len(ids)} tokens"
        paired = cfg.model_type in ("bert", "electra")
        logits, mean = run(model, torch.tensor([ids]), types=torch.tensor([types]) if paired else None)
        cases.append({
            "name": case,
            # The limit case is cut to fit, so the test does not tokenize it again.
            "text": None if case == "limit" else [text] + ([second] if second else []),
            "ids": ids,
            "types": types,
            "logits": digits(logits, 9)[0] if classifier else None,
            "mean": digits(mean[:, :32], 7)[0],
        })
        print(repo, case, len(ids), [round(v, 4) for v in cases[-1]["logits"] or []])
    return {"repo": repo, "revision": revision, "cases": cases}


gen = torch.Generator().manual_seed(0)
weights, golden = {}, {"tiny": {}, "real": []}
for name, cfg in TINY.items():
    w, golden["tiny"][name] = tiny(name, cfg, gen)
    weights |= w
golden["real"] = [real(*r) for r in REAL]
save_file(weights, os.path.join(out_dir, "bert_tiny.safetensors"))
with open(os.path.join(out_dir, "bert_golden.json"), "w") as f:
    json.dump(golden, f, ensure_ascii=False)
