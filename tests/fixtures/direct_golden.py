# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = [
#   "torch>=2.4",
#   # EuroBERT's remote code (modeling_eurobert.py) does not load with transformers 5.
#   "transformers>=4.56,<5",
#   "safetensors",
#   "peft>=0.14,<0.19",
# ]
# ///
"""Write tests/fixtures/direct_golden.json: reference logits for lemmata's direct classifier.

Each base encoder in models/ loads with transformers' AutoModel in fp32: the bare encoder, as
train.py loads it for a direct_classifier fine-tune. Each state is tokenized without special
tokens, cut into windows by the Interface 3 rules (room = max_len - 2), framed
[cls or bos] + window + [sep or eos], run one window at a time, and mean-pooled over the
window's tokens. One linear head per question reads the pooled state. The heads come from a
closed-form formula that tests/direct_classifier_test.rs reproduces, so the fixture holds only
inputs and expected logits (*.safetensors files are git-ignored). Window logits are pooled by
the Interface 3 rule, as for a single-label head.

The "eurobert+lora" case adds a PEFT LoRA adapter over EuroBERT with deterministic weights; the
Rust test writes the same adapter files from the key names and the formula recorded here.

Usage:
    uv run tests/fixtures/direct_golden.py models tests/fixtures/direct_golden.json
"""
import json
import math
import os
import sys
import tempfile
import types

import torch
import torch.nn.functional as F


class SwiGLU(torch.nn.Module):
    """xformers.ops.SwiGLU, which NeoBERT's model.py imports: w3(silu(x w1) * (x w2)), with w1
    and w2 packed in w12. xformers has no macOS wheels, and only this class is needed."""

    def __init__(self, in_features, hidden_features, out_features, bias=True):
        super().__init__()
        self.w12 = torch.nn.Linear(in_features, 2 * hidden_features, bias=bias)
        self.w3 = torch.nn.Linear(hidden_features, out_features, bias=bias)

    def forward(self, x):
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


xformers = types.ModuleType("xformers")
xformers.ops = types.ModuleType("xformers.ops")
xformers.ops.SwiGLU = SwiGLU
sys.modules.setdefault("xformers", xformers)
sys.modules.setdefault("xformers.ops", xformers.ops)

from peft import LoraConfig, get_peft_model, get_peft_model_state_dict  # noqa: E402
from safetensors import safe_open  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from transformers import AutoModel  # noqa: E402

models_dir, out_path = sys.argv[1], sys.argv[2]
MAX_LEN = 64
MAX_WINDOWS = 3
MODELS = [  # (fixture key, directory under models/, lemmata checkpoint slug)
    ("eurobert", "eurobert", "eurobert"),
    ("neobert", "neobert", "neobert"),
    ("modernbert-nli", "modernbert-nli", "modernbert-nli"),
    ("deberta-v3", "deberta-v3", "deberta-v3"),
]
LORA = {"base": "eurobert", "r": 4, "lora_alpha": 8, "target_modules": ["q_proj", "v_proj"]}

# Schema order (sorted ids, as Rust's BTreeMap writes it) is head order.
SCHEMA = {
    "intent": {
        "type": "choice",
        "instructions": "Which team should handle this ticket?",
        "criteria": {"billing": "payments, invoices, refunds", "technical": "bugs, outages, errors", "other": None},
    },
    "refund": {"type": "noul", "instructions": "The customer asks for money back.", "criteria": None},
    "urgency": {
        "type": "score",
        "instructions": "How urgent is this ticket?",
        "criteria": ["not urgent", "low", "high", "critical"],
    },
}

LONG = " ".join([
    "[T01 USER] The nightly export job failed again and the finance team cannot close the month.",
    "[T02 ASSISTANT] I will look at the scheduler logs first and then check the export script.",
    "[T03 TOOL:bash] cron.log shows the job started at 02:00 and exited with status 137 after nine minutes.",
    "[T04 ASSISTANT] Status 137 means the process was killed, most likely by the out-of-memory killer.",
    "[T05 TOOL:bash ERR] dmesg: Out of memory: Killed process 4411 (export.py) total-vm:16GB.",
    "[T06 ASSISTANT] The script loads every invoice of the month into memory before writing the file.",
    "[T07 USER] It worked last month. Nothing changed on our side as far as I know.",
    "[T08 ASSISTANT] Invoice volume doubled after the new region launched, so the old approach no longer fits.",
    "[T09 TOOL:edit] export.py now streams invoices in batches of five thousand rows.",
    "[T10 TOOL:bash] The export finished in four minutes using 900 MB of memory.",
    "[T11 USER] Great, but we were also charged twice for the extra compute last night.",
    "[T12 ASSISTANT] I opened a billing ticket asking for a refund of the duplicate charge.",
])
CASES = [  # (name, state, chunk strategy)
    ("short", "Hi, we were billed twice for invoice #4411. Please refund the duplicate charge immediately.", "sliding-window"),
    ("technical", "Production database crashed with OOM after the deploy; the API returns 500 errors.", "sliding-window"),
    ("long_sliding", LONG, "sliding-window"),
    ("long_head_tail", LONG, "head-tail"),
    ("empty", "", "sliding-window"),
]


def render_options(q):
    """lemmata's Question::render_options (train.py's render_options) for these questions."""
    crit = q.get("criteria")
    if q["type"] == "choice":
        return [f"{k}: {v}" if isinstance(v, str) else str(k) for k, v in crit.items()]
    if q["type"] == "score":
        return [f"level {i}: {v}" for i, v in enumerate(crit)]
    return ["false: no, the statement does not hold", "true: yes, the statement holds"]


QUESTIONS = [{"id": qid, "type": q["type"], "options": render_options(q)} for qid, q in SCHEMA.items()]


def head_weights(q, n_options, hidden):
    """The test heads: W[q][j][k] = 0.02 sin(0.37k + 1.3j + 0.7q + 0.1) and
    b[q][j] = 0.05 cos(0.9j + 0.4q), computed in float64 and stored as float32."""
    w = [[0.02 * math.sin(0.37 * k + 1.3 * j + 0.7 * q + 0.1) for k in range(hidden)] for j in range(n_options)]
    b = [0.05 * math.cos(0.9 * j + 0.4 * q) for j in range(n_options)]
    return torch.tensor(w, dtype=torch.float64).float(), torch.tensor(b, dtype=torch.float64).float()


def lora_value(n, i):
    """Element i (flat, row-major) of the n-th LoRA tensor in sorted key order."""
    return 0.05 * math.sin(0.37 * i + 0.11 * n + 0.2)


def state_windows(ids, room, strategy, max_windows):
    """Interface 3 slicing (native.rs state_windows_capped)."""
    n = len(ids)
    if n <= room or room == 0:
        return [ids[: min(n, room)]]
    if strategy == "truncate-prefix":
        return [ids[:room]]
    if strategy == "head-tail":
        head = room // 4
        return [ids[:head] + ids[n - (room - head):]]
    step = max(room * 2 // 3, 1)
    starts = [0]
    while starts[-1] + room < n:
        starts.append(starts[-1] + step)
    if max_windows > 0 and len(starts) > max_windows:
        last = n - room
        starts = [i * last // max(max_windows - 1, 1) for i in range(max_windows)]
    return [ids[s: min(s + room, n)] for s in starts]


def pool(windows):
    """Interface 3 pooling (chunking.rs pool_window_logits), in float64."""
    if len(windows) == 1:
        return windows[0]
    n, k = len(windows), len(windows[0])
    weights, normed = [], []
    for w, z in enumerate(windows):
        top, low = max(z), min(z)
        exps = [math.exp(v - top) for v in z]
        probs = [e / sum(exps) for e in exps]
        if k < 2:
            conf = 1.0
        else:
            ent = -sum(p * math.log(p) for p in probs if p > 1e-12)
            conf = min(max(1.0 - ent / max(math.log(k), 1e-9), 0.0), 1.0)
        weights.append(conf ** 2 * (1.0 + 0.5 * w / (n - 1)) + 1e-6)
        span = max(top - low, 1e-6)
        scale = 4.5 / span if span > 4.5 else 1.0
        normed.append([low + (v - low) * scale for v in z])
    best = max(range(n), key=lambda i: weights[i])  # the first argmax
    total = max(sum(weights), 1e-9)
    return [
        0.85 * normed[best][j] + 0.15 * sum(weights[w] * normed[w][j] for w in range(n)) / total
        for j in range(k)
    ]


def special_id(tok, tok_cfg, keys):
    for key in keys:
        value = tok_cfg.get(key)
        if isinstance(value, dict):
            value = value.get("content")
        if value:
            return tok.token_to_id(value)
    raise KeyError(f"tokenizer_config.json defines none of {keys}")


def run(model, path, hidden):
    tok = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    with open(os.path.join(path, "tokenizer_config.json")) as f:
        tok_cfg = json.load(f)
    first = special_id(tok, tok_cfg, ["cls_token", "bos_token"])
    last = special_id(tok, tok_cfg, ["sep_token", "eos_token"])
    heads = [head_weights(q, len(spec["options"]), hidden) for q, spec in enumerate(QUESTIONS)]
    results = []
    for name, state, strategy in CASES:
        ids = tok.encode(state, add_special_tokens=False).ids
        framed = [[first] + w + [last] for w in state_windows(ids, MAX_LEN - 2, strategy, MAX_WINDOWS)]
        per_window = []
        for seq in framed:
            x = torch.tensor([seq])
            with torch.no_grad():
                h = model(input_ids=x, attention_mask=torch.ones_like(x)).last_hidden_state[0].mean(0)
                per_window.append([(w @ h + b).double().tolist() for w, b in heads])
        logits = {
            spec["id"]: pool([window[q] for window in per_window]) for q, spec in enumerate(QUESTIONS)
        }
        results.append({
            "name": name,
            "ids": ids,
            "windows": len(framed),
            "tokens": sum(len(s) for s in framed),
            "logits": logits,
        })
        print(name, len(ids), "ids,", len(framed), "windows,", {k: [round(v, 4) for v in z] for k, z in logits.items()})
    return results


def load(path):
    model = AutoModel.from_pretrained(path, trust_remote_code=True, dtype=torch.float32).eval()
    remote = sys.modules.get(type(model).__module__)
    if hasattr(model, "freqs_cis") and remote is not None:
        # NeoBERT: transformers can build the model on the meta device, leaving the
        # non-persistent freqs_cis buffer uninitialized. Recompute it as NeoBERT.__init__ does.
        cfg = model.config
        model.freqs_cis = remote.precompute_freqs_cis(cfg.hidden_size // cfg.num_attention_heads, cfg.max_length)
    return model


golden = {
    "max_len": MAX_LEN,
    "max_windows": MAX_WINDOWS,
    "head_formula": "W[q][j][k] = 0.02 sin(0.37k + 1.3j + 0.7q + 0.1), b[q][j] = 0.05 cos(0.9j + 0.4q), f64 then f32",
    "schema": SCHEMA,
    "questions": QUESTIONS,
    "cases": [{"name": n, "state": s, "strategy": st} for n, s, st in CASES],
    "models": {},
}

for key, sub, slug in MODELS:
    path = os.path.join(models_dir, sub)
    model = load(path)
    hidden, model_type = model.config.hidden_size, model.config.model_type
    print(f"== {key} ({model_type}, hidden {hidden})")
    golden["models"][key] = {
        "dir": sub, "checkpoint": slug, "model_type": model_type, "hidden_size": hidden,
        "results": run(model, path, hidden),
    }
    if sub == LORA["base"]:
        config = LoraConfig(r=LORA["r"], lora_alpha=LORA["lora_alpha"], lora_dropout=0.0,
                            target_modules=LORA["target_modules"], bias="none")
        peft_model = get_peft_model(model, config).eval()
        keys = sorted(get_peft_model_state_dict(peft_model))
        params = dict(peft_model.named_parameters())
        for n, k in enumerate(keys):
            param = params[k.replace(".weight", ".default.weight")]
            values = [lora_value(n, i) for i in range(param.numel())]
            with torch.no_grad():
                param.copy_(torch.tensor(values, dtype=torch.float64).float().reshape(param.shape))
        with tempfile.TemporaryDirectory() as tmp:
            peft_model.save_pretrained(tmp)
            with safe_open(os.path.join(tmp, "adapter_model.safetensors"), "pt") as f:
                saved = {k: list(f.get_tensor(k).shape) for k in f.keys()}
            with open(os.path.join(tmp, "adapter_config.json")) as f:
                adapter_config = json.load(f)
        assert sorted(saved) == keys, (sorted(saved), keys)
        adapter_config["base_model_name_or_path"] = f"models/{sub}"
        print(f"== {key}+lora ({len(keys)} LoRA tensors, e.g. {keys[0]})")
        golden["models"][f"{key}+lora"] = {
            "dir": sub, "checkpoint": slug, "model_type": model_type, "hidden_size": hidden,
            "lora": {
                "adapter_config": adapter_config,
                "formula": "tensor n of the sorted keys, flat index i: 0.05 sin(0.37i + 0.11n + 0.2), f64 then f32",
                "tensors": [{"key": k, "shape": saved[k]} for k in keys],
            },
            "results": run(peft_model, path, hidden),
        }
    del model

with open(out_path, "w") as f:
    json.dump(golden, f)
    f.write("\n")
print("wrote", out_path)
