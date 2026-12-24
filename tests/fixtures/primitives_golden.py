# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = [
#   "torch>=2.13.0,<3",
#   "transformers>=5.27.1,<6",
#   "peft>=0.22.0,<1",
#   "safetensors>=0.8.0",
#   "huggingface-hub>=2.7.0",
# ]
# ///
"""Write tests/fixtures/{rank,span,extract}_parity.json: PyTorch logits of rank, span, and extract
questions, for tests/primitives_parity_test.rs.

For each type, train.py fine-tunes a tiny random ModernBERT with a byte-level tokenizer for a few
steps on the CPU, and exports it as for a user. Nothing is downloaded. A fixture holds:

- the questions file, and rows with labels as a user writes them;
- the heads and the labels that `lemmata finetune prepare` must make of them, written here by hand;
- the files of the base model and of the fine-tune, with the weights in hex;
- for each row and head, the logits with which train.py scored the exported weights on the `cal`
  split, and the byte offsets of the tokens.

Usage:
    uv run tests/fixtures/primitives_golden.py tests/fixtures
"""
import importlib.util
import json
import re
import sys
import tempfile
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("train", HERE.parents[1] / "src/finetune/templates/train.py")
train = importlib.util.module_from_spec(spec)
sys.modules["train"] = train
spec.loader.exec_module(train)

SPLITS = {"train": range(4, 20), "val": range(20, 24), "cal": range(4)}


def marked(text):
    """`text` without its marks, and the marks with their UTF-8 byte offsets. `[label:words]` marks
    `words`."""
    out, marks = "", []
    for part in re.split(r"(\[\w+:[^\]]+\])", text):
        mark = re.fullmatch(r"\[(\w+):([^\]]+)\]", part)
        start = len(out.encode())
        out += mark[2] if mark else part
        if mark:
            marks.append({"start": start, "end": len(out.encode()), "label": mark[1]})
    return out, marks


FILLER = [
    "Le café est fermé.", "The export failed again 😕", "Please check the naïve parser.",
    "Nous sommes à São Paulo ✅", "It worked last month.", "日本語のログを見てください",
]


def filler(i, n):
    return " ".join(FILLER[(i + k) % len(FILLER)] for k in range(n))


LONG = "Open a ticket. " + filler(0, 6)  # more than half a window, so the model reads only its start
TOOLS = [  # what a user writes, and the candidate that the model reads
    ({"id": "search", "text": "Search the web 🔎"}, {"id": "search", "text": "Search the web 🔎"}),
    (
        {"id": "mail", "name": "Courriel", "about": "Écrire à Zoé"},
        {"id": "mail", "text": '{"name":"Courriel","about":"Écrire à Zoé"}'},
    ),
    ("calculator", {"id": "calculator", "text": "calculator"}),
    ({"id": 7, "text": LONG}, {"id": "7", "text": LONG}),
]
RELEVANT = [  # a label, and the grades above 0 that it stands for
    ("mail", {"mail": 1.0}),
    (["mail", "search"], {"mail": 2.0, "search": 1.0}),
    ({"mail": 3, "search": 1}, {"mail": 3.0, "search": 1.0}),
]


# Each row is a pair: what a user writes, and what train.py reads.


def rank_row(i):
    tools = TOOLS[: 2 + i % 3]
    label, grades = RELEVANT[i % 3]
    row = {"id": f"r{i}", "state": f"User {i}: {filler(i, 1 + i % 4)}", "source_uri": "golden"}
    return (
        {**row, "metadata": {"tools": [raw for raw, _ in tools]}, "ground_truth": {"best_tool": label}},
        {
            **row,
            "metadata": {"tools": [read for _, read in tools]},
            "ground_truth": {"best_tool": {read["id"]: grades.get(read["id"], 0.0) for _, read in tools}},
        },
    )


def span_row(i):
    turns = [
        f"USER: écrivez à [person:Zoé Müller] 🙂 ({i})",
        f"TOOL: {filler(i, 1 + i % 3)}",
        "AGENT: [person:Ana] est à [place:São Paulo]" if i % 2 else "AGENT: rien à dire",
    ]
    text, marks, units = "", [], []
    for n, turn in enumerate(turns, 1):
        words, own = marked(turn)
        start = len(text.encode())
        marks += [{**m, "start": start + m["start"], "end": start + m["end"]} for m in own]
        text += words + "\n"
        units.append({"id": f"T{n:02}", "error": n == 2, "char_span": [start, len(text.encode()) - 1]})
    cause = [{"turn_id": "T02", "label": "cause"}] + ([{"turn_id": "T01", "label": "symptom"}] if i % 3 else [])
    spans = {u["id"]: u["char_span"] for u in units}
    row = {"id": f"s{i}", "state": text, "source_uri": "golden", "evidence_units": units}
    turn_marks = [
        {"turn_id": c["turn_id"], "start": spans[c["turn_id"]][0], "end": spans[c["turn_id"]][1], "label": c["label"]}
        for c in sorted(cause, key=lambda c: c["turn_id"])
    ]
    return (
        {**row, "ground_truth": {"names": marks, "root_cause": cause}},
        {**row, "ground_truth": {"names": marks, "root_cause": turn_marks}},
    )


def extract_row(i):
    amount, number = [("1,250.50", "1,250.50"), ("99", 99), (None, None)][i % 3]
    currency = [None, "EUR", "USD"][i % 3]
    duplicate = [True, False, None, None][i % 4]
    parts = [filler(i, i % 3), f"Facture [invoice_id:INV-{200 + i}] 🧾 für Müller"]
    if amount:
        parts.append(f"total [amount:{amount}] {currency or ''}")
    if duplicate:
        parts.append("déjà payée")
    text, marks = marked(". ".join(parts))
    row = {"id": f"e{i}", "state": text, "source_uri": "golden"}
    record = {"invoice_id": f"INV-{200 + i}", "amount": number, "currency": currency, "is_duplicate": duplicate}
    labels = {
        "invoice.amount": [m for m in marks if m["label"] == "amount"],
        "invoice.currency": currency,
        "invoice.currency.null": currency is None,
        "invoice.invoice_id": [m for m in marks if m["label"] == "invoice_id"],
        "invoice.is_duplicate": duplicate,
        "invoice.is_duplicate.null": duplicate is None,
        "team": "billing" if i % 2 else "support",
    }
    return (
        {**row, "ground_truth": {"invoice": record, "team": labels["team"]}},
        {**row, "ground_truth": {k: v for k, v in labels.items() if v is not None}},
    )


def noul(text):
    return {"type": "noul", "instructions": text}


def token_span(name):
    return {"type": "span", "instructions": f"The value of {name}", "unit": "token", "labels": [name]}


RANK = {
    "best_tool": {
        "type": "rank", "instructions": "Rank the tools for this request", "candidates_field": "tools", "top_k": 2,
    }
}
SPAN = {
    "names": {"type": "span", "instructions": "Names", "unit": "token", "labels": ["person", "place"]},
    "root_cause": {
        "type": "span", "instructions": "Locate the turn where the failure originated", "unit": "turn",
        "labels": ["cause", "symptom"],
    },
}
TEAM = {"type": "choice", "instructions": "Which team?", "criteria": {"billing": "money", "support": None}}
EXTRACT = {
    "invoice": {
        "type": "extract",
        "fields": {
            "amount": {"kind": "span", "value_type": "number"},
            "currency": {"kind": "enum", "options": ["USD", "EUR", "GBP"]},
            "invoice_id": {"kind": "span", "pattern": "^INV-[0-9]+$"},
            "is_duplicate": {"kind": "bool"},
        },
    },
    "team": TEAM,
}
EXTRACT_HEADS = {
    "invoice.amount": token_span("amount"),
    "invoice.currency": {
        "type": "choice", "instructions": "The value of currency", "criteria": {"USD": None, "EUR": None, "GBP": None},
    },
    "invoice.currency.null": noul("The text does not give currency"),
    "invoice.invoice_id": token_span("invoice_id"),
    "invoice.is_duplicate": noul("The value of is_duplicate"),
    "invoice.is_duplicate.null": noul("The text does not give is_duplicate"),
    "team": TEAM,
}
# (fixture, questions file, heads, rows, how a long text is cut)
CASES = [
    ("rank", RANK, RANK, rank_row, "sliding-window"),
    ("span", SPAN, SPAN, span_row, "head-tail"),  # leaves a gap in a long text
    ("extract", EXTRACT, EXTRACT_HEADS, extract_row, "sliding-window"),
]
MAX_LEN, MAX_WINDOWS = 48, 3


def write_base(base, texts):
    """A random one-layer ModernBERT, and a byte-level tokenizer that knows the bytes of `texts`: it
    cuts an emoji and an accented letter into several tokens."""
    special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    words = Tokenizer(models.BPE(unk_token="[UNK]"))
    words.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    words.decoder = decoders.ByteLevel()
    words.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=160, special_tokens=special, show_progress=False))
    PreTrainedTokenizerFast(
        tokenizer_object=words, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]",
        mask_token="[MASK]",
    ).save_pretrained(base)
    torch.manual_seed(0)
    config = ModernBertConfig(
        vocab_size=words.get_vocab_size(), hidden_size=16, intermediate_size=24, num_hidden_layers=1,
        num_attention_heads=2, max_position_embeddings=128, initializer_range=0.3, pad_token_id=0,
        bos_token_id=2, cls_token_id=2, eos_token_id=3, sep_token_id=3,
    )
    ModernBertModel(config).save_pretrained(base)
    # Two keys that every published ModernBERT config has, and that transformers 5 leaves out.
    path = base / "config.json"
    saved = json.loads(path.read_text()) | {"layer_norm_eps": 1e-5, "global_attn_every_n_layers": 3}
    path.write_text(json.dumps(saved, indent=2))


def model_files(directory, names):
    files = {}
    for name in names:
        data = (directory / name).read_bytes()
        files[name] = {"hex": data.hex()} if name.endswith(".safetensors") else {"text": data.decode()}
    return files


torch.set_num_threads(1)
for name, schema, heads, make_row, strategy in CASES:
    rows = {split: [make_row(i) for i in ids] for split, ids in SPLITS.items()}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        texts = [json.dumps(row, ensure_ascii=False) for pairs in rows.values() for row, _ in pairs]
        write_base(root / "base", texts)
        trained = {split: [row for _, row in pairs] for split, pairs in rows.items()}
        train.write_tiny_heads(root / "bundle", heads, trained, epochs=3, grad_accum=1)

        # The last scores are those of the best weights, which train.py exports, on the cal split.
        scored = []
        metrics = train.validation_metrics

        def capture(examples, parts):
            scored[:] = examples
            return metrics(examples, parts)

        train.validation_metrics = capture
        flags = ["--max-len", str(MAX_LEN), "--max-windows", str(MAX_WINDOWS), "--chunk-strategy", strategy]
        assert train.train_tiny(root / "base", root / "bundle", root, *flags) == 0
        train.validation_metrics = metrics

        tokenizer = PreTrainedTokenizerFast.from_pretrained(root / "base")
        expected = []
        for logits, ex in scored:
            row = trained["cal"][ex["row"] % len(trained["cal"])]
            answer = {"row": row["id"], "head": ex["qid"], "logits": [round(z, 7) for z in logits]}
            if ex["qtype"] == "span":
                enc = tokenizer(row["state"], add_special_tokens=False, return_offsets_mapping=True)
                answer["offsets"] = train.byte_offsets(row["state"], enc["offset_mapping"])
                answer["unread"] = len(enc["input_ids"]) - len({token for _, _, token in ex["places"]})
            expected.append(answer)
        # The real manifest also describes the machine.
        manifest = {
            "manifest_version": train.MANIFEST_VERSION, "run_id": f"ft_{name}", "status": "completed",
            "base_model": {"paradigm": "direct_classifier", "max_len": MAX_LEN},
            "chunking": {"strategy": strategy, "max_windows": MAX_WINDOWS},
        }
        fixture = {
            "schema": schema,
            "heads": heads,
            "strategy": strategy,
            "rows": [row for row, _ in rows["cal"]],
            "trained_rows": trained["cal"],
            "base": model_files(
                root / "base", ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"]
            ),
            "artifacts": model_files(
                root / "artifacts",
                [
                    "adapter_config.json", "adapter_model.safetensors", "direct_head.safetensors",
                    "lemmata_head_config.json",
                ],
            )
            | {"training_manifest.json": {"text": json.dumps(manifest)}},
            "expected": expected,
        }
    path = Path(sys.argv[1]) / f"{name}_parity.json"
    path.write_text(json.dumps(fixture, ensure_ascii=False) + "\n", encoding="utf-8")
    windows = [ex["n_windows"] for _, ex in scored]
    print(f"wrote {path}: {path.stat().st_size} bytes, {len(expected)} answers, sequences per answer {windows}")
