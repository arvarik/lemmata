#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.15"  # torch 2.13 crashes on 3.15 while it loads weights
# dependencies = [
#   "torch>=2.13.0,<3",
#   "transformers>=5.27.1,<6",
#   "peft>=0.22.0,<1",
#   "safetensors>=0.8.0",
#   "accelerate>=1.16.0",
#   "huggingface-hub>=2.7.0",
#   "sentencepiece>=0.2.3",
#   "protobuf>=6.31.1",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cuda"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
#
# [tool.uv.sources]
# torch = [
#   { index = "pytorch-cuda", marker = "sys_platform == 'linux'" },
#   { index = "pytorch-cpu", marker = "sys_platform != 'linux'" },
# ]
# ///
"""Self-bootstrapping external-GPU fine-tuning script for Lemmata System 1 models.

Supports Laya joint single-pass decision heads (ModernBERT-large / mmBERT-base),
pairwise NLI cross-encoders (ModernBERT-zeroshot, ModernBERT-NLI, DeBERTa-v3),
and masked-LM verbalizer encoders (EuroBERT, NeoBERT) with 100% sequence and
tensor parity with `lemmata`'s Rust/Candle inference engine.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

# transformers fetches precompiled kernels from the Hub and runs them, and lemmata runs no code
# from the Hub (an hf: base whose config asks for some is refused: `refuse_hub_code`).
# USE_HUB_KERNELS=YES turns the default ones back on.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
from typing import Any

MANIFEST_VERSION = "lemmata-ft-2026.1"
FILTER_MAGIC = b"LMFT1\x00\x00\x00"
MAX_OPTION_TOKENS = 48
MAX_LABEL_TOKENS = 8
MIN_TEMPERATURE = 0.5
MAX_TEMPERATURE = 5.0
MIN_BUCKET_SAMPLES = 30
EXIT_SPOT_INTERRUPTED = 75
# A multi-label option is selected from this probability on (`multi_label_threshold`'s default in
# src/engine/classifier.rs).
MULTI_LABEL_THRESHOLD = 0.40

QTYPE_INDEX = {"choice": 0, "score": 1, "noul": 2}

# LoRA targets for a direct_classifier bundle that names none: the encoder layers that
# `peft_defaults_for` (src/finetune/mod.rs) targets for the same model types.
DIRECT_LORA_TARGETS = {
    "modernbert": ["attn.Wqkv", "attn.Wo", "mlp.Wi", "mlp.Wo"],
    "deberta-v2": [
        "query_proj", "key_proj", "value_proj", "pos_key_proj", "pos_query_proj", "dense"
    ],
    "eurobert": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "neobert": ["qkv", "wo", "w12", "w3"],
}


# ---------------------------------------------------------------------------
# Pure-stdlib helpers (usable offline via `--help` and `--dry-validate`)
# ---------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def safetensors_header_sha256(path: Path) -> str:
    target = path / "model.safetensors" if path.is_dir() else path
    size = target.stat().st_size
    if size < 8:
        raise ValueError(f"Safetensors file too small: {target}")
    with target.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        if 8 + header_len > size:
            raise ValueError(f"Corrupt safetensors header length in {target}")
        header = f.read(header_len)
    json.loads(header.decode("utf-8"))
    h = hashlib.sha256()
    h.update(struct.pack("<Q", size))
    h.update(header)
    return h.hexdigest()


def extract_state_text(row: dict[str, Any]) -> str:
    if "state" in row:
        st = row["state"]
        if isinstance(st, str):
            return st
        if isinstance(st, dict) and len(st) == 1 and isinstance(st.get("text"), str):
            return st["text"]
        return json.dumps(st, separators=(",", ":"), ensure_ascii=False)
    if isinstance(row.get("text"), str):
        return row["text"]
    return ""


def normalize_state_text(text: str) -> str:
    return " ".join(text.replace("\ufeff", "").replace("\x00", "").lower().split())


def sha256_u64_le(text: str) -> int:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return struct.unpack("<Q", digest[:8])[0]


def leakage_texts(row: dict[str, Any]) -> set[str]:
    """The texts by which a leakage check knows a row, as `leakage_texts` in lemmata's
    `src/engine/dataset.rs`: the row's own, and with sorted keys, as lemmata 0.1.5 split files."""
    texts = {extract_state_text(row)}
    if "state" in row:
        ordered = json.loads(json.dumps(row["state"], sort_keys=True))
        texts.add(extract_state_text({"state": ordered}))
    return texts


def compute_split_merkle_and_hashes(
    path: Path,
) -> tuple[int, str, str, set[int], set[int], list[dict[str, Any]]]:
    file_sha = sha256_file(path)
    rows: list[dict[str, Any]] = []
    exact_u64: set[int] = set()
    norm_u64: set[int] = set()
    row_state_digests: list[str] = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            for text in leakage_texts(obj):
                exact_u64.add(sha256_u64_le(text))
                if norm_text := normalize_state_text(text):
                    norm_u64.add(sha256_u64_le(norm_text))
            row_state_digests.append(sha256_bytes(extract_state_text(obj).encode("utf-8")))
            rows.append(obj)

    row_state_digests.sort()
    merkle = sha256_bytes("\n".join(row_state_digests).encode("utf-8"))
    return len(rows), file_sha, merkle, exact_u64, norm_u64, rows


def write_trained_inputs_filter(
    out_path: Path, exact_hashes: set[int], norm_hashes: set[int]
) -> tuple[int, int]:
    exact_sorted = sorted(exact_hashes)
    norm_sorted = sorted(norm_hashes)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".bin.tmp")
    with tmp.open("wb") as f:
        f.write(FILTER_MAGIC)
        f.write(struct.pack("<QQ", len(exact_sorted), len(norm_sorted)))
        for val in exact_sorted:
            f.write(struct.pack("<Q", val))
        for val in norm_sorted:
            f.write(struct.pack("<Q", val))
    os.replace(tmp, out_path)
    return len(exact_sorted), len(norm_sorted)


# ---------------------------------------------------------------------------
# Schema & Prompt Formatting (100% Parity with `src/model/schema.rs` & `native.rs`)
# ---------------------------------------------------------------------------


def noul_descriptions(q: dict[str, Any]) -> tuple[str, str] | None:
    crit = q.get("criteria")
    f_desc, t_desc = "", ""
    if isinstance(crit, dict):
        f_desc = str(crit.get("false") or "").strip()
        t_desc = str(crit.get("true") or "").strip()
    elif isinstance(crit, list):
        for item in crit:
            if isinstance(item, str) and ":" in item:
                k, d = item.split(":", 1)
                kl = k.strip().lower()
                if kl == "false":
                    f_desc = d.strip()
                elif kl == "true":
                    t_desc = d.strip()
    if f_desc or t_desc:
        return f_desc, t_desc
    return None


def render_options(q: dict[str, Any]) -> list[str]:
    qtype = q["type"].lower()
    crit = q.get("criteria")
    if qtype == "choice":
        if isinstance(crit, dict):
            return [
                f"{k}: {v}" if isinstance(v, str) else str(k) for k, v in crit.items()
            ]
        if isinstance(crit, list):
            return [s for s in crit if isinstance(s, str)]
        return []
    if qtype == "score":
        if isinstance(crit, list):
            return [
                f"level {i}: {v if isinstance(v, str) else ''}"
                for i, v in enumerate(crit)
            ]
        return ["level 0", "level 1", "level 2"]
    if qtype == "noul":
        pair = noul_descriptions(q) or ("", "")
        f_str = pair[0] if pair[0] else "no, the statement does not hold"
        t_str = pair[1] if pair[1] else "yes, the statement holds"
        return [f"false: {f_str}", f"true: {t_str}"]
    raise ValueError(f"Unsupported question type: {qtype}")


def choice_keys(q: dict[str, Any], options: list[str]) -> list[str]:
    crit = q.get("criteria")
    if isinstance(crit, dict):
        return [str(k) for k in crit.keys()]
    if isinstance(crit, list):
        return [str(s).split(":", 1)[0].strip() for s in crit if isinstance(s, str)]
    return [o.split(":", 1)[0].strip() for o in options]


def split_option_label_and_desc(q: dict[str, Any], option: str) -> tuple[str, str]:
    if ":" in option:
        lbl, desc = option.split(":", 1)
        if desc.strip():
            return lbl.strip(), desc.strip()
    label = option.strip()
    crit = q.get("criteria")
    if isinstance(crit, dict):
        if isinstance(crit.get(label), str):
            return label, crit[label]
        for k, v in crit.items():
            if str(k).lower() == label.lower() and isinstance(v, str):
                return label, v
    ins = str(q.get("instructions") or "").strip()
    return label, (ins if ins else label)


def render_nli_hypothesis(
    q: dict[str, Any], option: str, custom_template: str | None = None
) -> str:
    tpl = (
        custom_template
        or q.get("hypothesis_template")
        or "This text is about {label} ({description})."
    )
    label, desc = split_option_label_and_desc(q, option)
    return tpl.replace("{label}", label).replace("{description}", desc).replace("{}", label)


def level_description(q: dict[str, Any], option: str) -> str | None:
    if q["type"].lower() != "score" or ":" not in option:
        return None
    desc = option.split(":", 1)[1].strip()
    if ":" in desc:
        n_part, rest = desc.split(":", 1)
        if n_part.strip().isdigit():
            desc = rest.strip()
    desc = desc.rstrip(".")
    return desc if desc else None


def build_nli_hypothesis(
    q: dict[str, Any], option: str, template: str | None = None
) -> str:
    if template is not None or q.get("hypothesis_template") is not None:
        return render_nli_hypothesis(q, option, template)
    lvl = level_description(q, option)
    if lvl is not None:
        return f"This text is about {lvl}."
    raw = render_nli_hypothesis(q, option, "{label}")
    label = raw.replace("_", " ")
    desc = render_nli_hypothesis(q, option, "{description}")
    if desc == raw or desc == str(q.get("instructions") or "").strip():
        return f"This text is about {label}."
    return f"This text is about {label} ({desc})."


def mlm_prompt(q: dict[str, Any]) -> tuple[str, str]:
    """The text between the state and an MLM's [MASK] tokens, and the text after them. A question's
    own `hypothesis_template` wins, as in `MlmModel::score` and `split_mlm_template` in native.rs."""
    ins = str(q.get("instructions") or "").strip()
    template = str(q.get("hypothesis_template") or "")
    if template.strip():
        text = template.replace("{description}", ins)
        for slot in ("{label}", "[MASK]", "<mask>", "{}"):
            if slot in text:
                before, after = text.split(slot, 1)
                return f"\n{before.rstrip()}", after or "."
        return f"\n{text.rstrip()}", "."
    if q["type"].lower() == "noul" and not ins.endswith("?"):
        return f"\nStatement: {ins}\nIs the statement true? Answer:", "."
    return f"\nQuestion: {ins}\nAnswer:", "."


def resolve_ground_truth(
    row: dict[str, Any], qid: str, num_questions: int
) -> Any | None:
    gt = row.get("ground_truth")
    if isinstance(gt, dict):
        if qid in gt:
            return gt[qid]
        if num_questions == 1 and "default" in gt:
            return gt["default"]
        for k, v in gt.items():
            if k.lower() == qid.lower():
                return v
    if num_questions == 1 and "label" in row:
        return row["label"]
    return None


def parse_target_for_question(
    raw_target: Any,
    q: dict[str, Any],
    options: list[str],
    multi_label: bool = False,
) -> tuple[str, Any] | None:
    if raw_target is None:
        return None
    qtype = q["type"].lower()
    if qtype == "choice":
        keys = choice_keys(q, options)
        key_Lookup = {k.lower(): i for i, k in enumerate(keys)}
        opt_lookup = {o.lower(): i for i, o in enumerate(options)}
        if multi_label:
            items = (
                raw_target
                if isinstance(raw_target, list)
                else [s.strip() for s in str(raw_target).split(",") if s.strip()]
            )
            vec = [0.0] * len(keys)
            matched = False
            for item in items:
                s = str(item).strip().lower()
                idx = key_Lookup.get(s, opt_lookup.get(s))
                if idx is not None:
                    vec[idx] = 1.0
                    matched = True
            return ("multi_label", vec) if matched or items == [] else None
        s = str(raw_target).strip().lower()
        idx = key_Lookup.get(s, opt_lookup.get(s))
        return ("index", idx) if idx is not None else None

    if qtype == "score":
        try:
            val = int(round(float(raw_target)))
        except (TypeError, ValueError):
            return None
        clamped = max(0, min(val, len(options) - 1))
        return ("score", clamped)

    if qtype == "noul":
        if isinstance(raw_target, bool):
            b = raw_target
        elif isinstance(raw_target, (int, float)):
            b = raw_target != 0
        else:
            s = str(raw_target).strip().lower()
            if s in ("true", "1", "yes"):
                b = True
            elif s in ("false", "0", "no"):
                b = False
            else:
                return None
        return ("index", 1 if b else 0)
    return None


# ---------------------------------------------------------------------------
# Teacher rows (Interface 1): `metadata.label_source`, `teacher_confidence`, `teacher_probs`
# ---------------------------------------------------------------------------


def row_metadata(row: dict[str, Any]) -> dict[str, Any]:
    meta = row.get("metadata")
    return meta if isinstance(meta, dict) else {}


def is_teacher_row(row: dict[str, Any]) -> bool:
    """`metadata.label_source` is `teacher:<provider>:<model>`; absent or "gold" is a human label."""
    return str(row_metadata(row).get("label_source") or "").split(":", 1)[0] == "teacher"


def sample_weight(row: dict[str, Any], qid: str, teacher_weight: float) -> float:
    """A row's loss weight on question `qid`: 1.0 for gold, teacher_weight x teacher_confidence[qid]
    for a teacher row (a missing confidence counts as 1.0)."""
    if not is_teacher_row(row):
        return 1.0
    conf = row_metadata(row).get("teacher_confidence")
    return teacher_weight * float(conf.get(qid, 1.0) if isinstance(conf, dict) else 1.0)


def teacher_probs_vector(
    row: dict[str, Any], qid: str, q: dict[str, Any], options: list[str]
) -> list[float] | None:
    """`metadata.teacher_probs[qid]` in the order of `options`, or None when the row has none. Keys
    name options as ground truth does: a choice's key or text, a score level, a noul's true/false."""
    probs = row_metadata(row).get("teacher_probs")
    dist = probs.get(qid) if isinstance(probs, dict) else None
    if not isinstance(dist, dict) or not dist:
        return None
    vec = [0.0] * len(options)
    for name, p in dist.items():
        parsed = parse_target_for_question(name, q, options)
        if parsed is None:
            raise ValueError(f"teacher_probs.{qid}: '{name}' is not an option of '{qid}'")
        vec[parsed[1]] = float(p)
    return vec


def distill_loss(task: Any, logits: Any, ex: dict[str, Any], alpha: float, temp: float) -> Any:
    """Interface 3: w * [alpha * L_task + (1 - alpha) * T^2 * KL(p_teacher^T || p_student^T)] for an
    example with teacher probabilities, w * L_task without. A multi-label example uses BCE against
    the teacher's per-option probabilities in place of the KL term, without a temperature."""
    probs = ex.get("teacher_probs")
    if probs is not None and alpha < 1.0:
        import torch
        import torch.nn.functional as F

        z = logits.float()
        p = torch.tensor(probs, dtype=torch.float32, device=z.device)
        if ex["target_kind"] == "multi_label":
            soft = F.binary_cross_entropy_with_logits(z, p)
        else:
            # softmax(log p / T) in log space: p ** (1/T) underflows to 0/0 at small T.
            log_p_t = F.log_softmax(p.clamp_min(1e-12).log() / temp, dim=-1)
            soft = temp * temp * F.kl_div(
                F.log_softmax(z / temp, dim=-1), log_p_t, reduction="sum", log_target=True
            )
        task = alpha * task + (1.0 - alpha) * soft
    return task * ex["weight"]


def get_temperature_bucket(qtype: str, k: int) -> str:
    qt = qtype.lower()
    if k <= 2:
        return f"{qt}:2"
    if k <= 5:
        return f"{qt}:3-5"
    if k <= 10:
        return f"{qt}:6-10"
    return f"{qt}:11+"


# ---------------------------------------------------------------------------
# Long-Input Chunking (100% Parity with `state_windows_capped` in `native.rs` and
# `pool_window_logits` in `chunking.rs`; `--self-test-chunking` checks both)
# ---------------------------------------------------------------------------

CHUNK_STRATEGIES = ("truncate-prefix", "head-tail", "sliding-window")


def state_windows(ids: list[int], room: int, strategy: str, max_windows: int = 0) -> list[list[int]]:
    """Cut state tokens into the windows native inference reads, each at most `room` tokens."""
    n = len(ids)
    if n <= room or room == 0:
        return [ids[: min(n, room)]]
    if strategy == "truncate-prefix":
        return [ids[:room]]
    if strategy == "head-tail":
        head = room // 4
        return [ids[:head] + ids[n - (room - head) :]]
    step = max(room * 2 // 3, 1)
    starts = [0]
    while starts[-1] + room < n:
        starts.append(starts[-1] + step)
    if max_windows > 0 and len(starts) > max_windows:
        last = n - room
        starts = [i * last // max(max_windows - 1, 1) for i in range(max_windows)]
    return [ids[s : min(s + room, n)] for s in starts]


def window_pool_coefficients(
    window_logits: list[list[float]],
) -> tuple[list[float], int, list[float]]:
    """Per-window weights, the best window, and per-window logit scales of the pooling."""
    n = len(window_logits)
    weights: list[float] = []
    scales: list[float] = []
    for w_idx, z in enumerate(window_logits):
        top = max(z)
        exps = [math.exp(v - top) for v in z]
        total = sum(exps)
        probs = [e / total for e in exps]
        conf = 1.0
        if len(z) >= 2:
            ent = -sum(p * math.log(p) for p in probs if p > 1e-12)
            conf = min(max(1.0 - ent / math.log(len(z)), 0.0), 1.0)
        weights.append(conf**2 * (1.0 + 0.5 * (w_idx / (n - 1))) + 1e-6)
        span = max(top - min(z), 1e-6)
        scales.append(4.5 / span if span > 4.5 else 1.0)
    return weights, weights.index(max(weights)), scales


def pool_window_logits(window_logits: list[list[float]]) -> list[float]:
    """One question's option logits pooled over its windows (float64 reference)."""
    if len(window_logits) <= 1:
        return list(window_logits[0]) if window_logits else []
    weights, best, scales = window_pool_coefficients(window_logits)
    norm = [[min(z) + (v - min(z)) * s for v in z] for z, s in zip(window_logits, scales)]
    total = max(sum(weights), 1e-9)
    return [
        0.85 * norm[best][i] + 0.15 * sum(zn[i] * w for zn, w in zip(norm, weights)) / total
        for i in range(len(norm[0]))
    ]


def pool_window_logits_torch(z: Any) -> Any:
    """`pool_window_logits` on a [windows, options] tensor. The weights, the best window, and
    the scales are constants of the forward values, so gradients flow through the logits."""
    if z.size(0) == 1:
        return z[0]
    import torch

    weights, best, scales = window_pool_coefficients(z.detach().cpu().tolist())
    w = torch.tensor(weights, dtype=z.dtype, device=z.device).unsqueeze(1)
    s = torch.tensor(scales, dtype=z.dtype, device=z.device).unsqueeze(1)
    lo = z.min(dim=1, keepdim=True).values
    zn = lo + (z - lo) * s
    return 0.85 * zn[best] + 0.15 * (zn * w).sum(0) / max(sum(weights), 1e-9)


def self_test_chunking(fixture_arg: str) -> int:
    """Check the windows and the pooling against the native parity fixture."""
    fixture = (
        Path(fixture_arg)
        if fixture_arg
        else Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "chunking_parity.json"
    )
    if not fixture.is_file():
        print(f"Parity fixture not found: {fixture} (pass its path)", file=sys.stderr)
        return 2
    data = json.loads(fixture.read_text(encoding="utf-8"))
    for case in data["windows"]:
        got = state_windows(
            list(range(case["n"])), case["room"], case["strategy"], case["max_windows"]
        )
        if got != case["expected"]:
            print(f"Window mismatch: {json.dumps(case)} got {got}", file=sys.stderr)
            return 1
    impls: dict[str, Any] = {"python": pool_window_logits}
    try:
        import torch

        impls["torch"] = lambda c: pool_window_logits_torch(
            torch.tensor(c, dtype=torch.float64)
        ).tolist()
    except ImportError:
        pass
    for case in data["pooling"]:
        for name, fn in impls.items():
            got = fn(case["window_logits"])
            if len(got) != len(case["expected"]) or not all(
                math.isclose(g, e, rel_tol=1e-9, abs_tol=1e-12)
                for g, e in zip(got, case["expected"])
            ):
                print(f"Pooling mismatch ({name}): {json.dumps(case)} got {got}", file=sys.stderr)
                return 1
    print(
        f"Chunking parity OK: {len(data['windows'])} window cases and {len(data['pooling'])} "
        f"pooling cases ({' + '.join(impls)}) match {fixture}"
    )
    return 0


def self_test_distill() -> int:
    """Check the teacher-row weights and option alignment, and the distillation loss with torch."""
    q = {"type": "choice", "instructions": "Team?", "criteria": {"billing": "money", "technical": "bugs"}}
    noul = {"type": "noul", "instructions": "Asks for a refund"}
    score = {"type": "score", "instructions": "Urgency", "criteria": ["low", "mid", "high"]}
    teacher = {
        "state": "s",
        "metadata": {
            "label_source": "teacher:openai:gpt-5",
            "teacher_confidence": {"dept": 0.5},
            "teacher_probs": {"dept": {"technical": 0.2, "Billing": 0.8}, "refund": {"yes": 0.9, "no": 0.1}},
        },
    }
    hard = {"state": "s", "metadata": {"label_source": "teacher:cmd:0123456789ab", "teacher_round": 2}}
    gold = {"state": "s", "metadata": {"label_source": "gold", "teacher_probs": {"urgency": {"2": 1.0}}}}
    assert sample_weight({"state": "s"}, "dept", 0.7) == 1.0
    assert sample_weight(gold, "dept", 0.7) == 1.0
    assert math.isclose(sample_weight(teacher, "dept", 0.7), 0.35)
    assert sample_weight(teacher, "refund", 0.7) == 0.7  # no confidence for this question
    assert sample_weight(hard, "dept", 0.7) == 0.7
    assert teacher_probs_vector(teacher, "dept", q, render_options(q)) == [0.8, 0.2]
    assert teacher_probs_vector(teacher, "refund", noul, render_options(noul)) == [0.1, 0.9]
    assert teacher_probs_vector(gold, "urgency", score, render_options(score)) == [0.0, 0.0, 1.0]
    assert teacher_probs_vector(hard, "dept", q, render_options(q)) is None
    assert [is_teacher_row(r) for r in (teacher, hard, gold, {"state": "s"})] == [True, True, False, False]
    # train.py flags override the bundle's hyperparameters, which override the defaults.
    parse = build_arg_parser().parse_args
    bundle = {"hyperparameters": {"distill_alpha": 0.3, "teacher_weight": 0.6}}
    distill = resolve_settings(bundle, {}, parse([]))["distill"]
    assert distill == {"alpha": 0.3, "temp": 2.0, "teacher_weight": 0.6}, distill
    assert resolve_settings(bundle, {}, parse(["--distill-alpha", "0"]))["distill"]["alpha"] == 0.0
    for bad in (["--distill-alpha", "1.5"], ["--distill-temp", "0"], ["--teacher-weight=-0.1"]):
        try:
            resolve_settings(bundle, {}, parse(bad))
        except ValueError:
            continue
        raise AssertionError(f"{bad} was accepted")
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        print("Distillation self-test OK: weights and option order (loss checks skipped: no torch)")
        return 0

    z = torch.tensor([0.3, -1.2], requires_grad=True)
    task = F.cross_entropy(z, torch.tensor(0))
    soft = {"target_kind": "index", "weight": 1.0, "teacher_probs": [0.8, 0.2]}
    # alpha = 1 is the task loss exactly.
    assert torch.equal(distill_loss(task, z, soft, 1.0, 2.0), task)
    # alpha = 0, T = 1, teacher one-hot on the target: the task cross-entropy.
    one_hot = {**soft, "teacher_probs": [1.0, 0.0]}
    assert math.isclose(distill_loss(task * 0, z, one_hot, 0.0, 1.0).item(), task.item(), rel_tol=1e-6)
    # A teacher row at teacher_weight 0.7 with confidence 0.5 weighs 0.35.
    full = distill_loss(task, z, soft, 0.5, 2.0)
    scaled = distill_loss(task, z, {**soft, "weight": sample_weight(teacher, "dept", 0.7)}, 0.5, 2.0)
    assert math.isclose(scaled.item(), 0.35 * full.item(), rel_tol=1e-6)
    # The soft term is T^2 KL(p_teacher^T || p_student^T); multi-label: BCE against the teacher.
    p_t = torch.tensor([0.8, 0.2]) ** 0.5
    kl = (p_t / p_t.sum() * ((p_t / p_t.sum()).log() - F.log_softmax(z / 2.0, dim=-1))).sum()
    assert math.isclose(full.item(), 0.5 * task.item() + 0.5 * 4.0 * kl.item(), rel_tol=1e-6)
    # A small temperature sharpens the teacher toward its top option, where p ** (1/T) is 0 for all.
    sharp = distill_loss(task * 0, z, {**soft, "teacher_probs": [0.6, 0.4]}, 0.0, 0.001)
    assert torch.isfinite(sharp), sharp
    multi = {"target_kind": "multi_label", "weight": 1.0, "teacher_probs": [0.9, 0.3]}
    bce = F.binary_cross_entropy_with_logits(z, torch.tensor([0.9, 0.3]))
    assert math.isclose(distill_loss(task * 0, z, multi, 0.0, 2.0).item(), bce.item(), rel_tol=1e-6)
    full.backward()
    assert z.grad is not None and bool(torch.isfinite(z.grad).all())
    print("Distillation self-test OK: weights, option order, and loss (torch)")
    return 0


# ---------------------------------------------------------------------------
# AWS EC2 Spot Interruption Monitor (Stdlib IMDSv2 + SIGTERM/SIGINT)
# ---------------------------------------------------------------------------


class InterruptionMonitor:
    def __init__(self) -> None:
        self.stop_event = threading.Event()
        self.reason: str | None = None
        self._install_signals()
        self._thread = threading.Thread(target=self._poll_imdsv2, daemon=True)
        self._thread.start()

    def _install_signals(self) -> None:
        def _handler(signum: int, _frame: Any) -> None:
            if signum == getattr(signal, "SIGHUP", None):
                # The terminal hung up (a dropped SSH session): printing to it would now fail,
                # so output goes nowhere, and training stops at a checkpoint as on Spot.
                devnull = os.open(os.devnull, os.O_WRONLY)
                os.dup2(devnull, 1)
                os.dup2(devnull, 2)
            sig_name = signal.Signals(signum).name
            self.reason = f"signal:{sig_name}"
            self.stop_event.set()

        signal.signal(signal.SIGTERM, _handler)
        signal.signal(signal.SIGINT, _handler)
        # Under nohup, hangups stay ignored.
        if hasattr(signal, "SIGHUP") and signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:
            signal.signal(signal.SIGHUP, _handler)

    def _fetch_imdsv2_token(self) -> str | None:
        req = urllib.request.Request(
            "http://169.254.169.254/latest/api/token",
            method="PUT",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "21600"},
        )
        try:
            with urllib.request.urlopen(req, timeout=0.8) as resp:
                if resp.status == 200:
                    return resp.read().decode("utf-8").strip()
        except Exception:
            return None
        return None

    def _poll_imdsv2(self) -> None:
        token = self._fetch_imdsv2_token()
        if not token:
            return  # Not running on AWS EC2; exit background monitor silently.
        refreshed_at = time.monotonic()
        while not self.stop_event.wait(5.0):
            if time.monotonic() - refreshed_at > 10800.0:
                token = self._fetch_imdsv2_token() or token
                refreshed_at = time.monotonic()
            req = urllib.request.Request(
                "http://169.254.169.254/latest/meta-data/spot/instance-action",
                headers={"X-aws-ec2-metadata-token": token},
            )
            try:
                with urllib.request.urlopen(req, timeout=0.8) as resp:
                    if resp.status == 200:
                        payload = resp.read().decode("utf-8", errors="replace").strip()
                        self.reason = f"aws_spot_interruption:{payload}"
                        self.stop_event.set()
                        return
            except urllib.error.HTTPError as e:
                if e.code == 401:
                    token = self._fetch_imdsv2_token() or token
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Post-Training Temperature Calibration (100% Parity with `calibrate.rs`)
# ---------------------------------------------------------------------------


def softmax_1d(logits: list[float], temp: float) -> list[float]:
    t = max(temp, 0.01)
    scaled = [z / t for z in logits]
    m = max(scaled)
    exps = [math.exp(z - m) for z in scaled]
    s = sum(exps)
    return [e / s for e in exps]


def compute_bucket_metrics(
    samples: list[tuple[list[float], int]], temp: float, bins: int = 10
) -> tuple[float, float, float]:
    if not samples:
        return 0.0, 0.0, 0.0
    n = len(samples)
    nll_sum = 0.0
    brier_sum = 0.0
    bin_counts = [0] * bins
    bin_acc = [0.0] * bins
    bin_conf = [0.0] * bins

    for raw_logits, target_idx in samples:
        probs = softmax_1d(raw_logits, temp)
        p_true = max(probs[target_idx], 1e-12)
        nll_sum += -math.log(p_true)
        brier_sum += sum(
            (p - (1.0 if i == target_idx else 0.0)) ** 2 for i, p in enumerate(probs)
        )
        pred_idx = max(range(len(probs)), key=probs.__getitem__)
        conf = probs[pred_idx]
        correct = 1.0 if pred_idx == target_idx else 0.0
        b = min(int(conf * bins), bins - 1)
        bin_counts[b] += 1
        bin_acc[b] += correct
        bin_conf[b] += conf

    ece = sum(
        abs(bin_acc[b] - bin_conf[b]) / n for b in range(bins) if bin_counts[b] > 0
    )
    return ece, nll_sum / n, brier_sum / n


def golden_section_search(
    fn: Any, lo: float, hi: float, tol: float = 1e-4, max_iter: int = 30
) -> float:
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - gr * (hi - lo)
    d = lo + gr * (hi - lo)
    fc = fn(c)
    fd = fn(d)
    for _ in range(max_iter):
        if abs(hi - lo) <= tol:
            break
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - gr * (hi - lo)
            fc = fn(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + gr * (hi - lo)
            fd = fn(d)
    return 0.5 * (lo + hi)


def fit_temperature_buckets(
    bucket_samples: dict[str, list[tuple[list[float], int]]],
    checkpoint_repo: str,
    dataset_name: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    fitted: dict[str, float] = {}
    total_n = 0
    raw_ece_weighted = 0.0
    cal_ece_weighted = 0.0
    cal_nll_weighted = 0.0

    ln_min = math.log(MIN_TEMPERATURE)
    ln_max = math.log(MAX_TEMPERATURE)
    base_grid = sorted(
        [1.0] + [math.exp(ln_min + (ln_max - ln_min) * (i / 39.0)) for i in range(40)]
    )

    for bucket, samples in sorted(bucket_samples.items()):
        n = len(samples)
        total_n += n
        raw_ece, raw_nll, _ = compute_bucket_metrics(samples, 1.0)
        if n >= MIN_BUCKET_SAMPLES:
            losses = [compute_bucket_metrics(samples, t)[1] for t in base_grid]
            best_idx = min(range(len(losses)), key=losses.__getitem__)
            lo = base_grid[max(0, best_idx - 1)]
            hi = base_grid[min(len(base_grid) - 1, best_idx + 1)]
            gss_local = golden_section_search(
                lambda t: compute_bucket_metrics(samples, t)[1], lo, hi
            )
            gss_global = golden_section_search(
                lambda t: compute_bucket_metrics(samples, t)[1],
                MIN_TEMPERATURE,
                MAX_TEMPERATURE,
            )
            candidates = base_grid + [gss_local, gss_global]
            best_t = 1.0
            best_pair = (raw_nll, raw_ece)
            for cand in candidates:
                t_round = round(cand, 3)
                c_ece, c_nll, _ = compute_bucket_metrics(samples, t_round)
                if c_ece <= raw_ece + 1e-9:
                    if c_nll < best_pair[0] - 1e-9 or (
                        abs(c_nll - best_pair[0]) <= 1e-9 and c_ece < best_pair[1]
                    ):
                        best_pair = (c_nll, c_ece)
                        best_t = t_round
        else:
            best_t = 1.0

        cal_ece, cal_nll, _ = compute_bucket_metrics(samples, best_t)
        fitted[bucket] = best_t
        raw_ece_weighted += raw_ece * n
        cal_ece_weighted += cal_ece * n
        cal_nll_weighted += cal_nll * n

    denom = max(total_n, 1)
    avg_raw_ece = raw_ece_weighted / denom
    avg_cal_ece = cal_ece_weighted / denom
    avg_cal_nll = cal_nll_weighted / denom
    improvement = (
        ((avg_raw_ece - avg_cal_ece) / avg_raw_ece) * 100.0
        if avg_raw_ece > 1e-6
        else 0.0
    )

    calibrated_cfg = {
        "checkpoint": checkpoint_repo,
        "temperature": 1.0,
        "temperature_by_options": fitted,
        "loss_function": "nll",
        "metadata": {
            "dataset": dataset_name,
            "samples_evaluated": total_n,
            "raw_mean_ece": round(avg_raw_ece, 6),
            "calibrated_mean_ece": round(avg_cal_ece, 6),
            "improvement_pct": round(improvement, 2),
            "calibrated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    }
    summary = {
        "nll": round(avg_cal_nll, 6),
        "ece": round(avg_cal_ece, 6),
        "raw_ece": round(avg_raw_ece, 6),
        "fitted_temperatures": fitted,
    }
    return calibrated_cfg, summary


# ---------------------------------------------------------------------------
# Validation Metrics (as `evaluator.rs`, `stats.rs`, and the run ledger count them)
# ---------------------------------------------------------------------------


def predicted_options(logits: list[float], ex: dict[str, Any]) -> set[int]:
    """The options inference selects: the best one, or in a multi-label choice every option at the
    threshold or above, and the best one when there is none."""
    best = max(range(len(logits)), key=logits.__getitem__)
    if ex["target_kind"] != "multi_label":
        return {best}
    # sigmoid(z) >= p is z >= ln(p / (1 - p)).
    floor = math.log(MULTI_LABEL_THRESHOLD / (1.0 - MULTI_LABEL_THRESHOLD))
    return {i for i, z in enumerate(logits) if z >= floor} or {best}


def calibration_samples(logits: list[float], ex: dict[str, Any]) -> list[tuple[list[float], int]]:
    """An example as the (logits, true index) pairs `compute_bucket_metrics` reads. A multi-label
    example is one pair per label: softmax([0, z] / T)[1] is the sigmoid(z / T) of inference."""
    if ex["target_kind"] == "multi_label":
        return [([0.0, z], int(y)) for z, y in zip(logits, ex["target"])]
    return [(logits, int(ex["target"]))]


def validation_metrics(
    scored: list[tuple[list[float], dict[str, Any]]],
) -> tuple[dict[str, float], dict[str, list[tuple[list[float], int]]]]:
    """Metrics of (raw option logits, example) pairs, and their calibration samples per
    temperature bucket. `true_nll` is plain cross-entropy (multi-label: the mean over the labels),
    without the smoothing and extra terms of the training loss. Macro-F1 averages the labels that
    occur in a question, then the questions. A multi-label answer is right when its set is."""

    def mean(values: list[float]) -> float:
        return sum(values) / max(len(values), 1)

    def f1(tp: int, fp: int, fn: int) -> float:
        return 2.0 * tp / (2 * tp + fp + fn)

    buckets: dict[str, list[tuple[list[float], int]]] = {}
    counts: dict[str, list[list[int]]] = {}  # question -> [tp, fp, fn] per option
    nlls: list[float] = []
    right: list[bool] = []
    multi_right: list[bool] = []
    multi_counts = [0, 0, 0]
    for logits, ex in scored:
        samples = calibration_samples(logits, ex)
        buckets.setdefault(ex["bucket"], []).extend(samples)
        nlls.append(compute_bucket_metrics(samples, 1.0)[1])
        multi_label = ex["target_kind"] == "multi_label"
        truth = {i for i, y in enumerate(ex["target"]) if y} if multi_label else {int(ex["target"])}
        picked = predicted_options(logits, ex)
        right.append(picked == truth)
        if multi_label:
            multi_right.append(picked == truth)
        options = counts.setdefault(ex["qid"], [[0, 0, 0] for _ in logits])
        for i in picked | truth:
            kind = 1 if i not in truth else 2 if i not in picked else 0
            options[i][kind] += 1
            multi_counts[kind] += multi_label
    per_question = [[f1(*c) for c in options if c[0] + c[2]] for options in counts.values()]
    metrics = {
        "true_nll": mean(nlls),
        "accuracy": mean(right),
        "macro_f1": mean([mean(f1s) for f1s in per_question if f1s]),
        "ece": compute_bucket_metrics([s for v in buckets.values() for s in v], 1.0)[0],
    }
    if multi_right:
        metrics |= {"micro_f1": f1(*multi_counts), "exact_match": mean(multi_right)}
    return {k: round(v, 6) for k, v in metrics.items()}, buckets


# ---------------------------------------------------------------------------
# Dry-Validate Preflight (Pure Stdlib)
# ---------------------------------------------------------------------------


def option_labels(q: dict[str, Any]) -> list[str]:
    """The names class weights use for a question's options: choice keys, score levels, false/true."""
    options = render_options(q)
    qtype = q["type"].lower()
    if qtype == "choice":
        return choice_keys(q, options)
    if qtype == "score":
        return [str(i) for i in range(len(options))]
    return ["false", "true"]


def parse_class_weights(spec: Any, schema: dict[str, Any]) -> str | dict[str, list[float]] | None:
    """`none` -> None, `auto` -> "auto", {question_id: {option: weight}} -> per-option weights
    (unlisted options 1.0). Options are named as in ground truth labels."""
    if isinstance(spec, str) and spec.strip().lower() in ("auto", "none"):
        return None if spec.strip().lower() == "none" else "auto"
    obj = json.loads(spec) if isinstance(spec, str) else spec
    if not isinstance(obj, dict):
        raise ValueError(f'class_weights must be "auto", "none", or a JSON object, not {spec!r}')
    resolved: dict[str, list[float]] = {}
    for qid, weights in obj.items():
        if qid not in schema or not isinstance(weights, dict):
            raise ValueError(f"class_weights: '{qid}' needs to be a schema question mapped to {{option: weight}}")
        options = render_options(schema[qid])
        vec = [1.0] * len(options)
        for name, w in weights.items():
            parsed = parse_target_for_question(name, schema[qid], options)
            if parsed is None or not float(w) >= 0.0:
                raise ValueError(f"class_weights: '{name}': {w} is not an option of '{qid}' with a weight >= 0")
            vec[parsed[1]] = float(w)
        resolved[qid] = vec
    return resolved


def auto_class_weights(examples: list[dict[str, Any]]) -> dict[str, list[float]]:
    """Inverse-sqrt class weights per question, (N / (K * n_c)) ** 0.5 clipped to [0.5, 5.0]."""
    counts: dict[str, list[float]] = {}
    totals: dict[str, int] = {}
    for ex in examples:
        c = counts.setdefault(ex["qid"], [0.0] * ex["num_options"])
        totals[ex["qid"]] = totals.get(ex["qid"], 0) + 1
        if ex["target_kind"] == "multi_label":
            for i, v in enumerate(ex["target"]):
                c[i] += v
        else:
            c[int(ex["target"])] += 1.0
    return {
        qid: [min(max(math.sqrt(totals[qid] / (len(c) * n)), 0.5), 5.0) if n else 5.0 for n in c]
        for qid, c in counts.items()
    }


def resolve_settings(
    bundle: dict[str, Any], schema: dict[str, Any], args: argparse.Namespace
) -> dict[str, Any]:
    """Training settings: train.py flags over bundle fields over the defaults of older bundles."""
    hp = bundle.get("hyperparameters") or {}
    chunking = bundle.get("chunking") or {}
    strategy = args.chunk_strategy or chunking.get("strategy") or "truncate-prefix"
    if strategy not in CHUNK_STRATEGIES:
        raise ValueError(f"chunking.strategy must be one of {CHUNK_STRATEGIES}, not '{strategy}'")
    max_windows = (
        args.max_windows if args.max_windows is not None else int(chunking.get("max_windows") or 0)
    )
    if max_windows < 0:
        raise ValueError(f"max_windows must be >= 0, not {max_windows}")
    gc_mode = args.grad_checkpointing or str(hp.get("grad_checkpointing") or "auto")
    if gc_mode not in ("auto", "on", "off"):
        raise ValueError(f"grad_checkpointing must be auto, on, or off, not '{gc_mode}'")
    focal_gamma = float(
        args.focal_gamma if args.focal_gamma is not None else hp.get("focal_gamma") or 0.0
    )
    if not focal_gamma >= 0.0:
        raise ValueError(f"focal_gamma must be >= 0, not {focal_gamma}")
    cw_spec = args.class_weights if args.class_weights is not None else hp.get("class_weights") or "none"
    distill = {
        "alpha": float(args.distill_alpha if args.distill_alpha is not None else hp.get("distill_alpha", 0.5)),
        "temp": float(args.distill_temp if args.distill_temp is not None else hp.get("distill_temp", 2.0)),
        "teacher_weight": float(
            args.teacher_weight if args.teacher_weight is not None else hp.get("teacher_weight", 0.7)
        ),
    }
    if not 0.0 <= distill["alpha"] <= 1.0:
        raise ValueError(f"distill_alpha must be 0 to 1, not {distill['alpha']}")
    if not 0.0 < distill["temp"] < math.inf:
        raise ValueError(f"distill_temp must be > 0, not {distill['temp']}")
    if not 0.0 <= distill["teacher_weight"] <= 1.0:
        raise ValueError(f"teacher_weight must be 0 to 1, not {distill['teacher_weight']}")
    return {
        "chunking": {"strategy": strategy, "max_windows": max_windows},
        "grad_checkpointing": gc_mode,
        "class_weights_spec": cw_spec,
        "class_weights": parse_class_weights(cw_spec, schema),
        "focal_gamma": focal_gamma,
        "distill": distill,
    }


def run_dry_validate(bundle_dir: Path, artifacts_dir: Path | None, args: argparse.Namespace) -> int:
    manifest_path = bundle_dir / "bundle_manifest.json"
    schema_path = bundle_dir / "schema.json"
    bundle = json.loads(manifest_path.read_text(encoding="utf-8"))
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    resolve_settings(bundle, schema, args)

    schema_sha = sha256_bytes(
        json.dumps(schema, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    all_exact: set[int] = set()
    all_norm: set[int] = set()
    split_counts: dict[str, int] = {}

    for split_name in ("train", "val", "cal"):
        info = bundle.get("splits", {}).get(split_name)
        if not info:
            continue
        p = bundle_dir / info["rel_path"]
        rows_n, f_sha, _, ex_set, nm_set, rows = compute_split_merkle_and_hashes(p)
        if f_sha != info["file_sha256"]:
            raise RuntimeError(
                f"SHA-256 mismatch for {split_name}: expected {info['file_sha256']}, got {f_sha}"
            )
        all_exact |= ex_set
        all_norm |= nm_set
        split_counts[split_name] = rows_n
        for row in rows[:5]:
            for qid, q in schema.items():
                opts = render_options(q)
                _ = resolve_ground_truth(row, qid, len(schema))
                if len(opts) < 2:
                    raise RuntimeError(f"Question '{qid}' rendered <2 options")

    if artifacts_dir is not None:
        # Under another name: TRAINED_INPUTS tells `refuse_foreign_model` that a fine-tune, and not
        # the user, wrote the model beside it.
        write_trained_inputs_filter(artifacts_dir / DRY_RUN_INPUTS, all_exact, all_norm)

    print(
        json.dumps(
            {
                "valid": True,
                "run_id": bundle.get("run_id"),
                "paradigm": bundle.get("base_model", {}).get("paradigm"),
                "schema_sha256_checked": bool(schema_sha),
                "split_counts": split_counts,
                "unique_exact_hashes": len(all_exact),
                "unique_norm_hashes": len(all_norm),
            }
        )
    )
    return 0


# ---------------------------------------------------------------------------
# Artifacts and Checkpoints of One Run
# ---------------------------------------------------------------------------

TRAINED_INPUTS = "trained_inputs.sha256.bin"
DRY_RUN_INPUTS = "dry_run_inputs.sha256.bin"
# Every model file an export can write. Beside another run's weights, an earlier adapter, head,
# config, or calibration changes what inference loads, and nothing says so.
EXPORTED_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "model.safetensors",
    "direct_head.safetensors",
    "lemmata_head_config.json",
    "lemmata_calibration.json",
    "rl_agent_config.json",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "encoder",
    "tokenizer",
)


def refuse_foreign_model(artifacts_dir: Path, base_dir: str | None) -> None:
    """The export deletes `EXPORTED_FILES`, so they must come from a fine-tune, which always left
    its `trained_inputs.sha256.bin` beside them, and must not be the base model."""
    found = [name for name in EXPORTED_FILES if (artifacts_dir / name).exists()]
    is_base = base_dir is not None and Path(base_dir).resolve() == artifacts_dir
    if found and (is_base or not (artifacts_dir / TRAINED_INPUTS).exists()):
        owner = "the base model" if is_base else "a model that no fine-tune wrote"
        raise SystemExit(
            f"{artifacts_dir} holds {owner} ({', '.join(found)}), and the export would replace it. "
            "Choose another --artifacts-dir."
        )


def clear_exported_model(artifacts_dir: Path) -> None:
    """Without a manifest, an export that stops half-way does not pass for the earlier run."""
    for name in (*EXPORTED_FILES, "training_manifest.json"):
        path = artifacts_dir / name
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def finished_run(artifacts_dir: Path) -> dict[str, Any] | None:
    """The identity of the completed run whose export `artifacts_dir` holds. The manifest is the
    export's last file, so a run that stopped half-way has none."""
    try:
        manifest = json.loads((artifacts_dir / "training_manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return manifest.get("trained_as") if manifest.get("status") == "completed" else None


def tensors_to_save(state: dict[str, Any]) -> dict[str, Any]:
    """Contiguous CPU copies. safetensors refuses tensors that share memory, as tied weights do."""
    return {k: v.detach().to("cpu", copy=True).contiguous() for k, v in state.items()}


def bundle_sha256(bundle: dict[str, Any]) -> str:
    """SHA-256 of what a bundle trains: its manifest without the two fields that describe the host
    that wrote it. A Spot replacement may have a newer lemmata, or no local copy of the base."""
    base = {k: v for k, v in bundle["base_model"].items() if k != "local_base_header_sha256"}
    manifest = {**bundle, "base_model": base, "created_by_lemmata_version": None}
    return sha256_bytes(json.dumps(manifest, sort_keys=True).encode("utf-8"))


def refuse_foreign_checkpoint(state: dict[str, Any], run: dict[str, Any], ckpt_dir: Path) -> None:
    """A checkpoint continues only the run that saved it: `run` holds what must be equal."""
    otherwise = f"or delete {ckpt_dir} to train from the start."
    if "run_id" not in state:
        raise SystemExit(
            f"Refusing to resume {ckpt_dir}: it does not name its run, as in lemmata 0.1.5 and older, "
            "so it may belong to another model or dataset. Finish it with the lemmata version that "
            f"saved it, {otherwise}"
        )
    for key, other in (
        ("run_id", "another base model, training split, or setting, such as the --cuda of its host"),
        ("bundle_manifest_sha256", "another schema, base revision, or val, cal, or test split"),
        ("base_header_sha256", "other base weights"),
        ("total_steps", "another number of steps, as --smoke-test sets"),
    ):
        if state.get(key) != run[key]:
            raise SystemExit(
                f"Refusing to resume {ckpt_dir}: it belongs to a run with {other} ({key} is "
                f"{state.get(key)} there and {run[key]} here). Repeat that run's command to finish "
                f"it, {otherwise}"
            )


# ---------------------------------------------------------------------------
# Model Loading Helpers
# ---------------------------------------------------------------------------


def model_type_of(model_dir: Path) -> str | None:
    cfg = model_dir / "config.json"
    if not cfg.exists():
        return None
    return json.loads(cfg.read_text(encoding="utf-8")).get("model_type")


def position_limit(model_dir: Path) -> int | None:
    """Longest input the checkpoint's position table covers (`max_length` for NeoBERT), from the
    encoder's own config.json, as native.rs reads it."""
    enc_cfg = model_dir / "encoder" / "config.json"
    cfg = json.loads(
        (enc_cfg if enc_cfg.exists() else model_dir / "config.json").read_text(encoding="utf-8")
    )
    return next(
        (int(cfg[k]) for k in ("max_position_embeddings", "max_length") if isinstance(cfg.get(k), int)),
        None,
    )


def refuse_hub_code(model_dir: Path) -> None:
    """Refuse an `hf:` base whose config would have transformers fetch code from the Hub and run
    it: a Hub kernel for attention or experts, `flash_attention_*` without flash-attn installed
    (transformers falls back to a Hub kernel), or a quantization method. USE_HUB_KERNELS does not
    cover these."""
    for cfg in (model_dir / "config.json", model_dir / "encoder" / "config.json"):
        if not cfg.exists():
            continue
        c = json.loads(cfg.read_text(encoding="utf-8"))
        keys = ("attn_implementation", "_attn_implementation", "experts_implementation")
        if any(c.get(k) not in (None, "eager", "sdpa") for k in keys) or c.get("quantization_config"):
            raise SystemExit(
                f"{cfg}: its attention, experts, or quantization settings would have transformers "
                "fetch and run code from the Hub, and lemmata never runs code from an hf: base."
            )


def needs_remote_code(model_dir: Path, trusted: bool) -> bool:
    """Run a checkpoint's own modeling code only when transformers has no native class for it,
    and only for a trusted checkpoint.

    EuroBERT's remote code targets transformers 4.x and fails to load on 5.x, which ships a
    native EuroBERT. NeoBERT has no native class, so it still runs its own model.py.
    """
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

    model_type = model_type_of(model_dir)
    if model_type in CONFIG_MAPPING_NAMES:
        return False
    if not trusted:
        raise SystemExit(
            f"{model_dir}: transformers has no class for model_type {model_type!r}, so it would "
            "run Python code from the repository, and lemmata never runs code from an hf: base."
        )
    return True


def install_xformers_swiglu_shim() -> None:
    """NeoBERT's model.py imports `xformers.ops.SwiGLU`, which this script does not install.

    This pure-PyTorch SwiGLU has the same parameters (`w12`, `w3`) and math, and calls them as
    modules, so LoRA layers on `w12` and `w3` train. It also replaces an installed xformers,
    whose fused kernel reads the weights directly and would skip those LoRA layers.
    """
    import importlib.machinery
    import types

    import torch.nn as nn
    import torch.nn.functional as F

    class SwiGLU(nn.Module):
        def __init__(
            self,
            in_features: int,
            hidden_features: int,
            out_features: int | None = None,
            bias: bool = True,
            *,
            _pack_weights: bool = True,
        ) -> None:
            super().__init__()
            self.w12 = nn.Linear(in_features, 2 * hidden_features, bias=bias)
            self.w3 = nn.Linear(hidden_features, out_features or in_features, bias=bias)

        def forward(self, x: Any) -> Any:
            x1, x2 = self.w12(x).chunk(2, dim=-1)
            return self.w3(F.silu(x1) * x2)

    ops = types.ModuleType("xformers.ops")
    ops.__spec__ = importlib.machinery.ModuleSpec("xformers.ops", None)
    ops.SwiGLU = SwiGLU  # type: ignore[attr-defined]
    pkg = types.ModuleType("xformers")
    pkg.__spec__ = importlib.machinery.ModuleSpec("xformers", None, is_package=True)
    pkg.__path__ = []  # type: ignore[attr-defined]
    pkg.ops = ops  # type: ignore[attr-defined]
    sys.modules["xformers"] = pkg
    sys.modules["xformers.ops"] = ops


def recompute_rope_tables(model: Any) -> None:
    """Recompute NeoBERT's RoPE table, as NeoBERT.__init__ does.

    transformers 5 builds models on the meta device, so a non-persistent buffer that only a
    remote model's __init__ computes comes back as uninitialized memory.
    """
    for mod in model.modules():
        precompute = getattr(sys.modules.get(type(mod).__module__), "precompute_freqs_cis", None)
        if precompute is not None and "freqs_cis" in mod._buffers:
            cfg = mod.config
            mod.freqs_cis = precompute(cfg.hidden_size // cfg.num_attention_heads, cfg.max_length)


# ---------------------------------------------------------------------------
# Full GPU / Smoke-Test PyTorch + HuggingFace PEFT Training Engine
# ---------------------------------------------------------------------------


def run_training(args: argparse.Namespace, monitor: Any = None) -> int:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, PeftModel, get_peft_model
    from safetensors.torch import load_file, save_file
    from transformers import (
        AutoConfig,
        AutoModel,
        AutoModelForMaskedLM,
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    t0 = time.monotonic()
    monitor = monitor or InterruptionMonitor()

    bundle_dir = Path(args.bundle_dir).resolve()
    artifacts_dir = Path(args.artifacts_dir).resolve()
    checkpoints_dir = Path(args.checkpoints_dir).resolve()
    refuse_foreign_model(artifacts_dir, args.local_base_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    bundle = json.loads((bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    schema: dict[str, Any] = json.loads(
        (bundle_dir / "schema.json").read_text(encoding="utf-8")
    )
    settings = resolve_settings(bundle, schema, args)
    chunk_strategy = settings["chunking"]["strategy"]
    max_windows = settings["chunking"]["max_windows"]
    distill = settings["distill"]

    seed = int(bundle["hyperparameters"].get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # 1. Verify bundle split SHA-256 digests and hash the inputs for `trained_inputs.sha256.bin`
    all_exact: set[int] = set()
    all_norm: set[int] = set()
    split_rows: dict[str, list[dict[str, Any]]] = {}
    split_prov: dict[str, dict[str, Any]] = {}

    for split_name in ("train", "val", "cal"):
        s_info = bundle.get("splits", {}).get(split_name)
        if not s_info:
            continue
        s_path = bundle_dir / s_info["rel_path"]
        n_rows, f_sha, merkle, ex_u64, nm_u64, rows = compute_split_merkle_and_hashes(
            s_path
        )
        if f_sha != s_info["file_sha256"]:
            raise RuntimeError(
                f"Data integrity failure on {split_name}: expected SHA-256 {s_info['file_sha256']}, got {f_sha}"
            )
        all_exact |= ex_u64
        all_norm |= nm_u64
        split_rows[split_name] = rows
        split_prov[split_name] = {
            "rows": n_rows,
            "file_sha256": f_sha,
            "state_merkle_sha256": merkle,
        }

    # 2. Resolve base checkpoint directory (local override or HF Hub snapshot)
    bm = bundle["base_model"]
    paradigm = bm["paradigm"]
    repo_id = bm["repo_id"]
    sub_dir = bm.get("local_subdir") or ""
    # `hf/<org>--<repo>` is lemmata's local copy of a whole Hub repo, not a folder inside it.
    sub_dir = "" if sub_dir.startswith("hf/") else sub_dir
    # An `hf:` base is any repository on the Hub, so none of its Python code runs here: not the
    # tokenizer's, not the model's. Built-in checkpoints are known repositories.
    trust_code = not str(bm.get("checkpoint_slug", "")).startswith("hf:")

    if args.local_base_dir:
        base_dir = Path(args.local_base_dir).resolve()
    else:
        allow_patterns = None
        if sub_dir:
            allow_patterns = [f"{sub_dir}/*"]
        elif not trust_code:
            # What `lemmata download -c hf:` fetches, at the commit it fetched (`hf_revision`).
            allow_patterns = [
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "model.safetensors",
                "rl_agent_config.json",
                "encoder/config.json",
                "tokenizer/tokenizer.json",
                "tokenizer/tokenizer_config.json",
            ]
        dl_root = Path(
            snapshot_download(
                repo_id=repo_id,
                revision=bm.get("hf_revision"),
                allow_patterns=allow_patterns,
                ignore_patterns=["onnx/*", "*.bin", "img/*", "*.jpeg", "*.png"],
            )
        )
        base_dir = dl_root / sub_dir if sub_dir and (dl_root / sub_dir).exists() else dl_root
    if not trust_code:
        refuse_hub_code(base_dir)

    remote_hdr_sha = safetensors_header_sha256(base_dir / "model.safetensors")
    if bm.get("local_base_header_sha256") and bm["local_base_header_sha256"] != remote_hdr_sha:
        print(
            f"[warn] Local base header SHA-256 ({bm['local_base_header_sha256'][:12]}) "
            f"differs from training host base ({remote_hdr_sha[:12]}).",
            file=sys.stderr,
        )

    # 3. Hardware & precision auto-detection (with DeBERTa-v3 FP16 guard!)
    is_deberta = "deberta" in bm["checkpoint_slug"].lower() or "deberta" in repo_id.lower()
    gpu_name = "cpu"
    vram_gb = 0.0
    driver_ver = "n/a"

    if torch.cuda.is_available() and not args.cpu:
        device = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        driver_ver = nvidia_driver_version()
        vram_gb = round(props.total_memory / (1024**3), 2)
        cap = torch.cuda.get_device_capability(0)
        torch.backends.cuda.matmul.allow_tf32 = cap >= (8, 0)
        torch.backends.cudnn.allow_tf32 = cap >= (8, 0)
        if cap >= (8, 0):
            precision = "bf16"
            amp_dtype = torch.bfloat16
            use_scaler = False
        elif is_deberta:
            # DeBERTa-v3 disentangled c2p/p2c attention overflows FP16 (65504) -> force FP32 on T4!
            precision = "fp32"
            amp_dtype = torch.float32
            use_scaler = False
        else:
            precision = "fp16"
            amp_dtype = torch.float16
            use_scaler = True
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available() and not args.cpu:
        device = torch.device("mps")
        gpu_name = "apple_mps"
        precision = "fp32"
        amp_dtype = torch.float32
        use_scaler = False
    else:
        device = torch.device("cpu")
        precision = "fp32"
        amp_dtype = torch.float32
        use_scaler = False

    # 4. Construct native-parity PyTorch model for the checkpoint paradigm
    class LayaHeadContainer(nn.Module):
        def __init__(self, d: int, n_layers: int) -> None:
            super().__init__()
            n_heads = max(d // 64, 1)
            self.layers = nn.ModuleList(
                [
                    nn.TransformerEncoderLayer(
                        d_model=d,
                        nhead=n_heads,
                        dim_feedforward=4 * d,
                        dropout=0.0,
                        activation="relu",
                        layer_norm_eps=1e-5,
                        batch_first=True,
                        norm_first=True,
                    )
                    for _ in range(n_layers)
                ]
            )

        def forward(self, h: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                h = layer(h, src_key_padding_mask=key_padding_mask)
            return h

    class LayaDecisionModule(nn.Module):
        """Exact PyTorch counterpart to `LayaModel` in `src/model/native.rs`."""

        def __init__(self, ckpt_dir: Path) -> None:
            super().__init__()
            agent_cfg = json.loads((ckpt_dir / "rl_agent_config.json").read_text("utf-8"))
            enc_cfg_dir = ckpt_dir / "encoder" if (ckpt_dir / "encoder").exists() else ckpt_dir
            enc_cfg = AutoConfig.from_pretrained(str(enc_cfg_dir), trust_remote_code=trust_code)
            if hasattr(enc_cfg, "_attn_implementation"):
                enc_cfg._attn_implementation = "sdpa"
            self.config = enc_cfg
            self.encoder = AutoModel.from_config(enc_cfg, trust_remote_code=trust_code)
            d = enc_cfg.hidden_size
            head_layers = int(agent_cfg["head_layers"])
            self.type_emb = nn.Embedding(3, d)
            self.head = LayaHeadContainer(d, head_layers)
            self.scorer = nn.Sequential(
                nn.LayerNorm(d, eps=1e-5),
                nn.Linear(d, d),
                nn.GELU(approximate="none"),
                nn.Linear(d, 1),
            )
            self.max_len = int(agent_cfg["max_len"])
            self.head_max_len = int(agent_cfg["head_max_len"])
            state = load_file(str(ckpt_dir / "model.safetensors"))
            filtered = {
                k: v
                for k, v in state.items()
                if not k.startswith("act_head.") and k != "temperature"
            }
            missing, unexpected = self.load_state_dict(filtered, strict=False)
            bad_missing = [m for m in missing if not m.startswith("act_head.")]
            if bad_missing:
                raise RuntimeError(
                    f"Laya state_dict missing required keys: {bad_missing[:8]}"
                )
            if unexpected:
                print(
                    f"[info] Ignored extra checkpoint tensors: {unexpected[:5]}",
                    file=sys.stderr,
                )

        def get_input_embeddings(self) -> nn.Module:
            return self.encoder.get_input_embeddings()

        def forward_markers(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            qtypes: torch.Tensor,
            markers_per_seq: list[list[int]],
        ) -> list[torch.Tensor]:
            enc_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            h = enc_out.last_hidden_state + self.type_emb(qtypes).unsqueeze(1)
            pad_mask = attention_mask == 0
            h = self.head(h, pad_mask)
            b, t, d = h.shape
            flat = h.reshape(b * t, d)
            flat_indices: list[int] = []
            counts: list[int] = []
            for i, m_list in enumerate(markers_per_seq):
                counts.append(len(m_list))
                for m in m_list:
                    flat_indices.append(i * t + m)
            idx_t = torch.tensor(flat_indices, dtype=torch.long, device=h.device)
            all_scores = self.scorer(flat.index_select(0, idx_t)).squeeze(-1)
            return list(torch.split(all_scores, counts))

    class DirectClassifier(nn.Module):
        """A bare encoder's states mean-pooled over real tokens, then one linear head per
        question in schema order (the model `src/model/direct.rs` loads)."""

        def __init__(self, encoder: nn.Module, sizes: list[int]) -> None:
            super().__init__()
            self.encoder = encoder
            self.config = encoder.config
            self.heads = nn.ModuleList(nn.Linear(self.config.hidden_size, k) for k in sizes)

        def get_input_embeddings(self) -> nn.Module:
            return self.encoder.get_input_embeddings()

        def pooled(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            m = attention_mask.unsqueeze(-1).to(h.dtype)
            return (h * m).sum(1) / m.sum(1)

    tok_dir = (
        base_dir / "tokenizer"
        if (base_dir / "tokenizer" / "tokenizer.json").exists()
        else base_dir
    )
    # Loading the tokenizer already imports NeoBERT's remote modeling code.
    if model_type_of(base_dir) == "neobert":
        install_xformers_swiglu_shim()
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=trust_code)

    entail_idx = 0
    not_entail_idx = 1
    non_entail_indices: list[int] = [1]
    mlm_prefix_ids: list[int] = []
    mlm_suffix_ids: list[int] = []
    mlm_rows: list[Any] = [None]  # flat (batch * time) [MASK] rows of the next MLM forward

    def _keep_mask_rows(_mod: nn.Module, inputs: tuple[Any, ...]) -> tuple[Any, ...] | None:
        if mlm_rows[0] is None:
            return None
        h = inputs[0]
        return (h.reshape(-1, h.size(-1)).index_select(0, mlm_rows[0]), *inputs[1:])

    if paradigm == "laya_joint_decision":
        base_model: nn.Module = LayaDecisionModule(base_dir)
        default_max_len = base_model.max_len
        head_max_len = int(args.head_max_len or bm.get("head_max_len") or base_model.head_max_len)
    elif paradigm == "nli_cross_encoder":
        # transformers 5 loads the stored dtype by default (bf16 for some checkpoints). Train F32
        # master weights; autocast runs the bf16/fp16 math.
        base_model = AutoModelForSequenceClassification.from_pretrained(
            str(base_dir), trust_remote_code=needs_remote_code(base_dir, trust_code), dtype=torch.float32
        )
        recompute_rope_tables(base_model)
        cfg_id2label = {
            int(k): str(v).lower() for k, v in base_model.config.id2label.items()
        }
        entail_candidates = [i for i, l in cfg_id2label.items() if l.startswith("entail")]
        if not entail_candidates:
            raise RuntimeError(f"No entailment label in id2label: {cfg_id2label}")
        entail_idx = entail_candidates[0]
        contra_candidates = [
            i
            for i, l in cfg_id2label.items()
            if l.startswith("contra") or l.startswith("not")
        ]
        not_entail_idx = (
            contra_candidates[0]
            if contra_candidates
            else next(i for i in cfg_id2label if i != entail_idx)
        )
        non_entail_indices = [i for i in sorted(cfg_id2label) if i != entail_idx]
        default_max_len = 512
        head_max_len = 256
    elif paradigm == "mlm_cloze":
        base_model = AutoModelForMaskedLM.from_pretrained(
            str(base_dir), trust_remote_code=needs_remote_code(base_dir, trust_code), dtype=torch.float32
        )
        recompute_rope_tables(base_model)
        with_sp = tokenizer.encode("probe", add_special_tokens=True)
        bare_sp = tokenizer.encode("probe", add_special_tokens=False)
        start = next(
            i
            for i in range(len(with_sp) - len(bare_sp) + 1)
            if with_sp[i : i + len(bare_sp)] == bare_sp
        )
        mlm_prefix_ids = with_sp[:start]
        mlm_suffix_ids = with_sp[start + len(bare_sp) :]
        # Project only the [MASK] rows onto the vocabulary: a batch of long sequences times a
        # 128k vocabulary would not fit in memory.
        vocab_proj = base_model.get_output_embeddings() or [
            m
            for m in base_model.modules()
            if isinstance(m, nn.Linear) and m.out_features == base_model.config.vocab_size
        ][-1]
        vocab_proj.register_forward_pre_hook(_keep_mask_rows)
        default_max_len = 2048
        head_max_len = 256
    elif paradigm == "direct_classifier":
        if model_type_of(base_dir) == "laya":
            raise RuntimeError("direct_classifier needs a bare encoder base, not a Laya checkpoint")
        # The bare encoder: task prefixes (`model.`, `deberta.`) and heads are dropped.
        base_model = AutoModel.from_pretrained(
            str(base_dir), trust_remote_code=needs_remote_code(base_dir, trust_code), dtype=torch.float32
        )
        recompute_rope_tables(base_model)
        default_max_len = 512
        head_max_len = 256
    else:
        raise RuntimeError(f"Unsupported paradigm: {paradigm}")

    # The bundle's (or `--max-len`'s) length, capped only by the model's position table.
    requested_len = int(args.max_len or bm.get("max_len") or default_max_len)
    pos_limit = position_limit(base_dir)
    max_seq_len = min(requested_len, pos_limit) if pos_limit else requested_len
    if max_seq_len < requested_len:
        print(
            f"[warn] max_len {requested_len} exceeds the model's {pos_limit} positions; "
            f"training at {max_seq_len}.",
            file=sys.stderr,
        )

    # Activation checkpointing on the Hugging Face encoder, before PEFT wraps it. transformers
    # already picks SDPA attention for every model that supports it.
    hp = bundle["hyperparameters"]
    hf_encoder = base_model.encoder if paradigm == "laya_joint_decision" else base_model
    gc_mode = settings["grad_checkpointing"]
    grad_checkpointing = False
    if gc_mode == "on" or (
        gc_mode == "auto"
        and (max_seq_len > 1024 or (device.type == "cuda" and vram_gb <= 24.0))
    ):
        try:
            hf_encoder.activation_checkpointing_enable(
                activation_checkpointing_kwargs={"use_reentrant": False}
            )
            grad_checkpointing = bool(hf_encoder.is_activation_checkpointing)
        except (ValueError, NotImplementedError, AttributeError) as e:
            print(
                f"[warn] Gradient checkpointing is unavailable for {type(hf_encoder).__name__} "
                f"({e}); training without it.",
                file=sys.stderr,
            )

    # 5. Apply PEFT (`lora` / `dora`) or `full` fine-tuning
    method_cfg = bundle["method"]
    mode = method_cfg["mode"].lower()
    target_modules = list(method_cfg.get("target_modules") or [])
    modules_to_save = list(method_cfg.get("modules_to_save") or [])
    if paradigm == "direct_classifier" and not target_modules and mode != "full":
        target_modules = DIRECT_LORA_TARGETS.get(model_type_of(base_dir) or "", [])
        print(f"[info] direct_classifier LoRA targets: {target_modules}", file=sys.stderr)

    if mode in ("lora", "dora"):
        # Filter target_modules to linear/embedding suffixes actually present in base_model
        named_mod_names = [name for name, _ in base_model.named_modules() if name]
        valid_targets = [
            tm
            for tm in target_modules
            if any(n == tm or n.endswith(f".{tm}") for n in named_mod_names)
        ]
        if not valid_targets:
            raise RuntimeError(
                f"None of target_modules {target_modules} matched modules in {repo_id}"
            )
        valid_mts = [
            ms
            for ms in modules_to_save
            if any(n == ms or n.endswith(f".{ms}") for n in named_mod_names)
        ]
        lora_cfg = LoraConfig(
            base_model_name_or_path=repo_id,
            r=int(method_cfg["r"]),
            lora_alpha=float(method_cfg["lora_alpha"]),
            lora_dropout=float(method_cfg.get("lora_dropout", 0.05)),
            use_rslora=bool(method_cfg.get("use_rslora", True)),
            use_dora=(mode == "dora" or bool(method_cfg.get("use_dora", False))),
            bias="none",
            target_modules=valid_targets,
            modules_to_save=valid_mts if valid_mts else None,
        )
        model: nn.Module = get_peft_model(base_model, lora_cfg)
        target_modules = valid_targets
        modules_to_save = valid_mts
    elif mode == "full":
        model = base_model
        for p in model.parameters():
            p.requires_grad = True
    else:
        raise RuntimeError(f"Unsupported fine-tune mode: {mode}")

    # What the encoder weights are saved from: the PEFT model (or the fully tuned model). A
    # direct classifier's heads are ordinary trained parameters beside its (PEFT) encoder.
    export_model = model
    if paradigm == "direct_classifier":
        model = DirectClassifier(model, [len(render_options(q)) for q in schema.values()])
    model.to(device)

    # 6. Register NEFTune noisy-embedding hook during `model.train()`
    neftune_alpha = float(hp.get("neftune_alpha", 5.0))
    emb_owner = model.get_base_model() if hasattr(model, "get_base_model") else model
    try:
        emb_module = emb_owner.get_input_embeddings()
    except NotImplementedError:
        # NeoBERT names its token embedding `encoder`, which transformers 5 does not find.
        vocab = getattr(getattr(emb_owner, "config", None), "vocab_size", None)
        emb_module = next(
            (
                m
                for m in emb_owner.modules()
                if isinstance(m, nn.Embedding) and m.num_embeddings == vocab
            ),
            None,
        )

    def _neftune_hook(_mod: nn.Module, _inp: Any, output: torch.Tensor) -> torch.Tensor:
        if model.training and neftune_alpha > 0.0 and output.ndim == 3:
            dims = float(output.size(1) * output.size(2))
            mag = neftune_alpha / math.sqrt(max(dims, 1.0))
            noise = torch.empty_like(output).uniform_(-mag, mag)
            return output + noise
        return output

    if emb_module is not None and neftune_alpha > 0.0:
        emb_module.register_forward_hook(_neftune_hook)

    # 7. Tokenize & compile dataset examples matching `src/model/native.rs`
    multi_label_flag = bool(hp.get("multi_label", False))
    mask_token_str = str(tokenizer.mask_token or "[MASK]")
    cls_id = int(tokenizer.cls_token_id or 0)
    sep_id = int(tokenizer.sep_token_id or 0)
    mask_id = int(tokenizer.mask_token_id or 0)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    # A direct classifier frames windows as native.rs's `framed`: cls (else bos), sep (else eos).
    frame_first, frame_last = (
        next((t for t in pair if t is not None), None)
        for pair in [
            (tokenizer.cls_token_id, tokenizer.bos_token_id),
            (tokenizer.sep_token_id, tokenizer.eos_token_id),
        ]
    )
    if paradigm == "direct_classifier" and (frame_first is None or frame_last is None):
        raise RuntimeError("The tokenizer has no cls/bos or no sep/eos token to frame inputs")

    def encode_bare(text: str) -> list[int]:
        return list(tokenizer.encode(text, add_special_tokens=False))

    def state_room(qid: str, used: int) -> int:
        """Tokens left for the state beside `used` prompt tokens. Without any, every row would
        look the same to the model."""
        if used >= max_seq_len:
            raise SystemExit(
                f"Question '{qid}' fills all {max_seq_len} tokens with its prompt and options, and "
                "leaves none for the text. Raise --max-len, or shorten or drop options."
            )
        return max_seq_len - used

    def laya_options(q: dict[str, Any]) -> list[list[int]]:
        """Each option's [MASK] marker and text tokens."""
        return [
            [mask_id] + encode_bare(" " + o.replace(mask_token_str, " "))[:MAX_OPTION_TOKENS]
            for o in render_options(q)
        ]

    if paradigm == "laya_joint_decision":
        # Inference never shortens options to fit `head_max_len`: it scores them in rounds, which
        # one training sequence cannot mirror. It also reads `head_max_len` from this run's
        # manifest, so a budget that holds every option makes both read the same prompt.
        needed = {qid: sum(map(len, laya_options(q))) + 16 for qid, q in schema.items()}
        widest = max(needed, key=needed.__getitem__)
        if needed[widest] > head_max_len:
            print(
                f"[warn] The options of question '{widest}' need a head_max_len of {needed[widest]}, "
                f"not {head_max_len}. Training with it, and recording it for inference.",
                file=sys.stderr,
            )
            head_max_len = needed[widest]

    def build_laya_example(
        state_text: str, qid: str, q: dict[str, Any]
    ) -> tuple[list[list[int]], list[int], int]:
        qtype = q["type"].lower()
        ins = str(q.get("instructions") or "").replace(mask_token_str, " ")
        head_ids = encode_bare(f"{qtype} question: {ins}")
        opt_ids = laya_options(q)
        head_len = min(len(head_ids), head_max_len - sum(len(o) for o in opt_ids))

        prefix = [cls_id] + head_ids[:head_len] + [sep_id]
        markers: list[int] = []
        for o in opt_ids:
            markers.append(len(prefix))
            prefix.extend(o)
        prefix.append(sep_id)

        room = state_room(qid, len(prefix) + 1)
        st_ids = encode_bare(state_text.replace(mask_token_str, " "))
        seqs = [
            prefix + w + [sep_id] for w in state_windows(st_ids, room, chunk_strategy, max_windows)
        ]
        return seqs, markers, QTYPE_INDEX[qtype]

    def build_examples(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        compiled: list[dict[str, Any]] = []
        for row_idx, row in enumerate(rows):
            st_text = extract_state_text(row)
            if not st_text.strip():
                continue
            if paradigm == "direct_classifier":  # the state alone, read once for every question
                direct_windows = [
                    [frame_first, *w, frame_last]
                    for w in state_windows(
                        encode_bare(st_text), max(max_seq_len - 2, 0), chunk_strategy, max_windows
                    )
                ]
            for q_index, (qid, q) in enumerate(schema.items()):
                raw_gt = resolve_ground_truth(row, qid, len(schema))
                options = render_options(q)
                parsed = parse_target_for_question(raw_gt, q, options, multi_label_flag)
                if parsed is None:
                    continue
                target_kind, target_val = parsed
                qtype = q["type"].lower()
                bucket = get_temperature_bucket(qtype, max(len(options), 2))
                teacher = {
                    "weight": sample_weight(row, qid, distill["teacher_weight"]),
                    "teacher_probs": teacher_probs_vector(row, qid, q, options),
                }

                if paradigm == "laya_joint_decision":
                    seqs, markers, qt_idx = build_laya_example(st_text, qid, q)
                    compiled.append(
                        {
                            "paradigm": paradigm,
                            "qid": qid,
                            "seqs": seqs,
                            "n_windows": len(seqs),
                            "markers": markers,
                            "qtype_idx": qt_idx,
                            "qtype": qtype,
                            "bucket": bucket,
                            "num_options": len(options),
                            "target_kind": target_kind,
                            "target": target_val,
                            "approx_len": sum(len(s) for s in seqs),
                            **teacher,
                        }
                    )
                elif paradigm == "nli_cross_encoder":
                    noul_has_desc = qtype == "noul" and noul_descriptions(q) is not None
                    if qtype == "noul" and not noul_has_desc:
                        hyps = [str(q.get("instructions") or "")]
                        bare_noul = True
                    elif noul_has_desc:
                        hyps = [
                            (o.split(":", 1)[1] if ":" in o else o).strip().rstrip(".") + "."
                            for o in options
                        ]
                        bare_noul = False
                    else:
                        hyps = [build_nli_hypothesis(q, o) for o in options]
                        bare_noul = False
                    hyp_ids = [encode_bare(h) for h in hyps]
                    longest = max((len(h) for h in hyp_ids), default=0)
                    room = state_room(qid, longest + 3)
                    windows = state_windows(encode_bare(st_text), room, chunk_strategy, max_windows)
                    pairs = [
                        [cls_id] + w + [sep_id] + h + [sep_id] for w in windows for h in hyp_ids
                    ]
                    compiled.append(
                        {
                            "paradigm": paradigm,
                            "qid": qid,
                            "pairs": pairs,
                            "n_windows": len(windows),
                            "bare_noul": bare_noul,
                            "qtype": qtype,
                            "bucket": bucket,
                            "num_options": len(options),
                            "target_kind": target_kind,
                            "target": target_val,
                            "approx_len": sum(len(p) for p in pairs),
                            **teacher,
                        }
                    )
                elif paradigm == "mlm_cloze":
                    if qtype == "noul":
                        words = ["no", "yes"]
                    else:
                        words = [
                            level_description(q, o)
                            or render_nli_hypothesis(q, o, "{label}").replace("_", " ")
                            for o in options
                        ]
                    q_ids, end_ids = map(encode_bare, mlm_prompt(q))
                    label_toks = [
                        encode_bare(f" {w}")[:MAX_LABEL_TOKENS] for w in words
                    ]
                    if not all(label_toks):
                        raise SystemExit(
                            f"Question '{qid}': option label '{words[label_toks.index([])]}' has no tokens"
                        )
                    longest = max(len(lt) for lt in label_toks)
                    overhead = (
                        len(mlm_prefix_ids)
                        + len(q_ids)
                        + longest
                        + len(end_ids)
                        + len(mlm_suffix_ids)
                    )
                    room = state_room(qid, overhead)
                    windows = state_windows(encode_bare(st_text), room, chunk_strategy, max_windows)
                    na_ids = encode_bare("N/A")
                    compiled.append(
                        {
                            "paradigm": paradigm,
                            "qid": qid,
                            "windows": windows,
                            "n_windows": len(windows),
                            "na_ids": na_ids,
                            "q_ids": q_ids,
                            "end_ids": end_ids,
                            "label_toks": label_toks,
                            # The content-free "N/A" scores depend only on these, as native caches them.
                            "prior_key": (tuple(q_ids), tuple(end_ids), tuple(map(tuple, label_toks))),
                            "qtype": qtype,
                            "bucket": bucket,
                            "num_options": len(options),
                            "target_kind": target_kind,
                            "target": target_val,
                            "approx_len": sum(len(w) + overhead for w in windows),
                            **teacher,
                        }
                    )
                elif paradigm == "direct_classifier":
                    compiled.append(
                        {
                            "paradigm": paradigm,
                            "qid": qid,
                            "q_index": q_index,
                            "row": row_idx,
                            "windows": direct_windows,
                            "n_windows": len(direct_windows),
                            "qtype": qtype,
                            "bucket": bucket,
                            "num_options": len(options),
                            "target_kind": target_kind,
                            "target": target_val,
                            "approx_len": sum(len(w) for w in direct_windows),
                            **teacher,
                        }
                    )
        return compiled

    train_examples = build_examples(split_rows["train"])
    # Validation and calibration read gold labels only.
    val_examples = build_examples(
        [r for r in split_rows.get("val") or split_rows["train"][:32] if not is_teacher_row(r)]
    )
    cal_examples = build_examples(
        [
            r
            for r in split_rows.get("cal") or split_rows.get("val") or split_rows["train"][:32]
            if not is_teacher_row(r)
        ]
    )
    class_weights = settings["class_weights"]
    if class_weights == "auto":  # from the whole train split, never val/cal/test
        class_weights = auto_class_weights(train_examples)

    if args.smoke_test:
        train_examples = train_examples[:16]
        val_examples = val_examples[:8]
        cal_examples = cal_examples[:8]

    if not train_examples:
        raise RuntimeError("Zero valid labeled training examples matched schema")
    if not val_examples:
        raise RuntimeError("Zero valid labeled validation examples matched schema")
    n_windows = [ex["n_windows"] for ex in train_examples]
    print(
        f"[info] {chunk_strategy} at max_len {max_seq_len}: {len(n_windows)} training examples, "
        f"{sum(n_windows)} windows (up to {max(n_windows)} each)",
        file=sys.stderr,
    )

    # 8. Task-aligned loss computation (Choice CE, Multi-label BCE, Score Soft-KL + RPS, Noul CE+Brier)
    label_smoothing = float(hp.get("label_smoothing", 0.02))
    rdrop_alpha = float(hp.get("rdrop_alpha", 0.0))

    def compute_example_loss(logits: torch.Tensor, ex: dict[str, Any]) -> torch.Tensor:
        qtype = ex["qtype"]
        tk = ex["target_kind"]
        if tk == "multi_label":
            tgt = torch.tensor(ex["target"], dtype=torch.float32, device=logits.device)
            return F.binary_cross_entropy_with_logits(logits.float(), tgt)
        if qtype == "score":
            y = int(ex["target"])
            k = logits.size(-1)
            probs = F.softmax(logits.float(), dim=-1)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            idx = torch.arange(k, dtype=torch.float32, device=logits.device)
            sigma = 0.65
            soft_q = torch.softmax(-((idx - float(y)) ** 2) / (2.0 * sigma * sigma), dim=-1)
            kl = F.kl_div(log_probs, soft_q, reduction="sum")
            cdf_pred = torch.cumsum(probs, dim=-1)[:-1]
            cdf_true = (idx[:-1] >= float(y)).float()
            rps = torch.sum((cdf_pred - cdf_true) ** 2)
            return 0.5 * kl + 0.5 * rps
        if qtype == "noul":
            y_t = torch.tensor(int(ex["target"]), dtype=torch.long, device=logits.device)
            ce = F.cross_entropy(logits.float(), y_t)
            probs = F.softmax(logits.float(), dim=-1)
            onehot = F.one_hot(y_t, num_classes=logits.size(-1)).float()
            brier = torch.sum((probs - onehot) ** 2)
            return 0.8 * ce + 0.2 * brier
        y_t = torch.tensor(int(ex["target"]), dtype=torch.long, device=logits.device)
        return F.cross_entropy(
            logits.float(), y_t, label_smoothing=label_smoothing
        )

    focal_gamma = settings["focal_gamma"]

    def training_loss(logits: torch.Tensor, ex: dict[str, Any]) -> torch.Tensor:
        """The row-weighted task loss, mixed with distillation on rows with teacher probabilities."""
        return distill_loss(task_loss(logits, ex), logits, ex, distill["alpha"], distill["temp"])

    def task_loss(logits: torch.Tensor, ex: dict[str, Any]) -> torch.Tensor:
        """The task loss times the target's class weight and the focal factor (1 - p_t)**gamma.
        Validation NLL stays unweighted. Multi-label weights are BCE positive-class weights."""
        weights = class_weights.get(ex["qid"]) if class_weights else None
        if weights is None and focal_gamma <= 0.0:
            return compute_example_loss(logits, ex)
        z = logits.float()
        if ex["target_kind"] == "multi_label":
            tgt = torch.tensor(ex["target"], dtype=torch.float32, device=z.device)
            pos_w = None if weights is None else torch.tensor(weights, device=z.device)
            per = F.binary_cross_entropy_with_logits(z, tgt, pos_weight=pos_w, reduction="none")
            p = torch.sigmoid(z)
            miss = (1.0 - (p * tgt + (1.0 - p) * (1.0 - tgt))).clamp_min(1e-12)
            return (per * miss**focal_gamma).mean()
        y = int(ex["target"])
        loss = compute_example_loss(logits, ex) * (1.0 if weights is None else weights[y])
        # The clamp keeps a fractional gamma's gradient finite when p_t rounds to exactly 1.
        return loss * (1.0 - F.softmax(z, dim=-1)[y]).clamp_min(1e-12) ** focal_gamma

    def padded(seqs: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        """Right-padded token ids and their attention mask."""
        max_t = max(len(s) for s in seqs)
        ids = [s + [pad_id] * (max_t - len(s)) for s in seqs]
        mask = [[1] * len(s) + [0] * (max_t - len(s)) for s in seqs]
        return (
            torch.tensor(ids, dtype=torch.long, device=device),
            torch.tensor(mask, dtype=torch.long, device=device),
        )

    def pool_examples(
        per_window: list[torch.Tensor], batch: list[dict[str, Any]]
    ) -> list[torch.Tensor]:
        """Each example's window logits, in order, pooled as native inference pools them."""
        out: list[torch.Tensor] = []
        at = 0
        for ex in batch:
            n = ex["n_windows"]
            out.append(pool_window_logits_torch(torch.stack(per_window[at : at + n]).float()))
            at += n
        return out

    # Content-free "N/A" label scores per MLM question, reset after every optimizer step.
    na_cache: dict[Any, torch.Tensor] = {}

    def mlm_label_scores(jobs: list[tuple[list[int], dict[str, Any]]]) -> list[torch.Tensor]:
        """Each label's log-probability (summed over its tokens) after each (context, example):
        one sequence per distinct label length, all in one padded forward pass."""
        seqs: list[list[int]] = []
        spans: list[tuple[int, int]] = []  # (first [MASK] position, masks) per sequence
        at: dict[tuple[int, int], int] = {}  # (job, label length) -> first output row
        n_rows = 0
        for j, (ctx, ex) in enumerate(jobs):
            first = len(mlm_prefix_ids) + len(ctx) + len(ex["q_ids"])
            for n in sorted({len(lt) for lt in ex["label_toks"]}):
                seqs.append(
                    mlm_prefix_ids + ctx + ex["q_ids"] + [mask_id] * n + ex["end_ids"] + mlm_suffix_ids
                )
                spans.append((first, n))
                at[j, n] = n_rows
                n_rows += n
        inp, msk = padded(seqs)
        t = inp.size(1)
        rows = [i * t + first + k for i, (first, n) in enumerate(spans) for k in range(n)]
        mlm_rows[0] = torch.tensor(rows, dtype=torch.long, device=device)
        try:
            lp = F.log_softmax(model(input_ids=inp, attention_mask=msk).logits.float(), dim=-1)
        finally:
            mlm_rows[0] = None
        return [
            torch.stack(
                [
                    lp[
                        at[j, len(lt)] + torch.arange(len(lt), device=device),
                        torch.tensor(lt, dtype=torch.long, device=device),
                    ].sum()
                    for lt in ex["label_toks"]
                ]
            )
            for j, (_, ex) in enumerate(jobs)
        ]

    def forward_batch_logits(batch: list[dict[str, Any]]) -> list[torch.Tensor]:
        """Every window of every example in one forward pass, then pooled per example."""
        if paradigm == "direct_classifier":
            # Each state's windows run once for all of its questions in the batch.
            first_window: dict[int, int] = {}
            seqs: list[list[int]] = []
            for ex in batch:
                if ex["row"] not in first_window:
                    first_window[ex["row"]] = len(seqs)
                    seqs.extend(ex["windows"])
            pooled = model.pooled(*padded(seqs))
            out: list[torch.Tensor] = []
            for ex in batch:
                at = first_window[ex["row"]]
                z = model.heads[ex["q_index"]](pooled[at : at + ex["n_windows"]]).float()
                # Multi-label (choice) windows pool by elementwise max, as direct.rs does.
                multi = multi_label_flag and ex["qtype"] == "choice"
                out.append(z.max(dim=0).values if multi else pool_window_logits_torch(z))
            return out

        if paradigm == "laya_joint_decision":
            inp, msk = padded([s for ex in batch for s in ex["seqs"]])
            qts = torch.tensor(
                [ex["qtype_idx"] for ex in batch for _ in ex["seqs"]], dtype=torch.long, device=device
            )
            markers = [ex["markers"] for ex in batch for _ in ex["seqs"]]
            inner = model.base_model.model if hasattr(model, "base_model") else model
            return pool_examples(inner.forward_markers(inp, msk, qts, markers), batch)

        if paradigm == "nli_cross_encoder":
            inp, msk = padded([p for ex in batch for p in ex["pairs"]])
            raw_out = model(input_ids=inp, attention_mask=msk).logits
            per_window: list[torch.Tensor] = []
            cursor = 0
            for ex in batch:
                n_hyps = len(ex["pairs"]) // ex["n_windows"]
                for _ in range(ex["n_windows"]):
                    chunk = raw_out[cursor : cursor + n_hyps].float()
                    cursor += n_hyps
                    if ex["bare_noul"]:
                        # As native: [logsumexp of the non-entailment logits, entailment logit].
                        non_ent = torch.logsumexp(chunk[0, non_entail_indices], dim=0)
                        per_window.append(torch.stack([non_ent, chunk[0, entail_idx]]))
                    elif ex["target_kind"] == "multi_label":
                        per_window.append(chunk[:, entail_idx] - chunk[:, not_entail_idx])
                    else:
                        per_window.append(chunk[:, entail_idx])
            return pool_examples(per_window, batch)

        # mlm_cloze: window scores minus the content-free "N/A" scores (contextual calibration).
        missing = {ex["prior_key"]: ex for ex in batch if ex["prior_key"] not in na_cache}
        if missing:
            with torch.no_grad():
                priors = mlm_label_scores([(ex["na_ids"], ex) for ex in missing.values()])
            na_cache.update(zip(missing, priors))
        jobs = [(w, ex) for ex in batch for w in ex["windows"]]
        per_window = [
            s - na_cache[ex["prior_key"]] for (_, ex), s in zip(jobs, mlm_label_scores(jobs))
        ]
        return pool_examples(per_window, batch)

    # 9. Differential AdamW optimizer & cosine warmup scheduler
    lr_lora = float(hp.get("lr_lora", 1.5e-4 if mode != "full" else 2e-5))
    lr_head = float(hp.get("lr_head", 1.0e-4))
    weight_decay = float(hp.get("weight_decay", 0.01))
    no_decay = ("bias", "LayerNorm", "layer_norm", "norm")

    head_markers = ("scorer", "type_emb", "classifier", "pooler", "head", "modules_to_save")
    lora_decay, lora_nodecay, head_decay, head_nodecay = [], [], [], []
    for pname, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head_p = any(hm in pname for hm in head_markers) and "lora_" not in pname
        is_nd = any(nd in pname for nd in no_decay)
        if is_head_p and is_nd:
            head_nodecay.append(param)
        elif is_head_p:
            head_decay.append(param)
        elif is_nd:
            lora_nodecay.append(param)
        else:
            lora_decay.append(param)

    param_groups = [
        g
        for g in [
            {"params": lora_decay, "lr": lr_lora, "weight_decay": weight_decay},
            {"params": lora_nodecay, "lr": lr_lora, "weight_decay": 0.0},
            {"params": head_decay, "lr": lr_head, "weight_decay": weight_decay},
            {"params": head_nodecay, "lr": lr_head, "weight_decay": 0.0},
        ]
        if g["params"]
    ]
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98))

    batch_size = 4 if args.smoke_test else max(int(hp.get("batch_size", 16)), 1)
    grad_accum = 1 if args.smoke_test else max(int(hp.get("grad_accum", 2)), 1)
    epochs = 1 if args.smoke_test else max(int(hp.get("epochs", 5)), 1)
    steps_per_epoch = max(math.ceil(len(train_examples) / (batch_size * grad_accum)), 1)
    # The last step always runs an eval, so training never ends without a best state to export.
    total_steps = min(3, steps_per_epoch) if args.smoke_test else epochs * steps_per_epoch
    warmup_steps = max(int(total_steps * float(hp.get("warmup_ratio", 0.08))), 1)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    # Evaluation helper
    @torch.no_grad()
    def evaluate_examples(
        examples: list[dict[str, Any]],
    ) -> tuple[dict[str, float], dict[str, list[tuple[list[float], int]]]]:
        """Validation metrics and calibration samples. `nll`, which early stopping reads, is the
        unweighted training loss of the task."""
        model.eval()
        na_cache.clear()  # eval-mode priors; the training step after this recomputes its own
        losses: list[float] = []
        scored: list[tuple[list[float], dict[str, Any]]] = []

        for start_i in range(0, len(examples), batch_size):
            batch = examples[start_i : start_i + batch_size]
            with torch.autocast(
                device_type=device.type if device.type in ("cuda", "cpu") else "cpu",
                dtype=amp_dtype,
                enabled=(precision in ("bf16", "fp16") and device.type == "cuda"),
            ):
                logits_list = forward_batch_logits(batch)
            for logits, ex in zip(logits_list, batch):
                losses.append(float(compute_example_loss(logits, ex).item()))
                scored.append((logits.detach().float().cpu().tolist(), ex))

        na_cache.clear()
        metrics, buckets = validation_metrics(scored)
        return {"nll": round(sum(losses) / max(len(losses), 1), 6), **metrics}, buckets

    def length_grouped_batches(
        examples: list[dict[str, Any]], ep_seed: int
    ) -> list[list[dict[str, Any]]]:
        rng = random.Random(ep_seed)
        pool = list(examples)
        rng.shuffle(pool)
        mega = batch_size * 16
        batches: list[list[dict[str, Any]]] = []
        for i in range(0, len(pool), mega):
            # A direct classifier's questions about one state stay together to share its pass.
            window = sorted(
                pool[i : i + mega], key=lambda x: (x["approx_len"], x.get("row", 0)), reverse=True
            )
            for j in range(0, len(window), batch_size):
                batches.append(window[j : j + batch_size])
        rng.shuffle(batches)
        return batches

    def head_tensors() -> dict[str, torch.Tensor]:
        """The direct classifier's heads as `heads.{i}.weight` / `heads.{i}.bias` F32 tensors."""
        return {
            f"heads.{k}": v.detach().float().cpu().contiguous()
            for k, v in model.heads.state_dict().items()
        }

    def environment() -> dict[str, Any]:
        """The training host, and the seconds trained so far, interrupted attempts included."""
        return {
            "gpu_name": gpu_name,
            "vram_gb": vram_gb,
            "driver_version": driver_ver,
            "torch_version": torch.__version__,
            "wall_time_secs": round(time.monotonic() - t0, 2),
        }

    # What a checkpoint must share with the run that resumes it.
    identity = {
        "run_id": bundle["run_id"],
        "bundle_manifest_sha256": bundle_sha256(bundle),
        "base_header_sha256": remote_hdr_sha,
        "total_steps": total_steps,
    }
    # Where training is, and what early stopping and the reports remember. A checkpoint holds all
    # of it, so a resumed run goes on as if it had never stopped.
    progress = SimpleNamespace(
        epoch=0,
        batch_idx=0,
        global_step=0,
        best_val_nll=math.inf,
        best_val_metrics=None,
        best_step=0,
        bad_evals=0,
        val_pre_train=None,
        window_loss=0.0,  # `train_loss` since the last eval: a sum, and its batches
        window_batches=0,
        history=[],
    )
    best_state_cpu: dict[str, torch.Tensor] | None = None

    def save_resumable_checkpoint(ckpt_dir: Path, elapsed_wall_secs: float) -> None:
        tmp = ckpt_dir.with_name(ckpt_dir.name + ".tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True, exist_ok=True)
        if mode in ("lora", "dora"):
            export_model.save_pretrained(str(tmp), safe_serialization=True)
            if paradigm == "direct_classifier":
                save_file(head_tensors(), str(tmp / "direct_head.safetensors"))
        else:
            save_file(tensors_to_save(model.state_dict()), str(tmp / "model.safetensors"))
        if best_state_cpu is not None:
            save_file(best_state_cpu, str(tmp / "best_state.safetensors"))
        torch.save(
            {
                **identity,
                **vars(progress),
                "elapsed_wall_secs": elapsed_wall_secs,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "py_rng": random.getstate(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng_all": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            },
            str(tmp / "trainer_state.pt"),
        )
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)
        os.replace(tmp, ckpt_dir)
        if args.on_checkpoint_cmd:
            subprocess.run(args.on_checkpoint_cmd, shell=True, check=False)

    # A crash after training, such as while lemmata scored the model, resumes behind it.
    if args.resume and finished_run(artifacts_dir) == identity:
        print(f"Run {bundle['run_id']} is trained already: {artifacts_dir}", flush=True)
        return 0

    # Optional `--resume` from `checkpoints/last`
    last_ckpt = checkpoints_dir / "last"
    resumed = args.resume and (last_ckpt / "trainer_state.pt").exists()

    if resumed:
        # Tensors and plain values only: unpickling anything else could run code planted there.
        state_path = last_ckpt / "trainer_state.pt"
        try:
            st = torch.load(str(state_path), map_location="cpu", weights_only=True)
        except Exception as e:
            raise SystemExit(
                f"Refusing {state_path}: it does not load as tensors and plain values ({e}). "
                f"Delete {last_ckpt} to train from the start."
            ) from None
        refuse_foreign_checkpoint(st, identity, last_ckpt)
        if mode in ("lora", "dora"):
            from peft import set_peft_model_state_dict

            ad_tensors = load_file(str(last_ckpt / "adapter_model.safetensors"))
            set_peft_model_state_dict(export_model, ad_tensors)
            if paradigm == "direct_classifier":
                heads = load_file(str(last_ckpt / "direct_head.safetensors"))
                model.heads.load_state_dict({k.removeprefix("heads."): v for k, v in heads.items()})
        else:
            model.load_state_dict(load_file(str(last_ckpt / "model.safetensors")))
        progress = SimpleNamespace(**{k: st[k] for k in vars(progress)})
        if progress.best_val_nll < math.inf:
            best_state_cpu = load_file(str(last_ckpt / "best_state.safetensors"))
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        scaler.load_state_dict(st["scaler"])
        random.setstate(st["py_rng"])
        torch.set_rng_state(st["torch_rng"])
        if device.type == "cuda" and st["cuda_rng_all"]:
            torch.cuda.set_rng_state(st["cuda_rng_all"][0], device)
        t0 -= st["elapsed_wall_secs"]
        print(
            f"Resuming from {last_ckpt}: epoch {progress.epoch}, step {progress.global_step}", flush=True
        )
    elif args.resume:
        print(
            f"WARNING: --resume found no checkpoint in {last_ckpt}; training starts from scratch.",
            file=sys.stderr,
            flush=True,
        )

    eval_every = max(args.eval_steps or max(steps_per_epoch // 2, 1), 1)
    patience = max(args.patience, 1)
    batches_per_epoch = math.ceil(len(train_examples) / batch_size)
    # Only this run's evals: a new run drops what an earlier one left, and a resumed run may be on
    # a new host.
    history_path = artifacts_dir / "metrics_history.jsonl"
    history_path.write_text("".join(json.dumps(r) + "\n" for r in progress.history), encoding="utf-8")

    # `state_dict()` tensors are detached (never `requires_grad`): select by parameter name.
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}

    def snapshot_trainable_cpu() -> dict[str, torch.Tensor]:
        return tensors_to_save(
            {k: v for k, v in model.state_dict().items() if k in trainable_names or mode == "full"}
        )

    if not resumed:
        progress.val_pre_train, _ = evaluate_examples(val_examples)
        # The base model is the one to beat. A direct classifier's heads start random, so its
        # first eval always sets the best state instead, and untrained heads are never exported.
        if paradigm != "direct_classifier":
            progress.best_val_nll = progress.val_pre_train["nll"]
            progress.best_val_metrics = progress.val_pre_train
            best_state_cpu = snapshot_trainable_cpu()

    def eval_if_due() -> bool:
        """At an eval step, log the metrics and keep the best weights. True ends training."""
        nonlocal best_state_cpu
        last_step = progress.global_step >= total_steps
        if progress.global_step % eval_every != 0 and not last_step:
            return False
        val_m, _ = evaluate_examples(val_examples)
        rec = {
            "step": progress.global_step,
            "epoch": round(progress.epoch + progress.batch_idx / batches_per_epoch, 4),
            "train_loss": round(progress.window_loss / max(progress.window_batches, 1), 6),
            "lr": round(float(scheduler.get_last_lr()[0]), 8),
            **{f"val_{k}": v for k, v in val_m.items()},
        }
        progress.window_loss, progress.window_batches = 0.0, 0
        progress.history.append(rec)
        with history_path.open("a", encoding="utf-8") as hf:
            hf.write(json.dumps(rec) + "\n")
        if val_m["nll"] < progress.best_val_nll - 1e-5:
            progress.best_val_nll = val_m["nll"]
            progress.best_val_metrics = val_m
            progress.best_step = progress.global_step
            progress.bad_evals = 0
            best_state_cpu = snapshot_trainable_cpu()
        else:
            progress.bad_evals += 1
        return last_step or (progress.bad_evals >= patience and not args.smoke_test)

    # The checkpoint was saved before its step's eval, so that a Spot notice never waits for one.
    stop_early = resumed and eval_if_due()
    start_epoch, resume_batch_idx = progress.epoch, progress.batch_idx

    for epoch in range(start_epoch, epochs):
        if stop_early:
            break
        batches = length_grouped_batches(train_examples, seed + epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)

        for b_idx, batch in enumerate(batches):
            if epoch == start_epoch and b_idx < resume_batch_idx:
                continue

            with torch.autocast(
                device_type=device.type if device.type in ("cuda", "cpu") else "cpu",
                dtype=amp_dtype,
                enabled=(precision in ("bf16", "fp16") and device.type == "cuda"),
            ):
                logits_1 = forward_batch_logits(batch)
                loss_1 = torch.stack(
                    [training_loss(lg, ex) for lg, ex in zip(logits_1, batch)]
                ).mean()
                if rdrop_alpha > 0.0:
                    logits_2 = forward_batch_logits(batch)
                    loss_2 = torch.stack(
                        [training_loss(lg, ex) for lg, ex in zip(logits_2, batch)]
                    ).mean()
                    kl_terms = []
                    for l1, l2 in zip(logits_1, logits_2):
                        p1, lp1 = F.softmax(l1.float(), -1), F.log_softmax(l1.float(), -1)
                        p2, lp2 = F.softmax(l2.float(), -1), F.log_softmax(l2.float(), -1)
                        kl_terms.append(
                            0.5 * (F.kl_div(lp1, p2, reduction="sum") + F.kl_div(lp2, p1, reduction="sum"))
                        )
                    loss = 0.5 * (loss_1 + loss_2) + rdrop_alpha * torch.stack(kl_terms).mean()
                else:
                    loss = loss_1
                # An epoch's last group can hold fewer batches than `grad_accum`.
                in_group = min(grad_accum, len(batches) - b_idx + b_idx % grad_accum)
                scaled_loss = loss / in_group

            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            progress.window_loss += float(loss.detach().item())
            progress.window_batches += 1

            if (b_idx + 1) % grad_accum != 0 and b_idx + 1 != len(batches):
                continue

            if use_scaler:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            na_cache.clear()  # the weights changed: MLM recomputes its "N/A" scores once
            progress.epoch, progress.batch_idx = epoch, b_idx + 1
            progress.global_step += 1

            # Safe step-boundary Spot / SIGTERM interruption save
            if monitor.stop_event.is_set():
                env = environment()
                save_resumable_checkpoint(last_ckpt, env["wall_time_secs"])
                interrupted_manifest = {
                    "manifest_version": MANIFEST_VERSION,
                    "run_id": bundle["run_id"],
                    "status": "interrupted_resumable",
                    "interruption_reason": monitor.reason,
                    "created_by_lemmata_version": bundle.get(
                        "created_by_lemmata_version", "0.1.0"
                    ),
                    "base_model": {**bm, "remote_base_header_sha256": remote_hdr_sha},
                    "schema": bundle["schema"],
                    "dataset_provenance": {
                        "split_id": bundle.get("split_id"),
                        **split_prov,
                    },
                    "environment": env,
                }
                (artifacts_dir / "training_manifest.json").write_text(
                    json.dumps(interrupted_manifest, indent=2), encoding="utf-8"
                )
                return EXIT_SPOT_INTERRUPTED

            stop_early = eval_if_due()
            if stop_early:
                break
            model.train()

    # 10. Restore best validation checkpoint & fit post-training temperature scaling on `cal`
    model.load_state_dict(best_state_cpu, strict=False)

    _, cal_buckets = evaluate_examples(cal_examples)
    cal_cfg, cal_summary = fit_temperature_buckets(
        cal_buckets, repo_id, "cal_split" if "cal" in split_rows else "val_split"
    )

    # From here on, this run's files replace what an earlier run left in the directory.
    clear_exported_model(artifacts_dir)
    n_exact_u, n_norm_u = write_trained_inputs_filter(
        artifacts_dir / TRAINED_INPUTS, all_exact, all_norm
    )
    cal_out_path = artifacts_dir / "lemmata_calibration.json"
    cal_out_path.write_text(json.dumps(cal_cfg, indent=2), encoding="utf-8")
    cal_sha = sha256_file(cal_out_path)

    # 11. Export PEFT adapter (or full merged model) + `training_manifest.json`
    adapter_sha: str | None = None
    merged_hdr_sha: str | None = None
    adapter_bytes: int | None = None

    def copy_sanitized_model_configs(src_dir: Path, dst_dir: Path) -> None:
        for cfg_name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
            src = src_dir / cfg_name
            if src.is_file():
                shutil.copy2(src, dst_dir / cfg_name)
        rl_src = src_dir / "rl_agent_config.json"
        if rl_src.is_file():
            rl_obj = json.loads(rl_src.read_text(encoding="utf-8"))
            if isinstance(rl_obj, dict):
                rl_obj.pop("temperature", None)
                rl_obj.pop("temperature_by_options", None)
            (dst_dir / "rl_agent_config.json").write_text(
                json.dumps(rl_obj, indent=2), encoding="utf-8"
            )
        for sub_n in ("encoder", "tokenizer"):
            if (src_dir / sub_n).is_dir():
                shutil.copytree(src_dir / sub_n, dst_dir / sub_n, dirs_exist_ok=True)

    if mode in ("lora", "dora"):
        export_model.save_pretrained(str(artifacts_dir), safe_serialization=True)
        ad_st = artifacts_dir / "adapter_model.safetensors"
        adapter_sha = sha256_file(ad_st)
        adapter_bytes = ad_st.stat().st_size
        if args.merge_full:
            merged_model = export_model.merge_and_unload()
            merged_st = artifacts_dir / "model.safetensors"
            save_file(tensors_to_save(merged_model.state_dict()), str(merged_st))
            merged_hdr_sha = safetensors_header_sha256(merged_st)
            copy_sanitized_model_configs(base_dir, artifacts_dir)
    else:
        merged_st = artifacts_dir / "model.safetensors"
        save_file(tensors_to_save(export_model.state_dict()), str(merged_st))
        merged_hdr_sha = safetensors_header_sha256(merged_st)
        copy_sanitized_model_configs(base_dir, artifacts_dir)

    direct_head_sha: str | None = None
    if paradigm == "direct_classifier":
        head_st = artifacts_dir / "direct_head.safetensors"
        save_file(head_tensors(), str(head_st))
        direct_head_sha = sha256_file(head_st)
        head_cfg = {
            "paradigm": paradigm,
            "pooling": "mean",
            "hidden_size": int(model.config.hidden_size),
            "model_type": model_type_of(base_dir),
            "multi_label": multi_label_flag,
            "schema_sha256": bundle["schema"]["schema_sha256"],
            "questions": [
                {"id": qid, "type": q["type"].lower(), "options": render_options(q)}
                for qid, q in schema.items()
            ],
        }
        (artifacts_dir / "lemmata_head_config.json").write_text(
            json.dumps(head_cfg, indent=2), encoding="utf-8"
        )

    env = environment()
    teacher_rows = [r for r in split_rows["train"] if is_teacher_row(r)]
    final_manifest = {
        "manifest_version": MANIFEST_VERSION,
        "run_id": bundle["run_id"],
        "status": "completed",
        "trained_as": identity,
        "created_by_lemmata_version": bundle.get("created_by_lemmata_version", "0.1.0"),
        "git_commit": bundle.get("git_commit"),
        "base_model": {
            "checkpoint_slug": bm["checkpoint_slug"],
            "repo_id": repo_id,
            "hf_revision": bm.get("hf_revision"),
            "paradigm": paradigm,
            "local_base_header_sha256": bm.get("local_base_header_sha256"),
            "remote_base_header_sha256": remote_hdr_sha,
            "max_len": max_seq_len,
            "head_max_len": head_max_len,
        },
        "schema": bundle["schema"],
        "dataset_provenance": {
            "split_id": bundle.get("split_id"),
            **split_prov,
            "locked_test_guard": {
                "expected_test_file_sha256": bundle.get("expected_test_file_sha256"),
                "trained_inputs_filter_file": TRAINED_INPUTS,
                "trained_unique_exact_hashes": n_exact_u,
                "trained_unique_norm_hashes": n_norm_u,
            },
        },
        "method": {
            **method_cfg,
            "target_modules": target_modules,
            "modules_to_save": modules_to_save,
        },
        "hyperparameters": {
            **hp,
            "grad_checkpointing": gc_mode,
            "class_weights": settings["class_weights_spec"],
            "focal_gamma": focal_gamma,
            "distill_alpha": distill["alpha"],
            "distill_temp": distill["temp"],
            "teacher_weight": distill["teacher_weight"],
            "effective_batch_size": batch_size * grad_accum,
            "precision": precision,
            "attn_implementation": getattr(hf_encoder.config, "_attn_implementation", None)
            or "eager",
            "early_stopping_metric": "val_nll",
        },
        "chunking": settings["chunking"],
        "class_weights": {
            qid: dict(zip(option_labels(schema[qid]), weights))
            for qid, weights in (class_weights or {}).items()
        }
        or None,
        "focal_gamma": focal_gamma,
        "distillation": {
            **distill,
            "gold_rows": len(split_rows["train"]) - len(teacher_rows),
            "teacher_rows": len(teacher_rows),
            "teacher_soft_rows": sum(1 for r in teacher_rows if row_metadata(r).get("teacher_probs")),
        },
        "grad_checkpointing": grad_checkpointing,
        "preprocessor": bundle.get("preprocessor"),
        "results": {
            "best_step": progress.best_step,
            "val_pre_train": progress.val_pre_train,
            "val_best_raw": progress.best_val_metrics,
            "cal_post_temp": cal_summary,
        },
        "environment": env,
        "artifacts": {
            "adapter_safetensors_sha256": adapter_sha,
            "merged_safetensors_header_sha256": merged_hdr_sha,
            "adapter_bytes": adapter_bytes,
            "direct_head_sha256": direct_head_sha,
            "calibration_sha256": cal_sha,
        },
    }
    (artifacts_dir / "training_manifest.json").write_text(
        json.dumps(final_manifest, indent=2), encoding="utf-8"
    )
    print(
        f"Completed fine-tuning run {bundle['run_id']} in {env['wall_time_secs']:.1f}s -> {artifacts_dir}"
    )
    return 0


# ---------------------------------------------------------------------------
# Self-Tests of Whole Training Runs (random two-layer models on the CPU, no network)
# ---------------------------------------------------------------------------


class StopAtStep:
    """Stands in for `InterruptionMonitor`: an interruption at one optimizer step (0: never)."""

    reason = "self-test"

    def __init__(self, step: int) -> None:
        self.steps_left = step
        self.stop_event = self

    def is_set(self) -> bool:
        self.steps_left -= 1
        return self.steps_left == 0


def write_tiny_base(base: Path, paradigm: str) -> None:
    """A random checkpoint `paradigm` can train: a two-layer ModernBERT with an NLI, MLM, or Laya
    decision head, and a word-level tokenizer."""
    # PEFT asks the Hub about the base model when it saves an adapter.
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import (
        AutoModel,
        ModernBertConfig,
        ModernBertForMaskedLM,
        ModernBertForSequenceClassification,
        PreTrainedTokenizerFast,
    )

    torch.set_num_threads(1)
    torch.manual_seed(0)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "billing", "money", "support", "bugs"]
    vocab += [f"w{i}" for i in range(40)]
    words = Tokenizer(models.WordLevel({w: i for i, w in enumerate(vocab)}, unk_token="[UNK]"))
    words.pre_tokenizer = pre_tokenizers.Whitespace()
    words.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    d = 32
    cfg = ModernBertConfig(
        vocab_size=len(vocab), hidden_size=d, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, max_position_embeddings=128, initializer_range=0.2, pad_token_id=0,
        bos_token_id=2, cls_token_id=2, eos_token_id=3, sep_token_id=3,
        id2label={0: "entailment", 1: "not_entailment"},
        label2id={"entailment": 0, "not_entailment": 1},
    )
    laya = paradigm == "laya_joint_decision"
    if laya:
        nn = torch.nn
        parts = {
            "encoder": AutoModel.from_config(cfg),
            "type_emb": nn.Embedding(3, d),
            "head.layers.0": nn.TransformerEncoderLayer(d, 1, 4 * d, batch_first=True, norm_first=True),
            "scorer": nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1)),
        }
        cfg.save_pretrained(base / "encoder")
        save_file(
            {f"{part}.{k}": v for part, m in parts.items() for k, v in m.state_dict().items()},
            str(base / "model.safetensors"),
        )
        agent = {"head_layers": 1, "max_len": 128, "head_max_len": 64, "temperature": 3.0}
        (base / "rl_agent_config.json").write_text(json.dumps(agent), encoding="utf-8")
        (base / "config.json").write_text('{"model_type": "laya"}', encoding="utf-8")
    else:
        head = ModernBertForMaskedLM if paradigm == "mlm_cloze" else ModernBertForSequenceClassification
        head(cfg).save_pretrained(base)
    PreTrainedTokenizerFast(
        tokenizer_object=words, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]",
        sep_token="[SEP]", mask_token="[MASK]",
    ).save_pretrained(base / "tokenizer" if laya else base)


def write_tiny_bundle(
    bundle: Path, paradigm: str, mode: str = "lora", schema: dict[str, Any] | None = None, **hyper: Any
) -> None:
    """A bundle as `finetune prepare` writes it. With the default two-option question, the val and
    cal labels contradict the train labels, so the longer it trains, the worse val gets."""
    team = {"type": "choice", "instructions": "Team", "criteria": {"billing": "money", "support": "bugs"}}
    schema = schema or {"team": team}
    (bundle / "data").mkdir(parents=True)
    splits = {}
    for name, n, shift in (("train", 22, 0), ("val", 8, 1), ("cal", 8, 1)):
        rows = [
            {
                "state": f"w{i % 2} w{2 + i} w{9 + i}",
                "ground_truth": {
                    qid: option_labels(q)[(i + shift) % len(option_labels(q))] for qid, q in schema.items()
                },
            }
            for i in range(n)
        ]
        path = bundle / "data" / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        splits[name] = {"rel_path": f"data/{name}.jsonl", "file_sha256": sha256_file(path)}
    manifest = {
        "created_by_lemmata_version": "self-test",
        "base_model": {"checkpoint_slug": "tiny", "repo_id": "self-test/tiny", "paradigm": paradigm},
        "schema": {"schema_sha256": sha256_bytes(json.dumps(schema).encode("utf-8"))},
        "splits": splits,
        "method": {
            "mode": mode, "r": 4, "lora_alpha": 8, "lora_dropout": 0.1,
            "target_modules": DIRECT_LORA_TARGETS["modernbert"],
        },
        "hyperparameters": {
            "epochs": 4, "batch_size": 4, "grad_accum": 4, "lr_lora": 0.01, "lr_head": 0.01,
            "neftune_alpha": 0.2, **hyper,
        },
    }
    manifest["run_id"] = "ft_" + sha256_bytes(json.dumps(manifest).encode("utf-8"))[:8]
    (bundle / "bundle_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (bundle / "schema.json").write_text(json.dumps(schema), encoding="utf-8")


def train_tiny(base: Path, bundle: Path, out: Path, *flags: str, stop_at: int = 0) -> int:
    """`run_training` on the CPU, interrupted at optimizer step `stop_at`."""
    argv = ["--cpu", "--local-base-dir", str(base), "--bundle-dir", str(bundle)]
    argv += ["--artifacts-dir", str(out / "artifacts"), "--checkpoints-dir", str(out / "checkpoints")]
    return run_training(build_arg_parser().parse_args([*argv, *flags]), StopAtStep(stop_at))


def read_manifest(out: Path) -> dict[str, Any]:
    return json.loads((out / "artifacts" / "training_manifest.json").read_text(encoding="utf-8"))


def self_test_resume() -> int:
    """An interrupted and resumed run equals one that never stopped, and a checkpoint resumes only
    the run that saved it."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        base, bundle = root / "base", root / "bundle"
        write_tiny_base(base, "nli_cross_encoder")
        write_tiny_bundle(bundle, "nli_cross_encoder")
        flags = ("--eval-steps", "2", "--patience", "3")

        def outcome(out: Path) -> dict[str, Any]:
            art = out / "artifacts"
            return {
                "history": (art / "metrics_history.jsonl").read_text(encoding="utf-8").splitlines(),
                "results": read_manifest(out)["results"],
                "adapter": sha256_file(art / "adapter_model.safetensors"),
            }

        assert train_tiny(base, bundle, root / "whole", *flags) == 0
        whole = outcome(root / "whole")
        # Every eval is worse than the base model, so the export is the base model, and the third
        # bad eval ends the run at step 6 of 8.
        assert whole["results"]["best_step"] == 0, whole
        assert [json.loads(r)["step"] for r in whole["history"]] == [2, 4, 6], whole

        # The end of an epoch with its eval due, the middle of one, and the last eval due.
        for stop_at in (4, 5, 6):
            out = root / f"stop{stop_at}"
            assert train_tiny(base, bundle, out, *flags, stop_at=stop_at) == EXIT_SPOT_INTERRUPTED
            assert read_manifest(out)["status"] == "interrupted_resumable"
            stopped_after = read_manifest(out)["environment"]["wall_time_secs"]
            if stop_at == 5:
                shutil.copytree(out, root / "saved")
            assert train_tiny(base, bundle, out, "--resume", *flags) == 0
            assert outcome(out) == whole, f"stopped at {stop_at}: {outcome(out)} is not {whole}"
            assert read_manifest(out)["environment"]["wall_time_secs"] > stopped_after > 0
            # Once more, as after a crash behind the training: nothing is trained again.
            done = read_manifest(out)
            assert train_tiny(base, bundle, out, "--resume", *flags) == 0
            assert (read_manifest(out), outcome(out)) == (done, whole)

        saved = root / "saved"
        state_path = saved / "checkpoints" / "last" / "trainer_state.pt"

        def refused(other: Path, *reasons: str) -> None:
            try:
                train_tiny(base, other, saved, "--resume", *flags)
            except SystemExit as e:
                assert all(r in str(e) for r in (*reasons, "delete")), e
                return
            raise AssertionError(f"resumed a checkpoint that must be refused for {reasons}")

        import torch

        manifest = json.loads((bundle / "bundle_manifest.json").read_text(encoding="utf-8"))
        write_tiny_bundle(root / "other_run", "nli_cross_encoder", epochs=5)
        other_id = json.loads((root / "other_run" / "bundle_manifest.json").read_text("utf-8"))["run_id"]
        refused(root / "other_run", manifest["run_id"], other_id)

        # The run id does not cover the schema or the val and cal splits. The bundle's hash does.
        shutil.copytree(bundle, root / "other_schema")
        other = {**manifest, "schema": {"schema_sha256": "0" * 64}}
        (root / "other_schema" / "bundle_manifest.json").write_text(json.dumps(other), encoding="utf-8")
        refused(root / "other_schema", "bundle_manifest_sha256")

        # A new host may prepare the bundle with a newer lemmata and with no local base model.
        shutil.copytree(bundle, root / "new_host")
        other = {
            **manifest,
            "created_by_lemmata_version": "newer",
            "base_model": {**manifest["base_model"], "local_base_header_sha256": "0" * 64},
        }
        (root / "new_host" / "bundle_manifest.json").write_text(json.dumps(other), encoding="utf-8")
        state = torch.load(state_path, weights_only=True)
        torch.save({**state, "elapsed_wall_secs": 1000.0}, state_path)
        assert train_tiny(base, root / "new_host", saved, "--resume", *flags) == 0
        assert outcome(saved) == whole
        assert read_manifest(saved)["environment"]["wall_time_secs"] > 1000.0

        # A checkpoint of lemmata 0.1.5 does not name its run. The run behind it is not finished.
        (saved / "artifacts" / "training_manifest.json").unlink()
        old_keys = ("epoch", "batch_idx", "global_step", "best_val_nll", "optimizer", "scheduler")
        old_keys += ("scaler", "py_rng", "torch_rng")
        torch.save({k: state[k] for k in old_keys}, state_path)
        refused(bundle, "0.1.5")

        # A direct classifier's heads start random, so they are never the baseline to beat.
        write_tiny_bundle(root / "direct_bundle", "direct_classifier")
        assert train_tiny(base, root / "direct_bundle", root / "direct", *flags) == 0
        assert read_manifest(root / "direct")["results"]["best_step"] > 0
    print("Resume self-test OK: resumed runs equal the whole run, and other checkpoints are refused")
    return 0


def self_test_stale_cleanup() -> int:
    """Whatever ran in a directory before, it holds the last run's files, as a new one does."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        runs = [
            ("nli_cross_encoder", "lora", ("--merge-full",)),
            ("direct_classifier", "full", ()),
            ("laya_joint_decision", "lora", ("--merge-full",)),
            ("direct_classifier", "lora", ()),
            ("mlm_cloze", "full", ()),  # its decoder is tied to the embeddings
            ("nli_cross_encoder", "lora", ()),
        ]

        def model_files(out: Path) -> dict[str, str]:
            """Every exported file and its hash. PEFT's README.md, which a user may edit, stays."""
            art = out / "artifacts"
            return {
                str(p.relative_to(art)): sha256_file(p)
                for p in sorted(art.rglob("*"))
                if p.is_file() and p.name not in ("README.md", "training_manifest.json", "lemmata_calibration.json")
            }

        for i, (paradigm, mode, flags) in enumerate(runs):
            # A direct classifier trains the encoder of the NLI checkpoint.
            family = "nli_cross_encoder" if paradigm == "direct_classifier" else paradigm
            base, bundle = root / family, root / f"bundle{i}"
            if not base.exists():
                write_tiny_base(base, family)
            write_tiny_bundle(bundle, paradigm, mode, epochs=1)
            for out in (root / f"new{i}", root / "reused"):
                assert train_tiny(base, bundle, out, *flags) == 0
            new, reused = model_files(root / f"new{i}"), model_files(root / "reused")
            assert new == reused, (
                f"after {paradigm} {mode}: stale {sorted(set(reused) - set(new))}, "
                f"different {sorted(k for k in new if reused.get(k) != new[k])}"
            )

        # The export replaces model files, so a directory that holds another model is refused.
        foreign = root / "foreign"
        shutil.copytree(base, foreign / "artifacts")
        try:
            train_tiny(base, bundle, foreign)
        except SystemExit as e:
            assert "--artifacts-dir" in str(e), e
        else:
            raise AssertionError("replaced a model that no fine-tune wrote")
        weights = "model.safetensors"
        assert sha256_file(foreign / "artifacts" / weights) == sha256_file(base / weights)
    print(f"Stale-artifact self-test OK: {len(runs)} runs in one directory each left only their own files")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    script_dir = Path(__file__).resolve().parent
    default_artifacts = script_dir.parent / "artifacts"
    default_ckpts = script_dir.parent / "checkpoints"
    p = argparse.ArgumentParser(
        description="Self-bootstrapping Lemmata System 1 GPU fine-tuning runner"
    )
    p.add_argument("--bundle-dir", default=str(script_dir), help="Path to bundle directory")
    p.add_argument(
        "--artifacts-dir", default=str(default_artifacts), help="Output directory for artifacts"
    )
    p.add_argument(
        "--checkpoints-dir",
        default=str(default_ckpts),
        help="Directory for resumable Spot/SIGTERM checkpoints",
    )
    p.add_argument("--local-base-dir", default=None, help="Optional local base checkpoint path")
    p.add_argument("--resume", action="store_true", help="Resume from checkpoints/last")
    p.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast 3-step smoke test on tiny slice to validate pipeline",
    )
    p.add_argument(
        "--dry-validate",
        action="store_true",
        help="Validate bundle digests, schema options, and leakage filter using Python stdlib only",
    )
    p.add_argument("--cpu", action="store_true", help="Force CPU execution")
    p.add_argument(
        "--max-len",
        type=int,
        default=None,
        help="Sequence length (default: the bundle's base_model.max_len), capped at the model's positions",
    )
    p.add_argument(
        "--head-max-len",
        type=int,
        default=None,
        help="Laya option-head token budget (default: the bundle's base_model.head_max_len)",
    )
    p.add_argument(
        "--chunk-strategy",
        choices=CHUNK_STRATEGIES,
        default=None,
        help="How long states become windows, as at inference (default: the bundle's chunking)",
    )
    p.add_argument(
        "--max-windows",
        type=int,
        default=None,
        help="Most sliding windows per state, 0 for no limit (default: the bundle's chunking)",
    )
    p.add_argument(
        "--class-weights",
        default=None,
        help='auto (inverse-sqrt on train), none, or JSON {"question_id": {"option": weight}} '
        "(default: the bundle's)",
    )
    p.add_argument(
        "--focal-gamma",
        type=float,
        default=None,
        help="Focal loss gamma; 0 turns it off (default: the bundle's, else 0)",
    )
    p.add_argument(
        "--distill-alpha",
        type=float,
        default=None,
        help="Weight of the task loss against the teacher's soft targets on rows with teacher "
        "probabilities, 0 to 1 (default: the bundle's, else 0.5)",
    )
    p.add_argument(
        "--distill-temp",
        type=float,
        default=None,
        help="Distillation temperature, > 0 (default: the bundle's, else 2.0)",
    )
    p.add_argument(
        "--teacher-weight",
        type=float,
        default=None,
        help="Loss weight of a teacher-labelled row, times its teacher confidence, 0 to 1 "
        "(default: the bundle's, else 0.7)",
    )
    p.add_argument(
        "--grad-checkpointing",
        choices=("auto", "on", "off"),
        default=None,
        help="Activation checkpointing (default: the bundle's; auto = on past 1024 tokens or on a <=24 GB GPU)",
    )
    p.add_argument(
        "--check-cuda",
        action="store_true",
        help="Check that PyTorch can use the first CUDA GPU, then exit",
    )
    p.add_argument("--merge-full", action="store_true", help="Also emit merged model.safetensors")
    p.add_argument("--eval-steps", type=int, default=0, help="Validation interval in steps")
    p.add_argument("--patience", type=int, default=3, help="Early stopping patience on val_nll")
    p.add_argument(
        "--on-checkpoint-cmd",
        default=None,
        help="Optional shell command run after saving a resumable checkpoint",
    )
    p.add_argument(
        "--self-test-chunking",
        nargs="?",
        const="",
        default=None,
        metavar="FIXTURE",
        help="Check the chunking rules against tests/fixtures/chunking_parity.json (or FIXTURE), then exit",
    )
    p.add_argument(
        "--self-test-distill",
        action="store_true",
        help="Check the teacher-row weights and the distillation loss, then exit",
    )
    p.add_argument(
        "--self-test-resume",
        action="store_true",
        help="Check on tiny CPU runs that --resume continues only its own run, as if it never stopped, then exit",
    )
    p.add_argument(
        "--self-test-stale-cleanup",
        action="store_true",
        help="Check on tiny CPU runs that a reused directory keeps no earlier run's files, then exit",
    )
    return p


def nvidia_driver_version() -> str:
    """The NVIDIA driver version from `nvidia-smi`, or "n/a" when it cannot be read."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return "n/a"
    return out.strip().splitlines()[0].strip() if out.strip() else "n/a"


def check_cuda() -> int:
    """Allocate on the first CUDA GPU and report it (`lemmata gpu setup` runs this)."""
    import torch

    if not torch.cuda.is_available():
        print(f"PyTorch {torch.__version__} sees no CUDA GPU.", file=sys.stderr)
        return 1
    total = torch.ones(1024, device="cuda:0").sum().item()
    print(
        f"PyTorch {torch.__version__} (CUDA {torch.version.cuda}) runs on "
        f"{torch.cuda.get_device_name(0)}, driver {nvidia_driver_version()} (sum {total:.0f})"
    )
    return 0 if total == 1024 else 1


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    self_tests: list[Any] = []
    if args.self_test_chunking is not None:
        self_tests.append(lambda: self_test_chunking(args.self_test_chunking))
    if args.self_test_distill:
        self_tests.append(self_test_distill)
    if args.self_test_resume:
        self_tests.append(self_test_resume)
    if args.self_test_stale_cleanup:
        self_tests.append(self_test_stale_cleanup)
    if self_tests:
        return max([check() for check in self_tests])
    if args.check_cuda:
        return check_cuda()
    if args.dry_validate:
        out_art = Path(args.artifacts_dir) if args.artifacts_dir else None
        return run_dry_validate(Path(args.bundle_dir), out_art, args)
    return run_training(args)


if __name__ == "__main__":
    sys.exit(main())
