#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.15"  # torch 2.13 crashes on 3.15 while it loads weights
# dependencies = [
#   "torch>=2.13.0,<3",
#   "transformers>=5.27.1,<6",
#   "peft>=0.22.0,<1",
#   "safetensors>=0.8.0",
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
pairwise NLI cross-encoders (ModernBERT-zeroshot, ModernBERT-NLI, DeBERTa-v3, the
BERT family), and masked-LM verbalizer encoders (EuroBERT, NeoBERT) with 100% sequence and
tensor parity with `lemmata`'s Rust/Candle inference engine.
"""

from __future__ import annotations

import os
import sys

# Nothing here is imported from this folder, so a json.py that came with somebody's data never runs.
sys.path[:] = [p for p in sys.path if p != os.path.dirname(os.path.realpath(__file__))]
# A `python -c`, as multiprocessing starts for its helper, would also import from the current folder.
# The command of --on-checkpoint-cmd gets the user's own value.
USER_SAFE_PATH = os.environ.get("PYTHONSAFEPATH", "")
os.environ["PYTHONSAFEPATH"] = "1"

import argparse
from array import array
import atexit
import bisect
import contextlib
import ctypes
import hashlib
import io
import json
import math
import queue
import random
import shutil
import signal
import struct
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

# transformers fetches precompiled kernels from the Hub and runs them, and lemmata runs no code
# from the Hub (a base whose config asks for some is refused: `refuse_hub_code`).
# USE_HUB_KERNELS=YES turns the default ones back on.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
# An operation that PyTorch lacks on an Apple GPU runs on the CPU instead of failing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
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
    "bert": ["query", "key", "value", "dense"],
    "roberta": ["query", "key", "value", "dense"],
    "xlm-roberta": ["query", "key", "value", "dense"],
    "electra": ["query", "key", "value", "dense"],
    "distilbert": ["q_lin", "k_lin", "v_lin", "out_lin", "lin1", "lin2"],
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
    base = extract_state_text(row)
    texts = {base}
    if "state" in row and isinstance(row["state"], (dict, list)):
        ordered = json.loads(json.dumps(row["state"], sort_keys=True))
        texts.add(extract_state_text({"state": ordered}))
    return texts


def dedup_sorted_u64(values: array) -> array:
    """Sort and deduplicate an `array('Q')` with minimal RAM (uses torch when available)."""
    if not values:
        return array("Q")
    try:
        import torch

        # Flipping bit 63 maps unsigned uint64 [0, 2^64-1] monotonically onto signed int64.
        sign_bit = -1 << 63
        t = torch.frombuffer(values, dtype=torch.int64).clone()
        t.bitwise_xor_(sign_bit)
        u = torch.unique(t, sorted=True)
        u.bitwise_xor_(sign_bit)
        out = array("Q")
        out.frombytes(memoryview(u.numpy()).cast("B"))
        return out
    except Exception:
        return array("Q", sorted(set(values)))


def compute_split_merkle_and_hashes(
    path: Path,
) -> tuple[int, str, str, set[int], set[int], list[dict[str, Any]]]:
    file_hash = hashlib.sha256()
    rows: list[dict[str, Any]] = []
    exact_u64: set[int] = set()
    norm_u64: set[int] = set()
    row_state_digests: list[bytes] = []

    with path.open("rb") as f:
        for line_no, raw in enumerate(f, start=1):
            file_hash.update(raw)
            stripped = raw.decode("utf-8").strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            for text in leakage_texts(obj):
                exact_u64.add(sha256_u64_le(text))
                if norm_text := normalize_state_text(text):
                    norm_u64.add(sha256_u64_le(norm_text))
            row_state_digests.append(hashlib.sha256(extract_state_text(obj).encode("utf-8")).digest())
            rows.append(obj)

    row_state_digests.sort()
    merkle_hash = hashlib.sha256()
    for i, d in enumerate(row_state_digests):
        if i:
            merkle_hash.update(b"\n")
        merkle_hash.update(d.hex().encode("ascii"))
    return len(rows), file_hash.hexdigest(), merkle_hash.hexdigest(), exact_u64, norm_u64, rows


def write_trained_inputs_filter(
    out_path: Path, exact_hashes: Any, norm_hashes: Any
) -> tuple[int, int]:
    if isinstance(exact_hashes, array) and exact_hashes.typecode == "Q":
        exact_arr = exact_hashes
    else:
        exact_arr = array("Q", sorted(exact_hashes))
    if isinstance(norm_hashes, array) and norm_hashes.typecode == "Q":
        norm_arr = norm_hashes
    else:
        norm_arr = array("Q", sorted(norm_hashes))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".bin.tmp")
    with tmp.open("wb") as f:
        f.write(FILTER_MAGIC)
        f.write(struct.pack("<QQ", len(exact_arr), len(norm_arr)))
        if sys.byteorder == "little":
            f.write(memoryview(exact_arr))
            f.write(memoryview(norm_arr))
        else:
            for val in exact_arr:
                f.write(struct.pack("<Q", val))
            for val in norm_arr:
                f.write(struct.pack("<Q", val))
    os.replace(tmp, out_path)
    return len(exact_arr), len(norm_arr)


class IndexedSplit:
    """Compact on-disk byte-offset index of one JSONL split (rows never stay in RAM)."""

    def __init__(
        self,
        path: Path,
        row_offsets: array,
        row_lengths: array,
        n_rows: int,
        file_sha256: str,
        state_merkle_sha256: str,
        gold_rows: int,
        teacher_rows: int,
        teacher_soft_rows: int,
    ) -> None:
        self.path = path
        self.row_offsets = row_offsets
        self.row_lengths = row_lengths
        self.n_rows = n_rows
        self.file_sha256 = file_sha256
        self.state_merkle_sha256 = state_merkle_sha256
        self.gold_rows = gold_rows
        self.teacher_rows = teacher_rows
        self.teacher_soft_rows = teacher_soft_rows
        self._fd: int | None = None
        self._lock = threading.Lock()
        self._use_pread = hasattr(os, "pread")

    def open_fd(self) -> int:
        fd = self._fd
        if fd is not None:
            return fd
        with self._lock:
            if self._fd is None:
                self._fd = os.open(self.path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
            return self._fd

    def read_row(self, row_idx: int) -> dict[str, Any]:
        fd = self.open_fd()
        length = self.row_lengths[row_idx]
        offset = self.row_offsets[row_idx]
        if self._use_pread:
            raw = os.pread(fd, length, offset)
        else:
            with self._lock:
                os.lseek(fd, offset, os.SEEK_SET)
                chunks: list[bytes] = []
                rem = length
                while rem > 0:
                    chunk = os.read(fd, rem)
                    if not chunk:
                        break
                    chunks.append(chunk)
                    rem -= len(chunk)
                raw = b"".join(chunks)
        return json.loads(raw.decode("utf-8"))

    def close(self) -> None:
        with self._lock:
            if self._fd is not None:
                with contextlib.suppress(OSError):
                    os.close(self._fd)
                self._fd = None


class ExampleStore:
    """Columnar C-array index of training/validation examples pointing into an `IndexedSplit`."""

    def __init__(
        self,
        split: IndexedSplit,
        schema_items: list[tuple[str, dict[str, Any]]],
        ex_row_idx: array,
        ex_q_idx: array,
        ex_approx_len: array,
        ex_target: array,
        ex_weight: array,
        ex_has_soft: bytearray,
        ex_row_key: array,
    ) -> None:
        self.split = split
        self.schema_items = schema_items
        self.ex_row_idx = ex_row_idx
        self.ex_q_idx = ex_q_idx
        self.ex_approx_len = ex_approx_len
        self.ex_target = ex_target
        self.ex_weight = ex_weight
        self.ex_has_soft = ex_has_soft
        self.ex_row_key = ex_row_key

    def __len__(self) -> int:
        return len(self.ex_row_idx)

    def slice_prefix(self, n: int) -> ExampleStore:
        n = min(n, len(self))
        return ExampleStore(
            self.split,
            self.schema_items,
            self.ex_row_idx[:n],
            self.ex_q_idx[:n],
            self.ex_approx_len[:n],
            self.ex_target[:n],
            self.ex_weight[:n],
            self.ex_has_soft[:n],
            self.ex_row_key[:n],
        )

    def filter_indices(self, keep: list[int]) -> ExampleStore:
        return ExampleStore(
            self.split,
            self.schema_items,
            array("I", (self.ex_row_idx[i] for i in keep)),
            array("H", (self.ex_q_idx[i] for i in keep)),
            array("I", (self.ex_approx_len[i] for i in keep)),
            array("i", (self.ex_target[i] for i in keep)),
            array("f", (self.ex_weight[i] for i in keep)),
            bytearray(self.ex_has_soft[i] for i in keep),
            array("Q", (self.ex_row_key[i] for i in keep)),
        )

    def subset_rows_mask(self, keep_mask: bytearray) -> ExampleStore:
        """Filter examples by a compact `bytearray(self.split.n_rows)` row mask."""
        ex_row_idx = array("I")
        ex_q_idx = array("H")
        ex_approx_len = array("I")
        ex_target = array("i")
        ex_weight = array("f")
        ex_has_soft = bytearray()
        ex_row_key = array("Q")
        src_row = self.ex_row_idx
        src_q = self.ex_q_idx
        src_len = self.ex_approx_len
        src_tgt = self.ex_target
        src_w = self.ex_weight
        src_soft = self.ex_has_soft
        src_key = self.ex_row_key
        for i, r in enumerate(src_row):
            if keep_mask[r]:
                ex_row_idx.append(r)
                ex_q_idx.append(src_q[i])
                ex_approx_len.append(src_len[i])
                ex_target.append(src_tgt[i])
                ex_weight.append(src_w[i])
                ex_has_soft.append(src_soft[i])
                ex_row_key.append(src_key[i])
        return ExampleStore(
            self.split,
            self.schema_items,
            ex_row_idx,
            ex_q_idx,
            ex_approx_len,
            ex_target,
            ex_weight,
            ex_has_soft,
            ex_row_key,
        )

    def subset_rows(self, keep_row_indices: list[int] | bytearray) -> ExampleStore:
        if isinstance(keep_row_indices, bytearray):
            return self.subset_rows_mask(keep_row_indices)
        mask = bytearray(self.split.n_rows)
        for r in keep_row_indices:
            mask[r] = 1
        return self.subset_rows_mask(mask)


def parse_max_train_rows(raw: str) -> tuple[str, int | float, str]:
    """Parse `--max-train-rows` (`50000` or `10%`), matching Rust `MaxTrainRows::parse`."""
    s = str(raw).strip()
    if not s:
        raise SystemExit("--max-train-rows cannot be empty; pass a positive integer or percentage like 10%")
    if s.endswith("%"):
        try:
            pct = float(s[:-1].strip())
        except ValueError:
            raise SystemExit(f"--max-train-rows percentage must be in (0, 100], not {raw!r}") from None
        if not (math.isfinite(pct) and 0.0 < pct <= 100.0):
            raise SystemExit(f"--max-train-rows percentage must be in (0, 100], not {raw!r}")
        canon = f"{round(pct)}%" if abs(pct - round(pct)) < 1e-9 else f"{pct}%"
        return ("percent", pct, canon)
    try:
        cnt = int(s)
    except ValueError:
        raise SystemExit(
            f"--max-train-rows must be a positive integer or percentage like 10%, not {raw!r}"
        ) from None
    if cnt < 1:
        raise SystemExit(f"--max-train-rows must be >= 1, not {raw!r}")
    return ("count", cnt, str(cnt))


def resolve_max_train_rows(spec: tuple[str, int | float, str], total_rows: int) -> int:
    """Resolve a parsed `--max-train-rows` spec against `total_rows` (exact parity with Rust)."""
    if total_rows <= 0:
        return 0
    kind, val, _ = spec
    if kind == "count":
        return min(max(int(val), 1), total_rows)
    target = int(math.floor(total_rows * (float(val) / 100.0) + 0.5))
    return min(max(target, 1), total_rows)


def count_distinct_rows(store: ExampleStore) -> int:
    """Count distinct rows referenced by `store` using a compact `bytearray(n_rows)` bitset."""
    seen = bytearray(store.split.n_rows)
    count = 0
    for r in store.ex_row_idx:
        if not seen[r]:
            seen[r] = 1
            count += 1
    return count


def sample_row_mask(
    store: ExampleStore, keep_rows: int, seed: int, stratify: bool = True
) -> tuple[bytearray, int, int]:
    """Deterministic seeded sample of `keep_rows` distinct rows from `store`, returned as a
    compact `(keep_mask, kept_count, total_distinct_rows)` triple (`bytearray(n_rows)` = ~2 MB for
    2M rows). When `stratify=True` and discrete targets exist, allocates proportionally per class."""
    n_total_split = store.split.n_rows
    present = bytearray(n_total_split)
    first_label = array("i", [-2]) * n_total_split if stratify else None
    rows = array("I")
    src_row = store.ex_row_idx
    src_tgt = store.ex_target
    for i, r in enumerate(src_row):
        if not present[r]:
            present[r] = 1
            rows.append(r)
            if first_label is not None:
                first_label[r] = src_tgt[i]
    total = len(rows)
    if keep_rows >= total:
        return present, total, total

    rng = random.Random(seed)
    mask = bytearray(n_total_split)
    if stratify and first_label is not None:
        by_cls: dict[int, list[int]] = {}
        for r in rows:
            by_cls.setdefault(int(first_label[r]), []).append(int(r))
        if 1 < len(by_cls) <= max(keep_rows // 2, 2):
            chosen_count = 0
            remainders: list[tuple[float, int, list[int]]] = []
            for cls_id in sorted(by_cls):
                bucket = by_cls[cls_id]
                rng.shuffle(bucket)
                exact = keep_rows * len(bucket) / total
                take = min(int(exact), len(bucket))
                for r in bucket[:take]:
                    mask[r] = 1
                chosen_count += take
                remainders.append((exact - take, cls_id, bucket[take:]))
            rem_need = keep_rows - chosen_count
            remainders.sort(key=lambda t: (-t[0], t[1]))
            for _, _, leftover in remainders:
                if rem_need <= 0:
                    break
                if leftover:
                    mask[leftover[0]] = 1
                    chosen_count += 1
                    rem_need -= 1
            if chosen_count < keep_rows:
                pool = [int(r) for r in rows if not mask[r]]
                rng.shuffle(pool)
                for r in pool[: keep_rows - chosen_count]:
                    mask[r] = 1
                    chosen_count += 1
            return mask, chosen_count, total

    # Compact O(keep_rows) Floyd's algorithm directly into `mask` (zero dict/list copies).
    for j in range(total - keep_rows, total):
        t = rng.randrange(j + 1)
        r_t = rows[t]
        if not mask[r_t]:
            mask[r_t] = 1
        else:
            mask[rows[j]] = 1
    return mask, keep_rows, total


def sample_row_indices(
    store: ExampleStore, keep_rows: int, seed: int, stratify: bool = True
) -> list[int]:
    """Deterministic seeded sample of `keep_rows` distinct rows from `store`, sorted ascending."""
    mask, _, _ = sample_row_mask(store, keep_rows, seed, stratify=stratify)
    return [r for r, flag in enumerate(mask) if flag]


class RealSpeedEta:
    """Tracks post-step-1 active training time and eval pauses so ETA switches to real measured
    post-warmup speed after two minutes (`>= 120 s`) of post-step-1 training, ignoring initial
    compile/loading spikes."""

    def __init__(self, first_step: int = 0) -> None:
        self.first_step = first_step
        self.active_secs = 0.0
        self.post_first_anchor: tuple[int, float] | None = None
        self.post_warmup_anchor: tuple[int, float] | None = None
        self.eval_secs_total = 0.0
        self.eval_count = 0

    def record_step(self, step: int, dt_step: float) -> None:
        dt = max(float(dt_step), 0.0)
        self.active_secs += dt
        if self.post_first_anchor is None and step >= self.first_step + 1:
            self.post_first_anchor = (step, self.active_secs)
            return
        if self.post_first_anchor is not None and self.post_warmup_anchor is None:
            if (self.active_secs - self.post_first_anchor[1]) >= 30.0:
                self.post_warmup_anchor = (step, self.active_secs)

    def record_eval(self, dt_eval: float) -> None:
        self.eval_secs_total += max(float(dt_eval), 0.0)
        self.eval_count += 1

    def estimate(self, step: int, total_steps: int, eval_every: int) -> tuple[float, str]:
        rem_steps = max(total_steps - step, 0)
        post_first_secs = (
            self.active_secs - self.post_first_anchor[1]
            if self.post_first_anchor is not None
            else 0.0
        )
        measured_ready = (
            self.post_first_anchor is not None
            and step > self.post_first_anchor[0]
            and post_first_secs >= 120.0
        )
        if rem_steps == 0:
            return 0.0, ("measured" if measured_ready else "estimate")
        ev_step = max(eval_every, 1)
        rem_evals = (total_steps // ev_step) - (step // ev_step)
        if total_steps % ev_step != 0:
            rem_evals += 1
        avg_eval = self.eval_secs_total / self.eval_count if self.eval_count > 0 else 0.0

        # After 2 minutes of post-step-1 training, switch to real measured post-warmup speed.
        if measured_ready:
            base = self.post_warmup_anchor
            if base is None or step <= base[0] or (self.active_secs - base[1]) < 15.0:
                base = self.post_first_anchor
            assert base is not None and step > base[0]
            ds = step - base[0]
            dt = max(self.active_secs - base[1], 1e-6)
            return round(rem_steps * (dt / ds) + rem_evals * avg_eval, 1), "measured"

        # Before 2 minutes, skip step 1 (compile warmup) once we have >= 1 step after it.
        if self.post_first_anchor is not None and step > self.post_first_anchor[0]:
            ds = step - self.post_first_anchor[0]
            dt = max(self.active_secs - self.post_first_anchor[1], 1e-6)
        else:
            ds = max(step - self.first_step, 1)
            dt = max(self.active_secs, 1e-6)
        return round(rem_steps * (dt / ds) + rem_evals * avg_eval, 1), "estimate"


def index_split_streaming(
    split_name: str,
    path: Path,
    schema: dict[str, Any],
    multi_label: bool,
    teacher_weight: float,
    *,
    skip_teacher: bool = False,
    max_rows: int = 0,
    collect_class_counts: bool = False,
    expected_sha256: str | None = None,
) -> tuple[
    IndexedSplit,
    ExampleStore,
    array,
    array,
    dict[str, list[float]] | None,
    dict[str, int] | None,
]:
    """Stream a JSONL split once: verify SHA-256, compute state merkle + leakage hashes, and build
    compact on-disk byte offsets + columnar example arrays without keeping parsed rows in RAM."""
    file_hash = hashlib.sha256()
    row_offsets = array("Q")
    row_lengths = array("I")
    exact_u64 = array("Q")
    norm_u64 = array("Q")
    row_state_digests: list[bytes] = []

    schema_items = list(schema.items())
    num_questions = len(schema_items)
    q_options = [render_options(q) for _, q in schema_items]
    q_types = [q["type"].lower() for _, q in schema_items]
    q_is_prim = [qt in PRIMITIVES for qt in q_types]

    ex_row_idx = array("I")
    ex_q_idx = array("H")
    ex_approx_len = array("I")
    ex_target = array("i")
    ex_weight = array("f")
    ex_has_soft = bytearray()
    ex_row_key = array("Q")

    class_counts: dict[str, list[float]] | None = (
        {qid: [0.0] * len(opts) for (qid, _), opts, is_p in zip(schema_items, q_options, q_is_prim) if not is_p}
        if collect_class_counts
        else None
    )
    class_totals: dict[str, int] | None = (
        {qid: 0 for (qid, _), is_p in zip(schema_items, q_is_prim) if not is_p}
        if collect_class_counts
        else None
    )

    n_rows = 0
    gold_rows = 0
    teacher_rows = 0
    teacher_soft_rows = 0
    unread_count = 0
    unread_first = ""
    alone_rank = 0
    offset = 0

    with path.open("rb") as f:
        line_no = 0
        while True:
            raw = f.readline()
            if not raw:
                break
            line_no += 1
            raw_len = len(raw)
            line_offset = offset
            offset += raw_len
            file_hash.update(raw)
            if max_rows > 0 and n_rows >= max_rows:
                continue
            stripped = raw.decode("utf-8").strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")

            st_text = extract_state_text(obj)
            row_state_digests.append(hashlib.sha256(st_text.encode("utf-8")).digest())
            for text in leakage_texts(obj):
                exact_u64.append(sha256_u64_le(text))
                if norm_text := normalize_state_text(text):
                    norm_u64.append(sha256_u64_le(norm_text))

            row_idx = n_rows
            n_rows += 1
            row_offsets.append(line_offset)
            row_lengths.append(raw_len)

            teacher_flag = is_teacher_row(obj)
            if teacher_flag:
                teacher_rows += 1
                if row_metadata(obj).get("teacher_probs"):
                    teacher_soft_rows += 1
                if skip_teacher:
                    continue
            else:
                gold_rows += 1

            if not st_text.strip():
                continue

            base_len_est = max(len(st_text) // 4, 1)
            meta = row_metadata(obj)
            for q_index, ((qid, q), opts, qt, is_p) in enumerate(
                zip(schema_items, q_options, q_types, q_is_prim)
            ):
                raw_gt = resolve_ground_truth(obj, qid, num_questions)
                if is_p:
                    if raw_gt is None:
                        continue
                    if qt == "rank":
                        listed = meta[q["candidates_field"]]
                        if len(listed) < 2:
                            alone_rank += 1
                            continue
                        ex_row_idx.append(row_idx)
                        ex_q_idx.append(q_index)
                        ex_approx_len.append(max(base_len_est * len(listed), 1))
                        ex_target.append(-1)
                        ex_weight.append(sample_weight(obj, qid, teacher_weight))
                        ex_has_soft.append(0)
                        # Distinct row key for rank (its windows include candidates).
                        ex_row_key.append(row_idx + (1 << 32) * (q_index + 1))
                    else:
                        ex_row_idx.append(row_idx)
                        ex_q_idx.append(q_index)
                        ex_approx_len.append(base_len_est)
                        ex_target.append(-1)
                        ex_weight.append(sample_weight(obj, qid, teacher_weight))
                        ex_has_soft.append(0)
                        ex_row_key.append(row_idx)
                    continue

                parsed = parse_target_for_question(raw_gt, q, opts, multi_label)
                if parsed is None:
                    if raw_gt is not None:
                        unread_count += 1
                        if not unread_first:
                            unread_first = f"{raw_gt!r} for '{qid}' in row {obj.get('id', row_idx)}"
                    continue
                target_kind, target_val = parsed
                # Validate teacher_probs eagerly (fast-fail on invalid option names).
                tp = teacher_probs_vector(obj, qid, q, opts)
                w = sample_weight(obj, qid, teacher_weight) * taxonomy_weight(obj, qid)

                ex_row_idx.append(row_idx)
                ex_q_idx.append(q_index)
                ex_approx_len.append(base_len_est)
                ex_target.append(-1 if target_kind == "multi_label" else int(target_val))
                ex_weight.append(w)
                ex_has_soft.append(1 if tp is not None else 0)
                ex_row_key.append(row_idx)

                if class_counts is not None and class_totals is not None:
                    c = class_counts[qid]
                    class_totals[qid] += 1
                    if target_kind == "multi_label":
                        for i, v in enumerate(target_val):
                            c[i] += v
                    else:
                        c[int(target_val)] += 1.0

    file_sha = file_hash.hexdigest()
    if expected_sha256 is not None and file_sha != expected_sha256:
        raise RuntimeError(
            f"Data integrity failure on {split_name}: expected SHA-256 {expected_sha256}, got {file_sha}"
        )

    row_state_digests.sort()
    merkle_hash = hashlib.sha256()
    for i, d in enumerate(row_state_digests):
        if i:
            merkle_hash.update(b"\n")
        merkle_hash.update(d.hex().encode("ascii"))
    merkle = merkle_hash.hexdigest()
    del row_state_digests

    if unread_count:
        print(
            f"[warn] {split_name}: left out {unread_count} label(s) that are no option or level of their "
            f"question, first {unread_first}",
            file=sys.stderr,
        )
    if alone_rank:
        print(
            f"[warn] {split_name}: left out {alone_rank} label(s) of a rank question with only one candidate, "
            "because they have no order to learn",
            file=sys.stderr,
        )

    indexed = IndexedSplit(
        path=path,
        row_offsets=row_offsets,
        row_lengths=row_lengths,
        n_rows=n_rows,
        file_sha256=file_sha,
        state_merkle_sha256=merkle,
        gold_rows=gold_rows,
        teacher_rows=teacher_rows,
        teacher_soft_rows=teacher_soft_rows,
    )
    store = ExampleStore(
        split=indexed,
        schema_items=schema_items,
        ex_row_idx=ex_row_idx,
        ex_q_idx=ex_q_idx,
        ex_approx_len=ex_approx_len,
        ex_target=ex_target,
        ex_weight=ex_weight,
        ex_has_soft=ex_has_soft,
        ex_row_key=ex_row_key,
    )
    return indexed, store, exact_u64, norm_u64, class_counts, class_totals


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
    if qtype in PRIMITIVES:
        return primitive_options(q)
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
            level = float(raw_target)
        except (TypeError, ValueError):
            return None
        # Halves go up, as in Rust. No clamping: a 9 on a scale to 4 is a mistake, and not a 4.
        in_scale = -0.5 < level < len(options) - 0.5
        return ("score", math.floor(level + 0.5)) if in_scale else None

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


def taxonomy_weight(row: dict[str, Any], qid: str) -> float:
    """The share of node `qid` in the loss of a taxonomy row, which `finetune prepare` wrote; 1.0 without
    a taxonomy."""
    weights = row_metadata(row).get("taxonomy_weights")
    return float(weights.get(qid, 1.0)) if isinstance(weights, dict) else 1.0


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


def compute_example_loss_ref(
    logits: Any, ex: dict[str, Any], label_smoothing: float = 0.02
) -> Any:
    """Reference per-example task loss across all question types (used by CPU 1e-5 parity test)."""
    import torch
    import torch.nn.functional as F

    qtype = ex["qtype"]
    if qtype in PRIMITIVES:
        return primitive_loss(logits, ex)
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
    return F.cross_entropy(logits.float(), y_t, label_smoothing=label_smoothing)


def compute_batch_task_losses(
    logits_or_list: Any,
    batch: list[dict[str, Any]],
    label_smoothing: float = 0.02,
    class_weights: dict[str, list[float]] | None = None,
    focal_gamma: float = 0.0,
) -> Any:
    """Vectorized per-batch task losses matching `compute_example_loss_ref` + class weights + focal
    factor within 1e-5 for every question type (`choice`, multi-label `choice`, `score`, `noul`,
    `abstain`, `taxonomy`, `rank`, `span`, `extract`). Returns a 1D float32 tensor of length B."""
    import torch
    import torch.nn.functional as F

    b_size = len(batch)
    is_tensor = isinstance(logits_or_list, torch.Tensor)
    if b_size == 0:
        return torch.empty(0, dtype=torch.float32, device=logits_or_list.device if is_tensor else "cpu")
    device = logits_or_list.device if is_tensor else logits_or_list[0].device

    def group_loss(
        z: Any,
        qtype: str,
        tk: str,
        ex_group: list[dict[str, Any]],
    ) -> Any:
        z = z.float()
        k = z.size(-1)
        if tk == "multi_label":
            tgt = torch.tensor([ex["target"] for ex in ex_group], dtype=torch.float32, device=device)
            has_cw = class_weights is not None and any(ex["qid"] in class_weights for ex in ex_group)
            pos_w = None
            if has_cw:
                pos_w = torch.tensor(
                    [class_weights.get(ex["qid"], [1.0] * k) for ex in ex_group],
                    dtype=torch.float32,
                    device=device,
                )
            if not has_cw and focal_gamma <= 0.0:
                return F.binary_cross_entropy_with_logits(z, tgt, reduction="none").mean(dim=-1)
            per = F.binary_cross_entropy_with_logits(z, tgt, pos_weight=pos_w, reduction="none")
            if focal_gamma > 0.0:
                p = torch.sigmoid(z)
                miss = (1.0 - (p * tgt + (1.0 - p) * (1.0 - tgt))).clamp_min(1e-12)
                per = per * (miss**focal_gamma)
            return per.mean(dim=-1)

        y = torch.tensor([int(ex["target"]) for ex in ex_group], dtype=torch.long, device=device)
        if qtype == "score":
            probs = F.softmax(z, dim=-1)
            log_probs = F.log_softmax(z, dim=-1)
            idx = torch.arange(k, dtype=torch.float32, device=device).unsqueeze(0)
            y_f = y.float().unsqueeze(1)
            sigma = 0.65
            soft_q = torch.softmax(-((idx - y_f) ** 2) / (2.0 * sigma * sigma), dim=-1)
            kl = F.kl_div(log_probs, soft_q, reduction="none").sum(dim=-1)
            cdf_pred = torch.cumsum(probs, dim=-1)[:, :-1]
            cdf_true = (idx[:, :-1] >= y_f).float()
            rps = ((cdf_pred - cdf_true) ** 2).sum(dim=-1)
            loss = 0.5 * kl + 0.5 * rps
        elif qtype == "noul":
            ce = F.cross_entropy(z, y, reduction="none")
            probs = F.softmax(z, dim=-1)
            onehot = F.one_hot(y, num_classes=k).float()
            brier = ((probs - onehot) ** 2).sum(dim=-1)
            loss = 0.8 * ce + 0.2 * brier
        else:
            loss = F.cross_entropy(z, y, label_smoothing=label_smoothing, reduction="none")

        if class_weights is not None:
            cw_vals = [
                class_weights[ex["qid"]][int(ex["target"])] if ex["qid"] in class_weights else 1.0
                for ex in ex_group
            ]
            if any(w != 1.0 for w in cw_vals):
                loss = loss * torch.tensor(cw_vals, dtype=torch.float32, device=device)
        if focal_gamma > 0.0:
            p_t = F.softmax(z, dim=-1).gather(1, y.unsqueeze(1)).squeeze(1)
            loss = loss * (1.0 - p_t).clamp_min(1e-12) ** focal_gamma
        return loss

    # Fast path: single homogeneous 2D tensor [B, K] for one (qtype, target_kind)
    first_qt = batch[0]["qtype"]
    first_tk = batch[0].get("target_kind", "")
    if (
        is_tensor
        and first_qt not in PRIMITIVES
        and all(ex["qtype"] == first_qt and ex.get("target_kind", "") == first_tk for ex in batch)
    ):
        return group_loss(logits_or_list, first_qt, first_tk, batch)

    # Heterogeneous batch: group non-primitives by (qtype, target_kind, num_options)
    groups: dict[tuple[str, str, int], list[int]] = {}
    prim_indices: list[int] = []
    for i, ex in enumerate(batch):
        qt = ex["qtype"]
        if qt in PRIMITIVES:
            prim_indices.append(i)
        else:
            z_i = logits_or_list[i]
            groups.setdefault((qt, ex["target_kind"], int(z_i.size(-1))), []).append(i)

    pieces: list[Any] = []
    order: list[int] = []
    for (qt, tk, _), idxs in groups.items():
        z_g = (
            logits_or_list[idxs]
            if is_tensor
            else torch.stack([logits_or_list[i] for i in idxs], dim=0)
        )
        pieces.append(group_loss(z_g, qt, tk, [batch[i] for i in idxs]))
        order.extend(idxs)
    for i in prim_indices:
        pieces.append(primitive_loss(logits_or_list[i], batch[i]).float().unsqueeze(0))
        order.append(i)

    cat = torch.cat(pieces, dim=0)
    if len(order) == b_size and order == list(range(b_size)):
        return cat
    inv = [0] * b_size
    for pos, orig_i in enumerate(order):
        inv[orig_i] = pos
    return cat.index_select(0, torch.tensor(inv, dtype=torch.long, device=device))


def apply_batch_distill_and_weights(
    task_losses: Any,
    logits_or_list: Any,
    batch: list[dict[str, Any]],
    alpha: float,
    temp: float,
) -> Any:
    """Vectorized distillation mixing + sample/taxonomy weighting matching `distill_loss`."""
    import torch
    import torch.nn.functional as F

    device = task_losses.device
    is_tensor = isinstance(logits_or_list, torch.Tensor)
    losses = task_losses
    if alpha < 1.0 and any(ex.get("teacher_probs") is not None for ex in batch):
        soft_groups: dict[tuple[str, int], list[int]] = {}
        for i, ex in enumerate(batch):
            if ex.get("teacher_probs") is not None:
                z_i = logits_or_list[i]
                soft_groups.setdefault((ex["target_kind"], int(z_i.size(-1))), []).append(i)
        losses = losses.clone()
        for (tk, _), idxs in soft_groups.items():
            z_g = (
                logits_or_list[idxs].float()
                if is_tensor
                else torch.stack([logits_or_list[i] for i in idxs], dim=0).float()
            )
            p_g = torch.tensor(
                [batch[i]["teacher_probs"] for i in idxs], dtype=torch.float32, device=device
            )
            if tk == "multi_label":
                soft = F.binary_cross_entropy_with_logits(z_g, p_g, reduction="none").mean(dim=-1)
            else:
                log_p_t = F.log_softmax(p_g.clamp_min(1e-12).log() / temp, dim=-1)
                soft = (
                    temp
                    * temp
                    * F.kl_div(
                        F.log_softmax(z_g / temp, dim=-1),
                        log_p_t,
                        reduction="none",
                        log_target=True,
                    ).sum(dim=-1)
                )
            idx_t = torch.tensor(idxs, dtype=torch.long, device=device)
            losses = losses.index_copy(0, idx_t, alpha * losses.index_select(0, idx_t) + (1.0 - alpha) * soft)

    weights = [float(ex.get("weight", 1.0)) for ex in batch]
    if any(w != 1.0 for w in weights):
        losses = losses * torch.tensor(weights, dtype=torch.float32, device=device)
    return losses


def compute_batch_rdrop_kl(logits_1: Any, logits_2: Any) -> Any:
    """Vectorized mean symmetric KL between two passes' logits (handles 2D tensor or list)."""
    import torch
    import torch.nn.functional as F

    if len(logits_1) == 0:
        dev = logits_1.device if isinstance(logits_1, torch.Tensor) else "cpu"
        return torch.tensor(0.0, dtype=torch.float32, device=dev)
    if isinstance(logits_1, torch.Tensor) and isinstance(logits_2, torch.Tensor):
        z1, z2 = logits_1.float(), logits_2.float()
        p1, lp1 = F.softmax(z1, -1), F.log_softmax(z1, -1)
        p2, lp2 = F.softmax(z2, -1), F.log_softmax(z2, -1)
        kl = 0.5 * (
            F.kl_div(lp1, p2, reduction="none").sum(-1)
            + F.kl_div(lp2, p1, reduction="none").sum(-1)
        )
        return kl.mean()
    groups: dict[int, list[int]] = {}
    for i, l1 in enumerate(logits_1):
        groups.setdefault(int(l1.size(-1)), []).append(i)
    kls = []
    for _, idxs in groups.items():
        z1 = torch.stack([logits_1[i] for i in idxs], dim=0).float()
        z2 = torch.stack([logits_2[i] for i in idxs], dim=0).float()
        p1, lp1 = F.softmax(z1, -1), F.log_softmax(z1, -1)
        p2, lp2 = F.softmax(z2, -1), F.log_softmax(z2, -1)
        kls.append(
            0.5
            * (
                F.kl_div(lp1, p2, reduction="none").sum(-1)
                + F.kl_div(lp2, p1, reduction="none").sum(-1)
            )
        )
    return torch.cat(kls, dim=0).mean()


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
# Live Events (`src/ui/progress.rs` documents the fields and reads them)
# ---------------------------------------------------------------------------

# A `step` event comes after this many optimizer steps or seconds, whichever is first.
STEP_EVENT_STEPS = 5
STEP_EVENT_SECS = 2.0


class Events:
    """A run's events: a JSON object per line in one file, on stdout with --emit-events, and their
    numbers in the trackers. A full disk or a closed pipe does not stop training."""

    def __init__(self, echo: bool) -> None:
        self.echo = echo
        self.path: Path | None = None
        self.run_id = ""
        self.trackers: list[Any] = []
        self.step = 0
        # A resumed run moves this back by the seconds of its earlier attempts.
        self.started = time.monotonic()

    def open(self, path: Path, run_id: str, resumed_at: int | None = None) -> None:
        """Start the file. A resumed run keeps what it logged up to the step of its checkpoint."""
        kept = []
        if resumed_at is not None and path.exists():
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                # A crash can leave half a line.
                with contextlib.suppress(ValueError, AttributeError, TypeError):
                    ev = json.loads(line)
                    ended = ev.get("event") in ("done", "failed")
                    if ev.get("run_id") == run_id and ev["step"] <= resumed_at and not ended:
                        kept.append(line + "\n")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(kept), encoding="utf-8")
        self.path, self.run_id = path, run_id

    def emit(self, event: str, **fields: Any) -> None:
        if self.path is None:
            return
        # JSON has no NaN, and a reader may drop the whole line for one.
        fields = {
            k: v
            for k, v in fields.items()
            if v is not None and not (isinstance(v, float) and not math.isfinite(v))
        }
        head = {
            "event": event,
            "run_id": self.run_id,
            "step": self.step,
            "elapsed_s": round(time.monotonic() - self.started, 2),
        }
        line = json.dumps({**head, **fields})
        with contextlib.suppress(OSError), self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        if self.echo:
            try:
                print(line, flush=True)
            except OSError:  # the program that read them is gone, and later prints would fail too
                self.echo = False
                os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
        if event == "done":  # repeats the best eval, which would bend the curves at the last step
            return
        numbers = {k: v for k, v in fields.items() if isinstance(v, (int, float))}
        for log in list(self.trackers):
            try:
                log(self.step, numbers)
            except Exception as e:
                self.trackers.remove(log)
                print(f"[warn] A tracker failed, so it gets no more metrics: {e}", file=sys.stderr)


def open_trackers(args: argparse.Namespace, bundle: dict[str, Any]) -> list[Any]:
    """A `log(step, numbers)` for each tracker that was asked for. A tracker gets the numbers of the
    events and the training settings, never a text or a label."""
    trackers: list[Any] = []
    missing = "{0} needs the {1} package, which this script does not install: `uv run --with {1} train.py ...`"
    if args.tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            raise SystemExit(missing.format("--tensorboard", "tensorboard")) from None
        board = SummaryWriter(args.tensorboard)
        atexit.register(board.close)
        trackers.append(lambda step, numbers: [board.add_scalar(k, v, step) for k, v in numbers.items()])
    if args.wandb:
        try:
            import wandb
        except ImportError:
            raise SystemExit(missing.format("--wandb", "wandb")) from None
        project, _, name = args.wandb.partition("/")
        run = wandb.init(
            project=project,
            name=name or bundle["run_id"],
            group=bundle["run_id"],  # joins the attempts of a resumed run
            config={
                "checkpoint": bundle["base_model"]["checkpoint_slug"],
                "method": bundle["method"],
                **{k: v for k, v in bundle["hyperparameters"].items() if k != "class_weights"},
            },
            settings=wandb.Settings(console="off", disable_git=True, save_code=False),
        )
        run.define_metric("*", step_metric="step")
        trackers.append(lambda step, numbers: run.log({"step": step, **numbers}))
    return trackers


def gpu_meter(device: Any) -> Any:
    """A function that returns the `gpu_*` fields of a `step` event: memory in use on the whole
    device, as `nvidia-smi` counts it, and how busy it is."""
    import torch

    def fields(used: int, total: int, busy: int | None = None) -> dict[str, Any]:
        gb = [round(n / 1024**3, 2) for n in (used, total)]
        return {"gpu_vram_gb": gb[0], "gpu_vram_total_gb": gb[1], "gpu_util_pct": busy}

    if device.type == "mps":
        total = torch.mps.recommended_max_memory()
        return lambda: fields(torch.mps.driver_allocated_memory(), total)
    if device.type != "cuda":
        return dict

    class Utilization(ctypes.Structure):  # nvmlUtilization_t
        _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

    # NVML comes with the driver. torch.cuda.utilization needs one more package to call it.
    nvml: Any = None
    handle, rates = ctypes.c_void_p(), Utilization()
    with contextlib.suppress(OSError, AttributeError):
        uuid = f"GPU-{torch.cuda.get_device_properties(device).uuid}".encode()
        lib = ctypes.CDLL("libnvidia-ml.so.1")
        if not (lib.nvmlInit_v2() or lib.nvmlDeviceGetHandleByUUID(uuid, ctypes.byref(handle))):
            nvml = lib

    def read() -> dict[str, Any]:
        free, total = torch.cuda.mem_get_info(device)
        known = nvml and not nvml.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(rates))
        return fields(total - free, total, rates.gpu if known else None)

    return read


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


def calibrated_nll(samples: list[tuple[list[float], int]]) -> float:
    """The NLL of the samples at the temperature that fits them best."""
    import torch

    width = max(len(z) for z, _ in samples)
    logits = torch.tensor([z + [-math.inf] * (width - len(z)) for z, _ in samples], dtype=torch.float64)
    target = torch.tensor([y for _, y in samples])

    def nll(temp: float) -> float:
        return torch.nn.functional.cross_entropy(logits / temp, target).item()

    return nll(golden_section_search(nll, MIN_TEMPERATURE, MAX_TEMPERATURE))


def fit_temperature_buckets(
    bucket_samples: dict[str, list[tuple[list[float], int]]],
    checkpoint_repo: str,
    dataset_name: str,
    multi_label: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    # A score is a mean of its levels, and a set of labels has no one confidence. So neither has an
    # ECE, and only the loss decides its temperature, as in `lemmata calibrate`.
    without_ece = ("score:", "choice:") if multi_label else ("score:",)
    fitted: dict[str, float] = {}
    total_n = 0
    ece_n = 0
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
                if bucket.startswith(without_ece) or c_ece <= raw_ece + 1e-9:
                    if c_nll < best_pair[0] - 1e-9 or (
                        abs(c_nll - best_pair[0]) <= 1e-9 and c_ece < best_pair[1]
                    ):
                        best_pair = (c_nll, c_ece)
                        best_t = t_round
        else:
            best_t = 1.0

        cal_ece, cal_nll, _ = compute_bucket_metrics(samples, best_t)
        fitted[bucket] = best_t
        cal_nll_weighted += cal_nll * n
        if not bucket.startswith(without_ece):
            ece_n += n
            raw_ece_weighted += raw_ece * n
            cal_ece_weighted += cal_ece * n

    avg_cal_nll = cal_nll_weighted / max(total_n, 1)
    raw_mean_ece = cal_mean_ece = improvement = None
    if ece_n:
        raw_mean_ece = round(raw_ece_weighted / ece_n, 6)
        cal_mean_ece = round(cal_ece_weighted / ece_n, 6)
        gain = 1.0 - cal_ece_weighted / raw_ece_weighted if raw_mean_ece > 1e-6 else 0.0
        improvement = round(gain * 100.0, 2)

    calibrated_cfg = {
        "checkpoint": checkpoint_repo,
        "temperature": 1.0,
        "temperature_by_options": fitted,
        "loss_function": "nll",
        "metadata": {
            "dataset": dataset_name,
            "samples_evaluated": total_n,
            "raw_mean_ece": raw_mean_ece,
            "calibrated_mean_ece": cal_mean_ece,
            "improvement_pct": improvement,
            "calibrated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    }
    summary = {
        "nll": round(avg_cal_nll, 6),
        "ece": cal_mean_ece,
        "raw_ece": raw_mean_ece,
        "fitted_temperatures": fitted,
    }
    return calibrated_cfg, summary


# ---------------------------------------------------------------------------
# Rank and Span Heads (parity with `src/engine/primitives/`, and with `rank` and `tokens` in
# `src/model/direct.rs`; an `extract` question is made of span, choice, and noul heads)
# ---------------------------------------------------------------------------

PRIMITIVES = ("rank", "span")


def load_heads(bundle_dir: Path) -> dict[str, Any]:
    """The question of each head to train. `finetune prepare` writes `heads.json` when a question of
    the schema is a rank, span, or extract question. Else each question has one head."""
    path = bundle_dir / "heads.json"
    path = path if path.exists() else bundle_dir / "schema.json"
    return json.loads(path.read_text(encoding="utf-8"))


def primitive_options(q: dict[str, Any]) -> list[str]:
    """What each output of a rank or span head is for, as `Primitive::head` names them."""
    if q["type"] == "rank":
        return ["relevance"]
    if q["unit"] == "turn":
        return list(q["labels"])
    return ["O", *(f"{tag}-{label}" for label in q["labels"] for tag in "BI")]


def byte_offsets(text: str, offsets: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Offsets in characters of `text` as offsets in its UTF-8 bytes, which labels and Rust use."""
    if text.isascii():
        return offsets
    at = [0]
    for c in text:
        at.append(at[-1] + len(c.encode("utf-8")))
    return [(at[start], at[end]) for start, end in offsets]


def span_example(
    q: dict[str, Any],
    marks: list[dict[str, Any]],
    turns: list[dict[str, Any]],
    offsets: list[tuple[int, int]],
    cuts: list[list[int]],
) -> tuple[dict[str, Any], int]:
    """What a span head reads and learns of one text, and how many marks it does not learn in full:
    no window reads them, or the next mark takes a token of theirs. `offsets` are the bytes of the
    text's tokens, and `cuts` the tokens in each window. A mark or a turn has the tokens that share
    a byte with it. `places` has a (window, position, token) for each reading of a token, and
    `members` a (token, turn) for each token of a turn."""
    read = sorted({i for cut in cuts for i in cut})
    nth = {i: n for n, i in enumerate(read)}
    places = [(w, at, nth[i]) for w, cut in enumerate(cuts) for at, i in enumerate(cut, 1)]
    starts, ends = [offsets[i][0] for i in read], [offsets[i][1] for i in read]
    labels = q["labels"]

    def inside(start: int, end: int) -> list[int]:
        near = range(bisect.bisect_right(ends, start), bisect.bisect_left(starts, end))
        return [n for n in near if starts[n] < ends[n]]

    if q["unit"] == "turn":
        own = {turn["id"]: inside(*turn["char_span"]) for turn in turns}
        ids = [turn for turn, tokens in own.items() if tokens]
        wanted = {(m["turn_id"], m["label"]) for m in marks}
        members = [(n, t) for t, turn in enumerate(ids) for n in own[turn]]
        target = [[float((turn, label) in wanted) for label in labels] for turn in ids]
        lost = sum(turn not in ids for turn, _ in wanted)
        return {"places": places, "members": members, "target": target}, lost
    target, lost = [0] * len(read), 0
    for m in marks:
        tokens = inside(m["start"], m["end"])
        lost += not tokens or target[tokens[0]] > 0
        begin = 2 * labels.index(m["label"]) + 1
        for n in tokens:
            # An inside tag needs the token before it: Rust starts anew where no window read.
            goes_on = n > tokens[0] and read[n - 1] == read[n] - 1
            target[n] = begin + goes_on
    return {"places": places, "members": [], "target": target}, lost


def primitive_logits(head: Any, hidden: Any, pooled: Any, ex: dict[str, Any]) -> Any:
    """A rank example's logit for each candidate, or a span example's logits for each token or turn,
    in one row. `hidden` and `pooled` are the states of the example's own windows."""
    if ex["qtype"] == "rank":  # a candidate keeps its highest logit over the windows of the state
        return head(pooled).float().view(-1, len(ex["target"])).max(dim=0).values
    import torch

    def means(rows: Any, group: Any) -> Any:
        n = torch.bincount(group)
        return rows.new_zeros(len(n), rows.size(1)).index_add(0, group, rows) / n.unsqueeze(1)

    window, position, token = torch.tensor(ex["places"], device=hidden.device).T
    z = means(head(hidden[window, position]).float(), token)
    if ex["members"]:
        token, turn = torch.tensor(ex["members"], device=hidden.device).T
        z = means(z[token], turn)
    return z.flatten()


def primitive_loss(logits: Any, ex: dict[str, Any]) -> Any:
    """Cross-entropy over the candidates against their grades, or over the tags of each token. The
    labels of a turn are independent, so they take binary cross-entropy."""
    import torch
    import torch.nn.functional as F

    target = torch.tensor(ex["target"], device=logits.device)
    if ex["qtype"] == "rank":
        return F.cross_entropy(logits, target)
    if ex["members"]:
        return F.binary_cross_entropy_with_logits(logits, target.flatten())
    return F.cross_entropy(logits.view(len(target), -1), target)


# ---------------------------------------------------------------------------
# Validation Metrics (as `evaluator.rs`, `stats.rs`, and the run ledger count them)
# ---------------------------------------------------------------------------


def predicted_options(logits: list[float], ex: dict[str, Any]) -> set[int]:
    """The options inference selects: the best one, or in a multi-label choice every option at the
    threshold or above, and the best one when there is none. A score selects the level nearest to
    its mean, and a half rounds up."""
    if ex["bucket"].startswith("score:"):
        return {math.floor(sum(i * p for i, p in enumerate(softmax_1d(logits, 1.0))) + 0.5)}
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


class ActivityTracker:
    """Non-overlapping wall-clock time breakdown across the five training activities."""

    KEYS = ("forward_backward", "load_setup", "batching_tokens", "validation", "checkpoints")

    def __init__(self, initial: dict[str, Any] | None = None) -> None:
        self.secs: dict[str, float] = {}
        for k in self.KEYS:
            v = (initial or {}).get(k, 0.0)
            try:
                fv = float(v)
            except (TypeError, ValueError):
                fv = 0.0
            self.secs[k] = fv if (math.isfinite(fv) and fv > 0.0) else 0.0

    def add(self, key: str, dt: float) -> None:
        if key in self.secs and dt > 0.0 and math.isfinite(dt):
            self.secs[key] += float(dt)

    def snapshot(self) -> dict[str, float]:
        return {k: round(self.secs[k], 3) for k in self.KEYS}


def peak_host_rss_gb() -> float | None:
    """Peak resident set size of this process in GiB (Unix `ru_maxrss`), or `None` if unavailable."""
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        div = 1024.0**3 if sys.platform == "darwin" else 1024.0**2
        return round(rss / div, 3) if rss > 0 else None
    except Exception:
        return None


def per_question_validation_metrics(
    scored: list[tuple[list[float], dict[str, Any]]],
    losses: list[float],
    parts: Any = (),
) -> dict[str, dict[str, Any]]:
    """Per-question validation metrics (`loss`, `true_nll`, `accuracy`, `macro_f1`, `ece`, `n`)
    computed in one pass over `(scored, losses)` without any extra model forward passes."""

    def mean(values: list[float]) -> float:
        return sum(values) / max(len(values), 1)

    def f1(tp: int, fp: int, fn: int) -> float:
        return 2.0 * tp / (2 * tp + fp + fn)

    q_seen: dict[str, int] = {}
    q_losses: dict[str, list[float]] = {}
    q_nlls: dict[str, list[float]] = {}
    q_right: dict[str, list[bool]] = {}
    q_counts: dict[str, list[list[int]]] = {}
    q_ece_samples: dict[str, list[tuple[list[float], int]]] = {}

    for loss_val, (logits, ex) in zip(losses, scored):
        qid = ex["qid"]
        if qid in parts:
            continue
        q_seen[qid] = q_seen.get(qid, 0) + 1
        if math.isfinite(loss_val):
            q_losses.setdefault(qid, []).append(float(loss_val))
        else:
            q_losses.setdefault(qid, [])
        if ex.get("qtype") in PRIMITIVES:
            continue
        samples = calibration_samples(logits, ex)
        multi_label = ex["target_kind"] == "multi_label"
        if not multi_label and not ex["bucket"].startswith("score:"):
            q_ece_samples.setdefault(qid, []).extend(samples)
        q_nlls.setdefault(qid, []).append(compute_bucket_metrics(samples, 1.0)[1])
        truth = {i for i, y in enumerate(ex["target"]) if y} if multi_label else {int(ex["target"])}
        picked = predicted_options(logits, ex)
        q_right.setdefault(qid, []).append(picked == truth)
        options = q_counts.setdefault(qid, [[0, 0, 0] for _ in logits])
        for i in picked | truth:
            kind = 1 if i not in truth else 2 if i not in picked else 0
            options[i][kind] += 1

    out: dict[str, dict[str, Any]] = {}
    for qid in sorted(q_seen):
        ls = q_losses.get(qid, [])
        entry: dict[str, Any] = {"n": q_seen[qid]}
        if ls:
            entry["loss"] = round(mean(ls), 6)
        if qid in q_right and q_right[qid]:
            entry["true_nll"] = round(mean(q_nlls[qid]), 6)
            entry["accuracy"] = round(mean(q_right[qid]), 6)
            f1s = [f1(*c) for c in q_counts.get(qid, []) if c[0] + c[2]]
            if f1s:
                entry["macro_f1"] = round(mean(f1s), 6)
            ece_s = q_ece_samples.get(qid)
            if ece_s:
                entry["ece"] = round(compute_bucket_metrics(ece_s, 1.0)[0], 6)
        out[qid] = entry
    return out


def validation_metrics(
    scored: list[tuple[list[float], dict[str, Any]]], parts: Any = ()
) -> tuple[dict[str, float | None], dict[str, list[tuple[list[float], int]]]]:
    """Metrics of (raw option logits, example) pairs, and their calibration samples per
    temperature bucket. `true_nll` is plain cross-entropy (multi-label: the mean over the labels),
    without the smoothing and extra terms of the training loss. Macro-F1 averages the labels that
    occur in a question, then the questions. A multi-label answer is right when its set is. Rank and
    span heads, and `parts` (the choice and noul heads of extract questions), do not count, because
    `eval` has other metrics for their questions."""

    def mean(values: list[float]) -> float:
        return sum(values) / max(len(values), 1)

    def f1(tp: int, fp: int, fn: int) -> float:
        return 2.0 * tp / (2 * tp + fp + fn)

    buckets: dict[str, list[tuple[list[float], int]]] = {}
    counted: list[tuple[list[float], int]] = []
    counts: dict[str, list[list[int]]] = {}  # question -> [tp, fp, fn] per option
    nlls: list[float] = []
    right: list[bool] = []
    multi_right: list[bool] = []
    multi_counts = [0, 0, 0]
    for logits, ex in scored:
        if ex.get("qtype") in PRIMITIVES:
            continue
        samples = calibration_samples(logits, ex)
        buckets.setdefault(ex["bucket"], []).extend(samples)
        if ex["qid"] in parts:
            continue
        multi_label = ex["target_kind"] == "multi_label"
        # Match `lemmata eval` (`Judged::has_calibration`): scores and multi-label sets have no ECE.
        if not multi_label and not ex["bucket"].startswith("score:"):
            counted += samples
        nlls.append(compute_bucket_metrics(samples, 1.0)[1])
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
        "ece": compute_bucket_metrics(counted, 1.0)[0] if counted else None,
    }
    if multi_right:
        metrics |= {"micro_f1": f1(*multi_counts), "exact_match": mean(multi_right)}
    if not right:  # nothing to count is no score of 0
        metrics = dict.fromkeys(metrics)
    return {k: v if v is None else round(v, 6) for k, v in metrics.items()}, buckets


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
    bundle = json.loads(manifest_path.read_text(encoding="utf-8"))
    schema = load_heads(bundle_dir)
    resolve_settings(bundle, schema, args)

    schema_sha = sha256_bytes(
        json.dumps(schema, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    all_exact = array("Q")
    all_norm = array("Q")
    split_counts: dict[str, int] = {}

    for split_name in ("train", "val", "cal"):
        info = bundle.get("splits", {}).get(split_name)
        if not info:
            continue
        p = bundle_dir / info["rel_path"]
        file_hash = hashlib.sha256()
        rows_n = 0
        sample_rows: list[dict[str, Any]] = []
        with p.open("rb") as f:
            for line_no, raw in enumerate(f, start=1):
                file_hash.update(raw)
                stripped = raw.decode("utf-8").strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                if not isinstance(obj, dict):
                    raise ValueError(f"{p}:{line_no}: expected JSON object")
                for text in leakage_texts(obj):
                    all_exact.append(sha256_u64_le(text))
                    if norm_text := normalize_state_text(text):
                        all_norm.append(sha256_u64_le(norm_text))
                if len(sample_rows) < 5:
                    sample_rows.append(obj)
                rows_n += 1
        f_sha = file_hash.hexdigest()
        if f_sha != info["file_sha256"]:
            raise RuntimeError(
                f"SHA-256 mismatch for {split_name}: expected {info['file_sha256']}, got {f_sha}"
            )
        split_counts[split_name] = rows_n
        for row in sample_rows:
            for qid, q in schema.items():
                opts = render_options(q)
                _ = resolve_ground_truth(row, qid, len(schema))
                if len(opts) < 2 and q["type"] not in PRIMITIVES:
                    raise RuntimeError(f"Question '{qid}' rendered <2 options")

    exact_sorted = dedup_sorted_u64(all_exact)
    norm_sorted = dedup_sorted_u64(all_norm)
    if artifacts_dir is not None:
        # Under another name: TRAINED_INPUTS tells `refuse_foreign_model` that a fine-tune, and not
        # the user, wrote the model beside it.
        write_trained_inputs_filter(artifacts_dir / DRY_RUN_INPUTS, exact_sorted, norm_sorted)

    print(
        json.dumps(
            {
                "valid": True,
                "run_id": bundle.get("run_id"),
                "paradigm": bundle.get("base_model", {}).get("paradigm"),
                "schema_sha256_checked": bool(schema_sha),
                "split_counts": split_counts,
                "unique_exact_hashes": len(exact_sorted),
                "unique_norm_hashes": len(norm_sorted),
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


def finished_run(artifacts_dir: Path, identity: dict[str, Any]) -> dict[str, Any] | None:
    """The manifest of this very run, if `artifacts_dir` holds its export. The manifest is the
    export's last file, so a run that stopped half-way has none."""
    try:
        manifest = json.loads((artifacts_dir / "training_manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    done = manifest.get("status") == "completed" and manifest.get("trained_as") == identity
    return manifest if done else None


def tensors_to_save(state: dict[str, Any]) -> dict[str, Any]:
    """Contiguous CPU copies. safetensors refuses tensors that share memory, as tied weights do."""
    return {k: v.detach().to("cpu", copy=True).contiguous() for k, v in state.items()}


def bundle_sha256(bundle: dict[str, Any]) -> str:
    """SHA-256 of what a bundle trains: its manifest without the fields that describe the host that
    wrote it. A Spot replacement may have a newer lemmata, no local copy of the base, or a GPU that
    needs other wheels or gradient checkpointing."""
    host = ("local_base_header_sha256", "cuda_wheel", "grad_checkpointing")
    manifest = {**bundle, "created_by_lemmata_version": None}
    for part in ("base_model", "hyperparameters"):
        manifest[part] = {k: v for k, v in bundle[part].items() if k not in host}
    return sha256_bytes(json.dumps(manifest, sort_keys=True).encode("utf-8"))


def refuse_foreign_checkpoint(state: dict[str, Any], run: dict[str, Any], ckpt_dir: Path) -> None:
    """A checkpoint continues only the run that saved it: `run` holds what must be equal."""
    otherwise = f"or delete {ckpt_dir} to train from the start."
    if not run.keys() <= state.keys():
        raise SystemExit(
            f"Refusing to resume {ckpt_dir}: an older lemmata, such as 0.1.6, saved it, so it does not "
            "say all that this version compares, and it may belong to another run. Finish it with the "
            f"lemmata version that saved it, {otherwise}"
        )
    for key, other in (
        ("run_id", "another base model, schema, train, val, or cal split, or setting"),
        ("bundle_manifest_sha256", "another base revision or test split"),
        ("flags", "other train.py flags"),
        ("base_sha256", "other base weights"),
        ("total_steps", "another number of steps, as --smoke-test sets"),
    ):
        there, here = state.get(key), run[key]
        if key == "flags" and isinstance(there, dict) and isinstance(here, dict):  # name only those that differ
            differ = sorted(k for k in (set(here) | set(there)) if there.get(k) != here.get(k))
            there, here = ({k: flags.get(k) for k in differ} for flags in (there, here))
        if there != here:
            raise SystemExit(
                f"Refusing to resume {ckpt_dir}: it belongs to a run with {other} ({key} is {there} "
                f"there and {here} here). Repeat that run's command to finish it, {otherwise}"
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
    encoder's own config.json, as native.rs reads it. RoBERTa and XLM-R count positions from the
    padding id, so their first rows hold no token's position."""
    enc_cfg = model_dir / "encoder" / "config.json"
    cfg = json.loads(
        (enc_cfg if enc_cfg.exists() else model_dir / "config.json").read_text(encoding="utf-8")
    )
    pad = cfg.get("pad_token_id")
    unused = (1 if pad is None else pad) + 1 if cfg.get("model_type") in ("roberta", "xlm-roberta") else 0
    return next(
        (
            int(cfg[k]) - unused
            for k in ("max_position_embeddings", "max_length")
            if isinstance(cfg.get(k), int)
        ),
        None,
    )


def download_base(bm: dict[str, Any], snapshot_download: Any) -> Path:
    """The base from the Hub: the files that lemmata has, at the commit that it has (`hf_revision`).
    `local_subdir` is their folder in the repository, and empty for the top."""
    folder = bm.get("local_subdir") or ""
    hf_files = [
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
    root = snapshot_download(
        repo_id=bm["repo_id"],
        revision=bm.get("hf_revision"),
        allow_patterns=[f"{folder}/{name}" if folder else name for name in hf_files],
    )
    return Path(root) / folder


# transformers has no NeoBERT class, so NeoBERT trains with two modules of its repository. This script
# names their commit and their SHA-256: a bundle or a model folder can come from anybody.
NEOBERT_SLUG = "neobert-250m"
NEOBERT_REPO = "chandar-lab/NeoBERT"
NEOBERT_COMMIT = "5424c8efeea6491b151d62dee55a752165407430"
NEOBERT_CODE = {
    "model.py": "7a1a127d343604fe1f168f72cedb16c5899e316a3c7916a6434b3333e8cf8617",
    "rotary.py": "aaf408678fb7509fc69ad0f2207b10c14009a30b95a7eaf53d995f3004f22945",
}


def with_model_code(base_dir: Path, hf_hub_download: Any) -> Path:
    """The only folder whose Python code runs: NeoBERT's two modules from the Hub, beside links to the
    weights and the tokenizer of `base_dir`. No other file of `base_dir` is in it."""
    config = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "neobert":
        raise SystemExit(f"{base_dir}: its config.json is not NeoBERT's. Download the model again.")
    # transformers names its copy of the code after this directory.
    view = Path(tempfile.mkdtemp(prefix="lemmata-")) / "neobert"
    atexit.register(shutil.rmtree, view.parent, ignore_errors=True)
    view.mkdir()
    config["auto_map"] = {
        "AutoConfig": "model.NeoBERTConfig",
        "AutoModel": "model.NeoBERT",
        "AutoModelForMaskedLM": "model.NeoBERTLMHead",
    }
    (view / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for name in ("model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if (base_dir / name).exists():
            (view / name).symlink_to(base_dir / name)
    for name, sha256 in NEOBERT_CODE.items():
        code = Path(hf_hub_download(NEOBERT_REPO, name, revision=NEOBERT_COMMIT)).read_bytes()
        if sha256_bytes(code) != sha256:
            raise SystemExit(
                f"{NEOBERT_REPO}: {name} is not the file that this script expects, so it does not run. "
                "Delete it from the Hugging Face cache, and start again."
            )
        (view / name).write_bytes(code)
    return view


def self_test_download() -> int:
    """A small Hub in a directory: each base arrives with its weights, and with nothing else.
    NeoBERT also gets its two Python modules, and never those of its folder."""
    from fnmatch import fnmatch
    from unittest import mock

    laya = ["config.json", "encoder/config.json", "model.safetensors", "tokenizer/tokenizer.json"]
    copies = [f"{d}/{f}" for d in ("multilingual", "typed-decisions") for f in laya]
    # slug, repo_id, local_subdir, what the repository has besides `laya`
    bases = [
        ("laya-en", "org/laya", "", [*copies, "img/a.png"]),
        ("laya-typed", "org/laya-typed-decisions", "", ["onnx/model.onnx"]),
        ("laya-multi", "org/laya", "multilingual", copies),
        ("hf:org/encoder", "org/encoder", "", ["modeling.py", "pytorch_model.bin"]),
        ("hf:org/many", "org/many", "typed-decisions", [*copies, "typed-decisions/modeling.py"]),
    ]
    for slug, repo, subdir, more in bases:
        with tempfile.TemporaryDirectory() as tmp:

            def hub(*, repo_id: str, revision: Any, allow_patterns: Any) -> str:
                assert (repo_id, revision) == (repo, "c0ffee"), (repo_id, revision)
                for f in [*laya, *more]:
                    if any(fnmatch(f, a) for a in allow_patterns):
                        (Path(tmp) / f).parent.mkdir(parents=True, exist_ok=True)
                        (Path(tmp) / f).touch()
                return tmp

            base = download_base({"repo_id": repo, "local_subdir": subdir, "hf_revision": "c0ffee"}, hub)
            got = sorted(str(f.relative_to(base)) for f in base.rglob("*") if f.is_file())
            assert got == laya, (slug, got)
    with tempfile.TemporaryDirectory() as tmp:
        base, code = Path(tmp) / "base", Path(tmp) / "code"
        code.mkdir()
        # A folder of another person, with Python code in every place where transformers looks for it.
        for name in ("model.py", "rotary.py", "evil.py", "adapter_config.json", "custom_generate/generate.py"):
            (base / name).parent.mkdir(parents=True, exist_ok=True)
            (base / name).write_text("planted", encoding="utf-8")
        (base / "model.safetensors").touch()
        planted = {"AutoConfig": "evil.X", "AutoModel": "org/evil--evil.X", "AutoTokenizer": "evil.X"}

        def config(model_type: str) -> None:
            text = json.dumps({"model_type": model_type, "auto_map": planted})
            (base / "config.json").write_text(text, encoding="utf-8")

        def hub_file(repo_id: str, name: str, revision: Any) -> str:
            assert (repo_id, revision) == (NEOBERT_REPO, NEOBERT_COMMIT), (repo_id, revision)
            return str(code / name)

        def refused() -> bool:
            try:
                with_model_code(base, hub_file)
            except SystemExit:
                return True
            return False

        for name in NEOBERT_CODE:
            (code / name).write_text(f"{name} of the Hub", encoding="utf-8")
        config("neobert")
        assert refused(), "other code than NeoBERT's ran"
        expected = {name: sha256_file(code / name) for name in NEOBERT_CODE}
        with mock.patch.dict(NEOBERT_CODE, expected):
            view = with_model_code(base, hub_file)
            got = sorted(str(f.relative_to(view)) for f in view.rglob("*"))
            assert got == ["config.json", "model.py", "model.safetensors", "rotary.py"], got
            assert {name: sha256_file(view / name) for name in NEOBERT_CODE} == expected
            auto_map = json.loads((view / "config.json").read_text(encoding="utf-8"))["auto_map"]
            assert {ref.split(".")[0] for ref in auto_map.values()} == {"model"}, auto_map
            config("evil")
            assert refused(), "the folder of another model got the trust of NeoBERT"
    print(f"Download self-test OK: the own files of {len(bases)} kinds of base, and nothing else")
    return 0


def refuse_hub_code(model_dir: Path, builtin: bool = False) -> None:
    """Refuse a base whose configs name Python code. For transformers' own classes that is a Hub
    kernel for attention or experts, `flash_attention_*` without flash-attn installed (transformers
    falls back to a Hub kernel), or a quantization method. USE_HUB_KERNELS does not cover these.

    No code of an `auto_map` runs anyway, because nothing here trusts a base. Its tokenizer has one
    only when somebody put it there. The config of a built-in base never names another repository, but
    most fine-tunes of EuroBERT do (`EuroBERT/...--...`), and transformers has a class for them."""
    for name in ("config.json", "encoder/config.json", "tokenizer_config.json", "tokenizer/tokenizer_config.json"):
        cfg = model_dir / name
        if not cfg.exists():
            continue
        c = json.loads(cfg.read_text(encoding="utf-8"))
        auto_map = c.get("auto_map")
        if auto_map and ("tokenizer" in name or builtin and "--" in str(auto_map)):
            raise SystemExit(
                f"{cfg}: its auto_map names Python code ({auto_map}), and train.py runs no code of a "
                "base. Download the model again from its own repository, or use another base."
            )
        keys = ("attn_implementation", "_attn_implementation", "experts_implementation")
        if any(c.get(k) not in (None, "eager", "sdpa") for k in keys) or c.get("quantization_config"):
            raise SystemExit(
                f"{cfg}: its attention, experts, or quantization settings would have transformers "
                "fetch and run code from the Hub, and train.py runs no code of a base."
            )


def needs_remote_code(model_dir: Path, trusted: bool) -> bool:
    """Run a checkpoint's own modeling code only when transformers has no native class for it,
    and only from the folder that `with_model_code` made.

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
            "run Python code of the base, and train.py runs none."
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


class Diverged(SystemExit):
    """The loss or the logits are NaN or infinite, so training cannot go on."""


def is_out_of_memory(error: BaseException) -> bool:
    """CUDA raises `torch.OutOfMemoryError`, and MPS a plain `RuntimeError` with the same words."""
    return isinstance(error, RuntimeError) and "out of memory" in str(error)


def pick_device(torch: Any, wanted: str, fp16_overflows: bool) -> SimpleNamespace:
    """The device `--device` names, or the best one here, and the precision it trains in."""
    mps = getattr(torch.backends, "mps", None)
    found = {
        "cuda": torch.cuda.is_available(),
        "mps": mps is not None and mps.is_available(),
        "cpu": True,
    }
    name = next(k for k, here in found.items() if here) if wanted == "auto" else wanted
    if not found[name]:
        raise SystemExit(
            f"--device {name}: PyTorch {torch.__version__} finds no such device here. "
            "`--check-cuda` tests an NVIDIA GPU, and `--device auto` takes the best device there is."
        )
    hw = SimpleNamespace(
        device=torch.device("cuda:0" if name == "cuda" else name),
        gpu_name="cpu",
        vram_gb=0.0,
        driver="n/a",
        precision="fp32",
        amp_dtype=torch.float32,
        use_scaler=False,
    )
    if name == "mps":
        # Apple GPUs train in FP32: they need no loss scaling, and every operation has it.
        hw.gpu_name = "apple_mps"
        hw.vram_gb = round(torch.mps.recommended_max_memory() / 1024**3, 2)
    if name == "cuda":
        props = torch.cuda.get_device_properties(0)
        hw.gpu_name, hw.driver = props.name, nvidia_driver_version()
        hw.vram_gb = round(props.total_memory / (1024**3), 2)
        if torch.cuda.get_device_capability(0) >= (8, 0):
            hw.precision, hw.amp_dtype = "bf16", torch.bfloat16
        elif not fp16_overflows:
            hw.precision, hw.amp_dtype, hw.use_scaler = "fp16", torch.float16, True
    return hw


@contextlib.contextmanager
def only_trainer(artifacts_dir: Path) -> Any:
    """Two trainers in one directory would mix their checkpoints and events: an interrupted one can
    still be saving when `--resume` starts. The lock ends with the process, however that dies."""
    try:
        import fcntl
    except ImportError:  # Windows
        yield
        return
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(artifacts_dir, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise SystemExit(
            f"Another train.py still writes to {artifacts_dir}. Wait until it ends, or stop it, or give "
            "this run a directory of its own."
        ) from None
    except OSError:  # a file system without locks
        pass
    try:
        yield
    finally:
        os.close(fd)


def run_training(args: argparse.Namespace, monitor: Any = None, on_batch: Any = None) -> int:
    """Train the bundle. A run that stops for good says why in a `failed` event."""
    if args.device == "cpu":
        # Even a backward pass on the CPU opens every GPU that PyTorch sees, and a full one stops it.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    events = Events(args.emit_events)
    with only_trainer(Path(args.artifacts_dir)):
        try:
            return train(args, monitor or InterruptionMonitor(), events, on_batch=on_batch)
        except (Exception, SystemExit) as e:
            reason = str(e) if isinstance(e, SystemExit) else f"{type(e).__name__}: {e}"
            events.emit("failed", error=reason[:500])
            raise


def build_laya_head_container(d: int, n_layers: int) -> Any:
    """Laya decision head whose `self_attn.out_proj` is called as a module so PEFT LoRA trains it,
    with exact state_dict and math parity to `HeadLayer` in `src/model/native.rs`."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class LayaSelfAttention(nn.Module):
        def __init__(self, dim: int, n_heads: int) -> None:
            super().__init__()
            self.n_heads = n_heads
            self.head_dim = dim // n_heads
            self.in_proj_weight = nn.Parameter(torch.empty(3 * dim, dim))
            self.in_proj_bias = nn.Parameter(torch.empty(3 * dim))
            self.out_proj = nn.Linear(dim, dim)

        def forward(self, h: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
            b, t, dim = h.shape
            qkv = F.linear(h, self.in_proj_weight, self.in_proj_bias)
            q, k, v = (
                qkv.view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
            )
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            return self.out_proj(ctx.transpose(1, 2).reshape(b, t, dim))

    class LayaHeadLayer(nn.Module):
        def __init__(self, dim: int, n_heads: int) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(dim, eps=1e-5)
            self.self_attn = LayaSelfAttention(dim, n_heads)
            self.norm2 = nn.LayerNorm(dim, eps=1e-5)
            self.linear1 = nn.Linear(dim, 4 * dim)
            self.linear2 = nn.Linear(4 * dim, dim)

        def forward(self, h: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
            h = h + self.self_attn(self.norm1(h), attn_mask)
            h = h + self.linear2(F.relu(self.linear1(self.norm2(h))))
            return h

    class LayaHeadContainer(nn.Module):
        def __init__(self, dim: int, layers: int) -> None:
            super().__init__()
            n_heads = max(dim // 64, 1)
            self.layers = nn.ModuleList([LayaHeadLayer(dim, n_heads) for _ in range(layers)])

        def forward(self, h: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
            # `key_padding_mask` is True for padding; SDPA bool mask is True for real tokens.
            attn_mask = (~key_padding_mask)[:, None, None, :]
            for layer in self.layers:
                h = layer(h, attn_mask)
            return h

    return LayaHeadContainer(d, n_layers)


def train(args: argparse.Namespace, monitor: Any, events: Events, on_batch: Any = None) -> int:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download, snapshot_download
    from peft import LoraConfig, PeftModel, get_peft_model
    from safetensors.torch import load_file, save_file
    from transformers import (
        AutoConfig,
        AutoModel,
        AutoModelForMaskedLM,
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    try:
        from transformers.initialization import no_init_weights
    except ImportError:  # it is not in the documented API, and without it the start is only slower
        no_init_weights = contextlib.nullcontext

    events.started = time.monotonic()  # `wall_time_secs` never counted the imports
    bundle_dir = Path(args.bundle_dir).resolve()
    artifacts_dir = Path(args.artifacts_dir).resolve()
    checkpoints_dir = Path(args.checkpoints_dir).resolve()
    refuse_foreign_model(artifacts_dir, args.local_base_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    bundle = json.loads((bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    schema = load_heads(bundle_dir)
    parts = schema.keys() - json.loads((bundle_dir / "schema.json").read_text(encoding="utf-8"))
    settings = resolve_settings(bundle, schema, args)
    events_path = Path(args.events_file) if args.events_file else artifacts_dir / "events.jsonl"
    last_ckpt = checkpoints_dir / "last"
    old_ckpt = checkpoints_dir / "last.old"
    tmp_ckpt = checkpoints_dir / "last.tmp"
    if old_ckpt.exists() and not last_ckpt.exists():
        os.replace(old_ckpt, last_ckpt)  # a kill between the two renames of a save
    resumed = args.resume and (last_ckpt / "trainer_state.pt").exists()

    def start_events(resumed_at: int | None = None) -> None:
        events.open(events_path, bundle["run_id"], resumed_at)
        events.trackers = open_trackers(args, bundle)

    # With --resume, the events so far stay until it is clear which run goes on.
    setup_t0 = time.monotonic()
    if not args.resume:
        if last_ckpt.exists():
            print(
                f"WARNING: {last_ckpt} holds an unfinished run, and this run replaces it. "
                "To continue it, stop now and repeat its command with --resume.",
                file=sys.stderr,
            )
        start_events()
    if args.metrics_out:
        Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
    chunk_strategy = settings["chunking"]["strategy"]
    max_windows = settings["chunking"]["max_windows"]
    distill = settings["distill"]
    hp = bundle["hyperparameters"]
    multi_label_flag = bool(hp.get("multi_label", False))

    seed = int(hp.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # 1. Stream-index bundle splits on disk: verify SHA-256, compute state merkle + compact u64
    # leakage hashes, and keep only compact C arrays in RAM (rows stay on disk).
    raw_exact = array("Q")
    raw_norm = array("Q")
    indexed_splits: dict[str, IndexedSplit] = {}
    stores: dict[str, ExampleStore] = {}
    split_prov: dict[str, dict[str, Any]] = {}
    train_class_counts: dict[str, list[float]] | None = None
    train_class_totals: dict[str, int] | None = None

    try:
        for split_name in ("train", "val", "cal"):
            s_info = bundle.get("splits", {}).get(split_name)
            if not s_info:
                continue
            s_path = bundle_dir / s_info["rel_path"]
            idx_sp, store, ex_u64, nm_u64, c_counts, c_totals = index_split_streaming(
                split_name,
                s_path,
                schema,
                multi_label_flag,
                distill["teacher_weight"],
                skip_teacher=(split_name != "train"),
                collect_class_counts=(split_name == "train"),
                expected_sha256=s_info["file_sha256"],
            )
            raw_exact.extend(ex_u64)
            raw_norm.extend(nm_u64)
            indexed_splits[split_name] = idx_sp
            stores[split_name] = store
            split_prov[split_name] = {
                "rows": idx_sp.n_rows,
                "file_sha256": idx_sp.file_sha256,
                "state_merkle_sha256": idx_sp.state_merkle_sha256,
            }
            if split_name == "train":
                train_class_counts = c_counts
                train_class_totals = c_totals

        all_exact = dedup_sorted_u64(raw_exact)
        all_norm = dedup_sorted_u64(raw_norm)
        del raw_exact, raw_norm

        if "val" not in stores:
            tr_info = bundle["splits"]["train"]
            val_fallback_sp, val_fallback, _, _, _, _ = index_split_streaming(
                "val",
                bundle_dir / tr_info["rel_path"],
                schema,
                multi_label_flag,
                distill["teacher_weight"],
                skip_teacher=True,
                max_rows=32,
            )
            indexed_splits["val_fallback"] = val_fallback_sp
            stores["val"] = val_fallback
        if "cal" not in stores:
            stores["cal"] = stores["val"]

        train_store = stores["train"]
        val_store = stores["val"]
        cal_store = stores["cal"]
        train_split_info = indexed_splits["train"]

        # Optional `--max-train-rows` cap (count or percentage): deterministic seeded sample of
        # train rows only; `val` and `cal` never shrink. Part of run identity for `--resume`.
        def apply_train_row_cap(mtr_spec: tuple[str, int | float, str]) -> None:
            nonlocal train_store, train_class_counts, train_class_totals
            keep_n = resolve_max_train_rows(mtr_spec, train_store.split.n_rows)
            if keep_n < train_store.split.n_rows:
                keep_mask, kept_rows, total_rows = sample_row_mask(
                    train_store, keep_n, seed ^ 0x54524149, stratify=False
                )
                if kept_rows >= total_rows:
                    return
                train_store = train_store.subset_rows_mask(keep_mask)
                # Rebuild `train_class_counts: dict[str, list[float]]` and `train_class_totals`
                # matching `index_split_streaming` so `--class-weights auto` sees sampled counts.
                q_opts_list = [render_options(q) for _, q in train_store.schema_items]
                q_prim_list = [q["type"].lower() in PRIMITIVES for _, q in train_store.schema_items]
                num_q = len(train_store.schema_items)
                train_class_counts = {
                    qid: [0.0] * len(opts)
                    for (qid, _), opts, is_p in zip(train_store.schema_items, q_opts_list, q_prim_list)
                    if not is_p
                }
                train_class_totals = {
                    qid: 0
                    for (qid, _), is_p in zip(train_store.schema_items, q_prim_list)
                    if not is_p
                }
                row_cache_idx = -1
                row_cache_obj: dict[str, Any] | None = None
                for ex_i in range(len(train_store)):
                    q_idx_i = train_store.ex_q_idx[ex_i]
                    if q_prim_list[q_idx_i]:
                        continue
                    qid_i, q_i = train_store.schema_items[q_idx_i]
                    c_vec = train_class_counts[qid_i]
                    train_class_totals[qid_i] += 1
                    tgt_i = int(train_store.ex_target[ex_i])
                    if tgt_i >= 0:
                        c_vec[tgt_i] += 1.0
                    elif multi_label_flag:
                        r_idx_i = int(train_store.ex_row_idx[ex_i])
                        if r_idx_i != row_cache_idx:
                            row_cache_obj = train_store.split.read_row(r_idx_i)
                            row_cache_idx = r_idx_i
                        raw_gt = resolve_ground_truth(row_cache_obj, qid_i, num_q)
                        parsed = parse_target_for_question(raw_gt, q_i, q_opts_list[q_idx_i], True)
                        if parsed is not None and parsed[0] == "multi_label":
                            for ci, cv in enumerate(parsed[1]):
                                c_vec[ci] += float(cv)
                print(
                    f"[info] --max-train-rows {mtr_spec[2]}: using {kept_rows}/{total_rows} "
                    f"train rows (val={val_store.split.n_rows} and cal={cal_store.split.n_rows} unchanged).",
                    file=sys.stderr,
                )

        max_train_rows_id: str | None = None
        if args.max_train_rows is not None:
            mtr_spec = parse_max_train_rows(args.max_train_rows)
            max_train_rows_id = mtr_spec[2]
            if hp.get("max_train_rows_applied"):
                bundle_mtr = (
                    parse_max_train_rows(str(hp["max_train_rows"]))[2]
                    if hp.get("max_train_rows") is not None
                    else None
                )
                if bundle_mtr != max_train_rows_id:
                    raise SystemExit(
                        f"Bundle was already prepared with --max-train-rows {bundle_mtr!r}; "
                        f"cannot pass --max-train-rows {max_train_rows_id!r} on top of it."
                    )
            else:
                apply_train_row_cap(mtr_spec)
        elif hp.get("max_train_rows") is not None:
            mtr_spec = parse_max_train_rows(str(hp["max_train_rows"]))
            max_train_rows_id = mtr_spec[2]
            if not hp.get("max_train_rows_applied"):
                apply_train_row_cap(mtr_spec)

        # Parse `--val-sample-rows` early (fast-fail on negative values); build `val_eval_store`
        # after primitive validation and `--smoke-test` slicing so it always reflects valid val rows.
        val_sample_rows = (
            int(args.val_sample_rows)
            if args.val_sample_rows is not None
            else int(hp.get("val_sample_rows", 2048))
        )
        if val_sample_rows < 0:
            raise SystemExit(f"--val-sample-rows must be >= 0, not {val_sample_rows}")

        # 2. Resolve base checkpoint directory (local override or HF Hub snapshot)
        bm = bundle["base_model"]
        paradigm = bm["paradigm"]
        repo_id = bm["repo_id"]
        slug = str(bm.get("checkpoint_slug", ""))
        if args.local_base_dir:
            base_dir = Path(args.local_base_dir).resolve()
        else:
            base_dir = download_base(bm, snapshot_download)
        # A base can be any repository on the Hub, and the folder of a built-in one can come with the
        # project of another person. So no Python code of it runs: not the tokenizer's, not the model's.
        refuse_hub_code(base_dir, builtin=not slug.startswith("hf:"))
        trust_code = slug == NEOBERT_SLUG
        if trust_code:
            base_dir = with_model_code(base_dir, hf_hub_download)

        remote_hdr_sha = safetensors_header_sha256(base_dir / "model.safetensors")
        if bm.get("local_base_header_sha256") and bm["local_base_header_sha256"] != remote_hdr_sha:
            print(
                f"[warn] Local base header SHA-256 ({bm['local_base_header_sha256'][:12]}) "
                f"differs from training host base ({remote_hdr_sha[:12]}).",
                file=sys.stderr,
            )

        # 3. Hardware & precision auto-detection (with DeBERTa-v3 FP16 guard!)
        # DeBERTa-v3 disentangled c2p/p2c attention overflows FP16 (65504) -> force FP32 on T4!
        is_deberta = "deberta" in bm["checkpoint_slug"].lower() or "deberta" in repo_id.lower()
        hw = pick_device(torch, args.device, is_deberta)
        device, precision, use_scaler = hw.device, hw.precision, hw.use_scaler
        torch.backends.cuda.matmul.allow_tf32 = precision == "bf16"
        torch.backends.cudnn.allow_tf32 = precision == "bf16"
        # In evaluation without autocast, the fast path of nn.TransformerEncoderLayer reads the weights of
        # its linear layers directly, so it leaves their LoRA out.
        torch.backends.mha.set_fastpath_enabled(False)
        gpu_fields = gpu_meter(device)
        pin_mem = device.type == "cuda"

        def autocast() -> Any:
            return torch.autocast(
                device_type=device.type if device.type in ("cuda", "cpu") else "cpu",
                dtype=hw.amp_dtype,
                enabled=precision != "fp32",
            )

        # 4. Construct native-parity PyTorch model for the checkpoint paradigm
        class LayaDecisionModule(nn.Module):
            """Exact PyTorch counterpart to `LayaModel` in `src/model/native.rs`."""

            def __init__(self, ckpt_dir: Path) -> None:
                super().__init__()
                agent_cfg = json.loads((ckpt_dir / "rl_agent_config.json").read_text("utf-8"))
                enc_cfg_dir = ckpt_dir / "encoder" if (ckpt_dir / "encoder").exists() else ckpt_dir
                enc_cfg = AutoConfig.from_pretrained(str(enc_cfg_dir), trust_remote_code=False)
                if hasattr(enc_cfg, "_attn_implementation"):
                    enc_cfg._attn_implementation = "sdpa"
                self.config = enc_cfg
                # The checkpoint sets every weight below. Random ones first would take up to minutes.
                with no_init_weights():
                    self.encoder = AutoModel.from_config(enc_cfg, trust_remote_code=False)
                d = enc_cfg.hidden_size
                head_layers = int(agent_cfg["head_layers"])
                self.type_emb = nn.Embedding(3, d)
                self.head = build_laya_head_container(d, head_layers)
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

            def forward_markers_batched(
                self,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                qtypes: torch.Tensor,
                markers_t: torch.Tensor,
            ) -> torch.Tensor:
                enc_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
                h = enc_out.last_hidden_state + self.type_emb(qtypes).unsqueeze(1)
                h = self.head(h, attention_mask == 0)
                b, t, d = h.shape
                offsets = torch.arange(b, device=h.device).unsqueeze(1) * t
                idx = (offsets + markers_t).reshape(-1)
                return self.scorer(h.reshape(b * t, d).index_select(0, idx)).view(b, -1)

            def forward_markers(
                self,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                qtypes: torch.Tensor,
                markers_per_seq: list[list[int]],
            ) -> list[torch.Tensor]:
                enc_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
                h = enc_out.last_hidden_state + self.type_emb(qtypes).unsqueeze(1)
                h = self.head(h, attention_mask == 0)
                b, t, d = h.shape
                flat = h.reshape(b * t, d)
                flat_indices: list[int] = []
                counts: list[int] = []
                for i, m_list in enumerate(markers_per_seq):
                    counts.append(len(m_list))
                    base_off = i * t
                    for m in m_list:
                        flat_indices.append(base_off + m)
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

            def states(
                self, input_ids: torch.Tensor, attention_mask: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor]:
                """The last hidden states, and their mean over the real tokens of each sequence."""
                h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
                m = attention_mask.unsqueeze(-1).to(h.dtype)
                return h, (h * m).sum(1) / m.sum(1)

        tok_dir = (
            base_dir / "tokenizer"
            if (base_dir / "tokenizer" / "tokenizer.json").exists()
            else base_dir
        )
        if model_type_of(base_dir) == "neobert":
            install_xformers_swiglu_shim()
        tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=False)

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
            base_model = AutoModel.from_pretrained(
                str(base_dir), trust_remote_code=needs_remote_code(base_dir, trust_code), dtype=torch.float32
            )
            recompute_rope_tables(base_model)
            if getattr(base_model, "pooler", None) is not None:
                base_model.pooler = None
            default_max_len = 512
            head_max_len = 256
        else:
            raise RuntimeError(f"Unsupported paradigm: {paradigm}")

        requested_len = int(args.max_len or bm.get("max_len") or default_max_len)
        pos_limit = position_limit(base_dir)
        max_seq_len = min(requested_len, pos_limit) if pos_limit else requested_len
        if max_seq_len < requested_len:
            print(
                f"[warn] max_len {requested_len} exceeds the model's {pos_limit} positions; "
                f"training at {max_seq_len}.",
                file=sys.stderr,
            )

        # 5. Precompute per-question prompt token caches (once per schema, not per row!)
        mask_token_str = str(tokenizer.mask_token or "[MASK]")
        cls_id = int(tokenizer.cls_token_id or 0)
        sep_id = int(tokenizer.sep_token_id or 0)
        mask_id = int(tokenizer.mask_token_id or 0)
        pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
        frame_first, frame_last = (
            next((t for t in pair if t is not None), None)
            for pair in [
                (tokenizer.cls_token_id, tokenizer.bos_token_id),
                (tokenizer.sep_token_id, tokenizer.eos_token_id),
            ]
        )
        if paradigm == "direct_classifier" and (frame_first is None or frame_last is None):
            raise RuntimeError("The tokenizer has no cls/bos or no sep/eos token to frame inputs")
        nli_between, second_type = [sep_id], 0
        if paradigm == "nli_cross_encoder" and model_type_of(base_dir) in (
            "bert", "roberta", "xlm-roberta", "electra", "distilbert"
        ):
            pair = tokenizer("a", "b", return_special_tokens_mask=True, return_token_type_ids=True)
            inner = zip(pair["input_ids"][1:-1], pair["special_tokens_mask"][1:-1])
            nli_between = [t for t, special in inner if special]
            if model_type_of(base_dir) in ("bert", "electra"):
                second_type = pair["token_type_ids"][-1]

        def encode_bare(text: str) -> list[int]:
            return list(tokenizer.encode(text, add_special_tokens=False))

        def state_room(qid: str, used: int) -> int:
            """Tokens left for the state beside `used` prompt tokens."""
            if used >= max_seq_len:
                raise SystemExit(
                    f"Question '{qid}' fills all {max_seq_len} tokens with its prompt and options, and "
                    "leaves none for the text. Raise --max-len, or shorten or drop options."
                )
            return max_seq_len - used

        def laya_options(q: dict[str, Any]) -> list[list[int]]:
            return [
                [mask_id] + encode_bare(" " + o.replace(mask_token_str, " "))[:MAX_OPTION_TOKENS]
                for o in render_options(q)
            ]

        if paradigm == "laya_joint_decision":
            needed = {qid: sum(map(len, laya_options(q))) + 16 for qid, q in schema.items()}
            widest = max(needed, key=needed.__getitem__)
            if needed[widest] > head_max_len:
                print(
                    f"[warn] The options of question '{widest}' need a head_max_len of {needed[widest]}, "
                    f"not {head_max_len}. Training with it, and recording it for inference.",
                    file=sys.stderr,
                )
                head_max_len = needed[widest]

        schema_items = list(schema.items())
        q_cache: list[dict[str, Any]] = []
        na_ids_shared = encode_bare("N/A") if paradigm == "mlm_cloze" else []
        for q_index, (qid, q) in enumerate(schema_items):
            qtype = q["type"].lower()
            options = render_options(q)
            entry: dict[str, Any] = {
                "qid": qid,
                "q": q,
                "q_index": q_index,
                "qtype": qtype,
                "options": options,
                "num_options": len(options),
                "bucket": get_temperature_bucket(qtype, max(len(options), 2)),
                "target_kind": (
                    "multi_label"
                    if (qtype == "choice" and multi_label_flag)
                    else ("score" if qtype == "score" else "index")
                ),
            }
            if qtype in PRIMITIVES:
                entry["room"] = state_room(qid, 2) if qtype == "span" else max_seq_len
            elif paradigm == "laya_joint_decision":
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
                entry |= {
                    "prefix": prefix,
                    "markers": markers,
                    "qtype_idx": QTYPE_INDEX[qtype],
                    "room": state_room(qid, len(prefix) + 1),
                }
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
                entry |= {
                    "hyp_ids": hyp_ids,
                    "bare_noul": bare_noul,
                    "room": state_room(qid, longest + 2 + len(nli_between)),
                }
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
                label_toks = [encode_bare(f" {w}")[:MAX_LABEL_TOKENS] for w in words]
                if not all(label_toks):
                    raise SystemExit(
                        f"Question '{qid}': option label '{words[label_toks.index([])]}' has no tokens"
                    )
                longest = max(len(lt) for lt in label_toks)
                overhead = (
                    len(mlm_prefix_ids) + len(q_ids) + longest + len(end_ids) + len(mlm_suffix_ids)
                )
                entry |= {
                    "q_ids": q_ids,
                    "end_ids": end_ids,
                    "label_toks": label_toks,
                    "na_ids": na_ids_shared,
                    "prior_key": (tuple(q_ids), tuple(end_ids), tuple(map(tuple, label_toks))),
                    "overhead": overhead,
                    "room": state_room(qid, overhead),
                }
            elif paradigm == "direct_classifier":
                entry["room"] = max(max_seq_len - 2, 0)
            q_cache.append(entry)

        has_primitives = any(qc["qtype"] in PRIMITIVES for qc in q_cache)
        has_rank = any(qc["qtype"] == "rank" for qc in q_cache)
        has_span = any(qc["qtype"] == "span" for qc in q_cache)
        max_prompt_room = max((qc["room"] for qc in q_cache if qc["qtype"] not in PRIMITIVES), default=max_seq_len)
        laya_uniform_k = (
            paradigm == "laya_joint_decision"
            and chunk_strategy != "sliding-window"
            and len({qc["num_options"] for qc in q_cache}) == 1
        )

        # For span/rank schemas, validate empty turn-span targets and emit lost/cut warnings cleanly.
        if has_primitives:
            half_rank = (max_seq_len - 3) // 2

            def validate_primitives(split_label: str, store: ExampleStore) -> ExampleStore:
                lost, cut = 0, 0
                keep: list[int] = []
                for ex_i in range(len(store)):
                    qc = q_cache[store.ex_q_idx[ex_i]]
                    qt = qc["qtype"]
                    if qt not in PRIMITIVES:
                        keep.append(ex_i)
                        continue
                    row = store.split.read_row(store.ex_row_idx[ex_i])
                    text = extract_state_text(row)
                    label = resolve_ground_truth(row, qc["qid"], len(schema_items))
                    if qt == "rank":
                        listed = row_metadata(row)[qc["q"]["candidates_field"]]
                        ends = [encode_bare(c["text"]) for c in listed]
                        cut += sum(len(c) > half_rank for c in ends)
                        keep.append(ex_i)
                    else:
                        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
                        offsets = byte_offsets(text, enc["offset_mapping"])
                        cuts = state_windows(list(range(len(offsets))), qc["room"], chunk_strategy, max_windows)
                        ex_sp, n_lost = span_example(
                            qc["q"], label, row.get("evidence_units") or [], offsets, cuts
                        )
                        lost += n_lost
                        if ex_sp["target"]:
                            keep.append(ex_i)
                if lost:
                    print(
                        f"[warn] {split_label}: {lost} labelled span(s) are not learned in full, because no window reads "
                        "them, or because the next one has a token of theirs. For long texts, raise --max-len or "
                        "--max-windows, or use --chunk-strategy sliding-window.",
                        file=sys.stderr,
                    )
                if cut:
                    print(
                        f"[warn] {split_label}: the model reads only the first {half_rank} tokens of {cut} candidate text(s). "
                        "Shorten them, or raise --max-len.",
                        file=sys.stderr,
                    )
                return store.filter_indices(keep) if len(keep) != len(store) else store

            train_store = validate_primitives("train", train_store)
            val_store = validate_primitives("val", val_store)
            if cal_store is stores["val"]:
                cal_store = val_store
            else:
                cal_store = validate_primitives("cal", cal_store)

        class_weights = settings["class_weights"]
        if class_weights == "auto":  # from the whole train split, never val/cal/test
            class_weights = {
                qid: [
                    min(max(math.sqrt(train_class_totals[qid] / (len(c) * n)), 0.5), 5.0)
                    if n
                    else 5.0
                    for n in c
                ]
                for qid, c in (train_class_counts or {}).items()
                if train_class_totals and train_class_totals.get(qid, 0) > 0
            }

        if args.smoke_test:
            train_store = train_store.slice_prefix(16)
            val_store = val_store.slice_prefix(8)
            cal_store = cal_store.slice_prefix(8)

        if len(train_store) == 0:
            raise RuntimeError("Zero valid labeled training examples matched schema")
        if len(val_store) == 0:
            raise RuntimeError("Zero valid labeled validation examples matched schema")

        # Fixed deterministic seeded validation sample for mid-run evals (built AFTER primitive
        # validation and `--smoke-test` slicing so it strictly subsets valid `val_store` rows);
        # final best-checkpoint evaluation always runs on all of `val_store`.
        val_total_rows = count_distinct_rows(val_store)
        if val_sample_rows > 0 and val_total_rows > val_sample_rows:
            val_sample_mask, val_eval_rows, _ = sample_row_mask(
                val_store, val_sample_rows, seed ^ 0x56414C53, stratify=True
            )
            val_eval_store = val_store.subset_rows_mask(val_sample_mask)
            print(
                f"[info] mid-run validation uses fixed sample of {val_eval_rows}/{val_total_rows} "
                f"val rows (final eval uses all {val_total_rows} val rows).",
                file=sys.stderr,
            )
        else:
            val_eval_store = val_store
            val_eval_rows = val_total_rows

        # On-the-fly batch collator: reads rows by byte offset, batch-tokenizes with Rust fast
        # tokenizer (serialized via `tok_lock` so prefetch + mid-epoch eval never race on PyO3
        # `&mut self` state), and builds compact tensors.
        tok_lock = threading.Lock()

        def collate_batch(
            store: ExampleStore, ex_indices: list[int]
        ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
            unique_rows = list(dict.fromkeys(store.ex_row_idx[i] for i in ex_indices))
            row_map = {r: store.split.read_row(r) for r in unique_rows}
            st_texts = {r: extract_state_text(row_map[r]) for r in unique_rows}

            # Batch-encode state texts in one fast Rust tokenizer call.
            need_non_span = any(q_cache[store.ex_q_idx[i]]["qtype"] != "span" for i in ex_indices)
            enc_map: dict[int, list[int]] = {}
            if need_non_span:
                if paradigm == "laya_joint_decision":
                    raw_texts = [st_texts[r].replace(mask_token_str, " ") for r in unique_rows]
                else:
                    raw_texts = [st_texts[r] for r in unique_rows]
                with tok_lock:
                    if chunk_strategy == "truncate-prefix" and not has_rank:
                        ids_batch = tokenizer(
                            raw_texts,
                            add_special_tokens=False,
                            truncation=True,
                            max_length=max_prompt_room,
                        )["input_ids"]
                    else:
                        ids_batch = tokenizer(raw_texts, add_special_tokens=False)["input_ids"]
                enc_map = dict(zip(unique_rows, ids_batch))

            # Fast path: single-window Laya with uniform K options -> build padded tensors directly.
            if laya_uniform_k:
                seqs: list[list[int]] = []
                qtype_idxs: list[int] = []
                markers_list: list[list[int]] = []
                batch_meta: list[dict[str, Any]] = []
                tot_toks = 0
                for ex_i in ex_indices:
                    r_idx = store.ex_row_idx[ex_i]
                    qc = q_cache[store.ex_q_idx[ex_i]]
                    st_ids = enc_map[r_idx]
                    wins = state_windows(st_ids, qc["room"], chunk_strategy, max_windows)
                    seq = qc["prefix"] + wins[0] + [sep_id]
                    seqs.append(seq)
                    tot_toks += len(seq)
                    qtype_idxs.append(qc["qtype_idx"])
                    markers_list.append(qc["markers"])
                    row_obj = row_map[r_idx]
                    t_val: Any = store.ex_target[ex_i]
                    if t_val < 0:
                        raw_gt = resolve_ground_truth(row_obj, qc["qid"], len(schema_items))
                        t_val = parse_target_for_question(raw_gt, qc["q"], qc["options"], multi_label_flag)[1]
                    t_probs = (
                        teacher_probs_vector(row_obj, qc["qid"], qc["q"], qc["options"])
                        if store.ex_has_soft[ex_i]
                        else None
                    )
                    batch_meta.append(
                        {
                            "qid": qc["qid"],
                            "qtype": qc["qtype"],
                            "bucket": qc["bucket"],
                            "num_options": qc["num_options"],
                            "target_kind": qc["target_kind"],
                            "target": t_val,
                            "weight": float(store.ex_weight[ex_i]),
                            "teacher_probs": t_probs,
                            "n_windows": 1,
                        }
                    )
                max_t = max(len(s) for s in seqs)
                if pin_mem:
                    # Align padded length to 16 for Ada/Ampere Tensor Cores and lower CUDA allocator churn.
                    max_t = min(((max_t + 15) // 16) * 16, max_seq_len)
                inp = torch.tensor(
                    [s + [pad_id] * (max_t - len(s)) for s in seqs], dtype=torch.long
                )
                msk = torch.tensor(
                    [[1] * len(s) + [0] * (max_t - len(s)) for s in seqs], dtype=torch.long
                )
                qts = torch.tensor(qtype_idxs, dtype=torch.long)
                mt = torch.tensor(markers_list, dtype=torch.long)
                if pin_mem:
                    inp, msk, qts, mt = inp.pin_memory(), msk.pin_memory(), qts.pin_memory(), mt.pin_memory()
                return batch_meta, {
                    "kind": "laya_fast",
                    "input_ids": inp,
                    "attention_mask": msk,
                    "qtypes": qts,
                    "markers_t": mt,
                    "tokens": tot_toks,
                }

            # General path: all paradigms, multi-window, rank, span, heterogeneous K.
            batch_list: list[dict[str, Any]] = []
            half_rank = (max_seq_len - 3) // 2
            direct_win_cache: dict[int, list[list[int]]] = {}
            for ex_i in ex_indices:
                r_idx = store.ex_row_idx[ex_i]
                row_obj = row_map[r_idx]
                qc = q_cache[store.ex_q_idx[ex_i]]
                qid, q, qt = qc["qid"], qc["q"], qc["qtype"]
                w_val = float(store.ex_weight[ex_i])

                if qt in PRIMITIVES:
                    label = resolve_ground_truth(row_obj, qid, len(schema_items))
                    if qt == "rank":
                        listed = row_metadata(row_obj)[q["candidates_field"]]
                        cand_texts = [c["text"] for c in listed]
                        with tok_lock:
                            cand_batch = tokenizer(cand_texts, add_special_tokens=False)["input_ids"]
                        ends = [ids[:half_rank] for ids in cand_batch]
                        room = state_room(qid, max(map(len, ends)) + 3)
                        cuts = state_windows(enc_map[r_idx], room, chunk_strategy, max_windows)
                        grades = [float(label[c["id"]]) for c in listed]
                        g_sum = sum(grades)
                        batch_list.append(
                            {
                                "paradigm": paradigm,
                                "qid": qid,
                                "q_index": qc["q_index"],
                                "row": int(store.ex_row_key[ex_i]),
                                "qtype": "rank",
                                "state_windows": cuts,
                                "cand_ids": ends,
                                "n_windows": len(cuts) * len(ends),
                                "n_state_windows": len(cuts),
                                "n_cands": len(ends),
                                "target": [g / g_sum for g in grades],
                                "weight": w_val,
                            }
                        )
                    else:
                        text = st_texts[r_idx]
                        with tok_lock:
                            enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
                        offsets = byte_offsets(text, enc["offset_mapping"])
                        cuts = state_windows(list(range(len(offsets))), qc["room"], chunk_strategy, max_windows)
                        ex_sp, _ = span_example(
                            q, label, row_obj.get("evidence_units") or [], offsets, cuts
                        )
                        ids = enc["input_ids"]
                        ex_sp["windows"] = [[frame_first, *(ids[i] for i in cut), frame_last] for cut in cuts]
                        batch_list.append(
                            {
                                "paradigm": paradigm,
                                "qid": qid,
                                "q_index": qc["q_index"],
                                "row": int(store.ex_row_key[ex_i]),
                                "qtype": "span",
                                "n_windows": len(ex_sp["windows"]),
                                "weight": w_val,
                                **ex_sp,
                            }
                        )
                    continue

                t_val = store.ex_target[ex_i]
                if t_val < 0:
                    raw_gt = resolve_ground_truth(row_obj, qid, len(schema_items))
                    t_val = parse_target_for_question(raw_gt, q, qc["options"], multi_label_flag)[1]
                t_probs = (
                    teacher_probs_vector(row_obj, qid, q, qc["options"])
                    if store.ex_has_soft[ex_i]
                    else None
                )
                common = {
                    "paradigm": paradigm,
                    "qid": qid,
                    "qtype": qt,
                    "bucket": qc["bucket"],
                    "num_options": qc["num_options"],
                    "target_kind": qc["target_kind"],
                    "target": t_val,
                    "weight": w_val,
                    "teacher_probs": t_probs,
                }
                if paradigm == "laya_joint_decision":
                    wins = state_windows(enc_map[r_idx], qc["room"], chunk_strategy, max_windows)
                    seqs = [qc["prefix"] + w + [sep_id] for w in wins]
                    batch_list.append(
                        {
                            **common,
                            "seqs": seqs,
                            "n_windows": len(seqs),
                            "markers": qc["markers"],
                            "qtype_idx": qc["qtype_idx"],
                        }
                    )
                elif paradigm == "nli_cross_encoder":
                    wins = state_windows(enc_map[r_idx], qc["room"], chunk_strategy, max_windows)
                    hyp_ids = qc["hyp_ids"]
                    pairs = [[cls_id] + w + nli_between + h + [sep_id] for w in wins for h in hyp_ids]
                    starts = [1 + len(w) + len(nli_between) for w in wins for _ in hyp_ids]
                    batch_list.append(
                        {
                            **common,
                            "pairs": pairs,
                            "starts": starts,
                            "n_windows": len(wins),
                            "bare_noul": qc["bare_noul"],
                        }
                    )
                elif paradigm == "mlm_cloze":
                    wins = state_windows(enc_map[r_idx], qc["room"], chunk_strategy, max_windows)
                    batch_list.append(
                        {
                            **common,
                            "windows": wins,
                            "n_windows": len(wins),
                            "na_ids": qc["na_ids"],
                            "q_ids": qc["q_ids"],
                            "end_ids": qc["end_ids"],
                            "label_toks": qc["label_toks"],
                            "prior_key": qc["prior_key"],
                        }
                    )
                elif paradigm == "direct_classifier":
                    if r_idx not in direct_win_cache:
                        direct_win_cache[r_idx] = [
                            [frame_first, *w, frame_last]
                            for w in state_windows(
                                enc_map[r_idx], qc["room"], chunk_strategy, max_windows
                            )
                        ]
                    wins = direct_win_cache[r_idx]
                    batch_list.append(
                        {
                            **common,
                            "q_index": qc["q_index"],
                            "row": int(store.ex_row_key[ex_i]),
                            "windows": wins,
                            "n_windows": len(wins),
                        }
                    )
            return batch_list, None

        # Sample up to 256 deterministic examples to measure real tokenized length (p95 / max)
        # for smart `grad_checkpointing="auto"` and GPU batch-size auto-fit.
        sample_n = min(len(train_store), 256)
        sample_stride = max(len(train_store) // max(sample_n, 1), 1)
        sample_idxs = [i * sample_stride for i in range(sample_n) if i * sample_stride < len(train_store)]
        sample_lens: list[int] = []
        sample_wins_max = 1
        if sample_idxs:
            s_rows = list(dict.fromkeys(train_store.ex_row_idx[i] for i in sample_idxs))
            s_texts = [extract_state_text(train_store.split.read_row(r)) for r in s_rows]
            s_ids = tokenizer(s_texts, add_special_tokens=False)["input_ids"]
            s_len_map = dict(zip(s_rows, (len(x) for x in s_ids)))
            for ex_i in sample_idxs:
                qc = q_cache[train_store.ex_q_idx[ex_i]]
                raw_l = s_len_map[train_store.ex_row_idx[ex_i]]
                overhead = len(qc.get("prefix", ())) + 1 if paradigm == "laya_joint_decision" else 16
                room = max(qc["room"], 1)
                if chunk_strategy == "sliding-window" and raw_l > room:
                    step = max(room * 2 // 3, 1)
                    nw = 1 + math.ceil((raw_l - room) / step)
                    if max_windows > 0:
                        nw = min(nw, max_windows)
                    sample_wins_max = max(sample_wins_max, nw)
                sample_lens.append(min(raw_l, room) + overhead)
        sample_lens.sort()
        p95_len = sample_lens[int(0.95 * (len(sample_lens) - 1))] if sample_lens else max_seq_len
        max_sample_len = sample_lens[-1] if sample_lens else max_seq_len

        print(
            f"[info] {chunk_strategy} at max_len {max_seq_len}: {len(train_store)} training examples "
            f"(sampled p95={p95_len}, max={max_sample_len} tok, up to {sample_wins_max} window(s))",
            file=sys.stderr,
        )

        # Smart activation checkpointing on the HF encoder before PEFT wraps it:
        # in `auto` mode, enable only when actual sequence lengths need it, not on short rows.
        hf_encoder = base_model.encoder if paradigm == "laya_joint_decision" else base_model
        method_cfg = bundle["method"]
        mode = method_cfg["mode"].lower()
        gc_mode = settings["grad_checkpointing"]
        grad_checkpointing = False
        need_gc_auto = (
            p95_len > 768
            or (device.type == "cuda" and hw.vram_gb <= 16.0 and p95_len > 512)
            or (mode == "full" and device.type == "cuda" and hw.vram_gb <= 24.0 and p95_len > 384)
        )
        if gc_mode == "on" or (gc_mode == "auto" and need_gc_auto):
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

        # 6. Apply PEFT (`lora` / `dora`) or `full` fine-tuning
        target_modules = list(method_cfg.get("target_modules") or [])
        modules_to_save = list(method_cfg.get("modules_to_save") or [])
        if paradigm == "direct_classifier" and not target_modules and mode != "full":
            target_modules = DIRECT_LORA_TARGETS.get(model_type_of(base_dir) or "", [])
            print(f"[info] direct_classifier LoRA targets: {target_modules}", file=sys.stderr)

        if mode in ("lora", "dora"):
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
            base_model.name_or_path = repo_id
            if hasattr(base_model, "config"):
                base_model.config._name_or_path = repo_id
            model: nn.Module = get_peft_model(base_model, lora_cfg)
            target_modules = valid_targets
            modules_to_save = valid_mts
        elif mode == "full":
            model = base_model
            for p in model.parameters():
                p.requires_grad = True
        else:
            raise RuntimeError(f"Unsupported fine-tune mode: {mode}")

        export_model = model
        if paradigm == "direct_classifier":
            model = DirectClassifier(model, [len(render_options(q)) for q in schema.values()])
        model.to(device)
        # On BF16 CUDA LoRA/DoRA (without --merge-full), keep frozen base weights in BF16 to avoid
        # redundant FP32->BF16 casts on every forward/backward pass; trainable adapters stay FP32.
        if precision == "bf16" and mode in ("lora", "dora") and not args.merge_full:
            for p in model.parameters():
                if not p.requires_grad and p.is_floating_point():
                    p.data = p.data.to(torch.bfloat16)

        # 7. Register NEFTune noisy-embedding hook during `model.train()`
        neftune_alpha = float(hp.get("neftune_alpha", 5.0))
        emb_owner = model.get_base_model() if hasattr(model, "get_base_model") else model
        try:
            emb_module = emb_owner.get_input_embeddings()
        except NotImplementedError:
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

        # 8. Task-aligned vectorized loss, forward, and chunked rank helpers
        label_smoothing = float(hp.get("label_smoothing", 0.02))
        rdrop_alpha = float(hp.get("rdrop_alpha", 0.0))
        config_dropout = [v for k, v in hf_encoder.config.to_dict().items() if "drop" in k]
        dropout = [m.p for m in model.modules() if isinstance(m, nn.Dropout)] + config_dropout
        if rdrop_alpha > 0.0 and neftune_alpha <= 0.0 and not any(dropout):
            print(
                "[warn] R-Drop compares two passes with different noise, and this run has no dropout and no "
                "NEFTune noise. Training without R-Drop: the result is the same, in half the time.",
                file=sys.stderr,
            )
            rdrop_alpha = 0.0
        focal_gamma = settings["focal_gamma"]

        def new_interval() -> SimpleNamespace:
            return SimpleNamespace(at=time.monotonic(), tokens=0, loss=0.0, batches=0)

        interval = new_interval()

        def padded(seqs: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
            """Right-padded token ids and attention mask (pinned CPU -> async GPU transfer)."""
            interval.tokens += sum(map(len, seqs))
            max_t = max(len(s) for s in seqs)
            ids_t = torch.tensor(
                [s + [pad_id] * (max_t - len(s)) for s in seqs], dtype=torch.long
            )
            msk_t = torch.tensor(
                [[1] * len(s) + [0] * (max_t - len(s)) for s in seqs], dtype=torch.long
            )
            if pin_mem:
                ids_t, msk_t = ids_t.pin_memory(), msk_t.pin_memory()
            return (
                ids_t.to(device, non_blocking=pin_mem),
                msk_t.to(device, non_blocking=pin_mem),
            )

        def pool_examples(
            per_window: list[torch.Tensor], batch: list[dict[str, Any]]
        ) -> list[torch.Tensor]:
            out: list[torch.Tensor] = []
            at = 0
            for ex in batch:
                n = ex["n_windows"]
                if n == 1:
                    out.append(per_window[at].float())
                else:
                    out.append(pool_window_logits_torch(torch.stack(per_window[at : at + n]).float()))
                at += n
            return out

        na_cache: dict[Any, torch.Tensor] = {}

        def mlm_label_scores(jobs: list[tuple[list[int], dict[str, Any]]]) -> list[torch.Tensor]:
            seqs: list[list[int]] = []
            spans: list[tuple[int, int]] = []
            at: dict[tuple[int, int], int] = {}
            n_rows_m = 0
            for j, (ctx, ex) in enumerate(jobs):
                first = len(mlm_prefix_ids) + len(ctx) + len(ex["q_ids"])
                for n in sorted({len(lt) for lt in ex["label_toks"]}):
                    seqs.append(
                        mlm_prefix_ids + ctx + ex["q_ids"] + [mask_id] * n + ex["end_ids"] + mlm_suffix_ids
                    )
                    spans.append((first, n))
                    at[j, n] = n_rows_m
                    n_rows_m += n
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

        def rank_candidate_seqs(ex: dict[str, Any], c0: int, c1: int) -> list[list[int]]:
            cuts = ex["state_windows"]
            ends = ex["cand_ids"][c0:c1]
            return [[frame_first, *w, frame_last, *c, frame_last] for w in cuts for c in ends]

        def rank_chunk_logits(ex: dict[str, Any], c0: int, c1: int) -> torch.Tensor:
            """Relevance logits `[c1 - c0]` for candidates `c0..c1` (max over state windows)."""
            head = model.heads[ex["q_index"]]
            cuts = ex["state_windows"]
            ends = ex["cand_ids"][c0:c1]
            n_c = c1 - c0
            n_w = len(cuts)
            max_seqs = max(progress.rank_chunk_seqs, 1)
            if n_w * n_c <= max_seqs:
                _, pooled = model.states(*padded(rank_candidate_seqs(ex, c0, c1)))
                return head(pooled).float().view(n_w, n_c).max(dim=0).values
            # Even 1 candidate has more windows than `max_seqs`: chunk windows too.
            win_scores = []
            w_step = max(max_seqs // max(n_c, 1), 1)
            for w0 in range(0, n_w, w_step):
                w1 = min(w0 + w_step, n_w)
                seqs = [[frame_first, *w, frame_last, *c, frame_last] for w in cuts[w0:w1] for c in ends]
                _, pooled = model.states(*padded(seqs))
                win_scores.append(head(pooled).float().view(w1 - w0, n_c))
            return torch.cat(win_scores, dim=0).max(dim=0).values

        def rank_all_logits_no_grad(ex: dict[str, Any]) -> torch.Tensor:
            """Score all candidates of a `rank` row in bounded chunks (no OOM in eval)."""
            n_c = ex["n_cands"]
            n_w = ex["n_state_windows"]
            c_step = max(progress.rank_chunk_seqs // max(n_w, 1), 1)
            parts_z = [rank_chunk_logits(ex, c0, min(c0 + c_step, n_c)) for c0 in range(0, n_c, c_step)]
            return torch.cat(parts_z, dim=0)

        def forward_batch_logits(
            batch: list[dict[str, Any]], fast_tensors: dict[str, Any] | None = None
        ) -> Any:
            """Every window of every example in one forward pass, then pooled per example."""
            if fast_tensors is not None and fast_tensors["kind"] == "laya_fast":
                interval.tokens += fast_tensors["tokens"]
                inp = fast_tensors["input_ids"].to(device, non_blocking=pin_mem)
                msk = fast_tensors["attention_mask"].to(device, non_blocking=pin_mem)
                qts = fast_tensors["qtypes"].to(device, non_blocking=pin_mem)
                mt = fast_tensors["markers_t"].to(device, non_blocking=pin_mem)
                inner = model.base_model.model if hasattr(model, "base_model") else model
                return inner.forward_markers_batched(inp, msk, qts, mt)

            if paradigm == "direct_classifier":
                first_window: dict[int, int] = {}
                seqs: list[list[int]] = []
                for ex in batch:
                    if ex["qtype"] == "rank" and ex["n_windows"] > progress.rank_chunk_seqs:
                        continue
                    if ex["row"] not in first_window:
                        first_window[ex["row"]] = len(seqs)
                        if ex["qtype"] == "rank":
                            seqs.extend(rank_candidate_seqs(ex, 0, ex["n_cands"]))
                        else:
                            seqs.extend(ex["windows"])
                hidden, pooled = model.states(*padded(seqs)) if seqs else (None, None)
                out: list[torch.Tensor] = []
                for ex in batch:
                    if ex["qtype"] == "rank" and ex["n_windows"] > progress.rank_chunk_seqs:
                        out.append(rank_all_logits_no_grad(ex))
                        continue
                    at = first_window[ex["row"]]
                    if ex["qtype"] in PRIMITIVES:
                        own = slice(at, at + ex["n_windows"])
                        out.append(primitive_logits(model.heads[ex["q_index"]], hidden[own], pooled[own], ex))
                        continue
                    z = model.heads[ex["q_index"]](pooled[at : at + ex["n_windows"]]).float()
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
                if all(ex["n_windows"] == 1 for ex in batch) and len({len(m) for m in markers}) == 1:
                    mt = torch.tensor(markers, dtype=torch.long, device=device)
                    return inner.forward_markers_batched(inp, msk, qts, mt)
                return pool_examples(inner.forward_markers(inp, msk, qts, markers), batch)

            if paradigm == "nli_cross_encoder":
                inp, msk = padded([p for ex in batch for p in ex["pairs"]])
                types = {}
                if second_type:
                    starts = torch.tensor([[s] for ex in batch for s in ex["starts"]], device=device)
                    second = torch.arange(inp.size(1), device=device) >= starts
                    types["token_type_ids"] = second.long() * second_type
                raw_out = model(input_ids=inp, attention_mask=msk, **types).logits
                per_window: list[torch.Tensor] = []
                cursor = 0
                for ex in batch:
                    n_hyps = len(ex["pairs"]) // ex["n_windows"]
                    for _ in range(ex["n_windows"]):
                        chunk = raw_out[cursor : cursor + n_hyps].float()
                        cursor += n_hyps
                        if ex["bare_noul"]:
                            non_ent = torch.logsumexp(chunk[0, non_entail_indices], dim=0)
                            per_window.append(torch.stack([non_ent, chunk[0, entail_idx]]))
                        elif ex["target_kind"] == "multi_label":
                            per_window.append(chunk[:, entail_idx] - chunk[:, not_entail_idx])
                        else:
                            per_window.append(chunk[:, entail_idx])
                return pool_examples(per_window, batch)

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

        # 9. Differential AdamW optimizer (fused on CUDA) & auto-fit batch size
        lr_lora = float(hp.get("lr_lora", 1.5e-4 if mode != "full" else 2e-5))
        lr_head = float(args.lr_head if args.lr_head is not None else hp.get("lr_head", 1.0e-4))
        weight_decay = float(hp.get("weight_decay", 0.01))
        no_decay = ("bias", "LayerNorm", "layer_norm", "norm")

        head_markers = (
            "scorer", "type_emb", "classifier", "pooler", "head", "decoder", "modules_to_save"
        )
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
        if device.type == "cuda":
            try:
                optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), fused=True)
            except RuntimeError:
                optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98))
        else:
            optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98))

        # Resolve batch_size and grad_accum (supporting `--batch-size auto` / explicit `--batch-size N`).
        user_pinned_bs = False
        auto_fit_bs = False
        if args.smoke_test:
            batch_size, grad_accum = 4, 1
        else:
            raw_bs = args.batch_size if args.batch_size is not None else hp.get("batch_size")
            if args.batch_size is not None:
                if str(args.batch_size).strip().lower() in ("auto", "0"):
                    auto_fit_bs = True
                    batch_size = 16
                else:
                    try:
                        batch_size = int(args.batch_size)
                    except ValueError:
                        raise SystemExit(
                            f"--batch-size must be >= 1 or 'auto', not {args.batch_size!r}"
                        ) from None
                    if batch_size < 1:
                        raise SystemExit(f"--batch-size must be >= 1 or 'auto', not {args.batch_size!r}")
                    user_pinned_bs = True
            elif raw_bs is None or str(raw_bs).strip().lower() in ("auto", "0") or hp.get("batch_size_auto"):
                auto_fit_bs = True
                batch_size = 16
            else:
                batch_size = max(int(raw_bs), 1)
            raw_ga = args.grad_accum if args.grad_accum is not None else hp.get("grad_accum", 2)
            grad_accum = max(int(raw_ga), 1)

        # Peek checkpoint batch_size/grad_accum when resuming an auto-fit run.
        resumed_state: dict[str, Any] | None = None
        if resumed:
            state_path = last_ckpt / "trainer_state.pt"
            try:
                resumed_state = torch.load(str(state_path), map_location="cpu", weights_only=True)
            except Exception as e:
                raise SystemExit(
                    f"Refusing {state_path}: it does not load as tensors and plain values ({e}). "
                    f"Delete {last_ckpt} to train from the start."
                ) from None
            if auto_fit_bs and "batch_size" in resumed_state:
                batch_size = int(resumed_state["batch_size"])
                if args.grad_accum is None and "grad_accum" in resumed_state:
                    grad_accum = int(resumed_state["grad_accum"])

        # Temporary `progress` stub for probing before full initialization.
        progress = SimpleNamespace(pass_size=batch_size, rank_chunk_seqs=max(batch_size * 2, 16))
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        # Zero-sync per-question training-loss accumulators on `device`, flushed only when
        # emitting `step` events (every `STEP_EVENT_STEPS` / 2 s) so throughput is unaffected.
        q_names_all = [qid for qid, _ in train_store.schema_items]
        qid_to_slot = {qid: idx for idx, qid in enumerate(q_names_all)}
        q_loss_sum_t = torch.zeros(max(len(q_names_all), 1), device=device, dtype=torch.float32)
        q_loss_cnt_t = torch.zeros(max(len(q_names_all), 1), device=device, dtype=torch.float32)

        def record_batch_q_losses(per_ex_loss: torch.Tensor, batch: list[dict[str, Any]]) -> None:
            if not q_names_all or not batch:
                return
            slots = [qid_to_slot.get(ex["qid"], -1) for ex in batch]
            if all(s >= 0 for s in slots) and len(slots) == per_ex_loss.numel():
                idx_t = torch.tensor(slots, device=device, dtype=torch.long)
                vals = per_ex_loss.detach().float()
                finite = torch.isfinite(vals)
                q_loss_sum_t.index_add_(0, idx_t, torch.where(finite, vals, torch.zeros_like(vals)))
                q_loss_cnt_t.index_add_(0, idx_t, finite.float())

        def flush_train_q_losses() -> dict[str, float] | None:
            if not q_names_all:
                return None
            sums = q_loss_sum_t.detach().cpu().tolist()
            cnts = q_loss_cnt_t.detach().cpu().tolist()
            q_loss_sum_t.zero_()
            q_loss_cnt_t.zero_()
            out = {
                qid: round(s / c, 6)
                for qid, s, c in zip(q_names_all, sums, cnts)
                if c > 0.0 and math.isfinite(s / c)
            }
            return out or None

        def pass_loss(
            batch: list[dict[str, Any]],
            fast_tensors: dict[str, Any] | None = None,
            record_q_loss: bool = False,
        ) -> torch.Tensor:
            """Vectorized mean loss of one forward pass, with optional R-Drop second pass."""
            logits_1 = forward_batch_logits(batch, fast_tensors)
            t1 = compute_batch_task_losses(logits_1, batch, label_smoothing, class_weights, focal_gamma)
            per_ex_1 = apply_batch_distill_and_weights(
                t1, logits_1, batch, distill["alpha"], distill["temp"]
            )
            loss_1 = per_ex_1.mean()
            if rdrop_alpha <= 0.0:
                if record_q_loss:
                    record_batch_q_losses(per_ex_1, batch)
                return loss_1
            logits_2 = forward_batch_logits(batch, fast_tensors)
            t2 = compute_batch_task_losses(logits_2, batch, label_smoothing, class_weights, focal_gamma)
            per_ex_2 = apply_batch_distill_and_weights(
                t2, logits_2, batch, distill["alpha"], distill["temp"]
            )
            loss_2 = per_ex_2.mean()
            if record_q_loss:
                record_batch_q_losses(0.5 * (per_ex_1 + per_ex_2), batch)
            kl = compute_batch_rdrop_kl(logits_1, logits_2)
            return 0.5 * (loss_1 + loss_2) + rdrop_alpha * kl

        def probe_batch_fits(cand_bs: int, probe_pool: list[int]) -> tuple[bool, float, float]:
            """Dry forward+backward probe at `cand_bs` without modifying weights or RNG."""
            sel = [probe_pool[i % len(probe_pool)] for i in range(cand_bs)]
            batch_m, fast_t = collate_batch(train_store, sel)
            py_s, th_s = random.getstate(), torch.get_rng_state()
            cu_s = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
            total_vram = torch.cuda.get_device_properties(device).total_memory
            model.train()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            ok = False
            peak_bytes = 0
            tok_per_s = 0.0
            try:
                # 1 warmup + 2 timed iterations
                with autocast():
                    loss = pass_loss(batch_m, fast_t)
                loss.backward()
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize(device)
                tok_before = interval.tokens
                t0 = time.perf_counter()
                for _ in range(2):
                    with autocast():
                        loss = pass_loss(batch_m, fast_t)
                    loss.backward()
                    optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize(device)
                dt = max(time.perf_counter() - t0, 1e-6)
                peak_bytes = torch.cuda.max_memory_allocated(device)
                tok_per_s = (interval.tokens - tok_before) / dt
                ok = peak_bytes <= int(0.62 * total_vram)
            except RuntimeError as e:
                if not is_out_of_memory(e):
                    raise
                ok = False
            finally:
                optimizer.zero_grad(set_to_none=True)
                na_cache.clear()
                torch.cuda.empty_cache()
                random.setstate(py_s)
                torch.set_rng_state(th_s)
                if cu_s is not None:
                    torch.cuda.set_rng_state(cu_s, device)
                interval.tokens = 0
            return ok, tok_per_s, peak_bytes / (1024**3)

        coalesce_pass_size = batch_size
        if device.type == "cuda" and not args.smoke_test and not has_primitives:
            # Build a deterministic high-percentile probe pool (~p90-p95 lengths from sample).
            sorted_sample = sorted(sample_idxs, key=lambda idx: train_store.ex_approx_len[idx], reverse=True)
            top_cut = max(len(sorted_sample) // 20, 0)
            probe_pool = sorted_sample[top_cut : top_cut + 128] or sorted_sample
            if auto_fit_bs and not resumed:
                n_ex = len(train_store)
                max_cand = 128 if n_ex >= 4000 else max(min(32, n_ex // 8), 4)
                candidates = [c for c in (8, 16, 24, 32, 48, 64, 96, 128) if c <= max_cand] or [max(min(n_ex, 8), 1)]
                best_cand, best_tps, best_gb = candidates[0], 0.0, 0.0
                fitted_results: list[tuple[int, float, float]] = []
                for cand in candidates:
                    ok, tps, pgb = probe_batch_fits(cand, probe_pool)
                    if not ok:
                        break
                    fitted_results.append((cand, tps, pgb))
                if not fitted_results:
                    for cand in (4, 2, 1):
                        if cand < candidates[0]:
                            ok, tps, pgb = probe_batch_fits(cand, probe_pool)
                            if ok:
                                fitted_results.append((cand, tps, pgb))
                                break
                    if not fitted_results:
                        best_cand, best_tps, best_gb = 1, 0.0, 0.0
                if fitted_results:
                    peak_tps = max(r[1] for r in fitted_results)
                    # Prefer larger batches (up to 64) that keep >= 78% of eager peak tok/s so the
                    # GPU stays saturated (>= 85% util) and compiled steps amortize host overhead.
                    viable = [r for r in fitted_results if r[0] <= 64 and r[1] >= 0.78 * peak_tps]
                    best_cand, best_tps, best_gb = (viable or fitted_results)[-1]
                batch_size = best_cand
                if args.grad_accum is None and not hp.get("grad_accum_explicit"):
                    grad_accum = 1 if batch_size >= 16 else max(16 // batch_size, 1)
                coalesce_pass_size = batch_size
                print(
                    f"[info] auto-fit GPU batch_size={batch_size}, grad_accum={grad_accum} "
                    f"(effective {batch_size * grad_accum}, probe {best_tps:.0f} tok/s, "
                    f"{best_gb:.2f}/{hw.vram_gb:.1f} GB VRAM)",
                    file=sys.stderr,
                )
            elif not user_pinned_bs and grad_accum > 1:
                eff_bs = batch_size * grad_accum
                ok, _, _ = probe_batch_fits(eff_bs, probe_pool)
                if ok:
                    coalesce_pass_size = eff_bs

        epochs = 1 if args.smoke_test else max(int(hp.get("epochs", 5)), 1)
        steps_per_epoch = max(math.ceil(len(train_store) / (batch_size * grad_accum)), 1)
        raw_max_steps = args.max_steps if args.max_steps is not None else hp.get("max_steps")
        max_steps_val: int | None = None
        if raw_max_steps is not None:
            max_steps_val = int(raw_max_steps)
            if max_steps_val < 1:
                raise SystemExit(f"--max-steps must be >= 1, not {raw_max_steps!r}")
        total_steps = min(3, steps_per_epoch) if args.smoke_test else epochs * steps_per_epoch
        if max_steps_val is not None:
            total_steps = min(total_steps, max_steps_val)
        warmup_steps = max(int(total_steps * float(hp.get("warmup_ratio", 0.08))), 1)

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(max(warmup_steps, 1))
            prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        def fit_memory(run: Any) -> Any:
            """`run()`, un-coalescing or halving examples per pass (or rank candidate chunks) on OOM."""
            nonlocal coalesce_pass_size
            while True:
                try:
                    return run()
                except RuntimeError as e:
                    if not is_out_of_memory(e):
                        raise
                    can_uncoalesce = coalesce_pass_size > progress.pass_size
                    can_halve_pass = progress.pass_size > max(batch_size // 8, 1)
                    can_halve_rank = has_rank and progress.rank_chunk_seqs > 1
                    if not can_uncoalesce and not can_halve_pass and not can_halve_rank:
                        raise
                # Not in the except clause: the exception keeps the tensors of the failed pass alive.
                optimizer.zero_grad(set_to_none=True)
                if torch.accelerator.is_available():
                    torch.accelerator.empty_cache()
                if coalesce_pass_size > progress.pass_size:
                    coalesce_pass_size = progress.pass_size
                    passes = math.ceil(batch_size / progress.pass_size) * grad_accum
                    print(
                        f"[warn] Out of GPU memory at step {progress.global_step} on coalesced pass; "
                        f"running {passes} passes of {progress.pass_size} example(s) per step.",
                        file=sys.stderr,
                    )
                    emit("oom_backoff", batch_size=progress.pass_size, grad_accum=passes)
                elif progress.pass_size > max(batch_size // 8, 1):
                    progress.pass_size //= 2
                    coalesce_pass_size = min(coalesce_pass_size, progress.pass_size)
                    passes = math.ceil(batch_size / progress.pass_size) * grad_accum
                    print(
                        f"[warn] Out of GPU memory at step {progress.global_step}. Each optimizer step now takes "
                        f"{passes} passes of {progress.pass_size} example(s), which add up to the same gradient.",
                        file=sys.stderr,
                    )
                    emit("oom_backoff", batch_size=progress.pass_size, grad_accum=passes)
                elif has_rank and progress.rank_chunk_seqs > 1:
                    progress.rank_chunk_seqs = max(progress.rank_chunk_seqs // 2, 1)
                    print(
                        f"[warn] Out of GPU memory at step {progress.global_step} on rank candidates; "
                        f"chunking to {progress.rank_chunk_seqs} sequence(s) per pass.",
                        file=sys.stderr,
                    )

        compiled_layers = False

        def maybe_compile_layers() -> None:
            nonlocal compiled_layers
            if (
                compiled_layers
                or device.type != "cuda"
                or args.smoke_test
                or args.no_compile
                or grad_checkpointing
                or len(train_store) * epochs < 50_000
            ):
                return
            try:
                if torch.cuda.get_device_capability(device) < (7, 0):
                    return
                if not any(shutil.which(cc) for cc in ("gcc", "g++", "clang", "cc")):
                    print(
                        "[info] torch.compile skipped (no C compiler in PATH); continuing in eager mode.",
                        file=sys.stderr,
                    )
                    return
                import triton  # noqa: F401

                layer_lists = []
                for attr in ("layers", "layer"):
                    cand = getattr(hf_encoder, attr, None)
                    if isinstance(cand, nn.ModuleList) and len(cand) > 0:
                        layer_lists.append(cand)
                if paradigm == "laya_joint_decision":
                    inner = model.base_model.model if hasattr(model, "base_model") else model
                    if hasattr(inner, "head") and isinstance(getattr(inner.head, "layers", None), nn.ModuleList):
                        layer_lists.append(inner.head.layers)
                if not layer_lists:
                    return
                with contextlib.suppress(Exception):
                    torch._dynamo.config.suppress_errors = True
                for mlist in layer_lists:
                    for layer in mlist:
                        layer.compile(dynamic=True)
                compiled_layers = True
                print("[info] Enabled per-layer torch.compile(dynamic=True) on CUDA.", file=sys.stderr)
            except Exception as e:
                print(f"[warn] torch.compile skipped ({e}); continuing in eager mode.", file=sys.stderr)

        def eager_ctx() -> Any:
            if compiled_layers and hasattr(torch, "compiler") and hasattr(torch.compiler, "set_stance"):
                return torch.compiler.set_stance("force_eager")
            return contextlib.nullcontext()

        @torch.no_grad()
        def score_examples(store: ExampleStore) -> tuple[list[float], list[Any]]:
            """Batched task losses and (option logits, example) pairs without per-example syncs."""
            na_cache.clear()
            losses: list[float] = []
            scored: list[tuple[list[float], dict[str, Any]]] = []
            eval_bs = max(progress.pass_size, 1)
            n_eval = len(store)
            with eager_ctx():
                for start_i in range(0, n_eval, eval_bs):
                    idxs = list(range(start_i, min(start_i + eval_bs, n_eval)))
                    batch, fast_t = collate_batch(store, idxs)
                    with autocast():
                        logits_out = forward_batch_logits(batch, fast_t)
                        batch_losses_t = compute_batch_task_losses(
                            logits_out, batch, label_smoothing, None, 0.0
                        )
                    losses.extend(batch_losses_t.detach().float().cpu().tolist())
                    if isinstance(logits_out, torch.Tensor):
                        z_cpu = logits_out.detach().float().cpu()
                        if not bool(torch.isfinite(z_cpu).all()):
                            raise Diverged(
                                f"The model's logits are NaN or infinite after {progress.global_step} steps."
                            )
                        for row_z, ex in zip(z_cpu.tolist(), batch):
                            scored.append((row_z, ex))
                    else:
                        for lg, ex in zip(logits_out, batch):
                            z_list = lg.detach().float().cpu().tolist()
                            if not all(map(math.isfinite, z_list)):
                                raise Diverged(
                                    f"The model's logits are NaN or infinite after {progress.global_step} steps."
                                )
                            scored.append((z_list, ex))
            na_cache.clear()
            return losses, scored

        def evaluate_examples(
            store: ExampleStore,
        ) -> tuple[dict[str, float], dict[str, list[tuple[list[float], int]]], dict[str, dict[str, Any]]]:
            model.eval()
            raw_losses, scored = fit_memory(lambda: score_examples(store))
            metrics, buckets = validation_metrics(scored, parts)
            losses = raw_losses
            if paradigm == "direct_classifier":
                nlls = {bucket: calibrated_nll(samples) for bucket, samples in buckets.items()}
                losses = [nlls.get(ex.get("bucket"), loss) for loss, (_, ex) in zip(raw_losses, scored)]
            per_q = per_question_validation_metrics(scored, raw_losses, parts)
            return {"nll": round(sum(losses) / max(len(losses), 1), 6), **metrics}, buckets, per_q

        def build_epoch_schedule(store: ExampleStore, ep_seed: int) -> tuple[array, array, array]:
            """Deterministic length-grouped epoch schedule in compact C arrays (~17 MB for 2.09M
            examples). Every index 0..N-1 appears in exactly one batch per epoch."""
            n = len(store)
            g = torch.Generator()
            g.manual_seed(ep_seed)
            perm_t = torch.randperm(n, generator=g, dtype=torch.int32)
            perm = array("I")
            perm.frombytes(memoryview(perm_t.numpy()).cast("B"))
            del perm_t

            mega = batch_size * 16
            approx_len = store.ex_approx_len
            row_key = store.ex_row_key
            sorted_perm = array("I")
            batch_meta: list[tuple[int, int]] = []
            for i in range(0, n, mega):
                chunk = list(perm[i : i + mega])
                chunk.sort(key=lambda idx: (approx_len[idx], row_key[idx]), reverse=True)
                base_off = len(sorted_perm)
                sorted_perm.extend(chunk)
                for j in range(0, len(chunk), batch_size):
                    batch_meta.append((base_off + j, min(batch_size, len(chunk) - j)))
            rng = random.Random(ep_seed ^ 0x9E3779B9)
            rng.shuffle(batch_meta)
            return (
                sorted_perm,
                array("I", (s for s, _ in batch_meta)),
                array("I", (ln for _, ln in batch_meta)),
            )

        def head_tensors() -> dict[str, torch.Tensor]:
            return {
                f"heads.{k}": v.detach().float().cpu().contiguous()
                for k, v in model.heads.state_dict().items()
            }

        def sync_cuda_boundary() -> None:
            if device.type == "cuda":
                torch.cuda.synchronize(device)

        activity = ActivityTracker()
        gpu_util_samples: list[float] = []
        tok_per_sec_samples: list[float] = []
        peak_vram_gb_seen: float = 0.0

        def sample_gpu_fields() -> dict[str, Any]:
            nonlocal peak_vram_gb_seen
            gf = gpu_fields()
            if gf.get("gpu_util_pct") is not None:
                gpu_util_samples.append(float(gf["gpu_util_pct"]))
            if gf.get("gpu_vram_gb") is not None:
                peak_vram_gb_seen = max(peak_vram_gb_seen, float(gf["gpu_vram_gb"]))
            return gf

        def median_of(vals: list[float]) -> float | None:
            if not vals:
                return None
            s = sorted(vals)
            mid = len(s) // 2
            m = s[mid] if len(s) % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])
            return round(m, 2)

        def environment() -> dict[str, Any]:
            env_out: dict[str, Any] = {
                "gpu_name": hw.gpu_name,
                "vram_gb": hw.vram_gb,
                "driver_version": hw.driver,
                "torch_version": torch.__version__,
                "wall_time_secs": round(time.monotonic() - events.started, 2),
                "activity_secs": activity.snapshot(),
                "eval_passes": int(getattr(progress, "eval_passes", 0)),
            }
            if gpu_util_samples:
                env_out["median_gpu_util_pct"] = median_of(gpu_util_samples)
                env_out["peak_gpu_util_pct"] = round(max(gpu_util_samples), 2)
            if peak_vram_gb_seen > 0.0:
                env_out["peak_vram_gb"] = round(peak_vram_gb_seen, 2)
            elif device.type == "cuda":
                env_out["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
            if tok_per_sec_samples:
                env_out["median_tok_per_sec"] = round(median_of(tok_per_sec_samples) or 0.0, 1)
            rss_gb = peak_host_rss_gb()
            if rss_gb is not None:
                env_out["peak_host_rss_gb"] = rss_gb
            return env_out

        if args.eval_steps:
            eval_every = max(args.eval_steps, 1)
        elif total_steps >= 20:
            eval_every = max(round(total_steps / 20), 1)
        else:
            eval_every = max(steps_per_epoch // 2, 1)
        if args.patience <= 0:
            patience = 0
        elif eval_every * 2 < steps_per_epoch:
            patience = max(args.patience, int(math.ceil(1.5 * steps_per_epoch / max(eval_every, 1))))
        else:
            patience = args.patience
        # Never count bad evals before 1 full epoch finishes; direct_classifier keeps its 1/3-run floor too.
        count_bad_from = max(steps_per_epoch, total_steps // 3 if paradigm == "direct_classifier" else 0)
        flags = {k: settings[k] for k in ("chunking", "class_weights", "focal_gamma", "distill")}
        flags |= {"max_len": max_seq_len, "head_max_len": head_max_len, "lr_head": lr_head}
        flags |= {"eval_every": eval_every, "patience": patience, "smoke_test": args.smoke_test}
        flags |= {"batch_size": batch_size, "grad_accum": grad_accum}
        flags |= {
            "val_sample_rows": val_sample_rows,
            "max_train_rows": max_train_rows_id,
            "max_steps": max_steps_val,
        }
        if paradigm == "direct_classifier":
            flags["val_loss"] = "calibrated"
        identity = {
            "run_id": bundle["run_id"],
            "bundle_manifest_sha256": bundle_sha256(bundle),
            "flags": flags,
            "base_sha256": sha256_file(base_dir / "model.safetensors"),
            "total_steps": total_steps,
        }
        progress = SimpleNamespace(
            epoch=0,
            batch_idx=0,
            global_step=0,
            best_val_nll=math.inf,
            best_val_metrics=None,
            best_val_per_question=None,
            best_step=0,
            bad_evals=0,
            val_pre_train=None,
            val_pre_train_per_question=None,
            eval_passes=0,
            window_loss=0.0,
            window_batches=0,
            history=[],
            pass_size=batch_size,
            rank_chunk_seqs=max(batch_size * 2, 16),
        )
        best_state_cpu: dict[str, torch.Tensor] | None = None
        saved = SimpleNamespace(at=time.monotonic(), secs=0.0)

        def emit(event: str, **fields: Any) -> None:
            events.step = progress.global_step
            events.emit(event, **fields)

        def val_fields(m: dict[str, float]) -> dict[str, float]:
            names = {"nll": "val_loss", "true_nll": "val_true_nll", "accuracy": "val_acc"}
            names |= {"macro_f1": "val_macro_f1", "ece": "val_ece"}
            return {event_key: m[k] for k, event_key in names.items()}

        def finish(manifest: dict[str, Any], **more: Any) -> int:
            results = manifest["results"]
            if args.metrics_out:
                metrics = {"run_id": manifest["run_id"], **results, **manifest["environment"]}
                Path(args.metrics_out).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            done_extra: dict[str, Any] = {}
            if results.get("val_best_per_question"):
                done_extra["per_question"] = results["val_best_per_question"]
            if manifest.get("environment", {}).get("activity_secs"):
                done_extra["activity_secs"] = manifest["environment"]["activity_secs"]
            emit(
                "done",
                total_steps=total_steps,
                **val_fields(results["val_best_raw"]),
                best_step=results["best_step"],
                **done_extra,
                **more,
            )
            if results["best_step"] == 0:
                print(
                    "WARNING: No validation was better than the base model's, so the exported model IS the "
                    "base model, with a calibration of its own (best_step 0). Try more data, more epochs, or "
                    "another --lr, and check the labels of val.",
                    file=sys.stderr,
                    flush=True,
                )
            for left in (last_ckpt, old_ckpt, tmp_ckpt):
                shutil.rmtree(left, ignore_errors=True)
            return 0

        def save_adapter(directory: Path) -> None:
            export_model.save_pretrained(
                str(directory), safe_serialization=True, save_embedding_layers=False
            )

        def save_checkpoint() -> float:
            sync_cuda_boundary()
            saved.at = time.monotonic()
            elapsed_wall_secs = environment()["wall_time_secs"]
            for stale in (tmp_ckpt, old_ckpt):
                if stale.exists():
                    shutil.rmtree(stale)
            tmp_ckpt.mkdir(parents=True)
            if mode in ("lora", "dora"):
                save_adapter(tmp_ckpt)
                if paradigm == "direct_classifier":
                    save_file(head_tensors(), str(tmp_ckpt / "direct_head.safetensors"))
            else:
                save_file(tensors_to_save(model.state_dict()), str(tmp_ckpt / "model.safetensors"))
            if best_state_cpu is not None:
                save_file(best_state_cpu, str(tmp_ckpt / "best_state.safetensors"))
            torch.save(
                {
                    **identity,
                    **vars(progress),
                    "batch_size": batch_size,
                    "grad_accum": grad_accum,
                    "elapsed_wall_secs": elapsed_wall_secs,
                    "activity_secs": activity.snapshot(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "py_rng": random.getstate(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng_all": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                    "mps_rng": torch.mps.get_rng_state() if device.type == "mps" else None,
                },
                str(tmp_ckpt / "trainer_state.pt"),
            )
            about = {
                "run_id": bundle["run_id"],
                "step": progress.global_step,
                "total_steps": total_steps,
                "wall_time_secs": elapsed_wall_secs,
            }
            (tmp_ckpt / "checkpoint.json").write_text(json.dumps(about), encoding="utf-8")
            for path in tmp_ckpt.iterdir():
                with path.open("rb") as f:
                    os.fsync(f.fileno())
            if last_ckpt.exists():
                os.replace(last_ckpt, old_ckpt)
            os.replace(tmp_ckpt, last_ckpt)
            shutil.rmtree(old_ckpt, ignore_errors=True)
            emit("checkpoint")
            if args.on_checkpoint_cmd:
                env = {**os.environ, "PYTHONSAFEPATH": USER_SAFE_PATH}
                code = subprocess.run(args.on_checkpoint_cmd, shell=True, check=False, env=env).returncode
                if code:
                    print(
                        f"[warn] --on-checkpoint-cmd exited with {code} after step {progress.global_step}.",
                        file=sys.stderr,
                    )
            saved.secs = time.monotonic() - saved.at
            activity.add("checkpoints", saved.secs)
            return elapsed_wall_secs

        if args.resume and (done := finished_run(artifacts_dir, identity)):
            progress.global_step = done["results"]["last_step"]
            events.started = time.monotonic() - done["environment"]["wall_time_secs"]
            events.open(events_path, bundle["run_id"], progress.global_step)
            print(f"Run {bundle['run_id']} is trained already: {artifacts_dir}", flush=True)
            if args.merge_full and not (artifacts_dir / "model.safetensors").exists():
                print(f"For merged weights: lemmata finetune merge --adapter {artifacts_dir} --output <dir>")
            return finish(done, already_complete=True)

        if resumed:
            assert resumed_state is not None
            st = resumed_state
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
            progress = SimpleNamespace(**{k: st.get(k, v) for k, v in vars(progress).items()})
            if progress.best_val_nll < math.inf:
                best_state_cpu = load_file(str(last_ckpt / "best_state.safetensors"))
            optimizer.load_state_dict(st["optimizer"])
            scheduler.load_state_dict(st["scheduler"])
            if st["scaler"]:
                scaler.load_state_dict(st["scaler"])
            random.setstate(st["py_rng"])
            torch.set_rng_state(st["torch_rng"])
            if device.type == "cuda" and st["cuda_rng_all"]:
                torch.cuda.set_rng_state(st["cuda_rng_all"][0], device)
            if device.type == "mps" and st.get("mps_rng") is not None:
                torch.mps.set_rng_state(st["mps_rng"])
            prev_wall = float(st["elapsed_wall_secs"])
            manifest_path = artifacts_dir / "training_manifest.json"
            if manifest_path.exists():
                with contextlib.suppress(OSError, ValueError, TypeError, KeyError):
                    prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    if prev_manifest.get("status") == "interrupted_resumable":
                        prev_wall = max(prev_wall, float(prev_manifest["environment"]["wall_time_secs"]))
            events.started -= prev_wall
            if isinstance(st.get("activity_secs"), dict):
                activity = ActivityTracker(st["activity_secs"])
            start_events(progress.global_step)
            print(
                f"Resuming from {last_ckpt}: epoch {progress.epoch}, step {progress.global_step}", flush=True
            )
        elif args.resume:
            print(
                f"WARNING: --resume found no checkpoint in {last_ckpt}; training starts from scratch.",
                file=sys.stderr,
                flush=True,
            )
            start_events()

        batches_per_epoch = math.ceil(len(train_store) / batch_size)
        history_path = artifacts_dir / "metrics_history.jsonl"
        history_path.write_text("".join(json.dumps(r) + "\n" for r in progress.history), encoding="utf-8")

        trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}

        def snapshot_trainable_cpu() -> dict[str, torch.Tensor]:
            return tensors_to_save(
                {k: v for k, v in model.state_dict().items() if k in trainable_names or mode == "full"}
            )

        eta_tracker = RealSpeedEta(first_step=progress.global_step)

        def eval_if_due() -> bool:
            nonlocal best_state_cpu
            step = progress.global_step
            last_step = step >= total_steps
            if step % eval_every != 0 and not last_step:
                return False
            if not (progress.history and progress.history[-1]["step"] == step):
                sync_cuda_boundary()
                ev_t0 = time.monotonic()
                val_m, _, val_pq = evaluate_examples(val_eval_store)
                sync_cuda_boundary()
                ev_dt = time.monotonic() - ev_t0
                eta_tracker.record_eval(ev_dt)
                activity.add("validation", ev_dt)
                progress.eval_passes += 1
                rec = {
                    "step": step,
                    "epoch": round(progress.epoch + progress.batch_idx / batches_per_epoch, 4),
                    "train_loss": round(progress.window_loss / max(progress.window_batches, 1), 6),
                    "lr": round(float(scheduler.get_last_lr()[0]), 8),
                    **{f"val_{k}": v for k, v in val_m.items()},
                    **({"per_question": val_pq} if val_pq else {}),
                }
                progress.window_loss, progress.window_batches = 0.0, 0
                progress.history.append(rec)
                with history_path.open("a", encoding="utf-8") as hf:
                    hf.write(json.dumps(rec) + "\n")
                is_best = val_m["nll"] < progress.best_val_nll - 1e-5
                if is_best:
                    progress.best_val_nll = val_m["nll"]
                    progress.best_val_metrics = val_m
                    progress.best_val_per_question = val_pq
                    progress.best_step = step
                    progress.bad_evals = 0
                    best_state_cpu = snapshot_trainable_cpu()
                elif patience > 0 and step >= count_bad_from:
                    progress.bad_evals += 1
                emit(
                    "eval",
                    **val_fields(val_m),
                    is_best=is_best,
                    bad_evals=progress.bad_evals,
                    patience=patience,
                    **({"per_question": val_pq} if val_pq else {}),
                    activity_secs=activity.snapshot(),
                )
            return last_step or (patience > 0 and progress.bad_evals >= patience and not args.smoke_test)

        def backward_chunked_rank(ex: dict[str, Any], weight_scale: float) -> torch.Tensor:
            """Exact two-pass chunked backward for a `rank` row with many candidates: matches
            unchunked loss and parameter gradients while bounding peak memory to `rank_chunk_seqs`."""
            n_c = ex["n_cands"]
            n_w = ex["n_state_windows"]
            c_step = max(progress.rank_chunk_seqs // max(n_w, 1), 1)
            chunks = [(c0, min(c0 + c_step, n_c)) for c0 in range(0, n_c, c_step)]
            has_mps_rng = (
                device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "get_rng_state")
            )
            saved_rng: list[tuple[Any, Any, Any]] = []
            z_parts: list[torch.Tensor] = []
            with torch.no_grad():
                for c0, c1 in chunks:
                    saved_rng.append(
                        (
                            torch.get_rng_state(),
                            torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                            torch.mps.get_rng_state() if has_mps_rng else None,
                        )
                    )
                    with autocast():
                        z_parts.append(rank_chunk_logits(ex, c0, c1))
            z_all = torch.cat(z_parts, dim=0)
            z_leaf = z_all.detach().requires_grad_(True)
            loss_unscaled = primitive_loss(z_leaf, ex) * float(ex["weight"])
            loss_for_grad = loss_unscaled * weight_scale
            (grad_z,) = torch.autograd.grad(loss_for_grad, z_leaf)
            for (c0, c1), (th_s, cu_s, mps_s) in zip(chunks, saved_rng):
                torch.set_rng_state(th_s)
                if cu_s is not None:
                    torch.cuda.set_rng_state(cu_s, device)
                if mps_s is not None:
                    torch.mps.set_rng_state(mps_s)
                with autocast():
                    z_chunk = rank_chunk_logits(ex, c0, c1)
                    surrogate = (z_chunk * grad_z[c0:c1]).sum()
                scaler.scale(surrogate).backward()
            return loss_unscaled.detach()

        inline_collate_secs = 0.0

        def accumulate(
            group_idx_lists: list[list[int]],
            prefetched: tuple[list[dict[str, Any]], dict[str, Any] | None] | None = None,
        ) -> list[float]:
            """Sum gradients of one optimizer step, returning one scalar loss per batch in `group`."""
            nonlocal inline_collate_secs
            # Fast coalesced path: when `coalesce_pass_size >= total examples` and all batches in
            # `group` have equal size (and OOM hasn't backed off `pass_size`), run 1 GPU pass!
            if (
                prefetched is not None
                and progress.pass_size == batch_size
                and len(group_idx_lists) > 1
                and coalesce_pass_size >= sum(len(b) for b in group_idx_lists)
                and len({len(b) for b in group_idx_lists}) == 1
            ):
                batch_m, fast_t = prefetched
                with autocast():
                    loss = pass_loss(batch_m, fast_t, record_q_loss=True)
                scaler.scale(loss).backward()
                val = float(loss.detach().item())
                return [val] * len(group_idx_lists)

            if (
                prefetched is not None
                and len(group_idx_lists) == 1
                and progress.pass_size >= len(group_idx_lists[0])
            ):
                batch_m, fast_t = prefetched
                with autocast():
                    loss = pass_loss(batch_m, fast_t, record_q_loss=True)
                scaler.scale(loss).backward()
                return [float(loss.detach().item())]

            loss_tensors: list[torch.Tensor] = []
            n_grp = len(group_idx_lists)
            for b_idxs in group_idx_lists:
                b_len = len(b_idxs)
                b_loss_acc: torch.Tensor | None = None
                for i in range(0, b_len, progress.pass_size):
                    part_idxs = b_idxs[i : i + progress.pass_size]
                    c_t0 = time.monotonic()
                    part_m, fast_t = collate_batch(train_store, part_idxs)
                    inline_collate_secs += time.monotonic() - c_t0
                    # Split out huge `rank` examples so they run with exact chunked backward.
                    big_ranks = [
                        ex for ex in part_m if ex["qtype"] == "rank" and ex["n_windows"] > progress.rank_chunk_seqs
                    ]
                    if big_ranks:
                        normal = [ex for ex in part_m if ex not in big_ranks]
                        if normal:
                            with autocast():
                                n_loss = pass_loss(normal, None, record_q_loss=True) * (len(normal) / b_len)
                                scaled = n_loss / n_grp
                            scaler.scale(scaled).backward()
                            b_loss_acc = n_loss.detach() if b_loss_acc is None else b_loss_acc + n_loss.detach()
                        for rex in big_ranks:
                            r_loss = backward_chunked_rank(rex, (1.0 / b_len) / n_grp) * (1.0 / b_len)
                            b_loss_acc = r_loss if b_loss_acc is None else b_loss_acc + r_loss
                    else:
                        with autocast():
                            loss = pass_loss(part_m, fast_t, record_q_loss=True) * (len(part_m) / b_len)
                            scaled_loss = loss / n_grp
                        scaler.scale(scaled_loss).backward()
                        ld = loss.detach()
                        b_loss_acc = ld if b_loss_acc is None else b_loss_acc + ld
                assert b_loss_acc is not None
                loss_tensors.append(b_loss_acc)
            return torch.stack(loss_tensors).float().cpu().tolist()

        def train_to_the_end() -> bool:
            nonlocal best_state_cpu, interval, inline_collate_secs
            # Record setup time up to entering the training loop (excluding step-0 validation).
            activity.add("load_setup", time.monotonic() - setup_t0)
            if not resumed:
                sync_cuda_boundary()
                ev_t0 = time.monotonic()
                progress.val_pre_train, _, progress.val_pre_train_per_question = evaluate_examples(
                    val_eval_store
                )
                sync_cuda_boundary()
                ev_dt = time.monotonic() - ev_t0
                eta_tracker.record_eval(ev_dt)
                activity.add("validation", ev_dt)
                progress.eval_passes += 1
                has_base = paradigm != "direct_classifier"
                if has_base:
                    progress.best_val_nll = progress.val_pre_train["nll"]
                    progress.best_val_metrics = progress.val_pre_train
                    progress.best_val_per_question = progress.val_pre_train_per_question
                    best_state_cpu = snapshot_trainable_cpu()
                base_fields = val_fields(progress.val_pre_train)
                emit(
                    "eval",
                    **base_fields,
                    is_best=has_base,
                    bad_evals=0,
                    patience=patience,
                    **(
                        {"per_question": progress.val_pre_train_per_question}
                        if progress.val_pre_train_per_question
                        else {}
                    ),
                    activity_secs=activity.snapshot(),
                )
            elif eval_if_due():
                return True

            # Compile layers ONCE right before training (after initial eager eval!).
            comp_t0 = time.monotonic()
            maybe_compile_layers()
            activity.add("load_setup", time.monotonic() - comp_t0)

            eta_tracker.first_step = progress.global_step
            interval = new_interval()
            start_epoch, start_batch = progress.epoch, progress.batch_idx

            for epoch in range(start_epoch, epochs):
                sched_t0 = time.monotonic()
                sorted_perm, b_starts, b_lens = build_epoch_schedule(train_store, seed + epoch)
                activity.add("batching_tokens", time.monotonic() - sched_t0)
                n_batches = len(b_starts)
                ep_start = start_batch if epoch == start_epoch else 0
                if ep_start >= n_batches:
                    continue
                model.train()

                # Prefetch collated batches on a background thread on CUDA to overlap tokenization
                # + disk pread + pinned-tensor creation with GPU forward/backward.
                use_prefetch = (
                    device.type == "cuda"
                    and not args.smoke_test
                    and not has_primitives
                    and (n_batches - ep_start) >= 4
                )
                stop_prefetch = threading.Event()
                pref_q: queue.Queue[Any] = queue.Queue(maxsize=12)
                worker: threading.Thread | None = None

                def group_for(at_pos: int) -> list[list[int]]:
                    end_pos = min(at_pos + grad_accum, n_batches)
                    return [
                        list(sorted_perm[b_starts[bi] : b_starts[bi] + b_lens[bi]])
                        for bi in range(at_pos, end_pos)
                    ]

                if use_prefetch:
                    def _prefetch_loop() -> None:
                        try:
                            for at_pos in range(ep_start, n_batches, grad_accum):
                                if stop_prefetch.is_set():
                                    return
                                grp = group_for(at_pos)
                                pref = None
                                cur_pass = progress.pass_size
                                if len(grp) == 1:
                                    if cur_pass >= len(grp[0]):
                                        pref = collate_batch(train_store, grp[0])
                                elif (
                                    cur_pass == batch_size
                                    and coalesce_pass_size >= sum(len(b) for b in grp)
                                    and len({len(b) for b in grp}) == 1
                                ):
                                    flat = [idx for b in grp for idx in b]
                                    pref = collate_batch(train_store, flat)
                                while not stop_prefetch.is_set():
                                    try:
                                        pref_q.put((at_pos, grp, pref), timeout=0.2)
                                        break
                                    except queue.Full:
                                        continue
                        except BaseException as exc:
                            while not stop_prefetch.is_set():
                                try:
                                    pref_q.put(("__err__", exc, None), timeout=0.2)
                                    break
                                except queue.Full:
                                    continue
                        finally:
                            while not stop_prefetch.is_set():
                                try:
                                    pref_q.put(None, timeout=0.2)
                                    break
                                except queue.Full:
                                    continue

                    worker = threading.Thread(target=_prefetch_loop, daemon=True)
                    worker.start()

                try:
                    step_iter: Any
                    if use_prefetch:
                        def _iter_prefetched() -> Any:
                            while True:
                                q_t0 = time.monotonic()
                                item = pref_q.get()
                                activity.add("batching_tokens", time.monotonic() - q_t0)
                                if item is None:
                                    return
                                if item[0] == "__err__":
                                    raise item[1]
                                yield item

                        step_iter = _iter_prefetched()
                    else:
                        step_iter = (
                            (at_pos, group_for(at_pos), None)
                            for at_pos in range(ep_start, n_batches, grad_accum)
                        )

                    for at, group, pref in step_iter:
                        if progress.global_step >= total_steps:
                            return True
                        inline_collate_secs = 0.0
                        step_t0 = time.monotonic()
                        if on_batch is not None:
                            for b_idxs in group:
                                on_batch(epoch, b_idxs, [train_store.ex_row_idx[i] for i in b_idxs])
                        losses = fit_memory(lambda: accumulate(group, pref))
                        if not (use_scaler or all(map(math.isfinite, losses))):
                            raise Diverged(
                                f"The training loss is NaN or infinite after {progress.global_step} steps."
                            )
                        for loss in filter(math.isfinite, losses):
                            progress.window_loss += loss
                            progress.window_batches += 1
                            interval.loss += loss
                            interval.batches += 1
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                        na_cache.clear()
                        progress.epoch, progress.batch_idx = epoch, at + len(group)
                        progress.global_step = events.step = step = progress.global_step + 1

                        now = time.monotonic()
                        step_dt = now - step_t0
                        activity.add("batching_tokens", inline_collate_secs)
                        activity.add("forward_backward", max(step_dt - inline_collate_secs, 0.0))
                        eta_tracker.record_step(step, step_dt)
                        eval_due = step % eval_every == 0 or step >= total_steps
                        secs = max(now - interval.at, 1e-6)
                        if eval_due or step % STEP_EVENT_STEPS == 0 or secs >= STEP_EVENT_SECS:
                            eta_val, eta_src = eta_tracker.estimate(step, total_steps, eval_every)
                            tps = round(interval.tokens / secs)
                            if tps > 0:
                                tok_per_sec_samples.append(float(tps))
                            tq_losses = flush_train_q_losses()
                            emit(
                                "step",
                                total_steps=total_steps,
                                epoch=round(epoch + progress.batch_idx / n_batches, 4),
                                train_loss=round(interval.loss / max(interval.batches, 1), 6),
                                lr=float(scheduler.get_last_lr()[0]),
                                tok_per_sec=tps,
                                eta_s=eta_val,
                                eta_source=eta_src,
                                **({"train_loss_per_question": tq_losses} if tq_losses else {}),
                                activity_secs=activity.snapshot(),
                                **sample_gpu_fields(),
                            )
                            interval = new_interval()

                        if monitor.stop_event.is_set():
                            interrupted(save_checkpoint())
                            return False
                        if eval_if_due():
                            return True
                        if eval_due:
                            model.train()
                        idle = time.monotonic() - saved.at
                        save_due = (eval_due and args.save_every_eval and idle >= 10.0 * saved.secs) or (
                            0.0 < args.save_every_mins * 60.0 <= idle
                        )
                        if save_due:
                            try:
                                save_checkpoint()
                            except Exception as e:
                                shutil.rmtree(tmp_ckpt, ignore_errors=True)
                                print(
                                    f"[warn] No checkpoint at step {step}: {e}. Training goes on.",
                                    file=sys.stderr,
                                )
                        if eval_due or save_due:
                            interval.at, interval.tokens = time.monotonic(), 0
                finally:
                    stop_prefetch.set()
                    if worker is not None:
                        while not pref_q.empty():
                            with contextlib.suppress(queue.Empty):
                                pref_q.get_nowait()
                        worker.join(timeout=5.0)
            return True

        def interrupted(wall_time_secs: float) -> None:
            if any((artifacts_dir / name).exists() for name in EXPORTED_FILES):
                return
            env_now = environment()
            env_now["wall_time_secs"] = round(max(float(env_now["wall_time_secs"]), float(wall_time_secs)), 2)
            interrupted_manifest = {
                "manifest_version": MANIFEST_VERSION,
                "run_id": bundle["run_id"],
                "status": "interrupted_resumable",
                "interruption_reason": monitor.reason,
                "created_by_lemmata_version": bundle.get("created_by_lemmata_version", "0.1.0"),
                "base_model": {**bm, "remote_base_header_sha256": remote_hdr_sha},
                "schema": bundle["schema"],
                "dataset_provenance": {
                    "split_id": bundle.get("split_id"),
                    **split_prov,
                },
                "environment": env_now,
            }
            (artifacts_dir / "training_manifest.json").write_text(
                json.dumps(interrupted_manifest, indent=2), encoding="utf-8"
            )

        diverged = None
        try:
            if not train_to_the_end():
                return EXIT_SPOT_INTERRUPTED
        except Diverged as e:
            advice = "Lower the learning rate (--lr, --lr-head), or check the data for a broken row."
            if progress.global_step == 0:
                advice = "No step was taken yet, so check the base weights and the data."
            if progress.best_step == 0:
                raise SystemExit(f"{e} Nothing better than the start was trained. {advice}") from None
            diverged = f"{e} Training stopped, and the best weights, of step {progress.best_step}, are kept."
            print(f"WARNING: {diverged} {advice}", file=sys.stderr, flush=True)
        except RuntimeError as e:
            if not is_out_of_memory(e):
                raise
            resume = f" `--resume` goes on from {last_ckpt}." if last_ckpt.exists() else ""
            raise SystemExit(
                f"Out of memory at step {progress.global_step} on {hw.gpu_name} ({hw.vram_gb} GB), with "
                f"{progress.pass_size} example(s) of up to {max_seq_len} tokens in one pass. Try "
                "--grad-checkpointing on, a smaller --max-len or --max-windows, --method lora, or a GPU with "
                f"more memory, and check that no other program uses this one.{resume}\n{e}"
            ) from None

        # 10. Restore best validation checkpoint, run final full-val eval if mid-run validation
        # used a fixed sample, and fit post-training temperature scaling on all of `cal`.
        if best_state_cpu is not None:
            model.load_state_dict(best_state_cpu, strict=False)

        val_best_sample: dict[str, Any] | None = None
        val_best_sample_pq: dict[str, Any] | None = None
        full_val_buckets: dict[str, Any] | None = None
        if val_eval_store is not val_store:
            val_best_sample = progress.best_val_metrics
            val_best_sample_pq = progress.best_val_per_question
            sync_cuda_boundary()
            fv_t0 = time.monotonic()
            full_val_m, full_val_buckets, full_val_pq = evaluate_examples(val_store)
            sync_cuda_boundary()
            activity.add("validation", time.monotonic() - fv_t0)
            progress.eval_passes += 1
            progress.best_val_metrics = full_val_m
            progress.best_val_per_question = full_val_pq
            emit(
                "eval",
                **val_fields(full_val_m),
                is_best=True,
                bad_evals=progress.bad_evals,
                patience=patience,
                val_scope="full",
                **({"per_question": full_val_pq} if full_val_pq else {}),
                activity_secs=activity.snapshot(),
            )

        sync_cuda_boundary()
        cal_t0 = time.monotonic()
        if full_val_buckets is not None and cal_store is val_store:
            cal_buckets = full_val_buckets
        else:
            _, cal_buckets, _ = evaluate_examples(cal_store)
        cal_cfg, cal_summary = fit_temperature_buckets(
            cal_buckets, repo_id, "cal_split" if "cal" in indexed_splits else "val_split", multi_label_flag
        )
        sync_cuda_boundary()
        activity.add("validation", time.monotonic() - cal_t0)

        exp_t0 = time.monotonic()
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
            save_adapter(artifacts_dir)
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

        activity.add("checkpoints", time.monotonic() - exp_t0)
        env = environment()
        early_stopped = bool(
            diverged is None
            and patience > 0
            and progress.bad_evals >= patience
            and progress.global_step < total_steps
            and not args.smoke_test
        )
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
                "batch_size": batch_size,
                "grad_accum": grad_accum,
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
                "lr_head": lr_head,
                "examples_per_pass": progress.pass_size,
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
                "gold_rows": train_split_info.gold_rows,
                "teacher_rows": train_split_info.teacher_rows,
                "teacher_soft_rows": train_split_info.teacher_soft_rows,
            },
            "grad_checkpointing": grad_checkpointing,
            "preprocessor": bundle.get("preprocessor"),
            "results": {
                "best_step": progress.best_step,
                "last_step": progress.global_step,
                "total_steps_planned": total_steps,
                "early_stopped": early_stopped,
                "patience": patience,
                "bad_evals": progress.bad_evals,
                "diverged": diverged,
                "val_pre_train": progress.val_pre_train,
                "val_best_raw": progress.best_val_metrics,
                **(
                    {"val_pre_train_per_question": progress.val_pre_train_per_question}
                    if progress.val_pre_train_per_question
                    else {}
                ),
                **(
                    {"val_best_per_question": progress.best_val_per_question}
                    if progress.best_val_per_question
                    else {}
                ),
                **(
                    {"val_best_sample_per_question": val_best_sample_pq}
                    if val_best_sample_pq
                    else {}
                ),
                "val_eval_rows": val_eval_rows,
                "val_total_rows": val_total_rows,
                **({"val_best_sample": val_best_sample} if val_best_sample is not None else {}),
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
        return finish(final_manifest)
    finally:
        for sp in indexed_splits.values():
            sp.close()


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
    bundle: Path,
    paradigm: str,
    mode: str = "lora",
    schema: dict[str, Any] | None = None,
    slug: str = "tiny",
    **hyper: Any,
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
        "base_model": {"checkpoint_slug": slug, "repo_id": "self-test/tiny", "paradigm": paradigm},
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


def train_tiny(
    base: Path, bundle: Path, out: Path, *flags: str, stop_at: int = 0, on_batch: Any = None
) -> int:
    """`run_training` on the CPU, interrupted at optimizer step `stop_at`."""
    argv = ["--cpu", "--local-base-dir", str(base), "--bundle-dir", str(bundle)]
    argv += ["--artifacts-dir", str(out / "artifacts"), "--checkpoints-dir", str(out / "checkpoints")]
    return run_training(
        build_arg_parser().parse_args([*argv, *flags]), StopAtStep(stop_at), on_batch=on_batch
    )


def read_manifest(out: Path) -> dict[str, Any]:
    return json.loads((out / "artifacts" / "training_manifest.json").read_text(encoding="utf-8"))


def read_events(out: Path) -> list[dict[str, Any]]:
    lines = (out / "artifacts" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def self_test_foreign_code() -> int:
    """No Python code that somebody put into the folder of a base or into the current folder runs,
    and a base that transformers can load without that code still trains."""
    from unittest import mock

    tokenizer = {"AutoTokenizer": ["planted.PreTrainedTokenizerFast", None]}
    model = {
        "AutoConfig": "planted.ModernBertConfig",
        "AutoModel": "planted.ModernBertModel",
        "AutoModelForMaskedLM": "planted.ModernBertForMaskedLM",
    }
    elsewhere = {auto: f"org/other--{ref}" for auto, ref in model.items()}
    laya, mlm = "laya_joint_decision", "mlm_cloze"
    # slug, paradigm, the file that names the code, its auto_map, its model_type, the refusal
    cases: list[tuple[str, str, str, Any, str | None, str]] = [
        ("laya-multi", laya, "tokenizer/tokenizer_config.json", tokenizer, None, "auto_map"),
        ("hf:org/encoder", mlm, "tokenizer_config.json", tokenizer, None, "auto_map"),
        ("laya-multi", laya, "encoder/config.json", model, None, ""),
        ("eurobert-210m", mlm, "config.json", elsewhere, None, "auto_map"),
        ("hf:org/encoder", mlm, "config.json", elsewhere, None, ""),
        ("eurobert-210m", mlm, "config.json", model, "planted", "no class"),
        ("neobert-250m", mlm, "config.json", model, "neobert", "only the code of the Hub"),
    ]
    flags = ("--smoke-test", "--on-checkpoint-cmd", 'echo "$PYTHONSAFEPATH" > handed')
    with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
        ran = Path(tmp) / "ran"
        Path("multiprocessing.py").write_text(f"open({str(ran)!r}, 'w').close()\n", encoding="utf-8")
        helper = "from multiprocessing.resource_tracker import main"
        subprocess.run([sys.executable, "-c", helper], check=False)
        assert not ran.exists(), "the helper of multiprocessing ran code of the current folder"
        classes = "ModernBertConfig, ModernBertForMaskedLM, ModernBertModel, PreTrainedTokenizerFast"
        code = f"from transformers import {classes}\nopen({str(ran)!r}, 'w').close()\n"
        for i, (slug, paradigm, name, auto_map, model_type, refusal) in enumerate(cases):
            base, bundle = Path(tmp) / f"base{i}", Path(tmp) / f"bundle{i}"
            write_tiny_base(base, paradigm)
            write_tiny_bundle(bundle, paradigm, slug=slug, epochs=1)
            config = json.loads((base / name).read_text(encoding="utf-8"))
            config |= {"auto_map": auto_map} | ({"model_type": model_type} if model_type else {})
            (base / name).write_text(json.dumps(config), encoding="utf-8")
            for module in ("planted.py", "model.py"):
                (base / name).with_name(module).write_text(code, encoding="utf-8")
            said = ""
            hub = SystemExit("only the code of the Hub")
            with mock.patch("huggingface_hub.hf_hub_download", side_effect=hub):
                try:
                    assert train_tiny(base, bundle, Path(tmp) / f"out{i}", *flags) == 0
                except SystemExit as e:
                    said = str(e)
            assert not ran.exists(), f"{slug}: the code that {name} names ran"
            assert (refusal in said) if refusal else not said, (slug, name, said)
        assert Path("handed").read_text(encoding="utf-8").strip() == USER_SAFE_PATH
    print(f"Foreign-code self-test OK: {len(cases)} bases with planted code, and none of it ran")
    return 0


def self_test_resume() -> int:
    """An interrupted and resumed run equals one that never stopped, and a checkpoint resumes only
    the run that saved it."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        base, bundle = root / "base", root / "bundle"
        write_tiny_base(base, "nli_cross_encoder")
        write_tiny_bundle(bundle, "nli_cross_encoder")
        write_tiny_bundle(root / "other_run", "nli_cross_encoder", epochs=5)
        # The same tensors with another number in one of them: the header and the size are equal.
        shutil.copytree(base, root / "other_base")
        weights = bytearray((base / "model.safetensors").read_bytes())
        weights[-1] ^= 1
        (root / "other_base" / "model.safetensors").write_bytes(weights)
        flags = ("--eval-steps", "2", "--patience", "3")

        def outcome(out: Path) -> dict[str, Any]:
            art = out / "artifacts"
            return {
                "history": (art / "metrics_history.jsonl").read_text(encoding="utf-8").splitlines(),
                "results": read_manifest(out)["results"],
                "adapter": sha256_file(art / "adapter_model.safetensors"),
            }

        log = io.StringIO()
        with contextlib.redirect_stderr(log):
            assert train_tiny(base, bundle, root / "whole", *flags) == 0
        whole = outcome(root / "whole")
        # Every eval is worse than the base model, so the export is the base model, and says so. The
        # third bad eval ends the run at step 6 of 8.
        assert whole["results"]["best_step"] == 0, whole
        assert "the exported model IS the base model" in log.getvalue(), log.getvalue()
        assert [json.loads(r)["step"] for r in whole["history"]] == [2, 4, 6], whole

        # The end of an epoch with its eval due, the middle of one, and the last eval due.
        for stop_at in (4, 5, 6):
            out = root / f"stop{stop_at}"
            assert train_tiny(base, bundle, out, *flags, stop_at=stop_at) == EXIT_SPOT_INTERRUPTED
            assert read_manifest(out)["status"] == "interrupted_resumable"
            stopped_after = read_manifest(out)["environment"]["wall_time_secs"]
            told = read_events(out)
            if stop_at == 5:
                shutil.copytree(out, root / "saved")
            assert train_tiny(base, bundle, out, "--resume", *flags) == 0
            assert outcome(out) == whole, f"stopped at {stop_at}: {outcome(out)} is not {whole}"
            assert read_events(out)[: len(told)] == told, f"did not go on from step {stop_at}"
            assert read_manifest(out)["environment"]["wall_time_secs"] > stopped_after > 0
            # Once more, as after a crash behind the training: nothing is trained again, and the
            # events say so.
            done, told = read_manifest(out), read_events(out)
            assert train_tiny(base, bundle, out, "--resume", *flags) == 0
            assert (read_manifest(out), outcome(out)) == (done, whole)
            again = read_events(out)
            assert again[:-1] == told[:-1] and told[-1]["event"] == again[-1]["event"] == "done"
            assert again[-1].pop("already_complete") and "already_complete" not in told[-1]
            assert again[-1] | {"elapsed_s": 0} == told[-1] | {"elapsed_s": 0}, (told[-1], again[-1])

        # A complete run is no reason to skip another one, and a move to another directory (the AWS
        # provider moves runs between machines) does not make it another one.
        for weights_dir, other, same in (
            (base, bundle, True),
            (root / "other_base", bundle, False),
            (base, root / "other_run", False),
        ):
            moved = root / "moved" / f"{weights_dir.name}-{other.name}"
            shutil.copytree(root / "whole", moved)
            assert train_tiny(weights_dir, other, moved, "--resume", *flags) == 0
            skipped = "already_complete" in read_events(moved)[-1]
            assert skipped == same, f"{weights_dir.name}, {other.name}: skipped is {skipped}"

        # A second trainer must not touch the files of the first.
        told = read_events(root / "whole")
        try:
            with only_trainer(root / "whole" / "artifacts"):
                train_tiny(base, bundle, root / "whole", *flags)
        except SystemExit as e:
            assert "Another train.py" in str(e), e
        else:
            raise AssertionError("two trainers in one directory")
        assert (outcome(root / "whole"), read_events(root / "whole")) == (whole, told)

        saved = root / "saved"
        state_path = saved / "checkpoints" / "last" / "trainer_state.pt"

        def refused(
            other: Path, *reasons: str, extra: tuple[str, ...] = (), weights: Path = base
        ) -> None:
            try:
                train_tiny(weights, other, saved, "--resume", *flags, *extra)
            except SystemExit as e:
                assert all(r in str(e) for r in (*reasons, "delete")), e
                return
            raise AssertionError(f"resumed a checkpoint that must be refused for {reasons}")

        import torch

        manifest = json.loads((bundle / "bundle_manifest.json").read_text(encoding="utf-8"))
        other_id = json.loads((root / "other_run" / "bundle_manifest.json").read_text("utf-8"))["run_id"]
        refused(root / "other_run", manifest["run_id"], other_id)
        refused(bundle, "other base weights", weights=root / "other_base")

        # The run id does not cover the base revision or the test split. The bundle's hash does.
        shutil.copytree(bundle, root / "other_revision")
        other = {**manifest, "base_model": {**manifest["base_model"], "hf_revision": "0" * 40}}
        (root / "other_revision" / "bundle_manifest.json").write_text(json.dumps(other), encoding="utf-8")
        refused(root / "other_revision", "bundle_manifest_sha256")
        # Nor does the bundle cover the flags of this script.
        for flag, value, here in (
            ("--class-weights", "auto", "{'class_weights': 'auto'} here"),
            ("--focal-gamma", "1", "{'focal_gamma': 1.0} here"),
            ("--teacher-weight", "0.5", "'teacher_weight': 0.5}} here"),
            ("--chunk-strategy", "head-tail", "{'chunking': {'strategy': 'head-tail'"),
            ("--max-len", "40", "{'max_len': 40} here"),
            ("--lr-head", "0.5", "{'lr_head': 0.5} here"),
            ("--patience", "4", "{'patience': 4} here"),
            ("--eval-steps", "3", "{'eval_every': 3} here"),
        ):
            refused(bundle, "other train.py flags", here, extra=(flag, value))

        # Older versions saved less to compare.
        state = torch.load(state_path, weights_only=True)
        for new in ("flags", "base_sha256"):
            torch.save({k: v for k, v in state.items() if k != new}, state_path)
            refused(bundle, "an older lemmata")

        # A new host may prepare the bundle with a newer lemmata, with no local base model, and with
        # other PyTorch wheels, and it may need gradient checkpointing.
        shutil.copytree(bundle, root / "new_host")
        other = {
            **manifest,
            "created_by_lemmata_version": "newer",
            "base_model": {**manifest["base_model"], "local_base_header_sha256": "0" * 64},
            "hyperparameters": {**manifest["hyperparameters"], "cuda_wheel": "cu129"},
        }
        (root / "new_host" / "bundle_manifest.json").write_text(json.dumps(other), encoding="utf-8")
        # Simulate checkpoint fsync adding wall time after trainer_state.pt recorded elapsed_wall_secs.
        saved_manifest_path = saved / "artifacts" / "training_manifest.json"
        saved_manifest = json.loads(saved_manifest_path.read_text(encoding="utf-8"))
        saved_manifest["environment"]["wall_time_secs"] = 1200.0
        saved_manifest_path.write_text(json.dumps(saved_manifest), encoding="utf-8")
        torch.save({**state, "elapsed_wall_secs": 1000.0}, state_path)
        extra = ("--resume", "--grad-checkpointing", "on")
        assert train_tiny(base, root / "new_host", saved, *flags, *extra) == 0
        assert outcome(saved) == whole
        assert read_manifest(saved)["environment"]["wall_time_secs"] > 1200.0
        assert not (saved / "checkpoints" / "last").exists(), "a complete run keeps no checkpoint"

        # A direct classifier's heads start random, so they are never the baseline to beat. Bad evals
        # end its run no sooner than after a third of the 24 steps, and `val_nll` leaves out the
        # confidence that the calibration corrects.
        write_tiny_bundle(root / "direct_bundle", "direct_classifier", epochs=12)
        eager = ("--eval-steps", "1", "--patience", "1")
        assert train_tiny(base, root / "direct_bundle", root / "direct", *eager) == 0
        direct = outcome(root / "direct")
        evals = [json.loads(r) for r in direct["history"]]
        assert direct["results"]["best_step"] > 0 and evals[-1]["step"] == 24 // 3, direct
        assert evals[-1]["val_nll"] < evals[-1]["val_true_nll"] / 2, evals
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
            timed = ("README.md", "training_manifest.json", "lemmata_calibration.json", "events.jsonl")
            return {
                str(p.relative_to(art)): sha256_file(p)
                for p in sorted(art.rglob("*"))
                if p.is_file() and p.name not in timed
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
            # A user may publish the export, and a path of this host can name the user.
            for path in (root / f"new{i}" / "artifacts").rglob("*"):
                if path.suffix in (".json", ".jsonl", ".md"):
                    assert str(root) not in path.read_text(encoding="utf-8"), f"{path} has a local path"
                if path.name == "adapter_config.json":
                    named = json.loads(path.read_text(encoding="utf-8"))["base_model_name_or_path"]
                    assert named == "self-test/tiny", named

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


def self_test_batches() -> int:
    """Every batch counts by its size, and every labelled question trains or says why not."""
    import torch
    from peft import LoraConfig, get_peft_model

    def question(options: int) -> dict[str, Any]:
        criteria = {f"w{i}": "w1 w2 w3 w4" for i in range(options)}
        return {"type": "choice", "instructions": "Team", "criteria": criteria}

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_tiny_base(root / "nli", "nli_cross_encoder")
        write_tiny_base(root / "laya", "laya_joint_decision")

        def run(name: str, base: str, *flags: str) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
            log = io.StringIO()
            with contextlib.redirect_stderr(log):
                assert train_tiny(root / base, root / name / "bundle", root / name, *flags) == 0
            history = (root / name / "artifacts" / "metrics_history.jsonl").read_text(encoding="utf-8")
            return [json.loads(r) for r in history.splitlines()], read_manifest(root / name), log.getvalue()

        # `train_loss` is the mean of the batches since the last eval, also across an epoch's end.
        flags = ("--patience", "99", "--eval-steps")
        write_tiny_bundle(root / "every" / "bundle", "nli_cross_encoder", epochs=2, grad_accum=1)
        shutil.copytree(root / "every", root / "fourth")
        every, fourth = run("every", "nli", *flags, "1")[0], run("fourth", "nli", *flags, "4")[0]
        losses = [r["train_loss"] for r in every]
        assert len(losses) == 12 and len(fourth) == 3, (every, fourth)
        for i, r in enumerate(fourth):
            assert abs(r["train_loss"] - sum(losses[4 * i : 4 * i + 4]) / 4) < 2e-6, (i, losses, fourth)
        assert {"val_nll", "val_true_nll", "val_accuracy", "val_macro_f1", "val_ece"} <= set(every[0])

        # An epoch of one batch: its loss counts in full, whatever number of batches a group may have.
        heads = []
        for n in (1, 4):
            bundle = root / f"accum{n}" / "bundle"
            write_tiny_bundle(bundle, "direct_classifier", batch_size=32, grad_accum=n)
            heads.append(run(f"accum{n}", "nli", *flags, "99")[1]["artifacts"]["direct_head_sha256"])
        assert heads[0] == heads[1], heads

        # Multi-label runs report how good the answer sets are, and fit a temperature without an ECE.
        write_tiny_bundle(root / "multi" / "bundle", "nli_cross_encoder", multi_label=True)
        history, manifest, _ = run("multi", "nli")
        assert {"val_micro_f1", "val_exact_match"} <= set(history[-1]), history
        cal = manifest["results"]["cal_post_temp"]
        assert "choice:2" in cal["fitted_temperatures"] and cal["ece"] is None, cal

        # Nine Laya options of seven tokens, and 16 for the question, overflow the model's 64.
        write_tiny_bundle(root / "wide" / "bundle", "laya_joint_decision", schema={"team": question(9)})
        _, manifest, log = run("wide", "laya")
        assert manifest["base_model"]["head_max_len"] == 9 * 7 + 16, manifest["base_model"]
        assert "'team'" in log and "22 training examples" in log, log

        # Evaluation in that run had the LoRA of the decision head, as training has it. The model of
        # that run cannot show it: torch has its fast path only for an even number of heads.
        config = LoraConfig(target_modules=["linear1", "linear2"], init_lora_weights=False)
        layer = torch.nn.TransformerEncoderLayer(8, 2, 16, dropout=0.0, batch_first=True, norm_first=True)
        model, x = get_peft_model(layer, config), torch.randn(1, 3, 8)
        with torch.no_grad():
            trained, evaluated = model.train()(x), model.eval()(x)
        assert torch.allclose(trained, evaluated, atol=1e-5), (trained, evaluated)

        # Forty options do not fit in its 128 tokens at all.
        schema = {"team": question(2), "topic": question(40)}
        write_tiny_bundle(root / "too_wide" / "bundle", "laya_joint_decision", schema=schema)
        try:
            run("too_wide", "laya")
        except SystemExit as e:
            assert "'topic'" in str(e) and "--max-len" in str(e), e
        else:
            raise AssertionError("trained without the question that does not fit")

        # A level that the scale does not have is left out, and not taken for its last level.
        scale = {"type": "score", "instructions": "Anger", "criteria": ["w1", "w2", "w3"]}
        bundle = root / "levels" / "bundle"
        write_tiny_bundle(bundle, "nli_cross_encoder", schema={"anger": scale})
        scale["criteria"].pop()
        (bundle / "schema.json").write_text(json.dumps({"anger": scale}), encoding="utf-8")
        log = run("levels", "nli")[2]
        assert "train: left out 7 label(s)" in log and "15 training examples" in log, log
        levels = [("-1", None), (-0.4, 0), ("0.5", 1), (1.4, 1), (1.5, None), ("nan", None), ("high", None)]
        for raw, level in levels:
            got = parse_target_for_question(raw, scale, render_options(scale))
            assert got == (None if level is None else ("score", level)), (raw, got)
    print("Batch self-test OK: loss means, gradient weights, multi-label metrics, and left-out labels")
    return 0


def write_tiny_heads(
    bundle: Path, heads: dict[str, Any], splits: dict[str, list[dict[str, Any]]], **hyper: Any
) -> None:
    """`write_tiny_bundle` with these heads and rows, for rank, span, and extract questions."""
    write_tiny_bundle(bundle, "direct_classifier", **hyper)
    (bundle / "heads.json").write_text(json.dumps(heads), encoding="utf-8")
    path = bundle / "bundle_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for name, split in manifest["splits"].items():
        data = bundle / split["rel_path"]
        data.write_text("".join(json.dumps(row) + "\n" for row in splits[name]), encoding="utf-8")
        split["file_sha256"] = sha256_file(data)
    path.write_text(json.dumps(manifest), encoding="utf-8")


def self_test_primitives() -> int:
    """Rank and span heads read the right tokens and learn beside a choice question. The Rust test
    `tests/primitives_parity_test.rs` compares their logits."""
    import torch
    from torch.nn.modules import module as hooks

    assert byte_offsets("é🙂a", [(0, 1), (1, 2), (2, 3)]) == [(0, 2), (2, 6), (6, 7)]
    # Six tokens of two bytes. No window reads the token 3.
    offsets = [(i, i + 2) for i in range(0, 12, 2)]
    cuts = [[0, 1, 2], [4, 5]]
    q = {"type": "span", "unit": "token", "labels": ["a", "b"]}
    marks = [{"start": s, "end": e, "label": x} for s, e, x in [(1, 3, "a"), (4, 11, "b"), (6, 8, "a")]]
    ex, lost = span_example(q, marks, [], offsets, cuts)
    assert primitive_options(q) == ["O", "B-a", "I-a", "B-b", "I-b"]
    assert ex["target"] == [1, 2, 3, 3, 4], ex  # the tag after the gap begins a span again
    assert ex["places"] == [(0, 1, 0), (0, 2, 1), (0, 3, 2), (1, 1, 3), (1, 2, 4)] and lost == 1, (ex, lost)
    marks = [{"start": 2, "end": 3, "label": "a"}, {"start": 3, "end": 4, "label": "b"}]
    ex, lost = span_example(q, marks, [], offsets, cuts)
    assert ex["target"] == [0, 3, 0, 0, 0] and lost == 1, (ex, lost)  # both are in the token 1
    turns = [{"id": f"T{i}", "char_span": span} for i, span in enumerate([(0, 3), (3, 6), (6, 8), (8, 12)])]
    marks = [{"turn_id": "T1", "label": "b"}, {"turn_id": "T2", "label": "a"}]
    ex, lost = span_example({**q, "unit": "turn"}, marks, turns, offsets, cuts)
    assert ex["members"] == [(0, 0), (1, 0), (1, 1), (2, 1), (3, 2), (4, 2)], ex
    assert ex["target"] == [[0, 0], [0, 1], [0, 0]] and lost == 1, (ex, lost)
    # Two windows. The better one counts for a candidate, and the mean of both for a token.
    states = torch.tensor([[[9.0], [1.0], [2.0]], [[9.0], [5.0], [7.0]]])
    ex = {"qtype": "rank", "target": [1.0, 0.0]}
    pooled = torch.tensor([[1.0], [4.0], [3.0], [2.0]])
    assert primitive_logits(torch.nn.Identity(), None, pooled, ex).tolist() == [3.0, 4.0]
    ex = {"qtype": "span", "places": [(0, 1, 0), (0, 2, 1), (1, 1, 1), (1, 2, 2)], "members": []}
    assert primitive_logits(torch.nn.Identity(), states, None, ex).tolist() == [1.0, 3.5, 7.0]
    ex["members"] = [(0, 0), (1, 1), (2, 1)]
    assert primitive_logits(torch.nn.Identity(), states, None, ex).tolist() == [1.0, 5.25]
    # The field of a record is right, and the user's own question is wrong. Only the second one counts.
    ex = {"qid": "own", "bucket": "choice:2", "target_kind": "index", "target": 1}
    scored = [([2.0, 0.0], ex), ([2.0, 0.0], {**ex, "qid": "bill.paid", "target": 0}), ([2.0, 0.0], {"qtype": "rank"})]
    metrics, buckets = validation_metrics(scored, {"bill.paid"})
    assert metrics["accuracy"] == 0.0 and len(buckets["choice:2"]) == 2, (metrics, buckets)
    assert set(validation_metrics(scored[1:], {"bill.paid"})[0].values()) == {None}

    def row(i: int) -> dict[str, Any]:
        parts = [f"w{10 + i % 7}", "money", "support bugs", f"w{20 + i % 5}"]
        parts = parts[i % 4 :] + parts[: i % 4]
        text = "é " + " ".join(parts)

        def at(part: str) -> list[int]:
            start = text.encode("utf-8").index(part.encode("utf-8"))
            return [start, start + len(part.encode("utf-8"))]

        turns = [{"id": t, "char_span": at(" ".join(own))} for t, own in (("T1", parts[:2]), ("T2", parts[2:]))]
        cause = next(t["id"] for t in turns if t["char_span"][0] <= at("money")[0] < t["char_span"][1])
        spans = [dict(zip(("start", "end", "label"), [*at(x), x[:5]])) for x in ("money", "support bugs")]
        listed = [{"id": "a", "text": "billing"}, {"id": "b", "text": "w9 " * 99}, {"id": "c", "text": "money w5"}]
        return {
            "state": text,
            "evidence_units": turns,
            "metadata": {"tools": listed},
            "ground_truth": {
                "cause": [{"turn_id": cause, "label": "cause"}],
                "parts": sorted(spans, key=lambda m: m["start"]),
                "team": "billing" if i % 4 in (0, 3) else "support",
                "tool": {"a": 2.0, "b": 0.0, "c": 1.0},
            },
        }

    heads = {
        "cause": {"type": "span", "instructions": "Cause", "unit": "turn", "labels": ["cause"]},
        "parts": {"type": "span", "instructions": "Parts", "unit": "token", "labels": ["money", "suppo"]},
        "team": {"type": "choice", "instructions": "Team", "criteria": {"billing": None, "support": None}},
        "tool": {"type": "rank", "instructions": "Tool", "candidates_field": "tools"},
    }
    rows = [row(i) for i in range(44)]
    alone = {**rows[0], "metadata": {"tools": [{"id": "a", "text": "w9"}]}, "ground_truth": {"tool": {"a": 1.0}}}
    splits = {"train": rows[:28], "val": [*rows[28:36], alone], "cal": rows[36:]}
    read: set[tuple[int, ...]] = set()

    def note(module: Any, inputs: Any) -> None:
        if isinstance(module, torch.nn.Embedding):
            read.update(tuple(filter(None, ids)) for ids in inputs[0].tolist())

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_tiny_base(root / "base", "nli_cross_encoder")
        for name, asked in (("mixed", heads), ("rank", {"tool": heads["tool"]})):
            write_tiny_heads(root / name / "bundle", asked, splits, epochs=12, grad_accum=1)
            handle, log = hooks.register_module_forward_pre_hook(note), io.StringIO()
            try:
                with contextlib.redirect_stderr(log):
                    assert train_tiny(root / "base", root / name / "bundle", root / name, "--patience", "99") == 0
            finally:
                handle.remove()
            assert "val: left out 1 label(s) of a rank question" in log.getvalue(), log.getvalue()
            before, best = (read_manifest(root / name)["results"][k] for k in ("val_pre_train", "val_best_raw"))
            # The loss of a rank head cannot go below the entropy of its grades, here 0.64.
            assert best["nll"] < min(0.8 * before["nll"], 0.7), (name, before, best)
            assert (best["accuracy"] or 0.0) > 0.9 or name == "rank", (name, before, best)
            assert {k for k, v in best.items() if v is not None} == ({"nll"} if name == "rank" else set(best)), best
        # [CLS] é w10 money support bugs w23 [SEP] candidate [SEP], and a candidate gets half the room.
        state = (2, 1, 19, 6, 7, 8, 32, 3)
        for candidate in ((5,), (18,) * 62, (6, 14)):
            assert (*state, *candidate, 3) in read, (candidate, sorted(read, key=len)[-3:])
    print("Rank and span self-test OK: byte offsets, tags, turns, and a run with a head of each kind")
    return 0


def self_test_taxonomy() -> int:
    """A label of a taxonomy counts by the weight that `finetune prepare` gave its node, and at 0 it
    teaches nothing."""
    row = {"metadata": {"taxonomy_weights": {"coarse": 0.5, "cards": 0.25}}}
    assert [taxonomy_weight(row, q) for q in ("coarse", "cards", "other")] == [0.5, 0.25, 1.0]
    assert taxonomy_weight({"state": "s"}, "coarse") == 1.0
    node = {"type": "choice", "instructions": "Team", "criteria": {"billing": "money", "support": "bugs"}}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_tiny_base(root / "base", "nli_cross_encoder")

        def heads(label: str, weight: float) -> str:
            """The trained heads when every label of the node `cards` is `label` and has this weight."""
            out = root / f"{label}{weight}"
            train, listed = out / "bundle/data/train.jsonl", out / "bundle/bundle_manifest.json"
            schema = {"coarse": node, "cards": node}
            write_tiny_bundle(out / "bundle", "direct_classifier", schema=schema, epochs=1)
            rows = [json.loads(line) for line in train.read_text(encoding="utf-8").splitlines()]
            for r in rows:
                r["ground_truth"]["cards"] = label
                r["metadata"] = {"taxonomy_weights": {"coarse": 1.0, "cards": weight}}
            train.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            manifest = json.loads(listed.read_text(encoding="utf-8"))
            manifest["splits"]["train"]["file_sha256"] = sha256_file(train)
            listed.write_text(json.dumps(manifest), encoding="utf-8")
            assert train_tiny(root / "base", out / "bundle", out) == 0
            return read_manifest(out)["artifacts"]["direct_head_sha256"]

        without = heads("billing", 0.0)
        assert heads("support", 0.0) == without, "a label with the weight 0 changed the model"
        assert heads("support", 0.5) != without, "a label with the weight 0.5 changed nothing"
    print("Taxonomy self-test OK: a label counts by the weight of its node")
    return 0


def self_test_recovery() -> int:
    """A killed run goes on from its last checkpoint, a pass that does not fit in memory gets
    smaller, a run that diverges keeps its best weights, and no unfinished run disowns a model."""
    from unittest import mock

    import torch
    from torch.nn.modules import module as hooks

    def kinds(out: Path, kind: str) -> list[dict[str, Any]]:
        return [ev for ev in read_events(out) if ev["event"] == kind]

    def outcome(out: Path) -> tuple[Any, ...]:
        history = (out / "artifacts" / "metrics_history.jsonl").read_text(encoding="utf-8")
        weights = next(out.glob("artifacts/*model.safetensors"))
        return history, read_manifest(out)["results"], sha256_file(weights)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        base, bundle, direct = root / "base", root / "bundle", root / "direct"
        write_tiny_base(base, "nli_cross_encoder")
        write_tiny_bundle(bundle, "nli_cross_encoder")
        write_tiny_bundle(direct, "direct_classifier", "full", neftune_alpha=0.0)
        flags = ("--eval-steps", "2", "--patience", "99")

        # Killed right after the checkpoint of step 4, with no chance to save anything.
        metrics = root / "metrics.json"
        assert train_tiny(base, bundle, root / "whole", *flags, "--metrics-out", str(metrics)) == 0
        whole = outcome(root / "whole")
        assert json.loads(metrics.read_text(encoding="utf-8")).items() >= whole[1].items()
        assert not torch.cuda.is_available(), "a run on the CPU opens the GPU, and a full one stops it"
        out, last = root / "killed", root / "killed" / "checkpoints" / "last"
        kill = f"! grep -q '\"step\": 4,' {last}/checkpoint.json || kill -9 $PPID"
        argv = [sys.executable, __file__, "--cpu", "--local-base-dir", base, "--bundle-dir", bundle]
        argv += ["--artifacts-dir", out / "artifacts", "--checkpoints-dir", last.parent, *flags]
        argv += ["--save-every-mins", "1e-9", "--on-checkpoint-cmd", kill, "--emit-events"]
        env = {**os.environ, "OMP_NUM_THREADS": "1"}
        killed = subprocess.run([str(a) for a in argv], env=env, stdout=subprocess.PIPE, text=True)
        assert killed.returncode == -signal.SIGKILL, killed
        echoed = [json.loads(line) for line in killed.stdout.splitlines() if line.startswith("{")]
        assert echoed == read_events(out), (echoed, read_events(out))
        assert [ev["step"] for ev in kinds(out, "checkpoint")] == [1, 2, 3, 4]
        about = json.loads((last / "checkpoint.json").read_text(encoding="utf-8"))
        assert about["step"] == 4 and about["wall_time_secs"] > 0, about
        # A kill at each of the two renames in the save of step 5, and one in the middle of a line.
        told, rename = read_events(out), os.replace
        for target, left in (("last.old", ["last", "last.tmp"]), ("last", ["last.old", "last.tmp"])):

            def killed_at_target(src: Any, dst: Any) -> None:
                if Path(dst).name == target:
                    raise KeyboardInterrupt
                rename(src, dst)

            with mock.patch("os.replace", killed_at_target), contextlib.suppress(KeyboardInterrupt):
                train_tiny(base, bundle, out, "--resume", *flags, "--save-every-mins", "1e-9")
            assert sorted(os.listdir(last.parent)) == left, (target, os.listdir(last.parent))
        with (out / "artifacts" / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write('{"event": "step", "st')
        assert train_tiny(base, bundle, out, "--resume", *flags) == 0
        assert outcome(out) == whole, f"{outcome(out)} is not {whole}"
        # A run from step 0 ends with the same model, but without the events of the killed one.
        assert read_events(out)[: len(told)] == told, "the run did not go on from step 4"
        steps = [ev["step"] for ev in kinds(out, "eval")]
        assert steps == [0, 2, 4, 6, 8], steps
        assert read_events(out)[-1]["event"] == "done", read_events(out)[-1]
        assert os.listdir(last.parent) == [], "a complete run keeps no checkpoint"

        assert kinds(root / "whole", "checkpoint")[0]["step"] == 2, "no checkpoint at the first eval"
        ev = kinds(root / "whole", "step")[-1]
        keys = {"run_id", "step", "total_steps", "epoch", "train_loss", "lr", "tok_per_sec", "elapsed_s", "eta_s"}
        assert keys <= set(ev) and (ev["step"], ev["total_steps"], ev["epoch"]) == (8, 8, 4.0), ev
        keys = {"val_loss", "val_true_nll", "val_acc", "val_macro_f1", "val_ece", "is_best", "bad_evals", "patience"}
        assert keys <= set(kinds(root / "whole", "eval")[-1])

        # A second run in the directory is interrupted: the first run's model stays usable.
        first = read_manifest(root / "whole")
        assert train_tiny(base, direct, root / "whole", *flags, stop_at=3) == EXIT_SPOT_INTERRUPTED
        assert read_manifest(root / "whole") == first

        def with_hook(register: Any, hook: Any, out: Path, *more: str) -> None:
            handle = register(hook)
            try:
                assert train_tiny(base, direct, out, *flags, *more) == 0
            finally:
                handle.remove()

        # Without noise, smaller passes give the same training, up to rounding.
        seen: list[int] = []

        def no_memory_past(rows: int) -> Any:
            def hook(module: Any, inputs: Any) -> None:
                if isinstance(module, torch.nn.Embedding):
                    seen.append(inputs[0].size(0))
                    # The first passes fit, so a step fails after a part of its gradients.
                    if len(seen) > 4 and seen[-1] > rows:
                        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 1 GiB.")

            return hook

        before = hooks.register_module_forward_pre_hook
        assert train_tiny(base, direct, root / "roomy", *flags) == 0
        with_hook(before, no_memory_past(1), root / "tight")
        backoffs = [(ev["batch_size"], ev["grad_accum"]) for ev in kinds(root / "tight", "oom_backoff")]
        assert backoffs == [(2, 8), (1, 16)], backoffs
        roomy, tight = (
            [json.loads(r) for r in outcome(root / out)[0].splitlines()] for out in ("roomy", "tight")
        )
        def history_close(a: Any, b: Any, tol: float = 2e-3) -> bool:
            if isinstance(a, dict) and isinstance(b, dict):
                return a.keys() == b.keys() and all(history_close(a[k], b[k], tol) for k in a)
            return math.isclose(a, b, abs_tol=tol)

        for a, b in zip(roomy, tight, strict=True):
            assert history_close(a, b), (a, b)
        try:
            with_hook(before, no_memory_past(0), root / "too_large")
        except SystemExit as e:
            assert "--max-len" in str(e) and "Out of memory" in str(e), e
        else:
            raise AssertionError("trained without memory")
        failed = read_events(root / "too_large")[-1]
        assert failed["event"] == "failed" and "Out of memory" in failed["error"], failed

        # The weights turn into NaN after the first eval, or before it.
        def nan_at(training_pass: int) -> Any:
            seen.clear()

            def hook(module: Any, _inputs: Any) -> None:
                if isinstance(module, torch.nn.Embedding) and module.training:
                    seen.append(1)
                    if len(seen) == training_pass:
                        with torch.no_grad():
                            module.weight.fill_(math.nan)

            return hook

        with_hook(before, nan_at(12), root / "diverged")  # 4 passes, then 2, make an epoch's 2 steps
        results = read_manifest(root / "diverged")["results"]
        assert results["best_step"] == 2 and "NaN" in results["diverged"], results
        try:
            with_hook(before, nan_at(1), root / "hopeless")
        except SystemExit as e:
            assert "NaN" in str(e), e
        else:
            raise AssertionError("exported a model that never trained")
        assert not (root / "hopeless" / "artifacts" / "model.safetensors").exists()
    print("Recovery self-test OK: killed runs, small memory, NaN losses, and an earlier run's model")
    return 0


def self_test_device() -> int:
    """`--device` takes what is there, in a precision that it can train in. On a Mac with a GPU that
    works, a whole tiny run too."""

    def fake(cuda: tuple[int, int] | None = None, mps: bool = False) -> Any:
        gib = 1024**3
        return SimpleNamespace(
            __version__="fake", device=str, float32="f32", float16="f16", bfloat16="bf16",
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
            mps=SimpleNamespace(recommended_max_memory=lambda: 12 * gib),
            cuda=SimpleNamespace(
                is_available=lambda: cuda is not None,
                get_device_capability=lambda _: cuda,
                get_device_properties=lambda _: SimpleNamespace(name="GPU", total_memory=16 * gib),
            ),
        )

    l4, t4, mac = fake(cuda=(8, 9)), fake(cuda=(7, 5)), fake(mps=True)
    for torch_like, wanted, fp16_overflows, expected in (
        (l4, "auto", False, ("cuda:0", "bf16", False, 16.0)),
        (t4, "auto", False, ("cuda:0", "fp16", True, 16.0)),
        (t4, "auto", True, ("cuda:0", "fp32", False, 16.0)),
        (t4, "cpu", False, ("cpu", "fp32", False, 0.0)),
        (mac, "auto", False, ("mps", "fp32", False, 12.0)),
        (mac, "mps", True, ("mps", "fp32", False, 12.0)),
        (fake(), "auto", False, ("cpu", "fp32", False, 0.0)),
    ):
        hw = pick_device(torch_like, wanted, fp16_overflows)
        assert (hw.device, hw.precision, hw.use_scaler, hw.vram_gb) == expected, (wanted, hw)
    for torch_like, wanted in ((mac, "cuda"), (l4, "mps")):
        try:
            pick_device(torch_like, wanted, False)
        except SystemExit as e:
            assert f"--device {wanted}" in str(e), e
        else:
            raise AssertionError(f"trained on a {wanted} device that is not there")

    import torch

    trained = "no Apple GPU here, so no run on one"
    if torch.backends.mps.is_available():
        try:
            torch.ones(8, device="mps").sum().item()
        except RuntimeError as e:  # a virtual Mac can list a GPU that has no memory
            trained = f"no run on the Apple GPU ({e})"
        else:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                write_tiny_base(root / "base", "nli_cross_encoder")
                write_tiny_bundle(root / "bundle", "nli_cross_encoder", epochs=2)
                flags = ("--device", "mps", "--eval-steps", "2", "--patience", "99")
                args = (root / "base", root / "bundle", root / "out")
                assert train_tiny(*args, *flags, stop_at=3) == EXIT_SPOT_INTERRUPTED
                assert train_tiny(*args, "--resume", *flags) == 0
                assert read_manifest(root / "out")["environment"]["gpu_name"] == "apple_mps"
            trained = "a run on the Apple GPU, stopped and resumed"
    print(f"Device self-test OK: the choice of device and precision, and {trained}")
    return 0


def self_test_streaming() -> int:
    """Verify streaming/batched correctness: batched-loss 1e-5 parity across all question types,
    streaming index parity, exact mid-epoch resume row coverage, self_attn.out_proj LoRA training,
    val ECE exclusions, rank candidate chunking, Windows fallback, and --batch-size / OOM recovery."""
    from collections import Counter
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file
    from torch.nn.modules import module as hooks

    torch.set_num_threads(1)
    torch.manual_seed(123)

    # 1. CPU 1e-5 parity: vectorized batched loss vs per-example reference across EVERY question type
    # (choice, multi-label choice, score, noul, abstain, taxonomy, rank, span token & turn, extract)
    # including class weights, focal gamma, soft distillation, taxonomy/sample weights, and R-Drop.
    def ref_training_loss(
        logits: torch.Tensor,
        ex: dict[str, Any],
        label_smoothing: float,
        cw: dict[str, list[float]] | None,
        focal_gamma: float,
        alpha: float,
        temp: float,
    ) -> torch.Tensor:
        weights = cw.get(ex["qid"]) if cw else None
        if ex["qtype"] in PRIMITIVES or (weights is None and focal_gamma <= 0.0):
            base = compute_example_loss_ref(logits, ex, label_smoothing)
        else:
            z = logits.float()
            if ex["target_kind"] == "multi_label":
                tgt = torch.tensor(ex["target"], dtype=torch.float32)
                pos_w = None if weights is None else torch.tensor(weights, dtype=torch.float32)
                per = F.binary_cross_entropy_with_logits(z, tgt, pos_weight=pos_w, reduction="none")
                p = torch.sigmoid(z)
                miss = (1.0 - (p * tgt + (1.0 - p) * (1.0 - tgt))).clamp_min(1e-12)
                base = (per * miss**focal_gamma).mean()
            else:
                y = int(ex["target"])
                base = compute_example_loss_ref(logits, ex, label_smoothing) * (
                    1.0 if weights is None else weights[y]
                )
                base = base * (1.0 - F.softmax(z, dim=-1)[y]).clamp_min(1e-12) ** focal_gamma
        return distill_loss(base, logits, ex, alpha, temp)

    cw_map = {
        "choice_q": [0.8, 1.5, 2.2],
        "multi_q": [1.2, 0.7, 1.8, 0.9],
        "score_q": [0.6, 1.0, 1.3, 1.7, 2.0],
        "noul_q": [0.9, 1.4],
        "abstain_q": [1.0, 1.1, 2.5],
        "tax_node": [0.7, 1.3],
    }

    # Build examples covering all 9 question types (plus extract = span + choice + noul mixed batch).
    cases: dict[str, tuple[list[torch.Tensor], list[dict[str, Any]]]] = {
        "choice": (
            [torch.randn(3) for _ in range(4)],
            [
                {"qid": "choice_q", "qtype": "choice", "target_kind": "index", "target": i % 3, "weight": 1.0, "teacher_probs": [0.2, 0.5, 0.3] if i % 2 else None}
                for i in range(4)
            ],
        ),
        "multi_label": (
            [torch.randn(4) for _ in range(4)],
            [
                {"qid": "multi_q", "qtype": "choice", "target_kind": "multi_label", "target": [1.0, 0.0, float(i % 2), 1.0], "weight": 0.7 if i % 2 else 1.0, "teacher_probs": [0.8, 0.1, 0.6, 0.9] if i == 1 else None}
                for i in range(4)
            ],
        ),
        "score": (
            [torch.randn(5) for _ in range(5)],
            [
                {"qid": "score_q", "qtype": "score", "target_kind": "score", "target": i, "weight": 1.0, "teacher_probs": [0.1, 0.2, 0.4, 0.2, 0.1] if i == 2 else None}
                for i in range(5)
            ],
        ),
        "noul": (
            [torch.randn(2) for _ in range(4)],
            [
                {"qid": "noul_q", "qtype": "noul", "target_kind": "index", "target": i % 2, "weight": 0.85, "teacher_probs": [0.25, 0.75] if i == 0 else None}
                for i in range(4)
            ],
        ),
        "abstain": (
            [torch.randn(3) for _ in range(4)],
            [
                {"qid": "abstain_q", "qtype": "choice", "target_kind": "index", "target": 2 if i == 3 else i % 2, "weight": 1.0, "teacher_probs": [0.1, 0.1, 0.8] if i == 3 else None}
                for i in range(4)
            ],
        ),
        "taxonomy": (
            [torch.randn(2) for _ in range(4)],
            [
                {"qid": "tax_node", "qtype": "choice", "target_kind": "index", "target": i % 2, "weight": [1.0, 0.5, 0.25, 0.0][i], "teacher_probs": None}
                for i in range(4)
            ],
        ),
        "rank": (
            [torch.randn(6), torch.randn(4)],
            [
                {"qid": "rank_q", "qtype": "rank", "target": [0.5, 0.2, 0.1, 0.1, 0.05, 0.05], "weight": 1.0},
                {"qid": "rank_q", "qtype": "rank", "target": [0.7, 0.2, 0.1, 0.0], "weight": 0.6},
            ],
        ),
        "span_token": (
            [torch.randn(5 * 5), torch.randn(3 * 5)],
            [
                {"qid": "span_tok", "qtype": "span", "members": [], "target": [0, 1, 2, 0, 3], "weight": 1.0},
                {"qid": "span_tok", "qtype": "span", "members": [], "target": [0, 1, 0], "weight": 0.8},
            ],
        ),
        "span_turn": (
            [torch.randn(3 * 2)],
            [
                {"qid": "span_trn", "qtype": "span", "members": [(0, 0), (1, 1), (2, 2)], "target": [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], "weight": 0.9},
            ],
        ),
    }
    # `extract` mixes span + choice + noul (+ all other types) in one heterogeneous batch!
    extract_logits = [zs[0] for zs, _ in cases.values()]
    extract_exs = [exs[0] for _, exs in cases.values()]
    cases["extract"] = (extract_logits, extract_exs)

    max_diff_seen = 0.0
    max_grad_diff_seen = 0.0
    for name, (raw_zs, exs) in cases.items():
        for use_cw, fg, alpha in ((False, 0.0, 1.0), (True, 1.5, 0.4)):
            cw = cw_map if use_cw else None
            # Reference per-example
            ref_zs = [z.detach().clone().requires_grad_(True) for z in raw_zs]
            ref_losses = [ref_training_loss(z, ex, 0.02, cw, fg, alpha, 2.0) for z, ex in zip(ref_zs, exs)]
            ref_vec = torch.stack(ref_losses)
            ref_vec.mean().backward()

            # Batched (both list input and 2D tensor input when shapes match)
            bat_zs = [z.detach().clone().requires_grad_(True) for z in raw_zs]
            uniform = len({z.shape for z in bat_zs}) == 1 and all(ex["qtype"] not in PRIMITIVES for ex in exs)
            inp_z: Any = torch.stack(bat_zs, dim=0) if uniform else bat_zs
            t_bat = compute_batch_task_losses(inp_z, exs, 0.02, cw, fg)
            bat_vec = apply_batch_distill_and_weights(t_bat, inp_z, exs, alpha, 2.0)
            bat_vec.mean().backward()

            diff = float((ref_vec.detach() - bat_vec.detach()).abs().max())
            g_diff = max(float((rz.grad - bz.grad).abs().max()) for rz, bz in zip(ref_zs, bat_zs))
            max_diff_seen = max(max_diff_seen, diff)
            max_grad_diff_seen = max(max_grad_diff_seen, g_diff)
            assert diff < 1e-5, f"{name} (cw={use_cw}, fg={fg}, alpha={alpha}): loss diff {diff} >= 1e-5"
            assert g_diff < 1e-5, f"{name} (cw={use_cw}, fg={fg}, alpha={alpha}): grad diff {g_diff} >= 1e-5"

    # R-Drop vectorized KL parity (both 2D tensor and mixed-K list)
    r1 = [torch.randn(3), torch.randn(5), torch.randn(3), torch.randn(2)]
    r2 = [torch.randn(3), torch.randn(5), torch.randn(3), torch.randn(2)]
    ref_kl = torch.stack([
        0.5 * (F.kl_div(F.log_softmax(a, -1), F.softmax(b, -1), reduction="sum")
               + F.kl_div(F.log_softmax(b, -1), F.softmax(a, -1), reduction="sum"))
        for a, b in zip(r1, r2)
    ]).mean()
    bat_kl = compute_batch_rdrop_kl(r1, r2)
    assert abs(float(ref_kl - bat_kl)) < 1e-5, (ref_kl, bat_kl)
    t1, t2 = torch.randn(6, 4), torch.randn(6, 4)
    ref_kl2 = torch.stack([
        0.5 * (F.kl_div(F.log_softmax(a, -1), F.softmax(b, -1), reduction="sum")
               + F.kl_div(F.log_softmax(b, -1), F.softmax(a, -1), reduction="sum"))
        for a, b in zip(t1, t2)
    ]).mean()
    assert abs(float(ref_kl2 - compute_batch_rdrop_kl(t1, t2))) < 1e-5

    # 2. LayaHeadContainer parity vs nn.TransformerEncoderLayer + self_attn.out_proj LoRA trains!
    d = 32
    ref_layer = torch.nn.TransformerEncoderLayer(
        d, 1, 4 * d, dropout=0.0, activation="relu", layer_norm_eps=1e-5, batch_first=True, norm_first=True
    )
    our_head = build_laya_head_container(d, 1)
    our_head.layers[0].load_state_dict(ref_layer.state_dict(), strict=True)
    x_in = torch.randn(2, 6, d)
    kpm = torch.tensor([[False, False, False, False, True, True], [False, False, False, False, False, False]])
    with torch.no_grad():
        y_ref = ref_layer(x_in, src_key_padding_mask=kpm)
        y_our = our_head(x_in, kpm)
    assert float((y_ref - y_our).abs().max()) < 1e-5, float((y_ref - y_our).abs().max())

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_tiny_base(root / "laya_base", "laya_joint_decision")
        write_tiny_bundle(root / "laya_bundle", "laya_joint_decision", epochs=2, grad_accum=1)
        m_path = root / "laya_bundle" / "bundle_manifest.json"
        bm_obj = json.loads(m_path.read_text(encoding="utf-8"))
        bm_obj["method"]["target_modules"] = [
            "attn.Wqkv", "attn.Wo", "mlp.Wi", "mlp.Wo", "self_attn.out_proj", "linear1", "linear2"
        ]
        bm_obj["method"]["modules_to_save"] = ["type_emb", "scorer"]
        # Align val with train so best_step > 0 and adapter is trained (not base).
        val_p = root / "laya_bundle" / "data" / "val.jsonl"
        tr_lines = (root / "laya_bundle" / "data" / "train.jsonl").read_text(encoding="utf-8").splitlines()[:8]
        val_p.write_text("\n".join(tr_lines) + "\n", encoding="utf-8")
        bm_obj["splits"]["val"]["file_sha256"] = sha256_file(val_p)
        m_path.write_text(json.dumps(bm_obj), encoding="utf-8")
        assert train_tiny(root / "laya_base", root / "laya_bundle", root / "laya_out", "--eval-steps", "99", "--patience", "99") == 0
        ad = load_file(str(root / "laya_out" / "artifacts" / "adapter_model.safetensors"))
        out_proj_b = {k: float(v.abs().sum()) for k, v in ad.items() if "self_attn.out_proj" in k and "lora_B" in k}
        assert out_proj_b and all(v > 0.0 for v in out_proj_b.values()), f"self_attn.out_proj LoRA did not train: {out_proj_b}"

        # 3. val_ece excludes scores and multi-label sets (matching `lemmata eval`).
        ex_c = {"qid": "dept", "bucket": "choice:2", "target_kind": "index", "target": 0}
        ex_s = {"qid": "urg", "bucket": "score:3-5", "target_kind": "score", "target": 1}
        ex_m = {"qid": "tags", "bucket": "choice:3-5", "target_kind": "multi_label", "target": [1.0, 0.0, 1.0]}
        m_c, _ = validation_metrics([([2.0, 0.0], ex_c)])
        m_mix, _ = validation_metrics([([2.0, 0.0], ex_c), ([0.0, 0.0, 5.0], ex_s), ([2.0, -1.0, 2.0], ex_m)])
        m_s, _ = validation_metrics([([0.0, 0.0, 5.0], ex_s)])
        m_m, _ = validation_metrics([([2.0, -1.0, 2.0], ex_m)])
        assert m_mix["ece"] == m_c["ece"], (m_mix, m_c)
        assert m_s["ece"] is None and m_m["ece"] is None, (m_s, m_m)

        # 4. rank many-candidate chunking: succeeds under 12-seq cap AND matches unchunked weights!
        write_tiny_base(root / "nli_base", "nli_cross_encoder")
        listed = [{"id": f"c{i}", "text": f"w{i % 20} w{(i + 1) % 20}"} for i in range(40)]
        grades = {f"c{i}": (2.0 if i == 0 else 0.1) for i in range(40)}
        r_rows = [
            {"state": f"w{j % 10} w{(j + 3) % 10}", "metadata": {"cands": listed}, "ground_truth": {"rk": grades}}
            for j in range(6)
        ]
        heads = {"rk": {"type": "rank", "instructions": "Rank", "candidates_field": "cands"}}
        write_tiny_heads(
            root / "rk_bundle",
            heads,
            {"train": r_rows[:4], "val": r_rows[4:5], "cal": r_rows[5:]},
            epochs=2,
            batch_size=1,
            grad_accum=1,
            neftune_alpha=0.0,
        )
        # Set method.lora_dropout = 0.0 so chunk=8 and chunk=16 have identical deterministic grads.
        rk_m_path = root / "rk_bundle" / "bundle_manifest.json"
        rk_m = json.loads(rk_m_path.read_text(encoding="utf-8"))
        rk_m["method"]["lora_dropout"] = 0.0
        rk_m_path.write_text(json.dumps(rk_m), encoding="utf-8")
        max_seen_seqs = [0]

        def cap_seqs(mod: Any, inp: Any) -> None:
            if isinstance(mod, torch.nn.Embedding):
                n_s = int(inp[0].size(0))
                if n_s > 12:
                    raise torch.OutOfMemoryError(f"CUDA out of memory: {n_s} seqs > 12 cap")
                max_seen_seqs[0] = max(max_seen_seqs[0], n_s)

        h_cap = hooks.register_module_forward_pre_hook(cap_seqs)
        try:
            assert train_tiny(root / "nli_base", root / "rk_bundle", root / "rk_chunked", "--eval-steps", "99", "--patience", "99") == 0
        finally:
            h_cap.remove()
        assert 0 < max_seen_seqs[0] <= 12, max_seen_seqs
        # Compare against ref run: `heads.0.weight` & val NLL match closely (note `heads.0.bias` is
        # shift-invariant under softmax, so AdamW amplifies ~1e-8 rounding sign on bias alone).
        assert train_tiny(root / "nli_base", root / "rk_bundle", root / "rk_ref", "--eval-steps", "99", "--patience", "99") == 0
        h_chunked = load_file(str(root / "rk_chunked" / "artifacts" / "direct_head.safetensors"))
        h_ref = load_file(str(root / "rk_ref" / "artifacts" / "direct_head.safetensors"))
        diff_w = float((h_chunked["heads.0.weight"] - h_ref["heads.0.weight"]).abs().max())
        assert diff_w < 1e-5, f"rank chunked vs ref heads.0.weight diff {diff_w}"
        nll_c = read_manifest(root / "rk_chunked")["results"]["val_best_raw"]["nll"]
        nll_r = read_manifest(root / "rk_ref")["results"]["val_best_raw"]["nll"]
        assert abs(nll_c - nll_r) < 1e-5, (nll_c, nll_r)
        # Also verify exact gradient parity (< 1e-5) of two-pass chunked vs unchunked rank backward!
        x_rk = torch.randn(40, 16)
        w_rk = torch.nn.Linear(16, 1)
        tgt_rk = torch.softmax(torch.randn(40), dim=0)
        z_full = w_rk(x_rk).squeeze(-1)
        F.cross_entropy(z_full, tgt_rk).backward()
        g_w_ref, g_b_ref = w_rk.weight.grad.clone(), w_rk.bias.grad.clone()
        w_rk.zero_grad()
        with torch.no_grad():
            z_all = torch.cat([w_rk(x_rk[i : i + 8]).squeeze(-1) for i in range(0, 40, 8)])
        z_leaf = z_all.detach().requires_grad_(True)
        (gz,) = torch.autograd.grad(F.cross_entropy(z_leaf, tgt_rk), z_leaf)
        for i in range(0, 40, 8):
            (w_rk(x_rk[i : i + 8]).squeeze(-1) * gz[i : i + 8]).sum().backward()
        assert float((w_rk.weight.grad - g_w_ref).abs().max()) < 1e-5
        assert float((w_rk.bias.grad - g_b_ref).abs().max()) < 1e-5

        # 5. Exact mid-epoch resume: stop TWICE mid-epoch across 3 epochs (30 rows, bs=3, ga=2 -> 5 steps/ep)
        # Verify EVERY row 0..29 is seen EXACTLY once per epoch (3 times total) and matches whole run!
        write_tiny_bundle(root / "mid_bundle", "nli_cross_encoder", epochs=3, batch_size=3, grad_accum=2)
        tr_p = root / "mid_bundle" / "data" / "train.jsonl"
        rows_30 = [
            {"state": f"w{i % 2} w{2 + (i % 15)} w{18 + (i % 15)}", "ground_truth": {"team": "billing" if i % 2 == 0 else "support"}}
            for i in range(30)
        ]
        tr_p.write_text("".join(json.dumps(r) + "\n" for r in rows_30), encoding="utf-8")
        bm_mid = json.loads((root / "mid_bundle" / "bundle_manifest.json").read_text(encoding="utf-8"))
        bm_mid["splits"]["train"]["file_sha256"] = sha256_file(tr_p)
        (root / "mid_bundle" / "bundle_manifest.json").write_text(json.dumps(bm_mid), encoding="utf-8")

        def collect_rows(store_dict: dict[int, list[int]]) -> Any:
            def _cb(ep: int, _ex_idxs: list[int], row_idxs: list[int]) -> None:
                store_dict.setdefault(ep, []).extend(row_idxs)
            return _cb

        whole_seen: dict[int, list[int]] = {}
        assert train_tiny(
            root / "nli_base", root / "mid_bundle", root / "mid_whole",
            "--eval-steps", "5", "--patience", "99", on_batch=collect_rows(whole_seen)
        ) == 0

        resumed_seen: dict[int, list[int]] = {}
        # Stop at step 2 (mid epoch 0), then resume & stop at step 7 (mid epoch 1 -> 5 steps after step 2), then finish!
        assert train_tiny(
            root / "nli_base", root / "mid_bundle", root / "mid_res",
            "--eval-steps", "5", "--patience", "99", stop_at=2, on_batch=collect_rows(resumed_seen)
        ) == EXIT_SPOT_INTERRUPTED
        assert train_tiny(
            root / "nli_base", root / "mid_bundle", root / "mid_res",
            "--resume", "--eval-steps", "5", "--patience", "99", stop_at=5, on_batch=collect_rows(resumed_seen)
        ) == EXIT_SPOT_INTERRUPTED
        assert train_tiny(
            root / "nli_base", root / "mid_bundle", root / "mid_res",
            "--resume", "--eval-steps", "5", "--patience", "99", on_batch=collect_rows(resumed_seen)
        ) == 0

        assert resumed_seen == whole_seen, "mid-epoch resume changed row order"
        for ep in range(3):
            c = Counter(resumed_seen[ep])
            assert len(c) == 30 and all(v == 1 for v in c.values()), f"epoch {ep} row counts: {c}"
        tot_counts = Counter(r for rs in resumed_seen.values() for r in rs)
        assert len(tot_counts) == 30 and all(v == 3 for v in tot_counts.values()), tot_counts
        assert sha256_file(root / "mid_res" / "artifacts" / "adapter_model.safetensors") == sha256_file(
            root / "mid_whole" / "artifacts" / "adapter_model.safetensors"
        )

        # 6. Streaming index parity vs compute_split_merkle_and_hashes
        schema_mid = json.loads((root / "mid_bundle" / "schema.json").read_text(encoding="utf-8"))
        ref_n, ref_sha, ref_merkle, ref_ex, ref_nm, _ = compute_split_merkle_and_hashes(tr_p)
        sp, st_store, ex_arr, nm_arr, _, _ = index_split_streaming(
            "train", tr_p, schema_mid, False, 0.7, collect_class_counts=True
        )
        sp.close()
        assert (sp.n_rows, sp.file_sha256, sp.state_merkle_sha256) == (ref_n, ref_sha, ref_merkle)
        assert set(dedup_sorted_u64(ex_arr)) == ref_ex and set(dedup_sorted_u64(nm_arr)) == ref_nm
        assert len(st_store) == 30

        # 7. Explicit --batch-size respected and recorded in manifest & identity
        assert train_tiny(
            root / "nli_base", root / "mid_bundle", root / "bs_explicit",
            "--batch-size", "5", "--grad-accum", "2", "--eval-steps", "99", "--patience", "99"
        ) == 0
        m_exp = read_manifest(root / "bs_explicit")
        assert m_exp["hyperparameters"]["batch_size"] == 5 and m_exp["hyperparameters"]["grad_accum"] == 2
        assert m_exp["trained_as"]["flags"]["batch_size"] == 5
        assert m_exp["trained_as"]["flags"]["grad_accum"] == 2
        assert m_exp["results"]["last_step"] == 3 * math.ceil(30 / 10)

        # 8. Resume refuses changed (batch_size, grad_accum) even with equal effective batch size,
        # refuses invalid --batch-size, and checks symmetric flag diffs.
        assert train_tiny(
            root / "nli_base", root / "mid_bundle", root / "bs_change",
            "--batch-size", "4", "--grad-accum", "2", "--eval-steps", "99", "--patience", "99", stop_at=1
        ) == EXIT_SPOT_INTERRUPTED
        for bad_flags in (
            ("--batch-size", "8", "--grad-accum", "1"),  # equal eff_bs=8, different schedule!
            (),  # bundle defaults (3, 1)
        ):
            try:
                train_tiny(
                    root / "nli_base", root / "mid_bundle", root / "bs_change",
                    "--resume", *bad_flags, "--eval-steps", "99", "--patience", "99"
                )
            except SystemExit as e:
                assert "Refusing to resume" in str(e) and "flags" in str(e), e
            else:
                raise AssertionError(f"accepted resumed checkpoint with changed flags {bad_flags}")
        try:
            train_tiny(root / "nli_base", root / "mid_bundle", root / "bs_bad", "--batch-size", "notanint")
        except SystemExit as e:
            assert "--batch-size" in str(e), e
        else:
            raise AssertionError("accepted non-integer --batch-size")
        try:
            refuse_foreign_checkpoint(
                {"run_id": "r", "bundle_manifest_sha256": "b", "base_sha256": "w", "total_steps": 1,
                 "flags": {"a": 1, "extra_old": 2}},
                {"run_id": "r", "bundle_manifest_sha256": "b", "base_sha256": "w", "total_steps": 1,
                 "flags": {"a": 1}},
                root / "fake_ckpt",
            )
        except SystemExit as e:
            assert "extra_old" in str(e), e
        else:
            raise AssertionError("refuse_foreign_checkpoint missed key present only in checkpoint")

        # 9. Windows non-pread fallback + concurrent locked reads + val_fallback FD cleanup
        sp_win, _, _, _, _, _ = index_split_streaming("train", tr_p, schema_mid, False, 0.7)
        try:
            ref_rows = [sp_win.read_row(i) for i in range(sp_win.n_rows)]
            sp_win._use_pread = False
            errs: list[BaseException] = []

            def _read_worker(tid: int) -> None:
                try:
                    for i in range(sp_win.n_rows):
                        idx = (i + tid * 7) % sp_win.n_rows
                        assert sp_win.read_row(idx) == ref_rows[idx]
                except BaseException as e:
                    errs.append(e)

            threads = [threading.Thread(target=_read_worker, args=(t,)) for t in range(4)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            assert not errs, errs
        finally:
            sp_win.close()
            assert sp_win._fd is None

        # Bundle without a `val` split exercises `val_fallback` and closes its FD cleanly.
        no_val_b = root / "no_val_bundle"
        write_tiny_bundle(no_val_b, "nli_cross_encoder", epochs=1, batch_size=4, grad_accum=1)
        nv_m = json.loads((no_val_b / "bundle_manifest.json").read_text(encoding="utf-8"))
        nv_m["splits"].pop("val", None)
        nv_m["splits"].pop("cal", None)
        (no_val_b / "bundle_manifest.json").write_text(json.dumps(nv_m), encoding="utf-8")
        assert train_tiny(root / "nli_base", no_val_b, root / "no_val_out", "--eval-steps", "99") == 0

        # 10. `leakage_texts` handles list-of-dict states + empty batch loss/rdrop guards
        lt = leakage_texts({"state": [{"b": 1, "a": 2}]})
        assert lt == {'[{"b":1,"a":2}]', '[{"a":2,"b":1}]'}, lt
        assert compute_batch_task_losses(torch.empty((0, 3)), []).shape == (0,)
        assert float(compute_batch_rdrop_kl([], []).item()) == 0.0
        assert float(compute_batch_rdrop_kl(torch.empty((0, 3)), torch.empty((0, 3))).item()) == 0.0

        # 11. Concurrent PreTrainedTokenizerFast calls serialized by lock never raise PyO3 borrow error
        from transformers import AutoTokenizer

        tok_c = AutoTokenizer.from_pretrained(str(root / "nli_base"), local_files_only=True)
        tok_c_lock = threading.Lock()
        tok_errs: list[BaseException] = []

        def _tok_worker(tid: int) -> None:
            try:
                for step_i in range(40):
                    with tok_c_lock:
                        out = tok_c(
                            [f"billing text {tid} {step_i}", f"other text {step_i}"],
                            add_special_tokens=False,
                            truncation=(step_i % 2 == 0),
                            max_length=16 if step_i % 2 == 0 else None,
                        )
                    assert len(out["input_ids"]) == 2
            except BaseException as e:
                tok_errs.append(e)

        t_threads = [threading.Thread(target=_tok_worker, args=(t,)) for t in range(4)]
        for th in t_threads:
            th.start()
        for th in t_threads:
            th.join()
        assert not tok_errs, tok_errs

        # 12. On CUDA: exercise real `_prefetch_loop` + mid-epoch `eval_steps=1` AND coalesced OOM
        # recovery when `batch_size=1, grad_accum=4` un-coalesces instead of crashing.
        if torch.cuda.is_available():
            pref_b = root / "cuda_pref_bundle"
            write_tiny_bundle(pref_b, "laya_joint_decision", epochs=1, batch_size=2, grad_accum=1)
            out_pref = root / "cuda_pref_out"
            argv_p = [
                "--device", "cuda", "--local-base-dir", str(root / "laya_base"),
                "--bundle-dir", str(pref_b), "--artifacts-dir", str(out_pref / "artifacts"),
                "--checkpoints-dir", str(out_pref / "checkpoints"),
                "--eval-steps", "1", "--patience", "99", "--no-save-every-eval", "--save-every-mins", "0",
            ]
            assert run_training(build_arg_parser().parse_args(argv_p), StopAtStep(0)) == 0

            # Coalesced OOM backoff with batch_size=1, grad_accum=4: probe passes (3 forwards at bs=4),
            # then step 1's coalesced pass (4th forward at bs=4) triggers OOM -> un-coalesces to bs=1!
            coal_b = root / "cuda_coal_bundle"
            write_tiny_bundle(coal_b, "laya_joint_decision", epochs=1, batch_size=1, grad_accum=4)
            out_coal = root / "cuda_coal_out"
            argv_c = [
                "--device", "cuda", "--local-base-dir", str(root / "laya_base"),
                "--bundle-dir", str(coal_b), "--artifacts-dir", str(out_coal / "artifacts"),
                "--checkpoints-dir", str(out_coal / "checkpoints"),
                "--eval-steps", "99", "--patience", "99", "--no-save-every-eval", "--save-every-mins", "0",
            ]
            big_seen = [0]

            def _oom_coalesced(mod: Any, inp: Any) -> None:
                if isinstance(mod, torch.nn.Embedding) and inp and isinstance(inp[0], torch.Tensor) and inp[0].dim() == 2:
                    if int(inp[0].size(0)) >= 4:
                        big_seen[0] += 1
                        if big_seen[0] >= 4:
                            raise torch.OutOfMemoryError("CUDA out of memory: simulated coalesced OOM")

            h_coal = hooks.register_module_forward_pre_hook(_oom_coalesced)
            try:
                assert run_training(build_arg_parser().parse_args(argv_c), StopAtStep(0)) == 0
            finally:
                h_coal.remove()
            oom_evs = [ev for ev in read_events(out_coal) if ev["event"] == "oom_backoff"]
            assert oom_evs and oom_evs[0]["batch_size"] == 1 and oom_evs[0]["grad_accum"] == 4, oom_evs

    print(
        f"Streaming self-test OK: 9-type CPU loss parity (max loss diff={max_diff_seen:.2e}, "
        f"grad diff={max_grad_diff_seen:.2e} < 1e-5), out_proj LoRA, val ECE, rank chunking, "
        "exact mid-epoch resume (30x3 rows), streaming index, Windows fallback, and --batch-size"
    )
    return 0


def self_test_control() -> int:
    """Verify L3 training controls: ~20 validations per run on a fixed val sample with final
    evaluation on all of val, `--max-train-rows` (count & percentage, never shrinking val/cal),
    `--max-steps`, run-identity resume refusals, and real-speed ETA after 2 minutes."""
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(123)

    # 1. `--max-train-rows` parser & resolver parity
    assert parse_max_train_rows("50000") == ("count", 50000, "50000")
    assert parse_max_train_rows("10%") == ("percent", 10.0, "10%")
    assert parse_max_train_rows("12.5%") == ("percent", 12.5, "12.5%")
    assert resolve_max_train_rows(parse_max_train_rows("10%"), 200) == 20
    assert resolve_max_train_rows(parse_max_train_rows("500"), 200) == 200
    for bad in ("", "0", "-5", "0%", "101%", "abc", "NaN%"):
        try:
            parse_max_train_rows(bad)
        except SystemExit:
            pass
        else:
            raise AssertionError(f"accepted invalid --max-train-rows {bad!r}")

    # 2. RealSpeedEta: ignores >=120s step-1 compile spike (never emitting 0.0s "measured"),
    # switches to "measured" only after 120s of post-step-1 training + eval time.
    eta = RealSpeedEta(first_step=0)
    eta.record_step(1, 150.0)  # compile warmup spike exceeding 120s
    s1_val, s1_src = eta.estimate(1, 1000, 50)
    assert s1_src == "estimate" and s1_val > 0.0, (s1_val, s1_src)

    for s in range(2, 151):
        eta.record_step(s, 0.25)
    # Only 149 * 0.25 = 37.25s post-step-1 (< 120s) -> still "estimate", not skewed by 150s spike!
    est_val, est_src = eta.estimate(150, 1000, 50)
    assert est_src == "estimate", (est_val, est_src)
    # 850 remaining steps * 0.25s = 212.5s
    assert abs(est_val - 212.5) < 1.0, est_val

    eta.record_eval(5.0)
    eta.record_eval(5.0)
    for s in range(151, 551):
        eta.record_step(s, 0.25)
    # Post-step-1 active time is 549 * 0.25 = 137.25s >= 120s -> "measured" using post-warmup anchor!
    # Remaining 450 steps * 0.25s = 112.5s + 9 remaining evals * 5.0s = 45.0s -> 157.5s
    meas_val, meas_src = eta.estimate(550, 1000, 50)
    assert meas_src == "measured", (meas_val, meas_src)
    assert abs(meas_val - 157.5) < 1.0, meas_val

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_tiny_base(root / "nli_base", "nli_cross_encoder")
        b_dir = root / "ctrl_bundle"
        write_tiny_bundle(b_dir, "nli_cross_encoder", epochs=4, batch_size=3, grad_accum=1)
        # Write 30 train rows, 30 val rows, 30 cal rows so total_steps = 40 (no --eval-steps -> ~20 evals!)
        for split_name, pref in (("train", "tr"), ("val", "va"), ("cal", "ca")):
            p = b_dir / "data" / f"{split_name}.jsonl"
            rows_data = [
                {
                    "id": f"{pref}_{i}",
                    "state": f"{pref} sample {i} " + ("refund invoice billing" if i % 2 == 0 else "server crash bug"),
                    "ground_truth": {"team": "billing" if i % 2 == 0 else "support"},
                }
                for i in range(30)
            ]
            p.write_text("".join(json.dumps(r) + "\n" for r in rows_data), encoding="utf-8")
        m_obj = json.loads((b_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
        for split_name in ("train", "val", "cal"):
            p = b_dir / "data" / f"{split_name}.jsonl"
            m_obj["splits"][split_name]["rows"] = 30
            m_obj["splits"][split_name]["file_sha256"] = sha256_file(p)
        (b_dir / "bundle_manifest.json").write_text(json.dumps(m_obj, indent=2), encoding="utf-8")

        # 3. ~20 validations on fixed 8-row val sample + final eval on ALL 30 val rows
        out_val = root / "out_val"
        assert train_tiny(
            root / "nli_base", b_dir, out_val, "--val-sample-rows", "8", "--patience", "99"
        ) == 0
        m_val = read_manifest(out_val)
        assert m_val["trained_as"]["flags"]["eval_every"] == 2, m_val["trained_as"]["flags"]
        assert m_val["trained_as"]["flags"]["val_sample_rows"] == 8
        assert m_val["results"]["val_eval_rows"] == 8
        assert m_val["results"]["val_total_rows"] == 30
        assert "val_best_sample" in m_val["results"]
        evs_val = read_events(out_val)
        mid_evals = [e for e in evs_val if e["event"] == "eval" and e.get("val_scope") != "full"]
        full_evals = [e for e in evs_val if e["event"] == "eval" and e.get("val_scope") == "full"]
        # Step 0 + 20 mid-run evals = 21 sample evals, plus 1 final full-val eval
        assert len(mid_evals) == 21, len(mid_evals)
        assert len(full_evals) == 1, full_evals
        assert full_evals[0]["val_loss"] == m_val["results"]["val_best_raw"]["nll"]

        # 4. `--max-train-rows` (percentage 50% -> 15 rows) shrinks ONLY train, never val/cal,
        # and `--resume` refuses a changed `--max-train-rows`!
        out_mtr = root / "out_mtr"
        seen_rows: set[int] = set()
        assert train_tiny(
            root / "nli_base", b_dir, out_mtr,
            "--max-train-rows", "50%", "--eval-steps", "99", "--patience", "99",
            stop_at=2, on_batch=lambda ep, ex_i, r_i: seen_rows.update(r_i),
        ) == EXIT_SPOT_INTERRUPTED
        for bad_mtr in (("--max-train-rows", "60%"), ("--max-train-rows", "15"), ()):
            try:
                train_tiny(
                    root / "nli_base", b_dir, out_mtr,
                    "--resume", *bad_mtr, "--eval-steps", "99", "--patience", "99",
                )
            except SystemExit as e:
                assert "Refusing to resume" in str(e) and "max_train_rows" in str(e), e
            else:
                raise AssertionError(f"accepted resume with changed --max-train-rows {bad_mtr}")
        # Resuming with the exact same `--max-train-rows 50%` succeeds and sees exactly 15 train rows!
        assert train_tiny(
            root / "nli_base", b_dir, out_mtr,
            "--resume", "--max-train-rows", "50%", "--eval-steps", "99", "--patience", "99",
            on_batch=lambda ep, ex_i, r_i: seen_rows.update(r_i),
        ) == 0
        assert len(seen_rows) == 15, len(seen_rows)
        m_mtr = read_manifest(out_mtr)
        assert m_mtr["trained_as"]["flags"]["max_train_rows"] == "50%"
        assert m_mtr["results"]["val_total_rows"] == 30

        # 5. `--max-steps 5` stops at step 5 and `--resume` refuses changed `--max-steps`!
        out_ms = root / "out_ms"
        assert train_tiny(
            root / "nli_base", b_dir, out_ms,
            "--max-steps", "5", "--eval-steps", "99", "--patience", "99", stop_at=2,
        ) == EXIT_SPOT_INTERRUPTED
        for bad_ms in (("--max-steps", "8"), ()):
            try:
                train_tiny(
                    root / "nli_base", b_dir, out_ms,
                    "--resume", *bad_ms, "--eval-steps", "99", "--patience", "99",
                )
            except SystemExit as e:
                assert "Refusing to resume" in str(e), e
            else:
                raise AssertionError(f"accepted resume with changed --max-steps {bad_ms}")
        assert train_tiny(
            root / "nli_base", b_dir, out_ms,
            "--resume", "--max-steps", "5", "--eval-steps", "99", "--patience", "99",
        ) == 0
        m_ms = read_manifest(out_ms)
        assert m_ms["results"]["last_step"] == 5, m_ms["results"]
        assert m_ms["trained_as"]["flags"]["max_steps"] == 5

        # 6. `--max-train-rows` + `class_weights="auto"` computes valid float weights per option,
        # and `--smoke-test` keeps `val_eval_rows == val_total_rows <= 8` without bogus full re-eval.
        b_cw = root / "cw_bundle"
        shutil.copytree(b_dir, b_cw)
        m_cw_in = json.loads((b_cw / "bundle_manifest.json").read_text(encoding="utf-8"))
        m_cw_in["hyperparameters"]["class_weights"] = "auto"
        (b_cw / "bundle_manifest.json").write_text(json.dumps(m_cw_in, indent=2), encoding="utf-8")
        out_cw = root / "out_cw"
        assert train_tiny(
            root / "nli_base", b_cw, out_cw,
            "--max-train-rows", "50%", "--max-steps", "3", "--eval-steps", "99", "--patience", "99",
        ) == 0
        out_smoke = root / "out_smoke"
        assert train_tiny(
            root / "nli_base", b_dir, out_smoke, "--smoke-test", "--val-sample-rows", "8"
        ) == 0
        m_smoke = read_manifest(out_smoke)
        assert m_smoke["results"]["val_eval_rows"] == m_smoke["results"]["val_total_rows"] <= 8, m_smoke["results"]
        assert "val_best_sample" not in m_smoke["results"], m_smoke["results"]

        # 7. Early stopping guards:
        #    (a) `--patience 0` disables early stopping completely even when every eval worsens.
        #    (b) With `--patience 1`, epoch 1 (`step < steps_per_epoch`) never counts bad_evals or stops,
        #        and dense `eval_every < 0.5 * steps_per_epoch` scales effective patience to >= 1.5 epochs.
        b_es = root / "es_bundle"
        write_tiny_bundle(b_es, "nli_cross_encoder", epochs=4, batch_size=2, grad_accum=1)
        # 22 train rows / batch 2 -> steps_per_epoch = 11, total_steps = 44, auto eval_every = 2 (< 0.5 * 11).
        out_p0 = root / "out_p0"
        assert train_tiny(root / "nli_base", b_es, out_p0, "--eval-steps", "2", "--patience", "0") == 0
        m_p0 = read_manifest(out_p0)
        assert m_p0["results"]["last_step"] == 44, m_p0["results"]
        assert m_p0["results"]["early_stopped"] is False, m_p0["results"]
        assert m_p0["results"]["patience"] == 0, m_p0["results"]
        assert m_p0["results"]["bad_evals"] == 0, m_p0["results"]

        out_ep1 = root / "out_ep1"
        assert train_tiny(root / "nli_base", b_es, out_ep1, "--patience", "1") == 0
        m_ep1 = read_manifest(out_ep1)
        # Must finish at least epoch 1 (step >= 11) and scale patience for dense eval_every=2 (ceil(1.5*11/2)=9).
        assert m_ep1["results"]["last_step"] >= 11, m_ep1["results"]
        assert m_ep1["results"]["patience"] == 9, m_ep1["results"]
        evs_ep1 = [e for e in read_events(out_ep1) if e["event"] == "eval" and e.get("step", 0) < 11]
        assert evs_ep1 and all(e.get("bad_evals", 0) == 0 for e in evs_ep1), evs_ep1

        # 1-epoch run with dense evals never early-stops before the epoch finishes.
        b_1ep = root / "one_ep_bundle"
        write_tiny_bundle(b_1ep, "nli_cross_encoder", epochs=1, batch_size=2, grad_accum=1)
        out_1ep = root / "out_1ep"
        assert train_tiny(root / "nli_base", b_1ep, out_1ep, "--eval-steps", "2", "--patience", "1") == 0
        m_1ep = read_manifest(out_1ep)
        assert m_1ep["results"]["last_step"] == 11, m_1ep["results"]
        assert m_1ep["results"]["early_stopped"] is False, m_1ep["results"]

    print(
        "Control self-test OK: ~20 evals on fixed val sample + full final val, "
        "--max-train-rows, --max-steps, early-stopping guards, resume identity refusals, and real-speed ETA"
    )
    return 0


def self_test_metrics() -> int:
    """Verify P5 per-question metrics & non-overlapping activity timings in `events.jsonl`,
    `metrics_history.jsonl`, and `training_manifest.json`, including across `--resume`."""
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(321)

    # 1. Unit check across ALL question families: choice, score (no ECE), multi_label (no ECE),
    #    rank & span primitives (loss + n only), extract `parts` excluded, 0-row skipped absent,
    #    and non-finite loss_val still counted in `n`.
    synth_scored = [
        ([2.0, 0.1], {"qid": "q_choice", "qtype": "choice", "target_kind": "single", "target": 0, "bucket": "choice:2"}),
        ([0.1, 2.0], {"qid": "q_choice", "qtype": "choice", "target_kind": "single", "target": 1, "bucket": "choice:2"}),
        ([1.5, 0.2, -0.3], {"qid": "q_score", "qtype": "score", "target_kind": "single", "target": 0, "bucket": "score:3"}),
        ([2.0, -2.0, 2.0], {"qid": "q_multi", "qtype": "choice", "target_kind": "multi_label", "target": [1, 0, 1], "bucket": "choice:3"}),
        ([1.0, -1.0], {"qid": "q_rank", "qtype": "rank", "target_kind": "rank", "target": [0, 1], "bucket": "rank"}),
        ([0.5, 1.5], {"qid": "q_span", "qtype": "span", "target_kind": "span", "target": [0, 1], "bucket": "span"}),
        ([2.0, -1.0], {"qid": "q_extract_part", "qtype": "choice", "target_kind": "single", "target": 0, "bucket": "choice:2"}),
    ]
    synth_losses = [0.2, float("nan"), 0.4, 0.3, 0.55, 0.65, 0.1]
    pq_unit = per_question_validation_metrics(synth_scored, synth_losses, parts={"q_extract_part"})
    assert set(pq_unit.keys()) == {"q_choice", "q_score", "q_multi", "q_rank", "q_span"}, pq_unit
    assert "q_extract_part" not in pq_unit and "q_zero_rows" not in pq_unit
    # Non-finite loss_val still increments `n` (2 rows seen), while mean finite loss is 0.2.
    assert pq_unit["q_choice"]["n"] == 2 and abs(pq_unit["q_choice"]["loss"] - 0.2) < 1e-6
    assert pq_unit["q_choice"]["accuracy"] == 1.0 and "ece" in pq_unit["q_choice"]
    # `score` and `multi_label` exclude ECE.
    assert pq_unit["q_score"]["n"] == 1 and "ece" not in pq_unit["q_score"]
    assert pq_unit["q_multi"]["n"] == 1 and pq_unit["q_multi"]["accuracy"] == 1.0 and "ece" not in pq_unit["q_multi"]
    # Primitives (`rank`, `span`) record `loss` and `n`, omitting `accuracy`.
    assert pq_unit["q_rank"] == {"n": 1, "loss": 0.55}, pq_unit["q_rank"]
    assert pq_unit["q_span"] == {"n": 1, "loss": 0.65}, pq_unit["q_span"]

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_tiny_base(root / "nli_base", "nli_cross_encoder")
        b_dir = root / "p5_bundle"
        write_tiny_bundle(b_dir, "nli_cross_encoder", epochs=2, batch_size=4, grad_accum=1)
        # Upgrade schema to 2 questions (`team` choice + `urgent` noul) so per-question metrics span multiple questions.
        multi_schema = {
            "team": {
                "type": "choice",
                "instructions": "Which team handles this ticket?",
                "criteria": {"billing": "invoice or charge", "support": "bug or crash"},
            },
            "urgent": {
                "type": "noul",
                "instructions": "Is this ticket urgent?",
                "criteria": None,
            },
        }
        (b_dir / "schema.json").write_text(json.dumps(multi_schema, indent=2), encoding="utf-8")
        for split_name, pref in (("train", "tr"), ("val", "va"), ("cal", "ca")):
            p = b_dir / "data" / f"{split_name}.jsonl"
            rows_data = [
                {
                    "id": f"{pref}_{i}",
                    "state": f"{pref} ticket {i} " + ("refund charge" if i % 2 == 0 else "server crash"),
                    "ground_truth": {
                        "team": "billing" if i % 2 == 0 else "support",
                        "urgent": (i % 3 == 0),
                    },
                }
                for i in range(12)
            ]
            p.write_text("".join(json.dumps(r) + "\n" for r in rows_data), encoding="utf-8")
        m_obj = json.loads((b_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
        m_obj["schema"]["questions"] = {
            "team": {"type": "choice", "num_options": 2},
            "urgent": {"type": "noul", "num_options": 2},
        }
        for split_name in ("train", "val", "cal"):
            p = b_dir / "data" / f"{split_name}.jsonl"
            m_obj["splits"][split_name]["rows"] = 12
            m_obj["splits"][split_name]["file_sha256"] = sha256_file(p)
        (b_dir / "bundle_manifest.json").write_text(json.dumps(m_obj, indent=2), encoding="utf-8")

        out = root / "out_p5"
        assert train_tiny(
            root / "nli_base", b_dir, out, "--eval-steps", "3", "--patience", "99", stop_at=4
        ) == EXIT_SPOT_INTERRUPTED
        int_manifest = read_manifest(out)
        assert int_manifest["status"] == "interrupted_resumable", int_manifest
        act_before = int_manifest["environment"]["activity_secs"]
        act_before_sum = sum(act_before.values())
        assert act_before_sum > 0.0 and act_before_sum <= int_manifest["environment"]["wall_time_secs"] + 0.5, (
            act_before_sum,
            int_manifest["environment"]["wall_time_secs"],
        )
        assert train_tiny(
            root / "nli_base", b_dir, out, "--resume", "--eval-steps", "3", "--patience", "99"
        ) == 0

        manifest = read_manifest(out)
        evs = read_events(out)
        history = [
            json.loads(line)
            for line in (out / "artifacts" / "metrics_history.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert history, "empty metrics_history.jsonl"
        for h in history:
            pq = h.get("per_question", {})
            assert set(pq.keys()) == {"team", "urgent"}, pq
            for qm in pq.values():
                assert qm["n"] == 12 and math.isfinite(qm["loss"]) and 0.0 <= qm["accuracy"] <= 1.0

        eval_evs = [e for e in evs if e["event"] == "eval"]
        step_evs = [e for e in evs if e["event"] == "step"]
        done_evs = [e for e in evs if e["event"] == "done"]
        assert len(eval_evs) >= 3 and len(step_evs) >= 1 and len(done_evs) == 1
        for e in eval_evs + done_evs:
            pq = e.get("per_question")
            assert isinstance(pq, dict) and set(pq.keys()) == {"team", "urgent"}, e
            act = e.get("activity_secs")
            assert isinstance(act, dict) and set(act.keys()) == set(ActivityTracker.KEYS), e
            assert all(v >= 0.0 and math.isfinite(v) for v in act.values()), act

        assert any(
            isinstance(e.get("train_loss_per_question"), dict)
            and set(e["train_loss_per_question"].keys()) <= {"team", "urgent"}
            and len(e["train_loss_per_question"]) >= 1
            for e in step_evs
        ), step_evs

        res = manifest["results"]
        env = manifest["environment"]
        assert set(res["val_pre_train_per_question"].keys()) == {"team", "urgent"}
        assert set(res["val_best_per_question"].keys()) == {"team", "urgent"}
        act_final = env["activity_secs"]
        assert set(act_final.keys()) == set(ActivityTracker.KEYS), act_final
        act_sum = sum(act_final.values())
        assert act_sum > act_before_sum, (act_before_sum, act_sum, act_final)
        assert act_sum > 0.0 and act_sum <= env["wall_time_secs"] + 0.5, (act_sum, env["wall_time_secs"], act_final)
        assert env["eval_passes"] >= 3, env
        if sys.platform != "win32":
            assert env.get("peak_host_rss_gb", 0.0) > 0.0, env

    print(
        "Metrics self-test OK: per-question eval/train metrics, non-overlapping activity_secs, "
        "and resume accumulation verified"
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Self-bootstrapping Lemmata System 1 GPU fine-tuning runner"
    )
    p.add_argument(
        "--bundle-dir",
        default=str(Path(__file__).resolve().parent),
        help="Path to bundle directory (default: the directory of this script)",
    )
    p.add_argument(
        "--artifacts-dir",
        default=None,
        help="Output directory for artifacts (default: artifacts next to the bundle)",
    )
    p.add_argument(
        "--checkpoints-dir",
        default=None,
        help="Directory for resumable Spot/SIGTERM checkpoints (default: checkpoints next to the bundle)",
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
    p.add_argument(
        "--device",
        choices=("auto", "cuda", "mps", "cpu"),
        default="auto",
        help="Where to train: the first NVIDIA GPU, an Apple GPU (in FP32), or the CPU (default: the "
        "first of them that is here)",
    )
    p.add_argument(
        "--cpu", action="store_const", const="cpu", dest="device", help="The same as --device cpu"
    )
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
        help="Activation checkpointing (default: the bundle's; auto = on when sampled p95 > 768 "
        "tokens, > 512 on a <=16 GB GPU, or > 384 for full fine-tuning on a <=24 GB GPU)",
    )
    p.add_argument(
        "--check-cuda",
        action="store_true",
        help="Check that PyTorch can use the first CUDA GPU, then exit",
    )
    p.add_argument("--merge-full", action="store_true", help="Also emit merged model.safetensors")
    p.add_argument(
        "--eval-steps",
        type=int,
        default=0,
        help="Validation interval in steps (default: ~20 evenly spaced validations across planned steps)",
    )
    p.add_argument(
        "--val-sample-rows",
        type=int,
        default=None,
        help="Fixed seeded validation sample size for mid-run evals (default: 2048; 0 = all of val; "
        "final eval of the best checkpoint always runs on all of val)",
    )
    p.add_argument(
        "--patience",
        type=int,
        default=3,
        help="Early stopping patience on val_nll (<= 0 disables early stopping)",
    )
    p.add_argument(
        "--max-train-rows",
        default=None,
        help="Cap training rows by count (e.g. 50000) or percentage (e.g. 10%%); val and cal never shrink",
    )
    p.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Stop training after at most this many optimizer steps",
    )
    p.add_argument(
        "--lr-head",
        type=float,
        default=None,
        help="Learning rate of the decision heads (default: the bundle's)",
    )
    p.add_argument(
        "--batch-size",
        default=None,
        help="Micro-batch size (positive integer, or 'auto' to auto-fit to GPU VRAM; default: bundle's)",
    )
    p.add_argument(
        "--grad-accum",
        type=int,
        default=None,
        help="Gradient accumulation steps (default: the bundle's, or auto when --batch-size auto)",
    )
    p.add_argument(
        "--no-compile",
        action="store_true",
        help="Disable per-layer torch.compile on CUDA (default: enabled automatically for large runs)",
    )
    p.add_argument(
        "--save-every-mins",
        type=float,
        default=10.0,
        metavar="N",
        help="Save checkpoints/last at least this often, for --resume after a crash (default: 10; 0 turns "
        "the timer off)",
    )
    p.add_argument(
        "--save-every-eval",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save checkpoints/last after each validation too, unless saving would take more than a "
        "tenth of the time (default: on)",
    )
    p.add_argument(
        "--on-checkpoint-cmd",
        default=None,
        help="Optional shell command run after saving a resumable checkpoint; training waits for it",
    )
    p.add_argument(
        "--events-file",
        default=None,
        metavar="PATH",
        help="Where live progress goes, one JSON object per line (default: events.jsonl in --artifacts-dir)",
    )
    p.add_argument(
        "--emit-events", action="store_true", help="Also print each line of --events-file on stdout"
    )
    p.add_argument(
        "--metrics-out", default=None, metavar="PATH", help="Also write the final metrics as JSON to this file"
    )
    p.add_argument(
        "--tensorboard",
        default=None,
        metavar="LOGDIR",
        help="Also log the metrics for TensorBoard (needs `uv run --with tensorboard train.py`)",
    )
    p.add_argument(
        "--wandb",
        default=None,
        metavar="PROJECT[/RUN]",
        help="Also send the metrics and the training settings to Weights & Biases, with WANDB_API_KEY "
        "(needs `uv run --with wandb train.py`)",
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
        "--self-test-download",
        action="store_true",
        help="Check on a pretend Hub that every base arrives with its weights, then exit",
    )
    p.add_argument(
        "--self-test-foreign-code",
        action="store_true",
        help="Check on tiny CPU runs that no Python code from the folder of a base runs, then exit",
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
        "--self-test-batches",
        action="store_true",
        help="Check on tiny CPU runs how batches, gradients, and labels count, then exit",
    )
    p.add_argument(
        "--self-test-primitives",
        action="store_true",
        help="Check what rank and span heads read and learn, also on tiny CPU runs, then exit",
    )
    p.add_argument(
        "--self-test-taxonomy",
        action="store_true",
        help="Check on tiny CPU runs that a label of a taxonomy counts by the weight of its node, then exit",
    )
    p.add_argument(
        "--self-test-recovery",
        action="store_true",
        help="Check on tiny CPU runs what happens after a kill, without memory, and with NaN losses, then exit",
    )
    p.add_argument(
        "--self-test-device",
        action="store_true",
        help="Check the choice of device and precision, and train on an Apple GPU if there is one, then exit",
    )
    p.add_argument(
        "--self-test-stale-cleanup",
        action="store_true",
        help="Check on tiny CPU runs that a reused directory keeps no earlier run's files, then exit",
    )
    p.add_argument(
        "--self-test-streaming",
        action="store_true",
        help="Check CPU 1e-5 batched-loss parity, streaming index, mid-epoch resume row counts, "
        "out_proj LoRA, val ECE, rank chunking, and --batch-size, then exit",
    )
    p.add_argument(
        "--self-test-control",
        action="store_true",
        help="Check ~20 fixed-sample validations + full final val, --max-train-rows, --max-steps, "
        "resume refusals, and real-speed ETA, then exit",
    )
    p.add_argument(
        "--self-test-metrics",
        action="store_true",
        help="Check per-question validation/training metrics and non-overlapping activity timings, then exit",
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
    # lemmata starts `uv` in the folder of this script. The paths of the user are relative to theirs.
    os.chdir(os.environ.pop("LEMMATA_STARTED_IN", "."))
    parser = build_arg_parser()
    args = parser.parse_args()
    # `lemmata finetune run` starts one shared copy of this script, so its own directory says nothing.
    run_dir = Path(args.bundle_dir).resolve().parent
    if args.artifacts_dir is None:
        args.artifacts_dir = str(run_dir / "artifacts")
    if args.checkpoints_dir is None:
        args.checkpoints_dir = str(run_dir / "checkpoints")
    self_tests: list[Any] = []
    if args.self_test_chunking is not None:
        self_tests.append(lambda: self_test_chunking(args.self_test_chunking))
    if args.self_test_distill:
        self_tests.append(self_test_distill)
    if args.self_test_resume:
        self_tests.append(self_test_resume)
    if args.self_test_stale_cleanup:
        self_tests.append(self_test_stale_cleanup)
    if args.self_test_batches:
        self_tests.append(self_test_batches)
    if args.self_test_primitives:
        self_tests.append(self_test_primitives)
    if args.self_test_taxonomy:
        self_tests.append(self_test_taxonomy)
    if args.self_test_recovery:
        self_tests.append(self_test_recovery)
    if args.self_test_device:
        self_tests.append(self_test_device)
    if args.self_test_download:
        self_tests.append(self_test_download)
    if args.self_test_foreign_code:
        self_tests.append(self_test_foreign_code)
    if args.self_test_streaming:
        self_tests.append(self_test_streaming)
    if args.self_test_control:
        self_tests.append(self_test_control)
    if args.self_test_metrics:
        self_tests.append(self_test_metrics)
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
