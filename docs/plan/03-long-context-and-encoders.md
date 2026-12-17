# Phase 3: Arbitrary HF Encoders, 8k Long-Context Trajectory Parity, and Evidence Attribution (`v0.1.3`)

**Goal**: Make `lemmata` genuinely competitive on **long multi-turn agent trajectories** (Judgment Kaggle / JEV / raven-1 style tasks) by removing the 8-checkpoint hardcoding, eliminating train-vs-inference truncation drift, unlocking 8192-token encoders + MIL window pooling, supporting pluggable trajectory preprocessors, and emitting zero-overhead turn/chunk-level evidence attribution.

---

## 1. Current Gaps & Bottlenecks for Agent Trajectories

1. **Hardcoded 8 checkpoints**: `Checkpoint` (`src/model/checkpoint.rs`) enumerates 8 fixed repos. You cannot run `lemmata download` or `lemmata finetune run` against an arbitrary Hugging Face encoder (e.g., `answerdotai/ModernBERT-large`, `answerdotai/ModernBERT-base`, `EuroBERT/EuroBERT-610m`, `jhu-clsp/mmBERT-base`, `microsoft/deberta-v3-large`, or a team-published fine-tuned HF repo).
2. **Severe train-vs-inference truncation drift**:
   - `train.py` lines 1054, 1110, 1157 hard-truncate prefixes (`[:room]`) at `512` (`english`, `deberta-v3`, `modernbert-nli`), `1024` (`typed-decisions`, `multilingual`), or `2048` (`eurobert`, `neobert`). Multi-turn agent trajectories frequently span 2k–32k tokens — prefix truncation throws away the outcome turns!
   - Native inference in `src/model/native.rs` artificially caps `NliModel` at `DEFAULT_NLI_MAX_LEN = 512` (`native.rs:29,1100`) and `MlmModel` at `MLM_MAX_LEN = 2048` (`native.rs:1280,1371`), even when ModernBERT/EuroBERT natively support `8192` tokens!
   - `train.py` has no gradient checkpointing, so training ModernBERT/EuroBERT at 4096–8192 tokens on a 24 GB L4/A10G OOMs without it.
3. **Training recipe gaps already flagged by `lemmata` itself**:
   - `DatasetVerifier` (`src/engine/dataset.rs:3619`) recommends *"Enable class-weighted loss during fine-tuning"* on imbalanced datasets, yet neither `finetune prepare` nor `train.py` supports class weights or focal loss.
   - `mlm_cloze` training (`train.py:1267-1306`) runs unbatched (`batch_size=1`) and recomputes the `"N/A"` contextual baseline every single example.
4. **No preprocessing hook or evidence attribution**:
   - Competitors need to experiment with how raw multi-turn JSON trajectories (messages, tool calls, tool outputs, errors, final answers) are compacted into encoder input text.
   - Decision outputs only report winning label + probabilities, without telling the user *which turns or chunks* drove the verdict.

---

## 2. Arbitrary Hugging Face Encoder Support

### Architecture Compatibility Matrix (100% Native Candle)
Any Hugging Face checkpoint whose `config.json` / `encoder/config.json` / `rl_agent_config.json` matches one of `lemmata`'s 5 native Candle backbones works out of the box:

| Backbone (`model_type`) | Native Candle Loader | Supported Heads / Paradigms | Max Context |
|---|---|---|---|
| `modernbert` (incl. `mmbert` / Laya) | `candle_transformers::models::modernbert` | `LayaJointDecision` (Laya head), `PairwiseNliCrossEncoder` (`ForSequenceClassification`), `MlmCloze` (`ForMaskedLM`), or **new `DirectClassifier` (`ForSequenceClassification` multi-class/ordinal/binary head)** | Up to `8192` |
| `deberta-v2` (DeBERTa-v3) | `candle_transformers::models::debertav2` | `PairwiseNliCrossEncoder`, `DirectClassifier` | Up to `4096` (position-bucket safe; default `512`–`1536`) |
| `eurobert` (`EuroBERT-210m`, `610m`, `2.1B`) | `src/model/eurobert.rs` | `MlmCloze`, `DirectClassifier` (pooled linear head on fine-tuned checkpoints!) | Up to `8192` |
| `neobert` | `src/model/neobert.rs` | `MlmCloze`, `DirectClassifier` | Up to `4096` |

### Key Implementation Steps
1. **`DirectClassifier` head paradigm (for arbitrary base encoders!)**:
   - Currently, if you take a raw pretrained encoder like `answerdotai/ModernBERT-large` or `EuroBERT/EuroBERT-610m` and fine-tune it on a fixed competition schema, forcing it through MLM cloze (`"Answer: [MASK]"`) is slower and weaker than attaching a clean `ClassificationHead` (`Linear(hidden, num_options)` per question, or a Laya-style joint marker head initialized on top of `ModernBERT-large` / `EuroBERT-610m`!).
   - Support two clean paths for arbitrary HF repos (`-c hf:org/repo` or local dir):
     - **Path A (Recommended for multi-question schemas)**: Attach/initialize a **Laya-compatible joint decision head** (or task-specific multi-head linear classifier saved in `adapter_model.safetensors` / `model.safetensors` with schema metadata in `lemmata_head_config.json`) on top of any supported encoder backbone — keeps single-forward-pass efficiency across all questions!
     - **Path B (Existing HF NLI / Laya checkpoints)**: Auto-detect paradigm via `registry::inspect_model_directory` and use existing `LayaModel`, `NliModel`, or `MlmModel` loaders unchanged.
2. **Extend `lemmata download` & `ModelSpec`**:
   - Allow `lemmata download -c hf:answerdotai/ModernBERT-large` (downloads to `models/hf/<org>--<repo>/`).
   - Allow `-c hf:<org>/<repo>` or `-c <local-dir>` in `finetune prepare`, `finetune run`, `classify`, `test`, `report`, `experiment`, `compare`, and `ensemble` (extending `peft_defaults_for` to inspect `config.json`'s `model_type` dynamically instead of switching only on the 8-variant `Checkpoint` enum!).

---

## 3. Long-Context Training & Inference Parity (Up to 8192 Tokens)

### A. Configurable `--max-len` (Train & Inference)
1. Add `--max-len <N>` to `finetune prepare` / `finetune run` (and `--max-len` override on `classify`/`test`/`report`/`experiment`, defaulting to `training_manifest.json`'s `base_model.max_len` when an adapter/fine-tuned model is loaded!).
2. Remove hard ceilings where the model config supports longer sequences:
   - `native.rs`: honor `manifest.base_model.max_len` (and CLI `--max-len`) up to `config.max_position_embeddings` for `LayaModel`, `NliModel`, and `MlmModel` (lifting `DEFAULT_NLI_MAX_LEN = 512` and `MLM_MAX_LEN = 2048` to be *defaults* rather than hard clamps!).
   - `eurobert.rs` & `neobert.rs`: dynamically build RoPE tables up to the requested `max_len` (capped at `config.max_position_embeddings`) and check memory budget cleanly.
3. **Gradient Checkpointing + Memory Efficiency in `train.py`**:
   - Add `--grad-checkpointing` (auto-enabled when `max_len > 1024` or VRAM ≤ 24 GB) calling `encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})`.
   - Use SDPA / FlashAttention-2 (via PyTorch SDPA backend on Ampere+/Ada/Hopper) so 4096–8192 token ModernBERT/EuroBERT runs smoothly in `bf16` on a single 24 GB L4/A10G.

### B. Chunking Parity (`head-tail` & `sliding-window` MIL) in `train.py`
Add `--chunk-strategy <truncate|head-tail|sliding-window>` (and `--max-windows <N>`, default `4`) to `finetune prepare`/`run` and `train.py`:
- **`head-tail`**: Tokenize full trajectory, keep first 25% + last 75% tokens (`head + [SEP/...] + tail`) — exact parity with Candle's `state_windows` (`native.rs`), ideal for agent trajectories where the initial user task is at the start and the outcome/failure is at the end!
- **`sliding-window` (Multiple-Instance Learning / MIL pooling)**:
  - Split long state into up to `max_windows` overlapping windows (`1/3` overlap, matching Candle).
  - Forward all windows, compute differentiable attention/confidence-weighted logit pooling (`logsumexp` or confidence² + tail-recency weighting matching `chunking.rs::pool_window_logits`), and backpropagate end-to-end through the pooled logits!
  - Persist `chunk_strategy` and `max_len` in `training_manifest.json` so Candle inference automatically uses the exact same settings at eval/serve time.

### C. Training Quality Fixes in `train.py`
1. **Class-weighted & focal loss (`--class-weights auto|none|<json>`, `--focal-gamma <f64>`)**:
   - `auto`: inverse-sqrt (`(N / (K * n_c))^0.5`, clipped to `[0.5, 5.0]`) computed on `train` split only and recorded in `training_manifest.json`. Directly resolves the warning emitted by `lemmata dataset verify`.
2. **Batched MLM cloze training**:
   - Batch multiple `mlm_cloze` examples per step and compute the `"N/A"` contextual calibration baseline **once per optimizer step** (instead of once per example), giving ~5–10× speedup for EuroBERT/NeoBERT fine-tuning.
3. **Laya head budget option**: Allow `--head-max-len <N>` override when questions have rich rubric criteria, matching Candle's `manifest.base_model.head_max_len`.

---

## 4. Pluggable Trajectory Preprocessor & Turn/Chunk Evidence Attribution

### A. Pluggable `--preprocessor` + Built-In Trajectory Serializer
Competitors in the Judgment Kaggle challenge will iterate heavily on preprocessing (e.g., stripping noisy raw file dumps, highlighting tool errors, summarizing repetitive stdout, formatting turns compactly).

1. **Built-in turn-aware trajectory serializer (`--trajectory-format compact|turns|errors-focused`)** in `src/datasource/trajectory.rs`:
   - Recognizes common multi-turn agent trace schemas (`messages` / `turns` / `steps` / `trajectory` arrays with `role`, `content`, `tool_calls`, `tool_output`, `error` fields).
   - Formats into clean, token-efficient indexed turns (`[T01 USER] ...`, `[T02 TOOL:bash ERR] ...`, `[T14 ASSISTANT] ...`) with configurable per-tool-output char budget (`--max-tool-chars`, preserving head + tail of stack traces/diffs) while preserving turn boundaries (`turn_spans`) for evidence attribution!
2. **Pluggable external preprocessor hook (`--preprocessor "<cmd>"`)**:
   - Works uniformly across `dataset import`, `classify`, `test`, `report`, `finetune run`, `experiment`, and `climb`.
   - Streams `DataItem` JSONL on stdin and reads transformed `DataItem` JSONL on stdout (preserving `id`, `ground_truth`, `meta`, and optional `evidence_units` array while rewriting `state`).
   - Computes SHA-256 of the preprocessor command/script and records it in `dataset_manifest.json`, `training_manifest.json`, and `--cache` fingerprints so changing your preprocessor never collides with stale caches or hidden experiment diffs!

### B. Zero-Overhead Turn / Chunk Evidence Attribution
Add optional `--with-evidence` (default on when `--chunk-strategy sliding-window` or trajectory turns are present):
- **Mechanism**: During sliding-window or turn-segmented forward passes, `lemmata` already computes per-window logits `z_w` and pooling weights `α_w` (plus per-window margin `z_w[winner] - max_{j≠winner} z_w[j]`).
- **Output (`DecisionAnswer.evidence`)**:
  ```json
  "evidence": [
    {
      "window_idx": 3,
      "turn_ids": ["T11", "T12"],
      "char_span": [8420, 11290],
      "weight": 0.62,
      "margin_delta": 2.41,
      "excerpt": "[T12 TOOL:bash ERR] AssertionError: expected 200 got 500..."
    }
  ]
  ```
- **Cost**: **0 ms extra inference latency** (reuses window forward passes already executed for classification), and works across Laya, NLI, MLM, and DirectClassifier checkpoints!
- Users who want finer word-level attribution on a single item can still run `lemmata explain` (now optionally scoped to the top-ranked evidence window instead of ablating an entire 8k-token trace!).

---

## 5. Verification Plan (`v0.1.3`)

- [ ] Parity tests confirm `head-tail` and `sliding-window` token slicing in `train.py` match `src/model/native.rs::state_windows` byte-for-byte on multi-turn fixture traces.
- [ ] Fine-tune + native Candle inference test on an arbitrary HF encoder (e.g. `answerdotai/ModernBERT-base` or `EuroBERT/EuroBERT-210m`) at `max_len=4096` with `--grad-checkpointing` and `--class-weights auto` on an AWS L4 GPU.
- [ ] Verify `--preprocessor` hash propagation into `training_manifest.json` and cache invalidation.
- [ ] Verify `DecisionAnswer.evidence` returns valid turn IDs / char spans and zero latency regression in `lemmata bench`.
- [ ] Full CI + `cargo audit --deny warnings` pass; tag `v0.1.3`.
