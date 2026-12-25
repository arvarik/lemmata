# Models, Backends, Benchmarks, and Serving

Detailed reference for `lemmata` checkpoints, native inference backends, accuracy and latency benchmarks, remote-code models, HTTP serving (`lemmata serve`), remote servers, and installation options.

## Laya Decision Models

**Laya** is an open-weight family of non-autoregressive "System 1" decision models designed for fast, structured classification in a single forward pass. Rather than generating free-form text, Laya reads an input state (raw text, email, ticket, or JSON) and returns calibrated answers across three typed primitives:

1. **`choice`**: selects a label from discrete candidates with calibrated probabilities.
2. **`score`**: predicts an ordinal rubric value (for example, `0` to `4`).
3. **`noul`**: outputs calibrated confidence for a boolean assertion (`true` / `false`).

Fine-tuning with `--direct-head` adds three more question types: `rank`, `span`, and `extract` (see [Data and Schemas](data-and-schemas.md)).

### Built-in Laya Checkpoints

| Checkpoint | Backbone Encoder | Parameters | Context Window | Head Budget | Best For |
|---|---|---|---|---|---|
| **`convaiinnovations/laya`** (`english`) | ModernBERT-large | 421M | 512 tokens | 192 tokens | English classification, guardrails, email triage (~39.5 ms) |
| **`convaiinnovations/laya-multilingual`** (`multilingual`) | mmBERT-base | 322M | 1024 tokens | 256 tokens | 100+ languages, ~2.2x faster forward pass (~32.8 ms) |
| **`convaiinnovations/laya-typed-decisions`** (`typed-decisions`) | ModernBERT-large | 421M | 1024 tokens | 256 tokens | Enterprise workflows (0.766 acc after fine-tuning) |

Latency and accuracy figures above are Convai's own measurements on a Tesla T4, not `lemmata` benchmarks. Convai reports that base checkpoints are close to chance on zero-shot typed decisions and are over-confident until recalibrated on your own data with `lemmata calibrate`.

## Managing Models (`lemmata models`)

`lemmata models list` shows the recommended checkpoints and which ones are installed locally. `lemmata models download` uses a built-in HTTP client (no Python or `hf` CLI required), resumes interrupted downloads, verifies weight SHA-256 digests, and records the commit in `lemmata_source.json`. For gated models, set `HF_TOKEN` or log in via `hf auth login`.

```bash
lemmata models list
lemmata models search toxicity
lemmata models info hf:answerdotai/ModernBERT-base

# Built-in checkpoint (--dry-run lists files and sizes without downloading)
lemmata models download english --dry-run
lemmata models download multilingual

# Any ModernBERT, DeBERTa-v2/v3, BERT, RoBERTa, XLM-R, ELECTRA, DistilBERT, EuroBERT, NeoBERT, or Laya-compatible encoder
lemmata models download hf:answerdotai/ModernBERT-base

# Inspect family, head paradigm, size, context limit, and supported commands
lemmata models inspect multilingual

# Import an already-cached Hugging Face model without copying from the Hub again
lemmata models import hf:answerdotai/ModernBERT-base

# Publish a fine-tuned model (without --yes, prints what would be uploaded)
lemmata models push runs/ft_v1/artifacts --repo my-org/my-model
```

If a command needs a built-in checkpoint that is not installed locally, `lemmata` offers to download it interactively when attached to a terminal, or prints the exact `lemmata models download <model>` command when non-interactive.

### Model Directory Lookup Order

`lemmata` resolves a named checkpoint from the first matching directory:

1. `--models-dir <DIR>` (global flag), else `$LEMMATA_MODELS_DIR`. When either is set, no other directory is searched and new downloads go there.
2. `./models/` (never used automatically for `hf:` remote-code models, because a working directory can come from an untrusted project; pass an explicit path or `--models-dir` if you trust it).
3. `~/.cache/lemmata/models/` (`$XDG_CACHE_HOME/lemmata/models/`), where new downloads go by default.

Pass `-c <path>` to use a model directory directly. `lemmata` never writes into `~/.cache/huggingface/hub`.

### BERT, RoBERTa, XLM-R, ELECTRA, and DistilBERT

An NLI checkpoint in these families classifies zero-shot (`minilm-nli` is the smallest built-in one, at 82M parameters). Base encoders without an NLI head must be fine-tuned first (`lemmata finetune run`), which trains one linear head per question. `lemmata models info` and `lemmata models inspect` report which commands apply.

These encoders read at most 512 tokens per window (`--chunk-strategy` controls longer text). `lemmata` reads `model.safetensors` and `tokenizer.json` exclusively; it never opens `.bin` Python pickle files.

## Inference Backends and Devices

`lemmata` runs model weights natively in Rust with [candle](https://github.com/huggingface/candle) (Metal + Accelerate on macOS; CPU or CUDA 12 on Linux).

| `--backend` / `LEMMATA_BACKEND` | Behavior |
|---|---|
| `native` (default) | Native inference only. Fails when a checkpoint has no local weights (or offers download in a TTY) |
| `auto` | Runs natively when weights and native support exist; otherwise simulates with the keyword mock and warns once per checkpoint on stderr |
| `mock` | Deterministic keyword-rule simulator for tests and offline demos; runs no model |

Mock results always carry a `mock:` model ID prefix so simulated decisions cannot pass for real model output.

| `--device` / `LEMMATA_DEVICE` | Behavior |
|---|---|
| `auto` (default) | Metal GPU on macOS, else NVIDIA GPU on CUDA 12 builds, else CPU |
| `cpu` | Force CPU execution (parallelized across items) |
| `metal` | Force Apple Metal GPU (fails if unavailable) |
| `cuda` | Force NVIDIA GPU (`LEMMATA_CUDA_ORDINAL` selects GPU index, default `0`) |

`--gpu-batch N` (or `LEMMATA_GPU_BATCH`) scores `N` items in one batched forward pass on a GPU (`latency_ms` is each item's share of its batch). Measure with `lemmata bench` before raising it on Metal.

### Scoring Paradigms

| How `lemmata` scores options | Checkpoints |
|---|---|
| Laya joint decision head | `english`, `multilingual`, `typed-decisions` |
| NLI zero-shot cross-encoder | `modernbert-zeroshot`, `modernbert-nli`, `deberta-v3`, `minilm-nli` |
| Masked-LM cloze verbalizer | `eurobert`, `neobert` |

- **Laya many-option tournament:** when option descriptions exceed the head token budget (192 tokens for `english`, 256 for `multilingual`), `lemmata` scores groups that fit and runs a final round among the leaders rather than truncating options to 2 tokens each.
- **NLI cross-encoders:** score each option via `"This text is about {label}."` (customizable via `--hypothesis-template`), batched per question. `noul` uses the question's statement as the hypothesis.
- **Masked-LM verbalizers:** use cloze scoring with contextual calibration against `"N/A"` (capped at 2048 tokens by default).
- **Routing (`route` / `auto-best`):** uses the meta-router checkpoint when installed, otherwise routes by Unicode script across installed Laya checkpoints. For > 20 options, it picks an installed NLI checkpoint.
- **Long text (`--chunk-strategy`):** `truncate-prefix` reads the start, `head-tail` keeps the first 25% and last 75% of the token budget, and `sliding-window` pools logits across overlapping windows.

## Latency, Memory, and Zero-Shot Benchmarks

### Single-Item Latency and Peak Memory (Apple M5 Pro, 3 questions on `data/customer_support.jsonl`)

Measured with `lemmata --device cpu bench -c english --iterations 5 --warmup 2` (and `--device metal`), peak RSS from `/usr/bin/time -l`:

| Checkpoint | CPU p50 / p95 | CPU peak memory | Metal p50 / p95 | Metal peak memory |
|---|---|---|---|---|
| `english` | 306 / 332 ms | 2.6 GB | 95 / 101 ms | 1.6 GB |
| `multilingual` | 126 / 148 ms | 2.7 GB | 44 / 51 ms | 1.7 GB |
| `typed-decisions` | 309 / 335 ms | 2.6 GB | 95 / 101 ms | 1.6 GB |
| `route` | 310 / 335 ms | 2.6 GB | 95 / 101 ms | 1.6 GB |
| `modernbert-zeroshot` | 501 / 554 ms | 2.4 GB | 140 / 152 ms | 1.5 GB |
| `modernbert-nli` | 511 / 558 ms | 3.0 GB | 140 / 152 ms | 3.0 GB |
| `deberta-v3` | 1286 / 1384 ms | 2.9 GB | 230 / 243 ms | 1.8 GB |
| `eurobert` | 112 / 118 ms | 2.6 GB | 31 / 32 ms | 2.6 GB |
| `neobert` | 186 / 189 ms | 1.9 GB | 44 / 45 ms | 1.9 GB |

### Zero-Shot Accuracy on Public Datasets (95% intervals)

Measured with `lemmata eval` (95% cluster-bootstrap intervals in tables, Wilson 95% intervals also recorded in `--json`) on 1,000 seeded random test items from AG News and Banking77, the full SST-2 validation split (872), and 900 tweets from `cardiffnlp/tweet_sentiment_multilingual` (300 each in German, Spanish, and Arabic):

| Checkpoint | AG News (1,000) | SST-2 (872) | Banking77 (1,000) | Multilingual sentiment (900) |
|---|---|---|---|---|
| `english` | 92.3% (90-94) | 88.9% (87-91) | 58.3% (55-61) | 47.6% (44-51) |
| `multilingual` | 92.6% (91-94) | 82.2% (80-85) | 54.0% (51-57) | 49.9% (47-53) |
| `typed-decisions` | 92.5% (91-94) | 88.9% (87-91) | 57.1% (54-60) | 48.9% (46-52) |
| `route` | 89.3% (87-91) | 95.1% (93-96) | 71.0% (68-74) | 57.8% (55-61) |
| `modernbert-zeroshot` | 87.4% (85-89) | 94.7% (93-96) | 70.5% (68-73) | 47.6% (44-51) |
| `modernbert-nli` | 89.8% (88-92) | 96.0% (94-97) | 71.0% (68-74) | 48.4% (45-52) |
| `deberta-v3` | 89.3% (87-91) | 95.2% (94-96) | 67.8% (65-71) | 61.2% (58-64) |
| `eurobert` | 65.8% (63-69) | 78.7% (76-81) | 34.3% (31-37) | 46.4% (43-50) |
| `neobert` | 62.1% (59-65) | 78.9% (76-81) | 42.8% (40-46) | 37.9% (35-41) |

### Bundled Sample Smoke Benchmarks (`lemmata guide --samples .`)

| Checkpoint | Golden (24 items, 72 questions) | Support (6 items, 18 questions) |
|---|---|---|
| `english` | 68.1% | 83.3% |
| `multilingual` | 62.5% | 66.7% |
| `typed-decisions` | 83.3% | 94.4% |
| `route` | 70.8% | 94.4% |
| `modernbert-zeroshot` | 59.7% | 83.3% |
| `modernbert-nli` | 61.1% | 77.8% |
| `deberta-v3` | 83.3% | 83.3% |
| `eurobert` | 55.6% | 55.6% |
| `neobert` | 72.2% | 44.4% |
| `minilm-nli` | 56.9% | 77.8% |

## Models Requiring Author Python Code (`--trust-remote-code`)

Some decision models run only with their authors' Python code. `lemmata` launches an isolated Python worker only after explicit opt-in via `--trust-remote-code` or a commit-pinned entry in `~/.config/lemmata/trusted_models.toml` (see [SECURITY.md](../SECURITY.md)). **Read the repository code before trusting it.**

```bash
lemmata models download hf:vllm-sr/d3-edge
lemmata classify -c hf:vllm-sr/d3-edge --trust-remote-code --file data/customer_support.jsonl --schema schema/questions.json
```

| Model | Context Limit (tokens) |
|---|---|
| `hf:vllm-sr/Decision-1.0-Kai-0.6B`, `hf:vllm-sr/Decision-1.0-Eos-0.8B` | 1,024 and 16,384 |
| `hf:vllm-sr/Decision-2.0-Kai-0.6B`, `hf:vllm-sr/Decision-2.0-Eos-0.8B` | 8,192 and 16,384 |
| `hf:vllm-sr/d3-edge`, `d3-lite`, `d3-nano`, `d3.1-nano` | no limit |
| `hf:nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` (17 GB weights) | 131,072 |
| `hf:nandakishorm/vega-U` (uses `vegaml` and `hf:Qwen/Qwen3.5-0.8B`) | 73,728 |

- Supported commands: `classify`, `eval` (without timed passes), `defer`, and `conformal`.
- First start uses `uv` to install PyTorch; subsequent runs are offline.
- `lemmata` verifies hashes of the downloaded commit's code and config at every start.
- Inputs exceeding the context limit error on that item rather than silently truncating.

## Serving Models Over HTTP (`lemmata serve`)

`lemmata serve` exposes a local or fine-tuned model (including `--adapter`, `--probe`, `--ensemble`, or `--config`) over HTTP with zero async runtime:

- `POST /v1/systemone`: System One classification endpoint (`{"state": ..., "questions": ...}`, where `state` is either a plain string or a JSON object; if `--schema` is passed, `questions` is optional). Returns `{"model": "...", "latency_ms": ..., "answers": {<qid>: {"type": "...", "choice": "...", "probabilities": {...}}}, "usage": {...}}`.
- `GET /healthz`: liveness and loaded-model status check.
- `GET /`: offline interactive try-it web UI showing per-label probability bars, latency, and a copyable `curl` command.

```bash
# Serve a fine-tuned adapter on loopback (default 127.0.0.1:8080)
lemmata serve -c multilingual --adapter runs/ft_v1/artifacts --schema schema/questions.json --port 8080

# Non-loopback binds require an API key in the environment (default LEMMATA_SERVE_API_KEY)
export LEMMATA_SERVE_API_KEY="$(openssl rand -hex 32)"
lemmata serve -c multilingual --adapter runs/ft_v1/artifacts --schema schema/questions.json --host 0.0.0.0 --port 8080
```

Security defaults:
- Binds `127.0.0.1` by default; non-loopback binds refuse to start without a Bearer key in `--api-key-env` (never pass secrets as CLI flags).
- Validates `Host` and `Origin` headers (add reverse-proxy hostnames with `--allow-host`), enforces `--max-body-bytes` (413), `--timeout-secs` (408), and `--max-concurrency` (503), sends strict CSP/nosniff/DENY headers, and never logs request texts.

### Calling Remote System One Servers

Any scoring command accepts `-c 'URL|model'` or `-c 'URL|model|revision'` against a server speaking `POST /v1/systemone` (including `lemmata serve`, vLLM, or laya-serve):

```bash
# Local server
lemmata eval --file data/customer_support.jsonl --schema schema/questions.json -c 'http://127.0.0.1:8080|english'

# Remote HTTPS server with API key and pinned revision
export LEMMATA_REMOTE_API_KEY=my-token
lemmata classify --file data/customer_support.jsonl --schema schema/questions.json -c 'https://models.example.com|my-model|2026-12-01'
```

- Sends one request per item (no redirects; Bearer key goes only to that host). Control parallelism with `--remote-concurrency` (default 4) and timeout with `--remote-timeout` (default 120 s).
- Unencrypted `http://` to non-loopback hosts is refused without `--remote-allow-http`. Server specs inside climb plans, ledgers, or ensemble files require `--remote-allow-in-files`.
- `--cache` caches remote answers only when a third `revision` segment is given. Commands requiring local weights (`probe`, `ood`, `dataset doctor`, `finetune`, `models`, `--adapter`) refuse remote specs.

## Installation, Verification, and Completions

### Standalone Installer (macOS & Linux)

Verifies SHA-256 checksums; installs static musl on Linux by default, or CUDA 12 automatically on x86_64 Linux hosts with NVIDIA driver >= 560 and `libcudart.so.12`:

```bash
curl -fsSL https://raw.githubusercontent.com/arvarik/lemmata/main/install.sh | sh

# Linux glibc build (~12% faster CPU inference on x86_64, requires glibc >= 2.18)
curl -fsSL https://raw.githubusercontent.com/arvarik/lemmata/main/install.sh | LEMMATA_TARGET="$(uname -m)-unknown-linux-gnu" sh

# Require or disable the CUDA 12 build
curl -fsSL https://raw.githubusercontent.com/arvarik/lemmata/main/install.sh | LEMMATA_CUDA=1 sh
```

### Other Install Methods

```bash
# Prebuilt binary via cargo-binstall (point at GitHub for latest releases)
cargo binstall --git https://github.com/arvarik/lemmata lemmata

# Docker image on GHCR
docker run --rm ghcr.io/arvarik/lemmata:latest classify --text "Refund my duplicate charge" --labels "billing,tech,sales"

# Verify release provenance attestation
gh attestation verify lemmata-x86_64-unknown-linux-musl.tar.gz --repo arvarik/lemmata

# Build from source (add CUDA_COMPUTE_CAP=75 RUSTFLAGS="--cfg lemmata_cuda" on CUDA 12 Linux)
cargo install --git https://github.com/arvarik/lemmata.git
```

### Shell Completions

```bash
lemmata completions bash > ~/.local/share/bash-completion/completions/lemmata
lemmata completions zsh > "${fpath[1]}/_lemmata"
lemmata completions fish > ~/.config/fish/completions/lemmata.fish
lemmata completions powershell | Out-String | Invoke-Expression
```
