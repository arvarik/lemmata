# lemmata ⚡

[![CI](https://github.com/arvarik/lemmata/actions/workflows/ci.yml/badge.svg)](https://github.com/arvarik/lemmata/actions/workflows/ci.yml)
[![Security Audit](https://github.com/arvarik/lemmata/actions/workflows/audit.yml/badge.svg)](https://github.com/arvarik/lemmata/actions/workflows/audit.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.94%2B-orange.svg)](https://www.rust-lang.org)

> **A high-performance Rust CLI and engine for Laya System 1 decision and classification models.**

`lemmata` provides enterprise-grade data ingestion, classification, experimentation, evaluation, and benchmarking for the **Laya** decision model family developed by Convai Innovations.

---

## 🧠 About Laya Models

**Laya** is an open-weight family of non-autoregressive "System 1" decision models designed for instant, structured classification in a single forward pass (~33 ms). Rather than generating free-form text with traditional LLMs (which suffer from hallucinations, high latency, and parsing complexity), Laya takes an input state (raw text, email, ticket, or JSON) and returns mathematically calibrated answers across three typed primitives:

1. **`choice`**: Selects a label from discrete candidates with calibrated probability distributions.
2. **`score`**: Predicts an ordinal rubric value (e.g. 0 to 4).
3. **`noul`**: Outputs calibrated confidence for boolean assertions (true/false).

Fine-tuning adds three more types: `rank` orders candidates, `span` finds parts of a text or turns of an agent run, and `extract` fills a record. See [Rankings, spans, and records](#rankings-spans-and-records-rank-span-extract).

### Laya Model Family Checkpoints

| Checkpoint | Backbone Encoder | Parameters | Context Window | Head Budget | Best For |
|---|---|---|---|---|---|
| **`convaiinnovations/laya`** | ModernBERT-large | 421M | 512 tokens | 192 tokens | English classification, guardrails, email triage (~39.5ms) |
| **`convaiinnovations/laya-multilingual`** | mmBERT-base | 322M | 1024 tokens | 256 tokens | 100+ languages, 2.2x faster forward pass (~32.8ms) |
| **`convaiinnovations/laya-typed-decisions`** | ModernBERT-large | 421M | 1024 tokens | 256 tokens | Specialized enterprise workflows (0.766 acc after fine-tuning) |

Latency and accuracy figures above are Convai's own measurements on a Tesla T4, not lemmata benchmarks. Convai also reports that the base checkpoints are close to chance on zero-shot typed decisions, and that the shipped checkpoints are over-confident until you recalibrate them on your own data.

### Inference backends

lemmata runs every checkpoint's real weights natively with [candle](https://github.com/huggingface/candle). On macOS it runs models on the Metal GPU, and does CPU matrix math through Apple's Accelerate framework. Linux runs on the CPU, or on an NVIDIA GPU with the CUDA 12 build. `tests/native_probe_test.rs` fits a probe and classifies through it. `tests/native_robustness_test.rs` checks every installed model's answers on hostile inputs (empty, mask tokens, control characters, mixed scripts, very long text). `tests/native_consistency_test.rs` checks that answers do not change across repeated calls, batch and single calls, a question asked alone or with others, chunk strategies on short text, and (for NLI) option order. Parity tests compare each port with its Python reference: `tests/native_parity_test.rs` (Laya against the upstream code, NLI models against `transformers`), `tests/bert_parity_test.rs` (the BERT family against `transformers`), `tests/eurobert_parity_test.rs`, and `tests/neobert_parity_test.rs` (against the models' own `trust_remote_code` files).

| `--backend` (or `LEMMATA_BACKEND`) | Behavior |
|---|---|
| `auto` | Each checkpoint runs natively when lemmata supports it and its weights are installed. Every other checkpoint uses the mock, with one warning on stderr per checkpoint |
| `native` (default) | Native inference only. Fails for a checkpoint without weights or native support, and names the command that downloads it |
| `mock` | Keyword-rule simulator for tests and demos. It runs no model |

Every mock result has a `mock:` model id, so simulated decisions cannot pass for model output.

| `--device` (or `LEMMATA_DEVICE`) | Behavior |
|---|---|
| `auto` (default) | The Metal GPU (macOS), else an NVIDIA GPU (CUDA build), else the CPU. The CUDA build says so when it takes the CPU |
| `cpu` | The CPU |
| `metal` | The Metal GPU. Fails when none is present |
| `cuda` | An NVIDIA GPU (`LEMMATA_CUDA_ORDINAL` picks one, default 0). Fails without the CUDA 12 build or a GPU |

`lemmata bench` prints the device in use. On a GPU, batch commands classify items in order, because calls from many threads only queue on one GPU. On the CPU they run in parallel. `--gpu-batch N` (or `LEMMATA_GPU_BATCH`) scores N items in one batched forward call on a GPU instead; each item's `latency_ms` is then its share of its batch. Batched scores match single-item scores (the largest probability difference on 96 items was 1e-4 on Metal), but on Apple Metal batches of 16 ran 18–22% slower than single items, so the default is 1. Measure before raising it. Latency for one item with 3 questions, and the peak memory of the process (`lemmata --device cpu bench -m <ckpt> --iterations 5 --warmup 2`, and the same with `--device metal`, on `data/customer_support.jsonl`, Apple M5 Pro, peak memory from `/usr/bin/time -l`):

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

The robustness, consistency, and probe tests pass on both devices (`LEMMATA_DEVICE=metal cargo test --release --test native_robustness_test --test native_consistency_test --test native_probe_test`).

| How lemmata scores options | Checkpoints |
|---|---|
| Laya decision head | `english`, `multilingual`, `typed-decisions` |
| NLI zero-shot cross-encoder | `modernbert-zeroshot`, `modernbert-nli`, `deberta-v3`, `minilm-nli` |
| Masked-LM label words | `eurobert`, `neobert` |

**Laya checkpoints with many options:** the decision head fits all option texts into 192 (English) or 256 tokens. Upstream shrinks every option evenly when they overflow, which cuts Banking77's 77 labels to 2 tokens each. lemmata instead scores groups of options that fit, then scores the leading options together in a final round. Eliminated options rank below every finalist.

**NLI checkpoints** score each option as the hypothesis "This text is about {label}." (with the option's description in parentheses when it has one), paired with the text and cut to 512 tokens. All of a question's hypotheses run as one padded batch. Choice and score options use the entailment logit, which the zero-shot pipeline softmaxes across labels. A `noul` question uses its statement as the hypothesis. `minilm-nli` is the smallest one: 82M parameters, English only.

**Masked-LM checkpoints** are pretrained encoders without a classification head, so lemmata uses cloze scoring (Schick & Schütze 2021). The prompt is `{text}\nQuestion: {instructions}\nAnswer:` with one mask per label token. An option's score is the log-probability of its label tokens (their sum), minus the same score for the content-free input "N/A" (contextual calibration, Zhao et al. 2021). Without that subtraction, common words such as "other" win regardless of the text. The prompt does not list the options, because the model then copies whichever option has the right number of tokens. `noul` uses the words "no" and "yes", and `score` uses each level's description. Input is capped at 2048 tokens, because the full attention matrix at 8k tokens needs gigabytes.

Zero-shot accuracy, measured with `lemmata eval` on public Hugging Face datasets: 1,000 seeded random items from the AG News and Banking77 test splits, the full SST-2 validation split (872), and 900 tweets from `cardiffnlp/tweet_sentiment_multilingual` (300 each in German, Spanish, and Arabic, 3 classes). Brackets give the 95% Wilson interval:

| Checkpoint | AG News, 1,000 | SST-2, 872 | Banking77, 1,000 | Multilingual sentiment, 900 |
|---|---|---|---|---|
| `english` | 92.3% (90–94) | 88.9% (87–91) | 58.3% (55–61) | 47.6% (44–51) |
| `multilingual` | 92.6% (91–94) | 82.2% (80–85) | 54.0% (51–57) | 49.9% (47–53) |
| `typed-decisions` | 92.5% (91–94) | 88.9% (87–91) | 57.1% (54–60) | 48.9% (46–52) |
| `route` | 89.3% (87–91) | 95.1% (93–96) | 71.0% (68–74) | 57.8% (55–61) |
| `modernbert-zeroshot` | 87.4% (85–89) | 94.7% (93–96) | 70.5% (68–73) | 47.6% (44–51) |
| `modernbert-nli` | 89.8% (88–92) | 96.0% (94–97) | 71.0% (68–74) | 48.4% (45–52) |
| `deberta-v3` | 89.3% (87–91) | 95.2% (94–96) | 67.8% (65–71) | 61.2% (58–64) |
| `eurobert` | 65.8% (63–69) | 78.7% (76–81) | 34.3% (31–37) | 46.4% (43–50) |
| `neobert` | 62.1% (59–65) | 78.9% (76–81) | 42.8% (40–46) | 37.9% (35–41) |

The repo's own sets are small, so treat these as smoke checks. The Golden column (24 texts, 3 questions each) comes from `lemmata compare --file data/system1_golden_benchmark.jsonl --schema schema/system1_benchmark_questions.json`. The Support column (6 texts) comes from the same command with `data/customer_support.jsonl` and `schema/questions.json`. `lemmata guide --samples .` writes these files.

| Checkpoint | Golden (72 questions) | Support (18 questions) |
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

What the table shows:
- Laya leads on topic classification, which Convai lists as an in-task family for Laya. On the golden set, `typed-decisions` and `deberta-v3` tie at 83.3%.
- The NLI models lead on sentiment and on many labels. Laya reaches 54-58% at 77 labels with lemmata's tournament (36-38% with upstream's even shrink, against Convai's own 0.425).
- Multilingual tweet sentiment is hard for every model (chance is 33%). `deberta-v3` does best at 61%. For scale, XLM-T, a model trained on tweets and fully supervised on this benchmark, reports macro-F1 of 66.9 (Arabic), 67.9 (Spanish), and 77.3 (German) ([Barbieri et al. 2022](https://arxiv.org/abs/2104.12250)). Its own test splits are the source of these 900 items. A `deberta-v3` probe fitted on all 5,517 training tweets reaches 64.3% (61–67). More training data helps some models (`eurobert` 54.0% to 60.9% from 600 to 5,517 tweets) and not others (`multilingual` 59.0% to 59.1%).
- EuroBERT and NeoBERT are pretrained encoders without a classifier, so label-word scoring is their ceiling.

Choice options keep the order the schema lists them in, as Laya was trained. For more than 20 options, `route` picks an NLI model (`modernbert-nli`, then `deberta-v3`, then `modernbert-zeroshot`, whichever is installed). Calibrate on your own labelled data with `lemmata calibrate`.

`route` uses the meta-router's pick when that checkpoint is installed. Otherwise it falls back to the script route across the installed Laya checkpoints. It does not follow the meta-router's long-context rules natively: the `modernbert-zeroshot` fine-tune was trained at 512 tokens, and EuroBERT is capped at 2048 tokens and has no classifier. For more than 20 options it picks an NLI model (see the accuracy tables).

`--chunk-strategy` works on real tokenizer tokens with native inference. `head-tail` keeps the first quarter of the token budget and the last three quarters (about 128 + 382 tokens of 510, as in Sun et al. 2019). `sliding-window` uses windows that overlap by a third and pools their logits. `input_tokens` reports the tokens the model read, and `latency_ms` excludes the one-time model load, which lemmata prints to stderr.

---

## 🚀 Installation & Quickstart

### 1. Standalone Installer (macOS & Linux)
Installs the pre-built binary for your platform and verifies its SHA-256 checksum. On Linux it installs the static musl build, which runs on any distribution (Ubuntu, Amazon Linux 2023, Debian, Alpine) on x86_64 and ARM64:
```bash
curl -fsSL https://raw.githubusercontent.com/arvarik/lemmata/main/install.sh | sh
```
Pin a release with `VERSION=v0.2.0`, pick the install directory with `BIN_DIR=~/bin`, or a build with `LEMMATA_TARGET=x86_64-unknown-linux-gnu` (set them on the `sh` side of the pipe).
The glibc build needs glibc 2.18 or newer, and on x86_64 it runs CPU inference about 12% faster than the musl build:
```bash
curl -fsSL https://raw.githubusercontent.com/arvarik/lemmata/main/install.sh | LEMMATA_TARGET="$(uname -m)-unknown-linux-gnu" sh
```
On x86_64 Linux with an NVIDIA driver 560 or newer and the CUDA 12 runtime libraries (`libcudart.so.12`), the installer picks the CUDA 12 build, which runs models on the GPU. Its kernels are compiled for the GPU when first loaded, so it runs on T4, A10G, L4, L40S, A100, H100, and newer. The AWS Deep Learning AMIs have both. On other hosts, install the CUDA 12 runtime libraries (such as the `cuda-libraries-12-6` package from NVIDIA's repository) next to the driver. When the host is missing either, or the CUDA build cannot load its libraries, the installer says why and installs the musl build. `LEMMATA_CUDA=1` requires the CUDA build, and `LEMMATA_CUDA=0` skips it:
```bash
curl -fsSL https://raw.githubusercontent.com/arvarik/lemmata/main/install.sh | LEMMATA_CUDA=1 sh
```

### 2. Via `cargo binstall` (Fast Prebuilt Binary)
crates.io holds only an older `0.1.0` release, so point `cargo binstall` at this GitHub repository for the latest binaries:
```bash
cargo binstall --git https://github.com/arvarik/lemmata lemmata
```

### 3. Via GitHub Container Registry (GHCR Package)
```bash
docker run --rm ghcr.io/arvarik/lemmata:latest classify --text "Refund my duplicate charge" --labels "billing,tech,sales"
```

### 4. Verify Release Provenance Attestation
```bash
gh attestation verify lemmata-<target>.tar.gz --repo arvarik/lemmata
```

### 5. From Source via Cargo
```bash
cargo install --git https://github.com/arvarik/lemmata.git
```

### 6. Build from Local Repository
```bash
git clone https://github.com/arvarik/lemmata.git
cd lemmata
cargo build --release
cp target/release/lemmata /usr/local/bin/
```
For the CUDA build, on Linux with the CUDA 12 toolkit (`nvcc`), set the compute capability of the oldest GPU it should run on:
```bash
CUDA_COMPUTE_CAP=75 RUSTFLAGS="--cfg lemmata_cuda" cargo build --release
```

### 🐚 Shell Auto-Completions
Enable tab-completions for all subcommands and arguments:

```bash
# Bash
lemmata completions bash > ~/.local/share/bash-completion/completions/lemmata

# Zsh
eval "$(lemmata completions zsh)"
# or persist:
lemmata completions zsh > "${fpath[1]}/_lemmata"

# Fish
lemmata completions fish > ~/.config/fish/completions/lemmata.fish

# PowerShell
lemmata completions powershell | Out-String | Invoke-Expression
```

---

## 🛠️ CLI Commands & Usage

| To | Use |
|---|---|
| Find, download, and publish models | `lemmata models` |
| Classify text, and see why | `lemmata classify`, `lemmata taxonomy`, `lemmata explain` |
| Measure a model on labelled data | `lemmata eval`, `lemmata compare`, `lemmata bench` |
| Fit a model to your data | `lemmata calibrate`, `lemmata probe`, `lemmata ensemble`, `lemmata finetune`, `lemmata climb` |
| Decide which answers to trust | `lemmata conformal`, `lemmata defer`, `lemmata ood` |
| Prepare data, labels, and schemas | `lemmata dataset`, `lemmata teacher`, `lemmata schema` |

`lemmata guide` prints step-by-step recipes, and `lemmata guide --samples .` writes the sample files that they read. `--help` after a command lists its flags. The commands of 0.1 with a new name (`download`, `info`, `inspect`, `test`, `report`, `experiment`, and `teacher refresh`) work until v0.3, and each one names its replacement on stderr.

### Models (`lemmata models`)
`lemmata models` lists the recommended models, and which ones are installed. `download` uses a built-in client, so it needs no Python and no `hf` CLI. It continues an interrupted download, checks the SHA-256 of the weights, and records the commit in `lemmata_source.json`. For gated models it reads your token from `HF_TOKEN` or from the file that `hf auth login` writes:

```bash
lemmata models
lemmata models search toxicity
# What the Hub says about a model, and whether lemmata runs it
lemmata models info hf:answerdotai/ModernBERT-base

# A built-in checkpoint. --dry-run lists the files and their sizes, and downloads nothing
lemmata models download english --dry-run
lemmata models download multilingual
# Any ModernBERT, DeBERTa-v2/v3, BERT, RoBERTa, XLM-R, ELECTRA, DistilBERT, EuroBERT, NeoBERT, or Laya-compatible encoder on the Hub
lemmata models download hf:answerdotai/ModernBERT-base
# --subfolder takes a model from a folder of its repo. --raw fetches one that lemmata cannot run

# The family, head, size, and length limit of a local model, and the commands it works with
lemmata models inspect multilingual

# Publish a fine-tuned model. Without --yes, this only shows what it would send
lemmata models push runs/ft_v1/artifacts --repo my-org/my-model
```

lemmata looks for a checkpoint in these places and uses the first one that has it:

1. `--models-dir <DIR>`, a global flag, else `$LEMMATA_MODELS_DIR`. When one of them is set, lemmata looks in no other place, and new downloads go there.
2. `./models/`. An `hf:` model that needs the Python code of its authors is never taken from here, because the folder can come with the project of someone else. Name it by its path instead.
3. `~/.cache/lemmata/models/` (`$XDG_CACHE_HOME/lemmata/models/`). New downloads go here.

`-c <path>` uses the model in that directory. lemmata never writes into `~/.cache/huggingface/hub`.

#### BERT, RoBERTa, XLM-R, ELECTRA, and DistilBERT

An NLI model of these families classifies without training, and `minilm-nli` is the smallest built-in one. Any other model of them first needs a fine-tune, which trains one linear head per question. `lemmata models info hf:<org>/<repo>` says which case it is, and `lemmata models inspect` lists the commands that take a downloaded one.

These models read at most 512 tokens at a time, so `--chunk-strategy` decides what happens to a longer text. lemmata reads the weights from `model.safetensors` and the tokenizer from `tokenizer.json`. It never opens a `.bin` file, which is a Python pickle and can run code. When a repo lacks one of the two files, the error names the command that gets it.

#### Models that need the Python code of their authors

Some decision models run only with their authors' own Python code. lemmata runs that code in a Python process on this machine, and only after you allow it: with `--trust-remote-code`, or with a line in `~/.config/lemmata/trusted_models.toml` that allows exactly the files that you read. The refusal prints that line. **The code can do everything that you can do, so read it first** (see [SECURITY.md](SECURITY.md)).

```bash
lemmata models download hf:vllm-sr/d3-edge
lemmata classify -c hf:vllm-sr/d3-edge --trust-remote-code --file data/customer_support.jsonl --schema schema/questions.json
```

| Model | Longest input in tokens |
|---|---|
| `hf:vllm-sr/Decision-1.0-Kai-0.6B`, `hf:vllm-sr/Decision-1.0-Eos-0.8B` | 1,024 and 16,384 |
| `hf:vllm-sr/Decision-2.0-Kai-0.6B`, `hf:vllm-sr/Decision-2.0-Eos-0.8B` | 8,192 and 16,384 |
| `hf:vllm-sr/d3-edge`, `d3-lite`, `d3-nano`, `d3.1-nano` | no limit |
| `hf:nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` (17 GB of weights) | 131,072 |
| `hf:nandakishorm/vega-U` (its code is the package `vegaml`) | 73,728 |

- `classify`, `eval` without timed passes, `defer`, and `conformal` take these models. Every other command says that it does not.
- The first start needs `uv` and the network, and installs PyTorch (about 7 GB with CUDA). Later starts are offline. `--device auto` takes the first NVIDIA GPU, else the CPU.
- lemmata runs only the commit that `lemmata models download` recorded. At each start it checks the hashes of its code and configs, and of weights that are newer than that record.
- An input that is too long is an error for that item, and never a cut text.
- vega-U reads its input with a second model, so download `hf:Qwen/Qwen3.5-0.8B` too. In its answers, `abstained` says whether the model itself did not decide, and `unbound` whether the input is unlike its calibration data.

#### Models on a server

`-c 'https://host|model'` asks a model that a server runs. The server must speak System One (`POST /v1/systemone`). lemmata follows the public documentation of vLLM, the vLLM Semantic Router, Ollama, and laya-serve. It was tested only against mock servers, and not yet against a real one:

```bash
# A server on this machine
lemmata eval --file data/customer_support.jsonl --schema schema/questions.json -c 'http://127.0.0.1:8000|my-model'
# A server on another machine, with an API key and a revision that you vouch for
export LEMMATA_REMOTE_API_KEY=...
lemmata classify --file data/customer_support.jsonl --schema schema/questions.json -c 'https://models.example.com|my-model|2026-12-01'
```

- **What is sent.** One request per item, with its text and the questions of the schema, never the labels. `explain` sends one request per word of the text, and `taxonomy` one per question on its way down. The first request is a fixed question without your text. The key goes only to that server, and lemmata follows no redirect.
- **What it costs.** A request that fails in a way that can pass is sent again, at most 4 times in all, and a server can bill each one. `bench` asks each item 10 times by default (`--iterations`), after 3 warm-up passes. lemmata does not know the server's prices: the costs in the ledger and in `defer` are the time at `--gpu-hourly-usd`, and `climb --budget-usd` counts trainings only.
- **Which model answered.** No server proves which weights it runs. Receipts and reports name the model `remote:<server>:<model>:<revision>` and say `remote_unverified`. `--cache` saves answers for a later run only when you state a revision (the third part of `-c`).
- **What is refused.** All that needs the weights: `probe`, `ood`, `dataset doctor`, `finetune`, `models`, and `--adapter`. Also a choice with several labels, `--chunk-strategy`, `--hypothesis-template`, `http://` to another machine (`--remote-allow-http` allows it), and a server that a climb plan, a ledger, or an ensemble file names (`--remote-allow-in-files` allows it). A reply that is incomplete, or whose `choice` or `noul` contradicts its probabilities, is an error, never a result. lemmata computes a score from the probabilities, so it can differ from the server's `score`.
- `--remote-concurrency` (4) is the number of requests at the same time, and `--remote-timeout` (120) is the seconds for one request.

### Classify (`lemmata classify`)
Reads a file, a folder (`data/` without `--file`), standard input, or one text. A schema holds the questions, and `--labels` asks one choice question without a schema:

```bash
lemmata classify "Hi, we were billed twice for invoice #4411" --labels "billing,technical,sales,other"
lemmata classify --file data/customer_support.jsonl --schema schema/questions.json --format csv --output results.csv
lemmata classify --data-dir data --extensions jsonl,csv --schema schema/questions.json

# Standard input has one item per line: a JSON record, or plain text
echo '{"text": "Production database crashed with OOM"}' | \
  lemmata classify --stdin --labels "billing,technical,sales,other" --format jsonl

# Only the items to send to a person (the signal is the normalized entropy, not Laya's act head)
lemmata classify --file data/customer_support.jsonl --schema schema/questions.json --escalate-only --escalate-threshold 0.60

# Every label whose own probability is high enough, instead of the best one
lemmata classify --text "Server crash, and please refund the invoice" --schema schema/questions.json \
  --multi-label --multi-label-threshold 0.40
```

`--cache` on `classify` or `taxonomy run` saves each decision on disk (`~/.cache/lemmata`, or `$LEMMATA_CACHE_DIR`), and later runs reuse it. A decision is reused only for the exact same input text, the same questions, and the same model fingerprint. The fingerprint covers the lemmata version, the backend and device, the model settings (saved calibration included), the probe, the weights file, and any `--trajectory-format` or `--preprocessor`, so a change to any of them starts a fresh cache. Text is not normalized, because the models are case-sensitive.

```bash
lemmata classify --file data/customer_support.jsonl --schema schema/questions.json --cache --cache-stats
lemmata cache stats
lemmata cache clear
```

### Explain an Answer (`lemmata explain`)
Removes each word in turn, and shows which ones moved the model toward the chosen option and away from another one:

```bash
lemmata explain \
  --text "We were billed twice on invoice #4411. Please refund immediately." \
  --schema schema/questions.json \
  --target billing \
  --contrast technical
```

### Evaluate a Model (`lemmata eval`)
Measures a model on labelled data: accuracy, macro-F1, NLL, calibration (ECE and Brier score), the risk-coverage curve, and the numbers of each label. It prints a table, or with `--format` Markdown, CSV, JSON, or one line for a log:

```bash
lemmata eval --file data/customer_support.jsonl --schema schema/questions.json
# A web page with charts. --output also writes .md, .csv, and .json
lemmata eval --file data/customer_support.jsonl --schema schema/questions.json --output report.html
# Per slice of the data, and with the latency of 3 timed passes
lemmata eval --file data/customer_support.jsonl --schema schema/questions.json --slice-by length --iterations 3
```

A gate makes the command fail in CI: `--min-accuracy`, `--min-macro-f1`, `--max-nll`, `--max-ece`, or a saved baseline. `--predictions-out` writes every answer with its label and probabilities:

```bash
lemmata eval --file data/customer_support.jsonl --schema schema/questions.json --min-accuracy 0.60 --save-baseline runs/baseline.json
lemmata eval --file data/customer_support.jsonl --schema schema/questions.json --baseline runs/baseline.json --max-regression 0.02
```

### Compare Models (`lemmata compare`)
Ranks several models on the same items. A model is a checkpoint, `hf:<org>/<repo>`, a folder, or `base+adapter`:

```bash
lemmata compare -c english,english+runs/ft_v1/artifacts --file splits/test.jsonl --schema schema/questions.json
```

`--paired` decides whether a candidate should replace the base. It scores both on the same locked `test` split, after it checks that no model was trained on a test row. The verdict is `PROMOTE`, `PROMOTE_WITH_CALIBRATION`, `INCONCLUSIVE`, or `REGRESSED`:

```bash
# --split-dir gives the test and cal files, and the manifest for the leakage check
lemmata compare --paired \
  --base english \
  --candidate runs/ft_v1/artifacts \
  --split-dir splits \
  --schema schema/questions.json \
  --fail-on-regression \
  --output runs/ft_v1/compare.md
```

The report has the accuracy change with a paired bootstrap interval, a McNemar test, and the changes in macro-F1, NLL, calibration, conformal sets, deferral, and latency. With a `cal` split, it compares the models as they are, and after each one is calibrated.

The verdict is `PROMOTE` only when the answers get significantly better: accuracy, macro-F1, multi-label F1, or score error, tested over whole items (or leakage groups, when the split has them), with a Holm correction over these metrics and NLL. It needs at least 20 labelled units (`--min-eval-units`). With several `--candidate`, the correction covers all of them, so name every candidate that you try in one command. `REGRESSED` can come from fewer units, because the test holds for any number. It is a sensitive alarm, not a proof: in a simulation, two equally good models got it in about 15% of the runs with 30 labelled units, and in 9% with 100. So use `--fail-on-regression` with a large test split. When only NLL improves, the verdict is `INCONCLUSIVE`, unless you pass `--allow-calibration-only-promote`.

### Measure Speed (`lemmata bench`)
Times one item at a time for the latency of a request, or with `--mode batched` all items for the throughput. It also shows the peak memory:

```bash
lemmata bench --file data/customer_support.jsonl --schema schema/questions.json --iterations 50 --warmup 5
lemmata --gpu-batch 16 bench --mode batched --file data/customer_support.jsonl --schema schema/questions.json --json
```

### Calibrate (`lemmata calibrate`)
Fits one temperature per question type and option count (`choice:2`, `choice:3-5`, `choice:6-10`, `choice:11+`, `score:3-5`, `noul:2`) on labelled data that you will not test on. `--loss` picks NLL, ECE, or the Brier score. Fitted temperatures stay in [0.5, 5.0]. A bucket with fewer than 30 labelled answers (`--min-bucket-samples`) keeps its temperature:

```bash
# The sample has 24 answers per question type
lemmata calibrate \
  --file data/system1_golden_benchmark.jsonl \
  --schema schema/system1_benchmark_questions.json \
  --min-bucket-samples 20 \
  --export-config config/laya_calibrated.json
lemmata classify --file data/customer_support.jsonl --schema schema/questions.json --config config/laya_calibrated.json

# Also correct the model's preference for some labels
lemmata calibrate \
  -c eurobert \
  --file data/train_sample.jsonl \
  --schema schema/questions.json \
  --fit-label-bias \
  --export-config config/eurobert_bias.json
```

`--persist-to-model` saves the calibration for the model, and every later command then uses it without `--config`.

`calibrate`, `defer fit`, `conformal fit`, `ensemble --fit-weights`, and `ood fit` stop at items that a fine-tuned model was trained on, because it is surer of them than of new ones. Its whole `val` or `cal` split passes.

`--fit-label-bias` fits one bias per choice label that maximizes the likelihood of the labelled answers (vector scaling with a bias term, Guo et al. 2017), and exports it as `cost_weights`. Zero-shot models favor some label words regardless of the text, and the bias removes that prior. Temperatures do not change which option wins, but the bias does.

Zero-shot accuracy, then accuracy with `--fit-label-bias` fitted on 500 separate training items (600 for multilingual sentiment) and tested on the same sets as the accuracy table above:

| Checkpoint | AG News | SST-2 | Banking77 | Multilingual sentiment |
|---|---|---|---|---|
| `english` | 92.3% → 92.4% | 88.9% → 91.3% | 58.3% → 60.1% | 47.6% → 51.6% |
| `multilingual` | 92.6% → 92.6% | 82.2% → 84.3% | 54.0% → 55.2% | 49.9% → 55.0% |
| `typed-decisions` | 92.5% → 93.0% | 88.9% → 92.1% | 57.1% → 60.2% | 48.9% → 49.3% |
| `modernbert-zeroshot` | 87.4% → 88.0% | 94.7% → 95.0% | 70.5% → 73.6% | 47.6% → 49.9% |
| `modernbert-nli` | 89.8% → 89.9% | 96.0% → 96.2% | 71.0% → 74.3% | 48.4% → 55.1% |
| `deberta-v3` | 89.3% → 90.1% | 95.2% → 95.3% | 67.8% → 72.5% | 61.2% → 61.3% |
| `eurobert` | 65.8% → 71.3% | 78.7% → 78.7% | 34.3% → 39.8% | 46.4% → 41.9% |
| `neobert` | 62.1% → 76.5% | 78.9% → 85.3% | 42.8% → 47.7% | 37.9% → 40.9% |

The bias helps most where a model prefers some label words (NeoBERT on AG News: +14 points) and with many labels (Banking77: +1 to +6). It hurt EuroBERT on multilingual sentiment (-4.5). It is refused for `route`, which picks a different model per input. On multilingual sentiment a single bias lowered route from 57.8% to 54.0%.

### Probes (`lemmata probe`)
With labelled data, a probe learns a question directly, on the frozen encoder. It fits a softmax regression on the checkpoint's mean-pooled final hidden states (standardized per dimension), and picks the L2 strength on a held-out fifth of the training data. `--probe` then replaces zero-shot scoring for that question. Probes need real weights. They lift the base encoders the most (NeoBERT on Banking77: 42.8% zero-shot, 71.8% with a probe fitted on 500 items):

Accuracy (%) as zero-shot / `--fit-label-bias` / probe, each fitted on the same 500 training items (600 for multilingual sentiment) and tested on the sets of the accuracy table above. Bold marks the best of the three:

| Checkpoint | AG News | SST-2 | Banking77 | Multilingual sentiment |
|---|---|---|---|---|
| `english` | 92.3 / **92.4** / 91.5 | 88.9 / **91.3** / 91.3 | 58.3 / 60.1 / **67.5** | 47.6 / **51.6** / 46.4 |
| `multilingual` | **92.6** / 92.6 / 92.4 | 82.2 / 84.3 / **85.2** | 54.0 / 55.2 / **60.9** | 49.9 / 55.0 / **59.0** |
| `typed-decisions` | 92.5 / **93.0** / 92.4 | 88.9 / **92.1** / 91.9 | 57.1 / **60.2** / 60.0 | 48.9 / **49.3** / 46.2 |
| `modernbert-zeroshot` | 87.4 / 88.0 / **88.2** | 94.7 / **95.0** / 94.8 | 70.5 / 73.6 / **79.7** | 47.6 / 49.9 / **50.7** |
| `modernbert-nli` | 89.8 / **89.9** / 86.9 | 96.0 / 96.2 / **96.4** | 71.0 / 74.3 / **78.4** | 48.4 / 55.1 / **59.8** |
| `deberta-v3` | 89.3 / **90.1** / 89.8 | 95.2 / **95.3** / 95.0 | 67.8 / **72.5** / 70.8 | 61.2 / 61.3 / **61.7** |
| `eurobert` | 65.8 / 71.3 / **86.3** | 78.7 / 78.7 / **81.0** | 34.3 / 39.8 / **61.4** | 46.4 / 41.9 / **54.0** |
| `neobert` | 62.1 / 76.5 / **88.5** | 78.9 / 85.3 / **87.5** | 42.8 / 47.7 / **71.8** | 37.9 / 40.9 / **44.8** |

`lemmata probe fit` fits three probes and keeps the one with the best held-out accuracy. A **plain** probe replaces zero-shot scoring, which suits the base encoders (EuroBERT, NeoBERT), whose embeddings are general. A **residual** probe adds a learned correction to the checkpoint's zero-shot logits, which suits the fine-tuned checkpoints (Laya, NLI), whose embeddings serve their own scoring heads. With a large L2 the residual probe reduces to zero-shot plus a per-label bias. A **stacked** probe reads the zero-shot logits as extra features next to the embedding, so it learns its own weight for each logit. The table above was measured before the stacked probe existed. Across these 32 cells the probe was best in 19, label bias in 12, and zero-shot in 1. `probe fit` reports the probe's and the zero-shot accuracy on the same held-out fifth, and warns when the probe loses.

```bash
# Fit on labelled training data (not on the data you test on)
lemmata probe fit -c eurobert --data data/train.jsonl --schema schema/topics.json --output probes/eurobert-topics.json

# Use the probe
lemmata eval -c eurobert --file data/test.jsonl --schema schema/topics.json --probe probes/eurobert-topics.json
lemmata classify -c eurobert --text "Stocks fell after the earnings report" --schema schema/topics.json --probe probes/eurobert-topics.json
```

`probe fit` fits a probe for every question a probe can learn and saves them as one bundle; `--question` (repeatable) picks some. A noul question gets a binary logistic probe, chosen by held-out log-loss (the Brier score is reported too). A score question gets an ordinal softmax probe trained with the loss of the fine-tuning script (a Gaussian soft target, KL plus ranked probability score), chosen by held-out accuracy, then loss. Multi-label choice questions cannot be probed. `--probe` in `classify`, `eval`, `bench`, `defer fit`, and `defer run` takes a bundle or an older single-probe file, and applies each probe, with its own temperature, to its question.

Teacher-labelled rows (`metadata.label_source` starting with `teacher:`) weigh `--teacher-weight` (default 0.7) times their `metadata.teacher_confidence` for the question, and gold rows weigh 1. The weights enter the loss and the held-out choice of L2. `--embedding-cache FILE` keeps the embeddings between fits, keyed by the model's weight fingerprint, the chunk strategy, the maximum length, and each item's text, so a refit embeds only new items. Another model's cache is ignored with a warning.

`probe refresh` refits the bundle on `train.jsonl` plus the `--teacher-data` rows, fits each probe's temperature on `cal.jsonl` when it holds 30 or more labels for the question (and, with `--target-accuracy`, a deferral policy as `defer fit` does), and compares it on `val.jsonl` with the bundle already in `--out`, or with the model alone. It promotes the candidate (`probe_bundle.json`, and `defer_policy.json`) only if val accuracy drops by at most `--max-val-acc-drop` and val NLL rises by at most `--max-val-nll-rise` (both 0 by default). Otherwise the promoted files stay as they were. `refresh_report.json` records the comparison either way. Cal and val must hold human labels only, and a teacher row in either is refused.

```bash
lemmata probe fit -c english --data data/train.jsonl --schema schema/questions.json --embedding-cache runs/embeddings.safetensors --output runs/probes.json
lemmata classify -c english --probe runs/probes.json --file data/customer_support.jsonl --schema schema/questions.json
lemmata probe refresh --split-dir splits/ --schema schema/questions.json --teacher-data teacher/round1.jsonl --embedding-cache runs/embeddings.safetensors --target-accuracy 0.9 --out runs/tier1
```

### Ensembles (`lemmata ensemble`)
Runs several models on the same inputs and averages their probabilities with weights (a linear pool). A member is anything `-c` takes: a checkpoint, `hf:<org>/<repo>`, a local directory, or `base+adapter`. Each model's saved calibration applies first, and lemmata warns about a member without one. The disagreement score is the mutual information between the members (in nats), so a high score flags an item where the models disagree. Without `--checkpoints`, the ensemble uses the installed ones of `english`, `deberta-v3`, and `modernbert-zeroshot`: one per model family, because similar members disagree less.

```bash
# Pool the default members and flag the items where they disagree
lemmata ensemble --file data/customer_support.jsonl --schema schema/questions.json

# Fit the member weights on labelled data (lowest log loss of the true label), and save the ensemble
lemmata ensemble -c english,deberta-v3 -s schema/questions.json \
  --fit-weights data/system1_golden_benchmark.jsonl --export-ensemble runs/ens.json
lemmata classify --ensemble runs/ens.json --file data/customer_support.jsonl --schema schema/questions.json
```

`--ensemble FILE` scores with a saved ensemble wherever one model scores: `classify`, `eval`, `bench`, `defer fit`, and `defer run`. `compare --paired --candidate FILE` compares it against a base, checking each member for training on a test row. Scoring an ensemble on the file its weights were fit on is refused like scoring a model on its training rows (`--allow-leakage` to override). Each member's id includes a fingerprint of its weights and adapter, so lemmata refuses a file whose member has changed since it was written.

### Prediction Sets (`lemmata conformal`)
Gives each item the set of labels that holds the right one with probability $1 - \alpha$ on new data from the same source. A set with one label can run without review (`AUTO-EXECUTE`). A set with several needs a person (`ESCALATE TO REVIEW`), and an empty one fits no label (`REJECT / OOD`).

`conformal fit` finds how large the sets must be, on labelled items that the model was not trained on, and writes a profile. The promise holds only for the model of the fit with the same calibration, probes, and settings, so every command refuses the profile for another one. `conformal eval` measures the coverage and the size of the sets on other labelled items. It refuses items of the fit (`--allow-leakage` to override). `fit` refuses the items that a fine-tuned model was trained on in the same way, and takes its cal split only as a whole, because a part of it cannot be told from the train split. A probe bundle does not record its training items, so do not fit on them. `classify --conformal` adds the set to each answer, and `teacher select --conformal` flags the items whose set does not hold exactly one label.

```bash
lemmata conformal fit --file data/system1_golden_benchmark.jsonl --schema schema/system1_benchmark_questions.json --alpha 0.05 --output runs/conformal.json
lemmata conformal eval --profile runs/conformal.json --file splits/test.jsonl
lemmata conformal predict --profile runs/conformal.json --file data/customer_support.jsonl
lemmata classify --conformal runs/conformal.json --file data/customer_support.jsonl --schema schema/system1_benchmark_questions.json
```

### Deferral to System 2 (`lemmata defer`)
Decides which items System 1 keeps and which it defers to System 2 (a larger model or a person). lemmata does not call System 2 itself: `defer run` marks each item as kept or deferred, and your pipeline sends the deferred items on. An item's risk is 1 minus its least certain top probability.

`defer fit` tests 20 fixed risk thresholds on labelled data. For each one, it computes a one-sided Clopper-Pearson lower bound on the accuracy of the kept items, with a Bonferroni correction across the thresholds. It chooses the loosest threshold whose bound reaches the target. With the default 95% confidence, the kept items reach the target accuracy on new data from the same source with at least that probability ([Learn then Test](https://arxiv.org/abs/2110.01052)). Small files cannot show a high target: 95% accuracy needs at least 117 kept items, all correct, and `fit` says so.

```bash
# 1. Fit the threshold on labelled data that you will not test on. The 24 sample items can only show a low target
lemmata defer fit \
  -c typed-decisions \
  --val-data data/system1_golden_benchmark.jsonl \
  --schema schema/system1_benchmark_questions.json \
  --target-accuracy 0.30 \
  --export-policy runs/policy.json

# 2. Mark each item as kept or deferred
lemmata defer run -c typed-decisions --file data/customer_support.jsonl --schema schema/questions.json --policy runs/policy.json
```

#### A model that abstains (`allow_abstain`)
`defer` judges the answers from outside. With `"allow_abstain": true` on a choice, the model itself can say that it cannot decide:

```json
{
  "department": {
    "type": "choice",
    "instructions": "Which department answers this ticket?",
    "criteria": {"billing": "invoices and refunds", "technical": "bugs and outages"},
    "allow_abstain": true
  }
}
```

The choice gets one more option, `abstain`, unless it has an option of that name with a text of your own. To train it, label the rows that no other option fits with `abstain`. An answer then has `abstain_prob`, and `abstained` says whether the model picked the option. A score or a yes/no question gets no such option, so the flag works there only with a model that has an abstain signal of its own: vega-U, or a server that sends `abstain`. Without either, an answer has no `abstained`, and no command shows an abstain rate, because such a model cannot say that it would rather not decide.

`eval` adds the abstain rate, the accuracy of the decided answers, and the overall selective risk, which is the share of all answers that are decided and wrong. The risk-coverage curve and its area are about the decided answers. `compare --paired` measures both models on the same answers, so its area counts an abstention as any other answer.

An item with an abstention goes to System 2 before the threshold, however sure the model is, and `classify --escalate-only` lists it. `defer fit` and `defer run` report four numbers that do not mix the two: the coverage (the share of the items that System 1 keeps), the abstain rate, the deferral rate (the share that the threshold defers), and the accuracy of the kept items. The first three add up to 100%.

### Items that Do Not Belong (`lemmata ood`)
`ood fit` fits an out-of-distribution profile on in-distribution items, from two signals: the free energy of one question's logits, and the Mahalanobis distance between the item's embedding from the frozen encoder and the nearest class centroid (the labels of that question name the classes, and an unlabelled item joins the class that the model picks). An item's score is the larger of the two z-scores. One threshold comes from 20 cross-fitting folds, so that new in-distribution items are flagged at the rate `--fpr` (default 0.05). That is an average: one profile from 100 items can flag 2% to 9%. It needs at least 19 items for 0.05, and 99 for 0.01. Rows with the same `leakage_group_id`, such as three wordings of one case, count as one item, here and in `conformal fit`, so the rate holds for new cases. A low rate of false alarms does not mean that all foreign text is found: text on a near topic can pass, so score some of your own foreign examples before you rely on it. The profile records the model, and `ood score` refuses another model's profile, because both signals depend on the model.

```bash
lemmata ood fit -f data/system1_golden_benchmark.jsonl -s schema/system1_benchmark_questions.json --question department -o runs/ood.json
lemmata ood score --profile runs/ood.json -f data/customer_support.jsonl
```

### Label Taxonomies (`lemmata taxonomy`)
Classifies against a label taxonomy: a coarse question first, then a finer question inside the chosen branch, down to 10 levels. At each level the router follows the top `--beam` options (default 2) and ranks each path by the product of its probabilities, so a near miss at the coarse level can still reach the right leaf. The item escalates when the score of the best path is below `--path-threshold` (default 0.5). The score is the geometric mean of the probabilities on the path, so that a deep path does not escalate for its length alone. `--raw-path-product` compares the product.

```bash
# Print the taxonomy as a tree with its token budgets, and check them
lemmata taxonomy show --schema schema/banking_hierarchy.json
lemmata taxonomy validate --schema schema/banking_hierarchy.json

# Classify, and measure the latency
lemmata taxonomy run --schema schema/banking_hierarchy.json --file data/banking_tickets.jsonl --beam 2 --path-threshold 0.50
lemmata taxonomy bench --schema schema/banking_hierarchy.json --file data/banking_tickets.jsonl
```

#### Train and measure a taxonomy
A label is a path, `"label": "cards/lost_or_stolen"`, or one label per level, `"ground_truth": {"coarse": "cards", "fine": "lost_or_stolen"}`. The levels below `fine` are `level_2`, `level_3`, and so on:

```bash
lemmata dataset split --file data/banking.jsonl --schema schema/banking_hierarchy.json --out-dir splits
lemmata finetune run --split-dir splits --schema schema/banking_hierarchy.json -c english --out runs/banking
lemmata taxonomy eval --schema schema/banking_hierarchy.json --file splits/test.jsonl -c english --adapter runs/banking/artifacts
```

`taxonomy eval` prints hierarchical precision, recall, and F1, the share of whole paths that are right, and the accuracy at each depth. Hierarchical F1 gives a part of the credit to a path that is right at the top and wrong below: it compares all labels on the predicted path with all labels on the gold path.

Every `--schema` takes a taxonomy file, except the one of `schema optimize`. Each node is then a question of its own: `coarse` is the first one, and every other one has the name of its path, such as `cards`. A row has a label only for the nodes on its path. A column called `cards` holds the labels of that node when one of its values is an option there. Otherwise it can be a number of cards, so the model reads it as input, and a warning names it. `dataset import` writes these labels, `dataset split` keeps the leaves in proportion (a leaf with too few rows follows its branch), `dataset verify` expects no label on the other nodes, and `dataset doctor` reports a label that is no path through the tree.

`finetune run` trains a taxonomy in the same way: a row trains the questions on its path, and no other one. The labels of a row share its weight, so a deep path does not count more than a shallow one. `--taxonomy-depth-weights 2,1` sets the weight of a label at each depth instead, here twice the weight for the first question, where a mistake costs the whole path. Axolotl and NeMo AutoModel have no such weights and count every label in full.

Each question of a taxonomy can have [`allow_abstain`](#a-model-that-abstains-allow_abstain). A path that ends in `abstain` is escalated at any score, and counts only the labels above it. `defer`, `teacher select`, and `classify --escalate-only` look only at the nodes on the path of an item. It does not reach the others, so an unsure answer there says nothing about it.

### Schemas (`lemmata schema`)
`infer` writes a schema from labelled data in any format that `dataset import` reads: the questions, and a description of each option from the words of its texts. `validate` checks that the options fit the head token budget of a checkpoint (192 tokens for `english`, 256 for `multilingual`). `optimize` drops the least useful clauses of long descriptions until the instructions and all options of a question fit into that budget. It counts with the tokenizer of the model, so the model must be downloaded:

```bash
lemmata schema infer --data data/feedback_dataset.csv --text-col text --output schema/inferred_schema.json
lemmata schema validate schema/questions.json --checkpoint english
lemmata schema optimize --schema schema/questions.json --checkpoint english --output schema/questions_optimized.json --diff

# Let a language model write the text of the questions
lemmata schema infer --data data/feedback_dataset.csv --text-col text --output schema/inferred_schema.json \
  --llm anthropic:claude-opus-5-6 --max-llm-usd 0.50
```

With `--llm`, the model writes one sentence per question and one phrase per option. The questions, their types, and their options stay those of the data. The model reads up to 5 texts of each option, the first 300 characters of each, so **these texts leave your machine**. `--max-llm-usd` is a hard ceiling. The providers (`bedrock`, `anthropic`, `openai`, and `gemini`), their keys, and the price flags are those of [`lemmata teacher`](#teacher-llm-labelling-lemmata-teacher).

### Signed Decision Receipts (`lemmata attest`)
Each receipt holds a SHA-256 digest of its payload and an HMAC-SHA256 signature of that digest. Each receipt also stores the digest of the previous one ($H_i = \text{SHA256}(\text{Payload}_i)$, with $H_{i-1}$ inside the payload), so a changed, removed, or reordered receipt breaks the chain. HMAC is a shared-key scheme: anyone who can verify can also sign.

Read the key from the `LEMMATA_ATTEST_KEY` environment variable. A key typed on the command line stays in your shell history:

```bash
export LEMMATA_ATTEST_KEY="$(openssl rand -hex 32)"

# Append one signed receipt per decision (a later run continues the same chain)
lemmata classify --file data/customer_support.jsonl --schema schema/questions.json --receipts logs/receipts.jsonl

# Verify digests, signatures, and chain links across the receipt log
lemmata attest verify --receipt-log logs/receipts.jsonl
```

### Dataset Lifecycle & Leakage-Safe Splitting (`lemmata dataset`)
Canonicalizes raw tabular or Hugging Face datasets into `DataItem` JSONL (`import`), finds and repairs flaws in them (`doctor`), partitions them into deterministic `train` / `val` / `cal` / `test` splits with template-masked and 128-permutation MinHash LSH near-duplicate clustering (`split`), and runs a 5-stage preflight check covering label bijection, empirical Bayes noise ceilings, calibration/conformal sample floors, and tokenizer truncation collisions (`verify`):

```bash
# 1. Import raw CSV/TSV/JSONL/Parquet or Hugging Face Hub datasets, keeping slice metadata out of encoder state
lemmata dataset import \
  --file data/feedback_dataset.csv \
  --schema schema/questions.json \
  --text-col text \
  --meta-cols region,channel \
  --drop-empty \
  --output data/canonical.jsonl

# 2. Repair broken text, label typos, and scores that count from 1. The input file is never changed
lemmata dataset doctor \
  --file data/canonical.jsonl \
  --schema schema/questions.json \
  --fix --out data/clean.jsonl

# 3. Create deterministic 70/10/10/10 splits + cryptographic dataset_manifest.json
lemmata dataset split \
  --file data/clean.jsonl \
  --schema schema/questions.json \
  --out-dir splits \
  --seed 42

# 4. Verify label bijection, MinHash cross-split isolation, and head/context token budgets
lemmata dataset verify --split-dir splits --schema schema/questions.json -c english
```

Every command reads a file in the same way, so its rows have the same text, ids, and labels everywhere:

- **Files:** `.jsonl`, `.ndjson`, `.json` (an array, an object, or a list under `rows`, `data`, `items`, or `records`), `.csv`, `.tsv`, `.parquet`, and plain text, or a directory of data files. All but Parquet can also be `.gz` or `.zst`. Text in Windows-1252 is read with a warning, and UTF-16 is an error that says how to convert the file.
- **Labels:** `ground_truth`, `target`, `label`, and for a question in the schema also `gt_<question>`, `label_<question>`, `target_<question>`, or the bare name `<question>`. The model never sees them. Any other column is input, such as `target_audience` when no question is called `audience`. With `dataset import --label-map`, a column with a bare name stays an input, and a warning names it.
- **A label that nobody can read**, such as 0.2 for a yes/no question, is left out of the metrics. Its row stays, and a warning counts these labels.
- **Ids:** `id` or `item_id`. When an id repeats, the later rows get `#1`, `#2`, and so on after it.

`dataset import` cleans the texts with `--strip-html`, `--strip-invisible`, `--normalize-nfkc`, and `--clean-email`. Clean the texts that the model reads later in the same way. `dataset split --time-col created_at` gives `train` the earliest rows and `test` the latest, which shows how a model does on texts from after its training. Groups and near duplicates stay whole, in the split of their latest row.

`dataset import --strict` and `dataset split --strict` stop at a row or label that cannot be read, and write nothing. `dataset split` also names the splits that got no rows, and stops there with `--strict`.

#### Repairing a data set (`lemmata dataset doctor`)

`dataset doctor` reads every file that `dataset import` reads, and reports what is wrong with its rows and labels. With `--fix --out <FILE>` it writes a repaired copy, and `doctor_report.json` beside it records each change: the row, the rule, the value before and after, and the SHA-256 of both files.

- **It repairs what has one safe answer:** bytes that are not UTF-8, broken accents (`cafÃ©`), invisible characters, Unicode that is not NFC, `NaN` in JSON, rows without text, repeated ids, and labels that differ from one option only in case, spaces, punctuation, or up to two letters. It moves scores that count from 1 only when the labels prove it: the top level occurs, and 0 does not.
- **A person decides the rest.** Rows with the same text and different labels go to `conflicts.jsonl`, unless `--resolve-conflicts majority|drop|newest` decides. `--interactive` asks in the terminal. A label that no option is close to, a score outside the rubric, and near duplicates with different labels stay in the output, and the report names them.
- **A column that gives the label away** is reported. `--drop-leaky-cols` moves it to `metadata`, which the model does not read.
- **Agent trajectories get a health check.** When a row holds an agent run (a list of turns, or one under `messages`, `turns`, `steps`, or `trajectory`), the doctor reports empty and cut turns, tool results without a call, and calls without a result. It also shows the share of the tokens that is tool output, the share of the turns with an error, and the turns per row (p50, p95, maximum). `--fix` does not repair these flaws.
- **A test split is never changed.** The doctor knows it by its name (`test.jsonl`), or by the path, the SHA-256, or the texts in a `dataset_manifest.json`. It does not recognize a renamed copy with a line added or removed. `--allow-test-read-only` checks it without a change.

The command ends with exit code 0 when it finishes, also with findings. `dataset verify` is the gate for CI.

```bash
# Find labels that are probably wrong
lemmata dataset doctor -f data/canonical.jsonl -s schema/questions.json \
  -c multilingual --find-label-errors --fix --out data/clean.jsonl

# How does another data set differ from this one?
lemmata dataset doctor -f splits/train.jsonl -s schema/questions.json \
  -c multilingual --compare-to data/last_week.jsonl
```

`--find-label-errors` writes `suspected_mislabels.jsonl`, the most suspect label first. No probe judges a row whose near duplicate it was fitted on, and `--group-col customer_id` keeps the rows of one customer together too. The labels stay as they are, until you decide with `--interactive` or drop the worst with `--drop-label-errors <SCORE>` (a train split only). Read the list first: it is as good as the model knows the question, and the table shows how many labels the probe agrees with. On 400 generated English tickets with 15% wrong labels, in two row orders, it found 58% to 83% of them, and 75% to 95% of its suspects were wrong. On a harder generated file, where the probe agreed with 72% of the labels, it found 60%, and 38% of its suspects were wrong. It fits many probes, so use a GPU, and plan minutes, not seconds.

`--compare-to` reports label shift (total variation and chi-square), length shift (KS and PSI), embedding shift (centroid distance and MMD, each with a permutation p-value), unknown words, and new or missing columns. Each line says what its number means and from which value it matters.

### External-GPU Fine-Tuning & Native PEFT Adapters (`lemmata finetune`)
Generates a self-bootstrapping PEP 723 `uv run` bundle (`train.py` + `bundle_manifest.json` + `train`/`val`/`cal` splits, strictly excluding `test.jsonl`) for external CUDA GPUs (`L4`, `A10G`, `L40S`, `A100`, `H100`), supporting all three native architectures (Laya joint decision head, ModernBERT/DeBERTa-v3/BERT-family NLI cross-encoders, and EuroBERT/NeoBERT MLM verbalizers) with **rsLoRA**, **DoRA**, or full fine-tuning, NEFTune, AWS Spot `SIGTERM`/IMDSv2 checkpoint resume, and post-training temperature calibration.

Pulled PEFT adapters (`adapter_config.json` + `adapter_model.safetensors`, typically 5–20 MB) fold directly into `candle` weights in `F32` at load time via `--adapter <DIR>` across `classify`, `eval`, `calibrate`, `conformal`, `defer`, `explain`, and `bench` with zero runtime latency overhead, or merge permanently via `lemmata finetune merge`:

```bash
# 1. Prepare a lightweight GPU bundle locally (test.jsonl is never copied into bundle/)
lemmata finetune prepare \
  --split-dir splits \
  --schema schema/questions.json \
  -c english \
  --method dora \
  --rank 16 \
  --alpha 32 \
  --out runs/ft_v1

# 2. Sync bundle to an SSH GPU box or S3 URI (run `uv run train.py` on the GPU host), then pull artifacts back
lemmata finetune push --run runs/ft_v1 --remote ubuntu@gpu-host:~/ft/ft_v1 --dry-run
lemmata finetune pull --run runs/ft_v1 --remote ubuntu@gpu-host:~/ft/ft_v1 --dry-run

# 3. Run 5-layer tamper, base-header, schema, and <1 ms binary-filter zero-leakage verification
lemmata finetune verify --artifact runs/ft_v1/artifacts --split-dir splits --schema schema/questions.json

# 4. Run zero-overhead native PEFT inference directly, or merge into a standalone local checkpoint
lemmata classify -c english --adapter runs/ft_v1/artifacts "Charged twice on invoice #4411" --schema schema/questions.json
lemmata finetune merge --adapter runs/ft_v1/artifacts --output models/laya-ft-v1
```

An adapter runs only on the base weights it was trained on: another base is refused, and `--allow-base-mismatch` turns that into a warning. When `-c` is not given, the adapter's own manifest names the base.

#### On the GPU host itself (`lemmata gpu`, `lemmata finetune run`)

`gpu doctor` reports the GPUs, the driver, whether this lemmata build can use CUDA, `uv`, the Hugging Face CLI and token, free disk space, a fast scratch disk (such as `/opt/dlami/nvme`), and the EC2 instance type and Spot status. It suggests a precision, CUDA wheels, and a batch size for training. `gpu setup` installs `uv` when missing, writes `.env.lemmata` with the Hugging Face, `uv`, and lemmata caches on the scratch disk, and downloads the PyTorch wheels once (`--no-warm-uv` skips that).

`finetune run` takes the `finetune prepare` options and trains in one step: it prepares the bundle, picks the CUDA wheels from the GPU it finds (`--cuda` overrides), reuses the base weights that are installed, streams `uv run train.py`, and runs the five-layer verification on the artifact. `train.py` saves a checkpoint after a validation and at least every 10 minutes (`--save-every-mins N`, `--save-every-eval false`), so a crash or a killed process loses minutes and not the run. Ctrl-C, a `SIGTERM`, or a dropped SSH session makes it save one too; run long jobs in `tmux` anyway, so their output stays visible. After a Spot interruption it exits 75 and prints the command to resume (the same command with `--resume`). `--resume` continues only the run that saved the checkpoint, and refuses another model, data set, schema, or training setting. A run that is already complete is not trained again. With `--s3-backup s3://bucket/prefix` the checkpoints are copied there, and on a new instance the resume command restores them first.

```bash
lemmata gpu doctor
lemmata gpu setup
. ./.env.lemmata
lemmata finetune run --split-dir splits --schema schema/questions.json -c english --out runs/ft_v1 --auto-eval
```

More flags of `finetune prepare` and `finetune run`:
- `--device cuda|mps|cpu` picks the device to train on (default: `auto`, which takes CUDA, then the GPU of an Apple Silicon Mac, then the CPU). `--cpu` is the same as `--device cpu`, and `LEMMATA_DEVICE` does not change it. When a batch does not fit into the memory of the GPU, `train.py` halves it and accumulates the gradients.
- `--lr-head` sets the learning rate of the decision heads (default: 1e-4, and 1e-3 for the new heads of `--direct-head`, scaled as `--lr` scales the encoder's rate). New heads need a few hundred steps, so give `--epochs 12` when you have only a few hundred rows.
- `--metrics-out FILE` writes the final metrics as JSON, `--tensorboard DIR` logs for TensorBoard, and `--wandb PROJECT[/RUN]` sends metrics and settings to Weights & Biases (with `WANDB_API_KEY`). They are off by default, and work on this machine only.
- `train.py` writes its progress as JSON lines to `<out>/artifacts/events.jsonl`.
- `finetune run` shows that progress on stderr: bars on a terminal, and JSON lines anywhere else (`--progress auto`, `jsonl`, or `none`). At the end, `training_report.html` and `training_report.md` beside `artifacts/` show the loss and validation curves, the metrics before and after training, and the settings.

#### On a rented GPU in your AWS account (`finetune run --provider aws`, `lemmata provider aws`)

With `--provider aws`, `finetune run` trains on an EC2 instance in your own account. It prepares the bundle here, starts the smallest GPU that fits the model (Spot, or On-Demand when Spot has no capacity), shows the live metrics, downloads the artifacts, verifies them here, and terminates the instance. It needs the AWS CLI v2 and credentials for EC2 and S3.

```bash
# Once: a private bucket, a security group without inbound ports, and a narrow role for the workers.
# The settings go to ~/.config/lemmata/providers.toml
lemmata provider aws init --dry-run
lemmata provider aws init --bucket my-lemmata-runs
lemmata provider aws status

lemmata finetune run --provider aws --split-dir splits --schema schema/questions.json -c multilingual \
  --out runs/ft_aws --max-hours 1 --budget-usd 5

# What runs, what it cost so far, and when it stops. The log also works after the job ended
lemmata provider aws ls
lemmata provider aws logs <job-id> --follow
lemmata provider aws kill <job-id>
# Terminate what is past its time limit, or old with a silent worker
lemmata provider aws gc --older-than 6h
```

- **The cost has a limit.** The first command on the instance is a timer that powers it off after `--max-hours` (default 4). It starts when the image has booted, 60 to 90 seconds after the launch. A powered-off instance is terminated, also when the training hangs or your laptop is gone. An instance that is still on 10 minutes after that is terminated by the `finetune run` that waits for it, or by `provider aws gc`. `--budget-usd` counts every launch of the run, and refuses one whose worst case (the boot and `--max-hours` at the On-Demand price) does not fit. The prices are built in for us-east-1, us-east-2, and us-west-2. For another region or type, give yours: `--aws-hourly-usd g6.xlarge=0.95`.
- **Nothing is trained twice.** After a Spot interruption, a new instance goes on from the last checkpoint, within the same time limit. The curves in the training report then start at that checkpoint. Ctrl-C terminates the instance. The same command goes on from the newest checkpoint of the run, and when lemmata itself was stopped, it finds the running job again. A second command with the same `--out` is refused while the first one runs. When lemmata was stopped before AWS answered a launch, the next command names that job, and does not start another one before you `kill` it.
- **Without an IAM role.** Some accounts do not let you create one. `init` then prints the policies and the commands for an administrator. `init --no-role` needs none: a worker gets no AWS credentials, only signed links to the files of its own job, which end 10 minutes after the time limit. Your AWS session must live that long, `attach` does not work, and a checkpoint can have at most 5 GB. `--use-existing-role`, `--use-existing-sg`, and `--use-existing-bucket` take what you have.
- **A gated or private base** needs `--send-hf-token`, which sends `HF_TOKEN` to the worker.

A first run in a new account, and what each command prints:

1. `lemmata provider aws init --dry-run` changes nothing. It prints your account, the region, and one `would` line for each thing that is missing.
2. `lemmata provider aws init --bucket my-lemmata-runs` prints one `done:` line for each thing that it made: the role `lemmata-gpu-worker` with its policy and instance profile, a security group with the same name, the bucket with its rules, and the settings file. It ends with `Worker access: the role lemmata-gpu-worker`. With `--no-role` it makes no role, and ends with `Worker access: no AWS role: a worker gets signed links to the files of its own job`.
3. `lemmata provider aws status` prints the `GPU quota`. One g6.xlarge needs 4 vCPUs, and many accounts start with 0. Ask for more in the Service Quotas console: L-3819A6DF for Spot, L-DB2E81BA for On-Demand.
4. The `finetune run` above with `--max-hours 0.5` prints `==> <run> trains on AWS in <region>` with the most that this launch can cost ($0.43 on a g6.xlarge), then the live metrics, `==> <run>: <minutes> on AWS, <cost> for all launches of this run`, and the table of the five checks. The exit code is 0.
5. `lemmata provider aws ls` prints one row for each instance: its jobs, its cost so far, and the time left. After the run it prints `No instances of lemmata in <region>.`

`init` has no opposite command, because the bucket holds your runs. These commands of the AWS CLI delete all that it made. Give them the region and the profile that you gave to `init`:

```bash
aws s3 rm --recursive s3://my-lemmata-runs
aws s3api delete-bucket --bucket my-lemmata-runs
# After `init` with --aws-subnet, use --group-id with the id in providers.toml
aws ec2 delete-security-group --group-name lemmata-gpu-worker
# These four are for the role. After --no-role there is nothing to delete here
aws iam remove-role-from-instance-profile --instance-profile-name lemmata-gpu-worker --role-name lemmata-gpu-worker
aws iam delete-instance-profile --instance-profile-name lemmata-gpu-worker
aws iam delete-role-policy --role-name lemmata-gpu-worker --policy-name lemmata-my-lemmata-runs
aws iam delete-role --role-name lemmata-gpu-worker
rm ~/.config/lemmata/providers.toml
```

#### Any encoder, and long inputs

`-c hf:<org>/<repo>` works wherever `-c` does once `lemmata models download hf:<org>/<repo>` has fetched it. A base encoder without a task head (such as `answerdotai/ModernBERT-base` or `FacebookAI/roberta-base`) gets one linear head per question on its pooled output (`--direct-head` asks for that on any non-Laya model). lemmata refuses to classify with a bare base encoder and prints the command that fine-tunes it. `train.py` never runs Python code from an `hf:` repository, and trains on the commit that `lemmata models download` fetched. It also keeps transformers from fetching precompiled kernels from the Hub (`USE_HUB_KERNELS=YES` allows them), and refuses an `hf:` base whose `config.json` asks for one, for `flash_attention_*`, or for a quantization method.

`--max-len` (up to 8192 and the model's own limit) sets the tokens per window. For a longer text, `--chunk-strategy` picks what the model reads:
- `truncate-prefix` reads the start.
- `head-tail` reads the start and the end.
- `sliding-window` reads up to `--max-windows` windows and pools their logits.

`train.py` cuts texts the way inference does. A fine-tuned model is then served with its trained length and strategy (`--chunk-strategy auto`, the default), and multi-label when it was trained so. `--grad-checkpointing auto` turns gradient checkpointing on for long inputs. `--class-weights auto` weights the options by inverse frequency (or `none`, or JSON), and `--focal-gamma` adds focal loss.

With more than one window, each JSON answer carries `evidence`: per window, its pooling weight, how far it pushes toward the answer, the trajectory turns it covers, and a short excerpt.

```bash
lemmata models download hf:answerdotai/ModernBERT-base
lemmata finetune run -c hf:answerdotai/ModernBERT-base --split-dir splits --schema schema/outcome.json \
  --trajectory-format turns --max-len 4096 --chunk-strategy head-tail --class-weights auto --out runs/long
lemmata classify -c runs/long/artifacts --trajectory-format turns --file runs.jsonl --schema schema/outcome.json --format json
lemmata ensemble -c deberta-v3,runs/long/artifacts --file runs.jsonl --schema schema/outcome.json --trajectory-format turns
```

#### Rankings, spans, and records (`rank`, `span`, `extract`)

These three question types need a model that you fine-tune with `--direct-head`. They can stand in one schema with `choice`, `score`, and `noul` questions:

```json
{
  "best_tool": {"type": "rank", "instructions": "Rank the tools by how well they fit the request",
                "candidates_field": "candidates", "top_k": 5},
  "names": {"type": "span", "instructions": "Find the names", "unit": "token", "labels": ["person", "place"]},
  "root_cause": {"type": "span", "instructions": "Find the turn where the failure began", "unit": "turn", "labels": ["cause"]},
  "invoice": {"type": "extract", "fields": {
    "invoice_id": {"kind": "span", "pattern": "^INV-[0-9]+$"},
    "amount": {"kind": "span", "value_type": "number"},
    "currency": {"kind": "enum", "options": ["USD", "EUR", "GBP"]},
    "is_duplicate": {"kind": "bool"}}}
}
```

| Type | Label in `ground_truth` | Metrics |
|---|---|---|
| `rank` orders the candidates in `metadata.<candidates_field>`: a list of `{"id": "mail", "text": "Send mail"}` objects, or of strings | The right id (`"mail"`), a list with the best first (`["mail", "web"]`), or a grade per id (`{"mail": 2, "web": 1}`) | `ndcg@k` and `recall@k` with k = 1, 3, 5, and 10, `mrr`, `map` |
| `span` with the unit `token` finds parts of the text | `[{"start": 14, "end": 42, "label": "person"}]`, or `[]` for none | `exact_f1`, `exact_precision`, `exact_recall`, `char_overlap_f1` |
| `span` with the unit `turn` finds turns of an agent run (`--trajectory-format`) | `[{"turn_id": "T07", "label": "cause"}]`, or `[]` for none | `turn_f1`, `turn_precision`, `turn_recall` |
| `extract` fills a record | A value for each field: `{"invoice_id": "INV-7", "amount": 12.5}`. A field that is `null` or left out is not in the text | `exact_match.<field>`, `full_record_match`, `null_f1` |

```bash
lemmata finetune run -c modernbert-nli --direct-head --train train.jsonl --val val.jsonl \
  --schema schema.json --out runs/invoices
lemmata eval -c modernbert-nli --adapter runs/invoices/artifacts --file test.jsonl --schema schema.json
```

- `start` and `end` are UTF-8 byte offsets in the text of your file, for labels and for answers. The model reads this text as it is. A state with several fields counts as compact JSON. With `--trajectory-format` or `--preprocessor`, the offsets count in the text that these make.
- `dataset import`, `dataset split`, and `dataset doctor --fix` write cleaned text (line ends, invisible characters), and move the offsets with it. If a label does not fit the cleaned text, they stop and name the row.
- A `span` field of `extract` takes the first place where the value stands on its own, so not the 12 in 12.50. To name another place, give `{"start": 14, "end": 42}` as the value. In an answer, a text that fails `pattern` or `value_type` is `null`.
- Candidates with equal scores count in their worst order, and `left_out` counts the items in which every order is right.
- The JSON answers say what the model did not read, in `cut_candidates`, `unread_spans`, and `unread_turns`.
- `schema validate`, `dataset import`, `dataset split`, `finetune`, `models push`, `classify`, and `eval` read these types. Every other command, such as `compare`, `climb`, or `dataset doctor`, stops and names the question. For these commands, keep the other questions in a schema file of their own.

#### Decision models of 4B to 27B parameters

`train.py` trains bases below 3B parameters. For a larger one, the same commands use another trainer:
- **T-Decision-1** (`hf:t-tech/T-Decision-1-4B`, `-9B`, `-27B`): Axolotl, with LoRA, or with `--qlora` on 4-bit weights.
- **Nemotron 3.5 Decision** (`hf:nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`): NVIDIA NeMo AutoModel, with LoRA.
- **Any other base**: your own `--trainer-cmd`. It reads `$LEMMATA_BUNDLE_DIR` and `$LEMMATA_BASE_DIR`, and saves a PEFT adapter or a `model.safetensors` in `$LEMMATA_OUTPUT_DIR`. A base that needs the Python code in its repository is refused without `--trust-remote-code`.

```bash
lemmata models download hf:t-tech/T-Decision-1-4B
lemmata finetune run -c hf:t-tech/T-Decision-1-4B --qlora --split-dir splits --schema schema/questions.json --out runs/t4b
```

`lemmata models download` fetches only the config and the tokenizer of T-Decision-1, and the GPU host downloads the weights. It fetches all of Nemotron, because lemmata can [run it](#models-that-need-the-python-code-of-their-authors). The trainer comes at a pinned version, and the checkpoint that does best on the validation rows is the result. An interrupted run starts again from the beginning. lemmata picks an instance type from the size, the method, and the longest prompt, and writes it to `bundle/external.json`. `--provider aws` rents that one, On-Demand. A `--trainer-cmd` needs `--instance-type` there, and finds only the bundle and what it downloads itself. After `finetune prepare`, train on your own GPU host with `sh bundle/run_external.sh`. lemmata verifies the result. It cannot run a fine-tuned one yet.

#### Teacher rows and distillation

A row labelled by a teacher model has its hard label in `ground_truth` and these fields in `metadata`, which never reaches the model's input:
- `label_source`: `teacher:<provider>:<model>` (absent or `gold` means a human label).
- `teacher_confidence`: `{question: c}`, with `c` from 0 to 1.
- `teacher_probs` (optional): `{question: {option: p}}`, summing to 1, except for multi-label choices, which have one probability per option.

A teacher row's loss weighs `--teacher-weight` (default 0.7) times its confidence; a gold row weighs 1. On a row with `teacher_probs`, the loss is `alpha` × the task loss + (1 − `alpha`) × `T² · KL(teacher ‖ student)`, with `alpha` = `--distill-alpha` (default 0.5) and temperature `T` = `--distill-temp` (default 2.0). Multi-label choices use binary cross-entropy against the teacher's probabilities instead. `finetune prepare` checks these fields, and refuses teacher rows in `val`, `cal`, or `test`, which stay gold, so add teacher rows to the training file after `dataset split`. `training_manifest.json` records the settings and the gold, teacher, and soft-teacher row counts under `distillation`. `uv run train.py --self-test-distill` checks the loss, and `--self-test-resume` and `--self-test-stale-cleanup` check resuming and reused output directories on tiny random models.

```bash
cat splits/train.jsonl runs/teacher/r1_labeled.jsonl > runs/teacher/r1_train.jsonl
lemmata finetune run --train runs/teacher/r1_train.jsonl --val splits/val.jsonl --cal splits/cal.jsonl \
  --forbid-test splits/test.jsonl --schema schema/questions.json -c english --teacher-weight 0.7 --out runs/ft_r1
```

### Agent Trajectories & Preprocessors (`--trajectory-format`, `--preprocessor`)
`--trajectory-format turns|compact|errors-focused` renders agent-trace states as numbered turns such as `[T03 TOOL:bash ERR] ...`. An agent-trace state holds a `messages`, `turns`, `steps`, or `trajectory` array: OpenAI `tool_calls` and `role: "tool"` messages, Anthropic `tool_use` / `tool_result` blocks, or plain `{role, content, error}` steps.
- `turns` keeps the text as it is.
- `compact` collapses whitespace and writes tool calls as `name(args)`.
- `errors-focused` is like `compact`, but keeps error turns whole and cuts other tool output to a quarter of the budget.

`--max-tool-chars` (default 2000, `0` keeps all) caps each tool output by keeping its head and tail. Each turn becomes an evidence unit (id, label, error flag, and byte span). Other states pass through unchanged.

`--preprocessor "<cmd>"` runs after the serializer: `sh -c <cmd>` gets the items as DataItem JSONL on stdin and writes them back to stdout. It must keep the same ids in the same order and may change only `state` and `evidence_units`. Its SHA-256 covers the command, plus the script's bytes when the first word is a file, so write `./redact.py` and not `python3 redact.py`. That hash and the format are recorded in `dataset_manifest.json`, `bundle_manifest.json`, and the decision-cache fingerprint.

Both are global flags (`LEMMATA_TRAJECTORY_FORMAT`, `LEMMATA_MAX_TOOL_CHARS`, `LEMMATA_PREPROCESSOR`) and apply wherever lemmata loads items. Pass the same ones to `finetune prepare` and to every later command that reads raw items: the bundle holds the transformed text, and the leakage checks compare it with the test split's transformed text. A split written with `--preprocessor` already holds its output: pass the same flags as for the split, and its rows are read as they are. Other flags are refused. The teacher commands are the exception (`teacher select`, `label`, `round`, and `probe refresh`): they need the flags their split was written with, and a `--preprocessor` needs a split written with it. They read the split files, and the files they write themselves, as written, and rewrite only the raw pool, so a pool row and its copy in a split read the same. A preprocessor must be deterministic for that comparison to hold.

```bash
lemmata classify --file runs.jsonl --schema schema/outcome.json --trajectory-format errors-focused --max-tool-chars 1000

# Point the command at the script itself so its bytes are hashed
lemmata finetune prepare --split-dir splits --schema schema/outcome.json --trajectory-format turns --preprocessor ./redact.py
lemmata compare --paired --base english --candidate runs/ft_latest/artifacts --split-dir splits --schema schema/outcome.json \
  --trajectory-format turns --preprocessor ./redact.py
```

### Hill-Climbing and the Run Ledger (`lemmata climb`)
Each successful `finetune run`, `probe fit`, `probe refresh`, `ensemble --fit-weights`, `defer fit`, `teacher label`, each round of `teacher round`, and `climb` candidate appends one JSON line to `runs/ledger.jsonl` (`--ledger <path>` for another file, `--no-ledger` for none). A record holds the run id, kind, model spec, settings, the split it was scored on and that file's SHA-256, val metrics (accuracy, macro-F1, NLL, ECE, AURC, p50/p95 latency), who measured them (`eval_source` is `candle_val` for lemmata, and `train_py_val` for the validation of `train.py`, which `finetune run` records without `--auto-eval`), the cascade cost, and for a fine-tune the GPU, wall time, and training cost. Appends take a file lock, so parallel runs never interleave lines.

Costs use `--gpu-hourly-usd` (env `LEMMATA_GPU_HOURLY_USD`, default $0.805, an AWS g6.xlarge on demand):
- System 1 per 1k items: `avg_latency_secs * gpu_hourly / 3600 * 1000` (20 ms an item on the L4: $0.0045).
- System 2 per 1k items: `(1 - coverage) * 1000 * cost_per_call` (`defer fit --system2-cost`). It reads the deferred items, and those on which the model abstained.
- Per 1k correct: `(S1 + S2) / (coverage * kept_accuracy + (1 - coverage) * system2_accuracy)`.
- Training: `wall_secs / 3600 * gpu_hourly`.

An ensemble's latency, and so its System 1 cost, is its members' together. `climb init` writes the rate into the plan, and `climb run --gpu-hourly-usd` (or the env) prices that run's training and `--budget-usd` at its own rate. `--budget-usd` is one budget for all climbs with the same ledger, also after you edit the plan.

The test split never steers a climb. Before anything runs, `climb init`, `run`, and `diff` refuse a train, val, or cal file that is the test split (by its resolved path, or its SHA-256 in `dataset_manifest.json`), rows that also occur in test, and a plan that names `test.jsonl`. Candidates are scored on val and calibrated on cal. The ledger takes test-split results only from `climb finalize`, which scores one climb or fine-tune run on a test split once: a second look at those rows, at any run and in any file, needs `--force`, and the board lists finals oldest first, never ranked. The champion is compared with the best zero-shot run on val, or with the run that `--baseline` names.

The val split judges only models that did not train on it. `climb run` refuses a model whose training data has rows of val, and a fine-tune when train or cal shares rows with val. `--allow-leakage` scores it anyway, and its record says so.

A plan is a file people share, so climb runs one only as data. A fine-tune candidate sets training settings only (`checkpoint`, `max_len`, `chunk_strategy`, `max_windows`, `head_max_len`, `direct_head`, `multi_label`, `method`, `rank`, `alpha`, `no_rslora`, `lora_dropout`, `unfreeze_laya_head`, `epochs`, `lr`, `lr_head`, `batch_size`, `grad_accum`, `class_weights` as `auto`, `none`, or an inline object, `focal_gamma`, `label_smoothing`, `neftune_alpha`, `rdrop_alpha`, `grad_checkpointing`, `seed`, `eval_steps`, `patience`); a plan that sets anything else, such as a checkpoint command, an S3 backup, or a data path, is refused. Its ledger is a `.jsonl` path inside the working directory, and fine-tunes are written beside it.

```bash
# A starter plan from the installed encoders (add others with --candidate hf:org/encoder),
# sized to the p95 training text and the GPU
lemmata climb init --split-dir splits --schema schema/questions.json
# Baselines, fine-tunes, recipes on the best two, an ensemble of the best three (weights fit on
# cal, written to runs/climb/<run id>.json), and deferral policies on the champion.
# Stops cleanly before a fine-tune that would pass the budget (a failed fine-tune's GPU time
# counts, kept in the ledger as climb_failed); a step that fails is reported and the climb goes
# on; --resume skips what the ledger has and runs the failed steps again
lemmata climb run --plan climb.json --budget-usd 10 --max-hours 2
lemmata climb board --pareto --format md          # runs within the constraints that no other beats on accuracy, $/1k correct, and p95, then the training spend
lemmata climb diff <run_a> <run_b>                # paired flips, McNemar, and bootstrap CIs on val
lemmata climb finalize --test splits/test.jsonl   # the champion on test, once, recorded as climb_final
```

Fields that you can add to `climb.json`:

| Field | What it does |
|---|---|
| `"objective": "macro_f1"` | What ranks the runs on val: a metric of `eval` such as `accuracy` (the default), `macro_f1`, `nll`, or `pr_auc`, the weakest slice (`worst_slice_acc`, `worst_slice_f1`), `cost_per_1k_correct`, `p50_ms`, or `p95_ms`. `climb init --objective` writes it. |
| `"slice_by": "language"` | What the two `worst_slice` metrics cut val by, as `eval --slice-by` takes it. |
| `"constraints": ["p95_ms<=45", "ece<=0.04"]` | Bounds that the champion keeps. The board marks a run that breaks one, and it never becomes the champion. `climb init --constraint` writes them. |
| `"confirm_fraction": 0.3` | Holds out this share of val, in whole leakage groups. These rows rank and train nothing. They only judge the leaders at the end. `climb init` sets it when val has 200 groups or more. |
| `"seeds": [1, 2, 3]` in a stage | Trains each fine-tune once per seed, and ranks it by the mean. The champion is the best seed that keeps the constraints itself. |
| `"schemas": ["b.json"]` in a stage | Runs the stage's models again with the words of `b.json`, which asks the same questions with the same options. One candidate can have its own `"schema"`. |

The best of many runs looks good by luck alone. So `climb run` ends with a paired test of the champion against the best stock model, and multiplies its p-value by the number of models that were ranked on the same rows (Bonferroni's correction). A fine-tune also picks its best checkpoint on val, so its score there is a little better than on new data. With `confirm_fraction`, the test uses the held-out rows, which did neither, and the number is that of all models that they may ever have judged, also under another `confirm_fraction`. Where at least half of the gold labels of val are sets, or the plan uses `micro_f1`, the climb asks its stock models for sets too. Pass `--multi-label` when you serve one.

Each run keeps its answers in `runs/climb/preds`, so `diff` and the comparisons do not run the model again. Every run is scored on test with the `--max-len` that ranked it. New weights of an `eval` candidate, or of the checkpoint under its adapter, are another model: `--resume` scores them as a new trial. One `climb run` at a time works in a directory.

#### Fine-tunes at the same time on rented GPUs (`climb run --provider aws`)

After `lemmata provider aws init`, `climb run --provider aws` trains the fine-tunes of a stage on instances in your account, and scores every model here:

```bash
lemmata climb run --provider aws --max-parallel 4 --budget-usd 20 --max-hours 3
```

- `--pack multi-gpu` puts up to 4 fine-tunes on one machine with several GPUs, and `--pack per-job` gives each its own. The default, `auto`, shares a machine between 3 or more fine-tunes that are alike.
- `--budget-usd` counts a machine with the most that it can cost until it has stopped. A run is billed for all its launches, also for one that Spot took back.
- At `--max-hours` the machines stop, and `--resume` goes on from their checkpoints.
- `--prune-after-epoch 1` gives up a fine-tune that is more than `--prune-margin` (0.05) behind the best of its stage after that many epochs. It is off by default, because one validation on a small split says little, and a stage with `seeds` gives up none.
- When a climb was killed, a machine may still train. `climb run` without `--provider` then refuses to train the same run here, and names the job and the `lemmata provider aws kill` command.

### Teacher LLM Labelling (`lemmata teacher`)
`teacher select` queues the unlabeled items System 1 is least sure of. An item is flagged when the model [abstains](#a-model-that-abstains-allow_abstain) on it, its deferral risk `1 − min_q max_c p_c` passes the `--policy` threshold (0.45 without one), its prediction set holds more than one label or none (`--conformal`, a profile of `conformal fit`), the `--ensemble` models disagree (mutual information above 0.15 nats), or the `--ood` profile calls it out of distribution (a profile fitted with another model than `-c` is refused, as in `ood score`). Items with more flags come first, then higher risk, then pool order. A near-duplicate (MinHash Jaccard at or above `--near-dup-threshold`, 0.85) of a higher-ranked item is dropped, and `--max-queries` caps the queue. With `--only-flagged`, items without a flag never fill the queue up to that number. `--exclude <queue.jsonl>` (repeat it for several) leaves out the items of earlier queues, and `--probe <bundle.json>` scores with a probe bundle. Each queue line carries `system1_priors` and `escalation_reasons`.

`teacher label` speaks one JSONL protocol: queue lines `{"id", "state", "schema", "system1_priors", "escalation_reasons"}` go to the teacher's stdin, and answer lines `{"id", "ground_truth": {question: option}, "teacher_probs"?: {question: {option: p}}, "teacher_confidence"?: {question: c}, "rationale"?, "cost_usd", "input_tokens"?, "output_tokens"?, "latency_ms"?}` come back on its stdout. An answer line can also be `{"id", "error"}` (no valid answer this time) or `{"id", "terminal_error"}` (no try can answer the item), each with its cost. A line with a null id only reports a cost. With `"lost_reply": true`, it is the most that a request can cost whose reply never came.
- `--teacher-cmd "<cmd>"` runs any program with `sh -c`. Under `--max-teacher-usd` each of its answer lines needs a `cost_usd` (0 if it was free): the first line without one stops the run, since the budget could not hold.
- `--teacher <provider>:<model>` runs the embedded PEP 723 `teacher.py` with `uv run`: `bedrock:<model-id>` (the default AWS credential chain), `anthropic:<model>` (`ant auth login`, or `ANTHROPIC_API_KEY`), `openai:<model>` (`OPENAI_API_KEY`), `gemini:<model>` (`GEMINI_API_KEY`), `vllm:<base-url>|<model>` and `openai-compat:<base-url>|<model>` (the top-20 logprobs of the answer letter become `teacher_probs`; `TEACHER_API_KEY` if the server wants a key), or `mock:<first|last|keyword>[,p=P][,cost=USD]` (no network, plain `python3`). `--teacher-samples N` asks N times and turns the votes into `teacher_probs`. `--concurrency N` requests (default 8) are in flight at a time. A rate limit, an HTTP 5xx, or a lost connection halves that number, and every request waits for the longest `Retry-After`; each answer then adds one again. When the provider stays down, or refuses every item, the run stops, and the same command goes on later. An item that times out again and again, while the others are answered, gets an `error` line. Cost comes from token usage and a list-price table. A model is priced only by its exact id, once a provider or region prefix (`us.anthropic.`, `global.anthropic.`, `models/`) and a version or date suffix (`-20251001`, `-v1:0`, `@20251101`) are stripped, so `gpt-5-pro` is not priced as `gpt-5`; Claude Haiku 5.5 is billed at its higher rate for a prompt over 100K tokens. `--prices-file prices.json` adds models to the table or replaces their prices, with `{"<model>": [input, output]}` in US dollars per million tokens. `--price-in-per-mtok` and `--price-out-per-mtok` override both. The table holds each provider's own list prices; Bedrock and Vertex bill Claude at their own rates, so set the flags to match your bill there. Under `--max-teacher-usd` the price fails closed: teacher.py refuses to start for a model without a price in the table, the file, or both flags (0 for a server you run). Without a budget, such a model counts 0, with a warning.

Credentials come from the environment only, and are never printed or stored: teacher.py writes `***` for a key that a provider repeats in an error or in a reply. A `--teacher-cmd` is recorded as `teacher:cmd:<12 hex of its SHA-256>`, so a key on the command line never reaches the output. A vLLM or OpenAI-compatible base URL is recorded the same way (`teacher:vllm:<12 hex>|<model>`), and one with a user, password, query, or fragment is refused: put the key in `TEACHER_API_KEY`.

The gate checks every answer before it is written. Its id must be a queue item answered once. Every question needs one label among its options (a score level in range, `true` or `false` for noul); a list of labels is rejected (`list_label`), since probes and Tier 2's single-label fine-tuning cannot use a multi-label row. An item that the teacher can never answer (a refused request, or a text that is too long) is rejected as `terminal_error` and is not asked again. A rerun asks again for an item whose answer is an error (`terminal_error` or `teacher_error`) only with `--retry-errors`. The earlier cost still counts against the budget. `teacher_probs` must lie in [0, 1], sum to 1 ± 1e-3, and put the label on top. `teacher_confidence` (or, without it, the top probability) must lie in [0, 1] and reach `--min-teacher-confidence`. Accepted rows go to `--output` with the hard labels in `ground_truth` and `metadata.label_source`, `teacher_round` (`--round`), `teacher_probs`, and `teacher_confidence`. Rejected answers go to `<name>.rejected.jsonl` with their reasons, and `<name>.summary.json` counts them with the cost and tokens. `--max-teacher-usd` is a hard ceiling for `--teacher`: the most that a request can cost is set aside before it starts, so up to that much of the budget stays unspent, and a reply of an `openai:` or `gemini:` model is limited to 8192 tokens, thoughts included. A `--teacher-cmd` is killed once the cost it reports passes the budget, and the answers that arrived are kept; the items it has in flight can overshoot the budget. At Ctrl-C (or SIGTERM) teacher.py finishes the items in flight, whose answers are kept, and starts no other one; a second Ctrl-C kills it. Every answer is appended to `<name>.answers.jsonl` (`<name>.audit_answers.jsonl` for the audit) the moment it arrives, with the SHA-256 of the line it answered: a rerun with the same `--output` reuses an answer instead of asking again when its item's line is unchanged, and counts the cost of every answer in the journal against the budget, so a failed or interrupted run is never paid for twice. A provider can also bill a request whose reply was lost, so the most that it can cost counts as spent, in this run and in every rerun. An item whose text changed under the same id is asked again. A journal written under another teacher, sample count, prompt, or schema, or an audit journal for another val sample, is refused; move it away to ask again. A second run with the same `--output` stops while the first one works.

`--audit-val splits/val.jsonl` first sends a stratified sample of gold val rows (`--audit-val-sample`, 30), without their labels, and reports accuracy and Cohen's kappa per question. The sample takes an equal share of rows from each stratum (each combination of gold labels; with more strata than rows to draw, a seeded random choice of them), so the accuracy is measured on that sample, where a rare label weighs as much as a common one, and not on val's own label distribution. `--min-teacher-val-acc` stops before any labelling when the accuracy falls short. The audit is cached in `runs/teacher/audit/` (`--audit-cache-dir`) per teacher, prompt hash, and sample, so a rerun pays nothing for it.

Anti-leakage:
- `select` refuses a pool that is byte for byte a split file, and drops pool items whose state, exact or normalized, is already in val, cal, test, or train.
- `label --audit-val` never sends a queue item that repeats a val row, and never writes a val row.
- Val, cal, and test hold gold rows only: `select` and `label` refuse one that holds a teacher row (`metadata.label_source = "teacher:..."`).

```bash
lemmata teacher select --unlabeled pool.jsonl --split-dir splits --schema schema/questions.json -c english \
  --policy runs/ft_v1/defer_policy.json --ensemble english,typed-decisions --max-queries 250 --output runs/teacher/r1_queue.jsonl
lemmata teacher label --queue runs/teacher/r1_queue.jsonl --schema schema/questions.json \
  --teacher anthropic:claude-opus-5-6 --max-teacher-usd 5 --min-teacher-confidence 0.7 \
  --audit-val splits/val.jsonl --min-teacher-val-acc 0.8 --output runs/teacher/r1_labeled.jsonl

# Quote a vLLM spec: `|` is a shell pipe
lemmata teacher label --queue runs/teacher/r1_queue.jsonl --schema schema/questions.json \
  --teacher 'vllm:http://localhost:8000/v1|Qwen/Qwen3-32B' --output runs/teacher/r1_labeled.jsonl
```

`--ensemble` also takes an ensemble file from `ensemble --export-ensemble`, with its own members, weights, and disagreement threshold. `teacher label` records a `teacher_label` run in the ledger (items sent, accepted, rejected, cost, tokens, audit accuracy).

#### The flywheel (`lemmata teacher round`)
`teacher round` runs whole rounds. Round k writes `<--out>/round_k/`:
1. `queue.jsonl`: `teacher select` with the current system, its probes, and its deferral policy, over the pool minus the rows queued in earlier rounds (`--max-queries-per-round`). `--only-flagged`, `--conformal`, `--ensemble`, and `--ood` work as in `teacher select`; once Tier 2 has replaced the starting model, `--ood` is left out, because its profile fits that model alone. `--conformal` is left out as soon as a round has replaced the model or its probes.
2. `labeled.jsonl`: `teacher label`. `--audit-val-sample N` audits the teacher on N gold val rows before round 1 labels anything (`--min-teacher-val-acc`); later rounds read the cached audit (in `<--out>/audit/`, or `--audit-cache-dir`). `--max-teacher-usd` caps the teacher's cost over all rounds. The next round queues the rows again that the budget left without an answer, and with `--retry-errors` also those whose answer was an error.
3. `train_merged.jsonl`: the gold `train.jsonl`, then every accepted teacher row so far whose state no gold row has (`teacher_rows.jsonl`). `round.json` records both row counts and SHA-256s.
4. Tier 1 (`--tier 1`, the default, or `both`): refresh the probes on the merged rows into `tier1/` (embeddings cached in `<--out>/embeddings.safetensors`).
5. Tier 2 (`--tier 2` or `both`): `finetune run` of `-c` on `train_merged.jsonl` with `--distill-alpha`, `--distill-temp`, and `--teacher-weight`, val and cal from the split, into `tier2/`, then the 5-layer verification. `--smoke-test` and `--cpu` pass through. With `--adapter`, Tier 2 retrains the way that adapter was trained, as its `training_manifest.json` records: its base (when `-c` is left at `english`, as loading the adapter does), chunk strategy and windows, max length, direct heads or Laya head budget. `--chunk-strategy` and `--max-windows` (as in `finetune prepare`) and the global `--max-len` override them; without `--adapter`, fine-tuning's defaults apply. Other training settings (method, rank, epochs, learning rate) stay fine-tuning's defaults.
6. A candidate replaces the current system only if val accuracy drops by at most `--max-val-acc-drop` and val NLL rises by at most `--max-val-nll-rise` (the `probe refresh` gate; both are 0 by default). With `--target-accuracy`, the deferral policy is refit on cal for the system the round ends with (`defer_policy.json`).
7. A `teacher_round` ledger record, after the round's `teacher_label` and `teacher_refresh` records: rows, val accuracy, certified System 1 coverage, deferral rate, teacher and training cost, and $/1k correct.

The rounds stop early when what is left of the budget buys no answer, or no pool row (with `--only-flagged`, no flagged one) is left. A round that fails while labelling (a teacher error, Ctrl-C) keeps its queue and the answers that arrived, so its rerun asks only for the rest, within what is left of `--max-teacher-usd`. `round.json` is written after each step, so a rerun skips the complete rounds and picks a round up after its last finished step: an interrupted Tier 2 fine-tune exits 75, and the same command resumes it from its checkpoint without paying the teacher again. A complete round that never ran a tier that `--tier` now asks for runs it on the rows it has, also without the teacher. A different pool, split, schema, or starting model needs another `--out`. `test.jsonl` only keeps its rows out of the queue: no round trains or scores on it, and Tier 2 hands it to `finetune` only as the overlap guard. For a split written with `--trajectory-format` or `--preprocessor`, pass the same flags. A teacher row that repeats a val, cal, or test item, after a re-split for example, is dropped by `probe refresh` and refused by `finetune prepare`.

```bash
lemmata teacher round --unlabeled pool.jsonl --split-dir splits --schema schema/questions.json -c english \
  --teacher anthropic:claude-opus-5-6 --tier both --rounds 3 --max-queries-per-round 250 --max-teacher-usd 15 \
  --audit-val-sample 30 --min-teacher-val-acc 0.8 --target-accuracy 0.95 --out runs/teacher_flywheel
```

Each run prints the flywheel, one row per round from the starting system. This one is from the test fixture (2 gold train rows, 8 val, 16 cal, CPU), whose mock teacher flips its labels in round 2, so the gate keeps the round 1 probes:

| Round | Gold + Teacher rows | Student val acc | Certified S1 coverage (50% target) | Deferral rate | Total $/1k correct |
|---|---|---|---|---|---|
| R0 (base) | 2 + 0 | 62.5% | 0.0% | 100.0% | $5.1685 |
| R1 (tier 1 probe) | 2 + 10 | 87.5% | 100.0% | 0.0% | $0.1366 |
| R2 (kept) | 2 + 20 | 87.5% | 100.0% | 0.0% | $0.1417 |

## 📄 License

Apache License 2.0.
