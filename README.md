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

### Laya Model Family Checkpoints

| Checkpoint | Backbone Encoder | Parameters | Context Window | Head Budget | Best For |
|---|---|---|---|---|---|
| **`convaiinnovations/laya`** | ModernBERT-large | 421M | 512 tokens | 192 tokens | English classification, guardrails, email triage (~39.5ms) |
| **`convaiinnovations/laya-multilingual`** | mmBERT-base | 322M | 1024 tokens | 256 tokens | 100+ languages, 2.2x faster forward pass (~32.8ms) |
| **`convaiinnovations/laya-typed-decisions`** | ModernBERT-large | 421M | 1024 tokens | 256 tokens | Specialized enterprise workflows (0.766 acc after fine-tuning) |

Latency and accuracy figures above are Convai's own measurements on a Tesla T4, not lemmata benchmarks. Convai also reports that the base checkpoints are close to chance on zero-shot typed decisions, and that the shipped checkpoints are over-confident until you recalibrate them on your own data.

### Inference backends

lemmata runs every checkpoint's real weights natively with [candle](https://github.com/huggingface/candle). On macOS it runs models on the Metal GPU, and does CPU matrix math through Apple's Accelerate framework. Linux runs on the CPU, or on an NVIDIA GPU with the CUDA 12 build. `tests/native_probe_test.rs` fits a probe and classifies through it. `tests/native_robustness_test.rs` checks every installed model's answers on hostile inputs (empty, mask tokens, control characters, mixed scripts, very long text). `tests/native_consistency_test.rs` checks that answers do not change across repeated calls, batch and single calls, a question asked alone or with others, chunk strategies on short text, and (for NLI) option order. Parity tests compare each port with its Python reference: `tests/native_parity_test.rs` (Laya against the upstream code, NLI models against `transformers`), `tests/eurobert_parity_test.rs`, and `tests/neobert_parity_test.rs` (against the models' own `trust_remote_code` files).

| `--backend` (or `LEMMATA_BACKEND`) | Behavior |
|---|---|
| `auto` | Each checkpoint runs natively when lemmata supports it and its weights are installed. Every other checkpoint uses the mock, with one warning on stderr per checkpoint |
| `native` (default) | Native inference only. Fails for a checkpoint without weights or native support, and names the `lemmata download` command to run |
| `mock` | Keyword-rule simulator for tests and demos. It runs no model |

Every mock result has a `mock:` model id, so simulated decisions cannot pass for model output.

| `--device` (or `LEMMATA_DEVICE`) | Behavior |
|---|---|
| `auto` (default) | The Metal GPU (macOS), else an NVIDIA GPU (CUDA build), else the CPU |
| `cpu` | The CPU |
| `metal` | The Metal GPU. Fails when none is present |
| `cuda` | An NVIDIA GPU (`LEMMATA_CUDA_ORDINAL` picks one, default 0). Fails without the CUDA 12 build or a GPU |

`lemmata info` prints the device in use. On a GPU, batch commands classify items in order, because calls from many threads only queue on one GPU. On the CPU they run in parallel. `--gpu-batch N` (or `LEMMATA_GPU_BATCH`) scores N items in one batched forward call on a GPU instead; each item's `latency_ms` is then its share of its batch. Batched scores match single-item scores (the largest probability difference on 96 items was 1e-4 on Metal), but on Apple Metal batches of 16 ran 18–22% slower than single items, so the default is 1. Measure before raising it. Latency for one item with 3 questions, and the peak memory of the process (`lemmata --device cpu bench -m <ckpt> --iterations 5 --warmup 2`, and the same with `--device metal`, on `data/customer_support.jsonl`, Apple M5 Pro, peak memory from `/usr/bin/time -l`):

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
| NLI zero-shot cross-encoder | `modernbert-zeroshot`, `modernbert-nli`, `deberta-v3` |
| Masked-LM label words | `eurobert`, `neobert` |

**Laya checkpoints with many options:** the decision head fits all option texts into 192 (English) or 256 tokens. Upstream shrinks every option evenly when they overflow, which cuts Banking77's 77 labels to 2 tokens each. lemmata instead scores groups of options that fit, then scores the leading options together in a final round. Eliminated options rank below every finalist.

**NLI checkpoints** score each option as the hypothesis "This text is about {label}." (with the option's description in parentheses when it has one), paired with the text and cut to 512 tokens. All of a question's hypotheses run as one padded batch. Choice and score options use the entailment logit, which the zero-shot pipeline softmaxes across labels. A `noul` question uses its statement as the hypothesis.

**Masked-LM checkpoints** are pretrained encoders without a classification head, so lemmata uses cloze scoring (Schick & Schütze 2021). The prompt is `{text}\nQuestion: {instructions}\nAnswer:` with one mask per label token. An option's score is the log-probability of its label tokens (their sum), minus the same score for the content-free input "N/A" (contextual calibration, Zhao et al. 2021). Without that subtraction, common words such as "other" win regardless of the text. The prompt does not list the options, because the model then copies whichever option has the right number of tokens. `noul` uses the words "no" and "yes", and `score` uses each level's description. Input is capped at 2048 tokens, because the full attention matrix at 8k tokens needs gigabytes.

Zero-shot accuracy, measured with `lemmata test` on public Hugging Face datasets: 1,000 seeded random items from the AG News and Banking77 test splits, the full SST-2 validation split (872), and 900 tweets from `cardiffnlp/tweet_sentiment_multilingual` (300 each in German, Spanish, and Arabic, 3 classes). Brackets give the 95% Wilson interval:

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

The repo's own sets are small, so treat these as smoke checks:

| Checkpoint | Golden (72 questions) | Support (18 questions) |
|---|---|---|
| `english` | 62.5% | 83.3% |
| `multilingual` | 68.1% | 66.7% |
| `typed-decisions` | 79.2% | 94.4% |
| `route` | 76.4% | 94.4% |
| `modernbert-zeroshot` | 52.8% | 83.3% |
| `modernbert-nli` | 59.7% | 77.8% |
| `deberta-v3` | 73.6% | 83.3% |
| `eurobert` | 52.8% | 55.6% |
| `neobert` | 66.7% | 44.4% |

What the table shows:
- Laya leads on topic classification and on the typed-decision benchmarks. Convai lists topic classification as an in-task family for Laya.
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
Pin a release with `VERSION=v0.1.1`, pick the install directory with `BIN_DIR=~/bin`, or a build with `LEMMATA_TARGET=x86_64-unknown-linux-gnu` (set them on the `sh` side of the pipe).
The glibc build needs glibc 2.18 or newer, and on x86_64 it runs CPU inference about 12% faster than the musl build:
```bash
curl -fsSL https://raw.githubusercontent.com/arvarik/lemmata/main/install.sh | LEMMATA_TARGET="$(uname -m)-unknown-linux-gnu" sh
```
On x86_64 Linux with an NVIDIA driver 560 or newer and the CUDA 12 runtime libraries (`libcudart.so.12`), the installer picks the CUDA 12 build, which runs models on the GPU. Its kernels are compiled for the GPU when first loaded, so it runs on T4, A10G, L4, L40S, A100, H100, and newer. The AWS Deep Learning AMIs have both. On other hosts, install the CUDA 12 runtime libraries (such as the `cuda-libraries-12-6` package from NVIDIA's repository) next to the driver. When the host is missing either, or the CUDA build cannot load its libraries, the installer says why and installs the musl build. `LEMMATA_CUDA=1` requires the CUDA build, and `LEMMATA_CUDA=0` skips it:
```bash
curl -fsSL https://raw.githubusercontent.com/arvarik/lemmata/main/install.sh | LEMMATA_CUDA=1 sh
```

### 2. Via `cargo binstall` (Fast Prebuilt Binary)
The crates.io name `lemmata` belongs to an unrelated project, so point binstall at this repository:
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

### 1. Download Model Weights (`lemmata download`)
Downloads over HTTPS with a built-in client, so it needs no Python and no `hf` CLI. It continues an interrupted download, checks the SHA-256 of the weights, and records the commit in `lemmata_source.json`. For gated models it reads your token from `HF_TOKEN` or from the file that `hf auth login` writes:

```bash
# List the files and their sizes, and download nothing
lemmata download --checkpoint english --dry-run

# Download the multilingual checkpoint to local directory
lemmata download --checkpoint multilingual --target-dir models/laya-multilingual

# Verify integrity of downloaded checkpoint files
lemmata download --verify-only --target-dir models/laya

# Any ModernBERT, DeBERTa-v2/v3, EuroBERT, NeoBERT, or Laya-compatible encoder on the Hub
lemmata download -c hf:answerdotai/ModernBERT-base
```

lemmata looks for a checkpoint in these places and uses the first one that has it:

1. `--models-dir <DIR>`, a global flag, else `$LEMMATA_MODELS_DIR`. When one of them is set, lemmata looks in no other place, and new downloads go there.
2. `./models/`.
3. `~/.cache/lemmata/models/` (`$XDG_CACHE_HOME/lemmata/models/`). New downloads go here.

`-c <path>` uses the model in that directory. lemmata never writes into `~/.cache/huggingface/hub`.

### 2. Ingest & Classify Data (`lemmata classify`)
Classify inputs from the gitignored `data/` folder, a specific file, standard input stream, or inline text:

```bash
# Ingest entire data/ folder (JSON, JSONL, CSV) with schema
lemmata classify --data-dir data --schema schema/questions.json

# Stream inputs from standard input (pipes & UNIX philosophy)
echo '{"text": "Production database crashed with OOM"}' | \
  lemmata classify --stdin --labels "billing,technical,sales,other"

# Classify inline text with table output
lemmata classify \
  --text "Hi, we were billed twice for invoice #4411. Please refund immediately." \
  --labels "billing,technical,sales,other" \
  --format table

# Classify and export to CSV or JSONL
lemmata classify --file data/customer_support.jsonl --schema schema/questions.json --format csv --output results.csv
lemmata classify --file data/customer_support.jsonl --schema schema/questions.json --format jsonl

# Filter for human supervisor review only (escalation signal from normalized entropy, not Laya's act head)
lemmata classify --data-dir data --schema schema/questions.json --escalate-only --escalate-threshold 0.60

# Reuse decisions for repeated inputs within one run (exact-match cache)
lemmata classify --file data/customer_support.jsonl --schema schema/questions.json --cache --cache-stats

# Specify custom temperature calibration buckets and file extensions
lemmata classify --data-dir data --schema schema/questions.json --config models/laya/rl_agent_config.json --extensions jsonl,csv
```

### 3. Conformal Prediction Sets (`lemmata conformal`)
Compute prediction sets with mathematically guaranteed $(1 - \alpha)$ coverage (e.g. 95% coverage) for risk-controlled automation:

```bash
# Evaluate conformal sets with 90% or 95% coverage guarantee
lemmata conformal --file data/customer_support.jsonl --schema schema/questions.json --alpha 0.05
```
Automatically triages into:
* **`AUTO-EXECUTE`**: Singleton sets ($|\mathcal{C}(X)| = 1$) safe to execute autonomously.
* **`ESCALATE TO REVIEW`**: Ambiguous candidate sets ($|\mathcal{C}(X)| > 1$) requiring supervisor intervention.
* **`REJECT / OOD`**: Empty sets ($|\mathcal{C}(X)| = 0$) signaling out-of-distribution input.

### 4. Contrastive Saliency Attribution (`lemmata explain`)
Identify exactly which words or tokens drove the model toward the chosen option instead of a competing option via leave-one-out margin ablation:

```bash
lemmata explain \
  --text "We were billed twice on invoice #4411. Please refund immediately." \
  --schema schema/questions.json \
  --target billing \
  --contrast technical
```

### 5. Inspect Safetensors Weights & Integrity (`lemmata inspect`)
Zero-copy inspection of local Safetensors archives (<1 ms). Displays parameter counts, tensor dimensions, precision formats, and verifies the Laya decision head:

```bash
lemmata inspect -c english
```

### 6. Schema Token Budget Linter (`lemmata schema validate`)
Verify question definitions and ensure candidate options fit within ModernBERT (192) or mmBERT (256) head token budgets:

```bash
lemmata schema validate schema/questions.json --checkpoint english
```

### 7. Evaluate & Test Accuracy (`lemmata test`)
Compute statistical metrics against labeled ground truth data. For a CI gate, use `--min-accuracy`, `--min-macro-f1`, `--max-nll`, `--max-ece`, or a saved `--baseline`. `--predictions-out` writes every answer, and `--html-out` a web page with charts:

```bash
lemmata test --file data/customer_support.jsonl --schema schema/questions.json --min-accuracy 0.60
```

### 8. Benchmark Performance (`lemmata bench`)
Measure real-world throughput and latency percentiles (with `--json` output for CI benchmarking):

```bash
lemmata bench --data-dir data --schema schema/questions.json --iterations 50 --warmup 5
```

### 9. Inspect Model Family Specs (`lemmata info`)
```bash
lemmata info --checkpoint english
```

### 10. Ensembles (`lemmata ensemble`)
Runs several models on the same inputs and averages their probabilities with weights (a linear pool). A member is anything `-c` takes: a checkpoint, `hf:<org>/<repo>`, a local directory, or `base+adapter`. Each model's saved calibration applies first, and lemmata warns about a member without one. The disagreement score is the mutual information between the members (in nats), so a high score flags an item where the models disagree. Without `--checkpoints`, the ensemble uses the installed ones of `english`, `deberta-v3`, and `modernbert-zeroshot`: one per model family, because similar members disagree less.

```bash
# Pool the default members and flag the items where they disagree
lemmata ensemble --file data/customer_support.jsonl --schema schema/questions.json

# Fit the member weights on labelled data (lowest log loss of the true label), then use them
lemmata ensemble \
  --file data/customer_support.jsonl \
  --schema schema/questions.json \
  --checkpoints english,deberta-v3,modernbert-zeroshot \
  --fit-weights data/system1_golden_benchmark.jsonl
```

`--export-ensemble FILE` saves the members, their weights, and the fit to a file, and `--ensemble FILE` then scores with the pooled ensemble wherever one model scores: `classify`, `test`, `report`, `defer fit`, and `defer run`. `experiment --candidate FILE` compares it against a base, checking each member for training on a test row. Scoring an ensemble on the file its weights were fit on is refused like scoring a model on its training rows (`--allow-leakage` to override). Each member's id includes a fingerprint of its weights and adapter, so lemmata refuses a file whose member has changed since it was written.

```bash
# Fit and save the weights; then score with --ensemble runs/ens.json
lemmata ensemble -c english,deberta-v3 -s schema/questions.json \
  --fit-weights data/system1_golden_benchmark.jsonl --export-ensemble runs/ens.json
```

### 11. Automated Schema Induction & Criteria Synthesis (`lemmata schema infer`)
Automatically derives typed Laya question schemas (`choice`, `score`, `noul`) and synthesizes discriminative criteria from raw CSV or JSON files, using knapsack optimization to guarantee candidate descriptions strictly respect ModernBERT (192) or mmBERT (256) head token budgets:

```bash
# Synthesize valid questions and token-budgeted criteria directly from raw dataset
lemmata schema infer \
  --data data/feedback_dataset.csv \
  --text-col text \
  --output schema/inferred_schema.json
```

### 12. Multi-Label Tag Classification (`lemmata classify --multi-label`)
Bypasses mutual-exclusion softmax for independent sigmoid scoring per option marker, returning all matching categories exceeding a calibrated threshold:

```bash
# Classify multiple non-exclusive tags simultaneously
lemmata classify \
  --text "Urgent server crash and invoice billing payment refund inquiry" \
  --schema schema/questions.json \
  --multi-label \
  --multi-label-threshold 0.40
```

### 13. Decision Cache (`lemmata cache`)
`--cache` on `classify` or `taxonomy run` saves each decision on disk (`~/.cache/lemmata`, or `$LEMMATA_CACHE_DIR`) and reuses it in later runs. A decision is reused only for the exact same input text, the same questions, and the same model fingerprint. The fingerprint covers the lemmata version, the backend and device, the model settings (saved calibration included), the probe, the weights file, and any `--trajectory-format` or `--preprocessor` (section 24), so a change to any of them starts a fresh cache. Text is not normalized, because the models are case-sensitive.

```bash
# Second and later runs reuse the saved decisions
lemmata classify --file data/customer_support.jsonl --schema schema/questions.json --cache --cache-stats

# Show the cache files, or delete them
lemmata cache stats
lemmata cache clear
```

### 14. Deferral to System 2 (`lemmata defer`)
Decides which items System 1 keeps and which it defers to System 2 (a larger model or a person). lemmata does not call System 2 itself: `defer run` marks each item as kept or deferred, and your pipeline sends the deferred items on. An item's risk is 1 minus its least certain top probability.

`defer fit` tests 20 fixed risk thresholds on labelled data. For each one, it computes a one-sided Clopper-Pearson lower bound on the accuracy of the kept items, with a Bonferroni correction across the thresholds. It chooses the loosest threshold whose bound reaches the target. With the default 95% confidence, the kept items reach the target accuracy on new data from the same source with at least that probability ([Learn then Test](https://arxiv.org/abs/2110.01052)). Small files cannot show a high target: 95% accuracy needs at least 117 kept items, all correct, and `fit` says so.

```bash
# 1. Fit the threshold on labelled data that you will not test on
lemmata defer fit \
  --val-data data/system1_golden_benchmark.jsonl \
  --schema schema/system1_benchmark_questions.json \
  --target-accuracy 0.80 \
  --export-policy policy.json

# 2. Mark each item as kept or deferred
lemmata defer run --file data/customer_support.jsonl --schema schema/questions.json --policy policy.json
```

### 15. Signed Decision Receipts & Hash Chain (`lemmata attest`)
Each receipt holds a SHA-256 digest of its payload and an HMAC-SHA256 signature of that digest. Each receipt also stores the digest of the previous one ($H_i = \text{SHA256}(\text{Payload}_i)$, with $H_{i-1}$ inside the payload), so a changed, removed, or reordered receipt breaks the chain. HMAC is a shared-key scheme: anyone who can verify can also sign.

Read the key from the `LEMMATA_ATTEST_KEY` environment variable. A key typed on the command line stays in your shell history:

```bash
export LEMMATA_ATTEST_KEY="$(openssl rand -hex 32)"

# Append one signed receipt per decision (a later run continues the same chain)
lemmata classify \
  --file data/customer_support.jsonl \
  --schema schema/questions.json \
  --receipts logs/receipts.jsonl

# Verify digests, signatures, and chain links across the receipt log
lemmata attest verify --receipt-log logs/receipts.jsonl
```

### 16. Dynamic Schema Criteria Knapsack Optimizer (`lemmata schema optimize`)
Uses 0/1 dynamic programming knapsack optimization over criteria clauses to compact verbose option descriptions into ModernBERT (192) or mmBERT (256) head token limits:

```bash
lemmata schema optimize \
  --schema schema/questions.json \
  --budget 192 \
  --output schema/questions_optimized.json \
  --diff
```

### 17. Label Taxonomies (`lemmata taxonomy`)
Classifies against a label taxonomy: a coarse question first, then a finer question inside the chosen branch, down to 10 levels. At each level the router follows the top `--beam` options (default 2) and scores each path as the product of its probabilities, so a near miss at the coarse level can still reach the right leaf. The best path wins, and the item escalates when that path's probability is below `--path-threshold` (default 0.5).

```bash
# 1. Print the taxonomy as a tree with its token budgets
lemmata taxonomy show --schema schema/banking_hierarchy.json

# 2. Validate token budgets across all coarse and fine nodes
lemmata taxonomy validate --schema schema/banking_hierarchy.json

# 3. Classify inputs through the taxonomy (also via `lemmata taxonomy run`)
lemmata classify \
  --file data/banking_tickets.jsonl \
  --taxonomy schema/banking_hierarchy.json \
  --beam 2 \
  --path-threshold 0.50 \
  --format table

# 4. Benchmark latency, escalation rate, and throughput
lemmata taxonomy bench --schema schema/banking_hierarchy.json --file data/banking_tickets.jsonl
```

### 18. Automated Temperature Calibration & ECE Tuner (`lemmata calibrate`)
Tunes per-bucket temperature parameters (`choice:2`, `choice:3-5`, `choice:6-10`, `choice:11+`, `score:3-5`, `noul:2`) from labeled validation sets using Golden-Section optimization to minimize ECE, NLL, or Brier score. Fitted temperatures stay in [0.5, 5.0]. A bucket with fewer than 30 labeled samples (`--min-bucket-samples`) keeps its prior temperature:

```bash
# 1. Calibrate temperatures using Negative Log-Likelihood loss and export to config
lemmata calibrate \
  --val-data data/customer_support.jsonl \
  --schema schema/questions.json \
  --loss nll \
  --export-config config/laya_calibrated.json

# 2. Also correct the model's preference for some labels (needs labelled data you will not test on)
lemmata calibrate \
  -c eurobert \
  --val-data data/train_sample.jsonl \
  --schema schema/questions.json \
  --fit-label-bias \
  --export-config config/eurobert_bias.json
lemmata test -c eurobert --file data/test.jsonl --schema schema/questions.json --config config/eurobert_bias.json
```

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

`--fit-label-bias` fits one bias per choice label that maximizes the likelihood of the labelled answers (vector scaling with a bias term, Guo et al. 2017), and exports it as `cost_weights`. Zero-shot models favor some label words regardless of the text, and the bias removes that prior. Temperatures do not change which option wins, but the bias does.

### 19. Supervised Linear Probes (`lemmata probe fit`)
With labelled data, a probe learns one choice question directly. It fits a softmax regression on the checkpoint's mean-pooled final hidden states (standardized per dimension), and picks the L2 strength on a held-out fifth of the training data. `--probe` then replaces zero-shot scoring for that question in `classify` and `test`. Probes need real weights. They lift the base encoders the most (NeoBERT on Banking77: 42.8% zero-shot, 71.8% with a probe fitted on 500 items):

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
lemmata test -c eurobert --file data/test.jsonl --schema schema/topics.json --probe probes/eurobert-topics.json
lemmata classify -c eurobert --text "Stocks fell after the earnings report" --schema schema/topics.json --probe probes/eurobert-topics.json
```

#### Every question type, teacher rows, refresh, and OOD (`lemmata probe refresh`, `lemmata ood`)
`probe fit` fits a probe for every question a probe can learn and saves them as one bundle; `--question` (repeatable) picks some. A noul question gets a binary logistic probe, chosen by held-out log-loss (the Brier score is reported too). A score question gets an ordinal softmax probe trained with the loss of the fine-tuning script (a Gaussian soft target, KL plus ranked probability score), chosen by held-out accuracy, then loss. Multi-label choice questions cannot be probed. `--probe` in `classify`, `test`, `report`, and `defer fit`/`defer run` takes a bundle or an older single-probe file, and applies each probe, with its own temperature, to its question.

Teacher-labelled rows (`metadata.label_source` starting with `teacher:`) weigh `--teacher-weight` (default 0.7) times their `metadata.teacher_confidence` for the question, and gold rows weigh 1. The weights enter the loss and the held-out choice of L2. `--embedding-cache FILE` keeps the embeddings between fits, keyed by the model's weight fingerprint, the chunk strategy, the maximum length, and each item's text, so a refit embeds only new items. Another model's cache is ignored with a warning.

`probe refresh` refits the bundle on `train.jsonl` plus the `--teacher-data` rows, fits each probe's temperature on `cal.jsonl` when it holds 30 or more labels for the question (and, with `--target-accuracy`, a deferral policy as `defer fit` does), and compares it on `val.jsonl` with the bundle already in `--out`, or with the model alone. It promotes the candidate (`probe_bundle.json`, and `defer_policy.json`) only if val accuracy drops by at most `--max-val-acc-drop` and val NLL rises by at most `--max-val-nll-rise` (both 0 by default). Otherwise the promoted files stay as they were. `refresh_report.json` records the comparison either way. Cal and val must hold human labels only, and a teacher row in either is refused.

`ood fit` fits an out-of-distribution profile on in-distribution items, from two signals: the free energy of one question's logits, and the Mahalanobis distance between the item's embedding from the frozen encoder and the nearest class centroid (the labels of that question name the classes, and an unlabelled item joins the class that the model picks). An item's score is the larger of the two z-scores. One threshold comes from 20 cross-fitting folds, so that new in-distribution items are flagged at the rate `--fpr` (default 0.05). That is an average: one profile from 100 items can flag 2% to 9%. It needs at least 19 items for 0.05, and 99 for 0.01. A low rate of false alarms does not mean that all foreign text is found: text on a near topic can pass, so score some of your own foreign examples before you rely on it. The profile records the model, and `ood score` refuses another model's profile, because both signals depend on the model.

```bash
lemmata probe fit -c english --data data/train.jsonl --schema schema/questions.json --embedding-cache runs/embeddings.safetensors --output runs/probes.json
lemmata classify -c english --probe runs/probes.json --file data/customer_support.jsonl --schema schema/questions.json
lemmata probe refresh --split-dir splits/ --schema schema/questions.json --teacher-data teacher/round1.jsonl --embedding-cache runs/embeddings.safetensors --target-accuracy 0.9 --out runs/tier1
lemmata ood fit -f data/system1_golden_benchmark.jsonl -s schema/system1_benchmark_questions.json --question department -o runs/ood.json
lemmata ood score --profile runs/ood.json -f data/customer_support.jsonl
```

### 20. Evaluation Report (`lemmata report`)
A report on one checkpoint and one labelled file, for a person to read: the numbers of `lemmata test`, plus latency percentiles, throughput, the most confused label pairs, and the risk-coverage curve with its area (AURC, lower is better). It writes a table, Markdown, CSV, JSON, or a web page (`--output report.html`). `lemmata test` gives the same numbers as a gate for CI, and `lemmata bench` measures the speed.

```bash
# Full report, a one-line summary, or Markdown for a PR or model card
lemmata report --file data/customer_support.jsonl --schema schema/questions.json
lemmata report --file data/customer_support.jsonl --schema schema/questions.json --format compact
lemmata report --file data/customer_support.jsonl --schema schema/questions.json --format md --output report.md
```

### 21. Dataset Lifecycle & Leakage-Safe Splitting (`lemmata dataset`)
Canonicalizes raw tabular or Hugging Face datasets into `DataItem` JSONL (`import`), partitions them into deterministic `train` / `val` / `cal` / `test` splits with template-masked and 128-permutation MinHash LSH near-duplicate clustering (`split`), and runs a 5-stage preflight check covering label bijection, empirical Bayes noise ceilings, calibration/conformal sample floors, and tokenizer truncation collisions (`verify`):

```bash
# 1. Import raw CSV/TSV/JSONL/Parquet or Hugging Face Hub datasets, keeping slice metadata out of encoder state
lemmata dataset import \
  --file data/feedback_dataset.csv \
  --schema schema/questions.json \
  --text-col text \
  --meta-cols region,channel \
  --drop-empty \
  --output data/canonical.jsonl

# 2. Create deterministic 70/10/10/10 splits + cryptographic dataset_manifest.json
lemmata dataset split \
  --file data/canonical.jsonl \
  --schema schema/questions.json \
  --out-dir splits \
  --seed 42

# 3. Verify label bijection, MinHash cross-split isolation, and head/context token budgets
lemmata dataset verify --split-dir splits --schema schema/questions.json -c english
```

Every command reads these columns as labels, and never shows them to the model: `ground_truth`, `target`, `label`, and `gt_<question>`, `label_<question>`, or `target_<question>` for a question in the schema. Any other column is input, such as `target_audience` when no question is called `audience`. A column with the bare name of a question is a label for `dataset import` and `dataset split`, and input for every other command. A warning names such columns when they stay in the input.

### 22. External-GPU Fine-Tuning & Native PEFT Adapters (`lemmata finetune`)
Generates a self-bootstrapping PEP 723 `uv run` bundle (`train.py` + `bundle_manifest.json` + `train`/`val`/`cal` splits, strictly excluding `test.jsonl`) for external CUDA GPUs (`L4`, `A10G`, `L40S`, `A100`, `H100`), supporting all three native architectures (Laya joint decision head, ModernBERT/DeBERTa-v3 NLI cross-encoders, and EuroBERT/NeoBERT MLM verbalizers) with **rsLoRA**, **DoRA**, or full fine-tuning, NEFTune, AWS Spot `SIGTERM`/IMDSv2 checkpoint resume, and post-training temperature calibration.

Pulled PEFT adapters (`adapter_config.json` + `adapter_model.safetensors`, typically 5–20 MB) fold directly into `candle` weights in `F32` at load time via `--adapter <DIR>` across `classify`, `test`, `report`, `calibrate`, `conformal`, `defer`, `explain`, and `bench` with zero runtime latency overhead, or merge permanently via `lemmata finetune merge`:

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

`finetune run` takes the `finetune prepare` options and trains in one step: it prepares the bundle, picks the CUDA wheels from the GPU it finds (`--cuda` overrides), reuses the base weights that are installed, streams `uv run train.py`, and runs the five-layer verification on the artifact. Ctrl-C, a `SIGTERM`, or a dropped SSH session makes `train.py` save a checkpoint; run long jobs in `tmux` anyway, so their output stays visible. After a Spot interruption it exits 75 and prints the command to resume (the same command with `--resume`). `--resume` continues only the run that saved the checkpoint, and refuses another model, data set, schema, or setting in the bundle. (It does not compare flags given to `train.py` by hand.) A run that is already complete is not trained again. With `--s3-backup s3://bucket/prefix` the checkpoints are copied there, and on a new instance the resume command restores them first.

```bash
lemmata gpu doctor
lemmata gpu setup
. ./.env.lemmata
lemmata finetune run --split-dir splits --schema schema/questions.json -c english --out runs/ft_v1 --auto-eval
```

#### Any encoder, and long inputs

`-c hf:<org>/<repo>` works wherever `-c` does once `lemmata download -c hf:<org>/<repo>` has fetched it. A base encoder without a task head (such as `answerdotai/ModernBERT-base`) gets one linear head per question on its pooled output (`--direct-head` asks for that on any non-Laya model). lemmata refuses to classify with a bare base encoder and prints the command that fine-tunes it. `train.py` never runs Python code from an `hf:` repository, and trains on the commit `lemmata download` fetched. It also keeps transformers from fetching precompiled kernels from the Hub (`USE_HUB_KERNELS=YES` allows them), and refuses an `hf:` base whose `config.json` asks for one, for `flash_attention_*`, or for a quantization method.

`--max-len` (up to 8192 and the model's own limit) sets the tokens per window. For a longer text, `--chunk-strategy` picks what the model reads:
- `truncate-prefix` reads the start.
- `head-tail` reads the start and the end.
- `sliding-window` reads up to `--max-windows` windows and pools their logits.

`train.py` cuts texts the way inference does. A fine-tuned model is then served with its trained length and strategy (`--chunk-strategy auto`, the default), and multi-label when it was trained so. `--grad-checkpointing auto` turns gradient checkpointing on for long inputs. `--class-weights auto` weights the options by inverse frequency (or `none`, or JSON), and `--focal-gamma` adds focal loss.

With more than one window, each JSON answer carries `evidence`: per window, its pooling weight, how far it pushes toward the answer, the trajectory turns it covers, and a short excerpt.

```bash
lemmata download -c hf:answerdotai/ModernBERT-base
lemmata finetune run -c hf:answerdotai/ModernBERT-base --split-dir splits --schema schema/outcome.json \
  --trajectory-format turns --max-len 4096 --chunk-strategy head-tail --class-weights auto --out runs/long
lemmata classify -c runs/long/artifacts --trajectory-format turns --file runs.jsonl --schema schema/outcome.json --format json
lemmata ensemble -c deberta-v3,runs/long/artifacts --file runs.jsonl --schema schema/outcome.json --trajectory-format turns
```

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

### 23. Paired Base-vs-Candidate Experimentation (`lemmata experiment`)
Evaluates a base checkpoint head-to-head against one or more fine-tuned candidates on a locked `test` split, enforcing 5-layer provenance and `trained_inputs.sha256.bin` zero-leakage checks before scoring. When a disjoint `cal` split is provided (`--cal-file` or `--split-dir`), `experiment` compares both raw and fairly post-hoc-calibrated regimes (`PROMOTE`, `PROMOTE_WITH_CALIBRATION`, `INCONCLUSIVE`, `REGRESSED`) with Lancaster mid-p McNemar tests, Holm-Bonferroni per-question multiplicity adjustment, group-aware paired BCa bootstrap 95% CIs, Phipson-Smyth sign-flip permutation p-values, log-softmax NLL, top-label ECE & equal-mass ACE, Excess-AURC, conformal singleton rates, deferral coverage deltas, and ABBA interleaved latency timing:

```bash
# Paired statistical evaluation (auto-resolves test.jsonl, cal.jsonl, and dataset_manifest.json from --split-dir)
lemmata experiment \
  --base english \
  --candidate runs/ft_v1/artifacts \
  --split-dir splits \
  --schema schema/questions.json \
  --fail-on-regression \
  --output runs/ft_v1/experiment_report.md

# Multi-checkpoint arena also accepts inline `base+adapter` and custom local checkpoint directories
lemmata compare -c english,english+runs/ft_v1/artifacts --file splits/test.jsonl --schema schema/questions.json
```

The verdict is `PROMOTE` only when the answers get significantly better: accuracy, macro-F1, multi-label F1, or score error, tested over whole items (or leakage groups, when the split has them), with a Holm correction over these metrics and NLL. It needs at least 20 labelled units (`--min-eval-units`). When only NLL improves, the verdict is `INCONCLUSIVE`, unless you pass `--allow-calibration-only-promote`.

### 24. Agent Trajectories & Preprocessors (`--trajectory-format`, `--preprocessor`)
`--trajectory-format turns|compact|errors-focused` renders agent-trace states as numbered turns such as `[T03 TOOL:bash ERR] ...`. An agent-trace state holds a `messages`, `turns`, `steps`, or `trajectory` array: OpenAI `tool_calls` and `role: "tool"` messages, Anthropic `tool_use` / `tool_result` blocks, or plain `{role, content, error}` steps.
- `turns` keeps the text as it is.
- `compact` collapses whitespace and writes tool calls as `name(args)`.
- `errors-focused` is like `compact`, but keeps error turns whole and cuts other tool output to a quarter of the budget.

`--max-tool-chars` (default 2000, `0` keeps all) caps each tool output by keeping its head and tail. Each turn becomes an evidence unit (id, label, error flag, and byte span). Other states pass through unchanged.

`--preprocessor "<cmd>"` runs after the serializer: `sh -c <cmd>` gets the items as DataItem JSONL on stdin and writes them back to stdout. It must keep the same ids in the same order and may change only `state` and `evidence_units`. Its SHA-256 covers the command, plus the script's bytes when the first word is a file, so write `./redact.py` and not `python3 redact.py`. That hash and the format are recorded in `dataset_manifest.json`, `bundle_manifest.json`, and the decision-cache fingerprint.

Both are global flags (`LEMMATA_TRAJECTORY_FORMAT`, `LEMMATA_MAX_TOOL_CHARS`, `LEMMATA_PREPROCESSOR`) and apply wherever lemmata loads items. Pass the same ones to `finetune prepare` and to every later command that reads raw items: the bundle holds the transformed text, and the leakage checks compare it with the test split's transformed text. A split written with `--preprocessor` already holds its output: pass the same flags as for the split, and its rows are read as they are. Other flags are refused. The teacher commands are the exception (`teacher select`, `label`, `refresh`, `round`, and `probe refresh`): they need the flags their split was written with, and a `--preprocessor` needs a split written with it. They read the split files, and the files they write themselves, as written, and rewrite only the raw pool, so a pool row and its copy in a split read the same. A preprocessor must be deterministic for that comparison to hold.

```bash
lemmata classify --file runs.jsonl --schema schema/outcome.json --trajectory-format errors-focused --max-tool-chars 1000

# Point the command at the script itself so its bytes are hashed
lemmata finetune prepare --split-dir splits --schema schema/outcome.json --trajectory-format turns --preprocessor ./redact.py
lemmata experiment --base english --candidate runs/ft_latest/artifacts --split-dir splits --schema schema/outcome.json \
  --trajectory-format turns --preprocessor ./redact.py
```

### 25. Hill-Climbing and the Run Ledger (`lemmata climb`)
Each successful `finetune run`, `probe fit`, `probe refresh` (or `teacher refresh`), `ensemble --fit-weights`, `defer fit`, `teacher label`, each round of `teacher round`, and `climb` candidate appends one JSON line to `runs/ledger.jsonl` (`--ledger <path>` for another file, `--no-ledger` for none). A record holds the run id, kind, model spec, settings, the split it was scored on and that file's SHA-256, val metrics (accuracy, macro-F1, NLL, ECE, AURC, p50/p95 latency), the cascade cost, and for a fine-tune the GPU, wall time, and training cost. Appends take a file lock, so parallel runs never interleave lines.

Costs use `--gpu-hourly-usd` (env `LEMMATA_GPU_HOURLY_USD`, default $0.805, an AWS g6.xlarge on demand):
- System 1 per 1k items: `avg_latency_secs * gpu_hourly / 3600 * 1000` (20 ms an item on the L4: $0.0045).
- System 2 per 1k items: `deferral_rate * 1000 * cost_per_call` (`defer fit --system2-cost`).
- Per 1k correct: `(S1 + S2) / (coverage * kept_accuracy + (1 - coverage) * system2_accuracy)`.
- Training: `wall_secs / 3600 * gpu_hourly`.

An ensemble's latency, and so its System 1 cost, is its members' together. `climb init` writes the rate into the plan, and `climb run --gpu-hourly-usd` (or the env) prices that run's training and `--budget-usd` at its own rate.

The test split never steers a climb. Before anything runs, `climb init`, `run`, and `diff` refuse a train, val, or cal file that is the test split (by its resolved path, or its SHA-256 in `dataset_manifest.json`), rows that also occur in test, and a plan that names `test.jsonl`. Candidates are scored on val and calibrated on cal. The ledger takes test-split results only from `climb finalize`, which scores one climb or fine-tune run on a test split once: a second look at that split, at any run, needs `--force`, and the board lists finals oldest first, never ranked. The champion is compared with the best zero-shot run on val, or with the run that `--baseline` names.

A plan is a file people share, so climb runs one only as data. A fine-tune candidate sets training settings only (`checkpoint`, `max_len`, `chunk_strategy`, `max_windows`, `head_max_len`, `direct_head`, `multi_label`, `method`, `rank`, `alpha`, `no_rslora`, `lora_dropout`, `unfreeze_laya_head`, `epochs`, `lr`, `batch_size`, `grad_accum`, `class_weights` as `auto`, `none`, or an inline object, `focal_gamma`, `label_smoothing`, `neftune_alpha`, `rdrop_alpha`, `grad_checkpointing`, `seed`, `eval_steps`, `patience`); a plan that sets anything else, such as a checkpoint command, an S3 backup, or a data path, is refused. Its ledger is a `.jsonl` path inside the working directory, and fine-tunes are written beside it.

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
lemmata climb board --pareto --format md          # runs no other run beats on accuracy, $/1k correct, and p95, then the training spend
lemmata climb diff <run_a> <run_b>                # paired flips, McNemar, and bootstrap CIs on val
lemmata climb finalize --test splits/test.jsonl   # the champion on test, once, recorded as climb_final
```

### 26. Teacher LLM Labelling (`lemmata teacher`)
`teacher select` queues the unlabeled items System 1 is least sure of. An item is flagged when its deferral risk `1 − min_q max_c p_c` passes the `--policy` threshold (0.45 without one), its `--conformal` prediction set holds more than one label or none, the `--ensemble` models disagree (mutual information above 0.15 nats), or the `--ood` profile calls it out of distribution (a profile fitted with another model than `-c` is refused, as in `ood score`). Items with more flags come first, then higher risk, then pool order. A near-duplicate (MinHash Jaccard at or above `--near-dup-threshold`, 0.85) of a higher-ranked item is dropped, and `--max-queries` caps the queue. Each queue line carries `system1_priors` and `escalation_reasons`.

`teacher label` speaks one JSONL protocol: queue lines `{"id", "state", "schema", "system1_priors", "escalation_reasons"}` go to the teacher's stdin, and answer lines `{"id", "ground_truth": {question: option}, "teacher_probs"?: {question: {option: p}}, "teacher_confidence"?: {question: c}, "rationale"?, "cost_usd", "input_tokens"?, "output_tokens"?, "latency_ms"?}` come back on its stdout. An answer line can also be `{"id", "error"}` (no valid answer this time) or `{"id", "terminal_error"}` (no try can answer the item), each with its cost. A line with a null id only reports a cost.
- `--teacher-cmd "<cmd>"` runs any program with `sh -c`.
- `--teacher <provider>:<model>` runs the embedded PEP 723 `teacher.py` with `uv run`: `bedrock:<model-id>` (the default AWS credential chain), `anthropic:<model>` (`ant auth login`, or `ANTHROPIC_API_KEY`), `openai:<model>` (`OPENAI_API_KEY`), `gemini:<model>` (`GEMINI_API_KEY`), `vllm:<base-url>|<model>` and `openai-compat:<base-url>|<model>` (the top-20 logprobs of the answer letter become `teacher_probs`; `TEACHER_API_KEY` if the server wants a key), or `mock:<first|last|keyword>[,p=P][,cost=USD]` (no network, plain `python3`). `--teacher-samples N` asks N times and turns the votes into `teacher_probs`. Cost comes from token usage and a list-price table. A model is priced only by its exact id, once a provider or region prefix (`us.anthropic.`, `global.anthropic.`, `models/`) and a version or date suffix (`-20251001`, `-v1:0`, `@20251101`) are stripped, so `gpt-5-pro` is not priced as `gpt-5`; Claude Haiku 5.5 is billed at its higher rate for a prompt over 100K tokens. `--price-in-per-mtok` and `--price-out-per-mtok` override the table. The table holds each provider's own list prices; Bedrock and Vertex bill Claude at their own rates, so set the flags to match your bill there. Under `--max-teacher-usd` the price fails closed: teacher.py refuses to start for a model without a list price unless both flags are given (0 for a server you run). Without a budget, such a model counts 0, with a warning.

Credentials come from the environment only, and are never printed or stored. A `--teacher-cmd` is recorded as `teacher:cmd:<12 hex of its SHA-256>`, so a key on the command line never reaches the output. A vLLM or OpenAI-compatible base URL is recorded the same way (`teacher:vllm:<12 hex>|<model>`), and one with a user, password, query, or fragment is refused: put the key in `TEACHER_API_KEY`.

The gate checks every answer before it is written. Its id must be a queue item answered once. Every question needs one label among its options (a score level in range, `true` or `false` for noul); a list of labels is rejected (`list_label`), since probes and Tier 2's single-label fine-tuning cannot use a multi-label row. An item that the teacher can never answer (a refused request, or a text that is too long) is rejected as `terminal_error` and is not asked again. A rerun asks again for an item whose answer is an error (`terminal_error` or `teacher_error`) only with `--retry-errors`. The earlier cost still counts against the budget. `teacher_probs` must lie in [0, 1], sum to 1 ± 1e-3, and put the label on top. `teacher_confidence` (or, without it, the top probability) must lie in [0, 1] and reach `--min-teacher-confidence`. Accepted rows go to `--output` with the hard labels in `ground_truth` and `metadata.label_source`, `teacher_round` (`--round`), `teacher_probs`, and `teacher_confidence`. Rejected answers go to `<name>.rejected.jsonl` with their reasons, and `<name>.summary.json` counts them with the cost and tokens. `--max-teacher-usd` refuses an unpriced provider model (above), and stops feeding the teacher once its reported cost passes the budget, kills it, and keeps the answers that arrived; items already in flight can overshoot the budget. Every answer is appended to `<name>.answers.jsonl` (`<name>.audit_answers.jsonl` for the audit) the moment it arrives, with the SHA-256 of the line it answered: a rerun with the same `--output` reuses an answer instead of asking again when its item's line is unchanged, and counts the cost of every answer in the journal against the budget, so a failed or interrupted run is never paid for twice. An item whose text changed under the same id is asked again. A journal written under another teacher, teacher script, or schema, or an audit journal for another val sample, is refused; move it away to ask again.

`--audit-val splits/val.jsonl` first sends a stratified sample of gold val rows (`--audit-val-sample`, 30), without their labels, and reports accuracy and Cohen's kappa per question. The sample takes an equal share of rows from each stratum (each combination of gold labels; with more strata than rows to draw, a seeded random choice of them), so the accuracy is measured on that sample, where a rare label weighs as much as a common one, and not on val's own label distribution. `--min-teacher-val-acc` stops before any labelling when the accuracy falls short. The audit is cached in `runs/teacher/audit/` per teacher, prompt hash, and sample, so a rerun pays nothing for it.

Anti-leakage:
- `select` refuses a pool that is byte for byte a split file, and drops pool items whose state, exact or normalized, is already in val, cal, test, or train.
- `label --audit-val` never sends a queue item that repeats a val row, and never writes a val row.
- Val, cal, and test hold gold rows only: `select` and `label` refuse one that holds a teacher row (`metadata.label_source = "teacher:..."`).

```bash
lemmata teacher select --unlabeled pool.jsonl --split-dir splits --schema schema/questions.json -c english \
  --policy runs/ft_v1/defer_policy.json --ensemble english,typed-decisions --max-queries 250 --output runs/teacher/r1_queue.jsonl
lemmata teacher label --queue runs/teacher/r1_queue.jsonl --schema schema/questions.json \
  --teacher anthropic:claude-opus-5-5 --max-teacher-usd 5 --min-teacher-confidence 0.7 \
  --audit-val splits/val.jsonl --min-teacher-val-acc 0.8 --output runs/teacher/r1_labeled.jsonl

# Quote a vLLM spec: `|` is a shell pipe
lemmata teacher label --queue runs/teacher/r1_queue.jsonl --schema schema/questions.json \
  --teacher 'vllm:http://localhost:8000/v1|Qwen/Qwen3-32B' --output runs/teacher/r1_labeled.jsonl
```

`--ensemble` also takes an ensemble file from `ensemble --export-ensemble`, with its own members, weights, and disagreement threshold. `teacher label` records a `teacher_label` run in the ledger (items sent, accepted, rejected, cost, tokens, audit accuracy).

#### The flywheel (`lemmata teacher round`, `lemmata teacher refresh`)
`teacher refresh` is `probe refresh` (Tier 1): the same arguments and files, and a `teacher_refresh` ledger record with the candidate's and the current bundle's val metrics and whether it was promoted.

`teacher round` runs whole rounds. Round k writes `<--out>/round_k/`:
1. `queue.jsonl`: `teacher select` with the current system, its probes, and its deferral policy, over the pool minus the rows queued in earlier rounds (`--max-queries-per-round`).
2. `labeled.jsonl`: `teacher label`. `--audit-val-sample N` audits the teacher on N gold val rows before round 1 labels anything (`--min-teacher-val-acc`); later rounds read the cached audit. `--max-teacher-usd` caps the teacher's cost over all rounds.
3. `train_merged.jsonl`: the gold `train.jsonl`, then every accepted teacher row so far whose state no gold row has (`teacher_rows.jsonl`). `round.json` records both row counts and SHA-256s.
4. Tier 1 (`--tier 1`, the default, or `both`): refresh the probes on the merged rows into `tier1/` (embeddings cached in `<--out>/embeddings.safetensors`).
5. Tier 2 (`--tier 2` or `both`): `finetune run` of `-c` on `train_merged.jsonl` with `--distill-alpha`, `--distill-temp`, and `--teacher-weight`, val and cal from the split, into `tier2/`, then the 5-layer verification. `--smoke-test` and `--cpu` pass through. With `--adapter`, Tier 2 retrains the way that adapter was trained, as its `training_manifest.json` records: its base (when `-c` is left at `english`, as loading the adapter does), chunk strategy and windows, max length, direct heads or Laya head budget. `--chunk-strategy` and `--max-windows` (as in `finetune prepare`) and the global `--max-len` override them; without `--adapter`, fine-tuning's defaults apply. Other training settings (method, rank, epochs, learning rate) stay fine-tuning's defaults.
6. A candidate replaces the current system only if val accuracy does not drop and val NLL does not rise (the `probe refresh` gate with its defaults). With `--target-accuracy`, the deferral policy is refit on cal for the system the round ends with (`defer_policy.json`).
7. A `teacher_round` ledger record, after the round's `teacher_label` and `teacher_refresh` records: rows, val accuracy, certified System 1 coverage, deferral rate, teacher and training cost, and $/1k correct.

The rounds stop early when the budget is spent or no pool row is left. A round that fails while labelling (a teacher error, Ctrl-C) keeps its queue and the answers that arrived, so its rerun asks only for the rest, within what is left of `--max-teacher-usd`. `round.json` is written after each step, so a rerun skips the complete rounds and picks a round up after its last finished step: an interrupted Tier 2 fine-tune exits 75, and the same command resumes it from its checkpoint without paying the teacher again. A complete round that never ran a tier that `--tier` now asks for runs it on the rows it has, also without the teacher. A different pool, split, schema, or starting model needs another `--out`. `test.jsonl` only keeps its rows out of the queue: no round trains or scores on it, and Tier 2 hands it to `finetune` only as the overlap guard. For a split written with `--trajectory-format` or `--preprocessor`, pass the same flags (§24). A teacher row that repeats a val, cal, or test item, after a re-split for example, is dropped by `refresh` and refused by `finetune prepare`.

```bash
lemmata teacher round --unlabeled pool.jsonl --split-dir splits --schema schema/questions.json -c english \
  --teacher anthropic:claude-opus-5-5 --tier both --rounds 3 --max-queries-per-round 250 --max-teacher-usd 15 \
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
