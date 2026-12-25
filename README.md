# lemmata

[![CI](https://github.com/arvarik/lemmata/actions/workflows/ci.yml/badge.svg)](https://github.com/arvarik/lemmata/actions/workflows/ci.yml)
[![Security Audit](https://github.com/arvarik/lemmata/actions/workflows/audit.yml/badge.svg)](https://github.com/arvarik/lemmata/actions/workflows/audit.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.101%2B-orange.svg)](https://www.rust-lang.org)

**A fast Rust CLI and native inference engine to prepare data, fine-tune, measure, calibrate, and serve small System 1 decision models.**

`lemmata` runs Laya, ModernBERT, DeBERTa-v3, EuroBERT, NeoBERT, and standard encoder checkpoints natively via [candle](https://github.com/huggingface/candle) (Apple Metal, NVIDIA CUDA 12, and CPU). It scales to 1 GB datasets on a single GPU, previews training time and cost before launch, enforces cryptographic zero-leakage splits, writes standalone offline HTML reports, and serves calibrated models over HTTP.

---

## Install

**macOS and Linux (recommended):**

```bash
curl -fsSL https://raw.githubusercontent.com/arvarik/lemmata/main/install.sh | sh
```

The installer verifies SHA-256 checksums and picks the CUDA 12 build automatically on x86_64 Linux hosts with an NVIDIA driver (>= 560) and `libcudart.so.12`, or the portable static musl build otherwise. See [docs/models.md](docs/models.md#installation-verification-and-completions) for `cargo binstall`, Docker, SLSA attestation verification, building from source, and shell completions.

**Try zero-shot classification right away:**

```bash
lemmata classify "I was charged twice on my last invoice" --labels billing,technical,sales
lemmata explain "There was no outage. My card was charged twice." --labels billing,technical,sales
```

If model weights are not downloaded yet, `lemmata` offers to download them in an interactive terminal or prints the exact `lemmata models download <model>` command. Run `lemmata guide` for copy-pasteable recipes and `lemmata guide --samples .` to write sample datasets and schemas.

---

## From a CSV File to a Served Model

Every command prints the answer first, then warnings, then the exact `Next:` command to run.

### 1. Infer a schema and import your CSV

```bash
lemmata schema infer --data tickets.csv --output schema.json
lemmata dataset import --file tickets.csv --schema schema.json --output imported.jsonl
```

Review `schema.json` before importing if your raw CSV may contain label typos so `dataset doctor --fix` can repair them instead of treating typos as valid labels. `dataset import` also reads TSV, JSONL, `.jsonl.zst`, `.jsonl.gz`, Parquet, and Hugging Face Hub datasets (`--hf`), streaming row by row.

### 2. Clean, audit, and split without leakage

```bash
lemmata dataset doctor --file imported.jsonl --schema schema.json --fix --out clean.jsonl --html-out doctor.html
lemmata dataset split --file clean.jsonl --schema schema.json --out-dir splits
lemmata dataset verify --split-dir splits --schema schema.json
```

`dataset doctor` fixes broken Unicode, label typos, and duplicate label conflicts (never modifying the input file) and can flag likely label errors with `--find-label-errors`. `dataset split` keeps exact and near-duplicate groups inside one split (pass `--no-cal` for small datasets under 190 rows) and writes a cryptographic `dataset_manifest.json` checked by every downstream step.

### 3. Fine-tune (local GPU or rented AWS GPU)

Before any run starts, `lemmata` previews effective rows, tokens, steps, estimated hours, and cloud cost, and chooses an empirically tested default epoch count for your dataset size (`--epochs` always overrides it). Local fine-tuning invokes `uv` to run PyTorch automatically. Use `-c` (`--checkpoint`) to pick a base model (`multilingual` for 100+ languages, `english` for English, or `minilm-nli` at 82M parameters for fast CPU runs).

**Local GPU (or CPU with `--cpu`):**

```bash
lemmata finetune run --split-dir splits --schema schema.json -c multilingual \
  --out runs/ft --html-out training.html
```

**On a rented GPU in your AWS account** (one-time setup: `lemmata provider aws init --bucket my-lemmata-runs`):

```bash
lemmata finetune run --provider aws --split-dir splits --schema schema.json -c multilingual \
  --out runs/ft --budget-usd 8 --max-hours 4 --html-out training.html
```

Long runs support `--detach` and `lemmata provider aws attach <job-id>`, stream incremental logs, auto-size hardware to data size, and resume from S3 checkpoints after Spot interruptions.

### 4. Verify, evaluate, and compare against the base model

```bash
lemmata finetune verify --artifact runs/ft/artifacts --split-dir splits --schema schema.json
lemmata eval -c multilingual --adapter runs/ft/artifacts --file splits/test.jsonl --schema schema.json --html-out eval.html
lemmata compare --paired --base multilingual --candidate runs/ft/artifacts --split-dir splits --schema schema.json --html-out compare.html
```

`finetune verify` runs a 5-layer check (tamper, base model, schema, weights, and `< 1 ms` binary-filter zero-leakage verification). `compare --paired` calibrates both models on `cal.jsonl` before scoring `test.jsonl`, reports paired bootstrap confidence intervals and permutation p-values, and issues a `PROMOTE`, `INCONCLUSIVE`, or `REGRESSED` verdict.

### 5. Certify deferral to System 2 (optional)

```bash
lemmata defer fit -c multilingual --adapter runs/ft/artifacts --val-data splits/cal.jsonl \
  --schema schema.json --target-accuracy 0.95 --export-policy policy.json --html-out defer.html
lemmata defer run -c multilingual --adapter runs/ft/artifacts --file splits/test.jsonl \
  --schema schema.json --policy policy.json
```

### 6. Serve the model over HTTP

```bash
lemmata serve -c multilingual --adapter runs/ft/artifacts --schema schema.json --port 8080
```

Open `http://127.0.0.1:8080/` in a browser to test inputs interactively, check `GET /healthz`, or score via `POST /v1/systemone` (`state` accepts either a plain string or a JSON object):

```bash
curl -s http://127.0.0.1:8080/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{"state":{"text":"My card was charged twice"}}'
```

Response:

```json
{"model":"convaiinnovations/laya-multilingual+ft:...","latency_ms":28.3,"answers":{"department":{"type":"choice","choice":"billing","probabilities":{"billing":0.97,"technical":0.02,"sales":0.01}}},"usage":{"input_tokens":14,"truncated":false,"state_tokens_dropped":0}}
```

`lemmata serve` binds to `127.0.0.1` by default, checks `Host` and `Origin`, logs no request text, and requires an API key from an environment variable on any non-loopback address.

---

## Automated Search and Active Learning

When you want systematically better models on a fixed budget:

- **Hill-climbing (`lemmata climb`)**: Screen candidate base models on frozen embeddings (`probe`) before paying for fine-tuning, compare named training data variants (`--data-variant`) on shared `val`/`cal`/`test` splits, run `10 % / 30 % / 100 %` learning curves (`--learning-curve`), and review everything on `lemmata climb board --html-out climb.html`.
- **Teacher distillation (`lemmata teacher round`)**: Select diverse high-uncertainty items from an unlabeled pool (`--diverse`), audit and label with a teacher LLM, refresh probes or fine-tune locally or on `--provider aws`, and promote only if held-out validation improves.

```bash
lemmata climb init --split-dir splits --schema schema.json --learning-curve
lemmata climb run --plan climb.json --budget-usd 10 --max-hours 2
lemmata climb board --html-out climb.html
lemmata climb finalize --plan climb.json --test splits/test.jsonl
```

---

## Standalone HTML Reports and Privacy

Every major inspection and reporting command writes a single self-contained offline HTML page (`--html-out <FILE>`) with light, dark, mobile, and print layouts, zero external requests, and exact parity with `--json`:

| Command | Flag | Report contents |
|---|---|---|
| `lemmata dataset doctor` | `--html-out doctor.html` | Readiness verdict, applied repairs, label balance, token lengths, suspicious labels |
| `lemmata finetune run` | `--html-out training.html` | Per-question loss and accuracy curves, GPU load, time by activity, efficiency hints |
| `lemmata eval` | `--html-out eval.html` | Per-question accuracy intervals, Macro-F1/ECE/NLL/Brier/AURC, mix-ups, calibration |
| `lemmata defer fit` | `--html-out defer.html` | Certified accuracy-coverage operating curve, risk-limit curve, System 2 cost per 1k |
| `lemmata compare --paired` | `--html-out compare.html` | Base vs candidate intervals, paired significance tests, calibration, changed answers |
| `lemmata climb board` | `--html-out climb.html` | Accuracy vs latency frontier, seed spread, probe screening, data variants, learning curve |
| `lemmata serve` | `GET /` | Interactive local try-it page posting directly to `/v1/systemone` |

**Privacy by default:** User row texts (wrong answers, before/after diffs, suspicious-label excerpts) are omitted from HTML reports by default so reports are safe to share. Pass `--html-examples` to embed up to 500 capped examples when inspecting locally.

---

## Command Groups (`lemmata --help`)

| Group | Commands |
|---|---|
| **Run & serve** | `classify`, `serve`, `explain`, `taxonomy`, `ensemble` |
| **Prepare data** | `dataset`, `schema`, `teacher` |
| **Train & tune** | `finetune`, `climb`, `probe`, `calibrate` |
| **Measure & decide** | `eval`, `compare`, `bench`, `defer`, `conformal`, `ood` |
| **Models & cloud** | `models`, `gpu`, `provider`, `cache`, `attest` |
| **Learn & shell** | `guide`, `completions` |

Most subcommands accept `--json` for machine-readable output on `stdout` (progress and warnings stay on `stderr`), `finetune` and `climb` accept `--progress auto|plain|tui|jsonl|none` (non-TTY defaults to readable `plain` lines), and `NO_COLOR=1` outputs plain text.

---

## Documentation

Detailed reference guides live under `docs/`:

- **[Models, Backends, Benchmarks, and Serving](docs/models.md)**: Laya and NLI/MLM checkpoints, Metal/CUDA/CPU benchmarks, `lemmata models`, `--trust-remote-code`, `lemmata serve`, and installation options.
- **[Datasets, Schemas, Taxonomies, and Trajectories](docs/data-and-schemas.md)**: `dataset import`/`doctor`/`split`/`verify`, all 6 question types (`choice`, `score`, `noul`, `rank`, `span`, `extract`), `schema optimize`, `taxonomy`, and agent trajectories.
- **[Evaluation, Calibration, Uncertainty, and Safety](docs/evaluation-and-safety.md)**: `classify`, `explain`, `eval`, `compare`, `bench`, `calibrate`, `probe`, `ensemble`, `conformal`, `defer`, `ood`, and `attest` signed receipts.
- **[Fine-Tuning, Cloud GPUs, Hill-Climbing, and Teacher Distillation](docs/training-and-cloud.md)**: Local and external-GPU `finetune`, `gpu doctor`/`setup`, `provider aws`, `climb`, and `teacher` flywheel rounds.
- **[Security Policy](SECURITY.md)** and **[Changelog](CHANGELOG.md)**.

---

## License

Apache License 2.0.
