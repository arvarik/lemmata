# Changelog

All notable changes to lemmata are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [0.1.1] - 2026-12-16

### Added
- `dataset import`, `dataset split`, and `dataset verify`: canonical JSONL from CSV, TSV, JSONL, Parquet, or Hugging Face datasets; deterministic `train`/`val`/`cal`/`test` splits with near-duplicate clustering; and a preflight check of labels, split isolation, and token budgets.
- `finetune prepare`, `push`, `pull`, `verify`, and `merge`: a self-contained `uv run train.py` bundle for an external GPU (LoRA, rsLoRA, DoRA, or full fine-tuning; `test.jsonl` never enters the bundle), five-layer artifact verification, and PEFT adapters that fold into the native weights with `--adapter`.
- `experiment`: a paired base-versus-candidate evaluation on the locked test split, with raw and calibrated verdicts.
- `compare` and `ensemble` accept `base+adapter` and local checkpoint directories.

### Changed
- `install.sh` installs the static musl build on Linux, so one binary runs on every distribution. It verifies the checksum file the release publishes, replaces the binary atomically, finds the latest release from the `releases/latest` redirect before trying the GitHub API, checks that the install directory is writable before downloading, and takes `LEMMATA_TARGET` and `LEMMATA_DOWNLOAD_BASE` overrides.
- Releases add a static ARM64 Linux build (`aarch64-unknown-linux-musl`) and build the x86_64 glibc binary against an older glibc. Each published release is installed with the README command on Ubuntu (x86_64 and ARM64), Amazon Linux 2023, and macOS.
- The minimum Rust version is 1.89. Rust dependencies are updated, including `zip` 9.9. `tokenizers` stays on 0.23: 1.0 depends on `fxhash`, which is unmaintained (RUSTSEC-2025-0057) and fails `cargo audit`.
- `train.py` targets torch 2.13+, transformers 5, and peft 0.22, and installs CUDA wheels on ARM64 Linux GPU hosts too. Every resolved Python dependency passes `pip-audit`.
- `finetune prepare --cuda cu128` selects the CUDA 12.9 wheels: PyTorch's last CUDA 12.8 build (2.11) fails `pip-audit`.
- Calibration, conformal prediction, routing, and ingestion fixes, and single-pass evaluation (#36).

### Fixed
- The `Security Audit` workflow now runs on every pull request and push to `main`, as well as weekly.
- NeoBERT fine-tuning runs. It failed on the `xformers` import, and transformers 5 leaves its RoPE table uninitialized.
- `train.py` loads fine-tuning base models in F32. transformers 5 otherwise keeps a checkpoint's stored dtype, and the ModernBERT zero-shot checkpoint is stored in BF16.
- `install.sh` looked for a checksum file name the release does not publish.
- `download --all` named 7 checkpoints instead of 8.
- `info` showed default encoder sizes for Laya (512 positions instead of 8192): Laya's Hugging Face repo now ships a stub root `config.json`, and `info` no longer stops there.

### Removed
- The crates.io publish job, which could not succeed: the crate name belongs to another project. Install with the script, `cargo binstall --git`, or the container image.

## [0.1.0] - 2026-10-17

The first release.

### Added
- Native inference with candle for Laya (English, multilingual, typed decisions) and its router, the ModernBERT and DeBERTa-v3 zero-shot NLI models, ModernBERT NLI, EuroBERT, and NeoBERT. Models run on the CPU, and on the Metal GPU on macOS.
- Parity tests that compare each model with its Python reference code.
- `classify` for files, stdin, and inline text. `native` is the default backend: a checkpoint without weights fails and names the `lemmata download` command to run. `--backend auto` and `--backend mock` simulate missing models.
- Temperature calibration (`calibrate`), conformal prediction sets (`conformal`), and supervised probes (`probe`) in plain, residual, and stacked kinds.
- Evaluation and benchmarks: `test`, `bench`, `compare`, and `explain`.
- Signed, hash-chained decision receipts: `classify --receipts` writes them, and `attest verify` checks them.
- `report`: a full evaluation of one checkpoint, with per-label precision, recall, and F1, macro-F1, the most confused label pairs, and the risk-coverage curve. `--format md` writes Markdown.
- `defer fit` chooses the risk threshold for deferral to System 2 with an exact binomial bound, so the kept items reach a target accuracy at a stated confidence. `defer run` keeps or defers each item.
- `ensemble` pools diverse checkpoints, fits member weights on labelled data (`--fit-weights`), and reports their disagreement as mutual information.
- `taxonomy` classifies against a label taxonomy. It follows the top options at each level (`--beam`) and escalates on the best path probability.
- `--cache` saves exact decisions on disk, keyed by the input text, the questions, and a model fingerprint. `cache stats` and `cache clear` manage the files.
- `learn` runs every lesson without model downloads, and `guide --samples` writes the sample data and schemas that the recipes use.
- Prebuilt binaries for Linux (x86_64 glibc and musl, ARM64) and macOS (Intel and Apple Silicon) with build provenance attestations, and a container image on GHCR.

[0.1.1]: https://github.com/arvarik/lemmata/releases/tag/v0.1.1
[0.1.0]: https://github.com/arvarik/lemmata/releases/tag/v0.1.0
