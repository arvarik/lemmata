# Phase 2: AWS Raw-GPU First-Class Experience & Native Candle CUDA (`v0.1.2`)

**Goal**: Make going from a brand-new AWS EC2 GPU instance (`g6.xlarge` L4, `g5.xlarge` A10G, `g6e.xlarge` L40S, `p4d`/`p5`) to a fine-tuned, verified, GPU-evaluated decision model take **under 5 minutes and 3 commands**, with native NVIDIA CUDA inference inside `lemmata` itself.

Target UX on any fresh AWS GPU EC2:
```bash
# 1. Install lemmata (auto-detects NVIDIA GPU + CUDA 12 runtime, or falls back to static musl)
curl -fsSL https://raw.githubusercontent.com/arvarik/lemmata/main/install.sh | sh

# 2. One-command GPU box bootstrap (verifies CUDA, installs uv, wires hf/uvx, configures NVMe/HF cache)
lemmata gpu setup

# 3. Single-command fine-tune + verify + calibrate directly on the GPU box
lemmata finetune run --split-dir splits --schema schema/questions.json -c typed-decisions --out runs/ft_v1
```

---

## 1. Native Candle CUDA Inference in `lemmata`

### Current Gap
- [`Cargo.toml`](../../Cargo.toml) enables GPU acceleration only on macOS (`features = ["accelerate", "metal"]`); Linux is strictly CPU-only.
- [`src/model/native.rs`](../../src/model/native.rs) lines 44–80 & 153–155 only define `DeviceChoice::{Auto, Cpu, Metal}` and check `d.is_metal()`.
- On a `g6.xlarge` (4 vCPUs + 1 L4 24GB GPU), running `lemmata test`, `report`, `calibrate`, `experiment`, `compare`, or `ensemble` across 1,000+ long trajectories on 4 CPU cores takes minutes while the L4 sits idle.

### Implementation Plan
1. **Opt-in `cuda` Cargo feature** (`Cargo.toml`):
   ```toml
   [features]
   default = []
   cuda = [
     "candle-core/cuda",
     "candle-nn/cuda",
     "candle-transformers/cuda",
   ]
   ```
   *(Keep default features CPU+macOS-Metal so laptop/CI builds never require `nvcc`.)*
2. **Device selection & GPU dispatch** (`src/model/native.rs` & `src/cli.rs`):
   - Add `DeviceChoice::Cuda` (`--device cuda`, `LEMMATA_DEVICE=cuda`).
   - Update `device()`:
     - On `DeviceChoice::Cuda`: if compiled with `#[cfg(feature = "cuda")]`, call `Device::new_cuda(0)` (respecting `CUDA_VISIBLE_DEVICES` / `LEMMATA_CUDA_ORDINAL`, default `0`); if compiled without `cuda`, bail with an actionable message pointing to `LEMMATA_CUDA=1 curl .../install.sh | sh`.
     - On `DeviceChoice::Auto`: try Metal (macOS) → CUDA (`#[cfg(feature = "cuda")]`) → CPU fallback.
   - Update `runs_on_gpu()`: return `d.is_metal() || d.is_cuda()`.
   - Update `info` / `bench` / `report` output to print the active compute device (`CUDA:0 (NVIDIA L4)` or `Metal` or `CPU`) and include it in `--cache` fingerprints (`src/engine/cache.rs`).
3. **CUDA Tensor Op Audit**:
   - Audit every custom op in `src/model/native.rs`, `src/model/eurobert.rs`, `src/model/neobert.rs`, `src/model/adapter.rs` (`PeftBackend` F32 weight folding), and `src/engine/probe.rs` on `Device::Cuda`:
     - Verify `IndexSelect`, `LayerNorm`, `RmsNorm`, `RoPE` (`rope` & `rope_i`), `matmul`, `softmax`, `gelu_erf`, and `PeftBackend::get` work without unsupported-dtype or host/device mismatch errors.
     - Keep `PeftBackend` adapter folding on CPU in `F32` before transferring folded tensors to GPU (avoids redundant VRAM spikes during adapter load) or directly in `F32` on device; benchmark load time & peak VRAM.
   - Add a batching optimization path for GPU inference: currently `map_items()` runs items sequentially on GPU (`batch_size = 1`). Adding a micro-batched forward pass (`--batch-size`, default e.g. `16` on CUDA/Metal for NLI & Laya) unlocks 4–10× higher L4/A10G utilization during `classify`, `test`, `calibrate`, and `experiment`!
4. **Prebuilt Linux CUDA-12 Release Binary** (`.github/workflows/release.yml`):
   - Add a `build-linux-cuda12` job running inside **`nvidia/cuda:12.6.3-devel-ubuntu22.04`** (Ubuntu 22.04 → glibc 2.35, compatible with AWS DLAMI Ubuntu 22.04/24.04 AND Amazon Linux 2023!).
   - Set `CUDA_COMPUTE_CAP` / multi-arch PTX targets covering AWS GPUs:
     - `75` (T4 `g4dn`), `80` (A100 `p4d`), `86` (A10G `g5`), `89` (L4 `g6`, L40S `g6e`), `90` (H100 `p5`), plus PTX forward-compatibility for Blackwell (`p6`).
   - Build with `cargo build --release --locked --features cuda`, package as `lemmata-x86_64-unknown-linux-gnu-cuda12.tar.gz` + `.sha256` + SLSA build provenance attestation.
   - Dynamic-linking hygiene: link dynamically against `libcudart.so.12` / `libcublas.so.12` (standard on AWS DLAMIs and NVIDIA CUDA 12 hosts), and verify via `ldd` that no exotic host-only shared libs leak in.
5. **Smart Auto-Selection in `install.sh`**:
   - On `Linux x86_64`:
     - Respect `LEMMATA_CUDA=0` (force static `musl`) and `LEMMATA_CUDA=1` (require CUDA-12 binary).
     - Default `LEMMATA_CUDA=auto`: probe `command -v nvidia-smi` AND `ldconfig -p | grep -q 'libcudart\.so\.12'` (or `/usr/local/cuda-12*/lib64/libcudart.so.12`). If both succeed, download `lemmata-x86_64-unknown-linux-gnu-cuda12.tar.gz` and run a post-install `lemmata --version` check; if loading fails (e.g. missing driver/runtime), **automatically fall back** to `lemmata-x86_64-unknown-linux-musl.tar.gz` with a clear log note!

---

## 2. One-Command AWS GPU Bootstrap (`lemmata gpu setup` & `lemmata gpu doctor`)

### Current Friction on a Raw AWS GPU Box
A freshly launched EC2 GPU box (plain Ubuntu + NVIDIA driver, or AWS Deep Learning Base AMI) typically lacks:
- `uv` (needed for `train.py` and Parquet/Teacher bridges),
- `hf` / `huggingface-cli` (causing `lemmata download` and `lemmata dataset import --hf` to fail immediately!),
- Fast NVMe scratch configuration (`/opt/dlami/nvme` or `/mnt/nvme` for HF cache & checkpoints instead of filling a tiny 30 GB root EBS volume!),
- Verification that both Candle CUDA and PyTorch CUDA see the GPU cleanly.

### Implementation Plan
Add a focused `lemmata gpu` subcommand (`src/gpu.rs`, thin zero-crate wrapper):
1. **`lemmata gpu doctor [--json]`** (read-only diagnostics):
   - Detects `nvidia-smi` (GPU model, VRAM, driver version, CUDA version, GPU count, compute capability).
   - Checks whether the active `lemmata` binary has native Candle CUDA compiled in (`lemmata --device cuda` probe).
   - Checks `uv` availability & version, `hf`/`huggingface-cli`/`uvx` availability, `HF_TOKEN` / HF auth status, free disk space on `/` and detected NVMe mounts (`/opt/dlami/nvme`, `/mnt`, `/scratch`), and AWS EC2 instance metadata (instance type, Spot vs On-Demand).
   - Recommends optimal defaults for the detected GPU (e.g. `bf16` vs `fp16`/`fp32`, `cu126` vs `cu128`, safe micro-batch size for 16 GB T4 vs 24 GB L4/A10G vs 48 GB L40S vs 80 GB A100/H100).
2. **`lemmata gpu setup [--nvme-dir <PATH>] [--warm-uv] [--dry-run]`**:
   - Installs `uv` via official installer if missing (`~/.local/bin/uv`).
   - If NVMe scratch is mounted and writable, prints/writes a clean `.env.lemmata` (or exports guidance) pointing `HF_HOME`, `UV_CACHE_DIR`, and `LEMMATA_CACHE_DIR` onto NVMe so root EBS never fills up.
   - Optionally (`--warm-uv`, default on) runs a lightweight `uv run` pre-warm on `train.py`'s PEP 723 dependencies so the very first training run starts in seconds instead of waiting on PyTorch wheel downloads.
   - Runs a 3-second CUDA smoke check confirming both Candle CUDA and PyTorch CUDA allocate tensors on `cuda:0`.

---

## 3. Unified Hugging Face CLI + `uvx` Fallback

### Current Bug / Rough Edge
Both [`src/model/downloader.rs`](../../src/model/downloader.rs) (`Downloader::detect`) and [`src/engine/dataset.rs`](../../src/engine/dataset.rs) (`detect_hf_cli`) duplicate detection and bail if neither `hf` nor `huggingface-cli` is in `PATH`.

### Fix
1. Extract one shared helper `crate::model::downloader::HfCli::detect()` used by both `downloader.rs` and `dataset.rs`.
2. Detection order:
   1. `hf`
   2. `huggingface-cli`
   3. **`uvx --from huggingface_hub hf`** (zero global pip installs, never pollutes system/DLAMI conda environments!).
3. Also fix `train.py` base-model cache reuse: when `lemmata finetune run` runs on-box and the base checkpoint is already downloaded under `models/...`, pass `--local-base-dir` automatically so `train.py` doesn't re-download 1.7 GB weights into `~/.cache/huggingface`!

---

## 4. Direct On-Box Training (`lemmata finetune run`)

### Current Friction
Today users must run `lemmata finetune prepare ... --out runs/ft_v1`, then manually `cd runs/ft_v1/bundle && uv run train.py`, then manually run `lemmata finetune verify --artifact runs/ft_v1/artifacts --split-dir splits`.

### Implementation Plan
Add **`lemmata finetune run`** (`src/finetune/mod.rs` + `src/cli.rs`):
1. Accepts all `finetune prepare` flags plus execution flags: `--resume`, `--smoke-test`, `--merge-full`, `--eval-steps`, `--patience`, `--on-checkpoint-cmd`, `--auto-eval` (run `lemmata report` on `val.jsonl` immediately after training), `--s3-backup <s3://...>` (auto-sync resumable checkpoints & final artifacts on Spot interruption / completion).
2. Execution sequence:
   - Auto-detects `--cuda` (`cu126` vs `cu128` vs `cpu`) from `nvidia-smi` if not explicitly passed.
   - Calls `prepare_bundle()` (guaranteeing `test.jsonl` is never copied into `bundle/`).
   - Auto-resolves `--local-base-dir` if the checkpoint is already cached in `models/`.
   - Streams `uv run train.py` directly to stdout/stderr with clean signal forwarding (`SIGINT`/`SIGTERM` cleanly triggers `train.py`'s resumable checkpoint save!).
   - On exit code `0`, automatically runs 5-layer `verify_artifact()` against `--split-dir` and `--schema`, and prints the exact next-step `lemmata classify --adapter ...` / `lemmata experiment ...` commands (plus writes a ledger entry in Phase 4).
   - On exit code `75` (AWS Spot interruption), prints the exact `--resume` command and syncs `checkpoints/last` if `--s3-backup` is set.
3. Keep `finetune prepare`, `push`, `pull`, `verify`, `merge` 100% backwards-compatible for laptop↔GPU workflows.
4. Populate real NVIDIA driver version (`nvidia-smi --query-gpu=driver_version`) in `train.py`'s `training_manifest.json` (currently hardcoded `"n/a"` at `train.py:762`).

---

## 5. Verification Plan (`v0.1.2`)

- [ ] CI builds `lemmata-x86_64-unknown-linux-gnu-cuda12.tar.gz` cleanly inside `nvidia/cuda:12.6.3-devel-ubuntu22.04` and passes `ldd` hygiene check.
- [ ] Unit tests cover `DeviceChoice::Cuda`, `HfCli` `uvx` fallback, `gpu doctor --json` parsing, and `finetune run --smoke-test` end-to-end.
- [ ] Real AWS GPU smoke test on a `g6.xlarge` (NVIDIA L4, Ubuntu 22.04 DLAMI & plain Ubuntu 24.04):
  1. `curl -fsSL .../install.sh | sh` selects the CUDA-12 binary cleanly.
  2. `lemmata gpu setup` succeeds with zero manual apt/pip/conda steps.
  3. `lemmata download -c typed-decisions` succeeds via `hf` or `uvx`.
  4. `lemmata --device cuda bench -c typed-decisions` runs on L4 GPU and matches CPU logits within `1e-4`.
  5. `lemmata finetune run --split-dir ... --out runs/smoke` trains on L4, verifies artifact, and folds adapter on CUDA with zero errors.
- [ ] Tag `v0.1.2` and verify full Release workflow + `install.sh` on both macOS and AWS Linux GPU.
