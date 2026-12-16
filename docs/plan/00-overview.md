# Lemmata Plan: Release Hardening, AWS Raw-GPU Hill-Climbing, and Teacher Continuous Learning

This folder captures the end-to-end engineering plan for evolving `lemmata` from a local/laptop-first System 1 CLI (`v0.1.0`) into a rock-solid, zero-friction **AWS raw-GPU decision-model workbench** built for rapid experimentation, hill-climbing, and teacher-LLM continuous learning.

---

## 1. Context & Motivation

### Immediate Repo Health Goals
1. **Fix broken releases & installer**: `install.sh` currently 404s on every platform due to a checksum filename mismatch (`lemmata-<target>.tar.gz.sha256` vs uploaded `lemmata-<target>.sha256`), downloads glibc-coupled Linux binaries that break on Ubuntu 22.04 / AL2023 AWS GPU instances, and `v0.1.0` failed on a dead `crates.io` publish job (`lemmata` is owned by an unrelated crate). PR #36 and PR #37 (`dataset`, `finetune`, `experiment`) have never been released.
2. **Turn the GitHub Security Audit badge green**: `.github/workflows/audit.yml` (`cargo audit --deny warnings`) fails on yanked transitive crate `pin-project-lite 0.2.17` (pulled via `tracing` → `candle-*`).
3. **Full audited dependency refresh**: Update all Rust crates (including Dependabot PR #42's 6 bumps, `tokenizers 0.23.2 → 1.0.0`, and lockfile updates), refresh MSRV if needed (`zip 9.9.0` wants Rust `1.89`), and refresh + audit the Python CUDA training stack pinned in `src/finetune/templates/train.py`.

### Strategic Goal: Judgment Kaggle & Raw-GPU Decision-Model Hill-Climbing
We are running an internal friendly competition ("Judgment Kaggle") to build the best **cost + accuracy + latency** trajectory decision model over a shared, strictly held-out, zero-customer-data test set (aligned with typed `choice`, `score` [ordinal], and `noul` [yes/no] questions over **full multi-turn agent trajectories** plus evidence attribution):

- **Core objective**: Minimize **cost per correct label** (and latency) while maximizing accuracy/calibration — making small, specialized System 1 encoders ($1–$10 fine-tuning runs on a single AWS L4/A10G GPU) + calibrated System 2 escalation a competitive, disciplined approach.
- **Zero-friction raw AWS GPU UX**: Anyone on the team should be able to SSH into a fresh AWS GPU EC2 (`g6.xlarge` L4, `g5.xlarge` A10G, `g6e.xlarge` L40S, `p4d`/`p5`), run one install + bootstrap command, and load, fine-tune, calibrate, ensemble, evaluate, and hill-climb decision models directly on the GPU without fighting CUDA toolkits, glibc versions, conda environments, or manual rsync dances.
- **Continuous learning via a Teacher LLM**: Inspired by Nandakishor M.'s Vega/Laya continuous-learning architecture (`Learner` + `Escalator` + teacher model + bad-teacher safety auditing), uncertain trajectories escalate to a Teacher LLM (API, local vLLM, or custom AAAJ/Luna harness), teacher outputs are validated against a clean held-out `val` gate, and the student continuously improves via a **two-tier loop** (fast seconds-level probe/calibration updates + deep GPU LoRA/DoRA soft+hard KL distillation rounds) so deferral rate and $/1k labels drop every round.

---

## 2. Settled Design Decisions

Every major architectural fork was resolved upfront before planning:

| Area | Decision | Rationale |
|---|---|---|
| **Model Scope** | **Encoder-first + arbitrary HF encoders** (current 8 checkpoints + custom ModernBERT/mmBERT, DeBERTa-v2/v3, EuroBERT, NeoBERT, and Laya-compatible checkpoints up to 8k context) | 100% native Candle inference parity, deterministic structured outputs, $1–$10 fine-tune cost on a single L4/A10G. |
| **AWS GPU Workflow** | **Direct-on-GPU-box first, laptop/S3 sync optional** | Teammates SSH straight into a fresh AWS EC2 GPU; one-command install + `lemmata gpu setup` + `lemmata finetune run` removes manual orchestration while keeping `push`/`pull` intact. |
| **Linux CUDA Inference** | **Native Candle `cuda` Cargo feature + prebuilt Linux CUDA-12 binary** (compiled in Ubuntu 22.04 CUDA-12 CI container) alongside universal static `musl` CPU fallback | Prevents 4-vCPU bottlenecks on `g6.xlarge` during eval/hill-climbing; Ubuntu 22.04 glibc 2.35 runs across DLAMI, Ubuntu 22/24, and AL2023; `install.sh` auto-detects NVIDIA GPU + CUDA 12 runtime. |
| **Teacher LLM Bridge** | **Zero-crate-bloat hybrid**: pluggable `--teacher-cmd` JSONL pipe + embedded PEP 723 `uv` teacher runner (Bedrock, Gemini, Anthropic, OpenAI, local vLLM) | Preserves `Cargo.toml`'s 14-crate footprint, tiny 3 MB static binary, and minimal `cargo audit` surface while enabling 1-command teacher calls and custom AAAJ/Luna harnesses. |
| **Continuous Learning** | **Two-tier loop** (fast `choice`/`score`/`noul` probe+calibration refresh + deep GPU LoRA/DoRA hybrid hard+soft KL distillation) gated by **bad-teacher validation** against held-out `val` | Gives instant feedback between GPU runs and measurable accuracy/deferral/cost gains per round without inheriting teacher hallucinations. |
| **Trajectories & Evidence** | **Long-context training/inference parity** (`max_len` up to 8192, `head-tail` & `sliding-window` MIL pooling in both `train.py` & Candle, gradient checkpointing) + pluggable `--preprocessor` hook + built-in turn serializer + **zero-overhead turn/chunk evidence attribution** | Avoids prefix truncation on long multi-turn traces and gives competitors full freedom over preprocessing without adding a fragile extractive span head. |
| **Hill-Climbing & Scoreboard** | **Workspace-driven**: `lemmata gpu setup` → `lemmata finetune run` → `lemmata climb`/`sweep` (strictly optimizing on `val`/`cal` with cryptographic locked-`test` guard) + adapter-capable `ensemble` + append-only `runs/ledger.jsonl` scoreboard | Tracks Accuracy, Macro-F1, ECE, p95 latency, deferral rate, and **$/1k correct labels** across every run with zero test-set contamination. |
| **Deps & Audit Policy** | **Full audited upgrade** (`tokenizers 1.0` if parity passes, MSRV bump `1.88 → 1.89+` if needed, refreshed `train.py` CUDA-12 Python deps) + strict `cargo audit --deny warnings` on PRs & `main` | Keeps dependencies current and prevents red badges from drifting silently. |
| **Release Channels** | **Drop dead `crates.io` job**, keep distroless CPU GHCR image, ship static `musl` (x86_64 + arm64) + `x86_64-unknown-linux-gnu-cuda12` + macOS tarballs, add CI smoke test for `install.sh` | Eliminates broken release jobs and guarantees `curl .../install.sh \| sh` is CI-tested before every tag. |
| **Release Phasing** | **Incremental PRs & patch releases**: `v0.1.1` (Phase 1), `v0.1.2` (Phase 2), `v0.1.3+` (Phases 3–5) | Fixes release + Security Audit immediately without blocking on multi-week features. |

---

## 3. Target End-to-End Architecture

```mermaid
flowchart TD
    Install["install.sh (auto CUDA-12 or static musl)"] --> Setup["lemmata gpu setup (uv + hf/uvx + CUDA check)"]
    Setup --> Prep["Data & Preprocessor (dataset import/split/verify + --preprocessor)"]
    Prep --> SplitGuard["Locked Splits: train / val / cal | LOCKED test.jsonl"]

    SplitGuard --> FastLoop["Tier 1 Continuous Loop: Fast Probes (choice/score/noul) + Calibrate"]
    SplitGuard --> DeepLoop["Tier 2 Deep Loop: lemmata finetune run (8k, head-tail/MIL, LoRA/DoRA, KL Distill)"]
    SplitGuard --> Climb["lemmata climb / sweep (val+cal only)"]

    DeepLoop --> Cand["Native Candle CUDA Inference + Adapter Folding + Ensemble"]
    FastLoop --> Cand
    Climb --> Cand

    Cand --> Defer["Escalation Gate: defer risk + conformal |C|>1 + MI + OOD"]
    Defer -->|"Confident (System 1)"| Output["Typed Decision + Turn/Chunk Evidence"]
    Defer -->|"Uncertain (System 2)"| Teacher["Teacher Bridge (--teacher-cmd or uv Bedrock/Gemini/Claude/OpenAI/vLLM)"]
    Teacher --> Audit["Bad-Teacher Audit Gate (held-out val check)"]
    Audit -->|"Pass"| SplitGuard

    Cand --> Ledger["runs/ledger.jsonl + Competition Scoreboard (Acc, F1, ECE, p95, Defer%, $/1k)"]
    Ledger -.->|"Final Blind Check Only"| TestEval["lemmata experiment (locked test.jsonl + 5-layer anti-leakage)"]
```

---

## 4. Document Map & Delivery Phases

Each phase ships as focused PR(s) with local + CI verification and a patch release (`vX.X.X`):

| File | Phase | Target Release | Scope |
|---|---|---|---|
| [01-release-security-deps.md](./01-release-security-deps.md) | **Phase 1** | `v0.1.1` | Fix `install.sh` + `release.yml`, add `install.sh` CI smoke test, turn Security Audit green, full audited Rust + Python dependency upgrades, update `CHANGELOG.md`. |
| [02-aws-gpu-and-cuda.md](./02-aws-gpu-and-cuda.md) | **Phase 2** | `v0.1.2` | Native Candle CUDA backend + prebuilt Linux CUDA-12 binary, `install.sh` GPU auto-detect, `lemmata gpu setup`, `uvx` HF fallback, `lemmata finetune run` on-box runner, AWS Spot/NVMe ergonomics. |
| [03-long-context-and-encoders.md](./03-long-context-and-encoders.md) | **Phase 3** | `v0.1.3` | Arbitrary HF encoders, configurable `max_len` up to 8192 across `train.py` & Candle, `head-tail`/`sliding-window` MIL training parity, gradient checkpointing, class-weighted loss, batched MLM, `--preprocessor` + trajectory serializer, turn/chunk evidence attribution. |
| [04-hill-climbing-and-scoreboard.md](./04-hill-climbing-and-scoreboard.md) | **Phase 4** | `v0.1.4` | `lemmata climb` / `sweep`, append-only `runs/ledger.jsonl`, adapter-capable `ConsensusEngine` (`ensemble`), competition scoreboard (`$/1k correct labels`, accuracy, F1, ECE, latency, deferral), strict locked-test guardrails. |
| [05-teacher-continuous-learning.md](./05-teacher-continuous-learning.md) | **Phase 5** | `v0.1.5` | Hybrid Teacher LLM bridge (`--teacher-cmd` + embedded `uv` runner), escalation triggers (`defer` + conformal + MI + `OodDetector`), bad-teacher validation gate, Tier 1 `choice`/`score`/`noul` probe refresh, Tier 2 GPU soft+hard KL distillation, round-over-round metrics. |

---

## 5. Explicit Non-Goals

- **No training-data sourcing/scraping**: Competitors bring their own training corpora; `lemmata` enforces leakage-safe splitting, verification, and locked test guards.
- **No causal LLM fine-tuning engine (4B–9B generative models)**: Out of scope for `lemmata`'s native Candle runtime. Competitors wishing to use a causal LLM as a **teacher** or **System 2 fallback** can plug it in via `--teacher-cmd` or the OpenAI-compatible/vLLM teacher bridge.
- **No extractive start/end token QA head**: Evidence attribution is delivered at zero extra inference cost via turn/chunk-level scores (plus existing contrastive `explain`), keeping model schemas and heads clean.
- **No cloud infrastructure provisioning (Terraform/CDK/EC2 launcher)**: Teammates spin up any raw AWS GPU box (console, CLI, or Spot request) and run `install.sh` + `lemmata gpu setup`.
- **No HTTP/TLS/cloud SDK crates in `Cargo.toml`**: Keep the Rust binary lean (~3–5 MB), fast to compile, and low-surface for `cargo audit`.
