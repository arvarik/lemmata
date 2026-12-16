# Phase 4: Workspace-Driven Hill-Climbing, Adapter Ensembles, and Competition Scoreboard (`v0.1.4`)

**Goal**: Turn an AWS raw GPU box into a disciplined, repeatable **hill-climbing engine** for the Judgment Kaggle decision-model competition — with declarative sweeps, an append-only experiment ledger, adapter-capable ensembles, a unified **cost + latency + accuracy** scoreboard, and ironclad protection against overfitting the locked test set.

---

## 1. Current Gaps for Systematic Hill-Climbing

1. **No run ledger or history**: Each `finetune` / `experiment` / `report` run writes isolated files; comparing 15 iterations across backbones, LoRA ranks, `max_len`, chunking strategies, preprocessors, and cascades requires manual spreadsheets.
2. **No automated sweep / hill-climbing runner**: Trying 3 checkpoints × 2 chunk strategies × 2 methods (`lora`/`dora`) × class weights means hand-writing bash loops and manually tracking best `val` NLL / F1 / cost.
3. **`lemmata ensemble` lacks adapter & custom-dir support**: [`ConsensusEngine`](../../src/engine/consensus.rs) currently stores `Vec<Checkpoint>` instead of `Vec<ModelSpec>`, so you cannot ensemble two fine-tuned adapters (e.g., `typed-decisions+runs/ft_laya/artifacts,deberta-v3+runs/ft_deb/artifacts`) — one of the single highest-leverage Kaggle techniques!
4. **No unified competition metric ($/1k correct labels)**: Today `report` shows accuracy/F1/ECE/latency, `defer` shows deferral cost per 1,000, and `experiment` compares pairs — but there is no single normalized scoreboard combining **Accuracy, Macro-F1, Score MAE/RPS, ECE, p95 Latency, Deferral Rate, and Total $/1k Correct Labels** (System 1 GPU/CPU inference cost + System 2 escalation cost).

---

## 2. Adapter-Capable Ensembles (`src/engine/consensus.rs`)

Upgrade `ConsensusEngine` from `Vec<Checkpoint>` to `Vec<ModelSpec>`:
1. `lemmata ensemble --checkpoints typed-decisions+runs/ft1/artifacts,deberta-v3+runs/ft2/artifacts,eurobert+runs/ft3/artifacts --fit-weights splits/cal.jsonl --export-ensemble runs/ens_v1.json`.
2. Automatically loads each member's saved `lemmata_calibration.json` (temperature + label bias) before pooling, and supports `--chunk-strategy` and `--max-len` per member (from each member's `training_manifest.json`).
3. Allow passing `--ensemble runs/ens_v1.json` anywhere a candidate is accepted (`classify`, `test`, `report`, `defer fit/run`, `experiment`, and the `climb` scoreboard) — unlocking diverse fine-tuned encoder ensembles + calibrated System 2 deferral!

---

## 3. Append-Only Experiment Ledger (`runs/ledger.jsonl`)

Every completed `finetune run`, `probe fit`, `ensemble`, `defer fit`, `teacher round`, and `climb` candidate appends a structured JSON record to `<workspace>/runs/ledger.jsonl` (lock-safe atomic append):

```json
{
  "run_id": "climb_20261218_004_typed_dora_4k",
  "timestamp_utc": "2026-12-18T19:14:22Z",
  "parent_run_id": "climb_20261218_001_typed_base",
  "kind": "finetune",
  "model_spec": "typed-decisions+runs/004/artifacts",
  "config": {
    "method": "dora", "rank": 16, "max_len": 4096,
    "chunk_strategy": "head-tail", "class_weights": "auto",
    "preprocessor_sha256": "a1b2c3...", "teacher_round": 0
  },
  "split_eval": "val",
  "split_sha256": "9f8e7d...",
  "metrics": {
    "accuracy": 0.874,
    "macro_f1": 0.851,
    "nll": 0.342,
    "ece": 0.024,
    "aurc": 0.041,
    "p50_ms": 18.4,
    "p95_ms": 27.1
  },
  "cascade": {
    "target_accuracy": 0.95,
    "coverage_s1": 0.812,
    "deferral_rate": 0.188,
    "system1_cost_per_1k_usd": 0.004,
    "system2_cost_per_1k_usd": 0.940,
    "total_cost_per_1k_usd": 0.944,
    "cost_per_1k_correct_usd": 0.994
  },
  "training": {
    "gpu_name": "NVIDIA L4",
    "wall_secs": 142.5,
    "estimated_train_cost_usd": 0.032
  },
  "artifact_dir": "runs/004/artifacts",
  "locked_test_verified_clean": true
}
```

### Cost Accounting Model (Transparent & Configurable)
Because the competition grades **cost + accuracy + latency**, `lemmata` computes costs transparently from explicit, user-configurable rates (defaulting to current AWS On-Demand GPU rates):
- **`system1_cost_per_1k_usd`**: `(avg_latency_secs * gpu_hourly_rate_usd / 3600.0) * 1000.0` (e.g., `g6.xlarge` L4 at `$0.805/hr` → 20 ms/item = **`$0.0045` per 1,000 items**!).
- **`system2_cost_per_1k_usd`**: `deferral_rate * 1000.0 * system2_cost_per_call_usd`.
- **`cost_per_1k_correct_usd`**: `(system1_cost_per_1k_usd + system2_cost_per_1k_usd) / effective_accuracy` (where `effective_accuracy` combines kept System 1 accuracy + assumed/measured System 2 accuracy on deferred items).
- **`training_cost_usd`**: `(wall_secs / 3600.0) * gpu_hourly_rate_usd` — keeping a running budget tracker per workspace so nobody accidentally burns runaway GPU spend!

---

## 4. Workspace-Driven Hill-Climbing (`lemmata climb` / `lemmata sweep`)

### Strict Anti-Leakage Discipline (Kaggle Rule #1)
- `lemmata climb` **HARD-REFUSES** to accept `test.jsonl` as its optimization split!
- All hyperparameter sweeps, checkpoint comparisons, calibration fits, ensemble weight fits, and deferral threshold fits operate strictly on **`train.jsonl` + `val.jsonl` + `cal.jsonl`** (verified via `dataset_manifest.json` and `trained_inputs.sha256.bin`).
- Only when the user explicitly runs **`lemmata climb finalize --test splits/test.jsonl`** (or `lemmata experiment --split-dir splits --candidate <winner>`) is the locked test set evaluated — logging a one-time stamped final evaluation report with full McNemar mid-p, BCa bootstrap 95% CIs, and 5-layer zero-leakage provenance proof!

### CLI Surface (`src/engine/climb.rs` + `src/cli.rs`)

1. **`lemmata climb init --split-dir splits --schema schema/questions.json [--out climb.toml|json]`**:
   - Generates a starter declarative hill-climbing plan (JSON/TOML) tailored to the dataset size, token-length p95 from `dataset verify`, and detected GPU VRAM:
     - **Stage 0 (Zero-shot & Probe baselines)**: Evaluates installed candidate encoders + fast residual/stacked probes on `val` (minutes, ~$0.01) to establish the floor.
     - **Stage 1 (Backbone × Context sweep)**: Fine-tunes top candidate encoders (`typed-decisions`, `deberta-v3`, `modernbert-nli`, `eurobert`, or custom `hf:...`) across `max_len` / `chunk_strategy` (`head-tail`, `sliding-window`) and `class_weights`.
     - **Stage 2 (Recipe refinement on top-K winners)**: Sweeps `dora` vs `lora` vs `full`, rank (`8/16/32`), LR, `rdrop_alpha`, and preprocessor variants.
     - **Stage 3 (Calibration, Ensembling & Cascade Pareto)**: Auto-fits post-hoc temperatures (`cal.jsonl`), fits diverse top-2/top-3 adapter ensembles (`ensemble --fit-weights`), and fits certified `defer` policies across target accuracy tiers (`0.90`, `0.95`, `0.98`) to trace the exact **Accuracy vs $/1k Correct Labels** Pareto frontier!

2. **`lemmata climb run --plan climb.json [--budget-usd 10.0] [--max-hours 2.0] [--resume]`**:
   - Executes each stage sequentially on the GPU, skipping already-completed runs recorded in `runs/ledger.jsonl` (fully Spot-resumable!).
   - Enforces hard `--budget-usd` and `--max-hours` caps (stops cleanly before launching a run that would exceed budget).
   - Evaluates each candidate on `val.jsonl` + `cal.jsonl` using Candle CUDA, updates `runs/ledger.jsonl`, and prints the live delta vs current champion after every run!

3. **`lemmata climb board [--ledger runs/ledger.jsonl] [--sort accuracy|macro_f1|cost_per_1k_correct|nll|ece] [--pareto] [--format table|md|json]`**:
   - Renders a crisp leaderboard table (plus optional Pareto-optimal frontier filter showing the best models at each accuracy/cost/latency operating point) and error-slice breakdown (`--slice-by`) of the current champion's top failure modes so you know what to fix next (data, preprocessor, context length, or teacher round!).

4. **`lemmata climb diff <run_a> <run_b>`**:
   - Runs paired flip analysis on `val.jsonl` (McNemar, BCa CI, per-question & per-slice deltas, top newly fixed vs newly regressed items) so every hill-climbing step is backed by statistical evidence, not noise.

---

## 5. Verification Plan (`v0.1.4`)

- [ ] Unit + integration tests for `ConsensusEngine` with `base+adapter` and merged checkpoint `ModelSpec`s (`--fit-weights` + `--export-ensemble`).
- [ ] Unit tests verifying `lemmata climb` **rejects** any config where `val_file` hash equals `dataset_manifest.json`'s `test` SHA-256 (zero test-set hill-climbing).
- [ ] Tests verifying `runs/ledger.jsonl` resume idempotency, `--budget-usd` cutoff, Pareto frontier ranking, and cost-per-1k-correct calculations.
- [ ] End-to-end AWS L4 run of a 4-candidate `lemmata climb run` (baseline → 2 fine-tuned adapters → calibrated ensemble + deferral Pareto) confirming total wall time, dollar budget accounting, and `climb board --pareto` Markdown export.
- [ ] Full CI + `cargo audit --deny warnings` pass; tag `v0.1.4`.
