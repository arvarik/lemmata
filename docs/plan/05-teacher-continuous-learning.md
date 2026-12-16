# Phase 5: Two-Tier Teacher-LLM Continuous Learning & Distillation (`v0.1.5`)

**Goal**: Implement a clean, safe, Vega/Laya-inspired **continuous learning loop via a Teacher LLM** directly inside `lemmata` — with zero HTTP/TLS crate bloat in `Cargo.toml` — where uncertain trajectories escalate to a Teacher LLM, pass a strict **"Bad Teacher" validation gate**, and update the System 1 student across two tiers (seconds-level probe refresh + GPU LoRA/DoRA soft+hard KL distillation) so deferral rate and $/1k correct labels drop round over round.

---

## 1. Architectural Philosophy (Zero-Crate-Bloat + Bad-Teacher Safety)

1. **Preserve `lemmata`'s security model & tiny binary**:
   - `Cargo.toml` stays free of `reqwest`/`tokio`/`rustls`/cloud SDKs.
   - Teacher execution uses a **zero-crate hybrid bridge**:
     - **`--teacher-cmd "<cmd>"`**: Pipes deferred/sampled items as JSONL to *any* user command (custom Python script, internal Luna/AAAJ harness, local CLI, or batch file) and reads structured teacher predictions from stdout JSONL.
     - **Embedded PEP 723 `uv` teacher runner (`src/teacher/templates/teacher.py`)**: Opt-in 1-command `--teacher <provider:model>` supporting:
       - `bedrock:<model-id>` (e.g., AWS Bedrock Claude via existing `AWS_PROFILE` / instance role)
       - `gemini:<model-id>` (Google Gemini API via `GEMINI_API_KEY`)
       - `anthropic:<model-id>` (Anthropic API via `ANTHROPIC_API_KEY`)
       - `openai:<model-id>` (OpenAI API via `OPENAI_API_KEY`)
       - `vllm:<base-url>|<model-id>` / `openai-compat:<url>|<model>` (local or private vLLM server — directly matching Nandakishor's `vllm_teacher` pattern, including **top-k logprobs** for exact soft-target distillation!)
   - `lemmata` stores zero credentials, makes zero network calls unless `lemmata teacher` is explicitly invoked, and logs every teacher call's token count + USD cost to the workspace budget ledger.

2. **"Bad Teacher" Safety Boundary**:
   - Blindly distilling from a teacher LLM causes silent drift when the teacher hallucinates, misunderstands schema rubric boundaries, or disagrees with ground truth.
   - Every teacher batch passes through an automated **Teacher Audit Gate** before touching student weights:
     1. **Schema & format validation**: Rejects out-of-domain labels, missing questions, malformed probabilities, or low teacher confidence (`--min-teacher-confidence`).
     2. **Calibration probe on held-out `val` slice (optional `--audit-val-sample N`)**: Evaluates the teacher on a tiny stratified sample of `val.jsonl` (default e.g. 25–50 items, cached per teacher+prompt hash) and reports teacher accuracy/kappa/cost — warning or failing (`--min-teacher-val-acc`) if the teacher itself underperforms!
     3. **Non-regression promotion gate**: Every Tier 1 probe update and Tier 2 GPU distillation round is evaluated on held-out `val.jsonl` (clean human/gold labels — NEVER teacher-generated labels!). If student `val` NLL or accuracy regresses beyond tolerance, the round is **rejected** and previous weights stay active!
     4. **Provenance tagging**: Every teacher-labeled record is tagged with `meta.label_source = "teacher:<provider>:<model>"`, `meta.teacher_round = k`, and `meta.teacher_confidence`, and hashed into `trained_inputs.sha256.bin` so teacher-labeled items can never leak into `test.jsonl`.

---

## 2. Smart Escalation Triggers (Selecting High-Value Items for the Teacher)

Instead of labeling random items with an expensive Teacher LLM, `lemmata teacher select` combines four signals already native to `lemmata` to pick the highest-information unlabeled trajectories:

| Signal | Existing Module | What It Catches |
|---|---|---|
| **Deferral Risk** (`1 - min_q max_c p_c`) | `src/engine/cascade.rs` (`defer`) | Items below certified System 1 accuracy threshold. |
| **Conformal Set Size** (`\|C(X)\| > 1` or `== 0`) | `src/engine/conformal.rs` (`conformal`) | Statistically ambiguous multi-candidate items & empty-set anomalies. |
| **Ensemble Disagreement** (Mutual Information in nats) | `src/engine/consensus.rs` (`ensemble`) | Epistemic uncertainty where diverse models confidently disagree. |
| **OOD Free-Energy & Centroid Distance** | `src/engine/ood.rs` (`OodDetector`, wired to CLI!) | Out-of-distribution trajectories shifted away from training embeddings. |

- Supports a hard per-round query budget (`--max-queries 200` and/or `--max-teacher-usd 5.00`), diversity deduplication via MinHash LSH (reusing `dataset.rs` so the teacher isn't paid twice for near-duplicate traces!), and strict exclusion of any item colliding with `val.jsonl`, `cal.jsonl`, or locked `test.jsonl`.

---

## 3. Teacher JSONL Contract (Hard Labels + Optional Soft Logits)

Both `--teacher-cmd` and the embedded `uv` teacher runner speak the same simple JSONL protocol:

- **Input (one line per escalated item)**:
  ```json
  {
    "id": "trace_00492",
    "state": "...",
    "schema": { "...": "..." },
    "system1_priors": { "q1": {"yes": 0.54, "no": 0.46} },
    "escalation_reasons": ["defer_risk=0.46", "conformal_set_size=2"]
  }
  ```
- **Output (one line per labeled item)**:
  ```json
  {
    "id": "trace_00492",
    "ground_truth": { "q1": "yes" },
    "teacher_probs": { "q1": {"yes": 0.91, "no": 0.09} },
    "teacher_confidence": { "q1": 0.91 },
    "rationale": "Turn 12 tool output shows unhandled 500 error before final claim.",
    "cost_usd": 0.0042,
    "latency_ms": 1420
  }
  ```
- `teacher_probs` and `teacher_confidence` are **optional**:
  - When present (e.g., from local vLLM/OpenAI logprobs or self-consistency sampling `--teacher-samples 3`), Tier 2 uses **hybrid soft-target KL + hard CE distillation**.
  - When absent (e.g., Anthropic/Bedrock/custom agent returning hard labels only), Tier 2 gracefully uses **confidence-weighted hard supervision** (down-weighting uncertain teacher outputs, up-weighting gold human labels via `--teacher-weight 0.7`).

---

## 4. Two-Tier Student Update Mechanics

### Tier 1 — Fast Inner Loop (Seconds-Level, CPU or CUDA)
Ideal for rapid iteration after every small batch (e.g. 25–200 teacher corrections) without launching full backprop:
1. **Extend [`src/engine/probe.rs`](../../src/engine/probe.rs) to all three Laya question types**:
   - `choice`: existing plain / residual / stacked L2-regularized softmax regression.
   - `noul`: binary logistic regression (plain / residual / stacked) with exact log-loss + Brier validation.
   - `score`: ordinal softmax / expected-value regression (plain / residual / stacked) with Gaussian soft-KL + RPS loss.
   - Support multi-question probe bundles (`probes/<run>.json` holding one fitted probe per question in the schema!) and sample weights (`gold_weight = 1.0`, `teacher_weight = w * conf`).
2. **Instant Refresh (`lemmata teacher refresh`)**:
   - Caches frozen encoder embeddings on disk (`runs/teacher/embeddings.safetensors`) so adding 50 new teacher labels only embeds the 50 new items (<1 s on CUDA!) and refits the multi-question probe + post-hoc temperatures (`cal.jsonl`) + certified `defer` policy in **<5 seconds**.
   - Checks `val.jsonl` non-regression gate before promoting the updated probe + deferral policy.

### Tier 2 — Deep Outer Loop (GPU LoRA/DoRA Soft+Hard Distillation)
When enough verified teacher labels accumulate (e.g. every 250–1,000 items or at the end of a fast inner cycle):
1. **Distillation loss in [`src/finetune/templates/train.py`](../../src/finetune/templates/train.py)**:
   - Reads optional `teacher_probs`, `teacher_confidence`, and `meta.label_source` per row in `train.jsonl`.
   - For rows with `teacher_probs`:
     $$\mathcal{L} = w_i \cdot \left[\alpha \cdot \mathcal{L}_{\text{task}}(z, y) + (1 - \alpha) \cdot T_d^2 \cdot \mathrm{KL}\!\left(\mathrm{softmax}(z / T_d)\,\|\,\mathrm{softmax}(\log p_{\text{teacher}} / T_d)\right)\right]$$
     (defaults: `distill_alpha = 0.5`, `distill_temp = 2.0`, `gold_weight = 1.0`, `teacher_weight = 0.7`, configurable via `--distill-alpha`, `--distill-temp`, `--teacher-weight`).
   - For rows without `teacher_probs`: falls back seamlessly to $w_i \cdot \mathcal{L}_{\text{task}}(z, y)$ where $w_i = \text{teacher\_weight} \times \text{confidence}_i$ (or `1.0` for gold rows).
   - Mixing gold + distilled data: keeps gold training rows intact and appends deduplicated, audit-passed teacher rows into `runs/teacher/round_k/train_merged.jsonl` (recording exact gold vs teacher row counts & SHA-256s in `training_manifest.json`).
2. **Re-calibrate & Re-fit Deferral**:
   - Post-training temperature scaling on clean `cal.jsonl`.
   - Re-fits certified `defer` policy (`CascadeRouter::fit`) at the target accuracy.
   - Verifies non-regression on clean `val.jsonl`, logs round `k` to `runs/ledger.jsonl`, and prints the round-over-round flywheel curve:

   | Round | Gold + Teacher Rows | Student Val Acc | Certified S1 Coverage (95% target) | Deferral Rate | Total $/1k Correct |
   |---|---|---|---|---|---|
   | `R0` (Base) | 500 + 0 | 78.2% | 42.0% | 58.0% | `$2.92` |
   | `R1` (Tier 1 Probe) | 500 + 150 | 83.4% | 59.5% | 40.5% | `$2.04` |
   | `R2` (Tier 2 DoRA Distill) | 500 + 500 | 89.1% | 79.0% | 21.0% | `$1.06` |
   | `R3` (Tier 2 + Ensemble) | 500 + 1000 | 92.4% | 89.5% | 10.5% | `$0.54` |

---

## 5. CLI Surface (`lemmata teacher`)

```bash
# 1. Select highest-uncertainty unlabeled trajectories (respecting budget & test-set exclusion)
lemmata teacher select \
  --unlabeled pool/unlabeled_traces.jsonl \
  --split-dir splits \
  --schema schema/questions.json \
  -c typed-decisions --adapter runs/ft_v1/artifacts \
  --policy runs/ft_v1/defer_policy.json \
  --max-queries 250 \
  --output runs/teacher/r1_queue.jsonl

# 2. Label escalated items via built-in uv runner OR any custom harness
lemmata teacher label \
  --queue runs/teacher/r1_queue.jsonl \
  --schema schema/questions.json \
  --teacher bedrock:anthropic.claude-sonnet-4-5 \
  --max-teacher-usd 5.00 \
  --audit-val splits/val.jsonl --audit-val-sample 30 \
  --output runs/teacher/r1_labeled.jsonl

#    ...or plug in a custom AAAJ / Luna script via stdin/stdout JSONL:
lemmata teacher label \
  --queue runs/teacher/r1_queue.jsonl \
  --schema schema/questions.json \
  --teacher-cmd "python3 scripts/my_aaaj_teacher.py" \
  --output runs/teacher/r1_labeled.jsonl

# 3. Tier 1 fast refresh (seconds) OR full orchestrated continuous-learning round (select -> label -> audit -> train -> verify -> ledger)
lemmata teacher round \
  --unlabeled pool/unlabeled_traces.jsonl \
  --split-dir splits \
  --schema schema/questions.json \
  -c typed-decisions \
  --teacher vllm:http://localhost:8000/v1|Qwen/Qwen3-32B \
  --tier both \
  --rounds 3 \
  --max-queries-per-round 250 \
  --max-teacher-usd 15.00 \
  --out runs/teacher_flywheel
```

Also wire the existing `OodDetector` (`src/engine/ood.rs`) cleanly into `lemmata ood fit/score` (thin CLI exposure) so both `teacher select` and standalone users can inspect OOD shifts directly.

---

## 6. Verification Plan (`v0.1.5`)

- [ ] Unit tests for `Probe` across `choice`, `score`, and `noul` + multi-question probe bundle serialization + sample weighting.
- [ ] Unit tests for `teacher select` verifying: MinHash deduplication, hard exclusion of `val`/`cal`/`test` states, combined deferral/conformal/MI/OOD ranking, and `--max-queries` cap.
- [ ] Unit tests for `--teacher-cmd` JSONL protocol + Bad-Teacher Audit Gate (rejecting OOV labels, low-confidence rows, and rejecting a poisoned round that degrades `val.jsonl`).
- [ ] PyTorch smoke test (`train.py --smoke-test --cpu`) verifying hybrid soft+hard KL distillation loss (`teacher_probs` present) AND confidence-weighted hard fallback (`teacher_probs` absent).
- [ ] End-to-end mock-teacher multi-round flywheel test confirming round-over-round `runs/ledger.jsonl` logging, provenance hashing into `trained_inputs.sha256.bin`, and zero `Cargo.toml` HTTP/TLS crate additions (`cargo audit --deny warnings` stays green).
- [ ] Tag `v0.1.5` and update `README.md` + `CHANGELOG.md`.
