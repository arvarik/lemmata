# Evaluation, Calibration, Uncertainty, and Safety

Detailed reference for `classify`, `cache`, `explain`, `eval`, `compare`, `bench`, `calibrate`, `probe`, `ensemble`, `conformal`, `defer`, `ood`, and `attest`.

## Classification, Caching, and Explainability

### Classify (`lemmata classify`)

Reads inline text, a file (`--file`), a directory (`--data-dir`), or `--stdin` (JSONL or plain text lines). Pass `--schema` for multi-question schemas or `--labels` for a quick choice question:

```bash
lemmata classify "Hi, we were billed twice for invoice #4411" --labels "billing,technical,sales,other"
lemmata classify --file data/customer_support.jsonl --schema schema/questions.json --format csv --output results.csv
lemmata classify --data-dir data --extensions jsonl,csv --schema schema/questions.json

# Stream JSONL from stdin
echo '{"text": "Production database crashed with OOM"}' | \
  lemmata classify --stdin --labels "billing,technical,sales,other" --format jsonl

# Emit only uncertain items (normalized entropy >= threshold) or abstentions
lemmata classify --file data/customer_support.jsonl --schema schema/questions.json --escalate-only --escalate-threshold 0.60

# Multi-label sigmoid scoring
lemmata classify --text "Server crash, and please refund the invoice" --schema schema/questions.json \
  --multi-label --multi-label-threshold 0.40
```

### Decision Cache (`--cache`, `lemmata cache`)

`--cache` on `classify` or `taxonomy run` stores decisions under `~/.cache/lemmata` (or `$LEMMATA_CACHE_DIR`), keyed by exact text, schema, `lemmata` version, backend/device, weights fingerprint, saved calibration, probe, and trajectory/preprocessor settings:

```bash
lemmata classify --file data/customer_support.jsonl --schema schema/questions.json --cache --cache-stats
lemmata cache stats
lemmata cache clear
```

### Contrastive Explanations (`lemmata explain`)

Runs leave-one-out token margin ablation to show which tokens pushed the model toward the chosen label and away from the contrast label (auto-detects top-1 vs top-2 when `--target`/`--contrast` are omitted):

```bash
lemmata explain \
  --text "We were billed twice on invoice #4411. Please refund immediately." \
  --schema schema/questions.json \
  --target billing \
  --contrast technical
```

## Evaluation, Comparison, and Benchmarking

### Evaluate (`lemmata eval`)

Computes accuracy, macro-F1, NLL, ECE, Brier score, AURC (risk-coverage area), per-label metrics, and optional diagnostic slices. Outputs frameless tables, Markdown, CSV, JSON, compact logs, or standalone offline HTML reports (`--html-out`, plus `--html-examples` to include up to 500 most-confident mistakes):

- **Confidence intervals:** the terminal table and HTML report display 95% cluster-bootstrap intervals (`accuracy_ci95`, 1,000 resamples, seed 42, clustered by `metadata.leakage_group_id`), while `--json` also includes `accuracy_wilson95`.
- **Ordinal `score` questions:** `ece` is reported as `null` (`-` in tables) and `reliability` is empty because ordinal scores evaluate error via `score_mae` and `nll` rather than top-class calibration bins.
- **Slices (`--slice-by`):** `auto` splits on item ID prefixes (before `_` or `-`), `prefix` groups by ID prefix, `length` buckets inputs by estimated token count (`<=128t`, `129-512t`, `513-1024t`, `>1024t`), `script` groups by dominant Unicode script, and `field:<name>` slices by `metadata.<name>`.

```bash
lemmata eval --file data/customer_support.jsonl --schema schema/questions.json
lemmata eval --file data/customer_support.jsonl --schema schema/questions.json --html-out runs/eval.html
lemmata eval --file data/customer_support.jsonl --schema schema/questions.json --slice-by length --iterations 3

# CI quality gates and saved baseline regression checks
lemmata eval --file data/customer_support.jsonl --schema schema/questions.json \
  --min-accuracy 0.60 --save-baseline runs/baseline.json
lemmata eval --file data/customer_support.jsonl --schema schema/questions.json \
  --baseline runs/baseline.json --max-regression 0.02
```

### Compare Models (`lemmata compare`)

Runs either a head-to-head Model Arena or a `--paired` significance test on the locked test split (refusing any model trained on a test row):

```bash
# Head-to-head Model Arena
lemmata compare -c english,english+runs/ft_v1/artifacts --file splits/test.jsonl --schema schema/questions.json

# Paired significance test with Holm correction and cluster bootstrap CIs
lemmata compare --paired \
  --base english \
  --candidate runs/ft_v1/artifacts \
  --split-dir splits \
  --schema schema/questions.json \
  --fail-on-regression \
  --html-out runs/ft_v1/compare.html
```

Verdicts: `PROMOTE`, `PROMOTE_WITH_CALIBRATION`, `INCONCLUSIVE`, or `REGRESSED`.
- `PROMOTE` requires a statistically significant answer improvement (accuracy, macro-F1, multi-label F1, or score MAE) over at least `--min-eval-units` (default 20) items or leakage groups after Holm correction across metrics and candidates.
- Pass all candidates in one `--paired` invocation so the multiple-testing correction covers every comparison.
- When only NLL improves, the verdict stays `INCONCLUSIVE` unless `--allow-calibration-only-promote` is set.

### Benchmark Speed (`lemmata bench`)

Measures single-item latency (`p50`/`p95`) or batched throughput (`--mode batched`) alongside peak memory:

```bash
lemmata bench --file data/customer_support.jsonl --schema schema/questions.json --iterations 50 --warmup 5
lemmata --gpu-batch 16 bench --mode batched --file data/customer_support.jsonl --schema schema/questions.json --json
```

## Calibration (`lemmata calibrate`)

Fits one temperature in `[0.5, 5.0]` per question type and option-count bucket (`choice:2`, `choice:3-5`, `choice:6-10`, `choice:11+`, `score:3-5`, `noul:2`) optimizing `--loss nll|ece|brier`. Buckets below `--min-bucket-samples` (default 30) keep their existing temperature. Supports `--chunk-strategy` and refuses training-set rows of a fine-tuned model (pass `cal.jsonl` or `val.jsonl`).

```bash
lemmata calibrate \
  --file data/system1_golden_benchmark.jsonl \
  --schema schema/system1_benchmark_questions.json \
  --min-bucket-samples 20 \
  --export-config config/laya_calibrated.json

lemmata classify --file data/customer_support.jsonl --schema schema/questions.json --config config/laya_calibrated.json

# Persist temperatures to the model directory so later commands apply them automatically
lemmata calibrate -c deberta-v3 --file splits/cal.jsonl --schema schema/questions.json --persist-to-model

# Also fit per-label prior bias (vector scaling, Guo et al. 2017)
lemmata calibrate -c eurobert --file splits/cal.jsonl --schema schema/questions.json \
  --fit-label-bias --export-config config/eurobert_bias.json
```

### Zero-Shot vs `--fit-label-bias` Accuracy (fitted on 500 items; 600 for multilingual sentiment)

| Checkpoint | AG News | SST-2 | Banking77 | Multilingual sentiment |
|---|---|---|---|---|
| `english` | 92.3% -> 92.4% | 88.9% -> 91.3% | 58.3% -> 60.1% | 47.6% -> 51.6% |
| `multilingual` | 92.6% -> 92.6% | 82.2% -> 84.3% | 54.0% -> 55.2% | 49.9% -> 55.0% |
| `typed-decisions` | 92.5% -> 93.0% | 88.9% -> 92.1% | 57.1% -> 60.2% | 48.9% -> 49.3% |
| `modernbert-zeroshot` | 87.4% -> 88.0% | 94.7% -> 95.0% | 70.5% -> 73.6% | 47.6% -> 49.9% |
| `modernbert-nli` | 89.8% -> 89.9% | 96.0% -> 96.2% | 71.0% -> 74.3% | 48.4% -> 55.1% |
| `deberta-v3` | 89.3% -> 90.1% | 95.2% -> 95.3% | 67.8% -> 72.5% | 61.2% -> 61.3% |
| `eurobert` | 65.8% -> 71.3% | 78.7% -> 78.7% | 34.3% -> 39.8% | 46.4% -> 41.9% |
| `neobert` | 62.1% -> 76.5% | 78.9% -> 85.3% | 42.8% -> 47.7% | 37.9% -> 40.9% |

## Frozen-Embedding Linear Probes (`lemmata probe`)

`lemmata probe fit` trains lightweight regularized probes (`plain`, `residual`, and `stacked`, selecting the best on a held-out 20% fold) on mean-pooled final hidden states for every `choice`, `noul`, and `score` question (requiring real weights; multi-label choices are not probed):

```bash
lemmata probe fit -c eurobert --data data/train.jsonl --schema schema/questions.json \
  --embedding-cache runs/embeddings.safetensors --output probes/eurobert.json
lemmata classify -c eurobert --probe probes/eurobert.json --file data/customer_support.jsonl --schema schema/questions.json

# Refit on gold + teacher rows, calibrate on cal, and promote only if val passes the gate
lemmata probe refresh --split-dir splits --schema schema/questions.json \
  --teacher-data teacher/round1.jsonl --embedding-cache runs/embeddings.safetensors \
  --target-accuracy 0.90 --out runs/tier1
```

### Zero-Shot / Label Bias / Probe Accuracy (%) (500 train items; 600 multilingual)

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

## Ensembles (`lemmata ensemble`)

Pools multiple models via weighted probability averaging and reports mutual information (in nats) to flag model disagreement. Without `-c`, defaults to installed checkpoints among `english`, `deberta-v3`, and `modernbert-zeroshot`.

```bash
lemmata ensemble --file data/customer_support.jsonl --schema schema/questions.json

# Fit log-loss optimal weights on cal and export an ensemble file
lemmata ensemble -c english,deberta-v3 -s schema/questions.json \
  --fit-weights splits/cal.jsonl --export-ensemble runs/ens.json

# Use --ensemble anywhere a single model is accepted
lemmata classify --ensemble runs/ens.json --file data/customer_support.jsonl --schema schema/questions.json
```

Saved ensemble files record weight/adapter fingerprints and fit-split hashes so stale members or in-sample leakage are refused automatically.

## Conformal Prediction Sets (`lemmata conformal`)

Produces label sets guaranteed to contain the true label with probability at least `1 - alpha` on exchangeable data using the cumulative probability mass ranked ahead of the true label (`mass_before`; a sure answer scores `0` and yields a singleton set). Single-label sets can auto-execute; multi-label sets escalate to review; empty sets signal OOD/reject. Leakage groups (`metadata.leakage_group_id`) each carry total weight 1 (`1 / group_size` per item, hierarchical conformal prediction) in both `fit` and `eval`, with Wilson 95% CIs over labelled groups.

```bash
lemmata conformal fit --file splits/cal.jsonl --schema schema/questions.json --alpha 0.05 --output runs/conformal.json
lemmata conformal eval --profile runs/conformal.json --file splits/test.jsonl
lemmata conformal predict --profile runs/conformal.json --file data/customer_support.jsonl
lemmata classify --conformal runs/conformal.json --file data/customer_support.jsonl --schema schema/questions.json
```

## Certified Deferral (`lemmata defer`)

Splits traffic between System 1 (fast local model) and System 2 (larger model or human review). `defer fit` evaluates 20 fixed risk thresholds on labelled calibration data (treating `metadata.leakage_group_id` clusters as single units) using one-sided Clopper-Pearson bounds with Bonferroni correction (Learn then Test), selecting the loosest threshold whose lower confidence bound meets `--target-accuracy`. On multi-question schemas, `--target-accuracy` measures item-level all-questions-exact-match accuracy, and `Coverage` and `Accuracy` in the operating table are group-weighted across leakage clusters.

```bash
lemmata defer fit \
  -c typed-decisions \
  --val-data data/system1_golden_benchmark.jsonl \
  --schema schema/system1_benchmark_questions.json \
  --target-accuracy 0.30 \
  --export-policy runs/policy.json \
  --html-out runs/defer.html

lemmata defer run -c typed-decisions --file data/customer_support.jsonl --schema schema/questions.json --policy runs/policy.json
```

With `allow_abstain`, `defer` reports four distinct quantities: System 1 `coverage`, `abstain` rate, threshold `deferral` rate (summing to 100%), and accuracy on kept items.

## Out-of-Distribution Detection (`lemmata ood`)

Combines logit free energy and Mahalanobis distance in frozen-encoder embedding space (taking the maximum z-score across 20 cross-fitting folds, accounting for leakage groups) to flag unfamiliar inputs at target false-positive rate `--fpr` (default `0.05`; needs at least 19 groups for 0.05 or 99 for 0.01):

```bash
lemmata ood fit --file data/system1_golden_benchmark.jsonl --schema schema/system1_benchmark_questions.json --question department --output runs/ood.json
lemmata ood score --profile runs/ood.json --file data/customer_support.jsonl
```

## Signed Decision Receipts (`lemmata attest`)

Every receipt stores a SHA-256 payload digest linked to the previous receipt's digest (`H_i = SHA256(Payload_i || H_{i-1})`) and an HMAC-SHA256 signature. Always supply the key via `LEMMATA_ATTEST_KEY` rather than command-line flags so secrets stay out of shell history:

```bash
export LEMMATA_ATTEST_KEY="$(openssl rand -hex 32)"
lemmata classify --file data/customer_support.jsonl --schema schema/questions.json --receipts logs/receipts.jsonl
lemmata attest verify --receipt-log logs/receipts.jsonl
```
