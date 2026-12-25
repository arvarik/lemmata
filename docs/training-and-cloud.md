# Fine-Tuning, Cloud GPUs, Hill-Climbing, and Teacher Distillation

Detailed reference for `lemmata finetune`, `lemmata gpu`, `lemmata provider aws`, `lemmata climb`, and `lemmata teacher`.

## Local and External-GPU Fine-Tuning (`lemmata finetune`, `lemmata gpu`)

`lemmata finetune` builds self-bootstrapping PEP 723 `uv run` bundles (`train.py`, `bundle_manifest.json`, and `train`/`val`/`cal` splits, strictly excluding `test.jsonl`) for CUDA GPUs, Apple Metal (`mps`), or CPU. It supports Laya joint heads, ModernBERT/DeBERTa-v3/BERT-family NLI cross-encoders, and EuroBERT/NeoBERT MLM verbalizers with **rsLoRA** (`lora`), **DoRA** (`dora`), or `full` fine-tuning, NEFTune, R-Drop, class weights, focal loss, and post-training temperature calibration.

Trained PEFT adapters (`adapter_config.json` + `adapter_model.safetensors`, typically 5-20 MB) fold into base weights in `F32` at load time via `--adapter <DIR>` with zero serving overhead, or merge permanently into standalone weights via `lemmata finetune merge`.

```bash
# Check GPU hardware, drivers, CUDA build support, uv, and scratch disks
lemmata gpu doctor
lemmata gpu setup --dry-run

# Prepare a bundle locally (test.jsonl is never copied into bundle/)
lemmata finetune prepare \
  --split-dir splits \
  --schema schema/questions.json \
  -c english \
  --method dora \
  --rank 16 \
  --alpha 32 \
  --out runs/ft_v1

# Train locally in one command, write an offline HTML report, and run 5-layer verification
lemmata finetune run \
  --split-dir splits \
  --schema schema/questions.json \
  -c english \
  --out runs/ft_v1 \
  --html-out runs/ft_v1/training.html \
  --auto-eval

# Sync manually to/from an SSH box or S3 URI
lemmata finetune push --run runs/ft_v1 --remote ubuntu@gpu-host:~/ft/ft_v1 --dry-run
lemmata finetune pull --run runs/ft_v1 --remote ubuntu@gpu-host:~/ft/ft_v1 --dry-run

# Verify artifact integrity, base header match, schema match, and zero test leakage
lemmata finetune verify --artifact runs/ft_v1/artifacts --split-dir splits --schema schema/questions.json

# Run with adapter or merge into a standalone checkpoint
lemmata classify -c english --adapter runs/ft_v1/artifacts "Charged twice on invoice #4411" --schema schema/questions.json
lemmata finetune merge --adapter runs/ft_v1/artifacts --output models/laya-ft-v1
```

### Training Controls and Large Datasets

- **Streaming & auto-fit batch size:** rows stream from disk and tokenize per batch. `--batch-size auto` (default) fits the batch to GPU memory, halving with gradient accumulation automatically on OOM.
- **Size-based epochs:** when `--epochs` is omitted, `lemmata` chooses an epoch count based on training row count and prints why; an explicit `--epochs` always overrides it.
- **Row and step caps:** `--max-train-rows <N|P%>` (deterministic seeded sample of train only; val/cal/test never shrink) and `--max-steps <N>` are part of the run identity, so `--resume` refuses mismatched caps.
- **Validation budget:** runs ~20 evenly spaced validations on a fixed seeded sample (`--val-sample-rows`, default `2048`; `0` = full val), followed by a final check of the best checkpoint on all of `val.jsonl`.
- **Pre-launch preview & progress:** prints estimated rows, tokens, steps, wall hours, and cost before launch (warning if `--max-hours` or `--budget-usd` looks too short). After 2 minutes, ETA switches to real measured throughput. Control stderr progress via `--progress auto|tui|plain|jsonl|none` (defaults to live bars on a TTY, clean readable `plain` lines without a TTY, and structured JSONL only with `--progress jsonl`).
- **Checkpointing & resume:** saves checkpoints on validation and every 10 minutes (`--save-every-mins`, `--save-every-eval`), plus on `SIGINT`/`SIGTERM`/AWS Spot preemption (exit code 75). Re-run with `--resume` (and `--s3-backup s3://my-bucket/run` to sync checkpoints across Spot replacements).
- **Optional logging:** `--metrics-out FILE`, `--tensorboard DIR`, and `--wandb PROJECT[/RUN]` (local training only).

### Any Hugging Face Encoder and Long Contexts

```bash
lemmata models download hf:answerdotai/ModernBERT-base
lemmata finetune run -c hf:answerdotai/ModernBERT-base --split-dir splits --schema schema/questions.json \
  --max-len 4096 --chunk-strategy head-tail --class-weights auto --out runs/long
```

Base encoders without a task head automatically receive one linear head per question (`--direct-head` enables direct heads on any non-Laya backbone). `train.py` never runs remote Python code from an `hf:` repo and pins the exact commit recorded by `lemmata models download`. Fine-tuned models remember their trained `--max-len`, `--chunk-strategy`, and `--multi-label` settings automatically at inference time.

### Large Decision Models (4B to 27B Parameters)

For backbones above 3B parameters, `lemmata finetune` dispatches to pinned external trainers automatically:
- **T-Decision-1** (`hf:t-tech/T-Decision-1-4B`, `-9B`, `-27B`): Axolotl (`--qlora` for 4-bit LoRA).
- **Nemotron 3.5 Decision** (`hf:nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`): NVIDIA NeMo AutoModel.
- **Custom trainers:** `--trainer-cmd "<cmd>"` reads `$LEMMATA_BUNDLE_DIR` and `$LEMMATA_BASE_DIR` and writes a PEFT adapter or `model.safetensors` into `$LEMMATA_OUTPUT_DIR`.

```bash
lemmata models download hf:t-tech/T-Decision-1-4B
lemmata finetune run -c hf:t-tech/T-Decision-1-4B --qlora --split-dir splits --schema schema/questions.json --out runs/t4b
```

## Cloud GPU Training on AWS (`lemmata provider aws`)

With `--provider aws`, `lemmata finetune run` launches the smallest fitting GPU EC2 instance in your AWS account (Spot with On-Demand fallback), streams ranged event logs, recovers automatically from Spot interruptions, downloads and verifies artifacts locally, and terminates the instance. Requires AWS CLI v2 and credentials for EC2/S3.

```bash
# One-time setup: private S3 bucket, no-inbound security group, narrow IAM role
lemmata provider aws init --dry-run
lemmata provider aws init --bucket my-lemmata-runs
lemmata provider aws status

# Launch training (add --detach to disconnect immediately and attach later)
lemmata finetune run --provider aws --split-dir splits --schema schema/questions.json -c multilingual \
  --out runs/ft_aws --max-hours 1 --budget-usd 5 --detach

# Re-attach, inspect instances, follow logs, terminate, or garbage-collect
lemmata provider aws attach job-1234
lemmata provider aws ls
lemmata provider aws logs job-1234 --follow
lemmata provider aws kill job-1234
lemmata provider aws gc --older-than 6h
```

- **Hard cost and time bounds:** an on-instance timer powers off and terminates the machine at `--max-hours` (default 4) even if training hangs or your laptop disconnects. `--budget-usd` reserves worst-case On-Demand spend across all launches of the run. Override regional pricing with `--aws-hourly-usd g6.xlarge=0.95`.
- **Installation ownership tags:** instances carry a random per-installation owner ID (never a username). `provider aws kill --all` and `provider aws gc` touch only instances started by this installation unless `--all-owners` is explicitly passed.
- **Without IAM permissions:** `lemmata provider aws init --no-role` uses time-limited presigned S3 URLs instead of an IAM role (checkpoints up to 5 GB, including `--detach`/`attach` and automatic interruption resume).
- **Gated/private bases:** pass `--send-hf-token` to forward `HF_TOKEN` to the worker.

### Manual AWS Resource Teardown

```bash
aws s3 rm --recursive s3://my-lemmata-runs
aws s3api delete-bucket --bucket my-lemmata-runs
aws ec2 delete-security-group --group-name lemmata-gpu-worker
aws iam remove-role-from-instance-profile --instance-profile-name lemmata-gpu-worker --role-name lemmata-gpu-worker
aws iam delete-instance-profile --instance-profile-name lemmata-gpu-worker
aws iam delete-role-policy --role-name lemmata-gpu-worker --policy-name lemmata-my-lemmata-runs
aws iam delete-role --role-name lemmata-gpu-worker
rm ~/.config/lemmata/providers.toml
```

## Hill-Climbing and Run Ledger (`lemmata climb`)

`lemmata climb` automates multi-stage model selection on `val` (calibrated on `cal`), records every trial in `runs/ledger.jsonl` with file-locked appends, and scores the winning model on locked `test.jsonl` once via `climb finalize`. Plans that reference `test.jsonl` or share rows with it are refused before any work starts.

```bash
# Generate a starter plan sized to token length and GPU (add --probe, --data-variant, --learning-curve)
lemmata climb init --split-dir splits --schema schema/questions.json --probe --learning-curve

# Run stages locally (or add --provider aws --max-parallel 4 to fan out across cloud GPUs)
lemmata climb run --plan climb.json --budget-usd 10 --max-hours 2 --progress plain
lemmata climb run --provider aws --max-parallel 4 --budget-usd 20 --max-hours 3

# Inspect Pareto frontier, standalone HTML board, paired diffs, and final locked-test verdict
lemmata climb board --pareto --html-out runs/climb_board.html
lemmata climb diff run_a run_b
lemmata climb finalize --test splits/test.jsonl
```

### Key `climb.json` Fields

| Field | Purpose |
|---|---|
| `"objective"` | Ranking metric on `val`: `accuracy` (default), `macro_f1`, `nll`, `pr_auc`, `worst_slice_acc`, `worst_slice_f1`, `cost_per_1k_correct`, `p50_ms`, or `p95_ms` |
| `"slice_by"` | Slicing dimension for `worst_slice_*` objectives |
| `"constraints"` | Hard shipping bounds, e.g. `["p95_ms<=45", "ece<=0.04"]` |
| `"confirm_fraction"` | Holdout share of `val` leakage groups (e.g. `0.3`) that neither rank nor train candidates and only judge the leaders |
| `"data_variants"` | Named training variants (`{"raw": "splits/train.jsonl", "cleaned": "data/clean.jsonl"}`) that strictly share identical `val`, `cal`, and `test` splits |
| `"probe"` candidate | Frozen-embedding linear probe screening stage (`$0` GPU training) before fine-tuning winners |
| `"learning_curve"` in a stage | Subsamples training rows (e.g. `[10, 30, 100]`) via `--max-train-rows` |
| `"seeds"` in a stage | Trains each fine-tune per seed (e.g. `[1, 2, 3]`) and ranks by seed mean |
| `"schemas"` in a stage | Evaluates alternative question wordings on the same options |

Plans are treated strictly as data: fine-tune candidates may set only the 28 whitelisted training hyperparameters (`checkpoint`, `direct_head`, `head_max_len`, `max_len`, `chunk_strategy`, `max_windows`, `class_weights`, `focal_gamma`, `grad_checkpointing`, `method`, `rank`, `alpha`, `no_rslora`, `lora_dropout`, `unfreeze_laya_head`, `epochs`, `lr`, `lr_head`, `batch_size`, `grad_accum`, `label_smoothing`, `neftune_alpha`, `rdrop_alpha`, `multi_label`, `seed`, `eval_steps`, `patience`, `max_train_rows`), never hooks, S3 paths, or arbitrary file paths. In `training_manifest.json`, `nll` is the training objective value (including any label smoothing) while `true_nll` is unsmoothed validation cross-entropy. Remote AWS climbs support `--pack auto|multi-gpu|per-job` and `--prune-after-epoch <E> --prune-margin <M>`.

## Teacher LLM Labelling and Distillation (`lemmata teacher`)

Uses System 1 uncertainty signals (abstentions, deferral risk, conformal multi-label sets, ensemble disagreement, and OOD scores) to select informative unlabeled items, label them with a teacher LLM, and distill them back into probes (Tier 1) or fine-tuned models (Tier 2).

```bash
# 1. Queue uncertain, diverse, non-duplicate unlabeled items (never queues split rows)
lemmata teacher select --unlabeled pool.jsonl --split-dir splits --schema schema/questions.json -c english \
  --policy runs/ft_v1/defer_policy.json --ensemble english,typed-decisions --max-queries 250 \
  --output runs/teacher/r1_queue.jsonl

# 2. Label with an audited teacher LLM under a hard dollar cap
lemmata teacher label --queue runs/teacher/r1_queue.jsonl --schema schema/questions.json \
  --teacher anthropic:claude-opus-5-6 --max-teacher-usd 5 --min-teacher-confidence 0.7 \
  --audit-val splits/val.jsonl --min-teacher-val-acc 0.8 --output runs/teacher/r1_labeled.jsonl

# Or run the full iterative flywheel (Tier 1 probes, Tier 2 distillation, or both, locally or on AWS)
lemmata teacher round --unlabeled pool.jsonl --split-dir splits --schema schema/questions.json -c english \
  --teacher anthropic:claude-opus-5-6 --tier both --rounds 3 --max-queries-per-round 250 \
  --max-teacher-usd 15 --audit-val-sample 30 --min-teacher-val-acc 0.8 \
  --target-accuracy 0.95 --epochs 3 --lora-rank 16 --lr 0.0002 --out runs/teacher_flywheel
```

- **Supported teachers (`--teacher`):** `bedrock:<model-id>`, `anthropic:<model>`, `openai:<model>`, `gemini:<model>`, `vllm:<url>|<model>`, `openai-compat:<url>|<model>`, `mock:<strategy>`, or any stdin/stdout JSONL program via `--teacher-cmd`.
- **Diversity-aware selection:** enabled by default (`--max-similarity`, disable with `--no-diverse`) so varied topics and leakage groups are labelled before repeating similar cases.
- **Distillation:** teacher rows weigh `--teacher-weight` (default `0.7`) times `teacher_confidence` against `1.0` for gold rows. Soft `teacher_probs` add `(1 - alpha) * T^2 * KL(teacher || student)` (`--distill-alpha 0.5`, `--distill-temp 2.0`). `val`, `cal`, and `test` strictly reject teacher-labelled rows.
- **Budget and crash safety:** every answer is journaled immediately to `<name>.answers.jsonl`; interrupted runs resume without paying twice, and `--max-teacher-usd` fails closed if a model has no known price (`--prices-file` or `--price-in-per-mtok`/`--price-out-per-mtok`).
